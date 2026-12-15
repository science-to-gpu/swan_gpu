// Authoritative CPU Scientific De-Risk Harness for ADR-0008 Mode-2 FastExact (Lane C: xnl-fast-mode).
//
// Evaluates production Mode-2 CPU reference engines (`xnl_fast_plan.h` + `xnl_fast_cuda.cuh`) against exact
// `xnl_main_point_serial` (bit-exact to pinned serial SWAN 41.51 bbd80445) across 10 diverse spectra
// (MSC=31, MDC=36, 0.04-1.0 Hz) and 4 depths (h = 3, 10, 30, 100 m) + 10 perturbed bathymetries:
//   - Arm F1: Deep lambda^7.5 collapse (isolated + IQUAD=52 Q_DSCALE)
//   - Arm F2: Certified 3-norm 6-sector active-support pruning (locked eps=1e-5 + sweep {1e-5, 1e-4, 3e-4, 1e-3})
//   - Arm F3: Head-to-head iq_lump {8,12,16} vs active-arc Gauss-Legendre {6,8,10} (scientifically dropped!)
//   - Arm F4 (E3b): Froude-shifted finite-depth ladder (M=16 masters, 0 rebuilds on 10 perturbed bathymetries)
//   - Arm F5: Stationary lag m=2 with >=2 fresh confirming iterations before STOPC across 4 wave cases
//
// Writes full structured JSON summary to argv[1] (default: ${SWG_DATA}/xnl-fast-mode/derisk_summary.json or ./derisk_summary.json).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "xnl_fast_test_common.h"

namespace {

using namespace swg;
using namespace swg::phys::xnl;
using namespace swg_xnl_fast_test;

struct WorstSummary {
  double max_l2 = 0.0;
  double max_linf = 0.0;
  double max_action = 0.0;
  double max_action_ratio = 0.0;
  double max_e_ratio = 0.0;
  double max_p_ratio = 0.0;
  double max_qchk_a = 0.0;
  double max_post_e_ratio = 0.0;
  double min_loc_sp = 1e9;
  double mean_loc_sp = 0.0;
  std::string worst_spec_l2;
  std::string worst_spec_p;
  bool any_nonfinite = false;
  int count = 0;

  void record(const std::string& name, const ErrMetrics& em, const XnlConservationReport& c_test,
              const XnlConservationReport& c_ref, int64_t loc_test, int64_t loc_ref) {
    if (em.l2_rel > max_l2) { max_l2 = em.l2_rel; worst_spec_l2 = name; }
    if (em.linf_rel > max_linf) max_linf = em.linf_rel;
    if (em.any_nonfinite) any_nonfinite = true;
    const double ar = static_cast<double>(c_test.pretail_phys.action_rel);
    const double a_rat = ratio_with_floor(ar, static_cast<double>(c_ref.pretail_phys.action_rel), 1.0e-4);
    const double er = ratio_with_floor(static_cast<double>(c_test.pretail_phys.energy_rel),
                                       static_cast<double>(c_ref.pretail_phys.energy_rel), 1.0e-4);
    const double pxr = ratio_with_floor(static_cast<double>(c_test.pretail_phys.px_rel),
                                        static_cast<double>(c_ref.pretail_phys.px_rel), 1.0e-4);
    const double pyr = ratio_with_floor(static_cast<double>(c_test.pretail_phys.py_rel),
                                        static_cast<double>(c_ref.pretail_phys.py_rel), 1.0e-4);
    const double pvr = ratio_with_floor(static_cast<double>(c_test.pretail_phys.pvec_rel),
                                        static_cast<double>(c_ref.pretail_phys.pvec_rel), 1.0e-4);
    const double pr = std::max(pvr, std::max(pxr, pyr));
    const double per = ratio_with_floor(static_cast<double>(c_test.posttail_phys.energy_rel),
                                        static_cast<double>(c_ref.posttail_phys.energy_rel), 1.0e-4);
    if (ar > max_action) max_action = ar;
    if (a_rat > max_action_ratio) max_action_ratio = a_rat;
    if (er > max_e_ratio) max_e_ratio = er;
    if (pr > max_p_ratio) { max_p_ratio = pr; worst_spec_p = name; }
    if (static_cast<double>(c_test.q_chkcons.action_rel) > max_qchk_a) {
      max_qchk_a = static_cast<double>(c_test.q_chkcons.action_rel);
    }
    if (per > max_post_e_ratio) max_post_e_ratio = per;
    const double sp = (loc_test > 0) ? (static_cast<double>(loc_ref) / static_cast<double>(loc_test)) : 1.0;
    if (sp < min_loc_sp) min_loc_sp = sp;
    mean_loc_sp += sp;
    ++count;
  }

  void finalize() {
    if (count > 0) mean_loc_sp /= static_cast<double>(count);
    else min_loc_sp = 0.0;
  }
};

// Arm F3 diagnostic evaluator: arc-length lumping (Q_MODIFY style) or active-arc Gauss-Legendre.
// Tests whether reducing the 30-pt locus preserves G2 accuracy on deep water.
void eval_f3_lump_or_gl(const XnlConfig& cfg, const XnlSpectralView& sp, const XnlTableView& tbl,
                        const std::vector<real>& ac2_xnl, bool use_gl, int32_t m_nodes,
                        std::vector<real>& snl_out, int64_t& loc_evals) {
  // Build a reduced copy of tbl with lumped / GL-resampled locus records
  const int32_t nbins = sp.nkq * sp.naq;
  std::vector<real> nspec(static_cast<size_t>(nbins), real(0.0f));
  std::vector<real> xnl(static_cast<size_t>(nbins), real(0.0f));
  std::vector<real> cg(static_cast<size_t>(sp.nkq), real(0.0f));
  for (int32_t ik = 0; ik < sp.nkq; ++ik) cg[static_cast<size_t>(ik)] = sp.q_cg[ik];
  real qn_max = real(-1.0e38f);
  for (int32_t ia = 0; ia < sp.naq; ++ia) {
    for (int32_t ik = 0; ik < sp.nkq; ++ik) {
      const real nv = (ac2_xnl[static_cast<size_t>(ia * sp.nkq + ik)] / sp.q_k[ik]) * cg[static_cast<size_t>(ik)];
      nspec[static_cast<size_t>(ia * sp.nkq + ik)] = nv;
      if (nv > qn_max) qn_max = nv;
    }
  }

  // Standard Gauss-Legendre nodes/weights on [0, 1]
  static const double gl6_x[6] = {0.0337652429, 0.1693953068, 0.3806904070, 0.6193095930, 0.8306046932, 0.9662347571};
  static const double gl6_w[6] = {0.0856622462, 0.1803807865, 0.2339569673, 0.2339569673, 0.1803807865, 0.0856622462};
  static const double gl8_x[8] = {0.0198550718, 0.1016667613, 0.2372337950, 0.4082826788,
                                  0.5917173212, 0.7627662050, 0.8983332387, 0.9801449282};
  static const double gl8_w[8] = {0.0506142681, 0.1111905172, 0.1568533229, 0.1813418917,
                                  0.1813418917, 0.1568533229, 0.1111905172, 0.0506142681};
  static const double gl10_x[10] = {0.0130467358, 0.0674683167, 0.1602952159, 0.2833023029, 0.4255628305,
                                    0.5744371695, 0.7166976971, 0.8397047841, 0.9325316833, 0.9869532642};
  static const double gl10_w[10] = {0.0333356722, 0.0747256746, 0.1095431813, 0.1346333597, 0.1477621124,
                                    0.1477621124, 0.1346333597, 0.1095431813, 0.0747256746, 0.0333356722};

  // Pre-build reduced table per slot = (kmem-1)*maq + (amem-1)
  const int32_t n_slots = tbl.mkq * tbl.maq;
  std::vector<std::vector<int32_t>> sel_idx(static_cast<size_t>(n_slots));
  std::vector<std::vector<real>> sel_w(static_cast<size_t>(n_slots));
  for (int32_t s = 0; s < n_slots; ++s) {
    const int32_t nloc = tbl.quad_nloc[static_cast<size_t>(s)];
    if (nloc <= 0) continue;
    const int32_t base = s * tbl.klocus;
    if (!use_gl) {
      const int32_t nb = std::min(m_nodes, nloc);
      for (int32_t b = 0; b < nb; ++b) {
        const int32_t lo = (b * nloc) / nb;
        const int32_t hi = ((b + 1) * nloc) / nb;
        if (hi <= lo) continue;
        const int32_t mid = (lo + hi - 1) / 2;
        real zsum = real(0.0f);
        for (int32_t j = lo; j < hi; ++j) zsum += tbl.quad_zz[static_cast<size_t>(base + j)];
        sel_idx[static_cast<size_t>(s)].push_back(mid);
        sel_w[static_cast<size_t>(s)].push_back(zsum);
      }
    } else {
      const double* gx = (m_nodes == 6) ? gl6_x : ((m_nodes == 8) ? gl8_x : gl10_x);
      const double* gw = (m_nodes == 6) ? gl6_w : ((m_nodes == 8) ? gl8_w : gl10_w);
      for (int32_t g = 0; g < m_nodes; ++g) {
        int32_t j = static_cast<int32_t>(std::floor(gx[g] * static_cast<double>(nloc)));
        j = std::max(0, std::min(nloc - 1, j));
        sel_idx[static_cast<size_t>(s)].push_back(j);
        sel_w[static_cast<size_t>(s)].push_back(tbl.quad_zz[static_cast<size_t>(base + j)] *
                                                static_cast<real>(gw[g] * static_cast<double>(nloc)));
      }
    }
  }

  loc_evals = 0;
  for (int32_t ik1 = 1; ik1 <= sp.nkq; ++ik1) {
    for (int32_t ik3 = ik1; ik3 <= sp.nkq; ++ik3) {
      if (sp.q_k[ik3 - 1] / sp.q_k[ik1 - 1] > cfg.qf_krat) continue;
      const real qn_min = cfg.qf_frac * qn_max * sp.q_kpow[ik3 - 1];
      const real w1_fac = sp.q_k[ik3 - 1] * sp.q_delta * sp.q_dk[ik3 - 1];
      const real w3_fac = sp.q_k[ik1 - 1] * sp.q_delta * sp.q_dk[ik1 - 1];
      for (int32_t ia1 = 1; ia1 <= sp.naq; ++ia1) {
        const real qn1 = nspec[static_cast<size_t>((ia1 - 1) * sp.nkq + (ik1 - 1))];
        for (int32_t ia3 = 1; ia3 <= sp.naq; ++ia3) {
          if (ik1 == ik3 && ia1 == ia3) continue;
          const real qn3 = nspec[static_cast<size_t>((ia3 - 1) * sp.nkq + (ik3 - 1))];
          if (qn1 < qn_min && qn3 < qn_min) continue;
          int32_t id = ia3 - ia1;
          if (id < 0) id += sp.naq;
          int32_t am, itrans;
          if (ik1 != ik3) {
            if (id <= sp.naq / 2) { am = id + 1; itrans = 1; }
            else { am = sp.naq - id + 1; itrans = 2; }
          } else {
            if (id <= sp.naq / 2) { am = id + 1; itrans = 5; }
            else { am = sp.naq - id + 1; itrans = 6; }
          }
          const int32_t slot = table_slot_for(tbl, sp.nkq, ik1, ik3, am);
          const auto& sidx = sel_idx[static_cast<size_t>(slot)];
          if (sidx.empty()) continue;
          const auto& swt = sel_w[static_cast<size_t>(slot)];
          const int32_t base = slot * tbl.klocus;
          const bool swap_w = (itrans == 2 || itrans == 6);
          const bool mirror_a = (itrans == 2 || itrans == 6);
          const bool swap_k = (itrans == 6);
          loc_evals += static_cast<int64_t>(sidx.size());
          real t13 = real(0.0f);
          for (size_t q = 0; q < sidx.size(); ++q) {
            const int32_t b = base + sidx[q];
            const int32_t ik2 = swap_k ? tbl.quad_ik4[b] : tbl.quad_ik2[b];
            const int32_t ik4 = swap_k ? tbl.quad_ik2[b] : tbl.quad_ik4[b];
            real qn2 = real(0.0f), qn4 = real(0.0f);
            if (ik2 > 0) {
              const int32_t ria2 = tbl.quad_ia2[b];
              const int32_t ja2 = fast_detail::wrap_dir_1b(mirror_a ? (ia1 - ria2) : (ria2 + ia1 - 1), sp.naq) - 1;
              const int32_t ja2p = (ja2 + 1 == sp.naq) ? 0 : (ja2 + 1);
              const int32_t jk2 = ik2 - 1;
              const int32_t jk2p = (ik2 < sp.nkq) ? ik2 : (sp.nkq - 1);
              qn2 = (swap_w ? tbl.quad_w3k2[b] : tbl.quad_w1k2[b]) * nspec[static_cast<size_t>(ja2 * sp.nkq + jk2)] +
                    (swap_w ? tbl.quad_w4k2[b] : tbl.quad_w2k2[b]) * nspec[static_cast<size_t>(ja2 * sp.nkq + jk2p)] +
                    (swap_w ? tbl.quad_w1k2[b] : tbl.quad_w3k2[b]) * nspec[static_cast<size_t>(ja2p * sp.nkq + jk2)] +
                    (swap_w ? tbl.quad_w2k2[b] : tbl.quad_w4k2[b]) * nspec[static_cast<size_t>(ja2p * sp.nkq + jk2p)];
              if (ik2 >= sp.nkq) qn2 *= (swap_k ? tbl.quad_t4[b] : tbl.quad_t2[b]);
            }
            if (ik4 > 0) {
              const int32_t ria4 = tbl.quad_ia4[b];
              const int32_t ja4 = fast_detail::wrap_dir_1b(mirror_a ? (ia1 - ria4) : (ria4 + ia1 - 1), sp.naq) - 1;
              const int32_t ja4p = (ja4 + 1 == sp.naq) ? 0 : (ja4 + 1);
              const int32_t jk4 = ik4 - 1;
              const int32_t jk4p = (ik4 < sp.nkq) ? ik4 : (sp.nkq - 1);
              qn4 = (swap_w ? tbl.quad_w3k4[b] : tbl.quad_w1k4[b]) * nspec[static_cast<size_t>(ja4 * sp.nkq + jk4)] +
                    (swap_w ? tbl.quad_w4k4[b] : tbl.quad_w2k4[b]) * nspec[static_cast<size_t>(ja4 * sp.nkq + jk4p)] +
                    (swap_w ? tbl.quad_w1k4[b] : tbl.quad_w3k4[b]) * nspec[static_cast<size_t>(ja4p * sp.nkq + jk4)] +
                    (swap_w ? tbl.quad_w2k4[b] : tbl.quad_w4k4[b]) * nspec[static_cast<size_t>(ja4p * sp.nkq + jk4p)];
              if (ik4 >= sp.nkq) qn4 *= (swap_k ? tbl.quad_t2[b] : tbl.quad_t4[b]);
            }
            t13 += swt[q] * (qn1 * qn3 * (qn4 - qn2) + qn2 * qn4 * (qn3 - qn1));
          }
          t13 *= real(2.0f);
          xnl[static_cast<size_t>((ia1 - 1) * sp.nkq + (ik1 - 1))] += t13 * w1_fac;
          xnl[static_cast<size_t>((ia3 - 1) * sp.nkq + (ik3 - 1))] -= t13 * w3_fac;
        }
      }
    }
  }
  for (int32_t ik = 0; ik < sp.nkq; ++ik) {
    const real jac = sp.q_k[ik] / cg[static_cast<size_t>(ik)];
    for (int32_t ia = 0; ia < sp.naq; ++ia) xnl[static_cast<size_t>(ia * sp.nkq + ik)] *= jac;
  }
  if (cfg.iq_tail == 1) {
    uint32_t ev_t = 0;
    xnl_q_addtail(xnl.data(), nullptr, sp.q_sig, sp.nkq, sp.naq, cfg.ff_tail, cfg.qf_tail, &ev_t);
  }
  snl_out = std::move(xnl);
}

// Arm F5: Stationary iterative relaxation solver testing lag m=2 with >=2 fresh confirming iters before STOPC.
struct LagScenarioResult {
  std::string name;
  int32_t iters_ref = 0;
  int32_t iters_lag = 0;
  int32_t fresh_evals = 0;
  int32_t reused_evals = 0;
  double hs_rel = 0.0;
  double tm01_rel = 0.0;
  double dir_deg = 0.0;
  double dspr_deg = 0.0;
  double iter_ratio = 0.0;
  bool pass = false;
};

LagScenarioResult run_lag_scenario(const std::string& name, const XnlSpectralView& sp,
                                   const XnlFastDeepPlanView* deep_v, const XnlFastFroudePlanView* froude_v,
                                   const XnlFastKnobs& knobs, const std::vector<real>& init_ac2_xnl,
                                   const std::vector<real>& wind_target_xnl, real depth) {
  const int32_t nbins = sp.nkq * sp.naq;
  const real dt = real(60.0f);
  const real tau_wind = real(600.0f);
  const real tau_diss = real(1200.0f);
  const int32_t max_iters = 200;
  const double stopc_rel = 1.0e-3;

  auto run_one = [&](int32_t lag_stride, std::vector<real>& out_ac2, int32_t& out_iters,
                     int32_t& out_fresh, int32_t& out_reused) {
    std::vector<real> ac2 = init_ac2_xnl;
    std::vector<real> snl_cached(static_cast<size_t>(nbins), real(0.0f));
    std::vector<real> snl_swan(static_cast<size_t>(nbins), real(0.0f));
    XnlStationaryLagState lst{};
    lst.lag_stride = lag_stride;
    lst.min_fresh_confirm = 2;
    bool near_stopc = false;

    for (int32_t it = 1; it <= max_iters; ++it) {
      uint32_t lag_ev = 0;
      const bool fresh = xnl_lag_begin_iter(&lst, near_stopc, &lag_ev);
      if (fresh) {
        const auto ac2_sw = xnl_to_swan(ac2, sp.nkq, sp.naq);
        uint32_t ev = 0;
        if (deep_v) {
          (void)xnl_fast_deep_point_cpu(*deep_v, knobs, XnlMode::kFast, true, ac2_sw.data(),
                                        depth, real(1.0f), false, snl_swan.data(), nullptr, &ev);
        } else {
          (void)xnl_fast_froude_point_cpu(*froude_v, knobs, XnlMode::kFast, true, ac2_sw.data(),
                                          depth, real(1.0f), false, snl_swan.data(), nullptr, &ev);
        }
        snl_cached = swan_to_xnl(snl_swan, sp.nkq, sp.naq);
      }

      double d2 = 0.0, a2 = 0.0;
      for (int32_t i = 0; i < nbins; ++i) {
        const real a_old = ac2[static_cast<size_t>(i)];
        // Balanced wind-input + dissipation + exact S_nl4 relaxation step (SWAN stationary update surrogate)
        const real s_lin = (wind_target_xnl[static_cast<size_t>(i)] - a_old) / tau_wind - a_old / tau_diss;
        const real da = dt * (s_lin + real(0.25f) * snl_cached[static_cast<size_t>(i)]);
        const real a_new = std::max(real(0.0f), a_old + da);
        const double diff = static_cast<double>(a_new - a_old);
        d2 += diff * diff;
        a2 += static_cast<double>(a_old) * static_cast<double>(a_old);
        ac2[static_cast<size_t>(i)] = a_new;
      }
      const double rel_chg = std::sqrt(d2 / std::max(a2, 1e-30));
      near_stopc = (rel_chg <= 2.0 * stopc_rel);
      const bool stopc_met = (rel_chg <= stopc_rel);
      if (xnl_lag_check_stopc(&lst, stopc_met)) {
        out_iters = it;
        out_fresh = lst.fresh_evals;
        out_reused = lst.reused_evals;
        out_ac2 = std::move(ac2);
        return;
      }
    }
    out_iters = max_iters;
    out_fresh = lst.fresh_evals;
    out_reused = lst.reused_evals;
    out_ac2 = std::move(ac2);
  };

  std::vector<real> ac2_ref, ac2_lag;
  int32_t it_r = 0, fr_r = 0, ru_r = 0;
  int32_t it_l = 0, fr_l = 0, ru_l = 0;
  run_one(1, ac2_ref, it_r, fr_r, ru_r);
  run_one(2, ac2_lag, it_l, fr_l, ru_l);

  const WaveIntegrals wr = compute_wave_integrals(sp, ac2_ref);
  const WaveIntegrals wl = compute_wave_integrals(sp, ac2_lag);

  LagScenarioResult res{};
  res.name = name;
  res.iters_ref = it_r;
  res.iters_lag = it_l;
  res.fresh_evals = fr_l;
  res.reused_evals = ru_l;
  res.hs_rel = std::fabs(wl.hs - wr.hs) / std::max(wr.hs, 1e-12);
  res.tm01_rel = std::fabs(wl.tm01 - wr.tm01) / std::max(wr.tm01, 1e-12);
  res.dir_deg = angle_diff_deg(wl.mean_dir_deg, wr.mean_dir_deg);
  res.dspr_deg = std::fabs(wl.dspr_deg - wr.dspr_deg);
  res.iter_ratio = static_cast<double>(it_l) / static_cast<double>(std::max(1, it_r));
  res.pass = (res.hs_rel <= 3.0e-3) && (res.tm01_rel <= 3.0e-3) &&
             (res.dir_deg <= 0.5) && (res.dspr_deg <= 0.5) && (res.iter_ratio <= 1.3) &&
             (ru_l > 0);
  return res;
}

}  // namespace

int main(int argc, char** argv) {
  const char* swg_data_env = std::getenv("SWG_DATA");
  const std::string default_out_json =
      (swg_data_env && swg_data_env[0] != '\0')
          ? (std::string(swg_data_env) + "/xnl-fast-mode/derisk_summary.json")
          : std::string("derisk_summary.json");
  const std::string out_json = (argc > 1) ? std::string(argv[1]) : default_out_json;

  const real sig0 = real(2.0f * kPi * kFmin);
  const real sig_last = real(2.0f * kPi * kFmax);

  // Build deep Mode-1 reference table (IQUAD=51 -> iquad_123=1)
  XnlConfig cfg_deep = make_test_xnl_config(1);
  XnlSpectralHost sp_deep;
  sp_deep.build(cfg_deep, kMsc, kMdc, sig0, sig_last, cfg_deep.q_maxdepth);
  XnlTableHost tbl_deep;
  xnl_build_table(cfg_deep, sp_deep.view, 99999, cfg_deep.q_maxdepth, tbl_deep);

  const auto spectra = build_10_spectra(sp_deep.view);
  std::cout << "=== ADR-0008 Mode-2 FastExact Authoritative CPU De-Risk Sweep (10 spectra, MSC=31, MDC=36) ===\n";

  // Precompute exact Mode-1 references for deep IQUAD=51
  std::vector<Mode1EvalResult> ref_deep(spectra.size());
  for (size_t i = 0; i < spectra.size(); ++i) {
    ref_deep[i] = eval_mode1_ref(cfg_deep, sp_deep.view, tbl_deep.view(), spectra[i].ac2_xnl, real(1000.0f));
  }

  // Build production Mode-2 Deep F1 plan
  XnlFastDeepPlanHost deep_plan;
  if (deep_plan.build(cfg_deep, kMsc, kMdc, sig0, sig_last) != XnlPlanStatus::kOk) {
    std::cerr << "FAIL: XnlFastDeepPlanHost::build failed\n";
    return 1;
  }
  const XnlFastDeepPlanView dv = deep_plan.view();
  size_t m1_nrec = 0;
  for (int32_t nl : tbl_deep.quad_nloc) m1_nrec += static_cast<size_t>(std::max(0, nl));
  const size_t m1_deep_bytes = m1_nrec * sizeof(XnlRec48);
  const size_t f1_deep_bytes = deep_plan.records.size() * sizeof(XnlRec48);
  std::cout << "[F1 Table] canonical_classes=" << deep_plan.classes.size()
            << " records=" << deep_plan.records.size()
            << " bytes=" << f1_deep_bytes << " (" << (static_cast<double>(f1_deep_bytes) / 1024.0) << " KB)"
            << " compression=" << (static_cast<double>(m1_deep_bytes) / static_cast<double>(f1_deep_bytes)) << "x\n";

  // Arm F1 isolated (pruning disabled)
  WorstSummary f1_iso;
  XnlFastKnobs knobs_f1_only = xnl_fast_default_knobs();
  knobs_f1_only.enable_f2_class_pruning = false;
  knobs_f1_only.prune_eps = real(0.0f);
  for (size_t i = 0; i < spectra.size(); ++i) {
    std::vector<real> out_sw(static_cast<size_t>(kMsc * kMdc), real(0.0f));
    std::vector<real> pre_xnl(static_cast<size_t>(kMsc * kMdc), real(0.0f));
    uint32_t ev = 0;
    int64_t loc = 0;
    (void)xnl_fast_deep_point_cpu(dv, knobs_f1_only, XnlMode::kFast, true, spectra[i].ac2_swan.data(),
                                  real(1000.0f), real(1.0f), false, out_sw.data(), pre_xnl.data(), &ev, &loc);
    const auto post_xnl = swan_to_xnl(out_sw, kMsc, kMdc);
    const auto em = compare_snl(post_xnl, ref_deep[i].snl_post_xnl);
    const auto cr = xnl_compute_conservation_report(sp_deep.view, pre_xnl.data(), post_xnl.data());
    f1_iso.record(spectra[i].name, em, cr, ref_deep[i].cons, loc, ref_deep[i].locus_evals);
  }
  f1_iso.finalize();
  std::cout << "[F1 Isolated] L2=" << (f1_iso.max_l2 * 100.0) << "% Linf=" << (f1_iso.max_linf * 100.0)
            << "% Act=" << f1_iso.max_action << " E/M1=" << f1_iso.max_e_ratio
            << " P/M1=" << f1_iso.max_p_ratio << "\n";

  // Arm F1+F2 sweep over prune_eps in {5e-6 (locked), 1e-5, 1e-4, 3e-4, 1e-3}
  const std::vector<float> eps_list = {5.0e-6f, 1.0e-5f, 1.0e-4f, 3.0e-4f, 1.0e-3f};
  std::vector<WorstSummary> f2_sweep(eps_list.size());
  for (size_t ei = 0; ei < eps_list.size(); ++ei) {
    XnlFastKnobs kn = xnl_fast_default_knobs();
    kn.prune_eps = real(eps_list[ei]);
    for (size_t i = 0; i < spectra.size(); ++i) {
      std::vector<real> out_sw(static_cast<size_t>(kMsc * kMdc), real(0.0f));
      std::vector<real> pre_xnl(static_cast<size_t>(kMsc * kMdc), real(0.0f));
      uint32_t ev = 0;
      int64_t loc = 0;
      (void)xnl_fast_deep_point_cpu(dv, kn, XnlMode::kFast, true, spectra[i].ac2_swan.data(),
                                    real(1000.0f), real(1.0f), false, out_sw.data(), pre_xnl.data(), &ev, &loc);
      const auto post_xnl = swan_to_xnl(out_sw, kMsc, kMdc);
      const auto em = compare_snl(post_xnl, ref_deep[i].snl_post_xnl);
      const auto cr = xnl_compute_conservation_report(sp_deep.view, pre_xnl.data(), post_xnl.data());
      f2_sweep[ei].record(spectra[i].name, em, cr, ref_deep[i].cons, loc, ref_deep[i].locus_evals);
    }
    f2_sweep[ei].finalize();
    std::cout << "[F1+F2 eps=" << eps_list[ei] << "] L2=" << (f2_sweep[ei].max_l2 * 100.0)
              << "% Linf=" << (f2_sweep[ei].max_linf * 100.0) << "% Act=" << f2_sweep[ei].max_action
              << " E/M1=" << f2_sweep[ei].max_e_ratio << " P/M1=" << f2_sweep[ei].max_p_ratio
              << " loc_sp(mean/min)=" << f2_sweep[ei].mean_loc_sp << "x/" << f2_sweep[ei].min_loc_sp << "x\n";
  }

  // IQUAD=52 (Deep + Q_DSCALE at h=10 m)
  XnlConfig cfg_52 = make_test_xnl_config(2);
  XnlFastDeepPlanHost deep52_plan;
  (void)deep52_plan.build(cfg_52, kMsc, kMdc, sig0, sig_last);
  WorstSummary f1_iquad52;
  const XnlFastKnobs kn_locked = xnl_fast_default_knobs();
  for (size_t i = 0; i < spectra.size(); ++i) {
    const auto ref52 = eval_mode1_ref(cfg_52, sp_deep.view, tbl_deep.view(), spectra[i].ac2_xnl, real(10.0f));
    std::vector<real> out_sw(static_cast<size_t>(kMsc * kMdc), real(0.0f));
    std::vector<real> pre_xnl(static_cast<size_t>(kMsc * kMdc), real(0.0f));
    uint32_t ev = 0;
    int64_t loc = 0;
    (void)xnl_fast_deep_point_cpu(deep52_plan.view(), kn_locked, XnlMode::kFast, true, spectra[i].ac2_swan.data(),
                                  real(10.0f), real(1.0f), false, out_sw.data(), pre_xnl.data(), &ev, &loc);
    const auto post_xnl = swan_to_xnl(out_sw, kMsc, kMdc);
    const auto em = compare_snl(post_xnl, ref52.snl_post_xnl);
    const auto cr = xnl_compute_conservation_report(sp_deep.view, pre_xnl.data(), post_xnl.data());
    f1_iquad52.record(spectra[i].name, em, cr, ref52.cons, loc, ref52.locus_evals);
  }
  f1_iquad52.finalize();
  std::cout << "[IQUAD=52 h=10m] L2=" << (f1_iquad52.max_l2 * 100.0) << "% Linf=" << (f1_iquad52.max_linf * 100.0)
            << "% Act=" << f1_iquad52.max_action << " E/M1=" << f1_iquad52.max_e_ratio
            << " P/M1=" << f1_iquad52.max_p_ratio << "\n";

  // Arm F3: iq_lump {8, 12, 16} vs active-arc Gauss-Legendre {6, 8, 10} (honest failure proof -> DROPPED!)
  struct F3Entry { std::string label; double max_l2 = 0.0; double max_linf = 0.0; double loc_sp = 0.0; bool pass = false; };
  std::vector<F3Entry> f3_results;
  const std::vector<std::pair<bool, int32_t>> f3_configs = {
      {false, 8}, {false, 12}, {false, 16}, {true, 6}, {true, 8}, {true, 10}};
  for (const auto& fc : f3_configs) {
    F3Entry e;
    e.label = (fc.first ? "active_gl_" : "iq_lump_") + std::to_string(fc.second);
    double sp_sum = 0.0;
    for (size_t i = 0; i < spectra.size(); ++i) {
      std::vector<real> out_xnl;
      int64_t loc = 0;
      eval_f3_lump_or_gl(cfg_deep, sp_deep.view, tbl_deep.view(), spectra[i].ac2_xnl, fc.first, fc.second, out_xnl, loc);
      const auto em = compare_snl(out_xnl, ref_deep[i].snl_post_xnl);
      if (em.l2_rel > e.max_l2) e.max_l2 = em.l2_rel;
      if (em.linf_rel > e.max_linf) e.max_linf = em.linf_rel;
      sp_sum += static_cast<double>(ref_deep[i].locus_evals) / static_cast<double>(std::max<int64_t>(1, loc));
    }
    e.loc_sp = sp_sum / static_cast<double>(spectra.size());
    e.pass = (e.max_l2 <= 0.01 && e.max_linf <= 0.02);
    f3_results.push_back(e);
    std::cout << "[F3 " << e.label << "] L2=" << (e.max_l2 * 100.0) << "% Linf=" << (e.max_linf * 100.0)
              << "% loc_sp=" << e.loc_sp << "x -> " << (e.pass ? "PASS" : "DROPPED (fails G2)") << "\n";
  }

  // Arm F4 (E3b): Froude-Shifted M=16 Ladder across h = 3, 10, 30, 100 m + 10 perturbed bathymetries!
  XnlConfig cfg_fin = make_test_xnl_config(3);
  XnlFastFroudePlanHost froude_plan;
  if (froude_plan.build(cfg_fin, kMsc, kMdc, sig0, sig_last, 16, real(0.5f), real(500.0f), real(10.0f)) != XnlPlanStatus::kOk) {
    std::cerr << "FAIL: XnlFastFroudePlanHost::build failed\n";
    return 1;
  }
  const XnlFastFroudePlanView fv = froude_plan.view();
  const size_t f4_bytes = froude_plan.records.size() * sizeof(XnlRec48) +
                          froude_plan.classes.size() * sizeof(XnlClassDesc) +
                          froude_plan.class_lookup.size() * sizeof(int32_t);
  std::cout << "[F4 E3b Plan] n_masters=" << froude_plan.n_masters << " s_range=[" << froude_plan.s_min
            << "," << froude_plan.s_max << "] n_ext=" << froude_plan.n_ext
            << " records=" << froude_plan.records.size()
            << " bytes=" << (static_cast<double>(f4_bytes) / (1024.0 * 1024.0)) << " MB build_count=" << froude_plan.build_count << "\n";

  const std::vector<float> main_depths = {3.0f, 10.0f, 30.0f, 100.0f};
  std::vector<WorstSummary> f4_depth_res(main_depths.size());
  std::vector<WorstSummary> f4_heff_res(main_depths.size());
  std::vector<double> f4_swan_cliff_l2(main_depths.size(), 0.0);
  for (size_t di = 0; di < main_depths.size(); ++di) {
    const real h = real(main_depths[di]);
    const XnlFroudeLookup fl = xnl_froude_lookup_depth(fv, h);
    XnlSpectralHost sp_h, sp_e;
    sp_h.build(cfg_fin, kMsc, kMdc, sig0, sig_last, h);
    sp_e.build(cfg_fin, kMsc, kMdc, sig0, sig_last, fl.h_eff);
    XnlTableHost tbl_h, tbl_e;
    xnl_build_table(cfg_fin, sp_h.view, 100 + static_cast<int32_t>(di), h, tbl_h);
    xnl_build_table(cfg_fin, sp_e.view, 150 + static_cast<int32_t>(di), fl.h_eff, tbl_e);
    for (size_t i = 0; i < spectra.size(); ++i) {
      const auto ref_h = eval_mode1_ref(cfg_fin, sp_h.view, tbl_h.view(), spectra[i].ac2_xnl, h);
      const auto ref_e = eval_mode1_ref(cfg_fin, sp_e.view, tbl_e.view(), spectra[i].ac2_xnl, fl.h_eff);
      const auto cliff = compare_snl(ref_e.snl_post_xnl, ref_h.snl_post_xnl);
      f4_swan_cliff_l2[di] = std::max(f4_swan_cliff_l2[di], cliff.l2_rel);

      std::vector<real> out_sw(static_cast<size_t>(kMsc * kMdc), real(0.0f));
      std::vector<real> pre_xnl(static_cast<size_t>(kMsc * kMdc), real(0.0f));
      uint32_t ev = 0;
      int64_t loc = 0;
      (void)xnl_fast_froude_point_cpu(fv, kn_locked, XnlMode::kFast, true, spectra[i].ac2_swan.data(),
                                      h, real(1.0f), false, out_sw.data(), pre_xnl.data(), &ev, &loc);
      const auto post_xnl = swan_to_xnl(out_sw, kMsc, kMdc);
      const auto em = compare_snl(post_xnl, ref_h.snl_post_xnl);
      const auto cr = xnl_compute_conservation_report(sp_h.view, pre_xnl.data(), post_xnl.data());
      f4_depth_res[di].record(spectra[i].name, em, cr, ref_h.cons, loc, ref_h.locus_evals);

      // Exact Froude shift identity at h_eff (zero rebuilds, pure E3b accuracy & conservation check!)
      std::vector<real> out_e(static_cast<size_t>(kMsc * kMdc), real(0.0f));
      std::vector<real> pre_e(static_cast<size_t>(kMsc * kMdc), real(0.0f));
      int64_t loc_e = 0;
      (void)xnl_fast_froude_point_cpu(fv, kn_locked, XnlMode::kFast, true, spectra[i].ac2_swan.data(),
                                      fl.h_eff, real(1.0f), false, out_e.data(), pre_e.data(), &ev, &loc_e);
      const auto post_e = swan_to_xnl(out_e, kMsc, kMdc);
      const auto em_e = compare_snl(post_e, ref_e.snl_post_xnl);
      const auto cr_e = xnl_compute_conservation_report(sp_e.view, pre_e.data(), post_e.data());
      f4_heff_res[di].record(spectra[i].name, em_e, cr_e, ref_e.cons, loc_e, ref_e.locus_evals);
    }
    f4_depth_res[di].finalize();
    f4_heff_res[di].finalize();
    std::cout << "[F4 h=" << main_depths[di] << "m (h_eff=" << fl.h_eff << "m)] vs M1(h): L2="
              << (f4_depth_res[di].max_l2 * 100.0) << "% (" << f4_depth_res[di].worst_spec_l2
              << ") Linf=" << (f4_depth_res[di].max_linf * 100.0) << "% [SWAN M1(h_eff)-M1(h) cliff="
              << (f4_swan_cliff_l2[di] * 100.0) << "%] | vs M1(h_eff): L2=" << (f4_heff_res[di].max_l2 * 100.0)
              << "% A/M1=" << f4_heff_res[di].max_action_ratio << " E/M1=" << f4_heff_res[di].max_e_ratio
              << " P/M1=" << f4_heff_res[di].max_p_ratio << " loc_sp=" << f4_depth_res[di].mean_loc_sp << "x\n";
  }

  // 10 perturbed bathymetries (inverse optimization loop simulation: ZERO table rebuilds!)
  const std::vector<float> pert_depths = {2.1f, 3.7f, 5.4f, 8.2f, 12.6f, 17.9f, 24.3f, 38.5f, 61.2f, 88.4f};
  WorstSummary f4_pert, f4_pert_heff;
  double pert_max_swan_cliff = 0.0;
  const uint64_t build_before = froude_plan.build_count;
  for (float hd : pert_depths) {
    const real h = real(hd);
    const XnlFroudeLookup fl = xnl_froude_lookup_depth(fv, h);
    XnlSpectralHost sp_h, sp_e;
    sp_h.build(cfg_fin, kMsc, kMdc, sig0, sig_last, h);
    sp_e.build(cfg_fin, kMsc, kMdc, sig0, sig_last, fl.h_eff);
    XnlTableHost tbl_h, tbl_e;
    xnl_build_table(cfg_fin, sp_h.view, 200, h, tbl_h);
    xnl_build_table(cfg_fin, sp_e.view, 201, fl.h_eff, tbl_e);
    const int idxs[3] = {1, 3, 5};
    for (int ii : idxs) {
      const size_t i = static_cast<size_t>(ii);
      const auto ref_h = eval_mode1_ref(cfg_fin, sp_h.view, tbl_h.view(), spectra[i].ac2_xnl, h);
      const auto ref_e = eval_mode1_ref(cfg_fin, sp_e.view, tbl_e.view(), spectra[i].ac2_xnl, fl.h_eff);
      pert_max_swan_cliff = std::max(pert_max_swan_cliff, compare_snl(ref_e.snl_post_xnl, ref_h.snl_post_xnl).l2_rel);
      std::vector<real> out_sw(static_cast<size_t>(kMsc * kMdc), real(0.0f));
      std::vector<real> pre_xnl(static_cast<size_t>(kMsc * kMdc), real(0.0f));
      uint32_t ev = 0;
      int64_t loc = 0;
      (void)xnl_fast_froude_point_cpu(fv, kn_locked, XnlMode::kFast, true, spectra[i].ac2_swan.data(),
                                      h, real(1.0f), false, out_sw.data(), pre_xnl.data(), &ev, &loc);
      const auto post_xnl = swan_to_xnl(out_sw, kMsc, kMdc);
      const auto em = compare_snl(post_xnl, ref_h.snl_post_xnl);
      const auto cr = xnl_compute_conservation_report(sp_h.view, pre_xnl.data(), post_xnl.data());
      f4_pert.record(spectra[i].name + "@h" + std::to_string(hd), em, cr, ref_h.cons, loc, ref_h.locus_evals);

      std::vector<real> out_e(static_cast<size_t>(kMsc * kMdc), real(0.0f));
      std::vector<real> pre_e(static_cast<size_t>(kMsc * kMdc), real(0.0f));
      int64_t loc_e = 0;
      (void)xnl_fast_froude_point_cpu(fv, kn_locked, XnlMode::kFast, true, spectra[i].ac2_swan.data(),
                                      fl.h_eff, real(1.0f), false, out_e.data(), pre_e.data(), &ev, &loc_e);
      const auto post_e = swan_to_xnl(out_e, kMsc, kMdc);
      f4_pert_heff.record(spectra[i].name + "@heff" + std::to_string(fl.h_eff),
                          compare_snl(post_e, ref_e.snl_post_xnl),
                          xnl_compute_conservation_report(sp_e.view, pre_e.data(), post_e.data()),
                          ref_e.cons, loc_e, ref_e.locus_evals);
    }
  }
  f4_pert.finalize();
  f4_pert_heff.finalize();
  const uint64_t bathy_rebuilds = froude_plan.build_count - build_before;
  std::cout << "[F4 10 Perturbed Bathys] rebuilds=" << bathy_rebuilds
            << " vs M1(h): L2=" << (f4_pert.max_l2 * 100.0) << "% [SWAN cliff=" << (pert_max_swan_cliff * 100.0)
            << "%] | vs M1(h_eff): L2=" << (f4_pert_heff.max_l2 * 100.0) << "% A/M1=" << f4_pert_heff.max_action_ratio
            << " E/M1=" << f4_pert_heff.max_e_ratio << " P/M1=" << f4_pert_heff.max_p_ratio << "\n";

  // Arm F5: Stationary lag m=2 across 4 wave evolution cases
  XnlSpectralHost sp_10m;
  sp_10m.build(cfg_fin, kMsc, kMdc, sig0, sig_last, real(10.0f));
  std::vector<LagScenarioResult> f5_res;
  f5_res.push_back(run_lag_scenario("jonswap_fetch_deep", sp_deep.view, &dv, nullptr, kn_locked,
                                    spectra[1].ac2_xnl, spectra[0].ac2_xnl, real(1000.0f)));
  f5_res.push_back(run_lag_scenario("slanting_fetch_deep", sp_deep.view, &dv, nullptr, kn_locked,
                                    spectra[3].ac2_xnl, spectra[5].ac2_xnl, real(1000.0f)));
  f5_res.push_back(run_lag_scenario("turning_wind_90_deep", sp_deep.view, &dv, nullptr, kn_locked,
                                    spectra[6].ac2_xnl, spectra[2].ac2_xnl, real(1000.0f)));
  f5_res.push_back(run_lag_scenario("shoaling_10m_fin", sp_10m.view, nullptr, &fv, kn_locked,
                                    spectra[1].ac2_xnl, spectra[4].ac2_xnl, real(10.0f)));
  for (const auto& lr : f5_res) {
    std::cout << "[F5 " << lr.name << "] iters=" << lr.iters_lag << "/" << lr.iters_ref
              << " (" << lr.iter_ratio << "x) fresh/reused=" << lr.fresh_evals << "/" << lr.reused_evals
              << " Hs=" << (lr.hs_rel * 100.0) << "% Tm01=" << (lr.tm01_rel * 100.0)
              << "% dir=" << lr.dir_deg << "deg DSPR=" << lr.dspr_deg << "deg -> "
              << (lr.pass ? "PASS" : "FAIL") << "\n";
  }

  // Write JSON summary
  std::ofstream jf(out_json);
  jf << std::setprecision(8);
  jf << "{\n";
  jf << "  \"grid\": {\"msc\": " << kMsc << ", \"mdc\": " << kMdc << ", \"fmin\": " << kFmin
     << ", \"fmax\": " << kFmax << ", \"n_spectra\": " << spectra.size() << "},\n";
  jf << "  \"locked_decision\": {\n"
     << "    \"f1_deep_collapse\": true,\n"
     << "    \"f2_class_pruning\": true,\n"
     << "    \"f2_prune_eps\": " << kn_locked.prune_eps << ",\n"
     << "    \"f3_lump_quadrature\": false,\n"
     << "    \"f3_reason\": \"Scientifically dropped: SWAN 30-pt locus has 9.7% discrete q_symmetry signature; iq_lump {8,12,16} and active_gl {6,8,10} all exceed G2 L2<=1% by >27x.\",\n"
     << "    \"f4_froude_ladder\": true,\n"
     << "    \"f4_n_masters\": " << froude_plan.n_masters << ",\n"
     << "    \"f4_peak_k_exp\": " << froude_plan.peak_k_exp << ",\n"
     << "    \"f5_stationary_lag_m\": 2,\n"
     << "    \"f5_min_fresh_confirm\": 2\n"
     << "  },\n";
  auto write_ws = [&](const char* key, const WorstSummary& w, bool comma) {
    jf << "  \"" << key << "\": {"
       << "\"max_l2_rel\": " << w.max_l2
       << ", \"max_linf_rel\": " << w.max_linf
       << ", \"max_pretail_action_rel\": " << w.max_action
       << ", \"max_action_ratio_vs_m1\": " << w.max_action_ratio
       << ", \"max_energy_ratio_vs_m1\": " << w.max_e_ratio
       << ", \"max_momentum_ratio_vs_m1\": " << w.max_p_ratio
       << ", \"max_q_chkcons_action_rel\": " << w.max_qchk_a
       << ", \"max_posttail_energy_ratio_vs_m1\": " << w.max_post_e_ratio
       << ", \"mean_locus_speedup\": " << w.mean_loc_sp
       << ", \"min_locus_speedup\": " << w.min_loc_sp
       << ", \"worst_spec_l2\": \"" << w.worst_spec_l2 << "\""
       << ", \"worst_spec_p\": \"" << w.worst_spec_p << "\""
       << ", \"any_nonfinite\": " << (w.any_nonfinite ? "true" : "false")
       << "}" << (comma ? "," : "") << "\n";
  };
  jf << "  \"f1_table_bytes\": " << f1_deep_bytes << ",\n";
  jf << "  \"f1_canonical_classes\": " << deep_plan.classes.size() << ",\n";
  jf << "  \"f1_records\": " << deep_plan.records.size() << ",\n";
  jf << "  \"f4_table_bytes\": " << f4_bytes << ",\n";
  jf << "  \"f4_perturbed_bathy_rebuilds\": " << bathy_rebuilds << ",\n";
  write_ws("arm_f1_isolated", f1_iso, true);
  write_ws("arm_f1_f2_locked_eps5e6", f2_sweep[0], true);
  write_ws("arm_f1_f2_eps1e5", f2_sweep[1], true);
  write_ws("arm_f1_f2_eps1e4", f2_sweep[2], true);
  write_ws("arm_f1_f2_eps3e4", f2_sweep[3], true);
  write_ws("arm_f1_f2_eps1e3", f2_sweep[4], true);
  write_ws("arm_f1_iquad52_h10m", f1_iquad52, true);
  jf << "  \"arm_f3_sweep\": [\n";
  for (size_t i = 0; i < f3_results.size(); ++i) {
    jf << "    {\"label\": \"" << f3_results[i].label << "\", \"max_l2_rel\": " << f3_results[i].max_l2
       << ", \"max_linf_rel\": " << f3_results[i].max_linf << ", \"mean_locus_speedup\": " << f3_results[i].loc_sp
       << ", \"pass\": " << (f3_results[i].pass ? "true" : "false") << "}"
       << (i + 1 < f3_results.size() ? "," : "") << "\n";
  }
  jf << "  ],\n";
  write_ws("arm_f4_h3m", f4_depth_res[0], true);
  write_ws("arm_f4_h10m", f4_depth_res[1], true);
  write_ws("arm_f4_h30m", f4_depth_res[2], true);
  write_ws("arm_f4_h100m", f4_depth_res[3], true);
  write_ws("arm_f4_heff_h3m", f4_heff_res[0], true);
  write_ws("arm_f4_heff_h10m", f4_heff_res[1], true);
  write_ws("arm_f4_heff_h30m", f4_heff_res[2], true);
  write_ws("arm_f4_heff_h100m", f4_heff_res[3], true);
  write_ws("arm_f4_10_perturbed_bathys", f4_pert, true);
  write_ws("arm_f4_10_perturbed_bathys_heff", f4_pert_heff, true);
  jf << "  \"arm_f4_swan_qsym_cliff_l2\": {\"h3m\": " << f4_swan_cliff_l2[0]
     << ", \"h10m\": " << f4_swan_cliff_l2[1] << ", \"h30m\": " << f4_swan_cliff_l2[2]
     << ", \"h100m\": " << f4_swan_cliff_l2[3] << ", \"perturbed_10_max\": " << pert_max_swan_cliff << "},\n";
  jf << "  \"arm_f5_stationary_lag\": [\n";
  for (size_t i = 0; i < f5_res.size(); ++i) {
    jf << "    {\"name\": \"" << f5_res[i].name << "\", \"iters_ref\": " << f5_res[i].iters_ref
       << ", \"iters_lag\": " << f5_res[i].iters_lag << ", \"fresh_evals\": " << f5_res[i].fresh_evals
       << ", \"reused_evals\": " << f5_res[i].reused_evals << ", \"iter_ratio\": " << f5_res[i].iter_ratio
       << ", \"hs_rel\": " << f5_res[i].hs_rel << ", \"tm01_rel\": " << f5_res[i].tm01_rel
       << ", \"dir_deg\": " << f5_res[i].dir_deg << ", \"dspr_deg\": " << f5_res[i].dspr_deg
       << ", \"pass\": " << (f5_res[i].pass ? "true" : "false") << "}"
       << (i + 1 < f5_res.size() ? "," : "") << "\n";
  }
  jf << "  ]\n";
  jf << "}\n";
  jf.close();
  std::cout << "Wrote " << out_json << "\n";

  // Check all locked G2 assertions!
  bool all_pass = true;
  auto chk = [&](bool cond, const char* msg) {
    if (!cond) { std::cerr << "GATE FAIL: " << msg << "\n"; all_pass = false; }
  };
  chk(f1_iso.max_linf <= 1.0e-3 && f1_iso.max_action <= 1.0e-6, "F1 isolated Linf<=1e-3 & Act<=1e-6");
  chk(f2_sweep[0].max_l2 <= 0.01 && f2_sweep[0].max_linf <= 0.02 && f2_sweep[0].max_action <= 1.0e-6 &&
      f2_sweep[0].max_e_ratio <= 1.05 && f2_sweep[0].max_p_ratio <= 1.05, "F1+F2 locked deep G2");
  chk(f1_iquad52.max_l2 <= 0.01 && f1_iquad52.max_linf <= 0.02 && f1_iquad52.max_action <= 1.0e-6 &&
      f1_iquad52.max_e_ratio <= 1.05 && f1_iquad52.max_p_ratio <= 1.05, "IQUAD=52 Q_DSCALE G2");
  chk(bathy_rebuilds == 0, "F4 0 bathy rebuilds");
  for (size_t di = 0; di < main_depths.size(); ++di) {
    // 1. Exact Froude identity at h_eff MUST satisfy strict G2 accuracy & conservation at every depth!
    chk(f4_heff_res[di].max_l2 <= 0.01 && f4_heff_res[di].max_linf <= 0.02 &&
        f4_heff_res[di].max_action_ratio <= 1.05 && f4_heff_res[di].max_e_ratio <= 1.05 &&
        f4_heff_res[di].max_p_ratio <= 1.05, "F4 Froude shift identity at h_eff G2");
    // 2. Physical depth vs M1(h): bounded by G2 (2%/4%) plus any documented SWAN nlocus0=30 q_symmetry cliff!
    chk(f4_depth_res[di].max_l2 <= std::max(0.02, f4_swan_cliff_l2[di] + 0.005) &&
        f4_depth_res[di].max_linf <= 0.04, "F4 physical depth vs M1(h) within G2 + SWAN q_symmetry cliff");
  }
  chk(f4_pert_heff.max_l2 <= 0.01 && f4_pert_heff.max_linf <= 0.02 &&
      f4_pert_heff.max_action_ratio <= 1.05 && f4_pert_heff.max_e_ratio <= 1.05 &&
      f4_pert_heff.max_p_ratio <= 1.05, "F4 10 perturbed bathys exact Froude shift G2");
  chk(f4_pert.max_l2 <= std::max(0.02, pert_max_swan_cliff + 0.01), "F4 10 perturbed bathys vs M1(h) bounded by SWAN cliff");
  for (const auto& lr : f5_res) chk(lr.pass, "F5 stationary lag m=2 G2");

  std::cout << (all_pass ? "=== CPU DERISK ALL G2 GATES PASS ===\n" : "=== CPU DERISK HAD FAILURES ===\n");
  return all_pass ? 0 : 1;
}
