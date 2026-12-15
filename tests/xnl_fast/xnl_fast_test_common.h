// Shared test fixtures, 10 diverse wave spectra, exact Mode-1 serial reference wrapper,
// conservation triplet comparator, and integral wave parameter evaluator for Lane C (xnl-fast-mode).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_fast_cuda.cuh"
#include "phys/xnl/xnl_fast_plan.h"
#include "phys/xnl/xnl_plan_contract.h"
#include "phys/xnl/xnl_tables.h"
#include "phys/xnl/xnl_types.h"
#include "point/m1pos_xnl_contract.h"

namespace swg_xnl_fast_test {

using namespace swg;
using namespace swg::phys::xnl;

constexpr int32_t kMsc = 31;
constexpr int32_t kMdc = 36;
constexpr float kFmin = 0.04f;
constexpr float kFmax = 1.00f;
constexpr float kGrav = 9.81f;
constexpr float kPi = 3.1415927410125732421875f;  // exact SWAN FP32 PI

struct SpectrumCase {
  std::string name;
  std::vector<real> ac2_xnl;   // layout: ia * nkq + ik (A(sigma, theta))
  std::vector<real> ac2_swan;  // layout: ik * naq + ia (SWAN native)
};

inline std::vector<real> xnl_to_swan(const std::vector<real>& xnl_v, int32_t nkq, int32_t naq) {
  std::vector<real> sw(static_cast<size_t>(nkq * naq), real(0.0f));
  for (int32_t ik = 0; ik < nkq; ++ik) {
    for (int32_t ia = 0; ia < naq; ++ia) {
      sw[static_cast<size_t>(ik * naq + ia)] = xnl_v[static_cast<size_t>(ia * nkq + ik)];
    }
  }
  return sw;
}

inline std::vector<real> swan_to_xnl(const std::vector<real>& sw, int32_t nkq, int32_t naq) {
  std::vector<real> xv(static_cast<size_t>(nkq * naq), real(0.0f));
  for (int32_t ik = 0; ik < nkq; ++ik) {
    for (int32_t ia = 0; ia < naq; ++ia) {
      xv[static_cast<size_t>(ia * nkq + ik)] = sw[static_cast<size_t>(ik * naq + ia)];
    }
  }
  return xv;
}

inline std::vector<real> make_jonswap_xnl(const XnlSpectralView& sp, double fp, double gamma, double hs_target,
                                          double th0_deg, double spread_pow, double iso_floor = 0.0) {
  const int32_t nkq = sp.nkq;
  const int32_t naq = sp.naq;
  std::vector<double> e2d(static_cast<size_t>(nkq * naq), 0.0);
  const double th0 = th0_deg * (static_cast<double>(kPi) / 180.0);

  for (int32_t ik = 0; ik < nkq; ++ik) {
    const double f = static_cast<double>(sp.q_f[ik]);
    const double sigma_j = (f <= fp) ? 0.07 : 0.09;
    const double r = std::exp(-0.5 * std::pow((f - fp) / (sigma_j * fp), 2.0));
    const double pm = std::pow(fp / f, 5.0) * std::exp(-1.25 * std::pow(fp / f, 4.0));
    const double ef = pm * std::pow(gamma, r);

    double dsum = 0.0;
    std::vector<double> dval(static_cast<size_t>(naq), 0.0);
    for (int32_t ia = 0; ia < naq; ++ia) {
      const double dth = static_cast<double>(sp.q_a[ia]) - th0;
      const double c = std::cos(0.5 * dth);
      double w = std::pow(std::fabs(c), 2.0 * spread_pow);
      if (std::cos(dth) <= 0.0 && spread_pow >= 2.0) w *= 0.05;
      w += iso_floor;
      dval[static_cast<size_t>(ia)] = w;
      dsum += w * static_cast<double>(sp.q_delta);
    }
    for (int32_t ia = 0; ia < naq; ++ia) {
      e2d[static_cast<size_t>(ia * nkq + ik)] = ef * (dval[static_cast<size_t>(ia)] / std::max(dsum, 1e-30));
    }
  }

  double m0 = 0.0;
  for (int32_t ik = 0; ik < nkq; ++ik) {
    for (int32_t ia = 0; ia < naq; ++ia) {
      m0 += e2d[static_cast<size_t>(ia * nkq + ik)] * static_cast<double>(sp.q_df[ik]) *
            static_cast<double>(sp.q_delta);
    }
  }
  const double scale = ((hs_target * hs_target) / 16.0) / std::max(m0, 1e-30);
  std::vector<real> out(static_cast<size_t>(nkq * naq), real(0.0f));
  const double two_pi = 2.0 * static_cast<double>(kPi);
  for (int32_t ik = 0; ik < nkq; ++ik) {
    const double sig = static_cast<double>(sp.q_sig[ik]);
    for (int32_t ia = 0; ia < naq; ++ia) {
      const double e_fth = e2d[static_cast<size_t>(ia * nkq + ik)] * scale;
      out[static_cast<size_t>(ia * nkq + ik)] = static_cast<real>(e_fth / (two_pi * sig));
    }
  }
  return out;
}

inline std::vector<SpectrumCase> build_10_spectra(const XnlSpectralView& sp) {
  std::vector<SpectrumCase> cases;
  auto add_vec = [](const std::vector<real>& a, const std::vector<real>& b) {
    std::vector<real> r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + b[i];
    return r;
  };
  auto push = [&](const std::string& name, std::vector<real> xnl_v) {
    SpectrumCase sc;
    sc.name = name;
    sc.ac2_swan = xnl_to_swan(xnl_v, sp.nkq, sp.naq);
    sc.ac2_xnl = std::move(xnl_v);
    cases.push_back(std::move(sc));
  };
  push("jonswap_g1.0_pm", make_jonswap_xnl(sp, 0.14, 1.0, 2.5, 0.0, 2.0));
  push("jonswap_g3.3_std", make_jonswap_xnl(sp, 0.14, 3.3, 2.5, 25.0, 4.0));
  push("jonswap_g7.0_sharp", make_jonswap_xnl(sp, 0.20, 7.0, 1.8, 0.0, 6.0));
  push("narrow_swell", make_jonswap_xnl(sp, 0.08, 5.0, 2.0, 40.0, 20.0));
  push("broad_dir_sea", make_jonswap_xnl(sp, 0.12, 1.5, 3.0, 15.0, 1.0, 0.15));
  push("bimodal_ortho",
       add_vec(make_jonswap_xnl(sp, 0.08, 4.0, 1.8, 0.0, 12.0),
               make_jonswap_xnl(sp, 0.22, 3.3, 1.5, 90.0, 4.0)));
  push("turning_wind_90",
       add_vec(make_jonswap_xnl(sp, 0.12, 3.3, 2.0, 0.0, 6.0),
               make_jonswap_xnl(sp, 0.35, 3.3, 1.0, 90.0, 4.0)));
  push("tail_edge_peak", make_jonswap_xnl(sp, 0.55, 3.3, 0.6, 30.0, 4.0));
  push("low_freq_wrap", make_jonswap_xnl(sp, 0.055, 3.3, 3.0, 175.0, 6.0));
  push("bimodal_opposing",
       add_vec(make_jonswap_xnl(sp, 0.10, 3.3, 1.8, 350.0, 8.0),
               make_jonswap_xnl(sp, 0.18, 3.3, 1.4, 170.0, 4.0)));
  return cases;
}

struct ErrMetrics {
  double l2_rel = 0.0;
  double linf_rel = 0.0;
  double max_ref = 0.0;
  bool any_nonfinite = false;
};

inline ErrMetrics compare_snl(const std::vector<real>& test, const std::vector<real>& ref) {
  double num2 = 0.0, den2 = 0.0, linf = 0.0, maxr = 0.0;
  bool nonfin = false;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double t = static_cast<double>(test[i]);
    const double r = static_cast<double>(ref[i]);
    if (!std::isfinite(t) || !std::isfinite(r)) nonfin = true;
    const double d = std::fabs(t - r);
    num2 += d * d;
    den2 += r * r;
    if (d > linf) linf = d;
    if (std::fabs(r) > maxr) maxr = std::fabs(r);
  }
  ErrMetrics m;
  m.l2_rel = (den2 > 0.0) ? std::sqrt(num2 / den2) : 0.0;
  m.linf_rel = (maxr > 0.0) ? (linf / maxr) : 0.0;
  m.max_ref = maxr;
  m.any_nonfinite = nonfin;
  return m;
}

struct WaveIntegrals {
  double hs = 0.0;
  double tm01 = 0.0;
  double mean_dir_deg = 0.0;
  double dspr_deg = 0.0;
};

inline WaveIntegrals compute_wave_integrals(const XnlSpectralView& sp, const std::vector<real>& ac2_xnl) {
  double m0 = 0.0, m1 = 0.0, cx = 0.0, cy = 0.0;
  for (int32_t ik = 0; ik < sp.nkq; ++ik) {
    const double sig = static_cast<double>(sp.q_sig[ik]);
    const double f = static_cast<double>(sp.q_f[ik]);
    const double w = static_cast<double>(sp.q_dsig[ik]) * static_cast<double>(sp.q_delta);
    for (int32_t ia = 0; ia < sp.naq; ++ia) {
      const double a = std::max(0.0, static_cast<double>(ac2_xnl[static_cast<size_t>(ia * sp.nkq + ik)]));
      const double e = a * sig;  // E(sig, th) = A(sig, th) * sig
      m0 += e * w;
      m1 += e * f * w;
      cx += e * std::cos(static_cast<double>(sp.q_a[ia])) * w;
      cy += e * std::sin(static_cast<double>(sp.q_a[ia])) * w;
    }
  }
  WaveIntegrals wi{};
  wi.hs = 4.0 * std::sqrt(std::max(m0, 0.0));
  wi.tm01 = (m1 > 1e-30) ? (m0 / m1) : 0.0;
  const double r = (m0 > 1e-30) ? std::min(1.0, std::hypot(cx, cy) / m0) : 0.0;
  wi.mean_dir_deg = std::atan2(cy, cx) * (180.0 / static_cast<double>(kPi));
  wi.dspr_deg = std::sqrt(std::max(0.0, 2.0 * (1.0 - r))) * (180.0 / static_cast<double>(kPi));
  return wi;
}

inline double angle_diff_deg(double a, double b) {
  double d = std::fmod(a - b + 540.0, 360.0) - 180.0;
  return std::fabs(d);
}

struct Mode1EvalResult {
  std::vector<real> snl_post_xnl;
  std::vector<real> snl_pre_xnl;
  XnlConservationReport cons{};
  int64_t locus_evals = 0;
};

inline XnlConfig make_test_xnl_config(int32_t iquad_123) {
  return xnl_make_config(iquad_123, 3, real(kGrav), real(-4.0f), real(0.05f), real(0.0f),
                         real(360.0f * static_cast<float>(kMdc - 1) / static_cast<float>(kMdc)), real(kPi));
}

inline int32_t table_slot_for(const XnlTableView& tbl, int32_t nkq, int32_t ik1, int32_t ik3, int32_t amem) {
  const int32_t kmem = (ik3 - ik1 + 1) - (ik1 - 2 * nkq - 2) * (ik1 - 1) / 2;
  return (kmem - 1) * tbl.maq + (amem - 1);
}

// Exact Mode-1 serial reference (bit-exact to pinned serial SWAN 41.51 bbd80445) + pre-tail capture.
inline Mode1EvalResult eval_mode1_ref(const XnlConfig& cfg, const XnlSpectralView& sp,
                                      const XnlTableView& tbl, const std::vector<real>& ac2_xnl,
                                      real depth) {
  Mode1EvalResult res{};
  const int32_t nbins = sp.nkq * sp.naq;
  res.snl_post_xnl.assign(static_cast<size_t>(nbins), real(0.0f));
  res.snl_pre_xnl.assign(static_cast<size_t>(nbins), real(0.0f));

  // Pre-tail capture (iq_tail = 0, iq_dscale = 0)
  XnlConfig cfg_pre = cfg;
  cfg_pre.iq_tail = 0;
  cfg_pre.iq_dscale = 0;
  std::vector<real> tmp_nspec(static_cast<size_t>(nbins), real(0.0f));
  std::vector<real> tmp_cg(static_cast<size_t>(sp.nkq), real(0.0f));
  std::vector<real> tmp_dsig(static_cast<size_t>(sp.nkq), real(0.0f));
  (void)xnl_main_point_serial(cfg_pre, sp, tbl, ac2_xnl.data(), sp.q_sig, sp.q_a, depth, real(1.0f),
                              tmp_nspec.data(), tmp_cg.data(), tmp_dsig.data(), res.snl_pre_xnl.data(), nullptr);

  // Full Mode 1 (with iq_tail & iq_dscale as configured)
  (void)xnl_main_point_serial(cfg, sp, tbl, ac2_xnl.data(), sp.q_sig, sp.q_a, depth, real(1.0f),
                              tmp_nspec.data(), tmp_cg.data(), tmp_dsig.data(), res.snl_post_xnl.data(), nullptr);

  res.cons = xnl_compute_conservation_report(sp, res.snl_pre_xnl.data(), res.snl_post_xnl.data());

  // Count Mode-1 active locus evaluations (for apples-to-apples CPU algorithmic work ratio)
  int64_t loc = 0;
  real qn_max = real(-1.0e38f);
  for (int32_t ia = 0; ia < sp.naq; ++ia) {
    for (int32_t ik = 0; ik < sp.nkq; ++ik) {
      const real v = tmp_nspec[static_cast<size_t>(ia * sp.nkq + ik)];
      if (v > qn_max) qn_max = v;
    }
  }
  for (int32_t ik1 = 1; ik1 <= sp.nkq; ++ik1) {
    for (int32_t ik3 = ik1; ik3 <= sp.nkq; ++ik3) {
      if (sp.q_k[ik3 - 1] / sp.q_k[ik1 - 1] > cfg.qf_krat) continue;
      const real qn_min = cfg.qf_frac * qn_max * sp.q_kpow[ik3 - 1];
      for (int32_t ia1 = 1; ia1 <= sp.naq; ++ia1) {
        const real qn1 = tmp_nspec[static_cast<size_t>((ia1 - 1) * sp.nkq + (ik1 - 1))];
        for (int32_t ia3 = 1; ia3 <= sp.naq; ++ia3) {
          if (ik1 == ik3 && ia1 == ia3) continue;
          const real qn3 = tmp_nspec[static_cast<size_t>((ia3 - 1) * sp.nkq + (ik3 - 1))];
          if (qn1 < qn_min && qn3 < qn_min) continue;
          int32_t id = ia3 - ia1;
          if (id < 0) id += sp.naq;
          const int32_t am = (id <= sp.naq / 2) ? (id + 1) : (sp.naq - id + 1);
          const int32_t slot = table_slot_for(tbl, sp.nkq, ik1, ik3, am);
          loc += tbl.quad_nloc[static_cast<size_t>(slot)];
        }
      }
    }
  }
  res.locus_evals = loc;
  return res;
}

// Pre-registered ratio helper matching tests/tolerances/xnl_fast.yaml:25-27
// (floor = 1e-4 for zero-crossing E / symmetry-zero axis P; floor = 1e-6 for Action).
inline double ratio_with_floor(double num, double den, double floor_val = 1.0e-4) {
  const double d = std::max(den, floor_val);
  return num / d;
}

inline double ratio_or_1(double num, double den) {
  return ratio_with_floor(num, den, 1.0e-4);
}

}  // namespace swg_xnl_fast_test
