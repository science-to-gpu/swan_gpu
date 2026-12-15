// CPU verification harness for ADR-0008 Mode-1 Strict 2-Ring & Pull-P WRT Engine (lane xnl-strict-core).
//
// Proves:
//   1. 0 IEEE-754 bit diffs across IQUAD=51/52/53 (MSC=15/MDC=24 + MSC=31/MDC=36) vs xnl_main_point_serial
//      AND (with --fortran-ref) directly vs pinned serial SWAN 41.51 bbd80445 compiled *.o oracle outputs!
//   2. Wrapped theta-peak (0/360 deg boundary), local EMAX rescale (AC2 stays read-only!),
//      IQUAD=53 >= 50 finite-depth keys with repeated & permuted raw depths (exact first-raw-depth provenance),
//      dead-tail elision vs full pre-tail (iq_tail=0), multi-case batching, OpenMP 1T==4T plan determinism,
//      and deep 31x36 plan build latency <= 50 ms.
//   3. Fail-closed admission: iq_search!=0, iq_grid!=3, iq_sym!=1, nkq/naq>255, tight VRAM cap, depth<depmin.
//   4. All 4 new crown mutants + all 9 WRT legacy mutants KILLED when kMutants=true AND 0 impact when kMutants=false!
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "math/bits.h"
#include "phys/xnl/xnl_2ring.h"
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_plan_build.h"
#include "phys/xnl/xnl_plan_contract.h"
#include "phys/xnl/xnl_tables.h"
#include "phys/xnl/xnl_types.h"

using namespace swg;
using namespace swg::phys::xnl;

namespace {

constexpr real kPiSwan = real(3.1415927410125732421875f);
constexpr real kGrav = real(9.81f);
constexpr real kDepMin = real(0.05f);
constexpr real kPwTail1 = real(4.0f);

struct TestStats {
  int32_t passed = 0;
  int32_t failed = 0;
  int64_t total_words_checked = 0;
  int64_t total_bit_diffs = 0;

  void check(bool ok, const char* name, const char* detail = "") {
    if (ok) {
      ++passed;
      std::printf("[PASS] %s%s%s\n", name, (detail && *detail) ? " — " : "", detail ? detail : "");
    } else {
      ++failed;
      std::printf("[FAIL] %s%s%s\n", name, (detail && *detail) ? " — " : "", detail ? detail : "");
    }
  }

  int64_t compare_bits(const real* got, const real* ref, size_t n, const char* name) {
    int64_t diffs = 0;
    uint32_t max_ulp = 0;
    size_t first_i = 0;
    uint32_t first_g = 0, first_r = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint32_t ug = math::detail::f32_to_u32(got[i]);
      const uint32_t ur = math::detail::f32_to_u32(ref[i]);
      if (ug != ur) {
        if (diffs == 0) {
          first_i = i;
          first_g = ug;
          first_r = ur;
        }
        ++diffs;
        const uint32_t ulp = (ug > ur) ? (ug - ur) : (ur - ug);
        if (ulp > max_ulp) max_ulp = ulp;
      }
    }
    total_words_checked += static_cast<int64_t>(n);
    total_bit_diffs += diffs;
    char buf[256];
    if (diffs == 0) {
      std::snprintf(buf, sizeof(buf), "0/%zu bit diffs", n);
      check(true, name, buf);
    } else {
      std::snprintf(buf, sizeof(buf), "%lld/%zu bit diffs (max_ulp=%u, first[%zu]: got=0x%08x ref=0x%08x)",
                    static_cast<long long>(diffs), n, max_ulp, first_i, first_g, first_r);
      check(false, name, buf);
    }
    return diffs;
  }
};

int64_t count_bit_diffs(const real* a, const real* b, size_t n) {
  int64_t diffs = 0;
  for (size_t i = 0; i < n; ++i) {
    if (math::detail::f32_to_u32(a[i]) != math::detail::f32_to_u32(b[i])) ++diffs;
  }
  return diffs;
}

void build_grid(int32_t msc, int32_t mdc, real fmin, real fmax,
                std::vector<real>& sigma, std::vector<real>& dir_rad) {
  sigma.resize(static_cast<size_t>(msc));
  const real q = std::pow(fmax / fmin, real(1.0f) / static_cast<real>(msc - 1));
  for (int32_t is = 0; is < msc; ++is) {
    sigma[static_cast<size_t>(is)] = real(2.0f) * kPiSwan * fmin * std::pow(q, static_cast<real>(is));
  }
  dir_rad.resize(static_cast<size_t>(mdc));
  const real ddir = real(2.0f) * kPiSwan / static_cast<real>(mdc);
  for (int32_t id = 0; id < mdc; ++id) {
    dir_rad[static_cast<size_t>(id)] = static_cast<real>(id) * ddir;
  }
}

// Deterministic directional JONSWAP + swell spectrum in SWAN (dir, sig) layout: out[is * mdc + id].
void fill_spectrum(int32_t mdc, int32_t msc, const real* spcsig, const real* dir_rad,
                   real fp_hz, real th0_rad, real spread_p, real scale, real swell_amp,
                   real* out_ac2) {
  for (int32_t is = 0; is < msc; ++is) {
    const real f = spcsig[is] / (real(2.0f) * kPiSwan);
    const real r = f / fp_hz;
    const real r4 = r * r * r * r;
    const real pm = std::exp(-1.25f / r4) / (r4 * r);
    const real sig_j = (f <= fp_hz) ? 0.07f : 0.09f;
    const real g_exp = std::exp(-0.5f * ((f - fp_hz) / (sig_j * fp_hz)) * ((f - fp_hz) / (sig_j * fp_hz)));
    const real ef = scale * pm * std::pow(3.3f, g_exp);
    const real f_sw = 0.095f;
    const real rs = f / f_sw;
    const real ef_sw = swell_amp * std::exp(-12.0f * (rs - 1.0f) * (rs - 1.0f));
    for (int32_t id = 0; id < mdc; ++id) {
      const real dth = dir_rad[id] - th0_rad;
      const real c = std::cos(0.5f * dth);
      const real d1 = std::pow(c * c, spread_p);
      const real dth2 = dir_rad[id] - (th0_rad + 0.9f);
      const real c2 = std::cos(0.5f * dth2);
      const real d2 = std::pow(c2 * c2, 4.0f);
      const real e2d = ef * d1 + ef_sw * d2;
      out_ac2[is * mdc + id] = e2d / spcsig[is];
    }
  }
}

// Evaluate reference MEMNL4 (SWAN (dir,sig) layout) via existing validated xnl_main_point_serial.
void run_serial_ref(const XnlDatabase& db, const real* sigma, const real* angle,
                    const real* ac2_swan, real raw_depth, real emax_scale,
                    std::vector<real>& mem_ref_out) {
  const int32_t nkq = db.nkq;
  const int32_t naq = db.naq;
  const int32_t nb = nkq * naq;
  mem_ref_out.assign(static_cast<size_t>(nb), real(0.0f));

  const real eff_depth = (db.cfg.iquad == 1 || db.cfg.iquad == 2) ? db.cfg.q_maxdepth : raw_depth;
  if (eff_depth < db.cfg.q_mindepth) return;

  const int32_t ti = db.find_table_index(raw_depth);
  if (ti < 0) {
    std::fprintf(stderr, "FATAL: serial ref missing table for depth=%.4f\n", raw_depth);
    std::exit(2);
  }

  std::vector<real> ac2_scaled(static_cast<size_t>(nb));
  for (int32_t i = 0; i < nb; ++i) {
    ac2_scaled[static_cast<size_t>(i)] = ring_detail::read_ac2_scaled(ac2_swan, i, emax_scale);
  }
  std::vector<real> aquad(static_cast<size_t>(nb));
  xnl_transpose_swan_to_xnl(ac2_scaled.data(), aquad.data(), naq, nkq);

  XnlSpectralHost pt_sp;
  const XnlSpectralView* sp_use = &db.grid_specs[static_cast<size_t>(ti)].view;
  if (db.cfg.iq_disp == 2) {
    pt_sp.build(db.cfg, nkq, naq, sigma[0], sigma[nkq - 1], raw_depth);
    sp_use = &pt_sp.view;
  }

  std::vector<real> nspec(static_cast<size_t>(nb)), cg(static_cast<size_t>(nkq)), dsig(static_cast<size_t>(nkq));
  std::vector<real> xnl_out(static_cast<size_t>(nb));
  xnl_main_point_serial<false>(db.cfg, *sp_use, db.tables[static_cast<size_t>(ti)].view(),
                               aquad.data(), sigma, angle, raw_depth, real(1.0f),
                               nspec.data(), cg.data(), dsig.data(), xnl_out.data(), nullptr);
  xnl_transpose_xnl_to_swan(xnl_out.data(), mem_ref_out.data(), naq, nkq);
}

// Verify against pinned bbd80445 Fortran oracle reference file generated by test_xnl_cpu --dump-inputs + xnl_ref_driver.
bool verify_fortran_ref_file(const std::string& ref_path, TestStats& st) {
  std::ifstream f(ref_path, std::ios::binary);
  if (!f) {
    st.check(false, "open_fortran_ref", ref_path.c_str());
    return false;
  }
  auto read_val = [&](auto& v) -> bool {
    f.read(reinterpret_cast<char*>(&v), static_cast<std::streamsize>(sizeof(v)));
    return static_cast<bool>(f);
  };
  auto read_vec = [&](auto& v, size_t n) -> bool {
    v.resize(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(v[0])));
    return static_cast<bool>(f);
  };

  int32_t magic = 0;
  if (!read_val(magic) || magic != 0x584E4C32) {
    st.check(false, "fortran_ref_magic");
    return false;
  }
  constexpr int32_t kMdcDia = 24, kMscDia = 21, kPtsDia = 2;
  constexpr int32_t kMdcXnl = 24, kMscXnl = 15;
  constexpr int32_t kPts51 = 3, kPts52 = 3, kPts53 = 5;
  const size_t n_dia_all = static_cast<size_t>(kPtsDia * kMdcDia * kMscDia);
  const size_t n_xnl_1 = static_cast<size_t>(kMdcXnl * kMscXnl);

  std::vector<real> skip_r;
  std::vector<int32_t> skip_i;
  bool ok = true;
  ok = ok && read_vec(skip_r, 16) && read_vec(skip_r, 16);
  ok = ok && read_vec(skip_r, 8) && read_vec(skip_r, 8) && read_vec(skip_r, 4);
  ok = ok && read_vec(skip_r, n_dia_all) && read_vec(skip_r, n_dia_all);
  ok = ok && read_vec(skip_r, n_dia_all) && read_vec(skip_r, n_dia_all) && read_vec(skip_r, n_dia_all);
  ok = ok && read_vec(skip_i, 24) && read_vec(skip_r, n_dia_all) && read_vec(skip_r, n_dia_all);
  ok = ok && read_vec(skip_r, n_dia_all) && read_vec(skip_r, n_dia_all) && read_vec(skip_r, n_dia_all);
  int32_t mkq = 0, maq = 0, klocus = 0;
  ok = ok && read_val(mkq) && read_val(maq) && read_val(klocus);
  const size_t nslots = static_cast<size_t>(mkq) * static_cast<size_t>(maq);
  const size_t nelems = nslots * static_cast<size_t>(klocus);
  ok = ok && read_vec(skip_i, nslots) && read_vec(skip_r, nelems);

  std::vector<real> x51_mem, x52_mem, x53_mem;
  ok = ok && read_vec(skip_r, kPts51 * n_xnl_1) && read_vec(skip_r, kPts51 * n_xnl_1) &&
       read_vec(x51_mem, kPts51 * n_xnl_1) && read_vec(skip_r, n_xnl_1) && read_vec(skip_r, n_xnl_1);
  ok = ok && read_vec(skip_r, kPts52 * n_xnl_1) && read_vec(skip_r, kPts52 * n_xnl_1) &&
       read_vec(x52_mem, kPts52 * n_xnl_1);
  ok = ok && read_vec(skip_i, nslots) && read_vec(skip_r, nelems);
  ok = ok && read_vec(skip_r, kPts53 * n_xnl_1) && read_vec(skip_r, kPts53 * n_xnl_1) &&
       read_vec(x53_mem, kPts53 * n_xnl_1);
  if (!ok) {
    st.check(false, "fortran_ref_read");
    return false;
  }

  // Reconstruct the exact inputs from tests/xnl/test_xnl.cpp:build_inputs()
  std::vector<real> sig, dir;
  build_grid(kMscXnl, kMdcXnl, 0.06f, 0.60f, sig, dir);
  std::vector<real> ac2(static_cast<size_t>(kPts51) * n_xnl_1, real(0.0f));
  fill_spectrum(kMdcXnl, kMscXnl, sig.data(), dir.data(), 0.145f, 0.18f, 3.0f, 0.12f, 0.00f, ac2.data());
  fill_spectrum(kMdcXnl, kMscXnl, sig.data(), dir.data(), 0.165f, 0.55f, 2.0f, 0.09f, 0.04f, ac2.data() + n_xnl_1);
  fill_spectrum(kMdcXnl, kMscXnl, sig.data(), dir.data(), 0.130f, 1.10f, 5.0f, 0.15f, 0.01f, ac2.data() + 2 * n_xnl_1);
  const std::vector<real> dep51 = {2000.0f, 2000.0f, 2000.0f};
  const std::vector<real> dep52 = {4.0f, 8.5f, 60.0f};
  const std::vector<real> dep53 = {12.0f, 7.0f, 4.0f, 7.34f, 7.32f};

  auto check_iquad = [&](int32_t iq, const std::vector<real>& deps, const std::vector<real>& ref_mem,
                         const char* tag) {
    const XnlConfig cfg = xnl_make_config(iq, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
    XnlRingPlanHost plan;
    const XnlPlanStatus bs = plan.build<false>(cfg, sig.data(), dir.data(), kMscXnl, kMdcXnl,
                                               deps.data(), static_cast<int32_t>(deps.size()));
    st.check(bs == XnlPlanStatus::kOk, (std::string(tag) + "_plan_build").c_str());

    const int32_t npts = static_cast<int32_t>(deps.size());
    std::vector<real> out_2r(static_cast<size_t>(npts) * n_xnl_1, real(0.0f));
    std::vector<real> out_pp(static_cast<size_t>(npts) * n_xnl_1, real(0.0f));
    std::vector<real> sc_2r(static_cast<size_t>(xnl_2ring_scratch_reals(kMscXnl, kMdcXnl, plan.max_ring_classes)));
    std::vector<real> sc_pp(static_cast<size_t>(xnl_pullp_scratch_reals(kMscXnl, kMdcXnl)));

    for (int32_t p = 0; p < npts; ++p) {
      const real* ac2_p = ac2.data() + static_cast<size_t>(p % kPts51) * n_xnl_1;
      const int32_t tid = plan.find_table_index(deps[static_cast<size_t>(p)]);
      uint32_t ev2 = 0u, evp = 0u;
      xnl_eval_point_2ring_cpu<false>(plan.view(), tid, ac2_p, deps[static_cast<size_t>(p)], real(1.0f), true,
                                      kXnlCrownMutNone, nullptr, nullptr, sc_2r.data(),
                                      out_2r.data() + static_cast<size_t>(p) * n_xnl_1, &ev2);
      xnl_eval_point_pullp<false>(plan.view(), tid, ac2_p, deps[static_cast<size_t>(p)], real(1.0f), true,
                                  kXnlCrownMutNone, nullptr, nullptr, sc_pp.data(),
                                  out_pp.data() + static_cast<size_t>(p) * n_xnl_1, &evp);
    }
    st.compare_bits(out_2r.data(), ref_mem.data(), ref_mem.size(), (std::string(tag) + "_2ring_vs_bbd80445").c_str());
    st.compare_bits(out_pp.data(), ref_mem.data(), ref_mem.size(), (std::string(tag) + "_pullp_vs_bbd80445").c_str());
  };

  check_iquad(1, dep51, x51_mem, "oracle_iq51");
  check_iquad(2, dep52, x52_mem, "oracle_iq52");
  check_iquad(3, dep53, x53_mem, "oracle_iq53");
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string fortran_ref_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--fortran-ref") == 0 && i + 1 < argc) {
      fortran_ref_path = argv[++i];
    }
  }

  TestStats st;
  std::printf("=== Lane xnl-strict-core CPU Verification Suite (ADR-0008 Mode-1 Strict) ===\n");

  // ---------------------------------------------------------------------------------------------------------
  // 1. Pinned serial SWAN 41.51 bbd80445 Fortran *.o verification (when --fortran-ref supplied)
  // ---------------------------------------------------------------------------------------------------------
  if (!fortran_ref_path.empty()) {
    verify_fortran_ref_file(fortran_ref_path, st);
  }

  // ---------------------------------------------------------------------------------------------------------
  // 2. Crown Target Grid (MSC=31, MDC=36, f=0.04..1.0 Hz): IQUAD=51, 52, 53 + wrapped theta peak + EMAX
  // ---------------------------------------------------------------------------------------------------------
  constexpr int32_t kMsc31 = 31;
  constexpr int32_t kMdc36 = 36;
  constexpr int32_t kNb31 = kMsc31 * kMdc36;
  std::vector<real> sig31, dir36;
  build_grid(kMsc31, kMdc36, 0.04f, 1.0f, sig31, dir36);

  // 4 diverse spectra including wrapped 0/360 deg peaks (th0 = 0.03 rad and 2*pi - 0.06 rad)!
  std::vector<real> ac2_31(4u * kNb31, real(0.0f));
  fill_spectrum(kMdc36, kMsc31, sig31.data(), dir36.data(), 0.14f, 0.03f, 3.0f, 0.14f, 0.03f, ac2_31.data() + 0 * kNb31);
  fill_spectrum(kMdc36, kMsc31, sig31.data(), dir36.data(), 0.16f, real(2.0f) * kPiSwan - 0.06f, 2.5f, 0.11f, 0.05f,
                ac2_31.data() + 1 * kNb31);
  fill_spectrum(kMdc36, kMsc31, sig31.data(), dir36.data(), 0.12f, 1.75f, 4.0f, 0.18f, 0.02f, ac2_31.data() + 2 * kNb31);
  fill_spectrum(kMdc36, kMsc31, sig31.data(), dir36.data(), 0.22f, 3.20f, 2.0f, 0.08f, 0.04f, ac2_31.data() + 3 * kNb31);

  // Build deep 31x36 plan with 1 thread vs 4 threads and measure build time (target <= 50 ms).
  const XnlConfig cfg51 = xnl_make_config(1, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
  const real dep_deep = real(2000.0f);

  XnlRingPlanHost plan51_1t;
  const XnlPlanStatus st51_1t = plan51_1t.build<false>(cfg51, sig31.data(), dir36.data(), kMsc31, kMdc36,
                                                       &dep_deep, 1, kXnlCrownMutNone, false, 0u, 1);
  st.check(st51_1t == XnlPlanStatus::kOk, "plan51_31x36_build_1t");

  XnlRingPlanHost plan51;
  const auto t_b0 = std::chrono::steady_clock::now();
  const XnlPlanStatus st51 = plan51.build<false>(cfg51, sig31.data(), dir36.data(), kMsc31, kMdc36,
                                                 &dep_deep, 1, kXnlCrownMutNone, false, 0u, 0);
  const auto t_b1 = std::chrono::steady_clock::now();
  const double build_ms = std::chrono::duration<double, std::milli>(t_b1 - t_b0).count();
  {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "build=%.2f ms, records=%zu (%.2f MB), rings=%zu, classes=%zu, max_ring_cls=%d, smem=%d B, isig_tail=%d",
                  build_ms, plan51.records.size(),
                  static_cast<double>(plan51.records.size() * sizeof(XnlRec48)) / (1024.0 * 1024.0),
                  plan51.rings.size(), plan51.classes.size(), plan51.max_ring_classes,
                  xnl_2ring_smem_bytes(kMsc31, kMdc36, plan51.max_ring_classes), plan51.isig_tail);
    st.check(st51 == XnlPlanStatus::kOk && build_ms <= 50.0, "plan51_31x36_build_omp_le_50ms", buf);
  }

  // Verify 1-thread == multi-thread OpenMP bit-exact determinism!
  bool omp_det_ok = (plan51.plan_hash == plan51_1t.plan_hash) &&
                    (plan51.records.size() == plan51_1t.records.size()) &&
                    (std::memcmp(plan51.records.data(), plan51_1t.records.data(),
                                 plan51.records.size() * sizeof(XnlRec48)) == 0);
  st.check(omp_det_ok, "plan51_31x36_omp_1t_eq_mt_exact");

  // Build legacy reference XnlDatabase for 31x36 IQUAD=51 and compare ALL 4 spectra + EMAX rescale!
  XnlDatabase db51;
  st.check(db51.init<false>(cfg51, sig31.data(), kMsc31, kMdc36, &dep_deep, 1), "db51_31x36_init");

  std::vector<real> sc_2r(static_cast<size_t>(xnl_2ring_scratch_reals(kMsc31, kMdc36, plan51.max_ring_classes)));
  std::vector<real> sc_pp(static_cast<size_t>(xnl_pullp_scratch_reals(kMsc31, kMdc36)));
  const real emax_scales[4] = {real(1.0f), real(1.0f), real(0.63f), real(0.41f)};

  for (int32_t p = 0; p < 4; ++p) {
    const real* ac2_p = ac2_31.data() + static_cast<size_t>(p) * kNb31;
    std::vector<real> ac2_snap(ac2_p, ac2_p + kNb31);
    std::vector<real> ref_mem, got_2r(kNb31), got_pp(kNb31), got_notail_elide(kNb31);
    run_serial_ref(db51, sig31.data(), dir36.data(), ac2_p, dep_deep, emax_scales[p], ref_mem);

    uint32_t ev2 = 0u, evp = 0u, ev_noel = 0u;
    xnl_eval_point_2ring_cpu<false>(plan51.view(), 0, ac2_p, dep_deep, emax_scales[p], true,
                                    kXnlCrownMutNone, nullptr, nullptr, sc_2r.data(), got_2r.data(), &ev2);
    xnl_eval_point_pullp<false>(plan51.view(), 0, ac2_p, dep_deep, emax_scales[p], true,
                                kXnlCrownMutNone, nullptr, nullptr, sc_pp.data(), got_pp.data(), &evp);
    xnl_eval_point_2ring_cpu<false>(plan51.view(), 0, ac2_p, dep_deep, emax_scales[p], false,
                                    kXnlCrownMutNone, nullptr, nullptr, sc_2r.data(), got_notail_elide.data(), &ev_noel);

    char nm[128];
    std::snprintf(nm, sizeof(nm), "iq51_31x36_pt%d_emax%.2f_2ring_vs_serial", p, emax_scales[p]);
    st.compare_bits(got_2r.data(), ref_mem.data(), kNb31, nm);
    std::snprintf(nm, sizeof(nm), "iq51_31x36_pt%d_emax%.2f_pullp_vs_serial", p, emax_scales[p]);
    st.compare_bits(got_pp.data(), ref_mem.data(), kNb31, nm);
    std::snprintf(nm, sizeof(nm), "iq51_31x36_pt%d_deadtail_eq_noelide", p);
    st.compare_bits(got_2r.data(), got_notail_elide.data(), kNb31, nm);

    if (p == 0) {
      st.check((ev2 & kXnlCrown2RingRan) != 0u && (ev2 & kXnlCrownDeadTailElided) != 0u,
               "iq51_deadtail_event_flag_set");
      st.check((ev_noel & kXnlCrownDeadTailElided) == 0u, "iq51_noelide_event_flag_clear");
      st.check((evp & kXnlCrownPullPFallback) != 0u && (evp & kXnlCrownDeadTailElided) != 0u,
               "iq51_pullp_event_flag_set");
    }
    // Verify AC2 was strictly read-only (even when emax_scale != 1.0f).
    st.check(count_bit_diffs(ac2_p, ac2_snap.data(), kNb31) == 0, "iq51_ac2_readonly");
  }

  // Verify raw pre-tail (iq_tail == 0) bit-exactness (dead-tail elision MUST NOT fire!).
  {
    XnlConfig cfg_notail = cfg51;
    cfg_notail.iq_tail = 0;
    XnlRingPlanHost plan_nt;
    XnlDatabase db_nt;
    st.check(plan_nt.build<false>(cfg_notail, sig31.data(), dir36.data(), kMsc31, kMdc36, &dep_deep, 1) == XnlPlanStatus::kOk,
             "plan51_pretail_build");
    st.check(db_nt.init<false>(cfg_notail, sig31.data(), kMsc31, kMdc36, &dep_deep, 1), "db51_pretail_init");
    std::vector<real> ref_nt, got_nt(kNb31);
    run_serial_ref(db_nt, sig31.data(), dir36.data(), ac2_31.data(), dep_deep, real(1.0f), ref_nt);
    uint32_t ev_nt = 0u;
    xnl_eval_point_2ring_cpu<false>(plan_nt.view(), 0, ac2_31.data(), dep_deep, real(1.0f), true,
                                    kXnlCrownMutNone, nullptr, nullptr, sc_2r.data(), got_nt.data(), &ev_nt);
    st.compare_bits(got_nt.data(), ref_nt.data(), kNb31, "iq51_31x36_pretail_iqtail0_vs_serial");
    st.check((ev_nt & kXnlCrownDeadTailElided) == 0u, "iq51_pretail_no_elision");
  }

  // ---------------------------------------------------------------------------------------------------------
  // 3. IQUAD=52 (31x36 deep + WAM/HH Q_DSCALE, wrapped peak + local EMAX scale + shallow guard)
  // ---------------------------------------------------------------------------------------------------------
  {
    const XnlConfig cfg52 = xnl_make_config(2, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
    const std::vector<real> deps52 = {3.5f, 9.2f, 45.0f, 0.02f};
    XnlRingPlanHost plan52;
    XnlDatabase db52;
    st.check(plan52.build<false>(cfg52, sig31.data(), dir36.data(), kMsc31, kMdc36, deps52.data(), 4) == XnlPlanStatus::kOk,
             "plan52_31x36_build");
    st.check(db52.init<false>(cfg52, sig31.data(), kMsc31, kMdc36, deps52.data(), 4), "db52_31x36_init");

    for (int32_t p = 0; p < 4; ++p) {
      const real* ac2_p = ac2_31.data() + static_cast<size_t>(p) * kNb31;
      std::vector<real> ref_mem, got_2r(kNb31), got_pp(kNb31);
      run_serial_ref(db52, sig31.data(), dir36.data(), ac2_p, deps52[static_cast<size_t>(p)], emax_scales[p], ref_mem);
      xnl_eval_point_2ring_cpu<false>(plan52.view(), 0, ac2_p, deps52[static_cast<size_t>(p)], emax_scales[p], true,
                                      kXnlCrownMutNone, nullptr, nullptr, sc_2r.data(), got_2r.data(), nullptr);
      xnl_eval_point_pullp<false>(plan52.view(), 0, ac2_p, deps52[static_cast<size_t>(p)], emax_scales[p], true,
                                  kXnlCrownMutNone, nullptr, nullptr, sc_pp.data(), got_pp.data(), nullptr);
      char nm[128];
      std::snprintf(nm, sizeof(nm), "iq52_31x36_pt%d_d%.2f_2ring_vs_serial", p, deps52[static_cast<size_t>(p)]);
      st.compare_bits(got_2r.data(), ref_mem.data(), kNb31, nm);
      std::snprintf(nm, sizeof(nm), "iq52_31x36_pt%d_d%.2f_pullp_vs_serial", p, deps52[static_cast<size_t>(p)]);
      st.compare_bits(got_pp.data(), ref_mem.data(), kNb31, nm);
    }
  }

  // ---------------------------------------------------------------------------------------------------------
  // 4. IQUAD=53 (>= 50 finite-depth keys with repeated & permuted raw depths, exact first-raw-depth provenance!)
  // ---------------------------------------------------------------------------------------------------------
  {
    constexpr int32_t kMsc15 = 15, kMdc24 = 24, kNb15 = kMsc15 * kMdc24;
    std::vector<real> sig15, dir24;
    build_grid(kMsc15, kMdc24, 0.06f, 0.60f, sig15, dir24);
    std::vector<real> ac2_15(2u * kNb15, real(0.0f));
    fill_spectrum(kMdc24, kMsc15, sig15.data(), dir24.data(), 0.145f, 0.04f, 3.0f, 0.12f, 0.02f, ac2_15.data());
    fill_spectrum(kMdc24, kMsc15, sig15.data(), dir24.data(), 0.165f, real(2.0f) * kPiSwan - 0.05f, 2.0f, 0.09f, 0.04f,
                  ac2_15.data() + kNb15);

    // 55 unique finite-depth keys + repeated & boundary-straddling raw depths (e.g., 7.34m before 7.32m, 4.14m before 4.06m)
    std::vector<real> deps53;
    deps53.push_back(7.34f);  // key 73 first raw depth
    deps53.push_back(4.14f);  // key 41 first raw depth
    for (int32_t k = 0; k < 55; ++k) {
      // Spread from 1.23 m up to 22.83 m (distinct 0.1 m keys!)
      const real d = real(1.23f) + static_cast<real>(k) * real(0.40f);
      deps53.push_back(d);
    }
    deps53.push_back(7.32f);  // key 73 second raw depth (MUST reuse key 73 built at first_raw_depth=7.34m!)
    deps53.push_back(7.26f);  // key 73 lower boundary raw depth (smaller k_rat than 7.34m!)
    deps53.push_back(4.06f);  // key 41 second raw depth (smaller k_rat than 4.14m!)
    deps53.push_back(0.03f);  // below depmin (must return 0.0f)

    const XnlConfig cfg53 = xnl_make_config(3, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
    XnlRingPlanHost plan53;
    const auto t0 = std::chrono::steady_clock::now();
    const XnlPlanStatus st53 = plan53.build<false>(cfg53, sig15.data(), dir24.data(), kMsc15, kMdc24,
                                                   deps53.data(), static_cast<int32_t>(deps53.size()));
    const auto t1 = std::chrono::steady_clock::now();
    const double ms53 = std::chrono::duration<double, std::milli>(t1 - t0).count();
    {
      char buf[256];
      std::snprintf(buf, sizeof(buf), "n_tables=%zu (>=50), build=%.1f ms, dev_bytes=%.2f MB",
                    plan53.tables.size(), ms53, static_cast<double>(plan53.device_bytes()) / (1024.0 * 1024.0));
      st.check(st53 == XnlPlanStatus::kOk && plan53.tables.size() >= 50u, "plan53_ge50_keys_build", buf);
    }

    // Check first_raw_depth provenance on key 73 (must be 7.34f, NOT 7.26f!)
    const int32_t tid73 = plan53.find_table_index(7.26f);
    st.check(tid73 >= 0 && math::detail::f32_to_u32(plan53.tables[static_cast<size_t>(tid73)].first_raw_depth) ==
                               math::detail::f32_to_u32(real(7.34f)),
             "plan53_first_raw_depth_provenance_key73");

    // Verify 0 bit diffs vs XnlDatabase + xnl_main_point_serial across key sample including repeated/boundary depths!
    XnlDatabase db53;
    st.check(db53.init<false>(cfg53, sig15.data(), kMsc15, kMdc24, deps53.data(), static_cast<int32_t>(deps53.size())),
             "db53_ge50_keys_init");

    std::vector<real> sc53_2r(static_cast<size_t>(xnl_2ring_scratch_reals(kMsc15, kMdc24, plan53.max_ring_classes)));
    std::vector<real> sc53_pp(static_cast<size_t>(xnl_pullp_scratch_reals(kMsc15, kMdc24)));
    const int32_t probe_indices[] = {0, 1, 2, 10, 25, 45, 56, 57, 58, 59, 60};
    int64_t total_53_diffs_2r = 0, total_53_diffs_pp = 0;
    size_t total_53_words = 0;
    for (int32_t idx : probe_indices) {
      const real d = deps53[static_cast<size_t>(idx)];
      const real* ac2_p = ac2_15.data() + static_cast<size_t>(idx & 1) * kNb15;
      const real es = (idx == 58) ? real(0.71f) : real(1.0f);
      std::vector<real> ref_mem, got_2r(kNb15), got_pp(kNb15);
      run_serial_ref(db53, sig15.data(), dir24.data(), ac2_p, d, es, ref_mem);
      const int32_t tid = plan53.find_table_index(d);
      xnl_eval_point_2ring_cpu<false>(plan53.view(), tid, ac2_p, d, es, true, kXnlCrownMutNone,
                                      nullptr, nullptr, sc53_2r.data(), got_2r.data(), nullptr);
      xnl_eval_point_pullp<false>(plan53.view(), tid, ac2_p, d, es, true, kXnlCrownMutNone,
                                  nullptr, nullptr, sc53_pp.data(), got_pp.data(), nullptr);
      total_53_diffs_2r += count_bit_diffs(got_2r.data(), ref_mem.data(), kNb15);
      total_53_diffs_pp += count_bit_diffs(got_pp.data(), ref_mem.data(), kNb15);
      total_53_words += kNb15;
    }
    st.total_words_checked += static_cast<int64_t>(2 * total_53_words);
    st.total_bit_diffs += total_53_diffs_2r + total_53_diffs_pp;
    st.check(total_53_diffs_2r == 0, "iq53_ge50_keys_repeated_permuted_2ring_0diffs");
    st.check(total_53_diffs_pp == 0, "iq53_ge50_keys_repeated_permuted_pullp_0diffs");

    // Also test IQUAD=53 on 31x36 at 10 m and 3.5 m!
    const std::vector<real> deps53_31 = {10.04f, 3.53f, 9.96f, 3.47f};
    XnlRingPlanHost plan53_31;
    XnlDatabase db53_31;
    st.check(plan53_31.build<false>(cfg53, sig31.data(), dir36.data(), kMsc31, kMdc36, deps53_31.data(), 4) == XnlPlanStatus::kOk,
             "plan53_31x36_build");
    st.check(db53_31.init<false>(cfg53, sig31.data(), kMsc31, kMdc36, deps53_31.data(), 4), "db53_31x36_init");
    std::vector<real> sc53_31(static_cast<size_t>(xnl_2ring_scratch_reals(kMsc31, kMdc36, plan53_31.max_ring_classes)));
    for (int32_t p = 0; p < 4; ++p) {
      std::vector<real> ref_mem, got_2r(kNb31);
      const real d = deps53_31[static_cast<size_t>(p)];
      const real* ac2_p = ac2_31.data() + static_cast<size_t>(p) * kNb31;
      run_serial_ref(db53_31, sig31.data(), dir36.data(), ac2_p, d, real(1.0f), ref_mem);
      const int32_t tid = plan53_31.find_table_index(d);
      xnl_eval_point_2ring_cpu<false>(plan53_31.view(), tid, ac2_p, d, real(1.0f), true, kXnlCrownMutNone,
                                      nullptr, nullptr, sc53_31.data(), got_2r.data(), nullptr);
      char nm[128];
      std::snprintf(nm, sizeof(nm), "iq53_31x36_pt%d_d%.2f_2ring_vs_serial", p, d);
      st.compare_bits(got_2r.data(), ref_mem.data(), kNb31, nm);
    }

    // Multi-case hoisted CPU worklist test + depth-sorting helper test
    std::vector<int32_t> w_pt = {0, 1, 2, 3};
    std::vector<int32_t> w_case = {0, 1, 0, 1};
    std::vector<int32_t> w_tab = {plan53_31.find_table_index(10.04f), plan53_31.find_table_index(3.53f),
                                  plan53_31.find_table_index(9.96f), plan53_31.find_table_index(3.47f)};
    std::vector<real> w_es = {1.0f, 0.8f, 1.0f, 0.65f};
    xnl_sort_worklist_by_table(w_pt, w_case, w_tab, &w_es);
    bool sorted_ok = (w_tab[0] <= w_tab[1] && w_tab[1] <= w_tab[2] && w_tab[2] <= w_tab[3]);
    st.check(sorted_ok, "worklist_depth_sort_monotonic");

    std::vector<real> ac2_batch(2u * 4u * kNb31);
    for (int32_t c = 0; c < 2; ++c) {
      std::memcpy(ac2_batch.data() + static_cast<size_t>(c) * 4u * kNb31, ac2_31.data(), 4u * kNb31 * sizeof(real));
    }
    std::vector<real> mem_batch(2u * 4u * kNb31, real(0.0f));
    std::vector<uint32_t> ev_batch(4u, 0u);
    XnlHoistLaunchArgs hargs{};
    hargs.n_work = 4;
    hargs.work_pt_idx = w_pt.data();
    hargs.work_case_idx = w_case.data();
    hargs.work_table_idx = w_tab.data();
    hargs.ac2 = ac2_batch.data();
    hargs.memnl4 = mem_batch.data();
    hargs.ac2_case_stride = 4 * kNb31;
    hargs.memnl4_case_stride = 4 * kNb31;
    hargs.depth = deps53_31.data();
    hargs.depth_case_stride = 0;
    hargs.case_depth_group = nullptr;
    hargs.work_emax_scale = w_es.data();
    hargs.work_events = ev_batch.data();
    const XnlPlanStatus hst = xnl_hoist_eval_cpu<false>(plan53_31.view(), hargs, sc53_31.data(), false);
    st.check(hst == XnlPlanStatus::kOk, "hoist_eval_cpu_multicase_ok");
    for (int32_t w = 0; w < 4; ++w) {
      std::vector<real> ref_mem;
      const int32_t p = w_pt[static_cast<size_t>(w)];
      const int32_t c = w_case[static_cast<size_t>(w)];
      run_serial_ref(db53_31, sig31.data(), dir36.data(),
                     ac2_batch.data() + static_cast<size_t>(c * 4 + p) * kNb31,
                     deps53_31[static_cast<size_t>(p)], w_es[static_cast<size_t>(w)], ref_mem);
      st.check(count_bit_diffs(mem_batch.data() + static_cast<size_t>(c * 4 + p) * kNb31, ref_mem.data(), kNb31) == 0,
               "hoist_eval_cpu_multicase_0diffs");
    }
  }

  // ---------------------------------------------------------------------------------------------------------
  // 5. Fail-Closed Admission Checks
  // ---------------------------------------------------------------------------------------------------------
  {
    XnlRingPlanHost dummy;
    XnlConfig c_search = cfg51;
    c_search.iq_search = 1;
    st.check(dummy.build<false>(c_search, sig31.data(), dir36.data(), kMsc31, kMdc36, &dep_deep, 1) ==
                 XnlPlanStatus::kRefusedSearchGrid,
             "refuse_iq_search_nonzero");

    XnlConfig c_sector = cfg51;
    c_sector.iq_grid = 2;
    st.check(dummy.build<false>(c_sector, sig31.data(), dir36.data(), kMsc31, kMdc36, &dep_deep, 1) ==
                 XnlPlanStatus::kInvalidConfig,
             "refuse_iq_grid_ne_3");

    XnlConfig c_nosym = cfg51;
    c_nosym.iq_sym = 0;
    st.check(dummy.build<false>(c_nosym, sig31.data(), dir36.data(), kMsc31, kMdc36, &dep_deep, 1) ==
                 XnlPlanStatus::kInvalidConfig,
             "refuse_iq_sym_ne_1");

    st.check(dummy.build<false>(cfg51, sig31.data(), dir36.data(), 256, kMdc36, &dep_deep, 1) ==
                 XnlPlanStatus::kIndexWidthOverflow,
             "refuse_nkq_gt_255");
    st.check(dummy.build<false>(cfg51, sig31.data(), dir36.data(), kMsc31, 256, &dep_deep, 1) ==
                 XnlPlanStatus::kIndexWidthOverflow,
             "refuse_naq_gt_255");

    st.check(dummy.build<false>(cfg51, sig31.data(), dir36.data(), kMsc31, kMdc36, &dep_deep, 1,
                                kXnlCrownMutNone, false, 1024u) == XnlPlanStatus::kVramBudgetExceeded,
             "refuse_vram_budget_exceeded");
    st.check(dummy.empty(), "refused_plan_stays_empty");
  }

  // ---------------------------------------------------------------------------------------------------------
  // 6. Mutant Kill & Compile-Time Isolation Suite (4 new crown mutants + 9 legacy WRT mutants = 13/13!)
  // ---------------------------------------------------------------------------------------------------------
  {
    // Baseline on 31x36 wrapped-peak spectrum (pt 0, th0 = 0.03 rad!) for deep 51, 52, and 15x24 for 53
    std::vector<real> base51(kNb31);
    xnl_eval_point_2ring_cpu<false>(plan51.view(), 0, ac2_31.data(), dep_deep, real(1.0f), true,
                                    kXnlCrownMutNone, nullptr, nullptr, sc_2r.data(), base51.data(), nullptr);

    auto test_runtime_mut = [&](const char* name, const XnlRingPlanHost& pl, int32_t tid,
                                const real* ac2_p, real d, const std::vector<real>& ref, int32_t mut_id) {
      const int32_t nb = pl.nkq * pl.naq;
      std::vector<real> sc(static_cast<size_t>(xnl_2ring_scratch_reals(pl.nkq, pl.naq, pl.max_ring_classes)));
      std::vector<real> out_iso(static_cast<size_t>(nb)), out_mut(static_cast<size_t>(nb));
      xnl_eval_point_2ring_cpu<false>(pl.view(), tid, ac2_p, d, real(1.0f), true, mut_id,
                                      nullptr, nullptr, sc.data(), out_iso.data(), nullptr);
      xnl_eval_point_2ring_cpu<true>(pl.view(), tid, ac2_p, d, real(1.0f), true, mut_id,
                                     nullptr, nullptr, sc.data(), out_mut.data(), nullptr);
      const int64_t iso_d = count_bit_diffs(out_iso.data(), ref.data(), static_cast<size_t>(nb));
      const int64_t mut_d = count_bit_diffs(out_mut.data(), ref.data(), static_cast<size_t>(nb));
      char buf[128];
      std::snprintf(buf, sizeof(buf), "kMutants=false diffs=%lld, kMutants=true diffs=%lld",
                    static_cast<long long>(iso_d), static_cast<long long>(mut_d));
      st.check(iso_d == 0 && mut_d > 0, name, buf);
    };

    // Crown runtime mutants: kXnlCrownMutWrapRelOrder, kXnlCrownMutEarlyHeldDiag
    test_runtime_mut("mutant_kXnlCrownMutWrapRelOrder", plan51, 0, ac2_31.data(), dep_deep, base51,
                     kXnlCrownMutWrapRelOrder);
    test_runtime_mut("mutant_kXnlCrownMutEarlyHeldDiag", plan51, 0, ac2_31.data(), dep_deep, base51,
                     kXnlCrownMutEarlyHeldDiag);

    // Crown build mutant: kXnlCrownMutDeadTailOneEnd
    {
      XnlRingPlanHost pl_iso, pl_mut;
      pl_iso.build<false>(cfg51, sig31.data(), dir36.data(), kMsc31, kMdc36, &dep_deep, 1, kXnlCrownMutDeadTailOneEnd);
      pl_mut.build<true>(cfg51, sig31.data(), dir36.data(), kMsc31, kMdc36, &dep_deep, 1, kXnlCrownMutDeadTailOneEnd);
      std::vector<real> out_iso(kNb31), out_mut(kNb31);
      xnl_eval_point_2ring_cpu<false>(pl_iso.view(), 0, ac2_31.data(), dep_deep, real(1.0f), true,
                                      kXnlCrownMutNone, nullptr, nullptr, sc_2r.data(), out_iso.data(), nullptr);
      xnl_eval_point_2ring_cpu<true>(pl_mut.view(), 0, ac2_31.data(), dep_deep, real(1.0f), true,
                                     kXnlCrownMutNone, nullptr, nullptr, sc_2r.data(), out_mut.data(), nullptr);
      const int64_t iso_d = count_bit_diffs(out_iso.data(), base51.data(), kNb31);
      const int64_t mut_d = count_bit_diffs(out_mut.data(), base51.data(), kNb31);
      char buf[128];
      std::snprintf(buf, sizeof(buf), "kMutants=false diffs=%lld, kMutants=true diffs=%lld",
                    static_cast<long long>(iso_d), static_cast<long long>(mut_d));
      st.check(iso_d == 0 && mut_d > 0, "mutant_kXnlCrownMutDeadTailOneEnd", buf);
    }

    // Crown build mutant: kXnlCrownMutSwapFirstRawDepth (7.34 m then 7.32 m hitting key 73!)
    {
      constexpr int32_t kMsc15 = 15, kMdc24 = 24, kNb15 = kMsc15 * kMdc24;
      std::vector<real> sig15, dir24;
      build_grid(kMsc15, kMdc24, 0.06f, 0.60f, sig15, dir24);
      std::vector<real> ac2_15(kNb15, real(0.0f));
      fill_spectrum(kMdc24, kMsc15, sig15.data(), dir24.data(), 0.145f, 0.04f, 3.0f, 0.12f, 0.02f, ac2_15.data());
      const std::vector<real> dpair = {7.34f, 7.26f};
      const XnlConfig cfg53 = xnl_make_config(3, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);

      XnlRingPlanHost pl_ref, pl_iso, pl_mut;
      pl_ref.build<false>(cfg53, sig15.data(), dir24.data(), kMsc15, kMdc24, dpair.data(), 2);
      pl_iso.build<false>(cfg53, sig15.data(), dir24.data(), kMsc15, kMdc24, dpair.data(), 2, kXnlCrownMutSwapFirstRawDepth);
      pl_mut.build<true>(cfg53, sig15.data(), dir24.data(), kMsc15, kMdc24, dpair.data(), 2, kXnlCrownMutSwapFirstRawDepth);
      std::vector<real> sc(static_cast<size_t>(xnl_2ring_scratch_reals(kMsc15, kMdc24, pl_ref.max_ring_classes)));
      std::vector<real> ref53(kNb15), out_iso(kNb15), out_mut(kNb15);
      xnl_eval_point_2ring_cpu<false>(pl_ref.view(), 0, ac2_15.data(), 7.34f, real(1.0f), true,
                                      kXnlCrownMutNone, nullptr, nullptr, sc.data(), ref53.data(), nullptr);
      xnl_eval_point_2ring_cpu<false>(pl_iso.view(), 0, ac2_15.data(), 7.34f, real(1.0f), true,
                                      kXnlCrownMutNone, nullptr, nullptr, sc.data(), out_iso.data(), nullptr);
      xnl_eval_point_2ring_cpu<true>(pl_mut.view(), 0, ac2_15.data(), 7.34f, real(1.0f), true,
                                     kXnlCrownMutNone, nullptr, nullptr, sc.data(), out_mut.data(), nullptr);
      const int64_t iso_d = count_bit_diffs(out_iso.data(), ref53.data(), kNb15);
      const int64_t mut_d = count_bit_diffs(out_mut.data(), ref53.data(), kNb15);
      char buf[128];
      std::snprintf(buf, sizeof(buf), "kMutants=false diffs=%lld, kMutants=true diffs=%lld",
                    static_cast<long long>(iso_d), static_cast<long long>(mut_d));
      st.check(iso_d == 0 && mut_d > 0, "mutant_kXnlCrownMutSwapFirstRawDepth", buf);

      // Legacy finite-depth build mutants: kXnlMutWrtBiasHh, kXnlMutWrtForceDeepDisp
      auto test_build_mut53 = [&](const char* nm, int32_t mid) {
        XnlRingPlanHost pi, pm;
        pi.build<false>(cfg53, sig15.data(), dir24.data(), kMsc15, kMdc24, dpair.data(), 1, mid);
        pm.build<true>(cfg53, sig15.data(), dir24.data(), kMsc15, kMdc24, dpair.data(), 1, mid);
        std::vector<real> oi(kNb15), om(kNb15);
        xnl_eval_point_2ring_cpu<false>(pi.view(), 0, ac2_15.data(), 7.34f, real(1.0f), true,
                                        kXnlCrownMutNone, nullptr, nullptr, sc.data(), oi.data(), nullptr);
        xnl_eval_point_2ring_cpu<true>(pm.view(), 0, ac2_15.data(), 7.34f, real(1.0f), true,
                                       kXnlCrownMutNone, nullptr, nullptr, sc.data(), om.data(), nullptr);
        const int64_t id = count_bit_diffs(oi.data(), ref53.data(), kNb15);
        const int64_t md = count_bit_diffs(om.data(), ref53.data(), kNb15);
        st.check(id == 0 && md > 0, nm);
      };
      test_build_mut53("mutant_kXnlMutWrtBiasHh", kXnlMutWrtBiasHh);
      test_build_mut53("mutant_kXnlMutWrtForceDeepDisp", kXnlMutWrtForceDeepDisp);
    }

    // Legacy WRT runtime mutants on deep 51
    test_runtime_mut("mutant_kXnlMutWrtDropSym2", plan51, 0, ac2_31.data(), dep_deep, base51, kXnlMutWrtDropSym2);
    test_runtime_mut("mutant_kXnlMutWrtFlipConsSign", plan51, 0, ac2_31.data(), dep_deep, base51, kXnlMutWrtFlipConsSign);
    test_runtime_mut("mutant_kXnlMutWrtSkipAddTail", plan51, 0, ac2_31.data(), dep_deep, base51, kXnlMutWrtSkipAddTail);
    test_runtime_mut("mutant_kXnlMutWrtBiasTailExp", plan51, 0, ac2_31.data(), dep_deep, base51, kXnlMutWrtBiasTailExp);

    // kXnlMutWrtDisableFilt (requires include_all_pairs=true plan so unfiltered slots exist!)
    {
      XnlRingPlanHost pl_all;
      pl_all.build<false>(cfg51, sig31.data(), dir36.data(), kMsc31, kMdc36, &dep_deep, 1, kXnlCrownMutNone, true);
      test_runtime_mut("mutant_kXnlMutWrtDisableFilt", pl_all, 0, ac2_31.data(), dep_deep, base51, kXnlMutWrtDisableFilt);
    }

    // kXnlMutWrtBiasWebb (deep build mutant)
    {
      XnlRingPlanHost pi, pm;
      pi.build<false>(cfg51, sig31.data(), dir36.data(), kMsc31, kMdc36, &dep_deep, 1, kXnlMutWrtBiasWebb);
      pm.build<true>(cfg51, sig31.data(), dir36.data(), kMsc31, kMdc36, &dep_deep, 1, kXnlMutWrtBiasWebb);
      std::vector<real> oi(kNb31), om(kNb31);
      xnl_eval_point_2ring_cpu<false>(pi.view(), 0, ac2_31.data(), dep_deep, real(1.0f), true,
                                      kXnlCrownMutNone, nullptr, nullptr, sc_2r.data(), oi.data(), nullptr);
      xnl_eval_point_2ring_cpu<true>(pm.view(), 0, ac2_31.data(), dep_deep, real(1.0f), true,
                                     kXnlCrownMutNone, nullptr, nullptr, sc_2r.data(), om.data(), nullptr);
      st.check(count_bit_diffs(oi.data(), base51.data(), kNb31) == 0 &&
                   count_bit_diffs(om.data(), base51.data(), kNb31) > 0,
               "mutant_kXnlMutWrtBiasWebb");
    }

    // kXnlMutWrtBiasDscale (IQUAD=52 runtime mutant)
    {
      const XnlConfig cfg52 = xnl_make_config(2, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
      const real d52 = real(4.0f);
      XnlRingPlanHost pl52;
      pl52.build<false>(cfg52, sig31.data(), dir36.data(), kMsc31, kMdc36, &d52, 1);
      std::vector<real> base52(kNb31);
      xnl_eval_point_2ring_cpu<false>(pl52.view(), 0, ac2_31.data(), d52, real(1.0f), true,
                                      kXnlCrownMutNone, nullptr, nullptr, sc_2r.data(), base52.data(), nullptr);
      test_runtime_mut("mutant_kXnlMutWrtBiasDscale", pl52, 0, ac2_31.data(), d52, base52, kXnlMutWrtBiasDscale);
    }
  }

  std::printf("=== SUMMARY: passed=%d failed=%d total_words=%lld total_bit_diffs=%lld ===\n",
              st.passed, st.failed, static_cast<long long>(st.total_words_checked),
              static_cast<long long>(st.total_bit_diffs));
  return (st.failed == 0 && st.total_bit_diffs == 0) ? 0 : 1;
}
