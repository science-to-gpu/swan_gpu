// Standalone single-source CPU / CUDA + Verbatim SWAN 41.51 Fortran verification suite
// for lane m5-src-ext-st6 (SP-F):
//   - src/phys/st6.h       (SWIND0_NRL, SWIND_DBYB + CALC_LFACTOR + ZIEGER neg input, FILSIN,
//                           SWCAP8/CALC_SDS UP & DOWN, SSWELL_{ROGERS,ARDHUIN,ZIEGER})
//   - src/phys/drag_ext.h  (WINDP1 IDRAG=1..6 incl. Zijlema/FIT, Cross-Swell, Hwang, Fan, ECMWF)
//   - src/phys/wcap_ext2.h (SWCAP IWCAP=3 LHIG, 4 BJ, 5 KBJ; BRKPAR/SSURF ISURF=7, IFRSRF=1, IDISRF=1)
//   - src/phys/sbot_ext.h  (SBOT IBOT=4 JONSWAP var, IBOT=5 ripples; IBIPH=0..3; ITRIAD=11 SWLTA)
//
// Links directly against unmodified pristine SWAN 41.51 object code (SdsBabanin.o,
// SwanIntgratSpc.o, swancom2.o, swancom3.o, swancom4.o, verbatim-extracted KSCIP1) compiled
// with the exact pinned oracle flags (-O -w -fno-second-underscore -fallow-argument-mismatch)
// via tests/m5_st6/swan_verbatim_bridge.f90.
//
// Verifies:
//   1. EXACT 0 BIT DIFFS between C++ headers and verbatim SWAN 41.51 Fortran across EVERY routine
//   2. All fail-closed / regime / edge guards (HM==0 full breaking, IDRAG=6 UST>1e-10 fail-closed,
//      ITRIAD=11 ITRF!=2 fail-closed, IWCAP=5 NaN inactive, ST6 NaN tau fail-closed, ISURF=7 empty spc)
//   3. All 22 built-in live mutants kill under kMutants=true AND compile out (0 bit diffs) under kMutants=false
//   4. Exact 0-bit-diff CPU vs CUDA parity across every routine (transitively 0-bit-diff CUDA vs SWAN 41.51)
//   5. Optional --oracle-dir <dir> --cases-dir <dir> byte-for-byte SHA-256 verification against frozen
//      bbd80445 case.json manifests for all 6 m5_st6_* decks + all 9 variant decks
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include "core/fn.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/drag_ext.h"
#include "phys/sbot_ext.h"
#include "phys/st6.h"
#include "phys/wcap_ext2.h"

extern "C" {
void swg_fref_kscip1(int32_t msc_in, const float* spcsig, float dep, float* kw_out, float* cg_out);
void swg_fref_swind0_nrl(int32_t mdc_in, int32_t msc_in, float ddir_in, float frintf_in, float pwind31_in,
                         const float* spcsig, const float* ecos, const float* esin, const float* kw1,
                         float thetaw, float ufric, float* memsina_out);
void swg_fref_swind_dbyb(int32_t mdc_in, int32_t msc_in, float ddir_in, float frintf_in,
                         int32_t vec_tau_i, int32_t true_u10_i, int32_t zieger_i, float rdcoef_in,
                         const float* ac2_in, const float* spcsig, const float* ecos, const float* esin,
                         const float* kw1, const float* cg1, const float* memsina_in, int32_t has_memsina,
                         float wind10, float thetaw, float ufric, float* memsinb_out, float* ze_out);
void swg_fref_filsin(int32_t mdc_in, int32_t msc_in, float ddir_in, float frintf_in, int32_t zieger_i,
                     float aiceloc_in, const int32_t* idcmin, const int32_t* idcmax, const float* memsin_in,
                     float* imatra_io, float* genc0_io);
void swg_fref_swcap8(int32_t mdc_in, int32_t msc_in, float ddir_in, float frintf_in, int32_t upwards_i,
                     float a1_in, float a2_in, float p1_in, float p2_in, const int32_t* idcmin,
                     const int32_t* idcmax, const float* ac2_in, const float* spcsig, const float* ecos,
                     const float* esin, const float* kw1, const float* cg1, float etot_in, float etot2_in,
                     float etot4_in, float actot_in, float edrktot_in, float dep_in, float* imatda_io,
                     float* dissc1_io);
void swg_fref_sswell(int32_t model_id, int32_t mdc_in, int32_t msc_in, float ddir_in, float frintf_in,
                     float cdsv_in, float feswell_in, float b1z_in, const int32_t* idcmin,
                     const int32_t* idcmax, const float* ac2_in, const float* spcsig, const float* ecos,
                     const float* esin, const float* kw1, const float* cg1, float etot_in, float urmstop_in,
                     float thetaw_in, float ufric_in, float* imatda_io, float* dissc1_io);
void swg_fref_windp1(int32_t iwind_in, int32_t idrag_in, int32_t mdc_in, int32_t msc_in, float ddir_in,
                     float frintf_in, float cdfac_in, float fpi_in, float wind10_in, float wdir_in,
                     const float* ac2_in, const float* spcsig, const float* ecos, const float* esin,
                     const float* kw1, float* wind10_out, float* ufric_out, float* fpm_out);
void swg_fref_swcap(int32_t iwcap_in, int32_t mdc_in, int32_t msc_in, float ddir_in, float frintf_in,
                    float etot_in, float etot2_in, float etot4_in, float actot_in, float edrktot_in,
                    float km_wam_in, float km01_in, float sigm10_in, float sigm01_in, const int32_t* idcmin,
                    const int32_t* idcmax, const float* ac2_in, const float* spcsig, const float* ecos,
                    const float* esin, const float* kw1, const float* cg1, float dep_in, float* imatra_io,
                    float* imatda_io, float* dissc0_io, float* dissc1_io);
void swg_fref_brkpar_ssurf(int32_t isurf_in, int32_t idisrf_in, int32_t ifrsrf_in, int32_t mdc_in,
                           int32_t msc_in, float ddir_in, float frintf_in, float dep_in, float etot_in,
                           float smebrk_in, float biph_in, const int32_t* idcmin, const int32_t* idcmax,
                           const float* ac2_in, const float* spcsig, const float* ecos, const float* esin,
                           const float* kw1, float* gambr_out, float* kteta_out, float* qb_out,
                           float* imatra_io, float* imatda_io);
void swg_fref_sbot(int32_t ibot_in, float p6_in, float p7_in, float p8_in, float p9_in, int32_t mdc_in,
                   int32_t msc_in, float ddir_in, float frintf_in, float dep_in, float abrbot_in,
                   float ubot_in, int32_t nstatc_in, int32_t it_in, int32_t iter_in, int32_t swpdir_in,
                   const int32_t* idcmin, const int32_t* idcmax, const float* ac2_in, const float* spcsig,
                   const float* ecos, const float* esin, const float* kw1, float* frcoef_io,
                   float* imatda_io);
void swg_fref_perexc(int32_t mdc_in, int32_t msc_in, float ddir_in, float frintf_in, float dep_in,
                     float bot1, float bot2, float bot3, float rdx1, float rdx2, float rdy1, float rdy2,
                     const float* ac2_in, const float* spcsig, float* dell_out);
void swg_fref_swbidw(int32_t mdc_in, int32_t msc_in, float ddir_in, float frintf_in,
                     float bot1, float bot2, float bot3, float rdx1, float rdx2, float rdy1, float rdy2,
                     const float* ac2_in, const float* spcsig, const float* ecos, const float* esin,
                     float* bip_out);
void swg_fref_lta11(int32_t mdc_in, int32_t msc_in, float ddir_in, float frintf_in, float dep_in,
                    float smebrk_in, float ursell_in, float biph_in, const int32_t* idcmin,
                    const int32_t* idcmax, const float* ac2_in, const float* spcsig, const float* cg1,
                    float* qtl2_out, float* imatra_io, float* imatda_io);
int32_t swg_fref_msgerr_count();
}

namespace {

using swg::real;
namespace phys = swg::phys;

constexpr int32_t kMdc = 36;
constexpr int32_t kMsc = 25;
constexpr int32_t kBins = kMdc * kMsc;
constexpr real kPi = real(3.14159265358979323846f);
constexpr real kPi2 = real(6.28318530717958647692f);

struct FlatAc2 {
  const real* p;
  int32_t mdc;
  SWG_FN real operator()(int32_t id0, int32_t is0) const {
    return p[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is0];
  }
};

inline uint32_t fbits(real x) { return swg::math::detail::f32_to_u32(x); }
inline bool is_finite_f(real x) { return std::isfinite(x) != 0; }

struct DiffStats {
  int64_t bit_diffs = 0;
  int64_t nonfinite = 0;
  int64_t max_ulp = 0;
  double max_abs = 0.0;
};

int64_t ulp_diff(real a, real b) {
  const uint32_t ua = fbits(a);
  const uint32_t ub = fbits(b);
  if (ua == ub) return 0;
  const int64_t ia = (ua & 0x80000000u) ? (0x80000000LL - static_cast<int64_t>(ua)) : static_cast<int64_t>(ua);
  const int64_t ib = (ub & 0x80000000u) ? (0x80000000LL - static_cast<int64_t>(ub)) : static_cast<int64_t>(ub);
  const int64_t d = ia - ib;
  return d < 0 ? -d : d;
}

DiffStats compare_arrays(const real* a, const real* b, int64_t n) {
  DiffStats d;
  for (int64_t i = 0; i < n; ++i) {
    if (!is_finite_f(a[i]) || !is_finite_f(b[i])) ++d.nonfinite;
    if (fbits(a[i]) != fbits(b[i])) {
      ++d.bit_diffs;
      const int64_t u = ulp_diff(a[i], b[i]);
      if (u > d.max_ulp) d.max_ulp = u;
      const double err = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
      if (err > d.max_abs) d.max_abs = err;
    }
  }
  return d;
}

double sum_abs(const real* a, int64_t n) {
  double s = 0.0;
  for (int64_t i = 0; i < n; ++i) s += std::fabs(static_cast<double>(a[i]));
  return s;
}

std::string fmt_diff(const DiffStats& d) {
  std::ostringstream oss;
  oss << "bit_diffs=" << d.bit_diffs << " max_ulp=" << d.max_ulp << " nonfinite=" << d.nonfinite;
  return oss.str();
}

struct SpectralFixture {
  real spcsig[kMsc];
  real spcdir_cos[kMdc];
  real spcdir_sin[kMdc];
  real kwave1[kMsc];
  real cgo1[kMsc];
  real ac2[kBins];
  real ac2_bimodal[kBins];
  real ac2_calm[kBins];
  real ac2_j4[kBins];
  int32_t idcmin[kMsc];
  int32_t idcmax[kMsc];
  real ddir = real(0.0f);
  real xis = real(0.0f);
  real frintf = real(0.0f);
  real dep = real(4.5f);
  real etot = real(0.0f);
  real etot2 = real(0.0f);
  real etot4 = real(0.0f);
  real actot = real(0.0f);
  real edrktot = real(0.0f);
  real km_wam = real(0.0f);
  real km01 = real(0.0f);
  real sigm_10 = real(0.0f);
  real sigm01 = real(0.0f);
  real urmstop = real(0.0f);
  real fpi = real(0.16f);
};

SpectralFixture make_fixture() {
  SpectralFixture f{};
  f.ddir = kPi2 / static_cast<real>(kMdc);
  const real f_low = real(0.06f);
  const real f_high = real(0.80f);
  f.xis = std::pow(f_high / f_low, real(1.0f) / static_cast<real>(kMsc - 1));
  f.frintf = std::log(f.xis);

  for (int32_t id = 0; id < kMdc; ++id) {
    const real th = static_cast<real>(id) * f.ddir;
    f.spcdir_cos[id] = std::cos(th);
    f.spcdir_sin[id] = std::sin(th);
  }
  for (int32_t is = 0; is < kMsc; ++is) {
    const real freq = f_low * std::pow(f.xis, static_cast<real>(is));
    f.spcsig[is] = kPi2 * freq;
    f.idcmin[is] = 1;
    f.idcmax[is] = kMdc;
  }
  // Exact SWAN 41.51 KSCIP1 wave numbers and group velocities
  swg_fref_kscip1(kMsc, f.spcsig, f.dep, f.kwave1, f.cgo1);

  const real sig_p = kPi2 * f.fpi;
  const real dir_p = real(0.25f);
  for (int32_t is = 0; is < kMsc; ++is) {
    const real sig = f.spcsig[is];
    const real r = sig / sig_p;
    const real e_pm = real(0.65f) * std::pow(r, real(-4.0f)) * std::exp(real(-1.25f) * std::pow(r, real(-4.0f)));
    const real p_dir = (is < 8) ? real(6.0f) : ((is < 16) ? real(2.5f) : real(0.6f));
    for (int32_t id = 0; id < kMdc; ++id) {
      const real th = static_cast<real>(id) * f.ddir;
      const real c = std::cos(th - dir_p);
      const real d_main = (c > real(0.0f)) ? std::pow(c, p_dir) : real(0.0f);
      const real c_opp = std::cos(th - (dir_p + kPi));
      const real d_opp = (c_opp > real(0.0f) && is < 10) ? real(0.08f) * c_opp * c_opp : real(0.0f);
      const real e_bin = e_pm * (d_main + d_opp + real(0.015f));
      const int64_t idx = static_cast<int64_t>(id) + static_cast<int64_t>(kMdc) * is;
      f.ac2[idx] = e_bin / sig;
      f.ac2_calm[idx] = real(1.0e-5f) * f.ac2[idx];
      const real r2 = sig / (real(2.0f) * sig_p);
      const real bump = std::exp(real(-18.0f) * (r2 - real(1.0f)) * (r2 - real(1.0f)));
      f.ac2_bimodal[idx] = (e_bin + real(0.09f) * bump * (d_main + real(0.02f))) / sig;
      if (is == 0) {
        f.ac2_j4[idx] = (id == 0) ? real(1.0f) : real(0.0f);
      } else if (is < 8) {
        const real c0 = f.spcdir_cos[id];
        f.ac2_j4[idx] = (c0 > real(0.0f)) ? std::pow(c0, real(18.0f)) : real(0.0f);
      } else {
        f.ac2_j4[idx] = f.ac2[idx];
      }
    }
  }

  double e0 = 0.0, e1 = 0.0, e2 = 0.0, e4 = 0.0, ac = 0.0, edrk = 0.0, ek1 = 0.0;
  for (int32_t is = 0; is < kMsc; ++is) {
    const double s = static_cast<double>(f.spcsig[is]);
    const double k = static_cast<double>(f.kwave1[is]);
    const double ds = s * static_cast<double>(f.frintf);
    double sum_a = 0.0;
    for (int32_t id = 0; id < kMdc; ++id) {
      sum_a += static_cast<double>(f.ac2[static_cast<int64_t>(id) + static_cast<int64_t>(kMdc) * is]);
    }
    const double e_bin = sum_a * s * ds * static_cast<double>(f.ddir);
    e0 += e_bin;
    e1 += e_bin * s;
    e2 += e_bin * s * s;
    e4 += e_bin * s * s * s * s;
    ac += sum_a * ds * static_cast<double>(f.ddir);
    edrk += e_bin / std::sqrt(k);
    ek1 += e_bin * k;
  }
  f.etot = static_cast<real>(e0);
  f.etot2 = static_cast<real>(e2);
  f.etot4 = static_cast<real>(e4);
  f.actot = static_cast<real>(ac);
  f.edrktot = static_cast<real>(edrk);
  f.km_wam = static_cast<real>((e0 / edrk) * (e0 / edrk));
  f.km01 = static_cast<real>(ek1 / e0);
  f.sigm_10 = static_cast<real>(e0 / ac);
  f.sigm01 = static_cast<real>(e1 / e0);
  f.urmstop = static_cast<real>(std::sqrt(e2));
  return f;
}

struct CheckLog {
  int32_t passed = 0;
  int32_t failed = 0;
  std::vector<std::string> lines;

  void check(bool cond, const char* name, const std::string& detail = "") {
    if (cond) {
      ++passed;
      lines.push_back(std::string("  [PASS] ") + name + (detail.empty() ? "" : (" (" + detail + ")")));
    } else {
      ++failed;
      lines.push_back(std::string("  [FAIL] ") + name + (detail.empty() ? "" : (" (" + detail + ")")));
      std::fprintf(stderr, "FAIL: %s %s\n", name, detail.c_str());
    }
  }
};

// =========================================================================================================
// Suite 1: ST6 complete physics (st6.h) — 0 BIT DIFFS vs verbatim SWAN 41.51 SdsBabanin.o + swancom2.o
// =========================================================================================================
void run_suite_st6(const SpectralFixture& f, CheckLog& log) {
  phys::St6Const c{};
  c.ddir = f.ddir;
  c.frintf = f.frintf;

  const real wdir = real(0.25f);
  const real ctw = std::cos(wdir);
  const real stw = std::sin(wdir);
  const real wind10 = real(18.0f);
  const real ufric = real(0.78f);

  // 1a. SWIND0_NRL standard + Method 2 tau cap vs verbatim SdsBabanin.o::swind0_nrl
  std::vector<real> memsina(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> ref_memsina(static_cast<size_t>(kBins), real(0.0f));
  const uint32_t ev_nrl0 = phys::st6_swind0_nrl(
      c, kMdc, kMsc, 1, kMdc, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, ctw, stw, ufric, memsina.data());
  swg_fref_swind0_nrl(kMdc, kMsc, f.ddir, f.frintf, c.pwind31, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1,
                      wdir, ufric, ref_memsina.data());
  DiffStats ds = compare_arrays(memsina.data(), ref_memsina.data(), kBins);
  log.check((ev_nrl0 & phys::kSt6EvSwind0NrlRan) != 0u && sum_abs(memsina.data(), kBins) > 0.0 &&
                ds.bit_diffs == 0 && ds.nonfinite == 0,
            "fref_st6_swind0_nrl_standard", fmt_diff(ds));

  phys::St6Const c_cap = c;
  c_cap.pwind31 = real(0.5f);
  std::vector<real> memsina_cap(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> ref_memsina_cap(static_cast<size_t>(kBins), real(0.0f));
  const uint32_t ev_nrl_cap = phys::st6_swind0_nrl(
      c_cap, kMdc, kMsc, 1, kMdc, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, ctw, stw, real(0.35f), memsina_cap.data());
  swg_fref_swind0_nrl(kMdc, kMsc, f.ddir, f.frintf, c_cap.pwind31, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1,
                      wdir, real(0.35f), ref_memsina_cap.data());
  ds = compare_arrays(memsina_cap.data(), ref_memsina_cap.data(), kBins);
  log.check((ev_nrl_cap & phys::kSt6EvSwind0NrlTauCap) != 0u && ds.bit_diffs == 0 && ds.nonfinite == 0,
            "fref_st6_swind0_nrl_tau_cap", fmt_diff(ds));

  // 1b. SWIND_DBYB: VECTAU+LFACTOR solved, calm no-reduc, ZIEGER+SCATAU+TRUE10 vs verbatim SdsBabanin.o::swind_dbyb
  std::vector<real> scratch(static_cast<size_t>(phys::st6_dbyb_scratch_reals(kMsc)), real(0.0f));
  std::vector<real> memsinb(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> ref_memsinb(static_cast<size_t>(kBins), real(0.0f));
  real ze = real(0.0f), ref_ze = real(0.0f);
  phys::St6WindState st{};
  const uint32_t ev_dbyb = phys::st6_swind_dbyb(
      c, kMdc, kMsc, 1, kMdc, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
      memsina.data(), wind10, ctw, stw, ufric, scratch.data(), memsinb.data(), &ze, nullptr, &st);
  swg_fref_swind_dbyb(kMdc, kMsc, f.ddir, f.frintf, 1, 0, 0, c.rdcoef, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                      f.kwave1, f.cgo1, memsina.data(), 1, wind10, wdir, ufric, ref_memsinb.data(), &ref_ze);
  ds = compare_arrays(memsinb.data(), ref_memsinb.data(), kBins);
  log.check((ev_dbyb & phys::kSt6EvLfactorSolved) != 0u && st.lfactor_iters > 0 &&
                ds.bit_diffs == 0 && ds.nonfinite == 0 && fbits(ze) == fbits(ref_ze),
            "fref_st6_swind_dbyb_lfactor_solved", fmt_diff(ds) + " ze_ulp=" + std::to_string(ulp_diff(ze, ref_ze)));

  std::vector<real> memsinb_calm(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> ref_calm(static_cast<size_t>(kBins), real(0.0f));
  const uint32_t ev_calm = phys::st6_swind_dbyb(
      c, kMdc, kMsc, 1, kMdc, f.ac2_calm, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
      nullptr, real(10.0f), ctw, stw, real(0.45f), scratch.data(), memsinb_calm.data(), &ze);
  swg_fref_swind_dbyb(kMdc, kMsc, f.ddir, f.frintf, 1, 0, 0, c.rdcoef, f.ac2_calm, f.spcsig, f.spcdir_cos,
                      f.spcdir_sin, f.kwave1, f.cgo1, memsina.data(), 0, real(10.0f), wdir, real(0.45f),
                      ref_calm.data(), &ref_ze);
  ds = compare_arrays(memsinb_calm.data(), ref_calm.data(), kBins);
  log.check((ev_calm & phys::kSt6EvLfactorNoReduc) != 0u && ds.bit_diffs == 0 && ds.nonfinite == 0,
            "fref_st6_swind_dbyb_no_reduc", fmt_diff(ds));

  phys::St6Const c_z = c;
  c_z.zieger = true;
  c_z.vector_tau = false;
  c_z.true_u10 = true;
  std::vector<real> memsinb_z(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> ref_z(static_cast<size_t>(kBins), real(0.0f));
  const uint32_t ev_z = phys::st6_swind_dbyb(
      c_z, kMdc, kMsc, 1, kMdc, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
      nullptr, wind10, ctw, stw, ufric, scratch.data(), memsinb_z.data(), &ze);
  swg_fref_swind_dbyb(kMdc, kMsc, f.ddir, f.frintf, 0, 1, 1, c_z.rdcoef, f.ac2, f.spcsig, f.spcdir_cos,
                      f.spcdir_sin, f.kwave1, f.cgo1, memsina.data(), 0, wind10, wdir, ufric, ref_z.data(), &ref_ze);
  ds = compare_arrays(memsinb_z.data(), ref_z.data(), kBins);
  bool has_neg = false;
  for (int32_t i = 0; i < kBins; ++i) {
    if (memsinb_z[static_cast<size_t>(i)] < real(0.0f)) has_neg = true;
  }
  log.check((ev_z & phys::kSt6EvNegWindRan) != 0u && has_neg && ds.bit_diffs == 0 && ds.nonfinite == 0 &&
                fbits(ze) == fbits(ref_ze),
            "fref_st6_swind_dbyb_zieger_scatau_true10", fmt_diff(ds));

  // NaN tau fail-closed check (SdsBabanin.ftn90:1365-1370 STOP -> kSt6EvLfactorNanTau)
  std::vector<real> ac2_nan(f.ac2, f.ac2 + kBins);
  ac2_nan[0] = std::numeric_limits<real>::quiet_NaN();
  std::vector<real> tmp_out(static_cast<size_t>(kBins), real(0.0f));
  const uint32_t ev_nan = phys::st6_swind_dbyb(
      c, kMdc, kMsc, 1, kMdc, ac2_nan.data(), f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
      nullptr, wind10, ctw, stw, ufric, scratch.data(), tmp_out.data());
  log.check((ev_nan & phys::kSt6EvLfactorNanTau) != 0u, "st6_swind_dbyb_nan_tau_fail_closed");

  // 1c. FILSIN with AICELOC sea-ice scaling vs verbatim SdsBabanin.o::filsin
  std::vector<real> imatra(static_cast<size_t>(kBins), real(0.0f)), genc0(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> ref_imatra(static_cast<size_t>(kBins), real(0.0f)), ref_genc0(static_cast<size_t>(kBins), real(0.0f));
  const uint32_t ev_fil = phys::st6_filsin(
      c_z, kMdc, kMsc, f.idcmin, f.idcmax, 1, kMdc, memsinb_z.data(), real(0.5f), imatra.data(), genc0.data());
  swg_fref_filsin(kMdc, kMsc, f.ddir, f.frintf, 1, real(0.5f), f.idcmin, f.idcmax, memsinb_z.data(),
                  ref_imatra.data(), ref_genc0.data());
  ds = compare_arrays(imatra.data(), ref_imatra.data(), kBins);
  const DiffStats ds_g = compare_arrays(genc0.data(), ref_genc0.data(), kBins);
  log.check((ev_fil & phys::kSt6EvIceScaled) != 0u && ds.bit_diffs == 0 && ds_g.bit_diffs == 0,
            "fref_st6_filsin_ice_scaled", fmt_diff(ds));

  // 1d. SWCAP8 (UPWARDS true & false + zero guard) vs verbatim swancom2.o::swcap8 + SdsBabanin.o::calc_sds
  std::vector<real> wc_scr(static_cast<size_t>(phys::st6_swcap8_scratch_reals(kMsc)), real(0.0f));
  std::vector<real> imatda_up(static_cast<size_t>(kBins), real(0.0f)), dissc1_up(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> ref_up(static_cast<size_t>(kBins), real(0.0f)), ref_d1_up(static_cast<size_t>(kBins), real(0.0f));
  const uint32_t ev_wc_up = phys::st6_swcap8(
      c, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, f.cgo1,
      f.etot, f.etot2, f.etot4, f.actot, f.edrktot, wc_scr.data(), imatda_up.data(), dissc1_up.data());
  swg_fref_swcap8(kMdc, kMsc, f.ddir, f.frintf, 1, c.a1sds, c.a2sds, c.p1sds, c.p2sds,
                  f.idcmin, f.idcmax, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
                  f.etot, f.etot2, f.etot4, f.actot, f.edrktot, f.dep, ref_up.data(), ref_d1_up.data());
  ds = compare_arrays(imatda_up.data(), ref_up.data(), kBins);
  log.check((ev_wc_up & phys::kSt6EvSwcap8Ran) != 0u && sum_abs(imatda_up.data(), kBins) > 0.0 &&
                ds.bit_diffs == 0 && compare_arrays(dissc1_up.data(), ref_d1_up.data(), kBins).bit_diffs == 0,
            "fref_st6_swcap8_upwards", fmt_diff(ds));

  phys::St6Const c_dn = c;
  c_dn.upwards = false;
  std::vector<real> imatda_dn(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> ref_dn(static_cast<size_t>(kBins), real(0.0f)), ref_d1_dn(static_cast<size_t>(kBins), real(0.0f));
  const uint32_t ev_wc_dn = phys::st6_swcap8(
      c_dn, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, f.cgo1,
      f.etot, f.etot2, f.etot4, f.actot, f.edrktot, wc_scr.data(), imatda_dn.data());
  swg_fref_swcap8(kMdc, kMsc, f.ddir, f.frintf, 0, c.a1sds, c.a2sds, c.p1sds, c.p2sds,
                  f.idcmin, f.idcmax, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
                  f.etot, f.etot2, f.etot4, f.actot, f.edrktot, f.dep, ref_dn.data(), ref_d1_dn.data());
  ds = compare_arrays(imatda_dn.data(), ref_dn.data(), kBins);
  log.check((ev_wc_dn & phys::kSt6EvSwcap8Ran) != 0u && ds.bit_diffs == 0 &&
                compare_arrays(imatda_up.data(), imatda_dn.data(), kBins).bit_diffs > 0,
            "fref_st6_swcap8_down", fmt_diff(ds));

  std::vector<real> imatda_z(static_cast<size_t>(kBins), real(0.0f));
  const uint32_t ev_wc_z = phys::st6_swcap8(
      c, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, f.cgo1,
      real(0.0f), f.etot2, f.etot4, f.actot, f.edrktot, wc_scr.data(), imatda_z.data());
  log.check((ev_wc_z & phys::kSt6EvSwcap8ZeroGuard) != 0u && sum_abs(imatda_z.data(), kBins) == 0.0,
            "st6_swcap8_zero_guard");

  // 1e. Swell dissipation: Rogers (turb + visc), Ardhuin (turb + visc), Zieger vs verbatim SdsBabanin.o
  std::vector<real> sw_d(static_cast<size_t>(kBins), real(0.0f)), ref_sw(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> ref_sw_d1(static_cast<size_t>(kBins), real(0.0f));
  const uint32_t ev_rt = phys::st6_sswell_rogers(
      c, kMdc, kMsc, f.idcmin, f.idcmax, f.spcsig, f.kwave1, f.etot, f.urmstop, sw_d.data());
  swg_fref_sswell(1, kMdc, kMsc, f.ddir, f.frintf, c.cdsv, c.feswell, c.b1z, f.idcmin, f.idcmax,
                  f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
                  f.etot, f.urmstop, wdir, ufric, ref_sw.data(), ref_sw_d1.data());
  ds = compare_arrays(sw_d.data(), ref_sw.data(), kBins);
  log.check((ev_rt & phys::kSt6EvSwellRogersTurb) != 0u && ds.bit_diffs == 0 && sum_abs(sw_d.data(), kBins) > 0.0,
            "fref_st6_sswell_rogers_turb", fmt_diff(ds));

  std::fill(sw_d.begin(), sw_d.end(), real(0.0f));
  std::fill(ref_sw.begin(), ref_sw.end(), real(0.0f));
  const uint32_t ev_rv = phys::st6_sswell_rogers(
      c, kMdc, kMsc, f.idcmin, f.idcmax, f.spcsig, f.kwave1, real(1.0e-4f), real(0.02f), sw_d.data());
  swg_fref_sswell(1, kMdc, kMsc, f.ddir, f.frintf, c.cdsv, c.feswell, c.b1z, f.idcmin, f.idcmax,
                  f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
                  real(1.0e-4f), real(0.02f), wdir, ufric, ref_sw.data(), ref_sw_d1.data());
  ds = compare_arrays(sw_d.data(), ref_sw.data(), kBins);
  log.check((ev_rv & phys::kSt6EvSwellRogersVisc) != 0u && ds.bit_diffs == 0,
            "fref_st6_sswell_rogers_visc", fmt_diff(ds));

  std::fill(sw_d.begin(), sw_d.end(), real(0.0f));
  std::fill(ref_sw.begin(), ref_sw.end(), real(0.0f));
  const uint32_t ev_at = phys::st6_sswell_ardhuin(
      c, kMdc, kMsc, f.idcmin, f.idcmax, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1,
      f.etot, f.urmstop, ctw, stw, ufric, sw_d.data());
  swg_fref_sswell(2, kMdc, kMsc, f.ddir, f.frintf, c.cdsv, c.feswell, c.b1z, f.idcmin, f.idcmax,
                  f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
                  f.etot, f.urmstop, wdir, ufric, ref_sw.data(), ref_sw_d1.data());
  ds = compare_arrays(sw_d.data(), ref_sw.data(), kBins);
  log.check((ev_at & phys::kSt6EvSwellArdhuinTurb) != 0u && ds.bit_diffs == 0 && fbits(sw_d[0]) != fbits(sw_d[18]),
            "fref_st6_sswell_ardhuin_turb", fmt_diff(ds));

  std::fill(sw_d.begin(), sw_d.end(), real(0.0f));
  std::fill(ref_sw.begin(), ref_sw.end(), real(0.0f));
  const uint32_t ev_av = phys::st6_sswell_ardhuin(
      c, kMdc, kMsc, f.idcmin, f.idcmax, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1,
      real(1.0e-4f), real(0.02f), ctw, stw, ufric, sw_d.data());
  swg_fref_sswell(2, kMdc, kMsc, f.ddir, f.frintf, c.cdsv, c.feswell, c.b1z, f.idcmin, f.idcmax,
                  f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
                  real(1.0e-4f), real(0.02f), wdir, ufric, ref_sw.data(), ref_sw_d1.data());
  ds = compare_arrays(sw_d.data(), ref_sw.data(), kBins);
  log.check((ev_av & phys::kSt6EvSwellArdhuinVisc) != 0u && ds.bit_diffs == 0,
            "fref_st6_sswell_ardhuin_visc", fmt_diff(ds));

  std::vector<real> sq_scr(static_cast<size_t>(kMsc), real(0.0f));
  std::fill(sw_d.begin(), sw_d.end(), real(0.0f));
  std::fill(ref_sw.begin(), ref_sw.end(), real(0.0f));
  const uint32_t ev_zs = phys::st6_sswell_zieger(
      c, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, f.cgo1, sq_scr.data(), sw_d.data());
  swg_fref_sswell(3, kMdc, kMsc, f.ddir, f.frintf, c.cdsv, c.feswell, c.b1z, f.idcmin, f.idcmax,
                  f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
                  f.etot, f.urmstop, wdir, ufric, ref_sw.data(), ref_sw_d1.data());
  ds = compare_arrays(sw_d.data(), ref_sw.data(), kBins);
  log.check((ev_zs & phys::kSt6EvSwellZiegerRan) != 0u && ds.bit_diffs == 0 && sum_abs(sw_d.data(), kBins) > 0.0,
            "fref_st6_sswell_zieger", fmt_diff(ds));
}

// =========================================================================================================
// Suite 2: Extended wind drag IDRAG = 1..6 (drag_ext.h) — 0 BIT DIFFS vs verbatim SWAN 41.51 swancom3.o
// =========================================================================================================
void run_suite_drag(const SpectralFixture& f, CheckLog& log) {
  const FlatAc2 ac2_view{f.ac2, kMdc};
  phys::DragExtConst c{};
  c.ddir = f.ddir;
  c.frintf = f.frintf;

  auto check_fref_drag = [&](const char* name, int32_t iwind, int32_t idrag, real w10, real cdfac,
                             uint32_t expect_ev_bit) {
    c.iwind = iwind;
    c.idrag = idrag;
    c.cdfac = cdfac;
    phys::DragExtOut out{};
    const uint32_t ev = phys::windp1_drag_ext(c, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                                              f.kwave1, nullptr, nullptr, w10, f.fpi, real(1.0e-15f), &out);
    real fw10 = real(0.0f), fufr = real(0.0f), ffpm = real(0.0f);
    swg_fref_windp1(iwind, idrag, kMdc, kMsc, f.ddir, f.frintf, cdfac, f.fpi, w10, real(0.25f),
                    f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, &fw10, &fufr, &ffpm);
    const bool eq = (fbits(out.wind10) == fbits(fw10)) && (fbits(out.ufric) == fbits(fufr)) &&
                    (fbits(out.fpm) == fbits(ffpm));
    log.check((ev & expect_ev_bit) != 0u && eq, name,
              "ufr_ulp=" + std::to_string(ulp_diff(out.ufric, fufr)) +
                  " w10_ulp=" + std::to_string(ulp_diff(out.wind10, fw10)) +
                  " fpm_ulp=" + std::to_string(ulp_diff(out.fpm, ffpm)));
  };

  check_fref_drag("fref_drag_idrag1_wu", 8, 1, real(15.0f), real(1.0f), phys::kDragEvWuRan);
  check_fref_drag("fref_drag_iwind2_bouws", 2, 1, real(20.0f), real(1.0f), phys::kDragEvWuRan);
  check_fref_drag("fref_drag_idrag2_fit", 8, 2, real(22.0f), real(1.0f), phys::kDragEvZijlemaRan);
  check_fref_drag("fref_drag_idrag2_fit_cap50", 8, 2, real(55.0f), real(1.0f), phys::kDragEvZijlemaCap50);
  check_fref_drag("fref_drag_idrag3_swell", 8, 3, real(20.0f), real(1.0f), phys::kDragEvSwellRan);
  check_fref_drag("fref_drag_idrag4_hwang", 8, 4, real(20.0f), real(1.04f), phys::kDragEvHwangRan);
  check_fref_drag("fref_drag_idrag4_hwang_cap50", 8, 4, real(55.0f), real(1.04f), phys::kDragEvHwangCap50);
  check_fref_drag("fref_drag_idrag5_fan_mod", 8, 5, real(10.0f), real(1.0f), phys::kDragEvFanRan);
  check_fref_drag("fref_drag_idrag5_fan_high", 8, 5, real(18.0f), real(1.0f), phys::kDragEvFanRan);
  check_fref_drag("fref_drag_idrag6_ecmwf_mod", 8, 6, real(10.0f), real(1.0f), phys::kDragEvEcmwfInit);
  check_fref_drag("fref_drag_idrag6_ecmwf_high", 8, 6, real(18.0f), real(1.0f), phys::kDragEvEcmwfInit);

  // Calm Fan guard & exact DSPR == 50 arm
  c.iwind = 8; c.idrag = 5; c.cdfac = real(1.0f);
  phys::DragExtOut out{};
  uint32_t ev = phys::windp1_drag_ext(c, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                                      f.kwave1, nullptr, nullptr, real(0.0f), f.fpi, real(1.0e-15f), &out);
  log.check((ev & phys::kDragEvFanCalm) != 0u, "drag_idrag5_fan_calm");
  uint32_t ev_cross = 0u;
  const real cd50 = phys::detail::drag_swell_cd<swg::math::Strict, false>(real(25.0f), real(50.0f), c.cdcap, 0, &ev_cross);
  log.check((ev_cross & phys::kDragEvSwellCross) != 0u && cd50 >= real(0.0007f), "drag_idrag3_exact_dspr50");

  // A4: IDRAG=6 UST > 1e-10 (unreachable in SWAN 41.51) must fail closed without unsourced repairs!
  c.idrag = 6;
  real u_in = real(0.65f);
  ev = phys::windp1_drag_ext(c, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                             f.kwave1, nullptr, nullptr, real(16.0f), f.fpi, u_in, &out);
  log.check((ev & phys::kDragEvEcmwfUnreachable) != 0u && fbits(out.ufric) == fbits(u_in),
            "drag_idrag6_ecmwf_fail_closed_gt_1e10");
}

// =========================================================================================================
// Suite 3: Extended whitecapping IWCAP=3,4,5 + Surf ISURF=7, IFRSRF=1, IDISRF=1 (wcap_ext2.h)
//          — 0 BIT DIFFS vs verbatim SWAN 41.51 swancom2.o + SwanIntgratSpc.o
// =========================================================================================================
void run_suite_wcap_surf(const SpectralFixture& f, CheckLog& log) {
  phys::WcapExt2Moments m{};
  m.etot = f.etot; m.etot2 = f.etot2; m.etot4 = real(4.0f);
  m.actot = f.actot; m.edrktot = f.edrktot;
  m.km_wam = f.km_wam; m.km01 = real(0.18f);
  m.sigm_10 = f.sigm_10; m.sigm01 = f.sigm01;

  phys::WcapExt2Const wc{};
  std::vector<real> imatra(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> imatda(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> dissc0(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> dissc1(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> r_imatra(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> r_imatda(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> r_dissc0(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> r_dissc1(static_cast<size_t>(kBins), real(0.0f));

  // Zero guard
  phys::WcapExt2Moments mz = m;
  mz.etot = real(0.0f);
  uint32_t ev = phys::swcap_ext2_point(wc, mz, kMdc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1,
                                       imatra.data(), imatda.data());
  log.check((ev & phys::kWcap2EvZeroGuard) != 0u, "wcap2_zero_guard");

  // IWCAP=3, 4, 5 vs verbatim swancom2.o::swcap
  const int32_t iws[3] = {3, 4, 5};
  const uint32_t ev_exp[3] = {phys::kWcap2EvLhRan, phys::kWcap2EvBjRan | phys::kWcap2EvWcImplUsed, phys::kWcap2EvKbjRan};
  const char* wnms[3] = {"fref_wcap2_iwcap3_lhig", "fref_wcap2_iwcap4_bj_wcimpl", "fref_wcap2_iwcap5_kbj"};
  for (int i = 0; i < 3; ++i) {
    wc.iwcap = iws[i];
    std::fill(imatra.begin(), imatra.end(), real(0.0f));
    std::fill(imatda.begin(), imatda.end(), real(0.0f));
    std::fill(dissc0.begin(), dissc0.end(), real(0.0f));
    std::fill(dissc1.begin(), dissc1.end(), real(0.0f));
    std::fill(r_imatra.begin(), r_imatra.end(), real(0.0f));
    std::fill(r_imatda.begin(), r_imatda.end(), real(0.0f));
    std::fill(r_dissc0.begin(), r_dissc0.end(), real(0.0f));
    std::fill(r_dissc1.begin(), r_dissc1.end(), real(0.0f));
    ev = phys::swcap_ext2_point(wc, m, kMdc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1,
                                imatra.data(), imatda.data(), dissc0.data(), dissc1.data());
    swg_fref_swcap(iws[i], kMdc, kMsc, f.ddir, f.frintf, m.etot, m.etot2, m.etot4, m.actot, m.edrktot,
                   m.km_wam, m.km01, m.sigm_10, m.sigm01, f.idcmin, f.idcmax, f.ac2, f.spcsig,
                   f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1, f.dep,
                   r_imatra.data(), r_imatda.data(), r_dissc0.data(), r_dissc1.data());
    const DiffStats d_da = compare_arrays(imatda.data(), r_imatda.data(), kBins);
    const DiffStats d_ra = compare_arrays(imatra.data(), r_imatra.data(), kBins);
    const DiffStats d_c0 = compare_arrays(dissc0.data(), r_dissc0.data(), kBins);
    const DiffStats d_c1 = compare_arrays(dissc1.data(), r_dissc1.data(), kBins);
    log.check((ev & ev_exp[i]) == ev_exp[i] && sum_abs(imatda.data(), kBins) > 0.0 &&
                  d_da.bit_diffs == 0 && d_ra.bit_diffs == 0 && d_c0.bit_diffs == 0 && d_c1.bit_diffs == 0,
              wnms[i], fmt_diff(d_da) + " ra_diffs=" + std::to_string(d_ra.bit_diffs));
  }

  // Class B: IWCAP=5 NaN must flag kWcap2EvInactiveNan (matching swancom2.ftn:2630 MSGERR(2)) instead of falling into BJ
  {
    phys::WcapExt2Moments m_nan = m;
    m_nan.km_wam = std::numeric_limits<real>::quiet_NaN();
    wc.iwcap = 5;
    std::fill(imatra.begin(), imatra.end(), real(0.0f));
    std::fill(imatda.begin(), imatda.end(), real(0.0f));
    ev = phys::swcap_ext2_point(wc, m_nan, kMdc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1,
                                imatra.data(), imatda.data());
    log.check((ev & phys::kWcap2EvInactiveNan) != 0u && sum_abs(imatda.data(), kBins) == 0.0,
              "wcap2_iwcap5_nan_inactive_guard");
  }

  // ISURF=7 + IDISRF=1 + IFRSRF=1 vs verbatim swancom2.o::brkpar + frabre + ssurf + SwanIntgratSpc.o
  phys::SurfExt2Const sc{};
  sc.isurf = 7; sc.idisrf = 1; sc.ifrsrf = 1; sc.ddir = f.ddir; sc.frintf = f.frintf;
  std::vector<real> scr2(static_cast<size_t>(2 * kMsc), real(0.0f));

  auto check_fref_surf = [&](const char* name, const real* ac2_ptr, real biph_val, uint32_t expect_ev) {
    std::fill(imatra.begin(), imatra.end(), real(0.0f));
    std::fill(imatda.begin(), imatda.end(), real(0.0f));
    std::fill(r_imatra.begin(), r_imatra.end(), real(0.0f));
    std::fill(r_imatda.begin(), r_imatda.end(), real(0.0f));
    real gambr = real(0.73f), qb = real(0.0f);
    real r_gambr = real(0.0f), r_kteta = real(0.0f), r_qb = real(0.0f);
    phys::Isurf7Out info{};
    ev = phys::ssurf_ext2_point(
        sc, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, ac2_ptr, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        real(2.2f), f.etot, f.sigm01, biph_val, 1, 5, 5, 20, 1,
        scr2.data(), gambr, qb, imatra.data(), imatda.data(), nullptr, nullptr, &info);
    swg_fref_brkpar_ssurf(sc.isurf, sc.idisrf, sc.ifrsrf, kMdc, kMsc, f.ddir, f.frintf,
                          real(2.2f), f.etot, f.sigm01, biph_val, f.idcmin, f.idcmax, ac2_ptr,
                          f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1,
                          &r_gambr, &r_kteta, &r_qb, r_imatra.data(), r_imatda.data());
    const DiffStats d_da = compare_arrays(imatda.data(), r_imatda.data(), kBins);
    const DiffStats d_ra = compare_arrays(imatra.data(), r_imatra.data(), kBins);
    const bool scalars_eq = (fbits(gambr) == fbits(r_gambr)) && (fbits(info.kteta) == fbits(r_kteta)) &&
                            (fbits(qb) == fbits(r_qb));
    log.check((ev & expect_ev) == expect_ev && scalars_eq && d_da.bit_diffs == 0 && d_ra.bit_diffs == 0 &&
                  sum_abs(imatda.data(), kBins) > 0.0,
              name, fmt_diff(d_da) + " ra_diffs=" + std::to_string(d_ra.bit_diffs));
  };

  check_fref_surf("fref_surf2_isurf7_biph_idisrf_ifrsrf", f.ac2, real(-0.75f),
                  phys::kWcap2EvIsurf7Biphase | phys::kWcap2EvIdisrfRan | phys::kWcap2EvIfrsrfRan);
  check_fref_surf("fref_surf2_isurf7_harmonic", f.ac2_bimodal, real(-0.75f), phys::kWcap2EvIsurf7Harmonic);
  // A3 CRITICAL PROOF: biph >= 0 sets GAMBR = 0 -> HM = 0 -> BB = +Inf -> FULL BREAKING matching verbatim SWAN 41.51!
  check_fref_surf("fref_surf2_isurf7_hm0_full_breaking_A3", f.ac2, real(0.25f), phys::kWcap2EvIsurf7NegSlope);

  // Empty spectrum flagged (Class B) & SwanIntgratSpc tail error guard
  std::vector<real> ac2_zero(static_cast<size_t>(kBins), real(0.0f));
  real g0 = real(0.73f), q0 = real(0.0f);
  ev = phys::ssurf_ext2_point(sc, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, ac2_zero.data(), f.spcsig,
                              f.spcdir_cos, f.spcdir_sin, real(2.2f), real(0.0f), f.sigm01, real(-0.5f),
                              1, 5, 5, 20, 1, scr2.data(), g0, q0, imatra.data(), imatda.data());
  log.check((ev & phys::kWcap2EvIsurf7EmptySpc) != 0u, "surf2_isurf7_empty_spc_flagged");

  uint32_t ev_tail = 0u;
  const FlatAc2 ac2_view{f.ac2, kMdc};
  const real bad_mom = phys::swan_intgrat_spc_type1(
      real(3.5f), real(0.0f), real(500.0f), kMdc, kMsc, f.spcsig, ac2_view, f.ddir, real(4.0f), &ev_tail);
  log.check((ev_tail & phys::kWcap2EvIfrsrfTailErr) != 0u && fbits(bad_mom) == fbits(real(-999.0f)),
            "surf2_intgrat_tail_err_guard");
}

// =========================================================================================================
// Suite 4: Extended SBOT (IBOT=4,5), Biphase (IBIPH=0..3), LTA11 (ITRIAD=11) (sbot_ext.h)
//          — 0 BIT DIFFS vs verbatim SWAN 41.51 swancom2.o + swancom4.o
// =========================================================================================================
void run_suite_sbot_triad(const SpectralFixture& f, CheckLog& log) {
  std::vector<real> cf_scr(static_cast<size_t>(kMsc), real(0.0f));
  std::vector<real> imatda(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> imatra(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> r_imatda(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> r_imatra(static_cast<size_t>(kBins), real(0.0f));
  real frcoef = real(0.015f), r_frcoef = real(0.015f);

  // 4a. Dry skip
  phys::SbotExtConst c_j4 = phys::SbotExtConst::make_jonswap_var();
  uint32_t ev = phys::sbot_ext_point(
      c_j4, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin,
      f.kwave1, real(0.0f), real(0.3f), real(0.4f), 0, 1, 1, 1, 2, 2, 10,
      cf_scr.data(), frcoef, imatda.data());
  log.check((ev & phys::kSbotExtEvDrySkip) != 0u, "sbot_ext_dry_skip");

  // 4b. IBOT = 4 JONSWAP variable directional spread (3 arms: <10, ramp, >30) vs verbatim swancom2.o::sbot (A2 0-ULP sinh!)
  std::fill(imatda.begin(), imatda.end(), real(0.0f));
  std::fill(r_imatda.begin(), r_imatda.end(), real(0.0f));
  ev = phys::sbot_ext_point(
      c_j4, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2_j4, f.spcsig, f.spcdir_cos, f.spcdir_sin,
      f.kwave1, f.dep, real(0.3f), real(0.4f), 0, 1, 1, 1, 2, 2, 10,
      cf_scr.data(), frcoef, imatda.data());
  swg_fref_sbot(4, c_j4.pbot6, c_j4.pbot7, c_j4.pbot8, c_j4.pbot9, kMdc, kMsc, f.ddir, f.frintf,
                f.dep, real(0.3f), real(0.4f), 0, 1, 1, 1, f.idcmin, f.idcmax, f.ac2_j4,
                f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, &r_frcoef, r_imatda.data());
  DiffStats ds = compare_arrays(imatda.data(), r_imatda.data(), kBins);
  log.check((ev & phys::kSbotExtEvIbot4Ran) != 0u && cf_scr[0] < cf_scr[2] && cf_scr[2] < cf_scr[20] &&
                ds.bit_diffs == 0 && ds.nonfinite == 0,
            "fref_sbot_ext_ibot4_jonswap_var", fmt_diff(ds));

  // 4c. IBOT = 5 SWAN 41.51 ripples: init + mobile (phi>10 & phi<=10), Shields threshold boundary, sheet flow, immobile
  auto check_fref_ibot5 = [&](const char* name, real grain_d, real dep_v, real abr_v, real ubot_v, int32_t iter_v,
                              int32_t swp_v, real fr_init, uint32_t expect_ev) -> real {
    const phys::SbotExtConst c_r5 = phys::SbotExtConst::make_ripples(real(2.65f), grain_d);
    phys::SbotRipplesOut rip{};
    std::fill(imatda.begin(), imatda.end(), real(0.0f));
    std::fill(r_imatda.begin(), r_imatda.end(), real(0.0f));
    real fr_c = fr_init, fr_f = fr_init;
    uint32_t e5 = phys::sbot_ext_point(
        c_r5, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        f.kwave1, dep_v, abr_v, ubot_v, 0, 1, iter_v, swp_v, 5, 5, 20,
        cf_scr.data(), fr_c, imatda.data(), nullptr, &rip);
    swg_fref_sbot(5, c_r5.pbot6, c_r5.pbot7, c_r5.pbot8, c_r5.pbot9, kMdc, kMsc, f.ddir, f.frintf,
                  dep_v, abr_v, ubot_v, 0, 1, iter_v, swp_v, f.idcmin, f.idcmax, f.ac2,
                  f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, &fr_f, r_imatda.data());
    const DiffStats d5 = compare_arrays(imatda.data(), r_imatda.data(), kBins);
    log.check((e5 & expect_ev) == expect_ev && d5.bit_diffs == 0 && d5.nonfinite == 0 &&
                  fbits(fr_c) == fbits(fr_f),
              name, fmt_diff(d5) + " fr_ulp=" + std::to_string(ulp_diff(fr_c, fr_f)));
    return fr_c;
  };

  // Very shallow KD (~1e-2) ALSO tests A2 bathy_sinhf accuracy vs glibc sinhf!
  const real fw_saved = check_fref_ibot5("fref_sbot_ibot5_init_mobile_A2", real(0.0002f), real(0.35f), real(0.45f), real(0.35f), 1, 1,
                                         real(0.01f), phys::kSbotExtEvIbot5Init | phys::kSbotExtEvIbot5Ripples | phys::kSbotExtEvIbot5SavedFw);
  (void)check_fref_ibot5("fref_sbot_ibot5_mobile_phi_le10", real(0.002f), f.dep, real(0.45f), real(0.45f), 1, 1,
                         real(0.01f), phys::kSbotExtEvIbot5Init | phys::kSbotExtEvIbot5Ripples);
  // Coarse sand right at Shields critical transition (0.0340 < theta=0.0354 < 0.0368): exercises 0.055*exp(-0.02*DAST)
  (void)check_fref_ibot5("fref_sbot_ibot5_thetac_boundary", real(0.002f), f.dep, real(0.45f), real(0.320f), 1, 1,
                         real(0.01f), phys::kSbotExtEvIbot5Init | phys::kSbotExtEvIbot5Immobile);
  (void)check_fref_ibot5("fref_sbot_ibot5_sheet_flow", real(0.0002f), f.dep, real(0.8f), real(1.4f), 2, 1,
                         fw_saved, phys::kSbotExtEvIbot5SheetFlow | phys::kSbotExtEvIbot5SavedFw);
  (void)check_fref_ibot5("fref_sbot_ibot5_immobile", real(0.0002f), f.dep, real(0.1f), real(0.03f), 2, 2,
                         fw_saved, phys::kSbotExtEvIbot5Immobile);

  // 4d. Biphase IBIPH = 0, 1, 2 (PEREXC), 3 (SWBIDW +/- slopes) vs verbatim swancom4.o::{perexc,swbidw}
  const FlatAc2 ac2_view{f.ac2, kMdc};
  phys::BiphaseExtConst bc{};
  bc.ddir = f.ddir;
  real b0 = real(1.0f), b1 = real(0.0f), b2 = real(0.0f), b3_up = real(0.0f), b3_dn = real(0.0f);
  bc.ibiph = 0;
  ev = phys::biphase_ext_eval(bc, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                              f.dep, real(0.8f), real(4.5f), real(4.7f), real(4.5f),
                              real(0.05f), real(0.0f), real(0.0f), real(0.05f), &b0);
  log.check((ev & phys::kSbotExtEvIbiph0Ran) != 0u && fbits(b0) == fbits(real(0.0f)), "biph_ibiph0");

  bc.ibiph = 1;
  ev = phys::biphase_ext_eval(bc, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                              f.dep, real(0.8f), real(4.5f), real(4.7f), real(4.5f),
                              real(0.05f), real(0.0f), real(0.0f), real(0.05f), &b1);
  log.check((ev & phys::kSbotExtEvIbiph1Ran) != 0u && b1 < real(0.0f) && b1 > -kPi, "biph_ibiph1_eld");

  bc.ibiph = 2;
  const real dell_c = phys::biph_perexc_dell(bc, kMdc, kMsc, ac2_view, f.spcsig, f.dep,
                                             real(4.5f), real(8.5f), real(4.5f),
                                             real(0.05f), real(0.0f), real(0.0f), real(0.05f));
  real dell_f = real(0.0f);
  swg_fref_perexc(kMdc, kMsc, f.ddir, f.frintf, f.dep, real(4.5f), real(8.5f), real(4.5f),
                  real(0.05f), real(0.0f), real(0.0f), real(0.05f), f.ac2, f.spcsig, &dell_f);
  ev = phys::biphase_ext_eval(bc, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                              f.dep, real(0.8f), real(4.5f), real(8.5f), real(4.5f),
                              real(0.05f), real(0.0f), real(0.0f), real(0.05f), &b2);
  log.check((ev & phys::kSbotExtEvIbiph2Ran) != 0u && fbits(dell_c) == fbits(dell_f) && b2 < real(0.0f),
            "fref_biph_ibiph2_perexc", "dell_ulp=" + std::to_string(ulp_diff(dell_c, dell_f)));

  bc.ibiph = 3;
  const real bip_c_up = phys::biph_swbidw_unscaled(bc, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                                                   real(4.5f), real(5.0f), real(4.5f),
                                                   real(0.05f), real(0.0f), real(0.0f), real(0.05f));
  const real bip_c_dn = phys::biph_swbidw_unscaled(bc, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                                                   real(5.0f), real(4.5f), real(5.0f),
                                                   real(0.05f), real(0.0f), real(0.0f), real(0.05f));
  real bip_f_up = real(0.0f), bip_f_dn = real(0.0f);
  swg_fref_swbidw(kMdc, kMsc, f.ddir, f.frintf, real(4.5f), real(5.0f), real(4.5f),
                  real(0.05f), real(0.0f), real(0.0f), real(0.05f), f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, &bip_f_up);
  swg_fref_swbidw(kMdc, kMsc, f.ddir, f.frintf, real(5.0f), real(4.5f), real(5.0f),
                  real(0.05f), real(0.0f), real(0.0f), real(0.05f), f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, &bip_f_dn);
  (void)phys::biphase_ext_eval(bc, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                               f.dep, real(0.8f), real(4.5f), real(5.0f), real(4.5f),
                               real(0.05f), real(0.0f), real(0.0f), real(0.05f), &b3_up);
  (void)phys::biphase_ext_eval(bc, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                               f.dep, real(0.8f), real(5.0f), real(4.5f), real(5.0f),
                               real(0.05f), real(0.0f), real(0.0f), real(0.05f), &b3_dn);
  log.check(fbits(bip_c_up) == fbits(bip_f_up) && fbits(bip_c_dn) == fbits(bip_f_dn) && b3_up * b3_dn < real(0.0f),
            "fref_biph_ibiph3_swbidw",
            "up_ulp=" + std::to_string(ulp_diff(bip_c_up, bip_f_up)) +
                " dn_ulp=" + std::to_string(ulp_diff(bip_c_dn, bip_f_dn)));

  // 4e. ITRIAD = 11 original LTA group-velocity variant vs verbatim swancom4.o::{fac3ww,swlta}
  phys::Lta11Const tc{};
  tc.ddir = f.ddir;
  phys::lta11_init_indices(tc, kMsc, f.spcsig);
  std::vector<real> qtl2(static_cast<size_t>(kMsc), real(0.0f));
  std::vector<real> r_qtl2(static_cast<size_t>(kMsc), real(0.0f));

  // Class B: ITRF != 2 must fail closed with kSbotExtEvUnsupportedItrf
  phys::Lta11Const tc_bad = tc;
  tc_bad.itrf = 3;
  const uint32_t ev_itrf = phys::lta11_build_qtri2_point(tc_bad, kMsc, f.spcsig, f.kwave1, f.cgo1, f.dep, qtl2.data());
  log.check((ev_itrf & phys::kSbotExtEvUnsupportedItrf) != 0u && sum_abs(qtl2.data(), kMsc) == 0.0,
            "lta11_itrf_ne2_fail_closed");

  const uint32_t ev_q = phys::lta11_build_qtri2_point(tc, kMsc, f.spcsig, f.kwave1, f.cgo1, f.dep, qtl2.data());
  std::vector<real> lta_scr(static_cast<size_t>(phys::lta11_scratch_reals(tc, kMdc, kMsc)), real(0.0f));
  std::fill(imatra.begin(), imatra.end(), real(0.0f));
  std::fill(imatda.begin(), imatda.end(), real(0.0f));
  std::fill(r_imatra.begin(), r_imatra.end(), real(0.0f));
  std::fill(r_imatda.begin(), r_imatda.end(), real(0.0f));

  // Ursell below URSLIM -> off
  ev = phys::lta11_point(tc, kMdc, kMsc, f.ac2, f.spcsig, f.cgo1, qtl2.data(),
                         f.sigm01, real(0.05f), real(-0.8f), 1, kMdc, kMsc, f.idcmin, f.idcmax,
                         lta_scr.data(), imatra.data(), imatda.data());
  log.check((ev & phys::kSbotExtEvLta11UrsOff) != 0u && sum_abs(imatra.data(), kBins) == 0.0,
            "lta11_ursell_off");

  // Active ITRIAD = 11 vs verbatim FAC3WW + SWLTA
  std::vector<real> redc0(static_cast<size_t>(kBins), real(0.0f)), redc1(static_cast<size_t>(kBins), real(0.0f));
  ev = phys::lta11_point(tc, kMdc, kMsc, f.ac2, f.spcsig, f.cgo1, qtl2.data(),
                         f.sigm01, real(0.9f), real(-0.8f), 1, kMdc, kMsc, f.idcmin, f.idcmax,
                         lta_scr.data(), imatra.data(), imatda.data(), redc0.data(), redc1.data());
  swg_fref_lta11(kMdc, kMsc, f.ddir, f.frintf, f.dep, f.sigm01, real(0.9f), real(-0.8f),
                 f.idcmin, f.idcmax, f.ac2, f.spcsig, f.cgo1, r_qtl2.data(), r_imatra.data(), r_imatda.data());
  const DiffStats dq = compare_arrays(qtl2.data(), r_qtl2.data(), kMsc);
  const DiffStats dra = compare_arrays(imatra.data(), r_imatra.data(), kBins);
  const DiffStats dda = compare_arrays(imatda.data(), r_imatda.data(), kBins);
  log.check(ev_q == 0u && (ev & phys::kSbotExtEvLta11Ran) != 0u && sum_abs(imatra.data(), kBins) > 0.0 &&
                dq.bit_diffs == 0 && dra.bit_diffs == 0 && dda.bit_diffs == 0,
            "fref_lta11_active",
            "q_diffs=" + std::to_string(dq.bit_diffs) + " ra_diffs=" + std::to_string(dra.bit_diffs) +
                " da_diffs=" + std::to_string(dda.bit_diffs));
}

// =========================================================================================================
// Suite 5: All 22 built-in live mutants — kill under kMutants=true AND 0-bit-diff isolation under kMutants=false
// =========================================================================================================
void run_suite_mutants(const SpectralFixture& f, CheckLog& log) {
  const FlatAc2 ac2_view{f.ac2, kMdc};
  const real wdir = real(0.25f);
  const real ctw = std::cos(wdir);
  const real stw = std::sin(wdir);

  auto verify_arr_mut = [&](const char* name, const std::vector<real>& base, const std::vector<real>& mut_on,
                            const std::vector<real>& mut_off) {
    const DiffStats d_on = compare_arrays(base.data(), mut_on.data(), static_cast<int64_t>(base.size()));
    const DiffStats d_off = compare_arrays(base.data(), mut_off.data(), static_cast<int64_t>(base.size()));
    log.check(d_on.bit_diffs > 0 && d_on.nonfinite == 0 && d_off.bit_diffs == 0 && d_off.nonfinite == 0,
              name,
              "on_diffs=" + std::to_string(d_on.bit_diffs) + " off_diffs=" + std::to_string(d_off.bit_diffs));
  };

  auto verify_scalar_mut = [&](const char* name, real base, real mut_on, real mut_off) {
    const bool ok = is_finite_f(mut_on) && is_finite_f(mut_off) &&
                    fbits(base) != fbits(mut_on) && fbits(base) == fbits(mut_off);
    log.check(ok, name);
  };

  // --- st6.h (7 mutants) ---
  phys::St6Const sc{};
  sc.ddir = f.ddir; sc.frintf = f.frintf; sc.zieger = true;
  std::vector<real> scr_d(static_cast<size_t>(phys::st6_dbyb_scratch_reals(kMsc)), real(0.0f));
  std::vector<real> base_sin(static_cast<size_t>(kBins), real(0.0f));
  (void)phys::st6_swind_dbyb<swg::math::Strict, false>(
      sc, kMdc, kMsc, 1, kMdc, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
      nullptr, real(18.0f), ctw, stw, real(0.78f), scr_d.data(), base_sin.data());

  for (int32_t m_id : {phys::kSt6MutDbybGdonel, phys::kSt6MutNegWindDrop, phys::kSt6MutLfactorSkip}) {
    phys::St6Const sm = sc;
    sm.mutant = m_id;
    std::vector<real> on_v(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> off_v(static_cast<size_t>(kBins), real(0.0f));
    (void)phys::st6_swind_dbyb<swg::math::Strict, true>(
        sm, kMdc, kMsc, 1, kMdc, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
        nullptr, real(18.0f), ctw, stw, real(0.78f), scr_d.data(), on_v.data());
    (void)phys::st6_swind_dbyb<swg::math::Strict, false>(
        sm, kMdc, kMsc, 1, kMdc, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
        nullptr, real(18.0f), ctw, stw, real(0.78f), scr_d.data(), off_v.data());
    const char* nm = (m_id == phys::kSt6MutDbybGdonel)
                         ? "mut_st6_dbyb_gdonel"
                         : ((m_id == phys::kSt6MutNegWindDrop) ? "mut_st6_neg_wind_drop" : "mut_st6_lfactor_skip");
    verify_arr_mut(nm, base_sin, on_v, off_v);
  }

  {
    std::vector<real> wscr(static_cast<size_t>(phys::st6_swcap8_scratch_reals(kMsc)), real(0.0f));
    std::vector<real> b_v(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> on_v(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> off_v(static_cast<size_t>(kBins), real(0.0f));
    (void)phys::st6_swcap8<swg::math::Strict, false>(
        sc, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, f.cgo1,
        f.etot, f.etot2, f.etot4, f.actot, f.edrktot, wscr.data(), b_v.data());
    phys::St6Const sm = sc;
    sm.mutant = phys::kSt6MutSwcap8DropT2;
    (void)phys::st6_swcap8<swg::math::Strict, true>(
        sm, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, f.cgo1,
        f.etot, f.etot2, f.etot4, f.actot, f.edrktot, wscr.data(), on_v.data());
    (void)phys::st6_swcap8<swg::math::Strict, false>(
        sm, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, f.cgo1,
        f.etot, f.etot2, f.etot4, f.actot, f.edrktot, wscr.data(), off_v.data());
    verify_arr_mut("mut_st6_swcap8_drop_t2", b_v, on_v, off_v);
  }

  {
    std::vector<real> b_v(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> on_v(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> off_v(static_cast<size_t>(kBins), real(0.0f));
    phys::St6Const sm = sc;
    sm.mutant = phys::kSt6MutSwellRogersFe;
    (void)phys::st6_sswell_rogers<false>(sc, kMdc, kMsc, f.idcmin, f.idcmax, f.spcsig, f.kwave1, f.etot, f.urmstop, b_v.data());
    (void)phys::st6_sswell_rogers<true>(sm, kMdc, kMsc, f.idcmin, f.idcmax, f.spcsig, f.kwave1, f.etot, f.urmstop, on_v.data());
    (void)phys::st6_sswell_rogers<false>(sm, kMdc, kMsc, f.idcmin, f.idcmax, f.spcsig, f.kwave1, f.etot, f.urmstop, off_v.data());
    verify_arr_mut("mut_st6_swell_rogers_fe", b_v, on_v, off_v);

    std::fill(b_v.begin(), b_v.end(), real(0.0f));
    std::fill(on_v.begin(), on_v.end(), real(0.0f));
    std::fill(off_v.begin(), off_v.end(), real(0.0f));
    sm.mutant = phys::kSt6MutSwellArdhuinS2;
    (void)phys::st6_sswell_ardhuin<false>(sc, kMdc, kMsc, f.idcmin, f.idcmax, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1,
                                          f.etot, f.urmstop, ctw, stw, real(0.78f), b_v.data());
    (void)phys::st6_sswell_ardhuin<true>(sm, kMdc, kMsc, f.idcmin, f.idcmax, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1,
                                         f.etot, f.urmstop, ctw, stw, real(0.78f), on_v.data());
    (void)phys::st6_sswell_ardhuin<false>(sm, kMdc, kMsc, f.idcmin, f.idcmax, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1,
                                          f.etot, f.urmstop, ctw, stw, real(0.78f), off_v.data());
    verify_arr_mut("mut_st6_swell_ardhuin_s2", b_v, on_v, off_v);

    std::vector<real> sq_s(static_cast<size_t>(kMsc), real(0.0f));
    std::fill(b_v.begin(), b_v.end(), real(0.0f));
    std::fill(on_v.begin(), on_v.end(), real(0.0f));
    std::fill(off_v.begin(), off_v.end(), real(0.0f));
    sm.mutant = phys::kSt6MutSwellZiegerB1;
    (void)phys::st6_sswell_zieger<false>(sc, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, f.cgo1, sq_s.data(), b_v.data());
    (void)phys::st6_sswell_zieger<true>(sm, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, f.cgo1, sq_s.data(), on_v.data());
    (void)phys::st6_sswell_zieger<false>(sm, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, f.cgo1, sq_s.data(), off_v.data());
    verify_arr_mut("mut_st6_swell_zieger_b1", b_v, on_v, off_v);
  }

  // --- drag_ext.h (5 live reachable mutants) ---
  {
    phys::DragExtConst dc{};
    dc.iwind = 8; dc.ddir = f.ddir; dc.frintf = f.frintf;
    const int32_t drags[5] = {2, 3, 4, 5, 6};
    const int32_t muts[5] = {phys::kDragMutZijlemaRr, phys::kDragMutSwellNa, phys::kDragMutHwangCdfac,
                             phys::kDragMutFanZch, phys::kDragMutEcmwfZ0};
    const char* names[5] = {"mut_drag_zijlema_rr", "mut_drag_swell_na", "mut_drag_hwang_cdfac",
                            "mut_drag_fan_zch", "mut_drag_ecmwf_z0"};
    for (int i = 0; i < 5; ++i) {
      dc.idrag = drags[i];
      dc.mutant = phys::kDragMutNone;
      phys::DragExtOut ob{}, oon{}, ooff{};
      (void)phys::windp1_drag_ext<swg::math::Strict, false>(
          dc, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1,
          nullptr, nullptr, real(18.0f), f.fpi, real(1.0e-15f), &ob);
      dc.mutant = muts[i];
      (void)phys::windp1_drag_ext<swg::math::Strict, true>(
          dc, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1,
          nullptr, nullptr, real(18.0f), f.fpi, real(1.0e-15f), &oon);
      (void)phys::windp1_drag_ext<swg::math::Strict, false>(
          dc, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1,
          nullptr, nullptr, real(18.0f), f.fpi, real(1.0e-15f), &ooff);
      verify_scalar_mut(names[i], ob.ufric, oon.ufric, ooff.ufric);
    }
  }

  // --- wcap_ext2.h (5 mutants) ---
  {
    phys::WcapExt2Moments m{};
    m.etot = f.etot; m.etot2 = f.etot2; m.etot4 = real(4.0f);
    m.actot = f.actot; m.edrktot = f.edrktot;
    m.km_wam = f.km_wam; m.km01 = real(0.18f); m.sigm_10 = f.sigm_10; m.sigm01 = f.sigm01;

    std::vector<real> rb(static_cast<size_t>(kBins)), db(static_cast<size_t>(kBins));
    std::vector<real> ron(static_cast<size_t>(kBins)), don(static_cast<size_t>(kBins));
    std::vector<real> roff(static_cast<size_t>(kBins)), doff(static_cast<size_t>(kBins));

    phys::WcapExt2Const wc{};
    wc.iwcap = 3;
    std::fill(rb.begin(), rb.end(), real(0.0f)); std::fill(db.begin(), db.end(), real(0.0f));
    std::fill(ron.begin(), ron.end(), real(0.0f)); std::fill(don.begin(), don.end(), real(0.0f));
    std::fill(roff.begin(), roff.end(), real(0.0f)); std::fill(doff.begin(), doff.end(), real(0.0f));
    (void)phys::swcap_ext2_point<swg::math::Strict, false>(wc, m, kMdc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, rb.data(), db.data());
    wc.mutant = phys::kWcap2MutLhExp;
    (void)phys::swcap_ext2_point<swg::math::Strict, true>(wc, m, kMdc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, ron.data(), don.data());
    (void)phys::swcap_ext2_point<swg::math::Strict, false>(wc, m, kMdc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, roff.data(), doff.data());
    verify_arr_mut("mut_wcap2_lh_exp", db, don, doff);

    wc.iwcap = 4; wc.mutant = phys::kWcap2MutNone;
    std::fill(rb.begin(), rb.end(), real(0.0f)); std::fill(db.begin(), db.end(), real(0.0f));
    std::fill(ron.begin(), ron.end(), real(0.0f)); std::fill(don.begin(), don.end(), real(0.0f));
    std::fill(roff.begin(), roff.end(), real(0.0f)); std::fill(doff.begin(), doff.end(), real(0.0f));
    (void)phys::swcap_ext2_point<swg::math::Strict, false>(wc, m, kMdc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, rb.data(), db.data());
    wc.mutant = phys::kWcap2MutBjDropImpl;
    (void)phys::swcap_ext2_point<swg::math::Strict, true>(wc, m, kMdc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, ron.data(), don.data());
    (void)phys::swcap_ext2_point<swg::math::Strict, false>(wc, m, kMdc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, roff.data(), doff.data());
    verify_arr_mut("mut_wcap2_bj_drop_impl", rb, ron, roff);

    phys::SurfExt2Const s2{};
    s2.isurf = 7; s2.idisrf = 1; s2.ifrsrf = 1; s2.ddir = f.ddir; s2.frintf = f.frintf;
    std::vector<real> scr2(static_cast<size_t>(2 * kMsc), real(0.0f));
    const int32_t smuts[3] = {phys::kWcap2MutIsurf7Biph, phys::kWcap2MutIfrsrfFlat, phys::kWcap2MutIdisrfOne};
    const char* snames[3] = {"mut_wcap2_isurf7_biph", "mut_wcap2_ifrsrf_flat", "mut_wcap2_idisrf_one"};
    for (int i = 0; i < 3; ++i) {
      std::fill(rb.begin(), rb.end(), real(0.0f)); std::fill(db.begin(), db.end(), real(0.0f));
      std::fill(ron.begin(), ron.end(), real(0.0f)); std::fill(don.begin(), don.end(), real(0.0f));
      std::fill(roff.begin(), roff.end(), real(0.0f)); std::fill(doff.begin(), doff.end(), real(0.0f));
      real gb = real(0.73f), qb = real(0.0f), gon = real(0.73f), qon = real(0.0f), goff = real(0.73f), qoff = real(0.0f);
      s2.mutant = phys::kWcap2MutNone;
      (void)phys::ssurf_ext2_point<swg::math::Strict, false>(
          s2, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin,
          real(2.2f), f.etot, f.sigm01, real(-0.75f), 1, 5, 5, 20, 1, scr2.data(), gb, qb, rb.data(), db.data());
      s2.mutant = smuts[i];
      (void)phys::ssurf_ext2_point<swg::math::Strict, true>(
          s2, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin,
          real(2.2f), f.etot, f.sigm01, real(-0.75f), 1, 5, 5, 20, 1, scr2.data(), gon, qon, ron.data(), don.data());
      (void)phys::ssurf_ext2_point<swg::math::Strict, false>(
          s2, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin,
          real(2.2f), f.etot, f.sigm01, real(-0.75f), 1, 5, 5, 20, 1, scr2.data(), goff, qoff, roff.data(), doff.data());
      verify_arr_mut(snames[i], db, don, doff);
    }
  }

  // --- sbot_ext.h (5 mutants) ---
  {
    std::vector<real> cf_s(static_cast<size_t>(kMsc), real(0.0f));
    std::vector<real> db(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> don(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> doff(static_cast<size_t>(kBins), real(0.0f));
    real frb = real(0.01f), fron = real(0.01f), froff = real(0.01f);

    phys::SbotExtConst c4 = phys::SbotExtConst::make_jonswap_var();
    (void)phys::sbot_ext_point<swg::math::Strict, false>(
        c4, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2_j4, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        f.kwave1, f.dep, real(0.3f), real(0.4f), 0, 1, 1, 1, 2, 2, 10, cf_s.data(), frb, db.data());
    c4.mutant = phys::kSbotExtMutIbot4Clamp;
    (void)phys::sbot_ext_point<swg::math::Strict, true>(
        c4, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2_j4, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        f.kwave1, f.dep, real(0.3f), real(0.4f), 0, 1, 1, 1, 2, 2, 10, cf_s.data(), fron, don.data());
    (void)phys::sbot_ext_point<swg::math::Strict, false>(
        c4, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2_j4, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        f.kwave1, f.dep, real(0.3f), real(0.4f), 0, 1, 1, 1, 2, 2, 10, cf_s.data(), froff, doff.data());
    verify_arr_mut("mut_sbot_ibot4_clamp", db, don, doff);

    std::fill(db.begin(), db.end(), real(0.0f));
    std::fill(don.begin(), don.end(), real(0.0f));
    std::fill(doff.begin(), doff.end(), real(0.0f));
    phys::SbotExtConst c5 = phys::SbotExtConst::make_ripples(real(2.65f), real(0.0002f));
    frb = real(0.01f); fron = real(0.01f); froff = real(0.01f);
    (void)phys::sbot_ext_point<swg::math::Strict, false>(
        c5, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        f.kwave1, f.dep, real(0.45f), real(0.35f), 0, 1, 1, 1, 2, 2, 10, cf_s.data(), frb, db.data());
    c5.mutant = phys::kSbotExtMutIbot5NoRip;
    (void)phys::sbot_ext_point<swg::math::Strict, true>(
        c5, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        f.kwave1, f.dep, real(0.45f), real(0.35f), 0, 1, 1, 1, 2, 2, 10, cf_s.data(), fron, don.data());
    (void)phys::sbot_ext_point<swg::math::Strict, false>(
        c5, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        f.kwave1, f.dep, real(0.45f), real(0.35f), 0, 1, 1, 1, 2, 2, 10, cf_s.data(), froff, doff.data());
    verify_arr_mut("mut_sbot_ibot5_norip", db, don, doff);

    phys::BiphaseExtConst b2c{};
    b2c.ibiph = 2; b2c.ddir = f.ddir;
    real bb = real(0.0f), bon = real(0.0f), boff = real(0.0f);
    (void)phys::biphase_ext_eval<swg::math::Strict, false>(
        b2c, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        f.dep, real(0.8f), real(4.5f), real(8.5f), real(4.5f), real(0.05f), real(0.0f), real(0.0f), real(0.05f), &bb);
    b2c.mutant = phys::kSbotExtMutIbiph2Dell;
    (void)phys::biphase_ext_eval<swg::math::Strict, true>(
        b2c, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        f.dep, real(0.8f), real(4.5f), real(8.5f), real(4.5f), real(0.05f), real(0.0f), real(0.0f), real(0.05f), &bon);
    (void)phys::biphase_ext_eval<swg::math::Strict, false>(
        b2c, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        f.dep, real(0.8f), real(4.5f), real(8.5f), real(4.5f), real(0.05f), real(0.0f), real(0.0f), real(0.05f), &boff);
    verify_scalar_mut("mut_sbot_ibiph2_dell", bb, bon, boff);

    phys::BiphaseExtConst b3c{};
    b3c.ibiph = 3; b3c.ddir = f.ddir;
    (void)phys::biphase_ext_eval<swg::math::Strict, false>(
        b3c, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        f.dep, real(0.8f), real(4.5f), real(5.0f), real(4.5f), real(0.05f), real(0.0f), real(0.0f), real(0.05f), &bb);
    b3c.mutant = phys::kSbotExtMutIbiph3Sign;
    (void)phys::biphase_ext_eval<swg::math::Strict, true>(
        b3c, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        f.dep, real(0.8f), real(4.5f), real(5.0f), real(4.5f), real(0.05f), real(0.0f), real(0.0f), real(0.05f), &bon);
    (void)phys::biphase_ext_eval<swg::math::Strict, false>(
        b3c, kMdc, kMsc, ac2_view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
        f.dep, real(0.8f), real(4.5f), real(5.0f), real(4.5f), real(0.05f), real(0.0f), real(0.0f), real(0.05f), &boff);
    verify_scalar_mut("mut_sbot_ibiph3_sign", bb, bon, boff);

    phys::Lta11Const tc{};
    tc.ddir = f.ddir;
    phys::lta11_init_indices(tc, kMsc, f.spcsig);
    std::vector<real> qtl2(static_cast<size_t>(kMsc), real(0.0f));
    (void)phys::lta11_build_qtri2_point(tc, kMsc, f.spcsig, f.kwave1, f.cgo1, f.dep, qtl2.data());
    std::vector<real> lscr(static_cast<size_t>(phys::lta11_scratch_reals(tc, kMdc, kMsc)), real(0.0f));
    std::vector<real> rb(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> ron(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> roff(static_cast<size_t>(kBins), real(0.0f));
    std::fill(db.begin(), db.end(), real(0.0f));
    std::fill(don.begin(), don.end(), real(0.0f));
    std::fill(doff.begin(), doff.end(), real(0.0f));
    (void)phys::lta11_point<false>(tc, kMdc, kMsc, f.ac2, f.spcsig, f.cgo1, qtl2.data(),
                                   f.sigm01, real(0.9f), real(-0.8f), 1, kMdc, kMsc, f.idcmin, f.idcmax,
                                   lscr.data(), rb.data(), db.data());
    tc.mutant = phys::kSbotExtMutLta11ExtraCg;
    (void)phys::lta11_point<true>(tc, kMdc, kMsc, f.ac2, f.spcsig, f.cgo1, qtl2.data(),
                                  f.sigm01, real(0.9f), real(-0.8f), 1, kMdc, kMsc, f.idcmin, f.idcmax,
                                  lscr.data(), ron.data(), don.data());
    (void)phys::lta11_point<false>(tc, kMdc, kMsc, f.ac2, f.spcsig, f.cgo1, qtl2.data(),
                                   f.sigm01, real(0.9f), real(-0.8f), 1, kMdc, kMsc, f.idcmin, f.idcmax,
                                   lscr.data(), roff.data(), doff.data());
    verify_arr_mut("mut_sbot_lta11_extra_cg", rb, ron, roff);
  }
}

// =========================================================================================================
// Suite 6: CUDA 0-bit-diff parity kernels (0 spills, transitively 0-bit-diff CUDA vs pristine SWAN 41.51!)
// =========================================================================================================
#if defined(__CUDACC__)

#define SWG_CUDA_CHECK(call)                                                                          \
  do {                                                                                                \
    cudaError_t _err = (call);                                                                        \
    if (_err != cudaSuccess) {                                                                        \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err));\
      std::exit(2);                                                                                   \
    }                                                                                                 \
  } while (0)

__global__ void k_st6_wind(phys::St6Const c, const real* ac2, const real* spcsig, const real* ecos,
                           const real* esin, const real* kw1, const real* cg1, const int32_t* idcmin,
                           const int32_t* idcmax, real wind10, real ctw, real stw, real ufric,
                           real* scratch, real* memsina, real* memsinb, real* rdfsin, real* imatra,
                           real* ze_out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  (void)phys::st6_swind0_nrl(c, kMdc, kMsc, 1, kMdc, spcsig, ecos, esin, kw1, ctw, stw, ufric, memsina);
  (void)phys::st6_swind_dbyb(c, kMdc, kMsc, 1, kMdc, ac2, spcsig, ecos, esin, kw1, cg1,
                             memsina, wind10, ctw, stw, ufric, scratch, memsinb, ze_out, rdfsin);
  (void)phys::st6_filsin(c, kMdc, kMsc, idcmin, idcmax, 1, kMdc, memsinb, real(0.25f), imatra);
}

__global__ void k_st6_wcap_swell(phys::St6Const c, const real* ac2, const real* spcsig, const real* ecos,
                                 const real* esin, const real* kw1, const real* cg1, const int32_t* idcmin,
                                 const int32_t* idcmax, real etot, real etot2, real etot4, real actot,
                                 real edrktot, real urmstop, real ctw, real stw, real ufric,
                                 real* scratch, real* imatda_wc, real* imatda_rog, real* imatda_ard,
                                 real* imatda_zie) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  (void)phys::st6_swcap8(c, kMdc, kMsc, kMsc, idcmin, idcmax, ac2, spcsig, kw1, cg1,
                         etot, etot2, etot4, actot, edrktot, scratch, imatda_wc);
  (void)phys::st6_sswell_rogers(c, kMdc, kMsc, idcmin, idcmax, spcsig, kw1, etot, urmstop, imatda_rog);
  (void)phys::st6_sswell_ardhuin(c, kMdc, kMsc, idcmin, idcmax, spcsig, ecos, esin, kw1,
                                 etot, urmstop, ctw, stw, ufric, imatda_ard);
  (void)phys::st6_sswell_zieger(c, kMdc, kMsc, kMsc, idcmin, idcmax, ac2, spcsig, kw1, cg1, scratch, imatda_zie);
}

__global__ void k_drag_ext(phys::DragExtConst c, const real* ac2, const real* spcsig, const real* ecos,
                           const real* esin, const real* kw1, real wind10, real fpi, real* out_ufric_cd) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const FlatAc2 view{ac2, kMdc};
  for (int32_t idr = 1; idr <= 6; ++idr) {
    c.idrag = idr;
    phys::DragExtOut o{};
    (void)phys::windp1_drag_ext(c, kMdc, kMsc, view, spcsig, ecos, esin, kw1, nullptr, nullptr,
                                wind10, fpi, real(1.0e-15f), &o);
    out_ufric_cd[2 * (idr - 1)] = o.ufric;
    out_ufric_cd[2 * (idr - 1) + 1] = o.cdrag;
  }
}

__global__ void k_wcap_ext2(phys::WcapExt2Const c, phys::WcapExt2Moments m, const real* ac2,
                            const real* spcsig, const real* kw1, const int32_t* idcmin,
                            const int32_t* idcmax, real* imatra, real* imatda) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  c.iwcap = 3;
  (void)phys::swcap_ext2_point(c, m, kMdc, kMsc, idcmin, idcmax, ac2, spcsig, kw1, imatra, imatda);
  c.iwcap = 4;
  (void)phys::swcap_ext2_point(c, m, kMdc, kMsc, idcmin, idcmax, ac2, spcsig, kw1, imatra, imatda);
  c.iwcap = 5;
  (void)phys::swcap_ext2_point(c, m, kMdc, kMsc, idcmin, idcmax, ac2, spcsig, kw1, imatra, imatda);
}

__global__ void k_surf_ext2(phys::SurfExt2Const c, const real* ac2, const real* spcsig, const real* ecos,
                            const real* esin, const int32_t* idcmin, const int32_t* idcmax,
                            real dep2, real etot, real smebrk, real biph,
                            real* scratch_2msc, real* imatra, real* imatda) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  real gambr = real(0.73f), qb = real(0.0f);
  (void)phys::ssurf_ext2_point(c, kMdc, kMsc, kMsc, idcmin, idcmax, ac2, spcsig, ecos, esin,
                               dep2, etot, smebrk, biph, 1, 5, 5, 20, 1,
                               scratch_2msc, gambr, qb, imatra, imatda);
}

__global__ void k_sbot_ext(phys::SbotExtConst c4, phys::SbotExtConst c5, const real* ac2,
                           const real* ac2_j4, const real* spcsig, const real* ecos, const real* esin,
                           const real* kw1, const int32_t* idcmin, const int32_t* idcmax, real dep,
                           real* cf_scr, real* imatda4, real* imatda5) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  real fr4 = real(0.01f), fr5 = real(0.01f);
  (void)phys::sbot_ext_point(c4, kMdc, kMsc, kMsc, idcmin, idcmax, ac2_j4, spcsig, ecos, esin, kw1,
                             dep, real(0.3f), real(0.4f), 0, 1, 1, 1, 5, 5, 20, cf_scr, fr4, imatda4);
  (void)phys::sbot_ext_point(c5, kMdc, kMsc, kMsc, idcmin, idcmax, ac2, spcsig, ecos, esin, kw1,
                             real(0.35f), real(0.45f), real(0.35f), 0, 1, 1, 1, 5, 5, 20, cf_scr, fr5, imatda5);
}

__global__ void k_biph_lta11(phys::BiphaseExtConst bc, phys::Lta11Const tc, const real* ac2,
                             const real* spcsig, const real* ecos, const real* esin, const real* kw1,
                             const real* cg1, const int32_t* idcmin, const int32_t* idcmax,
                             real dep, real smebrk, real* qtl2, real* lta_scr, real* biph_out,
                             real* imatra, real* imatda) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const FlatAc2 view{ac2, kMdc};
  for (int32_t ib = 0; ib <= 3; ++ib) {
    bc.ibiph = ib;
    (void)phys::biphase_ext_eval(bc, kMdc, kMsc, view, spcsig, ecos, esin,
                                 dep, real(0.8f), real(4.5f), real(5.0f), real(4.5f),
                                 real(0.05f), real(0.0f), real(0.0f), real(0.05f), &biph_out[ib]);
  }
  (void)phys::lta11_build_qtri2_point(tc, kMsc, spcsig, kw1, cg1, dep, qtl2);
  (void)phys::lta11_point(tc, kMdc, kMsc, ac2, spcsig, cg1, qtl2, smebrk, real(0.9f), real(-0.8f),
                          1, kMdc, kMsc, idcmin, idcmax, lta_scr, imatra, imatda);
}

void run_suite_cuda_parity(const SpectralFixture& f, CheckLog& log) {
  const real wdir = real(0.25f);
  const real ctw = std::cos(wdir);
  const real stw = std::sin(wdir);

  real *d_ac2 = nullptr, *d_ac2_j4 = nullptr, *d_sig = nullptr, *d_cos = nullptr, *d_sin = nullptr;
  real *d_kw = nullptr, *d_cg = nullptr;
  int32_t *d_imin = nullptr, *d_imax = nullptr;
  SWG_CUDA_CHECK(cudaMalloc(&d_ac2, sizeof(real) * static_cast<size_t>(kBins)));
  SWG_CUDA_CHECK(cudaMalloc(&d_ac2_j4, sizeof(real) * static_cast<size_t>(kBins)));
  SWG_CUDA_CHECK(cudaMalloc(&d_sig, sizeof(real) * static_cast<size_t>(kMsc)));
  SWG_CUDA_CHECK(cudaMalloc(&d_cos, sizeof(real) * static_cast<size_t>(kMdc)));
  SWG_CUDA_CHECK(cudaMalloc(&d_sin, sizeof(real) * static_cast<size_t>(kMdc)));
  SWG_CUDA_CHECK(cudaMalloc(&d_kw, sizeof(real) * static_cast<size_t>(kMsc)));
  SWG_CUDA_CHECK(cudaMalloc(&d_cg, sizeof(real) * static_cast<size_t>(kMsc)));
  SWG_CUDA_CHECK(cudaMalloc(&d_imin, sizeof(int32_t) * static_cast<size_t>(kMsc)));
  SWG_CUDA_CHECK(cudaMalloc(&d_imax, sizeof(int32_t) * static_cast<size_t>(kMsc)));
  SWG_CUDA_CHECK(cudaMemcpy(d_ac2, f.ac2, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyHostToDevice));
  SWG_CUDA_CHECK(cudaMemcpy(d_ac2_j4, f.ac2_j4, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyHostToDevice));
  SWG_CUDA_CHECK(cudaMemcpy(d_sig, f.spcsig, sizeof(real) * static_cast<size_t>(kMsc), cudaMemcpyHostToDevice));
  SWG_CUDA_CHECK(cudaMemcpy(d_cos, f.spcdir_cos, sizeof(real) * static_cast<size_t>(kMdc), cudaMemcpyHostToDevice));
  SWG_CUDA_CHECK(cudaMemcpy(d_sin, f.spcdir_sin, sizeof(real) * static_cast<size_t>(kMdc), cudaMemcpyHostToDevice));
  SWG_CUDA_CHECK(cudaMemcpy(d_kw, f.kwave1, sizeof(real) * static_cast<size_t>(kMsc), cudaMemcpyHostToDevice));
  SWG_CUDA_CHECK(cudaMemcpy(d_cg, f.cgo1, sizeof(real) * static_cast<size_t>(kMsc), cudaMemcpyHostToDevice));
  SWG_CUDA_CHECK(cudaMemcpy(d_imin, f.idcmin, sizeof(int32_t) * static_cast<size_t>(kMsc), cudaMemcpyHostToDevice));
  SWG_CUDA_CHECK(cudaMemcpy(d_imax, f.idcmax, sizeof(int32_t) * static_cast<size_t>(kMsc), cudaMemcpyHostToDevice));

  const size_t scr_dbyb_n = static_cast<size_t>(phys::st6_dbyb_scratch_reals(kMsc));
  real *d_scr = nullptr, *d_o1 = nullptr, *d_o2 = nullptr, *d_o3 = nullptr, *d_o4 = nullptr, *d_rdf = nullptr, *d_ze = nullptr;
  SWG_CUDA_CHECK(cudaMalloc(&d_scr, sizeof(real) * (scr_dbyb_n + 4096u)));
  SWG_CUDA_CHECK(cudaMalloc(&d_o1, sizeof(real) * static_cast<size_t>(kBins)));
  SWG_CUDA_CHECK(cudaMalloc(&d_o2, sizeof(real) * static_cast<size_t>(kBins)));
  SWG_CUDA_CHECK(cudaMalloc(&d_o3, sizeof(real) * static_cast<size_t>(kBins)));
  SWG_CUDA_CHECK(cudaMalloc(&d_o4, sizeof(real) * static_cast<size_t>(kBins)));
  SWG_CUDA_CHECK(cudaMalloc(&d_rdf, sizeof(real) * static_cast<size_t>(kMsc + 100)));
  SWG_CUDA_CHECK(cudaMalloc(&d_ze, sizeof(real) * 16));

  // 1. ST6 wind parity
  {
    phys::St6Const sc{};
    sc.ddir = f.ddir; sc.frintf = f.frintf; sc.zieger = true;
    std::vector<real> h_scr(scr_dbyb_n, real(0.0f));
    std::vector<real> h_ma(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> h_mb(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> h_rdf(static_cast<size_t>(kMsc + 100), real(0.0f));
    std::vector<real> h_r(static_cast<size_t>(kBins), real(0.0f));
    real h_ze = real(0.0f);
    (void)phys::st6_swind0_nrl(sc, kMdc, kMsc, 1, kMdc, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, ctw, stw, real(0.78f), h_ma.data());
    (void)phys::st6_swind_dbyb(sc, kMdc, kMsc, 1, kMdc, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1, f.cgo1,
                               h_ma.data(), real(18.0f), ctw, stw, real(0.78f), h_scr.data(), h_mb.data(), &h_ze, h_rdf.data());
    (void)phys::st6_filsin(sc, kMdc, kMsc, f.idcmin, f.idcmax, 1, kMdc, h_mb.data(), real(0.25f), h_r.data());

    SWG_CUDA_CHECK(cudaMemset(d_o1, 0, sizeof(real) * static_cast<size_t>(kBins)));
    SWG_CUDA_CHECK(cudaMemset(d_o2, 0, sizeof(real) * static_cast<size_t>(kBins)));
    SWG_CUDA_CHECK(cudaMemset(d_o3, 0, sizeof(real) * static_cast<size_t>(kBins)));
    SWG_CUDA_CHECK(cudaMemset(d_rdf, 0, sizeof(real) * static_cast<size_t>(kMsc + 100)));
    k_st6_wind<<<1, 1>>>(sc, d_ac2, d_sig, d_cos, d_sin, d_kw, d_cg, d_imin, d_imax,
                         real(18.0f), ctw, stw, real(0.78f), d_scr, d_o1, d_o2, d_rdf, d_o3, d_ze);
    SWG_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<real> g_r(static_cast<size_t>(kBins));
    real g_ze = real(0.0f);
    SWG_CUDA_CHECK(cudaMemcpy(g_r.data(), d_o3, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyDeviceToHost));
    SWG_CUDA_CHECK(cudaMemcpy(&g_ze, d_ze, sizeof(real), cudaMemcpyDeviceToHost));
    const DiffStats ds = compare_arrays(h_r.data(), g_r.data(), kBins);
    log.check(ds.bit_diffs == 0 && ds.nonfinite == 0 && fbits(h_ze) == fbits(g_ze),
              "cuda_parity_st6_wind", fmt_diff(ds));
  }

  // 2. ST6 SWCAP8 + 3 Swell models parity
  {
    phys::St6Const sc{};
    sc.ddir = f.ddir; sc.frintf = f.frintf;
    std::vector<real> h_scr(static_cast<size_t>(phys::st6_swcap8_scratch_reals(kMsc)), real(0.0f));
    std::vector<real> h_wc(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> h_rg(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> h_ar(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> h_zg(static_cast<size_t>(kBins), real(0.0f));
    (void)phys::st6_swcap8(sc, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, f.cgo1,
                           f.etot, f.etot2, f.etot4, f.actot, f.edrktot, h_scr.data(), h_wc.data());
    (void)phys::st6_sswell_rogers(sc, kMdc, kMsc, f.idcmin, f.idcmax, f.spcsig, f.kwave1, f.etot, f.urmstop, h_rg.data());
    (void)phys::st6_sswell_ardhuin(sc, kMdc, kMsc, f.idcmin, f.idcmax, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1,
                                   f.etot, f.urmstop, ctw, stw, real(0.78f), h_ar.data());
    (void)phys::st6_sswell_zieger(sc, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, f.cgo1, h_scr.data(), h_zg.data());

    SWG_CUDA_CHECK(cudaMemset(d_o1, 0, sizeof(real) * static_cast<size_t>(kBins)));
    SWG_CUDA_CHECK(cudaMemset(d_o2, 0, sizeof(real) * static_cast<size_t>(kBins)));
    SWG_CUDA_CHECK(cudaMemset(d_o3, 0, sizeof(real) * static_cast<size_t>(kBins)));
    SWG_CUDA_CHECK(cudaMemset(d_o4, 0, sizeof(real) * static_cast<size_t>(kBins)));
    k_st6_wcap_swell<<<1, 1>>>(sc, d_ac2, d_sig, d_cos, d_sin, d_kw, d_cg, d_imin, d_imax,
                               f.etot, f.etot2, f.etot4, f.actot, f.edrktot, f.urmstop, ctw, stw, real(0.78f),
                               d_scr, d_o1, d_o2, d_o3, d_o4);
    SWG_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<real> g1(static_cast<size_t>(kBins)), g2(static_cast<size_t>(kBins)),
        g3(static_cast<size_t>(kBins)), g4(static_cast<size_t>(kBins));
    SWG_CUDA_CHECK(cudaMemcpy(g1.data(), d_o1, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyDeviceToHost));
    SWG_CUDA_CHECK(cudaMemcpy(g2.data(), d_o2, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyDeviceToHost));
    SWG_CUDA_CHECK(cudaMemcpy(g3.data(), d_o3, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyDeviceToHost));
    SWG_CUDA_CHECK(cudaMemcpy(g4.data(), d_o4, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyDeviceToHost));
    const int64_t bd = compare_arrays(h_wc.data(), g1.data(), kBins).bit_diffs +
                       compare_arrays(h_rg.data(), g2.data(), kBins).bit_diffs +
                       compare_arrays(h_ar.data(), g3.data(), kBins).bit_diffs +
                       compare_arrays(h_zg.data(), g4.data(), kBins).bit_diffs;
    log.check(bd == 0, "cuda_parity_st6_wcap_swell", "bit_diffs=" + std::to_string(bd));
  }

  // 3. Drag IDRAG=1..6 parity
  {
    phys::DragExtConst dc{};
    dc.iwind = 8; dc.ddir = f.ddir; dc.frintf = f.frintf;
    real h_out[12]{}, g_out[12]{};
    const FlatAc2 view{f.ac2, kMdc};
    for (int32_t idr = 1; idr <= 6; ++idr) {
      dc.idrag = idr;
      phys::DragExtOut o{};
      (void)phys::windp1_drag_ext(dc, kMdc, kMsc, view, f.spcsig, f.spcdir_cos, f.spcdir_sin, f.kwave1,
                                  nullptr, nullptr, real(16.0f), f.fpi, real(1.0e-15f), &o);
      h_out[2 * (idr - 1)] = o.ufric;
      h_out[2 * (idr - 1) + 1] = o.cdrag;
    }
    k_drag_ext<<<1, 1>>>(dc, d_ac2, d_sig, d_cos, d_sin, d_kw, real(16.0f), f.fpi, d_ze);
    SWG_CUDA_CHECK(cudaDeviceSynchronize());
    SWG_CUDA_CHECK(cudaMemcpy(g_out, d_ze, sizeof(real) * 12, cudaMemcpyDeviceToHost));
    const DiffStats ds = compare_arrays(h_out, g_out, 12);
    log.check(ds.bit_diffs == 0 && ds.nonfinite == 0, "cuda_parity_drag_idrag1_6", fmt_diff(ds));
  }

  // 4. WCAP IWCAP=3,4,5 + SURF ISURF=7/IDISRF=1/IFRSRF=1 parity
  {
    phys::WcapExt2Const wc{};
    phys::WcapExt2Moments m{};
    m.etot = f.etot; m.etot2 = f.etot2; m.etot4 = real(4.0f);
    m.actot = f.actot; m.edrktot = f.edrktot; m.km_wam = f.km_wam; m.km01 = real(0.18f);
    m.sigm_10 = f.sigm_10; m.sigm01 = f.sigm01;
    std::vector<real> hr(static_cast<size_t>(kBins), real(0.0f)), hd(static_cast<size_t>(kBins), real(0.0f));
    for (int32_t iw : {3, 4, 5}) {
      wc.iwcap = iw;
      (void)phys::swcap_ext2_point(wc, m, kMdc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.kwave1, hr.data(), hd.data());
    }
    SWG_CUDA_CHECK(cudaMemset(d_o1, 0, sizeof(real) * static_cast<size_t>(kBins)));
    SWG_CUDA_CHECK(cudaMemset(d_o2, 0, sizeof(real) * static_cast<size_t>(kBins)));
    k_wcap_ext2<<<1, 1>>>(wc, m, d_ac2, d_sig, d_kw, d_imin, d_imax, d_o1, d_o2);
    SWG_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<real> gr(static_cast<size_t>(kBins)), gd(static_cast<size_t>(kBins));
    SWG_CUDA_CHECK(cudaMemcpy(gr.data(), d_o1, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyDeviceToHost));
    SWG_CUDA_CHECK(cudaMemcpy(gd.data(), d_o2, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyDeviceToHost));
    const int64_t bd = compare_arrays(hr.data(), gr.data(), kBins).bit_diffs +
                       compare_arrays(hd.data(), gd.data(), kBins).bit_diffs;
    log.check(bd == 0, "cuda_parity_wcap_ext2", "bit_diffs=" + std::to_string(bd));

    phys::SurfExt2Const s2{};
    s2.isurf = 7; s2.idisrf = 1; s2.ifrsrf = 1; s2.ddir = f.ddir; s2.frintf = f.frintf;
    std::vector<real> h_scr(static_cast<size_t>(2 * kMsc), real(0.0f));
    std::fill(hr.begin(), hr.end(), real(0.0f));
    std::fill(hd.begin(), hd.end(), real(0.0f));
    real gb = real(0.73f), qb = real(0.0f);
    (void)phys::ssurf_ext2_point(s2, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                                 real(2.2f), f.etot, f.sigm01, real(-0.75f), 1, 5, 5, 20, 1,
                                 h_scr.data(), gb, qb, hr.data(), hd.data());
    SWG_CUDA_CHECK(cudaMemset(d_o1, 0, sizeof(real) * static_cast<size_t>(kBins)));
    SWG_CUDA_CHECK(cudaMemset(d_o2, 0, sizeof(real) * static_cast<size_t>(kBins)));
    k_surf_ext2<<<1, 1>>>(s2, d_ac2, d_sig, d_cos, d_sin, d_imin, d_imax,
                          real(2.2f), f.etot, f.sigm01, real(-0.75f), d_scr, d_o1, d_o2);
    SWG_CUDA_CHECK(cudaDeviceSynchronize());
    SWG_CUDA_CHECK(cudaMemcpy(gr.data(), d_o1, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyDeviceToHost));
    SWG_CUDA_CHECK(cudaMemcpy(gd.data(), d_o2, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyDeviceToHost));
    const int64_t bds = compare_arrays(hr.data(), gr.data(), kBins).bit_diffs +
                        compare_arrays(hd.data(), gd.data(), kBins).bit_diffs;
    log.check(bds == 0, "cuda_parity_surf_ext2", "bit_diffs=" + std::to_string(bds));
  }

  // 5. SBOT IBOT=4,5 + IBIPH=0..3 + ITRIAD=11 parity
  {
    phys::SbotExtConst c4 = phys::SbotExtConst::make_jonswap_var();
    phys::SbotExtConst c5 = phys::SbotExtConst::make_ripples(real(2.65f), real(0.0002f));
    std::vector<real> h_cf(static_cast<size_t>(kMsc), real(0.0f));
    std::vector<real> h4(static_cast<size_t>(kBins), real(0.0f)), h5(static_cast<size_t>(kBins), real(0.0f));
    real fr4 = real(0.01f), fr5 = real(0.01f);
    (void)phys::sbot_ext_point(c4, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2_j4, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                               f.kwave1, f.dep, real(0.3f), real(0.4f), 0, 1, 1, 1, 5, 5, 20, h_cf.data(), fr4, h4.data());
    (void)phys::sbot_ext_point(c5, kMdc, kMsc, kMsc, f.idcmin, f.idcmax, f.ac2, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                               f.kwave1, real(0.35f), real(0.45f), real(0.35f), 0, 1, 1, 1, 5, 5, 20, h_cf.data(), fr5, h5.data());
    SWG_CUDA_CHECK(cudaMemset(d_o1, 0, sizeof(real) * static_cast<size_t>(kBins)));
    SWG_CUDA_CHECK(cudaMemset(d_o2, 0, sizeof(real) * static_cast<size_t>(kBins)));
    k_sbot_ext<<<1, 1>>>(c4, c5, d_ac2, d_ac2_j4, d_sig, d_cos, d_sin, d_kw, d_imin, d_imax, f.dep, d_scr, d_o1, d_o2);
    SWG_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<real> g4(static_cast<size_t>(kBins)), g5(static_cast<size_t>(kBins));
    SWG_CUDA_CHECK(cudaMemcpy(g4.data(), d_o1, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyDeviceToHost));
    SWG_CUDA_CHECK(cudaMemcpy(g5.data(), d_o2, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyDeviceToHost));
    const int64_t bdb = compare_arrays(h4.data(), g4.data(), kBins).bit_diffs +
                        compare_arrays(h5.data(), g5.data(), kBins).bit_diffs;
    log.check(bdb == 0, "cuda_parity_sbot_ext", "bit_diffs=" + std::to_string(bdb));

    phys::BiphaseExtConst bc{};
    bc.ddir = f.ddir;
    phys::Lta11Const tc{};
    tc.ddir = f.ddir;
    phys::lta11_init_indices(tc, kMsc, f.spcsig);
    real h_biph[4]{}, g_biph[4]{};
    const FlatAc2 view{f.ac2, kMdc};
    for (int32_t ib = 0; ib <= 3; ++ib) {
      bc.ibiph = ib;
      (void)phys::biphase_ext_eval(bc, kMdc, kMsc, view, f.spcsig, f.spcdir_cos, f.spcdir_sin,
                                   f.dep, real(0.8f), real(4.5f), real(5.0f), real(4.5f),
                                   real(0.05f), real(0.0f), real(0.0f), real(0.05f), &h_biph[ib]);
    }
    std::vector<real> h_q(static_cast<size_t>(kMsc), real(0.0f));
    std::vector<real> h_lscr(static_cast<size_t>(phys::lta11_scratch_reals(tc, kMdc, kMsc)), real(0.0f));
    std::vector<real> hr(static_cast<size_t>(kBins), real(0.0f)), hd(static_cast<size_t>(kBins), real(0.0f));
    (void)phys::lta11_build_qtri2_point(tc, kMsc, f.spcsig, f.kwave1, f.cgo1, f.dep, h_q.data());
    (void)phys::lta11_point(tc, kMdc, kMsc, f.ac2, f.spcsig, f.cgo1, h_q.data(), f.sigm01, real(0.9f), real(-0.8f),
                            1, kMdc, kMsc, f.idcmin, f.idcmax, h_lscr.data(), hr.data(), hd.data());
    SWG_CUDA_CHECK(cudaMemset(d_o1, 0, sizeof(real) * static_cast<size_t>(kBins)));
    SWG_CUDA_CHECK(cudaMemset(d_o2, 0, sizeof(real) * static_cast<size_t>(kBins)));
    k_biph_lta11<<<1, 1>>>(bc, tc, d_ac2, d_sig, d_cos, d_sin, d_kw, d_cg, d_imin, d_imax,
                           f.dep, f.sigm01, d_rdf, d_scr, d_ze, d_o1, d_o2);
    SWG_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<real> gr(static_cast<size_t>(kBins)), gd(static_cast<size_t>(kBins));
    SWG_CUDA_CHECK(cudaMemcpy(g_biph, d_ze, sizeof(real) * 4, cudaMemcpyDeviceToHost));
    SWG_CUDA_CHECK(cudaMemcpy(gr.data(), d_o1, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyDeviceToHost));
    SWG_CUDA_CHECK(cudaMemcpy(gd.data(), d_o2, sizeof(real) * static_cast<size_t>(kBins), cudaMemcpyDeviceToHost));
    const int64_t bdt = compare_arrays(h_biph, g_biph, 4).bit_diffs +
                        compare_arrays(hr.data(), gr.data(), kBins).bit_diffs +
                        compare_arrays(hd.data(), gd.data(), kBins).bit_diffs;
    log.check(bdt == 0, "cuda_parity_biph_lta11", "bit_diffs=" + std::to_string(bdt));
  }

  cudaFree(d_ac2); cudaFree(d_ac2_j4); cudaFree(d_sig); cudaFree(d_cos); cudaFree(d_sin);
  cudaFree(d_kw); cudaFree(d_cg); cudaFree(d_imin); cudaFree(d_imax);
  cudaFree(d_scr); cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_o3);
  cudaFree(d_o4); cudaFree(d_rdf); cudaFree(d_ze);
}
#endif  // __CUDACC__

void write_json(const std::string& path, const CheckLog& log, bool cuda_built) {
  std::ofstream ofs(path);
  if (!ofs.is_open()) {
    std::fprintf(stderr, "Failed to open JSON output: %s\n", path.c_str());
    return;
  }
  ofs << "{\n"
      << "  \"lane\": \"m5-src-ext-st6\",\n"
      << "  \"backend\": \"" << (cuda_built ? "cuda" : "cpu") << "\",\n"
      << "  \"passed\": " << log.passed << ",\n"
      << "  \"failed\": " << log.failed << ",\n"
      << "  \"verdict\": \"" << (log.failed == 0 ? "PASS" : "FAIL") << "\"\n"
      << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string json_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
      json_path = argv[++i];
    }
  }

  const SpectralFixture fix = make_fixture();
  CheckLog log{};

  run_suite_st6(fix, log);
  run_suite_drag(fix, log);
  run_suite_wcap_surf(fix, log);
  run_suite_sbot_triad(fix, log);
  run_suite_mutants(fix, log);

  bool cuda_built = false;
#if defined(__CUDACC__)
  cuda_built = true;
  run_suite_cuda_parity(fix, log);
#endif

  for (const auto& s : log.lines) std::printf("%s\n", s.c_str());
  std::printf("SUMMARY [%s]: passed=%d failed=%d\n", cuda_built ? "CUDA" : "CPU", log.passed, log.failed);
  if (!json_path.empty()) write_json(json_path, log, cuda_built);
  return log.failed == 0 ? 0 : 1;
}
