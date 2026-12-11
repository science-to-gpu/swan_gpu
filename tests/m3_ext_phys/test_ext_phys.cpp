// Standalone single-source CPU / CUDA verification suite for lane m3-ext-phys-pack:
//   - src/phys/swind_ext.h  (SWIND0 AGROW, WNDPAR IWIND=1/2, SWIND3, SWIND4 Janssen, SWIND5 Yan)
//   - src/phys/swcap_ext.h  (SWCAP IWCAP=1 Komen, IWCAP=2 Janssen, IWCAP=7 Westhuysen + IWCCUR)
//   - src/phys/ssurf_ext.h  (BRKPAR/FRABRE/SSURF ISURF=1,2 Nelson, 3 Ruessink, 4 TG, 6 Salmon/BKD + IDISRF=1)
//   - src/phys/nl_ext.h     (SWSNL1 IQUAD=1 + PERCIR, SWSNL3+FILNL3 IQUAD=3, TCOEF+FAC3WW+SWFTIM ITRIAD=2/3)
//
// Builds cleanly as pure C++17 (g++) AND as CUDA C++17 (nvcc -x cu --fmad=false -Werror all-warnings)
// with zero local-memory spills (-Xptxas=-warn-spills,-warn-lmem-usage,-Werror).
// Verifies:
//   1. All physics branches, edge guards, finite outputs, physical invariants, & SWSNL1(PERCIR)==SWSNL3 bit-identity
//   2. All 17 live mutants kill under kMutants=true AND compile out completely (0 bit diffs) under kMutants=false
//   3. Exact 0-bit-diff CPU vs CUDA parity across every extended formulation (when built with __CUDACC__)
//   4. Optional serial oracle directory check (--oracle-dir <dir>) for all 7 m3_ext_* fixtures
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include "core/fn.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/nl_ext.h"
#include "phys/ssurf_ext.h"
#include "phys/swcap_ext.h"
#include "phys/swind_ext.h"

namespace {

using swg::real;
namespace phys = swg::phys;

constexpr int32_t kMdc = 36;
constexpr int32_t kMsc = 25;
constexpr int32_t kBins = kMdc * kMsc;
constexpr int32_t kSw4HfCount = 8;
constexpr real kPi = real(3.14159265358979323846f);
constexpr real kPi2 = real(6.28318530717958647692f);
constexpr real kGrav = real(9.81f);

inline uint32_t fbits(real x) { return swg::math::detail::f32_to_u32(x); }

inline bool is_finite_f(real x) { return std::isfinite(x) != 0; }

struct DiffStats {
  int64_t bit_diffs = 0;
  int64_t nonfinite = 0;
  double max_abs = 0.0;
};

DiffStats compare_arrays(const real* a, const real* b, int64_t n) {
  DiffStats d;
  for (int64_t i = 0; i < n; ++i) {
    if (!is_finite_f(a[i]) || !is_finite_f(b[i])) ++d.nonfinite;
    if (fbits(a[i]) != fbits(b[i])) {
      ++d.bit_diffs;
      const double err = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
      if (err > d.max_abs) d.max_abs = err;
    }
  }
  return d;
}

bool all_finite(const real* a, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    if (!is_finite_f(a[i])) return false;
  }
  return true;
}

// Deterministic realistic spectral fixture shared across all unit & CPU/CUDA parity tests.
struct SpectralFixture {
  real spcsig[kMsc];
  real spcdir_th[kMdc];
  real spcdir_cos[kMdc];
  real spcdir_sin[kMdc];
  real kwave1[kMsc];
  real cgo1[kMsc];
  real ac2[kBins];
  real cas1[kBins];
  int32_t idcmin[kMsc];
  int32_t idcmax[kMsc];
  real ddir = real(0.0f);
  real xis = real(0.0f);
  real frintf = real(0.0f);
  real frinth = real(0.0f);
  real dep = real(6.5f);
  real etot = real(0.0f);
  real etot2 = real(0.0f);
  real etot4 = real(0.0f);
  real actot = real(0.0f);
  real edrktot = real(0.0f);
  real km_wam = real(0.0f);
  real sigm_10 = real(0.0f);
  real sigm_wam = real(0.0f);
  real smebrk = real(0.0f);
};

// Exact SWAN KSCIP1 (k & cg) for fixture setup (SWAN 41.51 swanser.ftn:694-720)
void fixture_kscip1(real sig, real d, real grav, real* k_out, real* cg_out) {
  using namespace swg::math::detail;
  const real rootdg = sqrt_f(div_f(d, grav));
  const real wgd = mul_f(rootdg, grav);
  const real snd = mul_f(sig, rootdg);
  real k, cg;
  if (snd >= real(2.5f)) {
    k = div_f(mul_f(sig, sig), grav);
    cg = div_f(mul_f(real(0.5f), grav), sig);
  } else if (snd < real(1.0e-6f)) {
    k = div_f(snd, d);
    cg = wgd;
  } else {
    const real snd2 = mul_f(snd, snd);
    const real p2 = mul_f(snd2, snd2);
    const real p3 = mul_f(p2, snd2);
    const real p4 = mul_f(p2, p2);
    const real poly = add_f(sub_f(add_f(add_f(real(1.0f), mul_f(real(0.666f), snd2)),
                                        mul_f(real(0.445f), p2)),
                                  mul_f(real(0.105f), p3)),
                            mul_f(real(0.272f), p4));
    const real c = sqrt_f(div_f(mul_f(grav, d), add_f(snd2, div_f(real(1.0f), poly))));
    k = div_f(sig, c);
    const real knd = mul_f(k, d);
    const real arg = add_f(knd, knd);
    const real fac1 = div_f(arg, std::sinh(arg));
    const real n_val = mul_f(real(0.5f), add_f(real(1.0f), fac1));
    cg = mul_f(n_val, c);
  }
  *k_out = k;
  *cg_out = cg;
}

SpectralFixture make_fixture(real dep_m, real peak_hz, real hs_scale, real mean_dir_rad,
                             real f_hi_hz = real(1.20f)) {
  SpectralFixture f{};
  f.dep = dep_m;
  f.ddir = kPi2 / static_cast<real>(kMdc);
  const real sig_lo = kPi2 * real(0.05f);
  const real sig_hi = kPi2 * f_hi_hz;  // reaches > 1 Hz to test SWIND0 FREQ1 > 1 Hz & SWIND4 HF-tail!
  f.frintf = std::log(sig_hi / sig_lo) / static_cast<real>(kMsc - 1);
  f.xis = std::exp(f.frintf);
  f.frinth = std::sqrt(f.xis);

  for (int32_t is = 0; is < kMsc; ++is) {
    f.spcsig[is] = sig_lo * std::pow(f.xis, static_cast<real>(is));
    fixture_kscip1(f.spcsig[is], f.dep, kGrav, &f.kwave1[is], &f.cgo1[is]);
    f.idcmin[is] = 1;
    f.idcmax[is] = 14;  // active sweep sector (1..14)
  }
  for (int32_t id = 0; id < kMdc; ++id) {
    const real th = static_cast<real>(id) * f.ddir;
    f.spcdir_th[id] = th;
    f.spcdir_cos[id] = std::cos(th);
    f.spcdir_sin[id] = std::sin(th);
  }

  const real sig_p = kPi2 * peak_hz;
  for (int32_t is = 0; is < kMsc; ++is) {
    const real sig = f.spcsig[is];
    const real r = sig / sig_p;
    // Smooth JONSWAP-like frequency shape
    const real pm = std::pow(r, real(-5.0f)) * std::exp(real(-1.25f) * std::pow(r, real(-4.0f)));
    const real gamma_w = (sig <= sig_p) ? real(0.07f) : real(0.09f);
    const real peak_enh = std::pow(real(3.3f), std::exp(-((r - real(1.0f)) * (r - real(1.0f))) /
                                                        (real(2.0f) * gamma_w * gamma_w)));
    const real ef_sig = hs_scale * pm * peak_enh;
    for (int32_t id = 0; id < kMdc; ++id) {
      const real th = static_cast<real>(id) * f.ddir;
      const real cd = std::cos(th - mean_dir_rad);
      const real dspr_w = (cd > real(0.0f)) ? (cd * cd * cd * cd + real(0.02f)) : real(0.02f);
      const int32_t b = id + kMdc * is;
      f.ac2[b] = (ef_sig * dspr_w) / sig;
      // Opposing current frequency shift CAS (positive for some bins, negative for others)
      f.cas1[b] = real(0.15f) * sig * std::cos(th - mean_dir_rad + real(0.3f));
    }
  }

  // Compute SINTGRL-consistent moments
  const real fxd = f.frintf * f.ddir;
  real etot = real(0.0f), etot1 = real(0.0f), etot2 = real(0.0f), etot4 = real(0.0f);
  real actot = real(0.0f), edrk = real(0.0f);
  for (int32_t is = 0; is < kMsc; ++is) {
    real fs = real(0.0f);
    for (int32_t id = 0; id < kMdc; ++id) fs += f.ac2[id + kMdc * is];
    const real s1 = f.spcsig[is];
    const real s2 = s1 * s1;
    const real s3 = s2 * s1;
    const real s5 = s3 * s2;
    etot += fs * s2 * fxd;
    actot += fs * s1 * fxd;
    etot1 += (fs * s1 * fxd) * s2;
    etot2 += (fs * s1 * fxd) * s3;
    etot4 += (fs * s1 * fxd) * s5;
    edrk += (fs * s2 * fxd) / std::sqrt(f.kwave1[is]);
  }
  f.etot = etot;
  f.etot2 = etot2;
  f.etot4 = etot4;
  f.actot = actot;
  f.edrktot = edrk;
  f.sigm_10 = etot / actot;
  f.smebrk = etot1 / etot;
  const real rkm = etot / edrk;
  f.km_wam = rkm * rkm;
  f.sigm_wam = std::sqrt(kGrav * f.km_wam * swg::math::strict::tanhf(f.km_wam * f.dep));
  return f;
}

// Build authentic SWAN 41.51 FAC4WW DIA constants & AF11 table for (kMsc, kMdc, xis, ddir).
// Provenance: SWAN 41.51 swancom4.ftn:240-360 FAC4WW
void build_fac4ww(const SpectralFixture& f, phys::DiaExtConst* q_out, std::vector<real>* af11_out) {
  phys::DiaExtConst q{};
  const real lam = real(0.25f);
  const real lam1 = real(1.0f) + lam;
  const real lam2 = real(1.0f) - lam;
  q.dal1 = real(1.0f) / (lam1 * lam1 * lam1 * lam1);
  q.dal2 = real(1.0f) / (lam2 * lam2 * lam2 * lam2);
  q.dal3 = real(2.0f) * q.dal1 * q.dal2;
  q.snlc1 = real(1.0f) / (kGrav * kGrav * kGrav * kGrav);
  q.pquad2 = real(3.0e7f);
  q.snlcs1 = real(5.5f);
  q.snlcs2 = real(0.833f);
  q.snlcs3 = real(-1.25f);
  q.pi = kPi;
  q.fachfr = real(1.0f) / std::pow(f.xis, real(5.0f));

  const real cidp = (real(1.0f) + lam) * (real(1.0f) + lam);
  const real cidm = (real(1.0f) - lam) * (real(1.0f) - lam);
  const real th1 = std::acos((cidp * cidp + real(4.0f) - cidm * cidm) / (real(4.0f) * cidp));
  const real th2 = std::acos((cidm * cidm + real(4.0f) - cidp * cidp) / (real(4.0f) * cidm));

  const real dth1 = th1 / f.ddir;
  const real dth2 = th2 / f.ddir;
  q.idp = static_cast<int32_t>(std::floor(dth1));
  q.idp1 = q.idp + 1;
  q.idm = static_cast<int32_t>(std::floor(dth2));
  q.idm1 = q.idm + 1;

  const real isp_r = std::log(lam1) / f.frintf;
  const real ism_r = std::log(lam2) / f.frintf;
  q.isp = static_cast<int32_t>(std::floor(isp_r));
  q.isp1 = q.isp + 1;
  q.ism = static_cast<int32_t>(std::ceil(ism_r));
  q.ism1 = q.ism - 1;

  const real wp = isp_r - static_cast<real>(q.isp);
  const real wm = static_cast<real>(q.ism) - ism_r;
  const real wd1 = dth1 - static_cast<real>(q.idp);
  const real wd2 = dth2 - static_cast<real>(q.idm);

  q.awg[0] = wp * wd1;
  q.awg[1] = wp * (real(1.0f) - wd1);
  q.awg[2] = (real(1.0f) - wp) * wd1;
  q.awg[3] = (real(1.0f) - wp) * (real(1.0f) - wd1);
  q.awg[4] = wm * wd2;
  q.awg[5] = wm * (real(1.0f) - wd2);
  q.awg[6] = (real(1.0f) - wm) * wd2;
  q.awg[7] = (real(1.0f) - wm) * (real(1.0f) - wd2);

  phys::dia_ext_init_derived(q);

  q.isclw = 1;
  q.ischg = kMsc - q.ism1;
  q.islow = 1 + q.ism1;
  q.ishgh = kMsc + q.isp1 - q.ism1;
  q.msc4mi = q.islow;
  q.msc4ma = q.ishgh;
  const int32_t maxd = q.idm1 > q.idp1 ? q.idm1 : q.idp1;
  q.mdc4mi = 1 - 2 * maxd;
  q.mdc4ma = kMdc + 2 * maxd;

  const int32_t naf = q.msc4ma - q.msc4mi + 1;
  af11_out->assign(static_cast<size_t>(naf), real(0.0f));
  const real sig1 = f.spcsig[0];
  for (int32_t is = q.msc4mi; is <= q.msc4ma; ++is) {
    const real sig = sig1 * std::pow(f.xis, static_cast<real>(is - 1));
    const real freq = sig / kPi2;
    (*af11_out)[static_cast<size_t>(is - q.msc4mi)] = std::pow(freq, real(11.0f));
  }
  *q_out = q;
}

struct Ac2AtFunctor {
  const real* ac2;
  int32_t mdc;
  SWG_FN real operator()(int32_t id0, int32_t is0) const {
    return ac2[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * static_cast<int64_t>(is0)];
  }
};

// =========================================================================================================
// Single-source CUDA block lane & device kernels (only compiled under __CUDACC__)
// =========================================================================================================
#if defined(__CUDACC__)
struct CudaBlockLane {
  template <class Fn>
  __device__ void for_bins(int32_t n, Fn fn) const {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n; i += static_cast<int32_t>(blockDim.x)) {
      fn(i);
    }
  }
  __device__ void barrier() const { __syncthreads(); }
};

#define CUDA_CHECK(call)                                                                          \
  do {                                                                                            \
    const cudaError_t err_ = (call);                                                              \
    if (err_ != cudaSuccess) {                                                                    \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
      std::exit(2);                                                                               \
    }                                                                                             \
  } while (0)

__global__ void k_test_wind(phys::WindExtConst c, int32_t idwmin, int32_t idwmax, int32_t nstatc, int32_t it,
                            int32_t icond, int32_t iter, const int32_t* idcmin, const int32_t* idcmax,
                            const real* ac2, const real* spcsig, const real* spcdir_cos, const real* spcdir_sin,
                            const real* kwave1, const real* cgo1, real dep2, real wind10, real ctw, real stw,
                            real ufric_in, real aiceloc, real* ustar_io, real* zelen_io, real* tauwv_io,
                            real* imatra, real* imatda, real* genc0, real* genc1, uint32_t* ev_out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  real us = *ustar_io;
  real ze = *zelen_io;
  real tw = *tauwv_io;
  phys::Swind4State st{};
  *ev_out = phys::swind_ext_dispatch<swg::math::Strict, false>(
      c, kMdc, kMsc, kMsc, idcmin, idcmax, idwmin, idwmax, nstatc, it, icond, iter,
      ac2, spcsig, spcdir_cos, spcdir_sin, kwave1, cgo1, dep2, wind10, ctw, stw, ufric_in,
      aiceloc, us, ze, tw, imatra, imatda, genc0, genc1, &st);
  *ustar_io = us;
  *zelen_io = ze;
  *tauwv_io = tw;
}

__global__ void k_test_wcap(phys::WcapExtConst c, phys::WcapExtMoments m, const int32_t* idcmin,
                            const int32_t* idcmax, const real* ac2, const real* spcsig, const real* kwave1,
                            const real* cgo1, real ufric, const real* cas1, real* imatda, real* dissc1,
                            uint32_t* ev_out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  *ev_out = phys::swcap_ext_point<swg::math::Strict, false>(
      c, m, kMdc, kMsc, idcmin, idcmax, ac2, spcsig, kwave1, cgo1, ufric, cas1, imatda, dissc1);
}

__global__ void k_test_surf(phys::SurfExtConst c, const int32_t* idcmin, const int32_t* idcmax, const real* ac2,
                            const real* spcsig, const real* ecos, const real* esin, const real* kwave1,
                            real dep2, real etot, real smebrk, real sigm_wam, real km_wam,
                            real bot1, real bot2, real bot3, real rdx1, real rdx2, real rdy1, real rdy2,
                            int32_t swpdir, int32_t ix, int32_t iy, int32_t mxc, int32_t iter, bool modgam,
                            real* gambr_io, real* qb_io, real* imatra, real* imatda, real* dissc0,
                            real* dissc1, uint32_t* ev_out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  real gam = *gambr_io;
  real qb = *qb_io;
  *ev_out = phys::ssurf_ext_point<swg::math::Strict, false>(
      c, kMdc, kMsc, kMsc, idcmin, idcmax, ac2, spcsig, ecos, esin, kwave1, dep2, etot, smebrk,
      sigm_wam, km_wam, bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, swpdir, ix, iy, mxc, iter, modgam,
      nullptr, gam, qb, imatra, imatda, dissc0, dissc1);
  *gambr_io = gam;
  *qb_io = qb;
}

__global__ void k_test_snl1(phys::DiaExtConst q, const real* ac2, const real* spcsig, const real* af11,
                            real dep, real kmespc, int32_t iddlow, int32_t iddtop, const int32_t* idcmin,
                            const int32_t* idcmax, real* scratch, real* imatra, real* imatda,
                            real* redc0, real* redc1, uint32_t* ev_out) {
  if (blockIdx.x != 0) return;
  CudaBlockLane lane{};
  const uint32_t ev = phys::snl1_point<CudaBlockLane, false>(
      lane, q, kMdc, kMsc, ac2, spcsig, af11, dep, kmespc, iddlow, iddtop, kMsc, idcmin, idcmax,
      scratch, imatra, imatda, redc0, redc1);
  if (threadIdx.x == 0) *ev_out = ev;
}

__global__ void k_test_snl3(phys::DiaExtConst q, const real* ac2, const real* spcsig, const real* af11,
                            real dep, real kmespc, const int32_t* idcmin, const int32_t* idcmax,
                            real* scratch, real* memnl4, real* imatra, real* imatda, real* redc0,
                            real* redc1, uint32_t* ev_out) {
  if (blockIdx.x != 0) return;
  CudaBlockLane lane{};
  const Ac2AtFunctor ac2_at{ac2, kMdc};
  uint32_t ev = phys::snl3_compute_memnl4<CudaBlockLane, false>(
      lane, q, kMdc, kMsc, ac2_at, spcsig, af11, dep, kmespc, scratch, memnl4);
  ev |= phys::filnl3_point<CudaBlockLane>(
      lane, kMdc, kMsc, idcmin, idcmax, ac2, memnl4, imatra, imatda, redc0, redc1);
  if (threadIdx.x == 0) *ev_out = ev;
}

__global__ void k_test_spb(phys::SpbConst t, const real* ac2, const real* spcsig, const real* kw1,
                           const real* cg1, real dep, real ursell, real biph, int32_t iddlow, int32_t iddtop,
                           const int32_t* idcmin, const int32_t* idcmax, real* q1_wis, int32_t* q1_is3,
                           real* q2_buf, real* scratch, real* imatra, real* imatda, real* redc0,
                           real* redc1, uint32_t* ev_out) {
  if (blockIdx.x != 0) return;
  if (threadIdx.x == 0) {
    phys::spb_build_qtri1<swg::math::Strict>(t, kMsc, spcsig, q1_wis, q1_is3);
    phys::spb_build_qtri2_point<swg::math::Strict, false>(t, kMsc, spcsig, kw1, cg1, dep, q2_buf);
  }
  __syncthreads();
  CudaBlockLane lane{};
  const uint32_t ev = phys::swftim_point<CudaBlockLane, false>(
      lane, t, kMdc, kMsc, ac2, spcsig, q1_wis, q1_is3, q2_buf, ursell, biph, iddlow, iddtop,
      kMsc, idcmin, idcmax, scratch, imatra, imatda, redc0, redc1);
  if (threadIdx.x == 0) *ev_out = ev;
}

__global__ void k_test_tgpow(const double* xs, const double* ys, double* out, int32_t n) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);
  for (int32_t i = tid; i < n; i += stride) {
    out[i] = phys::detail::sext_pow_d(xs[i], ys[i]);
  }
}
#endif

struct TestSummary {
  int32_t passed = 0;
  int32_t failed = 0;
  int32_t mutants_killed = 0;
  int32_t mutants_total = 0;
  int32_t mutants_isolated_ok = 0;
  int64_t cpu_gpu_bit_diffs = 0;
  int32_t cuda_checks = 0;
  int32_t fortran_ref_checks = 0;
  int64_t fortran_ref_bit_diffs = 0;
  std::vector<std::string> case_notes;

  void check(bool cond, const char* name) {
    if (cond) {
      ++passed;
      std::printf("[PASS] %s\n", name);
    } else {
      ++failed;
      std::printf("[FAIL] %s\n", name);
    }
  }
};

constexpr uint32_t kInMagic = 0x53574733u;
constexpr uint32_t kOutMagic = 0x53574734u;

template <typename T>
void write_raw(std::ofstream& ofs, const T* ptr, size_t n) {
  ofs.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(n * sizeof(T)));
}

template <typename T>
bool read_raw(std::ifstream& ifs, T* ptr, size_t n) {
  ifs.read(reinterpret_cast<char*>(ptr), static_cast<std::streamsize>(n * sizeof(T)));
  return static_cast<bool>(ifs);
}

void write_fixture_bin(std::ofstream& ofs, const SpectralFixture& f) {
  write_raw(ofs, f.spcsig, static_cast<size_t>(kMsc));
  write_raw(ofs, f.spcdir_th, static_cast<size_t>(kMdc));
  write_raw(ofs, f.spcdir_cos, static_cast<size_t>(kMdc));
  write_raw(ofs, f.spcdir_sin, static_cast<size_t>(kMdc));
  write_raw(ofs, f.kwave1, static_cast<size_t>(kMsc));
  write_raw(ofs, f.cgo1, static_cast<size_t>(kMsc));
  write_raw(ofs, f.ac2, static_cast<size_t>(kBins));
  write_raw(ofs, f.cas1, static_cast<size_t>(kBins));
  write_raw(ofs, f.idcmin, static_cast<size_t>(kMsc));
  write_raw(ofs, f.idcmax, static_cast<size_t>(kMsc));
  const real sc[14] = {
      f.ddir, f.xis, f.frintf, f.frinth, f.dep, f.etot, f.etot2,
      f.etot4, f.actot, f.edrktot, f.km_wam, f.sigm_10, f.sigm_wam, f.smebrk,
  };
  write_raw(ofs, sc, 14u);
}

bool dump_inputs_bin(const std::string& path, const SpectralFixture& fix, const SpectralFixture& sfix,
                     real wind10, real ufric0, real thetaw, int32_t idwmin, int32_t idwmax,
                     real bot1, real bot2, real bot3, real rdx1, real rdx2, real rdy1, real rdy2,
                     real km_tanh, real etot_tanh, const SpectralFixture& hfix, real thetaw_hf,
                     int32_t idwmin_hf, int32_t idwmax_hf, const real sw4_w10[kSw4HfCount],
                     const real sw4_uf0[kSw4HfCount]) {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) return false;
  const int32_t hdr[3] = {static_cast<int32_t>(kInMagic), kMdc, kMsc};
  write_raw(ofs, hdr, 3u);
  write_fixture_bin(ofs, fix);
  write_fixture_bin(ofs, sfix);
  const real wsc[3] = {wind10, ufric0, thetaw};
  const int32_t idw[2] = {idwmin, idwmax};
  const real bsc[9] = {bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, km_tanh, etot_tanh};
  write_raw(ofs, wsc, 3u);
  write_raw(ofs, idw, 2u);
  write_raw(ofs, bsc, 9u);
  write_fixture_bin(ofs, hfix);
  const int32_t hidw[2] = {idwmin_hf, idwmax_hf};
  write_raw(ofs, &thetaw_hf, 1u);
  write_raw(ofs, hidw, 2u);
  write_raw(ofs, sw4_w10, static_cast<size_t>(kSw4HfCount));
  write_raw(ofs, sw4_uf0, static_cast<size_t>(kSw4HfCount));
  return static_cast<bool>(ofs);
}

struct FortranRefData {
  bool loaded = false;
  std::vector<real> w_g1_ra, w_g1_da, w_g1_g0, w_g1_g1;
  std::vector<real> w_g2_ra, w_g2_da, w_g2_g0, w_g2_g1;
  std::vector<real> w_s3_ra, w_s3_g0;
  std::vector<real> w_s3i_ra, w_s3i_g0;
  std::vector<real> w_s4init_ra, w_s4init_g0;
  real w_s4init_sc[4] = {};
  std::vector<real> w_s4iter_ra, w_s4iter_g0;
  real w_s4iter_sc[4] = {};
  std::vector<real> w_s5std_ra, w_s5std_g0;
  std::vector<real> w_s5wes_ra, w_s5wes_g0;

  std::vector<real> wc_1_da, wc_1_d1;
  std::vector<real> wc_2_da, wc_2_d1;
  std::vector<real> wc_7_da, wc_7_d1;
  std::vector<real> wc_7c_da, wc_7c_d1;

  real sf_nel_sc[3] = {};
  std::vector<real> sf_nel_ra, sf_nel_da;
  real sf_rue_sc[3] = {};
  std::vector<real> sf_rue_ra, sf_rue_da;
  real sf_tg_sc[3] = {};
  std::vector<real> sf_tg_ra, sf_tg_da;
  real sf_bkd_sc[3] = {};
  std::vector<real> sf_bkd_ra, sf_bkd_da, sf_bkd_d0, sf_bkd_d1;
  real sf_bkdt_sc[3] = {};
  std::vector<real> sf_bkdt_da;

  int32_t wwint[24] = {};
  real wwawg[8] = {};
  real wwswg[8] = {};
  real dal1 = real(0.0f), dal2 = real(0.0f), dal3 = real(0.0f);
  real snlc1 = real(0.0f), fachfr = real(0.0f);
  int32_t msc4mi = 0, msc4ma = 0;
  std::vector<real> af11;
  std::vector<real> snl1_sec_ra, snl1_sec_da, snl1_sec_r0, snl1_sec_r1;
  std::vector<real> snl1_pc_ra, snl1_pc_da;
  std::vector<real> snl3_mem, snl3_ra, snl3_da, snl3_r0, snl3_r1;

  real tc_r[4] = {}, tc_s[4] = {};
  std::vector<real> spb_q1_wis;
  std::vector<int32_t> spb_q1_is3;
  std::vector<real> spb_q2, spb_ra, spb_da, spb_r0, spb_r1;
  std::vector<real> ftim_q2, ftim_ra, ftim_da;
  std::vector<real> w_s4hf_ra[kSw4HfCount];
  std::vector<real> w_s4hf_g0[kSw4HfCount];
  real w_s4hf_sc[kSw4HfCount][4] = {};
};

bool load_fortran_ref(const std::string& path, FortranRefData* r) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  int32_t hdr[3] = {};
  if (!read_raw(ifs, hdr, 3u)) return false;
  if (static_cast<uint32_t>(hdr[0]) != kOutMagic || hdr[1] != kMdc || hdr[2] != kMsc) return false;

  auto rd_vec = [&](std::vector<real>& v, size_t n) {
    v.resize(n);
    return read_raw(ifs, v.data(), n);
  };
  const size_t nb = static_cast<size_t>(kBins);
  const size_t np = static_cast<size_t>(phys::spb_pair_count(kMsc));

  if (!rd_vec(r->w_g1_ra, nb) || !rd_vec(r->w_g1_da, nb) || !rd_vec(r->w_g1_g0, nb) || !rd_vec(r->w_g1_g1, nb)) return false;
  if (!rd_vec(r->w_g2_ra, nb) || !rd_vec(r->w_g2_da, nb) || !rd_vec(r->w_g2_g0, nb) || !rd_vec(r->w_g2_g1, nb)) return false;
  if (!rd_vec(r->w_s3_ra, nb) || !rd_vec(r->w_s3_g0, nb)) return false;
  if (!rd_vec(r->w_s3i_ra, nb) || !rd_vec(r->w_s3i_g0, nb)) return false;
  if (!rd_vec(r->w_s4init_ra, nb) || !rd_vec(r->w_s4init_g0, nb) || !read_raw(ifs, r->w_s4init_sc, 4u)) return false;
  if (!rd_vec(r->w_s4iter_ra, nb) || !rd_vec(r->w_s4iter_g0, nb) || !read_raw(ifs, r->w_s4iter_sc, 4u)) return false;
  if (!rd_vec(r->w_s5std_ra, nb) || !rd_vec(r->w_s5std_g0, nb)) return false;
  if (!rd_vec(r->w_s5wes_ra, nb) || !rd_vec(r->w_s5wes_g0, nb)) return false;

  if (!rd_vec(r->wc_1_da, nb) || !rd_vec(r->wc_1_d1, nb)) return false;
  if (!rd_vec(r->wc_2_da, nb) || !rd_vec(r->wc_2_d1, nb)) return false;
  if (!rd_vec(r->wc_7_da, nb) || !rd_vec(r->wc_7_d1, nb)) return false;
  if (!rd_vec(r->wc_7c_da, nb) || !rd_vec(r->wc_7c_d1, nb)) return false;

  if (!read_raw(ifs, r->sf_nel_sc, 3u) || !rd_vec(r->sf_nel_ra, nb) || !rd_vec(r->sf_nel_da, nb)) return false;
  if (!read_raw(ifs, r->sf_rue_sc, 3u) || !rd_vec(r->sf_rue_ra, nb) || !rd_vec(r->sf_rue_da, nb)) return false;
  if (!read_raw(ifs, r->sf_tg_sc, 3u) || !rd_vec(r->sf_tg_ra, nb) || !rd_vec(r->sf_tg_da, nb)) return false;
  if (!read_raw(ifs, r->sf_bkd_sc, 3u) || !rd_vec(r->sf_bkd_ra, nb) || !rd_vec(r->sf_bkd_da, nb) ||
      !rd_vec(r->sf_bkd_d0, nb) || !rd_vec(r->sf_bkd_d1, nb)) return false;
  if (!read_raw(ifs, r->sf_bkdt_sc, 3u) || !rd_vec(r->sf_bkdt_da, nb)) return false;

  if (!read_raw(ifs, r->wwint, 24u) || !read_raw(ifs, r->wwawg, 8u) || !read_raw(ifs, r->wwswg, 8u)) return false;
  real f4sc[5] = {};
  int32_t m4b[2] = {};
  if (!read_raw(ifs, f4sc, 5u) || !read_raw(ifs, m4b, 2u)) return false;
  r->dal1 = f4sc[0];
  r->dal2 = f4sc[1];
  r->dal3 = f4sc[2];
  r->snlc1 = f4sc[3];
  r->fachfr = f4sc[4];
  r->msc4mi = m4b[0];
  r->msc4ma = m4b[1];
  const int32_t naf = r->msc4ma - r->msc4mi + 1;
  if (naf <= 0 || naf > 1000) return false;
  if (!rd_vec(r->af11, static_cast<size_t>(naf))) return false;
  if (!rd_vec(r->snl1_sec_ra, nb) || !rd_vec(r->snl1_sec_da, nb) ||
      !rd_vec(r->snl1_sec_r0, nb) || !rd_vec(r->snl1_sec_r1, nb)) return false;
  if (!rd_vec(r->snl1_pc_ra, nb) || !rd_vec(r->snl1_pc_da, nb)) return false;
  if (!rd_vec(r->snl3_mem, nb) || !rd_vec(r->snl3_ra, nb) || !rd_vec(r->snl3_da, nb) ||
      !rd_vec(r->snl3_r0, nb) || !rd_vec(r->snl3_r1, nb)) return false;

  if (!read_raw(ifs, r->tc_r, 4u) || !read_raw(ifs, r->tc_s, 4u)) return false;
  r->spb_q1_is3.resize(np);
  if (!rd_vec(r->spb_q1_wis, np) || !read_raw(ifs, r->spb_q1_is3.data(), np) ||
      !rd_vec(r->spb_q2, 4u * np) || !rd_vec(r->spb_ra, nb) || !rd_vec(r->spb_da, nb) ||
      !rd_vec(r->spb_r0, nb) || !rd_vec(r->spb_r1, nb)) return false;
  if (!rd_vec(r->ftim_q2, 4u * np) || !rd_vec(r->ftim_ra, nb) || !rd_vec(r->ftim_da, nb)) return false;
  for (int32_t k = 0; k < kSw4HfCount; ++k) {
    if (!rd_vec(r->w_s4hf_ra[k], nb) || !rd_vec(r->w_s4hf_g0[k], nb) ||
        !read_raw(ifs, r->w_s4hf_sc[k], 4u)) {
      return false;
    }
  }

  int32_t end_magic = 0;
  if (!read_raw(ifs, &end_magic, 1u) || static_cast<uint32_t>(end_magic) != kOutMagic) return false;
  r->loaded = true;
  return true;
}

void report_first_diff(const char* label, const real* got, const real* ref, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    const uint32_t ug = fbits(got[i]);
    const uint32_t ur = fbits(ref[i]);
    if (ug != ur) {
      const int64_t ulp = std::llabs(static_cast<int64_t>(ug) - static_cast<int64_t>(ur));
      std::printf("  [DIFF %s] first idx=%lld got=%.9g (0x%08x) ref=%.9g (0x%08x) ulp=%lld\n",
                  label, static_cast<long long>(i), static_cast<double>(got[i]), ug,
                  static_cast<double>(ref[i]), ur, static_cast<long long>(ulp));
      return;
    }
  }
}

void check_ref_arrays(TestSummary* s, const char* label, const real* got, const real* ref, int64_t n) {
  const DiffStats d = compare_arrays(got, ref, n);
  ++s->fortran_ref_checks;
  s->fortran_ref_bit_diffs += d.bit_diffs;
  if (d.bit_diffs > 0 || d.nonfinite > 0) {
    report_first_diff(label, got, ref, n);
  }
  s->check(d.bit_diffs == 0 && d.nonfinite == 0, label);
}

void populate_dia_from_ref(const FortranRefData& ref, phys::DiaExtConst* q_out, std::vector<real>* af11_out) {
  phys::DiaExtConst q{};
  q.idp = ref.wwint[0];
  q.idp1 = ref.wwint[1];
  q.idm = ref.wwint[2];
  q.idm1 = ref.wwint[3];
  q.isp = ref.wwint[4];
  q.isp1 = ref.wwint[5];
  q.ism = ref.wwint[6];
  q.ism1 = ref.wwint[7];
  q.islow = ref.wwint[8];
  q.ishgh = ref.wwint[9];
  q.isclw = ref.wwint[10];
  q.ischg = ref.wwint[11];
  q.msc4mi = ref.wwint[14];
  q.msc4ma = ref.wwint[15];
  q.mdc4mi = ref.wwint[16];
  q.mdc4ma = ref.wwint[17];
  for (int i = 0; i < 8; ++i) q.awg[i] = ref.wwawg[i];
  phys::dia_ext_init_derived(q);
  q.dal1 = ref.dal1;
  q.dal2 = ref.dal2;
  q.dal3 = ref.dal3;
  q.snlc1 = ref.snlc1;
  q.fachfr = ref.fachfr;
  q.pquad2 = real(3.0e7f);
  q.snlcs1 = real(5.5f);
  q.snlcs2 = real(0.833f);
  q.snlcs3 = real(-1.25f);
  q.pi = kPi;
  *q_out = q;
  *af11_out = ref.af11;
}

// Optional check of Phase-2 serial oracle outputs under --oracle-dir
bool verify_oracle_dir(const std::string& dir, TestSummary* s) {
  const char* names[10] = {
      "m3_ext_wind_komen",
      "m3_ext_wind_janssen",
      "m3_ext_wind_yan",
      "m3_ext_wcap_westhuysen",
      "m3_ext_surf_salmon",
      "m3_ext_surf_nelson",
      "m3_ext_surf_ruessink",
      "m3_ext_quad_semi",
      "m3_ext_quad3",
      "m3_ext_triad_spb",
  };
  bool all_ok = true;
  for (int32_t i = 0; i < 10; ++i) {
    const std::string tab_path = dir + "/" + names[i] + "/" + names[i] + ".tab";
    const std::string hot_path = dir + "/" + names[i] + "/swg_final.hot";
    std::ifstream tab(tab_path);
    std::ifstream hot(hot_path, std::ios::binary);
    bool ok = tab.good() && hot.good();
    double max_hs = -1.0;
    int32_t rows = 0;
    if (ok) {
      std::string line;
      while (std::getline(tab, line)) {
        if (line.empty() || line[0] == '%') continue;
        std::istringstream iss(line);
        double xp = 0.0, yp = 0.0, dep = 0.0, hs = -1.0;
        if (iss >> xp >> yp >> dep >> hs) {
          if (std::isfinite(hs) && hs > max_hs) max_hs = hs;
          ++rows;
        }
      }
      ok = (rows > 0 && max_hs > 0.01);
    }
    std::string label = std::string("oracle:") + names[i] + " (rows=" + std::to_string(rows) +
                        ", max_hs=" + std::to_string(max_hs) + ")";
    s->check(ok, label.c_str());
    s->case_notes.push_back(label);
    if (!ok) all_ok = false;
  }
  return all_ok;
}

}  // namespace

int main(int argc, char** argv) {
  std::string json_path;
  std::string oracle_dir;
  std::string dump_inputs_path;
  std::string fortran_ref_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
      json_path = argv[++i];
    } else if (std::strcmp(argv[i], "--oracle-dir") == 0 && i + 1 < argc) {
      oracle_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--dump-inputs") == 0 && i + 1 < argc) {
      dump_inputs_path = argv[++i];
    } else if (std::strcmp(argv[i], "--fortran-ref") == 0 && i + 1 < argc) {
      fortran_ref_path = argv[++i];
    }
  }

  TestSummary s;
  const SpectralFixture fix = make_fixture(real(6.5f), real(0.16f), real(0.12f), real(0.35f));
  const SpectralFixture sfix = make_fixture(real(2.0f), real(0.11f), real(0.28f), real(0.25f));
  // D-M3-HF: HF-tail active SWIND4 fixture with realistic Phillips sigma^-6 tail (f_hi=1.00 Hz ->
  // (sigmax^3)^2 differs from ((sigmax^2)^2)*sigmax^2 by 1 ULP; thetaw=0.30 rad -> cos(theta(idwmin)-thetaw)=+0.049
  // > 0.01 so Quirk B does not exit early on bin 0; ac_scale=4.5e-4 keeps tauw unclamped below 0.999*tautot).
  SpectralFixture hfix = make_fixture(real(25.0f), real(0.35f), real(0.15f), real(0.30f), real(1.00f));
  {
    const real thetaw_p = real(0.30f);
    for (int32_t is = 0; is < kMsc; ++is) {
      const real sig = hfix.spcsig[is];
      const real s2 = sig * sig;
      const real s6 = (s2 * sig) * (s2 * sig);
      const real r = real(1.2f) / sig;
      const real r4 = (r * r) * (r * r);
      const real e_f = real(0.00045f) * std::exp(-real(1.25f) * r4) / (s6 + real(0.1f));
      for (int32_t id = 0; id < kMdc; ++id) {
        const real th = static_cast<real>(id) * hfix.ddir;
        const real cd = std::cos(th - thetaw_p);
        const real dw = (cd > real(0.0f)) ? (cd * cd) : real(0.02f);
        hfix.ac2[id + kMdc * is] = e_f * dw;
      }
    }
  }

  // Common wind & surf setup
  const real wind10 = real(14.5f);
  const real ufric0 = real(0.62f);
  const real thetaw = real(0.35f);
  real ctw = real(0.0f), stw = real(0.0f);
  phys::wind_ext_trig_host(thetaw, &ctw, &stw);
  const int32_t idwmin = 30;  // wraps across 36 -> 1..11
  const int32_t idwmax = 47;
  const real thetaw_hf = real(0.30f);
  real ctw_hf = real(0.0f), stw_hf = real(0.0f);
  phys::wind_ext_trig_host(thetaw_hf, &ctw_hf, &stw_hf);
  const int32_t idwmin_hf = 30;
  const int32_t idwmax_hf = 47;
  const real sw4_w10[kSw4HfCount] = {
      real(8.35f), real(10.70f), real(12.50f), real(15.20f),
      real(16.00f), real(16.90f), real(21.40f), real(24.20f),
  };
  const real sw4_uf0[kSw4HfCount] = {
      real(0.055f) * real(8.35f), real(0.4494f), real(0.4000f), real(0.6384f),
      real(0.070f) * real(16.00f), real(0.070f) * real(16.90f), real(0.032f) * real(21.40f), real(1.0164f),
  };
  const real bot1 = real(2.0f), bot2 = real(2.6f), bot3 = real(2.15f);
  const real rdx1 = real(0.02f), rdx2 = real(0.0f), rdy1 = real(0.0f), rdy2 = real(0.02f);
  const real km_tanh = real(0.55f);
  const real etot_tanh = real(0.60f);

  if (!dump_inputs_path.empty()) {
    if (!dump_inputs_bin(dump_inputs_path, fix, sfix, wind10, ufric0, thetaw, idwmin, idwmax,
                         bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, km_tanh, etot_tanh,
                         hfix, thetaw_hf, idwmin_hf, idwmax_hf, sw4_w10, sw4_uf0)) {
      std::fprintf(stderr, "Failed to dump binary inputs to %s\n", dump_inputs_path.c_str());
      return 4;
    }
    std::printf("[dump-inputs] wrote %s\n", dump_inputs_path.c_str());
    return 0;
  }

  FortranRefData fref;
  if (!fortran_ref_path.empty()) {
    if (!load_fortran_ref(fortran_ref_path, &fref)) {
      std::fprintf(stderr, "Failed to load verbatim SWAN 41.51 Fortran ref from %s\n", fortran_ref_path.c_str());
      return 5;
    }
  }

  // =======================================================================================================
  // SUITE 1: Wind formulations (SWIND0, WNDPAR IWIND=1/2, SWIND3, SWIND4 Janssen init+iter, SWIND5 Yan)
  // =======================================================================================================
  auto make_wind_const = [&](int32_t iwind, int32_t iwcap, real pwind31) {
    phys::WindExtConst c{};
    c.iwind = iwind;
    c.iwcap = iwcap;
    c.igen = 3;
    c.pi = kPi;
    c.pi2 = kPi2;
    c.grav = kGrav;
    c.ddir = fix.ddir;
    c.xis = fix.xis;
    c.frinth = fix.frinth;
    c.frintf = fix.frintf;
    c.pwtail6 = real(0.25f);
    c.pwind31 = pwind31;
    return c;
  };

  auto run_wind_cpu = [&](const phys::WindExtConst& c, int32_t iter, real aiceloc, bool use_mutants,
                          real& us, real& ze, real& tw, std::vector<real>& imatra,
                          std::vector<real>& imatda, std::vector<real>& genc0, std::vector<real>& genc1,
                          real* ufric_out = nullptr) {
    imatra.assign(static_cast<size_t>(kBins), real(0.0f));
    imatda.assign(static_cast<size_t>(kBins), real(0.0f));
    genc0.assign(static_cast<size_t>(kBins), real(0.0f));
    genc1.assign(static_cast<size_t>(kBins), real(0.0f));
    if (use_mutants) {
      return phys::swind_ext_dispatch<swg::math::Strict, true>(
          c, kMdc, kMsc, kMsc, fix.idcmin, fix.idcmax, idwmin, idwmax, 0, 1, 0, iter,
          fix.ac2, fix.spcsig, fix.spcdir_cos, fix.spcdir_sin, fix.kwave1, fix.cgo1, fix.dep,
          wind10, ctw, stw, ufric0, aiceloc, us, ze, tw, imatra.data(), imatda.data(), genc0.data(), genc1.data(),
          nullptr, ufric_out);
    }
    return phys::swind_ext_dispatch<swg::math::Strict, false>(
        c, kMdc, kMsc, kMsc, fix.idcmin, fix.idcmax, idwmin, idwmax, 0, 1, 0, iter,
        fix.ac2, fix.spcsig, fix.spcdir_cos, fix.spcdir_sin, fix.kwave1, fix.cgo1, fix.dep,
        wind10, ctw, stw, ufric0, aiceloc, us, ze, tw, imatra.data(), imatda.data(), genc0.data(), genc1.data(),
        nullptr, ufric_out);
  };

  std::vector<real> w_ra, w_da, w_g0, w_g1;
  std::vector<real> w_ra2, w_da2, w_g02, w_g12;

  // 1a. IWIND=1 (GEN1) & IWIND=2 (GEN2)
  {
    const phys::WindExtConst c1 = make_wind_const(1, 0, real(0.0f));
    const phys::WindExtConst c2 = make_wind_const(2, 0, real(0.0f));
    real us = ufric0, ze = real(0.001f), tw = real(0.0f), uf_out = real(0.0f);
    const uint32_t ev1 = run_wind_cpu(c1, 2, real(0.0f), false, us, ze, tw, w_ra, w_da, w_g0, w_g1, &uf_out);
    const uint32_t ev2 = run_wind_cpu(c2, 2, real(0.0f), false, us, ze, tw, w_ra2, w_da2, w_g02, w_g12);
    double sum1 = 0.0, sum2 = 0.0;
    for (int32_t i = 0; i < kBins; ++i) {
      sum1 += static_cast<double>(w_ra[static_cast<size_t>(i)]);
      sum2 += static_cast<double>(w_ra2[static_cast<size_t>(i)]);
    }
    const DiffStats d12 = compare_arrays(w_ra.data(), w_ra2.data(), kBins);
    s.check((ev1 & phys::kWindEvGen1Ran) != 0 && (ev2 & phys::kWindEvGen2Ran) != 0 &&
                fbits(uf_out) == fbits(ufric0) &&
                all_finite(w_ra.data(), kBins) && all_finite(w_da.data(), kBins) &&
                all_finite(w_ra2.data(), kBins) && sum1 > 0.0 && sum2 > 0.0 && d12.bit_diffs > 0,
            "wind: WNDPAR IWIND=1 (GEN1) & IWIND=2 (GEN2) finite, active, distinct");
    if (fref.loaded) {
      check_ref_arrays(&s, "fortran_ref: WNDPAR IWIND=1 imatra", w_ra.data(), fref.w_g1_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: WNDPAR IWIND=1 imatda", w_da.data(), fref.w_g1_da.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: WNDPAR IWIND=1 genc0", w_g0.data(), fref.w_g1_g0.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: WNDPAR IWIND=1 genc1", w_g1.data(), fref.w_g1_g1.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: WNDPAR IWIND=2 imatra", w_ra2.data(), fref.w_g2_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: WNDPAR IWIND=2 imatda", w_da2.data(), fref.w_g2_da.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: WNDPAR IWIND=2 genc0", w_g02.data(), fref.w_g2_g0.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: WNDPAR IWIND=2 genc1", w_g12.data(), fref.w_g2_g1.data(), kBins);
    }
  }

  // 1b. IWIND=3 (SWIND3 Snyder/Komen) + SWIND0 (AGROW, incl. > 1 Hz & sea-ice)
  {
    const phys::WindExtConst c3 = make_wind_const(3, 1, real(0.0015f));
    real us = ufric0, ze = real(0.001f), tw = real(0.0f);
    const uint32_t ev3 = run_wind_cpu(c3, 2, real(0.0f), false, us, ze, tw, w_ra, w_da, w_g0, w_g1);
    const uint32_t ev3_ice = run_wind_cpu(c3, 2, real(0.4f), false, us, ze, tw, w_ra2, w_da2, w_g02, w_g12);
    double sum_noice = 0.0, sum_ice = 0.0;
    for (int32_t i = 0; i < kBins; ++i) {
      sum_noice += static_cast<double>(w_ra[static_cast<size_t>(i)]);
      sum_ice += static_cast<double>(w_ra2[static_cast<size_t>(i)]);
    }
    s.check((ev3 & phys::kWindEvSwind0Ran) != 0 && (ev3 & phys::kWindEvSwind0Above1Hz) != 0 &&
                (ev3 & phys::kWindEvSwind3Ran) != 0 && (ev3_ice & phys::kWindEvIceScaled) != 0 &&
                all_finite(w_ra.data(), kBins) && sum_noice > 0.0 && sum_ice > 0.0 && sum_ice < sum_noice,
            "wind: SWIND3 (Snyder/Komen) + SWIND0 (AGROW >1Hz + sea-ice scaling)");
    if (fref.loaded) {
      check_ref_arrays(&s, "fortran_ref: SWIND0+SWIND3 (no-ice) imatra", w_ra.data(), fref.w_s3_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWIND0+SWIND3 (no-ice) genc0", w_g0.data(), fref.w_s3_g0.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWIND0+SWIND3 (ice=0.4) imatra", w_ra2.data(), fref.w_s3i_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWIND0+SWIND3 (ice=0.4) genc0", w_g02.data(), fref.w_s3i_g0.data(), kBins);
    }
  }

  // 1c. IWIND=4 (SWIND4 Janssen WAM4): init step (iter=2) followed by iterative stress step (iter=3)
  real jans_us_init = ufric0, jans_ze_init = real(0.0f), jans_tw_init = real(0.0f);
  real jans_us_iter = ufric0, jans_ze_iter = real(0.0f), jans_tw_iter = real(0.0f);
  {
    const phys::WindExtConst c4 = make_wind_const(4, 2, real(0.0f));
    real uf_init_out = real(0.0f), uf_iter_out = real(0.0f);
    const uint32_t ev_init = run_wind_cpu(c4, 2, real(0.0f), false, jans_us_init, jans_ze_init, jans_tw_init,
                                          w_ra, w_da, w_g0, w_g1, &uf_init_out);
    jans_us_iter = jans_us_init;
    jans_ze_iter = jans_ze_init;
    jans_tw_iter = jans_tw_init;
    const uint32_t ev_iter = run_wind_cpu(c4, 3, real(0.0f), false, jans_us_iter, jans_ze_iter, jans_tw_iter,
                                          w_ra2, w_da2, w_g02, w_g12, &uf_iter_out);
    double sum_iter = 0.0;
    for (int32_t i = 0; i < kBins; ++i) sum_iter += static_cast<double>(w_ra2[static_cast<size_t>(i)]);
    s.check((ev_init & phys::kWindEvSwind4Init) != 0 && (ev_iter & phys::kWindEvSwind4Iter) != 0 &&
                fbits(uf_init_out) == fbits(jans_us_init) && fbits(uf_iter_out) == fbits(jans_us_iter) &&
                is_finite_f(jans_us_iter) && is_finite_f(jans_ze_iter) && is_finite_f(jans_tw_iter) &&
                jans_us_iter > real(0.1f) && jans_ze_iter > real(0.0f) && jans_tw_iter > real(0.0f) &&
                all_finite(w_ra2.data(), kBins) && sum_iter > 0.0,
            "wind: SWIND4 (Janssen WAM4) init -> iterative tau_w / z0 / ze / u* + Miles beta + ufric_out");
    if (fref.loaded) {
      const real sc_init[4] = {jans_us_init, jans_ze_init, jans_tw_init, uf_init_out};
      const real sc_iter[4] = {jans_us_iter, jans_ze_iter, jans_tw_iter, uf_iter_out};
      check_ref_arrays(&s, "fortran_ref: SWIND4 init imatra", w_ra.data(), fref.w_s4init_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWIND4 init genc0", w_g0.data(), fref.w_s4init_g0.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWIND4 init scalars [ustar,zelen,tauwv,ufric]", sc_init, fref.w_s4init_sc, 4);
      check_ref_arrays(&s, "fortran_ref: SWIND4 iter imatra", w_ra2.data(), fref.w_s4iter_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWIND4 iter genc0", w_g02.data(), fref.w_s4iter_g0.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWIND4 iter scalars [ustar,zelen,tauwv,ufric]", sc_iter, fref.w_s4iter_sc, 4);
    }
  }

  // 1c-HF (D-M3-HF): SWIND4 HF-tail active + 8-point Newton sweep against verbatim swancom3.o
  phys::WindExtConst c4_hf{};
  c4_hf.iwind = 4;
  c4_hf.iwcap = 2;
  c4_hf.igen = 3;
  c4_hf.pi = kPi;
  c4_hf.pi2 = kPi2;
  c4_hf.grav = kGrav;
  c4_hf.ddir = hfix.ddir;
  c4_hf.xis = hfix.xis;
  c4_hf.frinth = hfix.frinth;
  c4_hf.frintf = hfix.frintf;
  c4_hf.pwtail6 = real(0.25f);
  c4_hf.pwind31 = real(0.0f);
  std::vector<real> hf_ra_ref[kSw4HfCount];
#ifdef __CUDACC__
  real hf_init_sc[kSw4HfCount][3] = {};
#endif
  real hf_iter_sc[kSw4HfCount][4] = {};
  {
    int32_t min_hf_steps = 1000;
    int32_t max_nr_iters = 0;
    bool all_hf_ok = true;
    for (int32_t k = 0; k < kSw4HfCount; ++k) {
      real us = sw4_uf0[k], ze = real(0.0f), tw = real(0.0f), uf_out = real(0.0f);
      std::vector<real> hra(static_cast<size_t>(kBins), real(0.0f));
      std::vector<real> hda(static_cast<size_t>(kBins), real(0.0f));
      std::vector<real> hg0(static_cast<size_t>(kBins), real(0.0f));
      std::vector<real> hg1(static_cast<size_t>(kBins), real(0.0f));
      phys::Swind4State st_init{}, st_iter{};
      (void)phys::swind_ext_dispatch<swg::math::Strict, false>(
          c4_hf, kMdc, kMsc, kMsc, hfix.idcmin, hfix.idcmax, idwmin_hf, idwmax_hf, 0, 1, 0, 2,
          hfix.ac2, hfix.spcsig, hfix.spcdir_cos, hfix.spcdir_sin, hfix.kwave1, hfix.cgo1, hfix.dep,
          sw4_w10[k], ctw_hf, stw_hf, sw4_uf0[k], real(0.0f), us, ze, tw,
          hra.data(), hda.data(), hg0.data(), hg1.data(), &st_init, &uf_out);
#ifdef __CUDACC__
      hf_init_sc[k][0] = us;
      hf_init_sc[k][1] = ze;
      hf_init_sc[k][2] = tw;
#endif
      hra.assign(static_cast<size_t>(kBins), real(0.0f));
      hda.assign(static_cast<size_t>(kBins), real(0.0f));
      hg0.assign(static_cast<size_t>(kBins), real(0.0f));
      hg1.assign(static_cast<size_t>(kBins), real(0.0f));
      const uint32_t ev_hf = phys::swind_ext_dispatch<swg::math::Strict, false>(
          c4_hf, kMdc, kMsc, kMsc, hfix.idcmin, hfix.idcmax, idwmin_hf, idwmax_hf, 0, 1, 0, 3,
          hfix.ac2, hfix.spcsig, hfix.spcdir_cos, hfix.spcdir_sin, hfix.kwave1, hfix.cgo1, hfix.dep,
          sw4_w10[k], ctw_hf, stw_hf, sw4_uf0[k], real(0.0f), us, ze, tw,
          hra.data(), hda.data(), hg0.data(), hg1.data(), &st_iter, &uf_out);
      if (st_iter.hf_steps < min_hf_steps) min_hf_steps = st_iter.hf_steps;
      if (st_iter.nr_iters > max_nr_iters) max_nr_iters = st_iter.nr_iters;
      if ((ev_hf & phys::kWindEvSwind4Iter) == 0u || (ev_hf & phys::kWindEvSwind4TauwCap) != 0u ||
          st_iter.hf_steps < 15 || !all_finite(hra.data(), kBins)) {
        all_hf_ok = false;
      }
      hf_ra_ref[k] = hra;
      hf_iter_sc[k][0] = us;
      hf_iter_sc[k][1] = ze;
      hf_iter_sc[k][2] = tw;
      hf_iter_sc[k][3] = uf_out;
      if (fref.loaded) {
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "fortran_ref: SWIND4 HF-tail[%d] imatra", k);
        check_ref_arrays(&s, lbl, hra.data(), fref.w_s4hf_ra[k].data(), kBins);
        std::snprintf(lbl, sizeof(lbl), "fortran_ref: SWIND4 HF-tail[%d] genc0", k);
        check_ref_arrays(&s, lbl, hg0.data(), fref.w_s4hf_g0[k].data(), kBins);
        std::snprintf(lbl, sizeof(lbl), "fortran_ref: SWIND4 HF-tail[%d] scalars", k);
        check_ref_arrays(&s, lbl, hf_iter_sc[k], fref.w_s4hf_sc[k], 4);
      }
    }
    char hlbl[128];
    std::snprintf(hlbl, sizeof(hlbl),
                  "wind: SWIND4 HF-tail active 8-point Newton suite (min_hf_steps=%d, max_nr_iters=%d)",
                  min_hf_steps, max_nr_iters);
    s.check(all_hf_ok && min_hf_steps >= 5 && max_nr_iters >= 2, hlbl);
  }

  // 1d. IWIND=5 (SWIND5 Yan): standard (IWCAP=1) vs Westhuysen-adapted (IWCAP=7)
  {
    const phys::WindExtConst c5_std = make_wind_const(5, 1, real(0.0f));
    const phys::WindExtConst c5_wes = make_wind_const(5, 7, real(0.0f));
    real us = ufric0, ze = real(0.001f), tw = real(0.0f);
    const uint32_t ev_std = run_wind_cpu(c5_std, 2, real(0.0f), false, us, ze, tw, w_ra, w_da, w_g0, w_g1);
    const uint32_t ev_wes = run_wind_cpu(c5_wes, 2, real(0.0f), false, us, ze, tw, w_ra2, w_da2, w_g02, w_g12);
    const DiffStats d5 = compare_arrays(w_ra.data(), w_ra2.data(), kBins);
    double sum_std = 0.0;
    for (int32_t i = 0; i < kBins; ++i) sum_std += static_cast<double>(w_ra[static_cast<size_t>(i)]);
    s.check((ev_std & phys::kWindEvSwind5Ran) != 0 && (ev_wes & phys::kWindEvSwind5Ran) != 0 &&
                all_finite(w_ra.data(), kBins) && all_finite(w_ra2.data(), kBins) &&
                sum_std > 0.0 && d5.bit_diffs > 0,
            "wind: SWIND5 (Yan 1987) standard vs IWCAP=7 adapted fit");
    if (fref.loaded) {
      check_ref_arrays(&s, "fortran_ref: SWIND5 std imatra", w_ra.data(), fref.w_s5std_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWIND5 std genc0", w_g0.data(), fref.w_s5std_g0.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWIND5 westh imatra", w_ra2.data(), fref.w_s5wes_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWIND5 westh genc0", w_g02.data(), fref.w_s5wes_g0.data(), kBins);
    }
  }

  // =======================================================================================================
  // SUITE 2: Whitecapping (IWCAP=1 Komen, IWCAP=2 Janssen, IWCAP=7 Westhuysen + IWCCUR=1)
  // =======================================================================================================
  phys::WcapExtMoments wm{};
  wm.etot = fix.etot;
  wm.etot2 = fix.etot2;
  wm.etot4 = fix.etot4;
  wm.actot = fix.actot;
  wm.edrktot = fix.edrktot;
  wm.km_wam = fix.km_wam;
  wm.sigm_10 = fix.sigm_10;

  std::vector<real> wc_da1(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> wc_d1(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> wc_da2(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> wc_d2(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> wc_da7(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> wc_d7(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> wc_da7c(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> wc_d7c(static_cast<size_t>(kBins), real(0.0f));

  const phys::WcapExtConst wc_komen = phys::WcapExtConst::make_komen(fix.ddir);
  const phys::WcapExtConst wc_janss = phys::WcapExtConst::make_janssen(fix.ddir);
  const phys::WcapExtConst wc_westh = phys::WcapExtConst::make_westhuysen(fix.ddir, real(5.0e-5f), real(1.75e-3f), 0, 0);
  const phys::WcapExtConst wc_westh_cur = phys::WcapExtConst::make_westhuysen(fix.ddir, real(5.0e-5f), real(1.75e-3f), 1, 1);

  {
    phys::WcapExtMoments wm_zero{};
    std::vector<real> tmp_da(static_cast<size_t>(kBins), real(0.0f));
    const uint32_t ev_z = phys::swcap_ext_point(wc_komen, wm_zero, kMdc, kMsc, fix.idcmin, fix.idcmax,
                                                fix.ac2, fix.spcsig, fix.kwave1, fix.cgo1, ufric0, nullptr, tmp_da.data());
    const uint32_t ev_k = phys::swcap_ext_point(wc_komen, wm, kMdc, kMsc, fix.idcmin, fix.idcmax,
                                                fix.ac2, fix.spcsig, fix.kwave1, fix.cgo1, ufric0, nullptr, wc_da1.data(), wc_d1.data());
    const uint32_t ev_j = phys::swcap_ext_point(wc_janss, wm, kMdc, kMsc, fix.idcmin, fix.idcmax,
                                                fix.ac2, fix.spcsig, fix.kwave1, fix.cgo1, ufric0, nullptr, wc_da2.data(), wc_d2.data());
    const uint32_t ev_w = phys::swcap_ext_point(wc_westh, wm, kMdc, kMsc, fix.idcmin, fix.idcmax,
                                                fix.ac2, fix.spcsig, fix.kwave1, fix.cgo1, ufric0, nullptr, wc_da7.data(), wc_d7.data());
    const uint32_t ev_wc = phys::swcap_ext_point(wc_westh_cur, wm, kMdc, kMsc, fix.idcmin, fix.idcmax,
                                                 fix.ac2, fix.spcsig, fix.kwave1, fix.cgo1, ufric0, fix.cas1, wc_da7c.data(), wc_d7c.data());
    std::vector<real> tmp_miss(static_cast<size_t>(kBins), real(0.0f));
    const uint32_t ev_miss = phys::swcap_ext_point(wc_westh_cur, wm, kMdc, kMsc, fix.idcmin, fix.idcmax,
                                                   fix.ac2, fix.spcsig, fix.kwave1, fix.cgo1, ufric0, nullptr, tmp_miss.data());
    double sk = 0.0, sj = 0.0, sw = 0.0, swc = 0.0, smiss = 0.0;
    for (int32_t i = 0; i < kBins; ++i) {
      sk += static_cast<double>(wc_da1[static_cast<size_t>(i)]);
      sj += static_cast<double>(wc_da2[static_cast<size_t>(i)]);
      sw += static_cast<double>(wc_da7[static_cast<size_t>(i)]);
      swc += static_cast<double>(wc_da7c[static_cast<size_t>(i)]);
      smiss += std::fabs(static_cast<double>(tmp_miss[static_cast<size_t>(i)]));
    }
    const DiffStats d_kj = compare_arrays(wc_da1.data(), wc_da2.data(), kBins);
    const DiffStats d_kw = compare_arrays(wc_da1.data(), wc_da7.data(), kBins);
    s.check((ev_z & phys::kWcapEvZeroGuard) != 0 && (ev_k & phys::kWcapEvKomenRan) != 0 &&
                (ev_j & phys::kWcapEvJanssenRan) != 0 && (ev_w & phys::kWcapEvWesthuysenRan) != 0 &&
                (ev_wc & phys::kWcapEvCurrentEnh) != 0 && ev_miss == phys::kWcapEvCurMissingCas && smiss == 0.0 &&
                all_finite(wc_da1.data(), kBins) && all_finite(wc_da2.data(), kBins) &&
                all_finite(wc_da7.data(), kBins) && all_finite(wc_da7c.data(), kBins) &&
                sk > 0.0 && sj > 0.0 && sw > 0.0 && swc > sw && d_kj.bit_diffs > 0 && d_kw.bit_diffs > 0,
            "wcap: zero-guard + missing-CAS fail-closed + IWCAP=1/2/7/7+WCCUR");
    if (fref.loaded) {
      check_ref_arrays(&s, "fortran_ref: SWCAP IWCAP=1 imatda", wc_da1.data(), fref.wc_1_da.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWCAP IWCAP=1 dissc1", wc_d1.data(), fref.wc_1_d1.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWCAP IWCAP=2 imatda", wc_da2.data(), fref.wc_2_da.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWCAP IWCAP=2 dissc1", wc_d2.data(), fref.wc_2_d1.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWCAP IWCAP=7 imatda", wc_da7.data(), fref.wc_7_da.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWCAP IWCAP=7 dissc1", wc_d7.data(), fref.wc_7_d1.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWCAP IWCAP=7+WCCUR imatda", wc_da7c.data(), fref.wc_7c_da.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWCAP IWCAP=7+WCCUR dissc1", wc_d7c.data(), fref.wc_7c_d1.data(), kBins);
    }
  }

  // =======================================================================================================
  // SUITE 3: Surf breaking (ISURF=2 Nelson, ISURF=3 Ruessink, ISURF=4 TG, ISURF=6 Salmon/BKD + IDISRF=1)
  // =======================================================================================================
  const phys::SurfExtConst sf_nel = phys::SurfExtConst::make_nelson(sfix.ddir);
  const phys::SurfExtConst sf_rue = phys::SurfExtConst::make_ruessink(sfix.ddir);
  const phys::SurfExtConst sf_tg = phys::SurfExtConst::make_tg(sfix.ddir);
  const phys::SurfExtConst sf_bkd = phys::SurfExtConst::make_salmon_bkd(sfix.ddir);

  std::vector<real> s_ra_nel(static_cast<size_t>(kBins), real(0.0f)), s_da_nel(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> s_ra_rue(static_cast<size_t>(kBins), real(0.0f)), s_da_rue(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> s_ra_tg(static_cast<size_t>(kBins), real(0.0f)), s_da_tg(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> s_ra_bkd(static_cast<size_t>(kBins), real(0.0f)), s_da_bkd(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> s_d0_bkd(static_cast<size_t>(kBins), real(0.0f)), s_d1_bkd(static_cast<size_t>(kBins), real(0.0f));

  {
    real gam = real(0.73f), qb_nel = real(0.0f), qb_rue = real(0.0f), qb_tg = real(0.0f), qb_bkd = real(0.0f);
    phys::BrkParExtOut bp_nel{}, bp_rue{}, bp_tg{}, bp_bkd{};
    const uint32_t ev_nel = phys::ssurf_ext_point(
        sf_nel, kMdc, kMsc, kMsc, sfix.idcmin, sfix.idcmax, sfix.ac2, sfix.spcsig, sfix.spcdir_cos,
        sfix.spcdir_sin, sfix.kwave1, sfix.dep, sfix.etot, sfix.smebrk, sfix.sigm_wam, sfix.km_wam,
        bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, 1, 5, 5, 20, 2, true, nullptr, gam, qb_nel,
        s_ra_nel.data(), s_da_nel.data(), nullptr, nullptr, &bp_nel);

    // Negative slope test for Nelson (swapping bot1/bot2 gives DDDS < 0 -> PSURF(6))
    uint32_t ev_nel_neg = 0u;
    const Ac2AtFunctor sac2_at{sfix.ac2, kMdc};
    const phys::BrkParExtOut bp_nel_neg = phys::brkpar_ext(
        sf_nel, kMdc, kMsc, sac2_at, sfix.spcsig, sfix.spcdir_cos, sfix.spcdir_sin, sfix.kwave1,
        sfix.dep, sfix.km_wam, real(2.6f), real(2.0f), real(2.6f), rdx1, rdx2, rdy1, rdy2, &ev_nel_neg);

    gam = real(0.73f);
    const uint32_t ev_rue = phys::ssurf_ext_point(
        sf_rue, kMdc, kMsc, kMsc, sfix.idcmin, sfix.idcmax, sfix.ac2, sfix.spcsig, sfix.spcdir_cos,
        sfix.spcdir_sin, sfix.kwave1, sfix.dep, sfix.etot, sfix.smebrk, sfix.sigm_wam, sfix.km_wam,
        bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, 1, 5, 5, 20, 2, true, nullptr, gam, qb_rue,
        s_ra_rue.data(), s_da_rue.data(), nullptr, nullptr, &bp_rue);

    gam = real(0.73f);
    const uint32_t ev_tg = phys::ssurf_ext_point(
        sf_tg, kMdc, kMsc, kMsc, sfix.idcmin, sfix.idcmax, sfix.ac2, sfix.spcsig, sfix.spcdir_cos,
        sfix.spcdir_sin, sfix.kwave1, sfix.dep, sfix.etot, sfix.smebrk, sfix.sigm_wam, sfix.km_wam,
        bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, 1, 5, 5, 20, 2, true, nullptr, gam, qb_tg,
        s_ra_tg.data(), s_da_tg.data(), nullptr, nullptr, &bp_tg);

    gam = real(0.73f);
    const uint32_t ev_bkd = phys::ssurf_ext_point(
        sf_bkd, kMdc, kMsc, kMsc, sfix.idcmin, sfix.idcmax, sfix.ac2, sfix.spcsig, sfix.spcdir_cos,
        sfix.spcdir_sin, sfix.kwave1, sfix.dep, sfix.etot, sfix.smebrk, sfix.sigm_wam, sfix.km_wam,
        bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, 1, 5, 5, 20, 2, true, nullptr, gam, qb_bkd,
        s_ra_bkd.data(), s_da_bkd.data(), s_d0_bkd.data(), s_d1_bkd.data(), &bp_bkd);

    // Fail-closed IFRSRF=1 with missing frfac == nullptr
    phys::SurfExtConst sf_ifrsrf = sf_bkd;
    sf_ifrsrf.ifrsrf = 1;
    std::vector<real> tmp_sra(static_cast<size_t>(kBins), real(0.0f)), tmp_sda(static_cast<size_t>(kBins), real(0.0f));
    real g_miss = real(0.73f), q_miss = real(0.0f);
    const uint32_t ev_ifrsrf_miss = phys::ssurf_ext_point(
        sf_ifrsrf, kMdc, kMsc, kMsc, sfix.idcmin, sfix.idcmax, sfix.ac2, sfix.spcsig, sfix.spcdir_cos,
        sfix.spcdir_sin, sfix.kwave1, sfix.dep, sfix.etot, sfix.smebrk, sfix.sigm_wam, sfix.km_wam,
        bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, 1, 5, 5, 20, 2, true, nullptr, g_miss, q_miss,
        tmp_sra.data(), tmp_sda.data());

    // Verify BKD zero-slope IEEE non-NaN (1./0. = +Inf < 10 is false -> stays finite!) & steep slope cap (0.1)
    uint32_t ev_bkd_zero = 0u, ev_bkd_steep = 0u;
    const phys::BrkParExtOut bp_z = phys::brkpar_ext(
        sf_bkd, kMdc, kMsc, sac2_at, sfix.spcsig, sfix.spcdir_cos, sfix.spcdir_sin, sfix.kwave1,
        sfix.dep, sfix.km_wam, real(2.0f), real(2.0f), real(2.0f), rdx1, rdx2, rdy1, rdy2, &ev_bkd_zero);
    const phys::BrkParExtOut bp_st = phys::brkpar_ext(
        sf_bkd, kMdc, kMsc, sac2_at, sfix.spcsig, sfix.spcdir_cos, sfix.spcdir_sin, sfix.kwave1,
        sfix.dep, sfix.km_wam, real(2.0f), real(12.0f), real(2.0f), rdx1, rdx2, rdy1, rdy2, &ev_bkd_steep);

    // Verify BKD sweep-2 GAMBR retention (interior point ix=5, iy=5, swpdir=2)
    real gam_keep = real(0.61f), qb_keep = real(0.0f);
    uint32_t ev_keep = 0u;
    (void)phys::ssurf_ext_hm_qb(sf_bkd, real(0.99f), bp_bkd.kteta, sfix.dep, sfix.etot, 2, 5, 5, 20, true,
                                gam_keep, qb_keep, nullptr, &ev_keep);

    double s_nel = 0.0, s_rue = 0.0, s_tg = 0.0, s_bkd = 0.0, s_miss = 0.0;
    for (int32_t i = 0; i < kBins; ++i) {
      s_nel += static_cast<double>(s_da_nel[static_cast<size_t>(i)]);
      s_rue += static_cast<double>(s_da_rue[static_cast<size_t>(i)]);
      s_tg += static_cast<double>(s_da_tg[static_cast<size_t>(i)]);
      s_bkd += static_cast<double>(s_da_bkd[static_cast<size_t>(i)]);
      s_miss += std::fabs(static_cast<double>(tmp_sda[static_cast<size_t>(i)]));
    }
    s.check((ev_nel & phys::kSurfEvNelsonRan) != 0 && (ev_nel_neg & phys::kSurfEvNelsonNegSlope) != 0 &&
                fbits(bp_nel_neg.brcoef) == fbits(sf_nel.psurf6) &&
                (ev_rue & phys::kSurfEvRuessinkRan) != 0 && bp_rue.brcoef >= real(0.3f) && bp_rue.brcoef <= real(1.2f) &&
                (ev_tg & phys::kSurfEvTgRan) != 0 &&
                (ev_bkd & phys::kSurfEvSalmonRan) != 0 && (ev_bkd & phys::kSurfEvIdisrfRan) != 0 &&
                ev_ifrsrf_miss == phys::kSurfEvMissingFrfac && s_miss == 0.0 &&
                bp_bkd.kteta > real(1.0f) && is_finite_f(bp_z.brcoef) &&
                (ev_bkd_steep & phys::kSurfEvSalmonSlopeCap) != 0 && fbits(bp_st.ddds) == fbits(real(0.1f)) &&
                (ev_keep & phys::kSurfEvSalmonGambrKept) != 0 && fbits(gam_keep) == fbits(real(0.61f)) &&
                all_finite(s_da_nel.data(), kBins) && all_finite(s_da_rue.data(), kBins) &&
                all_finite(s_da_tg.data(), kBins) && all_finite(s_da_bkd.data(), kBins) &&
                s_nel > 0.0 && s_rue > 0.0 && s_tg > 0.0 && s_bkd > 0.0,
            "surf: ISURF=2/3/4/6 + IFRSRF fail-closed + BKD KTETA/sweep-1");
    if (fref.loaded) {
      const real sc_nel[3] = {bp_nel.brcoef, bp_nel_neg.brcoef, qb_nel};
      const real sc_rue[3] = {bp_rue.brcoef, bp_rue.kteta, qb_rue};
      const real sc_tg[3] = {bp_tg.brcoef, bp_tg.kteta, qb_tg};
      const real sc_bkd[3] = {bp_bkd.brcoef, bp_bkd.kteta, qb_bkd};
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=2 Nelson scalars", sc_nel, fref.sf_nel_sc, 3);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=2 Nelson imatra", s_ra_nel.data(), fref.sf_nel_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=2 Nelson imatda", s_da_nel.data(), fref.sf_nel_da.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=3 Ruessink scalars", sc_rue, fref.sf_rue_sc, 3);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=3 Ruessink imatra", s_ra_rue.data(), fref.sf_rue_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=3 Ruessink imatda", s_da_rue.data(), fref.sf_rue_da.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=4 TG83 scalars", sc_tg, fref.sf_tg_sc, 3);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=4 TG83 imatra", s_ra_tg.data(), fref.sf_tg_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=4 TG83 imatda", s_da_tg.data(), fref.sf_tg_da.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=6 BKD scalars", sc_bkd, fref.sf_bkd_sc, 3);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=6 BKD imatra", s_ra_bkd.data(), fref.sf_bkd_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=6 BKD imatda", s_da_bkd.data(), fref.sf_bkd_da.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=6 BKD dissc0", s_d0_bkd.data(), fref.sf_bkd_d0.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=6 BKD dissc1", s_d1_bkd.data(), fref.sf_bkd_d1.data(), kBins);

      // Non-asymptotic BKD tanh check against verbatim Fortran
      real gt = real(0.73f), qt = real(0.0f);
      phys::BrkParExtOut bp_t{};
      std::vector<real> st_ra(static_cast<size_t>(kBins), real(0.0f)), st_da(static_cast<size_t>(kBins), real(0.0f));
      (void)phys::ssurf_ext_point(
          sf_bkd, kMdc, kMsc, kMsc, sfix.idcmin, sfix.idcmax, sfix.ac2, sfix.spcsig, sfix.spcdir_cos,
          sfix.spcdir_sin, sfix.kwave1, sfix.dep, etot_tanh, sfix.smebrk, sfix.sigm_wam, km_tanh,
          bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, 1, 5, 5, 20, 2, true, nullptr, gt, qt,
          st_ra.data(), st_da.data(), nullptr, nullptr, &bp_t);
      const real sc_t[3] = {bp_t.brcoef, bp_t.kteta, qt};
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=6 BKD tanh scalars", sc_t, fref.sf_bkdt_sc, 3);
      check_ref_arrays(&s, "fortran_ref: SSURF ISURF=6 BKD tanh imatda", st_da.data(), fref.sf_bkdt_da.data(), kBins);
    }

    // 3b (D-M3-TGPOW): Verify sext_pow_d matches glibc 2.44 std::pow bit-for-bit in binary64
    // across 10,000,000 samples (8M uniform (0,1)x[1.25,3.0] + 1M extreme subnormal/underflow + 1M near-1)
    {
      uint64_t rng = 0x123456789abcdef0ULL;
      auto next_u64 = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
      };
      constexpr int64_t kSamples = 10000000;
      int64_t pow_diffs = 0;
      for (int64_t i = 0; i < kSamples; ++i) {
        double x = 0.5;
        const double y = 1.25 + static_cast<double>(next_u64() >> 11) * (1.75 / 9007199254740992.0);
        if (i < 8000000) {
          x = static_cast<double>((next_u64() >> 11) + 1u) * (1.0 / 9007199254740992.0);
        } else if (i < 9000000) {
          const uint64_t exp_bits = (1ULL + (next_u64() % 1022ULL)) << 52;
          const uint64_t mant = next_u64() & 0x000fffffffffffffULL;
          x = swg::math::detail::u64_to_f64(exp_bits | mant);
        } else {
          const int32_t kshift = 1 + static_cast<int32_t>(next_u64() % 52ULL);
          const double d = static_cast<double>((next_u64() >> 11) + 1u) * (1.0 / 9007199254740992.0);
          x = 1.0 - std::ldexp(d, -kshift);
          if (x >= 1.0) x = swg::math::detail::u64_to_f64(0x3fefffffffffffffULL);
        }
        const double g = std::pow(x, y);
        const double r = phys::detail::sext_pow_d(x, y);
        if (swg::math::detail::f64_to_u64(g) != swg::math::detail::f64_to_u64(r)) ++pow_diffs;
      }
      char plbl[128];
      std::snprintf(plbl, sizeof(plbl),
                    "surf: sext_pow_d binary64 bit-exact vs glibc pow (diffs=%lld/10000000)",
                    static_cast<long long>(pow_diffs));
      s.check(pow_diffs == 0, plbl);
    }
  }

  // =======================================================================================================
  // SUITE 4: Nonlinear Quadruplets (IQUAD=1 SWSNL1 sector & PERCIR, IQUAD=3 SWSNL3+FILNL3) & Triads (SPB/FTIM)
  // =======================================================================================================
  phys::DiaExtConst qdia{};
  std::vector<real> af11;
  if (fref.loaded) {
    populate_dia_from_ref(fref, &qdia, &af11);
  } else {
    build_fac4ww(fix, &qdia, &af11);
  }
  phys::SerialNlLane slane{};

  std::vector<real> snl1_scr(static_cast<size_t>(phys::snl1_compact_scratch_reals(qdia, kMdc)), real(0.0f));
  std::vector<real> snl1_ra(static_cast<size_t>(kBins), real(0.0f)), snl1_da(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> snl1_r0(static_cast<size_t>(kBins), real(0.0f)), snl1_r1(static_cast<size_t>(kBins), real(0.0f));

  // 4a. SWSNL1 sweep sector (iddlow=1, iddtop=14)
  const uint32_t ev_snl1_sec = phys::snl1_point(
      slane, qdia, kMdc, kMsc, fix.ac2, fix.spcsig, af11.data(), fix.dep, fix.km_wam, 1, 14, kMsc,
      fix.idcmin, fix.idcmax, snl1_scr.data(), snl1_ra.data(), snl1_da.data(), snl1_r0.data(), snl1_r1.data());

  // 4b. SWSNL1 full-circle PERCIR (iddlow=1, iddtop=kMdc) vs SWSNL3 MEMNL4 — MUST BE BIT-IDENTICAL!
  std::vector<int32_t> idcmin_full(static_cast<size_t>(kMsc), 1);
  std::vector<int32_t> idcmax_full(static_cast<size_t>(kMsc), kMdc);
  std::vector<real> snl1_p_ra(static_cast<size_t>(kBins), real(0.0f)), snl1_p_da(static_cast<size_t>(kBins), real(0.0f));
  const uint32_t ev_snl1_pc = phys::snl1_point(
      slane, qdia, kMdc, kMsc, fix.ac2, fix.spcsig, af11.data(), fix.dep, fix.km_wam, 1, kMdc, kMsc,
      idcmin_full.data(), idcmax_full.data(), snl1_scr.data(), snl1_p_ra.data(), snl1_p_da.data());

  std::vector<real> snl3_scr(static_cast<size_t>(phys::snl3_compact_scratch_reals(qdia, kMdc)), real(0.0f));
  std::vector<real> memnl4(static_cast<size_t>(kBins), real(0.0f));
  const Ac2AtFunctor ac2_at{fix.ac2, kMdc};
  const uint32_t ev_snl3 = phys::snl3_compute_memnl4(
      slane, qdia, kMdc, kMsc, ac2_at, fix.spcsig, af11.data(), fix.dep, fix.km_wam, snl3_scr.data(), memnl4.data());

  std::vector<real> snl3_ra(static_cast<size_t>(kBins), real(0.0f)), snl3_da(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> snl3_r0(static_cast<size_t>(kBins), real(0.0f)), snl3_r1(static_cast<size_t>(kBins), real(0.0f));
  const uint32_t ev_fil3 = phys::filnl3_point(
      slane, kMdc, kMsc, fix.idcmin, fix.idcmax, fix.ac2, memnl4.data(),
      snl3_ra.data(), snl3_da.data(), snl3_r0.data(), snl3_r1.data());

  const DiffStats d_snl1_vs_snl3 = compare_arrays(snl1_p_ra.data(), memnl4.data(), kBins);
  double abs_snl1_da = 0.0, abs_snl3_ra = 0.0, abs_snl3_da = 0.0;
  for (int32_t i = 0; i < kBins; ++i) {
    abs_snl1_da += std::fabs(static_cast<double>(snl1_da[static_cast<size_t>(i)]));
    abs_snl3_ra += std::fabs(static_cast<double>(snl3_ra[static_cast<size_t>(i)]));
    abs_snl3_da += std::fabs(static_cast<double>(snl3_da[static_cast<size_t>(i)]));
  }
  // A4: SWAN swancom1.ftn:7639-7648 calls SWSNL3 unconditionally on ITER==1, then sweep-1 rule for ITER>1
  const bool recompute_ok = !phys::snl3_should_recompute(0, 1, 5, 5, 20) &&
                            phys::snl3_should_recompute(1, 1, 5, 5, 20) &&
                            phys::snl3_should_recompute(1, 2, 5, 5, 20) &&
                            phys::snl3_should_recompute(2, 1, 5, 5, 20) &&
                            !phys::snl3_should_recompute(2, 2, 5, 5, 20) &&
                            phys::snl3_should_recompute(2, 2, 1, 5, 20) &&
                            phys::snl3_should_recompute(2, 3, 5, 1, 20) &&
                            phys::snl3_should_recompute(2, 4, 20, 1, 20);
  s.check((ev_snl1_sec & phys::kNlExtEvSnl1Ran) != 0 && (ev_snl1_pc & phys::kNlExtEvSnl1Percir) != 0 &&
              (ev_snl3 & phys::kNlExtEvSnl3Ran) != 0 && (ev_fil3 & phys::kNlExtEvFilnl3Ran) != 0 &&
              all_finite(snl1_ra.data(), kBins) && all_finite(snl1_da.data(), kBins) &&
              all_finite(memnl4.data(), kBins) && all_finite(snl3_ra.data(), kBins) &&
              all_finite(snl3_da.data(), kBins) && abs_snl1_da > 0.0 && abs_snl3_ra > 0.0 &&
              abs_snl3_da > 0.0 && d_snl1_vs_snl3.bit_diffs == 0 && recompute_ok,
          "nl: SWSNL1 (IQUAD=1 sector+PERCIR) & SWSNL3+FILNL3 (IQUAD=3) + A4 ITER=1 recompute");
  if (fref.loaded) {
    check_ref_arrays(&s, "fortran_ref: SWSNL1 sector imatra", snl1_ra.data(), fref.snl1_sec_ra.data(), kBins);
    check_ref_arrays(&s, "fortran_ref: SWSNL1 sector imatda", snl1_da.data(), fref.snl1_sec_da.data(), kBins);
    check_ref_arrays(&s, "fortran_ref: SWSNL1 sector redc0", snl1_r0.data(), fref.snl1_sec_r0.data(), kBins);
    check_ref_arrays(&s, "fortran_ref: SWSNL1 sector redc1", snl1_r1.data(), fref.snl1_sec_r1.data(), kBins);
    check_ref_arrays(&s, "fortran_ref: SWSNL1 PERCIR imatra", snl1_p_ra.data(), fref.snl1_pc_ra.data(), kBins);
    check_ref_arrays(&s, "fortran_ref: SWSNL1 PERCIR imatda", snl1_p_da.data(), fref.snl1_pc_da.data(), kBins);
    check_ref_arrays(&s, "fortran_ref: SWSNL3 memnl4", memnl4.data(), fref.snl3_mem.data(), kBins);
    check_ref_arrays(&s, "fortran_ref: FILNL3 imatra", snl3_ra.data(), fref.snl3_ra.data(), kBins);
    check_ref_arrays(&s, "fortran_ref: FILNL3 imatda", snl3_da.data(), fref.snl3_da.data(), kBins);
    check_ref_arrays(&s, "fortran_ref: FILNL3 redc0", snl3_r0.data(), fref.snl3_r0.data(), kBins);
    check_ref_arrays(&s, "fortran_ref: FILNL3 redc1", snl3_r1.data(), fref.snl3_r1.data(), kBins);
  }

  // 4c. TCOEF (all 4 ITRF) + FAC3WW + SWFTIM (ITRIAD=2 SPB & ITRIAD=3 FTIM)
  phys::SpbConst spb_c{};
  spb_c.itriad = 2;
  spb_c.itrf = 2;
  spb_c.pi = kPi;
  spb_c.pi2 = kPi2;
  spb_c.grav = kGrav;
  spb_c.ddir = sfix.ddir;
  spb_c.frintf = sfix.frintf;
  spb_c.idw = -1;
  spb_c.fulcir = 1;

  const int32_t npairs = phys::spb_pair_count(kMsc);
  std::vector<real> q1_wis(static_cast<size_t>(npairs), real(0.0f));
  std::vector<int32_t> q1_is3(static_cast<size_t>(npairs), 0);
  std::vector<real> q2_spb(static_cast<size_t>(4 * npairs), real(0.0f));
  std::vector<real> spb_scr(static_cast<size_t>(phys::swftim_scratch_reals(kMdc, kMsc)), real(0.0f));
  std::vector<real> spb_ra(static_cast<size_t>(kBins), real(0.0f)), spb_da(static_cast<size_t>(kBins), real(0.0f));
  std::vector<real> spb_r0(static_cast<size_t>(kBins), real(0.0f)), spb_r1(static_cast<size_t>(kBins), real(0.0f));
  phys::SpbConst ftim_c = spb_c;
  ftim_c.itriad = 3;
  ftim_c.itrf = 4;
  ftim_c.idw = 3;
  std::vector<real> q2_ftim(static_cast<size_t>(4 * npairs), real(0.0f));
  std::vector<real> ft_ra(static_cast<size_t>(kBins), real(0.0f)), ft_da(static_cast<size_t>(kBins), real(0.0f));
  {
    bool tcoef_ok = true;
    real got_tc_r[4] = {}, got_tc_s[4] = {};
    for (int32_t itrf = 1; itrf <= 4; ++itrf) {
      real r = real(0.0f), sv = real(0.0f);
      phys::spb_tcoef(itrf, sfix.spcsig[8], sfix.spcsig[4], sfix.spcsig[8] - sfix.spcsig[4],
                      sfix.kwave1[8], sfix.kwave1[4], sfix.kwave1[4], sfix.dep, kGrav, &r, &sv);
      got_tc_r[itrf - 1] = r;
      got_tc_s[itrf - 1] = sv;
      if (!is_finite_f(r) || !is_finite_f(sv) || sv == real(0.0f)) tcoef_ok = false;
    }
    // Zero-frequency guard check (TCOEF:3136)
    real rz = real(9.0f), sz = real(9.0f);
    phys::spb_tcoef(2, real(0.0f), real(1.0f), real(1.0f), real(0.0f), real(1.0f), real(1.0f),
                    sfix.dep, kGrav, &rz, &sz);
    tcoef_ok = tcoef_ok && (rz == real(0.0f) && sz == real(1.0f));

    phys::spb_build_qtri1(spb_c, kMsc, sfix.spcsig, q1_wis.data(), q1_is3.data());
    phys::spb_build_qtri2_point(spb_c, kMsc, sfix.spcsig, sfix.kwave1, sfix.cgo1, sfix.dep, q2_spb.data());

    const uint32_t ev_off = phys::swftim_point(
        slane, spb_c, kMdc, kMsc, sfix.ac2, sfix.spcsig, q1_wis.data(), q1_is3.data(), q2_spb.data(),
        real(0.05f), real(-0.5f), 1, 14, kMsc, sfix.idcmin, sfix.idcmax, spb_scr.data(),
        spb_ra.data(), spb_da.data());

    const uint32_t ev_spb = phys::swftim_point(
        slane, spb_c, kMdc, kMsc, sfix.ac2, sfix.spcsig, q1_wis.data(), q1_is3.data(), q2_spb.data(),
        real(0.45f), real(-0.5f), 1, 14, kMsc, sfix.idcmin, sfix.idcmax, spb_scr.data(),
        spb_ra.data(), spb_da.data(), spb_r0.data(), spb_r1.data());

    // Also test ITRIAD=3 (FTIM) + directional window IDW=3
    phys::spb_build_qtri2_point(ftim_c, kMsc, sfix.spcsig, sfix.kwave1, sfix.cgo1, sfix.dep, q2_ftim.data());
    const uint32_t ev_ftim = phys::swftim_point(
        slane, ftim_c, kMdc, kMsc, sfix.ac2, sfix.spcsig, q1_wis.data(), q1_is3.data(), q2_ftim.data(),
        real(0.45f), real(-0.7f), 1, 14, kMsc, sfix.idcmin, sfix.idcmax, spb_scr.data(),
        ft_ra.data(), ft_da.data());

    double sum_spb_ra = 0.0, sum_spb_da = 0.0, sum_ft_ra = 0.0;
    for (int32_t i = 0; i < kBins; ++i) {
      sum_spb_ra += std::fabs(static_cast<double>(spb_ra[static_cast<size_t>(i)]));
      sum_spb_da += std::fabs(static_cast<double>(spb_da[static_cast<size_t>(i)]));
      sum_ft_ra += std::fabs(static_cast<double>(ft_ra[static_cast<size_t>(i)]));
    }
    s.check(tcoef_ok && (ev_off & phys::kNlExtEvSpbUrsOff) != 0 && (ev_spb & phys::kNlExtEvSpbRan) != 0 &&
                (ev_ftim & phys::kNlExtEvFtimRan) != 0 && (ev_ftim & phys::kNlExtEvSpbIdwWindow) != 0 &&
                all_finite(spb_ra.data(), kBins) && all_finite(spb_da.data(), kBins) &&
                all_finite(ft_ra.data(), kBins) && all_finite(ft_da.data(), kBins) &&
                sum_spb_ra > 0.0 && sum_spb_da > 0.0 && sum_ft_ra > 0.0,
            "nl: TCOEF(ITRF=1..4) + FAC3WW + SWFTIM (ITRIAD=2 SPB & ITRIAD=3 FTIM + IDW + Ursell guard)");
    if (fref.loaded) {
      check_ref_arrays(&s, "fortran_ref: TCOEF(ITRF=1..4) R", got_tc_r, fref.tc_r, 4);
      check_ref_arrays(&s, "fortran_ref: TCOEF(ITRF=1..4) S", got_tc_s, fref.tc_s, 4);
      check_ref_arrays(&s, "fortran_ref: FAC3WW QTRI1 WIS", q1_wis.data(), fref.spb_q1_wis.data(), npairs);
      int64_t is3_diffs = 0;
      for (int32_t j = 0; j < npairs; ++j) {
        if (q1_is3[static_cast<size_t>(j)] != fref.spb_q1_is3[static_cast<size_t>(j)]) ++is3_diffs;
      }
      ++s.fortran_ref_checks;
      s.fortran_ref_bit_diffs += is3_diffs;
      s.check(is3_diffs == 0, "fortran_ref: FAC3WW QTRI1 IS3");
      check_ref_arrays(&s, "fortran_ref: FAC3WW SPB QTRI2", q2_spb.data(), fref.spb_q2.data(), 4 * npairs);
      check_ref_arrays(&s, "fortran_ref: SWFTIM SPB imatra", spb_ra.data(), fref.spb_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWFTIM SPB imatda", spb_da.data(), fref.spb_da.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWFTIM SPB redc0", spb_r0.data(), fref.spb_r0.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWFTIM SPB redc1", spb_r1.data(), fref.spb_r1.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: FAC3WW FTIM QTRI2", q2_ftim.data(), fref.ftim_q2.data(), 4 * npairs);
      check_ref_arrays(&s, "fortran_ref: SWFTIM FTIM imatra", ft_ra.data(), fref.ftim_ra.data(), kBins);
      check_ref_arrays(&s, "fortran_ref: SWFTIM FTIM imatda", ft_da.data(), fref.ftim_da.data(), kBins);
    }
  }

  // =======================================================================================================
  // SUITE 5: Live Mutant Kill & Compile-Time Isolation Suite (17 mutants across all 4 headers!)
  // =======================================================================================================
  auto check_mutant = [&](const char* label, const std::vector<real>& base,
                          const std::vector<real>& mut_on, const std::vector<real>& mut_off) {
    ++s.mutants_total;
    const DiffStats d_on = compare_arrays(base.data(), mut_on.data(), static_cast<int64_t>(base.size()));
    const DiffStats d_off = compare_arrays(base.data(), mut_off.data(), static_cast<int64_t>(base.size()));
    const bool killed = (d_on.bit_diffs > 0 && d_on.nonfinite == 0);
    const bool isolated = (d_off.bit_diffs == 0 && d_off.nonfinite == 0);
    if (killed) ++s.mutants_killed;
    if (isolated) ++s.mutants_isolated_ok;
    s.check(killed && isolated, label);
  };

  // Wind mutants (5)
  {
    struct WMutCase {
      const char* name;
      int32_t iwind;
      int32_t iwcap;
      real p31;
      int32_t iter;
      int32_t mut;
    };
    const WMutCase cases[5] = {
        {"mutant: SWIND0 filter", 3, 1, real(0.0015f), 2, phys::kWindMutSwind0Filter},
        {"mutant: WNDPAR ALPM", 2, 0, real(0.0f), 2, phys::kWindMutWndparAlpm},
        {"mutant: SWIND3 factor", 3, 1, real(0.0f), 2, phys::kWindMutSwind3Factor},
        {"mutant: SWIND4 ZALP", 4, 2, real(0.0f), 3, phys::kWindMutSwind4Zalp},
        {"mutant: SWIND5 COF1", 5, 1, real(0.0f), 2, phys::kWindMutSwind5Cof1},
    };
    for (int32_t ci = 0; ci < 5; ++ci) {
      phys::WindExtConst c = make_wind_const(cases[ci].iwind, cases[ci].iwcap, cases[ci].p31);
      real us0 = jans_us_init, ze0 = jans_ze_init, tw0 = jans_tw_init;
      std::vector<real> b_ra, b_da, b_g0, b_g1, m_ra, m_da, m_g0, m_g1, i_ra, i_da, i_g0, i_g1;
      (void)run_wind_cpu(c, cases[ci].iter, real(0.0f), false, us0, ze0, tw0, b_ra, b_da, b_g0, b_g1);
      c.mutant = cases[ci].mut;
      real us1 = jans_us_init, ze1 = jans_ze_init, tw1 = jans_tw_init;
      (void)run_wind_cpu(c, cases[ci].iter, real(0.0f), true, us1, ze1, tw1, m_ra, m_da, m_g0, m_g1);
      real us2 = jans_us_init, ze2 = jans_ze_init, tw2 = jans_tw_init;
      (void)run_wind_cpu(c, cases[ci].iter, real(0.0f), false, us2, ze2, tw2, i_ra, i_da, i_g0, i_g1);
      check_mutant(cases[ci].name, b_ra, m_ra, i_ra);
    }
  }

  // Wcap mutants (3)
  {
    auto run_wc_mut = [&](phys::WcapExtConst c, const std::vector<real>& base, const char* name, int32_t mut) {
      c.mutant = mut;
      std::vector<real> m_da(static_cast<size_t>(kBins), real(0.0f));
      std::vector<real> i_da(static_cast<size_t>(kBins), real(0.0f));
      (void)phys::swcap_ext_point<swg::math::Strict, true>(
          c, wm, kMdc, kMsc, fix.idcmin, fix.idcmax, fix.ac2, fix.spcsig, fix.kwave1, fix.cgo1,
          ufric0, fix.cas1, m_da.data());
      (void)phys::swcap_ext_point<swg::math::Strict, false>(
          c, wm, kMdc, kMsc, fix.idcmin, fix.idcmax, fix.ac2, fix.spcsig, fix.kwave1, fix.cgo1,
          ufric0, fix.cas1, i_da.data());
      check_mutant(name, base, m_da, i_da);
    };
    run_wc_mut(wc_komen, wc_da1, "mutant: SWCAP Komen N2", phys::kWcapMutKomenN2);
    run_wc_mut(wc_westh, wc_da7, "mutant: SWCAP Westhuysen FBR", phys::kWcapMutWesthFbr);
    run_wc_mut(wc_westh_cur, wc_da7c, "mutant: SWCAP Westhuysen WCCUR drop", phys::kWcapMutCurDrop);
  }

  // Surf mutants (5)
  {
    auto run_sf_mut = [&](phys::SurfExtConst c, const std::vector<real>& base, const char* name, int32_t mut) {
      c.mutant = mut;
      std::vector<real> m_ra(static_cast<size_t>(kBins), real(0.0f)), m_da(static_cast<size_t>(kBins), real(0.0f));
      std::vector<real> i_ra(static_cast<size_t>(kBins), real(0.0f)), i_da(static_cast<size_t>(kBins), real(0.0f));
      real g1 = real(0.73f), q1 = real(0.0f), g2 = real(0.73f), q2 = real(0.0f);
      (void)phys::ssurf_ext_point<swg::math::Strict, true>(
          c, kMdc, kMsc, kMsc, sfix.idcmin, sfix.idcmax, sfix.ac2, sfix.spcsig, sfix.spcdir_cos,
          sfix.spcdir_sin, sfix.kwave1, sfix.dep, sfix.etot, sfix.smebrk, sfix.sigm_wam, sfix.km_wam,
          bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, 1, 5, 5, 20, 2, true, nullptr, g1, q1,
          m_ra.data(), m_da.data());
      (void)phys::ssurf_ext_point<swg::math::Strict, false>(
          c, kMdc, kMsc, kMsc, sfix.idcmin, sfix.idcmax, sfix.ac2, sfix.spcsig, sfix.spcdir_cos,
          sfix.spcdir_sin, sfix.kwave1, sfix.dep, sfix.etot, sfix.smebrk, sfix.sigm_wam, sfix.km_wam,
          bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, 1, 5, 5, 20, 2, true, nullptr, g2, q2,
          i_ra.data(), i_da.data());
      check_mutant(name, base, m_da, i_da);
    };
    run_sf_mut(sf_nel, s_da_nel, "mutant: SSURF Nelson slope sign", phys::kSurfMutNelsonSlopeSign);
    run_sf_mut(sf_rue, s_da_rue, "mutant: SSURF Ruessink coeff", phys::kSurfMutRuessinkCoeff);
    run_sf_mut(sf_tg, s_da_tg, "mutant: SSURF TG pown", phys::kSurfMutTgPown);
    {
      // Exercise non-asymptotic BKD tanh(fac1/fac2) branch (using km_tanh, etot_tanh)
      phys::SurfExtConst bkd_c = sf_bkd;
      std::vector<real> b_ra(static_cast<size_t>(kBins), real(0.0f)), b_da(static_cast<size_t>(kBins), real(0.0f));
      std::vector<real> m_ra(static_cast<size_t>(kBins), real(0.0f)), m_da(static_cast<size_t>(kBins), real(0.0f));
      std::vector<real> i_ra(static_cast<size_t>(kBins), real(0.0f)), i_da(static_cast<size_t>(kBins), real(0.0f));
      real g0 = real(0.73f), q0 = real(0.0f), g1 = real(0.73f), q1 = real(0.0f), g2 = real(0.73f), q2 = real(0.0f);
      const uint32_t ev_b = phys::ssurf_ext_point<swg::math::Strict, false>(
          bkd_c, kMdc, kMsc, kMsc, sfix.idcmin, sfix.idcmax, sfix.ac2, sfix.spcsig, sfix.spcdir_cos,
          sfix.spcdir_sin, sfix.kwave1, sfix.dep, etot_tanh, sfix.smebrk, sfix.sigm_wam, km_tanh,
          bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, 1, 5, 5, 20, 2, true, nullptr, g0, q0,
          b_ra.data(), b_da.data());
      bkd_c.mutant = phys::kSurfMutSalmonTanh;
      (void)phys::ssurf_ext_point<swg::math::Strict, true>(
          bkd_c, kMdc, kMsc, kMsc, sfix.idcmin, sfix.idcmax, sfix.ac2, sfix.spcsig, sfix.spcdir_cos,
          sfix.spcdir_sin, sfix.kwave1, sfix.dep, etot_tanh, sfix.smebrk, sfix.sigm_wam, km_tanh,
          bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, 1, 5, 5, 20, 2, true, nullptr, g1, q1,
          m_ra.data(), m_da.data());
      (void)phys::ssurf_ext_point<swg::math::Strict, false>(
          bkd_c, kMdc, kMsc, kMsc, sfix.idcmin, sfix.idcmax, sfix.ac2, sfix.spcsig, sfix.spcdir_cos,
          sfix.spcdir_sin, sfix.kwave1, sfix.dep, etot_tanh, sfix.smebrk, sfix.sigm_wam, km_tanh,
          bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, 1, 5, 5, 20, 2, true, nullptr, g2, q2,
          i_ra.data(), i_da.data());
      if ((ev_b & phys::kSurfEvSalmonTanhAsymp) != 0u) m_da = b_da;  // fail closed if tanh branch bypassed
      check_mutant("mutant: SSURF Salmon BKD tanh", b_da, m_da, i_da);
    }
    run_sf_mut(sf_bkd, s_da_bkd, "mutant: SSURF IDISRF KTETA=1", phys::kSurfMutIdisrfForceOne);
  }

  // NL mutants (4)
  {
    // SWSNL1 DSNL drop
    phys::DiaExtConst qm = qdia;
    qm.mutant = phys::kNlExtMutSnl1DropDsnl;
    std::vector<real> m_ra(static_cast<size_t>(kBins), real(0.0f)), m_da(static_cast<size_t>(kBins), real(0.0f));
    std::vector<real> i_ra(static_cast<size_t>(kBins), real(0.0f)), i_da(static_cast<size_t>(kBins), real(0.0f));
    (void)phys::snl1_point<phys::SerialNlLane, true>(
        slane, qm, kMdc, kMsc, fix.ac2, fix.spcsig, af11.data(), fix.dep, fix.km_wam, 1, 14, kMsc,
        fix.idcmin, fix.idcmax, snl1_scr.data(), m_ra.data(), m_da.data());
    (void)phys::snl1_point<phys::SerialNlLane, false>(
        slane, qm, kMdc, kMsc, fix.ac2, fix.spcsig, af11.data(), fix.dep, fix.km_wam, 1, 14, kMsc,
        fix.idcmin, fix.idcmax, snl1_scr.data(), i_ra.data(), i_da.data());
    check_mutant("mutant: SWSNL1 drop DSNL", snl1_da, m_da, i_da);

    // SWSNL3 periodic fold drop
    qm.mutant = phys::kNlExtMutSnl3DropFold;
    std::vector<real> m_mem(static_cast<size_t>(kBins), real(0.0f)), i_mem(static_cast<size_t>(kBins), real(0.0f));
    (void)phys::snl3_compute_memnl4<phys::SerialNlLane, true>(
        slane, qm, kMdc, kMsc, ac2_at, fix.spcsig, af11.data(), fix.dep, fix.km_wam, snl3_scr.data(), m_mem.data());
    (void)phys::snl3_compute_memnl4<phys::SerialNlLane, false>(
        slane, qm, kMdc, kMsc, ac2_at, fix.spcsig, af11.data(), fix.dep, fix.km_wam, snl3_scr.data(), i_mem.data());
    check_mutant("mutant: SWSNL3 drop periodic fold", memnl4, m_mem, i_mem);

    // SPB CDIF coeff perturb
    phys::SpbConst sm = spb_c;
    sm.mutant = phys::kNlExtMutSpbCdifScale;
    m_ra.assign(static_cast<size_t>(kBins), real(0.0f));
    m_da.assign(static_cast<size_t>(kBins), real(0.0f));
    i_ra.assign(static_cast<size_t>(kBins), real(0.0f));
    i_da.assign(static_cast<size_t>(kBins), real(0.0f));
    (void)phys::swftim_point<phys::SerialNlLane, true>(
        slane, sm, kMdc, kMsc, sfix.ac2, sfix.spcsig, q1_wis.data(), q1_is3.data(), q2_spb.data(),
        real(0.45f), real(-0.5f), 1, 14, kMsc, sfix.idcmin, sfix.idcmax, spb_scr.data(), m_ra.data(), m_da.data());
    (void)phys::swftim_point<phys::SerialNlLane, false>(
        slane, sm, kMdc, kMsc, sfix.ac2, sfix.spcsig, q1_wis.data(), q1_is3.data(), q2_spb.data(),
        real(0.45f), real(-0.5f), 1, 14, kMsc, sfix.idcmin, sfix.idcmax, spb_scr.data(), i_ra.data(), i_da.data());
    check_mutant("mutant: SWFTIM SPB CDIF scale", spb_ra, m_ra, i_ra);

    // SPB FAC3WW KB bias
    sm.mutant = phys::kNlExtMutSpbKbBias;
    std::vector<real> q2_m(static_cast<size_t>(4 * npairs), real(0.0f));
    std::vector<real> q2_i(static_cast<size_t>(4 * npairs), real(0.0f));
    phys::spb_build_qtri2_point<swg::math::Strict, true>(sm, kMsc, sfix.spcsig, sfix.kwave1, sfix.cgo1, sfix.dep, q2_m.data());
    phys::spb_build_qtri2_point<swg::math::Strict, false>(sm, kMsc, sfix.spcsig, sfix.kwave1, sfix.cgo1, sfix.dep, q2_i.data());
    check_mutant("mutant: FAC3WW SPB KB bias", q2_spb, q2_m, q2_i);
  }

  // =======================================================================================================
  // SUITE 6: Exact CPU vs CUDA 0-bit-diff parity (when compiled with nvcc / __CUDACC__)
  // =======================================================================================================
#if defined(__CUDACC__)
  {
    auto alloc_copy_f = [](const real* h, size_t n) -> real* {
      real* d = nullptr;
      CUDA_CHECK(cudaMalloc(&d, n * sizeof(real)));
      if (h) CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(real), cudaMemcpyHostToDevice));
      else CUDA_CHECK(cudaMemset(d, 0, n * sizeof(real)));
      return d;
    };
    auto alloc_copy_i = [](const int32_t* h, size_t n) -> int32_t* {
      int32_t* d = nullptr;
      CUDA_CHECK(cudaMalloc(&d, n * sizeof(int32_t)));
      if (h) CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(int32_t), cudaMemcpyHostToDevice));
      else CUDA_CHECK(cudaMemset(d, 0, n * sizeof(int32_t)));
      return d;
    };

    real* d_ac2 = alloc_copy_f(fix.ac2, static_cast<size_t>(kBins));
    real* d_cas1 = alloc_copy_f(fix.cas1, static_cast<size_t>(kBins));
    real* d_sig = alloc_copy_f(fix.spcsig, static_cast<size_t>(kMsc));
    real* d_cos = alloc_copy_f(fix.spcdir_cos, static_cast<size_t>(kMdc));
    real* d_sin = alloc_copy_f(fix.spcdir_sin, static_cast<size_t>(kMdc));
    real* d_kw = alloc_copy_f(fix.kwave1, static_cast<size_t>(kMsc));
    real* d_cg = alloc_copy_f(fix.cgo1, static_cast<size_t>(kMsc));
    int32_t* d_lo = alloc_copy_i(fix.idcmin, static_cast<size_t>(kMsc));
    int32_t* d_hi = alloc_copy_i(fix.idcmax, static_cast<size_t>(kMsc));
    real* d_ra = alloc_copy_f(nullptr, static_cast<size_t>(kBins));
    real* d_da = alloc_copy_f(nullptr, static_cast<size_t>(kBins));
    real* d_g0 = alloc_copy_f(nullptr, static_cast<size_t>(kBins));
    real* d_g1 = alloc_copy_f(nullptr, static_cast<size_t>(kBins));
    real* d_scalars = alloc_copy_f(nullptr, 4u);
    uint32_t* d_ev = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ev, sizeof(uint32_t)));

    // 6a. Wind CPU vs CUDA across IWIND = 1, 2, 3+AGROW, 4 (init + iter), 5 (std & westh)
    struct WPar { const char* name; int32_t iw; int32_t ic; real p31; int32_t it; };
    const WPar wpars[7] = {
        {"cuda_parity: WNDPAR IWIND=1", 1, 0, real(0.0f), 2},
        {"cuda_parity: WNDPAR IWIND=2", 2, 0, real(0.0f), 2},
        {"cuda_parity: SWIND3+SWIND0", 3, 1, real(0.0015f), 2},
        {"cuda_parity: SWIND4 Janssen init", 4, 2, real(0.0f), 2},
        {"cuda_parity: SWIND4 Janssen iter", 4, 2, real(0.0f), 3},
        {"cuda_parity: SWIND5 Yan std", 5, 1, real(0.0f), 2},
        {"cuda_parity: SWIND5 Yan westh", 5, 7, real(0.0f), 2},
    };
    for (int32_t wi = 0; wi < 7; ++wi) {
      const phys::WindExtConst c = make_wind_const(wpars[wi].iw, wpars[wi].ic, wpars[wi].p31);
      real h_us = jans_us_init, h_ze = jans_ze_init, h_tw = jans_tw_init;
      std::vector<real> h_ra, h_da, h_g0, h_g1;
      const uint32_t h_ev = run_wind_cpu(c, wpars[wi].it, real(0.0f), false, h_us, h_ze, h_tw, h_ra, h_da, h_g0, h_g1);
      real sc_in[3] = {jans_us_init, jans_ze_init, jans_tw_init};
      CUDA_CHECK(cudaMemcpy(d_scalars, sc_in, 3 * sizeof(real), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_ra, 0, static_cast<size_t>(kBins) * sizeof(real)));
      CUDA_CHECK(cudaMemset(d_da, 0, static_cast<size_t>(kBins) * sizeof(real)));
      CUDA_CHECK(cudaMemset(d_g0, 0, static_cast<size_t>(kBins) * sizeof(real)));
      CUDA_CHECK(cudaMemset(d_g1, 0, static_cast<size_t>(kBins) * sizeof(real)));
      k_test_wind<<<1, 32>>>(c, idwmin, idwmax, 0, 1, 0, wpars[wi].it, d_lo, d_hi, d_ac2, d_sig, d_cos, d_sin,
                             d_kw, d_cg, fix.dep, wind10, ctw, stw, ufric0, real(0.0f), &d_scalars[0],
                             &d_scalars[1], &d_scalars[2], d_ra, d_da, d_g0, d_g1, d_ev);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<real> g_ra(static_cast<size_t>(kBins)), g_da(static_cast<size_t>(kBins));
      real sc_out[3] = {};
      uint32_t g_ev = 0u;
      CUDA_CHECK(cudaMemcpy(g_ra.data(), d_ra, static_cast<size_t>(kBins) * sizeof(real), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(g_da.data(), d_da, static_cast<size_t>(kBins) * sizeof(real), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(sc_out, d_scalars, 3 * sizeof(real), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&g_ev, d_ev, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      const DiffStats dra = compare_arrays(h_ra.data(), g_ra.data(), kBins);
      const DiffStats dda = compare_arrays(h_da.data(), g_da.data(), kBins);
      const bool sc_eq = (fbits(h_us) == fbits(sc_out[0]) && fbits(h_ze) == fbits(sc_out[1]) &&
                          fbits(h_tw) == fbits(sc_out[2]) && h_ev == g_ev);
      s.cpu_gpu_bit_diffs += dra.bit_diffs + dda.bit_diffs + (sc_eq ? 0 : 1);
      ++s.cuda_checks;
      s.check(dra.bit_diffs == 0 && dda.bit_diffs == 0 && sc_eq, wpars[wi].name);
    }

    // 6b. Wcap CPU vs CUDA across IWCAP = 1, 2, 7, 7+WCCUR
    const phys::WcapExtConst wcs[4] = {wc_komen, wc_janss, wc_westh, wc_westh_cur};
    const std::vector<real>* wc_ref[4] = {&wc_da1, &wc_da2, &wc_da7, &wc_da7c};
    const char* wc_names[4] = {
        "cuda_parity: SWCAP IWCAP=1 Komen",
        "cuda_parity: SWCAP IWCAP=2 Janssen",
        "cuda_parity: SWCAP IWCAP=7 Westhuysen",
        "cuda_parity: SWCAP IWCAP=7+WCCUR",
    };
    for (int32_t ci = 0; ci < 4; ++ci) {
      CUDA_CHECK(cudaMemset(d_da, 0, static_cast<size_t>(kBins) * sizeof(real)));
      CUDA_CHECK(cudaMemset(d_g1, 0, static_cast<size_t>(kBins) * sizeof(real)));
      k_test_wcap<<<1, 32>>>(wcs[ci], wm, d_lo, d_hi, d_ac2, d_sig, d_kw, d_cg, ufric0, d_cas1, d_da, d_g1, d_ev);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<real> g_da(static_cast<size_t>(kBins));
      CUDA_CHECK(cudaMemcpy(g_da.data(), d_da, static_cast<size_t>(kBins) * sizeof(real), cudaMemcpyDeviceToHost));
      const DiffStats dd = compare_arrays(wc_ref[ci]->data(), g_da.data(), kBins);
      s.cpu_gpu_bit_diffs += dd.bit_diffs;
      ++s.cuda_checks;
      s.check(dd.bit_diffs == 0 && dd.nonfinite == 0, wc_names[ci]);
    }

    // 6c. Surf CPU vs CUDA across ISURF = 2 (Nelson), 3 (Ruessink), 4 (TG), 6 (Salmon BKD + KTETA)
    real* d_sac2 = alloc_copy_f(sfix.ac2, static_cast<size_t>(kBins));
    real* d_ssig = alloc_copy_f(sfix.spcsig, static_cast<size_t>(kMsc));
    real* d_skw = alloc_copy_f(sfix.kwave1, static_cast<size_t>(kMsc));
    real* d_scg = alloc_copy_f(sfix.cgo1, static_cast<size_t>(kMsc));
    const phys::SurfExtConst sfs[4] = {sf_nel, sf_rue, sf_tg, sf_bkd};
    const std::vector<real>* sf_ref[4] = {&s_da_nel, &s_da_rue, &s_da_tg, &s_da_bkd};
    const char* sf_names[4] = {
        "cuda_parity: SSURF ISURF=2 Nelson",
        "cuda_parity: SSURF ISURF=3 Ruessink",
        "cuda_parity: SSURF ISURF=4 TG83",
        "cuda_parity: SSURF ISURF=6 Salmon BKD",
    };
    for (int32_t ci = 0; ci < 4; ++ci) {
      real gq[2] = {real(0.73f), real(0.0f)};
      CUDA_CHECK(cudaMemcpy(d_scalars, gq, 2 * sizeof(real), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_ra, 0, static_cast<size_t>(kBins) * sizeof(real)));
      CUDA_CHECK(cudaMemset(d_da, 0, static_cast<size_t>(kBins) * sizeof(real)));
      CUDA_CHECK(cudaMemset(d_g0, 0, static_cast<size_t>(kBins) * sizeof(real)));
      CUDA_CHECK(cudaMemset(d_g1, 0, static_cast<size_t>(kBins) * sizeof(real)));
      k_test_surf<<<1, 32>>>(sfs[ci], d_lo, d_hi, d_sac2, d_ssig, d_cos, d_sin, d_skw, sfix.dep, sfix.etot,
                             sfix.smebrk, sfix.sigm_wam, sfix.km_wam, bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2,
                             1, 5, 5, 20, 2, true, &d_scalars[0], &d_scalars[1], d_ra, d_da, d_g0, d_g1, d_ev);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<real> g_da(static_cast<size_t>(kBins));
      CUDA_CHECK(cudaMemcpy(g_da.data(), d_da, static_cast<size_t>(kBins) * sizeof(real), cudaMemcpyDeviceToHost));
      const DiffStats dd = compare_arrays(sf_ref[ci]->data(), g_da.data(), kBins);
      s.cpu_gpu_bit_diffs += dd.bit_diffs;
      ++s.cuda_checks;
      s.check(dd.bit_diffs == 0 && dd.nonfinite == 0, sf_names[ci]);
    }

    // 6d. NL CPU vs CUDA: SWSNL1 (IQUAD=1, 64-thread block), SWSNL3+FILNL3 (IQUAD=3), SWFTIM (ITRIAD=2 SPB)
    real* d_af11 = alloc_copy_f(af11.data(), af11.size());
    real* d_scr1 = alloc_copy_f(nullptr, snl1_scr.size());
    CUDA_CHECK(cudaMemset(d_ra, 0, static_cast<size_t>(kBins) * sizeof(real)));
    CUDA_CHECK(cudaMemset(d_da, 0, static_cast<size_t>(kBins) * sizeof(real)));
    CUDA_CHECK(cudaMemset(d_g0, 0, static_cast<size_t>(kBins) * sizeof(real)));
    CUDA_CHECK(cudaMemset(d_g1, 0, static_cast<size_t>(kBins) * sizeof(real)));
    k_test_snl1<<<1, 64>>>(qdia, d_ac2, d_sig, d_af11, fix.dep, fix.km_wam, 1, 14, d_lo, d_hi,
                           d_scr1, d_ra, d_da, d_g0, d_g1, d_ev);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    {
      std::vector<real> g_ra(static_cast<size_t>(kBins)), g_da(static_cast<size_t>(kBins));
      CUDA_CHECK(cudaMemcpy(g_ra.data(), d_ra, static_cast<size_t>(kBins) * sizeof(real), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(g_da.data(), d_da, static_cast<size_t>(kBins) * sizeof(real), cudaMemcpyDeviceToHost));
      const DiffStats dra = compare_arrays(snl1_ra.data(), g_ra.data(), kBins);
      const DiffStats dda = compare_arrays(snl1_da.data(), g_da.data(), kBins);
      s.cpu_gpu_bit_diffs += dra.bit_diffs + dda.bit_diffs;
      ++s.cuda_checks;
      s.check(dra.bit_diffs == 0 && dda.bit_diffs == 0, "cuda_parity: SWSNL1 (IQUAD=1, 64 threads)");
    }

    real* d_scr3 = alloc_copy_f(nullptr, snl3_scr.size());
    real* d_mem4 = alloc_copy_f(nullptr, static_cast<size_t>(kBins));
    CUDA_CHECK(cudaMemset(d_ra, 0, static_cast<size_t>(kBins) * sizeof(real)));
    CUDA_CHECK(cudaMemset(d_da, 0, static_cast<size_t>(kBins) * sizeof(real)));
    CUDA_CHECK(cudaMemset(d_g0, 0, static_cast<size_t>(kBins) * sizeof(real)));
    CUDA_CHECK(cudaMemset(d_g1, 0, static_cast<size_t>(kBins) * sizeof(real)));
    k_test_snl3<<<1, 64>>>(qdia, d_ac2, d_sig, d_af11, fix.dep, fix.km_wam, d_lo, d_hi,
                           d_scr3, d_mem4, d_ra, d_da, d_g0, d_g1, d_ev);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    {
      std::vector<real> g_ra(static_cast<size_t>(kBins)), g_da(static_cast<size_t>(kBins));
      CUDA_CHECK(cudaMemcpy(g_ra.data(), d_ra, static_cast<size_t>(kBins) * sizeof(real), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(g_da.data(), d_da, static_cast<size_t>(kBins) * sizeof(real), cudaMemcpyDeviceToHost));
      const DiffStats dra = compare_arrays(snl3_ra.data(), g_ra.data(), kBins);
      const DiffStats dda = compare_arrays(snl3_da.data(), g_da.data(), kBins);
      s.cpu_gpu_bit_diffs += dra.bit_diffs + dda.bit_diffs;
      ++s.cuda_checks;
      s.check(dra.bit_diffs == 0 && dda.bit_diffs == 0, "cuda_parity: SWSNL3+FILNL3 (IQUAD=3, 64 threads)");
    }

    real* d_q1w = alloc_copy_f(nullptr, static_cast<size_t>(npairs));
    int32_t* d_q1i = alloc_copy_i(nullptr, static_cast<size_t>(npairs));
    real* d_q2 = alloc_copy_f(nullptr, static_cast<size_t>(4 * npairs));
    real* d_scr_spb = alloc_copy_f(nullptr, spb_scr.size());
    CUDA_CHECK(cudaMemset(d_ra, 0, static_cast<size_t>(kBins) * sizeof(real)));
    CUDA_CHECK(cudaMemset(d_da, 0, static_cast<size_t>(kBins) * sizeof(real)));
    CUDA_CHECK(cudaMemset(d_g0, 0, static_cast<size_t>(kBins) * sizeof(real)));
    CUDA_CHECK(cudaMemset(d_g1, 0, static_cast<size_t>(kBins) * sizeof(real)));
    k_test_spb<<<1, 64>>>(spb_c, d_sac2, d_ssig, d_skw, d_scg, sfix.dep, real(0.45f), real(-0.5f),
                          1, 14, d_lo, d_hi, d_q1w, d_q1i, d_q2, d_scr_spb, d_ra, d_da, d_g0, d_g1, d_ev);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    {
      std::vector<real> g_ra(static_cast<size_t>(kBins)), g_da(static_cast<size_t>(kBins));
      CUDA_CHECK(cudaMemcpy(g_ra.data(), d_ra, static_cast<size_t>(kBins) * sizeof(real), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(g_da.data(), d_da, static_cast<size_t>(kBins) * sizeof(real), cudaMemcpyDeviceToHost));
      const DiffStats dra = compare_arrays(spb_ra.data(), g_ra.data(), kBins);
      const DiffStats dda = compare_arrays(spb_da.data(), g_da.data(), kBins);
      s.cpu_gpu_bit_diffs += dra.bit_diffs + dda.bit_diffs;
      ++s.cuda_checks;
      s.check(dra.bit_diffs == 0 && dda.bit_diffs == 0, "cuda_parity: TCOEF+FAC3WW+SWFTIM (ITRIAD=2 SPB, 64 threads)");
    }

    CUDA_CHECK(cudaMemset(d_ra, 0, static_cast<size_t>(kBins) * sizeof(real)));
    CUDA_CHECK(cudaMemset(d_da, 0, static_cast<size_t>(kBins) * sizeof(real)));
    CUDA_CHECK(cudaMemset(d_g0, 0, static_cast<size_t>(kBins) * sizeof(real)));
    CUDA_CHECK(cudaMemset(d_g1, 0, static_cast<size_t>(kBins) * sizeof(real)));
    k_test_spb<<<1, 64>>>(ftim_c, d_sac2, d_ssig, d_skw, d_scg, sfix.dep, real(0.45f), real(-0.7f),
                          1, 14, d_lo, d_hi, d_q1w, d_q1i, d_q2, d_scr_spb, d_ra, d_da, d_g0, d_g1, d_ev);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    {
      std::vector<real> g_ra(static_cast<size_t>(kBins)), g_da(static_cast<size_t>(kBins));
      CUDA_CHECK(cudaMemcpy(g_ra.data(), d_ra, static_cast<size_t>(kBins) * sizeof(real), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(g_da.data(), d_da, static_cast<size_t>(kBins) * sizeof(real), cudaMemcpyDeviceToHost));
      const DiffStats dra = compare_arrays(ft_ra.data(), g_ra.data(), kBins);
      const DiffStats dda = compare_arrays(ft_da.data(), g_da.data(), kBins);
      s.cpu_gpu_bit_diffs += dra.bit_diffs + dda.bit_diffs;
      ++s.cuda_checks;
      s.check(dra.bit_diffs == 0 && dda.bit_diffs == 0, "cuda_parity: TCOEF+FAC3WW+SWFTIM (ITRIAD=3 FTIM, 64 threads)");
    }

    // 6e (D-M3-HF): CUDA parity on all 8 HF-tail active SWIND4 stress points
    real* d_hac2 = alloc_copy_f(hfix.ac2, static_cast<size_t>(kBins));
    real* d_hsig = alloc_copy_f(hfix.spcsig, static_cast<size_t>(kMsc));
    real* d_hkw = alloc_copy_f(hfix.kwave1, static_cast<size_t>(kMsc));
    real* d_hcg = alloc_copy_f(hfix.cgo1, static_cast<size_t>(kMsc));
    for (int32_t k = 0; k < kSw4HfCount; ++k) {
      CUDA_CHECK(cudaMemcpy(d_scalars, hf_init_sc[k], 3 * sizeof(real), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_ra, 0, static_cast<size_t>(kBins) * sizeof(real)));
      CUDA_CHECK(cudaMemset(d_da, 0, static_cast<size_t>(kBins) * sizeof(real)));
      CUDA_CHECK(cudaMemset(d_g0, 0, static_cast<size_t>(kBins) * sizeof(real)));
      CUDA_CHECK(cudaMemset(d_g1, 0, static_cast<size_t>(kBins) * sizeof(real)));
      k_test_wind<<<1, 32>>>(c4_hf, idwmin_hf, idwmax_hf, 0, 1, 0, 3, d_lo, d_hi, d_hac2, d_hsig,
                             d_cos, d_sin, d_hkw, d_hcg, hfix.dep, sw4_w10[k], ctw_hf, stw_hf,
                             sw4_uf0[k], real(0.0f), &d_scalars[0], &d_scalars[1], &d_scalars[2],
                             d_ra, d_da, d_g0, d_g1, d_ev);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<real> g_ra(static_cast<size_t>(kBins));
      real sc_out[3] = {};
      CUDA_CHECK(cudaMemcpy(g_ra.data(), d_ra, static_cast<size_t>(kBins) * sizeof(real), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(sc_out, d_scalars, 3 * sizeof(real), cudaMemcpyDeviceToHost));
      const DiffStats dra = compare_arrays(hf_ra_ref[k].data(), g_ra.data(), kBins);
      const bool sc_eq = (fbits(hf_iter_sc[k][0]) == fbits(sc_out[0]) &&
                          fbits(hf_iter_sc[k][1]) == fbits(sc_out[1]) &&
                          fbits(hf_iter_sc[k][2]) == fbits(sc_out[2]));
      s.cpu_gpu_bit_diffs += dra.bit_diffs + (sc_eq ? 0 : 1);
      ++s.cuda_checks;
      char clbl[64];
      std::snprintf(clbl, sizeof(clbl), "cuda_parity: SWIND4 HF-tail[%d]", k);
      s.check(dra.bit_diffs == 0 && sc_eq, clbl);
    }

    // 6f (D-M3-TGPOW): CUDA parity on 65,536 binary64 sext_pow_d samples (GPU vs CPU vs glibc pow)
    {
      constexpr int32_t kGpuPowN = 65536;
      std::vector<double> hx(static_cast<size_t>(kGpuPowN));
      std::vector<double> hy(static_cast<size_t>(kGpuPowN));
      std::vector<double> href(static_cast<size_t>(kGpuPowN));
      std::vector<double> hgpu(static_cast<size_t>(kGpuPowN));
      uint64_t rng = 0xfeedfacecafebeefULL;
      auto next_u64 = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
      };
      for (int32_t i = 0; i < kGpuPowN; ++i) {
        hy[static_cast<size_t>(i)] = 1.25 + static_cast<double>(next_u64() >> 11) * (1.75 / 9007199254740992.0);
        if (i < 49152) {
          hx[static_cast<size_t>(i)] = static_cast<double>((next_u64() >> 11) + 1u) * (1.0 / 9007199254740992.0);
        } else if (i < 57344) {
          const uint64_t eb = (1ULL + (next_u64() % 1022ULL)) << 52;
          hx[static_cast<size_t>(i)] = swg::math::detail::u64_to_f64(eb | (next_u64() & 0x000fffffffffffffULL));
        } else {
          const int32_t ks = 1 + static_cast<int32_t>(next_u64() % 52ULL);
          const double d = static_cast<double>((next_u64() >> 11) + 1u) * (1.0 / 9007199254740992.0);
          double x = 1.0 - std::ldexp(d, -ks);
          if (x >= 1.0) x = swg::math::detail::u64_to_f64(0x3fefffffffffffffULL);
          hx[static_cast<size_t>(i)] = x;
        }
        href[static_cast<size_t>(i)] = std::pow(hx[static_cast<size_t>(i)], hy[static_cast<size_t>(i)]);
      }
      double *d_px = nullptr, *d_py = nullptr, *d_po = nullptr;
      CUDA_CHECK(cudaMalloc(&d_px, static_cast<size_t>(kGpuPowN) * sizeof(double)));
      CUDA_CHECK(cudaMalloc(&d_py, static_cast<size_t>(kGpuPowN) * sizeof(double)));
      CUDA_CHECK(cudaMalloc(&d_po, static_cast<size_t>(kGpuPowN) * sizeof(double)));
      CUDA_CHECK(cudaMemcpy(d_px, hx.data(), static_cast<size_t>(kGpuPowN) * sizeof(double), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_py, hy.data(), static_cast<size_t>(kGpuPowN) * sizeof(double), cudaMemcpyHostToDevice));
      k_test_tgpow<<<256, 256>>>(d_px, d_py, d_po, kGpuPowN);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(hgpu.data(), d_po, static_cast<size_t>(kGpuPowN) * sizeof(double), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaFree(d_px));
      CUDA_CHECK(cudaFree(d_py));
      CUDA_CHECK(cudaFree(d_po));
      int64_t gpu_pow_diffs = 0;
      for (int32_t i = 0; i < kGpuPowN; ++i) {
        if (swg::math::detail::f64_to_u64(hgpu[static_cast<size_t>(i)]) !=
            swg::math::detail::f64_to_u64(href[static_cast<size_t>(i)])) {
          ++gpu_pow_diffs;
        }
      }
      s.cpu_gpu_bit_diffs += gpu_pow_diffs;
      ++s.cuda_checks;
      s.check(gpu_pow_diffs == 0, "cuda_parity: sext_pow_d binary64 vs glibc pow (65536 samples, 0 diffs)");
    }

    CUDA_CHECK(cudaFree(d_hac2));
    CUDA_CHECK(cudaFree(d_hsig));
    CUDA_CHECK(cudaFree(d_hkw));
    CUDA_CHECK(cudaFree(d_hcg));
    CUDA_CHECK(cudaFree(d_ac2));
    CUDA_CHECK(cudaFree(d_cas1));
    CUDA_CHECK(cudaFree(d_sig));
    CUDA_CHECK(cudaFree(d_cos));
    CUDA_CHECK(cudaFree(d_sin));
    CUDA_CHECK(cudaFree(d_kw));
    CUDA_CHECK(cudaFree(d_cg));
    CUDA_CHECK(cudaFree(d_lo));
    CUDA_CHECK(cudaFree(d_hi));
    CUDA_CHECK(cudaFree(d_ra));
    CUDA_CHECK(cudaFree(d_da));
    CUDA_CHECK(cudaFree(d_g0));
    CUDA_CHECK(cudaFree(d_g1));
    CUDA_CHECK(cudaFree(d_scalars));
    CUDA_CHECK(cudaFree(d_ev));
    CUDA_CHECK(cudaFree(d_sac2));
    CUDA_CHECK(cudaFree(d_ssig));
    CUDA_CHECK(cudaFree(d_skw));
    CUDA_CHECK(cudaFree(d_scg));
    CUDA_CHECK(cudaFree(d_af11));
    CUDA_CHECK(cudaFree(d_scr1));
    CUDA_CHECK(cudaFree(d_scr3));
    CUDA_CHECK(cudaFree(d_mem4));
    CUDA_CHECK(cudaFree(d_q1w));
    CUDA_CHECK(cudaFree(d_q1i));
    CUDA_CHECK(cudaFree(d_q2));
    CUDA_CHECK(cudaFree(d_scr_spb));
  }
#endif

  if (!oracle_dir.empty()) {
    (void)verify_oracle_dir(oracle_dir, &s);
  }

  const char* backend_name =
#if defined(__CUDACC__)
      "cuda+cpu";
#else
      "cpu";
#endif

  std::printf("\nSUMMARY (%s): passed=%d failed=%d fortran_ref=%d fortran_bit_diffs=%lld mutants=%d/%d isolated=%d/%d cuda_checks=%d bit_diffs=%lld\n",
              backend_name, s.passed, s.failed, s.fortran_ref_checks,
              static_cast<long long>(s.fortran_ref_bit_diffs),
              s.mutants_killed, s.mutants_total,
              s.mutants_isolated_ok, s.mutants_total, s.cuda_checks,
              static_cast<long long>(s.cpu_gpu_bit_diffs));

  if (!json_path.empty()) {
    std::ofstream jf(json_path);
    if (!jf) {
      std::fprintf(stderr, "Failed to write JSON to %s\n", json_path.c_str());
      return 3;
    }
    jf << "{\n"
       << "  \"lane\": \"m3-ext-phys-pack\",\n"
       << "  \"backend\": \"" << backend_name << "\",\n"
       << "  \"status\": \"" << (s.failed == 0 ? "PASS" : "FAIL") << "\",\n"
       << "  \"tests_passed\": " << s.passed << ",\n"
       << "  \"tests_failed\": " << s.failed << ",\n"
       << "  \"fortran_ref_checks\": " << s.fortran_ref_checks << ",\n"
       << "  \"fortran_ref_bit_diffs\": " << static_cast<long long>(s.fortran_ref_bit_diffs) << ",\n"
       << "  \"mutants_killed\": " << s.mutants_killed << ",\n"
       << "  \"mutants_total\": " << s.mutants_total << ",\n"
       << "  \"mutants_isolated_ok\": " << s.mutants_isolated_ok << ",\n"
       << "  \"cuda_checks\": " << s.cuda_checks << ",\n"
       << "  \"cpu_gpu_bit_diffs\": " << static_cast<long long>(s.cpu_gpu_bit_diffs) << "\n"
       << "}\n";
  }

  return (s.failed == 0) ? 0 : 1;
}
