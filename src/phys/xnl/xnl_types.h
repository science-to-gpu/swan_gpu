// Types, configuration, read-only table views, events, and compile-time mutant IDs
// for SWAN 41.51 extended & exact nonlinear quadruplets (IQUAD = 4, 8, 51, 52, 53).
//
// Provenance:
//   SWAN 41.51 mod_xnl4v5.ftn90:1-456    m_xnldata state & parameter definitions
//   SWAN 41.51 mod_xnl4v5.ftn90:5534-5833 q_setconfig defaults for IQUAD=51/52/53 (iquad=1/2/3)
//   SWAN 41.51 swanmain.ftn:1415-1423    MDIA default 6-component LAMBDA / CNL4_1 / CNL4_2
//   SWAN 41.51 swancom4.ftn:230-680      FAC4WW / RANGE4 counters and weights
//   SWAN 41.51 swancom4.ftn:1977-2996    SWSNL4, SWSNL8, FILNL3, SWINTFXNL
//
// Single-source device subset (swg-kernels): POD structs & raw pointers only, zero STL/alloc/I/O/globals.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/policy.h"

namespace swg {
namespace phys {
namespace xnl {

// Event / guard bitmask reported by every XNL / MDIA / SWSNL8 kernel (never silent).
enum XnlEvent : uint32_t {
  kXnlEvNone = 0u,
  kXnlEvMdia4Ran = 1u << 0,
  kXnlEvSnl8Ran = 1u << 1,
  kXnlEvFilnl3Ran = 1u << 2,
  kXnlEvWrt51Ran = 1u << 3,
  kXnlEvWrt52Ran = 1u << 4,
  kXnlEvWrt53Ran = 1u << 5,
  kXnlEvAddTailRan = 1u << 6,
  kXnlEvDscaleRan = 1u << 7,
  kXnlEvDscaleZeroE = 1u << 8,
  kXnlEvDepthTooShallow = 1u << 9,
  kXnlEvRange4Fail = 1u << 10,
  kXnlEvLocusZero = 1u << 11,
  kXnlEvAddrBounds = 1u << 12,
  kXnlEvSearchGridScaled = 1u << 13,
  kXnlEvUnsupported = 1u << 14,
};

// Compile-time-isolated mutant IDs (active ONLY when template<bool kMutants = true>).
enum XnlMutant : int32_t {
  kXnlMutNone = 0,
  kXnlMutMdia4DropLast = 1,      // drops IDIA == MDIA component in SWSNL4
  kXnlMutMdia4BiasCnl4 = 2,      // scales CNL4_2 by 0.9 in SWSNL4
  kXnlMutSnl8DropFold = 3,       // skips periodic folding in SWSNL8
  kXnlMutSnl8ShiftOff = 4,       // shifts ISPP by +1 in SWSNL8
  kXnlMutWrtDropSym2 = 5,        // omits 2.*t13 symmetry factor in Q_XNL4V4
  kXnlMutWrtFlipConsSign = 6,    // flips -t13 to +t13 on xnl(ik3,ja3) breaking conservation
  kXnlMutWrtSkipAddTail = 7,     // skips Q_ADDTAIL parametric tail
  kXnlMutWrtBiasDscale = 8,      // perturbs 5.5 -> 5.0 in Q_DSCALE
  kXnlMutWrtBiasWebb = 9,        // perturbs 2.5 -> 2.0 in XC_WEBB p8
  kXnlMutWrtBiasHh = 10,         // perturbs 0.5 -> 0.45 in XC_HH DI
  kXnlMutWrtForceDeepDisp = 11,  // forces deep-water dispersion in X_DISPER when iq_disp==2
  kXnlMutWrtDisableFilt = 12,    // disables filtering (iq_filt=0) when iq_filt=1
  kXnlMutWrtBiasTailExp = 13,    // perturbs x_tail by +0.5 in Q_ADDTAIL
  kXnlMutFilnl3DropDiag = 14,    // drops Patankar negative-branch IMATDA update in FILNL3
};

// Serial single-thread lane adapter for host / single-thread execution (zero overhead).
struct SerialXnlLane {
  SWG_FN int32_t begin() const { return 0; }
  SWG_FN int32_t stride() const { return 1; }
  SWG_FN void barrier() const {}
};

// Direct flat (dir, sig) SWAN AC2 view functor (works identically on host & device without extended lambdas).
struct Ac2FlatView {
  const real* ptr = nullptr;
  int32_t mdc = 0;
  SWG_FN real operator()(int32_t id0, int32_t is0) const {
    return ptr[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is0];
  }
};

// Maximum MDIA components supported in stack/fixed-POD parameter pack (SWAN default MDIA = 6).
inline constexpr int32_t kMaxMdia = 16;

// Single DIA component table built by FAC4WW for a given PQUAD(1) = LAMBDA (swancom4.ftn:230-498).
struct Dia4Comp {
  int32_t idp = 0, idp1 = 0, idm = 0, idm1 = 0;
  int32_t isp = 0, isp1 = 0, ism = 0, ism1 = 0;
  int32_t islow = 0, ishgh = 0, isclw = 0, ischg = 0;
  int32_t idlow = 0, idhgh = 0;
  int32_t msc4mi = 0, msc4ma = 0, mdc4mi = 0, mdc4ma = 0;
  int32_t idpp = 0, idmm = 0, ispp = 0, ismm = 0;  // piecewise-constant counters for IQUAD=8 (SWSNL8)
  real awg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  real swg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  real snlc1 = real(0.0f);
  real dal1 = real(0.0f), dal2 = real(0.0f), dal3 = real(0.0f);
  real fachfr = real(0.0f);
  real cnl4_1 = real(0.0f);  // CNL4_1(IDIA) * (2*PI)^9 for SWSNL4
  real cnl4_2 = real(0.0f);  // CNL4_2(IDIA) * (2*PI)^9 for SWSNL4
  real pquad2 = real(3.0e7f);
  real snlcs1 = real(5.5f), snlcs2 = real(0.833f), snlcs3 = real(-1.25f);
  real pi = real(3.14159265358979323846f);
  real jacobi = real(6.28318530717958647692f);
  int32_t af11_offset = 0;  // start offset into flat af11_pool (length = msc4ma - msc4mi + 1)
  int32_t af11_len = 0;
  int32_t mutant = kXnlMutNone;
};

// Complete configuration mirroring SWAN 41.51 mod_xnl4v5.ftn90:q_setconfig + xnl_init.
struct XnlConfig {
  int32_t iquad = 1;       // 1 (=SWAN 51 deep), 2 (=SWAN 52 deep+WAM dscale), 3 (=SWAN 53 finite depth)
  int32_t iq_grid = 3;     // 1=sym sector, 2=non-sym sector, 3=full circle (SWAN default)
  int32_t iq_disp = 1;     // 1=deep, 2=finite depth
  int32_t iq_cple = 1;     // 1=Webb (deep), 2=Herterich-Hasselmann (finite depth)
  int32_t iq_geom = 0;     // 0=no geometric scaling (SWAN default)
  int32_t iq_dscale = 0;   // 0=off, 1=WAM/HH depth scaling (iquad==2)
  int32_t iq_filt = 1;     // 1=filtering on
  int32_t iq_compact = 1;  // 1=compact zero-zz points along locus
  int32_t iq_interp = 1;   // 1=bilinear, 2=nearest
  int32_t iq_locus = 2;    // 1=linear, 2=adaptive polar (default), 3=geometric
  int32_t iq_mod = 1;      // 1=modify locus spacing to equidistant
  int32_t iq_sym = 1;      // 1=symmetry reduction |k3-k1| < |k4-k1|
  int32_t iq_tail = 1;     // 1=parametric tail Q_ADDTAIL
  int32_t iq_search = 0;   // 0=exact stepped grid, 1=nearest-depth search
  int32_t iq_lump = 0;
  int32_t iq_gauleg = 0;
  int32_t iq_nsimp = 0;
  int32_t iq_qrule = 1;    // 1=trapezoid, 2=Simpson, 3=Gauss-Legendre
  int32_t id_facmax = 2;
  int32_t nlocus0 = 30;
  int32_t klocus = 30;
  int32_t mlocus = 39;     // int(1.3f * nlocus0)

  real qf_krat = real(2.5f);
  real qf_dmax = real(75.0f);
  real qf_frac = real(0.1f);
  real ff_tail = real(0.75f);
  real q_sector = real(120.0f);
  real q_dstep = real(0.1f);
  real q_mindepth = real(0.05f);  // DEPMIN (= trshdep)
  real q_maxdepth = real(2000.0f);
  real q_grav = real(9.81f);
  real qf_tail = real(-4.0f);     // -PWTAIL(1)
  real q_dird1 = real(0.0f);
  real q_dird2 = real(0.0f);

  // SWAN m_constants values (init_constants, m_constants.ftn90:28-50).
  real pi = real(3.1415927410125732421875f);  // exact FP32 PI = 3.1415927f (SWAN PI=3.1415927)
  real pih = real(0.0f);                      // 0.5 * PI
  real dera = real(0.0f);                     // PI / 180.
  real rade = real(0.0f);                     // 180. / PI
  real sqrtg = real(0.0f);                    // sqrt(GRAV)

  int32_t mutant = kXnlMutNone;
};

// L0314 DECISION: refuse Q_SEARCHGRID (iq_search != 0) & invalid iquad/iq_grid fail-closed at every
// callable entry. Upstream SWAN 41.51 mod_xnl4v5.ftn90:389,5947,7518 mutates cross-point module
// global q_scale and leaves it 0.0 in .bss on cold exact hits -> stays on embedded SWAN CPU path
// (AGENTS.md §3, design §4.6).
SWG_FN bool xnl_config_admissible(const XnlConfig& cfg) {
  return (cfg.iquad >= 1 && cfg.iquad <= 3) && (cfg.iq_grid >= 1 && cfg.iq_grid <= 3) && (cfg.iq_search == 0);
}

// Spectral grid arrays produced by Q_INIT for a specific (nkq, naq, depth).
// Flat raw pointers so the same POD struct works on both host and GPU.
struct XnlSpectralView {
  int32_t nkq = 0;
  int32_t naq = 0;
  int32_t mkq = 0;
  int32_t maq = 0;
  int32_t klocus = 0;
  int32_t iaref = 1;
  int32_t iaq1 = 1;
  int32_t iaq2 = 0;
  int32_t iag1 = 1;
  int32_t iag2 = 0;
  int32_t iamax = 0;
  int32_t ncirc = 0;

  real q_depth = real(2000.0f);
  real fqmin = real(0.0f);
  real fqmax = real(0.0f);
  real kqmin = real(0.0f);
  real kqmax = real(0.0f);
  real q_ffac = real(1.0f);
  real q_kfac = real(1.0f);
  real q_ang1 = real(0.0f);
  real q_ang2 = real(0.0f);
  real q_deltad = real(0.0f);
  real q_delta = real(0.0f);
  real qk_tail = real(-3.0f);
  real wk_max = real(0.0f);
  real sk_max = real(500.0f);

  const real* q_f = nullptr;     // [nkq]
  const real* q_df = nullptr;    // [nkq]
  const real* q_sig = nullptr;   // [nkq]
  const real* q_dsig = nullptr;  // [nkq]
  const real* q_k = nullptr;     // [nkq]
  const real* q_dk = nullptr;    // [nkq]
  const real* q_kpow = nullptr;  // [nkq]
  const real* q_cg = nullptr;    // [nkq]
  const real* q_xk = nullptr;    // [nkq + 1], indexed 0..nkq
  const real* q_sk = nullptr;    // [nkq + 1], indexed 0..nkq
  const real* q_a = nullptr;     // [naq]
  const real* q_ad = nullptr;    // [naq]
};

// Read-only precomputed interaction table for one depth grid (replaces quadXXXXX.bqf on host & GPU).
// Indexing matches Fortran 1-based (kmem, amem, iloc) mapped to 0-based flat layout:
//   nloc[(amem-1)*mkq + (kmem-1)]
//   arr[((iloc-1)*maq + (amem-1))*mkq + (kmem-1)]  -- or contiguous along iloc for coalesced GPU loads:
//   We store contiguous along iloc: slot = ((kmem-1)*maq + (amem-1)), elem = slot*klocus + (iloc-1)!
//   That gives 100% stride-1 cache-line locality along the inner iloc=1..nloc loop!
struct XnlTableView {
  int32_t mkq = 0;
  int32_t maq = 0;
  int32_t klocus = 0;
  int32_t bq_key = 99999;  // 99999 for deep, else quantized depth key jdep
  real s_depth = real(2000.0f);

  const int32_t* quad_nloc = nullptr;  // [mkq * maq]
  const int32_t* quad_ik2 = nullptr;   // [mkq * maq * klocus]
  const int32_t* quad_ia2 = nullptr;   // [mkq * maq * klocus]
  const int32_t* quad_ik4 = nullptr;   // [mkq * maq * klocus]
  const int32_t* quad_ia4 = nullptr;   // [mkq * maq * klocus]
  const real* quad_w1k2 = nullptr;     // [mkq * maq * klocus]
  const real* quad_w2k2 = nullptr;
  const real* quad_w3k2 = nullptr;
  const real* quad_w4k2 = nullptr;
  const real* quad_w1k4 = nullptr;
  const real* quad_w2k4 = nullptr;
  const real* quad_w3k4 = nullptr;
  const real* quad_w4k4 = nullptr;
  const real* quad_zz = nullptr;
  const real* quad_t2 = nullptr;
  const real* quad_t4 = nullptr;
};

// Pre-computed exact-order pair schedule for the zero-atomic 2-stage parallel GPU kernel:
//   Stage 1 evaluates Q_T13V4 in parallel across ALL n_pairs active (ik1, ia1, ik3, ia3) pairs.
//   Stage 2 reduces per spectral bin (ik, ia) in EXACT Fortran lexicographical order (ZERO atomics, 0 bit diffs!).
struct XnlPairScheduleView {
  int32_t n_pairs = 0;
  int32_t n_bins = 0;      // nkq * naq
  int32_t n_updates = 0;   // <= 2 * n_pairs

  // Per-pair metadata (1-based Fortran indices for direct provenance with mod_xnl4v5.ftn90).
  const int16_t* pair_ik1 = nullptr;  // [n_pairs]
  const int16_t* pair_ia1 = nullptr;  // [n_pairs]
  const int16_t* pair_ik3 = nullptr;  // [n_pairs]
  const int16_t* pair_ia3 = nullptr;  // [n_pairs]

  // CSR exact-order bin reduction table: bin b = (ia - 1) * nkq + (ik - 1) (matches Fortran (ik, ia) column-major).
  // Entries in [bin_offset[b], bin_offset[b+1]) are strictly ordered in Fortran (ik1, ia1, ik3, ia3) execution order.
  // Each encoded entry: pair_idx = (code >> 1), is_minus = (code & 1u) (0 => +t13*w3, 1 => -t13*w1).
  const int32_t* bin_offset = nullptr;     // [n_bins + 1]
  const uint32_t* bin_upd_code = nullptr;  // [n_updates]
};

// SWAN 41.51 swancom1.ftn:7672-7675 & 7705-7724: recompute predicate for IQUAD = 4 (MDIA) and IQUAD = 8 (SWSNL8).
SWG_FN bool dia48_should_recompute(int32_t iter, int32_t swpdir, int32_t ix, int32_t iy, int32_t mxc) {
  if (iter <= 0) return false;
  if (iter == 1) return true;
  if (swpdir == 1) return true;
  if (swpdir == 2 && ix == 1) return true;
  if (swpdir == 3 && iy == 1) return true;
  if (swpdir == 4 && ix == mxc && iy == 1) return true;
  return false;
}

// SWAN 41.51 swancom1.ftn:7739-7745: recompute predicate for IQUAD = 51, 52, 53 (XNL / WRT).
SWG_FN bool xnl_should_recompute(int32_t iter, int32_t swpdir, int32_t ix, int32_t iy, int32_t mxc, bool oned) {
  if (iter < 1) return false;
  if (swpdir == 1) return true;
  if (swpdir == 2 && ix == 1) return true;
  if (swpdir == 3 && iy == 1 && !oned) return true;
  if (swpdir == 4 && ix == mxc && iy == 1 && !oned) return true;
  return false;
}

// Exact Fortran MOD(a, b) with sign of a (C++17 standard truncating division matches Fortran MOD).
SWG_FN int32_t xnl_fortran_mod(int32_t a, int32_t b) { return a % b; }

// Exact SWAN 41.51 mod_xnl4v5.ftn90:2381-2404 quantized BQF depth key & stepped depth s_depth.
SWG_FN int32_t xnl_quantize_depth(int32_t iq_disp, real depth, real q_dstep, real q_maxdepth, real* s_depth_out) {
  using namespace swg::math::detail;
  if (iq_disp == 1) {
    if (s_depth_out) *s_depth_out = q_maxdepth;
    return 99999;
  }
  int32_t idep = static_cast<int32_t>(add_f(div_f(depth, q_dstep), real(0.5f)));
  if (idep < 1) idep = 1;
  int32_t jdep = idep * static_cast<int32_t>(mul_f(real(10.0f), q_dstep));
  if (jdep < 1) jdep = 1;
  if (jdep > 99999) jdep = 99999;
  if (s_depth_out) *s_depth_out = mul_f(static_cast<real>(idep), q_dstep);
  const int32_t max_key = static_cast<int32_t>(mul_f(q_maxdepth, real(10.0f)));
  return jdep < max_key ? jdep : max_key;
}

}  // namespace xnl
}  // namespace phys
}  // namespace swg
