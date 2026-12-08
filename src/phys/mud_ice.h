// Fluid mud dissipation (IMUD = 1, Ng 2000: KSCIP2/NG + SMUD), sea-ice dissipation (IICE = 3..6:
// SICE R19/D15/M18/R21B), and wave-induced setup (LSETUP = 1: SETUPP radiation stresses, 1D Euler setup,
// 2D force gradients, SETUP2D contravariant Jacobian/RHS & inundation), single-source point/grid code.
// Provenance:
//   SWAN 41.51 swanser.ftn:694-725       KSCIP1   dispersion relation (K, CG, N, ND)
//   SWAN 41.51 swanser.ftn:859-895       KSCIP2   muddy wave number, CG, N, ND & DMW driver
//   SWAN 41.51 swanser.ftn:1000-1027     NG       Ng (2000) two-layer Stokes boundary-layer mud model
//   SWAN 41.51 swancom2.ftn:1325-1348    SMUD     mud dissipation IMATDA += 2*DMW*CGMUD, DISSC1(:,:,7)
//   SWAN 41.51 swancom2.ftn:1519-1580    SICE     sea-ice dissipation R19/D15/M18/R21B, DISSC1(:,:,8)
//   SWAN 41.51 swancom1.ftn:10217-10497  SETUPP   radiation stress, 1D setup, 2D forces, ref shift & inundation
//   SWAN 41.51 swancom1.ftn:10705-10855  SETUP2D  contravariant Jacobian JCTA & interior Poisson RHS
//
// Operation order matches serial SWAN 41.51 verbatim (left-to-right, no FMA contraction; R19/M18 pow chains
// match pinned gfortran -O disassembly of sice_ at cb92f..cba7e).
// Transcendentals match glibc 2.44 to 0 ULP on BOTH CPU and CUDA:
//   - sinf/powf: swg::math::strict::*
//   - sinhf:     swg::batch::bathy_sinhf (CORE-MATH correctly rounded, src/batch/batch_bathy.h)
//   - coshf:     CORE-MATH correctly rounded FP64 twin of bathy_sinhf
//   - cosf:      glibc 2.44 __cosf_fma reusing swg::math::strict::tables
// Internal FP64 in those math wrappers is the math library's own precision (as in src/math/strict.h and
// src/batch/batch_bathy.h:20). Single-source device subset (swg-kernels): raw pointers & PODs only, zero STL/alloc.
#pragma once
#include <cstdint>

#include "batch/batch_bathy.h"
#include "core/fn.h"
#include "core/policy.h"
#include "math/bits.h"
#include "math/strict.h"

namespace swg {
namespace phys {

namespace mud_ice_detail {

// Bit-exact glibc 2.44 __cosf_fma (Arm Optimized Routines s_cosf.c, verified at /lib64/libm.so.6+0x10a3b0).
SWG_FN real cos_r(real x) {
  using namespace swg::math::detail;
  const uint32_t ux = f32_to_u32(x);
  const uint32_t abstop = (ux >> 20) & 0x7ffu;

  if (abstop <= 0x3f3u) {
    if (abstop <= 0x397u) return real(1.0f);
    const double xd = static_cast<double>(x);
    const double x2 = mul_d(xd, xd);
    const double c0 = u64_to_f64(0x3ff0000000000000ULL);
    const double c1 = u64_to_f64(0xbfdffffffd0c621cULL);
    const double c2 = u64_to_f64(0x3fa55553e1068f19ULL);
    const double c3 = u64_to_f64(0xbf56c087e89a359dULL);
    const double c4 = u64_to_f64(0x3ef99343027bf8c3ULL);
    const double x4 = mul_d(x2, x2);
    const double x6 = mul_d(x4, x2);
    const double t0 = fma_d(c4, x2, c3);
    const double p0 = fma_d(c1, x2, c0);
    const double p1 = fma_d(c2, x4, p0);
    return d2f_rn(fma_d(t0, x6, p1));
  }

  double y = 0.0;
  uint32_t q = 0;
  uint32_t odd = 0;
  if (abstop <= 0x42eu) {
    const double xd = static_cast<double>(x);
    const double inv_pio2_24 = u64_to_f64(0x41645f306dc9c883ULL);
    const double pio2 = u64_to_f64(0x3ff921fb54442d18ULL);
    int32_t n = static_cast<int32_t>(mul_d(inv_pio2_24, xd));
    n = (n + 0x800000) >> 24;
    y = fma_d(-static_cast<double>(n), pio2, xd);
    q = static_cast<uint32_t>(n);
    odd = q & 1u;
  } else {
    if (abstop > 0x7f7u) return x86_invalid_nan_f(ux);
    const uint32_t shift = (ux >> 23) & 7u;
    const uint32_t mant = ((ux & 0x7fffffu) | 0x800000u) << shift;
    const uint32_t idx = (ux >> 26) & 15u;
    const uint32_t sgn = ux >> 31;
    const uint64_t r8 = static_cast<uint64_t>(mant);
    const uint64_t lo = static_cast<uint64_t>(math::strict::tables::inv_pio4(idx + 8u)) * r8;
    const uint32_t hi = math::strict::tables::inv_pio4(idx) * mant;
    const uint64_t mid = static_cast<uint64_t>(math::strict::tables::inv_pio4(idx + 4u)) * r8;
    const uint64_t prod = ((lo >> 32) | (static_cast<uint64_t>(hi) << 32)) + mid;
    const uint64_t r_round = prod + 0x2000000000000000ULL;
    const uint32_t n = static_cast<uint32_t>(r_round >> 62);
    const int64_t rem = static_cast<int64_t>(prod - (r_round & 0xc000000000000000ULL));
    y = mul_d(static_cast<double>(rem), u64_to_f64(0x3c1921fb54442d18ULL));
    q = n + sgn;
    odd = n & 1u;
  }

  const double y2 = mul_d(y, y);
  if (odd != 0u) {
    const double sy = mul_d(u64_to_f64(math::strict::tables::sinf_qsign(q & 3u)), y);
    const double s0 = u64_to_f64(0xbfc555545995a603ULL);
    const double s1 = u64_to_f64(0x3f81107605230bc4ULL);
    const double s2 = u64_to_f64(0xbf2994eb3774cf24ULL);
    const double t = fma_d(s2, y2, s1);
    const double y3 = mul_d(sy, y2);
    const double y5 = mul_d(y3, y2);
    const double r0 = fma_d(s0, y3, sy);
    return d2f_rn(fma_d(t, y5, r0));
  }
  const uint64_t flip = (q & 2u) ? 0x8000000000000000ULL : 0ULL;
  const double c0 = u64_to_f64(0x3ff0000000000000ULL ^ flip);
  const double c1 = u64_to_f64(0xbfdffffffd0c621cULL ^ flip);
  const double c2 = u64_to_f64(0x3fa55553e1068f19ULL ^ flip);
  const double c3 = u64_to_f64(0xbf56c087e89a359dULL ^ flip);
  const double c4 = u64_to_f64(0x3ef99343027bf8c3ULL ^ flip);
  const double y4 = mul_d(y2, y2);
  const double y6 = mul_d(y4, y2);
  const double t0 = fma_d(c4, y2, c3);
  const double p0 = fma_d(c1, y2, c0);
  const double p1 = fma_d(c2, y4, p0);
  return d2f_rn(fma_d(t0, y6, p1));
}

// Correctly rounded sinhf matching glibc 2.44 (0 ULP CPU == CUDA via swg::batch::bathy_sinhf).
SWG_FN real sinh_r(real x) {
  const uint32_t ux = math::detail::f32_to_u32(x);
  const uint32_t ax = ux & 0x7fffffffu;
  if (ax > 0x7f800000u) return math::detail::u32_to_f32(math::detail::quiet_nan_u32(ux));
  if (ax > 0x42b2d4fcu) return math::detail::u32_to_f32((ux & 0x80000000u) | 0x7f800000u);
  return swg::batch::bathy_sinhf(x);
}

// Correctly rounded coshf matching glibc 2.44 CORE-MATH (0 ULP CPU == CUDA, IEEE FP64 internal math precision).
SWG_FN real cosh_r(real x) {
  using namespace swg::math::detail;
  const uint32_t ux = f32_to_u32(x);
  const uint32_t ax = ux & 0x7fffffffu;
  if (ax > 0x7f800000u) return u32_to_f32(quiet_nan_u32(ux));
  if (ax == 0u) return real(1.0f);
  const double xd = static_cast<double>(u32_to_f32(ax));
  if (xd > 89.41598629223295) return u32_to_f32(0x7f800000u);
  if (xd < 1.0) {
    const double x2 = mul_d(xd, xd);
    double p = 1.0 / 1124000727777607680000.0;             // 1/22!
    p = add_d(mul_d(p, x2), 1.0 / 2432902008176640000.0);  // 1/20!
    p = add_d(mul_d(p, x2), 1.0 / 6402373705728000.0);     // 1/18!
    p = add_d(mul_d(p, x2), 1.0 / 20922789888000.0);       // 1/16!
    p = add_d(mul_d(p, x2), 1.0 / 87178291200.0);          // 1/14!
    p = add_d(mul_d(p, x2), 1.0 / 479001600.0);            // 1/12!
    p = add_d(mul_d(p, x2), 1.0 / 3628800.0);              // 1/10!
    p = add_d(mul_d(p, x2), 1.0 / 40320.0);                // 1/8!
    p = add_d(mul_d(p, x2), 1.0 / 720.0);                  // 1/6!
    p = add_d(mul_d(p, x2), 1.0 / 24.0);                   // 1/4!
    p = add_d(mul_d(p, x2), 0.5);                          // 1/2!
    const double c = mul_d(x2, p);
    const double s = add_d(1.0, c);
    const double lo = sub_d(c, sub_d(s, 1.0));
    float f = d2f_rn(s);
    const double fd = static_cast<double>(f);
    if (fd != s && lo != 0.0) {
      const uint32_t b = f32_to_u32(f);
      const uint32_t nb = (s > fd) ? (b + 1u) : (b - 1u);
      const float g = u32_to_f32(nb);
      const double mid = mul_d(0.5, add_d(fd, static_cast<double>(g)));
      if (s == mid && ((lo > 0.0) == (g > f))) f = g;
    }
    return f;
  }
  const double ln2_hi = 6.93147180369123816490e-01;
  const double ln2_lo = 1.90821492927058770002e-10;
  const double inv_ln2 = 1.44269504088896338700e+00;
  const int32_t k = static_cast<int32_t>(add_d(mul_d(xd, inv_ln2), 0.5));
  const double kd = static_cast<double>(k);
  const double r = sub_d(sub_d(xd, mul_d(kd, ln2_hi)), mul_d(kd, ln2_lo));
  double e = 1.0 / 1307674368000.0;
  e = add_d(mul_d(e, r), 1.0 / 87178291200.0);
  e = add_d(mul_d(e, r), 1.0 / 6227020800.0);
  e = add_d(mul_d(e, r), 1.0 / 479001600.0);
  e = add_d(mul_d(e, r), 1.0 / 39916800.0);
  e = add_d(mul_d(e, r), 1.0 / 3628800.0);
  e = add_d(mul_d(e, r), 1.0 / 362880.0);
  e = add_d(mul_d(e, r), 1.0 / 40320.0);
  e = add_d(mul_d(e, r), 1.0 / 5040.0);
  e = add_d(mul_d(e, r), 1.0 / 720.0);
  e = add_d(mul_d(e, r), 1.0 / 120.0);
  e = add_d(mul_d(e, r), 1.0 / 24.0);
  e = add_d(mul_d(e, r), 1.0 / 6.0);
  e = add_d(mul_d(e, r), 0.5);
  e = add_d(1.0, add_d(r, mul_d(r, mul_d(r, e))));
  double two_k = 1.0;
  for (int32_t i = 0; i < k; ++i) two_k = mul_d(two_k, 2.0);
  const double ex = mul_d(e, two_k);
  return d2f_rn(mul_d(0.5, add_d(ex, div_d(1.0, ex))));
}

}  // namespace mud_ice_detail

// ============================================================================
// 1. Standard Dispersion KSCIP1 (SWAN 41.51 swanser.ftn:694-725)
// ============================================================================

struct DispParams {
  real k = real(0.0f);
  real cg = real(0.0f);
  real n = real(0.5f);
  real nd = real(0.0f);
};

// Evaluate K, CG, N, ND for one frequency SIG at depth D.
// SWAN 41.51 swanser.ftn:694-725 KSCIP1.
SWG_FN DispParams kscip1_point(real sig, real d, real grav) {
  DispParams out;
  const real rootdg = sqrt_r(d / grav);
  const real wgd = rootdg * grav;
  const real snd = sig * rootdg;
  if (snd >= real(2.5f)) {
    out.k = sig * sig / grav;
    out.cg = real(0.5f) * grav / sig;
    out.n = real(0.5f);
    out.nd = real(0.0f);
  } else if (snd < real(1.0e-6f)) {
    out.k = snd / d;
    out.cg = wgd;
    out.n = real(1.0f);
    out.nd = real(0.0f);
  } else {
    const real snd2 = snd * snd;
    const real snd2_2 = snd2 * snd2;
    const real snd2_3 = snd2_2 * snd2;
    const real snd2_4 = snd2_2 * snd2_2;
    const real poly = real(1.0f) + real(0.666f) * snd2 + real(0.445f) * snd2_2 - real(0.105f) * snd2_3 +
                      real(0.272f) * snd2_4;
    const real c = sqrt_r(grav * d / (snd2 + real(1.0f) / poly));
    out.k = sig / c;
    const real knd = out.k * d;
    const real fac1 = real(2.0f) * knd / mud_ice_detail::sinh_r(real(2.0f) * knd);
    out.n = real(0.5f) * (real(1.0f) + fac1);
    out.cg = out.n * c;
    const real fac2_a = snd2 / knd;
    const real fac3 = real(2.0f) * fac2_a / (real(1.0f) + fac2_a * fac2_a);
    const real fac2_b = -out.k * (real(2.0f) * out.n - real(1.0f)) / (real(2.0f) * d * out.n);
    out.nd = fac1 * (real(0.5f) / d - out.k / fac3 + fac2_b * (real(0.5f) / out.k - d / fac3));
  }
  return out;
}

// ============================================================================
// 2. Fluid Mud: NG, KSCIP2, SMUD (IMUD = 1; Ng 2000)
// ============================================================================

// Defaults match swanmain.ftn:1457-1461: PMUD = {0., 1300., 0.0076, RHO, 1.3E-6}.
struct MudParams {
  int32_t imud = 0;                // IMUD: 0 = off, 1 = Ng (2000)
  real dm_const = real(0.0f);      // PMUD(1): constant fluid mud layer thickness [m]
  real rhom = real(1300.0f);       // PMUD(2): mud density [kg/m^3]
  real kinvism = real(0.0076f);    // PMUD(3): kinematic viscosity of mud [m^2/s]
  real rhow = real(1025.0f);       // PMUD(4): water density [kg/m^3]
  real kinvisw = real(1.3e-6f);    // PMUD(5): kinematic viscosity of water [m^2/s]
  real grav = real(9.81f);         // GRAV
};

struct MudDispResult {
  DispParams disp;
  real dmw = real(0.0f);       // spatial dissipation rate DMW (m^-1)
  bool muddy_active = false;   // true when K*D < 10 and DM > 1e-5
};

// Ng (2000) two-layer Stokes boundary-layer muddy wavenumber WKDR and dissipation rate DISS.
// SWAN 41.51 swanser.ftn:1000-1027 NG.
SWG_FN void ng_dispersion(real h_wdepth, real dtilde, real zeta, real sbltm, real gamma, real wk, real& wkdr_out,
                          real& diss_out) {
  const real dm = dtilde * sbltm;
  const real sh_dt = mud_ice_detail::sinh_r(dtilde);
  const real ch_dt = mud_ice_detail::cosh_r(dtilde);
  const real s_dt = math::strict::sinf(dtilde);
  const real c_dt = mud_ice_detail::cos_r(dtilde);

  const real gamma2 = gamma * gamma;
  const real zeta2 = zeta * zeta;
  const real ch2 = ch_dt * ch_dt;
  const real sh2 = sh_dt * sh_dt;
  const real c2 = c_dt * c_dt;
  const real s2 = s_dt * s_dt;
  const real gm1 = gamma - real(1.0f);
  const real one_m_g = real(1.0f) - gamma;

  // swanser.ftn:1003-1008
  const real b1 = gamma * (real(-2.0f) * gamma2 + real(2.0f) * gamma - real(1.0f) - zeta2) * sh_dt * ch_dt -
                  gamma2 * zeta * (ch2 + sh2) - (gm1 * gm1) * zeta * (ch2 * c2 + sh2 * s2) -
                  real(2.0f) * gamma * one_m_g * (zeta * ch_dt + gamma * sh_dt) * c_dt;

  // swanser.ftn:1010-1012: SIN(DTILDE)*COS(DTILDE) in first term!
  const real b2 = gamma * (real(-2.0f) * gamma2 + real(2.0f) * gamma - real(1.0f) + zeta2) * s_dt * c_dt -
                  real(2.0f) * gamma * one_m_g * (zeta * sh_dt + gamma * ch_dt) * s_dt;

  // swanser.ftn:1014-1015
  const real t3a = zeta * ch_dt + gamma * sh_dt;
  const real t3b = zeta * sh_dt + gamma * ch_dt;
  const real b3 = (t3a * t3a) * c2 + (t3b * t3b) * s2;

  const real br = wk * sbltm * (b1 - b2) / (real(2.0f) * b3) + gamma * wk * dm;
  const real brp = b1 / b3;
  const real bip = b2 / b3;

  const real kh = wk * h_wdepth;
  const real two_kh = real(2.0f) * kh;
  diss_out = -sbltm * (brp + bip) * (wk * wk) / (mud_ice_detail::sinh_r(two_kh) + two_kh);
  wkdr_out = wk - br * wk / (mud_ice_detail::sinh_r(kh) * mud_ice_detail::cosh_r(kh) + kh);
}

// Compute muddy dispersion (K, CG, N, ND) and dissipation rate DMW for one frequency bin.
// SWAN 41.51 swanser.ftn:859-895 KSCIP2.
SWG_FN MudDispResult kscip2_point(const MudParams& mp, real sig, real d, real dm, const DispParams& base_disp) {
  MudDispResult res;
  res.disp = base_disp;
  res.dmw = real(0.0f);
  res.muddy_active = false;

  const real zeta = sqrt_r(mp.kinvism / mp.kinvisw);
  const real gamma = mp.rhow / mp.rhom;
  real knd = base_disp.k * d;

  if (knd < real(10.0f) && dm > real(1.0e-5f)) {
    res.muddy_active = true;
    const real sbltm = sqrt_r(real(2.0f) * mp.kinvism / sig);
    const real dtilde = dm / sbltm;
    real kmud = real(0.0f);
    real diss = real(0.0f);
    ng_dispersion(d, dtilde, zeta, sbltm, gamma, base_disp.k, kmud, diss);

    res.disp.k = kmud;
    res.dmw = diss;

    knd = kmud * d;
    const real fac1 = (knd < real(35.0f)) ? (real(2.0f) * knd / mud_ice_detail::sinh_r(real(2.0f) * knd))
                                          : (real(2.0e-30f) * knd);
    res.disp.n = real(0.5f) * (real(1.0f) + fac1);
    const real c = sig / kmud;
    res.disp.cg = res.disp.n * c;
    const real fac2_a = sig * c / mp.grav;
    const real fac3 = real(2.0f) * fac2_a / (real(1.0f) + fac2_a * fac2_a);
    const real fac2_b = -kmud * (real(2.0f) * res.disp.n - real(1.0f)) / (real(2.0f) * d * res.disp.n);
    res.disp.nd = fac1 * (real(0.5f) / d - kmud / fac3 + fac2_b * (real(0.5f) / kmud - d / fac3));
  }
  return res;
}

// Mud dissipation rate SMUDWD = 2 * DMW * CGMUD when KMUD * DEP < 10 (else 0).
// SWAN 41.51 swancom2.ftn:1327-1331 SMUD.
SWG_FN real smud_factor(real kmud, real dep, real dmw, real cgmud) {
  if (kmud * dep < real(10.0f)) {
    return real(2.0f) * dmw * cgmud;
  }
  return real(0.0f);
}

// Single sector bin accumulation: IMATDA += SMUDWD; DISSC1(:,:,7) += SMUDWD.
// SWAN 41.51 swancom2.ftn:1339-1341 SMUD.
SWG_FN void smud_apply_bin(real smudwd, real& imatda, real& dissc1_mud) {
  imatda = imatda + smudwd;
  dissc1_mud = dissc1_mud + smudwd;
}

// Apply SMUD across active sweep sector bins [idcmin_1b[is]..idcmax_1b[is]] (1-based Fortran bounds).
// SWAN 41.51 swancom2.ftn:1325-1348 SMUD.
template <class LayoutPolicy = DirFast>
SWG_FN void smud_apply_sector(int32_t mdc, int32_t msc, int32_t isstop, real dep, const int32_t* idcmin_1b,
                              const int32_t* idcmax_1b, const real* kmud, const real* dmw, const real* cgmud,
                              real* imatda, real* dissc1_mud) {
  for (int32_t is = 0; is < isstop; ++is) {
    if (kmud[is] * dep < real(10.0f)) {
      const real smudwd = real(2.0f) * dmw[is] * cgmud[is];
      const int32_t dmin = idcmin_1b[is];
      const int32_t dmax = idcmax_1b[is];
      for (int32_t iddum = dmin; iddum <= dmax; ++iddum) {
        const int32_t id0 = ((iddum - 1 + mdc) % mdc + mdc) % mdc;
        const int32_t off = LayoutPolicy::off(id0, is, mdc, msc);
        smud_apply_bin(smudwd, imatda[off], dissc1_mud[off]);
      }
    }
  }
}

// ============================================================================
// 3. Sea Ice Dissipation: SICE (IICE = 3..6: R19, D15, M18, R21B)
// ============================================================================

enum class IceModel : int32_t {
  kOff = 0,
  kR19 = 3,   // IC4M2 / Rogers (2019): 6th-order polynomial in f
  kD15 = 4,   // Doble et al. (2015): Chf * hice * f^2.13
  kM18 = 5,   // Meylan et al. (2018): Chf * hice * f^3
  kR21B = 6   // Rogers et al. (2021): Chf * hice^(0.5*npf - 1) * f^npf
};

// Mirror of SWAN IICE and PSICE(1:8) (swanpre1.ftn:2609-2668, swancom2.ftn:1519-1538).
struct IceParams {
  int32_t iice = 0;
  real psice[8] = {real(0.0f), real(0.0f), real(0.0f), real(0.0f),
                   real(0.0f), real(0.0f), real(0.0f), real(0.0f)};
  real pi2 = real(6.283185307f);
};

// Spatial amplitude attenuation rate KI(IS) [m^-1] for one frequency bin.
// SWAN 41.51 swancom2.ftn:1519-1560 SICE; integer power chains match pinned sice_ disassembly (cb92f..cba7e).
SWG_FN real sice_ki(const IceParams& ip, real sig, real hiceloc) {
  const real freq = sig / ip.pi2;
  if (ip.iice == 3) {
    // R19 / IC4M2: exact gfortran -O powi chain (sice_+0x20d..0x276):
    // f2=f*f, f3=f*f2, f4=f2*f2, f5=f2*f3, f6=f3*f3; left-to-right sum from c0+c1*f.
    const real f2 = freq * freq;
    const real f3 = freq * f2;
    const real f4 = f2 * f2;
    const real f5 = f2 * f3;
    const real f6 = f3 * f3;
    real acc = ip.psice[1] + ip.psice[2] * freq;
    acc = acc + ip.psice[3] * f2;
    acc = acc + ip.psice[4] * f3;
    acc = acc + ip.psice[5] * f4;
    acc = acc + ip.psice[6] * f5;
    acc = acc + ip.psice[7] * f6;
    return acc;
  }
  if (ip.iice == 4) {
    // D15: (CHF * HICELOC) * FREQ**2.13 (sice_+0x30b..0x330)
    return (ip.psice[0] * hiceloc) * math::strict::powf(freq, real(2.13f));
  }
  if (ip.iice == 5) {
    // M18: (CHF * HICELOC) * ((FREQ * FREQ) * FREQ) (sice_+0x33c..0x35c)
    const real f3 = (freq * freq) * freq;
    return (ip.psice[0] * hiceloc) * f3;
  }
  if (ip.iice == 6) {
    // R21B: (CHF * HICELOC**NPH) * FREQ**NPF (sice_+0x2c5..0x2ff)
    const real npf = ip.psice[1];
    const real nph = real(0.5f) * npf - real(1.0f);
    return (ip.psice[0] * math::strict::powf(hiceloc, nph)) * math::strict::powf(freq, npf);
  }
  return real(0.0f);
}

// Temporal energy dissipation rate SICEWD = 2 * KI * CG * AICELOC when AICELOC > 0 (else 0).
// SWAN 41.51 swancom2.ftn:1542-1565 SICE.
SWG_FN real sice_factor(const IceParams& ip, real sig, real cg, real aiceloc, real hiceloc) {
  if (!(aiceloc > real(0.0f))) return real(0.0f);
  return real(2.0f) * sice_ki(ip, sig, hiceloc) * cg * aiceloc;
}

// Single sector bin accumulation: IMATDA += SICEWD; DISSC1(:,:,8) += SICEWD.
// SWAN 41.51 swancom2.ftn:1573-1575 SICE.
SWG_FN void sice_apply_bin(real sicewd, real& imatda, real& dissc1_ice) {
  imatda = imatda + sicewd;
  dissc1_ice = dissc1_ice + sicewd;
}

// Apply SICE across active sweep sector bins [idcmin_1b[is]..idcmax_1b[is]] (1-based Fortran bounds).
// SWAN 41.51 swancom2.ftn:1542-1579 SICE.
template <class LayoutPolicy = DirFast>
SWG_FN void sice_apply_sector(const IceParams& ip, int32_t mdc, int32_t msc, int32_t isstop, real aiceloc,
                              real hiceloc, const int32_t* idcmin_1b, const int32_t* idcmax_1b, const real* spcsig,
                              const real* cg1, real* imatda, real* dissc1_ice) {
  if (!(aiceloc > real(0.0f))) return;
  for (int32_t is = 0; is < isstop; ++is) {
    const real sicewd = real(2.0f) * sice_ki(ip, spcsig[is], hiceloc) * cg1[is] * aiceloc;
    const int32_t dmin = idcmin_1b[is];
    const int32_t dmax = idcmax_1b[is];
    for (int32_t iddum = dmin; iddum <= dmax; ++iddum) {
      const int32_t id0 = ((iddum - 1 + mdc) % mdc + mdc) % mdc;
      const int32_t off = LayoutPolicy::off(id0, is, mdc, msc);
      sice_apply_bin(sicewd, imatda[off], dissc1_ice[off]);
    }
  }
}

// ============================================================================
// 4. Wave-Induced Setup Helpers: SETUPP & SETUP2D (LSETUP = 1)
// ============================================================================

struct RadStress {
  real rsxx = real(0.0f);
  real rsxy = real(0.0f);
  real rsyy = real(0.0f);
};

struct WaveForce {
  real wfrcx = real(0.0f);
  real wfrcy = real(0.0f);
};

struct Setup2DJcta {
  real j11_1 = real(0.0f);
  real j11_2 = real(0.0f);
  real j21_1 = real(0.0f);
  real j21_2 = real(0.0f);
  real j12_1 = real(0.0f);
  real j12_2 = real(0.0f);
  real j22_1 = real(0.0f);
  real j22_2 = real(0.0f);
};

// Compute normalized radiation-stress components (RSXX, RSXY, RSYY) at one wet grid point.
// SWAN 41.51 swancom1.ftn:10232-10268 SETUPP.
template <class LayoutPolicy = DirFast>
SWG_FN RadStress setup_rad_stress_point(int32_t mdc, int32_t msc, real dep, real grav, real ddir, real frintf,
                                        bool oned, real cospc, real sinpc, const real* spcsig, const real* coscos,
                                        const real* sincos, const real* sinsin, const real* ac2_pt) {
  RadStress out;
  real rsxx = real(0.0f);
  real rsxy = real(0.0f);
  real rsyy = real(0.0f);

  for (int32_t is = 0; is < msc; ++is) {
    const real sig = spcsig[is];
    const DispParams dp = kscip1_point(sig, dep, grav);
    const real ck = dp.cg * dp.k;
    const real half_sig = sig / real(2.0f);
    for (int32_t id = 0; id < mdc; ++id) {
      const real eloc = sig * ac2_pt[LayoutPolicy::off(id, is, mdc, msc)];
      rsxx = rsxx + (ck * coscos[id] + ck - half_sig) * eloc;
      rsxy = rsxy + ck * sincos[id] * eloc;
      rsyy = rsyy + (ck * sinsin[id] + ck - half_sig) * eloc;
    }
  }

  if (oned) {
    out.rsxx = ddir * frintf * ((cospc * rsxx + sinpc * rsxy) * cospc + (cospc * rsxy + sinpc * rsyy) * sinpc);
    out.rsxy = real(0.0f);
    out.rsyy = real(0.0f);
  } else {
    out.rsxx = rsxx * ddir * frintf;
    out.rsxy = rsxy * ddir * frintf;
    out.rsyy = rsyy * ddir * frintf;
  }
  return out;
}

// 1D forward Euler setup integration along one computational row iy (0-based).
// SWAN 41.51 swancom1.ftn:10278-10298 SETUPP.
SWG_FN void setup_1d_euler_line(int32_t mxc, int32_t iy, real depmin, const int32_t* kgrpnt, const real* dep2,
                                const real* sxx, real* setup2) {
  if (mxc <= 0) return;
  const int32_t k0 = kgrpnt[iy * mxc + 0];
  setup2[k0 - 1] = real(0.0f);
  for (int32_t ix = 0; ix < mxc - 1; ++ix) {
    const int32_t indx = kgrpnt[iy * mxc + ix];
    const int32_t indxr = kgrpnt[iy * mxc + (ix + 1)];
    const real dp1 = dep2[indx - 1];
    const real dp2 = dep2[indxr - 1];
    if (indx > 1 && dp1 > depmin && indxr > 1 && dp2 > depmin) {
      const real eta1 = setup2[indx - 1];
      const real sxx1 = sxx[indx - 1];
      const real sxx2 = sxx[indxr - 1];
      setup2[indxr - 1] = eta1 + (sxx1 - sxx2) / (real(0.5f) * (dp2 + dp1));
    } else {
      setup2[indxr - 1] = real(0.0f);
    }
  }
}

// 2D wave-induced force gradients (WFRCX, WFRCY) from radiation stress at cell (ix, iy) (0-based).
// SWAN 41.51 swancom1.ftn:10304-10400 SETUPP (strictly 2D: mxc >= 2 && myc >= 2; degenerate grids are counted).
SWG_FN WaveForce setup_2d_force_point(int32_t mxc, int32_t myc, int32_t ix, int32_t iy, real depmin,
                                      const int32_t* kgrpnt, const real* dep2, const real* xcgrid, const real* ycgrid,
                                      const real* rsxx, const real* rsxy, const real* rsyy,
                                      int32_t* degen_grid_cnt = nullptr) {
  WaveForce wf;
  if (mxc < 2 || myc < 2) {
    if (degen_grid_cnt != nullptr) *degen_grid_cnt = *degen_grid_cnt + 1;
    return wf;
  }
  const int32_t indx = kgrpnt[iy * mxc + ix];
  if (indx <= 1 || !(dep2[indx - 1] > depmin)) return wf;

  int32_t ixlo = (ix == 0) ? 0 : ((ix == mxc - 1) ? (mxc - 2) : (ix - 1));
  int32_t ixup = (ix == 0) ? 1 : ((ix == mxc - 1) ? (mxc - 1) : (ix + 1));
  if (dep2[kgrpnt[iy * mxc + ixlo] - 1] <= depmin) ixlo = ix;
  if (dep2[kgrpnt[iy * mxc + ixup] - 1] <= depmin) ixup = ix;
  const int32_t indxl = kgrpnt[iy * mxc + ixlo];
  const int32_t indxr = kgrpnt[iy * mxc + ixup];
  const real rrdi = (ixlo == ixup) ? real(1.0e-20f) : (real(1.0f) / static_cast<real>(ixup - ixlo));

  int32_t iylo = (iy == 0) ? 0 : ((iy == myc - 1) ? (myc - 2) : (iy - 1));
  int32_t iyup = (iy == 0) ? 1 : ((iy == myc - 1) ? (myc - 1) : (iy + 1));
  if (dep2[kgrpnt[iylo * mxc + ix] - 1] <= depmin) iylo = iy;
  if (dep2[kgrpnt[iyup * mxc + ix] - 1] <= depmin) iyup = iy;
  const int32_t indxb = kgrpnt[iylo * mxc + ix];
  const int32_t indxu = kgrpnt[iyup * mxc + ix];
  const real rrdj = (iylo == iyup) ? real(1.0e-20f) : (real(1.0f) / static_cast<real>(iyup - iylo));

  const real dxi = rrdi * (xcgrid[iy * mxc + ixup] - xcgrid[iy * mxc + ixlo]);
  const real dyi = rrdi * (ycgrid[iy * mxc + ixup] - ycgrid[iy * mxc + ixlo]);
  const real dxj = rrdj * (xcgrid[iyup * mxc + ix] - xcgrid[iylo * mxc + ix]);
  const real dyj = rrdj * (ycgrid[iyup * mxc + ix] - ycgrid[iylo * mxc + ix]);

  const real rsxxi = rrdi * (rsxx[indxr - 1] - rsxx[indxl - 1]);
  const real rsxxj = rrdj * (rsxx[indxu - 1] - rsxx[indxb - 1]);
  const real rsxyi = rrdi * (rsxy[indxr - 1] - rsxy[indxl - 1]);
  const real rsxyj = rrdj * (rsxy[indxu - 1] - rsxy[indxb - 1]);
  const real rsyyi = rrdi * (rsyy[indxr - 1] - rsyy[indxl - 1]);
  const real rsyyj = rrdj * (rsyy[indxu - 1] - rsyy[indxb - 1]);

  real dix = real(0.0f);
  real diy = real(0.0f);
  real djx = real(0.0f);
  real djy = real(0.0f);
  if (ixlo == ixup && iylo == iyup) {
    dix = real(0.0f);
    diy = real(0.0f);
    djx = real(0.0f);
    djy = real(0.0f);
  } else if (ixlo == ixup) {
    const real ds2 = dxj * dxj + dyj * dyj;
    djx = dxj / ds2;
    djy = dyj / ds2;
  } else if (iylo == iyup) {
    const real ds2 = dxi * dxi + dyi * dyi;
    dix = dxi / ds2;
    diy = dyi / ds2;
  } else {
    const real ddet = dxi * dyj - dxj * dyi;
    dix = dyj / ddet;
    diy = -dxj / ddet;
    djx = -dyi / ddet;
    djy = dxi / ddet;
  }

  wf.wfrcx = -(rsxxi * dix + rsxxj * djx + rsxyi * diy + rsxyj * djy);
  wf.wfrcy = -(rsxyi * dix + rsxyj * djx + rsyyi * diy + rsyyj * djy);
  return wf;
}

// Compute contravariant base vectors times Jacobian JCTA at cell (ix, iy) (0-based) for SETUP2D.
// SWAN 41.51 swancom1.ftn:10705-10812 SETUP2D (strictly 2D: mxc >= 2 && myc >= 2; degenerate grids are counted).
SWG_FN Setup2DJcta setup_2d_jcta_point(int32_t mxc, int32_t myc, int32_t ix, int32_t iy, const real* xcgrid,
                                       const real* ycgrid, int32_t* degen_grid_cnt = nullptr) {
  Setup2DJcta j;
  if (mxc < 2 || myc < 2) {
    if (degen_grid_cnt != nullptr) *degen_grid_cnt = *degen_grid_cnt + 1;
    return j;
  }
  if (ix < mxc - 1) {
    if (iy == 0) {
      j.j11_1 = real(0.5f) * (ycgrid[1 * mxc + (ix + 1)] + ycgrid[1 * mxc + ix] - ycgrid[0 * mxc + (ix + 1)] -
                              ycgrid[0 * mxc + ix]);
      j.j11_2 = real(0.5f) * (xcgrid[0 * mxc + (ix + 1)] + xcgrid[0 * mxc + ix] - xcgrid[1 * mxc + (ix + 1)] -
                              xcgrid[1 * mxc + ix]);
    } else if (iy == myc - 1) {
      j.j11_1 = real(0.5f) * (ycgrid[(myc - 1) * mxc + (ix + 1)] + ycgrid[(myc - 1) * mxc + ix] -
                              ycgrid[(myc - 2) * mxc + (ix + 1)] - ycgrid[(myc - 2) * mxc + ix]);
      j.j11_2 = real(0.5f) * (xcgrid[(myc - 2) * mxc + (ix + 1)] + xcgrid[(myc - 2) * mxc + ix] -
                              xcgrid[(myc - 1) * mxc + (ix + 1)] - xcgrid[(myc - 1) * mxc + ix]);
    } else {
      j.j11_1 = real(0.25f) * (ycgrid[(iy + 1) * mxc + (ix + 1)] + ycgrid[(iy + 1) * mxc + ix] -
                               ycgrid[(iy - 1) * mxc + (ix + 1)] - ycgrid[(iy - 1) * mxc + ix]);
      j.j11_2 = real(0.25f) * (xcgrid[(iy - 1) * mxc + (ix + 1)] + xcgrid[(iy - 1) * mxc + ix] -
                               xcgrid[(iy + 1) * mxc + (ix + 1)] - xcgrid[(iy + 1) * mxc + ix]);
    }
    j.j12_1 = ycgrid[iy * mxc + ix] - ycgrid[iy * mxc + (ix + 1)];
    j.j12_2 = xcgrid[iy * mxc + (ix + 1)] - xcgrid[iy * mxc + ix];
  }
  if (iy < myc - 1) {
    j.j21_1 = ycgrid[(iy + 1) * mxc + ix] - ycgrid[iy * mxc + ix];
    j.j21_2 = xcgrid[iy * mxc + ix] - xcgrid[(iy + 1) * mxc + ix];
    if (ix == 0) {
      j.j22_1 = real(0.5f) * (ycgrid[(iy + 1) * mxc + 0] + ycgrid[iy * mxc + 0] - ycgrid[(iy + 1) * mxc + 1] -
                              ycgrid[iy * mxc + 1]);
      j.j22_2 = real(0.5f) * (xcgrid[(iy + 1) * mxc + 1] + xcgrid[iy * mxc + 1] - xcgrid[(iy + 1) * mxc + 0] -
                              xcgrid[iy * mxc + 0]);
    } else if (ix == mxc - 1) {
      j.j22_1 = real(0.5f) * (ycgrid[(iy + 1) * mxc + (mxc - 2)] + ycgrid[iy * mxc + (mxc - 2)] -
                              ycgrid[(iy + 1) * mxc + (mxc - 1)] - ycgrid[iy * mxc + (mxc - 1)]);
      j.j22_2 = real(0.5f) * (xcgrid[(iy + 1) * mxc + (mxc - 1)] + xcgrid[iy * mxc + (mxc - 1)] -
                              xcgrid[(iy + 1) * mxc + (mxc - 2)] - xcgrid[iy * mxc + (mxc - 2)]);
    } else {
      j.j22_1 = real(0.25f) * (ycgrid[(iy + 1) * mxc + (ix - 1)] + ycgrid[iy * mxc + (ix - 1)] -
                               ycgrid[(iy + 1) * mxc + (ix + 1)] - ycgrid[iy * mxc + (ix + 1)]);
      j.j22_2 = real(0.25f) * (xcgrid[(iy + 1) * mxc + (ix + 1)] + xcgrid[iy * mxc + (ix + 1)] -
                               xcgrid[(iy + 1) * mxc + (ix - 1)] - xcgrid[iy * mxc + (ix - 1)]);
    }
  }
  return j;
}

// Compute interior Poisson RHS flux divergence at cell (ix, iy) (1 <= ix <= mxc-2, 1 <= iy <= myc-2).
// SWAN 41.51 swancom1.ftn:10817-10855 SETUP2D.
SWG_FN real setup_2d_rhs_interior_point(int32_t mxc, int32_t ix, int32_t iy, real depmin, const int32_t* kgrpnt,
                                        const real* dep2, const Setup2DJcta* jcta_arr, const real* wfrcx,
                                        const real* wfrcy) {
  const int32_t indx = kgrpnt[iy * mxc + ix];
  if (indx <= 1 || !(dep2[indx - 1] > depmin)) return real(0.0f);

  const int32_t indxl = kgrpnt[iy * mxc + (ix - 1)];
  const int32_t indxr = kgrpnt[iy * mxc + (ix + 1)];
  const int32_t indxb = kgrpnt[(iy - 1) * mxc + ix];
  const int32_t indxu = kgrpnt[(iy + 1) * mxc + ix];

  real rhs = real(0.0f);
  const int32_t c0 = indx - 1;
  if (indxr > 1 && dep2[indxr - 1] > depmin) {
    const int32_t r0 = indxr - 1;
    rhs = rhs - real(0.5f) * jcta_arr[c0].j11_1 * (wfrcx[c0] + wfrcx[r0]) -
          real(0.5f) * jcta_arr[c0].j11_2 * (wfrcy[c0] + wfrcy[r0]);
  }
  if (indxl > 1 && dep2[indxl - 1] > depmin) {
    const int32_t l0 = indxl - 1;
    rhs = rhs + real(0.5f) * jcta_arr[l0].j11_1 * (wfrcx[l0] + wfrcx[c0]) +
          real(0.5f) * jcta_arr[l0].j11_2 * (wfrcy[l0] + wfrcy[c0]);
  }
  if (indxu > 1 && dep2[indxu - 1] > depmin) {
    const int32_t u0 = indxu - 1;
    rhs = rhs - real(0.5f) * jcta_arr[c0].j22_1 * (wfrcx[c0] + wfrcx[u0]) -
          real(0.5f) * jcta_arr[c0].j22_2 * (wfrcy[c0] + wfrcy[u0]);
  }
  if (indxb > 1 && dep2[indxb - 1] > depmin) {
    const int32_t b0 = indxb - 1;
    rhs = rhs + real(0.5f) * jcta_arr[b0].j22_1 * (wfrcx[b0] + wfrcx[c0]) +
          real(0.5f) * jcta_arr[b0].j22_2 * (wfrcy[b0] + wfrcy[c0]);
  }
  return rhs;
}

// Shift setup so deepest wet point idxmax_1b equals supcor_p2 = PSETUP(2).
// SWAN 41.51 swancom1.ftn:10410-10434 SETUPP.
SWG_FN void setup_apply_ref_shift(int32_t mcgrd, int32_t idxmax_1b, real supcor_p2, real depmin, const real* dep2,
                                  real* setup2) {
  if (idxmax_1b <= 1 || idxmax_1b > mcgrd) return;
  const real s_upcor = setup2[idxmax_1b - 1] - supcor_p2;
  for (int32_t idx0 = 1; idx0 < mcgrd; ++idx0) {
    if (dep2[idx0] > depmin) {
      setup2[idx0] = setup2[idx0] - s_upcor;
    }
  }
}

// Add computed setup to saved bathymetry depth and check 4-neighbor dry-point inundation.
// SWAN 41.51 swancom1.ftn:10438-10496 SETUPP.
SWG_FN void setup_update_depth_and_inundate(int32_t mxc, int32_t myc, real depmin, const int32_t* kgrpnt,
                                            const real* depsav, real* setup2, real* dep2) {
  for (int32_t iy = 0; iy < myc; ++iy) {
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const int32_t indx = kgrpnt[iy * mxc + ix];
      if (indx > 1) {
        dep2[indx - 1] = depsav[indx - 1] + setup2[indx - 1];
      }
    }
  }
  for (int32_t iy = 0; iy < myc; ++iy) {
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const int32_t indx = kgrpnt[iy * mxc + ix];
      if (indx > 1 && dep2[indx - 1] <= depmin) {
        for (int32_t link = 1; link <= 4; ++link) {
          int32_t indxl = 0;
          if (link == 1 && ix > 0) {
            indxl = kgrpnt[iy * mxc + (ix - 1)];
          } else if (link == 2 && iy > 0) {
            indxl = kgrpnt[(iy - 1) * mxc + ix];
          } else if (link == 3 && ix + 1 < mxc) {
            indxl = kgrpnt[iy * mxc + (ix + 1)];
          } else if (link == 4 && iy + 1 < myc) {
            indxl = kgrpnt[(iy + 1) * mxc + ix];
          }
          if (indxl > 1) {
            if (depsav[indx - 1] + setup2[indxl - 1] > depmin) {
              setup2[indx - 1] = setup2[indxl - 1];
              dep2[indx - 1] = depsav[indx - 1] + setup2[indxl - 1];
            }
          }
        }
      }
    }
  }
}

}  // namespace phys
}  // namespace swg
