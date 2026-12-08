// Vegetation dissipation SVEG (IVEG = 1 Suzuki et al. 2011 / Mendez & Losada 2004 multi-layer stem drag;
// IVEG = 2 Jacobsen et al. 2019 canopy Simpson integration), single-source point code.
// Provenance:
//   SWAN 41.51 swanpre1.ftn:2676-2736   VEGETATION command parsing (IVEG, LAYH, VEGDIL, VEGNSL, VEGDRL)
//   SWAN 41.51 swancom1.ftn:7363-7371   SOURCE     caller when IVEG > 0
//   SWAN 41.51 swancom2.ftn:799         SVEG       ALFU = 1., NIP = 20
//   SWAN 41.51 swancom2.ftn:844-932     SVEG       IVEG = 1 (KD > 10 exit, 3 depth regimes: submerged/emergent/partial)
//   SWAN 41.51 swancom2.ftn:933-1012    SVEG       IVEG = 2 (21-point Simpson canopy integration, KD < 20 vs deep)
//   SWAN 41.51 swancom2.ftn:1021-1034   SVEG       IMATDA += SVEGET(IS); DISSC1(:,:,5) += SVEGET(IS)
//
// Operation order matches serial SWAN 41.51 verbatim (left-to-right, no FMA contraction, strict expf/sinhf/coshf).
// Internal FP64 in bathy_sinhf/cosh_r is the math library's own precision (matching glibc 2.44 CORE-MATH to 0 ULP
// on CPU and CUDA, as in src/batch/batch_bathy.h:20).
// Single-source device subset (swg-kernels): raw pointers & PODs only, zero STL/alloc/stack-VLA.
#pragma once
#include <cstdint>

#include "batch/batch_bathy.h"
#include "core/fn.h"
#include "core/policy.h"
#include "math/bits.h"
#include "math/strict.h"

namespace swg {
namespace phys {

namespace veg_detail {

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

// Exact gfortran -O lowering of REAL**3: (x * x) * x.
SWG_FN real cube_r(real x) { return (x * x) * x; }

// Velocity-spectrum transfer factor FDD(IS) for Jacobsen (2019) at height ZH (swancom2.ftn:961-974).
SWG_FN real jacobsen_fdd(real sig, real kw, real dep, real zh, real zdh) {
  const real kd = kw * dep;
  if (kd < real(20.0f)) {
    const real kc = kw * zh;
    const real r = sig * cosh_r(kc) / sinh_r(kd);
    return r * r;
  }
  const real kz = kw * zdh;
  const real ekz = math::strict::expf(kz);
  const real r = sig * ekz;
  return r * r;
}

}  // namespace veg_detail

// Single vertical vegetation layer (LAYH, VEGDIL, VEGNSL, VEGDRL; swanpre1.ftn:2728-2731).
struct VegLayer {
  real layh = real(0.0f);    // layer height [m]
  real diam = real(0.0f);    // stem diameter b_v [m]
  real nstems = real(0.0f);  // stem density N_v [stems/m^2]
  real drag = real(0.0f);    // bulk drag coefficient C_D
};

// Vegetation configuration (POD view; zero heap allocation).
struct VegParams {
  int32_t iveg = 0;                 // 0 = off, 1 = Suzuki (2011), 2 = Jacobsen (2019)
  int32_t ilmax = 0;                // number of vertical layers (>= 1 when iveg > 0)
  const VegLayer* layers = nullptr; // [ilmax] bottom-to-top vertical layers
  bool varnpl = false;              // VARNPL: multiply by spatially varying NPLA2
  real grav = real(9.81f);          // GRAV
  real pi = real(3.14159265f);      // PI = 4.*ATAN(1.)
  real alfu = real(1.0f);           // ALFU (swancom2.ftn:799, default 1.0)
};

// Result of Suzuki (IVEG = 1) evaluation with regime witness for branch-coverage verification.
struct VegSuzukiResult {
  real sveg_fac = real(0.0f);  // SVEGET(1:MSC) = SVEG1 * SVEG2 (frequency-independent in IVEG = 1)
  int32_t regime = 0;          // 0 = KD > 10 exit (or invalid), 1 = submerged (dep > SLAYH),
                               // 2 = emergent bottom layer (dep < LAYH(1)), 3 = partial top layer
};

// Compute total canopy thickness SLAYH = SUM(LAYH(1:ILMAX)).
// SWAN 41.51 swancom2.ftn:846-849 SVEG.
SWG_FN real sveg_total_height(const VegParams& vp) {
  real slayh = real(0.0f);
  if (vp.layers == nullptr) return slayh;
  for (int32_t il = 0; il < vp.ilmax; ++il) {
    slayh = slayh + vp.layers[il].layh;
  }
  return slayh;
}

// Suzuki et al. (2011) / Mendez & Losada (2004) multi-layer stem drag factor (IVEG = 1).
// SWAN 41.51 swancom2.ftn:851-931 SVEG.
SWG_FN VegSuzukiResult sveg_suzuki_factor(const VegParams& vp, real dep, real kmespc, real smebrk, real etot,
                                          real npla2 = real(1.0f)) {
  VegSuzukiResult res;
  if (vp.ilmax <= 0 || vp.layers == nullptr) return res;

  const real kd = kmespc * dep;
  if (kd > real(10.0f)) {
    res.sveg_fac = real(0.0f);
    res.regime = 0;
    return res;
  }

  const real slayh = sveg_total_height(vp);
  const real c_denom = real(3.0f) * kmespc * veg_detail::cube_r(veg_detail::cosh_r(kd));
  real sveg1 = sqrt_r(real(2.0f) / vp.pi) * (vp.grav * vp.grav) * veg_detail::cube_r(kmespc / smebrk) * sqrt_r(etot) /
               c_denom;
  if (vp.varnpl) sveg1 = sveg1 * npla2;

  real kvegh = real(0.0f);
  real c_acc = real(0.0f);
  real d_acc = real(0.0f);
  real sveg2 = real(0.0f);

  if (dep > slayh) {
    res.regime = 1;
    for (int32_t il = 0; il < vp.ilmax; ++il) {
      kvegh = kvegh + kmespc * vp.layers[il].layh;
      const real sinhk = veg_detail::sinh_r(kvegh);
      const real a_prev = c_acc;
      const real b_prev = d_acc;
      c_acc = veg_detail::cube_r(sinhk);
      d_acc = real(3.0f) * sinhk;
      const real a = c_acc - a_prev;
      const real b = d_acc - b_prev;
      sveg2 = sveg2 + vp.layers[il].drag * vp.layers[il].diam * vp.layers[il].nstems * (a + b);
    }
  } else if (dep < vp.layers[0].layh) {
    res.regime = 2;
    const real sinhk = veg_detail::sinh_r(kd);
    const real a = veg_detail::cube_r(sinhk);
    const real b = real(3.0f) * sinhk;
    sveg2 = vp.layers[0].drag * vp.layers[0].diam * vp.layers[0].nstems * (a + b);
  } else {
    res.regime = 3;
    real slayh1 = real(0.0f);
    for (int32_t il = 0; il < vp.ilmax; ++il) {
      slayh1 = slayh1 + vp.layers[il].layh;
      if (dep <= slayh1) {
        real slayh2 = real(0.0f);
        for (int32_t ik = 0; ik < il; ++ik) {
          slayh2 = slayh2 + vp.layers[ik].layh;
        }
        const real layprt = dep - slayh2;
        for (int32_t ik = 0; ik < il; ++ik) {
          kvegh = kvegh + kmespc * vp.layers[ik].layh;
          const real sinhk = veg_detail::sinh_r(kvegh);
          const real a_prev = c_acc;
          const real b_prev = d_acc;
          c_acc = veg_detail::cube_r(sinhk);
          d_acc = real(3.0f) * sinhk;
          const real a = c_acc - a_prev;
          const real b = d_acc - b_prev;
          sveg2 = sveg2 + vp.layers[ik].drag * vp.layers[ik].diam * vp.layers[ik].nstems * (a + b);
        }
        kvegh = kvegh + kmespc * layprt;
        const real sinhk = veg_detail::sinh_r(kvegh);
        const real a_prev = c_acc;
        const real b_prev = d_acc;
        c_acc = veg_detail::cube_r(sinhk);
        d_acc = real(3.0f) * sinhk;
        const real a = c_acc - a_prev;
        const real b = d_acc - b_prev;
        sveg2 = sveg2 + vp.layers[il].drag * vp.layers[il].diam * vp.layers[il].nstems * (a + b);
        break;
      }
    }
  }

  res.sveg_fac = sveg1 * sveg2;
  return res;
}

// Jacobsen et al. (2019) frequency-dependent canopy dissipation via 21-point Simpson integration (IVEG = 2).
// SWAN 41.51 swancom2.ftn:933-1010 SVEG (NIP = 20, zero heap/stack-VLA allocation; optional fdd_scratch[isstop]).
template <class LayoutPolicy = DirFast>
SWG_FN void sveg_jacobsen_factors(const VegParams& vp, int32_t mdc, int32_t msc, int32_t isstop, real dep, real npla2,
                                  real ddir, real frintf, const real* spcsig, const real* kwave1, const real* ac2_pt,
                                  real* sveget_out, real* fdd_scratch = nullptr) {
  for (int32_t is = 0; is < msc; ++is) {
    sveget_out[is] = real(0.0f);
  }
  if (vp.ilmax <= 0 || vp.layers == nullptr || isstop <= 0) return;

  real sveg1 = sqrt_r(real(2.0f) / vp.pi) * (real(1.0f) / vp.grav) * veg_detail::cube_r(vp.alfu) * vp.layers[0].drag *
               vp.layers[0].diam * vp.layers[0].nstems;
  if (vp.varnpl) sveg1 = sveg1 * npla2;
  if (!(sveg1 != real(0.0f))) return;

  constexpr int32_t kNip = 20;  // SWAN 41.51 swancom2.ftn:799
  const real slayh = sveg_total_height(vp);
  const real h_eff = slayh < dep ? slayh : dep;
  const real dz = h_eff / static_cast<real>(kNip);

  for (int32_t ik = 0; ik <= kNip; ++ik) {
    const real zh = dz * static_cast<real>(ik);
    const real zdh = zh - dep;
    real mu = real(0.0f);

    for (int32_t is = 0; is < isstop; ++is) {
      const real sig = spcsig[is];
      const real fdd_is = veg_detail::jacobsen_fdd(sig, kwave1[is], dep, zh, zdh);
      if (fdd_scratch != nullptr) fdd_scratch[is] = fdd_is;
      const real sig2 = sig * sig;
      for (int32_t id = 0; id < mdc; ++id) {
        mu = mu + fdd_is * sig2 * ac2_pt[LayoutPolicy::off(id, is, mdc, msc)];
      }
    }

    mu = mu * ddir * frintf;
    real simpson_w = real(4.0f) / real(3.0f);
    if (ik == 0 || ik == kNip) {
      simpson_w = real(1.0f) / real(3.0f);
    } else if ((ik % 2) == 0) {
      simpson_w = real(2.0f) / real(3.0f);
    }
    const real sqrt_mu = sqrt_r(mu);

    for (int32_t is = 0; is < isstop; ++is) {
      const real fdd_is =
          (fdd_scratch != nullptr) ? fdd_scratch[is] : veg_detail::jacobsen_fdd(spcsig[is], kwave1[is], dep, zh, zdh);
      sveget_out[is] = sveget_out[is] + simpson_w * fdd_is * sqrt_mu;
    }
  }

  for (int32_t is = 0; is < isstop; ++is) {
    sveget_out[is] = sveg1 * sveget_out[is] * dz;
  }
}

// Single sector bin accumulation: IMATDA(ID,IS) += SVEGET(IS); DISSC1(ID,IS,5) += SVEGET(IS).
// SWAN 41.51 swancom2.ftn:1028-1030 SVEG.
SWG_FN void sveg_apply_bin(real sveget_is, real& imatda, real& dissc1_veg) {
  imatda = imatda + sveget_is;
  dissc1_veg = dissc1_veg + sveget_is;
}

// Apply SVEGET(0..isstop-1) across active sweep sector bins [idcmin_1b[is]..idcmax_1b[is]] (1-based Fortran bounds).
// SWAN 41.51 swancom2.ftn:1021-1033 SVEG.
template <class LayoutPolicy = DirFast>
SWG_FN void sveg_apply_sector(int32_t mdc, int32_t msc, int32_t isstop, const int32_t* idcmin_1b,
                              const int32_t* idcmax_1b, const real* sveget, real* imatda, real* dissc1_veg) {
  for (int32_t is = 0; is < isstop; ++is) {
    const real sv = sveget[is];
    const int32_t dmin = idcmin_1b[is];
    const int32_t dmax = idcmax_1b[is];
    for (int32_t iddum = dmin; iddum <= dmax; ++iddum) {
      const int32_t id0 = ((iddum - 1 + mdc) % mdc + mdc) % mdc;
      const int32_t off = LayoutPolicy::off(id0, is, mdc, msc);
      sveg_apply_bin(sv, imatda[off], dissc1_veg[off]);
    }
  }
}

}  // namespace phys
}  // namespace swg
