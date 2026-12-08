// Complete SWAN 41.51 ST6 physics package (Rogers et al. 2012, Babanin, Young, Tsagareli, Ardhuin, Zieger)
// — standalone single-source CPU / CUDA header.
// Covers:
//   - SWIND0_NRL     : NRL stress-limited linear wind growth (AGROW, >1 Hz rolloff + 1% tau_ufric cap)
//   - SWIND_DBYB     : IWIND = 8 Donelan-Babanin-Young-Banner exponential input + CALC_LFACTOR / CALC_TAU_TOTAL
//                      stress constraint (VECTOR_TAU & scalar, TRUE_U10 & U10Proxy) + ZIEGER negative wind input
//   - FILSIN         : per-sweep IMATRA/GENC0 fill from MEMSINB with (ANYWND || ZIEGER) & AICELOC sea-ice factor
//   - SWCAP8/CALC_SDS: IWCAP = 8 ST6 inherent (T1) + cumulative (T2) whitecapping (UPWARDS & concave-down)
//   - SSWELL_ROGERS  : Rogers et al. (2012) turbulent/viscous swell dissipation (Re_crit = 2e5)
//   - SSWELL_ARDHUIN : Ardhuin et al. (2010) wind-angle-dependent swell dissipation
//   - SSWELL_ZIEGER  : Zieger et al. (2015) / Babanin (2011) steepness-based swell dissipation
//
// Provenance:
//   SWAN 41.51 SdsBabanin.ftn90:7-310     CALC_SDS       (T1 inherent, T2 cumulative, UPWARDS/DOWN)
//   SWAN 41.51 SdsBabanin.ftn90:313-767   SWIND_DBYB     (ANAR, SQRTBN, S_IN, ZIEGER neg input, MEMSINB)
//   SWAN 41.51 SdsBabanin.ftn90:769-1378  CALC_LFACTOR / CALC_TAU_TOTAL (10 Hz tail, tau_visc, REDUC solver, ZE)
//   SWAN 41.51 SdsBabanin.ftn90:1382-1582 SWIND0_NRL     (linear growth >1 Hz & 1% tau cap -> MEMSINA)
//   SWAN 41.51 SdsBabanin.ftn90:1584-1722 FILSIN         (sweep IMATRA/GENC0 fill + AICELOC)
//   SWAN 41.51 SdsBabanin.ftn90:1725-2217 SSWELL_{ROGERS,ARDHUIN,ZIEGER}
//   SWAN 41.51 SdsBabanin.ftn90:2221-2270 INTEGRATE      (trapezoidal rule)
//   SWAN 41.51 swancom2.ftn:2693-2909     SWCAP8         (IWCAP = 8 whitecapping driver)
//   SWAN 41.51 swancom1.ftn:7482-7542     SOURCE         (SWIND_DBYB/FILSIN/SWCAP8/SSWELL dispatch)
//
// Zero dynamic allocation, zero STL, zero exceptions, zero virtuals, zero static locals, zero bare double.
// Compile-time mutant isolation: template<bool kMutants = false> compiles ALL mutant arms out when false.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/math.h"
#include "math/strict.h"

namespace swg {
namespace phys {

enum St6Event : uint32_t {
  kSt6EvSwind0NrlRan = 1u << 0,
  kSt6EvSwind0NrlTauCap = 1u << 1,   // Method 2: linear stress exceeded 1% of rho_a * u*^2
  kSt6EvDbybRan = 1u << 2,
  kSt6EvLfactorNoReduc = 1u << 3,    // tau_total < tau_total_max || tau_total < 1e-10 -> LFACTOR = 1
  kSt6EvLfactorSolved = 1u << 4,     // iterative REDUC converged within 5e-4
  kSt6EvLfactorUnconv = 1u << 5,     // 50 iters hit without 5e-4 convergence
  kSt6EvNegWindRan = 1u << 6,        // ZIEGER negative wind input active
  kSt6EvFilsinRan = 1u << 7,
  kSt6EvIceScaled = 1u << 8,
  kSt6EvSwcap8ZeroGuard = 1u << 9,
  kSt6EvSwcap8Ran = 1u << 10,
  kSt6EvSwellRogersTurb = 1u << 11,
  kSt6EvSwellRogersVisc = 1u << 12,
  kSt6EvSwellArdhuinTurb = 1u << 13,
  kSt6EvSwellArdhuinVisc = 1u << 14,
  kSt6EvSwellZiegerRan = 1u << 15,
  kSt6EvLfactorNanTau = 1u << 16,    // CALC_TAU_TOTAL / CALC_LFACTOR non-finite tau_total -> fail closed (STOP)
  kSt6EvZeDomainErr = 1u << 17,      // 1 - TAU_wav/TAU_total <= 0 in ZE (flagged without masking)
};

enum St6Mutant : int32_t {
  kSt6MutNone = 0,
  kSt6MutDbybGdonel = 1,      // perturbs 2.8 -> 2.85 in SWIND_DBYB GDONEL
  kSt6MutNegWindDrop = 2,     // drops ZIEGER negative wind input
  kSt6MutLfactorSkip = 3,     // forces LFACTOR = 1.0 even when stress exceeds tau_total_max
  kSt6MutSwcap8DropT2 = 4,    // drops cumulative T2 breaking term in CALC_SDS
  kSt6MutSwellRogersFe = 5,   // perturbs FESWELL in SSWELL_ROGERS
  kSt6MutSwellArdhuinS2 = 6,  // perturbs s2 in SSWELL_ARDHUIN
  kSt6MutSwellZiegerB1 = 7,   // perturbs B1Z in SSWELL_ZIEGER
};

enum St6SwellModel : int32_t {
  kSt6SwellNone = 0,
  kSt6SwellRogers = 1,
  kSt6SwellArdhuin = 2,
  kSt6SwellZieger = 3,
};

// ST6 configuration constants (defaults from SWAN 41.51 swanmain.ftn:1638-1650, swanpre1.ftn:2996-3134).
struct St6Const {
  real pi = real(3.14159265358979323846f);
  real grav = real(9.81f);
  real ddir = real(0.0f);
  real frintf = real(0.0f);
  real rhoa = real(1.28f);       // PWIND(16)
  real rhow = real(1025.0f);     // PWIND(17)
  real rhoaw = real(1.28f / 1025.0f);  // PWIND(9)
  real pwind31 = real(0.0015f);  // AGROW linear growth constant
  real wndscl = real(32.0f);     // WNDSCL (SWAN 41.51 default 32., swanmain.ftn:1646)
  real icewind = real(0.0f);
  // ST6 breaking (CALC_SDS)
  real a1sds = real(2.8e-6f);
  real a2sds = real(3.5e-5f);
  real p1sds = real(4.0f);
  real p2sds = real(4.0f);
  bool upwards = true;           // UP (true) vs DOWN (false)
  // ST6 wind stress & negative wind input
  bool vector_tau = true;        // VECTAU (true) vs SCATAU (false)
  bool true_u10 = false;         // TRUE10 (true) vs U10Proxy = WNDSCL * UFRIC (false)
  bool zieger = false;           // ZIEGER negative wind input + Zieger swell
  real rdcoef = real(0.04f);     // NEGATINP reduction coeff (0.04 Zieger / 0.4 Donelan)
  // Swell dissipation parameters
  int32_t swell_model = kSt6SwellArdhuin;
  real cdsv = real(1.2f);        // viscous swell coefficient
  real feswell = real(0.004f);   // Rogers turbulent swell coefficient
  real b1z = real(0.00025f);     // Zieger (2015) swell parameter
  int32_t mutant = kSt6MutNone;
};

// Scratch size (in reals) needed by st6_swind_dbyb:
//   sqrtbn[msc] + rdfsin[msc+100] + sigma_l[msc+100] + cinv_l[msc+100] + df_l[msc+100]
SWG_FN int64_t st6_dbyb_scratch_reals(int32_t msc) {
  return static_cast<int64_t>(msc) + 4 * static_cast<int64_t>(msc + 100);
}

// Scratch size (in reals) needed by st6_swcap8: edens[msc] + freq[msc] + ndedens[msc] + wcap[msc]
SWG_FN int64_t st6_swcap8_scratch_reals(int32_t msc) {
  return 4 * static_cast<int64_t>(msc);
}

namespace detail {

SWG_FN real st6_abs(real x) {
  return math::detail::u32_to_f32(math::detail::f32_to_u32(x) & 0x7fffffffu);
}

SWG_FN real st6_sign(real a, real b) {
  const uint32_t ua = math::detail::f32_to_u32(a) & 0x7fffffffu;
  const uint32_t sb = math::detail::f32_to_u32(b) & 0x80000000u;
  return math::detail::u32_to_f32(ua | sb);
}

SWG_FN real st6_max(real a, real b) { return a > b ? a : b; }
SWG_FN real st6_min(real a, real b) { return a < b ? a : b; }
SWG_FN bool st6_is_huge_finite(real x) {
  return (x >= real(-3.4028234663852886e+38f)) && (x <= real(3.4028234663852886e+38f));
}

SWG_FN int32_t st6_wrap_id0(int32_t iddum, int32_t mdc) {
  const int32_t r = (iddum - 1 + mdc) % mdc;
  return r < 0 ? (r + mdc) : r;
}

struct St6FlatAc2 {
  const real* ac2;
  int32_t mdc;
  SWG_FN real operator()(int32_t id0, int32_t is0) const {
    return ac2[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is0];
  }
};

SWG_FN bool st6_anywnd(int32_t id0, int32_t idwmin, int32_t idwmax, int32_t mdc) {
  if (idwmax < idwmin) return false;
  if (idwmax - idwmin + 1 >= mdc) return true;
  int32_t d = (id0 + 1 - idwmin) % mdc;
  if (d < 0) d += mdc;
  return (idwmin + d) <= idwmax;
}

// Shared helper: compute SQRTBN(IS) for ST6 (SdsBabanin.ftn90:542-588 & :2147-2193).
// Zero 2D KTHETA allocation: processes each frequency IS in a tight register loop.
template <class Ac2At>
SWG_FN void st6_compute_sqrtbn(int32_t mdc, int32_t msc, Ac2At ac2_at, const real* spcsig,
                               const real* kwave1, const real* cg1, real ddir, real* sqrtbn_out) {
  using namespace math::detail;
  for (int32_t is = 0; is < msc; ++is) {
    const real sig = spcsig[is];
    real sigdens = real(0.0f);
    real dmax = real(-1.0f);
    for (int32_t id = 0; id < mdc; ++id) {
      const real a = ac2_at(id, is);
      sigdens = add_f(sigdens, mul_f(sig, a));
      if (a > dmax) dmax = a;
    }
    sigdens = mul_f(sigdens, ddir);                                                              // :548
    real ainv = real(0.0f);
    if (dmax == real(0.0f)) {                                                                    // :557-563
      for (int32_t id = 0; id < mdc; ++id) ainv = add_f(ainv, ddir);
    } else {
      for (int32_t id = 0; id < mdc; ++id) {
        ainv = add_f(ainv, mul_f(div_f(ac2_at(id, is), dmax), ddir));                            // :570, :578
      }
    }
    const real anar = div_f(real(1.0f), ainv);                                                   // :584
    const real k = kwave1[is];
    const real k3 = mul_f(mul_f(k, k), k);
    const real bn = mul_f(mul_f(mul_f(anar, sigdens), k3), cg1[is]);                             // :585
    sqrtbn_out[is] = sqrt_f(bn);                                                                 // :586
  }
}

// Helper for CALC_TAU_TOTAL (SdsBabanin.ftn90:1203-1378): evaluates tau_total & LFACTOR(0..nf_new-1)
// directly from resolved rad-Hz S_IN(ID, 0..nf_old-1) (scaling by 2*PI on the fly) + analytic f^-2 tail up to nf_new.
template <class Profile>
SWG_FN real st6_calc_tau_total(const St6Const& c, int32_t mdc, int32_t nf_old, int32_t nf_new,
                               const real* s_in_rad, const real* sigma_l, const real* cinv_l,
                               const real* df_l, const real* spcdir_cos, const real* spcdir_sin,
                               real wind10, real ufric, real reduc, real tau_visc_x, real tau_visc_y,
                               real taux_l, real tauy_l, real* lfactor_out) {
  using namespace math::detail;
  const real pi2 = mul_f(real(2.0f), c.pi);
  const real temp2 = c.true_u10 ? wind10 : mul_f(c.wndscl, ufric);                               // :1317-1321
  for (int32_t is = 0; is < nf_new; ++is) {
    const real uoverc = mul_f(temp2, cinv_l[is]);                                                // :1322
    const real aexp = Profile::expf(mul_f(sub_f(real(1.0f), uoverc), reduc));                    // :1324
    lfactor_out[is] = st6_min(real(1.0f), aexp);                                                 // :1327
  }
  const real sig_last = sigma_l[nf_old - 1];
  real tau_sin_x = real(0.0f);
  real tau_sin_y = real(0.0f);
  real tau_sin_scalar = real(0.0f);
  for (int32_t is = 0; is < nf_new; ++is) {                                                      // :1337-1354
    const real lf = lfactor_out[is];
    const real ci = cinv_l[is];
    const real df = df_l[is];
    real tail_scale = real(1.0f);
    int32_t src_is = is;
    if (is >= nf_old) {
      src_is = nf_old - 1;
      const real ratio = div_f(sig_last, sigma_l[is]);
      tail_scale = mul_f(ratio, ratio);                                                          // :956
    }
    for (int32_t id = 0; id < mdc; ++id) {
      const real s_orig = s_in_rad[static_cast<int64_t>(id) + static_cast<int64_t>(mdc) * src_is];
      const real s_tail = (is >= nf_old) ? mul_f(s_orig, tail_scale) : s_orig;
      const real s_bin = mul_f(s_tail, pi2);                                                     // :960 S_IN_L * 2*PI
      const real s_red = mul_f(s_bin, lf);                                                       // :1329
      const real base = mul_f(mul_f(mul_f(mul_f(c.rhow, c.grav), s_red), ci), df);
      tau_sin_scalar = add_f(tau_sin_scalar, mul_f(base, c.ddir));                               // :1341
      tau_sin_x = add_f(tau_sin_x, mul_f(mul_f(base, spcdir_cos[id]), c.ddir));                  // :1343
      tau_sin_y = add_f(tau_sin_y, mul_f(mul_f(base, spcdir_sin[id]), c.ddir));                  // :1345
    }
  }
  if (c.vector_tau) {                                                                            // :1356-1362
    const real tx = add_f(add_f(tau_sin_x, tau_visc_x), taux_l);
    const real ty = add_f(add_f(tau_sin_y, tau_visc_y), tauy_l);
    return sqrt_f(add_f(mul_f(tx, tx), mul_f(ty, ty)));
  }
  return add_f(tau_sin_scalar, sqrt_f(add_f(mul_f(tau_visc_x, tau_visc_x), mul_f(tau_visc_y, tau_visc_y))));
}

}  // namespace detail

// =========================================================================================================
// 1. SWIND0_NRL — ST6 Stress-Limited Linear Wind Growth (SdsBabanin.ftn90:1382-1582)
// =========================================================================================================
template <class Profile = math::Strict>
SWG_FN uint32_t st6_swind0_nrl(const St6Const& c, int32_t mdc, int32_t msc, int32_t idwmin, int32_t idwmax,
                               const real* spcsig, const real* spcdir_cos, const real* spcdir_sin,
                               const real* kwave1, real ctw, real stw, real ufric, real* memsina_out) {
  using namespace math::detail;
  uint32_t ev = kSt6EvSwind0NrlRan;
  const real pi2 = mul_f(real(2.0f), c.pi);
  const real fpm = div_f(c.grav, mul_f(real(28.0f), ufric));                                     // :1462
  const real temp1 = div_f(c.pwind31, mul_f(mul_f(c.grav, c.grav), pi2));                        // :1463

  // Compute raw SWINEA(ID, IS) with Method 1 (> 1 Hz -3 rolloff) (:1466-1496)
  for (int32_t is = 0; is < msc; ++is) {
    const real sig = spcsig[is];
    const real argu = detail::st6_min(real(2.0f), div_f(fpm, sig));                              // :1467
    const real a2 = mul_f(argu, argu);
    const real filter = Profile::expf(-mul_f(a2, a2));                                           // :1468
    const real temp2 = div_f(temp1, sig);                                                        // :1473
    const real sig_ratio = div_f(sig, pi2);                                                      // :1485
    const real reduc1 = (sig_ratio > real(1.0f)) ? Profile::powi(sig_ratio, -3) : real(1.0f);    // :1487-1489
    const bool sig_ok = (sig >= mul_f(real(0.7f), fpm));
    for (int32_t id = 0; id < mdc; ++id) {
      real swinea = real(0.0f);
      if (sig_ok && detail::st6_anywnd(id, idwmin, idwmax, mdc)) {
        const real cosdif = add_f(mul_f(spcdir_cos[id], ctw), mul_f(spcdir_sin[id], stw));
        const real uc = mul_f(ufric, detail::st6_max(real(0.0f), cosdif));
        const real uc2 = mul_f(uc, uc);
        const real temp3 = mul_f(uc2, uc2);
        swinea = mul_f(detail::st6_max(real(0.0f), mul_f(mul_f(temp2, temp3), filter)), reduc1);
      }
      memsina_out[static_cast<int64_t>(id) + static_cast<int64_t>(mdc) * is] = swinea;
    }
  }

  // Method 2: limit total linear stress to 1% of rho_a * ufric^2 (:1500-1524)
  const real tau_from_ufric = mul_f(c.rhoa, mul_f(ufric, ufric));                                // :1500
  real taux = real(0.0f);
  real tauy = real(0.0f);
  for (int32_t is = 0; is < msc; ++is) {
    const real sig = spcsig[is];
    const real cinv2 = div_f(kwave1[is], sig);
    for (int32_t id = 0; id < mdc; ++id) {
      const real sw = memsina_out[static_cast<int64_t>(id) + static_cast<int64_t>(mdc) * is];
      // Verbatim SdsBabanin.ftn90:1511-1512 left-to-right product order: CTH*CINV2*SWINEA*SPCSIG*DDIR*FRINTF*SPCSIG
      const real tx_t = mul_f(mul_f(mul_f(mul_f(mul_f(mul_f(spcdir_cos[id], cinv2), sw), sig), c.ddir), c.frintf), sig);
      const real ty_t = mul_f(mul_f(mul_f(mul_f(mul_f(mul_f(spcdir_sin[id], cinv2), sw), sig), c.ddir), c.frintf), sig);
      taux = add_f(taux, tx_t);
      tauy = add_f(tauy, ty_t);
    }
  }
  const real tau_mag = mul_f(mul_f(sqrt_f(add_f(mul_f(taux, taux), mul_f(tauy, tauy))), c.rhow), c.grav);
  const real lim = mul_f(real(0.01f), tau_from_ufric);
  if (tau_mag > lim) {                                                                           // :1517-1524
    const real reduc2 = div_f(lim, tau_mag);
    ev |= kSt6EvSwind0NrlTauCap;
    for (int32_t is = 0; is < msc; ++is) {
      if (spcsig[is] >= mul_f(real(0.7f), fpm)) {
        for (int32_t id = 0; id < mdc; ++id) {
          const int64_t b = static_cast<int64_t>(id) + static_cast<int64_t>(mdc) * is;
          memsina_out[b] = mul_f(memsina_out[b], reduc2);
        }
      }
    }
  }
  return ev;
}

// =========================================================================================================
// 2. SWIND_DBYB — IWIND = 8 ST6 Exponential Wind Input + CALC_LFACTOR + Negative Wind Input
//    SWAN 41.51 SdsBabanin.ftn90:313-1378
//    scratch requires >= st6_dbyb_scratch_reals(msc) reals.
//    memsina may be nullptr if AGROW is off; rdfsin_out (optional, size >= msc+100) receives LFACTOR_L.
// =========================================================================================================
struct St6WindState {
  real ze = real(0.0f);
  real reduc = real(0.0f);
  real tau_total = real(0.0f);
  real tau_total_max = real(0.0f);
  int32_t nf_new = 0;
  int32_t lfactor_iters = 0;
};

template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t st6_swind_dbyb(const St6Const& c, int32_t mdc, int32_t msc, int32_t idwmin, int32_t idwmax,
                               const real* ac2, const real* spcsig, const real* spcdir_cos,
                               const real* spcdir_sin, const real* kwave1, const real* cg1,
                               const real* memsina, real wind10, real ctw, real stw, real ufric,
                               real* scratch, real* memsinb_out, real* zelen_out = nullptr,
                               real* rdfsin_out = nullptr, St6WindState* st_out = nullptr) {
  using namespace math::detail;
  uint32_t ev = kSt6EvDbybRan;
  const int32_t max_nf = msc + 100;
  real* const sqrtbn = scratch;
  real* const lfactor = sqrtbn + msc;
  real* const sigma_l = lfactor + max_nf;
  real* const cinv_l = sigma_l + max_nf;
  real* const df_l = cinv_l + max_nf;

  const detail::St6FlatAc2 ac2_at{ac2, mdc};
  detail::st6_compute_sqrtbn(mdc, msc, ac2_at, spcsig, kwave1, cg1, c.ddir, sqrtbn);             // :542-588

  const real pi2 = mul_f(real(2.0f), c.pi);
  const real temp2 = c.true_u10 ? wind10 : mul_f(c.wndscl, ufric);                               // :598-602
  real gdonel_base = real(2.8f);
  if constexpr (kMutants) {
    if (c.mutant == kSt6MutDbybGdonel) gdonel_base = real(2.85f);
  }

  // Raw positive S_IN(ID, IS) stored temporarily in memsinb_out (:605-641)
  for (int32_t is = 0; is < msc; ++is) {
    const real sigma = spcsig[is];
    const real cinv = div_f(kwave1[is], sigma);
    sigma_l[is] = sigma;
    cinv_l[is] = cinv;
    const real uoverc = mul_f(temp2, cinv);
    const real sqb = sqrtbn[is];
    for (int32_t id = 0; id < mdc; ++id) {
      real sin_val = real(0.0f);
      if (detail::st6_anywnd(id, idwmin, idwmax, mdc)) {
        const real cosdif = add_f(mul_f(spcdir_cos[id], ctw), mul_f(spcdir_sin[id], stw));
        const real t4 = detail::st6_max(real(0.0f), sub_f(mul_f(uoverc, cosdif), real(1.0f)));   // :621-622
        const real wpsi = mul_f(t4, t4);                                                         // :623
        const real t5 = sub_f(mul_f(mul_f(real(10.0f), sqb), wpsi), real(11.0f));                // :624
        const real t6 = add_f(real(1.0f), Profile::tanhf(t5));                                   // :625
        const real gdonel = sub_f(gdonel_base, t6);                                              // :626
        const real gammad = mul_f(mul_f(gdonel, sqb), wpsi);                                     // :627
        const real swineb = mul_f(mul_f(gammad, sigma), c.rhoaw);                                // :628
        sin_val = mul_f(mul_f(swineb, ac2_at(id, is)), sigma);                                   // :635
      }
      memsinb_out[static_cast<int64_t>(id) + static_cast<int64_t>(mdc) * is] = sin_val;
    }
  }

  // Linear wind input stress (:644-656)
  real taux_lin = real(0.0f);
  real tauy_lin = real(0.0f);
  if (memsina != nullptr) {
    for (int32_t is = 0; is < msc; ++is) {
      const real sig = spcsig[is];
      const real sig2 = mul_f(sig, sig);
      const real cinv2 = div_f(kwave1[is], sig);
      for (int32_t id = 0; id < mdc; ++id) {
        const real ma = memsina[static_cast<int64_t>(id) + static_cast<int64_t>(mdc) * is];
        // Verbatim SdsBabanin.ftn90:651-652 left-to-right product order: CTH*MEMSINA*CINV2*(SPCSIG**2)*FRINTF*DDIR
        const real tx_t = mul_f(mul_f(mul_f(mul_f(mul_f(spcdir_cos[id], ma), cinv2), sig2), c.frintf), c.ddir);
        const real ty_t = mul_f(mul_f(mul_f(mul_f(mul_f(spcdir_sin[id], ma), cinv2), sig2), c.frintf), c.ddir);
        taux_lin = add_f(taux_lin, tx_t);
        tauy_lin = add_f(tauy_lin, ty_t);
      }
    }
    taux_lin = mul_f(mul_f(taux_lin, c.rhow), c.grav);
    tauy_lin = mul_f(mul_f(tauy_lin, c.rhow), c.grav);
  }

  // CALC_LFACTOR (:918-1200): extend frequencies to 10 Hz
  const real frat = add_f(c.frintf, real(1.0f));                                                 // :921
  real freq_tmp = div_f(spcsig[msc - 1], pi2);                                                   // :922
  int32_t nf_new = msc;
  for (int32_t is = msc; is < msc + 100; ++is) {
    freq_tmp = mul_f(freq_tmp, frat);
    if (freq_tmp > real(10.0f)) {
      nf_new = is + 1;
      break;
    }
  }
  for (int32_t is = msc; is < nf_new; ++is) {                                                    // :950-958
    sigma_l[is] = mul_f(sigma_l[is - 1], frat);
    cinv_l[is] = mul_f(sigma_l[is], real(0.102f));
  }
  for (int32_t is = 0; is < nf_new; ++is) {                                                      // :1030-1033
    df_l[is] = div_f(mul_f(sigma_l[is], c.frintf), pi2);
  }

  const real tau_total_max = mul_f(mul_f(ufric, ufric), c.rhoa);                                 // :976
  const real u10p = detail::st6_min(wind10, real(14.66666666f));                                 // :991
  const real u10p2 = mul_f(u10p, u10p);
  real tau_visc = sub_f(mul_f(real(1.408e-3f), u10p2), mul_f(real(6.4e-5f), mul_f(u10p2, u10p)));  // :992
  tau_visc = detail::st6_min(mul_f(real(0.9f), tau_total_max), tau_visc);                        // :1001
  const real tau_visc_x = mul_f(tau_visc, ctw);                                                  // :1026
  const real tau_visc_y = mul_f(tau_visc, stw);                                                  // :1027

  St6WindState st{};
  st.nf_new = nf_new;
  st.tau_total_max = tau_total_max;

  real reduc = real(0.0f);
  real tau_total = detail::st6_calc_tau_total<Profile>(
      c, mdc, msc, nf_new, memsinb_out, sigma_l, cinv_l, df_l, spcdir_cos, spcdir_sin,
      wind10, ufric, reduc, tau_visc_x, tau_visc_y, taux_lin, tauy_lin, lfactor);
  st.tau_total = tau_total;
  if (!detail::st6_is_huge_finite(tau_total)) {                                                  // :1365-1370 STOP
    if (st_out) *st_out = st;
    return ev | kSt6EvLfactorNanTau;
  }

  bool skip_reduc = (tau_total < tau_total_max || tau_total < real(1.0e-10f));
  if constexpr (kMutants) {
    if (c.mutant == kSt6MutLfactorSkip) skip_reduc = true;
  }

  real ze = real(0.0f);
  if (skip_reduc) {                                                                              // :1047-1060
    ev |= kSt6EvLfactorNoReduc;
    for (int32_t is = 0; is < msc; ++is) lfactor[is] = real(1.0f);
    for (int32_t is = msc; is < nf_new; ++is) lfactor[is] = real(0.0f);
  } else {                                                                                       // :1079-1193
    reduc = real(0.05f);
    tau_total = detail::st6_calc_tau_total<Profile>(
        c, mdc, msc, nf_new, memsinb_out, sigma_l, cinv_l, df_l, spcdir_cos, spcdir_sin,
        wind10, ufric, reduc, tau_visc_x, tau_visc_y, taux_lin, tauy_lin, lfactor);
    if (!detail::st6_is_huge_finite(tau_total)) {                                                // :1365-1370 STOP
      st.tau_total = tau_total;
      if (st_out) *st_out = st;
      return ev | kSt6EvLfactorNanTau;
    }
    real err = sub_f(tau_total, tau_total_max);
    real sign_new = detail::st6_sign(real(1.0f), err);
    int32_t slow_down = 0;
    real rchange = real(2.0f);
    bool isol = false;
    for (int32_t iter = 1; iter <= 50; ++iter) {
      st.lfactor_iters = iter;
      if (tau_total > tau_total_max) {
        reduc = mul_f(reduc, rchange);
      } else {
        reduc = div_f(reduc, rchange);
      }
      tau_total = detail::st6_calc_tau_total<Profile>(
          c, mdc, msc, nf_new, memsinb_out, sigma_l, cinv_l, df_l, spcdir_cos, spcdir_sin,
          wind10, ufric, reduc, tau_visc_x, tau_visc_y, taux_lin, tauy_lin, lfactor);
      if (!detail::st6_is_huge_finite(tau_total)) {                                              // :1365-1370 STOP
        st.tau_total = tau_total;
        if (st_out) *st_out = st;
        return ev | kSt6EvLfactorNanTau;
      }
      err = sub_f(tau_total, tau_total_max);
      const real sign_old = sign_new;
      sign_new = detail::st6_sign(real(1.0f), err);
      if (sign_new != sign_old) slow_down = 1;
      if (slow_down == 1) rchange = mul_f(real(0.5f), add_f(real(1.0f), rchange));
      if (div_f(detail::st6_abs(err), tau_total_max) < real(5.0e-4f)) {
        isol = true;
        break;
      }
    }
    ev |= isol ? kSt6EvLfactorSolved : kSt6EvLfactorUnconv;
    st.reduc = reduc;
    st.tau_total = tau_total;

    // TAU_wav & ZE (:1185-1192)
    real tau_wav = real(0.0f);
    const real sig_last = sigma_l[msc - 1];
    for (int32_t is = 0; is < nf_new; ++is) {
      real s1d = real(0.0f);
      const int32_t src_is = (is < msc) ? is : (msc - 1);
      real tail_scale = real(1.0f);
      if (is >= msc) {
        const real r = div_f(sig_last, sigma_l[is]);
        tail_scale = mul_f(r, r);
      }
      for (int32_t id = 0; id < mdc; ++id) {
        const real s0 = memsinb_out[static_cast<int64_t>(id) + static_cast<int64_t>(mdc) * src_is];
        const real s_tail = (is >= msc) ? mul_f(s0, tail_scale) : s0;
        s1d = add_f(s1d, mul_f(s_tail, pi2));
      }
      s1d = mul_f(s1d, c.ddir);
      tau_wav = add_f(tau_wav, mul_f(mul_f(mul_f(mul_f(mul_f(c.rhow, c.grav), s1d), lfactor[is]), cinv_l[is]), df_l[is]));
    }
    const real z0 = div_f(mul_f(real(0.01f), mul_f(ufric, ufric)), c.grav);
    const real one_m = sub_f(real(1.0f), div_f(tau_wav, tau_total));
    if (!(one_m > real(0.0f))) ev |= kSt6EvZeDomainErr;
    ze = div_f(z0, sqrt_f(one_m));                                                               // :1192 verbatim
  }

  if (zelen_out) *zelen_out = ze;
  if (rdfsin_out) {
    for (int32_t is = 0; is < nf_new; ++is) rdfsin_out[is] = lfactor[is];
  }
  st.ze = ze;
  if (st_out) *st_out = st;

  // Negative wind input (SdsBabanin.ftn90:686-706, NO ANYWND filter!)
  bool do_neg = c.zieger;
  if constexpr (kMutants) {
    if (c.mutant == kSt6MutNegWindDrop) do_neg = false;
  }
  if (do_neg) {
    ev |= kSt6EvNegWindRan;
    for (int32_t is = 0; is < msc; ++is) {
      const real sigma = spcsig[is];
      const real uoverc = mul_f(temp2, div_f(kwave1[is], sigma));
      const real sqb = sqrtbn[is];
      for (int32_t id = 0; id < mdc; ++id) {
        const real cosdif = add_f(mul_f(spcdir_cos[id], ctw), mul_f(spcdir_sin[id], stw));
        const real t4 = detail::st6_min(real(0.0f), sub_f(mul_f(uoverc, cosdif), real(1.0f)));   // :694-695
        const real wpsi = mul_f(t4, t4);
        const real t5 = sub_f(mul_f(mul_f(real(10.0f), sqb), wpsi), real(11.0f));
        const real t6 = add_f(real(1.0f), Profile::tanhf(t5));
        const real gdonel = sub_f(real(2.8f), t6);
        const real gammad = mul_f(mul_f(gdonel, sqb), wpsi);
        const real swineb = mul_f(mul_f(gammad, sigma), c.rhoaw);
        const int64_t b = static_cast<int64_t>(id) + static_cast<int64_t>(mdc) * is;
        memsinb_out[b] = sub_f(memsinb_out[b], mul_f(mul_f(mul_f(swineb, ac2[b]), sigma), c.rdcoef));
      }
    }
  }

  // Apply RDFSIN(IS) & convert S_IN -> MEMSINB = S_IN / SPCSIG(IS) (:722-729)
  for (int32_t is = 0; is < msc; ++is) {
    const real lf = lfactor[is];
    const real sig = spcsig[is];
    for (int32_t id = 0; id < mdc; ++id) {
      const int64_t b = static_cast<int64_t>(id) + static_cast<int64_t>(mdc) * is;
      memsinb_out[b] = div_f(mul_f(memsinb_out[b], lf), sig);
    }
  }
  return ev;
}

// =========================================================================================================
// 3. FILSIN — Fill IMATRA & GENC0 from MEMSINB per sweep (SdsBabanin.ftn90:1584-1722)
// =========================================================================================================
SWG_FN uint32_t st6_filsin(const St6Const& c, int32_t mdc, int32_t isstop, const int32_t* idcmin,
                           const int32_t* idcmax, int32_t idwmin, int32_t idwmax, const real* memsin,
                           real aiceloc, real* imatra, real* genc0 = nullptr) {
  using namespace math::detail;
  uint32_t ev = kSt6EvFilsinRan;
  const real fac_ice = sub_f(real(1.0f), mul_f(aiceloc, sub_f(real(1.0f), c.icewind)));
  for (int32_t is = 0; is < isstop; ++is) {
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::st6_wrap_id0(iddum, mdc);
      if (detail::st6_anywnd(id0, idwmin, idwmax, mdc) || c.zieger) {                            // :1689
        const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
        real val = memsin[b];
        if (aiceloc > real(0.0f)) {
          val = mul_f(val, fac_ice);
          ev |= kSt6EvIceScaled;
        }
        imatra[b] = add_f(imatra[b], val);
        if (genc0) genc0[b] = add_f(genc0[b], val);
      }
    }
  }
  return ev;
}

// =========================================================================================================
// 4. SWCAP8 + CALC_SDS — IWCAP = 8 ST6 Inherent (T1) + Cumulative (T2) Whitecapping
//    SWAN 41.51 swancom2.ftn:2819-2905 & SdsBabanin.ftn90:7-310, 2221-2270
//    scratch requires >= st6_swcap8_scratch_reals(msc) reals.
// =========================================================================================================
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t st6_swcap8(const St6Const& c, int32_t mdc, int32_t msc, int32_t isstop,
                           const int32_t* idcmin, const int32_t* idcmax, const real* ac2,
                           const real* spcsig, const real* kwave1, const real* cg1,
                           real etot, real etot2, real etot4, real actot, real edrktot,
                           real* scratch, real* imatda, real* dissc1 = nullptr) {
  using namespace math::detail;
  if (etot <= real(0.0f) || etot2 <= real(0.0f) || etot4 <= real(0.0f) ||
      actot <= real(0.0f) || edrktot <= real(0.0f)) {                                            // swancom2:2821-2825
    return kSt6EvSwcap8ZeroGuard;
  }

  real* const edens = scratch;
  real* const freq = edens + msc;
  real* const ndedens = freq + msc;
  real* const wcap = ndedens + msc;

  const real pi2 = mul_f(real(2.0f), c.pi);
  const real bnt = mul_f(real(0.035f), real(0.035f));                                            // :168
  const real ctmp1 = mul_f(pi2, bnt);                                                            // :184

  // EDENS(IS), FREQ(IS), EDENST(IS), DEDENS(IS), NDEDENS(IS) (swancom2:2829-2836, SdsBabanin:184-219)
  for (int32_t is = 0; is < msc; ++is) {
    const real sig = spcsig[is];
    real e1d = real(0.0f);
    for (int32_t id = 0; id < mdc; ++id) {
      e1d = add_f(e1d, mul_f(sig, ac2[static_cast<int64_t>(id) + static_cast<int64_t>(mdc) * is]));
    }
    e1d = mul_f(mul_f(e1d, c.ddir), pi2);                                                        // m^2 / Hz
    edens[is] = e1d;
    freq[is] = div_f(sig, pi2);                                                                  // Hz
    const real k = kwave1[is];
    const real k3 = mul_f(mul_f(k, k), k);
    const real edenst = div_f(ctmp1, mul_f(cg1[is], k3));                                        // :186
    const real dedens = detail::st6_max(real(0.0f), sub_f(e1d, edenst));                         // :192-195
    real nd = real(0.0f);
    if (c.upwards) {                                                                             // :207-217
      nd = div_f(dedens, edenst);
    } else if (e1d > real(0.0f)) {
      nd = div_f(dedens, e1d);
    }
    ndedens[is] = detail::st6_max(real(0.0f), nd);                                               // :219
  }

  // T1 inherent + T2 cumulative trapezoidal integral (:224-259, INTEGRATE:2262-2267)
  real a2 = c.a2sds;
  if constexpr (kMutants) {
    if (c.mutant == kSt6MutSwcap8DropT2) a2 = real(0.0f);
  }
  real asum = real(0.0f);
  real prev_adf = real(0.0f);
  for (int32_t is = 0; is < msc; ++is) {
    const real nd = ndedens[is];
    const real t1 = detail::st6_max(real(0.0f), mul_f(mul_f(c.a1sds, freq[is]), Profile::powf(nd, c.p1sds)));
    real t2 = real(0.0f);
    if (a2 > real(0.0f)) {
      const real cur_adf = Profile::powf(nd, c.p2sds);
      if (is > 0) {
        asum = add_f(asum, mul_f(mul_f(real(0.5f), add_f(prev_adf, cur_adf)), sub_f(freq[is], freq[is - 1])));
      }
      prev_adf = cur_adf;
      t2 = detail::st6_max(real(0.0f), mul_f(a2, asum));
    }
    wcap[is] = (a2 > real(0.0f)) ? add_f(t1, t2) : t1;
  }

  // Fill diagonal IMATDA & DISSC1(:,:,1) (swancom2:2890-2900)
  for (int32_t is = 0; is < isstop; ++is) {
    const real w = wcap[is];
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::st6_wrap_id0(iddum, mdc);
      const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
      imatda[b] = add_f(imatda[b], w);
      if (dissc1) dissc1[b] = add_f(dissc1[b], w);
    }
  }
  return kSt6EvSwcap8Ran;
}

// =========================================================================================================
// 5. ST6 Swell Dissipation: SSWELL_ROGERS, SSWELL_ARDHUIN, SSWELL_ZIEGER
//    SWAN 41.51 SdsBabanin.ftn90:1725-2217
// =========================================================================================================
template <bool kMutants = false>
SWG_FN uint32_t st6_sswell_rogers(const St6Const& c, int32_t mdc, int32_t isstop, const int32_t* idcmin,
                                  const int32_t* idcmax, const real* spcsig, const real* kwave1,
                                  real etot, real urmstop, real* imatda, real* dissc1_swl = nullptr) {
  using namespace math::detail;
  const real re_crit = real(2.0e5f);                                                             // :1779
  const real nu_air = real(1.51e-5f);                                                            // :1781
  const real aorb = mul_f(real(2.0f), sqrt_f(etot));                                             // :1850
  const real usigtop = mul_f(urmstop, sqrt_f(real(2.0f)));                                       // :1851
  const real re = div_f(mul_f(mul_f(real(4.0f), usigtop), aorb), nu_air);                        // :1852
  const bool turb = (re > re_crit);
  real fe = c.feswell;
  if constexpr (kMutants) {
    if (c.mutant == kSt6MutSwellRogersFe) fe = add_f(fe, real(0.002f));
  }
  for (int32_t is = 0; is < isstop; ++is) {
    const real sig = spcsig[is];
    real swdis;
    if (turb) {                                                                                  // :1854-1859
      swdis = div_f(mul_f(mul_f(mul_f(mul_f(c.rhoaw, real(16.0f)), fe), mul_f(sig, sig)), usigtop), c.grav);
    } else {                                                                                     // :1860-1865
      swdis = mul_f(mul_f(mul_f(mul_f(c.rhoaw, c.cdsv), real(2.0f)), kwave1[is]),
                    sqrt_f(mul_f(mul_f(real(2.0f), nu_air), sig)));
    }
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::st6_wrap_id0(iddum, mdc);
      const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
      imatda[b] = add_f(imatda[b], swdis);
      if (dissc1_swl) dissc1_swl[b] = add_f(dissc1_swl[b], swdis);
    }
  }
  return turb ? kSt6EvSwellRogersTurb : kSt6EvSwellRogersVisc;
}

template <bool kMutants = false>
SWG_FN uint32_t st6_sswell_ardhuin(const St6Const& c, int32_t mdc, int32_t isstop, const int32_t* idcmin,
                                   const int32_t* idcmax, const real* spcsig, const real* spcdir_cos,
                                   const real* spcdir_sin, const real* kwave1, real etot, real urmstop,
                                   real ctw, real stw, real ufric, real* imatda, real* dissc1_swl = nullptr) {
  using namespace math::detail;
  const real re_crit = real(2.0e5f);
  const real nu_air = real(1.51e-5f);
  const real s1 = real(0.8f);                                                                    // :2019
  real s2 = real(-0.018f);                                                                       // :2020
  const real s3 = real(0.015f);                                                                  // :2021
  const real fegm = real(0.003f);                                                                // :2022
  if constexpr (kMutants) {
    if (c.mutant == kSt6MutSwellArdhuinS2) s2 = real(-0.005f);
  }
  const real aorb = mul_f(real(2.0f), sqrt_f(etot));
  const real usigtop = mul_f(urmstop, sqrt_f(real(2.0f)));
  const real re = div_f(mul_f(mul_f(real(4.0f), usigtop), aorb), nu_air);
  const bool turb = (re > re_crit);

  for (int32_t is = 0; is < isstop; ++is) {
    const real sig = spcsig[is];
    const real sig2 = mul_f(sig, sig);
    const real visc_is = mul_f(mul_f(mul_f(mul_f(c.rhoaw, c.cdsv), real(2.0f)), kwave1[is]),
                               sqrt_f(mul_f(mul_f(real(2.0f), nu_air), sig)));
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::st6_wrap_id0(iddum, mdc);
      real swdis;
      if (turb) {                                                                                // :2031-2041
        const real cosdif = add_f(mul_f(spcdir_cos[id0], ctw), mul_f(spcdir_sin[id0], stw));
        const real fe = mul_f(s1, add_f(fegm, div_f(mul_f(add_f(detail::st6_abs(s3), mul_f(s2, cosdif)), ufric), usigtop)));
        swdis = div_f(mul_f(mul_f(mul_f(mul_f(c.rhoaw, real(16.0f)), fe), sig2), usigtop), c.grav);
      } else {
        swdis = visc_is;
      }
      const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
      imatda[b] = add_f(imatda[b], swdis);
      if (dissc1_swl) dissc1_swl[b] = add_f(dissc1_swl[b], swdis);
    }
  }
  return turb ? kSt6EvSwellArdhuinTurb : kSt6EvSwellArdhuinVisc;
}

// SSWELL_ZIEGER (SdsBabanin.ftn90:2065-2217): scratch_sqrtbn requires >= msc reals.
template <bool kMutants = false>
SWG_FN uint32_t st6_sswell_zieger(const St6Const& c, int32_t mdc, int32_t msc, int32_t isstop,
                                  const int32_t* idcmin, const int32_t* idcmax, const real* ac2,
                                  const real* spcsig, const real* kwave1, const real* cg1,
                                  real* scratch_sqrtbn, real* imatda, real* dissc1_swl = nullptr) {
  using namespace math::detail;
  const detail::St6FlatAc2 ac2_at{ac2, mdc};
  detail::st6_compute_sqrtbn(mdc, msc, ac2_at, spcsig, kwave1, cg1, c.ddir, scratch_sqrtbn);     // :2147-2193
  real b1z = c.b1z;
  if constexpr (kMutants) {
    if (c.mutant == kSt6MutSwellZiegerB1) b1z = mul_f(b1z, real(1.25f));
  }
  for (int32_t is = 0; is < isstop; ++is) {
    const real swdis = div_f(mul_f(mul_f(mul_f(real(2.0f), b1z), spcsig[is]), scratch_sqrtbn[is]), real(3.0f));  // :2200
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::st6_wrap_id0(iddum, mdc);
      const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
      imatda[b] = add_f(imatda[b], swdis);
      if (dissc1_swl) dissc1_swl[b] = add_f(dissc1_swl[b], swdis);
    }
  }
  return kSt6EvSwellZiegerRan;
}

}  // namespace phys
}  // namespace swg
