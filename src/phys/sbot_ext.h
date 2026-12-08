// Extended bottom friction (IBOT = 4 JONSWAP variable, IBOT = 5 SWAN 41.51 ripples),
// biphase models (IBIPH = 0, 1, 2 Saprykina PEREXC, 3 De Wit SWBIDW), and original LTA triad variant
// (ITRIAD = 11 group-velocity variant) — standalone single-source CPU / CUDA header.
//
// Provenance:
//   SWAN 41.51 swancom2.ftn:386-545    SBOT    (IBOT = 4 directional-spread JONSWAP, IBOT = 5 ripples + Swart)
//   SWAN 41.51 swancom1.ftn:5915-5940  SINTGRL (IBIPH = 0, 1, 2 PEREXC, 3 SWBIDW + Ursell scaling)
//   SWAN 41.51 swancom4.ftn:3050-3160  TCOEF   (ITRF = 2 Madsen-Sorensen transfer function for ITRIAD = 11)
//   SWAN 41.51 swancom4.ftn:3306-3428  FAC3WW  (ITRIAD = 11: CG1 = CG(IS) inside QTRI2(IS, 1))
//   SWAN 41.51 swancom4.ftn:3945-4107  SWLTA   (ITRIAD = 11: FT3 = 0., CG = 1. in assembly)
//   SWAN 41.51 swancom4.ftn:5313-5445  PEREXC  (IBIPH = 2 Saprykina et al. 2017 detuning ratio DELL)
//   SWAN 41.51 swancom4.ftn:5448-5693  SWBIDW  (IBIPH = 3 De Wit 2022 8x5 lookup table NDSLP/NDPER/PLBIP)
//   SWAN 41.51 swanser.ftn:694-715     KSCIP1  (wavenumber K for PEREXC)
//
// Zero dynamic allocation, zero STL, zero exceptions, zero virtuals, zero static locals, zero bare double.
// Compile-time mutant isolation: template<bool kMutants = false> eliminates ALL mutant branches when false.
#pragma once
#include <cstdint>

#include "batch/batch_bathy.h"
#include "core/fn.h"
#include "math/bits.h"
#include "math/math.h"
#include "math/strict.h"

namespace swg {
namespace phys {

enum SbotExtEvent : uint32_t {
  kSbotExtEvDrySkip = 1u << 0,
  kSbotExtEvIbot4Ran = 1u << 1,         // IBOT = 4 JONSWAP variable directional-spread cf
  kSbotExtEvIbot5Init = 1u << 2,        // IBOT = 5 first step / iter-1 grain roughness init
  kSbotExtEvIbot5Ripples = 1u << 3,     // THETAC <= THETA <= 1 mobile ripples
  kSbotExtEvIbot5SheetFlow = 1u << 4,   // THETA > 1 flattened sheet flow
  kSbotExtEvIbot5Immobile = 1u << 5,    // THETA < THETAC immobile seabed
  kSbotExtEvIbot5SavedFw = 1u << 6,     // sweep-1 rule saved FRCOEF = FW
  kSbotExtEvIbiph0Ran = 1u << 7,        // IBIPH = 0 zero biphase
  kSbotExtEvIbiph1Ran = 1u << 8,        // IBIPH = 1 Eldeberky
  kSbotExtEvIbiph2Ran = 1u << 9,        // IBIPH = 2 Saprykina PEREXC
  kSbotExtEvIbiph3Ran = 1u << 10,       // IBIPH = 3 De Wit SWBIDW
  kSbotExtEvLta11UrsOff = 1u << 11,     // ITRIAD = 11 URSELL < PTRIAD(5)
  kSbotExtEvLta11Ran = 1u << 12,        // ITRIAD = 11 executed
  kSbotExtEvUnsupported = 1u << 13,
  kSbotExtEvUnsupportedItrf = 1u << 14, // PTRIAD(10) ITRF != 2 refused fail-closed
};

enum SbotExtMutant : int32_t {
  kSbotExtMutNone = 0,
  kSbotExtMutIbot4Clamp = 1,    // forces CFBOT = PBOT(6) (ignores spreading ramp in IBOT = 4)
  kSbotExtMutIbot5NoRip = 2,    // skips ripple roughness (forces AKN = 2.5*D in IBOT = 5)
  kSbotExtMutIbiph2Dell = 3,    // perturbs DELL scaling in PEREXC (IBIPH = 2)
  kSbotExtMutIbiph3Sign = 4,    // flips RSGN in SWBIDW (IBIPH = 3)
  kSbotExtMutLta11ExtraCg = 5,  // double-multiplies CG in ITRIAD = 11 SWLTA
};

struct SbotExtConst {
  int32_t ibot = 4;              // 4 = JONSWAP variable, 5 = SWAN 41.51 ripples
  real pi = real(3.14159265358979323846f);
  real grav = real(9.81f);
  // IBOT=4 defaults (swanpre1.ftn:2555-2558): CFJ1=0.038, CFJ2=0.067, DSP1=10., DSP2=30.
  // IBOT=5 defaults (swanmain.ftn:1661-1662): S=2.65, D=0.0001
  real pbot6 = real(0.038f);
  real pbot7 = real(0.067f);
  real pbot8 = real(10.0f);
  real pbot9 = real(30.0f);
  int32_t mutant = kSbotExtMutNone;

  SWG_FN static SbotExtConst make_jonswap_var(real cfj1 = real(0.038f), real cfj2 = real(0.067f),
                                              real dsp1 = real(10.0f), real dsp2 = real(30.0f)) {
    SbotExtConst c;
    c.ibot = 4;
    c.pbot6 = cfj1;
    c.pbot7 = cfj2;
    c.pbot8 = dsp1;
    c.pbot9 = dsp2;
    return c;
  }

  SWG_FN static SbotExtConst make_ripples(real rel_dens_s = real(2.65f), real grain_d = real(0.0001f)) {
    SbotExtConst c;
    c.ibot = 5;
    c.pbot6 = rel_dens_s;
    c.pbot7 = grain_d;
    return c;
  }
};

struct BiphaseExtConst {
  int32_t ibiph = 2;             // 0=none, 1=Eldeberky, 2=Saprykina, 3=De Wit
  real pi = real(3.14159265358979323846f);
  real pi2 = real(6.28318530717958647692f);
  real grav = real(9.81f);
  real ddir = real(0.0f);
  real ptriad4 = real(0.63f);    // URCRIT (IBIPH = 1)
  real ptriad9 = real(1.0f);     // Saprykina a (IBIPH = 2, swanmain.ftn:4516)
  int32_t mutant = kSbotExtMutNone;
};

struct Lta11Const {
  int32_t itriad = 11;           // 11 = original LTA group-velocity variant (swanpre1.ftn:3420-3425)
  int32_t itrf = 2;              // INT(PTRIAD(10)) transfer function (swancom4.ftn:3138; 2 = deterministic Boussinesq)
  real ptriad1 = real(0.05f);    // TRFAC (default 0.05 for ITRIAD=11)
  real ptriad2 = real(2.5f);     // CUTFR (default 2.5 for ITRIAD=11)
  real ptriad5 = real(0.1f);     // URSLIM
  real pi = real(3.14159265358979323846f);
  real grav = real(9.81f);
  real ddir = real(0.0f);
  real depmin = real(0.05f);
  int32_t isp2 = 0, isp1_2 = 0;
  real wisp2 = real(0.0f), wisp1_2 = real(0.0f);
  int32_t ism21 = 0, ism1_21 = 0;
  real wism21 = real(0.0f), wism1_21 = real(0.0f);
  int32_t idw = 0;               // default PTRIAD(8) = 0 -> IDW = 0 for ITRIAD=11 (swanpre1.ftn:3424)
  int32_t fulcir = 1;
  int32_t lta_rows = 0;          // MSC + isp1_2
  int32_t mutant = kSbotExtMutNone;
};

namespace detail {

SWG_FN real sbext_abs(real x) {
  return math::detail::u32_to_f32(math::detail::f32_to_u32(x) & 0x7fffffffu);
}

SWG_FN real sbext_sign(real a, real b) {
  const uint32_t ua = math::detail::f32_to_u32(a) & 0x7fffffffu;
  const uint32_t sb = math::detail::f32_to_u32(b) & 0x80000000u;
  return math::detail::u32_to_f32(ua | sb);
}

SWG_FN real sbext_max(real a, real b) { return a > b ? a : b; }
SWG_FN real sbext_min(real a, real b) { return a < b ? a : b; }

SWG_FN int32_t sbext_wrap_id0(int32_t iddum, int32_t mdc) {
  const int32_t r = (iddum - 1 + mdc) % mdc;
  return r < 0 ? (r + mdc) : r;
}

// Correctly rounded sinhf matching glibc 2.44 (0 ULP on [0, 32], reused from batch/batch_bathy.h).
SWG_FN real sbext_sinhf(real x) { return swg::batch::bathy_sinhf(x); }

// SWAN 41.51 swanser.ftn:694-715 KSCIP1 wavenumber K only (used by PEREXC).
SWG_FN real sbext_kscip1_k(real sig, real dep, real grav) {
  using namespace math::detail;
  const real rootdg = sqrt_f(div_f(dep, grav));
  const real snd = mul_f(sig, rootdg);
  if (snd >= real(2.5f)) return div_f(mul_f(sig, sig), grav);
  if (snd < real(1.0e-6f)) return div_f(snd, dep);
  const real snd2 = mul_f(snd, snd);
  const real p2 = mul_f(snd2, snd2);
  const real p3 = mul_f(p2, snd2);
  const real p4 = mul_f(p2, p2);
  const real poly = add_f(sub_f(add_f(add_f(real(1.0f), mul_f(real(0.666f), snd2)),
                                      mul_f(real(0.445f), p2)),
                                mul_f(real(0.105f), p3)),
                          mul_f(real(0.272f), p4));
  const real c = sqrt_f(div_f(mul_f(grav, dep), add_f(snd2, div_f(real(1.0f), poly))));
  return div_f(sig, c);
}

// SWAN 41.51 swancom2.ftn:429-434, 490-494 Swart (1974) wave friction factor FW.
template <class Profile>
SWG_FN real sbext_swart_fw(real akn, real abrbot) {
  using namespace math::detail;
  const real ratio = div_f(akn, abrbot);
  if (ratio < real(0.63f)) {
    return Profile::expf(sub_f(mul_f(real(5.213f), Profile::powf(ratio, real(0.194f))), real(5.977f)));
  }
  return real(0.3f);
}

// Namespace-scope read-only lookup tables for SWBIDW (SWAN 41.51 swancom4.ftn:5576-5582).
// Stored in __constant__ memory on CUDA and inline constexpr on host (zero static locals!).
#define SWG_SWBIDW_NDPER_INIT { 1.0f, 6.0f, 8.0f, 10.0f, 12.0f }
#define SWG_SWBIDW_NDSLP_INIT { 0.0f, 0.001f, 0.005f, 0.01f, 0.02f, 0.05f, 0.111f, 0.5f }
// Column-major PLBIP(IDIM=8, JDIM=5): index = i + 8*j
#define SWG_SWBIDW_PLBIP_INIT { \
  0.0f, 0.1f, 0.5f, 0.9f, 2.0f, 4.0f, 4.0f, 4.0f, \
  0.0f, 0.1f, 0.4f, 0.8f, 1.5f, 4.0f, 4.0f, 4.0f, \
  0.0f, 0.1f, 0.3f, 0.6f, 1.2f, 3.3f, 3.3f, 3.3f, \
  0.0f, 0.1f, 0.3f, 0.6f, 1.2f, 3.3f, 3.3f, 3.3f, \
  0.0f, 0.1f, 0.3f, 0.6f, 1.2f, 3.3f, 3.3f, 3.3f, \
}

inline constexpr real kSwbidwNdperHost[5] = SWG_SWBIDW_NDPER_INIT;
inline constexpr real kSwbidwNdslpHost[8] = SWG_SWBIDW_NDSLP_INIT;
inline constexpr real kSwbidwPlbipHost[40] = SWG_SWBIDW_PLBIP_INIT;

#if defined(__CUDACC__)
static __constant__ const real kSwbidwNdperDev[5] = SWG_SWBIDW_NDPER_INIT;
static __constant__ const real kSwbidwNdslpDev[8] = SWG_SWBIDW_NDSLP_INIT;
static __constant__ const real kSwbidwPlbipDev[40] = SWG_SWBIDW_PLBIP_INIT;
#endif

#undef SWG_SWBIDW_NDPER_INIT
#undef SWG_SWBIDW_NDSLP_INIT
#undef SWG_SWBIDW_PLBIP_INIT

SWG_FN real swbidw_ndper(int32_t j) {
#if defined(__CUDA_ARCH__)
  return kSwbidwNdperDev[j];
#else
  return kSwbidwNdperHost[j];
#endif
}

SWG_FN real swbidw_ndslp(int32_t i) {
#if defined(__CUDA_ARCH__)
  return kSwbidwNdslpDev[i];
#else
  return kSwbidwNdslpHost[i];
#endif
}

SWG_FN real swbidw_plbip(int32_t i, int32_t j) {
#if defined(__CUDA_ARCH__)
  return kSwbidwPlbipDev[i + 8 * j];
#else
  return kSwbidwPlbipHost[i + 8 * j];
#endif
}

SWG_FN real lta11_e_of(const real* ac2, const real* spcsig, int32_t mdc, int32_t id0, int32_t is1, real pi2) {
  using namespace math::detail;
  return mul_f(mul_f(ac2[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * (is1 - 1)], pi2), spcsig[is1 - 1]);
}

SWG_FN real lta11_ed_of(const Lta11Const& t, const real* ac2, const real* spcsig, const real* ed_all,
                        int32_t mdc, int32_t id1, int32_t id2, int32_t is1, real pi2) {
  using namespace math::detail;
  if (t.idw == -1) return ed_all[is1 - 1];
  real s = real(0.0f);
  for (int32_t d = id1; d <= id2; ++d) {
    const int32_t d0 = sbext_wrap_id0(d, mdc);
    s = add_f(s, ac2[static_cast<int64_t>(d0) + static_cast<int64_t>(mdc) * (is1 - 1)]);
  }
  s = mul_f(mul_f(s, pi2), spcsig[is1 - 1]);
  if (t.idw != 0) s = mul_f(s, t.ddir);
  return s;
}

}  // namespace detail

// =========================================================================================================
// 1. SBOT Extended: IBOT = 4 (JONSWAP variable directional spread) & IBOT = 5 (SWAN 41.51 ripples)
//    SWAN 41.51 swancom2.ftn:386-545 SBOT
//    scratch_cfbot requires >= msc reals.
// =========================================================================================================
struct SbotRipplesOut {
  real phi = real(0.0f);
  real theta = real(0.0f);
  real thetac = real(0.0f);
  real akn = real(0.0f);
  real fw = real(0.0f);
  real cfbot = real(0.0f);
};

template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t sbot_ext_point(const SbotExtConst& c, int32_t mdc, int32_t msc, int32_t isstop,
                               const int32_t* idcmin, const int32_t* idcmax, const real* ac2,
                               const real* spcsig, const real* ecos, const real* esin,
                               const real* kwave1, real dep2, real abrbot, real ubot,
                               int32_t nstatc, int32_t it, int32_t iter, int32_t swpdir,
                               int32_t ix, int32_t iy, int32_t mxc, real* scratch_cfbot,
                               real& frcoef_io, real* imatda, real* dissc1_bot = nullptr,
                               SbotRipplesOut* rip_out = nullptr) {
  using namespace math::detail;
  if (!(dep2 > real(0.0f))) return kSbotExtEvDrySkip;                                            // :326
  const real grav2 = mul_f(c.grav, c.grav);
  uint32_t ev = 0u;

  if (c.ibot == 4) {                                                                             // :386-417 JONSWAP var
    ev |= kSbotExtEvIbot4Ran;
    for (int32_t is = 0; is < msc; ++is) {
      real etot = real(0.0f), eex = real(0.0f), eey = real(0.0f);
      const real sig = spcsig[is];
      for (int32_t id = 0; id < mdc; ++id) {
        const real ead = mul_f(sig, ac2[static_cast<int64_t>(id) + static_cast<int64_t>(mdc) * is]);
        etot = add_f(etot, ead);
        eex = add_f(eex, mul_f(ead, ecos[id]));
        eey = add_f(eey, mul_f(ead, esin[id]));
      }
      real dsp = real(0.0f);
      if (etot > real(0.0f)) {
        const real xdum = sub_f(real(1.0f), detail::sbext_min(real(1.0f), div_f(sqrt_f(add_f(mul_f(eex, eex), mul_f(eey, eey))), etot)));
        dsp = div_f(mul_f(sqrt_f(mul_f(real(2.0f), xdum)), real(180.0f)), c.pi);
      }
      real cf;
      if (dsp < c.pbot8) {
        cf = c.pbot6;
      } else if (dsp > c.pbot9) {
        cf = c.pbot7;
      } else {
        cf = add_f(c.pbot6, div_f(mul_f(sub_f(c.pbot7, c.pbot6), sub_f(dsp, c.pbot8)), sub_f(c.pbot9, c.pbot8)));
      }
      if constexpr (kMutants) {
        if (c.mutant == kSbotExtMutIbot4Clamp) cf = c.pbot6;
      }
      scratch_cfbot[is] = div_f(cf, grav2);
    }
  } else if (c.ibot == 5) {                                                                      // :418-508 Ripples
    const real s = c.pbot6;
    const real d = c.pbot7;
    real fw;
    if ((nstatc == 1 && it == 1) || (nstatc == 0 && iter == 1)) {                                // :426-444
      ev |= kSbotExtEvIbot5Init;
      fw = detail::sbext_swart_fw<Profile>(mul_f(real(2.5f), d), abrbot);
    } else {
      fw = frcoef_io;                                                                            // :446
    }
    const real sm1 = sub_f(s, real(1.0f));
    const real phi = div_f(mul_f(ubot, ubot), mul_f(mul_f(sm1, c.grav), d));                     // :450
    const real theta = mul_f(mul_f(real(0.5f), fw), phi);                                        // :453
    const real nu2 = mul_f(real(1.36e-6f), real(1.36e-6f));
    const real dast = mul_f(Profile::powf(div_f(mul_f(c.grav, sm1), nu2), div_f(real(1.0f), real(3.0f))), d);  // :456
    // Verbatim SWAN 41.51 swancom2.ftn:459 literal 2.718**(-0.02*DAST)
    const real thetac = add_f(
        div_f(real(0.3f), add_f(real(1.0f), mul_f(real(1.2f), dast))),
        mul_f(real(0.055f), sub_f(real(1.0f), Profile::powf(real(2.718f), mul_f(real(-0.02f), dast)))));

    real akn;
    if (theta <= real(1.0f) && theta >= thetac) {                                                // :461-476 mobile ripples
      ev |= kSbotExtEvIbot5Ripples;
      real riph;
      if (phi > real(10.0f)) {
        riph = mul_f(abrbot, mul_f(real(21.0f), Profile::powf(phi, real(-1.85f))));
      } else {
        riph = mul_f(abrbot, sub_f(real(0.275f), mul_f(real(0.022f), Profile::powf(phi, real(0.5f)))));
      }
      const real ripw = div_f(riph, sub_f(real(0.342f), mul_f(real(0.34f), Profile::powf(theta, real(0.25f)))));
      akn = add_f(div_f(mul_f(real(8.0f), mul_f(riph, riph)), ripw),
                  mul_f(mul_f(real(170.0f), d), Profile::powf(sub_f(theta, real(0.05f)), real(0.5f))));
    } else if (theta > real(1.0f)) {                                                             // :477-481 sheet flow
      ev |= kSbotExtEvIbot5SheetFlow;
      akn = mul_f(mul_f(real(170.0f), d), Profile::powf(sub_f(theta, real(0.05f)), real(0.5f)));
    } else {                                                                                     // :482-486 immobile
      ev |= kSbotExtEvIbot5Immobile;
      akn = mul_f(real(2.5f), d);
    }
    if constexpr (kMutants) {
      if (c.mutant == kSbotExtMutIbot5NoRip) akn = mul_f(real(2.5f), d);
    }
    fw = detail::sbext_swart_fw<Profile>(akn, abrbot);                                           // :490-494
    const real cfbot_val = div_f(mul_f(ubot, fw), mul_f(sqrt_f(real(2.0f)), c.grav));            // :497
    for (int32_t is = 0; is < msc; ++is) scratch_cfbot[is] = cfbot_val;

    // Sweep-1 save FRCOEF = FW (:500-507)
    const bool swp1 = (swpdir == 1) || (swpdir == 2 && ix == 1) || (swpdir == 3 && iy == 1) ||
                      (swpdir == 4 && ix == mxc && iy == 1);
    if (swp1) {
      frcoef_io = fw;
      ev |= kSbotExtEvIbot5SavedFw;
    }
    if (rip_out) {
      rip_out->phi = phi;
      rip_out->theta = theta;
      rip_out->thetac = thetac;
      rip_out->akn = akn;
      rip_out->fw = fw;
      rip_out->cfbot = cfbot_val;
    }
  } else {
    return kSbotExtEvUnsupported;
  }

  // Per-bin matrix accumulation (swancom2.ftn:517-543)
  for (int32_t is = 0; is < isstop; ++is) {
    const real kd = mul_f(kwave1[is], dep2);
    if (kd < real(10.0f)) {
      const real r_sh = div_f(spcsig[is], detail::sbext_sinhf(kd));
      const real facb = mul_f(scratch_cfbot[is], mul_f(r_sh, r_sh));
      for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
        const int32_t id0 = detail::sbext_wrap_id0(iddum, mdc);
        const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
        imatda[b] = add_f(imatda[b], facb);
        if (dissc1_bot) dissc1_bot[b] = add_f(dissc1_bot[b], facb);
      }
    }
  }
  return ev;
}

// =========================================================================================================
// 2. Biphase Models: IBIPH = 0, 1 (Eldeberky), 2 (Saprykina PEREXC), 3 (De Wit SWBIDW)
//    SWAN 41.51 swancom1.ftn:5915-5940, swancom4.ftn:5313-5693
// =========================================================================================================
// PEREXC (IBIPH = 2, swancom4.ftn:5394-5443)
template <class Ac2At>
SWG_FN real biph_perexc_dell(const BiphaseExtConst& c, int32_t mdc, int32_t msc, Ac2At ac2_at,
                             const real* spcsig, real dep, real bot1, real bot2, real bot3,
                             real rdx1, real rdx2, real rdy1, real rdy2) {
  using namespace math::detail;
  real emax = real(0.0f);
  int32_t ispk = -1;
  for (int32_t is = 0; is < msc; ++is) {
    real etd = real(0.0f);
    const real sig = spcsig[is];
    for (int32_t id = 0; id < mdc; ++id) etd = add_f(etd, mul_f(mul_f(sig, ac2_at(id, is)), c.ddir));
    if (etd > emax) {
      emax = etd;
      ispk = is;
    }
  }
  real k1, k2;
  if (ispk >= 0) {
    k1 = detail::sbext_kscip1_k(spcsig[ispk], dep, c.grav);
    k2 = detail::sbext_kscip1_k(mul_f(real(2.0f), spcsig[ispk]), dep, c.grav);
  } else {
    k1 = real(1.0f);
    k2 = add_f(mul_f(real(2.0f), k1), real(1.0e-8f));
  }
  const real lb = detail::sbext_max(real(1.0e-8f), div_f(c.pi2, sub_f(k2, mul_f(real(2.0f), k1))));
  const real d12 = sub_f(bot1, bot2);
  const real d13 = sub_f(bot1, bot3);
  const real dddx = add_f(mul_f(rdx1, d12), mul_f(rdx2, d13));
  const real dddy = add_f(mul_f(rdy1, d12), mul_f(rdy2, d13));
  const real ddds = detail::sbext_max(real(1.0e-8f), detail::sbext_abs(mul_f(real(-1.0f), add_f(dddx, dddy))));
  return div_f(div_f(dep, ddds), lb);
}

// SWBIDW (IBIPH = 3, swancom4.ftn:5588-5691): unscaled biphase from 8x5 bed-slope x peak-period table.
template <bool kMutants = false, class Ac2At>
SWG_FN real biph_swbidw_unscaled(const BiphaseExtConst& c, int32_t mdc, int32_t msc, Ac2At ac2_at,
                                 const real* spcsig, const real* ecos, const real* esin,
                                 real bot1, real bot2, real bot3, real rdx1, real rdx2, real rdy1, real rdy2) {
  using namespace math::detail;
  real eex = real(0.0f), eey = real(0.0f), etot = real(0.0f);
  for (int32_t id = 0; id < mdc; ++id) {
    real et = real(0.0f);
    for (int32_t is = 0; is < msc; ++is) {
      const real s1 = spcsig[is];
      et = add_f(et, mul_f(mul_f(s1, s1), ac2_at(id, is)));
    }
    etot = add_f(etot, et);
    eex = add_f(eex, mul_f(et, ecos[id]));
    eey = add_f(eey, mul_f(et, esin[id]));
  }
  if (!(etot > real(0.0f))) return real(0.0f);
  const real cosdir = div_f(eex, etot);
  const real sindir = div_f(eey, etot);

  const real d12 = sub_f(bot1, bot2);
  const real d13 = sub_f(bot1, bot3);
  const real dddx = add_f(mul_f(rdx1, d12), mul_f(rdx2, d13));
  const real dddy = add_f(mul_f(rdy1, d12), mul_f(rdy2, d13));
  const real ddds_signed = mul_f(real(-1.0f), add_f(mul_f(dddx, cosdir), mul_f(dddy, sindir)));
  real rsgn = detail::sbext_sign(real(1.0f), -ddds_signed);                                      // :5624
  if constexpr (kMutants) {
    if (c.mutant == kSbotExtMutIbiph3Sign) rsgn = -rsgn;
  }
  const real ddds = detail::sbext_abs(ddds_signed);

  real emax = real(0.0f);
  int32_t ispk = -1;
  for (int32_t is = 0; is < msc; ++is) {
    real et = real(0.0f);
    const real sig = spcsig[is];
    for (int32_t id = 0; id < mdc; ++id) et = add_f(et, mul_f(sig, ac2_at(id, is)));
    if (et > emax) {
      emax = et;
      ispk = is;
    }
  }
  if (ispk < 0) return real(0.0f);
  const real tp = div_f(c.pi2, spcsig[ispk]);                                                    // :5642

  // MINLOC(NDSLP - DDDS, MASK = > 0) -> first index (0-based 1..7) where NDSLP[i] > DDDS
  int32_t ik0 = 1;
  real wi2 = real(0.0f);
  if (ddds < detail::swbidw_ndslp(0)) {
    ik0 = 1;
    wi2 = real(0.0f);
  } else if (ddds > detail::swbidw_ndslp(7)) {
    ik0 = 7;
    wi2 = real(1.0f);
  } else {
    ik0 = 7;
    for (int32_t i = 0; i < 8; ++i) {
      if (detail::swbidw_ndslp(i) > ddds) {
        ik0 = (i < 1) ? 1 : i;
        break;
      }
    }
    wi2 = div_f(sub_f(ddds, detail::swbidw_ndslp(ik0 - 1)),
                sub_f(detail::swbidw_ndslp(ik0), detail::swbidw_ndslp(ik0 - 1)));
  }
  const real wi1 = sub_f(real(1.0f), wi2);

  int32_t jk0 = 1;
  real wj2 = real(0.0f);
  if (tp < detail::swbidw_ndper(0)) {
    jk0 = 1;
    wj2 = real(0.0f);
  } else if (tp > detail::swbidw_ndper(4)) {
    jk0 = 4;
    wj2 = real(1.0f);
  } else {
    jk0 = 4;
    for (int32_t j = 0; j < 5; ++j) {
      if (detail::swbidw_ndper(j) > tp) {
        jk0 = (j < 1) ? 1 : j;
        break;
      }
    }
    wj2 = div_f(sub_f(tp, detail::swbidw_ndper(jk0 - 1)),
                sub_f(detail::swbidw_ndper(jk0), detail::swbidw_ndper(jk0 - 1)));
  }
  const real wj1 = sub_f(real(1.0f), wj2);

  const real bip_raw = add_f(
      add_f(add_f(mul_f(mul_f(wi1, wj1), detail::swbidw_plbip(ik0 - 1, jk0 - 1)),
                  mul_f(mul_f(wi1, wj2), detail::swbidw_plbip(ik0 - 1, jk0))),
            mul_f(mul_f(wi2, wj1), detail::swbidw_plbip(ik0, jk0 - 1))),
      mul_f(mul_f(wi2, wj2), detail::swbidw_plbip(ik0, jk0)));
  return div_f(mul_f(mul_f(rsgn, bip_raw), c.pi), real(6.0f));                                   // :5690
}

// Unified SINTGRL biphase evaluation for IBIPH = 0, 1, 2, 3 (swancom1.ftn:5915-5936).
template <class Profile = math::Strict, bool kMutants = false, class Ac2At>
SWG_FN uint32_t biphase_ext_eval(const BiphaseExtConst& c, int32_t mdc, int32_t msc, Ac2At ac2_at,
                                 const real* spcsig, const real* ecos, const real* esin,
                                 real dep, real ursell, real bot1, real bot2, real bot3,
                                 real rdx1, real rdx2, real rdy1, real rdy2, real* biph_out) {
  using namespace math::detail;
  const real half_pi = mul_f(real(0.5f), c.pi);
  if (c.ibiph == 0) {
    *biph_out = real(0.0f);
    return kSbotExtEvIbiph0Ran;
  }
  if (c.ibiph == 1) {
    *biph_out = mul_f(half_pi, sub_f(math::strict::tanhf(div_f(c.ptriad4, ursell)), real(1.0f)));
    return kSbotExtEvIbiph1Ran;
  }
  if (c.ibiph == 2) {                                                                            // :5920-5924 Saprykina
    real dell = biph_perexc_dell(c, mdc, msc, ac2_at, spcsig, dep, bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2);
    if constexpr (kMutants) {
      if (c.mutant == kSbotExtMutIbiph2Dell) dell = mul_f(dell, real(1.25f));
    }
    *biph_out = mul_f(half_pi, sub_f(detail::sbext_min(real(1.0f), div_f(dell, c.ptriad9)), real(1.0f)));
    return kSbotExtEvIbiph2Ran;
  }
  if (c.ibiph == 3) {                                                                            // :5925-5932 De Wit
    real bip = biph_swbidw_unscaled<kMutants>(c, mdc, msc, ac2_at, spcsig, ecos, esin,
                                              bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2);
    bip = mul_f(sqrt_f(Profile::tanhf(ursell)), bip);
    *biph_out = detail::sbext_min(half_pi, detail::sbext_max(-half_pi, bip));
    return kSbotExtEvIbiph3Ran;
  }
  *biph_out = real(0.0f);
  return kSbotExtEvUnsupported;
}

// =========================================================================================================
// 3. ITRIAD = 11 — Original LTA Group-Velocity Variant (FAC3WW + SWLTA)
//    SWAN 41.51 swancom4.ftn:3306-3393 FAC3WW & :3945-4107 SWLTA
// =========================================================================================================
template <class Profile = math::Strict>
SWG_FN void lta11_init_indices(Lta11Const& t, int32_t msc, const real* spcsig) {
  using namespace math::detail;
  const int32_t i2 = msc / 2;
  const int32_t i1 = i2 - 1;
  const real xis = div_f(spcsig[i2 - 1], spcsig[i1 - 1]);
  const real xisln = Profile::logf(xis);
  t.isp2 = static_cast<int32_t>(div_f(Profile::logf(real(2.0f)), xisln));
  t.isp1_2 = t.isp2 + 1;
  const real xp = Profile::powi(xis, t.isp2);
  const real xp1 = Profile::powi(xis, t.isp1_2);
  t.wisp2 = div_f(sub_f(real(2.0f), xp), sub_f(xp1, xp));
  t.wisp1_2 = sub_f(real(1.0f), t.wisp2);

  t.ism21 = static_cast<int32_t>(div_f(Profile::logf(real(0.5f)), xisln));
  t.ism1_21 = t.ism21 - 1;
  const real xm = Profile::powi(xis, t.ism21);
  const real xm1 = Profile::powi(xis, t.ism1_21);
  t.wism21 = div_f(sub_f(xm, real(0.5f)), sub_f(xm, xm1));
  t.wism1_21 = sub_f(real(1.0f), t.wism21);
  t.lta_rows = msc + t.isp1_2;
}

// FAC3WW ITRIAD = 11 QTRI2(0..msc-1) builder (swancom4.ftn:3364-3393, TCOEF ITRF = INT(PTRIAD(10))).
// Fails closed with kSbotExtEvUnsupportedItrf when t.itrf != 2 (TRANSF FG|BR|QU|IC refused).
SWG_FN uint32_t lta11_build_qtri2_point(const Lta11Const& t, int32_t msc, const real* spcsig,
                                        const real* kw1, const real* cg1, real dep, real* qtl2_out) {
  using namespace math::detail;
  if (t.itrf != 2) {
    for (int32_t is = 0; is < msc; ++is) qtl2_out[is] = real(0.0f);
    return kSbotExtEvUnsupportedItrf;
  }
  const bool wet = (dep > t.depmin);
  const real dep2 = mul_f(dep, dep);
  const real dep3 = mul_f(dep2, dep);
  const real b = div_f(real(1.0f), real(15.0f));
  const real b2 = mul_f(real(2.0f), b);
  const real b3 = add_f(b, div_f(real(1.0f), real(3.0f)));

  for (int32_t is = 1; is <= msc; ++is) {
    const real cg1_v = wet ? cg1[is - 1] : real(0.0f);                                           // :3366 ITRIAD==11
    const real w0 = spcsig[is - 1];
    const real wn0 = wet ? kw1[is - 1] : real(-1.0f);
    const real c0 = div_f(w0, wn0);
    real wm = real(0.0f), wnm = real(0.0f);
    if (is > -t.ism1_21) {
      wm = add_f(mul_f(t.wism21, spcsig[is + t.ism1_21 - 1]), mul_f(t.wism1_21, spcsig[is + t.ism21 - 1]));
      if (wet) {
        wnm = add_f(mul_f(t.wism21, kw1[is + t.ism1_21 - 1]), mul_f(t.wism1_21, kw1[is + t.ism21 - 1]));
      }
    }
    real rint = real(0.0f);
    if (wet && w0 != real(0.0f) && wn0 != real(0.0f)) {
      // TCOEF(W0, WM, WM, WN0, WNM, WNM, DEP) with ITRF = 2 (Madsen-Sorensen, swancom4.ftn:3152-3159)
      const real kk = mul_f(wnm, wnm);
      const real prod = detail::sbext_sign(detail::sbext_max(real(1.0e-20f), detail::sbext_abs(kk)), kk);
      const real ksum = add_f(wnm, wnm);
      const real rr = mul_f(add_f(real(0.5f), div_f(mul_f(wm, wm), mul_f(mul_f(t.grav, dep), prod))),
                            mul_f(ksum, ksum));
      const real wn0_3 = mul_f(mul_f(wn0, wn0), wn0);
      const real ss = mul_f(div_f(real(-2.0f), t.grav),
                            sub_f(add_f(mul_f(mul_f(t.grav, dep), wn0), mul_f(mul_f(mul_f(b2, t.grav), dep3), wn0_3)),
                                  mul_f(mul_f(mul_f(b3, dep2), wn0), mul_f(w0, w0))));
      rint = div_f(rr, ss);
    }
    qtl2_out[is - 1] = mul_f(mul_f(mul_f(t.ptriad1, cg1_v), c0), mul_f(rint, rint));             // :3392
  }
  return 0u;
}

SWG_FN int64_t lta11_scratch_reals(const Lta11Const& t, int32_t mdc, int32_t msc) {
  return static_cast<int64_t>(mdc) * t.lta_rows + static_cast<int64_t>(msc);  // SA + ED_ALL
}

// SWLTA ITRIAD = 11 point kernel (SWAN 41.51 swancom4.ftn:3945-4107):
//   - SA3 = 0 (FT = 0 at :4064), CG = 1. in assembly (:3940, :4075), CG1 already folded into qtl2!
template <bool kMutants = false>
SWG_FN uint32_t lta11_point(const Lta11Const& t, int32_t mdc, int32_t msc, const real* ac2,
                            const real* spcsig, const real* cgo1, const real* qtl2,
                            real smebrk, real ursell, real biph, int32_t iddlow, int32_t iddtop,
                            int32_t isstop, const int32_t* idcmin, const int32_t* idcmax,
                            real* scratch, real* imatra, real* imatda, real* redc0 = nullptr,
                            real* redc1 = nullptr) {
  using namespace math::detail;
  (void)cgo1;
  if (ursell < t.ptriad5) return kSbotExtEvLta11UrsOff;                                          // :3960

  real* const sa = scratch;
  real* const ed_all = scratch + static_cast<int64_t>(mdc) * t.lta_rows;
  for (int64_t i = 0; i < static_cast<int64_t>(mdc) * t.lta_rows; ++i) sa[i] = real(0.0f);

  int32_t ismax = 1;
  for (int32_t is = 1; is <= msc; ++is) {
    if (spcsig[is - 1] < mul_f(t.ptriad2, smebrk)) ismax = is;
  }
  const int32_t cap = msc + t.isp1_2;
  if (ismax > cap) ismax = cap;

  const real sinbph = math::strict::sinf(-biph);                                                 // :3964
  const real pi2 = mul_f(real(2.0f), t.pi);
  if (t.idw == -1) {
    for (int32_t is = 0; is < msc; ++is) {
      real s = real(0.0f);
      for (int32_t id = 0; id < mdc; ++id) s = add_f(s, ac2[static_cast<int64_t>(id) + static_cast<int64_t>(mdc) * is]);
      ed_all[is] = mul_f(mul_f(mul_f(s, pi2), spcsig[is]), t.ddir);
    }
  }

  for (int32_t ii = iddlow; ii <= iddtop; ++ii) {                                                // :3981-4069
    const int32_t id0 = detail::sbext_wrap_id0(ii, mdc);
    int32_t id1 = ii - t.idw;
    int32_t id2 = ii + t.idw;
    if (!t.fulcir) {
      if (id1 < 1) id1 = 1;
      if (id2 > mdc) id2 = mdc;
    }
    for (int32_t is = 1; is <= ismax; ++is) {
      const real e0 = detail::lta11_e_of(ac2, spcsig, mdc, id0, is, pi2);
      const real ed0 = detail::lta11_ed_of(t, ac2, spcsig, ed_all, mdc, id1, id2, is, pi2);
      real em = real(0.0f), edm = real(0.0f);
      if (is > -t.ism1_21) {
        const int32_t ism1 = is + t.ism1_21;
        const int32_t ism2 = is + t.ism21;
        em = add_f(mul_f(t.wism21, detail::lta11_e_of(ac2, spcsig, mdc, id0, ism1, pi2)),
                   mul_f(t.wism1_21, detail::lta11_e_of(ac2, spcsig, mdc, id0, ism2, pi2)));
        edm = add_f(mul_f(t.wism21, detail::lta11_ed_of(t, ac2, spcsig, ed_all, mdc, id1, id2, ism1, pi2)),
                    mul_f(t.wism1_21, detail::lta11_ed_of(t, ac2, spcsig, ed_all, mdc, id1, id2, ism2, pi2)));
      }
      const real ft = mul_f(qtl2[is - 1], sinbph);
      sa[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * (is - 1)] =
          detail::sbext_max(real(0.0f), mul_f(ft, sub_f(mul_f(edm, sub_f(em, e0)), mul_f(ed0, em))));
    }
  }

  // Assembly (swancom4.ftn:4073-4105): CG = 1.0 for ITRIAD == 11 (already inside qtl2!)
  for (int32_t is = 1; is <= isstop; ++is) {
    const real sigpi = mul_f(spcsig[is - 1], pi2);
    real cg_mul = real(1.0f);
    if constexpr (kMutants) {
      if (t.mutant == kSbotExtMutLta11ExtraCg) cg_mul = cgo1[is - 1];
    }
    for (int32_t iddum = idcmin[is - 1]; iddum <= idcmax[is - 1]; ++iddum) {
      const int32_t id0 = detail::sbext_wrap_id0(iddum, mdc);
      const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * (is - 1);
      const real sa_0 = sa[b];
      const real sa_p1 = sa[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * (is + t.isp1_2 - 1)];
      const real sa_p = sa[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * (is + t.isp2 - 1)];
      real stri = sub_f(sa_0, mul_f(real(2.0f), add_f(mul_f(t.wisp2, sa_p1), mul_f(t.wisp1_2, sa_p))));
      stri = mul_f(cg_mul, stri);
      if (stri > real(0.0f)) {
        const real dq = div_f(stri, sigpi);
        imatra[b] = add_f(imatra[b], dq);
        if (redc0) redc0[b] = add_f(redc0[b], dq);
      } else {
        const real dq = div_f(stri, detail::sbext_max(real(1.0e-18f), mul_f(ac2[b], sigpi)));
        imatda[b] = sub_f(imatda[b], dq);
        if (redc1) redc1[b] = add_f(redc1[b], dq);
      }
    }
  }
  return kSbotExtEvLta11Ran;
}

}  // namespace phys
}  // namespace swg
