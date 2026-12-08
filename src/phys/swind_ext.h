// Extended wind input formulations of SWAN 41.51 — standalone single-source CPU / CUDA header.
// Covers:
//   - SWIND0  : Cavaleri & Malanotte-Rizzoli (1981) linear growth (AGROW, IWIND >= 3, PWIND(31) > 1E-20)
//   - WNDPAR  : IWIND = 1 (1st-gen / GEN1, fixed ALPM = 0.0081) & IWIND = 2 (2nd-gen / GEN2, ETOTW ALPM)
//   - SWIND3  : IWIND = 3 (Snyder 1981 / Komen 1984 exponential growth, GEN3 KOMEN)
//   - SWIND4  : IWIND = 4 (Janssen 1989/1991 WAM4.5 quasi-linear iterative z0 / ze / tau_w / u*, GEN3 JANSSEN)
//   - SWIND5  : IWIND = 5 (Yan 1987 standard GEN3 YAN & Westhuysen-adapted GEN3 WESTH)
//
// Provenance:
//   SWAN 41.51 swancom1.ftn:7404-7501  SOURCE  (ANYWND, SWIND0, WNDPAR, SWIND3, SWIND4, SWIND5 dispatch)
//   SWAN 41.51 swancom3.ftn:357-528    WNDPAR  (IWIND = 1 & 2, ALPM, ALPMD, ALIM1D, DIRDIS, GROWW, bin source)
//   SWAN 41.51 swancom3.ftn:1300-1333  WINDP2  (ETOTW integration over wind sector above 0.7 FPM)
//   SWAN 41.51 swancom3.ftn:1770-1819  SWIND0  (linear growth, FREQ1 > 1 Hz rolloff, AICELOC ice scaling)
//   SWAN 41.51 swancom3.ftn:2066-2095  SWIND3  (Snyder / Komen exponential growth, AICELOC ice scaling)
//   SWAN 41.51 swancom3.ftn:2342-2671  SWIND4  (Janssen init/iter branches, HF tail, Newton-Raphson, Miles beta)
//   SWAN 41.51 swancom3.ftn:2874-2914  SWIND5  (Yan 1987 standard & IWCAP=7 adapted coefficients, AICELOC)
//   SWAN 41.51 swanmain.ftn:1721-1746  SWINIT  (default PWIND(1..17, 31) parameters)
//
// Operation order matches pinned serial gfortran -O left-to-right IEEE-754 arithmetic via non-contracted
// swg::math::detail::{add_f,sub_f,mul_f,div_f,sqrt_f} and policy-dispatched swg::math::{Strict,Prod}.
// Compile-time mutant isolation: template<bool kMutants = false> eliminates ALL mutant branches when false.
// Zero STL, zero dynamic allocation, zero exceptions, zero virtuals, zero static locals, zero bare double.
#pragma once
#include <cmath>
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/math.h"
#include "math/strict.h"

namespace swg {
namespace phys {

// Per-point / per-call witness & event flags (never silently swallow clamps or edge branches).
enum WindExtEvent : uint32_t {
  kWindEvSwind0Ran = 1u << 0,
  kWindEvSwind0Above1Hz = 1u << 1,
  kWindEvIceScaled = 1u << 2,
  kWindEvGen1Ran = 1u << 3,
  kWindEvGen2Ran = 1u << 4,
  kWindEvEdmlCapMax = 1u << 5,
  kWindEvEdmlCapMin = 1u << 6,
  kWindEvSwind3Ran = 1u << 7,
  kWindEvSwind4Init = 1u << 8,
  kWindEvSwind4Iter = 1u << 9,
  kWindEvSwind4HfEarlyBreak = 1u << 10,
  kWindEvSwind4TauwCap = 1u << 11,
  kWindEvSwind4NrClamp = 1u << 12,
  kWindEvSwind4NrEarlyExit = 1u << 13,
  kWindEvSwind5Ran = 1u << 14,
  kWindEvUnsupported = 1u << 15,
};

// Validation-only mutant IDs (compiled out completely when kMutants == false).
enum WindExtMutant : int32_t {
  kWindMutNone = 0,
  kWindMutSwind0Filter = 1,   // perturbs SWIND0 FILTER argument
  kWindMutWndparAlpm = 2,     // perturbs WNDPAR ALPM (IWIND=1,2)
  kWindMutSwind3Factor = 3,   // perturbs SWIND3 28.0 factor
  kWindMutSwind4Zalp = 4,     // perturbs SWIND4 ZALP (0.011 -> 0.012)
  kWindMutSwind5Cof1 = 5,     // perturbs SWIND5 COF1 (0.04 -> 0.041)
};

// Constant forcing / model parameters (defaults from SWAN 41.51 swanmain.ftn:1721-1746).
struct WindExtConst {
  int32_t iwind = 3;   // 1=GEN1, 2=GEN2, 3=SWIND3(Komen/Snyder), 4=SWIND4(Janssen), 5=SWIND5(Yan/Westh)
  int32_t iwcap = 1;   // used by SWIND5: 7 -> Westhuysen adapted Yan fit, else standard Yan fit
  int32_t igen = 3;    // used by WNDPAR DIRDIS: (iter == 1 && igen == 3) -> 0.434917 * cosdif^0.6
  real pi = real(3.14159265358979323846f);
  real pi2 = real(6.28318530717958647692f);
  real grav = real(9.81f);
  real ddir = real(0.0f);
  real xis = real(0.0f);     // relative frequency increment SPCSIG(MSC2)/SPCSIG(MSC1) (swancom4.ftn:239)
  real frinth = real(0.0f);  // SQRT(EXP(FRINTF)) (swanpre1.ftn:4828-4829)
  real frintf = real(0.0f);  // ALOG(SHIG/SLOW)/FLOAT(MSC-1) = df/f (swanpre1.ftn:4827)
  real pwtail6 = real(0.0f); // PWTAIL(6) for WINDP2 tail
  real icewind = real(0.0f); // sea-ice wind scaling parameter ICEWIND (swancom3.ftn:2354)
  // PWIND(1..17, 31)
  real pwind1 = real(188.0f);
  real pwind2 = real(0.59f);
  real pwind3 = real(0.12f);
  real pwind4 = real(250.0f);
  real pwind5 = real(0.0023f);
  real pwind6 = real(-0.223f);
  real pwind9 = real(1.28f / 1025.0f);  // PWIND(16) / RHO
  real pwind10 = real(0.0036f);
  real pwind11 = real(0.00123f);
  real pwind12 = real(1.0f);
  real pwind13 = real(0.13f);
  real pwind14 = real(0.01f);     // ALPHA (Charnock)
  real pwind15 = real(0.41f);     // XKAPPA (von Karman)
  real pwind16 = real(1.28f);     // RHOA
  real pwind17 = real(1025.0f);   // RHOW
  real pwind31 = real(0.0f);      // AGROW linear growth constant (0.0015 when AGROW enabled)
  int32_t mutant = kWindMutNone;  // validation-only; ignored when kMutants == false
};

namespace detail {

SWG_FN real wext_abs(real x) {
  return math::detail::u32_to_f32(math::detail::f32_to_u32(x) & 0x7fffffffu);
}

// gfortran -O MAX(a, b) -> maxss b, a (returns first operand when a > b, second otherwise).
SWG_FN real wext_max(real a, real b) { return a > b ? a : b; }

// gfortran -O MIN(a, b) -> minss b, a (returns first operand when a < b, second otherwise).
SWG_FN real wext_min(real a, real b) { return a < b ? a : b; }

SWG_FN int32_t wext_wrap_id0(int32_t iddum, int32_t mdc) {
  const int32_t r = (iddum - 1 + mdc) % mdc;
  return r < 0 ? (r + mdc) : r;
}

SWG_FN bool wext_anywnd(int32_t id0, int32_t idwmin, int32_t idwmax, int32_t mdc) {
  if (idwmax < idwmin) return false;
  if (idwmax - idwmin + 1 >= mdc) return true;
  int32_t d = (id0 + 1 - idwmin) % mdc;
  if (d < 0) d += mdc;
  return (idwmin + d) <= idwmax;
}

}  // namespace detail

// Host helper: evaluate COS(THETAW), SIN(THETAW) with host glibc libm (ForcingEpoch frozen).
inline void wind_ext_trig_host(real thetaw, real* ctw, real* stw) {
  *ctw = std::cos(thetaw);
  *stw = std::sin(thetaw);
}

// =========================================================================================================
// 1. SWIND0 — Cavaleri & Malanotte-Rizzoli (1981) linear growth (AGROW)
//    SWAN 41.51 swancom3.ftn:1770-1819 SWIND0
//    Called by SOURCE when IWIND >= 3 && PWIND(31) > 1.E-20 (swancom1.ftn:7417-7422).
// =========================================================================================================
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN real swind0_bin_term(const WindExtConst& c, real sigma, real spcdir_cos, real spcdir_sin, real ctw, real stw,
                            real ufric, real aiceloc, bool anywnd, uint32_t* ev = nullptr) {
  using namespace math::detail;
  const real fpm = div_f(c.grav, mul_f(real(28.0f), ufric));                                     // :1774
  if (!anywnd || !(sigma >= mul_f(real(0.7f), fpm))) return real(0.0f);                          // :1794
  real temp1 = div_f(c.pwind31, mul_f(mul_f(mul_f(c.grav, c.grav), real(2.0f)), c.pi));          // :1775
  if (aiceloc > real(0.0f)) {                                                                    // :1776-1779
    const real fac_ice = sub_f(real(1.0f), mul_f(aiceloc, sub_f(real(1.0f), c.icewind)));
    temp1 = mul_f(temp1, fac_ice);
    if (ev) *ev |= kWindEvIceScaled;
  }
  const real argu = detail::wext_min(real(2.0f), div_f(fpm, sigma));                             // :1787
  const real a2 = mul_f(argu, argu);
  real neg_a4 = -mul_f(a2, a2);
  if constexpr (kMutants) {
    if (c.mutant == kWindMutSwind0Filter) neg_a4 = mul_f(neg_a4, real(1.05f));
  }
  const real filter = Profile::expf(neg_a4);                                                     // :1788
  const real temp2 = div_f(temp1, sigma);                                                        // :1791
  const real cosdif = add_f(mul_f(spcdir_cos, ctw), mul_f(spcdir_sin, stw));                     // :1796
  const real u_cos = mul_f(ufric, detail::wext_max(real(0.0f), cosdif));                         // :1797
  const real u2 = mul_f(u_cos, u_cos);
  const real temp3 = mul_f(u2, u2);
  real swinea = detail::wext_max(real(0.0f), mul_f(mul_f(temp2, temp3), filter));                // :1798
  const real freq1 = div_f(sigma, c.pi2);                                                        // :1800
  real reduc = real(1.0f);
  if (freq1 > real(1.0f)) {                                                                      // :1801-1805
    reduc = Profile::powi(freq1, -3);
    if (ev) *ev |= kWindEvSwind0Above1Hz;
  }
  swinea = mul_f(reduc, swinea);                                                                 // :1806
  return swinea;
}

template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t swind0_point(const WindExtConst& c, int32_t mdc, int32_t isstop, const int32_t* idcmin,
                             const int32_t* idcmax, int32_t idwmin, int32_t idwmax, const real* spcsig,
                             const real* spcdir_cos, const real* spcdir_sin, real ctw, real stw, real ufric,
                             real aiceloc, real* imatra, real* genc0 = nullptr) {
  using namespace math::detail;
  uint32_t ev = kWindEvSwind0Ran;
  const real fpm = div_f(c.grav, mul_f(real(28.0f), ufric));
  real temp1 = div_f(c.pwind31, mul_f(mul_f(mul_f(c.grav, c.grav), real(2.0f)), c.pi));
  if (aiceloc > real(0.0f)) {
    const real fac_ice = sub_f(real(1.0f), mul_f(aiceloc, sub_f(real(1.0f), c.icewind)));
    temp1 = mul_f(temp1, fac_ice);
    ev |= kWindEvIceScaled;
  }
  for (int32_t is = 0; is < isstop; ++is) {
    const real sigma = spcsig[is];
    const real argu = detail::wext_min(real(2.0f), div_f(fpm, sigma));
    const real a2 = mul_f(argu, argu);
    real neg_a4 = -mul_f(a2, a2);
    if constexpr (kMutants) {
      if (c.mutant == kWindMutSwind0Filter) neg_a4 = mul_f(neg_a4, real(1.05f));
    }
    const real filter = Profile::expf(neg_a4);
    const real temp2 = div_f(temp1, sigma);
    const real freq1 = div_f(sigma, c.pi2);
    real reduc = real(1.0f);
    if (freq1 > real(1.0f)) {
      reduc = Profile::powi(freq1, -3);
      ev |= kWindEvSwind0Above1Hz;
    }
    const bool sig_ok = (sigma >= mul_f(real(0.7f), fpm));
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::wext_wrap_id0(iddum, mdc);
      if (sig_ok && detail::wext_anywnd(id0, idwmin, idwmax, mdc)) {
        const real cosdif = add_f(mul_f(spcdir_cos[id0], ctw), mul_f(spcdir_sin[id0], stw));
        const real u_cos = mul_f(ufric, detail::wext_max(real(0.0f), cosdif));
        const real u2 = mul_f(u_cos, u_cos);
        const real temp3 = mul_f(u2, u2);
        const real swinea = mul_f(reduc, detail::wext_max(real(0.0f), mul_f(mul_f(temp2, temp3), filter)));
        const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
        imatra[b] = add_f(imatra[b], swinea);
        if (genc0) genc0[b] = add_f(genc0[b], swinea);
      }
    }
  }
  return ev;
}

// =========================================================================================================
// 2. WNDPAR — IWIND = 1 (GEN1, Snyder 1st-gen) & IWIND = 2 (GEN2, Holthuijsen-de Boer 2nd-gen)
//    SWAN 41.51 swancom3.ftn:357-528 WNDPAR + :1300-1333 WINDP2
// =========================================================================================================
struct WndparExtState {
  real twopi = real(0.0f);
  real sigpkd = real(0.0f);
  real fpm = real(0.0f);
  real alpm = real(0.0f);
  real facta = real(0.0f);
  real factor_on_sin = real(1.0f);
};

// SWAN 41.51 swancom3.ftn:1300-1333 WINDP2: wind-sea energy ETOTW above 0.7 * FPM.
template <class Ac2At>
SWG_FN real windp2_ext_etotw(Ac2At ac2_at, const real* spcsig, int32_t msc, int32_t mdc, int32_t idwmin,
                             int32_t idwmax, real fpm, real frinth, real frintf, real ddir, real pwtail6) {
  using namespace math::detail;
  int32_t isfpm = msc - 1;
  real facint = real(0.0f);
  const real thr = mul_f(real(0.7f), fpm);
  for (int32_t is = 0; is < msc; ++is) {
    const real sig = spcsig[is];
    if (mul_f(frinth, sig) > thr) {
      isfpm = is;
      facint = div_f(sub_f(frinth, div_f(thr, sig)), sub_f(frinth, div_f(real(1.0f), frinth)));
      break;
    }
  }
  real etotw = real(0.0f);
  real sig = real(0.0f);
  real atotd = real(0.0f);
  for (int32_t is = isfpm; is < msc; ++is) {
    sig = spcsig[is];
    atotd = real(0.0f);
    for (int32_t iddum = idwmin; iddum <= idwmax; ++iddum) {
      atotd = add_f(atotd, ac2_at(detail::wext_wrap_id0(iddum, mdc), is));
    }
    const real sig2 = mul_f(sig, sig);
    if (is == isfpm) {
      etotw = add_f(etotw, mul_f(mul_f(mul_f(mul_f(facint, frintf), sig2), ddir), atotd));
    } else {
      etotw = add_f(etotw, mul_f(mul_f(mul_f(frintf, sig2), ddir), atotd));
    }
  }
  etotw = add_f(etotw, mul_f(mul_f(mul_f(pwtail6, mul_f(sig, sig)), ddir), atotd));
  return etotw;
}

// SWAN 41.51 swancom3.ftn:368-409, 457 WNDPAR point scalar preparation (IWIND = 1 or 2).
template <class Profile = math::Strict, bool kMutants = false, class Ac2At>
SWG_FN WndparExtState wndpar_ext_prepare(const WindExtConst& c, int32_t mdc, int32_t msc, Ac2At ac2_at,
                                         const real* spcsig, int32_t idwmin, int32_t idwmax, real dep2,
                                         real wind10, real aiceloc, uint32_t* ev = nullptr) {
  using namespace math::detail;
  WndparExtState st;
  st.twopi = mul_f(real(2.0f), c.pi);                                                            // :368
  const real w2 = mul_f(wind10, wind10);
  const real dnd = detail::wext_min(real(50.0f), div_f(mul_f(c.grav, dep2), w2));                // :369
  const real sigpk = div_f(mul_f(mul_f(st.twopi, real(0.13f)), c.grav), wind10);                 // :370
  st.sigpkd = div_f(sigpk, Profile::tanhf(mul_f(real(0.833f), Profile::powf(dnd, real(0.375f)))));  // :371
  st.fpm = st.sigpkd;                                                                            // :372
  st.factor_on_sin = sub_f(real(1.0f), mul_f(aiceloc, sub_f(real(1.0f), c.icewind)));            // :376

  real alpm = real(0.0081f);
  if (c.iwind == 1) {                                                                            // :378-382
    alpm = real(0.0081f);
    if (ev) *ev |= kWindEvGen1Ran;
  } else {                                                                                       // :384-402 (IWIND=2)
    if (ev) *ev |= kWindEvGen2Ran;
    const real etotw = windp2_ext_etotw(ac2_at, spcsig, msc, mdc, idwmin, idwmax, st.fpm,
                                        c.frinth, c.frintf, c.ddir, c.pwtail6);
    const real w4 = mul_f(w2, w2);
    real edml = div_f(mul_f(mul_f(c.grav, c.grav), etotw), w4);
    if (c.pwind10 < edml) {
      edml = c.pwind10;
      if (ev) *ev |= kWindEvEdmlCapMax;
    }
    if (edml < real(1.0e-25f)) {
      edml = real(1.0e-25f);
      if (ev) *ev |= kWindEvEdmlCapMin;
    }
    const real arg1 = detail::wext_abs(c.pwind6);
    alpm = detail::wext_max(real(0.0081f), mul_f(c.pwind5, Profile::powf(div_f(real(1.0f), edml), arg1)));
  }
  const real alpmd = add_f(real(0.0081f), mul_f(sub_f(real(0.013f), real(0.0081f)), Profile::expf(-dnd)));  // :407
  alpm = detail::wext_min(real(0.155f), detail::wext_max(alpmd, alpm));                          // :408
  if constexpr (kMutants) {
    if (c.mutant == kWindMutWndparAlpm) alpm = mul_f(alpm, real(1.02f));
  }
  st.alpm = alpm;
  // FACTA = PWIND(1) * PI * PWIND(9)**2 * PWIND(11)**2 / GRAV**2 (:457)
  const real p9_2 = mul_f(c.pwind9, c.pwind9);
  const real p11_2 = mul_f(c.pwind11, c.pwind11);
  st.facta = div_f(mul_f(mul_f(mul_f(c.pwind1, c.pi), p9_2), p11_2), mul_f(c.grav, c.grav));
  return st;
}

// SWAN 41.51 swancom3.ftn:416-441, 460-517 WNDPAR per-bin evaluation (IWIND = 1 or 2).
struct WndparExtBin {
  real exp_term = real(0.0f);
  real imp_term = real(0.0f);
};

template <class Profile = math::Strict>
SWG_FN WndparExtBin wndpar_ext_bin(const WindExtConst& c, const WndparExtState& st, int32_t iter,
                                   bool in_wind_sector, real ac2cen, real spcdir_cos, real spcdir_sin,
                                   real ctw, real stw, real sigma, real kwave, real cgo, real wind10,
                                   real aiceloc, uint32_t* ev = nullptr) {
  using namespace math::detail;
  const real cosdif = add_f(mul_f(spcdir_cos, ctw), mul_f(spcdir_sin, stw));                     // :423, :467
  real alimw = real(0.0f);
  bool groww = false;
  if (in_wind_sector) {                                                                          // :416-441
    const real k3 = mul_f(mul_f(kwave, kwave), kwave);
    const real temp1 = div_f(st.alpm, mul_f(mul_f(real(2.0f), k3), cgo));
    const real arg2 = detail::wext_min(real(2.0f), div_f(st.sigpkd, sigma));
    const real a2 = mul_f(arg2, arg2);
    const real temp2 = Profile::expf(mul_f(div_f(real(-5.0f), real(4.0f)), mul_f(a2, a2)));
    const real alim1d = div_f(mul_f(temp1, temp2), sigma);
    real dirdis;
    if (iter == 1 && c.igen == 3) {                                                              // :429-433
      dirdis = mul_f(real(0.434917f), Profile::powf(detail::wext_max(real(0.0f), cosdif), real(0.6f)));
    } else {
      dirdis = mul_f(div_f(real(2.0f), c.pi), mul_f(cosdif, cosdif));
    }
    alimw = mul_f(alim1d, dirdis);
    groww = (ac2cen <= alimw);
  }

  WndparExtBin r;
  const real sigtpi = mul_f(sigma, st.twopi);                                                    // :461
  const real cinv = div_f(kwave, sigma);                                                         // :462
  const real factb = div_f(mul_f(mul_f(c.pwind2, c.pwind9), sigma), st.twopi);                   // :463
  if (groww) {                                                                                   // :473-487
    real adum = real(0.0f);
    if (sigma >= mul_f(real(0.7f), st.sigpkd)) {
      const real wc = mul_f(wind10, cosdif);
      const real wc2 = mul_f(wc, wc);
      const real raw = mul_f(st.facta, mul_f(wc2, wc2));
      adum = detail::wext_max(real(0.0f), div_f(raw, sigtpi));
    }
    real bdum = detail::wext_max(real(0.0f), sub_f(mul_f(mul_f(wind10, cinv), cosdif), c.pwind3));
    bdum = mul_f(mul_f(factb, bdum), real(5.0f));
    r.exp_term = add_f(adum, mul_f(bdum, ac2cen));
  } else if (ac2cen > real(0.0f)) {                                                              // :488-503
    real tauinv = real(0.0f);
    if (!(cosdif < real(0.0f))) {
      const real num = mul_f(mul_f(mul_f(sigma, sigma), wind10), detail::wext_abs(cosdif));
      const real den = mul_f(mul_f(c.pwind4, c.grav), mul_f(st.twopi, st.twopi));
      tauinv = div_f(num, den);
    }
    r.exp_term = mul_f(tauinv, alimw);
    r.imp_term = tauinv;
  }
  if (aiceloc > real(0.0f)) {                                                                    // :505-508
    r.exp_term = mul_f(r.exp_term, st.factor_on_sin);
    r.imp_term = mul_f(r.imp_term, st.factor_on_sin);
    if (ev) *ev |= kWindEvIceScaled;
  }
  return r;
}

template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t wndpar_ext_point(const WindExtConst& c, int32_t mdc, int32_t msc, int32_t isstop,
                                 const int32_t* idcmin, const int32_t* idcmax, int32_t idwmin, int32_t idwmax,
                                 int32_t iter, const real* ac2, const real* spcsig, const real* spcdir_cos,
                                 const real* spcdir_sin, const real* kwave1, const real* cgo1, real dep2,
                                 real wind10, real ctw, real stw, real aiceloc, real* imatra, real* imatda,
                                 real* genc0 = nullptr, real* genc1 = nullptr) {
  using namespace math::detail;
  uint32_t ev = 0u;
  auto ac2_at = [=](int32_t id0, int32_t is0) -> real {
    return ac2[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is0];
  };
  const WndparExtState st = wndpar_ext_prepare<Profile, kMutants>(
      c, mdc, msc, ac2_at, spcsig, idwmin, idwmax, dep2, wind10, aiceloc, &ev);
  for (int32_t is = 0; is < isstop; ++is) {
    const real sigma = spcsig[is];
    const real k = kwave1[is];
    const real cg = cgo1[is];
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::wext_wrap_id0(iddum, mdc);
      const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
      const bool in_ws = detail::wext_anywnd(id0, idwmin, idwmax, mdc);
      const WndparExtBin wb = wndpar_ext_bin<Profile>(
          c, st, iter, in_ws, ac2[b], spcdir_cos[id0], spcdir_sin[id0], ctw, stw, sigma, k, cg,
          wind10, aiceloc, &ev);
      imatra[b] = add_f(imatra[b], wb.exp_term);
      imatda[b] = add_f(imatda[b], wb.imp_term);
      if (genc0) genc0[b] = add_f(genc0[b], wb.exp_term);
      if (genc1) genc1[b] = sub_f(genc1[b], wb.imp_term);
    }
  }
  return ev;
}

// =========================================================================================================
// 3. SWIND3 — IWIND = 3 (Snyder 1981 / Komen 1984 exponential growth, GEN3 KOMEN)
//    SWAN 41.51 swancom3.ftn:2066-2095 SWIND3
// =========================================================================================================
template <bool kMutants = false>
SWG_FN real swind3_swineb(const WindExtConst& c, real sigma, real kwave, real spcdir_cos, real spcdir_sin,
                          real ctw, real stw, real ufric, real aiceloc, uint32_t* ev = nullptr) {
  using namespace math::detail;
  real temp1 = mul_f(real(0.25f), c.pwind9);                                                     // :2068
  if (aiceloc > real(0.0f)) {                                                                    // :2069-2072
    const real fac_ice = sub_f(real(1.0f), mul_f(aiceloc, sub_f(real(1.0f), c.icewind)));
    temp1 = mul_f(temp1, fac_ice);
    if (ev) *ev |= kWindEvIceScaled;
  }
  real fac28 = real(28.0f);
  if constexpr (kMutants) {
    if (c.mutant == kWindMutSwind3Factor) fac28 = real(28.05f);
  }
  const real temp2 = mul_f(fac28, ufric);                                                        // :2073
  const real cinv = div_f(kwave, sigma);                                                         // :2076
  const real temp3 = mul_f(temp2, cinv);                                                         // :2077
  const real cosdif = add_f(mul_f(spcdir_cos, ctw), mul_f(spcdir_sin, stw));                     // :2082
  const real s0 = mul_f(temp1, sub_f(mul_f(temp3, cosdif), real(1.0f)));                         // :2083
  return detail::wext_max(real(0.0f), mul_f(s0, sigma));                                         // :2084
}

template <bool kMutants = false>
SWG_FN uint32_t swind3_point(const WindExtConst& c, int32_t mdc, int32_t isstop, const int32_t* idcmin,
                             const int32_t* idcmax, int32_t idwmin, int32_t idwmax, const real* ac2,
                             const real* spcsig, const real* spcdir_cos, const real* spcdir_sin,
                             const real* kwave1, real ctw, real stw, real ufric, real aiceloc,
                             real* imatra, real* genc0 = nullptr) {
  using namespace math::detail;
  uint32_t ev = kWindEvSwind3Ran;
  real temp1 = mul_f(real(0.25f), c.pwind9);
  if (aiceloc > real(0.0f)) {
    const real fac_ice = sub_f(real(1.0f), mul_f(aiceloc, sub_f(real(1.0f), c.icewind)));
    temp1 = mul_f(temp1, fac_ice);
    ev |= kWindEvIceScaled;
  }
  real fac28 = real(28.0f);
  if constexpr (kMutants) {
    if (c.mutant == kWindMutSwind3Factor) fac28 = real(28.05f);
  }
  const real temp2 = mul_f(fac28, ufric);
  for (int32_t is = 0; is < isstop; ++is) {
    const real sigma = spcsig[is];
    const real temp3 = mul_f(temp2, div_f(kwave1[is], sigma));
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::wext_wrap_id0(iddum, mdc);
      if (detail::wext_anywnd(id0, idwmin, idwmax, mdc)) {
        const real cosdif = add_f(mul_f(spcdir_cos[id0], ctw), mul_f(spcdir_sin[id0], stw));
        const real swineb = detail::wext_max(real(0.0f), mul_f(mul_f(temp1, sub_f(mul_f(temp3, cosdif), real(1.0f))), sigma));
        const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
        const real ds = mul_f(swineb, ac2[b]);
        imatra[b] = add_f(imatra[b], ds);
        if (genc0) genc0[b] = add_f(genc0[b], ds);
      }
    }
  }
  return ev;
}

// =========================================================================================================
// 4. SWIND4 — IWIND = 4 (Janssen 1989/1991 WAM4.5 quasi-linear iterative z0 / ze / tau_w / u*)
//    SWAN 41.51 swancom3.ftn:2342-2671 SWIND4
//    Preserves three verified SWAN 41.51 quirks verbatim for bitwise oracle fidelity:
//      Quirk A (:2478): SIGHF1 = SIGMAX inside DO J=1,50 AFTER DS/ZCNHF1/ZCNHF2 and BEFORE CW1/SE1.
//      Quirk B (:2519): IF (AUX == 0.) GOTO 5000 sits INSIDE the IDDUM loop (breaks out of both loops).
//      Quirk C (:2589): Newton-Raphson exits BEFORE TAUTOT = TAUNEW when |TAUNEW - TAUTOT| <= 1.E-5.
// =========================================================================================================
struct Swind4State {
  real ufric = real(0.0f);
  real ze = real(0.0f);
  real zo = real(0.0f);
  real tauw = real(0.0f);
  int32_t hf_steps = 0;
  int32_t nr_iters = 0;
};

// SWAN 41.51 swancom3.ftn:2356, 2365, 2373: first-init vs wave-stress iteration predicate.
SWG_FN bool swind4_is_init_step(int32_t nstatc, int32_t it, int32_t icond, int32_t iter) {
  if (nstatc == 1 && it == 1) return true;
  if (nstatc == 0 && icond == 4 && iter == 1) return true;
  if (nstatc == 0 && icond != 4 && iter == 2) return true;
  return false;
}

// Phase 1 of SWIND4: update (USTAR, ZELEN, TAUWV) via resolved + HF tail wave stress & Newton-Raphson.
template <class Profile = math::Strict, bool kMutants = false, class Ac2At>
SWG_FN uint32_t swind4_update_stress(const WindExtConst& c, int32_t mdc, int32_t msc, int32_t idwmin,
                                     int32_t idwmax, int32_t nstatc, int32_t it, int32_t icond, int32_t iter,
                                     Ac2At ac2_at, const real* spcsig, const real* spcdir_cos,
                                     const real* spcdir_sin, const real* kwave1, real wind10, real ctw,
                                     real stw, real ufric_in, real& ustar_io, real& zelen_io, real& tauwv_io,
                                     Swind4State* out_st) {
  using namespace math::detail;
  uint32_t ev = 0u;
  const real alpha = c.pwind14;                                                                  // :2342
  const real xkappa = c.pwind15;                                                                 // :2343
  const real rhoa = c.pwind16;                                                                   // :2344
  const real zten = real(10.0f);                                                                 // :2347
  const real ratio = real(0.75f);                                                                // :2348
  const real betamx = real(1.2f);                                                                // :2349
  const real f1 = div_f(betamx, mul_f(xkappa, xkappa));                                          // :2350
  real zalp = real(0.011f);                                                                      // :2351
  if constexpr (kMutants) {
    if (c.mutant == kWindMutSwind4Zalp) zalp = real(0.012f);
  }

  Swind4State st;
  if (swind4_is_init_step(nstatc, it, icond, iter)) {                                            // :2356-2383
    ev |= kWindEvSwind4Init;
    const real zo = div_f(mul_f(mul_f(alpha, ufric_in), ufric_in), c.grav);
    const real ze = div_f(zo, sqrt_f(sub_f(real(1.0f), ratio)));
    ustar_io = ufric_in;
    zelen_io = ze;
    st.ufric = ufric_in;
    st.ze = ze;
    st.zo = zo;
    st.tauw = tauwv_io;
    if (out_st) *out_st = st;
    return ev;
  }

  ev |= kWindEvSwind4Iter;
  real ufric = ustar_io;                                                                         // :2390
  real ze = zelen_io;                                                                            // :2391
  real tauwx = real(0.0f);
  real tauwy = real(0.0f);
  real txhfr = real(0.0f);
  real tyhfr = real(0.0f);
  const real ufric2 = mul_f(ufric, ufric);                                                       // :2401

  // Resolved spectral wave-stress integral (:2403-2464)
  for (int32_t is = 0; is < msc - 1; ++is) {
    const real sigma1 = spcsig[is];
    const real sigma2 = spcsig[is + 1];
    const real waven1 = kwave1[is];
    const real waven2 = kwave1[is + 1];
    const real ds = sub_f(sigma2, sigma1);
    const real cw1 = div_f(sigma1, waven1);
    const real cw2 = div_f(sigma2, waven2);
    const real zcn1 = Profile::logf(div_f(mul_f(c.grav, ze), mul_f(cw1, cw1)));
    const real zcn2 = Profile::logf(div_f(mul_f(c.grav, ze), mul_f(cw2, cw2)));
    const real ux1 = add_f(div_f(ufric, cw1), zalp);
    const real ux2 = add_f(div_f(ufric, cw2), zalp);
    const real x1 = mul_f(ux1, ux1);
    const real x2 = mul_f(ux2, ux2);
    const real sig1_3 = mul_f(mul_f(sigma1, sigma1), sigma1);
    const real sig2_3 = mul_f(mul_f(sigma2, sigma2), sigma2);
    for (int32_t iddum = idwmin; iddum <= idwmax; ++iddum) {
      const int32_t id0 = detail::wext_wrap_id0(iddum, mdc);
      const real coswav = spcdir_cos[id0];
      const real sinwav = spcdir_sin[id0];
      const real cosdif = add_f(mul_f(coswav, ctw), mul_f(sinwav, stw));
      const real cos1 = detail::wext_max(real(0.0f), cosdif);
      const real cos2 = mul_f(cos1, cos1);
      real beta1 = real(0.0f);
      real beta2 = real(0.0f);
      if (cos1 > real(0.01f)) {                                                                  // :2428-2435
        const real zarg1 = div_f(xkappa, mul_f(ux1, cos1));
        const real zarg2 = div_f(xkappa, mul_f(ux2, cos1));
        const real zlog1 = add_f(zcn1, zarg1);
        const real zlog2 = add_f(zcn2, zarg2);
        if (zlog1 < real(0.0f)) {
          const real zl1_2 = mul_f(zlog1, zlog1);
          beta1 = mul_f(mul_f(mul_f(f1, x1), Profile::expf(zlog1)), mul_f(zl1_2, zl1_2));
        }
        if (zlog2 < real(0.0f)) {
          const real zl2_2 = mul_f(zlog2, zlog2);
          beta2 = mul_f(mul_f(mul_f(f1, x2), Profile::expf(zlog2)), mul_f(zl2_2, zl2_2));
        }
      }
      const real se1 = mul_f(mul_f(beta1, sig1_3), ac2_at(id0, is));                             // :2440
      const real se2 = mul_f(mul_f(beta2, sig2_3), ac2_at(id0, is + 1));                         // :2441
      const real base = mul_f(mul_f(real(0.5f), add_f(se1, se2)), ds);
      tauwx = add_f(tauwx, mul_f(mul_f(base, coswav), cos2));                                    // :2443
      tauwy = add_f(tauwy, mul_f(mul_f(base, sinwav), cos2));                                    // :2444
    }
  }

  // High-frequency tail wave stress (:2470-2532) — Quirk A (:2478) & Quirk B (:2519) reproduced verbatim.
  const real sigmax = spcsig[msc - 1];
  // SIGMAX**6: pinned gfortran -O expands x**6 as (x*x*x)*(x*x*x) (swancom3.ftn:2508, m1pos_case.cpp:76)
  const real sm3 = mul_f(mul_f(sigmax, sigmax), sigmax);
  const real sigmax6 = mul_f(sm3, sm3);
  const real grav2 = mul_f(c.grav, c.grav);
  real sighf1 = sigmax;
  bool hf_done = false;
  for (int32_t j = 1; j <= 50 && !hf_done; ++j) {
    st.hf_steps = j;
    const real sighf2 = mul_f(c.xis, sighf1);                                                    // :2473
    const real ds = sub_f(sighf2, sighf1);                                                       // :2474
    const real zcnhf1 = Profile::logf(div_f(mul_f(ze, mul_f(sighf1, sighf1)), c.grav));          // :2475
    const real zcnhf2 = Profile::logf(div_f(mul_f(ze, mul_f(sighf2, sighf2)), c.grav));          // :2476
    real aux = real(0.0f);                                                                       // :2477
    sighf1 = sigmax;  // Quirk A (swancom3.ftn:2478): intentional verbatim SWAN 41.51 reset
    const real cw1 = div_f(c.grav, sighf1);                                                      // :2479
    const real cw2 = div_f(c.grav, sighf2);                                                      // :2480
    for (int32_t iddum = idwmin; iddum <= idwmax; ++iddum) {
      const int32_t id0 = detail::wext_wrap_id0(iddum, mdc);
      const real coswav = spcdir_cos[id0];
      const real sinwav = spcdir_sin[id0];
      const real cosdif = add_f(mul_f(coswav, ctw), mul_f(sinwav, stw));
      const real cos1 = detail::wext_max(real(0.0f), cosdif);
      const real cos2 = mul_f(cos1, cos1);
      real beta1 = real(0.0f);
      real beta2 = real(0.0f);
      if (cos1 > real(0.01f)) {                                                                  // :2493-2502
        const real zahf1 = div_f(xkappa, add_f(div_f(ufric, cw1), zalp));
        const real zahf2 = div_f(xkappa, add_f(div_f(ufric, cw2), zalp));
        const real zlog1 = add_f(zcnhf1, zahf1);
        const real zlog2 = add_f(zcnhf2, zahf2);
        if (zlog1 < real(0.0f)) {
          const real zl1_2 = mul_f(zlog1, zlog1);
          beta1 = mul_f(mul_f(f1, Profile::expf(zlog1)), mul_f(zl1_2, zl1_2));
        }
        if (zlog2 < real(0.0f)) {
          const real zl2_2 = mul_f(zlog2, zlog2);
          beta2 = mul_f(mul_f(f1, Profile::expf(zlog2)), mul_f(zl2_2, zl2_2));
        }
        aux = add_f(add_f(aux, beta1), beta2);
      }
      const real fachfr = div_f(mul_f(mul_f(sigmax6, ac2_at(id0, msc - 1)), cos2), grav2);       // :2508
      const real se1 = div_f(mul_f(fachfr, beta1), sighf1);                                      // :2510
      const real se2 = div_f(mul_f(fachfr, beta2), sighf2);                                      // :2511
      const real base = mul_f(mul_f(real(0.5f), add_f(se1, se2)), ds);
      txhfr = add_f(txhfr, mul_f(base, coswav));                                                 // :2513
      tyhfr = add_f(tyhfr, mul_f(base, sinwav));                                                 // :2514
      if (aux == real(0.0f)) {  // Quirk B (swancom3.ftn:2519): breaks out of BOTH loops immediately
        ev |= kWindEvSwind4HfEarlyBreak;
        hf_done = true;
        break;
      }
    }
    if (!hf_done) sighf1 = sighf2;                                                               // :2530
  }

  // Total stress & wave stress cap (:2539-2550)
  real tautot = mul_f(rhoa, ufric2);                                                             // :2539
  tauwx = add_f(tauwx, mul_f(txhfr, ufric2));                                                    // :2541
  tauwy = add_f(tauwy, mul_f(tyhfr, ufric2));                                                    // :2542
  real tauw = mul_f(mul_f(rhoa, c.ddir), sqrt_f(add_f(mul_f(tauwx, tauwx), mul_f(tauwy, tauwy))));  // :2549
  const real tauw_cap = mul_f(real(0.999f), tautot);                                             // :2550
  if (tauw > tauw_cap) {
    tauw = tauw_cap;
    ev |= kWindEvSwind4TauwCap;
  }

  // Newton-Raphson for TAUTOT (:2558-2593) — Quirk C (:2589) exits before TAUTOT = TAUNEW
  const real fb = div_f(mul_f(mul_f(zten, rhoa), c.grav), alpha);                                // :2561
  const real sqrt_rhoa_w_k = mul_f(mul_f(sqrt_f(rhoa), wind10), xkappa);                         // :2569
  for (int32_t ii = 1; ii <= 20; ++ii) {
    st.nr_iters = ii;
    const real fa = sqrt_f(sub_f(real(1.0f), div_f(tauw, tautot)));                              // :2560
    const real fc = mul_f(fa, sub_f(div_f(fb, tautot), real(1.0f)));                             // :2562
    const real fd = sqrt_f(tautot);                                                              // :2563
    const real fe = Profile::logf(add_f(fc, real(1.0f)));                                        // :2564
    const real fcen = sub_f(mul_f(fd, fe), sqrt_rhoa_w_k);                                       // :2569
    const real ff1 = div_f(mul_f(real(0.5f), fe), fd);                                           // :2570
    const real ff2 = sub_f(div_f(mul_f(mul_f(real(0.5f), tauw), fc), fa), mul_f(fa, fb));        // :2571
    // TAUTOT**1.5: pinned gfortran -O calls powf@plt (swancom3.ftn:2572; objdump swancom3.o swind4_)
    const real ff3 = mul_f(Profile::powf(tautot, real(1.5f)), add_f(fc, fa));                    // :2572
    const real dcen = add_f(ff1, div_f(ff2, ff3));                                               // :2573
    real taunew = sub_f(tautot, div_f(fcen, dcen));                                              // :2577
    if (taunew <= tauw) {                                                                        // :2588
      taunew = mul_f(real(0.5f), add_f(tautot, tauw));
      ev |= kWindEvSwind4NrClamp;
    }
    if (detail::wext_abs(sub_f(taunew, tautot)) <= real(1.0e-5f)) {                              // :2589 Quirk C
      ev |= kWindEvSwind4NrEarlyExit;
      break;
    }
    tautot = taunew;                                                                             // :2591
  }

  ufric = sqrt_f(div_f(tautot, rhoa));                                                           // :2595
  const real zo = div_f(mul_f(mul_f(alpha, ufric), ufric), c.grav);                              // :2605
  ze = div_f(zo, sqrt_f(sub_f(real(1.0f), div_f(tauw, tautot))));                                // :2606
  ustar_io = ufric;                                                                              // :2608
  zelen_io = ze;                                                                                 // :2609
  tauwv_io = tauw;                                                                               // :2610
  st.ufric = ufric;
  st.ze = ze;
  st.zo = zo;
  st.tauw = tauw;
  if (out_st) *out_st = st;
  return ev;
}

// Phase 2 of SWIND4: Miles parameter beta & exponential input term SWINEB (:2622-2671).
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN real swind4_swineb(const WindExtConst& c, real sigma, real kwave, real spcdir_cos, real spcdir_sin,
                          real ctw, real stw, real ufric, real ze, real aiceloc, uint32_t* ev = nullptr) {
  using namespace math::detail;
  const real xkappa = c.pwind15;
  const real rhoaw = div_f(c.pwind16, c.pwind17);
  const real f1 = div_f(real(1.2f), mul_f(xkappa, xkappa));
  real zalp = real(0.011f);
  if constexpr (kMutants) {
    if (c.mutant == kWindMutSwind4Zalp) zalp = real(0.012f);
  }
  const real cw1 = div_f(sigma, kwave);                                                          // :2625
  const real zcn = Profile::logf(div_f(mul_f(c.grav, ze), mul_f(cw1, cw1)));                     // :2626
  const real cosdif = add_f(mul_f(spcdir_cos, ctw), mul_f(spcdir_sin, stw));                     // :2631
  const real cos1 = detail::wext_max(real(0.0f), cosdif);                                        // :2632
  const real cos2 = mul_f(cos1, cos1);                                                           // :2633
  const real ux = add_f(div_f(ufric, cw1), zalp);
  const real xfac2 = mul_f(ux, ux);                                                              // :2634
  real beta = real(0.0f);                                                                        // :2635
  if (cos1 > real(0.01f)) {                                                                      // :2636-2640
    const real zarg = div_f(xkappa, mul_f(ux, cos1));
    const real zlog = add_f(zcn, zarg);
    if (zlog < real(0.0f)) {
      const real zl2 = mul_f(zlog, zlog);
      beta = mul_f(mul_f(f1, Profile::expf(zlog)), mul_f(zl2, zl2));
    }
  }
  real swineb = mul_f(mul_f(mul_f(mul_f(rhoaw, beta), xfac2), cos2), sigma);                     // :2644
  if (aiceloc > real(0.0f)) {                                                                    // :2645-2647
    const real fac_ice = sub_f(real(1.0f), mul_f(aiceloc, sub_f(real(1.0f), c.icewind)));
    swineb = mul_f(swineb, fac_ice);
    if (ev) *ev |= kWindEvIceScaled;
  }
  return swineb;
}

template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t swind4_point(const WindExtConst& c, int32_t mdc, int32_t msc, int32_t isstop,
                             const int32_t* idcmin, const int32_t* idcmax, int32_t idwmin, int32_t idwmax,
                             int32_t nstatc, int32_t it, int32_t icond, int32_t iter, const real* ac2,
                             const real* spcsig, const real* spcdir_cos, const real* spcdir_sin,
                             const real* kwave1, real wind10, real ctw, real stw, real ufric_in,
                             real aiceloc, real& ustar_io, real& zelen_io, real& tauwv_io, real* imatra,
                             real* genc0 = nullptr, Swind4State* out_st = nullptr) {
  using namespace math::detail;
  auto ac2_at = [=](int32_t id0, int32_t is0) -> real {
    return ac2[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is0];
  };
  Swind4State st;
  uint32_t ev = swind4_update_stress<Profile, kMutants>(
      c, mdc, msc, idwmin, idwmax, nstatc, it, icond, iter, ac2_at, spcsig, spcdir_cos, spcdir_sin,
      kwave1, wind10, ctw, stw, ufric_in, ustar_io, zelen_io, tauwv_io, &st);
  if (out_st) *out_st = st;

  const real xkappa = c.pwind15;
  const real rhoaw = div_f(c.pwind16, c.pwind17);
  const real f1 = div_f(real(1.2f), mul_f(xkappa, xkappa));
  real zalp = real(0.011f);
  if constexpr (kMutants) {
    if (c.mutant == kWindMutSwind4Zalp) zalp = real(0.012f);
  }
  const real fac_ice = sub_f(real(1.0f), mul_f(aiceloc, sub_f(real(1.0f), c.icewind)));
  for (int32_t is = 0; is < isstop; ++is) {
    const real sigma = spcsig[is];
    const real cw1 = div_f(sigma, kwave1[is]);
    const real zcn = Profile::logf(div_f(mul_f(c.grav, st.ze), mul_f(cw1, cw1)));
    const real ux = add_f(div_f(st.ufric, cw1), zalp);
    const real xfac2 = mul_f(ux, ux);
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::wext_wrap_id0(iddum, mdc);
      if (detail::wext_anywnd(id0, idwmin, idwmax, mdc)) {
        const real cosdif = add_f(mul_f(spcdir_cos[id0], ctw), mul_f(spcdir_sin[id0], stw));
        const real cos1 = detail::wext_max(real(0.0f), cosdif);
        const real cos2 = mul_f(cos1, cos1);
        real beta = real(0.0f);
        if (cos1 > real(0.01f)) {
          const real zarg = div_f(xkappa, mul_f(ux, cos1));
          const real zlog = add_f(zcn, zarg);
          if (zlog < real(0.0f)) {
            const real zl2 = mul_f(zlog, zlog);
            beta = mul_f(mul_f(f1, Profile::expf(zlog)), mul_f(zl2, zl2));
          }
        }
        real swineb = mul_f(mul_f(mul_f(mul_f(rhoaw, beta), xfac2), cos2), sigma);
        if (aiceloc > real(0.0f)) {
          swineb = mul_f(swineb, fac_ice);
          ev |= kWindEvIceScaled;
        }
        const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
        const real ds = mul_f(swineb, ac2[b]);
        imatra[b] = add_f(imatra[b], ds);
        if (genc0) genc0[b] = add_f(genc0[b], ds);
      }
    }
  }
  return ev;
}

// =========================================================================================================
// 5. SWIND5 — IWIND = 5 (Yan 1987: standard GEN3 YAN & Westhuysen-adapted GEN3 WESTH)
//    SWAN 41.51 swancom3.ftn:2874-2914 SWIND5
// =========================================================================================================
template <bool kMutants = false>
SWG_FN real swind5_ext_swineb(const WindExtConst& c, real sigma, real kwave, real spcdir_cos, real spcdir_sin,
                              real ctw, real stw, real ufric, real aiceloc, uint32_t* ev = nullptr) {
  using namespace math::detail;
  real cof1 = real(0.04f);
  real cof2 = real(0.00544f);
  real cof3 = real(0.000055f);
  real cof4 = real(0.00031f);
  if (c.iwcap == 7) {                                                                            // :2881-2886
    cof1 = real(0.04f);
    cof2 = real(0.00552f);
    cof3 = real(0.000052f);
    cof4 = real(0.000302f);
  }
  if constexpr (kMutants) {
    if (c.mutant == kWindMutSwind5Cof1) cof1 = real(0.041f);
  }
  const real ustac1 = div_f(mul_f(ufric, kwave), sigma);                                         // :2893
  const real ustac2 = mul_f(ustac1, ustac1);                                                     // :2894
  const real temp3 = add_f(add_f(mul_f(cof1, ustac2), mul_f(cof2, ustac1)), cof3);               // :2895
  const real cosdif = add_f(mul_f(spcdir_cos, ctw), mul_f(spcdir_sin, stw));                     // :2900
  real swineb = sub_f(mul_f(temp3, cosdif), cof4);                                               // :2901
  swineb = detail::wext_max(real(0.0f), mul_f(swineb, sigma));                                   // :2902
  if (aiceloc > real(0.0f)) {                                                                    // :2903-2905
    const real fac_ice = sub_f(real(1.0f), mul_f(aiceloc, sub_f(real(1.0f), c.icewind)));
    swineb = mul_f(swineb, fac_ice);
    if (ev) *ev |= kWindEvIceScaled;
  }
  return swineb;
}

template <bool kMutants = false>
SWG_FN uint32_t swind5_ext_point(const WindExtConst& c, int32_t mdc, int32_t isstop, const int32_t* idcmin,
                                 const int32_t* idcmax, int32_t idwmin, int32_t idwmax, const real* ac2,
                                 const real* spcsig, const real* spcdir_cos, const real* spcdir_sin,
                                 const real* kwave1, real ctw, real stw, real ufric, real aiceloc,
                                 real* imatra, real* genc0 = nullptr) {
  using namespace math::detail;
  uint32_t ev = kWindEvSwind5Ran;
  real cof1 = real(0.04f);
  real cof2 = real(0.00544f);
  real cof3 = real(0.000055f);
  real cof4 = real(0.00031f);
  if (c.iwcap == 7) {
    cof1 = real(0.04f);
    cof2 = real(0.00552f);
    cof3 = real(0.000052f);
    cof4 = real(0.000302f);
  }
  if constexpr (kMutants) {
    if (c.mutant == kWindMutSwind5Cof1) cof1 = real(0.041f);
  }
  const real fac_ice = sub_f(real(1.0f), mul_f(aiceloc, sub_f(real(1.0f), c.icewind)));
  for (int32_t is = 0; is < isstop; ++is) {
    const real sigma = spcsig[is];
    const real ustac1 = div_f(mul_f(ufric, kwave1[is]), sigma);
    const real ustac2 = mul_f(ustac1, ustac1);
    const real temp3 = add_f(add_f(mul_f(cof1, ustac2), mul_f(cof2, ustac1)), cof3);
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::wext_wrap_id0(iddum, mdc);
      if (detail::wext_anywnd(id0, idwmin, idwmax, mdc)) {
        const real cosdif = add_f(mul_f(spcdir_cos[id0], ctw), mul_f(spcdir_sin[id0], stw));
        real swineb = detail::wext_max(real(0.0f), mul_f(sub_f(mul_f(temp3, cosdif), cof4), sigma));
        if (aiceloc > real(0.0f)) {
          swineb = mul_f(swineb, fac_ice);
          ev |= kWindEvIceScaled;
        }
        const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
        const real ds = mul_f(swineb, ac2[b]);
        imatra[b] = add_f(imatra[b], ds);
        if (genc0) genc0[b] = add_f(genc0[b], ds);
      }
    }
  }
  return ev;
}

// =========================================================================================================
// Unified SWAN 41.51 SOURCE wind dispatch (swancom1.ftn:7417-7501): IWIND in {1, 2, 3, 4, 5} + optional AGROW.
// =========================================================================================================
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t swind_ext_dispatch(const WindExtConst& c, int32_t mdc, int32_t msc, int32_t isstop,
                                   const int32_t* idcmin, const int32_t* idcmax, int32_t idwmin, int32_t idwmax,
                                   int32_t nstatc, int32_t it, int32_t icond, int32_t iter, const real* ac2,
                                   const real* spcsig, const real* spcdir_cos, const real* spcdir_sin,
                                   const real* kwave1, const real* cgo1, real dep2, real wind10, real ctw,
                                   real stw, real ufric_in, real aiceloc, real& ustar_io, real& zelen_io,
                                   real& tauwv_io, real* imatra, real* imatda, real* genc0 = nullptr,
                                   real* genc1 = nullptr, Swind4State* sw4_out = nullptr,
                                   real* ufric_out = nullptr) {
  uint32_t ev = 0u;
  real ufric_eff = ufric_in;
  // SWAN 41.51 swancom1.ftn:7417-7422: AGROW linear growth before exponential term for IWIND >= 3
  if (c.iwind >= 3 && c.pwind31 > real(1.0e-20f)) {
    ev |= swind0_point<Profile, kMutants>(c, mdc, isstop, idcmin, idcmax, idwmin, idwmax, spcsig,
                                          spcdir_cos, spcdir_sin, ctw, stw, ufric_in, aiceloc, imatra, genc0);
  }
  if (c.iwind == 1 || c.iwind == 2) {
    ev |= wndpar_ext_point<Profile, kMutants>(c, mdc, msc, isstop, idcmin, idcmax, idwmin, idwmax, iter,
                                              ac2, spcsig, spcdir_cos, spcdir_sin, kwave1, cgo1, dep2,
                                              wind10, ctw, stw, aiceloc, imatra, imatda, genc0, genc1);
  } else if (c.iwind == 3) {
    ev |= swind3_point<kMutants>(c, mdc, isstop, idcmin, idcmax, idwmin, idwmax, ac2, spcsig, spcdir_cos,
                                 spcdir_sin, kwave1, ctw, stw, ufric_in, aiceloc, imatra, genc0);
  } else if (c.iwind == 4) {
    ev |= swind4_point<Profile, kMutants>(c, mdc, msc, isstop, idcmin, idcmax, idwmin, idwmax, nstatc, it,
                                          icond, iter, ac2, spcsig, spcdir_cos, spcdir_sin, kwave1, wind10,
                                          ctw, stw, ufric_in, aiceloc, ustar_io, zelen_io, tauwv_io, imatra,
                                          genc0, sw4_out);
    // SWAN 41.51 swancom1.ftn:7446,7511: SWIND4 updates UFRIC in-place for subsequent SWCAP
    ufric_eff = ustar_io;
  } else if (c.iwind == 5) {
    ev |= swind5_ext_point<kMutants>(c, mdc, isstop, idcmin, idcmax, idwmin, idwmax, ac2, spcsig, spcdir_cos,
                                     spcdir_sin, kwave1, ctw, stw, ufric_in, aiceloc, imatra, genc0);
  } else {
    ev |= kWindEvUnsupported;
  }
  if (ufric_out) *ufric_out = ufric_eff;
  return ev;
}

}  // namespace phys
}  // namespace swg
