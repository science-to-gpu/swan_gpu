// Single-source (cpu + cuda) point functions of the GPU update_bathymetry() of the inverse-batch engine (lane
// m2-inverse-engine, ADR-0005 §§2.2-2.3). For one bathymetry/parameter group they rebuild, from BOTLEV (+ WLEV),
// exactly what the transport/coastal host builders (src/point/tcase.cpp build_tables, src/point/coastal_case.cpp
// build_coastal_tables) derive from COMPDA(:,JDP2) — bit for bit, in the oracle's operation order:
//
//   bathy_depth        SWAN 41.51 swanmain.ftn:5152-5172 SWRBC   DEPW = DEP (+ WLVL) + WLEV -> JDP2 (= JDP1)
//   bathy_kscip1       SWAN 41.51 swanser.ftn:694-725 KSCIP1     KWAVE, CGO (deep / intermediate / shallow arms)
//   bathy_sinh2        SWAN 41.51 swancom1.ftn:5835 SINTGRL      SINH(MIN(30., KWAVE*DEP2))**2
//   bathy_sbot         SWAN 41.51 swancom2.ftn:333, 517-523 SBOT FACB = CFBOT*(SPCSIG/SINH(KD))**2, KD < 10
//   bathy_task_state   SWAN 41.51 swancom1.ftn:3040-3147 SWOMPU  scheme downgrades on dry/outside neighbours,
//                      swancom1.ftn:3289/3299 dry / no-upwind exits, swancom5.ftn:523-745 SWPSEL (ICUR = 0),
//                      swancom5.ftn:1422-1426 SPROSD guard on DEP1 — recomputed from the ACTUAL epoch for every
//                      task of all 4 sweeps (rewetting-safe: geometry is never pruned by an earlier wet mask).
//
// SINH: the oracle calls glibc 2.44 sinhf (gfortran REAL SINH), which is correctly rounded on the whole domain the
// tables reach (measured: 0 of 1,119,092,737 floats in [0, 90] differ from the rounding of sinhl, see
// tests/batch/sinhf_exhaustive.cpp). bathy_sinhf below is a correctly rounded sinhf built only from IEEE double
// + - * / (identical on host and device with contraction off); tests/batch/sinhf_exhaustive.cpp proves it equal
// to the host sinhf on every float of [0, kSinhDomain]. Arguments outside that domain are counted (kBCntSinhDomain)
// and fail the update closed. The double arithmetic is the math library's own internal precision (as glibc's).
//
// Events never change a value: every arm without an oracle fixture is counted per group and the host refuses the
// update (fail closed, nothing published) — exactly the refusals of build_tables / build_coastal_tables.
#pragma once
#include <cstdint>
#include <cstring>

#include "core/fn.h"
#include "phys/transport_prep.h"
#include "point/tmodel.h"

namespace swg {
namespace batch {

// Group counters (events): [kBNumCounters] per update, int64 on the host, unsigned long long on the device.
enum : int32_t {
  kBCntWet = 0,          // wet points (k > 1, DEP2 > DEPMIN)
  kBCntSlot1Wet,         // the permanent-dry slot 1 is wet (refused: transport_admissible)
  kBCntKsDeep,           // KSCIP1 deep arm (wet point, IS)
  kBCntKsMid,            // KSCIP1 intermediate arm
  kBCntKsShallow,        // KSCIP1 shallow arm SND < 1e-6 (no fixture: refused)
  kBCntKsTie,            // SND exactly 2.5 or 1e-6 (no fixture: refused)
  kBCntSinhDomain,       // SINH argument outside the exhaustively verified domain (refused)
  kBCntNonFinite,        // non-finite BOTLEV / DEP2 / table value (refused)
  kBCntSbotOn,           // SBOT (point, IS) entries with KD < 10
  kBCntSectors,          // tasks with a direction sector
  kBCntSectorSingle,     // single-direction sector (no fixture: refused)
  kBCntSwpselZero,       // SWPSEL projection exactly +-0 (no fixture: refused)
  kBCntSwpselErrors,     // SWPSEL error / unsupported sector shape (refused)
  kBCntCoastalRange,     // coastal SWSNL2 RANGE4 / PERCIR / compact-width condition without a fixture (refused)
  kBCntDryTasks,         // tasks with kTDry
  kBCntSordupTasks,      // tasks with kTSordup
  kBCntCadZeroTasks,     // tasks with kTCadZero
  kBNumCounters
};

inline const char* bathy_counter_name(int32_t i) {
  static const char* const n[kBNumCounters] = {"wet",          "slot1_wet",     "kscip_deep",    "kscip_mid",       "kscip_shallow",
                                               "kscip_tie",    "sinh_domain",   "nonfinite",     "sbot_on",         "sectors",
                                               "sector_single", "swpsel_zero",  "swpsel_errors", "coastal_range",   "dry_tasks",
                                               "sordup_tasks", "cadzero_tasks"};
  return (i >= 0 && i < kBNumCounters) ? n[i] : "unknown";
}

// Counters whose non-zero value refuses the update (an arm without a fixture, or an inconsistent epoch).
constexpr int32_t kBRefuse[] = {kBCntSlot1Wet,     kBCntKsShallow,     kBCntKsTie,         kBCntSinhDomain,  kBCntNonFinite,
                                kBCntSectorSingle, kBCntSwpselZero,    kBCntSwpselErrors,  kBCntCoastalRange};
constexpr int32_t kBNumRefuse = 9;

// Largest SINH argument verified exhaustively (tests/batch/sinhf_exhaustive.cpp). The tables reach at most 30
// (SINTGRL MIN(30, .)), KD < 10 (SBOT) and 2*KND (KSCIP1, SND < 2.5 -> 2*KND < 2*2.5**2*(1+...) << 30).
constexpr float kSinhDomain = 32.0f;

// gfortran MIN(a, x) for reals: x if x < a, else a (src/point/tcase.cpp fmin_f)
SWG_FN float b_fmin(float a, float x) { return x < a ? x : a; }
SWG_FN bool b_finite(float x) { return x == x && x - x == 0.0f; }

// Correctly rounded sinhf for 0 <= x <= kSinhDomain (odd extension below 0). IEEE double + - * / only.
SWG_FN float bathy_sinhf(float x) {
  if (x == 0.0f || !(x == x)) return x;  // +-0 keeps its sign; NaN propagates
  const bool neg = x < 0.0f;
  const double xd = neg ? -static_cast<double>(x) : static_cast<double>(x);
  double s;
  if (xd < 1.0) {
    // Taylor series of sinh in x**2 (terms to x**23/23!: truncation < 4e-23 relative for x < 1)
    const double x2 = xd * xd;
    double p = 1.0 / 25852016738884976640000.0;  // 1/23!
    p = p * x2 + 1.0 / 51090942171709440000.0;  // 1/21!
    p = p * x2 + 1.0 / 121645100408832000.0;     // 1/19!
    p = p * x2 + 1.0 / 355687428096000.0;        // 1/17!
    p = p * x2 + 1.0 / 1307674368000.0;          // 1/15!
    p = p * x2 + 1.0 / 6227020800.0;             // 1/13!
    p = p * x2 + 1.0 / 39916800.0;               // 1/11!
    p = p * x2 + 1.0 / 362880.0;                 // 1/9!
    p = p * x2 + 1.0 / 5040.0;                   // 1/7!
    p = p * x2 + 1.0 / 120.0;                    // 1/5!
    p = p * x2 + 1.0 / 6.0;                      // 1/3!
    // hi + lo == xd + c exactly (Fast2Sum, |xd| > |c|): the float rounding below breaks exact double ties with lo
    const double c = xd * (x2 * p);
    s = xd + c;
    const double lo = c - (s - xd);
    float f = static_cast<float>(s);
    const double fd = static_cast<double>(f);
    if (fd != s && lo != 0.0) {
      uint32_t b;
      std::memcpy(&b, &f, 4);
      const uint32_t nb = (s > fd) ? b + 1u : b - 1u;  // the float neighbour of f on the side of s (f > 0)
      float g;
      std::memcpy(&g, &nb, 4);
      const double mid = 0.5 * (fd + static_cast<double>(g));  // exact
      if (s == mid && ((lo > 0.0) == (g > f))) f = g;          // the exact value lies beyond the midpoint
    }
    return neg ? -f : f;
  } else {
    // exp(x) = 2**k * exp(r), r = x - k ln2 in [-ln2/2, ln2/2] (Cody-Waite with fdlibm's split of ln2)
    const double ln2_hi = 6.93147180369123816490e-01;  // 0x3FE62E42FEE00000 (k * ln2_hi exact for |k| < 2**11)
    const double ln2_lo = 1.90821492927058770002e-10;
    const double inv_ln2 = 1.44269504088896338700e+00;
    const int32_t k = static_cast<int32_t>(xd * inv_ln2 + 0.5);  // x > 0: truncation = floor
    const double kd = static_cast<double>(k);
    const double r = (xd - kd * ln2_hi) - kd * ln2_lo;
    // exp(r) Taylor to r**15/15! (|r| <= 0.3466: truncation < 2e-20)
    double e = 1.0 / 1307674368000.0;  // 1/15!
    e = e * r + 1.0 / 87178291200.0;    // 1/14!
    e = e * r + 1.0 / 6227020800.0;     // 1/13!
    e = e * r + 1.0 / 479001600.0;      // 1/12!
    e = e * r + 1.0 / 39916800.0;       // 1/11!
    e = e * r + 1.0 / 3628800.0;        // 1/10!
    e = e * r + 1.0 / 362880.0;         // 1/9!
    e = e * r + 1.0 / 40320.0;          // 1/8!
    e = e * r + 1.0 / 5040.0;           // 1/7!
    e = e * r + 1.0 / 720.0;            // 1/6!
    e = e * r + 1.0 / 120.0;            // 1/5!
    e = e * r + 1.0 / 24.0;             // 1/4!
    e = e * r + 1.0 / 6.0;              // 1/3!
    e = e * r + 0.5;                    // 1/2!
    e = 1.0 + (r + r * (r * e));
    // exact scaling by 2**k (k <= 130 for x <= 90: 2**k is a normal double)
    double two_k = 1.0;
    for (int32_t i = 0; i < k; ++i) two_k = two_k * 2.0;
    const double ex = e * two_k;
    s = 0.5 * (ex - 1.0 / ex);
  }
  const float f = static_cast<float>(s);
  return neg ? -f : f;
}

// SWAN 41.51 swanser.ftn:694-725 KSCIP1 for one (depth, IS) — the arithmetic of src/point/tcase.cpp kscip1()
// (which is the oracle's operation order) with the correctly rounded sinhf. arm: 0 deep, 1 intermediate,
// 2 shallow; *tie = SND exactly on a threshold; *dom = the SINH argument left the verified domain.
SWG_FN void bathy_kscip1(float sig, float d, float grav, float* k, float* cg, int32_t* arm, bool* tie, bool* dom, int32_t mutant = 0) {
  (void)mutant;
  const float rootdg = sqrt_r(d / grav);
  const float wgd = rootdg * grav;
  const float snd = sig * rootdg;
  *tie = (snd == 2.5f || snd == 1.e-6f);
  *dom = false;
  if (snd >= 2.5f) {
    *arm = 0;
    *k = sig * sig / grav;
    *cg = 0.5f * grav / sig;
  } else if (snd < 1.e-6f) {
    *arm = 2;
    *k = snd / d;
    *cg = wgd;
  } else {
    *arm = 1;
    const float snd2 = snd * snd;
    const float p2 = snd2 * snd2;         // SND2**2
    const float p3 = snd2 * snd2 * snd2;  // SND2**3
    const float p4 = p2 * p2;             // SND2**4
    float c1 = 0.666f;
#if defined(SWG_BATCH_MUTANTS) && SWG_BATCH_MUTANTS
    if (mutant == 1) c1 = 0.6661f;  // kBMutKscipCoef (validation builds only)
#endif
    const float c = sqrt_r(grav * d / (snd2 + 1.f / (1.f + c1 * snd2 + 0.445f * p2 - 0.105f * p3 + 0.272f * p4)));
    *k = sig / c;
    const float knd = *k * d;
    const float arg = 2.f * knd;
    *dom = !(arg <= kSinhDomain);
    const float fac1 = 2.f * knd / bathy_sinhf(arg);
    const float n = 0.5f * (1.f + fac1);
    *cg = n * c;
  }
}

// SWAN 41.51 swanmain.ftn:5152-5172 SWRBC: DEP = BOTLEV (SVALQI on the computational node); DEPW = DEP + WLEV.
// (Spatially varying water levels, VARWLV, are refused at create.)
SWG_FN float bathy_depth(float botlev, float wlev) { return botlev + wlev; }

// One (point, IS) entry of the depth-epoch tables: KWAVE, CGO, SINH2 (src/point/tcase.cpp build_tables :628-649)
// and the SBOT factor (src/point/coastal_case.cpp build_coastal_tables :308-327, IBOT = 1 only: ibot != 0).
// cnt[kBNumCounters]: per-entry event increments (the caller accumulates).
struct BathyEntry {
  float kw, cg, s2, facb;
  int32_t sbot_on;
};
SWG_FN BathyEntry bathy_entry(float dep2, float sig, float grav, float depmin, int32_t ibot, float cfbot, int32_t* cnt, int32_t mutant = 0) {
  BathyEntry e{0.f, 0.f, 0.f, 0.f, 0};
  if (dep2 <= depmin) {  // swancom5.ftn SWAPAR on a dry point: KWAVE = -1, CGO = 0 (SINH2 stays 0)
    e.kw = -1.f;
    e.cg = 0.f;
  } else {
    int32_t arm = 0;
    bool tie = false, dom = false;
    bathy_kscip1(sig, dep2, grav, &e.kw, &e.cg, &arm, &tie, &dom, mutant);
    cnt[kBCntKsDeep] += arm == 0;  // constant indices only: keeps the counter array in registers on the device
    cnt[kBCntKsMid] += arm == 1;
    cnt[kBCntKsShallow] += arm != 0 && arm != 1;
    if (tie) cnt[kBCntKsTie] += 1;
    if (dom) cnt[kBCntSinhDomain] += 1;
    const float a = b_fmin(30.f, e.kw * dep2);
    if (!(a <= kSinhDomain)) cnt[kBCntSinhDomain] += 1;
    const float s = bathy_sinhf(a);
    e.s2 = s * s;
  }
  if (ibot != 0 && dep2 > depmin && dep2 > 0.f) {
    const float kd = e.kw * dep2;
    if (kd < 10.f) {
      if (!(kd <= kSinhDomain)) cnt[kBCntSinhDomain] += 1;
      const float q = sig / bathy_sinhf(kd);
      e.facb = cfbot * (q * q);
      e.sbot_on = 1;
      cnt[kBCntSbotOn] += 1;
      if (!b_finite(e.facb)) cnt[kBCntNonFinite] += 1;
    }
  }
  if (!b_finite(e.kw) || !b_finite(e.cg) || !b_finite(e.s2)) cnt[kBCntNonFinite] += 1;
  return e;
}

// Depth-independent per-task geometry of the batch engine (host-built once at create, shared by all groups):
// the geometric stencil (k[7], always all 7 slots), SWGEOM metrics computed whenever KCGRD(2), KCGRD(3) > 1
// (never zeroed by an earlier dry flag: rewetting-safe), and the "outside the grid" bit of stencil slots 2..7
// that SWOMPU's scheme downgrade tests before the depth tests (swancom1.ftn:3040-3147).
struct BTaskGeo {
  int32_t k[7];       // KCGRD(1..7), 1-based, 1 = outside / slot 1
  int32_t outside;    // bit (ic - 2): stencil slot ic in 2..7 lies outside the grid in x or y
  int32_t has_metric; // KCGRD(2) > 1 and KCGRD(3) > 1: rdx/rdy are the SWGEOM metrics
  real rdx[2], rdy[2];
};

// Scalars of a task-state rebuild (uniform for a run).
struct BTaskParams {
  int32_t mdc, propsc, nstatc, fulcir;
  float depmin;
  int32_t coastal_snl2;  // SWSNL2 compact-array conditions are checked (IQUAD = 2)
  int32_t maxd, mdc4mi, mdc4ma, ue_w, sa_w;
};

// SWAN 41.51 swancom5.ftn:523-745 SWPSEL for ICUR = 0 (src/point/tcase.cpp swpsel_sector, ported verbatim).
// Returns IDTOT; adds to errors / zeros; fills the ANYBIN masks.
SWG_FN int32_t bathy_swpsel(const BTaskParams& bp, const real* ecos, const real* esin, float cgo11, const real* rdx, const real* rdy,
                            int32_t* idcmin, int32_t* idcmax, uint64_t* mask_lo, uint64_t* mask_hi, int32_t* errors, int32_t* zeros) {
  const int32_t mdc = bp.mdc;
  int32_t idsum = 0;
  uint64_t lo = 0, hi = 0;
  for (int32_t id = 0; id < mdc; ++id) {
    const bool a = phys::t_anybin(cgo11, ecos[id], esin[id], rdx, rdy);
    if (a) {
      ++idsum;
      if (id < 64) lo |= (uint64_t(1) << id);
      else if (id < 128) hi |= (uint64_t(1) << (id - 64));
    }
    const float cax = cgo11 * ecos[id], cay = cgo11 * esin[id];
    if (cax * rdx[0] + cay * rdy[0] == 0.f || cax * rdx[1] + cay * rdy[1] == 0.f) ++*zeros;
  }
  // ANYBIN(ID) (1-based) through the same predicate (no array: device subset)
  auto A = [&](int32_t id1) { return phys::t_anybin(cgo11, ecos[id1 - 1], esin[id1 - 1], rdx, rdy); };
  int32_t sector = 0, idclow = 0, idchgh = 0;
  for (int32_t id = 1; id <= mdc; ++id) {
    bool lowbin = false, hghbin = false;
    if (A(id)) {
      if (id == 1) {
        if (bp.fulcir) {
          if (!A(mdc)) lowbin = true;
        } else {
          lowbin = true;
        }
      } else if (!A(id - 1)) {
        lowbin = true;
      }
      if (id == mdc) {
        if (bp.fulcir) {
          if (!A(1)) hghbin = true;
        } else {
          hghbin = true;
        }
      } else if (!A(id + 1)) {
        hghbin = true;
      }
    }
    if (lowbin) {
      ++sector;
      idclow = id;
    }
    if (hghbin) {
      ++sector;
      idchgh = id;
    }
  }
  if (sector == 1 || sector == 3) ++*errors;
  if (idsum == mdc || sector > 2) ++*errors;
  if (idsum == mdc) {
    if (bp.fulcir && sector != 0) ++*errors;
    *idcmin = 1;
    *idcmax = mdc;
    sector = 1;
  } else if (idsum == 0) {
    if (sector != 0) ++*errors;
    *idcmin = 9;
    *idcmax = -9;
    sector = 0;
  } else {
    if (idclow > idchgh) ++*errors;
    if (idclow > idchgh) idclow -= mdc;
    *idcmin = idclow;
    *idcmax = idchgh;
  }
  if (sector > 2) {
    *idcmin = 1;
    *idcmax = mdc;
  }
  *mask_lo = lo;
  *mask_hi = hi;
  if (sector <= 0) return 0;
  int32_t idtot = (*idcmax - *idcmin) + 1;
  if (idtot > mdc) idtot = mdc;
  return idtot;
}

// Task state of one visit for the actual depth epoch (src/point/tcase.cpp build_tables :740-804, and the coastal
// per-task conditions of src/point/coastal_case.cpp build_coastal_tables :285-301). dep1/dep2/cgo: the group's
// columns (dep1 = dep2 in the stationary scope). cnt: per-task event increments.
SWG_FN TTaskState bathy_task_state(const BTaskGeo& g, const BTaskParams& bp, const float* dep1, const float* dep2, const float* cgo, int32_t msc,
                                   const real* ecos, const real* esin, int32_t* cnt, int32_t mutant = 0) {
  (void)mutant;
  TTaskState st{};
  st.flags = 0;
  st.idcmin = 9;
  st.idcmax = -9;
  st.sector_mask_lo = 0;
  st.sector_mask_hi = 0;
  // swancom1.ftn:3040-3147 SWOMPU: PROPSL downgrades in stencil order (geometric test, then depth tests)
  int32_t propsl = bp.propsc;
  const int32_t icmax = (bp.propsc != 1) ? 7 : 5;
  for (int32_t ic = 2; ic <= 7; ++ic) {
    const bool outside = (g.outside >> (ic - 2)) & 1;
    if (outside && ic <= icmax) {
      // the x test and the y test of the oracle have the same effect; applying it once or twice is identical
      if (ic <= 3) propsl = 0;
      else if (bp.propsc > 1) propsl = 1;
    }
    const int32_t kc = g.k[ic - 1];
    if (ic <= icmax && bp.propsc > 1) {
      if (dep2[kc - 1] <= bp.depmin) propsl = 1;
      if (bp.nstatc > 0 && dep1[kc - 1] <= bp.depmin) propsl = 1;
    }
  }
  const int32_t k0 = g.k[0];
  bool dry = dep2[k0 - 1] <= bp.depmin;
#if defined(SWG_BATCH_MUTANTS) && SWG_BATCH_MUTANTS
  if (mutant == 2) dry = dep2[k0 - 1] < bp.depmin;  // kBMutDryEq (validation builds only)
#endif
  if (dry) {
    st.flags = kTDry;  // swancom1.ftn:3289
    cnt[kBCntDryTasks] += 1;
    return st;
  }
  if (g.k[1] <= 1 || g.k[2] <= 1) {
    st.flags = kTNoUpwind;  // swancom1.ftn:3299-3300
    return st;
  }
  const float cgo11 = cgo[static_cast<int64_t>(k0 - 1) * msc];
  int32_t idcmin = 9, idcmax = -9, errors = 0, zeros = 0;
  uint64_t mlo = 0, mhi = 0;
  const int32_t idtot = bathy_swpsel(bp, ecos, esin, cgo11, g.rdx, g.rdy, &idcmin, &idcmax, &mlo, &mhi, &errors, &zeros);
  st.idcmin = idcmin;
  st.idcmax = idcmax;
  cnt[kBCntSwpselErrors] += errors;
  cnt[kBCntSwpselZero] += zeros;
  if (idtot <= 0) {
    st.flags |= kTNoBins;
  } else {
    cnt[kBCntSectors] += 1;
    st.sector_mask_lo = mlo;
    st.sector_mask_hi = mhi;
  }
  if (idtot == 1) cnt[kBCntSectorSingle] += 1;
  // swancom5.ftn:1422-1426 SPROSD guard on DEP1 of the five-point stencil
  bool cadzero = false;
  for (int32_t ic = 1; ic <= 5; ++ic) cadzero = cadzero || g.k[ic - 1] == 1 || dep1[g.k[ic - 1] - 1] <= bp.depmin;
  if (cadzero) {
    st.flags |= kTCadZero;
    cnt[kBCntCadZeroTasks] += 1;
  }
  if (propsl == 2) {
    st.flags |= kTSordup;
    cnt[kBCntSordupTasks] += 1;
  }
  // coastal SWSNL2 per-task conditions (coastal_case.cpp :285-301) on the sector of this epoch
  if (bp.coastal_snl2 && !(st.flags & (kTDry | kTNoUpwind | kTNoBins))) {
    const int32_t lo = st.idcmin, hi = st.idcmax, mdc = bp.mdc;
    bool bad = (lo < 1 - mdc || hi > mdc || hi < lo || hi - lo + 1 > mdc);
    const bool percir = lo == 1 && hi == mdc;
    bad = bad || percir;
    const int32_t idlow = lo - bp.maxd, idhgh = hi + bp.maxd;
    bad = bad || idlow < bp.mdc4mi || idhgh > bp.mdc4ma;
    const int32_t iiid = percir ? 0 : bp.maxd;
    bad = bad || (idlow - iiid - 1 + mdc < 0) || ((idhgh + iiid) - (idlow - iiid) + 1 > bp.ue_w) || (idhgh - idlow + 1 > bp.sa_w);
    if (bad) cnt[kBCntCoastalRange] += 1;
  }
  return st;
}

}  // namespace batch
}  // namespace swg
