// Coastal slice data model (lane m1b-coastal-core, ADR-0006 single-source point code):
// SBOT (IBOT = 1) + SSURF/FRABRE (ISURF = 1) + SINTGRL EMAX rescale + SWSNL2 (IQUAD = 2) + ADDDIS + PHILIM
// on top of the transport slice (tmodel.h is reused unchanged: TParams, CaseState, TTaskGeom/State, columns).
//
// POD structs shared by the host builders (coastal_case.cpp), the executors and src/phys/coastal_point.h.
#pragma once
#include <cstddef>
#include <cstdint>

#include "core/fn.h"
#include "phys/sbot.h"
#include "point/tmodel.h"

namespace swg {

using phys::SbotEntry;

// Coastal device counters (events, never values), [capacity][kCNumCounters], beside CaseState::counters.
enum : int32_t {
  kCCntEmaxRescale = 0,  // SINTGRL swancom1.ftn:5814: ETOT > EMAX, spectrum rescaled (tasks)
  kCCntEmaxClamp,        // SINTGRL swancom1.ftn:5819: MAX(0., x) changed a value (x < 0, -0 or NaN) (bins)
  kCCntQbZero,           // FRABRE B <= 0.2 (tasks, ETOT > 0)
  kCCntQbPartial,        // FRABRE 0.2 < B < 1
  kCCntQbOne,            // FRABRE B >= 1
  kCCntSurfNone,         // SSURF BB <= 0 or BB = QB: no dissipation
  kCCntSurfBbLt1,        // SSURF BB < 1
  kCCntSurfBbGe1,        // SSURF BB >= 1
  kCCntSnl2Tasks,        // SWSNL2 evaluated
  kCCntSnl2Floor,        // SWSNL2 MAX(1.E-18, AC2*SIGPI) took 1.E-18 (bins)
  kCCntLimitUp,          // PHILIM upper clamp (bins)
  kCCntLimitDown,        // PHILIM lower clamp (bins)
  kCCntNonFinite,        // ADDDIS: a non-finite action density entered a bin contribution
  kCNumCounters
};

inline const char* coastal_counter_name(int32_t id) {
  static const char* const kNames[kCNumCounters] = {
      "emax_rescale", "emax_clamp", "qb_zero",    "qb_partial",  "qb_one",       "surf_none",    "surf_bb_lt1",
      "surf_bb_ge1",  "snl2_tasks", "snl2_floor",  "limit_up",     "limit_down",   "nonfinite",
  };
  return (id >= 0 && id < kCNumCounters) ? kNames[id] : "unknown";
}

// Arms without an oracle fixture: an event fails the solve closed (the session refuses the result).
// SWSNL2's MAX(1.E-18, .) floor is witnessed bit for bit by the m1b_surf V0 fixture (37,889 bins) and is covered.
constexpr int32_t kCUncovered[] = {kCCntEmaxClamp, kCCntNonFinite};
constexpr int32_t kCNumUncovered = 2;

// Branch witnesses of the coastal phases (WitnessLane only), numbered after the transport ones.
enum : int32_t {
  kCWResc = kTNumWitness, kCWNoResc, kCWClamp,
  kCWQb0, kCWQbPart, kCWQb1,
  kCWSurf0, kCWSurf1, kCWSurf2,
  kCWSbotOn, kCWSbotOff,
  kCWSnlPos, kCWSnlNeg, kCWSnlFloor, kCWPercir, kCWNoPercir,
  kCWSigmDef, kCWSigmSet, kCWKmDef, kCWKmSet,
  kCWLimUp, kCWLimDown, kCWLimLowOn, kCWLimLowOff,
  kCWEtotZero, kCWEtotPos,
  kCNumWitness
};

// Replay stop codes beyond the transport phases (TParams::stop_after).
enum : int32_t {
  kCPhSbot = 16,  // SOURCE after SBOT        (oracle savepoint pt.src.sbot)
  kCPhSurf,       // SOURCE after SSURF       (pt.src.surf)
  kCPhSource,     // SOURCE complete          (pt.src.snl / pt.source)
  kCPhAddDis,     // after ADDDIS             (pt.adddis)
};

// Gate mutants (CParams::mutant; 0 = none). Each must turn the gate red.
enum : int32_t {
  kCMutNone = 0,
  kCMutSbotCoef = 1,   // SBOT: FACB x (1 + 2^-20)
  kCMutQbBranch = 2,   // FRABRE: the partial arm returns 0 (as the B <= 0.2 arm)
  kCMutSurfDis = 3,    // SSURF: SURFA1 x (1 + 2^-20)
  kCMutNoLimiter = 4,  // PHILIM skipped
};

// ADDDIS column statements in source order (swancom5.ftn:5130-5150).
enum : int32_t {
  kCStDsxw = 0, kCStDsxs, kCStDsxb, kCStDsxl, kCStDsxv, kCStDsxt, kCStDsxm, kCStDsxi, kCStDiss,
  kCStGsxw, kCStGenr, kCStRsxq, kCStRsxt, kCStRsxb, kCStRsxc, kCStReds, kCStTsxg, kCStTsxt, kCStTsxs, kCStTran, kCStRads,
  kCNumStmt
};

// Scalars of one task in the workspace (leader writes, lanes read after a barrier).
enum : int32_t {
  kSEtot = 0, kSHm, kSQb, kSSmebrk, kSKmespc, kSResc, kSFac, kSCons,
  kSTemp1 = 8,   // double (2 reals)
  kSTemp2 = 10,  // double (2 reals)
  kSChain = 12,  // 7 ADDDIS chain results: A2, A3, R1, T1, T2, RADS, LEAK
  kSHs = 19, kSUbot, kSTmbot,
  kCScal = 24
};

// Workspace offsets of one task (reals from the slot base). The transport part comes first unchanged
// (ra, da, la, ua, ca, cx, cy, fs, mask: transport_workspace()).
struct CWs {
  int32_t aold, d0s, d1s, d1b, r0, r1, t0a, t1a, t0b, t1b;  // [nbins] each
  int32_t fs2;                                              // [msc]
  int32_t scal;                                             // [kCScal]
  int32_t ue, sa1, sa2;                                     // SWSNL2 compact UE / SA1 / SA2
  int32_t total;
};

inline CWs coastal_ws(int32_t mdc, int32_t msc, int32_t ue_rows, int32_t ue_w, int32_t sa_rows, int32_t sa_w) {
  const int32_t nb = mdc * msc;
  CWs w{};
  int32_t o = transport_workspace(mdc, msc);
  w.aold = o; o += nb;
  w.d0s = o; o += nb;
  w.d1s = o; o += nb;
  w.d1b = o; o += nb;
  w.r0 = o; o += nb;
  w.r1 = o; o += nb;
  w.t0a = o; o += nb;
  w.t1a = o; o += nb;
  w.t0b = o; o += nb;
  w.t1b = o; o += nb;
  w.fs2 = o; o += msc;
  w.scal = o; o += kCScal;
  w.ue = o; o += ue_rows * ue_w;
  w.sa1 = o; o += sa_rows * sa_w;
  w.sa2 = o; o += sa_rows * sa_w;
  w.total = o;
  return w;
}

// Run constants of the coastal point (uniform over cases and iterations: no PRECOR, no wind).
struct CParams {
  int32_t ibot = 0, isurf = 0, snl2 = 0, limiter = 0, ladds = 0, mutant = 0;
  real psurf1 = 0, psurf2 = 0, pi = 0, kteta = 1;          // SSURF/FRABRE/BRKPAR (KTETA = 1: IDISRF = 0)
  real pn20 = 0, pn28 = 0;                                 // PHILIM
  real pwtail5 = 0, pwtail7 = 0;                           // SINTGRL tails
  // SWSNL2 (FAC4WW, swancom4.ftn:237-454)
  real snlc1 = 0, pq2 = 0, snlcs1 = 0, snlcs2 = 0, snlcs3 = 0, dal1 = 0, dal2 = 0, dal3 = 0, jacobi = 0, fachfr = 0;
  real awg[8] = {};
  int32_t idp = 0, idp1 = 0, idm = 0, idm1 = 0, isp = 0, isp1 = 0, ism = 0, ism1 = 0;
  int32_t islow = 0, ishgh = 0, ischg = 0, maxd = 0;
  int32_t ue_rows = 0, ue_w = 0, sa_row0 = 0, sa_rows = 0, sa_w = 0;
  // ADDDIS targets: distinct COMPDA columns -> extra device columns ("xslots")
  int32_t nx = 0;
  int32_t stmt_slot[kCNumStmt] = {};
  int32_t leak_slot = -1;
  int32_t pbot_slot = -1;  // JPBOT is also an ADDDIS target (aliased column): TMBOT is its first writer
  CWs ws{};
};

// Executor views: the transport views plus the coastal tables (opaque to the executors, ADR-0006 §1).
struct CViews : TViews {
  CParams cp{};
  const real* dep2 = nullptr;          // [npoint] COMPDA(:,JDP2)
  const SbotEntry* sbot = nullptr;     // [npoint][msc] (IBOT = 1)
  const real* af11 = nullptr;          // [ischg]: AF11(IS), IS = 1..ISCHG
  real* xcols = nullptr;               // [capacity][nx][npoint]
  unsigned long long* ccnt = nullptr;  // [capacity][kCNumCounters]
};

}  // namespace swg
