// CoastalPointFn<LayoutPolicy, FpProfile>: the transport point (src/phys/transport_*.h) with the coastal
// sources of SWAN 41.51 on the unsplit point (ADR-0006 §1), single source for cpu and cuda.
//
//   Phase 0  transport_prep.h        SWOMPU early exits, SWPSEL mask, SPROSD ca/cx/cy
//   Phase 1  transport_pred.h        SPREDT
//   Phase 2  coastal_intgrl          SINTGRL (+ EMAX rescale, BRKPAR, FRABRE), JHS      swancom1.ftn:5790-6030, 3491
//   Phase 2b coastal_snl2_tables     SWSNL2 UE / SA1 / SA2 (RANGE4, IQUAD = 2)          swancom4.ftn:641-664, 1367-1527
//   Phase 3  per bin                 SOURCE (SBOT, SSURF, SWSNL2 SFNL) + ACTION (SORDUP/BSBT, STRSD) + SOLPRE
//                                    swancom1.ftn:7287-7640; swancom2.ftn:517-542, 2092-2195; swancom4.ftn:1528-1550;
//                                    swancom5.ftn:2148-2193, 2446-2537, 3950-4038; swancom1.ftn:6204-6225
//   Phase 4  transport_solmat.h + transport_rescale.h
//   Phase 5  coastal_adddis          ADDDIS                                              swancom5.ftn:5025-5152
//   Phase 6  coastal_philim          PHILIM                                              swancom1.ftn:7978-8001
//
// Counters: transport events go to CaseState::counters (TSolver::finish fails closed on its uncovered arms),
// coastal events to CViews::ccnt (the session fails closed on kCUncovered). No global atomics inside any bin
// loop: per-lane register counts, one flush per task.
#pragma once
#include <cstdint>
#include <cstring>

#include "core/fn.h"
#include "core/handles.h"
#include "core/lane.h"
#include "core/policy.h"
#include "math/strict.h"
#include "phys/phase_meta.h"
#include "phys/sbot.h"
#include "phys/ssurf.h"
#include "phys/transport_pred.h"
#include "phys/transport_prep.h"
#include "phys/transport_rescale.h"
#include "phys/transport_solmat.h"
#include "phys/transport_solpre.h"
#include "phys/workspace.h"
#include "point/coastal_model.h"
#include "point/tmodel.h"

// full unroll of fixed-trip loops on the device (register arrays); a no-op for the host compiler
#if defined(__CUDA_ARCH__)
#define SWG_C_UNROLL _Pragma("unroll")
#else
#define SWG_C_UNROLL
#endif

namespace swg {
namespace phys {

SWG_FN void c_store_f64(real* p, double d) { std::memcpy(p, &d, sizeof(double)); }
SWG_FN double c_load_f64(const real* p) {
  double d;
  std::memcpy(&d, p, sizeof(double));
  return d;
}
SWG_FN bool c_finite(real x) { return x == x && x - x == real(0); }

// SWAN 41.51 swancom1.ftn:5819 MAX(0., x): gfortran -O emits maxss, i.e. x > 0 ? x : +0.
// Returns true when the value changed (x < 0, x = -0 or NaN): an arm without a fixture.
SWG_FN bool c_max0(real x, real* out) {
  if (x > real(0)) {
    *out = x;
    return false;
  }
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  *out = real(0);
  return u != 0u;
}

// ACTION for one bin of the coastal point: transport_action_bin (src/phys/transport_action.h) with the SOURCE
// values as the start of IMATRA/IMATDA (SOURCE runs first, swancom1.ftn SWOMPU) and the TRAC0/TRAC1 arrays
// that ADDDIS reads (stationary only: NSTATC = 0 is an admission condition).
//   SWAN 41.51 swancom5.ftn:2446-2537 SORDUP / 2148-2193 STRSXY: IMATRA += FXY2 ; IMATDA += FXY1 ;
//                                     TRAC0(:,:,1) -= FXY2 ; TRAC1(:,:,1) += FXY1
//   SWAN 41.51 swancom5.ftn:3950-4038 STRSD: IMATDA += DIAG12 + DIAG23 ; IMATRA += RHS12 + RHS23 ;
//                                     TRAC0(:,:,2) = TRAC0 - RHS12 - RHS23 ; TRAC1(:,:,2) = TRAC1 + DIAG12 + DIAG23
// kMutants: validation-only gate-mutant arms (SWG_COASTAL_MUTANTS objects of swg_coastal_val[_prod], never in
// swgcore / swgcore_prod / libswg_host*.so); false = the arms do not exist in the compiled code (if constexpr).
template <class LayoutPolicy, bool kMutants, class Lane>
SWG_FN void coastal_action_bin(int32_t bi, int32_t id, int32_t is, int32_t mdc, int32_t nb, int32_t msc, int32_t idcmin, int32_t idcmax,
                               int32_t fulcir, bool sordup, bool cadzero, real rdx0, real rdx1, real rdy0, real rdy1, const TParams* params,
                               BinView<const real, LayoutPolicy> own, BinView<const real, LayoutPolicy> u2, BinView<const real, LayoutPolicy> u3,
                               BinView<const real, LayoutPolicy> u6, BinView<const real, LayoutPolicy> u7, const real* cg1, const real* cg2,
                               const real* cg3, const real* cg6, const real* cg7, const real* ecos, const real* esin, const real* ws_base,
                               Lane& lane, real& imatra, real& imatda, real& imatla, real& imatua, real& t0a, real& t1a, real& t0b, real& t1b,
                               uint32_t& out_counts_packed, uint32_t& min_out_tag) {
  imatla = real(0);  // swancom1.ftn:5373-5374 ACTION
  imatua = real(0);
  t0a = real(0);  // swancom1.ftn ACTION: TRAC0 = 0. ; TRAC1 = 0. (full arrays)
  t1a = real(0);
  t0b = real(0);
  t1b = real(0);
  if (!t_in_sector(id + 1, idcmin, idcmax, mdc)) return;

  const real cax1 = cg1[is] * ecos[id], cay1 = cg1[is] * esin[id];
  const real cax2 = cg2[is] * ecos[id], cay2 = cg2[is] * esin[id];
  const real cax3 = cg3[is] * ecos[id], cay3 = cg3[is] * esin[id];
  real fxy1, fxy2;
  if (sordup) {
    const real cax6 = cg6[is] * ecos[id], cay6 = cg6[is] * esin[id];
    const real cax7 = cg7[is] * ecos[id], cay7 = cg7[is] * esin[id];
    const real xmu1 = rdx0 * cax1 + rdy0 * cay1, ymu1 = rdx1 * cax1 + rdy1 * cay1;
    const real xmu2 = rdx0 * cax2 + rdy0 * cay2;
    const real ymu3 = rdx1 * cax3 + rdy1 * cay3;
    const real xmu6 = rdx0 * cax6 + rdy0 * cay6;
    const real ymu7 = rdx1 * cax7 + rdy1 * cay7;
    if (ymu1 > xmu1) {
      lane_wit(lane, kTWSordupY);
      fxy1 = real(1.5) * xmu1 + real(1.5) * ymu1;
      fxy2 = u2(id, is) * real(2.0) * xmu2 - u6(id, is) * real(0.5) * xmu6 + u3(id, is) * real(2.0) * ymu3 - u7(id, is) * real(0.5) * ymu7;
    } else {
      lane_wit(lane, kTWSordupX);
      fxy1 = real(1.5) * ymu1 + real(1.5) * xmu1;
      fxy2 = u3(id, is) * real(2.0) * ymu3 - u7(id, is) * real(0.5) * ymu7 + u2(id, is) * real(2.0) * xmu2 - u6(id, is) * real(0.5) * xmu6;
    }
  } else {
    lane_wit(lane, kTWBsbtStat);
    fxy1 = (rdx0 + rdx1) * cax1 + (rdy0 + rdy1) * cay1;
    fxy2 = rdx0 * cax2 * u2(id, is) + rdx1 * cax3 * u3(id, is) + rdy0 * cay2 * u2(id, is) + rdy1 * cay3 * u3(id, is);
  }
  if constexpr (kMutants) {
    if (ldg_ro(&params->mutant) == kMutBsbtCoef) fxy1 = fxy1 * real(1.0000002384185791);
  }
  imatra = imatra + fxy2;
  imatda = imatda + fxy1;
  t0a = t0a - fxy2;
  t1a = t1a + fxy1;

  const real* const ca = ws_base + 4 * nb;
  const real* const cx = ca + msc;
  const real* const cy = cx + msc;
  const real* const mask = cy + 2 * msc;
  if (mask[id] != real(0)) {
    const real e = esin[id], c = ecos[id];
    const real ca_is = ca[is], cx_is = cx[is], cy_is = cy[is];
    const real c2 = cadzero ? real(0) : ca_is * (e * cx_is - c * cy_is);
    int32_t iidm, iidp;
    real c1, c3, a1 = real(0), a3 = real(0);
    bool bin1, bin3;
    if (cadzero) lane_wit(lane, kTWCadZero);
    lane_wit(lane, id > 0 ? kTWLowInner : (fulcir ? kTWLowWrap : kTWLowEdge));
    lane_wit(lane, id < mdc - 1 ? kTWUpInner : (fulcir ? kTWUpWrap : kTWUpEdge));
    if (fulcir || id > 0) {
      iidm = id > 0 ? id : mdc;
      c1 = cadzero ? real(0) : ca_is * (esin[iidm - 1] * cx_is - ecos[iidm - 1] * cy_is);
      bin1 = mask[iidm - 1] != real(0);
      if (!bin1) a1 = own(iidm - 1, is);
    } else {
      iidm = 0;
      c1 = c2;
      bin1 = false;
      a1 = real(0);
    }
    if (fulcir || id < mdc - 1) {
      iidp = id < mdc - 1 ? id + 2 : 1;
      c3 = cadzero ? real(0) : ca_is * (esin[iidp - 1] * cx_is - ecos[iidp - 1] * cy_is);
      bin3 = mask[iidp - 1] != real(0);
      if (!bin3) a3 = own(iidp - 1, is);
    } else {
      iidp = 0;
      c3 = c2;
      bin3 = false;
      a3 = real(0);
    }
    const real pnh = ldg_ro(&params->pnh);
    const real pn1 = ldg_ro(&params->pn1);
    const real pn2 = ldg_ro(&params->pn2);
    real pcd1, pcd2, pcd3;
    if (c1 > real(1.e-8) && c2 > real(1.e-8)) {
      lane_wit(lane, kTW12Pos);
      pcd1 = pn2 * c1;
      pcd2 = pn1 * c2;
    } else if (c1 < real(-1.e-8) && c2 < real(-1.e-8)) {
      lane_wit(lane, kTW12Neg);
      pcd1 = pn1 * c1;
      pcd2 = pn2 * c2;
    } else {
      lane_wit(lane, kTW12Mix);
      pcd1 = pnh * c1;
      pcd2 = pnh * c2;
    }
    real rhs12 = real(0), diag12;
    if (iidm == 0 && c2 < real(0)) {
      // LEAKC1 = -C2 (swancom5.ftn:3993): arm without fixture, counted, the solve fails closed
      out_counts_packed += 1u;
      const uint32_t tag = (static_cast<uint32_t>(kTCntStrsdLowOut) << 24) | static_cast<uint32_t>(bi & 0xFFFFFF);
      if (tag < min_out_tag) min_out_tag = tag;
      diag12 = -pcd1 - pcd2;
    } else {
      diag12 = -pcd2;
      if (bin1) {
        lane_wit(lane, kTWLowImpl);
        imatla = imatla - pcd1;
      } else {
        lane_wit(lane, kTWLowExpl);
        rhs12 = pcd1 * a1;
      }
    }
    if (c2 > real(1.e-8) && c3 > real(1.e-8)) {
      lane_wit(lane, kTW23Pos);
      pcd2 = pn2 * c2;
      pcd3 = pn1 * c3;
    } else if (c2 < real(-1.e-8) && c3 < real(-1.e-8)) {
      lane_wit(lane, kTW23Neg);
      pcd2 = pn1 * c2;
      pcd3 = pn2 * c3;
    } else {
      lane_wit(lane, kTW23Mix);
      pcd2 = pnh * c2;
      pcd3 = pnh * c3;
    }
    real rhs23 = real(0), diag23;
    if (iidp == 0 && c2 > real(0)) {
      out_counts_packed += (1u << 16);
      const uint32_t tag = (static_cast<uint32_t>(kTCntStrsdUpOut) << 24) | static_cast<uint32_t>(bi & 0xFFFFFF);
      if (tag < min_out_tag) min_out_tag = tag;
      diag23 = pcd2 + pcd3;
    } else {
      diag23 = pcd2;
      if (bin3) {
        lane_wit(lane, kTWUpImpl);
        imatua = imatua + pcd3;
      } else {
        lane_wit(lane, kTWUpExpl);
        rhs23 = -pcd3 * a3;
      }
    }
    imatda = imatda + diag12 + diag23;
    imatra = imatra + rhs12 + rhs23;
    t0b = t0b - rhs12 - rhs23;
    t1b = t1b + diag12 + diag23;
  }
}

template <class LayoutPolicy, class FpProfile = ActiveFpProfile, bool kMutants = false>
struct CoastalPointFn {
  static constexpr bool kHasMutants = kMutants;
  using Layout = LayoutPolicy;
  using Fp = FpProfile;
  using Spill = NoSpill;
  using Group = SharedGroup;
  using WorkspaceView = PointWorkspace<LayoutPolicy>;
  static constexpr bool kSmemResident = false;

  SWG_FN static int32_t serial_rank(const CViews& v, int32_t task_idx) { return v.geom[task_idx].rank; }

  SWG_FN static PointWorkspace<LayoutPolicy> make_workspace(const CViews& v, int32_t worker_slot, real* /*smem*/) {
    PointWorkspace<LayoutPolicy> ws;
    const int32_t mdc = v.mdc, msc = v.msc, nb = v.nbins;
    real* const w = v.slots + static_cast<int64_t>(worker_slot) * v.slot_stride + v.slot_guard;
    ws.slot_base = w;
    ws.slot_interior = v.slot_stride - 2 * v.slot_guard;
    ws.mdc = mdc;
    ws.msc = msc;
    ws.nbins = nb;
    ws.ra = BinView<real, LayoutPolicy>{w, mdc, msc};
    ws.da = BinView<real, LayoutPolicy>{w + nb, mdc, msc};
    ws.la = BinView<real, LayoutPolicy>{w + 2 * nb, mdc, msc};
    ws.ua = BinView<real, LayoutPolicy>{w + 3 * nb, mdc, msc};
    ws.ca = w + 4 * nb;
    ws.cx = ws.ca + msc;
    ws.cy = ws.cx + msc;
    ws.fs = ws.cy + msc;
    ws.mask = ws.fs + msc;
    return ws;
  }

  template <class Lane>
  SWG_FN static void poison(const CViews&, PointWorkspace<LayoutPolicy>& ws, Lane& lane, real val) {
    real* const sb = ws.slot_base;
    lane.for_bins(ws.slot_interior, [=](int32_t i) { sb[i] = val; });
    lane.barrier();
  }

  template <class Lane>
  SWG_FN static void run(const CViews& v, CaseHandle c, TaskHandle th, PointWorkspace<LayoutPolicy>& ws, Lane& lane) {
    using TBins = BinView<real, LayoutPolicy>;
    using TCBins = BinView<const real, LayoutPolicy>;
    const int32_t slot = c.resident_slot;
    const int32_t itask = th.task_idx;
    const TTaskGeom& g = v.geom[itask];
    const TTaskState& st = v.tstate[itask];
    CaseState& cs = v.cases[slot];
    const TParams& p = cs.params;
    const CParams& cp = v.cp;
    const CWs& o = cp.ws;
    const int32_t nb = v.nbins, mdc = v.mdc, msc = v.msc;
    const int64_t np = v.npoint;
    const int64_t kown = ldg_ro(&g.k[0]) - 1;
    real* const base = v.ac2 + static_cast<int64_t>(slot) * np * nb;
    const TBins own{base + kown * nb, mdc, msc};
    const TCBins own_c{own.p, mdc, msc};
    real* const cols = v.cols + static_cast<int64_t>(slot) * kNumCols * np;
    real* const xc = v.xcols + static_cast<int64_t>(slot) * cp.nx * np;
    unsigned long long* const ccnt = v.ccnt + static_cast<int64_t>(slot) * kCNumCounters;
    const bool lead = lane.leader();
    real* const w = ws.slot_base;
    real* const scal = w + o.scal;

    // ---- Phase 0 early exits (SWAN 41.51 swancom1.ftn:3289-3409 SWOMPU) ---------------------------
    if (lead) lane.count_add_u64(cs.counters, kTCntTasks, 1ull);
    const int32_t st_flags = ldg_ro(&st.flags);
    if (st_flags & kTDry) {
      lane.for_bins(nb, [=](int32_t bi) {
        const int32_t is = bi / mdc, id = bi - is * mdc;
        own(id, is) = real(0);
      });
      if (lead) {
        cols[static_cast<int64_t>(kColHS) * np + kown] = real(0);
        lane.count_add_u64(cs.counters, kTCntDryZeroed, 1ull);
      }
      return;
    }
    if (st_flags & kTNoUpwind) {
      if (lead) lane.count_add_u64(cs.counters, kTCntNoUpwind, 1ull);
      return;
    }
    if (st_flags & kTNoBins) {
      if (lead) lane.count_add_u64(cs.counters, kTCntNoBins, 1ull);
      return;
    }

    const real* const cg1 = v.cgo + kown * msc;
    const real* const kw1 = v.kwave + kown * msc;
    const int32_t stop_after = ldg_ro(&p.stop_after);
    const int32_t idcmin = ldg_ro(&st.idcmin);
    const int32_t idcmax = ldg_ro(&st.idcmax);
    const int32_t fulcir = ldg_ro(&p.fulcir);

    // ---- Phase 0: prep (SWPSEL mask + SPROSD ca/cx/cy) -------------------------------------------
    {
      const real* const kw2 = v.kwave + static_cast<int64_t>(ldg_ro(&g.k[1]) - 1) * msc;
      const real* const kw3 = v.kwave + static_cast<int64_t>(ldg_ro(&g.k[2]) - 1) * msc;
      const real* const kw4 = v.kwave + static_cast<int64_t>(ldg_ro(&g.k[3]) - 1) * msc;
      const real* const kw5 = v.kwave + static_cast<int64_t>(ldg_ro(&g.k[4]) - 1) * msc;
      const bool cadzero = (st_flags & kTCadZero) != 0;
      transport_prep_active(g, cadzero, mdc, msc, cg1, kw1, kw2, kw3, kw4, kw5, v.spcsig, v.ecos, v.esin, ws, lane);
    }

    // ---- Phase 1: pred (SPREDT) ------------------------------------------------------------------
    if (ldg_ro(&cs.predictor)) {
      const TCBins u2{base + static_cast<int64_t>(ldg_ro(&g.k[1]) - 1) * nb, mdc, msc};
      const TCBins u3{base + static_cast<int64_t>(ldg_ro(&g.k[2]) - 1) * nb, mdc, msc};
      uint32_t pred_cnt[1] = {0u};
      uint64_t pred_diag = kNoDiagPacked;
      transport_pred_run(g, st, mdc, nb, own, u2, u3, cg1, v.ecos, v.esin, ws, lane, pred_cnt[0], pred_diag);
      static constexpr int32_t kPredIds[1] = {kTCntPredClamp};
      lane.flush_counts_and_diag(cs.counters, kPredIds, pred_cnt, &cs.first_diag_packed, pred_diag, kNoDiagPacked);
    }
    if (stop_after == kPhPred) return;

    const real dep = ldg_ro(&v.dep2[kown]);
    const real* const sh2 = v.sinh2 + kown * msc;
    const real* const sp1 = v.sigpow;
    const real* const sp2 = v.sigpow + msc;
    const real* const sp3 = v.sigpow + 2 * msc;
    const real fxd = ldg_ro(&p.frintf_x_ddir);
    const real frintf = ldg_ro(&p.frintf);
    const int32_t srank = ldg_ro(&g.rank);

    // ---- Phase 2: SINTGRL (SWAN 41.51 swancom1.ftn:5790-6030) + JHS (:3491) ------------------------
    {
      real* const fs = ws.fs;
      real* const fs2 = w + o.fs2;
      // ETOT_DSIG(:) = SUM(AC2(:,:,K),DIM=1) * SIGPOW(:,2) * FRINTF_X_DDIR   (:5801)
      lane.for_bins(msc, [=](int32_t is) {
        real s = real(0);
        for (int32_t id = 0; id < mdc; ++id) s = s + own(id, is);
        fs[is] = s;
      });
      lane.barrier();
      if (lead) {
        lane_lead_read(lane);
        real etot = real(0);
        for (int32_t is = 0; is < msc; ++is) etot = etot + fs[is] * sp2[is] * fxd;                  // :5803 SUM
        etot = etot + fs[msc - 1] * sp2[msc - 1] * fxd * ldg_ro(&p.pwtail6) / frintf;               // :5804
        const real t = cp.psurf2 * dep;
        const real emax = real(0.25) * (t * t);                                                       // :5813
        real resc = real(0), fac = real(0);
        if (cp.isurf >= 1 && etot > emax) {  // :5814 ACUPDA and IQCM = 0 are admission conditions
          fac = emax / etot;
          resc = real(1);
          etot = emax;  // :5822
          lane.count_add_u64(ccnt, kCCntEmaxRescale, 1ull);
          lane_wit(lane, kCWResc);
        } else {
          lane_wit(lane, kCWNoResc);
        }
        scal[kSEtot] = etot;
        scal[kSResc] = resc;
        scal[kSFac] = fac;
        lane_lead_write(lane);
      }
      lane.barrier();
      lane_lanes_read_lead(lane);
      const bool resc = scal[kSResc] != real(0);
      if (resc) {
        // AC2(:,:,K) = MAX(0.,(EMAX/ETOT)*AC2(:,:,K))   (:5819), every bin of the spectrum
        const real fac = scal[kSFac];
        uint32_t clamp[1] = {0u};
        lane.for_bins(nb, [&](int32_t bi) {
          const int32_t is = bi / mdc, id = bi - is * mdc;
          real nv;
          if (c_max0(fac * own(id, is), &nv)) {
            ++clamp[0];
            lane_wit(lane, kCWClamp);
          }
          own(id, is) = nv;
        });
        static constexpr int32_t kClampIds[1] = {kCCntEmaxClamp};
        lane.flush_counts_and_diag(ccnt, kClampIds, clamp, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
        lane.barrier();
        // ACTOT_DSIG(:) = SUM(AC2(:,:,K),DIM=1) * SIGPOW(:,1) * FRINTF_X_DDIR on the rescaled spectrum (:5834)
        lane.for_bins(msc, [=](int32_t is) {
          real s = real(0);
          for (int32_t id = 0; id < mdc; ++id) s = s + own(id, is);
          fs2[is] = s;
        });
        lane.barrier();
      }
      if (lead) {
        lane_lead_read(lane);
        const real* const fsr = resc ? fs2 : fs;  // without the rescale both folds are the same fold of AC2
        const real etot = scal[kSEtot];
        real hs = real(0), ubot = real(0), tmbot = real(0), sigm01 = real(10), kmwam = real(10);
        if (etot > real(0)) {
          lane_wit(lane, kCWEtotPos);
          real etot1 = real(0), ub2 = real(0), edrk = real(0), ab2 = real(0);
          for (int32_t is = 0; is < msc; ++is) {
            const real ad = fsr[is] * sp1[is] * fxd;  // ACTOT_DSIG (post-rescale AC2)
            etot1 = etot1 + ad * sp2[is];              // ETOT_SIG_DSIG
          }
          for (int32_t is = 0; is < msc; ++is) {
            const real ad = fsr[is] * sp1[is] * fxd;
            ub2 = ub2 + ad * sp3[is] / sh2[is];  // ETOT_SIG2_DSHKD2_DSIG
          }
          for (int32_t is = 0; is < msc; ++is) {
            const real ed = fs[is] * sp2[is] * fxd;  // ETOT_DSIG keeps the pre-rescale AC2 (:5801)
            edrk = edrk + ed / sqrt_r(kw1[is]);      // ETOT_DRK_DSIG
          }
          for (int32_t is = 0; is < msc; ++is) {
            const real ed = fs[is] * sp2[is] * fxd;
            ab2 = ab2 + ed / sh2[is];  // ETOT_DSHKD2_DSIG
          }
          const real ed_m = fs[msc - 1] * sp2[msc - 1] * fxd;
          etot1 = etot1 + cp.pwtail7 * ed_m * sp1[msc - 1] / frintf;                    // :5866
          edrk = edrk + cp.pwtail5 * ed_m / (sqrt_r(kw1[msc - 1]) * frintf);            // :5870
          if (etot1 > real(0)) {
            sigm01 = etot1 / etot;  // :5879
            lane_wit(lane, kCWSigmSet);
          } else {
            lane_wit(lane, kCWSigmDef);
          }
          if (edrk > real(0)) {
            const real q = etot / edrk;
            kmwam = q * q;  // :5883 ( ETOT / EDRKTOT )**2.  (gfortran folds **2. to one multiply)
            lane_wit(lane, kCWKmSet);
          } else {
            lane_wit(lane, kCWKmDef);
          }
          if (etot > real(1.e-20)) hs = real(4) * sqrt_r(etot);
          if (ub2 > real(0)) ubot = sqrt_r(ub2);
          if (ub2 > real(0) && ab2 > real(0)) {
            tmbot = ldg_ro(&p.pi2) * sqrt_r(ab2 / ub2);
          } else {
            lane.count_add_u64(cs.counters, kTCntIntgrlUnderflow, 1ull);
            lane.min_u64(&cs.first_diag_packed, pack_first_diag(srank, kPhaseIntgrl, kTCntIntgrlUnderflow, 0));
          }
        } else {
          lane_wit(lane, kCWEtotZero);
        }
        // BRKPAR (swancom2.ftn:3121-3123, ISURF = 1): BRCOEF = PSURF(2) ; HM = BRCOEF*DEP2 (:5986) else 100. (:5989)
        const real hm = cp.isurf >= 1 ? cp.psurf2 * dep : real(100);
        real qb = real(0);
        if (etot > real(0) && cp.isurf >= 1) {
          // FRABRE (:6001). ISURF = 0 calls it with an unassigned KTETA (quirk Q1): QB is not computed then;
          // admission refuses every reader of QB (output requests, PHILIM) for ISURF = 0.
          int32_t arm = 0;
          qb = frabre(hm, etot, cp.kteta, &arm);
          if constexpr (kMutants) {
            if (arm == 1 && cp.mutant == kCMutQbBranch) qb = real(0);
          }
          lane.count_add_u64(ccnt, arm == 0 ? kCCntQbZero : (arm == 1 ? kCCntQbPartial : kCCntQbOne), 1ull);
          lane_wit(lane, arm == 0 ? kCWQb0 : (arm == 1 ? kCWQbPart : kCWQb1));
        }
        cols[static_cast<int64_t>(kColQB) * np + kown] = qb;
        cols[static_cast<int64_t>(kColUBOT) * np + kown] = ubot;
        cols[static_cast<int64_t>(kColTMBOT) * np + kown] = tmbot;
        cols[static_cast<int64_t>(kColURSELL) * np + kown] = real(0);
        cols[static_cast<int64_t>(kColBIPH) * np + kown] = real(0);
        cols[static_cast<int64_t>(kColHS) * np + kown] = hs;  // swancom1.ftn:3491
        if (cp.pbot_slot >= 0) xc[static_cast<int64_t>(cp.pbot_slot) * np + kown] = tmbot;
        scal[kSHm] = hm;
        scal[kSQb] = qb;
        scal[kSSmebrk] = sigm01;
        scal[kSKmespc] = kmwam;
        scal[kSHs] = hs;
        scal[kSUbot] = ubot;
        scal[kSTmbot] = tmbot;
        if (cp.isurf >= 1) {
          // SSURF scalars (swancom2.ftn:2092-2178, DOUBLE site) with KTETA = 1, FMEAN = SMEBRK
          SurfScalars ss = ssurf_scalars(etot, hm, qb, sigm01, cp.kteta, cp.psurf1, cp.pi);
          if constexpr (kMutants) {
            if (cp.mutant == kCMutSurfDis) ss.temp2 = ss.temp2 * (1.0 + 0x1p-20);
          }
          c_store_f64(scal + kSTemp1, ss.temp1);
          c_store_f64(scal + kSTemp2, ss.temp2);
          lane.count_add_u64(ccnt, ss.arm == 0 ? kCCntSurfNone : (ss.arm == 1 ? kCCntSurfBbLt1 : kCCntSurfBbGe1), 1ull);
          lane_wit(lane, ss.arm == 0 ? kCWSurf0 : (ss.arm == 1 ? kCWSurf1 : kCWSurf2));
        }
        if (cp.snl2) {
          // SWSNL2 (swancom4.ftn:1407-1412): X = MAX(0.75*DEP2*KMESPC, 0.5) ; X2 = MAX(-1.E15, SNLCS3*X) ;
          // CONS = SNLC1*(1. + SNLCS1/X*(1.-SNLCS2*X)*EXP(X2))   (EXP: strict in every profile)
          const real x0 = real(0.75) * dep * kmwam;
          const real x = x0 > real(0.5) ? x0 : real(0.5);
          const real x2a = cp.snlcs3 * x;
          const real x2 = x2a > real(-1.e15) ? x2a : real(-1.e15);
          scal[kSCons] = cp.snlc1 * (real(1) + cp.snlcs1 / x * (real(1) - cp.snlcs2 * x) * swg::math::strict::expf(x2));
          lane.count_add_u64(ccnt, kCCntSnl2Tasks, 1ull);
        }
        lane_lead_write(lane);
      }
      lane.barrier();
      lane_lanes_read_lead(lane);
    }
    if (stop_after == kPhIntgrl) return;

    // ---- Phase 2b: SWSNL2 UE / SA1 / SA2 (swancom4.ftn:1418-1484) --------------------------------
    // Compact arrays: UE rows ISLOW..ISHGH x columns UE_C0.., SA rows 1-ISP1..ISCHG x columns IDLOW..IDHGH.
    // Every cell a later read touches is either a zero row (IS < 1, zeroed by SWSNL2 :1395-1402) or written here.
    const int32_t percir = (idcmin == 1 && idcmax == mdc) ? 1 : 0;  // IDDLOW = IDCMIN, IDDTOP = IDCMAX (ICUR = 0)
    const int32_t idlow = idcmin - cp.maxd;                          // RANGE4 (IQUAD = 2), swancom4.ftn:641-642
    const int32_t idhgh = idcmax + cp.maxd;
    const int32_t sa_c0 = idlow;
    const real* const sa1 = w + o.sa1;
    const real* const sa2 = w + o.sa2;
    if (cp.snl2) {
      const int32_t iiid = percir ? 0 : cp.maxd;
      const int32_t idclow = percir ? 1 : idlow, idchgh = percir ? mdc : idhgh;
      const int32_t ue_c0 = idlow - iiid;
      const int32_t ue_n = (idhgh + iiid) - ue_c0 + 1;
      const int32_t ue_w = cp.ue_w, islow = cp.islow, ishgh = cp.ishgh;
      real* const ue = w + o.ue;
      const real jac = cp.jacobi;
      const real* const spcsig = v.spcsig;
      lane_wit(lane, percir ? kCWPercir : kCWNoPercir);
      // UE(IS,IDDUM) = AC2(ID,IS,K) * SPCSIG(IS) * JACOBI, IS = 1..MSC; rows < 1 stay 0   (:1424-1429)
      const int32_t n1 = (msc - islow + 1) * ue_n;
      lane.for_bins(n1, [=](int32_t i) {
        const int32_t r = i / ue_n, cc = i - r * ue_n;
        const int32_t is = islow + r;
        real val = real(0);
        if (is >= 1) {
          const int32_t iddum = ue_c0 + cc;
          const int32_t id = (iddum - 1 + mdc) % mdc;  // MOD(IDDUM-1+MDC,MDC): argument >= 0 checked on the host
          val = own(id, is - 1) * spcsig[is - 1] * jac;
        }
        ue[r * ue_w + cc] = val;
      });
      lane.barrier();
      // UE(IS,ID) = UE(IS-1,ID) * FACHFR, IS = MSC+1..ISHGH   (:1430-1434)
      const real fachfr = cp.fachfr;
      lane.for_bins(ue_n, [=](int32_t cc) {
        for (int32_t is = msc + 1; is <= ishgh; ++is) ue[(is - islow) * ue_w + cc] = ue[(is - 1 - islow) * ue_w + cc] * fachfr;
      });
      lane.barrier();
      // SA1 / SA2 (:1435-1471)
      real* const s1w = w + o.sa1;
      real* const s2w = w + o.sa2;
      const int32_t sa_w = cp.sa_w, sa_row0 = cp.sa_row0;
      const int32_t sa_n = idhgh - idlow + 1;
      const int32_t nsa = (cp.ischg - sa_row0 + 1) * sa_n;
      const real cons = scal[kSCons];
      lane.for_bins(nsa, [=](int32_t i) {
        const int32_t r = i / sa_n, cc = i - r * sa_n;
        const int32_t is = sa_row0 + r;
        const int32_t id = sa_c0 + cc;
        real s1 = real(0), s2 = real(0);
        if (is >= 1 && id >= idclow && id <= idchgh) {
          auto U = [=](int32_t rr, int32_t col) { return ue[(rr - islow) * ue_w + (col - ue_c0)]; };
          const real e00 = U(is, id);
          const real ep1 = cp.awg[0] * U(is + cp.isp1, id + cp.idp1) + cp.awg[1] * U(is + cp.isp1, id + cp.idp) +
                           cp.awg[2] * U(is + cp.isp, id + cp.idp1) + cp.awg[3] * U(is + cp.isp, id + cp.idp);
          const real em1 = cp.awg[4] * U(is + cp.ism1, id - cp.idm1) + cp.awg[5] * U(is + cp.ism1, id - cp.idm) +
                           cp.awg[6] * U(is + cp.ism, id - cp.idm1) + cp.awg[7] * U(is + cp.ism, id - cp.idm);
          const real ep2 = cp.awg[0] * U(is + cp.isp1, id - cp.idp1) + cp.awg[1] * U(is + cp.isp1, id - cp.idp) +
                           cp.awg[2] * U(is + cp.isp, id - cp.idp1) + cp.awg[3] * U(is + cp.isp, id - cp.idp);
          const real em2 = cp.awg[4] * U(is + cp.ism1, id + cp.idm1) + cp.awg[5] * U(is + cp.ism1, id + cp.idm) +
                           cp.awg[6] * U(is + cp.ism, id + cp.idm1) + cp.awg[7] * U(is + cp.ism, id + cp.idm);
          const real factor = cons * v.af11[is - 1] * e00;
          const real sa1a = e00 * (ep1 * cp.dal1 + em1 * cp.dal2) * cp.pq2;
          const real sa1b = sa1a - ep1 * em1 * cp.dal3 * cp.pq2;
          const real sa2a = e00 * (ep2 * cp.dal1 + em2 * cp.dal2) * cp.pq2;
          const real sa2b = sa2a - ep2 * em2 * cp.dal3 * cp.pq2;
          s1 = factor * sa1b;
          s2 = factor * sa2b;
        }
        s1w[r * sa_w + cc] = s1;
        s2w[r * sa_w + cc] = s2;
      });
      lane.barrier();
      if (percir) {
        // PERCIR copy (:1473-1483): SA(IS,MDC+ID) = SA(IS,ID) ; SA(IS,1-ID) = SA(IS,MDC+1-ID), ID = 1..IDHGH-MDC
        const int32_t nid = idhgh - mdc;
        const int32_t nrow = cp.ischg;  // ISCLW = 1 .. ISCHG
        lane.for_bins(nid * nrow, [=](int32_t i) {
          const int32_t j = i / nrow, rr = i - j * nrow;
          const int32_t idd = j + 1, is = rr + 1;
          const int32_t ro = (is - sa_row0) * sa_w;
          s1w[ro + (mdc + idd - sa_c0)] = s1w[ro + (idd - sa_c0)];
          s2w[ro + (mdc + idd - sa_c0)] = s2w[ro + (idd - sa_c0)];
          s1w[ro + (1 - idd - sa_c0)] = s1w[ro + (mdc + 1 - idd - sa_c0)];
          s2w[ro + (1 - idd - sa_c0)] = s2w[ro + (mdc + 1 - idd - sa_c0)];
        });
        lane.barrier();
      }
    }

    // ---- Phase 3: SOURCE (SBOT, SSURF, SWSNL2) + ACTION + SOLPRE, one pass per bin ----------------
    {
      const int64_t k2m = static_cast<int64_t>(ldg_ro(&g.k[1]) - 1);
      const int64_t k3m = static_cast<int64_t>(ldg_ro(&g.k[2]) - 1);
      const int64_t k6m = static_cast<int64_t>(ldg_ro(&g.k[5]) - 1);
      const int64_t k7m = static_cast<int64_t>(ldg_ro(&g.k[6]) - 1);
      const TCBins u2{base + k2m * nb, mdc, msc};
      const TCBins u3{base + k3m * nb, mdc, msc};
      const TCBins u6{base + k6m * nb, mdc, msc};
      const TCBins u7{base + k7m * nb, mdc, msc};
      const real* const cg2 = v.cgo + k2m * msc;
      const real* const cg3 = v.cgo + k3m * msc;
      const real* const cg6 = v.cgo + k6m * msc;
      const real* const cg7 = v.cgo + k7m * msc;
      const bool sordup = (st_flags & kTSordup) != 0;
      const bool cadzero = (st_flags & kTCadZero) != 0;
      const real rdx0 = ldg_ro(&g.rdx[0]), rdx1 = ldg_ro(&g.rdx[1]), rdy0 = ldg_ro(&g.rdy[0]), rdy1 = ldg_ro(&g.rdy[1]);
      const int32_t src_stage = stop_after == kCPhSbot ? 1 : (stop_after == kCPhSurf ? 2 : 3);
      const bool src_stop = stop_after == kCPhSbot || stop_after == kCPhSurf || stop_after == kCPhSource;
      const bool do_solpre = stop_after != kPhAction;
      const SbotEntry* const sbt = (cp.ibot >= 1) ? v.sbot + kown * msc : nullptr;
      SurfScalars ss{};
      if (cp.isurf >= 1) {
        ss.temp1 = c_load_f64(scal + kSTemp1);
        ss.temp2 = c_load_f64(scal + kSTemp2);
      }
      const real* const mask_p = ws.mask;
      const real jac = cp.jacobi;
      const int32_t sa_w = cp.sa_w, sa_row0 = cp.sa_row0;
      uint32_t out_counts_packed = 0u;
      uint32_t min_out_tag = 0xFFFFFFFFu;
      uint32_t src_cnt[2] = {0u, 0u};  // SBOT rows-bins (diagnostic), SWSNL2 floor
      lane.for_bins(nb, [&](int32_t bi) {
        const int32_t is = bi / mdc, id = bi - is * mdc;
        const real a = own(id, is);
        real imatra = real(0), imatda = real(0);  // SOURCE: IMATRA = 0. ; IMATDA = 0. (swancom1.ftn:7292-7293)
        real d0s = real(0), d1s = real(0), d1b = real(0), r0 = real(0), r1 = real(0);  // DISSC0/1, REDC0/1 = 0.
        if (t_in_sector(id + 1, idcmin, idcmax, mdc)) {
          if (sbt) {
            const SbotEntry e = sbt[is];
            if (e.on) {
              real f = e.facb;
              if constexpr (kMutants) {
                if (cp.mutant == kCMutSbotCoef) f = f * real(1.00000095367431640625);
              }
              sbot_bin(f, imatda, d1b);
              lane_wit(lane, kCWSbotOn);
            } else {
              lane_wit(lane, kCWSbotOff);
            }
          }
          if (src_stage >= 2 && cp.isurf >= 1) ssurf_bin(ss, a, imatra, imatda, d0s, d1s);
          if (src_stage >= 3 && cp.snl2) {
            // SFNL (swancom4.ftn:1528-1550), J = IDDUM of this bin inside IDCMIN..IDCMAX
            const int32_t I = is + 1;
            const int32_t J = (id + 1 >= idcmin && id + 1 <= idcmax) ? id + 1 : id + 1 - mdc;
            auto S1 = [&](int32_t r, int32_t cc) { return sa1[(r - sa_row0) * sa_w + (cc - sa_c0)]; };
            auto S2 = [&](int32_t r, int32_t cc) { return sa2[(r - sa_row0) * sa_w + (cc - sa_c0)]; };
            const real sfnl = -(real(2) * (S1(I, J) + S2(I, J))) + cp.awg[0] * (S1(I - cp.isp1, J - cp.idp1) + S2(I - cp.isp1, J + cp.idp1)) +
                              cp.awg[1] * (S1(I - cp.isp1, J - cp.idp) + S2(I - cp.isp1, J + cp.idp)) +
                              cp.awg[2] * (S1(I - cp.isp, J - cp.idp1) + S2(I - cp.isp, J + cp.idp1)) +
                              cp.awg[3] * (S1(I - cp.isp, J - cp.idp) + S2(I - cp.isp, J + cp.idp)) +
                              cp.awg[4] * (S1(I - cp.ism1, J + cp.idm1) + S2(I - cp.ism1, J - cp.idm1)) +
                              cp.awg[5] * (S1(I - cp.ism1, J + cp.idm) + S2(I - cp.ism1, J - cp.idm)) +
                              cp.awg[6] * (S1(I - cp.ism, J + cp.idm1) + S2(I - cp.ism, J - cp.idm1)) +
                              cp.awg[7] * (S1(I - cp.ism, J + cp.idm) + S2(I - cp.ism, J - cp.idm));
            const real sigpi = v.spcsig[is] * jac;
            if (sfnl > real(0)) {
              const real q = sfnl / sigpi;
              imatra = imatra + q;
              r0 = r0 + q;
              lane_wit(lane, kCWSnlPos);
            } else {
              const real x = a * sigpi;
              real den = x;
              if (!(x > real(1.e-18))) {  // MAX(1.E-18, AC2*SIGPI): equal values are the same value
                if (x < real(1.e-18)) {
                  ++src_cnt[1];
                  lane_wit(lane, kCWSnlFloor);
                }
                den = real(1.e-18);
              }
              const real q = sfnl / den;
              imatda = imatda - q;
              r1 = r1 + q;
              lane_wit(lane, kCWSnlNeg);
            }
          }
        }
        const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
        real imatla = real(0), imatua = real(0), t0a = real(0), t1a = real(0), t0b = real(0), t1b = real(0);
        if (!src_stop) {
          coastal_action_bin<LayoutPolicy, kMutants>(bi, id, is, mdc, nb, msc, idcmin, idcmax, fulcir, sordup, cadzero, rdx0, rdx1, rdy0, rdy1, &p, own_c,
                                           u2, u3, u6, u7, cg1, cg2, cg3, cg6, cg7, v.ecos, v.esin, w, lane, imatra, imatda, imatla, imatua,
                                           t0a, t1a, t0b, t1b, out_counts_packed, min_out_tag);
          if (do_solpre) {
            transport_solpre_bin(id, is, fulcir, own_c, mask_p, lane, imatra, imatda, imatla, imatua);
            w[o.aold + bo] = a;  // SOLPRE: AC2OLD(ID,IS) = AC2(ID,IS,KCGRD(1)) (swancom1.ftn:6221-6225)
          }
        }
        w[bo] = imatra;
        w[nb + bo] = imatda;
        w[2 * nb + bo] = imatla;
        w[3 * nb + bo] = imatua;
        w[o.d0s + bo] = d0s;
        w[o.d1s + bo] = d1s;
        w[o.d1b + bo] = d1b;
        w[o.r0 + bo] = r0;
        w[o.r1 + bo] = r1;
        w[o.t0a + bo] = t0a;
        w[o.t1a + bo] = t1a;
        w[o.t0b + bo] = t0b;
        w[o.t1b + bo] = t1b;
      });
      lane.barrier();
      {
        static constexpr int32_t kSrcIds[1] = {kCCntSnl2Floor};
        const uint32_t fl[1] = {src_cnt[1]};
        lane.flush_counts_and_diag(ccnt, kSrcIds, fl, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
      }
      if (!fulcir) {
        const uint32_t out_cnt[2] = {out_counts_packed & 0xFFFFu, out_counts_packed >> 16};
        const uint64_t out_diag = (min_out_tag != 0xFFFFFFFFu)
                                      ? ((static_cast<uint64_t>(static_cast<uint32_t>(srank >= 0 ? srank : 0)) << 32) |
                                         (static_cast<uint64_t>(kPhaseAction) << 28) | static_cast<uint64_t>(min_out_tag))
                                      : kNoDiagPacked;
        static constexpr int32_t kOutIds[2] = {kTCntStrsdLowOut, kTCntStrsdUpOut};
        lane.flush_counts_and_diag(cs.counters, kOutIds, out_cnt, &cs.first_diag_packed, out_diag, kNoDiagPacked);
      }
      if (src_stop) return;
    }
    if (lead) lane.count_add_u64(cs.counters, kTCntSolved, 1ull);
    if (stop_after == kPhAction || stop_after == kPhSolpre) return;

    // ---- Phase 4: SOLMAT + RESCALE ----------------------------------------------------------------
    {
      const int32_t do_rescale = (stop_after == kPhSolve) ? 0 : 1;
      const TBins ra{w, mdc, msc}, da{w + nb, mdc, msc}, la{w + 2 * nb, mdc, msc}, ua{w + 3 * nb, mdc, msc};
      uint32_t p4_cnt[3] = {0u, 0u, 0u};
      uint64_t p4_diag = kNoDiagPacked;
      lane.for_bins(msc, [&](int32_t is) {
        transport_solmat_freq(is, mdc, idcmin, idcmax, srank, own, ra, da, la, ua, p4_cnt[0], p4_diag);
        if (!do_rescale) return;
        transport_rescale_freq(is, mdc, idcmin, idcmax, srank, own, lane, p4_cnt[1], p4_cnt[2], p4_diag);
      });
      static constexpr int32_t kP4Ids[3] = {kTCntPivotGuard, kTCntNegBins, kTCntRescaledRows};
      lane.flush_counts_and_diag(cs.counters, kP4Ids, p4_cnt, &cs.first_diag_packed, p4_diag, kNoDiagPacked);
      lane.barrier();
    }
    if (stop_after == kPhSolve || stop_after == kPhRescale) return;

    // ---- Phase 5: ADDDIS (SWAN 41.51 swancom5.ftn:5025-5152) --------------------------------------
    if (cp.ladds) {
      const real* const mask_p = ws.mask;
      const real* const spcsig = v.spcsig;
      // (a) per-bin contributions, overwriting the source/transport terms they consume:
      //     d0s <- SDSDD*(DISC0(2)+DISC1(2)*ACT1)   d1b <- SDSDD*(DISC0(3)+DISC1(3)*ACT1)   r0 <- SDSDD*(REDC0(1)+REDC1(1)*ACT1)
      //     t0a <- SDSDD*(TRAC0(1)+TRAC1(1)*ACT1)   t0b <- SDSDD*(TRAC0(2)+TRAC1(2)*ACT1+IMATLA*ACT4+IMATUA*ACT5)
      // Every other ACONTR of the loop is SDSDD*(+0 + (+0)*ACT) = +0 for finite ACT (the arrays are never written
      // in this slice): subtracting +0 is the identity and ARADSTR is never -0 (it starts at +0, is ABS'd per bin,
      // and x - y / x + y give -0 only from a -0 operand), so adding +0 is the identity too. A non-finite ACT is
      // counted (kCCntNonFinite) and fails the solve closed.
      uint32_t nf[1] = {0u};
      lane.for_bins(nb, [&](int32_t bi) {
        const int32_t is = bi / mdc, id = bi - is * mdc;
        if (mask_p[id] == real(0)) return;  // ANYBIN(IDC,ISC)
        const real sig = spcsig[is];
        const real dsdd = fxd * sig;  // DDIR * FRINTF * SPCSIG(ISC)
        const real sdsdd = dsdd * sig;
        const real act1 = own(id, is);
        const real act2 = is == 0 ? real(0) : own(id, is - 1);
        const real act3 = is == msc - 1 ? real(0) : own(id, is + 1);
        const real act4 = (!fulcir && id == 0) ? real(0) : own((id - 1 + mdc) % mdc, is);
        const real act5 = (!fulcir && id == mdc - 1) ? real(0) : own((id + 1) % mdc, is);
        if (!(c_finite(act1) && c_finite(act2) && c_finite(act3) && c_finite(act4) && c_finite(act5))) ++nf[0];
        const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
        w[o.d0s + bo] = sdsdd * (w[o.d0s + bo] + w[o.d1s + bo] * act1);
        w[o.d1b + bo] = sdsdd * (real(0) + w[o.d1b + bo] * act1);
        w[o.r0 + bo] = sdsdd * (w[o.r0 + bo] + w[o.r1 + bo] * act1);
        w[o.t0a + bo] = sdsdd * (w[o.t0a + bo] + w[o.t1a + bo] * act1);
        w[o.t0b + bo] = sdsdd * (w[o.t0b + bo] + w[o.t1b + bo] * act1 + w[2 * nb + bo] * act4 + w[3 * nb + bo] * act5);
      });
      static constexpr int32_t kNfIds[1] = {kCCntNonFinite};
      lane.flush_counts_and_diag(ccnt, kNfIds, nf, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
      lane.barrier();
      // (b) the serial folds over ISC outer, IDC inner, one lane per chain. The additions keep the oracle's
      //     order exactly; the loads of a block of kFold bins are issued before its additions (they do not
      //     depend on the accumulator), so the chain waits for memory once per block, not once per bin.
      const int64_t leak_at = static_cast<int64_t>(cp.leak_slot) * np + kown;
      lane.for_bins(7, [&](int32_t k) {
        constexpr int32_t kFold = 12;
        real acc = (k == 6) ? xc[leak_at] : real(0);
        // one source array per chain (the ARADSTR chain reads five); own(id,is) and the workspace arrays share
        // LayoutPolicy::off(id,is), so every load below is unconditional (in bounds for id < mdc) and no load
        // waits for a mask value; the mask decides only which bins enter the (serial, ordered) additions
        const real* const src = k == 6 ? own.p : w + (k == 0 ? o.d0s : k == 1 ? o.d1b : k == 2 ? o.r0 : k == 3 ? o.t0a : o.t0b);
        for (int32_t is = 0; is < msc; ++is) {
          const real sig = spcsig[is];
          const real sdsdd = fxd * sig * sig;
          for (int32_t id0 = 0; id0 < mdc; id0 += kFold) {
            real mk[kFold], va[kFold], vb[kFold], vc[kFold], vd[kFold], ve[kFold];
            SWG_C_UNROLL
            for (int32_t u = 0; u < kFold; ++u) mk[u] = (id0 + u < mdc) ? mask_p[id0 + u] : real(0);
            SWG_C_UNROLL
            for (int32_t u = 0; u < kFold; ++u) {
              va[u] = vb[u] = vc[u] = vd[u] = ve[u] = real(0);
              const int32_t id = id0 + u;
              if (id >= mdc) continue;
              const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
              if (k == 5) {
                va[u] = w[o.d0s + bo];
                vb[u] = w[o.d1b + bo];
                vc[u] = w[o.r0 + bo];
                vd[u] = w[o.t0a + bo];
                ve[u] = w[o.t0b + bo];
              } else {
                va[u] = src[bo];
              }
            }
            SWG_C_UNROLL
            for (int32_t u = 0; u < kFold; ++u) {
              if (mk[u] == real(0)) continue;  // ANYBIN(IDC,ISC)
              if (k < 2) {
                acc = acc + va[u];  // ADISSIP(2), ADISSIP(3)
              } else if (k < 5) {
                acc = acc + std::fabs(va[u]);  // AREDIST(1), ATRANSP(1), ATRANSP(2)
              } else if (k == 5) {  // ARADSTR
                acc = acc - va[u];
                acc = acc - vb[u];
                acc = acc + vc[u];
                acc = acc - vd[u];
                acc = acc - ve[u];
                acc = std::fabs(acc);
              } else {  // LEAKXY += SDSDD*LEAKC1*AC2, LEAKC1 = +0 (its arms are uncovered: kTCntStrsd*Out)
                acc = acc + sdsdd * real(0) * va[u];
              }
            }
          }
        }
        scal[kSChain + k] = acc;
      });
      lane.barrier();
      if (lead) {
        lane_lead_read(lane);
        xc[leak_at] = scal[kSChain + 6];
        const real z = real(0);
        const real a2 = scal[kSChain + 0], a3 = scal[kSChain + 1], q1 = scal[kSChain + 2];
        const real t1 = scal[kSChain + 3], t2 = scal[kSChain + 4], rads = scal[kSChain + 5];
        real sum_a = real(0);
        sum_a = sum_a + z;
        sum_a = sum_a + a2;
        sum_a = sum_a + a3;
        sum_a = sum_a + z;
        sum_a = sum_a + z;
        sum_a = sum_a + z;
        sum_a = sum_a + z;
        sum_a = sum_a + z;
        const real sum_g = real(0) + z;
        real sum_r = real(0);
        sum_r = sum_r + q1;
        sum_r = sum_r + z;
        sum_r = sum_r + z;
        sum_r = sum_r + z;
        real sum_t = real(0);
        sum_t = sum_t + t1;
        sum_t = sum_t + t2;
        sum_t = sum_t + z;
        const real vals[kCNumStmt] = {z, a2, a3, z, z, z, z, z, sum_a, z, sum_g, q1, z, z, z, sum_r, t1, t2, z, sum_t, rads};
        for (int32_t k = 0; k < kCNumStmt; ++k) {
          real* const x = xc + static_cast<int64_t>(cp.stmt_slot[k]) * np + kown;
          *x = *x + vals[k];
        }
      }
      if (stop_after != kPhAll) {
        // IMATLA = 0. ; IMATUA = 0. (swancom5.ftn:5148-5149): dead in the solve, kept for the replay comparison
        lane.for_bins(nb, [&](int32_t bi) {
          const int32_t is = bi / mdc, id = bi - is * mdc;
          const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
          w[2 * nb + bo] = real(0);
          w[3 * nb + bo] = real(0);
        });
      }
      lane.barrier();
    }
    if (stop_after == kCPhAddDis) return;

    // ---- Phase 6: PHILIM (SWAN 41.51 swancom1.ftn:7978-8001), PNUMS(20) < 100 and MSC > 3 -----------
    if (cp.limiter && !(kMutants && cp.mutant == kCMutNoLimiter)) {
      const real* const mask_p = ws.mask;
      const real qb_loc = scal[kSQb];
      const bool low_on = qb_loc < cp.pn28;
      lane_wit(lane, low_on ? kCWLimLowOn : kCWLimLowOff);
      uint32_t lim[2] = {0u, 0u};
      const real* const spcsig = v.spcsig;
      lane.for_bins(nb, [&](int32_t bi) {
        const int32_t is = bi / mdc, id = bi - is * mdc;
        if (mask_p[id] == real(0)) return;  // ANYBIN(ID,IS)
        const real k = kw1[is];
        const real dac2mx = std::fabs((cp.pn20 * real(0.0081)) / (real(2) * spcsig[is] * (k * k * k) * cg1[is]));
        const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
        const real aold = w[o.aold + bo];
        real a = own(id, is);
        if (a > aold + dac2mx) {
          a = aold + dac2mx;
          own(id, is) = a;
          ++lim[0];
          lane_wit(lane, kCWLimUp);
        }
        if (low_on && a < aold - dac2mx) {
          own(id, is) = aold - dac2mx;
          ++lim[1];
          lane_wit(lane, kCWLimDown);
        }
      });
      static constexpr int32_t kLimIds[2] = {kCCntLimitUp, kCCntLimitDown};
      lane.flush_counts_and_diag(ccnt, kLimIds, lim, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
    }
  }
};

}  // namespace phys

using phys::CoastalPointFn;

}  // namespace swg
