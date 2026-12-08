// Nonlinear source-stage point function (lane m1b-nl-triad): SINTGRL NL moments + Ursell/biphase ->
// triads (SWLTA ITRIAD=1 | SWDCTA ITRIAD=5) -> Ursell gate -> SWSNL2 (IQUAD=2), composed in the order of
// SWAN 41.51 swancom1.ftn SOURCE (7548-7779), as an ADR-0006 PointFn runnable by CpuExecutor and CudaExecutor.
//
// NlV0PointFn is the V0 form: every input of a point comes from the oracle savepoint of that task (the stage
// before the triads), and the point writes the triad snapshot (pt.src.triad) and the final matrix
// (pt.src.snl2 / pt.source.SWMATR) so each stage is compared bit for bit. Batch: case b runs task
// (t + b*rot) mod ntasks, so B cases with rot != 0 see different inputs (B=8 == 8 singles check).
// The production composition into the transport point needs the source seam of INBOX (transport_action_bin
// takes the source matrix as its initial value) and is not wired here.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/handles.h"
#include "phys/snl2.h"
#include "phys/triad.h"

namespace swg {

struct NlConst {
  int32_t mdc = 0, msc = 0;
  int32_t iquad = 0;          // 0 or 2 admitted
  int32_t itriad = 0;         // 0, 1 or 5 admitted
  int32_t ibiph = 1;          // 1 admitted
  real grav = 0, pi = 0, ddir = 0, frintf = 0;
  real pwtail[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  Snl2Const q;
  TriadConst t;
};

struct NlTaskIn {
  real dep = 0, hs = 0, etot = 0;   // COMPDA(JDP2), SINTGRL HS and ETOT (after the EMAX rescale)
  real urs_in = 0, biph_in = 0;     // COMPDA(JURSEL), COMPDA(JBIPH) on SINTGRL entry
  int32_t iddlow = 0, iddtop = 0, isstop = 0;
  int32_t ursell_rule = 0;          // SINTGRL sweep-1 rule (swancom1.ftn:5907-5911) true at this visit
  int32_t triad_on = 0;             // ICUR == 0 .OR. ITER > 1 (swancom1.ftn:7554)
  int32_t iquad = 0;                // IQUAD of this iteration (PRECOR iteration 1 runs IQUAD = 0, FINDINGS S3)
  int32_t rank = 0;                 // serial visit rank (diagnostics)
};

enum NlScal : int32_t { kNlSKmespc = 0, kNlSSmebrk = 1, kNlSUrsell = 2, kNlSBiphas = 3, kNlNScal = 4 };

struct NlV0Views {
  NlConst k;
  const real* spcsig = nullptr;   // [msc]
  const real* sigpow1 = nullptr;  // SIGPOW(:,1) [msc]
  const real* sigpow2 = nullptr;  // SIGPOW(:,2) [msc]
  const real* af11 = nullptr;     // AF11(MSC4MI:MSC4MA)
  const real* qtl1 = nullptr;     // DCTA QTRI1 [msc4d*2]
  const NlTaskIn* tin = nullptr;  // [ntasks]
  const real* ac2 = nullptr;      // [ntasks][mdc*msc] AC2(ID,IS) of the point after SINTGRL
  const real* fs_pre = nullptr;   // [ntasks][msc] SUM(AC2,DIM=1) on SINTGRL entry
  const real* fs_post = nullptr;  // [ntasks][msc] SUM(AC2,DIM=1) after the EMAX rescale
  const real* kwave1 = nullptr;   // [ntasks][msc] KWAVE(:,1)
  const real* cgo1 = nullptr;     // [ntasks][msc] CGO(:,1)
  const int32_t* idcmin = nullptr;  // [ntasks][msc]
  const int32_t* idcmax = nullptr;  // [ntasks][msc]
  const real* qtl2 = nullptr;     // [ntasks][qtl2_len] this point's QTRI2 row(s)
  int32_t qtl2_len = 0;
  const real* m_ra = nullptr;     // [ntasks][nb] IMATRA entering the triad stage
  const real* m_da = nullptr;     // [ntasks][nb] IMATDA entering the triad stage
  real* tri_ra = nullptr;         // [ncase][ntasks][nb] snapshot after the triads
  real* tri_da = nullptr;
  real* out_ra = nullptr;         // [ncase][ntasks][nb] after SWSNL2 (= SOURCE's JMATR / JMATD without Bragg)
  real* out_da = nullptr;
  real* out_scal = nullptr;       // [ncase][ntasks][kNlNScal]
  uint32_t* ev = nullptr;         // [ncase][ntasks]
  const int32_t* ranks = nullptr; // [ntasks] serial rank per level-ordered task
  real* slots = nullptr;
  int32_t slot_stride = 0, slot_guard = 0;
  int32_t ntasks = 0, rot = 0;
};

struct NlWorkspace {
  real* scratch = nullptr;
  int32_t interior = 0;
};

// Reals per worker slot: max of the SWSNL2 and triad scratch (the stages run one after the other).
inline int64_t nl_slot_reals(const NlConst& k) {
  int64_t n = k.iquad == 2 ? snl2_scratch_reals(k.q) : 0;
  const int64_t t = k.itriad == 1 ? lta_scratch_reals(k.t, k.mdc, k.msc) : k.itriad == 5 ? dcta_scratch_reals(k.mdc, k.msc) : 0;
  return n > t ? n : t;
}

template <class LayoutPolicy, class FpProfile>
struct NlV0PointFn {
  using Layout = LayoutPolicy;
  using Fp = FpProfile;
  using WorkspaceView = NlWorkspace;
  static constexpr bool kSmemResident = false;

  SWG_FN static int32_t serial_rank(const NlV0Views& v, int32_t task_idx) { return v.ranks ? v.ranks[task_idx] : task_idx + 1; }

  SWG_FN static NlWorkspace make_workspace(const NlV0Views& v, int32_t worker_slot, real* /*smem*/) {
    NlWorkspace ws;
    ws.scratch = v.slots + static_cast<int64_t>(worker_slot) * v.slot_stride + v.slot_guard;
    ws.interior = v.slot_stride - 2 * v.slot_guard;
    return ws;
  }

  template <class Lane>
  SWG_FN static void poison(const NlV0Views&, NlWorkspace& ws, Lane& lane, real val) {
    real* const s = ws.scratch;
    lane.for_bins(ws.interior, [=](int32_t i) { s[i] = val; });
    lane.barrier();
  }

  template <class Lane>
  SWG_FN static void run(const NlV0Views& v, CaseHandle c, TaskHandle th, NlWorkspace& ws, Lane& lane) {
    const NlConst& k = v.k;
    const int32_t mdc = k.mdc, msc = k.msc, nb = mdc * msc;
    const int32_t t = th.task_idx;
    const int32_t src = static_cast<int32_t>((static_cast<int64_t>(t) + static_cast<int64_t>(c.logical_id) * v.rot) % v.ntasks);
    const NlTaskIn ti = v.tin[src];
    const int64_t o = (static_cast<int64_t>(c.resident_slot) * v.ntasks + t);
    const real* ac2 = v.ac2 + static_cast<int64_t>(src) * nb;
    const real* cgo1 = v.cgo1 + static_cast<int64_t>(src) * msc;
    const int32_t* idcmin = v.idcmin + static_cast<int64_t>(src) * msc;
    const int32_t* idcmax = v.idcmax + static_cast<int64_t>(src) * msc;
    real* const ra = v.out_ra + o * nb;
    real* const da = v.out_da + o * nb;
    {
      const real* mra = v.m_ra + static_cast<int64_t>(src) * nb;
      const real* mda = v.m_da + static_cast<int64_t>(src) * nb;
      lane.for_bins(nb, [=](int32_t i) {
        ra[i] = mra[i];
        da[i] = mda[i];
      });
      lane.barrier();
    }
    uint32_t ev = 0;
    // SINTGRL NL moments (KMESPC, SMEBRK) and Ursell / biphase
    const NlMoments m = nl_moments(msc, v.fs_pre + static_cast<int64_t>(src) * msc, v.fs_post + static_cast<int64_t>(src) * msc, ti.etot,
                                   v.sigpow1, v.sigpow2, v.kwave1 + static_cast<int64_t>(src) * msc, k.pwtail, k.frintf, k.ddir);
    if (!m.etot_pos) ev |= kNlEvEtotZero;
    real urs = ti.urs_in, biph = ti.biph_in;
    if (k.itriad > 0 && ti.ursell_rule) {
      urs = nl_ursell(k.grav, ti.hs, m.smebrk, ti.dep);
      biph = nl_biphas(k.t, urs);
      ev |= kNlEvUrsellSet;
    } else {
      ev |= kNlEvUrsellKept;
    }
    if (!(urs < real(10))) ev |= kNlEvUrsGe10;
    // triads (swancom1.ftn:7548-7588)
    if (k.itriad > 0 && ti.triad_on) {
      ev |= kNlEvTriadRan;
      const real* q2 = v.qtl2 + static_cast<int64_t>(src) * v.qtl2_len;
      if (k.itriad == 1)
        ev |= lta_point(lane, k.t, mdc, msc, ac2, v.spcsig, cgo1, q2, m.smebrk, urs, biph, ti.iddlow, ti.iddtop, ti.isstop, idcmin, idcmax,
                        ws.scratch, ra, da);
      else
        ev |= dcta_point(lane, k.t, mdc, msc, ac2, v.spcsig, cgo1, v.qtl1, q2, m.smebrk, urs, biph, ti.dep, ti.iddlow, ti.iddtop, ti.isstop,
                         idcmin, idcmax, ws.scratch, ra, da);
    }
    {
      real* const tra = v.tri_ra + o * nb;
      real* const tda = v.tri_da + o * nb;
      lane.for_bins(nb, [=](int32_t i) {
        tra[i] = ra[i];
        tda[i] = da[i];
      });
      lane.barrier();
    }
    // quadruplets behind the Ursell gate (swancom1.ftn:7593-7626)
    if (urs < k.t.ptriad[2]) {
      if (ti.iquad == 2)
        ev |= snl2_point(lane, k.q, mdc, msc, ac2, v.spcsig, v.af11, ti.dep, m.kmespc, ti.iddlow, ti.iddtop, ti.isstop, idcmin, idcmax,
                         ws.scratch, ra, da);
    } else {
      ev |= kNlEvSnl2Skip;
    }
    if (lane.leader()) {
      real* s = v.out_scal + o * kNlNScal;
      s[kNlSKmespc] = m.kmespc;
      s[kNlSSmebrk] = m.smebrk;
      s[kNlSUrsell] = urs;
      s[kNlSBiphas] = biph;
      v.ev[o] = ev;
    }
    lane.barrier();
  }
};

}  // namespace swg
