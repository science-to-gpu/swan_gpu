// Probe point kernel (lane m0-core deliverable 5; cost model m1a-exec; unified PointFn contract m1a-tmpl):
// NOT physics. Deterministic point task with the same shape as a SWAN point visit, now implementing
// ADR-0006 §1 PointFn<LayoutPolicy, FpProfile, SpillPolicy>::run(views, CaseHandle, TaskHandle, Workspace, Lane)
// with compile-time LayoutPolicy (DirFast / FreqFast) — runtime stride_id / stride_is REMOVED!
#pragma once
#include "core/fn.h"
#include "core/handles.h"
#include "core/lane.h"
#include "core/policy.h"

namespace swg {

// device counters (events, never values)
enum : int32_t {
  kCntTasks = 0,
  kCntDryZeroed = 1,
  kCntSkippedBoundary = 2,
  kCntRescaled = 3,
  kCntWorkRounds = 4,     // cost model: work rounds executed
  kCntRoundRescaled = 5,  // cost model: rescales triggered by the fold of a round
  kNumCounters = 6
};

constexpr int32_t kTaskDry = 1;  // COMPDA(k,JDP2) <= DEPMIN: the visit zeroes the point

// One task of a sweep. Point numbers are SWAN's compressed indices (1-based); 1 is the permanent-dry
// slot, which holds immutable zeros. Out-of-domain stencil points are 1 as in SWOMPU.
struct ProbeTask {
  int32_t k;      // KCGRD(1): own point
  int32_t kx;     // KCGRD(2): (IX+KSX, IY)
  int32_t ky;     // KCGRD(3): (IX, IY+KSY)
  int32_t kd;     // (IX+KSX, IY-KSY): a point of the SAME anti-diagonal — read by the mutant only
  int32_t flags;  // kTaskDry
  int32_t rank;   // serial rank within the sweep
};

struct ProbeCost {
  int32_t rounds = 0;          // work rounds of a normal task
  int32_t heavy_rounds = 0;    // work rounds of a heavy task
  int32_t heavy_permille = 0;  // share of heavy tasks
  int32_t calm_permille = 0;   // share of calm tasks (no work rounds)
  int32_t cluster = 1;         // consecutive points that share one calm/normal/heavy class
  int32_t sector_bins = 0;     // directions of the sector (0 = MDC/4 + 2, capped at MDC)
  int32_t smem_planes = 0;     // workspace planes in block shared memory: 0, 1 (w) or 2 (w and q)
};

// trace markers
constexpr int32_t kProducerEntry = -1;   // the read saw the version the sweep started with
constexpr int32_t kProducerNoRead = -2;  // the task did not read (dry or missing upwind point)

struct ProbeViews {
  real* state = nullptr;                  // [case][point k-1][bin], addressed via compile-time BinView<real, LayoutPolicy>
  const ProbeTask* tasks = nullptr;       // tasks of the current sweep, level-contiguous
  real* slots = nullptr;                  // per-worker fallback workspace, slot_stride reals each
  unsigned long long* counters = nullptr; // kNumCounters
  int32_t npoint = 0, nbins = 0, mdc = 0;
  int32_t slot_stride = 0, slot_guard = 0;
  int32_t mutant = 0;                     // != 0: also read the same-level point kd (deliberately wrong)
  int32_t msc = 0;
  int32_t sweep = 0;                      // 0..3
  int32_t ntasks = 0;                     // tasks of the current sweep (per case)
  ProbeCost cost;
  const int32_t* case_seed = nullptr;     // per resident slot: seed of the work hash
  int32_t* writer = nullptr;              // trace: [case][point k-1] serial rank of last writer; nullptr = off
  int32_t* trace = nullptr;               // trace: [case][task][4] producers of read x, y at task start/end
  unsigned long long* witness = nullptr;  // test only (nullptr = off): poison witness
};
enum : int32_t { kWitTasks = 0, kWitDirty = 1, kWitWords = 2 };

// reals of workspace a task needs (without guards): w[nbins], q[nbins], fold result
SWG_FN int32_t probe_workspace(int32_t nbins) { return 2 * nbins + 1; }

SWG_FN uint32_t probe_hash(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA6Bu ^ (c + 0x165667B1u) * 0xC2B2AE35u;
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12;
  h *= 0x297A2D39u;
  h ^= h >> 15;
  return h;
}

SWG_FN int32_t probe_rounds(const ProbeCost& c, int32_t case_seed, int32_t k, int32_t sweep) {
  if (c.rounds <= 0 && c.heavy_rounds <= 0) return 0;
  const int32_t cluster = c.cluster > 0 ? c.cluster : 1;
  const uint32_t p = probe_hash(static_cast<uint32_t>(case_seed), static_cast<uint32_t>(k / cluster), static_cast<uint32_t>(sweep) + 0x51u) % 1000u;
  if (p < static_cast<uint32_t>(c.calm_permille)) return 0;
  if (p < static_cast<uint32_t>(c.calm_permille + c.heavy_permille)) return c.heavy_rounds;
  return c.rounds;
}

SWG_FN int32_t probe_sector_bins(const ProbeCost& c, int32_t mdc) {
  const int32_t n = c.sector_bins > 0 ? c.sector_bins : mdc / 4 + 2;
  return n < mdc ? n : mdc;
}

struct ProbeWorkspace {
  real* slot_base = nullptr;
  real* smem = nullptr;
  real* w = nullptr;
  real* q = nullptr;
  real* fold = nullptr;
  int32_t slot_interior = 0;
  int32_t smem_reals = 0;
};

// Unified PointFn implementation for the M0/m1a-exec probe kernel (ADR-0006 §1).
template <class LayoutPolicy, class FpProfile = ActiveFpProfile, class SpillPolicy = NoSpill>
struct ProbePointFn {
  using Layout = LayoutPolicy;
  using Fp = FpProfile;
  using Spill = SpillPolicy;
  using WorkspaceView = ProbeWorkspace;
  static constexpr bool kSmemResident = false;

  SWG_FN static int32_t serial_rank(const ProbeViews& v, int32_t task_idx) { return v.tasks[task_idx].rank; }

  SWG_FN static ProbeWorkspace make_workspace(const ProbeViews& v, int32_t worker_slot, real* smem) {
    ProbeWorkspace ws;
    ws.slot_base = v.slots + static_cast<int64_t>(worker_slot) * v.slot_stride + v.slot_guard;
    ws.slot_interior = v.slot_stride - 2 * v.slot_guard;
    ws.smem = smem;
    ws.smem_reals = v.cost.smem_planes * v.nbins;
    ws.w = (v.cost.smem_planes >= 1 && smem != nullptr) ? smem : ws.slot_base;
    ws.q = (v.cost.smem_planes >= 2 && smem != nullptr) ? smem + v.nbins : ws.slot_base + v.nbins;
    ws.fold = ws.slot_base + 2 * v.nbins;
    return ws;
  }

  template <class Lane>
  SWG_FN static void poison(const ProbeViews&, ProbeWorkspace& ws, Lane& lane, real val) {
    real* const sb = ws.slot_base;
    lane.for_bins(ws.slot_interior, [=](int32_t i) { sb[i] = val; });
    if (ws.smem_reals > 0 && ws.smem != nullptr) {
      real* const sm = ws.smem;
      lane.for_bins(ws.smem_reals, [=](int32_t i) { sm[i] = val; });
    }
    lane.barrier();
  }

  template <class Lane>
  SWG_FN static void run(const ProbeViews& v, CaseHandle c, TaskHandle th, ProbeWorkspace& ws, Lane& lane) {
    using Bins = BinView<real, LayoutPolicy>;
    using CBins = BinView<const real, LayoutPolicy>;
    const int32_t icase = c.resident_slot;
    const int32_t itask = th.task_idx;
    const ProbeTask t = v.tasks[itask];
    const int32_t nb = v.nbins, mdc = v.mdc, msc = v.msc;
    real* const base = v.state + static_cast<int64_t>(icase) * v.npoint * nb;
    const Bins own{base + static_cast<int64_t>(t.k - 1) * nb, mdc, msc};
    int32_t* const wr = v.writer ? v.writer + static_cast<int64_t>(icase) * v.npoint : nullptr;
    if (lane.leader()) lane.count(v.counters, kCntTasks);

    // swancom1.ftn:3289-3297: non-active point -> AC2(:,:,KCGRD(1)) = 0, RETURN
    if (t.flags & kTaskDry) {
      real* const own_p = own.p;
      lane.for_bins(nb, [=](int32_t i) { own_p[i] = real(0); });
      if (lane.leader()) {
        lane.count(v.counters, kCntDryZeroed);
        if (wr) wr[t.k - 1] = t.rank;
      }
      return;
    }
    // swancom1.ftn:3299-3300: upwind point not available -> RETURN without touching the point
    if (t.kx <= 1 || t.ky <= 1) {
      if (lane.leader()) lane.count(v.counters, kCntSkippedBoundary);
      return;
    }
    const CBins ux{base + static_cast<int64_t>(t.kx - 1) * nb, mdc, msc};
    const CBins uy{base + static_cast<int64_t>(t.ky - 1) * nb, mdc, msc};
    const CBins ud{base + static_cast<int64_t>(t.kd - 1) * nb, mdc, msc};
    real* const w = ws.w;
    real* const q = ws.q;
    real* const fold = ws.fold;
    const int32_t mutant = v.mutant;
    int32_t* const tr = v.trace ? v.trace + (static_cast<int64_t>(icase) * v.ntasks + itask) * 4 : nullptr;
    if (tr && lane.leader()) {
      tr[0] = wr[t.kx - 1];
      tr[1] = wr[t.ky - 1];
    }

    if (v.witness) {
      if (lane.leader()) {
        int32_t clean = fold[0] == fold[0] ? 1 : 0;
        for (int32_t i = 0; i < nb; ++i) clean += (w[i] == w[i] ? 1 : 0) + (q[i] == q[i] ? 1 : 0);
        lane.count(v.witness, kWitTasks);
        if (clean != 0) lane.count(v.witness, kWitDirty);
      }
      lane.barrier();
    }

    // ---- cost model: work rounds (none in the M0 probe) ----
    const int32_t rounds = probe_rounds(v.cost, v.case_seed ? v.case_seed[icase] : icase, t.k, v.sweep);
    const int32_t nsec = probe_sector_bins(v.cost, mdc);
    const int32_t id0 = (v.sweep * mdc) / 4;
    const real cap = real(0.4375) * real(nb);
    for (int32_t r = 0; r < rounds; ++r) {
      if (lane.leader()) lane.count(v.counters, kCntWorkRounds);
      // A — sector gather
      lane.for_bins(msc * nsec, [=](int32_t e) {
        const int32_t is = e / nsec, sd = e - is * nsec;
        int32_t id = id0 + sd;
        if (id >= mdc) id -= mdc;
        w[e] = real(0.5) * own(id, is) + real(0.25) * ux(id, is) + real(0.25) * uy(id, is);
      });
      lane.barrier();
      // B — per-frequency Thomas chains along sector directions
      lane.for_bins(msc, [=](int32_t is) {
        const real a = real(0.25) + real(0.015625) * real((is + r) % 5);
        const real b = real(1) + real(2) * a;
        real* const d = w + is * nsec;
        real* const cc = q + is * nsec;
        cc[0] = -a / b;
        d[0] = d[0] / b;
        for (int32_t sd = 1; sd < nsec; ++sd) {
          const real m = b + a * cc[sd - 1];
          cc[sd] = -a / m;
          d[sd] = (d[sd] + a * d[sd - 1]) / m;
        }
        real x = d[nsec - 1];
        for (int32_t sd = nsec - 1; sd >= 0; --sd) {
          if (sd < nsec - 1) x = d[sd] - cc[sd] * x;
          int32_t id = id0 + sd;
          if (id >= mdc) id -= mdc;
          own(id, is) = x;
        }
      });
      lane.barrier();
      // C — full-spectrum fold in canonical order
      if (lane.leader()) {
        real s = real(0);
        for (int32_t is = 0; is < msc; ++is)
          for (int32_t id = 0; id < mdc; ++id) s = s + own(id, is);
        const bool rescale = s > cap;
        if (rescale) lane.count(v.counters, kCntRoundRescaled);
        fold[0] = rescale ? cap / s : real(1);
      }
      lane.barrier();
      const real f = fold[0];
      if (f != real(1)) {
        real* const own_p = own.p;
        lane.for_bins(nb, [=](int32_t i) { own_p[i] = own_p[i] * f; });
      }
      lane.barrier();
    }

    // ---- M0 probe ----
    lane.for_bins(nb, [=](int32_t i) {
      const int32_t is = i / mdc, id = i - is * mdc;
      const int32_t id1 = (id + 1 == mdc) ? 0 : id + 1;
      real a = real(0.5) * own(id, is) + real(0.25) * ux(id1, is) + real(0.25) * uy(id, is);
      if (mutant) a = a + real(0.125) * ud(id, is);
      w[i] = a / (real(1) + real(i % 7) * real(0.03125));
      q[i] = w[i] * w[i];
    });
    lane.barrier();

    if (lane.leader()) {
      real s = real(0);
      for (int32_t i = 0; i < nb; ++i) s = s + w[i];
      fold[0] = s;
    }
    lane.barrier();
    tree_sum(lane, q, nb);

    const real s = fold[0];
    const bool rescale = s > cap;
    if (rescale && lane.leader()) lane.count(v.counters, kCntRescaled);
    const real f = rescale ? cap / s : real(1);
    const real rms = sqrt_r(q[0] / real(nb));
    lane.for_bins(nb, [=](int32_t i) {
      const int32_t is = i / mdc, id = i - is * mdc;
      own(id, is) = w[i] * f + real(0.001) * rms;
    });
    if (lane.leader() && wr && tr) {
      tr[2] = wr[t.kx - 1];
      tr[3] = wr[t.ky - 1];
      wr[t.k - 1] = t.rank;
    }
  }
};

}  // namespace swg
