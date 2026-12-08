// Unified TransportPointFn<LayoutPolicy, FpProfile, SpillPolicy, GroupPolicy> (ADR-0006 §§1, 3).
//
// Composes the named SWAN 41.51 phase headers under src/phys/ on the UNSPLIT point:
//   Phase 0 : transport_prep.h    (SWOMPU early exits + SWPSEL mask + SPROSD ca/cx/cy)
//   Phase 1 : transport_pred.h    (SPREDT first-guess predictor)
//   Phase 2 : transport_intgrl.h  (SINTGRL + JHS)
//   Phase 3 : transport_action.h + transport_solpre.h (SOURCE=0, SORDUP/BSBT+RDTIM, STRSD, SOLPRE)
//   Phase 4 : transport_solmat.h + transport_rescale.h (SOLMAT Thomas + RESCALE)
//
// Key ADR-0006 invariants enforced here:
//   - Small CaseHandle (logical_id, resident_slot, compact_ordinal) + TaskHandle (task_idx, rank, slot)
//   - G=1 zero-overhead direct view under GroupPolicy = SharedGroup (zero case_group load!)
//   - Zero global atomics inside ANY bin/frequency loop: exact per-case event counts accumulated in
//     registers, reduced once per task across worker lanes, and flushed by leader to cache-line-
//     isolated CaseState::counters[]; earliest diagnostic reduced deterministically by serial_rank.
//   - Compile-time SpillPolicy: NoSpill compiles to ZERO spill code/overhead in release libraries;
//     SpillPhase captures lossless per-phase snapshots in validation targets only.
#pragma once
#include <cstdint>
#include <vector>

#include "core/fn.h"
#include "core/handles.h"
#include "core/lane.h"
#include "core/policy.h"
#include "phys/phase_meta.h"
#include "phys/transport_action.h"
#include "phys/transport_intgrl.h"
#include "phys/transport_pred.h"
#include "phys/transport_prep.h"
#include "phys/transport_rescale.h"
#include "phys/transport_solmat.h"
#include "phys/transport_solpre.h"
#include "phys/workspace.h"
#include "point/tmodel.h"

namespace swg {
namespace phys {

namespace detail {

// Fast bitmask lookup for SWPSEL ANYBIN(id) from TTaskState::sector_mask_{lo,hi} (0 SMEM bytes
// for mdc <= 128; exact t_anybin fallback for mdc > 128).
SWG_FN bool sector_mask_bit(int32_t id, uint64_t mask_lo, uint64_t mask_hi, real cgo11, const real* ecos, const real* esin, real rdx0, real rdx1,
                            real rdy0, real rdy1) {
  if (id < 64) return ((mask_lo >> static_cast<uint32_t>(id)) & UINT64_C(1)) != 0ull;
  if (id < 128) return ((mask_hi >> static_cast<uint32_t>(id - 64)) & UINT64_C(1)) != 0ull;
  const real rdx_v[2] = {rdx0, rdx1};
  const real rdy_v[2] = {rdy0, rdy1};
  return t_anybin(cgo11, ecos[id], esin[id], rdx_v, rdy_v);
}

// Leader-only exact SWAN serial-order SINTGRL fold over parallel per-frequency terms in SMEM.
// Provenance: SWAN 41.51 swancom1.ftn:5794-5897 SINTGRL, swancom1.ftn:3491 SWOMPU.
template <class Lane>
SWG_FN void fold_sintgrl_leader(int32_t msc, int64_t np, int64_t kown, int32_t srank, const TParams& p, const real* s_etot,
                                       const real* s_ub2, const real* s_ab2, real* cols, CaseState& cs, Lane& lane) {
  const real pwtail6 = ldg_ro(&p.pwtail6);
  const real frintf = ldg_ro(&p.frintf);
  const real pi2 = ldg_ro(&p.pi2);
  if constexpr (Lane::kTrace) {
    lane.trace_phase(kPhaseIntgrl);
  }
  real etot = real(0);
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
  const bool reorder_mut = (ldg_ro(&p.mutant) == kMutSintgrlReorder);
  if (!reorder_mut) {
    for (int32_t is = 0; is < msc; ++is) {
      if constexpr (Lane::kTrace) {
        lane.trace_access("SMEM.sintgrl_3msc", "SMEM.sintgrl", reinterpret_cast<uintptr_t>(&s_etot[is]), -1, true, false);
      }
      etot = etot + s_etot[is];
    }
  } else {
    for (int32_t is = msc - 1; is >= 0; --is) {
      if constexpr (Lane::kTrace) {
        lane.trace_access("SMEM.sintgrl_3msc", "SMEM.sintgrl", reinterpret_cast<uintptr_t>(&s_etot[is]), -1, true, false);
      }
      etot = etot + s_etot[is];
    }
  }
#else
  for (int32_t is = 0; is < msc; ++is) {
    if constexpr (Lane::kTrace) {
      lane.trace_access("SMEM.sintgrl_3msc", "SMEM.sintgrl", reinterpret_cast<uintptr_t>(&s_etot[is]), -1, true, false);
    }
    etot = etot + s_etot[is];
  }
#endif
  if constexpr (Lane::kTrace) {
    lane.trace_access("SMEM.sintgrl_3msc", "SMEM.sintgrl", reinterpret_cast<uintptr_t>(&s_etot[msc - 1]), -1, true, false);
  }
  etot = etot + s_etot[msc - 1] * pwtail6 / frintf;
  real hs = real(0), ubot = real(0), tmbot = real(0);
  bool underflow = false;
  if (etot > real(0)) {
    real ub2 = real(0), ab2 = real(0);
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
    if (!reorder_mut) {
      for (int32_t is = 0; is < msc; ++is) {
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sintgrl_3msc", "SMEM.sintgrl", reinterpret_cast<uintptr_t>(&s_ub2[is]), -1, true, false);
        }
        ub2 = ub2 + s_ub2[is];
      }
      for (int32_t is = 0; is < msc; ++is) {
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sintgrl_3msc", "SMEM.sintgrl", reinterpret_cast<uintptr_t>(&s_ab2[is]), -1, true, false);
        }
        ab2 = ab2 + s_ab2[is];
      }
    } else {
      for (int32_t is = msc - 1; is >= 0; --is) {
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sintgrl_3msc", "SMEM.sintgrl", reinterpret_cast<uintptr_t>(&s_ub2[is]), -1, true, false);
        }
        ub2 = ub2 + s_ub2[is];
      }
      for (int32_t is = msc - 1; is >= 0; --is) {
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sintgrl_3msc", "SMEM.sintgrl", reinterpret_cast<uintptr_t>(&s_ab2[is]), -1, true, false);
        }
        ab2 = ab2 + s_ab2[is];
      }
    }
#else
    for (int32_t is = 0; is < msc; ++is) {
      if constexpr (Lane::kTrace) {
        lane.trace_access("SMEM.sintgrl_3msc", "SMEM.sintgrl", reinterpret_cast<uintptr_t>(&s_ub2[is]), -1, true, false);
      }
      ub2 = ub2 + s_ub2[is];
    }
    for (int32_t is = 0; is < msc; ++is) {
      if constexpr (Lane::kTrace) {
        lane.trace_access("SMEM.sintgrl_3msc", "SMEM.sintgrl", reinterpret_cast<uintptr_t>(&s_ab2[is]), -1, true, false);
      }
      ab2 = ab2 + s_ab2[is];
    }
#endif
    if (etot > real(1.e-20)) hs = real(4) * sqrt_r(etot);
    if (ub2 > real(0)) ubot = sqrt_r(ub2);
    if (ub2 > real(0) && ab2 > real(0)) {
      tmbot = pi2 * sqrt_r(ab2 / ub2);
    } else {
      underflow = true;
    }
  }
  cols[static_cast<int64_t>(kColQB) * np + kown] = real(0);
  cols[static_cast<int64_t>(kColUBOT) * np + kown] = ubot;
  cols[static_cast<int64_t>(kColTMBOT) * np + kown] = tmbot;
  cols[static_cast<int64_t>(kColURSELL) * np + kown] = real(0);
  cols[static_cast<int64_t>(kColBIPH) * np + kown] = real(0);
  cols[static_cast<int64_t>(kColHS) * np + kown] = hs;
  if constexpr (Lane::kTrace) {
    lane.trace_access("COMPDA.JQB", "COMPDA[k,JQB]", reinterpret_cast<uintptr_t>(&cols[static_cast<int64_t>(kColQB) * np + kown]), kown, false, true);
    lane.trace_access("COMPDA.JUBOT", "COMPDA[k,JUBOT]", reinterpret_cast<uintptr_t>(&cols[static_cast<int64_t>(kColUBOT) * np + kown]), kown, false, true);
    lane.trace_access("COMPDA.JPBOT", "COMPDA[k,ALIAS1]", reinterpret_cast<uintptr_t>(&cols[static_cast<int64_t>(kColTMBOT) * np + kown]), kown, false, true);
    lane.trace_access("COMPDA.JURSEL", "COMPDA[k,JURSEL]", reinterpret_cast<uintptr_t>(&cols[static_cast<int64_t>(kColURSELL) * np + kown]), kown, false, true);
    lane.trace_access("COMPDA.JBIPH", "COMPDA[k,JBIPH]", reinterpret_cast<uintptr_t>(&cols[static_cast<int64_t>(kColBIPH) * np + kown]), kown, false, true);
    lane.trace_access("COMPDA.JHS", "COMPDA[k,JHS]", reinterpret_cast<uintptr_t>(&cols[static_cast<int64_t>(kColHS) * np + kown]), kown, false, true);
  }
  if (underflow) {
    lane.count_add_u64(cs.counters, kTCntIntgrlUnderflow, 1ull);
    lane.min_u64(&cs.first_diag_packed, pack_first_diag(srank, kPhaseIntgrl, kTCntIntgrlUnderflow, 0));
  }
}

// 3-lane parallel warp SINTGRL fold (CUDA) / exact serial leader fold (CPU).
// Lanes 0/1/2 fold s_etot, s_ub2, s_ab2 simultaneously in exact SWAN serial order (3x lower
// critical-path latency, explicit 0xffffffffu full-warp shuffle, 0 bit diff vs serial SWAN 41.51).
// Provenance: SWAN 41.51 swancom1.ftn:5794-5897 SINTGRL, swancom1.ftn:3491 SWOMPU.
template <class Lane>
SWG_FN void fold_sintgrl_warp(int32_t msc, int64_t np, int64_t kown, int32_t srank, const TParams& p, const real* s_etot, const real* s_ub2,
                              const real* s_ab2, real* cols, CaseState& cs, Lane& lane) {
#if defined(__CUDA_ARCH__)
  const int32_t lid = lane.lane_id();
  if (lid < warpSize) {
    const real* const src = (lid == 0) ? s_etot : ((lid == 1) ? s_ub2 : s_ab2);
    real sum = real(0);
    if (lid < 3) {
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
      const bool reorder_mut = (ldg_ro(&p.mutant) == kMutSintgrlReorder);
      if (!reorder_mut) {
        for (int32_t is = 0; is < msc; ++is) sum = sum + src[is];
      } else {
        for (int32_t is = msc - 1; is >= 0; --is) sum = sum + src[is];
      }
#else
      for (int32_t is = 0; is < msc; ++is) sum = sum + src[is];
#endif
    }
    constexpr unsigned mask = 0xffffffffu;
    const real ub2 = __shfl_sync(mask, sum, 1);
    const real ab2 = __shfl_sync(mask, sum, 2);
    if (lid == 0) {
      const real pwtail6 = ldg_ro(&p.pwtail6);
      const real frintf = ldg_ro(&p.frintf);
      const real pi2 = ldg_ro(&p.pi2);
      const real etot = sum + s_etot[msc - 1] * pwtail6 / frintf;
      real hs = real(0), ubot = real(0), tmbot = real(0);
      bool underflow = false;
      if (etot > real(0)) {
        if (etot > real(1.e-20)) hs = real(4) * sqrt_r(etot);
        if (ub2 > real(0)) ubot = sqrt_r(ub2);
        if (ub2 > real(0) && ab2 > real(0)) {
          tmbot = pi2 * sqrt_r(ab2 / ub2);
        } else {
          underflow = true;
        }
      }
      cols[static_cast<int64_t>(kColQB) * np + kown] = real(0);
      cols[static_cast<int64_t>(kColUBOT) * np + kown] = ubot;
      cols[static_cast<int64_t>(kColTMBOT) * np + kown] = tmbot;
      cols[static_cast<int64_t>(kColURSELL) * np + kown] = real(0);
      cols[static_cast<int64_t>(kColBIPH) * np + kown] = real(0);
      cols[static_cast<int64_t>(kColHS) * np + kown] = hs;
      if (underflow) {
        lane.count_add_u64(cs.counters, kTCntIntgrlUnderflow, 1ull);
        lane.min_u64(&cs.first_diag_packed, pack_first_diag(srank, kPhaseIntgrl, kTCntIntgrlUnderflow, 0));
      }
    }
  }
#else
  if (lane.leader()) fold_sintgrl_leader(msc, np, kown, srank, p, s_etot, s_ub2, s_ab2, cols, cs, lane);
#endif
}

// SPREDT helper for WarpLane (iter 1 only; inlined with zero ABI stack frame).
template <class LayoutPolicy, class Lane>
SWG_FN void run_pred_smem_warp(int32_t mdc, int32_t msc, int32_t id0, int32_t ndir, int32_t srank, real rdx0, real rdx1, real rdy0,
                               real rdy1, uint64_t mask_lo, uint64_t mask_hi, const real* cg1, real cgo11, const real* ecos,
                               const real* esin, BinView<const real, LayoutPolicy> u2, BinView<const real, LayoutPolicy> u3,
                               BinView<real, LayoutPolicy> own, CaseState& cs, Lane& lane) {
  const int32_t lid = lane.lane_id();
  const int32_t lcnt = lane.lane_count();
  uint32_t pred_cnt[1] = {0u};
  uint64_t pred_diag = kNoDiagPacked;
  for (int32_t is = lid; is < msc; is += lcnt) {
    const real cg1_is = cg1[is];
    int32_t id = id0;
    for (int32_t dk = 0; dk < ndir; ++dk) {
      if (sector_mask_bit(id, mask_lo, mask_hi, cgo11, ecos, esin, rdx0, rdx1, rdy0, rdy1)) {
        const real cax = cg1_is * ecos[id];
        const real cay = cg1_is * esin[id];
        const real cden = rdx0 * cax + rdy0 * cay;
        const real cnum = (rdx0 + rdx1) * cax + (rdy0 + rdy1) * cay;
        const real weig1 = cden / cnum;
        const real weig2 = real(1) - weig1;
        const real s = weig1 * u2(id, is) + weig2 * u3(id, is);
        if (s > real(0)) {
          own(id, is) = s;
        } else {
          if (s < real(0)) {
            ++pred_cnt[0];
            const uint64_t d = pack_first_diag(srank, kPhasePred, kTCntPredClamp, is * mdc + id);
            if (d < pred_diag) pred_diag = d;
          }
          own(id, is) = real(0);
        }
      }
      if (++id == mdc) id = 0;
    }
  }
  static constexpr int32_t kPredIds[1] = {kTCntPredClamp};
  lane.flush_counts_and_diag(cs.counters, kPredIds, pred_cnt, &cs.first_diag_packed, pred_diag, kNoDiagPacked);
}

// SPREDT helper for BlockLane (iter 1 only; inlined with zero ABI stack frame).
template <class LayoutPolicy, class Lane>
SWG_FN void run_pred_smem_block(int32_t mdc, int32_t msc, int32_t idcmin, int32_t ndir, int32_t srank, real rdx0, real rdx1, real rdy0,
                                real rdy1, uint64_t mask_lo, uint64_t mask_hi, const real* cg1, real cgo11, const real* ecos,
                                const real* esin, BinView<const real, LayoutPolicy> u2, BinView<const real, LayoutPolicy> u3,
                                BinView<real, LayoutPolicy> own, CaseState& cs, Lane& lane) {
  uint32_t pred_cnt[1] = {0u};
  uint64_t pred_diag = kNoDiagPacked;
  const int32_t sec_bins = ndir * msc;
  lane.for_bins(sec_bins, [&](int32_t sb) {
    int32_t dk, is;
    if constexpr (LayoutPolicy::is_freq_fast) {
      dk = sb / msc;
      is = sb - dk * msc;
    } else {
      is = sb / ndir;
      dk = sb - is * ndir;
    }
    const int32_t id = t_wrap(idcmin + dk, mdc) - 1;
    if (!sector_mask_bit(id, mask_lo, mask_hi, cgo11, ecos, esin, rdx0, rdx1, rdy0, rdy1)) return;
    const real cax = cg1[is] * ecos[id];
    const real cay = cg1[is] * esin[id];
    const real cden = rdx0 * cax + rdy0 * cay;
    const real cnum = (rdx0 + rdx1) * cax + (rdy0 + rdy1) * cay;
    const real weig1 = cden / cnum;
    const real weig2 = real(1) - weig1;
    const real s = weig1 * u2(id, is) + weig2 * u3(id, is);
    if (s > real(0)) {
      own(id, is) = s;
    } else {
      if (s < real(0)) {
        ++pred_cnt[0];
        const uint64_t d = pack_first_diag(srank, kPhasePred, kTCntPredClamp, is * mdc + id);
        if (d < pred_diag) pred_diag = d;
      }
      own(id, is) = real(0);
    }
  });
  static constexpr int32_t kPredIds[1] = {kTCntPredClamp};
  lane.flush_counts_and_diag(cs.counters, kPredIds, pred_cnt, &cs.first_diag_packed, pred_diag, kNoDiagPacked);
  lane.barrier();
}

// ADR-0006 §2 Split-Node A(i): non-predictor SINTGRL task (single-source CPU + CUDA).
// Whitelist: SOURCE=0 transport-only, non-predictor (cs.predictor == 0), active non-exit point.
// Reads ONLY AC2(kown) (end-state of sweep s-1), sigpow, sinh2[kown]; writes ONLY cols(kown) +
// underflow diagnostic. Zero upwind dependency, zero AC2 write, zero global scratch tile.
// Ordered before B(i) via A(i) -> B(i) WAR edge on AC2(kown).
template <class LayoutPolicy, class FpProfile, class Lane>
SWG_FN void run_split_a_task(const TViews& v, const TTaskGeom& g, CaseState& cs, int32_t slot, int64_t g_pt_off, int64_t kown, real* s_tmp,
                             Lane& lane) {
  using TCBins = BinView<const real, LayoutPolicy>;
  const int32_t mdc = v.mdc, msc = v.msc, nb = v.nbins;
  const int64_t np = v.npoint;
  const real* const base = v.ac2 + static_cast<int64_t>(slot) * np * nb;
  const TCBins own_c{base + kown * nb, mdc, msc};
  real* const cols = v.cols + static_cast<int64_t>(slot) * kNumCols * np;
  const TParams& p = cs.params;
  const real* const sigpow1 = v.sigpow;
  const real* const sigpow2 = v.sigpow + msc;
  const real* const sigpow3 = v.sigpow + 2 * msc;
  const real* const sh2 = (v.sinh2 + g_pt_off) + kown * msc;
  const real frintf_x_ddir = ldg_ro(&p.frintf_x_ddir);
  const int32_t srank = ldg_ro(&g.rank);
  const int32_t lid = lane.lane_id();
  const int32_t lcnt = lane.lane_count();
  real* const s_etot = s_tmp;
  real* const s_ub2 = s_tmp + msc;
  real* const s_ab2 = s_tmp + 2 * msc;
  if constexpr (Lane::kTrace) {
    lane.trace_branch("split_a.sintgrl_nonpred");
    lane.trace_phase(kPhaseIntgrl);
    lane.trace_access("SIGPOW.1_3", "SIGPOW", reinterpret_cast<uintptr_t>(sigpow1), -1, true, false);
    lane.trace_access("SINH2.stencil1", "SINH2[g,k1]", reinterpret_cast<uintptr_t>(sh2), kown, true, false);
  }
  for (int32_t is = lid; is < msc; is += lcnt) {
    real fsum = real(0);
    int32_t id = 0;
    for (; id + 3 < mdc; id += 4) {
      const real v0 = own_c(id, is);
      const real v1 = own_c(id + 1, is);
      const real v2 = own_c(id + 2, is);
      const real v3 = own_c(id + 3, is);
      if constexpr (Lane::kTrace) {
        lane.trace_access("AC2.own", "AC2[k]", reinterpret_cast<uintptr_t>(&own_c(id, is)), kown, true, false);
        lane.trace_access("AC2.own", "AC2[k]", reinterpret_cast<uintptr_t>(&own_c(id + 1, is)), kown, true, false);
        lane.trace_access("AC2.own", "AC2[k]", reinterpret_cast<uintptr_t>(&own_c(id + 2, is)), kown, true, false);
        lane.trace_access("AC2.own", "AC2[k]", reinterpret_cast<uintptr_t>(&own_c(id + 3, is)), kown, true, false);
      }
      fsum = (((fsum + v0) + v1) + v2) + v3;
    }
    for (; id < mdc; ++id) {
      if constexpr (Lane::kTrace) {
        lane.trace_access("AC2.own", "AC2[k]", reinterpret_cast<uintptr_t>(&own_c(id, is)), kown, true, false);
      }
      fsum = fsum + own_c(id, is);
    }
    const real et_i = fsum * sigpow2[is] * frintf_x_ddir;
    const real actot_dsig = fsum * sigpow1[is] * frintf_x_ddir;
    const real sh2_i = sh2[is];
    s_etot[is] = et_i;
    if constexpr (FpProfile::is_prod) {
      const real inv_sh2 = real(1) / sh2_i;
      s_ub2[is] = actot_dsig * sigpow3[is] * inv_sh2;
      s_ab2[is] = et_i * inv_sh2;
    } else {
      s_ub2[is] = actot_dsig * sigpow3[is] / sh2_i;
      s_ab2[is] = et_i / sh2_i;
    }
    if constexpr (Lane::kTrace) {
      lane.trace_access("SMEM.sintgrl_3msc", "SMEM.sintgrl", reinterpret_cast<uintptr_t>(&s_etot[is]), -1, false, true);
      lane.trace_access("SMEM.sintgrl_3msc", "SMEM.sintgrl", reinterpret_cast<uintptr_t>(&s_ub2[is]), -1, false, true);
      lane.trace_access("SMEM.sintgrl_3msc", "SMEM.sintgrl", reinterpret_cast<uintptr_t>(&s_ab2[is]), -1, false, true);
    }
  }
  lane.barrier();
  fold_sintgrl_warp(msc, np, kown, srank, p, s_etot, s_ub2, s_ab2, cols, cs, lane);
}

// Fused per-frequency sector-compact SMEM transport engine for WarpLane (NoSpill, stop_after == kPhAll).
// When SplitB == true (ADR-0006 §2 non-predictor sweeps), SPREDT & SINTGRL are compiled out entirely
// (A(i) already executed SINTGRL before B(i)), cutting code size, register pressure, and 0 barriers!
template <class LayoutPolicy, class FpProfile, bool SplitB, class Lane>
SWG_FN void run_smem_warp(const TViews& v, const TTaskGeom& g, const TTaskState& st, CaseState& cs, const TParams& p, int32_t slot, int64_t g_pt_off,
                          int64_t kown, real* base, BinView<real, LayoutPolicy> own, real* cols, PointWorkspace<LayoutPolicy>& ws, Lane& lane) {
  using TCBins = BinView<const real, LayoutPolicy>;
  const TCBins own_c{own.p, v.mdc, v.msc};
  const int32_t mdc = v.mdc, msc = v.msc, nb = v.nbins;
  const int64_t np = v.npoint;
  const int32_t idcmin = ldg_ro(&st.idcmin);
  const int32_t idcmax = ldg_ro(&st.idcmax);
  const int32_t ndir = idcmax - idcmin + 1;
  const int32_t id0 = t_wrap(idcmin, mdc) - 1;
  const int32_t idN = t_wrap(idcmax, mdc) - 1;
  const int32_t st_flags = ldg_ro(&st.flags);
  const bool sordup = (st_flags & kTSordup) != 0;
  const bool cadzero = (st_flags & kTCadZero) != 0;
  const int32_t fulcir = ldg_ro(&p.fulcir);
  const int32_t nstatc = ldg_ro(&p.nstatc);
  const int32_t srank = ldg_ro(&g.rank);
  const real rdx0 = ldg_ro(&g.rdx[0]), rdx1 = ldg_ro(&g.rdx[1]);
  const real rdy0 = ldg_ro(&g.rdy[0]), rdy1 = ldg_ro(&g.rdy[1]);
  const uint64_t mask_lo = ldg_ro(&st.sector_mask_lo);
  const uint64_t mask_hi = ldg_ro(&st.sector_mask_hi);
  const real* const cgo_g = v.cgo + g_pt_off;
  const real* const cg1 = cgo_g + kown * msc;
  const real cgo11 = cg1[0];
  const real* const ecos = v.ecos;
  const real* const esin = v.esin;
  const int64_t k2m = static_cast<int64_t>(ldg_ro(&g.k[1]) - 1);
  const int64_t k3m = static_cast<int64_t>(ldg_ro(&g.k[2]) - 1);
  const TCBins u2{base + k2m * nb, mdc, msc};
  const TCBins u3{base + k3m * nb, mdc, msc};
  const int32_t lid = lane.lane_id();
  const int32_t lcnt = lane.lane_count();
  const bool lead = lane.leader();

  const int32_t tile_stride = ws.smem_ndir * msc;
  // StrictProfile stores 3 planes (s_da, s_ua, s_ra) for exact Thomas back-sub rounding;
  // ProdProfile pre-scales s_ua/s_ra by inv_d -> only 2 SMEM planes (33% less SMEM, +50% occupancy, 1 FMA back-sub!).
  real* const s_ua = FpProfile::is_prod ? ws.smem_tile : (ws.smem_tile + tile_stride);
  real* const s_ra = s_ua + tile_stride;
  real* const s_da = ws.smem_tile;

  if constexpr (!SplitB) {
    const int32_t stop_after = ldg_ro(&p.stop_after);
    // Phase 1: SPREDT (iter 1 only)
    if (ldg_ro(&cs.predictor)) {
      run_pred_smem_warp<LayoutPolicy>(mdc, msc, id0, ndir, srank, rdx0, rdx1, rdy0, rdy1, mask_lo, mask_hi, cg1, cgo11, ecos, esin, u2, u3, own, cs,
                                       lane);
    }
    if (stop_after == kPhPred) return;

    // Phase 2: SINTGRL (4x-unrolled exact-order per-freq scan + 3-lane parallel warp fold)
    {
      const real* const sigpow1 = v.sigpow;
      const real* const sigpow2 = v.sigpow + msc;
      const real* const sigpow3 = v.sigpow + 2 * msc;
      const real* const sh2 = (v.sinh2 + g_pt_off) + kown * msc;
      const real frintf_x_ddir = ldg_ro(&p.frintf_x_ddir);
      real* const s_etot = ws.smem_tile;
      real* const s_ub2 = ws.smem_tile + msc;
      real* const s_ab2 = ws.smem_tile + 2 * msc;
      for (int32_t is = lid; is < msc; is += lcnt) {
        real fsum = real(0);
        int32_t id = 0;
        for (; id + 3 < mdc; id += 4) {
          const real v0 = own_c(id, is);
          const real v1 = own_c(id + 1, is);
          const real v2 = own_c(id + 2, is);
          const real v3 = own_c(id + 3, is);
          fsum = (((fsum + v0) + v1) + v2) + v3;
        }
        for (; id < mdc; ++id) fsum = fsum + own_c(id, is);
        const real et_i = fsum * sigpow2[is] * frintf_x_ddir;
        const real actot_dsig = fsum * sigpow1[is] * frintf_x_ddir;
        const real sh2_i = sh2[is];
        s_etot[is] = et_i;
        if constexpr (FpProfile::is_prod) {
          const real inv_sh2 = real(1) / sh2_i;
          s_ub2[is] = actot_dsig * sigpow3[is] * inv_sh2;
          s_ab2[is] = et_i * inv_sh2;
        } else {
          s_ub2[is] = actot_dsig * sigpow3[is] / sh2_i;
          s_ab2[is] = et_i / sh2_i;
        }
      }
      lane.barrier();
      fold_sintgrl_warp(msc, np, kown, srank, p, s_etot, s_ub2, s_ab2, cols, cs, lane);
      lane.barrier();  // warp fold finished reading ws.smem_tile[0..3*msc-1] before Phase 3 overwrites
    }
    if (stop_after == kPhIntgrl) return;

    // Phase 3 stop boundary (kPhAction / kPhSolpre): record STRSD edge outflow events + kTCntSolved
    // without running Phase 4 (SOLMAT/RESCALE) and without mutating AC2.
    if (stop_after == kPhAction || stop_after == kPhSolpre) {
      uint32_t out_cnt[2] = {0u, 0u};
      uint64_t out_diag = kNoDiagPacked;
      if (!fulcir && !cadzero) {
        const int64_t k4m = static_cast<int64_t>(ldg_ro(&g.k[3]) - 1);
        const int64_t k5m = static_cast<int64_t>(ldg_ro(&g.k[4]) - 1);
        for (int32_t is = lid; is < msc; is += lcnt) {
          const real* const cl_is = (v.cloc + g_pt_off) + is;
          const real cx_is = real(0.5) * rdx0 * (cl_is[k5m * msc] - cl_is[k2m * msc]) + real(0.5) * rdx1 * (cl_is[k4m * msc] - cl_is[k3m * msc]);
          const real cy_is = real(0.5) * rdy0 * (cl_is[k5m * msc] - cl_is[k2m * msc]) + real(0.5) * rdy1 * (cl_is[k4m * msc] - cl_is[k3m * msc]);
          const real ca_is = (v.cgo_div_cloc + g_pt_off)[kown * msc + is];
          int32_t id = id0;
          for (int32_t dk = 0; dk < ndir; ++dk) {
            if (sector_mask_bit(id, mask_lo, mask_hi, cgo11, ecos, esin, rdx0, rdx1, rdy0, rdy1)) {
              const real c2 = ca_is * (esin[id] * cx_is - ecos[id] * cy_is);
              if (id == 0 && c2 < real(0)) {
                ++out_cnt[0];
                const uint64_t od = pack_first_diag(srank, kPhaseAction, kTCntStrsdLowOut, is * mdc + id);
                if (od < out_diag) out_diag = od;
              }
              if (id == mdc - 1 && c2 > real(0)) {
                ++out_cnt[1];
                const uint64_t od = pack_first_diag(srank, kPhaseAction, kTCntStrsdUpOut, is * mdc + id);
                if (od < out_diag) out_diag = od;
              }
            }
            if (++id == mdc) id = 0;
          }
        }
      }
      if (!fulcir) {
        static constexpr int32_t kOutIds[2] = {kTCntStrsdLowOut, kTCntStrsdUpOut};
        lane.flush_counts_and_diag(cs.counters, kOutIds, out_cnt, &cs.first_diag_packed, out_diag, kNoDiagPacked);
      }
      if (lead) lane.count_add_u64(cs.counters, kTCntSolved, 1ull);
      return;
    }
  } else {
    (void)cols;
  }

  // Phase 0 (SPROSD) + Phase 3 (ACTION+SOLPRE) + Phase 4 (SOLMAT+RESCALE) fused per frequency!
  // Register-lean addressing: compute single bin offset `bo` per dk, avoid holding 6+ persistent 64-bit
  // stencil pointers or hoisting FP64 `rdtim` out of the stationary path.
  const int64_t off2 = k2m * nb;
  const int64_t off3 = k3m * nb;
  const int64_t k6m = sordup ? static_cast<int64_t>(ldg_ro(&g.k[5]) - 1) : 0;
  const int64_t k7m = sordup ? static_cast<int64_t>(ldg_ro(&g.k[6]) - 1) : 0;
  const int64_t off6 = k6m * nb;
  const int64_t off7 = k7m * nb;
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
  const int32_t mutant = ldg_ro(&p.mutant);
#endif
  const real pnh = ldg_ro(&p.pnh);
  const real pn1 = ldg_ro(&p.pn1);
  const real pn2 = ldg_ro(&p.pn2);

  if constexpr (Lane::kTrace) {
    if constexpr (SplitB) {
      lane.trace_branch(sordup ? "split_b.sordup_nonpred" : "split_b.bsbt_nonpred");
    }
    lane.trace_access(sordup ? "CGO.stencil1_7" : "CGO.stencil1_3", sordup ? "CGO[g,k1..k7]" : "CGO[g,k1..k3]",
                      reinterpret_cast<uintptr_t>(cgo_g + kown * msc), kown, true, false);
    lane.trace_access("ECOS_ESIN", "SPCDIR", reinterpret_cast<uintptr_t>(ecos), -1, true, false);
    if (!cadzero) {
      lane.trace_access("CLOC.stencil2_5", "CLOC[g,k2..k5]", reinterpret_cast<uintptr_t>(v.cloc + g_pt_off + k2m * msc), k2m, true, false);
      lane.trace_access("CGO_DIV_CLOC.stencil1", "CGO_DIV_CLOC[g,k1]",
                        reinterpret_cast<uintptr_t>(v.cgo_div_cloc + g_pt_off + kown * msc), kown, true, false);
    }
  }

  uint32_t ev_cnt[5] = {0u, 0u, 0u, 0u, 0u};  // piv, neg, resc_rows, strsd_low, strsd_up
  uint64_t ev_diag = kNoDiagPacked;

  for (int32_t is = lid; is < msc; is += lcnt) {
    // SPROSD in 3 registers using exact depth-epoch precomputed cloc & cgo/cloc (0 divisions!)
    real ca_is = real(0), cx_is = real(0), cy_is = real(0);
    if (!cadzero) {
      const int64_t k4m = static_cast<int64_t>(ldg_ro(&g.k[3]) - 1);
      const int64_t k5m = static_cast<int64_t>(ldg_ro(&g.k[4]) - 1);
      const real* const cl_is = (v.cloc + g_pt_off) + is;
      const real cloc2 = cl_is[k2m * msc];
      const real cloc3 = cl_is[k3m * msc];
      const real cloc4 = cl_is[k4m * msc];
      const real cloc5 = cl_is[k5m * msc];
      cx_is = real(0.5) * rdx0 * (cloc5 - cloc2) + real(0.5) * rdx1 * (cloc4 - cloc3);
      cy_is = real(0.5) * rdy0 * (cloc5 - cloc2) + real(0.5) * rdy1 * (cloc4 - cloc3);
      ca_is = (v.cgo_div_cloc + g_pt_off)[kown * msc + is];
    }

    const real* const cgo_is = cgo_g + is;
    const real cg1_is = cgo_is[kown * msc];
    const real cg2_is = cgo_is[k2m * msc];
    const real cg3_is = cgo_is[k3m * msc];
    const real cg6_is = sordup ? cgo_is[k6m * msc] : real(0);
    const real cg7_is = sordup ? cgo_is[k7m * msc] : real(0);

    // Sliding-window CAD initialization (cuts CAD recomputes by 3x, 0 bit diff)
    real cad_prev = real(0), cad_cur = real(0);
    if (!cadzero) {
      cad_cur = ca_is * (esin[id0] * cx_is - ecos[id0] * cy_is);
      if (fulcir || id0 > 0) {
        const int32_t im = (id0 > 0) ? (id0 - 1) : (mdc - 1);
        cad_prev = ca_is * (esin[im] * cx_is - ecos[im] * cy_is);
      } else {
        cad_prev = cad_cur;
      }
    }

    real da_prev = real(0), ua_prev = real(0), ra_prev = real(0);
    uint32_t piv_cnt = 0u;
    int32_t min_piv_id = mdc;

    // Fused ACTION + SOLPRE + Thomas forward elimination across active sector k = 0..ndir-1
    int32_t id = id0;
    for (int32_t dk = 0; dk < ndir; ++dk) {
      const int32_t id_prev = (id > 0) ? (id - 1) : (mdc - 1);
      const int32_t id_next = (id + 1 < mdc) ? (id + 1) : 0;
      const real ec = ecos[id], es = esin[id];
      const int32_t bo = LayoutPolicy::off(id, is, mdc, msc);
      const real* const base_bo = base + bo;
      real imatra = real(0), imatda = real(0), imatla = real(0), imatua = real(0);

      const real cax1 = cg1_is * ec, cay1 = cg1_is * es;
      const real cax2 = cg2_is * ec, cay2 = cg2_is * es;
      const real cax3 = cg3_is * ec, cay3 = cg3_is * es;
      real fxy1, fxy2;
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
      real rhs_t0 = real(0), rhs_t1 = real(0), rhs_t2 = real(0), rhs_t3 = real(0);
#endif
      if (sordup) {
        const real cax6 = cg6_is * ec, cay6 = cg6_is * es;
        const real cax7 = cg7_is * ec, cay7 = cg7_is * es;
        const real xmu1 = rdx0 * cax1 + rdy0 * cay1, ymu1 = rdx1 * cax1 + rdy1 * cay1;
        const real xmu2 = rdx0 * cax2 + rdy0 * cay2;
        const real ymu3 = rdx1 * cax3 + rdy1 * cay3;
        const real xmu6 = rdx0 * cax6 + rdy0 * cay6;
        const real ymu7 = rdx1 * cax7 + rdy1 * cay7;
        const real v2 = base_bo[off2], v3 = base_bo[off3], v6 = base_bo[off6], v7 = base_bo[off7];
        if constexpr (Lane::kTrace) {
          lane.trace_access("AC2.upwind2", "AC2[k2]", reinterpret_cast<uintptr_t>(&base_bo[off2]), k2m, true, false);
          lane.trace_access("AC2.upwind3", "AC2[k3]", reinterpret_cast<uintptr_t>(&base_bo[off3]), k3m, true, false);
          lane.trace_access("AC2.upwind6", "AC2[k6]", reinterpret_cast<uintptr_t>(&base_bo[off6]), k6m, true, false);
          lane.trace_access("AC2.upwind7", "AC2[k7]", reinterpret_cast<uintptr_t>(&base_bo[off7]), k7m, true, false);
        }
        if (ymu1 > xmu1) {
          fxy1 = real(1.5) * xmu1 + real(1.5) * ymu1;
          const real t2 = v2 * real(2.0) * xmu2;
          const real t6 = -(v6 * real(0.5) * xmu6);
          const real t3 = v3 * real(2.0) * ymu3;
          const real t7 = -(v7 * real(0.5) * ymu7);
          fxy2 = ((t2 + t6) + t3) + t7;
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
          rhs_t0 = t2; rhs_t1 = t6; rhs_t2 = t3; rhs_t3 = t7;
#endif
        } else {
          fxy1 = real(1.5) * ymu1 + real(1.5) * xmu1;
          const real t3 = v3 * real(2.0) * ymu3;
          const real t7 = -(v7 * real(0.5) * ymu7);
          const real t2 = v2 * real(2.0) * xmu2;
          const real t6 = -(v6 * real(0.5) * xmu6);
          fxy2 = ((t3 + t7) + t2) + t6;
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
          rhs_t0 = t3; rhs_t1 = t7; rhs_t2 = t2; rhs_t3 = t6;
#endif
        }
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
        if (mutant == kMutBsbtCoef) fxy1 = fxy1 * real(1.0000002384185791);
#endif
        imatra = imatra + fxy2;
        imatda = imatda + fxy1;
      } else {
        const real v2 = base_bo[off2], v3 = base_bo[off3];
        if constexpr (Lane::kTrace) {
          lane.trace_access("AC2.upwind2", "AC2[k2]", reinterpret_cast<uintptr_t>(&base_bo[off2]), k2m, true, false);
          lane.trace_access("AC2.upwind3", "AC2[k3]", reinterpret_cast<uintptr_t>(&base_bo[off3]), k3m, true, false);
        }
        fxy1 = (rdx0 + rdx1) * cax1 + (rdy0 + rdy1) * cay1;
        const real a0 = rdx0 * cax2 * v2;
        const real a1 = rdx1 * cax3 * v3;
        const real a2 = rdy0 * cay2 * v2;
        const real a3 = rdy1 * cay3 * v3;
        fxy2 = ((a0 + a1) + a2) + a3;
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
        rhs_t0 = a0; rhs_t1 = a1; rhs_t2 = a2; rhs_t3 = a3;
        if (mutant == kMutBsbtCoef) fxy1 = fxy1 * real(1.0000002384185791);
#endif
        if (nstatc == 1) {
          const double rdtim = ldg_ro(&p.rdtim);
          const real acold = v.ac1[(static_cast<int64_t>(slot) * np + kown) * nb + bo];
          if constexpr (Lane::kTrace) {
            lane.trace_access("AC1.own.sector", "AC1[k]",
                              reinterpret_cast<uintptr_t>(&v.ac1[(static_cast<int64_t>(slot) * np + kown) * nb + bo]), kown, true, false);
          }
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
          const real fxy2_eff = (mutant == kMutSplitRhsOrder) ? (((a3 + a2) + a1) + a0) : fxy2;
          imatra = static_cast<real>(static_cast<double>(imatra + fxy2_eff) + static_cast<double>(acold) * rdtim);
#else
          imatra = static_cast<real>(static_cast<double>(imatra + fxy2) + static_cast<double>(acold) * rdtim);
#endif
          imatda = static_cast<real>(static_cast<double>(imatda + fxy1) + rdtim);
        } else {
          imatra = imatra + fxy2;
          imatda = imatda + fxy1;
        }
      }

      const int32_t iidm = (fulcir || id > 0) ? (id_prev + 1) : 0;
      const int32_t iidp = (fulcir || id < mdc - 1) ? (id_next + 1) : 0;
      const real c1 = (iidm != 0) ? cad_prev : cad_cur;
      const real c2 = cad_cur;
      const real c3 = (iidp != 0) ? (cadzero ? real(0) : ca_is * (esin[id_next] * cx_is - ecos[id_next] * cy_is)) : cad_cur;
      cad_prev = cad_cur;
      cad_cur = c3;

      const bool bin_cur = sector_mask_bit(id, mask_lo, mask_hi, cgo11, ecos, esin, rdx0, rdx1, rdy0, rdy1);
      if (bin_cur) {
        bool bin1 = false, bin3 = false;
        real a1 = real(0), a3 = real(0);
        if (iidm != 0) {
          bin1 = sector_mask_bit(id_prev, mask_lo, mask_hi, cgo11, ecos, esin, rdx0, rdx1, rdy0, rdy1);
          if (!bin1) {
            a1 = own_c(id_prev, is);
            if constexpr (Lane::kTrace) {
              lane.trace_access("AC2.own.off_sector_bnd", "AC2[k]", reinterpret_cast<uintptr_t>(&own_c(id_prev, is)), kown, true, false);
            }
          }
        }
        if (iidp != 0) {
          bin3 = sector_mask_bit(id_next, mask_lo, mask_hi, cgo11, ecos, esin, rdx0, rdx1, rdy0, rdy1);
          if (!bin3) {
            a3 = own_c(id_next, is);
            if constexpr (Lane::kTrace) {
              lane.trace_access("AC2.own.off_sector_bnd", "AC2[k]", reinterpret_cast<uintptr_t>(&own_c(id_next, is)), kown, true, false);
            }
          }
        }
        real pcd1, pcd2, pcd3;
        if (c1 > real(1.e-8) && c2 > real(1.e-8)) {
          pcd1 = pn2 * c1;
          pcd2 = pn1 * c2;
        } else if (c1 < real(-1.e-8) && c2 < real(-1.e-8)) {
          pcd1 = pn1 * c1;
          pcd2 = pn2 * c2;
        } else {
          pcd1 = pnh * c1;
          pcd2 = pnh * c2;
        }
        real rhs12 = real(0), diag12;
        if (iidm == 0 && c2 < real(0)) {
          ++ev_cnt[3];
          const uint64_t od = pack_first_diag(srank, kPhaseAction, kTCntStrsdLowOut, is * mdc + id);
          if (od < ev_diag) ev_diag = od;
          diag12 = -pcd1 - pcd2;
        } else {
          diag12 = -pcd2;
          if (bin1) imatla = imatla - pcd1;
          else rhs12 = pcd1 * a1;
        }
        if (c2 > real(1.e-8) && c3 > real(1.e-8)) {
          pcd2 = pn2 * c2;
          pcd3 = pn1 * c3;
        } else if (c2 < real(-1.e-8) && c3 < real(-1.e-8)) {
          pcd2 = pn1 * c2;
          pcd3 = pn2 * c3;
        } else {
          pcd2 = pnh * c2;
          pcd3 = pnh * c3;
        }
        real rhs23 = real(0), diag23;
        if (iidp == 0 && c2 > real(0)) {
          ++ev_cnt[4];
          const uint64_t od = pack_first_diag(srank, kPhaseAction, kTCntStrsdUpOut, is * mdc + id);
          if (od < ev_diag) ev_diag = od;
          diag23 = pcd2 + pcd3;
        } else {
          diag23 = pcd2;
          if (bin3) imatua = imatua + pcd3;
          else rhs23 = -pcd3 * a3;
        }
        imatda = imatda + diag12 + diag23;
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
        if (mutant == kMutSplitRhsOrder && (sordup || nstatc == 0)) {
          // Pure RHS-associativity mutant (ZERO added constant/coefficient; identical in exact real
          // arithmetic, differs purely by IEEE-754 FP32 rounding order of the 6 RHS addends).
          imatra = (((rhs12 + rhs23) + rhs_t3) + (rhs_t2 + rhs_t1)) + rhs_t0;
        } else {
          imatra = imatra + rhs12 + rhs23;
        }
#else
        imatra = imatra + rhs12 + rhs23;
#endif
      } else if (!fulcir) {
        // SOLPRE off-sector identity row
        imatla = real(0);
        imatda = real(1);
        imatua = real(0);
        imatra = own_c(id, is);
        if constexpr (Lane::kTrace) {
          lane.trace_access("AC2.own.off_sector_bnd", "AC2[k]", reinterpret_cast<uintptr_t>(&own_c(id, is)), kown, true, false);
        }
      }

      // On-the-fly Thomas forward elimination (`imatla` never touches SMEM or DRAM!)
      if (dk > 0) {
        if constexpr (FpProfile::is_prod) {
          const real temp = imatla * da_prev;
          imatda = imatda - temp * ua_prev;
          imatra = imatra - temp * ra_prev;
        } else {
          bool pg = false;
          const real piv = t_pivot(da_prev, &pg);
          if (pg) {
            ++piv_cnt;
            if (id_prev < min_piv_id) min_piv_id = id_prev;
          }
          const real temp = imatla / piv;
          imatda = imatda - temp * ua_prev;
          imatra = imatra - temp * ra_prev;
        }
      }
      if constexpr (FpProfile::is_prod) {
        bool pg = false;
        const real piv = t_pivot(imatda, &pg);
        if (pg) {
          ++piv_cnt;
          if (id < min_piv_id) min_piv_id = id;
        }
        const real inv_d = real(1) / piv;
        da_prev = inv_d;
        ua_prev = imatua;
        ra_prev = imatra;
        if (dk + 1 < ndir) {
          const int32_t soff = dk * msc + is;
          s_ua[soff] = imatua * inv_d;
          s_ra[soff] = imatra * inv_d;
        }
      } else {
        da_prev = imatda;
        ua_prev = imatua;
        ra_prev = imatra;
        if (dk + 1 < ndir) {
          const int32_t soff = dk * msc + is;
          s_da[soff] = imatda;
          s_ua[soff] = imatua;
          s_ra[soff] = imatra;
          if constexpr (Lane::kTrace) {
            if (is == 0 && dk == 0)
              lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(ws.smem_tile), -1, false, true);
          }
        }
      }
      id = id_next;
    }

    // Back-substitution in SMEM (`s_ra` holds solved x[dk]), followed by fused RESCALE + single AC2 write
    if constexpr (Lane::kTrace) {
      if (is == 0) lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(ws.smem_tile), -1, true, false);
    }
    real x;
    if constexpr (FpProfile::is_prod) {
      x = ra_prev * da_prev;
    } else {
      bool pg = false;
      const real temp = t_pivot(da_prev, &pg);
      if (pg) {
        ++piv_cnt;
        if (idN < min_piv_id) min_piv_id = idN;
      }
      x = ra_prev / temp;
    }
    s_ra[(ndir - 1) * msc + is] = x;
    uint32_t neg_cnt = 0u;
    int32_t min_neg_id = mdc;
    if (x < real(0)) {
      neg_cnt = 1u;
      min_neg_id = idN;
    }
    {
      int32_t idk = idN;
      for (int32_t dk = ndir - 2; dk >= 0; --dk) {
        idk = (idk > 0) ? (idk - 1) : (mdc - 1);
        const int32_t soff = dk * msc + is;
        if constexpr (FpProfile::is_prod) {
          x = s_ra[soff] - s_ua[soff] * x;
        } else {
          bool pg = false;
          const real temp = t_pivot(s_da[soff], &pg);
          if (pg) {
            ++piv_cnt;
            if (idk < min_piv_id) min_piv_id = idk;
          }
          x = (s_ra[soff] - s_ua[soff] * x) / temp;
        }
        s_ra[soff] = x;
        if (x < real(0)) {
          ++neg_cnt;
          if (idk < min_neg_id) min_neg_id = idk;
        }
      }
    }

    if (piv_cnt != 0u) {
      ev_cnt[0] += piv_cnt;
      const uint64_t pd = pack_first_diag(srank, kPhaseSolve, kTCntPivotGuard, is * mdc + min_piv_id);
      if (pd < ev_diag) ev_diag = pd;
    }

    bool skip_rescale = false;
    if constexpr (!SplitB) skip_rescale = (ldg_ro(&p.stop_after) == kPhSolve);
    if (neg_cnt == 0u || skip_rescale) {
      int32_t wid = id0;
      for (int32_t dk = 0; dk < ndir; ++dk) {
        own(wid, is) = s_ra[dk * msc + is];
        if constexpr (Lane::kTrace) {
          lane.trace_access("AC2.own.sector", "AC2[k]", reinterpret_cast<uintptr_t>(&own(wid, is)), kown, false, true);
        }
        if (++wid == mdc) wid = 0;
      }
    } else {
      ev_cnt[1] += neg_cnt;
      ev_cnt[2] += 1u;
      const uint64_t nd = pack_first_diag(srank, kPhaseRescale, kTCntNegBins, is * mdc + min_neg_id);
      if (nd < ev_diag) ev_diag = nd;
      real atot = real(0), atotp = real(0);
      for (int32_t dk = 0; dk < ndir; ++dk) {
        const real a = s_ra[dk * msc + is];
        atot = atot + a;
        if (a >= real(0)) atotp = atotp + a;
      }
      if (atotp < real(1.e-15)) atotp = real(1.e-15);
      const real factor = atot / atotp;
      int32_t wid = id0;
      for (int32_t dk = 0; dk < ndir; ++dk) {
        real a = s_ra[dk * msc + is];
        if (a < real(0)) a = real(0);
        if (factor >= real(0)) a = factor * a;
        own(wid, is) = a;
        if constexpr (Lane::kTrace) {
          lane.trace_access("AC2.own.sector", "AC2[k]", reinterpret_cast<uintptr_t>(&own(wid, is)), kown, false, true);
        }
        if (++wid == mdc) wid = 0;
      }
    }
  }

  if (lead) lane.count_add_u64(cs.counters, kTCntSolved, 1ull);
  static constexpr int32_t kEvIds[5] = {kTCntPivotGuard, kTCntNegBins, kTCntRescaledRows, kTCntStrsdLowOut, kTCntStrsdUpOut};
  lane.flush_counts_and_diag(cs.counters, kEvIds, ev_cnt, &cs.first_diag_packed, ev_diag, kNoDiagPacked);
}

// Sector-compact SMEM transport engine for BlockLane (NoSpill, stop_after == kPhAll).
// When SplitB == true (ADR-0006 §2 non-predictor sweeps), SPREDT & SINTGRL are compiled out entirely!
template <class LayoutPolicy, class FpProfile, bool SplitB, class Lane>
SWG_FN void run_smem_block(const TViews& v, const TTaskGeom& g, const TTaskState& st, CaseState& cs, const TParams& p, int32_t slot, int64_t g_pt_off,
                           int64_t kown, real* base, BinView<real, LayoutPolicy> own, real* cols, PointWorkspace<LayoutPolicy>& ws, Lane& lane) {
  using TCBins = BinView<const real, LayoutPolicy>;
  const TCBins own_c{own.p, v.mdc, v.msc};
  const int32_t mdc = v.mdc, msc = v.msc, nb = v.nbins;
  const int64_t np = v.npoint;
  const int32_t idcmin = ldg_ro(&st.idcmin);
  const int32_t idcmax = ldg_ro(&st.idcmax);
  const int32_t ndir = idcmax - idcmin + 1;
  const int32_t st_flags = ldg_ro(&st.flags);
  const bool sordup = (st_flags & kTSordup) != 0;
  const bool cadzero = (st_flags & kTCadZero) != 0;
  const int32_t fulcir = ldg_ro(&p.fulcir);
  const int32_t nstatc = ldg_ro(&p.nstatc);
  const int32_t srank = ldg_ro(&g.rank);
  const real rdx0 = ldg_ro(&g.rdx[0]), rdx1 = ldg_ro(&g.rdx[1]);
  const real rdy0 = ldg_ro(&g.rdy[0]), rdy1 = ldg_ro(&g.rdy[1]);
  const uint64_t mask_lo = ldg_ro(&st.sector_mask_lo);
  const uint64_t mask_hi = ldg_ro(&st.sector_mask_hi);
  const real* const cgo_g = v.cgo + g_pt_off;
  const real* const cg1 = cgo_g + kown * msc;
  const real cgo11 = cg1[0];
  const real* const ecos = v.ecos;
  const real* const esin = v.esin;
  const int64_t k2m = static_cast<int64_t>(ldg_ro(&g.k[1]) - 1);
  const int64_t k3m = static_cast<int64_t>(ldg_ro(&g.k[2]) - 1);
  const int64_t k4m = static_cast<int64_t>(ldg_ro(&g.k[3]) - 1);
  const int64_t k5m = static_cast<int64_t>(ldg_ro(&g.k[4]) - 1);
  const int64_t k6m = static_cast<int64_t>(ldg_ro(&g.k[5]) - 1);
  const int64_t k7m = static_cast<int64_t>(ldg_ro(&g.k[6]) - 1);
  const TCBins u2{base + k2m * nb, mdc, msc};
  const TCBins u3{base + k3m * nb, mdc, msc};
  const TCBins u6{base + k6m * nb, mdc, msc};
  const TCBins u7{base + k7m * nb, mdc, msc};
  const bool lead = lane.leader();

  const int32_t tile_stride = ws.smem_ndir * msc;
  real* const s_ra = ws.smem_tile;
  real* const s_da = s_ra + tile_stride;
  real* const s_la = s_da + tile_stride;
  real* const s_ua = s_la + tile_stride;
  real* const s_ca = s_ua + tile_stride;
  real* const s_cx = s_ca + msc;
  real* const s_cy = s_cx + msc;

  // Phase 0: SPROSD into SMEM s_ca/s_cx/s_cy using exact depth-epoch precomputed cloc & cgo/cloc (0 divs!)
  {
    const real* const cl_g = v.cloc + g_pt_off;
    const real* const ca_g = v.cgo_div_cloc + g_pt_off;
    lane.for_bins(msc, [=](int32_t is) {
      if (cadzero) {
        s_ca[is] = real(0);
        s_cx[is] = real(0);
        s_cy[is] = real(0);
        return;
      }
      const real cloc2 = cl_g[k2m * msc + is];
      const real cloc3 = cl_g[k3m * msc + is];
      const real cloc4 = cl_g[k4m * msc + is];
      const real cloc5 = cl_g[k5m * msc + is];
      s_cx[is] = real(0.5) * rdx0 * (cloc5 - cloc2) + real(0.5) * rdx1 * (cloc4 - cloc3);
      s_cy[is] = real(0.5) * rdy0 * (cloc5 - cloc2) + real(0.5) * rdy1 * (cloc4 - cloc3);
      s_ca[is] = ca_g[kown * msc + is];
    });
  }

  if constexpr (!SplitB) {
    const int32_t stop_after = ldg_ro(&p.stop_after);
    // Phase 1: SPREDT (iter 1 only)
    if (ldg_ro(&cs.predictor)) {
      run_pred_smem_block<LayoutPolicy>(mdc, msc, idcmin, ndir, srank, rdx0, rdx1, rdy0, rdy1, mask_lo, mask_hi, cg1, cgo11, ecos, esin, u2, u3, own,
                                        cs, lane);
    }
    if (stop_after == kPhPred) {
      lane.barrier();
      return;
    }

    // Phase 2: SINTGRL (4x-unrolled exact-order per-freq scan + 3-lane parallel warp fold)
    {
      const real* const sigpow1 = v.sigpow;
      const real* const sigpow2 = v.sigpow + msc;
      const real* const sigpow3 = v.sigpow + 2 * msc;
      const real* const sh2 = (v.sinh2 + g_pt_off) + kown * msc;
      const real frintf_x_ddir = ldg_ro(&p.frintf_x_ddir);
      real* const s_etot = s_ra;
      real* const s_ub2 = s_ra + msc;
      real* const s_ab2 = s_ra + 2 * msc;
      lane.for_bins(msc, [=](int32_t is) {
        real fsum = real(0);
        int32_t id = 0;
        for (; id + 3 < mdc; id += 4) {
          const real v0 = own_c(id, is);
          const real v1 = own_c(id + 1, is);
          const real v2 = own_c(id + 2, is);
          const real v3 = own_c(id + 3, is);
          fsum = (((fsum + v0) + v1) + v2) + v3;
        }
        for (; id < mdc; ++id) fsum = fsum + own_c(id, is);
        const real et_i = fsum * sigpow2[is] * frintf_x_ddir;
        const real actot_dsig = fsum * sigpow1[is] * frintf_x_ddir;
        const real sh2_i = sh2[is];
        s_etot[is] = et_i;
        if constexpr (FpProfile::is_prod) {
          const real inv_sh2 = real(1) / sh2_i;
          s_ub2[is] = actot_dsig * sigpow3[is] * inv_sh2;
          s_ab2[is] = et_i * inv_sh2;
        } else {
          s_ub2[is] = actot_dsig * sigpow3[is] / sh2_i;
          s_ab2[is] = et_i / sh2_i;
        }
      });
      lane.barrier();  // completes Phase 0 (s_ca/s_cx/s_cy) AND SINTGRL terms
      fold_sintgrl_warp(msc, np, kown, srank, p, s_etot, s_ub2, s_ab2, cols, cs, lane);
      lane.barrier();  // warp fold done reading s_ra[0..3*msc-1] before Phase 3 writes s_ra
    }
    if (stop_after == kPhIntgrl) return;
  } else {
    (void)cols;
    lane.barrier();  // completes Phase 0 (s_ca/s_cx/s_cy) before Phase 3 reads them
  }

  // Phase 3: sector-only ACTION + SOLPRE into SMEM s_ra/s_da/s_la/s_ua[dk * msc + is]
  const int32_t id0 = t_wrap(idcmin, mdc) - 1;
  const int32_t idN = t_wrap(idcmax, mdc) - 1;
  uint32_t ev_cnt[5] = {0u, 0u, 0u, 0u, 0u};
  uint64_t ev_diag = kNoDiagPacked;
  {
    const real* const cg2 = cgo_g + k2m * msc;
    const real* const cg3 = cgo_g + k3m * msc;
    const real* const cg6 = cgo_g + k6m * msc;
    const real* const cg7 = cgo_g + k7m * msc;
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
    const int32_t mutant = ldg_ro(&p.mutant);
#endif
    const real pnh = ldg_ro(&p.pnh);
    const real pn1 = ldg_ro(&p.pn1);
    const real pn2 = ldg_ro(&p.pn2);

    if constexpr (Lane::kTrace) {
      if constexpr (SplitB) {
        lane.trace_branch(sordup ? "split_b.sordup_nonpred" : "split_b.bsbt_nonpred");
      }
      lane.trace_phase(kPhaseAction);
      lane.trace_access(sordup ? "CGO.stencil1_7" : "CGO.stencil1_3", sordup ? "CGO[g,k1..k7]" : "CGO[g,k1..k3]",
                        reinterpret_cast<uintptr_t>(cgo_g + kown * msc), kown, true, false);
      lane.trace_access("ECOS_ESIN", "SPCDIR", reinterpret_cast<uintptr_t>(ecos), -1, true, false);
      if (!cadzero) {
        lane.trace_access("CLOC.stencil2_5", "CLOC[g,k2..k5]", reinterpret_cast<uintptr_t>(v.cloc + g_pt_off + k2m * msc), k2m, true, false);
        lane.trace_access("CGO_DIV_CLOC.stencil1", "CGO_DIV_CLOC[g,k1]",
                          reinterpret_cast<uintptr_t>(v.cgo_div_cloc + g_pt_off + kown * msc), kown, true, false);
      }
    }

    auto eval_bin = [&](int32_t dk, int32_t is, int32_t id, real cg1_is, real cg2_is, real cg3_is, real cg6_is, real cg7_is, real ca_is, real cx_is,
                        real cy_is) {
      const real ec = ecos[id], es = esin[id];
      real imatra = real(0), imatda = real(0), imatla = real(0), imatua = real(0);

      const real cax1 = cg1_is * ec, cay1 = cg1_is * es;
      const real cax2 = cg2_is * ec, cay2 = cg2_is * es;
      const real cax3 = cg3_is * ec, cay3 = cg3_is * es;
      real fxy1, fxy2;
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
      real rhs_t0 = real(0), rhs_t1 = real(0), rhs_t2 = real(0), rhs_t3 = real(0);
#endif
      if (sordup) {
        const real cax6 = cg6_is * ec, cay6 = cg6_is * es;
        const real cax7 = cg7_is * ec, cay7 = cg7_is * es;
        const real xmu1 = rdx0 * cax1 + rdy0 * cay1, ymu1 = rdx1 * cax1 + rdy1 * cay1;
        const real xmu2 = rdx0 * cax2 + rdy0 * cay2;
        const real ymu3 = rdx1 * cax3 + rdy1 * cay3;
        const real xmu6 = rdx0 * cax6 + rdy0 * cay6;
        const real ymu7 = rdx1 * cax7 + rdy1 * cay7;
        if constexpr (Lane::kTrace) {
          lane.trace_access("AC2.upwind2", "AC2[k2]", reinterpret_cast<uintptr_t>(&u2(id, is)), k2m, true, false);
          lane.trace_access("AC2.upwind3", "AC2[k3]", reinterpret_cast<uintptr_t>(&u3(id, is)), k3m, true, false);
          lane.trace_access("AC2.upwind6", "AC2[k6]", reinterpret_cast<uintptr_t>(&u6(id, is)), k6m, true, false);
          lane.trace_access("AC2.upwind7", "AC2[k7]", reinterpret_cast<uintptr_t>(&u7(id, is)), k7m, true, false);
        }
        if (ymu1 > xmu1) {
          fxy1 = real(1.5) * xmu1 + real(1.5) * ymu1;
          const real t2 = u2(id, is) * real(2.0) * xmu2;
          const real t6 = -(u6(id, is) * real(0.5) * xmu6);
          const real t3 = u3(id, is) * real(2.0) * ymu3;
          const real t7 = -(u7(id, is) * real(0.5) * ymu7);
          fxy2 = ((t2 + t6) + t3) + t7;
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
          rhs_t0 = t2; rhs_t1 = t6; rhs_t2 = t3; rhs_t3 = t7;
#endif
        } else {
          fxy1 = real(1.5) * ymu1 + real(1.5) * xmu1;
          const real t3 = u3(id, is) * real(2.0) * ymu3;
          const real t7 = -(u7(id, is) * real(0.5) * ymu7);
          const real t2 = u2(id, is) * real(2.0) * xmu2;
          const real t6 = -(u6(id, is) * real(0.5) * xmu6);
          fxy2 = ((t3 + t7) + t2) + t6;
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
          rhs_t0 = t3; rhs_t1 = t7; rhs_t2 = t2; rhs_t3 = t6;
#endif
        }
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
        if (mutant == kMutBsbtCoef) fxy1 = fxy1 * real(1.0000002384185791);
#endif
        imatra = imatra + fxy2;
        imatda = imatda + fxy1;
      } else {
        if constexpr (Lane::kTrace) {
          lane.trace_access("AC2.upwind2", "AC2[k2]", reinterpret_cast<uintptr_t>(&u2(id, is)), k2m, true, false);
          lane.trace_access("AC2.upwind3", "AC2[k3]", reinterpret_cast<uintptr_t>(&u3(id, is)), k3m, true, false);
        }
        fxy1 = (rdx0 + rdx1) * cax1 + (rdy0 + rdy1) * cay1;
        const real a0 = rdx0 * cax2 * u2(id, is);
        const real a1 = rdx1 * cax3 * u3(id, is);
        const real a2 = rdy0 * cay2 * u2(id, is);
        const real a3 = rdy1 * cay3 * u3(id, is);
        fxy2 = ((a0 + a1) + a2) + a3;
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
        rhs_t0 = a0; rhs_t1 = a1; rhs_t2 = a2; rhs_t3 = a3;
        if (mutant == kMutBsbtCoef) fxy1 = fxy1 * real(1.0000002384185791);
#endif
        if (nstatc == 1) {
          const double rdtim = ldg_ro(&p.rdtim);
          const TCBins old1{v.ac1 + (static_cast<int64_t>(slot) * np + kown) * nb, mdc, msc};
          const real acold = old1(id, is);
          if constexpr (Lane::kTrace) {
            lane.trace_access("AC1.own.sector", "AC1[k]", reinterpret_cast<uintptr_t>(&old1(id, is)), kown, true, false);
          }
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
          const real fxy2_eff = (mutant == kMutSplitRhsOrder) ? (((a3 + a2) + a1) + a0) : fxy2;
          imatra = static_cast<real>(static_cast<double>(imatra + fxy2_eff) + static_cast<double>(acold) * rdtim);
#else
          imatra = static_cast<real>(static_cast<double>(imatra + fxy2) + static_cast<double>(acold) * rdtim);
#endif
          imatda = static_cast<real>(static_cast<double>(imatda + fxy1) + rdtim);
        } else {
          imatra = imatra + fxy2;
          imatda = imatda + fxy1;
        }
      }

      const bool bin_cur = sector_mask_bit(id, mask_lo, mask_hi, cgo11, ecos, esin, rdx0, rdx1, rdy0, rdy1);
      if (bin_cur) {
        const real c2 = cadzero ? real(0) : ca_is * (es * cx_is - ec * cy_is);
        int32_t iidm, iidp;
        real c1, c3, a1 = real(0), a3 = real(0);
        bool bin1 = false, bin3 = false;
        if (fulcir || id > 0) {
          iidm = id > 0 ? id : mdc;
          c1 = cadzero ? real(0) : ca_is * (esin[iidm - 1] * cx_is - ecos[iidm - 1] * cy_is);
          bin1 = sector_mask_bit(iidm - 1, mask_lo, mask_hi, cgo11, ecos, esin, rdx0, rdx1, rdy0, rdy1);
          if (!bin1) {
            a1 = own_c(iidm - 1, is);
            if constexpr (Lane::kTrace) {
              lane.trace_access("AC2.own.off_sector_bnd", "AC2[k]", reinterpret_cast<uintptr_t>(&own_c(iidm - 1, is)), kown, true, false);
            }
          }
        } else {
          iidm = 0;
          c1 = c2;
        }
        if (fulcir || id < mdc - 1) {
          iidp = id < mdc - 1 ? id + 2 : 1;
          c3 = cadzero ? real(0) : ca_is * (esin[iidp - 1] * cx_is - ecos[iidp - 1] * cy_is);
          bin3 = sector_mask_bit(iidp - 1, mask_lo, mask_hi, cgo11, ecos, esin, rdx0, rdx1, rdy0, rdy1);
          if (!bin3) {
            a3 = own_c(iidp - 1, is);
            if constexpr (Lane::kTrace) {
              lane.trace_access("AC2.own.off_sector_bnd", "AC2[k]", reinterpret_cast<uintptr_t>(&own_c(iidp - 1, is)), kown, true, false);
            }
          }
        } else {
          iidp = 0;
          c3 = c2;
        }
        real pcd1, pcd2, pcd3;
        if (c1 > real(1.e-8) && c2 > real(1.e-8)) {
          pcd1 = pn2 * c1;
          pcd2 = pn1 * c2;
        } else if (c1 < real(-1.e-8) && c2 < real(-1.e-8)) {
          pcd1 = pn1 * c1;
          pcd2 = pn2 * c2;
        } else {
          pcd1 = pnh * c1;
          pcd2 = pnh * c2;
        }
        real rhs12 = real(0), diag12;
        if (iidm == 0 && c2 < real(0)) {
          ++ev_cnt[3];
          const uint64_t od = pack_first_diag(srank, kPhaseAction, kTCntStrsdLowOut, is * mdc + id);
          if (od < ev_diag) ev_diag = od;
          diag12 = -pcd1 - pcd2;
        } else {
          diag12 = -pcd2;
          if (bin1) imatla = imatla - pcd1;
          else rhs12 = pcd1 * a1;
        }
        if (c2 > real(1.e-8) && c3 > real(1.e-8)) {
          pcd2 = pn2 * c2;
          pcd3 = pn1 * c3;
        } else if (c2 < real(-1.e-8) && c3 < real(-1.e-8)) {
          pcd2 = pn1 * c2;
          pcd3 = pn2 * c3;
        } else {
          pcd2 = pnh * c2;
          pcd3 = pnh * c3;
        }
        real rhs23 = real(0), diag23;
        if (iidp == 0 && c2 > real(0)) {
          ++ev_cnt[4];
          const uint64_t od = pack_first_diag(srank, kPhaseAction, kTCntStrsdUpOut, is * mdc + id);
          if (od < ev_diag) ev_diag = od;
          diag23 = pcd2 + pcd3;
        } else {
          diag23 = pcd2;
          if (bin3) imatua = imatua + pcd3;
          else rhs23 = -pcd3 * a3;
        }
        imatda = imatda + diag12 + diag23;
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
        if (mutant == kMutSplitRhsOrder && (sordup || nstatc == 0)) {
          // Pure RHS-associativity mutant (ZERO added constant/coefficient; identical in exact real
          // arithmetic, differs purely by IEEE-754 FP32 rounding order of the 6 RHS addends).
          imatra = (((rhs12 + rhs23) + rhs_t3) + (rhs_t2 + rhs_t1)) + rhs_t0;
        } else {
          imatra = imatra + rhs12 + rhs23;
        }
#else
        imatra = imatra + rhs12 + rhs23;
#endif
      } else if (!fulcir) {
        imatla = real(0);
        imatda = real(1);
        imatua = real(0);
        imatra = own_c(id, is);
        if constexpr (Lane::kTrace) {
          lane.trace_access("AC2.own.off_sector_bnd", "AC2[k]", reinterpret_cast<uintptr_t>(&own_c(id, is)), kown, true, false);
        }
      }

      const int32_t soff = dk * msc + is;
      s_ra[soff] = imatra;
      s_da[soff] = imatda;
      s_la[soff] = imatla;
      s_ua[soff] = imatua;
      if constexpr (Lane::kTrace) {
        lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[soff]), -1, false, true);
        lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_da[soff]), -1, false, true);
        lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_la[soff]), -1, false, true);
        lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ua[soff]), -1, false, true);
      }
    };

#if defined(__CUDA_ARCH__)
    if constexpr (LayoutPolicy::is_freq_fast) {
      // Zero-division warp-direct mapping: each warp handles a strided subset of dk across all msc
      // frequencies (100% coalesced, cg1..7 & s_ca/s_cx/s_cy loaded once per thread, 0 sb/msc divides!)
      const int32_t ws_l = warpSize;
      const int32_t wid = static_cast<int32_t>(threadIdx.x) / ws_l;
      const int32_t wlane = static_cast<int32_t>(threadIdx.x) % ws_l;
      const int32_t nwarps = static_cast<int32_t>(blockDim.x) / ws_l;
      for (int32_t is = wlane; is < msc; is += ws_l) {
        const real cg1_is = cg1[is], cg2_is = cg2[is], cg3_is = cg3[is];
        const real cg6_is = sordup ? cg6[is] : real(0);
        const real cg7_is = sordup ? cg7[is] : real(0);
        const real ca_is = s_ca[is], cx_is = s_cx[is], cy_is = s_cy[is];
        for (int32_t dk = wid; dk < ndir; dk += nwarps) {
          int32_t id = id0 + dk;
          if (id >= mdc) id -= mdc;
          eval_bin(dk, is, id, cg1_is, cg2_is, cg3_is, cg6_is, cg7_is, ca_is, cx_is, cy_is);
        }
      }
    } else
#endif
    {
      const int32_t sec_bins = ndir * msc;
      lane.for_bins(sec_bins, [&](int32_t sb) {
        int32_t dk, is;
        if constexpr (LayoutPolicy::is_freq_fast) {
          dk = sb / msc;
          is = sb - dk * msc;
        } else {
          is = sb / ndir;
          dk = sb - is * ndir;
        }
        int32_t id = id0 + dk;
        if (id >= mdc) id -= mdc;
        eval_bin(dk, is, id, cg1[is], cg2[is], cg3[is], sordup ? cg6[is] : real(0), sordup ? cg7[is] : real(0), s_ca[is], s_cx[is], s_cy[is]);
      });
    }
    lane.barrier();
  }

  if constexpr (!SplitB) {
    const int32_t stop_after_p3 = ldg_ro(&p.stop_after);
    if (stop_after_p3 == kPhAction || stop_after_p3 == kPhSolpre) {
      if (lead) lane.count_add_u64(cs.counters, kTCntSolved, 1ull);
      static constexpr int32_t kEvIds[5] = {kTCntPivotGuard, kTCntNegBins, kTCntRescaledRows, kTCntStrsdLowOut, kTCntStrsdUpOut};
      lane.flush_counts_and_diag(cs.counters, kEvIds, ev_cnt, &cs.first_diag_packed, ev_diag, kNoDiagPacked);
      return;
    }
  }

  // Phase 4: SMEM Thomas SOLMAT + fused RESCALE + single coalesced global AC2 write
  if constexpr (Lane::kTrace) {
    lane.trace_phase(kPhaseSolve);
  }
  const bool skip_rescale_blk = (!SplitB) && (ldg_ro(&p.stop_after) == kPhSolve);
  lane.for_bins(msc, [&](int32_t is) {
    uint32_t piv_cnt = 0u;
    int32_t min_piv_id = mdc;
    if constexpr (FpProfile::is_prod) {
      bool pg0 = false;
      if constexpr (Lane::kTrace) {
        lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_da[is]), -1, true, false);
      }
      real inv_prev = real(1) / t_pivot(s_da[is], &pg0);
      if (pg0) {
        ++piv_cnt;
        min_piv_id = id0;
      }
      s_da[is] = inv_prev;
      if constexpr (Lane::kTrace) {
        lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_da[is]), -1, false, true);
      }
      int32_t idk = id0;
      for (int32_t dk = 1; dk < ndir; ++dk) {
        if (++idk == mdc) idk = 0;
        const int32_t off = dk * msc + is;
        const int32_t prev = (dk - 1) * msc + is;
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_la[off]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_da[off]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ua[prev]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[off]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[prev]), -1, true, false);
        }
        const real temp = s_la[off] * inv_prev;
        const real dnew = s_da[off] - temp * s_ua[prev];
        s_ra[off] = s_ra[off] - temp * s_ra[prev];
        bool pg = false;
        inv_prev = real(1) / t_pivot(dnew, &pg);
        if (pg) {
          ++piv_cnt;
          if (idk < min_piv_id) min_piv_id = idk;
        }
        s_da[off] = inv_prev;
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[off]), -1, false, true);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_da[off]), -1, false, true);
        }
      }
      if constexpr (Lane::kTrace) {
        lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[(ndir - 1) * msc + is]), -1, true, false);
        lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_da[(ndir - 1) * msc + is]), -1, true, false);
      }
      real x = s_ra[(ndir - 1) * msc + is] * s_da[(ndir - 1) * msc + is];
      s_ra[(ndir - 1) * msc + is] = x;
      if constexpr (Lane::kTrace) {
        lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[(ndir - 1) * msc + is]), -1, false, true);
      }
      uint32_t neg_cnt = (x < real(0)) ? 1u : 0u;
      int32_t min_neg_id = (x < real(0)) ? idN : mdc;
      idk = idN;
      for (int32_t dk = ndir - 2; dk >= 0; --dk) {
        idk = (idk > 0) ? (idk - 1) : (mdc - 1);
        const int32_t off = dk * msc + is;
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[off]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ua[off]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_da[off]), -1, true, false);
        }
        x = (s_ra[off] - s_ua[off] * x) * s_da[off];
        s_ra[off] = x;
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[off]), -1, false, true);
        }
        if (x < real(0)) {
          ++neg_cnt;
          if (idk < min_neg_id) min_neg_id = idk;
        }
      }
      if (piv_cnt != 0u) {
        ev_cnt[0] += piv_cnt;
        const uint64_t pd = pack_first_diag(srank, kPhaseSolve, kTCntPivotGuard, is * mdc + min_piv_id);
        if (pd < ev_diag) ev_diag = pd;
      }
      if (neg_cnt == 0u || skip_rescale_blk) {
        if constexpr (Lane::kTrace) lane.trace_phase(kPhaseRescale);
        int32_t wid = id0;
        for (int32_t dk = 0; dk < ndir; ++dk) {
          if constexpr (Lane::kTrace) {
            lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[dk * msc + is]), -1, true, false);
          }
          own(wid, is) = s_ra[dk * msc + is];
          if constexpr (Lane::kTrace) {
            lane.trace_access("AC2.own.sector", "AC2[k]", reinterpret_cast<uintptr_t>(&own(wid, is)), kown, false, true);
          }
          if (++wid == mdc) wid = 0;
        }
        if constexpr (Lane::kTrace) lane.trace_phase(kPhaseSolve);
      } else {
        if constexpr (Lane::kTrace) lane.trace_phase(kPhaseRescale);
        ev_cnt[1] += neg_cnt;
        ev_cnt[2] += 1u;
        const uint64_t nd = pack_first_diag(srank, kPhaseRescale, kTCntNegBins, is * mdc + min_neg_id);
        if (nd < ev_diag) ev_diag = nd;
        real atot = real(0), atotp = real(0);
        for (int32_t dk = 0; dk < ndir; ++dk) {
          if constexpr (Lane::kTrace) {
            lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[dk * msc + is]), -1, true, false);
          }
          const real a = s_ra[dk * msc + is];
          atot = atot + a;
          if (a >= real(0)) atotp = atotp + a;
        }
        if (atotp < real(1.e-15)) atotp = real(1.e-15);
        const real factor = atot / atotp;
        int32_t wid = id0;
        for (int32_t dk = 0; dk < ndir; ++dk) {
          if constexpr (Lane::kTrace) {
            lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[dk * msc + is]), -1, true, false);
          }
          real a = s_ra[dk * msc + is];
          if (a < real(0)) a = real(0);
          if (factor >= real(0)) a = factor * a;
          own(wid, is) = a;
          if constexpr (Lane::kTrace) {
            lane.trace_access("AC2.own.sector", "AC2[k]", reinterpret_cast<uintptr_t>(&own(wid, is)), kown, false, true);
          }
          if (++wid == mdc) wid = 0;
        }
        if constexpr (Lane::kTrace) lane.trace_phase(kPhaseSolve);
      }
    } else {
      int32_t idm1 = id0;
      for (int32_t dk = 1; dk < ndir; ++dk) {
        const int32_t off = dk * msc + is;
        const int32_t prev = (dk - 1) * msc + is;
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_la[off]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_da[prev]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_da[off]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ua[prev]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[off]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[prev]), -1, true, false);
        }
        bool pg = false;
        const real temp = s_la[off] / t_pivot(s_da[prev], &pg);
        if (pg) {
          ++piv_cnt;
          if (idm1 < min_piv_id) min_piv_id = idm1;
        }
        s_da[off] = s_da[off] - temp * s_ua[prev];
        s_ra[off] = s_ra[off] - temp * s_ra[prev];
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_da[off]), -1, false, true);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[off]), -1, false, true);
        }
        if (++idm1 == mdc) idm1 = 0;
      }
      real x;
      {
        const int32_t off = (ndir - 1) * msc + is;
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_da[off]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[off]), -1, true, false);
        }
        bool pg = false;
        const real temp = t_pivot(s_da[off], &pg);
        if (pg) {
          ++piv_cnt;
          if (idN < min_piv_id) min_piv_id = idN;
        }
        x = s_ra[off] / temp;
        s_ra[off] = x;
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[off]), -1, false, true);
        }
      }
      uint32_t neg_cnt = (x < real(0)) ? 1u : 0u;
      int32_t min_neg_id = (x < real(0)) ? idN : mdc;
      int32_t idk = idN;
      for (int32_t dk = ndir - 2; dk >= 0; --dk) {
        idk = (idk > 0) ? (idk - 1) : (mdc - 1);
        const int32_t off = dk * msc + is;
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_da[off]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[off]), -1, true, false);
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ua[off]), -1, true, false);
        }
        bool pg = false;
        const real temp = t_pivot(s_da[off], &pg);
        if (pg) {
          ++piv_cnt;
          if (idk < min_piv_id) min_piv_id = idk;
        }
        x = (s_ra[off] - s_ua[off] * x) / temp;
        s_ra[off] = x;
        if constexpr (Lane::kTrace) {
          lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[off]), -1, false, true);
        }
        if (x < real(0)) {
          ++neg_cnt;
          if (idk < min_neg_id) min_neg_id = idk;
        }
      }
      if (piv_cnt != 0u) {
        ev_cnt[0] += piv_cnt;
        const uint64_t pd = pack_first_diag(srank, kPhaseSolve, kTCntPivotGuard, is * mdc + min_piv_id);
        if (pd < ev_diag) ev_diag = pd;
      }
      if (neg_cnt == 0u || skip_rescale_blk) {
        if constexpr (Lane::kTrace) lane.trace_phase(kPhaseRescale);
        int32_t wid = id0;
        for (int32_t dk = 0; dk < ndir; ++dk) {
          if constexpr (Lane::kTrace) {
            lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[dk * msc + is]), -1, true, false);
          }
          own(wid, is) = s_ra[dk * msc + is];
          if constexpr (Lane::kTrace) {
            lane.trace_access("AC2.own.sector", "AC2[k]", reinterpret_cast<uintptr_t>(&own(wid, is)), kown, false, true);
          }
          if (++wid == mdc) wid = 0;
        }
        if constexpr (Lane::kTrace) lane.trace_phase(kPhaseSolve);
      } else {
        if constexpr (Lane::kTrace) lane.trace_phase(kPhaseRescale);
        ev_cnt[1] += neg_cnt;
        ev_cnt[2] += 1u;
        const uint64_t nd = pack_first_diag(srank, kPhaseRescale, kTCntNegBins, is * mdc + min_neg_id);
        if (nd < ev_diag) ev_diag = nd;
        real atot = real(0), atotp = real(0);
        for (int32_t dk = 0; dk < ndir; ++dk) {
          if constexpr (Lane::kTrace) {
            lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[dk * msc + is]), -1, true, false);
          }
          const real a = s_ra[dk * msc + is];
          atot = atot + a;
          if (a >= real(0)) atotp = atotp + a;
        }
        if (atotp < real(1.e-15)) atotp = real(1.e-15);
        const real factor = atot / atotp;
        int32_t wid = id0;
        for (int32_t dk = 0; dk < ndir; ++dk) {
          if constexpr (Lane::kTrace) {
            lane.trace_access("SMEM.sector_tile", "SMEM.sector_tile", reinterpret_cast<uintptr_t>(&s_ra[dk * msc + is]), -1, true, false);
          }
          real a = s_ra[dk * msc + is];
          if (a < real(0)) a = real(0);
          if (factor >= real(0)) a = factor * a;
          own(wid, is) = a;
          if constexpr (Lane::kTrace) {
            lane.trace_access("AC2.own.sector", "AC2[k]", reinterpret_cast<uintptr_t>(&own(wid, is)), kown, false, true);
          }
          if (++wid == mdc) wid = 0;
        }
        if constexpr (Lane::kTrace) lane.trace_phase(kPhaseSolve);
      }
    }
  });

  if (lead) lane.count_add_u64(cs.counters, kTCntSolved, 1ull);
  static constexpr int32_t kEvIds[5] = {kTCntPivotGuard, kTCntNegBins, kTCntRescaledRows, kTCntStrsdLowOut, kTCntStrsdUpOut};
  lane.flush_counts_and_diag(cs.counters, kEvIds, ev_cnt, &cs.first_diag_packed, ev_diag, kNoDiagPacked);
}

// Global-workspace fallback path (compiled ONLY when SmemOnly == false: SpillPhase, stop_after != kPhAll,
// and huge-sector fallback decks; zero ABI stack frames!).
template <class LayoutPolicy, class FpProfile, class SpillPolicy, class Lane>
SWG_FN void run_global_fallback(const TViews& v, CaseHandle c, TaskHandle th, const TTaskGeom& g, const TTaskState& st, CaseState& cs,
                                const TParams& p, int32_t slot, int64_t g_pt_off, int64_t kown, int32_t st_flags, int32_t stop_after,
                                real* base, BinView<real, LayoutPolicy> own, real* cols, PointWorkspace<LayoutPolicy>& ws, Lane& lane) {
  using TBins = BinView<real, LayoutPolicy>;
  using TCBins = BinView<const real, LayoutPolicy>;
  const TCBins own_c{own.p, v.mdc, v.msc};
  const int32_t nb = v.nbins, mdc = v.mdc, msc = v.msc;
  const int64_t np = v.npoint;
  const bool lead = lane.leader();
  const real* const cgo_g = v.cgo + g_pt_off;
  const real* const cg1 = cgo_g + kown * msc;

  // ---- Phase 0: prep (SWPSEL mask + SPROSD ca/cx/cy) -------------------------------------------
  {
    const real* const kw_g = v.kwave + g_pt_off;
    const real* const kw1 = kw_g + kown * msc;
    const real* const kw2 = kw_g + static_cast<int64_t>(ldg_ro(&g.k[1]) - 1) * msc;
    const real* const kw3 = kw_g + static_cast<int64_t>(ldg_ro(&g.k[2]) - 1) * msc;
    const real* const kw4 = kw_g + static_cast<int64_t>(ldg_ro(&g.k[3]) - 1) * msc;
    const real* const kw5 = kw_g + static_cast<int64_t>(ldg_ro(&g.k[4]) - 1) * msc;
    const bool cadzero = (st_flags & kTCadZero) != 0;
    transport_prep_active(g, cadzero, mdc, msc, cg1, kw1, kw2, kw3, kw4, kw5, v.spcsig, v.ecos, v.esin, ws, lane);
    SpillOps<SpillPolicy>::on_prep(v.spill, c, th, ws, lane);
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
    SpillOps<SpillPolicy>::on_pred(v.spill, c, th, own, lane);
  }
  if (stop_after == kPhPred) return;

  // ---- Phase 2: intgrl (SINTGRL + JHS) ---------------------------------------------------------
  {
    const real* const sigpow1 = v.sigpow;
    const real* const sigpow2 = v.sigpow + msc;
    const real* const sigpow3 = v.sigpow + 2 * msc;
    const real* const sh2 = (v.sinh2 + g_pt_off) + kown * msc;
    uint64_t intgrl_diag = kNoDiagPacked;
    const IntgrlOut io = transport_intgrl_run(mdc, msc, np, kown, ldg_ro(&g.rank), p, own_c, sigpow1, sigpow2, sigpow3, sh2, cols, ws, lane,
                                              intgrl_diag);
    if (lead && io.underflow) {
      lane.count_add_u64(cs.counters, kTCntIntgrlUnderflow, 1ull);
      if (intgrl_diag != kNoDiagPacked) lane.min_u64(&cs.first_diag_packed, intgrl_diag);
    }
    SpillOps<SpillPolicy>::on_intgrl(v.spill, c, th, own, cols, np, kown, io.etot, io.hs, io.ubot, io.tmbot, lane);
  }
  if (stop_after == kPhIntgrl) return;

  // ---- Phase 3: action + solpre ----------------------------------------------------------------
  {
    const int64_t k2m = static_cast<int64_t>(ldg_ro(&g.k[1]) - 1);
    const int64_t k3m = static_cast<int64_t>(ldg_ro(&g.k[2]) - 1);
    const int64_t k6m = static_cast<int64_t>(ldg_ro(&g.k[5]) - 1);
    const int64_t k7m = static_cast<int64_t>(ldg_ro(&g.k[6]) - 1);
    const TCBins u2{base + k2m * nb, mdc, msc};
    const TCBins u3{base + k3m * nb, mdc, msc};
    const TCBins u6{base + k6m * nb, mdc, msc};
    const TCBins u7{base + k7m * nb, mdc, msc};
    const int32_t nstatc = ldg_ro(&p.nstatc);
    const int64_t ac1_case_pt_off = (static_cast<int64_t>(slot) * np + kown) * nb;
    const real* const cg2 = cgo_g + k2m * msc;
    const real* const cg3 = cgo_g + k3m * msc;
    const real* const cg6 = cgo_g + k6m * msc;
    const real* const cg7 = cgo_g + k7m * msc;
    const real* const ecos = v.ecos;
    const real* const esin = v.esin;
    const ActionScalars act{
        mdc,
        msc,
        nb,
        ldg_ro(&st.idcmin),
        ldg_ro(&st.idcmax),
        ldg_ro(&p.fulcir),
        nstatc,
        (st_flags & kTSordup) != 0,
        (st_flags & kTCadZero) != 0,
        ldg_ro(&g.rdx[0]),
        ldg_ro(&g.rdx[1]),
        ldg_ro(&g.rdy[0]),
        ldg_ro(&g.rdy[1]),
        &p,
    };
    real* const w = ws.slot_base;
    uint32_t out_counts_packed = 0u;
    uint32_t min_out_tag = 0xFFFFFFFFu;

    if constexpr (SpillPolicy::enabled) {
      lane.for_bins(nb, [&](int32_t bi) {
        const int32_t is = bi / mdc, id = bi - is * mdc;
        real imatra, imatda, imatla, imatua;
        transport_action_bin<LayoutPolicy, FpProfile>(bi, id, is, act, own_c, u2, u3, u6, u7, v.ac1, ac1_case_pt_off, cg1, cg2, cg3, cg6, cg7, ecos,
                                                      esin, w, lane, imatra, imatda, imatla, imatua, out_counts_packed, min_out_tag);
        const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
        w[bo] = imatra;
        w[nb + bo] = imatda;
        w[2 * nb + bo] = imatla;
        w[3 * nb + bo] = imatua;
      });
      lane.barrier();
      SpillOps<SpillPolicy>::on_action(v.spill, c, th, ws, lane);
      if (stop_after != kPhAction) {
        const real* const mask_p = w + 4 * nb + 4 * msc;
        lane.for_bins(nb, [&](int32_t bi) {
          const int32_t is = bi / mdc, id = bi - is * mdc;
          const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
          real imatra = w[bo], imatda = w[nb + bo], imatla = w[2 * nb + bo], imatua = w[3 * nb + bo];
          transport_solpre_bin(id, is, act.fulcir, own_c, mask_p, lane, imatra, imatda, imatla, imatua);
          w[bo] = imatra;
          w[nb + bo] = imatda;
          w[2 * nb + bo] = imatla;
          w[3 * nb + bo] = imatua;
        });
        lane.barrier();
        SpillOps<SpillPolicy>::on_solpre(v.spill, c, th, ws, lane);
      }
    } else {
      const real* const mask_p = w + 4 * nb + 4 * msc;
      lane.for_bins(nb, [&](int32_t bi) {
        const int32_t is = bi / mdc, id = bi - is * mdc;
        real imatra, imatda, imatla, imatua;
        transport_action_bin<LayoutPolicy, FpProfile>(bi, id, is, act, own_c, u2, u3, u6, u7, v.ac1, ac1_case_pt_off, cg1, cg2, cg3, cg6, cg7, ecos,
                                                      esin, w, lane, imatra, imatda, imatla, imatua, out_counts_packed, min_out_tag);
        if (stop_after != kPhAction) {
          transport_solpre_bin(id, is, act.fulcir, own_c, mask_p, lane, imatra, imatda, imatla, imatua);
        }
        const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
        w[bo] = imatra;
        w[nb + bo] = imatda;
        w[2 * nb + bo] = imatla;
        w[3 * nb + bo] = imatua;
      });
      lane.barrier();
    }
    if (!act.fulcir) {
      const uint32_t out_cnt[2] = {out_counts_packed & 0xFFFFu, out_counts_packed >> 16};
      const int32_t srank = ldg_ro(&g.rank);
      const uint64_t out_diag =
          (min_out_tag != 0xFFFFFFFFu)
              ? ((static_cast<uint64_t>(static_cast<uint32_t>(srank >= 0 ? srank : 0)) << 32) |
                 (static_cast<uint64_t>(kPhaseAction) << 28) | static_cast<uint64_t>(min_out_tag))
              : kNoDiagPacked;
      static constexpr int32_t kOutIds[2] = {kTCntStrsdLowOut, kTCntStrsdUpOut};
      lane.flush_counts_and_diag(cs.counters, kOutIds, out_cnt, &cs.first_diag_packed, out_diag, kNoDiagPacked);
    }
  }
  if (lead) lane.count_add_u64(cs.counters, kTCntSolved, 1ull);
  if (stop_after == kPhAction || stop_after == kPhSolpre) return;

  // ---- Phase 4: solmat + rescale ---------------------------------------------------------------
  {
    const int32_t idcmin = ldg_ro(&st.idcmin);
    const int32_t idcmax = ldg_ro(&st.idcmax);
    const int32_t srank = ldg_ro(&g.rank);
    const int32_t do_rescale = (stop_after == kPhSolve) ? 0 : 1;
    real* const w = ws.slot_base;
    const TBins ra{w, mdc, msc}, da{w + nb, mdc, msc}, la{w + 2 * nb, mdc, msc}, ua{w + 3 * nb, mdc, msc};
    uint32_t p4_cnt[3] = {0u, 0u, 0u};
    uint64_t p4_diag = kNoDiagPacked;
    if constexpr (SpillPolicy::enabled) {
      lane.for_bins(msc, [&](int32_t is) {
        transport_solmat_freq(is, mdc, idcmin, idcmax, srank, own, ra, da, la, ua, p4_cnt[0], p4_diag);
      });
      lane.barrier();
      SpillOps<SpillPolicy>::on_solve(v.spill, c, th, own, lane);
      if (do_rescale) {
        lane.for_bins(msc, [&](int32_t is) {
          transport_rescale_freq(is, mdc, idcmin, idcmax, srank, own, lane, p4_cnt[1], p4_cnt[2], p4_diag);
        });
        lane.barrier();
        SpillOps<SpillPolicy>::on_rescale(v.spill, c, th, own, lane);
      }
    } else {
      lane.for_bins(msc, [&](int32_t is) {
        transport_solmat_freq(is, mdc, idcmin, idcmax, srank, own, ra, da, la, ua, p4_cnt[0], p4_diag);
        if (!do_rescale) return;
        transport_rescale_freq(is, mdc, idcmin, idcmax, srank, own, lane, p4_cnt[1], p4_cnt[2], p4_diag);
      });
    }
    static constexpr int32_t kP4Ids[3] = {kTCntPivotGuard, kTCntNegBins, kTCntRescaledRows};
    lane.flush_counts_and_diag(cs.counters, kP4Ids, p4_cnt, &cs.first_diag_packed, p4_diag, kNoDiagPacked);
  }

  if constexpr (SpillPolicy::enabled) {
    lane.barrier();
    SpillOps<SpillPolicy>::on_exit(v.spill, c, th, own, cols, np, kown, cs, lane);
  }
}

}  // namespace detail

// Complete catalog of per-effective-branch metadata across all transport phases (host inspection / tests).
inline std::vector<BranchMeta> all_transport_branches() {
  std::vector<BranchMeta> out;
  auto push_all = [&](const BranchMeta* arr, size_t n) {
    for (size_t i = 0; i < n; ++i) out.push_back(arr[i]);
  };
  push_all(meta_prep::kBranches, sizeof(meta_prep::kBranches) / sizeof(BranchMeta));
  push_all(meta_pred::kBranches, sizeof(meta_pred::kBranches) / sizeof(BranchMeta));
  push_all(meta_intgrl::kBranches, sizeof(meta_intgrl::kBranches) / sizeof(BranchMeta));
  push_all(meta_action::kBranches, sizeof(meta_action::kBranches) / sizeof(BranchMeta));
  push_all(meta_solpre::kBranches, sizeof(meta_solpre::kBranches) / sizeof(BranchMeta));
  push_all(meta_solmat::kBranches, sizeof(meta_solmat::kBranches) / sizeof(BranchMeta));
  push_all(meta_rescale::kBranches, sizeof(meta_rescale::kBranches) / sizeof(BranchMeta));
  return out;
}

// ADR-0006 §2 + B3: Explicit split-node BranchMeta bound to resolved serial access traces.
// Node A(i) = non-predictor SINTGRL; Node B(i) = SPROSD+ACTION+SOLPRE+SOLMAT+RESCALE.
// Edge A(i) -> B(i) enforces WAR on AC2[k] (and future RAW on COMPDA[k,*] in M1b).
namespace meta_split_a {

inline constexpr AccessDecl kSplitANonPredAcc[] = {
    {"AC2.own", true, false, "AC2[k]", EpochKind::kPriorSweep, -1, true},  // WAR before B(i) writes AC2[k]
    {"SIGPOW.1_3", true, false, "SIGPOW", EpochKind::kImmutableSpec, -1, false},
    {"SINH2.stencil1", true, false, "SINH2[g,k1]", EpochKind::kDepthEpoch, -1, false},
    {"SMEM.sintgrl_3msc", true, true, "SMEM.sintgrl", EpochKind::kSameVisit, kPhaseIntgrl, false},
    {"COMPDA.JHS", false, true, "COMPDA[k,JHS]", EpochKind::kSameVisit, kPhaseIntgrl, true},
    {"COMPDA.JUBOT", false, true, "COMPDA[k,JUBOT]", EpochKind::kSameVisit, kPhaseIntgrl, true},
    {"COMPDA.JPBOT", false, true, "COMPDA[k,ALIAS1]", EpochKind::kSameVisit, kPhaseIntgrl, true},
    {"COMPDA.JQB", false, true, "COMPDA[k,JQB]", EpochKind::kSameVisit, kPhaseIntgrl, true},
    {"COMPDA.JURSEL", false, true, "COMPDA[k,JURSEL]", EpochKind::kSameVisit, kPhaseIntgrl, true},
    {"COMPDA.JBIPH", false, true, "COMPDA[k,JBIPH]", EpochKind::kSameVisit, kPhaseIntgrl, true},
};

inline constexpr ScratchDecl kSplitAScratch[] = {
    {"SMEM.sintgrl_3msc", ResidencyClass::kLatencyTile, kPhaseIntgrl, kPhaseIntgrl},
};

inline constexpr BranchMeta kBranches[] = {
    {"split_a", kPhaseIntgrl, "split_a.sintgrl_nonpred", "SWAN 41.51 swancom1.ftn:5794-5897,3491 SINTGRL (ADR-0006 §2 node A)",
     kSplitANonPredAcc, 10, kSplitAScratch, 1, PubPoint::kSweepEnd, true, false},
};

}  // namespace meta_split_a

namespace meta_split_b {

inline constexpr AccessDecl kSplitBSordupAcc[] = {
    {"AC2.upwind2", true, false, "AC2[k2]", EpochKind::kSerialUpwind, -1, true},
    {"AC2.upwind3", true, false, "AC2[k3]", EpochKind::kSerialUpwind, -1, true},
    {"AC2.upwind6", true, false, "AC2[k6]", EpochKind::kSerialUpwind, -1, true},
    {"AC2.upwind7", true, false, "AC2[k7]", EpochKind::kSerialUpwind, -1, true},
    {"AC2.own.off_sector_bnd", true, false, "AC2[k]", EpochKind::kPriorSweep, -1, true},
    {"AC2.own.sector", false, true, "AC2[k]", EpochKind::kSameVisit, kPhaseRescale, true},  // WAR after A(i) read
    {"CGO.stencil1_7", true, false, "CGO[g,k1..k7]", EpochKind::kDepthEpoch, -1, false},
    {"CLOC.stencil2_5", true, false, "CLOC[g,k2..k5]", EpochKind::kDepthEpoch, -1, false},
    {"CGO_DIV_CLOC.stencil1", true, false, "CGO_DIV_CLOC[g,k1]", EpochKind::kDepthEpoch, -1, false},
    {"ECOS_ESIN", true, false, "SPCDIR", EpochKind::kImmutableSpec, -1, false},
    {"SMEM.sector_tile", true, true, "SMEM.sector_tile", EpochKind::kSameVisit, kPhaseAction, false},
};

inline constexpr AccessDecl kSplitBBsbtAcc[] = {
    {"AC2.upwind2", true, false, "AC2[k2]", EpochKind::kSerialUpwind, -1, true},
    {"AC2.upwind3", true, false, "AC2[k3]", EpochKind::kSerialUpwind, -1, true},
    {"AC2.own.off_sector_bnd", true, false, "AC2[k]", EpochKind::kPriorSweep, -1, true},
    {"AC1.own.sector", true, false, "AC1[k]", EpochKind::kStepEntry, -1, false},
    {"AC2.own.sector", false, true, "AC2[k]", EpochKind::kSameVisit, kPhaseRescale, true},  // WAR after A(i) read
    {"CGO.stencil1_3", true, false, "CGO[g,k1..k3]", EpochKind::kDepthEpoch, -1, false},
    {"CLOC.stencil2_5", true, false, "CLOC[g,k2..k5]", EpochKind::kDepthEpoch, -1, false},
    {"CGO_DIV_CLOC.stencil1", true, false, "CGO_DIV_CLOC[g,k1]", EpochKind::kDepthEpoch, -1, false},
    {"ECOS_ESIN", true, false, "SPCDIR", EpochKind::kImmutableSpec, -1, false},
    {"SMEM.sector_tile", true, true, "SMEM.sector_tile", EpochKind::kSameVisit, kPhaseAction, false},
};

inline constexpr AccessDecl kSplitBDryAcc[] = {
    {"AC2.own", false, true, "AC2[k]", EpochKind::kSameVisit, kPhasePrep, true},
    {"COMPDA.JHS", false, true, "COMPDA[k,JHS]", EpochKind::kSameVisit, kPhasePrep, true},
};

inline constexpr ScratchDecl kSplitBScratch[] = {
    {"SMEM.sector_tile", ResidencyClass::kLatencyTile, kPhaseAction, kPhaseRescale},
};

inline constexpr BranchMeta kBranches[] = {
    {"split_b", kPhaseRescale, "split_b.sordup_nonpred", "SWAN 41.51 swancom1.ftn:3289-3816,6182-6465 (ADR-0006 §2 node B SORDUP)",
     kSplitBSordupAcc, 11, kSplitBScratch, 1, PubPoint::kTaskExit, false, false},
    {"split_b", kPhaseRescale, "split_b.bsbt_nonpred", "SWAN 41.51 swancom1.ftn:3289-3816,6182-6465 (ADR-0006 §2 node B BSBT/NSTATC)",
     kSplitBBsbtAcc, 10, kSplitBScratch, 1, PubPoint::kTaskExit, false, false},
    {"split_b", kPhasePrep, "split_b.dry_exit", "SWAN 41.51 swancom1.ftn:3289-3306 SWOMPU dry exit",
     kSplitBDryAcc, 2, nullptr, 0, PubPoint::kTaskExit, false, false},
};

}  // namespace meta_split_b

inline std::vector<BranchMeta> all_transport_split_branches() {
  std::vector<BranchMeta> out;
  for (const auto& b : meta_split_a::kBranches) out.push_back(b);
  for (const auto& b : meta_split_b::kBranches) out.push_back(b);
  return out;
}

template <class LayoutPolicy, class FpProfile = ActiveFpProfile, class SpillPolicy = NoSpill, class GroupPolicy = SharedGroup,
          bool SmemOnly = false, bool SplitB = false>
struct TransportPointFn {
  using Layout = LayoutPolicy;
  using Fp = FpProfile;
  using Spill = SpillPolicy;
  using Group = GroupPolicy;
  using WorkspaceView = PointWorkspace<LayoutPolicy>;
  static constexpr bool kSmemResident = SmemOnly;

  SWG_FN static int32_t serial_rank(const TViews& v, int32_t task_idx) { return v.geom[task_idx].rank; }

  SWG_FN static PointWorkspace<LayoutPolicy> make_workspace(const TViews& v, int32_t worker_slot, real* smem) {
    PointWorkspace<LayoutPolicy> ws;
    const int32_t mdc = v.mdc, msc = v.msc, nb = v.nbins;
    ws.mdc = mdc;
    ws.msc = msc;
    ws.nbins = nb;
    if constexpr (SmemOnly) {
      ws.smem_tile = smem;
      ws.smem_ndir = v.smem_ndir;
      ws.smem_reals = v.smem_reals;
      return ws;
    } else {
      if (smem != nullptr && v.smem_ndir > 0) {
        ws.smem_tile = smem;
        ws.smem_ndir = v.smem_ndir;
        ws.smem_reals = v.smem_reals;
        return ws;
      }
      real* const w = v.slots + static_cast<int64_t>(worker_slot) * v.slot_stride + v.slot_guard;
      ws.slot_base = w;
      ws.slot_interior = v.slot_stride - 2 * v.slot_guard;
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
  }

  template <class Lane>
  SWG_FN static void poison(const TViews&, PointWorkspace<LayoutPolicy>& ws, Lane& lane, real val) {
    if constexpr (SmemOnly) {
      if (ws.smem_tile != nullptr) {
        real* const st = ws.smem_tile;
        lane.for_bins(ws.smem_reals, [=](int32_t i) { st[i] = val; });
      }
    } else {
      if (ws.smem_tile != nullptr) {
        real* const st = ws.smem_tile;
        lane.for_bins(ws.smem_reals, [=](int32_t i) { st[i] = val; });
      } else if (ws.slot_base != nullptr) {
        real* const sb = ws.slot_base;
        lane.for_bins(ws.slot_interior, [=](int32_t i) { sb[i] = val; });
      }
    }
    lane.barrier();
  }

  template <class Lane>
  SWG_FN static void run(const TViews& v, CaseHandle c, TaskHandle th, PointWorkspace<LayoutPolicy>& ws, Lane& lane) {
    using TBins = BinView<real, LayoutPolicy>;
    const int32_t slot = c.resident_slot;
    const int32_t itask = th.task_idx;
    // G=1 zero-overhead direct view: under SharedGroup, grp is compile-time 0 and v.case_group is NEVER read!
    const int32_t grp = GroupPolicy::group_of(slot, v.case_group);
    const int64_t g_pt_off = GroupPolicy::is_shared ? int64_t(0) : static_cast<int64_t>(grp) * v.npoint * v.msc;
    const int64_t g_tk_off = GroupPolicy::is_shared ? int64_t(0) : static_cast<int64_t>(grp) * v.ntasks;

    const TTaskGeom& g = v.geom[itask];
    const TTaskState& st = v.tstate[g_tk_off + itask];
    CaseState& cs = v.cases[slot];
    const TParams& p = cs.params;
    const int32_t nb = v.nbins, mdc = v.mdc, msc = v.msc;
    const int64_t np = v.npoint;
    const int64_t kown = ldg_ro(&g.k[0]) - 1;
    real* const base = v.ac2 + static_cast<int64_t>(slot) * np * nb;
    const TBins own{base + kown * nb, mdc, msc};
    real* const cols = v.cols + static_cast<int64_t>(slot) * kNumCols * np;
    const bool lead = lane.leader();

    SpillOps<SpillPolicy>::begin_task(v.spill, c, th, g, st, cs, v.sweep, lane);

    // ---- Phase 0 early exits (SWAN 41.51 swancom1.ftn:3289-3409 SWOMPU) ---------------------------
    if (lead) lane.count_add_u64(cs.counters, kTCntTasks, 1ull);
    const int32_t st_flags = ldg_ro(&st.flags);
    if (st_flags & kTDry) {
      if constexpr (Lane::kTrace) {
        lane.trace_branch(SplitB ? "split_b.dry_exit" : "prep.dry_exit");
        lane.trace_phase(kPhasePrep);
      }
      real* const own_p = own.p;
      lane.for_bins(nb, [=](int32_t bi) { own_p[bi] = real(0); });
      if constexpr (Lane::kTrace) {
        if (lead) {
          for (int32_t bi = 0; bi < nb; ++bi)
            lane.trace_access("AC2.own", "AC2[k]", reinterpret_cast<uintptr_t>(&own_p[bi]), kown, false, true);
        }
      }
      if (lead) {
        cols[static_cast<int64_t>(kColHS) * np + kown] = real(0);
        if constexpr (Lane::kTrace) {
          lane.trace_access("COMPDA.JHS", "COMPDA[k,JHS]", reinterpret_cast<uintptr_t>(&cols[static_cast<int64_t>(kColHS) * np + kown]), kown,
                            false, true);
        }
        lane.count_add_u64(cs.counters, kTCntDryZeroed, 1ull);
      }
      if constexpr (SpillPolicy::enabled) lane.barrier();
      SpillOps<SpillPolicy>::on_exit(v.spill, c, th, own, cols, np, kown, cs, lane);
      return;
    }
    if (st_flags & kTNoUpwind) {
      if (lead) lane.count_add_u64(cs.counters, kTCntNoUpwind, 1ull);
      SpillOps<SpillPolicy>::on_exit(v.spill, c, th, own, cols, np, kown, cs, lane);
      return;
    }
    if (st_flags & kTNoBins) {
      if (lead) lane.count_add_u64(cs.counters, kTCntNoBins, 1ull);
      SpillOps<SpillPolicy>::on_exit(v.spill, c, th, own, cols, np, kown, cs, lane);
      return;
    }

    if constexpr (SmemOnly) {
      if constexpr (Lane::is_warp) {
        detail::run_smem_warp<LayoutPolicy, FpProfile, SplitB>(v, g, st, cs, p, slot, g_pt_off, kown, base, own, cols, ws, lane);
      } else {
        detail::run_smem_block<LayoutPolicy, FpProfile, SplitB>(v, g, st, cs, p, slot, g_pt_off, kown, base, own, cols, ws, lane);
      }
      return;
    } else {
      const int32_t stop_after = ldg_ro(&p.stop_after);
      detail::run_global_fallback<LayoutPolicy, FpProfile, SpillPolicy>(v, c, th, g, st, cs, p, slot, g_pt_off, kown, st_flags, stop_after, base,
                                                                        own, cols, ws, lane);
    }
  }
};

// Convergence record of one point: raw moments SWSTPC/SACCUR/INSAC fold over all bins in the
// order IS outer, ID inner (SWAN 41.51 swancom1.ftn:9800-9809, 4716-4725, 5083-5092):
//   ACS2 = SPCSIG(IS)**2 * AC2 ; ACS3 = SPCSIG(IS) * ACS2 ; XMOM0 += ACS2 ; XMOM1 += ACS3
template <class LayoutPolicy>
SWG_FN void transport_moments(const BinView<const real, LayoutPolicy> a, const real* spcsig, int32_t mdc, int32_t msc, real* xmom0, real* xmom1) {
  real m0 = real(0), m1 = real(0);
  for (int32_t is = 0; is < msc; ++is) {
    const real sig = spcsig[is];
    const real sig2 = sig * sig;
    for (int32_t id = 0; id < mdc; ++id) {
      const real acs2 = sig2 * a(id, is);
      const real acs3 = sig * acs2;
      m0 = m0 + acs2;
      m1 = m1 + acs3;
    }
  }
  *xmom0 = m0;
  *xmom1 = m1;
}

}  // namespace phys

using phys::t_anybin;
using phys::t_in_sector;
using phys::t_pivot;
using phys::t_wrap;
using phys::transport_moments;
using phys::TransportPointFn;

}  // namespace swg
