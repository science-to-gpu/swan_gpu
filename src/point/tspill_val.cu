// Validation-only CUDA SpillPhase / NoSpill single-task replay driver (ADR-0006 §1, §4).
//
// NEVER linked into swgcore, swgcore_prod, libswg_host.so, or libswg_host_prod.so!
// Linked ONLY into validation targets (swg-replay, swg-replay-prod, test_tmpl_spill).
#include <cuda_runtime.h>

#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "core/executor_cuda.cuh"
#include "core/lane.h"
#include "phys/transport_point.h"
#include "point/texec.h"
#include "point/tspill_val.h"

namespace swg {
namespace {

constexpr int32_t kSpillGuardWords = 16;

template <class PointFn>
__global__ void spill_single_task_kernel(TViews v, CaseHandle ch, TaskHandle th) {
  BlockLane lane;
  auto ws = PointFn::make_workspace(v, 0, nullptr);
  PointFn::run(v, ch, th, ws, lane);
}

template <class LayoutPolicy>
void copy_to_layout(real* dst, const real* src, int32_t mdc, int32_t msc) {
  const int32_t nb = mdc * msc;
  if constexpr (!LayoutPolicy::is_freq_fast) {
    std::memcpy(dst, src, static_cast<size_t>(nb) * sizeof(real));
  } else {
    for (int32_t is = 0; is < msc; ++is)
      for (int32_t id = 0; id < mdc; ++id) dst[id * msc + is] = src[is * mdc + id];
  }
}

template <class LayoutPolicy>
void copy_from_layout(real* dst, const real* src, int32_t mdc, int32_t msc) {
  const int32_t nb = mdc * msc;
  if constexpr (!LayoutPolicy::is_freq_fast) {
    std::memcpy(dst, src, static_cast<size_t>(nb) * sizeof(real));
  } else {
    for (int32_t is = 0; is < msc; ++is)
      for (int32_t id = 0; id < mdc; ++id) dst[is * mdc + id] = src[id * msc + is];
  }
}

struct DevBuf {
  void* p = nullptr;
  ~DevBuf() {
    if (p) cudaFree(p);
  }
  bool alloc(size_t bytes, std::string* err) {
    const cudaError_t e = cudaMalloc(&p, bytes ? bytes : 16u);
    if (e != cudaSuccess) {
      if (err) *err = std::string("spill_cuda: cudaMalloc: ") + cudaGetErrorString(e);
      return false;
    }
    return true;
  }
  bool upload(const void* src, size_t bytes, std::string* err) {
    if (bytes == 0) return true;
    const cudaError_t e = cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
      if (err) *err = std::string("spill_cuda: H2D: ") + cudaGetErrorString(e);
      return false;
    }
    return true;
  }
  bool download(void* dst, size_t bytes, std::string* err) {
    if (bytes == 0) return true;
    const cudaError_t e = cudaMemcpy(dst, p, bytes, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
      if (err) *err = std::string("spill_cuda: D2H: ") + cudaGetErrorString(e);
      return false;
    }
    return true;
  }
};

template <class LayoutPolicy, class SpillPolicy>
bool exec_cuda_one(const TInput& in, const TTables& tab, const TTask& t, const TParams& p, const real* ac2_in, const real* ac1_in,
                   const real* cols_in, const SpillRunOptions& opt, SpillSnapshot* out, std::string* err) {
  DeviceCaps caps;
  if (!cuda_exec::query_device_caps(opt.device_ordinal, &caps, nullptr, err)) return false;

  const int32_t np = in.mcgrd, mdc = in.mdc, msc = in.msc, nb = mdc * msc;
  if (t.k[0] < 1 || t.k[0] > np) {
    if (err) *err = "spill_cuda: task k[0] out of range";
    return false;
  }
  if (opt.resident_slot < 0 || opt.resident_slot > 64) {
    if (err) *err = "spill_cuda: resident_slot out of range 0..64";
    return false;
  }
  const int32_t rslot = opt.resident_slot;
  const size_t nslots_case = static_cast<size_t>(rslot) + 1u;
  const size_t per_case_ac = static_cast<size_t>(np) * static_cast<size_t>(nb);
  const size_t per_case_cols = static_cast<size_t>(kNumCols) * static_cast<size_t>(np);
  const size_t slot_ac_off = static_cast<size_t>(rslot) * per_case_ac;
  const size_t slot_col_off = static_cast<size_t>(rslot) * per_case_cols;
  const int32_t ws_reals = transport_workspace(mdc, msc);
  const int32_t stride = ws_reals + 2 * kSpillGuardWords;

  std::vector<real> h_slot(static_cast<size_t>(stride), std::numeric_limits<real>::quiet_NaN());
  real canary;
  std::memcpy(&canary, &kTCanaryBits, sizeof canary);
  for (int32_t i = 0; i < kSpillGuardWords; ++i) {
    h_slot[static_cast<size_t>(i)] = canary;
    h_slot[static_cast<size_t>(stride - 1 - i)] = canary;
  }

  std::vector<real> h_spec(static_cast<size_t>(4 * msc + 2 * mdc));
  std::memcpy(h_spec.data(), in.spcsig, static_cast<size_t>(msc) * sizeof(real));
  std::memcpy(h_spec.data() + msc, tab.sigpow.data(), static_cast<size_t>(3 * msc) * sizeof(real));
  std::memcpy(h_spec.data() + 4 * msc, tab.ecos.data(), static_cast<size_t>(mdc) * sizeof(real));
  std::memcpy(h_spec.data() + 4 * msc + mdc, tab.esin.data(), static_cast<size_t>(mdc) * sizeof(real));

  DevBuf d_ac2, d_ac1, d_cols, d_cases, d_kw, d_cg, d_sh, d_spec, d_geom, d_state, d_slot;
  if (!d_ac2.alloc(nslots_case * per_case_ac * sizeof(real), err)) return false;
  if (cudaMemset(d_ac2.p, 0, nslots_case * per_case_ac * sizeof(real)) != cudaSuccess) {
    if (err) *err = "spill_cuda: memset d_ac2 failed";
    return false;
  }
  std::vector<real> row_tmp(static_cast<size_t>(nb));
  for (int i = 0; i < 7; ++i) {
    if (t.k[i] < 1 || t.k[i] > np) continue;
    const size_t off = static_cast<size_t>(t.k[i] - 1) * static_cast<size_t>(nb);
    copy_to_layout<LayoutPolicy>(row_tmp.data(), ac2_in + off, mdc, msc);
    if (cudaMemcpy(static_cast<real*>(d_ac2.p) + slot_ac_off + off, row_tmp.data(), row_tmp.size() * sizeof(real), cudaMemcpyHostToDevice) !=
        cudaSuccess) {
      if (err) *err = "spill_cuda: H2D stencil row failed";
      return false;
    }
  }
  const size_t k0 = static_cast<size_t>(t.k[0] - 1);
  if (in.nstatc == 1) {
    if (!d_ac1.alloc(nslots_case * per_case_ac * sizeof(real), err)) return false;
    if (cudaMemset(d_ac1.p, 0, nslots_case * per_case_ac * sizeof(real)) != cudaSuccess) {
      if (err) *err = "spill_cuda: memset d_ac1 failed";
      return false;
    }
    if (ac1_in) {
      copy_to_layout<LayoutPolicy>(row_tmp.data(), ac1_in + k0 * static_cast<size_t>(nb), mdc, msc);
      if (cudaMemcpy(static_cast<real*>(d_ac1.p) + slot_ac_off + k0 * static_cast<size_t>(nb), row_tmp.data(), row_tmp.size() * sizeof(real),
                     cudaMemcpyHostToDevice) != cudaSuccess) {
        if (err) *err = "spill_cuda: H2D ac1 row failed";
        return false;
      }
    }
  }
  if (!d_cols.alloc(nslots_case * per_case_cols * sizeof(real), err)) return false;
  if (cudaMemset(d_cols.p, 0, nslots_case * per_case_cols * sizeof(real)) != cudaSuccess) {
    if (err) *err = "spill_cuda: memset d_cols failed";
    return false;
  }
  for (int32_t c = 0; c < kNumCols; ++c) {
    const size_t at = static_cast<size_t>(c) * static_cast<size_t>(np) + k0;
    const real val = cols_in[at];
    if (cudaMemcpy(static_cast<real*>(d_cols.p) + slot_col_off + at, &val, sizeof(real), cudaMemcpyHostToDevice) != cudaSuccess) {
      if (err) *err = "spill_cuda: H2D col failed";
      return false;
    }
  }
  if (!d_kw.alloc(tab.kwave.size() * sizeof(real), err) || !d_kw.upload(tab.kwave.data(), tab.kwave.size() * sizeof(real), err)) return false;
  if (!d_cg.alloc(tab.cgo.size() * sizeof(real), err) || !d_cg.upload(tab.cgo.data(), tab.cgo.size() * sizeof(real), err)) return false;
  if (!d_sh.alloc(tab.sinh2.size() * sizeof(real), err) || !d_sh.upload(tab.sinh2.data(), tab.sinh2.size() * sizeof(real), err)) return false;
  if (!d_spec.alloc(h_spec.size() * sizeof(real), err) || !d_spec.upload(h_spec.data(), h_spec.size() * sizeof(real), err)) return false;
  if (!d_slot.alloc(h_slot.size() * sizeof(real), err) || !d_slot.upload(h_slot.data(), h_slot.size() * sizeof(real), err)) return false;

  const TTaskGeom tg = task_geom_of(t);
  const TTaskState ts = task_state_of(t);
  std::vector<CaseState> h_cases(nslots_case);
  CaseState& cs = h_cases[static_cast<size_t>(rslot)];
  cs.logical_id = opt.logical_id;
  cs.resident_slot = rslot;
  cs.step = opt.step;
  cs.iter = opt.iter;
  cs.params = p;
  cs.predictor = p.predictor;
  cs.first_diag_packed = kNoDiagPacked;

  if (!d_geom.alloc(sizeof(TTaskGeom), err) || !d_geom.upload(&tg, sizeof(TTaskGeom), err) ||
      !d_state.alloc(sizeof(TTaskState), err) || !d_state.upload(&ts, sizeof(TTaskState), err) ||
      !d_cases.alloc(nslots_case * sizeof(CaseState), err) || !d_cases.upload(h_cases.data(), nslots_case * sizeof(CaseState), err))
    return false;

  // Device spill buffers (only allocated when SpillPolicy::enabled)
  DevBuf d_hdr, d_sink, d_payload;
  const size_t n_payload = static_cast<size_t>(mdc) + 3 * static_cast<size_t>(msc) + 5 * static_cast<size_t>(nb) +
                           8 * static_cast<size_t>(nb) + 2 * static_cast<size_t>(kNumCols);
  if constexpr (SpillPolicy::enabled) {
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
    using SinkT = phys::PhaseSpillSink;
#else
    using SinkT = phys::PhaseSpillSinkRO;
#endif
    if (!d_hdr.alloc(sizeof(phys::PhaseSpillHeader), err) || !d_sink.alloc(sizeof(SinkT), err) ||
        !d_payload.alloc(n_payload * sizeof(real), err))
      return false;
    cudaMemset(d_hdr.p, 0, sizeof(phys::PhaseSpillHeader));
    cudaMemset(d_payload.p, 0, n_payload * sizeof(real));
    real* base = static_cast<real*>(d_payload.p);
    size_t off = 0;
    auto take = [&](size_t n) {
      real* r = base + off;
      off += n;
      return r;
    };
    SinkT h_sink{};
    h_sink.target_slot = rslot;
    h_sink.target_task = 0;
    h_sink.generation = opt.generation;
    h_sink.header = static_cast<phys::PhaseSpillHeader*>(d_hdr.p);
    h_sink.prep_mask = take(static_cast<size_t>(mdc));
    h_sink.prep_ca = take(static_cast<size_t>(msc));
    h_sink.prep_cx = take(static_cast<size_t>(msc));
    h_sink.prep_cy = take(static_cast<size_t>(msc));
    h_sink.pred_ac2 = take(static_cast<size_t>(nb));
    h_sink.intgrl_ac2 = take(static_cast<size_t>(nb));
    h_sink.intgrl_cols = take(static_cast<size_t>(kNumCols));
    h_sink.action_mat = take(static_cast<size_t>(4) * static_cast<size_t>(nb));
    h_sink.solpre_mat = take(static_cast<size_t>(4) * static_cast<size_t>(nb));
    h_sink.solve_ac2 = take(static_cast<size_t>(nb));
    h_sink.rescale_ac2 = take(static_cast<size_t>(nb));
    h_sink.exit_ac2 = take(static_cast<size_t>(nb));
    h_sink.exit_cols = take(static_cast<size_t>(kNumCols));
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
    h_sink.corrupt_phase = opt.corrupt_phase;
    h_sink.corrupt_bin = opt.corrupt_bin;
    h_sink.corrupt_delta = opt.corrupt_delta;
    h_sink.corrupt_zero = opt.corrupt_zero;
#endif
    if (!d_sink.upload(&h_sink, sizeof(h_sink), err)) return false;
  }

  TViews v{};
  v.ac2 = static_cast<real*>(d_ac2.p);
  v.ac1 = in.nstatc == 1 ? static_cast<const real*>(d_ac1.p) : nullptr;
  v.cols = static_cast<real*>(d_cols.p);
  v.cases = static_cast<CaseState*>(d_cases.p);
  v.kwave = static_cast<const real*>(d_kw.p);
  v.cgo = static_cast<const real*>(d_cg.p);
  v.sinh2 = static_cast<const real*>(d_sh.p);
  v.spcsig = static_cast<const real*>(d_spec.p);
  v.sigpow = v.spcsig + msc;
  v.ecos = v.spcsig + 4 * msc;
  v.esin = v.spcsig + 4 * msc + mdc;
  v.geom = static_cast<const TTaskGeom*>(d_geom.p);
  v.tstate = static_cast<const TTaskState*>(d_state.p);
  v.slots = static_cast<real*>(d_slot.p);
  v.npoint = np;
  v.mdc = mdc;
  v.msc = msc;
  v.nbins = nb;
  v.ntasks = 1;
  v.sweep = opt.sweep;
  v.slot_stride = stride;
  v.slot_guard = kSpillGuardWords;
  v.spill = SpillPolicy::enabled ? d_sink.p : nullptr;

  using Fn = TransportPointFn<LayoutPolicy, ActiveFpProfile, SpillPolicy, SharedGroup>;
  const CaseHandle ch{opt.logical_id, rslot, opt.compact_ordinal};
  const TaskHandle th{0, tg.rank, 0};
  const unsigned blk = static_cast<unsigned>(caps.point_block_threads());
  spill_single_task_kernel<Fn><<<1u, blk>>>(v, ch, th);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    if (err) *err = std::string("spill_cuda: launch: ") + cudaGetErrorString(e);
    return false;
  }
  e = cudaDeviceSynchronize();
  if (e != cudaSuccess) {
    if (err) *err = std::string("spill_cuda: sync: ") + cudaGetErrorString(e);
    return false;
  }

  if (cudaMemcpy(row_tmp.data(), static_cast<const real*>(d_ac2.p) + slot_ac_off + k0 * static_cast<size_t>(nb), row_tmp.size() * sizeof(real),
                 cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(&cs, static_cast<const CaseState*>(d_cases.p) + rslot, sizeof(CaseState), cudaMemcpyDeviceToHost) != cudaSuccess ||
      !d_slot.download(h_slot.data(), h_slot.size() * sizeof(real), err)) {
    if (err && err->empty()) *err = "spill_cuda: D2H output failed";
    return false;
  }
  out->final_cols.assign(static_cast<size_t>(kNumCols), real(0));
  for (int32_t c = 0; c < kNumCols; ++c) {
    const size_t at = static_cast<size_t>(c) * static_cast<size_t>(np) + k0;
    if (cudaMemcpy(&out->final_cols[static_cast<size_t>(c)], static_cast<const real*>(d_cols.p) + slot_col_off + at, sizeof(real),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
      if (err) *err = "spill_cuda: D2H col failed";
      return false;
    }
  }

  bool post_ok = true;
  for (int32_t i = 0; i < kSpillGuardWords; ++i) {
    uint32_t a, b;
    std::memcpy(&a, &h_slot[static_cast<size_t>(i)], 4);
    std::memcpy(&b, &h_slot[static_cast<size_t>(stride - 1 - i)], 4);
    if (a != kTCanaryBits || b != kTCanaryBits) post_ok = false;
  }

  out->fp_profile = ActiveFpProfile::name();
  out->backend = "cuda";
  out->layout = LayoutPolicy::name();
  out->mdc = mdc;
  out->msc = msc;
  out->nbins = nb;
  out->header = phys::PhaseSpillHeader{};
  if constexpr (SpillPolicy::enabled) {
    if (!d_hdr.download(&out->header, sizeof(phys::PhaseSpillHeader), err)) return false;
    std::vector<real> h_pay(n_payload);
    if (!d_payload.download(h_pay.data(), n_payload * sizeof(real), err)) return false;
    size_t off = 0;
    auto pull = [&](std::vector<real>* dst, size_t n) {
      dst->assign(h_pay.data() + off, h_pay.data() + off + n);
      off += n;
    };
    pull(&out->prep_mask, static_cast<size_t>(mdc));
    pull(&out->prep_ca, static_cast<size_t>(msc));
    pull(&out->prep_cx, static_cast<size_t>(msc));
    pull(&out->prep_cy, static_cast<size_t>(msc));
    pull(&out->pred_ac2, static_cast<size_t>(nb));
    pull(&out->intgrl_ac2, static_cast<size_t>(nb));
    pull(&out->intgrl_cols, static_cast<size_t>(kNumCols));
    pull(&out->action_mat, static_cast<size_t>(4) * static_cast<size_t>(nb));
    pull(&out->solpre_mat, static_cast<size_t>(4) * static_cast<size_t>(nb));
    pull(&out->solve_ac2, static_cast<size_t>(nb));
    pull(&out->rescale_ac2, static_cast<size_t>(nb));
    pull(&out->exit_ac2, static_cast<size_t>(nb));
    pull(&out->exit_cols, static_cast<size_t>(kNumCols));
  }
  out->header.pre_guard_ok = 1;
  out->header.post_guard_ok = post_ok ? 1 : 0;

  out->final_ac2.assign(static_cast<size_t>(nb), real(0));
  copy_from_layout<LayoutPolicy>(out->final_ac2.data(), row_tmp.data(), mdc, msc);
  std::memcpy(out->final_counts, cs.counters, sizeof(out->final_counts));
  out->final_first_diag = cs.first_diag_packed;
  return true;
}

}  // namespace

bool run_task_spill_cuda(const TInput& in, const TTables& tab, const TTask& t, const TParams& p, const real* ac2_in, const real* ac1_in,
                         const real* cols_in, const SpillRunOptions& opt, SpillSnapshot* out, std::string* err) {
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
  using ActiveSpill = SpillPhase;
#else
  using ActiveSpill = SpillReadOnly;
#endif
  if (opt.layout == "dir") {
    return opt.spill ? exec_cuda_one<DirFast, ActiveSpill>(in, tab, t, p, ac2_in, ac1_in, cols_in, opt, out, err)
                     : exec_cuda_one<DirFast, NoSpill>(in, tab, t, p, ac2_in, ac1_in, cols_in, opt, out, err);
  }
  if (opt.layout == "freq") {
    return opt.spill ? exec_cuda_one<FreqFast, ActiveSpill>(in, tab, t, p, ac2_in, ac1_in, cols_in, opt, out, err)
                     : exec_cuda_one<FreqFast, NoSpill>(in, tab, t, p, ac2_in, ac1_in, cols_in, opt, out, err);
  }
  if (err) *err = "spill_cuda: unknown layout '" + opt.layout + "'";
  return false;
}

}  // namespace swg
