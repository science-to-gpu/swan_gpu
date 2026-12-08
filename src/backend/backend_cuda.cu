// CUDA backend adapter over unified CudaExecutor<ProbePointFn<Layout, ActiveFpProfile>> (ADR-0006 §1).
// AOT instantiates BOTH DirFast and FreqFast layouts across levels/graph/coop/queue and BlockLane/WarpLane,
// plus the generic SMEM-resident EmptyPointFn shape (0 global slots).
// ZERO hardcoded 128/32 literals, ZERO hardcoded cudaSetDevice(0), ZERO runtime frequency strides.
#include <cuda_runtime.h>

#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "backend/exec_limits.h"
#include "core/arena.h"
#include "core/executor_cuda.cuh"

namespace swg {
namespace {

__global__ void fill_i32_kernel(int32_t* p, int64_t n, int32_t value) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) p[i] = value;
}

double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void* device_alloc(uint64_t bytes, void*) {
  void* p = nullptr;
  return cudaMalloc(&p, bytes) == cudaSuccess ? p : nullptr;
}
void device_free(void* p, void*) { cudaFree(p); }

void to_sweep_schedule(const SweepTables& src, SweepSchedule* dst) {
  dst->ntasks = static_cast<int32_t>(src.tasks.size());
  dst->level_ptr = src.level_ptr;
  dst->rank_order = src.rank_order;
  dst->max_width = src.max_width;
  dst->succ_ptr = src.succ_ptr;
  dst->succ = src.succ;
  dst->indeg = src.indeg;
  dst->roots = src.roots;
  dst->succ2 = src.succ2;
  dst->dag_proven = src.dag_proven;
  dst->dag_violation = src.dag_violation;
}

template <class LayoutPolicy>
class CudaProbeAdapter final : public Backend {
 public:
  using PointFn = ProbePointFn<LayoutPolicy, ActiveFpProfile>;
  using ExecType = CudaExecutor<PointFn, ProbeViews, LayoutPolicy, ActiveFpProfile>;

  explicit CudaProbeAdapter(const ExecConfig& cfg) : cfg_(cfg) {}
  ~CudaProbeAdapter() override { destroy(); }
  const char* name() const override { return "cuda"; }

  bool create(const ProbeProblem& p, const float* state0, std::string* err) override {
    p_ = &p;
    resident_freq_ = false;
    const double t0 = now();

    ExecShape sh;
    if (!exec_shape(p, cfg_.executor == "queue", false, kSlotGuard, &sh, err)) return false;
    SweepSchedule sched[4];
    for (int s = 0; s < 4; ++s) to_sweep_schedule(p.sweep[s], &sched[s]);

    UnifiedExecConfig ucfg;
    ucfg.executor = cfg_.executor;
    ucfg.mapping = cfg_.mapping;
    ucfg.layout = LayoutPolicy::name();
    ucfg.queue_succ = cfg_.queue_succ;
    ucfg.device_ordinal = cfg_.device_ordinal;
    ucfg.workers = cfg_.workers;
    ucfg.max_slots = cfg_.max_slots;
    ucfg.hybrid_min = cfg_.hybrid_min;
    ucfg.check_each_sweep = cfg_.check_each_sweep;
    ucfg.stress = cfg_.stress;
    ucfg.queue_mutant = cfg_.queue_mutant;
    ucfg.poll_limit = cfg_.poll_limit;
    ucfg.allow_zero_capacity = false;

    const int32_t smem_reals = p.cost.smem_planes * p.nbins;
    if (!exec_.plan_and_reserve(p.ncase, sched, ucfg, probe_workspace(p.nbins), kSlotGuard, smem_reals, 1, &arena_, err)) return false;

    const DeviceCaps& caps = exec_.caps();
    if constexpr (LayoutPolicy::is_freq_fast) {
      if (static_cast<size_t>(p.nbins) * sizeof(real) > caps.shared_mem_per_block)
        return fail(err, "cuda: spectrum too large for the transpose plane");
      if (static_cast<int64_t>(p.ncase) * p.npoint > caps.max_grid_x)
        return fail(err, "cuda: cases x points exceed the grid limit of the transpose launch");
    }
    const int64_t inst = sh.inst > 0 ? sh.inst : 1;
    if (!helper_blocks(inst * 4, exec_.helper_threads(), caps.max_grid_x, "trace fill", err)) return false;

    bool reg_ok = true;
    auto reg = [&](const std::string& nm, int64_t count, int64_t elem) {
      uint64_t bytes = 0;
      if (!reg_ok || !region_bytes(count, elem, nm.c_str(), &bytes, err)) {
        reg_ok = false;
        return -1;
      }
      return arena_.reserve(nm, bytes);
    };
    r_state_ = reg("state AC2[B][k][bin]", sh.state_reals, sizeof(real));
    for (int s = 0; s < 4; ++s)
      r_tasks_[s] = reg("task table sweep " + std::to_string(s + 1), static_cast<int64_t>(p.sweep[s].tasks.size()), sizeof(ProbeTask));
    r_counters_ = reg("counters + witness", kNumCounters + kWitWords, sizeof(unsigned long long));
    if (cfg_.trace) {
      r_writer_ = reg("trace: last writer", static_cast<int64_t>(p.ncase) * p.npoint, sizeof(int32_t));
      r_trace_ = reg("trace: producers", inst * 4, sizeof(int32_t));
    }
    if (!reg_ok) return false;

    size_t free_b = 0, total_b = 0;
    if (!ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return false;
    if (!arena_.admit(p.budget_bytes, err)) return false;
    if (!arena_.admit(static_cast<uint64_t>(free_b), err)) return false;
    if (!arena_.commit(device_alloc, device_free, nullptr, err)) return false;
    const double t1 = now();
    rep_.seconds_arena = (t1 - t0) - exec_.metrics().seconds_context;
    if (rep_.seconds_arena < 0.0) rep_.seconds_arena = 0.0;

    if (!up(r_state_, state0, static_cast<size_t>(sh.state_bytes), "upload state", err)) return false;
    for (int s = 0; s < 4; ++s) {
      const SweepTables& t = p.sweep[s];
      if (!up(r_tasks_[s], t.tasks.data(), t.tasks.size() * sizeof(ProbeTask), "upload tasks", err)) return false;
    }
    if (!ok(cudaMemset(arena_.ptr(r_counters_), 0, (kNumCounters + kWitWords) * sizeof(unsigned long long)), "clear counters", err)) return false;

    std::vector<int32_t> seeds(static_cast<size_t>(p.ncase));
    for (int32_t b = 0; b < p.ncase; ++b) seeds[static_cast<size_t>(b)] = p.case_seed.empty() ? b : p.case_seed[static_cast<size_t>(b)];
    if (!exec_.upload_and_finalize(seeds.data(), kCanaryBits, [&](int s) { return this->views(s); }, err)) return false;
    if (!ok(cudaDeviceSynchronize(), "sync after upload", err)) return false;
    rep_.seconds_upload = now() - t1;

    if constexpr (LayoutPolicy::is_freq_fast) {
      if (!exec_.transpose_in_place(static_cast<real*>(arena_.ptr(r_state_)), static_cast<int64_t>(p.ncase) * p.npoint, p.mdc, p.msc, true, err))
        return false;
      resident_freq_ = true;
    }
    created_ = true;
    return true;
  }

  bool set_active(const int32_t* cases, int32_t n, std::string* err) override {
    return exec_.set_active(cases, n, [&](int s) { return this->views(s); }, err);
  }

  bool run_sweep(int sweep, bool profile_levels, SweepStats* st, std::string* err) override {
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error());
    const SweepTables& s = p_->sweep[sweep];
    if constexpr (LayoutPolicy::is_freq_fast) {
      if (!resident_freq_ && exec_.nactive() > 0 && !s.tasks.empty()) {
        if (!exec_.transpose_in_place(static_cast<real*>(arena_.ptr(r_state_)), static_cast<int64_t>(p_->ncase) * p_->npoint, p_->mdc, p_->msc, true,
                                      err)) {
          exec_.latch_fatal("cuda: transpose to freq failed before sweep (" + (err ? *err : std::string("unknown")) + ")");
          return false;
        }
        resident_freq_ = true;
      }
    }
    if (cfg_.trace) {
      if (!ok(cudaMemset(arena_.ptr(r_writer_), 0xFF, arena_.bytes(r_writer_)), "trace reset", err)) return false;
      const int64_t n = static_cast<int64_t>(p_->ncase) * static_cast<int64_t>(s.tasks.size()) * 4;
      if (n > 0) {
        const int32_t ht = exec_.helper_threads();
        fill_i32_kernel<<<static_cast<unsigned>((n + ht - 1) / ht), static_cast<unsigned>(ht)>>>(
            static_cast<int32_t*>(arena_.ptr(r_trace_)), n, kProducerNoRead);
        if (!ok(cudaGetLastError(), "trace fill", err)) return false;
      }
      exec_.metrics_mut().debug_launches += 2;
    }
    UnifiedSweepStats ust;
    if (!exec_.run_sweep(sweep, views(sweep), profile_levels, &ust, err)) return false;
    st->launches = ust.launches;
    st->wall_seconds = ust.wall_seconds;
    st->level_seconds = ust.level_seconds;
    st->nlevels = ust.nlevels;
    return true;
  }

  bool download_trace(int sweep, int32_t* out, std::string* err) override {
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error());
    if (!cfg_.trace) return fail(err, "cuda: trace is off");
    ++exec_.metrics_mut().d2h_in_solve;
    const size_t bytes = static_cast<size_t>(p_->ncase) * p_->sweep[sweep].tasks.size() * 4 * sizeof(int32_t);
    return bytes == 0 || ok(cudaMemcpy(out, arena_.ptr(r_trace_), bytes, cudaMemcpyDeviceToHost), "download trace", err);
  }

  bool download(float* state, std::string* err) override {
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error());
    if (!exec_.queue_verify(err)) return false;
    if constexpr (LayoutPolicy::is_freq_fast) {
      if (resident_freq_) {
        if (!exec_.transpose_in_place(static_cast<real*>(arena_.ptr(r_state_)), static_cast<int64_t>(p_->ncase) * p_->npoint, p_->mdc, p_->msc, false,
                                      err)) {
          exec_.latch_fatal("cuda: transpose to dir failed before download (" + (err ? *err : std::string("unknown")) + ")");
          return false;
        }
        resident_freq_ = false;
      }
    }
    return ok(cudaMemcpy(state, arena_.ptr(r_state_), arena_.bytes(r_state_), cudaMemcpyDeviceToHost), "download state", err);
  }

  bool counters(unsigned long long out[kNumCounters], std::string* err) override {
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error());
    unsigned long long all[kNumCounters + kWitWords];
    if (!ok(cudaMemcpy(all, arena_.ptr(r_counters_), sizeof all, cudaMemcpyDeviceToHost), "download counters", err)) return false;
    std::memcpy(out, all, kNumCounters * sizeof(unsigned long long));
    rep_.witness_tasks = all[kNumCounters + kWitTasks];
    rep_.witness_unpoisoned_tasks = all[kNumCounters + kWitDirty];
    return exec_.download_xstats(err);
  }

  BackendReport report() const override {
    BackendReport r = rep_;
    const UnifiedExecMetrics& m = exec_.metrics();
    r.device = m.caps.description();
    r.arena_table = arena_.table(p_ ? p_->budget_bytes : 0);
    r.arena_bytes = arena_.planned_bytes();
    r.arena_allocations = arena_.allocations();
    r.arena_late_requests = arena_.late_requests();
    r.slots = m.slots;
    r.slot_high_water = m.slot_high_water;
    r.threads_per_block = m.threads_per_block;
    r.seconds_context = m.seconds_context;
    r.seconds_first_launch = m.seconds_first_launch;
    r.debug_launches = m.debug_launches;
    r.debug_d2h_transfers = m.debug_d2h_transfers;
    r.canary_checks = m.canary_checks;
    r.executor = m.executor;
    r.mapping = m.mapping;
    r.layout = m.layout;
    r.queue_succ = m.queue_succ;
    r.workers = m.workers;
    r.blocks = m.blocks;
    r.residency_blocks = m.residency_blocks;
    r.smem_bytes = m.smem_bytes;
    r.seconds_graph_build = m.seconds_graph_build;
    r.seconds_graph_update = m.seconds_graph_update;
    r.graph_nodes = m.graph_nodes;
    r.graph_device_bytes = m.graph_device_bytes;
    r.seconds_transpose = m.seconds_transpose;
    r.transposes = m.transposes;
    r.transpose_bytes = m.transpose_bytes;
    r.h2d_after_create = m.h2d_after_create;
    r.d2h_in_solve = m.d2h_in_solve;
    r.queue_tasks = m.queue_tasks;
    r.queue_atomics = m.queue_atomics;
    r.queue_empty_polls = m.queue_empty_polls;
    r.queue_sweeps = m.queue_sweeps;
    r.queue_failures = m.queue_failures;
    r.queue_first_error = m.queue_first_error;
    return r;
  }

  void destroy() override {
    exec_.destroy_graphs();
    arena_.release();
    created_ = false;
    resident_freq_ = false;
  }

 private:
  static bool fail(std::string* err, const std::string& why) {
    if (err) *err = why;
    return false;
  }
  static bool ok(cudaError_t e, const char* what, std::string* err) {
    if (e == cudaSuccess) return true;
    if (err) *err = std::string("cuda: ") + what + ": " + cudaGetErrorString(e);
    return false;
  }
  bool up(int region, const void* src, size_t bytes, const char* what, std::string* err) {
    return bytes == 0 || ok(cudaMemcpy(arena_.ptr(region), src, bytes, cudaMemcpyHostToDevice), what, err);
  }
  ProbeViews views(int sweep) const {
    const SweepTables& s = p_->sweep[sweep];
    ProbeViews v;
    v.state = static_cast<real*>(arena_.ptr(r_state_));
    v.tasks = static_cast<const ProbeTask*>(arena_.ptr(r_tasks_[sweep]));
    v.slots = exec_.slots_ptr();
    v.counters = static_cast<unsigned long long*>(arena_.ptr(r_counters_));
    v.npoint = p_->npoint;
    v.nbins = p_->nbins;
    v.mdc = p_->mdc;
    v.slot_stride = exec_.slot_stride();
    v.slot_guard = exec_.slot_guard();
    v.mutant = p_->mutant ? 1 : 0;
    v.msc = p_->msc;
    v.sweep = sweep;
    v.ntasks = static_cast<int32_t>(s.tasks.size());
    v.cost = p_->cost;
    v.case_seed = exec_.extra_case_dev();
    v.writer = cfg_.trace ? static_cast<int32_t*>(arena_.ptr(r_writer_)) : nullptr;
    v.trace = cfg_.trace ? static_cast<int32_t*>(arena_.ptr(r_trace_)) : nullptr;
    v.witness = cfg_.poison_witness ? static_cast<unsigned long long*>(arena_.ptr(r_counters_)) + kNumCounters : nullptr;
    return v;
  }

  const ExecConfig cfg_;
  const ProbeProblem* p_ = nullptr;
  Arena arena_;
  ExecType exec_;
  int r_state_ = -1, r_tasks_[4] = {-1, -1, -1, -1}, r_counters_ = -1, r_writer_ = -1, r_trace_ = -1;
  bool created_ = false, resident_freq_ = false;
  BackendReport rep_;
};

class CudaBackendDispatch final : public Backend {
 public:
  explicit CudaBackendDispatch(const ExecConfig& cfg) : cfg_(cfg) {}
  ~CudaBackendDispatch() override { destroy(); }
  const char* name() const override { return "cuda"; }
  bool create(const ProbeProblem& p, const float* state0, std::string* err) override {
    if (cfg_.layout == "dir") impl_.reset(new CudaProbeAdapter<DirFast>(cfg_));
    else if (cfg_.layout == "freq") impl_.reset(new CudaProbeAdapter<FreqFast>(cfg_));
    else {
      if (err) *err = "cuda: unknown layout '" + cfg_.layout + "' (dir | freq)";
      return false;
    }
    return impl_->create(p, state0, err);
  }
  bool set_active(const int32_t* cases, int32_t n, std::string* err) override { return impl_ && impl_->set_active(cases, n, err); }
  bool run_sweep(int sweep, bool profile_levels, SweepStats* st, std::string* err) override {
    return impl_ && impl_->run_sweep(sweep, profile_levels, st, err);
  }
  bool download_trace(int sweep, int32_t* out, std::string* err) override { return impl_ && impl_->download_trace(sweep, out, err); }
  bool download(float* state, std::string* err) override { return impl_ && impl_->download(state, err); }
  bool counters(unsigned long long out[kNumCounters], std::string* err) override { return impl_ && impl_->counters(out, err); }
  BackendReport report() const override { return impl_ ? impl_->report() : BackendReport(); }
  void destroy() override {
    if (impl_) impl_->destroy();
  }

 private:
  ExecConfig cfg_;
  std::unique_ptr<Backend> impl_;
};

}  // namespace

// Declared generic SMEM-resident instantiation (ADR-0006 §1): verifies 0 global slots and generic shape.
bool run_empty_pointfn_cuda_smoke(int32_t ntasks, int32_t ncase, int32_t device_ordinal, int32_t* out_slots, uint64_t* out_touched,
                                  std::string* err) {
  SweepSchedule sched[4];
  for (int s = 0; s < 4; ++s) {
    sched[s].ntasks = ntasks;
    sched[s].level_ptr = {0, ntasks};
    sched[s].max_width = ntasks;
    sched[s].rank_order.resize(static_cast<size_t>(ntasks));
    sched[s].indeg.assign(static_cast<size_t>(ntasks), 0);
    sched[s].succ_ptr.assign(static_cast<size_t>(ntasks) + 1, 0);
    sched[s].dag_proven = true;
    for (int32_t i = 0; i < ntasks; ++i) sched[s].rank_order[static_cast<size_t>(i)] = i;
    sched[s].roots = sched[s].rank_order;
  }
  UnifiedExecConfig ucfg;
  ucfg.executor = "levels";
  ucfg.mapping = "cta";
  ucfg.layout = "dir";
  ucfg.device_ordinal = device_ordinal;
  Arena arena;
  using EmptyFn = EmptyPointFn<DirFast, ActiveFpProfile>;
  CudaExecutor<EmptyFn, EmptyViews, DirFast, ActiveFpProfile> ex;
  if (!ex.plan_and_reserve(ncase, sched, ucfg, 0, 0, 0, 0, &arena, err)) return false;
  const int r_cnt = arena.reserve("touched", sizeof(unsigned long long));
  if (!arena.commit(device_alloc, device_free, nullptr, err)) return false;
  if (cudaMemset(arena.ptr(r_cnt), 0, sizeof(unsigned long long)) != cudaSuccess) {
    if (err) *err = "cuda: memset touched failed";
    return false;
  }
  EmptyViews v;
  v.touched = static_cast<unsigned long long*>(arena.ptr(r_cnt));
  if (!ex.upload_and_finalize(nullptr, kCanaryBits, [&](int) { return v; }, err)) return false;
  UnifiedSweepStats st;
  if (!ex.run_sweep(0, v, false, &st, err)) return false;
  unsigned long long touched = 0;
  if (cudaMemcpy(&touched, arena.ptr(r_cnt), sizeof touched, cudaMemcpyDeviceToHost) != cudaSuccess) {
    if (err) *err = "cuda: download touched failed";
    return false;
  }
  if (out_slots) *out_slots = ex.nslots();
  if (out_touched) *out_touched = touched;
  ex.destroy_graphs();
  arena.release();
  return true;
}

std::unique_ptr<Backend> make_cuda_backend(const ExecConfig& cfg, std::string*) { return std::unique_ptr<Backend>(new CudaBackendDispatch(cfg)); }
std::unique_ptr<Backend> make_cuda_backend() { return make_cuda_backend(ExecConfig(), nullptr); }
bool have_cuda_backend() { return true; }

}  // namespace swg
