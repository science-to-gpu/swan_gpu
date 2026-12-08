// CPU backend adapter over unified CpuExecutor<ProbePointFn<Layout, ActiveFpProfile>> (ADR-0006 §1).
// Preserves all M0 probe / m1a-exec Backend API contracts with compile-time DirFast / FreqFast views.
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "backend/exec_limits.h"
#include "core/arena.h"
#include "core/executor.h"

namespace swg {
namespace {

void* host_alloc(uint64_t bytes, void*) { return std::aligned_alloc(256, (bytes + 255) / 256 * 256); }
void host_free(void* p, void*) { std::free(p); }

double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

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
class CpuProbeAdapter final : public Backend {
 public:
  explicit CpuProbeAdapter(const ExecConfig& cfg) : cfg_(cfg) {}
  ~CpuProbeAdapter() override { destroy(); }
  const char* name() const override {
    return cfg_.executor == "serial" ? "cpu-serial" : (cfg_.executor == "shuffled" ? "cpu-shuffled" : "cpu-topo");
  }

  bool create(const ProbeProblem& p, const float* state0, std::string* err) override {
    const double t0 = now();
    p_ = &p;
    ExecShape sh;
    if (!exec_shape(p, cfg_.executor == "topo", p.dag_mutant, kSlotGuard, &sh, err)) return false;

    SweepSchedule sched[4];
    for (int s = 0; s < 4; ++s) to_sweep_schedule(p.sweep[s], &sched[s]);

    UnifiedExecConfig ucfg;
    ucfg.executor = cfg_.executor;
    ucfg.mapping = "thread";
    ucfg.layout = LayoutPolicy::name();
    ucfg.max_slots = cfg_.max_slots;
    ucfg.seed = cfg_.seed;
    ucfg.allow_zero_capacity = false;

    auto reg = [&](int* id, const char* nm, int64_t count, int64_t elem) {
      uint64_t bytes = 0;
      if (!region_bytes(count, elem, nm, &bytes, err)) return false;
      *id = arena_.reserve(nm, bytes);
      return true;
    };
    const int64_t inst = sh.inst > 0 ? sh.inst : 1;
    if (!reg(&r_state_, "state AC2[B][k][bin]", sh.state_reals, sizeof(real)) ||
        !reg(&r_counters_, "counters", kNumCounters, sizeof(unsigned long long)) ||
        !reg(&r_seeds_, "case seeds", p.ncase, sizeof(int32_t)) ||
        !reg(&r_writer_, "trace: last writer", cfg_.trace ? static_cast<int64_t>(p.ncase) * p.npoint : 1, sizeof(int32_t)) ||
        !reg(&r_trace_, "trace: producers", cfg_.trace ? inst * 4 : 1, sizeof(int32_t)))
      return false;

    if (!exec_.init(p.ncase, sched, ucfg, probe_workspace(p.nbins), kSlotGuard, 2 * p.nbins, p.dag_mutant, &arena_, err)) return false;
    if (!arena_.admit(p.budget_bytes, err)) return false;
    if (!arena_.commit(host_alloc, host_free, nullptr, err)) return false;
    exec_.post_commit(&arena_, kCanaryBits);
    const double t1 = now();

    if constexpr (LayoutPolicy::is_freq_fast) {
      const double tt0 = now();
      permute_bins(state0, static_cast<real*>(arena_.ptr(r_state_)), static_cast<int64_t>(p.ncase) * p.npoint, p.mdc, p.msc, true);
      rep_.seconds_transpose += now() - tt0;
      ++rep_.transposes;
      rep_.transpose_bytes += 2ull * static_cast<uint64_t>(sh.state_bytes);
    } else {
      std::memcpy(arena_.ptr(r_state_), state0, static_cast<size_t>(sh.state_bytes));
    }
    std::memset(arena_.ptr(r_counters_), 0, kNumCounters * sizeof(unsigned long long));
    int32_t* seeds = static_cast<int32_t*>(arena_.ptr(r_seeds_));
    for (int32_t b = 0; b < p.ncase; ++b) seeds[b] = p.case_seed.empty() ? b : p.case_seed[static_cast<size_t>(b)];
    rep_.seconds_arena = t1 - t0;
    rep_.seconds_upload = now() - t1;
    return true;
  }

  bool set_active(const int32_t* cases, int32_t n, std::string* err) override { return exec_.set_active(cases, n, err); }

  bool run_sweep(int sweep, bool profile_levels, SweepStats* st, std::string* err) override {
    const SweepTables& s = p_->sweep[sweep];
    if (cfg_.trace) {
      int32_t* wr = static_cast<int32_t*>(arena_.ptr(r_writer_));
      int32_t* tr = static_cast<int32_t*>(arena_.ptr(r_trace_));
      for (int64_t i = 0; i < static_cast<int64_t>(p_->ncase) * p_->npoint; ++i) wr[i] = kProducerEntry;
      for (int64_t i = 0; i < static_cast<int64_t>(p_->ncase) * static_cast<int64_t>(s.tasks.size()) * 4; ++i) tr[i] = kProducerNoRead;
    }
    ProbeViews v = views(s, sweep);
    SerialLane lane;
    UnifiedSweepStats ust;
    if (!exec_.run_sweep(sweep, v, nullptr, profile_levels, &ust, lane, err)) return false;
    st->launches = ust.launches;
    st->wall_seconds = ust.wall_seconds;
    st->level_seconds = ust.level_seconds;
    st->nlevels = ust.nlevels;
    return true;
  }

  bool download_trace(int sweep, int32_t* out, std::string* err) override {
    if (!cfg_.trace) {
      if (err) *err = "cpu: trace is off";
      return false;
    }
    std::memcpy(out, arena_.ptr(r_trace_), static_cast<size_t>(p_->ncase) * p_->sweep[sweep].tasks.size() * 4 * sizeof(int32_t));
    return true;
  }

  bool download(float* state, std::string*) override {
    if constexpr (LayoutPolicy::is_freq_fast) {
      const double tt0 = now();
      permute_bins(static_cast<const real*>(arena_.ptr(r_state_)), state, static_cast<int64_t>(p_->ncase) * p_->npoint, p_->mdc, p_->msc, false);
      rep_.seconds_transpose += now() - tt0;
      ++rep_.transposes;
      rep_.transpose_bytes += 2ull * arena_.bytes(r_state_);
    } else {
      std::memcpy(state, arena_.ptr(r_state_), arena_.bytes(r_state_));
    }
    return true;
  }

  bool counters(unsigned long long out[kNumCounters], std::string*) override {
    std::memcpy(out, arena_.ptr(r_counters_), kNumCounters * sizeof(unsigned long long));
    return true;
  }

  BackendReport report() const override {
    BackendReport r = rep_;
    const UnifiedExecMetrics& m = exec_.metrics();
    r.device = "host cpu";
    r.arena_table = arena_.table(p_ ? p_->budget_bytes : 0);
    r.arena_bytes = arena_.planned_bytes();
    r.arena_allocations = arena_.allocations();
    r.arena_late_requests = arena_.late_requests();
    r.slots = m.slots;
    r.slot_high_water = m.slot_high_water;
    r.threads_per_block = 1;
    r.canary_checks = m.canary_checks;
    r.executor = cfg_.executor;
    r.mapping = "thread";
    r.layout = LayoutPolicy::name();
    r.witness_tasks = witness_[kWitTasks];
    r.witness_unpoisoned_tasks = witness_[kWitDirty];
    return r;
  }

  void destroy() override { arena_.release(); }

 private:
  ProbeViews views(const SweepTables& s, int sweep) {
    ProbeViews v;
    v.state = static_cast<real*>(arena_.ptr(r_state_));
    v.tasks = s.tasks.data();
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
    v.case_seed = static_cast<const int32_t*>(arena_.ptr(r_seeds_));
    v.writer = cfg_.trace ? static_cast<int32_t*>(arena_.ptr(r_writer_)) : nullptr;
    v.trace = cfg_.trace ? static_cast<int32_t*>(arena_.ptr(r_trace_)) : nullptr;
    v.witness = cfg_.poison_witness ? witness_ : nullptr;
    return v;
  }

  const ExecConfig cfg_;
  const ProbeProblem* p_ = nullptr;
  Arena arena_;
  CpuExecutor<ProbePointFn<LayoutPolicy, ActiveFpProfile>, LayoutPolicy, ActiveFpProfile> exec_;
  int r_state_ = -1, r_counters_ = -1, r_seeds_ = -1, r_writer_ = -1, r_trace_ = -1;
  unsigned long long witness_[kWitWords] = {0, 0};
  BackendReport rep_;
};

// Dispatch wrapper so unknown layout is refused at create() (matching legacy contract).
class CpuBackendDispatch final : public Backend {
 public:
  explicit CpuBackendDispatch(const ExecConfig& cfg) : cfg_(cfg) {}
  ~CpuBackendDispatch() override { destroy(); }
  const char* name() const override {
    return cfg_.executor == "serial" ? "cpu-serial" : (cfg_.executor == "shuffled" ? "cpu-shuffled" : "cpu-topo");
  }
  bool create(const ProbeProblem& p, const float* state0, std::string* err) override {
    if (cfg_.layout == "dir") impl_.reset(new CpuProbeAdapter<DirFast>(cfg_));
    else if (cfg_.layout == "freq") impl_.reset(new CpuProbeAdapter<FreqFast>(cfg_));
    else {
      if (err) *err = "cpu: unknown layout '" + cfg_.layout + "'";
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

std::unique_ptr<Backend> make_cpu_backend(const ExecConfig& cfg, std::string* err) {
  if (cfg.executor != "serial" && cfg.executor != "shuffled" && cfg.executor != "topo") {
    if (err) *err = "cpu: unknown executor '" + cfg.executor + "' (serial | shuffled | topo)";
    return nullptr;
  }
  return std::unique_ptr<Backend>(new CpuBackendDispatch(cfg));
}

std::unique_ptr<Backend> make_cpu_backend(bool shuffled, uint32_t seed) {
  ExecConfig cfg;
  cfg.executor = shuffled ? "shuffled" : "serial";
  cfg.seed = seed;
  return make_cpu_backend(cfg, nullptr);
}

std::unique_ptr<Backend> make_backend(const std::string& backend, const ExecConfig& cfg, std::string* err) {
  if (backend == "cpu") return make_cpu_backend(cfg, err);
  if (backend == "cuda") {
    if (!have_cuda_backend()) {
      if (err) *err = "backend 'cuda' is not part of this build";
      return nullptr;
    }
    return make_cuda_backend(cfg, err);
  }
  if (err) *err = "unknown backend '" + backend + "' (cpu | cuda)";
  return nullptr;
}

}  // namespace swg
