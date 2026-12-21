// Unified M1-POS / M1-POS+ Executor interface (lane m1b-m1pos-integrate, ADR-0006 §§1, 3).
// Wraps CpuExecutor / CudaExecutor over M1PosPointFn<DirFast, ActiveFpProfile, DefaultProfile, kMutants, kMode>.
// Compile-time mutant isolation: make_m1pos_exec_*_mut are weak symbols defined ONLY in swg_m1pos_val[_prod].
#pragma once
#include <cstdint>
#include <memory>
#include <string>

#include "phys/xnl/xnl_plan_contract.h"
#include "point/m1pos_case.h"
#include "point/texec.h"

namespace swg {

using M1PosXnlEvalFn = phys::xnl::XnlPlanStatus (*)(const phys::xnl::XnlHoistLaunchArgs& args, void* backend_ctx,
                                                    void* stream_or_null, std::string* err);

enum class M1Qtl2Mode : int32_t {
  Auto = 0,         // Precompute stored DCTA QTL2 on device when <= 256 MiB and within budget; else OTF fallback
  ForceStored = 1,  // Force stored DCTA QTL2 (fails closed via arena_.admit if over budget/VRAM)
  ForceOtf = 2,     // Force on-the-fly wet-point DCTA QTL2 regeneration (0 stored QTL2 VRAM)
};

struct M1PosExecOptions {
  int32_t canary = kM1CanaryNone;
  bool frozen_p = true;
  int32_t adddis_path = kM1AdddisPathAuto;
  int32_t nforcing = 1;  // 1 = shared forcing (stride 0), ncase = distinct per-case forcing (P2 B=8)
  int32_t ndepth = 1;    // 1 = shared depth tables (stride 0), ncase = distinct per-case depth epochs (Stage-21 v4 G=B)
  M1Qtl2Mode qtl2_mode = M1Qtl2Mode::Auto;
};

// Raw host-buffer descriptors for zero-sync pinned async uploads into slot `icase` (Stage-21 v4 pipeline).
struct M1PosDepthSlotUpload {
  uint64_t sched_token = 0;
  int32_t npoint = 0, mdc = 0, msc = 0, ncols_dev = 0;
  int32_t max_sector_dirs = 0;
  int32_t ntasks[4] = {0, 0, 0, 0};
  const real* dep2 = nullptr;          // [npoint]
  const real* kwave = nullptr;         // [npoint * msc]
  const real* cgo = nullptr;           // [npoint * msc]
  const real* sinh2 = nullptr;         // [npoint * msc]
  const real* cloc = nullptr;          // [npoint * msc] or nullptr
  const real* cgo_div_cloc = nullptr;  // [npoint * msc] or nullptr
  const uint8_t* conv_mask = nullptr;  // [npoint]
  const SbotEntry* sbot = nullptr;     // [sbot_count] or nullptr
  size_t sbot_count = 0;
  const real* frcoef = nullptr;        // [frcoef_count] or nullptr
  size_t frcoef_count = 0;
  const real* lta_qtl2 = nullptr;      // [lta_count] or nullptr
  size_t lta_count = 0;
  const TTaskGeom* geom[4] = {nullptr, nullptr, nullptr, nullptr};
  const TTaskState* tstate[4] = {nullptr, nullptr, nullptr, nullptr};
};

struct M1PosForcingUpload {
  const M1PosWPoint* wpt = nullptr;    // [npoint]
  const real* dirdis = nullptr;        // [npoint * mdc]
  const real* fz_halfp = nullptr;      // [npoint * msc] or nullptr
  const real* fz_f2pow = nullptr;      // [npoint * msc] or nullptr
  const real* fz_fac2 = nullptr;       // [npoint * msc] or nullptr
};

class M1PosExec : public TExec {
 public:
  bool create(const TExecSpec&, std::string* err) override {
    if (err) *err = "m1pos executor: create_m1pos() is required";
    return false;
  }
  virtual bool create_m1pos(const TExecSpec& spec, const M1PosTables& tab, const M1PosExecOptions& opt, std::string* err) = 0;
  // Upload per-case forcing-epoch tables (valid for 0 <= icase < nforcing)
  virtual bool upload_forcing(int32_t icase, const M1PosForcing& f, std::string* err) = 0;
  // Upload per-case depth-epoch tables into slot icase (valid for 0 <= icase < ndepth; requires matching sched_token)
  virtual bool upload_depth_slot(int32_t, const M1PosTables&, std::string* err) { return unsupported(err, "upload_depth_slot"); }
  // Stage-21 stream/rebind/async CUDA hooks (implemented identically by CudaM1PosExec<false> & CudaM1PosExec<true>)
  virtual bool create_m1pos_rebindable(const TExecSpec&, const M1PosTables&, const M1PosExecOptions&, int32_t, std::string* err) {
    return unsupported(err, "create_m1pos_rebindable");
  }
  virtual bool rebind_tables(const M1PosTables&, std::string* err) { return unsupported(err, "rebind_tables"); }
  virtual bool bind_thread(std::string* err) const { return unsupported(err, "bind_thread"); }
  virtual bool sync_exec_stream(std::string* err) const { return unsupported(err, "sync_exec_stream"); }
  virtual bool clear_state(std::string* err) { return unsupported(err, "clear_state"); }
  virtual bool upload_state_sparse(int32_t, const int32_t*, const real*, int32_t, std::string* err) {
    return unsupported(err, "upload_state_sparse");
  }
  virtual bool upload_state_sparse_async(int32_t, const int32_t*, const real*, int32_t, std::string* err) {
    return unsupported(err, "upload_state_sparse_async");
  }
  virtual bool upload_depth_slot_ptrs(int32_t, const M1PosDepthSlotUpload&, bool, std::string* err) {
    return unsupported(err, "upload_depth_slot_ptrs");
  }
  virtual bool upload_forcing_ptrs(int32_t, const M1PosForcingUpload&, bool, std::string* err) {
    return unsupported(err, "upload_forcing_ptrs");
  }
  virtual bool upload_m1cols_async(int32_t, const real*, std::string* err) { return unsupported(err, "upload_m1cols_async"); }
  virtual bool roi_view(int32_t, int32_t, int32_t, int32_t, void**, const float**, const float**, const float**, const float**,
                        const float**, std::string* err) const {
    return unsupported(err, "roi_view");
  }
  // Upload/download all ncols_dev device columns for one case: [ncols_dev][npoint]
  virtual bool upload_m1cols(int32_t icase, const real* cols, std::string* err) = 0;
  virtual bool download_m1cols(int32_t icase, real* cols, std::string* err) = 0;
  // Update per-iteration params (PRECOR iter-1 overrides / iter-2 restore) for all active cases
  virtual bool set_iter_params(int32_t iter, const TParams& tp, const M1PosParams& mp, std::string* err) = 0;
  // Counters for one case (icase >= 0) or summed across all cases (icase < 0)
  virtual bool m1_counters(int32_t icase, unsigned long long out[kM1NumCounters], std::string* err) = 0;
  virtual void set_options(const M1PosExecOptions& opt) = 0;
  virtual int32_t ncols_dev() const = 0;
  virtual int32_t slot_reals() const = 0;
  virtual M1PosMode mode() const = 0;
  virtual int32_t ndepth() const { return 1; }
  virtual uint64_t graph_updates() const { return 0; }
  virtual uint64_t graph_rebuilds() const { return 0; }
  virtual bool stored_qtl2_active() const { return false; }
  virtual bool no_dia_active() const { return false; }
  virtual bool smem_tile_active() const { return false; }
  // ADR-0008 hoisted XNL (IQUAD=51/52/53) diagnostics & test/integration hooks
  virtual bool xnl_memnl4_active() const { return false; }
  virtual uint64_t xnl_generation() const { return 0; }
  virtual uint32_t xnl_crown_events() const { return 0u; }
  virtual uint64_t xnl_plan_device_bytes() const { return 0ull; }
  virtual bool set_xnl_crown_mutant(int32_t, std::string* err) { return unsupported(err, "set_xnl_crown_mutant"); }
  virtual void set_xnl_force_stale_gen(bool) {}
  virtual void set_xnl_eval_hook(M1PosXnlEvalFn, void*) {}

  // Base TExec methods not applicable to stationary M1-POS
  bool upload_cols(int32_t, const real*, std::string* err) override { return unsupported(err, "upload_cols (use upload_m1cols)"); }
  bool set_case_state(int32_t, const CaseState&, bool, std::string* err) override { return unsupported(err, "set_case_state"); }
  bool get_case_state(int32_t, CaseState*, std::string* err) override { return unsupported(err, "get_case_state"); }
  bool copy_ac1(std::string* err) override { return unsupported(err, "copy_ac1"); }
  bool scatter(int32_t, const int32_t*, const real*, int32_t, std::string* err) override { return unsupported(err, "scatter"); }
  bool replay_task(const TTask&, const TParams&, real*, const real*, real*, real*, unsigned long long*, std::string* err) override {
    return unsupported(err, "replay_task");
  }

  // ADR-0009 §2. Borrow the contiguous [case][point][bin] and
  // [case][column][point] arrays on the executor stream. Read-only,
  // invalidated by destroy. CPU and mock executors have no device view.
  virtual bool device_state(const real*& ac2, const real*& cols, void*& stream, std::string* err) const {
    ac2 = cols = nullptr;
    stream = nullptr;
    return unsupported(err, "device_state");
  }

 protected:
  static bool unsupported(std::string* err, const char* what) {
    if (err) *err = std::string("m1pos executor: ") + what + " is not supported";
    return false;
  }
};

std::unique_ptr<M1PosExec> make_m1pos_exec_cpu(M1PosMode mode);
std::unique_ptr<M1PosExec> make_m1pos_exec_cuda(M1PosMode mode);  // nullptr when built without CUDA

// Validation-only mutant executors (M1PosPointFn<..., true, mode>): defined ONLY by swg_m1pos_val[_prod].
// Weak: unresolved (null) in release swgcore/swgcore_prod and libswg_host[_prod].so -> mutant request fails closed!
__attribute__((weak)) std::unique_ptr<M1PosExec> make_m1pos_exec_cpu_mut(M1PosMode mode);
__attribute__((weak)) std::unique_ptr<M1PosExec> make_m1pos_exec_cuda_mut(M1PosMode mode);

inline std::unique_ptr<M1PosExec> make_m1pos_exec(const std::string& backend, M1PosMode mode, bool mutants, std::string* err) {
  if (backend != "cuda" && backend != "cpu") {
    if (err) *err = "m1pos: unknown backend '" + backend + "'";
    return nullptr;
  }
  if (mutants) {
    auto* f = (backend == "cuda") ? &make_m1pos_exec_cuda_mut : &make_m1pos_exec_cpu_mut;
    if (!f) {
      if (err) *err = "m1pos: gate mutants are compiled out of this build (validation-only swg_m1pos_val not linked)";
      return nullptr;
    }
    std::unique_ptr<M1PosExec> e = (*f)(mode);
    if (!e && err) *err = "m1pos: no " + backend + " mutant executor in this build";
    return e;
  }
  std::unique_ptr<M1PosExec> e = (backend == "cuda") ? make_m1pos_exec_cuda(mode) : make_m1pos_exec_cpu(mode);
  if (!e && err) *err = "m1pos: no " + backend + " executor in this build";
  return e;
}

}  // namespace swg
