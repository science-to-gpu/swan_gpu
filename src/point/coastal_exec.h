// Execution layer of the coastal slice: a TExec (so TSolver drives it unchanged) over the unified
// executors with CoastalPointFn and CViews (ADR-0006 §1). Layout: DirFast (the canonical SWAN layout);
// stationary runs only (no AC1, no boundary scatter) — create_coastal() refuses anything else.
#pragma once
#include <cstdint>
#include <memory>
#include <string>

#include "point/coastal_case.h"
#include "point/texec.h"

namespace swg {

class CExec : public TExec {
 public:
  bool create(const TExecSpec&, std::string* err) override {
    if (err) *err = "coastal executor: create_coastal() is required";
    return false;
  }
  // arena, upload of the transport tables of spec.tab and of the coastal tables (borrowed until destroy)
  virtual bool create_coastal(const TExecSpec& spec, const CTables& ct, std::string* err) = 0;
  // ADDDIS target columns of one case: [nx][npoint] (CTables::xcol_j names the COMPDA column of each)
  virtual bool download_xcols(int32_t icase, real* xcols, std::string* err) = 0;
  // ... and their upload (V2 resynchronisation; a solve zeroes them at every iteration start)
  virtual bool upload_xcols(int32_t icase, const real* xcols, std::string* err) = 0;
  // coastal counters of one resident case, or summed over all cases (icase < 0)
  virtual bool coastal_counters(int32_t icase, unsigned long long out[kCNumCounters], std::string* err) = 0;
  // D1 single-task replay on case 0 (p.stop_after = kPh* / kCPh*): AC2 rows of the stencil and the own
  // point's columns and xcols in, the own AC2 row, columns, xcols, workspace and counters out.
  virtual bool replay_coastal(const TTask& t, const TParams& p, real* ac2, real* cols, real* xcols, real* slot, unsigned long long cnt[kTNumCounters],
                              unsigned long long ccnt[kCNumCounters], std::string* err) = 0;
  bool replay_task(const TTask&, const TParams&, real*, const real*, real*, real*, unsigned long long*, std::string* err) override {
    if (err) *err = "coastal executor: use replay_coastal()";
    return false;
  }
  virtual int32_t slot_reals() const = 0;
};

std::unique_ptr<CExec> make_cexec_cpu();
std::unique_ptr<CExec> make_cexec_cuda();  // nullptr when built without cuda
// Executors with the gate-mutant arms (CoastalPointFn<..., true>): defined ONLY by the validation-only libraries
// swg_coastal_val / swg_coastal_val_prod (cmake/coastal_targets.cmake), linked into the val/ DSOs and the coastal
// test tools. Weak: unresolved (null) in every release object and DSO, so a mutant request there fails closed.
__attribute__((weak)) std::unique_ptr<CExec> make_cexec_cpu_mut();
__attribute__((weak)) std::unique_ptr<CExec> make_cexec_cuda_mut();

// The coastal executor of a backend; mutants = true selects the validation-only mutant build or fails closed.
inline std::unique_ptr<CExec> make_cexec(const std::string& backend, bool mutants, std::string* err) {
  if (backend != "cuda" && backend != "cpu") {
    if (err) *err = "coastal slice: unknown backend '" + backend + "'";
    return nullptr;
  }
  if (mutants) {
    auto* f = backend == "cuda" ? &make_cexec_cuda_mut : &make_cexec_cpu_mut;
    if (!f) {
      if (err) *err = "coastal slice: gate mutants are compiled out of this build (validation-only swg_coastal_val not linked)";
      return nullptr;
    }
    std::unique_ptr<CExec> e = (*f)();
    if (!e && err) *err = "coastal slice: no " + backend + " mutant executor in this build";
    return e;
  }
  std::unique_ptr<CExec> e = backend == "cuda" ? make_cexec_cuda() : make_cexec_cpu();
  if (!e && err) *err = "coastal slice: no " + backend + " executor in this build";
  return e;
}

// Per-option memory budget of the coastal slice: the transport budget plus the coastal tables, the
// ADDDIS columns and the larger workspace slots (bounded by the widest level).
uint64_t coastal_budget_bytes(int32_t ncase, int32_t npoint, int32_t mdc, int32_t msc, int32_t nx, int32_t ws_reals, int32_t max_width);

}  // namespace swg
