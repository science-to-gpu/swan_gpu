// Transactional hosted session for the OPTG=5 unstructured mesh executor (lane stage2-host-abi-wire, M-S2W2).
#include "abi/unstruct_session.h"

#include <cmath>
#include <cstdio>
#include <cstring>

#include "abi/gate.h"
#include "abi/hooks.h"
#include "abi/swg.h"
#include "core/policy.h"
#include "unstruct/unstruct_exec.h"

namespace swg {
namespace {

std::string num_str(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.6g", v);
  return b;
}

const char* unstruct_counter_name(int32_t i) {
  using namespace swg::unstruct;
  switch (i) {
    case kUnsCntTasks: return "tasks";
    case kUnsCntCellsProcessed: return "cells_processed";
    case kUnsCntCellsCycled: return "cells_cycled";
    case kUnsCntIdtotZero: return "idtot_zero";
    case kUnsCntPivotGuard: return "pivot_guard";
    case kUnsCntNegBins: return "neg_bins";
    case kUnsCntRescaledRows: return "rescaled_rows";
    case kUnsCntPhilimUp: return "philim_up";
    case kUnsCntPhilimDown: return "philim_down";
    case kUnsCntWindp3Clamp: return "windp3_clamp";
    case kUnsCntEmaxRescale: return "emax_rescale";
    case kUnsCntQbZero: return "qb_zero";
    case kUnsCntQbPartial: return "qb_partial";
    case kUnsCntQbOne: return "qb_one";
    case kUnsCntTriadActive: return "triad_active";
    case kUnsCntTriadSkipped: return "triad_skipped";
    case kUnsCntSnl2Active: return "snl2_active";
    case kUnsCntSnl2Skipped: return "snl2_skipped";
    case kUnsCntCadCflClamp: return "cad_cfl_clamp";
    case kUnsCntCasCflClamp: return "cas_cfl_clamp";
    case kUnsCntUncovered: return "uncovered";
    default: return "unknown";
  }
}

bool read_i32_or_logical(const EntrySource& src, const char* name, int32_t* out) {
  EntryMeta m;
  const void* p = src.find(name, &m);
  uint64_t count = 0, bytes = 0;
  if (!p || !entry_extent(m, &count, &bytes, nullptr) || count != 1 ||
      (m.dtype != SWG_I32 && m.dtype != SWG_LOGICAL)) {
    return false;
  }
  std::memcpy(out, p, 4);
  return true;
}

bool read_f32_scalar(const EntrySource& src, const char* name, float* out) {
  EntryMeta m;
  const void* p = src.find(name, &m);
  uint64_t count = 0, bytes = 0;
  if (!p || !entry_extent(m, &count, &bytes, nullptr) || count != 1 || m.dtype != SWG_F32) {
    return false;
  }
  std::memcpy(out, p, 4);
  return true;
}

bool read_text_entry(const EntrySource& src, const char* name, std::string* out) {
  EntryMeta m;
  const void* p = src.find(name, &m);
  uint64_t count = 0, bytes = 0;
  if (!p || !entry_extent(m, &count, &bytes, nullptr) || m.dtype != SWG_CHAR || m.rank != 1) {
    return false;
  }
  out->assign(static_cast<const char*>(p), static_cast<size_t>(bytes));
  return true;
}

}  // namespace

const std::vector<const char*>& unstruct_state_map_names() {
  static const std::vector<const char*> kNames = {
      "MDC", "MSC", "MCGRD", "MCMVAR", "NVERTS",
      "JDP2", "JHS", "JUBOT", "JPBOT", "JQB", "JURSEL", "JBIPH", "JUSTAR", "JDHS", "JDTM",
  };
  return kNames;
}

UnstructSession& UnstructSession::get() {
  static UnstructSession s;
  return s;
}

void UnstructSession::drop() {
  staged_ = unstruct::UnstructState{};
  case_ = unstruct::UnstructCase{};
  have_case_ = false;
  have_state_ = false;
}

void UnstructSession::not_on_device(const void* owner) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ != nullptr && owner_ != owner) return;
  drop();
  owner_ = nullptr;
}

void UnstructSession::release(const void* owner) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ == owner) {
    drop();
    owner_ = nullptr;
  }
}

bool UnstructSession::admit(const void* owner, const EntrySource& src, std::string* why, bool* busy,
                             bool release_only) {
  std::lock_guard<std::mutex> lock(mu_);
  if (busy) *busy = false;
  if (owner_ != nullptr && owner_ != owner) {
    if (busy) *busy = true;
    if (why) *why = "unstruct session: another live handle owns the device solve";
    return false;
  }
  auto refuse = [&](const std::string& msg) {
    if (why) *why = msg;
    return false;
  };
  // Defense-in-depth (L0364, lane v24-unstruct-promo): outside SWG_ADMIT=implemented validation (release builds have no
  // hooks object) the session admits ONLY the promoted release scope (unstruct_release_admissible: load_unstruct_case
  // AND unstruct_release_scope, src/unstruct/unstruct_case.h); every other OPTG=5 combination stays gpu-implemented.
  // The caller's release_only flag can only narrow admission. The hosted gate (features.yaml grid.type=unstructured,
  // gate.cpp) still refuses every OPTG=5 release create while that row is gpu-implemented; this is the second lock.
  bool release = release_only;
  {
    ValidationHooks vh;
    if (!validation_hooks(&vh) || !vh.admit_implemented) release = true;
  }
  // a release create is admitted only by the strict FP profile on a validated CUDA architecture (gate.cpp
  // kValidatedCap == GpuValidated); prod / unvalidated-arch builds keep refusing here as well as at the gate
  if (release && validated_cap() != FeatureStatus::GpuValidated) {
    return refuse("unstruct session is gpu-implemented (release requires gpu-validated; fp_profile=" +
                  std::string(ActiveFpProfile::name()) + " or CUDA arch not validated)");
  }

  // Refuse non-solve stages (e.g. SwanIEMsrfbeat dispatch seam).
  std::string stage;
  if (read_text_entry(src, "SWG.STAGE", &stage) && stage != "SOLVE") {
    return refuse("unstruct session: non-solve stage '" + stage + "'");
  }

  int32_t optg = 0;
  if (!read_i32_or_logical(src, "OPTG", &optg) || optg != 5) {
    return refuse("unstruct session: OPTG != 5");
  }

  // Host-side PRINT/diagnostic parity guards (SwanCompUnstruc.ftn90:1398-1460 prints extra lines for ITEST >= 30).
  int32_t itest = 0, itrace = 0, lsrfb = 0, kreptx = 0;
  if (!read_i32_or_logical(src, "ITEST", &itest) || itest < 0 || itest > 1) {
    return refuse("unstruct fail-closed: ITEST not in {0, 1}");
  }
  if (!read_i32_or_logical(src, "ITRACE", &itrace) || itrace != 0) {
    return refuse("unstruct fail-closed: ITRACE != 0");
  }
  if (read_i32_or_logical(src, "LSRFB", &lsrfb) && lsrfb != 0) {
    return refuse("unstruct fail-closed: LSRFB != 0");
  }
  if (read_i32_or_logical(src, "KREPTX", &kreptx) && kreptx != 0) {
    return refuse("unstruct fail-closed: KREPTX != 0");
  }

  // Explicit fail-closed WAVAGE guard (anti-GSE SwanGSECorr, SwanTranspAc.ftn90:135): must be present, finite, and 0.
  float wavage = 0.0f;
  if (!read_f32_scalar(src, "WAVAGE", &wavage)) {
    return refuse("unstruct fail-closed: WAVAGE missing from normalized state");
  }
  if (!std::isfinite(wavage) || wavage != 0.0f) {
    return refuse("unstruct fail-closed: WAVAGE must be finite 0 (anti-GSE SwanGSECorr not admitted)");
  }

  // Load case, validate all options, cross-check UNS.SWPMASK, build & verify RAW+WAR DAG, and build host tables.
  unstruct::UnstructCase uc;
  if (!unstruct::load_unstruct_case(src, &uc, why)) {
    return false;
  }
  // release: the promoted scope on the loaded case (options + the state this create starts from). UnstructSession has
  // no warm generation reuse: every create (every nonstationary step) reloads the spec, so the state scope always runs
  // on the COMPDA / AC2 the solve actually reads.
  if (release && !unstruct::unstruct_release_scope(uc, why)) {
    return false;
  }

  // Belt-and-suspenders check on loaded params before committing session ownership.
  if (!uc.p.have_wavage || !std::isfinite(uc.p.wavage) || uc.p.wavage != real(0.0f)) {
    return refuse("unstruct fail-closed: loaded WAVAGE not finite 0");
  }

  case_ = std::move(uc);
  staged_ = unstruct::UnstructState{};
  have_case_ = true;
  have_state_ = false;
  owner_ = owner;
  return true;
}

bool UnstructSession::solve(const void* owner, int64_t dispatch, UnstructOutcome* out) {
  std::lock_guard<std::mutex> lock(mu_);
  (void)dispatch;
  *out = UnstructOutcome{};
  if (owner_ != owner) {
    out->why = "unstruct session: this handle does not own the pending solve";
    return false;
  }
  auto abandon = [&](const std::string& why) {
    out->solved = false;
    out->why = why;
    drop();
    return false;
  };
  if (!have_case_) return abandon("unstruct session: no admitted case");

  // Release objects read no environment variable: backend override comes only from ValidationHooks.
  ValidationHooks vh;
  validation_hooks(&vh);
  const bool have_cuda = unstruct::unstruct_cuda_available();
  std::string backend = vh.m1pos_backend.empty() ? (have_cuda ? "cuda" : "cpu") : vh.m1pos_backend;
  if (backend != "cpu" && backend != "cuda") {
    return abandon("validation hook SWG_BACKEND must be cpu or cuda, got '" + backend + "'");
  }
  if (backend == "cuda" && !have_cuda) {
    return abandon("validation hook SWG_BACKEND=cuda but this build has no cuda backend");
  }
  if (!vh.mutant.empty()) {
    return abandon("validation hook: mutant '" + vh.mutant + "' not supported by unstruct session");
  }
  out->backend = backend;

  std::string hooks;
  auto add_hook = [&](const std::string& h) { hooks += (hooks.empty() ? "\"" : ",\"") + h + "\""; };
  if (!vh.m1pos_backend.empty()) add_hook("backend-" + vh.m1pos_backend);

  // Transactional solve into owned staged_ buffers: host AC2/COMPDA remain 100% untouched until swg_sync(SWG_TO_HOST).
  unstruct::UnstructState st = unstruct::make_initial_state(case_);
  unstruct::UnstructRunOpts ropts;
  unstruct::UnstructSolveStats stats;
  std::string err;
  const bool ok = (backend == "cuda")
                      ? unstruct::unstruct_solve_cuda(case_, &st, ropts, &stats, &err)
                      : unstruct::unstruct_solve_cpu(case_, &st, ropts, &stats, &err);
  if (!ok) {
    return abandon(err.empty() ? "unstruct solver failed" : err);
  }
  if (stats.counters[unstruct::kUnsCntUncovered] != 0ull) {
    return abandon("unstruct solver hit uncovered guard (" +
                   std::to_string(stats.counters[unstruct::kUnsCntUncovered]) + " events)");
  }

  out->log.reserve(stats.log.size());
  for (const auto& r : stats.log) {
    TIterRecord rec{};
    rec.iter = r.iter;
    rec.accur = r.accur;
    rec.wetgrd = r.nwetp;
    rec.iaccur = r.npacc;
    out->log.push_back(rec);
  }

  std::string j = "{\"slice\":\"unstruct\",\"backend\":\"" + backend + "\",\"fp_profile\":\"" +
                  std::string(ActiveFpProfile::name()) + "\",\"nverts\":" + std::to_string(case_.p.nverts) +
                  ",\"ncells\":" + std::to_string(case_.p.ncells) + ",\"nsweep\":" +
                  std::to_string(case_.p.nsweep) + ",\"max_level_width\":" +
                  std::to_string(case_.max_level_width) + ",\"iterations\":" + std::to_string(out->log.size()) +
                  ",\"accur\":[";
  for (size_t i = 0; i < out->log.size(); ++i) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f", static_cast<double>(out->log[i].accur));
    j += (i ? "," : "") + std::string(b);
  }
  j += "],\"wall_ms\":" + num_str(stats.wall_ms) + ",\"counters\":{";
  for (int32_t i = 0; i < unstruct::kUnsNumCounters; ++i) {
    j += std::string(i ? ",\"" : "\"") + unstruct_counter_name(i) + "\":" + std::to_string(stats.counters[i]);
  }
  j += "},\"test_hooks\":[" + hooks + "]}";

  staged_ = std::move(st);
  have_state_ = true;
  out->solved = true;
  out->json = std::move(j);
  return true;
}

bool UnstructSession::to_host(const void* owner, float* ac2, float* compda, std::string* err) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ != owner) {
    if (err) *err = "unstruct session: this handle does not own the solved state";
    return false;
  }
  if (!have_case_ || !have_state_) {
    if (err) *err = "unstruct session: no solved state to hand over";
    return false;
  }
  if (!ac2 || !compda) {
    if (err) *err = "unstruct session: null host buffer";
    return false;
  }
  const size_t n_ac2 = static_cast<size_t>(case_.p.nverts) * static_cast<size_t>(case_.p.nb);
  const size_t n_cda = static_cast<size_t>(case_.p.nverts) * static_cast<size_t>(case_.p.mcmvar);
  if (staged_.ac2.size() != n_ac2 || staged_.compda.size() != n_cda) {
    if (err) *err = "unstruct session: staged buffer size mismatch";
    drop();
    return false;
  }
  // Commit both host buffers only after every precondition is verified.
  std::memcpy(compda, staged_.compda.data(), n_cda * sizeof(float));
  std::memcpy(ac2, staged_.ac2.data(), n_ac2 * sizeof(float));
  drop();
  return true;
}

}  // namespace swg
