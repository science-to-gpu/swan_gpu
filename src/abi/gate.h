// Run-time gate on the normalized state at dispatch (design §3, §5).
// A solve is admitted to the device only if EVERY feature row its configuration can reach is
// gpu-validated. Lane m0-core ships the mechanism; no row is gpu-validated yet, so every solve takes
// the whole-solve Fortran path (fallback=cpu) or fails closed (fallback=none).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace swg {

enum class FeatureStatus { HostIo, CpuOnly, GpuImplemented, GpuValidated };
const char* feature_status_name(FeatureStatus s);

// One reachable feature row of this solve: id + the effective value that selected it.
struct GateRow {
  std::string id;      // e.g. "propagation.scheme"
  std::string value;   // e.g. "SORDUP"
  FeatureStatus status;
};

struct GateVerdict {
  bool gpu_admitted = false;
  std::vector<GateRow> rows;         // every row this solve reaches
  std::vector<std::string> blockers; // structural reasons independent of the feature table
  std::string reason;                // one line for PRINT / the run record
};

// Lookup of the integer/logical options of the normalized state (absent → false).
class OptionSource {
 public:
  virtual ~OptionSource() = default;
  virtual bool get_int(const std::string& name, int64_t* v) const = 0;
};

// A solve is admitted to the device when every reachable row has at least the status `admit_from`
// and no blocker holds. Production: gpu-validated (set by the manager with a critic-passed merge).
// A lane validates its own slice with admit_from = gpu-implemented (SWG_ADMIT=implemented, named in
// the run record) — rows a lane has implemented are never admitted by default.
GateVerdict evaluate_gate(const OptionSource& opt, FeatureStatus admit_from = FeatureStatus::GpuValidated);

// The highest status a gpu-validated row of the table can have in THIS build: GpuValidated for a strict cpu build or a
// strict cuda build of a validated architecture (SWG_VALIDATED_CUDA_ARCHS); GpuImplemented for a prod build or a cuda
// build of an unvalidated architecture (src/abi/gate.cpp kValidatedCap, M1_PROMOTE_DECISION §6e).
FeatureStatus validated_cap();

}  // namespace swg
