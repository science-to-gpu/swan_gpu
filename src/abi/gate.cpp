#include "abi/gate.h"

namespace swg {

const char* feature_status_name(FeatureStatus s) {
  switch (s) {
    case FeatureStatus::HostIo: return "host-io";
    case FeatureStatus::CpuOnly: return "cpu-only";
    case FeatureStatus::GpuImplemented: return "gpu-implemented";
    case FeatureStatus::GpuValidated: return "gpu-validated";
  }
  return "?";
}

namespace {

// Status of a feature row. The table mirrors features.yaml (design §5; kept identical by
// tests/m1a/check_features.py); everything not listed is cpu-only. A row says only that the VALUE is
// covered by a slice; which COMBINATIONS are covered is decided by the slice's own admission
// predicate (src/point/tcase.cpp transport_admissible, src/point/coastal_case.cpp coastal_admissible,
// src/point/m1pos_case.cpp m1pos_admissible), evaluated after the rows — a solve is admitted only if both
// agree. A lane sets gpu-implemented; gpu-validated is set by the manager with the critic-passed merge.
//
// Profile scope of gpu-validated (lane m1b-admit-promote, first promotion 0 -> 22 rows): the validation
// evidence of every gpu-validated row is the STRICT FP profile (no contraction, -fmad=false; V3 byte identity
// with pristine serial SWAN 41.51 on sm_61). A prod-profile build (SWG_FP_PROFILE_PROD: libswg_host_prod.so,
// swg-serve_prod, m1pos_admit_prod) caps every gpu-validated row at gpu-implemented until V4-PROD is ratified by
// a manager DECISION: release prod binaries keep refusing, validation prod binaries admit only under
// SWG_ADMIT=implemented.
// Arch scope (M1_PROMOTE_DECISION §6e, lane m2-post29-debt): the strict evidence is sm_61. CMakeLists.txt sets
// SWG_VALIDATED_CUDA_ARCHS_OK=1 only for a cpu build or a cuda build whose every CMAKE_CUDA_ARCHITECTURES entry is in
// SWG_VALIDATED_CUDA_ARCHS (default "61"); any other arch (e.g. sm_120) caps exactly like prod. A build that does not
// define the macro does not compile (fail closed). tests/m1a/check_features.py checks this block verbatim.
#if !defined(SWG_VALIDATED_CUDA_ARCHS_OK)
#error "SWG_VALIDATED_CUDA_ARCHS_OK must be defined by CMakeLists.txt (validated CUDA arch scope, M1_PROMOTE_DECISION 6e)"
#endif
#if (defined(SWG_FP_PROFILE_PROD) && SWG_FP_PROFILE_PROD) || !SWG_VALIDATED_CUDA_ARCHS_OK
constexpr FeatureStatus kValidatedCap = FeatureStatus::GpuImplemented;  // prod: V4-PROD not ratified; or unvalidated CUDA arch
#else
constexpr FeatureStatus kValidatedCap = FeatureStatus::GpuValidated;  // strict
#endif
struct StatusRow {
  const char* id;
  const char* value;
  FeatureStatus status;
};
// lane m1a-transport (transport only, regular grid, BSBT/SORDUP, stationary and nonstationary)
// Every row below: gpu-validated for the strict profile (lane m1b-admit-promote; prod capped by kValidatedCap).
const StatusRow kRows[] = {
    {"grid.type", "regular", FeatureStatus::GpuValidated},
    {"grid.oned", "0", FeatureStatus::GpuValidated},
    {"grid.repeating_x", "0", FeatureStatus::GpuValidated},
    {"grid.spherical", "0", FeatureStatus::GpuValidated},
    {"mode.nstatc", "0", FeatureStatus::GpuValidated},
    {"mode.nstatc", "1", FeatureStatus::GpuValidated},
    {"propagation.scheme", "PROPSC=1", FeatureStatus::GpuValidated},
    {"propagation.scheme", "PROPSC=2", FeatureStatus::GpuValidated},
    {"wind.iwind", "0", FeatureStatus::GpuValidated},
    {"whitecapping.iwcap", "0", FeatureStatus::GpuValidated},
    {"quadruplets.iquad", "0", FeatureStatus::GpuValidated},
    {"triads.itriad", "0", FeatureStatus::GpuValidated},
    {"breaking.isurf", "0", FeatureStatus::GpuValidated},
    {"friction.ibot", "0", FeatureStatus::GpuValidated},
    // lane m1b-coastal-core (combinations: src/point/coastal_case.cpp coastal_admissible)
    {"friction.ibot", "1", FeatureStatus::GpuValidated},
    {"breaking.isurf", "1", FeatureStatus::GpuValidated},
    {"quadruplets.iquad", "2", FeatureStatus::GpuValidated},
    // lane m1b-m1pos-integrate (combinations: src/point/m1pos_case.cpp m1pos_admissible)
    {"grid.spherical", "1", FeatureStatus::GpuValidated},
    {"wind.iwind", "5", FeatureStatus::GpuValidated},
    {"whitecapping.iwcap", "7", FeatureStatus::GpuValidated},
    {"triads.itriad", "1", FeatureStatus::GpuValidated},
    {"triads.itriad", "5", FeatureStatus::GpuValidated},
    // lane m3-varcf-b1/b2 (SBOT Collins/Madsen + VARFR; combinations: src/point/m1pos_case.cpp m1pos_admissible)
    {"friction.ibot", "2", FeatureStatus::GpuImplemented},
    {"friction.ibot", "3", FeatureStatus::GpuImplemented},
    {"friction.varfr", "1", FeatureStatus::GpuImplemented},
};
FeatureStatus row_status(const std::string& id, const std::string& value) {
  for (const StatusRow& r : kRows)
    if (id == r.id && value == r.value) return r.status == FeatureStatus::GpuValidated ? kValidatedCap : r.status;
  return FeatureStatus::CpuOnly;
}

std::string num(int64_t v) { return std::to_string(v); }

}  // namespace

FeatureStatus validated_cap() { return kValidatedCap; }

GateVerdict evaluate_gate(const OptionSource& opt, FeatureStatus admit_from) {
  GateVerdict g;
  auto I = [&](const char* name, int64_t dflt) {
    int64_t v = dflt;
    opt.get_int(name, &v);
    return v;
  };
  auto has = [&](const char* name) {
    int64_t v;
    return opt.get_int(name, &v);
  };
  auto row = [&](const std::string& id, const std::string& value) {
    g.rows.push_back({id, value, row_status(id, value)});
  };

  // Effective options after ERRCHK. Names are SWAN's (swmod1.ftn SWCOMM3/SWCOMM4); the value text is
  // the numeric code so that no meaning is invented here — the feature matrix maps codes to branches.
  const int64_t optg = I("OPTG", -1);
  row("grid.type", optg == 5 ? "unstructured" : (optg == 3 ? "curvilinear" : (optg == 1 ? "regular" : "OPTG=" + num(optg))));
  row("grid.oned", num(I("ONED", 0)));
  row("grid.repeating_x", num(I("KREPTX", 0)));
  row("grid.spherical", num(I("KSPHER", 0)));
  row("mode.nstatc", num(I("NSTATC", -1)));
  row("propagation.scheme", "PROPSC=" + num(I("PROPSC", -1)));
  row("wind.iwind", num(I("IWIND", -1)));
  row("whitecapping.iwcap", num(I("IWCAP", -1)));
  row("quadruplets.iquad", num(I("IQUAD", -1)));
  row("triads.itriad", num(I("ITRIAD", -1)));
  row("breaking.isurf", num(I("ISURF", -1)));
  row("friction.ibot", num(I("IBOT", -1)));
  // VARFR (logical, swanpre1.ftn:4351-4357): spatially variable friction coefficient FRCOEF = COMPDA(:,JFRC2)
  if (I("VARFR", 0) != 0) row("friction.varfr", num(I("VARFR", 0)));
  if (I("ICUR", 0) != 0) row("current.icur", num(I("ICUR", 0)));
  if (I("LSETUP", 0) != 0) row("setup.lsetup", num(I("LSETUP", 0)));
  if (I("IDIFFR", 0) != 0) row("diffraction.idiffr", num(I("IDIFFR", 0)));
  if (I("NUMOBS", 0) != 0) row("obstacles.numobs", num(I("NUMOBS", 0)));
  if (I("IVEG", 0) != 0) row("vegetation.iveg", num(I("IVEG", 0)));
  if (I("IMUD", 0) != 0) row("mud.imud", num(I("IMUD", 0)));
  if (I("IICE", 0) != 0) row("ice.iice", num(I("IICE", 0)));
  if (I("ITURBV", 0) != 0) row("turbulence.iturbv", num(I("ITURBV", 0)));
  if (I("IBRAG", 0) != 0) row("bragg.ibrag", num(I("IBRAG", 0)));
  if (I("IQCM", 0) != 0) row("qcm.iqcm", num(I("IQCM", 0)));
  if (I("LSRFB", 0) != 0) row("surfbeat.lsrfb", num(I("LSRFB", 0)));

  // Structural blockers: conditions under which the M0 schedule model itself does not apply.
  if (!has("OPTG")) g.blockers.push_back("normalized state has no OPTG");
  if (I("PARLL", 0) != 0 || I("NPROC", 1) != 1) g.blockers.push_back("distributed host (reference is the serial build)");
  if (optg != 5 && has("SLOT1.ZERO") && I("SLOT1.ZERO", 0) != 1)
    g.blockers.push_back("permanent-dry slot 1 is not all +0 at solve entry (design §4.1)");

  const bool lane_mode = admit_from != FeatureStatus::GpuValidated;
  auto admissible = [&](FeatureStatus st) {
    return st == FeatureStatus::GpuValidated || (admit_from == FeatureStatus::GpuImplemented && st == FeatureStatus::GpuImplemented);
  };
  size_t not_validated = 0;
  const GateRow* first = nullptr;
  for (const auto& r : g.rows)
    if (!admissible(r.status)) {
      if (!first) first = &r;
      ++not_validated;
    }
  const std::string level = lane_mode ? "gpu-implemented or gpu-validated (validation hook: lane validation of implemented rows)" : "gpu-validated";
  g.gpu_admitted = not_validated == 0 && g.blockers.empty();
  if (g.gpu_admitted) {
    g.reason = "all " + num(static_cast<int64_t>(g.rows.size())) + " reachable feature rows are " + level;
  } else if (!g.blockers.empty()) {
    g.reason = g.blockers.front();
  } else {
    g.reason = num(static_cast<int64_t>(not_validated)) + " of " + num(static_cast<int64_t>(g.rows.size())) +
               " reachable feature rows are not " + (lane_mode ? "gpu-implemented" : "gpu-validated") + " (first: " + first->id + "=" +
               first->value + " is " + feature_status_name(first->status) + ")";
  }
  return g;
}

}  // namespace swg
