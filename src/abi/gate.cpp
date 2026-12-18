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
    // lane m3-varcf-b1/b2 (promoted strict sm_61 L0302 after D-38-B1 closed L0289+L0300; prod/unval-arch capped by kValidatedCap)
    {"friction.ibot", "2", FeatureStatus::GpuValidated},
    {"friction.ibot", "3", FeatureStatus::GpuValidated},
    {"friction.varfr", "1", FeatureStatus::GpuValidated},
    // lane m3-stage1-seal (closing D-M5-ROWS): explicit rows for the 9 slice-validated defaults/options
    {"depth.dyndep", "0", FeatureStatus::GpuValidated},
    {"propagation.irefr", "1", FeatureStatus::GpuValidated},
    {"limiter.brescl", "1", FeatureStatus::GpuValidated},
    {"generation.igen", "3", FeatureStatus::GpuValidated},
    {"wind.idrag", "1", FeatureStatus::GpuValidated},
    {"triads.ibiph", "1", FeatureStatus::GpuValidated},
    {"breaking.ifrsrf", "0", FeatureStatus::GpuValidated},
    {"breaking.idisrf", "0", FeatureStatus::GpuValidated},
    {"friction.varfr", "0", FeatureStatus::GpuValidated},
    // lane v22-xnl-release (ADR-0008 hoisted exact 2-Ring WRT/XNL; promoted strict sm_61 + sm_120 in v2.2.0; prod/unval-arch capped by kValidatedCap)
    {"quadruplets.iquad", "51", FeatureStatus::GpuValidated},
    {"quadruplets.iquad", "52", FeatureStatus::GpuValidated},
    {"quadruplets.iquad", "53", FeatureStatus::GpuValidated},
    // lane v23-m1pos-nstat-sph / v23-release-flip (SP-B: ICOND=4 hotstart, DYNDEP=1 + ITFRE=1 SWSIP, PROPSC=3 S&L; promoted strict v2.3.0; prod/unval-arch capped by kValidatedCap)
    {"init.icond", "4", FeatureStatus::GpuValidated},
    {"depth.dyndep", "1", FeatureStatus::GpuValidated},
    {"propagation.scheme", "PROPSC=3", FeatureStatus::GpuValidated},
    {"propagation.itfre", "1", FeatureStatus::GpuValidated},
    // lane v24-unstruct-promo / v24-m1pos-komen / v24-flip-code: OPTG=5 unstructured mesh + GEN3 KOMEN (IWIND=3, IWCAP=1); promoted strict v2.4.0 (prod/unval-arch capped by kValidatedCap)
    {"grid.type", "unstructured", FeatureStatus::GpuValidated},
    {"wind.iwind", "3", FeatureStatus::GpuValidated},
    {"whitecapping.iwcap", "1", FeatureStatus::GpuValidated},
    // lane stage2-s2-session-glue (M-S2G): the 64 remaining Stage-2 structured values of the Merge #58 executor (src/s2/), hosted
    // through S2Session (4th slice; combinations: src/s2/s2_case.cpp s2_admissible + s2_prepare_hosted); gpu-implemented only
    {"grid.type", "curvilinear", FeatureStatus::GpuImplemented},
    {"grid.oned", "1", FeatureStatus::GpuImplemented},
    {"grid.repeating_x", "1", FeatureStatus::GpuImplemented},
    {"propagation.irefr", "0", FeatureStatus::GpuImplemented},
    {"propagation.itfre", "0", FeatureStatus::GpuImplemented},
    // lane v23-s2-obs-diffr / v23-release-flip (obstacles.numobs=">0" & diffraction.idiffr=1 promoted strict v2.3.0 under s2_release_scope; prod/unval-arch capped by kValidatedCap)
    {"diffraction.idiffr", "1", FeatureStatus::GpuValidated},
    {"current.icur", "1", FeatureStatus::GpuImplemented},
    {"obstacles.numobs", ">0", FeatureStatus::GpuValidated},
    {"generation.igen", "1", FeatureStatus::GpuImplemented},
    {"generation.igen", "2", FeatureStatus::GpuImplemented},
    {"generation.igen", "4", FeatureStatus::GpuImplemented},
    {"wind.iwind", "1", FeatureStatus::GpuImplemented},
    {"wind.iwind", "2", FeatureStatus::GpuImplemented},
    {"wind.iwind", "4", FeatureStatus::GpuImplemented},
    {"wind.iwind", "8", FeatureStatus::GpuImplemented},
    {"wind.idrag", "2", FeatureStatus::GpuImplemented},
    {"wind.idrag", "3", FeatureStatus::GpuImplemented},
    {"wind.idrag", "4", FeatureStatus::GpuImplemented},
    {"wind.idrag", "5", FeatureStatus::GpuImplemented},
    {"wind.idrag", "6", FeatureStatus::GpuImplemented},
    {"whitecapping.iwcap", "2", FeatureStatus::GpuImplemented},
    {"whitecapping.iwcap", "3", FeatureStatus::GpuImplemented},
    {"whitecapping.iwcap", "4", FeatureStatus::GpuImplemented},
    {"whitecapping.iwcap", "5", FeatureStatus::GpuImplemented},
    {"whitecapping.iwcap", "8", FeatureStatus::GpuImplemented},
    {"quadruplets.iquad", "1", FeatureStatus::GpuImplemented},
    {"quadruplets.iquad", "3", FeatureStatus::GpuImplemented},
    {"quadruplets.iquad", "4", FeatureStatus::GpuImplemented},
    {"quadruplets.iquad", "8", FeatureStatus::GpuImplemented},
    {"triads.itriad", "2", FeatureStatus::GpuImplemented},
    {"triads.itriad", "3", FeatureStatus::GpuImplemented},
    {"triads.itriad", "11", FeatureStatus::GpuImplemented},
    {"triads.ibiph", "0", FeatureStatus::GpuImplemented},
    {"triads.ibiph", "2", FeatureStatus::GpuImplemented},
    {"triads.ibiph", "3", FeatureStatus::GpuImplemented},
    {"breaking.isurf", "2", FeatureStatus::GpuImplemented},
    {"breaking.isurf", "3", FeatureStatus::GpuImplemented},
    {"breaking.isurf", "4", FeatureStatus::GpuImplemented},
    {"breaking.isurf", "6", FeatureStatus::GpuImplemented},
    {"breaking.isurf", "7", FeatureStatus::GpuImplemented},
    {"breaking.ifrsrf", "1", FeatureStatus::GpuImplemented},
    {"breaking.idisrf", "1", FeatureStatus::GpuImplemented},
    {"friction.ibot", "4", FeatureStatus::GpuImplemented},
    {"friction.ibot", "5", FeatureStatus::GpuImplemented},
    {"vegetation.iveg", "1", FeatureStatus::GpuImplemented},
    {"vegetation.iveg", "2", FeatureStatus::GpuImplemented},
    {"turbulence.iturbv", "1", FeatureStatus::GpuImplemented},
    {"mud.imud", "1", FeatureStatus::GpuImplemented},
    {"ice.iice", "1", FeatureStatus::GpuImplemented},
    {"ice.iice", "2", FeatureStatus::GpuImplemented},
    {"ice.iice", "3", FeatureStatus::GpuImplemented},
    {"ice.iice", "4", FeatureStatus::GpuImplemented},
    {"ice.iice", "5", FeatureStatus::GpuImplemented},
    {"ice.iice", "6", FeatureStatus::GpuImplemented},
    {"bragg.ibrag", "1", FeatureStatus::GpuImplemented},
    {"bragg.ibrag", "2", FeatureStatus::GpuImplemented},
    {"bragg.ibrag", "3", FeatureStatus::GpuImplemented},
    {"bragg.ibrag", "4", FeatureStatus::GpuImplemented},
    {"qcm.iqcm", "1", FeatureStatus::GpuImplemented},
    {"qcm.iqcm", "2", FeatureStatus::GpuImplemented},
    {"limiter.brescl", "0", FeatureStatus::GpuImplemented},
    {"setup.lsetup", "1", FeatureStatus::GpuImplemented},
    {"setup.lsetup", "2", FeatureStatus::GpuImplemented},
    {"surfbeat.lsrfb", "1", FeatureStatus::GpuImplemented},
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
  // lane m3-stage1-seal (D-M5-ROWS): explicit gate rows for slice-validated defaults/options (SWAN swanmain.ftn defaults)
  row("friction.varfr", num(I("VARFR", 0)));
  row("depth.dyndep", num(I("DYNDEP", 0)));
  row("propagation.irefr", num(I("IREFR", 1)));
  row("generation.igen", num(I("IGEN", 3)));
  row("breaking.ifrsrf", num(I("IFRSRF", 0)));
  row("breaking.idisrf", num(I("IDISRF", 0)));
  row("limiter.brescl", num(I("BRESCL", 1)));
  // wind.idrag and triads.ibiph are reachable only when their parent source term is active (SWAN swanmain.ftn:1378
  // sets IBIPH=0 when ITRIAD==0, so emitting triads.ibiph unconditionally would falsely refuse triad-off decks)
  if (I("IWIND", 0) != 0) row("wind.idrag", num(I("IDRAG", 1)));
  if (I("ITRIAD", 0) != 0) row("triads.ibiph", num(I("IBIPH", 1)));
  if (I("ICUR", 0) != 0) row("current.icur", num(I("ICUR", 0)));
  if (I("LSETUP", 0) != 0) row("setup.lsetup", num(I("LSETUP", 0)));
  if (I("IDIFFR", 0) != 0) row("diffraction.idiffr", num(I("IDIFFR", 0)));
  // NUMOBS is a count: the row value is its presence (">0"), the census kind "presence" (tools/matrix_census.py)
  if (I("NUMOBS", 0) != 0) row("obstacles.numobs", ">0");
  if (I("IVEG", 0) != 0) row("vegetation.iveg", num(I("IVEG", 0)));
  if (I("IMUD", 0) != 0) row("mud.imud", num(I("IMUD", 0)));
  if (I("IICE", 0) != 0) row("ice.iice", num(I("IICE", 0)));
  if (I("ITURBV", 0) != 0) row("turbulence.iturbv", num(I("ITURBV", 0)));
  if (I("IBRAG", 0) != 0) row("bragg.ibrag", num(I("IBRAG", 0)));
  if (I("IQCM", 0) != 0) row("qcm.iqcm", num(I("IQCM", 0)));
  if (I("LSRFB", 0) != 0) row("surfbeat.lsrfb", num(I("LSRFB", 0)));
  // lane m3-nstat-fullphys (SP-B): stationary hotstart ICOND=4 (disables PRECOR & SPREDT when NSTATC==0;
  // when NSTATC==1, SWAN sets ICOND=4 after step 1 in swanmain.ftn:775 and PRECOR/SPREDT are already off,
  // so promoted m1a_nonstat2 step 2 stays on its gpu-validated rows!) and active ITFRE
  if (I("ICOND", 0) == 4 && I("NSTATC", -1) == 0) row("init.icond", "4");
  if ((I("DYNDEP", 0) != 0 || I("ICUR", 0) != 0) && I("ITFRE", 0) != 0) row("propagation.itfre", num(I("ITFRE", 0)));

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
