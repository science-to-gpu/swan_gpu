// Stage-2 Full-SWAN Structured Executor — host capsule loader, fail-closed admission gate,
// conflict-checked 4-sweep DAG builder, host table builder, and structured HOTFILE reader
// (lane stage2-s2-structured, M-S2W1).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "point/tcase.h"
#include "s2/s2_model.h"

namespace swg {
namespace s2 {

// Strict fail-closed admission check (enforced at loader AND at ALL direct CPU/CUDA entries
// BEFORE touching any byte of caller output buffers).
bool s2_admissible(const S2Case& c, std::string* err);

// Release scope of the hosted S2 slice (lane v23-s2-obs-diffr, v2.3.0 OBSTACLE + DIFFRACTION promotion).
// A release target (no validation hooks, or SWG_ADMIT unset) may hand a case to the Stage-2 executor ONLY when it is
// an OBSTACLE (NUMOBS > 0) and/or DIFFRACTION (IDIFFR = 1) case AND every other option lies inside the regular-grid,
// Cartesian, stationary, GEN3 allowlist that the pinned serial-oracle decks tests/s2/decks/v23_* prove bit for bit
// (tests/s2/test_v23_obs_diffr.py). Any other Stage-2 combination stays gpu-implemented (SWG_ADMIT=implemented).
//   s2_release_scope      : the scope predicate alone (no s2_admissible re-run, no counters touched; cheap);
//   s2_release_admissible : s2_admissible(c) AND s2_release_scope(c) (the full release predicate).
// Every refusal message contains "gpu-implemented" (the out-of-scope combination keeps that status).
bool s2_release_scope(const S2Case& c, std::string* why);
bool s2_release_admissible(const S2Case& c, std::string* why);
// The COMPDA-state part of the release scope (part of s2_release_scope on compda_init): DEP2 finite, slot 1 dry,
// at least one wet point, finite QB (ISURF = 1) and finite allocated JFRC2/JWX2/JWY2/JWLV2 columns.
bool s2_release_state_scope(const S2Case& c, const real* compda, size_t ncompda, std::string* why);

// Populate derived physics const packs, host trig/NL/triad tables, and conflict-verified 4-sweep DAGs.
bool s2_finalize_host_tables(S2Case* c, std::string* err);

// Load a structured pre-solve capsule WITHOUT running final admission (allows direct callers / tests
// to attach auxiliary special-physics descriptors like ST6/Veg/Mud/Ice/Obs/QCM/Bragg/Turb before
// calling s2_finalize_host_tables + s2_admissible).
bool s2_load_capsule_raw(const EntrySource& src, S2Case* out, std::string* err);
bool s2_load_capsule_file_raw(const std::string& path, S2Case* out, std::string* err);

// Strict fail-closed capsule loaders (load + finalize + enforce s2_admissible).
bool s2_load_capsule(const EntrySource& src, S2Case* out, std::string* err);
bool s2_load_capsule_file(const std::string& path, S2Case* out, std::string* err);

// Attach QCM / GEN4 initialization tables using phys::qcm::swqcinit + cfft2i on host.
bool s2_attach_qcm(S2Case* c, const phys::qcm::QcmInitIn& qin, const phys::qcm::InGrid& g_depth,
                   const phys::qcm::InGrid& g_ux, const phys::qcm::InGrid& g_uy,
                   const phys::qcm::InGrid& g_wlev, std::string* err);

// Attach obstacles and compute CROSS(1:2, 1:MCGRD) via phys::swobst_build_cross.
void s2_attach_obstacles(S2Case* c, std::vector<phys::ObstacleDesc> obsts,
                         std::vector<std::vector<real>> xcrp, std::vector<std::vector<real>> ycrp,
                         std::vector<std::vector<real>> trcf1d = {},
                         std::vector<std::vector<real>> trcf2d = {});

// Prepare Pass-2 infragravity S2Case from completed Pass-1 Surfbeat state (SwanIEMinitig + ICOND=4).
bool s2_prepare_surfbeat_ig_case(const S2Case& pass1_case, const S2State& pass1_state,
                                 S2Case* pass2_out, std::string* err);

// Read a SWAN 41.51 structured UNFORMATTED HOTFILE (OPTG=1 or OPTG=3, stationary or nonstationary)
// into ac2_out[mcgrd * mdc * msc].
bool s2_read_swan_hotfile(const std::string& path, int32_t mxc, int32_t myc, int32_t mcgrd,
                          int32_t mdc, int32_t msc, std::vector<real>* ac2_out, std::string* err);

// =========================================================================================================
// Prepared-session contract (lane stage2-s2-session-glue, M-S2G, FINDINGS E46 / Astra review #4 §4).
// =========================================================================================================

// Process-wide counters of invariant work (monotonic, thread-safe). `rebuilds` counts every entry into the
// derived-table builders (s2_populate_derived_tables, s2_populate_qcm, s2_build_sweep_schedules); `admissions`
// counts every full s2_admissible() revalidation. The hosted session asserts that an unchanged warm step adds 0
// to both (tests/s2/test_s2_session.cpp).
struct S2InvariantCounters {
  uint64_t rebuilds = 0;
  uint64_t admissions = 0;
};
S2InvariantCounters s2_invariant_counters();

// Hosted auxiliary inputs that the raw capsule loader does not attach (host/src/swghost.f90 PUT_STAGE2):
//   - SwanQCM input grids (SVALQI grids 1 depth, 2 ux, 3 uy, 7 water level; swanmain.ftn:5573) and the host's
//     post-SWQCINIT SwanQCM state (SwanQCM.ftn90:520-560), which is re-derived and compared bit for bit;
//   - SwanIEM products of SwanIEMncalc (SwanIEM.ftn90:586-663) present at the SRFBEAT stage.
// Every array is an OWNED copy (the borrowed host buffers are never referenced after s2_load_hosted returns).
struct S2HostedAux {
  bool qcm = false;                     // IQCM > 0 or IGEN == 4
  phys::qcm::InGrid g[4]{};             // depth, ux, uy, wlev (g[i].arr rebound to garr[i] by s2_prepare_hosted)
  std::vector<real> garr[4];
  real pscat[7] = {};
  // host SwanQCM state after SWQCINIT (swanmain.ftn:743)
  int32_t mkxc = 0, mkyc = 0, ncoz = 0, lensav = 0, lenwft = 0, mxd = 0, myd = 0, lensvd = 0, lenwfd = 0;
  std::vector<real> kx, ky, xpsc, xpd, ypd, kxd, kyd;
  // SwanIEM products present in the spec (SRFB.NTF > 0)
  bool have_srfb_idx = false;
  int32_t srfb_ntf = 0, srfb_nf = 0, srfb_nif = 0, srfb_nff = 0;
  std::vector<int32_t> srfb_iss, srfb_iwt, srfb_itt;
  std::vector<real> srfb_freq, srfb_e0;  // SwanIEMmeanwav freq(nf), E0(MDC, nf)
};

// Strict hosted loader: s2_load_capsule_raw + every hosted auxiliary input above + the Pass-2 surf beat
// boundary SRFB.EBIG (MDC, MSC, MCGRD) when SRFB.NTF > 0 and the stage is SOLVE. All dimension products are
// validated in size_t before any copy; nothing is finalized here.
enum class S2Stage { Solve = 1, Srfbeat = 2 };
bool s2_load_hosted(const EntrySource& src, S2Stage stage, S2Case* raw, S2HostedAux* aux, std::string* err);

// Owned, immutable, fully admitted generation of a hosted Stage-2 case. Only s2_prepare_hosted can create one
// (private constructor); the derived tables, schedules and the generation's own state witnesses
// (ac2_init / ac1_init / compda_init) are frozen. Mutable timestep state lives outside (S2StepInput,
// src/s2/s2_exec.h); only the private prepared entries of s2_exec.h accept this type.
class S2PreparedCase {
 public:
  const S2Case& c() const { return *c_; }
  S2Stage stage() const { return stage_; }
  uint64_t generation() const { return generation_; }
  // QCM pre-SWQCINIT (mkxc, mkyc) candidate that reproduced the host's SwanQCM state ((-1,-1) or user values)
  int32_t qcm_mkxc_in() const { return qcm_mkxc_in_; }
  int32_t qcm_mkyc_in() const { return qcm_mkyc_in_; }
  S2PreparedCase(const S2PreparedCase&) = delete;
  S2PreparedCase& operator=(const S2PreparedCase&) = delete;

 private:
  friend bool s2_prepare_hosted(S2Case&& raw, const S2HostedAux& aux, S2Stage stage,
                                std::unique_ptr<const S2PreparedCase>* out, std::string* err);
  S2PreparedCase() = default;
  std::unique_ptr<S2Case> c_;
  S2Stage stage_ = S2Stage::Solve;
  uint64_t generation_ = 0;
  int32_t qcm_mkxc_in_ = -1, qcm_mkyc_in_ = -1;
};

// Builds a new generation from an owned raw hosted case: attaches the hosted QCM descriptors (re-deriving
// SWQCINIT + CFFT2I and bit-comparing every host-exported SwanQCM table), finalizes the derived tables and
// the conflict-checked schedules, then runs the full s2_admissible() revalidation. At the SRFBEAT stage the case
// is admitted as the Pass-1 configuration it belongs to (SRFB.NTF reset to the Pass-1 sentinel; the host's
// SwanIEMncalc products are verified separately by s2_surfbeat_stage_prepared). *out is written only on success.
bool s2_prepare_hosted(S2Case&& raw, const S2HostedAux& aux, S2Stage stage,
                       std::unique_ptr<const S2PreparedCase>* out, std::string* err);

// Mutable timestep state handed to a prepared entry (borrowed for the duration of one call). The generation's
// own state witnesses are never used as the step state of a prepared solve.
//   it     : SWAN's time step counter IT of this solve (swancom1.ftn SWCOMP argument). It overrides the generation's
//            frozen p.it, which the IBOT=5 ripple (sbot_ext.h, NSTATC=1 .AND. IT=1) and IWIND=4 Janssen
//            (swind_ext.h, NSTATC=1 .AND. IT=1) initialisations read: a warm reuse at IT >= 2 must not re-initialise.
//   modgam : SWCOMM4 MODGAM at entry (swmod1.ftn:2726 LOGICAL, SAVE; swancom1.ftn:2347 clears it once ACCUR >=
//            PNUMS(37)): the Salmon BKD breaker-index flag (swancom1.ftn:5953) carries over between COMPUTEs.
struct S2StepInput {
  const real* ac2 = nullptr;
  size_t nac2 = 0;
  const real* ac1 = nullptr;
  size_t nac1 = 0;
  const real* compda = nullptr;
  size_t ncompda = 0;
  int32_t it = 1;
  int32_t modgam = 1;
};

// Which COMPDA columns the derived tables of a case read (s2_admissible's re-derivation sources):
// DEP2 for the LTA/DCTA QTL2 table, the XNL depth init, the Bragg SWFBXY table and SWQCINIT; the mud layer
// column for SWFBXY with variable mud. A prepared generation stays valid only while these columns are bit-equal.
struct S2DepthDeps {
  bool dep2 = false;
  bool mud2 = false;
};
S2DepthDeps s2_depth_deps(const S2Case& c);

// Step admission of a prepared entry: sizes in size_t, AC2 (and AC1 for NSTATC=1) and DEP1/DEP2 finite, and the
// generation's depth-dependency columns bit-equal to the step's. Never touches caller state.
bool s2_step_admissible(const S2PreparedCase& pc, const S2StepInput& in, std::string* err);
// Release scope of a step's mutable state (s2_release_state_scope on in.compda): checked by a release session on every
// create, cold and warm, because a warm reuse keeps the generation but brings a new COMPDA.
bool s2_release_step_scope(const S2PreparedCase& pc, const S2StepInput& in, std::string* why);

}  // namespace s2
}  // namespace swg
