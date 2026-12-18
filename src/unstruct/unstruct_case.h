// Host-side case loader, fail-closed admission predicate, geometry & DAG schedule builder,
// and frozen host physics tables for the OPTG=5 unstructured GPU executor.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "core/case_data.h"
#include "point/tcase.h"
#include "sched/unstruct_dag.h"
#include "unstruct/unstruct_model.h"

namespace swg {
namespace unstruct {

// Flattened 0-based vertex level schedule for one sweep (derived from proven RAW+WAR DAG).
struct UnstructLevelSched {
  std::vector<int32_t> level_ptr;    // [nlevels + 1]
  std::vector<int32_t> level_verts;  // [ntasks] 0-based active vertex IDs
  int32_t max_width = 0;
  int64_t raw_edges = 0;
  int64_t war_edges = 0;
  int32_t nlevels() const { return level_ptr.empty() ? 0 : static_cast<int32_t>(level_ptr.size()) - 1; }
};

// Host-only scalars of the normalized state that the solve does not read but the release scope
// (unstruct_release_scope) must see. load_unstruct_case reads them optionally; kUnsScopeMissing = not exported
// (a release scope check refuses a missing scalar: fail-closed).
constexpr int32_t kUnsScopeMissing = INT32_MIN;
struct UnstructScope {
  int32_t parll = kUnsScopeMissing;
  int32_t oned = kUnsScopeMissing;
  int32_t nptst = kUnsScopeMissing;
  int32_t numobs = kUnsScopeMissing;
  int32_t idiffr = kUnsScopeMissing;
  int32_t lsetup = kUnsScopeMissing;
  int32_t lsrfb = kUnsScopeMissing;
  int32_t kreptx = kUnsScopeMissing;
  int32_t itest = kUnsScopeMissing;
  int32_t itrace = kUnsScopeMissing;
  int32_t nstatm = kUnsScopeMissing;
  int32_t varwlv = kUnsScopeMissing;
  int32_t outreq_qb = kUnsScopeMissing;
  int32_t jwlv2 = kUnsScopeMissing;  // 1-based COMPDA column as exported (1 = SWAN's alias of unrequested columns)
  int32_t jfrc2 = kUnsScopeMissing;  // 1-based, as exported
  int32_t jwx2 = kUnsScopeMissing;   // 1-based, as exported
  int32_t jwy2 = kUnsScopeMissing;   // 1-based, as exported
  bool have_alpc = false;
  float alpc = 0.0f;
  bool have_yoffs = false;  // the release scope refuses a case whose front end did not export YOFFS / CDCAP
  bool have_cdcap = false;
};

// Immutable case object loaded from an OPTG=5 capsule / EntrySource.
struct UnstructCase {
  UnstructParams p;
  UnstructWsLayout ws;
  UnstructScope scope;  // host-only release-scope scalars (never uploaded)

  // Mesh topology (0-based CSR & cell arrays)
  std::vector<int32_t> vcell_ptr;   // [nverts + 1]
  std::vector<int32_t> vcell;       // [nnz]
  std::vector<int32_t> vnextcell;   // [nnz]
  std::vector<int32_t> vmarker;     // [nverts]
  std::vector<int32_t> vbc;         // [nverts]
  std::vector<real> vert_x;         // [nverts]
  std::vector<real> vert_y;         // [nverts]
  std::vector<real> coslat;         // [nverts] (populated when KSPHER > 0)
  std::vector<real> tanlat;         // [nverts] (populated when KSPHER > 0)
  std::vector<UnstructCellGeom> cells;  // [ncells]
  std::vector<uint8_t> active;      // [nverts] 1 iff dep2 > depmin

  // Spectral grid
  std::vector<real> spcsig;         // [msc]
  std::vector<real> spcdir_th;      // [mdc]
  std::vector<real> ecos;           // [mdc]
  std::vector<real> esin;           // [mdc]
  std::vector<real> coscos;         // [mdc]
  std::vector<real> sincos;         // [mdc]
  std::vector<real> sinsin;         // [mdc]
  std::vector<real> sigpow;         // [6 * msc]

  // Frozen host physics tables
  std::vector<UnstructWindPt> wind_pts;  // [nverts] when IWIND > 0
  std::vector<real> af11;
  std::vector<real> qtl1;
  std::vector<real> qtl2;                // [nverts * qtl2_len]

  // Exact RAW+WAR level schedules (nsweep schedules for n=nsweep, plus 1 schedule for n=1 when FULCIR)
  std::vector<UnstructLevelSched> sweep_scheds;  // [nsweep]
  UnstructLevelSched sweep1_sched;               // n=1 schedule (iter >= itswp && fulcir)
  int32_t max_level_width = 1;
  int64_t swpmask_mismatches = 0;                // cross-check of recomputed in_sweep vs UNS.SWPMASK/1

  // Initial mutable state copied from the capsule (for standalone solve / replay)
  std::vector<real> init_ac2;       // [nverts * nb]
  std::vector<real> init_ac1;       // [nverts * nb] or empty
  std::vector<real> init_compda;    // [mcmvar * nverts]
};

// Mutable state held across an unstructured solve.
struct UnstructState {
  std::vector<real> ac2;     // [nverts * nb]
  std::vector<real> compda;  // [mcmvar * nverts]
};

// Fail-closed admission + load + geometry cross-check + DAG proof + host table construction.
bool load_unstruct_case(const EntrySource& src, UnstructCase* out, std::string* err);
bool load_unstruct_capsule_file(const std::string& path, UnstructCase* out, std::string* err);

// =====================================================================================================================
// Release scope of the hosted OPTG=5 slice (lane v24-unstruct-promo, SWAN_GPU v2.4.0; mirrors s2_release_scope).
// A release target (no validation hooks, or SWG_ADMIT unset) may hand an OPTG=5 case to the unstructured executor ONLY
// when it lies inside the option space of the pinned serial-oracle decks (SWAN 41.51 bbd80445, 0 IEEE-754 bit diffs CPU
// + CUDA): tests/cases/{f32harin, m4_unstruct_prop, m4_unstruct_coastal, m4_unstruct_fullphys} and
// tests/unstruct/decks/v24_* (manifest tests/unstruct/decks/v24_manifest.json). Everything else stays gpu-implemented.
//   unstruct_release_scope       : option allowlist + unstruct_release_state_scope on the case's initial state;
//   unstruct_release_state_scope : the mutable-state part (finite DEP2 / AC2, finite AC1 when NSTATC = 1 and ITERMX > 1,
//                                  >= 1 wet vertex, finite QB with breaking, finite allocated input-field columns). UnstructSession rebuilds the case on EVERY
//                                  create (no warm generation reuse), so this runs on every create / nonstationary step.
//   unstruct_release_admissible  : load_unstruct_case (the full fail-closed admission) AND unstruct_release_scope.
// The predicates never touch the solve and count nothing; they are pure functions of the loaded case.
// =====================================================================================================================
bool unstruct_release_scope(const UnstructCase& c, std::string* why);
bool unstruct_release_state_scope(const UnstructCase& c, const real* compda, size_t ncompda, const real* ac2,
                                  size_t nac2, const real* ac1, size_t nac1, std::string* why);
bool unstruct_release_admissible(const EntrySource& src, UnstructCase* out, std::string* why);

// Initialize mutable state from the loaded case's pre-solve arrays.
UnstructState make_initial_state(const UnstructCase& c);

// Read binary AC2(MDC, MSC, nverts) directly from SWAN 41.51 UNFORMATTED HOTFILE (OPTG=5).
// Provenance: SWAN 41.51 swanpre1.ftn:6896-6946.
bool read_unstruct_hotfile_ac2(const std::string& hot_path, int32_t expect_nverts, int32_t expect_mdc,
                               int32_t expect_msc, std::vector<real>* ac2_out, std::string* err);

}  // namespace unstruct
}  // namespace swg
