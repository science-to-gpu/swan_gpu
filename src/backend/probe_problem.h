// Probe problems (lane m1a-exec): everything an executor needs for one grid — per sweep the tasks in
// the proven level order, the conflict DAG with its proof, the fixed stencil form where it is valid,
// and the serial audit of the probe's reads (expected producer of every read).
//   structured — the real visitation of a capsule's grid (Haringvliet: dry points, four sweeps)
//   general    — the general-graph path: a synthetic irregular DAG ("random": RAW, WAR and WAW edges,
//                rewritten points, random locality) or a mesh-like one ("mesh": jittered triangulated
//                lattice, vertices ordered by projection on the sweep direction, full one-ring conflict
//                graph oriented by that rank — the shape of the unstructured path, design §4.1)
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "core/case_data.h"

namespace swg {

struct SweepSummary {
  int32_t ntasks = 0, nlevels = 0, max_width = 0, dry_tasks = 0, boundary_tasks = 0;
  int64_t visits = 0, slot1_visits = 0, conflicts = 0;
  bool proven = false;                 // conflict checker accepted the level schedule
  std::string violation;
  // conflict DAG (lane m1a-exec)
  int64_t dag_edges = 0, raw_edges = 0, war_edges = 0, waw_edges = 0;
  int32_t dag_roots = 0, dag_critical_path = 0, dag_max_indeg = 0, dag_max_outdeg = 0;
  bool dag_proven = false, dag_fixed_form = false;
  std::string dag_violation;
};

struct GeneralSpec {
  std::string kind = "random";  // random | mesh | chain | fan
  int32_t ntasks = 6000, npoint = 3000, window = 60;  // random; chain: ntasks; fan: ntasks, window = fan width
  int32_t nx = 72, ny = 72;     // mesh: vertices = nx * ny
  int32_t mdc = 36, msc = 32;
  uint32_t seed = 1;
  int32_t dry_permille = 20;
  bool drop_war_edge = false;   // MUTANT: one WAR edge is missing in the executor DAG (never proven)
};

bool build_structured_problem(const CaseData& cd, bool mutant, ProbeProblem* p, SweepSummary sum[4], std::string* err);
bool build_general_problem(const GeneralSpec& g, ProbeProblem* p, SweepSummary sum[4], std::string* err);

// Initial state [case][point][bin] (canonical bins): `base` (one case, may be null = zeros) plus a
// deterministic per-(case id, point, bin) seed in [0,1); the permanent-dry slot (point index 0) keeps base.
std::vector<float> probe_state0(const ProbeProblem& p, const float* base, const std::vector<int32_t>& case_ids);

}  // namespace swg
