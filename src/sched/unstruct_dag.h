// Exact upwind level DAG of SWAN 41.51's unstructured (OPTG=5) sweeps (ADR-0007, design §4.1).
//
// SWAN 41.51 SwanCompUnstruc.ftn90:837-1353 (default build, switch.pl without -fixfront = !GRAPH lines):
//   DO swpdir = 1, n ; DO ifront = 1, nfront(swpdir) ; DO kvert = fptr(ifront,swpdir), fptr(ifront+1,swpdir)-1
//     ivert = flist(kvert,swpdir)            ! the serial visitation order of the sweep
//     IF (vert(ivert)%active) DO jc = 1, vert(ivert)%noc      ! every cell around the vertex
//       vu(1:2) = the two other vertices of the cell (SwanCompUnstruc.ftn90:893-899)
//       IF (cell does not intersect the sweep's direction range at ivert) CYCLE  (:948-981)
//       ... SwanTranspX reads AC2(:,:,vu(1)) and AC2(:,:,vu(2)) (SwanTranspX.ftn90:130-131), the point
//       solve writes AC2(:,:,ivert) only.
// n = nsweep for iter < ITSWP = 4 (or .NOT.FULCIR), else 1 — then the list of sweep 1 with a full-circle
// direction range (SwanCompUnstruc.ftn90:126, 827-833).
//
// So a task (= active vertex) of a sweep reads the CURRENT iterate of its 1-ring neighbours through every
// cell that intersects the sweep: neighbours earlier in flist give it their new value (RAW), later ones
// their old value (WAR). Every such read becomes one conflict edge oriented by serial rank; the DAG of
// those edges reproduces the serial versions for any topological order. Within a sweep each vertex writes
// only itself (no WAW). Inactive vertices (DEP2 <= DEPMIN, :648-660) are not tasks: their AC2 is zeroed
// before the sweeps (:796-809) and not written during them, so reads of them need no edge.
//
// SWAN's own graph levels (SwanVertlist.ftn90:219-280, OpenMP fronts) look only at vu(1) of each cell and
// at upstream neighbours: they ignore WAR and miss boundary edges that appear only as vu(2). They are
// ported here as a diagnostic (`swan_graph_fronts`), never used as the schedule.
//
// Indices: everything here is 0-based (vertex j here = SWAN vertex j+1, cell c = SWAN cell c+1).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "sched/dag.h"

namespace swg::sched::unstruct {

// Triangular mesh as SWAN holds it after SwanCreateEdges: cell vertices in cell(c)%atti(CELLV1..3) order,
// vertex→cell adjacency in vert(j)%cell(jc) order (any order is fine for the DAG; SWAN's matters only
// for the per-(vertex, jc) sweep masks the host exports, which are indexed by the same CSR).
struct Mesh {
  int32_t nverts = 0, ncells = 0;
  std::vector<float> x, y;            // vert(j)%attr(VERTX/VERTY) (REAL*4), size nverts
  std::vector<int32_t> cellv;         // 3 * ncells, 0-based vertex ids
  std::vector<int32_t> vcell_ptr;     // CSR over vertices, nverts + 1 entries
  std::vector<int32_t> vcell;         // cells around each vertex
};

// Validates sizes and indices; when vcell_ptr is empty builds the vertex→cell CSR (ascending cell id).
// False (with *err) for an out-of-range vertex, a degenerate cell (repeated vertex), a vertex without
// cells, or a CSR whose entry does not contain its vertex — never repaired.
bool finalize_mesh(Mesh* m, std::string* err);

// The two upwave vertices of cell c seen from vertex k (SwanCompUnstruc.ftn90:893-899, SwanVertlist.ftn90
// :248-255): with k = v(l), vu(1) = v(mod(l,3)+1), vu(2) = v(mod(l+1,3)+1). False when k is not in c.
bool upwave_pair(const Mesh& m, int32_t cell, int32_t k, int32_t* vu1, int32_t* vu2);

// Port of SwanVertlist.ftn90:177-215 for one mesh: asort_in = asort on entry (radians, user/wave/wind
// direction, REAL*4); the routine shifts it by -PI/nsweep exactly as SWAN does and returns the shifted
// value. vlist[s] = vertices of sweep s in SWAN's selection-sort order (MINLOC first occurrence on the
// swapped array, ties included). O(nverts^2) like the original; meant for meshes of test size.
float swan_vertlist(const Mesh& m, int32_t nsweep, float asort_in, std::vector<std::vector<int32_t>>* vlist);

// SWAN's own graph fronts (SwanVertlist.ftn90:219-342, nlpf = 1): level(k) = 1 + max level of vu(1)
// neighbours earlier in vlist; flist = vertices grouped by level, vlist order inside a level;
// fptr = 0-based CSR into flist (nfront + 1 entries). flist is SWAN's serial visitation order.
struct Fronts {
  std::vector<int32_t> level;  // per vertex, 1-based as in SWAN
  std::vector<int32_t> flist;  // nverts
  std::vector<int32_t> fptr;   // nfront + 1
  int32_t nfront() const { return fptr.empty() ? 0 : static_cast<int32_t>(fptr.size()) - 1; }
};
Fronts swan_graph_fronts(const Mesh& m, const std::vector<int32_t>& vlist);

// One sweep to schedule.
struct SweepInput {
  std::vector<int32_t> order;    // serial visitation (flist of the sweep), a permutation of 0..nverts-1
  std::vector<uint8_t> active;   // per vertex, empty = all active
  // per CSR entry (vertex, jc): 1 = the cell intersects the sweep at that vertex (SWAN does not CYCLE),
  // 0 = SWAN skips the cell; empty = conservative, every cell may be read (superset of the true reads)
  std::vector<uint8_t> cell_in_sweep;
};

struct Schedule {
  std::vector<int32_t> tasks;          // task t -> vertex, in serial rank order (active vertices only)
  std::vector<int32_t> task_of;        // vertex -> task, -1 for an inactive vertex
  std::vector<sched::Conflict> conflicts;  // one per distinct read (reader, neighbour), oriented by rank
  sched::Dag dag;
  std::vector<int32_t> level_of;       // per task, 0-based: 1 + max level of its predecessors
  std::vector<int32_t> level_ptr;      // CSR over levels into level_tasks
  std::vector<int32_t> level_tasks;    // tasks grouped by level, serial rank order inside a level
  int64_t raw_edges = 0, war_edges = 0;
  int32_t nlevels() const { return level_ptr.empty() ? 0 : static_cast<int32_t>(level_ptr.size()) - 1; }
  int32_t max_width = 0;
  double mean_width = 0.0;
};

// Builds the exact sweep DAG and its level schedule. False (with *err) when the input is malformed
// (order not a permutation, mask/active of the wrong size) — fail closed, nothing repaired.
bool build_schedule(const Mesh& m, const SweepInput& in, Schedule* out, std::string* err);

// Independent proof of a schedule against the mesh (does not trust the builder's conflict list):
//  (a) the DAG passes sched::check_dag against the conflicts re-derived here from mesh + input;
//  (b) every re-derived read has level(from) < level(to);
//  (c) no two tasks of one level touch each other (zero same-level read/write pairs);
//  (d) replay: a deterministic hash "solver" (each task mixes its own old value with the values it reads)
//      run in serial order and in `permutations` seeded random within-level orders gives bitwise equal
//      results; the read versions (old/new) seen by every read are equal as well.
struct ScheduleCheck {
  bool ok = false;
  int64_t reads = 0, level_violations = 0, same_level_pairs = 0, replay_mismatches = 0;
  int32_t permutations = 0;
  std::string first_violation;
};
ScheduleCheck check_schedule(const Mesh& m, const SweepInput& in, const Schedule& s, int32_t permutations,
                             uint32_t seed);

// Diagnostic: number of re-derived read edges whose two vertices lie in the same SWAN graph front
// (pairs SWAN's OpenMP `omp do` over a front may race on; 0 in a serial build).
int64_t same_front_reads(const Mesh& m, const SweepInput& in, const Fronts& f);

// Triangle (.node / .ele) reader for the committed fixture meshes (SwanReadTriangleGrid.ftn90:95-160:
// header "n 2 nattr nbmark", lines "id x y [attrs] [marker]"; "nc 3 nattr", lines "id v1 v2 v3").
// Vertex and cell ids must be 1..n in file order. Coordinates are read as REAL*4 like SWAN.
bool read_triangle(const std::string& node_path, const std::string& ele_path, Mesh* m,
                   std::vector<int32_t>* marker, std::string* err);

}  // namespace swg::sched::unstruct
