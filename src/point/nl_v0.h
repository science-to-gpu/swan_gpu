// V0 harness of lane m1b-nl-triad: build the per-task inputs of NlV0PointFn from an oracle savepoint file
// (SWG_SP_SRCPHASE=1 records) + the solve's capsule, run them through the ADR-0006 executors and compare every
// stage bit for bit with the oracle records.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "phys/nl_point.h"
#include "point/nl_tables.h"
#include "point/swgsp.h"
#include "point/tcase.h"

namespace swg {

struct NlV0Data {
  NlTables tab;
  int32_t ntasks = 0, nb = 0, msc = 0, mdc = 0;
  std::vector<NlTaskIn> tin;
  std::vector<real> spcsig, sigpow1, sigpow2;  // copies (the capsule is closed after load)
  std::vector<real> ac2, fs_pre, fs_post, kwave1, cgo1, qtl2, m_ra, m_da;
  std::vector<int32_t> idcmin, idcmax, ranks;
  // expected (oracle)
  std::vector<real> x_kmespc, x_smebrk, x_ursell, x_biphas, x_qtl2, x_tri_ra, x_tri_da, x_out_ra, x_out_da, x_src_ra, x_src_da;
  std::vector<uint8_t> has_tri, has_snl2, has_qtl2;
  std::vector<int32_t> t_iter, t_sweep, t_ix, t_iy;
  int64_t qtl2_nan_rows = 0;   // NaN entries in the host QTRI2 rows of the tasks (must be 0: tasks are wet)
  int64_t dry_points = 0, dry_nan = 0;  // FAC3WW over every grid point: dry points and their NaN QTRI2 entries
  int32_t tcoll = -1;
  std::string note;
};

struct NlV0Result {
  int64_t tasks = 0, cases = 0;
  int64_t d_kmespc = 0, d_smebrk = 0, d_ursell = 0, d_biphas = 0, d_qtl2 = 0;
  int64_t d_tri = 0, d_out = 0, d_src = 0, d_batch = 0;
  int64_t n_tri = 0, n_snl2 = 0, n_qtl2 = 0;
  int64_t ev_counts[16] = {0};
  int64_t uncovered = 0;
  std::string first;
  int64_t arena_allocations = 0, arena_late = 0;  // R1: one commit, nothing requested after it
  uint64_t arena_bytes = 0;
  int32_t slots = 0;
  bool want_dump = false;
  std::vector<real> dump;  // [tri_ra | tri_da | out_ra | out_da | scalars] when want_dump (prod vs strict differential)
  int64_t mismatches() const { return d_kmespc + d_smebrk + d_ursell + d_biphas + d_qtl2 + d_tri + d_out + d_src + d_batch + uncovered; }
};

// tasks: every task of the file that has a pt.source.SWMATR record (optionally capped at max_tasks)
bool nl_v0_load(const std::string& capsule, const std::string& sp, int32_t max_tasks, int32_t mutant, NlV0Data* d, std::string* err);
// views over host vectors (CPU) — out vectors sized by the caller
NlV0Views nl_v0_views(const NlV0Data& d);
// Compare outputs [ncase][ntasks] with the oracle (case b ran task (t + b*rot) mod ntasks).
void nl_v0_compare(const NlV0Data& d, int32_t ncase, int32_t rot, const std::vector<real>& tri_ra, const std::vector<real>& tri_da,
                   const std::vector<real>& out_ra, const std::vector<real>& out_da, const std::vector<real>& out_scal,
                   const std::vector<uint32_t>& ev, NlV0Result* r);
std::string nl_v0_json(const NlV0Data& d, const NlV0Result& r);
// one proven edge-free schedule (all tasks independent in V0), level width `width`
SweepSchedule nl_v0_schedule(int32_t n, int32_t width);
// CPU run through CpuExecutor<NlV0PointFn> (mode = serial | levels | shuffled | topo)
bool nl_v0_run_cpu(const NlV0Data& d, const std::string& mode, int32_t ncase, int32_t rot, uint32_t seed, NlV0Result* r, std::string* err);
// CUDA run through CudaExecutor<NlV0PointFn> (levels), defined in nl_v0_cuda.cu when CUDA is enabled
bool nl_v0_run_cuda(const NlV0Data& d, const std::string& executor, int32_t ncase, int32_t rot, NlV0Result* r, double* seconds,
                    std::string* err);

}  // namespace swg
