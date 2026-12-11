// CPU and CUDA level-scheduled OPTG=5 unstructured mesh executors + verbatim unit-test hooks.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "unstruct/unstruct_case.h"
#include "unstruct/unstruct_geom.h"
#include "unstruct/unstruct_model.h"

namespace swg {
namespace unstruct {

struct UnstructRunOpts {
  uint32_t perm_seed = 0u;              // 0 = canonical DAG level order; >0 = seeded within-level shuffle
  int32_t mutant = kUnsMutNone;         // validation builds only (SWG_UNSTRUCT_MUTANTS=1); rejected if nonzero in release
  int32_t max_iters_override = 0;       // 0 = use case ITERMX
};

struct UnstructIterLog {
  int32_t iter = 0;
  real accur = real(-9999.0f);
  int32_t nwetp = 0;
  int32_t npacc = 0;
  int32_t n_sweeps = 0;
};

struct UnstructSolveStats {
  std::string backend;
  int32_t iterations = 0;
  std::vector<UnstructIterLog> log;
  uint64_t counters[kUnsNumCounters] = {};
  double wall_ms = 0.0;
};

// Build level schedule with optional seeded within-level permutation (and validation-only DAG mutant).
UnstructLevelSched prepare_run_schedule(const UnstructLevelSched& base, uint32_t perm_seed, bool merge_levels_mutant);

// Full multi-iteration OPTG=5 solve on CPU (exact RAW+WAR level schedule).
bool unstruct_solve_cpu(const UnstructCase& c, UnstructState* state, const UnstructRunOpts& opts,
                        UnstructSolveStats* stats, std::string* err);

// Full multi-iteration OPTG=5 solve on CUDA (exact RAW+WAR level schedule, 1 CTA per vertex).
bool unstruct_solve_cuda(const UnstructCase& c, UnstructState* state, const UnstructRunOpts& opts,
                         UnstructSolveStats* stats, std::string* err);

bool unstruct_cuda_available();

// ---- Single-routine CUDA unit wrappers (for verbatim .o 0-bit-diff parity testing on GPU) ---------------
bool unstruct_cuda_unit_cell_geom(int32_t nv, int32_t nc, const real* vx, const real* vy,
                                  const int32_t* cellv_1b, real pi, UnstructCellGeom* out, std::string* err);

bool unstruct_cuda_unit_grad_depth_or_k(int32_t nv, int32_t msc, int32_t irefr, int32_t itfre, int32_t icur,
                                        int32_t pnums32, int32_t kspher, real depmin, real grav,
                                        real degrad, real lendeg, real yoffs,
                                        const int32_t* vcell_ptr, const int32_t* vcell, const int32_t* vnextcell,
                                        const int32_t* vmarker, const real* vert_y, const UnstructCellGeom* cells,
                                        int32_t ncells, int32_t nnz, const real* dep2, const real* spcsig,
                                        real* dhdx, real* dhdy, real* dkdx, real* dkdy, std::string* err);

bool unstruct_cuda_unit_grad_vel(int32_t nv, int32_t irefr, int32_t itfre, int32_t kspher,
                                 real depmin, real degrad, real lendeg, real yoffs,
                                 const int32_t* vcell_ptr, const int32_t* vcell, const int32_t* vnextcell,
                                 const int32_t* vmarker, const real* vert_y, const UnstructCellGeom* cells,
                                 int32_t ncells, int32_t nnz, const real* dep2, const real* ux2, const real* uy2,
                                 real* duxdx, real* duxdy, real* duydx, real* duydy, std::string* err);

bool unstruct_cuda_unit_stencil_pipeline(const UnstructParams& p, const int32_t vs0[3],
                                         real rdx0, real rdx1, real rdy0, real rdy1,
                                         real dhdx, real dhdy, const real* dkdx, const real* dkdy,
                                         real duxdx, real duxdy, real duydx, real duydy,
                                         const real* dep1, const real* dep2, const real* ux2, const real* uy2,
                                         const real* vert_y, const real* spcsig,
                                         const real* ecos, const real* esin,
                                         const real* coscos, const real* sincos, const real* sinsin,
                                         const real* ac2, const real* ac1,
                                         real* kwave_out, real* cgo_out, real* cax_out, real* cay_out,
                                         int32_t* idcmin_out, int32_t* idcmax_out, int32_t* anybin_out,
                                         int32_t* iscmin_out, int32_t* iscmax_out, UnstructSweepBounds* sb_out,
                                         real* cad_out, real* cas_out,
                                         real* amat_d_out, real* amat_l_out, real* amat_u_out, real* rhs_out,
                                         std::string* err);

bool unstruct_cuda_unit_conv(int32_t mode, int32_t nv, int32_t mdc, int32_t msc,
                             real pi2, real frintf, real ddir, const real pnums[36],
                             const uint8_t* active, const real* spcsig, const real* ac2,
                             real* hscurr, real* hsprev, real* hsdifc,
                             real* tmcurr, real* tmprev, real* tmdifc,
                             real* delhs, real* deltm, real* accur_out, std::string* err);

}  // namespace unstruct
}  // namespace swg
