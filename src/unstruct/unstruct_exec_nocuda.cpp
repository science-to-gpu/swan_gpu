// No-CUDA stubs for SWG_CUDA=OFF builds (lane stage2-unstruct-exec).
#include "unstruct/unstruct_exec.h"

namespace swg {
namespace unstruct {

bool unstruct_cuda_available() { return false; }

bool unstruct_solve_cuda(const UnstructCase&, UnstructState*, const UnstructRunOpts&,
                         UnstructSolveStats*, std::string* err) {
  if (err) *err = "unstruct_solve_cuda: built without CUDA (SWG_CUDA=OFF)";
  return false;
}

bool unstruct_cuda_unit_cell_geom(int32_t, int32_t, const real*, const real*,
                                  const int32_t*, real, UnstructCellGeom*, std::string* err) {
  if (err) *err = "CUDA unavailable";
  return false;
}

bool unstruct_cuda_unit_grad_depth_or_k(int32_t, int32_t, int32_t, int32_t, int32_t,
                                        int32_t, int32_t, real, real, real, real, real,
                                        const int32_t*, const int32_t*, const int32_t*,
                                        const int32_t*, const real*, const UnstructCellGeom*,
                                        int32_t, int32_t, const real*, const real*,
                                        real*, real*, real*, real*, std::string* err) {
  if (err) *err = "CUDA unavailable";
  return false;
}

bool unstruct_cuda_unit_grad_vel(int32_t, int32_t, int32_t, int32_t,
                                 real, real, real, real,
                                 const int32_t*, const int32_t*, const int32_t*,
                                 const int32_t*, const real*, const UnstructCellGeom*,
                                 int32_t, int32_t, const real*, const real*, const real*,
                                 real*, real*, real*, real*, std::string* err) {
  if (err) *err = "CUDA unavailable";
  return false;
}

bool unstruct_cuda_unit_stencil_pipeline(const UnstructParams&, const int32_t[3],
                                         real, real, real, real,
                                         real, real, const real*, const real*,
                                         real, real, real, real,
                                         const real*, const real*, const real*, const real*,
                                         const real*, const real*,
                                         const real*, const real*,
                                         const real*, const real*, const real*,
                                         const real*, const real*,
                                         real*, real*, real*, real*,
                                         int32_t*, int32_t*, int32_t*,
                                         int32_t*, int32_t*, UnstructSweepBounds*,
                                         real*, real*,
                                         real*, real*, real*, real*, std::string* err) {
  if (err) *err = "CUDA unavailable";
  return false;
}

bool unstruct_cuda_unit_conv(int32_t, int32_t, int32_t, int32_t,
                             real, real, real, const real[36],
                             const uint8_t*, const real*, const real*,
                             real*, real*, real*, real*, real*, real*,
                             real*, real*, real*, std::string* err) {
  if (err) *err = "CUDA unavailable";
  return false;
}

}  // namespace unstruct
}  // namespace swg
