// Device BOTLEV staging of the full-physics inverse batch (lane m2-inverse-fullphys; see batch_fullphys.h).
// Cost: one cudaPointerGetAttributes + one synchronous D2H of MCGRD floats per device-pointer update_bathymetry; never
// called inside a solve. Builds without CUDA refuse every device pointer (fail closed).
#include <string>
#include <vector>

#include "batch/batch_fullphys.h"

#if defined(SWG_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

namespace swg {
namespace batch {

bool fp_have_cuda() {
#if defined(SWG_HAVE_CUDA)
  return true;
#else
  return false;
#endif
}

bool fp_stage_device_botlev(const float* p, int64_t n, std::vector<float>* host, std::string* err) {
#if defined(SWG_HAVE_CUDA)
  if (!p || n < 1) {
    if (err) *err = "refused: empty device BOTLEV";
    return false;
  }
  cudaPointerAttributes a{};
  const cudaError_t ea = cudaPointerGetAttributes(&a, p);
  if (ea != cudaSuccess || a.type != cudaMemoryTypeDevice) {
    (void)cudaGetLastError();  // clear the error state of a failed attribute query (not a sticky error)
    if (err) *err = std::string("refused: BOTLEV flagged as device memory is not CUDA device memory (") +
                    (ea != cudaSuccess ? cudaGetErrorString(ea) : "host or managed pointer") + ")";
    return false;
  }
  host->resize(static_cast<size_t>(n));
  const cudaError_t ec = cudaMemcpy(host->data(), p, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost);
  if (ec != cudaSuccess) {
    (void)cudaGetLastError();
    host->clear();
    if (err) *err = std::string("refused: device BOTLEV copy failed (") + cudaGetErrorString(ec) + ")";
    return false;
  }
  return true;
#else
  (void)p;
  (void)n;
  (void)host;
  if (err) *err = "refused: device BOTLEV pointer in a build without CUDA";
  return false;
#endif
}

}  // namespace batch
}  // namespace swg
