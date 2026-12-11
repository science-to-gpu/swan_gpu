// CUDA executors for extended obstacles (obst_ext.h) and unstructured diffraction/force (unstruct_diff_force.h):
//   - SwanFindObstacles  (face-parallel, disjoint writes)
//   - SWOBST             (grid-point-parallel over (ix,iy), disjoint writes to CROSS(1:2, icc))
//   - SWOMPU BSBT        (point-parallel stencil crossing fallback)
//   - SPREDT             (point-level predictor on GPU)
//   - SwanIntgratSpc     (device execution of itype = 1..4)
//   - SwanDiffPar        (3 vertex-parallel kernels: moments -> DIFPARAM -> DIFPARDX/Y, global scratch, 0 spills)
//   - SwanComputeForce   (2 vertex-parallel kernels: radiation stress -> dual-centroid gradient fx/fy, 0 spills)
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "phys/setup_solver/obst_ext.h"
#include "phys/setup_solver/unstruct_diff_force.h"

namespace swg {
namespace phys {
namespace setup {
namespace cuda {

constexpr int kDm4Threads = 128;

// Helper to upload an ObstacleDesc array (with polyline pointers rebased into one contiguous device array).
struct DevObstacles {
  ObstacleDesc* d_obs = nullptr;
  real* d_x = nullptr;
  real* d_y = nullptr;
  int32_t n = 0;

  cudaError_t upload(const std::vector<ObstacleDesc>& host_obs, const std::vector<std::vector<real>>& xs,
                     const std::vector<std::vector<real>>& ys) {
    n = static_cast<int32_t>(host_obs.size());
    if (n <= 0) return cudaSuccess;
    size_t tot = 0;
    for (int32_t i = 0; i < n; ++i) tot += xs[static_cast<size_t>(i)].size();
    std::vector<real> fx, fy;
    fx.reserve(std::max<size_t>(1, tot));
    fy.reserve(std::max<size_t>(1, tot));
    std::vector<size_t> off(static_cast<size_t>(n), 0);
    for (int32_t i = 0; i < n; ++i) {
      off[static_cast<size_t>(i)] = fx.size();
      fx.insert(fx.end(), xs[static_cast<size_t>(i)].begin(), xs[static_cast<size_t>(i)].end());
      fy.insert(fy.end(), ys[static_cast<size_t>(i)].begin(), ys[static_cast<size_t>(i)].end());
    }
    cudaError_t e = cudaMalloc(&d_obs, static_cast<size_t>(n) * sizeof(ObstacleDesc));
    if (e != cudaSuccess) return e;
    e = cudaMalloc(&d_x, std::max<size_t>(1, fx.size()) * sizeof(real));
    if (e != cudaSuccess) return e;
    e = cudaMalloc(&d_y, std::max<size_t>(1, fy.size()) * sizeof(real));
    if (e != cudaSuccess) return e;
    if (!fx.empty()) {
      e = cudaMemcpy(d_x, fx.data(), fx.size() * sizeof(real), cudaMemcpyHostToDevice);
      if (e != cudaSuccess) return e;
      e = cudaMemcpy(d_y, fy.data(), fy.size() * sizeof(real), cudaMemcpyHostToDevice);
      if (e != cudaSuccess) return e;
    }
    std::vector<ObstacleDesc> dev_copy = host_obs;
    for (int32_t i = 0; i < n; ++i) {
      dev_copy[static_cast<size_t>(i)].xcrp = d_x + off[static_cast<size_t>(i)];
      dev_copy[static_cast<size_t>(i)].ycrp = d_y + off[static_cast<size_t>(i)];
      dev_copy[static_cast<size_t>(i)].trcf1d = nullptr;
      dev_copy[static_cast<size_t>(i)].trcf2d = nullptr;
    }
    return cudaMemcpy(d_obs, dev_copy.data(), static_cast<size_t>(n) * sizeof(ObstacleDesc), cudaMemcpyHostToDevice);
  }

  void free_all() {
    cudaFree(d_obs);
    cudaFree(d_x);
    cudaFree(d_y);
    d_obs = nullptr;
    d_x = nullptr;
    d_y = nullptr;
  }
};

// ---------------------------------------------------------------------------------------------------------------
// SwanFindObstacles CUDA

__global__ void k_find_obstacles(int32_t nfaces, const int32_t* fmarker, const int32_t* face_v1,
                                 const int32_t* face_v2, const real* vertx, const real* verty, int32_t numobs,
                                 const ObstacleDesc* obsts, int32_t* cross_out) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nfaces) return;
  cross_out[i] = swan_find_obstacles_face(i, fmarker[i], face_v1[i], face_v2[i], vertx, verty, numobs, obsts);
}

inline cudaError_t swan_find_obstacles_device(int32_t nfaces, const std::vector<int32_t>& fmarker,
                                              const std::vector<int32_t>& face_v1, const std::vector<int32_t>& face_v2,
                                              const std::vector<real>& vertx, const std::vector<real>& verty,
                                              const std::vector<ObstacleDesc>& obsts,
                                              const std::vector<std::vector<real>>& ox,
                                              const std::vector<std::vector<real>>& oy,
                                              std::vector<int32_t>& cross_out) {
  cross_out.assign(static_cast<size_t>(nfaces), 0);
  int32_t *dfm = nullptr, *dv1 = nullptr, *dv2 = nullptr, *dcr = nullptr;
  real *dvx = nullptr, *dvy = nullptr;
  DevObstacles dob;
  cudaError_t err = cudaSuccess;
  auto ck = [&](cudaError_t e) {
    if (e != cudaSuccess && err == cudaSuccess) err = e;
    return err == cudaSuccess;
  };
  if (ck(dob.upload(obsts, ox, oy)) && ck(cudaMalloc(&dfm, fmarker.size() * sizeof(int32_t))) &&
      ck(cudaMalloc(&dv1, face_v1.size() * sizeof(int32_t))) &&
      ck(cudaMalloc(&dv2, face_v2.size() * sizeof(int32_t))) && ck(cudaMalloc(&dvx, vertx.size() * sizeof(real))) &&
      ck(cudaMalloc(&dvy, verty.size() * sizeof(real))) &&
      ck(cudaMalloc(&dcr, static_cast<size_t>(nfaces) * sizeof(int32_t))) &&
      ck(cudaMemcpy(dfm, fmarker.data(), fmarker.size() * sizeof(int32_t), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dv1, face_v1.data(), face_v1.size() * sizeof(int32_t), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dv2, face_v2.data(), face_v2.size() * sizeof(int32_t), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dvx, vertx.data(), vertx.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dvy, verty.data(), verty.size() * sizeof(real), cudaMemcpyHostToDevice))) {
    k_find_obstacles<<<(nfaces + kDm4Threads - 1) / kDm4Threads, kDm4Threads>>>(nfaces, dfm, dv1, dv2, dvx, dvy, dob.n,
                                                                                dob.d_obs, dcr);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(cross_out.data(), dcr, cross_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
  }
  dob.free_all();
  cudaFree(dfm);
  cudaFree(dv1);
  cudaFree(dv2);
  cudaFree(dvx);
  cudaFree(dvy);
  cudaFree(dcr);
  return err;
}

// ---------------------------------------------------------------------------------------------------------------
// SWOBST CUDA

__global__ void k_swobst(int32_t mxc, int32_t myc, const int32_t* kgrpnt, const real* xcgrid, const real* ycgrid,
                         int32_t numobs, const ObstacleDesc* obsts, int32_t* cross_out) {
  const int32_t p = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (p >= mxc * myc) return;
  swobst_point_cross(p % mxc, p / mxc, mxc, kgrpnt, xcgrid, ycgrid, numobs, obsts, cross_out);
}

inline cudaError_t swobst_device(int32_t mxc, int32_t myc, int32_t mcgrd, const std::vector<int32_t>& kgrpnt,
                                 const std::vector<real>& xcgrid, const std::vector<real>& ycgrid,
                                 const std::vector<ObstacleDesc>& obsts, const std::vector<std::vector<real>>& ox,
                                 const std::vector<std::vector<real>>& oy, std::vector<int32_t>& cross_out) {
  cross_out.assign(static_cast<size_t>(2 * mcgrd), 0);
  int32_t *dkgr = nullptr, *dcr = nullptr;
  real *dxc = nullptr, *dyc = nullptr;
  DevObstacles dob;
  cudaError_t err = cudaSuccess;
  auto ck = [&](cudaError_t e) {
    if (e != cudaSuccess && err == cudaSuccess) err = e;
    return err == cudaSuccess;
  };
  if (ck(dob.upload(obsts, ox, oy)) && ck(cudaMalloc(&dkgr, kgrpnt.size() * sizeof(int32_t))) &&
      ck(cudaMalloc(&dxc, xcgrid.size() * sizeof(real))) && ck(cudaMalloc(&dyc, ycgrid.size() * sizeof(real))) &&
      ck(cudaMalloc(&dcr, cross_out.size() * sizeof(int32_t))) &&
      ck(cudaMemcpy(dkgr, kgrpnt.data(), kgrpnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dxc, xcgrid.data(), xcgrid.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dyc, ycgrid.data(), ycgrid.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemset(dcr, 0, cross_out.size() * sizeof(int32_t)))) {
    const int32_t npts = mxc * myc;
    k_swobst<<<(npts + kDm4Threads - 1) / kDm4Threads, kDm4Threads>>>(mxc, myc, dkgr, dxc, dyc, dob.n, dob.d_obs, dcr);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(cross_out.data(), dcr, cross_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
  }
  dob.free_all();
  cudaFree(dkgr);
  cudaFree(dxc);
  cudaFree(dyc);
  cudaFree(dcr);
  return err;
}

// ---------------------------------------------------------------------------------------------------------------
// SWOMPU obstacle BSBT fallback CUDA (batched over nquery stencil queries)

__global__ void k_swompu_bsbt(int32_t nq, int32_t numobs, const int32_t* propsl_in, const int32_t* swpdir_in,
                              const int32_t* kcgrd_all, const int32_t* cross, int32_t* propsl_out) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nq) return;
  propsl_out[i] = swompu_obstacle_bsbt_fallback(numobs, propsl_in[i], swpdir_in[i], kcgrd_all + i * 10, cross);
}

inline cudaError_t swompu_bsbt_device(int32_t numobs, const std::vector<int32_t>& propsl_in,
                                      const std::vector<int32_t>& swpdir_in, const std::vector<int32_t>& kcgrd_all,
                                      const std::vector<int32_t>& cross, std::vector<int32_t>& propsl_out) {
  const int32_t nq = static_cast<int32_t>(propsl_in.size());
  propsl_out.assign(static_cast<size_t>(nq), 0);
  int32_t *dp = nullptr, *ds = nullptr, *dk = nullptr, *dc = nullptr, *do_ = nullptr;
  cudaError_t err = cudaSuccess;
  auto ck = [&](cudaError_t e) {
    if (e != cudaSuccess && err == cudaSuccess) err = e;
    return err == cudaSuccess;
  };
  if (ck(cudaMalloc(&dp, propsl_in.size() * sizeof(int32_t))) &&
      ck(cudaMalloc(&ds, swpdir_in.size() * sizeof(int32_t))) &&
      ck(cudaMalloc(&dk, kcgrd_all.size() * sizeof(int32_t))) && ck(cudaMalloc(&dc, cross.size() * sizeof(int32_t))) &&
      ck(cudaMalloc(&do_, propsl_out.size() * sizeof(int32_t))) &&
      ck(cudaMemcpy(dp, propsl_in.data(), propsl_in.size() * sizeof(int32_t), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(ds, swpdir_in.data(), swpdir_in.size() * sizeof(int32_t), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dk, kcgrd_all.data(), kcgrd_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dc, cross.data(), cross.size() * sizeof(int32_t), cudaMemcpyHostToDevice))) {
    k_swompu_bsbt<<<(nq + kDm4Threads - 1) / kDm4Threads, kDm4Threads>>>(nq, numobs, dp, ds, dk, dc, do_);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(propsl_out.data(), do_, propsl_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
  }
  cudaFree(dp);
  cudaFree(ds);
  cudaFree(dk);
  cudaFree(dc);
  cudaFree(do_);
  return err;
}

// ---------------------------------------------------------------------------------------------------------------
// SPREDT CUDA

struct SpredtPointArgs {
  int32_t swpdir;
  int32_t isstop;
  int32_t kcgrd[3];
  int32_t ixcgrd[3];
  int32_t iycgrd[3];
  real rdx[2];
  real rdy[2];
};

__global__ void k_spredt_one(SpredtConst c, SpredtPointArgs a, const real* xcgrid, const real* ycgrid, const real* cax,
                             const real* cay, const int32_t* idcmin, const int32_t* idcmax, const uint8_t* anybin,
                             const real* obredf, real* ac2) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    spredt_point(c, a.swpdir, a.isstop, a.kcgrd, a.ixcgrd, a.iycgrd, a.rdx, a.rdy, xcgrid, ycgrid, cax, cay, idcmin,
                 idcmax, anybin, obredf, ac2);
  }
}

inline cudaError_t spredt_device(const SpredtConst& c, const SpredtPointArgs& a, const std::vector<real>& xcgrid,
                                 const std::vector<real>& ycgrid, const std::vector<real>& cax,
                                 const std::vector<real>& cay, const std::vector<int32_t>& idcmin,
                                 const std::vector<int32_t>& idcmax, const std::vector<uint8_t>& anybin,
                                 const std::vector<real>& obredf, std::vector<real>& ac2) {
  real *dxc = nullptr, *dyc = nullptr, *dcax = nullptr, *dcay = nullptr, *dobr = nullptr, *dac2 = nullptr;
  int32_t *dlo = nullptr, *dhi = nullptr;
  uint8_t* dab = nullptr;
  cudaError_t err = cudaSuccess;
  auto ck = [&](cudaError_t e) {
    if (e != cudaSuccess && err == cudaSuccess) err = e;
    return err == cudaSuccess;
  };
  if (ck(cudaMalloc(&dxc, xcgrid.size() * sizeof(real))) && ck(cudaMalloc(&dyc, ycgrid.size() * sizeof(real))) &&
      ck(cudaMalloc(&dcax, cax.size() * sizeof(real))) && ck(cudaMalloc(&dcay, cay.size() * sizeof(real))) &&
      ck(cudaMalloc(&dlo, idcmin.size() * sizeof(int32_t))) && ck(cudaMalloc(&dhi, idcmax.size() * sizeof(int32_t))) &&
      ck(cudaMalloc(&dab, anybin.size() * sizeof(uint8_t))) &&
      ck(cudaMalloc(&dobr, std::max<size_t>(1, obredf.size()) * sizeof(real))) &&
      ck(cudaMalloc(&dac2, ac2.size() * sizeof(real))) &&
      ck(cudaMemcpy(dxc, xcgrid.data(), xcgrid.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dyc, ycgrid.data(), ycgrid.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dcax, cax.data(), cax.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dcay, cay.data(), cay.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dlo, idcmin.data(), idcmin.size() * sizeof(int32_t), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dhi, idcmax.data(), idcmax.size() * sizeof(int32_t), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dab, anybin.data(), anybin.size() * sizeof(uint8_t), cudaMemcpyHostToDevice)) &&
      (!obredf.empty() ? ck(cudaMemcpy(dobr, obredf.data(), obredf.size() * sizeof(real), cudaMemcpyHostToDevice))
                       : true) &&
      ck(cudaMemcpy(dac2, ac2.data(), ac2.size() * sizeof(real), cudaMemcpyHostToDevice))) {
    k_spredt_one<<<1, 1>>>(c, a, dxc, dyc, dcax, dcay, dlo, dhi, dab, dobr, dac2);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(ac2.data(), dac2, ac2.size() * sizeof(real), cudaMemcpyDeviceToHost));
  }
  cudaFree(dxc);
  cudaFree(dyc);
  cudaFree(dcax);
  cudaFree(dcay);
  cudaFree(dlo);
  cudaFree(dhi);
  cudaFree(dab);
  cudaFree(dobr);
  cudaFree(dac2);
  return err;
}

// ---------------------------------------------------------------------------------------------------------------
// SwanIntgratSpc CUDA

__global__ void k_intgrat_spc_one(UnstructConst c, real p, real fmin, real fmax, const real* spcsig, const real* theta,
                                  const real* wpar, const real* ecs, real uloc, real vloc, const real* acloc,
                                  int32_t itype, real* val_out, uint32_t* ev_out) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    uint32_t ev = 0u;
    *val_out = swan_intgrat_spc(c, p, fmin, fmax, spcsig, theta, wpar, ecs, uloc, vloc, acloc, itype, &ev);
    *ev_out = ev;
  }
}

struct IntgratDeviceRun {
  real val = real(0.0f);
  uint32_t ev = 0u;
  cudaError_t err = cudaSuccess;
};

inline IntgratDeviceRun swan_intgrat_spc_device(const UnstructConst& c, real p, real fmin, real fmax,
                                                const std::vector<real>& spcsig, const std::vector<real>& theta,
                                                const std::vector<real>& wpar, const std::vector<real>& ecs, real uloc,
                                                real vloc, const std::vector<real>& acloc, int32_t itype) {
  IntgratDeviceRun out;
  real *dsig = nullptr, *dth = nullptr, *dwp = nullptr, *decs = nullptr, *dac = nullptr, *dval = nullptr;
  uint32_t* dev = nullptr;
  auto ck = [&](cudaError_t e) {
    if (e != cudaSuccess && out.err == cudaSuccess) out.err = e;
    return out.err == cudaSuccess;
  };
  if (ck(cudaMalloc(&dsig, spcsig.size() * sizeof(real))) && ck(cudaMalloc(&dth, theta.size() * sizeof(real))) &&
      ck(cudaMalloc(&dwp, wpar.size() * sizeof(real))) && ck(cudaMalloc(&decs, ecs.size() * sizeof(real))) &&
      ck(cudaMalloc(&dac, acloc.size() * sizeof(real))) && ck(cudaMalloc(&dval, sizeof(real))) &&
      ck(cudaMalloc(&dev, sizeof(uint32_t))) &&
      ck(cudaMemcpy(dsig, spcsig.data(), spcsig.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dth, theta.data(), theta.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dwp, wpar.data(), wpar.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(decs, ecs.data(), ecs.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dac, acloc.data(), acloc.size() * sizeof(real), cudaMemcpyHostToDevice))) {
    k_intgrat_spc_one<<<1, 1>>>(c, p, fmin, fmax, dsig, dth, dwp, decs, uloc, vloc, dac, itype, dval, dev);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(&out.val, dval, sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(&out.ev, dev, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  }
  cudaFree(dsig);
  cudaFree(dth);
  cudaFree(dwp);
  cudaFree(decs);
  cudaFree(dac);
  cudaFree(dval);
  cudaFree(dev);
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Shared device unstructured mesh uploader

struct DevUnstructMesh {
  real *xcugrd = nullptr, *ycugrd = nullptr, *verty = nullptr, *cell_cx = nullptr, *cell_cy = nullptr,
       *cell_area = nullptr;
  int32_t *vmarker = nullptr, *voff = nullptr, *vcid = nullptr, *vnxt = nullptr, *cv1 = nullptr, *cv2 = nullptr,
          *cv3 = nullptr;
  UnstructMeshView view{};

  cudaError_t upload(int32_t nverts, int32_t ncells, const std::vector<real>& xcu, const std::vector<real>& ycu,
                     const std::vector<real>& vy, const std::vector<int32_t>& vm, const std::vector<int32_t>& off,
                     const std::vector<int32_t>& cid, const std::vector<int32_t>& nxt, const std::vector<int32_t>& v1,
                     const std::vector<int32_t>& v2, const std::vector<int32_t>& v3, const std::vector<real>& cx,
                     const std::vector<real>& cy, const std::vector<real>& carea) {
    cudaError_t err = cudaSuccess;
    auto up_f = [&](real*& p, const std::vector<real>& h) {
      if (err != cudaSuccess) return;
      err = cudaMalloc(&p, std::max<size_t>(1, h.size()) * sizeof(real));
      if (err == cudaSuccess && !h.empty()) err = cudaMemcpy(p, h.data(), h.size() * sizeof(real), cudaMemcpyHostToDevice);
    };
    auto up_i = [&](int32_t*& p, const std::vector<int32_t>& h) {
      if (err != cudaSuccess) return;
      err = cudaMalloc(&p, std::max<size_t>(1, h.size()) * sizeof(int32_t));
      if (err == cudaSuccess && !h.empty())
        err = cudaMemcpy(p, h.data(), h.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    };
    up_f(xcugrd, xcu);
    up_f(ycugrd, ycu);
    up_f(verty, vy);
    up_i(vmarker, vm);
    up_i(voff, off);
    up_i(vcid, cid);
    up_i(vnxt, nxt);
    up_i(cv1, v1);
    up_i(cv2, v2);
    up_i(cv3, v3);
    up_f(cell_cx, cx);
    up_f(cell_cy, cy);
    up_f(cell_area, carea);
    view = UnstructMeshView{nverts, ncells, xcugrd, ycugrd, verty, vmarker, voff,
                            vcid,   vnxt,   cv1,    cv2,    cv3,   cell_cx, cell_cy, cell_area};
    return err;
  }

  void free_all() {
    cudaFree(xcugrd);
    cudaFree(ycugrd);
    cudaFree(verty);
    cudaFree(vmarker);
    cudaFree(voff);
    cudaFree(vcid);
    cudaFree(vnxt);
    cudaFree(cv1);
    cudaFree(cv2);
    cudaFree(cv3);
    cudaFree(cell_cx);
    cudaFree(cell_cy);
    cudaFree(cell_area);
  }
};

// ---------------------------------------------------------------------------------------------------------------
// SwanDiffPar CUDA (3 vertex-parallel kernels, 0 spills)

__global__ void k_diffpar_moments(UnstructConst c, int32_t nverts, const real* ac2, const real* dep2,
                                  const real* spcsig, const real* ecs_ones, real* kloc_all, real* cgloc_all, real* hs,
                                  real* k_arr, real* cg, uint32_t* ev_out) {
  const int32_t v = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (v >= nverts) return;
  const uint32_t ev = swan_diffpar_moments_vertex(c, v, ac2, dep2, spcsig, ecs_ones,
                                                  kloc_all + static_cast<size_t>(v) * static_cast<size_t>(c.msc),
                                                  cgloc_all + static_cast<size_t>(v) * static_cast<size_t>(c.msc),
                                                  hs[v], k_arr[v], cg[v]);
  if (ev != 0u) atomicOr(ev_out, ev);
}

__global__ void k_diffpar_param(UnstructConst c, UnstructMeshView m, const real* dep2, const real* hs,
                                const real* k_arr, const real* cg, real* difparam, uint32_t* ev_out) {
  const int32_t v = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (v >= m.nverts) return;
  const uint32_t ev = swan_diffpar_param_vertex(c, m, v, dep2, hs, k_arr, cg, difparam[v]);
  if (ev != 0u) atomicOr(ev_out, ev);
}

__global__ void k_diffpar_grad(UnstructConst c, UnstructMeshView m, const real* dep2, const real* difparam,
                               real* difpardx, real* difpardy, uint32_t* ev_out) {
  const int32_t v = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (v >= m.nverts) return;
  const uint32_t ev = swan_diffpar_grad_vertex(c, m, v, dep2, difparam, difpardx[v], difpardy[v]);
  if (ev != 0u) atomicOr(ev_out, ev);
}

struct UnstructDeviceRun {
  uint32_t ev = 0u;
  cudaError_t err = cudaSuccess;
};

inline UnstructDeviceRun swan_diffpar_device(const UnstructConst& c, int32_t nverts, int32_t ncells,
                                             const std::vector<real>& xcu, const std::vector<real>& ycu,
                                             const std::vector<real>& vy, const std::vector<int32_t>& vm,
                                             const std::vector<int32_t>& off, const std::vector<int32_t>& cid,
                                             const std::vector<int32_t>& nxt, const std::vector<int32_t>& v1,
                                             const std::vector<int32_t>& v2, const std::vector<int32_t>& v3,
                                             const std::vector<real>& cx, const std::vector<real>& cy,
                                             const std::vector<real>& carea, const std::vector<real>& ac2,
                                             const std::vector<real>& dep2, const std::vector<real>& spcsig,
                                             std::vector<real>& difparam, std::vector<real>& difpardx,
                                             std::vector<real>& difpardy) {
  UnstructDeviceRun out;
  difparam.assign(static_cast<size_t>(nverts), real(0.0f));
  difpardx.assign(static_cast<size_t>(nverts), real(0.0f));
  difpardy.assign(static_cast<size_t>(nverts), real(0.0f));
  std::vector<real> ones(static_cast<size_t>(c.mdc), real(1.0f));
  DevUnstructMesh dm;
  real *dac2 = nullptr, *ddep = nullptr, *dsig = nullptr, *dones = nullptr;
  real *dkl = nullptr, *dcgl = nullptr, *dhs = nullptr, *dk = nullptr, *dcg = nullptr;
  real *ddp = nullptr, *ddx = nullptr, *ddy = nullptr;
  uint32_t* dev = nullptr;
  auto ck = [&](cudaError_t e) {
    if (e != cudaSuccess && out.err == cudaSuccess) out.err = e;
    return out.err == cudaSuccess;
  };
  if (ck(dm.upload(nverts, ncells, xcu, ycu, vy, vm, off, cid, nxt, v1, v2, v3, cx, cy, carea)) &&
      ck(cudaMalloc(&dac2, ac2.size() * sizeof(real))) && ck(cudaMalloc(&ddep, dep2.size() * sizeof(real))) &&
      ck(cudaMalloc(&dsig, spcsig.size() * sizeof(real))) && ck(cudaMalloc(&dones, ones.size() * sizeof(real))) &&
      ck(cudaMalloc(&dkl, static_cast<size_t>(nverts * c.msc) * sizeof(real))) &&
      ck(cudaMalloc(&dcgl, static_cast<size_t>(nverts * c.msc) * sizeof(real))) &&
      ck(cudaMalloc(&dhs, static_cast<size_t>(nverts) * sizeof(real))) &&
      ck(cudaMalloc(&dk, static_cast<size_t>(nverts) * sizeof(real))) &&
      ck(cudaMalloc(&dcg, static_cast<size_t>(nverts) * sizeof(real))) &&
      ck(cudaMalloc(&ddp, static_cast<size_t>(nverts) * sizeof(real))) &&
      ck(cudaMalloc(&ddx, static_cast<size_t>(nverts) * sizeof(real))) &&
      ck(cudaMalloc(&ddy, static_cast<size_t>(nverts) * sizeof(real))) && ck(cudaMalloc(&dev, sizeof(uint32_t))) &&
      ck(cudaMemcpy(dac2, ac2.data(), ac2.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(ddep, dep2.data(), dep2.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dsig, spcsig.data(), spcsig.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dones, ones.data(), ones.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemset(dev, 0, sizeof(uint32_t)))) {
    const int nb = (nverts + kDm4Threads - 1) / kDm4Threads;
    k_diffpar_moments<<<nb, kDm4Threads>>>(c, nverts, dac2, ddep, dsig, dones, dkl, dcgl, dhs, dk, dcg, dev);
    k_diffpar_param<<<nb, kDm4Threads>>>(c, dm.view, ddep, dhs, dk, dcg, ddp, dev);
    k_diffpar_grad<<<nb, kDm4Threads>>>(c, dm.view, ddep, ddp, ddx, ddy, dev);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(difparam.data(), ddp, difparam.size() * sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(difpardx.data(), ddx, difpardx.size() * sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(difpardy.data(), ddy, difpardy.size() * sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(&out.ev, dev, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  }
  dm.free_all();
  cudaFree(dac2);
  cudaFree(ddep);
  cudaFree(dsig);
  cudaFree(dones);
  cudaFree(dkl);
  cudaFree(dcgl);
  cudaFree(dhs);
  cudaFree(dk);
  cudaFree(dcg);
  cudaFree(ddp);
  cudaFree(ddx);
  cudaFree(ddy);
  cudaFree(dev);
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// SwanComputeForce CUDA (2 vertex-parallel kernels, 0 spills)

__global__ void k_force_stress(UnstructConst c, int32_t nverts, const real* ac2, const real* dep2, const real* hs,
                               const real* spcsig, const real* spcdir, real* sxx, real* sxy, real* syy) {
  const int32_t v = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (v >= nverts) return;
  swan_force_stress_vertex(c, v, ac2, dep2, hs, spcsig, spcdir, sxx[v], sxy[v], syy[v]);
}

__global__ void k_force_grad(UnstructConst c, UnstructMeshView m, const real* dep2, const real* sxx, const real* sxy,
                             const real* syy, real* fx, real* fy, uint32_t* ev_out) {
  const int32_t v = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (v >= m.nverts) return;
  const uint32_t ev = swan_force_grad_vertex(c, m, v, dep2, sxx, sxy, syy, fx[v], fy[v]);
  if (ev != 0u) atomicOr(ev_out, ev);
}

inline UnstructDeviceRun swan_compute_force_device(const UnstructConst& c, int32_t nverts, int32_t ncells,
                                                   const std::vector<real>& xcu, const std::vector<real>& ycu,
                                                   const std::vector<real>& vy, const std::vector<int32_t>& vm,
                                                   const std::vector<int32_t>& off, const std::vector<int32_t>& cid,
                                                   const std::vector<int32_t>& nxt, const std::vector<int32_t>& v1,
                                                   const std::vector<int32_t>& v2, const std::vector<int32_t>& v3,
                                                   const std::vector<real>& cx, const std::vector<real>& cy,
                                                   const std::vector<real>& ac2, const std::vector<real>& dep2,
                                                   const std::vector<real>& hs, const std::vector<real>& spcsig,
                                                   const std::vector<real>& spcdir, std::vector<real>& fx,
                                                   std::vector<real>& fy) {
  UnstructDeviceRun out;
  fx.assign(static_cast<size_t>(nverts), real(0.0f));
  fy.assign(static_cast<size_t>(nverts), real(0.0f));
  std::vector<real> empty_area;
  DevUnstructMesh dm;
  real *dac2 = nullptr, *ddep = nullptr, *dhs = nullptr, *dsig = nullptr, *ddir = nullptr;
  real *dsxx = nullptr, *dsxy = nullptr, *dsyy = nullptr, *dfx = nullptr, *dfy = nullptr;
  uint32_t* dev = nullptr;
  auto ck = [&](cudaError_t e) {
    if (e != cudaSuccess && out.err == cudaSuccess) out.err = e;
    return out.err == cudaSuccess;
  };
  if (ck(dm.upload(nverts, ncells, xcu, ycu, vy, vm, off, cid, nxt, v1, v2, v3, cx, cy, empty_area)) &&
      ck(cudaMalloc(&dac2, ac2.size() * sizeof(real))) && ck(cudaMalloc(&ddep, dep2.size() * sizeof(real))) &&
      ck(cudaMalloc(&dhs, hs.size() * sizeof(real))) && ck(cudaMalloc(&dsig, spcsig.size() * sizeof(real))) &&
      ck(cudaMalloc(&ddir, spcdir.size() * sizeof(real))) &&
      ck(cudaMalloc(&dsxx, static_cast<size_t>(nverts) * sizeof(real))) &&
      ck(cudaMalloc(&dsxy, static_cast<size_t>(nverts) * sizeof(real))) &&
      ck(cudaMalloc(&dsyy, static_cast<size_t>(nverts) * sizeof(real))) &&
      ck(cudaMalloc(&dfx, static_cast<size_t>(nverts) * sizeof(real))) &&
      ck(cudaMalloc(&dfy, static_cast<size_t>(nverts) * sizeof(real))) && ck(cudaMalloc(&dev, sizeof(uint32_t))) &&
      ck(cudaMemcpy(dac2, ac2.data(), ac2.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(ddep, dep2.data(), dep2.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dhs, hs.data(), hs.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dsig, spcsig.data(), spcsig.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(ddir, spcdir.data(), spcdir.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemset(dev, 0, sizeof(uint32_t)))) {
    const int nb = (nverts + kDm4Threads - 1) / kDm4Threads;
    k_force_stress<<<nb, kDm4Threads>>>(c, nverts, dac2, ddep, dhs, dsig, ddir, dsxx, dsxy, dsyy);
    k_force_grad<<<nb, kDm4Threads>>>(c, dm.view, ddep, dsxx, dsxy, dsyy, dfx, dfy, dev);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(fx.data(), dfx, fx.size() * sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(fy.data(), dfy, fy.size() * sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(&out.ev, dev, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  }
  dm.free_all();
  cudaFree(dac2);
  cudaFree(ddep);
  cudaFree(dhs);
  cudaFree(dsig);
  cudaFree(ddir);
  cudaFree(dsxx);
  cudaFree(dsxy);
  cudaFree(dsyy);
  cudaFree(dfx);
  cudaFree(dfy);
  cudaFree(dev);
  return out;
}

}  // namespace cuda
}  // namespace setup
}  // namespace phys
}  // namespace swg
