// CUDA level-scheduled OPTG=5 unstructured mesh executor + single-routine GPU unit wrappers.
// Compiled with --fmad=false -Xptxas=-warn-spills,-warn-lmem-usage,-Werror (0 spills on sm_61 & sm_120).
#include "unstruct/unstruct_exec.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "core/lane.h"
#include "unstruct/unstruct_point.h"

#ifndef SWG_UNSTRUCT_MUTANTS
#define SWG_UNSTRUCT_MUTANTS 0
#endif

namespace swg {
namespace unstruct {
namespace {

constexpr bool kUnstructMutantsEnabled = (SWG_UNSTRUCT_MUTANTS != 0);
constexpr int32_t kMaxConcurrentSlots = 512;

template <class T>
struct DevBuf {
  T* ptr = nullptr;
  size_t count = 0;
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  ~DevBuf() {
    if (ptr) cudaFree(ptr);
  }
  bool alloc(size_t n, std::string* err) {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
    count = n;
    if (n == 0) return true;
    const cudaError_t e = cudaMalloc(&ptr, n * sizeof(T));
    if (e != cudaSuccess) {
      if (err) *err = std::string("cudaMalloc failed: ") + cudaGetErrorString(e);
      ptr = nullptr;
      count = 0;
      return false;
    }
    return true;
  }
  bool upload(const T* src, size_t n, std::string* err) {
    if (!alloc(n, err)) return false;
    if (n == 0) return true;
    const cudaError_t e = cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
      if (err) *err = std::string("cudaMemcpy H2D failed: ") + cudaGetErrorString(e);
      return false;
    }
    return true;
  }
  bool upload_vec(const std::vector<T>& v, std::string* err) {
    return upload(v.empty() ? nullptr : v.data(), v.size(), err);
  }
  bool download(T* dst, size_t n, std::string* err) const {
    if (n == 0) return true;
    const cudaError_t e = cudaMemcpy(dst, ptr, n * sizeof(T), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
      if (err) *err = std::string("cudaMemcpy D2H failed: ") + cudaGetErrorString(e);
      return false;
    }
    return true;
  }
  bool zero(std::string* err) {
    if (!ptr || count == 0) return true;
    const cudaError_t e = cudaMemset(ptr, 0, count * sizeof(T));
    if (e != cudaSuccess) {
      if (err) *err = std::string("cudaMemset failed: ") + cudaGetErrorString(e);
      return false;
    }
    return true;
  }
};

bool check_cuda(cudaError_t e, const char* what, std::string* err) {
  if (e == cudaSuccess) return true;
  if (err) *err = std::string(what) + ": " + cudaGetErrorString(e);
  return false;
}

// ---- Device Kernels -------------------------------------------------------------------------------------

__global__ void unstruct_init_iter_kernel(const UnstructDeviceViews* vp) {
  const UnstructDeviceViews& v = *vp;
  const UnstructParams& p = v.p;
  const int32_t iv = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (iv >= p.nverts) return;

  const int64_t nv = p.nverts;
  if (p.itriad > 0) {
    if (p.jursel >= 0) v.compda[static_cast<int64_t>(p.jursel) * nv + iv] = real(0.0f);
    if (p.jbiph >= 0) v.compda[static_cast<int64_t>(p.jbiph) * nv + iv] = real(0.0f);
  }
  if (p.jqb >= 0) v.compda[static_cast<int64_t>(p.jqb) * nv + iv] = real(0.0f);

  const int32_t lo = v.vcell_ptr[iv];
  const int32_t hi = v.vcell_ptr[iv + 1];
  if (v.active[iv] != 0u) {
    for (int32_t k = lo; k < hi; ++k) v.updated[k] = 0;
  } else {
    for (int32_t k = lo; k < hi; ++k) v.updated[k] = v.vcell[k] + 1;
    real* ac = v.ac2 + static_cast<int64_t>(iv) * p.nb;
    for (int32_t b = 0; b < p.nb; ++b) ac[b] = real(0.0f);
  }
}

template <bool kMutants>
__global__ void unstruct_level_kernel(const UnstructDeviceViews* vp, UnstructSweepArgs sa) {
  const int32_t idx = sa.slot_offset + static_cast<int32_t>(blockIdx.x);
  if (idx >= sa.level_count) return;
  const int32_t ivert0 = sa.level_verts[idx];
  real* w = vp->slots + static_cast<int64_t>(blockIdx.x) * vp->ws.total_reals;
  BlockLane lane;
  unstruct_solve_vertex<kMutants>(vp, ivert0, sa, w, lane);
}

__global__ void unstruct_conv_stopc_kernel(const UnstructDeviceViews* vp, int32_t* counts_out) {
  const UnstructDeviceViews& v = *vp;
  const UnstructParams& p = v.p;
  const int32_t iv = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (iv >= p.nverts) return;

  const int64_t nv = p.nverts;
  real* delhs = (p.jdhs >= 0) ? (v.compda + static_cast<int64_t>(p.jdhs) * nv) : nullptr;
  real* deltm = (p.jdtm >= 0) ? (v.compda + static_cast<int64_t>(p.jdtm) * nv) : nullptr;
  const uint8_t act = v.active[iv];
  const int32_t conv = unstruct_conv_stopc_vertex(
      iv, p.mdc, p.msc, p.pi2, p.frintf, p.ddir,
      p.pnums[0], p.pnums[1], p.pnums[2], p.pnums[14], p.pnums[15],
      act, v.spcsig, v.ac2, v.hscurr, v.hsprev, v.hsdifc,
      v.tmcurr, v.tmprev, v.tmdifc, delhs, deltm);
  if (act != 0u) atomicAdd(&counts_out[0], 1);
  if (conv != 0) atomicAdd(&counts_out[1], 1);
}

// Exact ascending-vertex mean for SwanConvAccur (matches SwanConvAccur.ftn90:127-147 serial sum).
__global__ void unstruct_conv_accur_means_kernel(const UnstructDeviceViews* vp, real* means_out, int32_t* nwet_out) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const UnstructDeviceViews& v = *vp;
  const UnstructParams& p = v.p;
  int32_t nwetp = 0;
  real hsmean = real(0.0f);
  real tmmean = real(0.0f);
  for (int32_t iv = 0; iv < p.nverts; ++iv) {
    if (v.active[iv] != 0u) {
      ++nwetp;
      hsmean = math::detail::add_f(hsmean, v.hscurr[iv]);
      tmmean = math::detail::add_f(tmmean, v.tmcurr[iv]);
    }
  }
  if (nwetp > 0) {
    hsmean = math::detail::div_f(hsmean, static_cast<real>(nwetp));
    tmmean = math::detail::div_f(tmmean, static_cast<real>(nwetp));
  }
  means_out[0] = hsmean;
  means_out[1] = tmmean;
  nwet_out[0] = nwetp;
  nwet_out[1] = 0;
}

__global__ void unstruct_conv_accur_kernel(const UnstructDeviceViews* vp, const real* means_in, int32_t* counts_out) {
  const UnstructDeviceViews& v = *vp;
  const UnstructParams& p = v.p;
  const int32_t iv = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (iv >= p.nverts) return;

  const int64_t nv = p.nverts;
  real* delhs = (p.jdhs >= 0) ? (v.compda + static_cast<int64_t>(p.jdhs) * nv) : nullptr;
  real* deltm = (p.jdtm >= 0) ? (v.compda + static_cast<int64_t>(p.jdtm) * nv) : nullptr;
  const int32_t conv = unstruct_conv_accur_vertex(
      iv, p.mdc, p.msc, p.pi2, p.frintf, p.ddir,
      p.pnums[0], p.pnums[14], p.pnums[15], means_in[0], means_in[1],
      v.active[iv], v.spcsig, v.ac2, v.hscurr, v.tmcurr, delhs, deltm);
  if (conv != 0) atomicAdd(&counts_out[1], 1);
}

// ---- Single-routine GPU unit kernels (for verbatim .o parity testing) -----------------------------------

__global__ void unit_cell_geom_kernel(int32_t nc, const real* vx, const real* vy,
                                      const int32_t* cellv_1b, real pi, UnstructCellGeom* out) {
  const int32_t ic = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (ic >= nc) return;
  out[ic] = unstruct_cell_geom(cellv_1b[3 * ic + 0], cellv_1b[3 * ic + 1], cellv_1b[3 * ic + 2], vx, vy, pi);
}

__global__ void unit_grad_depth_kernel(int32_t nv, int32_t msc, int32_t irefr, int32_t itfre, int32_t icur,
                                       int32_t pnums32, int32_t kspher, real depmin, real grav,
                                       real degrad, real lendeg, real yoffs,
                                       const int32_t* vcell_ptr, const int32_t* vcell, const int32_t* vnextcell,
                                       const int32_t* vmarker, const real* vert_y, const UnstructCellGeom* cells,
                                       const real* dep2, const real* spcsig,
                                       real* dhdx, real* dhdy, real* dkdx, real* dkdy) {
  const int32_t iv = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (iv >= nv) return;
  real gx = real(0.0f), gy = real(0.0f);
  unstruct_grad_depth_or_k<false>(iv, msc, irefr, itfre, icur, pnums32, kspher, depmin, grav,
                                  degrad, lendeg, yoffs, vcell_ptr, vcell, vnextcell, vmarker,
                                  vert_y, nullptr, cells, dep2, spcsig, kUnsMutNone,
                                  gx, gy, dkdx + static_cast<int64_t>(iv) * msc,
                                  dkdy + static_cast<int64_t>(iv) * msc);
  dhdx[iv] = gx;
  dhdy[iv] = gy;
}

__global__ void unit_grad_vel_kernel(int32_t nv, int32_t irefr, int32_t itfre, int32_t kspher,
                                     real depmin, real degrad, real lendeg, real yoffs,
                                     const int32_t* vcell_ptr, const int32_t* vcell, const int32_t* vnextcell,
                                     const int32_t* vmarker, const real* vert_y, const UnstructCellGeom* cells,
                                     const real* dep2, const real* ux2, const real* uy2,
                                     real* duxdx, real* duxdy, real* duydx, real* duydy) {
  const int32_t iv = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (iv >= nv) return;
  real a = real(0.0f), b = real(0.0f), c = real(0.0f), d = real(0.0f);
  unstruct_grad_vel(iv, irefr, itfre, kspher, depmin, degrad, lendeg, yoffs,
                    vcell_ptr, vcell, vnextcell, vmarker, vert_y, nullptr, cells,
                    dep2, ux2, uy2, a, b, c, d);
  duxdx[iv] = a;
  duxdy[iv] = b;
  duydx[iv] = c;
  duydy[iv] = d;
}

struct UnitStencilArgs {
  UnstructParams p;
  int32_t vs0[3];
  real rdx0, rdx1, rdy0, rdy1;
  real dhdx, dhdy, duxdx, duxdy, duydx, duydy;
  const real* dkdx;
  const real* dkdy;
  const real* dep1;
  const real* dep2;
  const real* ux2;
  const real* uy2;
  const real* vert_y;
  const real* spcsig;
  const real* ecos;
  const real* esin;
  const real* coscos;
  const real* sincos;
  const real* sinsin;
  const real* ac2;
  const real* ac1;
  real* kwave;
  real* cgo;
  real* cax;
  real* cay;
  int32_t* idcmin;
  int32_t* idcmax;
  real* anybin_r;
  int32_t* iscmin;
  int32_t* iscmax;
  UnstructSweepBounds* sb;
  real* cad;
  real* cas;
  real* amat_d;
  real* amat_l;
  real* amat_u;
  real* rhs;
};

__global__ void unit_stencil_pipeline_kernel(const UnitStencilArgs* ap) {
  const UnitStencilArgs& a = *ap;
  const UnstructParams& p = a.p;
  BlockLane lane;
  unstruct_disp_parm(a.vs0, p.msc, p.depmin, p.grav, a.dep2, a.spcsig, a.kwave, a.cgo, lane);
  lane.barrier();
  unstruct_propvel_x(a.vs0, p.mdc, p.msc, p.icur, a.cgo, a.ecos, a.esin, a.ux2, a.uy2, a.cax, a.cay, lane);
  lane.barrier();
  if (lane.leader()) {
    *a.sb = unstruct_sweep_sel(p.mdc, p.msc, p.icur, p.fulcir, a.cax, a.cay,
                               a.rdx0, a.rdx1, a.rdy0, a.rdy1,
                               a.idcmin, a.idcmax, a.anybin_r, a.iscmin, a.iscmax);
  }
  lane.barrier();
  const int32_t idtot = a.sb->idtot;
  if (idtot > 0) {
    const int32_t iddlow = a.sb->iddlow;
    const int32_t iddtop = a.sb->iddtop;
    const int32_t isslow = a.sb->isslow;
    const int32_t isstop = a.sb->isstop;
    uint32_t c1 = 0u, c2 = 0u;
    unstruct_propvel_s<false>(a.vs0, p.mdc, p.msc, p.irefr, p.itfre, p.dyndep, p.icur, p.kspher,
                              iddlow, iddtop, p.depmin, p.ddir, p.frintf, p.pi2,
                              p.degrad, p.rearth, p.yoffs, p.rdtim, p.pnums,
                              a.ux2, a.uy2, a.dep1, a.dep2, a.vert_y, nullptr,
                              a.cax, a.cay, a.kwave, a.cgo, a.spcsig,
                              a.ecos, a.esin, a.coscos, a.sincos, a.sinsin,
                              a.rdx0, a.rdx1, a.rdy0, a.rdy1,
                              a.dhdx, a.dhdy, a.dkdx, a.dkdy,
                              a.duxdx, a.duxdy, a.duydx, a.duydy,
                              kUnsMutNone, a.cad, a.cas, c1, c2, lane);
    const int32_t nb = p.nb;
    real* amat_d = a.amat_d;
    real* amat_l = a.amat_l;
    real* amat_u = a.amat_u;
    real* rhs = a.rhs;
    lane.for_bins(nb, [=](int32_t i) {
      amat_d[i] = real(0.0f);
      amat_l[i] = real(0.0f);
      amat_u[i] = real(0.0f);
      rhs[i] = real(0.0f);
    });
    lane.barrier();
    real cl0 = real(1.0f), cl1 = real(1.0f), cl2 = real(1.0f);
    if (p.kspher > 0) {
      cl0 = detail::cos_strict_r(math::detail::mul_f(p.degrad, math::detail::add_f(a.vert_y[a.vs0[0]], p.yoffs)));
      cl1 = detail::cos_strict_r(math::detail::mul_f(p.degrad, math::detail::add_f(a.vert_y[a.vs0[1]], p.yoffs)));
      cl2 = detail::cos_strict_r(math::detail::mul_f(p.degrad, math::detail::add_f(a.vert_y[a.vs0[2]], p.yoffs)));
    }
    unstruct_transp_x<false>(a.vs0, p.mdc, nb, isslow, isstop, p.kspher, p.nstatc, p.itermx, p.rdtim,
                             cl0, cl1, cl2, a.rdx0, a.rdx1, a.rdy0, a.rdy1,
                             a.idcmin, a.idcmax, a.cax, a.cay, a.ac2, a.ac1, kUnsMutNone,
                             amat_d, rhs, lane);
    if (p.irefr != 0) {
      unstruct_strsd(a.vs0[0], p.mdc, nb, isstop, p.fulcir, p.ddir, p.pnums[5],
                     a.idcmin, a.idcmax, a.anybin_r, a.cad, a.ac2,
                     amat_l, amat_d, amat_u, rhs, lane);
    }
  }
}

}  // namespace

bool unstruct_cuda_available() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

bool unstruct_solve_cuda(const UnstructCase& c, UnstructState* state, const UnstructRunOpts& opts,
                         UnstructSolveStats* stats, std::string* err) {
  if (!state) {
    if (err) *err = "unstruct_solve_cuda: null state";
    return false;
  }
  if (!kUnstructMutantsEnabled && opts.mutant != kUnsMutNone) {
    if (err) *err = "unstruct_solve_cuda: mutants disabled in release build";
    return false;
  }
  if (!c.p.have_wavage || !std::isfinite(c.p.wavage) || c.p.wavage != real(0.0f)) {
    if (err)
      *err = "unstruct_solve_cuda: fail-closed on missing/non-zero/non-finite WAVAGE (anti-GSE SwanGSECorr not admitted)";
    return false;
  }
  if (!unstruct_cuda_available()) {
    if (err) *err = "unstruct_solve_cuda: no CUDA device available";
    return false;
  }

  const auto t0 = std::chrono::steady_clock::now();
  UnstructParams p = c.p;
  if constexpr (kUnstructMutantsEnabled) p.mutant = opts.mutant;
  const int32_t nv = p.nverts;
  const int32_t nb = p.nb;
  const int32_t itermx = (opts.max_iters_override > 0) ? opts.max_iters_override : p.itermx;

  if (state->ac2.size() != static_cast<size_t>(nv) * static_cast<size_t>(nb) ||
      state->compda.size() != static_cast<size_t>(nv) * static_cast<size_t>(p.mcmvar)) {
    if (err) *err = "unstruct_solve_cuda: state buffer size mismatch";
    return false;
  }

  // Prepare schedules (with optional within-level permutation or validation-only DAG mutant)
  const bool merge_mut = kUnstructMutantsEnabled && (opts.mutant == kUnsMutDropDagEdge);
  std::vector<UnstructLevelSched> swp_scheds(static_cast<size_t>(p.nsweep));
  int32_t max_w = 1;
  for (int32_t s = 0; s < p.nsweep; ++s) {
    swp_scheds[static_cast<size_t>(s)] = prepare_run_schedule(
        c.sweep_scheds[static_cast<size_t>(s)],
        opts.perm_seed ? (opts.perm_seed + static_cast<uint32_t>(s * 17)) : 0u, merge_mut);
    if (swp_scheds[static_cast<size_t>(s)].max_width > max_w)
      max_w = swp_scheds[static_cast<size_t>(s)].max_width;
  }
  const UnstructLevelSched swp1_sched = prepare_run_schedule(
      c.sweep1_sched, opts.perm_seed ? (opts.perm_seed + 997u) : 0u, merge_mut);
  if (swp1_sched.max_width > max_w) max_w = swp1_sched.max_width;
  const int32_t n_slots = std::min(max_w, kMaxConcurrentSlots);

  // Concatenate all sweep level vertex arrays into one device buffer (zero H2D during solve!)
  std::vector<int32_t> h_level_verts_all;
  std::vector<int32_t> swp_base(static_cast<size_t>(p.nsweep), 0);
  for (int32_t s = 0; s < p.nsweep; ++s) {
    swp_base[static_cast<size_t>(s)] = static_cast<int32_t>(h_level_verts_all.size());
    h_level_verts_all.insert(h_level_verts_all.end(),
                             swp_scheds[static_cast<size_t>(s)].level_verts.begin(),
                             swp_scheds[static_cast<size_t>(s)].level_verts.end());
  }
  const int32_t swp1_base = static_cast<int32_t>(h_level_verts_all.size());
  h_level_verts_all.insert(h_level_verts_all.end(), swp1_sched.level_verts.begin(), swp1_sched.level_verts.end());

  // Device allocations (once per solve; zero allocation inside iteration/sweep loop)
  DevBuf<int32_t> d_vcell_ptr, d_vcell, d_vnextcell, d_vmarker, d_updated, d_level_verts, d_conv_counts;
  DevBuf<real> d_vx, d_vy, d_coslat, d_tanlat, d_spcsig, d_spcdir_th, d_ecos, d_esin, d_coscos, d_sincos, d_sinsin;
  DevBuf<real> d_sigpow, d_af11, d_qtl1, d_qtl2, d_ac2, d_ac1, d_compda, d_slots, d_means;
  DevBuf<real> d_hscurr, d_hsprev, d_hsdifc, d_tmcurr, d_tmprev, d_tmdifc;
  DevBuf<UnstructCellGeom> d_cells;
  DevBuf<UnstructWindPt> d_wind_pts;
  DevBuf<uint8_t> d_active;
  DevBuf<unsigned long long> d_counters;
  DevBuf<UnstructDeviceViews> d_views;

  std::vector<real> h_zero_nv(static_cast<size_t>(nv), real(0.0f));
  std::vector<real> h_hsprev_init(static_cast<size_t>(nv), real(99999.0f));

  if (!d_vcell_ptr.upload_vec(c.vcell_ptr, err) || !d_vcell.upload_vec(c.vcell, err) ||
      !d_vnextcell.upload_vec(c.vnextcell, err) || !d_vmarker.upload_vec(c.vmarker, err) ||
      !d_vx.upload_vec(c.vert_x, err) || !d_vy.upload_vec(c.vert_y, err) ||
      !d_coslat.upload_vec(c.coslat, err) || !d_tanlat.upload_vec(c.tanlat, err) ||
      !d_cells.upload_vec(c.cells, err) || !d_spcsig.upload_vec(c.spcsig, err) ||
      !d_spcdir_th.upload_vec(c.spcdir_th, err) || !d_ecos.upload_vec(c.ecos, err) ||
      !d_esin.upload_vec(c.esin, err) || !d_coscos.upload_vec(c.coscos, err) ||
      !d_sincos.upload_vec(c.sincos, err) || !d_sinsin.upload_vec(c.sinsin, err) ||
      !d_sigpow.upload_vec(c.sigpow, err) || !d_wind_pts.upload_vec(c.wind_pts, err) ||
      !d_af11.upload_vec(c.af11, err) || !d_qtl1.upload_vec(c.qtl1, err) ||
      !d_qtl2.upload_vec(c.qtl2, err) || !d_ac2.upload_vec(state->ac2, err) ||
      !d_ac1.upload_vec(c.init_ac1, err) || !d_compda.upload_vec(state->compda, err) ||
      !d_active.upload_vec(c.active, err) || !d_updated.alloc(static_cast<size_t>(p.nnz), err) ||
      !d_hscurr.upload_vec(h_zero_nv, err) || !d_hsprev.upload_vec(h_hsprev_init, err) ||
      !d_hsdifc.upload_vec(h_zero_nv, err) || !d_tmcurr.upload_vec(h_zero_nv, err) ||
      !d_tmprev.upload_vec(h_zero_nv, err) || !d_tmdifc.upload_vec(h_zero_nv, err) ||
      !d_slots.alloc(static_cast<size_t>(n_slots) * static_cast<size_t>(c.ws.total_reals), err) ||
      !d_counters.alloc(kUnsNumCounters, err) || !d_counters.zero(err) ||
      !d_level_verts.upload_vec(h_level_verts_all, err) ||
      !d_conv_counts.alloc(2, err) || !d_means.alloc(2, err)) {
    return false;
  }

  UnstructDeviceViews hv{};
  hv.p = p;
  hv.ws = c.ws;
  hv.vcell_ptr = d_vcell_ptr.ptr;
  hv.vcell = d_vcell.ptr;
  hv.vnextcell = d_vnextcell.ptr;
  hv.vmarker = d_vmarker.ptr;
  hv.vert_x = d_vx.ptr;
  hv.vert_y = d_vy.ptr;
  hv.coslat = d_coslat.ptr;
  hv.tanlat = d_tanlat.ptr;
  hv.cells = d_cells.ptr;
  hv.spcsig = d_spcsig.ptr;
  hv.spcdir_th = d_spcdir_th.ptr;
  hv.ecos = d_ecos.ptr;
  hv.esin = d_esin.ptr;
  hv.coscos = d_coscos.ptr;
  hv.sincos = d_sincos.ptr;
  hv.sinsin = d_sinsin.ptr;
  hv.sigpow = d_sigpow.ptr;
  hv.wind_pts = d_wind_pts.ptr;
  hv.af11 = d_af11.ptr;
  hv.qtl1 = d_qtl1.ptr;
  hv.qtl2 = d_qtl2.ptr;
  hv.ac2 = d_ac2.ptr;
  hv.ac1 = d_ac1.ptr;
  hv.compda = d_compda.ptr;
  hv.active = d_active.ptr;
  hv.updated = d_updated.ptr;
  hv.hscurr = d_hscurr.ptr;
  hv.hsprev = d_hsprev.ptr;
  hv.hsdifc = d_hsdifc.ptr;
  hv.tmcurr = d_tmcurr.ptr;
  hv.tmprev = d_tmprev.ptr;
  hv.tmdifc = d_tmdifc.ptr;
  hv.slots = d_slots.ptr;
  hv.n_slots = n_slots;
  hv.counters = d_counters.ptr;
  if (!d_views.upload(&hv, 1, err)) return false;

  UnstructSolveStats st;
  st.backend = "cuda";
  const bool fguess_on = (p.fguess != 0) && !(kUnstructMutantsEnabled && opts.mutant == kUnsMutDisableFguess);
  const int32_t init_blocks = (nv + 127) / 128;

  for (int32_t iter = 1; iter <= itermx; ++iter) {
    unstruct_init_iter_kernel<<<init_blocks, 128>>>(d_views.ptr);

    UnstructSweepArgs sa{};
    sa.iter = iter;
    if (fguess_on && iter == 1) {
      sa.eff_iwind = 2;
      sa.eff_iwcap = 0;
      sa.eff_iquad = 0;
      sa.eff_pn20 = real(1.0e22f);
      sa.eff_pn30 = real(0.0f);
    } else {
      sa.eff_iwind = p.iwind;
      sa.eff_iwcap = p.iwcap;
      sa.eff_iquad = p.iquad;
      sa.eff_pn20 = p.pnums[19];
      sa.eff_pn30 = p.pnums[29];
    }

    const int32_t n = (iter < p.itswp || p.fulcir == 0) ? p.nsweep : 1;
    sa.n_sweeps = n;
    real sdir = math::detail::add_f(p.asort, math::detail::div_f(p.pi, static_cast<real>(n)));
    const real sdir_step = math::detail::div_f(p.pi2, static_cast<real>(n));

    for (int32_t swpdir = 1; swpdir <= n; ++swpdir) {
      sa.swpdir = swpdir;
      sa.sdir = sdir;
      const UnstructLevelSched& sched = (n == 1) ? swp1_sched : swp_scheds[static_cast<size_t>(swpdir - 1)];
      const int32_t base_off = (n == 1) ? swp1_base : swp_base[static_cast<size_t>(swpdir - 1)];
      const int32_t nl = sched.nlevels();
      for (int32_t l = 0; l < nl; ++l) {
        const int32_t lo = sched.level_ptr[static_cast<size_t>(l)];
        const int32_t hi = sched.level_ptr[static_cast<size_t>(l + 1)];
        const int32_t cnt = hi - lo;
        if (cnt <= 0) continue;
        sa.level_verts = d_level_verts.ptr + base_off + lo;
        sa.level_count = cnt;
        for (int32_t off = 0; off < cnt; off += n_slots) {
          const int32_t chunk = std::min(n_slots, cnt - off);
          sa.slot_offset = off;
          // 1 warp (32 threads) per vertex CTA -> zero inter-warp SMEM hazards
          unstruct_level_kernel<kUnstructMutantsEnabled><<<chunk, 32>>>(d_views.ptr, sa);
        }
      }
      sdir = math::detail::add_f(sdir, sdir_step);
    }

    // Convergence check (only 8 bytes D2H per iteration!)
    if (!d_conv_counts.zero(err)) return false;
    if (p.stop_mode == 0) {
      unstruct_conv_accur_means_kernel<<<1, 1>>>(d_views.ptr, d_means.ptr, d_conv_counts.ptr);
      unstruct_conv_accur_kernel<<<init_blocks, 128>>>(d_views.ptr, d_means.ptr, d_conv_counts.ptr);
    } else {
      unstruct_conv_stopc_kernel<<<init_blocks, 128>>>(d_views.ptr, d_conv_counts.ptr);
    }
    if (!check_cuda(cudaGetLastError(), "unstruct kernel launch", err)) return false;
    int32_t h_counts[2] = {0, 0};
    if (!d_conv_counts.download(h_counts, 2, err)) return false;
    real accur = unstruct_conv_pct(h_counts[1], h_counts[0]);
    if (iter == 1) accur = real(-9999.0f);

    st.log.push_back(UnstructIterLog{iter, accur, h_counts[0], h_counts[1], n});
    st.iterations = iter;
    if (accur >= p.pnums[3]) break;
  }

  if (!check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize", err)) return false;
  if (!d_ac2.download(state->ac2.data(), state->ac2.size(), err) ||
      !d_compda.download(state->compda.data(), state->compda.size(), err)) {
    return false;
  }
  unsigned long long h_cnt[kUnsNumCounters] = {};
  if (!d_counters.download(h_cnt, kUnsNumCounters, err)) return false;
  for (int32_t i = 0; i < kUnsNumCounters; ++i) st.counters[i] = static_cast<uint64_t>(h_cnt[i]);

  const auto t1 = std::chrono::steady_clock::now();
  st.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (stats) *stats = std::move(st);
  return true;
}

// ---- Single-routine GPU unit wrappers -------------------------------------------------------------------

bool unstruct_cuda_unit_cell_geom(int32_t nv, int32_t nc, const real* vx, const real* vy,
                                  const int32_t* cellv_1b, real pi, UnstructCellGeom* out, std::string* err) {
  DevBuf<real> d_vx, d_vy;
  DevBuf<int32_t> d_cv;
  DevBuf<UnstructCellGeom> d_out;
  if (!d_vx.upload(vx, static_cast<size_t>(nv), err) || !d_vy.upload(vy, static_cast<size_t>(nv), err) ||
      !d_cv.upload(cellv_1b, static_cast<size_t>(3 * nc), err) || !d_out.alloc(static_cast<size_t>(nc), err))
    return false;
  unit_cell_geom_kernel<<<(nc + 127) / 128, 128>>>(nc, d_vx.ptr, d_vy.ptr, d_cv.ptr, pi, d_out.ptr);
  if (!check_cuda(cudaDeviceSynchronize(), "unit_cell_geom", err)) return false;
  return d_out.download(out, static_cast<size_t>(nc), err);
}

bool unstruct_cuda_unit_grad_depth_or_k(int32_t nv, int32_t msc, int32_t irefr, int32_t itfre, int32_t icur,
                                        int32_t pnums32, int32_t kspher, real depmin, real grav,
                                        real degrad, real lendeg, real yoffs,
                                        const int32_t* vcell_ptr, const int32_t* vcell, const int32_t* vnextcell,
                                        const int32_t* vmarker, const real* vert_y, const UnstructCellGeom* cells,
                                        int32_t ncells, int32_t nnz, const real* dep2, const real* spcsig,
                                        real* dhdx, real* dhdy, real* dkdx, real* dkdy, std::string* err) {
  DevBuf<int32_t> d_vp, d_vc, d_vn, d_vm;
  DevBuf<real> d_vy, d_dep2, d_sig, d_gx, d_gy, d_kx, d_ky;
  DevBuf<UnstructCellGeom> d_cells;
  if (!d_vp.upload(vcell_ptr, static_cast<size_t>(nv + 1), err) ||
      !d_vc.upload(vcell, static_cast<size_t>(nnz), err) ||
      !d_vn.upload(vnextcell, static_cast<size_t>(nnz), err) ||
      !d_vm.upload(vmarker, static_cast<size_t>(nv), err) ||
      !d_vy.upload(vert_y, static_cast<size_t>(nv), err) ||
      !d_cells.upload(cells, static_cast<size_t>(ncells), err) ||
      !d_dep2.upload(dep2, static_cast<size_t>(nv), err) ||
      !d_sig.upload(spcsig, static_cast<size_t>(msc), err) ||
      !d_gx.alloc(static_cast<size_t>(nv), err) || !d_gy.alloc(static_cast<size_t>(nv), err) ||
      !d_kx.alloc(static_cast<size_t>(nv) * static_cast<size_t>(msc), err) ||
      !d_ky.alloc(static_cast<size_t>(nv) * static_cast<size_t>(msc), err))
    return false;
  unit_grad_depth_kernel<<<(nv + 127) / 128, 128>>>(
      nv, msc, irefr, itfre, icur, pnums32, kspher, depmin, grav, degrad, lendeg, yoffs,
      d_vp.ptr, d_vc.ptr, d_vn.ptr, d_vm.ptr, d_vy.ptr, d_cells.ptr, d_dep2.ptr, d_sig.ptr,
      d_gx.ptr, d_gy.ptr, d_kx.ptr, d_ky.ptr);
  if (!check_cuda(cudaDeviceSynchronize(), "unit_grad_depth", err)) return false;
  return d_gx.download(dhdx, static_cast<size_t>(nv), err) &&
         d_gy.download(dhdy, static_cast<size_t>(nv), err) &&
         d_kx.download(dkdx, static_cast<size_t>(nv) * static_cast<size_t>(msc), err) &&
         d_ky.download(dkdy, static_cast<size_t>(nv) * static_cast<size_t>(msc), err);
}

bool unstruct_cuda_unit_grad_vel(int32_t nv, int32_t irefr, int32_t itfre, int32_t kspher,
                                 real depmin, real degrad, real lendeg, real yoffs,
                                 const int32_t* vcell_ptr, const int32_t* vcell, const int32_t* vnextcell,
                                 const int32_t* vmarker, const real* vert_y, const UnstructCellGeom* cells,
                                 int32_t ncells, int32_t nnz, const real* dep2, const real* ux2, const real* uy2,
                                 real* duxdx, real* duxdy, real* duydx, real* duydy, std::string* err) {
  DevBuf<int32_t> d_vp, d_vc, d_vn, d_vm;
  DevBuf<real> d_vy, d_dep2, d_ux, d_uy, d_a, d_b, d_c, d_d;
  DevBuf<UnstructCellGeom> d_cells;
  if (!d_vp.upload(vcell_ptr, static_cast<size_t>(nv + 1), err) ||
      !d_vc.upload(vcell, static_cast<size_t>(nnz), err) ||
      !d_vn.upload(vnextcell, static_cast<size_t>(nnz), err) ||
      !d_vm.upload(vmarker, static_cast<size_t>(nv), err) ||
      !d_vy.upload(vert_y, static_cast<size_t>(nv), err) ||
      !d_cells.upload(cells, static_cast<size_t>(ncells), err) ||
      !d_dep2.upload(dep2, static_cast<size_t>(nv), err) ||
      !d_ux.upload(ux2, static_cast<size_t>(nv), err) ||
      !d_uy.upload(uy2, static_cast<size_t>(nv), err) ||
      !d_a.alloc(static_cast<size_t>(nv), err) || !d_b.alloc(static_cast<size_t>(nv), err) ||
      !d_c.alloc(static_cast<size_t>(nv), err) || !d_d.alloc(static_cast<size_t>(nv), err))
    return false;
  unit_grad_vel_kernel<<<(nv + 127) / 128, 128>>>(
      nv, irefr, itfre, kspher, depmin, degrad, lendeg, yoffs,
      d_vp.ptr, d_vc.ptr, d_vn.ptr, d_vm.ptr, d_vy.ptr, d_cells.ptr, d_dep2.ptr, d_ux.ptr, d_uy.ptr,
      d_a.ptr, d_b.ptr, d_c.ptr, d_d.ptr);
  if (!check_cuda(cudaDeviceSynchronize(), "unit_grad_vel", err)) return false;
  return d_a.download(duxdx, static_cast<size_t>(nv), err) &&
         d_b.download(duxdy, static_cast<size_t>(nv), err) &&
         d_c.download(duydx, static_cast<size_t>(nv), err) &&
         d_d.download(duydy, static_cast<size_t>(nv), err);
}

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
                                         std::string* err) {
  if (!p.have_wavage || !std::isfinite(p.wavage) || p.wavage != real(0.0f)) {
    if (err) *err = "unstruct_cuda_unit_stencil_pipeline: fail-closed on missing/non-zero/non-finite WAVAGE";
    return false;
  }
  const size_t nv = static_cast<size_t>(p.nverts);
  const size_t mdc = static_cast<size_t>(p.mdc);
  const size_t msc = static_cast<size_t>(p.msc);
  const size_t nb = static_cast<size_t>(p.nb);
  DevBuf<real> d_dkx, d_dky, d_d1, d_d2, d_ux, d_uy, d_vy, d_sig, d_ec, d_es, d_cc, d_sc, d_ss;
  DevBuf<real> d_ac2, d_ac1, d_kw, d_cg, d_cax, d_cay, d_anyr, d_cad, d_cas, d_ad, d_al, d_au, d_rhs;
  DevBuf<int32_t> d_imin, d_imax, d_smin, d_smax;
  DevBuf<UnstructSweepBounds> d_sb;
  DevBuf<UnitStencilArgs> d_args;

  if (!d_dkx.upload(dkdx, msc, err) || !d_dky.upload(dkdy, msc, err) ||
      !d_d1.upload(dep1, nv, err) || !d_d2.upload(dep2, nv, err) ||
      !d_ux.upload(ux2, nv, err) || !d_uy.upload(uy2, nv, err) ||
      !d_vy.upload(vert_y, nv, err) || !d_sig.upload(spcsig, msc, err) ||
      !d_ec.upload(ecos, mdc, err) || !d_es.upload(esin, mdc, err) ||
      !d_cc.upload(coscos, mdc, err) || !d_sc.upload(sincos, mdc, err) || !d_ss.upload(sinsin, mdc, err) ||
      !d_ac2.upload(ac2, nv * nb, err) || !d_ac1.upload(ac1, nv * nb, err) ||
      !d_kw.alloc(3 * msc, err) || !d_cg.alloc(3 * msc, err) ||
      !d_cax.alloc(3 * nb, err) || !d_cay.alloc(3 * nb, err) ||
      !d_imin.alloc(msc, err) || !d_imax.alloc(msc, err) || !d_anyr.alloc(nb, err) ||
      !d_smin.alloc(mdc, err) || !d_smax.alloc(mdc, err) || !d_sb.alloc(1, err) ||
      !d_cad.alloc(nb, err) || !d_cas.alloc(nb, err) ||
      !d_ad.alloc(nb, err) || !d_al.alloc(nb, err) || !d_au.alloc(nb, err) || !d_rhs.alloc(nb, err))
    return false;

  UnitStencilArgs ha{};
  ha.p = p;
  ha.vs0[0] = vs0[0]; ha.vs0[1] = vs0[1]; ha.vs0[2] = vs0[2];
  ha.rdx0 = rdx0; ha.rdx1 = rdx1; ha.rdy0 = rdy0; ha.rdy1 = rdy1;
  ha.dhdx = dhdx; ha.dhdy = dhdy; ha.duxdx = duxdx; ha.duxdy = duxdy; ha.duydx = duydx; ha.duydy = duydy;
  ha.dkdx = d_dkx.ptr; ha.dkdy = d_dky.ptr; ha.dep1 = d_d1.ptr; ha.dep2 = d_d2.ptr;
  ha.ux2 = d_ux.ptr; ha.uy2 = d_uy.ptr; ha.vert_y = d_vy.ptr; ha.spcsig = d_sig.ptr;
  ha.ecos = d_ec.ptr; ha.esin = d_es.ptr; ha.coscos = d_cc.ptr; ha.sincos = d_sc.ptr; ha.sinsin = d_ss.ptr;
  ha.ac2 = d_ac2.ptr; ha.ac1 = d_ac1.ptr;
  ha.kwave = d_kw.ptr; ha.cgo = d_cg.ptr; ha.cax = d_cax.ptr; ha.cay = d_cay.ptr;
  ha.idcmin = d_imin.ptr; ha.idcmax = d_imax.ptr; ha.anybin_r = d_anyr.ptr;
  ha.iscmin = d_smin.ptr; ha.iscmax = d_smax.ptr; ha.sb = d_sb.ptr;
  ha.cad = d_cad.ptr; ha.cas = d_cas.ptr;
  ha.amat_d = d_ad.ptr; ha.amat_l = d_al.ptr; ha.amat_u = d_au.ptr; ha.rhs = d_rhs.ptr;
  if (!d_args.upload(&ha, 1, err)) return false;

  unit_stencil_pipeline_kernel<<<1, 32>>>(d_args.ptr);
  if (!check_cuda(cudaDeviceSynchronize(), "unit_stencil_pipeline", err)) return false;

  std::vector<real> h_anyr(nb, real(0.0f));
  if (!d_kw.download(kwave_out, 3 * msc, err) || !d_cg.download(cgo_out, 3 * msc, err) ||
      !d_cax.download(cax_out, 3 * nb, err) || !d_cay.download(cay_out, 3 * nb, err) ||
      !d_imin.download(idcmin_out, msc, err) || !d_imax.download(idcmax_out, msc, err) ||
      !d_anyr.download(h_anyr.data(), nb, err) || !d_smin.download(iscmin_out, mdc, err) ||
      !d_smax.download(iscmax_out, mdc, err) || !d_sb.download(sb_out, 1, err) ||
      !d_cad.download(cad_out, nb, err) || !d_cas.download(cas_out, nb, err) ||
      !d_ad.download(amat_d_out, nb, err) || !d_al.download(amat_l_out, nb, err) ||
      !d_au.download(amat_u_out, nb, err) || !d_rhs.download(rhs_out, nb, err))
    return false;
  for (size_t i = 0; i < nb; ++i) anybin_out[i] = (h_anyr[i] != real(0.0f)) ? 1 : 0;
  return true;
}

bool unstruct_cuda_unit_conv(int32_t mode, int32_t nv, int32_t mdc, int32_t msc,
                             real pi2, real frintf, real ddir, const real pnums[36],
                             const uint8_t* active, const real* spcsig, const real* ac2,
                             real* hscurr, real* hsprev, real* hsdifc,
                             real* tmcurr, real* tmprev, real* tmdifc,
                             real* delhs, real* deltm, real* accur_out, std::string* err) {
  UnstructParams p{};
  p.nverts = nv;
  p.mdc = mdc;
  p.msc = msc;
  p.nb = mdc * msc;
  p.mcmvar = 2;
  p.jdhs = 0;
  p.jdtm = 1;
  p.pi2 = pi2;
  p.frintf = frintf;
  p.ddir = ddir;
  for (int i = 0; i < 36; ++i) p.pnums[i] = pnums[i];

  DevBuf<uint8_t> d_act;
  DevBuf<real> d_sig, d_ac2, d_hc, d_hp, d_hd, d_tc, d_tp, d_td, d_cda, d_means;
  DevBuf<int32_t> d_cnt;
  DevBuf<UnstructDeviceViews> d_v;
  const size_t nvs = static_cast<size_t>(nv);
  if (!d_act.upload(active, nvs, err) || !d_sig.upload(spcsig, static_cast<size_t>(msc), err) ||
      !d_ac2.upload(ac2, nvs * static_cast<size_t>(p.nb), err) ||
      !d_hc.upload(hscurr, nvs, err) || !d_hp.upload(hsprev, nvs, err) || !d_hd.upload(hsdifc, nvs, err) ||
      !d_tc.upload(tmcurr, nvs, err) || !d_tp.upload(tmprev, nvs, err) || !d_td.upload(tmdifc, nvs, err) ||
      !d_cda.alloc(2 * nvs, err) || !d_means.alloc(2, err) || !d_cnt.alloc(2, err) || !d_cnt.zero(err))
    return false;

  UnstructDeviceViews hv{};
  hv.p = p;
  hv.active = d_act.ptr;
  hv.spcsig = d_sig.ptr;
  hv.ac2 = d_ac2.ptr;
  hv.hscurr = d_hc.ptr;
  hv.hsprev = d_hp.ptr;
  hv.hsdifc = d_hd.ptr;
  hv.tmcurr = d_tc.ptr;
  hv.tmprev = d_tp.ptr;
  hv.tmdifc = d_td.ptr;
  hv.compda = d_cda.ptr;
  if (!d_v.upload(&hv, 1, err)) return false;

  const int32_t nbk = (nv + 127) / 128;
  if (mode == 0) {
    unstruct_conv_accur_means_kernel<<<1, 1>>>(d_v.ptr, d_means.ptr, d_cnt.ptr);
    unstruct_conv_accur_kernel<<<nbk, 128>>>(d_v.ptr, d_means.ptr, d_cnt.ptr);
  } else {
    unstruct_conv_stopc_kernel<<<nbk, 128>>>(d_v.ptr, d_cnt.ptr);
  }
  if (!check_cuda(cudaDeviceSynchronize(), "unit_conv", err)) return false;
  int32_t h_cnt[2] = {0, 0};
  if (!d_cnt.download(h_cnt, 2, err) ||
      !d_hc.download(hscurr, nvs, err) || !d_hp.download(hsprev, nvs, err) || !d_hd.download(hsdifc, nvs, err) ||
      !d_tc.download(tmcurr, nvs, err) || !d_tp.download(tmprev, nvs, err) || !d_td.download(tmdifc, nvs, err))
    return false;
  std::vector<real> h_cda(2 * nvs, real(0.0f));
  if (!d_cda.download(h_cda.data(), 2 * nvs, err)) return false;
  std::memcpy(delhs, h_cda.data(), nvs * sizeof(real));
  std::memcpy(deltm, h_cda.data() + nvs, nvs * sizeof(real));
  *accur_out = unstruct_conv_pct(h_cnt[1], h_cnt[0]);
  return true;
}

}  // namespace unstruct
}  // namespace swg
