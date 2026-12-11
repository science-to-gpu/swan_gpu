// Standalone single-source CPU + CUDA verification suite for lane/m4-special-phys-pack:
//   src/phys/diffraction.h  (IDIFFR=1: DIFPAR, SPROXY, SPROSD)
//   src/phys/obstacles.h    (NUMOBS>0: TCROSS, SwanCrossObstacle, SWOBST, SWTRCF, REFLECT, STRSXY)
//   src/phys/vegetation.h   (IVEG=1 Suzuki multi-layer, IVEG=2 Jacobsen 21-pt Simpson)
//   src/phys/mud_ice.h      (KSCIP1, IMUD=1 KSCIP2/NG/SMUD, IICE=3..6 SICE, LSETUP=1 SETUPP/SETUP2D)
//
// Strictly 0 bit diffs (0 ULP) between:
//   (a) CPU C++17 vs verbatim precompiled SWAN 41.51 Fortran (.o objects from pinned bbd80445 oracle)
//   (b) CUDA device kernels (sm_61) vs CPU C++17 AND vs verbatim SWAN 41.51 Fortran (0 ULP, zero tolerances!)
//
// Compiles cleanly as BOTH:
//   g++  -std=c++17 -O2 -Isrc -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror
//        -ffp-contract=off -fno-fast-math tests/m4_special/test_special_phys.cpp -lm
//   nvcc -std=c++17 -O2 -Isrc -arch=sm_61 --fmad=false -Werror all-warnings
//        -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off -x cu tests/m4_special/test_special_phys.cpp
//
// CLI modes:
//   (no args)               run full unit, physics-invariant, layout-parity, and (if CUDA) 0-ULP GPU parity suite
//   --dump-vec <path>       write 158-entry binary float32 vector
//   --compare-vec <path>    compare 158-entry float32 vector bit-for-bit (0 diffs) against verbatim SWAN 41.51 ref
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include "phys/diffraction.h"
#include "phys/mud_ice.h"
#include "phys/obstacles.h"
#include "phys/vegetation.h"

namespace {

using swg::DirFast;
using swg::FreqFast;
using swg::real;
using swg::math::detail::f32_to_u32;

// Exact SWAN 41.51 defaults (swanmain.ftn:1267-1401).
constexpr real kGrav = real(9.81f);
constexpr real kDepMin = real(0.05f);

inline real swan_pi() { return real(4.0f) * std::atan(real(1.0f)); }

inline uint32_t ordered_f32(float x) {
  const uint32_t u = f32_to_u32(x);
  return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

inline uint32_t ulp_dist(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) return 0xffffffffu;
  if (a == 0.0f && b == 0.0f) return 0u;
  const uint32_t oa = ordered_f32(a);
  const uint32_t ob = ordered_f32(b);
  return oa >= ob ? (oa - ob) : (ob - oa);
}

struct CheckLog {
  int32_t passed = 0;
  int32_t failed = 0;
  uint32_t max_gpu_ulp = 0u;

  void expect(bool cond, const char* msg) {
    if (cond) {
      ++passed;
    } else {
      ++failed;
      std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
  }

  void expect_bit_eq(float a, float b, const char* msg, bool track_gpu = false) {
    const uint32_t ua = f32_to_u32(a);
    const uint32_t ub = f32_to_u32(b);
    const uint32_t d = ulp_dist(a, b);
    if (track_gpu && d > max_gpu_ulp) max_gpu_ulp = d;
    if (ua == ub) {
      ++passed;
    } else {
      ++failed;
      std::fprintf(stderr, "[FAIL bit_eq] %s: got=%.9g (0x%08x) exp=%.9g (0x%08x) ulp=%u\n", msg,
                   static_cast<double>(a), ua, static_cast<double>(b), ub, d);
    }
  }
};

struct VecEntry {
  std::string name;
  float val;
};

// Build deterministic logarithmic frequency grid matching SWAN CGRID (MSC=8, f in [0.08, 0.5] Hz).
void make_spec_grid(int32_t mdc, int32_t msc, real pi, std::vector<real>& spcsig, std::vector<real>& spcdir_th,
                    std::vector<real>& ecos, std::vector<real>& esin, std::vector<real>& coscos,
                    std::vector<real>& sincos, std::vector<real>& sinsin, real& ddir, real& frintf, real& frinth) {
  const real two_pi = real(2.0f) * pi;
  ddir = two_pi / static_cast<real>(mdc);
  const real f_low = real(0.08f);
  const real f_high = real(0.50f);
  const real ratio = std::pow(f_high / f_low, real(1.0f) / static_cast<real>(msc - 1));
  frinth = ratio;
  frintf = std::log(ratio);

  spcsig.resize(static_cast<size_t>(msc));
  for (int32_t is = 0; is < msc; ++is) {
    spcsig[static_cast<size_t>(is)] = two_pi * f_low * std::pow(ratio, static_cast<real>(is));
  }
  spcdir_th.resize(static_cast<size_t>(mdc));
  ecos.resize(static_cast<size_t>(mdc));
  esin.resize(static_cast<size_t>(mdc));
  coscos.resize(static_cast<size_t>(mdc));
  sincos.resize(static_cast<size_t>(mdc));
  sinsin.resize(static_cast<size_t>(mdc));
  for (int32_t id = 0; id < mdc; ++id) {
    const real th = (static_cast<real>(id) + real(0.5f)) * ddir;
    spcdir_th[static_cast<size_t>(id)] = th;
    const real c = std::cos(th);
    const real s = std::sin(th);
    ecos[static_cast<size_t>(id)] = c;
    esin[static_cast<size_t>(id)] = s;
    coscos[static_cast<size_t>(id)] = c * c;
    sincos[static_cast<size_t>(id)] = s * c;
    sinsin[static_cast<size_t>(id)] = s * s;
  }
}

std::vector<real> to_freq_fast(int32_t mdc, int32_t msc, const std::vector<real>& dir_fast) {
  std::vector<real> out(static_cast<size_t>(mdc) * static_cast<size_t>(msc), real(0.0f));
  for (int32_t is = 0; is < msc; ++is) {
    for (int32_t id = 0; id < mdc; ++id) {
      out[static_cast<size_t>(FreqFast::off(id, is, mdc, msc))] =
          dir_fast[static_cast<size_t>(DirFast::off(id, is, mdc, msc))];
    }
  }
  return out;
}

// Verbatim Fortran X-loop + Y-loop scatter reference for DIFPAR Laplacian (proves atomic-free gather is 0-ULP).
void difpar_scatter_ref(const swg::phys::DiffracParams& p, const swg::phys::DiffracGrid& g, const real* en_amp,
                        const real* k_arr, const real* cg_arr, std::vector<real>& lape, std::vector<real>& denom,
                        std::vector<real>& difparam) {
  const size_t n = static_cast<size_t>(g.mcgrd);
  lape.assign(n, real(0.0f));
  denom.assign(n, real(0.0f));
  difparam.assign(n, real(1.0f));

  for (int32_t ix = 1; ix < g.mxc; ++ix) {
    for (int32_t iy = 0; iy < g.myc; ++iy) {
      real tmp = real(0.0f);
      real ead = real(0.0f);
      if (swg::phys::diffrac_detail::x_edge_contrib(p, g, ix, iy, en_amp, k_arr, cg_arr, tmp, ead)) {
        const int32_t ind = g.kgrpnt[iy * g.mxc + ix];
        const int32_t indl = g.kgrpnt[iy * g.mxc + (ix - 1)];
        lape[static_cast<size_t>(indl - 1)] = lape[static_cast<size_t>(indl - 1)] + tmp;
        lape[static_cast<size_t>(ind - 1)] = lape[static_cast<size_t>(ind - 1)] - tmp;
        denom[static_cast<size_t>(ind - 1)] = denom[static_cast<size_t>(ind - 1)] + ead;
      }
    }
  }
  for (int32_t ix = 0; ix < g.mxc; ++ix) {
    for (int32_t iy = 1; iy < g.myc; ++iy) {
      real tmp = real(0.0f);
      real ead = real(0.0f);
      if (swg::phys::diffrac_detail::y_edge_contrib(p, g, ix, iy, en_amp, k_arr, cg_arr, tmp, ead)) {
        const int32_t ind = g.kgrpnt[iy * g.mxc + ix];
        const int32_t indb = g.kgrpnt[(iy - 1) * g.mxc + ix];
        lape[static_cast<size_t>(indb - 1)] = lape[static_cast<size_t>(indb - 1)] + tmp;
        lape[static_cast<size_t>(ind - 1)] = lape[static_cast<size_t>(ind - 1)] - tmp;
        denom[static_cast<size_t>(ind - 1)] = denom[static_cast<size_t>(ind - 1)] + ead;
      }
    }
  }
  for (int32_t i = 0; i < g.mcgrd; ++i) {
    const size_t idx = static_cast<size_t>(i);
    const real d = denom[idx];
    const real tmp = (d > real(0.0f)) ? (real(2.0f) * lape[idx] / d) : real(0.0f);
    difparam[idx] = (tmp < real(-1.0f)) ? real(0.0f) : swg::sqrt_r(real(1.0f) + tmp);
  }
}

#if defined(__CUDACC__)
#define CUDA_OK(call)                                                                                 \
  do {                                                                                                \
    const cudaError_t _e = (call);                                                                    \
    if (_e != cudaSuccess) {                                                                          \
      std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));   \
      std::exit(2);                                                                                   \
    }                                                                                                 \
  } while (0)

template <class T>
T* cuda_upload(const std::vector<T>& v) {
  T* d_ptr = nullptr;
  const size_t bytes = v.size() * sizeof(T);
  CUDA_OK(cudaMalloc(&d_ptr, bytes));
  CUDA_OK(cudaMemcpy(d_ptr, v.data(), bytes, cudaMemcpyHostToDevice));
  return d_ptr;
}

// Compact per-routine GPU result structs & kernels (0 bytes stack frame, 0 spills on BOTH sm_61 and sm_120!)
struct CudaDiffracOut {
  real k, cg, en, dp, dpx, dpy, dp_sph, cax, cay, cad_nc, cas_cur, cad_cur;
};

struct CudaObstTrcfOut {
  int32_t tcross1, tcross_vert, unstruct;
  real tr_const, tr_goda, tr_dang0, tr_dang5, tr_dang10, tr_dang15, fxy2_cart, fxy2_sph;
};

struct CudaObstReflOut {
  real refl_spec, refl_diff, refl_fd;
  int32_t zero_len_cnt;
};

struct CudaVegOut {
  real kd10, sub, emer, part, jac0, jac5, jac_deep;
};

struct CudaMudOut {
  real k1_k, k1_cg, k1_nd;
  real mud_k, mud_cg, mud_dmw, mud_smud;
  real mud_hi_k, mud_hi_dmw;
};

struct CudaIceSetupOut {
  real ice_r19[8];
  real ice_r19_31[31];
  real ice_r19_c5[31];
  real ice_r19_c6[31];
  real ice_d15, ice_m18, ice_r21b;
  real set_rsxx, set_rsxy, set_rsyy, set_rsxx_1d, set_wfrcx, set_wfrcy, set_rhs;
};

__global__ void kernel_diffrac(swg::phys::DiffracParams dp, swg::phys::DiffracParams dp_sph, int32_t mdc, int32_t msc,
                               const real* spcsig, const real* ac2_sample, const int32_t* kgrpnt_d, const real* dep_d,
                               const real* en_amp_d, const real* k_arr_d, const real* cg_arr_d, const real* dp_arr_d,
                               const int32_t* cross_d, const real* xc_sph_d, const real* yc_sph_d, real cgo_p0,
                               real ecos1, real esin1, real coscos1, real sincos1, real sinsin1, real cast1, real cast3,
                               real cast4, real cast5, real cad_tmp, real duxdx, real duxdy, real duydx, real duydy,
                               CudaDiffracOut* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  swg::phys::diffrac_point_moments(dp, mdc, msc, spcsig, ac2_sample, real(6.0f), out->k, out->cg, out->en);

  swg::phys::DiffracGrid dg{};
  dg.mxc = 7;
  dg.myc = 6;
  dg.mcgrd = 43;
  dg.kgrpnt = kgrpnt_d;
  dg.dep2 = dep_d;
  dg.cross = cross_d;

  real lape_v = real(0.0f);
  real denom_v = real(0.0f);
  swg::phys::diffrac_param_point(dp, dg, 3, 2, en_amp_d, k_arr_d, cg_arr_d, lape_v, denom_v, out->dp);
  swg::phys::diffrac_grad_point(dp, dg, 3, 2, dp_arr_d, out->dpx, out->dpy);

  dg.xcgrid = xc_sph_d;
  dg.ycgrid = yc_sph_d;
  swg::phys::diffrac_param_point(dp_sph, dg, 3, 2, en_amp_d, k_arr_d, cg_arr_d, lape_v, denom_v, out->dp_sph);

  real cax = cgo_p0 * ecos1;
  real cay = cgo_p0 * esin1;
  swg::phys::diffrac_scale_cax_cay(dp, out->dp, cax, cay);
  out->cax = cax;
  out->cay = cay;
  out->cad_nc = swg::phys::diffrac_adapt_cad_nocurrent(out->dp, out->dpx, out->dpy, cgo_p0, ecos1, esin1, cad_tmp);
  swg::phys::diffrac_adapt_cad_cas_current(out->dp, out->dpx, out->dpy, cgo_p0, ecos1, esin1, coscos1, sincos1,
                                           sinsin1, cast1, real(0.0f), cast3, cast4, cast5, cad_tmp, duxdx, duxdy,
                                           duydx, duydy, out->cas_cur, out->cad_cur);
}

__global__ void kernel_obst_trcf(real pi, real sig_peak, CudaObstTrcfOut* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  out->tcross1 = swg::phys::tcross(real(0.0f), real(100.0f), real(50.0f), real(50.0f), real(25.0f), real(25.0f),
                                   real(0.0f), real(80.0f))
                     ? 1
                     : 0;
  out->tcross_vert = swg::phys::tcross(real(50.0f), real(50.0f), real(20.0f), real(80.0f), real(0.0f), real(100.0f),
                                       real(40.0f), real(60.0f))
                         ? 1
                         : 0;
  out->unstruct = swg::phys::swan_cross_obstacle(real(0.0f), real(10.0f), real(0.0f), real(10.0f), real(0.0f),
                                                 real(10.0f), real(10.0f), real(0.0f))
                      ? 1
                      : 0;

  swg::phys::ObstacleDesc ob_c{};
  ob_c.trtype = 0;
  ob_c.trcoef[0] = real(0.65f);
  ob_c.fbtyp1 = 1;
  ob_c.fbcoef[0] = real(0.5f);
  ob_c.fbcoef[1] = real(1.2f);
  ob_c.fbcoef[2] = real(0.8f);
  const swg::phys::ObstFreeboardFactors fb =
      swg::phys::obstacle_freeboard_factors(ob_c, real(1.4f), real(0.1f), real(0.05f), real(8.0f), real(7.5f));
  out->tr_const = swg::phys::obstacle_trcf_const(ob_c, fb.fbt);

  swg::phys::ObstacleDesc ob_g{};
  ob_g.trtype = 1;
  ob_g.trcoef[0] = real(0.8f);
  ob_g.trcoef[1] = real(2.6f);
  ob_g.trcoef[2] = real(0.15f);
  out->tr_goda = swg::phys::obstacle_trcf_goda(ob_g, real(1.5f), real(0.0f), real(0.0f), pi);

  swg::phys::ObstacleDesc ob_d{};
  ob_d.trtype = 2;
  ob_d.trcoef[0] = real(-0.6f);
  ob_d.trcoef[1] = real(25.0f);
  ob_d.trcoef[2] = real(0.0f);
  out->tr_dang0 = swg::phys::obstacle_trcf_dangremond(ob_d, real(1.5f), real(0.0f), real(0.0f), sig_peak, pi);
  ob_d.trcoef[0] = real(0.05f);
  ob_d.trcoef[2] = real(7.5f);
  out->tr_dang5 = swg::phys::obstacle_trcf_dangremond(ob_d, real(1.5f), real(0.0f), real(0.0f), sig_peak, pi);
  ob_d.trcoef[2] = real(15.0f);
  out->tr_dang10 = swg::phys::obstacle_trcf_dangremond(ob_d, real(1.5f), real(0.0f), real(0.0f), sig_peak, pi);
  ob_d.trcoef[2] = real(22.5f);
  out->tr_dang15 = swg::phys::obstacle_trcf_dangremond(ob_d, real(1.5f), real(0.0f), real(0.0f), sig_peak, pi);

  out->fxy2_cart = swg::phys::obstacle_strsxy_fxy2(real(0.02f), real(0.015f), real(0.01f), real(0.025f), real(5.0f),
                                                   real(2.0f), real(0.4f), real(0.36f), real(4.5f), real(1.8f),
                                                   real(0.3f), real(0.81f), 0);
  out->fxy2_sph = swg::phys::obstacle_strsxy_fxy2(real(0.02f), real(0.015f), real(0.01f), real(0.025f), real(5.0f),
                                                  real(2.0f), real(0.4f), real(0.36f), real(4.5f), real(1.8f),
                                                  real(0.3f), real(0.81f), 1, real(0.62f), real(0.621f), real(0.619f));
}

__global__ void kernel_obst_reflect(real pi, int32_t mdc, int32_t msc, real ddir, const real* spcsig,
                                    const real* spcdir_th, const uint8_t* anybin_d, const real* ac2_sample,
                                    const real* cax_d, const real* cay_d, const real* obredf_d, real* prdif_d,
                                    real* reflso_s_d, real* reflso_d_d, real* reflso_f_d, CudaObstReflOut* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  swg::phys::ObstacleDesc ob_rs{};
  ob_rs.rftyp1 = 1;
  ob_rs.rftyp2 = 0;
  ob_rs.rftyp3 = 0;
  ob_rs.rfcoef[0] = real(0.45f);
  swg::phys::obstacle_reflect_link(ob_rs, real(1.0f), mdc, msc, true, ddir, pi, real(10.0f), real(50.0f), real(50.0f),
                                   real(0.0f), real(50.0f), real(100.0f), real(0.02f), real(0.01f), spcsig, spcdir_th,
                                   anybin_d, ac2_sample, cax_d, cay_d, obredf_d, prdif_d, reflso_s_d);
  out->refl_spec = reflso_s_d[DirFast::off(5, 2, mdc, msc)];

  swg::phys::ObstacleDesc ob_rd = ob_rs;
  ob_rd.rftyp2 = 1;
  ob_rd.rfcoef[1] = real(2.0f);
  swg::phys::obstacle_reflect_link(ob_rd, real(1.0f), mdc, msc, true, ddir, pi, real(10.0f), real(50.0f), real(50.0f),
                                   real(0.0f), real(50.0f), real(100.0f), real(0.02f), real(0.01f), spcsig, spcdir_th,
                                   anybin_d, ac2_sample, cax_d, cay_d, obredf_d, prdif_d, reflso_d_d);
  out->refl_diff = reflso_d_d[DirFast::off(5, 2, mdc, msc)];

  swg::phys::ObstacleDesc ob_rf = ob_rs;
  ob_rf.rftyp3 = 1;
  ob_rf.rfcoef[2] = real(0.565f);
  ob_rf.rfcoef[3] = real(0.75f);
  ob_rf.rfcoef[4] = real(-21.0f);
  ob_rf.rfcoef[5] = real(0.066f);
  swg::phys::obstacle_reflect_link(ob_rf, real(1.0f), mdc, msc, true, ddir, pi, real(10.0f), real(50.0f), real(50.0f),
                                   real(0.0f), real(50.0f), real(100.0f), real(0.02f), real(0.01f), spcsig, spcdir_th,
                                   anybin_d, ac2_sample, cax_d, cay_d, obredf_d, prdif_d, reflso_f_d);
  out->refl_fd = reflso_f_d[DirFast::off(5, 2, mdc, msc)];

  int32_t zcnt = 0;
  swg::phys::obstacle_reflect_link(ob_rs, real(1.0f), mdc, msc, true, ddir, pi, real(10.0f), real(50.0f), real(50.0f),
                                   real(50.0f), real(50.0f), real(50.0f), real(0.02f), real(0.01f), spcsig, spcdir_th,
                                   anybin_d, ac2_sample, cax_d, cay_d, obredf_d, prdif_d, reflso_s_d, nullptr, &zcnt);
  out->zero_len_cnt = zcnt;
}

__global__ void kernel_vegetation(real pi, int32_t mdc, int32_t msc, real ddir, real frintf,
                                  const swg::phys::VegLayer* layers_d, const real* spcsig, const real* kw_veg_d,
                                  const real* kw_deep_d, const real* ac2_sample, real* sveget_d, CudaVegOut* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  swg::phys::VegParams vp{};
  vp.iveg = 1;
  vp.ilmax = 3;
  vp.layers = layers_d;
  vp.varnpl = true;
  vp.grav = kGrav;
  vp.pi = pi;

  out->kd10 = swg::phys::sveg_suzuki_factor(vp, real(50.0f), real(0.25f), real(1.5f), real(0.18f), real(1.2f)).sveg_fac;
  out->sub = swg::phys::sveg_suzuki_factor(vp, real(6.0f), real(0.20f), real(1.2f), real(0.18f), real(1.2f)).sveg_fac;
  out->emer = swg::phys::sveg_suzuki_factor(vp, real(0.6f), real(0.35f), real(1.2f), real(0.10f), real(1.2f)).sveg_fac;
  out->part = swg::phys::sveg_suzuki_factor(vp, real(2.1f), real(0.25f), real(1.2f), real(0.15f), real(1.2f)).sveg_fac;

  swg::phys::VegParams vp2 = vp;
  vp2.iveg = 2;
  vp2.ilmax = 1;
  swg::phys::sveg_jacobsen_factors(vp2, mdc, msc, msc, real(18.0f), real(1.0f), ddir, frintf, spcsig, kw_veg_d,
                                   ac2_sample, sveget_d, nullptr);
  out->jac0 = sveget_d[0];
  out->jac5 = sveget_d[5];

  swg::phys::sveg_jacobsen_factors(vp2, mdc, msc, msc, real(30.0f), real(1.0f), ddir, frintf, spcsig, kw_deep_d,
                                   ac2_sample, sveget_d, nullptr);
  out->jac_deep = sveget_d[msc - 1];
}

__global__ void kernel_mud_disp(const real* spcsig, CudaMudOut* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  const swg::phys::DispParams d1 = swg::phys::kscip1_point(spcsig[2], real(5.0f), kGrav);
  out->k1_k = d1.k;
  out->k1_cg = d1.cg;
  out->k1_nd = d1.nd;

  swg::phys::MudParams mp{};
  mp.imud = 1;
  mp.dm_const = real(0.5f);
  mp.grav = kGrav;
  const swg::phys::MudDispResult mr = swg::phys::kscip2_point(mp, spcsig[2], real(5.0f), real(0.5f), d1);
  out->mud_k = mr.disp.k;
  out->mud_cg = mr.disp.cg;
  out->mud_dmw = mr.dmw;
  out->mud_smud = swg::phys::smud_factor(mr.disp.k, real(5.0f), mr.dmw, mr.disp.cg);

  swg::phys::MudParams mp_hi = mp;
  mp_hi.kinvism = real(0.002f);
  const swg::phys::DispParams d_hi = swg::phys::kscip1_point(spcsig[0], real(4.0f), kGrav);
  const swg::phys::MudDispResult mr_hi = swg::phys::kscip2_point(mp_hi, spcsig[0], real(4.0f), real(1.2f), d_hi);
  out->mud_hi_k = mr_hi.disp.k;
  out->mud_hi_dmw = mr_hi.dmw;
}

__global__ void kernel_ice_setup(real pi, int32_t mdc, int32_t msc, real ddir, real frintf, real cg_ice,
                                 const real* spcsig, const real* spcsig_r19, const real* coscos, const real* sincos,
                                 const real* sinsin, const real* ac2_p0, real dep_p0, const int32_t* kgrpnt_d,
                                 const real* dep_d, const real* xc_d, const real* yc_d, const real* rsxx_d,
                                 const real* rsxy_d, const real* rsyy_d, const swg::phys::Setup2DJcta* jcta_d,
                                 const real* wfrcx_d, const real* wfrcy_d, CudaIceSetupOut* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  swg::phys::IceParams ip3{};
  ip3.iice = 3;
  ip3.pi2 = real(2.0f) * pi;
  ip3.psice[1] = real(1.0e-5f);
  ip3.psice[2] = real(2.0e-4f);
  ip3.psice[3] = real(1.06e-3f);
  ip3.psice[4] = real(5.0e-4f);
  ip3.psice[5] = real(2.30e-2f);
  ip3.psice[6] = real(1.0e-3f);
  ip3.psice[7] = real(2.0e-3f);
  for (int32_t is = 0; is < msc; ++is) {
    out->ice_r19[is] = swg::phys::sice_factor(ip3, spcsig[is], cg_ice, real(0.75f), real(0.6f));
  }

  swg::phys::IceParams ip3_31 = ip3;
  ip3_31.psice[6] = real(5.0e-2f);
  ip3_31.psice[7] = real(5.0e-2f);
  swg::phys::IceParams ip3_c5{};
  ip3_c5.iice = 3;
  ip3_c5.pi2 = real(2.0f) * pi;
  ip3_c5.psice[6] = real(1.0e-2f);
  swg::phys::IceParams ip3_c6{};
  ip3_c6.iice = 3;
  ip3_c6.pi2 = real(2.0f) * pi;
  ip3_c6.psice[7] = real(1.0e-2f);
  for (int32_t is = 0; is < 31; ++is) {
    out->ice_r19_31[is] = swg::phys::sice_factor(ip3_31, spcsig_r19[is], cg_ice, real(0.75f), real(0.6f));
    out->ice_r19_c5[is] = swg::phys::sice_factor(ip3_c5, spcsig_r19[is], cg_ice, real(0.75f), real(0.6f));
    out->ice_r19_c6[is] = swg::phys::sice_factor(ip3_c6, spcsig_r19[is], cg_ice, real(0.75f), real(0.6f));
  }

  swg::phys::IceParams ip4{};
  ip4.iice = 4;
  ip4.pi2 = real(2.0f) * pi;
  ip4.psice[0] = real(0.1f);
  out->ice_d15 = swg::phys::sice_factor(ip4, spcsig[4], cg_ice, real(0.75f), real(0.6f));

  swg::phys::IceParams ip5{};
  ip5.iice = 5;
  ip5.pi2 = real(2.0f) * pi;
  ip5.psice[0] = real(0.059f);
  out->ice_m18 = swg::phys::sice_factor(ip5, spcsig[4], cg_ice, real(0.75f), real(0.6f));

  swg::phys::IceParams ip6{};
  ip6.iice = 6;
  ip6.pi2 = real(2.0f) * pi;
  ip6.psice[0] = real(2.9f);
  ip6.psice[1] = real(4.5f);
  out->ice_r21b = swg::phys::sice_factor(ip6, spcsig[4], cg_ice, real(0.75f), real(0.6f));

  const swg::phys::RadStress rs = swg::phys::setup_rad_stress_point(
      mdc, msc, dep_p0, kGrav, ddir, frintf, false, real(1.0f), real(0.0f), spcsig, coscos, sincos, sinsin, ac2_p0);
  out->set_rsxx = rs.rsxx;
  out->set_rsxy = rs.rsxy;
  out->set_rsyy = rs.rsyy;

  const swg::phys::RadStress rs1d = swg::phys::setup_rad_stress_point(
      mdc, msc, dep_p0, kGrav, ddir, frintf, true, real(0.8660254f), real(0.5f), spcsig, coscos, sincos, sinsin,
      ac2_p0);
  out->set_rsxx_1d = rs1d.rsxx;

  const swg::phys::WaveForce wf =
      swg::phys::setup_2d_force_point(7, 6, 3, 2, kDepMin, kgrpnt_d, dep_d, xc_d, yc_d, rsxx_d, rsxy_d, rsyy_d);
  out->set_wfrcx = wf.wfrcx;
  out->set_wfrcy = wf.wfrcy;
  out->set_rhs = swg::phys::setup_2d_rhs_interior_point(7, 3, 2, kDepMin, kgrpnt_d, dep_d, jcta_d, wfrcx_d, wfrcy_d);
}
#endif

int run_suite(const std::string& dump_path, const std::string& compare_path) {
  CheckLog log;
  std::vector<VecEntry> vec;
  auto rec = [&](const char* name, float val) { vec.push_back(VecEntry{std::string(name), val}); };

  const real pi = swan_pi();
  const real two_pi = real(2.0f) * pi;
  const int32_t mdc = 12;
  const int32_t msc = 8;
  real ddir = real(0.0f);
  real frintf = real(0.0f);
  real frinth = real(0.0f);
  std::vector<real> spcsig, spcdir_th, ecos, esin, coscos, sincos, sinsin;
  make_spec_grid(mdc, msc, pi, spcsig, spcdir_th, ecos, esin, coscos, sincos, sinsin, ddir, frintf, frinth);

  // Deterministic non-uniform sample spectrum (DirFast) with 1st + 2nd directional harmonics
  std::vector<real> ac2_sample(static_cast<size_t>(mdc * msc), real(0.0f));
  for (int32_t is = 0; is < msc; ++is) {
    for (int32_t id = 0; id < mdc; ++id) {
      const real f_w = real(0.05f) / (real(1.0f) + static_cast<real>((is - 2) * (is - 2)));
      const real th = spcdir_th[static_cast<size_t>(id)];
      const real d_w =
          real(0.5f) + real(0.35f) * std::cos(th - real(0.35f)) + real(0.15f) * std::sin(real(2.0f) * th - real(0.4f));
      ac2_sample[static_cast<size_t>(DirFast::off(id, is, mdc, msc))] = f_w * (d_w > real(0.0f) ? d_w : real(0.01f));
    }
  }
  const std::vector<real> ac2_sample_ff = to_freq_fast(mdc, msc, ac2_sample);

  // ==========================================================================
  // 1. DIFFRACTION (src/phys/diffraction.h)
  // ==========================================================================
  log.expect(swg::phys::diffrac_detail::eqreal(real(0.0f), real(0.0f)), "EQREAL(0,0)");
  log.expect(!swg::phys::diffrac_detail::eqreal(real(1.0f), real(1.001f)), "EQREAL(1, 1.001) false");
  log.expect(swg::phys::diffrac_detail::eqreal(real(1.0e-40f), real(0.0f)), "EQREAL subnormal ~ 0");

  swg::phys::DiffracParams dp{};
  dp.idiffr = 1;
  dp.smpar = real(0.2f);
  dp.smnum = real(3.0f);
  dp.cgmod = real(1.0f);
  dp.optg = 1;
  dp.kspher = 0;
  dp.numobs = 1;
  dp.dx = real(50.0f);
  dp.dy = real(50.0f);
  dp.cospc = real(0.8660254f);
  dp.sinpc = real(0.5f);
  dp.depmin = kDepMin;
  dp.grav = kGrav;
  dp.degrad = pi / real(180.0f);
  dp.lendeg = real(6366197.7f) * dp.degrad;
  dp.yoffs = real(51.0f);
  dp.ddir = ddir;
  dp.frintf = frintf;
  dp.frinth = frinth;
  dp.pwtail1 = real(4.0f);

  // 1a. diffrac_point_moments: wet, dry, DirFast vs FreqFast bit parity
  real mk_df = real(0.0f), mcg_df = real(0.0f), men_df = real(0.0f);
  real mk_ff = real(0.0f), mcg_ff = real(0.0f), men_ff = real(0.0f);
  swg::phys::diffrac_point_moments<DirFast>(dp, mdc, msc, spcsig.data(), ac2_sample.data(), real(6.0f), mk_df, mcg_df,
                                            men_df);
  swg::phys::diffrac_point_moments<FreqFast>(dp, mdc, msc, spcsig.data(), ac2_sample_ff.data(), real(6.0f), mk_ff,
                                             mcg_ff, men_ff);
  log.expect_bit_eq(mk_df, mk_ff, "diffrac_point_moments k DirFast==FreqFast");
  log.expect_bit_eq(mcg_df, mcg_ff, "diffrac_point_moments cg DirFast==FreqFast");
  log.expect_bit_eq(men_df, men_ff, "diffrac_point_moments en DirFast==FreqFast");
  log.expect(men_df > real(0.0f) && mk_df > real(0.0f) && mcg_df > real(0.0f), "diffrac_point_moments positive");

  real mk_dry = real(0.0f), mcg_dry = real(0.0f), men_dry = real(0.0f);
  swg::phys::diffrac_point_moments(dp, mdc, msc, spcsig.data(), ac2_sample.data(), real(0.01f), mk_dry, mcg_dry,
                                   men_dry);
  log.expect_bit_eq(mk_dry, real(10.0f), "diffrac_point_moments dry k==10");
  log.expect_bit_eq(mcg_dry, real(0.0f), "diffrac_point_moments dry cg==0");
  log.expect_bit_eq(men_dry, real(0.0f), "diffrac_point_moments dry en==0");

  // 1b. Full 7 x 6 grid DIFPAR with breakwater obstacle + dry cell + rotation
  const int32_t mxc = 7;
  const int32_t myc = 6;
  const int32_t mcgrd = mxc * myc + 1;
  std::vector<int32_t> kgrpnt(static_cast<size_t>(mxc * myc), 1);
  std::vector<real> dep2(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> ux2(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> uy2(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> xcgrid(static_cast<size_t>(mxc * myc), real(0.0f));
  std::vector<real> ycgrid(static_cast<size_t>(mxc * myc), real(0.0f));
  std::vector<real> xc_sph(static_cast<size_t>(mxc * myc), real(0.0f));
  std::vector<real> yc_sph(static_cast<size_t>(mxc * myc), real(0.0f));
  std::vector<real> ac2_all(static_cast<size_t>(mcgrd) * static_cast<size_t>(mdc * msc), real(0.0f));
  std::vector<int32_t> cross(static_cast<size_t>(2 * mcgrd), 0);

  for (int32_t iy = 0; iy < myc; ++iy) {
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const int32_t gidx = iy * mxc + ix;
      xcgrid[static_cast<size_t>(gidx)] = static_cast<real>(ix) * dp.dx;
      ycgrid[static_cast<size_t>(gidx)] = static_cast<real>(iy) * dp.dy;
      xc_sph[static_cast<size_t>(gidx)] = real(0.001f) * static_cast<real>(ix);
      yc_sph[static_cast<size_t>(gidx)] = real(0.001f) * static_cast<real>(iy);
      const int32_t ind = gidx + 2;
      kgrpnt[static_cast<size_t>(gidx)] = (ix == 6 && iy == 0) ? 1 : ind;
      if (kgrpnt[static_cast<size_t>(gidx)] > 1) {
        dep2[static_cast<size_t>(ind - 1)] =
            real(10.0f) - real(0.8f) * static_cast<real>(ix) + real(0.25f) * static_cast<real>(iy);
        ux2[static_cast<size_t>(ind - 1)] =
            real(0.25f) + real(0.04f) * static_cast<real>(ix) - real(0.02f) * static_cast<real>(iy);
        uy2[static_cast<size_t>(ind - 1)] =
            real(-0.15f) + real(0.03f) * static_cast<real>(ix) + real(0.05f) * static_cast<real>(iy);
        const real shadow = (ix >= 3 && iy <= 2) ? real(0.15f) : real(1.0f);
        const real grad_mod = real(1.0f) + real(0.12f) * static_cast<real>(ix) - real(0.06f) * static_cast<real>(iy);
        const real scale = shadow * grad_mod;
        for (int32_t b = 0; b < mdc * msc; ++b) {
          ac2_all[static_cast<size_t>(ind - 1) * static_cast<size_t>(mdc * msc) + static_cast<size_t>(b)] =
              scale * ac2_sample[static_cast<size_t>(b)];
        }
      }
    }
  }
  for (int32_t iy = 0; iy <= 2; ++iy) {
    const int32_t ind = kgrpnt[static_cast<size_t>(iy * mxc + 3)];
    cross[static_cast<size_t>((ind - 1) * 2 + 0)] = 1;
  }

  swg::phys::DiffracGrid dg{};
  dg.mxc = mxc;
  dg.myc = myc;
  dg.mcgrd = mcgrd;
  dg.kgrpnt = kgrpnt.data();
  dg.dep2 = dep2.data();
  dg.xcgrid = xcgrid.data();
  dg.ycgrid = ycgrid.data();
  dg.cross = cross.data();

  std::vector<real> k_arr(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> cg_arr(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> en_a(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> en_b(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> difparam(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> difpardx(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> difpardy(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> lape_g(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> denom_g(static_cast<size_t>(mcgrd), real(0.0f));

  swg::phys::diffrac_solve_grid(dp, dg, mdc, msc, spcsig.data(), ac2_all.data(), k_arr.data(), cg_arr.data(),
                                en_a.data(), en_b.data(), difparam.data(), difpardx.data(), difpardy.data(),
                                lape_g.data(), denom_g.data());

  const real* en_amp_ptr = ((static_cast<int32_t>(dp.smnum) % 2) == 1) ? en_b.data() : en_a.data();

  std::vector<real> lape_ref, denom_ref, dp_ref;
  difpar_scatter_ref(dp, dg, en_amp_ptr, k_arr.data(), cg_arr.data(), lape_ref, denom_ref, dp_ref);
  int32_t gather_mismatches = 0;
  for (int32_t i = 0; i < mcgrd; ++i) {
    const size_t idx = static_cast<size_t>(i);
    if (f32_to_u32(lape_g[idx]) != f32_to_u32(lape_ref[idx]) ||
        f32_to_u32(denom_g[idx]) != f32_to_u32(denom_ref[idx]) ||
        f32_to_u32(difparam[idx]) != f32_to_u32(dp_ref[idx])) {
      ++gather_mismatches;
    }
  }
  log.expect(gather_mismatches == 0, "DIFPAR atomic-free gather == Fortran scatter (0 bit diffs)");

  const size_t p0 = static_cast<size_t>(kgrpnt[static_cast<size_t>(2 * mxc + 3)] - 1);
  const size_t p_shad = static_cast<size_t>(kgrpnt[static_cast<size_t>(1 * mxc + 4)] - 1);
  const size_t p_open = static_cast<size_t>(kgrpnt[static_cast<size_t>(4 * mxc + 2)] - 1);
  log.expect(difparam[p0] != real(1.0f) && std::isfinite(difparam[p0]), "DIFPARAM non-trivial at breakwater tip");
  log.expect(difpardx[p0] != real(0.0f) || difpardy[p0] != real(0.0f), "DIFPARDX/Y non-zero at breakwater tip");
  rec("dif.grid.dp_p0", difparam[p0]);          // 0
  rec("dif.grid.dpx_p0", difpardx[p0]);         // 1
  rec("dif.grid.dpy_p0", difpardy[p0]);         // 2
  rec("dif.grid.dp_shadow", difparam[p_shad]);  // 3
  rec("dif.grid.dpx_shadow", difpardx[p_shad]); // 4
  rec("dif.grid.dpy_shadow", difpardy[p_shad]); // 5
  rec("dif.grid.dp_open", difparam[p_open]);    // 6

  // Curvilinear spherical DIFPAR (OPTG=3, KSPHER=1) over full 7 x 6 grid
  swg::phys::DiffracParams dp_curv = dp;
  dp_curv.optg = 3;
  dp_curv.kspher = 1;
  swg::phys::DiffracGrid dg_sph = dg;
  dg_sph.xcgrid = xc_sph.data();
  dg_sph.ycgrid = yc_sph.data();
  std::vector<real> dp_sph(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> dpx_sph(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> dpy_sph(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> k_sph(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> cg_sph(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> en_sa(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> en_sb(static_cast<size_t>(mcgrd), real(0.0f));
  swg::phys::diffrac_solve_grid(dp_curv, dg_sph, mdc, msc, spcsig.data(), ac2_all.data(), k_sph.data(), cg_sph.data(),
                                en_sa.data(), en_sb.data(), dp_sph.data(), dpx_sph.data(), dpy_sph.data());
  log.expect(std::isfinite(dp_sph[p0]) && dp_sph[p0] > real(0.0f), "DIFPAR OPTG=3 KSPHER=1 finite positive");
  log.expect(dpx_sph[p_shad] != real(0.0f) && dpy_sph[p_shad] != real(0.0f), "DIFPAR OPTG=3 KSPHER=1 grads non-zero");
  rec("dif.curv_sph.dp", dp_sph[p0]);          // 7
  rec("dif.curv_sph.dpx", dpx_sph[p_shad]);    // 8
  rec("dif.curv_sph.dpy", dpy_sph[p_shad]);    // 9

  // 1c. SPROXY & SPROSD matching verbatim SWAN stencil at (ix=3, iy=2), id=1 (1-based 2), is=2 (1-based 3)
  const size_t kcg1 = static_cast<size_t>(kgrpnt[static_cast<size_t>(2 * mxc + 3)] - 1);
  const size_t kcg2 = static_cast<size_t>(kgrpnt[static_cast<size_t>(2 * mxc + 2)] - 1);
  const size_t kcg3 = static_cast<size_t>(kgrpnt[static_cast<size_t>(1 * mxc + 3)] - 1);
  const size_t kcg4 = static_cast<size_t>(kgrpnt[static_cast<size_t>(3 * mxc + 3)] - 1);
  const size_t kcg5 = static_cast<size_t>(kgrpnt[static_cast<size_t>(2 * mxc + 4)] - 1);
  const auto disp_p0 = swg::phys::kscip1_point(spcsig[2], dep2[kcg1], kGrav);
  const real cgo_p0 = disp_p0.cg;
  const real kloc1 = disp_p0.k;

  real cax_v = cgo_p0 * ecos[1];
  real cay_v = cgo_p0 * esin[1];
  swg::phys::diffrac_scale_cax_cay(dp, difparam[p0], cax_v, cay_v);
  rec("dif.sproxy.cax", cax_v);  // 10
  rec("dif.sproxy.cay", cay_v);  // 11

  const real rdx1 = real(1.0f) / dp.dx;
  const real rdx2 = real(0.0f);
  const real rdy1 = real(0.0f);
  const real rdy2 = real(1.0f) / dp.dy;
  const real dhdx = real(0.5f) * rdx1 * (dep2[kcg5] - dep2[kcg2]) + real(0.5f) * rdx2 * (dep2[kcg4] - dep2[kcg3]);
  const real dhdy = real(0.5f) * rdy1 * (dep2[kcg5] - dep2[kcg2]) + real(0.5f) * rdy2 * (dep2[kcg4] - dep2[kcg3]);
  const real duxdx = real(0.5f) * rdx1 * (ux2[kcg5] - ux2[kcg2]) + real(0.5f) * rdx2 * (ux2[kcg4] - ux2[kcg3]);
  const real duxdy = real(0.5f) * rdy1 * (ux2[kcg5] - ux2[kcg2]) + real(0.5f) * rdy2 * (ux2[kcg4] - ux2[kcg3]);
  const real duydx = real(0.5f) * rdx1 * (uy2[kcg5] - uy2[kcg2]) + real(0.5f) * rdx2 * (uy2[kcg4] - uy2[kcg3]);
  const real duydy = real(0.5f) * rdy1 * (uy2[kcg5] - uy2[kcg2]) + real(0.5f) * rdy2 * (uy2[kcg4] - uy2[kcg3]);
  const real cast3 = ux2[kcg1] * dhdx;
  const real cast4 = uy2[kcg1] * dhdy;
  const real kd1 = (kloc1 * dep2[kcg1] > real(30.0f)) ? real(30.0f) : (kloc1 * dep2[kcg1]);
  const real vlsinh = swg::batch::bathy_sinhf(real(2.0f) * kd1);
  const real coef = spcsig[2] / vlsinh;
  const real cast1 = kloc1 * coef;
  const real cast5 = cgo_p0 * kloc1;
  const real cad_tmp = coef * (esin[1] * dhdx - ecos[1] * dhdy);

  const real cad_nc =
      swg::phys::diffrac_adapt_cad_nocurrent(difparam[p0], difpardx[p0], difpardy[p0], cgo_p0, ecos[1], esin[1], cad_tmp);
  real cas_cur = real(0.0f), cad_cur = real(0.0f);
  swg::phys::diffrac_adapt_cad_cas_current(difparam[p0], difpardx[p0], difpardy[p0], cgo_p0, ecos[1], esin[1],
                                           coscos[1], sincos[1], sinsin[1], cast1, real(0.0f), cast3, cast4, cast5,
                                           cad_tmp, duxdx, duxdy, duydx, duydy, cas_cur, cad_cur);
  log.expect(std::isfinite(cad_nc) && std::isfinite(cas_cur) && std::isfinite(cad_cur), "SPROSD CAD/CAS finite");
  rec("dif.sprosd.cad_nc", cad_nc);    // 12
  rec("dif.sprosd.cas_cur", cas_cur);  // 13
  rec("dif.sprosd.cad_cur", cad_cur);  // 14

  // ==========================================================================
  // 2. OBSTACLES (src/phys/obstacles.h)
  // ==========================================================================
  bool on_obst = false;
  const bool tc_hit = swg::phys::tcross(real(0.0f), real(100.0f), real(50.0f), real(50.0f), real(25.0f), real(25.0f),
                                        real(0.0f), real(80.0f), &on_obst);
  const bool h1 = tc_hit && !on_obst;
  log.expect(h1, "TCROSS horizontal crossing");
  const bool tc_vert = swg::phys::tcross(real(50.0f), real(50.0f), real(20.0f), real(80.0f), real(0.0f), real(100.0f),
                                         real(40.0f), real(60.0f), &on_obst);
  const bool h2 = tc_vert && !on_obst;
  log.expect(h2, "TCROSS vertical link (ABS(X2-X1)<=TINY swap)");
  const bool tc_on = swg::phys::tcross(real(50.0f), real(100.0f), real(50.0f), real(50.0f), real(25.0f), real(25.0f),
                                       real(0.0f), real(80.0f), &on_obst);
  const bool h3 = tc_on && on_obst;
  log.expect(h3, "TCROSS X1ONOBST true at endpoint");
  const bool h4 = !swg::phys::tcross(real(0.0f), real(100.0f), real(0.0f), real(100.0f), real(10.0f), real(10.0f),
                                     real(20.0f), real(20.0f));
  log.expect(h4, "TCROSS parallel false");

  const bool u1 = swg::phys::swan_cross_obstacle(real(0.0f), real(10.0f), real(0.0f), real(10.0f), real(0.0f),
                                                 real(10.0f), real(10.0f), real(0.0f));
  const bool u2 = !swg::phys::swan_cross_obstacle(real(0.0f), real(10.0f), real(0.0f), real(0.0f), real(0.0f),
                                                  real(10.0f), real(5.0f), real(5.0f));
  log.expect(u1, "SwanCrossObstacle X-cross true");
  log.expect(u2, "SwanCrossObstacle parallel false");

  real ox[2] = {real(125.0f), real(125.0f)};
  real oy[2] = {real(-10.0f), real(125.0f)};
  swg::phys::ObstacleDesc ob_geom{};
  ob_geom.ncrpts = 2;
  ob_geom.xcrp = ox;
  ob_geom.ycrp = oy;
  std::vector<int32_t> cross_built(static_cast<size_t>(2 * mcgrd), 0);
  swg::phys::swobst_build_cross(mxc, myc, mcgrd, kgrpnt.data(), xcgrid.data(), ycgrid.data(), 1, &ob_geom,
                                cross_built.data());
  const int32_t k_obs = kgrpnt[static_cast<size_t>(1 * mxc + 3)];
  const int32_t k_left = kgrpnt[static_cast<size_t>(1 * mxc + 2)];
  const int32_t k_bot = kgrpnt[static_cast<size_t>(0 * mxc + 3)];
  const bool obs_ok =
      (cross_built[static_cast<size_t>((k_obs - 1) * 2 + 0)] == 1) &&
      (cross_built[static_cast<size_t>((k_obs - 1) * 2 + 1)] == 0);
  log.expect(obs_ok, "SWOBST sets CROSS(1, k_obs)=1 and CROSS(2, k_obs)=0");
  int32_t l1 = 0, l2 = 0;
  swg::phys::obstacle_sweep_links(1, k_obs, k_left, k_bot, cross_built.data(), l1, l2);
  log.expect(l1 == 1 && l2 == 0, "SWOMPU SWPDIR=1 link lookup");
  swg::phys::obstacle_sweep_links(2, k_left, k_obs, k_bot, cross_built.data(), l1, l2);
  log.expect(l1 == 1 && l2 == 0, "SWOMPU SWPDIR=2 link lookup");

  const real geom_flags = (h1 ? real(1.0f) : real(0.0f)) + (h2 ? real(2.0f) : real(0.0f)) +
                          (h3 ? real(4.0f) : real(0.0f)) + (h4 ? real(8.0f) : real(0.0f)) +
                          (u1 ? real(16.0f) : real(0.0f)) + (u2 ? real(32.0f) : real(0.0f)) +
                          (obs_ok ? real(64.0f) : real(0.0f));
  rec("obs.geom.flags", geom_flags);  // 15

  // 2a. Freeboard + Constant + Reflection coupling (tests BOTH FBT and FBR!)
  std::vector<uint8_t> anybin_df(static_cast<size_t>(mdc * msc), 1u);
  std::vector<uint8_t> anybin_ff(static_cast<size_t>(mdc * msc), 1u);
  std::vector<real> cax_df(static_cast<size_t>(mdc * msc), real(4.2f));
  std::vector<real> cay_df(static_cast<size_t>(mdc * msc), real(1.3f));
  std::vector<real> obredf_fb(static_cast<size_t>(mdc * msc), real(1.0f));
  std::vector<real> reflso_fb(static_cast<size_t>(mdc * msc), real(0.0f));
  std::vector<real> prdif_buf(static_cast<size_t>(mdc / 2 + 1), real(0.0f));

  swg::phys::ObstacleDesc ob_c{};
  ob_c.trtype = 0;
  ob_c.trcoef[0] = real(0.65f);
  ob_c.fbtyp1 = 1;
  ob_c.fbcoef[0] = real(0.5f);
  ob_c.fbcoef[1] = real(1.2f);
  ob_c.fbcoef[2] = real(0.8f);
  ob_c.rftyp1 = 1;
  ob_c.rfcoef[0] = real(0.45f);
  real fbr_fb = real(1.0f);
  swg::phys::obstacle_compute_obredf<DirFast>(ob_c, mdc, msc, spcsig.data(), ac2_sample.data(), real(1.4f), real(0.1f),
                                              real(0.05f), real(7.5f), real(8.0f), ddir, pi, obredf_fb.data(), fbr_fb);
  swg::phys::obstacle_reflect_link<DirFast>(ob_c, fbr_fb, mdc, msc, true, ddir, pi, real(10.0f), real(50.0f),
                                            real(50.0f), real(0.0f), real(50.0f), real(100.0f), real(0.02f),
                                            real(0.01f), spcsig.data(), spcdir_th.data(), anybin_df.data(),
                                            ac2_sample.data(), cax_df.data(), cay_df.data(), obredf_fb.data(),
                                            prdif_buf.data(), reflso_fb.data());
  const real tr_const = obredf_fb[0];
  log.expect(tr_const > real(0.0f) && tr_const < real(0.4225f), "SWTRCF freeboard reduces constant Kt^2");
  rec("obs.tr.const", tr_const);                                                 // 16
  rec("obs.fb.refl", reflso_fb[static_cast<size_t>(DirFast::off(5, 2, mdc, msc))]);  // 17

  // 2b. LQUAY
  swg::phys::ObstacleDesc ob_q = ob_c;
  ob_q.fbtyp2 = 1;
  ob_q.rftyp1 = 0;
  const swg::phys::ObstFreeboardFactors fb_q =
      swg::phys::obstacle_freeboard_factors(ob_q, real(1.4f), real(0.0f), real(0.0f), real(3.0f), real(8.0f));
  const real tr_quay = swg::phys::obstacle_trcf_const(ob_q, fb_q.fbt);
  log.expect_bit_eq(fb_q.fbt, real(99999.0f), "SWTRCF LQUAY FBT==99999");
  log.expect_bit_eq(fb_q.fbr, real(0.0f), "SWTRCF LQUAY FBR==0");
  log.expect_bit_eq(tr_quay, real(1.0f), "SWTRCF LQUAY TRCF clamps to 1");
  rec("obs.tr.quay", tr_quay);  // 18

  // 2c. Goda & Seelig (ITRAS=1)
  swg::phys::ObstacleDesc ob_g{};
  ob_g.trtype = 1;
  ob_g.trcoef[0] = real(0.8f);
  ob_g.trcoef[1] = real(2.6f);
  ob_g.trcoef[2] = real(0.15f);
  const real tr_goda = swg::phys::obstacle_trcf_goda(ob_g, real(1.5f), real(0.0f), real(0.0f), pi);
  const real tr_goda_low = swg::phys::obstacle_trcf_goda(ob_g, real(0.1f), real(5.0f), real(0.0f), pi);
  const real tr_goda_hi = swg::phys::obstacle_trcf_goda(ob_g, real(0.1f), real(-5.0f), real(0.0f), pi);
  log.expect(tr_goda > real(0.05f) && tr_goda < real(0.5f), "SWTRCF Goda interior range");
  log.expect(std::fabs(tr_goda_low - real(1.0f)) < real(1.0e-6f), "SWTRCF Goda FVH<=ALOW -> Kt^2=1");
  log.expect(tr_goda_hi < real(1.0e-6f), "SWTRCF Goda FVH>=BUPL -> Kt^2=0");
  rec("obs.tr.goda", tr_goda);  // 19

  // 2d. d'Angremond & Van der Meer (ITRAS=2) using real peak_freq_idx on ac2_sample
  const int32_t peak_df = swg::phys::obstacle_peak_freq_idx<DirFast>(mdc, msc, spcsig.data(), ac2_sample.data(), ddir);
  const int32_t peak_ff = swg::phys::obstacle_peak_freq_idx<FreqFast>(mdc, msc, spcsig.data(), ac2_sample_ff.data(), ddir);
  log.expect(peak_df == peak_ff && peak_df >= 0 && peak_df < msc, "SWTRCF peak_freq_idx DirFast==FreqFast");
  const real sig_peak = spcsig[static_cast<size_t>(peak_df)];

  swg::phys::ObstacleDesc ob_d{};
  ob_d.trtype = 2;
  ob_d.trcoef[0] = real(-0.6f);
  ob_d.trcoef[1] = real(25.0f);
  ob_d.trcoef[2] = real(0.0f);
  const real tr_d0 = swg::phys::obstacle_trcf_dangremond(ob_d, real(1.5f), real(0.0f), real(0.0f), sig_peak, pi);
  ob_d.trcoef[0] = real(0.05f);
  ob_d.trcoef[2] = real(7.5f);
  const real tr_d5 = swg::phys::obstacle_trcf_dangremond(ob_d, real(1.5f), real(0.0f), real(0.0f), sig_peak, pi);
  ob_d.trcoef[2] = real(15.0f);
  const real tr_d10 = swg::phys::obstacle_trcf_dangremond(ob_d, real(1.5f), real(0.0f), real(0.0f), sig_peak, pi);
  ob_d.trcoef[2] = real(22.5f);
  const real tr_d15 = swg::phys::obstacle_trcf_dangremond(ob_d, real(1.5f), real(0.0f), real(0.0f), sig_peak, pi);
  log.expect(tr_d0 > real(0.01f) && tr_d5 > tr_d10 && tr_d10 > tr_d15 && tr_d15 > real(0.0026f),
             "SWTRCF d'Angremond all 4 BVH regimes strictly interior & monotonic");
  rec("obs.tr.dang0", tr_d0);    // 20
  rec("obs.tr.dang5", tr_d5);    // 21
  rec("obs.tr.dang10", tr_d10);  // 22
  rec("obs.tr.dang15", tr_d15);  // 23

  // 2e. 1D frequency-dependent (ITRAS=11)
  std::vector<real> tr1d(static_cast<size_t>(msc), real(0.5f));
  tr1d[3] = real(0.8f);
  swg::phys::ObstacleDesc ob_11{};
  ob_11.trtype = 11;
  ob_11.trcf1d = tr1d.data();
  std::vector<real> obredf_11(static_cast<size_t>(mdc * msc), real(0.0f));
  real fbr_tmp = real(0.0f);
  swg::phys::obstacle_compute_obredf(ob_11, mdc, msc, spcsig.data(), ac2_sample.data(), real(1.5f), real(0.0f),
                                     real(0.0f), real(5.0f), real(5.0f), ddir, pi, obredf_11.data(), fbr_tmp);
  log.expect_bit_eq(obredf_11[static_cast<size_t>(DirFast::off(2, 3, mdc, msc))], real(0.8f) * real(0.8f),
                    "SWTRCF ITRAS=11 1D freq Kt^2");
  rec("obs.tr.1d", obredf_11[static_cast<size_t>(DirFast::off(2, 3, mdc, msc))]);  // 24

  // 2f. REFLECT: specular, diffuse, freq-dependent (LRFRD=1), plus zero-length guard counter
  std::vector<real> obredf_df(static_cast<size_t>(mdc * msc), real(0.25f));
  std::vector<real> reflso_spec(static_cast<size_t>(mdc * msc), real(0.0f));
  std::vector<real> reflso_spec_ff(static_cast<size_t>(mdc * msc), real(0.0f));
  std::vector<real> reflso_diff(static_cast<size_t>(mdc * msc), real(0.0f));
  std::vector<real> reflso_fd(static_cast<size_t>(mdc * msc), real(0.0f));

  swg::phys::ObstacleDesc ob_rs{};
  ob_rs.rftyp1 = 1;
  ob_rs.rftyp2 = 0;
  ob_rs.rftyp3 = 0;
  ob_rs.rfcoef[0] = real(0.45f);
  bool refltst_ok = true;
  swg::phys::obstacle_reflect_link<DirFast>(ob_rs, real(1.0f), mdc, msc, true, ddir, pi, real(10.0f), real(50.0f),
                                            real(50.0f), real(0.0f), real(50.0f), real(100.0f), real(0.02f),
                                            real(0.01f), spcsig.data(), spcdir_th.data(), anybin_df.data(),
                                            ac2_sample.data(), cax_df.data(), cay_df.data(), obredf_df.data(),
                                            prdif_buf.data(), reflso_spec.data(), &refltst_ok);
  swg::phys::obstacle_reflect_link<FreqFast>(ob_rs, real(1.0f), mdc, msc, true, ddir, pi, real(10.0f), real(50.0f),
                                             real(50.0f), real(0.0f), real(50.0f), real(100.0f), real(0.02f),
                                             real(0.01f), spcsig.data(), spcdir_th.data(), anybin_ff.data(),
                                             ac2_sample_ff.data(), cax_df.data(), cay_df.data(), obredf_df.data(),
                                             prdif_buf.data(), reflso_spec_ff.data());
  log.expect(refltst_ok, "REFLECT specular REF0+OBREDF<=1");
  log.expect_bit_eq(reflso_spec[static_cast<size_t>(DirFast::off(5, 2, mdc, msc))],
                    reflso_spec_ff[static_cast<size_t>(FreqFast::off(5, 2, mdc, msc))],
                    "REFLECT specular DirFast==FreqFast");
  rec("obs.refl.spec", reflso_spec[static_cast<size_t>(DirFast::off(5, 2, mdc, msc))]);  // 25

  swg::phys::ObstacleDesc ob_rd = ob_rs;
  ob_rd.rftyp2 = 1;
  ob_rd.rfcoef[1] = real(2.0f);
  swg::phys::obstacle_reflect_link<DirFast>(ob_rd, real(1.0f), mdc, msc, true, ddir, pi, real(10.0f), real(50.0f),
                                            real(50.0f), real(0.0f), real(50.0f), real(100.0f), real(0.02f),
                                            real(0.01f), spcsig.data(), spcdir_th.data(), anybin_df.data(),
                                            ac2_sample.data(), cax_df.data(), cay_df.data(), obredf_df.data(),
                                            prdif_buf.data(), reflso_diff.data());
  log.expect(reflso_diff[static_cast<size_t>(DirFast::off(5, 2, mdc, msc))] > real(0.0f), "REFLECT diffuse positive");
  rec("obs.refl.diff", reflso_diff[static_cast<size_t>(DirFast::off(5, 2, mdc, msc))]);  // 26

  swg::phys::ObstacleDesc ob_rf = ob_rs;
  ob_rf.rftyp3 = 1;
  ob_rf.rfcoef[2] = real(0.565f);
  ob_rf.rfcoef[3] = real(0.75f);
  ob_rf.rfcoef[4] = real(-21.0f);
  ob_rf.rfcoef[5] = real(0.066f);
  swg::phys::obstacle_reflect_link<DirFast>(ob_rf, real(1.0f), mdc, msc, true, ddir, pi, real(10.0f), real(50.0f),
                                            real(50.0f), real(0.0f), real(50.0f), real(100.0f), real(0.02f),
                                            real(0.01f), spcsig.data(), spcdir_th.data(), anybin_df.data(),
                                            ac2_sample.data(), cax_df.data(), cay_df.data(), obredf_df.data(),
                                            prdif_buf.data(), reflso_fd.data());
  log.expect(reflso_fd[static_cast<size_t>(DirFast::off(5, 2, mdc, msc))] > real(0.0f), "REFLECT LRFRD=1 positive");
  rec("obs.refl.fd", reflso_fd[static_cast<size_t>(DirFast::off(5, 2, mdc, msc))]);  // 27

  // Counted zero-length obstacle segment guard test
  int32_t zero_len_cnt = 0;
  std::vector<real> reflso_zero(static_cast<size_t>(mdc * msc), real(0.0f));
  swg::phys::obstacle_reflect_link<DirFast>(ob_rs, real(1.0f), mdc, msc, true, ddir, pi, real(10.0f), real(50.0f),
                                            real(50.0f), real(50.0f), real(50.0f), real(50.0f), real(0.02f),
                                            real(0.01f), spcsig.data(), spcdir_th.data(), anybin_df.data(),
                                            ac2_sample.data(), cax_df.data(), cay_df.data(), obredf_df.data(),
                                            prdif_buf.data(), reflso_zero.data(), nullptr, &zero_len_cnt);
  log.expect(zero_len_cnt == 1 && reflso_zero[static_cast<size_t>(DirFast::off(5, 2, mdc, msc))] == real(0.0f),
             "REFLECT zero-length obstacle segment counted guard == 1");

  // 2g. STRSXY (Cartesian + Spherical)
  const real fxy2_cart = swg::phys::obstacle_strsxy_fxy2(real(0.02f), real(0.015f), real(0.01f), real(0.025f),
                                                         real(5.0f), real(2.0f), real(0.4f), real(0.36f), real(4.5f),
                                                         real(1.8f), real(0.3f), real(0.81f), 0);
  const real fxy2_sph = swg::phys::obstacle_strsxy_fxy2(real(0.02f), real(0.015f), real(0.01f), real(0.025f),
                                                        real(5.0f), real(2.0f), real(0.4f), real(0.36f), real(4.5f),
                                                        real(1.8f), real(0.3f), real(0.81f), 1, real(0.62f),
                                                        real(0.621f), real(0.619f));
  log.expect(fxy2_cart > real(0.0f) && fxy2_sph > real(0.0f), "STRSXY FXY2 positive");
  rec("obs.strsxy.cart", fxy2_cart);  // 28
  rec("obs.strsxy.sph", fxy2_sph);    // 29

  // ==========================================================================
  // 3. VEGETATION (src/phys/vegetation.h)
  // ==========================================================================
  std::vector<swg::phys::VegLayer> layers = {
      {real(1.0f), real(0.04f), real(100.0f), real(1.0f)},
      {real(1.5f), real(0.03f), real(70.0f), real(0.9f)},
      {real(1.0f), real(0.02f), real(40.0f), real(0.8f)},
  };
  swg::phys::VegParams vp{};
  vp.iveg = 1;
  vp.ilmax = 3;
  vp.layers = layers.data();
  vp.varnpl = true;
  vp.grav = kGrav;
  vp.pi = pi;

  const auto vr_kd10 = swg::phys::sveg_suzuki_factor(vp, real(50.0f), real(0.25f), real(1.5f), real(0.18f), real(1.2f));
  const auto vr_sub = swg::phys::sveg_suzuki_factor(vp, real(6.0f), real(0.20f), real(1.2f), real(0.18f), real(1.2f));
  const auto vr_emer = swg::phys::sveg_suzuki_factor(vp, real(0.6f), real(0.35f), real(1.2f), real(0.10f), real(1.2f));
  const auto vr_part = swg::phys::sveg_suzuki_factor(vp, real(2.1f), real(0.25f), real(1.2f), real(0.15f), real(1.2f));
  const auto vr_bnd_lo = swg::phys::sveg_suzuki_factor(vp, real(3.5f), real(0.20f), real(1.2f), real(0.18f), real(1.2f));
  const auto vr_bnd_hi =
      swg::phys::sveg_suzuki_factor(vp, real(3.5001f), real(0.20f), real(1.2f), real(0.18f), real(1.2f));

  log.expect(vr_kd10.regime == 0 && vr_kd10.sveg_fac == real(0.0f), "SVEG IVEG=1 KD>10 exit");
  log.expect(vr_sub.regime == 1 && vr_sub.sveg_fac > real(0.0f), "SVEG IVEG=1 submerged positive");
  log.expect(vr_emer.regime == 2 && vr_emer.sveg_fac > real(0.0f), "SVEG IVEG=1 emergent positive");
  log.expect(vr_part.regime == 3 && vr_part.sveg_fac > real(0.0f), "SVEG IVEG=1 partial positive");
  log.expect(vr_bnd_lo.regime == 3 && vr_bnd_hi.regime == 1 &&
                 std::fabs(vr_bnd_hi.sveg_fac - vr_bnd_lo.sveg_fac) / vr_bnd_lo.sveg_fac < real(1.0e-3f),
             "SVEG IVEG=1 continuous across DEP==SLAYH");
  rec("veg.suz.kd10", vr_kd10.sveg_fac);  // 30
  rec("veg.suz.sub", vr_sub.sveg_fac);    // 31
  rec("veg.suz.emer", vr_emer.sveg_fac);  // 32
  rec("veg.suz.part", vr_part.sveg_fac);  // 33

  std::vector<real> kw_veg(static_cast<size_t>(msc), real(0.0f));
  for (int32_t is = 0; is < msc; ++is) {
    kw_veg[static_cast<size_t>(is)] = swg::phys::kscip1_point(spcsig[static_cast<size_t>(is)], real(18.0f), kGrav).k;
  }
  swg::phys::VegParams vp2 = vp;
  vp2.iveg = 2;
  vp2.ilmax = 1;
  std::vector<real> sveget_noscr(static_cast<size_t>(msc), real(0.0f));
  std::vector<real> sveget_scr(static_cast<size_t>(msc), real(0.0f));
  std::vector<real> sveget_ff(static_cast<size_t>(msc), real(0.0f));
  std::vector<real> fdd_scr(static_cast<size_t>(msc), real(0.0f));
  swg::phys::sveg_jacobsen_factors<DirFast>(vp2, mdc, msc, msc, real(18.0f), real(1.0f), ddir, frintf, spcsig.data(),
                                            kw_veg.data(), ac2_sample.data(), sveget_noscr.data(), nullptr);
  swg::phys::sveg_jacobsen_factors<DirFast>(vp2, mdc, msc, msc, real(18.0f), real(1.0f), ddir, frintf, spcsig.data(),
                                            kw_veg.data(), ac2_sample.data(), sveget_scr.data(), fdd_scr.data());
  swg::phys::sveg_jacobsen_factors<FreqFast>(vp2, mdc, msc, msc, real(18.0f), real(1.0f), ddir, frintf, spcsig.data(),
                                             kw_veg.data(), ac2_sample_ff.data(), sveget_ff.data(), nullptr);
  for (int32_t is = 0; is < msc; ++is) {
    log.expect_bit_eq(sveget_noscr[static_cast<size_t>(is)], sveget_scr[static_cast<size_t>(is)],
                      "SVEG IVEG=2 no-scratch==scratch");
    log.expect_bit_eq(sveget_noscr[static_cast<size_t>(is)], sveget_ff[static_cast<size_t>(is)],
                      "SVEG IVEG=2 DirFast==FreqFast");
  }
  log.expect(sveget_noscr[0] > real(0.0f) && sveget_noscr[5] > real(0.0f), "SVEG IVEG=2 positive");
  rec("veg.jac.0", sveget_noscr[0]);  // 34
  rec("veg.jac.5", sveget_noscr[5]);  // 35

  std::vector<real> kw_deep(static_cast<size_t>(msc), real(0.0f));
  for (int32_t is = 0; is < msc; ++is) {
    kw_deep[static_cast<size_t>(is)] = swg::phys::kscip1_point(spcsig[static_cast<size_t>(is)], real(30.0f), kGrav).k;
  }
  log.expect(kw_deep[static_cast<size_t>(msc - 1)] * real(30.0f) > real(20.0f), "SVEG IVEG=2 KD>=20 triggered");
  std::vector<real> sveget_deep(static_cast<size_t>(msc), real(0.0f));
  swg::phys::sveg_jacobsen_factors<DirFast>(vp2, mdc, msc, msc, real(30.0f), real(1.0f), ddir, frintf, spcsig.data(),
                                            kw_deep.data(), ac2_sample.data(), sveget_deep.data(), nullptr);
  log.expect(std::isfinite(sveget_deep[static_cast<size_t>(msc - 1)]) &&
                 sveget_deep[static_cast<size_t>(msc - 1)] >= real(0.0f),
             "SVEG IVEG=2 KD>=20 finite non-negative");
  rec("veg.jac.deep_hi", sveget_deep[static_cast<size_t>(msc - 1)]);  // 36

  std::vector<int32_t> idcmin(static_cast<size_t>(msc), 11);
  std::vector<int32_t> idcmax(static_cast<size_t>(msc), 14);
  std::vector<real> imatda_v(static_cast<size_t>(mdc * msc), real(0.0f));
  std::vector<real> dissc1_v(static_cast<size_t>(mdc * msc), real(0.0f));
  swg::phys::sveg_apply_sector(mdc, msc, msc, idcmin.data(), idcmax.data(), sveget_noscr.data(), imatda_v.data(),
                               dissc1_v.data());
  log.expect_bit_eq(imatda_v[static_cast<size_t>(DirFast::off(0, 2, mdc, msc))], sveget_noscr[2],
                    "sveg_apply_sector wrapped id=0 updated");
  log.expect_bit_eq(imatda_v[static_cast<size_t>(DirFast::off(5, 2, mdc, msc))], real(0.0f),
                    "sveg_apply_sector outside sector untouched");

  // ==========================================================================
  // 4. MUD, SEA ICE, AND WAVE-INDUCED SETUP (src/phys/mud_ice.h)
  // ==========================================================================
  const auto k1_deep = swg::phys::kscip1_point(real(10.0f), real(10.0f), kGrav);
  const auto k1_shal = swg::phys::kscip1_point(real(1.0e-7f), real(1.0f), kGrav);
  const auto k1_mid = swg::phys::kscip1_point(spcsig[2], real(5.0f), kGrav);
  log.expect_bit_eq(k1_deep.n, real(0.5f), "KSCIP1 deep N==0.5");
  log.expect_bit_eq(k1_shal.n, real(1.0f), "KSCIP1 very-shallow N==1.0");
  log.expect(k1_mid.n > real(0.5f) && k1_mid.n < real(1.0f) && k1_mid.nd < real(0.0f), "KSCIP1 intermediate valid");
  rec("mud.k1.k", k1_mid.k);    // 37
  rec("mud.k1.cg", k1_mid.cg);  // 38
  rec("mud.k1.nd", k1_mid.nd);  // 39

  swg::phys::MudParams mp{};
  mp.imud = 1;
  mp.dm_const = real(0.5f);
  mp.grav = kGrav;
  const auto mr = swg::phys::kscip2_point(mp, spcsig[2], real(5.0f), real(0.5f), k1_mid);
  const auto mr_zero = swg::phys::kscip2_point(mp, spcsig[2], real(5.0f), real(0.0f), k1_mid);
  const auto mr_deep = swg::phys::kscip2_point(mp, real(10.0f), real(10.0f), real(0.5f), k1_deep);
  const real smud_val = swg::phys::smud_factor(mr.disp.k, real(5.0f), mr.dmw, mr.disp.cg);
  log.expect(mr.muddy_active && mr.dmw > real(0.0f) && smud_val > real(0.0f), "KSCIP2/NG/SMUD active positive");
  log.expect(!mr_zero.muddy_active && mr_zero.dmw == real(0.0f), "KSCIP2 DM=0 bypass");
  log.expect(!mr_deep.muddy_active && mr_deep.dmw == real(0.0f), "KSCIP2 K*D>=10 bypass");
  log.expect_bit_eq(swg::phys::smud_factor(real(2.5f), real(5.0f), mr.dmw, mr.disp.cg), real(0.0f), "SMUD KD>=10 == 0");
  rec("mud.k2.k", mr.disp.k);    // 40
  rec("mud.k2.cg", mr.disp.cg);  // 41
  rec("mud.k2.dmw", mr.dmw);     // 42
  rec("mud.smud", smud_val);     // 43

  // Second NG/KSCIP2 regime (larger DTILDE: DM=1.2, KINVISM=0.002)
  swg::phys::MudParams mp_hi = mp;
  mp_hi.kinvism = real(0.002f);
  const auto k1_hi = swg::phys::kscip1_point(spcsig[0], real(4.0f), kGrav);
  const auto mr_hi = swg::phys::kscip2_point(mp_hi, spcsig[0], real(4.0f), real(1.2f), k1_hi);
  log.expect(mr_hi.muddy_active && mr_hi.dmw > real(0.0f), "KSCIP2/NG high-DTILDE active positive");
  rec("mud.k2_hi.k", mr_hi.disp.k);  // 44
  rec("mud.k2_hi.dmw", mr_hi.dmw);   // 45

  // SICE: IICE=3 (R19 across all 8 frequencies), IICE=4 (D15), IICE=5 (M18), IICE=6 (R21B)
  swg::phys::IceParams ip3{};
  ip3.iice = 3;
  ip3.pi2 = two_pi;
  ip3.psice[1] = real(1.0e-5f);
  ip3.psice[2] = real(2.0e-4f);
  ip3.psice[3] = real(1.06e-3f);
  ip3.psice[4] = real(5.0e-4f);
  ip3.psice[5] = real(2.30e-2f);
  ip3.psice[6] = real(1.0e-3f);
  ip3.psice[7] = real(2.0e-3f);
  std::vector<real> ice_r19_all(static_cast<size_t>(msc), real(0.0f));
  for (int32_t is = 0; is < msc; ++is) {
    ice_r19_all[static_cast<size_t>(is)] =
        swg::phys::sice_factor(ip3, spcsig[static_cast<size_t>(is)], k1_mid.cg, real(0.75f), real(0.6f));
    char label[32];
    std::snprintf(label, sizeof(label), "ice.r19[%d]", is);
    rec(label, ice_r19_all[static_cast<size_t>(is)]);  // 46..53
  }
  log.expect(ice_r19_all[4] > real(0.0f), "SICE R19 positive");
  log.expect_bit_eq(swg::phys::sice_factor(ip3, spcsig[4], k1_mid.cg, real(0.0f), real(0.6f)), real(0.0f),
                    "SICE AICELOC==0 -> 0");

  swg::phys::IceParams ip4{};
  ip4.iice = 4;
  ip4.pi2 = two_pi;
  ip4.psice[0] = real(0.1f);
  const real ice_d15 = swg::phys::sice_factor(ip4, spcsig[4], k1_mid.cg, real(0.75f), real(0.6f));

  swg::phys::IceParams ip5{};
  ip5.iice = 5;
  ip5.pi2 = two_pi;
  ip5.psice[0] = real(0.059f);
  const real ice_m18 = swg::phys::sice_factor(ip5, spcsig[4], k1_mid.cg, real(0.75f), real(0.6f));

  swg::phys::IceParams ip6{};
  ip6.iice = 6;
  ip6.pi2 = two_pi;
  ip6.psice[0] = real(2.9f);
  ip6.psice[1] = real(4.5f);
  const real ice_r21b = swg::phys::sice_factor(ip6, spcsig[4], k1_mid.cg, real(0.75f), real(0.6f));

  log.expect(ice_d15 > real(0.0f) && ice_m18 > real(0.0f) && ice_r21b > real(0.0f), "SICE D15/M18/R21B positive");
  rec("ice.d15", ice_d15);    // 54
  rec("ice.m18", ice_m18);    // 55
  rec("ice.r21b", ice_r21b);  // 56

  // SETUPP: 1D (ONED=.TRUE.) and 2D (ONED=.FALSE. -> WFRCX, WFRCY, JCTA, RHS) on full 7 x 6 grid
  const real* ac2_p0_df = ac2_all.data() + p0 * static_cast<size_t>(mdc * msc);
  const std::vector<real> ac2_p0_vec(ac2_p0_df, ac2_p0_df + mdc * msc);
  const std::vector<real> ac2_p0_ff = to_freq_fast(mdc, msc, ac2_p0_vec);

  const auto rs_p0_df = swg::phys::setup_rad_stress_point<DirFast>(
      mdc, msc, dep2[p0], kGrav, ddir, frintf, false, real(1.0f), real(0.0f), spcsig.data(), coscos.data(),
      sincos.data(), sinsin.data(), ac2_p0_df);
  const auto rs_p0_ff = swg::phys::setup_rad_stress_point<FreqFast>(
      mdc, msc, dep2[p0], kGrav, ddir, frintf, false, real(1.0f), real(0.0f), spcsig.data(), coscos.data(),
      sincos.data(), sinsin.data(), ac2_p0_ff.data());
  log.expect_bit_eq(rs_p0_df.rsxx, rs_p0_ff.rsxx, "SETUPP RSXX DirFast==FreqFast");
  log.expect_bit_eq(rs_p0_df.rsxy, rs_p0_ff.rsxy, "SETUPP RSXY DirFast==FreqFast");
  log.expect_bit_eq(rs_p0_df.rsyy, rs_p0_ff.rsyy, "SETUPP RSYY DirFast==FreqFast");
  log.expect(rs_p0_df.rsxx > real(0.0f) && std::fabs(rs_p0_df.rsxy) > real(1.0e-5f) && rs_p0_df.rsyy > real(0.0f),
             "SETUPP RSXX/RSXY/RSYY non-trivial");

  // 4a. Full 1D SETUPP pipeline (radiation stress + 1D Euler + ref shift + depth/inundation)
  std::vector<real> rsxx_1d(static_cast<size_t>(mcgrd), real(0.0f));
  int32_t idxmax_1d = 0;
  real depmax_1d = real(0.0f);
  for (int32_t iy = 0; iy < myc; ++iy) {
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const int32_t ind = kgrpnt[static_cast<size_t>(iy * mxc + ix)];
      if (ind <= 1) continue;
      const size_t i0 = static_cast<size_t>(ind - 1);
      if (dep2[i0] <= kDepMin) continue;
      if (dep2[i0] > depmax_1d) {
        depmax_1d = dep2[i0];
        idxmax_1d = ind;
      }
      const real* ac_pt = ac2_all.data() + i0 * static_cast<size_t>(mdc * msc);
      rsxx_1d[i0] = swg::phys::setup_rad_stress_point<DirFast>(mdc, msc, dep2[i0], kGrav, ddir, frintf, true,
                                                               real(0.8660254f), real(0.5f), spcsig.data(),
                                                               coscos.data(), sincos.data(), sinsin.data(), ac_pt)
                        .rsxx;
    }
  }
  std::vector<real> setup_1d(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> dep_1d = dep2;
  for (int32_t iy = 0; iy < myc; ++iy) {
    swg::phys::setup_1d_euler_line(mxc, iy, kDepMin, kgrpnt.data(), dep_1d.data(), rsxx_1d.data(), setup_1d.data());
  }
  swg::phys::setup_apply_ref_shift(mcgrd, idxmax_1d, real(0.0f), kDepMin, dep_1d.data(), setup_1d.data());
  swg::phys::setup_update_depth_and_inundate(mxc, myc, kDepMin, kgrpnt.data(), dep2.data(), setup_1d.data(),
                                             dep_1d.data());
  const int32_t k_east = kgrpnt[static_cast<size_t>(2 * mxc + 6)];
  log.expect(rsxx_1d[p0] > real(0.0f) && setup_1d[static_cast<size_t>(k_east - 1)] > real(0.0f),
             "SETUPP 1D rotated SXX & shoreward setup positive");
  rec("set.rsxx_1d", rsxx_1d[p0]);                                // 57
  rec("set.setup_1d_east", setup_1d[static_cast<size_t>(k_east - 1)]);  // 58

  // 4b. Full 2D SETUPP -> SETUP2D force, JCTA, and interior RHS
  std::vector<real> rsxx_arr(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> rsxy_arr(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> rsyy_arr(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> wfrcx(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<real> wfrcy(static_cast<size_t>(mcgrd), real(0.0f));
  std::vector<swg::phys::Setup2DJcta> jcta_arr(static_cast<size_t>(mcgrd));

  for (int32_t iy = 0; iy < myc; ++iy) {
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const int32_t ind = kgrpnt[static_cast<size_t>(iy * mxc + ix)];
      if (ind <= 1) continue;
      const size_t i0 = static_cast<size_t>(ind - 1);
      if (dep2[i0] <= kDepMin) continue;
      const real* ac_pt = ac2_all.data() + i0 * static_cast<size_t>(mdc * msc);
      const auto rs = swg::phys::setup_rad_stress_point<DirFast>(mdc, msc, dep2[i0], kGrav, ddir, frintf, false,
                                                                 real(1.0f), real(0.0f), spcsig.data(), coscos.data(),
                                                                 sincos.data(), sinsin.data(), ac_pt);
      rsxx_arr[i0] = rs.rsxx;
      rsxy_arr[i0] = rs.rsxy;
      rsyy_arr[i0] = rs.rsyy;
    }
  }
  for (int32_t iy = 0; iy < myc; ++iy) {
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const int32_t ind = kgrpnt[static_cast<size_t>(iy * mxc + ix)];
      if (ind <= 1) continue;
      const size_t i0 = static_cast<size_t>(ind - 1);
      const auto wf = swg::phys::setup_2d_force_point(mxc, myc, ix, iy, kDepMin, kgrpnt.data(), dep2.data(),
                                                      xcgrid.data(), ycgrid.data(), rsxx_arr.data(), rsxy_arr.data(),
                                                      rsyy_arr.data());
      wfrcx[i0] = wf.wfrcx;
      wfrcy[i0] = wf.wfrcy;
      jcta_arr[i0] = swg::phys::setup_2d_jcta_point(mxc, myc, ix, iy, xcgrid.data(), ycgrid.data());
    }
  }
  const real rhs_probe =
      swg::phys::setup_2d_rhs_interior_point(mxc, 3, 2, kDepMin, kgrpnt.data(), dep2.data(), jcta_arr.data(),
                                             wfrcx.data(), wfrcy.data());
  log.expect(wfrcx[p0] != real(0.0f) && std::isfinite(rhs_probe), "SETUPP 2D WFRCX & RHS finite non-zero");
  rec("set.rsxx", rsxx_arr[p0]);   // 59
  rec("set.rsxy", rsxy_arr[p0]);   // 60
  rec("set.rsyy", rsyy_arr[p0]);   // 61
  rec("set.wfrcx", wfrcx[p0]);     // 62
  rec("set.wfrcy", wfrcy[p0]);     // 63
  rec("set.rhs", rhs_probe);       // 64

  // 4c. D-M4-R19: Full 31-frequency verbatim SICE IICE=3 (R19) coverage across [0.05, 1.20] Hz
  constexpr int32_t msc_r19 = 31;
  std::vector<real> spcsig_r19(static_cast<size_t>(msc_r19));
  {
    const real f_low_r19 = real(0.05f);
    const real f_high_r19 = real(1.20f);
    const real ratio_r19 = std::pow(f_high_r19 / f_low_r19, real(1.0f) / static_cast<real>(msc_r19 - 1));
    for (int32_t is = 0; is < msc_r19; ++is) {
      spcsig_r19[static_cast<size_t>(is)] = two_pi * f_low_r19 * std::pow(ratio_r19, static_cast<real>(is));
    }
  }
  swg::phys::IceParams ip3_31 = ip3;
  ip3_31.psice[6] = real(5.0e-2f);
  ip3_31.psice[7] = real(5.0e-2f);
  swg::phys::IceParams ip3_c5{};
  ip3_c5.iice = 3;
  ip3_c5.pi2 = two_pi;
  ip3_c5.psice[6] = real(1.0e-2f);
  swg::phys::IceParams ip3_c6{};
  ip3_c6.iice = 3;
  ip3_c6.pi2 = two_pi;
  ip3_c6.psice[7] = real(1.0e-2f);
  std::vector<real> ice_r19_31(static_cast<size_t>(msc_r19));
  std::vector<real> ice_r19_c5(static_cast<size_t>(msc_r19));
  std::vector<real> ice_r19_c6(static_cast<size_t>(msc_r19));
  for (int32_t is = 0; is < msc_r19; ++is) {
    const size_t idx = static_cast<size_t>(is);
    ice_r19_31[idx] = swg::phys::sice_factor(ip3_31, spcsig_r19[idx], k1_mid.cg, real(0.75f), real(0.6f));
    char label[32];
    std::snprintf(label, sizeof(label), "ice.r19_31[%d]", is);
    rec(label, ice_r19_31[idx]);  // 65..95
  }
  for (int32_t is = 0; is < msc_r19; ++is) {
    const size_t idx = static_cast<size_t>(is);
    ice_r19_c5[idx] = swg::phys::sice_factor(ip3_c5, spcsig_r19[idx], k1_mid.cg, real(0.75f), real(0.6f));
    char label[32];
    std::snprintf(label, sizeof(label), "ice.r19_c5[%d]", is);
    rec(label, ice_r19_c5[idx]);  // 96..126
  }
  for (int32_t is = 0; is < msc_r19; ++is) {
    const size_t idx = static_cast<size_t>(is);
    ice_r19_c6[idx] = swg::phys::sice_factor(ip3_c6, spcsig_r19[idx], k1_mid.cg, real(0.75f), real(0.6f));
    char label[32];
    std::snprintf(label, sizeof(label), "ice.r19_c6[%d]", is);
    rec(label, ice_r19_c6[idx]);  // 127..157
  }
  log.expect(ice_r19_31[30] > ice_r19_31[0] && ice_r19_c5[30] > real(0.0f) && ice_r19_c6[30] > real(0.0f),
             "SICE R19 31-freq monotonic & c5/c6 positive");

  // Counted degenerate-grid guard tests for setup_2d_force_point & setup_2d_jcta_point
  int32_t degen_cnt = 0;
  (void)swg::phys::setup_2d_force_point(1, 6, 0, 0, kDepMin, kgrpnt.data(), dep2.data(), xcgrid.data(), ycgrid.data(),
                                        rsxx_arr.data(), rsxy_arr.data(), rsyy_arr.data(), &degen_cnt);
  (void)swg::phys::setup_2d_jcta_point(7, 1, 0, 0, xcgrid.data(), ycgrid.data(), &degen_cnt);
  log.expect(degen_cnt == 2, "SETUPP/SETUP2D degenerate-grid counted guards == 2");

  // Dry inundation unit check
  std::vector<real> depsav_in = dep2;
  std::vector<real> dep_inund = dep2;
  std::vector<real> setup_in = setup_1d;
  const int32_t k_dry_edge = kgrpnt[static_cast<size_t>(2 * mxc + 5)];
  depsav_in[static_cast<size_t>(k_dry_edge - 1)] = real(0.04f);
  setup_in[static_cast<size_t>(k_dry_edge - 1)] = real(0.0f);
  setup_in[static_cast<size_t>(kgrpnt[static_cast<size_t>(2 * mxc + 4)] - 1)] = real(0.05f);
  swg::phys::setup_update_depth_and_inundate(mxc, myc, kDepMin, kgrpnt.data(), depsav_in.data(), setup_in.data(),
                                             dep_inund.data());
  log.expect(dep_inund[static_cast<size_t>(k_dry_edge - 1)] > kDepMin, "SETUPP inundation wets neighbor cell");

  // ==========================================================================
  // 5. STRICT 0-ULP CUDA DEVICE PARITY (when compiled with nvcc -x cu)
  //    EVERY SINGLE CHECK IS STRICT expect_bit_eq (0 ULP, ZERO tolerances!)
  // ==========================================================================
#if defined(__CUDACC__)
  {
    real* d_spcsig = cuda_upload(spcsig);
    real* d_spcsig_r19 = cuda_upload(spcsig_r19);
    real* d_spcdir = cuda_upload(spcdir_th);
    real* d_coscos = cuda_upload(coscos);
    real* d_sincos = cuda_upload(sincos);
    real* d_sinsin = cuda_upload(sinsin);
    real* d_ac2 = cuda_upload(ac2_sample);
    real* d_ac2_p0 = cuda_upload(ac2_p0_vec);
    int32_t* d_kgrpnt = cuda_upload(kgrpnt);
    real* d_dep = cuda_upload(dep2);
    std::vector<real> en_amp_vec(en_amp_ptr, en_amp_ptr + mcgrd);
    real* d_en_amp = cuda_upload(en_amp_vec);
    real* d_k_arr = cuda_upload(k_arr);
    real* d_cg_arr = cuda_upload(cg_arr);
    real* d_dp_arr = cuda_upload(difparam);
    int32_t* d_cross = cuda_upload(cross);
    real* d_xc = cuda_upload(xcgrid);
    real* d_yc = cuda_upload(ycgrid);
    real* d_xc_sph = cuda_upload(xc_sph);
    real* d_yc_sph = cuda_upload(yc_sph);
    real* d_rsxx = cuda_upload(rsxx_arr);
    real* d_rsxy = cuda_upload(rsxy_arr);
    real* d_rsyy = cuda_upload(rsyy_arr);
    swg::phys::Setup2DJcta* d_jcta = cuda_upload(jcta_arr);
    real* d_wfrcx = cuda_upload(wfrcx);
    real* d_wfrcy = cuda_upload(wfrcy);

    uint8_t* d_anybin = cuda_upload(anybin_df);
    real* d_cax = cuda_upload(cax_df);
    real* d_cay = cuda_upload(cay_df);
    real* d_obredf = cuda_upload(obredf_df);
    std::vector<real> zero_spec(static_cast<size_t>(mdc * msc), real(0.0f));
    real* d_reflso_s = cuda_upload(zero_spec);
    real* d_reflso_d = cuda_upload(zero_spec);
    real* d_reflso_f = cuda_upload(zero_spec);
    real* d_prdif = cuda_upload(prdif_buf);
    swg::phys::VegLayer* d_layers = cuda_upload(layers);
    real* d_kw_veg = cuda_upload(kw_veg);
    real* d_kw_deep = cuda_upload(kw_deep);
    std::vector<real> zero_msc(static_cast<size_t>(msc), real(0.0f));
    real* d_sveget = cuda_upload(zero_msc);

    CudaDiffracOut* d_dif_out = nullptr;
    CudaObstTrcfOut* d_obs_tr_out = nullptr;
    CudaObstReflOut* d_obs_rf_out = nullptr;
    CudaVegOut* d_veg_out = nullptr;
    CudaMudOut* d_mud_out = nullptr;
    CudaIceSetupOut* d_is_out = nullptr;
    CUDA_OK(cudaMalloc(&d_dif_out, sizeof(CudaDiffracOut)));
    CUDA_OK(cudaMalloc(&d_obs_tr_out, sizeof(CudaObstTrcfOut)));
    CUDA_OK(cudaMalloc(&d_obs_rf_out, sizeof(CudaObstReflOut)));
    CUDA_OK(cudaMalloc(&d_veg_out, sizeof(CudaVegOut)));
    CUDA_OK(cudaMalloc(&d_mud_out, sizeof(CudaMudOut)));
    CUDA_OK(cudaMalloc(&d_is_out, sizeof(CudaIceSetupOut)));

    kernel_diffrac<<<1, 1>>>(dp, dp_curv, mdc, msc, d_spcsig, d_ac2, d_kgrpnt, d_dep, d_en_amp, d_k_arr, d_cg_arr,
                             d_dp_arr, d_cross, d_xc_sph, d_yc_sph, cgo_p0, ecos[1], esin[1], coscos[1], sincos[1],
                             sinsin[1], cast1, cast3, cast4, cast5, cad_tmp, duxdx, duxdy, duydx, duydy, d_dif_out);
    kernel_obst_trcf<<<1, 1>>>(pi, sig_peak, d_obs_tr_out);
    kernel_obst_reflect<<<1, 1>>>(pi, mdc, msc, ddir, d_spcsig, d_spcdir, d_anybin, d_ac2, d_cax, d_cay, d_obredf,
                                  d_prdif, d_reflso_s, d_reflso_d, d_reflso_f, d_obs_rf_out);
    kernel_vegetation<<<1, 1>>>(pi, mdc, msc, ddir, frintf, d_layers, d_spcsig, d_kw_veg, d_kw_deep, d_ac2, d_sveget,
                                d_veg_out);
    kernel_mud_disp<<<1, 1>>>(d_spcsig, d_mud_out);
    kernel_ice_setup<<<1, 1>>>(pi, mdc, msc, ddir, frintf, k1_mid.cg, d_spcsig, d_spcsig_r19, d_coscos, d_sincos,
                               d_sinsin, d_ac2_p0, dep2[p0], d_kgrpnt, d_dep, d_xc, d_yc, d_rsxx, d_rsxy, d_rsyy,
                               d_jcta, d_wfrcx, d_wfrcy, d_is_out);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());

    CudaDiffracOut h_dif{};
    CudaObstTrcfOut h_obs_tr{};
    CudaObstReflOut h_obs_rf{};
    CudaVegOut h_veg{};
    CudaMudOut h_mud{};
    CudaIceSetupOut h_is{};
    CUDA_OK(cudaMemcpy(&h_dif, d_dif_out, sizeof(CudaDiffracOut), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&h_obs_tr, d_obs_tr_out, sizeof(CudaObstTrcfOut), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&h_obs_rf, d_obs_rf_out, sizeof(CudaObstReflOut), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&h_veg, d_veg_out, sizeof(CudaVegOut), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&h_mud, d_mud_out, sizeof(CudaMudOut), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&h_is, d_is_out, sizeof(CudaIceSetupOut), cudaMemcpyDeviceToHost));

    // ALL 52 CUDA checks are STRICT 0-ULP bit-identity (expect_bit_eq)!
    log.expect_bit_eq(h_dif.k, mk_df, "CUDA==CPU diffrac_point_moments k (0 ULP)", true);
    log.expect_bit_eq(h_dif.cg, mcg_df, "CUDA==CPU diffrac_point_moments cg (0 ULP)", true);
    log.expect_bit_eq(h_dif.en, men_df, "CUDA==CPU diffrac_point_moments en (0 ULP)", true);
    log.expect_bit_eq(h_dif.dp, difparam[p0], "CUDA==CPU diffrac_param_point dp (0 ULP)", true);
    log.expect_bit_eq(h_dif.dpx, difpardx[p0], "CUDA==CPU diffrac_grad_point dpx (0 ULP)", true);
    log.expect_bit_eq(h_dif.dpy, difpardy[p0], "CUDA==CPU diffrac_grad_point dpy (0 ULP)", true);
    log.expect_bit_eq(h_dif.dp_sph, dp_sph[p0], "CUDA==CPU diffrac_param_point OPTG=3 KSPHER=1 (0 ULP)", true);
    log.expect_bit_eq(h_dif.cax, cax_v, "CUDA==CPU diffrac_scale_cax_cay cax (0 ULP)", true);
    log.expect_bit_eq(h_dif.cay, cay_v, "CUDA==CPU diffrac_scale_cax_cay cay (0 ULP)", true);
    log.expect_bit_eq(h_dif.cad_nc, cad_nc, "CUDA==CPU diffrac_adapt_cad_nocurrent (0 ULP)", true);
    log.expect_bit_eq(h_dif.cas_cur, cas_cur, "CUDA==CPU diffrac_adapt_cad_cas_current cas (0 ULP)", true);
    log.expect_bit_eq(h_dif.cad_cur, cad_cur, "CUDA==CPU diffrac_adapt_cad_cas_current cad (0 ULP)", true);

    log.expect(h_obs_tr.tcross1 == 1 && h_obs_tr.tcross_vert == 1 && h_obs_tr.unstruct == 1,
               "CUDA==CPU obstacle geometry crossing");
    log.expect_bit_eq(h_obs_tr.tr_const, tr_const, "CUDA==CPU SWTRCF freeboard+const (0 ULP)", true);
    log.expect_bit_eq(h_obs_tr.tr_goda, tr_goda, "CUDA==CPU SWTRCF Goda (0 ULP)", true);
    log.expect_bit_eq(h_obs_tr.tr_dang0, tr_d0, "CUDA==CPU d'Angremond BVH=0 (0 ULP)", true);
    log.expect_bit_eq(h_obs_tr.tr_dang5, tr_d5, "CUDA==CPU d'Angremond BVH=5 (0 ULP)", true);
    log.expect_bit_eq(h_obs_tr.tr_dang10, tr_d10, "CUDA==CPU d'Angremond BVH=10 (0 ULP)", true);
    log.expect_bit_eq(h_obs_tr.tr_dang15, tr_d15, "CUDA==CPU d'Angremond BVH=15 (0 ULP)", true);
    log.expect_bit_eq(h_obs_tr.fxy2_cart, fxy2_cart, "CUDA==CPU STRSXY Cartesian (0 ULP)", true);
    log.expect_bit_eq(h_obs_tr.fxy2_sph, fxy2_sph, "CUDA==CPU STRSXY Spherical (0 ULP)", true);

    log.expect_bit_eq(h_obs_rf.refl_spec, reflso_spec[static_cast<size_t>(DirFast::off(5, 2, mdc, msc))],
                      "CUDA==CPU REFLECT specular (0 ULP)", true);
    log.expect_bit_eq(h_obs_rf.refl_diff, reflso_diff[static_cast<size_t>(DirFast::off(5, 2, mdc, msc))],
                      "CUDA==CPU REFLECT diffuse (0 ULP)", true);
    log.expect_bit_eq(h_obs_rf.refl_fd, reflso_fd[static_cast<size_t>(DirFast::off(5, 2, mdc, msc))],
                      "CUDA==CPU REFLECT LRFRD=1 (0 ULP)", true);
    log.expect(h_obs_rf.zero_len_cnt == 1, "CUDA==CPU REFLECT zero-length guard count == 1");

    log.expect_bit_eq(h_veg.kd10, vr_kd10.sveg_fac, "CUDA==CPU SVEG KD>10 (0 ULP)", true);
    log.expect_bit_eq(h_veg.sub, vr_sub.sveg_fac, "CUDA==CPU SVEG IVEG=1 submerged (0 ULP)", true);
    log.expect_bit_eq(h_veg.emer, vr_emer.sveg_fac, "CUDA==CPU SVEG IVEG=1 emergent (0 ULP)", true);
    log.expect_bit_eq(h_veg.part, vr_part.sveg_fac, "CUDA==CPU SVEG IVEG=1 partial (0 ULP)", true);
    log.expect_bit_eq(h_veg.jac0, sveget_noscr[0], "CUDA==CPU SVEG IVEG=2 bin 0 (0 ULP)", true);
    log.expect_bit_eq(h_veg.jac5, sveget_noscr[5], "CUDA==CPU SVEG IVEG=2 bin 5 (0 ULP)", true);
    log.expect_bit_eq(h_veg.jac_deep, sveget_deep[static_cast<size_t>(msc - 1)],
                      "CUDA==CPU SVEG IVEG=2 KD>=20 deep (0 ULP)", true);

    log.expect_bit_eq(h_mud.k1_k, k1_mid.k, "CUDA==CPU KSCIP1 k (0 ULP)", true);
    log.expect_bit_eq(h_mud.k1_cg, k1_mid.cg, "CUDA==CPU KSCIP1 cg (0 ULP)", true);
    log.expect_bit_eq(h_mud.k1_nd, k1_mid.nd, "CUDA==CPU KSCIP1 nd (0 ULP)", true);
    log.expect_bit_eq(h_mud.mud_k, mr.disp.k, "CUDA==CPU KSCIP2/NG kmud (0 ULP)", true);
    log.expect_bit_eq(h_mud.mud_cg, mr.disp.cg, "CUDA==CPU KSCIP2/NG cgmud (0 ULP)", true);
    log.expect_bit_eq(h_mud.mud_dmw, mr.dmw, "CUDA==CPU KSCIP2/NG dmw (0 ULP)", true);
    log.expect_bit_eq(h_mud.mud_smud, smud_val, "CUDA==CPU SMUD (0 ULP)", true);
    log.expect_bit_eq(h_mud.mud_hi_k, mr_hi.disp.k, "CUDA==CPU KSCIP2/NG hi-DTILDE k (0 ULP)", true);
    log.expect_bit_eq(h_mud.mud_hi_dmw, mr_hi.dmw, "CUDA==CPU KSCIP2/NG hi-DTILDE dmw (0 ULP)", true);

    for (int32_t is = 0; is < msc; ++is) {
      char msg[64];
      std::snprintf(msg, sizeof(msg), "CUDA==CPU SICE R19[%d] (0 ULP)", is);
      log.expect_bit_eq(h_is.ice_r19[is], ice_r19_all[static_cast<size_t>(is)], msg, true);
    }
    for (int32_t is = 0; is < msc_r19; ++is) {
      char msg[64];
      std::snprintf(msg, sizeof(msg), "CUDA==CPU SICE R19_31[%d] (0 ULP)", is);
      log.expect_bit_eq(h_is.ice_r19_31[is], ice_r19_31[static_cast<size_t>(is)], msg, true);
      std::snprintf(msg, sizeof(msg), "CUDA==CPU SICE R19_c5[%d] (0 ULP)", is);
      log.expect_bit_eq(h_is.ice_r19_c5[is], ice_r19_c5[static_cast<size_t>(is)], msg, true);
      std::snprintf(msg, sizeof(msg), "CUDA==CPU SICE R19_c6[%d] (0 ULP)", is);
      log.expect_bit_eq(h_is.ice_r19_c6[is], ice_r19_c6[static_cast<size_t>(is)], msg, true);
    }
    log.expect_bit_eq(h_is.ice_d15, ice_d15, "CUDA==CPU SICE D15 (0 ULP)", true);
    log.expect_bit_eq(h_is.ice_m18, ice_m18, "CUDA==CPU SICE M18 (0 ULP)", true);
    log.expect_bit_eq(h_is.ice_r21b, ice_r21b, "CUDA==CPU SICE R21B (0 ULP)", true);
    log.expect_bit_eq(h_is.set_rsxx, rsxx_arr[p0], "CUDA==CPU SETUPP RSXX (0 ULP)", true);
    log.expect_bit_eq(h_is.set_rsxy, rsxy_arr[p0], "CUDA==CPU SETUPP RSXY (0 ULP)", true);
    log.expect_bit_eq(h_is.set_rsyy, rsyy_arr[p0], "CUDA==CPU SETUPP RSYY (0 ULP)", true);
    log.expect_bit_eq(h_is.set_rsxx_1d, rsxx_1d[p0], "CUDA==CPU SETUPP 1D RSXX (0 ULP)", true);
    log.expect_bit_eq(h_is.set_wfrcx, wfrcx[p0], "CUDA==CPU SETUPP WFRCX (0 ULP)", true);
    log.expect_bit_eq(h_is.set_wfrcy, wfrcy[p0], "CUDA==CPU SETUPP WFRCY (0 ULP)", true);
    log.expect_bit_eq(h_is.set_rhs, rhs_probe, "CUDA==CPU SETUP2D RHS (0 ULP)", true);

    cudaFree(d_is_out);
    cudaFree(d_mud_out);
    cudaFree(d_veg_out);
    cudaFree(d_obs_rf_out);
    cudaFree(d_obs_tr_out);
    cudaFree(d_dif_out);
    cudaFree(d_sveget);
    cudaFree(d_kw_deep);
    cudaFree(d_kw_veg);
    cudaFree(d_layers);
    cudaFree(d_prdif);
    cudaFree(d_reflso_f);
    cudaFree(d_reflso_d);
    cudaFree(d_reflso_s);
    cudaFree(d_obredf);
    cudaFree(d_cay);
    cudaFree(d_cax);
    cudaFree(d_anybin);
    cudaFree(d_wfrcy);
    cudaFree(d_wfrcx);
    cudaFree(d_jcta);
    cudaFree(d_rsyy);
    cudaFree(d_rsxy);
    cudaFree(d_rsxx);
    cudaFree(d_yc_sph);
    cudaFree(d_xc_sph);
    cudaFree(d_yc);
    cudaFree(d_xc);
    cudaFree(d_cross);
    cudaFree(d_dp_arr);
    cudaFree(d_cg_arr);
    cudaFree(d_k_arr);
    cudaFree(d_en_amp);
    cudaFree(d_dep);
    cudaFree(d_kgrpnt);
    cudaFree(d_ac2_p0);
    cudaFree(d_ac2);
    cudaFree(d_sinsin);
    cudaFree(d_sincos);
    cudaFree(d_coscos);
    cudaFree(d_spcdir);
    cudaFree(d_spcsig_r19);
    cudaFree(d_spcsig);
  }
#endif

  // ==========================================================================
  // 6. Optional binary vector dump / strict 0-bit reference comparison
  // ==========================================================================
  if (!dump_path.empty()) {
    std::FILE* fp = std::fopen(dump_path.c_str(), "wb");
    if (fp == nullptr) {
      std::fprintf(stderr, "[ERROR] cannot open %s for writing\n", dump_path.c_str());
      return 2;
    }
    for (const auto& item : vec) {
      const float v = item.val;
      if (std::fwrite(&v, sizeof(float), 1u, fp) != 1u) {
        std::fclose(fp);
        return 2;
      }
    }
    std::fclose(fp);
    std::printf("[dump-vec] wrote %zu float32 entries to %s\n", vec.size(), dump_path.c_str());
  }

  if (!compare_path.empty()) {
    std::FILE* fp = std::fopen(compare_path.c_str(), "rb");
    if (fp == nullptr) {
      std::fprintf(stderr, "[ERROR] cannot open %s for reading\n", compare_path.c_str());
      return 2;
    }
    std::vector<float> ref_vals(vec.size(), 0.0f);
    const size_t nread = std::fread(ref_vals.data(), sizeof(float), vec.size(), fp);
    std::fclose(fp);
    if (nread != vec.size()) {
      std::fprintf(stderr, "[FAIL] compare-vec size mismatch: read %zu expected %zu\n", nread, vec.size());
      return 1;
    }
    int32_t bit_diffs = 0;
    for (size_t i = 0; i < vec.size(); ++i) {
      const uint32_t ua = f32_to_u32(vec[i].val);
      const uint32_t ub = f32_to_u32(ref_vals[i]);
      if (ua != ub) {
        ++bit_diffs;
        std::fprintf(stderr, "[DIFF] #%zu %s: got=%.9g (0x%08x) ref=%.9g (0x%08x) ulp=%u\n", i, vec[i].name.c_str(),
                     static_cast<double>(vec[i].val), ua, static_cast<double>(ref_vals[i]), ub,
                     ulp_dist(vec[i].val, ref_vals[i]));
      }
    }
    log.expect(bit_diffs == 0, "compare-vec bitwise parity == 0 bit diffs vs verbatim SWAN 41.51");
    std::printf("[compare-vec] entries=%zu bit_diffs=%d\n", vec.size(), bit_diffs);
  }

  const char* backend =
#if defined(__CUDACC__)
      "cuda+cpu";
#else
      "cpu";
#endif
  std::printf("[m4_special_phys] backend=%s passed=%d failed=%d vec_entries=%zu max_gpu_ulp=%u\n", backend, log.passed,
              log.failed, vec.size(), log.max_gpu_ulp);
  return log.failed == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::string dump_path;
  std::string compare_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dump-vec") == 0 && i + 1 < argc) {
      dump_path = argv[++i];
    } else if (std::strcmp(argv[i], "--compare-vec") == 0 && i + 1 < argc) {
      compare_path = argv[++i];
    } else {
      std::fprintf(stderr, "Usage: %s [--dump-vec <path>] [--compare-vec <path>]\n", argv[0]);
      return 2;
    }
  }
  return run_suite(dump_path, compare_path);
}
