// Lane m4-curv-currents-prep: single-source CUDA compile proof of src/phys/curvilinear.h + src/phys/currents.h.
// COMPILE ONLY (never launched by run_m4_full.sh): every SWG_FN of both headers is instantiated in device code so that
//   nvcc -arch=sm_$SWG_CUDA_ARCH --fmad=false -Werror all-warnings -Xptxas=-warn-spills,-warn-lmem-usage,-Werror
// proves the device subset (no double, no allocation, no host-only call) with 0 warnings and 0 spills.
#include "phys/currents.h"
#include "phys/curvilinear.h"

namespace {
using swg::real;
using namespace swg::phys;

struct SmokeIn {
  real x[3], y[3];
  real coslat1, lendeg;
  real cgo, ecos, esin, ux, uy;
  real dloc[5], uxs[5], uys[5], kw[5];
  real spcsig, vlsinh, coscos, sincos, sinsin, cttmp;
  real alpha, frintf;
  real spc3[3];
};

__global__ void m4_smoke_kernel(const SmokeIn* __restrict__ in, real* __restrict__ out, int32_t* __restrict__ iout) {
  const SmokeIn& a = *in;
  int32_t ixc[7], iyc[7];
  curv_stencil(static_cast<int32_t>(threadIdx.x) + 2, 3, -1, 1, ixc, iyc);
  CurvMetric m = curv_swgeom(a.x[0], a.y[0], a.x[1], a.y[1], a.x[2], a.y[2]);
  curv_sph_scale(a.coslat1, a.lendeg, m);
  const real cax = curr_cax(a.cgo, a.ecos, a.ux);
  const real cay = curr_cay(a.cgo, a.esin, a.uy);
  const CurrSprosdPoint p = curr_sprosd_point(m, a.dloc, a.uxs, a.uys, true);
  const CurrSprosdFreq f = curr_sprosd_freq(m, a.spcsig, a.kw, a.cgo, a.vlsinh);
  const real tmp = curr_cad_tmp(f, a.ecos, a.esin);
  real cas = curr_cas(p, f, a.coscos, a.sincos, a.sinsin);
  cas = curr_cas_cfl(cas, a.alpha, a.frintf, a.spcsig, m, cax, cay) + curr_cas_nocur(p, f);
  real cad = curr_cad(p, tmp, a.coscos, a.sincos, a.sinsin);
  cad = curr_dspher(cad, cax, cay, a.ecos, a.esin, a.cttmp);
  real l5 = real(0), da = real(1), u6 = real(0), ra = real(0);
  CurrSsiIn s{};
  real ds, s1, s3;
  curr_strssi_ds(1, 3, a.spc3, &ds, &s1, &s3);
  s.c1 = cas;
  s.c2 = cad;
  s.c3 = cax;
  s.bin1 = curv_in_sweep(cax, cay, m);
  s.bin3 = curr_anybin(a.cgo, a.ecos, a.esin, a.ux, a.uy, m);
  s.ds = ds;
  s.s1 = s1;
  s.s3 = s3;
  s.pnums7 = real(0.5);
  curr_strssi(s, CurrSsiRow{&l5, &da, &u6, &ra, nullptr, nullptr});
  int32_t lo = ixc[0], hi = iyc[6];
  const int32_t tot = curr_widen_dirs(&lo, &hi);
  out[threadIdx.x] = l5 + da + u6 + ra + curv_caxmid(cax, cay, m) + curv_caymid(cax, cay, m) + curv_ddx(m, a.x[0], a.x[1], a.x[2], cad) +
                     curv_ddy(m, a.y[0], a.y[1], a.y[2], cas) + curv_cfl_weight(m, cax, cay) +
                     curr_sbot_collins(a.alpha, a.frintf, a.ux, a.uy, a.ecos, a.esin, a.cttmp);
  iout[threadIdx.x] = tot + curr_isstop(hi, lo) + (curv_is_rotated(m) ? 1 : 0);
}
}  // namespace

// host entry so the TU links as an object; never called by the lane scripts
void m4_smoke_launch(const void* in, void* out, void* iout) {
  m4_smoke_kernel<<<1, 32>>>(static_cast<const SmokeIn*>(in), static_cast<real*>(out), static_cast<int32_t*>(iout));
}
