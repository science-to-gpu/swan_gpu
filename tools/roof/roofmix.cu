// tools/roof/roofmix.cu — the oracle's per-bin operation mix of the transport slice, register only.
// Compiled twice (ROOF_MIX_NS = roofmix_strict with --fmad=false, roofmix_fma with --fmad=true).
//
// Body = the coefficient and right-hand-side build of one sector bin as SWAN writes it:
//   SWAN 41.51 swancom5.ftn:1072-1073 SPROXY   CAX = CGO*ECOS, CAY = CGO*ESIN (five stencil points)
//   SWAN 41.51 swancom5.ftn:2446-2535 SORDUP   XMU/YMU, FXY1, FXY2 with the two upwind points per axis
//   SWAN 41.51 swancom5.ftn:1551-1593 SPROSD   CAD = (CGO/CLOC1)*(ESIN*DCDX - ECOS*DCDY) at ID-1, ID, ID+1
//   SWAN 41.51 swancom5.ftn:3950-4038 STRSD    PCD1..3 by the sign of CAD, diagonal and off-diagonals
// (expression order as in lane m1a-transport src/point/tpoint.h phase 3). Every input that is a per-bin
// value in the real kernel is advanced by a loop-carried add, so the compiler cannot hoist a product.
// Operation count per body, counted from the code below (ROOF_MIX_OPS):
//   mul 46 = 10 (CAX/CAY) + 4 (XMU1,YMU1) + 8 (XMU2,YMU3,XMU6,YMU7) + 10 (FXY1,FXY2) + 1 (CA) + 9 (CAD x3) + 4 (PCD)
//   add 30 = 11 (input advance) + 2 + 4 + 4 (FXY1,FXY2) + 3 (CAD) + 2 (IMATDA) + 4 (accumulators)
//   cmp  5 = 1 (YMU1 > XMU1) + 4 (sign tests, typical path)
#include <cuda_runtime.h>

#include "roof_common.h"

namespace ROOF_MIX_NS {

struct MixOut {
  float v[ROOF_MIX_NOUT];
};

__host__ __device__ inline MixOut mix_body_loop(int tid, int iters, const float* k) {
  const float ec = k[0], es = k[1], ecm = k[2], esm = k[3], ecp = k[4], esp = k[5];
  const float rdx0 = k[6], rdy0 = k[7], rdx1 = k[8], rdy1 = k[9];
  const float rk = k[10], pn1 = k[11], pn2 = k[12], pnh = k[13];
  const float seed = 1.0f + static_cast<float>(tid & 1023) * (1.0f / 4096.0f);
  float cg1 = seed, cg2 = seed * 1.01f, cg3 = seed * 0.99f, cg6 = seed * 1.02f, cg7 = seed * 0.98f;
  float u2 = 0.5f * seed, u3 = 0.25f * seed, u6 = 0.125f * seed, u7 = 0.375f * seed;
  float cx = k[14], cy = k[15];
  float acc_ra = 0.0f, acc_da = 0.0f, acc_la = 0.0f, acc_ua = 0.0f;
  for (int i = 0; i < iters; ++i) {
    cg1 += k[16]; cg2 += k[17]; cg3 += k[18]; cg6 += k[19]; cg7 += k[20];
    u2 += k[21]; u3 += k[22]; u6 += k[23]; u7 += k[21];
    cx += k[22]; cy += k[23];
    const float cax1 = cg1 * ec, cay1 = cg1 * es, cax2 = cg2 * ec, cay2 = cg2 * es, cax3 = cg3 * ec, cay3 = cg3 * es;
    const float cax6 = cg6 * ec, cay6 = cg6 * es, cax7 = cg7 * ec, cay7 = cg7 * es;
    const float xmu1 = rdx0 * cax1 + rdy0 * cay1, ymu1 = rdx1 * cax1 + rdy1 * cay1;
    const float xmu2 = rdx0 * cax2 + rdy0 * cay2;
    const float ymu3 = rdx1 * cax3 + rdy1 * cay3;
    const float xmu6 = rdx0 * cax6 + rdy0 * cay6;
    const float ymu7 = rdx1 * cax7 + rdy1 * cay7;
    float fxy1, fxy2;
    if (ymu1 > xmu1) {
      fxy1 = 1.5f * xmu1 + 1.5f * ymu1;
      fxy2 = u2 * 2.0f * xmu2 - u6 * 0.5f * xmu6 + u3 * 2.0f * ymu3 - u7 * 0.5f * ymu7;
    } else {
      fxy1 = 1.5f * ymu1 + 1.5f * xmu1;
      fxy2 = u3 * 2.0f * ymu3 - u7 * 0.5f * ymu7 + u2 * 2.0f * xmu2 - u6 * 0.5f * xmu6;
    }
    const float ca = cg1 * rk;
    const float c2 = ca * (es * cx - ec * cy);
    const float c1 = ca * (esm * cx - ecm * cy);
    const float c3 = ca * (esp * cx - ecp * cy);
    float pcd1, pcd2, pcd2b, pcd3;
    if (c1 > 1.e-8f && c2 > 1.e-8f) {
      pcd1 = pn2 * c1;
      pcd2 = pn1 * c2;
    } else if (c1 < -1.e-8f && c2 < -1.e-8f) {
      pcd1 = pn1 * c1;
      pcd2 = pn2 * c2;
    } else {
      pcd1 = pnh * c1;
      pcd2 = pnh * c2;
    }
    if (c2 > 1.e-8f && c3 > 1.e-8f) {
      pcd2b = pn2 * c2;
      pcd3 = pn1 * c3;
    } else if (c2 < -1.e-8f && c3 < -1.e-8f) {
      pcd2b = pn1 * c2;
      pcd3 = pn2 * c3;
    } else {
      pcd2b = pnh * c2;
      pcd3 = pnh * c3;
    }
    const float imatda = fxy1 - pcd2 + pcd2b;
    acc_ra += fxy2;
    acc_da += imatda;
    acc_la -= pcd1;
    acc_ua += pcd3;
  }
  MixOut o;
  o.v[0] = acc_ra;
  o.v[1] = acc_da;
  o.v[2] = acc_la;
  o.v[3] = acc_ua;
  return o;
}

struct MixConsts {
  float k[ROOF_MIX_NCONST];
};

__global__ void k_mix(float* out, int iters, MixConsts c) {
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const MixOut o = mix_body_loop(tid, iters, c.k);
  for (int j = 0; j < ROOF_MIX_NOUT; ++j) out[ROOF_MIX_NOUT * tid + j] = o.v[j];
}

void launch(float* out, int iters, const float* consts, int grid, int block) {
  MixConsts c;
  for (int i = 0; i < ROOF_MIX_NCONST; ++i) c.k[i] = consts[i];
  k_mix<<<static_cast<unsigned>(grid), static_cast<unsigned>(block)>>>(out, iters, c);
}

void host(int tid, int iters, const float* consts, float* out4) {
  const MixOut o = mix_body_loop(tid, iters, consts);
  for (int j = 0; j < ROOF_MIX_NOUT; ++j) out4[j] = o.v[j];
}

}  // namespace ROOF_MIX_NS
