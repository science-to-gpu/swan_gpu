// Phase-decoupled refraction-diffraction (IDIFFR = 1, Holthuijsen et al. 2003), single-source point/grid code.
// Provenance:
//   SWAN 41.51 ocpmix.ftn:2070-2078      EQREAL  floating-point equality test (EPSILON/TINY)
//   SWAN 41.51 swanser.ftn:694-725       KSCIP1  dispersion relation (k, Cg) for DIFPAR
//   SWAN 41.51 swancom5.ftn:5634-5681    DIFPAR  total energy EN, mean k, mean Cg (with exact tail quirk)
//   SWAN 41.51 swancom5.ftn:5685-5775    DIFPAR  PDIFFR(2) smoothing passes & amplitude SQRT(MAX(EN,0))
//   SWAN 41.51 swancom5.ftn:5780-5894    DIFPAR  X/Y Laplacian flux gather & DIFPARAM = SQRT(1 + delta)
//   SWAN 41.51 swancom5.ftn:5899-5976    DIFPAR  central DIFPARDX/DIFPARDY & OPTG=1 ALPC grid rotation
//   SWAN 41.51 swancom5.ftn:1079-1086    SPROXY  diffraction scaling of CAX, CAY when PDIFFR(3) /= 0
//   SWAN 41.51 swancom5.ftn:1607-1638    SPROSD  diffraction adaptation of CAD and CAS (ICUR=0 and ICUR=1)
//
// Operation order matches serial SWAN 41.51 verbatim (left-to-right, no FMA contraction, zero atomics via
// exact-order gather of the 4 incident edges at each computational grid point).
// Transcendentals use bit-exact glibc 2.44 single-source implementations: swg::batch::bathy_sinhf for SINH
// and glibc 2.44 __cosf_fma (reusing swg::math::strict::tables) for COS; internal FP64 in those math wrappers
// is the math library's own precision (as in src/math/strict.h and src/batch/batch_bathy.h).
// Single-source device subset (swg-kernels): raw pointers & PODs only, zero STL/alloc/globals.
#pragma once
#include <cstdint>

#include "batch/batch_bathy.h"
#include "core/fn.h"
#include "core/policy.h"
#include "math/bits.h"
#include "math/strict.h"

namespace swg {
namespace phys {

namespace diffrac_detail {

SWG_FN real fabs_r(real x) {
  return math::detail::u32_to_f32(math::detail::f32_to_u32(x) & 0x7fffffffu);
}

// Bit-exact glibc 2.44 __cosf_fma (Arm Optimized Routines s_cosf.c, verified at /lib64/libm.so.6+0x10a3b0).
// Reuses swg::math::strict::tables::{inv_pio4, sinf_qsign}; 0 ULP CPU == CUDA == glibc 2.44.
SWG_FN real cos_r(real x) {
  using namespace swg::math::detail;
  const uint32_t ux = f32_to_u32(x);
  const uint32_t abstop = (ux >> 20) & 0x7ffu;

  if (abstop <= 0x3f3u) {
    if (abstop <= 0x397u) return real(1.0f);
    const double xd = static_cast<double>(x);
    const double x2 = mul_d(xd, xd);
    const double c0 = u64_to_f64(0x3ff0000000000000ULL);
    const double c1 = u64_to_f64(0xbfdffffffd0c621cULL);
    const double c2 = u64_to_f64(0x3fa55553e1068f19ULL);
    const double c3 = u64_to_f64(0xbf56c087e89a359dULL);
    const double c4 = u64_to_f64(0x3ef99343027bf8c3ULL);
    const double x4 = mul_d(x2, x2);
    const double x6 = mul_d(x4, x2);
    const double t0 = fma_d(c4, x2, c3);
    const double p0 = fma_d(c1, x2, c0);
    const double p1 = fma_d(c2, x4, p0);
    return d2f_rn(fma_d(t0, x6, p1));
  }

  double y = 0.0;
  uint32_t q = 0;
  uint32_t odd = 0;
  if (abstop <= 0x42eu) {
    const double xd = static_cast<double>(x);
    const double inv_pio2_24 = u64_to_f64(0x41645f306dc9c883ULL);
    const double pio2 = u64_to_f64(0x3ff921fb54442d18ULL);
    int32_t n = static_cast<int32_t>(mul_d(inv_pio2_24, xd));
    n = (n + 0x800000) >> 24;
    y = fma_d(-static_cast<double>(n), pio2, xd);
    q = static_cast<uint32_t>(n);
    odd = q & 1u;
  } else {
    if (abstop > 0x7f7u) return x86_invalid_nan_f(ux);
    const uint32_t shift = (ux >> 23) & 7u;
    const uint32_t mant = ((ux & 0x7fffffu) | 0x800000u) << shift;
    const uint32_t idx = (ux >> 26) & 15u;
    const uint32_t sgn = ux >> 31;
    const uint64_t r8 = static_cast<uint64_t>(mant);
    const uint64_t lo = static_cast<uint64_t>(math::strict::tables::inv_pio4(idx + 8u)) * r8;
    const uint32_t hi = math::strict::tables::inv_pio4(idx) * mant;
    const uint64_t mid = static_cast<uint64_t>(math::strict::tables::inv_pio4(idx + 4u)) * r8;
    const uint64_t prod = ((lo >> 32) | (static_cast<uint64_t>(hi) << 32)) + mid;
    const uint64_t r_round = prod + 0x2000000000000000ULL;
    const uint32_t n = static_cast<uint32_t>(r_round >> 62);
    const int64_t rem = static_cast<int64_t>(prod - (r_round & 0xc000000000000000ULL));
    y = mul_d(static_cast<double>(rem), u64_to_f64(0x3c1921fb54442d18ULL));
    q = n + sgn;
    odd = n & 1u;
  }

  const double y2 = mul_d(y, y);
  if (odd != 0u) {
    const double sy = mul_d(u64_to_f64(math::strict::tables::sinf_qsign(q & 3u)), y);
    const double s0 = u64_to_f64(0xbfc555545995a603ULL);
    const double s1 = u64_to_f64(0x3f81107605230bc4ULL);
    const double s2 = u64_to_f64(0xbf2994eb3774cf24ULL);
    const double t = fma_d(s2, y2, s1);
    const double y3 = mul_d(sy, y2);
    const double y5 = mul_d(y3, y2);
    const double r0 = fma_d(s0, y3, sy);
    return d2f_rn(fma_d(t, y5, r0));
  }
  const uint64_t flip = (q & 2u) ? 0x8000000000000000ULL : 0ULL;
  const double c0 = u64_to_f64(0x3ff0000000000000ULL ^ flip);
  const double c1 = u64_to_f64(0xbfdffffffd0c621cULL ^ flip);
  const double c2 = u64_to_f64(0x3fa55553e1068f19ULL ^ flip);
  const double c3 = u64_to_f64(0xbf56c087e89a359dULL ^ flip);
  const double c4 = u64_to_f64(0x3ef99343027bf8c3ULL ^ flip);
  const double y4 = mul_d(y2, y2);
  const double y6 = mul_d(y4, y2);
  const double t0 = fma_d(c4, y2, c3);
  const double p0 = fma_d(c1, y2, c0);
  const double p1 = fma_d(c2, y4, p0);
  return d2f_rn(fma_d(t0, y6, p1));
}

// Correctly rounded sinhf matching glibc 2.44 (0 ULP CPU == CUDA via swg::batch::bathy_sinhf).
SWG_FN real sinh_r(real x) {
  const uint32_t ux = math::detail::f32_to_u32(x);
  const uint32_t ax = ux & 0x7fffffffu;
  if (ax > 0x7f800000u) return math::detail::u32_to_f32(math::detail::quiet_nan_u32(ux));
  if (ax > 0x42b2d4fcu) return math::detail::u32_to_f32((ux & 0x80000000u) | 0x7f800000u);  // |x| > 89.415985 -> +-Inf
  return swg::batch::bathy_sinhf(x);
}

// SWAN 41.51 ocpmix.ftn:2070-2078 EQREAL (Fortran REAL*4: EPSILON(1.)=2^-23, TINY(1.)=2^-126).
SWG_FN bool eqreal(real real1, real real2) {
  const real eps_mach = math::detail::u32_to_f32(0x34000000u);  // 2^-23 = EPSILON(1.0f)
  const real tiny_val = math::detail::u32_to_f32(0x00800000u);  // 2^-126 = TINY(1.0f)
  const real diff = fabs_r(real1 - real2);
  real eps = eps_mach * diff;
  if (eps == real(0.0f)) eps = tiny_val;
  if (diff > tiny_val) {
    return diff < eps;
  }
  return true;
}

// SWAN 41.51 swanser.ftn:694-725 KSCIP1 (one frequency bin; K and CG outputs for DIFPAR).
SWG_FN void kscip1_kcg(real sig, real d, real grav, real rootdg, real wgd, real& k_out, real& cg_out) {
  const real snd = sig * rootdg;
  if (snd >= real(2.5f)) {
    k_out = sig * sig / grav;
    cg_out = real(0.5f) * grav / sig;
  } else if (snd < real(1.0e-6f)) {
    k_out = snd / d;
    cg_out = wgd;
  } else {
    const real snd2 = snd * snd;
    const real snd2_2 = snd2 * snd2;
    const real snd2_3 = snd2_2 * snd2;
    const real snd2_4 = snd2_2 * snd2_2;
    const real poly = real(1.0f) + real(0.666f) * snd2 + real(0.445f) * snd2_2 - real(0.105f) * snd2_3 + real(0.272f) * snd2_4;
    const real c = sqrt_r(grav * d / (snd2 + real(1.0f) / poly));
    const real k = sig / c;
    const real knd = k * d;
    const real fac1 = real(2.0f) * knd / sinh_r(real(2.0f) * knd);
    const real n = real(0.5f) * (real(1.0f) + fac1);
    k_out = k;
    cg_out = n * c;
  }
}

}  // namespace diffrac_detail

// Parameters controlling DIFPAR, SPROXY and SPROSD (swanpre1.ftn:2118-2124, swancom5.ftn:5616-5976).
struct DiffracParams {
  int32_t idiffr = 0;            // IDIFFR: 0 = off, 1 = Holthuijsen (2003)
  real smpar = real(0.0f);       // PDIFFR(1): smoothing parameter
  real smnum = real(0.0f);       // PDIFFR(2): number of smoothing passes (INT(smnum))
  real cgmod = real(1.0f);       // PDIFFR(3): /= 0 enables CAX/CAY scaling in SPROXY
  int32_t optg = 1;              // OPTG: 1 = regular rectilinear, 3 = curvilinear
  int32_t kspher = 0;            // KSPHER: > 0 spherical coordinates
  int32_t numobs = 0;            // NUMOBS: > 0 consult CROSS(1:2, ind)
  real dx = real(0.0f);          // DX (regular grid spacing along computational x)
  real dy = real(0.0f);          // DY (regular grid spacing along computational y)
  real cospc = real(1.0f);       // COSPC = COS(ALPC) (OPTG=1 rotation)
  real sinpc = real(0.0f);       // SINPC = SIN(ALPC) (OPTG=1 rotation)
  real depmin = real(0.05f);     // DEPMIN
  real grav = real(9.81f);       // GRAV
  real degrad = real(0.0f);      // DEGRAD = PI / 180
  real lendeg = real(0.0f);      // LENDEG = REARTH * PI / 180
  real yoffs = real(0.0f);       // YOFFS
  real ddir = real(0.0f);        // DDIR
  real frintf = real(0.0f);      // FRINTF
  real frinth = real(0.0f);      // FRINTH
  real pwtail1 = real(4.0f);     // PWTAIL(1)
};

// Read-only view of the computational structured grid (column-major (ix, iy) -> iy * mxc + ix).
// kgrpnt stores 1-based SWAN KGRPNT (1 = permanently dry sentinel, 2..mcgrd = active points).
// Compressed 1D arrays (dep2, en, k, cg, difparam, ...) are 0-based [0..mcgrd-1] indexed by (kgrpnt - 1).
// cross (when numobs > 0) stores Fortran CROSS(1:2, 1:mcgrd) at cross[(ind - 1) * 2 + (link - 1)].
struct DiffracGrid {
  int32_t mxc = 0;
  int32_t myc = 0;
  int32_t mcgrd = 0;
  const int32_t* kgrpnt = nullptr;
  const real* dep2 = nullptr;
  const real* xcgrid = nullptr;  // required when optg == 3
  const real* ycgrid = nullptr;  // required when optg == 3 or kspher > 0
  const int32_t* cross = nullptr;
};

namespace diffrac_detail {

SWG_FN int32_t grid_off(int32_t ix, int32_t iy, int32_t mxc) { return iy * mxc + ix; }

SWG_FN bool no_obstacle_link(int32_t numobs, const int32_t* cross, int32_t link0, int32_t ind_1based) {
  if (numobs == 0 || cross == nullptr) return true;
  return cross[(ind_1based - 1) * 2 + link0] == 0;
}

// Compute X-connection flux TMP and denominator EAD between (ix, iy) [ind] and (ix-1, iy) [indl].
// SWAN 41.51 swancom5.ftn:5786-5829 DIFPAR (serial domain: LMYF=LMYL=.TRUE.).
SWG_FN bool x_edge_contrib(const DiffracParams& p, const DiffracGrid& g, int32_t ix, int32_t iy, const real* en_amp,
                           const real* k_arr, const real* cg_arr, real& tmp_out, real& ead_out) {
  const int32_t ind = g.kgrpnt[grid_off(ix, iy, g.mxc)];
  const int32_t indl = g.kgrpnt[grid_off(ix - 1, iy, g.mxc)];
  if (!no_obstacle_link(p.numobs, g.cross, 0, ind)) return false;
  if (!(g.dep2[ind - 1] > p.depmin && g.dep2[indl - 1] > p.depmin)) return false;

  real dxloc = real(0.0f);
  real dyloc = real(0.0f);
  if (p.optg == 1) {
    dxloc = p.dx;
    dyloc = p.dy;
  } else if (p.optg == 3) {
    dxloc = g.xcgrid[grid_off(ix, iy, g.mxc)] - g.xcgrid[grid_off(ix - 1, iy, g.mxc)];
    if (iy == 0) {
      dyloc = g.ycgrid[grid_off(ix, iy + 1, g.mxc)] - g.ycgrid[grid_off(ix, iy, g.mxc)];
    } else if (iy == g.myc - 1) {
      dyloc = g.ycgrid[grid_off(ix, iy, g.mxc)] - g.ycgrid[grid_off(ix, iy - 1, g.mxc)];
    } else {
      dyloc = real(0.5f) * (g.ycgrid[grid_off(ix, iy + 1, g.mxc)] - g.ycgrid[grid_off(ix, iy - 1, g.mxc)]);
    }
  }
  if (p.kspher > 0) {
    const real cslat = cos_r(p.degrad * (p.yoffs + g.ycgrid[grid_off(ix, iy, g.mxc)]));
    dxloc = dxloc * p.lendeg * cslat;
    dyloc = dyloc * p.lendeg;
  }
  dxloc = fabs_r(dxloc);
  dyloc = fabs_r(dyloc);
  if (eqreal(dxloc, real(0.0f))) dxloc = real(0.01f);
  if (eqreal(dyloc, real(0.0f))) dyloc = real(0.01f);

  const int32_t c0 = ind - 1;
  const int32_t l0 = indl - 1;
  tmp_out = real(0.5f) * (cg_arr[l0] / k_arr[l0] + cg_arr[c0] / k_arr[c0]) * dyloc * (en_amp[c0] - en_amp[l0]) / dxloc;
  ead_out = dxloc * dyloc * en_amp[c0] * cg_arr[c0] * k_arr[c0];
  return true;
}

// Compute Y-connection flux TMP and denominator EAD between (ix, iy) [ind] and (ix, iy-1) [indb].
// SWAN 41.51 swancom5.ftn:5834-5877 DIFPAR (serial domain: LMXF=LMXL=.TRUE.).
SWG_FN bool y_edge_contrib(const DiffracParams& p, const DiffracGrid& g, int32_t ix, int32_t iy, const real* en_amp,
                           const real* k_arr, const real* cg_arr, real& tmp_out, real& ead_out) {
  const int32_t ind = g.kgrpnt[grid_off(ix, iy, g.mxc)];
  const int32_t indb = g.kgrpnt[grid_off(ix, iy - 1, g.mxc)];
  if (!no_obstacle_link(p.numobs, g.cross, 1, ind)) return false;
  if (!(g.dep2[ind - 1] > p.depmin && g.dep2[indb - 1] > p.depmin)) return false;

  real dxloc = real(0.0f);
  real dyloc = real(0.0f);
  if (p.optg == 1) {
    dxloc = p.dx;
    dyloc = p.dy;
  } else if (p.optg == 3) {
    dyloc = g.ycgrid[grid_off(ix, iy, g.mxc)] - g.ycgrid[grid_off(ix, iy - 1, g.mxc)];
    if (ix == 0) {
      dxloc = g.xcgrid[grid_off(ix + 1, iy, g.mxc)] - g.xcgrid[grid_off(ix, iy, g.mxc)];
    } else if (ix == g.mxc - 1) {
      dxloc = g.xcgrid[grid_off(ix, iy, g.mxc)] - g.xcgrid[grid_off(ix - 1, iy, g.mxc)];
    } else {
      dxloc = real(0.5f) * (g.xcgrid[grid_off(ix + 1, iy, g.mxc)] - g.xcgrid[grid_off(ix - 1, iy, g.mxc)]);
    }
  }
  if (p.kspher > 0) {
    const real cslat = cos_r(p.degrad * (p.yoffs + g.ycgrid[grid_off(ix, iy, g.mxc)]));
    dxloc = dxloc * p.lendeg * cslat;
    dyloc = dyloc * p.lendeg;
  }
  dxloc = fabs_r(dxloc);
  dyloc = fabs_r(dyloc);
  if (eqreal(dxloc, real(0.0f))) dxloc = real(0.01f);
  if (eqreal(dyloc, real(0.0f))) dyloc = real(0.01f);

  const int32_t c0 = ind - 1;
  const int32_t b0 = indb - 1;
  tmp_out = real(0.5f) * (cg_arr[b0] / k_arr[b0] + cg_arr[c0] / k_arr[c0]) * dxloc * (en_amp[c0] - en_amp[b0]) / dyloc;
  ead_out = dxloc * dyloc * en_amp[c0] * cg_arr[c0] * k_arr[c0];
  return true;
}

}  // namespace diffrac_detail

// Stage 1: Compute per-point total energy EN, mean wave number K, and mean group velocity CG.
// SWAN 41.51 swancom5.ftn:5641-5681 DIFPAR.
template <class LayoutPolicy = DirFast>
SWG_FN void diffrac_point_moments(const DiffracParams& p, int32_t mdc, int32_t msc, const real* spcsig, const real* ac2_pt,
                                  real dep, real& k_out, real& cg_out, real& en_out) {
  if (!(dep >= p.depmin)) {
    k_out = real(10.0f);
    cg_out = real(0.0f);
    en_out = real(0.0f);
    return;
  }
  const real rootdg = sqrt_r(dep / p.grav);
  const real wgd = rootdg * p.grav;
  real etot = real(0.0f);
  real ektotl = real(0.0f);
  real ecgtot = real(0.0f);
  real ead = real(0.0f);

  for (int32_t is = 0; is < msc; ++is) {
    real kloc = real(0.0f);
    real cgloc = real(0.0f);
    diffrac_detail::kscip1_kcg(spcsig[is], dep, p.grav, rootdg, wgd, kloc, cgloc);
    real ac_sum = real(0.0f);
    for (int32_t id = 0; id < mdc; ++id) {
      ac_sum = ac_sum + ac2_pt[LayoutPolicy::off(id, is, mdc, msc)];
    }
    const real sig = spcsig[is];
    ead = ac_sum * p.ddir * (sig * sig);
    etot = etot + ead;
    ektotl = ektotl + kloc * ead;
    ecgtot = ecgtot + cgloc * ead;
  }
  etot = p.frintf * etot;
  ektotl = p.frintf * ektotl;
  ecgtot = p.frintf * ecgtot;

  if (msc > 3) {
    real pptail = p.pwtail1 - real(1.0f);
    const real cetail = real(1.0f) / (pptail * (real(1.0f) + pptail * (p.frinth - real(1.0f))));
    pptail = p.pwtail1 - real(1.0f) - real(2.0f);
    const real cktail = real(1.0f) / (pptail * (real(1.0f) + pptail * (p.frinth - real(1.0f))));
    etot = etot + cetail * ead;
    ektotl = ektotl + cktail * ead;
    ecgtot = ecgtot + cktail * ead;
  }

  if (etot <= real(0.0f)) {
    k_out = real(10.0f);
    cg_out = real(0.0f);
    en_out = real(0.0f);
  } else {
    k_out = ektotl / etot;
    cg_out = ecgtot / etot;
    en_out = etot > real(1.0e-8f) ? etot : real(1.0e-8f);
  }
}

// Stage 2: One smoothing pass on EN for cell (ix, iy) (0-based), reading frozen en_in and writing en_out.
// SWAN 41.51 swancom5.ftn:5696-5768 DIFPAR (serial domain: LMXF=LMXL=LMYF=LMYL=.TRUE.).
SWG_FN void diffrac_smooth_point(const DiffracParams& p, const DiffracGrid& g, int32_t ix, int32_t iy, const real* en_in,
                                 real* en_out) {
  const int32_t ind = g.kgrpnt[diffrac_detail::grid_off(ix, iy, g.mxc)];
  if (ind <= 1) return;

  const int32_t ixxl = ix > 0 ? ix - 1 : 0;
  const int32_t ixxr = ix + 1 < g.mxc ? ix + 1 : g.mxc - 1;
  const int32_t iyyb = iy > 0 ? iy - 1 : 0;
  const int32_t iyyt = iy + 1 < g.myc ? iy + 1 : g.myc - 1;

  const int32_t indl = g.kgrpnt[diffrac_detail::grid_off(ixxl, iy, g.mxc)];
  const int32_t indr = g.kgrpnt[diffrac_detail::grid_off(ixxr, iy, g.mxc)];
  const int32_t indb = g.kgrpnt[diffrac_detail::grid_off(ix, iyyb, g.mxc)];
  const int32_t indt = g.kgrpnt[diffrac_detail::grid_off(ix, iyyt, g.mxc)];

  const real tmp = p.smpar;
  const real en_c = en_in[ind - 1];
  const real dep_c = g.dep2[ind - 1];
  real val = en_c;

  // Left neighbor (5710-5724)
  if (diffrac_detail::no_obstacle_link(p.numobs, g.cross, 0, ind) && dep_c > p.depmin &&
      g.dep2[indl - 1] > p.depmin && ix != 0 && iy != 0) {
    val = en_c - tmp * (en_c - en_in[indl - 1]);
  }
  // Right neighbor (5725-5738)
  if (diffrac_detail::no_obstacle_link(p.numobs, g.cross, 0, indr) && dep_c > p.depmin &&
      g.dep2[indr - 1] > p.depmin && ix != g.mxc - 1 && iy != 0) {
    val = val - tmp * (en_c - en_in[indr - 1]);
  }
  // Bottom neighbor (5739-5752)
  if (diffrac_detail::no_obstacle_link(p.numobs, g.cross, 1, ind) && dep_c > p.depmin &&
      g.dep2[indb - 1] > p.depmin && iy != 0 && ix != 0) {
    val = val - tmp * (en_c - en_in[indb - 1]);
  }
  // Top neighbor (5753-5766)
  if (diffrac_detail::no_obstacle_link(p.numobs, g.cross, 1, indt) && dep_c > p.depmin &&
      g.dep2[indt - 1] > p.depmin && iy != g.myc - 1 && ix != 0) {
    val = val - tmp * (en_c - en_in[indt - 1]);
  }

  en_out[ind - 1] = val;
}

// Stage 3: Transform energy density EN into wave amplitude SQRT(MAX(EN, 0.)).
// SWAN 41.51 swancom5.ftn:5775 DIFPAR.
SWG_FN real diffrac_amplitude_point(real en_val) { return sqrt_r(en_val > real(0.0f) ? en_val : real(0.0f)); }

// Stage 4: Gather Laplacian LAPE, DENOM, and diffraction parameter DIFPARAM = SQRT(1 + delta) at cell (ix, iy).
// SWAN 41.51 swancom5.ftn:5780-5894 DIFPAR.
SWG_FN void diffrac_param_point(const DiffracParams& p, const DiffracGrid& g, int32_t ix, int32_t iy, const real* en_amp,
                                const real* k_arr, const real* cg_arr, real& lape_out, real& denom_out,
                                real& difparam_out) {
  const int32_t ind = g.kgrpnt[diffrac_detail::grid_off(ix, iy, g.mxc)];
  if (ind <= 1) {
    lape_out = real(0.0f);
    denom_out = real(0.0f);
    difparam_out = real(1.0f);
    return;
  }

  real lape = real(0.0f);
  real denom = real(0.0f);
  real tmp = real(0.0f);
  real ead = real(0.0f);

  if (ix > 0 && diffrac_detail::x_edge_contrib(p, g, ix, iy, en_amp, k_arr, cg_arr, tmp, ead)) {
    lape = lape - tmp;
    denom = denom + ead;
  }
  if (ix + 1 < g.mxc && diffrac_detail::x_edge_contrib(p, g, ix + 1, iy, en_amp, k_arr, cg_arr, tmp, ead)) {
    lape = lape + tmp;
  }
  if (iy > 0 && diffrac_detail::y_edge_contrib(p, g, ix, iy, en_amp, k_arr, cg_arr, tmp, ead)) {
    lape = lape - tmp;
    denom = denom + ead;
  }
  if (iy + 1 < g.myc && diffrac_detail::y_edge_contrib(p, g, ix, iy + 1, en_amp, k_arr, cg_arr, tmp, ead)) {
    lape = lape + tmp;
  }

  real delta = real(0.0f);
  if (denom > real(0.0f)) {
    delta = real(2.0f) * lape / denom;
  }
  real dp = real(0.0f);
  if (delta < real(-1.0f)) {
    dp = real(0.0f);
  } else {
    dp = sqrt_r(real(1.0f) + delta);
  }

  lape_out = lape;
  denom_out = denom;
  difparam_out = dp;
}

// Stage 5: Compute spatial derivatives DIFPARDX, DIFPARDY at cell (ix, iy), including OPTG=1 grid rotation.
// SWAN 41.51 swancom5.ftn:5899-5976 DIFPAR.
SWG_FN void diffrac_grad_point(const DiffracParams& p, const DiffracGrid& g, int32_t ix, int32_t iy, const real* difparam,
                               real& difpardx_out, real& difpardy_out) {
  const int32_t ind = g.kgrpnt[diffrac_detail::grid_off(ix, iy, g.mxc)];
  if (ind <= 1) {
    difpardx_out = real(0.0f);
    difpardy_out = real(0.0f);
    return;
  }

  real dpx = real(0.0f);
  real dpy = real(0.0f);
  const real dep_c = g.dep2[ind - 1];

  if (ix >= 1 && ix <= g.mxc - 2) {
    const int32_t indl = g.kgrpnt[diffrac_detail::grid_off(ix - 1, iy, g.mxc)];
    const int32_t indr = g.kgrpnt[diffrac_detail::grid_off(ix + 1, iy, g.mxc)];
    if (diffrac_detail::no_obstacle_link(p.numobs, g.cross, 0, ind) && dep_c > p.depmin &&
        g.dep2[indl - 1] > p.depmin && g.dep2[indr - 1] > p.depmin) {
      real dxloc = real(0.0f);
      if (p.optg == 1) {
        dxloc = p.dx;
      } else if (p.optg == 3) {
        dxloc = real(0.5f) * (g.xcgrid[diffrac_detail::grid_off(ix + 1, iy, g.mxc)] -
                              g.xcgrid[diffrac_detail::grid_off(ix - 1, iy, g.mxc)]);
      }
      if (p.kspher > 0) {
        const real cslat = diffrac_detail::cos_r(p.degrad * (p.yoffs + g.ycgrid[diffrac_detail::grid_off(ix, iy, g.mxc)]));
        dxloc = dxloc * p.lendeg * cslat;
      }
      dxloc = diffrac_detail::fabs_r(dxloc);
      if (diffrac_detail::eqreal(dxloc, real(0.0f))) dxloc = real(0.01f);
      dpx = (difparam[indr - 1] - difparam[indl - 1]) / (real(2.0f) * dxloc);
    }
  }

  if (iy >= 1 && iy <= g.myc - 2) {
    const int32_t indb = g.kgrpnt[diffrac_detail::grid_off(ix, iy - 1, g.mxc)];
    const int32_t indt = g.kgrpnt[diffrac_detail::grid_off(ix, iy + 1, g.mxc)];
    if (diffrac_detail::no_obstacle_link(p.numobs, g.cross, 1, ind) && dep_c > p.depmin &&
        g.dep2[indb - 1] > p.depmin && g.dep2[indt - 1] > p.depmin) {
      real dyloc = real(0.0f);
      if (p.optg == 1) {
        dyloc = p.dy;
      } else if (p.optg == 3) {
        dyloc = real(0.5f) * (g.ycgrid[diffrac_detail::grid_off(ix, iy + 1, g.mxc)] -
                              g.ycgrid[diffrac_detail::grid_off(ix, iy - 1, g.mxc)]);
      }
      if (p.kspher > 0) {
        dyloc = dyloc * p.lendeg;
      }
      dyloc = diffrac_detail::fabs_r(dyloc);
      if (diffrac_detail::eqreal(dyloc, real(0.0f))) dyloc = real(0.01f);
      dpy = (difparam[indt - 1] - difparam[indb - 1]) / (real(2.0f) * dyloc);
    }
  }

  if (p.optg == 1) {
    const real tmp_x = dpx;
    const real tmp_y = dpy;
    dpx = p.cospc * tmp_x - p.sinpc * tmp_y;
    dpy = p.sinpc * tmp_x + p.cospc * tmp_y;
  }

  difpardx_out = dpx;
  difpardy_out = dpy;
}

// Complete serial/single-thread grid evaluation of DIFPAR using caller-provided workspace buffers (zero allocation).
template <class LayoutPolicy = DirFast>
SWG_FN void diffrac_solve_grid(const DiffracParams& p, const DiffracGrid& g, int32_t mdc, int32_t msc, const real* spcsig,
                               const real* ac2_all, real* k_arr, real* cg_arr, real* en_a, real* en_b, real* difparam,
                               real* difpardx, real* difpardy, real* lape_arr = nullptr, real* denom_arr = nullptr) {
  if (g.mcgrd <= 0) return;

  k_arr[0] = real(10.0f);
  cg_arr[0] = real(0.0f);
  en_a[0] = real(0.0f);
  en_b[0] = real(0.0f);

  const int64_t spec_stride = static_cast<int64_t>(mdc) * static_cast<int64_t>(msc);
  for (int32_t ind = 2; ind <= g.mcgrd; ++ind) {
    const int32_t idx0 = ind - 1;
    diffrac_point_moments<LayoutPolicy>(p, mdc, msc, spcsig, ac2_all + static_cast<int64_t>(idx0) * spec_stride,
                                        g.dep2[idx0], k_arr[idx0], cg_arr[idx0], en_a[idx0]);
  }

  const int32_t n_smooth = static_cast<int32_t>(p.smnum);
  real* cur_en = en_a;
  real* nxt_en = en_b;
  for (int32_t ism = 0; ism < n_smooth; ++ism) {
    nxt_en[0] = real(0.0f);
    for (int32_t ix = 0; ix < g.mxc; ++ix) {
      for (int32_t iy = 0; iy < g.myc; ++iy) {
        diffrac_smooth_point(p, g, ix, iy, cur_en, nxt_en);
      }
    }
    real* sw = cur_en;
    cur_en = nxt_en;
    nxt_en = sw;
  }

  for (int32_t idx0 = 0; idx0 < g.mcgrd; ++idx0) {
    cur_en[idx0] = diffrac_amplitude_point(cur_en[idx0]);
    difparam[idx0] = real(1.0f);
    difpardx[idx0] = real(0.0f);
    difpardy[idx0] = real(0.0f);
    if (lape_arr != nullptr) lape_arr[idx0] = real(0.0f);
    if (denom_arr != nullptr) denom_arr[idx0] = real(0.0f);
  }

  for (int32_t ix = 0; ix < g.mxc; ++ix) {
    for (int32_t iy = 0; iy < g.myc; ++iy) {
      const int32_t ind = g.kgrpnt[diffrac_detail::grid_off(ix, iy, g.mxc)];
      if (ind <= 1) continue;
      real lape_v = real(0.0f);
      real denom_v = real(0.0f);
      real dp_v = real(1.0f);
      diffrac_param_point(p, g, ix, iy, cur_en, k_arr, cg_arr, lape_v, denom_v, dp_v);
      difparam[ind - 1] = dp_v;
      if (lape_arr != nullptr) lape_arr[ind - 1] = lape_v;
      if (denom_arr != nullptr) denom_arr[ind - 1] = denom_v;
    }
  }

  for (int32_t ix = 0; ix < g.mxc; ++ix) {
    for (int32_t iy = 0; iy < g.myc; ++iy) {
      const int32_t ind = g.kgrpnt[diffrac_detail::grid_off(ix, iy, g.mxc)];
      if (ind <= 1) continue;
      real dpx = real(0.0f);
      real dpy = real(0.0f);
      diffrac_grad_point(p, g, ix, iy, difparam, dpx, dpy);
      difpardx[ind - 1] = dpx;
      difpardy[ind - 1] = dpy;
    }
  }
}

// SPROXY: diffraction scaling of geographic propagation velocities before ambient currents are added.
// SWAN 41.51 swancom5.ftn:1079-1086 SPROXY.
SWG_FN void diffrac_scale_cax_cay(const DiffracParams& p, real difparam, real& cax, real& cay) {
  if (p.idiffr == 1 && p.cgmod != real(0.0f)) {
    cax = cax * difparam;
    cay = cay * difparam;
  }
}

// SPROSD (ICUR = 0, IDIFFR = 1): adapt directional turning velocity CAD.
// SWAN 41.51 swancom5.ftn:1607-1611 SPROSD.
SWG_FN real diffrac_adapt_cad_nocurrent(real difparam, real difpardx, real difpardy, real cgo, real ecos, real esin,
                                        real cad_tmp) {
  return difparam * cad_tmp - difpardx * cgo * esin + difpardy * cgo * ecos;
}

// SPROSD (ICUR = 1, IDIFFR = 1): compute adapted CAS and CAD with ambient current gradients.
// SWAN 41.51 swancom5.ftn:1625-1638 SPROSD.
SWG_FN void diffrac_adapt_cad_cas_current(real difparam, real difpardx, real difpardy, real cgo, real ecos, real esin,
                                          real coscos, real sincos, real sinsin, real cast1, real cast2, real cast3,
                                          real cast4, real cast5, real cad_tmp, real duxdx, real duxdy, real duydx,
                                          real duydy, real& cas_out, real& cad_out) {
  cas_out = cast1 * (cast2 + cast3 + cast4) -
            difparam * cast5 * (coscos * duxdx + sincos * (duxdy + duydx) + sinsin * duydy);
  cad_out = difparam * cad_tmp - difpardx * cgo * esin + difpardy * cgo * ecos + sincos * (duxdx - duydy) +
            sinsin * duydx - coscos * duxdy;
}

}  // namespace phys
}  // namespace swg
