// SWAN 41.51 quasi-coherent modelling (QCM, Smit et al. 2015; Akrish et al. 2020) and the fourth-generation
// mode GEN4 (QC surf breaking, Smit et al. 2015 OM) — single-source CPU/CUDA point routines
// (lane stage2-qcm-gen4, M-S2D).
//
// Provenance (SWAN 41.51 SwanQCM.ftn90; line numbers of the pinned pristine source):
//   SWQCDFT   697-941   Fourier transforms of the depth-induced modulation of sigma and c_g (cfft2f)
//   SWQCUFT   943-1163  Fourier transforms of the ambient-current modulation (cfft2f)
//   QCSOURCE  1165-1415 orchestration: SSURF (swancom2.ftn:1779) + QC surf breaking + QC scattering + FILQCM
//   SWQCWIG   1417-1654 Wigner distribution in wave-number space and its spatial derivatives (structured)
//   SWQCSCAT  2050-2365 QC scattering source term (convolution) and its back-interpolation to (sigma, theta)
//   SWQCSURF  2367-3185 QC surf breaking: Wigner -> correlation (cfft2b), BDISS (2698-3104), product, cfft2f,
//                       VARCHK (3106-3183), back-interpolation
//   FILQCM    3187-3340 sweep-bin fill of IMATRA / REDC0(:,:,4) / DISSC0(:,:,2)
//   tukeywin  3342-3462 tapered cosine window
//   SVALQI    swanmain.ftn:5573-5900 (IGTYPE = 1 regular input grids) and EQREAL ocpmix.ftn:1959-2063
// Host-side initialisation (SWQCINIT 83-695 and cfft2i) lives in qcm_init.h.
//
// Operation order is the one of the pinned oracle object (gfortran 14.3 -O; the GIMPLE of a byte-identical
// recompile was inspected for every mixed-precision or complex site, see tests/qcm/NOTES in the lane notes):
//   * cmplx(rft) (rft real(8)) is a default-kind complex: re = (double)(float)rft, im = 0.
//   * (-1.)**(i+j) * cft(i,j) is a full complex product: re = s*re - im*0.0, im = re*0.0 + s*im.
//   * disqc * cfd (real(4) x complex(8)):               re = dq*re - im*0.0, im = dq*im + re*0.0.
//   * sum(x) is a sequential column-major accumulation in real(4) from 0.0.
// Every floating-point operation uses the explicit-rounding primitives of math/bits.h (never contracted on
// either backend) and libm calls go to the bit-exact glibc 2.44 ports (math/strict.h, qcm_math.h).
//
// Parallel structure (Lane, core/lane.h): one lane group per point task; threads stride over independent
// wave-number / FFT / spectral bins; reductions (hmin/hmax, sum) are evaluated in the Fortran order by the leader
// (or redundantly by every lane) after a barrier, so the result is bitwise independent of the thread count.
//
// Fail-closed scope (returns a non-zero status, never a guessed value): curvilinear (OPTG = 3) and unstructured
// (OPTG = 5: SwanGradWig, SwanInterpolatePoint) QC grids, non-regular input grids in SVALQI (IGTYPE /= 1),
// SSURF variants other than ISURF in {1,2,3,7} / IFRSRF = 0 under GEN4, PROPSL not in {1, 2} in SWQCWIG (the oracle
// leaves DWDX/DWDY undefined there), FFTPACK error returns (the oracle stops with MSGERR level 4).
// Device code: no allocation, I/O, exceptions, virtuals, STL, statics or globals.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/lane.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/qcm/qcm_fft.h"
#include "phys/qcm/qcm_math.h"
#include "phys/ssurf.h"

namespace swg {
namespace phys {
namespace qcm {

namespace fd = swg::math::detail;

// ---------------------------------------------------------------------------------------------------------
// status bits (OR-ed; 0 = success)
// ---------------------------------------------------------------------------------------------------------
enum QcmStatus : int32_t {
  kQcmOk = 0,
  kQcmErrFft = 1 << 0,            // FFTPACK returned ier /= 0 (oracle: MSGERR level 4, run stops)
  kQcmUnsupportedOptg = 1 << 1,   // OPTG = 3 (CVMESH) or 5 (unstructured) in BDISS / SVALQI / SwanGradWig
  kQcmUnsupportedIgtype = 1 << 2, // SVALQI on an input grid with IGTYPE /= 1
  kQcmUnsupportedSurf = 1 << 3,   // QCSOURCE SSURF with ISURF not in {1,2,3,7} or IFRSRF /= 0
  kQcmUndefinedPropsl = 1 << 4,   // SWQCWIG with PROPSL not in {1,2}: DWDX/DWDY undefined in the oracle
};

// Branch witnesses (counted only by the CPU WitnessLane of the validation harness; no-ops on every other lane).
enum QcmWitness : int32_t {
  kWDftDry = 0, kWDftCycleDeep, kWDftCycleFlat, kWDftTransform, kWDftExc,
  kWUftDry, kWUftZeroSkip, kWUftClamp, kWUftTransform,
  kWWigOutsid, kWWigInside, kWWigK0, kWWigProp1, kWWigProp2,
  kWScatDry, kWScatLowClamp, kWScatHighClamp, kWScatOutsid, kWScatInside,
  kWSurfDry, kWSurfVarchkIter, kWSurfKeep, kWSurfZero, kWBdissOutsid, kWBdissInside,
  kWSweepWide, kWSrcFirst, kWSrcSurfCall, kWSrcGen4Reset,
  kQcmNumWitness
};

// Regular input grid descriptor (SWCOMM2: IGTYPE, XPG, YPG, COSPG, SINPG, DXG, DYG, MXG, MYG, EXCFLD) + data.
struct InGrid {
  int32_t igtype = 1;
  int32_t mxg = 0, myg = 0;
  real xpg = real(0), ypg = real(0), cospg = real(1), sinpg = real(0), dxg = real(1), dyg = real(1);
  real excfld = real(0);
  const real* arr = nullptr;  // ARRINP(MXG*MYG), x fastest
};

// Read-only case context (module SwanQCM + SWCOMM2/3/4 scalars used by the QC routines).
struct QcmConst {
  int32_t mdc = 0, msc = 0, mxc = 0, myc = 0;
  real grav = real(9.81f), depmin = real(0.05f), frintf = real(0), ddir = real(0), pi = real(0);
  int32_t propsl = 2, optg = 1, igen = 4, iqcm = 1, isurf = 1, ifrsrf = 0, icur = 0;
  int32_t testfl = 0;
  // SwanQCM module variables (after SWQCINIT: mxd, myd already incremented by one)
  int32_t mkxc = 0, mkyc = 0, ncoz = 0, mxd = 0, myd = 0;
  const real* kx = nullptr;    // [mkxc]
  const real* ky = nullptr;    // [mkyc]
  const real* xpsc = nullptr;  // [ncoz]
  const real* xpd = nullptr;   // [mxd]
  const real* ypd = nullptr;   // [myd]
  const real* kxd = nullptr;   // [mxd]
  const real* kyd = nullptr;   // [myd]
  const real* spcsig = nullptr;  // [msc]
  const real* spcdir = nullptr;  // spcdir(mdc, 6) column major
  // FFT (FFTPACK 5.1): plans + cfft2i tables
  fft::Fft2Plan plan_ft{};   // cfft2f(ncoz, ncoz, ncoz, cft, wsave, lensav, wft, lenwft)
  fft::Fft2Plan plan_fd{};   // cfft2b / cfft2f(myd, myd, mxd, cfd, wsavd, lensvd, wfd, lenwfd)
  const double* wsave = nullptr;
  const double* wsavd = nullptr;
  // SVALQI input grids: 1 DEPTH, 2 UXB, 3 UYB, 7 WLEVL; plus WLEV, VARWLV
  InGrid g_depth{}, g_ux{}, g_uy{}, g_wlev{};
  real wlev = real(0);
  int32_t varwlv = 0;
  // SWQCUFT: COSVC, SINVC (SWCOMM2), PNUMS(18)
  real cosvc = real(1), sinvc = real(0), pnums18 = real(0);
  // BDISS (OPTG = 1): XPC, YPC, COSPC, SINPC, DX, DY, MXCGL, MYCGL, KGRPGL(MXCGL, MYCGL)
  real xpc = real(0), ypc = real(0), cospc = real(1), sinpc = real(0), dx = real(1), dy = real(1);
  int32_t mxcgl = 0, mycgl = 0;
  const int32_t* kgrpgl = nullptr;
  const real* disbk0 = nullptr;  // bulk dissipation of the previous iteration (global grid)
  // SSURF (ISURF = 1): PSURF(1)
  real psurf1 = real(1.0f);
};

// Geometry of the point task: (IX, IY), KCGRD(1:5) (1-based point numbers, 1 = dummy), XCGRID/YCGRID(IX,IY), RDX/RDY.
struct QcmPoint {
  int32_t ix = 1, iy = 1;
  int32_t kcgrd[5] = {1, 1, 1, 1, 1};
  real xp = real(0), yp = real(0);
  real rdx[2] = {real(0), real(0)};
  real rdy[2] = {real(0), real(0)};
};

// Per-task workspace (one slot of the arena; sizes from qcm_work_sizes()).
// sigft/cgft/uxft/uyft persist across point tasks like the swancom1.ftn:1407-1411 arrays and must be zeroed once
// per run (IQCM = 2 never writes sigft/cgft, ICUR = 0 never writes uxft/uyft).
struct QcmWork {
  real* w = nullptr;      // W(mkyc,mkxc,5)
  real* dwdx = nullptr;   // (mkyc,mkxc)
  real* dwdy = nullptr;   // (mkyc,mkxc)
  real* arr = nullptr;    // (mkyc,mkxc)
  real* sigft = nullptr;  // (ncoz,ncoz,msc)
  real* cgft = nullptr;   // (ncoz,ncoz,msc)
  real* uxft = nullptr;   // complex(ncoz,ncoz) interleaved
  real* uyft = nullptr;   // complex(ncoz,ncoz) interleaved
  double* cft = nullptr;  // complex(kind=8)(ncoz,ncoz) interleaved
  double* rft = nullptr;  // (ncoz,ncoz)
  double* sft = nullptr;  // (ncoz,ncoz)
  double* wft = nullptr;  // (lenwft)
  real* dz = nullptr;     // (ncoz,ncoz) depth sample (or excluded marker) for the hmin/hmax reduction
  double* cfd = nullptr;  // complex(kind=8)(myd,mxd) interleaved
  double* wfd = nullptr;  // (lenwfd)
  real* disqc = nullptr;  // (myd,mxd)
  real* wd = nullptr;     // W(myd,mxd) of SWQCSURF
  real* scal = nullptr;   // [4] leader-written reductions (varD, varW, ...)
};

struct QcmWorkSizes {
  int64_t w, plane, sig, cplx4, cft, rft, wft, dz, cfd, wfd, dgrid;
};

SWG_FN QcmWorkSizes qcm_work_sizes(int32_t mkxc, int32_t mkyc, int32_t ncoz, int32_t msc, int32_t mxd, int32_t myd,
                                   int32_t lenwft, int32_t lenwfd) {
  QcmWorkSizes s;
  const int64_t pk = static_cast<int64_t>(mkxc) * mkyc;
  const int64_t pc = static_cast<int64_t>(ncoz) * ncoz;
  const int64_t pd = static_cast<int64_t>(mxd) * myd;
  s.w = 5 * pk;
  s.plane = pk;
  s.sig = pc * msc;
  s.cplx4 = 2 * pc;
  s.cft = 2 * pc;
  s.rft = pc;
  s.wft = lenwft;
  s.dz = pc;
  s.cfd = 2 * pd;
  s.wfd = lenwfd;
  s.dgrid = pd;
  return s;
}

namespace detail {

SWG_FN real A(real a, real b) { return fd::add_f(a, b); }
SWG_FN real S(real a, real b) { return fd::sub_f(a, b); }
SWG_FN real M(real a, real b) { return fd::mul_f(a, b); }
SWG_FN real D(real a, real b) { return fd::div_f(a, b); }
SWG_FN real fabs_r(real a) { return fd::u32_to_f32(fd::f32_to_u32(a) & 0x7fffffffu); }

// ac2(id, is, indx), 1-based
SWG_FN int64_t at_ac2(int32_t id, int32_t is, int32_t indx, int32_t mdc, int32_t msc) {
  return static_cast<int64_t>(id - 1) + static_cast<int64_t>(mdc) * (static_cast<int64_t>(is - 1) +
                                                                     static_cast<int64_t>(msc) * (indx - 1));
}

// EQREAL (ocpmix.ftn:1959-2063): EPSILON(1.) = 2^-23, TINY(1.) = 2^-126
SWG_FN bool eqreal(real r1, real r2) {
  const real eps_mach = fd::u32_to_f32(0x34000000u);
  const real tiny = fd::u32_to_f32(0x00800000u);
  const real ad = fabs_r(S(r1, r2));
  real eps = M(eps_mach, ad);
  if (eps == real(0)) eps = tiny;
  if (ad > tiny) return ad < eps;
  return true;
}

// SVALQI (swanmain.ftn:5573-5900), IGTYPE = 1 branch (regular input grid, incl. the 1-D MYG = 1 case).
SWG_FN real svalqi(real xp, real yp, const InGrid& g, int32_t zero, int32_t* status) {
  if (g.igtype != 1) {
    *status |= kQcmUnsupportedIgtype;
    return real(0);
  }
  const real dxp = S(xp, g.xpg), dyp = S(yp, g.ypg);
  const real ixb = D(A(M(dxp, g.cospg), M(dyp, g.sinpg)), g.dxg);
  bool ingrd = true;
  int32_t ib1, jb1 = 1;
  real sxb2, syb2 = real(0);
  if (ixb <= real(0)) {
    ib1 = 1;
    sxb2 = real(0);
    if (ixb < real(-0.1f)) ingrd = false;
  } else if (ixb >= static_cast<real>(g.mxg - 1)) {
    ib1 = g.mxg - 1;
    sxb2 = real(1);
    if (ixb > S(static_cast<real>(g.mxg), real(0.9f))) ingrd = false;
  } else {
    ib1 = static_cast<int32_t>(ixb);
    sxb2 = S(ixb, static_cast<real>(ib1));
    ib1 = ib1 + 1;
  }
  if (g.myg > 1) {
    const real iyb = D(A(-M(dxp, g.sinpg), M(dyp, g.cospg)), g.dyg);
    if (iyb <= real(0)) {
      jb1 = 1;
      syb2 = real(0);
      if (iyb < real(-0.1f)) ingrd = false;
    } else if (iyb >= static_cast<real>(g.myg - 1)) {
      jb1 = g.myg - 1;
      syb2 = real(1);
      if (iyb > S(static_cast<real>(g.myg), real(0.9f))) ingrd = false;
    } else {
      jb1 = static_cast<int32_t>(iyb);
      syb2 = S(iyb, static_cast<real>(jb1));
      jb1 = jb1 + 1;
    }
  }
  if (!ingrd && zero == 0) return real(0);
  if (g.myg > 1) {
    const real sxb1 = S(real(1), sxb2);
    const real syb1 = S(real(1), syb2);
    const int64_t ii = static_cast<int64_t>(ib1) + static_cast<int64_t>(jb1 - 1) * g.mxg;  // 1-based
    real wf1 = M(sxb1, syb1), wf2 = M(sxb1, syb2), wf3 = M(sxb2, syb1), wf4 = M(sxb2, syb2);
    const real a1 = g.arr[ii - 1], a2 = g.arr[ii - 1 + g.mxg], a3 = g.arr[ii], a4 = g.arr[ii + g.mxg];
    real sumwexc = real(0);
    if (eqreal(a1, g.excfld)) { sumwexc = A(sumwexc, wf1); wf1 = real(0); }
    if (eqreal(a2, g.excfld)) { sumwexc = A(sumwexc, wf2); wf2 = real(0); }
    if (eqreal(a3, g.excfld)) { sumwexc = A(sumwexc, wf3); wf3 = real(0); }
    if (eqreal(a4, g.excfld)) { sumwexc = A(sumwexc, wf4); wf4 = real(0); }
    const real sumwreg = S(real(1), sumwexc);
    if (sumwexc >= sumwreg) return g.excfld;
    return D(A(A(A(M(wf1, a1), M(wf2, a2)), M(wf3, a3)), M(wf4, a4)), sumwreg);
  }
  const real sxb1 = S(real(1), sxb2);
  const real a1 = g.arr[ib1 - 1], a2 = g.arr[ib1];
  if (eqreal(a1, g.excfld) || eqreal(a2, g.excfld)) return g.excfld;
  return A(M(sxb1, a1), M(sxb2, a2));
}

// Dispersion helpers of SWQCDFT / SWQCWIG / SWQCSURF:
//   sig = sqrt( k * GRAV * tanh(k*d) );  cg = ( sig / k ) * 0.5 * ( 1. + 2.*k*d / sinh(2.*k*d) )
SWG_FN real qc_sig(real k, real grav, real d) {
  return fd::sqrt_f(M(M(grav, k), swg::math::strict::tanhf(M(k, d))));
}
SWG_FN real qc_cg(real sig, real k, real d) {
  const real t = M(M(k, real(2.0f)), d);
  return M(M(D(sig, k), real(0.5f)), A(D(t, mathq::sinhf(t)), real(1.0f)));
}

// Linear-in-index broken coordinate of the (frequency, direction) grid used by SWQCWIG / SWQCSURF:
// returns false when outside, else (i, w2) with i 1-based lower index and w2 the upper weight.
SWG_FN void broken_coord(real b, int32_t nm1, bool& outsid, int32_t& i, real& w2) {
  if (b < real(0)) {
    outsid = true;
  } else if (b > static_cast<real>(nm1)) {
    outsid = true;
  } else if (!(b != static_cast<real>(nm1))) {
    i = nm1;
    w2 = real(1);
  } else {
    i = static_cast<int32_t>(b);
    w2 = S(b, static_cast<real>(i));
    i = i + 1;
  }
}

// Bilinear contribution wi1*wj1*a(j,i) + wi1*wj2*a(j+1,i) + wi2*wj1*a(j,i+1) + wi2*wj2*a(j+1,i+1)
SWG_FN real bilin(real wi1, real wi2, real wj1, real wj2, real a11, real a21, real a12, real a22) {
  return A(A(A(M(M(wi1, wj1), a11), M(M(wi1, wj2), a21)), M(M(wi2, wj1), a12)), M(M(wi2, wj2), a22));
}

// Shared spectrum post-processing of SWQCDFT/SWQCUFT: cshift(dim=2) + cshift(dim=1) by ish, phase sign (-1)**(i+j)
// as a full complex(8) product; returns (re, im) of the final cft(i,j) (1-based i, j).
SWG_FN void shift_sign(const double* cft, int32_t ncoz, int32_t ish, int32_t i, int32_t j, double& re, double& im) {
  const int32_t si = (i - 1 + ish) % ncoz;  // cshift(dim=1): new(i,.) = old(1 + mod(i-1+ish, n), .)
  const int32_t sj = (j - 1 + ish) % ncoz;  // cshift(dim=2)
  const int64_t o = 2 * (static_cast<int64_t>(si) + static_cast<int64_t>(ncoz) * sj);
  const double cr = cft[o], ci = cft[o + 1];
  const double s = ((i + j) & 1) ? -1.0 : 1.0;  // (real(kind=8)) ((-1.)**(i+j))
  re = fd::sub_d(fd::mul_d(s, cr), fd::mul_d(ci, 0.0));
  im = fd::add_d(fd::mul_d(cr, 0.0), fd::mul_d(s, ci));
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------------------
// tukeywin (SwanQCM.ftn90:3342-3462): a(ix,iy) = 0.25 * a * xw * yw (real(8) product of real(4) windows)
// ---------------------------------------------------------------------------------------------------------
SWG_FN real tukey_w(int32_t i, int32_t n, real f, real pi) {
  using namespace detail;
  if (static_cast<real>(i - 1) < f) return A(mathq::cosf(M(S(D(static_cast<real>(i - 1), f), real(1)), pi)), real(1));
  if (static_cast<real>(n - i) < f) return A(mathq::cosf(M(S(D(static_cast<real>(n - i), f), real(1)), pi)), real(1));
  return real(2);
}

template <class Lane>
SWG_FN void tukeywin(const Lane& lane, double* a, int32_t n, real pi) {
  const real f = detail::M(static_cast<real>(n - 1), real(0.2f));
  lane.for_bins(n * n, [&](int32_t t) {
    const int32_t ix = t % n + 1, iy = t / n + 1;
    const real yw = tukey_w(iy, n, f, pi);
    const real xw = tukey_w(ix, n, f, pi);
    a[t] = fd::mul_d(fd::mul_d(fd::mul_d(a[t], 0.25), static_cast<double>(xw)), static_cast<double>(yw));
  });
}

// ---------------------------------------------------------------------------------------------------------
// SWQCDFT (SwanQCM.ftn90:697-941). Outputs sigft(ncoz,ncoz,msc), cgft(ncoz,ncoz,msc). Returns status.
// ---------------------------------------------------------------------------------------------------------
template <class Lane>
SWG_FN int32_t swqcdft(const Lane& lane, const QcmConst& c, const QcmPoint& p, const real* dep2, const real* kwave1,
                       const real* cgo1, const QcmWork& wk, real* sigft, real* cgft) {
  using namespace detail;
  if (c.optg == 5) return kQcmUnsupportedOptg;
  if (c.g_depth.igtype != 1 || (c.varwlv && c.g_wlev.igtype != 1)) return kQcmUnsupportedIgtype;
  const int32_t n = c.ncoz;
  const int32_t nn = n * n;
  lane.for_bins(nn * c.msc, [&](int32_t t) {
    sigft[t] = real(0);
    cgft[t] = real(0);
  });
  const int32_t ish = n / 2;
  const real dp = dep2[p.kcgrd[0] - 1];
  int32_t status = kQcmOk;
  if (!(dp > c.depmin)) {
    lane_wit(lane, kWDftDry);
    lane.barrier();
    return status;
  }
  const real exc_marker = fd::u32_to_f32(0x7fc00001u);  // dz marker for SVALQI == EXCFLD(1) (never a depth)
  for (int32_t is = 1; is <= c.msc; ++is) {
    const real k = kwave1[is - 1];
    const real sigp = c.spcsig[is - 1];
    const real cgp = cgo1[is - 1];
    lane.barrier();  // previous frequency's readers of rft/sft/cft are done
    int32_t st_loc = kQcmOk;
    lane.for_bins(nn, [&](int32_t t) {
      const int32_t i = t % n + 1, j = t / n + 1;  // rft(i,j): i fastest
      const real x = A(p.xp, c.xpsc[i - 1]);
      const real y = A(p.yp, c.xpsc[j - 1]);
      int32_t st = kQcmOk;
      real d = svalqi(x, y, c.g_depth, 1, &st);
      double r = 0.0, s = 0.0;
      real dmark = exc_marker;
      if (d != c.g_depth.excfld) {
        if (c.varwlv) d = A(d, svalqi(x, y, c.g_wlev, 1, &st));
        d = A(c.wlev, d);
        dmark = d;
        const real sig = qc_sig(k, c.grav, d);
        const real cg = qc_cg(sig, k, d);
        r = static_cast<double>(S(sig, sigp));
        s = static_cast<double>(S(cg, cgp));
      } else {
        lane_wit(lane, kWDftExc);
      }
      wk.rft[t] = r;
      wk.sft[t] = s;
      wk.dz[t] = dmark;
      st_loc |= st;
    });
    if (lane.any(st_loc != kQcmOk)) return kQcmUnsupportedIgtype;
    lane.barrier();
    // hmin/hmax in the Fortran order (i outer, j inner): MIN_EXPR/MAX_EXPR of finite depths
    real hmin = real(99999.0f), hmax = real(-99999.0f);
    for (int32_t i = 1; i <= n; ++i) {
      for (int32_t j = 1; j <= n; ++j) {
        const real dv = wk.dz[(i - 1) + n * (j - 1)];
        if (dv != dv) continue;  // marker: EXCFLD sample, skipped by the oracle
        hmin = dv < hmin ? dv : hmin;
        hmax = dv > hmax ? dv : hmax;
      }
    }
    if (M(k, hmin) > real(2.3f)) {
      lane_wit(lane, kWDftCycleDeep);
      continue;
    }
    if (D(S(hmax, hmin), S(c.xpsc[n - 1], c.xpsc[0])) < real(0.001f)) {
      lane_wit(lane, kWDftCycleFlat);
      continue;
    }
    lane_wit(lane, kWDftTransform);
    for (int32_t pass = 0; pass < 2; ++pass) {
      double* src = pass == 0 ? wk.rft : wk.sft;
      tukeywin(lane, src, n, c.pi);  // per-element: no barrier needed before the per-element cmplx below
      lane.for_bins(nn, [&](int32_t t) {
        wk.cft[2 * t] = static_cast<double>(static_cast<real>(src[t]));  // cmplx(rft): default-kind complex
        wk.cft[2 * t + 1] = 0.0;
      });
      lane.barrier();
      const int32_t ierr = fft::cfft2f(lane, c.plan_ft, wk.cft, c.wsave, wk.wft);
      lane.barrier();
      if (ierr != 0) return status | kQcmErrFft;
      real* dst = (pass == 0 ? sigft : cgft) + static_cast<int64_t>(nn) * (is - 1);
      lane.for_bins(nn, [&](int32_t t) {
        const int32_t i = t % n + 1, j = t / n + 1;
        double re, im;
        shift_sign(wk.cft, n, ish, i, j, re, im);
        dst[t] = static_cast<real>(pass == 0 ? im : re);  // sigft = imag(cft), cgft = real(cft)
      });
      lane.barrier();
    }
  }
  lane.barrier();
  return status;
}

// ---------------------------------------------------------------------------------------------------------
// SWQCUFT (SwanQCM.ftn90:943-1163). Outputs uxft, uyft complex(ncoz,ncoz) (interleaved real(4)).
// ---------------------------------------------------------------------------------------------------------
template <class Lane>
SWG_FN int32_t swqcuft(const Lane& lane, const QcmConst& c, const QcmPoint& p, const real* dep2, const real* ux2,
                       const real* uy2, const QcmWork& wk, real* uxft, real* uyft) {
  using namespace detail;
  if (c.optg == 5) return kQcmUnsupportedOptg;
  if (c.g_ux.igtype != 1 || c.g_uy.igtype != 1) return kQcmUnsupportedIgtype;
  const int32_t n = c.ncoz;
  const int32_t nn = n * n;
  lane.for_bins(2 * nn, [&](int32_t t) {
    uxft[t] = real(0);
    uyft[t] = real(0);
  });
  const int32_t ish = n / 2;
  const int32_t kc = p.kcgrd[0];
  const real dp = dep2[kc - 1];
  const real uxp = ux2[kc - 1];
  const real uyp = uy2[kc - 1];
  const real cgmx = M(c.pnums18, fd::sqrt_f(M(c.grav, dp)));
  int32_t status = kQcmOk;
  if (!(dp > c.depmin)) {
    lane_wit(lane, kWUftDry);
    lane.barrier();
    return status;
  }
  lane_wit(lane, kWUftTransform);
  lane.barrier();
  int32_t st_loc = kQcmOk;
  lane.for_bins(nn, [&](int32_t t) {
    const int32_t i = t % n + 1, j = t / n + 1;
    const real x = A(p.xp, c.xpsc[i - 1]);
    const real y = A(p.yp, c.xpsc[j - 1]);
    int32_t st = kQcmOk;
    const real u = svalqi(x, y, c.g_ux, 0, &st);
    const real v = svalqi(x, y, c.g_uy, 0, &st);
    double r = 0.0, s = 0.0;
    if (!(!(u != real(0)) && !(v != real(0)))) {
      real uu = A(M(u, c.cosvc), M(v, c.sinvc));
      real vv = A(-M(u, c.sinvc), M(v, c.cosvc));
      const real vtot = fd::sqrt_f(A(M(uu, uu), M(vv, vv)));
      if (vtot > cgmx) {
        lane_wit(lane, kWUftClamp);
        const real fac = D(cgmx, vtot);
        uu = M(fac, uu);
        vv = M(fac, vv);
      }
      r = static_cast<double>(S(uu, uxp));
      s = static_cast<double>(S(vv, uyp));
    } else {
      lane_wit(lane, kWUftZeroSkip);
    }
    wk.rft[t] = r;
    wk.sft[t] = s;
    st_loc |= st;
  });
  if (lane.any(st_loc != kQcmOk)) return kQcmUnsupportedIgtype;
  lane.barrier();
  for (int32_t pass = 0; pass < 2; ++pass) {
    double* src = pass == 0 ? wk.rft : wk.sft;
    tukeywin(lane, src, n, c.pi);
    lane.for_bins(nn, [&](int32_t t) {
      wk.cft[2 * t] = static_cast<double>(static_cast<real>(src[t]));
      wk.cft[2 * t + 1] = 0.0;
    });
    lane.barrier();
    const int32_t ierr = fft::cfft2f(lane, c.plan_ft, wk.cft, c.wsave, wk.wft);
    lane.barrier();
    if (ierr != 0) return status | kQcmErrFft;
    real* dst = pass == 0 ? uxft : uyft;
    lane.for_bins(nn, [&](int32_t t) {
      const int32_t i = t % n + 1, j = t / n + 1;
      double re, im;
      shift_sign(wk.cft, n, ish, i, j, re, im);
      dst[2 * t] = static_cast<real>(re);  // uxft = cft: complex(8) -> complex(4)
      dst[2 * t + 1] = static_cast<real>(im);
    });
    lane.barrier();
  }
  return status;
}

// ---------------------------------------------------------------------------------------------------------
// SWQCWIG (SwanQCM.ftn90:1417-1654): W(mkyc,mkxc,5) at the 5-point stencil KCGRD(1:5), DWDX, DWDY.
// ---------------------------------------------------------------------------------------------------------
template <class Lane>
SWG_FN int32_t swqcwig(const Lane& lane, const QcmConst& c, const QcmPoint& p, const real* ac2, const real* dep2,
                       real* W, real* dwdx, real* dwdy) {
  using namespace detail;
  if (c.propsl != 1 && c.propsl != 2) return kQcmUndefinedPropsl;
  const int32_t nkx = c.mkxc, nky = c.mkyc;
  const int32_t pk = nkx * nky;
  const real s1 = c.spcsig[0];
  const real d1 = c.spcdir[0];
  lane.for_bins(5 * pk, [&](int32_t t) {
    const int32_t iky = t % nky + 1, ikx = (t / nky) % nkx + 1, ic = t / pk + 1;
    const int32_t indx = p.kcgrd[ic - 1];
    const real dp = dep2[indx - 1];
    real wv = real(0);
    if (dp > c.depmin && indx > 1) {
      bool outsid = false;
      const real kxv = c.kx[ikx - 1], kyv = c.ky[iky - 1];
      real k = fd::sqrt_f(A(M(kxv, kxv), M(kyv, kyv)));
      real sig, dir, cg;
      if (k > real(0)) {
        sig = qc_sig(k, c.grav, dp);
        dir = mathq::atan2f(kyv, kxv);
        cg = qc_cg(sig, k, dp);
      } else {
        k = real(1);
        sig = s1;
        dir = d1;
        cg = real(0);
        outsid = true;
        lane_wit(lane, kWWigK0);
      }
      int32_t ik = 1, jk = 1;
      real wi2 = real(0), wj2 = real(0);
      const real ikb = D(swg::math::strict::logf(D(sig, s1)), c.frintf);
      broken_coord(ikb, c.msc - 1, outsid, ik, wi2);
      const real jkb = D(S(dir, d1), c.ddir);
      broken_coord(jkb, c.mdc - 1, outsid, jk, wj2);
      real ctb;
      if (outsid) {
        lane_wit(lane, kWWigOutsid);
        ctb = real(0);
      } else {
        lane_wit(lane, kWWigInside);
        const real wi1 = S(real(1), wi2), wj1 = S(real(1), wj2);
        ctb = bilin(wi1, wi2, wj1, wj2, ac2[at_ac2(jk, ik, indx, c.mdc, c.msc)], ac2[at_ac2(jk + 1, ik, indx, c.mdc, c.msc)],
                    ac2[at_ac2(jk, ik + 1, indx, c.mdc, c.msc)], ac2[at_ac2(jk + 1, ik + 1, indx, c.mdc, c.msc)]);
      }
      wv = D(M(ctb, cg), k);
    }
    W[t] = wv;
  });
  lane.barrier();
  lane.for_bins(pk, [&](int32_t t) {
    const real w1 = W[t], w2 = W[t + pk], w3 = W[t + 2 * pk], w4 = W[t + 3 * pk], w5 = W[t + 4 * pk];
    real gx = real(0), gy = real(0);
    if (w1 != real(0)) {
      if (c.propsl == 2) {
        lane_wit(lane, kWWigProp2);
        gx = A(M(M(real(0.5f), p.rdx[0]), S(w5, w2)), M(M(real(0.5f), p.rdx[1]), S(w4, w3)));
        gy = A(M(M(real(0.5f), p.rdy[0]), S(w5, w2)), M(M(real(0.5f), p.rdy[1]), S(w4, w3)));
      } else {
        lane_wit(lane, kWWigProp1);
        gx = S(S(M(A(p.rdx[0], p.rdx[1]), w1), M(p.rdx[0], w2)), M(p.rdx[1], w3));
        gy = S(S(M(A(p.rdy[0], p.rdy[1]), w1), M(p.rdy[0], w2)), M(p.rdy[1], w3));
      }
    }
    dwdx[t] = gx;
    dwdy[t] = gy;
  });
  lane.barrier();
  return kQcmOk;
}

// ---------------------------------------------------------------------------------------------------------
// SWQCSCAT (SwanQCM.ftn90:2050-2365): memqcm(:,:,KCGRD(1)) for the point (memq = memqcm(1,1,KCGRD(1))).
// W1 = W(:,:,1); arr = workspace plane. uxft/uyft complex(4) interleaved.
// ---------------------------------------------------------------------------------------------------------
template <class Lane>
SWG_FN void swqcscat(const Lane& lane, const QcmConst& c, const QcmPoint& p, const real* W1, const real* dwdx,
                     const real* dwdy, const real* sigft, const real* cgft, const real* uxft, const real* uyft,
                     const real* dep2, const real* kwave1, const real* cgo1, real* arr, real* memq) {
  using namespace detail;
  const int32_t nsp = c.mdc * c.msc;
  const real dp = dep2[p.kcgrd[0] - 1];
  if (!(dp > c.depmin)) {
    lane_wit(lane, kWScatDry);
    lane.for_bins(nsp, [&](int32_t t) { memq[t] = real(0); });
    lane.barrier();
    return;
  }
  const int32_t n = c.ncoz, ish = n / 2;
  const int32_t nkx = c.mkxc, nky = c.mkyc;
  const int64_t nn = static_cast<int64_t>(n) * n;
  const real s1 = c.spcsig[0];
  auto sat = [&](int32_t i1, int32_t j1, int32_t ikm) -> int64_t {  // sigft(i1, j1, ikm), 1-based
    return static_cast<int64_t>(i1 - 1) + static_cast<int64_t>(n) * (j1 - 1) + nn * (ikm - 1);
  };
  auto uat = [&](int32_t i1, int32_t j1) -> int64_t { return 2 * (static_cast<int64_t>(i1 - 1) + static_cast<int64_t>(n) * (j1 - 1)); };
  auto pat = [&](int32_t iy1, int32_t ix1) -> int64_t { return static_cast<int64_t>(iy1 - 1) + static_cast<int64_t>(nky) * (ix1 - 1); };
  lane.for_bins(nkx * nky, [&](int32_t t) {
    const int32_t iky = t % nky + 1, ikx = t / nky + 1;
    const real kxl = c.kx[ikx - 1];
    const real kyl = c.ky[iky - 1];
    real k = fd::sqrt_f(A(M(kxl, kxl), M(kyl, kyl)));
    real sig;
    if (k > real(0)) {
      sig = qc_sig(k, c.grav, dp);
    } else {
      k = real(1);
      sig = s1;
    }
    const real ikb = D(swg::math::strict::logf(D(sig, s1)), c.frintf);
    int32_t ikm;
    real wf2;
    if (ikb < real(0)) {
      lane_wit(lane, kWScatLowClamp);
      ikm = 1;
      wf2 = real(0);
    } else if (!(ikb < static_cast<real>(c.msc - 1))) {
      lane_wit(lane, kWScatHighClamp);
      ikm = c.msc - 1;
      wf2 = real(1);
    } else {
      ikm = static_cast<int32_t>(ikb);
      wf2 = S(ikb, static_cast<real>(ikm));
      ikm = ikm + 1;
    }
    const real wf1 = S(real(1), wf2);
    real cg = A(M(wf1, cgft[sat(ish + 1, ish + 1, ikm)]), M(wf2, cgft[sat(ish + 1, ish + 1, ikm + 1)]));
    real cax = A(D(M(kxl, cg), k), uxft[uat(ish + 1, ish + 1)]);
    real cay = A(D(M(kyl, cg), k), uyft[uat(ish + 1, ish + 1)]);
    real ctb = A(M(dwdx[pat(iky, ikx)], cax), M(dwdy[pat(iky, ikx)], cay));
    // one convolution term at spectral lag (si, sj) (1-based sigft indices) against W/dW at (wy, wx)
    auto term = [&](int32_t si, int32_t sj, int32_t wy, int32_t wx, bool plus) {
      const real sg = A(M(wf1, sigft[sat(si, sj, ikm)]), M(wf2, sigft[sat(si, sj, ikm + 1)]));
      const real cgl = A(M(wf1, cgft[sat(si, sj, ikm)]), M(wf2, cgft[sat(si, sj, ikm + 1)]));
      const int64_t uo = uat(si, sj);
      const real ur = uxft[uo], ui = uxft[uo + 1], vr = uyft[uo], vi = uyft[uo + 1];
      const real caxl = A(D(M(kxl, cgl), k), ur);
      const real cayl = A(D(M(kyl, cgl), k), vr);
      const real fac = M(M(A(A(M(ui, kxl), sg), M(vi, kyl)), real(2.0f)), W1[pat(wy, wx)]);
      ctb = plus ? A(fac, ctb) : S(ctb, fac);
      ctb = S(ctb, M(dwdx[pat(wy, wx)], caxl));
      ctb = S(ctb, M(dwdy[pat(wy, wx)], cayl));
    };
    const int32_t a1 = (ikx - 1) < (ish - 1) ? (ikx - 1) : (ish - 1);
    const int32_t b1 = (iky - 1) < (ish - 1) ? (iky - 1) : (ish - 1);
    const int32_t a2 = (nkx - ikx) < (ish - 1) ? (nkx - ikx) : (ish - 1);
    const int32_t b2 = (nky - iky) < (ish - 1) ? (nky - iky) : (ish - 1);
    for (int32_t ik = 0; ik <= a1; ++ik)
      for (int32_t jk = 0; jk <= b1; ++jk) term(ish + 1 + ik, ish + 1 + jk, iky - jk, ikx - ik, true);
    for (int32_t ik = 0; ik <= a2; ++ik)
      for (int32_t jk = 0; jk <= b2; ++jk) term(ish + 1 + ik, ish + 1 + jk, iky + jk, ikx + ik, false);
    for (int32_t ik = 1; ik <= a1; ++ik)
      for (int32_t jk = 1; jk <= b2; ++jk) term(ish + 1 + ik, ish + 1 - jk, iky + jk, ikx - ik, true);
    for (int32_t ik = 1; ik <= a2; ++ik)
      for (int32_t jk = 1; jk <= b1; ++jk) term(ish + 1 + ik, ish + 1 - jk, iky - jk, ikx + ik, false);
    arr[t] = ctb;
  });
  lane.barrier();
  const real dkx = D(S(c.kx[nkx - 1], c.kx[0]), static_cast<real>(nkx - 1));
  const real dky = D(S(c.ky[nky - 1], c.ky[0]), static_cast<real>(nky - 1));
  lane.for_bins(nsp, [&](int32_t t) {
    const int32_t id = t % c.mdc + 1, is = t / c.mdc + 1;
    const real kw = kwave1[is - 1];
    const real kxl = M(kw, c.spcdir[(id - 1) + c.mdc * 1]);
    const real kyl = M(kw, c.spcdir[(id - 1) + c.mdc * 2]);
    const real ikb = D(S(kxl, c.kx[0]), dkx);
    const real jkb = D(S(kyl, c.ky[0]), dky);
    bool outsid = false;
    int32_t ik = 1, jk = 1;
    real wi2 = real(0), wj2 = real(0);
    broken_coord(ikb, nkx - 1, outsid, ik, wi2);
    broken_coord(jkb, nky - 1, outsid, jk, wj2);
    real ctb;
    if (outsid) {
      lane_wit(lane, kWScatOutsid);
      ctb = real(0);
    } else {
      lane_wit(lane, kWScatInside);
      const real wi1 = S(real(1), wi2), wj1 = S(real(1), wj2);
      ctb = bilin(wi1, wi2, wj1, wj2, arr[pat(jk, ik)], arr[pat(jk + 1, ik)], arr[pat(jk, ik + 1)], arr[pat(jk + 1, ik + 1)]);
    }
    memq[t] = D(M(ctb, kw), cgo1[is - 1]);
  });
  lane.barrier();
}

// ---------------------------------------------------------------------------------------------------------
// SWQCSURF (SwanQCM.ftn90:2367-3185) with BDISS (2698-3104, OPTG = 1) and VARCHK (3106-3183).
// memqb = memqcb(1,1,KCGRD(1)); ac2 = full AC2 (MDC,MSC,MCGRD).
// ---------------------------------------------------------------------------------------------------------
template <class Lane>
SWG_FN int32_t swqcsurf(const Lane& lane, const QcmConst& c, const QcmPoint& p, const real* ac2, const real* dep2,
                        const real* kwave1, const real* cgo1, const QcmWork& wk, real* memqb) {
  using namespace detail;
  if (c.optg != 1) return kQcmUnsupportedOptg;  // BDISS: CVMESH (OPTG = 3) / SwanInterpolatePoint (OPTG = 5)
  const int32_t nsp = c.mdc * c.msc;
  const int32_t kc = p.kcgrd[0];
  lane.for_bins(nsp, [&](int32_t t) { memqb[t] = real(0); });
  const real dp = dep2[kc - 1];
  lane.barrier();
  if (!(dp > c.depmin)) {
    lane_wit(lane, kWSurfDry);
    return kQcmOk;
  }
  const int32_t mxd = c.mxd, myd = c.myd;
  const int32_t pd = mxd * myd;
  const real s1 = c.spcsig[0];
  const real d1 = c.spcdir[0];
  // Wigner distribution on the spatial-lag wave-number grid (kxd, kyd); cfd = cmplx(W)
  lane.for_bins(pd, [&](int32_t t) {
    const int32_t iyd = t % myd + 1, ixd = t / myd + 1;
    bool outsid = false;
    const real kxv = c.kxd[ixd - 1], kyv = c.kyd[iyd - 1];
    real k = fd::sqrt_f(A(M(kxv, kxv), M(kyv, kyv)));
    real sig, dir, cg;
    if (k > real(0)) {
      sig = qc_sig(k, c.grav, dp);
      dir = mathq::atan2f(kyv, kxv);
      cg = qc_cg(sig, k, dp);
    } else {
      k = real(1);
      sig = s1;
      dir = d1;
      cg = real(0);
      outsid = true;
    }
    int32_t ik = 1, jk = 1;
    real wi2 = real(0), wj2 = real(0);
    const real ikb = D(swg::math::strict::logf(D(sig, s1)), c.frintf);
    broken_coord(ikb, c.msc - 1, outsid, ik, wi2);
    const real jkb = D(S(dir, d1), c.ddir);
    broken_coord(jkb, c.mdc - 1, outsid, jk, wj2);
    real ctb;
    if (outsid) {
      ctb = real(0);
    } else {
      const real wi1 = S(real(1), wi2), wj1 = S(real(1), wj2);
      ctb = bilin(wi1, wi2, wj1, wj2, ac2[at_ac2(jk, ik, kc, c.mdc, c.msc)], ac2[at_ac2(jk + 1, ik, kc, c.mdc, c.msc)],
                  ac2[at_ac2(jk, ik + 1, kc, c.mdc, c.msc)], ac2[at_ac2(jk + 1, ik + 1, kc, c.mdc, c.msc)]);
    }
    const real wv = D(M(ctb, cg), k);
    wk.wd[t] = wv;
    wk.cfd[2 * t] = static_cast<double>(wv);
    wk.cfd[2 * t + 1] = 0.0;
  });
  lane.barrier();
  int32_t ierr = fft::cfft2b(lane, c.plan_fd, wk.cfd, c.wsavd, wk.wfd);
  lane.barrier();
  if (ierr != 0) return kQcmErrFft;
  // BDISS (OPTG = 1): disqc = 0.5 * ( dpos + dneg ), bilinear in DISBK0 on the global computational grid
  auto interp = [&](real xc, real yc) -> real {
    bool outsid = false;
    int32_t ixg, iyg;
    real wi2, wj2;
    if (xc <= real(0)) {
      ixg = 1;
      wi2 = real(0);
      if (xc < real(-0.1f)) outsid = true;
    } else if (xc >= static_cast<real>(c.mxcgl - 1)) {
      ixg = c.mxcgl - 1;
      wi2 = real(1);
      if (xc > S(static_cast<real>(c.mxcgl), real(0.9f))) outsid = true;
    } else {
      ixg = static_cast<int32_t>(xc);
      wi2 = S(xc, static_cast<real>(ixg));
      ixg = ixg + 1;
    }
    if (yc <= real(0)) {
      iyg = 1;
      wj2 = real(0);
      if (yc < real(-0.1f)) outsid = true;
    } else if (yc >= static_cast<real>(c.mycgl - 1)) {
      iyg = c.mycgl - 1;
      wj2 = real(1);
      if (yc > S(static_cast<real>(c.mycgl), real(0.9f))) outsid = true;
    } else {
      iyg = static_cast<int32_t>(yc);
      wj2 = S(yc, static_cast<real>(iyg));
      iyg = iyg + 1;
    }
    const real wi1 = S(real(1), wi2), wj1 = S(real(1), wj2);
    if (outsid) {
      lane_wit(lane, kWBdissOutsid);
      return real(0);
    }
    lane_wit(lane, kWBdissInside);
    auto kg = [&](int32_t ix1, int32_t iy1) -> int32_t {
      return c.kgrpgl[static_cast<int64_t>(ix1 - 1) + static_cast<int64_t>(c.mxcgl) * (iy1 - 1)];
    };
    return bilin(wi1, wi2, wj1, wj2, c.disbk0[kg(ixg, iyg) - 1], c.disbk0[kg(ixg, iyg + 1) - 1],
                 c.disbk0[kg(ixg + 1, iyg) - 1], c.disbk0[kg(ixg + 1, iyg + 1) - 1]);
  };
  lane.for_bins(pd, [&](int32_t t) {
    const int32_t iyd = t % myd + 1, ixd = t / myd + 1;
    const real hx = M(real(0.5f), c.xpd[ixd - 1]);
    const real hy = M(real(0.5f), c.ypd[iyd - 1]);
    real xx = A(p.xp, hx), yy = A(p.yp, hy);
    real xc = D(A(M(S(xx, c.xpc), c.cospc), M(S(yy, c.ypc), c.sinpc)), c.dx);
    real yc = D(A(-M(S(xx, c.xpc), c.sinpc), M(S(yy, c.ypc), c.cospc)), c.dy);
    const real dpos = interp(xc, yc);
    xx = S(p.xp, hx);
    yy = S(p.yp, hy);
    xc = D(A(M(S(xx, c.xpc), c.cospc), M(S(yy, c.ypc), c.sinpc)), c.dx);
    yc = D(A(-M(S(xx, c.xpc), c.sinpc), M(S(yy, c.ypc), c.cospc)), c.dy);
    const real dneg = interp(xc, yc);
    wk.disqc[t] = M(real(0.5f), A(dpos, dneg));
  });
  lane.barrier();
  const int32_t ixnyq = mxd / 2 + 1, iynyq = myd / 2 + 1;
  const real disbk = wk.disqc[(iynyq - 1) + static_cast<int64_t>(myd) * (ixnyq - 1)];
  // product disqc(iyd,ixd) * cfd(iys,ixs) (fftshift permutation): re = dq*re - im*0, im = dq*im + re*0
  lane.for_bins(pd, [&](int32_t t) {
    const int32_t iyd = t % myd + 1, ixd = t / myd + 1;
    const int32_t ixs = ixd < ixnyq ? ixd + ixnyq - 1 + mxd % 2 : ixd - ixnyq + 1;
    const int32_t iys = iyd < iynyq ? iyd + iynyq - 1 + myd % 2 : iyd - iynyq + 1;
    const int64_t o = 2 * (static_cast<int64_t>(iys - 1) + static_cast<int64_t>(myd) * (ixs - 1));
    const double dq = static_cast<double>(wk.disqc[t]);
    const double cr = wk.cfd[o], ci = wk.cfd[o + 1];
    wk.cfd[o] = fd::sub_d(fd::mul_d(dq, cr), fd::mul_d(ci, 0.0));
    wk.cfd[o + 1] = fd::add_d(fd::mul_d(dq, ci), fd::mul_d(cr, 0.0));
  });
  lane.barrier();
  ierr = fft::cfft2f(lane, c.plan_fd, wk.cfd, c.wsavd, wk.wfd);
  lane.barrier();
  if (ierr != 0) return kQcmErrFft;
  lane.for_bins(pd, [&](int32_t t) { wk.disqc[t] = static_cast<real>(wk.cfd[2 * t]); });
  lane.barrier();
  const real dkx = D(S(c.kxd[mxd - 1], c.kxd[0]), static_cast<real>(mxd - 1));
  const real dky = D(S(c.kyd[myd - 1], c.kyd[0]), static_cast<real>(myd - 1));
  if (lane.leader()) {
    real sd = real(0), sw = real(0);
    for (int32_t t = 0; t < pd; ++t) sd = A(wk.disqc[t], sd);
    for (int32_t t = 0; t < pd; ++t) sw = A(wk.wd[t], sw);
    wk.scal[0] = M(M(dkx, sd), dky);
    wk.scal[1] = M(M(dkx, sw), dky);
    lane_lead_write(lane);
  }
  lane.barrier();
  lane_lanes_read_lead(lane);
  real varD = wk.scal[0];
  const real varW = wk.scal[1];
  // VARCHK: at most maxit = 2 rescalings while the dissipation variance is positive
  int32_t j = 0;
  while (varD > real(0) && j < 2) {
    j = j + 1;
    lane_wit(lane, kWSurfVarchkIter);
    lane.for_bins(pd, [&](int32_t t) {
      const real v = wk.disqc[t];
      if (v > real(0)) wk.disqc[t] = M(v, real(0.99f));
      else if (v < real(0)) wk.disqc[t] = M(v, real(1.01f));
    });
    lane.barrier();
    if (lane.leader()) {
      real sd = real(0);
      for (int32_t t = 0; t < pd; ++t) sd = A(wk.disqc[t], sd);
      wk.scal[0] = M(dky, M(dkx, sd));
      lane_lead_write(lane);
    }
    lane.barrier();
    lane_lanes_read_lead(lane);
    varD = wk.scal[0];
  }
  const bool keep = varD < real(0) && varW > real(0);
  lane_wit(lane, keep ? kWSurfKeep : kWSurfZero);
  lane.for_bins(pd, [&](int32_t t) {
    wk.disqc[t] = keep ? D(M(disbk, M(varW, wk.disqc[t])), varD) : real(0);
  });
  lane.barrier();
  // back to the (sigma, theta) grid
  lane.for_bins(nsp, [&](int32_t t) {
    const int32_t id = t % c.mdc + 1, is = t / c.mdc + 1;
    const real kw = kwave1[is - 1];
    const real kxl = M(kw, c.spcdir[(id - 1) + c.mdc * 1]);
    const real kyl = M(kw, c.spcdir[(id - 1) + c.mdc * 2]);
    const real ikb = D(S(kxl, c.kxd[0]), dkx);
    const real jkb = D(S(kyl, c.kyd[0]), dky);
    bool outsid = false;
    int32_t ik = 1, jk = 1;
    real wi2 = real(0), wj2 = real(0);
    broken_coord(ikb, mxd - 1, outsid, ik, wi2);
    broken_coord(jkb, myd - 1, outsid, jk, wj2);
    real ctb;
    if (outsid) {
      ctb = real(0);
    } else {
      const real wi1 = S(real(1), wi2), wj1 = S(real(1), wj2);
      auto dq = [&](int32_t jy, int32_t ix1) { return wk.disqc[(jy - 1) + static_cast<int64_t>(myd) * (ix1 - 1)]; };
      ctb = bilin(wi1, wi2, wj1, wj2, dq(jk, ik), dq(jk + 1, ik), dq(jk, ik + 1), dq(jk + 1, ik + 1));
    }
    memqb[t] = D(M(ctb, kw), cgo1[is - 1]);
  });
  lane.barrier();
  return kQcmOk;
}

// ---------------------------------------------------------------------------------------------------------
// FILQCM (SwanQCM.ftn90:3187-3340): add the QC source terms of the bins of the current sweep.
// imatra(MDC,MSC); redc0_4 = redc0(:,:,4); dissc0_2 = dissc0(:,:,2); plqcs/plwbrk = (:,:,IPTST) or nullptr.
// ---------------------------------------------------------------------------------------------------------
// Sweep-bin loop "DO IS = 1, ISSTOP; DO IDDUM = IDCMIN(IS), IDCMAX(IS); ID = MOD(IDDUM-1+MDC, MDC)+1".
// Bins are visited in parallel when every range covers at most MDC directions (each (ID,IS) once, so the
// per-bin operation sequence equals the serial one); a wider range visits a bin twice and then runs on the
// leader in the exact Fortran order.
template <class Lane, class F>
SWG_FN void for_sweep_bins(const Lane& lane, int32_t mdc, int32_t isstop, const int32_t* idcmin,
                           const int32_t* idcmax, F f) {
  bool wide = false;
  for (int32_t is = 1; is <= isstop; ++is) wide = wide || (idcmax[is - 1] - idcmin[is - 1] + 1 > mdc);
  if (!wide) {
    lane.for_bins(isstop * mdc, [&](int32_t t) {
      const int32_t is = t / mdc + 1;
      const int32_t iddum = idcmin[is - 1] + t % mdc;
      if (iddum > idcmax[is - 1]) return;
      f((iddum - 1 + mdc) % mdc + 1, is);
    });
  } else if (lane.leader()) {
    lane_wit(lane, kWSweepWide);
    for (int32_t is = 1; is <= isstop; ++is)
      for (int32_t iddum = idcmin[is - 1]; iddum <= idcmax[is - 1]; ++iddum) f((iddum - 1 + mdc) % mdc + 1, is);
  }
}

template <class Lane>
SWG_FN void filqcm(const Lane& lane, const QcmConst& c, int32_t isstop, const int32_t* idcmin, const int32_t* idcmax,
                   const real* memq, const real* memqb, real* imatra, real* redc0_4, real* dissc0_2, real* plqcs,
                   real* plwbrk) {
  using namespace detail;
  const bool surf = c.isurf > 0 && c.igen == 4;
  const int32_t mdc = c.mdc;
  if (c.iqcm > 0) {
    for_sweep_bins(lane, mdc, isstop, idcmin, idcmax, [&](int32_t id, int32_t is) {
      const int64_t o = static_cast<int64_t>(id - 1) + static_cast<int64_t>(mdc) * (is - 1);
      imatra[o] = A(imatra[o], memq[o]);
      if (c.testfl && plqcs) plqcs[o] = memq[o];
      redc0_4[o] = A(redc0_4[o], memq[o]);
    });
    lane.barrier();
  }
  if (surf) {
    for_sweep_bins(lane, mdc, isstop, idcmin, idcmax, [&](int32_t id, int32_t is) {
      const int64_t o = static_cast<int64_t>(id - 1) + static_cast<int64_t>(mdc) * (is - 1);
      imatra[o] = A(imatra[o], memqb[o]);
      if (c.testfl && plwbrk) plwbrk[o] = memqb[o];
      dissc0_2[o] = A(dissc0_2[o], memqb[o]);
    });
    lane.barrier();
  }
}

// QCSOURCE first-visit predicate ("calculate ... for all sweeps together", SwanQCM.ftn90:1352-1355, 1376-1379)
SWG_FN bool qc_first_visit(int32_t swpdir, int32_t ix, int32_t iy, int32_t mxc) {
  return swpdir == 1 || (swpdir == 2 && ix == 1) || (swpdir == 3 && iy == 1) || (swpdir == 4 && (ix == mxc && iy == 1));
}

// Matrix / output coefficient views of one QCSOURCE call (MDISP, MGENR, MREDS planes of MDC*MSC each).
struct QcmMats {
  real* imatra = nullptr;
  real* imatda = nullptr;
  real* dissc0 = nullptr;
  real* dissc1 = nullptr;
  int32_t mdisp = 0;
  real* genc0 = nullptr;
  real* genc1 = nullptr;
  int32_t mgenr = 0;
  real* redc0 = nullptr;
  real* redc1 = nullptr;
  int32_t mreds = 0;
  real* plqcs = nullptr;   // (MDC,MSC) of IPTST or nullptr
  real* plwbrk = nullptr;  // (MDC,MSC) of IPTST or nullptr
};

// SSURF scalars (ETOT, HM, QB, SMEBRK, KTETA) of the point.
struct QcmSurfIn {
  real etot = real(0), hm = real(0), qb = real(0), smebrk = real(0), kteta = real(0);
};

// Read-only field and sweep-range views of one QCSOURCE call (keeps CUDA ABI call frames at 0 bytes).
struct QcmFields {
  const real* ac2 = nullptr;
  const real* dep2 = nullptr;
  const real* ux2 = nullptr;
  const real* uy2 = nullptr;
  const real* kwave1 = nullptr;
  const real* cgo1 = nullptr;
  const int32_t* idcmin = nullptr;
  const int32_t* idcmax = nullptr;
  int32_t isstop = 0;
};

// QCSOURCE (SwanQCM.ftn90:1165-1415) for one (point, sweep). memqcm_pt / memqcb_pt = the point's planes of
// MEMQCM / MEMQCB; disbk1_pt receives DISBK1(KCGRD(1)) when it is written. Returns status bits.
// Force-inlined on CUDA so stateless `const Lane&` never materialises an 8-byte ABI call-frame slot.
template <class Lane>
#if defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
int32_t qcsource(const Lane& lane, const QcmConst& c, const QcmPoint& p, int32_t iter, int32_t swpdir,
                 const QcmFields& f, const QcmSurfIn& sin, const QcmMats& mt, const QcmWork& wk,
                 real* memqcm_pt, real* memqcb_pt, real* disbk1_pt) {
  using namespace detail;
  const int32_t nsp = c.mdc * c.msc;
  const bool first = qc_first_visit(swpdir, p.ix, p.iy, c.mxc);
  // Uniform CTA pre-check of every active grid/option descriptor BEFORE any output writes (Pass-1 A1 fix).
  int32_t pre_err = kQcmOk;
  if (c.igen == 4 && c.isurf > 0) {
    if (!(c.isurf == 1 || c.isurf == 2 || c.isurf == 3 || c.isurf == 7) || c.ifrsrf != 0)
      pre_err |= kQcmUnsupportedSurf;
    if (first && iter > 1 && c.optg != 1) pre_err |= kQcmUnsupportedOptg;
  }
  if (c.iqcm > 0 && first) {
    if (c.optg == 5) pre_err |= kQcmUnsupportedOptg;
    if (c.iqcm == 1 && (c.g_depth.igtype != 1 || (c.varwlv && c.g_wlev.igtype != 1)))
      pre_err |= kQcmUnsupportedIgtype;
    if (c.icur == 1 && (c.g_ux.igtype != 1 || c.g_uy.igtype != 1))
      pre_err |= kQcmUnsupportedIgtype;
    if (c.propsl != 1 && c.propsl != 2) pre_err |= kQcmUndefinedPropsl;
  }
  if (pre_err != kQcmOk) return pre_err;
  int32_t status = kQcmOk;
  if (c.igen == 4) {
    lane.for_bins(nsp, [&](int32_t t) {
      if (c.optg != 5) {
        mt.imatra[t] = real(0);
        mt.imatda[t] = real(0);
      }
      for (int32_t q = 0; q < mt.mdisp; ++q) { mt.dissc0[t + q * nsp] = real(0); mt.dissc1[t + q * nsp] = real(0); }
      for (int32_t q = 0; q < mt.mgenr; ++q) { mt.genc0[t + q * nsp] = real(0); mt.genc1[t + q * nsp] = real(0); }
      for (int32_t q = 0; q < mt.mreds; ++q) { mt.redc0[t + q * nsp] = real(0); mt.redc1[t + q * nsp] = real(0); }
    });
    lane.barrier();
    if (c.isurf > 0) {
      if (!(c.isurf == 1 || c.isurf == 2 || c.isurf == 3 || c.isurf == 7) || c.ifrsrf != 0)
        return status | kQcmUnsupportedSurf;
      // SSURF (swancom2.ftn:1779-2210): ISURF = 1, 2, 3, 7 share the WS/SbrD branch (FMEAN = SMEBRK; QB, HM,
      // KTETA are inputs) of phys/ssurf.h; IFRSRF = 0 (FRFAC = 1). Other variants fail closed. GEN4 reset:
      // IF ( IGEN.EQ.4 .AND. ITER.GT.1 ) TEMP1 = TEMP2 = 0 (swancom2.ftn:2179-2182)
      SurfScalars ss = ssurf_scalars(sin.etot, sin.hm, sin.qb, sin.smebrk, sin.kteta, c.psurf1, c.pi);
      if (iter > 1) {
        lane_wit(lane, kWSrcGen4Reset);
        ss.temp1 = 0.0;
        ss.temp2 = 0.0;
      }
      real* dissc0_2 = mt.dissc0 + nsp;  // DISSC0(:,:,2)
      real* dissc1_2 = mt.dissc1 + nsp;
      const int32_t kc = p.kcgrd[0];
      for_sweep_bins(lane, c.mdc, f.isstop, f.idcmin, f.idcmax, [&](int32_t id, int32_t is) {
        const int64_t o = static_cast<int64_t>(id - 1) + static_cast<int64_t>(c.mdc) * (is - 1);
        ssurf_bin(ss, f.ac2[at_ac2(id, is, kc, c.mdc, c.msc)], mt.imatra[o], mt.imatda[o], dissc0_2[o], dissc1_2[o]);
        if (c.testfl && mt.plwbrk) mt.plwbrk[o] = static_cast<real>(fd::sub_d(ss.temp1, ss.temp2));
      });
      lane.barrier();
      if (first) {
        if (lane.leader()) *disbk1_pt = ss.disbk;
        lane.barrier();
        if (iter > 1) lane_wit(lane, kWSrcSurfCall);
        if (iter > 1) status |= swqcsurf(lane, c, p, f.ac2, f.dep2, f.kwave1, f.cgo1, wk, memqcb_pt);
        if (status & (kQcmErrFft | kQcmUnsupportedOptg)) return status;
      }
    }
  }
  if (c.iqcm > 0 && first) {
    lane_wit(lane, kWSrcFirst);
    if (c.iqcm == 1) status |= swqcdft(lane, c, p, f.dep2, f.kwave1, f.cgo1, wk, wk.sigft, wk.cgft);
    if (c.icur == 1) status |= swqcuft(lane, c, p, f.dep2, f.ux2, f.uy2, wk, wk.uxft, wk.uyft);
    if (status != kQcmOk) return status;
    status |= swqcwig(lane, c, p, f.ac2, f.dep2, wk.w, wk.dwdx, wk.dwdy);
    if (status != kQcmOk) return status;
    swqcscat(lane, c, p, wk.w, wk.dwdx, wk.dwdy, wk.sigft, wk.cgft, wk.uxft, wk.uyft, f.dep2, f.kwave1, f.cgo1, wk.arr,
             memqcm_pt);
  }
  filqcm(lane, c, f.isstop, f.idcmin, f.idcmax, memqcm_pt, memqcb_pt, mt.imatra, mt.redc0 + 3 * nsp, mt.dissc0 + nsp,
         mt.plqcs, mt.plwbrk);
  return status;
}

template <class Lane>
SWG_FN int32_t qcsource(const Lane& lane, const QcmConst& c, const QcmPoint& p, int32_t iter, int32_t swpdir,
                        const real* ac2, const real* dep2, const real* ux2, const real* uy2, const real* kwave1,
                        const real* cgo1, int32_t isstop, const int32_t* idcmin, const int32_t* idcmax,
                        const QcmSurfIn& sin, const QcmMats& mt, const QcmWork& wk, real* memqcm_pt, real* memqcb_pt,
                        real* disbk1_pt) {
  const QcmFields f{ac2, dep2, ux2, uy2, kwave1, cgo1, idcmin, idcmax, isstop};
  return qcsource(lane, c, p, iter, swpdir, f, sin, mt, wk, memqcm_pt, memqcb_pt, disbk1_pt);
}

}  // namespace qcm
}  // namespace phys
}  // namespace swg
