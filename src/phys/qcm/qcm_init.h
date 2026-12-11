// SWAN 41.51 SWQCINIT (SwanQCM.ftn90:83-695): host-side set-up of the quasi-coherent wave-number space, the coherent
// scattering region, the surf-breaking lag grids and the FFT work-array sizes (lane stage2-qcm-gen4, M-S2D).
// Runs once per COMPUTE on the host (serial: SWREDUCE is the identity); the device consumes the result through
// QcmConst (qcm.h) and the cfft2i tables (qcm_fft.h).
//
// Operation order follows the GIMPLE of a byte-identical recompile of the pinned object (gfortran 14.3 -O):
//   m0 = (FRINTF*m0)*DDIR; ebk = (((0.5*DDIR)*cg)*sig)*ebk; km = (0.5*km)/m0; sd = sqrt((0.5*sd)/m0)
//   FLOOR / CEILING = truncation + one-step correction; NINT = iroundf (round half away from zero)
//   log(2.) is folded to 0x3f317218 (0.693147182464599609375); log(float(n)) is logf (bit-exact port).
// Transcendentals use the bit-exact glibc 2.44 ports (math/strict.h sinf/logf, qcm_math.h cosf/sinhf) so the set-up
// is host-libm independent. MIN/MAX are MIN_EXPR/MAX_EXPR (no NaN reaches them on a valid case).
// Not reproduced: PRINT/PRTEST messages (msgerr levels are reported as flags), MPI reductions.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

#include "core/fn.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/qcm/qcm_math.h"

namespace swg {
namespace phys {
namespace qcm {

struct QcmInitIn {
  int32_t mdc = 0, msc = 0, mcgrd = 0;
  int32_t nbgrpt = 0;
  const int32_t* bgridp = nullptr;  // BGRIDP(6*NBGRPT)
  const real* ac2 = nullptr;        // AC2(MDC,MSC,MCGRD)
  const real* dep2 = nullptr;       // COMPDA(:,JDP2), MCGRD values
  const real* spcsig = nullptr;     // SPCSIG(MSC)
  const real* spcdir = nullptr;     // SPCDIR(MDC,6)
  real frintf = real(0), ddir = real(0), grav = real(9.81f), depmin = real(0.05f), pi = real(0), pi2 = real(0);
  bool fulcir = true;
  real pscat[7] = {real(1), real(99999.0f), real(0), real(0), real(0), real(0), real(1)};
  int32_t mkxc = -1, mkyc = -1;  // SwanQCM mkxc/mkyc as set by the SCAT command (-1 = from WIDTH rfac)
  int32_t isurf = 0, igen = 3;
  real pnums2 = real(0);
};

struct QcmInitOut {
  real kmean = real(0), sdev = real(0), hsi = real(0);
  real pnums2 = real(0);  // PNUMS(2) * hsi
  real kxmin = real(0), kymin = real(0), kxlen = real(0), kylen = real(0), dkx = real(0), dky = real(0);
  real clen = real(0), qmax = real(0), dxps = real(0);
  int32_t mkxc = 0, mkyc = 0, ncoz = 0, mxd = 0, myd = 0;  // mxd/myd after the final "+ 1"
  int32_t lensav = 0, lensvd = 0, lenwft = 0, lenwfd = 0;
  std::vector<real> kx, ky, xpsc, xpd, ypd, kxd, kyd;  // xpd..kyd only for ISURF > 0 and IGEN = 4
  bool sdev_missing = false;  // MSGERR 3 'unable to compute standard deviation of incoming spectra'
  bool too_coarse = false;    // MSGERR 1 'spectral space too coarse ...'
  bool qmax_raised = false;   // MSGERR 1 'range of the QC convolution integral too small ...'
};

namespace init_detail {

inline real min_expr(real a, real b) { return a < b ? a : b; }
inline real max_expr(real a, real b) { return a > b ? a : b; }
inline int32_t f_floor(real x) {
  const int32_t i = static_cast<int32_t>(x);
  return static_cast<real>(i) <= x ? i : i - 1;
}
inline int32_t f_ceiling(real x) {
  const int32_t i = static_cast<int32_t>(x);
  return static_cast<real>(i) >= x ? i : i + 1;
}
inline int32_t f_nint(real x) { return static_cast<int32_t>(std::lround(x)); }

// KSCIP1 (swanser.ftn:558-725), K and CG only
inline void kscip1(int32_t mmt, const real* sig, real d, real grav, real* k, real* cg) {
  const real rootdg = std::sqrt(d / grav);
  const real wgd = rootdg * grav;
  for (int32_t is = 0; is < mmt; ++is) {
    const real snd = sig[is] * rootdg;
    if (snd >= real(2.5f)) {
      k[is] = sig[is] * sig[is] / grav;
      cg[is] = real(0.5f) * grav / sig[is];
    } else if (snd < real(1.e-6f)) {
      k[is] = snd / d;
      cg[is] = wgd;
    } else {
      const real snd2 = snd * snd;
      const real s2 = snd2 * snd2;
      const real s3 = s2 * snd2;
      const real s4 = s2 * s2;
      const real poly = real(1.0f) + real(0.666f) * snd2 + real(0.445f) * s2 - real(0.105f) * s3 + real(0.272f) * s4;
      const real c = std::sqrt(grav * d / (snd2 + real(1.0f) / poly));
      k[is] = sig[is] / c;
      const real knd = k[is] * d;
      const real fac1 = real(2.0f) * knd / mathq::sinhf(real(2.0f) * knd);
      const real n = real(0.5f) * (real(1.0f) + fac1);
      cg[is] = n * c;
    }
  }
}

}  // namespace init_detail

inline QcmInitOut swqcinit(const QcmInitIn& in) {
  using namespace init_detail;
  QcmInitOut o;
  const int32_t mdc = in.mdc, msc = in.msc;
  auto ac2 = [&](int32_t id, int32_t is, int32_t ic) -> real {
    return in.ac2[static_cast<int64_t>(id - 1) + static_cast<int64_t>(mdc) * ((is - 1) + static_cast<int64_t>(msc) * (ic - 1))];
  };
  real kmean = real(-9999.0f), sdev = real(9999.0f), hsi = real(-9999.0f);
  std::vector<real> k(static_cast<size_t>(msc)), cg(static_cast<size_t>(msc)), ebk(static_cast<size_t>(msc));
  for (int32_t ib = 1; ib <= in.nbgrpt; ++ib) {
    const int32_t ic = in.bgridp[6 * ib - 6];
    if (in.bgridp[6 * ib - 5] != 1) continue;
    real m0 = real(0);
    for (int32_t is = 1; is <= msc; ++is) {
      const real fac = in.spcsig[is - 1] * in.spcsig[is - 1];
      for (int32_t id = 1; id <= mdc; ++id) m0 = m0 + fac * ac2(id, is, ic);
    }
    m0 = m0 * in.frintf * in.ddir;
    if (!(m0 != real(0))) continue;
    const real hi = m0 > real(0) ? real(4.0f) * std::sqrt(m0) : real(0);
    hsi = max_expr(hi, hsi);
    const real dp = in.dep2[ic - 1];
    kscip1(msc, in.spcsig, dp, in.grav, k.data(), cg.data());
    for (int32_t is = 1; is <= msc; ++is) {
      real e = real(0);
      for (int32_t id = 1; id <= mdc - 1; ++id) e = e + ac2(id, is, ic) + ac2(id + 1, is, ic);
      const size_t idx = static_cast<size_t>(is - 1);
      ebk[idx] = real(0.5f) * in.ddir * cg[idx] * in.spcsig[is - 1] * e;
    }
    real km = real(0);
    for (int32_t is = 1; is <= msc - 1; ++is) {
      const size_t i0 = static_cast<size_t>(is - 1), i1 = static_cast<size_t>(is);
      km = km + (k[i1] - k[i0]) * (k[i0] * ebk[i0] + k[i1] * ebk[i1]);
    }
    km = real(0.5f) * km / m0;
    kmean = max_expr(km, kmean);
    real sd = real(0);
    for (int32_t is = 1; is <= msc - 1; ++is) {
      const size_t i0 = static_cast<size_t>(is - 1), i1 = static_cast<size_t>(is);
      const real a = k[i0] - km, b = k[i1] - km;
      sd = sd + (k[i1] - k[i0]) * ((a * a) * ebk[i0] + (b * b) * ebk[i1]);
    }
    sd = std::sqrt(real(0.5f) * sd / m0);
    sdev = min_expr(sd, sdev);
  }
  if (!(sdev != real(9999.0f))) o.sdev_missing = true;
  o.kmean = kmean;
  o.sdev = sdev;
  o.hsi = hsi;
  o.pnums2 = in.pnums2 * hsi;
  real kxmin = in.pscat[2], kymin = in.pscat[3], kxlen = in.pscat[4], kylen = in.pscat[5];
  const real rfac = in.pscat[6];
  if (!(kxlen != real(0)) && !(kylen != real(0))) {
    real hmin = real(99999.0f), hmax = real(-99999.0f);
    for (int32_t ic = 1; ic <= in.mcgrd; ++ic) {
      const real dp = in.dep2[ic - 1];
      if (dp > in.depmin) {
        hmin = min_expr(dp, hmin);
        hmax = max_expr(dp, hmax);
      }
    }
    real kk[1], cc[1];
    kscip1(1, &in.spcsig[msc - 1], hmax, in.grav, kk, cc);
    const real kmax = kk[0];
    const real pi = in.pi, pi2 = in.pi2;
    real kxmax = real(0), kymax = real(0);
    if (in.fulcir) {
      kxmin = -kmax;
      kxmax = kmax;
      kymin = -kmax;
      kymax = kmax;
    } else {
      real dir1 = in.spcdir[0];
      real dir2 = in.spcdir[mdc - 1];
      dir1 = dir1 - pi2 * static_cast<real>(f_floor(dir1 / pi2));
      dir2 = dir2 - pi2 * static_cast<real>(f_floor(dir2 / pi2));
      if (dir1 > real(0) && !(dir1 > real(0.5f) * pi)) {
        kxmax = kmax * mathq::cosf(dir1);
        kymax = kmax;
        if (dir2 < pi) {
          kxmin = -(kmax * mathq::cosf(pi - dir2));
          kymin = real(0);
        } else if (dir2 < real(1.5f) * pi) {
          kxmin = -kmax;
          kymin = -(kmax * mathq::cosf(real(1.5f) * pi - dir2));
        } else {
          kxmax = max_expr(kxmax, kmax * mathq::cosf(dir2));
          kxmin = -kmax;
          kymin = -kmax;
        }
      } else if (dir1 > real(0.5f) * pi && !(dir1 > pi)) {
        kxmin = -kmax;
        kymax = kmax * mathq::cosf(real(0.5f) * pi - dir1);
        if (dir2 < real(1.5f) * pi) {
          kxmax = real(0);
          kymin = -(kmax * mathq::cosf(real(1.5f) * pi - dir2));
        } else if (dir2 < pi2) {
          kxmax = kmax * mathq::cosf(dir2);
          kymin = -kmax;
        } else {
          kymax = max_expr(kymax, kmax * swg::math::strict::sinf(dir2));
          kxmax = kmax;
          kymin = -kmax;
        }
      } else if (dir1 > pi && !(dir1 > real(1.5f) * pi)) {
        kxmin = -(kmax * mathq::cosf(pi - dir1));
        kymin = -kmax;
        if (dir2 < pi2) {
          kxmax = kmax * mathq::cosf(dir2);
          kymax = real(0);
        } else if (dir2 < real(0.5f) * pi) {
          kxmax = kmax;
          kymax = kmax * swg::math::strict::sinf(dir2);
        } else {
          kxmin = min_expr(kxmin, -(kmax * mathq::cosf(pi - dir2)));
          kxmax = kmax;
          kymax = kmax;
        }
      } else if (dir1 > real(1.5f) * pi && !(dir1 > pi2)) {
        kxmax = kmax;
        kymin = -(kmax * mathq::cosf(real(1.5f) * pi - dir1));
        if (dir2 < real(0.5f) * pi) {
          kxmin = real(0);
          kymax = kmax * swg::math::strict::sinf(dir2);
        } else if (dir2 < pi) {
          kxmin = -(kmax * mathq::cosf(pi - dir2));
          kymax = kmax;
        } else {
          kymin = min_expr(kymin, -(kmax * mathq::cosf(real(1.5f) * pi - dir2)));
          kxmin = -kmax;
          kymax = kmax;
        }
      }
    }
    kxlen = kxmax - kxmin;
    kylen = kymax - kymin;
  }
  real dkx, dky;
  int32_t mkxc, mkyc;
  if (in.mkxc == -1 && in.mkyc == -1) {
    dkx = sdev / rfac;
    dky = sdev / rfac;
    mkxc = 1 + f_nint(kxlen / dkx);
    mkyc = 1 + f_nint(kylen / dky);
  } else {
    dkx = kxlen / static_cast<real>(in.mkxc);
    dky = kylen / static_cast<real>(in.mkyc);
    mkxc = in.mkxc + 1;
    mkyc = in.mkyc + 1;
  }
  if (dkx > sdev || dky > sdev) o.too_coarse = true;
  o.kx.resize(static_cast<size_t>(mkxc > 0 ? mkxc : 0));
  o.ky.resize(static_cast<size_t>(mkyc > 0 ? mkyc : 0));
  if (mkxc > 0) {
    o.kx[0] = kxmin;
    for (int32_t i = 2; i <= mkxc; ++i) o.kx[static_cast<size_t>(i - 1)] = o.kx[static_cast<size_t>(i - 2)] + dkx;
  }
  if (mkyc > 0) {
    o.ky[0] = kymin;
    for (int32_t i = 2; i <= mkyc; ++i) o.ky[static_cast<size_t>(i - 1)] = o.ky[static_cast<size_t>(i - 2)] + dky;
  }
  const real dmax = max_expr(dkx, dky);
  const real clen = in.pi2 / dmax;
  const real alfa = in.pscat[0], qmu = in.pscat[1];
  real qmax = min_expr(qmu, alfa * kmean) / dmax;
  if (qmax < real(2.0f)) {
    o.qmax_raised = true;
    qmax = real(2.0f);
  }
  const int32_t ncoz = 2 * f_floor(static_cast<real>(f_ceiling(qmax)) * real(0.5f));
  const real dxps = clen / static_cast<real>(ncoz) * real(0.5f);
  o.xpsc.resize(static_cast<size_t>(ncoz > 0 ? ncoz : 0));
  if (ncoz > 0) {
    o.xpsc[0] = -clen / real(4.0f);
    for (int32_t j = 2; j <= ncoz; ++j) o.xpsc[static_cast<size_t>(j - 1)] = o.xpsc[static_cast<size_t>(j - 2)] + dxps;
  }
  int32_t mxd = 0, myd = 0;
  if (in.isurf > 0 && in.igen == 4) {
    mxd = 2 * f_floor((kxmin + kxlen) / dkx);
    myd = 2 * f_floor((kymin + kylen) / dky);
    const real dxd = in.pi2 / (static_cast<real>(mxd) * dkx);
    const real dyd = in.pi2 / (static_cast<real>(myd) * dky);
    const size_t nx = static_cast<size_t>(mxd + 1 > 0 ? mxd + 1 : 0), ny = static_cast<size_t>(myd + 1 > 0 ? myd + 1 : 0);
    o.xpd.resize(nx);
    o.kxd.resize(nx);
    o.ypd.resize(ny);
    o.kyd.resize(ny);
    for (int32_t i = 1; i <= mxd + 1; ++i) {
      const real f = static_cast<real>((i - 1) + mxd / -2);
      o.xpd[static_cast<size_t>(i - 1)] = f * dxd;
      o.kxd[static_cast<size_t>(i - 1)] = f * dkx;
    }
    for (int32_t i = 1; i <= myd + 1; ++i) {
      const real f = static_cast<real>((i - 1) + myd / -2);
      o.ypd[static_cast<size_t>(i - 1)] = f * dyd;
      o.kyd[static_cast<size_t>(i - 1)] = f * dky;
    }
  }
  mxd = mxd + 1;
  myd = myd + 1;
  const real ln2 = swg::math::detail::u32_to_f32(0x3f317218u);  // log(2.) folded by gfortran
  auto ilog2 = [&](int32_t n) { return static_cast<int32_t>(swg::math::strict::logf(static_cast<real>(n)) / ln2); };
  o.lenwft = 2 * (ncoz * ncoz);
  o.lensav = 2 * (2 * ncoz + ilog2(ncoz) + 4);
  o.lenwfd = 2 * (mxd * myd);
  o.lensvd = 2 * mxd + ilog2(mxd) + 2 * myd + ilog2(myd) + 8;
  o.kxmin = kxmin;
  o.kymin = kymin;
  o.kxlen = kxlen;
  o.kylen = kylen;
  o.dkx = dkx;
  o.dky = dky;
  o.clen = clen;
  o.qmax = qmax;
  o.dxps = dxps;
  o.mkxc = mkxc;
  o.mkyc = mkyc;
  o.ncoz = ncoz;
  o.mxd = mxd;
  o.myd = myd;
  return o;
}

}  // namespace qcm
}  // namespace phys
}  // namespace swg
