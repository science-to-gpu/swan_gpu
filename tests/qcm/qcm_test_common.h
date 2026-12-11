// Shared deterministic fixture builders, bit-exact comparators, and verbatim Fortran bridge sync
// helpers for tests/qcm/test_qcm_cpu.cpp and tests/qcm/test_qcm_cuda.cu (lane stage2-qcm-gen4, M-S2D).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "phys/qcm/qcm.h"
#include "phys/qcm/qcm_fft.h"
#include "phys/qcm/qcm_init.h"
#include "qcm_ref.h"

namespace swg_qcm_test {

namespace qcm = swg::phys::qcm;
namespace qfft = swg::phys::qcm::fft;
namespace ref = swg_qcm_ref;

inline uint32_t f2u(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

inline uint64_t d2u(double v) {
  uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

struct DiffInfo {
  uint64_t count = 0;
  int64_t first_idx = -1;
  uint64_t first_got = 0;
  uint64_t first_ref = 0;
};

inline DiffInfo diff_f32(const float* got, const float* expected, int64_t n) {
  DiffInfo d;
  for (int64_t i = 0; i < n; ++i) {
    const uint32_t g = f2u(got[i]);
    const uint32_t e = f2u(expected[i]);
    if (g != e) {
      if (d.count == 0) {
        d.first_idx = i;
        d.first_got = g;
        d.first_ref = e;
      }
      ++d.count;
    }
  }
  return d;
}

inline DiffInfo diff_f64(const double* got, const double* expected, int64_t n) {
  DiffInfo d;
  for (int64_t i = 0; i < n; ++i) {
    const uint64_t g = d2u(got[i]);
    const uint64_t e = d2u(expected[i]);
    if (g != e) {
      if (d.count == 0) {
        d.first_idx = i;
        d.first_got = g;
        d.first_ref = e;
      }
      ++d.count;
    }
  }
  return d;
}

// Deterministic simple PRNG (splitmix64) for reproducible non-trivial spectral/FFT/grid fields.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next_u64() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform_d(double lo, double hi) {
    const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * u;
  }
  float uniform_f(float lo, float hi) { return static_cast<float>(uniform_d(lo, hi)); }
};

struct HostWork {
  std::vector<float> w, dwdx, dwdy, arr, sigft, cgft, uxft, uyft, dz, disqc, wd, scal;
  std::vector<double> cft, rft, sft, wft, cfd, wfd;

  void resize(const qcm::QcmWorkSizes& sz) {
    auto n = [](int64_t k) -> size_t { return static_cast<size_t>(k > 0 ? k : 1); };
    w.assign(n(sz.w), 0.0f);
    dwdx.assign(n(sz.plane), 0.0f);
    dwdy.assign(n(sz.plane), 0.0f);
    arr.assign(n(sz.plane), 0.0f);
    sigft.assign(n(sz.sig), 0.0f);
    cgft.assign(n(sz.sig), 0.0f);
    uxft.assign(n(sz.cplx4), 0.0f);
    uyft.assign(n(sz.cplx4), 0.0f);
    cft.assign(n(sz.cft), 0.0);
    rft.assign(n(sz.rft), 0.0);
    sft.assign(n(sz.rft), 0.0);
    wft.assign(n(sz.wft), 0.0);
    dz.assign(n(sz.dz), 0.0f);
    cfd.assign(n(sz.cfd), 0.0);
    wfd.assign(n(sz.wfd), 0.0);
    disqc.assign(n(sz.dgrid), 0.0f);
    wd.assign(n(sz.dgrid), 0.0f);
    scal.assign(4u, 0.0f);
  }

  qcm::QcmWork view() {
    qcm::QcmWork v;
    v.w = w.data();
    v.dwdx = dwdx.data();
    v.dwdy = dwdy.data();
    v.arr = arr.data();
    v.sigft = sigft.data();
    v.cgft = cgft.data();
    v.uxft = uxft.data();
    v.uyft = uyft.data();
    v.cft = cft.data();
    v.rft = rft.data();
    v.sft = sft.data();
    v.wft = wft.data();
    v.dz = dz.data();
    v.cfd = cfd.data();
    v.wfd = wfd.data();
    v.disqc = disqc.data();
    v.wd = wd.data();
    v.scal = scal.data();
    return v;
  }
};

struct QcmFixture {
  // Scalar parameters
  int32_t mdc = 16, msc = 8, mxc = 10, myc = 8, mcgrd = 81;
  int32_t propsl = 2, optg = 1, igen = 4, iqcm = 1, isurf = 1, ifrsrf = 0, icur = 1;
  int32_t testfl = 1, nptst = 2, iptst = 2;
  int32_t mkxc = 12, mkyc = 10, ncoz = 8, mxd = 9, myd = 7;
  int32_t lensav = 0, lensvd = 0, lenwft = 0, lenwfd = 0;
  int32_t mxcgl = 10, mycgl = 8, mcgrdgl = 81;
  int32_t varwlv = 0, fulcir = 0, nbgrpt = 0;
  float grav = 9.81f, depmin = 0.05f, frintf = 0.1f, ddir = 0.0f;
  float pi = 3.14159265358979323846f;
  float pi2 = 6.28318530717958647692f;
  float wlev = 0.25f, cosvc = 0.9659258f, sinvc = 0.25881904f, pnums18 = 0.0f;
  float xpc = 0.0f, ypc = 0.0f, cospc = 1.0f, sinpc = 0.0f, dx = 25.0f, dy = 25.0f;
  float psurf1 = 1.0f, pnums2 = 0.05f;
  float pscat[7] = {1.0f, 99999.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.5f};

  qcm::QcmPoint pt{};
  qcm::QcmSurfIn sin{};

  // Spectral & QCM axes
  std::vector<float> spcsig, spcdir, kx, ky, xpsc, xpd, ypd, kxd, kyd;
  std::vector<double> wsave, wsavd;
  qfft::Fft2Plan plan_ft{}, plan_fd{};

  // Input grids (DEPTH=1, UX=2, UY=3, WLEVL=7)
  struct InGridOwn {
    int32_t igtype = 1, mxg = 10, myg = 8;
    float xpg = 0.0f, ypg = 0.0f, cospg = 1.0f, sinpg = 0.0f, dxg = 25.0f, dyg = 25.0f, excfld = -999.0f;
    std::vector<float> arr;
    qcm::InGrid view() const {
      qcm::InGrid g;
      g.igtype = igtype;
      g.mxg = mxg;
      g.myg = myg;
      g.xpg = xpg;
      g.ypg = ypg;
      g.cospg = cospg;
      g.sinpg = sinpg;
      g.dxg = dxg;
      g.dyg = dyg;
      g.excfld = excfld;
      g.arr = arr.data();
      return g;
    }
  } g_depth, g_ux, g_uy, g_wlev;

  // Grid & global fields
  std::vector<float> xcg, ycg, dep2, ux2, uy2, ac2, disbk0, disbk1;
  std::vector<int32_t> kgrpgl;
  // kwave/cgo: (msc, kSwanMicmax) column-major; column 0 is kwave1/cgo1
  std::vector<float> kwave_full, cgo_full;
  std::vector<int32_t> idcmin, idcmax;
  int32_t isstop = 8;

  void rebuild_fft_plans() {
    lensav = 2 * ncoz + qfft::ilog2_fftpack(ncoz) + 2 * ncoz + qfft::ilog2_fftpack(ncoz) + 8;
    lenwft = 2 * ncoz * ncoz;
    wsave.assign(static_cast<size_t>(lensav), 0.0);
    int32_t ier = qfft::cfft2i(ncoz, ncoz, wsave.data(), lensav);
    if (ier != 0) std::fprintf(stderr, "FATAL: cfft2i(ft) ier=%d\n", ier);
    plan_ft = qfft::fft2_plan(ncoz, ncoz, ncoz, lensav, lenwft);

    lensvd = 2 * myd + qfft::ilog2_fftpack(myd) + 2 * mxd + qfft::ilog2_fftpack(mxd) + 8;
    lenwfd = 2 * myd * mxd;
    wsavd.assign(static_cast<size_t>(lensvd), 0.0);
    ier = qfft::cfft2i(myd, mxd, wsavd.data(), lensvd);
    if (ier != 0) std::fprintf(stderr, "FATAL: cfft2i(fd) ier=%d\n", ier);
    plan_fd = qfft::fft2_plan(myd, myd, mxd, lensvd, lenwfd);
  }

  qcm::QcmConst make_const() const {
    qcm::QcmConst c;
    c.mdc = mdc;
    c.msc = msc;
    c.mxc = mxc;
    c.myc = myc;
    c.grav = grav;
    c.depmin = depmin;
    c.frintf = frintf;
    c.ddir = ddir;
    c.pi = pi;
    c.propsl = propsl;
    c.optg = optg;
    c.igen = igen;
    c.iqcm = iqcm;
    c.isurf = isurf;
    c.ifrsrf = ifrsrf;
    c.icur = icur;
    c.testfl = testfl;
    c.mkxc = mkxc;
    c.mkyc = mkyc;
    c.ncoz = ncoz;
    c.mxd = mxd;
    c.myd = myd;
    c.kx = kx.data();
    c.ky = ky.data();
    c.xpsc = xpsc.data();
    c.xpd = xpd.data();
    c.ypd = ypd.data();
    c.kxd = kxd.data();
    c.kyd = kyd.data();
    c.spcsig = spcsig.data();
    c.spcdir = spcdir.data();
    c.plan_ft = plan_ft;
    c.plan_fd = plan_fd;
    c.wsave = wsave.data();
    c.wsavd = wsavd.data();
    c.g_depth = g_depth.view();
    c.g_ux = g_ux.view();
    c.g_uy = g_uy.view();
    c.g_wlev = g_wlev.view();
    c.wlev = wlev;
    c.varwlv = varwlv;
    c.cosvc = cosvc;
    c.sinvc = sinvc;
    c.pnums18 = pnums18;
    c.xpc = xpc;
    c.ypc = ypc;
    c.cospc = cospc;
    c.sinpc = sinpc;
    c.dx = dx;
    c.dy = dy;
    c.mxcgl = mxcgl;
    c.mycgl = mycgl;
    c.kgrpgl = kgrpgl.data();
    c.disbk0 = disbk0.data();
    c.psurf1 = psurf1;
    return c;
  }

  qcm::QcmWorkSizes work_sizes() const {
    return qcm::qcm_work_sizes(mkxc, mkyc, ncoz, msc, mxd, myd, lenwft, lenwfd);
  }

  void sync_ref() const {
    int32_t ip[64] = {};
    float rp[64] = {};
    ip[ref::kIpMdc] = mdc;
    ip[ref::kIpMsc] = msc;
    ip[ref::kIpMxc] = mxc;
    ip[ref::kIpMyc] = myc;
    ip[ref::kIpMcgrd] = mcgrd;
    ip[ref::kIpPropsl] = propsl;
    ip[ref::kIpOptg] = optg;
    ip[ref::kIpIgen] = igen;
    ip[ref::kIpIqcm] = iqcm;
    ip[ref::kIpIsurf] = isurf;
    ip[ref::kIpIfrsrf] = ifrsrf;
    ip[ref::kIpIcur] = icur;
    ip[ref::kIpTestfl] = testfl;
    ip[ref::kIpNptst] = nptst;
    ip[ref::kIpIptst] = iptst;
    ip[ref::kIpMkxc] = mkxc;
    ip[ref::kIpMkyc] = mkyc;
    ip[ref::kIpNcoz] = ncoz;
    ip[ref::kIpMxd] = mxd;
    ip[ref::kIpMyd] = myd;
    ip[ref::kIpLensav] = lensav;
    ip[ref::kIpLensvd] = lensvd;
    ip[ref::kIpLenwft] = lenwft;
    ip[ref::kIpLenwfd] = lenwfd;
    ip[ref::kIpMxcgl] = mxcgl;
    ip[ref::kIpMycgl] = mycgl;
    ip[ref::kIpMcgrdgl] = mcgrdgl;
    ip[ref::kIpVarwlv] = varwlv;
    ip[ref::kIpFulcir] = fulcir;
    ip[ref::kIpNbgrpt] = nbgrpt;
    for (int i = 0; i < 5; ++i) ip[ref::kIpKcgrd0 + i] = pt.kcgrd[i];
    ip[ref::kIpIxcgrd1] = pt.ix;
    ip[ref::kIpIycgrd1] = pt.iy;

    rp[ref::kRpGrav] = grav;
    rp[ref::kRpDepmin] = depmin;
    rp[ref::kRpFrintf] = frintf;
    rp[ref::kRpDdir] = ddir;
    rp[ref::kRpPi] = pi;
    rp[ref::kRpPi2] = pi2;
    rp[ref::kRpWlev] = wlev;
    rp[ref::kRpCosvc] = cosvc;
    rp[ref::kRpSinvc] = sinvc;
    rp[ref::kRpPnums18] = pnums18;
    rp[ref::kRpXpc] = xpc;
    rp[ref::kRpYpc] = ypc;
    rp[ref::kRpCospc] = cospc;
    rp[ref::kRpSinpc] = sinpc;
    rp[ref::kRpDx] = dx;
    rp[ref::kRpDy] = dy;
    rp[ref::kRpPsurf1] = psurf1;
    rp[ref::kRpPnums2] = pnums2;
    for (int i = 0; i < 7; ++i) rp[ref::kRpPscat0 + i] = pscat[i];

    qcmref_set_case(ip, rp);
    qcmref_set_axes(kx.data(), ky.data(), xpsc.data(), xpd.data(), ypd.data(), kxd.data(), kyd.data());
    qcmref_set_grid(xcg.data(), ycg.data());
    qcmref_set_spcsig(spcsig.data());
    auto push_in = [](int32_t ig, const InGridOwn& g) {
      const float gp[7] = {g.xpg, g.ypg, g.cospg, g.sinpg, g.dxg, g.dyg, g.excfld};
      qcmref_set_ingrid(ig, g.igtype, g.mxg, g.myg, gp, g.arr.data());
    };
    push_in(1, g_depth);
    push_in(2, g_ux);
    push_in(3, g_uy);
    push_in(7, g_wlev);
    qcmref_set_global(kgrpgl.data(), disbk0.data(), disbk1.data());
  }
};

// Build a rich, physically realistic structured QCM/GEN4 fixture covering depth shoal, rotated shear current,
// variable water level, active surf breaking, and non-trivial FFT dimensions (e.g., ncoz=8, mxd=9, myd=7).
inline QcmFixture make_rich_fixture(uint64_t seed = 0x51A40415ULL) {
  Rng rng(seed);
  QcmFixture f;
  f.mdc = 16;
  f.msc = 8;
  f.mxc = 10;
  f.myc = 8;
  f.mcgrd = f.mxc * f.myc + 1;
  f.mxcgl = f.mxc;
  f.mycgl = f.myc;
  f.mcgrdgl = f.mcgrd;
  f.dx = 25.0f;
  f.dy = 25.0f;
  f.xpc = 10.0f;
  f.ypc = -5.0f;
  f.cospc = std::cos(0.15f);
  f.sinpc = std::sin(0.15f);
  f.pi = 3.1415927f;
  f.pi2 = 6.2831855f;

  // Sector -60..+60 deg (fulcir = 0, so SWQCWIG/SWQCSURF also hit out-of-sector edges!)
  f.fulcir = 0;
  const float dmin = -1.0471976f;
  const float dmax = 1.0471976f;
  f.ddir = (dmax - dmin) / static_cast<float>(f.mdc - 1);
  f.spcdir.assign(static_cast<size_t>(f.mdc * 6), 0.0f);
  for (int32_t id = 0; id < f.mdc; ++id) {
    const float th = dmin + f.ddir * static_cast<float>(id);
    const float c = std::cos(th);
    const float s = std::sin(th);
    f.spcdir[static_cast<size_t>(id + f.mdc * 0)] = th;
    f.spcdir[static_cast<size_t>(id + f.mdc * 1)] = c;
    f.spcdir[static_cast<size_t>(id + f.mdc * 2)] = s;
    f.spcdir[static_cast<size_t>(id + f.mdc * 3)] = c * c;
    f.spcdir[static_cast<size_t>(id + f.mdc * 4)] = c * s;
    f.spcdir[static_cast<size_t>(id + f.mdc * 5)] = s * s;
  }

  // Logarithmic sigma grid from 0.4 to 1.6 rad/s
  const float smin = 0.40f;
  const float smax = 1.60f;
  f.frintf = std::log(smax / smin) / static_cast<float>(f.msc - 1);
  f.spcsig.assign(static_cast<size_t>(f.msc), 0.0f);
  for (int32_t is = 0; is < f.msc; ++is) {
    f.spcsig[static_cast<size_t>(is)] = smin * std::exp(f.frintf * static_cast<float>(is));
  }

  // Computational grid XCGRID(MXC,MYC), YCGRID(MXC,MYC) and KGRPGL(MXC,MYC)
  f.xcg.assign(static_cast<size_t>(f.mxc * f.myc), 0.0f);
  f.ycg.assign(static_cast<size_t>(f.mxc * f.myc), 0.0f);
  f.kgrpgl.assign(static_cast<size_t>(f.mxc * f.myc), 1);
  f.dep2.assign(static_cast<size_t>(f.mcgrd), 0.0f);
  f.ux2.assign(static_cast<size_t>(f.mcgrd), 0.0f);
  f.uy2.assign(static_cast<size_t>(f.mcgrd), 0.0f);
  f.disbk0.assign(static_cast<size_t>(f.mcgrd), 0.0f);
  f.disbk1.assign(static_cast<size_t>(f.mcgrd), 0.0f);

  // Input grids (slightly rotated regular grids)
  auto init_in = [&](QcmFixture::InGridOwn& g, float xpg, float ypg, float ang) {
    g.igtype = 1;
    g.mxg = f.mxc + 2;
    g.myg = f.myc + 2;
    g.xpg = xpg;
    g.ypg = ypg;
    g.cospg = std::cos(ang);
    g.sinpg = std::sin(ang);
    g.dxg = 24.0f;
    g.dyg = 24.0f;
    g.excfld = -999.0f;
    g.arr.assign(static_cast<size_t>(g.mxg * g.myg), 0.0f);
  };
  init_in(f.g_depth, -20.0f, -30.0f, 0.08f);
  init_in(f.g_ux, -20.0f, -30.0f, 0.05f);
  init_in(f.g_uy, -20.0f, -30.0f, 0.05f);
  init_in(f.g_wlev, -20.0f, -30.0f, 0.0f);

  for (int32_t jy = 0; jy < f.g_depth.myg; ++jy) {
    for (int32_t jx = 0; jx < f.g_depth.mxg; ++jx) {
      const size_t idx = static_cast<size_t>(jx + f.g_depth.mxg * jy);
      const float x = static_cast<float>(jx) * 24.0f;
      const float y = static_cast<float>(jy) * 24.0f;
      // Shoaling bump depth in [2.4, 9.5] m
      const float rx = (x - 130.0f) / 60.0f;
      const float ry = (y - 100.0f) / 55.0f;
      f.g_depth.arr[idx] = 8.5f - 4.8f * std::exp(-(rx * rx + ry * ry)) + 0.35f * std::sin(0.04f * x + 0.03f * y);
      f.g_ux.arr[idx] = 0.65f * std::cos(0.03f * x) * std::exp(-0.3f * ry * ry) - 0.15f;
      f.g_uy.arr[idx] = 0.55f * std::sin(0.035f * y) * std::exp(-0.3f * rx * rx) + 0.10f;
      f.g_wlev.arr[idx] = 0.20f + 0.08f * std::sin(0.02f * x - 0.025f * y);
    }
  }

  for (int32_t iy = 0; iy < f.myc; ++iy) {
    for (int32_t ix = 0; ix < f.mxc; ++ix) {
      const int32_t kc = 2 + ix + f.mxc * iy;  // 1 = dummy
      const size_t gidx = static_cast<size_t>(ix + f.mxc * iy);
      const float xl = static_cast<float>(ix) * f.dx;
      const float yl = static_cast<float>(iy) * f.dy;
      f.xcg[gidx] = f.xpc + xl * f.cospc - yl * f.sinpc;
      f.ycg[gidx] = f.ypc + xl * f.sinpc + yl * f.cospc;
      f.kgrpgl[gidx] = kc;
      f.dep2[static_cast<size_t>(kc - 1)] = 4.2f + 0.25f * static_cast<float>(ix) - 0.12f * static_cast<float>(iy);
      f.ux2[static_cast<size_t>(kc - 1)] = 0.35f + 0.04f * static_cast<float>(ix - 4);
      f.uy2[static_cast<size_t>(kc - 1)] = -0.22f + 0.05f * static_cast<float>(iy - 3);
      // Bulk dissipation DISBK0 <= 0 (spatially varying surf breaking)
      f.disbk0[static_cast<size_t>(kc - 1)] =
          -0.015f * (0.4f + 0.6f * std::exp(-0.08f * static_cast<float>((ix - 5) * (ix - 5) + (iy - 4) * (iy - 4))));
    }
  }

  // Action density AC2(MDC, MSC, MCGRD)
  f.ac2.assign(static_cast<size_t>(f.mdc * f.msc * f.mcgrd), 0.0f);
  for (int32_t kc = 2; kc <= f.mcgrd; ++kc) {
    for (int32_t is = 0; is < f.msc; ++is) {
      for (int32_t id = 0; id < f.mdc; ++id) {
        const size_t o = static_cast<size_t>(id + f.mdc * (is + f.msc * (kc - 1)));
        f.ac2[o] = rng.uniform_f(0.002f, 0.35f);
      }
    }
  }

  // Center point (ix=5, iy=4) with all 5 stencil points valid
  f.pt.ix = 5;
  f.pt.iy = 4;
  auto k_at = [&](int32_t ix1, int32_t iy1) -> int32_t {
    return f.kgrpgl[static_cast<size_t>((ix1 - 1) + f.mxc * (iy1 - 1))];
  };
  f.pt.kcgrd[0] = k_at(5, 4);
  f.pt.kcgrd[1] = k_at(4, 4);
  f.pt.kcgrd[2] = k_at(5, 3);
  f.pt.kcgrd[3] = k_at(3, 4);
  f.pt.kcgrd[4] = k_at(5, 2);
  f.pt.xp = f.xcg[static_cast<size_t>(4 + f.mxc * 3)];
  f.pt.yp = f.ycg[static_cast<size_t>(4 + f.mxc * 3)];
  f.pt.rdx[0] = 1.0f / f.dx;
  f.pt.rdx[1] = 0.0f;
  f.pt.rdy[0] = 0.0f;
  f.pt.rdy[1] = 1.0f / f.dy;

  // Dispersion kwave / cgo at kcgrd[0]
  const float d0 = f.dep2[static_cast<size_t>(f.pt.kcgrd[0] - 1)];
  f.kwave_full.assign(static_cast<size_t>(f.msc * ref::kSwanMicmax), 0.0f);
  f.cgo_full.assign(static_cast<size_t>(f.msc * ref::kSwanMicmax), 0.0f);
  qcm::init_detail::kscip1(f.msc, f.spcsig.data(), d0, f.grav, f.kwave_full.data(), f.cgo_full.data());

  // Wavenumber & coherent grids (non-square & mixed odd/even sizes: mkxc=12, mkyc=10, ncoz=8, mxd=9, myd=7)
  // Span kx, ky so both inside and outside spectral bins AND k=0 are exercised!
  f.mkxc = 12;
  f.mkyc = 10;
  f.ncoz = 8;
  f.mxd = 9;
  f.myd = 7;

  f.kx.resize(static_cast<size_t>(f.mkxc));
  f.ky.resize(static_cast<size_t>(f.mkyc));
  for (int32_t i = 0; i < f.mkxc; ++i) f.kx[static_cast<size_t>(i)] = -0.04f + 0.032f * static_cast<float>(i);
  // Make ky include exact 0.0 at index 4 and kx include exact 0.0 at index 1? Set exact 0 at (1,4) -> k=0 hit!
  f.kx[1] = 0.0f;
  for (int32_t j = 0; j < f.mkyc; ++j) f.ky[static_cast<size_t>(j)] = -0.20f + 0.05f * static_cast<float>(j);
  f.ky[4] = 0.0f;

  f.xpsc.resize(static_cast<size_t>(f.ncoz));
  for (int32_t j = 0; j < f.ncoz; ++j) f.xpsc[static_cast<size_t>(j)] = -70.0f + 20.0f * static_cast<float>(j);

  f.xpd.resize(static_cast<size_t>(f.mxd));
  f.ypd.resize(static_cast<size_t>(f.myd));
  f.kxd.resize(static_cast<size_t>(f.mxd));
  f.kyd.resize(static_cast<size_t>(f.myd));
  for (int32_t i = 0; i < f.mxd; ++i) {
    f.xpd[static_cast<size_t>(i)] = -160.0f + 40.0f * static_cast<float>(i);
    f.kxd[static_cast<size_t>(i)] = -0.05f + 0.045f * static_cast<float>(i);
  }
  for (int32_t j = 0; j < f.myd; ++j) {
    f.ypd[static_cast<size_t>(j)] = -150.0f + 50.0f * static_cast<float>(j);
    f.kyd[static_cast<size_t>(j)] = -0.21f + 0.07f * static_cast<float>(j);
  }

  // Sweep direction ranges (include wrap-around idcmax > mdc!)
  f.isstop = f.msc;
  f.idcmin.assign(static_cast<size_t>(f.msc), 1);
  f.idcmax.assign(static_cast<size_t>(f.msc), f.mdc);
  for (int32_t is = 0; is < f.msc; ++is) {
    f.idcmin[static_cast<size_t>(is)] = 3 + (is % 4);
    f.idcmax[static_cast<size_t>(is)] = f.mdc + 2 + (is % 3);  // wraps around MDC, width <= MDC
  }

  // SSURF active breaking scalars (0.2 < B < 1 -> arm 1, active disbk < 0)
  f.sin.etot = 0.28f;
  f.sin.hm = 2.40f;
  f.sin.qb = 0.14f;
  f.sin.smebrk = 0.85f;
  f.sin.kteta = 1.0f;

  f.rebuild_fft_plans();
  return f;
}

}  // namespace swg_qcm_test
