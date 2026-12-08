// Nest-side spectral boundary ingestion (lane m1b-m1pos-integrate, M1-POS+).
// Compiled with -ffp-contract=off in BOTH strict and prod profiles (cmake/m1pos_targets.cmake).
#include "nest/nest_in.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "nest/nest_point.h"

namespace swg {
namespace nest {
namespace {

// Fortran NINT(x): round half away from zero
inline int32_t fnint(float x) {
  return static_cast<int32_t>(std::lround(static_cast<double>(x)));
}

inline int32_t kg_at(int32_t mxc, const int32_t* kgrpnt, int32_t ix, int32_t iy) {
  return kgrpnt[static_cast<size_t>(ix - 1) + static_cast<size_t>(iy - 1) * static_cast<size_t>(mxc)];
}

// SWAN 41.51 swanpre1.ftn:5824-5833 PVALID
inline bool pvalid(int32_t ix, int32_t iy, int32_t mxc, int32_t myc, const int32_t* kgrpnt) {
  if (ix < 1 || iy < 1 || ix > mxc || iy > myc) return false;
  return kg_at(mxc, kgrpnt, ix, iy) > 1;
}

// SWAN 41.51 swanpre1.ftn:5961-6004 VALIDBP
inline bool validbp(int32_t ix, int32_t iy, int32_t mxc, int32_t myc, const int32_t* kgrpnt, int32_t* wnp_out) {
  auto P = [&](int32_t x, int32_t y) { return pvalid(x, y, mxc, myc, kgrpnt); };
  int32_t wnp = 0;
  if (P(ix - 1, iy)) ++wnp;
  if (P(ix, iy - 1)) ++wnp;
  if (P(ix + 1, iy)) ++wnp;
  if (P(ix, iy + 1)) ++wnp;
  *wnp_out = wnp;
  if (wnp == 0 || wnp == 1) return false;
  if (wnp == 2) {
    if ((P(ix, iy - 1) && P(ix, iy + 1)) || (P(ix - 1, iy) && P(ix + 1, iy)) ||
        (P(ix - 1, iy) && P(ix, iy + 1) && !P(ix - 1, iy + 1)) ||
        (P(ix - 1, iy) && P(ix, iy - 1) && !P(ix - 1, iy - 1)) ||
        (P(ix + 1, iy) && P(ix, iy - 1) && !P(ix + 1, iy - 1)) ||
        (P(ix + 1, iy) && P(ix, iy + 1) && !P(ix + 1, iy + 1)))
      return false;
  }
  if (wnp == 3) {
    if ((!P(ix - 1, iy) && !P(ix + 1, iy - 1) && !P(ix + 1, iy + 1)) ||
        (!P(ix + 1, iy) && !P(ix - 1, iy - 1) && !P(ix - 1, iy + 1)) ||
        (!P(ix, iy - 1) && !P(ix - 1, iy + 1) && !P(ix + 1, iy + 1)) ||
        (!P(ix, iy + 1) && !P(ix - 1, iy - 1) && !P(ix + 1, iy - 1)))
      return false;
  }
  return true;
}

// SWAN 41.51 swanpre1.ftn:6145-6164 SEPARAREA
inline void separarea(int32_t ix, int32_t iy, int32_t mxc, int32_t myc, const int32_t* kgrpnt, int32_t* idir) {
  auto P = [&](int32_t x, int32_t y) { return pvalid(x, y, mxc, myc, kgrpnt); };
  if (!P(ix - 1, iy + 1) && !P(ix, iy - 1)) *idir = 1;
  if (!P(ix - 1, iy - 1) && !P(ix + 1, iy)) *idir = 2;
  if (!P(ix + 1, iy - 1) && !P(ix, iy + 1)) *idir = 3;
  if (!P(ix + 1, iy + 1) && !P(ix - 1, iy)) *idir = 4;
  if (!P(ix - 1, iy - 1) && !P(ix, iy + 1)) *idir = 4;
  if (!P(ix + 1, iy - 1) && !P(ix - 1, iy)) *idir = 1;
  if (!P(ix + 1, iy + 1) && !P(ix, iy - 1)) *idir = 2;
  if (!P(ix - 1, iy + 1) && !P(ix + 1, iy)) *idir = 3;
}

inline float min_abs_circ(float diff) {
  const float d0 = diff - 360.f, d1 = diff, d2 = diff + 360.f;
  const float a0 = std::fabs(d0), a1 = std::fabs(d1), a2 = std::fabs(d2);
  if (a0 <= a1 && a0 <= a2) return d0;
  if (a1 <= a2) return d1;
  return d2;
}

}  // namespace

void cgboun_kgrbnd(int32_t mxc, int32_t myc, int32_t mcgrd, const int32_t* kgrpnt, std::vector<int32_t>* kgrbnd) {
  kgrbnd->clear();
  std::vector<int32_t> scannd(static_cast<size_t>(mcgrd + 1), 0);
  // NGRBGL == 0 in serial; post-ERRCHK grid already has invalid 1D stubs removed, so trace boundary loops directly.
  for (int32_t ixc = 1; ixc <= mxc; ++ixc) {
    for (int32_t iyc = 1; iyc <= myc; ++iyc) {
      const int32_t icgrd = kg_at(mxc, kgrpnt, ixc, iyc);
      if (icgrd <= 1 || scannd[static_cast<size_t>(icgrd)] != 0) continue;
      int32_t wnp = 0;
      if (!pvalid(ixc - 1, iyc, mxc, myc, kgrpnt) && validbp(ixc, iyc, mxc, myc, kgrpnt, &wnp)) {
        int32_t ixold = ixc, iyold = iyc;
        kgrbnd->push_back(ixold);
        kgrbnd->push_back(iyold);
        scannd[static_cast<size_t>(kg_at(mxc, kgrpnt, ixold, iyold))] = 1;
        int32_t idir = 4;
        int32_t ixnew = 0, iynew = 0;
        if (wnp == 3) separarea(ixnew, iynew, mxc, myc, kgrpnt, &idir);
        const int64_t max_steps = static_cast<int64_t>(mcgrd) * 8 + 16;
        for (int64_t step = 0; step < max_steps; ++step) {
          if (idir == 1) { ixnew = ixold + 1; iynew = iyold; }
          else if (idir == 2) { ixnew = ixold; iynew = iyold + 1; }
          else if (idir == 3) { ixnew = ixold - 1; iynew = iyold; }
          else { ixnew = ixold; iynew = iyold - 1; }
          int32_t wnp2 = 0;
          if (pvalid(ixnew, iynew, mxc, myc, kgrpnt) && validbp(ixnew, iynew, mxc, myc, kgrpnt, &wnp2)) {
            const int32_t kn = kg_at(mxc, kgrpnt, ixnew, iynew);
            if (scannd[static_cast<size_t>(kn)] >= 1) break;
            kgrbnd->push_back(ixnew);
            kgrbnd->push_back(iynew);
            scannd[static_cast<size_t>(kn)] = 1;
            ixold = ixnew;
            iyold = iynew;
            idir = idir - 1;
            if (wnp2 == 3) separarea(ixnew, iynew, mxc, myc, kgrpnt, &idir);
            if (idir == 0) idir = 4;
          } else {
            idir = idir + 1;
            if (idir == 5) idir = 1;
          }
        }
        kgrbnd->push_back(0);
        kgrbnd->push_back(0);
      }
    }
  }
}

std::string swbcpt_bgridp(const NestInGrid& g, const NestBnd& bnd, bool closed, std::vector<int32_t>* bgridp) {
  if (bnd.n_loc < 2) return "nest_in: SWBCPT requires at least 2 boundary locations";
  if (g.kspher > 0 && bnd.coord_kind != kLonLat) return "nest_in: spherical nest requires LONLAT boundary locations";
  if (g.kspher == 0 && bnd.coord_kind != kLocations) return "nest_in: Cartesian nest requires LOCATIONS boundary locations";

  std::vector<int32_t> kgrbnd;
  cgboun_kgrbnd(g.mxc, g.myc, g.mcgrd, g.kgrpnt, &kgrbnd);
  const int32_t ngrbnd = static_cast<int32_t>(kgrbnd.size() / 2);
  if (ngrbnd == 0) return "nest_in: CGBOUN found 0 boundary grid points";

  bgridp->clear();
  auto refixy = [&](double tmp, float offs) -> float {
    if (!eqreal(offs, static_cast<float>(tmp))) return static_cast<float>(tmp - static_cast<double>(offs));
    return 0.f;
  };

  float xp0 = 0.f, yp0 = 0.f, xp1 = 0.f, yp1 = 0.f;
  int32_t ibsp0 = 1, ibsp1 = 1;
  bool donall = !closed;

  auto process_seg = [&](float xp2, float yp2, int32_t ibsp2) {
    const float rx0 = (g.kspher == 0) ? (xp2 - xp1) : min_abs_circ(xp2 - xp1);
    const float ry0 = yp2 - yp1;
    const float rl2 = rx0 * rx0 + ry0 * ry0;
    if (!(rl2 > 0.f)) return;
    const float rx = rx0 / rl2;
    const float ry = ry0 / rl2;
    for (int32_t i = 0; i < ngrbnd; ++i) {
      const int32_t ixp = kgrbnd[static_cast<size_t>(2 * i)];
      const int32_t iyp = kgrbnd[static_cast<size_t>(2 * i + 1)];
      if (ixp <= 0 || iyp <= 0) continue;
      const size_t goff = static_cast<size_t>(ixp - 1) + static_cast<size_t>(iyp - 1) * static_cast<size_t>(g.mxc);
      const int32_t indxgr = g.kgrpnt[goff];
      const float xp = g.xcgrid[goff];
      const float yp = g.ycgrid[goff];
      float dx1p, dy1p, dxp2, dyp2;
      if (g.kspher == 0) {
        dx1p = xp - xp1;
        dy1p = yp - yp1;
        dxp2 = xp2 - xp;
        dyp2 = yp2 - yp;
      } else {
        dx1p = min_abs_circ(xp - xp1);
        dy1p = yp - yp1;
        dxp2 = min_abs_circ(xp2 - xp);
        dyp2 = yp2 - yp;
      }
      const float disxy = std::fabs(rx * dy1p - ry * dx1p);
      const float dotr1 = rx * dx1p + ry * dy1p;
      const float dotr2 = rx * dxp2 + ry * dyp2;
      if (dotr1 >= 0.f && dotr2 >= 0.f && disxy <= 0.1f) {
        float w2 = dotr1;
        if (w2 < 0.001f) w2 = 0.f;
        if (w2 > 0.999f) w2 = 1.f;
        bgridp->push_back(indxgr);
        bgridp->push_back(1);
        bgridp->push_back(fnint(1000.f * w2));
        bgridp->push_back(ibsp2);
        bgridp->push_back(fnint(1000.f * (1.f - w2)));
        bgridp->push_back(ibsp1);
      }
    }
  };

  for (int32_t ibounc = 1; ibounc <= bnd.n_loc; ++ibounc) {
    const float xp2 = refixy(bnd.xy[static_cast<size_t>(2 * (ibounc - 1))], g.xoffs);
    const float yp2 = refixy(bnd.xy[static_cast<size_t>(2 * (ibounc - 1) + 1)], g.yoffs);
    const int32_t ibsp2 = ibounc;
    if (ibounc == 1) {
      xp0 = xp2;
      yp0 = yp2;
      ibsp0 = ibsp2;
    } else {
      process_seg(xp2, yp2, ibsp2);
    }
    xp1 = xp2;
    yp1 = yp2;
    ibsp1 = ibsp2;
    if (ibounc == bnd.n_loc && !donall) {
      donall = true;
      process_seg(xp0, yp0, ibsp0);
    }
  }
  if (bgridp->empty()) return "nest_in: SWBCPT matched 0 boundary grid points";
  // SWAN 41.51 swanmain.ftn:4281-4300: reorder FBGP entries in (IX=1..MXC, IY=1..MYC) grid order
  // (preserving relative FBGP order for duplicate INDXGR hits so last-write-wins in SNEXTI is bit-exact!).
  {
    const size_t nraw = bgridp->size() / 6;
    std::vector<std::vector<size_t>> by_pt(static_cast<size_t>(g.mcgrd + 1));
    for (size_t i = 0; i < nraw; ++i) {
      const int32_t k = (*bgridp)[6 * i];
      if (k >= 1 && k <= g.mcgrd) by_pt[static_cast<size_t>(k)].push_back(i);
    }
    std::vector<int32_t> ordered;
    ordered.reserve(bgridp->size());
    for (int32_t ix = 1; ix <= g.mxc; ++ix) {
      for (int32_t iy = 1; iy <= g.myc; ++iy) {
        const int32_t k = kg_at(g.mxc, g.kgrpnt, ix, iy);
        if (k <= 1) continue;
        for (size_t idx : by_pt[static_cast<size_t>(k)])
          for (int j = 0; j < 6; ++j) ordered.push_back((*bgridp)[6 * idx + static_cast<size_t>(j)]);
      }
    }
    *bgridp = std::move(ordered);
  }
  return "";
}

std::string chgbas(const float* x1, const float* x2, float period, const float* y1, float* y2, int32_t n1, int32_t n2) {
  if (n1 < 2 || n2 < 2) return "nest_in: CHGBAS requires n1 >= 2 and n2 >= 2";
  for (int32_t i2 = 0; i2 < n2; ++i2) y2[i2] = 0.f;
  for (int32_t i2 = 1; i2 < n2; ++i2)
    if (x2[i2] <= x2[i2 - 1]) return "nest_in: CHGBAS X2 not strictly increasing";

  const float x2lo = 1.5f * x2[0] - 0.5f * x2[1];
  const float x2hi = 1.5f * x2[n2 - 1] - 0.5f * x2[n2 - 2];

  for (int32_t i1 = 0; i1 < n1; ++i1) {
    if (std::fabs(y1[i1]) < 1.e-20f) continue;
    float x1a = (i1 == 0) ? (1.5f * x1[0] - 0.5f * x1[1]) : (0.5f * (x1[i1] + x1[i1 - 1]));
    float x1b = (i1 == n1 - 1) ? (1.5f * x1[n1 - 1] - 0.5f * x1[n1 - 2]) : (0.5f * (x1[i1] + x1[i1 + 1]));
    if (x1a > x1b) std::swap(x1a, x1b);

    bool twice = false;
    if (period <= 0.f) {
      if (x1a > x2hi || x1b < x2lo) continue;
    } else {
      int32_t iadd = 0;
      while (x1b > x2hi) {
        x1a -= period;
        x1b -= period;
        if (++iadd > 99) return "nest_in: endless loop in CHGBAS (shift down)";
      }
      while (x1a < x2lo) {
        x1a += period;
        x1b += period;
        if (++iadd > 99) return "nest_in: endless loop in CHGBAS (shift up)";
      }
      if (x1a > x2hi || x1b < x2lo) continue;
      if (x1a < x2lo && x1a + period < x2hi) twice = true;
      if (x1b > x2hi && x1b - period > x2lo) twice = true;
    }

    for (;;) {
      for (int32_t i2 = 0; i2 < n2; ++i2) {
        const float x2a = (i2 == 0) ? x2lo : (0.5f * (x2[i2] + x2[i2 - 1]));
        const float x2b = (i2 == n2 - 1) ? x2hi : (0.5f * (x2[i2] + x2[i2 + 1]));
        if (!(x1a < x2b)) continue;
        const float rlow = x1a > x2a ? x1a : x2a;
        if (!(x1b > x2a)) continue;
        const float rupp = x1b < x2b ? x1b : x2b;
        if (rupp < rlow) return "nest_in: CHGBAS interpolation error (RUPP < RLOW)";
        y2[i2] = y2[i2] + y1[i1] * (rupp - rlow);
      }
      if (!twice) break;
      if (x1a < x2lo) {
        x1a += period;
        x1b += period;
      }
      if (x1b > x2hi) {
        x1a -= period;
        x1b -= period;
      }
      twice = false;
    }
  }

  for (int32_t i2 = 0; i2 < n2; ++i2) {
    float cellen;
    if (i2 == 0) cellen = x2[1] - x2[0];
    else if (i2 == n2 - 1) cellen = x2[n2 - 1] - x2[n2 - 2];
    else cellen = 0.5f * (x2[i2 + 1] - x2[i2 - 1]);
    y2[i2] = y2[i2] / cellen;
  }
  return "";
}

std::string respec_nest(const NestInGrid& g, const NestBnd& bnd, std::vector<float>* bspecs) {
  std::string ve = validate(bnd);
  if (!ve.empty()) return "nest_in: invalid NestBnd: " + ve;
  const int32_t nfre = bnd.msc, nang = bnd.mdc, nloc = bnd.n_loc;
  const int32_t mdc = g.mdc, msc = g.msc;
  const float pi = g.pi, pi2 = 2.f * pi;

  // BCFILE: frequencies (Hz -> rad/s) & directions (deg -> rad, nautical -> Cartesian, monotone order)
  std::vector<float> bspfrq(static_cast<size_t>(nfre));
  for (int32_t i = 0; i < nfre; ++i) bspfrq[static_cast<size_t>(i)] = pi2 * bnd.freq_hz[static_cast<size_t>(i)];

  std::vector<float> bspdir(static_cast<size_t>(nang));
  int32_t dorder = 1;
  float dirrd1 = 0.f;
  for (int32_t i = 0; i < nang; ++i) {
    float ddeg = bnd.dir_deg[static_cast<size_t>(i)];
    if (bnd.dir_kind == kNDir) ddeg = 180.f + g.dnorth - ddeg;
    const float drad = ddeg * pi / 180.f;
    if (i == 0) {
      dirrd1 = drad;
      dorder = 1;
    } else if (i == 1) {
      if (drad < dirrd1) {
        dorder = -1;
        bspdir[static_cast<size_t>(nang - 1)] = dirrd1;
      } else {
        dorder = 1;
      }
      dirrd1 = drad;
    } else {
      if (dorder < 0 && drad > dirrd1) return "nest_in: boundary directions not monotone";
      if (dorder > 0 && drad < dirrd1) return "nest_in: boundary directions not monotone";
      dirrd1 = drad;
    }
    if (dorder < 0) bspdir[static_cast<size_t>(nang - 1 - i)] = drad;
    else bspdir[static_cast<size_t>(i)] = drad;
  }

  // ISIGTA: last frequency determined by CHGBAS (higher frequencies use tail)
  int32_t isigta = msc;
  if (bspfrq[static_cast<size_t>(nfre - 1)] < g.spcsig[msc - 1]) {
    for (int32_t is = msc; is >= 1; --is) {
      if (g.spcsig[is - 1] < bspfrq[static_cast<size_t>(nfre - 1)]) {
        isigta = is;
        break;
      }
    }
  }

  const float ufac_base = [&]() {
    float u = 180.f / (2.f * (pi * pi));
    if (bnd.quant_kind == kEnDens) u = u / (g.rho * g.grav);
    return u;
  }();
  const float excv_i = static_cast<float>(fnint(bnd.exc_value));  // BFILED(11) = NINT(EXCV)

  const size_t nbin = static_cast<size_t>(mdc) * static_cast<size_t>(msc);
  bspecs->assign(static_cast<size_t>(nloc) * nbin, 0.f);
  std::vector<float> baux1(static_cast<size_t>(nang) * static_cast<size_t>(nfre));
  std::vector<float> baux2(static_cast<size_t>(mdc) * static_cast<size_t>(nfre));
  std::vector<float> baux3(static_cast<size_t>(nfre));
  std::vector<float> baux4(static_cast<size_t>(msc));

  for (int32_t ib = 0; ib < nloc; ++ib) {
    float* lspec = bspecs->data() + static_cast<size_t>(ib) * nbin;
    if (bnd.status[static_cast<size_t>(ib)] != kFactor) {
      std::memset(lspec, 0, nbin * sizeof(float));
      continue;
    }
    const float ufac = ufac_base * bnd.rfac[static_cast<size_t>(ib)];
    const float* src = bnd.values.data() + static_cast<size_t>(ib) * static_cast<size_t>(nfre) * static_cast<size_t>(nang);
    for (int32_t ifre = 0; ifre < nfre; ++ifre) {
      const float* row = src + static_cast<size_t>(ifre) * static_cast<size_t>(nang);
      float* dst = baux1.data() + static_cast<size_t>(ifre) * static_cast<size_t>(nang);
      for (int32_t j = 0; j < nang; ++j) {
        const int32_t iang = (dorder < 0) ? (nang - 1 - j) : j;
        float val = row[j];
        if (eqreal(val, excv_i)) val = 0.f;
        dst[iang] = val;
      }
      std::string ce = chgbas(bspdir.data(), g.spcdir, pi2, dst, baux2.data() + static_cast<size_t>(ifre) * static_cast<size_t>(mdc), nang, mdc);
      if (!ce.empty()) return ce;
    }
    for (int32_t id = 0; id < mdc; ++id) {
      for (int32_t ifre = 0; ifre < nfre; ++ifre)
        baux3[static_cast<size_t>(ifre)] = ufac * baux2[static_cast<size_t>(ifre) * static_cast<size_t>(mdc) + static_cast<size_t>(id)];
      std::string ce = chgbas(bspfrq.data(), g.spcsig, 0.f, baux3.data(), baux4.data(), nfre, msc);
      if (!ce.empty()) return ce;
      for (int32_t is = 0; is < msc; ++is) {
        if (is + 1 <= isigta) {
          lspec[static_cast<size_t>(is) * static_cast<size_t>(mdc) + static_cast<size_t>(id)] = baux4[static_cast<size_t>(is)] / g.spcsig[is];
        } else {
          const float base_v = lspec[static_cast<size_t>(isigta - 1) * static_cast<size_t>(mdc) + static_cast<size_t>(id)];
          lspec[static_cast<size_t>(is) * static_cast<size_t>(mdc) + static_cast<size_t>(id)] =
              base_v * std::pow(g.spcsig[isigta - 1] / g.spcsig[is], g.pwtail1 + 1.f);
        }
      }
    }
  }
  return "";
}

void sintrp(float w1, float w2, const float* fl1, const float* fl2, float* fl, const float* spcdir, const float* spcsig,
            int32_t mdc, int32_t msc, float ddir, float frintf, int32_t fulcir) {
  auto at = [&](const float* p, int32_t id, int32_t is) -> float {
    return p[static_cast<size_t>(is) * static_cast<size_t>(mdc) + static_cast<size_t>(id)];
  };
  auto ref = [&](float* p, int32_t id, int32_t is) -> float& {
    return p[static_cast<size_t>(is) * static_cast<size_t>(mdc) + static_cast<size_t>(id)];
  };
  const float* ecos = spcdir + mdc;
  const float* esin = spcdir + 2 * mdc;
  if (w1 > 0.99f) {
    std::memcpy(fl, fl1, static_cast<size_t>(mdc) * static_cast<size_t>(msc) * sizeof(float));
    return;
  }
  if (w1 < 0.01f) {
    std::memcpy(fl, fl2, static_cast<size_t>(mdc) * static_cast<size_t>(msc) * sizeof(float));
    return;
  }
  float atot1 = 0.f, atot2 = 0.f, axtot1 = 0.f, axtot2 = 0.f, aytot1 = 0.f, aytot2 = 0.f, astot1 = 0.f, astot2 = 0.f;
  for (int32_t id = 0; id < mdc; ++id) {
    for (int32_t is = 0; is < msc; ++is) {
      const float v1 = at(fl1, id, is), v2 = at(fl2, id, is);
      atot1 = atot1 + v1;
      axtot1 = axtot1 + v1 * ecos[id];
      aytot1 = aytot1 + v1 * esin[id];
      astot1 = astot1 + v1 * spcsig[is];
      atot2 = atot2 + v2;
      axtot2 = axtot2 + v2 * ecos[id];
      aytot2 = aytot2 + v2 * esin[id];
      astot2 = astot2 + v2 * spcsig[is];
    }
  }
  if (atot1 < 1.e-9f) {
    for (int32_t id = 0; id < mdc; ++id)
      for (int32_t is = 0; is < msc; ++is) ref(fl, id, is) = w2 * at(fl2, id, is);
    return;
  }
  if (atot2 < 1.e-9f) {
    for (int32_t id = 0; id < mdc; ++id)
      for (int32_t is = 0; is < msc; ++is) ref(fl, id, is) = w1 * at(fl1, id, is);
    return;
  }
  const float axtot = w1 * axtot1 + w2 * axtot2;
  const float aytot = w1 * aytot1 + w2 * aytot2;
  const float deld1 = static_cast<float>(std::atan2(static_cast<double>(axtot * aytot1 - aytot * axtot1),
                                                    static_cast<double>(axtot * axtot1 + aytot * aytot1))) / ddir;
  const float deld2 = static_cast<float>(std::atan2(static_cast<double>(axtot * aytot2 - aytot * axtot2),
                                                    static_cast<double>(axtot * axtot2 + aytot * aytot2))) / ddir;
  int32_t idd1a = fnint(deld1);
  float rdd1b = deld1 - static_cast<float>(idd1a);
  if (rdd1b < 0.f) { idd1a -= 1; rdd1b += 1.f; }
  const int32_t idd1b = idd1a + 1;
  rdd1b = w1 * rdd1b;
  const float rdd1a = w1 - rdd1b;

  int32_t idd2a = fnint(deld2);
  float rdd2b = deld2 - static_cast<float>(idd2a);
  if (rdd2b < 0.f) { idd2a -= 1; rdd2b += 1.f; }
  const int32_t idd2b = idd2a + 1;
  rdd2b = w2 * rdd2b;
  const float rdd2a = w2 - rdd2b;

  const float asig1 = astot1 / atot1;
  const float asig2 = astot2 / atot2;
  const float atot = w1 * atot1 + w2 * atot2;
  const float astot = w1 * astot1 + w2 * astot2;
  const float asig = astot / atot;

  const float delsg1 = std::log(asig1 / asig) / frintf;
  int32_t ids1a = fnint(delsg1);
  float rds1b = delsg1 - static_cast<float>(ids1a);
  if (rds1b < 0.f) { ids1a -= 1; rds1b += 1.f; }
  const int32_t ids1b = ids1a + 1;
  const float rds1a = 1.f - rds1b;

  const float delsg2 = std::log(asig2 / asig) / frintf;
  int32_t ids2a = fnint(delsg2);
  float rds2b = delsg2 - static_cast<float>(ids2a);
  if (rds2b < 0.f) { ids2a -= 1; rds2b += 1.f; }
  const int32_t ids2b = ids2a + 1;
  const float rds2a = 1.f - rds2b;

  std::memset(fl, 0, static_cast<size_t>(mdc) * static_cast<size_t>(msc) * sizeof(float));

  auto accum = [&](int32_t id_shift, float rdd, int32_t ids_a, float rds_a, int32_t ids_b, float rds_b, const float* src) {
    for (int32_t id = 1; id <= mdc; ++id) {
      int32_t id1 = id + id_shift;
      bool doadd = true;
      if (fulcir) {
        if (id1 < 1) id1 += mdc;
        if (id1 > mdc) id1 -= mdc;
      } else {
        if (id1 < 1 || id1 > mdc) doadd = false;
      }
      if (!doadd) continue;
      const int32_t is_lo_a = std::max(1, 1 - ids_a), is_hi_a = std::min(msc, msc - ids_a);
      for (int32_t is = is_lo_a; is <= is_hi_a; ++is)
        ref(fl, id - 1, is - 1) = ref(fl, id - 1, is - 1) + rdd * rds_a * at(src, id1 - 1, is + ids_a - 1);
      const int32_t is_lo_b = std::max(1, 1 - ids_b), is_hi_b = std::min(msc, msc - ids_b);
      for (int32_t is = is_lo_b; is <= is_hi_b; ++is)
        ref(fl, id - 1, is - 1) = ref(fl, id - 1, is - 1) + rdd * rds_b * at(src, id1 - 1, is + ids_b - 1);
    }
  };
  accum(idd1a, rdd1a, ids1a, rds1a, ids1b, rds1b, fl1);
  accum(idd1b, rdd1b, ids1a, rds1a, ids1b, rds1b, fl1);
  accum(idd2a, rdd2a, ids2a, rds2a, ids2b, rds2b, fl2);
  accum(idd2b, rdd2b, ids2a, rds2a, ids2b, rds2b, fl2);
}

std::string apply_nest_bnd(const NestInGrid& g, const NestBnd& bnd, bool closed, const int32_t* bgridp_opt, int32_t nbgrpt_opt,
                           float* ac2, float* compda, int32_t* n_written) {
  std::vector<int32_t> computed_bgridp;
  const int32_t* bgp = bgridp_opt;
  int32_t nbgrpt = nbgrpt_opt;
  if (!bgp || nbgrpt <= 0) {
    std::string be = swbcpt_bgridp(g, bnd, closed, &computed_bgridp);
    if (!be.empty()) return be;
    bgp = computed_bgridp.data();
    nbgrpt = static_cast<int32_t>(computed_bgridp.size() / 6);
  }
  std::vector<float> bspecs;
  std::string re = respec_nest(g, bnd, &bspecs);
  if (!re.empty()) return re;

  const size_t nbin = static_cast<size_t>(g.mdc) * static_cast<size_t>(g.msc);
  int32_t nw = 0;
  for (int32_t i = 0; i < nbgrpt; ++i) {
    const int32_t indxgr = bgp[6 * i + 0];
    const int32_t flag = bgp[6 * i + 1];
    if (flag != 1) continue;
    const float w1 = 0.001f * static_cast<float>(bgp[6 * i + 2]);
    const int32_t k1 = bgp[6 * i + 3];
    const float w2 = 1.f - w1;
    const int32_t k2 = bgp[6 * i + 5];
    if (indxgr < 1 || indxgr > g.mcgrd || k1 < 1 || k1 > bnd.n_loc || k2 < 1 || k2 > bnd.n_loc)
      return "nest_in: BGRIDP index out of range";
    float* dst = ac2 + static_cast<size_t>(indxgr - 1) * nbin;
    sintrp(w1, w2, bspecs.data() + static_cast<size_t>(k1 - 1) * nbin, bspecs.data() + static_cast<size_t>(k2 - 1) * nbin,
           dst, g.spcdir, g.spcsig, g.mdc, g.msc, g.ddir, g.frintf, g.fulcir);
    if (compda && g.jhsibc >= 1) {
      float etot = 0.f;
      for (int32_t is = 0; is < g.msc; ++is) {
        const float sig2 = g.spcsig[is] * g.spcsig[is];
        for (int32_t id = 0; id < g.mdc; ++id)
          etot = etot + sig2 * dst[static_cast<size_t>(is) * static_cast<size_t>(g.mdc) + static_cast<size_t>(id)];
      }
      const float hs = (etot > 0.f) ? (4.f * std::sqrt(g.frintf * g.ddir * etot)) : 0.f;
      compda[static_cast<size_t>(g.jhsibc - 1) * static_cast<size_t>(g.mcgrd) + static_cast<size_t>(indxgr - 1)] = hs;
    }
    ++nw;
  }
  if (n_written) *n_written = nw;
  return "";
}

}  // namespace nest
}  // namespace swg
