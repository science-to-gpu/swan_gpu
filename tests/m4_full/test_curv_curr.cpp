// Lane m4-curv-currents-prep: V0 unit tests + oracle savepoint comparison + live mutants of
//   src/phys/curvilinear.h (OPTG = 3: SWDIM offsets, SWGEOM metric, SWPSEL projection, SPROSD stencil gradients)
//   src/phys/currents.h    (ICUR = 1: SPROXY Doppler velocities, SWPSEL per-frequency ANYBIN, SPROSD Csigma/Ctheta)
//
// Usage:
//   test_curv_curr --unit
//   test_curv_curr --oracle <case> <inst_savepoints.swgsp> <grd_file|-> <out.json>
//
// Oracle mode reads SWGSP v1 records of the instrumented pristine SWAN 41.51 (oracle/tools/swgsp.ftn90):
//   solve.{dims,SPCSIG,SPCDIR,scalars,XCGRID,YCGRID,compda.names,compda.cols}, iter.{opt,opt.names},
//   pt.entry.{stencil,COMPDA}, pt.psel.{KWAVE,CGO,CAX,CAY,RDX,RDY,ANYBIN,IDDLOW,IDDTOP,IDTOT,ISSTOP}, pt.prosd.{CAS,CAD}
// and recomputes, bit for bit (strict: -ffp-contract=off, host libm = the oracle's pinned libm for sinf/cosf/tanf):
//   [offsets] solve.XCGRID/YCGRID          <- curv_apply_offsets(.grd as read)              (curvilinear cases)
//   [swgeom]  pt.psel.RDX/RDY              <- curv_swgeom (+ curv_sph_scale) of solve.XCGRID/YCGRID
//   [sproxy]  pt.psel.CAX/CAY(:,:,1..ICMAX) <- curr_cax/curr_cay(CGO, ECOS/ESIN, UX2/UY2 of the stencil point);
//                                             slots ICMAX+1..nic are stale (SWOMPU PROPSL fallback), counted, never compared
//   [anybin]  pt.psel.ANYBIN               <- curv_in_sweep / curr_anybin (ICUR = 1: every IS; ICUR = 0: IS = 1)
//   [sprosd]  pt.prosd.CAS/CAD(:,:,1)      <- curr_sprosd_point/freq + curr_cas/curr_cad (+ curr_dspher), for
//                                             IDDUM = IDDLOW-1 .. IDDTOP+1 (the directions SPROSD writes)
//   [psel]    IDTOT >= 3 and ISSTOP >= MIN(4,MSC) with currents (curr_widen_dirs / curr_isstop invariants)
// Live mutants (0.1 % perturbations inside the same comparator; each must be KILLED = compared > 0, mismatches > 0):
//   metric  : RDX(1) * 1.001 in every metric use          (curvilinear.h)
//   doppler : UX2 * 1.001 in SPROXY and SPROSD            (currents.h, ICUR = 1 cases only)
//   cgrad   : DUXDY * 1.001 in Csigma and Ctheta          (currents.h, ICUR = 1 cases only)
// On failure the first 5 mismatches per comparison go to stderr and to JSON "first_diffs" (got = recomputed, want = oracle).
// Exit 0 only when every clean comparison has 0 mismatches over > 0 compared values, the branch witnesses hold and
// every applicable mutant is killed.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "phys/curvilinear.h"
#include "phys/currents.h"
#include "point/swgsp.h"

using swg::real;
using namespace swg::phys;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                    \
  do {                                                      \
    if (!(cond)) {                                          \
      ++g_fail;                                             \
      std::fprintf(stderr, "[m4_full] FAIL %s:%d ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                    \
      std::fprintf(stderr, "\n");                           \
    }                                                       \
  } while (0)

bool same_bits(float a, float b) {
  uint32_t x, y;
  std::memcpy(&x, &a, 4);
  std::memcpy(&y, &b, 4);
  return x == y;
}

// ======================================================================================================== unit (V0)
void unit_tests() {
  // U1 Cartesian control: a regular, unrotated stencil has RDX(2) = RDY(1) = 0 exactly (curv_is_rotated false)
  {
    const real dx = real(40.), dy = real(25.);
    const real x1 = real(400.), y1 = real(300.);
    const CurvMetric m = curv_swgeom(x1, y1, x1 - dx, y1, x1, y1 - dy);  // sweep 1: KSX = KSY = -1
    CHECK(!curv_is_rotated(m), "U1 regular grid reported rotated: rdx2=%g rdy1=%g", double(m.rdx[1]), double(m.rdy[0]));
    CHECK(m.rdx[0] > real(0) && m.rdy[1] > real(0), "U1 diagonal signs");
    CHECK(std::fabs(double(m.rdx[0]) * 40.0 - 1.0) < 1e-6 && std::fabs(double(m.rdy[1]) * 25.0 - 1.0) < 1e-6, "U1 1/dx, 1/dy");
  }
  // U2 rotated stencil (30 deg): rotated, and RDX/RDY invert the Jacobian [DX1 DX2; DY1 DY2] (double check, 1e-5 rel)
  {
    const double a = 30.0 * 3.14159265358979323846 / 180.0;
    const real x1 = real(1000.), y1 = real(2000.);
    const real x2 = x1 - real(40. * std::cos(a)), y2 = y1 - real(40. * std::sin(a));
    const real x3 = x1 + real(25. * std::sin(a)), y3 = y1 - real(25. * std::cos(a));
    const CurvMetric m = curv_swgeom(x1, y1, x2, y2, x3, y3);
    CHECK(curv_is_rotated(m), "U2 rotated grid not detected");
    const double dx1 = double(x1 - x2), dy1 = double(y1 - y2), dx2 = double(x1 - x3), dy2 = double(y1 - y3);
    // [RDX1 RDY1; RDX2 RDY2] * [DX1 DX2; DY1 DY2] = I
    const double i11 = double(m.rdx[0]) * dx1 + double(m.rdy[0]) * dy1, i12 = double(m.rdx[0]) * dx2 + double(m.rdy[0]) * dy2;
    const double i21 = double(m.rdx[1]) * dx1 + double(m.rdy[1]) * dy1, i22 = double(m.rdx[1]) * dx2 + double(m.rdy[1]) * dy2;
    CHECK(std::fabs(i11 - 1) < 1e-5 && std::fabs(i12) < 1e-5 && std::fabs(i21) < 1e-5 && std::fabs(i22 - 1) < 1e-5,
          "U2 inverse Jacobian %g %g %g %g", i11, i12, i21, i22);
    // literal transcription of swancom5.ftn:170-192 (independent statement order check)
    const float DX1 = x1 - x2, DY1 = y1 - y2, DX2 = x1 - x3, DY2 = y1 - y3;
    const float DET = DY2 * DX1 - DY1 * DX2;
    CHECK(same_bits(m.det, DET) && same_bits(m.rdx[0], DY2 / DET) && same_bits(m.rdy[0], -DX2 / DET) && same_bits(m.rdx[1], -DY1 / DET) &&
              same_bits(m.rdy[1], DX1 / DET),
          "U2 SWGEOM transcription");
    // SWPSEL projection: a velocity along +grid-x (towards point 1 from point 2) is in the sweep
    CHECK(curv_in_sweep(real(dx1), real(dy1), m), "U2 forward velocity not in sweep");
    CHECK(!curv_in_sweep(real(-dx1), real(-dy1), m), "U2 backward velocity in sweep");
    // spherical scaling keeps the IXY order: rdy/LENDEG, rdx/(COSLAT*LENDEG)
    CurvMetric s = m;
    curv_sph_scale(real(0.88), real(111111.1), s);
    CHECK(same_bits(s.rdy[0], m.rdy[0] / real(111111.1)) && same_bits(s.rdx[1], m.rdx[1] / (real(0.88) * real(111111.1))), "U2 sph scale");
  }
  // U3 SWDIM DOUBLE site: REAL(X - DBLE(XOFFS)) and the first-point rule
  {
    float xc[6] = {500.123f, 4700.25f, 1234.567f, 1.0e7f + 1.f, 3.3f, -7.75f};
    float yc[6] = {300.5f, 301.0f, 999.999f, 2.0e7f, 0.1f, 5.5f};
    float xo, yo;
    curv_apply_offsets(3, 2, xc, yc, &xo, &yo);
    CHECK(same_bits(xo, 500.123f) && same_bits(yo, 300.5f), "U3 offsets");
    CHECK(xc[0] == 0.f && yc[0] == 0.f, "U3 first point zero");
    CHECK(same_bits(xc[1], static_cast<float>(4700.25 - static_cast<double>(500.123f))), "U3 double site x");
    CHECK(same_bits(yc[3], static_cast<float>(static_cast<double>(2.0e7f) - static_cast<double>(300.5f))), "U3 double site y");
  }
  // U4 SPROXY: two statements, two roundings; ux = 0 reproduces CGO*ECOS
  {
    const real cgo = real(7.123456), e = real(-0.3420201), ux = real(0.37);
    const real p = cgo * e;
    CHECK(same_bits(curr_cax(cgo, e, ux), p + ux), "U4 cax");
    CHECK(same_bits(curr_cax(cgo, e, real(0)), p), "U4 cax ux=0");
    CHECK(same_bits(curr_cay(cgo, e, ux), p + ux), "U4 cay");
  }
  // U5 SPROSD with currents degenerates to the no-current form when the current vanishes
  {
    CurvMetric m = curv_swgeom(real(100.), real(100.), real(60.), real(95.), real(103.), real(75.));
    const real dloc[5] = {real(5.), real(5.5), real(5.2), real(4.8), real(4.4)};
    const real z[5] = {real(0), real(0), real(0), real(0), real(0)};
    const CurrSprosdPoint p0 = curr_sprosd_point(m, dloc, z, z, true);
    const real kw[5] = {real(0.11), real(0.105), real(0.108), real(0.113), real(0.117)};
    const CurrSprosdFreq f = curr_sprosd_freq(m, real(0.9), kw, real(6.5), real(std::sinh(2.f * 0.55f)));
    const real cad_tmp = curr_cad_tmp(f, real(0.5), real(0.8660254));
    CHECK(curr_cas(p0, f, real(0.25), real(0.4330127), real(0.75)) == real(0), "U5 cas zero current");
    CHECK(same_bits(curr_cad(p0, cad_tmp, real(0.25), real(0.4330127), real(0.75)), cad_tmp), "U5 cad zero current");
    CHECK(curr_cas_nocur(p0, f) == real(0), "U5 cas nocur");
    // a uniform current has zero gradients: only CAST3/CAST4 (U . grad h) remain in Csigma
    const real ux[5] = {real(0.4), real(0.4), real(0.4), real(0.4), real(0.4)};
    const real uy[5] = {real(-0.2), real(-0.2), real(-0.2), real(-0.2), real(-0.2)};
    const CurrSprosdPoint pu = curr_sprosd_point(m, dloc, ux, uy, true);
    CHECK(pu.duxdx == real(0) && pu.duydy == real(0) && pu.duxdy == real(0) && pu.duydx == real(0), "U5 uniform gradients");
    CHECK(same_bits(curr_cas(pu, f, real(0.25), real(0.4330127), real(0.75)), f.cast1 * ((real(0) + ux[0] * pu.dhdx) + uy[0] * pu.dhdy)),
          "U5 cas uniform current");
    // gradient transcription of swancom5.ftn:1486
    CHECK(same_bits(pu.dhdx, real(0.5) * m.rdx[0] * (dloc[4] - dloc[1]) + real(0.5) * m.rdx[1] * (dloc[3] - dloc[2])), "U5 dhdx");
  }
  // U6 STRSSI interior bin, both neighbours solved, positive Csigma (upwind weights PN2 / PN1)
  {
    const float c1v = 0.02f, c2v = 0.03f, c3v = 0.05f, dsv = 0.07f, l50 = 0.1f, da0 = 1.0f, u60 = -0.2f, ra0 = 0.3f;
    real l5 = l50, da = da0, u6 = u60, ra = ra0, t0 = real(0), t1 = real(0);
    CurrSsiIn in{};
    in.is1 = false;
    in.ism = false;
    in.c1 = c1v;
    in.c2 = c2v;
    in.c3 = c3v;
    in.bin1 = true;
    in.bin3 = true;
    in.a1 = real(0);
    in.a3 = real(0);
    in.ds = dsv;
    in.s1 = real(0.5);
    in.s3 = real(0.6);
    in.pnums7 = real(0.5);
    curr_strssi(in, CurrSsiRow{&l5, &da, &u6, &ra, &t0, &t1});
    const float PNH = 1.f / (2.f * dsv), PN1 = (1.f - 0.5f) * PNH, PN2 = (1.f + 0.5f) * PNH;
    const float D12 = -(PN1 * c2v), D23 = PN2 * c2v;
    CHECK(same_bits(l5, l50 - PN2 * c1v), "U6 imat5l");
    CHECK(same_bits(u6, u60 + PN1 * c3v), "U6 imat6u");
    CHECK(same_bits(da, (da0 + D12) + D23), "U6 imatda");
    CHECK(same_bits(ra, (ra0 + 0.f) + 0.f), "U6 imatra");
    // lowest bin with negative Csigma: DIAG12 = -PCD1 - PCD2, C1 = 0
    real l5b = real(0), dab = real(0), u6b = real(0), rab = real(0);
    in.is1 = true;
    in.c1 = real(0);
    const float c2b = -0.04f, c3b = -0.01f, a3b = 2.0f;
    in.c2 = c2b;
    in.c3 = c3b;
    in.bin1 = false;
    in.bin3 = false;
    in.a3 = a3b;
    curr_strssi(in, CurrSsiRow{&l5b, &dab, &u6b, &rab, nullptr, nullptr});
    const float pcd2 = PNH * c2b;  // C1 = 0 is neither > 1E-8 nor < -1E-8
    const float pcd2u = PN1 * c2b, pcd3u = PN2 * c3b;
    CHECK(same_bits(dab, (0.f + (-(PNH * 0.f) - pcd2)) + pcd2u), "U6b imatda");
    CHECK(same_bits(rab, (0.f + 0.f) + -(pcd3u * a3b)), "U6b imatra");
    CHECK(l5b == real(0) && u6b == real(0), "U6b off-diagonals untouched");
  }
  // U7 SWPSEL current invariants
  {
    int32_t lo = 5, hi = 5;
    CHECK(curr_widen_dirs(&lo, &hi) == 3 && lo == 4 && hi == 6, "U7 widen 1");
    lo = 5;
    hi = 6;
    CHECK(curr_widen_dirs(&lo, &hi) == 3 && lo == 5 && hi == 7, "U7 widen 2");
    lo = 2;
    hi = 9;
    CHECK(curr_widen_dirs(&lo, &hi) == 8 && lo == 2 && hi == 9, "U7 widen none");
    CHECK(curr_isstop(2, 24) == 4 && curr_isstop(10, 24) == 10 && curr_isstop(1, 3) == 3, "U7 isstop");
  }
  // U8 relative wind and Collins current term
  {
    float rwx, rwy, w10, th;
    curr_relative_wind(3.f, 4.f, 1.f, 1.f, false, 6.2831855f, &rwx, &rwy, &w10, &th);
    CHECK(w10 == 5.f && rwx == 3.f, "U8 icur=0 ignores current");
    curr_relative_wind(3.f, 4.f, 3.f, 4.f, true, 6.2831855f, &rwx, &rwy, &w10, &th);
    CHECK(w10 == 0.f && th == 0.f, "U8 calm relative wind");
    const float fb = 0.01f, pb = 0.02f, cux = 0.5f, cuy = -1.0f, ce = 0.6f, cs = 0.8f, sq = 0.3f;
    const real sb = curr_sbot_collins(fb, pb, cux, cuy, ce, cs, sq);
    const float cu = cux * ce + cuy * cs;
    CHECK(cu < 0.f && same_bits(sb, fb + pb * (-cu) * sq), "U8 collins |CURR|");
    CHECK(curr_supercritical(3.f, 0.f, 0.5f, 9.81f) && !curr_supercritical(0.5f, 0.f, 4.f, 9.81f), "U8 blocking");
  }
}

// ======================================================================================================== oracle
using Key = std::tuple<int32_t, int32_t, int32_t, int32_t, int32_t, int32_t>;  // isolve, it, iter, sweep, ix, iy

struct Count {
  static constexpr size_t kFirstDiffs = 5;  // first mismatches kept for the JSON/stderr diagnostic
  int64_t compared = 0, mismatches = 0;
  std::vector<std::string> first;
  void cmp(bool ok) {
    ++compared;
    if (!ok) ++mismatches;
  }
  template <class F>
  void cmp(bool ok, F&& detail) {  // detail() is built only for the first kFirstDiffs mismatches
    ++compared;
    if (ok) return;
    ++mismatches;
    if (first.size() < kFirstDiffs) first.push_back(detail());
  }
};

uint32_t bits_of(float a) {
  uint32_t x;
  std::memcpy(&x, &a, 4);
  return x;
}

// "it=.. iter=.. sweep=.. ix=.. iy=.. <what> ic=.. is=.. id=.. got=0x.. (..) want=0x.. (..)": got = recomputed, want = oracle.
// Indices are 1-based (Fortran); ic/is/id = 0 when not applicable. Only [A-Za-z0-9 =.()+-_] characters: JSON-safe.
std::string diff_text(const Key& k, const char* what, int ic, int is, int id, float got, float want) {
  char b[256];
  std::snprintf(b, sizeof b, "it=%d iter=%d sweep=%d ix=%d iy=%d %s ic=%d is=%d id=%d got=0x%08x (%.9g) want=0x%08x (%.9g)",
                std::get<1>(k), std::get<2>(k), std::get<3>(k), std::get<4>(k), std::get<5>(k), what, ic, is, id, bits_of(got),
                static_cast<double>(got), bits_of(want), static_cast<double>(want));
  return b;
}

enum Mutant { kNone = 0, kMetric = 1, kDoppler = 2, kCgrad = 3 };

struct Solve {
  int32_t optg = 0, mxc = 0, myc = 0, mdc = 0, msc = 0, mcmvar = 0, micmax = 0, kspher = 0;
  std::vector<float> spcsig, spcdir, xc, yc, scalars;
  int32_t jdp1 = 0, jdp2 = 0, jvx2 = 0, jvy2 = 0;  // 1-based COMPDA columns
  float yoffs = 0.f;
  bool have_yoffs = false;
};

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> v;
  std::string cur;
  for (char ch : s) {
    if (ch == ',') {
      v.push_back(cur);
      cur.clear();
    } else if (ch != ' ') {
      cur.push_back(ch);
    }
  }
  if (!cur.empty()) v.push_back(cur);
  return v;
}

struct Oracle {
  swg::SpFile sp;
  std::string err;
  std::map<Key, std::map<std::string, const swg::SpRecord*>> pts;
  std::map<int32_t, std::vector<int32_t>> opts;  // iter -> iter.opt
  std::vector<std::string> opt_names;

  bool text(const swg::SpRecord& r, std::string* out) {
    std::vector<char> b(static_cast<size_t>(r.nbytes));
    if (!sp.read(r, b.data(), &err)) return false;
    out->assign(b.begin(), b.end());
    return true;
  }
  bool f32(const char* name, std::vector<float>* v) {
    const swg::SpRecord* r = sp.first(name);
    return r && sp.read_f32(*r, v, &err);
  }
  bool i32(const char* name, std::vector<int32_t>* v) {
    const swg::SpRecord* r = sp.first(name);
    return r && sp.read_i32(*r, v, &err);
  }
  int32_t opt(int32_t iter, const char* name) const {
    auto it = opts.find(iter);
    if (it == opts.end()) return -1;
    for (size_t i = 0; i < opt_names.size() && i < it->second.size(); ++i)
      if (opt_names[i] == name) return it->second[i];
    return -1;
  }
};

bool load_grd(const std::string& path, int32_t mxc, int32_t myc, std::vector<float>* x, std::vector<float>* y) {
  std::FILE* f = std::fopen(path.c_str(), "r");
  if (!f) return false;
  const size_t n = static_cast<size_t>(mxc) * static_cast<size_t>(myc);
  x->resize(n);
  y->resize(n);
  char tok[64];
  bool ok = true;
  for (size_t i = 0; i < 2 * n && ok; ++i) {
    if (std::fscanf(f, "%63s", tok) != 1) ok = false;
    else (i < n ? (*x)[i] : (*y)[i - n]) = std::strtof(tok, nullptr);  // IDLA = 3: rows IY = 1..MYC, IX fastest
  }
  std::fclose(f);
  return ok;
}

struct Result {
  Count offsets, swgeom, sproxy, anybin, sprosd, psel;
  int64_t rotated = 0, metric_tasks = 0, cas_nonzero = 0, cad_current = 0, points = 0;
  // SWOMPU fell back (PROPSL 0/1: ICMAX = 1/5 < nic): stencil slots ICMAX+1..nic of CGO/KWAVE/CAX/CAY were not written
  // for this task (swancom5.ftn:4795 SWAPAR and SPROXY loop IC = 1..ICMAX) and hold the previous task's values.
  int64_t icmax_short = 0, stale_slots = 0;
  std::string error;  // structural refusal (never a silent skip)
};

// Compare one point record group. mut = live mutant (perturbs the recomputation, never the oracle values).
void compare_point(Oracle& o, const Solve& s, const Key& key, const std::map<std::string, const swg::SpRecord*>& rec, Mutant mut,
                   Result* res) {
  const int32_t iter = std::get<2>(key);
  auto get = [&](const char* n) -> const swg::SpRecord* {
    auto it = rec.find(n);
    return it == rec.end() ? nullptr : it->second;
  };
  const swg::SpRecord *rst = get("pt.entry.stencil"), *rcd = get("pt.entry.COMPDA"), *rkw = get("pt.psel.KWAVE"), *rcg = get("pt.psel.CGO"),
                      *rcx = get("pt.psel.CAX"), *rcy = get("pt.psel.CAY"), *rrx = get("pt.psel.RDX"), *rry = get("pt.psel.RDY"),
                      *rab = get("pt.psel.ANYBIN"), *rlo = get("pt.psel.IDDLOW"), *rhi = get("pt.psel.IDDTOP"),
                      *rtot = get("pt.psel.IDTOT"), *rss = get("pt.psel.ISSTOP"), *rcas = get("pt.prosd.CAS"),
                      *rcad = get("pt.prosd.CAD");
  if (!rst || !rcd || !rkw || !rcg || !rcx || !rcy || !rrx || !rry) return;
  std::vector<int32_t> st, ab, lo, hi, tot, iss;
  std::vector<float> cd, kw, cg, cax, cay, rdx, rdy, cas, cad;
  if (!o.sp.read_i32(*rst, &st, &o.err) || !o.sp.read_f32(*rcd, &cd, &o.err) || !o.sp.read_f32(*rkw, &kw, &o.err) ||
      !o.sp.read_f32(*rcg, &cg, &o.err) || !o.sp.read_f32(*rcx, &cax, &o.err) || !o.sp.read_f32(*rcy, &cay, &o.err) ||
      !o.sp.read_f32(*rrx, &rdx, &o.err) || !o.sp.read_f32(*rry, &rdy, &o.err))
    return;
  // SWGENT (oracle/tools/swgsp.ftn90): st[0] = ICMAX as SWOMPU left it (swancom1.ftn:3054-3151), st[2] = nic = 5/7/13
  // from PROPSC alone. Only IC = 1..ICMAX of CGO/KWAVE/CAX/CAY are this task's values (SWAPAR swancom5.ftn:4795,
  // SPROXY swancom5.ftn DO IC = 1, ICMAX); slots ICMAX+1..nic are stale from an earlier task and are never compared.
  const int32_t icmax = st[0], nic = st[2], mdc = s.mdc, msc = s.msc, mic = s.micmax;
  if (nic < 5) return;  // dry / outside task (KCGRD(1) = 1)
  if (icmax < 1 || icmax > nic || nic > mic) {
    if (res->error.empty()) res->error = diff_text(key, "bad-stencil ICMAX/nic/MICMAX", icmax, nic, mic, 0.f, 0.f);
    return;
  }
  ++res->points;
  if (icmax < nic) {
    ++res->icmax_short;
    res->stale_slots += nic - icmax;
  }
  auto kc = [&](int ic) { return st[static_cast<size_t>(4 + ic - 1)]; };
  auto ixc = [&](int ic) { return st[static_cast<size_t>(4 + mic + ic - 1)]; };
  auto iyc = [&](int ic) { return st[static_cast<size_t>(4 + 2 * mic + ic - 1)]; };
  auto col = [&](int ic, int32_t j) { return cd[static_cast<size_t>((ic - 1) * s.mcmvar + j - 1)]; };
  auto a3 = [&](const std::vector<float>& v, int id, int is, int ic) {
    return v[static_cast<size_t>(((ic - 1) * msc + is) * mdc + id)];
  };
  auto ecos = [&](int id) { return s.spcdir[static_cast<size_t>(1 * mdc + id)]; };
  auto esin = [&](int id) { return s.spcdir[static_cast<size_t>(2 * mdc + id)]; };
  auto coscos = [&](int id) { return s.spcdir[static_cast<size_t>(3 * mdc + id)]; };
  auto sincos = [&](int id) { return s.spcdir[static_cast<size_t>(4 * mdc + id)]; };
  auto sinsin = [&](int id) { return s.spcdir[static_cast<size_t>(5 * mdc + id)]; };
  const int32_t icur = o.opt(iter, "ICUR"), irefr = o.opt(iter, "IREFR"), itfre = o.opt(iter, "ITFRE"), iqcm = o.opt(iter, "IQCM");
  const float pi = s.scalars[6], depmin = s.scalars[0];
  const float degrad = pi / 180.f;           // swanmain.ftn:1276
  const float rearth = 2.E7f / pi;           // swanmain.ftn:1449
  const float lendeg = rearth * pi / 180.f;  // swanpre1.ftn:828
  const float dop = mut == kDoppler ? 1.001f : 1.f;
  auto ux_of = [&](int ic) { return col(ic, s.jvx2) * dop; };
  auto uy_of = [&](int ic) { return col(ic, s.jvy2); };

  // [swgeom] from solve.XCGRID/YCGRID
  auto in_grid = [&](int ic) { return ixc(ic) >= 1 && ixc(ic) <= s.mxc && iyc(ic) >= 1 && iyc(ic) <= s.myc; };
  if (in_grid(1) && in_grid(2) && in_grid(3)) {
    auto X = [&](int ic) { return s.xc[static_cast<size_t>((iyc(ic) - 1) * s.mxc + ixc(ic) - 1)]; };
    auto Y = [&](int ic) { return s.yc[static_cast<size_t>((iyc(ic) - 1) * s.mxc + ixc(ic) - 1)]; };
    CurvMetric g = curv_swgeom(X(1), Y(1), X(2), Y(2), X(3), Y(3));
    bool sph_ok = true;
    if (s.kspher > 0) {
      sph_ok = s.have_yoffs;
      if (sph_ok) curv_sph_scale(std::cos(degrad * (Y(1) + s.yoffs)), lendeg, g);  // swancom5.ftn:200-201 (cosf)
    }
    if (mut == kMetric) g.rdx[0] = g.rdx[0] * 1.001f;
    if (sph_ok) {
      for (int k = 0; k < 2; ++k) {
        const float wx = rdx[static_cast<size_t>(k)], wy = rdy[static_cast<size_t>(k)];
        res->swgeom.cmp(same_bits(g.rdx[k], wx), [&] { return diff_text(key, "RDX", 0, 0, k + 1, g.rdx[k], wx); });
        res->swgeom.cmp(same_bits(g.rdy[k], wy), [&] { return diff_text(key, "RDY", 0, 0, k + 1, g.rdy[k], wy); });
      }
    }
  }
  // the oracle metric drives the downstream checks (isolates SWGEOM from SPROXY/SWPSEL/SPROSD)
  CurvMetric m{{rdx[0], rdx[1]}, {rdy[0], rdy[1]}, real(0)};
  ++res->metric_tasks;
  if (curv_is_rotated(m)) ++res->rotated;
  if (mut == kMetric) m.rdx[0] = m.rdx[0] * 1.001f;

  // [sproxy] IC = 1..ICMAX only (see above)
  for (int ic = 1; ic <= icmax; ++ic)
    for (int is = 0; is < msc; ++is)
      for (int id = 0; id < mdc; ++id) {
        float rx, ry;
        if (kc(ic) <= 1) {
          rx = 0.f;
          ry = 0.f;
        } else {
          const float cgo = cg[static_cast<size_t>((ic - 1) * msc + is)];
          rx = icur == 1 ? curr_cax(cgo, ecos(id), ux_of(ic)) : cgo * ecos(id);
          ry = icur == 1 ? curr_cay(cgo, esin(id), uy_of(ic)) : cgo * esin(id);
        }
        const float wx = a3(cax, id, is, ic), wy = a3(cay, id, is, ic);
        res->sproxy.cmp(same_bits(rx, wx), [&] { return diff_text(key, "CAX", ic, is + 1, id + 1, rx, wx); });
        res->sproxy.cmp(same_bits(ry, wy), [&] { return diff_text(key, "CAY", ic, is + 1, id + 1, ry, wy); });
      }
  // [anybin] (decided from the oracle CAX/CAY of IC = 1 and the (possibly mutated) metric)
  if (rab && o.sp.read_i32(*rab, &ab, &o.err)) {
    for (int is = 0; is < msc; ++is)
      for (int id = 0; id < mdc; ++id) {
        const int dec_is = (icur > 0) ? is : 0;  // swancom5.ftn:562/576
        const bool want = curv_in_sweep(a3(cax, id, dec_is, 1), a3(cay, id, dec_is, 1), m);
        const bool got = ab[static_cast<size_t>(is * mdc + id)] != 0;
        res->anybin.cmp(want == got, [&] { return diff_text(key, "ANYBIN(want=recomputed)", 1, is + 1, id + 1, want ? 1.f : 0.f, got ? 1.f : 0.f); });
      }
  }
  // [psel] current invariants
  if (icur == 1 && rtot && rss && o.sp.read_i32(*rtot, &tot, &o.err) && o.sp.read_i32(*rss, &iss, &o.err)) {
    if (tot[0] > 0) res->psel.cmp(tot[0] >= 3, [&] { return diff_text(key, "IDTOT>=3", 0, 0, 0, 3.f, float(tot[0])); });
    if (iss[0] > 0)
      res->psel.cmp(iss[0] >= (msc < 4 ? msc : 4), [&] { return diff_text(key, "ISSTOP>=MIN(4,MSC)", 0, 0, 0, float(msc < 4 ? msc : 4), float(iss[0])); });
  }
  // [sprosd]
  if (!rcas || !rcad || !rlo || !rhi) return;
  if (!o.sp.read_f32(*rcas, &cas, &o.err) || !o.sp.read_f32(*rcad, &cad, &o.err) || !o.sp.read_i32(*rlo, &lo, &o.err) ||
      !o.sp.read_i32(*rhi, &hi, &o.err))
    return;
  bool cadzero = false;  // swancom5.ftn:1422-1435
  for (int ic = 1; ic <= 5; ++ic)
    if (kc(ic) == 1 || col(ic, s.jdp1) <= depmin) cadzero = true;
  if (lo[0] == 9999 || hi[0] == -9999) return;  // IDTOT = 0: SPROSD loop range empty
  real dloc[5], ux[5], uy[5];
  for (int ic = 1; ic <= 5; ++ic) {
    dloc[ic - 1] = col(ic, s.jdp2);
    ux[ic - 1] = (icur == 1) ? ux_of(ic) : real(0);
    uy[ic - 1] = (icur == 1) ? uy_of(ic) : real(0);
  }
  CurrSprosdPoint p = curr_sprosd_point(m, dloc, ux, uy, icur == 1 && iqcm == 0);
  if (mut == kCgrad) p.duxdy = p.duxdy * 1.001f;
  float tanlat = 0.f;
  if (s.kspher > 0 && s.have_yoffs) {
    const float y1 = s.yc[static_cast<size_t>((iyc(1) - 1) * s.mxc + ixc(1) - 1)];
    tanlat = std::tan(degrad * (y1 + s.yoffs));  // swancom5.ftn:1915 (tanf)
  }
  for (int is = 0; is < msc; ++is) {
    real kwv[5];
    for (int ic = 1; ic <= 5; ++ic) kwv[ic - 1] = kw[static_cast<size_t>((ic - 1) * msc + is)];
    float kd1 = kwv[0] * dloc[0];  // swancom5.ftn:1576-1578
    if (kd1 > 30.0f) kd1 = 30.f;
    const float vlsinh = std::sinh(2.f * kd1);
    const CurrSprosdFreq f = curr_sprosd_freq(m, s.spcsig[static_cast<size_t>(is)], kwv, cg[static_cast<size_t>(is)], vlsinh);
    for (int32_t iddum = lo[0] - 1; iddum <= hi[0] + 1; ++iddum) {
      const int id = ((iddum - 1 + mdc) % mdc);  // 0-based of MOD(IDDUM-1+MDC,MDC)+1
      if (id < 0) continue;                       // Fortran would index ID = 0 here: never compared, never guessed
      float wcas, wcad;
      if (cadzero) {
        wcas = 0.f;
        wcad = 0.f;
      } else {
        const real tmp = curr_cad_tmp(f, ecos(id), esin(id));
        if (icur == 0) {
          wcas = curr_cas_nocur(p, f);
          wcad = tmp;
        } else {
          wcas = curr_cas(p, f, coscos(id), sincos(id), sinsin(id));
          wcad = curr_cad(p, tmp, coscos(id), sincos(id), sinsin(id));
          if (wcas != 0.f) ++res->cas_nonzero;
          if (!same_bits(wcad, tmp)) ++res->cad_current;
        }
        if (itfre == 0) wcas = 0.f;  // swancom5.ftn:1649-1655
        if (irefr == 0) wcad = 0.f;  // swancom5.ftn:1657-1663
      }
      if (s.kspher > 0 && irefr != 0) {  // swancom1.ftn:3397-3404 DSPHER after SPROSD (also on the CAD = 0 guard)
        if (!s.have_yoffs) continue;
        const float cttmp = ecos(id) * tanlat / rearth;  // swancom5.ftn:1918
        wcad = curr_dspher(wcad, a3(cax, id, is, 1), a3(cay, id, is, 1), ecos(id), esin(id), cttmp);
      }
      const float ocas = a3(cas, id, is, 1), ocad = a3(cad, id, is, 1);
      res->sprosd.cmp(same_bits(wcas, ocas), [&] { return diff_text(key, "CAS", 1, is + 1, id + 1, wcas, ocas); });
      res->sprosd.cmp(same_bits(wcad, ocad), [&] { return diff_text(key, "CAD", 1, is + 1, id + 1, wcad, ocad); });
    }
  }
}

bool run_pass(Oracle& o, const Solve& s, Mutant mut, Result* res) {
  for (auto& kv : o.pts) compare_point(o, s, kv.first, kv.second, mut, res);
  return o.err.empty() && res->error.empty();
}

void jcount(std::FILE* f, const char* name, const Count& c, bool comma) {
  std::fprintf(f, "  \"%s\": {\"compared\": %lld, \"mismatches\": %lld}%s\n", name, static_cast<long long>(c.compared),
               static_cast<long long>(c.mismatches), comma ? "," : "");
}

int oracle_mode(const std::string& cs, const std::string& spath, const std::string& grd, const std::string& out) {
  Oracle o;
  if (!o.sp.open(spath, &o.err)) {
    std::fprintf(stderr, "[m4_full] cannot open %s: %s\n", spath.c_str(), o.err.c_str());
    return 2;
  }
  Solve s;
  std::vector<int32_t> dims, cols;
  std::string cnames, onames;
  if (!o.i32("solve.dims", &dims) || !o.f32("solve.SPCSIG", &s.spcsig) || !o.f32("solve.SPCDIR", &s.spcdir) ||
      !o.f32("solve.scalars", &s.scalars) || !o.f32("solve.XCGRID", &s.xc) || !o.f32("solve.YCGRID", &s.yc) ||
      !o.i32("solve.compda.cols", &cols) || !o.sp.first("solve.compda.names") || !o.text(*o.sp.first("solve.compda.names"), &cnames) ||
      !o.sp.first("iter.opt.names") || !o.text(*o.sp.first("iter.opt.names"), &onames)) {
    std::fprintf(stderr, "[m4_full] missing solve records in %s %s\n", spath.c_str(), o.err.c_str());
    return 2;
  }
  s.optg = dims[0];
  s.mxc = dims[1];
  s.myc = dims[2];
  s.mdc = dims[4];
  s.msc = dims[5];
  s.mcmvar = dims[6];
  s.micmax = dims[9];
  s.kspher = dims[13];
  const std::vector<std::string> cn = split_csv(cnames);
  for (size_t i = 0; i < cn.size() && i < cols.size(); ++i) {
    if (cn[i] == "JDP1") s.jdp1 = cols[i];
    if (cn[i] == "JDP2") s.jdp2 = cols[i];
    if (cn[i] == "JVX2") s.jvx2 = cols[i];
    if (cn[i] == "JVY2") s.jvy2 = cols[i];
  }
  o.opt_names = split_csv(onames);
  if (s.jdp1 <= 0 || s.jdp2 <= 0 || s.jvx2 <= 0 || s.jvy2 <= 0) {
    std::fprintf(stderr, "[m4_full] COMPDA column map incomplete\n");
    return 2;
  }
  for (const swg::SpRecord& r : o.sp.records()) {
    if (r.name == "iter.opt") {
      std::vector<int32_t> v;
      if (o.sp.read_i32(r, &v, &o.err)) o.opts[r.iter] = v;
    } else if (r.cls == 2 && (r.name.rfind("pt.entry.", 0) == 0 || r.name.rfind("pt.psel.", 0) == 0 || r.name.rfind("pt.prosd.", 0) == 0)) {
      o.pts[Key{r.isolve, r.it, r.iter, r.sweep, r.ix, r.iy}][r.name] = &r;
    }
  }
  // admission: the branches this comparator ports (anything else is refused, never compared)
  for (const auto& kv : o.opts) {
    const int32_t it = kv.first;
    if (o.opt(it, "IDIFFR") != 0 || o.opt(it, "IQCM") != 0 || o.opt(it, "DYNDEP") != 0) {
      std::fprintf(stderr, "[m4_full] unsupported options at iter %d (IDIFFR/IQCM/DYNDEP)\n", it);
      return 2;
    }
  }
  for (const swg::SpRecord& r : o.sp.records()) {
    if (r.name != "iter.pnums") continue;
    std::vector<float> pn;
    if (!o.sp.read_f32(r, &pn, &o.err) || pn.size() < 36) return 2;
    // PNUMS(29) Ctheta frequency limiter, PNUMS(32) CAD method, PNUMS(33)/(35) CFL limiters (swanmain.ftn:1583-1594)
    if (pn[28] != 0.f || pn[31] != 1.f || pn[32] != 0.f || pn[34] != 0.f) {
      std::fprintf(stderr, "[m4_full] unsupported PNUMS(29/32/33/35) = %g %g %g %g\n", double(pn[28]), double(pn[31]), double(pn[32]),
                   double(pn[34]));
      return 2;
    }
  }
  Result clean;
  // [offsets] OPTG = 3: the .grd as SWAN read it, shifted by SWDIM
  if (s.optg == 3 && grd != "-") {
    std::vector<float> gx, gy;
    if (!load_grd(grd, s.mxc, s.myc, &gx, &gy)) {
      std::fprintf(stderr, "[m4_full] cannot read %s\n", grd.c_str());
      return 2;
    }
    s.yoffs = gy[0];
    s.have_yoffs = true;
    float xo, yo;
    curv_apply_offsets(s.mxc, s.myc, gx.data(), gy.data(), &xo, &yo);
    for (size_t i = 0; i < gx.size(); ++i) {
      const Key k0{0, 0, 0, 0, static_cast<int32_t>(i % static_cast<size_t>(s.mxc)) + 1, static_cast<int32_t>(i / static_cast<size_t>(s.mxc)) + 1};
      clean.offsets.cmp(same_bits(gx[i], s.xc[i]), [&] { return diff_text(k0, "XCGRID", 0, 0, 0, gx[i], s.xc[i]); });
      clean.offsets.cmp(same_bits(gy[i], s.yc[i]), [&] { return diff_text(k0, "YCGRID", 0, 0, 0, gy[i], s.yc[i]); });
    }
  }
  const bool ok_clean = run_pass(o, s, kNone, &clean);
  const int32_t icur = o.opt(1, "ICUR");
  struct Mut {
    const char* name;
    Mutant m;
    bool applies;
    Result r;
  } muts[3] = {{"metric", kMetric, true, {}}, {"doppler", kDoppler, icur == 1, {}}, {"cgrad", kCgrad, icur == 1, {}}};
  bool ok = ok_clean;
  for (Mut& mu : muts)
    if (mu.applies) ok = run_pass(o, s, mu.m, &mu.r) && ok;
  auto total = [](const Result& r) {
    Count c;
    for (const Count* x : {&r.swgeom, &r.sproxy, &r.anybin, &r.sprosd}) {
      c.compared += x->compared;
      c.mismatches += x->mismatches;
    }
    return c;
  };
  // verdict
  const Count tc = total(clean);
  bool pass = ok && tc.compared > 0 && tc.mismatches == 0 && clean.offsets.mismatches == 0 && clean.psel.mismatches == 0 &&
              clean.swgeom.compared > 0 && clean.sproxy.compared > 0 && clean.sprosd.compared > 0;
  const bool want_rot = s.optg == 3;
  pass = pass && (want_rot ? clean.rotated > 0 : clean.rotated == 0);
  if (s.optg == 3) pass = pass && clean.offsets.compared > 0;
  if (icur == 1) pass = pass && clean.cas_nonzero > 0 && clean.cad_current > 0;
  for (const Mut& mu : muts) {
    if (!mu.applies) continue;
    const Count mc = total(mu.r);
    pass = pass && mc.compared > 0 && mc.mismatches > 0;
  }
  std::FILE* f = std::fopen(out.c_str(), "w");
  if (!f) return 2;
  std::fprintf(f, "{\n  \"case\": \"%s\",\n  \"optg\": %d,\n  \"kspher\": %d,\n  \"icur\": %d,\n  \"points\": %lld,\n", cs.c_str(), s.optg,
               s.kspher, icur, static_cast<long long>(clean.points));
  jcount(f, "offsets", clean.offsets, true);
  jcount(f, "swgeom", clean.swgeom, true);
  jcount(f, "sproxy", clean.sproxy, true);
  jcount(f, "anybin", clean.anybin, true);
  jcount(f, "sprosd", clean.sprosd, true);
  jcount(f, "psel", clean.psel, true);
  std::fprintf(f,
               "  \"witness\": {\"metric_tasks\": %lld, \"rotated\": %lld, \"cas_nonzero\": %lld, \"cad_current\": %lld, "
               "\"icmax_short\": %lld, \"stale_slots\": %lld},\n",
               static_cast<long long>(clean.metric_tasks), static_cast<long long>(clean.rotated), static_cast<long long>(clean.cas_nonzero),
               static_cast<long long>(clean.cad_current), static_cast<long long>(clean.icmax_short),
               static_cast<long long>(clean.stale_slots));
  // first_diffs: up to Count::kFirstDiffs clean mismatches per comparison (also on stderr)
  std::fprintf(f, "  \"first_diffs\": {");
  {
    const std::pair<const char*, const Count*> fd[] = {{"offsets", &clean.offsets}, {"swgeom", &clean.swgeom}, {"sproxy", &clean.sproxy},
                                                       {"anybin", &clean.anybin},   {"sprosd", &clean.sprosd}, {"psel", &clean.psel}};
    bool fdfirst = true;
    for (const auto& e : fd) {
      std::fprintf(f, "%s\"%s\": [", fdfirst ? "" : ", ", e.first);
      for (size_t i = 0; i < e.second->first.size(); ++i) {
        std::fprintf(f, "%s\"%s\"", i ? ", " : "", e.second->first[i].c_str());
        std::fprintf(stderr, "[m4_full] %s %s diff %zu: %s\n", cs.c_str(), e.first, i + 1, e.second->first[i].c_str());
      }
      std::fprintf(f, "]");
      fdfirst = false;
    }
  }
  std::fprintf(f, "},\n");
  std::fprintf(f, "  \"mutants\": {");
  bool first = true;
  for (const Mut& mu : muts) {
    if (!mu.applies) continue;
    const Count mc = total(mu.r);
    std::fprintf(f, "%s\"%s\": {\"compared\": %lld, \"mismatches\": %lld, \"killed\": %s}", first ? "" : ", ", mu.name,
                 static_cast<long long>(mc.compared), static_cast<long long>(mc.mismatches),
                 (mc.compared > 0 && mc.mismatches > 0) ? "true" : "false");
    first = false;
  }
  std::fprintf(f, "},\n  \"reader_error\": \"%s\",\n  \"stencil_error\": \"%s\",\n  \"pass\": %s\n}\n", o.err.empty() ? "" : "yes",
               clean.error.c_str(), pass ? "true" : "false");
  if (!clean.error.empty()) std::fprintf(stderr, "[m4_full] %s stencil refusal: %s\n", cs.c_str(), clean.error.c_str());
  std::fclose(f);
  std::printf("[m4_full] %s: %s (compared %lld, mismatches %lld, rotated %lld/%lld, cas_nonzero %lld, cad_current %lld)\n", cs.c_str(),
              pass ? "PASS" : "FAIL", static_cast<long long>(tc.compared), static_cast<long long>(tc.mismatches),
              static_cast<long long>(clean.rotated), static_cast<long long>(clean.metric_tasks), static_cast<long long>(clean.cas_nonzero),
              static_cast<long long>(clean.cad_current));
  return pass ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--unit") {
    unit_tests();
    std::printf("[m4_full] unit: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
  }
  if (argc == 6 && std::string(argv[1]) == "--oracle") return oracle_mode(argv[2], argv[3], argv[4], argv[5]);
  std::fprintf(stderr, "usage: %s --unit | --oracle <case> <inst.swgsp> <grd|-> <out.json>\n", argv[0]);
  return 2;
}
