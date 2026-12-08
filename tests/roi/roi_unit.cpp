// roi_unit.cpp -- unit tests of the swanout1-exact ROI extractor (lane m2-roi-extract).
//
//   roi_unit [--cpu-only] [--json out.json] [--atan2-n N]
//
//  U1 atan2f_cr == glibc 2.44 atan2f (CORE-MATH, correctly rounded) bit for bit: Annex-F special values, edge
//     magnitudes, 3 random families; the double-double path forced on every finite input; slow-path hunt
//  U2 the same inputs on the device (cr and forced dd) == host                                      [cuda]
//  U3 SWAN helpers: EQREAL, DEGCNV / ANGDEG on hand-derived values
//  U4 refusals (fail closed, nothing written): ABI, options, grid, selection, state, active list, backend
//  U5 synthetic randomized states (exception nodes, dry nodes, zero/negative/denormal bins, padded strides,
//     both layouts, NULL columns, every quantity subset): cpu batch == cpu singles; cuda == cpu       [cuda]
//  U6 tiler: Tenerife profiles on the 11 GiB and 32 GiB budgets, every B in 1..1000: tiles sum to B, differ by
//     at most one, peak <= budget, max_resident = floor((budget - shared) / per_case)
//  U7 convergence receipt from the surfspot NUM STOPC deck line, inverse config guard, nestbnd + PBOT/cf guards
//  U8 cross-stream ordering: extraction A on stream A, extraction B (other active list, other outputs) and a
//     download of A's outputs on stream B with no host sync in between; A, B and the stream-B download == cpu   [cuda]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "roi/roi_capi.h"
#include "roi/roi_extract.h"
#include "roi/roi_internal.h"
#ifdef SWG_HAVE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

int g_fail = 0;
std::ostringstream g_js;
bool g_first = true;

void result(const char* name, uint64_t checked, uint64_t failed, const std::string& extra = "") {
  std::printf("[roi_unit] %-34s checked %10llu failed %llu %s\n", name, static_cast<unsigned long long>(checked),
              static_cast<unsigned long long>(failed), extra.c_str());
  g_js << (g_first ? "" : ",\n") << "  \"" << name << "\": {\"checked\": " << checked << ", \"failed\": " << failed;
  if (!extra.empty()) g_js << ", \"note\": \"" << extra << "\"";
  g_js << "}";
  g_first = false;
  if (failed) ++g_fail;
}

uint32_t bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}
float fromb(uint32_t u) {
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}

struct Rng {  // splitmix64
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  uint32_t u32() { return static_cast<uint32_t>(next() >> 32); }
  double uni() { return static_cast<double>(next() >> 11) * 0x1p-53; }
  int range(int n) { return static_cast<int>(next() % static_cast<uint64_t>(n)); }
};

float ref_atan2f(float y, float x) {
  volatile float vy = y, vx = x;  // the glibc call itself, never constant-folded
  return ::atan2f(vy, vx);
}

// ---- U1/U2 ------------------------------------------------------------------------------------------------------
void test_atan2(bool cuda, size_t nrand) {
  std::vector<float> ys, xs;
  const float sp[] = {0.0f, -0.0f, INFINITY, -INFINITY, 1.0f, -1.0f, 1e-45f, -1e-45f, 1.17549435e-38f, 3.4028235e38f,
                      -3.4028235e38f, 0.5f, 2.0f, 1e-20f, 1e20f, 3.0f, -7.0f, 1.0000001f, 0.99999994f};
  for (float a : sp)
    for (float b : sp) {
      ys.push_back(a);
      xs.push_back(b);
    }
  // exact rounding-boundary ratios (reachable only with a subnormal result): atan(z) < z = midpoint -> toward zero
  for (int k : {1, 3, 5, 7, 9, 255, 16777215}) {
    for (float sy : {1.0f, -1.0f}) {
      ys.push_back(sy * std::ldexp(static_cast<float>(k), -50));
      xs.push_back(std::ldexp(1.0f, 100));
      ys.push_back(sy * std::ldexp(static_cast<float>(k), -60));
      xs.push_back(std::ldexp(1.0f, 90));
    }
  }
  Rng r{12345};
  for (size_t i = 0; i < nrand; ++i) {
    float y, x;
    switch (i % 3) {
      case 0:  // any finite bits
        do { y = fromb(r.u32()); } while (!std::isfinite(y));
        do { x = fromb(r.u32()); } while (!std::isfinite(x));
        break;
      case 1:  // SWOEXA EEX/EEY magnitudes: signed sums of energy densities
        y = static_cast<float>((r.uni() * 2 - 1) * std::ldexp(1.0, r.range(40) - 30));
        x = static_cast<float>((r.uni() * 2 - 1) * std::ldexp(1.0, r.range(40) - 30));
        break;
      default:  // dense near-equal ratios (rounding-hard region of the fast path)
        x = static_cast<float>(1.0 + r.uni());
        y = static_cast<float>(x * (r.uni() * 4 - 2));
        if (r.u32() & 1) x = -x;
    }
    ys.push_back(y);
    xs.push_back(x);
  }
  const size_t n = ys.size();
  std::vector<float> ref(n), cr(n), ddv(n);
  uint64_t bad_cr = 0, bad_dd = 0, slow = 0, und = 0, dd_checked = 0, nan_cases = 0;
  for (size_t i = 0; i < n; ++i) {
    ref[i] = ref_atan2f(ys[i], xs[i]);
    const auto a = swg::roi::atan2f_cr(ys[i], xs[i]);
    cr[i] = a.v;
    slow += static_cast<uint64_t>(a.slow);
    und += static_cast<uint64_t>(a.undecided);
    if (bits(a.v) != bits(ref[i])) {
      if (++bad_cr <= 5) std::printf("  atan2f_cr(%a, %a) = %a, glibc %a\n", static_cast<double>(ys[i]),
                                     static_cast<double>(xs[i]), static_cast<double>(a.v), static_cast<double>(ref[i]));
    }
    if (std::isfinite(ys[i]) && std::isfinite(xs[i]) && ys[i] != 0.0f && xs[i] != 0.0f) {
      const auto d = swg::roi::atan2f_dd(ys[i], xs[i]);
      ddv[i] = d.v;
      ++dd_checked;
      und += static_cast<uint64_t>(d.undecided);
      if (bits(d.v) != bits(ref[i]) && ++bad_dd <= 5)
        std::printf("  atan2f_dd(%a, %a) = %a, glibc %a\n", static_cast<double>(ys[i]), static_cast<double>(xs[i]),
                    static_cast<double>(d.v), static_cast<double>(ref[i]));
    } else {
      ddv[i] = cr[i];
    }
    nan_cases += std::isnan(ref[i]) ? 1u : 0u;
  }
  // slow-path hunt: the fast path's +-2^-47 bracket straddles a float rounding boundary ~once per 2^23 inputs
  uint64_t hunt = 0, hunt_slow = 0, hunt_bad = 0;
  for (uint64_t i = 0; i < (uint64_t{1} << 25) && hunt_slow < 4; ++i) {
    const float x = static_cast<float>(1.0 + r.uni());
    const float y = static_cast<float>(0.25 + r.uni());
    ++hunt;
    const auto a = swg::roi::atan2f_cr(y, x);
    if (a.slow) {
      ++hunt_slow;
      if (bits(a.v) != bits(ref_atan2f(y, x))) ++hunt_bad;
      und += static_cast<uint64_t>(a.undecided);
    }
  }
  char note[160];
  std::snprintf(note, sizeof note, "fast-path fallbacks %llu, undecided %llu, slow-path hunt %llu/%llu (bad %llu)",
                static_cast<unsigned long long>(slow), static_cast<unsigned long long>(und),
                static_cast<unsigned long long>(hunt_slow), static_cast<unsigned long long>(hunt),
                static_cast<unsigned long long>(hunt_bad));
  result("U1_atan2f_cr_eq_glibc", n, bad_cr, note);
  result("U1_atan2f_dd_forced_eq_glibc", dd_checked, bad_dd);
  result("U1_atan2_slow_path_reached", 1, hunt_slow == 0 || hunt_bad != 0 || und != 0 ? 1 : 0, note);
  if (!cuda) return;
  std::vector<float> dout(n);
  std::vector<int32_t> fl(n);
  uint64_t bad_dev = 0;
  if (swg::roi::cuda_selftest_atan2(0, ys.data(), xs.data(), static_cast<int32_t>(n), dout.data(), fl.data()) != 0) {
    result("U2_cuda_atan2f_cr_eq_host", 0, 1, "device selftest failed");
    return;
  }
  for (size_t i = 0; i < n; ++i) {
    const bool both_nan = std::isnan(dout[i]) && std::isnan(cr[i]);  // NaN payload: unreachable from SWOEXA
    if (bits(dout[i]) != bits(cr[i]) && !both_nan) ++bad_dev;
  }
  result("U2_cuda_atan2f_cr_eq_host", n, bad_dev);
  bad_dev = 0;
  if (swg::roi::cuda_selftest_atan2(1, ys.data(), xs.data(), static_cast<int32_t>(n), dout.data(), fl.data()) != 0) {
    result("U2_cuda_atan2f_dd_eq_host", 0, 1, "device selftest failed");
    return;
  }
  uint64_t chk = 0;
  for (size_t i = 0; i < n; ++i)
    if (std::isfinite(ys[i]) && std::isfinite(xs[i]) && ys[i] != 0.0f && xs[i] != 0.0f) {
      ++chk;
      if (bits(dout[i]) != bits(ddv[i])) ++bad_dev;
    }
  result("U2_cuda_atan2f_dd_eq_host", chk, bad_dev);
}

// ---- U3 ---------------------------------------------------------------------------------------------------------
void test_helpers() {
  using namespace swg::roi;
  uint64_t n = 0, bad = 0;
  auto chk = [&](bool ok, const char* what) {
    ++n;
    if (!ok) {
      ++bad;
      std::printf("  helper check failed: %s\n", what);
    }
  };
  const float tiny = 1.17549435e-38f;  // FLT_MIN (TINY in EQREAL)
  chk(eqreal(1.0f, 1.0f), "eqreal equal");
  chk(!eqreal(1.0f, 1.0000001f), "eqreal 1 ulp at 1 differs");
  chk(eqreal(0.0f, tiny), "eqreal |diff| = FLT_MIN is equal (not GT)");
  chk(!eqreal(0.0f, std::nextafter(tiny, 1.0f)), "eqreal |diff| > FLT_MIN");
  chk(eqreal(-9.0f, -9.0f), "eqreal OVEXCV");
  // DEGCNV (swanser.ftn): cartesian keeps [0,360); nautical = 180 + DNORTH - degree, normalised
  chk(degcnv(0.0f, 0, 90.0f) == 0.0f, "degcnv cart 0");
  chk(degcnv(-90.0f, 0, 90.0f) == 270.0f, "degcnv cart -90");
  chk(degcnv(0.0f, 1, 90.0f) == 270.0f, "degcnv naut 0 -> 270");
  chk(degcnv(90.0f, 1, 90.0f) == 180.0f, "degcnv naut 90 -> 180");
  chk(degcnv(270.0f, 1, 90.0f) == 0.0f, "degcnv naut 270 -> 0");
  chk(degcnv(0.0f, 1, 80.0f) == 260.0f, "degcnv naut 0, NOR 80 -> 260");
  chk(angdeg(3.14159274f, 3.14159274f) == 180.0f, "angdeg pi");
  // SWOEXA type 13 wrap before DEGCNV (swanout1.ftn:3909-3914), nautical: the wrap is not subsumed by DEGCNV here
  {
    int32_t fl = 0;
    const float d = fromb(0xc314fc89u);  // -148.98647
    volatile float w = d + 360.0f;       // SWAN: DIRDEG = DIRDEG + 360.
    volatile float v = (180.0f + 90.0f) - w;  // DEGCNV: 180. + DNORTH - DEGREE (then normalised below)
    float want = v;
    if (want < 0.0f) want = std::fmod(want, 360.0f) + 360.0f;
    chk(bits(dir_wrap_degcnv(d, 1, 90.0f, fl)) == bits(want) && bits(want) == 0x426bf224u && (fl & SWG_ROI_W_DIR_WRAP),
        "DIR wrap + DEGCNV nautical (-148.98647 -> 58.986465)");
    fl = 0;
    chk(dir_wrap_degcnv(12.5f, 1, 90.0f, fl) == 257.5f && fl == 0, "no wrap for DIRDEG >= 0");
  }
  result("U3_swan_helpers", n, bad);
}

// ---- synthetic problem ------------------------------------------------------------------------------------------
struct Synth {
  int mxc, myc, mcgrd, mdc, msc;
  std::vector<int32_t> kgrpnt;
  std::vector<float> sig, spcdir;
  SwgRoiGrid g{};
  SwgRoiSwanParams p{};
  void build(Rng& r, int mx, int my, int md, int ms, int bnaut) {
    mxc = mx;
    myc = my;
    mdc = md;
    msc = ms;
    kgrpnt.assign(static_cast<size_t>(mx * my), 1);
    int k = 1;
    for (auto& v : kgrpnt) v = (r.range(6) == 0) ? 1 : ++k;  // ~1/6 exception nodes
    mcgrd = k;
    sig.resize(static_cast<size_t>(ms));
    for (int i = 0; i < ms; ++i) sig[static_cast<size_t>(i)] = static_cast<float>(0.25 * std::pow(1.1, i));
    spcdir.assign(static_cast<size_t>(md) * 6, 0.0f);
    for (int i = 0; i < md; ++i) {
      const float th = static_cast<float>(2.0 * M_PI * (i + 0.5) / md);
      spcdir[static_cast<size_t>(i)] = th;
      spcdir[static_cast<size_t>(md + i)] = std::cos(th);
      spcdir[static_cast<size_t>(2 * md + i)] = std::sin(th);
    }
    g = SwgRoiGrid{SWG_ROI_ABI_VERSION, mx, my, mcgrd, md, ms, kgrpnt.data(), sig.data(), spcdir.data()};
    swg_roi_default_params(&p);
    p.ddir = static_cast<float>(2.0 * M_PI / md);
    p.frintf = std::log(1.1f);
    p.frinth = std::sqrt(std::exp(p.frintf));
    p.pwtail1 = 4.0f;
    p.pi = 3.14159274f;
    p.depmin = 0.05f;
    p.rho = 1025.0f;
    p.grav = 9.81f;
    p.bnaut = bnaut;
    p.inrhog = r.range(2);
  }
};

// states: nslot slots with padded strides; returns arrays [slot][k][bins] (+ pad) and columns
struct SynthState {
  std::vector<float> ac2, dep2, qb, dsxs, ubot;
  int64_t sstride, pstride, cstride;
  void fill(Rng& r, const Synth& s, int nslot, int layout) {
    pstride = static_cast<int64_t>(s.mdc) * s.msc + r.range(3);
    sstride = pstride * s.mcgrd + r.range(5);
    cstride = s.mcgrd + r.range(4);
    ac2.assign(static_cast<size_t>(sstride) * static_cast<size_t>(nslot), 0.0f);
    dep2.assign(static_cast<size_t>(cstride) * static_cast<size_t>(nslot), 0.0f);
    qb = dsxs = ubot = dep2;
    for (int sl = 0; sl < nslot; ++sl) {
      const int mode = sl % 5;  // 0 random, 1 calm, 2 peaked last bin, 3 peaked first bin, 4 sparse with negatives
      for (int k = 0; k < s.mcgrd; ++k) {
        const size_t c = static_cast<size_t>(sl) * static_cast<size_t>(cstride) + static_cast<size_t>(k);
        const int dmode = r.range(8);
        dep2[c] = dmode == 0 ? 0.03f : (dmode == 1 ? -1.0f : (dmode == 2 ? 0.05f : static_cast<float>(0.1 + 20 * r.uni())));
        qb[c] = static_cast<float>(r.uni());
        dsxs[c] = static_cast<float>(r.uni() * 1e-3);
        ubot[c] = (r.range(10) == 0) ? -10.0f : static_cast<float>(r.uni());
        for (int is = 0; is < s.msc; ++is)
          for (int id = 0; id < s.mdc; ++id) {
            float v = 0.0f;
            switch (mode) {
              case 0: v = static_cast<float>(r.uni() * 1e-2); break;
              case 1: v = 0.0f; break;
              case 2: v = is == s.msc - 1 ? 1.0f : static_cast<float>(r.uni() * 1e-3); break;
              case 3: v = is == 0 ? 1.0f : static_cast<float>(r.uni() * 1e-3); break;
              default: {
                const int t = r.range(6);
                v = t == 0 ? -static_cast<float>(r.uni() * 1e-6) : (t == 1 ? 1e-41f : (t < 4 ? 0.0f : static_cast<float>(r.uni())));
              }
            }
            const int64_t off = layout == SWG_ROI_LAYOUT_DIR_FAST ? static_cast<int64_t>(is) * s.mdc + id
                                                                  : static_cast<int64_t>(id) * s.msc + is;
            ac2[static_cast<size_t>(sl * sstride + k * pstride + off)] = v;
          }
      }
    }
  }
  SwgRoiState view(const float* a, const float* d, const float* q, const float* x, const float* u, int layout) const {
    return SwgRoiState{SWG_ROI_ABI_VERSION, a, sstride, pstride, layout, d, q, x, u, cstride};
  }
};

struct Out {
  std::vector<float> v, sp;
  std::vector<uint8_t> m;
  std::vector<SwgRoiPeakWitness> w;
  SwgRoiOutputs o(size_t na, size_t nroi, size_t nq, size_t nsp, size_t nspec) {
    v.assign(na * nroi * nq, -12345.0f);
    m.assign(na * nroi, 7);
    w.assign(na * nroi, SwgRoiPeakWitness{});
    sp.assign(na * nsp * nspec, -12345.0f);
    return SwgRoiOutputs{v.data(), m.data(), w.data(), nsp ? sp.data() : nullptr};
  }
};

bool same(const Out& a, size_t ra, const Out& b, size_t rb, size_t nroi, size_t nq, size_t nsp, size_t nspec) {
  return std::memcmp(&a.v[ra * nroi * nq], &b.v[rb * nroi * nq], nroi * nq * 4) == 0 &&
         std::memcmp(&a.m[ra * nroi], &b.m[rb * nroi], nroi) == 0 &&
         std::memcmp(&a.w[ra * nroi], &b.w[rb * nroi], nroi * sizeof(SwgRoiPeakWitness)) == 0 &&
         (nsp == 0 || std::memcmp(&a.sp[ra * nsp * nspec], &b.sp[rb * nsp * nspec], nsp * nspec * 4) == 0);
}

// ---- U4 ---------------------------------------------------------------------------------------------------------
void test_refusals(bool cuda) {
  Rng r{777};
  Synth s;
  s.build(r, 5, 4, 12, 8, 1);
  SynthState st;
  st.fill(r, s, 2, 0);
  std::vector<int32_t> roi = {0, 3, 7, 19}, qty = {SWG_ROI_HS, SWG_ROI_QB, SWG_ROI_DISSURF}, sparse = {1};
  auto sel0 = [&]() {
    return SwgRoiSelection{SWG_ROI_ABI_VERSION, 2, static_cast<int32_t>(roi.size()), roi.data(),
                           static_cast<int32_t>(qty.size()), qty.data(), 1, sparse.data(), 0, 1, 1};
  };
  uint64_t n = 0, bad = 0;
  auto expect = [&](int32_t got, int32_t want, const char* what) {
    ++n;
    if (got != want) {
      ++bad;
      std::printf("  refusal %s: got %d (%s) want %d\n", what, got, swg_roi_status_str(got), want);
    }
  };
  auto create = [&](SwgRoiGrid g, SwgRoiSwanParams p, SwgRoiSelection sl, int backend = SWG_ROI_BACKEND_CPU) {
    SwgRoiPlan* pl = nullptr;
    const int32_t rc = swg_roi_plan_create(backend, &g, &p, &sl, &pl);
    if (pl) swg_roi_plan_destroy(pl);
    if (rc != SWG_ROI_OK && pl != nullptr) ++bad;
    return rc;
  };
  {
    SwgRoiGrid g = s.g;
    g.abi_version = 99;
    expect(create(g, s.p, sel0()), SWG_ROI_E_ABI, "grid abi");
  }
  {
    SwgRoiSwanParams p = s.p;
    p.optg = 3;
    expect(create(s.g, p, sel0()), SWG_ROI_E_UNSUPPORTED, "optg 3 (curvilinear)");
    p = s.p;
    p.oned = 1;
    expect(create(s.g, p, sel0()), SWG_ROI_E_UNSUPPORTED, "1-D");
    p = s.p;
    p.kreptx = 1;
    expect(create(s.g, p, sel0()), SWG_ROI_E_UNSUPPORTED, "repeating x");
    p = s.p;
    p.icur = 1;
    expect(create(s.g, p, sel0()), SWG_ROI_E_UNSUPPORTED, "currents");
    p = s.p;
    p.iqcm = 1;
    expect(create(s.g, p, sel0()), SWG_ROI_E_UNSUPPORTED, "QC scattering");
    p = s.p;
    p.outpar_window = 1;
    expect(create(s.g, p, sel0()), SWG_ROI_E_UNSUPPORTED, "OUTPAR window");
    p = s.p;
    p.alcq = 0.5f;
    expect(create(s.g, p, sel0()), SWG_ROI_E_UNSUPPORTED, "rotated grid");
  }
  {
    SwgRoiGrid g = s.g;
    std::vector<int32_t> kg = s.kgrpnt;
    kg[3] = s.mcgrd + 1;
    g.kgrpnt = kg.data();
    expect(create(g, s.p, sel0()), SWG_ROI_E_RANGE, "kgrpnt > mcgrd");
    g = s.g;
    g.msc = 3;
    expect(create(g, s.p, sel0()), SWG_ROI_E_UNSUPPORTED, "msc <= 3 (no oracle fixture)");
    g = s.g;
    g.mdc = 361;
    expect(create(g, s.p, sel0()), SWG_ROI_E_UNSUPPORTED, "mdc above admitted");
  }
  {
    SwgRoiSelection sl = sel0();
    std::vector<int32_t> bad_roi = {0, 20};
    sl.roi_node = bad_roi.data();
    sl.n_roi = 2;
    expect(create(s.g, s.p, sl), SWG_ROI_E_RANGE, "roi node out of range");
    sl = sel0();
    std::vector<int32_t> dq = {SWG_ROI_HS, SWG_ROI_HS};
    sl.qty = dq.data();
    sl.nqty = 2;
    expect(create(s.g, s.p, sl), SWG_ROI_E_DUPLICATE, "duplicate quantity");
    sl = sel0();
    std::vector<int32_t> uq = {SWG_ROI_NQTY};
    sl.qty = uq.data();
    sl.nqty = 1;
    expect(create(s.g, s.p, sl), SWG_ROI_E_ARG, "unknown quantity");
    sl = sel0();
    std::vector<int32_t> ds = {1, 1};
    sl.sparse_roi = ds.data();
    sl.n_sparse = 2;
    expect(create(s.g, s.p, sl), SWG_ROI_E_DUPLICATE, "duplicate sparse");
    sl = sel0();
    std::vector<int32_t> os = {4};
    sl.sparse_roi = os.data();
    expect(create(s.g, s.p, sl), SWG_ROI_E_RANGE, "sparse index out of range");
    sl = sel0();
    sl.capacity = 0;
    expect(create(s.g, s.p, sl), SWG_ROI_E_ARG, "capacity 0");
    sl = sel0();
    sl.spec_layout = 2;
    expect(create(s.g, s.p, sl), SWG_ROI_E_ARG, "unknown layout");
  }
#ifndef SWG_HAVE_CUDA
  if (!cuda) expect(create(s.g, s.p, sel0(), SWG_ROI_BACKEND_CUDA), SWG_ROI_E_NOBACKEND, "cuda in cpu build");
#else
  (void)cuda;
#endif
  {  // extract-time refusals: nothing written
    SwgRoiSelection sl = sel0();
    SwgRoiPlan* pl = nullptr;
    if (swg_roi_plan_create(SWG_ROI_BACKEND_CPU, &s.g, &s.p, &sl, &pl) != SWG_ROI_OK) {
      ++bad;
    } else {
      const size_t nspec = static_cast<size_t>(s.mdc * s.msc);
      Out o;
      SwgRoiOutputs oo = o.o(2, roi.size(), qty.size(), 1, nspec);
      const Out untouched = o;
      SwgRoiState v = st.view(st.ac2.data(), st.dep2.data(), st.qb.data(), st.dsxs.data(), st.ubot.data(), 0);
      int32_t dup[2] = {1, 1}, oob[1] = {2}, neg[1] = {-1}, ok2[2] = {1, 0};
      expect(swg_roi_extract(pl, &v, dup, 2, &oo, nullptr), SWG_ROI_E_DUPLICATE, "duplicate active slot");
      expect(swg_roi_extract(pl, &v, oob, 1, &oo, nullptr), SWG_ROI_E_RANGE, "slot >= capacity");
      expect(swg_roi_extract(pl, &v, neg, 1, &oo, nullptr), SWG_ROI_E_RANGE, "negative slot");
      expect(swg_roi_extract(pl, &v, ok2, 3, &oo, nullptr), SWG_ROI_E_RANGE, "nactive > capacity");
      SwgRoiState v2 = v;
      v2.qb = nullptr;
      expect(swg_roi_extract(pl, &v2, ok2, 2, &oo, nullptr), SWG_ROI_E_COLUMN, "QB requested, qb column NULL");
      v2 = v;
      v2.ac2_point_stride = s.mdc * s.msc - 1;
      expect(swg_roi_extract(pl, &v2, ok2, 2, &oo, nullptr), SWG_ROI_E_ARG, "point stride < MDC*MSC");
      v2 = v;
      v2.col_slot_stride = s.mcgrd - 1;
      expect(swg_roi_extract(pl, &v2, ok2, 2, &oo, nullptr), SWG_ROI_E_ARG, "column slot stride < MCGRD");
      v2 = v;
      v2.ac2 = nullptr;
      expect(swg_roi_extract(pl, &v2, ok2, 2, &oo, nullptr), SWG_ROI_E_ARG, "AC2 NULL");
      v2 = v;
      v2.abi_version = 0;
      expect(swg_roi_extract(pl, &v2, ok2, 2, &oo, nullptr), SWG_ROI_E_ABI, "state abi");
      ++n;
      if (std::memcmp(o.v.data(), untouched.v.data(), o.v.size() * 4) != 0 ||
          std::memcmp(o.m.data(), untouched.m.data(), o.m.size()) != 0) {
        ++bad;
        std::printf("  refused extract wrote outputs\n");
      }
      expect(swg_roi_extract(pl, &v, ok2, 0, &oo, nullptr), SWG_ROI_OK, "nactive 0 no-op");
      expect(swg_roi_extract(pl, &v, ok2, 2, &oo, nullptr), SWG_ROI_OK, "valid extract");
      swg_roi_plan_destroy(pl);
    }
  }
  result("U4_refusals_fail_closed", n, bad);
}

// ---- U5 ---------------------------------------------------------------------------------------------------------
void test_synthetic(bool cuda, int rounds) {
  uint64_t n = 0, bad = 0, ncuda = 0, badc = 0;
  uint64_t flags_seen = 0;
  Rng r{4242};
  for (int round = 0; round < rounds; ++round) {
    Synth s;
    const int md = (round % 4 == 0) ? 36 : 4 + r.range(40);
    const int ms = (round % 4 == 0) ? 31 : 4 + r.range(40);
    s.build(r, 2 + r.range(30), 1 + r.range(20), md, ms, r.range(2));
    const int layout = r.range(2), slayout = r.range(2);
    const int nslot = 1 + r.range(9);
    SynthState st;
    st.fill(r, s, nslot, layout);
    // ROI: random nodes incl. duplicates and the last row/column (SWIPOL neighbour clamp)
    std::vector<int32_t> roi;
    const int nroi = 1 + r.range(200);
    for (int i = 0; i < nroi; ++i) roi.push_back(r.range(s.mxc * s.myc));
    roi.push_back(s.mxc * s.myc - 1);
    std::vector<int32_t> qty;
    for (int q = 0; q < SWG_ROI_NQTY; ++q)
      if (r.range(4) != 0 || round % 3 == 0) qty.push_back(q);
    if (qty.empty()) qty.push_back(SWG_ROI_HS);
    for (size_t i = qty.size(); i > 1; --i) std::swap(qty[i - 1], qty[static_cast<size_t>(r.range(static_cast<int>(i)))]);
    bool need_qb = false, need_ubot = false;
    for (int32_t q : qty) {
      need_qb |= q == SWG_ROI_QB;
      need_ubot |= q == SWG_ROI_UBOT || q == SWG_ROI_URMS;
    }
    std::vector<int32_t> sparse;
    for (int i = 0; i < static_cast<int>(roi.size()) && sparse.size() < 5; i += 1 + r.range(40)) sparse.push_back(i);
    const size_t nr = roi.size(), nq = qty.size(), nsp = sparse.size(), nspec = static_cast<size_t>(md * ms);
    SwgRoiSelection sl{SWG_ROI_ABI_VERSION, nslot, static_cast<int32_t>(nr), roi.data(), static_cast<int32_t>(nq),
                       qty.data(), static_cast<int32_t>(nsp), sparse.data(), slayout, 1, 1};
    // NULL columns where nothing needs them; DSXS NULL is allowed (OVEXCV like SWAN's JDSXS <= 1)
    const bool null_dsxs = r.range(3) == 0;
    SwgRoiState v = st.view(st.ac2.data(), st.dep2.data(), need_qb ? st.qb.data() : nullptr,
                            null_dsxs ? nullptr : st.dsxs.data(), need_ubot ? st.ubot.data() : nullptr, layout);
    std::vector<int32_t> act(static_cast<size_t>(nslot));
    for (int i = 0; i < nslot; ++i) act[static_cast<size_t>(i)] = i;
    for (size_t i = act.size(); i > 1; --i) std::swap(act[i - 1], act[static_cast<size_t>(r.range(static_cast<int>(i)))]);
    SwgRoiPlan* pl = nullptr;
    if (swg_roi_plan_create(SWG_ROI_BACKEND_CPU, &s.g, &s.p, &sl, &pl) != SWG_ROI_OK) {
      std::printf("  synthetic round %d: cpu plan failed: %s\n", round, swg_roi_last_error(nullptr));
      ++bad;
      continue;
    }
    Out ob, o1;
    SwgRoiOutputs oo = ob.o(static_cast<size_t>(nslot), nr, nq, nsp, nspec);
    if (swg_roi_extract(pl, &v, act.data(), nslot, &oo, nullptr) != SWG_ROI_OK) {
      ++bad;
      std::printf("  synthetic round %d: cpu extract failed: %s\n", round, swg_roi_last_error(pl));
      swg_roi_plan_destroy(pl);
      continue;
    }
    for (int a = 0; a < nslot; ++a) {
      SwgRoiOutputs o = o1.o(1, nr, nq, nsp, nspec);
      swg_roi_extract(pl, &v, &act[static_cast<size_t>(a)], 1, &o, nullptr);
      ++n;
      if (!same(ob, static_cast<size_t>(a), o1, 0, nr, nq, nsp, nspec)) ++bad;
    }
    for (const auto& w : ob.w) flags_seen |= static_cast<uint64_t>(w.flags);
    swg_roi_plan_destroy(pl);
    if (!cuda) continue;
#ifdef SWG_HAVE_CUDA
    float *da = nullptr, *dd = nullptr, *dq = nullptr, *dx = nullptr, *du = nullptr;
    const size_t cb = st.dep2.size() * 4;
    cudaMalloc(&da, st.ac2.size() * 4);
    cudaMalloc(&dd, cb);
    cudaMalloc(&dq, cb);
    cudaMalloc(&dx, cb);
    cudaMalloc(&du, cb);
    cudaMemcpy(da, st.ac2.data(), st.ac2.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dd, st.dep2.data(), cb, cudaMemcpyHostToDevice);
    cudaMemcpy(dq, st.qb.data(), cb, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, st.dsxs.data(), cb, cudaMemcpyHostToDevice);
    cudaMemcpy(du, st.ubot.data(), cb, cudaMemcpyHostToDevice);
    SwgRoiState dv = st.view(da, dd, need_qb ? dq : nullptr, null_dsxs ? nullptr : dx, need_ubot ? du : nullptr, layout);
    SwgRoiPlan* pc = nullptr;
    if (swg_roi_plan_create(SWG_ROI_BACKEND_CUDA, &s.g, &s.p, &sl, &pc) != SWG_ROI_OK) {
      ++badc;
      std::printf("  synthetic round %d: cuda plan failed: %s\n", round, swg_roi_last_error(nullptr));
    } else {
      SwgRoiOutputs dev{};
      swg_roi_plan_outputs(pc, &dev);
      Out oc;
      SwgRoiOutputs h = oc.o(static_cast<size_t>(nslot), nr, nq, nsp, nspec);
      if (swg_roi_extract(pc, &dv, act.data(), nslot, &dev, nullptr) != SWG_ROI_OK ||
          swg_roi_download(pc, nullptr, nslot, &h, nullptr) != SWG_ROI_OK) {
        ++badc;
        std::printf("  synthetic round %d: cuda extract failed: %s\n", round, swg_roi_last_error(pc));
      } else {
        for (int a = 0; a < nslot; ++a) {
          ++ncuda;
          if (!same(ob, static_cast<size_t>(a), oc, static_cast<size_t>(a), nr, nq, nsp, nspec)) {
            if (++badc <= 3) std::printf("  synthetic round %d slot row %d: cuda != cpu (md %d ms %d layout %d)\n",
                                         round, a, md, ms, layout);
          }
        }
      }
      swg_roi_plan_destroy(pc);
    }
    cudaFree(da);
    cudaFree(dd);
    cudaFree(dq);
    cudaFree(dx);
    cudaFree(du);
#endif
  }
  char note[96];
  std::snprintf(note, sizeof note, "witness flag union 0x%03llx", static_cast<unsigned long long>(flags_seen));
  result("U5_synthetic_cpu_batch_eq_singles", n, bad, note);
  const uint64_t want = SWG_ROI_W_WET | SWG_ROI_W_TPS_FIT | SWG_ROI_W_TPS_FIRST | SWG_ROI_W_TPS_LAST | SWG_ROI_W_CALM |
                        SWG_ROI_W_DIR_WRAP;
  result("U5_synthetic_branches_reached", 1, (flags_seen & want) == want ? 0 : 1, note);
  if (cuda) result("U5_synthetic_cuda_eq_cpu", ncuda, badc);
}

// ---- U6 ---------------------------------------------------------------------------------------------------------
struct Profile {
  const char* name;
  int64_t npoint;
  int32_t n_roi, n_sparse;
};
const Profile kProfiles[] = {{"FIX-WD-5", 5120, 256, 8},
                             {"TNF-MART-5", 45492, 2048, 16},
                             {"TNF-LASA-5", 83317, 4096, 32},
                             {"TNF-MEDA-10", 122850, 8192, 32},
                             {"TNF-PORI-10", 126350, 4096, 16}};

SwgRoiTileModel tenerife_model(const Profile& p) {
  SwgRoiTileModel m{};
  m.abi_version = SWG_ROI_ABI_VERSION;
  m.npoint = p.npoint;
  m.mdc = 36;
  m.msc = 31;
  m.ac1_resident = 0;           // stationary
  m.ncols = 8;                  // libswg kNumCols (6) + DEP2 + BOTLEV per case
  m.per_case_tables = 1;        // G = B: every case its own bathymetry -> own dispersion tables
  m.triad_bins_factor = 0.0;    // lean model; the DCTA variant is planned separately by the caller
  m.n_roi = p.n_roi;
  m.nqty = 10;                  // 9 canonical + PDIR
  m.n_sparse = p.n_sparse;
  m.per_case_extra_bytes = 4096;
  m.shared_bytes = 64ll << 20;  // geometry, task tables, workspace (placeholder until m2-inverse sizes it)
  m.reserve_bytes = 512ll << 20;
  return m;
}

void test_tiler() {
  uint64_t n = 0, bad = 0;
  const int64_t budgets[2] = {11ll << 30, 32ll << 30};
  std::string note;
  std::vector<int32_t> tiles(4096);
  for (const auto& pf : kProfiles)
    for (int64_t budget : budgets) {
      const SwgRoiTileModel m = tenerife_model(pf);
      SwgRoiTilePlan tp{};
      for (int32_t B = 1; B <= 1000; ++B) {
        const int32_t rc = swg_roi_plan_tiling(&m, B, budget, 4096, tiles.data(), &tp);
        ++n;
        int64_t sum = 0;
        int32_t mn = tp.tile_max, mx = 0;
        for (int32_t t = 0; t < tp.ntiles; ++t) {
          sum += tiles[static_cast<size_t>(t)];
          mn = std::min(mn, tiles[static_cast<size_t>(t)]);
          mx = std::max(mx, tiles[static_cast<size_t>(t)]);
        }
        const int64_t want_max = (budget - tp.bytes_shared) / tp.bytes_per_case;
        if (rc != SWG_ROI_OK || sum != B || mx - mn > 1 || mx != tp.tile_max || tp.peak_bytes > budget ||
            tp.max_resident != want_max || tp.tile_max > tp.max_resident ||
            (B <= tp.max_resident && tp.ntiles != 1))
          ++bad;
      }
      char buf[96];
      std::snprintf(buf, sizeof buf, "%s@%lldGiB max_resident %d; ", pf.name, static_cast<long long>(budget >> 30),
                    tp.max_resident);
      note += buf;
    }
  // the RTX 5090 / 1080 Ti thresholds of docs/CANAIRY_WAVES_HANDOFF.md §5 (MEDA / PORI: tiling above B ~50 on 32 GiB)
  const SwgRoiTileModel meda = tenerife_model(kProfiles[3]);
  SwgRoiTilePlan a{}, b{};
  swg_roi_plan_tiling(&meda, 100, 32ll << 30, 4096, tiles.data(), &a);
  swg_roi_plan_tiling(&meda, 100, 11ll << 30, 4096, tiles.data(), &b);
  ++n;
  if (!(a.max_resident >= 40 && a.max_resident <= 60 && a.ntiles >= 2 && b.max_resident >= 10 && b.max_resident <= 20))
    ++bad;
  // refusals: budget below one case -> E_VRAM; too many tiles -> E_ARG
  SwgRoiTilePlan c{};
  ++n;
  if (swg_roi_plan_tiling(&meda, 10, 1ll << 29, 4096, tiles.data(), &c) !=
      SWG_ROI_E_VRAM)
    ++bad;
  ++n;
  if (swg_roi_plan_tiling(&meda, 1000, 11ll << 30, 2, tiles.data(), &c) !=
      SWG_ROI_E_ARG)
    ++bad;
  result("U6_tiler_tenerife_profiles", n, bad, note);
}

// ---- U7 ---------------------------------------------------------------------------------------------------------
void test_scaffold() {
  uint64_t n = 0, bad = 0;
  auto chk = [&](bool ok, const char* what) {
    ++n;
    if (!ok) {
      ++bad;
      std::printf("  scaffold check failed: %s\n", what);
    }
  };
  // NUM STOPC 0.005 0.01 0.005 99.5 STAT 15 (m1b_roi_surfspot_a): PNUMS(2)=DABS, (1)=DREL, (15)=CURVAT, (4)=NPNTS
  std::vector<float> pn(40, 0.0f);
  pn[1] = 0.005f;
  pn[0] = 0.01f;
  pn[14] = 0.005f;
  pn[3] = 99.5f;
  pn[20] = 1.0f;
  pn[29] = 0.001f;
  SwgConvergenceReceipt rc{};
  chk(swg_receipt_from_pnums(pn.data(), 40, 15, 15, 99.6f, 1, &rc) == SWG_ROI_OK, "receipt ok");
  chk(rc.dabs == 0.005f && rc.drel == 0.01f && rc.curvat == 0.005f && rc.npnts == 99.5f && rc.stopc_kind == 1 &&
          rc.status == 0 && rc.mxitst == 15 && rc.alfa == 0.001f,
      "receipt pins NUM STOPC verbatim");
  chk(std::strncmp(rc.build_id, SWG_BUILD_ID, sizeof rc.build_id - 1) == 0, "receipt build id");
  chk(swg_receipt_from_pnums(pn.data(), 40, 15, 15, 90.0f, 0, &rc) == SWG_ROI_OK && rc.status == 1, "max iterations");
  chk(swg_receipt_from_pnums(pn.data(), 10, 15, 15, 90.0f, 0, &rc) == SWG_ROI_E_ARG, "short PNUMS refused");
  // inverse config guard (e)
  char why[160];
  SwgInverseConfig c;
  swg_inverse_default_config(&c);
  chk(swg_inverse_validate_config(&c, why, sizeof why) == SWG_ROI_OK, "default admitted");
  c.kspher = 1;
  chk(swg_inverse_validate_config(&c, why, sizeof why) == SWG_ROI_OK, "spherical admitted");
  const struct {
    int field;
    const char* what;
  } refuse[] = {{0, "rotation"}, {1, "obstacle"}, {2, "setup"}, {3, "current"}, {4, "curvilinear"}, {5, "1-D"},
                {6, "repeating"}, {7, "nonstationary"}, {8, "QC"}, {9, "diffraction"}};
  for (const auto& f : refuse) {
    swg_inverse_default_config(&c);
    switch (f.field) {
      case 0: c.alpc_deg = 15.0; break;
      case 1: c.numobs = 1; break;
      case 2: c.lsetup = 1; break;
      case 3: c.icur = 1; break;
      case 4: c.optg = 3; break;
      case 5: c.oned = 1; break;
      case 6: c.kreptx = 1; break;
      case 7: c.nstatc = 1; break;
      case 8: c.iqcm = 1; break;
      default: c.idiffr = 1;
    }
    chk(swg_inverse_validate_config(&c, why, sizeof why) == SWG_ROI_E_UNSUPPORTED, f.what);
  }
  // nestbnd (d): bitwise axis equality
  std::vector<float> sig = {0.25f, 0.3f, 0.35f, 0.4f}, dir = {0.1f, 0.2f, 0.3f}, spec(2 * 12, 0.0f), xy = {0.f, 1.f};
  SwgNestBndDesc d{SWG_ROI_ABI_VERSION, 2, 3, 4, 0, 0, spec.data(), xy.data(), xy.data(), sig.data(), dir.data(), 0.0};
  chk(swg_nestbnd_validate(&d, sig.data(), dir.data(), why, sizeof why) == SWG_ROI_OK, "nestbnd admitted");
  std::vector<float> sig2 = sig;
  sig2[2] = std::nextafter(sig2[2], 1.0f);
  chk(swg_nestbnd_validate(&d, sig2.data(), dir.data(), why, sizeof why) == SWG_ROI_E_UNSUPPORTED, "nestbnd sig 1 ulp");
  d.quantity = 1;
  chk(swg_nestbnd_validate(&d, sig.data(), dir.data(), why, sizeof why) == SWG_ROI_E_UNSUPPORTED, "nestbnd variance");
  // PBOT/cf map (f)
  SwgBottomCoefMap bm{SWG_ROI_ABI_VERSION, 0, 0, nullptr};
  chk(swg_bottom_coef_validate(&bm, why, sizeof why) == SWG_ROI_OK, "no map admitted");
  std::vector<float> cf(10, 0.038f);
  bm = SwgBottomCoefMap{SWG_ROI_ABI_VERSION, 1, 10, cf.data()};
  chk(swg_bottom_coef_validate(&bm, why, sizeof why) == SWG_ROI_E_UNSUPPORTED, "cf map refused until M2b");
  result("U7_receipt_and_guards", n, bad);
}

}  // namespace

// ---- U8 ---------------------------------------------------------------------------------------------------------
// Cross-stream ordering (bundled Block-2 review, Class A): one plan, one state buffer with 2n slots.  Extraction A
// (active 0..n-1, caller outputs OA) on non-blocking stream A, then at once extraction B (active 2n-1..n, outputs OB)
// and a download of OA on non-blocking stream B, no host synchronisation in between.  The plan's device active list
// and its outputs are shared: B must not overwrite the list while A's kernel reads it, and a reader on stream B must
// see A's finished outputs.  Second scenario: plan-owned outputs hold B's result, extraction A rewrites them on
// stream A, a download on stream B must return A's result.  Every result == the cpu plan bit for bit.
void test_streams(bool cuda, int trials) {
#ifdef SWG_HAVE_CUDA
  if (!cuda) return;
  Rng r{777};
  Synth s;
  s.build(r, 64, 48, 36, 31, 1);
  const int n = 8;
  SynthState st;
  st.fill(r, s, 2 * n, SWG_ROI_LAYOUT_DIR_FAST);
  std::vector<int32_t> roi(static_cast<size_t>(s.mxc * s.myc));
  for (size_t i = 0; i < roi.size(); ++i) roi[i] = static_cast<int32_t>(i);
  std::vector<int32_t> qty;
  for (int q = 0; q < SWG_ROI_NQTY; ++q) qty.push_back(q);
  std::vector<int32_t> sparse = {0, 777, static_cast<int32_t>(roi.size()) - 1};
  const size_t nr = roi.size(), nq = qty.size(), nsp = sparse.size(), nspec = static_cast<size_t>(s.mdc * s.msc);
  SwgRoiSelection sl{SWG_ROI_ABI_VERSION, 2 * n, static_cast<int32_t>(nr), roi.data(), static_cast<int32_t>(nq),
                     qty.data(), static_cast<int32_t>(nsp), sparse.data(), SWG_ROI_LAYOUT_DIR_FAST, 1, 1};
  std::vector<int32_t> aact(static_cast<size_t>(n)), bact(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    aact[static_cast<size_t>(i)] = i;
    bact[static_cast<size_t>(i)] = 2 * n - 1 - i;
  }
  uint64_t checked = 0, bad = 0, setup = 0;
  // cpu references
  Out refa, refb;
  SwgRoiPlan* pl = nullptr;
  SwgRoiState hv = st.view(st.ac2.data(), st.dep2.data(), st.qb.data(), st.dsxs.data(), st.ubot.data(), 0);
  if (swg_roi_plan_create(SWG_ROI_BACKEND_CPU, &s.g, &s.p, &sl, &pl) != SWG_ROI_OK) ++setup;
  SwgRoiOutputs ora = refa.o(static_cast<size_t>(n), nr, nq, nsp, nspec);
  SwgRoiOutputs orb = refb.o(static_cast<size_t>(n), nr, nq, nsp, nspec);
  if (pl && (swg_roi_extract(pl, &hv, aact.data(), n, &ora, nullptr) != SWG_ROI_OK ||
             swg_roi_extract(pl, &hv, bact.data(), n, &orb, nullptr) != SWG_ROI_OK))
    ++setup;
  swg_roi_plan_destroy(pl);
  // A and B differ on every row (else a corrupted row could not be seen)
  for (int a = 0; a < n; ++a)
    if (same(refa, static_cast<size_t>(a), refb, static_cast<size_t>(a), nr, nq, nsp, nspec)) ++setup;
  float *da = nullptr, *dd = nullptr, *dq = nullptr, *dx = nullptr, *du = nullptr;
  const size_t cb = st.dep2.size() * 4;
  cudaMalloc(&da, st.ac2.size() * 4);
  cudaMalloc(&dd, cb);
  cudaMalloc(&dq, cb);
  cudaMalloc(&dx, cb);
  cudaMalloc(&du, cb);
  cudaMemcpy(da, st.ac2.data(), st.ac2.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(dd, st.dep2.data(), cb, cudaMemcpyHostToDevice);
  cudaMemcpy(dq, st.qb.data(), cb, cudaMemcpyHostToDevice);
  cudaMemcpy(dx, st.dsxs.data(), cb, cudaMemcpyHostToDevice);
  cudaMemcpy(du, st.ubot.data(), cb, cudaMemcpyHostToDevice);
  SwgRoiState dv = st.view(da, dd, dq, dx, du, 0);
  SwgRoiPlan* pc = nullptr;
  cudaStream_t sa = nullptr, sb = nullptr;
  if (swg_roi_plan_create(SWG_ROI_BACKEND_CUDA, &s.g, &s.p, &sl, &pc) != SWG_ROI_OK ||
      cudaStreamCreateWithFlags(&sa, cudaStreamNonBlocking) != cudaSuccess ||
      cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking) != cudaSuccess)
    ++setup;
  SwgRoiSizes z{};
  swg_roi_plan_sizes(pc, n, &z);
  SwgRoiOutputs oa{}, ob{}, own{};
  cudaMalloc(&oa.values, static_cast<size_t>(z.values_bytes));
  cudaMalloc(&oa.wet_mask, static_cast<size_t>(z.wet_mask_bytes));
  cudaMalloc(reinterpret_cast<void**>(&oa.witness), static_cast<size_t>(z.witness_bytes));
  cudaMalloc(&oa.ac2_sparse, static_cast<size_t>(z.ac2_sparse_bytes));
  cudaMalloc(&ob.values, static_cast<size_t>(z.values_bytes));
  cudaMalloc(&ob.wet_mask, static_cast<size_t>(z.wet_mask_bytes));
  cudaMalloc(reinterpret_cast<void**>(&ob.witness), static_cast<size_t>(z.witness_bytes));
  cudaMalloc(&ob.ac2_sparse, static_cast<size_t>(z.ac2_sparse_bytes));
  if (pc) swg_roi_plan_outputs(pc, &own);
  const auto row_check = [&](const Out& got, const Out& ref, const char* what, int trial) {
    for (int a = 0; a < n; ++a) {
      ++checked;
      if (!same(got, static_cast<size_t>(a), ref, static_cast<size_t>(a), nr, nq, nsp, nspec) && ++bad <= 4)
        std::printf("  U8 trial %d: %s row %d differs from the cpu reference\n", trial, what, a);
    }
  };
  for (int t = 0; t < trials && setup == 0; ++t) {
    Out ha, ha_b, hb, hp, hp0;
    SwgRoiOutputs h_a = ha.o(static_cast<size_t>(n), nr, nq, nsp, nspec);
    SwgRoiOutputs h_ab = ha_b.o(static_cast<size_t>(n), nr, nq, nsp, nspec);
    SwgRoiOutputs h_b = hb.o(static_cast<size_t>(n), nr, nq, nsp, nspec);
    SwgRoiOutputs h_p = hp.o(static_cast<size_t>(n), nr, nq, nsp, nspec);
    SwgRoiOutputs h_p0 = hp0.o(static_cast<size_t>(n), nr, nq, nsp, nspec);
    cudaMemset(oa.values, 0xff, static_cast<size_t>(z.values_bytes));
    cudaMemset(ob.values, 0xff, static_cast<size_t>(z.values_bytes));
    cudaDeviceSynchronize();
    // scenario 1: A on stream A, B + a download of OA on stream B, no host sync
    int32_t rc = swg_roi_extract(pc, &dv, aact.data(), n, &oa, sa);
    rc |= swg_roi_extract(pc, &dv, bact.data(), n, &ob, sb);
    rc |= swg_roi_download(pc, &oa, n, &h_ab, sb);
    cudaDeviceSynchronize();
    rc |= swg_roi_download(pc, &oa, n, &h_a, nullptr);
    rc |= swg_roi_download(pc, &ob, n, &h_b, nullptr);
    // scenario 2: plan-owned outputs hold B's result; A rewrites them on stream A; download on stream B
    rc |= swg_roi_extract(pc, &dv, bact.data(), n, &own, sb);
    rc |= swg_roi_download(pc, nullptr, n, &h_p0, sb);
    rc |= swg_roi_extract(pc, &dv, aact.data(), n, &own, sa);
    rc |= swg_roi_download(pc, nullptr, n, &h_p, sb);
    cudaDeviceSynchronize();
    if (rc != SWG_ROI_OK) {
      ++bad;
      std::printf("  U8 trial %d: call failed: %s\n", t, swg_roi_last_error(pc));
      break;
    }
    row_check(ha, refa, "A (stream A outputs)", t);
    row_check(ha_b, refa, "A read on stream B", t);
    row_check(hb, refb, "B (stream B outputs)", t);
    row_check(hp0, refb, "plan outputs after B", t);
    row_check(hp, refa, "plan outputs after A read on stream B", t);
  }
  cudaFree(oa.values);
  cudaFree(oa.wet_mask);
  cudaFree(oa.witness);
  cudaFree(oa.ac2_sparse);
  cudaFree(ob.values);
  cudaFree(ob.wet_mask);
  cudaFree(ob.witness);
  cudaFree(ob.ac2_sparse);
  swg_roi_plan_destroy(pc);
  if (sa) cudaStreamDestroy(sa);
  if (sb) cudaStreamDestroy(sb);
  cudaFree(da);
  cudaFree(dd);
  cudaFree(dq);
  cudaFree(dx);
  cudaFree(du);
  char note[96];
  std::snprintf(note, sizeof note, "trials %d, setup failures %llu", trials, static_cast<unsigned long long>(setup));
  result("U8_cuda_cross_stream_ordering", checked, bad + setup, note);
#else
  (void)cuda;
  (void)trials;
#endif
}

int main(int argc, char** argv) {
  bool cpu_only = false;
  std::string json;
  size_t natan = 3000000;
  int rounds = 60;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--cpu-only") cpu_only = true;
    else if (a == "--json" && i + 1 < argc) json = argv[++i];
    else if (a == "--atan2-n" && i + 1 < argc) natan = static_cast<size_t>(std::atol(argv[++i]));
    else if (a == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr, "usage: roi_unit [--cpu-only] [--json out] [--atan2-n N] [--rounds R]\n");
      return 2;
    }
  }
  const bool cuda = !cpu_only && swg_roi_have_cuda() != 0;
  test_atan2(cuda, natan);
  test_helpers();
  test_refusals(cuda);
  test_synthetic(cuda, rounds);
  test_tiler();
  test_scaffold();
  test_streams(cuda, 4);
  if (!json.empty()) {
    std::ofstream f(json);
    f << "{\n \"format\": \"swg-roi-unit-1\",\n \"build_id\": \"" << SWG_BUILD_ID << "\",\n \"cuda\": "
      << (cuda ? "true" : "false") << ",\n \"tests\": {\n"
      << g_js.str() << "\n },\n \"failed_tests\": " << g_fail << ",\n \"pass\": " << (g_fail ? "false" : "true")
      << "\n}\n";
  }
  std::printf("[roi_unit] %s (%d failed tests, cuda %s)\n", g_fail ? "FAIL" : "PASS", g_fail, cuda ? "on" : "off");
  return g_fail ? 1 : 0;
}
