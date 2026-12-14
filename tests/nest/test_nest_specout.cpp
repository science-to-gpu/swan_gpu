// Arbitrary-point SPECOUT SPEC2D ABS/REL + stream-ordered CudaExtractor verification
// (lane stage21-parent-specout).
//
// Modes:
//   1. Unit / synthetic mode (default or `--unit`):
//      Verifies parse_points_file (comments, Fortran D exponents, fail-closed odd/empty/non-finite/control),
//      build_plan_points (AFREQ vs RFREQ, ICUR!=0 fail-closed on ABS, dry/land/out-of-grid/ZERO/FACTOR),
//      and CudaExtractor::{run_stream,fetch_raw_stream,fetch_head_stream} on concurrent non-blocking streams.
//   2. Oracle parity mode:
//      test_nest_specout --capsule C --hotfile H --points P --reference SPEC
//                        [--freq abs|rel] [--xoffs X] [--yoffs Y] [--nautical 0|1] [--cuda]
//      Compares extract_cpu AND (with --cuda) CudaExtractor::run_stream + fetch_raw_stream on a
//      cudaStreamNonBlocking stream against pristine serial SWAN 41.51 SPECOUT output -> asserts 0 byte diffs!
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "capsule/crc32.h"
#include "nest/nest_bnd.h"
#include "nest/nest_cuda.h"
#include "nest/nest_handoff.h"

using namespace swg::nest;

namespace {

int g_fail = 0, g_pass = 0;
#define CHECK(c)                                                       \
  do {                                                                 \
    if (c) {                                                           \
      ++g_pass;                                                        \
    } else {                                                           \
      ++g_fail;                                                        \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);         \
    }                                                                  \
  } while (0)

std::string slurp(const std::string& p, bool* ok) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  *ok = static_cast<bool>(f) || f.eof();
  return ss.str();
}

std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (static_cast<unsigned char>(c) < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", static_cast<unsigned char>(c));
      o += b;
    } else {
      o += c;
    }
  }
  return o + "\"";
}

size_t first_diff(const std::string& a, const std::string& b) {
  size_t i = 0;
  while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
  return i;
}

double secs(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

struct Synth {
  ParentGrid g;
  std::vector<float> ac2, dep2;
};

Synth make_synth(uint32_t seed, bool spherical) {
  Synth s;
  ParentGrid& g = s.g;
  g.mxc = 8;
  g.myc = 6;
  g.mdc = 12;
  g.msc = 5;
  g.kgrpnt.assign(static_cast<size_t>(g.mxc * g.myc), 1);
  int32_t k = 1;
  for (int iy = 1; iy <= g.myc; ++iy) {
    for (int ix = 1; ix <= g.mxc; ++ix) {
      // Make (1,1) and (4,3) land (KGRPNT = 1)
      if (!((ix == 1 && iy == 1) || (ix == 4 && iy == 3)))
        g.kgrpnt[static_cast<size_t>((ix - 1) + (iy - 1) * g.mxc)] = ++k;
    }
  }
  g.mcgrd = k;
  g.kspher = spherical ? 1 : 0;
  g.bnaut = spherical ? 1 : 0;
  g.dx = spherical ? 0.005f : 100.0f;
  g.dy = spherical ? 0.005f : 100.0f;
  g.xoffs = spherical ? -17.3f : 1000.0f;
  g.yoffs = spherical ? 27.78f : 2000.0f;
  g.ovexcv1 = spherical ? -999.0f : -1.e10f;
  g.ovexcv2 = g.ovexcv1;
  g.pi = 4.0f * std::atan(1.0f);
  g.dnorth = 90.0f;
  g.depmin = 0.05f;
  g.spcsig = {0.25f, 0.5f, 1.0f, 2.0f, 3.0f};
  g.spcdir1.resize(static_cast<size_t>(g.mdc));
  for (int id = 0; id < g.mdc; ++id)
    g.spcdir1[static_cast<size_t>(id)] = (static_cast<float>(id) + 0.5f) * (2.0f * g.pi / static_cast<float>(g.mdc));
  g.vertxt = "41.51AB             ";
  g.projid = "specout         ";
  g.projnr = "0001";
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  const int64_t nbin = int64_t(g.mdc) * g.msc;
  s.ac2.assign(static_cast<size_t>(int64_t(g.mcgrd) * nbin), 0.0f);
  for (int32_t i = 1; i < g.mcgrd; ++i)
    for (int64_t b = 0; b < nbin; ++b) s.ac2[static_cast<size_t>(int64_t(i) * nbin + b)] = u(rng) * 0.02f;
  s.dep2.assign(static_cast<size_t>(g.mcgrd), 0.0f);
  for (int32_t i = 1; i < g.mcgrd; ++i) s.dep2[static_cast<size_t>(i)] = 2.0f + 20.0f * u(rng);
  return s;
}

int32_t kg(const ParentGrid& g, int ix, int iy) {
  return g.kgrpnt[static_cast<size_t>((ix - 1) + (iy - 1) * g.mxc)];
}

void run_unit_tests() {
  // 1. parse_points_file positive & fail-closed negative tests (A1: strict 1-pair-per-record subset of SWAN REFIXY)
  {
    std::vector<double> xy;
    std::string err;
    const std::string good =
        "\n"
        "   \t \r\n"
        "  -16.7500000000   28.0700000000  \r\n"
        "\n"
        "  -1.6745D+01\t2.8045d+01\n"
        "100. 200.\n"
        ".5 -.25\n";
    CHECK(parse_points_file(good, &xy, &err) && err.empty());
    CHECK(xy.size() == 8u);
    CHECK(xy[0] == -16.75 && xy[1] == 28.07);
    CHECK(xy[2] == -16.745 && xy[3] == 28.045);
    CHECK(xy[4] == 100.0 && xy[5] == 200.0 && xy[6] == 0.5 && xy[7] == -0.25);

    auto bad = [&](const std::string& s) {
      std::vector<double> out = {1.0, 2.0};
      std::string e;
      const bool ok = parse_points_file(s, &out, &e);
      return !ok && out.empty() && !e.empty();
    };
    CHECK(!parse_points_file("1.0 2.0\n", nullptr, &err));
    CHECK(bad(""));
    CHECK(bad("   \n\t\r\n"));
    CHECK(bad("1200 2100 1300 2200\n"));        // A1 fail-first: >2 values on one record (SWAN REFIXY discards tail)
    CHECK(bad("100.0\n200.0\n"));               // A1: 1 value per record rejected
    CHECK(bad("-16.75\n"));                     // 1 value on record
    CHECK(bad("-16.75 28.07 -16.74\n"));        // 3 values on record
    CHECK(bad("$ comment\n100.0 200.0\n"));     // A1: SWAN REFIXY rejects '$' with ERR=20
    CHECK(bad("! comment\n100.0 200.0\n"));     // A1: SWAN REFIXY rejects '!' with ERR=20
    CHECK(bad("# comment\n100.0 200.0\n"));     // A1: SWAN REFIXY rejects '#' with ERR=20
    CHECK(bad("100.0 200.0 $ trailing\n"));     // A1: trailing comment rejected
    CHECK(bad("nan 28.07\n"));                  // NaN
    CHECK(bad("-16.75 inf\n"));                 // Inf
    CHECK(bad("-16.75 -Infinity\n"));           // -Inf
    CHECK(bad("1e400 28.07\n"));                // overflow
    CHECK(bad("0x1.0p0 28.07\n"));              // hex float
    CHECK(bad("-16.75, 28.07\n"));              // comma separator rejected
    CHECK(bad("-16.75 28.07abc\n"));            // trailing garbage
    CHECK(bad("1.0e 2.0\n"));                   // incomplete exponent
    CHECK(bad(". 2.0\n"));                      // bare dot
    {
      std::string nul = "1.0 2.0\n";
      nul[3] = '\0';
      CHECK(bad(nul));                          // embedded NUL byte
    }
    CHECK(bad(std::string("1.0 \x07 2.0\n")));  // control char
  }

  // 2. build_plan_points: AFREQ vs RFREQ, branches (wet, partial-weight nearshore, dry land, shallow dry,
  //    out-of-grid incl. huge coordinates without int32 UB, ZERO, ICUR!=0 refusal on ABS)
  {
    Synth s = make_synth(42, true);
    // Dry shallow node (6, 2)
    s.dep2[static_cast<size_t>(kg(s.g, 6, 2) - 1)] = 0.05f;
    // Zero-energy wet node (7, 5)
    const int64_t nbin = int64_t(s.g.mdc) * s.g.msc;
    for (int64_t b = 0; b < nbin; ++b)
      s.ac2[static_cast<size_t>(int64_t(kg(s.g, 7, 5) - 1) * nbin + b)] = 0.0f;

    const std::vector<double> xy = {
        -17.300, 27.780,  // 0: origin (1,1) land -> NODATA
        -17.290, 27.790,  // 1: wet exact node (3,3) -> FACTOR
        -17.287, 27.792,  // 2: wet fractional next to land (4,3) -> partial weight sumww < 1 -> FACTOR
        -17.285, 27.790,  // 3: exact land node (4,3) -> NODATA
        -17.275, 27.785,  // 4: shallow dry node (6,2) -> ip_dry NODATA
        -17.270, 27.800,  // 5: exact zero-energy wet node (7,5) -> ZERO
        -18.000, 27.790,  // 6: out-of-grid west -> ip_static_exc NODATA
        900.000, 27.790,  // 7: far out-of-grid east (huge XC, tests overflow-safe SWIPOL) -> NODATA
    };
    NestPlan p_abs, p_rel;
    CHECK(build_plan_points(s.g, xy, kAFreq, &p_abs).empty());
    CHECK(build_plan_points(s.g, xy, kRFreq, &p_rel).empty());
    CHECK(p_abs.mip == 8 && p_abs.header.freq_kind == kAFreq && p_rel.header.freq_kind == kRFreq);
    CHECK(p_abs.n_static_exc >= 2 && p_abs.n_sp_divide >= 1);

    ExtractRaw raw;
    extract_cpu(p_abs, s.ac2.data(), s.dep2.data(), &raw);
    CHECK(raw.nonfinite == 0);
    CHECK(raw.status[0] == kNoData);
    CHECK(raw.status[1] == kFactor);
    CHECK(raw.status[2] == kFactor);
    CHECK(raw.status[3] == kNoData);
    CHECK(raw.status[4] == kNoData && raw.n_ip_dry >= 1);
    CHECK(raw.status[5] == kZero && raw.n_zero == 1);
    CHECK(raw.status[6] == kNoData);
    CHECK(raw.status[7] == kNoData);

    NestBnd b_abs, b_rel;
    std::string txt_abs, txt_rel;
    CHECK(finalize(p_abs, raw, &b_abs).empty());
    CHECK(finalize(p_rel, raw, &b_rel).empty());
    CHECK(write_ascii(b_abs, &txt_abs).empty());
    CHECK(write_ascii(b_rel, &txt_rel).empty());
    CHECK(txt_abs.find("AFREQ") != std::string::npos && txt_abs.find("RFREQ") == std::string::npos);
    CHECK(txt_rel.find("RFREQ") != std::string::npos && txt_rel.find("AFREQ") == std::string::npos);
    CHECK(txt_abs.find("LONLAT") != std::string::npos);
    CHECK(txt_abs.find("NODATA\n") != std::string::npos && txt_abs.find("ZERO\n") != std::string::npos &&
          txt_abs.find("FACTOR\n") != std::string::npos);

    // Fail-closed admission checks on build_plan_points
    NestPlan bad_p;
    CHECK(!build_plan_points(s.g, {}, kAFreq, &bad_p).empty());
    CHECK(!build_plan_points(s.g, {-17.29}, kAFreq, &bad_p).empty());
    CHECK(!build_plan_points(s.g, {std::numeric_limits<double>::quiet_NaN(), 27.79}, kAFreq, &bad_p).empty());
    CHECK(!build_plan_points(s.g, {-17.29, std::numeric_limits<double>::infinity()}, kAFreq, &bad_p).empty());
    CHECK(!build_plan_points(s.g, {1e300, 27.79}, kAFreq, &bad_p).empty());   // float overflow
    CHECK(!build_plan_points(s.g, {1e6, 27.79}, kAFreq, &bad_p).empty());     // exceeds LONLAT F12.6 width
    CHECK(!build_plan_points(s.g, xy, static_cast<FreqKind>(99), &bad_p).empty());
    CHECK(!build_plan_points(s.g, xy, kAFreq, nullptr).empty());
    {
      ParentGrid gc = s.g;
      gc.icur = 1;
      CHECK(!build_plan_points(gc, xy, kAFreq, &bad_p).empty());  // ABS + currents refused (Doppler branch)
      CHECK(build_plan_points(gc, xy, kRFreq, &bad_p).empty());   // REL + currents allowed (OTYPE > 0)
    }
    {
      ParentGrid gc = s.g;
      gc.optg = 3;
      CHECK(!build_plan_points(gc, xy, kAFreq, &bad_p).empty());
    }
    // A2 fail-first: missing attestation flags, INRHOG=1, DEC_SPEC!=4 refused fail-closed
    {
      ParentGrid gc = s.g;
      gc.have_inrhog = false;
      CHECK(!build_plan_points(gc, xy, kAFreq, &bad_p).empty());
      gc = s.g;
      gc.have_dec_spec = false;
      CHECK(!build_plan_points(gc, xy, kAFreq, &bad_p).empty());
      gc = s.g;
      gc.have_ovexcv = false;
      CHECK(!build_plan_points(gc, xy, kAFreq, &bad_p).empty());
      gc = s.g;
      gc.have_xoffs = false;
      CHECK(!build_plan_points(gc, xy, kAFreq, &bad_p).empty());
      gc = s.g;
      gc.have_yoffs = false;
      CHECK(!build_plan_points(gc, xy, kAFreq, &bad_p).empty());
      gc = s.g;
      gc.have_bnaut = false;
      CHECK(!build_plan_points(gc, xy, kAFreq, &bad_p).empty());
      gc = s.g;
      gc.inrhog = 1;
      CHECK(!build_plan_points(gc, xy, kAFreq, &bad_p).empty());
      gc = s.g;
      gc.dec_spec = 5;
      CHECK(!build_plan_points(gc, xy, kAFreq, &bad_p).empty());
    }
    // A3 fail-first: SWAN I6 ASCII location limit (999,999 allowed; 1,000,000 refused)
    {
      Synth sm = make_synth(77, false);
      sm.g.mdc = 1;
      sm.g.msc = 1;
      sm.g.spcsig = {1.0f};
      sm.g.spcdir1 = {0.0f};
      std::vector<double> xy_max(static_cast<size_t>(kMaxAsciiLoc) * 2u, 1100.0);
      for (size_t i = 0; i < static_cast<size_t>(kMaxAsciiLoc); ++i) xy_max[2 * i + 1] = 2100.0;
      NestPlan p_ok, p_too_many;
      CHECK(build_plan_points(sm.g, xy_max, kAFreq, &p_ok).empty() && p_ok.mip == kMaxAsciiLoc);
      xy_max.push_back(1100.0);
      xy_max.push_back(2100.0);
      CHECK(!build_plan_points(sm.g, xy_max, kAFreq, &p_too_many).empty());
      // NGRID build_plan boundary: 2*(250000+249999)=999,998 allowed; 2*(250000+250000)=1,000,000 refused
      NestGridSpec ns_ok{1100.0, 2100.0, 0.0f, 100.0f, 100.0f, 250000, 249999};
      NestGridSpec ns_bad{1100.0, 2100.0, 0.0f, 100.0f, 100.0f, 250000, 250000};
      CHECK(build_plan(sm.g, ns_ok, &p_ok).empty() && p_ok.mip == 999998);
      CHECK(!build_plan(sm.g, ns_bad, &p_too_many).empty());
      // parse_points_file boundary: 999,999 allowed; 1,000,000 refused
      std::string s_pts;
      s_pts.reserve(static_cast<size_t>(kMaxAsciiLoc + 1) * 4u);
      for (int32_t i = 0; i < kMaxAsciiLoc; ++i) s_pts += "1 2\n";
      std::vector<double> parsed;
      std::string perr;
      CHECK(parse_points_file(s_pts, &parsed, &perr) && parsed.size() == static_cast<size_t>(kMaxAsciiLoc) * 2u);
      s_pts += "1 2\n";
      CHECK(!parse_points_file(s_pts, &parsed, &perr) && parsed.empty());
    }
  }

  // 3. Stream-ordered CudaExtractor on two concurrent cudaStreamNonBlocking streams
  {
    std::string why;
    if (!CudaExtractor::available(&why)) {
      std::printf("unit cuda_stream: skipped (%s)\n", why.c_str());
    } else {
      Synth s1 = make_synth(101, true);
      Synth s2 = make_synth(202, false);
      s1.dep2[static_cast<size_t>(kg(s1.g, 6, 2) - 1)] = 0.01f;  // dry
      const int64_t nbin = int64_t(s1.g.mdc) * s1.g.msc;
      for (int64_t b = 0; b < nbin; ++b)
        s2.ac2[static_cast<size_t>(int64_t(kg(s2.g, 3, 2) - 1) * nbin + b)] = 0.0f;  // ZERO

      const std::vector<double> xy1 = {-17.290, 27.790, -17.287, 27.792, -17.275, 27.785, -18.0, 27.8};
      const std::vector<double> xy2 = {1200.0, 2100.0, 1250.0, 2250.0, 1300.0, 2200.0, 500.0, 2100.0};
      NestPlan p1, p2;
      CHECK(build_plan_points(s1.g, xy1, kAFreq, &p1).empty());
      CHECK(build_plan_points(s2.g, xy2, kAFreq, &p2).empty());

      ExtractRaw c1, c2, g1, g2;
      extract_cpu(p1, s1.ac2.data(), s1.dep2.data(), &c1);
      extract_cpu(p2, s2.ac2.data(), s2.dep2.data(), &c2);

      void *st1 = nullptr, *st2 = nullptr;
      void *da1 = nullptr, *dd1 = nullptr, *da2 = nullptr, *dd2 = nullptr;
      CudaExtractor cx1, cx2;
      bool ok = dev_stream_create(&st1).empty() && dev_stream_create(&st2).empty() && st1 != nullptr &&
                st2 != nullptr && st1 != st2 && cx1.prepare(p1).empty() && cx2.prepare(p2).empty() &&
                dev_alloc(&da1, s1.ac2.size() * 4).empty() && dev_alloc(&dd1, s1.dep2.size() * 4).empty() &&
                dev_alloc(&da2, s2.ac2.size() * 4).empty() && dev_alloc(&dd2, s2.dep2.size() * 4).empty() &&
                dev_upload(da1, s1.ac2.data(), s1.ac2.size() * 4).empty() &&
                dev_upload(dd1, s1.dep2.data(), s1.dep2.size() * 4).empty() &&
                dev_upload(da2, s2.ac2.data(), s2.ac2.size() * 4).empty() &&
                dev_upload(dd2, s2.dep2.data(), s2.dep2.size() * 4).empty() && dev_sync().empty();
      // Launch both concurrently on independent non-blocking streams!
      ok = ok && cx1.run_stream(static_cast<const float*>(da1), static_cast<const float*>(dd1), st1).empty() &&
           cx2.run_stream(static_cast<const float*>(da2), static_cast<const float*>(dd2), st2).empty() &&
           cx1.fetch_raw_stream(&g1, st1).empty() && cx2.fetch_raw_stream(&g2, st2).empty();
      CHECK(ok);
      CHECK(g1.status == c1.status && g1.nonfinite == c1.nonfinite);
      CHECK(std::memcmp(g1.facout.data(), c1.facout.data(), c1.facout.size() * 4) == 0);
      CHECK(std::memcmp(g1.values.data(), c1.values.data(), c1.values.size() * 4) == 0);
      CHECK(g2.status == c2.status && g2.nonfinite == c2.nonfinite);
      CHECK(std::memcmp(g2.facout.data(), c2.facout.data(), c2.facout.size() * 4) == 0);
      CHECK(std::memcmp(g2.values.data(), c2.values.data(), c2.values.size() * 4) == 0);

      // Verify fetch_head_stream matches fetch_raw_stream
      std::vector<int32_t> hst;
      std::vector<float> hfac;
      int64_t hnf = -1;
      CHECK(cx1.fetch_head_stream(&hst, &hfac, &hnf, st1).empty());
      CHECK(hst == g1.status && hnf == g1.nonfinite &&
            std::memcmp(hfac.data(), g1.facout.data(), g1.facout.size() * 4) == 0);

      // Verify null input rejection
      CHECK(!cx1.run_stream(nullptr, static_cast<const float*>(dd1), st1).empty());
      CHECK(!cx1.fetch_raw_stream(nullptr, st1).empty());

      dev_free(da1);
      dev_free(dd1);
      dev_free(da2);
      dev_free(dd2);
      CHECK(dev_stream_destroy(st1).empty());
      CHECK(dev_stream_destroy(st2).empty());
    }
  }
}

int run_oracle_mode(const std::string& capsule, const std::string& hotfile, const std::string& points_path,
                    const std::string& reference, FreqKind freq_kind, bool has_xoffs, double xoffs, bool has_yoffs,
                    double yoffs, bool has_naut, int nautical, bool cuda, const std::string& expect_refuse) {
  std::string out = "{\"tool\":\"test_nest_specout\",\"freq\":" +
                    jstr(freq_kind == kAFreq ? "AFREQ" : "RFREQ");
  bool pass = true;
  auto fail = [&](const std::string& key, const std::string& msg) {
    out += ",\"" + key + "\":" + jstr(msg);
    pass = false;
  };

  auto t0 = std::chrono::steady_clock::now();
  ParentGrid g;
  std::vector<float> dep2;
  std::string e = parent_from_capsule(capsule, &g, &dep2);
  if (!e.empty()) {
    std::printf("{\"tool\":\"test_nest_specout\",\"pass\":false,\"error\":%s}\n", jstr(e).c_str());
    return 1;
  }
  if (has_xoffs) { g.xoffs = static_cast<float>(xoffs); g.have_xoffs = true; }
  if (has_yoffs) { g.yoffs = static_cast<float>(yoffs); g.have_yoffs = true; }
  if (has_naut) { g.bnaut = nautical; g.have_bnaut = true; }

  bool ok_pts = false;
  const std::string pts_text = slurp(points_path, &ok_pts);
  std::vector<double> xy;
  std::string perr;
  if (!ok_pts) {
    fail("points_read_error", "cannot read " + points_path);
  } else if (!parse_points_file(pts_text, &xy, &perr)) {
    fail("points_parse_error", perr);
  }
  if (!expect_refuse.empty()) {
    if (!pass) {
      out += ",\"pass\":false}";
      std::printf("%s\n", out.c_str());
      return 1;
    }
    NestPlan plan;
    const std::string pe = build_plan_points(g, xy, freq_kind, &plan);
    const bool refused = !pe.empty() && pe.find(expect_refuse) != std::string::npos;
    std::printf("{\"tool\":\"test_nest_specout\",\"expect_refuse\":%s,\"error\":%s,\"pass\":%s}\n",
                jstr(expect_refuse).c_str(), jstr(pe).c_str(), refused ? "true" : "false");
    return refused ? 0 : 1;
  }

  HotFile hf;
  e = read_hotfile(hotfile, g.mcgrd, &hf);
  if (!e.empty()) {
    std::printf("{\"tool\":\"test_nest_specout\",\"pass\":false,\"error\":%s}\n", jstr(e).c_str());
    return 1;
  }
  g.vertxt = hf.vertxt;
  g.projid = hf.projid;
  g.projnr = hf.projnr;

  {
    const std::string be = check_hotfile_binding(g, hf);
    out += ",\"hotfile_binding_exact\":" + std::string(be.empty() ? "true" : "false");
    if (!be.empty()) fail("hotfile_binding_error", be);
  }
  if (!pass) {
    out += ",\"pass\":false}";
    std::printf("%s\n", out.c_str());
    return 1;
  }

  NestPlan plan;
  e = build_plan_points(g, xy, freq_kind, &plan);
  if (!e.empty()) {
    std::printf("{\"tool\":\"test_nest_specout\",\"pass\":false,\"error\":%s}\n", jstr(e).c_str());
    return 1;
  }
  auto t1 = std::chrono::steady_clock::now();
  out += ",\"mip\":" + std::to_string(plan.mip) + ",\"mcgrd\":" + std::to_string(g.mcgrd) +
         ",\"mdc\":" + std::to_string(g.mdc) + ",\"msc\":" + std::to_string(g.msc) +
         ",\"plan_census\":{\"static_exc_swipol\":" + std::to_string(plan.n_static_exc) +
         ",\"static_nodata_swcmsp_swoina\":" + std::to_string(plan.n_static_nodata) +
         ",\"swipol_weights_zeroed\":" + std::to_string(plan.n_ip_zeroed) +
         ",\"swoina_weights_zeroed\":" + std::to_string(plan.n_sp_zeroed) +
         ",\"swoina_sumww_divide\":" + std::to_string(plan.n_sp_divide) + "}";

  // (1) CPU extraction vs pristine serial SWAN SPECOUT ASCII file (0 byte diffs)
  ExtractRaw raw_cpu;
  auto t2 = std::chrono::steady_clock::now();
  extract_cpu(plan, hf.ac2.data(), dep2.data(), &raw_cpu);
  auto t3 = std::chrono::steady_clock::now();
  NestBnd ext;
  e = finalize(plan, raw_cpu, &ext);
  bool ok_ref = false;
  const std::string ref_text = slurp(reference, &ok_ref);
  if (!ok_ref) fail("reference_error", "cannot read " + reference);
  std::string ext_text;
  if (e.empty()) e = write_ascii(ext, &ext_text);

  int64_t n_nodata = 0;
  for (int32_t s : raw_cpu.status) n_nodata += s == kNoData ? 1 : 0;
  const int64_t nod_why = raw_cpu.n_ip_static + raw_cpu.n_ip_dry + raw_cpu.n_ip_sumww + raw_cpu.n_dep_le0 +
                          raw_cpu.n_sp_static + raw_cpu.n_sp_dry;
  out += ",\"cpu_census\":{\"factor\":" + std::to_string(raw_cpu.n_factor) + ",\"zero\":" +
         std::to_string(raw_cpu.n_zero) + ",\"nodata\":" + std::to_string(n_nodata) +
         ",\"nodata_swipol_static\":" + std::to_string(raw_cpu.n_ip_static) +
         ",\"nodata_swipol_dry\":" + std::to_string(raw_cpu.n_ip_dry) +
         ",\"nodata_swipol_sumww\":" + std::to_string(raw_cpu.n_ip_sumww) +
         ",\"nodata_dep_le0\":" + std::to_string(raw_cpu.n_dep_le0) +
         ",\"nodata_swoina_static\":" + std::to_string(raw_cpu.n_sp_static) +
         ",\"nodata_swoina_dry\":" + std::to_string(raw_cpu.n_sp_dry) +
         ",\"census_complete\":" + std::string(n_nodata == nod_why ? "true" : "false") + "}";
  if (n_nodata != nod_why) pass = false;
  out += ",\"load_s\":" + std::to_string(secs(t0, t1)) + ",\"cpu_extract_s\":" + std::to_string(secs(t2, t3));

  if (!e.empty()) {
    fail("cpu_error", e);
  } else if (ok_ref) {
    const bool same = ext_text == ref_text;
    size_t diff_bytes = 0;
    const size_t min_len = ext_text.size() < ref_text.size() ? ext_text.size() : ref_text.size();
    for (size_t i = 0; i < min_len; ++i) diff_bytes += ext_text[i] != ref_text[i] ? 1u : 0u;
    diff_bytes += (ext_text.size() > ref_text.size() ? ext_text.size() - ref_text.size() : ref_text.size() - ext_text.size());
    out += ",\"cpu_ascii_bytes\":" + std::to_string(ext_text.size()) +
           ",\"reference_bytes\":" + std::to_string(ref_text.size()) +
           ",\"cpu_byte_diffs\":" + std::to_string(diff_bytes) +
           ",\"cpu_ascii_eq_oracle\":" + std::string(same ? "true" : "false");
    char crc_b[16];
    std::snprintf(crc_b, sizeof crc_b, "%08x", swg::crc32_update(0, ref_text.data(), ref_text.size()));
    out += ",\"reference_crc32\":\"" + std::string(crc_b) + "\"";
    if (!same) {
      pass = false;
      const size_t d = first_diff(ext_text, ref_text);
      const size_t ls = ref_text.rfind('\n', d == 0 ? 0 : d - 1);
      const size_t s0 = ls == std::string::npos ? 0 : ls + 1;
      out += ",\"first_diff_offset\":" + std::to_string(d) +
             ",\"oracle_line\":" + jstr(ref_text.substr(s0, 80)) +
             ",\"ours_line\":" + jstr(ext_text.substr(s0, 80));
    }
  }

  // (2) Round-trip of oracle ASCII -> NestBnd -> ASCII & binary
  if (ok_ref) {
    NestBnd ref;
    e = read_ascii(ref_text, &ref);
    if (!e.empty()) {
      fail("read_ascii_error", e);
    } else {
      std::string back;
      e = write_ascii(ref, &back);
      const bool rt = e.empty() && back == ref_text;
      out += ",\"ascii_roundtrip_exact\":" + std::string(rt ? "true" : "false");
      if (!rt) pass = false;
      std::vector<uint8_t> bin;
      NestBnd fromb;
      e = to_binary(ref, &bin);
      if (e.empty()) e = from_binary(bin.data(), bin.size(), &fromb);
      if (e.empty()) e = compare(ref, fromb);
      out += ",\"binary_roundtrip_exact\":" + std::string(e.empty() ? "true" : "false");
      if (!e.empty()) fail("binary_roundtrip_error", e);
    }
  }

  // (3) CUDA run_stream + fetch_raw_stream on a non-blocking CUDA stream vs CPU & oracle (0 byte diffs)
  if (cuda) {
    std::string why;
    if (!CudaExtractor::available(&why)) {
      fail("cuda_error", why);
    } else {
      CudaExtractor cx;
      void *stream = nullptr, *d_ac2 = nullptr, *d_dep2 = nullptr;
      e = dev_stream_create(&stream);
      if (e.empty()) e = cx.prepare(plan);
      if (e.empty()) e = dev_alloc(&d_ac2, hf.ac2.size() * 4);
      if (e.empty()) e = dev_alloc(&d_dep2, dep2.size() * 4);
      if (e.empty()) e = dev_upload(d_ac2, hf.ac2.data(), hf.ac2.size() * 4);
      if (e.empty()) e = dev_upload(d_dep2, dep2.data(), dep2.size() * 4);
      if (e.empty()) e = dev_sync();
      ExtractRaw raw_gpu;
      double best_s = 1e9;
      for (int rep = 0; rep < 5 && e.empty(); ++rep) {
        auto a = std::chrono::steady_clock::now();
        e = cx.run_stream(static_cast<const float*>(d_ac2), static_cast<const float*>(d_dep2), stream);
        if (e.empty()) e = cx.fetch_raw_stream(&raw_gpu, stream);
        auto b = std::chrono::steady_clock::now();
        if (secs(a, b) < best_s) best_s = secs(a, b);
      }
      std::vector<int32_t> hst;
      std::vector<float> hfac;
      int64_t hnf = -1;
      if (e.empty()) e = cx.fetch_head_stream(&hst, &hfac, &hnf, stream);
      if (!e.empty()) {
        fail("cuda_error", e);
      } else {
        const bool st_eq = raw_gpu.status == raw_cpu.status;
        const bool fo_eq = std::memcmp(raw_gpu.facout.data(), raw_cpu.facout.data(), raw_cpu.facout.size() * 4) == 0;
        const bool va_eq = std::memcmp(raw_gpu.values.data(), raw_cpu.values.data(), raw_cpu.values.size() * 4) == 0;
        const bool hd_eq = hst == raw_gpu.status && hnf == raw_gpu.nonfinite &&
                           std::memcmp(hfac.data(), raw_gpu.facout.data(), raw_gpu.facout.size() * 4) == 0;
        NestBnd gb;
        std::string gt;
        std::string fe = finalize(plan, raw_gpu, &gb);
        if (fe.empty()) fe = write_ascii(gb, &gt);
        const bool gs = fe.empty() && ok_ref && gt == ref_text;
        out += ",\"cuda_stream_nonblocking\":true,\"cuda_eq_cpu\":{\"status\":" +
               std::string(st_eq ? "true" : "false") + ",\"factor\":" + (fo_eq ? "true" : "false") +
               ",\"values\":" + (va_eq ? "true" : "false") + ",\"head\":" + (hd_eq ? "true" : "false") +
               "},\"cuda_ascii_eq_oracle\":" + std::string(gs ? "true" : "false") +
               ",\"cuda_stream_extract_best_s\":" + std::to_string(best_s) +
               ",\"cuda_device_bytes\":" + std::to_string(cx.bytes_device());
        if (!(st_eq && fo_eq && va_eq && hd_eq && gs)) {
          pass = false;
          if (!fe.empty()) fail("cuda_finalize_error", fe);
        }
      }
      if (d_ac2) dev_free(d_ac2);
      if (d_dep2) dev_free(d_dep2);
      if (stream) dev_stream_destroy(stream);
    }
  }

  out += ",\"pass\":" + std::string(pass ? "true" : "false") + "}";
  std::printf("%s\n", out.c_str());
  return pass ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--unit")) {
    run_unit_tests();
    std::printf("test_nest_specout(unit): %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
  }
  std::string capsule, hotfile, points_path, reference, freq_s = "abs", expect_refuse;
  double xoffs = 0.0, yoffs = 0.0;
  bool has_xoffs = false, has_yoffs = false, has_naut = false, cuda = false, also_unit = false;
  int nautical = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--capsule") capsule = next();
    else if (a == "--hotfile") hotfile = next();
    else if (a == "--points") points_path = next();
    else if (a == "--reference") reference = next();
    else if (a == "--freq") freq_s = next();
    else if (a == "--expect-refuse") expect_refuse = next();
    else if (a == "--xoffs") { xoffs = std::strtod(next().c_str(), nullptr); has_xoffs = true; }
    else if (a == "--yoffs") { yoffs = std::strtod(next().c_str(), nullptr); has_yoffs = true; }
    else if (a == "--nautical") { nautical = std::atoi(next().c_str()); has_naut = true; }
    else if (a == "--cuda") cuda = true;
    else if (a == "--unit") also_unit = true;
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  FreqKind fk = kAFreq;
  if (freq_s == "abs" || freq_s == "ABS" || freq_s == "AFREQ") fk = kAFreq;
  else if (freq_s == "rel" || freq_s == "REL" || freq_s == "RFREQ") fk = kRFreq;
  else {
    std::fprintf(stderr, "bad --freq %s (use abs or rel)\n", freq_s.c_str());
    return 2;
  }
  if (also_unit) {
    run_unit_tests();
    if (g_fail != 0) {
      std::printf("test_nest_specout(unit): %d passed, %d failed\n", g_pass, g_fail);
      return 1;
    }
  }
  if (capsule.empty() || points_path.empty() || (expect_refuse.empty() && (hotfile.empty() || reference.empty()))) {
    std::fprintf(stderr, "usage: test_nest_specout [--unit] | --capsule C --points P (--expect-refuse S | --hotfile H --reference R) [--freq abs|rel] [--cuda]\n");
    return 2;
  }
  return run_oracle_mode(capsule, hotfile, points_path, reference, fk, has_xoffs, xoffs, has_yoffs, yoffs, has_naut,
                         nautical, cuda, expect_refuse);
}
