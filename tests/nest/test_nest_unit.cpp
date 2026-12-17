// V0 unit tests of the parent → nest handoff (lane m1b-canairy-serve): SWAN number formats and
// integer power, every branch of SWIPOL/SWCMSP/SWOINA/WRSPEC on a synthetic grid, CPU == CUDA on
// random states (when a device is present), and the fail-closed parsers (JSON, ASCII, binary).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <fcntl.h>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include "abi/swg.h"
#include "capsule/capsule.h"
#include "nest/confined_fs.h"
#include "nest/json.h"
#include "nest/nest_bnd.h"
#include "nest/nest_cuda.h"
#include "nest/nest_handoff.h"
#include "nest/serve.h"
#include "point/m1pos_case.h"
#include "sched/sched.h"

using namespace swg::nest;

static int g_fail = 0, g_pass = 0;
#define CHECK(c)                                                         \
  do {                                                                   \
    if (c) {                                                             \
      ++g_pass;                                                          \
    } else {                                                             \
      ++g_fail;                                                          \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);           \
    }                                                                    \
  } while (0)

static uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

// ---------------------------------------------------------------- synthetic parent grid
// 8 x 6 nodes, unit spacing, Cartesian; node (1,1) is land (KGRPNT = 1); MDC = 4, MSC = 3.
struct Synth {
  ParentGrid g;
  std::vector<float> ac2, dep2;
};
static Synth synth(uint32_t seed) {
  Synth s;
  ParentGrid& g = s.g;
  g.mxc = 8;
  g.myc = 6;
  g.mdc = 4;
  g.msc = 3;
  g.kgrpnt.assign(static_cast<size_t>(g.mxc * g.myc), 1);
  int32_t k = 1;
  for (int iy = 1; iy <= g.myc; ++iy)
    for (int ix = 1; ix <= g.mxc; ++ix)
      if (!(ix == 1 && iy == 1)) g.kgrpnt[static_cast<size_t>((ix - 1) + (iy - 1) * g.mxc)] = ++k;
  g.mcgrd = k;
  g.dx = g.dy = 1.0f;
  g.pi = 4.0f * std::atan(1.0f);
  g.dnorth = 90.0f;
  g.depmin = 0.05f;
  g.kspher = 0;
  g.spcsig = {0.5f, 1.0f, 2.0f};
  g.spcdir1 = {0.0f, 0.5f * g.pi, g.pi, 1.5f * g.pi};
  g.vertxt = "41.51AB             ";
  g.projid = "unit            ";
  g.projnr = "0001";
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  const int64_t nbin = int64_t(g.mdc) * g.msc;
  s.ac2.assign(static_cast<size_t>(int64_t(g.mcgrd) * nbin), 0.0f);
  for (float& v : s.ac2) v = u(rng) * 0.01f;
  s.dep2.assign(static_cast<size_t>(g.mcgrd), 0.0f);
  for (float& v : s.dep2) v = 1.0f + 10.0f * u(rng);
  return s;
}
static int32_t kg(const ParentGrid& g, int ix, int iy) { return g.kgrpnt[static_cast<size_t>((ix - 1) + (iy - 1) * g.mxc)]; }

static void test_formats() {
  CHECK(bits(powisf2(10.0f, -4)) == 0x38d1b717u);  // gfortran 10.**(-4) (probe, pinned gfortran -O)
  CHECK(powisf2(10.0f, 4) == 10000.0f);
  CHECK(powisf2(2.0f, 0) == 1.0f);
  CHECK(eqreal(-99.0f, -99.0f));
  CHECK(!eqreal(-99.0f, -98.99999f));
  CHECK(eqreal(1.0f, std::nanf("")));  // EQREAL is true for NaN (ABS(NaN) > TINY is false)
  CHECK(fortran_e(3.7439568e-05, 18, 8) == "    0.37439568E-04");
  CHECK(fortran_e(-99.0, 14, 4) == "   -0.9900E+02");
  CHECK(fortran_e(0.0, 14, 4) == "    0.0000E+00");
  int32_t d = 0, e = 0;
  e8_digits(3.7439568e-05f, &d, &e);
  CHECK(d == 37439568 && e == -4);
  CHECK(e8_text(d, e) == "    0.37439568E-04");
  CHECK(e8_value(d, e) == std::strtof("0.37439568E-04", nullptr));
  e8_digits(0.1f, &d, &e);  // 0.100000001490116 → 0.10000000E+00 (normalised leading digit)
  CHECK(d == 10000000 && e == 0 && e8_text(d, e) == "    0.10000000E+00");
  e8_digits(1.0e-4f, &d, &e);  // 9.99999974737875e-05 → 0.99999997E-04
  CHECK(d == 99999997 && e == -4);
  CHECK(quantize(2.5f, 1.0f) == 3.0f && quantize(-2.5f, 1.0f) == -3.0f && quantize(-0.4f, 1.0f) == 0.0f &&
        !std::signbit(quantize(-0.4f, 1.0f)));
}

static void test_branches() {
  Synth s = synth(1);
  const int64_t nbin = 12;
  // nest perimeter through nodes: origin (2,1) (0-based x=2, y=1), 3 x 2 meshes, unit steps
  NestGridSpec n;
  n.xpn = 2.0;
  n.ypn = 1.0;
  n.xlenn = 3.0f;
  n.ylenn = 2.0f;
  n.mxn = 3;
  n.myn = 2;
  NestPlan p;
  CHECK(build_plan(s.g, n, &p).empty());
  CHECK(p.mip == 10);
  // first point (3,1) lies on node ix=4, iy=2: one SWOINA corner with weight 1
  {
    const PlanPoint& q = p.pts[0];
    int nz = 0;
    for (int jc = 0; jc < 4; ++jc) nz += q.sp_ww[jc] > 0.0f;
    CHECK(nz == 1 && q.sp_sumww == 1.0f && q.sp_static_nodata == 0 && q.ip_static_exc == 0);
    CHECK(q.sp_indx[0] == kg(s.g, 4, 2) - 1);
  }
  ExtractRaw raw;
  extract_cpu(p, s.ac2.data(), s.dep2.data(), &raw);
  CHECK(raw.nonfinite == 0 && raw.n_factor == 10);
  {  // value table of point 1 = NINT(AC2*SIG/EFAC) of node (4,2), EFAC = 1.01*max*10**-4
    const float* a = s.ac2.data() + int64_t(kg(s.g, 4, 2) - 1) * nbin;
    float m = 0.0f;
    for (int b = 0; b < nbin; ++b) m = std::max(m, a[b] * s.g.spcsig[static_cast<size_t>(b / 4)]);
    const float ef = 1.01f * m * powisf2(10.0f, -4);
    bool ok = true;
    for (int b = 0; b < nbin; ++b) ok = ok && raw.values[static_cast<size_t>(b)] == std::round(a[b] * s.g.spcsig[static_cast<size_t>(b / 4)] / ef);
    CHECK(ok);
    CHECK(raw.facout[0] == ef * 2.0f * (s.g.pi * s.g.pi) / 180.0f);
    // the maximum bin quantizes to NINT(1/1.01e-4) = 9901
    float mx = 0;
    for (int b = 0; b < nbin; ++b) mx = std::max(mx, raw.values[static_cast<size_t>(b)]);
    CHECK(mx == 9901.0f);
  }
  // dry corner (DEP2 <= DEPMIN) at a node the perimeter passes → SWIPOL OUTSID → NODATA
  {
    Synth d = s;
    d.dep2[static_cast<size_t>(kg(s.g, 4, 2) - 1)] = 0.05f;  // exactly DEPMIN (LE)
    extract_cpu(p, d.ac2.data(), d.dep2.data(), &raw);
    CHECK(raw.status[0] == kNoData && raw.n_ip_dry >= 1);
    bool zero_row = true;
    for (int b = 0; b < nbin; ++b) zero_row = zero_row && raw.values[static_cast<size_t>(b)] == 0.0f;
    CHECK(zero_row);
  }
  // negative depth at every node: every corner is dry (DEP2 <= DEPMIN) → SWIPOL exception → NODATA
  {
    Synth d = s;
    for (float& v : d.dep2) v = -1.0f;
    extract_cpu(p, d.ac2.data(), d.dep2.data(), &raw);
    CHECK(raw.n_factor == 0 && raw.n_ip_dry == 10);
  }
  // all-zero spectrum → ZERO
  {
    Synth d = s;
    for (float& v : d.ac2) v = 0.0f;
    extract_cpu(p, d.ac2.data(), d.dep2.data(), &raw);
    CHECK(raw.n_zero == 10 && raw.status[3] == kZero);
  }
  // negative action density: EFAC uses 10*|a| (WRSPEC swanser.ftn:5559)
  {
    Synth d = s;
    float* a = d.ac2.data() + int64_t(kg(s.g, 4, 2) - 1) * nbin;
    for (int b = 0; b < nbin; ++b) a[b] = (b == 5) ? -0.01f : 1.0e-4f;
    extract_cpu(p, d.ac2.data(), d.dep2.data(), &raw);
    CHECK(raw.status[0] == kFactor && raw.n_negative >= 1);
    CHECK(raw.values[5] == std::round(-0.01f * 1.0f / (1.01f * (10.0f * 0.01f * 1.0f) * powisf2(10.0f, -4))));  // ≈ -990
    CHECK(raw.values[5] == -990.0f);
  }
  // non-finite AC2 → extraction fails (never written out)
  {
    Synth d = s;
    d.ac2[static_cast<size_t>(int64_t(kg(s.g, 4, 2) - 1) * nbin)] = std::nanf("");
    extract_cpu(p, d.ac2.data(), d.dep2.data(), &raw);
    NestBnd b;
    CHECK(raw.nonfinite == 1 && !finalize(p, raw, &b).empty());
  }
  // a nest corner next to the land node (1,1): its weight is zeroed and the sum renormalised
  {
    NestGridSpec m;
    m.xpn = 0.25;
    m.ypn = 0.5;
    m.xlenn = 1.0f;
    m.ylenn = 1.0f;
    m.mxn = 4;
    m.myn = 2;
    NestPlan q;
    CHECK(build_plan(s.g, m, &q).empty());
    CHECK(q.n_sp_zeroed > 0 && q.n_sp_divide > 0);
    extract_cpu(q, s.ac2.data(), s.dep2.data(), &raw);
    CHECK(raw.nonfinite == 0 && raw.n_factor > 0);
  }
  // perimeter partly outside the parent grid: SWIPOL static exception and SWCMSP range → NODATA
  {
    NestGridSpec m;
    m.xpn = -2.0;
    m.ypn = 1.0;
    m.xlenn = 4.0f;
    m.ylenn = 2.0f;
    m.mxn = 4;
    m.myn = 2;
    NestPlan q;
    CHECK(build_plan(s.g, m, &q).empty());
    CHECK(q.n_static_exc > 0 && q.n_static_nodata > 0);
    extract_cpu(q, s.ac2.data(), s.dep2.data(), &raw);
    int nod = 0;
    for (int i = 0; i < q.mip; ++i) nod += raw.status[static_cast<size_t>(i)] == kNoData;
    CHECK(nod >= static_cast<int>(q.n_static_nodata));
  }
  // rotated nest (alpn = 30): sincosf path, still a valid plan
  {
    NestGridSpec m = n;
    m.alpn = 30.0f;
    NestPlan q;
    CHECK(build_plan(s.g, m, &q).empty() && q.mip == 10);
  }
  // admission: refused configurations
  {
    NestPlan q;
    ParentGrid g = s.g;
    g.numobs = 1;
    CHECK(!build_plan(g, n, &q).empty());
    g = s.g;
    g.inrhog = 1;
    CHECK(!build_plan(g, n, &q).empty());
    g = s.g;
    g.kgrpnt[3] = g.mcgrd + 1;
    CHECK(!build_plan(g, n, &q).empty());
    g = s.g;
    g.nstatm = 1;
    CHECK(!build_plan(g, n, &q).empty());
  }
  // CPU result → ASCII → read → identical NestBnd (lossless SWAN format, Cartesian LOCATIONS)
  {
    extract_cpu(p, s.ac2.data(), s.dep2.data(), &raw);
    NestBnd b, c;
    CHECK(finalize(p, raw, &b).empty());
    std::string t;
    CHECK(write_ascii(b, &t).empty());
    CHECK(read_ascii(t, &c).empty());
    c.producer = b.producer;
    c.source = b.source;
    CHECK(compare(b, c).empty());
    CHECK(t.find("LOCATIONS") != std::string::npos && t.find("FACTOR") != std::string::npos);
  }
}

static void test_cuda() {
  std::string why;
  if (!CudaExtractor::available(&why)) {
    std::printf("cuda: skipped (%s)\n", why.c_str());
    return;
  }
  int cases = 0;
  for (uint32_t seed = 1; seed <= 6; ++seed) {
    Synth s = synth(seed);
    // mix in every branch: dry nodes, zero nodes, negative values
    std::mt19937 rng(seed * 7u);
    for (size_t i = 0; i < s.dep2.size(); i += 5) s.dep2[i] = (seed % 2) ? 0.05f : -0.5f;
    const int64_t nbin = 12;
    for (int32_t k = 0; k < s.g.mcgrd; k += 3)
      for (int64_t b = 0; b < nbin; ++b) s.ac2[static_cast<size_t>(k * nbin + b)] = (seed % 3 == 0) ? 0.0f : -0.001f * float(b);
    NestGridSpec n;
    n.xpn = 0.3 + 0.1 * seed;
    n.ypn = 0.2;
    n.alpn = 7.0f * float(seed);
    n.xlenn = 5.5f;
    n.ylenn = 3.7f;
    n.mxn = 11;
    n.myn = 7;
    NestPlan p;
    if (!build_plan(s.g, n, &p).empty()) continue;
    ExtractRaw rc, rg;
    extract_cpu(p, s.ac2.data(), s.dep2.data(), &rc);
    CudaExtractor cx;
    void *da = nullptr, *dd = nullptr;
    bool ok = cx.prepare(p).empty() && dev_alloc(&da, s.ac2.size() * 4).empty() && dev_alloc(&dd, s.dep2.size() * 4).empty() &&
              dev_upload(da, s.ac2.data(), s.ac2.size() * 4).empty() && dev_upload(dd, s.dep2.data(), s.dep2.size() * 4).empty() &&
              cx.run(static_cast<float*>(da), static_cast<float*>(dd)).empty() && cx.sync().empty() && cx.fetch_raw(&rg).empty();
    CHECK(ok);
    CHECK(rg.status == rc.status);
    CHECK(std::memcmp(rg.facout.data(), rc.facout.data(), rc.facout.size() * 4) == 0);
    CHECK(std::memcmp(rg.values.data(), rc.values.data(), rc.values.size() * 4) == 0);
    CHECK(rg.nonfinite == rc.nonfinite);
    dev_free(da);
    dev_free(dd);
    ++cases;
  }
  std::printf("cuda: %d random synthetic cases CPU == CUDA checked\n", cases);
}

static void test_json() {
  JVal v;
  CHECK(parse_json("{\"a\":1,\"b\":[true,null,\"x\\u0041\"]}", &v).empty() && v.get("b")->a[2].s == "xA");
  CHECK(!parse_json("{\"a\":1,\"a\":2}", &v).empty());        // duplicate key
  CHECK(!parse_json("{\"a\":1} x", &v).empty());              // trailing garbage
  CHECK(!parse_json("{\"a\":01}", &v).empty());               // leading zero
  CHECK(!parse_json("{\"a\":NaN}", &v).empty());
  CHECK(!parse_json("{\"a\":1e999}", &v).empty());            // not finite
  CHECK(!parse_json("{\"a\":\"\\ud800\"}", &v).empty());      // surrogate
  CHECK(!parse_json("{\"a\":\"x\ny\"}", &v).empty());         // raw control char
  CHECK(!parse_json(std::string(40, '[') + std::string(40, ']'), &v).empty());  // depth
  CHECK(!parse_json("{\"a\":", &v).empty());
  CHECK(json_quote("a\"b\\\n") == "\"a\\\"b\\\\\\u000a\"");
}

static NestBnd small_bnd() {
  Synth s = synth(3);
  NestGridSpec n;
  n.xpn = 2.0;
  n.ypn = 1.0;
  n.xlenn = 3.0f;
  n.ylenn = 2.0f;
  n.mxn = 3;
  n.myn = 2;
  NestPlan p;
  build_plan(s.g, n, &p);
  s.dep2[static_cast<size_t>(kg(s.g, 5, 2) - 1)] = -1.0f;  // some NODATA
  ExtractRaw raw;
  extract_cpu(p, s.ac2.data(), s.dep2.data(), &raw);
  NestBnd b;
  finalize(p, raw, &b);
  return b;
}

static void test_binary() {
  NestBnd b = small_bnd();
  CHECK(validate(b).empty());
  std::vector<uint8_t> bin;
  CHECK(to_binary(b, &bin).empty());
  NestBnd c;
  CHECK(from_binary(bin.data(), bin.size(), &c).empty() && compare(b, c).empty());
  std::vector<uint8_t> again;
  CHECK(to_binary(c, &again).empty() && again == bin);  // canonical
  // every truncation and every single-bit flip of a header/payload byte is rejected
  int rejected = 0, tried = 0;
  for (size_t cut = 0; cut < bin.size(); cut += 7) {
    ++tried;
    rejected += !from_binary(bin.data(), cut, &c).empty();
  }
  for (size_t i = 0; i < bin.size(); i += 5) {
    std::vector<uint8_t> x = bin;
    x[i] ^= 0x10u;
    ++tried;
    rejected += !from_binary(x.data(), x.size(), &c).empty();
  }
  CHECK(rejected == tried);
  // semantic refusals by validate()
  NestBnd x = b;
  x.values[0] = std::nanf("");
  CHECK(!validate(x).empty());
  x = b;
  for (size_t i = 0; i < x.status.size(); ++i)
    if (x.status[i] == kNoData) {
      x.values[i * 12] = 1.0f;  // NODATA row with data (cross-job bleed signature)
      break;
    }
  CHECK(!validate(x).empty());
  x = b;
  x.freq_hz[1] = x.freq_hz[0];
  CHECK(!validate(x).empty());
  x = b;
  x.status[0] = 7;
  CHECK(!validate(x).empty());
  x = b;
  x.rfac[0] = x.rfac[0] * 1.0000001f;  // digits no longer match
  CHECK(!validate(x).empty());
  x = b;
  x.xy.pop_back();
  CHECK(!validate(x).empty());
}

static void test_ascii() {
  NestBnd b = small_bnd();
  std::string t;
  CHECK(write_ascii(b, &t).empty());
  NestBnd c;
  CHECK(read_ascii(t, &c).empty());
  std::string t2;
  CHECK(write_ascii(c, &t2).empty() && t2 == t);
  // refusals of lossy writes
  NestBnd x = b;
  for (size_t i = 0; i < x.status.size(); ++i)
    if (x.status[i] == kFactor) {
      x.values[i * 12] = 0.5f;
      break;
    }
  CHECK(!write_ascii(x, &t2).empty());
  x = b;
  for (size_t i = 0; i < x.status.size(); ++i)
    if (x.status[i] == kFactor) {
      x.fac_digits[i] = 0;
      x.fac_e10[i] = 0;
      break;
    }
  CHECK(!write_ascii(x, &t2).empty());
  // parser refusals
  auto bad = [&](const std::string& s) { return !read_ascii(s, &c).empty(); };
  CHECK(bad(""));
  CHECK(bad("XWAN   1\n"));
  {
    std::string s = t;
    s.replace(s.find("LOCATIONS"), 9, "TIME     ");
    CHECK(bad(s));
  }
  CHECK(bad(t + "FACTOR\n"));                                       // trailing data
  CHECK(bad(t.substr(0, t.size() - 6)));                           // truncated
  {
    std::string s = t;
    const size_t f = s.find("FACTOR\n");
    s.replace(f, 6, "FACTUR");
    CHECK(bad(s));
  }
  {
    std::string s = t;
    s.insert(s.find("FACTOR\n") + 7, "   nan\n");
    CHECK(bad(s));
  }
  {
    std::string s = t;
    s[s.find("QUANT")] = 'X';
    CHECK(bad(s));
  }
  {
    std::string s = t;
    s.insert(s.size() / 2, "\r");
    CHECK(bad(s));
  }
}

// ---------------------------------------------------------------- r1: hotfile binding (Class A #1)
// A hotfile as BACKUP writes it for the synthetic grid (swanpre1.ftn:6896-6945): every header record
// is bound to the capsule; same-shape hotfiles with other axes / locations are refused.
static HotFile hot_of(const ParentGrid& g) {
  HotFile h;
  h.nstatm = g.nstatm;
  h.optg = g.optg;
  h.mxc = g.mxc;
  h.myc = g.myc;
  h.msc = g.msc;
  h.mdc = g.mdc;
  h.kgrpnt = g.kgrpnt;
  for (int ix = 1; ix <= g.mxc; ++ix)
    for (int iy = 1; iy <= g.myc; ++iy) {
      const size_t c = static_cast<size_t>((ix - 1) + (iy - 1) * g.mxc);
      h.xy.push_back(g.xcgrid[c] + g.xoffs);
      h.xy.push_back(g.ycgrid[c] + g.yoffs);
    }
  const float pi2 = 2.0f * g.pi;
  for (float s : g.spcsig) h.freq_hz.push_back(s / pi2);
  for (float d : g.spcdir1) h.dir_deg.push_back(d * 180.0f / g.pi);
  return h;
}
static float next_up(float v) { return std::nextafter(v, 1e30f); }
static void test_hotfile_binding() {
  Synth s = synth(7);
  ParentGrid& g = s.g;
  for (int iy = 1; iy <= g.myc; ++iy)
    for (int ix = 1; ix <= g.mxc; ++ix) {
      g.xcgrid.push_back(static_cast<float>(ix - 1) * g.dx);
      g.ycgrid.push_back(static_cast<float>(iy - 1) * g.dy);
    }
  g.xoffs = 6960.2f;
  g.yoffs = 0.0f;
  const HotFile h0 = hot_of(g);
  CHECK(check_hotfile_binding(g, h0).empty());
  auto refused = [&](HotFile h) { return !check_hotfile_binding(g, h).empty(); };
  {  // the reviewer's probe: every frequency * 1.01, same shape and KGRPNT
    HotFile h = h0;
    for (float& f : h.freq_hz) f *= 1.01f;
    CHECK(refused(h));
  }
  {
    HotFile h = h0;
    h.freq_hz[1] = next_up(h.freq_hz[1]);
    CHECK(refused(h));
  }
  {
    HotFile h = h0;
    for (float& d : h.dir_deg) d += 1.0f;
    CHECK(refused(h));
  }
  {
    HotFile h = h0;
    h.dir_deg.back() = next_up(h.dir_deg.back());
    CHECK(refused(h));
  }
  {
    HotFile h = h0;
    for (size_t k = 0; k < h.xy.size(); k += 2) h.xy[k] += 1.0f;
    CHECK(refused(h));
  }
  {
    HotFile h = h0;
    h.xy[h.xy.size() / 2 + 1] = next_up(h.xy[h.xy.size() / 2 + 1]);
    CHECK(refused(h));
  }
  {
    HotFile h = h0;
    std::swap(h.mxc, h.myc);
    CHECK(refused(h));
  }
  {
    HotFile h = h0;
    h.kgrpnt[5] = 1;
    CHECK(refused(h));
  }
  {
    HotFile h = h0;
    h.optg = 3;
    CHECK(refused(h));
  }
  {  // the same hotfile with a different XOFFS in the request: refused (its coordinates no longer match)
    ParentGrid g2 = g;
    g2.xoffs = 6960.25f;
    CHECK(!check_hotfile_binding(g2, h0).empty());
    g2 = g;
    g2.yoffs = 0.5f;
    CHECK(!check_hotfile_binding(g2, h0).empty());
  }
  {  // missing arrays fail closed
    ParentGrid g2 = g;
    g2.xcgrid.clear();
    CHECK(!check_hotfile_binding(g2, h0).empty());
    HotFile h = h0;
    h.freq_hz.pop_back();
    CHECK(refused(h));
  }
}

// ---------------------------------------------------------------- r1: confined I/O (Class A #2a)
static bool write_raw(const std::string& p, const std::string& s) {
  std::FILE* f = std::fopen(p.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(s.data(), 1, s.size(), f) == s.size();
  return std::fclose(f) == 0 && ok;
}
static bool exists_l(const std::string& p) {
  struct stat st;
  return ::lstat(p.c_str(), &st) == 0;
}
static bool is_link(const std::string& p) {
  struct stat st;
  return ::lstat(p.c_str(), &st) == 0 && S_ISLNK(st.st_mode);
}
static void test_confined_fs() {
  char tmpl[] = "/dev/shm/swg-nest-unit-XXXXXX";
  const char* base = ::mkdtemp(tmpl);
  CHECK(base != nullptr);
  if (!base) return;
  const std::string B = base, A = B + "/allowed", O = B + "/outside";
  CHECK(::mkdir(A.c_str(), 0755) == 0 && ::mkdir(O.c_str(), 0755) == 0 && ::mkdir((A + "/sub").c_str(), 0755) == 0);
  ConfinedFs fs;
  CHECK(!fs.add_root("relative").empty());
  CHECK(!fs.add_root(B + "/missing").empty());
  CHECK(fs.add_root(A + "/").empty());  // trailing slash tolerated
  std::vector<uint8_t> got;
  const std::string payload = "payload-123";
  // plain write + read inside the root (atomic publication)
  CHECK(fs.write_atomic(A + "/sub/f.bin", payload.data(), payload.size()).empty());
  CHECK(fs.read_all(A + "/sub/f.bin", 1 << 20, &got).empty() && std::string(got.begin(), got.end()) == payload);
  CHECK(!fs.read_all(A + "/sub/f.bin", 4, &got).empty());  // larger than allowed
  // overwrite of an existing regular target
  CHECK(fs.write_atomic(A + "/sub/f.bin", "x", 1).empty());
  CHECK(fs.read_all(A + "/sub/f.bin", 16, &got).empty() && got.size() == 1);
  // the review's probe: '<target>.part' planted as a symlink out of the root
  CHECK(::symlink((O + "/leaked.bin").c_str(), (A + "/escaped.swnb.part").c_str()) == 0);
  const std::string e1 = fs.write_atomic(A + "/escaped.swnb", payload.data(), payload.size());
  CHECK(!exists_l(O + "/leaked.bin"));
  CHECK(e1.empty() && !is_link(A + "/escaped.swnb"));
  // target symlink (dangling / to an existing outside file / to an inside file): refused, nothing written
  CHECK(::symlink((O + "/dangling.bin").c_str(), (A + "/t1").c_str()) == 0);
  CHECK(!fs.write_atomic(A + "/t1", "x", 1).empty() && !exists_l(O + "/dangling.bin") && is_link(A + "/t1"));
  CHECK(!fs.check_write(A + "/t1").empty());
  CHECK(write_raw(O + "/victim", "untouched"));
  CHECK(::symlink((O + "/victim").c_str(), (A + "/t2").c_str()) == 0);
  CHECK(!fs.write_atomic(A + "/t2", "x", 1).empty());
  CHECK(fs.read_all(A + "/sub/f.bin", 16, &got).empty());
  {
    std::FILE* f = std::fopen((O + "/victim").c_str(), "rb");
    char b[32] = {0};
    const size_t n = f ? std::fread(b, 1, sizeof b, f) : 0;
    if (f) std::fclose(f);
    CHECK(std::string(b, n) == "untouched");
  }
  // leaf symlink reads (outside and inside targets) are refused
  CHECK(!fs.read_all(A + "/t2", 1 << 20, &got).empty());
  CHECK(::symlink((A + "/sub/f.bin").c_str(), (A + "/inlink").c_str()) == 0);
  CHECK(!fs.read_all(A + "/inlink", 1 << 20, &got).empty());
  // directory component symlink out of the root: no read, no write through it
  CHECK(::symlink(O.c_str(), (A + "/dlink").c_str()) == 0);
  CHECK(!fs.read_all(A + "/dlink/victim", 1 << 20, &got).empty());
  CHECK(!fs.write_atomic(A + "/dlink/new.bin", "x", 1).empty() && !exists_l(O + "/new.bin"));
  CHECK(!fs.check_write(A + "/dlink/new.bin").empty());
  // lexical refusals
  for (const char* bad : {"/sub/../../outside/victim", "/./sub/f.bin", "//sub/f.bin", "/sub/", "/sub/.", "/sub/.."})
    CHECK(!fs.read_all(A + bad, 1 << 20, &got).empty());
  CHECK(!fs.read_all(O + "/victim", 1 << 20, &got).empty());  // outside the roots
  CHECK(!fs.read_all(A, 1 << 20, &got).empty());              // the root itself is no file
  CHECK(!fs.read_all(A + "/sub", 1 << 20, &got).empty());     // a directory
  CHECK(!fs.read_all(std::string("relative/x"), 1 << 20, &got).empty());
  {
    std::string nul = A + "/sub/f.bin";
    nul[A.size() + 2] = '\0';
    CHECK(!fs.read_all(nul, 1 << 20, &got).empty());
  }
  // fifo: refused at once (never blocks)
  CHECK(::mkfifo((A + "/fifo").c_str(), 0644) == 0);
  CHECK(!fs.read_all(A + "/fifo", 1 << 20, &got).empty());
  CHECK(!fs.write_atomic(A + "/fifo", "x", 1).empty());
  // a target that is a directory: refused
  CHECK(!fs.write_atomic(A + "/sub", "x", 1).empty());
  // missing directory
  CHECK(!fs.write_atomic(A + "/nodir/x.bin", "x", 1).empty());
  // the outside directory holds only what the test put there; no temporaries are left in the root
  int n_out = 0, n_tmp = 0;
  for (const char* nm : {"leaked.bin", "dangling.bin", "new.bin"}) n_out += exists_l(O + "/" + nm) ? 1 : 0;
  {
    DIR* d = ::opendir(A.c_str());
    while (d) {
      dirent* de = ::readdir(d);
      if (!de) break;
      if (std::strstr(de->d_name, ".swgtmp.")) ++n_tmp;
    }
    if (d) ::closedir(d);
  }
  CHECK(n_out == 0 && n_tmp == 0);
  // clean up by exact names
  for (const char* nm : {"/escaped.swnb.part", "/escaped.swnb", "/t1", "/t2", "/inlink", "/dlink", "/fifo", "/sub/f.bin"})
    ::unlink((A + nm).c_str());
  ::unlink((O + "/victim").c_str());
  ::rmdir((A + "/sub").c_str());
  ::rmdir(A.c_str());
  ::rmdir(O.c_str());
  CHECK(::rmdir(B.c_str()) == 0);
}

// ---------------------------------------------------------------- lane m3-nstat-fullphys / v23-release-flip:
// Release swg::nest::Server (swgnest, zero validation hooks) MUST refuse:
//   (a) a complete NSTATC=1 ITERMX=1 BSBT full-physics capsule on load_m1pos & load_p4 (swg-serve is stationary-only,
//       spec.ac1 = false; refused structurally once NSTATC=1 is gpu-validated, or by feature gate on capped builds),
//   (b) a stationary ICOND=4 hotstart capsule on load_p4 (Pass-1 A1: P4 requires cold-start ICOND != 4), AND
//   (c) a gpu-implemented-only capsule (LSETUP=1) on load_m1pos & load_p4, even when SWG_ADMIT=implemented is in env!
static void test_serve_spb_release_refusal() {
  char tmpl[] = "/dev/shm/swg-nest-spb-XXXXXX";
  const char* base = ::mkdtemp(tmpl);
  CHECK(base != nullptr);
  if (!base) return;
  const std::string dir(base);
  const std::string cap_path = dir + "/spb_nstat_itermx1.swgc";
  const std::string ic4_path = dir + "/stat_icond4.swgc";
  const std::string impl_path = dir + "/impl_lsetup1.swgc";
  auto write_cap = [&](const std::string& out_path, int32_t nstatc, int32_t lsetup, int32_t icond) {
    swg::FileSink sink(out_path);
    swg::CapsuleWriter w(sink);
    std::string err;
    bool ok = sink.ok() && w.begin();
    auto put_i = [&](const char* k, int32_t v) {
      swg::EntryMeta m; m.name = k; m.klass = SWG_CASE; m.dtype = SWG_I32;
      ok = ok && w.put(m, &v, &err);
    };
    auto put_l = [&](const char* k, int32_t v) {
      swg::EntryMeta m; m.name = k; m.klass = SWG_CASE; m.dtype = SWG_LOGICAL;
      ok = ok && w.put(m, &v, &err);
    };
    auto put_f = [&](const char* k, float v) {
      swg::EntryMeta m; m.name = k; m.klass = SWG_CASE; m.dtype = SWG_F32;
      ok = ok && w.put(m, &v, &err);
    };
    auto put_d = [&](const char* k, double v) {
      swg::EntryMeta m; m.name = k; m.klass = SWG_STEP; m.dtype = SWG_F64;
      ok = ok && w.put(m, &v, &err);
    };
    auto put_arr = [&](const char* k, int32_t cls, int32_t dt, std::initializer_list<int64_t> sh, const void* p) {
      swg::EntryMeta m; m.name = k; m.klass = cls; m.dtype = dt; m.rank = static_cast<int32_t>(sh.size());
      size_t i = 0; for (int64_t d : sh) { m.shape[i] = d; m.lbound[i] = 1; ++i; }
      ok = ok && w.put(m, p, &err);
    };
    const int32_t mxc = 6, myc = 5, mdc = 36, msc = 12, mcmvar = 60;
    std::vector<int32_t> kgrpnt(static_cast<size_t>(mxc * myc), 1);
    std::vector<float> xc(static_cast<size_t>(mxc * myc)), yc(static_cast<size_t>(mxc * myc));
    int32_t k = 1;
    for (int32_t iy = 0; iy < myc; ++iy)
      for (int32_t ix = 0; ix < mxc; ++ix) {
        const size_t idx = static_cast<size_t>(ix + iy * mxc);
        kgrpnt[idx] = ++k;
        xc[idx] = static_cast<float>(ix) * 200.f;
        yc[idx] = static_cast<float>(iy) * 200.f;
      }
    const int32_t mcgrd = k;
    const float pi = 3.14159265f, fr = 1.1f, ddir = 2.f * pi / static_cast<float>(mdc);
    std::vector<float> spcsig(static_cast<size_t>(msc)), sigpow(static_cast<size_t>(6 * msc));
    for (int32_t is = 0; is < msc; ++is) {
      const float s = 0.25f * std::pow(fr, static_cast<float>(is));
      spcsig[static_cast<size_t>(is)] = s;
      for (int32_t p = 0; p < 6; ++p) sigpow[static_cast<size_t>(p * msc + is)] = std::pow(s, static_cast<float>(p + 1));
    }
    std::vector<float> spcdir(static_cast<size_t>(6 * mdc), 0.f);
    for (int32_t id = 0; id < mdc; ++id) {
      const float th = (static_cast<float>(id) + 0.5f) * ddir;
      const float c = std::cos(th), s = std::sin(th);
      spcdir[static_cast<size_t>(id)] = th;
      spcdir[static_cast<size_t>(mdc + id)] = c;
      spcdir[static_cast<size_t>(2 * mdc + id)] = s;
      spcdir[static_cast<size_t>(3 * mdc + id)] = c * c;
      spcdir[static_cast<size_t>(4 * mdc + id)] = c * s;
      spcdir[static_cast<size_t>(5 * mdc + id)] = s * s;
    }
    const int32_t jdp1 = 2, jdp2 = 5, jdp3 = 7, jbotlv = 8, jubot = 3, jqb = 4, jdhs = 6, jdtm = 20, jhs = 26, jursel = 27, jbiph = 29;
    std::vector<float> compda(static_cast<size_t>(mcgrd * mcmvar), 0.f);
    for (int32_t i = 1; i < mcgrd; ++i) {
      compda[static_cast<size_t>((jdp1 - 1) * mcgrd + i)] = 15.f;
      compda[static_cast<size_t>((jdp2 - 1) * mcgrd + i)] = 15.f;
      compda[static_cast<size_t>((jdp3 - 1) * mcgrd + i)] = 15.f;
      compda[static_cast<size_t>((jbotlv - 1) * mcgrd + i)] = 15.f;
    }
    std::vector<float> ac2(static_cast<size_t>(mcgrd * mdc * msc), 0.f);
    std::vector<float> pn(40, 0.f);
    pn[0] = 0.02f; pn[1] = 0.02f; pn[2] = 0.02f; pn[3] = 98.f; pn[19] = 0.1f; pn[20] = 1.f; pn[27] = 1.f; pn[31] = 1.f;
    std::vector<float> pw(10, 0.f);
    pw[0] = 4.f; pw[3] = 1.f / 3.f; pw[4] = 0.25f; pw[5] = 0.2f; pw[6] = 1.f / 3.f; pw[7] = 0.5f;
    std::vector<float> pbot = {0.f, 0.f, 0.038f}, psurf = {1.f, 0.73f};
    std::vector<float> pwind(40, 0.f);
    pwind[0] = 188.f; pwind[1] = 0.59f; pwind[2] = 0.12f; pwind[3] = 250.f; pwind[4] = 0.0023f; pwind[5] = -0.2233f;
    pwind[8] = 0.5f; pwind[9] = -0.56f; pwind[10] = 0.0035f; pwind[11] = 0.0012f; pwind[12] = 0.0001f;
    std::vector<float> pwcap(15, 0.f);
    pwcap[0] = 5.e-5f; pwcap[11] = 1.75e-3f;
    std::vector<float> pquad = {0.25f, 3.e7f, 5.5f, 0.8333333f, -1.25f};
    std::vector<float> ptriad = {0.1f, 2.2f, 10.f, 0.2f, 0.01f, 0.f, 0.f, -1.f, 0.f, 1.f};
    int32_t sw_ix1[4], sw_ix2[4], sw_iy1[4], sw_iy2[4], sw_ksx[4], sw_ksy[4], sw_iystep[4];
    for (int s = 0; s < 4; ++s) {
      const auto b = swg::sched::serial_sweep_bounds(mxc, myc, false, false, s + 1);
      sw_ix1[s] = b.ix1; sw_ix2[s] = b.ix2; sw_iy1[s] = b.iy1; sw_iy2[s] = b.iy2;
      sw_ksx[s] = b.ksx; sw_ksy[s] = b.ksy; sw_iystep[s] = b.iystep;
    }
    put_i("OPTG", 1); put_i("MXC", mxc); put_i("MYC", myc); put_i("MCGRD", mcgrd);
    put_i("MDC", mdc); put_i("MSC", msc); put_i("MCMVAR", mcmvar);
    put_l("ONED", 0); put_i("KREPTX", 0); put_i("KSPHER", 0); put_l("PARLL", 0); put_i("NPROC", 1);
    put_i("PROPSC", 1); put_i("PROPFL", 0); put_i("NSTATC", nstatc); put_i("ITERMX", 1);
    put_i("ICOND", icond); put_i("IGEN", 3); put_i("IWIND", 5); put_i("IWCAP", 7); put_i("IQUAD", 2);
    put_i("ITRIAD", 5); put_i("IBOT", 1); put_i("ISURF", 1); put_i("ICUR", 0); put_l("LSETUP", lsetup);
    put_i("IDIFFR", 0); put_i("NUMOBS", 0); put_i("IVEG", 0); put_i("IMUD", 0); put_i("IICE", 0);
    put_i("ITURBV", 0); put_i("IBRAG", 0); put_i("IQCM", 0); put_l("LSRFB", 0); put_i("IREFR", 1);
    put_i("ITFRE", 1); put_l("DYNDEP", 0); put_l("ACUPDA", 1); put_l("BRESCL", 1); put_l("LADDS", 0);
    put_l("FULCIR", 1); put_l("CSETUP", 1); put_i("NPTST", 0); put_i("ITEST", 1); put_i("IT", 1);
    put_i("MTC", 1); put_i("OUTREQ.QB", 0); put_i("IBIPH", 1); put_i("ITRACE", 0);
    put_i("JDP1", jdp1); put_i("JDP2", jdp2); put_i("JDP3", jdp3); put_i("JBOTLV", jbotlv);
    put_i("JHS", jhs); put_i("JUBOT", jubot); put_i("JPBOT", 1); put_i("JQB", jqb);
    put_i("JURSEL", jursel); put_i("JBIPH", jbiph); put_i("JDHS", jdhs); put_i("JDTM", jdtm);
    put_i("IDRAG", 1); put_i("IWCCUR", 0); put_l("VARWI", 0); put_l("VARWLV", 0);
    put_i("IFRSRF", 0); put_i("IDISRF", 0); put_l("VARFR", 0); put_i("JWX2", 1); put_i("JWY2", 1); put_i("JAICE2", 1);
    const char* const* tnames = swg::m1pos_target_names();
    for (int i = 0; i < swg::kM1NumTargets; ++i) put_i(tnames[i], 1);
    put_f("DEPMIN", 0.05f); put_f("DDIR", ddir); put_f("FRINTF", std::log(fr)); put_f("GRAV", 9.81f);
    put_f("PI", pi); put_f("RHO", 1025.f); put_f("DNORTH", 90.f); put_f("U10", 12.f); put_f("WDIC", 0.15f);
    put_f("ALPC", 0.f); put_f("FRINTH", std::sqrt(fr) - 1.f / std::sqrt(fr)); put_f("REARTH", 6366197.7f);
    put_f("CDCAP", 99999.f); put_f("XOFFS", 0.f); put_f("YOFFS", 0.f); put_f("WAVAGE", 0.f);
    put_l("TCOLL", 1); put_i("MSC4D", msc * (msc - 1) / 2); put_i("NBSPEC", 0); put_l("BNAUT", 0);
    put_i("NBGRPT", 0);
    put_d("RDTIM", 1.0 / 60.0);
    put_arr("KGRPNT", SWG_CASE, SWG_I32, {mxc, myc}, kgrpnt.data());
    put_arr("XCGRID", SWG_CASE, SWG_F32, {mxc, myc}, xc.data());
    put_arr("YCGRID", SWG_CASE, SWG_F32, {mxc, myc}, yc.data());
    put_arr("SPCSIG", SWG_CASE, SWG_F32, {msc}, spcsig.data());
    put_arr("SPCDIR", SWG_CASE, SWG_F32, {mdc, 6}, spcdir.data());
    put_arr("SIGPOW", SWG_CASE, SWG_F32, {msc, 6}, sigpow.data());
    put_arr("COMPDA", SWG_STATE, SWG_F32, {mcgrd, mcmvar}, compda.data());
    put_arr("AC2", SWG_STATE, SWG_F32, {mdc, msc, mcgrd}, ac2.data());
    put_arr("PNUMS", SWG_CASE, SWG_F32, {40}, pn.data());
    put_arr("PWTAIL", SWG_CASE, SWG_F32, {10}, pw.data());
    put_arr("PBOT", SWG_CASE, SWG_F32, {3}, pbot.data());
    put_arr("PSURF", SWG_CASE, SWG_F32, {2}, psurf.data());
    put_arr("PWIND", SWG_CASE, SWG_F32, {40}, pwind.data());
    put_arr("PWCAP", SWG_CASE, SWG_F32, {15}, pwcap.data());
    put_arr("PQUAD", SWG_CASE, SWG_F32, {5}, pquad.data());
    put_arr("PTRIAD", SWG_CASE, SWG_F32, {10}, ptriad.data());
    put_i("SWEEP.COUNT", 4);
    put_arr("SWEEP.IX1", SWG_CASE, SWG_I32, {4}, sw_ix1);
    put_arr("SWEEP.IX2", SWG_CASE, SWG_I32, {4}, sw_ix2);
    put_arr("SWEEP.IY1", SWG_CASE, SWG_I32, {4}, sw_iy1);
    put_arr("SWEEP.IY2", SWG_CASE, SWG_I32, {4}, sw_iy2);
    put_arr("SWEEP.KSX", SWG_CASE, SWG_I32, {4}, sw_ksx);
    put_arr("SWEEP.KSY", SWG_CASE, SWG_I32, {4}, sw_ksy);
    put_arr("SWEEP.IYSTEP", SWG_CASE, SWG_I32, {4}, sw_iystep);
    ok = ok && w.finish() && sink.close();
    CHECK(ok);
  };
  write_cap(cap_path, /*nstatc=*/1, /*lsetup=*/0, /*icond=*/0);
  write_cap(ic4_path, /*nstatc=*/0, /*lsetup=*/0, /*icond=*/4);
  write_cap(impl_path, /*nstatc=*/0, /*lsetup=*/1, /*icond=*/0);
  ServeOptions opt;
  opt.backend = "cpu";
  opt.allow_roots = {dir};
  Server srv(opt);
  CHECK(srv.init().empty());
  const bool capped = swg::validated_cap() != swg::FeatureStatus::GpuValidated;
  const char* want_nstat_m1 = capped ? "feature gate" : "stationary capsule";
  const char* want_nstat_p4 = capped ? "feature gate" : "stationary cold-start capsule";
  const char* want_ic4_p4 = capped ? "feature gate" : "ICOND != 4";
  for (const char* admit : {"", "implemented"}) {
    if (*admit) ::setenv("SWG_ADMIT", admit, 1);
    else ::unsetenv("SWG_ADMIT");
    const std::string r1 = srv.handle("{\"op\":\"load_m1pos\",\"name\":\"spb\",\"capsule\":\"" + cap_path + "\"}");
    CHECK(r1.find("\"ok\":false") != std::string::npos);
    CHECK(r1.find(want_nstat_m1) != std::string::npos);
    CHECK(r1.find("\"admission\":\"gpu-validated\"") == std::string::npos);
    const std::string r2 =
        srv.handle("{\"op\":\"load_p4\",\"name\":\"spb_p4\",\"parents\":[\"" + cap_path + "\"],\"nests\":[\"" + cap_path +
                   "\"],\"ngrid\":{\"xpn\":200,\"ypn\":200,\"alpn\":0,\"xlenn\":400,\"ylenn\":400,\"mxn\":2,\"myn\":2}}");
    CHECK(r2.find("\"ok\":false") != std::string::npos);
    CHECK(r2.find(want_nstat_p4) != std::string::npos);
    CHECK(r2.find("\"admission\":\"gpu-validated\"") == std::string::npos);
    const std::string r2b =
        srv.handle("{\"op\":\"load_p4\",\"name\":\"ic4_p4\",\"parents\":[\"" + ic4_path + "\"],\"nests\":[\"" + ic4_path +
                   "\"],\"ngrid\":{\"xpn\":200,\"ypn\":200,\"alpn\":0,\"xlenn\":400,\"ylenn\":400,\"mxn\":2,\"myn\":2}}");
    CHECK(r2b.find("\"ok\":false") != std::string::npos);
    CHECK(r2b.find(want_ic4_p4) != std::string::npos);
    CHECK(r2b.find("\"admission\":\"gpu-validated\"") == std::string::npos);
    const std::string r3 = srv.handle("{\"op\":\"load_m1pos\",\"name\":\"impl\",\"capsule\":\"" + impl_path + "\"}");
    CHECK(r3.find("\"ok\":false") != std::string::npos);
    CHECK(r3.find("feature gate") != std::string::npos);
    CHECK(r3.find("\"admission\":\"gpu-validated\"") == std::string::npos);
    const std::string r4 =
        srv.handle("{\"op\":\"load_p4\",\"name\":\"impl_p4\",\"parents\":[\"" + impl_path + "\"],\"nests\":[\"" + impl_path +
                   "\"],\"ngrid\":{\"xpn\":200,\"ypn\":200,\"alpn\":0,\"xlenn\":400,\"ylenn\":400,\"mxn\":2,\"myn\":2}}");
    CHECK(r4.find("\"ok\":false") != std::string::npos);
    CHECK(r4.find("feature gate") != std::string::npos);
    CHECK(r4.find("\"admission\":\"gpu-validated\"") == std::string::npos);
  }
  ::unsetenv("SWG_ADMIT");
  ::unlink(cap_path.c_str());
  ::unlink(ic4_path.c_str());
  ::unlink(impl_path.c_str());
  CHECK(::rmdir(dir.c_str()) == 0);
}

// ---------------------------------------------------------------- lane stage21-parent-specout:
// Arbitrary-point SPECOUT (parse_points_file, build_plan_points AFREQ/RFREQ, ICUR!=0 fail-closed)
// and stream-ordered CudaExtractor::run_stream / fetch_raw_stream / fetch_head_stream.
static void test_specout_points_and_streams() {
  // parse_points_file positive + fail-closed negative cases (A1: strict 1-pair-per-record subset of SWAN REFIXY)
  {
    std::vector<double> xy;
    std::string err;
    CHECK(parse_points_file("\n-16.75 28.07\n\n-1.6745D+01 2.8045d+01\n", &xy, &err) &&
          err.empty() && xy.size() == 4u && xy[0] == -16.75 && xy[1] == 28.07 && xy[2] == -16.745 &&
          xy[3] == 28.045);
    CHECK(!parse_points_file("", &xy, &err) && xy.empty() && !err.empty());
    CHECK(!parse_points_file("1200 2100 1300 2200\n", &xy, &err) && xy.empty());  // A1: >2 per record
    CHECK(!parse_points_file("$ comment\n-16.75 28.07\n", &xy, &err) && xy.empty());  // A1: REFIXY ERR=20
    CHECK(!parse_points_file("! comment\n-16.75 28.07\n", &xy, &err) && xy.empty());
    CHECK(!parse_points_file("# comment\n-16.75 28.07\n", &xy, &err) && xy.empty());
    CHECK(!parse_points_file("-16.75\n28.07\n", &xy, &err) && xy.empty());
    CHECK(!parse_points_file("-16.75\n", &xy, &err) && xy.empty());
    CHECK(!parse_points_file("-16.75 28.07 -16.74\n", &xy, &err) && xy.empty());
    CHECK(!parse_points_file("nan 28.07\n", &xy, &err) && xy.empty());
    CHECK(!parse_points_file("-16.75 inf\n", &xy, &err) && xy.empty());
    CHECK(!parse_points_file("1e400 28.07\n", &xy, &err) && xy.empty());
    CHECK(!parse_points_file("0x1.0p0 28.07\n", &xy, &err) && xy.empty());
    CHECK(!parse_points_file("1.0 2.0", nullptr, &err));
  }
  // build_plan_points + AFREQ/RFREQ + dry/land/ZERO/out-of-grid + ICUR!=0 fail-closed
  {
    Synth s = synth(17);
    s.dep2[static_cast<size_t>(kg(s.g, 4, 2) - 1)] = 0.05f;  // dry corner (DEP <= DEPMIN)
    const int64_t nbin = int64_t(s.g.mdc) * s.g.msc;
    for (int64_t b = 0; b < nbin; ++b) s.ac2[static_cast<size_t>(int64_t(kg(s.g, 6, 4) - 1) * nbin + b)] = 0.0f;
    const std::vector<double> xy = {
        0.0, 0.0,       // (1,1) land -> NODATA
        2.0, 2.0,       // wet interior -> FACTOR
        0.3, 0.5,       // nearshore next to land (1,1) -> partial weight sumww < 1 -> FACTOR
        3.0, 1.0,       // (4,2) shallow dry -> NODATA
        5.0, 3.0,       // (6,4) wet zero energy -> ZERO
        -3.0, 2.0,      // out-of-grid negative -> NODATA
        10000.0, 2.0,   // far out-of-grid positive -> NODATA (no int32 overflow)
    };
    NestPlan p_abs, p_rel;
    CHECK(build_plan_points(s.g, xy, kAFreq, &p_abs).empty());
    CHECK(build_plan_points(s.g, xy, kRFreq, &p_rel).empty());
    CHECK(p_abs.mip == 7 && p_abs.header.freq_kind == kAFreq && p_rel.header.freq_kind == kRFreq);
    ExtractRaw raw;
    extract_cpu(p_abs, s.ac2.data(), s.dep2.data(), &raw);
    CHECK(raw.nonfinite == 0);
    CHECK(raw.status[0] == kNoData && raw.status[1] == kFactor && raw.status[2] == kFactor &&
          raw.status[3] == kNoData && raw.status[4] == kZero && raw.status[5] == kNoData && raw.status[6] == kNoData);
    NestBnd b_abs;
    std::string txt;
    CHECK(finalize(p_abs, raw, &b_abs).empty() && write_ascii(b_abs, &txt).empty());
    CHECK(txt.find("AFREQ") != std::string::npos && txt.find("ZERO\n") != std::string::npos &&
          txt.find("NODATA\n") != std::string::npos);

    // Fail-closed: ICUR != 0 refused for ABS, allowed for REL; A2 attestation flags; A3 I6 limit; invalid xy refused
    ParentGrid gc = s.g;
    gc.icur = 1;
    NestPlan bad;
    CHECK(!build_plan_points(gc, xy, kAFreq, &bad).empty());
    CHECK(build_plan_points(gc, xy, kRFreq, &bad).empty());
    gc = s.g; gc.have_inrhog = false; CHECK(!build_plan_points(gc, xy, kAFreq, &bad).empty());
    gc = s.g; gc.have_dec_spec = false; CHECK(!build_plan_points(gc, xy, kAFreq, &bad).empty());
    gc = s.g; gc.have_ovexcv = false; CHECK(!build_plan_points(gc, xy, kAFreq, &bad).empty());
    gc = s.g; gc.have_xoffs = false; CHECK(!build_plan_points(gc, xy, kAFreq, &bad).empty());
    gc = s.g; gc.have_bnaut = false; CHECK(!build_plan_points(gc, xy, kAFreq, &bad).empty());
    gc = s.g; gc.inrhog = 1; CHECK(!build_plan_points(gc, xy, kAFreq, &bad).empty());
    gc = s.g; gc.dec_spec = 5; CHECK(!build_plan_points(gc, xy, kAFreq, &bad).empty());
    CHECK(!build_plan_points(s.g, {}, kAFreq, &bad).empty());
    CHECK(!build_plan_points(s.g, {1.0}, kAFreq, &bad).empty());
    CHECK(!build_plan_points(s.g, {std::nan(""), 1.0}, kAFreq, &bad).empty());
    {  // A3: 1,000,000 locations overflows SWAN I6 -> refused
      std::vector<double> xy_1m(static_cast<size_t>(kMaxAsciiLoc + 1) * 2u, 2.0);
      CHECK(!build_plan_points(s.g, xy_1m, kAFreq, &bad).empty());
      NestGridSpec ns_1m{1.0, 1.0, 0.0f, 1.0f, 1.0f, 250000, 250000};
      CHECK(!build_plan(s.g, ns_1m, &bad).empty());
    }

    // Stream-ordered CudaExtractor on a cudaStreamNonBlocking stream vs extract_cpu
    std::string why;
    if (CudaExtractor::available(&why)) {
      void *stream = nullptr, *da = nullptr, *dd = nullptr;
      CudaExtractor cx;
      ExtractRaw rg;
      std::vector<int32_t> hst;
      std::vector<float> hfac;
      int64_t hnf = -1;
      const bool ok = dev_stream_create(&stream).empty() && stream != nullptr && cx.prepare(p_abs).empty() &&
                      dev_alloc(&da, s.ac2.size() * 4).empty() && dev_alloc(&dd, s.dep2.size() * 4).empty() &&
                      dev_upload(da, s.ac2.data(), s.ac2.size() * 4).empty() &&
                      dev_upload(dd, s.dep2.data(), s.dep2.size() * 4).empty() && dev_sync().empty() &&
                      cx.run_stream(static_cast<const float*>(da), static_cast<const float*>(dd), stream).empty() &&
                      cx.fetch_raw_stream(&rg, stream).empty() &&
                      cx.fetch_head_stream(&hst, &hfac, &hnf, stream).empty();
      CHECK(ok);
      CHECK(rg.status == raw.status && rg.nonfinite == raw.nonfinite);
      CHECK(std::memcmp(rg.facout.data(), raw.facout.data(), raw.facout.size() * 4) == 0);
      CHECK(std::memcmp(rg.values.data(), raw.values.data(), raw.values.size() * 4) == 0);
      CHECK(hst == rg.status && hnf == rg.nonfinite &&
            std::memcmp(hfac.data(), rg.facout.data(), rg.facout.size() * 4) == 0);
      dev_free(da);
      dev_free(dd);
      CHECK(dev_stream_destroy(stream).empty());
    }
  }
  // A2: parent_from_capsule_bytes attestation of INRHOG, DEC_SPEC, OVEXCV1/2/4/22, BNAUT, XOFFS/YOFFS
  {
    auto make_cap = [&](bool put_inrhog, int32_t inrhog_v, bool put_dec, int32_t dec_v, bool put_ov, float ov4,
                        float ov22, bool put_bnaut, bool put_offs) -> std::vector<uint8_t> {
      char tmpl[] = "/dev/shm/swg-spec-cap-XXXXXX";
      const char* base = ::mkdtemp(tmpl);
      CHECK(base != nullptr);
      const std::string p = std::string(base) + "/c.swgc";
      {
        swg::FileSink sink(p);
        swg::CapsuleWriter w(sink);
        std::string err;
        bool ok = sink.ok() && w.begin();
        auto pi = [&](const char* k, int32_t v) {
          swg::EntryMeta m; m.name = k; m.klass = SWG_CASE; m.dtype = SWG_I32;
          ok = ok && w.put(m, &v, &err);
        };
        auto pl = [&](const char* k, int32_t v) {
          swg::EntryMeta m; m.name = k; m.klass = SWG_CASE; m.dtype = SWG_LOGICAL;
          ok = ok && w.put(m, &v, &err);
        };
        auto pf = [&](const char* k, float v) {
          swg::EntryMeta m; m.name = k; m.klass = SWG_CASE; m.dtype = SWG_F32;
          ok = ok && w.put(m, &v, &err);
        };
        auto pa = [&](const char* k, int32_t cls, int32_t dt, std::initializer_list<int64_t> sh, const void* ptr) {
          swg::EntryMeta m; m.name = k; m.klass = cls; m.dtype = dt; m.rank = static_cast<int32_t>(sh.size());
          size_t i = 0; for (int64_t d : sh) { m.shape[i] = d; m.lbound[i] = 1; ++i; }
          ok = ok && w.put(m, ptr, &err);
        };
        Synth s = synth(9);
        const int32_t mcmvar = 4, jdp2 = 2;
        std::vector<float> xc(static_cast<size_t>(s.g.mxc * s.g.myc), 0.f), yc(xc.size(), 0.f);
        std::vector<float> spcdir(static_cast<size_t>(s.g.mdc * 6), 0.f);
        for (int32_t i = 0; i < s.g.mdc; ++i) spcdir[static_cast<size_t>(i)] = s.g.spcdir1[static_cast<size_t>(i)];
        std::vector<float> compda(static_cast<size_t>(s.g.mcgrd * mcmvar), 10.f);
        pi("MXC", s.g.mxc); pi("MYC", s.g.myc); pi("MCGRD", s.g.mcgrd); pi("MDC", s.g.mdc); pi("MSC", s.g.msc);
        pi("MXF", 1); pi("MYF", 1); pi("KREPTX", 0); pi("OPTG", 1); pi("KSPHER", 0); pi("NUMOBS", 0);
        pi("NSTATM", 0); pi("ICUR", 0); pi("JDP2", jdp2); pi("MCMVAR", mcmvar);
        pl("ONED", 0);
        if (put_inrhog) pi("INRHOG", inrhog_v);
        if (put_dec) pi("DEC_SPEC", dec_v);
        if (put_bnaut) pl("BNAUT", 0);
        if (put_offs) { pl("LXOFFS", 1); pf("XOFFS", 10.f); pf("YOFFS", 20.f); }
        if (put_ov) { pf("OVEXCV1", -1.e10f); pf("OVEXCV2", -1.e10f); pf("OVEXCV4", ov4); pf("OVEXCV22", ov22); }
        pf("DX", s.g.dx); pf("DY", s.g.dy); pf("XPC", 0.f); pf("YPC", 0.f); pf("ALPC", 0.f);
        pf("PI", s.g.pi); pf("DNORTH", 90.f); pf("DEPMIN", 0.05f); pf("RHO", 1025.f); pf("GRAV", 9.81f);
        pa("KGRPNT", SWG_CASE, SWG_I32, {s.g.mxc, s.g.myc}, s.g.kgrpnt.data());
        pa("SPCSIG", SWG_CASE, SWG_F32, {s.g.msc}, s.g.spcsig.data());
        pa("SPCDIR", SWG_CASE, SWG_F32, {s.g.mdc, 6}, spcdir.data());
        pa("XCGRID", SWG_CASE, SWG_F32, {s.g.mxc, s.g.myc}, xc.data());
        pa("YCGRID", SWG_CASE, SWG_F32, {s.g.mxc, s.g.myc}, yc.data());
        pa("COMPDA", SWG_STATE, SWG_F32, {s.g.mcgrd, mcmvar}, compda.data());
        ok = ok && w.finish() && sink.close();
        CHECK(ok);
      }
      std::vector<uint8_t> out;
      std::FILE* f = std::fopen(p.c_str(), "rb");
      uint8_t buf[4096];
      size_t n;
      while (f && (n = std::fread(buf, 1, sizeof buf, f)) > 0) out.insert(out.end(), buf, buf + n);
      if (f) std::fclose(f);
      ::unlink(p.c_str());
      ::rmdir(base);
      return out;
    };
    const std::vector<double> pt = {12.0, 22.0};
    ParentGrid g;
    std::vector<float> dep2;
    NestPlan plan;
    // Complete valid capsule with custom OVEXCV4=-55, OVEXCV22=-88 -> accepted & propagated
    CHECK(parent_from_capsule_bytes(make_cap(true, 0, true, 4, true, -55.f, -88.f, true, true), "ok", &g, &dep2).empty());
    CHECK(g.have_inrhog && g.have_dec_spec && g.have_ovexcv && g.have_bnaut && g.have_xoffs && g.have_yoffs);
    CHECK(g.ovexcv4 == -55.f && g.ovexcv22 == -88.f && g.xoffs == 10.f && g.yoffs == 20.f && g.bnaut == 0);
    CHECK(build_plan_points(g, pt, kAFreq, &plan).empty() && plan.sc.ovexcv4 == -55.f && plan.header.exc_value == -88.f);
    // SET INRHOG 1 capsule -> refused by BOTH build_plan_points and build_plan
    CHECK(parent_from_capsule_bytes(make_cap(true, 1, true, 4, true, -99.f, -99.f, true, true), "inrhog1", &g, &dep2).empty());
    CHECK(!build_plan_points(g, pt, kAFreq, &plan).empty());
    NestGridSpec ns{11.0, 21.0, 0.f, 2.f, 2.f, 2, 2};
    CHECK(!build_plan(g, ns, &plan).empty());
    // DEC_SPEC=5 capsule -> refused
    CHECK(parent_from_capsule_bytes(make_cap(true, 0, true, 5, true, -99.f, -99.f, true, true), "dec5", &g, &dep2).empty());
    CHECK(!build_plan_points(g, pt, kAFreq, &plan).empty());
    // Missing INRHOG / DEC_SPEC / OVEXCV / BNAUT / XOFFS -> refused by build_plan_points
    CHECK(parent_from_capsule_bytes(make_cap(false, 0, true, 4, true, -99.f, -99.f, true, true), "no_inrhog", &g, &dep2).empty());
    CHECK(!g.have_inrhog && !build_plan_points(g, pt, kAFreq, &plan).empty());
    CHECK(parent_from_capsule_bytes(make_cap(true, 0, false, 4, true, -99.f, -99.f, true, true), "no_dec", &g, &dep2).empty());
    CHECK(!g.have_dec_spec && !build_plan_points(g, pt, kAFreq, &plan).empty());
    CHECK(parent_from_capsule_bytes(make_cap(true, 0, true, 4, false, -99.f, -99.f, true, true), "no_ov", &g, &dep2).empty());
    CHECK(!g.have_ovexcv && !build_plan_points(g, pt, kAFreq, &plan).empty());
    CHECK(parent_from_capsule_bytes(make_cap(true, 0, true, 4, true, -99.f, -99.f, false, true), "no_bnaut", &g, &dep2).empty());
    CHECK(!g.have_bnaut && !build_plan_points(g, pt, kAFreq, &plan).empty());
    CHECK(parent_from_capsule_bytes(make_cap(true, 0, true, 4, true, -99.f, -99.f, true, false), "no_offs", &g, &dep2).empty());
    CHECK(!g.have_xoffs && !build_plan_points(g, pt, kAFreq, &plan).empty());
  }
}

int main() {
  test_formats();
  test_branches();
  test_cuda();
  test_json();
  test_binary();
  test_ascii();
  test_hotfile_binding();
  test_confined_fs();
  test_serve_spb_release_refusal();
  test_specout_points_and_streams();
  std::printf("test_nest_unit: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
