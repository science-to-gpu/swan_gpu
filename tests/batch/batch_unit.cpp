// batch_unit -- unit tests of the inverse-batch engine (lane m2-inverse-engine).
//
//   batch_unit [--cpu-only] [--capsule <base.swgc>] [--json <out.json>]
//
// Without a capsule (ctest): ABI negatives that need no deck, sinhf spot values.
// With a capsule (scripts/gate_m2_inverse.sh, m1b_surf base deck):
//   U1  engine create self-check (backend tables == host builders bitwise) on cpu (+ cuda)
//   U2  update of a second group with the base BOTLEV: tables equal group 0 bitwise; perturbed BOTLEV: cuda == cpu
//       tables bitwise (DEP2, KWAVE, CGO, SINH2, SBOT, task state of 4 sweeps)
//   U3  refusals publish nothing: non-finite BOTLEV, all-dry BOTLEV, a dry boundary row; the group keeps its tables
//   U4  batch independence: two slots of one group solved together == one slot solved alone (bitwise AC2)
//   U5  cuda solve == cpu solve (bitwise AC2) for a G = 2 batch with different groups
//   U6  C ABI negatives with a handle: state errors, ranges, duplicates, boundary coordinates, closed handle
//   U7  canAIry_waves (e) fail-closed admission: copies of the base capsule with exactly one scalar changed (ALPC 10,
//       NUMOBS 1, LSETUP 1, ICUR 1, OPTG 3, VARWLV true, ICOND 4) are refused at create (E_UNSUPPORTED, no handle,
//       reason names the option) on cpu (+ cuda); an unchanged copy written by the same writer is accepted (control)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "batch/batch_bathy.h"
#include "batch/batch_capi.h"
#include "batch/batch_engine.h"
#include "capsule/capsule.h"

#ifdef SWG_BATCH_SINH_DEVICE
bool batch_sinh_device(uint32_t u0, uint32_t n, float* dev, float* out, std::string* err);
bool batch_sinh_alloc(float** dev, size_t n, std::string* err);
void batch_sinh_free(float* dev);
#endif

namespace {

int g_fail = 0, g_pass = 0;
std::string g_log;

void check(bool ok, const std::string& what) {
  if (ok) ++g_pass;
  else {
    ++g_fail;
    std::fprintf(stderr, "[batch_unit] FAIL %s\n", what.c_str());
  }
  std::string q;
  for (char ch : what) q += (ch == '"' || ch == '\\') ? '\'' : (static_cast<unsigned char>(ch) < 0x20 ? ' ' : ch);
  g_log += std::string(g_log.empty() ? "" : ",") + "{\"check\":\"" + q + "\",\"pass\":" + (ok ? "true" : "false") + "}";
}

template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

bool same_tables(swg::batch::Engine& a, int32_t ga, swg::batch::Engine& b, int32_t gb, std::string* what) {
  std::vector<swg::real> d1, k1, c1, s1, d2, k2, c2, s2;
  std::vector<swg::SbotEntry> b1, b2;
  std::vector<swg::TTaskState> t1[4], t2[4];
  std::string err;
  if (!a.download_tables(ga, &d1, &k1, &c1, &s1, &b1, t1, &err) || !b.download_tables(gb, &d2, &k2, &c2, &s2, &b2, t2, &err)) {
    *what = err;
    return false;
  }
  if (!same(d1, d2)) *what = "DEP2";
  else if (!same(k1, k2)) *what = "KWAVE";
  else if (!same(c1, c2)) *what = "CGO";
  else if (!same(s1, s2)) *what = "SINH2";
  else if (b1.size() != b2.size() || (!b1.empty() && std::memcmp(b1.data(), b2.data(), b1.size() * sizeof(swg::SbotEntry)) != 0)) *what = "SBOT";
  else {
    for (int s = 0; s < 4; ++s)
      for (size_t i = 0; i < t1[s].size() || i < t2[s].size(); ++i) {
        if (i >= t1[s].size() || i >= t2[s].size()) {
          *what = "task count";
          return false;
        }
        const swg::TTaskState &x = t1[s][i], &y = t2[s][i];
        if (x.flags != y.flags || x.idcmin != y.idcmin || x.idcmax != y.idcmax || x.sector_mask_lo != y.sector_mask_lo || x.sector_mask_hi != y.sector_mask_hi) {
          *what = "task state sweep " + std::to_string(s + 1) + " task " + std::to_string(i);
          return false;
        }
      }
    return true;
  }
  return false;
}

// a perturbed BOTLEV (node layout): a shoal on the bar raised by 1.25 m and a trough deepened, exact float ops
std::vector<float> perturbed(const swg::batch::Engine& e, float lift) {
  const swg::TInput& t = e.input().t;
  const swg::batch::BPlan& p = e.plan();
  std::vector<float> bot(static_cast<size_t>(t.mxc) * static_cast<size_t>(t.myc), 0.f);
  for (int32_t k = 1; k < t.mcgrd; ++k) {
    const int32_t n = p.knode[static_cast<size_t>(k)];
    const float d2 = t.col(t.jdp2)[k];  // = BOTLEV (WLEV 0 in the m1b decks)
    const int32_t ix = n % t.mxc, iy = n / t.mxc;
    float b = d2;
    if (ix >= 30 && ix <= 40 && iy >= 8 && iy <= 22) b = d2 - lift;
    if (ix >= 20 && ix <= 25) b = d2 + 0.5f;
    bot[static_cast<size_t>(n)] = b;
  }
  return bot;
}

}  // namespace

// U7: copy of a capsule with one 4-byte scalar replaced (name empty: unchanged copy)
static bool patch_capsule(const std::string& in, const std::string& out, const std::string& name, uint32_t bits, std::string* err) {
  swg::Capsule c;
  if (!c.load(in, err)) return false;
  swg::FileSink sink(out);
  if (!sink.ok()) { *err = "cannot write " + out; return false; }
  swg::CapsuleWriter w(sink);
  if (!w.begin()) { *err = "writer begin"; return false; }
  bool found = name.empty();
  for (const auto& e : c.entries()) {
    std::vector<uint8_t> buf(e.data, e.data + e.bytes);
    if (!name.empty() && e.meta.name == name) {
      if (e.count != 1 || e.bytes != 4) { *err = name + " is not a 4-byte scalar"; return false; }
      for (int i = 0; i < 4; ++i) buf[static_cast<size_t>(i)] = static_cast<uint8_t>(bits >> (8 * i));
      found = true;
    }
    if (!w.put(e.meta, buf.data(), err)) return false;
  }
  if (!found) { *err = "no entry " + name; return false; }
  return w.finish() && sink.close();
}

int main(int argc, char** argv) {
  bool cpu_only = false, sinh_device = false;
  std::string capsule, json;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--cpu-only") cpu_only = true;
    else if (a == "--sinh-device") sinh_device = true;
    else if (a == "--capsule" && i + 1 < argc) capsule = argv[++i];
    else if (a == "--json" && i + 1 < argc) json = argv[++i];
    else {
      std::fprintf(stderr, "usage: batch_unit [--cpu-only] [--sinh-device] [--capsule p] [--json out]\n");
      return 2;
    }
  }
  if (sinh_device) {
    // U0: device bathy_sinhf == host bathy_sinhf (== glibc sinhf, sinhf_exhaustive) on every float of
    // [-kSinhDomain, kSinhDomain], bit for bit
#ifdef SWG_BATCH_SINH_DEVICE
    const float dom = swg::batch::kSinhDomain;
    uint32_t hi;
    std::memcpy(&hi, &dom, 4);
    const uint32_t chunk = 1u << 26;
    std::vector<float> out(chunk);
    float* dev = nullptr;
    std::string err;
    uint64_t n = 0, bad = 0;
    bool ok = batch_sinh_alloc(&dev, chunk, &err);
    for (uint32_t sign : {0u, 0x80000000u}) {
      for (uint64_t u0 = 0; ok && u0 <= hi; u0 += chunk) {
        const uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(chunk, static_cast<uint64_t>(hi) + 1 - u0));
        ok = batch_sinh_device(sign | static_cast<uint32_t>(u0), cnt, dev, out.data(), &err);
        for (uint32_t i = 0; ok && i < cnt; ++i) {
          const uint32_t u = sign | static_cast<uint32_t>(u0 + i);
          float x;
          std::memcpy(&x, &u, 4);
          const float h = swg::batch::bathy_sinhf(x);
          bad += std::memcmp(&h, &out[i], 4) != 0;
        }
        n += cnt;
      }
    }
    if (dev) batch_sinh_free(dev);
    check(ok && n > 2000000000ull && bad == 0, "U0 device bathy_sinhf == host on " + std::to_string(n) + " floats (" + std::to_string(bad) + " differ) " + err);
#else
    check(false, "U0 --sinh-device needs the cuda build");
#endif
  }
  // ---- ABI negatives without a deck
  {
    SwgBatch* h = reinterpret_cast<SwgBatch*>(0x1);
    check(swg_batch_create(nullptr, "x", &h) == SWG_BATCH_E_ARG && h == nullptr, "create(null config) -> E_ARG, *out = null");
    SwgBatchConfig c;
    swg_batch_default_config(&c);
    c.backend = SWG_BATCH_BACKEND_CPU;
    check(swg_batch_create(&c, nullptr, &h) == SWG_BATCH_E_ARG, "create(null path) -> E_ARG");
    check(swg_batch_create(&c, "x", nullptr) == SWG_BATCH_E_ARG, "create(null out) -> E_ARG");
    c.abi_version = 99;
    check(swg_batch_create(&c, "x", &h) == SWG_BATCH_E_ABI, "create(bad abi) -> E_ABI");
    c.abi_version = SWG_BATCH_ABI_VERSION;
    c.ngroups = 2;
    check(swg_batch_create(&c, "x", &h) == SWG_BATCH_E_ARG, "create(ngroups > capacity) -> E_ARG");
    c.ngroups = 1;
    std::memset(c.executor, 'x', sizeof c.executor);
    check(swg_batch_create(&c, "x", &h) == SWG_BATCH_E_ARG, "create(unterminated executor) -> E_ARG");
    c.executor[0] = 0;
    check(swg_batch_create(&c, "/nonexistent/capsule.swgc", &h) != SWG_BATCH_OK && h == nullptr && std::strlen(swg_batch_last_error(nullptr)) > 0,
          "create(missing capsule) fails with a message");
    check(swg_batch_info(nullptr, nullptr) == SWG_BATCH_E_ARG, "info(null) -> E_ARG");
    check(swg_batch_solve(nullptr, nullptr, 0, nullptr) == SWG_BATCH_E_ARG, "solve(null) -> E_ARG");
    swg_batch_destroy(nullptr);
    check(std::string(swg_batch_status_str(SWG_BATCH_E_REFUSED)).find("refused") != std::string::npos, "status strings");
    for (float x : {1e-30f, 1e-7f, 0.000558942498f, 0.1f, 0.999999f, 1.0f, 2.5f, 9.99f, 17.3f, 29.99f, 30.0f})
      check(swg::batch::bathy_sinhf(x) == std::sinh(x) && swg::batch::bathy_sinhf(-x) == std::sinh(-x), "bathy_sinhf(" + std::to_string(x) + ")");
  }
  if (!capsule.empty()) {
    std::string err;
    const bool cuda = !cpu_only && swg::batch::have_bexec_cuda();
    swg::batch::EngineConfig cc;
    cc.backend = "cpu";
    cc.capacity = 3;
    cc.ngroups = 2;
    swg::batch::Engine ec, eg;
    const bool okc = ec.create(capsule, cc, &err);
    check(okc, "U1 cpu create + self-check: " + err);
    bool okg = false;
    if (cuda) {
      swg::batch::EngineConfig gc = cc;
      gc.backend = "cuda";
      okg = eg.create(capsule, gc, &err);
      check(okg, "U1 cuda create + self-check: " + err);
    }
    if (okc) {
      std::string what;
      check(same_tables(ec, 0, ec, 1, &what), "U2 group 1 (base BOTLEV) == group 0 tables: " + what);
      const std::vector<float> bot = perturbed(ec, 1.25f);
      swg::batch::GroupParams gp = ec.group_params(0);
      gp.psurf2 = 0.6f;
      swg::batch::UpdateReport r;
      check(ec.update_group(1, bot.data(), 0, false, gp, &r, &err) && r.accepted, "U2 cpu update perturbed: " + err + r.why);
      if (okg) {
        swg::batch::UpdateReport rg;
        check(eg.update_group(1, bot.data(), 0, false, gp, &rg, &err) && rg.accepted, "U2 cuda update perturbed: " + err + rg.why);
        check(same_tables(ec, 1, eg, 1, &what), "U2 cuda == cpu tables (perturbed group): " + what);
        check(std::memcmp(r.cnt, rg.cnt, sizeof r.cnt) == 0, "U2 cuda == cpu update counters");
        check(same_tables(ec, 0, eg, 0, &what), "U2 cuda == cpu tables (base group): " + what);
      }
      // U3 refusals: nothing published
      std::vector<float> nanbot = bot;
      nanbot[100] = std::nanf("");
      swg::batch::UpdateReport rr;
      std::vector<swg::real> before, after, k, c, s;
      std::vector<swg::SbotEntry> sb;
      std::vector<swg::TTaskState> ts[4];
      ec.download_tables(1, &before, &k, &c, &s, &sb, ts, &err);
      bool okr = ec.update_group(1, nanbot.data(), 0, false, gp, &rr, &err);
      check(okr && !rr.accepted && rr.why.find("nonfinite") != std::string::npos, "U3 non-finite BOTLEV refused: " + rr.why + err);
      std::vector<float> dry(bot.size(), -5.f);
      okr = ec.update_group(1, dry.data(), 0, false, gp, &rr, &err);
      check(okr && !rr.accepted, "U3 all-dry BOTLEV refused: " + rr.why);
      std::vector<float> bdry = bot;
      for (size_t n = 0; n < bdry.size(); n += static_cast<size_t>(ec.input().t.mxc)) bdry[n] = -1.f;  // the W boundary column dry
      okr = ec.update_group(1, bdry.data(), 0, false, gp, &rr, &err);
      check(okr && !rr.accepted && rr.bnd_dry > 0, "U3 dry boundary row refused: " + rr.why);
      ec.download_tables(1, &after, &k, &c, &s, &sb, ts, &err);
      check(same(before, after), "U3 refused updates published nothing");
      // U4 batch independence
      const int32_t s01[2] = {0, 1}, s2[1] = {2}, g00[3] = {0, 0, 0}, sl3[3] = {0, 1, 2};
      check(ec.assign(sl3, g00, 3, &err), "U4 assign");
      check(ec.init(sl3, 3, swg::batch::kInitCold, nullptr, &err), "U4 init cold");
      swg::batch::Receipt rc[3];
      check(ec.solve(s01, 2, rc, &err), "U4 solve {0,1}: " + err);
      check(ec.solve(s2, 1, rc + 2, &err), "U4 solve {2}: " + err);
      const size_t n = static_cast<size_t>(ec.input().t.mcgrd) * static_cast<size_t>(ec.input().t.nbins());
      std::vector<float> a0(n), a1(n), a2(n);
      ec.download(0, a0.data(), nullptr, &err);
      ec.download(1, a1.data(), nullptr, &err);
      ec.download(2, a2.data(), nullptr, &err);
      check(same(a0, a1) && same(a0, a2) && rc[0].iterations == rc[2].iterations, "U4 batch independence (bitwise AC2, iterations)");
      if (okg) {
        // U5: G = 2 batch, cuda == cpu
        const int32_t g01[3] = {0, 1, 0};
        check(ec.assign(sl3, g01, 3, &err) && eg.assign(sl3, g01, 3, &err), "U5 assign");
        check(ec.init(sl3, 3, swg::batch::kInitCold, nullptr, &err) && eg.init(sl3, 3, swg::batch::kInitCold, nullptr, &err), "U5 init");
        swg::batch::Receipt rg[3];
        check(ec.solve(sl3, 3, rc, &err) && eg.solve(sl3, 3, rg, &err), "U5 solve: " + err);
        bool eq = true;
        for (int32_t sl = 0; sl < 3; ++sl) {
          ec.download(sl, a0.data(), nullptr, &err);
          eg.download(sl, a1.data(), nullptr, &err);
          eq = eq && same(a0, a1) && rc[sl].iterations == rg[sl].iterations;
        }
        check(eq, "U5 cuda == cpu AC2 bitwise (G = 2, B = 3)");
        std::vector<swg::real> s0(a0.size()), s1(a0.size());
        ec.download(0, s0.data(), nullptr, &err);
        ec.download(1, s1.data(), nullptr, &err);
        check(rc[1].iterations != rc[0].iterations || !same(s0, s1), "U5 the perturbed group computes a different state");
      }
    }
    // U6 C ABI with a handle
    {
      SwgBatchConfig c;
      swg_batch_default_config(&c);
      c.backend = SWG_BATCH_BACKEND_CPU;
      c.capacity = 2;
      SwgBatch* h = nullptr;
      check(swg_batch_create(&c, capsule.c_str(), &h) == SWG_BATCH_OK && h, "U6 create");
      if (h) {
        const int32_t s0[1] = {0}, s5[1] = {5}, dup[2] = {0, 0}, g0[1] = {0}, g3[1] = {3};
        SwgBatchReceipt r[2];
        check(swg_batch_solve(h, s0, 1, r) == SWG_BATCH_E_STATE, "U6 solve without init -> E_STATE");
        check(swg_batch_init(h, s0, 1, SWG_BATCH_INIT_WARM, nullptr) == SWG_BATCH_E_STATE, "U6 warm without state -> E_STATE");
        check(swg_batch_init(h, s5, 1, SWG_BATCH_INIT_COLD, nullptr) == SWG_BATCH_E_RANGE, "U6 init slot out of range -> E_RANGE");
        check(swg_batch_init(h, dup, 2, SWG_BATCH_INIT_COLD, nullptr) == SWG_BATCH_E_ARG, "U6 duplicate slots -> E_ARG");
        check(swg_batch_assign(h, s0, g3, 1) == SWG_BATCH_E_RANGE, "U6 assign group out of range -> E_RANGE");
        check(swg_batch_assign(h, s0, g0, 1) == SWG_BATCH_OK, "U6 assign");
        SwgBathyDesc d{};
        d.abi_version = SWG_BATCH_ABI_VERSION;
        d.device_mem = 1;
        check(swg_batch_update_bathymetry(h, 0, &d, nullptr) == SWG_BATCH_E_UNSUPPORTED, "U6 device BOTLEV on cpu -> E_UNSUPPORTED");
        d.device_mem = 0;
        d.layout = 7;
        check(swg_batch_update_bathymetry(h, 0, &d, nullptr) == SWG_BATCH_E_ARG, "U6 bad layout -> E_ARG");
        SwgBatchInfo info;
        check(swg_batch_info(h, &info) == SWG_BATCH_OK && info.nbnd > 0 && info.capacity == 2, "U6 info");
        // boundary set at wrong coordinates
        const size_t nb = static_cast<size_t>(info.mdc) * static_cast<size_t>(info.msc);
        std::vector<float> sp(static_cast<size_t>(info.nbnd) * nb, 0.f), xp(static_cast<size_t>(info.nbnd), -1.f), yp(static_cast<size_t>(info.nbnd), -1.f);
        SwgNestBndDesc bd{SWG_ROI_ABI_VERSION, info.nbnd, info.mdc, info.msc, SWG_ROI_LAYOUT_DIR_FAST, 0, sp.data(), xp.data(), yp.data(), nullptr, nullptr, 0.0};
        check(swg_batch_set_boundary(h, 0, &bd) != SWG_BATCH_OK, "U6 boundary at foreign coordinates refused");
        // U6b (lane m2-inverse-fullphys r2, Sol r1 #1): slot and exact shape are checked BEFORE the descriptor validator
        // reads the deck's spectral axes: oversized MDC / MSC (descriptor arrays sized for the oversized extents, so the
        // only possible out-of-bounds read is of the engine's own shorter axis: ASan / UBSan fail it), slot out of range,
        // NULL arrays -> refused, nothing read
        {
          const int32_t big = 64;
          const size_t nbb = static_cast<size_t>(info.mdc + big) * static_cast<size_t>(info.msc + big);
          std::vector<float> spb(static_cast<size_t>(info.nbnd) * nbb, 0.f), sig(static_cast<size_t>(info.msc + big), 1.f),
              dir(static_cast<size_t>(info.mdc + big), 0.f);
          // the deck's own axes in the first MSC / MDC entries: a validator reached with the oversized extent would compare
          // them equal and read on past the end of the deck's arrays (ASan heap-buffer-overflow in the r1 order)
          {
            std::vector<int32_t> kg(static_cast<size_t>(info.mxc) * static_cast<size_t>(info.myc));
            std::vector<float> dir6(static_cast<size_t>(info.mdc) * 6);  // SPCDIR(MDC,6): column 1 = theta
            SwgRoiSwanParams prm;
            check(swg_batch_grid(h, kg.data(), sig.data(), dir6.data(), &prm) == SWG_BATCH_OK, "U6b deck axes");
            std::copy(dir6.begin(), dir6.begin() + info.mdc, dir.begin());
            for (size_t i = static_cast<size_t>(info.msc); i < sig.size(); ++i) sig[i] = sig[i - 1] * 1.1f;
          }
          SwgNestBndDesc ob = bd;
          ob.spectra = spb.data();
          ob.spcsig = sig.data();
          ob.spcdir = dir.data();
          // status and error text are taken right after each call (argument evaluation order is unspecified)
          auto refused_with = [&](int32_t slot, const SwgNestBndDesc* dd, const char* needle, const std::string& what) {
            const int32_t st = swg_batch_set_boundary(h, slot, dd);
            const std::string why = swg_batch_last_error(h);
            check(st != SWG_BATCH_OK && why.find(needle) != std::string::npos, what + ": " + why);
          };
          ob.mdc = info.mdc + big;
          refused_with(0, &ob, "does not match", "U6b oversized MDC refused before the validator");
          ob.mdc = info.mdc;
          ob.msc = info.msc + big;
          refused_with(0, &ob, "does not match", "U6b oversized MSC refused before the validator");
          ob.msc = info.msc;
          for (int32_t bad_slot : {-1, 2, 5, 1 << 30})
            refused_with(bad_slot, &ob, "slot out of range", "U6b set_boundary slot " + std::to_string(bad_slot) + " out of range refused");
          refused_with(7, nullptr, "slot out of range", "U6b set_boundary(slot out of range, NULL = base rows) refused");
          ob.spectra = nullptr;
          check(swg_batch_set_boundary(h, 0, &ob) != SWG_BATCH_OK, "U6b NULL spectra refused");
        }
        SwgRoiState st;
        check(swg_batch_state(h, &st) == SWG_BATCH_OK && st.ac2 && st.dep2 && st.col_slot_stride >= info.mcgrd, "U6 state views");
        c.mutant = 3;
        SwgBatch* hm = nullptr;
        check(swg_batch_create(&c, capsule.c_str(), &hm) == SWG_BATCH_E_UNSUPPORTED && !hm, "U6 mutant in a release build -> E_UNSUPPORTED");
        swg_batch_destroy(h);
      }
    }
    // U7 canAIry_waves (e): fail-closed admission of the deck options, before any device state exists
    {
      struct Case { const char* entry; uint32_t bits; const char* reason; };
      float ten = 10.f;
      uint32_t ten_bits;
      std::memcpy(&ten_bits, &ten, 4);
      const Case cases[] = {{"", 0u, ""}, {"ALPC", ten_bits, "rotation"}, {"NUMOBS", 1u, "OBSTACLE"}, {"LSETUP", 1u, "SETUP"},
                            {"ICUR", 1u, "currents"}, {"OPTG", 3u, "regular"}, {"VARWLV", 1u, "VARWLV"}, {"ICOND", 4u, "cold start"}};
      const std::string tmp = capsule + ".u7.swgc";
      for (const Case& k : cases) {
        std::string perr;
        const bool okp = patch_capsule(capsule, tmp, k.entry, k.bits, &perr);
        check(okp, std::string("U7 patch ") + (k.entry[0] ? k.entry : "control") + ": " + perr);
        if (!okp) continue;
        for (int be = 0; be < (cuda ? 2 : 1); ++be) {
          SwgBatchConfig c;
          swg_batch_default_config(&c);
          c.backend = be ? SWG_BATCH_BACKEND_CUDA : SWG_BATCH_BACKEND_CPU;
          c.capacity = 1;
          SwgBatch* h = nullptr;
          const int32_t st = swg_batch_create(&c, tmp.c_str(), &h);
          const std::string why = h ? std::string() : std::string(swg_batch_last_error(nullptr));
          const std::string tag = std::string("U7 ") + (be ? "cuda " : "cpu ");
          if (!k.entry[0])
            check(st == SWG_BATCH_OK && h, tag + "unchanged rewritten capsule accepted (control): " + why);
          else
            check(st == SWG_BATCH_E_UNSUPPORTED && !h && why.find("refused") != std::string::npos && why.find(k.reason) != std::string::npos,
                  tag + k.entry + " changed -> refused at create: " + why);
          if (h) swg_batch_destroy(h);
        }
      }
      std::remove(tmp.c_str());
    }
  }
  if (!json.empty()) {
    std::FILE* f = std::fopen(json.c_str(), "w");
    if (f) {
      std::fprintf(f, "{\"pass\":%d,\"fail\":%d,\"checks\":[%s]}\n", g_pass, g_fail, g_log.c_str());
      std::fclose(f);
    }
  }
  std::printf("[batch_unit] %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
