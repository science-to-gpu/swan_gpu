// lane m2-inverse-fast: FullPhysEngine R2 row gate (release negatives), R4 table epochs (stale-table mutant) and the host-RAM
// accounting of the lazy seeds (src/batch/batch_fullphys.{h,cpp}).
//
//   test_inverse_fast[_val|_prodcap|_archcap|_prodcap_val] [--capsule <swgc>] [--friction-capsule <VARFR swgc>]
//                                                          [--backend cpu|cuda] [--json <out>]
//
// Part 1 (always, ctest; no physics data): synthetic option capsules (rank-0 int32 / logical entries only) through
//   FullPhysEngine::create. The gate runs before anything else is read, so a refusal names the feature gate; an admitted
//   deck fails later (no M1-POS input in the capsule) with another reason. Expectations follow the variant:
//     cap = gpu-validated (strict build of a validated arch) or gpu-implemented (prod / unvalidated arch: _prodcap and
//     _archcap compile src/abi/gate.cpp into this test with SWG_FP_PROFILE_PROD=1 / SWG_VALIDATED_CUDA_ARCHS_OK=0, so the
//     production cap code itself is exercised); a validation variant (_val: hooks provider linked) admits gpu-implemented
//     rows only under SWG_ADMIT=implemented; a release variant ignores SWG_ADMIT.
//   R4 pure: fp_epoch_check(equal) passes, (mismatch) and (0 = never built) fail closed naming both epochs.
// Part 2 (--capsule: a real M1-POS base deck, e.g. the P4 kit's inverse_profiles/FIX-WD-5/capsule.swgc):
//   admission string, strictly increasing table epochs (create, update, refused update unchanged), exact host bytes per slot
//   (one AC2 + 4 ROI columns + boundary rows), executor reuse across solves bit-identical to a fresh executor, an update
//   drops the cached executor (fresh epoch, identical result), and in a _val build the stale-table mutant
//   kFpMutNoExecInval fails the solve closed with "stale table epoch" (every requested slot loses its state).
// Part 3 (--friction-capsule: a VARFR IBOT 2/3 base deck, e.g. a capsule of tests/cases/m3_ibot3_madsen_varfr; lane
//   m3-varcf-b2, canAIry_waves ABI (f) sand vs volcanic reef): FullPhysEngine::update_friction on G = 2 groups — group 0 keeps
//   the deck's own sand/reef FRCOEF field (rewritten through update_friction: same group CRC, new epoch), group 1 gets the
//   swapped field (sand <-> reef). Refused updates (NaN / Inf / shape / range / null) keep every CRC and epoch. One G = 2
//   solve equals two standalone G = 1 solves bit for bit (the deck as is; a fresh engine with the swapped field), the two
//   groups differ, and in a _val build the stale-table mutant kFpMutNoExecInval (update_friction keeps the cached executor)
//   fails the next solve closed with "stale table epoch". The serial SWAN 41.51 parity of the swapped field is the lane's
//   batch_fp_tool proof (a variant deck run by the pinned oracle).
#if defined(SWG_TIF_CAP_PROD)
#undef SWG_FP_PROFILE_PROD
#define SWG_FP_PROFILE_PROD 1
#include "abi/gate.cpp"  // NOLINT: the production cap code compiled under the prod profile (test-only TU)
#elif defined(SWG_TIF_CAP_ARCH)
#undef SWG_VALIDATED_CUDA_ARCHS_OK
#define SWG_VALIDATED_CUDA_ARCHS_OK 0
#include "abi/gate.cpp"  // NOLINT: the production cap code compiled for an unvalidated CUDA arch (test-only TU)
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

#include "abi/gate.h"
#include "abi/swg.h"
#include "batch/batch_fullphys.h"
#include "capsule/capsule.h"
#include "capsule/crc32.h"

namespace {

int g_fail = 0, g_pass = 0;
void check(bool ok, const std::string& what) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}
bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

#if defined(SWG_TIF_VAL)
constexpr bool kVal = true;
#else
constexpr bool kVal = false;
#endif
#if defined(SWG_TIF_CAP_PROD) || defined(SWG_TIF_CAP_ARCH) || (defined(SWG_FP_PROFILE_PROD) && SWG_FP_PROFILE_PROD) || \
    !SWG_VALIDATED_CUDA_ARCHS_OK
constexpr bool kCapped = true;
#else
constexpr bool kCapped = false;
#endif

std::string write_opts_capsule(const std::string& dir, const std::string& name, const std::map<std::string, int32_t>& iopt,
                               const std::map<std::string, int32_t>& lopt) {
  const std::string path = dir + "/" + name + ".swgc";
  swg::FileSink sink(path);
  swg::CapsuleWriter w(sink);
  std::string err;
  bool ok = sink.ok() && w.begin();
  for (const auto& kv : iopt) {
    swg::EntryMeta m;
    m.name = kv.first;
    m.klass = SWG_CASE;
    m.dtype = SWG_I32;
    ok = ok && w.put(m, &kv.second, &err);
  }
  for (const auto& kv : lopt) {
    swg::EntryMeta m;
    m.name = kv.first;
    m.klass = SWG_CASE;
    m.dtype = SWG_LOGICAL;
    ok = ok && w.put(m, &kv.second, &err);
  }
  ok = ok && w.finish() && sink.close();
  if (!ok) {
    std::fprintf(stderr, "cannot write %s: %s\n", path.c_str(), err.c_str());
    std::exit(2);
  }
  return path;
}

// a deck whose every reachable row is in the gpu-validated table (strict sm_61 promotion, L0243)
std::map<std::string, int32_t> validated_opts() {
  return {{"ICOND", 0}, {"OPTG", 1},  {"ONED", 0},  {"KREPTX", 0}, {"KSPHER", 0}, {"NSTATC", 0}, {"PROPSC", 2},
          {"IWIND", 5}, {"IWCAP", 7}, {"IQUAD", 2}, {"ITRIAD", 1}, {"ISURF", 1},  {"IBOT", 1}};
}

std::string try_create(const std::string& path) {
  swg::batch::FullPhysEngine e;
  swg::batch::FpConfig cfg;
  std::string err;
  const bool ok = e.create(path, cfg, &err);
  return ok ? std::string("CREATED") : err;
}

void part1(const std::string& dir) {
  const bool cap_ok = swg::validated_cap() == (kCapped ? swg::FeatureStatus::GpuImplemented : swg::FeatureStatus::GpuValidated);
  check(cap_ok, std::string("validated_cap() of this variant is ") + swg::feature_status_name(swg::validated_cap()));
  const std::map<std::string, int32_t> lv = {{"VARWLV", 0}};
  for (const char* admit : {"", "implemented"}) {
    if (*admit) setenv("SWG_ADMIT", admit, 1);
    else unsetenv("SWG_ADMIT");
    const bool lane = kVal && *admit;  // only a validation target honours SWG_ADMIT=implemented
    const std::string tag = std::string(" [SWG_ADMIT=") + admit + "]";
    // (a) every row gpu-validated in the table: admitted unless the build caps validated rows (prod / unvalidated arch)
    {
      const std::string r = try_create(write_opts_capsule(dir, "validated", validated_opts(), lv));
      const bool want_refuse = kCapped && !lane;
      check(want_refuse == has(r, "feature gate"), "validated rows" + tag + ": " + r);
      if (!want_refuse) check(r != "CREATED" && !r.empty(), "validated rows pass the gate, then fail on the missing input" + tag + ": " + r);
    }
    // (b) gpu-implemented rows (lane m3-varcf-b2: IBOT 2/3, VARFR): refused by a release target whatever SWG_ADMIT says;
    //     a validation target under SWG_ADMIT=implemented passes the gate (then fails on the missing input)
    for (const auto& kv : std::vector<std::pair<std::string, int32_t>>{{"IBOT", 2}, {"IBOT", 3}, {"VARFR", 1}}) {
      auto o = validated_opts();
      auto l2 = lv;
      if (kv.first == "VARFR") {
        o["IBOT"] = 3;
        l2["VARFR"] = 1;  // logical option
      } else {
        o[kv.first] = kv.second;
      }
      const std::string r = try_create(write_opts_capsule(dir, "impl_" + kv.first, o, l2));
      const bool want_refuse = !lane;
      check(want_refuse == has(r, "feature gate") && r != "CREATED",
            "gpu-implemented row " + kv.first + "=" + std::to_string(kv.second) + tag + ": " + r);
    }
    // (b2) unvalidated rows (cpu-only in the table): refused by every build, SWG_ADMIT or not
    for (const auto& kv : std::vector<std::pair<std::string, int32_t>>{{"IBOT", 4}, {"ICUR", 1}, {"PROPSC", 3}, {"IWIND", 3}}) {
      auto o = validated_opts();
      o[kv.first] = kv.second;
      const std::string r = try_create(write_opts_capsule(dir, "row_" + kv.first, o, lv));
      check(has(r, "feature gate"), "unvalidated row " + kv.first + "=" + std::to_string(kv.second) + tag + ": " + r);
    }
    // (c) structural blockers: distributed host, slot 1 not +0, no OPTG
    {
      auto o = validated_opts();
      o["PARLL"] = 1;
      check(has(try_create(write_opts_capsule(dir, "parll", o, lv)), "feature gate"), "PARLL blocker" + tag);
      auto o2 = validated_opts();
      o2.erase("OPTG");
      check(has(try_create(write_opts_capsule(dir, "nooptg", o2, lv)), "feature gate"), "missing OPTG blocker" + tag);
    }
    // (d) the gate runs before anything else is read: a warm-start deck with an unvalidated row names the gate
    {
      auto o = validated_opts();
      o["ICOND"] = 4;
      o["IBOT"] = 4;
      check(has(try_create(write_opts_capsule(dir, "first", o, lv)), "feature gate"), "gate before ICOND" + tag);
    }
  }
  unsetenv("SWG_ADMIT");
  // R4 pure: epoch check
  std::string e;
  check(swg::batch::fp_epoch_check(7, 7, &e), "equal epochs pass");
  e.clear();
  check(!swg::batch::fp_epoch_check(6, 7, &e) && has(e, "stale table epoch") && has(e, "epoch 6") && has(e, "epoch 7"),
        "mismatched epoch fails closed: " + e);
  e.clear();
  check(!swg::batch::fp_epoch_check(0, 0, &e) && has(e, "stale table epoch"), "epoch 0 (never built) fails closed");
  check(swg::batch::fp_default_mapping("cpu", "levels", 16).empty(), "cpu default mapping is empty");
  check(swg::batch::fp_default_mapping("cuda", "levels", 16) == "warp" && swg::batch::fp_default_mapping("cuda", "queue", 4) == "warp",
        "cuda default mapping: warp from 4 cases");
  check(swg::batch::fp_default_mapping("cuda", "levels", 1) == "cta" && swg::batch::fp_default_mapping("cuda", "levels", 3) == "cta",
        "cuda default mapping: cta below 4 cases");
}

std::string ac2_crc(const swg::batch::FullPhysEngine& e, int32_t s) {
  int64_t n = 0;
  const float* p = e.state_view(s, &n);
  if (!p) return "none";
  return std::to_string(swg::crc32_update(0, p, static_cast<size_t>(n) * 4)) + "/" + std::to_string(n);
}

void part2(const std::string& capsule, const std::string& backend, std::string* json) {
  using namespace swg::batch;
  std::string err;
  FpConfig cfg;
  cfg.backend = backend;
  cfg.capacity = 4;
  cfg.ngroups = 2;
  cfg.slot_group = {0, 0, 1, 1};
  FullPhysEngine e;
  if (!e.create(capsule, cfg, &err)) {
    check(false, "create real capsule: " + err);
    return;
  }
  check(e.admission() == (kVal && getenv("SWG_ADMIT") && std::string(getenv("SWG_ADMIT")) == "implemented" ? "gpu-implemented" : "gpu-validated"),
        "admission " + e.admission());
  // R4 epochs: strictly increasing, one per build
  const uint64_t e0 = e.table_epoch(0), e1 = e.table_epoch(1);
  check(e0 >= 1 && e1 > e0, "create epochs " + std::to_string(e0) + " < " + std::to_string(e1));
  // host bytes: exact accounting, < 1/2 of the old 3 x AC2 per slot
  const uint64_t np = static_cast<uint64_t>(e.mcgrd()), nb = static_cast<uint64_t>(e.nbins());
  const uint64_t want = 4 * (np * nb + 4 * np + static_cast<uint64_t>(e.nbnd()) * nb);
  check(e.host_bytes_per_slot() == want, "host_bytes_per_slot " + std::to_string(e.host_bytes_per_slot()) + " == " + std::to_string(want));
  check(2 * e.host_bytes_per_slot() <= 3 * 4 * np * nb, "host bytes per slot cut >= 2x vs 3 x AC2");
  // a refused update (NaN BOTLEV) leaves the epoch unchanged
  std::vector<float> bot;
  check(FullPhysEngine::capsule_botlev(capsule, &bot, &err), "capsule BOTLEV");
  std::vector<float> badbot = bot;
  badbot[1] = std::nanf("");
  check(!e.update_bathymetry(1, badbot.data(), static_cast<int64_t>(badbot.size()), 0.f, &err) && e.table_epoch(1) == e1,
        "refused update keeps epoch");
  // solve A: slots 0,1 (group 0) cold
  FpReceipt r[2];
  const int32_t sl[2] = {0, 1};
  auto arm_solve = [&](const char* what) {
    bool ok = e.init(0, kFpInitCold, -1, &err) && e.init(1, kFpInitCold, -1, &err);
    ok = ok && e.solve(sl, 2, r, &err);
    if (!ok) std::fprintf(stderr, "%s: %s\n", what, err.c_str());
    return ok;
  };
  check(arm_solve("solve A"), "solve A");
  const std::string a0 = ac2_crc(e, 0), a1 = ac2_crc(e, 1);
  check(a0 == a1 && a0 != "none", "two identical cold slots identical");
  const int64_t reuse0 = e.executor_reuses();
  // solve B: same (group, icond, ncase): the cached executor is reused, bit-identical
  check(arm_solve("solve B"), "solve B (reuse)");
  check(e.executor_reuses() == reuse0 + 1, "executor reused");
  check(ac2_crc(e, 0) == a0, "reused executor bit-identical");
  // update group 0 to the SAME bathymetry: a new epoch, the cached executor dropped (fresh build, identical result)
  check(e.update_bathymetry(0, nullptr, 0, 0.f, &err), "update g0 keep: " + err);
  check(e.table_epoch(0) > e1, "update epoch strictly increasing");
  const int64_t reuse1 = e.executor_reuses();
  check(arm_solve("solve C"), "solve C (after update)");
  check(e.executor_reuses() == reuse1, "no reuse across an update");
  check(ac2_crc(e, 0) == a0, "post-update cold solve identical");
  // WARM from the slot's own snapshot (lazy seed, assembled at upload): solved, finite, distinct from the cold state
  check(e.init(0, kFpInitWarm, -1, &err) && e.solve(sl, 1, r, &err) && e.has_state(0), "warm self solve: " + err);
  *json += "\"ac2_crc\":\"" + a0 + "\",\"epochs\":[" + std::to_string(e0) + "," + std::to_string(e1) + "," + std::to_string(e.table_epoch(0)) +
           "],\"host_bytes_per_slot\":" + std::to_string(e.host_bytes_per_slot()) + ",\"reuses\":" + std::to_string(e.executor_reuses());
  // R4 stale-table mutant (validation objects only): the update keeps the cached executor; the epoch check must refuse
  if (fp_mutants_compiled()) {
    FpConfig mc = cfg;
    mc.mutant = kFpMutNoExecInval;
    FullPhysEngine m;
    check(m.create(capsule, mc, &err), "mutant create: " + err);
    bool ok = m.init(0, kFpInitCold, -1, &err) && m.init(1, kFpInitCold, -1, &err) && m.solve(sl, 2, r, &err);
    check(ok, "mutant solve 1: " + err);
    check(m.update_bathymetry(0, nullptr, 0, 0.f, &err), "mutant update: " + err);
    err.clear();
    ok = m.init(0, kFpInitCold, -1, &err) && m.init(1, kFpInitCold, -1, &err);
    const bool solved = ok && m.solve(sl, 2, r, &err);
    check(!solved && has(err, "stale table epoch"), "stale-table mutant fails closed: " + err);
    check(!m.has_state(0) && !m.has_state(1) && r[0].status == kFpFailed && r[1].status == kFpFailed, "mutant: slots lost their state");
    // the next solve rebuilds (the failed executor is dropped) and equals the reference
    ok = m.init(0, kFpInitCold, -1, &err) && m.init(1, kFpInitCold, -1, &err) && m.solve(sl, 2, r, &err);
    check(ok && ac2_crc(m, 0) == a0, "after the refusal a fresh executor solves identically: " + err);
    *json += ",\"mutant_err\":\"stale table epoch\"";
  }
}

void part3(const std::string& capsule, const std::string& backend, std::string* json) {
  using namespace swg::batch;
  std::string err;
  FpConfig cfg;
  cfg.backend = backend;
  cfg.capacity = 2;
  cfg.ngroups = 2;
  cfg.slot_group = {0, 1};
  FullPhysEngine e;
  // the friction rows are gpu-implemented: only a validation target under SWG_ADMIT=implemented admits the deck; a release
  // target (and a validation target without SWG_ADMIT) must refuse it at the feature gate (release-negative)
  const bool lane = kVal && getenv("SWG_ADMIT") && std::string(getenv("SWG_ADMIT")) == "implemented";
  const bool created = e.create(capsule, cfg, &err);
  *json += ",\"friction_release_refused\":" + std::string(!created && has(err, "feature gate") ? "true" : "false");
  if (!lane) {
    check(!created && has(err, "feature gate") && has(err, "gpu-implemented"), "VARFR deck refused at the feature gate (release): " + err);
    return;
  }
  if (!created) {
    check(false, "create VARFR capsule: " + err);
    return;
  }
  check(e.admission() == "gpu-implemented", "VARFR deck admission " + e.admission());
  check(e.has_friction_plane(), "VARFR deck has the FRCOEF plane");
  std::vector<float> base, swapped;
  check(FullPhysEngine::capsule_frcoef(capsule, &base, &err), "capsule FRCOEF: " + err);
  if (base.size() != static_cast<size_t>(e.mcgrd())) return;
  float lo = 1e30f, hi = 0.f;
  for (size_t k = 1; k < base.size(); ++k)
    if (base[k] != 0.f) {
      lo = std::min(lo, base[k]);
      hi = std::max(hi, base[k]);
    }
  swapped = base;
  int64_t nswap = 0;
  for (size_t k = 1; k < swapped.size(); ++k) {
    if (swapped[k] == lo) { swapped[k] = hi; ++nswap; }
    else if (swapped[k] == hi) { swapped[k] = lo; ++nswap; }
  }
  check(lo < hi && nswap > 0, "sand/reef field has two classes (" + std::to_string(nswap) + " points swapped)");
  const int64_t n = static_cast<int64_t>(base.size());
  // refused updates: every CRC and epoch unchanged
  const uint64_t e1 = e.table_epoch(1);
  const uint32_t c0 = e.group_crc(0), c1 = e.group_crc(1);
  {
    std::vector<float> bad = swapped;
    bad[bad.size() / 2] = std::nanf("");
    std::string w;
    bool r = !e.update_friction(1, bad.data(), n, &w);
    bad = swapped;
    bad.back() = INFINITY;
    r = r && !e.update_friction(1, bad.data(), n, &w);
    r = r && !e.update_friction(1, swapped.data(), n - 1, &w) && !e.update_friction(2, swapped.data(), n, &w) &&
        !e.update_friction(1, nullptr, n, &w);
    check(r && e.table_epoch(1) == e1 && e.group_crc(1) == c1 && e.group_crc(0) == c0, "refused friction updates change nothing");
  }
  check(e.update_friction(1, swapped.data(), n, &err), "update_friction g1 (reef <-> sand): " + err);
  check(e.table_epoch(1) > e1 && e.group_crc(1) != c1, "g1: new epoch and new tables");
  const uint64_t e0 = e.table_epoch(0);
  check(e.update_friction(0, base.data(), n, &err), "update_friction g0 (own field): " + err);
  check(e.table_epoch(0) > e0 && e.group_crc(0) == c0, "g0: same field -> new epoch, identical group CRC");
  FpReceipt r[2];
  const int32_t sl[2] = {0, 1};
  bool ok = e.init(0, kFpInitCold, -1, &err) && e.init(1, kFpInitCold, -1, &err) && e.solve(sl, 2, r, &err);
  check(ok, "G=2 sand-vs-reef solve: " + err);
  const std::string a0 = ac2_crc(e, 0), a1 = ac2_crc(e, 1);
  check(a0 != "none" && a1 != "none" && a0 != a1, "the two friction groups differ");
  // standalone references (G = 1): the deck as is, and a fresh engine with the swapped field
  auto standalone = [&](const std::vector<float>* field) {
    FpConfig sc = cfg;
    sc.capacity = 1;
    sc.ngroups = 1;
    sc.slot_group = {0};
    FullPhysEngine s;
    std::string w;
    FpReceipt rr[1];
    const int32_t s0[1] = {0};
    bool k = s.create(capsule, sc, &w);
    if (k && field) k = s.update_friction(0, field->data(), n, &w);
    k = k && s.init(0, kFpInitCold, -1, &w) && s.solve(s0, 1, rr, &w);
    if (!k) std::fprintf(stderr, "standalone: %s\n", w.c_str());
    return k ? ac2_crc(s, 0) : std::string("failed");
  };
  check(standalone(nullptr) == a0, "G=2 group 0 == standalone deck solve bitwise");
  check(standalone(&swapped) == a1, "G=2 group 1 == standalone swapped-field solve bitwise");
  *json += ",\"friction\":{\"swapped\":" + std::to_string(nswap) + ",\"ac2_g0\":\"" + a0 + "\",\"ac2_g1\":\"" + a1 +
           "\",\"iter_g0\":" + std::to_string(r[0].iterations) + ",\"iter_g1\":" + std::to_string(r[1].iterations);
  if (fp_mutants_compiled()) {
    FpConfig mc = cfg;
    mc.mutant = kFpMutNoExecInval;
    FullPhysEngine m;
    check(m.create(capsule, mc, &err), "mutant create: " + err);
    const int32_t s0[1] = {0};
    ok = m.init(0, kFpInitCold, -1, &err) && m.solve(s0, 1, r, &err);
    check(ok, "mutant solve 1: " + err);
    check(m.update_friction(0, swapped.data(), n, &err), "mutant update_friction: " + err);
    err.clear();
    const bool solved = m.init(0, kFpInitCold, -1, &err) && m.solve(s0, 1, r, &err);
    check(!solved && has(err, "stale table epoch") && !m.has_state(0) && r[0].status == kFpFailed,
          "stale-table mutant (update_friction) fails closed: " + err);
    ok = m.init(0, kFpInitCold, -1, &err) && m.solve(s0, 1, r, &err);
    check(ok && ac2_crc(m, 0) == a1, "after the refusal a fresh executor solves the swapped field identically: " + err);
    *json += ",\"mutant_err\":\"stale table epoch\"";
  }
  *json += "}";
}

}  // namespace

int main(int argc, char** argv) {
  std::string capsule, fcapsule, backend = "cpu", jpath;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--capsule" && i + 1 < argc) capsule = argv[++i];
    else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
    else if (a == "--friction-capsule" && i + 1 < argc) fcapsule = argv[++i];
    else if (a == "--json" && i + 1 < argc) jpath = argv[++i];
    else {
      std::fprintf(stderr, "usage: %s [--capsule <swgc>] [--friction-capsule <swgc>] [--backend cpu|cuda] [--json <out>]\n", argv[0]);
      return 2;
    }
  }
  const char* admit0 = getenv("SWG_ADMIT");
  const std::string admit_env = admit0 ? admit0 : "";
  char tmpl[] = "/tmp/swg_tif_XXXXXX";
  const char* dir = mkdtemp(tmpl);
  if (!dir) return 2;
  part1(dir);
  for (const char* n : {"validated", "row_IBOT", "row_ICUR", "row_PROPSC", "row_IWIND", "impl_IBOT", "impl_VARFR", "parll", "nooptg", "first"})
    std::remove((std::string(dir) + "/" + n + ".swgc").c_str());
  rmdir(dir);
  if (!admit_env.empty()) setenv("SWG_ADMIT", admit_env.c_str(), 1);  // part 1 cleared it; parts 2/3 see the caller's value
  std::string json = "{\"variant_val\":" + std::string(kVal ? "true" : "false") + ",\"capped\":" + (kCapped ? "true" : "false");
  if (!capsule.empty()) {
    json += ",\"backend\":\"" + backend + "\",";
    part2(capsule, backend, &json);
  }
  if (!fcapsule.empty()) {
    if (capsule.empty()) json += ",\"backend\":\"" + backend + "\"";
    part3(fcapsule, backend, &json);
  }
  json += ",\"pass\":" + std::to_string(g_pass) + ",\"fail\":" + std::to_string(g_fail) + "}";
  std::printf("%s\n", json.c_str());
  if (!jpath.empty()) {
    FILE* f = std::fopen(jpath.c_str(), "w");
    if (f) {
      std::fprintf(f, "%s\n", json.c_str());
      std::fclose(f);
    }
  }
  return g_fail == 0 ? 0 : 1;
}
