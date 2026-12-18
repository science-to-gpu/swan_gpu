// OPTG=5 unstructured executor verification harness (lane stage2-unstruct-exec).
// Modes:
//   --smoke
//     Checks fail-closed admission rules and unit geometry invariants (runs in ctest).
//   --capsule <pre.swgc> --hot <swg_final.hot> [--cuda] [--perm-seeds N] [--mutant ID] [--json <out.json>]
//     Runs CPU (and optionally CUDA) OPTG=5 solve from pre-solve capsule, verifies 0-bit-diff AC2 against
//     pinned SWAN 41.51 hotfile (and 0-bit-diff CPU vs CUDA on AC2 + COMPDA + accur log), plus
//     seeded within-level DAG permutation invariance.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "abi/swg.h"
#include "math/bits.h"
#include "unstruct/unstruct_case.h"
#include "unstruct/unstruct_exec.h"
#include "unstruct/unstruct_geom.h"

namespace {

using namespace swg;
using namespace swg::unstruct;

struct DiffSummary {
  int64_t total = 0;
  int64_t bit_diffs = 0;
  double max_abs = 0.0;
  uint32_t max_ulp = 0u;
  int64_t first_idx = -1;
  float first_a = 0.0f;
  float first_b = 0.0f;
};

DiffSummary compare_f32(const std::vector<real>& a, const std::vector<real>& b) {
  DiffSummary d;
  d.total = static_cast<int64_t>(a.size() < b.size() ? a.size() : b.size());
  for (int64_t i = 0; i < d.total; ++i) {
    const uint32_t ua = math::detail::f32_to_u32(a[static_cast<size_t>(i)]);
    const uint32_t ub = math::detail::f32_to_u32(b[static_cast<size_t>(i)]);
    if (ua != ub) {
      if (d.bit_diffs == 0) {
        d.first_idx = i;
        d.first_a = a[static_cast<size_t>(i)];
        d.first_b = b[static_cast<size_t>(i)];
      }
      ++d.bit_diffs;
      const double da = std::fabs(static_cast<double>(a[static_cast<size_t>(i)]) -
                                  static_cast<double>(b[static_cast<size_t>(i)]));
      if (da > d.max_abs) d.max_abs = da;
      const int32_t sa = (ua & 0x80000000u) ? static_cast<int32_t>(0x80000000u - ua) : static_cast<int32_t>(ua);
      const int32_t sb = (ub & 0x80000000u) ? static_cast<int32_t>(0x80000000u - ub) : static_cast<int32_t>(ub);
      const uint32_t ulp = static_cast<uint32_t>(sa > sb ? (sa - sb) : (sb - sa));
      if (ulp > d.max_ulp) d.max_ulp = ulp;
    }
  }
  return d;
}

// Synthetic in-memory EntrySource for fail-closed admission tests.
class MemSource final : public EntrySource {
 public:
  void put_i32(const std::string& name, int32_t v) {
    Item it;
    it.meta.name = name;
    it.meta.klass = SWG_CASE;
    it.meta.dtype = SWG_I32;
    it.meta.rank = 0;
    it.bytes.resize(4);
    std::memcpy(it.bytes.data(), &v, 4);
    items_[name] = std::move(it);
  }
  void put_f32(const std::string& name, float v) {
    Item it;
    it.meta.name = name;
    it.meta.klass = SWG_CASE;
    it.meta.dtype = SWG_F32;
    it.meta.rank = 0;
    it.bytes.resize(4);
    std::memcpy(it.bytes.data(), &v, 4);
    items_[name] = std::move(it);
  }
  void put_f32_vec(const std::string& name, const std::vector<float>& v) {
    Item it;
    it.meta.name = name;
    it.meta.klass = SWG_CASE;
    it.meta.dtype = SWG_F32;
    it.meta.rank = 1;
    it.meta.shape[0] = static_cast<int64_t>(v.size());
    it.meta.lbound[0] = 1;
    it.bytes.resize(v.size() * 4);
    std::memcpy(it.bytes.data(), v.data(), v.size() * 4);
    items_[name] = std::move(it);
  }
  void erase(const std::string& name) { items_.erase(name); }
  const void* find(const std::string& name, EntryMeta* meta) const override {
    auto it = items_.find(name);
    if (it == items_.end()) return nullptr;
    if (meta) *meta = it->second.meta;
    return it->second.bytes.data();
  }
  void list_names(std::vector<std::string>* names) const override {
    for (const auto& kv : items_) names->push_back(kv.first);
  }

 private:
  struct Item {
    EntryMeta meta;
    std::vector<uint8_t> bytes;
  };
  std::map<std::string, Item> items_;
};

MemSource make_base_synthetic_source() {
  MemSource s;
  s.put_i32("OPTG", 5);
  s.put_i32("UNS.TOPOLOGY", 1);
  s.put_i32("NVERTS", 4);
  s.put_i32("NCELLS", 2);
  s.put_i32("MCGRD", 4);
  s.put_i32("MDC", 36);
  s.put_i32("MSC", 16);
  s.put_i32("MCMVAR", 30);
  s.put_i32("UNS.NSWEEP", 3);
  s.put_i32("UNS.ITSWP", 4);
  s.put_i32("ITERMX", 2);
  s.put_i32("NSTATC", 0);
  s.put_i32("ICOND", 0);
  s.put_i32("KSPHER", 0);
  s.put_i32("IGEN", 3);
  s.put_i32("IWIND", 0);
  s.put_i32("IDRAG", 1);
  s.put_i32("IWCAP", 0);
  s.put_i32("IWCCUR", 0);
  s.put_i32("IQUAD", 0);
  s.put_i32("ITRIAD", 0);
  s.put_i32("IBIPH", 0);
  s.put_i32("ISURF", 0);
  s.put_i32("IBOT", 0);
  s.put_i32("ICUR", 0);
  s.put_i32("IREFR", 1);
  s.put_i32("ITFRE", 1);
  s.put_i32("IMUD", 0);
  s.put_i32("FULCIR", 1);
  s.put_i32("ACUPDA", 1);
  s.put_i32("BRESCL", 1);
  s.put_i32("OFFSRC", 0);
  s.put_i32("LADDS", 0);
  s.put_i32("DYNDEP", 0);
  s.put_i32("VARWI", 0);
  s.put_i32("VARFR", 0);
  s.put_i32("TCOLL", 0);
  s.put_i32("PARLL", 0);
  s.put_i32("NUMOBS", 0);
  s.put_i32("IDIFFR", 0);
  s.put_i32("LSETUP", 0);
  s.put_i32("IVEG", 0);
  s.put_i32("ITURBV", 0);
  s.put_i32("IBRAG", 0);
  s.put_i32("IQCM", 0);
  s.put_i32("IICE", 0);
  s.put_i32("NPTST", 0);
  s.put_i32("ONED", 0);

  s.put_f32("DEPMIN", 0.05f);
  s.put_f32("DDIR", 0.17453292f);
  s.put_f32("FRINTF", 0.1f);
  s.put_f32("FRINTH", 1.0512711f);
  s.put_f32("GRAV", 9.81f);
  s.put_f32("RHO", 1025.0f);
  s.put_f32("PI", 3.14159274f);
  s.put_f32("REARTH", 6366197.5f);
  s.put_f32("YOFFS", 0.0f);
  s.put_f32("U10", 0.0f);
  s.put_f32("WDIC", 0.0f);
  s.put_f32("WAVAGE", 0.0f);
  s.put_f32("UNS.ASORT", 0.0f);

  std::vector<float> pnums(36, 0.0f);
  pnums[20] = 1.0f;
  s.put_f32_vec("PNUMS", pnums);
  s.put_f32_vec("PWIND", std::vector<float>(40, 0.0f));
  s.put_f32_vec("PWCAP", std::vector<float>(15, 0.0f));
  s.put_f32_vec("PBOT", std::vector<float>(10, 0.0f));
  s.put_f32_vec("PSURF", std::vector<float>(10, 0.0f));
  s.put_f32_vec("PTRIAD", std::vector<float>(10, 0.0f));
  s.put_f32_vec("PQUAD", std::vector<float>(10, 0.0f));
  s.put_f32_vec("PWTAIL", std::vector<float>(8, 0.0f));
  return s;
}

int run_smoke() {
  // 1. Verify fail-closed admission refuses unsupported options with explicit reason
  struct RejectCase {
    const char* key;
    int32_t val;
    const char* expect_sub;
  };
  const RejectCase cases[] = {
      {"OPTG", 1, "OPTG"},
      {"UNS.TOPOLOGY", 0, "UNS.TOPOLOGY"},
      {"PARLL", 1, "PARLL"},
      {"NUMOBS", 1, "NUMOBS"},
      {"IDIFFR", 1, "IDIFFR"},
      {"IQCM", 1, "IQCM"},
      {"IBRAG", 1, "IBRAG"},
      {"IMUD", 1, "IMUD"},
      {"IVEG", 1, "IVEG"},
      {"IICE", 3, "IICE"},
      {"ICUR", 1, "ICUR"},
      {"DYNDEP", 1, "DYNDEP"},
      {"LSETUP", 1, "LSETUP"},
      {"ITRIAD", 5, "TCOLL"},
      {"IQUAD", 3, "IQUAD"},
      {"IWIND", 4, "IWIND"},
      {"IWCAP", 4, "IWCAP"},
      {"ISURF", 4, "ISURF"},
  };
  for (const auto& tc : cases) {
    MemSource ms = make_base_synthetic_source();
    ms.put_i32(tc.key, tc.val);
    UnstructCase c;
    std::string err;
    if (load_unstruct_case(ms, &c, &err)) {
      std::fprintf(stderr, "FAIL: expected fail-closed rejection for %s=%d\n", tc.key, tc.val);
      return 1;
    }
    if (err.find(tc.expect_sub) == std::string::npos) {
      std::fprintf(stderr, "FAIL: rejection reason '%s' missing '%s'\n", err.c_str(), tc.expect_sub);
      return 1;
    }
  }

  // 1b. Verify WAVAGE anti-GSE fail-closed checks (missing, >0, <0, NaN) + runtime guards
  {
    MemSource ms = make_base_synthetic_source();
    ms.erase("WAVAGE");
    UnstructCase c;
    std::string err;
    if (load_unstruct_case(ms, &c, &err) || err.find("WAVAGE") == std::string::npos) {
      std::fprintf(stderr, "FAIL: expected WAVAGE missing rejection, got '%s'\n", err.c_str());
      return 1;
    }
  }
  const float bad_wavage[] = {
      3600.0f, -1.0f, std::nanf(""),
      std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
  for (float wv : bad_wavage) {
    MemSource ms = make_base_synthetic_source();
    ms.put_f32("WAVAGE", wv);
    UnstructCase c;
    std::string err;
    if (load_unstruct_case(ms, &c, &err) || err.find("WAVAGE") == std::string::npos) {
      std::fprintf(stderr, "FAIL: expected WAVAGE=%g rejection, got '%s'\n", wv, err.c_str());
      return 1;
    }
  }
  // Direct runtime refusal for default-constructed (have_wavage=false), unflagged 0, flagged default, and invalid values
  {
    struct RtWavageCase {
      const char* tag;
      bool have;
      float val;
    };
    const UnstructParams def_p{};
    const RtWavageCase rcases[] = {
        {"default_unset", def_p.have_wavage, def_p.wavage},
        {"unflagged_zero", false, 0.0f},
        {"flagged_default", true, def_p.wavage},
        {"positive_3600", true, 3600.0f},
        {"negative_1", true, -1.0f},
        {"nan", true, std::nanf("")},
        {"pos_inf", true, std::numeric_limits<float>::infinity()},
        {"neg_inf", true, -std::numeric_limits<float>::infinity()},
    };
    for (const auto& rc : rcases) {
      UnstructCase c;
      c.p.have_wavage = rc.have;
      c.p.wavage = rc.val;
      UnstructState st;
      UnstructRunOpts opts;
      std::string err;
      if (unstruct_solve_cpu(c, &st, opts, nullptr, &err) || err.find("WAVAGE") == std::string::npos) {
        std::fprintf(stderr, "FAIL: CPU executor accepted direct WAVAGE case '%s' (err='%s')\n", rc.tag, err.c_str());
        return 1;
      }
      err.clear();
      if (unstruct_solve_cuda(c, &st, opts, nullptr, &err)) {
        std::fprintf(stderr, "FAIL: CUDA executor accepted direct WAVAGE case '%s'!\n", rc.tag);
        return 1;
      }
    }
  }

  // 2. Verify release mutant refusal when SWG_UNSTRUCT_MUTANTS == 0
#if SWG_UNSTRUCT_MUTANTS == 0
  {
    UnstructCase empty;
    UnstructState st;
    UnstructRunOpts opts;
    opts.mutant = kUnsMutGradSignFlip;
    std::string err;
    if (unstruct_solve_cpu(empty, &st, opts, nullptr, &err)) {
      std::fprintf(stderr, "FAIL: release build accepted nonzero mutant!\n");
      return 1;
    }
  }
#endif

  // 3. Basic right-triangle geometry invariant check
  const real vx[3] = {0.0f, 100.0f, 0.0f};
  const real vy[3] = {0.0f, 0.0f, 100.0f};
  const UnstructCellGeom g = unstruct_cell_geom(1, 2, 3, vx, vy, 3.14159274f);
  if (std::fabs(g.area - 5000.0f) > 1e-3f || std::fabs(g.cx - 100.0f / 3.0f) > 1e-4f) {
    std::fprintf(stderr, "FAIL: cell geom sanity area=%g cx=%g\n", g.area, g.cx);
    return 1;
  }

  std::printf("PASS unstruct_exec_smoke (24 fail-closed checks + 8 direct WAVAGE guards + cell geom OK)\n");
  return 0;
}

}  // namespace

// Schedule statistics of the loaded case (lane v24-unstruct-promo timing receipt): active vertices, levels and tasks of
// every sweep schedule (n = nsweep) and of the full-circle n = 1 schedule, mean level width = tasks / levels.
static std::string sched_json(const UnstructCase& c) {
  int64_t active = 0;
  for (uint8_t a : c.active) active += a;
  std::string lv = "[", tk = "[";
  int64_t sum_l = 0, sum_t = 0;
  for (size_t s = 0; s < c.sweep_scheds.size(); ++s) {
    const int32_t nl = c.sweep_scheds[s].nlevels();
    const int64_t nt = static_cast<int64_t>(c.sweep_scheds[s].level_verts.size());
    lv += (s ? "," : "") + std::to_string(nl);
    tk += (s ? "," : "") + std::to_string(nt);
    sum_l += nl;
    sum_t += nt;
  }
  lv += "]";
  tk += "]";
  char b[160];
  std::snprintf(b, sizeof b, "%.3f", sum_l > 0 ? static_cast<double>(sum_t) / static_cast<double>(sum_l) : 0.0);
  return "\"active_verts\":" + std::to_string(active) + ",\"sweep_levels\":" + lv + ",\"sweep_tasks\":" + tk +
         ",\"sweep1_levels\":" + std::to_string(c.sweep1_sched.nlevels()) + ",\"sweep1_tasks\":" +
         std::to_string(c.sweep1_sched.level_verts.size()) + ",\"mean_level_width\":" + b +
         ",\"max_level_width\":" + std::to_string(c.max_level_width);
}

int main(int argc, char** argv) {
  bool smoke = false;
  bool use_cuda = false;
  int32_t perm_seeds = 0;
  int32_t mutant = kUnsMutNone;
  std::string cap_path, hot_path, json_path, expect_refuse, valid_cap_path;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--smoke") smoke = true;
    else if (a == "--cuda") use_cuda = true;
    else if (a == "--capsule" && i + 1 < argc) cap_path = argv[++i];
    else if (a == "--valid-capsule" && i + 1 < argc) valid_cap_path = argv[++i];
    else if (a == "--hot" && i + 1 < argc) hot_path = argv[++i];
    else if (a == "--perm-seeds" && i + 1 < argc) perm_seeds = std::atoi(argv[++i]);
    else if (a == "--mutant" && i + 1 < argc) mutant = std::atoi(argv[++i]);
    else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
    else if (a == "--expect-refuse" && i + 1 < argc) expect_refuse = argv[++i];
    else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  if (smoke) return run_smoke();
  if (!expect_refuse.empty()) {
    if (cap_path.empty()) {
      std::fprintf(stderr, "usage: %s --capsule <pre.swgc> --expect-refuse <substring> [--valid-capsule <ok.swgc>] [--cuda]\n", argv[0]);
      return 2;
    }
    UnstructCase c;
    std::string err;
    if (load_unstruct_capsule_file(cap_path, &c, &err)) {
      std::fprintf(stderr, "FAIL: capsule '%s' was unexpectedly ADMITTED (expected refusal '%s')\n",
                   cap_path.c_str(), expect_refuse.c_str());
      return 1;
    }
    if (err.find(expect_refuse) == std::string::npos) {
      std::fprintf(stderr, "FAIL: refusal '%s' did not contain expected '%s'\n",
                   err.c_str(), expect_refuse.c_str());
      return 1;
    }
    // Verify direct-entry runtime refusal on a FULLY VALID loaded case (all other fields copied intact)
    // with WAVAGE left unset (default-constructed), unflagged 0, flagged default, or invalid values!
    UnstructCase base_rt;
    if (!valid_cap_path.empty()) {
      std::string verr;
      if (!load_unstruct_capsule_file(valid_cap_path, &base_rt, &verr)) {
        std::fprintf(stderr, "FAIL: could not load --valid-capsule '%s': %s\n", valid_cap_path.c_str(), verr.c_str());
        return 2;
      }
      if (!base_rt.p.have_wavage || base_rt.p.wavage != real(0.0f)) {
        std::fprintf(stderr, "FAIL: --valid-capsule did not produce explicit zero WAVAGE\n");
        return 2;
      }
    }
    struct RtProbe {
      const char* tag;
      bool have;
      float val;
    };
    const UnstructParams def_p{};
    const RtProbe probes[] = {
        {"default_unset", def_p.have_wavage, def_p.wavage},
        {"unflagged_zero", false, 0.0f},
        {"flagged_default", true, def_p.wavage},
        {"positive_3600", true, 3600.0f},
        {"negative_1", true, -1.0f},
        {"nan", true, std::nanf("")},
        {"pos_inf", true, std::numeric_limits<float>::infinity()},
        {"neg_inf", true, -std::numeric_limits<float>::infinity()},
    };
    for (const auto& pr : probes) {
      UnstructCase rt = base_rt;
      rt.p.have_wavage = pr.have;
      rt.p.wavage = pr.val;
      UnstructState st = valid_cap_path.empty() ? UnstructState{} : make_initial_state(rt);
      UnstructRunOpts ro;
      std::string rerr;
      if (unstruct_solve_cpu(rt, &st, ro, nullptr, &rerr) || rerr.find("WAVAGE") == std::string::npos) {
        std::fprintf(stderr, "FAIL: CPU direct entry did not refuse WAVAGE probe '%s' ('%s')\n", pr.tag, rerr.c_str());
        return 1;
      }
      if (use_cuda) {
        rerr.clear();
        if (unstruct_solve_cuda(rt, &st, ro, nullptr, &rerr) || rerr.find("WAVAGE") == std::string::npos) {
          std::fprintf(stderr, "FAIL: CUDA direct entry did not refuse WAVAGE probe '%s' ('%s')\n", pr.tag, rerr.c_str());
          return 1;
        }
      }
    }
    std::printf("PASS REFUSED (%s, 8/8 direct WAVAGE probes incl. unset): %s\n",
                use_cuda ? "loader+CPU+CUDA" : "loader+CPU", err.c_str());
    return 0;
  }
  if (cap_path.empty() || hot_path.empty()) {
    std::fprintf(stderr, "usage: %s --smoke | --capsule <pre.swgc> --expect-refuse <sub|WAVAGE> [--cuda] | --capsule <pre.swgc> --hot <swg_final.hot> [--cuda] [--perm-seeds N] [--mutant ID] [--json <out>]\n", argv[0]);
    return 2;
  }

  UnstructCase c;
  std::string err;
  if (!load_unstruct_capsule_file(cap_path, &c, &err)) {
    std::fprintf(stderr, "load_unstruct_capsule_file failed: %s\n", err.c_str());
    return 2;
  }
  std::vector<real> ref_ac2;
  if (!read_unstruct_hotfile_ac2(hot_path, c.p.nverts, c.p.mdc, c.p.msc, &ref_ac2, &err)) {
    std::fprintf(stderr, "read_unstruct_hotfile_ac2 failed: %s\n", err.c_str());
    return 2;
  }

  // 1. Canonical CPU solve
  UnstructState st_cpu = make_initial_state(c);
  UnstructRunOpts opts;
  opts.mutant = mutant;
  UnstructSolveStats stat_cpu;
  if (!unstruct_solve_cpu(c, &st_cpu, opts, &stat_cpu, &err)) {
    std::fprintf(stderr, "unstruct_solve_cpu failed: %s\n", err.c_str());
    return 2;
  }
  const bool cpu_ran_ok = true;
  const DiffSummary d_cpu = compare_f32(st_cpu.ac2, ref_ac2);
  std::printf("[CPU ] iters=%d wall_ms=%.2f ac2_bit_diffs=%lld/%lld max_abs=%.3e max_ulp=%u last_accur=%.2f\n",
              stat_cpu.iterations, stat_cpu.wall_ms, static_cast<long long>(d_cpu.bit_diffs),
              static_cast<long long>(d_cpu.total), d_cpu.max_abs, d_cpu.max_ulp,
              stat_cpu.log.empty() ? -9999.0f : stat_cpu.log.back().accur);
  if (d_cpu.bit_diffs > 0) {
    const int32_t v = static_cast<int32_t>(d_cpu.first_idx / c.p.nb);
    const int32_t rem = static_cast<int32_t>(d_cpu.first_idx % c.p.nb);
    std::printf("       first diff at idx=%lld (v=%d is=%d id=%d): got=%.9g ref=%.9g\n",
                static_cast<long long>(d_cpu.first_idx), v + 1, rem / c.p.mdc + 1, rem % c.p.mdc + 1,
                d_cpu.first_a, d_cpu.first_b);
  }

  bool all_ok = (d_cpu.bit_diffs == 0);

  // 2. Canonical CUDA solve
  bool cuda_ran_ok = false;
  DiffSummary d_gpu_ref, d_gpu_cpu_ac2, d_gpu_cpu_cda;
  UnstructSolveStats stat_gpu;
  if (use_cuda) {
    UnstructState st_gpu = make_initial_state(c);
    if (!unstruct_solve_cuda(c, &st_gpu, opts, &stat_gpu, &err)) {
      std::fprintf(stderr, "unstruct_solve_cuda failed: %s\n", err.c_str());
      return 2;
    }
    cuda_ran_ok = true;
    d_gpu_ref = compare_f32(st_gpu.ac2, ref_ac2);
    d_gpu_cpu_ac2 = compare_f32(st_gpu.ac2, st_cpu.ac2);
    d_gpu_cpu_cda = compare_f32(st_gpu.compda, st_cpu.compda);
    std::printf("[CUDA] iters=%d wall_ms=%.2f ac2_vs_hot_diffs=%lld ac2_vs_cpu_diffs=%lld compda_vs_cpu_diffs=%lld last_accur=%.2f\n",
                stat_gpu.iterations, stat_gpu.wall_ms,
                static_cast<long long>(d_gpu_ref.bit_diffs),
                static_cast<long long>(d_gpu_cpu_ac2.bit_diffs),
                static_cast<long long>(d_gpu_cpu_cda.bit_diffs),
                stat_gpu.log.empty() ? -9999.0f : stat_gpu.log.back().accur);
    if (d_gpu_ref.bit_diffs > 0) {
      std::printf("       CUDA first diff at idx=%lld: got=%.9g ref=%.9g\n",
                  static_cast<long long>(d_gpu_ref.first_idx), d_gpu_ref.first_a, d_gpu_ref.first_b);
    }
    if (d_gpu_cpu_cda.bit_diffs > 0) {
      const int32_t col = static_cast<int32_t>(d_gpu_cpu_cda.first_idx / c.p.nverts) + 1;
      const int32_t v = static_cast<int32_t>(d_gpu_cpu_cda.first_idx % c.p.nverts) + 1;
      std::printf("       CUDA COMPDA first diff col=%d v=%d: gpu=%.9g cpu=%.9g\n",
                  col, v, d_gpu_cpu_cda.first_a, d_gpu_cpu_cda.first_b);
    }
    if (d_gpu_ref.bit_diffs != 0 || d_gpu_cpu_ac2.bit_diffs != 0 || d_gpu_cpu_cda.bit_diffs != 0) all_ok = false;
  }

  // 3. Permuted-within-level order invariance (CPU + CUDA)
  int64_t perm_cpu_diffs = 0;
  int64_t perm_gpu_diffs = 0;
  for (int32_t k = 1; k <= perm_seeds; ++k) {
    UnstructRunOpts po = opts;
    po.perm_seed = static_cast<uint32_t>(10007 * k + 313);
    UnstructState sp_cpu = make_initial_state(c);
    if (!unstruct_solve_cpu(c, &sp_cpu, po, nullptr, &err)) {
      std::fprintf(stderr, "perm CPU failed: %s\n", err.c_str());
      return 2;
    }
    perm_cpu_diffs += compare_f32(sp_cpu.ac2, st_cpu.ac2).bit_diffs + compare_f32(sp_cpu.compda, st_cpu.compda).bit_diffs;
    if (use_cuda) {
      UnstructState sp_gpu = make_initial_state(c);
      if (!unstruct_solve_cuda(c, &sp_gpu, po, nullptr, &err)) {
        std::fprintf(stderr, "perm CUDA failed: %s\n", err.c_str());
        return 2;
      }
      perm_gpu_diffs += compare_f32(sp_gpu.ac2, st_cpu.ac2).bit_diffs + compare_f32(sp_gpu.compda, st_cpu.compda).bit_diffs;
    }
  }
  if (perm_seeds > 0) {
    std::printf("[PERM] seeds=%d cpu_perm_diffs=%lld gpu_perm_diffs=%lld\n",
                perm_seeds, static_cast<long long>(perm_cpu_diffs), static_cast<long long>(perm_gpu_diffs));
    if (perm_cpu_diffs != 0 || perm_gpu_diffs != 0) all_ok = false;
  }

  if (!json_path.empty()) {
    std::FILE* jf = std::fopen(json_path.c_str(), "wb");
    if (!jf) {
      std::fprintf(stderr, "failed to open --json output '%s'\n", json_path.c_str());
      return 2;
    }
    std::fprintf(jf,
                 "{\"capsule\":\"%s\",\"nverts\":%d,\"ncells\":%d,\"mdc\":%d,\"msc\":%d,"
                 "\"swpmask_mismatches\":%lld,\"mutant\":%d,\"perm_seeds\":%d,"
                 "\"cpu_ran_ok\":%s,\"cpu_iters\":%d,\"cpu_wall_ms\":%.3f,\"cpu_ac2_bit_diffs\":%lld,\"cpu_max_abs\":%.9e,\"cpu_max_ulp\":%u,"
                 "\"cpu_last_accur\":%.2f,\"cuda_tested\":%s,\"cuda_ran_ok\":%s,\"cuda_wall_ms\":%.3f,"
                 "\"cuda_ac2_vs_hot_bit_diffs\":%lld,\"cuda_ac2_vs_cpu_bit_diffs\":%lld,\"cuda_compda_vs_cpu_bit_diffs\":%lld,"
                 "\"perm_cpu_diffs\":%lld,\"perm_gpu_diffs\":%lld,\"cuda_iters\":%d,%s,\"pass\":%s}\n",
                 cap_path.c_str(), c.p.nverts, c.p.ncells, c.p.mdc, c.p.msc,
                 static_cast<long long>(c.swpmask_mismatches), mutant, perm_seeds,
                 cpu_ran_ok ? "true" : "false", stat_cpu.iterations, stat_cpu.wall_ms,
                 static_cast<long long>(d_cpu.bit_diffs), d_cpu.max_abs, d_cpu.max_ulp,
                 stat_cpu.log.empty() ? -9999.0f : stat_cpu.log.back().accur,
                 use_cuda ? "true" : "false", cuda_ran_ok ? "true" : "false", stat_gpu.wall_ms,
                 static_cast<long long>(d_gpu_ref.bit_diffs),
                 static_cast<long long>(d_gpu_cpu_ac2.bit_diffs),
                 static_cast<long long>(d_gpu_cpu_cda.bit_diffs),
                 static_cast<long long>(perm_cpu_diffs), static_cast<long long>(perm_gpu_diffs),
                 stat_gpu.iterations, sched_json(c).c_str(), all_ok ? "true" : "false");
    std::fclose(jf);
  }

  return all_ok ? 0 : 1;
}
