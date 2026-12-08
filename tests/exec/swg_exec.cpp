// swg-exec — driver of lane m1a-exec (executors, layouts, point mappings; design §4.5).
//   swg-exec info   <problem>                                    schedule + conflict DAG of the problem
//   swg-exec matrix <problem> --variants V[,V…] [--repeats R]     every variant must give the bytes, counters
//            [--singles] [--trace] [common]                      (and read producers) of cpu serial
//   swg-exec mutant <problem> --variants V [--repeats R] [common] a declared mutant: must be CAUGHT (bytes,
//                                                                 trace, queue failure or refusal)
//   swg-exec bench  <problem> --variants REF,V… --rounds R        interleaved paired steady timing (§4.5 rule)
//            [--steady K] [--reuse N] [common]
//   swg-exec profile <problem> [--variants cuda:levels…] [common]  per-level wall of the levels executor
//   swg-exec trace  <problem> --variants V --out FILE [common]    read producers seen by variant V in
//                                                                 iteration 1 (first case) as TSV
//   swg-exec aba    --capsule FILE --general KIND --variants V…   warm A→B→A in one process: A = capsule,
//            [common]                                             B = general problem; all three runs must
//                                                                 give the cpu-serial bytes of their problem
// <problem>: --capsule FILE | --general random|mesh|chain|fan [--gseed N] [--ntasks N] [--npoint N]
//            [--window N] [--nx N] [--ny N] [--mdc N] [--msc N] [--drop-war-edge]
// common:    --batch B  --case-ids a,b,…  --retire n,n,…  --iterations N  --json FILE
//            --cost rounds=4,heavy=40,heavy_permille=50,calm_permille=200,cluster=8,sector=11,smem=2
// A variant is  backend:executor[:mapping[:layout[:key=value…]]]  with backend cpu|cuda; cpu executors
// serial|shuffled|topo; cuda executors levels|graph|coop|queue; mappings cta|warp|hybrid; layouts dir|freq;
// keys workers, succ (auto|explicit), seed, stress, qmutant, hybrid_min, check (1 = verify the queue per sweep),
// poll_limit, witness (1 = test only: every task looks at its workspace before it writes it — in a release build
// that is a read of uninitialised memory, the negative control of the initcheck run).
// Exit status: 0 success, 1 a check failed, 2 usage or I/O error.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "backend/probe_run.h"
#include "capsule/capsule.h"
#include "core/case_data.h"

#ifndef SWG_BUILD_ID
#define SWG_BUILD_ID "unknown"
#endif
#ifndef SWG_BUILD_PRESET
#define SWG_BUILD_PRESET "unknown"
#endif

// The replaced operators below are a matching malloc/free pair; GCC's inliner cannot see that.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
// host allocation witness (as in swg-replay): operator new calls between "backend create returned"
// and "last sweep done" must be zero for every executor (gate R1)
namespace {
std::atomic<unsigned long long> g_news{0};
unsigned long long g_news_at_begin = 0, g_news_in_solve = 0;
}  // namespace
void* operator new(std::size_t n) {
  g_news.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

const std::chrono::steady_clock::time_point g_t0 = std::chrono::steady_clock::now();
double clock_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - g_t0).count(); }
void solve_begin() { g_news_at_begin = g_news.load(); }
void solve_end() { g_news_in_solve = g_news.load() - g_news_at_begin; }

int usage() {
  std::fprintf(stderr, "usage: swg-exec info|matrix|mutant|bench|trace|aba|profile <problem> [options] — see tests/exec/swg_exec.cpp\n");
  return 2;
}

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  size_t b = 0;
  while (b <= s.size()) {
    const size_t e = s.find(sep, b);
    out.push_back(s.substr(b, e == std::string::npos ? std::string::npos : e - b));
    if (e == std::string::npos) break;
    b = e + 1;
  }
  return out;
}
std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (const char ch : s) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c == '"' || c == '\\') { o += '\\'; o += ch; }
    else if (c == '\n') o += "\\n";
    else if (c < 0x20) o += ' ';
    else o += ch;
  }
  return o + "\"";
}
std::string jnum(double v) {
  char b[40];
  std::snprintf(b, sizeof b, "%.9g", v);
  return b;
}
std::string hex32(uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof b, "%08x", v);
  return b;
}
template <class T>
std::string jlist(const std::vector<T>& v) {
  std::string o = "[";
  for (size_t i = 0; i < v.size(); ++i) o += (i ? "," : "") + std::to_string(v[i]);
  return o + "]";
}

struct Variant {
  std::string text, backend;  // backend name for ProbeOptions
  swg::ExecConfig exec;
  uint32_t seed = 1;
  bool seed_given = false;
};

bool parse_variant(const std::string& text, Variant* v, std::string* err) {
  const std::vector<std::string> f = split(text, ':');
  v->text = text;
  if (f.size() < 2) {
    *err = "variant '" + text + "': need backend:executor";
    return false;
  }
  if (f[0] == "cpu") {
    if (f[1] != "serial" && f[1] != "shuffled" && f[1] != "topo") {
      *err = "variant '" + text + "': cpu executor must be serial|shuffled|topo";
      return false;
    }
    v->backend = "cpu-" + f[1];
  } else if (f[0] == "cuda") {
    v->backend = "cuda";
    v->exec.executor = f[1];
  } else {
    *err = "variant '" + text + "': backend must be cpu|cuda";
    return false;
  }
  if (f.size() > 2 && !f[2].empty()) v->exec.mapping = f[2];
  if (f.size() > 3 && !f[3].empty()) v->exec.layout = f[3];
  for (size_t i = 4; i < f.size(); ++i) {
    const size_t eq = f[i].find('=');
    if (eq == std::string::npos) {
      *err = "variant '" + text + "': option '" + f[i] + "' is not key=value";
      return false;
    }
    const std::string k = f[i].substr(0, eq), val = f[i].substr(eq + 1);
    if (k == "workers") v->exec.workers = std::atoi(val.c_str());
    else if (k == "succ") v->exec.queue_succ = val;
    else if (k == "seed") { v->seed = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 10)); v->seed_given = true; }
    else if (k == "stress") v->exec.stress = std::atoi(val.c_str());
    else if (k == "qmutant") v->exec.queue_mutant = std::atoi(val.c_str());
    else if (k == "hybrid_min") v->exec.hybrid_min = std::atoi(val.c_str());
    else if (k == "check") v->exec.check_each_sweep = std::atoi(val.c_str()) != 0;
    else if (k == "poll_limit") v->exec.poll_limit = std::atoi(val.c_str());
    else if (k == "witness") v->exec.poison_witness = std::atoi(val.c_str()) != 0;
    else {
      *err = "variant '" + text + "': unknown option '" + k + "'";
      return false;
    }
  }
  return true;
}

struct Problem {
  bool general = false;
  std::string capsule_path;
  swg::Capsule capsule;
  swg::GeneralSpec spec;
};
struct Common {
  int32_t batch = 1, iterations = 1;
  std::vector<int32_t> case_ids, retire;
  swg::ProbeCost cost;
  std::string cost_text;
  bool trace = false, trace_dump = false;
};

bool parse_cost(const std::string& text, swg::ProbeCost* c, std::string* err) {
  for (const std::string& kv : split(text, ',')) {
    if (kv.empty()) continue;
    const size_t eq = kv.find('=');
    if (eq == std::string::npos) {
      *err = "cost option '" + kv + "' is not key=value";
      return false;
    }
    const std::string k = kv.substr(0, eq);
    const int32_t val = std::atoi(kv.substr(eq + 1).c_str());
    if (k == "rounds") c->rounds = val;
    else if (k == "heavy") c->heavy_rounds = val;
    else if (k == "heavy_permille") c->heavy_permille = val;
    else if (k == "calm_permille") c->calm_permille = val;
    else if (k == "cluster") c->cluster = val;
    else if (k == "sector") c->sector_bins = val;
    else if (k == "smem") c->smem_planes = val;
    else {
      *err = "unknown cost option '" + k + "'";
      return false;
    }
  }
  return true;
}

bool run(const Problem& pb, const Variant& v, const Common& c, int32_t iterations, uint32_t seed, bool profile, swg::ProbeResult* r, std::string* err) {
  swg::ProbeOptions o;
  o.backend = v.backend;
  o.ncase = c.batch;
  o.iterations = iterations;
  o.shuffle_seed = v.seed_given ? v.seed : seed;
  o.exec = v.exec;
  o.cost = c.cost;
  o.case_ids = c.case_ids;
  o.retire_after = c.retire;
  o.trace = c.trace;
  o.trace_dump = c.trace_dump;
  o.profile_levels = profile;
  o.clock = clock_now;
  o.solve_begin = solve_begin;
  o.solve_end = solve_end;
  g_news_in_solve = 0;
  return pb.general ? swg::run_probe_general(pb.spec, o, r, err) : swg::run_probe(pb.capsule, o, r, err);
}

std::string sweeps_json(const swg::ProbeResult& r) {
  std::string j = "[";
  for (int s = 0; s < 4; ++s) {
    const auto& ss = r.sweep[s];
    j += (s ? "," : "") + std::string("{\"sweep\":") + std::to_string(s + 1) + ",\"tasks\":" + std::to_string(ss.ntasks) + ",\"levels\":" +
         std::to_string(ss.nlevels) + ",\"max_width\":" + std::to_string(ss.max_width) + ",\"dry_tasks\":" + std::to_string(ss.dry_tasks) +
         ",\"boundary_tasks\":" + std::to_string(ss.boundary_tasks) + ",\"conflict_edges\":" + std::to_string(ss.conflicts) + ",\"raw\":" +
         std::to_string(ss.raw_edges) + ",\"war\":" + std::to_string(ss.war_edges) + ",\"waw\":" + std::to_string(ss.waw_edges) +
         ",\"schedule_proven\":" + (ss.proven ? "true" : "false") + ",\"dag_edges\":" + std::to_string(ss.dag_edges) + ",\"dag_roots\":" +
         std::to_string(ss.dag_roots) + ",\"dag_critical_path\":" + std::to_string(ss.dag_critical_path) + ",\"dag_max_indeg\":" +
         std::to_string(ss.dag_max_indeg) + ",\"dag_max_outdeg\":" + std::to_string(ss.dag_max_outdeg) + ",\"dag_proven\":" +
         (ss.dag_proven ? "true" : "false") + ",\"dag_fixed_form\":" + (ss.dag_fixed_form ? "true" : "false") + ",\"dag_violation\":" +
         jstr(ss.dag_violation) + "}";
  }
  return j + "]";
}
std::string report_json(const swg::BackendReport& b) {
  return std::string("{\"executor\":") + jstr(b.executor) + ",\"mapping\":" + jstr(b.mapping) + ",\"layout\":" + jstr(b.layout) + ",\"queue_succ\":" +
         jstr(b.queue_succ) + ",\"device\":" + jstr(b.device) + ",\"workers\":" + std::to_string(b.workers) + ",\"blocks\":" +
         std::to_string(b.blocks) + ",\"residency_blocks\":" + std::to_string(b.residency_blocks) + ",\"threads_per_block\":" +
         std::to_string(b.threads_per_block) + ",\"smem_bytes\":" + std::to_string(b.smem_bytes) + ",\"slots\":" + std::to_string(b.slots) +
         ",\"slot_high_water\":" + std::to_string(b.slot_high_water) + ",\"arena_bytes\":" + std::to_string(b.arena_bytes) +
         ",\"arena_allocations\":" + std::to_string(b.arena_allocations) + ",\"arena_late_requests\":" + std::to_string(b.arena_late_requests) +
         ",\"seconds_arena\":" + jnum(b.seconds_arena) + ",\"seconds_upload\":" + jnum(b.seconds_upload) + ",\"seconds_graph_build\":" +
         jnum(b.seconds_graph_build) + ",\"seconds_graph_update\":" + jnum(b.seconds_graph_update) + ",\"graph_nodes\":" +
         std::to_string(b.graph_nodes) + ",\"graph_device_bytes\":" + std::to_string(b.graph_device_bytes) + ",\"seconds_transpose\":" + jnum(b.seconds_transpose) + ",\"transposes\":" + std::to_string(b.transposes) +
         ",\"h2d_after_create\":" + std::to_string(b.h2d_after_create) + ",\"d2h_in_solve\":" + std::to_string(b.d2h_in_solve) +
         ",\"debug_launches\":" + std::to_string(b.debug_launches) + ",\"canary_checks\":" + std::to_string(b.canary_checks) +
         ",\"queue\":{\"sweeps\":" + std::to_string(b.queue_sweeps) + ",\"tasks\":" + std::to_string(b.queue_tasks) + ",\"atomics\":" +
         std::to_string(b.queue_atomics) + ",\"empty_polls\":" + std::to_string(b.queue_empty_polls) + ",\"failures\":" +
         std::to_string(b.queue_failures) + ",\"first_error\":" + std::to_string(b.queue_first_error) + "},\"witness_tasks\":" +
         std::to_string(b.witness_tasks) + ",\"witness_unpoisoned_tasks\":" + std::to_string(b.witness_unpoisoned_tasks) + "}";
}

double iteration_wall(const swg::ProbeResult& r, int32_t iteration) {
  double s = 0.0;
  for (const auto& x : r.runs)
    if (x.iteration == iteration) s += x.wall_seconds;
  return s;
}
int32_t iteration_launches(const swg::ProbeResult& r, int32_t iteration) {
  int32_t n = 0;
  for (const auto& x : r.runs)
    if (x.iteration == iteration) n += x.launches;
  return n;
}
double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
// distribution-free 95 % interval of the median: order statistics k and n+1-k with
// P(Bin(n, 1/2) <= k-1) <= 0.025 (n = 10: 2nd and 9th value)
void median_ci(std::vector<double> v, double* lo, double* hi) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  if (n == 0) { *lo = *hi = 0.0; return; }
  double cdf = 0.0, pmf = std::pow(0.5, static_cast<double>(n));
  size_t k = 0;  // largest k with P(Bin <= k-1) <= 0.025
  for (size_t i = 0; i < n; ++i) {
    cdf += pmf;
    if (cdf > 0.025) break;
    k = i + 1;
    pmf = pmf * static_cast<double>(n - i) / static_cast<double>(i + 1);
  }
  if (k == 0) { *lo = v.front(); *hi = v.back(); return; }
  *lo = v[k - 1];
  *hi = v[n - k];
}

std::string shell(const char* cmd) {
  std::string out;
  if (std::FILE* f = popen(cmd, "r")) {
    char buf[512];
    while (std::fgets(buf, sizeof buf, f)) out += buf;
    pclose(f);
  }
  return out;
}

bool write_json(const std::string& path, const std::string& j) {
  if (path.empty()) return true;
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f || std::fwrite(j.data(), 1, j.size(), f) != j.size() || std::fclose(f) != 0) {
    std::fprintf(stderr, "swg-exec: cannot write %s\n", path.c_str());
    return false;
  }
  return true;
}

std::string header_json(const char* cmd, const Problem& pb, const Common& c) {
  std::string j = std::string("{\"tool\":\"swg-exec ") + cmd + "\",\"libswg\":" + jstr(SWG_BUILD_ID) + ",\"preset\":" + jstr(SWG_BUILD_PRESET) +
                  ",\"debug_checks\":" + (swg::kDebugChecks ? "true" : "false");
  if (pb.general)
    j += ",\"problem\":{\"kind\":" + jstr("general:" + pb.spec.kind) + ",\"seed\":" + std::to_string(pb.spec.seed) + ",\"ntasks\":" +
         std::to_string(pb.spec.ntasks) + ",\"npoint\":" + std::to_string(pb.spec.npoint) + ",\"window\":" + std::to_string(pb.spec.window) +
         ",\"nx\":" + std::to_string(pb.spec.nx) + ",\"ny\":" + std::to_string(pb.spec.ny) + ",\"mdc\":" + std::to_string(pb.spec.mdc) +
         ",\"msc\":" + std::to_string(pb.spec.msc) + ",\"drop_war_edge\":" + (pb.spec.drop_war_edge ? "true" : "false") + "}";
  else
    j += ",\"problem\":{\"kind\":\"capsule\",\"capsule\":" + jstr(pb.capsule_path) + ",\"capsule_id\":" + jstr(hex32(pb.capsule.id())) + "}";
  j += ",\"batch\":" + std::to_string(c.batch) + ",\"case_ids\":" + jlist(c.case_ids) + ",\"retire_after\":" + jlist(c.retire) +
       ",\"iterations\":" + std::to_string(c.iterations) + ",\"cost\":" + jstr(c.cost_text) + ",\"trace\":" + (c.trace ? "true" : "false");
  return j;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return usage();
  const std::string cmd = argv[1];
  Problem pb;
  Common c;
  std::vector<Variant> variants;
  std::string json_path, out_path, err;
  bool have_capsule = false, have_general = false;
  int repeats = 1, rounds = 10, steady = 5, reuse = 18;
  bool singles = false, have_problem = false;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&](std::string* dst) {
      if (i + 1 >= argc) return false;
      *dst = argv[++i];
      return true;
    };
    std::string v;
    if (a == "--capsule") { if (!value(&pb.capsule_path)) return usage(); have_problem = true; have_capsule = true; }
    else if (a == "--general") { if (!value(&pb.spec.kind)) return usage(); pb.general = true; have_problem = true; have_general = true; }
    else if (a == "--gseed") { if (!value(&v)) return usage(); pb.spec.seed = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10)); }
    else if (a == "--ntasks") { if (!value(&v)) return usage(); pb.spec.ntasks = std::atoi(v.c_str()); }
    else if (a == "--npoint") { if (!value(&v)) return usage(); pb.spec.npoint = std::atoi(v.c_str()); }
    else if (a == "--window") { if (!value(&v)) return usage(); pb.spec.window = std::atoi(v.c_str()); }
    else if (a == "--nx") { if (!value(&v)) return usage(); pb.spec.nx = std::atoi(v.c_str()); }
    else if (a == "--ny") { if (!value(&v)) return usage(); pb.spec.ny = std::atoi(v.c_str()); }
    else if (a == "--mdc") { if (!value(&v)) return usage(); pb.spec.mdc = std::atoi(v.c_str()); }
    else if (a == "--msc") { if (!value(&v)) return usage(); pb.spec.msc = std::atoi(v.c_str()); }
    else if (a == "--drop-war-edge") pb.spec.drop_war_edge = true;
    else if (a == "--variants") {
      if (!value(&v)) return usage();
      for (const std::string& t : split(v, ',')) {
        Variant var;
        if (!parse_variant(t, &var, &err)) { std::fprintf(stderr, "swg-exec: %s\n", err.c_str()); return 2; }
        variants.push_back(var);
      }
    }
    else if (a == "--batch") { if (!value(&v)) return usage(); c.batch = std::atoi(v.c_str()); }
    else if (a == "--case-ids") { if (!value(&v)) return usage(); for (const auto& t : split(v, ',')) c.case_ids.push_back(std::atoi(t.c_str())); }
    else if (a == "--retire") { if (!value(&v)) return usage(); for (const auto& t : split(v, ',')) c.retire.push_back(std::atoi(t.c_str())); }
    else if (a == "--iterations") { if (!value(&v)) return usage(); c.iterations = std::atoi(v.c_str()); }
    else if (a == "--cost") { if (!value(&c.cost_text) || !parse_cost(c.cost_text, &c.cost, &err)) { std::fprintf(stderr, "swg-exec: %s\n", err.c_str()); return 2; } }
    else if (a == "--repeats") { if (!value(&v)) return usage(); repeats = std::atoi(v.c_str()); }
    else if (a == "--rounds") { if (!value(&v)) return usage(); rounds = std::atoi(v.c_str()); }
    else if (a == "--steady") { if (!value(&v)) return usage(); steady = std::atoi(v.c_str()); }
    else if (a == "--reuse") { if (!value(&v)) return usage(); reuse = std::atoi(v.c_str()); }
    else if (a == "--singles") singles = true;
    else if (a == "--trace") c.trace = true;
    else if (a == "--json") { if (!value(&json_path)) return usage(); }
    else if (a == "--out") { if (!value(&out_path)) return usage(); }
    else return usage();
  }
  if (!have_problem || c.batch < 1 || c.iterations < 1 || repeats < 1 || rounds < 1 || steady < 1 || reuse < 1) return usage();
  if (c.case_ids.empty())
    for (int32_t b = 0; b < c.batch; ++b) c.case_ids.push_back(b);
  if (static_cast<int32_t>(c.case_ids.size()) != c.batch || (!c.retire.empty() && static_cast<int32_t>(c.retire.size()) != c.batch)) {
    std::fprintf(stderr, "swg-exec: --case-ids / --retire must name every case of the batch\n");
    return 2;
  }
  if (cmd == "aba") {
    if (!have_capsule || !have_general) return usage();
    pb.general = false;  // problem A = the capsule; B is built from the same spec below
  } else if (have_capsule && have_general) {
    return usage();
  }
  if (!pb.general && pb.spec.drop_war_edge) {
    std::fprintf(stderr, "swg-exec: --drop-war-edge exists for general problems only\n");
    return 2;
  }
  if (!pb.general && !pb.capsule.load(pb.capsule_path, &err)) {
    std::fprintf(stderr, "swg-exec: %s\n", err.c_str());
    return 2;
  }
  if (cmd == "profile" && variants.empty()) {
    Variant lv;
    parse_variant("cuda:levels", &lv, &err);
    variants.push_back(lv);
  }
  bool any_cuda = false;
  for (const auto& v : variants) any_cuda = any_cuda || v.backend == "cuda";
  if (any_cuda) {
    // shared-machine rule (skill swg-gpu): a CUDA context only under scripts/gpu_run.sh
    const char* be = std::getenv("SWG_BACKEND");
    if (be && std::string(be) == "cpu") { std::fprintf(stderr, "swg-exec: SWG_BACKEND=cpu forbids the cuda backend\n"); return 2; }
    if (!std::getenv("SWG_GPU_LOCK_HELD") && !std::getenv("SWG_GPU_NO_LOCK")) {
      std::fprintf(stderr, "swg-exec: the cuda backend must run under scripts/gpu_run.sh (GPU lock not held)\n");
      return 2;
    }
  }
  Variant ref;
  parse_variant("cpu:serial", &ref, &err);

  if (cmd == "info") {
    swg::ProbeResult r;
    Common one = c;
    one.batch = 1;
    one.case_ids = {0};
    one.retire.clear();
    if (!run(pb, ref, one, 1, 1, false, &r, &err)) { std::fprintf(stderr, "swg-exec: %s\n", err.c_str()); return 1; }
    const std::string j = header_json("info", pb, c) + ",\"points\":" + std::to_string(r.mcgrd) + ",\"mdc\":" + std::to_string(r.mdc) + ",\"msc\":" +
                          std::to_string(r.msc) + ",\"sweeps\":" + sweeps_json(r) + "}\n";
    std::fputs(j.c_str(), stdout);
    return write_json(json_path, j) ? 0 : 2;
  }

  if (cmd == "matrix" || cmd == "mutant") {
    if (variants.empty()) return usage();
    const bool mutant = cmd == "mutant";
    // reference: cpu serial (the oracle's loop order), direction-fast bins
    swg::ProbeResult rref;
    Common cref = c;
    cref.trace = false;
    bool ref_ok = true;
    if (!mutant || !pb.spec.drop_war_edge) {
      ref_ok = run(pb, ref, cref, c.iterations, 1, false, &rref, &err);
    } else {
      // the reference of a dropped-edge mutant is the serial run of the INTACT problem (same tasks)
      Problem intact = pb;
      intact.spec.drop_war_edge = false;
      ref_ok = run(intact, ref, cref, c.iterations, 1, false, &rref, &err);
    }
    if (!ref_ok) { std::fprintf(stderr, "swg-exec: reference run failed: %s\n", err.c_str()); return 1; }
    uint64_t nonfinite = 0;
    for (float x : rref.state) nonfinite += !(x - x == 0.0f);
    bool all_ok = nonfinite == 0;
    std::string j = header_json(cmd.c_str(), pb, c) + ",\"points\":" + std::to_string(rref.mcgrd) + ",\"mdc\":" + std::to_string(rref.mdc) +
                    ",\"msc\":" + std::to_string(rref.msc) + ",\"sweeps\":" + sweeps_json(rref) + ",\"reference\":{\"variant\":\"cpu:serial\",\"state_crc\":" +
                    jstr(hex32(rref.state_crc)) + ",\"state_bytes\":" + std::to_string(rref.state.size() * 4) + ",\"nonfinite\":" +
                    std::to_string(nonfinite) + ",\"counters\":" + jlist(std::vector<unsigned long long>(rref.counters, rref.counters + swg::kNumCounters)) + "}";
    // batch invariance: case slot b of the batch == the single case with the same id and iteration count
    if (singles && !mutant) {
      const size_t per_case = rref.state.size() / static_cast<size_t>(c.batch);
      bool sok = true;
      for (int32_t b = 0; b < c.batch; ++b) {
        Common one = cref;
        one.batch = 1;
        one.case_ids = {c.case_ids[static_cast<size_t>(b)]};
        one.retire.clear();
        const int32_t its = c.retire.empty() ? c.iterations : std::min(c.iterations, c.retire[static_cast<size_t>(b)]);
        swg::ProbeResult rs;
        bool same = false;
        if (its >= 1) {
          same = run(pb, ref, one, its, 1, false, &rs, &err) && rs.state.size() == per_case &&
                 std::memcmp(rs.state.data(), rref.state.data() + static_cast<size_t>(b) * per_case, per_case * 4) == 0;
        } else {  // a case that never took part keeps its initial state: compare with a zero-iteration image is not possible → skip
          same = true;
        }
        sok = sok && same;
      }
      j += ",\"batch_equals_singles\":" + std::string(sok ? "true" : "false");
      all_ok = all_ok && sok;
      std::printf("%-44s %s\n", "batch == singles (cpu serial)", sok ? "ok" : "DIFFERENT");
    }
    j += ",\"variants\":[";
    bool first = true, any_caught = false;
    for (const Variant& v : variants) {
      int equal = 0, counters_equal = 0, ran = 0, failed = 0, alloc_ok = 0, inapplicable = 0;
      int64_t trace_reads = 0, trace_mismatches = 0;
      std::string first_error, first_trace;
      swg::ProbeResult last;
      std::vector<double> walls;
      for (int rep = 0; rep < repeats; ++rep) {
        swg::ProbeResult r;
        std::string e;
        if (!run(pb, v, c, c.iterations, static_cast<uint32_t>(rep + 1), false, &r, &e)) {
          ++failed;
          if (e.find("mutant not applicable") != std::string::npos) ++inapplicable;  // nothing was tested
          if (first_error.empty()) first_error = e;
          continue;
        }
        ++ran;
        const bool same = r.state.size() == rref.state.size() && std::memcmp(r.state.data(), rref.state.data(), r.state.size() * 4) == 0;
        equal += same;
        counters_equal += std::memcmp(r.counters, rref.counters, sizeof r.counters) == 0;
        alloc_ok += (c.trace || g_news_in_solve == 0) && r.backend.arena_allocations == 1 && r.backend.arena_late_requests == 0 &&
                    r.backend.arena_bytes <= r.budget_bytes;
        trace_reads += r.trace_reads;
        trace_mismatches += r.trace_mismatches;
        if (first_trace.empty()) first_trace = r.trace_first_mismatch;
        walls.push_back(iteration_wall(r, c.iterations));
        last = r;
      }
      const bool pass = failed == 0 && equal == repeats && counters_equal == repeats && trace_mismatches == 0 && alloc_ok == repeats &&
                        (!c.trace || trace_reads > 0);
      const bool caught = failed > inapplicable || equal < ran || trace_mismatches > 0;
      if (mutant) any_caught = any_caught || caught;
      else all_ok = all_ok && pass;
      j += std::string(first ? "" : ",") + "{\"variant\":" + jstr(v.text) + ",\"repeats\":" + std::to_string(repeats) + ",\"ran\":" + std::to_string(ran) +
           ",\"failed\":" + std::to_string(failed) + ",\"first_error\":" + jstr(first_error) + ",\"bytes_equal\":" + std::to_string(equal) +
           ",\"counters_equal\":" + std::to_string(counters_equal) + ",\"zero_alloc_after_create\":" + std::to_string(alloc_ok) +
           ",\"trace_reads\":" + std::to_string(trace_reads) + ",\"trace_mismatches\":" + std::to_string(trace_mismatches) +
           ",\"trace_first_mismatch\":" + jstr(first_trace) + ",\"pass\":" + (pass ? "true" : "false") + ",\"caught\":" + (caught ? "true" : "false") +
           ",\"launches_last_iteration\":" + std::to_string(ran ? iteration_launches(last, c.iterations) : 0) +
           ",\"wall_last_iteration_median_s\":" + jnum(median(walls)) + ",\"backend\":" + (ran ? report_json(last.backend) : std::string("null")) + "}";
      first = false;
      if (mutant)
        std::printf("%-44s %s (failed runs %d/%d, bytes differ %d/%d, trace mismatches %lld)%s%s\n", v.text.c_str(), caught ? "CAUGHT" : "NOT CAUGHT",
                    failed, repeats, ran - equal, ran, static_cast<long long>(trace_mismatches), first_error.empty() ? "" : " — ", first_error.c_str());
      else
        std::printf("%-44s %s  bytes %d/%d counters %d/%d trace %lld/%lld alloc %d/%d  %.3f ms/it%s%s\n", v.text.c_str(), pass ? "ok" : "FAIL", equal,
                    repeats, counters_equal, repeats, static_cast<long long>(trace_reads - trace_mismatches), static_cast<long long>(trace_reads), alloc_ok,
                    repeats, 1e3 * median(walls), first_error.empty() ? "" : " — ", first_error.c_str());
    }
    const bool result = mutant ? any_caught : all_ok;
    j += std::string("],\"") + (mutant ? "caught" : "all_pass") + "\":" + (result ? "true" : "false") + "}\n";
    if (!write_json(json_path, j)) return 2;
    std::printf("%s: %s\n", cmd.c_str(), mutant ? (result ? "mutant CAUGHT" : "mutant NOT CAUGHT") : (result ? "ALL PASS" : "FAILED"));
    return result ? 0 : 1;
  }

  if (cmd == "trace") {
    if (variants.size() != 1 || out_path.empty()) return usage();
    Common ct = c;
    ct.trace = ct.trace_dump = true;
    swg::ProbeResult r;
    if (!run(pb, variants[0], ct, 1, 1, false, &r, &err)) { std::fprintf(stderr, "swg-exec: %s\n", err.c_str()); return 1; }
    std::FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "swg-exec: cannot write %s\n", out_path.c_str()); return 2; }
    std::fprintf(f, "# swg-exec trace | variant %s | libswg %s | producers: rank of the task that wrote the version read, -1 = version at sweep start, -2 = not read\n",
                 variants[0].text.c_str(), SWG_BUILD_ID);
    std::fprintf(f, "sweep\tindex\trank\tk\tkx\tky\tflags\tstart_x\tstart_y\tend_x\tend_y\n");
    for (size_t i = 0; i + 11 <= r.trace_dump.size(); i += 11) {
      for (int k = 0; k < 11; ++k) std::fprintf(f, "%s%d", k ? "\t" : "", r.trace_dump[i + static_cast<size_t>(k)]);
      std::fputc('\n', f);
    }
    if (std::fclose(f) != 0) return 2;
    std::printf("trace: %zu tasks written, %lld reads compared with the serial audit, %lld mismatches\n", r.trace_dump.size() / 11,
                static_cast<long long>(r.trace_reads), static_cast<long long>(r.trace_mismatches));
    return r.trace_mismatches == 0 ? 0 : 1;
  }

  if (cmd == "aba") {
    if (variants.empty()) return usage();
    Problem pa = pb, pg = pb;
    pg.general = true;
    swg::ProbeResult ra, rb;
    if (!run(pa, ref, c, c.iterations, 1, false, &ra, &err) || !run(pg, ref, c, c.iterations, 1, false, &rb, &err)) {
      std::fprintf(stderr, "swg-exec: reference run failed: %s\n", err.c_str());
      return 1;
    }
    auto same = [](const swg::ProbeResult& x, const swg::ProbeResult& y) {
      return x.state.size() == y.state.size() && std::memcmp(x.state.data(), y.state.data(), x.state.size() * 4) == 0 &&
             std::memcmp(x.counters, y.counters, sizeof x.counters) == 0;
    };
    bool all_ok = true;
    std::string j = header_json("aba", pb, c) + ",\"general_kind\":" + jstr(pb.spec.kind) + ",\"reference\":{\"a_state_crc\":" + jstr(hex32(ra.state_crc)) +
                    ",\"b_state_crc\":" + jstr(hex32(rb.state_crc)) + "},\"variants\":[";
    for (size_t i = 0; i < variants.size(); ++i) {
      swg::ProbeResult a1, b1, a2;
      std::string e;
      const bool ran = run(pa, variants[i], c, c.iterations, 1, false, &a1, &e) && run(pg, variants[i], c, c.iterations, 1, false, &b1, &e) &&
                       run(pa, variants[i], c, c.iterations, 1, false, &a2, &e);
      const bool pass = ran && same(a1, ra) && same(b1, rb) && same(a2, ra);
      all_ok = all_ok && pass;
      j += std::string(i ? "," : "") + "{\"variant\":" + jstr(variants[i].text) + ",\"pass\":" + (pass ? "true" : "false") + ",\"error\":" + jstr(e) +
           ",\"a1_last_iteration_s\":" + jnum(ran ? iteration_wall(a1, c.iterations) : 0.0) + ",\"b_last_iteration_s\":" +
           jnum(ran ? iteration_wall(b1, c.iterations) : 0.0) + ",\"a2_last_iteration_s\":" + jnum(ran ? iteration_wall(a2, c.iterations) : 0.0) + "}";
      std::printf("%-44s %s  A %.3f ms  B %.3f ms  A again %.3f ms%s%s\n", variants[i].text.c_str(), pass ? "ok" : "FAIL",
                  ran ? 1e3 * iteration_wall(a1, c.iterations) : 0.0, ran ? 1e3 * iteration_wall(b1, c.iterations) : 0.0,
                  ran ? 1e3 * iteration_wall(a2, c.iterations) : 0.0, e.empty() ? "" : " — ", e.c_str());
    }
    j += std::string("],\"all_pass\":") + (all_ok ? "true" : "false") + "}\n";
    if (!write_json(json_path, j)) return 2;
    std::printf("aba: %s\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
  }

  if (cmd == "profile") {
    // per-level wall of the reference executor (forced sync after each level, first iteration)
    const Variant lv = variants[0];
    swg::ProbeResult warmup, r;
    if (!run(pb, lv, c, 1, 1, false, &warmup, &err) || !run(pb, lv, c, 1, 1, true, &r, &err)) { std::fprintf(stderr, "swg-exec: %s\n", err.c_str()); return 1; }
    std::string j = header_json("profile", pb, c) + ",\"variant\":" + jstr(lv.text) + ",\"sweeps\":[";
    for (int s = 1; s <= 4; ++s) {
      std::vector<double> t, per_task;
      double sum = 0.0;
      int64_t tasks = 0;
      for (const auto& l : r.levels)
        if (l.sweep == s) {
          t.push_back(l.seconds);
          sum += l.seconds;
          tasks += l.width;
          per_task.push_back(l.seconds / std::max(1, l.width));
        }
      std::vector<double> sorted = t;
      std::sort(sorted.begin(), sorted.end());
      const double p95 = sorted.empty() ? 0.0 : sorted[std::min(sorted.size() - 1, sorted.size() * 95 / 100)];
      j += std::string(s > 1 ? "," : "") + "{\"sweep\":" + std::to_string(s) + ",\"levels\":" + std::to_string(t.size()) + ",\"tasks_per_case\":" +
           std::to_string(tasks) + ",\"sum_s\":" + jnum(sum) + ",\"level_s\":{\"min\":" + jnum(sorted.empty() ? 0.0 : sorted.front()) + ",\"median\":" +
           jnum(median(t)) + ",\"p95\":" + jnum(p95) + ",\"max\":" + jnum(sorted.empty() ? 0.0 : sorted.back()) + "}}";
      std::printf("sweep %d: %zu levels, level wall min %.2f median %.2f p95 %.2f max %.2f us, sum %.3f ms\n", s, t.size(),
                  1e6 * (sorted.empty() ? 0.0 : sorted.front()), 1e6 * median(t), 1e6 * p95, 1e6 * (sorted.empty() ? 0.0 : sorted.back()), 1e3 * sum);
    }
    j += "]}\n";
    return write_json(json_path, j) ? 0 : 2;
  }

  if (cmd == "bench") {
    if (variants.size() < 1) return usage();
    const size_t nv = variants.size();
    const std::string smi_gpu = shell("nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null");
    const std::string smi_apps = shell("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null");
    const double util = std::atof(smi_gpu.c_str());
    // warm-up: one run of every variant, discarded (module load, first touch)
    std::vector<swg::ProbeResult> warm(nv);
    std::vector<uint32_t> crc(nv, 0);
    std::vector<double> cold_create(nv, 0.0), cold_sweep(nv, 0.0), cold_iter1(nv, 0.0);
    for (size_t i = 0; i < nv; ++i) {
      if (!run(pb, variants[i], c, steady + 1, 1, false, &warm[i], &err)) { std::fprintf(stderr, "swg-exec: %s: %s\n", variants[i].text.c_str(), err.c_str()); return 1; }
      crc[i] = warm[i].state_crc;
      // first use of this variant's kernels in the process (the first variant also creates the context)
      cold_create[i] = warm[i].t_backend_created - warm[i].t_probe_state_built;
      cold_sweep[i] = warm[i].t_first_sweep_done - warm[i].t_first_sweep_start;
      cold_iter1[i] = iteration_wall(warm[i], 1);
    }
    bool same_bytes = true;
    for (size_t i = 1; i < nv; ++i)
      same_bytes = same_bytes && warm[i].state.size() == warm[0].state.size() && std::memcmp(warm[i].state.data(), warm[0].state.data(), warm[0].state.size() * 4) == 0;
    // setup:      the pre-registered charge — graph creation, transposes, graph node updates
    // setup_full: EVERYTHING a solve pays once with this variant (critic 2026-12-05): backend create (arena,
    //             table uploads, graph creation, transposes) + what the first iteration costs beyond a steady
    //             one (first-use loads, a graph's first-launch upload). Both sides of a ratio are charged alike.
    std::vector<std::vector<double>> t(nv), setup(nv), setup_full(nv);
    std::vector<int32_t> launches(nv, 0);
    const std::string load_before = shell("cat /proc/loadavg 2>/dev/null");
    for (int r = 0; r < rounds; ++r)
      for (size_t k = 0; k < nv; ++k) {
        const size_t i = (k + static_cast<size_t>(r)) % nv;  // rotated order: every variant sees every position
        swg::ProbeResult res;
        if (!run(pb, variants[i], c, steady + 1, 1, false, &res, &err)) { std::fprintf(stderr, "swg-exec: %s: %s\n", variants[i].text.c_str(), err.c_str()); return 1; }
        if (res.state_crc != crc[i]) same_bytes = false;
        std::vector<double> its;
        for (int32_t it = 2; it <= steady + 1; ++it) its.push_back(iteration_wall(res, it));  // iteration 1 discarded
        t[i].push_back(median(its));
        setup[i].push_back(res.backend.seconds_graph_build + res.backend.seconds_transpose + res.backend.seconds_graph_update);
        {
          const double once = (res.t_backend_created - res.t_probe_state_built) + (iteration_wall(res, 1) - median(its));
          setup_full[i].push_back(once > 0.0 ? once : 0.0);
        }
        launches[i] = iteration_launches(res, steady + 1);
        { const double ctx = warm[i].backend.seconds_context; warm[i].backend = res.backend; warm[i].backend.seconds_context = ctx; }
      }
    const std::string smi_gpu_after = shell("nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null");
    const std::string load_after = shell("cat /proc/loadavg 2>/dev/null");
    std::string j = header_json("bench", pb, c) + ",\"rounds\":" + std::to_string(rounds) + ",\"steady_iterations_per_run\":" + std::to_string(steady) +
                    ",\"reuse_count\":" + std::to_string(reuse) + ",\"protocol\":\"warm-up run of every variant discarded; per round every variant runs once "
                    "(fresh backend, iteration 1 discarded, median of the steady iterations), order rotated by one per round; ratios are paired per round "
                    "against the first variant; interval = distribution-free 95 % order-statistic interval of the median\"" +
                    ",\"host_loadavg_before\":" + jstr(load_before) + ",\"host_loadavg_after\":" + jstr(load_after) +
                    ",\"gpu_before\":" + jstr(smi_gpu) + ",\"gpu_compute_apps_before\":" + jstr(smi_apps) + ",\"gpu_after\":" + jstr(smi_gpu_after) +
                    ",\"gpu_utilization_before_percent\":" + jnum(util) + ",\"bytes_identical_across_variants\":" + (same_bytes ? "true" : "false") +
                    ",\"sweeps\":" + sweeps_json(warm[0]) + ",\"variants\":[";
    std::printf("%-40s %10s %10s %10s  %8s  %-19s %9s %8s\n", "variant", "median ms", "min ms", "max ms", "ratio", "95% interval", "setup ms", "launches");
    for (size_t i = 0; i < nv; ++i) {
      std::vector<double> ratio, charged_ratio, full_ratio;
      for (int r = 0; r < rounds; ++r) {
        const size_t ur = static_cast<size_t>(r);
        ratio.push_back(t[i][ur] / t[0][ur]);
        // setup that the reference does not have (graph creation, transposes) charged over the reuse count
        charged_ratio.push_back((t[i][ur] + setup[i][ur] / reuse) / (t[0][ur] + setup[0][ur] / reuse));
        full_ratio.push_back((t[i][ur] + setup_full[i][ur] / reuse) / (t[0][ur] + setup_full[0][ur] / reuse));
      }
      double lo = 0, hi = 0, clo = 0, chi = 0, flo = 0, fhi = 0;
      median_ci(ratio, &lo, &hi);
      median_ci(charged_ratio, &clo, &chi);
      median_ci(full_ratio, &flo, &fhi);
      const double med = median(t[i]), mn = *std::min_element(t[i].begin(), t[i].end()), mx = *std::max_element(t[i].begin(), t[i].end());
      j += std::string(i ? "," : "") + "{\"variant\":" + jstr(variants[i].text) + ",\"iteration_wall_s\":{\"median\":" + jnum(med) + ",\"min\":" + jnum(mn) +
           ",\"max\":" + jnum(mx) + ",\"samples\":[";
      for (size_t r = 0; r < t[i].size(); ++r) j += (r ? "," : "") + jnum(t[i][r]);
      j += "]},\"setup_s_samples\":[";
      for (size_t r = 0; r < setup[i].size(); ++r) j += (r ? "," : "") + jnum(setup[i][r]);
      j += "],\"setup_full_s_samples\":[";
      for (size_t r = 0; r < setup_full[i].size(); ++r) j += (r ? "," : "") + jnum(setup_full[i][r]);
      j += "],\"first_use\":{\"create_s\":" + jnum(cold_create[i]) + ",\"context_s\":" + jnum(warm[i].backend.seconds_context) + ",\"first_sweep_s\":" +
           jnum(cold_sweep[i]) + ",\"first_iteration_s\":" + jnum(cold_iter1[i]) + "}";
      j += ",\"ratio_vs_first\":{\"median\":" + jnum(median(ratio)) + ",\"ci95_lo\":" + jnum(lo) + ",\"ci95_hi\":" + jnum(hi) +
           "},\"ratio_vs_first_setup_charged\":{\"median\":" + jnum(median(charged_ratio)) + ",\"ci95_lo\":" + jnum(clo) + ",\"ci95_hi\":" + jnum(chi) +
           "},\"ratio_vs_first_fully_charged\":{\"median\":" + jnum(median(full_ratio)) + ",\"ci95_lo\":" + jnum(flo) + ",\"ci95_hi\":" + jnum(fhi) +
           "},\"setup_full_s_median\":" + jnum(median(setup_full[i])) + ",\"setup_extra_s_median\":" + jnum(median(setup[i])) + ",\"launches_per_iteration\":" + std::to_string(launches[i]) + ",\"state_crc\":" +
           jstr(hex32(crc[i])) + ",\"backend\":" + report_json(warm[i].backend) + "}";
      std::printf("%-40s %10.4f %10.4f %10.4f  %8.4f  [%7.4f, %7.4f] %9.3f %8d\n", variants[i].text.c_str(), 1e3 * med, 1e3 * mn, 1e3 * mx, median(ratio),
                  lo, hi, 1e3 * median(setup[i]), launches[i]);
    }
    j += "]}\n";
    std::printf("bytes identical across variants: %s; gpu utilization before the series: %.0f %%\n", same_bytes ? "yes" : "NO", util);
    if (!write_json(json_path, j)) return 2;
    return same_bytes ? 0 : 1;
  }
  return usage();
}
