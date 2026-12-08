// Batch and measurement tool of lane m1a-transport: the solve of a capsule for B cases at once.
//   m1a_batch <capsule.swgc> [--backend cpu|cuda] [--batch B] [--singles] [--force N] [--json file]
// Case 0 is the captured state; case c > 0 is the captured state with AC2 (and AC1) multiplied by a
// fixed factor (distinct states on the same frozen tables; they converge after different numbers of
// iterations, so the per-case retirement is exercised).
// --singles: every case is solved again alone (B = 1, a fresh executor) and its final AC2, device
//   columns and iteration log must equal the batch's bytes ("B=8 = 8 singles").
// Measured [M]: timeline from the process origin (SWG_T0_NS of the launcher when given) to the first
// executing sweep (S1), wall per iteration, launches per iteration, arena table, late arena requests,
// host allocations inside the iteration loop (R1), transfers.
// Exit 0 = ok, 1 = a check failed, 2 = usage/setup.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "capsule/crc32.h"
#include "point/tlockstep.h"

namespace {
std::atomic<unsigned long long> g_news{0};
}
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

double g_origin = 0.0;
double realtime() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
double since_origin() { return realtime() - g_origin; }
std::string num(double v) {
  char b[40];
  std::snprintf(b, sizeof b, "%.6f", v);
  return b;
}

// exact binary fractions would give exactly scaled solutions; these do not
const float kFactor[8] = {1.0f, 0.3f, 0.01f, 2.7f, 0.1f, 1.7f, 0.003f, 0.55f};

struct CaseResult {
  std::vector<swg::real> ac2, cols;
  std::vector<swg::TIterRecord> log;
  uint32_t crc = 0;
};

struct RunOut {
  std::vector<CaseResult> cases;
  swg::TExecReport rep;
  std::vector<double> iter_seconds;
  std::vector<unsigned long long> iter_launches;
  double t_exec_created = 0, t_uploaded = 0, t_first_sweep_start = 0, t_first_sweep_done = 0, t_solve_done = 0;
  unsigned long long news_in_loop = 0;
  unsigned long long counters[swg::kTNumCounters] = {};
};

struct RunOpts {
  std::string backend = "cpu";
  std::string executor = "levels";
  std::string mapping = "cta";
  std::string layout = "dir";
  int32_t device = 0;
  int32_t max_slots = 0;
  int force = 0;
  bool enable_ab_split = false;
};

bool run(const swg::TInput& in, const swg::TTables& tab, const RunOpts& ro, const std::vector<int>& which, RunOut* out,
         std::string* err) {
  const int32_t ncase = static_cast<int32_t>(which.size());
  const bool ac1 = in.nstatc == 1;
  std::unique_ptr<swg::TExec> ex = swg::make_texec(ro.backend, err);
  if (!ex) return false;
  swg::TExecSpec spec;
  spec.ncase = ncase;
  spec.tab = &tab;
  spec.spcsig = in.spcsig;
  spec.ac1 = ac1;
  spec.max_scatter = 0;
  spec.executor = ro.executor;
  spec.mapping = ro.mapping;
  spec.layout = ro.layout;
  spec.layout_freq = (ro.layout == "freq");
  spec.device_ordinal = ro.device;
  spec.max_slots = ro.max_slots;
  spec.enable_ab_split = ro.enable_ab_split;
  spec.budget_bytes = swg::transport_budget_bytes(ncase, in.mcgrd, in.nbins(), ac1);
  if (!ex->create(spec, err)) return false;
  out->t_exec_created = since_origin();
  const size_t n = static_cast<size_t>(in.mcgrd) * static_cast<size_t>(in.nbins());
  std::vector<swg::real> cols, a2(n), a1(ac1 ? n : 0);
  swg::extract_cols(in, in.compda, &cols);
  for (int32_t c = 0; c < ncase; ++c) {
    const float f = kFactor[which[static_cast<size_t>(c)] % 8];
    for (size_t i = 0; i < n; ++i) a2[i] = in.ac2[i] * f;
    if (ac1)
      for (size_t i = 0; i < n; ++i) a1[i] = in.ac1[i] * f;
    if (!ex->upload_state(c, a2.data(), ac1 ? a1.data() : nullptr, err) || !ex->upload_cols(c, cols.data(), err)) return false;
  }
  out->t_uploaded = since_origin();
  swg::TSolveConfig cfg;
  cfg.force_iterations = ro.force;
  swg::TSolver solver(in, tab, ex.get(), cfg, ncase);
  out->iter_seconds.reserve(static_cast<size_t>(in.itermx + ro.force) + 1);
  out->iter_launches.reserve(static_cast<size_t>(in.itermx + ro.force) + 1);
  if (!solver.begin(err)) return false;
  const unsigned long long news0 = g_news.load();
  bool first = true;
  while (!solver.all_finished()) {
    const double t0 = since_origin();
    const unsigned long long l0 = ex->launches();
    if (!solver.begin_iteration(err)) return false;
    for (int s = 0; s < 4; ++s) {
      if (first && s == 0) out->t_first_sweep_start = since_origin();
      if (!solver.sweep(s, err)) return false;
      if (first && s == 0) out->t_first_sweep_done = since_origin();
    }
    if (!solver.end_iteration(err)) return false;
    first = false;
    out->iter_seconds.push_back(since_origin() - t0);
    out->iter_launches.push_back(ex->launches() - l0);
  }
  out->news_in_loop = g_news.load() - news0;
  out->t_solve_done = since_origin();
  out->cases.resize(static_cast<size_t>(ncase));
  for (int32_t c = 0; c < ncase; ++c) {
    CaseResult& r = out->cases[static_cast<size_t>(c)];
    r.ac2.resize(n);
    r.cols.resize(static_cast<size_t>(swg::kNumCols) * static_cast<size_t>(in.mcgrd));
    if (!ex->download_state(c, r.ac2.data(), nullptr, r.cols.data(), err)) return false;
    r.log = solver.log(c);
    r.crc = swg::crc32_update(0, r.ac2.data(), r.ac2.size() * sizeof(swg::real));
    r.crc = swg::crc32_update(r.crc, r.cols.data(), r.cols.size() * sizeof(swg::real));
  }
  ex->counters(out->counters, err);
  out->rep = ex->report();
  ex->destroy();
  return true;
}

bool same_log(const std::vector<swg::TIterRecord>& a, const std::vector<swg::TIterRecord>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i].iter != b[i].iter || a[i].iaccur != b[i].iaccur || a[i].wetgrd != b[i].wetgrd || std::memcmp(&a[i].accur, &b[i].accur, 4) != 0 ||
        a[i].stop != b[i].stop)
      return false;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  g_origin = realtime();
  if (const char* t0 = std::getenv("SWG_T0_NS")) {  // launcher's `date +%s%N` taken before exec
    const double v = std::strtod(t0, nullptr) * 1e-9;
    if (v > 0.0 && v <= g_origin) g_origin = v;
  }
  const double t_main = since_origin();
  if (argc < 2) {
    std::fprintf(stderr, "usage: m1a_batch <capsule> [--backend cpu|cuda] [--batch B] [--singles] [--force N] [--json file]\n");
    return 2;
  }
  RunOpts ro;
  std::string json;
  int batch = 1;
  bool singles = false;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--backend") ro.backend = next();
    else if (a == "--executor") ro.executor = next();
    else if (a == "--mapping") ro.mapping = next();
    else if (a == "--layout") ro.layout = next();
    else if (a == "--device") ro.device = std::atoi(next());
    else if (a == "--max-slots") ro.max_slots = std::atoi(next());
    else if (a == "--batch") batch = std::atoi(next());
    else if (a == "--singles") singles = true;
    else if (a == "--force") ro.force = std::atoi(next());
    else if (a == "--enable-ab-split") ro.enable_ab_split = true;
    else if (a == "--json") json = next();
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (batch < 1) {
    std::fprintf(stderr, "batch must be >= 1\n");
    return 2;
  }
  std::string err, why;
  swg::Capsule cap;
  if (!cap.load(argv[1], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  swg::CapsuleSource src(cap);
  swg::TInput in;
  swg::TTables tab;
  if (!swg::load_tinput(src, &in, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  if (!swg::transport_admissible(in, &why)) {
    std::fprintf(stderr, "not admissible: %s\n", why.c_str());
    return 2;
  }
  const double t_loaded = since_origin();
  if (!swg::build_tables(in, swg::TBuildOptions(), &tab, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  const double t_tables = since_origin();
  std::vector<int> all;
  for (int c = 0; c < batch; ++c) all.push_back(c);
  RunOut b;
  if (!run(in, tab, ro, all, &b, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  int64_t single_mismatch = 0;
  int distinct_iters = 0;
  std::string single_note;
  if (singles) {
    for (int c = 0; c < batch; ++c) {
      RunOut s;
      if (!run(in, tab, ro, std::vector<int>{c}, &s, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
      }
      const CaseResult& x = b.cases[static_cast<size_t>(c)];
      const CaseResult& y = s.cases[0];
      const bool same = x.ac2.size() == y.ac2.size() && std::memcmp(x.ac2.data(), y.ac2.data(), x.ac2.size() * sizeof(swg::real)) == 0 &&
                        std::memcmp(x.cols.data(), y.cols.data(), x.cols.size() * sizeof(swg::real)) == 0 && same_log(x.log, y.log);
      if (!same) {
        ++single_mismatch;
        if (single_note.empty()) single_note = "case " + std::to_string(c) + " differs from its single solve";
      }
    }
  }
  {
    std::vector<size_t> seen;
    for (const auto& c : b.cases) {
      bool have = false;
      for (size_t v : seen) have = have || v == c.log.size();
      if (!have) seen.push_back(c.log.size());
    }
    distinct_iters = static_cast<int>(seen.size());
  }
  const uint64_t budget = swg::transport_budget_bytes(batch, in.mcgrd, in.nbins(), in.nstatc == 1);
  std::string j = "{\"backend\":\"" + ro.backend + "\",\"executor\":\"" + ro.executor + "\",\"mapping\":\"" + ro.mapping + "\",\"layout\":\"" +
                  ro.layout + "\",\"batch\":" + std::to_string(batch) + ",\"force\":" + std::to_string(ro.force) + ",\"grid\":{\"mcgrd\":" +
                  std::to_string(in.mcgrd) + ",\"mdc\":" + std::to_string(in.mdc) + ",\"msc\":" + std::to_string(in.msc) + ",\"nstatc\":" +
                  std::to_string(in.nstatc) + ",\"propsc\":" + std::to_string(in.propsc) + "}";
  j += ",\"cases\":[";
  for (size_t c = 0; c < b.cases.size(); ++c) {
    char f[32];
    std::snprintf(f, sizeof f, "%.9g", static_cast<double>(kFactor[c % 8]));
    j += (c ? "," : "") + std::string("{\"factor\":") + f + ",\"iterations\":" + std::to_string(b.cases[c].log.size()) + ",\"crc\":" +
         std::to_string(b.cases[c].crc) + "}";
  }
  j += "],\"distinct_iteration_counts\":" + std::to_string(distinct_iters);
  j += ",\"singles\":" + std::string(singles ? "true" : "false") + ",\"single_mismatch\":" + std::to_string(single_mismatch) + ",\"single_note\":\"" +
       single_note + "\"";
  j += ",\"timeline_s\":{\"main\":" + num(t_main) + ",\"case_loaded\":" + num(t_loaded) + ",\"tables_proven\":" + num(t_tables) + ",\"exec_created\":" +
       num(b.t_exec_created) + ",\"uploaded\":" + num(b.t_uploaded) + ",\"first_sweep_start\":" + num(b.t_first_sweep_start) +
       ",\"first_sweep_done\":" + num(b.t_first_sweep_done) + ",\"solve_done\":" + num(b.t_solve_done) + "}";
  j += ",\"iteration_seconds\":[";
  for (size_t i = 0; i < b.iter_seconds.size(); ++i) j += (i ? "," : "") + num(b.iter_seconds[i]);
  j += "],\"iteration_launches\":[";
  for (size_t i = 0; i < b.iter_launches.size(); ++i) j += (i ? "," : "") + std::to_string(b.iter_launches[i]);
  j += "],\"host_allocations_in_loop\":" + std::to_string(b.news_in_loop);
  j += ",\"budget_bytes\":" + std::to_string(budget) + ",\"arena_bytes\":" + std::to_string(b.rep.arena_bytes) + ",\"arena_allocations\":" +
       std::to_string(b.rep.arena_allocations) + ",\"arena_late_requests\":" + std::to_string(b.rep.arena_late_requests);
  j += ",\"counters\":[";
  for (int i = 0; i < swg::kTNumCounters; ++i) j += (i ? "," : "") + std::to_string(b.counters[i]);
  j += "],\"exec\":" + swg::texec_report_json(b.rep) + ",\"arena_table\":\"";
  for (char ch : b.rep.arena_table) {
    if (ch == '\n') j += "\\n";
    else if (ch == '"' || ch == '\\') { j += '\\'; j += ch; }
    else j += ch;
  }
  j += "\"}";
  std::printf("%s\n", j.c_str());
  if (!json.empty()) {
    std::FILE* f = std::fopen(json.c_str(), "w");
    if (!f) return 2;
    std::fprintf(f, "%s\n", j.c_str());
    std::fclose(f);
  }
  const bool ok = single_mismatch == 0 && b.news_in_loop == 0 && b.rep.arena_late_requests == 0 &&
                  b.rep.arena_bytes <= budget;
  return ok ? 0 : 1;
}
