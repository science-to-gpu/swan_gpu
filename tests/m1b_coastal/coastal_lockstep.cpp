// V2 of lane m1b-coastal-core: the whole coastal solve of a capsule through TSolver (unchanged) on a coastal
// executor (CExec), and
//   lockstep mode (a savepoint file given): after every sweep AC2 and the whole COMPDA table (every column the
//     solve owns or keeps, ADDDIS columns and QB included; QB only Q1-masked for ISURF = 0) are compared bit for
//     bit with the instrumented oracle's sweep state; after every iteration iter.AC2/iter.COMPDA, the SWSTPC
//     convergence record (iter.conv, iter.log) and the SWSTPC arrays before (iter.stpc.in.*) and after
//     (iter.HSAC0..TMDIFC) the convergence step. Free-running, or --resync (every sweep starts from the oracle's
//     state, ADDDIS columns included).
//   batch mode (--batch B): B cases with distinct initial spectra (factors) on the same tables; --singles: every
//     case solved alone must give the same bytes (AC2, columns, ADDDIS columns, iteration log, coastal counters);
//     --active-odd: only the odd slots are active — the even slots must stay untouched (active_cases[]).
// R1 witness: operator new is counted; none may happen inside the iteration loop.
// Usage: coastal_lockstep <capsule> [<sp.swgsp>] [--backend cpu|cuda] [--executor E] [--mapping M]
//          [--order levels|serial|shuffled|topo] [--seed N] [--resync] [--batch B] [--singles] [--active-odd] [--json f]
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <tuple>
#include <vector>

#include "capsule/crc32.h"
#include "point/coastal_case.h"
#include "point/coastal_exec.h"
#include "point/swgsp.h"
#include "point/tlockstep.h"
#include "point/tsolve.h"

// counting replacement of the global operator new/delete (R1 witness): malloc/free underneath by design
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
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

namespace swg {
namespace {

// not exact binary fractions, close to 1 (the witnessed regime of the fixtures)
const float kFactor[8] = {1.0f, 0.9f, 1.1f, 0.8f, 1.2f, 0.95f, 1.05f, 0.7f};

struct Opts {
  std::string backend = "cpu", executor = "levels", mapping = "cta", order = "levels";
  uint32_t seed = 1;
  bool resync = false, singles = false, active_odd = false;
  int32_t batch = 0, device = 0, max_report = 8;
};

std::string hex(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  char b[48];
  std::snprintf(b, sizeof b, "%.9g (0x%08x)", static_cast<double>(f), u);
  return b;
}

int64_t nonfinite(const float* a, size_t n) {
  int64_t b = 0;
  const uint32_t* u = reinterpret_cast<const uint32_t*>(a);
  for (size_t i = 0; i < n; ++i) b += (u[i] & 0x7f800000u) == 0x7f800000u;
  return b;
}

struct Run {
  const CInput& in;
  const TTables& tab;
  const CTables& ct;
  std::unique_ptr<CExec> ex;
  std::unique_ptr<TSolver> solver;
  int32_t ncase = 1;
  Run(const CInput& i, const TTables& t, const CTables& c) : in(i), tab(t), ct(c) {}

  bool create(const Opts& o, int32_t n, std::string* err) {
    ncase = n;
    ex = make_cexec(o.backend, false, err);
    if (!ex) return false;
    TExecSpec spec;
    spec.ncase = n;
    spec.tab = &tab;
    spec.spcsig = in.t.spcsig;
    spec.executor = o.backend == "cuda" ? o.executor : "levels";
    spec.mapping = o.mapping;
    spec.device_ordinal = o.device;
    spec.seed = o.seed;
    spec.budget_bytes = coastal_budget_bytes(n, in.t.mcgrd, in.t.mdc, in.t.msc, ct.cp.nx, ct.ws_reals, tab.max_width);
    return ex->create_coastal(spec, ct, err);
  }
  bool solver_begin(const Opts& o, const std::vector<int32_t>& active, std::string* err) {
    TSolveConfig cfg;
    cfg.seed = o.seed;
    cfg.order = o.order == "serial" ? kOrderSerial : o.order == "shuffled" ? kOrderShuffled : o.order == "topo" ? kOrderTopo : kOrderLevels;
    cfg.initial_active = active;
    solver.reset(new TSolver(in.t, tab, ex.get(), cfg, ncase));
    return solver->begin(err);
  }
  // COMPDA of case c as the oracle holds it: TSolver::materialize, then the ADDDIS columns (their last writers)
  bool compda(int32_t c, std::vector<real>* ac2, std::vector<float>* cd, std::string* err) {
    const size_t np = static_cast<size_t>(in.t.mcgrd), nb = static_cast<size_t>(in.t.nbins()), ncm = static_cast<size_t>(in.t.mcmvar);
    std::vector<real> devcols(static_cast<size_t>(kNumCols) * np), xc(static_cast<size_t>(ct.cp.nx > 0 ? ct.cp.nx : 1) * np);
    ac2->resize(np * nb);
    if (!ex->download_state(c, ac2->data(), nullptr, devcols.data(), err)) return false;
    cd->assign(in.t.compda, in.t.compda + np * ncm);
    solver->materialize(c, devcols.data(), solver->iters_begun(c), solver->iters_done(c), cd->data());
    if (solver->iters_begun(c) >= 1 && ct.cp.nx > 0) {
      if (!ex->download_xcols(c, xc.data(), err)) return false;
      for (int32_t x = 0; x < ct.cp.nx; ++x)
        std::memcpy(cd->data() + static_cast<size_t>(ct.xcol_j[static_cast<size_t>(x)] - 1) * np, xc.data() + static_cast<size_t>(x) * np,
                    np * sizeof(float));
    }
    return true;
  }
};

struct Rep {
  int32_t iterations_oracle = 0, iterations_run = 0;
  int64_t sweeps = 0, ac2_words = 0, ac2_mismatch = 0, compda_words = 0, compda_mismatch = 0, masked_q1 = 0;
  int64_t conv_checks = 0, conv_mismatch = 0, stpc_words = 0, stpc_mismatch = 0, record_errors = 0, nonfinite = 0, uncovered = 0;
  int64_t level_launches = 0;
  unsigned long long news_in_loop = 0;
  uint32_t final_crc = 0;
  unsigned long long counters[kTNumCounters] = {}, ccounters[kCNumCounters] = {};
  std::vector<float> accur;
  std::vector<std::string> first;
  TExecReport exec;
};

void note(Rep& R, const Opts& o, const std::string& s) {
  if (static_cast<int32_t>(R.first.size()) < o.max_report) R.first.push_back(s);
}

bool lockstep(const CInput& cin, const TTables& tab, const CTables& ct, const SpFile& sp, const Opts& o, Rep& R, std::string* err) {
  const TInput& in = cin.t;
  using Key = std::tuple<std::string, int32_t, int32_t>;
  std::map<Key, const SpRecord*> idx;
  for (const SpRecord& r : sp.records()) {
    if (r.isolve != 1 || r.cls == 2) continue;
    if (!idx.emplace(Key(r.name, r.iter, r.sweep), &r).second) {
      ++R.record_errors;
      note(R, o, "duplicate oracle record " + r.name);
    }
    if (r.name == "iter.log" && r.iter > R.iterations_oracle) R.iterations_oracle = r.iter;
  }
  const int32_t n_or = R.iterations_oracle;
  if (n_or == 0) {
    *err = "lockstep: no iteration records";
    return false;
  }
  auto find = [&](const std::string& n, int32_t it, int32_t sw) -> const SpRecord* {
    auto f = idx.find(Key(n, it, sw));
    return f == idx.end() ? nullptr : f->second;
  };
  static const char* const kStpc[8] = {"HSAC0", "HSAC1", "HSAC2", "SACC0", "SACC1", "SACC2", "HSDIFC", "TMDIFC"};
  const size_t np = static_cast<size_t>(in.mcgrd), nb = static_cast<size_t>(in.nbins()), ncm = static_cast<size_t>(in.mcmvar);
  // exact record set of every kind compared (missing / extra = record error)
  for (int32_t it = 1; it <= n_or; ++it) {
    for (int32_t sw = 1; sw <= 4; ++sw) {
      const SpRecord* a = find("sweep.AC2", it, sw);
      const SpRecord* c = find("sweep.COMPDA", it, sw);
      if (!a || !c || a->count() != static_cast<int64_t>(np * nb) || c->count() != static_cast<int64_t>(np * ncm)) {
        ++R.record_errors;
        note(R, o, "sweep state of iteration " + std::to_string(it) + " sweep " + std::to_string(sw) + " missing or malformed");
      }
    }
    for (const char* n : {"iter.AC2", "iter.COMPDA", "iter.conv", "iter.log"})
      if (!find(n, it, 0)) {
        ++R.record_errors;
        note(R, o, std::string("missing ") + n + " of iteration " + std::to_string(it));
      }
    for (const char* n : kStpc)
      for (const std::string pre : {"iter.stpc.in.", "iter."}) {
        const SpRecord* r = find(pre + n, it, 4);
        if (!r || r->dtype != 2 || r->count() != static_cast<int64_t>(np)) {
          ++R.record_errors;
          note(R, o, "missing or malformed " + pre + n + " of iteration " + std::to_string(it));
        }
      }
  }
  if (R.record_errors) {
    *err = "lockstep: the oracle record set is not exact (" + R.first.front() + ")";
    return false;
  }

  Run run(cin, tab, ct);
  if (!run.create(o, 1, err)) return false;
  std::vector<real> cols;
  extract_cols(in, in.compda, &cols);
  if (!run.ex->upload_state(0, in.ac2, nullptr, err) || !run.ex->upload_cols(0, cols.data(), err)) return false;
  if (!run.solver_begin(o, {}, err)) return false;
  TSolver& S = *run.solver;
  std::vector<float> want, wantc, cd;
  std::vector<real> ac2;
  auto upload_oracle = [&](int32_t it, int32_t sw) -> bool {
    if (!sp.read_f32(*find("sweep.AC2", it, sw), &want, err) || !sp.read_f32(*find("sweep.COMPDA", it, sw), &wantc, err)) return false;
    std::vector<real> oc, ox(static_cast<size_t>(ct.cp.nx > 0 ? ct.cp.nx : 1) * np);
    extract_cols(in, wantc.data(), &oc);
    for (int32_t x = 0; x < ct.cp.nx; ++x)
      std::memcpy(ox.data() + static_cast<size_t>(x) * np, wantc.data() + static_cast<size_t>(ct.xcol_j[static_cast<size_t>(x)] - 1) * np, np * 4);
    return run.ex->upload_state(0, want.data(), nullptr, err) && run.ex->upload_cols(0, oc.data(), err) &&
           (ct.cp.nx == 0 || run.ex->upload_xcols(0, ox.data(), err));
  };
  auto cmp_state = [&](const std::string& where, const SpRecord* ra, const SpRecord* rc) -> bool {
    if (!run.compda(0, &ac2, &cd, err)) return false;
    if (!sp.read_f32(*ra, &want, err) || !sp.read_f32(*rc, &wantc, err)) return false;
    const int64_t bg = nonfinite(ac2.data(), np * nb), bw = nonfinite(want.data(), np * nb);
    R.nonfinite += bg + bw;
    R.ac2_words += static_cast<int64_t>(np * nb);
    if (std::memcmp(ac2.data(), want.data(), np * nb * 4) != 0) {
      int64_t bad = 0;
      size_t fi = 0;
      for (size_t i = 0; i < np * nb; ++i)
        if (std::memcmp(&ac2[i], &want[i], 4) != 0) {
          if (!bad) fi = i;
          ++bad;
        }
      R.ac2_mismatch += bad;
      note(R, o, where + " AC2: point k=" + std::to_string(fi / nb + 1) + " bin " + std::to_string(fi % nb) + " got " + hex(ac2[fi]) + " want " +
                     hex(want[fi]) + "; " + std::to_string(bad) + " words differ");
    }
    for (size_t j = 0; j < ncm; ++j) {
      const float* g = cd.data() + j * np;
      const float* w = wantc.data() + j * np;
      if (static_cast<int32_t>(j) + 1 == in.jqb && in.isurf == 0) {  // quirk Q1 (ISURF = 0 only)
        for (size_t k = 0; k < np; ++k) R.masked_q1 += std::memcmp(&g[k], &w[k], 4) != 0;
        continue;
      }
      R.compda_words += static_cast<int64_t>(np);
      R.nonfinite += nonfinite(g, np) + nonfinite(w, np);
      if (std::memcmp(g, w, np * 4) == 0) continue;
      int64_t bad = 0;
      size_t fk = 0;
      for (size_t k = 0; k < np; ++k)
        if (std::memcmp(&g[k], &w[k], 4) != 0) {
          if (!bad) fk = k;
          ++bad;
        }
      R.compda_mismatch += bad;
      note(R, o, where + " COMPDA column " + std::to_string(j + 1) + ": point k=" + std::to_string(fk + 1) + " got " + hex(g[fk]) + " want " + hex(w[fk]) +
                     "; " + std::to_string(bad) + " points differ");
    }
    return true;
  };
  bool overrun = false;
  const unsigned long long news0 = g_news.load();
  unsigned long long news_solver = 0;  // allocations of the solver calls only (the comparison itself allocates)
  while (!S.all_finished()) {
    const int32_t it = S.iteration() + 1;
    if (it > n_or) {
      overrun = true;
      note(R, o, "iteration " + std::to_string(it) + ": the oracle stopped after " + std::to_string(n_or));
      break;
    }
    if (o.resync && it > 1 && !upload_oracle(it - 1, 4)) return false;
    unsigned long long n0 = g_news.load();
    if (!S.begin_iteration(err)) return false;
    news_solver += g_news.load() - n0;
    for (int s = 0; s < 4; ++s) {
      if (o.resync && s > 0 && !upload_oracle(it, s)) return false;
      n0 = g_news.load();
      if (!S.sweep(s, err)) return false;
      news_solver += g_news.load() - n0;
      ++R.sweeps;
      if (!cmp_state("iteration " + std::to_string(it) + " sweep " + std::to_string(s + 1), find("sweep.AC2", it, s + 1), find("sweep.COMPDA", it, s + 1)))
        return false;
    }
    // SWSTPC inputs: the convergence arrays the solve holds before the step
    const TConv before = S.conv(0);
    n0 = g_news.load();
    if (!S.end_iteration(err)) return false;
    news_solver += g_news.load() - n0;
    const TIterRecord& rec = S.log(0).back();
    R.accur.push_back(rec.accur);
    if (!cmp_state("iteration " + std::to_string(it) + " end", find("iter.AC2", it, 0), find("iter.COMPDA", it, 0))) return false;
    const TConv& after = S.conv(0);
    const std::vector<float>* bv[8] = {&before.hsac0, &before.hsac1, &before.hsac2, &before.sacc0, &before.sacc1, &before.sacc2, &before.hsdifc, &before.tmdifc};
    const std::vector<float>* av[8] = {&after.hsac0, &after.hsac1, &after.hsac2, &after.sacc0, &after.sacc1, &after.sacc2, &after.hsdifc, &after.tmdifc};
    for (int q = 0; q < 8; ++q)
      for (int ph = 0; ph < 2; ++ph) {
        const std::string nm = std::string(ph ? "iter." : "iter.stpc.in.") + kStpc[q];
        if (!sp.read_f32(*find(nm, it, 4), &want, err)) return false;
        const std::vector<float>& g = ph ? *av[q] : *bv[q];
        R.stpc_words += static_cast<int64_t>(np);
        R.nonfinite += nonfinite(want.data(), np) + nonfinite(g.data(), np);
        int64_t bad = 0;
        size_t fk = 0;
        for (size_t k = 0; k < np; ++k)
          if (std::memcmp(&g[k], &want[k], 4) != 0) {
            if (!bad) fk = k;
            ++bad;
          }
        if (bad) {
          R.stpc_mismatch += bad;
          note(R, o, "iteration " + std::to_string(it) + " " + nm + ": point k=" + std::to_string(fk + 1) + " got " + hex(g[fk]) + " want " + hex(want[fk]) +
                         "; " + std::to_string(bad) + " points differ");
        }
      }
    std::vector<float> cv, lg;
    if (!sp.read_f32(*find("iter.conv", it, 0), &cv, err) || !sp.read_f32(*find("iter.log", it, 0), &lg, err) || cv.size() != 6 || lg.size() != 5)
      return false;
    const float mine_cv[6] = {1.f, static_cast<float>(rec.iaccur), static_cast<float>(rec.wetgrd), rec.ratio, rec.accur, in.pnums[3]};
    const float mine_lg[5] = {static_cast<float>(it), rec.accur, in.pnums[3], in.pnums[20], 0.f};
    R.conv_checks += 11;
    int64_t bad = 0;
    for (int i = 0; i < 6; ++i) bad += std::memcmp(&cv[static_cast<size_t>(i)], &mine_cv[i], 4) != 0;
    for (int i = 0; i < 5; ++i) bad += std::memcmp(&lg[static_cast<size_t>(i)], &mine_lg[i], 4) != 0;
    if (bad) {
      R.conv_mismatch += bad;
      note(R, o, "iteration " + std::to_string(it) + " convergence: IACCUR " + std::to_string(rec.iaccur) + " WETGRD " + std::to_string(rec.wetgrd) +
                     " ACCUR " + hex(rec.accur) + ", oracle " + hex(cv[1]) + " / " + hex(cv[2]) + " / " + hex(cv[4]));
    }
  }
  (void)news0;
  R.news_in_loop = news_solver;
  R.iterations_run = S.iteration();
  if (!overrun && R.iterations_run != n_or) note(R, o, "stopped after " + std::to_string(R.iterations_run) + " iterations, the oracle after " + std::to_string(n_or));
  if (overrun || R.iterations_run != n_or) ++R.conv_mismatch;
  if (!run.compda(0, &ac2, &cd, err)) return false;
  if (in.isurf == 0) std::memset(cd.data() + static_cast<size_t>(in.jqb - 1) * np, 0, np * 4);
  R.final_crc = crc32_update(crc32_update(0, ac2.data(), np * nb * 4), cd.data(), np * ncm * 4);
  if (!run.ex->counters(R.counters, err) || !run.ex->coastal_counters(-1, R.ccounters, err)) return false;
  R.exec = run.ex->report();
  for (int s = 0; s < 4; ++s) R.level_launches += static_cast<int64_t>(R.iterations_run) * tab.sched[s].nlevels();
  std::string ferr;
  if (!S.finish(&ferr)) {
    R.uncovered = 1;
    note(R, o, ferr);
  }
  const std::string unc = coastal_uncovered_events(R.ccounters);
  if (!unc.empty()) {
    R.uncovered = 1;
    note(R, o, "coastal arm without a fixture: " + unc);
  }
  return true;
}

// ---- batch mode
struct CaseOut {
  std::vector<real> ac2, cols, xcols;
  std::vector<TIterRecord> log;
  unsigned long long cc[kCNumCounters] = {};
  uint32_t crc = 0;
};

bool solve_batch(const CInput& cin, const TTables& tab, const CTables& ct, const Opts& o, const std::vector<int32_t>& factors,
                 const std::vector<int32_t>& active, std::vector<CaseOut>* out, unsigned long long* news, TExecReport* rep, std::string* err) {
  const TInput& in = cin.t;
  const int32_t n = static_cast<int32_t>(factors.size());
  Run run(cin, tab, ct);
  if (!run.create(o, n, err)) return false;
  const size_t np = static_cast<size_t>(in.mcgrd), nb = static_cast<size_t>(in.nbins());
  std::vector<real> cols, a2(np * nb);
  extract_cols(in, in.compda, &cols);
  for (int32_t c = 0; c < n; ++c) {
    const float f = kFactor[factors[static_cast<size_t>(c)] % 8];
    for (size_t i = 0; i < np * nb; ++i) a2[i] = in.ac2[i] * f;
    if (!run.ex->upload_state(c, a2.data(), nullptr, err) || !run.ex->upload_cols(c, cols.data(), err)) return false;
  }
  if (!run.solver_begin(o, active, err)) return false;
  const unsigned long long n0 = g_news.load();
  while (!run.solver->all_finished()) {
    if (!run.solver->begin_iteration(err)) return false;
    for (int s = 0; s < 4; ++s)
      if (!run.solver->sweep(s, err)) return false;
    if (!run.solver->end_iteration(err)) return false;
  }
  *news = g_news.load() - n0;
  std::string ferr;
  if (!run.solver->finish(&ferr)) {
    *err = "batch solve: " + ferr;
    return false;
  }
  out->resize(static_cast<size_t>(n));
  for (int32_t c = 0; c < n; ++c) {
    CaseOut& r = (*out)[static_cast<size_t>(c)];
    r.ac2.resize(np * nb);
    r.cols.resize(static_cast<size_t>(kNumCols) * np);
    r.xcols.resize(static_cast<size_t>(ct.cp.nx) * np);
    if (!run.ex->download_state(c, r.ac2.data(), nullptr, r.cols.data(), err) || (ct.cp.nx && !run.ex->download_xcols(c, r.xcols.data(), err)) ||
        !run.ex->coastal_counters(c, r.cc, err))
      return false;
    r.log = run.solver->log(c);
    r.crc = crc32_update(crc32_update(crc32_update(0, r.ac2.data(), r.ac2.size() * 4), r.cols.data(), r.cols.size() * 4), r.xcols.data(),
                         r.xcols.size() * 4);
  }
  *rep = run.ex->report();
  return true;
}

bool same_case(const CaseOut& a, const CaseOut& b) {
  if (a.log.size() != b.log.size()) return false;
  for (size_t i = 0; i < a.log.size(); ++i)
    if (a.log[i].iaccur != b.log[i].iaccur || a.log[i].wetgrd != b.log[i].wetgrd || std::memcmp(&a.log[i].accur, &b.log[i].accur, 4) != 0 ||
        a.log[i].stop != b.log[i].stop)
      return false;
  return a.ac2 == b.ac2 && a.cols == b.cols && a.xcols == b.xcols && std::memcmp(a.cc, b.cc, sizeof a.cc) == 0;
}

std::string esc(const std::string& s) {
  std::string q;
  for (char ch : s) {
    if (ch == '"' || ch == '\\') q += '\\';
    if (ch == '\n') {
      q += "\\n";
      continue;
    }
    q += ch;
  }
  return q;
}

}  // namespace
}  // namespace swg

int main(int argc, char** argv) {
  using namespace swg;
  if (argc < 2) {
    std::fprintf(stderr, "usage: coastal_lockstep <capsule> [<sp.swgsp>] [options]\n");
    return 2;
  }
  Opts o;
  std::string spf, json;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--backend") o.backend = next();
    else if (a == "--executor") o.executor = next();
    else if (a == "--mapping") o.mapping = next();
    else if (a == "--order") o.order = next();
    else if (a == "--seed") o.seed = static_cast<uint32_t>(std::strtoul(next().c_str(), nullptr, 10));
    else if (a == "--resync") o.resync = true;
    else if (a == "--batch") o.batch = std::atoi(next().c_str());
    else if (a == "--singles") o.singles = true;
    else if (a == "--active-odd") o.active_odd = true;
    else if (a == "--device") o.device = std::atoi(next().c_str());
    else if (a == "--json") json = next();
    else if (i == 2 && a.size() > 0 && a[0] != '-') spf = a;
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (o.order != "levels" && o.backend != "cpu") {
    std::fprintf(stderr, "a task order needs the cpu backend\n");
    return 2;
  }
  std::string err, why;
  Capsule cap;
  if (!cap.load(argv[1], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  CapsuleSource src(cap);
  CInput in;
  TTables tab;
  CTables ct;
  if (!load_cinput(src, &in, &err) || !coastal_admissible(in, &why) || !build_tables(in.t, TBuildOptions(), &tab, &err) ||
      !build_coastal_tables(in, tab, &ct, &err)) {
    std::fprintf(stderr, "setup: %s%s\n", err.c_str(), why.c_str());
    return 2;
  }
  std::string j;
  bool ok = false;
  if (o.batch > 0) {
    std::vector<int32_t> f, act;
    for (int32_t c = 0; c < o.batch; ++c) {
      f.push_back(c);
      if (!o.active_odd || (c % 2) == 1) act.push_back(c);
    }
    std::vector<CaseOut> b;
    unsigned long long news = 0;
    TExecReport rep;
    if (!solve_batch(in, tab, ct, o, f, o.active_odd ? act : std::vector<int32_t>{}, &b, &news, &rep, &err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
    int64_t single_mismatch = 0, untouched_bad = 0, singles_run = 0;
    std::string single_note;
    const size_t np = static_cast<size_t>(in.t.mcgrd), nb = static_cast<size_t>(in.t.nbins());
    for (int32_t c = 0; c < o.batch; ++c) {
      const bool is_active = !o.active_odd || (c % 2) == 1;
      if (!is_active) {
        // an inactive slot keeps its upload: AC2 = factor * AC2(capsule), no iteration, no coastal counter
        const float fc = kFactor[c % 8];
        int64_t bad = 0;
        for (size_t i = 0; i < np * nb; ++i) {
          const real w = in.t.ac2[i] * fc;
          bad += std::memcmp(&b[static_cast<size_t>(c)].ac2[i], &w, 4) != 0;
        }
        for (int i = 0; i < kCNumCounters; ++i) bad += b[static_cast<size_t>(c)].cc[i] != 0;
        bad += !b[static_cast<size_t>(c)].log.empty();
        untouched_bad += bad;
        continue;
      }
      if (!o.singles) continue;
      // singles: only the first 8 distinct factors are re-solved alone (the batch repeats them every 8 slots)
      if (c >= 8 && !o.active_odd) {
        if (!same_case(b[static_cast<size_t>(c)], b[static_cast<size_t>(c % 8)])) {
          ++single_mismatch;
          if (single_note.empty()) single_note = "case " + std::to_string(c) + " differs from case " + std::to_string(c % 8);
        }
        continue;
      }
      std::vector<CaseOut> s;
      unsigned long long ns = 0;
      TExecReport rs;
      if (!solve_batch(in, tab, ct, o, std::vector<int32_t>{c}, {}, &s, &ns, &rs, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
      }
      ++singles_run;
      if (!same_case(b[static_cast<size_t>(c)], s[0])) {
        ++single_mismatch;
        if (single_note.empty()) single_note = "case " + std::to_string(c) + " differs from its single solve";
      }
    }
    std::string its;
    for (size_t c = 0; c < b.size(); ++c) its += (c ? "," : "") + std::to_string(b[c].log.size());
    const uint64_t budget = coastal_budget_bytes(o.batch, in.t.mcgrd, in.t.mdc, in.t.msc, ct.cp.nx, ct.ws_reals, tab.max_width);
    j = "{\"mode\":\"batch\",\"backend\":\"" + o.backend + "\",\"executor\":\"" + rep.executor + "\",\"mapping\":\"" + rep.mapping + "\",\"batch\":" +
        std::to_string(o.batch) + ",\"active_odd\":" + (o.active_odd ? "true" : "false") + ",\"iterations\":[" + its + "],\"singles_run\":" +
        std::to_string(singles_run) + ",\"single_mismatch\":" + std::to_string(single_mismatch) + ",\"single_note\":\"" + single_note +
        "\",\"inactive_untouched_violations\":" + std::to_string(untouched_bad) + ",\"host_allocations_in_loop\":" + std::to_string(news) +
        ",\"budget_bytes\":" + std::to_string(budget) + ",\"exec\":" + texec_report_json(rep) + "}";
    ok = single_mismatch == 0 && untouched_bad == 0 && news == 0 && rep.arena_late_requests == 0 && rep.arena_allocations == 1 &&
         rep.arena_bytes <= budget;
  } else {
    if (spf.empty()) {
      std::fprintf(stderr, "lockstep mode needs a savepoint file\n");
      return 2;
    }
    SpFile sp;
    if (!sp.open(spf, &err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 2;
    }
    Rep R;
    if (!lockstep(in, tab, ct, sp, o, R, &err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
    auto n = [](long long v) { return std::to_string(v); };
    const int64_t mism = R.ac2_mismatch + R.compda_mismatch + R.conv_mismatch + R.stpc_mismatch + R.record_errors + R.nonfinite + R.uncovered;
    j = "{\"mode\":\"lockstep\",\"backend\":\"" + o.backend + "\",\"executor\":\"" + R.exec.executor + "\",\"mapping\":\"" + R.exec.mapping +
        "\",\"order\":\"" + o.order + "\",\"seed\":" + n(o.seed) + ",\"resync\":" + (o.resync ? "true" : "false") + ",\"iterations_oracle\":" +
        n(R.iterations_oracle) + ",\"iterations_run\":" + n(R.iterations_run) + ",\"sweeps\":" + n(R.sweeps) + ",\"ac2_words\":" + n(R.ac2_words) +
        ",\"ac2_mismatch\":" + n(R.ac2_mismatch) + ",\"compda_words\":" + n(R.compda_words) + ",\"compda_mismatch\":" + n(R.compda_mismatch) +
        ",\"masked_q1\":" + n(R.masked_q1) + ",\"stpc_words\":" + n(R.stpc_words) + ",\"stpc_mismatch\":" + n(R.stpc_mismatch) + ",\"conv_checks\":" +
        n(R.conv_checks) + ",\"conv_mismatch\":" + n(R.conv_mismatch) + ",\"record_errors\":" + n(R.record_errors) + ",\"nonfinite\":" + n(R.nonfinite) +
        ",\"uncovered\":" + n(R.uncovered) + ",\"mismatches\":" + n(mism) + ",\"host_allocations_in_loop\":" + n(static_cast<long long>(R.news_in_loop)) +
        ",\"level_launches_expected\":" + n(R.level_launches) + ",\"final_crc\":" + n(R.final_crc) + ",\"accur\":[";
    for (size_t i = 0; i < R.accur.size(); ++i) {
      char b[32];
      std::snprintf(b, sizeof b, "%.2f", static_cast<double>(R.accur[i]));
      j += (i ? "," : "") + std::string(b);
    }
    j += "],\"counters\":[";
    for (int i = 0; i < kTNumCounters; ++i) j += (i ? "," : "") + n(static_cast<long long>(R.counters[i]));
    j += "],\"coastal_counters\":{";
    for (int i = 0; i < kCNumCounters; ++i) j += std::string(i ? ",\"" : "\"") + coastal_counter_name(i) + "\":" + n(static_cast<long long>(R.ccounters[i]));
    j += "},\"exec\":" + texec_report_json(R.exec) + ",\"first\":[";
    for (size_t i = 0; i < R.first.size(); ++i) j += (i ? ",\"" : "\"") + esc(R.first[i]) + "\"";
    j += "]}";
    ok = mism == 0 && R.news_in_loop == 0 && R.iterations_run == R.iterations_oracle && R.exec.arena_late_requests == 0;
  }
  std::printf("%s\n", j.c_str());
  if (!json.empty()) {
    std::FILE* f = std::fopen(json.c_str(), "w");
    if (!f) return 2;
    std::fprintf(f, "%s\n", j.c_str());
    std::fclose(f);
  }
  return ok ? 0 : 1;
}
