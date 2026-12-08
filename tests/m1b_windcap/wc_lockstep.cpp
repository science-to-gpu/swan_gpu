// V2 of lane m1b-wind-cap-sph: the whole stationary solve of a windcap deck (PRECOR iteration 1 included) on a
// chosen executor next to the instrumented oracle's recorded state. After every sweep AC2 and every COMPDA column
// are compared bit for bit (JQB masked under quirk Q1), after every iteration iter.AC2/iter.COMPDA and the
// convergence records. Modes: free-running, or --resync (every sweep starts from the oracle's state). --batch B runs
// B resident cases (identical inputs) and compares every case. --time: no comparison, timed free solve.
// --emit-ref/--emit-cand: SWGSP subsets (solve header + final iter.AC2/iter.COMPDA) for tools/swgcmp.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "point/swgsp.h"
#include "point/tsolve.h"
#include "point/windcap_exec.h"

using namespace swg;

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
std::string hex(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  char b[48];
  std::snprintf(b, sizeof b, "%.9g(0x%08x)", static_cast<double>(x), u);
  return b;
}

// SWGSP subset writer: file.header, solve.*, iter.opt(.names) of `src`, plus `extra` (name, iter, payload)
struct Extra {
  std::string name;
  int32_t iter;
  const SpRecord* shape_of;
  const float* data;
};
bool write_subset(const SpFile& src, const std::vector<Extra>& extra, int32_t final_iter, const std::string& path, std::string* err) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    if (err) *err = "cannot write " + path;
    return false;
  }
  int64_t seq = 0;
  auto put = [&](const SpRecord& r, const std::string& name, int32_t iter, const void* payload) {
    unsigned char h[112];
    std::memset(h, 0, sizeof h);
    std::memcpy(h, "SWGR", 4);
    const int32_t ver = 1;
    std::memcpy(h + 4, &ver, 4);
    std::memset(h + 8, ' ', 32);
    std::memcpy(h + 8, name.data(), name.size() < 32 ? name.size() : 32);
    const int32_t w[14] = {r.dtype, r.elsize, r.ndims, r.shape[0], r.shape[1], r.shape[2], r.isolve, r.it, iter, r.sweep, r.ix, r.iy, r.rank, r.cls};
    std::memcpy(h + 40, w, sizeof w);
    ++seq;
    std::memcpy(h + 96, &seq, 8);
    std::memcpy(h + 104, &r.nbytes, 8);
    std::fwrite(h, 1, 112, f);
    std::fwrite(payload, 1, static_cast<size_t>(r.nbytes), f);
  };
  std::vector<unsigned char> buf;
  for (const SpRecord& r : src.records()) {
    // run identity + option record (iter.opt of the final iteration binds the effective options for swgcmp)
    const bool keep = r.name == "file.header" || r.name.compare(0, 6, "solve.") == 0 || r.name == "iter.opt.names" ||
                      (r.name == "iter.opt" && (r.iter == final_iter || r.iter == final_iter - 1));
    if (!keep) continue;
    if (r.name == "solve.end") continue;
    buf.resize(static_cast<size_t>(r.nbytes));
    if (!src.read(r, buf.data(), err)) {
      std::fclose(f);
      return false;
    }
    put(r, r.name, r.iter, buf.data());
  }
  for (const Extra& e : extra) put(*e.shape_of, e.name, e.iter, e.data);
  if (const SpRecord* r = src.first("solve.end")) {
    buf.resize(static_cast<size_t>(r->nbytes));
    if (src.read(*r, buf.data(), err)) put(*r, r->name, r->iter, buf.data());
  }
  std::fclose(f);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: wc_lockstep <capsule> <savepoints> [--yoffs Y] [--cdcap C] [--backend cpu|cuda] [--executor E] [--mapping M] "
                 "[--order levels|serial|shuffled|topo] [--seed N] [--resync] [--batch B] [--canary B] [--mutant M] [--live-p] [--device N] "
                 "[--time] [--reps N] [--emit-ref f] [--emit-cand f] [--trace-hash] [--json f]\n");
    return 2;
  }
  std::string backend = "cpu", executor = "levels", mapping = "cta", order_s = "levels", json, emit_ref, emit_cand;
  int32_t device = 0, mutant = 0, canary = 0, batch = 1, reps = 1;
  uint32_t seed = 1;
  bool resync = false, live_p = false, timing = false, have_yoffs = false, have_cdcap = false, trace_hash = false;
  float yoffs = 0.f, cdcap = 0.f;
  for (int i = 3; i < argc; ++i) {
    auto arg = [&](const char* n) { return !std::strcmp(argv[i], n) && i + 1 < argc; };
    if (arg("--yoffs")) {
      yoffs = std::strtof(argv[++i], nullptr);
      have_yoffs = true;
    } else if (arg("--cdcap")) {
      cdcap = std::strtof(argv[++i], nullptr);
      have_cdcap = true;
    } else if (arg("--backend")) backend = argv[++i];
    else if (arg("--executor")) executor = argv[++i];
    else if (arg("--mapping")) mapping = argv[++i];
    else if (arg("--order")) order_s = argv[++i];
    else if (arg("--seed")) seed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    else if (arg("--batch")) batch = std::atoi(argv[++i]);
    else if (arg("--canary")) canary = std::atoi(argv[++i]);
    else if (arg("--mutant")) mutant = std::atoi(argv[++i]);
    else if (arg("--device")) device = std::atoi(argv[++i]);
    else if (arg("--reps")) reps = std::atoi(argv[++i]);
    else if (arg("--json")) json = argv[++i];
    else if (arg("--emit-ref")) emit_ref = argv[++i];
    else if (arg("--emit-cand")) emit_cand = argv[++i];
    else if (!std::strcmp(argv[i], "--resync")) resync = true;
    else if (!std::strcmp(argv[i], "--live-p")) live_p = true;
    else if (!std::strcmp(argv[i], "--time")) timing = true;
    else if (!std::strcmp(argv[i], "--trace-hash")) trace_hash = true;
    else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  int32_t order = kOrderLevels;
  if (order_s == "serial") order = kOrderSerial;
  else if (order_s == "shuffled") order = kOrderShuffled;
  else if (order_s == "topo") order = kOrderTopo;
  else if (order_s != "levels") return 2;

  std::string err;
  Capsule capsule;
  if (!capsule.load(argv[1], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  CapsuleSource src(capsule);
  WInput in;
  if (!load_winput(src, &in, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  in.have_yoffs = have_yoffs;
  in.yoffs = yoffs;
  in.have_cdcap = have_cdcap;
  in.cdcap = cdcap;
  std::string why;
  if (!windcap_admissible(in, &why)) {
    std::fprintf(stderr, "not admitted: %s\n", why.c_str());
    return 3;
  }
  WBuildOptions bo;
  bo.mutant = mutant;
  WTables wt;
  if (!build_wtables(in, bo, &wt, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  const TInput& T = in.t;
  const size_t np = static_cast<size_t>(T.mcgrd), nb = static_cast<size_t>(T.nbins()), ncm = static_cast<size_t>(T.mcmvar);
  int32_t jdev[kWNumCols];
  {
    const int32_t tc[kNumCols] = {T.jhs, T.jubot, T.jpbot, T.jqb, T.jursel, T.jbiph};
    for (int32_t c = 0; c < kWNumCols; ++c) jdev[c] = c < kNumCols ? tc[c] : (c - kNumCols < wt.nextra ? wt.extra_j[c - kNumCols] : -1);
  }
  auto extract = [&](const float* compda, std::vector<real>* cols) {
    cols->assign(static_cast<size_t>(kWNumCols) * np, 0.f);
    for (int32_t c = 0; c < kWNumCols; ++c)
      if (jdev[c] > 0) std::memcpy(cols->data() + static_cast<size_t>(c) * np, compda + static_cast<size_t>(jdev[c] - 1) * np, np * 4);
  };

  SpFile sp;
  const bool compare = !timing;
  int32_t n_oracle = 0;
  const bool no_sp = !std::strcmp(argv[2], "-");  // --time without emission: no savepoints needed (natural stop)
  if (no_sp && (!timing || !emit_ref.empty() || !emit_cand.empty() || resync)) {
    std::fprintf(stderr, "savepoints '-' only with --time and without --emit-*/--resync\n");
    return 2;
  }
  if (!no_sp && !sp.open(argv[2], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  for (const SpRecord& r : sp.records())
    if (r.name == "iter.log" && r.iter > n_oracle) n_oracle = r.iter;
  auto find = [&](const char* name, int32_t iter, int32_t sweep) -> const SpRecord* {
    for (const SpRecord& r : sp.records())
      if (r.iter == iter && r.sweep == sweep && r.name == name) return &r;
    return nullptr;
  };

  std::unique_ptr<WExec> ex = backend == "cuda" ? make_wexec_cuda() : make_wexec_cpu();
  if (!ex) {
    std::fprintf(stderr, "backend %s not available\n", backend.c_str());
    return 2;
  }
  TExecSpec spec;
  spec.ncase = batch;
  spec.tab = &wt.t;
  spec.spcsig = T.spcsig;
  spec.executor = executor;
  spec.mapping = mapping;
  spec.device_ordinal = device;
  spec.seed = seed;
  spec.budget_bytes = windcap_budget_bytes(batch, T.mcgrd, T.mdc, T.msc);
  WExecOptions eo;
  eo.canary = canary;
  eo.frozen_p = !live_p;
  const double tc0 = now();
  if (!ex->wcreate(spec, &wt, eo, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  const double t_create = now() - tc0;
  std::vector<real> cols0;
  extract(T.compda, &cols0);

  struct Rep {
    int64_t sweeps = 0, ac2_words = 0, ac2_mismatch = 0, compda_words = 0, compda_mismatch = 0, masked_q1 = 0, conv_checks = 0, conv_mismatch = 0,
            nonfinite = 0, uncovered = 0;
    std::vector<std::string> first;
  } R;
  auto report = [&](const std::string& m) {
    if (R.first.size() < 8) R.first.push_back(m);
  };
  auto nonfinite_words = [&](const float* a, size_t n) {
    int64_t b = 0;
    for (size_t i = 0; i < n; ++i) b += !std::isfinite(a[i]);
    return b;
  };

  double t_solve_best = 1e30, t_solve_sum = 0;
  std::vector<double> t_iters;
  int32_t iterations = 0;
  std::vector<float> accur;
  std::vector<float> ac2(np * nb), want, compda(np * ncm), wantc;
  std::vector<real> wcols(static_cast<size_t>(kWNumCols) * np);
  std::vector<float> prev_ac2, prev_compda;  // candidate state after iteration n-1 (JDHS/JDTM history for swgcmp)
  // --trace-hash: FNV-1a 64 of the materialized AC2 + every COMPDA column of every case after every sweep and every
  // iteration end (first repetition): a path A/B (ADDDIS prepared vs serial fold) compares whole-solve traces bit for bit
  std::vector<uint64_t> trace;
  unsigned long long cnt[kWNumCounters] = {};
  for (int32_t rep = 0; rep < (timing ? reps : 1); ++rep) {
    for (int32_t c = 0; c < batch; ++c)
      if (!ex->upload_state(c, T.ac2, nullptr, &err) || !ex->upload_wcols(c, cols0.data(), &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
      }
    if (!ex->reset_counters(&err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 2;
    }
    TSolveConfig cfg;
    cfg.order = order;
    cfg.seed = seed;
    // --emit-cand without comparison (prod scoring): exactly the oracle's iteration count, so that the candidate's
    // iter.*[iter=n] fields are the oracle's checkpoint; the natural stop is reported by a plain --time run
    if (resync || (timing && !emit_cand.empty())) cfg.force_iterations = n_oracle;
    TSolver solver(T, wt.t, ex.get(), cfg, batch);
    const double ts0 = now();
    if (!solver.begin(&err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 2;
    }
    // state of case c in the oracle's COMPDA layout
    auto materialize = [&](int32_t c) -> bool {
      if (!ex->download_state(c, ac2.data(), nullptr, nullptr, &err) || !ex->download_wcols(c, wcols.data(), &err)) return false;
      std::memcpy(compda.data(), T.compda, np * ncm * 4);
      solver.materialize(c, wcols.data(), solver.iters_begun(c), solver.iters_done(c), compda.data());
      for (int32_t i = 0; i < wt.nextra; ++i)
        std::memcpy(compda.data() + static_cast<size_t>(wt.extra_j[i] - 1) * np, wcols.data() + static_cast<size_t>(kNumCols + i) * np, np * 4);
      return true;
    };
    auto cmp_state = [&](const std::string& where, const SpRecord* ra, const SpRecord* rc) -> bool {
      if (!ra || !rc || !sp.read_f32(*ra, &want, &err) || !sp.read_f32(*rc, &wantc, &err)) {
        if (err.empty()) err = "no oracle state for " + where;
        return false;
      }
      for (int32_t c = 0; c < batch; ++c) {
        if (!materialize(c)) return false;
        const std::string wc = where + (batch > 1 ? " case " + std::to_string(c) : "");
        R.nonfinite += nonfinite_words(ac2.data(), np * nb);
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
          report(wc + " AC2: " + std::to_string(bad) + " words differ, first k=" + std::to_string(fi / nb + 1) + " bin " + std::to_string(fi % nb) + " got " +
                 hex(ac2[fi]) + " want " + hex(want[fi]));
        }
        for (size_t j = 0; j < ncm; ++j) {
          const float* g = compda.data() + j * np;
          const float* w = wantc.data() + j * np;
          if (static_cast<int32_t>(j) + 1 == T.jqb && T.isurf == 0) {
            for (size_t k = 0; k < np; ++k) R.masked_q1 += std::memcmp(&g[k], &w[k], 4) != 0;
            continue;
          }
          R.compda_words += static_cast<int64_t>(np);
          R.nonfinite += nonfinite_words(g, np);
          if (std::memcmp(g, w, np * 4) == 0) continue;
          int64_t bad = 0;
          size_t fk = 0;
          for (size_t k = 0; k < np; ++k)
            if (std::memcmp(&g[k], &w[k], 4) != 0) {
              if (!bad) fk = k;
              ++bad;
            }
          R.compda_mismatch += bad;
          report(wc + " COMPDA column " + std::to_string(j + 1) + ": " + std::to_string(bad) + " points differ, first k=" + std::to_string(fk + 1) + " got " +
                 hex(g[fk]) + " want " + hex(w[fk]));
        }
      }
      return true;
    };
    auto upload_oracle = [&](int32_t iter, int32_t sweep) -> bool {
      const SpRecord* ra = find("sweep.AC2", iter, sweep);
      const SpRecord* rc = find("sweep.COMPDA", iter, sweep);
      if (!ra || !rc || !sp.read_f32(*ra, &want, &err) || !sp.read_f32(*rc, &wantc, &err)) return false;
      std::vector<real> oc;
      extract(wantc.data(), &oc);
      for (int32_t c = 0; c < batch; ++c)
        if (!ex->upload_state(c, want.data(), nullptr, &err) || !ex->upload_wcols(c, oc.data(), &err)) return false;
      return true;
    };
    auto trace_point = [&]() -> bool {
      if (!trace_hash || rep != 0) return true;
      uint64_t h = 0xcbf29ce484222325ull;
      auto fold = [&h](const float* p, size_t n) {
        const unsigned char* b = reinterpret_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n * 4; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
      };
      for (int32_t c = 0; c < batch; ++c) {
        if (!materialize(c)) return false;
        fold(ac2.data(), np * nb);
        fold(compda.data(), np * ncm);
      }
      trace.push_back(h);
      return true;
    };
    bool overrun = false;
    while (!solver.all_finished()) {
      const int32_t iter = solver.iteration() + 1;
      const double ti0 = now();
      if (compare && iter > n_oracle) {
        report("iteration " + std::to_string(iter) + ": the oracle stopped after " + std::to_string(n_oracle) + " iterations, this solve goes on");
        overrun = true;
        break;
      }
      if (resync && iter > 1 && !upload_oracle(iter - 1, 4)) break;
      if (!solver.begin_iteration(&err)) break;
      bool okk = true;
      for (int s = 0; s < 4 && okk; ++s) {
        if (resync && s > 0 && !upload_oracle(iter, s)) {
          okk = false;
          break;
        }
        if (!solver.sweep(s, &err)) {
          okk = false;
          break;
        }
        ++R.sweeps;
        if (!trace_point()) {
          okk = false;
          break;
        }
        if (compare &&
            !cmp_state("iteration " + std::to_string(iter) + " sweep " + std::to_string(s + 1), find("sweep.AC2", iter, s + 1), find("sweep.COMPDA", iter, s + 1)))
          okk = false;
      }
      if (!okk || !solver.end_iteration(&err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
      }
      if (timing) t_iters.push_back(now() - ti0);
      if (!trace_point()) {
        std::fprintf(stderr, "trace: %s\n", err.c_str());
        return 2;
      }
      if (rep == 0 && !emit_cand.empty() && iter == n_oracle - 1) {
        if (!materialize(0)) {
          std::fprintf(stderr, "%s\n", err.c_str());
          return 2;
        }
        prev_ac2 = ac2;
        prev_compda = compda;
      }
      const TIterRecord& rec = solver.log(0).back();
      if (rep == 0) accur.push_back(rec.accur);
      if (compare) {
        if (!cmp_state("iteration " + std::to_string(iter) + " end", find("iter.AC2", iter, 0), find("iter.COMPDA", iter, 0))) {
          std::fprintf(stderr, "%s\n", err.c_str());
          return 2;
        }
        std::vector<float> cv, lg;
        const SpRecord* rcv = find("iter.conv", iter, 0);
        const SpRecord* rlg = find("iter.log", iter, 0);
        if (!rcv || !rlg || !sp.read_f32(*rcv, &cv, &err) || !sp.read_f32(*rlg, &lg, &err) || cv.size() != 6 || lg.size() != 5) {
          std::fprintf(stderr, "no convergence record for iteration %d\n", iter);
          return 2;
        }
        for (int32_t c = 0; c < batch; ++c) {
          const TIterRecord& rc = solver.log(c).back();
          const float mine_cv[6] = {1.f, static_cast<float>(rc.iaccur), static_cast<float>(rc.wetgrd), rc.ratio, rc.accur, T.pnums[3]};
          const float mine_lg[5] = {static_cast<float>(iter), rc.accur, T.pnums[3], T.pnums[20], 0.f};
          R.conv_checks += 11;
          int64_t bad = 0;
          for (int i = 0; i < 6; ++i) bad += std::memcmp(&cv[static_cast<size_t>(i)], &mine_cv[i], 4) != 0;
          for (int i = 0; i < 5; ++i) bad += std::memcmp(&lg[static_cast<size_t>(i)], &mine_lg[i], 4) != 0;
          if (bad) {
            R.conv_mismatch += bad;
            report("iteration " + std::to_string(iter) + " convergence: ACCUR " + hex(rc.accur) + " oracle " + hex(cv[4]));
          }
        }
      }
    }
    const double t_solve = now() - ts0;
    t_solve_best = t_solve < t_solve_best ? t_solve : t_solve_best;
    t_solve_sum += t_solve;
    iterations = solver.iteration();
    if (compare && !overrun && iterations != n_oracle) report("stopped after " + std::to_string(iterations) + " iterations, the oracle after " + std::to_string(n_oracle));
    if (compare && overrun) ++R.conv_mismatch;
    if (compare && !overrun && iterations != n_oracle) ++R.conv_mismatch;
    if (!ex->wcounters(cnt, &err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 2;
    }
    std::string ferr;
    if (!windcap_check_uncovered(cnt, &ferr)) {
      R.uncovered = 1;
      report(ferr);
    }
    // candidate / reference subsets for swgcmp (final state)
    if (rep == 0 && (!emit_ref.empty() || !emit_cand.empty())) {
      const SpRecord* ra = find("iter.AC2", n_oracle, 0);
      const SpRecord* rc = find("iter.COMPDA", n_oracle, 0);
      if (!ra || !rc || !materialize(0)) {
        std::fprintf(stderr, "emit: no final state\n");
        return 2;
      }
      const bool hist = n_oracle > 1;
      if (!emit_cand.empty()) {
        if (hist && prev_ac2.empty()) {
          std::fprintf(stderr, "emit: no candidate state after iteration %d\n", n_oracle - 1);
          return 2;
        }
        std::vector<Extra> ex_c;
        // iteration n-1: the history swgcmp re-evaluates JDHS/JDTM[iter=n] from (iter.AC2 + COMPDA.JDP2); judge with
        // --only 'iter=n' (the n-1 convergence columns have no history of their own in this subset)
        if (hist) ex_c = {{"iter.AC2", n_oracle - 1, ra, prev_ac2.data()}, {"iter.COMPDA", n_oracle - 1, rc, prev_compda.data()}};
        ex_c.push_back({"iter.AC2", n_oracle, ra, ac2.data()});
        ex_c.push_back({"iter.COMPDA", n_oracle, rc, compda.data()});
        if (!write_subset(sp, ex_c, n_oracle, emit_cand, &err)) {
          std::fprintf(stderr, "%s\n", err.c_str());
          return 2;
        }
      }
      if (!emit_ref.empty()) {
        std::vector<float> pa, pc;
        const SpRecord* rpa = hist ? find("iter.AC2", n_oracle - 1, 0) : nullptr;
        const SpRecord* rpc = hist ? find("iter.COMPDA", n_oracle - 1, 0) : nullptr;
        if ((hist && (!rpa || !rpc || !sp.read_f32(*rpa, &pa, &err) || !sp.read_f32(*rpc, &pc, &err))) || !sp.read_f32(*ra, &want, &err) ||
            !sp.read_f32(*rc, &wantc, &err)) {
          std::fprintf(stderr, "emit: %s\n", err.c_str());
          return 2;
        }
        std::vector<Extra> ex_r;
        if (hist) ex_r = {{"iter.AC2", n_oracle - 1, ra, pa.data()}, {"iter.COMPDA", n_oracle - 1, rc, pc.data()}};
        ex_r.push_back({"iter.AC2", n_oracle, ra, want.data()});
        ex_r.push_back({"iter.COMPDA", n_oracle, rc, wantc.data()});
        if (!write_subset(sp, ex_r, n_oracle, emit_ref, &err)) {
          std::fprintf(stderr, "%s\n", err.c_str());
          return 2;
        }
      }
    }
  }
  const TExecReport xr = ex->report();
  const int64_t mism = R.ac2_mismatch + R.compda_mismatch + R.conv_mismatch + R.nonfinite + R.uncovered;
  std::printf("wc_lockstep %s backend=%s executor=%s mapping=%s order=%s batch=%d resync=%d canary=%d mutant=%d frozen_p=%d: iterations %d (oracle %d), "
              "sweeps %lld, AC2 %lld/%lld, COMPDA %lld/%lld (Q1 masked %lld), conv %lld/%lld, nonfinite %lld, uncovered %lld\n",
              argv[1], backend.c_str(), executor.c_str(), mapping.c_str(), order_s.c_str(), batch, resync ? 1 : 0, canary, mutant, live_p ? 0 : 1, iterations,
              n_oracle, (long long)R.sweeps, (long long)R.ac2_mismatch, (long long)R.ac2_words, (long long)R.compda_mismatch, (long long)R.compda_words,
              (long long)R.masked_q1, (long long)R.conv_mismatch, (long long)R.conv_checks, (long long)R.nonfinite, (long long)R.uncovered);
  for (const std::string& f : R.first) std::printf("  %s\n", f.c_str());
  std::printf("  arena: %llu bytes, %llu allocation(s), %llu late; launches %llu (+aux %llu); h2d %llu, d2h %llu (conv %llu B)\n",
              (unsigned long long)xr.arena_bytes, (unsigned long long)xr.arena_allocations, (unsigned long long)xr.arena_late_requests,
              (unsigned long long)xr.launches, (unsigned long long)xr.aux_launches, (unsigned long long)xr.h2d_transfers, (unsigned long long)xr.d2h_transfers,
              (unsigned long long)xr.conv_d2h_bytes);
  if (timing) std::printf("  time: create %.4f s, solve best %.4f s mean %.4f s over %d reps (%d iterations, %.3f ms/it)\n", t_create, t_solve_best,
                          t_solve_sum / reps, reps, iterations, 1e3 * t_solve_best / (iterations > 0 ? iterations : 1));
  std::printf("  counters:");
  for (int i = 0; i < kWNumCounters; ++i)
    if (cnt[i]) std::printf(" %s=%llu", windcap_counter_name(i), cnt[i]);
  std::printf("\n");
  if (!json.empty()) {
    FILE* f = std::fopen(json.c_str(), "w");
    if (f) {
      std::fprintf(f,
                   "{\"tool\":\"wc_lockstep\",\"capsule\":\"%s\",\"backend\":\"%s\",\"executor\":\"%s\",\"mapping\":\"%s\",\"order\":\"%s\",\"batch\":%d,"
                   "\"resync\":%d,\"canary\":%d,\"mutant\":%d,\"frozen_p\":%d,\"iterations\":%d,\"iterations_oracle\":%d,\"sweeps\":%lld,\"ac2_words\":%lld,"
                   "\"ac2_mismatch\":%lld,\"compda_words\":%lld,\"compda_mismatch\":%lld,\"masked_q1\":%lld,\"conv_checks\":%lld,\"conv_mismatch\":%lld,"
                   "\"nonfinite\":%lld,\"uncovered\":%lld,\"mismatches\":%lld,\"arena_bytes\":%llu,\"arena_allocations\":%llu,\"arena_late\":%llu,"
                   "\"launches\":%llu,\"aux_launches\":%llu,\"timing\":%d,\"t_create\":%.6f,\"t_solve_best\":%.6f,\"t_solve_mean\":%.6f,\"reps\":%d,\"accur\":[",
                   argv[1], backend.c_str(), executor.c_str(), mapping.c_str(), order_s.c_str(), batch, resync ? 1 : 0, canary, mutant, live_p ? 0 : 1,
                   iterations, n_oracle, (long long)R.sweeps, (long long)R.ac2_words, (long long)R.ac2_mismatch, (long long)R.compda_words,
                   (long long)R.compda_mismatch, (long long)R.masked_q1, (long long)R.conv_checks, (long long)R.conv_mismatch, (long long)R.nonfinite,
                   (long long)R.uncovered, (long long)mism, (unsigned long long)xr.arena_bytes, (unsigned long long)xr.arena_allocations,
                   (unsigned long long)xr.arena_late_requests, (unsigned long long)xr.launches, (unsigned long long)xr.aux_launches, timing ? 1 : 0, t_create,
                   t_solve_best, t_solve_sum / reps, reps);
      for (size_t i = 0; i < accur.size(); ++i) std::fprintf(f, "%s%.9g", i ? "," : "", static_cast<double>(accur[i]));
      std::fprintf(f, "],\"counters\":{");
      for (int i = 0; i < kWNumCounters; ++i) std::fprintf(f, "%s\"%s\":%llu", i ? "," : "", windcap_counter_name(i), cnt[i]);
      std::fprintf(f, "},\"trace_points\":%zu,\"trace\":[", trace.size());
      for (size_t i = 0; i < trace.size(); ++i) std::fprintf(f, "%s\"%016llx\"", i ? "," : "", static_cast<unsigned long long>(trace[i]));
      std::fprintf(f, "],\"first\":[");
      for (size_t i = 0; i < R.first.size(); ++i) {
        std::string s = R.first[i];
        for (char& ch : s)
          if (ch == '"' || ch == '\\') ch = '\'';
        std::fprintf(f, "%s\"%s\"", i ? "," : "", s.c_str());
      }
      std::fprintf(f, "]}\n");
      std::fclose(f);
    }
  }
  if (timing) return R.uncovered ? 1 : 0;
  return mism == 0 ? 0 : 1;
}
