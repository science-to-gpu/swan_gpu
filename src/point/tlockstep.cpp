#include "point/tlockstep.h"

#include <cstring>
#include <map>
#include <tuple>

#include "capsule/crc32.h"

namespace swg {

std::unique_ptr<TExec> make_texec(const std::string& backend, std::string* err) {
  if (backend == "cpu") return make_texec_cpu();
  if (backend == "cuda") {
    if (!have_texec_cuda()) {
      if (err) *err = "this build has no cuda backend";
      return nullptr;
    }
    return make_texec_cuda();
  }
  if (err) *err = "unknown backend '" + backend + "'";
  return nullptr;
}

void extract_cols(const TInput& in, const float* compda, std::vector<real>* cols) {
  const size_t np = static_cast<size_t>(in.mcgrd);
  const int32_t jcol[kNumCols] = {in.jhs, in.jubot, in.jpbot, in.jqb, in.jursel, in.jbiph};
  cols->resize(static_cast<size_t>(kNumCols) * np);
  for (int32_t c = 0; c < kNumCols; ++c)
    std::memcpy(cols->data() + static_cast<size_t>(c) * np, compda + static_cast<size_t>(jcol[c] - 1) * np, np * sizeof(float));
}

namespace {

using Key = std::tuple<std::string, int32_t, int32_t>;  // name, iteration, sweep

std::string hex(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  char b[48];
  std::snprintf(b, sizeof b, "%.9g (0x%08x)", static_cast<double>(f), u);
  return b;
}

}  // namespace

bool lockstep(const TInput& in, const TTables& tab, const SpFile& sp, const LockstepOptions& opt, LockstepReport* rep, std::string* err) {
  LockstepReport& R = *rep;
  std::map<Key, const SpRecord*> idx;
  int32_t n_oracle = 0;
  std::map<std::string, int64_t> census;
  auto report0 = [&](const std::string& s) {
    if (static_cast<int32_t>(R.first.size()) < opt.max_report) R.first.push_back(s);
  };
  for (const SpRecord& r : sp.records()) {
    if (r.isolve != opt.isolve || r.cls == 2) continue;
    ++census[r.name];
    if (!idx.emplace(Key(r.name, r.iter, r.sweep), &r).second) {
      ++R.record_errors;
      report0("duplicate oracle record " + r.name + " iteration " + std::to_string(r.iter) + " sweep " + std::to_string(r.sweep));
    }
    if (r.name == "iter.log" && r.iter > n_oracle) n_oracle = r.iter;
  }
  if (n_oracle == 0) {
    if (err) *err = "lockstep: the savepoint file has no iteration record for solve " + std::to_string(opt.isolve);
    return false;
  }
  R.iterations_oracle = n_oracle;
  // The record set of the solve is exact: one record per sweep / per iteration of each kind, no more.
  {
    static const char* const per_sweep[] = {"visit", "sweep.ntask", "sweep.AC2", "sweep.COMPDA"};
    static const char* const per_iter[] = {"iter.log", "iter.conv", "iter.AC2", "iter.COMPDA"};
    for (const char* nm : per_sweep) {
      for (int32_t it = 1; it <= n_oracle; ++it)
        for (int32_t sw = 1; sw <= 4; ++sw)
          if (!idx.count(Key(nm, it, sw))) {
            ++R.record_errors;
            report0(std::string("missing oracle record ") + nm + " iteration " + std::to_string(it) + " sweep " + std::to_string(sw));
          }
      if (census[nm] != 4 * static_cast<int64_t>(n_oracle)) {
        ++R.record_errors;
        report0(std::string("oracle record count of ") + nm + ": " + std::to_string(census[nm]) + ", expected " + std::to_string(4 * n_oracle));
      }
    }
    for (const char* nm : per_iter) {
      for (int32_t it = 1; it <= n_oracle; ++it)
        if (!idx.count(Key(nm, it, 0))) {
          ++R.record_errors;
          report0(std::string("missing oracle record ") + nm + " iteration " + std::to_string(it));
        }
      if (census[nm] != static_cast<int64_t>(n_oracle)) {
        ++R.record_errors;
        report0(std::string("oracle record count of ") + nm + ": " + std::to_string(census[nm]) + ", expected " + std::to_string(n_oracle));
      }
    }
    // Every compared record has exactly the declared kind, rank, ORDERED extents, and cleared point/task-rank
    // key (second-pass critic finding 4; third- & fourth-pass critic R: header rank +48 and point/task-rank
    // key +80/+84/+88, step it +68, class +92 must match oracle/tools/swgsp.ftn90:439). Formats:
    // AC2(MDC,MSC,MCGRD) rank 3 cls 1, COMPDA(MCGRD,MCMVAR) rank 2 cls 1, visit(2,nvisits) rank 2 cls 3,
    // ntask(1) rank 1 cls 3, iter.conv(6) rank 1 cls 4, iter.log(5) rank 1 cls 4.
    auto shape = [&](const char* nm, int32_t it, int32_t sw, int32_t dtype, int32_t ndims, int64_t n1, int64_t n2, int64_t n3, int32_t cls) {
      auto f = idx.find(Key(nm, it, sw));
      if (f == idx.end()) return;  // reported above
      const SpRecord& r = *f->second;
      if (r.dtype == dtype && r.elsize == 4 && r.ndims == ndims && r.shape[0] == n1 && r.shape[1] == n2 && r.shape[2] == n3 &&
          r.it == in.it && r.ix == 0 && r.iy == 0 && r.rank == 0 && r.cls == cls)
        return;
      ++R.record_errors;
      report0(std::string("oracle record ") + nm + " iteration " + std::to_string(it) + (sw ? " sweep " + std::to_string(sw) : std::string()) + " is declared kind " +
              std::to_string(r.dtype) + "*" + std::to_string(r.elsize) + " rank " + std::to_string(r.ndims) + " (" + std::to_string(r.shape[0]) + "," +
              std::to_string(r.shape[1]) + "," + std::to_string(r.shape[2]) + ") key(it=" + std::to_string(r.it) + ",ix=" + std::to_string(r.ix) +
              ",iy=" + std::to_string(r.iy) + ",rank=" + std::to_string(r.rank) + ",cls=" + std::to_string(r.cls) + "), expected kind " +
              std::to_string(dtype) + "*4 rank " + std::to_string(ndims) + " (" + std::to_string(n1) + "," + std::to_string(n2) + "," +
              std::to_string(n3) + ") key(it=" + std::to_string(in.it) + ",ix=0,iy=0,rank=0,cls=" + std::to_string(cls) + ")");
    };
    for (int32_t it = 1; it <= n_oracle; ++it) {
      for (int32_t sw = 1; sw <= 4; ++sw) {
        shape("visit", it, sw, 1, 2, 2, tab.visits[sw - 1], 1, 3);
        shape("sweep.ntask", it, sw, 1, 1, 1, 1, 1, 3);
        shape("sweep.AC2", it, sw, 2, 3, in.mdc, in.msc, in.mcgrd, 1);
        shape("sweep.COMPDA", it, sw, 2, 2, in.mcgrd, in.mcmvar, 1, 1);
      }
      shape("iter.log", it, 0, 2, 1, 5, 1, 1, 4);
      shape("iter.conv", it, 0, 2, 1, 6, 1, 1, 4);
      shape("iter.AC2", it, 0, 2, 3, in.mdc, in.msc, in.mcgrd, 1);
      shape("iter.COMPDA", it, 0, 2, 2, in.mcgrd, in.mcmvar, 1, 1);
    }
    if (R.record_errors != 0) {
      if (err) *err = "lockstep: the oracle record set of solve " + std::to_string(opt.isolve) + " is not exact (" + R.first.front() + ")";
      return false;
    }
  }
  // non-finite words in a compared array (either side) are a failure of their own, before any memcmp
  auto finite_words = [&](const float* a, size_t n, const std::string& what) {
    int64_t bad = 0;
    const uint32_t* u = reinterpret_cast<const uint32_t*>(a);
    for (size_t i = 0; i < n; ++i) bad += (u[i] & 0x7f800000u) == 0x7f800000u;
    if (bad) {
      R.nonfinite += bad;
      report0(what + ": " + std::to_string(bad) + " non-finite words");
    }
  };
  auto find = [&](const char* name, int32_t iter, int32_t sweep) -> const SpRecord* {
    auto it = idx.find(Key(name, iter, sweep));
    return it == idx.end() ? nullptr : it->second;
  };
  const size_t np = static_cast<size_t>(in.mcgrd), nb = static_cast<size_t>(in.nbins()), ncm = static_cast<size_t>(in.mcmvar);
  auto report = [&](const std::string& s) {
    if (static_cast<int32_t>(R.first.size()) < opt.max_report) R.first.push_back(s);
  };

  std::unique_ptr<TExec> ex = make_texec(opt.backend, err);
  if (!ex) return false;
  TExecSpec spec;
  spec.ncase = 1;
  spec.tab = &tab;
  spec.spcsig = in.spcsig;
  spec.ac1 = in.nstatc == 1;
  spec.budget_bytes = transport_budget_bytes(1, in.mcgrd, in.nbins(), spec.ac1);
  spec.layout_freq = opt.layout_freq;
  spec.layout = opt.layout_freq ? "freq" : opt.layout;
  spec.executor = opt.executor;
  spec.mapping = opt.mapping;
  spec.device_ordinal = opt.device_ordinal;
  spec.max_slots = opt.max_slots;
  if (!ex->create(spec, err)) return false;
  std::vector<real> cols;
  extract_cols(in, in.compda, &cols);
  if (!ex->upload_state(0, in.ac2, spec.ac1 ? in.ac1 : nullptr, err) || !ex->upload_cols(0, cols.data(), err)) return false;

  TSolveConfig cfg = opt.solve;
  if (opt.resync) cfg.force_iterations = n_oracle;
  TSolver solver(in, tab, ex.get(), cfg, 1);
  if (!solver.begin(err)) return false;

  std::vector<float> ac2(np * nb), want, compda(np * ncm), wantc;
  std::vector<int32_t> vis;
  // point -> task of the sweep (for the first-divergence report)
  std::vector<int32_t> at[4];
  for (int s = 0; s < 4; ++s) {
    at[s].assign(np, -1);
    for (size_t i = 0; i < tab.tasks[s].size(); ++i) at[s][static_cast<size_t>(tab.tasks[s][i].k[0] - 1)] = static_cast<int32_t>(i);
  }
  auto upload_oracle = [&](int32_t iter, int32_t sweep) -> bool {
    const SpRecord* ra = find("sweep.AC2", iter, sweep);
    const SpRecord* rc = find("sweep.COMPDA", iter, sweep);
    if (!ra || !rc) {
      if (err) *err = "lockstep: no oracle state for iteration " + std::to_string(iter) + " sweep " + std::to_string(sweep);
      return false;
    }
    if (!sp.read_f32(*ra, &want, err) || !sp.read_f32(*rc, &wantc, err)) return false;
    std::vector<real> oc;
    extract_cols(in, wantc.data(), &oc);
    return ex->upload_state(0, want.data(), nullptr, err) && ex->upload_cols(0, oc.data(), err);
  };

  bool overrun = false;
  while (!solver.all_finished()) {
    const int32_t iter = solver.iteration() + 1;
    if (iter > n_oracle) {
      report("iteration " + std::to_string(iter) + ": the oracle stopped after " + std::to_string(n_oracle) + " iterations, this solve goes on");
      overrun = true;
      break;
    }
    if (opt.resync && iter > 1 && !upload_oracle(iter - 1, 4)) return false;
    if (!solver.begin_iteration(err)) return false;
    for (int s = 0; s < 4; ++s) {
      if (opt.resync && s > 0 && !upload_oracle(iter, s)) return false;
      if (!solver.sweep(s, err)) return false;
      ++R.sweeps;
      const std::string where = "step " + std::to_string(in.it) + " iteration " + std::to_string(iter) + " sweep " + std::to_string(s + 1);
      // ---- visitation (integer record): the serial order the schedule was derived from
      {
        const SpRecord* rv = find("visit", iter, s + 1);  // present: the record set was checked above
        std::vector<int32_t> nt;
        if (!sp.read_i32(*rv, &vis, err) || !sp.read_i32(*find("sweep.ntask", iter, s + 1), &nt, err)) return false;
        const int64_t nvis = rv->shape[1];
        ++R.visit_checks;
        int64_t bad = nvis == tab.visits[s] ? 0 : 1;
        if (rv->shape[0] != 2 || nt.size() != 1 || nt[0] != tab.visits[s]) ++bad;
        for (const TTask& t : tab.tasks[s]) {
          if (t.rank < 1 || t.rank > nvis || vis[static_cast<size_t>(2 * (t.rank - 1))] != t.ix || vis[static_cast<size_t>(2 * (t.rank - 1) + 1)] != t.iy) ++bad;
        }
        int64_t ntask_or = 0;
        for (int64_t i = 0; i < nvis; ++i)
          ntask_or += in.grid.kg(vis[static_cast<size_t>(2 * i)], vis[static_cast<size_t>(2 * i + 1)]) > 1;
        if (ntask_or != static_cast<int64_t>(tab.tasks[s].size())) ++bad;
        if (bad) {
          R.visit_mismatch += bad;
          report(where + ": visitation differs from the oracle's (" + std::to_string(bad) + " entries)");
        }
      }
      // ---- AC2
      const SpRecord* ra = find("sweep.AC2", iter, s + 1);
      const SpRecord* rc = find("sweep.COMPDA", iter, s + 1);
      if (!ra || !rc) {
        if (err) *err = "lockstep: no oracle state for " + where;
        return false;
      }
      std::vector<real> devcols(static_cast<size_t>(kNumCols) * np);
      if (!ex->download_state(0, ac2.data(), nullptr, devcols.data(), err)) return false;
      if (!sp.read_f32(*ra, &want, err) || !sp.read_f32(*rc, &wantc, err)) return false;
      if (want.size() != np * nb || wantc.size() != np * ncm) {
        if (err) *err = "lockstep: oracle state of " + where + " has the wrong shape";
        return false;
      }
      finite_words(ac2.data(), np * nb, where + " AC2 (this solve)");
      finite_words(want.data(), np * nb, where + " AC2 (oracle)");
      R.ac2_words += static_cast<int64_t>(np * nb);
      if (std::memcmp(ac2.data(), want.data(), np * nb * 4) != 0) {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(ac2.data());
        const uint32_t* w = reinterpret_cast<const uint32_t*>(want.data());
        int64_t bad = 0, npts = 0;
        int32_t best_rank = 0;
        size_t best_k = 0, best_bin = 0;
        for (size_t k = 0; k < np; ++k) {
          int64_t b = 0;
          size_t fb = 0;
          for (size_t i = 0; i < nb; ++i)
            if (g[k * nb + i] != w[k * nb + i]) {
              if (b == 0) fb = i;
              ++b;
            }
          if (b == 0) continue;
          bad += b;
          ++npts;
          const int32_t ti = at[s][k];
          const int32_t rank = ti >= 0 ? tab.tasks[s][static_cast<size_t>(ti)].rank : 0x7fffffff;
          if (best_rank == 0 || rank < best_rank) {
            best_rank = rank;
            best_k = k;
            best_bin = fb;
          }
        }
        R.ac2_mismatch += bad;
        const int32_t ti = at[s][best_k];
        std::string pt = "point k=" + std::to_string(best_k + 1);
        if (ti >= 0) {
          const TTask& t = tab.tasks[s][static_cast<size_t>(ti)];
          pt = "serial rank " + std::to_string(t.rank) + " point (" + std::to_string(t.ix) + "," + std::to_string(t.iy) + ") k=" + std::to_string(t.k[0]) +
               " level " + std::to_string(tab.sched[s].level_of[static_cast<size_t>(ti)]);
        } else {
          pt += " (not a task of this sweep)";
        }
        report(where + " AC2: first diverging task: " + pt + " bin (id " + std::to_string(best_bin % static_cast<size_t>(in.mdc) + 1) + ", is " +
               std::to_string(best_bin / static_cast<size_t>(in.mdc) + 1) + ") got " + hex(ac2[best_k * nb + best_bin]) + " want " +
               hex(want[best_k * nb + best_bin]) + "; " + std::to_string(bad) + " words at " + std::to_string(npts) + " points differ");
      }
      // ---- COMPDA, every column
      std::memcpy(compda.data(), in.compda, np * ncm * 4);
      if (!solver.materialize(0, devcols.data(), solver.iters_begun(0), solver.iters_done(0), compda.data(), err)) return false;
      for (size_t j = 0; j < ncm; ++j) {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(compda.data() + j * np);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(wantc.data() + j * np);
        if (static_cast<int32_t>(j) + 1 == in.jqb) {  // quirk Q1: the oracle's QB is undefined with ISURF = 0
          for (size_t k = 0; k < np; ++k) R.masked_q1 += g[k] != w[k];
          continue;
        }
        R.compda_words += static_cast<int64_t>(np);
        finite_words(compda.data() + j * np, np, where + " COMPDA column " + std::to_string(j + 1) + " (this solve)");
        finite_words(wantc.data() + j * np, np, where + " COMPDA column " + std::to_string(j + 1) + " (oracle)");
        if (std::memcmp(g, w, np * 4) == 0) continue;
        int64_t bad = 0;
        size_t fk = 0;
        for (size_t k = 0; k < np; ++k)
          if (g[k] != w[k]) {
            if (bad == 0) fk = k;
            ++bad;
          }
        R.compda_mismatch += bad;
        report(where + " COMPDA column " + std::to_string(j + 1) + ": point k=" + std::to_string(fk + 1) + " got " + hex(compda[j * np + fk]) +
               " want " + hex(wantc[j * np + fk]) + "; " + std::to_string(bad) + " points differ");
      }
    }
    if (!solver.end_iteration(err)) return false;
    const TIterRecord& rec = solver.log(0).back();
    R.accur.push_back(rec.accur);
    // ---- state after the convergence step (iter.AC2, iter.COMPDA: JDHS/JDTM of SWSTPC included), every column
    {
      const std::string where = "step " + std::to_string(in.it) + " iteration " + std::to_string(iter) + " end";
      std::vector<real> devcols(static_cast<size_t>(kNumCols) * np);
      if (!ex->download_state(0, ac2.data(), nullptr, devcols.data(), err)) return false;
      if (!sp.read_f32(*find("iter.AC2", iter, 0), &want, err) || !sp.read_f32(*find("iter.COMPDA", iter, 0), &wantc, err)) return false;
      if (want.size() != np * nb || wantc.size() != np * ncm) {
        if (err) *err = "lockstep: oracle state of " + where + " has the wrong shape";
        return false;
      }
      std::memcpy(compda.data(), in.compda, np * ncm * 4);
      if (!solver.materialize(0, devcols.data(), solver.iters_begun(0), solver.iters_done(0), compda.data(), err)) return false;
      finite_words(ac2.data(), np * nb, where + " AC2 (this solve)");
      finite_words(want.data(), np * nb, where + " AC2 (oracle)");
      R.iter_state_words += static_cast<int64_t>(np * nb);
      R.ac2_words += static_cast<int64_t>(np * nb);
      int64_t bad = 0;
      const uint32_t* g = reinterpret_cast<const uint32_t*>(ac2.data());
      const uint32_t* w = reinterpret_cast<const uint32_t*>(want.data());
      if (std::memcmp(g, w, np * nb * 4) != 0)
        for (size_t i = 0; i < np * nb; ++i) bad += g[i] != w[i];
      if (bad) {
        R.ac2_mismatch += bad;
        report(where + " AC2: " + std::to_string(bad) + " words differ");
      }
      for (size_t j = 0; j < ncm; ++j) {
        if (static_cast<int32_t>(j) + 1 == in.jqb) continue;  // quirk Q1
        const uint32_t* gc = reinterpret_cast<const uint32_t*>(compda.data() + j * np);
        const uint32_t* wc = reinterpret_cast<const uint32_t*>(wantc.data() + j * np);
        R.iter_state_words += static_cast<int64_t>(np);
        R.compda_words += static_cast<int64_t>(np);
        finite_words(compda.data() + j * np, np, where + " COMPDA column " + std::to_string(j + 1) + " (this solve)");
        finite_words(wantc.data() + j * np, np, where + " COMPDA column " + std::to_string(j + 1) + " (oracle)");
        if (std::memcmp(gc, wc, np * 4) == 0) continue;
        int64_t badc = 0;
        size_t fk = 0;
        for (size_t k = 0; k < np; ++k)
          if (gc[k] != wc[k]) {
            if (badc == 0) fk = k;
            ++badc;
          }
        R.compda_mismatch += badc;
        report(where + " COMPDA column " + std::to_string(j + 1) + ": point k=" + std::to_string(fk + 1) + " got " + hex(compda[j * np + fk]) +
               " want " + hex(wantc[j * np + fk]) + "; " + std::to_string(badc) + " points differ");
      }
    }
    // ---- convergence record: iter.conv = (PNUMS(21), IACCUR, WETGRD, ratio, ACCUR, PNUMS(4))
    std::vector<float> cv, lg;
    const SpRecord* rcv = find("iter.conv", iter, 0);
    const SpRecord* rlg = find("iter.log", iter, 0);
    if (!rcv || !rlg || !sp.read_f32(*rcv, &cv, err) || !sp.read_f32(*rlg, &lg, err) || cv.size() != 6 || lg.size() != 5) {
      if (err && err->empty()) *err = "lockstep: no convergence record for iteration " + std::to_string(iter);
      return false;
    }
    // the whole records, bit for bit: iter.conv = (kind 1 = SWSTPC, IACCUR, WETGRD, raw ratio, ACCUR, PNUMS(4)),
    // iter.log = (ITER, ACCUR, PNUMS(4), PNUMS(21), INOCNV = 0: no iterative solver in the slice)
    const float mine_cv[6] = {1.f, static_cast<float>(rec.iaccur), static_cast<float>(rec.wetgrd), rec.ratio, rec.accur, in.pnums[3]};
    const float mine_lg[5] = {static_cast<float>(iter), rec.accur, in.pnums[3], in.pnums[20], 0.f};
    finite_words(cv.data(), 6, "iter.conv (oracle)");
    finite_words(mine_cv, 6, "iter.conv (this solve)");
    finite_words(lg.data(), 5, "iter.log (oracle)");
    finite_words(mine_lg, 5, "iter.log (this solve)");
    R.conv_checks += 11;
    int64_t bad = 0;
    for (int i = 0; i < 6; ++i) bad += std::memcmp(&cv[static_cast<size_t>(i)], &mine_cv[i], 4) != 0;
    for (int i = 0; i < 5; ++i) bad += std::memcmp(&lg[static_cast<size_t>(i)], &mine_lg[i], 4) != 0;
    if (bad) {
      R.conv_mismatch += bad;
      report("step " + std::to_string(in.it) + " iteration " + std::to_string(iter) + " convergence: IACCUR " + std::to_string(rec.iaccur) + " / WETGRD " +
             std::to_string(rec.wetgrd) + " / ratio " + hex(rec.ratio) + " / ACCUR " + hex(rec.accur) + ", oracle " + hex(cv[1]) + " / " + hex(cv[2]) +
             " / " + hex(cv[3]) + " / " + hex(cv[4]) + " (" + std::to_string(bad) + " of 11 fields differ)");
    }
  }
  R.iterations_run = solver.iteration();
  R.same_iterations = !overrun && R.iterations_run == n_oracle;
  if (!overrun && R.iterations_run != n_oracle)
    report("stopped after " + std::to_string(R.iterations_run) + " iterations, the oracle after " + std::to_string(n_oracle));
  // final state
  {
    std::vector<real> devcols(static_cast<size_t>(kNumCols) * np);
    if (!ex->download_state(0, ac2.data(), nullptr, devcols.data(), err)) return false;
    std::memcpy(compda.data(), in.compda, np * ncm * 4);
    if (!solver.materialize(0, devcols.data(), solver.iters_begun(0), solver.iters_done(0), compda.data(), err)) return false;
    std::memset(compda.data() + static_cast<size_t>(in.jqb - 1) * np, 0, np * 4);
    uint32_t crc = crc32_update(0, ac2.data(), np * nb * 4);
    crc = crc32_update(crc, compda.data(), np * ncm * 4);
    R.final_crc = crc;
  }
  if (!ex->counters(R.counters, err)) return false;
  R.exec = ex->report();
  for (int s = 0; s < 4; ++s) R.level_launches_expected += static_cast<int64_t>(R.iterations_run) * tab.sched[s].nlevels();
  R.order_sweeps = solver.order_sweeps();
  R.order_displaced = solver.order_displaced();
  // an arm without a fixture taken during the solve fails it (as in the hosted path)
  std::string ferr;
  if (!solver.finish(&ferr)) {
    R.uncovered = 1;
    report(ferr);
  }
  return true;
}

std::string texec_report_json(const TExecReport& r) {
  auto n = [](unsigned long long v) { return std::to_string(v); };
  auto d = [](double v) {
    char b[40];
    std::snprintf(b, sizeof b, "%.6f", v);
    return std::string(b);
  };
  std::string dev;
  for (char ch : r.device) {
    if (ch == '"' || ch == '\\') dev += '\\';
    dev += ch;
  }
  return "{\"device\":\"" + dev + "\",\"executor\":\"" + r.executor + "\",\"mapping\":\"" + r.mapping + "\",\"layout\":\"" + r.layout +
         "\",\"profile\":\"" + r.profile + "\",\"arena_bytes\":" + n(r.arena_bytes) + ",\"arena_allocations\":" + n(r.arena_allocations) +
         ",\"arena_late_requests\":" + n(r.arena_late_requests) + ",\"slots\":" + n(static_cast<unsigned long long>(r.slots)) +
         ",\"slot_high_water\":" + n(static_cast<unsigned long long>(r.slot_high_water)) + ",\"threads_per_block\":" +
         n(static_cast<unsigned long long>(r.threads_per_block)) + ",\"workers\":" + n(static_cast<unsigned long long>(r.workers)) +
         ",\"blocks\":" + n(static_cast<unsigned long long>(r.blocks)) + ",\"smem_bytes\":" + n(static_cast<unsigned long long>(r.smem_bytes)) +
         ",\"launches\":" + n(r.launches) + ",\"aux_launches\":" + n(r.aux_launches) + ",\"level_chunks\":" + n(r.level_chunks) +
         ",\"h2d_transfers\":" + n(r.h2d_transfers) + ",\"h2d_bytes\":" + n(r.h2d_bytes) + ",\"d2h_transfers\":" + n(r.d2h_transfers) +
         ",\"d2h_bytes\":" + n(r.d2h_bytes) + ",\"conv_d2h_transfers\":" + n(r.conv_d2h_transfers) + ",\"conv_d2h_bytes\":" + n(r.conv_d2h_bytes) +
         ",\"split_a_sweeps\":" + n(r.split_a_sweeps) +
         ",\"transposes\":" + n(static_cast<unsigned long long>(r.transposes)) + ",\"transpose_bytes\":" + n(r.transpose_bytes) +
         ",\"h2d_after_create\":" + n(r.h2d_after_create) + ",\"graph_nodes\":" + n(static_cast<unsigned long long>(r.graph_nodes)) +
         ",\"debug_launches\":" + n(r.debug_launches) + ",\"canary_checks\":" + n(r.canary_checks) + ",\"seconds_context\":" + d(r.seconds_context) +
         ",\"seconds_arena\":" + d(r.seconds_arena) + ",\"seconds_upload\":" + d(r.seconds_upload) + ",\"seconds_first_launch\":" +
         d(r.seconds_first_launch) + ",\"seconds_graph_build\":" + d(r.seconds_graph_build) + ",\"seconds_graph_update\":" +
         d(r.seconds_graph_update) + ",\"seconds_transpose\":" + d(r.seconds_transpose) + "}";
}

std::string lockstep_json(const LockstepReport& r) {
  auto n = [](long long v) { return std::to_string(v); };
  std::string s = "{\"iterations_oracle\":" + n(r.iterations_oracle) + ",\"iterations_run\":" + n(r.iterations_run) + ",\"same_iterations\":" +
                  (r.same_iterations ? "true" : "false") + ",\"sweeps\":" + n(r.sweeps) + ",\"ac2_words\":" + n(r.ac2_words) + ",\"ac2_mismatch\":" +
                  n(r.ac2_mismatch) + ",\"compda_words\":" + n(r.compda_words) + ",\"compda_mismatch\":" + n(r.compda_mismatch) + ",\"masked_q1\":" +
                  n(r.masked_q1) + ",\"conv_checks\":" + n(r.conv_checks) + ",\"conv_mismatch\":" + n(r.conv_mismatch) + ",\"visit_checks\":" +
                  n(r.visit_checks) + ",\"visit_mismatch\":" + n(r.visit_mismatch) + ",\"record_errors\":" + n(r.record_errors) + ",\"uncovered\":" + n(r.uncovered) + ",\"nonfinite\":" +
                  n(r.nonfinite) + ",\"iter_state_words\":" + n(r.iter_state_words) + ",\"level_launches_expected\":" + n(r.level_launches_expected) +
                  ",\"order_sweeps\":" + n(r.order_sweeps) + ",\"order_displaced\":" + n(r.order_displaced) +
                  ",\"mismatches\":" + n(r.mismatches()) + ",\"final_crc\":" +
                  n(r.final_crc) + ",\"accur\":[";
  for (size_t i = 0; i < r.accur.size(); ++i) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f", static_cast<double>(r.accur[i]));
    s += (i ? "," : "") + std::string(b);
  }
  s += "],\"counters\":[";
  for (int i = 0; i < kTNumCounters; ++i) s += (i ? "," : "") + n(static_cast<long long>(r.counters[i]));
  s += "],\"exec\":" + texec_report_json(r.exec) + ",\"first\":[";
  for (size_t i = 0; i < r.first.size(); ++i) {
    std::string q;
    for (char ch : r.first[i]) {
      if (ch == '"' || ch == '\\') q += '\\';
      q += ch;
    }
    s += (i ? ",\"" : "\"") + q + "\"";
  }
  return s + "]}";
}

}  // namespace swg
