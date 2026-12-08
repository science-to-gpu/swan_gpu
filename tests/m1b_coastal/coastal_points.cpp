// V0 of lane m1b-coastal-core: every recorded point task of an M1b oracle savepoint file (SWG_SP_SRCPHASE=1)
// re-run through a coastal executor's single-task replay (cpu: the cpu lane with branch witnesses; cuda: the
// device kernel, one CTA), stopped after each phase, and compared bit for bit with the oracle's phase and
// sub-source records:
//   pred · intgrl (AC2 after the EMAX rescale, columns, SINTGRL/BRKPAR/FRABRE scalars) · src.sbot · src.surf
//   (incl. DISBK) · src.snl2 · source.SWMATR (= last stage) · action · solpre · solve · rescale · adddis
//   (AC2 + every ADDDIS column) · limiter · exit.
// The reader fails closed: strict group grammar, the exact group census of the fixture's selection
// (SWG_SP_EVERY + SWG_SP_POINTS over SWG_SP_PT_ITERS, oracle/tools/swgsp.ftn90 SWGTKB), the exact ordered field
// census of every group, and non-finite words fail before any comparison.
// Usage: coastal_points <capsule.swgc> <sp.swgsp> --select every,off,lo:hi [--points "ix,iy;..."]
//                       [--backend cpu|cuda] [--mutant M] [--device N] [--json out.json]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "phys/ssurf.h"
#include "point/coastal_case.h"
#include "point/coastal_exec.h"
#include "point/swgsp.h"
#include "point/treplay.h"

namespace swg {
namespace {

const char* const kCWitnessName[kCNumWitness - kTNumWitness] = {
    "emax_rescale", "emax_no_rescale", "emax_clamp", "qb_zero", "qb_partial", "qb_one", "surf_none", "surf_bb_lt1", "surf_bb_ge1",
    "sbot_on", "sbot_off", "snl_positive", "snl_negative", "snl_floor", "snl_percir", "snl_not_percir", "sigm01_default",
    "sigm01_set", "kmespc_default", "kmespc_set", "limit_up", "limit_down", "limit_low_on", "limit_low_off", "etot_zero",
    "etot_positive"};

struct Report {
  int64_t visits = 0, slot1 = 0, tasks = 0, groups = 0, fields = 0;
  int64_t checks = 0, values = 0, mismatches = 0, nonfinite = 0, masked_q1 = 0;
  int64_t n_dry = 0, n_noupwind = 0, n_nobins = 0, n_active = 0, n_pred = 0, n_rescaled = 0, n_snl_identity = 0;
  unsigned long long counters[kTNumCounters] = {};
  unsigned long long ccounters[kCNumCounters] = {};
  unsigned long long witness[kCNumWitness + 1] = {};
  std::vector<std::string> first;
  std::map<std::string, int64_t> phase_checks;
};

struct Group {
  std::map<std::string, const SpRecord*> r;
  std::vector<const SpRecord*> order;
  const SpRecord* get(const std::string& n) const {
    auto it = r.find(n);
    return it == r.end() ? nullptr : it->second;
  }
};

struct Field {
  std::string name;
  int32_t dtype, ndims, n[3];
};

std::string where(const SpRecord& e) {
  return "iteration " + std::to_string(e.iter) + " sweep " + std::to_string(e.sweep) + " rank " + std::to_string(e.rank) + " point (" +
         std::to_string(e.ix) + "," + std::to_string(e.iy) + ")";
}

int64_t nonfinite(const float* a, int64_t n) {
  int64_t b = 0;
  for (int64_t i = 0; i < n; ++i) {
    uint32_t u;
    std::memcpy(&u, &a[i], 4);
    b += (u & 0x7f800000u) == 0x7f800000u;
  }
  return b;
}

struct Ctx {
  const CInput& in;
  const TTables& tab;
  const CTables& ct;
  const SpFile& sp;
  CExec* ex;
  Report* R;
  std::string* err;
  int32_t max_report = 8;
  int32_t jmatd = 0, jmatr = 0, mswmatr = 0, mlswmat = 0, micmax = 0;
  std::vector<float> ac2, cols, xcols, slot;
  std::map<int64_t, int32_t> index[4];
  Ctx(const CInput& i, const TTables& t, const CTables& c, const SpFile& s, CExec* x, Report* r, std::string* e)
      : in(i), tab(t), ct(c), sp(s), ex(x), R(r), err(e) {}

  void note(const std::string& s) {
    if (static_cast<int32_t>(R->first.size()) < max_report) R->first.push_back(s);
  }
  // FP32 comparison; a non-finite word on either side fails on its own before the bitwise test
  void cmp(const SpRecord& e, const std::string& phase, const std::string& what, const float* got, const float* want, int64_t n,
           int32_t mdc = 0) {
    ++R->checks;
    ++R->phase_checks[phase];
    R->values += n;
    const int64_t bw = nonfinite(want, n), bg = nonfinite(got, n);
    if (bw || bg) {
      R->nonfinite += bw + bg;
      note(where(e) + " phase " + phase + " " + what + ": " + std::to_string(bw) + " oracle / " + std::to_string(bg) + " port words non-finite");
      return;
    }
    if (std::memcmp(got, want, static_cast<size_t>(n) * 4) == 0) return;
    int64_t bad = 0, fi = -1;
    for (int64_t i = 0; i < n; ++i)
      if (std::memcmp(&got[i], &want[i], 4) != 0) {
        if (fi < 0) fi = i;
        ++bad;
      }
    R->mismatches += bad;
    char buf[320];
    uint32_t gu, wu;
    std::memcpy(&gu, &got[fi], 4);
    std::memcpy(&wu, &want[fi], 4);
    const std::string loc = mdc > 0 ? "(id " + std::to_string(fi % mdc + 1) + ", is " + std::to_string(fi / mdc + 1) + ")" : "[" + std::to_string(fi + 1) + "]";
    std::snprintf(buf, sizeof buf, " phase %s %s %s: got %.9g (0x%08x) want %.9g (0x%08x), %lld of %lld words differ", phase.c_str(), what.c_str(),
                  loc.c_str(), static_cast<double>(got[fi]), gu, static_cast<double>(want[fi]), wu, static_cast<long long>(bad),
                  static_cast<long long>(n));
    note(where(e) + buf);
  }
  void cmpi(const SpRecord& e, const std::string& phase, const std::string& what, const int32_t* got, const int32_t* want, int64_t n) {
    ++R->checks;
    ++R->phase_checks[phase];
    R->values += n;
    for (int64_t i = 0; i < n; ++i)
      if (got[i] != want[i]) {
        ++R->mismatches;
        note(where(e) + " phase " + phase + " " + what + "[" + std::to_string(i + 1) + "]: got " + std::to_string(got[i]) + " want " +
             std::to_string(want[i]));
      }
  }
  void finite(const SpRecord& e, const std::string& what, const float* a, int64_t n) {
    const int64_t b = nonfinite(a, n);
    if (b) {
      R->nonfinite += b;
      note(where(e) + " " + what + ": " + std::to_string(b) + " oracle words non-finite");
    }
  }
};

inline int32_t rk(int32_t n2, int32_t n3) { return n3 != 1 ? 3 : (n2 != 1 ? 2 : 1); }

// The ordered records of one selected task (oracle/tools/instrument.py SWOMPU + the m1b-fixtures sub-source records).
std::vector<Field> expected_fields(const Ctx& c, int32_t nic, int cls, bool pred) {
  const CInput& ci = c.in;
  const TInput& in = ci.t;
  const int32_t mdc = in.mdc, msc = in.msc, mcm = in.mcmvar, mic = c.micmax;
  std::vector<Field> f;
  auto add = [&](const std::string& name, int32_t dt, int32_t n1, int32_t n2, int32_t n3) { f.push_back({name, dt, rk(n2, n3), {n1, n2, n3}}); };
  auto addr = [&](const std::string& name, int32_t dt, int32_t nd, int32_t n1, int32_t n2, int32_t n3) { f.push_back({name, dt, nd, {n1, n2, n3}}); };
  auto ptx = [&](const std::string& ph) {
    f.push_back({"pt." + ph + ".AC2", 2, 2, {mdc, msc, 1}});
    f.push_back({"pt." + ph + ".COMPDA", 2, 1, {mcm, 1, 1}});
  };
  add("pt.entry.stencil", 1, 3 * mic + 4, 1, 1);
  addr("pt.entry.AC2", 2, 3, mdc, msc, nic);
  addr("pt.entry.COMPDA", 2, 2, mcm, nic, 1);
  if (cls >= 1) {
    for (const char* n : {"pt.psel.KWAVE", "pt.psel.CGO", "pt.psel.DMW"}) add(n, 2, msc, mic, 1);
    add("pt.psel.CAX", 2, mdc, msc, mic);
    add("pt.psel.CAY", 2, mdc, msc, mic);
    add("pt.psel.RDX", 2, 2, 1, 1);
    add("pt.psel.RDY", 2, 2, 1, 1);
    add("pt.psel.IDCMIN", 1, msc, 1, 1);
    add("pt.psel.IDCMAX", 1, msc, 1, 1);
    add("pt.psel.ISCMIN", 1, mdc, 1, 1);
    add("pt.psel.ISCMAX", 1, mdc, 1, 1);
    add("pt.psel.ANYBIN", 3, mdc, msc, 1);
    for (const char* n : {"pt.psel.IDTOT", "pt.psel.ISTOT", "pt.psel.IDDLOW", "pt.psel.IDDTOP", "pt.psel.ISSTOP"}) add(n, 1, 1, 1, 1);
    add("pt.prosd.CAS", 2, mdc, msc, mic);
    add("pt.prosd.CAD", 2, mdc, msc, mic);
  }
  if (cls == 2) {
    add("pt.wind.UFRIC", 2, 1, 1, 1);
    add("pt.wind.FPM", 2, 1, 1, 1);
    if (pred) ptx("pred");
    ptx("intgrl");
    for (const char* n : {"pt.intgrl.AC2TOT", "pt.intgrl.ETOT", "pt.intgrl.ABRBOT", "pt.intgrl.HS", "pt.intgrl.QBLOC", "pt.intgrl.HM",
                          "pt.intgrl.KMESPC", "pt.intgrl.SMEBRK"})
      add(n, 2, 1, 1, 1);
    if (in.isurf >= 1) add("pt.intgrl.KTETA", 2, 1, 1, 1);
    if (in.ibot >= 1) {
      add("pt.src.sbot.IMATRA", 2, mdc, msc, 1);
      add("pt.src.sbot.IMATDA", 2, mdc, msc, 1);
      add("pt.src.sbot.ABRBOT", 2, 1, 1, 1);
      add("pt.src.sbot.UBOT", 2, 1, 1, 1);
    }
    if (in.isurf >= 1) {
      add("pt.src.surf.IMATRA", 2, mdc, msc, 1);
      add("pt.src.surf.IMATDA", 2, mdc, msc, 1);
      for (const char* n : {"pt.src.surf.QBLOC", "pt.src.surf.HM", "pt.src.surf.ETOT", "pt.src.surf.KTETA", "pt.src.surf.SMEBRK", "pt.src.surf.DISBK"})
        add(n, 2, 1, 1, 1);
    }
    if (c.ct.cp.snl2) {
      add("pt.src.snl2.IMATRA", 2, mdc, msc, 1);
      add("pt.src.snl2.IMATDA", 2, mdc, msc, 1);
      add("pt.src.snl2.URSELL", 2, 1, 1, 1);
    }
    add("pt.source.SWMATR", 2, mdc, msc, c.mswmatr);
    ptx("source");
    add("pt.source.ALIMW", 2, mdc, msc, 1);
    add("pt.source.GROWW", 3, mdc, msc, 1);
    add("pt.action.SWMATR", 2, mdc, msc, c.mswmatr);
    add("pt.action.LSWMAT", 3, mdc, msc, c.mlswmat);
    add("pt.solpre.SWMATR", 2, mdc, msc, c.mswmatr);
    ptx("solpre");
    ptx("solve");
    ptx("rescale");
    ptx("adddis");
    ptx("limiter");
  }
  ptx("exit");
  return f;
}

int task_class(const Ctx& c, const SpRecord& e, const std::vector<int32_t>& st, const TTask** tp) {
  *tp = nullptr;
  if (st[4] <= 1) return 0;
  auto it = c.index[e.sweep - 1].find(static_cast<int64_t>(e.iy) * 100000 + e.ix);
  if (it == c.index[e.sweep - 1].end()) return -1;
  const TTask& t = c.tab.tasks[e.sweep - 1][static_cast<size_t>(it->second)];
  *tp = &t;
  return (t.flags & (kTDry | kTNoUpwind)) ? 0 : (t.flags & kTNoBins) ? 1 : 2;
}

bool check_group(Ctx& c, const Group& g) {
  const SpRecord& e = *g.order.front();
  auto bad = [&](const std::string& m) {
    *c.err = "coastal replay: group at " + where(e) + ": " + m;
    return false;
  };
  if (e.dtype != 1 || e.ndims != 1 || e.shape[0] != 3 * c.micmax + 4) return bad("malformed pt.entry.stencil");
  std::vector<int32_t> st;
  if (!c.sp.read_i32(e, &st, c.err)) return false;
  const int32_t nic = st[2];
  const int32_t nic_want = st[4] > 1 ? (c.in.t.propsc == 2 ? 7 : c.in.t.propsc == 3 ? 13 : 5) : 1;
  if (st[3] != c.in.t.propsc || nic != nic_want) return bad("stencil header PROPSC/NIC differ from the capsule's");
  const TTask* t = nullptr;
  const int cls = task_class(c, e, st, &t);
  if (cls < 0) return bad("no task of the schedule at this point");
  const bool pred = c.in.t.icond != 4 && e.iter == 1 && c.in.t.nstatc == 0;
  const std::vector<Field> want = expected_fields(c, nic, cls, pred);
  for (size_t i = 0; i < want.size() || i < g.order.size(); ++i) {
    if (i >= g.order.size()) return bad("field " + std::to_string(i + 1) + " missing: expected " + want[i].name);
    const SpRecord& r = *g.order[i];
    if (i >= want.size()) return bad("unexpected field " + r.name);
    const Field& f = want[i];
    if (r.name != f.name || r.dtype != f.dtype || r.elsize != 4 || r.ndims != f.ndims || r.shape[0] != f.n[0] || r.shape[1] != f.n[1] ||
        r.shape[2] != f.n[2])
      return bad("field " + std::to_string(i + 1) + " is " + r.name + " (kind " + std::to_string(r.dtype) + ", rank " + std::to_string(r.ndims) +
                 ", " + std::to_string(r.shape[0]) + "x" + std::to_string(r.shape[1]) + "x" + std::to_string(r.shape[2]) + "), expected " + f.name +
                 " (kind " + std::to_string(f.dtype) + ", rank " + std::to_string(f.ndims) + ", " + std::to_string(f.n[0]) + "x" +
                 std::to_string(f.n[1]) + "x" + std::to_string(f.n[2]) + ")");
  }
  c.R->fields += static_cast<int64_t>(g.order.size());
  return true;
}

bool process(Ctx& c, const Group& g) {
  const SpRecord& e = *g.get("pt.entry.stencil");
  Report& R = *c.R;
  const TInput& in = c.in.t;
  const CParams& cp = c.ct.cp;
  ++R.visits;
  std::vector<int32_t> st;
  if (!c.sp.read_i32(e, &st, c.err)) return false;
  const int32_t nic = st[2];
  const int32_t* ok = &st[4];
  std::vector<float> w, w2;
  if (ok[0] <= 1) {  // slot-1 visit: not a task of the port; its payloads must be finite (Q1 JQB excepted)
    ++R.slot1;
    for (const char* n : {"pt.entry.AC2", "pt.exit.AC2"}) {
      if (!c.sp.read_f32(*g.get(n), &w, c.err)) return false;
      c.finite(e, n, w.data(), static_cast<int64_t>(w.size()));
    }
    return true;
  }
  const TTask* tp = nullptr;
  task_class(c, e, st, &tp);
  const TTask t = *tp;
  ++R.tasks;
  const int32_t mdc = in.mdc, msc = in.msc, nb = mdc * msc, np = in.mcgrd, mcm = in.mcmvar;
  const size_t k0 = static_cast<size_t>(ok[0] - 1);
  {
    int32_t got[6] = {t.k[0], t.k[1], t.k[2], t.k[3], t.k[4], t.rank};
    int32_t want[6] = {ok[0], ok[1], ok[2], ok[3], ok[4], e.rank};
    c.cmpi(e, "entry", "KCGRD(1..5),rank", got, want, 6);
  }
  const bool pred = g.get("pt.pred.AC2") != nullptr;
  if (t.flags & kTDry) ++R.n_dry;
  else if (t.flags & kTNoUpwind) ++R.n_noupwind;
  else if (t.flags & kTNoBins) ++R.n_nobins;
  else {
    ++R.n_active;
    if (pred) ++R.n_pred;
  }
  std::vector<float> eac2, ecomp;
  if (!c.sp.read_f32(*g.get("pt.entry.AC2"), &eac2, c.err) || !c.sp.read_f32(*g.get("pt.entry.COMPDA"), &ecomp, c.err)) return false;
  c.finite(e, "entry AC2", eac2.data(), static_cast<int64_t>(eac2.size()));
  const int32_t jcol[kNumCols] = {in.jhs, in.jubot, in.jpbot, in.jqb, in.jursel, in.jbiph};
  // the COMPDA columns the port owns: column j -> (fixed col | xslot); an xslot wins (it is the column's last writer)
  std::vector<int32_t> own_fixed(static_cast<size_t>(mcm) + 1, -1), own_x(static_cast<size_t>(mcm) + 1, -1);
  for (int32_t cc = 0; cc < kNumCols; ++cc) own_fixed[static_cast<size_t>(jcol[cc])] = cc;
  for (int32_t x = 0; x < cp.nx; ++x) own_x[static_cast<size_t>(c.ct.xcol_j[static_cast<size_t>(x)])] = x;
  auto qb_masked = [&](int32_t j) { return j == in.jqb && in.isurf == 0 && own_x[static_cast<size_t>(j)] < 0; };
  for (int32_t ic = 0; ic < nic; ++ic)
    for (int32_t j = 1; j <= mcm; ++j)
      if (!qb_masked(j)) c.finite(e, "entry COMPDA", &ecomp[static_cast<size_t>(ic * mcm + j - 1)], 1);
  auto inject = [&]() {
    for (int32_t ic = 0; ic < nic; ++ic)
      std::memcpy(&c.ac2[static_cast<size_t>(ok[ic] - 1) * static_cast<size_t>(nb)], &eac2[static_cast<size_t>(ic) * static_cast<size_t>(nb)],
                  static_cast<size_t>(nb) * 4);
    for (int32_t cc = 0; cc < kNumCols; ++cc) c.cols[static_cast<size_t>(cc) * static_cast<size_t>(np) + k0] = ecomp[static_cast<size_t>(jcol[cc] - 1)];
    for (int32_t x = 0; x < cp.nx; ++x)
      c.xcols[static_cast<size_t>(x) * static_cast<size_t>(np) + k0] = ecomp[static_cast<size_t>(c.ct.xcol_j[static_cast<size_t>(x)] - 1)];
  };
  bool run_ok = true;
  auto run = [&](int32_t stop) {
    if (!run_ok) return;
    inject();
    TParams p = c.tab.params;
    p.predictor = pred ? 1 : 0;
    p.stop_after = stop;
    unsigned long long cnt[kTNumCounters] = {}, ccn[kCNumCounters] = {};
    c.ex->set_witness(stop == kPhAll ? R.witness : nullptr);
    if (!c.ex->replay_coastal(t, p, c.ac2.data(), c.cols.data(), c.xcols.data(), c.slot.data(), cnt, ccn, c.err)) {
      run_ok = false;
      return;
    }
    if (stop == kPhAll) {
      for (int32_t i = 0; i < kTNumCounters; ++i) R.counters[i] += cnt[i];
      for (int32_t i = 0; i < kCNumCounters; ++i) R.ccounters[i] += ccn[i];
      if (ccn[kCCntEmaxRescale]) ++R.n_rescaled;
    }
  };
  const float* own = &c.ac2[k0 * static_cast<size_t>(nb)];
  const float* scal = c.slot.data() + cp.ws.scal;
  auto colv = [&](int32_t j) -> float {
    if (own_x[static_cast<size_t>(j)] >= 0) return c.xcols[static_cast<size_t>(own_x[static_cast<size_t>(j)]) * static_cast<size_t>(np) + k0];
    return c.cols[static_cast<size_t>(own_fixed[static_cast<size_t>(j)]) * static_cast<size_t>(np) + k0];
  };
  // every owned COMPDA column of the own point against the oracle's COMPDA row of the phase
  auto cmp_compda = [&](const std::string& ph, const std::vector<float>& row) {
    for (int32_t j = 1; j <= mcm; ++j) {
      if (own_fixed[static_cast<size_t>(j)] < 0 && own_x[static_cast<size_t>(j)] < 0) continue;
      if (qb_masked(j)) {
        ++R.masked_q1;
        continue;
      }
      const float gv = colv(j);
      c.cmp(e, ph, "COMPDA(" + std::to_string(j) + ")", &gv, &row[static_cast<size_t>(j - 1)], 1);
    }
  };
  auto ac2_and_compda = [&](const std::string& ph) -> bool {
    if (!c.sp.read_f32(*g.get("pt." + ph + ".AC2"), &w, c.err) || !c.sp.read_f32(*g.get("pt." + ph + ".COMPDA"), &w2, c.err)) return false;
    c.cmp(e, ph, "AC2", own, w.data(), nb, mdc);
    cmp_compda(ph, w2);
    return true;
  };
  auto scalar = [&](const std::string& rec, const std::string& ph, float got) -> bool {
    if (!c.sp.read_f32(*g.get(rec), &w, c.err)) return false;
    c.cmp(e, ph, rec, &got, w.data(), 1);
    return true;
  };
  auto matrix = [&](const std::string& ph, const std::string& ra, const std::string& da) -> bool {
    if (!c.sp.read_f32(*g.get(ra), &w, c.err) || !c.sp.read_f32(*g.get(da), &w2, c.err)) return false;
    c.cmp(e, ph, "IMATRA", c.slot.data(), w.data(), nb, mdc);
    c.cmp(e, ph, "IMATDA", c.slot.data() + nb, w2.data(), nb, mdc);
    return true;
  };
  auto swmatr = [&](const std::string& ph, bool all4) -> bool {
    if (!c.sp.read_f32(*g.get("pt." + ph + ".SWMATR"), &w, c.err)) return false;
    c.finite(e, "pt." + ph + ".SWMATR", w.data(), static_cast<int64_t>(w.size()));
    const size_t n = static_cast<size_t>(nb);
    c.cmp(e, ph, "IMATRA", c.slot.data(), &w[static_cast<size_t>(c.jmatr - 1) * n], nb, mdc);
    c.cmp(e, ph, "IMATDA", c.slot.data() + nb, &w[static_cast<size_t>(c.jmatd - 1) * n], nb, mdc);
    if (all4) {
      c.cmp(e, ph, "IMATLA", c.slot.data() + 2 * nb, &w[static_cast<size_t>(3 - 1) * n], nb, mdc);
      c.cmp(e, ph, "IMATUA", c.slot.data() + 3 * nb, &w[static_cast<size_t>(4 - 1) * n], nb, mdc);
    }
    return true;
  };

  const bool active = !(t.flags & (kTDry | kTNoUpwind | kTNoBins));
  if (active) {
    // selection: sector (the transport replay judges the rest of SWPSEL/SPROSD on the same tables)
    std::vector<int32_t> lo, hi, ss;
    if (!c.sp.read_i32(*g.get("pt.psel.IDDLOW"), &lo, c.err) || !c.sp.read_i32(*g.get("pt.psel.IDDTOP"), &hi, c.err) ||
        !c.sp.read_i32(*g.get("pt.psel.ISSTOP"), &ss, c.err))
      return false;
    const int32_t gs[3] = {t.idcmin, t.idcmax, msc}, ws3[3] = {lo[0], hi[0], ss[0]};
    c.cmpi(e, "psel", "IDDLOW,IDDTOP,ISSTOP", gs, ws3, 3);
    if (pred) {
      run(kPhPred);
      if (!c.sp.read_f32(*g.get("pt.pred.AC2"), &w, c.err)) return false;
      c.cmp(e, "pred", "AC2", own, w.data(), nb, mdc);
    }
    run(kPhIntgrl);
    if (!ac2_and_compda("intgrl")) return false;
    {
      const float hs = c.cols[static_cast<size_t>(kColHS) * static_cast<size_t>(np) + k0];
      if (!scalar("pt.intgrl.ETOT", "intgrl", scal[kSEtot]) || !scalar("pt.intgrl.HS", "intgrl", hs) ||
          !scalar("pt.intgrl.HM", "intgrl", scal[kSHm]) || !scalar("pt.intgrl.KMESPC", "intgrl", scal[kSKmespc]) ||
          !scalar("pt.intgrl.SMEBRK", "intgrl", scal[kSSmebrk]))
        return false;
      if (in.isurf >= 1) {
        if (!scalar("pt.intgrl.QBLOC", "intgrl", scal[kSQb]) || !scalar("pt.intgrl.KTETA", "intgrl", cp.kteta)) return false;
      } else {
        ++R.masked_q1;
      }
      if (!c.sp.read_f32(*g.get("pt.intgrl.ABRBOT"), &w, c.err)) return false;  // not read by SBOT IBOT = 1
      c.finite(e, "pt.intgrl.ABRBOT", w.data(), 1);
    }
    if (in.ibot >= 1) {
      run(kCPhSbot);
      if (!matrix("src.sbot", "pt.src.sbot.IMATRA", "pt.src.sbot.IMATDA")) return false;
      const float ub = c.cols[static_cast<size_t>(kColUBOT) * static_cast<size_t>(np) + k0];
      if (!scalar("pt.src.sbot.UBOT", "src.sbot", ub)) return false;
      if (!c.sp.read_f32(*g.get("pt.src.sbot.ABRBOT"), &w, c.err)) return false;
      c.finite(e, "pt.src.sbot.ABRBOT", w.data(), 1);
    }
    if (in.isurf >= 1) {
      run(kCPhSurf);
      if (!matrix("src.surf", "pt.src.surf.IMATRA", "pt.src.surf.IMATDA")) return false;
      if (!scalar("pt.src.surf.QBLOC", "src.surf", scal[kSQb]) || !scalar("pt.src.surf.HM", "src.surf", scal[kSHm]) ||
          !scalar("pt.src.surf.ETOT", "src.surf", scal[kSEtot]) || !scalar("pt.src.surf.KTETA", "src.surf", cp.kteta) ||
          !scalar("pt.src.surf.SMEBRK", "src.surf", scal[kSSmebrk]))
        return false;
      // DISBK: SSURF's bulk output (swancom2.ftn:2161), recomputed from the kernel's own scalars
      const phys::SurfScalars s2 = phys::ssurf_scalars(scal[kSEtot], scal[kSHm], scal[kSQb], scal[kSSmebrk], cp.kteta, cp.psurf1, cp.pi);
      if (!scalar("pt.src.surf.DISBK", "src.surf", s2.disbk)) return false;
    }
    run(kCPhSource);
    if (cp.snl2) {
      if (!matrix("src.snl2", "pt.src.snl2.IMATRA", "pt.src.snl2.IMATDA")) return false;
      const float ur = c.cols[static_cast<size_t>(kColURSELL) * static_cast<size_t>(np) + k0];
      if (!scalar("pt.src.snl2.URSELL", "src.snl2", ur)) return false;
    }
    if (!swmatr("source", false)) return false;
    if (!ac2_and_compda("source")) return false;
    // identity: the last stage snapshot equals SOURCE's JMATR / JMATD (IBRAG = 0, no obstacles)
    {
      std::string last = cp.snl2 ? "snl2" : (in.isurf >= 1 ? "surf" : "sbot");
      std::vector<float> a, b, sw;
      if (!c.sp.read_f32(*g.get("pt.src." + last + ".IMATRA"), &a, c.err) || !c.sp.read_f32(*g.get("pt.src." + last + ".IMATDA"), &b, c.err) ||
          !c.sp.read_f32(*g.get("pt.source.SWMATR"), &sw, c.err))
        return false;
      c.cmp(e, "identity", "last stage IMATRA", a.data(), &sw[static_cast<size_t>(c.jmatr - 1) * static_cast<size_t>(nb)], nb, mdc);
      c.cmp(e, "identity", "last stage IMATDA", b.data(), &sw[static_cast<size_t>(c.jmatd - 1) * static_cast<size_t>(nb)], nb, mdc);
      ++R.n_snl_identity;
    }
    if (!c.sp.read_f32(*g.get("pt.source.ALIMW"), &w, c.err)) return false;
    c.finite(e, "pt.source.ALIMW", w.data(), nb);
    run(kPhAction);
    if (!swmatr("action", true)) return false;
    run(kPhSolpre);
    if (!swmatr("solpre", true)) return false;
    if (!ac2_and_compda("solpre")) return false;
    run(kPhSolve);
    if (!ac2_and_compda("solve")) return false;
    run(kPhRescale);
    if (!ac2_and_compda("rescale")) return false;
    if (cp.ladds) {
      run(kCPhAddDis);
      if (!ac2_and_compda("adddis")) return false;
    } else {
      if (!c.sp.read_f32(*g.get("pt.adddis.AC2"), &w, c.err)) return false;
      c.cmp(e, "adddis", "AC2", own, w.data(), nb, mdc);
    }
    run(kPhAll);
    if (!ac2_and_compda("limiter")) return false;
  } else {
    run(kPhAll);
  }
  if (!ac2_and_compda("exit")) return false;
  return run_ok;
}

// Phase latency probe (diagnostic, not a gate criterion): the single-task replay of one active task with every
// stop code, `reps` times each; the median wall time per stop (constant transfer overhead included).
std::string phase_latency(Ctx& c, const TTask& t, int32_t reps) {
  const int32_t stops[] = {kPhPred, kPhIntgrl, kCPhSbot, kCPhSurf, kCPhSource, kPhAction, kPhSolpre, kPhSolve, kPhRescale, kCPhAddDis, kPhAll};
  const char* names[] = {"pred", "intgrl", "src.sbot", "src.surf", "source", "action", "solpre", "solve", "rescale", "adddis", "all"};
  std::string s = "{";
  for (size_t i = 0; i < sizeof(stops) / sizeof(stops[0]); ++i) {
    std::vector<double> v;
    for (int32_t r = 0; r < reps; ++r) {
      TParams p = c.tab.params;
      p.predictor = 0;
      p.stop_after = stops[i];
      unsigned long long cnt[kTNumCounters] = {}, ccn[kCNumCounters] = {};
      c.ex->set_witness(nullptr);
      const auto t0 = std::chrono::steady_clock::now();
      if (!c.ex->replay_coastal(t, p, c.ac2.data(), c.cols.data(), c.xcols.data(), c.slot.data(), cnt, ccn, c.err)) return "null";
      v.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6);
    }
    std::sort(v.begin(), v.end());
    char b[64];
    std::snprintf(b, sizeof b, "%s\"%s\":%.1f", i ? "," : "", names[i], v[v.size() / 2]);
    s += b;
  }
  return s + "}";
}

std::string json_report(const Report& r, const std::string& backend, const std::string& why, const CTables& ct) {
  auto n = [](long long v) { return std::to_string(v); };
  std::string s = "{\"backend\":\"" + backend + "\",\"mutant\":" + n(ct.cp.mutant) + ",\"admissible_why\":\"" + why + "\",\"visits\":" + n(r.visits) + ",\"slot1_visits\":" + n(r.slot1) +
                  ",\"tasks\":" + n(r.tasks) + ",\"groups\":" + n(r.groups) + ",\"fields\":" + n(r.fields) + ",\"checks\":" + n(r.checks) +
                  ",\"values\":" + n(r.values) + ",\"mismatches\":" + n(r.mismatches) + ",\"nonfinite\":" + n(r.nonfinite) +
                  ",\"masked_q1\":" + n(r.masked_q1) + ",\"group_census\":\"exact\",\"classes\":{\"dry\":" + n(r.n_dry) +
                  ",\"no_upwind\":" + n(r.n_noupwind) + ",\"no_bins\":" + n(r.n_nobins) + ",\"active\":" + n(r.n_active) +
                  ",\"predictor\":" + n(r.n_pred) + ",\"emax_rescaled\":" + n(r.n_rescaled) + ",\"stage_identity\":" + n(r.n_snl_identity) +
                  "},\"tables\":{\"sbot_on\":" + n(ct.sbot_on) + ",\"percir_tasks\":" + n(ct.percir_tasks) + ",\"sector_tasks\":" +
                  n(ct.sector_tasks) + ",\"nx\":" + n(ct.cp.nx) + ",\"limiter\":" + n(ct.cp.limiter) + ",\"snl2\":" + n(ct.cp.snl2) +
                  ",\"ladds\":" + n(ct.cp.ladds) + "},\"phase_checks\":{";
  bool f = true;
  for (const auto& kv : r.phase_checks) {
    s += std::string(f ? "\"" : ",\"") + kv.first + "\":" + n(kv.second);
    f = false;
  }
  s += "},\"arms\":{";
  const bool wit = backend == "cpu";
  for (int i = 0; i < kCNumWitness; ++i) {
    const char* nm = i < kTNumWitness ? kTWitnessName[i] : kCWitnessName[i - kTNumWitness];
    s += std::string(i ? ",\"" : "\"") + nm + "\":" + (wit ? n(static_cast<long long>(r.witness[i])) : std::string("null"));
  }
  s += "},\"cross_group_reads_without_barrier\":" + (wit ? n(static_cast<long long>(r.witness[kCNumWitness])) : std::string("null")) +
       ",\"counters\":{";
  for (int i = 0; i < kTNumCounters; ++i) s += std::string(i ? ",\"t" : "\"t") + n(i) + "\":" + n(static_cast<long long>(r.counters[i]));
  for (int i = 0; i < kCNumCounters; ++i) s += std::string(",\"") + coastal_counter_name(i) + "\":" + n(static_cast<long long>(r.ccounters[i]));
  s += "},\"first\":[";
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

}  // namespace
}  // namespace swg

int main(int argc, char** argv) {
  using namespace swg;
  if (argc < 3) {
    std::fprintf(stderr, "usage: coastal_points <capsule> <savepoints> --select every,off,lo:hi [--points ix,iy;...] [--backend cpu|cuda] "
                         "[--mutant M] [--device N] [--json file]\n");
    return 2;
  }
  std::string json, backend = "cpu", points;
  int32_t latency_reps = 0;
  int32_t every = 0, off = 0, plo = 1, phi = 1, mutant = 0, device = 0;
  for (int i = 3; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--select") && i + 1 < argc) {
      if (std::sscanf(argv[++i], "%d,%d,%d:%d", &every, &off, &plo, &phi) != 4 || every <= 0) return 2;
    } else if (!std::strcmp(argv[i], "--points") && i + 1 < argc) points = argv[++i];
    else if (!std::strcmp(argv[i], "--backend") && i + 1 < argc) backend = argv[++i];
    else if (!std::strcmp(argv[i], "--mutant") && i + 1 < argc) mutant = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--device") && i + 1 < argc) device = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
    else if (!std::strcmp(argv[i], "--latency") && i + 1 < argc) latency_reps = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  if (every <= 0) {
    std::fprintf(stderr, "--select is required (the census is always exact)\n");
    return 2;
  }
  std::set<std::pair<int32_t, int32_t>> psel;
  for (size_t p = 0; p < points.size();) {
    size_t q = points.find(';', p);
    if (q == std::string::npos) q = points.size();
    int32_t ix = 0, iy = 0;
    if (std::sscanf(points.substr(p, q - p).c_str(), "%d,%d", &ix, &iy) != 2) return 2;
    psel.insert({ix, iy});
    p = q + 1;
  }
  std::string err;
  Capsule cap;
  if (!cap.load(argv[1], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  CapsuleSource src(cap);
  CInput in;
  TTables tab;
  CTables ct;
  std::string why;
  if (!load_cinput(src, &in, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  if (!coastal_admissible(in, &why)) {
    std::fprintf(stderr, "coastal replay: the capsule is not admissible: %s\n", why.c_str());
    return 2;
  }
  TBuildOptions bopt;
  if (!build_tables(in.t, bopt, &tab, &err) || !build_coastal_tables(in, tab, &ct, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  ct.cp.mutant = mutant;
  SpFile sp;
  if (!sp.open(argv[2], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  // a mutant needs the validation-only mutant executor (swg_coastal_val, linked into this tool only)
  std::unique_ptr<CExec> ex = make_cexec(backend, mutant != kCMutNone, &err);
  if (!ex) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  TExecSpec spec;
  spec.ncase = 1;
  spec.tab = &tab;
  spec.spcsig = in.t.spcsig;
  spec.device_ordinal = device;
  spec.budget_bytes = coastal_budget_bytes(1, in.t.mcgrd, in.t.mdc, in.t.msc, ct.cp.nx, ct.ws_reals, tab.max_width);
  if (!ex->create_coastal(spec, ct, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  Report rep;
  Ctx c(in, tab, ct, sp, ex.get(), &rep, &err);
  // solve metadata
  const SpRecord* sw = sp.first("solve.swmatr.cols", 1);
  const SpRecord* sd = sp.first("solve.dims", 1);
  std::vector<int32_t> swc, dm;
  if (!sw || !sd || !sp.read_i32(*sw, &swc, &err) || !sp.read_i32(*sd, &dm, &err) || swc.size() < 4 || dm.size() != 22) {
    std::fprintf(stderr, "coastal replay: missing solve.swmatr.cols / solve.dims\n");
    return 2;
  }
  if (dm[3] != in.t.mcgrd || dm[4] != in.t.mdc || dm[5] != in.t.msc || dm[6] != in.t.mcmvar || swc[2] != 3 || swc[3] != 4) {
    std::fprintf(stderr, "coastal replay: solve.dims / matrix columns differ from the capsule's\n");
    return 2;
  }
  c.jmatd = swc[0];
  c.jmatr = swc[1];
  c.mswmatr = dm[7];
  c.mlswmat = dm[8];
  c.micmax = dm[9];
  const size_t np = static_cast<size_t>(in.t.mcgrd), nb = static_cast<size_t>(in.t.mdc * in.t.msc);
  c.ac2.assign(np * nb, 0.f);
  c.cols.assign(static_cast<size_t>(kNumCols) * np, 0.f);
  c.xcols.assign(static_cast<size_t>(ct.cp.nx > 0 ? ct.cp.nx : 1) * np, 0.f);
  c.slot.assign(static_cast<size_t>(ex->slot_reals()), 0.f);
  if (ex->slot_reals() < ct.ws_reals) {
    std::fprintf(stderr, "coastal replay: executor slot smaller than the coastal workspace\n");
    return 2;
  }
  for (int s = 0; s < 4; ++s)
    for (size_t i = 0; i < tab.tasks[s].size(); ++i) c.index[s][static_cast<int64_t>(tab.tasks[s][i].iy) * 100000 + tab.tasks[s][i].ix] = static_cast<int32_t>(i);
  // pass 1: group grammar
  std::vector<Group> groups;
  std::map<int64_t, const SpRecord*> visit;
  {
    Group cur;
    bool open = false;
    for (const SpRecord& r : sp.records()) {
      if (r.isolve != 1) continue;
      if (r.cls != 2) {
        if (open) {
          std::fprintf(stderr, "coastal replay: record %s inside an open point group\n", r.name.c_str());
          return 1;
        }
        if (r.name == "visit" && !visit.emplace(static_cast<int64_t>(r.iter) * 8 + r.sweep, &r).second) {
          std::fprintf(stderr, "coastal replay: duplicate visit record\n");
          return 1;
        }
        continue;
      }
      if (r.name == "pt.entry.stencil") {
        if (open) {
          std::fprintf(stderr, "coastal replay: group at %s has no pt.exit.COMPDA\n", where(*cur.order.front()).c_str());
          return 1;
        }
        cur = Group{};
        open = true;
      } else if (!open) {
        std::fprintf(stderr, "coastal replay: record %s outside a point group\n", r.name.c_str());
        return 1;
      } else {
        const SpRecord& h = *cur.order.front();
        if (r.iter != h.iter || r.sweep != h.sweep || r.ix != h.ix || r.iy != h.iy || r.rank != h.rank) {
          std::fprintf(stderr, "coastal replay: record %s key differs from its group's\n", r.name.c_str());
          return 1;
        }
      }
      if (!cur.r.emplace(r.name, &r).second) {
        std::fprintf(stderr, "coastal replay: duplicate field %s at %s\n", r.name.c_str(), where(r).c_str());
        return 1;
      }
      cur.order.push_back(&r);
      if (r.name == "pt.exit.COMPDA") {
        groups.push_back(cur);
        open = false;
      }
    }
    if (open) {
      std::fprintf(stderr, "coastal replay: last group incomplete\n");
      return 1;
    }
  }
  rep.groups = static_cast<int64_t>(groups.size());
  // pass 2: exact census (SWGTKB: iterations plo..phi, all sweeps; MOD(rank-off, every) = 0 or (ix,iy) listed)
  {
    size_t gi = 0;
    std::vector<int32_t> vis;
    int32_t niter = 0;
    for (const auto& kv : visit) niter = std::max(niter, static_cast<int32_t>(kv.first / 8));
    for (int32_t it = plo; it <= std::min(phi, niter); ++it)
      for (int32_t s = 1; s <= 4; ++s) {
        auto v = visit.find(static_cast<int64_t>(it) * 8 + s);
        if (v == visit.end() || !sp.read_i32(*v->second, &vis, &err) || static_cast<int64_t>(vis.size()) != 2LL * tab.visits[s - 1]) {
          std::fprintf(stderr, "coastal replay: visit record of iteration %d sweep %d missing or malformed\n", it, s);
          return 1;
        }
        for (int32_t r = 1; r <= tab.visits[s - 1]; ++r) {
          const int32_t ix = vis[static_cast<size_t>(2 * (r - 1))], iy = vis[static_cast<size_t>(2 * (r - 1) + 1)];
          const bool sel = ((r - off) % every == 0) || psel.count({ix, iy});
          if (!sel) continue;
          if (gi >= groups.size()) {
            std::fprintf(stderr, "coastal replay: census: group of iteration %d sweep %d rank %d missing\n", it, s, r);
            return 1;
          }
          const SpRecord& h = *groups[gi].order.front();
          if (h.iter != it || h.sweep != s || h.rank != r || h.ix != ix || h.iy != iy) {
            std::fprintf(stderr, "coastal replay: census: group %zu is %s, expected iteration %d sweep %d rank %d point (%d,%d)\n", gi + 1,
                         where(h).c_str(), it, s, r, ix, iy);
            return 1;
          }
          ++gi;
        }
      }
    if (gi != groups.size()) {
      std::fprintf(stderr, "coastal replay: census: %zu groups outside the selection\n", groups.size() - gi);
      return 1;
    }
  }
  for (const Group& g : groups)
    if (!check_group(c, g)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
  for (const Group& g : groups)
    if (!process(c, g)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
  std::string j = json_report(rep, backend, why, ct);
  if (latency_reps > 0) {
    // the widest-sector solved task of sweep 1 (state from the last replayed group is in place)
    const TTask* best = nullptr;
    for (const TTask& t : tab.tasks[0])
      if (!(t.flags & (kTDry | kTNoUpwind | kTNoBins)) && (!best || t.idcmax - t.idcmin > best->idcmax - best->idcmin)) best = &t;
    if (best) j = j.substr(0, j.size() - 1) + ",\"phase_latency_us\":" + phase_latency(c, *best, latency_reps) + "}";
  }
  std::printf("%s\n", j.c_str());
  if (!json.empty()) {
    std::FILE* f = std::fopen(json.c_str(), "w");
    if (!f) return 2;
    std::fprintf(f, "%s\n", j.c_str());
    std::fclose(f);
  }
  const bool cpu_barrier_ok = backend != "cpu" || rep.witness[kCNumWitness] == 0;
  return rep.mismatches == 0 && rep.nonfinite == 0 && rep.tasks > 0 && cpu_barrier_ok ? 0 : 1;
}
