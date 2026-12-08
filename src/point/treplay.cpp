#include "point/treplay.h"

#include <cstring>
#include <map>

#include "core/lane.h"
#include "point/tpoint.h"

namespace swg {
namespace {

struct TaskRecs {
  std::map<std::string, const SpRecord*> r;
  std::vector<const SpRecord*> order;  // the records of the group in file order
  const SpRecord* get(const char* n) const {
    auto it = r.find(n);
    return it == r.end() ? nullptr : it->second;
  }
};

// dimensions of the oracle's point records (record solve.dims, oracle/tools/swgsp.ftn90 common_solve)
struct SpDims {
  int32_t micmax = 0, mswmatr = 0, mlswmat = 0;
  bool ac1 = false;  // SWGENT writes pt.entry.AC1: (NSTATM = 1 and MXITNS > 1) or PROPSC = 3
};

struct Field {
  std::string name;
  int32_t dtype;  // 1 integer, 2 real, 3 logical
  int32_t ndims;  // declared array rank (1..3) in the SWGR header (oracle/tools/swgsp.ftn90)
  int32_t n[3];
};

// oracle/tools/swgsp.ftn90 rk(n2, n3): rank written by wr/wi/wl
inline int32_t sp_rk(int32_t n2, int32_t n3) { return n3 != 1 ? 3 : (n2 != 1 ? 2 : 1); }

// The ordered records the instrumented oracle writes for one selected task of the transport slice
// (oracle/tools/instrument.py, SWOMPU; no wind, surf-breaking or obstacle records: those options are not
// in the slice, and such a record in a group is a census error).
//   cls 0: return before SWPSEL (slot-1 visit, dry point, missing upwind point; swancom1.ftn:3289-3300)
//   cls 1: SWPSEL finds no bin in the sweep (IDTOT = 0)        cls 2: the task is solved
std::vector<Field> expected_fields(const TInput& in, const SpDims& d, int32_t nic, int cls, bool pred) {
  const int32_t mdc = in.mdc, msc = in.msc, mcm = in.mcmvar, mic = d.micmax;
  std::vector<Field> f;
  auto add = [&](const char* name, int32_t dtype, int32_t n1, int32_t n2, int32_t n3) {
    f.push_back({name, dtype, sp_rk(n2, n3), {n1, n2, n3}});
  };
  auto addr = [&](const char* name, int32_t dtype, int32_t ndims, int32_t n1, int32_t n2, int32_t n3) {
    f.push_back({name, dtype, ndims, {n1, n2, n3}});
  };
  auto ptx = [&](const std::string& ph) {  // SWGPTX: rank 2 for .AC2, rank 1 for .COMPDA
    f.push_back({"pt." + ph + ".AC2", 2, 2, {mdc, msc, 1}});
    f.push_back({"pt." + ph + ".COMPDA", 2, 1, {mcm, 1, 1}});
  };
  add("pt.entry.stencil", 1, 3 * mic + 4, 1, 1);
  // SWGENT hard-codes rank 3 for pt.entry.AC2/AC1 and rank 2 for pt.entry.COMPDA (even when nic == 1)
  addr("pt.entry.AC2", 2, 3, mdc, msc, nic);
  addr("pt.entry.COMPDA", 2, 2, mcm, nic, 1);
  if (d.ac1) addr("pt.entry.AC1", 2, 3, mdc, msc, nic);
  if (cls >= 1) {
    add("pt.psel.KWAVE", 2, msc, mic, 1);
    add("pt.psel.CGO", 2, msc, mic, 1);
    add("pt.psel.DMW", 2, msc, mic, 1);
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
    add("pt.source.SWMATR", 2, mdc, msc, d.mswmatr);
    ptx("source");
    add("pt.source.ALIMW", 2, mdc, msc, 1);
    add("pt.source.GROWW", 3, mdc, msc, 1);
    add("pt.action.SWMATR", 2, mdc, msc, d.mswmatr);
    add("pt.action.LSWMAT", 3, mdc, msc, d.mlswmat);
    add("pt.solpre.SWMATR", 2, mdc, msc, d.mswmatr);
    ptx("solpre");
    ptx("solve");
    ptx("rescale");
    ptx("adddis");
    ptx("limiter");
  }
  ptx("exit");
  return f;
}

struct Ctx {
  const TInput& in;
  const TTables& tab;
  const SpFile& sp;
  const PointReplayOptions& opt;
  PointReplayReport* rep;
  std::string* err;
  int32_t jmatd = 0, jmatr = 0, jmatl = 0, jmatu = 0;
  std::vector<float> ac2, ac1, cols, slot;
  std::map<int64_t, int32_t> index[4];  // (ix,iy) -> task index per sweep
  SpDims dims;
  Ctx(const TInput& i, const TTables& t, const SpFile& s, const PointReplayOptions& o, PointReplayReport* r, std::string* e)
      : in(i), tab(t), sp(s), opt(o), rep(r), err(e) {}
};

std::string where(const SpRecord& e) {
  return "step " + std::to_string(e.it) + " iteration " + std::to_string(e.iter) + " sweep " + std::to_string(e.sweep) + " rank " +
         std::to_string(e.rank) + " point (" + std::to_string(e.ix) + "," + std::to_string(e.iy) + ")";
}

// bitwise comparison of n 4-byte words; `label(i)` names element i
template <class L>
void cmp_words(Ctx& c, const SpRecord& e, const char* phase, const char* what, const void* got, const void* want, int64_t n, L label) {
  ++c.rep->checks;
  c.rep->values += n;
  if (std::memcmp(got, want, static_cast<size_t>(n) * 4) == 0) return;
  const uint32_t* g = static_cast<const uint32_t*>(got);
  const uint32_t* w = static_cast<const uint32_t*>(want);
  int64_t bad = 0, firsti = -1;
  for (int64_t i = 0; i < n; ++i)
    if (g[i] != w[i]) {
      if (firsti < 0) firsti = i;
      ++bad;
    }
  c.rep->mismatches += bad;
  if (static_cast<int32_t>(c.rep->first.size()) < c.opt.max_report) {
    float gf, wf;
    std::memcpy(&gf, &g[firsti], 4);
    std::memcpy(&wf, &w[firsti], 4);
    char buf[256];
    std::snprintf(buf, sizeof buf, " phase %s %s %s: got %.9g (0x%08x) want %.9g (0x%08x), %lld of %lld words differ", phase, what,
                  label(firsti).c_str(), static_cast<double>(gf), g[firsti], static_cast<double>(wf), w[firsti],
                  static_cast<long long>(bad), static_cast<long long>(n));
    c.rep->first.push_back(where(e) + buf);
  }
}

// number of non-finite FP32 words
int64_t count_nonfinite(const float* a, int64_t n) {
  int64_t bad = 0;
  for (int64_t i = 0; i < n; ++i) {
    uint32_t u;
    std::memcpy(&u, &a[i], 4);
    bad += (u & 0x7f800000u) == 0x7f800000u;
  }
  return bad;
}

void report_nonfinite(Ctx& c, const SpRecord& e, const char* phase, const char* what, const char* side, int64_t bad, int64_t n) {
  c.rep->nonfinite += bad;
  if (static_cast<int32_t>(c.rep->first.size()) < c.opt.max_report)
    c.rep->first.push_back(where(e) + " phase " + phase + " " + what + " (" + side + "): " + std::to_string(bad) + " of " + std::to_string(n) +
                           " words are non-finite");
}

// FP32 comparison: a non-finite word on either side is a failure of its own, judged BEFORE the bitwise
// comparison (two equal NaN patterns must not count as agreement)
template <class L>
void cmp_real(Ctx& c, const SpRecord& e, const char* phase, const char* what, const float* got, const float* want, int64_t n, L label) {
  const int64_t bw = count_nonfinite(want, n), bg = count_nonfinite(got, n);
  if (bw) report_nonfinite(c, e, phase, what, "oracle", bw, n);
  if (bg) report_nonfinite(c, e, phase, what, "this kernel", bg, n);
  if (bw || bg) {
    ++c.rep->checks;
    c.rep->values += n;
    return;
  }
  cmp_words(c, e, phase, what, got, want, n, label);
}

// an entry version (input of the replayed task) must be finite
void entry_finite(Ctx& c, const SpRecord& e, const char* what, const float* a, int64_t n) {
  const int64_t bad = count_nonfinite(a, n);
  if (bad) report_nonfinite(c, e, "entry", what, "oracle", bad, n);
}

// Validate a defined FP32 payload of the oracle savepoint against non-finite words (third-pass critic R)
void payload_finite(Ctx& c, const SpRecord& e, const char* phase, const char* what, const float* a, int64_t n) {
  const int64_t bad = count_nonfinite(a, n);
  if (bad) report_nonfinite(c, e, phase, what, "oracle", bad, n);
}

// Validate all defined columns of a COMPDA row (or stencil of `nic` rows) — skips JQB when ISURF = 0 (quirk Q1)
void compda_finite(Ctx& c, const SpRecord& e, const char* phase, const char* what, const float* data, int32_t nic) {
  const int32_t mcm = c.in.mcmvar;
  int64_t bad = 0;
  for (int32_t ic = 0; ic < nic; ++ic) {
    const float* row = data + static_cast<size_t>(ic) * static_cast<size_t>(mcm);
    for (int32_t j = 1; j <= mcm; ++j) {
      if (j == c.in.jqb && c.in.isurf == 0) continue;  // quirk Q1
      uint32_t u;
      std::memcpy(&u, &row[j - 1], 4);
      bad += (u & 0x7f800000u) == 0x7f800000u;
    }
  }
  if (bad) report_nonfinite(c, e, phase, what, "oracle", bad, static_cast<int64_t>(nic) * mcm);
}

// Class of the group's task and the exact ordered field census (names, kinds, ranks, ordered extents).
bool check_group(Ctx& c, const TaskRecs& tr) {
  const SpRecord* e = tr.order.front();
  auto bad = [&](const std::string& m) {
    if (c.err) *c.err = "replay: point record group at " + where(*e) + ": " + m;
    return false;
  };
  const int32_t mic = c.dims.micmax;
  if (e->dtype != 1 || e->elsize != 4 || e->ndims != 1 || e->shape[0] != 3 * mic + 4 || e->shape[1] != 1 || e->shape[2] != 1)
    return bad("pt.entry.stencil is not INTEGER*4 rank 1 (3*MICMAX+4)");
  std::vector<int32_t> st;
  if (!c.sp.read_i32(*e, &st, c.err)) return false;
  const int32_t nic = st[2], k1 = st[4];
  // SWGENT: nic = 1 for a slot-1 visit, else 5 (BSBT), 7 (SORDUP), 13 (S&L) by PROPSC
  const int32_t nic_want = k1 > 1 ? (c.in.propsc == 2 ? 7 : c.in.propsc == 3 ? 13 : 5) : 1;
  if (st[3] != c.in.propsc || nic != nic_want || nic > mic)
    return bad("stencil header PROPSC " + std::to_string(st[3]) + ", " + std::to_string(nic) + " stencil points; expected PROPSC " +
               std::to_string(c.in.propsc) + ", " + std::to_string(nic_want));
  for (int32_t ic = 0; ic < nic; ++ic)
    if (st[static_cast<size_t>(4 + ic)] < 1 || st[static_cast<size_t>(4 + ic)] > c.in.mcgrd) return bad("a stencil index is outside 1..MCGRD");
  int cls = 0;
  if (k1 > 1) {
    const int s = e->sweep - 1;
    auto it = c.index[s].find(static_cast<int64_t>(e->iy) * 100000 + e->ix);
    if (it == c.index[s].end()) return bad("no task of the schedule at this point");
    const int32_t flags = c.tab.tasks[s][static_cast<size_t>(it->second)].flags;
    cls = (flags & (kTDry | kTNoUpwind)) ? 0 : (flags & kTNoBins) ? 1 : 2;
  }
  // SWAN 41.51 swancom1.ftn:3455: predictor in iteration 1 of a stationary solve
  const bool pred = c.in.icond != 4 && e->iter == 1 && c.in.nstatc == 0;
  const std::vector<Field> want = expected_fields(c.in, c.dims, nic, cls, pred);
  auto same = [&](const SpRecord& r, const Field& f) {
    return r.name == f.name && r.dtype == f.dtype && r.elsize == 4 && r.ndims == f.ndims && r.shape[0] == f.n[0] && r.shape[1] == f.n[1] &&
           r.shape[2] == f.n[2];
  };
  auto show = [&](const SpRecord& r) {
    return r.name + " kind " + std::to_string(r.dtype) + "*" + std::to_string(r.elsize) + " rank " + std::to_string(r.ndims) + " (" +
           std::to_string(r.shape[0]) + "," + std::to_string(r.shape[1]) + "," + std::to_string(r.shape[2]) + ")";
  };
  auto showf = [&](const Field& f) {
    return f.name + " kind " + std::to_string(f.dtype) + "*4 rank " + std::to_string(f.ndims) + " (" + std::to_string(f.n[0]) + "," +
           std::to_string(f.n[1]) + "," + std::to_string(f.n[2]) + ")";
  };
  const size_t n = tr.order.size();
  if (!c.opt.guard_only) {
    for (size_t i = 0; i < want.size() || i < n; ++i) {
      if (i >= n) return bad("field " + std::to_string(i + 1) + " is missing: expected " + showf(want[i]));
      if (i >= want.size()) return bad("unexpected field " + show(*tr.order[i]));
      if (!same(*tr.order[i], want[i])) return bad("field " + std::to_string(i + 1) + " is " + show(*tr.order[i]) + ", expected " + showf(want[i]));
    }
    c.rep->fields += static_cast<int64_t>(n);
    return true;
  }
  // guard fixture (deck outside the admitted space): the records up to SPROSD and the exit pair are the
  // compared ones; the phases in between are not the slice's code and their record set is not judged
  size_t head = want.size() - 2;
  if (cls == 2) {
    head = 0;
    while (head < want.size() && want[head].name != "pt.wind.UFRIC") ++head;
  }
  if (n < head + 2) return bad("the group has " + std::to_string(n) + " fields, expected at least " + std::to_string(head + 2));
  for (size_t i = 0; i < head; ++i)
    if (!same(*tr.order[i], want[i])) return bad("field " + std::to_string(i + 1) + " is " + show(*tr.order[i]) + ", expected " + showf(want[i]));
  for (size_t i = 0; i < 2; ++i)
    if (!same(*tr.order[n - 2 + i], want[want.size() - 2 + i]))
      return bad("field " + std::to_string(n - 1 + i) + " is " + show(*tr.order[n - 2 + i]) + ", expected " + showf(want[want.size() - 2 + i]));
  c.rep->fields += static_cast<int64_t>(head + 2);
  return true;
}

bool process_task(Ctx& c, const TaskRecs& tr) {
  const SpRecord* e = tr.get("pt.entry.stencil");
  PointReplayReport& R = *c.rep;
  ++R.visits;
  std::vector<int32_t> st;
  if (!c.sp.read_i32(*e, &st, c.err)) return false;
  const int32_t micmax = (static_cast<int32_t>(st.size()) - 4) / 3;
  const int32_t o_icmax = st[0], o_propsl = st[1], nic = st[2];
  const int32_t* o_k = &st[4];
  if (o_k[0] <= 1) {
    ++R.slot1_visits;  // KGRPNT = 1: the oracle rewrites 0 into slot 1; not a task of the port
    // third-pass critic R: validate all defined FP32 payloads of a slot-1 visit (preserving Q1 JQB mask)
    std::vector<float> buf;
    if (!c.sp.read_f32(*tr.get("pt.entry.AC2"), &buf, c.err)) return false;
    entry_finite(c, *e, "slot1.AC2", buf.data(), static_cast<int64_t>(buf.size()));
    if (!c.sp.read_f32(*tr.get("pt.entry.COMPDA"), &buf, c.err)) return false;
    compda_finite(c, *e, "entry", "slot1.COMPDA", buf.data(), 1);
    if (const SpRecord* r1 = tr.get("pt.entry.AC1")) {
      if (!c.sp.read_f32(*r1, &buf, c.err)) return false;
      entry_finite(c, *e, "slot1.AC1", buf.data(), static_cast<int64_t>(buf.size()));
    }
    if (!c.sp.read_f32(*tr.get("pt.exit.AC2"), &buf, c.err)) return false;
    payload_finite(c, *e, "exit", "slot1.AC2", buf.data(), static_cast<int64_t>(buf.size()));
    if (!c.sp.read_f32(*tr.get("pt.exit.COMPDA"), &buf, c.err)) return false;
    compda_finite(c, *e, "exit", "slot1.COMPDA", buf.data(), 1);
    return true;
  }
  const int s = e->sweep - 1;
  auto it = c.index[s].find(static_cast<int64_t>(e->iy) * 100000 + e->ix);
  if (it == c.index[s].end()) {
    if (c.err) *c.err = "replay: no task for " + where(*e);
    return false;
  }
  TTask t = c.tab.tasks[s][static_cast<size_t>(it->second)];
  ++R.tasks;
  const int32_t mdc = c.in.mdc, msc = c.in.msc, nb = mdc * msc, np = c.in.mcgrd, mcm = c.in.mcmvar;
  auto bin = [&](int64_t i) { return "bin (id " + std::to_string(i % mdc + 1) + ", is " + std::to_string(i / mdc + 1) + ")"; };
  auto idx = [&](int64_t i) { return "[" + std::to_string(i + 1) + "]"; };

  // ---- entry: stencil, scheme, rank
  {
    int32_t got[9] = {t.k[0], t.k[1], t.k[2], t.k[3], t.k[4], t.rank, 0, 0, 0};
    int32_t want[9] = {o_k[0], o_k[1], o_k[2], o_k[3], o_k[4], e->rank, 0, 0, 0};
    const bool early = (t.flags & (kTDry | kTNoUpwind)) != 0;
    if (!early) {
      got[6] = (t.flags & kTSordup) ? 2 : 1;
      want[6] = o_propsl == 2 ? 2 : 1;  // PROPSL 0 cannot reach here (upwind missing)
      if (t.flags & kTSordup) {
        got[7] = t.k[5];
        got[8] = t.k[6];
        want[7] = o_k[5];
        want[8] = o_k[6];
      }
    }
    cmp_words(c, *e, "entry", "KCGRD(1..5),rank,PROPSL,KCGRD(6..7)", got, want, 9, idx);
  }
  // class witnesses
  const bool pred = tr.get("pt.pred.AC2") != nullptr;
  if (t.flags & kTDry) ++R.n_dry;
  else if (t.flags & kTNoUpwind) ++R.n_noupwind;
  else if (t.flags & kTNoBins) ++R.n_nobins;
  else {
    ++R.n_active;
    if (pred) ++R.n_pred;
    if (t.flags & kTSordup) ++R.n_sordup; else ++R.n_bsbt;
    if (c.in.propsc == 2 && !(t.flags & kTSordup)) ++R.n_downgraded;
    if (t.flags & kTCadZero) ++R.n_cadzero; else ++R.n_refr;
    if (t.rdx[1] != 0.f || t.rdy[0] != 0.f) ++R.n_rot_geom;  // grid not aligned with the axes: all of RDX/RDY in play
  }

  // ---- entry versions into the scratch state
  std::vector<float> eac2, ecomp, eac1;
  if (!c.sp.read_f32(*tr.get("pt.entry.AC2"), &eac2, c.err) || !c.sp.read_f32(*tr.get("pt.entry.COMPDA"), &ecomp, c.err)) return false;
  const SpRecord* r1 = tr.get("pt.entry.AC1");
  if (r1 && !c.sp.read_f32(*r1, &eac1, c.err)) return false;
  const int32_t jcol[kNumCols] = {c.in.jhs, c.in.jubot, c.in.jpbot, c.in.jqb, c.in.jursel, c.in.jbiph};
  // entry versions are inputs of the replay: every spectrum word and every defined COMPDA column must be
  // finite (the QB column is the oracle's undefined Q1 value and is neither compared nor judged)
  entry_finite(c, *e, "AC2", eac2.data(), static_cast<int64_t>(eac2.size()));
  if (r1) entry_finite(c, *e, "AC1", eac1.data(), static_cast<int64_t>(eac1.size()));
  compda_finite(c, *e, "entry", "COMPDA", ecomp.data(), nic);
  for (int32_t ic = 0; ic < nic && ic < 5; ++ic)
    if (o_k[ic] > 1 && std::memcmp(&ecomp[static_cast<size_t>(ic) * static_cast<size_t>(mcm) + static_cast<size_t>(c.in.jdp1 - 1)],
                                   &ecomp[static_cast<size_t>(ic) * static_cast<size_t>(mcm) + static_cast<size_t>(c.in.jdp2 - 1)], 4) != 0) {
      ++R.n_dep1_ne_dep2;
      break;
    }
  {
    // SWAN 41.51 swancom5.ftn:1216-1220 SPROSD: the guard looks at DEP1 of KCGRD(1..5)
    bool g1 = false, g2 = false;
    for (int32_t ic = 0; ic < nic && ic < 5; ++ic) {
      const float d1 = ecomp[static_cast<size_t>(ic) * static_cast<size_t>(mcm) + static_cast<size_t>(c.in.jdp1 - 1)];
      const float d2 = ecomp[static_cast<size_t>(ic) * static_cast<size_t>(mcm) + static_cast<size_t>(c.in.jdp2 - 1)];
      g1 = g1 || o_k[ic] == 1 || d1 <= c.in.depmin;
      g2 = g2 || o_k[ic] == 1 || d2 <= c.in.depmin;
    }
    if (g1 != g2 && !(t.flags & (kTDry | kTNoUpwind | kTNoBins))) ++R.n_guard_dep;
  }
  auto inject = [&]() {
    for (int32_t ic = 0; ic < nic; ++ic) {
      const int64_t k = o_k[ic] - 1;
      std::memcpy(&c.ac2[static_cast<size_t>(k * nb)], &eac2[static_cast<size_t>(ic) * static_cast<size_t>(nb)], static_cast<size_t>(nb) * 4);
      if (r1) std::memcpy(&c.ac1[static_cast<size_t>(k * nb)], &eac1[static_cast<size_t>(ic) * static_cast<size_t>(nb)], static_cast<size_t>(nb) * 4);
    }
    for (int32_t cc = 0; cc < kNumCols; ++cc)
      c.cols[static_cast<size_t>(cc) * static_cast<size_t>(np) + static_cast<size_t>(o_k[0] - 1)] = ecomp[static_cast<size_t>(jcol[cc] - 1)];
  };
  const int32_t ws = transport_workspace(mdc, msc);
  bool run_ok = true;
  auto run = [&](int32_t stop_after) {
    inject();
    if (c.opt.exec) {
      TParams p = c.tab.params;
      p.predictor = pred ? 1 : 0;
      p.stop_after = stop_after;
      p.mutant = c.opt.mutant;
      unsigned long long cnt[kTNumCounters] = {};
      c.opt.exec->set_witness(stop_after == kPhAll ? R.witness : nullptr);
      if (!c.opt.exec->replay_task(t, p, c.ac2.data(), c.in.nstatc == 1 ? c.ac1.data() : nullptr, c.cols.data(), c.slot.data(), cnt, c.err)) {
        run_ok = false;
        return;
      }
      if (stop_after == kPhAll)
        for (int32_t i = 0; i < kTNumCounters; ++i) R.counters[i] += cnt[i];
      return;
    }
    const TTaskGeom tg = task_geom_of(t);
    const TTaskState ts = task_state_of(t);
    CaseState cs{};
    cs.logical_id = 0;
    cs.resident_slot = 0;
    cs.params = c.tab.params;
    cs.params.predictor = pred ? 1 : 0;
    cs.params.stop_after = stop_after;
    cs.params.mutant = c.opt.mutant;
    cs.predictor = cs.params.predictor;
    cs.first_diag_packed = kNoDiagPacked;

    TViews v{};
    v.ac2 = c.ac2.data();
    v.ac1 = c.in.nstatc == 1 ? c.ac1.data() : nullptr;
    v.cols = c.cols.data();
    v.cases = &cs;
    v.case_group = nullptr;
    v.kwave = c.tab.kwave.data();
    v.cgo = c.tab.cgo.data();
    v.sinh2 = c.tab.sinh2.data();
    v.spcsig = c.in.spcsig;
    v.sigpow = c.tab.sigpow.data();
    v.ecos = c.tab.ecos.data();
    v.esin = c.tab.esin.data();
    v.geom = &tg;
    v.tstate = &ts;
    v.slots = c.slot.data();
    v.npoint = np;
    v.mdc = mdc;
    v.msc = msc;
    v.nbins = nb;
    v.ntasks = 1;
    v.sweep = s;
    v.slot_stride = ws;
    v.slot_guard = 0;
    v.spill = nullptr;

    using Fn = TransportPointFn<DirFast, ActiveFpProfile, NoSpill, SharedGroup>;
    auto pw = Fn::make_workspace(v, 0, nullptr);
    const CaseHandle ch{0, 0, 0};
    const TaskHandle th{0, tg.rank, 0};
    if (stop_after == kPhAll) {
      WitnessLane lane;
      lane.w = R.witness;
      lane.barrier_err_slot = kTNumWitness;
      Fn::run(v, ch, th, pw, lane);
      for (int32_t i = 0; i < kTNumCounters; ++i) R.counters[i] += cs.counters[i];
    } else {
      SerialLane lane;
      Fn::run(v, ch, th, pw, lane);
    }
  };
  const float* own = &c.ac2[static_cast<size_t>(o_k[0] - 1) * static_cast<size_t>(nb)];
  auto colv = [&](int32_t cc) { return c.cols[static_cast<size_t>(cc) * static_cast<size_t>(np) + static_cast<size_t>(o_k[0] - 1)]; };
  std::vector<float> w, w2;
  std::vector<int32_t> wi;

  // ---- selection (frozen tables, geometry, sector)
  if (const SpRecord* rk = tr.get("pt.psel.KWAVE")) {
    const int32_t icmax = (t.flags & kTSordup) ? 7 : 5;
    if (o_icmax != icmax) {
      int32_t g = icmax, wv = o_icmax;
      cmp_words(c, *e, "psel", "ICMAX", &g, &wv, 1, idx);
    }
    if (!c.sp.read_f32(*rk, &w, c.err) || !c.sp.read_f32(*tr.get("pt.psel.CGO"), &w2, c.err)) return false;
    for (int32_t ic = 0; ic < icmax; ++ic) {
      const size_t row = static_cast<size_t>(t.k[ic] - 1) * static_cast<size_t>(msc);
      const std::string nm = "KWAVE(:," + std::to_string(ic + 1) + ")", nm2 = "CGO(:," + std::to_string(ic + 1) + ")";
      cmp_real(c, *e, "psel", nm.c_str(), &c.tab.kwave[row], &w[static_cast<size_t>(ic) * static_cast<size_t>(msc)], msc, idx);
      cmp_real(c, *e, "psel", nm2.c_str(), &c.tab.cgo[row], &w2[static_cast<size_t>(ic) * static_cast<size_t>(msc)], msc, idx);
    }
    // remaining initialized slices of KWAVE/CGO (swancom1.ftn:1387-1388) and all of DMW (swancom1.ftn:1389)
    // must be finite (fourth-pass critic R)
    if (c.dims.micmax > icmax) {
      const size_t off = static_cast<size_t>(icmax) * static_cast<size_t>(msc);
      const int64_t rem = static_cast<int64_t>(c.dims.micmax - icmax) * msc;
      payload_finite(c, *e, "psel", "pt.psel.KWAVE(unused)", w.data() + off, rem);
      payload_finite(c, *e, "psel", "pt.psel.CGO(unused)", w2.data() + off, rem);
    }
    if (!c.sp.read_f32(*tr.get("pt.psel.DMW"), &w, c.err)) return false;
    payload_finite(c, *e, "psel", "pt.psel.DMW", w.data(), static_cast<int64_t>(w.size()));
    // SPROXY: CAX/CAY of the stencil points as the kernel forms them
    if (!c.sp.read_f32(*tr.get("pt.psel.CAX"), &w, c.err) || !c.sp.read_f32(*tr.get("pt.psel.CAY"), &w2, c.err)) return false;
    std::vector<float> gx(static_cast<size_t>(nb)), gy(static_cast<size_t>(nb));
    for (int32_t ic = 0; ic < icmax; ++ic) {
      const float* cg = &c.tab.cgo[static_cast<size_t>(t.k[ic] - 1) * static_cast<size_t>(msc)];
      for (int32_t is = 0; is < msc; ++is)
        for (int32_t id = 0; id < mdc; ++id) {
          // swancom5.ftn:1061-1067 SPROXY: an unavailable stencil point (KCGRD <= 1) gets a literal 0.;
          // the kernel never forms CAX/CAY of such a point (BSBT/SORDUP return or downgrade before)
          const bool avail = t.k[ic] > 1;
          gx[static_cast<size_t>(is * mdc + id)] = avail ? cg[is] * c.tab.ecos[static_cast<size_t>(id)] : 0.f;
          gy[static_cast<size_t>(is * mdc + id)] = avail ? cg[is] * c.tab.esin[static_cast<size_t>(id)] : 0.f;
        }
      cmp_real(c, *e, "psel", "CAX", gx.data(), &w[static_cast<size_t>(ic) * static_cast<size_t>(nb)], nb, bin);
      cmp_real(c, *e, "psel", "CAY", gy.data(), &w2[static_cast<size_t>(ic) * static_cast<size_t>(nb)], nb, bin);
    }
    if (c.dims.micmax > icmax) {
      const size_t off = static_cast<size_t>(icmax) * static_cast<size_t>(nb);
      const int64_t rem = static_cast<int64_t>(c.dims.micmax - icmax) * nb;
      payload_finite(c, *e, "psel", "pt.psel.CAX(unused)", w.data() + off, rem);
      payload_finite(c, *e, "psel", "pt.psel.CAY(unused)", w2.data() + off, rem);
    }
    if (!c.sp.read_f32(*tr.get("pt.psel.RDX"), &w, c.err) || !c.sp.read_f32(*tr.get("pt.psel.RDY"), &w2, c.err)) return false;
    cmp_real(c, *e, "psel", "RDX", t.rdx, w.data(), 2, idx);
    cmp_real(c, *e, "psel", "RDY", t.rdy, w2.data(), 2, idx);
    std::vector<int32_t> omin, omax, oany, v1;
    if (!c.sp.read_i32(*tr.get("pt.psel.IDCMIN"), &omin, c.err) || !c.sp.read_i32(*tr.get("pt.psel.IDCMAX"), &omax, c.err) ||
        !c.sp.read_i32(*tr.get("pt.psel.ANYBIN"), &oany, c.err))
      return false;
    std::vector<int32_t> gmin(static_cast<size_t>(msc), t.idcmin), gmax(static_cast<size_t>(msc), t.idcmax);
    cmp_words(c, *e, "psel", "IDCMIN", gmin.data(), omin.data(), msc, idx);
    cmp_words(c, *e, "psel", "IDCMAX", gmax.data(), omax.data(), msc, idx);
    // the kernel's own mask (phase 0)
    run(kPhPred);
    const float* mask = c.slot.data() + 4 * nb + 4 * msc;
    std::vector<int32_t> gany(static_cast<size_t>(nb));
    const bool nobins = (t.flags & kTNoBins) != 0;  // the kernel returns before phase 0: the sector is empty
    for (int32_t i = 0; i < nb; ++i) {
      gany[static_cast<size_t>(i)] = (!nobins && mask[i % mdc] != 0.f) ? 1 : 0;
      oany[static_cast<size_t>(i)] = oany[static_cast<size_t>(i)] != 0 ? 1 : 0;
    }
    cmp_words(c, *e, "psel", "ANYBIN", gany.data(), oany.data(), nb, bin);
    // the whole SWPSEL record (swancom5.ftn:523-745, ICUR = 0): IDTOT, ISTOT, ISCMIN(ID), ISCMAX(ID)
    {
      std::vector<int32_t> v2, smin, smax;
      if (!c.sp.read_i32(*tr.get("pt.psel.IDTOT"), &v1, c.err) || !c.sp.read_i32(*tr.get("pt.psel.ISTOT"), &v2, c.err) ||
          !c.sp.read_i32(*tr.get("pt.psel.ISCMIN"), &smin, c.err) || !c.sp.read_i32(*tr.get("pt.psel.ISCMAX"), &smax, c.err))
        return false;
      const int32_t g2[2] = {nobins ? 0 : t.idcmax - t.idcmin + 1, nobins ? 0 : msc}, w2i[2] = {v1[0], v2[0]};
      cmp_words(c, *e, "psel", "IDTOT,ISTOT", g2, w2i, 2, idx);
      // ISCMIN = ISCMAX = 1 outside IDDLOW..IDDTOP; inside: lowest and highest IS with ANYBIN = 1, MSC
      std::vector<int32_t> gsmin(static_cast<size_t>(mdc), 1), gsmax(static_cast<size_t>(mdc), 1);
      if (!nobins)
        for (int32_t iddum = t.idcmin; iddum <= t.idcmax; ++iddum) gsmax[static_cast<size_t>(((iddum - 1) % mdc + mdc) % mdc)] = msc;
      cmp_words(c, *e, "psel", "ISCMIN", gsmin.data(), smin.data(), mdc, idx);
      cmp_words(c, *e, "psel", "ISCMAX", gsmax.data(), smax.data(), mdc, idx);
      if (nobins) {
        std::vector<int32_t> lo, hi, isstop;
        if (!c.sp.read_i32(*tr.get("pt.psel.IDDLOW"), &lo, c.err) || !c.sp.read_i32(*tr.get("pt.psel.IDDTOP"), &hi, c.err) ||
            !c.sp.read_i32(*tr.get("pt.psel.ISSTOP"), &isstop, c.err))
          return false;
        const int32_t g3[3] = {9999, -9999, -9999}, w3[3] = {lo[0], hi[0], isstop[0]};
        cmp_words(c, *e, "psel", "IDDLOW,IDDTOP,ISSTOP (no bin)", g3, w3, 3, idx);
      }
    }
    // pt.prosd.CAS and pt.prosd.CAD are initialized to 0. (swancom1.ftn:1385-1386): every element is finite
    // (Q3 masks out-of-sector/slice>=2 values from equality comparison, not from finiteness; fourth-pass critic R)
    if (!c.sp.read_f32(*tr.get("pt.prosd.CAS"), &w, c.err)) return false;
    payload_finite(c, *e, "prosd", "pt.prosd.CAS", w.data(), static_cast<int64_t>(w.size()));
    if (!(t.flags & kTNoBins)) {
      std::vector<int32_t> lo, hi, isstop;
      if (!c.sp.read_i32(*tr.get("pt.psel.IDDLOW"), &lo, c.err) || !c.sp.read_i32(*tr.get("pt.psel.IDDTOP"), &hi, c.err) ||
          !c.sp.read_i32(*tr.get("pt.psel.ISSTOP"), &isstop, c.err))
        return false;
      int32_t g3[3] = {t.idcmin, t.idcmax, msc}, w3[3] = {lo[0], hi[0], isstop[0]};
      cmp_words(c, *e, "psel", "IDDLOW,IDDTOP,ISSTOP", g3, w3, 3, idx);
      // SPROSD: CAD(ID,IS,1) for IDDUM = IDDLOW-1 .. IDDTOP+1 (the oracle assigns nothing else; the rest
      // of its array is stale finite values from earlier tasks / 0. init and is not read by STRSD)
      if (!c.sp.read_f32(*tr.get("pt.prosd.CAD"), &w, c.err)) return false;
      const float* ca = c.slot.data() + 4 * nb;
      const float* cx = ca + msc;
      const float* cy = cx + msc;
      std::vector<float> gc, wc;
      std::vector<uint8_t> in_sec(static_cast<size_t>(mdc), 0);
      const bool cz = (t.flags & kTCadZero) != 0;
      for (int32_t is = 0; is < msc; ++is)
        for (int32_t iddum = t.idcmin - 1; iddum <= t.idcmax + 1; ++iddum) {
          const int32_t id = ((iddum - 1 + mdc) % mdc + mdc) % mdc;  // MOD(IDDUM-1+MDC,MDC), 0-based
          in_sec[static_cast<size_t>(id)] = 1;
          gc.push_back(cz ? 0.f : ca[is] * (c.tab.esin[static_cast<size_t>(id)] * cx[is] - c.tab.ecos[static_cast<size_t>(id)] * cy[is]));
          wc.push_back(w[static_cast<size_t>(is * mdc + id)]);
        }
      cmp_real(c, *e, "prosd", "CAD", gc.data(), wc.data(), static_cast<int64_t>(gc.size()), idx);
      // finite-check out-of-sector slice 0 and slices 2..MICMAX without double-counting the compared in-sector slice
      int64_t bad_cad = 0;
      for (int32_t is = 0; is < msc; ++is)
        for (int32_t id = 0; id < mdc; ++id)
          if (!in_sec[static_cast<size_t>(id)]) bad_cad += count_nonfinite(&w[static_cast<size_t>(is * mdc + id)], 1);
      if (c.dims.micmax > 1)
        bad_cad += count_nonfinite(w.data() + nb, static_cast<int64_t>(c.dims.micmax - 1) * nb);
      if (bad_cad) report_nonfinite(c, *e, "prosd", "pt.prosd.CAD(rest)", "oracle", bad_cad, static_cast<int64_t>(w.size()));
    } else {
      if (!c.sp.read_f32(*tr.get("pt.prosd.CAD"), &w, c.err)) return false;
      payload_finite(c, *e, "prosd", "pt.prosd.CAD", w.data(), static_cast<int64_t>(w.size()));
    }
  }

  if (c.opt.guard_only) return run_ok;
  const bool active = !(t.flags & (kTDry | kTNoUpwind | kTNoBins));
  if (active) {
    // defined wind initialization scalars (swancom1.ftn:3414-3415: UFRIC = 1e-15, FPM = 1e-15)
    for (const char* wn : {"pt.wind.UFRIC", "pt.wind.FPM"}) {
      if (!c.sp.read_f32(*tr.get(wn), &w, c.err)) return false;
      payload_finite(c, *e, "wind", wn, w.data(), static_cast<int64_t>(w.size()));
    }
    if (pred) {
      run(kPhPred);
      if (!c.sp.read_f32(*tr.get("pt.pred.AC2"), &w, c.err) || !c.sp.read_f32(*tr.get("pt.pred.COMPDA"), &w2, c.err)) return false;
      cmp_real(c, *e, "pred", "AC2", own, w.data(), nb, bin);
      compda_finite(c, *e, "pred", "COMPDA", w2.data(), 1);
    }
    run(kPhIntgrl);
    if (!c.sp.read_f32(*tr.get("pt.intgrl.AC2"), &w, c.err) || !c.sp.read_f32(*tr.get("pt.intgrl.COMPDA"), &w2, c.err)) return false;
    cmp_real(c, *e, "intgrl", "AC2", own, w.data(), nb, bin);
    compda_finite(c, *e, "intgrl", "COMPDA", w2.data(), 1);
    static const char* cname[kNumCols] = {"COMPDA(JHS)", "COMPDA(JUBOT)", "COMPDA(JPBOT)", "COMPDA(JQB)", "COMPDA(JURSEL)", "COMPDA(JBIPH)"};
    for (int32_t cc = 0; cc < kNumCols; ++cc) {
      if (cc == kColQB) {
        ++R.masked_q1;  // quirk Q1: the oracle's QB is undefined with ISURF = 0
        continue;
      }
      const float g = colv(cc);
      cmp_real(c, *e, "intgrl", cname[cc], &g, &w2[static_cast<size_t>(jcol[cc] - 1)], 1, idx);
    }
    // defined SINTGRL scalars (third-pass critic R: pt.intgrl.HS and all defined scalars must be validated;
    // pt.intgrl.QBLOC stays Q1-masked when ISURF = 0; pt.intgrl.AC2TOT is Q2-masked when ETOT <= 0)
    float etot_or = 0.f;
    {
      if (!c.sp.read_f32(*tr.get("pt.intgrl.ETOT"), &w, c.err)) return false;
      payload_finite(c, *e, "intgrl", "pt.intgrl.ETOT", w.data(), 1);
      etot_or = w[0];
      if (!c.sp.read_f32(*tr.get("pt.intgrl.HS"), &w, c.err)) return false;
      const float hs_g = colv(kColHS);
      cmp_real(c, *e, "intgrl", "pt.intgrl.HS", &hs_g, w.data(), 1, idx);
      for (const char* sn : {"pt.intgrl.ABRBOT", "pt.intgrl.HM", "pt.intgrl.KMESPC", "pt.intgrl.SMEBRK"}) {
        if (!c.sp.read_f32(*tr.get(sn), &w, c.err)) return false;
        payload_finite(c, *e, "intgrl", sn, w.data(), 1);
      }
      if (etot_or > 0.f) {
        if (!c.sp.read_f32(*tr.get("pt.intgrl.AC2TOT"), &w, c.err)) return false;
        payload_finite(c, *e, "intgrl", "pt.intgrl.AC2TOT", w.data(), 1);
      }
      if (c.in.isurf != 0) {
        if (!c.sp.read_f32(*tr.get("pt.intgrl.QBLOC"), &w, c.err)) return false;
        payload_finite(c, *e, "intgrl", "pt.intgrl.QBLOC", w.data(), 1);
      }
    }
    // defined SOURCE state records: AC2, COMPDA except Q1, ALL slices of SWMATR (swancom1.ftn:1390),
    // and ALIMW (swancom1.ftn:1391; fourth-pass critic R)
    if (!c.sp.read_f32(*tr.get("pt.source.AC2"), &w, c.err) || !c.sp.read_f32(*tr.get("pt.source.COMPDA"), &w2, c.err)) return false;
    payload_finite(c, *e, "source", "pt.source.AC2", w.data(), nb);
    compda_finite(c, *e, "source", "pt.source.COMPDA", w2.data(), 1);
    if (!c.sp.read_f32(*tr.get("pt.source.SWMATR"), &w, c.err)) return false;
    payload_finite(c, *e, "source", "pt.source.SWMATR", w.data(), static_cast<int64_t>(w.size()));
    if (!c.sp.read_f32(*tr.get("pt.source.ALIMW"), &w, c.err)) return false;
    payload_finite(c, *e, "source", "pt.source.ALIMW", w.data(), static_cast<int64_t>(w.size()));
    run(kPhAction);
    if (!c.sp.read_f32(*tr.get("pt.action.SWMATR"), &w, c.err)) return false;
    auto mat = [&](const char* ph, const std::vector<float>& sw) {
      const float* sl = c.slot.data();
      const size_t n = static_cast<size_t>(nb);
      cmp_real(c, *e, ph, "IMATRA", sl, &sw[static_cast<size_t>(c.jmatr - 1) * n], nb, bin);
      cmp_real(c, *e, ph, "IMATDA", sl + nb, &sw[static_cast<size_t>(c.jmatd - 1) * n], nb, bin);
      cmp_real(c, *e, ph, "IMATLA", sl + 2 * nb, &sw[static_cast<size_t>(c.jmatl - 1) * n], nb, bin);
      cmp_real(c, *e, ph, "IMATUA", sl + 3 * nb, &sw[static_cast<size_t>(c.jmatu - 1) * n], nb, bin);
      // all other initialized slices of SWMATR (swancom1.ftn:1390) must also be finite
      int64_t bad_other = 0;
      for (int32_t j = 1; j <= c.dims.mswmatr; ++j) {
        if (j == c.jmatr || j == c.jmatd || j == c.jmatl || j == c.jmatu) continue;
        bad_other += count_nonfinite(&sw[static_cast<size_t>(j - 1) * n], nb);
      }
      if (bad_other) report_nonfinite(c, *e, ph, "SWMATR(other)", "oracle", bad_other, static_cast<int64_t>(sw.size()));
    };
    mat("action", w);
    run(kPhSolpre);
    if (!c.sp.read_f32(*tr.get("pt.solpre.SWMATR"), &w, c.err)) return false;
    mat("solpre", w);
    if (!c.sp.read_f32(*tr.get("pt.solpre.AC2"), &w, c.err) || !c.sp.read_f32(*tr.get("pt.solpre.COMPDA"), &w2, c.err)) return false;
    payload_finite(c, *e, "solpre", "pt.solpre.AC2", w.data(), nb);
    compda_finite(c, *e, "solpre", "pt.solpre.COMPDA", w2.data(), 1);
    run(kPhSolve);
    if (!c.sp.read_f32(*tr.get("pt.solve.AC2"), &w, c.err) || !c.sp.read_f32(*tr.get("pt.solve.COMPDA"), &w2, c.err)) return false;
    cmp_real(c, *e, "solve", "AC2", own, w.data(), nb, bin);
    compda_finite(c, *e, "solve", "pt.solve.COMPDA", w2.data(), 1);
    run(kPhRescale);
    if (!c.sp.read_f32(*tr.get("pt.rescale.AC2"), &w, c.err) || !c.sp.read_f32(*tr.get("pt.rescale.COMPDA"), &w2, c.err)) return false;
    cmp_real(c, *e, "rescale", "AC2", own, w.data(), nb, bin);
    compda_finite(c, *e, "rescale", "pt.rescale.COMPDA", w2.data(), 1);
    for (const char* ph : {"adddis", "limiter"}) {
      const std::string a = std::string("pt.") + ph + ".AC2", cm = std::string("pt.") + ph + ".COMPDA";
      if (!c.sp.read_f32(*tr.get(a.c_str()), &w, c.err) || !c.sp.read_f32(*tr.get(cm.c_str()), &w2, c.err)) return false;
      payload_finite(c, *e, ph, a.c_str(), w.data(), nb);
      compda_finite(c, *e, ph, cm.c_str(), w2.data(), 1);
    }
  }
  // ---- exit: the whole task
  run(kPhAll);
  if (!c.sp.read_f32(*tr.get("pt.exit.AC2"), &w, c.err) || !c.sp.read_f32(*tr.get("pt.exit.COMPDA"), &w2, c.err)) return false;
  cmp_real(c, *e, "exit", "AC2", own, w.data(), nb, bin);
  compda_finite(c, *e, "exit", "COMPDA", w2.data(), 1);
  for (int32_t cc = 0; cc < kNumCols; ++cc) {
    if (cc == kColQB) continue;
    static const char* cname[kNumCols] = {"COMPDA(JHS)", "COMPDA(JUBOT)", "COMPDA(JPBOT)", "COMPDA(JQB)", "COMPDA(JURSEL)", "COMPDA(JBIPH)"};
    const float g = colv(cc);
    cmp_real(c, *e, "exit", cname[cc], &g, &w2[static_cast<size_t>(jcol[cc] - 1)], 1, idx);
  }
  (void)micmax;
  return run_ok;
}

}  // namespace

bool replay_points(const TInput& in, const TTables& tab, const SpFile& sp, const PointReplayOptions& opt,
                   PointReplayReport* rep, std::string* err) {
  Ctx c(in, tab, sp, opt, rep, err);
  const SpRecord* sw = sp.first("solve.swmatr.cols", opt.isolve);
  std::vector<int32_t> cols;
  if (!sw || sw->ndims != 1 || sw->it != in.it || sw->iter != 0 || sw->sweep != 0 || sw->ix != 0 || sw->iy != 0 || sw->rank != 0 || sw->cls != 0 ||
      !sp.read_i32(*sw, &cols, err) || cols.size() < 4) {
    if (err && err->empty()) *err = "replay: savepoint file has no solve.swmatr.cols (rank 1, cls 0) for solve " + std::to_string(opt.isolve);
    return false;
  }
  c.jmatd = cols[0];
  c.jmatr = cols[1];
  c.jmatl = cols[2];
  c.jmatu = cols[3];
  const size_t nstate = static_cast<size_t>(in.mcgrd) * static_cast<size_t>(in.nbins());
  c.ac2.assign(nstate, 0.f);
  if (in.nstatc == 1) c.ac1.assign(nstate, 0.f);
  c.cols.assign(static_cast<size_t>(kNumCols) * static_cast<size_t>(in.mcgrd), 0.f);
  c.slot.assign(static_cast<size_t>(transport_workspace(in.mdc, in.msc)), 0.f);
  for (int s = 0; s < 4; ++s)
    for (size_t i = 0; i < tab.tasks[s].size(); ++i)
      c.index[s][static_cast<int64_t>(tab.tasks[s][i].iy) * 100000 + tab.tasks[s][i].ix] = static_cast<int32_t>(i);
  // ---- dimensions of the point records
  const SpRecord* sd = sp.first("solve.dims", opt.isolve);
  std::vector<int32_t> dm;
  if (!sd || sd->dtype != 1 || sd->ndims != 1 || sd->shape[0] != 22 || sd->shape[1] != 1 || sd->shape[2] != 1 ||
      sd->it != in.it || sd->iter != 0 || sd->sweep != 0 || sd->ix != 0 || sd->iy != 0 || sd->rank != 0 || sd->cls != 0 ||
      !sp.read_i32(*sd, &dm, err)) {
    if (err && err->empty()) *err = "replay: savepoint file has no solve.dims (rank 1, 22 integers, cls 0) for solve " + std::to_string(opt.isolve);
    return false;
  }
  // OPTG,MXC,MYC,MCGRD,MDC,MSC,MCMVAR,MSWMATR,MLSWMAT,MICMAX,NSTATC,NSTATM,ICOND,KSPHER,KREPTX,ONED,PROPSC,NUMOBS,MXITST,MXITNS,MNUMS,MTC
  if (dm[3] != in.mcgrd || dm[4] != in.mdc || dm[5] != in.msc || dm[6] != in.mcmvar) {
    if (err) *err = "replay: solve.dims (MCGRD,MDC,MSC,MCMVAR) of the savepoint file are not the capsule's";
    return false;
  }
  c.dims.mswmatr = dm[7];
  c.dims.mlswmat = dm[8];
  c.dims.micmax = dm[9];
  c.dims.ac1 = (dm[11] == 1 && dm[19] > 1) || dm[16] == 3;
  for (int32_t j : {c.jmatd, c.jmatr, c.jmatl, c.jmatu})
    if (j < 1 || j > c.dims.mswmatr) {
      if (err) *err = "replay: a matrix column of solve.swmatr.cols is outside 1..MSWMATR";
      return false;
    }
  if (c.dims.micmax < 7 || (in.nstatc == 1 && !c.dims.ac1)) {
    if (err) *err = "replay: solve.dims do not describe a solve this replay can judge (MICMAX, AC1 records)";
    return false;
  }

  // ---- pass 1: strict group grammar over ALL point records of the solve, nothing is skipped, and
  //      reconcile ALL iteration-indexed markers (iter.opt, iter.log, iter.conv, visit, sweep.ntask,
  //      state records) against a single contiguous iteration range 1..n_iters (third-pass critic R)
  std::vector<TaskRecs> groups;
  std::map<int64_t, const SpRecord*> visit;        // iteration * 8 + sweep -> visit record
  std::map<int64_t, const SpRecord*> sweep_ntask;  // iteration * 8 + sweep -> sweep.ntask record
  std::map<int32_t, const SpRecord*> iter_opt;     // iteration -> iter.opt record
  std::map<int32_t, const SpRecord*> iter_log;     // iteration -> iter.log record
  std::map<int32_t, const SpRecord*> iter_conv;    // iteration -> iter.conv record
  int32_t n_iters = 0;
  {
    TaskRecs cur;
    bool open = false;
    auto bad = [&](const SpRecord& r, const std::string& m) {
      if (err) *err = "replay: point record " + r.name + " (record " + std::to_string(r.seq) + ", " + where(r) + "): " + m;
      return false;
    };
    for (const SpRecord& r : sp.records()) {
      if (r.isolve != opt.isolve) continue;
      if (r.iter < 0) return bad(r, "negative iteration number");
      if (r.iter > n_iters) n_iters = r.iter;
      if (r.cls != 2) {
        if (open) return bad(r, "a record of another class inside an open point group");
        if (r.ix != 0 || r.iy != 0 || r.rank != 0) return bad(r, "non-point record has non-zero point/task-rank key");
        if (r.name == "visit") {
          if (r.it != in.it || r.iter < 1 || r.sweep < 1 || r.sweep > 4 || r.cls != 3) return bad(r, "visit record has invalid key");
          if (!visit.emplace(static_cast<int64_t>(r.iter) * 8 + r.sweep, &r).second) return bad(r, "duplicate visit record");
        } else if (r.name == "sweep.ntask") {
          if (r.it != in.it || r.iter < 1 || r.sweep < 1 || r.sweep > 4 || r.cls != 3) return bad(r, "sweep.ntask has invalid key");
          if (!sweep_ntask.emplace(static_cast<int64_t>(r.iter) * 8 + r.sweep, &r).second) return bad(r, "duplicate sweep.ntask record");
        } else if (r.name == "iter.opt") {
          if (r.it != in.it || r.iter < 1 || r.sweep != 0 || r.cls != 5) return bad(r, "iter.opt has invalid key");
          if (!iter_opt.emplace(r.iter, &r).second) return bad(r, "duplicate iter.opt record");
        } else if (r.name == "iter.log") {
          if (r.it != in.it || r.iter < 1 || r.sweep != 0 || r.cls != 4) return bad(r, "iter.log has invalid key");
          if (!iter_log.emplace(r.iter, &r).second) return bad(r, "duplicate iter.log record");
        } else if (r.name == "iter.conv") {
          if (r.it != in.it || r.iter < 1 || r.sweep != 0 || r.cls != 4) return bad(r, "iter.conv has invalid key");
          if (!iter_conv.emplace(r.iter, &r).second) return bad(r, "duplicate iter.conv record");
        }
        continue;
      }
      if (r.it != in.it || r.iter < 1 || r.sweep < 1 || r.sweep > 4 || r.rank < 1) return bad(r, "point record has invalid key");
      if (r.name == "pt.entry.stencil") {
        if (open) return bad(r, "a new group starts while the group at " + where(*cur.order.front()) + " is incomplete (no pt.exit.COMPDA)");
        cur.r.clear();
        cur.order.clear();
        open = true;
      } else if (!open) {
        return bad(r, "outside a point group (no pt.entry.stencil before it)");
      } else {
        const SpRecord& h = *cur.order.front();
        if (r.it != h.it || r.iter != h.iter || r.sweep != h.sweep || r.ix != h.ix || r.iy != h.iy || r.rank != h.rank)
          return bad(r, "its key differs from its group's (" + where(h) + ")");
      }
      if (!cur.r.emplace(r.name, &r).second) return bad(r, "duplicate field in its group");
      cur.order.push_back(&r);
      if (r.name == "pt.exit.COMPDA") {
        groups.push_back(cur);
        open = false;
      }
    }
    if (open) {
      if (err) *err = "replay: the last point group at " + where(*cur.order.front()) + " is incomplete (no pt.exit.COMPDA)";
      return false;
    }
  }
  // Reconcile the contiguous iteration stream 1..n_iters before the point-group census: deleting an
  // iteration's iter.opt (and point groups) while leaving visit/log/conv/state records must fail closed.
  if (n_iters < 1) {
    if (err) *err = "replay: savepoint file has no iterations for solve " + std::to_string(opt.isolve);
    return false;
  }
  for (int32_t iter = 1; iter <= n_iters; ++iter) {
    auto it_opt = iter_opt.find(iter);
    if (it_opt == iter_opt.end() || it_opt->second->dtype != 1 || it_opt->second->elsize != 4 || it_opt->second->ndims != 1 ||
        it_opt->second->shape[0] != 25 || it_opt->second->shape[1] != 1 || it_opt->second->shape[2] != 1) {
      if (err) *err = "replay: iteration census: missing or malformed iter.opt for iteration " + std::to_string(iter) + " of " + std::to_string(n_iters);
      return false;
    }
    auto it_log = iter_log.find(iter);
    std::vector<float> lg;
    if (it_log == iter_log.end() || it_log->second->dtype != 2 || it_log->second->elsize != 4 || it_log->second->ndims != 1 ||
        it_log->second->shape[0] != 5 || it_log->second->shape[1] != 1 || it_log->second->shape[2] != 1 || !sp.read_f32(*it_log->second, &lg, err) ||
        count_nonfinite(lg.data(), 5) != 0 || lg[0] != static_cast<float>(iter)) {
      if (err && err->empty())
        *err = "replay: iteration census: missing, malformed or non-finite iter.log for iteration " + std::to_string(iter) + " of " + std::to_string(n_iters);
      return false;
    }
    auto it_conv = iter_conv.find(iter);
    std::vector<float> cv;
    if (it_conv == iter_conv.end() || it_conv->second->dtype != 2 || it_conv->second->elsize != 4 || it_conv->second->ndims != 1 ||
        it_conv->second->shape[0] != 6 || it_conv->second->shape[1] != 1 || it_conv->second->shape[2] != 1 || !sp.read_f32(*it_conv->second, &cv, err) ||
        count_nonfinite(cv.data(), 6) != 0) {
      if (err && err->empty())
        *err = "replay: iteration census: missing, malformed or non-finite iter.conv for iteration " + std::to_string(iter) + " of " + std::to_string(n_iters);
      return false;
    }
    for (int32_t s = 1; s <= 4; ++s) {
      auto v = visit.find(static_cast<int64_t>(iter) * 8 + s);
      if (v == visit.end() || v->second->dtype != 1 || v->second->elsize != 4 || v->second->ndims != 2 || v->second->shape[0] != 2 ||
          v->second->shape[1] != tab.visits[s - 1] || v->second->shape[2] != 1) {
        if (err)
          *err = "replay: iteration census: missing or malformed visit INTEGER rank 2 (2," + std::to_string(tab.visits[s - 1]) + ") for iteration " +
                 std::to_string(iter) + " sweep " + std::to_string(s);
        return false;
      }
      auto nt = sweep_ntask.find(static_cast<int64_t>(iter) * 8 + s);
      if (nt == sweep_ntask.end() || nt->second->dtype != 1 || nt->second->elsize != 4 || nt->second->ndims != 1 || nt->second->shape[0] != 1 ||
          nt->second->shape[1] != 1 || nt->second->shape[2] != 1) {
        if (err)
          *err = "replay: iteration census: missing or malformed sweep.ntask for iteration " + std::to_string(iter) + " sweep " + std::to_string(s);
        return false;
      }
    }
  }
  // ---- pass 2: exact group census of the fixture's selection (oracle/tools/swgsp.ftn90 SWGTKB:
  //      iterations 1..n_iters intersected with PTLO..PTHI, all sweeps, MOD(rank - offset, every) = 0), in serial order
  rep->groups = static_cast<int64_t>(groups.size());
  if (opt.every > 0) {
    size_t g = 0;
    std::vector<int32_t> vis;
    auto key = [](int32_t iter, int32_t sweep, int64_t rank) {
      return "iteration " + std::to_string(iter) + " sweep " + std::to_string(sweep) + " rank " + std::to_string(rank);
    };
    for (int32_t iter = 1; iter <= n_iters; ++iter) {
      if (iter < opt.pt_iter_lo || iter > opt.pt_iter_hi) continue;
      for (int32_t s = 1; s <= 4; ++s) {
        auto v = visit.find(static_cast<int64_t>(iter) * 8 + s);
        if (v == visit.end() || !sp.read_i32(*v->second, &vis, err)) {
          if (err && err->empty())
            *err = "replay: unreadable visit record for " + key(iter, s, 0).substr(0, key(iter, s, 0).find(" rank"));
          return false;
        }
        int64_t r = opt.every_offset;
        while (r < 1) r += opt.every;
        for (; r <= tab.visits[s - 1]; r += opt.every, ++g) {
          if (g >= groups.size()) {
            if (err) *err = "replay: point group census: the group of " + key(iter, s, r) + " is missing (the file ends after " + std::to_string(groups.size()) + " groups)";
            return false;
          }
          const SpRecord& h = *groups[g].order.front();
          if (h.iter != iter || h.sweep != s || h.rank != r || h.ix != vis[static_cast<size_t>(2 * (r - 1))] || h.iy != vis[static_cast<size_t>(2 * (r - 1) + 1)]) {
            if (err)
              *err = "replay: point group census: group " + std::to_string(g + 1) + " is " + where(h) + ", expected " + key(iter, s, r) + " point (" +
                     std::to_string(vis[static_cast<size_t>(2 * (r - 1))]) + "," + std::to_string(vis[static_cast<size_t>(2 * (r - 1) + 1)]) + ")";
            return false;
          }
        }
      }
    }
    if (g != groups.size()) {
      if (err) *err = "replay: point group census: group " + std::to_string(g + 1) + " at " + where(*groups[g].order.front()) + " is not in the selection";
      return false;
    }
    rep->group_census_exact = true;
  } else {
    // even without a periodic selection, verify every group's point/task-rank key against the sweep's visit table
    std::map<int64_t, std::vector<int32_t>> vis_cache;
    for (const TaskRecs& tr : groups) {
      const SpRecord& h = *tr.order.front();
      const int64_t vk = static_cast<int64_t>(h.iter) * 8 + h.sweep;
      auto vc = vis_cache.find(vk);
      if (vc == vis_cache.end()) {
        std::vector<int32_t> tmp;
        auto v = visit.find(vk);
        if (v == visit.end() || !sp.read_i32(*v->second, &tmp, err)) return false;
        vc = vis_cache.emplace(vk, std::move(tmp)).first;
      }
      const std::vector<int32_t>& vis = vc->second;
      if (h.rank < 1 || h.rank > tab.visits[h.sweep - 1] ||
          h.ix != vis[static_cast<size_t>(2 * (h.rank - 1))] || h.iy != vis[static_cast<size_t>(2 * (h.rank - 1) + 1)]) {
        if (err) *err = "replay: point group key mismatch at " + where(h);
        return false;
      }
    }
  }
  // ---- pass 3: exact ordered field census of every group (names, kinds, ordered extents)
  for (const TaskRecs& tr : groups)
    if (!check_group(c, tr)) return false;
  // ---- replay
  for (const TaskRecs& tr : groups)
    if (!process_task(c, tr)) return false;
  return true;
}

const char* const kTWitnessName[kTNumWitness] = {
    "pred_positive", "pred_zero",
    "intgrl_etot_zero", "intgrl_etot_positive", "intgrl_hs_set", "intgrl_hs_etot_le_1e-20", "intgrl_ubot_tmbot_set",
    "sordup_ymu_gt_xmu", "sordup_xmu_ge_ymu", "bsbt_stationary", "bsbt_time_term",
    "strsd_cad_zero", "strsd_lower_wrap", "strsd_lower_inner", "strsd_lower_sector_edge", "strsd_upper_wrap", "strsd_upper_inner",
    "strsd_upper_sector_edge",
    "strsd_c12_positive", "strsd_c12_negative", "strsd_c12_mixed", "strsd_c23_positive", "strsd_c23_negative", "strsd_c23_mixed",
    "strsd_lower_implicit", "strsd_lower_explicit", "strsd_upper_implicit", "strsd_upper_explicit",
    "solpre_identity_row",
    "rescale_no_negative", "rescale_negative", "rescale_atotp_floor", "rescale_factor_negative", "rescale_factor_positive"};

std::string point_replay_json(const PointReplayReport& r) {
  auto n = [](long long v) { return std::to_string(v); };
  std::string s = "{\"visits\":" + n(r.visits) + ",\"slot1_visits\":" + n(r.slot1_visits) + ",\"tasks\":" + n(r.tasks) +
                  ",\"checks\":" + n(r.checks) + ",\"values\":" + n(r.values) + ",\"mismatches\":" + n(r.mismatches) +
                  ",\"nonfinite\":" + n(r.nonfinite) + ",\"groups\":" + n(r.groups) + ",\"fields\":" + n(r.fields) + ",\"group_census\":\"" +
                  (r.group_census_exact ? "exact" : "unchecked") + "\",\"masked_q1\":" + n(r.masked_q1) + ",\"witness\":{\"dry\":" + n(r.n_dry) + ",\"no_upwind\":" + n(r.n_noupwind) +
                  ",\"no_bins\":" + n(r.n_nobins) + ",\"active\":" + n(r.n_active) + ",\"predictor\":" + n(r.n_pred) +
                  ",\"sordup\":" + n(r.n_sordup) + ",\"bsbt\":" + n(r.n_bsbt) + ",\"sordup_downgraded\":" + n(r.n_downgraded) +
                  ",\"cad_zero\":" + n(r.n_cadzero) + ",\"refraction\":" + n(r.n_refr) + ",\"rotated_geometry\":" + n(r.n_rot_geom) +
                  ",\"dep1_ne_dep2\":" + n(r.n_dep1_ne_dep2) + ",\"guard_dep1_vs_dep2\":" + n(r.n_guard_dep) + "},\"arms\":{";
  for (int i = 0; i < kTNumWitness; ++i) s += std::string(i ? ",\"" : "\"") + kTWitnessName[i] + "\":" + n(static_cast<long long>(r.witness[i]));
  s += "},\"cross_group_reads_without_barrier\":" + n(static_cast<long long>(r.witness[kTNumWitness])) + ",\"counters\":[";
  for (int i = 0; i < kTNumCounters; ++i) s += (i ? "," : "") + n(static_cast<long long>(r.counters[i]));
  s += "],\"first\":[";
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
