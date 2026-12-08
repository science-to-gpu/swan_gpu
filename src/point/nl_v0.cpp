// V0 harness of lane m1b-nl-triad (see nl_v0.h).
#include "point/nl_v0.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <tuple>

#include "core/arena.h"
#include "core/executor.h"
#include "core/lane.h"
#include "core/policy.h"

namespace swg {
namespace {

bool fail(std::string* e, const std::string& m) {
  if (e) *e = m;
  return false;
}
uint32_t bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}
bool same(float a, float b) { return bits(a) == bits(b); }

using Key = std::tuple<int32_t, int32_t, int32_t, int32_t, int32_t>;  // isolve, iter, sweep, ix, iy

struct TaskRecs {
  std::map<std::string, const SpRecord*> r;
  const SpRecord* get(const std::string& n) const {
    auto it = r.find(n);
    return it == r.end() ? nullptr : it->second;
  }
};

std::vector<std::string> split_names(const SpFile& f, const SpRecord& r) {
  std::vector<char> buf(static_cast<size_t>(r.nbytes) + 1, 0);
  std::string e;
  std::vector<std::string> out;
  if (!f.read(r, buf.data(), &e)) return out;
  std::string s(buf.data());
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\0')) tok.pop_back();
    while (!tok.empty() && tok.front() == ' ') tok.erase(tok.begin());
    out.push_back(tok);
  }
  return out;
}

void* host_alloc(uint64_t bytes, void*) {
  const uint64_t sz = bytes > 0 ? ((bytes + 255ull) / 256ull) * 256ull : 256ull;
  return std::aligned_alloc(256, static_cast<size_t>(sz));
}
void host_free(void* p, void*) { std::free(p); }

}  // namespace

bool nl_v0_load(const std::string& capsule, const std::string& spp, int32_t max_tasks, int32_t mutant, NlV0Data* d, std::string* err) {
  Capsule cap;
  if (!cap.load(capsule, err)) return false;
  CapsuleSource src(cap);
  TInput in;
  if (!load_tinput(src, &in, err)) return false;
  SpFile f;
  if (!f.open(spp, err)) return false;
  const int32_t mdc = in.mdc, msc = in.msc, nb = mdc * msc, mcmvar = in.mcmvar;
  d->mdc = mdc;
  d->msc = msc;
  if (!in.sigpow) return fail(err, "nl_v0: the capsule has no SIGPOW");
  d->spcsig.assign(in.spcsig, in.spcsig + msc);
  d->sigpow1.assign(in.sigpow, in.sigpow + msc);
  d->sigpow2.assign(in.sigpow + msc, in.sigpow + 2 * msc);
  d->nb = nb;
  // per-iteration options
  std::vector<std::string> optn;
  std::map<int32_t, std::vector<int32_t>> opt;
  std::map<Key, TaskRecs> tasks;
  for (const SpRecord& r : f.records()) {
    if (r.name == "iter.opt.names") optn = split_names(f, r);
    else if (r.name == "iter.opt") {
      std::vector<int32_t> v;
      if (!f.read_i32(r, &v, err)) return false;
      opt[r.iter] = v;
    } else if (r.name.compare(0, 3, "pt.") == 0) {
      tasks[Key{r.isolve, r.iter, r.sweep, r.ix, r.iy}].r[r.name] = &r;
    }
  }
  auto optv = [&](int32_t iter, const char* name) -> int32_t {
    for (size_t i = 0; i < optn.size(); ++i)
      if (optn[i] == name) return opt.count(iter) ? opt[iter][i] : -999;
    return -999;
  };
  // TCOLL attestation from the QTL2 record shape (the host does not export TCOLL)
  int32_t tcoll = -1;
  for (auto& kv : tasks) {
    const SpRecord* q = kv.second.get("pt.src.triad.QTL2");
    if (q) {
      if (q->shape[0] == msc * (msc - 1) / 2) tcoll = 1;
      else if (q->shape[0] == msc * msc) tcoll = 0;
      else if (q->shape[0] == msc && in.itriad == 1) tcoll = 1;
      break;
    }
  }
  d->tcoll = tcoll;
  NlConst& k = d->tab.k;
  if (!nl_load_params(src, in, tcoll, &k, err)) return false;
  std::string why;
  if (!nl_admissible(in, k, tcoll, &why)) return fail(err, "not admissible: " + why);
  if (!nl_build_tables(in, &d->tab, err)) return false;
  k.q.mutant = mutant == 1 ? 1 : 0;
  k.t.mutant = (mutant >= 2 && mutant <= 4) ? mutant : 0;
  // FAC3WW over every grid point of the solve (dry-point NaN accounting, swancom4.ftn:3624-3627, 3694)
  if (in.itriad > 0) {
    std::vector<real> row(static_cast<size_t>(d->tab.qtl2_len));
    const float* dep2 = in.col(in.jdp2);
    for (int32_t ip = 2; ip <= in.mcgrd; ++ip) {
      const float dp = dep2[ip - 1];
      const int64_t n = nl_qtl2_point(in, d->tab, dp, row.data());
      if (!(dp > in.depmin)) {
        ++d->dry_points;
        d->dry_nan += n;
      } else if (n) {
        return fail(err, "FAC3WW: NaN QTRI2 at a wet point " + std::to_string(ip));
      }
    }
  }
  const SpRecord* swn = f.first("solve.swmatr.names");
  const SpRecord* swc = f.first("solve.swmatr.cols");
  int32_t jmatd = -1, jmatr = -1, mswmatr = 0;
  if (swn && swc) {
    std::vector<std::string> nm = split_names(f, *swn);
    std::vector<int32_t> cols;
    if (!f.read_i32(*swc, &cols, err)) return false;
    for (size_t i = 0; i < nm.size() && i < cols.size(); ++i) {
      if (nm[i] == "JMATD") jmatd = cols[i];
      if (nm[i] == "JMATR") jmatr = cols[i];
    }
  }
  if (jmatd < 1 || jmatr < 1) return fail(err, "solve.swmatr JMATD/JMATR missing");
  std::vector<float> v, w;
  auto rd = [&](const SpRecord* r, std::vector<float>* o) { return r && f.read_f32(*r, o, err); };
  auto rdi = [&](const SpRecord* r, std::vector<int32_t>* o) { return r && f.read_i32(*r, o, err); };
  int32_t nt = 0;
  for (auto& kv : tasks) {
    const TaskRecs& T = kv.second;
    const SpRecord* rsrc = T.get("pt.source.SWMATR");
    if (!rsrc) continue;
    if (max_tasks > 0 && nt >= max_tasks) break;
    const int32_t iter = std::get<1>(kv.first), sweep = std::get<2>(kv.first), ix = std::get<3>(kv.first), iy = std::get<4>(kv.first);
    NlTaskIn ti;
    // AC2 at SOURCE (after SINTGRL and its optional EMAX rescale)
    std::vector<float> ac2;
    if (!rd(T.get("pt.source.AC2"), &ac2) || static_cast<int32_t>(ac2.size()) != nb) return fail(err, "pt.source.AC2 missing");
    std::vector<float> ac2i;
    if (!rd(T.get("pt.intgrl.AC2"), &ac2i)) return fail(err, "pt.intgrl.AC2 missing");
    if (std::memcmp(ac2.data(), ac2i.data(), ac2.size() * 4) != 0) return fail(err, "pt.intgrl.AC2 != pt.source.AC2");
    // AC2 on SINTGRL entry: pt.pred.AC2 (PRECOR iterations) else the entry stencil's own point
    std::vector<float> pre;
    if (T.get("pt.pred.AC2")) {
      if (!rd(T.get("pt.pred.AC2"), &pre)) return false;
    } else {
      if (!rd(T.get("pt.entry.AC2"), &pre)) return fail(err, "pt.entry.AC2 missing");
      pre.resize(static_cast<size_t>(nb));
    }
    for (int32_t is = 0; is < msc; ++is) {
      float s1 = 0.f, s2 = 0.f;
      for (int32_t id = 0; id < mdc; ++id) {
        s1 = s1 + pre[static_cast<size_t>(is * mdc + id)];
        s2 = s2 + ac2[static_cast<size_t>(is * mdc + id)];
      }
      d->fs_pre.push_back(s1);
      d->fs_post.push_back(s2);
    }
    d->ac2.insert(d->ac2.end(), ac2.begin(), ac2.end());
    // COMPDA: SINTGRL output (DEP2) and entry (URSELL / BIPHAS before SINTGRL)
    std::vector<float> cin, cent;
    if (!rd(T.get("pt.intgrl.COMPDA"), &cin)) return fail(err, "pt.intgrl.COMPDA missing");
    if (T.get("pt.pred.COMPDA")) {
      if (!rd(T.get("pt.pred.COMPDA"), &cent)) return false;
    } else if (!rd(T.get("pt.entry.COMPDA"), &cent)) {
      return fail(err, "pt.entry.COMPDA missing");
    }
    (void)mcmvar;
    ti.dep = cin[static_cast<size_t>(in.jdp2 - 1)];
    ti.urs_in = cent[static_cast<size_t>(in.jursel - 1)];
    ti.biph_in = cent[static_cast<size_t>(in.jbiph - 1)];
    if (!rd(T.get("pt.intgrl.HS"), &v)) return false;
    ti.hs = v[0];
    if (!rd(T.get("pt.intgrl.ETOT"), &v)) return false;
    ti.etot = v[0];
    std::vector<int32_t> iv;
    if (!rdi(T.get("pt.psel.IDDLOW"), &iv)) return false;
    ti.iddlow = iv[0];
    if (!rdi(T.get("pt.psel.IDDTOP"), &iv)) return false;
    ti.iddtop = iv[0];
    if (!rdi(T.get("pt.psel.ISSTOP"), &iv)) return false;
    ti.isstop = iv[0];
    ti.ursell_rule = (sweep == 1) || (sweep == 2 && ix == 1) || (sweep == 3 && iy == 1) || (sweep == 4 && ix == in.mxc && iy == 1);
    const int32_t icur = optv(iter, "ICUR");
    ti.triad_on = (icur == 0 || iter > 1) && optv(iter, "ITRIAD") > 0;
    ti.iquad = optv(iter, "IQUAD");
    ti.rank = rsrc->rank;
    if (!rdi(T.get("pt.psel.IDCMIN"), &iv)) return false;
    d->idcmin.insert(d->idcmin.end(), iv.begin(), iv.end());
    if (!rdi(T.get("pt.psel.IDCMAX"), &iv)) return false;
    d->idcmax.insert(d->idcmax.end(), iv.begin(), iv.end());
    if (!rd(T.get("pt.psel.KWAVE"), &v)) return false;
    d->kwave1.insert(d->kwave1.end(), v.begin(), v.begin() + msc);
    if (!rd(T.get("pt.psel.CGO"), &v)) return false;
    d->cgo1.insert(d->cgo1.end(), v.begin(), v.begin() + msc);
    // host QTRI2 row of this point
    std::vector<real> q2(static_cast<size_t>(d->tab.qtl2_len > 0 ? d->tab.qtl2_len : 1), 0.f);
    if (d->tab.qtl2_len > 0) d->qtl2_nan_rows += nl_qtl2_point(in, d->tab, ti.dep, q2.data());
    d->qtl2.insert(d->qtl2.end(), q2.begin(), q2.begin() + (d->tab.qtl2_len > 0 ? d->tab.qtl2_len : 0));
    // matrix entering the triad stage: last earlier stage record, else zero (SOURCE zeroes IMATRA/IMATDA)
    const char* stages[] = {"pt.src.wcap", "pt.src.wind", "pt.src.surf", "pt.src.sbot"};
    std::vector<float> mra(static_cast<size_t>(nb), 0.f), mda(static_cast<size_t>(nb), 0.f);
    for (const char* s : stages) {
      if (T.get(std::string(s) + ".IMATRA")) {
        if (!rd(T.get(std::string(s) + ".IMATRA"), &mra) || !rd(T.get(std::string(s) + ".IMATDA"), &mda)) return false;
        break;
      }
    }
    d->m_ra.insert(d->m_ra.end(), mra.begin(), mra.end());
    d->m_da.insert(d->m_da.end(), mda.begin(), mda.end());
    // expected
    if (!rd(T.get("pt.intgrl.KMESPC"), &v)) return false;
    d->x_kmespc.push_back(v[0]);
    if (!rd(T.get("pt.intgrl.SMEBRK"), &v)) return false;
    d->x_smebrk.push_back(v[0]);
    const bool ht = T.get("pt.src.triad.IMATRA") != nullptr;
    d->has_tri.push_back(ht);
    std::vector<float> tra = mra, tda = mda;
    if (ht) {
      if (!rd(T.get("pt.src.triad.IMATRA"), &tra) || !rd(T.get("pt.src.triad.IMATDA"), &tda)) return false;
      if (!rd(T.get("pt.src.triad.URSELL"), &v)) return false;
      d->x_ursell.push_back(v[0]);
      if (!rd(T.get("pt.src.triad.BIPHAS"), &v)) return false;
      d->x_biphas.push_back(v[0]);
    } else {
      d->x_ursell.push_back(cin[static_cast<size_t>(in.jursel - 1)]);
      d->x_biphas.push_back(cin[static_cast<size_t>(in.jbiph - 1)]);
    }
    const bool hq = T.get("pt.src.triad.QTL2") != nullptr;
    d->has_qtl2.push_back(hq);
    {
      std::vector<float> xq(static_cast<size_t>(d->tab.qtl2_len), 0.f);
      if (hq) {
        if (!rd(T.get("pt.src.triad.QTL2"), &xq) || static_cast<int32_t>(xq.size()) != d->tab.qtl2_len) return fail(err, "QTL2 shape");
      }
      d->x_qtl2.insert(d->x_qtl2.end(), xq.begin(), xq.end());
    }
    d->x_tri_ra.insert(d->x_tri_ra.end(), tra.begin(), tra.end());
    d->x_tri_da.insert(d->x_tri_da.end(), tda.begin(), tda.end());
    const bool hs = T.get("pt.src.snl2.IMATRA") != nullptr;
    d->has_snl2.push_back(hs);
    std::vector<float> ora = tra, oda = tda;
    if (hs && (!rd(T.get("pt.src.snl2.IMATRA"), &ora) || !rd(T.get("pt.src.snl2.IMATDA"), &oda))) return false;
    d->x_out_ra.insert(d->x_out_ra.end(), ora.begin(), ora.end());
    d->x_out_da.insert(d->x_out_da.end(), oda.begin(), oda.end());
    if (!rd(rsrc, &w)) return false;
    mswmatr = static_cast<int32_t>(w.size() / static_cast<size_t>(nb));
    if (jmatr > mswmatr || jmatd > mswmatr) return fail(err, "SWMATR shape");
    d->x_src_ra.insert(d->x_src_ra.end(), w.begin() + static_cast<int64_t>(jmatr - 1) * nb, w.begin() + static_cast<int64_t>(jmatr) * nb);
    d->x_src_da.insert(d->x_src_da.end(), w.begin() + static_cast<int64_t>(jmatd - 1) * nb, w.begin() + static_cast<int64_t>(jmatd) * nb);
    d->tin.push_back(ti);
    d->ranks.push_back(ti.rank);
    d->t_iter.push_back(iter);
    d->t_sweep.push_back(sweep);
    d->t_ix.push_back(ix);
    d->t_iy.push_back(iy);
    ++nt;
  }
  d->ntasks = nt;
  if (nt == 0) return fail(err, "no task with pt.source.SWMATR in the savepoint file");
  return true;
}

NlV0Views nl_v0_views(const NlV0Data& d) {
  NlV0Views v;
  v.k = d.tab.k;
  v.spcsig = d.spcsig.data();
  v.sigpow1 = d.sigpow1.data();
  v.sigpow2 = d.sigpow2.data();
  v.af11 = d.tab.af11.empty() ? nullptr : d.tab.af11.data();
  v.qtl1 = d.tab.qtl1.empty() ? nullptr : d.tab.qtl1.data();
  v.tin = d.tin.data();
  v.ac2 = d.ac2.data();
  v.fs_pre = d.fs_pre.data();
  v.fs_post = d.fs_post.data();
  v.kwave1 = d.kwave1.data();
  v.cgo1 = d.cgo1.data();
  v.idcmin = d.idcmin.data();
  v.idcmax = d.idcmax.data();
  v.qtl2 = d.qtl2.data();
  v.qtl2_len = d.tab.qtl2_len;
  v.m_ra = d.m_ra.data();
  v.m_da = d.m_da.data();
  v.ranks = d.ranks.data();
  v.ntasks = d.ntasks;
  return v;
}

void nl_v0_compare(const NlV0Data& d, int32_t ncase, int32_t rot, const std::vector<real>& tri_ra, const std::vector<real>& tri_da,
                   const std::vector<real>& out_ra, const std::vector<real>& out_da, const std::vector<real>& out_scal,
                   const std::vector<uint32_t>& ev, NlV0Result* r) {
  const int32_t n = d.ntasks, nb = d.nb;
  if (r->want_dump) {
    r->dump.clear();
    for (const std::vector<real>* a : {&tri_ra, &tri_da, &out_ra, &out_da, &out_scal}) r->dump.insert(r->dump.end(), a->begin(), a->end());
  }
  r->tasks = n;
  r->cases = ncase;
  auto note = [&](const std::string& what, int32_t b, int32_t t, int64_t i, float got, float want) {
    if (!r->first.empty()) return;
    const int32_t s = static_cast<int32_t>((static_cast<int64_t>(t) + static_cast<int64_t>(b) * rot) % n);
    char buf[320];
    std::snprintf(buf, sizeof buf, "%s case %d task %d (iter %d sweep %d ix %d iy %d rank %d) idx %lld got %.9g (0x%08x) want %.9g (0x%08x)",
                  what.c_str(), b, t, d.t_iter[s], d.t_sweep[s], d.t_ix[s], d.t_iy[s], d.ranks[s], static_cast<long long>(i), got, bits(got),
                  want, bits(want));
    r->first = buf;
  };
  for (int32_t b = 0; b < ncase; ++b)
    for (int32_t t = 0; t < n; ++t) {
      const int32_t s = static_cast<int32_t>((static_cast<int64_t>(t) + static_cast<int64_t>(b) * rot) % n);
      const int64_t o = static_cast<int64_t>(b) * n + t;
      const uint32_t e = ev[static_cast<size_t>(o)];
      for (int i = 0; i < 16; ++i)
        if (e & (1u << i)) ++r->ev_counts[i];
      if (e & kNlEvUncovered) {
        ++r->uncovered;
        if (r->first.empty()) note("uncovered", b, t, 0, 0.f, 0.f);
      }
      const real* sc = out_scal.data() + o * kNlNScal;
      if (!same(sc[kNlSKmespc], d.x_kmespc[s])) {
        ++r->d_kmespc;
        note("KMESPC", b, t, 0, sc[kNlSKmespc], d.x_kmespc[s]);
      }
      if (!same(sc[kNlSSmebrk], d.x_smebrk[s])) {
        ++r->d_smebrk;
        note("SMEBRK", b, t, 0, sc[kNlSSmebrk], d.x_smebrk[s]);
      }
      if (!same(sc[kNlSUrsell], d.x_ursell[s])) {
        ++r->d_ursell;
        note("URSELL", b, t, 0, sc[kNlSUrsell], d.x_ursell[s]);
      }
      if (!same(sc[kNlSBiphas], d.x_biphas[s])) {
        ++r->d_biphas;
        note("BIPHAS", b, t, 0, sc[kNlSBiphas], d.x_biphas[s]);
      }
      if (b == 0 && d.has_qtl2[static_cast<size_t>(s)]) {
        ++r->n_qtl2;
        const int64_t L = d.tab.qtl2_len;
        for (int64_t i = 0; i < L; ++i)
          if (!same(d.qtl2[static_cast<size_t>(s * L + i)], d.x_qtl2[static_cast<size_t>(s * L + i)])) {
            ++r->d_qtl2;
            note("QTL2", b, t, i, d.qtl2[static_cast<size_t>(s * L + i)], d.x_qtl2[static_cast<size_t>(s * L + i)]);
          }
      }
      if (d.has_tri[static_cast<size_t>(s)]) ++r->n_tri;
      if (d.has_snl2[static_cast<size_t>(s)]) ++r->n_snl2;
      for (int32_t i = 0; i < nb; ++i) {
        const int64_t g = o * nb + i, x = static_cast<int64_t>(s) * nb + i;
        if (!same(tri_ra[static_cast<size_t>(g)], d.x_tri_ra[static_cast<size_t>(x)]) ||
            !same(tri_da[static_cast<size_t>(g)], d.x_tri_da[static_cast<size_t>(x)])) {
          ++r->d_tri;
          const bool ra = !same(tri_ra[static_cast<size_t>(g)], d.x_tri_ra[static_cast<size_t>(x)]);
          note(ra ? "triad.IMATRA" : "triad.IMATDA", b, t, i, ra ? tri_ra[static_cast<size_t>(g)] : tri_da[static_cast<size_t>(g)],
               ra ? d.x_tri_ra[static_cast<size_t>(x)] : d.x_tri_da[static_cast<size_t>(x)]);
        }
        if (!same(out_ra[static_cast<size_t>(g)], d.x_out_ra[static_cast<size_t>(x)]) ||
            !same(out_da[static_cast<size_t>(g)], d.x_out_da[static_cast<size_t>(x)])) {
          ++r->d_out;
          const bool ra = !same(out_ra[static_cast<size_t>(g)], d.x_out_ra[static_cast<size_t>(x)]);
          note(ra ? "snl2.IMATRA" : "snl2.IMATDA", b, t, i, ra ? out_ra[static_cast<size_t>(g)] : out_da[static_cast<size_t>(g)],
               ra ? d.x_out_ra[static_cast<size_t>(x)] : d.x_out_da[static_cast<size_t>(x)]);
        }
        if (!same(out_ra[static_cast<size_t>(g)], d.x_src_ra[static_cast<size_t>(x)]) ||
            !same(out_da[static_cast<size_t>(g)], d.x_src_da[static_cast<size_t>(x)])) {
          ++r->d_src;
          note("source.SWMATR", b, t, i, out_ra[static_cast<size_t>(g)], d.x_src_ra[static_cast<size_t>(x)]);
        }
      }
    }
}

std::string nl_v0_json(const NlV0Data& d, const NlV0Result& r) {
  auto esc = [](const std::string& s) {
    std::string q;
    for (char ch : s) {
      if (ch == '"' || ch == '\\') q += '\\';
      q += ch;
    }
    return q;
  };
  static const char* evn[] = {"percir", "range4", "snl2_ran", "snl2_skip_ursell", "triad_ran", "triad_urs_on", "triad_urs_off",
                              "ursell_set", "ursell_kept", "etot_zero", "lta_idw", "dcta_pairs", "uncovered", "ursell_ge_10", "b14", "b15"};
  std::ostringstream o;
  o << "{\"tasks\":" << r.tasks << ",\"cases\":" << r.cases << ",\"itriad\":" << d.tab.k.itriad << ",\"iquad\":" << d.tab.k.iquad
    << ",\"tcoll_attested\":" << d.tcoll << ",\"diffs\":{\"kmespc\":" << r.d_kmespc << ",\"smebrk\":" << r.d_smebrk << ",\"ursell\":" << r.d_ursell
    << ",\"biphas\":" << r.d_biphas << ",\"qtl2\":" << r.d_qtl2 << ",\"triad\":" << r.d_tri << ",\"snl2\":" << r.d_out << ",\"source_swmatr\":" << r.d_src
    << ",\"batch\":" << r.d_batch << ",\"uncovered\":" << r.uncovered << "},\"compared\":{\"triad_records\":" << r.n_tri << ",\"snl2_records\":" << r.n_snl2
    << ",\"qtl2_records\":" << r.n_qtl2 << "},\"events\":{";
  for (int i = 0; i < 14; ++i) o << (i ? "," : "") << "\"" << evn[i] << "\":" << r.ev_counts[i];
  o << "},\"fac3ww\":{\"dry_points\":" << d.dry_points << ",\"dry_nan_entries\":" << d.dry_nan << ",\"task_nan_entries\":" << d.qtl2_nan_rows
    << ",\"qtl2_len\":" << d.tab.qtl2_len << "},\"fac4ww\":{\"mscmax\":" << d.tab.k.q.mscmax << ",\"mdcmax\":" << d.tab.k.q.mdcmax
    << ",\"idp\":" << d.tab.k.q.idp << ",\"idm\":" << d.tab.k.q.idm << ",\"isp\":" << d.tab.k.q.isp << ",\"ism\":" << d.tab.k.q.ism
    << "},\"lta_idw\":" << d.tab.k.t.idw << ",\"slot_reals\":" << nl_slot_reals(d.tab.k) << ",\"arena\":{\"allocations\":" << r.arena_allocations << ",\"late_requests\":" << r.arena_late << ",\"bytes\":" << r.arena_bytes
    << ",\"slots\":" << r.slots << "},\"mismatches\":" << r.mismatches()
    << ",\"first\":\"" << esc(r.first) << "\"}";
  return o.str();
}

// One proven, edge-free schedule: every task in one level chunked to `width`, sweep 1 only (V0 points are independent).
SweepSchedule nl_v0_schedule(int32_t n, int32_t width) {
  SweepSchedule s;
  s.ntasks = n;
  s.level_ptr.push_back(0);
  for (int32_t a = 0; n > 0 && a < n; a += width) s.level_ptr.push_back(a + width < n ? a + width : n);
  s.max_width = 0;
  for (size_t l = 0; l + 1 < s.level_ptr.size(); ++l) {
    const int32_t w = s.level_ptr[l + 1] - s.level_ptr[l];
    if (w > s.max_width) s.max_width = w;
  }
  s.succ_ptr.assign(static_cast<size_t>(n) + 1, 0);
  s.indeg.assign(static_cast<size_t>(n), 0);
  for (int32_t t = 0; t < n; ++t) s.roots.push_back(t);
  s.dag_proven = true;
  return s;
}

bool nl_v0_run_cpu(const NlV0Data& d, const std::string& mode, int32_t ncase, int32_t rot, uint32_t seed, NlV0Result* r, std::string* err) {
  using Fn = NlV0PointFn<DirFast, ActiveFpProfile>;
  SweepSchedule sched[4];
  sched[0] = nl_v0_schedule(d.ntasks, 64);
  for (int s = 1; s < 4; ++s) sched[s] = nl_v0_schedule(0, 1);
  UnifiedExecConfig cfg;
  cfg.executor = mode;
  cfg.seed = seed;
  cfg.max_slots = 16;
  Arena arena;
  CpuExecutor<Fn, DirFast, ActiveFpProfile> ex;
  const int64_t slot = nl_slot_reals(d.tab.k);
  if (!ex.init(ncase, sched, cfg, static_cast<int32_t>(slot), 16, 0, false, &arena, err)) return false;
  if (!arena.commit(host_alloc, host_free, nullptr, err)) return false;
  ex.post_commit(&arena, 0x7fc0dead);
  const size_t m = static_cast<size_t>(ncase) * d.ntasks * d.nb;
  std::vector<real> tri_ra(m), tri_da(m), out_ra(m), out_da(m), sc(static_cast<size_t>(ncase) * d.ntasks * kNlNScal);
  std::vector<uint32_t> ev(static_cast<size_t>(ncase) * d.ntasks);
  NlV0Views v = nl_v0_views(d);
  v.tri_ra = tri_ra.data();
  v.tri_da = tri_da.data();
  v.out_ra = out_ra.data();
  v.out_da = out_da.data();
  v.out_scal = sc.data();
  v.ev = ev.data();
  v.slots = ex.slots_ptr();
  v.slot_stride = ex.slot_stride();
  v.slot_guard = ex.slot_guard();
  v.rot = rot;
  SerialLane lane;
  UnifiedSweepStats st;
  if (!ex.run_sweep(0, v, nullptr, false, &st, lane, err)) return false;
  r->arena_allocations = static_cast<int64_t>(arena.allocations());
  r->arena_late = static_cast<int64_t>(arena.late_requests());
  r->arena_bytes = arena.planned_bytes();
  r->slots = ex.nslots();
  nl_v0_compare(d, ncase, rot, tri_ra, tri_da, out_ra, out_da, sc, ev, r);
  return true;
}

}  // namespace swg
