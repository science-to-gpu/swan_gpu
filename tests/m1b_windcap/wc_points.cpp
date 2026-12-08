// V0 of lane m1b-wind-cap-sph: every phase of the windcap point task (WINDP1 tables, SPROSD+DSPHER CAD, SPREDT,
// SINTGRL M_WCAP moments, SOURCE wind + whitecapping, ACTION/STRSD with TRAC, SOLPRE, SOLMAT, RESCALE, ADDDIS,
// WINDP3, exit) against the instrumented oracle's point-phase savepoints (SWG_SP_SRCPHASE=1), bit for bit, through
// the executor's single-task replay (cpu: witness lane; cuda: the device kernel).
// Usage: wc_points <capsule.swgc> <sp.swgsp> [--yoffs Y] [--cdcap C] [--backend cpu|cuda] [--device N] [--mutant M]
//                  [--canary BITS] [--live-p] [--json out.json]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "point/swgsp.h"
#include "point/windcap_exec.h"

using namespace swg;

namespace {

struct Cmp {
  int64_t n = 0, diffs = 0, nan_got = 0;
  std::string first;
};
std::map<std::string, Cmp> g_cmp;
std::string g_where;

uint32_t bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}
bool is_nan_bits(uint32_t u) { return (u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u; }

template <class Use>
void cmpf(const std::string& key, const float* got, const float* want, int64_t n, Use use, int32_t mdc = 0) {
  Cmp& c = g_cmp[key];
  for (int64_t i = 0; i < n; ++i) {
    if (!use(i)) continue;
    ++c.n;
    const uint32_t a = bits(got[i]), b = bits(want[i]);
    if (is_nan_bits(a)) ++c.nan_got;
    if (a != b) {
      if (c.diffs == 0) {
        char buf[256];
        if (mdc > 0)
          std::snprintf(buf, sizeof buf, "%s bin(id %lld, is %lld): got %.9g (0x%08x) want %.9g (0x%08x)", g_where.c_str(),
                        static_cast<long long>(i % mdc + 1), static_cast<long long>(i / mdc + 1), static_cast<double>(got[i]), a,
                        static_cast<double>(want[i]), b);
        else
          std::snprintf(buf, sizeof buf, "%s [%lld]: got %.9g (0x%08x) want %.9g (0x%08x)", g_where.c_str(), static_cast<long long>(i + 1),
                        static_cast<double>(got[i]), a, static_cast<double>(want[i]), b);
        c.first = buf;
      }
      ++c.diffs;
    }
  }
}
void cmpf_all(const std::string& key, const float* got, const float* want, int64_t n, int32_t mdc = 0) {
  cmpf(key, got, want, n, [](int64_t) { return true; }, mdc);
}
void cmpi(const std::string& key, int64_t got, int64_t want) {
  Cmp& c = g_cmp[key];
  ++c.n;
  if (got != want) {
    if (c.diffs == 0) c.first = g_where + ": got " + std::to_string(got) + " want " + std::to_string(want);
    ++c.diffs;
  }
}

struct Group {
  std::map<std::string, const SpRecord*> r;
  const SpRecord* get(const char* n) const {
    auto it = r.find(n);
    return it == r.end() ? nullptr : it->second;
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: wc_points <capsule> <savepoints> [--yoffs Y] [--cdcap C] [--backend cpu|cuda] [--device N] [--mutant M] [--canary B] [--live-p] [--json f]\n");
    return 2;
  }
  std::string backend = "cpu", json;
  int32_t device = 0, mutant = 0, canary = 0;
  bool live_p = false, have_yoffs = false, have_cdcap = false;
  float yoffs = 0.f, cdcap = 0.f;
  for (int i = 3; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--yoffs") && i + 1 < argc) {
      yoffs = std::strtof(argv[++i], nullptr);
      have_yoffs = true;
    } else if (!std::strcmp(argv[i], "--cdcap") && i + 1 < argc) {
      cdcap = std::strtof(argv[++i], nullptr);
      have_cdcap = true;
    } else if (!std::strcmp(argv[i], "--backend") && i + 1 < argc) backend = argv[++i];
    else if (!std::strcmp(argv[i], "--device") && i + 1 < argc) device = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--mutant") && i + 1 < argc) mutant = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--canary") && i + 1 < argc) canary = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--live-p")) live_p = true;
    else if (!std::strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
    else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  std::string err;
  Capsule cap;
  if (!cap.load(argv[1], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  CapsuleSource src(cap);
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
  const int32_t mdc = T.mdc, msc = T.msc, nb = mdc * msc, np = T.mcgrd, mcm = T.mcmvar;
  std::unique_ptr<WExec> ex = backend == "cuda" ? make_wexec_cuda() : make_wexec_cpu();
  if (!ex) {
    std::fprintf(stderr, "backend %s not available\n", backend.c_str());
    return 2;
  }
  TExecSpec spec;
  spec.ncase = 1;
  spec.tab = &wt.t;
  spec.spcsig = T.spcsig;
  spec.device_ordinal = device;
  spec.budget_bytes = windcap_budget_bytes(1, np, mdc, msc) + (64ull << 20);
  WExecOptions eo;
  eo.canary = canary;
  eo.frozen_p = !live_p;
  eo.capture = true;
  if (!ex->wcreate(spec, &wt, eo, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  SpFile sp;
  if (!sp.open(argv[2], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  // SWMATR column layout of the oracle (solve.swmatr.cols): JMATD JMATR JMATL JMATU JMAT5 JMAT6 JDIS0 JDIS1 JGEN0 JGEN1
  // JRED0 JRED1 JTRA0 JTRA1 JLEK1 JAOLD
  int32_t JM[16];
  {
    const SpRecord* r = sp.first("solve.swmatr.cols");
    std::vector<int32_t> v;
    if (!r || !sp.read_i32(*r, &v, &err) || v.size() != 16) {
      std::fprintf(stderr, "no solve.swmatr.cols\n");
      return 2;
    }
    const int32_t want[16] = {1, 2, 3, 4, 5, 6, 7, 15, 23, 24, 25, 29, 33, 36, 40, 39};
    for (int i = 0; i < 16; ++i) {
      JM[i] = v[static_cast<size_t>(i)];
      if (JM[i] != want[i]) {
        std::fprintf(stderr, "unexpected SWMATR layout (column %d = %d)\n", i, JM[i]);
        return 2;
      }
    }
  }
  // device column -> COMPDA column (1-based), -1 = unused
  int32_t jdev[kWNumCols];
  {
    const int32_t tc[kNumCols] = {T.jhs, T.jubot, T.jpbot, T.jqb, T.jursel, T.jbiph};
    for (int32_t c = 0; c < kWNumCols; ++c) jdev[c] = c < kNumCols ? tc[c] : (c - kNumCols < wt.nextra ? wt.extra_j[c - kNumCols] : -1);
  }
  auto col_used = [&](int32_t c) { return jdev[c] > 0 && !(jdev[c] == T.jqb && T.isurf == 0); };  // Q1: JQB undefined with ISURF = 0

  std::map<int64_t, int32_t> index[4];
  for (int s = 0; s < 4; ++s)
    for (size_t i = 0; i < wt.t.tasks[s].size(); ++i)
      index[s][static_cast<int64_t>(wt.t.tasks[s][i].iy) * 100000 + wt.t.tasks[s][i].ix] = static_cast<int32_t>(i);

  std::vector<float> ac2(static_cast<size_t>(np) * static_cast<size_t>(nb), 0.f), cols(static_cast<size_t>(kWNumCols) * static_cast<size_t>(np), 0.f);
  std::vector<float> buf, buf2;
  std::vector<int32_t> ibuf;
  int64_t groups = 0, slot1 = 0, tasks = 0, active = 0, pred_tasks = 0, precor_tasks = 0, wcap_tasks = 0, wcap_active = 0, q2_tasks = 0, dspher_tasks = 0, uf_tasks = 0;
  int64_t cad_bins = 0, adddis_tasks = 0, nonfinite_events = 0;
  int64_t iters_seen[4] = {0, 0, 0, 0};
  unsigned long long cnt_tot[kWNumCounters] = {};
  bool fail = false;

  const std::vector<SpRecord>& recs = sp.records();
  for (size_t ri = 0; ri < recs.size() && !fail; ++ri) {
    if (recs[ri].name != "pt.entry.stencil") continue;
    const SpRecord& e = recs[ri];
    Group G;
    for (size_t rj = ri; rj < recs.size(); ++rj) {
      const SpRecord& r = recs[rj];
      if (rj > ri && (r.name == "pt.entry.stencil" || r.name.compare(0, 3, "pt.") != 0)) break;
      G.r[r.name] = &r;
    }
    ++groups;
    if (!sp.read_i32(e, &ibuf, &err)) {
      fail = true;
      break;
    }
    const int32_t nic = ibuf[2];
    const int32_t* ok = &ibuf[4];
    if (ok[0] <= 1) {
      ++slot1;
      continue;
    }
    const int s = e.sweep - 1;
    auto it = index[s].find(static_cast<int64_t>(e.iy) * 100000 + e.ix);
    if (it == index[s].end()) {
      std::fprintf(stderr, "no task for iter %d sweep %d (%d,%d)\n", e.iter, e.sweep, e.ix, e.iy);
      return 2;
    }
    const TTask t = wt.t.tasks[s][static_cast<size_t>(it->second)];
    ++tasks;
    if (e.iter >= 1 && e.iter <= 3) ++iters_seen[e.iter];
    g_where = "iter " + std::to_string(e.iter) + " sweep " + std::to_string(e.sweep) + " point (" + std::to_string(e.ix) + "," +
              std::to_string(e.iy) + ") rank " + std::to_string(e.rank);
    for (int i = 0; i < 5; ++i) cmpi("entry.KCGRD", t.k[i], ok[i]);
    cmpi("entry.rank", t.rank, e.rank);
    // entry state
    if (!sp.read_f32(*G.get("pt.entry.AC2"), &buf, &err) || !sp.read_f32(*G.get("pt.entry.COMPDA"), &buf2, &err)) {
      fail = true;
      break;
    }
    for (int32_t ic = 0; ic < nic; ++ic) {
      const int32_t k = ok[ic];
      if (k < 1 || k > np) continue;
      std::memcpy(&ac2[static_cast<size_t>(k - 1) * static_cast<size_t>(nb)], &buf[static_cast<size_t>(ic) * static_cast<size_t>(nb)],
                  static_cast<size_t>(nb) * 4);
    }
    const size_t k0 = static_cast<size_t>(t.k[0] - 1);
    for (int32_t c = 0; c < kWNumCols; ++c)
      cols[static_cast<size_t>(c) * static_cast<size_t>(np) + k0] = jdev[c] > 0 ? buf2[static_cast<size_t>(jdev[c] - 1)] : 0.f;
    const bool iter1 = T.icond != 4 && e.iter == 1 && T.nstatc == 0;
    const WParams wp = windcap_iter_params(wt, iter1, 0, true);
    WCaptureHost ch;
    unsigned long long cnt[kWNumCounters] = {};
    if (!ex->wreplay(s, t, iter1, ac2.data(), cols.data(), &ch, cnt, &err)) {
      std::fprintf(stderr, "%s: %s\n", g_where.c_str(), err.c_str());
      return 2;
    }
    for (int i = 0; i < kWNumCounters; ++i) cnt_tot[i] += cnt[i];
    if (!windcap_check_uncovered(cnt, &err)) {
      std::fprintf(stderr, "%s: %s\n", g_where.c_str(), err.c_str());
      ++nonfinite_events;
    }
    const bool is_active = !(t.flags & (kTDry | kTNoUpwind | kTNoBins));
    if (!is_active) {
      // early exits: exit state only
    } else {
      ++active;
    }
    auto rd = [&](const char* name, std::vector<float>* v) -> bool {
      const SpRecord* r = G.get(name);
      if (!r) return false;
      if (!sp.read_f32(*r, v, &err)) {
        fail = true;
        return false;
      }
      return true;
    };
    auto use_all = [](int64_t) { return true; };
    // ---- geometry (SWGEOM, spherical scaling)
    if (rd("pt.psel.RDX", &buf)) cmpf_all("psel.RDX", t.rdx, buf.data(), 2);
    if (rd("pt.psel.RDY", &buf)) cmpf_all("psel.RDY", t.rdy, buf.data(), 2);
    if (const SpRecord* r = G.get("pt.psel.IDCMIN")) {
      sp.read_i32(*r, &ibuf, &err);
      if (is_active) cmpi("psel.IDCMIN", t.idcmin, ibuf[0]);
    }
    if (const SpRecord* r = G.get("pt.psel.IDCMAX")) {
      sp.read_i32(*r, &ibuf, &err);
      if (is_active) cmpi("psel.IDCMAX", t.idcmax, ibuf[0]);
    }
    // ---- WINDP1 (host-frozen table of this iteration's variant)
    const WPoint& w = wt.wpt[k0];
    if (rd("pt.wind.UFRIC", &buf)) {
      const float want_u = wp.iwind >= 1 ? w.ufric[wp.wvar] : 1.e-15f;
      cmpf_all("wind.UFRIC(table)", &want_u, buf.data(), 1);
    }
    if (rd("pt.wind.FPM", &buf)) {
      const float want_f = wp.iwind >= 1 ? w.fpm[wp.wvar] : 1.e-15f;
      cmpf_all("wind.FPM(table)", &want_f, buf.data(), 1);
    }
    if (rd("pt.wind.WIND10", &buf)) cmpf_all("wind.WIND10(table)", &w.wind10[wp.wvar], buf.data(), 1);
    if (rd("pt.wind.THETAW", &buf)) cmpf_all("wind.THETAW(table)", &w.thetaw, buf.data(), 1);
    if (const SpRecord* r = G.get("pt.wind.IDWMIN")) {
      sp.read_i32(*r, &ibuf, &err);
      cmpi("wind.IDWMIN(table)", w.idwmin, ibuf[0]);
    }
    if (const SpRecord* r = G.get("pt.wind.IDWMAX")) {
      sp.read_i32(*r, &ibuf, &err);
      cmpi("wind.IDWMAX(table)", w.idwmax, ibuf[0]);
    }
    if (const SpRecord* r = G.get("pt.wind.ANYWND")) {
      sp.read_i32(*r, &ibuf, &err);
      for (int32_t id = 0; id < mdc; ++id) {
        bool inr;
        {
          const int32_t lo = w.idwmin, hi = w.idwmax;
          if (hi < lo) inr = false;
          else if (hi - lo + 1 >= mdc) inr = true;
          else {
            int32_t d = (id + 1 - lo) % mdc;
            if (d < 0) d += mdc;
            inr = lo + d <= hi;
          }
        }
        cmpi("wind.ANYWND(table)", inr ? 1 : 0, ibuf[static_cast<size_t>(id)] != 0 ? 1 : 0);
      }
    }
    if (is_active) {
      // ---- CAD: SPROSD (+ DSPHER), the directions STRSD reads (sector and its two neighbours)
      auto cad_read = [&](int64_t i) { return bits(ch.cad[static_cast<size_t>(i)]) != kWSnanBits; };
      if (rd("pt.prosd.CAD", &buf)) {
        int64_t nread = 0;
        for (int64_t i = 0; i < nb; ++i) nread += cad_read(i);
        cad_bins += nread;
        cmpf("prosd.CAD(read bins)", ch.cad.data(), buf.data(), nb, cad_read, mdc);
      }
      if (rd("pt.dspher.CADIN", &buf)) {
        ++dspher_tasks;
        cmpf("dspher.CADIN(read bins)", ch.cad_in.data(), buf.data(), nb, cad_read, mdc);
      }
      // ---- SPREDT
      if (rd("pt.pred.AC2", &buf)) {
        ++pred_tasks;
        cmpf_all("pred.AC2", ch.pred_ac2.data(), buf.data(), nb, mdc);
      }
      // ---- SINTGRL columns (JHS ...), JUSTAR
      if (rd("pt.intgrl.COMPDA", &buf)) {
        for (int32_t c = 0; c < kWNumCols; ++c)
          if (col_used(c)) cmpf_all("intgrl.COMPDA(J" + std::to_string(jdev[c]) + ")", &ch.cols_intgrl[static_cast<size_t>(c)], &buf[static_cast<size_t>(jdev[c] - 1)], 1);
      }
      // SINTGRL arm UB2 <= 0 or AB2 <= 0 with ETOT > 0 (swancom1.ftn:5892-5895): the oracle's own witness is
      // UBOT == 0 (only SQRT(UB2) of a positive UB2 is assigned, never 0) or ABRBOT left at its 0.001 initial value
      {
        std::vector<float> e_rec, ab_rec;
        if (T.jubot > 0 && rd("pt.intgrl.COMPDA", &buf) && rd("pt.intgrl.ETOT", &e_rec) && rd("pt.intgrl.ABRBOT", &ab_rec)) {
          const int32_t want_uf = (e_rec[0] > 0.f && (buf[static_cast<size_t>(T.jubot - 1)] == 0.f || ab_rec[0] == 0.001f)) ? 1 : 0;
          const int32_t got_uf = cnt[kTCntIntgrlUnderflow] != 0 ? 1 : 0;
          uf_tasks += want_uf;
          cmpi("intgrl.underflow(branch)", got_uf, want_uf);
        }
      }
      // ---- SOURCE: wind
      if (rd("pt.src.wind.IMATRA", &buf)) {
        if (iter1 && wp.iwind == 2) ++precor_tasks;
        cmpf_all("src.wind.IMATRA", ch.wind_ra.data(), buf.data(), nb, mdc);
        if (rd("pt.src.wind.IMATDA", &buf)) cmpf_all("src.wind.IMATDA", ch.wind_da.data(), buf.data(), nb, mdc);
        if (rd("pt.src.wind.UFRIC", &buf)) cmpf_all("src.wind.UFRIC", &ch.ufric_src, buf.data(), 1);
        if (rd("pt.src.wind.FPM", &buf)) cmpf_all("src.wind.FPM", &ch.fpm_src, buf.data(), 1);
      } else {
        cmpi("src.wind present == IWIND>=1", 0, wp.iwind >= 1 ? 1 : 0);
      }
      // ---- SOURCE: whitecapping + M_WCAP
      if (rd("pt.src.wcap.IMATRA", &buf)) {
        ++wcap_tasks;
        cmpi("src.wcap present == IWCAP>=1", ch.have_src_wcap, 1);
        cmpf_all("src.wcap.IMATRA", ch.wcap_ra.data(), buf.data(), nb, mdc);
        if (rd("pt.src.wcap.IMATDA", &buf)) cmpf_all("src.wcap.IMATDA", ch.wcap_da.data(), buf.data(), nb, mdc);
        wcap_active += ch.wcap_active;
        const SpRecord* rdf = G.get("pt.src.wcap.MWCAPDEF");
        if (rdf && sp.read_i32(*rdf, &ibuf, &err) && rd("pt.src.wcap.MWCAP", &buf)) {
          int32_t ndef = 0;
          if (ibuf[6] == 1 && ibuf[0] == 0) ++q2_tasks;
          for (int i = 0; i < 11; ++i) {
            cmpi("wcap.MWCAPDEF", ch.mwdef[i], ibuf[static_cast<size_t>(i)]);
            if (ibuf[static_cast<size_t>(i)] == 1 && ndef < static_cast<int32_t>(buf.size())) {
              cmpf_all("wcap.MWCAP(defined)", &ch.mw[i], &buf[static_cast<size_t>(ndef)], 1);
              ++ndef;
            }
          }
          cmpi("wcap.MWCAP count", ndef, static_cast<int64_t>(buf.size()));
          // branch witness from the oracle's own values (swancom2.ftn:2453-2457): SWCAP passes its guards iff
          // ETOT > 0 and ETOT2, ETOT4, ACTOT, EDRKTOT > 0 (canonical moment order ACTOT EDRKTOT EKTOT ETOT1 ETOT2 ETOT4 ...)
          std::vector<float> etot_rec;
          int32_t want_active = 0;
          if (rd("pt.intgrl.ETOT", &etot_rec) && etot_rec[0] > 0.f && ibuf[0] == 1 && buf.size() >= 6)
            want_active = (buf[4] > 0.f && buf[5] > 0.f && buf[0] > 0.f && buf[1] > 0.f) ? 1 : 0;
          cmpi("wcap.active(branch)", ch.wcap_active, want_active);
        }
      } else {
        cmpi("src.wcap present == IWCAP>=1", ch.have_src_wcap, 0);
      }
      // ---- SOURCE result: SWMATR (IMATDA, IMATRA, DISSC0/1, GENC0/1, REDC0/1) and WNDPAR ALIMW/GROWW
      if (rd("pt.source.SWMATR", &buf)) {
        auto colp = [&](int32_t j) { return buf.data() + static_cast<size_t>(j - 1) * static_cast<size_t>(nb); };
        cmpf_all("source.IMATDA", ch.src_da.data(), colp(JM[0]), nb, mdc);
        cmpf_all("source.IMATRA", ch.src_ra.data(), colp(JM[1]), nb, mdc);
        std::vector<float> zero(static_cast<size_t>(nb), 0.f);
        for (int ii = 0; ii < kWMDISP; ++ii) {
          cmpf_all("source.DISSC0", zero.data(), colp(JM[6] + ii), nb, mdc);
          cmpf_all(ii == 0 ? "source.DISSC1(1)" : "source.DISSC1(2..8)", ii == 0 ? ch.dis1.data() : zero.data(), colp(JM[7] + ii), nb, mdc);
        }
        cmpf_all("source.GENC0", ch.gen0.data(), colp(JM[8]), nb, mdc);
        cmpf_all("source.GENC1", ch.gen1.data(), colp(JM[9]), nb, mdc);
        for (int ii = 0; ii < kWMREDS; ++ii) {
          cmpf_all("source.REDC0", zero.data(), colp(JM[10] + ii), nb, mdc);
          cmpf_all("source.REDC1", zero.data(), colp(JM[11] + ii), nb, mdc);
        }
      }
      if (wp.iwind == 2) {
        if (rd("pt.source.ALIMW", &buf)) cmpf_all("source.ALIMW", ch.alimw.data(), buf.data(), nb, mdc);
        if (const SpRecord* r = G.get("pt.source.GROWW")) {
          sp.read_i32(*r, &ibuf, &err);
          for (int32_t i = 0; i < nb; ++i) cmpi("source.GROWW", ch.groww[static_cast<size_t>(i)] != 0.f ? 1 : 0, ibuf[static_cast<size_t>(i)] != 0 ? 1 : 0);
        }
      }
      // ---- ACTION (+ TRAC0/TRAC1), SOLPRE
      if (rd("pt.action.SWMATR", &buf)) {
        auto colp = [&](int32_t j) { return buf.data() + static_cast<size_t>(j - 1) * static_cast<size_t>(nb); };
        std::vector<float> zero(static_cast<size_t>(nb), 0.f);
        cmpf_all("action.IMATDA", ch.act_da.data(), colp(JM[0]), nb, mdc);
        cmpf_all("action.IMATRA", ch.act_ra.data(), colp(JM[1]), nb, mdc);
        cmpf_all("action.IMATLA", ch.act_la.data(), colp(JM[2]), nb, mdc);
        cmpf_all("action.IMATUA", ch.act_ua.data(), colp(JM[3]), nb, mdc);
        cmpf_all("action.IMAT5L/6U", zero.data(), colp(JM[4]), nb, mdc);
        cmpf_all("action.IMAT5L/6U", zero.data(), colp(JM[5]), nb, mdc);
        cmpf_all("action.TRAC0(1)", ch.tr01.data(), colp(JM[12]), nb, mdc);
        cmpf_all("action.TRAC0(2)", ch.tr02.data(), colp(JM[12] + 1), nb, mdc);
        cmpf_all("action.TRAC0(3)", zero.data(), colp(JM[12] + 2), nb, mdc);
        cmpf_all("action.TRAC1(1)", ch.tr11.data(), colp(JM[13]), nb, mdc);
        cmpf_all("action.TRAC1(2)", ch.tr12.data(), colp(JM[13] + 1), nb, mdc);
        cmpf_all("action.TRAC1(3)", zero.data(), colp(JM[13] + 2), nb, mdc);
        cmpf_all("action.LEAKC1", zero.data(), colp(JM[14]), nb, mdc);
      }
      if (rd("pt.solpre.SWMATR", &buf)) {
        auto colp = [&](int32_t j) { return buf.data() + static_cast<size_t>(j - 1) * static_cast<size_t>(nb); };
        cmpf_all("solpre.IMATDA", ch.spre_da.data(), colp(JM[0]), nb, mdc);
        cmpf_all("solpre.IMATRA", ch.spre_ra.data(), colp(JM[1]), nb, mdc);
        cmpf_all("solpre.IMATLA", ch.spre_la.data(), colp(JM[2]), nb, mdc);
        cmpf_all("solpre.IMATUA", ch.spre_ua.data(), colp(JM[3]), nb, mdc);
      }
      if (rd("pt.solve.AC2", &buf)) cmpf_all("solve.AC2", ch.solve_ac2.data(), buf.data(), nb, mdc);
      if (rd("pt.rescale.AC2", &buf)) cmpf_all("rescale.AC2", ch.resc_ac2.data(), buf.data(), nb, mdc);
      if (wp.ladds && rd("pt.adddis.COMPDA", &buf)) {
        ++adddis_tasks;
        for (int32_t c = 0; c < kWNumCols; ++c)
          if (col_used(c)) cmpf_all("adddis.COMPDA(J" + std::to_string(jdev[c]) + ")", &ch.cols_adddis[static_cast<size_t>(c)], &buf[static_cast<size_t>(jdev[c] - 1)], 1);
      }
      if (rd("pt.limiter.AC2", &buf)) cmpf_all("limiter.AC2 (PHILIM off)", ch.resc_ac2.data(), buf.data(), nb, mdc);
    }
    // ---- exit (every task class)
    if (rd("pt.exit.AC2", &buf)) cmpf_all("exit.AC2", &ac2[k0 * static_cast<size_t>(nb)], buf.data(), nb, mdc);
    if (rd("pt.exit.COMPDA", &buf)) {
      for (int32_t c = 0; c < kWNumCols; ++c)
        if (col_used(c)) cmpf_all("exit.COMPDA(J" + std::to_string(jdev[c]) + ")", &cols[static_cast<size_t>(c) * static_cast<size_t>(np) + k0], &buf[static_cast<size_t>(jdev[c] - 1)], 1);
    }
    (void)mcm;
    (void)use_all;
  }
  if (fail) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  int64_t total_n = 0, total_d = 0, total_nan = 0;
  for (auto& kv : g_cmp) {
    total_n += kv.second.n;
    total_d += kv.second.diffs;
    total_nan += kv.second.nan_got;
  }
  std::printf("wc_points %s backend=%s mutant=%d canary=%d frozen_p=%d: groups %lld (slot1 %lld) tasks %lld active %lld (iter1/2/3 %lld/%lld/%lld) "
              "pred %lld precor %lld wcap %lld (active %lld, q2 %lld) dspher %lld adddis %lld cad_bins %lld intgrl_underflow %lld\n",
              argv[1], backend.c_str(), mutant, canary, live_p ? 0 : 1, (long long)groups, (long long)slot1, (long long)tasks, (long long)active,
              (long long)iters_seen[1], (long long)iters_seen[2], (long long)iters_seen[3], (long long)pred_tasks, (long long)precor_tasks,
              (long long)wcap_tasks, (long long)wcap_active, (long long)q2_tasks, (long long)dspher_tasks, (long long)adddis_tasks, (long long)cad_bins,
              (long long)uf_tasks);
  for (auto& kv : g_cmp)
    if (kv.second.diffs || kv.second.nan_got)
      std::printf("  DIFF %-28s %lld/%lld nan %lld  first: %s\n", kv.first.c_str(), (long long)kv.second.diffs, (long long)kv.second.n,
                  (long long)kv.second.nan_got, kv.second.first.c_str());
  std::printf("  compared %lld values, %lld bit diffs, %lld NaN; uncovered-arm tasks %lld\n", (long long)total_n, (long long)total_d,
              (long long)total_nan, (long long)nonfinite_events);
  std::printf("  counters:");
  for (int i = 0; i < kWNumCounters; ++i)
    if (cnt_tot[i]) std::printf(" %s=%llu", windcap_counter_name(i), cnt_tot[i]);
  std::printf("\n");
  if (!json.empty()) {
    FILE* f = std::fopen(json.c_str(), "w");
    if (f) {
      std::fprintf(f, "{\"tool\":\"wc_points\",\"capsule\":\"%s\",\"backend\":\"%s\",\"mutant\":%d,\"canary\":%d,\"frozen_p\":%d,", argv[1], backend.c_str(),
                   mutant, canary, live_p ? 0 : 1);
      std::fprintf(f, "\"groups\":%lld,\"tasks\":%lld,\"active\":%lld,\"iter\":[%lld,%lld,%lld],\"pred\":%lld,\"precor\":%lld,\"wcap\":%lld,\"wcap_active\":%lld,"
                      "\"q2\":%lld,\"dspher\":%lld,\"adddis\":%lld,\"cad_bins\":%lld,\"intgrl_underflow\":%lld,\"compared\":%lld,\"diffs\":%lld,\"nan\":%lld,\"uncovered\":%lld,\"keys\":{",
                   (long long)groups, (long long)tasks, (long long)active, (long long)iters_seen[1], (long long)iters_seen[2], (long long)iters_seen[3],
                   (long long)pred_tasks, (long long)precor_tasks, (long long)wcap_tasks, (long long)wcap_active, (long long)q2_tasks, (long long)dspher_tasks,
                   (long long)adddis_tasks, (long long)cad_bins, (long long)uf_tasks, (long long)total_n, (long long)total_d, (long long)total_nan, (long long)nonfinite_events);
      bool firstk = true;
      for (auto& kv : g_cmp) {
        std::fprintf(f, "%s\"%s\":[%lld,%lld]", firstk ? "" : ",", kv.first.c_str(), (long long)kv.second.n, (long long)kv.second.diffs);
        firstk = false;
      }
      std::fprintf(f, "},\"counters\":{");
      for (int i = 0; i < kWNumCounters; ++i) std::fprintf(f, "%s\"%s\":%llu", i ? "," : "", windcap_counter_name(i), cnt_tot[i]);
      std::fprintf(f, "}}\n");
      std::fclose(f);
    }
  }
  return (total_d == 0 && total_nan == 0 && nonfinite_events == 0 && tasks > 0) ? 0 : 1;
}
