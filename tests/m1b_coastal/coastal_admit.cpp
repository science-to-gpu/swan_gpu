// Fail-closed admission suite of lane m1b-coastal-core:
//   coastal_admit <capsule.swgc> [<capsule2.swgc> ...] [--json file]
// For every capsule: the baseline input must be admitted by coastal_admissible() and its tables built; then
// one mutation of the admitted input at a time must be refused with its own reason (substring match):
// options without a fixture (IBOT/ISURF/IQUAD values, wind, whitecapping, triads, nonstationary, IFRSRF,
// IDISRF, VARFR, PSURF(2), PTRIAD(3), MSC < 4), the oracle quirk Q1 (QB read with ISURF = 0, by an output
// request or by the action limiter), the transport slice itself (no coastal term), ADDDIS column aliasing,
// a non-finite COMPDA(:,JQB), and the per-task table arms (SWSNL2 PERCIR full-circle sector, RANGE4 bounds).
// Mutations that do not apply to a capsule (e.g. ISURF arms on a deck with ISURF = 0) are reported as n/a.
// Release isolation (Block-1 r1, ADR-0006 §4): this tool links the release objects only (swgcore, no
// swg_coastal_val), so a gate-mutant executor request must fail closed (weak factory unresolved) and a release
// executor must refuse a CParams/TParams mutant at create, sweep and replay entry (the arms are compiled out).
// Exit 0 = every applicable mutation refused with the expected reason and every baseline admitted,
// 1 = a check failed, 2 = setup.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "point/coastal_case.h"
#include "point/coastal_exec.h"

namespace {

std::string esc(const std::string& s) {
  std::string q;
  for (char ch : s) {
    if (ch == '"' || ch == '\\') q += '\\';
    q += ch == '\n' ? ' ' : ch;
  }
  return q;
}

struct Result {
  std::string capsule, name, want, why;
  bool applicable, ok;
};

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> caps;
  std::string json;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
    else if (argv[i][0] == '-') return 2;
    else caps.push_back(argv[i]);
  }
  if (caps.empty()) {
    std::fprintf(stderr, "usage: coastal_admit <capsule.swgc> [...] [--json file]\n");
    return 2;
  }
  std::vector<Result> res;
  int failed = 0;
  for (const std::string& path : caps) {
    std::string err;
    swg::Capsule cap;
    if (!cap.load(path.c_str(), &err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 2;
    }
    swg::CapsuleSource src(cap);
    swg::CInput base;
    if (!swg::load_cinput(src, &base, &err)) {
      std::fprintf(stderr, "%s: %s\n", path.c_str(), err.c_str());
      return 2;
    }
    const swg::TInput& bt = base.t;
    std::vector<float> compda(bt.compda, bt.compda + static_cast<size_t>(bt.mcgrd) * static_cast<size_t>(bt.mcmvar));

    auto add = [&](const std::string& name, bool applicable, bool ok, const std::string& want, const std::string& why) {
      res.push_back({path, name, want, why, applicable, ok});
      if (applicable && !ok) ++failed;
      std::printf("%-28s %-4s %s%s\n", name.c_str(), !applicable ? "n/a" : ok ? "ok" : "FAIL", why.c_str(),
                  applicable && !ok ? ("   (wanted: " + want + ")").c_str() : "");
    };
    // admission refusals: mutate a copy, expect coastal_admissible == false with `want` in the reason
    auto refuse = [&](const std::string& name, bool applicable, const std::string& want, const std::function<void(swg::CInput&)>& mut) {
      if (!applicable) return add(name, false, true, want, "not applicable to this deck");
      swg::CInput m = base;
      m.t.compda = compda.data();
      mut(m);
      std::string why;
      const bool admitted = swg::coastal_admissible(m, &why);
      add(name, true, !admitted && why.find(want) != std::string::npos, want, admitted ? "ADMITTED" : why);
    };

    std::printf("== %s (IBOT %d ISURF %d IQUAD %d LADDS %d)\n", path.c_str(), bt.ibot, bt.isurf, bt.iquad, bt.ladds);
    {
      std::string why;
      const bool admitted = swg::coastal_admissible(base, &why);
      swg::TTables tab;
      swg::CTables ct;
      std::string terr;
      const bool built = admitted && swg::build_tables(bt, swg::TBuildOptions{}, &tab, &terr) && swg::build_coastal_tables(base, tab, &ct, &terr);
      add("baseline", true, admitted && built, "admitted + tables", admitted ? (built ? "admitted, tables built" : terr) : why);
    }
    {
      const std::string want = "compiled out";
      for (const char* be : {"cpu", "cuda"}) {
        std::string e1;
        const bool refused = !swg::make_cexec(be, true, &e1) && e1.find(want) != std::string::npos;
        add(std::string("release-no-mutant-factory-") + be, true, refused, want, refused ? e1 : "MUTANT EXECUTOR LINKED: " + e1);
      }
      swg::TTables tab;
      swg::CTables ct;
      std::string terr;
      const bool built = swg::build_tables(bt, swg::TBuildOptions{}, &tab, &terr) && swg::build_coastal_tables(base, tab, &ct, &terr);
      for (int32_t mu = swg::kCMutSbotCoef; mu <= swg::kCMutNoLimiter + 1; ++mu) {
        // kCMutNoLimiter + 1 stands for the transport arm (TParams::mutant = kMutBsbtCoef)
        const bool tparm = mu > swg::kCMutNoLimiter;
        std::string e2;
        bool refused = false;
        if (built) {
          swg::CTables c2 = ct;
          swg::TTables t2 = tab;
          if (tparm) t2.params.mutant = swg::kMutBsbtCoef;
          else c2.cp.mutant = mu;
          std::unique_ptr<swg::CExec> ex = swg::make_cexec("cpu", false, &e2);
          swg::TExecSpec spec;
          spec.ncase = 1;
          spec.tab = &t2;
          spec.spcsig = bt.spcsig;
          spec.budget_bytes = swg::coastal_budget_bytes(1, bt.mcgrd, bt.mdc, bt.msc, c2.cp.nx, c2.ws_reals, t2.max_width);
          refused = ex && !ex->create_coastal(spec, c2, &e2) && e2.find(want) != std::string::npos;
        }
        add("release-exec-refuses-mutant-" + std::to_string(mu), true, refused, want, built ? (refused ? e2 : "ACCEPTED: " + e2) : terr);
      }
    }
    const bool surf = bt.isurf == 1, quad = bt.iquad == 2, bot = bt.ibot == 1;
    refuse("ibot=2", true, "IBOT /= 0, 1", [](swg::CInput& m) { m.t.ibot = 2; });
    refuse("isurf=2", true, "ISURF /= 0, 1", [](swg::CInput& m) { m.t.isurf = 2; });
    refuse("iquad=1", true, "IQUAD /= 0, 2", [](swg::CInput& m) { m.t.iquad = 1; });
    refuse("iquad=3", true, "IQUAD /= 0, 2", [](swg::CInput& m) { m.t.iquad = 3; });
    refuse("no-coastal-term", true, "no coastal source term", [](swg::CInput& m) { m.t.ibot = m.t.isurf = m.t.iquad = 0; });
    refuse("wind", true, "wind, whitecapping or triads", [](swg::CInput& m) { m.t.iwind = 3; });
    refuse("whitecapping", true, "wind, whitecapping or triads", [](swg::CInput& m) { m.t.iwcap = 7; });
    refuse("triads", true, "wind, whitecapping or triads", [](swg::CInput& m) { m.t.itriad = 2; });
    refuse("nonstationary", true, "nonstationary", [](swg::CInput& m) { m.t.nstatc = 1; });
    refuse("ifrsrf=1", surf, "IFRSRF /= 0", [](swg::CInput& m) { m.ifrsrf = 1; });
    refuse("ifrsrf-unexported", surf, "IFRSRF /= 0", [](swg::CInput& m) { m.ifrsrf = -1; });
    refuse("idisrf=1", surf, "IDISRF /= 0", [](swg::CInput& m) { m.idisrf = 1; });
    refuse("idisrf-unexported", surf, "IDISRF /= 0", [](swg::CInput& m) { m.idisrf = -1; });
    refuse("psurf2=0", surf, "PSURF(2) <= 0", [](swg::CInput& m) { m.psurf[1] = 0.f; });
    refuse("psurf2=nan", surf, "PSURF(2) <= 0", [](swg::CInput& m) { m.psurf[1] = std::numeric_limits<float>::quiet_NaN(); });
    refuse("varfr=1", bot, "VARFR", [](swg::CInput& m) { m.varfr = 1; });
    refuse("varfr-unexported", bot, "VARFR", [](swg::CInput& m) { m.varfr = -1; });
    refuse("ptriad3=0", quad, "PTRIAD(3) <= 0", [](swg::CInput& m) { m.ptriad[2] = 0.f; });
    refuse("msc<4", quad, "MSC < 4", [](swg::CInput& m) { m.t.msc = 3; });
    // Q1 (FINDINGS S10/S15): FRABRE with ISURF = 0 reads an unassigned KTETA -> QB undefined
    refuse("q1-out-qb", true, "oracle quirk Q1", [](swg::CInput& m) { m.t.isurf = 0; if (m.t.ibot == 0 && m.t.iquad == 0) m.t.ibot = 1; m.t.out_qb = 1; });
    refuse("q1-out-unreported", true, "oracle quirk Q1", [](swg::CInput& m) { m.t.isurf = 0; if (m.t.ibot == 0 && m.t.iquad == 0) m.t.ibot = 1; m.t.out_qb = -1; });
    refuse("q1-limiter", true, "oracle quirk Q1", [](swg::CInput& m) { m.t.isurf = 0; if (m.t.ibot == 0 && m.t.iquad == 0) m.t.ibot = 1; m.t.out_qb = 0; m.t.pnums[19] = 0.1f; });
    refuse("adddis-alias-jhs", bt.ladds != 0, "ADDDIS column aliases", [](swg::CInput& m) { m.jstmt[swg::kCStDsxb] = m.t.jhs; });
    refuse("adddis-not-cleared", bt.ladds != 0, "not cleared per iteration", [](swg::CInput& m) { m.t.zero_cols.clear(); });
    refuse("jqb-nonfinite", surf, "non-finite COMPDA(:,JQB)", [&](swg::CInput& m) {
      compda[static_cast<size_t>(m.t.jqb - 1) * static_cast<size_t>(m.t.mcgrd) + static_cast<size_t>(m.t.mcgrd / 2)] = std::numeric_limits<float>::infinity();
    });
    compda.assign(bt.compda, bt.compda + compda.size());

    // per-task table arms: the admitted input, a sector state changed after the transport tables are built
    auto table_refuse = [&](const std::string& name, bool applicable, const std::string& want, const std::function<bool(swg::TTables&)>& mut) {
      if (!applicable) return add(name, false, true, want, "not applicable to this deck");
      swg::TTables tab;
      swg::CTables ct;
      std::string terr;
      if (!swg::build_tables(bt, swg::TBuildOptions{}, &tab, &terr)) return add(name, true, false, want, "transport tables: " + terr);
      if (!mut(tab)) return add(name, true, false, want, "no wet sector task to mutate");
      const bool built = swg::build_coastal_tables(base, tab, &ct, &terr);
      add(name, true, !built && terr.find(want) != std::string::npos, want, built ? "BUILT" : terr);
    };
    auto first_task = [&](swg::TTables& tab) -> swg::TTaskState* {
      for (int s = 0; s < 4; ++s)
        for (swg::TTaskState& st : tab.level_state[s])
          if (!(st.flags & (swg::kTDry | swg::kTNoUpwind | swg::kTNoBins))) return &st;
      return nullptr;
    };
    table_refuse("snl2-percir", quad, "PERCIR", [&](swg::TTables& tab) {
      swg::TTaskState* st = first_task(tab);
      if (!st) return false;
      st->idcmin = 1;
      st->idcmax = bt.mdc;
      return true;
    });
    table_refuse("sector-wider-than-mdc", quad, "wider than MDC", [&](swg::TTables& tab) {
      swg::TTaskState* st = first_task(tab);
      if (!st) return false;
      st->idcmin = 1 - bt.mdc;
      st->idcmax = bt.mdc;
      return true;
    });
  }
  int applicable = 0;
  for (const Result& r : res) applicable += r.applicable ? 1 : 0;
  std::printf("coastal_admit: %d applicable checks, %d failed, %zu n/a\n", applicable, failed, res.size() - static_cast<size_t>(applicable));
  if (!json.empty()) {
    FILE* f = std::fopen(json.c_str(), "w");
    if (!f) return 2;
    std::fprintf(f, "{\"tool\":\"coastal_admit\",\"applicable\":%d,\"failed\":%d,\"checks\":[", applicable, failed);
    for (size_t i = 0; i < res.size(); ++i)
      std::fprintf(f, "%s{\"capsule\":\"%s\",\"name\":\"%s\",\"applicable\":%s,\"ok\":%s,\"want\":\"%s\",\"why\":\"%s\"}", i ? "," : "",
                   esc(res[i].capsule).c_str(), esc(res[i].name).c_str(), res[i].applicable ? "true" : "false", res[i].ok ? "true" : "false",
                   esc(res[i].want).c_str(), esc(res[i].why).c_str());
    std::fprintf(f, "]}\n");
    std::fclose(f);
  }
  return failed == 0 && applicable > 0 ? 0 : 1;
}
