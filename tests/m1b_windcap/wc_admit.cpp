// Release-negative admission test of lane m1b-wind-cap-sph: the three fixture decks are admitted as recorded, and every
// option / combination without a fixture is refused by windcap_admissible (the slice never computes it; the caller
// keeps the serial Fortran path). Each probe flips exactly one input of an admitted deck.
// Usage: wc_admit <wind_cap.swgc> <wcap_calm.swgc> <spherical.swgc> [--json f]
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "point/windcap_case.h"

using namespace swg;

namespace {

struct Probe {
  const char* name;
  int deck;                                  // 0 wind_cap, 1 calm, 2 spherical
  std::function<void(WInput&)> flip;         // nullptr: the deck as recorded must be admitted
  const char* expect;                        // substring of the refusal reason
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: wc_admit <wind_cap.swgc> <wcap_calm.swgc> <spherical.swgc> [--json f]\n");
    return 2;
  }
  std::string json = argc > 5 && !std::strcmp(argv[4], "--json") ? argv[5] : "";
  Capsule caps[3];
  WInput base[3];
  for (int d = 0; d < 3; ++d) {
    std::string err;
    if (!caps[d].load(argv[1 + d], &err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 2;
    }
    CapsuleSource src(caps[d]);
    if (!load_winput(src, &base[d], &err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 2;
    }
    base[d].have_cdcap = true;
    base[d].cdcap = 99999.f;
    if (d == 2) {
      base[d].have_yoffs = true;
      base[d].yoffs = 28.f;
    }
  }
  const std::vector<Probe> probes = {
      {"wind_cap as recorded", 0, nullptr, ""},
      {"wcap_calm as recorded", 1, nullptr, ""},
      {"spherical as recorded", 2, nullptr, ""},
      {"IDRAG=2", 0, [](WInput& w) { w.idrag = 2; }, "IDRAG"},
      {"IWIND=4 (Janssen)", 0, [](WInput& w) { w.iwind = 4; }, "IWIND"},
      {"IWCAP=1 (Komen)", 0, [](WInput& w) { w.iwcap = 1; }, "IWCAP"},
      {"IWIND=5 without IWCAP", 0, [](WInput& w) { w.iwcap = 0; }, "IWIND = 5 without IWCAP"},
      {"CDCAP not exported", 0, [](WInput& w) { w.have_cdcap = false; }, "CDCAP"},
      {"SWIND0 PWIND(31)>1e-20", 0, [](WInput& w) { w.pwind[30] = 1.e-3f; }, "SWIND0"},
      {"IWCCUR=1", 0, [](WInput& w) { w.iwccur = 1; }, "IWCCUR"},
      {"uniform wind VARWI=F", 0, [](WInput& w) { w.varwi = 0; }, "uniform wind"},
      {"ALPC/=0", 0, [](WInput& w) { w.alpc = 0.5f; }, "ALPC"},
      {"ice IICE=1", 0, [](WInput& w) { w.iice = 1; }, "ice"},
      {"nonstationary", 0, [](WInput& w) { w.t.nstatc = 1; }, "nonstationary"},
      {"spherical + wind", 0, [](WInput& w) { w.kspher = 1; w.have_yoffs = true; w.yoffs = 28.f; w.rearth = 6.4e6f; }, "spherical grid with wind"},
      {"LADDS without wind", 2, [](WInput& w) { w.ladds = 1; }, "LADDS"},
      {"spherical without YOFFS", 2, [](WInput& w) { w.have_yoffs = false; }, "YOFFS"},
      {"spherical IREFR=0", 2, [](WInput& w) { w.t.irefr = 0; }, "IREFR"},
      {"ADDDIS target = JUSTAR column", 0, [](WInput& w) { w.jtgt[kWTgtLEAK] = w.jtgt[kWTgtUSTAR]; }, "JUSTAR aliases"},
      {"ADDDIS target = JHS column", 0, [](WInput& w) { w.jtgt[kWTgtDSXW] = w.t.jhs; }, "aliases a column the solve reads"},
  };
  int bad = 0;
  std::string rows;
  for (const Probe& p : probes) {
    WInput w = base[p.deck];
    if (p.flip) p.flip(w);
    std::string why;
    const bool adm = windcap_admissible(w, &why);
    const bool ok = p.flip ? (!adm && why.find(p.expect) != std::string::npos) : adm;
    bad += !ok;
    std::printf("  %-44s %-8s %s %s\n", p.name, adm ? "admitted" : "refused", ok ? "ok" : "WRONG", why.c_str());
    std::string r = why;
    for (char& c : r)
      if (c == '"' || c == '\\') c = '\'';
    rows += std::string(rows.empty() ? "" : ",") + "{\"probe\":\"" + p.name + "\",\"admitted\":" + (adm ? "true" : "false") + ",\"ok\":" +
            (ok ? "true" : "false") + ",\"why\":\"" + r + "\"}";
  }
  std::printf("wc_admit: %zu probes, %d wrong\n", probes.size(), bad);
  if (!json.empty())
    if (FILE* f = std::fopen(json.c_str(), "w")) {
      std::fprintf(f, "{\"tool\":\"wc_admit\",\"probes\":%zu,\"wrong\":%d,\"rows\":[%s]}\n", probes.size(), bad, rows.c_str());
      std::fclose(f);
    }
  return bad == 0 ? 0 : 1;
}
