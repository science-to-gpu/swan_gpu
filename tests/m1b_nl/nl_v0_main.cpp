// V0 of lane m1b-nl-triad: NL source stages (SINTGRL moments, Ursell/biphase, SWLTA | SWDCTA, SWSNL2) of every
// recorded task of an SWG_SP_SRCPHASE=1 savepoint file, run through the ADR-0006 executors and compared bit for
// bit with the oracle records. Usage:
//   nl_v0 <capsule.swgc> <sp.swgsp> [--backend cpu|cuda] [--order serial|levels|shuffled|topo|<cuda executor>]
//         [--cases B] [--rot R] [--seed S] [--max-tasks N] [--mutant K] [--json file]
// Exit 0 = bitwise equal, 1 = mismatch, 2 = usage/setup error.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "core/policy.h"
#include "point/nl_v0.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: nl_v0 <capsule> <savepoints> [options]\n");
    return 2;
  }
  std::string backend = "cpu", order = "levels", json, dump;
  int cases = 1, rot = 0, maxt = 0, mutant = 0;
  unsigned seed = 1;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--backend") backend = next();
    else if (a == "--order") order = next();
    else if (a == "--cases") cases = std::atoi(next());
    else if (a == "--rot") rot = std::atoi(next());
    else if (a == "--seed") seed = static_cast<unsigned>(std::atol(next()));
    else if (a == "--max-tasks") maxt = std::atoi(next());
    else if (a == "--mutant") mutant = std::atoi(next());
    else if (a == "--json") json = next();
    else if (a == "--dump") dump = next();
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  std::string err;
  swg::NlV0Data d;
  if (!swg::nl_v0_load(argv[1], argv[2], maxt, mutant, &d, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  swg::NlV0Result r;
  r.want_dump = !dump.empty();
  double secs = 0;
  bool ok;
  if (backend == "cpu") ok = swg::nl_v0_run_cpu(d, order, cases, rot, seed, &r, &err);
  else ok = swg::nl_v0_run_cuda(d, order, cases, rot, &r, &secs, &err);
  if (!ok) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  if (!dump.empty()) {
    std::FILE* f = std::fopen(dump.c_str(), "wb");
    if (!f || std::fwrite(r.dump.data(), sizeof(float), r.dump.size(), f) != r.dump.size()) return 2;
    std::fclose(f);
  }
  // inputs: binds the result to its fixture (gate_summary.py checks the case paths and the savepoint size, r1 L0149)
  auto fsize = [](const char* p) -> long long {
    std::FILE* f = std::fopen(p, "rb");
    if (!f) return -1;
    std::fseek(f, 0, SEEK_END);
    const long long n = std::ftell(f);
    std::fclose(f);
    return n;
  };
  auto jstr = [](const std::string& x) {  // paths come from the gate (no quotes/backslashes/control bytes expected)
    std::string o;
    for (char c : x) o += (c == '"' || c == '\\' || static_cast<unsigned char>(c) < 0x20) ? '?' : c;
    return o;
  };
  const std::string j = "{\"ok\":true,\"profile\":\"" + std::string(swg::ActiveFpProfile::name()) + "\",\"backend\":\"" + backend + "\",\"order\":\"" + order + "\",\"rot\":" + std::to_string(rot) +
                        ",\"mutant\":" + std::to_string(mutant) + ",\"max_tasks\":" + std::to_string(maxt) +
                        ",\"inputs\":{\"capsule\":\"" + jstr(argv[1]) + "\",\"capsule_bytes\":" + std::to_string(fsize(argv[1])) + ",\"sp\":\"" + jstr(argv[2]) +
                        "\",\"sp_bytes\":" + std::to_string(fsize(argv[2])) + "},\"seconds\":" + std::to_string(secs) + ",\"v0\":" + swg::nl_v0_json(d, r) + "}";
  std::printf("%s\n", j.c_str());
  if (!json.empty()) {
    std::FILE* f = std::fopen(json.c_str(), "w");
    if (!f) return 2;
    std::fprintf(f, "%s\n", j.c_str());
    std::fclose(f);
  }
  return r.mismatches() == 0 ? 0 : 1;
}
