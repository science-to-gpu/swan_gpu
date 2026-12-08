// V2 of lane m1a-transport: lockstep of a captured solve against the instrumented oracle's state
// after every sweep (see src/point/tlockstep.h).
// Usage: m1a_lockstep <capsule.swgc> <sp.swgsp> [--solve N] [--backend cpu|cuda]
//          [--order levels|serial|shuffled|topo] [--seed S] [--resync]
//          [--mutant K] [--mutant-early-task] [--mutant-drop-edge] [--json file]
// Exit 0 = bitwise equal, 1 = divergence, 2 = usage/setup error.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "point/tlockstep.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: m1a_lockstep <capsule> <savepoints> [options]\n");
    return 2;
  }
  swg::LockstepOptions opt;
  swg::TBuildOptions bopt;
  std::string json;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--solve") opt.isolve = std::atoi(next());
    else if (a == "--backend") opt.backend = next();
    else if (a == "--executor") opt.executor = next();
    else if (a == "--mapping") opt.mapping = next();
    else if (a == "--device") opt.device_ordinal = std::atoi(next());
    else if (a == "--max-slots") opt.max_slots = std::atoi(next());
    else if (a == "--order") {
      const std::string o = next();
      if (o == "levels") opt.solve.order = swg::kOrderLevels;
      else if (o == "serial") opt.solve.order = swg::kOrderSerial;
      else if (o == "shuffled") opt.solve.order = swg::kOrderShuffled;
      else if (o == "topo") opt.solve.order = swg::kOrderTopo;
      else {
        std::fprintf(stderr, "unknown order %s\n", o.c_str());
        return 2;
      }
    } else if (a == "--seed") opt.solve.seed = static_cast<uint32_t>(std::atol(next()));
    else if (a == "--resync") opt.resync = true;
    else if (a == "--mutant") opt.solve.kernel_mutant = std::atoi(next());
    else if (a == "--mutant-early-task") bopt.mutant_early_task = bopt.allow_unproven = true;
    else if (a == "--mutant-drop-edge") bopt.mutant_drop_edge = bopt.allow_unproven = true;
    else if (a == "--mutant-dep2") bopt.mutant_sprosd_dep2 = true;
    else if (a == "--layout") {
      opt.layout = next();
      opt.layout_freq = (opt.layout == "freq");
    }
    else if (a == "--json") json = next();
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  std::string err;
  swg::Capsule cap;
  if (!cap.load(argv[1], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  swg::CapsuleSource src(cap);
  swg::TInput in;
  swg::TTables tab;
  std::string why;
  if (!swg::load_tinput(src, &in, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  if (!swg::transport_admissible(in, &why)) {
    std::fprintf(stderr, "not admissible: %s\n", why.c_str());
    return 2;
  }
  if (!swg::build_tables(in, bopt, &tab, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  swg::SpFile sp;
  if (!sp.open(argv[2], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  swg::LockstepReport rep;
  if (!swg::lockstep(in, tab, sp, opt, &rep, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  auto esc = [](const std::string& s) {
    std::string q;
    for (char ch : s) {
      if (ch == '"' || ch == '\\') q += '\\';
      q += ch;
    }
    return q;
  };
  const std::string j = "{\"backend\":\"" + opt.backend + "\",\"layout\":\"" + (opt.layout_freq ? "freq" : "dir") + "\",\"order\":" + std::to_string(opt.solve.order) + ",\"resync\":" +
                        (opt.resync ? "true" : "false") + ",\"proof\":{\"edges\":" + std::to_string(tab.proof_edges) + ",\"violations\":" +
                        std::to_string(tab.proof_violations) + ",\"raw\":" + std::to_string(tab.n_raw) + ",\"war\":" + std::to_string(tab.n_war) +
                        ",\"waw\":" + std::to_string(tab.n_waw) + ",\"first\":\"" + esc(tab.proof_first) + "\"},\"mutant_note\":\"" +
                        esc(tab.mutant_note) + "\",\"levels\":" + std::to_string(tab.max_levels) + ",\"max_width\":" + std::to_string(tab.max_width) +
                        ",\"lockstep\":" + swg::lockstep_json(rep) + "}";
  std::printf("%s\n", j.c_str());
  if (!json.empty()) {
    std::FILE* f = std::fopen(json.c_str(), "w");
    if (!f) return 2;
    std::fprintf(f, "%s\n", j.c_str());
    std::fclose(f);
  }
  return rep.mismatches() == 0 ? 0 : 1;
}
