// V0/V1 of lane m1a-transport: every routine of the transport point kernel against the oracle's
// point-phase savepoints, bit for bit, on the cpu lane, with branch witnesses.
// Usage: m1a_points <capsule.swgc> <sp.swgsp> [--solve N] [--mutant M] [--mutant-dep2] [--json out.json]
#include <cstdio>
#include <memory>
#include <cstdlib>
#include <cstring>
#include <string>

#include "point/treplay.h"
#include "point/tlockstep.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: m1a_points <capsule> <savepoints> [--solve N] [--backend cpu|cuda] [--mutant M] [--mutant-dep2] [--guard-only] [--json file]\n");
    return 2;
  }
  swg::PointReplayOptions opt;
  swg::TBuildOptions bopt;
  std::string json, backend, layout = "dir";
  int32_t device = 0;
  for (int i = 3; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--solve") && i + 1 < argc) opt.isolve = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--mutant") && i + 1 < argc) opt.mutant = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--mutant-dep2")) bopt.mutant_sprosd_dep2 = true;
    else if (!std::strcmp(argv[i], "--guard-only")) opt.guard_only = true;
    else if (!std::strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
    else if (!std::strcmp(argv[i], "--backend") && i + 1 < argc) backend = argv[++i];
    else if (!std::strcmp(argv[i], "--layout") && i + 1 < argc) layout = argv[++i];
    else if (!std::strcmp(argv[i], "--device") && i + 1 < argc) device = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--select") && i + 1 < argc) {
      // the selection the fixture was recorded with: every,offset,iter_lo:iter_hi (default 53,7,1:2 = tests/m1a/mkfixtures.sh);
      // "none": the group census is not checked (files recorded with SWG_SP_POINTS)
      const char* v = argv[++i];
      if (!std::strcmp(v, "none")) opt.every = 0;
      else if (std::sscanf(v, "%d,%d,%d:%d", &opt.every, &opt.every_offset, &opt.pt_iter_lo, &opt.pt_iter_hi) != 4 || opt.every <= 0) return 2;
    }
    else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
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
  if (!swg::load_tinput(src, &in, &err) || !swg::build_tables(in, bopt, &tab, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  std::string why;
  const bool adm = swg::transport_admissible(in, &why);
  swg::SpFile sp;
  if (!sp.open(argv[2], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  // --backend: every task runs through that executor's single-task replay (the device kernel);
  // without it the cpu lane runs in place
  std::unique_ptr<swg::TExec> ex;
  if (!backend.empty()) {
    ex = swg::make_texec(backend, &err);
    swg::TExecSpec spec;
    spec.ncase = 1;
    spec.tab = &tab;
    spec.spcsig = in.spcsig;
    spec.ac1 = in.nstatc == 1;
    spec.layout = layout;
    spec.layout_freq = (layout == "freq");
    spec.device_ordinal = device;
    spec.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), spec.ac1);
    if (!ex || !ex->create(spec, &err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 2;
    }
    opt.exec = ex.get();
  }
  swg::PointReplayReport rep;
  if (!swg::replay_points(in, tab, sp, opt, &rep, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  const std::string j = "{\"backend\":\"" + (backend.empty() ? std::string("cpu-lane") : backend) + "\",\"admissible\":" + std::string(adm ? "true" : "false") + ",\"why\":\"" + why + "\",\"replay\":" +
                        swg::point_replay_json(rep) + ",\"tables\":{\"kscip_deep\":" + std::to_string(tab.kscip_arms[0]) + ",\"kscip_intermediate\":" +
                        std::to_string(tab.kscip_arms[1]) + ",\"kscip_shallow\":" + std::to_string(tab.kscip_arms[2]) + ",\"kscip_threshold\":" +
                        std::to_string(tab.kscip_arms[3]) + ",\"sectors\":" + std::to_string(tab.sectors) + ",\"sector_single\":" +
                        std::to_string(tab.sector_single) + ",\"swpsel_zero\":" + std::to_string(tab.swpsel_zero) + "}}";
  std::printf("%s\n", j.c_str());
  if (!json.empty()) {
    std::FILE* f = std::fopen(json.c_str(), "w");
    if (!f) return 2;
    std::fprintf(f, "%s\n", j.c_str());
    std::fclose(f);
  }
  return rep.mismatches == 0 && rep.nonfinite == 0 && rep.tasks > 0 ? 0 : 1;
}
