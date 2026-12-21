// Offline observer of the release M1-POS solver. No changes to the sweep or stop logic.
// Each plan row is a cold solve from a validated SWGCAPS1 file, with new tables and arena.
#include "batch/batch_fullphys.h"
#include "capsule/crc32.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace swg;
using Field = std::vector<float>;

void check(bool ok, const std::string& err) {
  if (!ok) throw std::runtime_error(err);
}

template <class T>
void save(const std::string& path, const std::vector<T>& data) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
  out.close();
  check(out.good(), path);
}

struct Observation {
  Field values, hs;
  std::vector<uint8_t> wet;
};

// swanout1 delivered HS (not the lagged JHS), and JDSXS for LADDS decks.
// Same extraction as batch_fullphys.cpp FullPhysEngine::roi_extract, host snapshot.
Observation observe(const Capsule& cap, const TInput& t, const Field& ac, const Field& cd) {
  const int n = t.mxc * t.myc;
  std::vector<int32_t> nodes(n);
  std::iota(nodes.begin(), nodes.end(), 0);
  SwgRoiGrid grid{SWG_ROI_ABI_VERSION, t.mxc, t.myc, t.mcgrd, t.mdc, t.msc, t.kgrpnt, t.spcsig, t.spcdir};
  SwgRoiSwanParams p;
  swg_roi_default_params(&p);
  int32_t jdsxs = 0;
  check(cap.get_i32("JDSXS", &jdsxs) && cap.get_f32("RHO", &p.rho), "missing JDSXS or RHO");
  p.ddir = t.ddir;
  p.frintf = t.frintf;
  p.frinth = std::sqrt(std::exp(t.frintf));
  p.pwtail1 = t.pwtail.at(0);
  p.pi = t.pi;
  p.depmin = t.depmin;
  p.grav = t.grav;
  p.inrhog = 0;
  int32_t qty[] = {SWG_ROI_HS, SWG_ROI_DISSURF};
  SwgRoiSelection sel{SWG_ROI_ABI_VERSION, 1, n, nodes.data(), 2, qty, 0, nullptr, SWG_ROI_LAYOUT_DIR_FAST, 1, 0};
  SwgRoiPlan* plan = nullptr;
  if (swg_roi_plan_create(SWG_ROI_BACKEND_CPU, &grid, &p, &sel, &plan) != SWG_ROI_OK)
    throw std::runtime_error(swg_roi_last_error(nullptr));
  auto col = [&](int j) -> const float* { return j > 1 ? &cd.at((j - 1) * t.mcgrd) : nullptr; };
  SwgRoiState state{SWG_ROI_ABI_VERSION, ac.data(), int64_t(ac.size()), t.nbins(), SWG_ROI_LAYOUT_DIR_FAST,
                    col(t.jdp2), col(t.jqb), col(jdsxs), col(t.jubot), t.mcgrd};
  Observation result{Field(2 * n), Field(n), std::vector<uint8_t>(n)};
  SwgRoiOutputs out{result.values.data(), result.wet.data(), nullptr, nullptr};
  int32_t slot = 0;
  int rc = swg_roi_extract(plan, &state, &slot, 1, &out, nullptr);
  swg_roi_plan_destroy(plan);
  check(rc == SWG_ROI_OK, "ROI extraction failed");
  for (int i = 0; i < n; ++i) {
    if (result.wet[i]) {
      result.hs[i] = result.values[2 * i];
      check(result.hs[i] >= 0.f && std::isfinite(result.hs[i]), "bad wet HS");
    }
  }
  return result;
}

void norms(const char* field, const Field& a, const Field& prev) {
  double sq = 0, delta = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double v = a[i], d = v - prev[i];
    sq += v * v;
    delta += d * d;
  }
  check(sq > 0 && std::isfinite(sq + delta), "invalid norm");
  std::cout << ",\"" << field << "\":{\"norm\":" << std::sqrt(sq)
            << ",\"delta\":" << std::sqrt(delta) << ",\"relative\":" << std::sqrt(delta / sq) << "}";
}

void solve(const std::string& file, const std::string& tag, int force, int snapshot) {
  Capsule cap;
  std::string err, admission;
  check(cap.load(file, &err), err);
  check(batch::fp_row_gate(cap, &admission, &err) && admission == "gpu-validated", err);
  M1PosInput in;
  check(load_m1pos_input(CapsuleSource(cap), &in, &err), err);
  check(m1pos_admissible(in, &err), err);
  const auto& t = in.t;
  check(t.icond == 0 && !t.nstatc && t.ibot == 1 && t.isurf == 1, "unexpected physics or seed");
  M1PosTables tab;
  check(build_m1pos_tables(in, {}, &tab, &err), err);
  auto ex = make_m1pos_exec("cuda", tab.mode, false, &err);
  check(bool(ex), err);
  TExecSpec spec;
  spec.tab = &tab.t;
  spec.spcsig = t.spcsig;
  spec.executor = "queue";
  spec.mapping = "cta";
  spec.budget_bytes = m1pos_budget_bytes(1, 1, t.mcgrd, t.mdc, t.msc, tab.base.ncols_dev, tab.ws_reals,
      tab.t.max_width, !tab.sbot.empty(), !tab.coslat.empty(), tab.base.iwind != 0, tab.forcing.frozen_p_ok,
      tab.base.itriad, tab.base.triad.msc4d, static_cast<int32_t>(tab.af11.size()));
  check(ex->create_m1pos(spec, tab, {}, &err), err);
  M1PosSolveConfig cfg;
  cfg.force_iterations = force;
  M1PosSolver solver(in, tab, ex.get(), cfg);
  Field cols(t.mcgrd * tab.base.ncols_dev), cd(t.compda, t.compda + t.mcgrd * t.mcmvar);
  Field ac(t.ac2, t.ac2 + t.mcgrd * t.nbins()), prev, hs;
  if (snapshot) hs = observe(cap, t, ac, cd).hs;
  solver.pack_m1cols(cd.data(), cols.data());
  check(ex->upload_state(0, t.ac2, nullptr, &err) && ex->upload_m1cols(0, cols.data(), &err)
        && ex->reset_counters(&err) && solver.begin(&err), err);
  unsigned long long before[kM1NumCounters] = {};
  // M1PosSolver::run, with read-only observations between completed iterations.
  while (!solver.all_finished()) {
    check(solver.begin_iteration(&err), err);
    for (int s = 0; s < 4; ++s) check(solver.sweep(s, &err), err);
    check(solver.end_iteration(&err), err);
    const auto& r = solver.log(0).back();
    unsigned long long counts[kM1NumCounters] = {};
    check(ex->m1_counters(0, counts, &err), err);
    std::cout << "{\"tag\":\"" << tag << "\",\"k\":" << r.iter << ",\"accur\":" << r.accur
              << ",\"iaccur\":" << r.iaccur << ",\"wetgrd\":" << r.wetgrd << ",\"pre_round\":" << r.ratio
              << ",\"threshold\":" << t.pnums[3] << ",\"stop\":" << std::boolalpha << r.stop
              << ",\"counters\":{";
    for (int i = 0; i < kM1NumCounters; ++i) {
      check(counts[i] >= before[i], "counter regression");
      std::cout << (i ? ",\"" : "\"") << m1pos_counter_name(i) << "\":" << counts[i] - before[i];
      before[i] = counts[i];
    }
    const auto* arms = tab.t.kscip_arms;
    std::cout << "},\"tables\":{\"sbot_on\":" << tab.sbot_on << ",\"kscip_deep\":" << arms[0]
              << ",\"kscip_mid\":" << arms[1] << ",\"kscip_shallow\":" << arms[2] << "}";
    if (snapshot || solver.all_finished()) {
      if (snapshot) prev = ac;
      check(ex->download_state(0, ac.data(), nullptr, nullptr, &err) && ex->download_m1cols(0, cols.data(), &err), err);
      std::copy_n(t.compda, cd.size(), cd.data());
      check(solver.materialize(0, cols.data(), solver.iters_begun(0), solver.iters_done(0), cd.data(), &err), err);
      auto obs = observe(cap, t, ac, cd);
      if (snapshot) {
        norms("AC2", ac, prev);
        norms("HS", obs.hs, hs);
        hs.swap(obs.hs);
      }
      if (snapshot ? r.iter == snapshot : solver.all_finished()) {
        save(tag + ".roi", obs.values);
        save(tag + ".wet", obs.wet);
        if (snapshot || tag == "natural") save(tag + ".ac2", ac);
        check(std::all_of(ac.begin(), ac.end(), [](float v) { return std::isfinite(v); }), "nonfinite AC2");
        std::cout << ",\"ac2_crc\":" << crc32_update(0, ac.data(), ac.size() * sizeof(float));
      }
    }
    std::cout << "}\n";
  }
  check(solver.finish(&err), err);
}
}  // namespace

int main(int argc, char** argv) try {
  check(argc == 2 && std::getenv("SWG_GPU_LOCK_HELD"), "use gpu_run.sh and a plan file");
  std::ifstream plan(argv[1]);
  std::string file, tag;
  int force, snapshot;
  std::cout << std::setprecision(17);
  while (plan >> file >> tag >> force >> snapshot) solve(file, tag, force, snapshot);
  check(plan.eof(), "bad plan");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
