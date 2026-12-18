// V2 lockstep & batch verification for unified M1-POS / M1-POS+ (lane m1b-m1pos-integrate).
// Compares every sweep's AC2 and COMPDA (with Q1 QB masking only when ISURF==0) and every iteration's
// SWSTPC accuracy record against the instrumented serial oracle savepoint (.swgsp).
// Supports:
//   --backend cpu|cuda  --executor levels|graph|coop|queue  --mapping cta|warp
//   --order levels|serial|shuffled|topo  --seed N  --resync  --canary q2|q3|both
//   --mutant <name>  --force-serial-adddis  --batch B  --active-odd  --singles
//   --yoffs V  --cdcap V  --tcoll 0|1  --json <path>
//   (lane m3-varcf-b2: SBOT IBOT = 2 Collins / 3 Madsen + VARFR run on every backend; the b1 --host-only mode is gone)
//   --perturb-frcoef scale|zero   (VARFR decks; deletion-sensitivity probe of the VARFR plane, never a pass):
//                 scale: every nonzero FRCOEF *= (1 + 2^-20); zero: every FRCOEF == 0 -> 0.002 (Madsen AKN = 0.001 arm)
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <tuple>
#include <vector>

#include "capsule/capsule.h"
#include "capsule/crc32.h"
#include "core/policy.h"
#include "point/m1pos_case.h"
#include "point/m1pos_exec.h"
#include "point/m1pos_solve.h"
#include "point/swgsp.h"

#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
namespace {
std::atomic<unsigned long long> g_news{0};
}
void* operator new(std::size_t n) {
  g_news.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

uint32_t fbits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}

int64_t count_nonfinite(const float* a, size_t n) {
  int64_t bad = 0;
  for (size_t i = 0; i < n; ++i)
    if (!std::isfinite(a[i])) ++bad;
  return bad;
}

int32_t parse_mutant(const std::string& m, bool* known) {
  *known = true;
  if (m.empty() || m == "none") return swg::kM1MutNone;
  if (m == "sbot") return swg::kM1MutSbotCoef;
  if (m == "surf") return swg::kM1MutSurfDis;
  if (m == "qb") return swg::kM1MutQbBranch;
  if (m == "wcap-guard") return swg::kM1MutWcapGuard;
  if (m == "coslat") return swg::kM1MutCoslatOmit;
  if (m == "dspher") return swg::kM1MutDspherSkip;
  if (m == "precor") return swg::kM1MutPrecorDrop;
  if (m == "snl2") return swg::kM1MutSnl2Sign;
  if (m == "dcta") return swg::kM1MutDctaSwap;
  if (m == "lta") return swg::kM1MutLtaUrsell;
  if (m == "nolim") return swg::kM1MutNoLimiter;
  if (m == "bsbt") return swg::kM1MutBsbtCoef;
  if (m == "nstat-rdtim") return swg::kM1MutNstatRdtim;
  if (m == "dyndep-cas") return swg::kM1MutDyndepCas;
  if (m == "sandl") return swg::kM1MutSandlCoef;
  if (m == "swind3") return swg::kM1MutSwind3;
  if (m == "swcap-komen") return swg::kM1MutSwcapKomen;
  *known = false;
  return swg::kM1MutNone;
}

std::string esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (static_cast<unsigned char>(c) < 0x20) o += ' ';
    else o += c;
  }
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: m1pos_lockstep <capsule.swgc> [savepoints.swgsp] [options]\n");
    return 2;
  }
  std::string cap_path = argv[1];
  std::string sp_path;
  int argi = 2;
  if (argi < argc && argv[argi][0] != '-') sp_path = argv[argi++];

  std::string backend = "cuda", executor = "levels", mapping = "cta", order = "levels", qtl2_str = "auto", mutant_str, json_path;
  std::string perturb;
  uint32_t seed = 1;
  bool resync = false, force_serial_adddis = false, active_odd = false, singles = false;
  bool has_yoffs_ov = false, has_cdcap_ov = false, has_tcoll_ov = false;
  float yoffs_ov = 0.f, cdcap_ov = 0.f;
  int32_t tcoll_ov = 1;
  int32_t canary = swg::kM1CanaryNone, batch = 0, force_iters = 0, isolve = 1;

  for (; argi < argc; ++argi) {
    const std::string a = argv[argi];
    auto next = [&](std::string* dst) { if (argi + 1 < argc) *dst = argv[++argi]; };
    if (a == "--backend") next(&backend);
    else if (a == "--executor") next(&executor);
    else if (a == "--mapping") next(&mapping);
    else if (a == "--order") next(&order);
    else if (a == "--qtl2") next(&qtl2_str);
    else if (a == "--mutant") next(&mutant_str);
    else if (a == "--json") next(&json_path);
    else if (a == "--perturb-frcoef") next(&perturb);
    else if (a == "--seed" && argi + 1 < argc) seed = static_cast<uint32_t>(std::strtoul(argv[++argi], nullptr, 10));
    else if (a == "--batch" && argi + 1 < argc) batch = std::atoi(argv[++argi]);
    else if (a == "--iters" && argi + 1 < argc) force_iters = std::atoi(argv[++argi]);
    else if (a == "--isolve" && argi + 1 < argc) isolve = std::atoi(argv[++argi]);
    else if (a == "--resync") resync = true;
    else if (a == "--force-serial-adddis") force_serial_adddis = true;
    else if (a == "--active-odd") active_odd = true;
    else if (a == "--singles") singles = true;
    else if (a == "--canary" && argi + 1 < argc) {
      const std::string cv = argv[++argi];
      if (cv == "q2") canary |= swg::kM1CanaryQ2Moments;
      else if (cv == "q3") canary |= swg::kM1CanaryQ3Cad;
      else if (cv == "both") canary |= (swg::kM1CanaryQ2Moments | swg::kM1CanaryQ3Cad);
    } else if (a == "--yoffs" && argi + 1 < argc) { has_yoffs_ov = true; yoffs_ov = std::strtof(argv[++argi], nullptr); }
    else if (a == "--cdcap" && argi + 1 < argc) { has_cdcap_ov = true; cdcap_ov = std::strtof(argv[++argi], nullptr); }
    else if (a == "--tcoll" && argi + 1 < argc) { has_tcoll_ov = true; tcoll_ov = std::atoi(argv[++argi]); }
  }

  bool known_mut = true;
  const int32_t mut = parse_mutant(mutant_str, &known_mut);
  if (!known_mut) {
    std::fprintf(stderr, "unknown mutant: %s\n", mutant_str.c_str());
    return 2;
  }

  swg::Capsule cap;
  std::string err;
  if (!cap.load(cap_path, &err)) {
    std::fprintf(stderr, "capsule load failed: %s\n", err.c_str());
    return 2;
  }
  swg::M1PosInput in;
  if (!swg::load_m1pos_input(swg::CapsuleSource(cap), &in, &err)) {
    std::fprintf(stderr, "load_m1pos_input failed: %s\n", err.c_str());
    return 2;
  }
  if (has_yoffs_ov) { in.have_yoffs = true; in.yoffs = yoffs_ov; }
  if (has_cdcap_ov) { in.have_cdcap = true; in.cdcap = cdcap_ov; }
  if (has_tcoll_ov) { in.have_tcoll = true; in.tcoll = tcoll_ov; }

  std::string adm_reason;
  const bool admitted = swg::m1pos_admissible_for_status(in, swg::FeatureStatus::GpuImplemented, &adm_reason);
  if (!admitted) {
    std::fprintf(stderr, "m1pos_admissible refused: %s\n", adm_reason.c_str());
    return 2;
  }

  swg::M1PosBuildOptions bopt;
  bopt.mutant = mut;
  bopt.q3_canary = (canary & swg::kM1CanaryQ3Cad) != 0;
  bopt.force_generic_adddis = force_serial_adddis;
  swg::M1PosTables tab;
  if (!swg::build_m1pos_tables(in, bopt, &tab, &err)) {
    std::fprintf(stderr, "build_m1pos_tables failed: %s\n", err.c_str());
    return 2;
  }

  int64_t perturbed = 0;
  if (!perturb.empty()) {
    if (tab.frcoef.empty() || (perturb != "scale" && perturb != "zero")) {
      std::fprintf(stderr, "--perturb-frcoef scale|zero needs a VARFR deck\n");
      return 2;
    }
    for (swg::real& f : tab.frcoef) {
      if (perturb == "scale" && f != 0.f) { f = f * 1.00000095367431640625f; ++perturbed; }
      else if (perturb == "zero" && f == 0.f) { f = 0.002f; ++perturbed; }
    }
  }

  const int32_t ncase = (batch > 0) ? batch : 1;
  auto ex = swg::make_m1pos_exec(backend, tab.mode, mut != swg::kM1MutNone, &err);
  if (!ex) {
    std::fprintf(stderr, "make_m1pos_exec failed: %s\n", err.c_str());
    return 2;
  }

  swg::TExecSpec spec;
  spec.ncase = ncase;
  spec.tab = &tab.t;
  spec.spcsig = in.t.spcsig;
  spec.ac1 = (in.t.nstatc == 1) && (in.t.itermx > 1 || in.t.propsc == 3);
  spec.executor = executor;
  spec.mapping = mapping;
  spec.budget_bytes = swg::m1pos_budget_bytes(
      ncase, 1, in.t.mcgrd, in.t.mdc, in.t.msc, tab.base.ncols_dev, tab.ws_reals, tab.t.max_width, !tab.sbot.empty(),
      !tab.coslat.empty(), tab.base.iwind != 0, tab.forcing.frozen_p_ok, tab.base.itriad, tab.base.triad.msc4d,
      static_cast<int32_t>(tab.af11.size()), spec.ac1, tab.has_dyndep_itfre, tab.has_sl);
  swg::M1Qtl2Mode qtl2_mode = swg::M1Qtl2Mode::Auto;
  if (qtl2_str == "stored") qtl2_mode = swg::M1Qtl2Mode::ForceStored;
  else if (qtl2_str == "otf") qtl2_mode = swg::M1Qtl2Mode::ForceOtf;
  else if (qtl2_str != "auto") {
    std::fprintf(stderr, "unknown --qtl2 mode: %s\n", qtl2_str.c_str());
    return 2;
  }
  if (tab.base.itriad == 5 && tab.base.triad.msc4d > 0 && qtl2_mode != swg::M1Qtl2Mode::ForceOtf) {
    const uint64_t q2_b = static_cast<uint64_t>(in.t.mcgrd) * static_cast<uint64_t>(2 * tab.base.triad.msc4d) * sizeof(swg::real);
    constexpr uint64_t kStoredSoftCap = 256ull * 1024ull * 1024ull;
    if (qtl2_mode == swg::M1Qtl2Mode::ForceStored || q2_b <= kStoredSoftCap) {
      spec.budget_bytes += (q2_b + 255ull) & ~255ull;
    }
  }
  swg::M1PosExecOptions eopt;
  eopt.canary = canary;
  eopt.frozen_p = true;
  eopt.adddis_path = force_serial_adddis ? swg::kM1AdddisPathForceSerial : swg::kM1AdddisPathAuto;
  eopt.nforcing = 1;
  eopt.qtl2_mode = qtl2_mode;
  if (!ex->create_m1pos(spec, tab, eopt, &err)) {
    std::fprintf(stderr, "create_m1pos failed: %s\n", err.c_str());
    return 2;
  }

  swg::M1PosSolveConfig cfg;
  cfg.canary = canary;
  cfg.frozen_p = true;
  cfg.adddis_path = eopt.adddis_path;
  cfg.seed = seed;
  cfg.force_iterations = force_iters;
  if (order == "serial") cfg.order = swg::kOrderSerial;
  else if (order == "shuffled") cfg.order = swg::kOrderShuffled;
  else if (order == "topo") cfg.order = swg::kOrderTopo;
  else cfg.order = swg::kOrderLevels;
  if (active_odd && ncase > 1) {
    for (int32_t c = 1; c < ncase; c += 2) cfg.initial_active.push_back(c);
  }

  swg::M1PosSolver solver(in, tab, ex.get(), cfg, ncase);
  const size_t np = static_cast<size_t>(in.t.mcgrd);
  const size_t n_ac2 = np * static_cast<size_t>(in.t.nbins());
  const size_t n_compda = np * static_cast<size_t>(in.t.mcmvar);
  std::vector<swg::real> cols(static_cast<size_t>(tab.base.ncols_dev) * np);
  solver.pack_m1cols(in.t.compda, cols.data());
  std::vector<float> scaled_ac2(n_ac2);
  std::vector<float> scaled_ac1(spec.ac1 ? n_ac2 : 0);
  static const float kFac[8] = {1.0f, 0.9f, 1.1f, 0.8f, 1.2f, 0.95f, 1.05f, 0.7f};
  for (int32_t c = 0; c < ncase; ++c) {
    const float f = (batch > 0) ? kFac[c % 8] : 1.0f;
    for (size_t i = 0; i < n_ac2; ++i) scaled_ac2[i] = in.t.ac2[i] * f;
    if (spec.ac1) {
      for (size_t i = 0; i < n_ac2; ++i) scaled_ac1[i] = in.t.ac1[i] * f;
    }
    if (!ex->upload_state(c, scaled_ac2.data(), spec.ac1 ? scaled_ac1.data() : nullptr, &err) ||
        !ex->upload_m1cols(c, cols.data(), &err)) {
      std::fprintf(stderr, "upload failed: %s\n", err.c_str());
      return 2;
    }
  }
  if (!ex->reset_counters(&err) || !solver.begin(&err)) {
    std::fprintf(stderr, "begin failed: %s\n", err.c_str());
    return 2;
  }

  int64_t sweep_ac2_diffs = 0, sweep_compda_diffs = 0, iter_conv_diffs = 0;
  int64_t final_ac2_diffs = 0, final_compda_diffs = 0, total_nonfinite = 0;
  int64_t sweeps_checked = 0, iters_checked = 0;
  int64_t batch_mismatch = 0, inactive_touched = 0;
  double max_ac2_abs = 0.0, max_hs_abs = 0.0;
  unsigned long long loop_news = 0;
  uint32_t final_ac2_crc = 0u, final_compda_crc = 0u;
  bool finish_ok = true;
  std::string finish_err;

  if (!sp_path.empty() && batch == 0) {
    swg::SpFile sp;
    if (!sp.open(sp_path, &err)) {
      std::fprintf(stderr, "open savepoint failed: %s\n", err.c_str());
      return 2;
    }
    // Index sweep & iter records of selected solve (--isolve, default 1)
    std::map<std::tuple<int32_t, int32_t, std::string>, const swg::SpRecord*> sw_rec;
    std::map<std::pair<int32_t, std::string>, const swg::SpRecord*> it_rec;
    int32_t max_sp_iter = 0;
    for (const swg::SpRecord& r : sp.records()) {
      if (r.isolve != isolve) continue;
      if (r.name == "sweep.AC2" || r.name == "sweep.COMPDA") {
        sw_rec[{r.iter, r.sweep, r.name}] = &r;
        if (r.iter > max_sp_iter) max_sp_iter = r.iter;
      } else if (r.name == "iter.AC2" || r.name == "iter.COMPDA" || r.name == "iter.conv") {
        it_rec[{r.iter, r.name}] = &r;
        if (r.iter > max_sp_iter) max_sp_iter = r.iter;
      }
    }

    std::vector<float> cur_ac2(n_ac2), cur_compda(in.t.compda, in.t.compda + n_compda);
    std::vector<float> ref_ac2, ref_compda;
    std::vector<int32_t> ref_conv;

    while (!solver.all_finished()) {
      const auto n0 = g_news.load(std::memory_order_relaxed);
      if (!solver.begin_iteration(&err)) { finish_ok = false; finish_err = err; break; }
      const int32_t it = solver.iteration();
      for (int s = 0; s < 4; ++s) {
        if (resync && !(it == 1 && s == 0)) {
          // Load previous oracle sweep state before running this sweep
          const int32_t prev_it = (s == 0) ? (it - 1) : it;
          const int32_t prev_s = (s == 0) ? 4 : s;
          auto ia = sw_rec.find({prev_it, prev_s, "sweep.AC2"});
          auto ic = sw_rec.find({prev_it, prev_s, "sweep.COMPDA"});
          if (ia != sw_rec.end() && ic != sw_rec.end()) {
            sp.read_f32(*ia->second, &ref_ac2, &err);
            sp.read_f32(*ic->second, &ref_compda, &err);
            ex->upload_state(0, ref_ac2.data(), spec.ac1 ? in.t.ac1 : nullptr, &err);
            // If s == 0, SWCOMP has already zeroed zero_cols & JURSEL/JBIPH for the new iteration!
            if (s == 0) {
              for (int32_t z : in.t.zero_cols)
                std::memset(ref_compda.data() + static_cast<size_t>(z - 1) * np, 0, np * sizeof(float));
              if (in.t.itriad > 0) {
                std::memset(ref_compda.data() + static_cast<size_t>(in.t.jursel - 1) * np, 0, np * sizeof(float));
                std::memset(ref_compda.data() + static_cast<size_t>(in.t.jbiph - 1) * np, 0, np * sizeof(float));
              }
            }
            solver.pack_m1cols(ref_compda.data(), cols.data());
            ex->upload_m1cols(0, cols.data(), &err);
          }
        }
        if (!solver.sweep(s, &err)) { finish_ok = false; finish_err = err; break; }

        // Compare against sweep.AC2 / sweep.COMPDA (outside loop_news measurement!)
        auto ia = sw_rec.find({it, s + 1, "sweep.AC2"});
        auto ic = sw_rec.find({it, s + 1, "sweep.COMPDA"});
        if (ia != sw_rec.end() && ic != sw_rec.end()) {
          ++sweeps_checked;
          ex->download_state(0, cur_ac2.data(), nullptr, nullptr, &err);
          ex->download_m1cols(0, cols.data(), &err);
          cur_compda.assign(in.t.compda, in.t.compda + n_compda);
          if (!solver.materialize(0, cols.data(), solver.iters_begun(0), solver.iters_done(0), cur_compda.data(), &err)) {
            finish_ok = false;
            finish_err = err;
            break;
          }
          sp.read_f32(*ia->second, &ref_ac2, &err);
          sp.read_f32(*ic->second, &ref_compda, &err);
          for (size_t i = 0; i < n_ac2; ++i) {
            if (fbits(cur_ac2[i]) != fbits(ref_ac2[i])) {
              ++sweep_ac2_diffs;
              const double d = std::fabs(static_cast<double>(cur_ac2[i]) - static_cast<double>(ref_ac2[i]));
              if (d > max_ac2_abs) max_ac2_abs = d;
            }
          }
          // Check all solver-owned COMPDA columns (Q1: skip JQB when ISURF==0, JDHS/JDTM before end_iteration)
          for (int32_t j = 1; j <= in.t.mcmvar; ++j) {
            if (j == in.t.jdhs || j == in.t.jdtm) continue;
            if (in.t.isurf == 0 && j == in.t.jqb) continue;
            const size_t off = static_cast<size_t>(j - 1) * np;
            for (size_t k = 0; k < np; ++k) {
              if (fbits(cur_compda[off + k]) != fbits(ref_compda[off + k])) {
                ++sweep_compda_diffs;
                if (j == in.t.jhs) {
                  const double d = std::fabs(static_cast<double>(cur_compda[off + k]) - static_cast<double>(ref_compda[off + k]));
                  if (d > max_hs_abs) max_hs_abs = d;
                }
              }
            }
          }
        }
      }
      if (!finish_ok) break;
      if (!solver.end_iteration(&err)) { finish_ok = false; finish_err = err; break; }
      if (sp_path.empty()) loop_news += (g_news.load(std::memory_order_relaxed) - n0);

      auto iconv = it_rec.find({it, "iter.conv"});
      if (iconv != it_rec.end()) {
        ++iters_checked;
        sp.read_i32(*iconv->second, &ref_conv, &err);
        const swg::TIterRecord& rec = solver.log(0).back();
        if (ref_conv.size() >= 2 && (rec.iaccur != ref_conv[0] || rec.wetgrd != ref_conv[1])) ++iter_conv_diffs;
      }
    }
    if (finish_ok) {
      finish_ok = solver.finish(&err);
      if (!finish_ok) finish_err = err;
    }
    // Final state check against last iter.AC2 / iter.COMPDA
    if (finish_ok) {
      ex->download_state(0, cur_ac2.data(), nullptr, nullptr, &err);
      ex->download_m1cols(0, cols.data(), &err);
      cur_compda.assign(in.t.compda, in.t.compda + n_compda);
      if (!solver.materialize(0, cols.data(), solver.iters_begun(0), solver.iters_done(0), cur_compda.data(), &err)) {
        finish_ok = false;
        finish_err = err;
      } else {
        final_ac2_crc = swg::crc32_update(0u, cur_ac2.data(), cur_ac2.size() * sizeof(float));
        final_compda_crc = swg::crc32_update(0u, cur_compda.data(), cur_compda.size() * sizeof(float));
        total_nonfinite += count_nonfinite(cur_ac2.data(), cur_ac2.size());
        total_nonfinite += count_nonfinite(cur_compda.data(), cur_compda.size());
        auto fa = it_rec.find({max_sp_iter, "iter.AC2"});
        auto fc = it_rec.find({max_sp_iter, "iter.COMPDA"});
        if (fa != it_rec.end() && fc != it_rec.end()) {
          sp.read_f32(*fa->second, &ref_ac2, &err);
          sp.read_f32(*fc->second, &ref_compda, &err);
          for (size_t i = 0; i < n_ac2; ++i) {
            if (fbits(cur_ac2[i]) != fbits(ref_ac2[i])) {
              ++final_ac2_diffs;
              const double d = std::fabs(static_cast<double>(cur_ac2[i]) - static_cast<double>(ref_ac2[i]));
              if (d > max_ac2_abs) max_ac2_abs = d;
            }
          }
          for (int32_t j = 1; j <= in.t.mcmvar; ++j) {
            if (j == 1 && tab.base.dsxs_fast != 0) continue;  // SWAN dummy sink col 1 (disabled J*=1 targets; never read)
            if (in.t.isurf == 0 && j == in.t.jqb) continue;
            const size_t off = static_cast<size_t>(j - 1) * np;
            for (size_t k = 0; k < np; ++k) {
              if (fbits(cur_compda[off + k]) != fbits(ref_compda[off + k])) {
                ++final_compda_diffs;
                if (j == in.t.jhs) {
                  const double d = std::fabs(static_cast<double>(cur_compda[off + k]) - static_cast<double>(ref_compda[off + k]));
                  if (d > max_hs_abs) max_hs_abs = d;
                }
              }
            }
          }
        }
        if (solver.iteration() != max_sp_iter) ++iter_conv_diffs;
      }
    }
  } else {
    // Free run (single or batch) with strict R1 zero-allocation check inside iteration loop!
    while (!solver.all_finished()) {
      const auto n0 = g_news.load(std::memory_order_relaxed);
      if (!solver.begin_iteration(&err)) { finish_ok = false; finish_err = err; break; }
      for (int s = 0; s < 4; ++s)
        if (!solver.sweep(s, &err)) { finish_ok = false; finish_err = err; break; }
      if (!finish_ok) break;
      if (!solver.end_iteration(&err)) { finish_ok = false; finish_err = err; break; }
      loop_news += (g_news.load(std::memory_order_relaxed) - n0);
    }
    if (finish_ok) {
      finish_ok = solver.finish(&err);
      if (!finish_ok) finish_err = err;
    }
    // Check non-finite + inactive slots untouched + optional singles equivalence
    std::vector<float> out_ac2(n_ac2);
    std::vector<swg::real> out_cols(cols.size());
    std::vector<float> out_compda(n_compda);
    for (int32_t c = 0; c < ncase && finish_ok; ++c) {
      ex->download_state(c, out_ac2.data(), nullptr, nullptr, &err);
      if (c == 0) {
        final_ac2_crc = swg::crc32_update(0u, out_ac2.data(), out_ac2.size() * sizeof(float));
        ex->download_m1cols(0, out_cols.data(), &err);
        out_compda.assign(in.t.compda, in.t.compda + n_compda);
        if (!solver.materialize(0, out_cols.data(), solver.iters_begun(0), solver.iters_done(0), out_compda.data(), &err)) {
          finish_ok = false;
          finish_err = err;
          break;
        }
        // Hash all allocated COMPDA columns j = 2..MCMVAR (column 1 is SWAN's unread dummy sink for disabled J*=1 targets)
        const size_t real_off = (in.t.mcmvar > 1) ? np : 0;
        final_compda_crc = swg::crc32_update(0u, out_compda.data() + real_off, (out_compda.size() - real_off) * sizeof(float));
      }
      total_nonfinite += count_nonfinite(out_ac2.data(), out_ac2.size());
      const bool inactive = active_odd && ((c & 1) == 0);
      if (inactive) {
        const float f = (batch > 0) ? kFac[c % 8] : 1.0f;
        for (size_t i = 0; i < n_ac2; ++i)
          if (fbits(out_ac2[i]) != fbits(in.t.ac2[i] * f)) ++inactive_touched;
      } else if (singles && c < 8) {
        // Solve case c alone and require bitwise identity!
        auto sex = swg::make_m1pos_exec(backend, tab.mode, false, &err);
        swg::TExecSpec sspec = spec;
        sspec.ncase = 1;
        sex->create_m1pos(sspec, tab, eopt, &err);
        swg::M1PosSolveConfig scfg = cfg;
        scfg.initial_active.clear();
        swg::M1PosSolver ssol(in, tab, sex.get(), scfg, 1);
        const float f = kFac[c % 8];
        for (size_t i = 0; i < n_ac2; ++i) scaled_ac2[i] = in.t.ac2[i] * f;
        if (spec.ac1) {
          for (size_t i = 0; i < n_ac2; ++i) scaled_ac1[i] = in.t.ac1[i] * f;
        }
        sex->upload_state(0, scaled_ac2.data(), spec.ac1 ? scaled_ac1.data() : nullptr, &err);
        sex->upload_m1cols(0, cols.data(), &err);
        sex->reset_counters(&err);
        ssol.begin(&err);
        ssol.run(&err);
        std::vector<float> single_ac2(n_ac2);
        sex->download_state(0, single_ac2.data(), nullptr, nullptr, &err);
        for (size_t i = 0; i < n_ac2; ++i)
          if (fbits(single_ac2[i]) != fbits(out_ac2[i])) ++batch_mismatch;
      }
    }
  }

  unsigned long long cnt[swg::kM1NumCounters] = {};
  if (finish_ok) ex->m1_counters(-1, cnt, &err);
  const swg::TExecReport rep = ex->report();
  const bool strict_ok = finish_ok && total_nonfinite == 0 && sweep_ac2_diffs == 0 && sweep_compda_diffs == 0 &&
                         iter_conv_diffs == 0 && final_ac2_diffs == 0 && final_compda_diffs == 0 &&
                         batch_mismatch == 0 && inactive_touched == 0 && loop_news == 0 && admitted;

  std::string out = "{";
  out += "\"ok\":" + std::string(strict_ok ? "true" : "false");
  out += ",\"finish_ok\":" + std::string(finish_ok ? "true" : "false");
  out += ",\"error\":\"" + esc(finish_err) + "\"";
  out += ",\"backend\":\"" + backend + "\",\"executor\":\"" + executor + "\",\"mapping\":\"" + mapping + "\"";
  out += ",\"order\":\"" + order + "\",\"fp_profile\":\"" + std::string(swg::ActiveFpProfile::name()) + "\"";
  out += ",\"qtl2_mode\":\"" + esc(qtl2_str) + "\"";
  out += ",\"stored_qtl2\":" + std::string(ex->stored_qtl2_active() ? "true" : "false");
  out += ",\"no_dia\":" + std::string(ex->no_dia_active() ? "true" : "false");
  out += ",\"smem_tile\":" + std::string(ex->smem_tile_active() ? "true" : "false");
  out += ",\"dsxs_fast\":" + std::string(tab.base.dsxs_fast != 0 ? "true" : "false");
  out += ",\"mode\":\"" + std::string(tab.mode == swg::kM1ModeFast ? "fast" : (tab.mode == swg::kM1ModeAdddis ? "adddis" : "wcap_prod")) + "\"";
  out += ",\"resync\":" + std::string(resync ? "true" : "false");
  out += ",\"perturb_frcoef\":\"" + esc(perturb.empty() ? "none" : perturb) + "\",\"perturbed\":" + std::to_string(perturbed);
  out += ",\"admissible_refused\":" + std::string(admitted ? "false" : "true");
  out += ",\"admissible_reason\":\"" + esc(adm_reason) + "\"";
  out += ",\"ibot\":" + std::to_string(in.t.ibot) + ",\"varfr\":" + std::to_string(in.varfr) + ",\"kspher\":" +
         std::to_string(in.t.kspher) + ",\"jfrc2\":" + std::to_string(in.jfrc2) + ",\"nstatc\":" + std::to_string(in.t.nstatc) +
         ",\"icond\":" + std::to_string(in.t.icond) + ",\"dyndep\":" + std::to_string(in.t.dyndep) + ",\"propsc\":" +
         std::to_string(in.t.propsc) + ",\"isolve\":" + std::to_string(isolve);
  out += ",\"mutant\":\"" + esc(mutant_str.empty() ? "none" : mutant_str) + "\"";
  out += ",\"canary\":" + std::to_string(canary);
  out += ",\"batch\":" + std::to_string(ncase);
  out += ",\"iterations\":" + std::to_string(solver.iteration());
  out += ",\"sweeps_checked\":" + std::to_string(sweeps_checked);
  out += ",\"iters_checked\":" + std::to_string(iters_checked);
  out += ",\"sweep_ac2_diffs\":" + std::to_string(sweep_ac2_diffs);
  out += ",\"sweep_compda_diffs\":" + std::to_string(sweep_compda_diffs);
  out += ",\"iter_conv_diffs\":" + std::to_string(iter_conv_diffs);
  out += ",\"final_ac2_diffs\":" + std::to_string(final_ac2_diffs);
  out += ",\"final_compda_diffs\":" + std::to_string(final_compda_diffs);
  out += ",\"max_ac2_abs\":" + std::to_string(max_ac2_abs);
  out += ",\"max_hs_abs\":" + std::to_string(max_hs_abs);
  out += ",\"nonfinite\":" + std::to_string(total_nonfinite);
  out += ",\"batch_mismatch\":" + std::to_string(batch_mismatch);
  out += ",\"inactive_touched\":" + std::to_string(inactive_touched);
  out += ",\"heap_news_in_loop\":" + std::to_string(loop_news);
  out += ",\"arena_bytes\":" + std::to_string(rep.arena_bytes);
  out += ",\"order_displaced\":" + std::to_string(solver.order_displaced());
  char crc_buf[32];
  std::snprintf(crc_buf, sizeof(crc_buf), "%08x", final_ac2_crc);
  out += ",\"final_ac2_crc32\":\"" + std::string(crc_buf) + "\"";
  std::snprintf(crc_buf, sizeof(crc_buf), "%08x", final_compda_crc);
  out += ",\"final_compda_crc32\":\"" + std::string(crc_buf) + "\"";
  out += ",\"counters\":{";
  for (int32_t i = 0; i < swg::kM1NumCounters; ++i)
    out += std::string(i ? ",\"" : "\"") + swg::m1pos_counter_name(i) + "\":" + std::to_string(cnt[i]);
  out += "}}\n";

  if (!json_path.empty()) {
    std::FILE* f = std::fopen(json_path.c_str(), "wb");
    if (f) { std::fwrite(out.data(), 1, out.size(), f); std::fclose(f); }
  }
  std::fputs(out.c_str(), stdout);
  return strict_ok ? 0 : 1;
}
