// Validation test for typed PointWorkspace, compile-time SpillPolicy, oracle phase snapshots,
// and fail-first phase-corruption + stale-input + missing-handoff mutants (ADR-0006 §1).
//
// Usage: test_tmpl_spill <capsule.swgc> <sp.swgsp> [--backend cpu|cuda] [--solve N] [--json file]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "phys/phase_meta.h"
#include "point/swgsp.h"
#include "point/tcase.h"
#include "point/tlockstep.h"
#include "point/tspill_val.h"

namespace {

int g_checks = 0, g_fails = 0;
std::string g_json;

std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char ch : s) {
    if (ch == '"' || ch == '\\') o += '\\';
    o += (ch == '\n' ? ' ' : ch);
  }
  return o + "\"";
}

void check(const std::string& name, bool ok, const std::string& detail = "") {
  ++g_checks;
  if (!ok) ++g_fails;
  std::printf("%-64s %s  %s\n", name.c_str(), ok ? "ok  " : "FAIL", detail.c_str());
  if (!g_json.empty()) g_json += ",";
  g_json += "{\"name\":" + jstr(name) + ",\"pass\":" + (ok ? "true" : "false") + ",\"detail\":" + jstr(detail) + "}";
}

bool vec_eq_bits(const std::vector<swg::real>& a, const std::vector<swg::real>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(swg::real)) == 0);
}

struct TaskGroup {
  std::map<std::string, const swg::SpRecord*> r;
  int32_t it = 0, iter = 0, sweep = 0, ix = 0, iy = 0, rank = 0;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: test_tmpl_spill <capsule> <savepoints> [--backend cpu|cuda] [--solve N] [--json file]\n");
    return 2;
  }
  std::string backend = "cpu", json_path;
  int32_t isolve = 1;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--backend" && i + 1 < argc) backend = argv[++i];
    else if (a == "--solve" && i + 1 < argc) isolve = std::atoi(argv[++i]);
    else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
    else return 2;
  }
  if (backend == "cuda" && !std::getenv("SWG_GPU_LOCK_HELD") && !std::getenv("SWG_GPU_NO_LOCK")) {
    std::fprintf(stderr, "test_tmpl_spill: cuda backend requires scripts/gpu_run.sh\n");
    return 2;
  }

  swg::Capsule cap;
  std::string err, why;
  if (!cap.load(argv[1], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  swg::CapsuleSource src(cap);
  swg::TInput in;
  swg::TTables tab;
  if (!swg::load_tinput(src, &in, &err) || !swg::transport_admissible(in, &why) || !swg::build_tables(in, swg::TBuildOptions(), &tab, &err)) {
    std::fprintf(stderr, "%s %s\n", err.c_str(), why.c_str());
    return 2;
  }
  swg::SpFile sp;
  if (!sp.open(argv[2], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }

  // Locate solve.swmatr.cols and extract active point savepoint groups (both pred and non-pred)
  const swg::SpRecord* swr = sp.first("solve.swmatr.cols", isolve);
  std::vector<int32_t> mat_cols;
  if (!swr || !sp.read_i32(*swr, &mat_cols, &err) || mat_cols.size() < 4) {
    std::fprintf(stderr, "missing solve.swmatr.cols\n");
    return 2;
  }
  const int32_t jmatd = mat_cols[0], jmatr = mat_cols[1], jmatl = mat_cols[2], jmatu = mat_cols[3];

  std::map<int64_t, int32_t> idx[4];
  for (int s = 0; s < 4; ++s)
    for (size_t i = 0; i < tab.tasks[s].size(); ++i)
      idx[s][static_cast<int64_t>(tab.tasks[s][i].iy) * 100000 + tab.tasks[s][i].ix] = static_cast<int32_t>(i);

  std::vector<TaskGroup> active_groups;
  {
    TaskGroup cur;
    bool open = false;
    for (const auto& rec : sp.records()) {
      if (rec.isolve != isolve || rec.cls != 2) continue;
      if (rec.name == "pt.entry.stencil") {
        cur = TaskGroup{};
        cur.it = rec.it;
        cur.iter = rec.iter;
        cur.sweep = rec.sweep;
        cur.ix = rec.ix;
        cur.iy = rec.iy;
        cur.rank = rec.rank;
        open = true;
      }
      if (open) cur.r[rec.name] = &rec;
      if (open && rec.name == "pt.exit.COMPDA") {
        open = false;
        if (cur.r.count("pt.solve.AC2") && cur.r.count("pt.action.SWMATR")) {
          active_groups.push_back(cur);
        }
      }
    }
  }
  check("spill.found_oracle_active_groups", !active_groups.empty(), "groups=" + std::to_string(active_groups.size()));
  if (active_groups.empty()) return 1;

  // Pick up to 6 representative groups (including both predictor=1 and predictor=0 when available)
  std::vector<const TaskGroup*> sample;
  const TaskGroup* first_pred = nullptr;
  const TaskGroup* first_nopred = nullptr;
  for (const auto& g : active_groups) {
    const bool has_pred = g.r.count("pt.pred.AC2") != 0;
    if (has_pred && !first_pred) first_pred = &g;
    if (!has_pred && !first_nopred) first_nopred = &g;
  }
  if (first_pred) sample.push_back(first_pred);
  if (first_nopred) sample.push_back(first_nopred);
  for (size_t i = 0; i < active_groups.size() && sample.size() < 6; i += std::max<size_t>(1, active_groups.size() / 6)) {
    const TaskGroup* g = &active_groups[i];
    bool dup = false;
    for (const auto* s : sample) dup = dup || s == g;
    if (!dup) sample.push_back(g);
  }

  const int32_t np = in.mcgrd, mdc = in.mdc, msc = in.msc, nb = mdc * msc, mcm = in.mcmvar;
  const int32_t jcol[swg::kNumCols] = {in.jhs, in.jubot, in.jpbot, in.jqb, in.jursel, in.jbiph};

  auto load_group_entry = [&](const TaskGroup& g, swg::TTask* out_task, swg::TParams* out_p, std::vector<swg::real>* ac2,
                              std::vector<swg::real>* ac1, std::vector<swg::real>* cols) -> bool {
    std::vector<int32_t> st;
    std::vector<float> eac2, ecomp, eac1;
    if (!sp.read_i32(*g.r.at("pt.entry.stencil"), &st, &err) || !sp.read_f32(*g.r.at("pt.entry.AC2"), &eac2, &err) ||
        !sp.read_f32(*g.r.at("pt.entry.COMPDA"), &ecomp, &err))
      return false;
    const bool has_ac1 = g.r.count("pt.entry.AC1") != 0;
    if (has_ac1 && !sp.read_f32(*g.r.at("pt.entry.AC1"), &eac1, &err)) return false;
    const int s = g.sweep - 1;
    const auto it = idx[s].find(static_cast<int64_t>(g.iy) * 100000 + g.ix);
    if (it == idx[s].end()) return false;
    *out_task = tab.tasks[s][static_cast<size_t>(it->second)];
    *out_p = tab.params;
    out_p->predictor = g.r.count("pt.pred.AC2") ? 1 : 0;
    out_p->stop_after = swg::kPhAll;

    const int32_t nic = st[2];
    const int32_t* ok = &st[4];
    ac2->assign(static_cast<size_t>(np) * static_cast<size_t>(nb), 0.f);
    if (in.nstatc == 1) ac1->assign(static_cast<size_t>(np) * static_cast<size_t>(nb), 0.f);
    else ac1->clear();
    cols->assign(static_cast<size_t>(swg::kNumCols) * static_cast<size_t>(np), 0.f);
    for (int32_t ic = 0; ic < nic; ++ic) {
      const size_t k = static_cast<size_t>(ok[ic] - 1);
      std::memcpy(ac2->data() + k * static_cast<size_t>(nb), eac2.data() + static_cast<size_t>(ic) * static_cast<size_t>(nb),
                  static_cast<size_t>(nb) * sizeof(float));
      if (has_ac1 && in.nstatc == 1)
        std::memcpy(ac1->data() + k * static_cast<size_t>(nb), eac1.data() + static_cast<size_t>(ic) * static_cast<size_t>(nb),
                    static_cast<size_t>(nb) * sizeof(float));
    }
    for (int32_t cc = 0; cc < swg::kNumCols; ++cc)
      (*cols)[static_cast<size_t>(cc) * static_cast<size_t>(np) + static_cast<size_t>(ok[0] - 1)] = ecomp[static_cast<size_t>(jcol[cc] - 1)];
    return true;
  };

  // 1. Prove SpillPhase == NoSpill final bytes BITWISE + single-pass oracle phase snapshot match (DirFast & FreqFast)
  int64_t parity_diffs = 0, oracle_phase_diffs = 0, guard_bad = 0, header_bad = 0;
  for (const char* lay_c : {"dir", "freq"}) {
    const std::string lay(lay_c);
    for (const TaskGroup* g : sample) {
      swg::TTask tk;
      swg::TParams p;
      std::vector<swg::real> ac2, ac1, cols;
      if (!load_group_entry(*g, &tk, &p, &ac2, &ac1, &cols)) {
        check("spill.load_entry", false, err);
        return 1;
      }
      swg::SpillRunOptions opt;
      opt.backend = backend;
      opt.layout = lay;
      opt.step = g->it;
      opt.iter = g->iter;
      opt.sweep = g->sweep - 1;
      opt.generation = 42ull;
      opt.logical_id = 7;
      opt.resident_slot = 3;
      opt.compact_ordinal = 1;

      swg::SpillSnapshot s_on, s_off;
      opt.spill = true;
      const bool ok1 = swg::run_task_spill(in, tab, tk, p, ac2.data(), ac1.empty() ? nullptr : ac1.data(), cols.data(), opt, &s_on, &err);
      opt.spill = false;
      const bool ok2 = swg::run_task_spill(in, tab, tk, p, ac2.data(), ac1.empty() ? nullptr : ac1.data(), cols.data(), opt, &s_off, &err);
      if (!ok1 || !ok2) {
        check("spill.run_" + lay, false, err);
        return 1;
      }
      if (!vec_eq_bits(s_on.final_ac2, s_off.final_ac2) || !vec_eq_bits(s_on.final_cols, s_off.final_cols) ||
          std::memcmp(s_on.final_counts, s_off.final_counts, sizeof(s_on.final_counts)) != 0 || s_on.final_first_diag != s_off.final_first_diag) {
        ++parity_diffs;
      }
      if (!s_on.header.pre_guard_ok || !s_on.header.post_guard_ok || !s_off.header.pre_guard_ok || !s_off.header.post_guard_ok) ++guard_bad;
      if (s_on.header.generation != 42ull || s_on.header.step != g->it || s_on.header.iter != g->iter || s_on.header.sweep != g->sweep ||
          s_on.header.serial_rank != tk.rank || s_on.header.flags != tk.flags || s_on.header.idcmin != tk.idcmin || s_on.header.idcmax != tk.idcmax ||
          s_on.header.logical_id != 7 || s_on.header.resident_slot != 3 || s_on.header.compact_ordinal != 1) {
        ++header_bad;
      }

      // Compare single-pass phase snapshots against attested oracle savepoints BITWISE!
      std::vector<float> w;
      auto cmp_oracle = [&](const char* rec_name, const std::vector<swg::real>& got) {
        if (!sp.read_f32(*g->r.at(rec_name), &w, &err)) { ++oracle_phase_diffs; return; }
        if (w.size() != got.size() || std::memcmp(w.data(), got.data(), w.size() * 4) != 0) ++oracle_phase_diffs;
      };
      auto cmp_swmatr = [&](const char* rec_name, const std::vector<swg::real>& mat4) {
        if (!sp.read_f32(*g->r.at(rec_name), &w, &err)) { ++oracle_phase_diffs; return; }
        const size_t n = static_cast<size_t>(nb);
        const int32_t jidx[4] = {jmatr, jmatd, jmatl, jmatu};
        for (int m = 0; m < 4; ++m) {
          if (std::memcmp(mat4.data() + static_cast<size_t>(m) * n, w.data() + static_cast<size_t>(jidx[m] - 1) * n, n * 4) != 0)
            ++oracle_phase_diffs;
        }
      };
      // prep: ANYBIN + CAD
      {
        std::vector<int32_t> oany;
        if (!sp.read_i32(*g->r.at("pt.psel.ANYBIN"), &oany, &err)) { ++oracle_phase_diffs; }
        else {
          for (int32_t i = 0; i < nb; ++i) {
            const int32_t gbit = (s_on.prep_mask[static_cast<size_t>(i % mdc)] != 0.f) ? 1 : 0;
            const int32_t obit = oany[static_cast<size_t>(i)] != 0 ? 1 : 0;
            if (gbit != obit) ++oracle_phase_diffs;
          }
        }
        if (sp.read_f32(*g->r.at("pt.prosd.CAD"), &w, &err)) {
          const bool cz = (tk.flags & swg::kTCadZero) != 0;
          for (int32_t is = 0; is < msc; ++is)
            for (int32_t iddum = tk.idcmin - 1; iddum <= tk.idcmax + 1; ++iddum) {
              const int32_t id = ((iddum - 1 + mdc) % mdc + mdc) % mdc;
              const float cad = cz ? 0.f
                                   : s_on.prep_ca[static_cast<size_t>(is)] *
                                         (tab.esin[static_cast<size_t>(id)] * s_on.prep_cx[static_cast<size_t>(is)] -
                                          tab.ecos[static_cast<size_t>(id)] * s_on.prep_cy[static_cast<size_t>(is)]);
              if (std::memcmp(&cad, &w[static_cast<size_t>(is * mdc + id)], 4) != 0) ++oracle_phase_diffs;
            }
        } else {
          ++oracle_phase_diffs;
        }
      }
      if (p.predictor) cmp_oracle("pt.pred.AC2", s_on.pred_ac2);
      cmp_oracle("pt.intgrl.AC2", s_on.intgrl_ac2);
      {
        std::vector<float> ocomp;
        if (sp.read_f32(*g->r.at("pt.intgrl.COMPDA"), &ocomp, &err) && static_cast<int32_t>(ocomp.size()) == mcm) {
          for (int32_t cc = 0; cc < swg::kNumCols; ++cc) {
            if (cc == swg::kColQB) continue;
            if (std::memcmp(&s_on.intgrl_cols[static_cast<size_t>(cc)], &ocomp[static_cast<size_t>(jcol[cc] - 1)], 4) != 0)
              ++oracle_phase_diffs;
          }
        } else {
          ++oracle_phase_diffs;
        }
      }
      cmp_swmatr("pt.action.SWMATR", s_on.action_mat);
      cmp_swmatr("pt.solpre.SWMATR", s_on.solpre_mat);
      cmp_oracle("pt.solve.AC2", s_on.solve_ac2);
      cmp_oracle("pt.rescale.AC2", s_on.rescale_ac2);
      cmp_oracle("pt.exit.AC2", s_on.exit_ac2);
    }
  }
  check("spill." + backend + ".SpillPhase_equals_NoSpill_bitwise_dir_and_freq", parity_diffs == 0,
        "parity_diffs=" + std::to_string(parity_diffs));
  check("spill." + backend + ".oracle_single_pass_phase_snapshots_bitwise", oracle_phase_diffs == 0,
        "oracle_phase_diffs=" + std::to_string(oracle_phase_diffs));
  check("spill." + backend + ".header_metadata_and_pre_post_guards_ok", guard_bad == 0 && header_bad == 0,
        "guard_bad=" + std::to_string(guard_bad) + " header_bad=" + std::to_string(header_bad));

  // 2. Fail-first phase-output corruption, stale-input, and missing-handoff mutants!
  const TaskGroup* mg = first_pred ? first_pred : sample[0];
  swg::TTask mtk;
  swg::TParams mp;
  std::vector<swg::real> mac2, mac1, mcols;
  load_group_entry(*mg, &mtk, &mp, &mac2, &mac1, &mcols);

  // Pick a bin INSIDE the active direction sector so every phase touches it!
  const int32_t active_id = ((mtk.idcmin - 1 + mdc) % mdc + mdc) % mdc;
  const int32_t active_is = msc / 2;
  const int32_t active_bin = active_is * mdc + active_id;

  swg::SpillRunOptions base_opt;
  base_opt.backend = backend;
  base_opt.layout = "dir";
  base_opt.step = mg->it;
  base_opt.iter = mg->iter;
  base_opt.sweep = mg->sweep - 1;
  base_opt.spill = true;
  swg::SpillSnapshot ref_snap;
  swg::run_task_spill(in, tab, mtk, mp, mac2.data(), mac1.empty() ? nullptr : mac1.data(), mcols.data(), base_opt, &ref_snap, &err);

  // 2a. Corrupt each phase output and verify diff_spill_snapshots pinpoints THAT exact first phase!
  struct MutSpec {
    int32_t phase;
    const char* expect_phase;
    int32_t bin;
    float delta;
    int32_t zero;
    const char* name;
  };
  std::vector<MutSpec> muts;
  if (mp.predictor) muts.push_back({swg::phys::kPhasePred, "pred", active_bin, 1.0e-3f, 0, "mutant.corrupt_pred"});
  muts.push_back({swg::phys::kPhaseIntgrl, "intgrl", 0, 1.0e-3f, 0, "mutant.corrupt_intgrl"});
  muts.push_back({swg::phys::kPhaseAction, "action", active_bin, 1.0e-3f, 0, "mutant.corrupt_action"});
  muts.push_back({swg::phys::kPhaseSolpre, "solpre", active_bin, 1.0e-3f, 0, "mutant.corrupt_solpre"});
  muts.push_back({swg::phys::kPhaseSolve, "solve", active_bin, 1.0e-3f, 0, "mutant.corrupt_solve"});
  muts.push_back({swg::phys::kPhaseRescale, "rescale", active_bin, 1.0e-3f, 0, "mutant.corrupt_rescale"});
  // Missing handoff words (zeroed ca at prep; zeroed ra at action)
  muts.push_back({swg::phys::kPhasePrep, "prep", active_is, 0.0f, 1, "mutant.missing_handoff_prep_ca"});
  muts.push_back({swg::phys::kPhaseAction, "action", active_bin, 0.0f, 1, "mutant.missing_handoff_action_ra"});

  for (const auto& ms : muts) {
    swg::SpillRunOptions mopt = base_opt;
    mopt.corrupt_phase = ms.phase;
    mopt.corrupt_bin = ms.bin;
    mopt.corrupt_delta = ms.delta;
    mopt.corrupt_zero = ms.zero;
    swg::SpillSnapshot msnap;
    const bool ok = swg::run_task_spill(in, tab, mtk, mp, mac2.data(), mac1.empty() ? nullptr : mac1.data(), mcols.data(), mopt, &msnap, &err);
    const swg::SpillDiffReport d = swg::diff_spill_snapshots(ref_snap, msnap);
    // Note: if prep_ca was already 0 (cadzero), perturb prep_ca with delta instead
    if (ms.phase == swg::phys::kPhasePrep && d.total_bit_diffs == 0) {
      mopt.corrupt_zero = 0;
      mopt.corrupt_delta = 1.0e-3f;
      swg::run_task_spill(in, tab, mtk, mp, mac2.data(), mac1.empty() ? nullptr : mac1.data(), mcols.data(), mopt, &msnap, &err);
      const swg::SpillDiffReport d2 = swg::diff_spill_snapshots(ref_snap, msnap);
      check(std::string(ms.name) + "." + backend, ok && d2.total_bit_diffs > 0 && d2.first_phase == ms.expect_phase,
            "first=" + d2.first_phase + "." + d2.first_field + " diffs=" + std::to_string(d2.total_bit_diffs));
    } else if (ms.phase == swg::phys::kPhaseAction && ms.zero && d.total_bit_diffs == 0) {
      // Find a non-zero ra bin in ref_snap so zeroing it is guaranteed non-equivalent!
      int32_t nz = active_bin;
      for (int32_t b = 0; b < nb; ++b)
        if (ref_snap.action_mat[static_cast<size_t>(b)] != 0.f) { nz = b; break; }
      mopt.corrupt_bin = nz;
      swg::run_task_spill(in, tab, mtk, mp, mac2.data(), mac1.empty() ? nullptr : mac1.data(), mcols.data(), mopt, &msnap, &err);
      const swg::SpillDiffReport d2 = swg::diff_spill_snapshots(ref_snap, msnap);
      check(std::string(ms.name) + "." + backend, ok && d2.total_bit_diffs > 0 && d2.first_phase == ms.expect_phase,
            "first=" + d2.first_phase + "." + d2.first_field + " diffs=" + std::to_string(d2.total_bit_diffs));
    } else {
      check(std::string(ms.name) + "." + backend, ok && d.total_bit_diffs > 0 && d.first_phase == ms.expect_phase,
            "first=" + d.first_phase + "." + d.first_field + " diffs=" + std::to_string(d.total_bit_diffs));
    }
  }

  // 2b. Stale-input mutant: perturb entry AC2 of own point / upwind point -> MUST fail at its exact first consuming phase!
  {
    std::vector<swg::real> stale_ac2 = mac2;
    const size_t k2 = static_cast<size_t>(mtk.k[1] - 1);
    stale_ac2[k2 * static_cast<size_t>(nb) + static_cast<size_t>(active_bin)] += 0.25f;
    swg::SpillSnapshot msnap;
    const bool ok = swg::run_task_spill(in, tab, mtk, mp, stale_ac2.data(), mac1.empty() ? nullptr : mac1.data(), mcols.data(), base_opt, &msnap, &err);
    const swg::SpillDiffReport d = swg::diff_spill_snapshots(ref_snap, msnap);
    const std::string expect = mp.predictor ? "pred" : "action";
    check("mutant.stale_upwind_input_fails_at_first_consuming_phase." + backend,
          ok && d.total_bit_diffs > 0 && d.first_phase == expect,
          "expected=" + expect + " got=" + d.first_phase + "." + d.first_field + " diffs=" + std::to_string(d.total_bit_diffs));
  }
  if (first_nopred) {
    swg::TTask tk2;
    swg::TParams p2;
    std::vector<swg::real> a2, a1, c2;
    load_group_entry(*first_nopred, &tk2, &p2, &a2, &a1, &c2);
    swg::SpillRunOptions opt2 = base_opt;
    opt2.step = first_nopred->it;
    opt2.iter = first_nopred->iter;
    opt2.sweep = first_nopred->sweep - 1;
    swg::SpillSnapshot ref2, stale2;
    swg::run_task_spill(in, tab, tk2, p2, a2.data(), a1.empty() ? nullptr : a1.data(), c2.data(), opt2, &ref2, &err);
    const int32_t aid = ((tk2.idcmin - 1 + mdc) % mdc + mdc) % mdc;
    const int32_t abin = (msc / 2) * mdc + aid;
    a2[static_cast<size_t>(tk2.k[1] - 1) * static_cast<size_t>(nb) + static_cast<size_t>(abin)] += 0.25f;
    const bool ok = swg::run_task_spill(in, tab, tk2, p2, a2.data(), a1.empty() ? nullptr : a1.data(), c2.data(), opt2, &stale2, &err);
    const swg::SpillDiffReport d = swg::diff_spill_snapshots(ref2, stale2);
    // When predictor == 0, upwind AC2 is first consumed in `action` (NOT prep or intgrl)!
    check("mutant.stale_upwind_nopred_fails_first_at_action." + backend,
          ok && d.total_bit_diffs > 0 && d.first_phase == "action",
          "got=" + d.first_phase + "." + d.first_field + " diffs=" + std::to_string(d.total_bit_diffs));
  }

  std::printf("test_tmpl_spill %s: %d checks, %d failures\n", backend.c_str(), g_checks, g_fails);
  if (!json_path.empty()) {
    const std::string doc = "{\"tool\":\"test_tmpl_spill\",\"backend\":" + jstr(backend) + ",\"checks\":" + std::to_string(g_checks) +
                            ",\"failed\":" + std::to_string(g_fails) + ",\"results\":[" + g_json + "]}\n";
    std::FILE* f = std::fopen(json_path.c_str(), "wb");
    if (f) {
      std::fwrite(doc.data(), 1, doc.size(), f);
      std::fclose(f);
    }
  }
  return g_fails == 0 ? 0 : 1;
}
