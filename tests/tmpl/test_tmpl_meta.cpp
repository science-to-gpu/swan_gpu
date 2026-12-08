// Phase metadata & conflict projection verification for src/phys/*.h (ADR-0006 §1).
// Verifies:
//   1. Every phase header declares complete per-effective-branch metadata (SWAN provenance,
//      AccessDecl[] with resolved reads/writes/alias_group/producer_epoch/producer_phase/requires_serial_rank,
//      ScratchDecl[] with residency LatencyTile vs BulkScratch and lifetime [first_phase..last_phase],
//      and publication point).
//   2. Alias resolution (specifically JPBOT -> COMPDA[k,ALIAS1] in SINTGRL).
//   3. Conflict consistency: projecting BranchMeta AccessDecl[] onto a sweep derives BSBT/SORDUP RAW
//      dependencies AND detects synthetic WAR and shared-state conflicts (which a single boolean
//      `reads_upwind` would miss!).
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "phys/transport_point.h"
#include "sched/sched.h"

namespace {

int g_checks = 0, g_fails = 0;

void check(bool cond, const std::string& name, const std::string& detail = "") {
  ++g_checks;
  if (!cond) {
    ++g_fails;
    std::fprintf(stderr, "FAIL %-56s %s\n", name.c_str(), detail.c_str());
  }
}

struct ProjSummary {
  int64_t raw = 0, war = 0, waw = 0;
  int64_t shared_state_conflicts = 0;
};

ProjSummary project_conflicts(const std::vector<swg::phys::BranchMeta>& active_branches, bool include_synthetic_war,
                              bool include_synthetic_shared_rw) {
  using namespace swg;
  using namespace swg::phys;
  bool reads_u23 = false, reads_u67 = false, writes_own = false;
  for (const auto& b : active_branches) {
    for (int32_t i = 0; i < b.n_accesses; ++i) {
      const AccessDecl& a = b.accesses[i];
      if (!a.resource) continue;
      if (a.is_read && a.requires_serial_rank) {
        if (std::strstr(a.resource, "upwind2") || std::strstr(a.resource, "upwind3") || std::strstr(a.resource, "upwind23")) reads_u23 = true;
        if (std::strstr(a.resource, "upwind6") || std::strstr(a.resource, "upwind7") || std::strstr(a.resource, "upwind67")) reads_u67 = true;
      }
      if (a.is_write && std::strstr(a.resource, "AC2.own")) writes_own = true;
    }
  }
  const int32_t mxc = 4, myc = 4;
  std::vector<int32_t> kg(static_cast<size_t>(mxc * myc));
  for (int32_t i = 0; i < mxc * myc; ++i) kg[static_cast<size_t>(i)] = i + 2;
  sched::StructGrid g;
  g.mxc = mxc;
  g.myc = myc;
  g.mcgrd = mxc * myc + 1;
  g.kgrpnt = kg.data();
  const sched::SweepBounds b = sched::serial_sweep_bounds(mxc, myc, false, false, 1);
  const sched::Visitation vis = sched::serial_visitation(g, b);

  std::vector<sched::Access> trace;
  const int32_t kSharedLoc = 99999;
  for (size_t ti = 0; ti < vis.tasks.size(); ++ti) {
    const auto& tk = vis.tasks[ti];
    const int32_t idx = static_cast<int32_t>(ti);
    auto add_pt = [&](int32_t ix, int32_t iy, int32_t mode) {
      const int32_t k = sched::stencil_point(g, ix, iy);
      if (k > 1 && k != tk.k) trace.push_back({idx, mode, 0, k});
    };
    if (reads_u23) {
      add_pt(tk.ix + b.ksx, tk.iy, sched::kRead);
      add_pt(tk.ix, tk.iy + b.ksy, sched::kRead);
    }
    if (reads_u67) {
      add_pt(tk.ix + 2 * b.ksx, tk.iy, sched::kRead);
      add_pt(tk.ix, tk.iy + 2 * b.ksy, sched::kRead);
    }
    if (include_synthetic_war) {
      add_pt(tk.ix - b.ksx, tk.iy, sched::kRead);
      add_pt(tk.ix, tk.iy - b.ksy, sched::kRead);
    }
    if (include_synthetic_shared_rw) {
      trace.push_back({idx, sched::kRead, 99, kSharedLoc});
      trace.push_back({idx, sched::kWrite, 99, kSharedLoc});
    }
    if (writes_own) trace.push_back({idx, sched::kWrite, 0, tk.k});
  }
  const auto conf = sched::derive_conflicts(trace);
  ProjSummary s;
  for (const auto& c : conf) {
    if (c.array == 99) ++s.shared_state_conflicts;
    else if (c.kind == sched::kRAW) ++s.raw;
    else if (c.kind == sched::kWAR) ++s.war;
    else ++s.waw;
  }
  return s;
}

}  // namespace

int main() {
  using namespace swg::phys;
  const auto branches = all_transport_branches();
  check(branches.size() >= 10, "meta.has_all_transport_branches", "count=" + std::to_string(branches.size()));

  std::set<int32_t> phases_seen;
  bool has_jpbot_alias = false;
  bool has_latency_tile = false;
  bool has_bulk_scratch = false;
  bool has_sordup_u67 = false;
  bool has_bsbt_u23 = false;
  bool has_pred_u23 = false;

  for (const auto& b : branches) {
    const std::string tag = std::string("branch.") + (b.branch_name ? b.branch_name : "<null>");
    check(b.phase_id >= kPhasePred && b.phase_id <= kPhasePrep, tag + ".valid_phase_id");
    check(b.phase_name != nullptr && std::strlen(b.phase_name) > 0, tag + ".non_empty_phase_name");
    check(b.branch_name != nullptr && std::strlen(b.branch_name) > 0, tag + ".non_empty_branch_name");
    check(b.provenance != nullptr && std::strstr(b.provenance, "swan") != nullptr && std::strchr(b.provenance, ':') != nullptr,
          tag + ".swan_provenance", b.provenance ? b.provenance : "");
    check(b.accesses != nullptr && b.n_accesses > 0, tag + ".has_access_decls");
    for (int32_t i = 0; i < b.n_accesses; ++i) {
      const AccessDecl& a = b.accesses[i];
      check(a.resource != nullptr && std::strlen(a.resource) > 0, tag + ".access_resource");
      check(a.alias_group != nullptr && std::strlen(a.alias_group) > 0, tag + ".access_alias_group");
      check(a.is_read || a.is_write, tag + ".access_mode");
      if (a.producer_epoch == EpochKind::kSameVisit) {
        check(a.producer_phase >= kPhasePred && a.producer_phase <= kPhasePrep &&
                  phase_exec_order(a.producer_phase) <= phase_exec_order(b.phase_id),
              tag + ".same_visit_producer_order", std::string(a.resource) + " prod=" + phase_name(a.producer_phase));
      }
      if (a.alias_group && (std::strstr(a.alias_group, "ALIAS1") || std::strstr(a.alias_group, "JPBOT"))) has_jpbot_alias = true;
      if (a.is_read && a.requires_serial_rank && a.resource) {
        if (b.phase_id == kPhaseAction && (std::strstr(a.resource, "upwind6") || std::strstr(a.resource, "upwind7") || std::strstr(a.resource, "upwind67")))
          has_sordup_u67 = true;
        if (b.phase_id == kPhaseAction && (std::strstr(a.resource, "upwind2") || std::strstr(a.resource, "upwind3") || std::strstr(a.resource, "upwind23")))
          has_bsbt_u23 = true;
        if (b.phase_id == kPhasePred && (std::strstr(a.resource, "upwind2") || std::strstr(a.resource, "upwind3") || std::strstr(a.resource, "upwind23")))
          has_pred_u23 = true;
      }
    }
    for (int32_t i = 0; i < b.n_scratch; ++i) {
      const ScratchDecl& sc = b.scratch[i];
      check(sc.buffer != nullptr && std::strlen(sc.buffer) > 0, tag + ".scratch_name");
      check(sc.residency == ResidencyClass::kLatencyTile || sc.residency == ResidencyClass::kBulkScratch, tag + ".scratch_residency");
      check(phase_exec_order(sc.first_phase) <= phase_exec_order(sc.last_phase), tag + ".scratch_lifetime_order",
            std::string(sc.buffer) + " " + phase_name(sc.first_phase) + ".." + phase_name(sc.last_phase));
      if (sc.residency == ResidencyClass::kLatencyTile) has_latency_tile = true;
      if (sc.residency == ResidencyClass::kBulkScratch) has_bulk_scratch = true;
    }
    phases_seen.insert(b.phase_id);
  }

  for (int32_t ph : {kPhasePrep, kPhasePred, kPhaseIntgrl, kPhaseAction, kPhaseSolpre, kPhaseSolve, kPhaseRescale}) {
    check(phases_seen.count(ph) == 1, std::string("meta.covers_phase_") + phase_name(ph));
  }
  check(has_jpbot_alias, "meta.declares_JPBOT_col1_alias");
  check(has_latency_tile && has_bulk_scratch, "meta.distinguishes_LatencyTile_and_BulkScratch");
  check(has_bsbt_u23 && has_sordup_u67 && has_pred_u23, "meta.declares_upwind23_and_upwind67_reads");

  // Conflict consistency checks
  std::vector<BranchMeta> bsbt_only, sordup_all;
  for (const auto& b : branches) {
    if (!b.branch_name || std::strstr(b.branch_name, "sordup") == nullptr) bsbt_only.push_back(b);
    sordup_all.push_back(b);
  }
  const ProjSummary p_bsbt = project_conflicts(bsbt_only, false, false);
  const ProjSummary p_sordup = project_conflicts(sordup_all, false, false);
  const ProjSummary p_war = project_conflicts(bsbt_only, true, false);
  const ProjSummary p_shared = project_conflicts(bsbt_only, false, true);

  check(p_bsbt.raw > 0 && p_bsbt.war == 0 && p_bsbt.waw == 0 && p_bsbt.shared_state_conflicts == 0,
        "conflict.bsbt_has_only_upwind_RAW", "raw=" + std::to_string(p_bsbt.raw) + " war=" + std::to_string(p_bsbt.war));
  check(p_sordup.raw > p_bsbt.raw && p_sordup.war == 0, "conflict.sordup_adds_2hop_RAW_edges",
        "sordup_raw=" + std::to_string(p_sordup.raw) + " bsbt_raw=" + std::to_string(p_bsbt.raw));
  check(p_war.war > 0, "conflict.synthetic_downwind_read_caught_as_WAR", "war=" + std::to_string(p_war.war));
  check(p_shared.shared_state_conflicts > 0, "conflict.synthetic_unprivatized_state_caught",
        "shared=" + std::to_string(p_shared.shared_state_conflicts));

  std::printf("test_tmpl_meta: %d checks, %d failures\n", g_checks, g_fails);
  return g_fails == 0 ? 0 : 1;
}
