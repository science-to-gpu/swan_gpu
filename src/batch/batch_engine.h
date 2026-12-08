// Inverse-batch engine (lane m2-inverse-engine, ADR-0005 §§2.1-2.5, docs/CANAIRY_WAVES_HANDOFF.md §5): a resident
// batch of stationary coastal solves (the validated m1b coastal slice: SBOT IBOT=1, SSURF/FRABRE ISURF=1, SWSNL2
// IQUAD=2, ADDDIS, PHILIM) over one base deck (a dispatch-entry capsule of the hosted SWAN 41.51 front end), with
//   - G bathymetry/parameter groups (G = 1 .. B): BOTLEV (+ WLEV), PSURF(1..2) (alpha, gamma), PBOT(3) (cfjon);
//     update_group() rebuilds the depth-epoch tables of one group ON THE DEVICE from BOTLEV (batch_bathy.h) into a
//     spare table set and publishes it only when every event of the rebuild has an oracle fixture (fail closed);
//   - case slots (capacity B, no 64 cap) assigned to groups; init modes COLD (SWAN cold start: AC2 = 0 + the
//     boundary spectra), WARM / RESET_FROM (SWAN INIT HOTSTART, ICOND = 4: AC2 of a resident slot, boundary spectra
//     re-applied, cold entry columns, no SPREDT predictor, fresh INSAC/SWSTPC history);
//   - solve(): SWCOMP's iteration loop for the given slots at once (one launch per level for all groups), per-case
//     SWSTPC on the host (each case with its group's wet mask), per-case retirement, per-case receipt;
//   - zero-copy ROI views (SwgRoiState) for swg_roi_extract: AC2 in place, [dep2, qb, dsxs, ubot] gathered per slot.
// Entry-state semantics measured on the oracle front end (tests/batch/batch_capdiff.cpp, docs/measurements/M2_INVERSE.md):
// a cold entry is +0 except the BGRIDP boundary rows; an INIT HOTSTART entry is the hotfile AC2 with exactly the
// boundary rows re-applied and the same COMPDA columns as the cold entry.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "batch/batch_exec.h"
#include "capsule/capsule.h"
#include "point/coastal_case.h"
#include "point/tsolve.h"
#include "roi/roi_capi.h"

namespace swg {
namespace batch {

enum : int32_t { kInitCold = 0, kInitWarm = 1, kInitResetFrom = 2 };
enum : int32_t { kRcConverged = 0, kRcMaxIter = 1, kRcFailed = 2 };

struct EngineConfig {
  std::string backend = "cpu";      // cpu | cuda
  int32_t capacity = 1;             // resident case slots
  int32_t ngroups = 1;              // bathymetry/parameter groups (1 .. capacity)
  std::string executor = "levels";  // unified executor (cuda: levels|graph|coop|queue; cpu: levels|serial|shuffled|topo)
  int32_t device = 0;
  uint64_t budget = 0;              // VRAM/host budget of the arena (0 = the free device memory / unbounded host)
  float wlev = 0.f;                 // WLEV of the base deck (SET LEVEL); verified: JDP2 == JBOTLV + WLEV bitwise
  int32_t mutant = 0;               // validation builds only (kBMut*)
  bool plan_only = false;           // create() stops after the arena plan: planned_bytes(), nothing allocated
};

struct GroupParams {
  float wlev = 0.f;
  float psurf1 = 0.f, psurf2 = 0.f;  // BREAKING CONSTANT alpha gamma (ISURF = 1)
  float cfjon = 0.f;                 // FRICTION JONSWAP cfjon (PBOT(3))
};

struct UpdateReport {
  bool accepted = false;
  std::string why;                   // refusal reason
  int32_t set = -1;                  // physical table set published
  int64_t cnt[kBNumCounters] = {};
  int64_t bnd_dry = 0;               // boundary rows on a dry point (no fixture: refused)
  double seconds = 0;
};

struct Receipt {
  int32_t slot = -1, group = -1, init_mode = 0, icond = 0;
  int32_t status = kRcFailed, iterations = 0, wet_points = 0;
  float accur_last = 0, max_dhs = 0, max_dtm = 0;
  int64_t intgrl_underflow = 0;     // events of the engine-covered SINTGRL arm (kBCoveredTransportArms)
  std::string why;                   // failed: the reason (fail closed: the result must not be used)
};

// Transport arms of kTUncovered that this engine covers with its own oracle fixture (branch asserted):
//   kTCntIntgrlUnderflow  SWAN 41.51 swancom1.ftn SINTGRL: ETOT > 0 but UB2 / AB2 not positive -> UBOT, TMBOT keep 0
//                         (src/phys/coastal_point.h:460-468). Fixture: scripts/gate_m2_inverse.sh oracle variants
//                         (tests/batch/gate_m2.py); the gate requires >= 1 compared case with the arm taken and
//                         0 AC2 / ROI (incl. Ubot) bit differences vs pristine serial SWAN 41.51. Same arm the
//                         wind/whitecapping slice covers (src/point/windcap_model.h kWCoveredTransportArms).
constexpr int32_t kBCoveredTransportArms[] = {kTCntIntgrlUnderflow};
constexpr int32_t kBNumCoveredTransportArms = 1;

class Engine {
 public:
  Engine();
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  bool create(const std::string& capsule_path, const EngineConfig& cfg, std::string* err);
  // group tables from BOTLEV: layout 0 = nodes [MYC][MXC] (ix fastest), 1 = compressed [MCGRD] (index k-1);
  // botlev == nullptr keeps the group's current BOTLEV (parameter-only update). Transactional.
  bool update_group(int32_t g, const float* botlev, int32_t layout, bool device_mem, const GroupParams& gp, UpdateReport* rep, std::string* err);
  bool assign(const int32_t* slots, const int32_t* groups, int32_t n, std::string* err);
  bool init(const int32_t* slots, int32_t n, int32_t mode, const int32_t* src, std::string* err);
  // boundary spectra of one slot ([nbnd][MDC*MSC] DirFast, BGRIDP row order); null = the base deck's spectra.
  // Applied at the slot's next init (the slot is disarmed; its AC2 state stays a valid WARM / RESET_FROM seed).
  bool set_boundary_rows(int32_t slot, const float* rows, std::string* err);
  // Boundary spectra of slot dst := the spectra slot src was last initialised with (cold finalist verification).
  // Refused when src's boundary changed since its last init (its applied spectra are no longer held).
  bool copy_boundary(int32_t dst, int32_t src, std::string* err);
  bool set_boundary(int32_t slot, const SwgNestBndDesc* d, std::string* err);
  bool solve(const int32_t* slots, int32_t n, Receipt* out, std::string* err);
  // AC2 [MCGRD][MDC*MSC] and COMPDA (MCGRD, MCMVAR) of a slot as the oracle holds them after the solve
  bool download(int32_t slot, float* ac2, float* compda, std::string* err);
  // Oracle check of update_bathymetry: group g's tables vs the dispatch-entry capsule of the same deck with that
  // bathymetry / parameters (SWAN's own COMPDA(:,JDP2), and build_tables / build_coastal_tables of that capsule):
  // mismatching words per table into `counts` (dep2, wet, kwave, cgo, sinh2, sbot, task_state) and `compared`.
  struct TableDiff {
    int64_t compared = 0, dep2 = 0, wet = 0, kwave = 0, cgo = 0, sinh2 = 0, sbot = 0, task_state = 0, sbot_on = 0, dry_tasks = 0;
  };
  bool compare_group_tables(int32_t g, const std::string& capsule_path, TableDiff* d, std::string* err);
  bool download_tables(int32_t g, std::vector<real>* dep2, std::vector<real>* kw, std::vector<real>* cg, std::vector<real>* s2,
                       std::vector<SbotEntry>* sbot, std::vector<TTaskState> ts[4], std::string* err);
  SwgRoiState roi_state() const;
  bool stream_wait(void* stream, std::string* err);
  bool reader_fence(void* stream, std::string* err);
  bool synchronize(std::string* err);
  BStats stats() const;

  const BPlan& plan() const { return plan_; }
  const CInput& input() const { return in_; }
  const Capsule& capsule() const { return cap_; }
  const TTables& tables() const { return tab_; }
  const CTables& ctables() const { return ct_; }
  const EngineConfig& config() const { return cfg_; }
  int32_t nbnd() const { return static_cast<int32_t>(plan_.bnd_k.size()); }
  bool solved(int32_t slot) const { return slot >= 0 && slot < cfg_.capacity && slot_solved_[static_cast<size_t>(slot)] != 0; }
  int32_t group_of(int32_t slot) const { return slot >= 0 && slot < cfg_.capacity ? slot_group_[static_cast<size_t>(slot)] : -1; }
  const GroupParams& group_params(int32_t g) const { return gparams_[static_cast<size_t>(g)]; }
  const GroupParams& base_params() const { return base_gp_; }
  // slot lifecycle: has_state = AC2 holds a valid SWAN state that may seed WARM / RESET_FROM (a completed solve, or a
  // WARM / RESET_FROM init); armed = init() since the slot's last assign / update of its group / set_boundary / solve
  // (solve() refuses an unarmed slot: never SPREDT on a stale AC2 / stale counters).
  bool has_state(int32_t slot) const { return slot >= 0 && slot < cfg_.capacity && slot_has_state_[static_cast<size_t>(slot)] != 0; }
  bool armed(int32_t slot) const { return slot >= 0 && slot < cfg_.capacity && slot_armed_[static_cast<size_t>(slot)] != 0; }
  const std::vector<TIterRecord>& log(int32_t slot) const { return log_[static_cast<size_t>(slot)]; }
  const std::string& build_report() const { return build_report_; }
  double self_check_seconds() const { return self_check_s_; }
  uint64_t planned_bytes() const { return planned_bytes_; }

 private:
  bool build_plan(std::string* err);
  bool self_check(std::string* err);
  bool publish_case_sets(std::string* err);

  EngineConfig cfg_;
  Capsule cap_;
  CInput in_;
  TTables tab_;
  CTables ct_;
  BPlan plan_;
  std::unique_ptr<BExec> ex_;
  std::vector<float> base_botlev_;           // [np] compressed (index k-1; slot 1 unused)
  // groups
  std::vector<int32_t> group_set_;           // [G] physical set of every group
  int32_t spare_set_ = 0;
  std::vector<GroupParams> gparams_;
  GroupParams base_gp_;
  std::vector<std::vector<uint8_t>> gwet_;   // [G][np] DEP2 > DEPMIN
  std::vector<float> dep2_tmp_;
  // slots
  std::vector<int32_t> slot_group_, slot_init_, slot_icond_, slot_solved_, slot_iters_;
  std::vector<int32_t> slot_has_state_, slot_armed_, slot_bnd_pending_;
  std::vector<int32_t> slot_hist_;  // the slot has run a solve (kBMutStaleHistory only)
  std::vector<uint8_t> visited_;
  std::vector<TConv> conv_;
  std::vector<std::vector<TIterRecord>> log_;
  std::vector<int32_t> case_set_host_;
  std::vector<real> mom_;
  std::vector<int32_t> act_, act_tmp_;
  uint32_t zero_mask_ = 0;
  std::string build_report_;
  double self_check_s_ = 0;
  uint64_t planned_bytes_ = 0;
  bool created_ = false;
};

}  // namespace batch
}  // namespace swg
