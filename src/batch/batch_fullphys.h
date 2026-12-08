// Full-physics inverse batch (lane m2-inverse-fullphys, ADR-0005 §§2.1-2.5): the merged M1-POS slice (SWIND5/PRECOR,
// SWCAP IWCAP=7, SBOT, FRABRE/SSURF, SWSNL2, SWDCTA OTF QTL2, spherical DSPHER; src/point/m1pos_*) driven as an
// inverse batch of stationary solves over one base deck (a dispatch-entry capsule of the hosted SWAN 41.51 front end).
//
// Design (VALIDATION engine: static library swgbatch_fp / swgbatch_fp_val, linked only into tests/batch/batch_fp_tool;
// NOT part of libswg_batch.so, whose create() keeps refusing every non-coastal deck — release isolation by linkage):
//   - G groups (1 .. B), slot -> group map fixed at create. Every group owns a COMPLETE M1-POS state built by the
//     same host code as a fresh hosted solve: COMPDA copy with JBOTLV := BOTLEV, JDP1 = JDP2 := BOTLEV + WLEV
//     (swanmain.ftn:5152-5172, bathy_depth), then load -> m1pos_admissible -> build_m1pos_tables. Every
//     depth-dependent table (KWAVE/CGO/SINH2 KSCIP1, SBOT, SSURF inputs, DCTA dep2 of the on-the-fly QTL2, the
//     SPROSD/SORDUP/BSBT task state, wet/dry, forcing-epoch dep2) is therefore REBUILT, never patched: invalidation
//     by construction, proven per group by fresh_compare() against the capsule of the variant deck.
//   - update_bathymetry() is staged: the new group is built completely and swapped in only when every step
//     succeeded. Any failure (out-of-range group / shape / non-finite / admission refusal / table-build failure /
//     allocation failure ANYWHERE in the update: host BOTLEV staging, nullptr reuse copy, device D2H staging, group and
//     table build — one try boundary, r2) leaves the live group, its tables and every slot's state byte-identical
//     (rollback = the live group is never touched; proven by group_crc / slot_crc before == after, which cover the task
//     geometry (SWGEOM / KCGRD) and the level schedule / conflict DAG of the 4 sweeps too).
//   - set_boundary checks slot range and the exact MDC / MSC / point count BEFORE swg_nestbnd_validate reads the deck's
//     spectral axes (r2).
//   - solve_tiled(): budget-driven tiles of max_cases(vram_cap) slots per (group, icond) partition (exact capacity of
//     m1pos_budget_bytes, no linear fit); tiling is an identity (SHA-256 of AC2 + ROI per slot, gate S8).
//   - Slot state = host snapshot of AC2 after its last solve. COLD = the capsule's cold entry AC2. WARM /
//     RESET_FROM = snapshot with the boundary rows of the cold entry re-applied, cold entry COMPDA columns, ICOND = 4
//     (no SPREDT predictor: m1pos_solve.cpp:178; no PRECOR: m1pos_case.cpp:759 / swancom1.ftn:1619) and fresh
//     INSAC/SWSTPC history (a new M1PosSolver per solve) — SWAN's INIT HOTSTART semantics, oracle-checked.
//   - solve(slots) runs one M1PosExec + M1PosSolver per (group, icond) partition with that partition's slots.
//   - Custom boundary (set_boundary / set_boundary_rows): per-slot boundary rows, applied to the cold entry (COLD and
//     cold_verify) and re-applied over the hot-start snapshot (WARM / RESET_FROM), kept until replaced.
//   - ROI (roi_extract): the merged swanout1-exact extractor (src/roi) on the slot's AC2 snapshot and the COMPDA
//     columns DEP2 / QB / DSXS / UBOT of its last solve (download_m1cols + M1PosSolver::materialize, as the hosted
//     session), all MXC*MYC nodes, all 12 SwgRoiQty.
//   - update_bathymetry accepts a CUDA device BOTLEV (staged D2H, then exactly the host path).
// Lane m2-inverse-fast (Fable review #3 §3a, R2, R4):
//   - Row gate (R2): create() runs evaluate_gate over the capsule's rank-0 integer / logical options + SLOT1.ZERO exactly as
//     swg_create (abi.cpp) and swg-serve (serve.cpp) do, BEFORE anything else is read: admit level from validation_hooks()
//     (release objects have no provider: gpu-validated only, SWG_ADMIT ignored; validation targets that link
//     src/abi/hooks_validation.cpp honour SWG_ADMIT=implemented). The prod cap and the SWG_VALIDATED_CUDA_ARCHS cap of
//     src/abi/gate.cpp (kValidatedCap) therefore apply to FullPhysEngine as to every other entry.
//   - Table epochs (R4): every group build (create / update_bathymetry) takes a fresh value of one engine-wide strictly
//     increasing counter (Group::table_epoch, covering every depth-dependent table: KWAVE / CGO / SINH2, cloc /
//     cgo_div_cloc, DCTA dep2 of the OTF QTL2, SBOT, task state + geometry). The engine keeps ONE executor (device tables
//     + arena) across solve calls when the next partition has the same (group, icond, ncase); the executor carries the
//     epoch of the tables it uploaded and fp_epoch_check(executor epoch, live group epoch) runs before every upload /
//     launch: a mismatch fails the partition closed (never a silent solve on stale tables). update_bathymetry drops the
//     cached executor of its group (gate mutant kFpMutNoExecInval skips that drop: the epoch check must catch it).
//   - Host RAM (P0-4: 3 AC2 copies per slot): the slot keeps ONE AC2 (its last solved state; the D2H goes straight into
//     it). The seed of COLD / WARM / RESET_FROM(self) is not stored: it is assembled at upload time from the base cold
//     entry / the slot's own snapshot + the boundary rows into one engine-wide staging buffer (all inputs are frozen while
//     the slot is armed: set_boundary / update_bathymetry / solve disarm it). Only RESET_FROM another slot copies the
//     source snapshot at init (its source may be re-solved before this slot is). host_bytes_per_slot() is exact.
// Cost: one host table build per group update (host CPU; no device work); one executor arena per solve partition
// (allocated before the iteration loop, freed after); per slot and solve one D2H of AC2 and one D2H of the
// ncols_dev device columns (4 x MCGRD floats kept). Device BOTLEV: one D2H of MCGRD floats per update. ROI (validation):
// host extraction, or a device copy of the snapshot (allocated per call) for the CUDA extractor. Nothing is added
// inside the iteration loop beyond M1PosSolver itself.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "point/m1pos_case.h"
#include "point/m1pos_exec.h"
#include "point/m1pos_solve.h"
#include "roi/roi_capi.h"

namespace swg {
namespace batch {

// Validation-only mutants (compiled only with SWG_BATCH_FP_MUTANTS=1, swgbatch_fp_val); release objects refuse
// mutant != 0 at create.
enum : int32_t {
  kFpMutNone = 0,
  kFpMutStaleDcta = 1,     // update keeps the previous group's depth vector in the M1-POS tables (DCTA OTF QTL2 dep2)
  kFpMutNoRollback = 2,    // update writes BOTLEV/DEP2 into the live group before validating (no staging)
  kFpMutStalePrecor = 3,   // WARM keeps the cold PRECOR flag (iteration-1 IWIND=2 / no WCAP / IQUAD overrides)
  kFpMutStaleIcond = 4,    // WARM/RESET_FROM solved with the cold ICOND (SPREDT predictor applied to the seed)
  kFpMutGroupMap = 5,      // slot -> group map shifted by one group (G > 1)
  kFpMutColdBaseBnd = 6,   // COLD init (cold_verify) silently reverts a custom boundary to the base capsule's rows
  kFpMutStaleGeom = 7,     // update keeps the previous group's task geometry (SWGEOM rdx/rdy, KCGRD) of the 4 sweeps
  kFpMutNoExecInval = 8,   // update keeps the cached executor (device tables of the previous epoch): R4 stale-table mutant
  kFpNumMutants = 9
};
enum : int32_t { kFpInitCold = 0, kFpInitWarm = 1, kFpInitResetFrom = 2 };
enum : int32_t { kFpConverged = 0, kFpMaxIter = 1, kFpFailed = 2 };

struct FpConfig {
  std::string backend = "cpu";      // cpu | cuda
  std::string executor = "levels";  // M1PosExec executor (cuda: levels|graph|coop|queue; cpu: levels)
  std::string mapping;              // cuda: cta|warp|hybrid; empty = per partition fp_default_mapping(backend, executor, ncase)
  int32_t capacity = 1;
  int32_t ngroups = 1;
  std::vector<int32_t> slot_group;  // [capacity]; empty = slot % ngroups
  float wlev = 0.f;                 // SET LEVEL of the base deck
  int32_t mutant = 0;
};

struct FpReceipt {
  int32_t slot = -1, group = -1, icond = 0, status = kFpFailed, iterations = 0;
  float accur_last = 0;
  std::vector<float> accur;  // SWAN accuracy log (percentage of accurate wet points per iteration)
  uint64_t arena_bytes = 0, budget_bytes = 0;
  std::string why;
};

bool fp_mutants_compiled();
// Device BOTLEV staging (batch_fp_dev.cpp): CUDA builds check that p is device memory (cudaPointerGetAttributes) and
// copy n floats D2H into *host; builds without CUDA refuse. Never called inside a solve.
bool fp_stage_device_botlev(const float* p, int64_t n, std::vector<float>* host, std::string* err);
bool fp_have_cuda();
// Default instance mapping of one solve partition of ncase cases (lane m2-inverse-fast pair test, sm_61; see .cpp)
std::string fp_default_mapping(const std::string& backend, const std::string& executor, int32_t ncase);
// R4: the executor's table epoch must equal the live group's (fail closed otherwise; *err names both epochs)
bool fp_epoch_check(uint64_t executor_epoch, uint64_t group_epoch, std::string* err);
// R2: feature-row gate of a base deck (rank-0 integer / logical options + SLOT1.ZERO of the capsule, evaluate_gate). Admit
// level: gpu-implemented only when a validation-hooks provider is linked and SWG_ADMIT=implemented. *admission =
// "gpu-validated" | "gpu-implemented" when admitted.
bool fp_row_gate(const Capsule& cap, std::string* admission, std::string* err);

// ROI of one slot: all 12 SwgRoiQty columns per computational-grid node (node = ix + iy*MXC), extracted by the merged
// swanout1-exact extractor (src/roi, unchanged) from the slot's AC2 + COMPDA columns (DEP2 / QB / DSXS / UBOT) of its
// last solve. A quantity whose COMPDA column the deck did not allocate (index <= 1: SWAN aliases column 1) is not
// requested (requested[q] = 0, values 0xFFFFFFFF); DISSURF without a JDSXS column delivers OVEXCV as SWAN does.
struct FpRoi {
  std::vector<float> values;      // [MXC*MYC][SWG_ROI_NQTY]
  std::vector<uint8_t> wet;       // [MXC*MYC]
  int32_t requested[SWG_ROI_NQTY] = {};
  int32_t nodes = 0, nwet = 0, bnaut = 0, inrhog = 0;
  SwgRoiCounters counters{};
};

struct FpTiling {
  int32_t tiles = 0;                  // solves issued
  std::vector<int32_t> tile_size;     // per (group, icond) partition, in first-appearance order
  uint64_t max_tile_budget = 0;       // largest executor budget of one tile (<= the VRAM cap)
};

class FullPhysEngine {
 public:
  FullPhysEngine();
  ~FullPhysEngine();
  // (the cached ROI plans are destroyed with the engine)
  FullPhysEngine(const FullPhysEngine&) = delete;
  FullPhysEngine& operator=(const FullPhysEngine&) = delete;

  bool create(const std::string& capsule_path, const FpConfig& cfg, std::string* err);
  const std::string& admission() const { return admission_; }  // R2 gate result of create
  const std::string& mapping() const { return mapping_; }       // instance mapping ("auto" = fp_default_mapping per partition)
  uint64_t table_epoch(int32_t g) const;                         // R4: epoch of group g's tables (0: no group)
  // Host RAM (exact, bytes): per slot = one AC2 snapshot + 4 ROI columns + the custom boundary rows (RESET_FROM another
  // slot adds one AC2 seed copy until its solve); fixed = the engine-wide upload staging buffer (one AC2)
  uint64_t host_bytes_per_slot() const;
  uint64_t host_bytes_fixed() const;
  void release_executor();  // frees the cached executor (device arena + tables) now
  int64_t executor_reuses() const { return exec_reuses_; }
  // botlev: compressed [MCGRD] (index k-1, slot 1 ignored); nullptr keeps the group's CURRENT BOTLEV (WLEV-only update).
  // botlev_is_device: botlev is CUDA device memory (staged D2H before any validation; refused when it is not device
  // memory or the build has no CUDA). Every refusal leaves the live group, its tables and every slot unchanged.
  bool update_bathymetry(int32_t g, const float* botlev, int64_t n, float wlev, std::string* err, bool botlev_is_device = false);
  // Spatially variable bottom friction (lane m3-varcf-b2, canAIry_waves ABI (f) sand vs volcanic reef): frcoef = the new
  // FRCOEF field [MCGRD] (index k-1, slot 1 ignored: it keeps the deck's value) — Collins cfw (IBOT 2) or Madsen kn [m]
  // (IBOT 3), written like SWAN 41.51 swanmain.ftn:5216-5219 into COMPDA(:,JFRC2) AND COMPDA(:,JFRC3); read by SBOT
  // swancom2.ftn:342-357. Only a base deck with VARFR and IBOT 2/3
  // has the plane (refused otherwise). The group is rebuilt exactly like update_bathymetry (staged, its CURRENT bathymetry
  // and WLEV kept, m1pos_admissible + build_m1pos_tables, a fresh R4 table epoch, the cached executor of the group dropped,
  // the group's slots disarmed); every refusal (range / shape / non-finite / device staging / allocation / admission /
  // table build) leaves the live group, its tables and every slot unchanged. frcoef_is_device: CUDA device memory, staged
  // D2H (one copy of MCGRD floats) before any check. Cost: one host table build; no device work.
  bool update_friction(int32_t g, const float* frcoef, int64_t n, std::string* err, bool frcoef_is_device = false);
  bool has_friction_plane() const;  // the base deck reads FRCOEF (VARFR with IBOT 2/3)
  // Boundary spectra of one slot: rows [nbnd][MDC*MSC] (SWAN AC2 order, distinct BGRIDP rows in list order); nullptr =
  // the base deck's rows. Kept across WARM / RESET_FROM / COLD (cold_verify) until replaced; the slot must be re-armed
  // (init) afterwards. Refused (slot unchanged): wrong slot, non-finite or negative action, cold entry AC2 not +0
  // outside the boundary rows (a custom boundary could not be the deck's own cold entry).
  bool set_boundary_rows(int32_t slot, const float* rows, int64_t n, std::string* err);
  // Validated ingestion (SwgNestBndDesc, src/roi swg_nestbnd_validate): one spectrum per boundary row at exactly that
  // row's grid point (problem coordinates bitwise), on the deck's own spectral axes.
  bool set_boundary(int32_t slot, const SwgNestBndDesc* d, std::string* err);
  int32_t nbnd() const { return static_cast<int32_t>(bnd_k_.size()); }
  const std::vector<int32_t>& bnd_k() const { return bnd_k_; }  // 0-based compressed index k-1 of every boundary row
  const float* base_boundary_row(int32_t i) const;               // the base deck's cold entry row i
  // grid point (problem coordinates) of boundary row i
  void boundary_xy(int32_t i, float* x, float* y) const;
  // ROI of a solved slot (roi_backend SWG_ROI_BACKEND_CPU on the host snapshot, or _CUDA on a device copy of it).
  // bnaut: 0 Cartesian / 1 nautical; refused when the capsule exports BNAUT and it differs. inrhog: SET INRHOG.
  bool roi_extract(int32_t slot, int32_t roi_backend, int32_t bnaut, int32_t inrhog, FpRoi* out, std::string* err) const;
  bool init(int32_t slot, int32_t mode, int32_t src, std::string* err);
  bool solve(const int32_t* slots, int32_t n, FpReceipt* out, std::string* err);
  bool download(int32_t slot, std::vector<float>* ac2, std::string* err) const;
  // zero-copy view of a solved slot's AC2 snapshot (valid until the slot's next solve / init); nullptr = no solved state
  const float* state_view(int32_t slot, int64_t* n) const;
  // CRC32 of every byte of a group's state: COMPDA copy, BOTLEV, WLEV, all depth/forcing tables, task state, task geometry
  // (SWGEOM) and the level schedule / conflict DAG of the 4 sweeps
  uint32_t group_crc(int32_t g) const;
  uint32_t slot_crc(int32_t slot) const;  // AC2 snapshot + seed + custom boundary + ROI columns + flags
  // Tables of group g vs a FRESH build from another capsule (the hosted front end with that bathymetry): mismatching
  // words per table family; compared = words compared.
  struct FreshDiff {
    int64_t compared = 0, compda = 0, dep2 = 0, kwave = 0, cgo = 0, sinh2 = 0, sbot = 0, task_state = 0, forcing = 0, other = 0;
    int64_t geom = 0;  // task geometry (SWGEOM / KCGRD) + level schedule + conflict DAG words / tasks that differ
    std::string first;
  };
  bool fresh_compare(int32_t g, const std::string& capsule_path, FreshDiff* d, std::string* err) const;
  // Any capsule's BOTLEV (JBOTLV column) [MCGRD]
  static bool capsule_botlev(const std::string& capsule_path, std::vector<float>* bot, std::string* err);
  // Any VARFR capsule's FRCOEF (COMPDA(:,JFRC2) column) [MCGRD]; refused when the capsule has no exported JFRC2 plane
  static bool capsule_frcoef(const std::string& capsule_path, std::vector<float>* frc, std::string* err);
  // Exact executor budget of one solve partition of n slots of group g (m1pos_budget_bytes of that group's tables)
  uint64_t budget_bytes(int32_t n, int32_t g = 0) const;
  // Exact capacity of the budget function: the largest n <= nmax with budget_bytes(n, g) <= vram_cap (0: not even one
  // case fits; -1: the budget function is not monotone at the boundary — refused)
  int32_t max_cases(uint64_t vram_cap, int32_t g = 0, int32_t nmax = 1 << 20) const;
  // Budget-driven tiling: each (group, icond) partition of slots[] is solved in tiles of max_cases(vram_cap) slots (request
  // order kept); vram_cap = 0 = one tile per partition. out[i] belongs to slots[i].
  bool solve_tiled(const int32_t* slots, int32_t n, uint64_t vram_cap, FpReceipt* out, FpTiling* tiling, std::string* err);

  int32_t capacity() const { return cfg_.capacity; }
  const std::string& backend() const { return cfg_.backend; }
  int32_t mdc() const { return base_in_.t.mdc; }
  int32_t msc() const { return base_in_.t.msc; }
  const float* spcsig() const { return base_in_.t.spcsig; }
  std::vector<float> spcdir1() const { return std::vector<float>(base_in_.t.spcdir, base_in_.t.spcdir + base_in_.t.mdc); }
  int32_t ngroups() const { return cfg_.ngroups; }
  int32_t mcgrd() const;
  int32_t nbins() const;
  int32_t itermx() const;
  int32_t group_of(int32_t s) const { return slot_group_[static_cast<size_t>(s)]; }
  bool has_state(int32_t s) const { return slot_has_state_[static_cast<size_t>(s)] != 0; }
  std::string mode_name() const;

  struct Group;
  struct ExecCache;

 private:
  // frcoef: the group's FRCOEF field (nullptr or empty = the base deck's COMPDA(:,JFRC2))
  bool build_group(const std::vector<float>& botlev, float wlev, const std::vector<float>* frcoef, const Group* prev,
                   std::unique_ptr<Group>* out, std::string* err) const;
  void publish_group(int32_t g, std::unique_ptr<Group> fresh);  // R4 epoch + swap + executor drop + disarm (noexcept path)
  bool set_boundary_checked(int32_t slot, const SwgNestBndDesc* d, std::string* err);  // slot / shape already checked
  bool init_impl(int32_t slot, int32_t mode, int32_t src, std::string* err);
  bool solve_impl(const int32_t* slots, int32_t n, FpReceipt* out, std::string* err);
  uint64_t tab_budget(const M1PosTables& tab, int32_t n) const;
  // staging half of update_bathymetry (may throw std::bad_alloc: the caller's try is the rollback boundary)
  bool update_stage(int32_t g, const std::vector<float>& bot, float wlev, std::unique_ptr<Group>* fresh, std::string* err);

  FpConfig cfg_;
  Capsule cap_;
  M1PosInput base_in_;
  std::vector<float> base_botlev_;
  std::vector<int32_t> bnd_k_;
  std::vector<int32_t> knode_;  // compressed k-1 -> node ix + iy*MXC (regular grid: one-to-one), -1 for slot 1
  int32_t jbotlv_ = 0, jdp3_ = 0;
  std::vector<std::unique_ptr<Group>> groups_;
  std::vector<int32_t> slot_group_, slot_has_state_, slot_armed_, slot_icond_;
  std::vector<std::vector<float>> slot_ac2_;   // snapshot after the last solve
  std::vector<std::vector<float>> slot_seed_;  // RESET_FROM another slot only: the copied source snapshot (+ rows)
  std::vector<int32_t> slot_seed_kind_;        // kSeed* of the armed init (lazy seeds: see the header comment)
  std::vector<std::vector<float>> slot_bnd_;   // custom boundary rows [nbnd][nb] (empty = the base deck's)
  std::vector<std::vector<float>> slot_cols_;  // [4][MCGRD] DEP2, QB, DSXS, UBOT of the slot's last solve (ROI)
  int32_t jdsxs_ = 0, have_bnaut_ = 0, cap_bnaut_ = 0;
  float rho_ = 0.f, dnorth_ = 0.f, alpc_ = 0.f;
  bool cold_zero_outside_ = false;
  mutable SwgRoiPlan* roi_plan_[2] = {nullptr, nullptr};  // [cpu, cuda] capacity-1 plans, all nodes, created lazily
  mutable int32_t roi_plan_key_[2][2] = {{-1, -1}, {-1, -1}};  // (bnaut, inrhog) of each plan             // cold entry AC2 is +0 outside the boundary rows (measured at create)
  bool created_ = false;
  std::string admission_, mapping_;
  uint64_t epoch_counter_ = 0;                // last table epoch handed out (strictly increasing)
  std::unique_ptr<ExecCache> exec_cache_;     // at most ONE live executor (VRAM: one arena at a time, as before)
  int64_t exec_reuses_ = 0;
  std::vector<float> upload_buf_;             // engine-wide seed staging buffer (one AC2)
  bool seed_ptr(size_t s, const float** p, std::string* err);  // seed of an armed slot (lazy assembly into upload_buf_)
};

}  // namespace batch
}  // namespace swg
