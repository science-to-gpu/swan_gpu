// Backend interface of the inverse-batch engine (lane m2-inverse-engine): one arena per engine (allocated once at
// create, nothing allocated afterwards), resident case slots, G+1 physical table sets (one spare: an update is
// computed into the spare and published only when accepted), the grouped coastal executor and the
// update_bathymetry kernels. Implementations: batch_cpu.cpp (host memory, CpuExecutor) and batch_cuda.cu (device
// memory, CudaExecutor, legacy default stream; consumers order themselves with stream_wait / reader_fence).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "batch/batch_bathy.h"
#include "core/executor.h"
#include "point/coastal_model.h"
#include "point/tmodel.h"
#include "roi/roi_capi.h"

namespace swg {
namespace batch {

// size_t of a non-negative index/extent (all engine extents are validated >= 0 at create)
inline size_t U(int64_t v) { return static_cast<size_t>(v); }

// Validation-only mutants (compiled into swgbatch_val only; release builds refuse mutant != 0 at create).
enum : int32_t {
  kBMutNone = 0,
  kBMutKscipCoef = 1,    // KSCIP1 intermediate arm: 0.666 -> 0.6661 (device tables)
  kBMutDryEq = 2,        // dry test DEP2 <= DEPMIN evaluated as DEP2 < DEPMIN (task state)
  kBMutStaleState = 3,   // update_bathymetry keeps the task state of the base set (no rewetting rebuild)
  kBMutStaleHistory = 4, // warm start keeps the SWSTPC history of the previous solve (no INSAC/SWSTPC reset)
  kBMutBaseGamma = 5,    // grouped point ignores the per-set PSURF and uses the base parameters
  kBMutRoiSwap = 6,      // ROI gather writes UBOT into the QB column
  kBMutBoundaryShift = 7,// boundary ingestion writes every spectrum one boundary point further
  kBNumMutants = 8
};

struct BPlan {
  int32_t cap = 0, nsets = 0, np = 0, mdc = 0, msc = 0, nb = 0, nx = 0, mxc = 0, myc = 0;
  int32_t ntasks[4] = {0, 0, 0, 0};
  const SweepSchedule* sched = nullptr;  // [4] (borrowed until destroy)
  std::vector<TTaskGeom> geom[4];        // level order, full SWGEOM metrics (rewetting-safe)
  std::vector<BTaskGeo> bgeo[4];         // level order
  std::vector<TTaskState> base_state[4]; // base deck's task state (kBMutStaleState only; empty otherwise)
  std::vector<real> spec;                // spcsig[msc], sigpow[3][msc], ecos[mdc], esin[mdc]
  std::vector<real> af11;
  std::vector<int32_t> knode;            // [np] node (ix + iy*MXC, 0-based) of compressed point k (index k-1); -1 for slot 1
  std::vector<real> base_cols;           // [kNumCols][np] entry columns of a cold solve
  std::vector<int32_t> bnd_k;            // boundary rows (0-based k) in BGRIDP order
  std::vector<real> base_bnd;            // [nbnd][nb] entry spectra of the boundary rows (DirFast)
  CParams cp{};
  TParams tp{};
  int32_t ws_reals = 0;
  int32_t ibot = 0;
  float grav = 0, depmin = 0, dep_slot1 = 0;
  BTaskParams btp{};
  int32_t ncolumn_roi = 4;               // dep2, qb, dsxs, ubot
  int32_t qb_valid = 0, dsxs_slot = -1;  // ISURF = 1 computes QB; ADDDIS slot of JDSXS (-1: not computed)
  std::string executor = "levels", mapping = "cta";
  int32_t device = 0;
  uint64_t budget = 0;
  bool plan_only = false;  // create() reserves the arena regions and stops (planned bytes, no allocation)
  int32_t mutant = 0;
};

struct BStats {
  uint64_t arena_bytes = 0, arena_allocations = 0;
  uint64_t launches = 0, aux_launches = 0, h2d = 0, h2d_bytes = 0, d2h = 0, d2h_bytes = 0, d2d = 0, d2d_bytes = 0;
  std::string device, arena_table;
};

class BExec {
 public:
  virtual ~BExec() = default;
  virtual bool create(const BPlan& p, std::string* err) = 0;
  // Tables of physical set `set` from BOTLEV: layout 0 = nodes [MYC][MXC] (ix fastest), 1 = compressed [MCGRD]
  // (index k-1; slot 1 ignored); device_mem: botlev is device memory (cuda backend only). Adds the events to cnt
  // and writes DEP2 of the set to dep2_host [np] (host wet mask of the convergence record). The set keeps its own
  // compressed BOTLEV ([np], index k-1, slot 1 = 0; set_botlev) so a parameter-only update can rebuild from it.
  virtual bool update_set(int32_t set, const float* botlev, int32_t layout, bool device_mem, float wlev, float cfbot, float psurf1,
                          float psurf2, int64_t cnt[kBNumCounters], float* dep2_host, std::string* err) = 0;
  virtual bool set_case_sets(const int32_t* case_set, std::string* err) = 0;  // [cap]
  // Compressed BOTLEV [np] the tables of `set` were built from (arena memory: host for cpu, device for cuda).
  virtual const float* set_botlev(int32_t set) const = 0;
  // Initial state of one slot: AC2 := 0 + its boundary rows (src < 0) or := AC2 of slot src (+ boundary rows
  // re-applied when reapply_bnd); columns := the cold entry columns; ADDDIS columns, counters := 0; ICOND.
  virtual bool load_case(int32_t slot, int32_t src, bool reapply_bnd, int32_t icond, std::string* err) = 0;
  // Boundary rows of a slot ([nbnd][nb] DirFast; null = the base rows); written into the slot's AC2 at its next load_case.
  virtual bool set_boundary(int32_t slot, const real* rows, std::string* err) = 0;
  // Boundary rows of slot dst := those of slot src (bitwise; device to device for cuda).
  virtual bool copy_boundary(int32_t dst, int32_t src, std::string* err) = 0;
  virtual bool set_active(const int32_t* slots, int32_t n, std::string* err) = 0;
  // per-iteration: parameters (predictor = ICOND /= 4 and iter == 1) and the zero list of the active cases
  virtual bool begin_iteration(int32_t iter, uint32_t zero_mask, std::string* err) = 0;
  virtual bool sweep(int s, std::string* err) = 0;
  virtual bool moments(real* out, std::string* err) = 0;  // [nactive][np][2] in active order
  virtual bool case_counters(int32_t slot, unsigned long long t[kTNumCounters], unsigned long long c[kCNumCounters], std::string* err) = 0;
  virtual bool gather_roi(const int32_t* slots, int32_t n, std::string* err) = 0;
  virtual bool download_case(int32_t slot, real* ac2, real* cols, real* xcols, std::string* err) = 0;
  virtual bool download_set(int32_t set, real* dep2, real* kw, real* cg, real* s2, SbotEntry* sbot, TTaskState* ts, std::string* err) = 0;
  virtual SwgRoiState views() const = 0;
  virtual bool stream_wait(void* stream, std::string* err) = 0;
  virtual bool reader_fence(void* stream, std::string* err) = 0;
  virtual bool synchronize(std::string* err) = 0;
  virtual BStats stats() const = 0;
  virtual const char* name() const = 0;
};

std::unique_ptr<BExec> make_bexec_cpu();
std::unique_ptr<BExec> make_bexec_cuda();  // nullptr without cuda
bool have_bexec_cuda();
// Mutants compiled in (validation builds of the engine: SWG_BATCH_MUTANTS=1)
bool batch_mutants_compiled();

// CPU update of one set (single-source point functions of batch_bathy.h); also the CUDA backend's reference.
// dep2/kw/cg/s2/sbot/ts are the set's arrays; psurf ignored here.
void update_set_cpu(const BPlan& p, const float* botlev, int32_t layout, float wlev, float cfbot, real* dep2, real* kw, real* cg, real* s2,
                    SbotEntry* sbot, TTaskState* const ts[4], int64_t cnt[kBNumCounters]);

}  // namespace batch
}  // namespace swg
