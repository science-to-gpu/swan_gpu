// swg-serve — persistent warm-context worker for parent → nest chains (lane m1b-canairy-serve).
//
// One process keeps the CUDA context, the parent grids, the extraction plans and their device buffers
// warm across any number of jobs. Protocol "swg-serve/1": one JSON object per line on stdin, one JSON
// object per line on stdout; bulk data never travels in JSON but through files the client names
// (typically /dev/shm), each declared with its exact byte count and CRC-32 and validated before use.
//
// Operations (unknown operations and unknown keys are refused):
//   hello                                   protocol, backend, device, build
//   load_parent  name capsule hotfile xoffs yoffs nautical [slots]
//                parent grid from the front end's capsule (KGRPNT, SPCSIG, DEP2…) and a base state
//                (AC2 from SWAN's hotfile) in state slot 0; `slots` (>=1) device state slots are
//                allocated here, once. The hotfile is bound to the capsule: OPTG, MXC, MYC, MSC, MDC,
//                KGRPNT equal and every coordinate / frequency / direction record bitwise equal to what
//                SWAN's BACKUP writes from the capsule's XCGRID+xoffs, YCGRID+yoffs, SPCSIG/PI2,
//                SPCDIR*180./PI (check_hotfile_binding); anything else is refused
//   load_state   parent slot ac2{path,bytes,crc32} dep2{path,bytes,crc32}   raw f32 state upload
//   derive_state parent from to ac2_scale dep2_shift   device-side test state (AC2*s, DEP2+d)
//   plan         name parent ngrid{xpn,ypn,alpn,xlenn,ylenn,mxn,myn}   NGRID plan + device buffers
//   extract      plan slot [job]             NESTOUT extraction → device-resident boundary + token
//   ingest       name (ascii{path} | binary{path,bytes,crc32}) [expect]   pre-transformed boundary
//                (canAIry_waves ABI req (d)) → validated → device-resident + token
//   handoff      token [expect] [fallback{ascii|binary}] [write_ascii] [write_binary] [digest]
//                the nest side: consumes the token (valid for ONE consumer, FINDINGS S13); a stale or
//                unknown token is never resolved to other data: with a fallback the boundary is
//                loaded fresh, without one the request fails
//   load_m1pos   name capsule [as_parent] [nautical] [executor] [mapping]
//                an M1-POS case from a capsule. Admitted ONLY through the hosted feature gate
//                (evaluate_gate over the capsule's options): a release build admits gpu-validated rows
//                only; a validation build (abi/hooks_validation.cpp linked: swg-serve_val) admits
//                gpu-implemented rows under SWG_ADMIT=implemented. No physics override keys: the reply
//                echoes the effective capsule values (XOFFS, YOFFS, CDCAP, TCOLL) and the admission level.
//                A name may not collide with an existing parent; as_parent binds the new parent to this
//                case by identity; its state slot is EMPTY until the first successful solve_m1pos.
//   solve_m1pos  name [extract_plan] [apply_token] [closed] [job]
//                cold solve; extract_plan must belong to the parent owned by this case (identity + size
//                checked before any device write or token consumption); the slot is filled only after
//                the solved state was uploaded into it, and emptied by a successful solve that does not
//                upload; a refused or failed solve leaves the published slot intact. A solver-owned parent
//                refuses load_state / derive_state (it holds only state its own solve produced).
//   load_p4      name parents[B] nests[B] ngrid{...} [closed] [parent_tile] [nest_tile] [executor] [mapping]
//                [parent_roi{ix0,iy0,nx,ny,qty[]}] [nest_roi{...}]                 (lane m2-p4-operational)
//                operational P4: B distinct-forcing parent capsules and B nest capsules, each admitted through
//                the same hosted feature gate as load_m1pos. Case 0 of each side builds the shared tables; every
//                other capsule may differ from it ONLY in forcing (U10/WDIC, COMPDA wind columns JWX2/JWY2 + JWX3/JWY3, the
//                nest's JHSIBC column, per-case initial AC2, meta.* provenance: capsule_batch_diff) and gets its
//                own forcing epoch (nforcing = tile). One batched M1-POS executor per side holds `tile` cases
//                (B % tile == 0); the NGRID plan, the device extractor, the ROI plans and the staging buffers
//                are allocated here, once.
//   run_p4       name outputs{parent[B],nest[B]} [parents[B]] [nests[B]] [job]
//                one forecast: (optionally rebinds B new distinct-forcing capsules, same checks as load_p4)
//                batched parent solves → per case NESTOUT extraction on device → in-memory BOUNDNEST1 apply
//                (no tokens, no files) → batched nest solves → per case swanout1-exact ROI → 2B MAT-5 files,
//                published only after every case of every side succeeded (a failed run writes nothing)
//   load_stage21 name capsule [streams] [max_tile] [executor] [mapping] [nautical] [roi{ix0,iy0,nx,ny,qty[]}]
//                [specout{points_file|xy, [freq_kind], [projid], [projnr]}]
//                persistent coastal child / parent basin for operational Stage-21 (lane m2-stage21-serve /
//                stage21-vram-v4 / stage21-parent-serve): admits one stationary cold-start base capsule through
//                the hosted feature gate, validates depth/wind/BGRIDP/NBSPEC invariants, and allocates `streams`
//                (1..8) independent non-blocking stream workers (each with a rebindable M1PosExec of capacity
//                `max_tile`, a dedicated SwgRoiPlan, and an optional prepared CudaExtractor for SPECOUT).
//   run_stage21  name hours[{wlev, [output], [specout_out], [specout_points_file|specout_indices], [wind{...}],
//                bnd{spc_paths[]|swnb|action_bin}, [label], [wet_mask]}] [group_by_wlev] [job]
//                executes 1..1024 hours across the basin's stream workers with WLEV-grouped or heterogeneous G=B
//                batching, zero-allocation in-place table rebind, direct VRAM ROI and optional SPECOUT extraction
//                (zero per-run device allocations), and two-phase publication under --allow-root (all temp files
//                written before any renameat; any Phase 1/2/3a failure publishes 0 files; a Phase-3b renameat error
//                reports the exact numeric outputs_written).
//   unload_stage21 name
//                destroys a loaded Stage-21 basin and releases all of its device allocations.
//   stats        counters (jobs, errors, device allocations — constant after setup)
//   shutdown
//   fault_arm    n        (swg-serve_fault test build only, SWG_NEST_FAULT) the n-th device allocation
//                from now fails as out-of-memory; n = 0 disarms; returns what was pending
// Files: only below the --allow-root directories, through descriptor-relative I/O that never follows a
// symlink below a root (confined_fs.h); outputs are published by exclusive temporary + renameat.
// Requests are transactions: a refused or failed request changes nothing (no device allocation kept,
// no counter moved, no slot / plan / parent created, no live token invalidated) — except where the
// request already overwrote the device data a token names, which then dies with it.
// Isolation: every extraction rewrites every output row (non-FACTOR rows are zero-filled), tokens are
// random 64-bit names, a new extraction on a plan invalidates that plan's previous token.
#pragma once
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "nest/confined_fs.h"
#include "nest/json.h"
#include "nest/nest_bnd.h"
#include "nest/nest_cuda.h"
#include "nest/nest_handoff.h"
#include "nest/nest_in.h"
#include "point/m1pos_case.h"
#include "point/m1pos_exec.h"
#include "point/m1pos_solve.h"
#include "nest/p4_batch.h"
#include "nest/stage21_batch.h"
#include "roi/roi_capi.h"

namespace swg {
namespace nest {

struct ServeOptions {
  std::string backend = "auto";          // auto | cuda | cpu
  std::vector<std::string> allow_roots;  // absolute directories under which files may be read/written
  int64_t max_file_bytes = int64_t(4) << 30;
};

class Server {
 public:
  explicit Server(ServeOptions o);
  ~Server();
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;
  std::string init();                           // creates the device context (warm); "" or error
  std::string handle(const std::string& line);  // one request line → one response line (no newline)
  bool shutting_down() const { return shutdown_; }
  bool cuda() const { return cuda_; }

 private:
  struct Slot {
    float* d_ac2 = nullptr;
    float* d_dep2 = nullptr;
    std::vector<float> h_ac2, h_dep2;  // cpu backend
    bool filled = false;
  };
  struct Parent {
    ParentGrid g;
    int64_t nbin = 0;
    std::vector<Slot> slots;
    const void* m1pos_owner = nullptr;  // the M1PosEntry that owns this parent (load_m1pos as_parent), else null
  };
  struct Boundary {  // a device-resident nest boundary (extraction result or ingested arrays)
    NestBnd host;        // header + RFAC/status; values only after an export (cuda) / always (cpu)
    bool host_values = false;
    float* d_values = nullptr;  // owned by the plan's extractor (extract) or by the ingest slot
    float* d_rfac = nullptr;
    int32_t* d_status = nullptr;
    uint64_t token = 0;
    std::string origin;
  };
  struct PlanEntry {
    std::string parent;
    NestPlan plan;
    std::unique_ptr<CudaExtractor> cx;
    ExtractRaw raw;  // host buffers, sized once
    Boundary out;
    int64_t jobs = 0;
  };
  struct IngestEntry {
    Boundary out;
    int64_t cap_values = 0, cap_loc = 0;
  };
  struct M1PosEntry {
    Capsule cap;
    M1PosInput in;
    M1PosTables tab;
    std::unique_ptr<M1PosExec> exec;
    NestInGrid nest_grid{};
    std::vector<float> base_ac2;
    std::vector<float> base_compda;
    std::vector<float> work_ac2;
    std::vector<float> work_compda;
    std::vector<float> work_cols;
    bool is_parent = false;
    std::string admission;  // gate level that admitted the case ("gpu-validated" | "gpu-implemented")
  };

  std::string op_hello(const JVal& r, std::string* o);
  std::string op_load_parent(const JVal& r, std::string* o);
  std::string op_load_state(const JVal& r, std::string* o);
  std::string op_derive_state(const JVal& r, std::string* o);
  std::string op_plan(const JVal& r, std::string* o);
  std::string op_extract(const JVal& r, std::string* o);
  std::string op_ingest(const JVal& r, std::string* o);
  std::string op_handoff(const JVal& r, std::string* o);
  std::string op_load_m1pos(const JVal& r, std::string* o);
  std::string op_solve_m1pos(const JVal& r, std::string* o);
  std::string op_stats(const JVal& r, std::string* o);
  std::string op_load_p4(const JVal& r, std::string* o);
  std::string op_run_p4(const JVal& r, std::string* o);
  std::string op_load_stage21(const JVal& r, std::string* o);
  std::string op_run_stage21(const JVal& r, std::string* o);
  // DECISIONS_STAGE21 #28 typed failure: filled by the body, rendered by op_run_stage21 into s21_failure_json_.
  struct Stage21Failure {
    std::string code;           // "validation" | "refused" | "non_finite" | "io" ("" = infer from phase)
    int32_t phase = 0;          // 1 = validate/read, 2 = solve, 3 = publish
    int32_t tile_id = -1;       // -1 = null
    int32_t outputs_written = 0;  // exact numeric Phase-3 renameat commit count (never parsed from path text)
    std::vector<int32_t> hour_indices;
    std::string reason;         // exact underlying guard/table/solver reason ("" = error without "hours[i]: ")
  };
  std::string op_run_stage21_body(const JVal& r, std::string* o, Stage21Failure* f);
  std::string op_unload_stage21(const JVal& r, std::string* o);
  std::string op_check_stage21_masks(const JVal& r, std::string* o);
#if defined(SWG_NEST_FAULT) && SWG_NEST_FAULT != 0
  std::string op_fault_arm(const JVal& r, std::string* o);
#endif

  // device allocations of one request: freed on scope exit unless committed (then owned by the server)
  class DevTxn {
   public:
    explicit DevTxn(Server* s) : s_(s) {}
    ~DevTxn();
    DevTxn(const DevTxn&) = delete;
    DevTxn& operator=(const DevTxn&) = delete;
    std::string alloc(void** p, size_t bytes);
    void count_external(int64_t allocs, int64_t bytes) {  // buffers owned elsewhere (extractor), counted at commit
      ext_allocs_ += allocs;
      ext_bytes_ += bytes;
    }
    void commit();

   private:
    Server* s_;
    std::vector<std::pair<void*, size_t>> a_;
    int64_t ext_allocs_ = 0, ext_bytes_ = 0;
    bool done_ = false;
  };

  // lane m2-p4-operational: one side (parent or nest) of an operational P4 batch
  struct RoiPlanDel {
    void operator()(SwgRoiPlan* p) const { swg_roi_plan_destroy(p); }
  };
  struct P4Case {  // per-case inputs of one distinct forcing (initial state shared with case 0 when bitwise equal)
    std::string capsule;
    uint32_t capsule_id = 0;
    std::shared_ptr<const std::vector<float>> ac2, compda;
    std::shared_ptr<const M1PosForcing> forcing;
  };
  struct P4Side {
    std::unique_ptr<Capsule> cap0;  // case 0: owns the memory in0 points into
    M1PosInput in0;
    M1PosTables tab;
    std::unique_ptr<M1PosExec> exec;
    int32_t tile = 0;
    std::vector<P4Case> cases;
    std::vector<int32_t> free_cols;  // COMPDA columns a distinct forcing may change (1-based)
    int32_t jwx3 = 0, jwy3 = 0, jhsibc = 0;  // case 0's JWX3/JWY3 (VARWI wind copies) and nest JHSIBC (0 = unused)
    std::string admission;
    int32_t jdsxs = 0, bnaut = 1;
    float rho = 1025.f, dnorth = 90.f;
    // ROI
    RoiRect roi;
    std::vector<int32_t> qty;
    float ovexcv[SWG_ROI_NQTY] = {};
    std::unique_ptr<SwgRoiPlan, RoiPlanDel> roi_plan;
    float* d_ac2 = nullptr;   // cuda: staging of one case's AC2 (extractor + ROI input), owned by owned_
    float* d_cols = nullptr;  // cuda: staging [DEP2 | QB | DSXS | UBOT] x MCGRD
    // host work (sized once)
    std::vector<float> work_ac2, work_cols, h_cols;
    std::vector<std::vector<float>> slot_compda;  // [tile] pre-solve COMPDA of the resident cases
    // page lock of work_ac2 (sized once, never reallocated: `work_ac2 = *pc.ac2` copies into the same storage);
    // declared after work_ac2 so it is released first
    struct HostPin {
      void* p = nullptr;
      HostPin() = default;
      HostPin(const HostPin&) = delete;
      HostPin& operator=(const HostPin&) = delete;
      ~HostPin();
    } work_ac2_pin;
  };
  struct P4Entry {
    P4Side parent, nest;
    NestInGrid ng;
    NestPlan plan;
    std::unique_ptr<CudaExtractor> cx;
    ExtractRaw raw;
    bool closed = true;
    int32_t batch = 0;
    int64_t runs = 0;
  };
  std::string p4_side_load(P4Side* sd, bool nest, const std::vector<std::string>& paths, int32_t tile,
                           const std::string& executor, const std::string& mapping, DevTxn* tx);
  std::string p4_side_bind(const P4Side& sd, bool nest, const std::vector<std::string>& paths, std::vector<P4Case>* out);
  std::string p4_side_roi(P4Side* sd, const JVal* spec, DevTxn* tx);
  std::string p4_solve_side(P4Entry* pe, bool nest, const std::vector<NestBnd>* bnd, std::vector<NestBnd>* bnd_out,
                            std::vector<std::vector<uint8_t>>* mats, bool digest, std::string* rep, double* t_solve,
                            double* t_post, double t_detail[6]);

  // lane m2-stage21-serve / stage21-vram-v4: persistent coastal child basin with per-stream non-blocking workers
  struct Stage21PinnedSlab {
    void* ptr = nullptr;
    size_t bytes = 0;
    Stage21PinnedSlab() = default;
    Stage21PinnedSlab(const Stage21PinnedSlab&) = delete;
    Stage21PinnedSlab& operator=(const Stage21PinnedSlab&) = delete;
    ~Stage21PinnedSlab();
    void reset();
  };
  struct Stage21PrepScratch {
    M1PosInput in;
    M1PosTables tab;
    M1PosRebindScratch rb;
    M1PosForcing forcing;
    std::vector<float> compda;
    std::vector<int32_t> kgrpnt_h;
    std::vector<int32_t> bpt_k0;
    std::vector<float> bpt_vals;
    std::vector<float> work_cols;
    std::vector<float> work_ac2;
  };
  struct Stage21Worker {
    M1PosInput in;
    M1PosTables tab;
    std::unique_ptr<M1PosExec> exec;
    std::unique_ptr<SwgRoiPlan, RoiPlanDel> roi_plan;
    std::unique_ptr<CudaExtractor> specout_cx;  // prepared once at load_stage21 when specout configured (cuda)
    bool bound_valid = false;
    uint32_t bound_wlev_bits = 0;
    std::vector<float> wlev_compda;  // [mcgrd * mcmvar] with current WLEV applied
    // #27 dynamic KGRPNT: exact rebind cache key (wlev_bits, has_mask, raw mask bytes) + the bound KGRPNT_h, which
    // in.t.kgrpnt / in.t.grid.kgrpnt borrow for the lifetime of tab/exec (CPU executors are re-created on rebind).
    bool bound_has_mask = false;
    std::vector<uint8_t> bound_mask_bytes;
    std::vector<int32_t> kgrpnt_h;
    std::vector<float> work_ac2;     // [mcgrd * mdc * msc] (dense fallback / CPU path only)
    std::vector<int32_t> bpt_k0;     // sparse boundary 0-based computational point indices
    std::vector<float> bpt_vals;     // sparse boundary spectra [nbpt * mdc * msc]
    std::vector<float> work_cols;    // [ncols_dev * mcgrd]
    std::vector<float> h_cols;       // [4 * mcgrd] (CPU path only)
    std::vector<float> roi_values;   // [n_roi * nqty]
    std::vector<std::vector<float>> slot_compda;  // [max_tile] per-slot COMPDA
    M1PosForcing forcing;
    M1PosRebindScratch rb;  // D-S21-SPEED fast-rebind scratch (lane stage21-fast-rebind)
    // Stage-21 v4 double-buffered pinned host staging slabs + reusable per-prep-thread scratch (0 alloc in loop!)
    Stage21PinnedSlab stage_pin[2];
    size_t slot_pin_bytes = 0;
    std::vector<Stage21PrepScratch> prep_pool;
    bool fatal_retired = false;  // set if post-error DMA drain (stream_sync) fails; refuses future retries
  };
  struct Stage21Entry {
    std::unique_ptr<Capsule> cap0;
    M1PosInput in0;
    Stage21BaseMeta meta;
    NestInGrid ng{};
    std::string admission;
    std::string executor;
    std::string mapping;
    int32_t streams = 1;
    int32_t max_tile = 1;
    int32_t ndepth = 1;
    int32_t prep_threads = 1;
    bool heterogeneous_wlev = false;
    bool force_generic_adddis = false;
    int64_t runs = 0;
    int64_t dev_allocs_tracked = 0;
    int64_t dev_bytes_tracked = 0;
    int64_t arena_bytes_per_stream = 0;
    uint64_t stream_budget_bytes = 0;
    bool base_ac2_interior_zero = false;
    bool have_pinned_bnd_coords = false;
    Stage21BndCoords pinned_bnd_coords;
    bool have_verified_boundnest = false;
    Stage21BndCoords verified_boundnest_coords;
    std::vector<float> base_ac2;
    std::vector<float> base_compda;
    std::vector<float> botlev;
    // #27 rev 2.2 optional INPGRID BOTTOM (load_stage21 bottom + bottom_inpgrid) for masked-hour BOTLEV
    bool has_bottom = false;
    Stage21InBottom inbottom;
    int32_t bottom_verified_nodes = 0;
    bool cgrid_node_exact = false;  // mask-only BOTLEV exact under INPGRID BOTTOM == CGRID 1:1
    // lane stage21-h115-fix: wind format "inpgrid" (SWRBC SVALQI + COSWC/SINWC on the raw INPGRID WIND arrays)
    bool wind_inpgrid_ok = false;  // capsule WIND.G5.*/WIND.G6.* + COSWC/SINWC passed stage21_wind_ingrids_validate
    Stage21WindInGrids wind_ingrids;
    // ROI config
    RoiRect roi;
    std::vector<int32_t> qty;
    float ovexcv[SWG_ROI_NQTY] = {};
    // Optional SPECOUT SPEC2D ABS|REL plan (lane stage21-parent-serve; built once at load_stage21)
    bool has_specout = false;
    NestPlan specout_plan;
    std::vector<double> specout_xy;  // [2 * specout_plan.mip] loaded input problem coordinates
    std::map<std::pair<uint64_t, uint64_t>, int32_t> specout_xy_index;
    int64_t specout_dev_bytes_total = 0;
    // Dedicated non-blocking stream workers (size == streams)
    std::vector<std::unique_ptr<Stage21Worker>> workers;
    // D-S21-SPEED (lane stage21-fast-rebind): base-topology fast rebind template (null: every hour runs
    // build_m1pos_tables; SWG_SERVE_FAST_REBIND=0 or a deck outside the template domain, fast_rebind_why says which)
    std::shared_ptr<const M1PosRebindTemplate> rebind_tpl;
    std::string fast_rebind_why;
  };

  struct BatchRoot {
    std::string given, real;
    int fd = -1;
  };
  struct OutputKey {
    uint64_t dev = 0;
    uint64_t ino = 0;
    std::string leaf;
    bool operator<(const OutputKey& o) const {
      if (dev != o.dev) return dev < o.dev;
      if (ino != o.ino) return ino < o.ino;
      return leaf < o.leaf;
    }
  };
  struct PublishItem {
    std::string path;
    const void* data = nullptr;
    size_t size = 0;
  };
  std::string open_confined_dir(const std::string& path, int* dirfd, std::string* leaf) const;
  std::string resolve_output_key(const std::string& path, OutputKey* key) const;
  std::string publish_batch_two_phase(const std::vector<PublishItem>& items, int32_t* committed_out = nullptr) const;

  std::string read_payload(const JVal* spec, int64_t expect_bytes, std::vector<uint8_t>* data);
  std::string boundary_host(Boundary* b, PlanEntry* pe);  // make host values available
  std::string expect_ok(const JVal* expect, const NestBnd& b) const;
  std::string load_boundary_fresh(const JVal& src, NestBnd* b);
  uint64_t new_token();
  void release_all();

  ServeOptions opt_;
  bool cuda_ = false, shutdown_ = false;
  std::string cuda_sync_ = "auto";  // SWG_SERVE_CUDA_SYNC host wait mode applied at init() (D-S21-SPEED)
  std::map<std::string, Parent> parents_;
  std::map<std::string, PlanEntry> plans_;
  std::map<std::string, IngestEntry> ingests_;
  std::map<std::string, std::unique_ptr<M1PosEntry>> m1pos_;
  std::map<std::string, std::unique_ptr<P4Entry>> p4_;
  std::map<std::string, std::unique_ptr<Stage21Entry>> stage21_;
  ConfinedFs fs_;  // the allowed roots, opened once (init)
  std::vector<BatchRoot> batch_roots_;
  mutable uint64_t batch_tmp_ctr_ = 0;
  uint64_t batch_tmp_key_ = 0;
  std::vector<void*> owned_;  // every device allocation (freed at shutdown)
  int64_t n_dev_allocs_ = 0, dev_bytes_ = 0, jobs_ = 0, errors_ = 0, tokens_issued_ = 0, tokens_consumed_ = 0,
          stale_tokens_ = 0, fallbacks_ = 0;
  uint64_t token_ctr_ = 0, token_key_ = 0;
  std::string s21_failure_json_;  // ",\"failure\":{...}" of the last failed run_stage21 (appended by handle())
};

// The hosted feature gate of one M1-POS capsule (load_m1pos, load_p4): "" and *admission = the gate level that
// admitted it ("gpu-validated" | "gpu-implemented"), or the refusal.
std::string admit_m1pos_capsule(const Capsule& cap, std::string* admission);

// stdin/stdout loop; returns the process exit code
int serve_loop(Server* s, std::FILE* in, std::FILE* out);

}  // namespace nest
}  // namespace swg
