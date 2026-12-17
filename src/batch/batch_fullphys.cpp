// Full-physics inverse batch (lane m2-inverse-fullphys): see batch_fullphys.h for the design and its cost.
#include "batch/batch_fullphys.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <new>

#include "abi/gate.h"
#include "abi/hooks.h"
#include "abi/swg.h"
#include "batch/batch_bathy.h"
#include "capsule/crc32.h"

#ifndef SWG_BATCH_FP_MUTANTS
#define SWG_BATCH_FP_MUTANTS 0
#endif

namespace swg {
namespace batch {

namespace {
bool fail(std::string* err, const std::string& m) {
  if (err) *err = m;
  return false;
}
size_t U(int64_t v) { return static_cast<size_t>(v); }
template <class T>
uint32_t crcv(uint32_t c, const std::vector<T>& v) {
  return v.empty() ? c : crc32_update(c, v.data(), v.size() * sizeof(T));
}
uint32_t crc_state(uint32_t c, const std::vector<TTaskState>& v) {
  for (const TTaskState& s : v) {
    c = crc32_update(c, &s.flags, 4);
    c = crc32_update(c, &s.idcmin, 4);
    c = crc32_update(c, &s.idcmax, 4);
    c = crc32_update(c, &s.sector_mask_lo, 8);
    c = crc32_update(c, &s.sector_mask_hi, 8);
  }
  return c;
}
uint32_t crc_sbot(uint32_t c, const std::vector<SbotEntry>& v) {
  for (const SbotEntry& s : v) {
    c = crc32_update(c, &s.facb, 4);
    c = crc32_update(c, &s.on, 4);
  }
  return c;
}
template <class T>
int64_t ndiff(const std::vector<T>& a, const std::vector<T>& b, int64_t* compared) {
  static_assert(sizeof(T) % 4 == 0, "word compare");
  const size_t wa = a.size() * sizeof(T) / 4, wb = b.size() * sizeof(T) / 4;
  *compared += static_cast<int64_t>(std::max(wa, wb));
  if (wa != wb) return static_cast<int64_t>(std::max(wa, wb));
  const uint32_t* x = reinterpret_cast<const uint32_t*>(a.data());
  const uint32_t* y = reinterpret_cast<const uint32_t*>(b.data());
  int64_t n = 0;
  for (size_t i = 0; i < wa; ++i) n += x[i] != y[i];
  return n;
}
int64_t ndiff_state(const std::vector<TTaskState>& a, const std::vector<TTaskState>& b, int64_t* compared) {
  *compared += static_cast<int64_t>(std::max(a.size(), b.size()));
  if (a.size() != b.size()) return static_cast<int64_t>(std::max(a.size(), b.size()));
  int64_t n = 0;
  for (size_t i = 0; i < a.size(); ++i)
    n += (a[i].flags != b[i].flags || a[i].idcmin != b[i].idcmin || a[i].idcmax != b[i].idcmax ||
          a[i].sector_mask_lo != b[i].sector_mask_lo || a[i].sector_mask_hi != b[i].sector_mask_hi);
  return n;
}
int64_t ndiff_sbot(const std::vector<SbotEntry>& a, const std::vector<SbotEntry>& b, int64_t* compared) {
  *compared += static_cast<int64_t>(std::max(a.size(), b.size()));
  if (a.size() != b.size()) return static_cast<int64_t>(std::max(a.size(), b.size()));
  int64_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += (std::memcmp(&a[i].facb, &b[i].facb, 4) != 0 || a[i].on != b[i].on);
  return n;
}
// ---- task geometry + schedule (Sol r1 #6): every SWGEOM / KCGRD field of every visit and the complete level schedule
// and conflict DAG of the 4 sweeps, field by field (no struct padding hashed or compared)
uint32_t crc_geom(uint32_t c, const std::vector<TTaskGeom>& v) {
  for (const TTaskGeom& g : v) {
    c = crc32_update(c, g.k, sizeof g.k);
    c = crc32_update(c, &g.rank, 4);
    c = crc32_update(c, &g.ix, 4);
    c = crc32_update(c, &g.iy, 4);
    c = crc32_update(c, g.rdx, sizeof g.rdx);
    c = crc32_update(c, g.rdy, sizeof g.rdy);
  }
  return c;
}
uint32_t crc_task(uint32_t c, const std::vector<TTask>& v) {
  for (const TTask& t : v) {
    c = crc32_update(c, t.k, sizeof t.k);
    const int32_t f[6] = {t.flags, t.idcmin, t.idcmax, t.rank, t.ix, t.iy};
    c = crc32_update(c, f, sizeof f);
    c = crc32_update(c, t.rdx, sizeof t.rdx);
    c = crc32_update(c, t.rdy, sizeof t.rdy);
  }
  return c;
}
uint32_t crc_schedule(uint32_t c, const TTables& T) {
  for (int s = 0; s < 4; ++s) {
    c = crc_task(c, T.tasks[s]);
    c = crc_task(c, T.level_tasks[s]);
    c = crc_geom(c, T.level_geom[s]);
    c = crcv(c, T.sched[s].level_of);
    c = crcv(c, T.sched[s].level_ptr);
    c = crcv(c, T.sched[s].order);
    const SweepSchedule& e = T.exec_sched[s];
    const int32_t sc[3] = {e.ntasks, e.max_width, e.dag_proven ? 1 : 0};
    c = crc32_update(c, sc, sizeof sc);
    c = crcv(c, e.level_ptr);
    c = crcv(c, e.rank_order);
    c = crcv(c, e.succ_ptr);
    c = crcv(c, e.succ);
    c = crcv(c, e.indeg);
    c = crcv(c, e.roots);
    c = crcv(c, e.succ2);
    const uint64_t ek[3] = {T.epoch_key[s].depth_epoch, T.epoch_key[s].forcing_epoch, T.epoch_key[s].param_epoch};
    c = crc32_update(c, ek, sizeof ek);
    c = crc32_update(c, &T.epoch_key[s].sweep, 4);
    c = crc32_update(c, &T.visits[s], 8);
  }
  const int32_t w[2] = {T.max_width, T.max_levels};
  return crc32_update(c, w, sizeof w);
}
// mismatching tasks (any field) of two geometry arrays; a length difference counts every task of the longer one
int64_t ndiff_geom(const std::vector<TTaskGeom>& a, const std::vector<TTaskGeom>& b, int64_t* compared) {
  *compared += static_cast<int64_t>(std::max(a.size(), b.size())) * 14;  // 14 words per visit
  if (a.size() != b.size()) return static_cast<int64_t>(std::max(a.size(), b.size()));
  int64_t n = 0;
  for (size_t i = 0; i < a.size(); ++i)
    n += (std::memcmp(a[i].k, b[i].k, sizeof a[i].k) != 0 || a[i].rank != b[i].rank || a[i].ix != b[i].ix || a[i].iy != b[i].iy ||
          std::memcmp(a[i].rdx, b[i].rdx, sizeof a[i].rdx) != 0 || std::memcmp(a[i].rdy, b[i].rdy, sizeof a[i].rdy) != 0);
  return n;
}
int64_t ndiff_task(const std::vector<TTask>& a, const std::vector<TTask>& b, int64_t* compared) {
  *compared += static_cast<int64_t>(std::max(a.size(), b.size())) * 17;  // 17 words per visit
  if (a.size() != b.size()) return static_cast<int64_t>(std::max(a.size(), b.size()));
  int64_t n = 0;
  for (size_t i = 0; i < a.size(); ++i)
    n += (std::memcmp(a[i].k, b[i].k, sizeof a[i].k) != 0 || a[i].flags != b[i].flags || a[i].idcmin != b[i].idcmin ||
          a[i].idcmax != b[i].idcmax || a[i].rank != b[i].rank || a[i].ix != b[i].ix || a[i].iy != b[i].iy ||
          std::memcmp(a[i].rdx, b[i].rdx, sizeof a[i].rdx) != 0 || std::memcmp(a[i].rdy, b[i].rdy, sizeof a[i].rdy) != 0);
  return n;
}
int64_t ndiff_i16(const std::vector<int16_t>& a, const std::vector<int16_t>& b, int64_t* compared) {
  *compared += static_cast<int64_t>(std::max(a.size(), b.size()));
  if (a.size() != b.size()) return static_cast<int64_t>(std::max(a.size(), b.size()));
  int64_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
  return n;
}
// every geometry / schedule word of the 4 sweeps (tasks, level tasks, split geometry, level schedule, executor schedule +
// conflict DAG, epoch keys, visit counts, widths)
int64_t ndiff_schedule(const TTables& a, const TTables& b, int64_t* compared, std::string* first) {
  int64_t n = 0;
  auto note = [&](const char* what, int s, int64_t nd) {
    if (nd && first->empty()) *first = std::string(what) + " (sweep " + std::to_string(s + 1) + ")";
    n += nd;
  };
  for (int s = 0; s < 4; ++s) {
    note("geometry: tasks", s, ndiff_task(a.tasks[s], b.tasks[s], compared));
    note("geometry: level_tasks", s, ndiff_task(a.level_tasks[s], b.level_tasks[s], compared));
    note("geometry: level_geom (SWGEOM / KCGRD)", s, ndiff_geom(a.level_geom[s], b.level_geom[s], compared));
    note("schedule: level_of", s, ndiff(a.sched[s].level_of, b.sched[s].level_of, compared));
    note("schedule: level_ptr", s, ndiff(a.sched[s].level_ptr, b.sched[s].level_ptr, compared));
    note("schedule: order", s, ndiff(a.sched[s].order, b.sched[s].order, compared));
    const SweepSchedule& x = a.exec_sched[s];
    const SweepSchedule& y = b.exec_sched[s];
    *compared += 3;
    note("exec schedule: scalars", s, (x.ntasks != y.ntasks) + (x.max_width != y.max_width) + (x.dag_proven != y.dag_proven));
    note("exec schedule: level_ptr", s, ndiff(x.level_ptr, y.level_ptr, compared));
    note("exec schedule: rank_order", s, ndiff(x.rank_order, y.rank_order, compared));
    note("exec schedule: succ_ptr", s, ndiff(x.succ_ptr, y.succ_ptr, compared));
    note("exec schedule: succ", s, ndiff(x.succ, y.succ, compared));
    note("exec schedule: indeg", s, ndiff(x.indeg, y.indeg, compared));
    note("exec schedule: roots", s, ndiff(x.roots, y.roots, compared));
    note("exec schedule: succ2", s, ndiff(x.succ2, y.succ2, compared));
    *compared += 5;
    note("epoch key / visits", s, (a.epoch_key[s] != b.epoch_key[s]) + (a.visits[s] != b.visits[s]));
  }
  *compared += 2;
  note("max width / levels", 0, (a.max_width != b.max_width) + (a.max_levels != b.max_levels));
  return n;
}
}  // namespace

bool fp_mutants_compiled() { return SWG_BATCH_FP_MUTANTS != 0; }

namespace {
// lazy seed of an armed slot (init_impl); see batch_fullphys.h "Host RAM"
enum : int32_t { kSeedColdBase = 0, kSeedColdCustom = 1, kSeedSelf = 2, kSeedCopy = 3 };
}  // namespace

std::string fp_default_mapping(const std::string& backend, const std::string& executor, int32_t ncase) {
  // CPU backend: no instance mapping (the CPU executor runs "thread"). CUDA, every executor: "warp" for tiles of >= 4 cases,
  // "cta" below. Lane m2-inverse-fast [M] (sm_61, strict, identical SHA-256 of every slot's AC2 across all configurations):
  //  - pair test, cold tiles FIX-WD-5 n=16 / TNF-MART-5 n=17, 2 reps in reversed order: levels/cta 3.59-3.64 s /
  //    20.70-21.06 s, levels/warp 3.16-3.18 / 15.98-17.64, levels/hybrid 3.12-3.13 / 16.16-17.64, queue/cta 3.84-3.86 /
  //    22.24-23.54, queue/warp 3.66-3.67 / 19.55-19.97 (WarpLane 3 SMEM planes, 3 blocks/SM: FINDINGS E33): warp ties hybrid
  //    and beats cta by 12 % (FIX) / 20 % (MART);
  //  - one case (P4 cold finalist, FIX-WD-5): levels/cta 0.547 s (P0-4 f3fbd23) vs levels/warp 1.043 s: below 4 cases the
  //    warp mapping leaves the card idle, cta stays (contract threshold B_tile < 4).
  (void)executor;
  if (backend != "cuda") return "";
  return ncase >= 4 ? "warp" : "cta";
}

bool fp_epoch_check(uint64_t executor_epoch, uint64_t group_epoch, std::string* err) {
  if (executor_epoch != 0 && executor_epoch == group_epoch) return true;
  return fail(err, "stale table epoch (fail closed): the executor's device tables are epoch " + std::to_string(executor_epoch) +
                       ", the group's live tables epoch " + std::to_string(group_epoch));
}

bool fp_row_gate(const Capsule& cap, std::string* admission, std::string* err) {
  // exactly the hosted admission (abi.cpp swg_create / serve.cpp op_load_m1pos): every rank-0 int32 / logical entry of the
  // capsule + SLOT1.ZERO (slot 1 of AC2 and of the JHS column all +0 at solve entry)
  std::map<std::string, int64_t> iopt;
  for (const Entry& ce : cap.entries()) {
    if (ce.meta.rank != 0 || (ce.meta.dtype != SWG_I32 && ce.meta.dtype != SWG_LOGICAL) || ce.bytes != 4) continue;
    int32_t v;
    std::memcpy(&v, ce.data, 4);
    iopt[ce.meta.name] = v;
  }
  const Entry* a2 = cap.find("AC2");
  const Entry* cd = cap.find("COMPDA");
  auto jhs = iopt.find("JHS");
  if (a2 && cd && jhs != iopt.end() && a2->meta.dtype == SWG_F32 && cd->meta.dtype == SWG_F32 && a2->meta.rank == 3 &&
      cd->meta.rank == 2 && a2->meta.shape[2] >= 1 && jhs->second >= 1 && jhs->second <= cd->meta.shape[1]) {
    const uint64_t per_point = static_cast<uint64_t>(a2->meta.shape[0]) * static_cast<uint64_t>(a2->meta.shape[1]);
    const uint64_t coff = 4 * static_cast<uint64_t>(jhs->second - 1) * static_cast<uint64_t>(cd->meta.shape[0]);
    int64_t z = (per_point * 4 <= a2->bytes && coff + 4 <= cd->bytes) ? 1 : 0;
    for (uint64_t i = 0; z && i < per_point * 4; ++i)
      if (a2->data[i] != 0) z = 0;
    for (uint64_t i = 0; z && i < 4; ++i)
      if (cd->data[coff + i] != 0) z = 0;
    iopt["SLOT1.ZERO"] = z;
  }
  class MapOptions final : public OptionSource {
   public:
    explicit MapOptions(const std::map<std::string, int64_t>& m) : m_(m) {}
    bool get_int(const std::string& k, int64_t* v) const override {
      auto it = m_.find(k);
      if (it == m_.end()) return false;
      *v = it->second;
      return true;
    }

   private:
    const std::map<std::string, int64_t>& m_;
  };
  ValidationHooks vh;
  const bool lane_mode = validation_hooks(&vh) && vh.admit_implemented;  // release objects: no provider -> false
  const GateVerdict gv = evaluate_gate(MapOptions(iopt), lane_mode ? FeatureStatus::GpuImplemented : FeatureStatus::GpuValidated);
  if (!gv.gpu_admitted) return fail(err, "refused: feature gate refused the deck: " + gv.reason);
  if (admission) *admission = lane_mode ? "gpu-implemented" : "gpu-validated";
  return true;
}

struct FullPhysEngine::Group {
  std::vector<float> compda;  // (MCGRD, MCMVAR) copy: JBOTLV / JDP1 / JDP2 of this group
  std::vector<float> botlev;  // [MCGRD]
  float wlev = 0.f;
  std::vector<float> frcoef;  // [MCGRD] FRCOEF written into COMPDA(:,JFRC2) (update_friction); empty = the base deck's
  M1PosInput in;              // base input with in.t.compda -> compda
  M1PosTables tab;            // every M1-POS table built from this group's depth
  uint64_t table_epoch = 0;   // R4: engine-wide strictly increasing, one fresh value per build
};

// R4: the one live executor kept across solve calls (device tables + arena of its partition), with the epoch of the group
// tables it uploaded. iw / tw are the executor's own copies (the solver reads them; they outlive the call).
struct FullPhysEngine::ExecCache {
  M1PosInput iw;
  M1PosTables tw;
  std::unique_ptr<M1PosExec> ex;  // declared after iw / tw: destroyed first (it may reference them)
  int32_t group = -1, icond = -1, ncase = 0;
  uint64_t epoch = 0, budget = 0;
};

FullPhysEngine::FullPhysEngine() = default;
FullPhysEngine::~FullPhysEngine() {
  exec_cache_.reset();  // device arena before the ROI plans
  for (SwgRoiPlan*& p : roi_plan_)
    if (p) swg_roi_plan_destroy(p);
}

void FullPhysEngine::release_executor() { exec_cache_.reset(); }

uint64_t FullPhysEngine::table_epoch(int32_t g) const {
  if (g < 0 || g >= static_cast<int32_t>(groups_.size()) || !groups_[U(g)]) return 0;
  return groups_[U(g)]->table_epoch;
}

uint64_t FullPhysEngine::host_bytes_per_slot() const {
  const uint64_t np = U(base_in_.t.mcgrd), nb = U(base_in_.t.nbins());
  return 4 * (np * nb + 4 * np + static_cast<uint64_t>(bnd_k_.size()) * nb);
}

uint64_t FullPhysEngine::host_bytes_fixed() const { return 4 * U(base_in_.t.mcgrd) * U(base_in_.t.nbins()); }

int32_t FullPhysEngine::mcgrd() const { return base_in_.t.mcgrd; }
int32_t FullPhysEngine::nbins() const { return base_in_.t.nbins(); }
int32_t FullPhysEngine::itermx() const { return base_in_.t.itermx; }

std::string FullPhysEngine::mode_name() const {
  if (groups_.empty()) return "none";
  switch (groups_[0]->tab.mode) {
    case kM1ModeFast: return "fast";
    case kM1ModeAdddis: return "adddis";
    case kM1ModeWcapProd: return "wcap_prod";
  }
  return "unknown";
}

bool FullPhysEngine::capsule_botlev(const std::string& capsule_path, std::vector<float>* bot, std::string* err) {
  Capsule c;
  if (!c.load(capsule_path, err)) return false;
  CapsuleSource src(c);
  TInput t;
  if (!load_tinput(src, &t, err)) return false;
  int32_t jb = 0;
  if (!c.get_i32("JBOTLV", &jb) || jb < 1 || jb > t.mcmvar) return fail(err, "capsule without JBOTLV");
  bot->assign(t.col(jb), t.col(jb) + t.mcgrd);
  return true;
}

bool FullPhysEngine::capsule_frcoef(const std::string& capsule_path, std::vector<float>* frc, std::string* err) {
  Capsule c;
  if (!c.load(capsule_path, err)) return false;
  CapsuleSource src(c);
  M1PosInput in;
  if (!load_m1pos_input(src, &in, err)) return false;
  if (in.varfr == 0 || !in.have_jfrc2 || in.jfrc2 < 2 || in.jfrc2 > in.t.mcmvar)
    return fail(err, "capsule without a VARFR FRCOEF plane (JFRC2)");
  frc->assign(in.t.col(in.jfrc2), in.t.col(in.jfrc2) + in.t.mcgrd);
  return true;
}

bool FullPhysEngine::build_group(const std::vector<float>& botlev, float wlev, const std::vector<float>* frcoef, const Group* prev,
                                 std::unique_ptr<Group>* out, std::string* err) const {
  const TInput& t = base_in_.t;
  const size_t np = U(t.mcgrd);
  if (botlev.size() != np) return fail(err, "refused: BOTLEV has " + std::to_string(botlev.size()) + " values, the grid " + std::to_string(np));
  if (!std::isfinite(wlev)) return fail(err, "refused: non-finite WLEV");
  for (size_t k = 1; k < np; ++k)
    if (!std::isfinite(botlev[k])) return fail(err, "refused: non-finite BOTLEV at k = " + std::to_string(k + 1));
  try {
    auto g = std::make_unique<Group>();
    g->compda.assign(t.compda, t.compda + np * U(t.mcmvar));
    g->botlev = botlev;
    g->botlev[0] = t.col(jbotlv_)[0];  // slot 1 (permanent dry) keeps the deck's value
    g->wlev = wlev;
    float* cb = g->compda.data() + U(jbotlv_ - 1) * np;
    float* c1 = t.jdp1 > 1 ? g->compda.data() + U(t.jdp1 - 1) * np : nullptr;
    float* c2 = g->compda.data() + U(t.jdp2 - 1) * np;
    // JDP3 (swanmain.ftn:5172, "last read depth"): written by SWRBC whenever JDP3 > 1; JDP1 likewise (5171)
    float* c3 = jdp3_ > 1 ? g->compda.data() + U(jdp3_ - 1) * np : nullptr;
    for (size_t k = 1; k < np; ++k) {
      cb[k] = g->botlev[k];                              // swanmain.ftn:5156 COMPDA(INDX,JBOTLV) = DEP
      const float depw = bathy_depth(g->botlev[k], wlev);  // swanmain.ftn:5166 DEPW = DEP + WLEV
      c2[k] = depw;                                      // 5167 JDP2
      if (c1) c1[k] = depw;                      // 5171 JDP1
      if (c3) c3[k] = depw;                              // 5172 JDP3
      if (!std::isfinite(depw)) return fail(err, "refused: non-finite depth at k = " + std::to_string(k + 1));
    }
    if (frcoef && !frcoef->empty()) {  // FRCOEF field of this group (update_friction): COMPDA(:,JFRC2), slot 1 kept
      if (!has_friction_plane()) return fail(err, "refused: the base deck has no FRCOEF plane (VARFR with IBOT 2/3)");
      if (frcoef->size() != np) return fail(err, "refused: FRCOEF has " + std::to_string(frcoef->size()) + " values, the grid " + std::to_string(np));
      g->frcoef = *frcoef;
      float* cf = g->compda.data() + U(base_in_.jfrc2 - 1) * np;
      // swanmain.ftn:5216-5219: FRI = SVALQI(...); COMPDA(INDX,JFRC2) = FRI; COMPDA(INDX,JFRC3) = FRI (both columns, as
      // SWRBC writes JDP1/JDP2/JDP3 for the depth; JFRC3 feeds the FRC output quantity and the test points)
      float* cf3 = g->compda.data() + U(base_in_.jfrc3 - 1) * np;  // has_friction_plane: 2 <= JFRC3 <= MCMVAR
      g->frcoef[0] = cf[0];
      for (size_t k = 1; k < np; ++k) {
        if (!std::isfinite(g->frcoef[k])) return fail(err, "refused: non-finite FRCOEF at k = " + std::to_string(k + 1));
        cf[k] = g->frcoef[k];
        cf3[k] = g->frcoef[k];
      }
    }
    g->in = base_in_;
    g->in.t.compda = g->compda.data();
    std::string why;
    if (!m1pos_admissible(g->in, &why)) return fail(err, "refused: " + why);
    M1PosBuildOptions bopt;
    if (!build_m1pos_tables(g->in, bopt, &g->tab, err)) return false;
#if SWG_BATCH_FP_MUTANTS
    if (cfg_.mutant == kFpMutStaleDcta && prev) {
      g->tab.dep2 = prev->tab.dep2;  // gate mutant: stale depth vector of the DCTA OTF QTL2 / KSCIP inputs
    }
    if (cfg_.mutant == kFpMutStaleGeom && prev) {  // gate mutant: stale SWGEOM / KCGRD geometry of the previous epoch
      for (int s = 0; s < 4; ++s) g->tab.t.level_geom[s] = prev->tab.t.level_geom[s];
    }
#else
    (void)prev;
#endif
    *out = std::move(g);
  } catch (const std::bad_alloc&) {
    return fail(err, "refused: host allocation failed while building the group");
  }
  return true;
}

bool FullPhysEngine::create(const std::string& capsule_path, const FpConfig& cfg, std::string* err) {
  if (created_) return fail(err, "already created");
  cfg_ = cfg;
  if (cfg.capacity < 1) return fail(err, "capacity < 1");
  if (cfg.ngroups < 1 || cfg.ngroups > cfg.capacity) return fail(err, "ngroups must be in 1 .. capacity");
  if (cfg.backend != "cpu" && cfg.backend != "cuda") return fail(err, "unknown backend '" + cfg.backend + "'");
  if (cfg.mutant < 0 || cfg.mutant >= kFpNumMutants) return fail(err, "unknown mutant");
  if (cfg.mutant != 0 && !fp_mutants_compiled()) return fail(err, "gate mutants are compiled out of this build (validation-only swgbatch_fp_val)");
  if (!std::isfinite(cfg.wlev)) return fail(err, "non-finite WLEV");
  if (!cfg.slot_group.empty() && cfg.slot_group.size() != U(cfg.capacity)) return fail(err, "slot_group must have capacity entries");
  if (!cap_.load(capsule_path, err)) return false;
  // R2: the feature-row gate first (prod cap, validated CUDA arch cap, unvalidated rows): nothing else is read before it
  if (!fp_row_gate(cap_, &admission_, err)) return false;
  // instance mapping: fixed by the config, or per partition fp_default_mapping(backend, executor, ncase) ("auto")
  mapping_ = cfg.mapping.empty() ? (cfg.backend == "cuda" ? "auto" : "") : cfg.mapping;
  if (cfg.backend == "cuda" && mapping_ != "auto" && mapping_ != "cta" && mapping_ != "warp" && mapping_ != "hybrid")
    return fail(err, "unknown mapping '" + mapping_ + "' (cta|warp|hybrid)");
  if (cfg.backend == "cpu" && !cfg.mapping.empty()) return fail(err, "the cpu backend has no instance mapping (got '" + cfg.mapping + "')");
  {
    int32_t icond = -1, nstatc = 0, propsc = 0;
    bool varwlv = true, dyndep = false;
    cap_.get_i32("NSTATC", &nstatc);
    cap_.get_logical("DYNDEP", &dyndep);
    cap_.get_i32("PROPSC", &propsc);
    if (nstatc != 0 || dyndep || propsc == 3)
      return fail(err, "refused: FullPhysEngine supports stationary base decks only (NSTATC=0, DYNDEP=0, PROPSC/=3)");
    if (!cap_.get_i32("ICOND", &icond) || icond != 0) return fail(err, "refused: the base deck is not a cold start (ICOND /= 0)");
    if (!cap_.get_logical("VARWLV", &varwlv) || varwlv) return fail(err, "refused: spatially varying water level (VARWLV) or not exported");
  }
  CapsuleSource src(cap_);
  if (!load_m1pos_input(src, &base_in_, err)) return false;
  {
    std::string why;
    if (!m1pos_admissible(base_in_, &why)) return fail(err, "refused: " + why);
  }
  const TInput& t = base_in_.t;
  // ADR-0005 inverse bathymetry engine is stationary-only (spec.ac1 = false, JDP1 = JDP2 = BOTLEV + WLEV; warm-start
  // continuation uses ICOND=4 per slot inside solve()). Refuse nonstationary / DYNDEP / S&L base capsules fail-closed.
  if (t.nstatc != 0 || t.dyndep != 0 || t.propsc == 3)
    return fail(err, "refused: FullPhysEngine supports stationary base decks only (NSTATC=0, DYNDEP=0, PROPSC/=3)");
  if (!cap_.get_i32("JBOTLV", &jbotlv_) || jbotlv_ < 1 || jbotlv_ > t.mcmvar) return fail(err, "capsule without JBOTLV");
  base_botlev_.assign(t.col(jbotlv_), t.col(jbotlv_) + t.mcgrd);
  if (!cap_.get_i32("JDP3", &jdp3_) || jdp3_ < 0 || jdp3_ > t.mcmvar) return fail(err, "capsule without JDP3");
  for (int32_t k = 1; k < t.mcgrd; ++k) {
    const float d = bathy_depth(base_botlev_[U(k)], cfg.wlev);
    if (std::memcmp(&d, t.col(t.jdp2) + k, 4) != 0 || (t.jdp1 > 1 && std::memcmp(&d, t.col(t.jdp1) + k, 4) != 0) ||
        (jdp3_ > 1 && std::memcmp(&d, t.col(jdp3_) + k, 4) != 0))
      return fail(err, "refused: the base deck's depth is not BOTLEV + WLEV bitwise at k = " + std::to_string(k + 1) + " (WLEV of the deck?)");
  }
  if (!t.have_bgridp) return fail(err, "capsule without BGRIDP");
  {
    std::vector<uint8_t> isb(U(t.mcgrd), 0);
    for (int32_t i = 0; i < t.nbgrpt; ++i) {
      const int32_t k = t.bgridp[6 * i];
      if (k < 2 || k > t.mcgrd) return fail(err, "refused: BGRIDP names slot 1 or a point outside the grid");
      if (isb[U(k - 1)]) continue;
      isb[U(k - 1)] = 1;
      bnd_k_.push_back(k - 1);
    }
    // a custom boundary replaces exactly the boundary rows: admitted only when the cold entry is +0 everywhere else
    // (SWAN's ICOND = 0 entry: boundary spectra in AC2, zero action elsewhere), measured here word for word
    const size_t nb = U(t.nbins());
    const uint32_t* a = reinterpret_cast<const uint32_t*>(t.ac2);
    cold_zero_outside_ = true;
    for (size_t k = 0; k < U(t.mcgrd) && cold_zero_outside_; ++k) {
      if (isb[k]) continue;
      for (size_t i = 0; i < nb; ++i)
        if (a[k * nb + i] != 0u) {
          cold_zero_outside_ = false;
          break;
        }
    }
  }
  knode_.assign(U(t.mcgrd), -1);
  for (int32_t nd = 0; nd < t.mxc * t.myc; ++nd) {
    const int32_t k = t.kgrpnt[nd];
    if (k <= 1) continue;
    if (k > t.mcgrd || knode_[U(k - 1)] != -1) return fail(err, "refused: KGRPNT is not a one-to-one node map");
    knode_[U(k - 1)] = nd;
  }
  // ROI inputs of the capsule (swanout1 module values): JDSXS (ADDDIS Ssurf column, <= 1 = not allocated), RHO, DNORTH,
  // ALPC (rotated grids refused by the extractor), BNAUT (exported by newer hosts; otherwise the caller states it)
  if (!cap_.get_i32("JDSXS", &jdsxs_)) jdsxs_ = 0;
  have_bnaut_ = cap_.get_i32("BNAUT", &cap_bnaut_) ? 1 : 0;
  if (!have_bnaut_) {
    bool b = false;
    if (cap_.get_logical("BNAUT", &b)) {
      have_bnaut_ = 1;
      cap_bnaut_ = b ? 1 : 0;
    }
  }
  if (!cap_.get_f32("RHO", &rho_)) return fail(err, "capsule without RHO");
  if (!cap_.get_f32("DNORTH", &dnorth_)) return fail(err, "capsule without DNORTH");
  if (!cap_.get_f32("ALPC", &alpc_)) return fail(err, "capsule without ALPC");
  groups_.resize(U(cfg.ngroups));
  for (int32_t g = 0; g < cfg.ngroups; ++g) {
    if (!build_group(base_botlev_, cfg.wlev, nullptr, nullptr, &groups_[U(g)], err)) return false;
    groups_[U(g)]->table_epoch = ++epoch_counter_;
  }
  // the base group's tables must equal a direct build from the capsule (no rebuild drift), bit for bit
  {
    FreshDiff d;
    created_ = true;
    if (!fresh_compare(0, capsule_path, &d, err)) {
      created_ = false;
      return false;
    }
    created_ = false;
    const int64_t bad = d.compda + d.dep2 + d.kwave + d.cgo + d.sinh2 + d.sbot + d.task_state + d.forcing + d.other + d.geom;
    if (bad != 0) return fail(err, "self-check: base group differs from the capsule's own build (" + d.first + ")");
  }
  const size_t C = U(cfg.capacity);
  slot_group_.resize(C);
  for (size_t s = 0; s < C; ++s) {
    int32_t g = cfg.slot_group.empty() ? static_cast<int32_t>(s % U(cfg.ngroups)) : cfg.slot_group[s];
    if (g < 0 || g >= cfg.ngroups) return fail(err, "slot_group entry out of range");
#if SWG_BATCH_FP_MUTANTS
    if (cfg.mutant == kFpMutGroupMap && cfg.ngroups > 1) g = (g + 1) % cfg.ngroups;  // gate mutant: shifted map
#endif
    slot_group_[s] = g;
  }
  slot_has_state_.assign(C, 0);
  slot_armed_.assign(C, 0);
  slot_icond_.assign(C, 0);
  slot_ac2_.assign(C, {});
  slot_seed_.assign(C, {});
  slot_seed_kind_.assign(C, kSeedColdBase);
  slot_bnd_.assign(C, {});
  slot_cols_.assign(C, {});
  created_ = true;
  return true;
}

bool FullPhysEngine::update_bathymetry(int32_t g, const float* botlev, int64_t n, float wlev, std::string* err, bool botlev_is_device) {
  if (!created_) return fail(err, "not created");
  if (g < 0 || g >= cfg_.ngroups) return fail(err, "refused: group out of range");
  Group& live = *groups_[U(g)];
  if (botlev_is_device && !botlev) return fail(err, "refused: device BOTLEV flag without a pointer");
  if (botlev && n != mcgrd()) return fail(err, "refused: BOTLEV has " + std::to_string(n) + " values, the grid " + std::to_string(mcgrd()));
  // Rollback boundary (Sol r1 #3): EVERY allocation of the update — host BOTLEV staging, the nullptr reuse copy, the
  // device D2H staging, the new group and its tables — happens inside this try; the live group and every slot are
  // written only by the noexcept publish below, so any allocation failure is a clean refusal with nothing changed.
  std::unique_ptr<Group> fresh;
  try {
    std::vector<float> bot;
    if (botlev) {
      if (botlev_is_device) {
        // one D2H of MCGRD floats into host staging; every check below runs on the staged copy
        if (!fp_stage_device_botlev(botlev, n, &bot, err)) return false;
      } else {
        bot.assign(botlev, botlev + n);
      }
    } else {
      bot = live.botlev;  // parameter-only update keeps the group's CURRENT bathymetry (never the base deck's)
    }
    if (!update_stage(g, bot, wlev, &fresh, err)) return false;
  } catch (const std::bad_alloc&) {
    return fail(err, "refused: host allocation failed while staging the bathymetry update (nothing changed)");
  } catch (const std::exception& e) {
    return fail(err, std::string("refused: exception while staging the bathymetry update (nothing changed): ") + e.what());
  }
  publish_group(g, std::move(fresh));
  return true;
}

void FullPhysEngine::publish_group(int32_t g, std::unique_ptr<Group> fresh) {
  fresh->table_epoch = ++epoch_counter_;  // R4: a new epoch for every rebuilt table set
  groups_[U(g)] = std::move(fresh);       // publish (noexcept swap of the owner)
  bool drop = exec_cache_ && exec_cache_->group == g;  // its device tables are the previous epoch's
#if SWG_BATCH_FP_MUTANTS
  if (cfg_.mutant == kFpMutNoExecInval) drop = false;  // gate mutant: stale executor kept (the epoch check must catch it)
#endif
  if (drop) exec_cache_.reset();
  for (size_t s = 0; s < slot_group_.size(); ++s)
    if (slot_group_[s] == g) slot_armed_[s] = 0;  // a pending init refers to the old epoch: re-init required
}

bool FullPhysEngine::has_friction_plane() const {
  // both FRCOEF columns must be exported (swanmain.ftn:5218-5219 writes JFRC2 and JFRC3): an older capsule fails closed
  return base_in_.varfr != 0 && (base_in_.t.ibot == 2 || base_in_.t.ibot == 3) && base_in_.have_jfrc2 && base_in_.jfrc2 >= 2 &&
         base_in_.jfrc2 <= base_in_.t.mcmvar && base_in_.have_jfrc3 && base_in_.jfrc3 >= 2 && base_in_.jfrc3 <= base_in_.t.mcmvar;
}

bool FullPhysEngine::update_friction(int32_t g, const float* frcoef, int64_t n, std::string* err, bool frcoef_is_device) {
  if (!created_) return fail(err, "not created");
  if (g < 0 || g >= cfg_.ngroups) return fail(err, "refused: group out of range");
  if (!has_friction_plane()) return fail(err, "refused: the base deck has no FRCOEF plane (VARFR with IBOT 2/3)");
  if (!frcoef) return fail(err, "refused: no FRCOEF field");
  if (n != mcgrd()) return fail(err, "refused: FRCOEF has " + std::to_string(n) + " values, the grid " + std::to_string(mcgrd()));
  Group& live = *groups_[U(g)];
  std::unique_ptr<Group> fresh;
  try {  // rollback boundary: staging + group build; the live group is written only by publish_group
    std::vector<float> fr;
    if (frcoef_is_device) {
      if (!fp_stage_device_botlev(frcoef, n, &fr, err)) return false;  // one D2H of MCGRD floats into host staging
    } else {
      fr.assign(frcoef, frcoef + n);
    }
    if (!build_group(live.botlev, live.wlev, &fr, &live, &fresh, err)) return false;
  } catch (const std::bad_alloc&) {
    return fail(err, "refused: host allocation failed while staging the friction update (nothing changed)");
  } catch (const std::exception& e) {
    return fail(err, std::string("refused: exception while staging the friction update (nothing changed): ") + e.what());
  }
  publish_group(g, std::move(fresh));
  return true;
}

bool FullPhysEngine::update_stage(int32_t g, const std::vector<float>& bot, float wlev, std::unique_ptr<Group>* fresh,
                                  std::string* err) {
  Group& live = *groups_[U(g)];
#if SWG_BATCH_FP_MUTANTS
  if (cfg_.mutant == kFpMutNoRollback) {  // gate mutant: write the live group before validating
    const size_t np = U(mcgrd());
    float* cb = live.compda.data() + U(jbotlv_ - 1) * np;
    float* c2 = live.compda.data() + U(base_in_.t.jdp2 - 1) * np;
    for (size_t k = 1; k < np && k < bot.size(); ++k) {
      live.botlev[k] = cb[k] = bot[k];
      c2[k] = bathy_depth(bot[k], wlev);
    }
    live.wlev = wlev;
  }
#endif
  return build_group(bot, wlev, &live.frcoef, &live, fresh, err);  // live group untouched (keeps its FRCOEF): rollback by staging
}

bool FullPhysEngine::init(int32_t slot, int32_t mode, int32_t src, std::string* err) {
  if (!created_) return fail(err, "not created");
  if (slot < 0 || slot >= cfg_.capacity) return fail(err, "slot out of range");
  try {  // the seed is built completely before it replaces the slot's: an allocation failure leaves the slot unchanged
    return init_impl(slot, mode, src, err);
  } catch (const std::bad_alloc&) {
    return fail(err, "refused: host allocation failed while building the seed (slot unchanged)");
  }
}

bool FullPhysEngine::init_impl(int32_t slot, int32_t mode, int32_t src, std::string* err) {
  const size_t s = U(slot);
  const TInput& t = base_in_.t;
  const size_t nb = U(t.nbins());
  // boundary rows of THIS slot's deck: its custom rows (set_boundary) or the base deck's cold entry rows
  const std::vector<float>& cb = slot_bnd_[s];
  auto apply_bnd = [&](std::vector<float>& seed, bool custom) {
    for (size_t i = 0; i < bnd_k_.size(); ++i) {
      const size_t k = U(bnd_k_[i]);
      std::memcpy(&seed[k * nb], custom ? &cb[i * nb] : t.ac2 + k * nb, nb * 4);
    }
  };
  if (mode == kFpInitCold) {
    bool custom = !cb.empty();
#if SWG_BATCH_FP_MUTANTS
    if (cfg_.mutant == kFpMutColdBaseBnd) custom = false;  // gate mutant: cold_verify reverts to the base boundary
#endif
    // the custom deck's cold entry: the base cold entry (+0 everywhere outside the boundary rows, checked at create) with
    // this slot's rows — assembled at upload (seed_ptr); the base deck's cold entry is uploaded as is
    std::vector<float>().swap(slot_seed_[s]);
    slot_seed_kind_[s] = custom ? kSeedColdCustom : kSeedColdBase;
    slot_icond_[s] = 0;
  } else if (mode == kFpInitWarm || mode == kFpInitResetFrom) {
    const int32_t from = mode == kFpInitWarm ? slot : src;
    if (from < 0 || from >= cfg_.capacity) return fail(err, "source slot out of range");
    if (!slot_has_state_[U(from)]) return fail(err, "E_STATE: source slot has no solved state");
    if (U(from) == s) {  // INIT HOTSTART from the slot's own snapshot: assembled at upload (frozen while armed)
      std::vector<float>().swap(slot_seed_[s]);
      slot_seed_kind_[s] = kSeedSelf;
    } else {  // another slot's snapshot may be re-solved before this slot is: copy it now
      std::vector<float> seed = slot_ac2_[U(from)];
      apply_bnd(seed, !cb.empty());  // INIT HOTSTART: hotfile AC2, then the deck's boundary spectra re-applied
      slot_seed_[s] = std::move(seed);
      slot_seed_kind_[s] = kSeedCopy;
    }
    slot_icond_[s] = 4;
  } else {
    return fail(err, "unknown init mode");
  }
  slot_armed_[s] = 1;
  return true;
}

bool FullPhysEngine::seed_ptr(size_t s, const float** p, std::string* err) {
  // the exact seed init_impl used to store: COLD base = the capsule's cold entry; COLD custom = cold entry + this slot's
  // rows; SELF (WARM / RESET_FROM itself) = the slot's snapshot + its rows (custom or the base deck's); COPY = stored
  const TInput& t = base_in_.t;
  const size_t nb = U(t.nbins()), n = U(t.mcgrd) * nb;
  const int32_t kind = slot_seed_kind_[s];
  if (kind == kSeedColdBase) {
    *p = t.ac2;
    return true;
  }
  if (kind == kSeedCopy) {
    if (slot_seed_[s].size() != n) return fail(err, "internal: RESET_FROM seed missing");
    *p = slot_seed_[s].data();
    return true;
  }
  const float* src = kind == kSeedColdCustom ? t.ac2 : slot_ac2_[s].data();
  if (kind == kSeedSelf && (!slot_has_state_[s] || slot_ac2_[s].size() != n)) return fail(err, "E_STATE: hot-start slot lost its state");
  const std::vector<float>& cb = slot_bnd_[s];
  const bool custom = kind == kSeedColdCustom || !cb.empty();
  upload_buf_.resize(n);
  std::memcpy(upload_buf_.data(), src, n * 4);
  for (size_t i = 0; i < bnd_k_.size(); ++i) {
    const size_t k = U(bnd_k_[i]);
    std::memcpy(&upload_buf_[k * nb], custom ? &cb[i * nb] : t.ac2 + k * nb, nb * 4);
  }
  *p = upload_buf_.data();
  return true;
}

const float* FullPhysEngine::base_boundary_row(int32_t i) const {
  if (i < 0 || i >= nbnd()) return nullptr;
  return base_in_.t.ac2 + U(bnd_k_[U(i)]) * U(base_in_.t.nbins());
}

void FullPhysEngine::boundary_xy(int32_t i, float* x, float* y) const {
  const int32_t nd = (i >= 0 && i < nbnd()) ? knode_[U(bnd_k_[U(i)])] : -1;
  *x = nd >= 0 && base_in_.t.xcgrid ? base_in_.t.xcgrid[nd] : 0.f;
  *y = nd >= 0 && base_in_.t.ycgrid ? base_in_.t.ycgrid[nd] : 0.f;
}

bool FullPhysEngine::set_boundary_rows(int32_t slot, const float* rows, int64_t n, std::string* err) {
  if (!created_) return fail(err, "not created");
  if (slot < 0 || slot >= cfg_.capacity) return fail(err, "refused: slot out of range");
  const size_t s = U(slot);
  if (!rows) {  // back to the base deck's boundary
    slot_bnd_[s].clear();
    slot_armed_[s] = 0;
    return true;
  }
  if (!cold_zero_outside_) return fail(err, "refused: the base deck's cold entry AC2 is not +0 outside the boundary rows");
  const int64_t want = static_cast<int64_t>(bnd_k_.size()) * base_in_.t.nbins();
  if (n != want) return fail(err, "refused: boundary rows have " + std::to_string(n) + " values, the deck " + std::to_string(want));
  for (int64_t i = 0; i < n; ++i)
    if (!std::isfinite(rows[i]) || rows[i] < 0.f)
      return fail(err, "refused: non-finite or negative boundary action at value " + std::to_string(i));
  try {
    std::vector<float> v(rows, rows + n);
    slot_bnd_[s] = std::move(v);  // publish only after every check (refusals leave the slot unchanged)
  } catch (const std::bad_alloc&) {
    return fail(err, "refused: host allocation failed while staging the boundary rows");
  }
  slot_armed_[s] = 0;  // a pending init refers to the old boundary: re-init required
  return true;
}

bool FullPhysEngine::set_boundary(int32_t slot, const SwgNestBndDesc* d, std::string* err) {
  if (!created_) return fail(err, "not created");
  // slot first (Sol r1 #1): nothing below may run for a slot outside the batch
  if (slot < 0 || slot >= cfg_.capacity) return fail(err, "refused: slot out of range");
  if (!d) return set_boundary_rows(slot, nullptr, 0, err);
  const TInput& t = base_in_.t;
  // exact shape BEFORE the descriptor validator (Sol r1 #1): swg_nestbnd_validate reads d->spcsig / the deck's SPCSIG
  // over d->msc and SPCDIR over d->mdc entries, so an oversized MDC / MSC must never reach it (out-of-bounds read of the
  // deck's shorter axis); the arrays it then reads have exactly the deck's extents
  if (d->abi_version != SWG_ROI_ABI_VERSION) return fail(err, "refused: boundary descriptor ABI version");
  if (d->mdc != t.mdc || d->msc != t.msc || d->n_bpts != nbnd())
    return fail(err, "refused: boundary set does not match the deck's boundary rows (n_bpts " + std::to_string(d->n_bpts) + " / " +
                         std::to_string(nbnd()) + ", mdc " + std::to_string(d->mdc) + " / " + std::to_string(t.mdc) + ", msc " +
                         std::to_string(d->msc) + " / " + std::to_string(t.msc) + ")");
  if (!d->spectra || !d->xp || !d->yp || !d->spcsig || !d->spcdir) return fail(err, "refused: boundary descriptor with a NULL array");
  try {
    return set_boundary_checked(slot, d, err);
  } catch (const std::bad_alloc&) {
    return fail(err, "refused: host allocation failed while staging the boundary rows (slot unchanged)");
  }
}

bool FullPhysEngine::set_boundary_checked(int32_t slot, const SwgNestBndDesc* d, std::string* err) {
  const TInput& t = base_in_.t;
  std::vector<float> dir1(U(t.mdc));
  for (int32_t id = 0; id < t.mdc; ++id) dir1[U(id)] = t.spcdir[id];
  char why[256] = {0};
  if (swg_nestbnd_validate(d, t.spcsig, dir1.data(), why, static_cast<int32_t>(sizeof why)) != SWG_ROI_OK)
    return fail(err, std::string("refused: ") + why);
  for (int32_t i = 0; i < d->n_bpts; ++i) {
    float x = 0.f, y = 0.f;
    boundary_xy(i, &x, &y);
    if (std::memcmp(&x, &d->xp[i], 4) != 0 || std::memcmp(&y, &d->yp[i], 4) != 0)
      return fail(err, "refused: boundary point " + std::to_string(i) + " is not the deck's boundary row point (coordinates differ)");
  }
  const size_t nb = U(t.nbins());
  std::vector<float> rows(U(d->n_bpts) * nb);
  for (int32_t i = 0; i < d->n_bpts; ++i)
    for (int32_t is = 0; is < t.msc; ++is)
      for (int32_t id = 0; id < t.mdc; ++id) {
        const size_t o = d->layout == SWG_ROI_LAYOUT_DIR_FAST ? U(is) * U(t.mdc) + U(id) : U(id) * U(t.msc) + U(is);
        rows[U(i) * nb + U(is) * U(t.mdc) + U(id)] = d->spectra[U(i) * nb + o];
      }
  return set_boundary_rows(slot, rows.data(), static_cast<int64_t>(rows.size()), err);
}

bool FullPhysEngine::roi_extract(int32_t slot, int32_t roi_backend, int32_t bnaut, int32_t inrhog, FpRoi* out, std::string* err) const {
  if (!created_) return fail(err, "not created");
  if (slot < 0 || slot >= cfg_.capacity) return fail(err, "slot out of range");
  if (!slot_has_state_[U(slot)] || slot_cols_[U(slot)].empty()) return fail(err, "E_STATE: slot has no solved state");
  if (bnaut != 0 && bnaut != 1) return fail(err, "refused: BNAUT must be 0 or 1");
  if (inrhog != 0 && inrhog != 1) return fail(err, "refused: INRHOG must be 0 or 1");
  if (have_bnaut_ && cap_bnaut_ != bnaut) return fail(err, "refused: BNAUT " + std::to_string(bnaut) + " differs from the capsule's " + std::to_string(cap_bnaut_));
  if (roi_backend != SWG_ROI_BACKEND_CPU && roi_backend != SWG_ROI_BACKEND_CUDA) return fail(err, "unknown ROI backend");
  const TInput& t = base_in_.t;
  const size_t np = U(t.mcgrd), nb = U(t.nbins());
  const int32_t nodes = t.mxc * t.myc;
  // quantities: everything whose COMPDA column the deck allocated (QB: JQB, UBOT/URMS: JUBOT; DISSURF: JDSXS or OVEXCV)
  std::vector<int32_t> qty;
  int32_t req[SWG_ROI_NQTY] = {};
  for (int32_t q = 0; q < SWG_ROI_NQTY; ++q) {
    if (q == SWG_ROI_QB && t.jqb <= 1) continue;
    if ((q == SWG_ROI_UBOT || q == SWG_ROI_URMS) && t.jubot <= 1) continue;
    qty.push_back(q);
    req[q] = 1;
  }
  const int bi = roi_backend == SWG_ROI_BACKEND_CUDA ? 1 : 0;
  SwgRoiPlan*& plan = roi_plan_[bi];
  if (plan && (roi_plan_key_[bi][0] != bnaut || roi_plan_key_[bi][1] != inrhog)) {
    swg_roi_plan_destroy(plan);
    plan = nullptr;
  }
  if (!plan) {
    std::vector<int32_t> roi_nodes(U(nodes));
    for (int32_t i = 0; i < nodes; ++i) roi_nodes[U(i)] = i;
    SwgRoiGrid g{SWG_ROI_ABI_VERSION, t.mxc, t.myc, t.mcgrd, t.mdc, t.msc, t.kgrpnt, t.spcsig, t.spcdir};
    SwgRoiSwanParams p;
    swg_roi_default_params(&p);
    p.ddir = t.ddir;                            // SWCOMM3 DDIR
    p.frintf = t.frintf;                        // FRINTF
    p.frinth = std::sqrt(std::exp(t.frintf));   // FRINTH = SQRT(EXP(FRINTF)) (as the coastal engine's harness)
    p.pwtail1 = t.pwtail.empty() ? 4.f : t.pwtail[0];
    p.pi = t.pi;
    p.dnorth = dnorth_;
    p.alcq = alpc_;                             // extractor refuses a rotated grid
    p.depmin = t.depmin;
    p.rho = rho_;
    p.grav = t.grav;
    p.bnaut = bnaut;
    p.inrhog = inrhog;
    p.optg = t.optg;
    p.oned = t.oned;
    p.kreptx = t.kreptx;
    p.icur = t.icur;
    p.iqcm = t.iqcm;
    p.outpar_window = 0;
    SwgRoiSelection sel{SWG_ROI_ABI_VERSION, 1, nodes, roi_nodes.data(), static_cast<int32_t>(qty.size()), qty.data(), 0, nullptr,
                        SWG_ROI_LAYOUT_DIR_FAST, 1, 0};
    if (t.pwtail.empty()) return fail(err, "capsule without PWTAIL");
    const int32_t st = swg_roi_plan_create(roi_backend, &g, &p, &sel, &plan);
    if (st != SWG_ROI_OK) {
      plan = nullptr;
      return fail(err, std::string("roi plan: ") + swg_roi_last_error(nullptr));
    }
    roi_plan_key_[bi][0] = bnaut;
    roi_plan_key_[bi][1] = inrhog;
  }
  const std::vector<float>& a2 = slot_ac2_[U(slot)];
  const std::vector<float>& sc = slot_cols_[U(slot)];
  const int32_t nq = static_cast<int32_t>(qty.size());
  std::vector<float> vals(U(nodes) * U(nq));
  std::vector<uint8_t> wet(U(nodes));
  const float* dsxs_h = jdsxs_ > 1 ? &sc[2 * np] : nullptr;
  int32_t st = SWG_ROI_OK;
  if (roi_backend == SWG_ROI_BACKEND_CPU) {
    SwgRoiState s{SWG_ROI_ABI_VERSION, a2.data(), static_cast<int64_t>(np * nb), static_cast<int64_t>(nb), SWG_ROI_LAYOUT_DIR_FAST, &sc[0],
                  t.jqb > 1 ? &sc[np] : nullptr, dsxs_h, t.jubot > 1 ? &sc[3 * np] : nullptr, static_cast<int64_t>(np)};
    SwgRoiOutputs o{vals.data(), wet.data(), nullptr, nullptr};
    const int32_t act = 0;
    st = swg_roi_extract(plan, &s, &act, 1, &o, nullptr);
  } else {
    // validation path: device copies of the host snapshot (allocated per call, freed below), then the CUDA extractor
    void* dac = nullptr;
    void* dcol = nullptr;
    st = swg_roi_dev_alloc(static_cast<int64_t>(a2.size() * 4), &dac);
    if (st == SWG_ROI_OK) st = swg_roi_dev_alloc(static_cast<int64_t>(sc.size() * 4), &dcol);
    if (st == SWG_ROI_OK) st = swg_roi_dev_copy(dac, a2.data(), static_cast<int64_t>(a2.size() * 4), SWG_ROI_COPY_H2D);
    if (st == SWG_ROI_OK) st = swg_roi_dev_copy(dcol, sc.data(), static_cast<int64_t>(sc.size() * 4), SWG_ROI_COPY_H2D);
    if (st == SWG_ROI_OK) {
      const float* dc = static_cast<const float*>(dcol);
      SwgRoiState s{SWG_ROI_ABI_VERSION, static_cast<const float*>(dac), static_cast<int64_t>(np * nb), static_cast<int64_t>(nb),
                    SWG_ROI_LAYOUT_DIR_FAST, dc, t.jqb > 1 ? dc + np : nullptr, jdsxs_ > 1 ? dc + 2 * np : nullptr,
                    t.jubot > 1 ? dc + 3 * np : nullptr, static_cast<int64_t>(np)};
      SwgRoiOutputs dev{};
      st = swg_roi_plan_outputs(plan, &dev);
      const int32_t act = 0;
      if (st == SWG_ROI_OK) st = swg_roi_extract(plan, &s, &act, 1, &dev, nullptr);
      SwgRoiOutputs host{vals.data(), wet.data(), nullptr, nullptr};
      if (st == SWG_ROI_OK) st = swg_roi_download(plan, nullptr, 1, &host, nullptr);
    }
    if (dac) swg_roi_dev_free(dac);
    if (dcol) swg_roi_dev_free(dcol);
  }
  if (st != SWG_ROI_OK) return fail(err, std::string("roi extract: ") + swg_roi_status_str(st) + ": " + swg_roi_last_error(plan));
  out->values.assign(U(nodes) * SWG_ROI_NQTY, 0.f);
  const uint32_t none = 0xFFFFFFFFu;
  for (size_t i = 0; i < out->values.size(); ++i) std::memcpy(&out->values[i], &none, 4);
  for (int32_t nd = 0; nd < nodes; ++nd)
    for (int32_t j = 0; j < nq; ++j) out->values[U(nd) * SWG_ROI_NQTY + U(qty[U(j)])] = vals[U(nd) * U(nq) + U(j)];
  out->wet = std::move(wet);
  out->nodes = nodes;
  out->nwet = 0;
  for (uint8_t w : out->wet) out->nwet += w != 0;
  std::memcpy(out->requested, req, sizeof req);
  out->bnaut = bnaut;
  out->inrhog = inrhog;
  swg_roi_counters(plan, &out->counters);
  return true;
}

uint64_t FullPhysEngine::tab_budget(const M1PosTables& tab, int32_t n) const {
  const TInput& t = base_in_.t;
  return m1pos_budget_bytes(n, 1, t.mcgrd, t.mdc, t.msc, tab.base.ncols_dev, tab.ws_reals, tab.t.max_width, !tab.sbot.empty(),
                            !tab.coslat.empty(), tab.base.iwind != 0, tab.forcing.frozen_p_ok, tab.base.itriad, tab.base.triad.msc4d,
                            static_cast<int32_t>(tab.af11.size()));
}

uint64_t FullPhysEngine::budget_bytes(int32_t n, int32_t g) const {
  if (g < 0 || g >= static_cast<int32_t>(groups_.size())) return 0;
  return tab_budget(groups_[U(g)]->tab, n);
}

int32_t FullPhysEngine::max_cases(uint64_t vram_cap, int32_t g, int32_t nmax) const {
  // exact capacity of the budget function (not a linear fit): the largest n <= nmax with budget_bytes(n, g) <= vram_cap.
  // m1pos_budget_bytes is non-decreasing in n (every term is a non-negative per-case multiple), so a bisection is exact;
  // the result is re-checked at the boundary (n fits, n + 1 does not, unless n = nmax).
  if (g < 0 || g >= static_cast<int32_t>(groups_.size()) || nmax < 1 || budget_bytes(1, g) > vram_cap) return 0;
  int32_t lo = 1, hi = nmax;
  while (lo < hi) {
    const int32_t mid = lo + (hi - lo + 1) / 2;
    if (budget_bytes(mid, g) <= vram_cap) lo = mid;
    else hi = mid - 1;
  }
  if (budget_bytes(lo, g) > vram_cap || (lo < nmax && budget_bytes(lo + 1, g) <= vram_cap)) return -1;  // not monotone: refuse
  return lo;
}

bool FullPhysEngine::solve_tiled(const int32_t* slots, int32_t n, uint64_t vram_cap, FpReceipt* out, FpTiling* tiling, std::string* err) {
  // Budget-driven tiling: every (group, icond) partition of the request is cut, in request order, into tiles of at most
  // max_cases(vram_cap) slots of that group's exact executor budget; each tile is one solve (its own executor arena of
  // <= vram_cap bytes). vram_cap = 0: no cap (one tile per partition, exactly solve()). A partition whose single case does
  // not fit is refused before anything is solved.
  if (!created_) return fail(err, "not created");
  if (n < 1 || !slots || !out || !tiling) return fail(err, "no slots");
  *tiling = FpTiling{};
  try {
    std::vector<std::pair<int32_t, int32_t>> keys;
    std::vector<std::vector<int32_t>> members;  // indices into slots[]
    for (int32_t i = 0; i < n; ++i) {
      const int32_t s = slots[i];
      if (s < 0 || s >= cfg_.capacity) return fail(err, "slot out of range");
      const auto k = std::make_pair(slot_group_[U(s)], slot_icond_[U(s)]);
      size_t j = 0;
      while (j < keys.size() && keys[j] != k) ++j;
      if (j == keys.size()) {
        keys.push_back(k);
        members.emplace_back();
      }
      members[j].push_back(i);
    }
    std::vector<int32_t> tsz(keys.size());
    for (size_t j = 0; j < keys.size(); ++j) {
      const int32_t np = static_cast<int32_t>(members[j].size());
      const int32_t m = vram_cap == 0 ? np : max_cases(vram_cap, keys[j].first, np);
      if (m < 1)
        return fail(err, "refused: one case of group " + std::to_string(keys[j].first) + " needs " + std::to_string(budget_bytes(1, keys[j].first)) +
                             " bytes, the VRAM cap is " + std::to_string(vram_cap));
      tsz[j] = m;
    }
    bool all_ok = true;
    std::string first;
    for (size_t j = 0; j < keys.size(); ++j) {
      tiling->tile_size.push_back(tsz[j]);
      for (size_t a = 0; a < members[j].size(); a += U(tsz[j])) {
        const size_t b = std::min(members[j].size(), a + U(tsz[j]));
        std::vector<int32_t> ts;
        for (size_t q = a; q < b; ++q) ts.push_back(slots[members[j][q]]);
        std::vector<FpReceipt> r(ts.size());
        std::string e;
        const bool ok = solve(ts.data(), static_cast<int32_t>(ts.size()), r.data(), &e);
        for (size_t q = a; q < b; ++q) out[members[j][q]] = r[q - a];
        tiling->tiles += 1;
        tiling->max_tile_budget = std::max(tiling->max_tile_budget, budget_bytes(static_cast<int32_t>(ts.size()), keys[j].first));
        if (!ok) {
          all_ok = false;
          if (first.empty()) first = e;
        }
      }
    }
    if (!all_ok) return fail(err, first);
    return true;
  } catch (const std::bad_alloc&) {
    return fail(err, "refused: host allocation failed while planning the tiles");
  }
}

bool FullPhysEngine::solve(const int32_t* slots, int32_t n, FpReceipt* out, std::string* err) {
  if (!created_) return fail(err, "not created");
  if (n < 1 || !slots || !out) return fail(err, "no slots");
  try {
    return solve_impl(slots, n, out, err);
  } catch (const std::exception& e) {
    // fail closed: no requested slot keeps a state that a partially finished solve could have left behind
    exec_cache_.reset();
    for (int32_t i = 0; i < n; ++i) {
      const int32_t s = slots[i];
      if (s < 0 || s >= cfg_.capacity) continue;
      slot_has_state_[U(s)] = 0;
      slot_armed_[U(s)] = 0;
      out[i].status = kFpFailed;
    }
    return fail(err, std::string("solve failed (") + e.what() + "): every requested slot lost its state");
  }
}

bool FullPhysEngine::solve_impl(const int32_t* slots, int32_t n, FpReceipt* out, std::string* err) {
  std::vector<uint8_t> seen(U(cfg_.capacity), 0);
  for (int32_t i = 0; i < n; ++i) {
    const int32_t s = slots[i];
    if (s < 0 || s >= cfg_.capacity) return fail(err, "slot out of range");
    if (seen[U(s)]) return fail(err, "duplicate slot");
    seen[U(s)] = 1;
    if (!slot_armed_[U(s)]) return fail(err, "E_STATE: slot " + std::to_string(s) + " is not armed (init after every solve / group update)");
  }
  const TInput& tb = base_in_.t;
  const size_t np = U(tb.mcgrd), nb = U(tb.nbins());
  // partitions (group, icond) in first-appearance order
  std::vector<std::pair<int32_t, int32_t>> keys;
  for (int32_t i = 0; i < n; ++i) {
    const auto k = std::make_pair(slot_group_[U(slots[i])], slot_icond_[U(slots[i])]);
    if (std::find(keys.begin(), keys.end(), k) == keys.end()) keys.push_back(k);
  }
  for (int32_t i = 0; i < n; ++i) {
    out[i] = FpReceipt{};
    out[i].slot = slots[i];
  }
  bool all_ok = true;
  std::string first_err;
  for (const auto& key : keys) {
    const Group& grp = *groups_[U(key.first)];
    const bool warm = key.second == 4;
    std::vector<int32_t> part;  // indices into slots[]
    for (int32_t i = 0; i < n; ++i)
      if (slot_group_[U(slots[i])] == key.first && slot_icond_[U(slots[i])] == key.second) part.push_back(i);
    const int32_t nc = static_cast<int32_t>(part.size());
    std::string e;
    auto part_fail = [&](const std::string& why) {
      for (int32_t i : part) {
        out[i].group = key.first;
        out[i].icond = key.second;
        out[i].status = kFpFailed;
        out[i].why = why;
        slot_has_state_[U(slots[i])] = 0;
        slot_armed_[U(slots[i])] = 0;
        std::vector<float>().swap(slot_seed_[U(slots[i])]);
        slot_seed_kind_[U(slots[i])] = kSeedColdBase;
      }
      if (first_err.empty()) first_err = why;
      all_ok = false;
    };
    // R4: reuse the cached executor only for the same (group, icond, ncase); its epoch must be the live group's (checked
    // here and again before the launch). Any other key frees it first: at most one executor arena is ever allocated.
    ExecCache* xc = exec_cache_.get();
    if (xc && xc->group == key.first && xc->icond == key.second && xc->ncase == nc) {
      if (!fp_epoch_check(xc->epoch, grp.table_epoch, &e)) {
        exec_cache_.reset();
        part_fail(e);
        continue;
      }
      ++exec_reuses_;
    } else {
      exec_cache_.reset();
      auto fresh = std::make_unique<ExecCache>();
      fresh->iw = grp.in;
      fresh->tw = grp.tab;
      fresh->group = key.first;
      fresh->icond = key.second;
      fresh->ncase = nc;
      fresh->epoch = grp.table_epoch;  // the epoch of the tables uploaded by create_m1pos below
      if (warm) {
        fresh->iw.t.icond = 4;     // SWAN INIT HOTSTART: no SPREDT predictor (m1pos_solve.cpp:178, swancom1.ftn)
        fresh->tw.precor = false;  // m1pos_case.cpp:759 PRECOR = IWIND >= 3 && NSTATC == 0 && ICOND /= 4
#if SWG_BATCH_FP_MUTANTS
        if (cfg_.mutant == kFpMutStalePrecor) fresh->tw.precor = grp.tab.precor;
        if (cfg_.mutant == kFpMutStaleIcond) fresh->iw.t.icond = grp.in.t.icond;
#endif
      }
      fresh->ex = make_m1pos_exec(cfg_.backend, fresh->tw.mode, false, &e);
      if (!fresh->ex) {
        part_fail(e);
        continue;
      }
      TExecSpec spec;
      spec.ncase = nc;
      spec.tab = &fresh->tw.t;
      spec.spcsig = fresh->iw.t.spcsig;
      spec.ac1 = false;
      spec.executor = cfg_.executor;
      spec.mapping = mapping_ == "auto" ? fp_default_mapping(cfg_.backend, cfg_.executor, nc) : mapping_;
      fresh->budget = tab_budget(fresh->tw, nc);
      spec.budget_bytes = fresh->budget;
      M1PosExecOptions eopt;
      if (!fresh->ex->create_m1pos(spec, fresh->tw, eopt, &e)) {
        part_fail(e);
        continue;
      }
      exec_cache_ = std::move(fresh);
      xc = exec_cache_.get();
    }
    M1PosExec* ex = xc->ex.get();
    const uint64_t budget = xc->budget;
    M1PosSolveConfig scfg;
    M1PosSolver solver(xc->iw, xc->tw, ex, scfg, nc);
    std::vector<real> cols(U(xc->tw.base.ncols_dev) * np);
    solver.pack_m1cols(grp.compda.data(), cols.data());
    bool ok = true;
    for (int32_t c = 0; c < nc && ok; ++c) {
      const size_t s = U(slots[part[U(c)]]);
      const float* seed = nullptr;
      ok = seed_ptr(s, &seed, &e) && ex->upload_state(c, seed, nullptr, &e) && ex->upload_m1cols(c, cols.data(), &e);
    }
    std::vector<float>().swap(upload_buf_);  // host RAM: the staging buffer never coexists with the D2H staging below
    if (ok) ok = fp_epoch_check(xc->epoch, groups_[U(key.first)]->table_epoch, &e);  // R4: right before the launch
    if (ok) ok = ex->reset_counters(&e) && solver.begin(&e) && solver.run(&e);
    unsigned long long cnt[kM1NumCounters] = {};
    if (ok) ok = ex->m1_counters(-1, cnt, &e);
    if (ok) {
      const std::string unc = m1pos_uncovered_events(cnt);
      if (!unc.empty()) {
        ok = false;
        e = "uncovered arm reached (fail closed): " + unc;
      }
    }
    // D2H straight into the slot's snapshot (no staged copy: host RAM = one AC2 per slot). The slot's state flag is cleared
    // first: a failure below leaves every slot of the partition without state (part_fail), as before.
    for (int32_t c = 0; c < nc && ok; ++c) {
      const size_t s = U(slots[part[U(c)]]);
      slot_has_state_[s] = 0;
      slot_ac2_[s].resize(np * nb);
      ok = ex->download_state(c, slot_ac2_[s].data(), nullptr, nullptr, &e);
    }
    std::vector<std::vector<float>> staged_cols(U(nc));
    // ROI columns of every case: the device columns materialised into a COMPDA copy exactly as the hosted session
    // (m1pos_session.cpp: download_m1cols + M1PosSolver::materialize), then DEP2 / QB / DSXS / UBOT kept per slot
    if (ok) {
      std::vector<float> cd(grp.compda.size());
      const int32_t jc[4] = {tb.jdp2, tb.jqb, jdsxs_, tb.jubot};
      for (int32_t c = 0; c < nc && ok; ++c) {
        ok = ex->download_m1cols(c, cols.data(), &e);
        if (!ok) break;
        std::memcpy(cd.data(), grp.compda.data(), cd.size() * 4);
        ok = solver.materialize(c, cols.data(), solver.iters_begun(c), solver.iters_done(c), cd.data(), &e);  // B1: checked
        if (!ok) break;
        std::vector<float>& sc = staged_cols[U(c)];
        sc.assign(4 * np, 0.f);
        for (int q = 0; q < 4; ++q)
          if (jc[q] > 1) std::memcpy(&sc[U(q) * np], cd.data() + U(jc[q] - 1) * np, np * 4);
      }
    }
    if (!ok) {
      exec_cache_.reset();  // an executor that failed mid-solve is never reused
      part_fail(e);
      continue;
    }
    const TExecReport rep = ex->report();
    for (int32_t c = 0; c < nc; ++c) {
      const int32_t i = part[U(c)];
      const size_t s = U(slots[i]);
      FpReceipt& r = out[i];
      r.group = key.first;
      r.icond = key.second;
      r.arena_bytes = rep.arena_bytes;
      r.budget_bytes = budget;
      const auto& lg = solver.log(c);
      r.iterations = static_cast<int32_t>(lg.size());
      bool nonfin = false;
      for (const TIterRecord& rec : lg) {
        r.accur.push_back(rec.accur);
        nonfin = nonfin || rec.nonfinite != 0;
      }
      r.accur_last = lg.empty() ? 0.f : lg.back().accur;
      if (nonfin) {
        r.status = kFpFailed;
        r.why = "non-finite moment at a wet point";
        slot_has_state_[s] = 0;
        all_ok = false;
      } else {
        r.status = (!lg.empty() && lg.back().stop) ? kFpConverged : kFpMaxIter;
        slot_cols_[s] = std::move(staged_cols[U(c)]);
        slot_has_state_[s] = 1;
      }
      slot_armed_[s] = 0;
      std::vector<float>().swap(slot_seed_[s]);  // a RESET_FROM copy is consumed by its solve
      slot_seed_kind_[s] = kSeedColdBase;
    }
  }
  if (!all_ok && err) *err = first_err;
  return all_ok;
}

bool FullPhysEngine::download(int32_t slot, std::vector<float>* ac2, std::string* err) const {
  if (!created_) return fail(err, "not created");
  if (slot < 0 || slot >= cfg_.capacity) return fail(err, "slot out of range");
  if (!slot_has_state_[U(slot)]) return fail(err, "E_STATE: slot has no solved state");
  *ac2 = slot_ac2_[U(slot)];
  return true;
}

const float* FullPhysEngine::state_view(int32_t slot, int64_t* n) const {
  if (!created_ || slot < 0 || slot >= cfg_.capacity || !slot_has_state_[U(slot)]) return nullptr;
  if (n) *n = static_cast<int64_t>(slot_ac2_[U(slot)].size());
  return slot_ac2_[U(slot)].data();
}

uint32_t FullPhysEngine::group_crc(int32_t g) const {
  if (g < 0 || g >= static_cast<int32_t>(groups_.size())) return 0;
  const Group& G = *groups_[U(g)];
  const M1PosTables& T = G.tab;
  uint32_t c = 0;
  c = crcv(c, G.compda);
  c = crcv(c, G.botlev);
  c = crc32_update(c, &G.wlev, 4);
  c = crcv(c, T.dep2);
  c = crcv(c, T.t.kwave);
  c = crcv(c, T.t.cgo);
  c = crcv(c, T.t.sinh2);
  c = crc_sbot(c, T.sbot);
  c = crcv(c, T.frcoef);
  for (int s = 0; s < 4; ++s) c = crc_state(c, T.t.level_state[s]);
  c = crcv(c, T.forcing.wpt);
  c = crcv(c, T.forcing.dirdis);
  c = crcv(c, T.forcing.fz_halfp);
  c = crcv(c, T.forcing.fz_f2pow);
  c = crcv(c, T.forcing.fz_fac2);
  c = crcv(c, T.sigpow6);
  c = crcv(c, T.coslat);
  c = crcv(c, T.tanlat);
  c = crcv(c, T.qtl1);
  c = crcv(c, T.lta_qtl2);
  c = crcv(c, T.af11);
  c = crcv(c, T.pair_is1);
  c = crcv(c, T.pair_is2);
  c = crcv(c, T.t.ecos);
  c = crcv(c, T.t.esin);
  c = crcv(c, T.t.sigpow);
  c = crc_schedule(c, T.t);  // task geometry (SWGEOM) + level schedule + conflict DAG of the 4 sweeps (Sol r1 #6)
  const uint8_t pre = T.precor ? 1 : 0;
  c = crc32_update(c, &pre, 1);
  const int32_t md = static_cast<int32_t>(T.mode);
  c = crc32_update(c, &md, 4);
  return c;
}

uint32_t FullPhysEngine::slot_crc(int32_t slot) const {
  if (slot < 0 || slot >= cfg_.capacity) return 0;
  const size_t s = U(slot);
  uint32_t c = 0;
  c = crcv(c, slot_ac2_[s]);
  c = crcv(c, slot_seed_[s]);
  c = crcv(c, slot_bnd_[s]);
  c = crcv(c, slot_cols_[s]);
  const int32_t f[5] = {slot_group_[s], slot_has_state_[s], slot_armed_[s], slot_icond_[s], slot_seed_kind_[s]};
  c = crc32_update(c, f, sizeof f);
  return c;
}

bool FullPhysEngine::fresh_compare(int32_t g, const std::string& capsule_path, FreshDiff* d, std::string* err) const {
  if (!created_) return fail(err, "not created");
  if (g < 0 || g >= cfg_.ngroups) return fail(err, "group out of range");
  *d = FreshDiff{};
  Capsule cap;
  if (!cap.load(capsule_path, err)) return false;
  CapsuleSource src(cap);
  M1PosInput in;
  if (!load_m1pos_input(src, &in, err)) return false;
  std::string why;
  if (!m1pos_admissible(in, &why)) return fail(err, "reference capsule refused: " + why);
  const TInput& t = in.t;
  if (t.mcgrd != mcgrd() || t.mcmvar != base_in_.t.mcmvar || t.mdc != base_in_.t.mdc || t.msc != base_in_.t.msc)
    return fail(err, "reference capsule has another grid");
  M1PosTables fresh;
  if (!build_m1pos_tables(in, M1PosBuildOptions{}, &fresh, err)) return false;
  const Group& G = *groups_[U(g)];
  const M1PosTables& T = G.tab;
  auto note = [&](const char* what, int64_t nd) {
    if (nd && d->first.empty()) d->first = what;
    return nd;
  };
  {
    const std::vector<float> fc(t.compda, t.compda + U(t.mcgrd) * U(t.mcmvar));
    d->compda = note("compda", ndiff(G.compda, fc, &d->compared));
    if (d->compda != 0 && fc.size() == G.compda.size()) {  // name the first differing COMPDA column (1-based)
      const size_t np = U(t.mcgrd);
      for (int32_t j = 1; j <= t.mcmvar; ++j)
        if (std::memcmp(&G.compda[U(j - 1) * np], &fc[U(j - 1) * np], np * 4) != 0) {
          d->first = "compda column " + std::to_string(j);
          break;
        }
    }
  }
  d->dep2 = note("dep2", ndiff(T.dep2, fresh.dep2, &d->compared));
  d->kwave = note("kwave", ndiff(T.t.kwave, fresh.t.kwave, &d->compared));
  d->cgo = note("cgo", ndiff(T.t.cgo, fresh.t.cgo, &d->compared));
  d->sinh2 = note("sinh2", ndiff(T.t.sinh2, fresh.t.sinh2, &d->compared));
  d->sbot = note("sbot", ndiff_sbot(T.sbot, fresh.sbot, &d->compared));
  for (int s = 0; s < 4; ++s) d->task_state += note("task_state", ndiff_state(T.t.level_state[s], fresh.t.level_state[s], &d->compared));
  d->forcing = note("forcing", ndiff(T.forcing.wpt, fresh.forcing.wpt, &d->compared) + ndiff(T.forcing.dirdis, fresh.forcing.dirdis, &d->compared) +
                                   ndiff(T.forcing.fz_halfp, fresh.forcing.fz_halfp, &d->compared) +
                                   ndiff(T.forcing.fz_f2pow, fresh.forcing.fz_f2pow, &d->compared) +
                                   ndiff(T.forcing.fz_fac2, fresh.forcing.fz_fac2, &d->compared));
  int64_t other = ndiff(T.sigpow6, fresh.sigpow6, &d->compared) + ndiff(T.coslat, fresh.coslat, &d->compared) +
                  ndiff(T.frcoef, fresh.frcoef, &d->compared) +
                  ndiff(T.tanlat, fresh.tanlat, &d->compared) + ndiff(T.qtl1, fresh.qtl1, &d->compared) +
                  ndiff(T.lta_qtl2, fresh.lta_qtl2, &d->compared) + ndiff(T.af11, fresh.af11, &d->compared) +
                  ndiff(T.t.ecos, fresh.t.ecos, &d->compared) + ndiff(T.t.esin, fresh.t.esin, &d->compared);
  other += ndiff(T.t.sigpow, fresh.t.sigpow, &d->compared) + ndiff_i16(T.pair_is1, fresh.pair_is1, &d->compared) +
           ndiff_i16(T.pair_is2, fresh.pair_is2, &d->compared);
  other += (T.precor != fresh.precor) + (T.mode != fresh.mode) + (T.forcing.frozen_p_ok != fresh.forcing.frozen_p_ok);
  d->other = note("other", other);
  // task geometry (every SWGEOM / KCGRD field) and the complete schedule, word for word (Sol r1 #6: rewetting fills SWGEOM
  // coefficients that were 0 on dry tasks, tcase.cpp:769-786 — a length check alone cannot see a stale coefficient)
  {
    std::string gf;
    d->geom = ndiff_schedule(T.t, fresh.t, &d->compared, &gf);
    if (d->geom && d->first.empty()) d->first = gf;
  }
  return true;
}

}  // namespace batch
}  // namespace swg
