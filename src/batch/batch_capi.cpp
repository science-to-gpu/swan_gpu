// C ABI of the inverse-batch engine (lane m2-inverse-engine): see batch_capi.h. Every entry point validates its
// arguments before it touches the engine; a handle serialises its calls (one mutex); errors are kept per handle.
#include "batch/batch_capi.h"

#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include "batch/batch_engine.h"

struct SwgBatch {
  std::mutex mu;
  std::unique_ptr<swg::batch::Engine> e;
  std::string err;
  int32_t backend = 0;
};

namespace {

thread_local std::string g_create_err;

int32_t classify(const std::string& e) {
  if (e.find("refused") != std::string::npos || e.find("compiled out") != std::string::npos) return SWG_BATCH_E_UNSUPPORTED;
  if (e.find("arena needs") != std::string::npos) return SWG_BATCH_E_VRAM;
  if (e.find("out of range") != std::string::npos) return SWG_BATCH_E_RANGE;
  if (e.find("not initialised") != std::string::npos || e.find("without a state") != std::string::npos ||
      e.find("has no state") != std::string::npos || e.find("re-initialised") != std::string::npos)
    return SWG_BATCH_E_STATE;
  if (e.find("batch cuda") != std::string::npos || e.find("cuda") != std::string::npos) return SWG_BATCH_E_DEVICE;
  return SWG_BATCH_E_ARG;
}

void copy_str(char* dst, size_t n, const std::string& s) {
  if (!dst || n == 0) return;
  const size_t m = s.size() < n - 1 ? s.size() : n - 1;
  std::memcpy(dst, s.data(), m);
  dst[m] = 0;
}

#define SWG_BATCH_LOCK(b)                                \
  if (!(b)) return SWG_BATCH_E_ARG;                      \
  std::lock_guard<std::mutex> lock_((b)->mu);            \
  if (!(b)->e) return SWG_BATCH_E_CLOSED

int32_t err_of(SwgBatch* b, const std::string& e) {
  b->err = e;
  return classify(e);
}

}  // namespace

extern "C" {

int32_t swg_batch_abi_version(void) { return SWG_BATCH_ABI_VERSION; }
int32_t swg_batch_have_cuda(void) { return swg::batch::have_bexec_cuda() ? 1 : 0; }

const char* swg_batch_status_str(int32_t s) {
  switch (s) {
    case SWG_BATCH_OK: return "ok";
    case SWG_BATCH_E_ARG: return "invalid argument";
    case SWG_BATCH_E_UNSUPPORTED: return "unsupported (fail closed)";
    case SWG_BATCH_E_RANGE: return "out of range";
    case SWG_BATCH_E_STATE: return "invalid state";
    case SWG_BATCH_E_REFUSED: return "update refused (arm without an oracle fixture)";
    case SWG_BATCH_E_NOBACKEND: return "backend not available";
    case SWG_BATCH_E_DEVICE: return "device error";
    case SWG_BATCH_E_VRAM: return "does not fit the memory budget";
    case SWG_BATCH_E_ABI: return "ABI version mismatch";
    case SWG_BATCH_E_CLOSED: return "handle closed";
    default: return "unknown status";
  }
}

void swg_batch_default_config(SwgBatchConfig* c) {
  if (!c) return;
  std::memset(c, 0, sizeof *c);
  c->abi_version = SWG_BATCH_ABI_VERSION;
  c->backend = swg::batch::have_bexec_cuda() ? SWG_BATCH_BACKEND_CUDA : SWG_BATCH_BACKEND_CPU;
  c->capacity = 1;
  c->ngroups = 1;
}

const char* swg_batch_last_error(const SwgBatch* b) { return b ? b->err.c_str() : g_create_err.c_str(); }

static int32_t create_impl(const SwgBatchConfig* cfg, const char* capsule_path, bool plan_only, SwgBatch** out, int64_t* bytes);

int32_t swg_batch_create(const SwgBatchConfig* cfg, const char* capsule_path, SwgBatch** out) {
  return create_impl(cfg, capsule_path, false, out, nullptr);
}

static int32_t create_impl(const SwgBatchConfig* cfg, const char* capsule_path, bool plan_only, SwgBatch** out, int64_t* bytes) {
  g_create_err.clear();
  if (!out) return SWG_BATCH_E_ARG;
  *out = nullptr;
  if (!cfg || !capsule_path) {
    g_create_err = "null config or capsule path";
    return SWG_BATCH_E_ARG;
  }
  if (cfg->abi_version != SWG_BATCH_ABI_VERSION) {
    g_create_err = "abi_version mismatch";
    return SWG_BATCH_E_ABI;
  }
  if (cfg->backend != SWG_BATCH_BACKEND_CPU && cfg->backend != SWG_BATCH_BACKEND_CUDA) {
    g_create_err = "unknown backend";
    return SWG_BATCH_E_ARG;
  }
  if (cfg->backend == SWG_BATCH_BACKEND_CUDA && !swg::batch::have_bexec_cuda()) {
    g_create_err = "no cuda backend / device";
    return SWG_BATCH_E_NOBACKEND;
  }
  if (cfg->capacity < 1 || cfg->ngroups < 1 || cfg->ngroups > cfg->capacity || cfg->budget_bytes < 0 || !std::isfinite(cfg->wlev)) {
    g_create_err = "capacity >= 1, 1 <= ngroups <= capacity, budget >= 0, finite wlev required";
    return SWG_BATCH_E_ARG;
  }
  if (std::memchr(cfg->executor, 0, sizeof cfg->executor) == nullptr) {
    g_create_err = "executor name not terminated";
    return SWG_BATCH_E_ARG;
  }
  swg::batch::EngineConfig ec;
  ec.backend = cfg->backend == SWG_BATCH_BACKEND_CUDA ? "cuda" : "cpu";
  ec.capacity = cfg->capacity;
  ec.ngroups = cfg->ngroups;
  ec.device = cfg->device;
  ec.mutant = cfg->mutant;
  ec.budget = static_cast<uint64_t>(cfg->budget_bytes);
  ec.wlev = cfg->wlev;
  ec.executor = cfg->executor[0] ? std::string(cfg->executor) : std::string("levels");
  std::unique_ptr<SwgBatch> b(new (std::nothrow) SwgBatch());
  if (!b) return SWG_BATCH_E_VRAM;
  b->e.reset(new (std::nothrow) swg::batch::Engine());
  if (!b->e) return SWG_BATCH_E_VRAM;
  std::string err;
  ec.plan_only = plan_only;
  if (!b->e->create(capsule_path, ec, &err)) {
    g_create_err = err;
    return classify(err);
  }
  if (plan_only) {
    *bytes = static_cast<int64_t>(b->e->planned_bytes());
    return SWG_BATCH_OK;  // the handle is not returned (nothing allocated, nothing usable)
  }
  b->backend = cfg->backend;
  *out = b.release();
  return SWG_BATCH_OK;
}

int32_t swg_batch_plan_bytes(const SwgBatchConfig* cfg, const char* capsule_path, int64_t* bytes) {
  if (!bytes) {
    g_create_err = "null bytes";
    return SWG_BATCH_E_ARG;
  }
  *bytes = 0;
  SwgBatch* h = nullptr;
  const int32_t st = create_impl(cfg, capsule_path, true, &h, bytes);
  if (h) swg_batch_destroy(h);
  return st;
}

void swg_batch_destroy(SwgBatch* b) {
  if (!b) return;
  {
    std::lock_guard<std::mutex> lock(b->mu);
    if (b->e) {
      std::string e;
      b->e->synchronize(&e);
      b->e.reset();
    }
  }
  delete b;
}

int32_t swg_batch_info(SwgBatch* b, SwgBatchInfo* out) {
  SWG_BATCH_LOCK(b);
  if (!out) return SWG_BATCH_E_ARG;
  std::memset(out, 0, sizeof *out);
  const swg::batch::Engine& e = *b->e;
  const swg::TInput& t = e.input().t;
  out->abi_version = SWG_BATCH_ABI_VERSION;
  out->backend = b->backend;
  out->capacity = e.config().capacity;
  out->ngroups = e.config().ngroups;
  out->mxc = t.mxc;
  out->myc = t.myc;
  out->mcgrd = t.mcgrd;
  out->mdc = t.mdc;
  out->msc = t.msc;
  out->mcmvar = t.mcmvar;
  out->nbnd = e.nbnd();
  out->itermx = t.itermx;
  out->arena_bytes = static_cast<int64_t>(e.stats().arena_bytes);
  out->depmin = t.depmin;
  out->wlev = e.config().wlev;
  // the base deck's parameters (fixed at create), never a group's current (updatable) ones
  out->psurf1 = e.base_params().psurf1;
  out->psurf2 = e.base_params().psurf2;
  out->cfjon = e.base_params().cfjon;
  for (size_t i = 0; i < 40 && i < t.pnums.size(); ++i) out->pnums[i] = t.pnums[i];
  return SWG_BATCH_OK;
}

int32_t swg_batch_update_bathymetry(SwgBatch* b, int32_t group, const SwgBathyDesc* d, SwgBathyReport* rep) {
  SWG_BATCH_LOCK(b);
  if (!d || d->abi_version != SWG_BATCH_ABI_VERSION) return err_of(b, "null descriptor or abi_version mismatch");
  if (d->layout != SWG_BATCH_BOT_NODES && d->layout != SWG_BATCH_BOT_COMPRESSED) return err_of(b, "bad BOTLEV layout");
  if (d->device_mem && b->backend != SWG_BATCH_BACKEND_CUDA) return err_of(b, "refused: device BOTLEV on the cpu backend");
  std::string e;
  if (d->device_mem && d->stream && !b->e->reader_fence(d->stream, &e)) return err_of(b, e);
  swg::batch::GroupParams gp;
  gp.wlev = d->wlev;
  gp.psurf1 = d->psurf1;
  gp.psurf2 = d->psurf2;
  gp.cfjon = d->cfjon;
  swg::batch::UpdateReport r;
  if (!b->e->update_group(group, d->botlev, d->layout, d->device_mem != 0, gp, &r, &e)) return err_of(b, e);
  if (rep) {
    std::memset(rep, 0, sizeof *rep);
    rep->accepted = r.accepted ? 1 : 0;
    rep->set = r.set;
    using namespace swg::batch;
    rep->wet = r.cnt[kBCntWet];
    rep->kscip_deep = r.cnt[kBCntKsDeep];
    rep->kscip_mid = r.cnt[kBCntKsMid];
    rep->sbot_on = r.cnt[kBCntSbotOn];
    rep->sectors = r.cnt[kBCntSectors];
    rep->dry_tasks = r.cnt[kBCntDryTasks];
    rep->sordup_tasks = r.cnt[kBCntSordupTasks];
    rep->cadzero_tasks = r.cnt[kBCntCadZeroTasks];
    for (int32_t i = 0; i < kBNumRefuse; ++i) rep->refused_counts[i] = r.cnt[kBRefuse[i]];
    rep->refused_counts[9] = r.bnd_dry;
    rep->seconds = r.seconds;
    copy_str(rep->reason, sizeof rep->reason, r.why);
  }
  if (!r.accepted) {
    b->err = "update refused: " + r.why;
    return SWG_BATCH_E_REFUSED;
  }
  return SWG_BATCH_OK;
}

int32_t swg_batch_assign(SwgBatch* b, const int32_t* slots, const int32_t* groups, int32_t n) {
  SWG_BATCH_LOCK(b);
  std::string e;
  if (!b->e->assign(slots, groups, n, &e)) return err_of(b, e);
  return SWG_BATCH_OK;
}

int32_t swg_batch_init(SwgBatch* b, const int32_t* slots, int32_t n, int32_t mode, const int32_t* src_slots) {
  SWG_BATCH_LOCK(b);
  std::string e;
  if (!b->e->init(slots, n, mode, src_slots, &e)) return err_of(b, e);
  return SWG_BATCH_OK;
}

int32_t swg_batch_set_boundary(SwgBatch* b, int32_t slot, const SwgNestBndDesc* d) {
  SWG_BATCH_LOCK(b);
  std::string e;
  if (!b->e->set_boundary(slot, d, &e)) return err_of(b, e);
  return SWG_BATCH_OK;
}

int32_t swg_batch_boundary(SwgBatch* b, float* xp, float* yp, float* spectra) {
  SWG_BATCH_LOCK(b);
  const swg::batch::BPlan& p = b->e->plan();
  const swg::TInput& t = b->e->input().t;
  const size_t n = p.bnd_k.size();
  for (size_t i = 0; i < n; ++i) {
    const int32_t node = p.knode[static_cast<size_t>(p.bnd_k[i])];
    if (xp) xp[i] = t.xcgrid[node];
    if (yp) yp[i] = t.ycgrid[node];
  }
  if (spectra && n) std::memcpy(spectra, p.base_bnd.data(), n * static_cast<size_t>(p.nb) * sizeof(float));
  return SWG_BATCH_OK;
}

int32_t swg_batch_copy_boundary(SwgBatch* b, int32_t dst_slot, int32_t src_slot) {
  SWG_BATCH_LOCK(b);
  std::string e;
  if (!b->e->copy_boundary(dst_slot, src_slot, &e)) return err_of(b, e);
  return SWG_BATCH_OK;
}

int32_t swg_batch_solve(SwgBatch* b, const int32_t* slots, int32_t n, SwgBatchReceipt* receipts) {
  SWG_BATCH_LOCK(b);
  if (n < 1 || !slots || !receipts) return err_of(b, "bad solve arrays");
  std::vector<swg::batch::Receipt> r(static_cast<size_t>(n));
  std::string e;
  if (!b->e->solve(slots, n, r.data(), &e)) return err_of(b, e);
  const swg::TInput& t = b->e->input().t;
  auto P = [&](int k) { return t.pnums[static_cast<size_t>(k - 1)]; };
  for (int32_t i = 0; i < n; ++i) {
    SwgBatchReceipt& o = receipts[i];
    std::memset(&o, 0, sizeof o);
    o.abi_version = SWG_BATCH_ABI_VERSION;
    o.slot = r[static_cast<size_t>(i)].slot;
    o.group = r[static_cast<size_t>(i)].group;
    o.status = r[static_cast<size_t>(i)].status;
    o.init_mode = r[static_cast<size_t>(i)].init_mode;
    o.icond = r[static_cast<size_t>(i)].icond;
    o.iterations = r[static_cast<size_t>(i)].iterations;
    o.mxitst = t.itermx;
    o.wet_points = r[static_cast<size_t>(i)].wet_points;
    o.accur_last = r[static_cast<size_t>(i)].accur_last;
    o.max_dhs = r[static_cast<size_t>(i)].max_dhs;
    o.max_dtm = r[static_cast<size_t>(i)].max_dtm;
    o.dabs = P(2);
    o.drel = P(1);
    o.curvat = P(15);
    o.npnts = P(4);
    o.dtabs = P(3);
    o.curvt = P(16);
    o.stopc_kind = static_cast<int32_t>(P(21));
    copy_str(o.reason, sizeof o.reason, r[static_cast<size_t>(i)].why);
  }
  return SWG_BATCH_OK;
}

int32_t swg_batch_state(SwgBatch* b, SwgRoiState* out) {
  SWG_BATCH_LOCK(b);
  if (!out) return SWG_BATCH_E_ARG;
  *out = b->e->roi_state();
  return SWG_BATCH_OK;
}

int32_t swg_batch_stream_wait(SwgBatch* b, void* stream) {
  SWG_BATCH_LOCK(b);
  std::string e;
  if (!b->e->stream_wait(stream, &e)) return err_of(b, e);
  return SWG_BATCH_OK;
}

int32_t swg_batch_reader_fence(SwgBatch* b, void* stream) {
  SWG_BATCH_LOCK(b);
  std::string e;
  if (!b->e->reader_fence(stream, &e)) return err_of(b, e);
  return SWG_BATCH_OK;
}

int32_t swg_batch_synchronize(SwgBatch* b) {
  SWG_BATCH_LOCK(b);
  std::string e;
  if (!b->e->synchronize(&e)) return err_of(b, e);
  return SWG_BATCH_OK;
}

int32_t swg_batch_download(SwgBatch* b, int32_t slot, float* ac2, float* compda) {
  SWG_BATCH_LOCK(b);
  std::string e;
  if (!b->e->download(slot, ac2, compda, &e)) return err_of(b, e);
  return SWG_BATCH_OK;
}

int32_t swg_batch_group_of(SwgBatch* b, int32_t slot, int32_t* group) {
  SWG_BATCH_LOCK(b);
  if (!group) return SWG_BATCH_E_ARG;
  const int32_t g = b->e->group_of(slot);
  if (g < 0) return SWG_BATCH_E_RANGE;
  *group = g;
  return SWG_BATCH_OK;
}

int32_t swg_batch_grid(SwgBatch* b, int32_t* kgrpnt, float* spcsig, float* spcdir, SwgRoiSwanParams* params) {
  SWG_BATCH_LOCK(b);
  const swg::TInput& t = b->e->input().t;
  float rho = 0.f, dnorth = 0.f;
  if (params && (!b->e->capsule().get_f32("RHO", &rho) || !b->e->capsule().get_f32("DNORTH", &dnorth)))
    return err_of(b, "refused: capsule without RHO / DNORTH");
  if (kgrpnt) std::memcpy(kgrpnt, t.kgrpnt, static_cast<size_t>(t.mxc) * static_cast<size_t>(t.myc) * 4);
  if (spcsig) std::memcpy(spcsig, t.spcsig, static_cast<size_t>(t.msc) * 4);
  if (spcdir) std::memcpy(spcdir, t.spcdir, static_cast<size_t>(t.mdc) * 6 * 4);
  if (params) {
    swg_roi_default_params(params);
    params->ddir = t.ddir;
    params->frintf = t.frintf;
    params->frinth = std::sqrt(std::exp(t.frintf));  // SWAN SSFILL REAL*4: SQRT(EXP(FRINTF)) (glibc expf, IEEE sqrt)
    params->pwtail1 = t.pwtail[0];
    params->pi = t.pi;
    params->depmin = t.depmin;
    params->grav = t.grav;
    params->rho = rho;        // the deck's RHO (SET RHO; host/src/swghost.f90 PUTR 'RHO')
    params->dnorth = dnorth;  // the deck's DNORTH (SET NOR; PUTR 'DNORTH')
  }
  return SWG_BATCH_OK;
}

int32_t swg_batch_check_solved(SwgBatch* b, const int32_t* slots, int32_t n) {
  SWG_BATCH_LOCK(b);
  if (n < 0 || (n > 0 && !slots)) return err_of(b, "bad slot array");
  for (int32_t i = 0; i < n; ++i) {
    if (slots[i] < 0 || slots[i] >= b->e->config().capacity) return err_of(b, "slot " + std::to_string(slots[i]) + " out of range");
    if (!b->e->solved(slots[i])) {
      b->err = "slot " + std::to_string(slots[i]) + " holds no solved state";
      return SWG_BATCH_E_STATE;
    }
  }
  return SWG_BATCH_OK;
}

}  // extern "C"
