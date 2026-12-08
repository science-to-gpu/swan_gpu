// roi_cpu.cpp -- C ABI front end (validation, plans, tiler, inverse-pipeline scaffold) and the cpu backend of the
// swanout1-exact ROI extractor (lane m2-roi-extract).  The point arithmetic lives in roi_extract.h (single source).
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>

#include "roi/roi_internal.h"

using swg::roi::RoiNode;

namespace {

thread_local std::string g_err;  // last create-time error of the calling thread

int32_t fail(std::string* sink, int32_t code, const char* fmt, ...) __attribute__((format(printf, 3, 4)));
int32_t fail(std::string* sink, int32_t code, const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  *sink = buf;
  return code;
}

bool finite_f(float x) { return std::isfinite(x); }

void put_reason(char* reason, int32_t len, const char* msg) {
  if (reason == nullptr || len <= 0) return;
  std::snprintf(reason, static_cast<size_t>(len), "%s", msg);
}

// Row / tail accessors of the cpu backend (same SWG_FN point routines as the device).
struct GlobalRow {
  const float* p;
  int32_t id, layout, mdc, msc;
  float operator()(int32_t is) const { return p[swg::roi::spec_off(layout, id, is, mdc, msc)]; }
};
struct ArrayTail {
  const float* t;
  float operator()(int32_t id) const { return t[id]; }
};

}  // namespace

extern "C" {

void swg_roi_default_params(SwgRoiSwanParams* p) {
  if (p == nullptr) return;
  std::memset(p, 0, sizeof *p);
  p->abi_version = SWG_ROI_ABI_VERSION;
  p->pwtail1 = 4.0f;    // swanmain.ftn:1280
  p->dnorth = 90.0f;    // swanmain.ftn:1275
  p->depmin = 0.05f;
  p->rho = 1025.0f;
  p->grav = 9.81f;
  p->optg = 1;
  // OVEXCV defaults, swanmain.ftn:1923-2127 (IVTYPE 10, 11, 12, 53, 13, 16, 8, 55, 6, 14, 4, 34)
  p->ovexcv[SWG_ROI_HS] = -9.0f;
  p->ovexcv[SWG_ROI_TM01] = -9.0f;
  p->ovexcv[SWG_ROI_RTP] = -9.0f;
  p->ovexcv[SWG_ROI_TPS] = -9.0f;
  p->ovexcv[SWG_ROI_DIR] = -999.0f;
  p->ovexcv[SWG_ROI_DSPR] = -9.0f;
  p->ovexcv[SWG_ROI_QB] = -1.0f;
  p->ovexcv[SWG_ROI_DISSURF] = -9.0f;
  p->ovexcv[SWG_ROI_UBOT] = -10.0f;
  p->ovexcv[SWG_ROI_PDIR] = -999.0f;
  p->ovexcv[SWG_ROI_DEP] = -99.0f;
  p->ovexcv[SWG_ROI_URMS] = -9.0f;
}

int32_t swg_roi_abi_version(void) { return SWG_ROI_ABI_VERSION; }
int32_t swg_roi_have_cuda(void) { return swg::roi::cuda_available(); }

const char* swg_roi_status_str(int32_t s) {
  switch (s) {
    case SWG_ROI_OK: return "ok";
    case SWG_ROI_E_ARG: return "invalid argument";
    case SWG_ROI_E_UNSUPPORTED: return "unsupported option (fail closed)";
    case SWG_ROI_E_RANGE: return "index out of range";
    case SWG_ROI_E_DUPLICATE: return "duplicate entry";
    case SWG_ROI_E_COLUMN: return "required COMPDA column missing";
    case SWG_ROI_E_NOBACKEND: return "backend not available";
    case SWG_ROI_E_DEVICE: return "CUDA runtime error";
    case SWG_ROI_E_VRAM: return "does not fit the VRAM budget";
    case SWG_ROI_E_ABI: return "ABI version mismatch";
    default: return "unknown status";
  }
}

const char* swg_roi_last_error(const SwgRoiPlan* plan) { return plan != nullptr ? plan->err.c_str() : g_err.c_str(); }

int32_t swg_roi_plan_create(int32_t backend, const SwgRoiGrid* g, const SwgRoiSwanParams* p, const SwgRoiSelection* sel,
                            SwgRoiPlan** out) {
  g_err.clear();
  if (out == nullptr) return fail(&g_err, SWG_ROI_E_ARG, "plan_create: out is NULL");
  *out = nullptr;
  if (g == nullptr || p == nullptr || sel == nullptr) return fail(&g_err, SWG_ROI_E_ARG, "plan_create: NULL input");
  if (g->abi_version != SWG_ROI_ABI_VERSION || p->abi_version != SWG_ROI_ABI_VERSION ||
      sel->abi_version != SWG_ROI_ABI_VERSION)
    return fail(&g_err, SWG_ROI_E_ABI, "plan_create: abi_version mismatch (library %d)", SWG_ROI_ABI_VERSION);
  if (backend != SWG_ROI_BACKEND_CPU && backend != SWG_ROI_BACKEND_CUDA)
    return fail(&g_err, SWG_ROI_E_ARG, "plan_create: unknown backend %d", backend);
  if (backend == SWG_ROI_BACKEND_CUDA && !swg::roi::cuda_available())
    return fail(&g_err, SWG_ROI_E_NOBACKEND, "plan_create: CUDA backend not available in this build/host");
  // ---- grid
  if (g->mxc < 1 || g->myc < 1 || g->mcgrd < 1 || g->mdc < 1 || g->msc < 2)
    return fail(&g_err, SWG_ROI_E_ARG, "grid: bad dimensions mxc %d myc %d mcgrd %d mdc %d msc %d", g->mxc, g->myc,
                g->mcgrd, g->mdc, g->msc);
  if (g->msc > swg::roi::kMaxMsc || g->mdc > swg::roi::kMaxMdc)
    return fail(&g_err, SWG_ROI_E_UNSUPPORTED, "grid: msc %d / mdc %d above the admitted %d / %d", g->msc, g->mdc,
                swg::roi::kMaxMsc, swg::roi::kMaxMdc);
  if (g->msc <= 3)  // the MSC <= 3 branches of SWOEXA types 10/11 (no high-frequency tail) have no oracle fixture yet
    return fail(&g_err, SWG_ROI_E_UNSUPPORTED, "grid: msc %d <= 3 is not oracle-validated (fail closed)", g->msc);
  if (static_cast<int64_t>(g->mxc) * g->myc > std::numeric_limits<int32_t>::max())
    return fail(&g_err, SWG_ROI_E_ARG, "grid: mxc*myc overflows int32");
  if (g->kgrpnt == nullptr || g->spcsig == nullptr || g->spcdir == nullptr)
    return fail(&g_err, SWG_ROI_E_ARG, "grid: NULL kgrpnt / spcsig / spcdir");
  for (int32_t i = 0; i < g->msc; ++i)
    if (!finite_f(g->spcsig[i]) || g->spcsig[i] <= 0.0f || (i > 0 && !(g->spcsig[i] > g->spcsig[i - 1])))
      return fail(&g_err, SWG_ROI_E_ARG, "grid: SPCSIG(%d) not finite, positive and increasing", i + 1);
  for (int32_t i = 0; i < 3 * g->mdc; ++i)
    if (!finite_f(g->spcdir[i])) return fail(&g_err, SWG_ROI_E_ARG, "grid: SPCDIR not finite");
  // ---- SWAN parameters and the option guard (fail closed)
  if (p->optg != 1) return fail(&g_err, SWG_ROI_E_UNSUPPORTED, "OPTG %d: only regular grids (1) are admitted", p->optg);
  if (p->oned != 0) return fail(&g_err, SWG_ROI_E_UNSUPPORTED, "1-D mode is not admitted");
  if (p->kreptx != 0) return fail(&g_err, SWG_ROI_E_UNSUPPORTED, "repeating grid (KREPTX) is not admitted");
  if (p->icur != 0) return fail(&g_err, SWG_ROI_E_UNSUPPORTED, "ICUR %d: ambient currents are not admitted", p->icur);
  if (p->iqcm != 0) return fail(&g_err, SWG_ROI_E_UNSUPPORTED, "IQCM %d: QC scattering is not admitted", p->iqcm);
  if (p->outpar_window != 0)
    return fail(&g_err, SWG_ROI_E_UNSUPPORTED, "OUTPAR frequency windows are not admitted (only [0, inf])");
  if (p->alcq != 0.0f) return fail(&g_err, SWG_ROI_E_UNSUPPORTED, "ALCQ %g: rotated grids are not admitted", p->alcq);
  if (p->bnaut != 0 && p->bnaut != 1) return fail(&g_err, SWG_ROI_E_ARG, "bnaut must be 0 or 1");
  if (p->inrhog != 0 && p->inrhog != 1) return fail(&g_err, SWG_ROI_E_ARG, "inrhog must be 0 or 1");
  const float pv[] = {p->ddir, p->frintf, p->frinth, p->pwtail1, p->pi, p->dnorth, p->depmin, p->rho, p->grav};
  for (float v : pv)
    if (!finite_f(v)) return fail(&g_err, SWG_ROI_E_ARG, "params: non-finite scalar");
  for (int32_t q = 0; q < SWG_ROI_NQTY; ++q)
    if (!finite_f(p->ovexcv[q])) return fail(&g_err, SWG_ROI_E_ARG, "params: non-finite ovexcv[%d]", q);
  if (!(p->ddir > 0.0f) || !(p->pi > 0.0f) || !(p->frinth > 0.0f))
    return fail(&g_err, SWG_ROI_E_ARG, "params: ddir, pi and frinth must be positive");
  // ---- selection
  if (sel->capacity < 1) return fail(&g_err, SWG_ROI_E_ARG, "selection: capacity %d < 1", sel->capacity);
  if (sel->n_roi < 1 || sel->roi_node == nullptr) return fail(&g_err, SWG_ROI_E_ARG, "selection: empty ROI");
  if (sel->nqty < 1 || sel->nqty > SWG_ROI_NQTY || sel->qty == nullptr)
    return fail(&g_err, SWG_ROI_E_ARG, "selection: nqty %d not in 1..%d", sel->nqty, SWG_ROI_NQTY);
  if (sel->n_sparse < 0 || (sel->n_sparse > 0 && sel->sparse_roi == nullptr))
    return fail(&g_err, SWG_ROI_E_ARG, "selection: bad sparse list");
  if (sel->spec_layout != SWG_ROI_LAYOUT_DIR_FAST && sel->spec_layout != SWG_ROI_LAYOUT_FREQ_FAST)
    return fail(&g_err, SWG_ROI_E_ARG, "selection: unknown spec_layout %d", sel->spec_layout);
  if ((sel->want_wet_mask != 0 && sel->want_wet_mask != 1) || (sel->want_witness != 0 && sel->want_witness != 1))
    return fail(&g_err, SWG_ROI_E_ARG, "selection: want_* must be 0 or 1");
  const int64_t ntask = static_cast<int64_t>(sel->capacity) * sel->n_roi;
  const int64_t nbins = static_cast<int64_t>(g->mdc) * g->msc;
  if (ntask > std::numeric_limits<int32_t>::max() ||
      static_cast<int64_t>(sel->capacity) * sel->n_sparse * nbins > (int64_t{1} << 40))
    return fail(&g_err, SWG_ROI_E_ARG, "selection: capacity x n_roi too large");
  bool used[SWG_ROI_NQTY] = {};
  for (int32_t i = 0; i < sel->nqty; ++i) {
    const int32_t q = sel->qty[i];
    if (q < 0 || q >= SWG_ROI_NQTY) return fail(&g_err, SWG_ROI_E_ARG, "selection: unknown quantity %d", q);
    if (used[q]) return fail(&g_err, SWG_ROI_E_DUPLICATE, "selection: quantity %d requested twice", q);
    used[q] = true;
  }
  const int64_t nnode = static_cast<int64_t>(g->mxc) * g->myc;
  for (int64_t i = 0; i < nnode; ++i)
    if (g->kgrpnt[i] < 1 || g->kgrpnt[i] > g->mcgrd)
      return fail(&g_err, SWG_ROI_E_RANGE, "grid: KGRPNT entry %lld = %d outside 1..MCGRD", static_cast<long long>(i),
                  g->kgrpnt[i]);

  SwgRoiPlan* plan = new (std::nothrow) SwgRoiPlan();
  if (plan == nullptr) return fail(&g_err, SWG_ROI_E_ARG, "plan_create: out of host memory");
  plan->backend = backend;
  swg::roi::RoiConst& c = plan->c;
  c.mxc = g->mxc;
  c.myc = g->myc;
  c.mcgrd = g->mcgrd;
  c.mdc = g->mdc;
  c.msc = g->msc;
  c.ddir = p->ddir;
  c.frintf = p->frintf;
  c.frinth = p->frinth;
  c.pwtail1 = p->pwtail1;
  c.pi = p->pi;
  c.dnorth = p->dnorth;
  c.alcq = p->alcq;
  c.depmin = p->depmin;
  c.rho = p->rho;
  c.grav = p->grav;
  c.bnaut = p->bnaut;
  c.inrhog = p->inrhog;
  for (int32_t q = 0; q < SWG_ROI_NQTY; ++q) c.ovexcv[q] = p->ovexcv[q];
  plan->capacity = sel->capacity;
  plan->n_roi = sel->n_roi;
  plan->nqty = sel->nqty;
  plan->n_sparse = sel->n_sparse;
  plan->spec_layout = sel->spec_layout;
  plan->want_wet_mask = sel->want_wet_mask;
  plan->want_witness = sel->want_witness;
  plan->qty.assign(sel->qty, sel->qty + sel->nqty);
  for (int32_t q : plan->qty) {
    if (swg::roi::is_spectral(q)) plan->need_spec = 1;
    if (q == SWG_ROI_QB) plan->need_qb = 1;
    if (q == SWG_ROI_DISSURF) plan->need_dsxs = 1;
    if (q == SWG_ROI_UBOT || q == SWG_ROI_URMS) plan->need_ubot = 1;
  }
  if (plan->want_witness) plan->need_spec = 1;
  plan->sig.assign(g->spcsig, g->spcsig + g->msc);
  plan->dir1.assign(g->spcdir, g->spcdir + g->mdc);
  plan->cosd.assign(g->spcdir + g->mdc, g->spcdir + 2 * g->mdc);
  plan->sind.assign(g->spcdir + 2 * g->mdc, g->spcdir + 3 * g->mdc);
  plan->nodes.resize(static_cast<size_t>(sel->n_roi));
  for (int32_t r = 0; r < sel->n_roi; ++r) {
    const int32_t node = sel->roi_node[r];
    if (node < 0 || node >= nnode) {
      delete plan;
      return fail(&g_err, SWG_ROI_E_RANGE, "selection: roi_node[%d] = %d outside 0..%lld", r, node,
                  static_cast<long long>(nnode - 1));
    }
    const int32_t jx1 = node % g->mxc + 1, jy1 = node / g->mxc + 1;           // 1-based JX1, JY1
    const int32_t jx2 = (jx1 == g->mxc) ? g->mxc : jx1 + 1;                   // IF (JX1.EQ.MXC) JX2 = MXC
    const int32_t jy2 = (jy1 == g->myc) ? g->myc : jy1 + 1;
    auto kg = [&](int32_t jx, int32_t jy) { return g->kgrpnt[(jx - 1) + static_cast<int64_t>(jy - 1) * g->mxc]; };
    plan->nodes[static_cast<size_t>(r)] = RoiNode{{kg(jx1, jy1), kg(jx2, jy1), kg(jx1, jy2), kg(jx2, jy2)}};
  }
  if (sel->n_sparse > 0) {
    std::vector<uint8_t> sp(static_cast<size_t>(sel->n_roi), 0);
    for (int32_t i = 0; i < sel->n_sparse; ++i) {
      const int32_t r = sel->sparse_roi[i];
      if (r < 0 || r >= sel->n_roi) {
        delete plan;
        return fail(&g_err, SWG_ROI_E_RANGE, "selection: sparse_roi[%d] = %d outside 0..%d", i, r, sel->n_roi - 1);
      }
      if (sp[static_cast<size_t>(r)]) {
        delete plan;
        return fail(&g_err, SWG_ROI_E_DUPLICATE, "selection: sparse_roi entry %d listed twice", r);
      }
      sp[static_cast<size_t>(r)] = 1;
    }
    plan->sparse.assign(sel->sparse_roi, sel->sparse_roi + sel->n_sparse);
  }
  plan->seen.assign(static_cast<size_t>(sel->capacity), 0);
  if (backend == SWG_ROI_BACKEND_CPU) {
    const size_t cap = static_cast<size_t>(sel->capacity), nr = static_cast<size_t>(sel->n_roi);
    plan->h_values.assign(cap * nr * static_cast<size_t>(sel->nqty), 0.0f);
    if (sel->want_wet_mask) plan->h_mask.assign(cap * nr, 0);
    if (sel->want_witness) plan->h_witness.assign(cap * nr, SwgRoiPeakWitness{});
    if (sel->n_sparse > 0) plan->h_sparse.assign(cap * static_cast<size_t>(sel->n_sparse) * static_cast<size_t>(nbins), 0.0f);
  } else {
    const int32_t rc = swg::roi::cuda_plan_init(plan);
    if (rc != SWG_ROI_OK) {
      g_err = plan->err;
      swg::roi::cuda_plan_free(plan);
      delete plan;
      return rc;
    }
  }
  *out = plan;
  return SWG_ROI_OK;
}

void swg_roi_plan_destroy(SwgRoiPlan* plan) {
  if (plan == nullptr) return;
  if (plan->backend == SWG_ROI_BACKEND_CUDA) swg::roi::cuda_plan_free(plan);
  delete plan;
}

int32_t swg_roi_plan_sizes(const SwgRoiPlan* plan, int32_t nactive, SwgRoiSizes* o) {
  if (plan == nullptr || o == nullptr || nactive < 0) return SWG_ROI_E_ARG;
  const int64_t na = nactive, nr = plan->n_roi, nb = static_cast<int64_t>(plan->c.mdc) * plan->c.msc;
  o->values_bytes = na * nr * plan->nqty * 4;
  o->wet_mask_bytes = plan->want_wet_mask ? na * nr : 0;
  o->witness_bytes = plan->want_witness ? na * nr * static_cast<int64_t>(sizeof(SwgRoiPeakWitness)) : 0;
  o->ac2_sparse_bytes = na * plan->n_sparse * nb * 4;
  o->total_bytes = o->values_bytes + o->wet_mask_bytes + o->witness_bytes + o->ac2_sparse_bytes;
  // minimal state bytes: DEP2 corner + 3 neighbours per task; full AC2 row per task when spectral output is needed;
  // the requested COMPDA columns (4 values each); sparse rows read again
  int64_t ncol = plan->need_qb + plan->need_dsxs + plan->need_ubot;
  o->state_bytes_read = na * nr * (4 * 4 + ncol * 4 * 4 + (plan->need_spec ? nb * 4 : 0)) + na * plan->n_sparse * nb * 4;
  return SWG_ROI_OK;
}

int32_t swg_roi_plan_outputs(SwgRoiPlan* plan, SwgRoiOutputs* out) {
  if (plan == nullptr || out == nullptr) return SWG_ROI_E_ARG;
  if (plan->backend == SWG_ROI_BACKEND_CUDA) return swg::roi::cuda_plan_outputs(plan, out);
  out->values = plan->h_values.data();
  out->wet_mask = plan->want_wet_mask ? plan->h_mask.data() : nullptr;
  out->witness = plan->want_witness ? plan->h_witness.data() : nullptr;
  out->ac2_sparse = plan->n_sparse > 0 ? plan->h_sparse.data() : nullptr;
  return SWG_ROI_OK;
}

int32_t swg_roi_extract(SwgRoiPlan* plan, const SwgRoiState* s, const int32_t* active, int32_t nactive,
                        const SwgRoiOutputs* out, void* stream) {
  if (plan == nullptr) return SWG_ROI_E_ARG;
  plan->err.clear();
  if (s == nullptr) return fail(&plan->err, SWG_ROI_E_ARG, "extract: state is NULL");
  if (s->abi_version != SWG_ROI_ABI_VERSION) return fail(&plan->err, SWG_ROI_E_ABI, "extract: state abi_version");
  if (nactive < 0 || nactive > plan->capacity)
    return fail(&plan->err, SWG_ROI_E_RANGE, "extract: nactive %d outside 0..capacity %d", nactive, plan->capacity);
  if (nactive == 0) return SWG_ROI_OK;  // empty active list: no-op (ADR-0005 §2.1)
  if (active == nullptr) return fail(&plan->err, SWG_ROI_E_ARG, "extract: active_slots is NULL");
  const swg::roi::RoiConst& c = plan->c;
  const int64_t nb = static_cast<int64_t>(c.mdc) * c.msc;
  if (s->dep2 == nullptr) return fail(&plan->err, SWG_ROI_E_COLUMN, "extract: COMPDA(:,JDP2) view missing");
  if (plan->need_qb && s->qb == nullptr) return fail(&plan->err, SWG_ROI_E_COLUMN, "extract: QB needs COMPDA(:,JQB)");
  if (plan->need_ubot && s->ubot == nullptr)
    return fail(&plan->err, SWG_ROI_E_COLUMN, "extract: UBOT/URMS need COMPDA(:,JUBOT)");
  if (s->col_slot_stride < c.mcgrd)
    return fail(&plan->err, SWG_ROI_E_ARG, "extract: col_slot_stride %lld < MCGRD %d",
                static_cast<long long>(s->col_slot_stride), c.mcgrd);
  const bool need_ac2 = plan->need_spec || plan->n_sparse > 0;
  if (need_ac2) {
    if (s->ac2 == nullptr) return fail(&plan->err, SWG_ROI_E_ARG, "extract: AC2 view missing");
    if (s->ac2_layout != SWG_ROI_LAYOUT_DIR_FAST && s->ac2_layout != SWG_ROI_LAYOUT_FREQ_FAST)
      return fail(&plan->err, SWG_ROI_E_ARG, "extract: unknown ac2_layout %d", s->ac2_layout);
    if (s->ac2_point_stride < nb || s->ac2_slot_stride < s->ac2_point_stride * c.mcgrd)
      return fail(&plan->err, SWG_ROI_E_ARG, "extract: AC2 strides too small");
  }
  if (out == nullptr) return fail(&plan->err, SWG_ROI_E_ARG, "extract: outputs NULL (use swg_roi_plan_outputs)");
  if (out->values == nullptr) return fail(&plan->err, SWG_ROI_E_ARG, "extract: outputs.values is NULL");
  // the active list: validate completely before anything is written (ADR-0005 §2.1)
  int32_t rc = SWG_ROI_OK;
  int32_t a = 0;
  for (; a < nactive; ++a) {
    const int32_t sl = active[a];
    if (sl < 0 || sl >= plan->capacity) {
      rc = fail(&plan->err, SWG_ROI_E_RANGE, "extract: active_slots[%d] = %d outside 0..%d", a, sl, plan->capacity - 1);
      break;
    }
    if (plan->seen[static_cast<size_t>(sl)]) {
      rc = fail(&plan->err, SWG_ROI_E_DUPLICATE, "extract: slot %d listed twice", sl);
      break;
    }
    plan->seen[static_cast<size_t>(sl)] = 1;
  }
  for (int32_t b = 0; b < a; ++b) plan->seen[static_cast<size_t>(active[b])] = 0;
  if (rc != SWG_ROI_OK) return rc;
  if (plan->backend == SWG_ROI_BACKEND_CUDA) return swg::roi::cuda_extract(plan, s, active, nactive, out, stream);
  return swg::roi::cpu_extract(plan, s, active, nactive, out);
}

int32_t swg_roi_plan_synchronize(SwgRoiPlan* plan, int32_t blocking, int32_t* complete) {
  if (plan == nullptr || complete == nullptr) return SWG_ROI_E_ARG;
  if (plan->backend == SWG_ROI_BACKEND_CUDA) return swg::roi::cuda_plan_synchronize(plan, blocking, complete);
  *complete = 1;  // cpu extractions are synchronous
  return SWG_ROI_OK;
}

int32_t swg_roi_plan_stream_wait(SwgRoiPlan* plan, void* stream) {
  if (plan == nullptr) return SWG_ROI_E_ARG;
  if (plan->backend == SWG_ROI_BACKEND_CUDA) return swg::roi::cuda_plan_stream_wait(plan, stream);
  return SWG_ROI_OK;
}

int32_t swg_roi_download(SwgRoiPlan* plan, const SwgRoiOutputs* dev, int32_t nactive, const SwgRoiOutputs* host,
                         void* stream) {
  if (plan == nullptr || host == nullptr || nactive < 0 || nactive > plan->capacity) return SWG_ROI_E_ARG;
  if (plan->backend == SWG_ROI_BACKEND_CUDA) return swg::roi::cuda_download(plan, dev, nactive, host, stream);
  SwgRoiOutputs own{};
  if (dev == nullptr) {
    swg_roi_plan_outputs(plan, &own);
    dev = &own;
  }
  SwgRoiSizes z{};
  swg_roi_plan_sizes(plan, nactive, &z);
  if (host->values && dev->values) std::memcpy(host->values, dev->values, static_cast<size_t>(z.values_bytes));
  if (host->wet_mask && dev->wet_mask) std::memcpy(host->wet_mask, dev->wet_mask, static_cast<size_t>(z.wet_mask_bytes));
  if (host->witness && dev->witness) std::memcpy(host->witness, dev->witness, static_cast<size_t>(z.witness_bytes));
  if (host->ac2_sparse && dev->ac2_sparse)
    std::memcpy(host->ac2_sparse, dev->ac2_sparse, static_cast<size_t>(z.ac2_sparse_bytes));
  return SWG_ROI_OK;
}

int32_t swg_roi_counters(SwgRoiPlan* plan, SwgRoiCounters* out) {
  if (plan == nullptr || out == nullptr) return SWG_ROI_E_ARG;
  if (plan->backend == SWG_ROI_BACKEND_CUDA) return swg::roi::cuda_counters(plan, out);
  *out = plan->counters;
  return SWG_ROI_OK;
}

// ---- tiling --------------------------------------------------------------------------------------------------

int32_t swg_roi_plan_tiling(const SwgRoiTileModel* m, int32_t batch, int64_t budget, int32_t max_tiles,
                            int32_t* tile_sizes, SwgRoiTilePlan* o) {
  if (m == nullptr || o == nullptr || batch < 1 || budget <= 0 || max_tiles < 1 || tile_sizes == nullptr)
    return SWG_ROI_E_ARG;
  if (m->abi_version != SWG_ROI_ABI_VERSION) return SWG_ROI_E_ABI;
  if (m->npoint < 1 || m->mdc < 1 || m->msc < 1 || m->ncols < 0 || m->n_roi < 0 || m->nqty < 0 || m->n_sparse < 0 ||
      m->per_case_extra_bytes < 0 || m->shared_bytes < 0 || m->reserve_bytes < 0 || !(m->triad_bins_factor >= 0.0) ||
      m->triad_bins_factor > 64.0 || m->npoint > (int64_t{1} << 32))
    return SWG_ROI_E_ARG;
  std::memset(o, 0, sizeof *o);
  const int64_t nb = static_cast<int64_t>(m->mdc) * m->msc;
  const int64_t ac2 = m->npoint * nb * 4;
  const int64_t triad = static_cast<int64_t>(std::ceil(m->triad_bins_factor * static_cast<double>(ac2)));
  const int64_t tables = 3 * m->npoint * m->msc * 4 + triad;   // KWAVE, CGO, SINH2 [npoint][msc] + triad
  const int64_t roi = static_cast<int64_t>(m->n_roi) * (static_cast<int64_t>(m->nqty) * 4 + 1 +
                                                        static_cast<int64_t>(sizeof(SwgRoiPeakWitness))) +
                      static_cast<int64_t>(m->n_sparse) * nb * 4;
  int64_t per_case = ac2 * (m->ac1_resident ? 2 : 1) + static_cast<int64_t>(m->ncols) * m->npoint * 4 + roi +
                     m->per_case_extra_bytes;
  int64_t shared = m->shared_bytes + m->reserve_bytes;
  if (m->per_case_tables) {
    per_case += tables;
  } else {
    shared += tables;
  }
  o->bytes_per_case = per_case;
  o->bytes_ac2_per_case = ac2;
  o->bytes_tables = tables;
  o->bytes_shared = shared;
  o->budget_bytes = budget;
  const int64_t room = budget - shared;
  const int64_t maxres = room > 0 ? room / per_case : 0;
  o->max_resident = static_cast<int32_t>(maxres > std::numeric_limits<int32_t>::max() ? std::numeric_limits<int32_t>::max() : maxres);
  if (o->max_resident < 1) return SWG_ROI_E_VRAM;
  const int32_t ntiles = static_cast<int32_t>((static_cast<int64_t>(batch) + o->max_resident - 1) / o->max_resident);
  if (ntiles > max_tiles) return SWG_ROI_E_ARG;
  o->ntiles = ntiles;
  for (int32_t t = 0; t < ntiles; ++t) tile_sizes[t] = batch / ntiles + (t < batch % ntiles ? 1 : 0);
  o->tile_max = tile_sizes[0];
  o->peak_bytes = shared + static_cast<int64_t>(o->tile_max) * per_case;
  return o->peak_bytes <= budget ? SWG_ROI_OK : SWG_ROI_E_VRAM;
}

int32_t swg_roi_dev_alloc(int64_t bytes, void** ptr) { return swg::roi::cuda_dev_alloc(bytes, ptr); }
int32_t swg_roi_dev_free(void* ptr) { return swg::roi::cuda_dev_free(ptr); }
int32_t swg_roi_dev_copy_async(void* dst, const void* src, int64_t bytes, int32_t kind, void* stream) {
  return swg::roi::cuda_dev_copy_async(dst, src, bytes, kind, stream);
}
int32_t swg_roi_dev_stream_create(void** stream) { return swg::roi::cuda_dev_stream_create(stream); }
int32_t swg_roi_dev_stream_destroy(void* stream) { return swg::roi::cuda_dev_stream_destroy(stream); }
int32_t swg_roi_dev_stream_synchronize(void* stream) { return swg::roi::cuda_dev_stream_synchronize(stream); }
int32_t swg_roi_dev_stream_order(void* consumer, void* producer) {
  return swg::roi::cuda_dev_stream_order(consumer, producer);
}
int32_t swg_roi_dev_copy(void* dst, const void* src, int64_t bytes, int32_t kind) {
  return swg::roi::cuda_dev_copy(dst, src, bytes, kind);
}

int32_t swg_roi_device_budget(int64_t reserve, int64_t* budget, int64_t* total) {
  if (budget == nullptr || total == nullptr || reserve < 0) return SWG_ROI_E_ARG;
  return swg::roi::cuda_budget(reserve, budget, total);
}

// ---- inverse-pipeline scaffold ---------------------------------------------------------------------------------

void swg_inverse_default_config(SwgInverseConfig* c) {
  if (c == nullptr) return;
  std::memset(c, 0, sizeof *c);
  c->abi_version = SWG_ROI_ABI_VERSION;
  c->optg = 1;
}

int32_t swg_inverse_validate_config(const SwgInverseConfig* c, char* reason, int32_t len) {
  if (c == nullptr) {
    put_reason(reason, len, "config is NULL");
    return SWG_ROI_E_ARG;
  }
  if (c->abi_version != SWG_ROI_ABI_VERSION) {
    put_reason(reason, len, "abi_version mismatch");
    return SWG_ROI_E_ABI;
  }
  const char* why = nullptr;
  if (!(c->alpc_deg == 0.0)) why = "grid rotation (CGRID alpc != 0) is not admitted";            // (e)
  else if (c->numobs != 0) why = "OBSTACLE is not admitted";                                     // (e)
  else if (c->lsetup != 0) why = "SETUP (wave-induced set-up) is not admitted";                  // (e)
  else if (c->icur != 0) why = "ambient currents (ICUR) are not admitted";                       // (e)
  else if (c->optg != 1) why = "only regular computational grids (OPTG = 1) are admitted";
  else if (c->oned != 0) why = "1-D mode is not admitted";
  else if (c->kreptx != 0) why = "repeating grids are not admitted";
  else if (c->kspher != 0 && c->kspher != 1) why = "unknown coordinate system";
  else if (c->nstatc != 0) why = "nonstationary runs are outside the inverse scope";
  else if (c->iqcm != 0) why = "QC scattering is not admitted";
  else if (c->idiffr != 0) why = "diffraction is not admitted";
  if (why != nullptr) {
    put_reason(reason, len, why);
    return SWG_ROI_E_UNSUPPORTED;
  }
  put_reason(reason, len, "admitted");
  return SWG_ROI_OK;
}

int32_t swg_receipt_from_pnums(const float* pn, int32_t mnums, int32_t mxitst, int32_t iterations, float accur_last,
                               int32_t converged, SwgConvergenceReceipt* o) {
  if (pn == nullptr || o == nullptr || mnums < 30 || iterations < 0 || mxitst < 0) return SWG_ROI_E_ARG;
  std::memset(o, 0, sizeof *o);
  o->abi_version = SWG_ROI_ABI_VERSION;
  o->status = converged ? 0 : (iterations >= mxitst ? 1 : 2);
  o->iterations = iterations;
  o->mxitst = mxitst;
  o->stopc_kind = pn[20] == 1.0f ? 1 : 0;  // PNUMS(21)
  o->accur_last = accur_last;
  o->drel = pn[0];      // PNUMS(1)
  o->dabs = pn[1];      // PNUMS(2)
  o->dtabs = pn[2];     // PNUMS(3)
  o->npnts = pn[3];     // PNUMS(4)
  o->curvat = pn[14];   // PNUMS(15)
  o->curvt = pn[15];    // PNUMS(16)
  o->limiter = pn[19];  // PNUMS(20)
  o->alfa = pn[29];     // PNUMS(30)
  std::snprintf(o->build_id, sizeof o->build_id, "%s", SWG_BUILD_ID);
  return SWG_ROI_OK;
}

int32_t swg_nestbnd_validate(const SwgNestBndDesc* d, const float* nest_sig, const float* nest_dir1, char* reason,
                             int32_t len) {
  if (d == nullptr || nest_sig == nullptr || nest_dir1 == nullptr) {
    put_reason(reason, len, "NULL argument");
    return SWG_ROI_E_ARG;
  }
  if (d->abi_version != SWG_ROI_ABI_VERSION) {
    put_reason(reason, len, "abi_version mismatch");
    return SWG_ROI_E_ABI;
  }
  if (d->n_bpts < 1 || d->mdc < 1 || d->msc < 2 || d->spectra == nullptr || d->xp == nullptr || d->yp == nullptr ||
      d->spcsig == nullptr || d->spcdir == nullptr || (d->layout != SWG_ROI_LAYOUT_DIR_FAST && d->layout != SWG_ROI_LAYOUT_FREQ_FAST) ||
      !std::isfinite(d->time_s)) {
    put_reason(reason, len, "bad dimensions, layout, time or NULL array");
    return SWG_ROI_E_ARG;
  }
  if (d->quantity != 0) {
    put_reason(reason, len, "only action density spectra (quantity 0) are admitted");
    return SWG_ROI_E_UNSUPPORTED;
  }
  for (int32_t i = 0; i < d->msc; ++i)
    if (std::memcmp(&d->spcsig[i], &nest_sig[i], 4) != 0) {
      put_reason(reason, len, "SPCSIG differs from the nest's (bitwise): re-interpolation is not admitted");
      return SWG_ROI_E_UNSUPPORTED;
    }
  for (int32_t i = 0; i < d->mdc; ++i)
    if (std::memcmp(&d->spcdir[i], &nest_dir1[i], 4) != 0) {
      put_reason(reason, len, "SPCDIR differs from the nest's (bitwise): re-interpolation is not admitted");
      return SWG_ROI_E_UNSUPPORTED;
    }
  const int64_t n = static_cast<int64_t>(d->n_bpts) * d->mdc * d->msc;
  for (int64_t i = 0; i < n; ++i)
    if (!std::isfinite(d->spectra[i]) || d->spectra[i] < 0.0f) {
      put_reason(reason, len, "non-finite or negative action density");
      return SWG_ROI_E_ARG;
    }
  for (int32_t i = 0; i < d->n_bpts; ++i)
    if (!std::isfinite(d->xp[i]) || !std::isfinite(d->yp[i])) {
      put_reason(reason, len, "non-finite boundary point coordinate");
      return SWG_ROI_E_ARG;
    }
  put_reason(reason, len, "admitted");
  return SWG_ROI_OK;
}

int32_t swg_bottom_coef_validate(const SwgBottomCoefMap* m, char* reason, int32_t len) {
  if (m == nullptr) {
    put_reason(reason, len, "NULL argument");
    return SWG_ROI_E_ARG;
  }
  if (m->abi_version != SWG_ROI_ABI_VERSION) {
    put_reason(reason, len, "abi_version mismatch");
    return SWG_ROI_E_ABI;
  }
  if (m->kind == 0 && m->coef == nullptr) {
    put_reason(reason, len, "admitted (no map)");
    return SWG_ROI_OK;
  }
  put_reason(reason, len, "spatially variable bottom friction is M2b+ (no validated SBOT consumer yet)");
  return SWG_ROI_E_UNSUPPORTED;
}

}  // extern "C"

// ---- cpu backend ---------------------------------------------------------------------------------------------

namespace swg {
namespace roi {

int32_t cpu_extract(SwgRoiPlan* p, const SwgRoiState* s, const int32_t* active, int32_t nactive,
                    const SwgRoiOutputs* out) {
  const RoiConst& c = p->c;
  const int64_t nb = static_cast<int64_t>(c.mdc) * c.msc;
  const float* sig = p->sig.data();
  for (int32_t a = 0; a < nactive; ++a) {
    const int64_t slot = active[a];
    ColPtrs cp{s->dep2 + slot * s->col_slot_stride, s->qb ? s->qb + slot * s->col_slot_stride : nullptr,
               s->dsxs ? s->dsxs + slot * s->col_slot_stride : nullptr,
               s->ubot ? s->ubot + slot * s->col_slot_stride : nullptr};
    const float* ac2s = s->ac2 ? s->ac2 + slot * s->ac2_slot_stride : nullptr;
    for (int32_t r = 0; r < p->n_roi; ++r) {
      const RoiNode& n = p->nodes[static_cast<size_t>(r)];
      const int64_t t = static_cast<int64_t>(a) * p->n_roi + r;
      const float dep = swipol_node(cp.dep2, n, cp.dep2, c.depmin, c.ovexcv[SWG_ROI_DEP]);
      const bool wet = swoexa_wet(c, n, cp.dep2, dep);
      SpecOut o;
      if (p->need_spec && wet) {
        const float* row = ac2s + static_cast<int64_t>(n.k[0] - 1) * s->ac2_point_stride;
        float etd[kMaxMsc];
        float tail[kMaxMdc];
        for (int32_t is = 0; is < c.msc; ++is) etd[is] = 0.0f;
        SpecAcc acc;
        spec_begin(acc, c);
        for (int32_t id = 0; id < c.mdc; ++id)
          tail[id] = spec_dir(acc, c, sig, p->cosd.data(), p->sind.data(), id,
                              GlobalRow{row, id, s->ac2_layout, c.mdc, c.msc}, etd, 1);
        spec_finish(acc, c, sig, p->dir1.data(), ArrayTail{tail}, etd, 1, o);
        p->counters.atan2_slow += static_cast<uint64_t>(o.atan2_slow);
        p->counters.atan2_undecided += static_cast<uint64_t>(o.atan2_undecided);
      } else {
        spec_exception(c, o);
        if (wet) o.w.flags = SWG_ROI_W_WET;
      }
      if (wet) ++p->counters.wet;
      float* v = out->values + t * p->nqty;
      for (int32_t qi = 0; qi < p->nqty; ++qi) {
        const int32_t q = p->qty[static_cast<size_t>(qi)];
        v[qi] = is_spectral(q) ? spec_quantity(q, o) : col_quantity(q, c, n, cp);
      }
      if (out->wet_mask) out->wet_mask[t] = wet ? 1 : 0;
      if (out->witness) out->witness[t] = o.w;
    }
    if (out->ac2_sparse) {
      for (int32_t si = 0; si < p->n_sparse; ++si) {
        const RoiNode& n = p->nodes[static_cast<size_t>(p->sparse[static_cast<size_t>(si)])];
        const float dep = swipol_node(cp.dep2, n, cp.dep2, c.depmin, c.ovexcv[SWG_ROI_DEP]);
        const bool wet = swoexa_wet(c, n, cp.dep2, dep);
        float* dst = out->ac2_sparse + (static_cast<int64_t>(a) * p->n_sparse + si) * nb;
        const float* row = wet ? ac2s + static_cast<int64_t>(n.k[0] - 1) * s->ac2_point_stride : nullptr;
        for (int32_t id = 0; id < c.mdc; ++id)
          for (int32_t is = 0; is < c.msc; ++is)
            dst[spec_off(p->spec_layout, id, is, c.mdc, c.msc)] =
                wet ? bx::add_f(0.0f, row[spec_off(s->ac2_layout, id, is, c.mdc, c.msc)]) : 0.0f;
      }
    }
  }
  p->counters.extractions += 1;
  p->counters.tasks += static_cast<uint64_t>(nactive) * static_cast<uint64_t>(p->n_roi);
  return SWG_ROI_OK;
}

}  // namespace roi
}  // namespace swg
