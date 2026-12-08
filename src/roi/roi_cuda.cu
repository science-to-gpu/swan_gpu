// roi_cuda.cu -- cuda backend of the swanout1-exact ROI extractor (lane m2-roi-extract).
//
// One warp computes 32 (active case, ROI node) tasks, one task per lane, with the same SWG_FN point routines as the
// cpu backend (roi_extract.h).  The spectrum of each task is consumed in direction chunks of C directions: the warp
// stages the chunk of all its wet tasks into shared memory with coalesced loads (C contiguous floats per frequency
// in SWAN's DirFast order, C*MSC contiguous floats in FreqFast order), then every lane runs the Fortran-order
// accumulators of its own task from shared memory (stride 33: conflict-free).
//
// Cost per extract: 1 H2D of the active list (4 B x nactive), 1 kernel launch (+1 when sparse spectra are
// requested), 0 allocations, 0 host synchronisations.  Bytes read ~ nactive x n_roi x (MDC*MSC*4 + 16 + 16 per
// COMPDA column) = SwgRoiSizes::state_bytes_read; bytes written = SwgRoiSizes::total_bytes.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

#include "roi/roi_internal.h"

namespace swg {
namespace roi {
namespace {

constexpr int32_t kPad = 33;  // shared-memory stride between lanes' copies (bank-conflict free reads)
constexpr int32_t kTaskUnroll = 8;  // staged tasks per round (loads in flight per lane = kTaskUnroll * kQ)
constexpr int32_t kQ = 4;           // chunk elements per lane: C * MSC <= 32 * kQ (checked at plan create)

struct KArgs {
  RoiConst c;
  const float* sig;
  const float* cosd;
  const float* sind;
  const float* dir1;
  const RoiNode* nodes;
  const int32_t* qty;
  const int32_t* sparse;
  const int32_t* active;
  int32_t nqty, n_roi, n_sparse, nactive, need_spec, spec_layout;
  const float* ac2;
  int64_t ass, aps;
  int32_t layout;
  const float* dep2;
  const float* qb;
  const float* dsxs;
  const float* ubot;
  int64_t css;
  float* values;
  uint8_t* mask;
  SwgRoiPeakWitness* witness;
  float* ac2_sparse;
  unsigned long long* counters;  // [5] SwgRoiCounters order
};

struct SmemRow {
  const float* p;  // st + idl*MSC*kPad + lane
  __device__ float operator()(int32_t is) const { return p[is * kPad]; }
};
struct SmemTail {
  const float* p;  // tail + lane
  __device__ float operator()(int32_t id) const { return p[id * kPad]; }
};

__device__ __forceinline__ ColPtrs col_ptrs(const KArgs& k, int64_t slot) {
  return ColPtrs{k.dep2 + slot * k.css, k.qb ? k.qb + slot * k.css : nullptr, k.dsxs ? k.dsxs + slot * k.css : nullptr,
                 k.ubot ? k.ubot + slot * k.css : nullptr};
}

// floats of the block-shared axes region (SPCSIG, cos, sin, theta), rounded up to 32 floats (128 B)
__host__ __device__ inline int32_t axes_floats(int32_t msc, int32_t mdc) { return ((msc + 3 * mdc) + 31) / 32 * 32; }

template <int C>
__global__ void __launch_bounds__(128) roi_kernel(KArgs k) {
  extern __shared__ float smem[];
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u);
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t wpb = static_cast<int32_t>(blockDim.x >> 5);
  const int32_t msc = k.c.msc, mdc = k.c.mdc;
  const int32_t st_n = C * msc * kPad, etd_n = msc * kPad, tail_n = mdc * kPad;
  // spectral axes in shared memory (the per-bin chain must not wait on L2: sm_61 does not cache plain global
  // loads in L1); every lane reads the same word -> broadcast
  float* s_sig = smem;
  float* s_cos = s_sig + msc;
  float* s_sin = s_cos + mdc;
  float* s_dir1 = s_sin + mdc;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < msc; i += static_cast<int32_t>(blockDim.x)) s_sig[i] = k.sig[i];
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < mdc; i += static_cast<int32_t>(blockDim.x)) {
    s_cos[i] = k.cosd[i];
    s_sin[i] = k.sind[i];
    s_dir1[i] = k.dir1[i];
  }
  __syncthreads();
  float* st = smem + axes_floats(msc, mdc) + static_cast<int64_t>(warp) * (st_n + etd_n + tail_n + 32);
  int32_t* pos = reinterpret_cast<int32_t*>(st + st_n + etd_n + tail_n);  // wet rank -> lane (32 ints per warp)
  float* etd = st + st_n;
  float* tail = etd + etd_n;
  const int64_t ntask = static_cast<int64_t>(k.nactive) * k.n_roi;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * wpb * 32;
  for (int64_t base = (static_cast<int64_t>(blockIdx.x) * wpb + warp) * 32; base < ntask; base += stride) {
    const int64_t t = base + lane;
    const bool valid = t < ntask;
    const int32_t a = valid ? static_cast<int32_t>(t / k.n_roi) : 0;
    const int32_t r = valid ? static_cast<int32_t>(t - static_cast<int64_t>(a) * k.n_roi) : 0;
    const int64_t slot = valid ? k.active[a] : 0;
    const RoiNode n = valid ? k.nodes[r] : RoiNode{{1, 1, 1, 1}};
    const ColPtrs cp = col_ptrs(k, slot);
    bool wet = false;
    if (valid) {
      const float dep = swipol_node(cp.dep2, n, cp.dep2, k.c.depmin, k.c.ovexcv[SWG_ROI_DEP]);
      wet = swoexa_wet(k.c, n, cp.dep2, dep);
    }
    const bool spec = wet && k.need_spec;
    const unsigned spec_mask = __ballot_sync(0xffffffffu, spec);
    const int32_t nwet = __popc(static_cast<int>(spec_mask));
    __syncwarp();
    if (spec) pos[__popc(static_cast<int>(spec_mask & ((1u << lane) - 1u)))] = lane;
    __syncwarp();
    const float* row = spec ? k.ac2 + slot * k.ass + static_cast<int64_t>(n.k[0] - 1) * k.aps : nullptr;
    SpecAcc acc;
    spec_begin(acc, k.c);
    for (int32_t is = 0; is < msc; ++is) etd[is * kPad + lane] = 0.0f;
    if (spec_mask != 0u) {
      for (int32_t id0 = 0; id0 < mdc; id0 += C) {
        const int32_t cw = (mdc - id0 < C) ? mdc - id0 : C;
        const int32_t nf = cw * msc;
        __syncwarp();
        // stage the chunk of every wet task of the warp.  Lane l covers the chunk elements f = l + 32 q; their
        // (direction, frequency) offsets do not depend on the task and are computed once per chunk (sm_61 has no
        // integer divide: per-element index arithmetic was the bottleneck, not DRAM).  kTaskUnroll tasks x kQ
        // elements are in flight per lane before the shared stores.
        int64_t goff[kQ];
        int32_t dst[kQ];
#pragma unroll
        for (int32_t q = 0; q < kQ; ++q) {
          const int32_t f = lane + 32 * q;
          int32_t idl = 0, is = 0;
          if (f < nf) {
            if (k.layout == SWG_ROI_LAYOUT_DIR_FAST) {
              is = f / cw;
              idl = f - is * cw;
            } else {
              idl = f / msc;
              is = f - idl * msc;
            }
          }
          goff[q] = spec_off(k.layout, id0 + idl, is, mdc, msc);
          dst[q] = (f < nf) ? (idl * msc + is) * kPad : -1;
        }
        for (int32_t j0 = 0; j0 < nwet; j0 += kTaskUnroll) {
          float v[kTaskUnroll][kQ];
          int32_t pl[kTaskUnroll];
#pragma unroll
          for (int32_t u = 0; u < kTaskUnroll; ++u) {
            const int32_t j = j0 + u;
            pl[u] = pos[j < nwet ? j : nwet - 1];
            const float* rp = reinterpret_cast<const float*>(
                __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(row), pl[u]));
#pragma unroll
            for (int32_t q = 0; q < kQ; ++q) v[u][q] = (j < nwet && dst[q] >= 0) ? __ldg(rp + goff[q]) : 0.0f;
          }
#pragma unroll
          for (int32_t u = 0; u < kTaskUnroll; ++u) {
            if (j0 + u < nwet) {
#pragma unroll
              for (int32_t q = 0; q < kQ; ++q)
                if (dst[q] >= 0) st[dst[q] + pl[u]] = v[u][q];
            }
          }
        }
        __syncwarp();
        if (spec) {
          for (int32_t idl = 0; idl < cw; ++idl) {
            const int32_t id = id0 + idl;
            tail[id * kPad + lane] =
                spec_dir(acc, k.c, s_sig, s_cos, s_sin, id, SmemRow{st + idl * msc * kPad + lane}, etd + lane, kPad);
          }
        }
      }
    }
    SpecOut o;
    if (spec) {
      spec_finish(acc, k.c, s_sig, s_dir1, SmemTail{tail + lane}, etd + lane, kPad, o);
    } else {
      spec_exception(k.c, o);
      if (wet) o.w.flags = SWG_ROI_W_WET;
    }
    if (valid) {
      float* v = k.values + t * k.nqty;
      for (int32_t qi = 0; qi < k.nqty; ++qi) {
        const int32_t q = k.qty[qi];
        v[qi] = is_spectral(q) ? spec_quantity(q, o) : col_quantity(q, k.c, n, cp);
      }
      if (k.mask) k.mask[t] = wet ? 1 : 0;
      if (k.witness) k.witness[t] = o.w;
    }
    const unsigned nwet_all = static_cast<unsigned>(__popc(static_cast<int>(__ballot_sync(0xffffffffu, wet))));
    const unsigned nslow = static_cast<unsigned>(__popc(static_cast<int>(__ballot_sync(0xffffffffu, spec && o.atan2_slow))));
    const unsigned nund =
        static_cast<unsigned>(__popc(static_cast<int>(__ballot_sync(0xffffffffu, spec && o.atan2_undecided))));
    if (lane == 0) {
      if (nwet_all) atomicAdd(&k.counters[2], static_cast<unsigned long long>(nwet_all));
      if (nslow) atomicAdd(&k.counters[3], static_cast<unsigned long long>(nslow));
      if (nund) atomicAdd(&k.counters[4], static_cast<unsigned long long>(nund));
    }
  }
}

// Sparse spectra: one thread per delivered element, output index in spec_layout (coalesced writes).
__global__ void roi_sparse_kernel(KArgs k) {
  const int32_t mdc = k.c.mdc, msc = k.c.msc;
  const int64_t nb = static_cast<int64_t>(mdc) * msc;
  const int64_t total = static_cast<int64_t>(k.nactive) * k.n_sparse * nb;
  for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; e < total;
       e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t row = e / nb;
    const int32_t b = static_cast<int32_t>(e - row * nb);
    const int32_t a = static_cast<int32_t>(row / k.n_sparse);
    const int32_t si = static_cast<int32_t>(row - static_cast<int64_t>(a) * k.n_sparse);
    int32_t id, is;
    if (k.spec_layout == SWG_ROI_LAYOUT_DIR_FAST) {
      is = b / mdc;
      id = b - is * mdc;
    } else {
      id = b / msc;
      is = b - id * msc;
    }
    const int64_t slot = k.active[a];
    const RoiNode n = k.nodes[k.sparse[si]];
    const float* dep2 = k.dep2 + slot * k.css;
    const float dep = swipol_node(dep2, n, dep2, k.c.depmin, k.c.ovexcv[SWG_ROI_DEP]);
    float v = 0.0f;
    if (swoexa_wet(k.c, n, dep2, dep))
      v = bx::add_f(0.0f, __ldg(k.ac2 + slot * k.ass + static_cast<int64_t>(n.k[0] - 1) * k.aps +
                                spec_off(k.layout, id, is, mdc, msc)));
    k.ac2_sparse[e] = v;
  }
}

__global__ void roi_atan2_selftest_kernel(int32_t force_dd, const float* y, const float* x, int32_t n, float* out,
                                          int32_t* flags) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  const Atan2Result r = force_dd ? atan2f_dd(y[i], x[i]) : atan2f_cr(y[i], x[i]);
  out[i] = r.v;
  flags[i] = r.slow | (r.undecided << 1);
}

__global__ void roi_count_kernel(unsigned long long* counters, unsigned long long tasks) {
  counters[0] += 1ull;
  counters[1] += tasks;
}

struct CudaPlan {
  void* arena = nullptr;
  size_t arena_bytes = 0;
  float* sig = nullptr;
  float* cosd = nullptr;
  float* sind = nullptr;
  float* dir1 = nullptr;
  RoiNode* nodes = nullptr;
  int32_t* qty = nullptr;
  int32_t* sparse = nullptr;
  int32_t* active = nullptr;
  unsigned long long* counters = nullptr;
  float* values = nullptr;
  uint8_t* mask = nullptr;
  SwgRoiPeakWitness* witness = nullptr;
  float* ac2_sparse = nullptr;
  int32_t* staging = nullptr;  // pinned host copy of the active list
  cudaEvent_t staged{};        // recorded after the H2D of the active list: the pinned staging buffer is free again
  cudaEvent_t done{};          // recorded after the last kernel of an extraction: active list + outputs are free again
  bool have_event = false;
  bool have_done = false;
  int32_t chunk = 4;
  int32_t wpb = 1;
  size_t smem_per_warp = 0;
  size_t smem_axes = 0;
  int32_t nsm = 1;
};

int32_t cuda_fail(SwgRoiPlan* p, cudaError_t e, const char* what) {
  char buf[256];
  std::snprintf(buf, sizeof buf, "%s: %s", what, cudaGetErrorString(e));
  p->err = buf;
  return SWG_ROI_E_DEVICE;
}

size_t align256(size_t x) { return (x + 255u) & ~static_cast<size_t>(255u); }

KArgs make_args(SwgRoiPlan* p, const CudaPlan* d, const SwgRoiState* s, int32_t nactive, const SwgRoiOutputs* out) {
  KArgs k{};
  k.c = p->c;
  k.sig = d->sig;
  k.cosd = d->cosd;
  k.sind = d->sind;
  k.dir1 = d->dir1;
  k.nodes = d->nodes;
  k.qty = d->qty;
  k.sparse = d->sparse;
  k.active = d->active;
  k.nqty = p->nqty;
  k.n_roi = p->n_roi;
  k.n_sparse = p->n_sparse;
  k.nactive = nactive;
  k.need_spec = p->need_spec;
  k.spec_layout = p->spec_layout;
  k.ac2 = s->ac2;
  k.ass = s->ac2_slot_stride;
  k.aps = s->ac2_point_stride;
  k.layout = s->ac2_layout;
  k.dep2 = s->dep2;
  k.qb = s->qb;
  k.dsxs = s->dsxs;
  k.ubot = s->ubot;
  k.css = s->col_slot_stride;
  k.values = out->values;
  k.mask = p->want_wet_mask ? out->wet_mask : nullptr;
  k.witness = p->want_witness ? out->witness : nullptr;
  k.ac2_sparse = out->ac2_sparse;
  k.counters = d->counters;
  return k;
}

}  // namespace

int32_t cuda_available() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return n > 0 ? 1 : 0;
}

int32_t cuda_plan_init(SwgRoiPlan* p) {
  CudaPlan* d = new CudaPlan();
  p->cuda = d;
  const RoiConst& c = p->c;
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return cuda_fail(p, e, "cudaGetDevice");
  int smem_max = 0, nsm = 0;
  if ((e = cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlock, dev)) != cudaSuccess)
    return cuda_fail(p, e, "cudaDeviceGetAttribute(smem)");
  if ((e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)) != cudaSuccess)
    return cuda_fail(p, e, "cudaDeviceGetAttribute(sm)");
  d->nsm = nsm;
  // chunk width C: 4 directions (DirFast: 16 B of every 32 B sector, the other half follows with the next chunk),
  // fewer when C * MSC exceeds the per-lane staging registers (32 * kQ) or one warp's shared memory
  d->chunk = 0;
  for (int32_t cand : {4, 2, 1}) {
    const size_t per = (static_cast<size_t>(cand * c.msc + c.msc + c.mdc) * kPad + 32) * sizeof(float);
    if (cand * c.msc <= 32 * kQ && per <= static_cast<size_t>(smem_max)) {
      d->chunk = cand;
      d->smem_per_warp = per;
      break;
    }
  }
  if (d->chunk == 0) {
    p->err = "spectral grid too large for one warp's shared memory / staging registers";
    return SWG_ROI_E_UNSUPPORTED;
  }
  const size_t axes = static_cast<size_t>(axes_floats(c.msc, c.mdc)) * sizeof(float);
  if (axes + d->smem_per_warp > static_cast<size_t>(smem_max)) {
    p->err = "spectral grid too large for one warp's shared memory";
    return SWG_ROI_E_UNSUPPORTED;
  }
  d->smem_axes = axes;
  d->wpb = static_cast<int32_t>((static_cast<size_t>(smem_max) - axes) / d->smem_per_warp);
  if (d->wpb > 4) d->wpb = 4;
  if (d->wpb < 1) d->wpb = 1;
  const size_t cap = static_cast<size_t>(p->capacity), nr = static_cast<size_t>(p->n_roi);
  const size_t nb = static_cast<size_t>(c.mdc) * static_cast<size_t>(c.msc);
  size_t off[16];
  size_t tot = 0;
  const size_t sz[13] = {static_cast<size_t>(c.msc) * 4,
                         static_cast<size_t>(c.mdc) * 4,
                         static_cast<size_t>(c.mdc) * 4,
                         static_cast<size_t>(c.mdc) * 4,
                         nr * sizeof(RoiNode),
                         static_cast<size_t>(p->nqty) * 4,
                         static_cast<size_t>(p->n_sparse > 0 ? p->n_sparse : 1) * 4,
                         cap * 4,
                         5 * sizeof(unsigned long long),
                         cap * nr * static_cast<size_t>(p->nqty) * 4,
                         p->want_wet_mask ? cap * nr : 0,
                         p->want_witness ? cap * nr * sizeof(SwgRoiPeakWitness) : 0,
                         cap * static_cast<size_t>(p->n_sparse) * nb * 4};
  for (int i = 0; i < 13; ++i) {
    off[i] = tot;
    tot += align256(sz[i]);
  }
  if ((e = cudaMalloc(&d->arena, tot)) != cudaSuccess) {
    d->arena = nullptr;
    return cuda_fail(p, e, "cudaMalloc(roi arena)");
  }
  d->arena_bytes = tot;
  char* b = static_cast<char*>(d->arena);
  d->sig = reinterpret_cast<float*>(b + off[0]);
  d->cosd = reinterpret_cast<float*>(b + off[1]);
  d->sind = reinterpret_cast<float*>(b + off[2]);
  d->dir1 = reinterpret_cast<float*>(b + off[3]);
  d->nodes = reinterpret_cast<RoiNode*>(b + off[4]);
  d->qty = reinterpret_cast<int32_t*>(b + off[5]);
  d->sparse = reinterpret_cast<int32_t*>(b + off[6]);
  d->active = reinterpret_cast<int32_t*>(b + off[7]);
  d->counters = reinterpret_cast<unsigned long long*>(b + off[8]);
  d->values = reinterpret_cast<float*>(b + off[9]);
  d->mask = sz[10] ? reinterpret_cast<uint8_t*>(b + off[10]) : nullptr;
  d->witness = sz[11] ? reinterpret_cast<SwgRoiPeakWitness*>(b + off[11]) : nullptr;
  d->ac2_sparse = sz[12] ? reinterpret_cast<float*>(b + off[12]) : nullptr;
  if ((e = cudaMemset(d->arena, 0, tot)) != cudaSuccess) return cuda_fail(p, e, "cudaMemset(roi arena)");
  struct Up {
    void* dst;
    const void* src;
    size_t n;
  } ups[] = {{d->sig, p->sig.data(), sz[0]},     {d->cosd, p->cosd.data(), sz[1]}, {d->sind, p->sind.data(), sz[2]},
             {d->dir1, p->dir1.data(), sz[3]},   {d->nodes, p->nodes.data(), sz[4]}, {d->qty, p->qty.data(), sz[5]},
             {d->sparse, p->sparse.data(), p->n_sparse > 0 ? sz[6] : 0}};
  for (const Up& u : ups)
    if (u.n > 0 && (e = cudaMemcpy(u.dst, u.src, u.n, cudaMemcpyHostToDevice)) != cudaSuccess)
      return cuda_fail(p, e, "cudaMemcpy(plan tables)");
  if ((e = cudaMallocHost(reinterpret_cast<void**>(&d->staging), cap * 4)) != cudaSuccess) {
    d->staging = nullptr;
    return cuda_fail(p, e, "cudaMallocHost(active staging)");
  }
  if ((e = cudaEventCreateWithFlags(&d->staged, cudaEventDisableTiming)) != cudaSuccess)
    return cuda_fail(p, e, "cudaEventCreate");
  d->have_event = true;
  if ((e = cudaEventCreateWithFlags(&d->done, cudaEventDisableTiming)) != cudaSuccess)
    return cuda_fail(p, e, "cudaEventCreate(done)");
  d->have_done = true;
  {
    const int bytes = static_cast<int>(d->smem_axes + d->smem_per_warp * static_cast<size_t>(d->wpb));
    e = d->chunk == 4   ? cudaFuncSetAttribute(roi_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)
        : d->chunk == 2 ? cudaFuncSetAttribute(roi_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)
                        : cudaFuncSetAttribute(roi_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  }
  if (e != cudaSuccess) return cuda_fail(p, e, "cudaFuncSetAttribute");
  return SWG_ROI_OK;
}

void cuda_plan_free(SwgRoiPlan* p) {
  CudaPlan* d = static_cast<CudaPlan*>(p->cuda);
  if (d == nullptr) return;
  if (d->have_done) {  // an extraction still running reads the arena: never free under it
    cudaEventSynchronize(d->done);
    cudaEventDestroy(d->done);
  }
  if (d->have_event) {
    cudaEventSynchronize(d->staged);
    cudaEventDestroy(d->staged);
  }
  if (d->staging) cudaFreeHost(d->staging);
  if (d->arena) cudaFree(d->arena);
  delete d;
  p->cuda = nullptr;
}

int32_t cuda_plan_outputs(SwgRoiPlan* p, SwgRoiOutputs* out) {
  const CudaPlan* d = static_cast<const CudaPlan*>(p->cuda);
  out->values = d->values;
  out->wet_mask = d->mask;
  out->witness = d->witness;
  out->ac2_sparse = d->ac2_sparse;
  return SWG_ROI_OK;
}

static int32_t cuda_launch(SwgRoiPlan* p, CudaPlan* d, const SwgRoiState* s, int32_t nactive,
                           const SwgRoiOutputs* out, cudaStream_t st);

int32_t cuda_extract(SwgRoiPlan* p, const SwgRoiState* s, const int32_t* active, int32_t nactive,
                     const SwgRoiOutputs* out, void* stream) {
  CudaPlan* d = static_cast<CudaPlan*>(p->cuda);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (p->n_sparse > 0 && out->ac2_sparse == nullptr)
    return (p->err = "extract: plan has sparse spectra but outputs.ac2_sparse is NULL", SWG_ROI_E_ARG);
  cudaError_t e = cudaEventSynchronize(d->staged);  // the previous H2D finished reading the staging buffer
  if (e != cudaSuccess) return cuda_fail(p, e, "cudaEventSynchronize(staging)");
  std::memcpy(d->staging, active, static_cast<size_t>(nactive) * 4);
  // Stream ownership (Block-2 review, Class A): the device active list, the plan outputs and the counters are
  // shared by every extraction of this plan, whatever stream it runs on.  Order this extraction after the previous
  // one's last kernel (device-side wait, no host block; a never-recorded event is complete): its H2D must not
  // overwrite the list, nor its kernels the outputs, while the previous kernels still read / write them.
  if ((e = cudaStreamWaitEvent(st, d->done, 0)) != cudaSuccess) return cuda_fail(p, e, "cudaStreamWaitEvent(done)");
  if ((e = cudaMemcpyAsync(d->active, d->staging, static_cast<size_t>(nactive) * 4, cudaMemcpyHostToDevice, st)) !=
      cudaSuccess)
    return cuda_fail(p, e, "cudaMemcpyAsync(active)");
  if ((e = cudaEventRecord(d->staged, st)) != cudaSuccess) return cuda_fail(p, e, "cudaEventRecord");
  const int32_t rc = cuda_launch(p, d, s, nactive, out, st);
  // completion epoch: recorded after the last launch, also when a launch failed (orders the next extraction after
  // whatever was enqueued)
  if ((e = cudaEventRecord(d->done, st)) != cudaSuccess && rc == SWG_ROI_OK)
    return cuda_fail(p, e, "cudaEventRecord(done)");
  return rc;
}

static int32_t cuda_launch(SwgRoiPlan* p, CudaPlan* d, const SwgRoiState* s, int32_t nactive,
                           const SwgRoiOutputs* out, cudaStream_t st) {
  cudaError_t e = cudaSuccess;
  const KArgs k = make_args(p, d, s, nactive, out);
  const int64_t ntask = static_cast<int64_t>(nactive) * p->n_roi;
  const int64_t warps = (ntask + 31) / 32;
  const int32_t wpb = d->wpb;
  int64_t blocks = (warps + wpb - 1) / wpb;
  if (blocks > 1048576) blocks = 1048576;  // grid-stride beyond
  const size_t smem = d->smem_axes + d->smem_per_warp * static_cast<size_t>(wpb);
  const dim3 grid(static_cast<unsigned>(blocks)), block(static_cast<unsigned>(32 * wpb));
  if (d->chunk == 4) {
    roi_kernel<4><<<grid, block, smem, st>>>(k);
  } else if (d->chunk == 2) {
    roi_kernel<2><<<grid, block, smem, st>>>(k);
  } else {
    roi_kernel<1><<<grid, block, smem, st>>>(k);
  }
  if ((e = cudaGetLastError()) != cudaSuccess) return cuda_fail(p, e, "roi_kernel launch");
  if (p->n_sparse > 0) {
    const int64_t total = static_cast<int64_t>(nactive) * p->n_sparse * p->c.mdc * p->c.msc;
    int64_t sb = (total + 255) / 256;
    if (sb > 65536) sb = 65536;
    roi_sparse_kernel<<<static_cast<unsigned>(sb), 256, 0, st>>>(k);
    if ((e = cudaGetLastError()) != cudaSuccess) return cuda_fail(p, e, "roi_sparse_kernel launch");
  }
  roi_count_kernel<<<1, 1, 0, st>>>(d->counters, static_cast<unsigned long long>(ntask));
  if ((e = cudaGetLastError()) != cudaSuccess) return cuda_fail(p, e, "roi_count_kernel launch");
  return SWG_ROI_OK;
}

int32_t cuda_download(SwgRoiPlan* p, const SwgRoiOutputs* dev, int32_t nactive, const SwgRoiOutputs* host,
                      void* stream) {
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  SwgRoiOutputs own{};
  if (dev == nullptr) {
    cuda_plan_outputs(p, &own);
    dev = &own;
  }
  SwgRoiSizes z{};
  swg_roi_plan_sizes(p, nactive, &z);
  // the outputs are complete when the plan's last extraction is, on whichever stream it ran
  cudaError_t e = cudaStreamWaitEvent(st, static_cast<CudaPlan*>(p->cuda)->done, 0);
  if (e != cudaSuccess) return cuda_fail(p, e, "cudaStreamWaitEvent(done)");
  struct Cp {
    void* h;
    const void* d;
    int64_t n;
  } cps[] = {{host->values, dev->values, z.values_bytes},
             {host->wet_mask, dev->wet_mask, z.wet_mask_bytes},
             {host->witness, dev->witness, z.witness_bytes},
             {host->ac2_sparse, dev->ac2_sparse, z.ac2_sparse_bytes}};
  for (const Cp& c : cps)
    if (c.h != nullptr && c.d != nullptr && c.n > 0 &&
        (e = cudaMemcpyAsync(c.h, c.d, static_cast<size_t>(c.n), cudaMemcpyDeviceToHost, st)) != cudaSuccess)
      return cuda_fail(p, e, "cudaMemcpyAsync(download)");
  if ((e = cudaStreamSynchronize(st)) != cudaSuccess) return cuda_fail(p, e, "cudaStreamSynchronize");
  return SWG_ROI_OK;
}

int32_t cuda_plan_synchronize(SwgRoiPlan* p, int32_t blocking, int32_t* complete) {
  CudaPlan* d = static_cast<CudaPlan*>(p->cuda);
  *complete = 0;
  cudaError_t e = blocking ? cudaEventSynchronize(d->done) : cudaEventQuery(d->done);
  if (e == cudaErrorNotReady) {
    cudaGetLastError();  // not an error: still running
    return SWG_ROI_OK;
  }
  if (e != cudaSuccess) return cuda_fail(p, e, blocking ? "cudaEventSynchronize(done)" : "cudaEventQuery(done)");
  *complete = 1;
  return SWG_ROI_OK;
}

int32_t cuda_plan_stream_wait(SwgRoiPlan* p, void* stream) {
  CudaPlan* d = static_cast<CudaPlan*>(p->cuda);
  const cudaError_t e = cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), d->done, 0);
  return e == cudaSuccess ? SWG_ROI_OK : cuda_fail(p, e, "cudaStreamWaitEvent(done)");
}

int32_t cuda_counters(SwgRoiPlan* p, SwgRoiCounters* out) {
  CudaPlan* d = static_cast<CudaPlan*>(p->cuda);
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) return cuda_fail(p, e, "cudaDeviceSynchronize");
  unsigned long long h[5];
  if ((e = cudaMemcpy(h, d->counters, sizeof h, cudaMemcpyDeviceToHost)) != cudaSuccess)
    return cuda_fail(p, e, "cudaMemcpy(counters)");
  out->extractions = h[0];
  out->tasks = h[1];
  out->wet = h[2];
  out->atan2_slow = h[3];
  out->atan2_undecided = h[4];
  return SWG_ROI_OK;
}

int32_t cuda_budget(int64_t reserve, int64_t* budget, int64_t* total) {
  size_t fr = 0, tot = 0;
  if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
    cudaGetLastError();
    return SWG_ROI_E_DEVICE;
  }
  *total = static_cast<int64_t>(tot);
  *budget = static_cast<int64_t>(fr) - reserve;
  return *budget > 0 ? SWG_ROI_OK : SWG_ROI_E_VRAM;
}

int32_t cuda_dev_alloc(int64_t bytes, void** ptr) {
  if (bytes <= 0 || ptr == nullptr) return SWG_ROI_E_ARG;
  *ptr = nullptr;
  const cudaError_t e = cudaMalloc(ptr, static_cast<size_t>(bytes));
  if (e == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    return SWG_ROI_E_VRAM;
  }
  return e == cudaSuccess ? SWG_ROI_OK : (cudaGetLastError(), SWG_ROI_E_DEVICE);
}
int32_t cuda_dev_free(void* ptr) { return cudaFree(ptr) == cudaSuccess ? SWG_ROI_OK : SWG_ROI_E_DEVICE; }
int32_t cuda_dev_stream_create(void** stream) {
  if (stream == nullptr) return SWG_ROI_E_ARG;
  cudaStream_t s = nullptr;
  if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
    *stream = nullptr;
    cudaGetLastError();
    return SWG_ROI_E_DEVICE;
  }
  *stream = s;
  return SWG_ROI_OK;
}
int32_t cuda_dev_stream_destroy(void* stream) {
  if (stream == nullptr) return SWG_ROI_E_ARG;
  return cudaStreamDestroy(static_cast<cudaStream_t>(stream)) == cudaSuccess ? SWG_ROI_OK
                                                                             : (cudaGetLastError(), SWG_ROI_E_DEVICE);
}
int32_t cuda_dev_stream_synchronize(void* stream) {
  return cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) == cudaSuccess ? SWG_ROI_OK
                                                                                 : (cudaGetLastError(), SWG_ROI_E_DEVICE);
}
// consumer waits (device side) for the work enqueued on producer so far; one event per call (setup-path helper)
int32_t cuda_dev_stream_order(void* consumer, void* producer) {
  if (consumer == producer) return SWG_ROI_OK;
  cudaEvent_t ev{};
  if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess)
    return (cudaGetLastError(), SWG_ROI_E_DEVICE);
  cudaError_t e = cudaEventRecord(ev, static_cast<cudaStream_t>(producer));
  if (e == cudaSuccess) e = cudaStreamWaitEvent(static_cast<cudaStream_t>(consumer), ev, 0);
  cudaEventDestroy(ev);  // released by the runtime once complete
  return e == cudaSuccess ? SWG_ROI_OK : (cudaGetLastError(), SWG_ROI_E_DEVICE);
}
int32_t cuda_dev_copy_async(void* dst, const void* src, int64_t bytes, int32_t kind, void* stream) {
  if (bytes < 0 || (bytes > 0 && (dst == nullptr || src == nullptr)) || kind < 0 || kind > 2) return SWG_ROI_E_ARG;
  const cudaMemcpyKind k = kind == SWG_ROI_COPY_H2D   ? cudaMemcpyHostToDevice
                           : kind == SWG_ROI_COPY_D2H ? cudaMemcpyDeviceToHost
                                                      : cudaMemcpyDeviceToDevice;
  if (bytes == 0) return SWG_ROI_OK;
  return cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), k, static_cast<cudaStream_t>(stream)) == cudaSuccess
             ? SWG_ROI_OK
             : (cudaGetLastError(), SWG_ROI_E_DEVICE);
}
int32_t cuda_dev_copy(void* dst, const void* src, int64_t bytes, int32_t kind) {
  if (bytes < 0 || (bytes > 0 && (dst == nullptr || src == nullptr))) return SWG_ROI_E_ARG;
  const cudaMemcpyKind k = kind == SWG_ROI_COPY_H2D   ? cudaMemcpyHostToDevice
                           : kind == SWG_ROI_COPY_D2H ? cudaMemcpyDeviceToHost
                           : kind == SWG_ROI_COPY_D2D ? cudaMemcpyDeviceToDevice
                                                      : cudaMemcpyDefault;
  if (kind < 0 || kind > 2) return SWG_ROI_E_ARG;
  if (bytes == 0) return SWG_ROI_OK;
  return cudaMemcpy(dst, src, static_cast<size_t>(bytes), k) == cudaSuccess ? SWG_ROI_OK
                                                                           : (cudaGetLastError(), SWG_ROI_E_DEVICE);
}

// Test entry (tests/roi/roi_unit.cpp, not part of the C ABI): atan2f_cr (force_dd = 0) or its double-double path
// (force_dd = 1) on the device for n host inputs.  Allocates; never used by an extraction.
int32_t cuda_selftest_atan2(int32_t force_dd, const float* y, const float* x, int32_t n, float* out, int32_t* flags) {
  if (n <= 0) return SWG_ROI_E_ARG;
  const size_t nb = static_cast<size_t>(n) * 4;
  float *dy = nullptr, *dx = nullptr, *dout = nullptr;
  int32_t* dfl = nullptr;
  int32_t st = SWG_ROI_OK;
  if (cudaMalloc(&dy, nb) != cudaSuccess || cudaMalloc(&dx, nb) != cudaSuccess || cudaMalloc(&dout, nb) != cudaSuccess ||
      cudaMalloc(&dfl, nb) != cudaSuccess) {
    st = SWG_ROI_E_DEVICE;
  } else {
    cudaMemcpy(dy, y, nb, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x, nb, cudaMemcpyHostToDevice);
    roi_atan2_selftest_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(force_dd, dy, dx, n, dout, dfl);
    if (cudaMemcpy(out, dout, nb, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(flags, dfl, nb, cudaMemcpyDeviceToHost) != cudaSuccess)
      st = SWG_ROI_E_DEVICE;
  }
  cudaFree(dy);
  cudaFree(dx);
  cudaFree(dout);
  cudaFree(dfl);
  cudaGetLastError();
  return st;
}

}  // namespace roi
}  // namespace swg
