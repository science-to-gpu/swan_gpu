// Lane m1b-nl-triad: CUDA V0 runner — NlV0PointFn through the unified CudaExecutor (ADR-0006), one arena
// (one cudaMalloc), inputs uploaded once before the sweep, outputs downloaded once after it.
#include <chrono>
#include <cstring>

#include "core/arena.h"
#include "core/executor_cuda.cuh"
#include "core/policy.h"
#include "point/nl_v0.h"

namespace swg {
namespace {

void* dev_alloc(uint64_t bytes, void*) {
  void* p = nullptr;
  return cudaMalloc(&p, bytes > 0 ? bytes : 256) == cudaSuccess ? p : nullptr;
}
void dev_free(void* p, void*) { cudaFree(p); }

bool cok(cudaError_t e, const char* what, std::string* err) {
  if (e == cudaSuccess) return true;
  if (err) *err = std::string("cuda ") + what + ": " + cudaGetErrorString(e);
  return false;
}

}  // namespace

bool nl_v0_run_cuda(const NlV0Data& d, const std::string& executor, int32_t ncase, int32_t rot, NlV0Result* r, double* seconds,
                    std::string* err) {
  using Fn = NlV0PointFn<DirFast, ActiveFpProfile>;
  SweepSchedule sched[4];
  sched[0] = nl_v0_schedule(d.ntasks, 64);
  for (int s = 1; s < 4; ++s) sched[s] = nl_v0_schedule(0, 1);
  UnifiedExecConfig cfg;
  cfg.executor = executor;
  cfg.max_slots = 0;
  Arena arena;
  CudaExecutor<Fn, NlV0Views, DirFast, ActiveFpProfile> ex;
  const int64_t slot = nl_slot_reals(d.tab.k);
  if (!ex.plan_and_reserve(ncase, sched, cfg, static_cast<int32_t>(slot), 16, 0, 0, &arena, err)) return false;
  const int64_t n = d.ntasks, nb = d.nb, m = static_cast<int64_t>(ncase) * n * nb;
  auto R = [&](const char* name, uint64_t bytes) { return arena.reserve(name, bytes > 0 ? bytes : 4); };
  const int r_spc = R("SPCSIG", d.spcsig.size() * 4), r_sp1 = R("SIGPOW1", d.sigpow1.size() * 4), r_sp2 = R("SIGPOW2", d.sigpow2.size() * 4);
  const int r_af = R("AF11", d.tab.af11.size() * 4), r_q1 = R("QTRI1", d.tab.qtl1.size() * 4);
  const int r_tin = R("task inputs", d.tin.size() * sizeof(NlTaskIn));
  const int r_ac2 = R("AC2 [task]", d.ac2.size() * 4), r_fp = R("fs_pre", d.fs_pre.size() * 4), r_fq = R("fs_post", d.fs_post.size() * 4);
  const int r_kw = R("KWAVE1", d.kwave1.size() * 4), r_cg = R("CGO1", d.cgo1.size() * 4);
  const int r_i0 = R("IDCMIN", d.idcmin.size() * 4), r_i1 = R("IDCMAX", d.idcmax.size() * 4), r_rk = R("ranks", d.ranks.size() * 4);
  const int r_q2 = R("QTRI2 rows [task]", d.qtl2.size() * 4), r_mra = R("IMATRA in", d.m_ra.size() * 4), r_mda = R("IMATDA in", d.m_da.size() * 4);
  const int r_tra = R("triad IMATRA out", static_cast<uint64_t>(m) * 4), r_tda = R("triad IMATDA out", static_cast<uint64_t>(m) * 4);
  const int r_ora = R("IMATRA out", static_cast<uint64_t>(m) * 4), r_oda = R("IMATDA out", static_cast<uint64_t>(m) * 4);
  const int r_sc = R("scalars out", static_cast<uint64_t>(ncase) * n * kNlNScal * 4), r_ev = R("events", static_cast<uint64_t>(ncase) * n * 4);
  if (!arena.commit(dev_alloc, dev_free, nullptr, err)) return false;
  auto up = [&](int reg, const void* src, size_t bytes) { return bytes == 0 || cok(cudaMemcpy(arena.ptr(reg), src, bytes, cudaMemcpyHostToDevice), "upload", err); };
  if (!up(r_spc, d.spcsig.data(), d.spcsig.size() * 4) || !up(r_sp1, d.sigpow1.data(), d.sigpow1.size() * 4) ||
      !up(r_sp2, d.sigpow2.data(), d.sigpow2.size() * 4) || !up(r_af, d.tab.af11.data(), d.tab.af11.size() * 4) ||
      !up(r_q1, d.tab.qtl1.data(), d.tab.qtl1.size() * 4) || !up(r_tin, d.tin.data(), d.tin.size() * sizeof(NlTaskIn)) ||
      !up(r_ac2, d.ac2.data(), d.ac2.size() * 4) || !up(r_fp, d.fs_pre.data(), d.fs_pre.size() * 4) ||
      !up(r_fq, d.fs_post.data(), d.fs_post.size() * 4) || !up(r_kw, d.kwave1.data(), d.kwave1.size() * 4) ||
      !up(r_cg, d.cgo1.data(), d.cgo1.size() * 4) || !up(r_i0, d.idcmin.data(), d.idcmin.size() * 4) ||
      !up(r_i1, d.idcmax.data(), d.idcmax.size() * 4) || !up(r_rk, d.ranks.data(), d.ranks.size() * 4) ||
      !up(r_q2, d.qtl2.data(), d.qtl2.size() * 4) || !up(r_mra, d.m_ra.data(), d.m_ra.size() * 4) || !up(r_mda, d.m_da.data(), d.m_da.size() * 4))
    return false;
  NlV0Views v;
  v.k = d.tab.k;
  auto F = [&](int reg) { return static_cast<real*>(arena.ptr(reg)); };
  auto I = [&](int reg) { return static_cast<int32_t*>(arena.ptr(reg)); };
  v.spcsig = F(r_spc);
  v.sigpow1 = F(r_sp1);
  v.sigpow2 = F(r_sp2);
  v.af11 = F(r_af);
  v.qtl1 = F(r_q1);
  v.tin = static_cast<const NlTaskIn*>(arena.ptr(r_tin));
  v.ac2 = F(r_ac2);
  v.fs_pre = F(r_fp);
  v.fs_post = F(r_fq);
  v.kwave1 = F(r_kw);
  v.cgo1 = F(r_cg);
  v.idcmin = I(r_i0);
  v.idcmax = I(r_i1);
  v.ranks = I(r_rk);
  v.qtl2 = F(r_q2);
  v.qtl2_len = d.tab.qtl2_len;
  v.m_ra = F(r_mra);
  v.m_da = F(r_mda);
  v.tri_ra = F(r_tra);
  v.tri_da = F(r_tda);
  v.out_ra = F(r_ora);
  v.out_da = F(r_oda);
  v.out_scal = F(r_sc);
  v.ev = static_cast<uint32_t*>(arena.ptr(r_ev));
  v.ntasks = d.ntasks;
  v.rot = rot;
  auto views_fn = [&](int) {
    NlV0Views w = v;
    w.slots = ex.slots_ptr();
    w.slot_stride = ex.slot_stride();
    w.slot_guard = ex.slot_guard();
    return w;
  };
  if (!ex.upload_and_finalize(nullptr, 0x7fc0dead, views_fn, err)) return false;
  const NlV0Views vv = views_fn(0);
  UnifiedSweepStats st;
  const auto t0 = std::chrono::steady_clock::now();
  if (!ex.run_sweep(0, vv, false, &st, err)) return false;
  if (!cok(cudaDeviceSynchronize(), "sync", err)) return false;
  // second (timed) sweep: first-launch costs excluded
  const auto t1 = std::chrono::steady_clock::now();
  if (!ex.run_sweep(0, vv, false, &st, err)) return false;
  if (!cok(cudaDeviceSynchronize(), "sync", err)) return false;
  const auto t2 = std::chrono::steady_clock::now();
  (void)t0;
  if (seconds) *seconds = std::chrono::duration<double>(t2 - t1).count();
  std::vector<real> tri_ra(static_cast<size_t>(m)), tri_da(static_cast<size_t>(m)), out_ra(static_cast<size_t>(m)), out_da(static_cast<size_t>(m)),
      sc(static_cast<size_t>(ncase) * static_cast<size_t>(n) * kNlNScal);
  std::vector<uint32_t> ev(static_cast<size_t>(ncase) * static_cast<size_t>(n));
  auto down = [&](void* dst, int reg, size_t bytes) { return cok(cudaMemcpy(dst, arena.ptr(reg), bytes, cudaMemcpyDeviceToHost), "download", err); };
  if (!down(tri_ra.data(), r_tra, tri_ra.size() * 4) || !down(tri_da.data(), r_tda, tri_da.size() * 4) ||
      !down(out_ra.data(), r_ora, out_ra.size() * 4) || !down(out_da.data(), r_oda, out_da.size() * 4) ||
      !down(sc.data(), r_sc, sc.size() * 4) || !down(ev.data(), r_ev, ev.size() * 4))
    return false;
  r->arena_allocations = static_cast<int64_t>(arena.allocations());
  r->arena_late = static_cast<int64_t>(arena.late_requests());
  r->arena_bytes = arena.planned_bytes();
  r->slots = ex.nslots();
  nl_v0_compare(d, ncase, rot, tri_ra, tri_da, out_ra, out_da, sc, ev, r);
  return true;
}

}  // namespace swg
