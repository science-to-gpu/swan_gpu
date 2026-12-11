// Comprehensive CUDA 0-bit-diff verification of single-source src/phys/qcm/{qcm_math,qcm_fft,qcm}.h
// against PRISTINE compiled SWAN 41.51 serial oracle objects (oracle/build/serial/*.o via qcm_ref_bridge.f90)
// and host glibc libm, across CTA sizes 32/64/128 and multi-block concurrent batches (lane stage2-qcm-gen4, M-S2D).
// Built with --fmad=false -Werror all-warnings -Xptxas=-warn-spills,-warn-lmem-usage,-Werror (0 spills enforced).
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "qcm_test_common.h"

namespace {

using namespace swg_qcm_test;
namespace mq = swg::phys::qcm::mathq;

#define CUDA_CHECK(call)                                                                           \
  do {                                                                                             \
    const cudaError_t _e = (call);                                                                 \
    if (_e != cudaSuccess) {                                                                       \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(2);                                                                                \
    }                                                                                              \
  } while (0)

template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  size_t count = 0;
  DevBuf() = default;
  ~DevBuf() {
    if (ptr) cudaFree(ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  void alloc(size_t n) {
    if (ptr) cudaFree(ptr);
    count = n > 0 ? n : 1u;
    CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
  }
  void upload(const std::vector<T>& h) {
    alloc(h.size());
    if (!h.empty()) CUDA_CHECK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  void download(std::vector<T>& h) const {
    if (!h.empty()) CUDA_CHECK(cudaMemcpy(h.data(), ptr, h.size() * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

// ---------------------------------------------------------------------------------------------------------
// Device kernels (single-source QCM/FFT/math routines via BlockLane)
// ---------------------------------------------------------------------------------------------------------
__global__ void k_qcm_math(const float* xs, const float* ys, float* out_cos, float* out_sinh, float* out_atan2,
                           int32_t n) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    out_cos[i] = mq::cosf(xs[i]);
    out_sinh[i] = mq::sinhf(xs[i]);
    out_atan2[i] = mq::atan2f(ys[i], xs[i]);
  }
}

__global__ void k_cfft2(int32_t dir, qfft::Fft2Plan plan, double* c, const double* wsave, double* work, int32_t* ier) {
  swg::BlockLane lane;
  const int32_t rc =
      (dir > 0) ? qfft::cfft2f(lane, plan, c, wsave, work) : qfft::cfft2b(lane, plan, c, wsave, work);
  if (lane.leader()) *ier = rc;
}

__global__ void k_tukeywin(double* a, int32_t n, float pi) {
  swg::BlockLane lane;
  qcm::tukeywin(lane, a, n, pi);
}

__global__ void k_svalqi(qcm::InGrid g, const float* xs, const float* ys, const int32_t* zeros, float* out,
                         int32_t* status, int32_t n) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    int32_t st = qcm::kQcmOk;
    out[i] = qcm::detail::svalqi(xs[i], ys[i], g, zeros[i], &st);
    status[i] = st;
  }
}

struct DevCaseArgs {
  qcm::QcmConst c;
  qcm::QcmPoint pt;
  qcm::QcmSurfIn sin;
  qcm::QcmFields f;
};

__global__ void k_swqcdft(const DevCaseArgs* a, qcm::QcmWork wk, int32_t* status) {
  swg::BlockLane lane;
  const int32_t st = qcm::swqcdft(lane, a->c, a->pt, a->f.dep2, a->f.kwave1, a->f.cgo1, wk, wk.sigft, wk.cgft);
  if (lane.leader()) *status = st;
}

__global__ void k_swqcdft_per_lane(const DevCaseArgs* a, qcm::QcmWork wk, int32_t* lane_status) {
  swg::BlockLane lane;
  const int32_t st = qcm::swqcdft(lane, a->c, a->pt, a->f.dep2, a->f.kwave1, a->f.cgo1, wk, wk.sigft, wk.cgft);
  lane_status[lane.lane_id()] = st;
}

__global__ void k_swqcuft(const DevCaseArgs* a, qcm::QcmWork wk, int32_t* status) {
  swg::BlockLane lane;
  const int32_t st = qcm::swqcuft(lane, a->c, a->pt, a->f.dep2, a->f.ux2, a->f.uy2, wk, wk.uxft, wk.uyft);
  if (lane.leader()) *status = st;
}

__global__ void k_swqcwig(const DevCaseArgs* a, qcm::QcmWork wk, int32_t* status) {
  swg::BlockLane lane;
  const int32_t st = qcm::swqcwig(lane, a->c, a->pt, a->f.ac2, a->f.dep2, wk.w, wk.dwdx, wk.dwdy);
  if (lane.leader()) *status = st;
}

__global__ void k_swqcscat(const DevCaseArgs* a, qcm::QcmWork wk, float* memq_pt) {
  swg::BlockLane lane;
  qcm::swqcscat(lane, a->c, a->pt, wk.w, wk.dwdx, wk.dwdy, wk.sigft, wk.cgft, wk.uxft, wk.uyft, a->f.dep2, a->f.kwave1,
                a->f.cgo1, wk.arr, memq_pt);
}

__global__ void k_swqcsurf(const DevCaseArgs* a, qcm::QcmWork wk, float* memb_pt, int32_t* status) {
  swg::BlockLane lane;
  const int32_t st = qcm::swqcsurf(lane, a->c, a->pt, a->f.ac2, a->f.dep2, a->f.kwave1, a->f.cgo1, wk, memb_pt);
  if (lane.leader()) *status = st;
}

__global__ void k_filqcm(const DevCaseArgs* a, const float* memq_pt, const float* memb_pt, float* imatra,
                         float* redc0_4, float* dissc0_2, float* plqcs, float* plwbrk) {
  swg::BlockLane lane;
  qcm::filqcm(lane, a->c, a->f.isstop, a->f.idcmin, a->f.idcmax, memq_pt, memb_pt, imatra, redc0_4, dissc0_2, plqcs,
              plwbrk);
}

__global__ void k_qcsource_batch(const DevCaseArgs* a, int32_t iter, int32_t swpdir, const qcm::QcmMats* mats_arr,
                                 const qcm::QcmWork* wk_arr, float* memq_batch, float* memb_batch,
                                 float* disbk1_batch, int32_t* status_batch, int32_t nsp) {
  swg::BlockLane lane;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t st = qcm::qcsource(lane, a->c, a->pt, iter, swpdir, a->f, a->sin, mats_arr[b], wk_arr[b],
                                   memq_batch + static_cast<int64_t>(b) * nsp,
                                   memb_batch + static_cast<int64_t>(b) * nsp, disbk1_batch + b);
  if (lane.leader()) status_batch[b] = st;
}

// ---------------------------------------------------------------------------------------------------------
// Device fixture mirror (uploads all read-only arrays of a QcmFixture to GPU)
// ---------------------------------------------------------------------------------------------------------
struct DevFixture {
  DevBuf<float> kx, ky, xpsc, xpd, ypd, kxd, kyd, spcsig, spcdir;
  DevBuf<double> wsave, wsavd;
  DevBuf<float> d_dep_in, d_ux_in, d_uy_in, d_wlev_in;
  DevBuf<int32_t> kgrpgl, idcmin, idcmax;
  DevBuf<float> disbk0, ac2, dep2, ux2, uy2, kwave1, cgo1;
  DevBuf<DevCaseArgs> args;

  void upload(const QcmFixture& f) {
    kx.upload(f.kx);
    ky.upload(f.ky);
    xpsc.upload(f.xpsc);
    xpd.upload(f.xpd);
    ypd.upload(f.ypd);
    kxd.upload(f.kxd);
    kyd.upload(f.kyd);
    spcsig.upload(f.spcsig);
    spcdir.upload(f.spcdir);
    wsave.upload(f.wsave);
    wsavd.upload(f.wsavd);
    d_dep_in.upload(f.g_depth.arr);
    d_ux_in.upload(f.g_ux.arr);
    d_uy_in.upload(f.g_uy.arr);
    d_wlev_in.upload(f.g_wlev.arr);
    kgrpgl.upload(f.kgrpgl);
    disbk0.upload(f.disbk0);
    ac2.upload(f.ac2);
    dep2.upload(f.dep2);
    ux2.upload(f.ux2);
    uy2.upload(f.uy2);
    std::vector<float> kw1(f.kwave_full.begin(), f.kwave_full.begin() + f.msc);
    std::vector<float> cg1(f.cgo_full.begin(), f.cgo_full.begin() + f.msc);
    kwave1.upload(kw1);
    cgo1.upload(cg1);
    idcmin.upload(f.idcmin);
    idcmax.upload(f.idcmax);

    DevCaseArgs a{};
    a.c = f.make_const();
    a.c.kx = kx.ptr;
    a.c.ky = ky.ptr;
    a.c.xpsc = xpsc.ptr;
    a.c.xpd = xpd.ptr;
    a.c.ypd = ypd.ptr;
    a.c.kxd = kxd.ptr;
    a.c.kyd = kyd.ptr;
    a.c.spcsig = spcsig.ptr;
    a.c.spcdir = spcdir.ptr;
    a.c.wsave = wsave.ptr;
    a.c.wsavd = wsavd.ptr;
    a.c.g_depth.arr = d_dep_in.ptr;
    a.c.g_ux.arr = d_ux_in.ptr;
    a.c.g_uy.arr = d_uy_in.ptr;
    a.c.g_wlev.arr = d_wlev_in.ptr;
    a.c.kgrpgl = kgrpgl.ptr;
    a.c.disbk0 = disbk0.ptr;
    a.pt = f.pt;
    a.sin = f.sin;
    a.f.ac2 = ac2.ptr;
    a.f.dep2 = dep2.ptr;
    a.f.ux2 = ux2.ptr;
    a.f.uy2 = uy2.ptr;
    a.f.kwave1 = kwave1.ptr;
    a.f.cgo1 = cgo1.ptr;
    a.f.idcmin = idcmin.ptr;
    a.f.idcmax = idcmax.ptr;
    a.f.isstop = f.isstop;
    args.upload(std::vector<DevCaseArgs>{a});
  }
};

struct DevWork {
  DevBuf<float> w, dwdx, dwdy, arr, sigft, cgft, uxft, uyft, dz, disqc, wd, scal;
  DevBuf<double> cft, rft, sft, wft, cfd, wfd;

  void upload(const HostWork& h) {
    w.upload(h.w);
    dwdx.upload(h.dwdx);
    dwdy.upload(h.dwdy);
    arr.upload(h.arr);
    sigft.upload(h.sigft);
    cgft.upload(h.cgft);
    uxft.upload(h.uxft);
    uyft.upload(h.uyft);
    cft.upload(h.cft);
    rft.upload(h.rft);
    sft.upload(h.sft);
    wft.upload(h.wft);
    dz.upload(h.dz);
    cfd.upload(h.cfd);
    wfd.upload(h.wfd);
    disqc.upload(h.disqc);
    wd.upload(h.wd);
    scal.upload(h.scal);
  }

  qcm::QcmWork view() const {
    qcm::QcmWork v;
    v.w = w.ptr;
    v.dwdx = dwdx.ptr;
    v.dwdy = dwdy.ptr;
    v.arr = arr.ptr;
    v.sigft = sigft.ptr;
    v.cgft = cgft.ptr;
    v.uxft = uxft.ptr;
    v.uyft = uyft.ptr;
    v.cft = cft.ptr;
    v.rft = rft.ptr;
    v.sft = sft.ptr;
    v.wft = wft.ptr;
    v.dz = dz.ptr;
    v.cfd = cfd.ptr;
    v.wfd = wfd.ptr;
    v.disqc = disqc.ptr;
    v.wd = wd.ptr;
    v.scal = scal.ptr;
    return v;
  }
};

struct Suite {
  int passed = 0;
  int failed = 0;

  void check(const std::string& name, bool ok, const std::string& info = "") {
    if (ok) {
      ++passed;
      std::printf("  [PASS] %s%s%s\n", name.c_str(), info.empty() ? "" : " : ", info.c_str());
    } else {
      ++failed;
      std::printf("  [FAIL] %s%s%s\n", name.c_str(), info.empty() ? "" : " : ", info.c_str());
    }
  }

  void check_f32(const std::string& name, const float* got, const float* expected, int64_t n) {
    const DiffInfo d = diff_f32(got, expected, n);
    char buf[160];
    if (d.count == 0) {
      std::snprintf(buf, sizeof(buf), "0/%lld bit diffs", static_cast<long long>(n));
    } else {
      std::snprintf(buf, sizeof(buf), "%llu/%lld diffs (first idx=%lld got=0x%08llx ref=0x%08llx)",
                    static_cast<unsigned long long>(d.count), static_cast<long long>(n),
                    static_cast<long long>(d.first_idx), static_cast<unsigned long long>(d.first_got),
                    static_cast<unsigned long long>(d.first_ref));
    }
    check(name, d.count == 0, buf);
  }

  void check_f64(const std::string& name, const double* got, const double* expected, int64_t n) {
    const DiffInfo d = diff_f64(got, expected, n);
    char buf[180];
    if (d.count == 0) {
      std::snprintf(buf, sizeof(buf), "0/%lld bit diffs", static_cast<long long>(n));
    } else {
      std::snprintf(buf, sizeof(buf), "%llu/%lld diffs (first idx=%lld got=0x%016llx ref=0x%016llx)",
                    static_cast<unsigned long long>(d.count), static_cast<long long>(n),
                    static_cast<long long>(d.first_idx), static_cast<unsigned long long>(d.first_got),
                    static_cast<unsigned long long>(d.first_ref));
    }
    check(name, d.count == 0, buf);
  }
};

void test_cuda_math(Suite& S) {
  const int32_t N = 131072;
  std::vector<float> hx(static_cast<size_t>(N)), hy(static_cast<size_t>(N));
  Rng rng(0xC0DA0001ULL);
  auto u2f = [](uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
  };
  for (int32_t i = 0; i < N; ++i) {
    const uint64_t v = rng.next_u64();
    uint32_t ux = static_cast<uint32_t>(v);
    uint32_t uy = static_cast<uint32_t>(v >> 32);
    if ((i & 3) == 0) {
      ux = (ux & 0x807fffffu) | ((0x70u + static_cast<uint32_t>(v % 36u)) << 23);
      uy = (uy & 0x807fffffu) | ((0x70u + static_cast<uint32_t>((v >> 8) % 36u)) << 23);
    }
    hx[static_cast<size_t>(i)] = u2f(ux);
    hy[static_cast<size_t>(i)] = u2f(uy);
  }
  // Inject edge values at front
  const float edge[] = {0.0f, -0.0f, 1e-12f, 0.125f, 0.78539816f, 1.5707963f, 3.14159265f, 9.0f, 88.722839f, 89.415985f,
                        100.0f, -100.0f, INFINITY, -INFINITY, NAN};
  for (size_t k = 0; k < sizeof(edge) / sizeof(edge[0]); ++k) {
    hx[k] = edge[k];
    hy[k] = edge[(k + 5) % (sizeof(edge) / sizeof(edge[0]))];
  }

  DevBuf<float> dx, dy, dc, ds, da;
  dx.upload(hx);
  dy.upload(hy);
  dc.alloc(static_cast<size_t>(N));
  ds.alloc(static_cast<size_t>(N));
  da.alloc(static_cast<size_t>(N));

  k_qcm_math<<<(N + 255) / 256, 256>>>(dx.ptr, dy.ptr, dc.ptr, ds.ptr, da.ptr, N);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> hc(static_cast<size_t>(N)), hs(static_cast<size_t>(N)), ha(static_cast<size_t>(N));
  dc.download(hc);
  ds.download(hs);
  da.download(ha);

  uint64_t bad_c = 0, bad_s = 0, bad_a = 0;
  for (int32_t i = 0; i < N; ++i) {
    const float rc = ::cosf(hx[static_cast<size_t>(i)]);
    const float rs = ::sinhf(hx[static_cast<size_t>(i)]);
    const float ra = ::atan2f(hy[static_cast<size_t>(i)], hx[static_cast<size_t>(i)]);
    auto eq = [](float a, float b) { return (std::isnan(a) && std::isnan(b)) || f2u(a) == f2u(b); };
    if (!eq(hc[static_cast<size_t>(i)], rc)) ++bad_c;
    if (!eq(hs[static_cast<size_t>(i)], rs)) ++bad_s;
    if (!eq(ha[static_cast<size_t>(i)], ra)) ++bad_a;
  }
  S.check("cuda_qcm_math_cosf", bad_c == 0, std::to_string(bad_c) + "/" + std::to_string(N) + " diffs");
  S.check("cuda_qcm_math_sinhf", bad_s == 0, std::to_string(bad_s) + "/" + std::to_string(N) + " diffs");
  S.check("cuda_qcm_math_atan2f", bad_a == 0, std::to_string(bad_a) + "/" + std::to_string(N) + " diffs");
}

void test_cuda_fft(Suite& S, const std::vector<int>& ctas) {
  struct SizeCase {
    int32_t ldim, l, m;
  };
  const SizeCase cases[] = {
      {2, 2, 2},    {4, 4, 4},    {5, 5, 3},     {8, 6, 8},     {7, 7, 7},
      {10, 9, 10},  {11, 11, 6},  {14, 12, 15},  {13, 13, 14},  {16, 16, 12},
  };
  Rng rng(0xC0DAFF75ULL);
  for (const SizeCase& sc : cases) {
    const int32_t lensav = 2 * sc.l + qfft::ilog2_fftpack(sc.l) + 2 * sc.m + qfft::ilog2_fftpack(sc.m) + 8;
    const int32_t lenwrk = 2 * sc.l * sc.m;
    std::vector<double> ws(static_cast<size_t>(lensav), 0.0);
    qfft::cfft2i(sc.l, sc.m, ws.data(), lensav);
    const qfft::Fft2Plan plan = qfft::fft2_plan(sc.ldim, sc.l, sc.m, lensav, lenwrk);

    const int64_t n = 2LL * sc.ldim * sc.m;
    std::vector<double> c0(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) c0[static_cast<size_t>(i)] = rng.uniform_d(-3.5, 3.5);

    DevBuf<double> d_ws, d_c, d_wk;
    DevBuf<int32_t> d_ier;
    d_ws.upload(ws);
    d_wk.alloc(static_cast<size_t>(lenwrk));
    d_ier.alloc(1u);

    for (int dir : {1, -1}) {
      std::vector<double> c_ref = c0, ws_r = ws, wk_r(static_cast<size_t>(lenwrk), 0.0);
      int32_t e_r = -99;
      qcmref_cfft2(dir, sc.ldim, sc.l, sc.m, c_ref.data(), ws_r.data(), lensav, wk_r.data(), lenwrk, &e_r);

      for (int cta : ctas) {
        d_c.upload(c0);
        k_cfft2<<<1, static_cast<unsigned>(cta)>>>(dir, plan, d_c.ptr, d_ws.ptr, d_wk.ptr, d_ier.ptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> c_gpu(static_cast<size_t>(n));
        std::vector<int32_t> ier_gpu(1u, -1);
        d_c.download(c_gpu);
        d_ier.download(ier_gpu);
        char tag[64];
        std::snprintf(tag, sizeof(tag), "cuda_cfft2%s(%dx%d,ld=%d,cta=%d)", dir > 0 ? "f" : "b", sc.l, sc.m, sc.ldim,
                      cta);
        if (ier_gpu[0] != 0 || e_r != 0) {
          S.check(tag, false, "ier mismatch");
        } else {
          S.check_f64(tag, c_gpu.data(), c_ref.data(), n);
        }
      }
    }
  }
}

void test_cuda_tukey_and_svalqi(Suite& S, const std::vector<int>& ctas) {
  const float pi_ref = 3.1415927f;
  {
    int32_t ip[64] = {};
    float rp[64] = {};
    rp[ref::kRpPi] = pi_ref;
    qcmref_set_case(ip, rp);
  }
  for (int32_t n : {4, 7, 8, 12, 16, 17}) {
    std::vector<double> a_ref(static_cast<size_t>(n * n), -1.0);
    qcmref_tukeywin(a_ref.data(), n);
    DevBuf<double> d_a;
    for (int cta : ctas) {
      d_a.upload(std::vector<double>(static_cast<size_t>(n * n), -1.0));
      k_tukeywin<<<1, static_cast<unsigned>(cta)>>>(d_a.ptr, n, pi_ref);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<double> a_gpu(static_cast<size_t>(n * n));
      d_a.download(a_gpu);
      char tag[48];
      std::snprintf(tag, sizeof(tag), "cuda_tukeywin(n=%d,cta=%d)", n, cta);
      S.check_f64(tag, a_gpu.data(), a_ref.data(), static_cast<int64_t>(n) * n);
    }
  }

  // SVALQI 2-D rotated + EXCFLD on GPU
  QcmFixture f = make_rich_fixture(0xC0DA5A11ULL);
  f.g_depth.arr[static_cast<size_t>(3 + f.g_depth.mxg * 3)] = f.g_depth.excfld;
  f.g_depth.arr[static_cast<size_t>(6 + f.g_depth.mxg * 5)] = f.g_depth.excfld;
  f.g_depth.arr[static_cast<size_t>(7 + f.g_depth.mxg * 5)] = f.g_depth.excfld;
  f.sync_ref();

  const float pts[][2] = {{50.0f, 40.0f},   {110.0f, 95.0f},  {60.0f, 50.0f},   {130.0f, 100.0f},
                          {-21.0f, -31.0f}, {-80.0f, -80.0f}, {500.0f, 500.0f}, {200.0f, 140.0f}};
  std::vector<float> xs, ys, ref_v;
  std::vector<int32_t> zs;
  for (int32_t zero : {0, 1}) {
    for (const auto& xy : pts) {
      xs.push_back(xy[0]);
      ys.push_back(xy[1]);
      zs.push_back(zero);
      ref_v.push_back(qcmref_svalqi(xy[0], xy[1], 1, zero));
    }
  }
  const int32_t np = static_cast<int32_t>(xs.size());
  DevBuf<float> d_arr, d_xs, d_ys, d_out;
  DevBuf<int32_t> d_zs, d_st;
  d_arr.upload(f.g_depth.arr);
  d_xs.upload(xs);
  d_ys.upload(ys);
  d_zs.upload(zs);
  d_out.alloc(static_cast<size_t>(np));
  d_st.alloc(static_cast<size_t>(np));
  qcm::InGrid dg = f.g_depth.view();
  dg.arr = d_arr.ptr;
  k_svalqi<<<1, 32>>>(dg, d_xs.ptr, d_ys.ptr, d_zs.ptr, d_out.ptr, d_st.ptr, np);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> gpu_v(static_cast<size_t>(np));
  d_out.download(gpu_v);
  S.check_f32("cuda_svalqi_2d_excfld", gpu_v.data(), ref_v.data(), np);
}

void test_cuda_qcm_routines(Suite& S, const std::vector<int>& ctas) {
  // 1. SWQCDFT, SWQCUFT, SWQCWIG, SWQCSCAT, SWQCSURF, FILQCM individual routine checks across CTA sizes
  {
    QcmFixture f = make_rich_fixture(0xC0DA1001ULL);
    f.varwlv = 1;
    f.g_depth.arr[static_cast<size_t>(5 + f.g_depth.mxg * 4)] = f.g_depth.excfld;
    f.pnums18 = 0.05f;
    f.sync_ref();

    DevFixture df;
    df.upload(f);

    // Reference outputs via verbatim SwanQCM.o
    HostWork hr;
    hr.resize(f.work_sizes());
    std::vector<double> ws_ft = f.wsave, ws_fd = f.wsavd;
    qcmref_swqcdft(hr.sigft.data(), hr.cgft.data(), f.dep2.data(), f.kwave_full.data(), f.cgo_full.data(),
                   hr.cft.data(), hr.rft.data(), hr.sft.data(), hr.wft.data(), ws_ft.data());
    qcmref_swqcuft(hr.uxft.data(), hr.uyft.data(), f.dep2.data(), f.ux2.data(), f.uy2.data(),
                   hr.cft.data(), hr.rft.data(), hr.sft.data(), hr.wft.data(), ws_ft.data());
    qcmref_swqcwig(hr.w.data(), hr.dwdx.data(), hr.dwdy.data(), f.ac2.data(), f.dep2.data(),
                   f.pt.rdx, f.pt.rdy, f.spcdir.data(), f.spcsig.data());
    const size_t nsp = static_cast<size_t>(f.mdc * f.msc);
    const size_t pt_off = nsp * static_cast<size_t>(f.pt.kcgrd[0] - 1);
    std::vector<float> memq_ref(nsp * static_cast<size_t>(f.mcgrd), 0.0f);
    std::vector<float> memb_ref(nsp * static_cast<size_t>(f.mcgrd), 0.0f);
    qcmref_swqcscat(memq_ref.data(), hr.w.data(), hr.dwdx.data(), hr.dwdy.data(), hr.sigft.data(), hr.cgft.data(),
                    hr.uxft.data(), hr.uyft.data(), f.dep2.data(), f.kwave_full.data(), f.cgo_full.data(),
                    f.spcdir.data(), f.spcsig.data());
    qcmref_swqcsurf(memb_ref.data(), f.ac2.data(), f.dep2.data(), hr.cfd.data(), hr.wfd.data(), ws_fd.data(),
                    f.kwave_full.data(), f.cgo_full.data(), f.spcdir.data(), f.spcsig.data());

    for (int cta : ctas) {
      HostWork h0;
      h0.resize(f.work_sizes());
      DevWork dw;
      dw.upload(h0);
      DevBuf<int32_t> d_st;
      d_st.alloc(1u);
      DevBuf<float> d_memq, d_memb;
      d_memq.upload(std::vector<float>(nsp, 0.0f));
      d_memb.upload(std::vector<float>(nsp, 0.0f));

      k_swqcdft<<<1, static_cast<unsigned>(cta)>>>(df.args.ptr, dw.view(), d_st.ptr);
      CUDA_CHECK(cudaGetLastError());
      k_swqcuft<<<1, static_cast<unsigned>(cta)>>>(df.args.ptr, dw.view(), d_st.ptr);
      CUDA_CHECK(cudaGetLastError());
      k_swqcwig<<<1, static_cast<unsigned>(cta)>>>(df.args.ptr, dw.view(), d_st.ptr);
      CUDA_CHECK(cudaGetLastError());
      k_swqcscat<<<1, static_cast<unsigned>(cta)>>>(df.args.ptr, dw.view(), d_memq.ptr);
      CUDA_CHECK(cudaGetLastError());
      k_swqcsurf<<<1, static_cast<unsigned>(cta)>>>(df.args.ptr, dw.view(), d_memb.ptr, d_st.ptr);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<float> g_sig(hr.sigft.size()), g_cg(hr.cgft.size()), g_ux(hr.uxft.size()), g_uy(hr.uyft.size());
      std::vector<float> g_w(hr.w.size()), g_dx(hr.dwdx.size()), g_dy(hr.dwdy.size());
      std::vector<float> g_memq(nsp), g_memb(nsp);
      dw.sigft.download(g_sig);
      dw.cgft.download(g_cg);
      dw.uxft.download(g_ux);
      dw.uyft.download(g_uy);
      dw.w.download(g_w);
      dw.dwdx.download(g_dx);
      dw.dwdy.download(g_dy);
      d_memq.download(g_memq);
      d_memb.download(g_memb);

      const std::string ctag = "_cta" + std::to_string(cta);
      S.check_f32("cuda_swqcdft_sigft" + ctag, g_sig.data(), hr.sigft.data(), static_cast<int64_t>(g_sig.size()));
      S.check_f32("cuda_swqcdft_cgft" + ctag, g_cg.data(), hr.cgft.data(), static_cast<int64_t>(g_cg.size()));
      S.check_f32("cuda_swqcuft_uxft" + ctag, g_ux.data(), hr.uxft.data(), static_cast<int64_t>(g_ux.size()));
      S.check_f32("cuda_swqcuft_uyft" + ctag, g_uy.data(), hr.uyft.data(), static_cast<int64_t>(g_uy.size()));
      S.check_f32("cuda_swqcwig_W" + ctag, g_w.data(), hr.w.data(), static_cast<int64_t>(g_w.size()));
      S.check_f32("cuda_swqcwig_dwdx" + ctag, g_dx.data(), hr.dwdx.data(), static_cast<int64_t>(g_dx.size()));
      S.check_f32("cuda_swqcwig_dwdy" + ctag, g_dy.data(), hr.dwdy.data(), static_cast<int64_t>(g_dy.size()));
      S.check_f32("cuda_swqcscat_memqcm" + ctag, g_memq.data(), memq_ref.data() + pt_off, static_cast<int64_t>(nsp));
      S.check_f32("cuda_swqcsurf_memqcb" + ctag, g_memb.data(), memb_ref.data() + pt_off, static_cast<int64_t>(nsp));
    }

    // Also test SWQCSURF VARCHK converging path (varD > 0 -> iter 1 rescales 0.99/1.01 -> varD < 0, keep=true) on GPU
    QcmFixture fv = make_rich_fixture(0xC0DA5A8FULL);
    for (float& v : fv.disbk0) v = -0.06f;
    fv.disbk0[static_cast<size_t>(fv.pt.kcgrd[0] - 1)] = 2.0e-4f;
    fv.sync_ref();
    DevFixture dfv;
    dfv.upload(fv);
    HostWork hrv;
    hrv.resize(fv.work_sizes());
    std::vector<double> ws_fdv = fv.wsavd;
    std::vector<float> memb_vref(nsp * static_cast<size_t>(fv.mcgrd), 0.0f);
    qcmref_swqcsurf(memb_vref.data(), fv.ac2.data(), fv.dep2.data(), hrv.cfd.data(), hrv.wfd.data(), ws_fdv.data(),
                    fv.kwave_full.data(), fv.cgo_full.data(), fv.spcdir.data(), fv.spcsig.data());
    HostWork h0v;
    h0v.resize(fv.work_sizes());
    DevWork dwv;
    dwv.upload(h0v);
    DevBuf<float> d_membv;
    d_membv.upload(std::vector<float>(nsp, 0.0f));
    DevBuf<int32_t> d_stv;
    d_stv.alloc(1u);
    k_swqcsurf<<<1, 64>>>(dfv.args.ptr, dwv.view(), d_membv.ptr, d_stv.ptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> g_membv(nsp);
    d_membv.download(g_membv);
    S.check_f32("cuda_swqcsurf_varchk_iter_memqcb", g_membv.data(),
                memb_vref.data() + nsp * static_cast<size_t>(fv.pt.kcgrd[0] - 1), static_cast<int64_t>(nsp));

    // Also test FILQCM wide-sweep (> MDC) on GPU
    QcmFixture fw = make_rich_fixture(0xC0DAF110ULL);
    fw.idcmin[0] = 1;
    fw.idcmax[0] = fw.mdc + 4;
    fw.sync_ref();
    DevFixture dfw;
    dfw.upload(fw);
    Rng rng(0xC0DAF111ULL);
    std::vector<float> im_r(nsp), red_r(nsp * ref::kSwanMreds), dis_r(nsp * ref::kSwanMdisp);
    std::vector<float> plq_r(nsp * static_cast<size_t>(fw.nptst), 0.0f),
        plb_r(nsp * static_cast<size_t>(fw.nptst), 0.0f);
    std::vector<float> mq_full(nsp * static_cast<size_t>(fw.mcgrd), 0.0f),
        mb_full(nsp * static_cast<size_t>(fw.mcgrd), 0.0f);
    const size_t woff = nsp * static_cast<size_t>(fw.pt.kcgrd[0] - 1);
    const size_t tpoff = nsp * static_cast<size_t>(fw.iptst - 1);
    for (size_t i = 0; i < nsp; ++i) {
      im_r[i] = rng.uniform_f(-0.5f, 0.5f);
      mq_full[woff + i] = rng.uniform_f(-0.3f, 0.3f);
      mb_full[woff + i] = rng.uniform_f(-0.2f, 0.1f);
    }
    for (size_t i = 0; i < red_r.size(); ++i) red_r[i] = rng.uniform_f(-0.2f, 0.2f);
    for (size_t i = 0; i < dis_r.size(); ++i) dis_r[i] = rng.uniform_f(-0.2f, 0.2f);
    std::vector<float> im_0 = im_r, red_0 = red_r, dis_0 = dis_r;
    qcmref_filqcm(im_r.data(), fw.idcmin.data(), fw.idcmax.data(), fw.isstop, mq_full.data(), mb_full.data(),
                  plq_r.data(), plb_r.data(), red_r.data(), dis_r.data());
    DevBuf<float> d_mq, d_mb, d_im, d_red, d_dis, d_plq, d_plb;
    d_mq.upload(std::vector<float>(mq_full.begin() + static_cast<std::ptrdiff_t>(woff),
                                   mq_full.begin() + static_cast<std::ptrdiff_t>(woff + nsp)));
    d_mb.upload(std::vector<float>(mb_full.begin() + static_cast<std::ptrdiff_t>(woff),
                                   mb_full.begin() + static_cast<std::ptrdiff_t>(woff + nsp)));
    d_im.upload(im_0);
    d_red.upload(red_0);
    d_dis.upload(dis_0);
    d_plq.upload(std::vector<float>(nsp, 0.0f));
    d_plb.upload(std::vector<float>(nsp, 0.0f));
    k_filqcm<<<1, 64>>>(dfw.args.ptr, d_mq.ptr, d_mb.ptr, d_im.ptr, d_red.ptr + 3 * nsp, d_dis.ptr + nsp, d_plq.ptr,
                        d_plb.ptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> im_g(nsp), red_g(red_r.size()), dis_g(dis_r.size()), plq_g(nsp), plb_g(nsp);
    d_im.download(im_g);
    d_red.download(red_g);
    d_dis.download(dis_g);
    d_plq.download(plq_g);
    d_plb.download(plb_g);
    S.check_f32("cuda_filqcm_wide_imatra", im_g.data(), im_r.data(), static_cast<int64_t>(nsp));
    S.check_f32("cuda_filqcm_wide_redc0", red_g.data(), red_r.data(), static_cast<int64_t>(red_r.size()));
    S.check_f32("cuda_filqcm_wide_dissc0", dis_g.data(), dis_r.data(), static_cast<int64_t>(dis_r.size()));
    S.check_f32("cuda_filqcm_wide_plqcs", plq_g.data(), plq_r.data() + tpoff, static_cast<int64_t>(nsp));
    S.check_f32("cuda_filqcm_wide_plwbrk", plb_g.data(), plb_r.data() + tpoff, static_cast<int64_t>(nsp));
  }

  // 2. Full QCSOURCE orchestration on GPU across ALL modes + multi-block concurrent batch (B = 8)
  struct SrcMode {
    std::string name;
    int32_t igen, iqcm, icur, isurf, iter, swpdir, ix, iy, batch;
  };
  const SrcMode modes[] = {
      {"cuda_qcsource_iqcm1_swp1", 3, 1, 0, 1, 2, 1, 5, 4, 1},
      {"cuda_qcsource_iqcm1_swp2_reuse", 3, 1, 0, 1, 2, 2, 5, 4, 1},
      {"cuda_qcsource_iqcm2_curr", 3, 2, 1, 1, 2, 1, 5, 4, 1},
      {"cuda_qcsource_gen4_iter1", 4, 1, 0, 1, 1, 1, 5, 4, 1},
      {"cuda_qcsource_gen4_iter2_full", 4, 1, 0, 1, 2, 1, 5, 4, 1},
      {"cuda_qcsource_gen4_curr_batch8", 4, 1, 1, 1, 2, 4, 10, 1, 8},
  };

  for (const SrcMode& m : modes) {
    const uint64_t seed = UINT64_C(0xC0DAC500) + static_cast<uint64_t>(m.igen * 100 + m.iqcm * 10 + m.iter + m.batch);
    QcmFixture f = make_rich_fixture(seed);
    f.igen = m.igen;
    f.iqcm = m.iqcm;
    f.icur = m.icur;
    f.isurf = m.isurf;
    f.pt.ix = m.ix;
    f.pt.iy = m.iy;
    f.pt.kcgrd[0] = f.kgrpgl[static_cast<size_t>((m.ix - 1) + f.mxc * (m.iy - 1))];
    f.pt.xp = f.xcg[static_cast<size_t>((m.ix - 1) + f.mxc * (m.iy - 1))];
    f.pt.yp = f.ycg[static_cast<size_t>((m.ix - 1) + f.mxc * (m.iy - 1))];
    f.sync_ref();

    const int32_t nsp = f.mdc * f.msc;
    const size_t nsp_u = static_cast<size_t>(nsp);
    const size_t pt_off = nsp_u * static_cast<size_t>(f.pt.kcgrd[0] - 1);
    const size_t tp_off = nsp_u * static_cast<size_t>(f.iptst - 1);
    Rng rng(seed ^ UINT64_C(0xBEEF));

    std::vector<float> imra0(nsp_u), imda0(nsp_u);
    std::vector<float> dis0_0(nsp_u * ref::kSwanMdisp), dis1_0(nsp_u * ref::kSwanMdisp);
    std::vector<float> gen0_0(nsp_u * ref::kSwanMgenr), gen1_0(nsp_u * ref::kSwanMgenr);
    std::vector<float> red0_0(nsp_u * ref::kSwanMreds), red1_0(nsp_u * ref::kSwanMreds);
    std::vector<float> memq0(nsp_u), memb0(nsp_u);
    for (size_t i = 0; i < nsp_u; ++i) {
      imra0[i] = rng.uniform_f(-0.3f, 0.3f);
      imda0[i] = rng.uniform_f(0.0f, 0.5f);
      memq0[i] = rng.uniform_f(-0.1f, 0.1f);
      memb0[i] = rng.uniform_f(-0.1f, 0.05f);
    }
    for (size_t i = 0; i < dis0_0.size(); ++i) {
      dis0_0[i] = rng.uniform_f(-0.1f, 0.1f);
      dis1_0[i] = rng.uniform_f(-0.1f, 0.1f);
    }
    for (size_t i = 0; i < gen0_0.size(); ++i) {
      gen0_0[i] = rng.uniform_f(-0.1f, 0.1f);
      gen1_0[i] = rng.uniform_f(-0.1f, 0.1f);
    }
    for (size_t i = 0; i < red0_0.size(); ++i) {
      red0_0[i] = rng.uniform_f(-0.1f, 0.1f);
      red1_0[i] = rng.uniform_f(-0.1f, 0.1f);
    }

    // Verbatim SWAN 41.51 reference run
    std::vector<float> imra_r = imra0, imda_r = imda0, dis0_r = dis0_0, dis1_r = dis1_0;
    std::vector<float> gen0_r = gen0_0, gen1_r = gen1_0, red0_r = red0_0, red1_r = red1_0;
    std::vector<float> plq_r(nsp_u * static_cast<size_t>(f.nptst), 0.0f),
        plb_r(nsp_u * static_cast<size_t>(f.nptst), 0.0f);
    std::vector<float> memq_r(nsp_u * static_cast<size_t>(f.mcgrd), 0.0f),
        memb_r(nsp_u * static_cast<size_t>(f.mcgrd), 0.0f);
    std::copy(memq0.begin(), memq0.end(), memq_r.begin() + static_cast<std::ptrdiff_t>(pt_off));
    std::copy(memb0.begin(), memb0.end(), memb_r.begin() + static_cast<std::ptrdiff_t>(pt_off));
    HostWork wr;
    wr.resize(f.work_sizes());
    std::vector<double> ws_ft = f.wsave, ws_fd = f.wsavd;
    const float surf_sc[6] = {f.sin.etot, f.sin.hm, f.sin.qb, f.sin.smebrk, f.sin.kteta, 0.1f};
    qcmref_qcsource(imra_r.data(), imda_r.data(), m.iter, f.ac2.data(), f.dep2.data(), f.ux2.data(), f.uy2.data(),
                    m.swpdir, m.ix, m.iy, f.pt.rdx, f.pt.rdy, f.kwave_full.data(), f.cgo_full.data(), wr.sigft.data(),
                    wr.cgft.data(), wr.uxft.data(), wr.uyft.data(), memq_r.data(), memb_r.data(), plq_r.data(),
                    plb_r.data(), dis0_r.data(), dis1_r.data(), gen0_r.data(), gen1_r.data(), red0_r.data(),
                    red1_r.data(), f.spcsig.data(), f.spcdir.data(), f.idcmin.data(), f.idcmax.data(), f.isstop,
                    surf_sc, wr.cft.data(), wr.rft.data(), wr.sft.data(), wr.wft.data(), ws_ft.data(), wr.cfd.data(),
                    wr.wfd.data(), ws_fd.data());
    std::vector<float> disbk1_r(static_cast<size_t>(f.mcgrd), 0.0f);
    qcmref_get_disbk1(disbk1_r.data());
    const float ref_disbk1 = disbk1_r[static_cast<size_t>(f.pt.kcgrd[0] - 1)];

    DevFixture df;
    df.upload(f);

    const int32_t B = m.batch;
    const std::vector<int> mode_ctas = (B > 1) ? std::vector<int>{64} : ctas;
    for (int cta : mode_ctas) {
      // Allocate B independent arena slots (mats + work + memq + memb + disbk1)
      std::vector<DevWork> d_wks(static_cast<size_t>(B));
      std::vector<qcm::QcmWork> h_wk_views(static_cast<size_t>(B));
      HostWork h_zero;
      h_zero.resize(f.work_sizes());
      for (int32_t b = 0; b < B; ++b) {
        d_wks[static_cast<size_t>(b)].upload(h_zero);
        h_wk_views[static_cast<size_t>(b)] = d_wks[static_cast<size_t>(b)].view();
      }
      DevBuf<qcm::QcmWork> d_wk_arr;
      d_wk_arr.upload(h_wk_views);

      auto rep = [&](const std::vector<float>& v) {
        std::vector<float> out(v.size() * static_cast<size_t>(B));
        for (int32_t b = 0; b < B; ++b)
          std::copy(v.begin(), v.end(), out.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(b) * v.size()));
        return out;
      };
      DevBuf<float> d_imra, d_imda, d_dis0, d_dis1, d_gen0, d_gen1, d_red0, d_red1, d_plq, d_plb, d_memq, d_memb,
          d_disbk1;
      DevBuf<int32_t> d_status;
      d_imra.upload(rep(imra0));
      d_imda.upload(rep(imda0));
      d_dis0.upload(rep(dis0_0));
      d_dis1.upload(rep(dis1_0));
      d_gen0.upload(rep(gen0_0));
      d_gen1.upload(rep(gen1_0));
      d_red0.upload(rep(red0_0));
      d_red1.upload(rep(red1_0));
      d_plq.upload(std::vector<float>(nsp_u * static_cast<size_t>(B), 0.0f));
      d_plb.upload(std::vector<float>(nsp_u * static_cast<size_t>(B), 0.0f));
      d_memq.upload(rep(memq0));
      d_memb.upload(rep(memb0));
      d_disbk1.upload(std::vector<float>(static_cast<size_t>(B), f.disbk1[static_cast<size_t>(f.pt.kcgrd[0] - 1)]));
      d_status.upload(std::vector<int32_t>(static_cast<size_t>(B), -1));

      std::vector<qcm::QcmMats> h_mats(static_cast<size_t>(B));
      for (int32_t b = 0; b < B; ++b) {
        const size_t bo = static_cast<size_t>(b);
        qcm::QcmMats& mt = h_mats[bo];
        mt.imatra = d_imra.ptr + bo * nsp_u;
        mt.imatda = d_imda.ptr + bo * nsp_u;
        mt.dissc0 = d_dis0.ptr + bo * dis0_0.size();
        mt.dissc1 = d_dis1.ptr + bo * dis1_0.size();
        mt.mdisp = ref::kSwanMdisp;
        mt.genc0 = d_gen0.ptr + bo * gen0_0.size();
        mt.genc1 = d_gen1.ptr + bo * gen1_0.size();
        mt.mgenr = ref::kSwanMgenr;
        mt.redc0 = d_red0.ptr + bo * red0_0.size();
        mt.redc1 = d_red1.ptr + bo * red1_0.size();
        mt.mreds = ref::kSwanMreds;
        mt.plqcs = d_plq.ptr + bo * nsp_u;
        mt.plwbrk = d_plb.ptr + bo * nsp_u;
      }
      DevBuf<qcm::QcmMats> d_mats;
      d_mats.upload(h_mats);

      k_qcsource_batch<<<static_cast<unsigned>(B), static_cast<unsigned>(cta)>>>(
          df.args.ptr, m.iter, m.swpdir, d_mats.ptr, d_wk_arr.ptr, d_memq.ptr, d_memb.ptr, d_disbk1.ptr, d_status.ptr,
          nsp);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<float> g_imra(d_imra.count), g_imda(d_imda.count), g_dis0(d_dis0.count), g_dis1(d_dis1.count);
      std::vector<float> g_red0(d_red0.count), g_plq(d_plq.count), g_plb(d_plb.count), g_memq(d_memq.count),
          g_memb(d_memb.count), g_disbk1(static_cast<size_t>(B));
      std::vector<int32_t> g_st(static_cast<size_t>(B));
      d_imra.download(g_imra);
      d_imda.download(g_imda);
      d_dis0.download(g_dis0);
      d_dis1.download(g_dis1);
      d_red0.download(g_red0);
      d_plq.download(g_plq);
      d_plb.download(g_plb);
      d_memq.download(g_memq);
      d_memb.download(g_memb);
      d_disbk1.download(g_disbk1);
      d_status.download(g_st);

      uint64_t total_diffs = 0;
      bool st_ok = true;
      for (int32_t b = 0; b < B; ++b) {
        const size_t bo = static_cast<size_t>(b);
        if (g_st[bo] != qcm::kQcmOk) st_ok = false;
        total_diffs += diff_f32(g_imra.data() + bo * nsp_u, imra_r.data(), nsp).count;
        total_diffs += diff_f32(g_imda.data() + bo * nsp_u, imda_r.data(), nsp).count;
        total_diffs += diff_f32(g_dis0.data() + bo * dis0_r.size(), dis0_r.data(), static_cast<int64_t>(dis0_r.size())).count;
        total_diffs += diff_f32(g_dis1.data() + bo * dis1_r.size(), dis1_r.data(), static_cast<int64_t>(dis1_r.size())).count;
        total_diffs += diff_f32(g_red0.data() + bo * red0_r.size(), red0_r.data(), static_cast<int64_t>(red0_r.size())).count;
        total_diffs += diff_f32(g_plq.data() + bo * nsp_u, plq_r.data() + tp_off, nsp).count;
        total_diffs += diff_f32(g_plb.data() + bo * nsp_u, plb_r.data() + tp_off, nsp).count;
        total_diffs += diff_f32(g_memq.data() + bo * nsp_u, memq_r.data() + pt_off, nsp).count;
        total_diffs += diff_f32(g_memb.data() + bo * nsp_u, memb_r.data() + pt_off, nsp).count;
        if (f2u(g_disbk1[bo]) != f2u(ref_disbk1)) ++total_diffs;
      }
      const std::string tag = m.name + "_cta" + std::to_string(cta);
      S.check(tag, st_ok && total_diffs == 0,
              "batch=" + std::to_string(B) + " diffs=" + std::to_string(total_diffs));
    }
  }

  // 3. Pass-1 A1 regression test on GPU: exact critic repro (wet point, ncoz=2, 2x2 depth [-999,5,5,5],
  //    EXCFLD=-999, VARWLV=1, IGTYPE(7)=2). Verifies uniform CTA refusal on lane 0 (leader) AND all lanes
  //    plus zero output writes in swqcdft, qcsource, and swqcuft.
  {
    QcmFixture fa = make_rich_fixture(0xC0DAA101ULL);
    fa.ncoz = 2;
    fa.xpsc = {0.0f, 25.0f};
    fa.rebuild_fft_plans();
    fa.pt.xp = 0.0f;
    fa.pt.yp = 0.0f;
    fa.dep2[static_cast<size_t>(fa.pt.kcgrd[0] - 1)] = 5.0f;
    fa.g_depth.igtype = 1;
    fa.g_depth.mxg = 2;
    fa.g_depth.myg = 2;
    fa.g_depth.xpg = 0.0f;
    fa.g_depth.ypg = 0.0f;
    fa.g_depth.cospg = 1.0f;
    fa.g_depth.sinpg = 0.0f;
    fa.g_depth.dxg = 25.0f;
    fa.g_depth.dyg = 25.0f;
    fa.g_depth.excfld = -999.0f;
    fa.g_depth.arr = {-999.0f, 5.0f, 5.0f, 5.0f};
    fa.varwlv = 1;
    fa.g_wlev.igtype = 2;

    DevFixture dfa;
    dfa.upload(fa);

    for (int cta : ctas) {
      HostWork hw;
      hw.resize(fa.work_sizes());
      std::fill(hw.sigft.begin(), hw.sigft.end(), 7.25f);
      std::fill(hw.cgft.begin(), hw.cgft.end(), -8.5f);
      const std::vector<float> sig_exp = hw.sigft, cg_exp = hw.cgft;
      DevWork dw;
      dw.upload(hw);
      DevBuf<int32_t> d_st, d_lst;
      d_st.upload(std::vector<int32_t>{-1});
      d_lst.upload(std::vector<int32_t>(static_cast<size_t>(cta), -1));

      k_swqcdft<<<1, static_cast<unsigned>(cta)>>>(dfa.args.ptr, dw.view(), d_st.ptr);
      CUDA_CHECK(cudaGetLastError());
      k_swqcdft_per_lane<<<1, static_cast<unsigned>(cta)>>>(dfa.args.ptr, dw.view(), d_lst.ptr);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<int32_t> h_st(1u), h_lst(static_cast<size_t>(cta));
      std::vector<float> g_sig(hw.sigft.size()), g_cg(hw.cgft.size());
      d_st.download(h_st);
      d_lst.download(h_lst);
      dw.sigft.download(g_sig);
      dw.cgft.download(g_cg);

      bool all_lanes_ok = (h_st[0] == qcm::kQcmUnsupportedIgtype);
      for (int32_t v : h_lst) {
        if (v != qcm::kQcmUnsupportedIgtype) all_lanes_ok = false;
      }
      const bool nowrite = (diff_f32(g_sig.data(), sig_exp.data(), static_cast<int64_t>(sig_exp.size())).count == 0) &&
                           (diff_f32(g_cg.data(), cg_exp.data(), static_cast<int64_t>(cg_exp.size())).count == 0);
      S.check("cuda_swqcdft_a1_mixed_exc_igtype_cta" + std::to_string(cta), all_lanes_ok && nowrite,
              "leader_st=" + std::to_string(h_st[0]) + " nowrite=" + (nowrite ? "1" : "0"));
    }

    // Same mixed excluded/wet A1 case through full k_qcsource_batch (GEN4 iter=2, IQCM=1, ISURF=1)
    {
      const int32_t nsp = fa.mdc * fa.msc;
      const size_t nsp_u = static_cast<size_t>(nsp);
      HostWork hw;
      hw.resize(fa.work_sizes());
      DevWork dw;
      dw.upload(hw);
      DevBuf<qcm::QcmWork> d_wk_arr;
      d_wk_arr.upload(std::vector<qcm::QcmWork>{dw.view()});

      const std::vector<float> s_imra(nsp_u, 3.25f), s_imda(nsp_u, 4.5f), s_mq(nsp_u, -1.5f), s_mb(nsp_u, -2.5f);
      DevBuf<float> d_imra, d_imda, d_dis0, d_dis1, d_gen0, d_gen1, d_red0, d_red1, d_plq, d_plb, d_mq, d_mb, d_db1;
      DevBuf<int32_t> d_st;
      d_imra.upload(s_imra);
      d_imda.upload(s_imda);
      d_dis0.upload(std::vector<float>(nsp_u * ref::kSwanMdisp, 0.5f));
      d_dis1.upload(std::vector<float>(nsp_u * ref::kSwanMdisp, 0.5f));
      d_gen0.upload(std::vector<float>(nsp_u * ref::kSwanMgenr, 0.5f));
      d_gen1.upload(std::vector<float>(nsp_u * ref::kSwanMgenr, 0.5f));
      d_red0.upload(std::vector<float>(nsp_u * ref::kSwanMreds, 0.5f));
      d_red1.upload(std::vector<float>(nsp_u * ref::kSwanMreds, 0.5f));
      d_plq.upload(std::vector<float>(nsp_u, 0.5f));
      d_plb.upload(std::vector<float>(nsp_u, 0.5f));
      d_mq.upload(s_mq);
      d_mb.upload(s_mb);
      d_db1.upload(std::vector<float>{9.75f});
      d_st.upload(std::vector<int32_t>{-1});

      qcm::QcmMats mt;
      mt.imatra = d_imra.ptr;
      mt.imatda = d_imda.ptr;
      mt.dissc0 = d_dis0.ptr;
      mt.dissc1 = d_dis1.ptr;
      mt.mdisp = ref::kSwanMdisp;
      mt.genc0 = d_gen0.ptr;
      mt.genc1 = d_gen1.ptr;
      mt.mgenr = ref::kSwanMgenr;
      mt.redc0 = d_red0.ptr;
      mt.redc1 = d_red1.ptr;
      mt.mreds = ref::kSwanMreds;
      mt.plqcs = d_plq.ptr;
      mt.plwbrk = d_plb.ptr;
      DevBuf<qcm::QcmMats> d_mats;
      d_mats.upload(std::vector<qcm::QcmMats>{mt});

      k_qcsource_batch<<<1, 64>>>(dfa.args.ptr, 2, 1, d_mats.ptr, d_wk_arr.ptr, d_mq.ptr, d_mb.ptr, d_db1.ptr,
                                  d_st.ptr, nsp);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<int32_t> h_st(1u);
      std::vector<float> g_imra(nsp_u), g_imda(nsp_u), g_mq(nsp_u), g_mb(nsp_u), g_db1(1u);
      d_st.download(h_st);
      d_imra.download(g_imra);
      d_imda.download(g_imda);
      d_mq.download(g_mq);
      d_mb.download(g_mb);
      d_db1.download(g_db1);
      const bool nowrite = (diff_f32(g_imra.data(), s_imra.data(), nsp).count == 0) &&
                           (diff_f32(g_imda.data(), s_imda.data(), nsp).count == 0) &&
                           (diff_f32(g_mq.data(), s_mq.data(), nsp).count == 0) &&
                           (diff_f32(g_mb.data(), s_mb.data(), nsp).count == 0) &&
                           (f2u(g_db1[0]) == f2u(9.75f));
      S.check("cuda_qcsource_a1_mixed_exc_igtype_nowrite",
              h_st[0] == qcm::kQcmUnsupportedIgtype && nowrite,
              "leader_st=" + std::to_string(h_st[0]) + " nowrite=" + (nowrite ? "1" : "0"));
    }

    // swqcuft unsupported IGTYPE(2)=2 on GPU -> leader publishes kQcmUnsupportedIgtype, zero output writes
    {
      fa.g_wlev.igtype = 1;
      fa.g_ux.igtype = 2;
      DevFixture dfa_u;
      dfa_u.upload(fa);
      HostWork hw;
      hw.resize(fa.work_sizes());
      std::fill(hw.uxft.begin(), hw.uxft.end(), 6.25f);
      std::fill(hw.uyft.begin(), hw.uyft.end(), -6.75f);
      const std::vector<float> ux_exp = hw.uxft, uy_exp = hw.uyft;
      DevWork dw;
      dw.upload(hw);
      DevBuf<int32_t> d_st;
      d_st.upload(std::vector<int32_t>{-1});
      k_swqcuft<<<1, 64>>>(dfa_u.args.ptr, dw.view(), d_st.ptr);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<int32_t> h_st(1u);
      std::vector<float> g_ux(hw.uxft.size()), g_uy(hw.uyft.size());
      d_st.download(h_st);
      dw.uxft.download(g_ux);
      dw.uyft.download(g_uy);
      const bool nowrite = (diff_f32(g_ux.data(), ux_exp.data(), static_cast<int64_t>(ux_exp.size())).count == 0) &&
                           (diff_f32(g_uy.data(), uy_exp.data(), static_cast<int64_t>(uy_exp.size())).count == 0);
      S.check("cuda_swqcuft_a1_igtype2_nowrite", h_st[0] == qcm::kQcmUnsupportedIgtype && nowrite,
              "leader_st=" + std::to_string(h_st[0]) + " nowrite=" + (nowrite ? "1" : "0"));
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string json_path;
  bool quick = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    else if (std::strcmp(argv[i], "--quick") == 0) quick = true;
  }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("test_qcm_cuda: device=%s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount);

  qcmref_init();

  const std::vector<int> ctas = quick ? std::vector<int>{64} : std::vector<int>{32, 64, 128};
  Suite S;
  test_cuda_math(S);
  test_cuda_fft(S, ctas);
  test_cuda_tukey_and_svalqi(S, ctas);
  test_cuda_qcm_routines(S, ctas);

  const bool pass = (S.failed == 0);
  std::printf("test_qcm_cuda: %d/%d PASS (%d FAIL) -> %s\n", S.passed, S.passed + S.failed, S.failed,
              pass ? "PASS" : "FAIL");

  if (!json_path.empty()) {
    std::ofstream jf(json_path);
    jf << "{\n"
       << "  \"device\": \"" << prop.name << "\",\n"
       << "  \"arch\": \"sm_" << prop.major << prop.minor << "\",\n"
       << "  \"passed\": " << S.passed << ",\n"
       << "  \"failed\": " << S.failed << ",\n"
       << "  \"total\": " << (S.passed + S.failed) << ",\n"
       << "  \"verdict\": \"" << (pass ? "PASS" : "FAIL") << "\"\n"
       << "}\n";
  }

  return pass ? 0 : 1;
}
