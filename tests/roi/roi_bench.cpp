// roi_bench.cpp -- latency of the swanout1-exact ROI extractor on the Tenerife m2-inverse profiles (lane m2-roi-extract).
//
//   roi_bench <out.json> [--reps N]
//
// Profiles (docs/CANAIRY_WAVES_HANDOFF.md §5): FIX-WD-5 80x64 N_roi 256, TNF-MART-5 204x223 N_roi 2048,
// TNF-MEDA-10 351x350 N_roi 8192; MDC 36, MSC 31 (CIRCLE 36 0.04 0.5 30), NAUTICAL, 9 canonical scalars + PDIR,
// wet mask + witness on, sparse spectra 8/16/32.  State: every ROI node wet, random positive spectra (worst case:
// every task reads its full spectrum).  Layouts:
//   full     every grid node resident (the real AC2 of a case: MCGRD = nodes + 1)
//   compact  only the ROI nodes resident (MCGRD = N_roi + 1, other nodes exception points): identical bytes read
//            per task; used where B full cases do not fit the card (label in the JSON)
// Timing: cudaEvent around swg_roi_extract (stream-ordered, nothing else on the stream) and around extract +
// swg_roi_download (compact result on the host); warm-up 3, median / min of N reps.  Q = minimal bytes the kernel
// must move (spectra + columns read, outputs written); achieved GB/s = Q / median.  /proc/self/io deltas over the
// timed loops prove zero file I/O: syscr / syscw over the loops equal the self-baseline of two back-to-back snapshots
// (reading /proc/self/io is itself 2 read syscalls), wchar / read_bytes / write_bytes are 0.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "roi/roi_capi.h"

namespace {

[[noreturn]] void die(const std::string& m) {
  std::fprintf(stderr, "[roi_bench] FAIL %s\n", m.c_str());
  std::exit(2);
}
void ck(cudaError_t e, const char* w) {
  if (e != cudaSuccess) die(std::string(w) + ": " + cudaGetErrorString(e));
}
void ckr(int32_t s, const char* w, const SwgRoiPlan* p) {
  if (s != SWG_ROI_OK) die(std::string(w) + ": " + swg_roi_status_str(s) + " " + swg_roi_last_error(p));
}

struct Io {
  long long rchar = 0, wchar = 0, syscr = 0, syscw = 0, read_bytes = 0, write_bytes = 0;
};
Io read_io() {
  Io io;
  std::ifstream f("/proc/self/io");
  std::string k;
  long long v;
  while (f >> k >> v) {
    if (k == "rchar:") io.rchar = v;
    else if (k == "wchar:") io.wchar = v;
    else if (k == "syscr:") io.syscr = v;
    else if (k == "syscw:") io.syscw = v;
    else if (k == "read_bytes:") io.read_bytes = v;
    else if (k == "write_bytes:") io.write_bytes = v;
  }
  return io;
}

struct Prof {
  const char* name;
  int nx, ny, nroi, nsparse;
};
const Prof kProf[] = {{"FIX-WD-5", 80, 64, 256, 8}, {"TNF-MART-5", 204, 223, 2048, 16}, {"TNF-MEDA-10", 351, 350, 8192, 32}};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) die("usage: roi_bench <out.json> [--reps N]");
  int reps = 50;
  for (int i = 2; i < argc; ++i) {
    if (std::string(argv[i]) == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    else die("unknown option");
  }
  if (!swg_roi_have_cuda()) die("no CUDA device");
  cudaDeviceProp prop{};
  ck(cudaGetDeviceProperties(&prop, 0), "props");
  const int mdc = 36, msc = 31;
  const size_t nspec = static_cast<size_t>(mdc * msc);
  std::vector<float> sig(msc), sdir(static_cast<size_t>(mdc) * 6);
  for (int i = 0; i < msc; ++i) sig[static_cast<size_t>(i)] = static_cast<float>(2 * M_PI * 0.04 * std::pow(0.5 / 0.04, i / 30.0));
  for (int i = 0; i < mdc; ++i) {
    const double th = 2 * M_PI * (i + 0.5) / mdc;
    sdir[static_cast<size_t>(i)] = static_cast<float>(th);
    sdir[static_cast<size_t>(mdc + i)] = static_cast<float>(std::cos(th));
    sdir[static_cast<size_t>(2 * mdc + i)] = static_cast<float>(std::sin(th));
  }
  SwgRoiSwanParams prm;
  swg_roi_default_params(&prm);
  prm.ddir = static_cast<float>(2 * M_PI / mdc);
  prm.frintf = std::log(0.5f / 0.04f) / 30.0f;
  prm.frinth = std::sqrt(std::exp(prm.frintf));
  prm.pwtail1 = 4.0f;
  prm.pi = 3.14159274f;
  prm.depmin = 0.05f;
  prm.rho = 1025.0f;
  prm.grav = 9.81f;
  prm.bnaut = 1;
  std::vector<int32_t> qty = {SWG_ROI_HS, SWG_ROI_TM01, SWG_ROI_RTP, SWG_ROI_TPS, SWG_ROI_DIR,
                              SWG_ROI_DSPR, SWG_ROI_QB, SWG_ROI_DISSURF, SWG_ROI_UBOT, SWG_ROI_PDIR};
  cudaStream_t stream;
  ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  cudaEvent_t e0, e1;
  ck(cudaEventCreate(&e0), "ev");
  ck(cudaEventCreate(&e1), "ev");

  std::ostringstream js;
  js << "{\n \"format\": \"swg-roi-bench-1\",\n \"build_id\": \"" << SWG_BUILD_ID << "\",\n \"device\": \"" << prop.name
     << "\",\n \"sm\": " << prop.major * 10 + prop.minor << ",\n \"reps\": " << reps << ",\n \"runs\": [";
  bool first = true;
  uint32_t seed = 1;
  auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return static_cast<float>((seed >> 8) & 0xffffff) * (1.0f / 16777216.0f);
  };
  for (const auto& pf : kProf) {
    for (int B : {1, 64})
    for (int lay : {SWG_ROI_LAYOUT_DIR_FAST, SWG_ROI_LAYOUT_FREQ_FAST}) {
      const int nnode = pf.nx * pf.ny;
      size_t free_b = 0, tot_b = 0;
      ck(cudaMemGetInfo(&free_b, &tot_b), "meminfo");
      const size_t full_case = (static_cast<size_t>(nnode) + 1) * (nspec + 4) * 4;
      const bool full = static_cast<size_t>(B) * full_case < free_b * 3 / 4;
      const int mcgrd = full ? nnode + 1 : pf.nroi + 1;
      // ROI nodes: deterministic spread over the grid
      std::vector<int32_t> roi(static_cast<size_t>(pf.nroi));
      for (int i = 0; i < pf.nroi; ++i) roi[static_cast<size_t>(i)] = static_cast<int32_t>((static_cast<long long>(i) * 7919) % nnode);
      std::sort(roi.begin(), roi.end());
      roi.erase(std::unique(roi.begin(), roi.end()), roi.end());
      const int nroi = static_cast<int>(roi.size());
      std::vector<int32_t> kg(static_cast<size_t>(nnode), 1);
      if (full) {
        for (int n = 0; n < nnode; ++n) kg[static_cast<size_t>(n)] = n + 2;
      } else {
        for (int i = 0; i < nroi; ++i) kg[static_cast<size_t>(roi[static_cast<size_t>(i)])] = i + 2;
      }
      std::vector<int32_t> sparse;
      for (int i = 0; i < pf.nsparse; ++i) sparse.push_back(i * (nroi / pf.nsparse));
      SwgRoiGrid g{SWG_ROI_ABI_VERSION, pf.nx, pf.ny, mcgrd, mdc, msc, kg.data(), sig.data(), sdir.data()};
      SwgRoiSelection sel{SWG_ROI_ABI_VERSION, B, nroi, roi.data(), static_cast<int32_t>(qty.size()), qty.data(),
                          static_cast<int32_t>(sparse.size()), sparse.data(), SWG_ROI_LAYOUT_DIR_FAST, 1, 1};
      SwgRoiPlan* plan = nullptr;
      ckr(swg_roi_plan_create(SWG_ROI_BACKEND_CUDA, &g, &prm, &sel, &plan), "plan", nullptr);
      // state: one host case replicated (positive random spectra, all wet)
      const size_t sstride = static_cast<size_t>(mcgrd) * nspec;
      std::vector<float> h_case(sstride), h_cols(static_cast<size_t>(mcgrd) * 4);
      for (auto& v : h_case) v = rnd() * 1e-2f;
      for (int k = 0; k < mcgrd; ++k) {
        h_cols[static_cast<size_t>(k)] = 5.0f + 10.0f * rnd();                       // DEP2 wet
        h_cols[static_cast<size_t>(mcgrd + k)] = rnd();                              // QB
        h_cols[static_cast<size_t>(2 * mcgrd + k)] = rnd() * 1e-3f;                  // DSXS
        h_cols[static_cast<size_t>(3 * mcgrd + k)] = rnd();                          // UBOT
      }
      float *d_ac2 = nullptr, *d_cols = nullptr;
      ck(cudaMalloc(&d_ac2, sstride * 4 * static_cast<size_t>(B)), "malloc ac2");
      ck(cudaMalloc(&d_cols, h_cols.size() * 4 * static_cast<size_t>(B)), "malloc cols");
      for (int s = 0; s < B; ++s) {
        ck(cudaMemcpy(d_ac2 + static_cast<size_t>(s) * sstride, h_case.data(), sstride * 4, cudaMemcpyHostToDevice), "h2d");
        for (int j = 0; j < 4; ++j)
          ck(cudaMemcpy(d_cols + (static_cast<size_t>(j) * static_cast<size_t>(B) + static_cast<size_t>(s)) * static_cast<size_t>(mcgrd),
                        h_cols.data() + static_cast<size_t>(j) * static_cast<size_t>(mcgrd), static_cast<size_t>(mcgrd) * 4,
                        cudaMemcpyHostToDevice), "h2d cols");
      }
      const size_t cs = static_cast<size_t>(B) * static_cast<size_t>(mcgrd);
      SwgRoiState st{SWG_ROI_ABI_VERSION, d_ac2, static_cast<int64_t>(sstride), static_cast<int64_t>(nspec),
                     lay, d_cols, d_cols + cs, d_cols + 2 * cs, d_cols + 3 * cs, mcgrd};
      std::vector<int32_t> act(static_cast<size_t>(B));
      for (int s = 0; s < B; ++s) act[static_cast<size_t>(s)] = s;
      SwgRoiOutputs dev{};
      ckr(swg_roi_plan_outputs(plan, &dev), "outputs", plan);
      SwgRoiSizes sz{};
      ckr(swg_roi_plan_sizes(plan, B, &sz), "sizes", plan);
      std::vector<float> hv(static_cast<size_t>(B) * static_cast<size_t>(nroi) * qty.size());
      std::vector<uint8_t> hm(static_cast<size_t>(B) * static_cast<size_t>(nroi));
      std::vector<SwgRoiPeakWitness> hw(static_cast<size_t>(B) * static_cast<size_t>(nroi));
      std::vector<float> hs(static_cast<size_t>(B) * sparse.size() * nspec);
      SwgRoiOutputs host{hv.data(), hm.data(), hw.data(), hs.data()};
      for (int w = 0; w < 3; ++w) {
        ckr(swg_roi_extract(plan, &st, act.data(), B, &dev, stream), "extract", plan);
        ckr(swg_roi_download(plan, nullptr, B, &host, stream), "download", plan);
      }
      // self-baseline: what two back-to-back snapshots of /proc/self/io cost (the snapshot reads itself)
      const Io base0 = read_io();
      const Io base1 = read_io();
      const Io io0 = read_io();
      std::vector<double> t_ext, t_e2e;
      for (int r = 0; r < reps; ++r) {
        ck(cudaEventRecord(e0, stream), "rec");
        ckr(swg_roi_extract(plan, &st, act.data(), B, &dev, stream), "extract", plan);
        ck(cudaEventRecord(e1, stream), "rec");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        t_ext.push_back(ms);
      }
      for (int r = 0; r < reps; ++r) {
        ck(cudaEventRecord(e0, stream), "rec");
        ckr(swg_roi_extract(plan, &st, act.data(), B, &dev, stream), "extract", plan);
        ckr(swg_roi_download(plan, nullptr, B, &host, stream), "download", plan);
        ck(cudaEventRecord(e1, stream), "rec");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        t_e2e.push_back(ms);
      }
      const Io io1 = read_io();
      uint64_t wet = 0;
      for (uint8_t m : hm) wet += m;
      const double q = static_cast<double>(sz.state_bytes_read) + static_cast<double>(sz.values_bytes + sz.wet_mask_bytes +
                                                                                       sz.witness_bytes + sz.ac2_sparse_bytes);
      const double med = median(t_ext);
      const double min_ext = *std::min_element(t_ext.begin(), t_ext.end());
      const double med2 = median(t_e2e);
      char buf[1536];
      std::snprintf(buf, sizeof buf,
                    "%s\n  {\"profile\": \"%s\", \"B\": %d, \"ac2_layout\": \"%s\", \"layout\": \"%s\", \"n_roi\": %d, \"mcgrd\": %d, \"tasks\": %d, "
                    "\"wet\": %llu, \"extract_ms_median\": %.4f, \"extract_ms_min\": %.4f, \"extract_plus_download_ms_median\": %.4f, "
                    "\"q_bytes\": %.0f, \"state_bytes_read\": %lld, \"result_bytes\": %lld, \"achieved_GBps\": %.1f, "
                    "\"io_delta\": {\"rchar\": %lld, \"wchar\": %lld, \"syscr\": %lld, \"syscw\": %lld, \"read_bytes\": %lld, \"write_bytes\": %lld}, "
                    "\"io_self_baseline\": {\"rchar\": %lld, \"syscr\": %lld, \"syscw\": %lld}}",
                    first ? "" : ",", pf.name, B, lay ? "freq_fast" : "dir_fast", full ? "full" : "compact", nroi, mcgrd, B * nroi,
                    static_cast<unsigned long long>(wet), med, min_ext, med2, q, static_cast<long long>(sz.state_bytes_read),
                    static_cast<long long>(sz.values_bytes + sz.wet_mask_bytes + sz.witness_bytes + sz.ac2_sparse_bytes),
                    q / (med * 1e-3) / 1e9, io1.rchar - io0.rchar, io1.wchar - io0.wchar, io1.syscr - io0.syscr,
                    io1.syscw - io0.syscw, io1.read_bytes - io0.read_bytes, io1.write_bytes - io0.write_bytes,
                    base1.rchar - base0.rchar, base1.syscr - base0.syscr, base1.syscw - base0.syscw);
      js << buf;
      first = false;
      std::printf("[roi_bench] %-12s B=%-3d %-9s %-7s N_roi %5d  extract %.4f ms (min %.4f)  +download %.4f ms  Q %.1f MB  %.1f GB/s  io r/w %lld/%lld B\n",
                  pf.name, B, lay ? "freq_fast" : "dir_fast", full ? "full" : "compact", nroi, med, min_ext, med2, q / 1e6, q / (med * 1e-3) / 1e9,
                  io1.read_bytes - io0.read_bytes, io1.write_bytes - io0.write_bytes);
      swg_roi_plan_destroy(plan);
      cudaFree(d_ac2);
      cudaFree(d_cols);
    }
  }
  js << "\n ]\n}\n";
  std::ofstream(argv[1]) << js.str();
  return 0;
}
