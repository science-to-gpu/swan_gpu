// Oracle/unit driver of the full-physics inverse batch (lane m2-inverse-fullphys; scripts/gate_m2_inverse_fullphys.sh).
// Reads a plan (one command per line) and prints one JSON object per command on stdout (strict JSON, finite only).
//
//   create <capsule> <backend> <executor>[:<mapping>] <capacity> <ngroups> <wlev> <mutant> [slot_group,csv]
//                                              (mapping cta|warp|hybrid; omitted = the engine default fp_default_mapping)
//   update <g> <capsule|none> <wlev> [dev]    BOTLEV of that capsule (none = keep the group's current BOTLEV);
//                                              dev = passed as a CUDA device pointer (staged D2H by the engine)
//   friction <g> <capsule> [dev] [swap]       FRCOEF (COMPDA(:,JFRC2)) of that VARFR capsule into group g
//                                              (FullPhysEngine::update_friction, lane m3-varcf-b2); dev = passed as a CUDA
//                                              device pointer; swap = the two extreme nonzero values exchanged (sand <-> reef)
//   frcrollback <g> <nan|inf|shape|range|null|devhost>
//                                              failing update_friction: refused, every group and slot CRC unchanged
//   rollback <g> <nan|inf|shape|range|dry|devhost> [dev]
//                                              failing update: every group CRC and slot CRC must be unchanged
//                                              (devhost = a host pointer flagged as device memory)
//   boundary <slot> <capsule|none>             custom boundary rows of that capsule's deck through SwgNestBndDesc
//                                              (the capsule's own boundary points and coordinates); none = base rows
//   bndprobe <slot> <shape|nan|neg|xy|mdcbig|mscbig|slotrange|slotneg|nullarr>
//                                              failing set_boundary: refused, every group and slot CRC unchanged
//                                              (mdcbig / mscbig: descriptor MDC / MSC larger than the deck's, arrays sized
//                                              for the oversized extents: refused before the validator reads the deck's axes)
//   oomsweep <g> <capsule|none> <wlev> [dev]  update_bathymetry with the k-th heap allocation failing (std::bad_alloc from a
//                                              test-only operator new), k = 1..16 then x1.5 until the update succeeds: every
//                                              failing attempt must be a clean refusal (no exception escapes) with every
//                                              group and slot CRC unchanged; k = 1 is the BOTLEV staging (host copy / nullptr
//                                              reuse copy / device D2H staging), k = 2 the new group
//   roi <slot> <path> <bnaut> <inrhog>          all 12 SwgRoiQty per node [MXC*MYC][12] f32 + <path>.wet u8 (engine
//                                              backend's extractor: cpu on the host snapshot, cuda on a device copy)
//   init <slot> <cold|warm|reset> [src]
//   solve <s0,s1,...>
//   dump <slot> <path>                         AC2 [MCGRD][MDC*MSC] little-endian f32 (compressed point order)
//   fresh <g> <capsule>                        tables of group g vs a fresh build from that capsule
//   crc                                         every group and slot CRC
//   budget <n>                                  executor budget of n slots
//   budgetcap <GiB>                             exact capacity of the budget function (FullPhysEngine::max_cases)
//   solvet <s0,s1,...> <vram_cap_bytes|budget:n>  budget-driven tiled solve (FullPhysEngine::solve_tiled; 0 = no cap;
//                                              budget:n = the largest exact budget of n cases over the engine's groups)
//   sha <slot> <bnaut>                          SHA-256 of the slot's AC2 and of its ROI (all 12 fields per node) + wet mask
//   bndscale <slot> <factor>                    custom boundary rows = the base deck's rows x factor (distinct cases)
//   shatest                                     FIPS 180-4 vectors of the test SHA-256 (tests/batch/sha256.h)
//   release <capsule>                           RELEASE coastal engine (libswg_batch objects) must refuse the deck
//   meminfo                                     device free / total VRAM now (cudaMemGetInfo via swg_roi_device_budget;
//                                              ok false in a build without CUDA)          (lane m2-cp2-p4-wire, CP2 P4)
//   vramwatch start <period_us> | stop          a sampler thread polls free VRAM every period until stop; stop reports the
//                                              minimum free seen (device-wide peak used = total - min_free) and the sample
//                                              count; host-side query only (no device code, no allocation, no sync)
//   clock                                       steady-clock seconds since the tool started (brackets timed plan steps)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <new>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "batch/batch_engine.h"
#include "batch/batch_fullphys.h"
#include "capsule/capsule.h"
#include "capsule/crc32.h"
#include "point/tcase.h"
#include "roi/roi_capi.h"
#include "sha256.h"

#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#endif

using swg::batch::FullPhysEngine;

// ---- SHA-256 of the large digests (sha / dump: one AC2 per slot, 203 MB on TNF-MART-5): the x86 SHA extensions when the
// CPU has them (lane m2-inverse-fast: the portable tests/batch/sha256.h took 0.60 s per MART slot, ~60 s of the P4 wall),
// else the portable implementation. Same FIPS 180-4 function: shatest checks both on the FIPS vectors and on every length
// 0..300 plus a 1,000,003-byte buffer; the P4 serial-anchor parity checks the digests end to end.
namespace {
#if defined(__x86_64__)
bool cpu_has_shani() {
  unsigned a = 0, b = 0, c = 0, d = 0;
  if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
  const bool sse41 = (c & (1u << 19)) != 0, ssse3 = (c & (1u << 9)) != 0;
  if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return false;
  return sse41 && ssse3 && (b & (1u << 29)) != 0;
}
alignas(16) const uint32_t kShaK[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
    0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
    0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
    0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
    0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
// FIPS 180-4 compression of nblocks 64-byte blocks with SHA-NI (state in the H0..H7 order)
__attribute__((target("sha,sse4.1,ssse3"))) void shani_blocks(uint32_t st[8], const uint8_t* p, size_t nblocks) {
  const __m128i mask = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
  __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&st[0]));
  __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&st[4]));
  tmp = _mm_shuffle_epi32(tmp, 0xB1);         // CDAB
  s1 = _mm_shuffle_epi32(s1, 0x1B);           // EFGH
  __m128i s0 = _mm_alignr_epi8(tmp, s1, 8);   // ABEF
  s1 = _mm_blend_epi16(s1, tmp, 0xF0);        // CDGH
  for (size_t blk = 0; blk < nblocks; ++blk, p += 64) {
    const __m128i abef = s0, cdgh = s1;
    __m128i m[4];
    for (int i = 0; i < 16; ++i) {
      if (i < 4) m[i] = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * i)), mask);
      const __m128i cur = m[i & 3];
      __m128i msg = _mm_add_epi32(cur, _mm_load_si128(reinterpret_cast<const __m128i*>(&kShaK[4 * i])));
      s1 = _mm_sha256rnds2_epu32(s1, s0, msg);
      if (i >= 3 && i <= 14) {
        const __m128i t = _mm_alignr_epi8(cur, m[(i + 3) & 3], 4);
        m[(i + 1) & 3] = _mm_sha256msg2_epu32(_mm_add_epi32(m[(i + 1) & 3], t), cur);
      }
      msg = _mm_shuffle_epi32(msg, 0x0E);
      s0 = _mm_sha256rnds2_epu32(s0, s1, msg);
      if (i >= 1 && i <= 12) m[(i + 3) & 3] = _mm_sha256msg1_epu32(m[(i + 3) & 3], cur);
    }
    s0 = _mm_add_epi32(s0, abef);
    s1 = _mm_add_epi32(s1, cdgh);
  }
  tmp = _mm_shuffle_epi32(s0, 0x1B);          // FEBA
  s1 = _mm_shuffle_epi32(s1, 0xB1);           // DCHG
  s0 = _mm_blend_epi16(tmp, s1, 0xF0);        // DCBA
  s1 = _mm_alignr_epi8(s1, tmp, 8);           // ABEF
  _mm_storeu_si128(reinterpret_cast<__m128i*>(&st[0]), s0);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(&st[4]), s1);
}
std::string shani_hex(const void* data, size_t n) {
  uint32_t st[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  const uint8_t* p = static_cast<const uint8_t*>(data);
  const size_t full = n / 64;
  if (full) shani_blocks(st, p, full);
  uint8_t tail[128] = {};
  const size_t r = n - full * 64;
  if (r) std::memcpy(tail, p + full * 64, r);
  tail[r] = 0x80;
  const size_t tl = r < 56 ? 64 : 128;
  const uint64_t bits = static_cast<uint64_t>(n) * 8u;
  for (int i = 0; i < 8; ++i) tail[tl - 1 - static_cast<size_t>(i)] = static_cast<uint8_t>(bits >> (8 * i));
  shani_blocks(st, tail, tl / 64);
  char out[65];
  for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", st[i]);
  return std::string(out, 64);
}
const bool g_shani = cpu_has_shani();
#else
constexpr bool g_shani = false;
std::string shani_hex(const void* data, size_t n) { return swgtest::sha256_hex(data, n); }
#endif
std::string fast_sha256_hex(const void* p, size_t n) { return g_shani ? shani_hex(p, n) : swgtest::sha256_hex(p, n); }
}  // namespace

// ---- test-only allocation failure injection (oomsweep): replaces the global operator new / delete of THIS executable (the
// release engine objects are linked in unchanged). The countdown is per thread and one-shot: when it reaches 0 that
// allocation throws std::bad_alloc, every later one succeeds. malloc / free underneath (ASan keeps checking them).
namespace {
thread_local long g_oom_countdown = 0;  // 0 = disarmed
void* oom_alloc(std::size_t n) {
  if (g_oom_countdown > 0 && --g_oom_countdown == 0) throw std::bad_alloc();
  void* p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
}  // namespace
void* operator new(std::size_t n) { return oom_alloc(n); }
void* operator new[](std::size_t n) { return oom_alloc(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
  try {
    return oom_alloc(n);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
  try {
    return oom_alloc(n);
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

namespace {
std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += c;
    else if (static_cast<unsigned char>(c) < 0x20) o += ' ';
    else o += c;
  }
  return o + "\"";
}
std::string jf(double v) {
  if (!std::isfinite(v)) return "null";
  char b[40];
  std::snprintf(b, sizeof b, "%.9g", v);
  return b;
}
std::vector<int32_t> csv(const std::string& s) {
  std::vector<int32_t> v;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ',')) v.push_back(std::stoi(t));
  return v;
}
// device copy of a host vector (validation only); nullptr on failure
float* to_device(const std::vector<float>& v, std::string* err) {
  void* d = nullptr;
  if (swg_roi_dev_alloc(static_cast<int64_t>(v.size() * 4), &d) != SWG_ROI_OK) {
    *err = "device allocation failed (no CUDA in this build?)";
    return nullptr;
  }
  if (swg_roi_dev_copy(d, v.data(), static_cast<int64_t>(v.size() * 4), SWG_ROI_COPY_H2D) != SWG_ROI_OK) {
    swg_roi_dev_free(d);
    *err = "device copy failed";
    return nullptr;
  }
  return static_cast<float*>(d);
}

// Boundary set of another deck (capsule) as a provider would hand it over: its own boundary rows (distinct BGRIDP in
// list order), their grid-point coordinates and its spectral axes.
struct BndSet {
  swg::Capsule cap;
  swg::TInput t;
  std::vector<float> spectra, xp, yp, dir1;
  std::vector<int32_t> bk;
  bool load(const std::string& path, std::string* err) {
    if (!cap.load(path, err)) return false;
    swg::CapsuleSource src(cap);
    if (!swg::load_tinput(src, &t, err)) return false;
    if (!t.have_bgridp) return (*err = "capsule without BGRIDP", false);
    std::vector<uint8_t> isb(static_cast<size_t>(t.mcgrd), 0);
    for (int32_t i = 0; i < t.nbgrpt; ++i) {
      const int32_t k = t.bgridp[6 * i];
      if (k < 2 || k > t.mcgrd) return (*err = "BGRIDP outside the grid", false);
      if (isb[static_cast<size_t>(k - 1)]) continue;
      isb[static_cast<size_t>(k - 1)] = 1;
      bk.push_back(k - 1);
    }
    std::vector<int32_t> knode(static_cast<size_t>(t.mcgrd), -1);
    for (int32_t nd = 0; nd < t.mxc * t.myc; ++nd)
      if (t.kgrpnt[nd] > 1) knode[static_cast<size_t>(t.kgrpnt[nd] - 1)] = nd;
    const size_t nb = static_cast<size_t>(t.nbins());
    for (int32_t k : bk) {
      spectra.insert(spectra.end(), t.ac2 + static_cast<size_t>(k) * nb, t.ac2 + static_cast<size_t>(k + 1) * nb);
      const int32_t nd = knode[static_cast<size_t>(k)];
      xp.push_back(nd >= 0 ? t.xcgrid[nd] : 0.f);
      yp.push_back(nd >= 0 ? t.ycgrid[nd] : 0.f);
    }
    dir1.assign(t.spcdir, t.spcdir + t.mdc);
    return true;
  }
  SwgNestBndDesc desc() const {
    SwgNestBndDesc d{};
    d.abi_version = SWG_ROI_ABI_VERSION;
    d.n_bpts = static_cast<int32_t>(bk.size());
    d.mdc = t.mdc;
    d.msc = t.msc;
    d.layout = SWG_ROI_LAYOUT_DIR_FAST;
    d.quantity = 0;
    d.spectra = spectra.data();
    d.xp = xp.data();
    d.yp = yp.data();
    d.spcsig = t.spcsig;
    d.spcdir = dir1.data();
    d.time_s = 0.0;
    return d;
  }
};

// Device VRAM sampler (meminfo / vramwatch, CP2 P4 receipts): free memory through the merged swg_roi_device_budget
// (cudaMemGetInfo; SWG_ROI_E_NOBACKEND without CUDA). The thread only queries; it never allocates device memory or
// synchronises a stream. Destroyed (stopped + joined) before the engine on every exit path of main.
struct VramWatch {
  std::atomic<bool> on{false};
  std::atomic<int64_t> min_free{-1};
  std::atomic<int64_t> samples{0};
  int64_t total = 0;
  std::thread th;
  static bool query(int64_t* fr, int64_t* tot) {
    int64_t b = 0, t = 0;
    const int32_t st = swg_roi_device_budget(0, &b, &t);
    if (st != SWG_ROI_OK && st != SWG_ROI_E_VRAM) return false;  // E_VRAM: free <= 0 is still a valid reading
    *fr = b;
    *tot = t;
    return true;
  }
  bool start(long period_us) {
    stop();
    int64_t f = 0;
    if (!query(&f, &total)) return false;
    min_free = f;
    samples = 1;
    on = true;
    th = std::thread([this, period_us] {
      while (on.load()) {
        int64_t fr = 0, t = 0;
        if (query(&fr, &t)) {
          int64_t cur = min_free.load();
          while (fr < cur && !min_free.compare_exchange_weak(cur, fr)) {
          }
          ++samples;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(period_us));
      }
    });
    return true;
  }
  void stop() {
    on = false;
    if (th.joinable()) th.join();
  }
  ~VramWatch() { stop(); }
};

std::vector<uint32_t> all_crcs(const FullPhysEngine& eng) {
  std::vector<uint32_t> v;
  for (int32_t i = 0; i < eng.ngroups(); ++i) v.push_back(eng.group_crc(i));
  for (int32_t i = 0; i < eng.capacity(); ++i) v.push_back(eng.slot_crc(i));
  return v;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: batch_fp_tool <plan>\n");
    return 2;
  }
  std::ifstream pf(argv[1]);
  if (!pf) {
    std::fprintf(stderr, "cannot open plan\n");
    return 2;
  }
  const auto t_start = std::chrono::steady_clock::now();
  FullPhysEngine eng;
  VramWatch vw;  // after eng: stopped and joined before the engine is destroyed
  std::string line;
  int rc = 0;
  auto emit = [](const std::string& j) {
    std::cout << j << "\n";
    std::cout.flush();
  };
  while (std::getline(pf, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::stringstream ss(line);
    std::string op;
    ss >> op;
    std::string err;
    if (op == "create") {
      std::string cap, sg;
      swg::batch::FpConfig cfg;
      ss >> cap >> cfg.backend >> cfg.executor >> cfg.capacity >> cfg.ngroups >> cfg.wlev >> cfg.mutant >> sg;
      if (!sg.empty()) cfg.slot_group = csv(sg);
      const size_t colon = cfg.executor.find(':');
      if (colon != std::string::npos) {
        cfg.mapping = cfg.executor.substr(colon + 1);
        cfg.executor.resize(colon);
      }
      const bool ok = eng.create(cap, cfg, &err);
      emit("{\"op\":\"create\",\"ok\":" + std::string(ok ? "true" : "false") + ",\"mode\":" + jstr(ok ? eng.mode_name() : "") +
           ",\"executor\":" + jstr(cfg.executor) + ",\"mapping\":" + jstr(ok ? eng.mapping() : "") + ",\"admission\":" +
           jstr(ok ? eng.admission() : "") + ",\"host_bytes_per_slot\":" + std::to_string(ok ? eng.host_bytes_per_slot() : 0) +
           ",\"host_bytes_fixed\":" + std::to_string(ok ? eng.host_bytes_fixed() : 0) +
           ",\"mcgrd\":" + std::to_string(ok ? eng.mcgrd() : 0) + ",\"nbins\":" + std::to_string(ok ? eng.nbins() : 0) +
           ",\"itermx\":" + std::to_string(ok ? eng.itermx() : 0) + ",\"mutants_compiled\":" + (swg::batch::fp_mutants_compiled() ? "true" : "false") +
           ",\"err\":" + jstr(err) + "}");
      if (!ok) return 3;
    } else if (op == "update") {
      int32_t g = 0;
      std::string cap, where;
      float wlev = 0;
      ss >> g >> cap >> wlev >> where;
      const bool dev = where == "dev";
      std::vector<float> bot;
      bool ok = true;
      if (cap != "none") ok = FullPhysEngine::capsule_botlev(cap, &bot, &err);
      float* dptr = nullptr;
      if (ok && dev && cap != "none") ok = (dptr = to_device(bot, &err)) != nullptr;
      if (ok) {
        const float* src = cap == "none" ? nullptr : (dev ? dptr : bot.data());
        ok = eng.update_bathymetry(g, src, static_cast<int64_t>(bot.size()), wlev, &err, dev && src);
      }
      if (dptr) swg_roi_dev_free(dptr);
      emit("{\"op\":\"update\",\"g\":" + std::to_string(g) + ",\"src\":" + jstr(cap) + ",\"device\":" + (dev ? "true" : "false") +
           ",\"ok\":" + (ok ? "true" : "false") + ",\"crc\":" + std::to_string(eng.group_crc(g)) + ",\"err\":" + jstr(err) + "}");
      if (!ok) rc = 4;
    } else if (op == "friction") {
      int32_t g = 0;
      std::string cap, w1, w2;
      ss >> g >> cap >> w1 >> w2;
      const bool dev = w1 == "dev" || w2 == "dev", swap = w1 == "swap" || w2 == "swap";
      std::vector<float> frc;
      bool ok = FullPhysEngine::capsule_frcoef(cap, &frc, &err);
      int64_t swapped = 0;
      if (ok && swap) {  // sand <-> volcanic reef: exchange the smallest and the largest nonzero coefficient (k >= 2)
        float lo = std::numeric_limits<float>::infinity(), hi = 0.f;
        for (size_t k = 1; k < frc.size(); ++k)
          if (frc[k] != 0.f) {
            lo = std::min(lo, frc[k]);
            hi = std::max(hi, frc[k]);
          }
        for (size_t k = 1; k < frc.size(); ++k) {
          if (frc[k] == lo) { frc[k] = hi; ++swapped; }
          else if (frc[k] == hi) { frc[k] = lo; ++swapped; }
        }
      }
      float* dptr = nullptr;
      if (ok && dev) ok = (dptr = to_device(frc, &err)) != nullptr;
      const uint64_t e0 = eng.table_epoch(g);
      if (ok) ok = eng.update_friction(g, dev ? dptr : frc.data(), static_cast<int64_t>(frc.size()), &err, dev);
      if (dptr) swg_roi_dev_free(dptr);
      emit("{\"op\":\"friction\",\"g\":" + std::to_string(g) + ",\"src\":" + jstr(cap) + ",\"device\":" + (dev ? "true" : "false") +
           ",\"swapped\":" + std::to_string(swapped) + ",\"ok\":" + (ok ? "true" : "false") + ",\"epoch_before\":" + std::to_string(e0) +
           ",\"epoch\":" + std::to_string(eng.table_epoch(g)) + ",\"crc\":" + std::to_string(eng.group_crc(g)) + ",\"err\":" + jstr(err) + "}");
      if (!ok) rc = 4;
    } else if (op == "frcrollback") {
      int32_t g = 0;
      std::string kind;
      ss >> g >> kind;
      const std::vector<uint32_t> before = all_crcs(eng);
      const uint64_t e0 = eng.table_epoch(g);
      std::vector<float> frc(static_cast<size_t>(eng.mcgrd()), 0.02f);
      int32_t gg = g;
      int64_t n = static_cast<int64_t>(frc.size());
      const float* src = frc.data();
      if (kind == "nan") frc[frc.size() / 2] = std::numeric_limits<float>::quiet_NaN();
      else if (kind == "inf") frc[frc.size() - 1] = std::numeric_limits<float>::infinity();
      else if (kind == "shape") n -= 1;
      else if (kind == "range") gg = eng.ngroups();
      else if (kind == "null") src = nullptr;
      const bool ok = eng.update_friction(gg, src, n, &err, kind == "devhost");
      const bool same = before == all_crcs(eng) && e0 == eng.table_epoch(g);
      emit("{\"op\":\"frcrollback\",\"g\":" + std::to_string(g) + ",\"kind\":" + jstr(kind) + ",\"refused\":" + (ok ? "false" : "true") +
           ",\"crc_same\":" + (same ? "true" : "false") + ",\"err\":" + jstr(err) + "}");
    } else if (op == "rollback") {
      int32_t g = 0;
      std::string kind, where;
      ss >> g >> kind >> where;
      bool dev = where == "dev";
      const std::vector<uint32_t> before = all_crcs(eng);
      std::vector<float> bot(static_cast<size_t>(eng.mcgrd()), 5.f);
      int32_t gg = g;
      int64_t n = static_cast<int64_t>(bot.size());
      if (kind == "nan") bot[bot.size() / 2] = std::numeric_limits<float>::quiet_NaN();
      else if (kind == "inf") bot[bot.size() - 1] = std::numeric_limits<float>::infinity();
      else if (kind == "shape") n -= 1;
      else if (kind == "range") gg = eng.ngroups();
      else if (kind == "dry") std::fill(bot.begin(), bot.end(), -1.0e4f);  // every point dry
      float* dptr = nullptr;
      bool ok = false;
      if (kind == "devhost") {  // a valid host BOTLEV flagged as device memory: must be refused
        ok = eng.update_bathymetry(gg, bot.data(), n, 0.f, &err, true);
      } else if (dev) {
        dptr = to_device(bot, &err);
        ok = dptr ? eng.update_bathymetry(gg, dptr, n, 0.f, &err, true) : true;  // no device: not a refusal
      } else {
        ok = eng.update_bathymetry(gg, bot.data(), n, 0.f, &err);
      }
      if (dptr) swg_roi_dev_free(dptr);
      const bool same = before == all_crcs(eng);
      emit("{\"op\":\"rollback\",\"g\":" + std::to_string(g) + ",\"kind\":" + jstr(kind) + ",\"device\":" + (dev || kind == "devhost" ? "true" : "false") +
           ",\"refused\":" + (ok ? "false" : "true") + ",\"crc_same\":" + (same ? "true" : "false") + ",\"err\":" + jstr(err) + "}");
    } else if (op == "oomsweep") {
      int32_t g = 0;
      std::string cap, where;
      float wlev = 0;
      ss >> g >> cap >> wlev >> where;
      const bool dev = where == "dev";
      std::vector<float> bot;
      bool ok = true;
      if (cap != "none") ok = FullPhysEngine::capsule_botlev(cap, &bot, &err);
      float* dptr = nullptr;
      if (ok && dev && cap != "none") ok = (dptr = to_device(bot, &err)) != nullptr;
      int64_t attempts = 0, refused = 0, threw = 0, crc_bad = 0, alloc_msg = 0;
      long k_last = 0;
      bool final_ok = false;
      std::string first_err;
      const float* src = cap == "none" ? nullptr : (dev ? dptr : bot.data());
      for (long k = 1; ok && k < (1L << 30);) {
        const std::vector<uint32_t> before = all_crcs(eng);
        std::string e;
        e.reserve(256);
        bool acc = false, thr = false;
        g_oom_countdown = k;
        try {
          acc = eng.update_bathymetry(g, src, static_cast<int64_t>(bot.size()), wlev, &e, dev && src);
        } catch (...) {
          thr = true;
        }
        g_oom_countdown = 0;
        ++attempts;
        k_last = k;
        if (thr) {
          ++threw;
          break;
        }
        if (acc) {
          final_ok = true;
          break;
        }
        ++refused;
        crc_bad += before != all_crcs(eng);
        alloc_msg += e.find("allocation") != std::string::npos;
        if (first_err.empty()) first_err = e;
        k = k < 16 ? k + 1 : k + k / 2;
      }
      if (dptr) swg_roi_dev_free(dptr);
      emit("{\"op\":\"oomsweep\",\"g\":" + std::to_string(g) + ",\"src\":" + jstr(cap) + ",\"device\":" + (dev ? "true" : "false") +
           ",\"attempts\":" + std::to_string(attempts) + ",\"refused\":" + std::to_string(refused) + ",\"threw\":" + std::to_string(threw) +
           ",\"crc_bad\":" + std::to_string(crc_bad) + ",\"alloc_msg\":" + std::to_string(alloc_msg) + ",\"k_last\":" + std::to_string(k_last) +
           ",\"final_ok\":" + (final_ok ? "true" : "false") + ",\"crc\":" + std::to_string(eng.group_crc(g)) + ",\"first_err\":" + jstr(first_err) +
           ",\"err\":" + jstr(err) + "}");
      if (!ok || threw || !final_ok) rc = 4;
    } else if (op == "init") {
      int32_t s = 0, src = -1;
      std::string mode;
      ss >> s >> mode >> src;
      const int32_t m = mode == "cold" ? swg::batch::kFpInitCold : mode == "warm" ? swg::batch::kFpInitWarm : swg::batch::kFpInitResetFrom;
      const bool ok = eng.init(s, m, src, &err);
      emit("{\"op\":\"init\",\"slot\":" + std::to_string(s) + ",\"mode\":" + jstr(mode) + ",\"src\":" + std::to_string(src) +
           ",\"ok\":" + (ok ? "true" : "false") + ",\"err\":" + jstr(err) + "}");
      if (!ok) rc = 4;
    } else if (op == "solve" || op == "solvet") {
      // solvet <slots> <vram_cap_bytes>: budget-driven tiles (FullPhysEngine::solve_tiled; 0 = one tile per partition)
      // cap: bytes, or budget:<n> = the largest exact executor budget of n cases over the engine's groups
      std::string sl, capspec;
      uint64_t cap = 0;
      ss >> sl;
      if (op == "solvet") {
        ss >> capspec;
        if (capspec.rfind("budget:", 0) == 0) {
          const int32_t nc = std::stoi(capspec.substr(7));
          for (int32_t g = 0; g < eng.ngroups(); ++g) cap = std::max(cap, eng.budget_bytes(nc, g));
        } else {
          cap = std::stoull(capspec);
        }
      }
      const std::vector<int32_t> slots = csv(sl);
      std::vector<swg::batch::FpReceipt> r(slots.size());
      swg::batch::FpTiling til;
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = op == "solve" ? eng.solve(slots.data(), static_cast<int32_t>(slots.size()), r.data(), &err)
                                    : eng.solve_tiled(slots.data(), static_cast<int32_t>(slots.size()), cap, r.data(), &til, &err);
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::string j = "{\"op\":\"solve\",\"ok\":" + std::string(ok ? "true" : "false") + ",\"seconds\":" + jf(sec) + ",\"err\":" + jstr(err);
      if (op == "solvet") {
        j += ",\"tiled\":true,\"vram_cap\":" + std::to_string(cap) + ",\"tiles\":" + std::to_string(til.tiles) + ",\"max_tile_budget\":" +
             std::to_string(til.max_tile_budget) + ",\"tile_size\":[";
        for (size_t i = 0; i < til.tile_size.size(); ++i) j += (i ? "," : "") + std::to_string(til.tile_size[i]);
        j += "]";
      }
      j += ",\"receipts\":[";
      for (size_t i = 0; i < r.size(); ++i) {
        j += (i ? "," : "") + std::string("{\"slot\":") + std::to_string(r[i].slot) + ",\"group\":" + std::to_string(r[i].group) +
             ",\"icond\":" + std::to_string(r[i].icond) + ",\"status\":" + std::to_string(r[i].status) + ",\"iterations\":" +
             std::to_string(r[i].iterations) + ",\"arena_bytes\":" + std::to_string(r[i].arena_bytes) + ",\"budget_bytes\":" +
             std::to_string(r[i].budget_bytes) + ",\"why\":" + jstr(r[i].why) + ",\"accur\":[";
        for (size_t k = 0; k < r[i].accur.size(); ++k) {
          char b[32];
          std::snprintf(b, sizeof b, "%.2f", static_cast<double>(r[i].accur[k]));
          j += (k ? "," : "") + std::string(b);
        }
        j += "]}";
      }
      emit(j + "]}");
      if (!ok) rc = 4;
    } else if (op == "shatest") {  // FIPS 180-4 vectors of the test SHA-256
      const std::string a = swgtest::sha256_hex("abc", 3);
      const std::string m = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
      const std::string b = swgtest::sha256_hex(m.data(), m.size());
      bool ok = a == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" &&
                b == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1";
      // the accelerated path (when the CPU has SHA-NI) == the portable one: FIPS vectors, every length 0..300, 1,000,003 B
      ok = ok && fast_sha256_hex("abc", 3) == a && fast_sha256_hex(m.data(), m.size()) == b;
      std::vector<uint8_t> buf(1000003);
      for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 2654435761u) >> 13);
      for (size_t len = 0; len <= 300 && ok; ++len) ok = fast_sha256_hex(buf.data(), len) == swgtest::sha256_hex(buf.data(), len);
      ok = ok && fast_sha256_hex(buf.data(), buf.size()) == swgtest::sha256_hex(buf.data(), buf.size());
      emit("{\"op\":\"shatest\",\"ok\":" + std::string(ok ? "true" : "false") + ",\"abc\":" + jstr(a) + ",\"shani\":" +
           (g_shani ? "true" : "false") + "}");
      if (!ok) rc = 4;
    } else if (op == "sha") {  // sha <slot> <bnaut>: SHA-256 of the slot's AC2 and of its ROI (12 fields per node + wet)
      int32_t s = 0, bnaut = 0;
      ss >> s >> bnaut;
      int64_t na = 0;
      const float* a = eng.state_view(s, &na);  // zero-copy: the slot's own snapshot (no 1 x AC2 host copy per hash)
      swg::batch::FpRoi r;
      bool ok = a != nullptr;
      if (!ok) err = "E_STATE: slot has no solved state";
      const int32_t be = eng.backend() == "cuda" ? SWG_ROI_BACKEND_CUDA : SWG_ROI_BACKEND_CPU;
      if (ok) ok = eng.roi_extract(s, be, bnaut, 0, &r, &err);
      std::string req;
      for (int32_t q = 0; q < SWG_ROI_NQTY; ++q) req += (q ? "," : "") + std::to_string(r.requested[q]);
      emit("{\"op\":\"sha\",\"slot\":" + std::to_string(s) + ",\"ok\":" + (ok ? "true" : "false") + ",\"ac2_sha256\":" +
           jstr(ok ? fast_sha256_hex(a, static_cast<size_t>(na) * 4) : "") + ",\"roi_sha256\":" +
           jstr(ok ? swgtest::sha256_hex(r.values.data(), r.values.size() * 4) : "") + ",\"wet_sha256\":" +
           jstr(ok ? swgtest::sha256_hex(r.wet.data(), r.wet.size()) : "") + ",\"ac2_words\":" + std::to_string(na) +
           ",\"nodes\":" + std::to_string(r.nodes) + ",\"nwet\":" + std::to_string(r.nwet) + ",\"requested\":[" + req + "],\"err\":" + jstr(err) + "}");
      if (!ok) rc = 4;
    } else if (op == "budgetcap") {  // budgetcap <GiB>: exact capacity of the budget function at that VRAM size
      double gib = 0;
      ss >> gib;
      const uint64_t cap = static_cast<uint64_t>(gib * 1073741824.0);
      const int32_t m = eng.max_cases(cap);
      emit("{\"op\":\"budgetcap\",\"gib\":" + jf(gib) + ",\"cap_bytes\":" + std::to_string(cap) + ",\"max_cases\":" + std::to_string(m) +
           ",\"budget_at\":" + std::to_string(m > 0 ? eng.budget_bytes(m) : 0) + ",\"budget_next\":" + std::to_string(eng.budget_bytes(m > 0 ? m + 1 : 1)) + "}");
      if (m < 0) rc = 4;
    } else if (op == "bndscale") {  // bndscale <slot> <factor>: custom boundary = the base deck's rows x factor (distinct cases)
      int32_t slot = 0;
      float f = 1.f;
      ss >> slot >> f;
      const size_t nb = static_cast<size_t>(eng.nbins());
      std::vector<float> rows(static_cast<size_t>(eng.nbnd()) * nb);
      for (int32_t i = 0; i < eng.nbnd(); ++i) {
        const float* b = eng.base_boundary_row(i);
        for (size_t q = 0; q < nb; ++q) rows[static_cast<size_t>(i) * nb + q] = b[q] * f;
      }
      const bool ok = eng.set_boundary_rows(slot, rows.data(), static_cast<int64_t>(rows.size()), &err);
      emit("{\"op\":\"bndscale\",\"slot\":" + std::to_string(slot) + ",\"factor\":" + jf(f) + ",\"ok\":" + (ok ? "true" : "false") +
           ",\"crc\":" + std::to_string(eng.slot_crc(slot)) + ",\"err\":" + jstr(err) + "}");
      if (!ok) rc = 4;
    } else if (op == "dump") {
      int32_t s = 0;
      std::string path;
      ss >> s >> path;
      std::vector<float> a;
      bool ok = eng.download(s, &a, &err);
      uint32_t crc = 0;
      if (ok && path == "-") {  // CRC only (large tiling-identity runs: nothing written)
        crc = swg::crc32_update(0, a.data(), a.size() * 4);
      } else if (ok) {
        FILE* f = std::fopen(path.c_str(), "wb");
        ok = f && std::fwrite(a.data(), 4, a.size(), f) == a.size();
        if (f) ok = (std::fclose(f) == 0) && ok;
        if (!ok) err = "write failed";
        crc = swg::crc32_update(0, a.data(), a.size() * 4);
      }
      emit("{\"op\":\"dump\",\"slot\":" + std::to_string(s) + ",\"path\":" + jstr(path) + ",\"ok\":" + (ok ? "true" : "false") +
           ",\"crc\":" + std::to_string(crc) + ",\"sha256\":" + jstr(ok ? fast_sha256_hex(a.data(), a.size() * 4) : "") +
           ",\"err\":" + jstr(err) + "}");
      if (!ok) rc = 4;
    } else if (op == "fresh") {
      int32_t g = 0;
      std::string cap;
      ss >> g >> cap;
      FullPhysEngine::FreshDiff d;
      const bool ok = eng.fresh_compare(g, cap, &d, &err);
      emit("{\"op\":\"fresh\",\"g\":" + std::to_string(g) + ",\"cap\":" + jstr(cap) + ",\"ok\":" + (ok ? "true" : "false") +
           ",\"compared\":" + std::to_string(d.compared) + ",\"compda\":" + std::to_string(d.compda) + ",\"dep2\":" + std::to_string(d.dep2) +
           ",\"kwave\":" + std::to_string(d.kwave) + ",\"cgo\":" + std::to_string(d.cgo) + ",\"sinh2\":" + std::to_string(d.sinh2) +
           ",\"sbot\":" + std::to_string(d.sbot) + ",\"task_state\":" + std::to_string(d.task_state) + ",\"forcing\":" +
           std::to_string(d.forcing) + ",\"other\":" + std::to_string(d.other) + ",\"geom\":" + std::to_string(d.geom) + ",\"first\":" + jstr(d.first) + ",\"err\":" + jstr(err) + "}");
      if (!ok) rc = 4;
    } else if (op == "crc") {
      std::string j = "{\"op\":\"crc\",\"groups\":[";
      for (int32_t i = 0; i < eng.ngroups(); ++i) j += (i ? "," : "") + std::to_string(eng.group_crc(i));
      j += "],\"slots\":[";
      for (int32_t i = 0; i < eng.capacity(); ++i) j += (i ? "," : "") + std::to_string(eng.slot_crc(i));
      emit(j + "]}");
    } else if (op == "budget") {
      int32_t n = 1;
      ss >> n;
      emit("{\"op\":\"budget\",\"n\":" + std::to_string(n) + ",\"bytes\":" + std::to_string(eng.budget_bytes(n)) + "}");
    } else if (op == "boundary") {
      int32_t slot = 0;
      std::string cap;
      ss >> slot >> cap;
      bool ok = true;
      int64_t differ = 0, words = 0;
      if (cap == "none") {
        ok = eng.set_boundary(slot, nullptr, &err);
      } else {
        BndSet b;
        ok = b.load(cap, &err);
        if (ok && b.bk != eng.bnd_k()) ok = (err = "the capsule's boundary rows are not the engine deck's", false);
        if (ok) {  // non-vacuity: words of the custom rows that differ from the base deck's rows
          const size_t nb = static_cast<size_t>(eng.nbins());
          for (int32_t i = 0; i < eng.nbnd(); ++i) {
            const uint32_t* x = reinterpret_cast<const uint32_t*>(&b.spectra[static_cast<size_t>(i) * nb]);
            const uint32_t* y = reinterpret_cast<const uint32_t*>(eng.base_boundary_row(i));
            for (size_t j = 0; j < nb; ++j) differ += x[j] != y[j];
            words += static_cast<int64_t>(nb);
          }
          const SwgNestBndDesc d = b.desc();
          ok = eng.set_boundary(slot, &d, &err);
        }
      }
      emit("{\"op\":\"boundary\",\"slot\":" + std::to_string(slot) + ",\"src\":" + jstr(cap) + ",\"ok\":" + (ok ? "true" : "false") +
           ",\"nbnd\":" + std::to_string(eng.nbnd()) + ",\"words\":" + std::to_string(words) + ",\"differ_from_base\":" +
           std::to_string(differ) + ",\"crc\":" + std::to_string(eng.slot_crc(slot)) + ",\"err\":" + jstr(err) + "}");
      if (!ok) rc = 4;
    } else if (op == "bndprobe") {
      int32_t slot = 0;
      std::string kind;
      ss >> slot >> kind;
      const std::vector<uint32_t> before = all_crcs(eng);
      const size_t nb = static_cast<size_t>(eng.nbins());
      std::vector<float> rows(static_cast<size_t>(eng.nbnd()) * nb), xp(static_cast<size_t>(eng.nbnd())), yp(xp.size());
      for (int32_t i = 0; i < eng.nbnd(); ++i) {
        std::memcpy(&rows[static_cast<size_t>(i) * nb], eng.base_boundary_row(i), nb * 4);
        eng.boundary_xy(i, &xp[static_cast<size_t>(i)], &yp[static_cast<size_t>(i)]);
      }
      bool ok = false;
      if (kind == "shape") {
        ok = eng.set_boundary_rows(slot, rows.data(), static_cast<int64_t>(rows.size()) - 1, &err);
      } else if (kind == "nan" || kind == "neg") {
        rows[rows.size() / 2] = kind == "nan" ? std::numeric_limits<float>::quiet_NaN() : -1.0e-3f;
        ok = eng.set_boundary_rows(slot, rows.data(), static_cast<int64_t>(rows.size()), &err);
      } else if (kind == "xy") {  // a boundary point one ulp off the deck's grid point
        xp[0] = std::nextafter(xp[0], 1.0e30f);
        const std::vector<float> dir1 = eng.spcdir1();
        SwgNestBndDesc d{};
        d.abi_version = SWG_ROI_ABI_VERSION;
        d.n_bpts = eng.nbnd();
        d.mdc = eng.mdc();
        d.msc = eng.msc();
        d.layout = SWG_ROI_LAYOUT_DIR_FAST;
        d.spectra = rows.data();
        d.xp = xp.data();
        d.yp = yp.data();
        d.spcsig = eng.spcsig();
        d.spcdir = dir1.data();
        ok = eng.set_boundary(slot, &d, &err);
      } else if (kind == "mdcbig" || kind == "mscbig" || kind == "slotrange" || kind == "slotneg" || kind == "nullarr") {
        // Sol r1 #1: slot and exact shape are checked before swg_nestbnd_validate reads the deck's SPCSIG / SPCDIR; the
        // descriptor's own arrays are sized for its (oversized) extents, so the only out-of-bounds read possible is of
        // the engine's shorter axis (ASan / UBSan run of this probe)
        const int32_t big = 64;
        const int32_t mdc = eng.mdc() + (kind == "mdcbig" ? big : 0), msc = eng.msc() + (kind == "mscbig" ? big : 0);
        std::vector<float> sp(static_cast<size_t>(eng.nbnd()) * static_cast<size_t>(mdc) * static_cast<size_t>(msc), 0.f);
        std::vector<float> sig(static_cast<size_t>(msc)), dir(static_cast<size_t>(mdc));
        std::memcpy(sig.data(), eng.spcsig(), static_cast<size_t>(eng.msc()) * 4);
        for (int32_t i = eng.msc(); i < msc; ++i) sig[static_cast<size_t>(i)] = sig[static_cast<size_t>(i - 1)] * 1.1f;
        const std::vector<float> d1 = eng.spcdir1();
        std::memcpy(dir.data(), d1.data(), d1.size() * 4);
        SwgNestBndDesc d{};
        d.abi_version = SWG_ROI_ABI_VERSION;
        d.n_bpts = eng.nbnd();
        d.mdc = mdc;
        d.msc = msc;
        d.layout = SWG_ROI_LAYOUT_DIR_FAST;
        d.spectra = kind == "nullarr" ? nullptr : sp.data();
        d.xp = xp.data();
        d.yp = yp.data();
        d.spcsig = sig.data();
        d.spcdir = dir.data();
        const int32_t ps = kind == "slotrange" ? eng.capacity() : kind == "slotneg" ? -1 : slot;
        ok = eng.set_boundary(ps, &d, &err);
      } else {
        err = "unknown probe";
      }
      const bool same = before == all_crcs(eng);
      emit("{\"op\":\"bndprobe\",\"slot\":" + std::to_string(slot) + ",\"kind\":" + jstr(kind) + ",\"refused\":" + (ok ? "false" : "true") +
           ",\"crc_same\":" + (same ? "true" : "false") + ",\"err\":" + jstr(err) + "}");
    } else if (op == "roi") {
      int32_t slot = 0, bnaut = -1, inrhog = -1;
      std::string path;
      ss >> slot >> path >> bnaut >> inrhog;
      swg::batch::FpRoi r;
      const int32_t be = eng.backend() == "cuda" ? SWG_ROI_BACKEND_CUDA : SWG_ROI_BACKEND_CPU;
      bool ok = eng.roi_extract(slot, be, bnaut, inrhog, &r, &err);
      if (ok) {
        FILE* f = std::fopen(path.c_str(), "wb");
        ok = f && std::fwrite(r.values.data(), 4, r.values.size(), f) == r.values.size();
        if (f) ok = (std::fclose(f) == 0) && ok;
        FILE* w = ok ? std::fopen((path + ".wet").c_str(), "wb") : nullptr;
        ok = ok && w && std::fwrite(r.wet.data(), 1, r.wet.size(), w) == r.wet.size();
        if (w) ok = (std::fclose(w) == 0) && ok;
        if (!ok) err = "write failed";
      }
      std::string req;
      for (int32_t q = 0; q < SWG_ROI_NQTY; ++q) req += (q ? "," : "") + std::to_string(r.requested[q]);
      emit("{\"op\":\"roi\",\"slot\":" + std::to_string(slot) + ",\"path\":" + jstr(path) + ",\"ok\":" + (ok ? "true" : "false") +
           ",\"backend\":" + jstr(be == SWG_ROI_BACKEND_CUDA ? "cuda" : "cpu") + ",\"bnaut\":" + std::to_string(bnaut) + ",\"inrhog\":" +
           std::to_string(inrhog) + ",\"nodes\":" + std::to_string(r.nodes) + ",\"nwet\":" + std::to_string(r.nwet) + ",\"requested\":[" + req +
           "],\"atan2_slow\":" + std::to_string(r.counters.atan2_slow) + ",\"atan2_undecided\":" + std::to_string(r.counters.atan2_undecided) +
           ",\"sha256\":" + jstr(ok ? swgtest::sha256_hex(r.values.data(), r.values.size() * 4) : "") + ",\"err\":" + jstr(err) + "}");
      if (!ok) rc = 4;
    } else if (op == "meminfo") {
      int64_t fr = 0, tot = 0;
      const bool ok = VramWatch::query(&fr, &tot);
      emit("{\"op\":\"meminfo\",\"ok\":" + std::string(ok ? "true" : "false") + ",\"free_bytes\":" + std::to_string(ok ? fr : 0) +
           ",\"total_bytes\":" + std::to_string(ok ? tot : 0) + ",\"err\":" + jstr(ok ? "" : "no CUDA device query in this build") + "}");
      if (!ok) rc = 4;
    } else if (op == "vramwatch") {
      std::string what;
      long period = 2000;
      ss >> what >> period;
      bool ok = false;
      std::string j = "{\"op\":\"vramwatch\",\"state\":" + jstr(what);
      if (what == "start") {
        ok = period >= 100 && period <= 1000000 && vw.start(period);
        j += ",\"period_us\":" + std::to_string(period) + ",\"free_bytes\":" + std::to_string(ok ? vw.min_free.load() : 0) +
             ",\"total_bytes\":" + std::to_string(ok ? vw.total : 0);
      } else if (what == "stop") {
        ok = vw.th.joinable();
        vw.stop();
        const int64_t mf = vw.min_free.load();
        j += ",\"min_free_bytes\":" + std::to_string(ok ? mf : 0) + ",\"total_bytes\":" + std::to_string(ok ? vw.total : 0) +
             ",\"peak_used_bytes\":" + std::to_string(ok ? vw.total - mf : 0) + ",\"samples\":" + std::to_string(ok ? vw.samples.load() : 0);
      }
      emit(j + ",\"ok\":" + (ok ? "true" : "false") + "}");
      if (!ok) rc = 4;
    } else if (op == "clock") {
      emit("{\"op\":\"clock\",\"t\":" + jf(std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count()) + "}");
    } else if (op == "release") {
      std::string cap;
      ss >> cap;
      swg::batch::Engine rel;
      swg::batch::EngineConfig ec;
      ec.backend = "cpu";
      ec.plan_only = true;
      const bool ok = rel.create(cap, ec, &err);
      emit("{\"op\":\"release\",\"cap\":" + jstr(cap) + ",\"refused\":" + (ok ? "false" : "true") + ",\"err\":" + jstr(err) + "}");
    } else {
      std::fprintf(stderr, "unknown op %s\n", op.c_str());
      return 2;
    }
  }
  return rc;
}
