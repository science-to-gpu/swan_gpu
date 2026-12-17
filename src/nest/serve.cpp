// swg-serve — persistent warm-context worker (lane m1b-canairy-serve). See serve.h.
#include "nest/serve.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <condition_variable>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <sched.h>
#include <sys/stat.h>
#include <thread>
#include <utility>
#include <set>
#include <malloc.h>
#include <unistd.h>

#include "abi/gate.h"
#include "abi/hooks.h"
#include "abi/swg.h"
#include "capsule/crc32.h"

#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace swg {
namespace nest {

namespace {
using Clock = std::chrono::steady_clock;
double us_since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }

std::string num(double v) {
  char b[64];
  std::snprintf(b, sizeof b, "%.6g", v);
  return b;
}
std::string num9(float v) {  // round-trip exact echo of a REAL*4 value
  char b[64];
  std::snprintf(b, sizeof b, "%.9g", static_cast<double>(v));
  return b;
}
std::string hex32(uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof b, "%08x", v);
  return b;
}
std::string hex64(uint64_t v) {
  char b[32];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
  return b;
}
// strict key set of a request object
std::string keys_ok(const JVal& r, std::initializer_list<const char*> allowed) {
  std::set<std::string> a;
  for (const char* k : allowed) a.insert(k);
  a.insert("id");
  a.insert("op");
  for (const auto& kv : r.o)
    if (!a.count(kv.first)) return "unknown key '" + kv.first + "'";
  return "";
}
// strict key set of a nested object (never silently admits top-level "id"/"op")
std::string sub_keys_ok(const JVal& r, std::initializer_list<const char*> allowed) {
  std::set<std::string> a;
  for (const char* k : allowed) a.insert(k);
  for (const auto& kv : r.o)
    if (!a.count(kv.first)) return "unknown key '" + kv.first + "'";
  return "";
}
std::string get_str(const JVal& r, const char* k, std::string* v, bool required = true) {
  const JVal* x = r.get(k);
  if (!x) return required ? std::string("missing '") + k + "'" : "";
  if (x->t != JVal::kStr) return std::string("'") + k + "' must be a string";
  if (x->s.empty() || x->s.size() > 4096) return std::string("'") + k + "' empty or too long";
  *v = x->s;
  return "";
}
std::string get_num(const JVal& r, const char* k, double* v, bool required = true) {
  const JVal* x = r.get(k);
  if (!x) return required ? std::string("missing '") + k + "'" : "";
  if (x->t != JVal::kNum) return std::string("'") + k + "' must be a number";
  *v = x->n;
  return "";
}
std::string get_int(const JVal& r, const char* k, int64_t* v, int64_t lo, int64_t hi, bool required = true) {
  double d = 0;
  const JVal* x = r.get(k);
  if (!x) return required ? std::string("missing '") + k + "'" : "";
  std::string e = get_num(r, k, &d);
  if (!e.empty()) return e;
  if (d != std::floor(d) || d < static_cast<double>(lo) || d > static_cast<double>(hi))
    return std::string("'") + k + "' must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]";
  *v = static_cast<int64_t>(d);
  return "";
}
std::string get_bool(const JVal& r, const char* k, bool* v, bool required = true) {
  const JVal* x = r.get(k);
  if (!x) return required ? std::string("missing '") + k + "'" : "";
  if (x->t != JVal::kBool) return std::string("'") + k + "' must be true/false";
  *v = x->b;
  return "";
}
bool name_ok(const std::string& s) {
  if (s.empty() || s.size() > 64) return false;
  for (char c : s)
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.')) return false;
  return true;
}
bool all_finite(const float* p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!std::isfinite(p[i])) return false;
  return true;
}
// content digest: CRC-32 of the canonical binary without provenance strings, over everything before the
// 16-byte trailer (crc32, 0, "SWGNEND1"): a CRC over data + its own CRC is a constant residue
std::string digest(const NestBnd& b, uint32_t* crc) {
  NestBnd c = b;
  c.producer.clear();
  c.source.clear();
  std::vector<uint8_t> bin;
  const std::string e = to_binary(c, &bin);
  if (!e.empty()) return e;
  if (bin.size() < 16) return "internal: short binary";
  *crc = crc32_update(0, bin.data(), bin.size() - 16);
  return "";
}

// ---- lane stage21-val-dump (D-S21-H115, L0397): validation-only post-replacement state dump of run_stage21 ----------
// Active only when ValidationHooks::stage21_dump_dir is set, i.e. only in validation targets (swg-serve_val): a release
// swg-serve / swg-serve_prod has no hooks provider, validation_hooks() returns false and nothing below runs.
// A dump label becomes one directory name: refuse everything that is not a plain, single path component.
std::string stage21_dump_label_err(const std::string& l) {
  if (l.empty()) return "empty hour label (a dumped hour needs a unique non-empty 'label')";
  if (l == "." || l == "..") return "hour label '" + l + "' is not a plain directory name";
  if (l.size() > 128) return "hour label longer than 128 bytes";
  for (const char ch : l) {
    const unsigned char c = static_cast<unsigned char>(ch);
    const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-' ||
                    c == '.' || c == '+' || c == '=';
    if (!ok) return "hour label contains a byte outside [A-Za-z0-9_.+=-] (no '/', '\\', NUL or control bytes)";
  }
  return "";
}
// mkdir of exactly one component; an existing directory is fine (several streams may race on the same parent)
std::string stage21_dump_mkdir(const std::string& d) {
  if (::mkdir(d.c_str(), 0755) != 0 && errno != EEXIST) return "mkdir " + d + ": " + std::strerror(errno);
  struct stat st {};
  if (::stat(d.c_str(), &st) != 0) return "stat " + d + ": " + std::strerror(errno);
  if (!S_ISDIR(st.st_mode)) return d + " exists and is not a directory";
  return "";
}
// <path>.tmp + full write + close + rename: a reader never sees a partial file
std::string stage21_dump_file(const std::string& path, const void* data, size_t n) {
  const std::string tmp = path + ".tmp";
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) return "open " + tmp + ": " + std::strerror(errno);
  const uint8_t* p = static_cast<const uint8_t*>(data);
  size_t done = 0;
  while (done < n) {
    const ssize_t w = ::write(fd, p + done, n - done);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) {
      const std::string e = "write " + tmp + ": " + std::strerror(w < 0 ? errno : EIO);
      ::close(fd);
      ::unlink(tmp.c_str());
      return e;
    }
    done += static_cast<size_t>(w);
  }
  if (::close(fd) != 0) {
    const std::string e = "close " + tmp + ": " + std::strerror(errno);
    ::unlink(tmp.c_str());
    return e;
  }
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    const std::string e = "rename " + tmp + ": " + std::strerror(errno);
    ::unlink(tmp.c_str());
    return e;
  }
  return "";
}
template <class T>
uint32_t stage21_dump_crc(const std::vector<T>& v) {
  return crc32_update(0, v.data(), v.size() * sizeof(T));
}
// REAL*4 in meta.json: exact bits + a round-trip decimal (null when non-finite, so the file stays strict JSON)
std::string stage21_dump_f32(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  return std::string("{\"bits\":\"") + hex32(b) + "\",\"value\":" + (std::isfinite(v) ? num9(v) : std::string("null")) + "}";
}

// Detect number of CPUs allowed by current process affinity mask (respects taskset / SWG_CPUS).
int32_t stage21_allowed_cpus() {
  cpu_set_t cs;
  CPU_ZERO(&cs);
  if (::sched_getaffinity(0, sizeof(cs), &cs) == 0) {
    const int n = CPU_COUNT(&cs);
    if (n > 0) return n;
  }
  const unsigned hc = std::thread::hardware_concurrency();
  return hc > 0 ? static_cast<int32_t>(hc) : 1;
}

// Lightweight per-run worker pool with fixed worker IDs 0..n-1 (exclusive ownership of prep_pool[wid]).
class Stage21ThreadPool {
 public:
  explicit Stage21ThreadPool(int32_t n) : n_(n > 1 ? n : 1) {
    if (n_ <= 1) return;
    threads_.reserve(static_cast<size_t>(n_));
    for (int32_t w = 0; w < n_; ++w) {
      threads_.emplace_back([this, w]() { worker_loop(w); });
    }
  }
  ~Stage21ThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (std::thread& th : threads_)
      if (th.joinable()) th.join();
  }
  Stage21ThreadPool(const Stage21ThreadPool&) = delete;
  Stage21ThreadPool& operator=(const Stage21ThreadPool&) = delete;

  int32_t size() const { return n_; }

  class Group {
   public:
    void reset() {
      std::lock_guard<std::mutex> lk(mu_);
      remaining_ = 0;
    }
    void start(Stage21ThreadPool& pool, size_t count, std::function<void(size_t, int32_t)> fn) {
      if (count == 0) return;
      if (pool.size() <= 1 || count == 1) {
        if (pool.size() <= 1) {
          for (size_t i = 0; i < count; ++i) fn(i, 0);
          return;
        }
      }
      auto state = std::make_shared<Shared>();
      state->count = count;
      state->fn = std::move(fn);
      const size_t n_tasks = std::min<size_t>(count, static_cast<size_t>(pool.size()));
      {
        std::lock_guard<std::mutex> lk(mu_);
        remaining_ = n_tasks;
      }
      for (size_t t = 0; t < n_tasks; ++t) {
        pool.enqueue([this, state](int32_t wid) {
          for (;;) {
            const size_t idx = state->next.fetch_add(1, std::memory_order_relaxed);
            if (idx >= state->count) break;
            state->fn(idx, wid);
          }
          std::lock_guard<std::mutex> lk(mu_);
          if (--remaining_ == 0) cv_.notify_all();
        });
      }
    }
    void wait() {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&]() { return remaining_ == 0; });
    }

   private:
    struct Shared {
      size_t count = 0;
      std::atomic<size_t> next{0};
      std::function<void(size_t, int32_t)> fn;
    };
    std::mutex mu_;
    std::condition_variable cv_;
    size_t remaining_ = 0;
  };

  void parallel_for(size_t count, std::function<void(size_t, int32_t)> fn) {
    if (count == 0) return;
    if (n_ <= 1 || count == 1) {
      for (size_t i = 0; i < count; ++i) fn(i, 0);
      return;
    }
    Group g;
    g.start(*this, count, std::move(fn));
    g.wait();
  }

 private:
  void enqueue(std::function<void(int32_t)> task) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      q_.push(std::move(task));
    }
    cv_.notify_one();
  }
  void worker_loop(int32_t wid) {
    for (;;) {
      std::function<void(int32_t)> task;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return stop_ || !q_.empty(); });
        if (stop_ && q_.empty()) return;
        task = std::move(q_.front());
        q_.pop();
      }
      task(wid);
    }
  }
  int32_t n_ = 1;
  std::vector<std::thread> threads_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::queue<std::function<void(int32_t)>> q_;
  bool stop_ = false;
};

// 256-byte aligned byte offsets inside one pinned staging slot for Stage-21 v4 async H2D uploads.
struct Stage21SlotPinLayout {
  size_t off_dep2 = 0, off_kwave = 0, off_cgo = 0, off_sinh2 = 0;
  size_t off_cloc = 0, off_ca = 0, off_convmask = 0;
  size_t off_sbot = 0, off_frcoef = 0, off_lta = 0;
  size_t off_geom[4] = {}, off_tstate[4] = {};
  size_t off_wpt = 0, off_dirdis = 0, off_fzh = 0, off_fzp = 0, off_fzf = 0;
  size_t off_bpt_k0 = 0, off_bpt_vals = 0, off_cols = 0;
  size_t total_bytes = 0;
  int32_t np = 0, mdc = 0, msc = 0, ncols_dev = 0, max_bpts = 0;
  int32_t ntasks[4] = {};
  size_t sbot_count = 0, frcoef_count = 0, lta_count = 0;
  bool need_sprosd = false, need_wind = false, frozen_p_ok = false, use_sparse = false;

  static size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

  static Stage21SlotPinLayout build(const M1PosTables& base_tab, bool smem_tile, bool use_sparse, int32_t max_bpts) {
    Stage21SlotPinLayout L;
    L.np = base_tab.t.npoint;
    L.mdc = base_tab.t.mdc;
    L.msc = base_tab.t.msc;
    L.ncols_dev = base_tab.base.ncols_dev;
    L.sbot_count = base_tab.sbot.size();
    L.frcoef_count = base_tab.frcoef.size();
    L.lta_count = base_tab.lta_qtl2.size();
    L.need_sprosd = smem_tile && !base_tab.t.cloc.empty() && !base_tab.t.cgo_div_cloc.empty();
    L.need_wind = (base_tab.base.iwind != 0);
    L.frozen_p_ok = base_tab.forcing.frozen_p_ok;
    L.use_sparse = use_sparse;
    L.max_bpts = use_sparse ? max_bpts : 0;
    for (int s = 0; s < 4; ++s) L.ntasks[s] = static_cast<int32_t>(base_tab.t.level_geom[s].size());

    size_t cur = 0;
    auto take = [&](size_t bytes) -> size_t {
      const size_t o = cur;
      cur = align256(cur + bytes);
      return o;
    };
    const size_t unp = static_cast<size_t>(L.np), umdc = static_cast<size_t>(L.mdc), umsc = static_cast<size_t>(L.msc);
    const size_t nb = umdc * umsc;
    L.off_dep2 = take(unp * sizeof(real));
    L.off_kwave = take(unp * umsc * sizeof(real));
    L.off_cgo = take(unp * umsc * sizeof(real));
    L.off_sinh2 = take(unp * umsc * sizeof(real));
    if (L.need_sprosd) {
      L.off_cloc = take(unp * umsc * sizeof(real));
      L.off_ca = take(unp * umsc * sizeof(real));
    }
    L.off_convmask = take(unp);
    if (L.sbot_count > 0) L.off_sbot = take(L.sbot_count * sizeof(SbotEntry));
    if (L.frcoef_count > 0) L.off_frcoef = take(L.frcoef_count * sizeof(real));
    if (L.lta_count > 0) L.off_lta = take(L.lta_count * sizeof(real));
    for (int s = 0; s < 4; ++s) {
      L.off_geom[s] = take(static_cast<size_t>(L.ntasks[s]) * sizeof(TTaskGeom));
      L.off_tstate[s] = take(static_cast<size_t>(L.ntasks[s]) * sizeof(TTaskState));
    }
    if (L.need_wind) {
      L.off_wpt = take(unp * sizeof(M1PosWPoint));
      L.off_dirdis = take(unp * umdc * sizeof(real));
      if (L.frozen_p_ok) {
        L.off_fzh = take(unp * umsc * sizeof(real));
        L.off_fzp = take(unp * umsc * sizeof(real));
        L.off_fzf = take(unp * umsc * sizeof(real));
      }
    }
    if (L.use_sparse && L.max_bpts > 0) {
      L.off_bpt_k0 = take(static_cast<size_t>(L.max_bpts) * sizeof(int32_t));
      L.off_bpt_vals = take(static_cast<size_t>(L.max_bpts) * nb * sizeof(real));
    }
    L.off_cols = take(static_cast<size_t>(L.ncols_dev) * unp * sizeof(real));
    L.total_bytes = cur;
    return L;
  }
};

void stage21_pack_m1cols_raw(const M1PosInput& in0, const M1PosTables& base_tab, const float* compda, real* devcols) {
  const TInput& t = in0.t;
  const size_t np = static_cast<size_t>(t.mcgrd);
  const int32_t jcol[kNumCols] = {t.jhs, t.jubot, t.jpbot, t.jqb, t.jursel, t.jbiph};
  for (int32_t c = 0; c < kNumCols; ++c)
    std::memcpy(devcols + static_cast<size_t>(c) * np, compda + static_cast<size_t>(jcol[c] - 1) * np, np * sizeof(float));
  for (int32_t i = 0; i < base_tab.nextra; ++i)
    std::memcpy(devcols + static_cast<size_t>(kNumCols + i) * np, compda + static_cast<size_t>(base_tab.extra_j[i] - 1) * np,
                np * sizeof(float));
}

void stage21_pack_slot_to_pin(const Stage21SlotPinLayout& L, char* base, const M1PosTables& tab, const M1PosForcing* forcing,
                              const int32_t* bpt_k0, const float* bpt_vals, int32_t nbpt, const float* cols,
                              M1PosDepthSlotUpload* du, M1PosForcingUpload* fu, const int32_t** out_bpt_k0,
                              const real** out_bpt_vals, const real** out_cols) {
  const size_t unp = static_cast<size_t>(L.np), umdc = static_cast<size_t>(L.mdc), umsc = static_cast<size_t>(L.msc);
  const size_t nb = umdc * umsc;
  auto cp = [&](size_t off, const void* src, size_t nbytes) -> void* {
    void* dst = base + off;
    if (nbytes > 0 && src && dst) std::memcpy(dst, src, nbytes);
    return dst;
  };
  *du = M1PosDepthSlotUpload{};
  du->sched_token = tab.sched_token;
  du->npoint = L.np;
  du->mdc = L.mdc;
  du->msc = L.msc;
  du->ncols_dev = L.ncols_dev;
  du->max_sector_dirs = tab.t.max_sector_dirs;
  du->dep2 = static_cast<const real*>(cp(L.off_dep2, tab.dep2.data(), unp * sizeof(real)));
  du->kwave = static_cast<const real*>(cp(L.off_kwave, tab.t.kwave.data(), unp * umsc * sizeof(real)));
  du->cgo = static_cast<const real*>(cp(L.off_cgo, tab.t.cgo.data(), unp * umsc * sizeof(real)));
  du->sinh2 = static_cast<const real*>(cp(L.off_sinh2, tab.t.sinh2.data(), unp * umsc * sizeof(real)));
  if (L.need_sprosd) {
    du->cloc = static_cast<const real*>(cp(L.off_cloc, tab.t.cloc.data(), unp * umsc * sizeof(real)));
    du->cgo_div_cloc = static_cast<const real*>(cp(L.off_ca, tab.t.cgo_div_cloc.data(), unp * umsc * sizeof(real)));
  }
  du->conv_mask = static_cast<const uint8_t*>(cp(L.off_convmask, tab.t.conv_mask.data(), unp));
  du->sbot_count = L.sbot_count;
  if (L.sbot_count > 0) du->sbot = static_cast<const SbotEntry*>(cp(L.off_sbot, tab.sbot.data(), L.sbot_count * sizeof(SbotEntry)));
  du->frcoef_count = L.frcoef_count;
  if (L.frcoef_count > 0) du->frcoef = static_cast<const real*>(cp(L.off_frcoef, tab.frcoef.data(), L.frcoef_count * sizeof(real)));
  du->lta_count = L.lta_count;
  if (L.lta_count > 0) du->lta_qtl2 = static_cast<const real*>(cp(L.off_lta, tab.lta_qtl2.data(), L.lta_count * sizeof(real)));
  for (int s = 0; s < 4; ++s) {
    du->ntasks[s] = L.ntasks[s];
    const size_t nt = static_cast<size_t>(L.ntasks[s]);
    du->geom[s] = static_cast<const TTaskGeom*>(cp(L.off_geom[s], tab.t.level_geom[s].data(), nt * sizeof(TTaskGeom)));
    du->tstate[s] = static_cast<const TTaskState*>(cp(L.off_tstate[s], tab.t.level_state[s].data(), nt * sizeof(TTaskState)));
  }
  *fu = M1PosForcingUpload{};
  if (L.need_wind && forcing) {
    fu->wpt = static_cast<const M1PosWPoint*>(cp(L.off_wpt, forcing->wpt.data(), unp * sizeof(M1PosWPoint)));
    fu->dirdis = static_cast<const real*>(cp(L.off_dirdis, forcing->dirdis.data(), unp * umdc * sizeof(real)));
    if (L.frozen_p_ok) {
      fu->fz_halfp = static_cast<const real*>(cp(L.off_fzh, forcing->fz_halfp.data(), unp * umsc * sizeof(real)));
      fu->fz_f2pow = static_cast<const real*>(cp(L.off_fzp, forcing->fz_f2pow.data(), unp * umsc * sizeof(real)));
      fu->fz_fac2 = static_cast<const real*>(cp(L.off_fzf, forcing->fz_fac2.data(), unp * umsc * sizeof(real)));
    }
  }
  if (L.use_sparse && nbpt > 0) {
    *out_bpt_k0 = static_cast<const int32_t*>(cp(L.off_bpt_k0, bpt_k0, static_cast<size_t>(nbpt) * sizeof(int32_t)));
    *out_bpt_vals = static_cast<const real*>(cp(L.off_bpt_vals, bpt_vals, static_cast<size_t>(nbpt) * nb * sizeof(real)));
  } else {
    *out_bpt_k0 = nullptr;
    *out_bpt_vals = nullptr;
  }
  *out_cols = static_cast<const real*>(cp(L.off_cols, cols, static_cast<size_t>(L.ncols_dev) * unp * sizeof(real)));
}
}  // namespace

Server::Server(ServeOptions o) : opt_(std::move(o)) {
  std::random_device rd;
  token_key_ = (uint64_t(rd()) << 32) ^ uint64_t(rd()) ^ static_cast<uint64_t>(::getpid());
  batch_tmp_key_ = (uint64_t(rd()) << 32) ^ uint64_t(rd()) ^ (static_cast<uint64_t>(::getpid()) << 17);
}

Server::~Server() {
  release_all();
  for (BatchRoot& r : batch_roots_)
    if (r.fd >= 0) ::close(r.fd);
  batch_roots_.clear();
}
Server::P4Side::HostPin::~HostPin() { host_unpin(p); }
void Server::Stage21PinnedSlab::reset() {
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
  if (ptr) m1pos_cuda_host_free(ptr);
#endif
  ptr = nullptr;
  bytes = 0;
}
Server::Stage21PinnedSlab::~Stage21PinnedSlab() { reset(); }

void Server::release_all() {
  stage21_.clear();  // stream executors and ROI plans free their own device memory
  p4_.clear();  // executors and ROI plans free their own device memory; staging buffers are in owned_
  m1pos_.clear();
  plans_.clear();  // extractors free their own buffers
  for (void* p : owned_) dev_free(p);
  owned_.clear();
  parents_.clear();
  ingests_.clear();
}

Server::DevTxn::~DevTxn() {
  if (done_) return;
  for (auto it = a_.rbegin(); it != a_.rend(); ++it) dev_free(it->first);
}

std::string Server::DevTxn::alloc(void** p, size_t bytes) {
  *p = nullptr;
  const std::string e = dev_alloc(p, bytes);
  if (!e.empty()) {
    *p = nullptr;
    return e;
  }
  a_.emplace_back(*p, bytes);
  return "";
}

void Server::DevTxn::commit() {
  // reserve first: after this nothing below can fail half-way
  s_->owned_.reserve(s_->owned_.size() + a_.size());
  for (const auto& x : a_) {
    s_->owned_.push_back(x.first);
    ++s_->n_dev_allocs_;
    s_->dev_bytes_ += static_cast<int64_t>(x.second);
  }
  s_->n_dev_allocs_ += ext_allocs_;
  s_->dev_bytes_ += ext_bytes_;
  done_ = true;
}

std::string Server::init() {
  std::string why;
  const bool have = CudaExtractor::available(&why);
  if (opt_.backend == "cuda" && !have) return "cuda backend requested: " + why;
  cuda_ = (opt_.backend == "cuda" || opt_.backend == "auto") && have;
  if (opt_.backend != "auto" && opt_.backend != "cuda" && opt_.backend != "cpu") return "backend must be auto|cuda|cpu";
  if (cuda_) {
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
    // D-S21-SPEED: opt-in host wait mode of the CUDA context (SWG_SERVE_CUDA_SYNC=blocking|yield|spin; unset = the CUDA
    // default heuristic, which SPINS whenever the host has more logical CPUs than contexts). With several Stage-21
    // streams pinned to fewer cores (operational R4: streams=2 on 1 core) a spinning waiter steals the core from the
    // worker that builds the next hour's tables; "blocking" sleeps in the driver instead. Host scheduling only: no
    // kernel, launch order or value changes. Must precede context creation (the warm-up allocation below).
    if (const char* m = std::getenv("SWG_SERVE_CUDA_SYNC")) {
      const std::string ms(m);
      unsigned flag = 0u;
      if (ms == "blocking") flag = cudaDeviceScheduleBlockingSync;
      else if (ms == "yield") flag = cudaDeviceScheduleYield;
      else if (ms == "spin") flag = cudaDeviceScheduleSpin;
      else if (!ms.empty() && ms != "auto") return "SWG_SERVE_CUDA_SYNC must be auto|blocking|yield|spin";
      if (flag != 0u) {
        const cudaError_t ce = cudaSetDeviceFlags(flag);
        if (ce != cudaSuccess) return std::string("SWG_SERVE_CUDA_SYNC: cudaSetDeviceFlags: ") + cudaGetErrorString(ce);
        cuda_sync_ = ms;
      }
    }
#endif
    // warm the context now: the first job must not pay context creation (S1-style startup)
    DevTxn tx(this);
    void* p = nullptr;
    std::string e = tx.alloc(&p, 256);
    if (!e.empty()) return e;
    tx.commit();
  }
  for (const std::string& r : opt_.allow_roots) {
    const std::string e = fs_.add_root(r);
    if (!e.empty()) return e;
    char buf[PATH_MAX];
    if (!::realpath(r.c_str(), buf)) return "allow root does not exist: " + r;
    BatchRoot br;
    br.given = r;
    while (br.given.size() > 1 && br.given.back() == '/') br.given.pop_back();
    br.real = buf;
    br.fd = ::open(buf, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (br.fd < 0) return "cannot open allow root " + r + ": " + std::strerror(errno);
    batch_roots_.push_back(std::move(br));
  }
  return "";
}

std::string Server::open_confined_dir(const std::string& p, int* dirfd, std::string* leaf) const {
  *dirfd = -1;
  if (p.empty() || p[0] != '/' || p.size() > 4000 || p.find('\0') != std::string::npos) return "path must be absolute";
  const BatchRoot* best = nullptr;
  size_t blen = 0;
  for (const BatchRoot& r : batch_roots_) {
    for (const std::string* s : {&r.given, &r.real}) {
      const std::string pre = (*s == "/") ? std::string("/") : *s + "/";
      if (p.size() > pre.size() && p.compare(0, pre.size(), pre) == 0 && pre.size() > blen) {
        best = &r;
        blen = pre.size();
      }
    }
  }
  if (!best) return "path outside the allowed roots: " + p;
  std::vector<std::string> comp;
  size_t i = blen;
  while (i <= p.size()) {
    const size_t j = p.find('/', i);
    const size_t end = j == std::string::npos ? p.size() : j;
    comp.push_back(p.substr(i, end - i));
    if (j == std::string::npos) break;
    i = j + 1;
  }
  for (const std::string& c : comp)
    if (c.empty() || c == "." || c == ".." || c.size() > NAME_MAX) return "path must be normalised: " + p;
  int cur = ::fcntl(best->fd, F_DUPFD_CLOEXEC, 0);
  if (cur < 0) return "cannot use root of " + p + ": " + std::strerror(errno);
  for (size_t k = 0; k + 1 < comp.size(); ++k) {
    const int nf = ::openat(cur, comp[k].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (nf < 0) {
      const int errn = errno;
      ::close(cur);
      if (errn == ELOOP || errn == ENOTDIR)
        return "path component '" + comp[k] + "' is not a directory below the root (symlinks are not followed): " + p;
      return "path not reachable " + p + ": " + std::strerror(errn);
    }
    ::close(cur);
    cur = nf;
  }
  *leaf = comp.back();
  *dirfd = cur;
  return "";
}

std::string Server::resolve_output_key(const std::string& path, OutputKey* key) const {
  int dirfd = -1;
  std::string leaf;
  std::string e = open_confined_dir(path, &dirfd, &leaf);
  if (!e.empty()) return e;
  struct stat dst{};
  if (::fstat(dirfd, &dst) != 0) {
    const int errn = errno;
    ::close(dirfd);
    return "cannot stat directory of " + path + ": " + std::strerror(errn);
  }
  struct stat lst{};
  if (::fstatat(dirfd, leaf.c_str(), &lst, AT_SYMLINK_NOFOLLOW) == 0) {
    if (!S_ISREG(lst.st_mode)) {
      ::close(dirfd);
      return "output target exists and is not a regular file (symlinks are never followed): " + path;
    }
  } else if (errno != ENOENT) {
    const int errn = errno;
    ::close(dirfd);
    return "cannot stat " + path + ": " + std::strerror(errn);
  }
  ::close(dirfd);
  if (key) {
    key->dev = static_cast<uint64_t>(dst.st_dev);
    key->ino = static_cast<uint64_t>(dst.st_ino);
    key->leaf = std::move(leaf);
  }
  return "";
}

std::string Server::publish_batch_two_phase(const std::vector<PublishItem>& items, int32_t* committed_out) const {
  if (committed_out) *committed_out = 0;
  struct Staged {
    int dirfd = -1;
    std::string path, leaf, tmp;
    bool tmp_created = false;
    bool committed = false;
    ~Staged() {
      if (tmp_created && !committed && dirfd >= 0) ::unlinkat(dirfd, tmp.c_str(), 0);
      if (dirfd >= 0) ::close(dirfd);
    }
  };
  std::vector<std::unique_ptr<Staged>> staged;
  staged.reserve(items.size());
  std::set<OutputKey> seen;

  // Phase 3a: open every confined directory, check regular target, write & close EVERY temp file before renaming ANY.
  for (size_t i = 0; i < items.size(); ++i) {
    auto st = std::make_unique<Staged>();
    st->path = items[i].path;
    std::string e = open_confined_dir(items[i].path, &st->dirfd, &st->leaf);
    if (!e.empty()) return "publishing " + items[i].path + ": " + e;
    struct stat dst{};
    if (::fstat(st->dirfd, &dst) != 0)
      return "publishing " + items[i].path + ": cannot stat directory: " + std::strerror(errno);
    OutputKey key{static_cast<uint64_t>(dst.st_dev), static_cast<uint64_t>(dst.st_ino), st->leaf};
    if (!seen.insert(key).second)
      return "publishing " + items[i].path + ": duplicate canonical output path";
    struct stat lst{};
    if (::fstatat(st->dirfd, st->leaf.c_str(), &lst, AT_SYMLINK_NOFOLLOW) == 0) {
      if (!S_ISREG(lst.st_mode))
        return "publishing " + items[i].path + ": output target exists and is not a regular file (symlinks are never followed)";
    } else if (errno != ENOENT) {
      return "publishing " + items[i].path + ": cannot stat: " + std::strerror(errno);
    }

    int fd = -1;
    for (int attempt = 0; attempt < 8 && fd < 0; ++attempt) {
      uint64_t x = (++batch_tmp_ctr_) * 0x9E3779B97F4A7C15ull ^ batch_tmp_key_;
      x ^= x >> 31;
      x *= 0xBF58476D1CE4E5B9ull;
      x ^= x >> 29;
      char hx[24];
      std::snprintf(hx, sizeof hx, "%016llx", static_cast<unsigned long long>(x));
      st->tmp = "." + st->leaf.substr(0, 200) + ".swgtmp." + hx;
      fd = ::openat(st->dirfd, st->tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
      if (fd < 0 && errno != EEXIST)
        return "publishing " + items[i].path + ": cannot create temporary file: " + std::strerror(errno);
    }
    if (fd < 0) return "publishing " + items[i].path + ": cannot create unique temporary file";
    st->tmp_created = true;
    staged.push_back(std::move(st));

    const uint8_t* p = static_cast<const uint8_t*>(items[i].data);
    size_t put = 0;
    bool ok = true;
    int werr = 0;
    while (put < items[i].size) {
      const ssize_t w = ::write(fd, p + put, items[i].size - put);
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) {
        ok = false;
        werr = (w < 0) ? errno : EIO;
        break;
      }
      put += static_cast<size_t>(w);
    }
    if (::close(fd) != 0) {
      ok = false;
      if (werr == 0) werr = errno;
    }
    if (!ok)
      return "publishing " + items[i].path + ": write error: " + std::strerror(werr ? werr : EIO);
  }

  // Phase 3b: ALL temp files exist completely written on disk; commit via tight renameat loop.
  for (size_t i = 0; i < staged.size(); ++i) {
    Staged& s = *staged[i];
    if (::renameat(s.dirfd, s.tmp.c_str(), s.dirfd, s.leaf.c_str()) != 0) {
      return "publishing " + s.path + ": renameat failed after committing " + std::to_string(i) + " of " +
             std::to_string(staged.size()) + " files: " + std::strerror(errno);
    }
    s.committed = true;
    if (committed_out) *committed_out = static_cast<int32_t>(i + 1);
  }
  return "";
}

uint64_t Server::new_token() {
  // unique per process and unguessable across processes; never 0
  ++token_ctr_;
  uint64_t x = token_ctr_ * 0x9E3779B97F4A7C15ull ^ token_key_;
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  ++tokens_issued_;
  return x == 0 ? 1 : x;
}

std::string Server::read_payload(const JVal* spec, int64_t expect_bytes, std::vector<uint8_t>* data) {
  if (!spec || spec->t != JVal::kObj) return "payload must be an object {path, bytes, crc32}";
  std::string e = sub_keys_ok(*spec, {"path", "bytes", "crc32"});  // nested: no "op"/"id" either
  if (!e.empty()) return "payload: " + e;
  std::string path, crc;
  int64_t bytes = 0;
  if (!(e = get_str(*spec, "path", &path)).empty() || !(e = get_int(*spec, "bytes", &bytes, 1, opt_.max_file_bytes)).empty() ||
      !(e = get_str(*spec, "crc32", &crc)).empty())
    return "payload: " + e;
  if (crc.size() != 8 || crc.find_first_not_of("0123456789abcdef") != std::string::npos) return "payload: crc32 must be 8 lowercase hex digits";
  if (expect_bytes >= 0 && bytes != expect_bytes)
    return "payload: declared " + std::to_string(bytes) + " bytes, the request needs " + std::to_string(expect_bytes);
  // opened once (confined), sized on its descriptor, read only when the size is exactly the declared one
  if (!(e = fs_.read_all(path, bytes, data, bytes)).empty()) return "payload: " + e;
  if (hex32(crc32_update(0, data->data(), data->size())) != crc) return "payload: crc32 mismatch " + path;
  return "";
}

std::string Server::handle(const std::string& line) {
  const auto t0 = Clock::now();
  s21_failure_json_.clear();
  JVal r;
  std::string id = "null";
  std::string e = parse_json(line, &r);
  std::string body;
  if (e.empty() && r.t != JVal::kObj) e = "request must be a JSON object";
  if (e.empty()) {
    if (const JVal* x = r.get("id")) {
      if (x->t == JVal::kNum && x->n == std::floor(x->n) && std::fabs(x->n) < 9.0e15) id = num(x->n);
      else if (x->t == JVal::kStr && x->s.size() <= 128) id = json_quote(x->s);
      else e = "'id' must be an integer or a short string";
    }
  }
  std::string op;
  if (e.empty()) e = get_str(r, "op", &op);
  if (e.empty()) {
    ++jobs_;
    if (op == "hello") e = op_hello(r, &body);
    else if (op == "load_parent") e = op_load_parent(r, &body);
    else if (op == "load_state") e = op_load_state(r, &body);
    else if (op == "derive_state") e = op_derive_state(r, &body);
    else if (op == "plan") e = op_plan(r, &body);
    else if (op == "extract") e = op_extract(r, &body);
    else if (op == "ingest") e = op_ingest(r, &body);
    else if (op == "handoff") e = op_handoff(r, &body);
    else if (op == "load_m1pos") e = op_load_m1pos(r, &body);
    else if (op == "solve_m1pos") e = op_solve_m1pos(r, &body);
    else if (op == "stats") e = op_stats(r, &body);
    else if (op == "load_p4") e = op_load_p4(r, &body);
    else if (op == "run_p4") e = op_run_p4(r, &body);
    else if (op == "load_stage21") e = op_load_stage21(r, &body);
    else if (op == "run_stage21") e = op_run_stage21(r, &body);
    else if (op == "unload_stage21") e = op_unload_stage21(r, &body);
    else if (op == "check_stage21_masks") e = op_check_stage21_masks(r, &body);
#if defined(SWG_NEST_FAULT) && SWG_NEST_FAULT != 0
    else if (op == "fault_arm") e = op_fault_arm(r, &body);
#endif
    else if (op == "shutdown") {
      e = keys_ok(r, {});
      if (e.empty()) shutdown_ = true;
    } else e = "unknown op '" + op + "'";
  }
  if (!e.empty()) {
    ++errors_;
    std::string fj;
    fj.swap(s21_failure_json_);
    return "{\"id\":" + id + ",\"ok\":false,\"error\":" + json_quote(e) + fj + ",\"us\":" + num(us_since(t0)) + "}";
  }
  return "{\"id\":" + id + ",\"ok\":true" + body + ",\"us\":" + num(us_since(t0)) + "}";
}

std::string Server::op_hello(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {});
  if (!e.empty()) return e;
  *o = ",\"protocol\":\"swg-serve/1\",\"backend\":\"" + std::string(cuda_ ? "cuda" : "cpu") + "\",\"build\":" +
       json_quote(SWG_BUILD_ID) + ",\"oracle_exe_sha256\":" + json_quote(SWG_ORACLE_EXE_SHA256) +
       ",\"pid\":" + std::to_string(::getpid());
#if defined(SWG_NEST_MUTANT) && SWG_NEST_MUTANT != 0
  *o += ",\"mutant\":" + std::to_string(SWG_NEST_MUTANT);
#endif
#if defined(SWG_STAGE21_MUTANT) && SWG_STAGE21_MUTANT != 0
  if (const char* sm = stage21_mutant_name()) *o += ",\"stage21_mutant\":" + json_quote(sm);
#endif
  if (cuda_) {
    std::string name;
    int ma = 0, mi = 0;
    size_t fr = 0, to = 0;
    if (dev_info(&name, &ma, &mi, &fr, &to).empty())
      *o += ",\"device\":" + json_quote(name) + ",\"cc\":\"" + std::to_string(ma) + std::to_string(mi) + "\",\"vram_free\":" +
            std::to_string(fr) + ",\"vram_total\":" + std::to_string(to);
  }
  return "";
}

std::string Server::op_load_parent(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "capsule", "hotfile", "xoffs", "yoffs", "nautical", "slots"});
  if (!e.empty()) return e;
  std::string name, cap, hot;
  double xo = 0, yo = 0;
  bool naut = true;
  int64_t nslots = 2;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_str(r, "capsule", &cap)).empty() ||
      !(e = get_str(r, "hotfile", &hot)).empty() || !(e = get_num(r, "xoffs", &xo)).empty() ||
      !(e = get_num(r, "yoffs", &yo)).empty() || !(e = get_bool(r, "nautical", &naut)).empty() ||
      !(e = get_int(r, "slots", &nslots, 1, 16, false)).empty())
    return e;
  if (!name_ok(name)) return "bad name";
  if (parents_.count(name)) return "parent '" + name + "' exists";
  if (m1pos_.count(name)) return "name '" + name + "' collides with an m1pos case";
  const auto t0 = Clock::now();
  Parent p;
  std::vector<float> dep2;
  {
    std::vector<uint8_t> bytes;
    if (!(e = fs_.read_all(cap, opt_.max_file_bytes, &bytes)).empty()) return "capsule: " + e;
    if (!(e = parent_from_capsule_bytes(std::move(bytes), cap, &p.g, &dep2)).empty()) return e;
  }
  HotFile hf;
  {
    int fd = -1;
    int64_t size = 0;
    if (!(e = fs_.open_read(hot, &fd, &size)).empty()) return "hotfile: " + e;
    std::FILE* f = ::fdopen(fd, "rb");
    if (!f) {
      ::close(fd);
      return "hotfile: cannot read " + hot;
    }
    e = read_hotfile_fp(f, hot, p.g.mcgrd, &hf);
    std::fclose(f);
    if (!e.empty()) return e;
  }
  // READXY swanser.ftn:164-165: XOFFS = REAL(XTMP); BACKUP wrote XCGRID+XOFFS with exactly this REAL
  p.g.xoffs = static_cast<float>(xo);
  p.g.yoffs = static_cast<float>(yo);
  if (!(e = check_hotfile_binding(p.g, hf)).empty()) return e;
  if (!all_finite(hf.ac2.data(), hf.ac2.size()) || !all_finite(dep2.data(), dep2.size())) return "parent state has non-finite values";
  p.g.vertxt = hf.vertxt;
  p.g.projid = hf.projid;
  p.g.projnr = hf.projnr;
  p.g.bnaut = naut ? 1 : 0;
  p.nbin = int64_t(p.g.mdc) * p.g.msc;
  const double t_load = us_since(t0);
  const auto t1 = Clock::now();
  p.slots.resize(static_cast<size_t>(nslots));
  const size_t ab = hf.ac2.size() * 4, db = dep2.size() * 4;
  const uint32_t crc = crc32_update(0, hf.ac2.data(), ab);
  DevTxn tx(this);  // every slot or none: a failure (OOM) frees what this request allocated
  if (cuda_) {
    for (Slot& s : p.slots)
      if (!(e = tx.alloc(reinterpret_cast<void**>(&s.d_ac2), ab)).empty() ||
          !(e = tx.alloc(reinterpret_cast<void**>(&s.d_dep2), db)).empty())
        return e;
    if (!(e = dev_upload(p.slots[0].d_ac2, hf.ac2.data(), ab)).empty() || !(e = dev_upload(p.slots[0].d_dep2, dep2.data(), db)).empty())
      return e;
  } else {
    p.slots[0].h_ac2 = std::move(hf.ac2);
    p.slots[0].h_dep2 = std::move(dep2);
  }
  p.slots[0].filled = true;
  *o = ",\"parent\":" + json_quote(name) + ",\"mxc\":" + std::to_string(p.g.mxc) + ",\"myc\":" + std::to_string(p.g.myc) +
       ",\"mcgrd\":" + std::to_string(p.g.mcgrd) + ",\"mdc\":" + std::to_string(p.g.mdc) + ",\"msc\":" + std::to_string(p.g.msc) +
       ",\"slots\":" + std::to_string(nslots) + ",\"ac2_crc32\":\"" + hex32(crc) + "\",\"read_us\":" + num(t_load) +
       ",\"upload_us\":" + num(us_since(t1)) + ",\"hotfile_binding\":\"exact\"";
  parents_.emplace(name, std::move(p));
  tx.commit();
  return "";
}

std::string Server::op_load_state(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"parent", "slot", "ac2", "dep2"});
  if (!e.empty()) return e;
  std::string pn;
  int64_t slot = 0;
  if (!(e = get_str(r, "parent", &pn)).empty() || !(e = get_int(r, "slot", &slot, 0, 15)).empty()) return e;
  auto it = parents_.find(pn);
  if (it == parents_.end()) return "unknown parent '" + pn + "'";
  Parent& p = it->second;
  // A solver-owned parent (load_m1pos as_parent) is written ONLY by its own successful solve_m1pos: an external
  // write would publish state no solve produced (critic m1b-m1pos Pass 2 A2). Refused before any read or upload.
  if (p.m1pos_owner) return "parent '" + pn + "' is owned by an m1pos case: load_state refused";
  if (slot >= static_cast<int64_t>(p.slots.size())) return "slot out of range";
  std::vector<uint8_t> a, d;
  if (!(e = read_payload(r.get("ac2"), int64_t(p.g.mcgrd) * p.nbin * 4, &a)).empty()) return "ac2 " + e;
  if (!(e = read_payload(r.get("dep2"), int64_t(p.g.mcgrd) * 4, &d)).empty()) return "dep2 " + e;
  if (!all_finite(reinterpret_cast<const float*>(a.data()), a.size() / 4) || !all_finite(reinterpret_cast<const float*>(d.data()), d.size() / 4))
    return "state has non-finite values";
  Slot& s = p.slots[static_cast<size_t>(slot)];
  s.filled = false;
  if (cuda_) {
    if (!(e = dev_upload(s.d_ac2, a.data(), a.size())).empty() || !(e = dev_upload(s.d_dep2, d.data(), d.size())).empty()) return e;
  } else {
    s.h_ac2.assign(reinterpret_cast<const float*>(a.data()), reinterpret_cast<const float*>(a.data()) + a.size() / 4);
    s.h_dep2.assign(reinterpret_cast<const float*>(d.data()), reinterpret_cast<const float*>(d.data()) + d.size() / 4);
  }
  s.filled = true;
  *o = ",\"slot\":" + std::to_string(slot);
  return "";
}

std::string Server::op_derive_state(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"parent", "from", "to", "ac2_scale", "dep2_shift"});
  if (!e.empty()) return e;
  std::string pn;
  int64_t from = 0, to = 0;
  double sc = 1, sh = 0;
  if (!(e = get_str(r, "parent", &pn)).empty() || !(e = get_int(r, "from", &from, 0, 15)).empty() ||
      !(e = get_int(r, "to", &to, 0, 15)).empty() || !(e = get_num(r, "ac2_scale", &sc)).empty() ||
      !(e = get_num(r, "dep2_shift", &sh)).empty())
    return e;
  auto it = parents_.find(pn);
  if (it == parents_.end()) return "unknown parent '" + pn + "'";
  Parent& p = it->second;
  if (p.m1pos_owner) return "parent '" + pn + "' is owned by an m1pos case: derive_state refused";
  if (from >= static_cast<int64_t>(p.slots.size()) || to >= static_cast<int64_t>(p.slots.size())) return "slot out of range";
  if (from == to) return "from and to must differ";
  Slot &a = p.slots[static_cast<size_t>(from)], &b = p.slots[static_cast<size_t>(to)];
  if (!a.filled) return "source slot is empty";
  const float fs = static_cast<float>(sc), fd = static_cast<float>(sh);
  if (!std::isfinite(fs) || !std::isfinite(fd) || !(fs > 0.0f)) return "ac2_scale must be finite > 0, dep2_shift finite";
  const int64_t na = int64_t(p.g.mcgrd) * p.nbin, nd = p.g.mcgrd;
  const auto t0 = Clock::now();
  b.filled = false;
  if (cuda_) {
    if (!(e = dev_copy(b.d_ac2, a.d_ac2, static_cast<size_t>(na) * 4)).empty() ||
        !(e = dev_copy(b.d_dep2, a.d_dep2, static_cast<size_t>(nd) * 4)).empty() || !(e = dev_scale(b.d_ac2, na, fs)).empty() ||
        !(e = dev_add(b.d_dep2, nd, fd)).empty() || !(e = dev_sync()).empty())
      return e;
  } else {
    b.h_ac2.resize(static_cast<size_t>(na));
    b.h_dep2.resize(static_cast<size_t>(nd));
    for (int64_t i = 0; i < na; ++i) b.h_ac2[static_cast<size_t>(i)] = a.h_ac2[static_cast<size_t>(i)] * fs;
    for (int64_t i = 0; i < nd; ++i) b.h_dep2[static_cast<size_t>(i)] = a.h_dep2[static_cast<size_t>(i)] + fd;
  }
  b.filled = true;
  *o = ",\"slot\":" + std::to_string(to) + ",\"derive_us\":" + num(us_since(t0));
  return "";
}

std::string Server::op_plan(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "parent", "ngrid"});
  if (!e.empty()) return e;
  std::string name, pn;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_str(r, "parent", &pn)).empty()) return e;
  if (!name_ok(name)) return "bad name";
  if (plans_.count(name)) return "plan '" + name + "' exists";
  auto it = parents_.find(pn);
  if (it == parents_.end()) return "unknown parent '" + pn + "'";
  const JVal* ng = r.get("ngrid");
  if (!ng || ng->t != JVal::kObj) return "missing 'ngrid' object";
  if (!(e = keys_ok(*ng, {"xpn", "ypn", "alpn", "xlenn", "ylenn", "mxn", "myn"})).empty()) return "ngrid: " + e;
  NestGridSpec s;
  double a = 0, xl = 0, yl = 0;
  int64_t mx = 0, my = 0;
  if (!(e = get_num(*ng, "xpn", &s.xpn)).empty() || !(e = get_num(*ng, "ypn", &s.ypn)).empty() ||
      !(e = get_num(*ng, "alpn", &a)).empty() || !(e = get_num(*ng, "xlenn", &xl)).empty() ||
      !(e = get_num(*ng, "ylenn", &yl)).empty() || !(e = get_int(*ng, "mxn", &mx, 1, 1000000)).empty() ||
      !(e = get_int(*ng, "myn", &my, 1, 1000000)).empty())
    return "ngrid: " + e;
  s.alpn = static_cast<float>(a);
  s.xlenn = static_cast<float>(xl);
  s.ylenn = static_cast<float>(yl);
  s.mxn = static_cast<int32_t>(mx);
  s.myn = static_cast<int32_t>(my);
  PlanEntry pe;
  pe.parent = pn;
  if (!(e = build_plan(it->second.g, s, &pe.plan)).empty()) return e;
  const int64_t nbin = int64_t(pe.plan.mdc) * pe.plan.msc;
  pe.raw.resize(pe.plan.mip, nbin, !cuda_);  // the CUDA path keeps the values on the device
  DevTxn tx(this);  // the extractor frees its own buffers when pe dies (failure); counted only at commit
  if (cuda_) {
    pe.cx.reset(new CudaExtractor());
    if (!(e = pe.cx->prepare(pe.plan)).empty()) return e;
    if (!(e = tx.alloc(reinterpret_cast<void**>(&pe.out.d_rfac), static_cast<size_t>(pe.plan.mip) * 4)).empty()) return e;
    tx.count_external(6, pe.cx->bytes_device());
    pe.out.d_values = pe.cx->device().values;
    pe.out.d_status = pe.cx->device().status;
  }
  *o = ",\"plan\":" + json_quote(name) + ",\"mip\":" + std::to_string(pe.plan.mip) + ",\"static_exc\":" +
       std::to_string(pe.plan.n_static_exc) + ",\"static_nodata\":" + std::to_string(pe.plan.n_static_nodata) +
       ",\"device_bytes\":" + std::to_string(pe.cx ? pe.cx->bytes_device() + pe.plan.mip * 4 : 0);
  plans_.emplace(name, std::move(pe));
  tx.commit();
  return "";
}

std::string Server::op_extract(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"plan", "slot", "job"});
  if (!e.empty()) return e;
  std::string pn, job;
  int64_t slot = 0;
  if (!(e = get_str(r, "plan", &pn)).empty() || !(e = get_int(r, "slot", &slot, 0, 15)).empty() ||
      !(e = get_str(r, "job", &job, false)).empty())
    return e;
  auto it = plans_.find(pn);
  if (it == plans_.end()) return "unknown plan '" + pn + "'";
  PlanEntry& pe = it->second;
  Parent& p = parents_.at(pe.parent);
  if (slot >= static_cast<int64_t>(p.slots.size()) || !p.slots[static_cast<size_t>(slot)].filled) return "state slot empty";
  Slot& s = p.slots[static_cast<size_t>(slot)];
  // the previous boundary of this plan is overwritten: its token dies first (FINDINGS S13)
  pe.out.token = 0;
  pe.out.host_values = false;
  const auto t0 = Clock::now();
  double t_kernel = 0, t_head = 0;
  if (cuda_) {
    if (!(e = pe.cx->run(s.d_ac2, s.d_dep2)).empty() || !(e = pe.cx->sync()).empty()) return e;
    t_kernel = us_since(t0);
    const auto t1 = Clock::now();
    if (!(e = pe.cx->fetch_head(&pe.raw.status, &pe.raw.facout, &pe.raw.nonfinite)).empty()) return e;
    if (!(e = finalize_head(pe.plan, pe.raw.status, pe.raw.facout, pe.raw.nonfinite, &pe.out.host)).empty()) return e;
    // RFAC as the nest reads it goes back next to the device values (4 bytes per location)
    if (!(e = dev_upload(pe.out.d_rfac, pe.out.host.rfac.data(), pe.out.host.rfac.size() * 4)).empty()) return e;
    t_head = us_since(t1);
  } else {
    extract_cpu(pe.plan, s.h_ac2.data(), s.h_dep2.data(), &pe.raw);
    t_kernel = us_since(t0);
    const auto t1 = Clock::now();
    if (!(e = finalize(pe.plan, pe.raw, &pe.out.host)).empty()) return e;
    pe.out.host_values = true;
    t_head = us_since(t1);
  }
  int64_t nf = 0, nz = 0, nn = 0;
  for (int32_t st : pe.out.host.status) {
    if (st == kFactor) ++nf;
    else if (st == kZero) ++nz;
    else ++nn;
  }
  pe.out.token = new_token();
  pe.out.origin = "extract:" + pn + (job.empty() ? "" : ":" + job);
  ++pe.jobs;
  *o = ",\"token\":\"" + hex64(pe.out.token) + "\",\"factor\":" + std::to_string(nf) + ",\"zero\":" + std::to_string(nz) +
       ",\"nodata\":" + std::to_string(nn) + ",\"extract_us\":" + num(t_kernel) + ",\"finalize_us\":" + num(t_head) +
       ",\"resident\":" + (cuda_ ? "true" : "false");
  return "";
}

std::string Server::load_boundary_fresh(const JVal& src, NestBnd* b) {
  std::string e = keys_ok(src, {"ascii", "binary"});
  if (!e.empty()) return e;
  const JVal* a = src.get("ascii");
  const JVal* bi = src.get("binary");
  if ((a != nullptr) == (bi != nullptr)) return "exactly one of 'ascii' or 'binary' is required";
  if (a) {
    if (a->t != JVal::kObj) return "'ascii' must be an object {path}";
    if (!(e = keys_ok(*a, {"path"})).empty()) return "ascii: " + e;
    std::string path;
    if (!(e = get_str(*a, "path", &path)).empty()) return "ascii: " + e;
    std::vector<uint8_t> bytes;
    if (!(e = fs_.read_all(path, opt_.max_file_bytes, &bytes)).empty()) return "ascii: " + e;
    return read_ascii(std::string(bytes.begin(), bytes.end()), b);
  }
  std::vector<uint8_t> data;
  if (!(e = read_payload(bi, -1, &data)).empty()) return "binary " + e;
  return from_binary(data.data(), data.size(), b);
}

std::string Server::expect_ok(const JVal* ex, const NestBnd& b) const {
  if (!ex) return "";
  if (ex->t != JVal::kObj) return "'expect' must be an object";
  std::string e = keys_ok(*ex, {"n_loc", "msc", "mdc", "freq_hz", "dir_deg", "coord_kind", "dir_kind"});
  if (!e.empty()) return "expect: " + e;
  int64_t v = 0;
  if (ex->get("n_loc") && (!(e = get_int(*ex, "n_loc", &v, 1, kMaxLoc)).empty() || v != b.n_loc))
    return e.empty() ? "expect: n_loc mismatch (" + std::to_string(b.n_loc) + ")" : e;
  if (ex->get("msc") && (!(e = get_int(*ex, "msc", &v, 1, kMaxMsc)).empty() || v != b.msc))
    return e.empty() ? "expect: msc mismatch (" + std::to_string(b.msc) + ")" : e;
  if (ex->get("mdc") && (!(e = get_int(*ex, "mdc", &v, 1, kMaxMdc)).empty() || v != b.mdc))
    return e.empty() ? "expect: mdc mismatch (" + std::to_string(b.mdc) + ")" : e;
  if (ex->get("coord_kind") && (!(e = get_int(*ex, "coord_kind", &v, 0, 1)).empty() || v != b.coord_kind))
    return e.empty() ? "expect: coord_kind mismatch" : e;
  if (ex->get("dir_kind") && (!(e = get_int(*ex, "dir_kind", &v, 0, 1)).empty() || v != b.dir_kind))
    return e.empty() ? "expect: dir_kind mismatch" : e;
  auto arr = [&](const char* k, const std::vector<float>& have) -> std::string {
    const JVal* x = ex->get(k);
    if (!x) return "";
    if (x->t != JVal::kArr || x->a.size() != have.size()) return std::string("expect: ") + k + " length mismatch";
    for (size_t i = 0; i < have.size(); ++i)
      if (x->a[i].t != JVal::kNum || static_cast<float>(x->a[i].n) != have[i])
        return std::string("expect: ") + k + " mismatch at " + std::to_string(i + 1);
    return "";
  };
  if (!(e = arr("freq_hz", b.freq_hz)).empty()) return e;
  return arr("dir_deg", b.dir_deg);
}

std::string Server::op_ingest(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "ascii", "binary", "expect"});
  if (!e.empty()) return e;
  std::string name;
  if (!(e = get_str(r, "name", &name)).empty()) return e;
  if (!name_ok(name)) return "bad name";
  JVal src;
  src.t = JVal::kObj;
  if (const JVal* a = r.get("ascii")) src.o.emplace_back("ascii", *a);
  if (const JVal* b = r.get("binary")) src.o.emplace_back("binary", *b);
  const auto t0 = Clock::now();
  NestBnd b;
  if (!(e = load_boundary_fresh(src, &b)).empty()) return e;
  if (!(e = expect_ok(r.get("expect"), b)).empty()) return e;
  const double t_parse = us_since(t0);
  // everything is validated before anything is touched: a refused request leaves the slot (and the live
  // token it holds) as it was. The capacity rule is the same on both backends (protocol parity).
  const int64_t nv = static_cast<int64_t>(b.values.size());
  auto it = ingests_.find(name);
  if (it != ingests_.end() && (nv > it->second.cap_values || b.n_loc > it->second.cap_loc))
    return "ingest slot '" + name + "' was sized for a smaller boundary; use a new name";
  const auto t1 = Clock::now();
  if (it == ingests_.end()) {
    IngestEntry fresh;
    DevTxn tx(this);  // all three buffers or none
    if (cuda_) {
      Boundary& ob = fresh.out;
      if (!(e = tx.alloc(reinterpret_cast<void**>(&ob.d_values), static_cast<size_t>(nv) * 4)).empty() ||
          !(e = tx.alloc(reinterpret_cast<void**>(&ob.d_rfac), static_cast<size_t>(b.n_loc) * 4)).empty() ||
          !(e = tx.alloc(reinterpret_cast<void**>(&ob.d_status), static_cast<size_t>(b.n_loc) * 4)).empty())
        return e;
      if (!(e = dev_upload(ob.d_values, b.values.data(), b.values.size() * 4)).empty() ||
          !(e = dev_upload(ob.d_rfac, b.rfac.data(), b.rfac.size() * 4)).empty() ||
          !(e = dev_upload(ob.d_status, b.status.data(), b.status.size() * 4)).empty())
        return e;
    }
    fresh.cap_values = nv;
    fresh.cap_loc = b.n_loc;
    it = ingests_.emplace(name, std::move(fresh)).first;
    tx.commit();
  } else if (cuda_) {
    // the upload overwrites the device data the slot's token names: from here on that token dies
    IngestEntry& ie = it->second;
    ie.out.token = 0;
    if (!(e = dev_upload(ie.out.d_values, b.values.data(), b.values.size() * 4)).empty() ||
        !(e = dev_upload(ie.out.d_rfac, b.rfac.data(), b.rfac.size() * 4)).empty() ||
        !(e = dev_upload(ie.out.d_status, b.status.data(), b.status.size() * 4)).empty())
      return e;
  }
  IngestEntry& ie = it->second;
  ie.out.host = std::move(b);
  ie.out.host_values = true;
  ie.out.token = new_token();
  ie.out.origin = "ingest:" + name;
  *o = ",\"token\":\"" + hex64(ie.out.token) + "\",\"n_loc\":" + std::to_string(ie.out.host.n_loc) + ",\"msc\":" +
       std::to_string(ie.out.host.msc) + ",\"mdc\":" + std::to_string(ie.out.host.mdc) + ",\"parse_us\":" + num(t_parse) +
       ",\"upload_us\":" + num(us_since(t1)) + ",\"resident\":" + (cuda_ ? "true" : "false");
  return "";
}

std::string Server::boundary_host(Boundary* b, PlanEntry* pe) {
  if (b->host_values) return "";
  if (!pe) return "internal: boundary without values";
  b->host.values.resize(static_cast<size_t>(int64_t(b->host.n_loc) * b->host.nbin()));
  std::string e = dev_download(b->host.values.data(), b->d_values, b->host.values.size() * 4);
  if (!e.empty()) return e;
  b->host_values = true;
  const std::string ve = validate(b->host);
  if (!ve.empty()) return "device boundary invalid: " + ve;
  return "";
}

std::string Server::op_handoff(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"token", "expect", "fallback", "write_ascii", "write_binary", "digest"});
  if (!e.empty()) return e;
  std::string tok, wa, wb;
  bool dig = false;
  if (!(e = get_str(r, "token", &tok)).empty() || !(e = get_str(r, "write_ascii", &wa, false)).empty() ||
      !(e = get_str(r, "write_binary", &wb, false)).empty() || !(e = get_bool(r, "digest", &dig, false)).empty())
    return e;
  if (tok.size() != 16 || tok.find_first_not_of("0123456789abcdef") != std::string::npos) return "token must be 16 lowercase hex digits";
  if (!wa.empty() && !(e = fs_.check_write(wa)).empty()) return e;
  if (!wb.empty() && !(e = fs_.check_write(wb)).empty()) return e;
  const uint64_t t = std::strtoull(tok.c_str(), nullptr, 16);
  Boundary* hit = nullptr;
  PlanEntry* hit_plan = nullptr;
  for (auto& kv : plans_)
    if (t != 0 && kv.second.out.token == t) {
      hit = &kv.second.out;
      hit_plan = &kv.second;
    }
  for (auto& kv : ingests_)
    if (t != 0 && kv.second.out.token == t) hit = &kv.second.out;
  Boundary fresh;
  std::string source = "token";
  const bool by_token = hit != nullptr;
  if (!hit) {
    ++stale_tokens_;
    const JVal* fb = r.get("fallback");
    if (!fb) return "stale or unknown token (no fallback given; a token is valid for one consumer)";
    if (fb->t != JVal::kObj) return "'fallback' must be an object";
    if (!(e = load_boundary_fresh(*fb, &fresh.host)).empty()) return "fallback: " + e;
    fresh.host_values = true;
    hit = &fresh;
    source = "fallback";
    ++fallbacks_;
  }
  if (!(e = expect_ok(r.get("expect"), hit->host)).empty()) return e;
  const auto t0 = Clock::now();
  if (dig || !wa.empty() || !wb.empty()) {
    if (!(e = boundary_host(hit, hit_plan)).empty()) return e;
  }
  const double t_fetch = us_since(t0);
  *o = ",\"source\":\"" + source + "\",\"origin\":" + json_quote(hit->origin.empty() ? source : hit->origin) +
       ",\"n_loc\":" + std::to_string(hit->host.n_loc) + ",\"msc\":" + std::to_string(hit->host.msc) + ",\"mdc\":" +
       std::to_string(hit->host.mdc) + ",\"resident\":" + ((cuda_ && source == "token") ? "true" : "false");
  if (dig) {
    uint32_t c = 0;
    if (!(e = digest(hit->host, &c)).empty()) return e;
    *o += ",\"digest\":\"" + hex32(c) + "\"";
  }
  if (!wb.empty()) {
    std::vector<uint8_t> bin;
    if (!(e = to_binary(hit->host, &bin)).empty() || !(e = fs_.write_atomic(wb, bin.data(), bin.size())).empty()) return e;
    *o += ",\"binary_bytes\":" + std::to_string(bin.size()) + ",\"binary_crc32\":\"" + hex32(crc32_update(0, bin.data(), bin.size())) + "\"";
  }
  if (!wa.empty()) {
    std::string text;
    if (!(e = write_ascii(hit->host, &text)).empty() || !(e = fs_.write_atomic(wa, text.data(), text.size())).empty()) return e;
    *o += ",\"ascii_bytes\":" + std::to_string(text.size()) + ",\"ascii_crc32\":\"" + hex32(crc32_update(0, text.data(), text.size())) + "\"";
  }
  *o += ",\"fetch_us\":" + num(t_fetch);
  if (by_token) {  // one consumer; consumed only by a handoff that succeeded
    hit->token = 0;
    ++tokens_consumed_;
  }
  return "";
}

// Feature gate of one M1-POS capsule, shared by load_m1pos and load_p4 / run_p4 (lane m2-p4-operational refactor,
// behaviour unchanged).
std::string admit_m1pos_capsule(const Capsule& cap, std::string* admission) {
  // Feature gate: exactly the hosted admission (abi.cpp swg_create → evaluate_gate over the rank-0
  // integer/logical options + SLOT1.ZERO). Release targets have no hooks provider → gpu-validated only.
  {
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
    const bool lane_mode = validation_hooks(&vh) && vh.admit_implemented;
    const GateVerdict gv = evaluate_gate(MapOptions(iopt), lane_mode ? FeatureStatus::GpuImplemented : FeatureStatus::GpuValidated);
    if (!gv.gpu_admitted) return "feature gate refused the case: " + gv.reason;
    *admission = lane_mode ? "gpu-implemented" : "gpu-validated";
  }
  return "";
}

std::string Server::op_load_m1pos(const JVal& r, std::string* o) {
  // No physics override keys (xoffs/yoffs/cdcap/tcoll): unknown keys are refused, the effective capsule
  // values are echoed in the reply (critic m1b-m1pos A2).
  std::string e = keys_ok(r, {"name", "capsule", "as_parent", "nautical", "executor", "mapping"});
  if (!e.empty()) return e;
  std::string name, cap_path, executor = cuda_ ? "queue" : "levels", mapping = "cta";
  bool as_parent = false, naut = true;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_str(r, "capsule", &cap_path)).empty() ||
      !(e = get_bool(r, "as_parent", &as_parent, false)).empty() || !(e = get_bool(r, "nautical", &naut, false)).empty() ||
      !(e = get_str(r, "executor", &executor, false)).empty() || !(e = get_str(r, "mapping", &mapping, false)).empty())
    return e;
  if (!name_ok(name)) return "bad name";
  if (m1pos_.count(name)) return "m1pos case '" + name + "' exists";
  if (parents_.count(name)) return "name '" + name + "' collides with an existing parent";

  const auto t0 = Clock::now();
  std::vector<uint8_t> bytes;
  if (!(e = fs_.read_all(cap_path, opt_.max_file_bytes, &bytes)).empty()) return "capsule: " + e;
  auto ent = std::make_unique<M1PosEntry>();
  std::string err;
  if (!ent->cap.parse(bytes, &err)) return "capsule: " + err;
  if (!(e = admit_m1pos_capsule(ent->cap, &ent->admission)).empty()) return e;
  if (!load_m1pos_input(CapsuleSource(ent->cap), &ent->in, &err)) return err;
  if (!m1pos_admissible(ent->in, &err)) return err;
  if (ent->in.t.nstatc != 0 || ent->in.t.dyndep != 0 || ent->in.t.propsc == 3)
    return "swg-serve requires a stationary capsule (NSTATC == 0, DYNDEP == 0, PROPSC != 3)";
  M1PosBuildOptions bopt;
  if (!build_m1pos_tables(ent->in, bopt, &ent->tab, &err)) return err;

  const std::string be = cuda_ ? "cuda" : "cpu";
  ent->exec = make_m1pos_exec(be, ent->tab.mode, false, &err);
  if (!ent->exec) return err;
  TExecSpec spec;
  spec.ncase = 1;
  spec.tab = &ent->tab.t;
  spec.spcsig = ent->in.t.spcsig;
  spec.ac1 = false;
  spec.executor = executor;
  spec.mapping = mapping;
  spec.budget_bytes = m1pos_budget_bytes(
      1, 1, ent->in.t.mcgrd, ent->in.t.mdc, ent->in.t.msc, ent->tab.base.ncols_dev, ent->tab.ws_reals, ent->tab.t.max_width,
      !ent->tab.sbot.empty(), !ent->tab.coslat.empty(), ent->tab.base.iwind != 0, ent->tab.forcing.frozen_p_ok, ent->tab.base.itriad,
      ent->tab.base.triad.msc4d, static_cast<int32_t>(ent->tab.af11.size()), false, ent->tab.has_dyndep_itfre, ent->tab.has_sl, 1,
      ent->tab.base.iquad, ent->tab.xnl_plan_bytes);
  M1PosExecOptions eopt;
  eopt.canary = kM1CanaryNone;
  eopt.frozen_p = true;
  eopt.adddis_path = kM1AdddisPathAuto;
  eopt.nforcing = 1;
  if (!ent->exec->create_m1pos(spec, ent->tab, eopt, &err)) return err;

  const TInput& t = ent->in.t;
  const size_t n_ac2 = static_cast<size_t>(t.mcgrd) * static_cast<size_t>(t.nbins());
  const size_t n_compda = static_cast<size_t>(t.mcgrd) * static_cast<size_t>(t.mcmvar);
  ent->base_ac2.assign(t.ac2, t.ac2 + n_ac2);
  ent->base_compda.assign(t.compda, t.compda + n_compda);
  ent->work_ac2.resize(n_ac2);
  ent->work_compda.resize(n_compda);
  ent->work_cols.resize(static_cast<size_t>(ent->tab.base.ncols_dev) * static_cast<size_t>(t.mcgrd));

  // Populate NestInGrid metadata for nest-side boundary ingestion (RESPEC/CHGBAS/SINTRP/SWBCPT)
  float rho = 1025.f, dnorth = 90.f;
  int32_t jhsibc = 1;
  if (const Entry* er = ent->cap.find("RHO"); er && er->bytes == 4) std::memcpy(&rho, er->data, 4);
  if (const Entry* ed = ent->cap.find("DNORTH"); ed && ed->bytes == 4) std::memcpy(&dnorth, ed->data, 4);
  if (const Entry* ej = ent->cap.find("JHSIBC"); ej && ej->bytes == 4) std::memcpy(&jhsibc, ej->data, 4);
  NestInGrid& ng = ent->nest_grid;
  ng.mxc = t.mxc;
  ng.myc = t.myc;
  ng.mcgrd = t.mcgrd;
  ng.mdc = t.mdc;
  ng.msc = t.msc;
  ng.kspher = t.kspher;
  ng.fulcir = t.fulcir;
  ng.jhsibc = jhsibc;
  ng.pi = t.pi;
  ng.rho = rho;
  ng.grav = t.grav;
  ng.ddir = t.ddir;
  ng.frintf = t.frintf;
  ng.dnorth = dnorth;
  ng.xoffs = ent->in.have_xoffs ? ent->in.xoffs : 0.f;
  ng.yoffs = ent->in.have_yoffs ? ent->in.yoffs : 0.f;
  ng.pwtail1 = t.pwtail[0];
  ng.kgrpnt = t.kgrpnt;
  ng.xcgrid = t.xcgrid;
  ng.ycgrid = t.ycgrid;
  ng.spcsig = t.spcsig;
  ng.spcdir = t.spcdir;
  ent->is_parent = as_parent;

  DevTxn tx(this);
  if (as_parent) {
    Parent p;
    std::vector<float> dep2;
    if (!(e = parent_from_capsule_bytes(std::move(bytes), cap_path, &p.g, &dep2)).empty()) return e;
    p.g.xoffs = ng.xoffs;
    p.g.yoffs = ng.yoffs;
    p.g.bnaut = naut ? 1 : 0;
    p.g.vertxt = "41.51";
    p.nbin = int64_t(p.g.mdc) * p.g.msc;
    p.slots.resize(1);
    const size_t ab = n_ac2 * 4, db = dep2.size() * 4;
    if (cuda_) {
      if (!(e = tx.alloc(reinterpret_cast<void**>(&p.slots[0].d_ac2), ab)).empty() ||
          !(e = tx.alloc(reinterpret_cast<void**>(&p.slots[0].d_dep2), db)).empty() ||
          !(e = dev_upload(p.slots[0].d_ac2, ent->base_ac2.data(), ab)).empty() ||
          !(e = dev_upload(p.slots[0].d_dep2, dep2.data(), db)).empty())
        return e;
    } else {
      p.slots[0].h_ac2 = ent->base_ac2;
      p.slots[0].h_dep2 = std::move(dep2);
    }
    p.slots[0].filled = false;  // empty until the first successful solve_m1pos uploads solved state
    p.m1pos_owner = ent.get();
    parents_.emplace(name, std::move(p));
  }
  const TExecReport rep = ent->exec->report();
  if (cuda_) tx.count_external(1, static_cast<int64_t>(rep.arena_bytes));
  *o = ",\"name\":" + json_quote(name) + ",\"mcgrd\":" + std::to_string(t.mcgrd) + ",\"mdc\":" + std::to_string(t.mdc) +
       ",\"msc\":" + std::to_string(t.msc) + ",\"arena_bytes\":" + std::to_string(rep.arena_bytes) +
       ",\"load_us\":" + num(us_since(t0)) + ",\"admission\":\"" + ent->admission + "\",\"as_parent\":" +
       (as_parent ? "true" : "false") + ",\"effective\":{\"xoffs\":" +
       (ent->in.have_xoffs ? num9(ent->in.xoffs) : std::string("null")) + ",\"yoffs\":" +
       (ent->in.have_yoffs ? num9(ent->in.yoffs) : std::string("null")) + ",\"cdcap\":" +
       (ent->in.have_cdcap ? num9(ent->in.cdcap) : std::string("null")) + ",\"tcoll\":" +
       (ent->in.have_tcoll ? std::to_string(ent->in.tcoll) : std::string("null")) + "}";
  m1pos_.emplace(name, std::move(ent));
  tx.commit();
  return "";
}

std::string Server::op_solve_m1pos(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "extract_plan", "apply_token", "closed", "job"});
  if (!e.empty()) return e;
  std::string name, extract_plan, apply_tok, job;
  bool closed = true;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_str(r, "extract_plan", &extract_plan, false)).empty() ||
      !(e = get_str(r, "apply_token", &apply_tok, false)).empty() || !(e = get_bool(r, "closed", &closed, false)).empty() ||
      !(e = get_str(r, "job", &job, false)).empty())
    return e;
  auto it = m1pos_.find(name);
  if (it == m1pos_.end()) return "unknown m1pos case '" + name + "'";
  M1PosEntry& ent = *it->second;

  PlanEntry* pe = nullptr;
  if (!extract_plan.empty()) {
    auto pit = plans_.find(extract_plan);
    if (pit == plans_.end()) return "unknown plan '" + extract_plan + "'";
    if (pit->second.parent != name) return "plan '" + extract_plan + "' belongs to parent '" + pit->second.parent + "', not '" + name + "'";
    pe = &pit->second;
    // bind plan ↔ m1pos case by identity and size BEFORE any token consumption or device write
    if (!ent.is_parent) return "m1pos case '" + name + "' was not loaded as_parent";
    auto par = parents_.find(name);
    if (par == parents_.end() || par->second.m1pos_owner != static_cast<const void*>(&ent))
      return "parent '" + name + "' is not owned by m1pos case '" + name + "'";
    const Parent& pp = par->second;
    const TInput& ti = ent.in.t;
    if (pp.slots.empty() || pp.g.mcgrd != ti.mcgrd || pp.g.mdc != ti.mdc || pp.g.msc != ti.msc ||
        pp.nbin != int64_t(ti.mdc) * ti.msc ||
        static_cast<size_t>(pp.g.mcgrd) * static_cast<size_t>(pp.nbin) != ent.base_ac2.size())
      return "parent '" + name + "' slot geometry does not match m1pos case '" + name + "'";
  }

  Boundary* bhit = nullptr;
  PlanEntry* bplan = nullptr;
  if (!apply_tok.empty()) {
    if (apply_tok.size() != 16 || apply_tok.find_first_not_of("0123456789abcdef") != std::string::npos)
      return "apply_token must be 16 lowercase hex digits";
    const uint64_t tok = std::strtoull(apply_tok.c_str(), nullptr, 16);
    for (auto& kv : plans_)
      if (tok != 0 && kv.second.out.token == tok) {
        bhit = &kv.second.out;
        bplan = &kv.second;
      }
    for (auto& kv : ingests_)
      if (tok != 0 && kv.second.out.token == tok) bhit = &kv.second.out;
    if (!bhit) {
      ++stale_tokens_;
      return "stale or unknown apply_token";
    }
  }

  // The published parent slot stays intact through every validation and through a refused or failed solve
  // (critic m1b-m1pos Pass 2 A2): it is emptied only when its storage is overwritten (pe branch below) or when
  // a SUCCESSFUL solve that does not upload makes it stale (after the solve).
  // Prepare fresh initial AC2 & COMPDA (optionally injecting in-memory NestBnd before solve — ZERO disk I/O!)
  ent.work_ac2 = ent.base_ac2;
  ent.work_compda = ent.base_compda;
  double t_nest_in = 0.0;
  int32_t bnd_written = 0;
  if (bhit) {
    const auto tn0 = Clock::now();
    if (!(e = boundary_host(bhit, bplan)).empty()) return e;
    const int32_t* bgp = ent.in.t.have_bgridp ? ent.in.t.bgridp : nullptr;
    const int32_t nbgp = ent.in.t.have_bgridp ? ent.in.t.nbgrpt : 0;
    if (!(e = apply_nest_bnd(ent.nest_grid, bhit->host, closed, bgp, nbgp, ent.work_ac2.data(), ent.work_compda.data(), &bnd_written)).empty())
      return e;
    bhit->token = 0;
    ++tokens_consumed_;
    t_nest_in = us_since(tn0);
  }

  const auto ts0 = Clock::now();
  M1PosSolveConfig cfg;
  M1PosSolver solver(ent.in, ent.tab, ent.exec.get(), cfg, 1);
  solver.pack_m1cols(ent.work_compda.data(), ent.work_cols.data());
  std::string err;
  if (!ent.exec->upload_state(0, ent.work_ac2.data(), nullptr, &err) ||
      !ent.exec->upload_m1cols(0, ent.work_cols.data(), &err) ||
      !ent.exec->reset_counters(&err) ||
      !solver.begin(&err) || !solver.run(&err) ||
      !ent.exec->download_state(0, ent.work_ac2.data(), nullptr, nullptr, &err) ||
      !ent.exec->download_m1cols(0, ent.work_cols.data(), &err))
    return err;
  // review m6-fullphys-speed B1 (lane m2-post29-debt): a failed materialize (e.g. the DELHS/DELTM D2H) leaves work_compda
  // at the pre-solve input; fail the request before any slot, token or CRC is published from it.
  if (!solver.materialize(0, ent.work_cols.data(), solver.iters_begun(0), solver.iters_done(0), ent.work_compda.data(), &err))
    return "m1pos materialize failed (no state published): " + (err.empty() ? std::string("unknown error") : err);
  const double t_solve = us_since(ts0);
  if (ent.is_parent && !pe) {  // a successful solve without upload: the published slot no longer is this case's latest state
    auto par = parents_.find(name);
    if (par != parents_.end() && par->second.m1pos_owner == static_cast<const void*>(&ent) && !par->second.slots.empty())
      par->second.slots[0].filled = false;
  }

  const auto& lg = solver.log(0);
  const float last_acc = lg.empty() ? 0.f : lg.back().accur;
  const size_t np = static_cast<size_t>(ent.in.t.mcgrd);
  const float* hs_col = ent.work_compda.data() + static_cast<size_t>(ent.in.t.jhs - 1) * np;
  const uint32_t hs_crc = crc32_update(0, hs_col, np * sizeof(float));
  const uint32_t ac2_crc = crc32_update(0, ent.work_ac2.data(), ent.work_ac2.size() * sizeof(float));

  double t_ext = 0.0;
  std::string tok_hex;
  if (pe) {
    const auto te0 = Clock::now();
    Parent& p = parents_.at(name);
    Slot& s = p.slots[0];
    pe->out.token = 0;
    pe->out.host_values = false;
    s.filled = false;  // its storage is overwritten now: filled again only once the new solved state is in it
    if (cuda_) {
      if (!(e = dev_upload(s.d_ac2, ent.work_ac2.data(), ent.work_ac2.size() * sizeof(float))).empty()) return e;
      s.filled = true;
      if (!(e = pe->cx->run(s.d_ac2, s.d_dep2)).empty() || !(e = pe->cx->sync()).empty() ||
          !(e = pe->cx->fetch_head(&pe->raw.status, &pe->raw.facout, &pe->raw.nonfinite)).empty() ||
          !(e = finalize_head(pe->plan, pe->raw.status, pe->raw.facout, pe->raw.nonfinite, &pe->out.host)).empty() ||
          !(e = dev_upload(pe->out.d_rfac, pe->out.host.rfac.data(), pe->out.host.rfac.size() * 4)).empty())
        return e;
    } else {
      s.h_ac2 = ent.work_ac2;
      s.filled = true;
      extract_cpu(pe->plan, s.h_ac2.data(), s.h_dep2.data(), &pe->raw);
      if (!(e = finalize(pe->plan, pe->raw, &pe->out.host)).empty()) return e;
      pe->out.host_values = true;
    }
    pe->out.token = new_token();
    pe->out.origin = "m1pos_extract:" + extract_plan + (job.empty() ? "" : ":" + job);
    ++pe->jobs;
    tok_hex = hex64(pe->out.token);
    t_ext = us_since(te0);
  }

  *o = ",\"name\":" + json_quote(name) + ",\"iterations\":" + std::to_string(lg.size()) + ",\"accur\":" + num(last_acc) +
       ",\"hs_crc32\":\"" + hex32(hs_crc) + "\",\"ac2_crc32\":\"" + hex32(ac2_crc) + "\",\"solve_us\":" + num(t_solve) +
       ",\"nest_in_us\":" + num(t_nest_in) + ",\"bnd_written\":" + std::to_string(bnd_written) +
       ",\"admission\":\"" + ent.admission + "\"";
  if (!tok_hex.empty()) *o += ",\"token\":\"" + tok_hex + "\",\"extract_us\":" + num(t_ext);
  return "";
}

// ---- lane m2-p4-operational: operational P4 (batched multi-forcing parent → nest, ROI MAT-5 outputs) ----------------

namespace {

std::string get_str_list(const JVal& r, const char* k, std::vector<std::string>* v, bool required,
                         size_t max_len = static_cast<size_t>(kP4MaxBatch)) {
  const JVal* x = r.get(k);
  if (!x) return required ? std::string("missing '") + k + "'" : "";
  if (x->t != JVal::kArr) return std::string("'") + k + "' must be an array of strings";
  if (x->a.empty() || x->a.size() > max_len)
    return std::string("'") + k + "' must hold 1.." + std::to_string(max_len) + " strings";
  v->clear();
  for (const JVal& s : x->a) {
    if (s.t != JVal::kStr || s.s.empty() || s.s.size() > 4096) return std::string("'") + k + "' entries must be non-empty strings";
    v->push_back(s.s);
  }
  return "";
}

// NestInGrid of a nest case (RESPEC/CHGBAS/SINTRP/SWBCPT inputs), exactly the fields op_load_m1pos fills
void fill_nest_grid(const M1PosInput& in, const Capsule& cap, NestInGrid* ng) {
  const TInput& t = in.t;
  float rho = 1025.f, dnorth = 90.f;
  int32_t jhsibc = 1;
  if (const Entry* er = cap.find("RHO"); er && er->bytes == 4) std::memcpy(&rho, er->data, 4);
  if (const Entry* ed = cap.find("DNORTH"); ed && ed->bytes == 4) std::memcpy(&dnorth, ed->data, 4);
  if (const Entry* ej = cap.find("JHSIBC"); ej && ej->bytes == 4) std::memcpy(&jhsibc, ej->data, 4);
  ng->mxc = t.mxc;
  ng->myc = t.myc;
  ng->mcgrd = t.mcgrd;
  ng->mdc = t.mdc;
  ng->msc = t.msc;
  ng->kspher = t.kspher;
  ng->fulcir = t.fulcir;
  ng->jhsibc = jhsibc;
  ng->pi = t.pi;
  ng->rho = rho;
  ng->grav = t.grav;
  ng->ddir = t.ddir;
  ng->frintf = t.frintf;
  ng->dnorth = dnorth;
  ng->xoffs = in.have_xoffs ? in.xoffs : 0.f;
  ng->yoffs = in.have_yoffs ? in.yoffs : 0.f;
  ng->pwtail1 = t.pwtail[0];
  ng->kgrpnt = t.kgrpnt;
  ng->xcgrid = t.xcgrid;
  ng->ycgrid = t.ycgrid;
  ng->spcsig = t.spcsig;
  ng->spcdir = t.spcdir;
}

uint32_t bnd_crc(const NestBnd& b) {
  uint32_t c = crc32_update(0, b.status.data(), b.status.size() * sizeof(int32_t));
  c = crc32_update(c, b.rfac.data(), b.rfac.size() * sizeof(float));
  return crc32_update(c, b.values.data(), b.values.size() * sizeof(float));
}

// COMPDA columns a P4 solve reads or writes (1-based, > 1): a forcing column that may differ between the capsules of
// a batch must alias none of them (lane m2-p4-operational, critic Phase-1 A1)
std::set<int32_t> p4_solve_cols(const M1PosInput& in) {
  const TInput& t = in.t;
  std::set<int32_t> s;
  for (int32_t j : {t.jdp1, t.jdp2, t.jhs, t.jubot, t.jpbot, t.jqb, t.jursel, t.jbiph, t.jdhs, t.jdtm, in.jaice2})
    if (j > 1) s.insert(j);
  for (int32_t i = 0; i < kM1NumTargets; ++i)
    if (in.jtgt[i] > 1) s.insert(in.jtgt[i]);
  if (in.have_jfrc2 && in.jfrc2 > 1) s.insert(in.jfrc2);
  if (in.have_jfrc3 && in.jfrc3 > 1) s.insert(in.jfrc3);
  for (int32_t j : t.zero_cols)
    if (j > 1) s.insert(j);
  return s;
}

}  // namespace

std::string Server::p4_side_bind(const P4Side& sd, bool nest, const std::vector<std::string>& paths, std::vector<P4Case>* out) {
  const TInput& t0 = sd.in0.t;
  const size_t n_ac2 = static_cast<size_t>(t0.mcgrd) * static_cast<size_t>(t0.nbins());
  const size_t n_compda = static_cast<size_t>(t0.mcgrd) * static_cast<size_t>(t0.mcmvar);
  CapsuleDiffPolicy pol;
  pol.free_entries = {"AC2", "U10", "WDIC"};
  pol.free_compda_cols = sd.free_cols;
  std::shared_ptr<const std::vector<float>> base_ac2, base_compda;  // shared copies of case-0-equal initial state
  std::vector<P4Case> v;
  v.reserve(paths.size());
  std::string e, err;
  for (size_t i = 0; i < paths.size(); ++i) {
    const std::string what = std::string(nest ? "nest" : "parent") + " capsule " + std::to_string(i) + ": ";
    std::vector<uint8_t> bytes;
    if (!(e = fs_.read_all(paths[i], opt_.max_file_bytes, &bytes)).empty()) return what + e;
    Capsule cap;
    if (!cap.parse(std::move(bytes), &err)) return what + err;
    std::string adm;
    if (!(e = admit_m1pos_capsule(cap, &adm)).empty()) return what + e;
    if (adm != sd.admission) return what + "admitted at " + adm + ", the batch at " + sd.admission;
    if (!(e = capsule_batch_diff(*sd.cap0, cap, pol)).empty()) return what + "not a distinct forcing of case 0: " + e;
    M1PosInput in;
    if (!load_m1pos_input(CapsuleSource(cap), &in, &err)) return what + err;
    if (!m1pos_admissible(in, &err)) return what + err;
    if (in.t.nstatc != 0 || in.t.dyndep != 0 || in.t.propsc == 3 || in.t.icond == 4)
      return what + "swg-serve load_p4 requires a stationary cold-start capsule (NSTATC == 0, DYNDEP == 0, PROPSC != 3, ICOND != 4)";
    const TInput& t = in.t;
    if (t.mcgrd != t0.mcgrd || t.nbins() != t0.nbins() || t.mcmvar != t0.mcmvar || in.varwi != sd.in0.varwi ||
        in.jwx2 != sd.in0.jwx2 || in.jwy2 != sd.in0.jwy2 || t.iwind != t0.iwind)
      return what + "geometry or wind layout differs from case 0";
    {
      int32_t jx3 = 0, jy3 = 0, jhs = 0;
      if (sd.jwx3 > 1 || sd.jwy3 > 1) {
        if (!cap.get_i32("JWX3", &jx3) || !cap.get_i32("JWY3", &jy3) || jx3 != sd.jwx3 || jy3 != sd.jwy3)
          return what + "JWX3/JWY3 differ from case 0";
        // SWRBC swanmain.ftn:5229-5230: the copy must hold in every capsule (the columns are free in the diff)
        if (jx3 > 1 && std::memcmp(t.col(jx3), t.col(in.jwx2), static_cast<size_t>(t.mcgrd) * sizeof(float)) != 0)
          return what + "COMPDA(:,JWX3) != COMPDA(:,JWX2)";
        if (jy3 > 1 && std::memcmp(t.col(jy3), t.col(in.jwy2), static_cast<size_t>(t.mcgrd) * sizeof(float)) != 0)
          return what + "COMPDA(:,JWY3) != COMPDA(:,JWY2)";
      }
      if (nest && (!cap.get_i32("JHSIBC", &jhs) || jhs != sd.jhsibc)) return what + "JHSIBC differs from case 0";
    }
    P4Case pc;
    pc.capsule = paths[i];
    pc.capsule_id = cap.id();
    auto f = std::make_shared<M1PosForcing>();
    const bool varwi = t.iwind != 0 && in.varwi != 0;
    const float* wx = varwi ? t.col(in.jwx2) : nullptr;
    const float* wy = varwi ? t.col(in.jwy2) : nullptr;
    if (!build_m1pos_forcing(in, sd.tab.t, wx, wy, in.u10, in.wdic, in.varwi != 0, f.get(), &err)) return what + err;
    pc.forcing = std::move(f);
    if (std::memcmp(t.ac2, t0.ac2, n_ac2 * sizeof(float)) == 0) {
      if (!base_ac2) base_ac2 = std::make_shared<const std::vector<float>>(t0.ac2, t0.ac2 + n_ac2);
      pc.ac2 = base_ac2;
    } else {
      pc.ac2 = std::make_shared<const std::vector<float>>(t.ac2, t.ac2 + n_ac2);
    }
    if (std::memcmp(t.compda, t0.compda, n_compda * sizeof(float)) == 0) {
      if (!base_compda) base_compda = std::make_shared<const std::vector<float>>(t0.compda, t0.compda + n_compda);
      pc.compda = base_compda;
    } else {
      pc.compda = std::make_shared<const std::vector<float>>(t.compda, t.compda + n_compda);
    }
    v.push_back(std::move(pc));
  }
  *out = std::move(v);
  return "";
}

std::string Server::p4_side_roi(P4Side* sd, const JVal* spec, DevTxn* tx) {
  (void)tx;
  const TInput& t = sd->in0.t;
  std::string e;
  sd->roi = RoiRect{0, 0, t.mxc, t.myc};
  std::vector<std::string> kws = {"DEP", "HS", "TM01", "RTP", "TPS", "DIR", "PDIR", "DSPR"};
  if (spec) {
    if (spec->t != JVal::kObj) return "roi must be an object";
    if (!(e = keys_ok(*spec, {"ix0", "iy0", "nx", "ny", "qty"})).empty()) return "roi: " + e;
    int64_t ix0 = 0, iy0 = 0, nx = t.mxc, ny = t.myc;
    if (!(e = get_int(*spec, "ix0", &ix0, 0, 1000000, false)).empty() || !(e = get_int(*spec, "iy0", &iy0, 0, 1000000, false)).empty() ||
        !(e = get_int(*spec, "nx", &nx, 1, 1000000, false)).empty() || !(e = get_int(*spec, "ny", &ny, 1, 1000000, false)).empty() ||
        !(e = get_str_list(*spec, "qty", &kws, false)).empty())
      return "roi: " + e;
    sd->roi = RoiRect{static_cast<int32_t>(ix0), static_cast<int32_t>(iy0), static_cast<int32_t>(nx), static_cast<int32_t>(ny)};
  }
  if (!(e = roi_rect_check(sd->roi, t.mxc, t.myc)).empty()) return "roi: " + e;
  sd->qty.clear();
  std::set<int32_t> seen;
  for (const std::string& k : kws) {
    int32_t q = -1;
    if (!roi_qty_from_keyword(k, &q)) return "roi: unknown quantity '" + k + "'";
    if (!seen.insert(q).second) return "roi: duplicate quantity '" + k + "'";
    if (q == SWG_ROI_QB && t.isurf == 0)
      return "roi: QB requested but breaking is off (ISURF == 0; serial SWAN QB is undefined)";
    if (q == SWG_ROI_QB && t.jqb <= 1) return "roi: QB requested but the deck has no COMPDA(JQB)";
    if ((q == SWG_ROI_UBOT || q == SWG_ROI_URMS) && t.jubot <= 1) return "roi: " + k + " requested but the deck has no COMPDA(JUBOT)";
    sd->qty.push_back(q);
  }
  if (t.pwtail.empty()) return "roi: capsule without PWTAIL";
  float alpc = 0.f;
  if (!sd->cap0->get_f32("RHO", &sd->rho)) return "roi: capsule without RHO";
  if (!sd->cap0->get_f32("DNORTH", &sd->dnorth)) return "roi: capsule without DNORTH";
  if (!sd->cap0->get_f32("ALPC", &alpc)) return "roi: capsule without ALPC";
  if (!sd->cap0->get_i32("JDSXS", &sd->jdsxs)) sd->jdsxs = 0;
  int32_t cap_bnaut = -1;
  bool bl = false;
  if (!sd->cap0->get_i32("BNAUT", &cap_bnaut)) cap_bnaut = sd->cap0->get_logical("BNAUT", &bl) ? (bl ? 1 : 0) : -1;
  if (cap_bnaut != -1 && cap_bnaut != sd->bnaut) return "roi: BNAUT of the request differs from the capsule's";
  int32_t inrhog = 0;
  if (!sd->cap0->get_i32("INRHOG", &inrhog)) inrhog = 0;
  std::vector<int32_t> nodes;
  roi_rect_nodes(sd->roi, t.mxc, &nodes);
  SwgRoiGrid g{SWG_ROI_ABI_VERSION, t.mxc, t.myc, t.mcgrd, t.mdc, t.msc, t.kgrpnt, t.spcsig, t.spcdir};
  SwgRoiSwanParams p;
  swg_roi_default_params(&p);
  p.ddir = t.ddir;
  p.frintf = t.frintf;
  p.frinth = sd->in0.frinth;  // the capsule's own FRINTH (SWAN SSFILL), as load_m1pos_input read it
  p.pwtail1 = t.pwtail[0];
  p.pi = t.pi;
  p.dnorth = sd->dnorth;
  p.alcq = alpc;  // the extractor refuses a rotated grid
  p.depmin = t.depmin;
  p.rho = sd->rho;
  p.grav = t.grav;
  p.bnaut = sd->bnaut;
  p.inrhog = inrhog;
  p.optg = t.optg;
  p.oned = t.oned;
  p.kreptx = t.kreptx;
  p.icur = t.icur;
  p.iqcm = t.iqcm;
  p.outpar_window = 0;
  SwgRoiSelection sel{SWG_ROI_ABI_VERSION, 1, static_cast<int32_t>(nodes.size()), nodes.data(), static_cast<int32_t>(sd->qty.size()),
                      sd->qty.data(), 0, nullptr, SWG_ROI_LAYOUT_DIR_FAST, 0, 0};
  SwgRoiPlan* plan = nullptr;
  const int32_t st = swg_roi_plan_create(cuda_ ? SWG_ROI_BACKEND_CUDA : SWG_ROI_BACKEND_CPU, &g, &p, &sel, &plan);
  if (st != SWG_ROI_OK || !plan) return std::string("roi plan: ") + swg_roi_last_error(nullptr);
  sd->roi_plan.reset(plan);
  for (int32_t q = 0; q < SWG_ROI_NQTY; ++q) sd->ovexcv[q] = p.ovexcv[q];
  return "";
}

std::string Server::p4_side_load(P4Side* sd, bool nest, const std::vector<std::string>& paths, int32_t tile,
                                 const std::string& executor, const std::string& mapping, DevTxn* tx) {
  std::string e, err;
  const std::string side = nest ? "nest: " : "parent: ";
  std::vector<uint8_t> bytes;
  if (!(e = fs_.read_all(paths[0], opt_.max_file_bytes, &bytes)).empty()) return side + "capsule: " + e;
  sd->cap0 = std::make_unique<Capsule>();
  if (!sd->cap0->parse(std::move(bytes), &err)) return side + "capsule: " + err;
  if (!(e = admit_m1pos_capsule(*sd->cap0, &sd->admission)).empty()) return side + e;
  if (!load_m1pos_input(CapsuleSource(*sd->cap0), &sd->in0, &err)) return side + err;
  if (!m1pos_admissible(sd->in0, &err)) return side + err;
  if (sd->in0.t.nstatc != 0 || sd->in0.t.dyndep != 0 || sd->in0.t.propsc == 3 || sd->in0.t.icond == 4)
    return side + "swg-serve load_p4 requires a stationary cold-start capsule (NSTATC == 0, DYNDEP == 0, PROPSC != 3, ICOND != 4)";
  M1PosBuildOptions bopt;
  if (!build_m1pos_tables(sd->in0, bopt, &sd->tab, &err)) return side + err;
  const TInput& t = sd->in0.t;
  sd->free_cols.clear();
  sd->jwx3 = sd->jwy3 = sd->jhsibc = 0;
  const std::set<int32_t> solve = p4_solve_cols(sd->in0);
  auto free_col = [&](const char* nm, int32_t j) -> std::string {
    // COMPDA column 1 is SWAN's dummy alias of every unrequested column (FINDINGS S6): never a forcing column
    if (j < 2 || j > t.mcmvar) return side + nm + " = " + std::to_string(j) + " outside 2..MCMVAR";
    if (solve.count(j)) return side + nm + " = " + std::to_string(j) + " aliases a solve column";
    for (int32_t c : sd->free_cols)
      if (c == j) return side + nm + " = " + std::to_string(j) + " aliases another forcing column";
    sd->free_cols.push_back(j);
    return "";
  };
  if (t.iwind != 0 && sd->in0.varwi != 0) {
    sd->free_cols.push_back(sd->in0.jwx2);
    sd->free_cols.push_back(sd->in0.jwy2);
    // SWRBC (swanmain.ftn:5229-5230): IF (JWX3.GT.1) COMPDA(:,JWX3) = COMPDA(:,JWX2), same for JWY3 (cols 18/19,
    // swanmain.ftn:1777-1778; exported by swghost.f90:889,891). They follow the wind: free, and p4_side_bind checks
    // in every capsule that they equal JWX2/JWY2 bit for bit.
    if (!sd->cap0->get_i32("JWX3", &sd->jwx3) || !sd->cap0->get_i32("JWY3", &sd->jwy3)) return side + "capsule without JWX3/JWY3";
    if (sd->jwx3 > 1 && !(e = free_col("JWX3", sd->jwx3)).empty()) return e;
    if (sd->jwy3 > 1 && !(e = free_col("JWY3", sd->jwy3)).empty()) return e;
  }
  if (nest) {
    if (!sd->cap0->get_i32("JHSIBC", &sd->jhsibc)) return side + "nest capsule without JHSIBC";
    if (!(e = free_col("JHSIBC", sd->jhsibc)).empty()) return e;
  }
  sd->tile = tile;
  sd->exec = make_m1pos_exec(cuda_ ? "cuda" : "cpu", sd->tab.mode, false, &err);
  if (!sd->exec) return side + err;
  TExecSpec spec;
  spec.ncase = tile;
  spec.tab = &sd->tab.t;
  spec.spcsig = t.spcsig;
  spec.ac1 = false;
  spec.executor = executor;
  spec.mapping = mapping;
  spec.budget_bytes = m1pos_budget_bytes(tile, tile, t.mcgrd, t.mdc, t.msc, sd->tab.base.ncols_dev, sd->tab.ws_reals, sd->tab.t.max_width,
                                         !sd->tab.sbot.empty(), !sd->tab.coslat.empty(), sd->tab.base.iwind != 0,
                                         sd->tab.forcing.frozen_p_ok, sd->tab.base.itriad, sd->tab.base.triad.msc4d,
                                         static_cast<int32_t>(sd->tab.af11.size()), false, sd->tab.has_dyndep_itfre, sd->tab.has_sl, 1,
                                         sd->tab.base.iquad, sd->tab.xnl_plan_bytes);
  // (m1pos_budget_bytes already holds the stored DCTA QTL2 allowance under kM1Qtl2StoredSoftCapBytes, m1pos_case.cpp)
  M1PosExecOptions eopt;
  eopt.canary = kM1CanaryNone;
  eopt.frozen_p = true;
  eopt.adddis_path = kM1AdddisPathAuto;
  eopt.nforcing = tile;
  if (!sd->exec->create_m1pos(spec, sd->tab, eopt, &err)) return side + err;
  if (!(e = p4_side_bind(*sd, nest, paths, &sd->cases)).empty()) return e;
  const size_t np = static_cast<size_t>(t.mcgrd);
  const size_t n_ac2 = np * static_cast<size_t>(t.nbins());
  const size_t n_compda = np * static_cast<size_t>(t.mcmvar);
  sd->work_ac2.resize(n_ac2);
  if (cuda_) {  // D2H of the solved AC2 and H2D of the staging copy go through this buffer: page-lock it once
    if (!(e = host_pin(sd->work_ac2.data(), n_ac2 * sizeof(float))).empty()) return side + e;
    sd->work_ac2_pin.p = sd->work_ac2.data();
  }
  sd->work_cols.resize(static_cast<size_t>(sd->tab.base.ncols_dev) * np);
  sd->h_cols.assign(4 * np, 0.f);
  sd->slot_compda.assign(static_cast<size_t>(tile), std::vector<float>(n_compda));
  if (cuda_) {
    if (!(e = tx->alloc(reinterpret_cast<void**>(&sd->d_ac2), n_ac2 * sizeof(float))).empty() ||
        !(e = tx->alloc(reinterpret_cast<void**>(&sd->d_cols), 4 * np * sizeof(float))).empty())
      return side + e;
    tx->count_external(1, static_cast<int64_t>(sd->exec->report().arena_bytes));
  }
  return "";
}

std::string Server::op_load_p4(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "parents", "nests", "ngrid", "closed", "parent_tile", "nest_tile", "executor", "mapping",
                              "parent_roi", "nest_roi", "nautical"});
  if (!e.empty()) return e;
  std::string name, executor = cuda_ ? "queue" : "levels", mapping = "cta";
  std::vector<std::string> parents, nests;
  bool closed = true, naut = true;
  int64_t ptile = 0, ntile = 0;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_str_list(r, "parents", &parents, true)).empty() ||
      !(e = get_str_list(r, "nests", &nests, true)).empty() || !(e = get_bool(r, "closed", &closed, false)).empty() ||
      !(e = get_bool(r, "nautical", &naut, false)).empty() || !(e = get_str(r, "executor", &executor, false)).empty() ||
      !(e = get_str(r, "mapping", &mapping, false)).empty() ||
      !(e = get_int(r, "parent_tile", &ptile, 1, kP4MaxBatch, false)).empty() ||
      !(e = get_int(r, "nest_tile", &ntile, 1, kP4MaxBatch, false)).empty())
    return e;
  if (!name_ok(name)) return "bad name";
  if (p4_.count(name)) return "p4 batch '" + name + "' exists";
  if (cuda_) {
    // run_p4 downloads every solved AC2 through the executor's download_state, which stages into a fresh host vector
    // of 214-346 MB per call (src/point). glibc serves such blocks with mmap/munmap: every call then pays first-touch
    // page faults on the whole block. Keep large blocks on the heap and never trim it, so the staging vector reuses
    // resident pages (process-wide allocator policy of this long-running server; no effect on any value).
    static const bool heap_policy = (mallopt(M_MMAP_MAX, 0) == 1) & (mallopt(M_TRIM_THRESHOLD, -1) == 1);
    (void)heap_policy;
  }
  if (parents.size() != nests.size()) return "'parents' and 'nests' must have the same length";
  const int64_t B = static_cast<int64_t>(parents.size());
  if (ptile == 0) ptile = B;
  if (ntile == 0) ntile = B;
  if (!(e = check_tile(B, ptile)).empty() || !(e = check_tile(B, ntile)).empty()) return e;
  const JVal* ng = r.get("ngrid");
  if (!ng || ng->t != JVal::kObj) return "missing 'ngrid' object";
  if (!(e = keys_ok(*ng, {"xpn", "ypn", "alpn", "xlenn", "ylenn", "mxn", "myn"})).empty()) return "ngrid: " + e;
  NestGridSpec ns;
  double a = 0, xl = 0, yl = 0;
  int64_t mx = 0, my = 0;
  if (!(e = get_num(*ng, "xpn", &ns.xpn)).empty() || !(e = get_num(*ng, "ypn", &ns.ypn)).empty() ||
      !(e = get_num(*ng, "alpn", &a)).empty() || !(e = get_num(*ng, "xlenn", &xl)).empty() ||
      !(e = get_num(*ng, "ylenn", &yl)).empty() || !(e = get_int(*ng, "mxn", &mx, 1, 1000000)).empty() ||
      !(e = get_int(*ng, "myn", &my, 1, 1000000)).empty())
    return "ngrid: " + e;
  ns.alpn = static_cast<float>(a);
  ns.xlenn = static_cast<float>(xl);
  ns.ylenn = static_cast<float>(yl);
  ns.mxn = static_cast<int32_t>(mx);
  ns.myn = static_cast<int32_t>(my);

  const auto t0 = Clock::now();
  auto pe = std::make_unique<P4Entry>();
  pe->batch = static_cast<int32_t>(B);
  pe->closed = closed;
  pe->parent.bnaut = naut ? 1 : 0;
  pe->nest.bnaut = naut ? 1 : 0;
  DevTxn tx(this);  // executors / extractor / ROI plans free their own memory when pe dies (failure)
  if (!(e = p4_side_load(&pe->parent, false, parents, static_cast<int32_t>(ptile), executor, mapping, &tx)).empty()) return e;
  if (!(e = p4_side_load(&pe->nest, true, nests, static_cast<int32_t>(ntile), executor, mapping, &tx)).empty()) return e;
  if (!(e = p4_side_roi(&pe->parent, r.get("parent_roi"), &tx)).empty()) return "parent " + e;
  if (!(e = p4_side_roi(&pe->nest, r.get("nest_roi"), &tx)).empty()) return "nest " + e;
  {  // NESTOUT plan from the parent's capsule (the same ParentGrid op_load_m1pos as_parent builds)
    ParentGrid g;
    std::vector<float> dep2;
    std::vector<uint8_t> cb(pe->parent.cap0->file());
    if (!(e = parent_from_capsule_bytes(std::move(cb), parents[0], &g, &dep2)).empty()) return "parent: " + e;
    const M1PosInput& pin = pe->parent.in0;
    g.xoffs = pin.have_xoffs ? pin.xoffs : 0.f;
    g.yoffs = pin.have_yoffs ? pin.yoffs : 0.f;
    g.bnaut = naut ? 1 : 0;
    g.vertxt = "41.51";
    if (g.mcgrd != pin.t.mcgrd || g.mdc != pin.t.mdc || g.msc != pin.t.msc) return "parent grid does not match its M1-POS input";
    if (!(e = build_plan(g, ns, &pe->plan)).empty()) return e;
  }
  const int64_t nbin = int64_t(pe->plan.mdc) * pe->plan.msc;
  pe->raw.resize(pe->plan.mip, nbin, true);
  if (cuda_) {
    pe->cx = std::make_unique<CudaExtractor>();
    if (!(e = pe->cx->prepare(pe->plan)).empty()) return e;
    tx.count_external(6, pe->cx->bytes_device());
  }
  fill_nest_grid(pe->nest.in0, *pe->nest.cap0, &pe->ng);
  if (pe->plan.mdc != pe->ng.mdc || pe->plan.msc != pe->ng.msc)
    return "the parent's NESTOUT spectra (" + std::to_string(pe->plan.mdc) + " x " + std::to_string(pe->plan.msc) +
           ") do not match the nest grid (" + std::to_string(pe->ng.mdc) + " x " + std::to_string(pe->ng.msc) + ")";
  auto shared = [](const std::vector<P4Case>& cs) {
    std::set<const void*> sa, sc;
    for (const P4Case& x : cs) {
      sa.insert(x.ac2.get());
      sc.insert(x.compda.get());
    }
    return std::to_string(sa.size()) + ",\"distinct_compda\":" + std::to_string(sc.size());
  };
  const TExecReport rp = pe->parent.exec->report(), rn = pe->nest.exec->report();
  *o = ",\"name\":" + json_quote(name) + ",\"batch\":" + std::to_string(B) + ",\"parent_tile\":" + std::to_string(ptile) +
       ",\"nest_tile\":" + std::to_string(ntile) + ",\"mip\":" + std::to_string(pe->plan.mip) + ",\"parent\":{\"mcgrd\":" +
       std::to_string(pe->parent.in0.t.mcgrd) + ",\"arena_bytes\":" + std::to_string(rp.arena_bytes) + ",\"admission\":\"" +
       pe->parent.admission + "\",\"distinct_ac2\":" + shared(pe->parent.cases) + ",\"roi_nodes\":" +
       std::to_string(int64_t(pe->parent.roi.nx) * pe->parent.roi.ny) + "},\"nest\":{\"mcgrd\":" + std::to_string(pe->nest.in0.t.mcgrd) +
       ",\"arena_bytes\":" + std::to_string(rn.arena_bytes) + ",\"admission\":\"" + pe->nest.admission + "\",\"distinct_ac2\":" +
       shared(pe->nest.cases) + ",\"roi_nodes\":" + std::to_string(int64_t(pe->nest.roi.nx) * pe->nest.roi.ny) +
       "},\"load_us\":" + num(us_since(t0));
  p4_.emplace(name, std::move(pe));
  tx.commit();
  return "";
}

// One side of a run: tiles of `tile` resident cases; per case download → materialize → (parent) NESTOUT extraction →
// ROI → MAT-5 bytes. Nest side: per case in-memory BOUNDNEST1 apply before the upload.
std::string Server::p4_solve_side(P4Entry* pe, bool nest, const std::vector<NestBnd>* bnd, std::vector<NestBnd>* bnd_out,
                                  std::vector<std::vector<uint8_t>>* mats, bool digest, std::string* rep, double* t_solve,
                                  double* t_post, double t_detail[6]) {
  // t_detail [us]: 0 download AC2+cols, 1 materialize, 2 staging upload, 3 NESTOUT extract+finalize, 4 ROI, 5 MAT+digests
  P4Side& sd = nest ? pe->nest : pe->parent;
  const TInput& t = sd.in0.t;
  const int32_t B = pe->batch, T = sd.tile;
  const size_t np = static_cast<size_t>(t.mcgrd), nb = static_cast<size_t>(t.nbins());
  const size_t n_ac2 = np * nb;
  const std::string side = nest ? "nest" : "parent";
  const int32_t* bgp = (nest && t.have_bgridp) ? t.bgridp : nullptr;
  const int32_t nbgp = (nest && t.have_bgridp) ? t.nbgrpt : 0;
  std::string e, err;
  std::vector<float> values(static_cast<size_t>(sd.roi.nx) * static_cast<size_t>(sd.roi.ny) * sd.qty.size());
  std::vector<int32_t> written(static_cast<size_t>(T), 0);
  M1PosSolveConfig cfg;
  *rep += "\"" + side + "\":[";
  for (int32_t s0 = 0; s0 < B; s0 += T) {
    const auto ts = Clock::now();
    M1PosSolver solver(sd.in0, sd.tab, sd.exec.get(), cfg, T);
    for (int32_t j = 0; j < T; ++j) {
      const P4Case& pc = sd.cases[static_cast<size_t>(s0 + j)];
      std::vector<float>& cd = sd.slot_compda[static_cast<size_t>(j)];
      cd = *pc.compda;
      const float* a2 = pc.ac2->data();
      if (nest) {
        sd.work_ac2 = *pc.ac2;
        if (!(e = apply_nest_bnd(pe->ng, (*bnd)[static_cast<size_t>(s0 + j)], pe->closed, bgp, nbgp, sd.work_ac2.data(), cd.data(),
                                 &written[static_cast<size_t>(j)]))
                 .empty())
          return side + " case " + std::to_string(s0 + j) + ": " + e;
        a2 = sd.work_ac2.data();
      }
      solver.pack_m1cols(cd.data(), sd.work_cols.data());
      if (!sd.exec->upload_state(j, a2, nullptr, &err) || !sd.exec->upload_m1cols(j, sd.work_cols.data(), &err) ||
          !sd.exec->upload_forcing(j, *pc.forcing, &err))
        return side + " case " + std::to_string(s0 + j) + ": " + err;
    }
    if (!sd.exec->reset_counters(&err) || !solver.begin(&err) || !solver.run(&err)) return side + " solve: " + err;
    *t_solve += us_since(ts);
    const auto tp = Clock::now();
    for (int32_t j = 0; j < T; ++j) {
      const int32_t c = s0 + j;
      const std::string what = side + " case " + std::to_string(c) + ": ";
      if (solver.case_failed(j)) return what + "non-finite state (fail closed)";
      std::vector<float>& cd = sd.slot_compda[static_cast<size_t>(j)];
      auto tq = Clock::now();
      auto lap = [&](int k) {
        t_detail[k] += us_since(tq);
        tq = Clock::now();
      };
      if (!sd.exec->download_state(j, sd.work_ac2.data(), nullptr, nullptr, &err) || !sd.exec->download_m1cols(j, sd.work_cols.data(), &err))
        return what + err;
      lap(0);
      if (!solver.materialize(j, sd.work_cols.data(), solver.iters_begun(j), solver.iters_done(j), cd.data(), &err))
        return what + "materialize failed (no state published): " + (err.empty() ? std::string("unknown error") : err);
      // ROI / extractor columns [DEP2 | QB | DSXS | UBOT]
      auto colp = [&](int32_t jc) { return cd.data() + static_cast<size_t>(jc - 1) * np; };
      std::memcpy(sd.h_cols.data(), colp(t.jdp2), np * sizeof(float));
      std::fill(sd.h_cols.begin() + static_cast<std::ptrdiff_t>(np), sd.h_cols.end(), 0.f);
      if (t.jqb > 1) std::memcpy(sd.h_cols.data() + np, colp(t.jqb), np * sizeof(float));
      if (sd.jdsxs > 1 && sd.jdsxs <= t.mcmvar) std::memcpy(sd.h_cols.data() + 2 * np, colp(sd.jdsxs), np * sizeof(float));
      if (t.jubot > 1) std::memcpy(sd.h_cols.data() + 3 * np, colp(t.jubot), np * sizeof(float));
      lap(1);
      const float* ac2_view = sd.work_ac2.data();
      const float* cols_view = sd.h_cols.data();
      if (cuda_) {
        if (!(e = dev_upload(sd.d_ac2, sd.work_ac2.data(), n_ac2 * sizeof(float))).empty() ||
            !(e = dev_upload(sd.d_cols, sd.h_cols.data(), 4 * np * sizeof(float))).empty())
          return what + e;
        ac2_view = sd.d_ac2;
        cols_view = sd.d_cols;
      }
      lap(2);
      std::string bjs;
      if (!nest) {  // NESTOUT of this case → in-memory boundary of nest case c
        NestBnd& nb_c = (*bnd_out)[static_cast<size_t>(c)];
        if (cuda_) {
          if (!(e = pe->cx->run(sd.d_ac2, sd.d_cols)).empty() || !(e = pe->cx->sync()).empty() || !(e = pe->cx->fetch_raw(&pe->raw)).empty())
            return what + e;
        } else {
          extract_cpu(pe->plan, sd.work_ac2.data(), sd.h_cols.data(), &pe->raw);
        }
        if (!(e = finalize(pe->plan, pe->raw, &nb_c)).empty()) return what + "nest boundary: " + e;
        int64_t nst[3] = {0, 0, 0};
        for (int32_t sv : nb_c.status)
          if (sv >= kFactor && sv <= kNoData) ++nst[sv];
        bjs = ",\"bnd_crc32\":\"" + hex32(bnd_crc(nb_c)) + "\",\"bnd_factor\":" + std::to_string(nst[kFactor]) +
              ",\"bnd_zero\":" + std::to_string(nst[kZero]) + ",\"bnd_nodata\":" + std::to_string(nst[kNoData]);
      } else {
        bjs = ",\"bnd_written\":" + std::to_string(written[static_cast<size_t>(j)]);
      }
      lap(3);
      const int64_t sstride = static_cast<int64_t>(n_ac2);
      SwgRoiState st{SWG_ROI_ABI_VERSION, ac2_view, sstride, static_cast<int64_t>(nb), SWG_ROI_LAYOUT_DIR_FAST, cols_view,
                     t.jqb > 1 ? cols_view + np : nullptr, (sd.jdsxs > 1 && sd.jdsxs <= t.mcmvar) ? cols_view + 2 * np : nullptr,
                     t.jubot > 1 ? cols_view + 3 * np : nullptr, static_cast<int64_t>(np)};
      SwgRoiOutputs host{values.data(), nullptr, nullptr, nullptr};
      const int32_t act = 0;
      int32_t rs = SWG_ROI_OK;
      if (cuda_) {
        SwgRoiOutputs dev{};
        rs = swg_roi_plan_outputs(sd.roi_plan.get(), &dev);
        if (rs == SWG_ROI_OK) {
          dev.wet_mask = nullptr;
          dev.witness = nullptr;
          dev.ac2_sparse = nullptr;
          rs = swg_roi_extract(sd.roi_plan.get(), &st, &act, 1, &dev, nullptr);
        }
        if (rs == SWG_ROI_OK) rs = swg_roi_download(sd.roi_plan.get(), &dev, 1, &host, nullptr);
      } else {
        rs = swg_roi_extract(sd.roi_plan.get(), &st, &act, 1, &host, nullptr);
      }
      if (rs != SWG_ROI_OK) return what + "roi: " + swg_roi_status_str(rs) + ": " + swg_roi_last_error(sd.roi_plan.get());
      lap(4);
      std::vector<MatVar> mv;
      if (!(e = roi_values_to_mat(sd.roi, sd.qty, sd.ovexcv, values, &mv)).empty()) return what + e;
      std::vector<uint8_t>& mb = (*mats)[static_cast<size_t>(c)];
      if (!(e = mat5_bytes(mv, "MATLAB 5.0 MAT-file, swg-serve run_p4 " + side + " case " + std::to_string(c), &mb)).empty())
        return what + e;
      const auto& lg = solver.log(j);
      const uint32_t hs_crc = crc32_update(0, colp(t.jhs), np * sizeof(float));
      const std::string a_js =
          digest ? ",\"ac2_crc32\":\"" + hex32(crc32_update(0, sd.work_ac2.data(), n_ac2 * sizeof(float))) + "\"" : std::string();
      if (c > 0) *rep += ",";
      *rep += "{\"case\":" + std::to_string(c) + ",\"capsule_id\":\"" + hex32(sd.cases[static_cast<size_t>(c)].capsule_id) +
              "\",\"iterations\":" + std::to_string(lg.size()) + ",\"accur\":" + num(lg.empty() ? 0.0 : double(lg.back().accur)) +
              a_js + ",\"hs_crc32\":\"" + hex32(hs_crc) + "\",\"mat_crc32\":\"" +
              hex32(crc32_update(0, mb.data(), mb.size())) + "\",\"mat_bytes\":" + std::to_string(mb.size()) + bjs + "}";
      lap(5);
    }
    *t_post += us_since(tp);
  }
  *rep += "]";
  return "";
}

std::string Server::op_run_p4(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "outputs", "parents", "nests", "job", "digest"});
  if (!e.empty()) return e;
  std::string name, job;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_str(r, "job", &job, false)).empty()) return e;
  bool digest = false;  // per-case AC2 CRC32 (diagnostic: a host pass over every solved AC2, ~0.15 s per case)
  if (!(e = get_bool(r, "digest", &digest, false)).empty()) return e;
  auto it = p4_.find(name);
  if (it == p4_.end()) return "unknown p4 batch '" + name + "'";
  P4Entry& pe = *it->second;
  const size_t B = static_cast<size_t>(pe.batch);
  const JVal* outs = r.get("outputs");
  if (!outs || outs->t != JVal::kObj) return "missing 'outputs' object";
  if (!(e = keys_ok(*outs, {"parent", "nest"})).empty()) return "outputs: " + e;
  std::vector<std::string> out_p, out_n;
  if (!(e = get_str_list(*outs, "parent", &out_p, true)).empty() || !(e = get_str_list(*outs, "nest", &out_n, true)).empty())
    return "outputs: " + e;
  if (out_p.size() != B || out_n.size() != B) return "outputs: parent and nest must each list " + std::to_string(B) + " paths";
  {
    std::set<OutputKey> uniq_keys;
    auto check_out = [&](const std::string& p) -> std::string {
      OutputKey k;
      std::string oe = resolve_output_key(p, &k);
      if (!oe.empty()) return "outputs: " + oe;
      if (!uniq_keys.insert(k).second) return "outputs: every output path must be distinct";
      return "";
    };
    for (const std::string& p : out_p)
      if (!(e = check_out(p)).empty()) return e;
    for (const std::string& p : out_n)
      if (!(e = check_out(p)).empty()) return e;
  }
  const auto t0 = Clock::now();
  // optional rebinding of new distinct-forcing capsules (same checks as load_p4); swapped in for this run and kept only
  // when the run succeeds
  std::vector<P4Case> new_p, new_n;
  std::vector<std::string> cp, cn;
  if (!(e = get_str_list(r, "parents", &cp, false)).empty() || !(e = get_str_list(r, "nests", &cn, false)).empty()) return e;
  if (!cp.empty() && cp.size() != B) return "'parents' must list " + std::to_string(B) + " capsules";
  if (!cn.empty() && cn.size() != B) return "'nests' must list " + std::to_string(B) + " capsules";
  if (!cp.empty() && !(e = p4_side_bind(pe.parent, false, cp, &new_p)).empty()) return e;
  if (!cn.empty() && !(e = p4_side_bind(pe.nest, true, cn, &new_n)).empty()) return e;
  const double t_bind = us_since(t0);
  if (!cp.empty()) std::swap(pe.parent.cases, new_p);
  if (!cn.empty()) std::swap(pe.nest.cases, new_n);
  struct Restore {  // a failed run leaves the batch's bound capsules as they were
    P4Entry* ent;
    std::vector<P4Case>* vp;
    std::vector<P4Case>* vn;
    bool sp, sn, keep;
    ~Restore() {
      if (keep) return;
      if (sp) std::swap(ent->parent.cases, *vp);
      if (sn) std::swap(ent->nest.cases, *vn);
    }
  } restore{&pe, &new_p, &new_n, !cp.empty(), !cn.empty(), false};

  std::vector<NestBnd> bnd(B);
  std::vector<std::vector<uint8_t>> mats_p(B), mats_n(B);
  std::string rep;
  double tps = 0, tpp = 0, tns = 0, tnp = 0, dp[6] = {}, dn[6] = {};
  if (!(e = p4_solve_side(&pe, false, nullptr, &bnd, &mats_p, digest, &rep, &tps, &tpp, dp)).empty()) return e;
  rep += ",";
  if (!(e = p4_solve_side(&pe, true, &bnd, nullptr, &mats_n, digest, &rep, &tns, &tnp, dn)).empty()) return e;
  SwgRoiCounters cpc{}, cnc{};
  if (swg_roi_counters(pe.parent.roi_plan.get(), &cpc) != SWG_ROI_OK || swg_roi_counters(pe.nest.roi_plan.get(), &cnc) != SWG_ROI_OK)
    return "roi counters unavailable";
  const auto tw = Clock::now();
  {
    std::vector<PublishItem> pub;
    pub.reserve(2 * B);
    for (size_t c = 0; c < B; ++c) {  // two-phase: write all temps before renaming any
      pub.push_back({out_p[c], mats_p[c].data(), mats_p[c].size()});
      pub.push_back({out_n[c], mats_n[c].data(), mats_n[c].size()});
    }
    if (!(e = publish_batch_two_phase(pub)).empty()) return e;
  }
  const double t_write = us_since(tw);
  restore.keep = true;
  ++pe.runs;
  *o = ",\"name\":" + json_quote(name) + (job.empty() ? std::string() : ",\"job\":" + json_quote(job)) + ",\"batch\":" +
       std::to_string(B) + ",\"runs\":" + std::to_string(pe.runs) + ",\"outputs_written\":" + std::to_string(2 * B) + "," + rep +
       ",\"roi_atan2_slow\":" + std::to_string(cpc.atan2_slow + cnc.atan2_slow) + ",\"roi_atan2_undecided\":" +
       std::to_string(cpc.atan2_undecided + cnc.atan2_undecided) + ",\"timing_us\":{\"bind\":" + num(t_bind) +
       ",\"parent_solve\":" + num(tps) + ",\"parent_post\":" + num(tpp) + ",\"nest_solve\":" + num(tns) + ",\"nest_post\":" +
       num(tnp) + ",\"write\":" + num(t_write) + ",\"wall\":" + num(us_since(t0)) + ",\"parent_post_detail\":[" +
       num(dp[0]) + "," + num(dp[1]) + "," + num(dp[2]) + "," + num(dp[3]) + "," + num(dp[4]) + "," + num(dp[5]) +
       "],\"nest_post_detail\":[" + num(dn[0]) + "," + num(dn[1]) + "," + num(dn[2]) + "," + num(dn[3]) + "," + num(dn[4]) + "," +
       num(dn[5]) + "]}";
  return "";
}

namespace {
uint64_t canonical_f64_bits(double v) {
  if (v == 0.0) v = 0.0;  // normalize -0.0 -> +0.0
  uint64_t u = 0;
  std::memcpy(&u, &v, sizeof u);
  return u;
}

std::string trim_right_spaces(const std::string& s) {
  size_t n = s.size();
  while (n > 0 && s[n - 1] == ' ') --n;
  return s.substr(0, n);
}

// SWAN 41.51 CHARACTER(LEN=width) formatting (swmod1.ftn:261-265: PROJID*16, PROJNR*4, VERTXT*20):
// strictly printable ASCII, length <= width, right-padded with spaces.
std::string pad_fortran_char(const std::string& s, size_t width, const char* field, std::string* out) {
  if (s.size() > width)
    return std::string(field) + " length " + std::to_string(s.size()) + " exceeds SWAN limit " + std::to_string(width);
  for (char ch : s) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c < 0x20u || c > 0x7eu) return std::string(field) + " contains non-printable or non-ASCII character";
  }
  *out = s;
  if (out->size() < width) out->append(width - out->size(), ' ');
  return "";
}

// Finalize ExtractRaw into NestBnd for all loaded plan points (idx empty) or an exact subset/reordering `idx`
// (each entry in [0, plan.mip)). Fail-closed on any non-finite location in raw or invalid slice/status/values.
std::string finalize_specout_slice(const NestPlan& plan, const ExtractRaw& raw, const std::vector<int32_t>& idx,
                                   NestBnd* out) {
  if (idx.empty()) return finalize(plan, raw, out);
  if (!out) return "SPECOUT handoff: null output";
  if (raw.nonfinite > 0)
    return "SPECOUT handoff: " + std::to_string(raw.nonfinite) +
           " location(s) with a non-finite spectrum (parent state invalid)";
  const int64_t nbin = int64_t(plan.mdc) * int64_t(plan.msc);
  if (raw.status.size() != static_cast<size_t>(plan.mip) || raw.facout.size() != static_cast<size_t>(plan.mip) ||
      raw.values.size() != static_cast<size_t>(int64_t(plan.mip) * nbin))
    return "SPECOUT handoff: raw result has the wrong size";
  if (idx.size() > static_cast<size_t>(kMaxAsciiLoc))
    return "SPECOUT handoff: subset size exceeds SWAN I6 ASCII limit";
  const int32_t n_out = static_cast<int32_t>(idx.size());
  if (int64_t(n_out) * nbin > kMaxValues) return "SPECOUT handoff: subset n_loc*msc*mdc exceeds kMaxValues";

  NestBnd b;
  b.resize(n_out, plan.msc, plan.mdc);
  b.coord_kind = plan.header.coord_kind;
  b.freq_kind = plan.header.freq_kind;
  b.dir_kind = plan.header.dir_kind;
  b.quant_kind = plan.header.quant_kind;
  b.exc_value = plan.header.exc_value;
  b.head_line = plan.header.head_line;
  b.comments = plan.header.comments;
  b.freq_hz = plan.header.freq_hz;
  b.dir_deg = plan.header.dir_deg;
  b.producer = plan.header.producer;
  b.source = plan.header.source;
  for (int32_t k = 0; k < n_out; ++k) {
    const int32_t ip = idx[static_cast<size_t>(k)];
    if (ip < 0 || ip >= plan.mip) return "SPECOUT handoff: subset index out of range";
    const size_t uk = static_cast<size_t>(k);
    const size_t up = static_cast<size_t>(ip);
    b.xy[2 * uk] = plan.header.xy[2 * up];
    b.xy[2 * uk + 1] = plan.header.xy[2 * up + 1];
    const int32_t st = raw.status[up];
    if (st != kFactor && st != kZero && st != kNoData) return "SPECOUT handoff: invalid status from the extractor";
    b.status[uk] = st;
    float* dst_row = b.values.data() + static_cast<int64_t>(k) * nbin;
    if (st == kFactor) {
      if (!std::isfinite(raw.facout[up]) || !(raw.facout[up] > 0.0f))
        return "SPECOUT handoff: invalid FACTOR from the extractor";
      int32_t dg = 0, ex = 0;
      e8_digits(raw.facout[up], &dg, &ex);
      b.fac_digits[uk] = dg;
      b.fac_e10[uk] = ex;
      b.rfac[uk] = e8_value(dg, ex);
      std::memcpy(dst_row, raw.values.data() + static_cast<int64_t>(ip) * nbin, static_cast<size_t>(nbin) * sizeof(float));
    } else {
      b.rfac[uk] = 0.0f;
      b.fac_digits[uk] = 0;
      b.fac_e10[uk] = 0;
      std::memset(dst_row, 0, static_cast<size_t>(nbin) * sizeof(float));
    }
  }
  const std::string ve = validate(b);
  if (!ve.empty()) return "SPECOUT handoff: result invalid: " + ve;
  *out = std::move(b);
  return "";
}
}  // namespace

// Dynamic auto pinned-host staging budget from /proc/meminfo MemAvailable: clamp(MemAvailable / 4, 2 GiB, 12 GiB).
// Keeps 32 GB RTX 5090 hosts from choking auto-VRAM tile sizing on a hardcoded 2 GiB host-pin cap (Critique #9 P2-5).
uint64_t stage21_default_max_pin_bytes() {
  constexpr uint64_t kMinPin = 2ull << 30;
  constexpr uint64_t kMaxPin = 12ull << 30;
  std::ifstream f("/proc/meminfo");
  std::string k, unit;
  uint64_t kb = 0;
  while (f >> k >> kb) {
    if (k == "MemAvailable:") {
      const uint64_t quarter = (kb * 1024ull) / 4ull;
      return std::min(kMaxPin, std::max(kMinPin, quarter));
    }
    f.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }
  return kMinPin;
}

std::string Server::op_load_stage21(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "capsule", "streams", "max_tile", "executor", "mapping", "nautical", "roi",
                              "bottom", "bottom_inpgrid", "heterogeneous_wlev", "prep_threads", "max_pin_bytes",
                              "force_generic_adddis", "specout"});
  if (!e.empty()) return e;
  bool hetero = false;
  bool force_generic_adddis = false;
  int64_t req_prep = 0;
  int64_t req_max_pin = 0;
  if (!(e = get_bool(r, "heterogeneous_wlev", &hetero, false)).empty() ||
      !(e = get_bool(r, "force_generic_adddis", &force_generic_adddis, false)).empty() ||
      !(e = get_int(r, "prep_threads", &req_prep, 0, 64, false)).empty() ||
      !(e = get_int(r, "max_pin_bytes", &req_max_pin, 1, static_cast<int64_t>(128ull << 30), false)).empty())
    return e;
  const uint64_t max_pin_bytes =
      (req_max_pin > 0) ? static_cast<uint64_t>(req_max_pin) : stage21_default_max_pin_bytes();
  // Default CUDA: legacy v3 uses ("levels", "warp", streams=4); Stage-21 v4 heterogeneous_wlev uses
  // ("graph", "warp", streams=1) so ONE wide G=B executor gets full VRAM + all SMs with 0 graph rebuilds!
  std::string name, cap_path;
  std::string executor = hetero ? (cuda_ ? "graph" : "levels") : "levels";
  std::string mapping = cuda_ ? "warp" : "cta";
  int64_t req_streams = hetero ? 1 : (cuda_ ? 4 : 1);
  int64_t req_tile = 0;
  bool user_set_tile = false;
  bool has_naut = r.get("nautical") != nullptr;
  bool naut = true;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_str(r, "capsule", &cap_path)).empty() ||
      !(e = get_int(r, "streams", &req_streams, 1, kStage21MaxStreams, false)).empty() ||
      !(e = get_str(r, "executor", &executor, false)).empty() ||
      !(e = get_str(r, "mapping", &mapping, false)).empty() ||
      !(e = get_bool(r, "nautical", &naut, false)).empty())
    return e;
  if (const JVal* mtj = r.get("max_tile")) {
    if (hetero && mtj->t == JVal::kStr && mtj->s == "auto") {
      req_tile = 0;
      user_set_tile = false;
    } else {
      if (!(e = get_int(r, "max_tile", &req_tile, hetero ? 0 : 1, kStage21MaxTile, false)).empty()) return e;
      user_set_tile = (req_tile > 0);
    }
  }
  if (!name_ok(name)) return "bad name";
  if (stage21_.count(name)) return "stage21 basin '" + name + "' exists";
  if (!cuda_ && req_streams > 1) req_streams = std::min<int64_t>(req_streams, 4);
  const int32_t allowed_cpus = stage21_allowed_cpus();
  const int32_t eff_prep_threads =
      (req_prep == 0) ? std::max<int32_t>(1, std::min<int32_t>(8, allowed_cpus)) : static_cast<int32_t>(req_prep);

  const auto t0 = Clock::now();
  std::vector<uint8_t> bytes;
  if (!(e = fs_.read_all(cap_path, opt_.max_file_bytes, &bytes)).empty()) return "capsule: " + e;
  auto ent = std::make_unique<Stage21Entry>();
  std::string err;
  ent->cap0 = std::make_unique<Capsule>();
  if (!ent->cap0->parse(std::move(bytes), &err)) return "capsule: " + err;
  if (!(e = admit_m1pos_capsule(*ent->cap0, &ent->admission)).empty()) return e;
  if (!load_m1pos_input(CapsuleSource(*ent->cap0), &ent->in0, &err)) return err;
  if (!m1pos_admissible(ent->in0, &err)) return err;
  if (!(e = stage21_validate_base(*ent->cap0, ent->in0, &ent->meta)).empty()) return e;

  const TInput& t = ent->in0.t;
  ent->botlev.assign(t.col(ent->meta.jbotlv), t.col(ent->meta.jbotlv) + static_cast<size_t>(t.mcgrd));
  {
    float xpc = 0, ypc = 0, alpc = 1, cospc = 0, sinpc = 1, cdx = 0, cdy = 0;
    int32_t optg_c = 1;
    if (ent->cap0->get_i32("OPTG", &optg_c) && optg_c != 1) optg_c = 0;  // node exactness only for regular CGRID
    if (optg_c == 1 && ent->cap0->get_f32("XPC", &xpc) && ent->cap0->get_f32("YPC", &ypc) && ent->cap0->get_f32("ALPC", &alpc) &&
        ent->cap0->get_f32("COSPC", &cospc) && ent->cap0->get_f32("SINPC", &sinpc) && ent->cap0->get_f32("DX", &cdx) &&
        ent->cap0->get_f32("DY", &cdy))
      ent->cgrid_node_exact = stage21_cgrid_inexact_nodes(t.mxc, t.myc, t.kgrpnt, t.xcgrid, t.ycgrid, xpc, ypc, alpc,
                                                          cospc, sinpc, cdx, cdy) == 0;
  }
  {
    // lane stage21-h115-fix (D-S21-H115): "format": "inpgrid" is admitted only with the real INPGRID WIND geometry of
    // SVALQI grids 5/6 (capsule WIND.G5.*/WIND.G6.*, host PUT_WIND_INGRIDS, written only when VARWI) + COSWC/SINWC.
    // Legacy capsules without WIND.G5/G6 keep wind_inpgrid = false (inpgrid refused fail-closed).
    Stage21WindInGrids w;
    auto get_grid = [&](const std::string& pf, Stage21WindInGrid* g) {
      return ent->cap0->get_i32(pf + ".IGTYPE", &g->igtype) && ent->cap0->get_i32(pf + ".MXG", &g->mxg) &&
             ent->cap0->get_i32(pf + ".MYG", &g->myg) && ent->cap0->get_f32(pf + ".XPG", &g->xpg) &&
             ent->cap0->get_f32(pf + ".YPG", &g->ypg) && ent->cap0->get_f32(pf + ".COSPG", &g->cospg) &&
             ent->cap0->get_f32(pf + ".SINPG", &g->sinpg) && ent->cap0->get_f32(pf + ".DXG", &g->dxg) &&
             ent->cap0->get_f32(pf + ".DYG", &g->dyg) && ent->cap0->get_f32(pf + ".EXCFLD", &g->excfld);
    };
    bool varwi = false;
    if (ent->cap0->get_logical("VARWI", &varwi) && varwi && get_grid("WIND.G5", &w.g5) && get_grid("WIND.G6", &w.g6) &&
        ent->cap0->get_f32("COSWC", &w.coswc) && ent->cap0->get_f32("SINWC", &w.sinwc) &&
        stage21_wind_ingrids_validate(w).empty()) {
      ent->wind_ingrids = w;
      ent->wind_inpgrid_ok = true;
    }
  }
  {
    // #27 rev 2.2: optional raw INPGRID BOTTOM; must reproduce the capsule's BOTLEV bit for bit at every base node.
    const JVal* bj = r.get("bottom");
    const JVal* gj = r.get("bottom_inpgrid");
    if ((bj != nullptr) != (gj != nullptr)) return "bottom and bottom_inpgrid must be given together";
    if (bj) {
      if (gj->t != JVal::kObj) return "bottom_inpgrid must be an object";
      if (!(e = sub_keys_ok(*gj, {"xpinp", "ypinp", "alpinp", "mxinp", "myinp", "dxinp", "dyinp", "excval"})).empty())
        return "bottom_inpgrid: " + e;
      double xp = 0, yp = 0, alp = 0, dx = 0, dy = 0, exc = 0;
      int64_t mxi = 0, myi = 0;
      if (!(e = get_num(*gj, "xpinp", &xp)).empty() || !(e = get_num(*gj, "ypinp", &yp)).empty() ||
          !(e = get_num(*gj, "alpinp", &alp)).empty() || !(e = get_int(*gj, "mxinp", &mxi, 1, 1000000)).empty() ||
          !(e = get_int(*gj, "myinp", &myi, 1, 1000000)).empty() || !(e = get_num(*gj, "dxinp", &dx)).empty() ||
          !(e = get_num(*gj, "dyinp", &dy)).empty() || !(e = get_num(*gj, "excval", &exc)).empty())
        return "bottom_inpgrid: " + e;
      const int64_t nb = static_cast<int64_t>(t.mxc) * t.myc * 4;
      std::vector<uint8_t> braw;
      if (!(e = read_payload(bj, nb, &braw)).empty()) return "bottom: " + e;
      std::vector<float> vals(static_cast<size_t>(t.mxc) * static_cast<size_t>(t.myc));
      std::memcpy(vals.data(), braw.data(), braw.size());
      float xoffs = 0.0f, yoffs = 0.0f;
      int32_t optg = 1;
      if (!ent->cap0->get_f32("XOFFS", &xoffs) || !ent->cap0->get_f32("YOFFS", &yoffs))
        return "bottom: capsule without XOFFS/YOFFS";
      if (ent->cap0->get_i32("OPTG", &optg) && optg != 1) return "bottom: requires a regular computational grid (OPTG 1)";
      if (!(e = stage21_inbottom_make(xp, yp, alp, mxi, myi, dx, dy, exc, xoffs, yoffs, t.mxc, t.myc, std::move(vals),
                                      &ent->inbottom))
               .empty())
        return e;
      std::vector<float> chk(static_cast<size_t>(t.mcgrd), 0.0f), scr;
      if (!(e = stage21_botlev_svalqi(ent->inbottom, nullptr, t.mxc, t.myc, t.mcgrd, t.kgrpnt, t.xcgrid, t.ycgrid,
                                      chk.data(), &scr))
               .empty())
        return "bottom: " + e;
      int32_t nver = 0, nbad = 0, first_bad = -1;
      for (int32_t k = 1; k < t.mcgrd; ++k) {
        uint32_t a = 0, c = 0;
        std::memcpy(&a, &chk[static_cast<size_t>(k)], 4);
        std::memcpy(&c, &ent->botlev[static_cast<size_t>(k)], 4);
        if (a == c) {
          ++nver;
        } else {
          ++nbad;
          if (first_bad < 0) first_bad = k + 1;
        }
      }
      if (nbad > 0)
        return "bottom: SVALQI(bottom, bottom_inpgrid) reproduces the capsule BOTLEV at only " + std::to_string(nver) +
               " of " + std::to_string(t.mcgrd - 1) + " nodes (first mismatch slot " + std::to_string(first_bad) + ")";
      ent->has_bottom = true;
      ent->bottom_verified_nodes = nver;
    }
  }
  if (has_naut && ent->meta.have_cap_bnaut && ent->meta.bnaut != (naut ? 1 : 0))
    return "nautical of the request differs from the capsule's BNAUT";
  if (!ent->meta.have_cap_bnaut && has_naut) ent->meta.bnaut = naut ? 1 : 0;

  // Optional arbitrary-point SPECOUT SPEC2D ABS|REL plan (lane stage21-parent-serve):
  // built ONCE from the already-read capsule bytes (enforcing all 6 ParentGrid attestation flags fail-closed).
  if (const JVal* sj = r.get("specout")) {
    if (sj->t != JVal::kObj) return "specout must be an object";
    if (!(e = sub_keys_ok(*sj, {"points_file", "xy", "freq_kind", "projid", "projnr"})).empty())
      return "specout: " + e;
    const JVal* j_pf = sj->get("points_file");
    const JVal* j_xy = sj->get("xy");
    if ((j_pf != nullptr) == (j_xy != nullptr))
      return "specout: specify exactly one of 'points_file' or 'xy'";
    std::string fk_str = "abs";
    if (const JVal* j_fk = sj->get("freq_kind")) {
      if (j_fk->t != JVal::kStr) return "specout: 'freq_kind' must be a string ('abs' or 'rel')";
      fk_str = j_fk->s;
    }
    FreqKind fk = kAFreq;
    if (fk_str == "abs") fk = kAFreq;
    else if (fk_str == "rel") fk = kRFreq;
    else return "specout: invalid freq_kind '" + fk_str + "' (expected 'abs' or 'rel')";

    bool has_req_pid = false, has_req_pnr = false;
    std::string req_pid, req_pnr;
    if (const JVal* j_pid = sj->get("projid")) {
      if (j_pid->t != JVal::kStr) return "specout: 'projid' must be a string";
      has_req_pid = true;
      req_pid = j_pid->s;
    }
    if (const JVal* j_pnr = sj->get("projnr")) {
      if (j_pnr->t != JVal::kStr) return "specout: 'projnr' must be a string";
      has_req_pnr = true;
      req_pnr = j_pnr->s;
    }

    std::vector<double> xy;
    if (j_pf) {
      std::string pts_path;
      if (!(e = get_str(*sj, "points_file", &pts_path)).empty()) return "specout: " + e;
      std::vector<uint8_t> raw_pts;
      if (!(e = fs_.read_all(pts_path, opt_.max_file_bytes, &raw_pts)).empty())
        return "specout points_file: " + e;
      std::string perr;
      if (!parse_points_file(std::string(raw_pts.begin(), raw_pts.end()), &xy, &perr))
        return "specout points_file: " + perr;
    } else {
      if (j_xy->t != JVal::kArr || j_xy->a.empty()) return "specout: 'xy' must be a non-empty array of [x, y] pairs";
      if (j_xy->a.size() > static_cast<size_t>(kMaxAsciiLoc))
        return "specout: 'xy' exceeds SWAN I6 ASCII limit (" + std::to_string(kMaxAsciiLoc) + ")";
      xy.reserve(j_xy->a.size() * 2u);
      for (size_t i = 0; i < j_xy->a.size(); ++i) {
        const JVal& pt = j_xy->a[i];
        if (pt.t != JVal::kArr || pt.a.size() != 2u || pt.a[0].t != JVal::kNum || pt.a[1].t != JVal::kNum ||
            !std::isfinite(pt.a[0].n) || !std::isfinite(pt.a[1].n))
          return "specout: xy[" + std::to_string(i) + "] must be a [x, y] pair of finite numbers";
        xy.push_back(pt.a[0].n);
        xy.push_back(pt.a[1].n);
      }
    }

    ParentGrid pg;
    std::vector<float> dep2_unused;
    std::vector<uint8_t> cap_copy(ent->cap0->file());
    if (!(e = parent_from_capsule_bytes(std::move(cap_copy), cap_path, &pg, &dep2_unused)).empty())
      return "specout: " + e;
    if (pg.mxc != t.mxc || pg.myc != t.myc || pg.mcgrd != t.mcgrd || pg.mdc != t.mdc || pg.msc != t.msc)
      return "specout: capsule ParentGrid dimensions do not match M1-POS input";
    std::string cap_ver;
    if (!ent->cap0->get_text("SWAN.VERSION", &cap_ver))
      return "specout: capsule missing SWAN.VERSION (recapture the base capsule with current swangpu_val)";
    if (!(e = pad_fortran_char(cap_ver, 20, "SWAN.VERSION", &pg.vertxt)).empty()) return "specout: " + e;

    std::string cap_pid, cap_pnr;
    const bool have_cap_pid = ent->cap0->get_text("PROJID", &cap_pid);
    const bool have_cap_pnr = ent->cap0->get_text("PROJNR", &cap_pnr);
    if (have_cap_pid && has_req_pid && trim_right_spaces(cap_pid) != trim_right_spaces(req_pid))
      return "specout: 'projid' differs from capsule PROJID";
    if (have_cap_pnr && has_req_pnr && trim_right_spaces(cap_pnr) != trim_right_spaces(req_pnr))
      return "specout: 'projnr' differs from capsule PROJNR";
    const std::string eff_pid = has_req_pid ? req_pid : (have_cap_pid ? cap_pid : std::string("SWAN"));
    const std::string eff_pnr = has_req_pnr ? req_pnr : (have_cap_pnr ? cap_pnr : std::string(""));
    if (!(e = pad_fortran_char(eff_pid, 16, "projid", &pg.projid)).empty()) return "specout: " + e;
    if (!(e = pad_fortran_char(eff_pnr, 4, "projnr", &pg.projnr)).empty()) return "specout: " + e;

    if (!(e = build_plan_points(pg, xy, fk, &ent->specout_plan)).empty()) {
      if (e.find("attestation") != std::string::npos && e.find("swangpu_val") == std::string::npos)
        e += " (recapture the base capsule with current swangpu_val)";
      return "specout: " + e;
    }
    ent->has_specout = true;
    ent->specout_xy = std::move(xy);
    for (int32_t ip = 0; ip < ent->specout_plan.mip; ++ip) {
      const size_t u = static_cast<size_t>(ip);
      ent->specout_xy_index.emplace(
          std::make_pair(canonical_f64_bits(ent->specout_xy[2 * u]), canonical_f64_bits(ent->specout_xy[2 * u + 1])),
          ip);
    }
  }

  // ROI config (default: full grid; DEP, HS, RTP, TM01, DIR, DSPR [+ QB when ISURF != 0] [+ DISSURF when JDSXS > 1])
  ent->roi = RoiRect{0, 0, t.mxc, t.myc};
  std::vector<std::string> kws = stage21_default_qty(ent->meta.has_dissurf, t.isurf != 0);
  const JVal* rspec = r.get("roi");
  if (rspec) {
    if (rspec->t != JVal::kObj) return "roi must be an object";
    if (!(e = sub_keys_ok(*rspec, {"ix0", "iy0", "nx", "ny", "qty"})).empty()) return "roi: " + e;
    int64_t ix0 = 0, iy0 = 0, nx = t.mxc, ny = t.myc;
    if (!(e = get_int(*rspec, "ix0", &ix0, 0, 1000000, false)).empty() ||
        !(e = get_int(*rspec, "iy0", &iy0, 0, 1000000, false)).empty() ||
        !(e = get_int(*rspec, "nx", &nx, 1, 1000000, false)).empty() ||
        !(e = get_int(*rspec, "ny", &ny, 1, 1000000, false)).empty() ||
        !(e = get_str_list(*rspec, "qty", &kws, false)).empty())
      return "roi: " + e;
    ent->roi = RoiRect{static_cast<int32_t>(ix0), static_cast<int32_t>(iy0), static_cast<int32_t>(nx), static_cast<int32_t>(ny)};
  }
  if (!(e = roi_rect_check(ent->roi, t.mxc, t.myc)).empty()) return "roi: " + e;
  ent->qty.clear();
  std::set<int32_t> seen_q;
  for (const std::string& k : kws) {
    int32_t q = -1;
    if (!roi_qty_from_keyword(k, &q)) return "roi: unknown quantity '" + k + "'";
    if (!seen_q.insert(q).second) return "roi: duplicate quantity '" + k + "'";
    if (q == SWG_ROI_QB && t.isurf == 0)
      return "roi: QB requested but breaking is off (ISURF == 0; serial SWAN QB is undefined)";
    if (q == SWG_ROI_QB && t.jqb <= 1) return "roi: QB requested but the deck has no COMPDA(JQB)";
    if ((q == SWG_ROI_UBOT || q == SWG_ROI_URMS) && t.jubot <= 1)
      return "roi: " + k + " requested but the deck has no COMPDA(JUBOT)";
    if (q == SWG_ROI_DISSURF && !ent->meta.has_dissurf)
      return "roi: DISSURF requested but base capsule was not captured with DISSURF (JDSXS <= 1 or LADDS == 0)";
    ent->qty.push_back(q);
  }

  // Probe base tables once to size VRAM & verify table construction cleanly
  M1PosTables base_tab;
  M1PosBuildOptions bopt;
  bopt.force_generic_adddis = force_generic_adddis;
  if (!build_m1pos_tables(ent->in0, bopt, &base_tab, &err)) return err;
  // D-S21-SPEED (lane stage21-fast-rebind): depth-independent structure of the base build, reused by every hour whose
  // KGRPNT_h is a subset of the base KGRPNT (m1pos_fast_rebind; opt-out SWG_SERVE_FAST_REBIND=0). The template sets
  // base_tab.sched_token, so the workers' executors start with the template's schedule resident.
  {
    const char* fr = std::getenv("SWG_SERVE_FAST_REBIND");
    if (fr && std::string(fr) == "0") {
      ent->fast_rebind_why = "disabled (SWG_SERVE_FAST_REBIND=0)";
    } else {
      auto tpl = std::make_shared<M1PosRebindTemplate>();
      std::string twhy;
      if (m1pos_rebind_template_build(ent->in0, &base_tab, tpl.get(), &twhy)) ent->rebind_tpl = std::move(tpl);
      else ent->fast_rebind_why = twhy;
    }
  }

  if (hetero && !ent->rebind_tpl) {
    return "heterogeneous_wlev requires base-topology fast-rebind template (" +
           (ent->fast_rebind_why.empty() ? std::string("unavailable") : ent->fast_rebind_why) + ")";
  }
  const size_t np = static_cast<size_t>(t.mcgrd);
  const size_t nb = static_cast<size_t>(t.nbins());
  const size_t n_ac2 = np * nb;
  const size_t n_compda = np * static_cast<size_t>(t.mcmvar);
  ent->base_ac2.assign(t.ac2, t.ac2 + n_ac2);
  ent->base_compda.assign(t.compda, t.compda + n_compda);
  ent->base_ac2_interior_zero =
      stage21_ac2_interior_is_zero(ent->base_ac2.data(), t.mcgrd, t.nbins(), t.bgridp, ent->meta.nbgrpt);
  fill_nest_grid(ent->in0, *ent->cap0, &ent->ng);

  const int32_t streams = static_cast<int32_t>(req_streams);
  int32_t max_tile = static_cast<int32_t>(req_tile);
  const int32_t max_bpts_est = ent->base_ac2_interior_zero ? ent->meta.nbgrpt : 0;
  const Stage21SlotPinLayout pin_lay_est = Stage21SlotPinLayout::build(
      base_tab, cuda_ && (base_tab.mode == kM1ModeFast), cuda_ && ent->base_ac2_interior_zero, max_bpts_est);
  auto est_stream_budget = [&](int32_t tile) -> uint64_t {
    const int32_t mw = std::max<int32_t>(base_tab.t.max_width, std::min<int32_t>(t.mcgrd, 1024));
    uint64_t b = m1pos_budget_bytes(tile, tile, t.mcgrd, t.mdc, t.msc, base_tab.base.ncols_dev, base_tab.ws_reals, mw,
                                    !base_tab.sbot.empty(), !base_tab.coslat.empty(), base_tab.base.iwind != 0,
                                    base_tab.forcing.frozen_p_ok, base_tab.base.itriad, base_tab.base.triad.msc4d,
                                    static_cast<int32_t>(base_tab.af11.size()), false, base_tab.has_dyndep_itfre, base_tab.has_sl,
                                    hetero ? tile : 1, base_tab.base.iquad, base_tab.xnl_plan_bytes) +
                 (64ull << 20);
    // E54a: levels/graph allocate max_width * tile worker slots (above the 2048 queue cap in m1pos_budget_bytes).
    if (cuda_ && (executor == "levels" || executor == "graph")) {
      const uint64_t lg_slots = static_cast<uint64_t>(base_tab.t.max_width) * static_cast<uint64_t>(tile);
      if (lg_slots > 2048ull) {
        int64_t est_sr = base_tab.ws_reals;
        if (base_tab.mode == kM1ModeFast && !base_tab.has_dyndep_itfre && !base_tab.has_sl) {
          int64_t cr = 0;
          if (base_tab.base.itriad == 1) cr += 2 * static_cast<int64_t>(t.mdc) * base_tab.base.triad.lta_rows;
          int64_t nl = 0;
          if (base_tab.base.iquad != 0 || base_tab.precor_saved.iquad != 0)
            nl = std::max(nl, snl2_compact_scratch_reals(base_tab.base.snl2, t.mdc));
          if (base_tab.base.itriad == 1) nl = std::max<int64_t>(nl, t.msc);
          if (base_tab.base.itriad == 5) nl = std::max(nl, dcta_otf_tmp_reals(t.msc, base_tab.base.triad.msc4d));
          est_sr = cr + nl;
        }
        b += (lg_slots - 2048ull) * static_cast<uint64_t>(est_sr + 2 * kTSlotGuard) * sizeof(real);
      }
    }
    return b;
  };
  const uint64_t specout_dev_est =
      ent->has_specout
          ? (static_cast<uint64_t>(ent->specout_plan.mip) * static_cast<uint64_t>(sizeof(PlanPoint)) +
             static_cast<uint64_t>(ent->specout_plan.msc) * uint64_t(4) +
             static_cast<uint64_t>(ent->specout_plan.mip) * uint64_t(8) +
             static_cast<uint64_t>(ent->specout_plan.mip) * static_cast<uint64_t>(ent->specout_plan.mdc) *
                 static_cast<uint64_t>(ent->specout_plan.msc) * uint64_t(4) +
             uint64_t(4) + (uint64_t(1) << 20))
          : uint64_t(0);
  std::string tile_limited_by = user_set_tile ? "explicit" : "max";
  if (!user_set_tile) {
    if (hetero) {
      max_tile = cuda_ ? kStage21MaxTile : 4;
      if (cuda_) {
        std::string dn;
        int ma = 0, mi = 0;
        size_t free_b = 0, total_b = 0;
        if (dev_info(&dn, &ma, &mi, &free_b, &total_b).empty() && free_b > (256ull << 20)) {
          const uint64_t roi_est =
              static_cast<uint64_t>(ent->roi.nx) * static_cast<uint64_t>(ent->roi.ny) * ent->qty.size() * 4ull + (16ull << 20);
          const uint64_t vram_target = (static_cast<uint64_t>(free_b) * 3ull) / 4ull;
          const uint64_t n_slabs = (streams == 1) ? 2ull : 1ull;
          while (max_tile > 1) {
            const uint64_t need_vram =
                static_cast<uint64_t>(streams) * (est_stream_budget(max_tile) + roi_est + specout_dev_est);
            const uint64_t need_host = static_cast<uint64_t>(streams) * n_slabs * static_cast<uint64_t>(max_tile) *
                                       static_cast<uint64_t>(pin_lay_est.total_bytes);
            if (need_vram <= vram_target && need_host <= max_pin_bytes) break;
            --max_tile;
          }
          if (max_tile < kStage21MaxTile) {
            const int32_t next_t = max_tile + 1;
            const uint64_t next_vram =
                static_cast<uint64_t>(streams) * (est_stream_budget(next_t) + roi_est + specout_dev_est);
            tile_limited_by = (next_vram > vram_target) ? "vram" : "pin";
          } else {
            tile_limited_by = "max";
          }
        } else {
          max_tile = 4;
          tile_limited_by = "vram";
        }
      }
    } else {
      max_tile = cuda_ ? (streams > 1 ? 4 : 8) : 1;
      if (cuda_) {
        std::string dn;
        int ma = 0, mi = 0;
        size_t free_b = 0, total_b = 0;
        if (dev_info(&dn, &ma, &mi, &free_b, &total_b).empty() && free_b > (256ull << 20)) {
          const uint64_t roi_est =
              static_cast<uint64_t>(ent->roi.nx) * static_cast<uint64_t>(ent->roi.ny) * ent->qty.size() * 4ull + (16ull << 20);
          const int32_t cap0 = max_tile;
          while (max_tile > 1) {
            const uint64_t need =
                static_cast<uint64_t>(streams) * (est_stream_budget(max_tile) + roi_est + specout_dev_est) + (192ull << 20);
            if (need <= static_cast<uint64_t>(free_b)) break;
            --max_tile;
          }
          if (max_tile < cap0) tile_limited_by = "vram";
        }
      }
    }
  }
  if (hetero && cuda_) {
    const uint64_t n_slabs = (streams == 1) ? 2ull : 1ull;
    const uint64_t need_host_final = static_cast<uint64_t>(streams) * n_slabs * static_cast<uint64_t>(max_tile) *
                                     static_cast<uint64_t>(pin_lay_est.total_bytes);
    if (need_host_final > max_pin_bytes) {
      return "heterogeneous_wlev: pinned host staging requires " + std::to_string(need_host_final) +
             " bytes for tile=" + std::to_string(max_tile) + " (streams=" + std::to_string(streams) +
             ", slabs=" + std::to_string(n_slabs) + "), exceeding max_pin_bytes=" + std::to_string(max_pin_bytes);
    }
  }
  ent->streams = streams;
  ent->max_tile = max_tile;
  ent->ndepth = hetero ? max_tile : 1;
  ent->prep_threads = eff_prep_threads;
  ent->heterogeneous_wlev = hetero;
  ent->force_generic_adddis = force_generic_adddis;
  ent->executor = executor;
  ent->mapping = mapping;
  ent->stream_budget_bytes = est_stream_budget(max_tile);

  std::vector<int32_t> roi_nodes;
  roi_rect_nodes(ent->roi, t.mxc, &roi_nodes);
  SwgRoiGrid rg{SWG_ROI_ABI_VERSION, t.mxc, t.myc, t.mcgrd, t.mdc, t.msc, t.kgrpnt, t.spcsig, t.spcdir};
  SwgRoiSwanParams rp;
  swg_roi_default_params(&rp);
  rp.ddir = t.ddir;
  rp.frintf = t.frintf;
  rp.frinth = ent->in0.frinth;
  rp.pwtail1 = t.pwtail[0];
  rp.pi = t.pi;
  rp.dnorth = ent->meta.dnorth;
  rp.alcq = ent->meta.alpc;
  rp.depmin = t.depmin;
  rp.rho = ent->meta.rho;
  rp.grav = t.grav;
  rp.bnaut = ent->meta.bnaut;
  rp.inrhog = ent->meta.inrhog;
  rp.optg = t.optg;
  rp.oned = t.oned;
  rp.kreptx = t.kreptx;
  rp.icur = t.icur;
  rp.iqcm = t.iqcm;
  rp.outpar_window = 0;
  for (int32_t q = 0; q < SWG_ROI_NQTY; ++q) ent->ovexcv[q] = rp.ovexcv[q];
  SwgRoiSelection rsel{SWG_ROI_ABI_VERSION, 1, static_cast<int32_t>(roi_nodes.size()), roi_nodes.data(),
                       static_cast<int32_t>(ent->qty.size()), ent->qty.data(), 0, nullptr, SWG_ROI_LAYOUT_DIR_FAST, 0, 0};

  DevTxn tx(this);
  int64_t total_dev_allocs = 0;
  int64_t total_dev_bytes = 0;
  int64_t total_specout_dev_bytes = 0;
  const uint32_t base_wlev_bits = stage21_wlev_bits(ent->meta.base_wlev);
  ent->workers.reserve(static_cast<size_t>(streams));
  for (int32_t w = 0; w < streams; ++w) {
    auto wk = std::make_unique<Stage21Worker>();
    wk->wlev_compda = ent->base_compda;
    wk->in = ent->in0;
    wk->in.t.compda = wk->wlev_compda.data();
    wk->tab = base_tab;
    wk->bound_valid = true;
    wk->bound_wlev_bits = base_wlev_bits;

    wk->exec = make_m1pos_exec(cuda_ ? "cuda" : "cpu", wk->tab.mode, false, &err);
    if (!wk->exec) return err;
    TExecSpec spec;
    spec.ncase = max_tile;
    spec.tab = &wk->tab.t;
    spec.spcsig = t.spcsig;
    spec.ac1 = false;
    spec.executor = executor;
    spec.mapping = mapping;
    spec.budget_bytes = est_stream_budget(max_tile);
    M1PosExecOptions eopt;
    eopt.canary = kM1CanaryNone;
    eopt.frozen_p = true;
    eopt.adddis_path = kM1AdddisPathAuto;
    eopt.nforcing = max_tile;
    eopt.ndepth = ent->ndepth;
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
    if (cuda_) {
      const int32_t max_bpts = ent->base_ac2_interior_zero ? ent->meta.nbgrpt : 0;
      if (!m1pos_cuda_create_stream_rebindable(wk->exec.get(), spec, wk->tab, eopt, max_bpts, &err)) return err;
    } else {
      if (!wk->exec->create_m1pos(spec, wk->tab, eopt, &err)) return err;
    }
#else
    if (!wk->exec->create_m1pos(spec, wk->tab, eopt, &err)) return err;
#endif
    SwgRoiPlan* rplan = nullptr;
    const int32_t rst = swg_roi_plan_create(cuda_ ? SWG_ROI_BACKEND_CUDA : SWG_ROI_BACKEND_CPU, &rg, &rp, &rsel, &rplan);
    if (rst != SWG_ROI_OK || !rplan) return std::string("roi plan: ") + swg_roi_last_error(nullptr);
    wk->roi_plan.reset(rplan);

    if (!cuda_ || !ent->base_ac2_interior_zero) wk->work_ac2.resize(n_ac2);
    wk->work_cols.resize(static_cast<size_t>(wk->tab.base.ncols_dev) * np);
    if (!cuda_) wk->h_cols.assign(4 * np, 0.f);
    wk->roi_values.resize(roi_nodes.size() * ent->qty.size());
    wk->slot_compda.assign(static_cast<size_t>(max_tile), std::vector<float>(n_compda));
    if (hetero) {
      wk->prep_pool.resize(static_cast<size_t>(eff_prep_threads));
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
      if (cuda_) {
        const Stage21SlotPinLayout lay = Stage21SlotPinLayout::build(
            wk->tab, wk->exec->smem_tile_active(), ent->base_ac2_interior_zero,
            ent->base_ac2_interior_zero ? ent->meta.nbgrpt : 0);
        wk->slot_pin_bytes = lay.total_bytes;
        const int n_slabs = (streams == 1) ? 2 : 1;
        const size_t slab_b = static_cast<size_t>(max_tile) * lay.total_bytes;
        const uint64_t total_pin_b = static_cast<uint64_t>(streams) * static_cast<uint64_t>(n_slabs) *
                                     static_cast<uint64_t>(slab_b);
        if (total_pin_b > max_pin_bytes) {
          return "heterogeneous_wlev: pinned host staging (" + std::to_string(total_pin_b) +
                 " bytes) exceeds max_pin_bytes=" + std::to_string(max_pin_bytes);
        }
        for (int sb = 0; sb < n_slabs; ++sb) {
          if (!m1pos_cuda_host_alloc(slab_b, &wk->stage_pin[sb].ptr, &err)) return err;
          wk->stage_pin[sb].bytes = slab_b;
        }
      }
#endif
    }

    if (cuda_) {
      if (ent->has_specout) {
        wk->specout_cx = std::make_unique<CudaExtractor>();
        if (!(e = wk->specout_cx->prepare(ent->specout_plan)).empty()) return "specout: " + e;
      }
      const int64_t ab = static_cast<int64_t>(wk->exec->report().arena_bytes);
      SwgRoiSizes rz{};
      swg_roi_plan_sizes(wk->roi_plan.get(), 1, &rz);
      if (w == 0) ent->arena_bytes_per_stream = ab;
      tx.count_external(1, ab);
      tx.count_external(1, rz.total_bytes);
      total_dev_allocs += 2;
      total_dev_bytes += ab + rz.total_bytes;
      if (wk->specout_cx) {
        const int64_t sb = wk->specout_cx->bytes_device();
        tx.count_external(6, sb);
        total_dev_allocs += 6;
        total_dev_bytes += sb;
        total_specout_dev_bytes += sb;
      }
    }
    ent->workers.push_back(std::move(wk));
  }
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
  // Explicitly order legacy-stream ROI plan uploads before any non-blocking worker stream reads them.
  if (cuda_ && !m1pos_cuda_device_sync(&err)) return err;
#endif
  ent->dev_allocs_tracked = total_dev_allocs;
  ent->dev_bytes_tracked = total_dev_bytes;
  ent->specout_dev_bytes_total = total_specout_dev_bytes;

  std::string q_json = "[";
  for (size_t i = 0; i < ent->qty.size(); ++i) {
    if (i > 0) q_json += ",";
    const char* mn = roi_qty_matname(ent->qty[i]);
    q_json += json_quote(mn ? mn : "unknown");
  }
  q_json += "]";

  const bool smem_act = !ent->workers.empty() && ent->workers[0]->exec->smem_tile_active();
  const bool nodia_act = !ent->workers.empty() && ent->workers[0]->exec->no_dia_active();
  const bool qtl2_act = !ent->workers.empty() && ent->workers[0]->exec->stored_qtl2_active();
  const char* mode_str = (base_tab.mode == kM1ModeFast)
                             ? "fast"
                             : ((base_tab.mode == kM1ModeAdddis) ? "adddis" : "wcap_prod");
  uint64_t slot_pin_b = 0, pinned_tot = 0;
  if (!ent->workers.empty()) slot_pin_b = static_cast<uint64_t>(ent->workers[0]->slot_pin_bytes);
  for (const auto& wk : ent->workers) {
    pinned_tot += static_cast<uint64_t>(wk->stage_pin[0].bytes) + static_cast<uint64_t>(wk->stage_pin[1].bytes);
  }
  *o = ",\"name\":" + json_quote(name) + ",\"mcgrd\":" + std::to_string(t.mcgrd) + ",\"mxc\":" + std::to_string(t.mxc) +
       ",\"myc\":" + std::to_string(t.myc) + ",\"mdc\":" + std::to_string(t.mdc) + ",\"msc\":" + std::to_string(t.msc) +
       ",\"nbgrpt\":" + std::to_string(ent->meta.nbgrpt) + ",\"nbspec\":" + std::to_string(ent->meta.nbspec) +
       ",\"base_kgrpnt_nodes\":" + std::to_string(t.mcgrd - 1) + ",\"max_hours\":" + std::to_string(kStage21MaxHours) +
       ",\"bottom_verified_nodes\":" + std::to_string(ent->bottom_verified_nodes) +
       ",\"cgrid_node_exact\":" + (ent->cgrid_node_exact ? "true" : "false") +
       ",\"wind_inpgrid\":" + (ent->wind_inpgrid_ok ? "true" : "false") +
       (ent->wind_inpgrid_ok ? ",\"wind_inpgrid_mxg\":" + std::to_string(ent->wind_ingrids.g5.mxg) +
                                   ",\"wind_inpgrid_myg\":" + std::to_string(ent->wind_ingrids.g5.myg)
                             : std::string()) +
       ",\"streams\":" + std::to_string(streams) + ",\"max_tile\":" + std::to_string(max_tile) +
       ",\"effective_tile\":" + std::to_string(max_tile) + ",\"ndepth\":" + std::to_string(ent->ndepth) +
       ",\"heterogeneous_wlev\":" + (hetero ? "true" : "false") +
       ",\"prep_threads\":" + std::to_string(eff_prep_threads) +
       ",\"slot_pin_bytes\":" + std::to_string(slot_pin_b) +
       ",\"pinned_total\":" + std::to_string(pinned_tot) +
       ",\"max_pin_bytes\":" + std::to_string(max_pin_bytes) +
       ",\"tile_limited_by\":" + json_quote(tile_limited_by) +
       ",\"mode\":" + json_quote(mode_str) +
       ",\"stored_qtl2_active\":" + (qtl2_act ? "true" : "false") +
       ",\"smem_tile\":" + (smem_act ? "true" : "false") + ",\"no_dia\":" + (nodia_act ? "true" : "false") +
       ",\"dsxs_fast\":" + (base_tab.base.dsxs_fast != 0 ? "true" : "false") +
       ",\"executor\":" + json_quote(executor) + ",\"mapping\":" + json_quote(mapping) +
       ",\"admission\":" + json_quote(ent->admission) + ",\"base_wlev\":" + num9(ent->meta.base_wlev) +
       ",\"has_dissurf\":" + (ent->meta.has_dissurf ? "true" : "false") + ",\"qty\":" + q_json +
       ",\"roi_nodes\":" + std::to_string(roi_nodes.size()) +
       ",\"specout_points\":" + std::to_string(ent->has_specout ? ent->specout_plan.mip : 0) +
       ",\"specout_freq_kind\":" +
       json_quote(ent->has_specout ? (ent->specout_plan.header.freq_kind == kAFreq ? "abs" : "rel") : "") +
       ",\"specout_bytes_device\":" + std::to_string(ent->specout_dev_bytes_total) +
       ",\"arena_bytes_per_stream\":" + std::to_string(ent->arena_bytes_per_stream) +
       ",\"device_bytes_added\":" + std::to_string(total_dev_bytes) + ",\"load_us\":" + num(us_since(t0)) +
       ",\"fast_rebind\":" + (ent->rebind_tpl ? "true" : "false") +
       (ent->rebind_tpl ? std::string() : ",\"fast_rebind_why\":" + json_quote(ent->fast_rebind_why));

  stage21_.emplace(name, std::move(ent));
  tx.commit();
  return "";
}

// DECISIONS_STAGE21 #28: typed failure object on ok:false (code, advance_status, fallback, tile, hours, labels).
// advance_status follows swg.h: validation -> -2 (SWG_ERR_STATE), io -> -3 (SWG_ERR_IO), refused & non_finite ->
// -4 (SWG_ERR_NO_FALLBACK: fail closed, no CPU fallback in swg-serve).
std::string Server::op_run_stage21(const JVal& r, std::string* o) {
  Stage21Failure f;
  const std::string e = op_run_stage21_body(r, o, &f);
  if (e.empty()) return e;
  std::string code = f.code;
  if (code.empty()) code = (f.phase == 3) ? "io" : (f.phase == 2) ? "refused" : "validation";
  const int32_t adv = (code == "validation") ? -2 : (code == "io") ? -3 : -4;
  std::sort(f.hour_indices.begin(), f.hour_indices.end());
  f.hour_indices.erase(std::unique(f.hour_indices.begin(), f.hour_indices.end()), f.hour_indices.end());
  const JVal* hj = r.get("hours");
  std::string hi = "[", hl = "[";
  for (size_t i = 0; i < f.hour_indices.size(); ++i) {
    const int32_t h = f.hour_indices[i];
    std::string lab;
    if (hj && hj->t == JVal::kArr && h >= 0 && static_cast<size_t>(h) < hj->a.size() && hj->a[static_cast<size_t>(h)].t == JVal::kObj) {
      const JVal* lj = hj->a[static_cast<size_t>(h)].get("label");
      if (lj && lj->t == JVal::kStr) lab = lj->s;
    }
    if (i > 0) {
      hi += ",";
      hl += ",";
    }
    hi += std::to_string(h);
    hl += json_quote(lab);
  }
  hi += "]";
  hl += "]";
  std::string reason = f.reason;
  if (reason.empty()) {
    reason = e;
    if (reason.compare(0, 6, "hours[") == 0) {
      const size_t p = reason.find("]: ");
      if (p != std::string::npos) reason = reason.substr(p + 3);
    }
  }
  // emax_clamp: exact SINTGRL clamp count from the uncovered-arm report ("emax_clamp: N"), 0 when absent
  int64_t emax = 0;
  {
    const size_t p = reason.find("emax_clamp: ");
    if (p != std::string::npos) emax = std::strtoll(reason.c_str() + p + 12, nullptr, 10);
  }
  const bool nonfin = (code == "non_finite") || reason.find("non_finite: ") != std::string::npos;
  // outputs_written: exact numeric Phase-3b renameat commit count (never parsed from path text)
  const int64_t written = (f.phase == 3) ? static_cast<int64_t>(f.outputs_written) : 0;
  s21_failure_json_ = ",\"outputs_written\":" + std::to_string(written) + ",\"failure\":{\"code\":" + json_quote(code) +
                      ",\"advance_status\":" + std::to_string(adv) + ",\"fallback\":\"none\",\"gpu_admitted\":" +
                      (f.phase >= 2 ? "true" : "false") + ",\"reason\":" + json_quote(reason) +
                      ",\"error\":" + json_quote(e) + ",\"non_finite\":" + (nonfin ? "true" : "false") +
                      ",\"emax_clamp\":" + std::to_string(emax) +
                      ",\"tile_id\":" + (f.tile_id >= 0 ? std::to_string(f.tile_id) : "null") +
                      ",\"hour_indices\":" + hi + ",\"hour_labels\":" + hl + "}";
  return e;
}

std::string Server::op_run_stage21_body(const JVal& r, std::string* o, Stage21Failure* fail) {
  std::string e = keys_ok(r, {"name", "hours", "group_by_wlev", "job"});
  if (!e.empty()) return e;
  std::string name, job;
  bool group_by_wlev = true;
  if (!(e = get_str(r, "name", &name)).empty() || !(e = get_bool(r, "group_by_wlev", &group_by_wlev, false)).empty() ||
      !(e = get_str(r, "job", &job, false)).empty())
    return e;
  auto it = stage21_.find(name);
  if (it == stage21_.end()) return "unknown stage21 basin '" + name + "'";
  Stage21Entry& ent = *it->second;
  for (size_t wi = 0; wi < ent.workers.size(); ++wi) {
    if (ent.workers[wi]->fatal_retired) {
      fail->phase = 2;
      fail->code = "refused";
      return "stage21 basin '" + name + "' stream " + std::to_string(wi) +
             " is retired after a fatal CUDA stream sync failure; unload and reload basin";
    }
  }

  const JVal* hj = r.get("hours");
  if (!hj || hj->t != JVal::kArr || hj->a.empty() || static_cast<int32_t>(hj->a.size()) > kStage21MaxHours)
    return "'hours' must be a non-empty array of 1.." + std::to_string(kStage21MaxHours) + " objects";

  const auto t_wall0 = Clock::now();
  const TInput& t0 = ent.in0.t;
  const Stage21BaseMeta& meta = ent.meta;
  const size_t np = static_cast<size_t>(t0.mcgrd);
  const size_t nb = static_cast<size_t>(t0.nbins());
  const size_t n_ac2 = np * nb;
  const size_t H = hj->a.size();
  const bool need_wind = (t0.iwind != 0);
  const bool varwi = need_wind && (ent.in0.varwi != 0);
  const float base_wx0 = varwi ? ent.base_compda[static_cast<size_t>(meta.jwx2 - 1) * np] : 0.f;
  const float base_wy0 = varwi ? ent.base_compda[static_cast<size_t>(meta.jwy2 - 1) * np] : 0.f;

  struct HourInput {
    float wlev = 0.f;
    std::string output;
    std::string specout_out;
    std::vector<int32_t> specout_idx;  // empty = all loaded specout points; non-empty = subset/order indices
    std::string label;
    std::vector<float> wx, wy;
    float u10 = 0.f, wdic = 0.f;
    std::vector<float> bspecs;
    int32_t mask_id = -1;  // index into masks/binds (-1 = unmasked base KGRPNT)
    uint32_t mask_crc = 0;
  };
  std::vector<HourInput> hours(H);
  // #27 distinct raw wet masks (exact bytes; CRC-32 is only the lookup bucket) and their CGBOUN binds
  const int32_t ngrid = t0.mxc * t0.myc;
  std::vector<std::vector<uint8_t>> masks;
  std::vector<Stage21WetMaskBind> binds;
  std::multimap<uint32_t, int32_t> mask_by_crc;
  std::vector<float> bot_scratch;
  int32_t base_active = 0;
  for (int32_t i = 0; i < ngrid; ++i) base_active += (t0.kgrpnt[i] > 1) ? 1 : 0;
  auto hdesc = [&](const std::vector<int32_t>& idx) {
    std::string d = "hours=[";
    for (size_t i = 0; i < idx.size(); ++i) {
      if (i > 0) d += ",";
      const int32_t hh = idx[i];
      d += std::to_string(hh);
      if (!hours[static_cast<size_t>(hh)].label.empty()) d += ":" + hours[static_cast<size_t>(hh)].label;
    }
    return d + "]";
  };
  std::vector<float> wlevs(H, 0.f);
  std::set<OutputKey> uniq_out;
  bool batch_has_bnd_coords = ent.have_pinned_bnd_coords;
  Stage21BndCoords batch_bnd_coords = ent.pinned_bnd_coords;
  bool batch_verified_bn = ent.have_verified_boundnest;
  Stage21BndCoords batch_verified_bn_coords = ent.verified_boundnest_coords;

  // Phase 1: strictly validate and read ALL per-hour inputs upfront before touching GPU or writing any file.
  // Step 1a: sequential JSON/schema/output validation (preserves exact lowest-hour error precedence).
  Stage21ThreadPool pool(ent.prep_threads);
  struct HourP1Spec {
    const JVal* mj = nullptr;
    std::string specout_pts_path;
    bool has_varwi = false;
    std::string wpath, wcrc;
    int64_t wbytes = 0;
    Stage21WindFormat wfmt = Stage21WindFormat::kMcgrd;
    int32_t bnd_mode = 0;  // 1=spc_paths, 2=swnb, 3=action_bin
    std::vector<std::string> spc_paths, spc_crcs;
    const JVal* j_swnb = nullptr;
    const JVal* j_bin = nullptr;
  };
  std::vector<HourP1Spec> p1s(H);
  std::vector<std::string> p1_err(H);
  std::vector<std::string> p1_code(H);
  size_t h_parse_end = H;
  for (size_t h = 0; h < H; ++h) {
    const std::string hp = "hours[" + std::to_string(h) + "]: ";
    auto set_p1 = [&](const std::string& msg, const char* code = "") {
      p1_err[h] = msg;
      p1_code[h] = code;
      h_parse_end = h;
    };
    const JVal& obj = hj->a[h];
    if (obj.t != JVal::kObj) { set_p1(hp + "must be an object"); break; }
    if (!(e = sub_keys_ok(obj, {"wlev", "output", "specout_out", "specout_points_file", "specout_indices",
                                "wind", "bnd", "label", "wet_mask"})).empty()) {
      set_p1(hp + e);
      break;
    }
    double wlev_d = 0.0;
    if (!(e = get_num(obj, "wlev", &wlev_d)).empty() ||
        !(e = get_str(obj, "label", &hours[h].label, false)).empty()) {
      set_p1(hp + e);
      break;
    }
    const bool has_spec_out = obj.get("specout_out") != nullptr;
    const bool has_spec_pf = obj.get("specout_points_file") != nullptr;
    const bool has_spec_idx = obj.get("specout_indices") != nullptr;
    if (!ent.has_specout) {
      if (has_spec_out || has_spec_pf || has_spec_idx) {
        set_p1(hp + "specout_out requires load_stage21 'specout'", "validation");
        break;
      }
      if (!(e = get_str(obj, "output", &hours[h].output, true)).empty()) {
        set_p1(hp + e);
        break;
      }
    } else {
      if (!(e = get_str(obj, "output", &hours[h].output, false)).empty() ||
          !(e = get_str(obj, "specout_out", &hours[h].specout_out, false)).empty()) {
        set_p1(hp + e);
        break;
      }
      if (hours[h].output.empty() && hours[h].specout_out.empty()) {
        set_p1(hp + "hour must provide at least one of 'output' or 'specout_out'");
        break;
      }
      if (has_spec_pf && has_spec_idx) {
        set_p1(hp + "specify at most one of 'specout_points_file' or 'specout_indices'");
        break;
      }
      if ((has_spec_pf || has_spec_idx) && hours[h].specout_out.empty()) {
        set_p1(hp + "'specout_points_file'/'specout_indices' requires 'specout_out'");
        break;
      }
      if (has_spec_pf) {
        if (!(e = get_str(obj, "specout_points_file", &p1s[h].specout_pts_path, true)).empty()) {
          set_p1(hp + e);
          break;
        }
      } else if (has_spec_idx) {
        const JVal* ij = obj.get("specout_indices");
        if (!ij || ij->t != JVal::kArr || ij->a.empty()) {
          set_p1(hp + "'specout_indices' must be a non-empty array of integers");
          break;
        }
        if (ij->a.size() > static_cast<size_t>(kMaxAsciiLoc)) {
          set_p1(hp + "'specout_indices' exceeds SWAN I6 ASCII limit (" + std::to_string(kMaxAsciiLoc) + ")");
          break;
        }
        if (int64_t(ij->a.size()) * int64_t(ent.specout_plan.mdc) * int64_t(ent.specout_plan.msc) > kMaxValues) {
          set_p1(hp + "'specout_indices' n_loc*msc*mdc exceeds kMaxValues");
          break;
        }
        hours[h].specout_idx.resize(ij->a.size());
        bool bad_idx = false;
        for (size_t k = 0; k < ij->a.size(); ++k) {
          const JVal& v = ij->a[k];
          if (v.t != JVal::kNum || !std::isfinite(v.n) || v.n != std::floor(v.n) || v.n < 0.0 ||
              v.n >= static_cast<double>(ent.specout_plan.mip)) {
            set_p1(hp + "specout_indices[" + std::to_string(k) + "] must be an integer in [0, " +
                   std::to_string(ent.specout_plan.mip - 1) + "]");
            bad_idx = true;
            break;
          }
          hours[h].specout_idx[k] = static_cast<int32_t>(v.n);
        }
        if (bad_idx) break;
      }
    }
    const float wf = static_cast<float>(wlev_d);
    if (!std::isfinite(wlev_d) || !std::isfinite(wf)) { set_p1(hp + "wlev is not finite"); break; }
    hours[h].wlev = (wf == 0.f) ? 0.f : wf;
    wlevs[h] = hours[h].wlev;
    p1s[h].mj = obj.get("wet_mask");
    if (!hours[h].specout_out.empty() && p1s[h].mj != nullptr) {
      set_p1(hp + "specout_out is not supported with wet_mask (SPECOUT plan uses static base KGRPNT)", "refused");
      break;
    }

    if (!hours[h].output.empty()) {
      OutputKey okey;
      if (!(e = resolve_output_key(hours[h].output, &okey)).empty()) { set_p1(hp + "output: " + e); break; }
      if (!uniq_out.insert(okey).second) { set_p1(hp + "duplicate output path '" + hours[h].output + "'"); break; }
    }
    if (!hours[h].specout_out.empty()) {
      OutputKey skey;
      if (!(e = resolve_output_key(hours[h].specout_out, &skey)).empty()) { set_p1(hp + "specout_out: " + e); break; }
      if (!uniq_out.insert(skey).second) {
        set_p1(hp + "duplicate output/specout_out path '" + hours[h].specout_out + "'");
        break;
      }
    }

    // Wind metadata validation
    const JVal* wj = obj.get("wind");
    if (!need_wind) {
      if (wj) { set_p1(hp + "deck has IWIND=0; 'wind' must not be provided"); break; }
    } else {
      if (!wj || wj->t != JVal::kObj) { set_p1(hp + "missing 'wind' object"); break; }
      if (varwi) {
        if (!(e = sub_keys_ok(*wj, {"path", "bytes", "crc32", "format"})).empty()) { set_p1(hp + "wind: " + e); break; }
        std::string wpath, wcrc, wfmt = "mcgrd";
        int64_t wbytes = 0;
        if (!(e = get_str(*wj, "path", &wpath)).empty() ||
            !(e = get_int(*wj, "bytes", &wbytes, 1, opt_.max_file_bytes)).empty() ||
            !(e = get_str(*wj, "crc32", &wcrc)).empty() ||
            !(e = get_str(*wj, "format", &wfmt, false)).empty()) {
          set_p1(hp + "wind: " + e);
          break;
        }
        if (wcrc.size() != 8 || wcrc.find_first_not_of("0123456789abcdef") != std::string::npos) {
          set_p1(hp + "wind: crc32 must be 8 lowercase hex digits");
          break;
        }
        Stage21WindFormat fmt = Stage21WindFormat::kMcgrd;
        int64_t expect_b = static_cast<int64_t>(np) * 8;
        if (wfmt == "mcgrd") {
          fmt = Stage21WindFormat::kMcgrd;
          expect_b = static_cast<int64_t>(np) * 8;
        } else if (wfmt == "grid") {
          fmt = Stage21WindFormat::kGrid;
          expect_b = static_cast<int64_t>(t0.mxc) * static_cast<int64_t>(t0.myc) * 8;
        } else if (wfmt == "inpgrid") {
          // lane stage21-h115-fix (D-S21-H115) + Critique #7 F4 fix: direct caller to recapture base capsule with current swangpu_val
          if (!ent.wind_inpgrid_ok) {
            set_p1(hp + "wind: format 'inpgrid' needs a capsule with the INPGRID WIND geometry (WIND.G5/WIND.G6, "
                        "regular IGTYPE 1) and COSWC/SINWC; load_stage21 reported wind_inpgrid=false (recapture the "
                        "base capsule with current swangpu_val)",
                   "refused");
            break;
          }
          fmt = Stage21WindFormat::kInpGrid;
          const uint64_t gmx = static_cast<uint64_t>(ent.wind_ingrids.g5.mxg > 0 ? ent.wind_ingrids.g5.mxg : 0);
          const uint64_t gmy = static_cast<uint64_t>(ent.wind_ingrids.g5.myg > 0 ? ent.wind_ingrids.g5.myg : 0);
          if (gmx == 0 || gmy == 0 || gmx > static_cast<uint64_t>(opt_.max_file_bytes) / 8u / gmy) {
            set_p1(hp + "wind: INPGRID WIND MXG x MYG x 8 exceeds max_file_bytes", "refused");
            break;
          }
          expect_b = static_cast<int64_t>(gmx * gmy * 8u);
        } else {
          set_p1(hp + "wind: unknown format '" + wfmt + "' (mcgrd | grid | inpgrid)");
          break;
        }
        if (wbytes != expect_b) {
          set_p1(hp + "wind: declared " + std::to_string(wbytes) + " bytes, expected " + std::to_string(expect_b));
          break;
        }
        p1s[h].has_varwi = true;
        p1s[h].wpath = std::move(wpath);
        p1s[h].wcrc = std::move(wcrc);
        p1s[h].wbytes = wbytes;
        p1s[h].wfmt = fmt;
      } else {
        if (!(e = sub_keys_ok(*wj, {"u10", "wdic"})).empty()) { set_p1(hp + "wind: " + e); break; }
        double u10d = 0.0, wdicd = 0.0;
        if (!(e = get_num(*wj, "u10", &u10d)).empty() || !(e = get_num(*wj, "wdic", &wdicd)).empty()) {
          set_p1(hp + "wind: " + e);
          break;
        }
        const float u10f = static_cast<float>(u10d), wdicf = static_cast<float>(wdicd);
        if (!std::isfinite(u10d) || !std::isfinite(u10f) || u10f < 0.f || !std::isfinite(wdicd) || !std::isfinite(wdicf)) {
          set_p1(hp + "wind: u10/wdic not finite or u10 < 0");
          break;
        }
        hours[h].u10 = u10f;
        hours[h].wdic = wdicf;
      }
    }

    // Boundary metadata validation
    const JVal* bj = obj.get("bnd");
    if (!bj || bj->t != JVal::kObj) { set_p1(hp + "missing 'bnd' object"); break; }
    if (!(e = sub_keys_ok(*bj, {"spc_paths", "crc32s", "swnb", "action_bin"})).empty()) { set_p1(hp + "bnd: " + e); break; }
    const JVal* j_spc = bj->get("spc_paths");
    const JVal* j_crc = bj->get("crc32s");
    const JVal* j_swnb = bj->get("swnb");
    const JVal* j_bin = bj->get("action_bin");
    const int n_modes = (j_spc ? 1 : 0) + (j_swnb ? 1 : 0) + (j_bin ? 1 : 0);
    if (n_modes != 1) { set_p1(hp + "bnd: specify exactly one of 'spc_paths', 'swnb', or 'action_bin'"); break; }
    if (j_crc && !j_spc) { set_p1(hp + "bnd: 'crc32s' is only valid with 'spc_paths'"); break; }
    if (j_spc) {
      if (!(e = get_str_list(*bj, "spc_paths", &p1s[h].spc_paths, true, static_cast<size_t>(kMaxLoc))).empty()) {
        set_p1(hp + "bnd: " + e);
        break;
      }
      if (j_crc) {
        if (!(e = get_str_list(*bj, "crc32s", &p1s[h].spc_crcs, true, static_cast<size_t>(kMaxLoc))).empty()) {
          set_p1(hp + "bnd: " + e);
          break;
        }
        if (p1s[h].spc_crcs.size() != p1s[h].spc_paths.size()) {
          set_p1(hp + "bnd: crc32s length != spc_paths length");
          break;
        }
        bool bad_crc = false;
        for (const std::string& c : p1s[h].spc_crcs)
          if (c.size() != 8 || c.find_first_not_of("0123456789abcdef") != std::string::npos) {
            set_p1(hp + "bnd: crc32s entries must be 8 lowercase hex digits");
            bad_crc = true;
            break;
          }
        if (bad_crc) break;
      }
      p1s[h].bnd_mode = 1;
    } else if (j_swnb) {
      p1s[h].bnd_mode = 2;
      p1s[h].j_swnb = j_swnb;
    } else {
      p1s[h].bnd_mode = 3;
      p1s[h].j_bin = j_bin;
    }
  }

  // Step 1b: parallel file reads, CRC32, SWRBC/SVALQI wind, and .spc/swnb/action_bin parsing across prep_threads.
  std::vector<std::vector<uint8_t>> hour_raw_masks(h_parse_end);
  std::vector<uint8_t> hour_has_coords(h_parse_end, 0);
  std::vector<Stage21BndCoords> hour_coords(h_parse_end);
  std::vector<uint8_t> hour_need_bn_chk(h_parse_end, 0);
  std::vector<NestBnd> hour_single_b(h_parse_end);

  pool.parallel_for(h_parse_end, [&](size_t h, int32_t) {
    const std::string hp = "hours[" + std::to_string(h) + "]: ";
    const HourP1Spec& sp = p1s[h];
    std::string le;
    if (sp.mj) {
      std::vector<uint8_t> raw;
      if (!(le = read_payload(sp.mj, static_cast<int64_t>(ngrid), &raw)).empty()) {
        p1_err[h] = hp + "wet_mask: " + le;
        return;
      }
      for (int32_t i = 0; i < ngrid; ++i)
        if (raw[static_cast<size_t>(i)] > 1) {
          p1_err[h] = hp + "wet_mask: byte " + std::to_string(raw[static_cast<size_t>(i)]) + " > 1 at (ix,iy)=(" +
                      std::to_string(i % t0.mxc + 1) + "," + std::to_string(i / t0.mxc + 1) + ")";
          return;
        }
      hours[h].mask_crc = crc32_update(0, raw.data(), raw.size());
      hour_raw_masks[h] = std::move(raw);
    }
    if (!sp.specout_pts_path.empty()) {
      std::vector<uint8_t> raw_pts;
      if (!(le = fs_.read_all(sp.specout_pts_path, opt_.max_file_bytes, &raw_pts)).empty()) {
        p1_err[h] = hp + "specout_points_file: " + le;
        return;
      }
      std::vector<double> xy;
      std::string perr;
      if (!parse_points_file(std::string(raw_pts.begin(), raw_pts.end()), &xy, &perr)) {
        p1_err[h] = hp + "specout_points_file: " + perr;
        return;
      }
      const size_t np_loc = xy.size() / 2u;
      if (int64_t(np_loc) * int64_t(ent.specout_plan.mdc) * int64_t(ent.specout_plan.msc) > kMaxValues) {
        p1_err[h] = hp + "specout_points_file: n_loc*msc*mdc exceeds kMaxValues";
        return;
      }
      hours[h].specout_idx.resize(np_loc);
      for (size_t pi = 0; pi < np_loc; ++pi) {
        const auto key = std::make_pair(canonical_f64_bits(xy[2 * pi]), canonical_f64_bits(xy[2 * pi + 1]));
        auto mit = ent.specout_xy_index.find(key);
        if (mit == ent.specout_xy_index.end()) {
          p1_err[h] = hp + "specout_points_file: location " + std::to_string(pi + 1) +
                      " is not present in the loaded specout plan";
          return;
        }
        hours[h].specout_idx[pi] = mit->second;
      }
    }
    if (sp.has_varwi) {
      std::vector<uint8_t> raw;
      if (!(le = fs_.read_all(sp.wpath, sp.wbytes, &raw, sp.wbytes)).empty()) {
        p1_err[h] = hp + "wind: " + le;
        return;
      }
      if (hex32(crc32_update(0, raw.data(), raw.size())) != sp.wcrc) {
        p1_err[h] = hp + "wind: crc32 mismatch " + sp.wpath;
        return;
      }
      if (sp.wfmt == Stage21WindFormat::kInpGrid) {
        if (!(le = stage21_wind_inpgrid_swrbc(raw.data(), raw.size(), t0.mxc, t0.myc, t0.mcgrd, t0.kgrpnt, t0.xcgrid,
                                              t0.ycgrid, ent.wind_ingrids, base_wx0, base_wy0, &hours[h].wx,
                                              &hours[h].wy))
                 .empty()) {
          p1_err[h] = hp + le;
          p1_code[h] = "refused";
          return;
        }
      } else if (!(le = stage21_unpack_wind(sp.wfmt, raw.data(), raw.size(), t0.mxc, t0.myc, t0.mcgrd, t0.kgrpnt, base_wx0,
                                            base_wy0, &hours[h].wx, &hours[h].wy))
                      .empty()) {
        p1_err[h] = hp + le;
        return;
      }
    }
    if (sp.bnd_mode == 1) {
      std::vector<std::string> texts;
      texts.reserve(sp.spc_paths.size());
      for (size_t si = 0; si < sp.spc_paths.size(); ++si) {
        std::vector<uint8_t> raw;
        if (!(le = fs_.read_all(sp.spc_paths[si], opt_.max_file_bytes, &raw)).empty()) {
          p1_err[h] = hp + "bnd: " + le;
          return;
        }
        if (!sp.spc_crcs.empty() && hex32(crc32_update(0, raw.data(), raw.size())) != sp.spc_crcs[si]) {
          p1_err[h] = hp + "bnd: crc32 mismatch " + sp.spc_paths[si];
          return;
        }
        texts.emplace_back(reinterpret_cast<const char*>(raw.data()), raw.size());
      }
      NestBnd* sb_ptr = (sp.spc_paths.size() == 1) ? &hour_single_b[h] : nullptr;
      if (!(le = stage21_parse_spc_files(ent.ng, texts, meta.nbspec, &hours[h].bspecs, &hour_coords[h], sb_ptr)).empty()) {
        p1_err[h] = hp + le;
        return;
      }
      hour_has_coords[h] = 1;
      if (sb_ptr && hour_single_b[h].n_loc > 1) hour_need_bn_chk[h] = 1;
    } else if (sp.bnd_mode == 2) {
      std::vector<uint8_t> raw;
      if (!(le = read_payload(sp.j_swnb, -1, &raw)).empty()) {
        p1_err[h] = hp + "bnd swnb: " + le;
        return;
      }
      NestBnd& b = hour_single_b[h];
      if (!(le = from_binary(raw.data(), raw.size(), &b)).empty()) {
        p1_err[h] = hp + "bnd swnb: " + le;
        return;
      }
      if (b.n_loc != meta.nbspec) {
        p1_err[h] = hp + "bnd swnb: n_loc " + std::to_string(b.n_loc) + " != base NBSPEC " + std::to_string(meta.nbspec);
        return;
      }
      const int32_t expect_ck = (ent.ng.kspher > 0) ? kLonLat : kLocations;
      if (b.coord_kind != expect_ck) {
        p1_err[h] = hp + "bnd swnb: coordinate kind does not match deck KSPHER=" + std::to_string(ent.ng.kspher);
        return;
      }
      hour_coords[h] = Stage21BndCoords{b.coord_kind, b.xy};
      hour_has_coords[h] = 1;
      if (b.n_loc > 1) hour_need_bn_chk[h] = 1;
      if (!(le = respec_nest(ent.ng, b, &hours[h].bspecs)).empty()) {
        p1_err[h] = hp + "bnd swnb: " + le;
        return;
      }
    } else {
      const int64_t expect_b = static_cast<int64_t>(meta.nbspec) * static_cast<int64_t>(nb) * 4;
      std::vector<uint8_t> raw;
      if (!(le = read_payload(sp.j_bin, expect_b, &raw)).empty()) {
        p1_err[h] = hp + "bnd action_bin: " + le;
        return;
      }
      const size_t nf = static_cast<size_t>(meta.nbspec) * nb;
      hours[h].bspecs.resize(nf);
      std::memcpy(hours[h].bspecs.data(), raw.data(), raw.size());
      for (size_t fi = 0; fi < nf; ++fi) {
        const float v = hours[h].bspecs[fi];
        if (!std::isfinite(v) || v < 0.f) {
          p1_err[h] = hp + "bnd action_bin: non-finite or negative action at index " + std::to_string(fi);
          return;
        }
      }
    }
  });

  // Step 1c..1e: run CGBOUN/SVALQI/wet-active and boundary-coord checks for all hours strictly below the first
  // Step 1a/1b failure, then return the failure with the strictly lowest hour index across ALL Phase-1 stages!
  const size_t h_err_lim = (h_parse_end < H) ? (h_parse_end + 1) : H;
  size_t first_ab_err = H;
  for (size_t h = 0; h < h_err_lim; ++h) {
    if (!p1_err[h].empty()) {
      first_ab_err = h;
      break;
    }
  }
  const size_t h_valid_lim = std::min<size_t>(first_ab_err, h_parse_end);

  // Step 1d: deduplicate distinct raw wet_masks, run CGBOUN + BOTLEV SVALQI in parallel across distinct masks,
  // then record any mask or all-dry failure into p1_err[h] (never shadowing a lower failing hour).
  for (size_t h = 0; h < h_valid_lim; ++h) {
    if (hour_raw_masks[h].empty()) continue;
    const uint32_t mcrc = hours[h].mask_crc;
    int32_t id = -1;
    for (auto range = mask_by_crc.equal_range(mcrc); range.first != range.second; ++range.first)
      if (masks[static_cast<size_t>(range.first->second)] == hour_raw_masks[h]) {
        id = range.first->second;
        break;
      }
    if (id < 0) {
      id = static_cast<int32_t>(masks.size());
      masks.push_back(std::move(hour_raw_masks[h]));
      mask_by_crc.emplace(mcrc, id);
    }
    hours[h].mask_id = id;
  }
  if (!masks.empty()) {
    const size_t M = masks.size();
    binds.resize(M);
    std::vector<std::string> mask_err(M);
    pool.parallel_for(M, [&](size_t m, int32_t) {
      Stage21WetMaskBind& b = binds[m];
      std::string me;
      if (!(me = stage21_bind_wet_mask(t0.mxc, t0.myc, t0.mcgrd, t0.oned, t0.kgrpnt, t0.bgridp, meta.nbgrpt,
                                       masks[m].data(), &b))
               .empty()) {
        mask_err[m] = me;
        return;
      }
      if (!ent.has_bottom && !ent.cgrid_node_exact) {
        mask_err[m] = "wet_mask: requires load_stage21 'bottom' + 'bottom_inpgrid' on this grid (CGRID nodes are not "
                      "exact input-grid nodes: SVALQI renormalises BOTLEV of wet nodes beside EXCEPTION cells)";
        return;
      }
      b.botlev_h = ent.botlev;
      std::vector<float> lscratch;
      if (ent.has_bottom &&
          !(me = stage21_botlev_svalqi(ent.inbottom, masks[m].data(), t0.mxc, t0.myc, t0.mcgrd, b.kgrpnt_h.data(),
                                       t0.xcgrid, t0.ycgrid, b.botlev_h.data(), &lscratch))
               .empty()) {
        mask_err[m] = "wet_mask: " + me;
        return;
      }
    });
    for (size_t h = 0; h < h_valid_lim; ++h) {
      const int32_t mid = hours[h].mask_id;
      if (mid < 0 || !p1_err[h].empty()) continue;
      const std::string hp = "hours[" + std::to_string(h) + "]: ";
      if (!mask_err[static_cast<size_t>(mid)].empty()) {
        p1_err[h] = hp + mask_err[static_cast<size_t>(mid)];
        p1_code[h] = "refused";
        continue;
      }
      const Stage21WetMaskBind& b = binds[static_cast<size_t>(mid)];
      if (stage21_count_wet_active(b.kgrpnt_h.data(), ngrid, b.botlev_h.data(), t0.mcgrd, hours[h].wlev, t0.depmin) == 0) {
        p1_err[h] = hp + "wet_mask: no wet active computational cell (BOTLEV + wlev > DEPMIN) remains";
        p1_code[h] = "refused";
      }
    }
  }
  for (size_t h = 0; h < h_valid_lim; ++h) {
    if (!hour_has_coords[h] || !p1_err[h].empty()) continue;
    const std::string hp = "hours[" + std::to_string(h) + "]: ";
    if (hour_need_bn_chk[h]) {
      if (!batch_verified_bn || batch_verified_bn_coords != hour_coords[h]) {
        if (!(e = stage21_check_boundnest_bgridp(ent.ng, hour_single_b[h], t0.bgridp, meta.nbgrpt)).empty()) {
          p1_err[h] = hp + e;
          continue;
        }
        batch_verified_bn = true;
        batch_verified_bn_coords = hour_coords[h];
      }
    }
    if (!batch_has_bnd_coords) {
      batch_has_bnd_coords = true;
      batch_bnd_coords = std::move(hour_coords[h]);
    } else if (hour_coords[h] != batch_bnd_coords) {
      p1_err[h] = hp + "bnd: location coordinates or order differ from pinned basin boundary locations";
    }
  }
  for (size_t h = 0; h < h_err_lim; ++h) {
    if (!p1_err[h].empty()) {
      fail->phase = 1;
      fail->hour_indices.assign(1, static_cast<int32_t>(h));
      if (!p1_code[h].empty()) fail->code = p1_code[h];
      return p1_err[h];
    }
  }
  const double t_val_read = us_since(t_wall0);
  fail->phase = 2;
  fail->hour_indices.clear();

  // Phase 2: plan tiles (heterogeneous G=B packing or legacy WLEV-grouped) and execute.
  std::vector<Stage21TilePlan> tiles;
  int32_t n_wlev_groups = 0;
  std::vector<int32_t> mids(H, -1);
  for (size_t h = 0; h < H; ++h) mids[h] = hours[h].mask_id;
  if (ent.heterogeneous_wlev) {
    stage21_plan_tiles_hetero(wlevs, mids, ent.max_tile, group_by_wlev, &tiles, &n_wlev_groups);
  } else if (masks.empty()) {
    stage21_plan_tiles(wlevs, ent.max_tile, group_by_wlev, &tiles, &n_wlev_groups);
  } else {
    stage21_plan_tiles_masked(wlevs, mids, ent.max_tile, group_by_wlev, &tiles, &n_wlev_groups);
  }

  struct HourResult {
    std::vector<uint8_t> mat;
    uint32_t mat_crc32 = 0;
    std::string specout_ascii;
    uint32_t specout_crc32 = 0;
    int32_t specout_points = 0;
    int32_t iterations = 0;
    double accur = 0.0;
    int32_t tile_id = -1;
    int32_t stream_id = -1;
    int32_t bnd_written = 0;
    int32_t bnd_masked_skipped = 0;
    bool ok = false;
  };
  std::vector<HourResult> results(H);

  // lane stage21-val-dump (D-S21-H115, L0397): validation-only post-replacement state dump. validation_hooks() is false
  // in a release swg-serve / swg-serve_prod (no hooks provider linked), so dump_root stays empty there.
  std::string dump_root, dump_filter;
  {
    ValidationHooks vh;
    if (validation_hooks(&vh) && !vh.stage21_dump_dir.empty()) {
      dump_root = vh.stage21_dump_dir;
      dump_filter = vh.stage21_dump_label;
    }
  }
  std::vector<uint8_t> dump_hour(H, 0);
  if (!dump_root.empty()) {
    if (!(e = stage21_dump_mkdir(dump_root)).empty()) return "stage21 dump: " + e;
    std::set<std::string> seen;
    for (size_t h = 0; h < H; ++h) {
      if (!dump_filter.empty() && hours[h].label != dump_filter) continue;
      if (!(e = stage21_dump_label_err(hours[h].label)).empty()) return "stage21 dump: hour " + std::to_string(h) + ": " + e;
      if (!seen.insert(hours[h].label).second) return "stage21 dump: duplicate hour label '" + hours[h].label + "'";
      dump_hour[h] = 1;
    }
  }
  // Writes <dump_root>/<label>/{kgrpnt.i32, compda.f32, ac2.f32, meta.json} of slot state that is uploaded for the
  // solve. meta.json is removed first and written last: its presence marks a complete dump. Each dumped hour has its
  // own directory (labels unique, checked above), so concurrent streams never write the same file.
  auto dump_state = [&](const Stage21Worker& wk, size_t h, const std::vector<float>& cd, bool use_sparse, bool want_mask,
                        int32_t bnd_written, int32_t bnd_skipped, float u10_eff, float wdic_eff) -> std::string {
    const HourInput& hi = hours[h];
    const std::string dir = dump_root + "/" + hi.label;
    std::string de;
    if (!(de = stage21_dump_mkdir(dir)).empty()) return de;
    const std::string meta_p = dir + "/meta.json";
    if (::unlink(meta_p.c_str()) != 0 && errno != ENOENT) return "unlink " + meta_p + ": " + std::strerror(errno);
    const size_t ug = static_cast<size_t>(ngrid);
    if (want_mask && wk.kgrpnt_h.size() != ug) return "internal: KGRPNT_h size " + std::to_string(wk.kgrpnt_h.size());
    const int32_t* kg = want_mask ? wk.kgrpnt_h.data() : t0.kgrpnt;
    if (cd.size() != np * static_cast<size_t>(t0.mcmvar)) return "internal: COMPDA size " + std::to_string(cd.size());
    std::vector<float> sparse_ac2;
    const float* ac2 = nullptr;
    if (use_sparse) {
      // exact replica of CudaM1PosExec::upload_state_sparse: cudaMemsetAsync(AC2, 0) + m1_scatter_bpt_ac2_kernel
      // (one block per deduplicated boundary point, bpt_vals[b] -> AC2(:,:,bpt_k0[b]+1))
      const size_t nbpt = wk.bpt_k0.size();
      if (wk.bpt_vals.size() != nbpt * nb) return "internal: sparse boundary values size " + std::to_string(wk.bpt_vals.size());
      sparse_ac2.assign(n_ac2, 0.f);
      for (size_t b = 0; b < nbpt; ++b) {
        const int32_t k0 = wk.bpt_k0[b];
        if (k0 < 0 || static_cast<size_t>(k0) >= np) return "internal: sparse boundary index " + std::to_string(k0);
        std::memcpy(sparse_ac2.data() + static_cast<size_t>(k0) * nb, wk.bpt_vals.data() + b * nb, nb * sizeof(float));
      }
      ac2 = sparse_ac2.data();
    } else {
      if (wk.work_ac2.size() != n_ac2) return "internal: AC2 size " + std::to_string(wk.work_ac2.size());
      ac2 = wk.work_ac2.data();
    }
    if (!(de = stage21_dump_file(dir + "/kgrpnt.i32", kg, ug * sizeof(int32_t))).empty() ||
        !(de = stage21_dump_file(dir + "/compda.f32", cd.data(), cd.size() * sizeof(float))).empty() ||
        !(de = stage21_dump_file(dir + "/ac2.f32", ac2, n_ac2 * sizeof(float))).empty())
      return de;
    const M1PosForcing& fz = need_wind ? wk.forcing : wk.tab.forcing;
    const TTables& tt = wk.tab.t;
    auto di = [](int64_t v) { return std::to_string(v); };
    auto dc = [](uint32_t v) { return "\"" + hex32(v) + "\""; };
    std::string m = "{\"format\":\"swg-stage21-dump-1\",\"label\":" + json_quote(hi.label) + ",\"hour_index\":" + di(static_cast<int64_t>(h)) +
                    ",\"backend\":\"" + std::string(cuda_ ? "cuda" : "cpu") + "\",\"mxc\":" + di(t0.mxc) + ",\"myc\":" + di(t0.myc) +
                    ",\"mcgrd\":" + di(t0.mcgrd) + ",\"mdc\":" + di(t0.mdc) + ",\"msc\":" + di(t0.msc) + ",\"mcmvar\":" + di(t0.mcmvar) +
                    ",\"nbgrpt\":" + di(meta.nbgrpt) + ",\"nbspec\":" + di(meta.nbspec) + ",\"jbotlv\":" + di(meta.jbotlv) +
                    ",\"jdp1\":" + di(meta.jdp1) + ",\"jdp2\":" + di(meta.jdp2) + ",\"jdp3\":" + di(meta.jdp3) +
                    ",\"jwx2\":" + di(meta.jwx2) + ",\"jwy2\":" + di(meta.jwy2) + ",\"jwx3\":" + di(meta.jwx3) +
                    ",\"jwy3\":" + di(meta.jwy3) + ",\"jhsibc\":" + di(ent.ng.jhsibc) + ",\"iwind\":" + di(t0.iwind) +
                    ",\"varwi\":" + di(ent.in0.varwi) + ",\"wlev\":" + stage21_dump_f32(hi.wlev) +
                    ",\"depmin\":" + stage21_dump_f32(t0.depmin) + ",\"u10_eff\":" + stage21_dump_f32(u10_eff) +
                    ",\"wdic_eff\":" + stage21_dump_f32(wdic_eff) + ",\"want_mask\":" + (want_mask ? "true" : "false") +
                    ",\"mask_crc32\":" + dc(hi.mask_crc) + ",\"use_sparse\":" + (use_sparse ? "true" : "false") +
                    ",\"fast_rebind_used\":" + (wk.tab.rebind_stamp != 0 ? "true" : "false") +
                    ",\"bnd_written\":" + di(bnd_written) + ",\"bnd_masked_skipped\":" + di(bnd_skipped) +
                    ",\"forcing_src\":\"" + std::string(need_wind ? "hour" : "tables") + "\",\"crc32\":{" +
                    "\"kgrpnt\":" + dc(crc32_update(0, kg, ug * sizeof(int32_t))) +
                    ",\"compda\":" + dc(stage21_dump_crc(cd)) + ",\"ac2\":" + dc(crc32_update(0, ac2, n_ac2 * sizeof(float))) +
                    ",\"kwave\":" + dc(stage21_dump_crc(tt.kwave)) + ",\"cgo\":" + dc(stage21_dump_crc(tt.cgo)) +
                    ",\"sinh2\":" + dc(stage21_dump_crc(tt.sinh2)) + ",\"sbot\":" + dc(stage21_dump_crc(wk.tab.sbot)) +
                    ",\"wpt\":" + dc(stage21_dump_crc(fz.wpt)) + ",\"dirdis\":" + dc(stage21_dump_crc(fz.dirdis)) +
                    ",\"fz_halfp\":" + dc(stage21_dump_crc(fz.fz_halfp)) + ",\"fz_f2pow\":" + dc(stage21_dump_crc(fz.fz_f2pow)) +
                    ",\"fz_fac2\":" + dc(stage21_dump_crc(fz.fz_fac2)) + "},\"sizes\":{\"kwave\":" + di(static_cast<int64_t>(tt.kwave.size())) +
                    ",\"sbot\":" + di(static_cast<int64_t>(wk.tab.sbot.size())) + ",\"wpt\":" + di(static_cast<int64_t>(fz.wpt.size())) +
                    ",\"dirdis\":" + di(static_cast<int64_t>(fz.dirdis.size())) + ",\"fz_halfp\":" + di(static_cast<int64_t>(fz.fz_halfp.size())) +
                    "}}\n";
    return stage21_dump_file(meta_p, m.data(), m.size());
  };

  const auto t_comp0 = Clock::now();
  const size_t n_workers = std::min<size_t>(ent.workers.size(), tiles.size());
  // Additive per-phase host timing (summed over workers, microseconds; v2.3 reply fields *_us, D-S21-SPEED):
  // tables = WLEV/mask COMPDA + build_m1pos_tables on a cache miss, rebind = device table rebind (CPU: executor
  // re-create), forcing = per-hour wind COMPDA + build_m1pos_forcing + upload, stage = per-hour COMPDA/boundary
  // spectra/column packing + state upload, solve = reset + begin + run, roi_mat = ROI extract/download + MAT-5 + CRC.
  struct PhaseUs {
    double tables = 0, rebind = 0, forcing = 0, stage = 0, solve = 0, roi_mat = 0, specout = 0;
    int64_t table_builds = 0;
  };
  uint64_t gu_before = 0, gr_before = 0;
  for (const auto& w : ent.workers) {
    gu_before += w->exec->graph_updates();
    gr_before += w->exec->graph_rebuilds();
  }
  // A4: Phase-2 deterministic lowest-original-request-hour failure ranking across all tiles & streams
  std::vector<int32_t> tile_min_hour(tiles.size(), std::numeric_limits<int32_t>::max());
  for (size_t tid = 0; tid < tiles.size(); ++tid) {
    for (int32_t hh : tiles[tid].hour_indices)
      if (hh < tile_min_hour[tid]) tile_min_hour[tid] = hh;
  }
  std::vector<int32_t> suffix_min_hour(tiles.size() + 1, std::numeric_limits<int32_t>::max());
  for (size_t tid = tiles.size(); tid > 0; --tid)
    suffix_min_hour[tid - 1] = std::min(tile_min_hour[tid - 1], suffix_min_hour[tid]);
  std::vector<PhaseUs> phase(std::max<size_t>(n_workers, 1));
  std::atomic<size_t> next_tile{0};
  std::atomic<bool> any_err{false};
  std::atomic<int32_t> best_err_hour{std::numeric_limits<int32_t>::max()};
  std::mutex err_mu;
  std::string first_err;
  std::string first_code;
  int32_t first_tile = -1;
  std::vector<int32_t> first_hours;
  std::string first_reason;
  bool has_best_err = false;
  int32_t best_tile_rank = std::numeric_limits<int32_t>::max();
  int32_t best_hour_rank = std::numeric_limits<int32_t>::max();
  auto record_err = [&](const std::string& msg, const char* code = "refused", int32_t tile_id = -1,
                        std::vector<int32_t> hidx = {}, std::string reason = std::string()) {
    any_err.store(true, std::memory_order_release);
    const int32_t tr = (tile_id >= 0) ? tile_id : std::numeric_limits<int32_t>::max();
    int32_t hr = std::numeric_limits<int32_t>::max();
    for (int32_t hh : hidx)
      if (hh >= 0 && hh < hr) hr = hh;
    std::lock_guard<std::mutex> lk(err_mu);
    const bool better = !has_best_err || (hr < best_hour_rank) ||
                        (hr == best_hour_rank && tr < best_tile_rank) ||
                        (hr == best_hour_rank && tr == best_tile_rank && msg < first_err);
    if (better) {
      has_best_err = true;
      best_hour_rank = hr;
      best_tile_rank = tr;
      first_err = msg;
      first_code = code;
      first_tile = tile_id;
      first_hours = std::move(hidx);
      first_reason = std::move(reason);
      best_err_hour.store(hr, std::memory_order_release);
    }
  };
  auto drain_worker_dma = [&](Stage21Worker& wk) {
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
    if (cuda_) {
      std::string ce;
      if (!m1pos_cuda_stream_sync(wk.exec.get(), &ce)) wk.fatal_retired = true;
    }
#else
    (void)wk;
#endif
  };

  auto finalize_hour_post = [&](int32_t h, int32_t tile_id, int32_t stream_id, int32_t iters, double accur,
                                int32_t bnd_w, int32_t bnd_s, bool want_mat, const std::vector<float>* roi_vals,
                                bool want_spec, const ExtractRaw* spec_raw, std::string* merr, std::string* mcode,
                                double* spec_post_us) {
    merr->clear();
    mcode->clear();
    *spec_post_us = 0.0;
    HourResult& hr = results[static_cast<size_t>(h)];
    if (want_mat) {
      std::vector<MatVar> mv;
      std::string we = roi_values_to_mat(ent.roi, ent.qty, ent.ovexcv, *roi_vals, &mv);
      if (!we.empty()) {
        *merr = "hour " + std::to_string(h) + " (" + hdesc({h}) + "): " + we;
        *mcode = "refused";
        return;
      }
      if (!(we = mat5_bytes(mv, "MATLAB 5.0 MAT-file, swg-serve run_stage21 hour " + std::to_string(h), &hr.mat)).empty()) {
        *merr = "hour " + std::to_string(h) + " (" + hdesc({h}) + "): " + we;
        *mcode = "refused";
        return;
      }
      hr.mat_crc32 = crc32_update(0, hr.mat.data(), hr.mat.size());
    } else {
      hr.mat.clear();
      hr.mat_crc32 = 0;
    }
    if (want_spec) {
      const auto tsf0 = Clock::now();
      NestBnd bnd;
      std::string se = finalize_specout_slice(ent.specout_plan, *spec_raw, hours[static_cast<size_t>(h)].specout_idx, &bnd);
      if (se.empty()) se = write_ascii(bnd, &hr.specout_ascii);
      *spec_post_us = us_since(tsf0);
      if (!se.empty()) {
        *merr = "hour " + std::to_string(h) + " (" + hdesc({h}) + "): specout: " + se;
        *mcode = (spec_raw && spec_raw->nonfinite > 0) ? "non_finite" : "refused";
        return;
      }
      hr.specout_crc32 = crc32_update(0, hr.specout_ascii.data(), hr.specout_ascii.size());
      hr.specout_points = bnd.n_loc;
    } else {
      hr.specout_ascii.clear();
      hr.specout_crc32 = 0;
      hr.specout_points = 0;
    }
    hr.iterations = iters;
    hr.accur = accur;
    hr.tile_id = tile_id;
    hr.stream_id = stream_id;
    hr.bnd_written = bnd_w;
    hr.bnd_masked_skipped = bnd_s;
    hr.ok = true;
  };


  auto worker_fn = [&](size_t wid) {
    Stage21Worker& wk = *ent.workers[wid];
    PhaseUs& ph = phase[wid];
    std::string werr, we;
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
    if (cuda_) {
      if (!m1pos_cuda_bind_thread(wk.exec.get(), &werr)) {
        record_err("stream " + std::to_string(wid) + ": " + werr);
        return;
      }
    }
#endif
    while (!wk.fatal_retired) {
      const size_t tid = next_tile.fetch_add(1, std::memory_order_relaxed);
      if (tid >= tiles.size()) break;
      const int32_t beh = best_err_hour.load(std::memory_order_acquire);
      if (beh <= suffix_min_hour[tid]) break;
      if (tile_min_hour[tid] >= beh) continue;
      const Stage21TilePlan& tile = tiles[tid];
      const int32_t T = static_cast<int32_t>(tile.hour_indices.size());
      const std::string tdesc = "tile " + std::to_string(tid) + " (" + hdesc(tile.hour_indices) + "): ";
      const int32_t tid32 = static_cast<int32_t>(tid);
      auto hdesc1 = [&](int32_t hh) { return "hour " + std::to_string(hh) + " (" + hdesc({hh}) + ")"; };

      // Zero-allocation WLEV rebind on cache miss (parallel CPU build_m1pos_tables + stream-ordered H2D)
      const bool want_mask = tile.mask_id >= 0;
      const std::vector<uint8_t>* want_bytes = want_mask ? &masks[static_cast<size_t>(tile.mask_id)] : nullptr;
      const bool cache_hit = wk.bound_valid && wk.bound_wlev_bits == tile.wlev_bits && wk.bound_has_mask == want_mask &&
                             (!want_mask || wk.bound_mask_bytes == *want_bytes);
      if (!cache_hit) {
        const auto tt0 = Clock::now();
        ++ph.table_builds;
        // wlev_compda differs from base_compda only in the SWRBC columns (JBOTLV, JDP1/2/3: written below, nowhere
        // else): restore exactly those columns from the base instead of copying all MCMVAR columns
        if (wk.wlev_compda.size() != ent.base_compda.size()) {
          wk.wlev_compda = ent.base_compda;
        } else {
          const size_t unp_c = static_cast<size_t>(t0.mcgrd);
          for (int32_t jc : {meta.jbotlv, meta.jdp1, meta.jdp2, meta.jdp3})
            if (jc >= 1)
              std::memcpy(wk.wlev_compda.data() + static_cast<size_t>(jc - 1) * unp_c,
                          ent.base_compda.data() + static_cast<size_t>(jc - 1) * unp_c, unp_c * sizeof(float));
        }
        const float* botlev_src =
            want_mask ? binds[static_cast<size_t>(tile.mask_id)].botlev_h.data() : ent.botlev.data();
        if (want_mask)  // COMPDA(:,JBOTLV) of the masked hour (SWRBC)
          std::memcpy(wk.wlev_compda.data() + static_cast<size_t>(meta.jbotlv - 1) * static_cast<size_t>(t0.mcgrd),
                      botlev_src, static_cast<size_t>(t0.mcgrd) * sizeof(float));
        if (!(we = stage21_apply_wlev(botlev_src, t0.mcgrd, tile.wlev, meta.jdp1, meta.jdp2, meta.jdp3,
                                      wk.wlev_compda.data()))
                 .empty()) {
          wk.bound_valid = false;
          record_err(tdesc + we, "refused", tid32, tile.hour_indices, we);
          continue;
        }
        if (want_mask) {
          // #27: KGRPNT_h (base slot numbers, CGBOUN survivors only) + orphaned slots DEP1/2/3 = -999 (<= DEPMIN)
          wk.kgrpnt_h = binds[static_cast<size_t>(tile.mask_id)].kgrpnt_h;
          (void)stage21_apply_inactive_dep(wk.kgrpnt_h.data(), ngrid, t0.mcgrd, meta.jdp1, meta.jdp2, meta.jdp3,
                                           wk.wlev_compda.data());
        } else {
          wk.kgrpnt_h.clear();
        }
        wk.in = ent.in0;
        wk.in.t.compda = wk.wlev_compda.data();
        if (want_mask) {
          wk.in.t.kgrpnt = wk.kgrpnt_h.data();
          wk.in.t.grid.kgrpnt = wk.kgrpnt_h.data();
        }
        M1PosBuildOptions bopt;
        // D-S21-SPEED: on the CUDA rebind path every solved slot j < T receives its own build_m1pos_forcing upload
        // below (need_wind), so the default forcing epoch would be computed and discarded (rebind never uploads it).
        bopt.skip_forcing = cuda_ && need_wind;
        bopt.force_generic_adddis = ent.force_generic_adddis;
        // lane stage21-fast-rebind: base-topology fast rebind; any condition it does not reproduce falls back to the
        // full build (which then yields the exact tables or the exact error)
        std::string fwhy;
        const bool fast = ent.rebind_tpl && m1pos_fast_rebind(*ent.rebind_tpl, wk.in, bopt, &wk.tab, &wk.rb, &fwhy);
        if (!fast && !build_m1pos_tables(wk.in, bopt, &wk.tab, &werr)) {
          wk.bound_valid = false;
          const std::string why = "device solve abandoned and fallback=none: " + werr;
          // tcase.cpp build_transport_tables: "transport tables: non-finite ..." is a non-finite input, never a refusal
          record_err(tdesc + why, stage21_err_is_non_finite(werr) ? "non_finite" : "refused", tid32, tile.hour_indices, why);
          continue;
        }
        const auto tr0 = Clock::now();
        ph.tables += std::chrono::duration<double, std::micro>(tr0 - tt0).count();
        if (cuda_) {
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
          if (!m1pos_cuda_rebind_tables(wk.exec.get(), wk.tab, &werr)) {
            wk.bound_valid = false;
            drain_worker_dma(wk);
            record_err(tdesc + werr, "refused", tid32, tile.hour_indices, werr);
            continue;
          }
#endif
        } else {
          wk.exec = make_m1pos_exec("cpu", wk.tab.mode, false, &werr);
          if (!wk.exec) {
            wk.bound_valid = false;
            record_err(tdesc + werr, "refused", tid32, tile.hour_indices, werr);
            continue;
          }
          TExecSpec spec;
          spec.ncase = ent.max_tile;
          spec.tab = &wk.tab.t;
          spec.spcsig = t0.spcsig;
          spec.ac1 = false;
          spec.executor = ent.executor;
          spec.mapping = ent.mapping;
          const int32_t mw_re = std::max<int32_t>(wk.tab.t.max_width, std::min<int32_t>(t0.mcgrd, 1024));
          spec.budget_bytes = std::max<uint64_t>(
              ent.stream_budget_bytes,
              m1pos_budget_bytes(ent.max_tile, ent.max_tile, t0.mcgrd, t0.mdc, t0.msc, wk.tab.base.ncols_dev,
                                 wk.tab.ws_reals, mw_re, !wk.tab.sbot.empty(), !wk.tab.coslat.empty(),
                                 wk.tab.base.iwind != 0, wk.tab.forcing.frozen_p_ok, wk.tab.base.itriad,
                                 wk.tab.base.triad.msc4d, static_cast<int32_t>(wk.tab.af11.size()), false,
                                 wk.tab.has_dyndep_itfre, wk.tab.has_sl, ent.ndepth,
                                 wk.tab.base.iquad, wk.tab.xnl_plan_bytes) +
                  (64ull << 20));
          M1PosExecOptions eopt;
          eopt.canary = kM1CanaryNone;
          eopt.frozen_p = true;
          eopt.adddis_path = kM1AdddisPathAuto;
          eopt.nforcing = ent.max_tile;
          if (!wk.exec->create_m1pos(spec, wk.tab, eopt, &werr)) {
            wk.bound_valid = false;
            record_err(tdesc + werr, "refused", tid32, tile.hour_indices, werr);
            continue;
          }
        }
        ph.rebind += us_since(tr0);
        wk.bound_valid = true;
        wk.bound_wlev_bits = tile.wlev_bits;
        wk.bound_has_mask = want_mask;
        if (want_mask) wk.bound_mask_bytes = *want_bytes;
        else wk.bound_mask_bytes.clear();
      }

      M1PosSolveConfig scfg;
      scfg.initial_active.resize(static_cast<size_t>(T));
      for (int32_t j = 0; j < T; ++j) scfg.initial_active[static_cast<size_t>(j)] = j;
      M1PosSolver solver(wk.in, wk.tab, wk.exec.get(), scfg, ent.max_tile);

      std::vector<int32_t> tile_bnd_written(static_cast<size_t>(T), 0), tile_bnd_skipped(static_cast<size_t>(T), 0);
      const uint8_t* slot_on = want_mask ? binds[static_cast<size_t>(tile.mask_id)].slot_on.data() : nullptr;
      bool stage_ok = true;
      for (int32_t j = 0; j < T; ++j) {
        const int32_t h = tile.hour_indices[static_cast<size_t>(j)];
        const HourInput& hi = hours[static_cast<size_t>(h)];
        std::vector<float>& cd = wk.slot_compda[static_cast<size_t>(j)];
        auto ts0 = Clock::now();
        cd = wk.wlev_compda;

        float dump_u10 = wk.in.u10, dump_wdic = wk.in.wdic;  // lane stage21-val-dump: effective uniform wind
        if (need_wind) {
          const auto tf0 = Clock::now();
          ph.stage += std::chrono::duration<double, std::micro>(tf0 - ts0).count();
          if (varwi) {
            stage21_write_wind_compda(hi.wx.data(), hi.wy.data(), t0.mcgrd, meta.jwx2, meta.jwy2, meta.jwx3, meta.jwy3,
                                      cd.data());
            const float* wx_p = cd.data() + static_cast<size_t>(meta.jwx2 - 1) * np;
            const float* wy_p = cd.data() + static_cast<size_t>(meta.jwy2 - 1) * np;
            if (!build_m1pos_forcing(wk.in, wk.tab.t, wx_p, wy_p, wk.in.u10, wk.in.wdic, true, &wk.forcing, &werr)) {
              record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
              stage_ok = false;
              break;
            }
          } else {
#if defined(SWG_STAGE21_MUTANT) && SWG_STAGE21_MUTANT == 2
            const float u10_eff = ent.in0.u10;
            const float wdic_eff = ent.in0.wdic;
#else
            const float u10_eff = hi.u10;
            const float wdic_eff = hi.wdic;
#endif
            dump_u10 = u10_eff;
            dump_wdic = wdic_eff;
            if (!build_m1pos_forcing(wk.in, wk.tab.t, nullptr, nullptr, u10_eff, wdic_eff, false, &wk.forcing, &werr)) {
              record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
              stage_ok = false;
              break;
            }
          }
          if (!wk.exec->upload_forcing(j, wk.forcing, &werr)) {
            drain_worker_dma(wk);
            record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
            stage_ok = false;
            break;
          }
          ts0 = Clock::now();
          ph.forcing += std::chrono::duration<double, std::micro>(ts0 - tf0).count();
        }

        bool use_sparse = false;
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
        use_sparse = cuda_ && ent.base_ac2_interior_zero;
#endif
        if (use_sparse) {
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
#if defined(SWG_STAGE21_MUTANT) && SWG_STAGE21_MUTANT == 3
          if (!(we = stage21_apply_bspecs_bgridp_sparse(ent.ng, hi.bspecs.data(), meta.nbspec, t0.bgridp, meta.nbgrpt,
                                                        cd.data(), &wk.bpt_k0, &wk.bpt_vals,
                                                        &tile_bnd_written[static_cast<size_t>(j)], ent.base_ac2.data(),
                                                        slot_on, &tile_bnd_skipped[static_cast<size_t>(j)]))
                   .empty()) {
#else
          if (!(we = stage21_apply_bspecs_bgridp_sparse(ent.ng, hi.bspecs.data(), meta.nbspec, t0.bgridp, meta.nbgrpt,
                                                        cd.data(), &wk.bpt_k0, &wk.bpt_vals,
                                                        &tile_bnd_written[static_cast<size_t>(j)], slot_on,
                                                        &tile_bnd_skipped[static_cast<size_t>(j)]))
                   .empty()) {
#endif
            record_err(hdesc1(h) + ": " + we, "refused", tid32, {h}, we);
            stage_ok = false;
            break;
          }
          solver.pack_m1cols(cd.data(), wk.work_cols.data());
          if (!m1pos_cuda_upload_state_sparse(wk.exec.get(), j, wk.bpt_k0.data(), wk.bpt_vals.data(),
                                              static_cast<int32_t>(wk.bpt_k0.size()), &werr) ||
              !wk.exec->upload_m1cols(j, wk.work_cols.data(), &werr)) {
            drain_worker_dma(wk);
            record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
            stage_ok = false;
            break;
          }
#endif
        } else {
          wk.work_ac2 = ent.base_ac2;
          if (!(we = stage21_apply_bspecs_bgridp(ent.ng, hi.bspecs.data(), meta.nbspec, t0.bgridp, meta.nbgrpt,
                                                 wk.work_ac2.data(), cd.data(), &tile_bnd_written[static_cast<size_t>(j)],
                                                 slot_on, &tile_bnd_skipped[static_cast<size_t>(j)]))
                   .empty()) {
            record_err(hdesc1(h) + ": " + we, "refused", tid32, {h}, we);
            stage_ok = false;
            break;
          }
          solver.pack_m1cols(cd.data(), wk.work_cols.data());
          if (!wk.exec->upload_state(j, wk.work_ac2.data(), nullptr, &werr) ||
              !wk.exec->upload_m1cols(j, wk.work_cols.data(), &werr)) {
            drain_worker_dma(wk);
            record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
            stage_ok = false;
            break;
          }
        }
        if (!dump_root.empty() && dump_hour[static_cast<size_t>(h)]) {
          if (!(we = dump_state(wk, static_cast<size_t>(h), cd, use_sparse, want_mask, tile_bnd_written[static_cast<size_t>(j)],
                                tile_bnd_skipped[static_cast<size_t>(j)], dump_u10, dump_wdic))
                   .empty()) {
            record_err(hdesc1(h) + ": stage21 dump: " + we, "io", tid32, {h}, we);
            stage_ok = false;
            break;
          }
        }
        ph.stage += us_since(ts0);
      }
      if (!stage_ok) continue;

      const auto tv0 = Clock::now();
      if (!wk.exec->reset_counters(&werr) || !solver.begin(&werr) || !solver.run(&werr)) {
        // #28: pinpoint EVERY failing hour of the tile (per-case status + per-case uncovered-arm counters) BEFORE the
        // device state is cleared; only if no case can be singled out does the whole tile carry the failure.
        std::vector<int32_t> bad;
        for (int32_t j = 0; j < T; ++j) {
          bool fj = solver.case_failed(j);
          if (!fj) {
            unsigned long long cnt[kM1NumCounters] = {};
            std::string cerr;
            fj = wk.exec->m1_counters(j, cnt, &cerr) && !m1pos_uncovered_events(cnt).empty();
          }
          if (fj) bad.push_back(tile.hour_indices[static_cast<size_t>(j)]);
        }
        const std::vector<int32_t>& fail_hours = bad.empty() ? tile.hour_indices : bad;
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
        if (cuda_) {
          std::string clear_err;
          (void)m1pos_cuda_clear_state(wk.exec.get(), &clear_err);
        }
#endif
        drain_worker_dma(wk);
        record_err("tile " + std::to_string(tid) + " solve: " + werr + " (" + hdesc(fail_hours) + ")",
                   stage21_err_is_non_finite(werr) ? "non_finite" : "refused", tid32, fail_hours, werr);
        continue;
      }

      const auto tm0 = Clock::now();
      ph.solve += std::chrono::duration<double, std::micro>(tm0 - tv0).count();
      std::vector<std::vector<float>> tile_roi_vals(static_cast<size_t>(T));
      std::vector<ExtractRaw> tile_spec_raw(static_cast<size_t>(T));
      std::vector<int32_t> tile_iters(static_cast<size_t>(T), 0);
      std::vector<double> tile_accurs(static_cast<size_t>(T), 0.0);
      std::vector<uint8_t> tile_slot_ok(static_cast<size_t>(T), 0);
      double tile_spec_extract_us = 0.0;
      for (int32_t j = 0; j < T; ++j) {
        const size_t uj = static_cast<size_t>(j);
        const int32_t h = tile.hour_indices[uj];
        const bool want_mat = !hours[static_cast<size_t>(h)].output.empty();
        const bool want_spec = !hours[static_cast<size_t>(h)].specout_out.empty();
        if (want_mat) tile_roi_vals[uj].resize(wk.roi_values.size());
        SwgRoiOutputs host{want_mat ? tile_roi_vals[uj].data() : nullptr, nullptr, nullptr, nullptr};
        const int32_t act = 0;
        int32_t rs = SWG_ROI_OK;
        bool slot_failed = false;
        if (cuda_) {
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
          void* st_ptr = nullptr;
          const float *d_ac2 = nullptr, *d_dep2 = nullptr, *d_qb = nullptr, *d_dsxs = nullptr, *d_ubot = nullptr;
          if (!m1pos_cuda_roi_view(wk.exec.get(), j, want_mat ? t0.jqb : 0,
                                   (want_mat && meta.has_dissurf) ? meta.jdsxs : 0, want_mat ? t0.jubot : 0,
                                   &st_ptr, &d_ac2, &d_dep2, &d_qb, &d_dsxs, &d_ubot, &werr)) {
            drain_worker_dma(wk);
            record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
            slot_failed = true;
          }
          if (!slot_failed && want_mat) {
            SwgRoiState st{SWG_ROI_ABI_VERSION, d_ac2, static_cast<int64_t>(n_ac2), static_cast<int64_t>(nb),
                           SWG_ROI_LAYOUT_DIR_FAST, d_dep2, d_qb, d_dsxs, d_ubot, static_cast<int64_t>(np)};
            SwgRoiOutputs dev{};
            rs = swg_roi_plan_outputs(wk.roi_plan.get(), &dev);
            if (rs == SWG_ROI_OK) {
              dev.wet_mask = nullptr;
              dev.witness = nullptr;
              dev.ac2_sparse = nullptr;
              rs = swg_roi_extract(wk.roi_plan.get(), &st, &act, 1, &dev, st_ptr);
            }
            if (rs == SWG_ROI_OK) rs = swg_roi_download(wk.roi_plan.get(), &dev, 1, &host, st_ptr);
          }
          if (!slot_failed && rs == SWG_ROI_OK && want_spec) {
            const auto tse0 = Clock::now();
            std::string se = wk.specout_cx->run_stream(d_ac2, d_dep2, st_ptr);
            if (se.empty()) se = wk.specout_cx->fetch_raw_stream(&tile_spec_raw[uj], st_ptr);
            tile_spec_extract_us += us_since(tse0);
            if (!se.empty()) {
              drain_worker_dma(wk);
              const std::string why = "specout: " + se;
              record_err(hdesc1(h) + ": " + why, "refused", tid32, {h}, why);
              slot_failed = true;
            }
          }
#endif
        } else {
          std::vector<float>& cd = wk.slot_compda[uj];
          if (!wk.exec->download_state(j, wk.work_ac2.data(), nullptr, nullptr, &werr)) {
            record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
            slot_failed = true;
          }
          if (!slot_failed && want_mat) {
            if (!wk.exec->download_m1cols(j, wk.work_cols.data(), &werr)) {
              record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
              slot_failed = true;
            } else if (!solver.materialize(j, wk.work_cols.data(), solver.iters_begun(j), solver.iters_done(j),
                                           cd.data(), &werr)) {
              record_err(hdesc1(h) + ": materialize failed: " + werr, "refused", tid32, {h}, werr);
              slot_failed = true;
            } else {
              auto colp = [&](int32_t jc) { return cd.data() + static_cast<size_t>(jc - 1) * np; };
              std::memcpy(wk.h_cols.data(), colp(t0.jdp2), np * sizeof(float));
              std::fill(wk.h_cols.begin() + static_cast<std::ptrdiff_t>(np), wk.h_cols.end(), 0.f);
              if (t0.jqb > 1) std::memcpy(wk.h_cols.data() + np, colp(t0.jqb), np * sizeof(float));
              if (meta.has_dissurf && meta.jdsxs > 1 && meta.jdsxs <= t0.mcmvar)
                std::memcpy(wk.h_cols.data() + 2 * np, colp(meta.jdsxs), np * sizeof(float));
              if (t0.jubot > 1) std::memcpy(wk.h_cols.data() + 3 * np, colp(t0.jubot), np * sizeof(float));
              SwgRoiState st{SWG_ROI_ABI_VERSION, wk.work_ac2.data(), static_cast<int64_t>(n_ac2), static_cast<int64_t>(nb),
                             SWG_ROI_LAYOUT_DIR_FAST, wk.h_cols.data(), t0.jqb > 1 ? wk.h_cols.data() + np : nullptr,
                             meta.has_dissurf ? wk.h_cols.data() + 2 * np : nullptr,
                             t0.jubot > 1 ? wk.h_cols.data() + 3 * np : nullptr, static_cast<int64_t>(np)};
              rs = swg_roi_extract(wk.roi_plan.get(), &st, &act, 1, &host, nullptr);
            }
          }
          if (!slot_failed && rs == SWG_ROI_OK && want_spec) {
            const auto tse0 = Clock::now();
            const float* dep2_p = cd.data() + static_cast<size_t>(t0.jdp2 - 1) * np;
            extract_cpu(ent.specout_plan, wk.work_ac2.data(), dep2_p, &tile_spec_raw[uj]);
            tile_spec_extract_us += us_since(tse0);
          }
        }
        if (!slot_failed && rs != SWG_ROI_OK) {
          drain_worker_dma(wk);
          const std::string why =
              "roi: " + std::string(swg_roi_status_str(rs)) + ": " + swg_roi_last_error(wk.roi_plan.get());
          record_err(hdesc1(h) + " " + why, "refused", tid32, {h}, why);
          slot_failed = true;
        }
        if (slot_failed) {
          if (wk.fatal_retired) break;
          continue;
        }
        const auto& lg = solver.log(j);
        tile_iters[uj] = static_cast<int32_t>(lg.size());
        tile_accurs[uj] = lg.empty() ? 0.0 : static_cast<double>(lg.back().accur);
        tile_slot_ok[uj] = 1;
      }
      std::vector<std::string> post_err(static_cast<size_t>(T));
      std::vector<std::string> post_code(static_cast<size_t>(T));
      std::vector<double> post_spec_us(static_cast<size_t>(T), 0.0);
      auto run_post = [&](size_t uj, int32_t) {
        if (!tile_slot_ok[uj]) return;
        const int32_t h = tile.hour_indices[uj];
        const bool want_mat = !hours[static_cast<size_t>(h)].output.empty();
        const bool want_spec = !hours[static_cast<size_t>(h)].specout_out.empty();
        finalize_hour_post(h, tid32, static_cast<int32_t>(wid), tile_iters[uj], tile_accurs[uj],
                           tile_bnd_written[uj], tile_bnd_skipped[uj], want_mat,
                           want_mat ? &tile_roi_vals[uj] : nullptr, want_spec,
                           want_spec ? &tile_spec_raw[uj] : nullptr, &post_err[uj], &post_code[uj],
                           &post_spec_us[uj]);
      };
      if (n_workers == 1 && T > 1 && ent.prep_threads > 1) {
        pool.parallel_for(static_cast<size_t>(T), run_post);
      } else {
        for (size_t uj = 0; uj < static_cast<size_t>(T); ++uj) run_post(uj, 0);
      }
      double tile_spec_post_us = 0.0;
      for (size_t uj = 0; uj < static_cast<size_t>(T); ++uj) tile_spec_post_us += post_spec_us[uj];
      const double tm_tot = us_since(tm0);
      ph.specout += tile_spec_extract_us + tile_spec_post_us;
      ph.roi_mat += std::max(0.0, tm_tot - tile_spec_extract_us - tile_spec_post_us);
      for (size_t uj = 0; uj < static_cast<size_t>(T); ++uj) {
        if (!post_err[uj].empty()) {
          const int32_t h = tile.hour_indices[uj];
          record_err(post_err[uj], post_code[uj].empty() ? "refused" : post_code[uj].c_str(), tid32, {h}, post_err[uj]);
        }
      }
    }
  };

  if (ent.heterogeneous_wlev) {
    // Stage-21 v4 heterogeneous G=B pipelined execution (double-buffered CPU prep + async pinned H2D + GPU solve + parallel MAT-5).
    struct HeteroSlotData {
      M1PosDepthSlotUpload du;
      M1PosForcingUpload fu;
      const int32_t* bpt_k0_pin = nullptr;
      const real* bpt_vals_pin = nullptr;
      const real* cols_pin = nullptr;
      int32_t nbpt = 0;
      int32_t bnd_written = 0;
      int32_t bnd_masked_skipped = 0;
      std::vector<float> dense_ac2;  // used only on CPU or non-zero-interior dense fallback
      // CPU backend per-slot tables/forcing/compda
      M1PosTables cpu_tab;
      M1PosForcing cpu_forcing;
      std::vector<float> cpu_cols;
      std::vector<float> cpu_compda;
      std::string err, code, reason;
    };
    struct HeteroTileBuf {
      std::vector<HeteroSlotData> slots;
    };
    struct HeteroRoiBuf {
      int32_t tile_id = -1;
      int32_t stream_id = 0;
      std::vector<int32_t> hour_indices;
      std::vector<int32_t> iters;
      std::vector<double> accurs;
      std::vector<int32_t> bnd_written;
      std::vector<int32_t> bnd_skipped;
      std::vector<uint8_t> want_mat;
      std::vector<uint8_t> want_spec;
      std::vector<uint8_t> slot_ok;
      std::vector<std::vector<float>> vals;
      std::vector<ExtractRaw> spec_raw;
      std::vector<double> spec_post_us;
      std::vector<std::string> mat_err;
      std::vector<std::string> mat_code;
    };

    const bool use_sparse_base =
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
        cuda_ && ent.base_ac2_interior_zero;
#else
        false;
#endif
    const Stage21SlotPinLayout pin_lay = Stage21SlotPinLayout::build(
        ent.workers[0]->tab, ent.workers[0]->exec->smem_tile_active(), use_sparse_base,
        use_sparse_base ? meta.nbgrpt : 0);

    auto prep_slot = [&](Stage21Worker& wk, Stage21PrepScratch& ps, int32_t j, int32_t h, int32_t tid32,
                         char* pin_slot_base, HeteroSlotData* out) {
      out->err.clear();
      out->code.clear();
      out->reason.clear();
      out->nbpt = 0;
      out->bnd_written = 0;
      out->bnd_masked_skipped = 0;
      const HourInput& hi = hours[static_cast<size_t>(h)];
      const bool want_mask = (hi.mask_id >= 0);
      auto hdesc1 = [&](int32_t hh) { return "hour " + std::to_string(hh) + " (" + hdesc({hh}) + ")"; };
      if (ps.compda.size() != ent.base_compda.size()) {
        ps.compda = ent.base_compda;
      } else {
        for (int32_t jc : {meta.jbotlv, meta.jdp1, meta.jdp2, meta.jdp3})
          if (jc >= 1)
            std::memcpy(ps.compda.data() + static_cast<size_t>(jc - 1) * np,
                        ent.base_compda.data() + static_cast<size_t>(jc - 1) * np, np * sizeof(float));
      }
      const float* botlev_src = want_mask ? binds[static_cast<size_t>(hi.mask_id)].botlev_h.data() : ent.botlev.data();
      if (want_mask)
        std::memcpy(ps.compda.data() + static_cast<size_t>(meta.jbotlv - 1) * np, botlev_src, np * sizeof(float));
      std::string le;
      if (!(le = stage21_apply_wlev(botlev_src, t0.mcgrd, hi.wlev, meta.jdp1, meta.jdp2, meta.jdp3, ps.compda.data())).empty()) {
        out->err = hdesc1(h) + ": " + le;
        out->code = "refused";
        out->reason = le;
        return;
      }
      if (want_mask) {
        ps.kgrpnt_h = binds[static_cast<size_t>(hi.mask_id)].kgrpnt_h;
        (void)stage21_apply_inactive_dep(ps.kgrpnt_h.data(), ngrid, t0.mcgrd, meta.jdp1, meta.jdp2, meta.jdp3, ps.compda.data());
      } else {
        ps.kgrpnt_h.clear();
      }
      ps.in = ent.in0;
      ps.in.t.compda = ps.compda.data();
      if (want_mask) {
        ps.in.t.kgrpnt = ps.kgrpnt_h.data();
        ps.in.t.grid.kgrpnt = ps.kgrpnt_h.data();
      }
      M1PosBuildOptions bopt;
      bopt.skip_forcing = need_wind;
      bopt.force_generic_adddis = ent.force_generic_adddis;
      std::string fwhy, berr;
      const bool fast = ent.rebind_tpl && m1pos_fast_rebind(*ent.rebind_tpl, ps.in, bopt, &ps.tab, &ps.rb, &fwhy);
      if (!fast) {
        if (!build_m1pos_tables(ps.in, bopt, &ps.tab, &berr)) {
          const std::string why = "device solve abandoned and fallback=none: " + berr;
          out->err = "tile " + std::to_string(tid32) + " (" + hdesc({h}) + "): " + why;
          out->code = stage21_err_is_non_finite(berr) ? "non_finite" : "refused";
          out->reason = why;
        } else {
          const std::string why = "heterogeneous_wlev: fast-rebind fallback (" + fwhy + ")";
          out->err = hdesc1(h) + ": " + why;
          out->code = "refused";
          out->reason = why;
        }
        return;
      }

      float dump_u10 = ps.in.u10, dump_wdic = ps.in.wdic;
      if (need_wind) {
        if (varwi) {
          stage21_write_wind_compda(hi.wx.data(), hi.wy.data(), t0.mcgrd, meta.jwx2, meta.jwy2, meta.jwx3, meta.jwy3,
                                    ps.compda.data());
          const float* wx_p = ps.compda.data() + static_cast<size_t>(meta.jwx2 - 1) * np;
          const float* wy_p = ps.compda.data() + static_cast<size_t>(meta.jwy2 - 1) * np;
          if (!build_m1pos_forcing(ps.in, ps.tab.t, wx_p, wy_p, ps.in.u10, ps.in.wdic, true, &ps.forcing, &berr)) {
            out->err = hdesc1(h) + ": " + berr;
            out->code = "refused";
            out->reason = berr;
            return;
          }
        } else {
#if defined(SWG_STAGE21_MUTANT) && SWG_STAGE21_MUTANT == 2
          const float u10_eff = ent.in0.u10;
          const float wdic_eff = ent.in0.wdic;
#else
          const float u10_eff = hi.u10;
          const float wdic_eff = hi.wdic;
#endif
          dump_u10 = u10_eff;
          dump_wdic = wdic_eff;
          if (!build_m1pos_forcing(ps.in, ps.tab.t, nullptr, nullptr, u10_eff, wdic_eff, false, &ps.forcing, &berr)) {
            out->err = hdesc1(h) + ": " + berr;
            out->code = "refused";
            out->reason = berr;
            return;
          }
        }
      }

      const uint8_t* slot_on = want_mask ? binds[static_cast<size_t>(hi.mask_id)].slot_on.data() : nullptr;
      if (use_sparse_base) {
#if defined(SWG_STAGE21_MUTANT) && SWG_STAGE21_MUTANT == 3
        le = stage21_apply_bspecs_bgridp_sparse(ent.ng, hi.bspecs.data(), meta.nbspec, t0.bgridp, meta.nbgrpt,
                                                ps.compda.data(), &ps.bpt_k0, &ps.bpt_vals, &out->bnd_written,
                                                ent.base_ac2.data(), slot_on, &out->bnd_masked_skipped);
#else
        le = stage21_apply_bspecs_bgridp_sparse(ent.ng, hi.bspecs.data(), meta.nbspec, t0.bgridp, meta.nbgrpt,
                                                ps.compda.data(), &ps.bpt_k0, &ps.bpt_vals, &out->bnd_written,
                                                slot_on, &out->bnd_masked_skipped);
#endif
        if (!le.empty()) {
          out->err = hdesc1(h) + ": " + le;
          out->code = "refused";
          out->reason = le;
          return;
        }
        out->nbpt = static_cast<int32_t>(ps.bpt_k0.size());
      } else {
        ps.work_ac2 = ent.base_ac2;
        if (!(le = stage21_apply_bspecs_bgridp(ent.ng, hi.bspecs.data(), meta.nbspec, t0.bgridp, meta.nbgrpt,
                                               ps.work_ac2.data(), ps.compda.data(), &out->bnd_written, slot_on,
                                               &out->bnd_masked_skipped))
                 .empty()) {
          out->err = hdesc1(h) + ": " + le;
          out->code = "refused";
          out->reason = le;
          return;
        }
      }
      ps.work_cols.resize(static_cast<size_t>(wk.tab.base.ncols_dev) * np);
      stage21_pack_m1cols_raw(ent.in0, wk.tab, ps.compda.data(), ps.work_cols.data());

      if (!dump_root.empty() && dump_hour[static_cast<size_t>(h)]) {
        // Validation-only post-replacement dump (identical format to legacy dump_state)
        const std::string dir = dump_root + "/" + hi.label;
        std::string de;
        if (!(de = stage21_dump_mkdir(dir)).empty()) {
          out->err = hdesc1(h) + ": stage21 dump: " + de;
          out->code = "io";
          out->reason = de;
          return;
        }
        const std::string meta_p = dir + "/meta.json";
        if (::unlink(meta_p.c_str()) != 0 && errno != ENOENT) {
          out->err = hdesc1(h) + ": stage21 dump: unlink " + meta_p;
          out->code = "io";
          out->reason = out->err;
          return;
        }
        const size_t ug = static_cast<size_t>(ngrid);
        const int32_t* kg = want_mask ? ps.kgrpnt_h.data() : t0.kgrpnt;
        std::vector<float> sparse_ac2;
        const float* ac2_p = nullptr;
        if (use_sparse_base) {
          sparse_ac2.assign(n_ac2, 0.f);
          for (size_t bi = 0; bi < ps.bpt_k0.size(); ++bi) {
            const int32_t k0 = ps.bpt_k0[bi];
            if (k0 >= 0 && static_cast<size_t>(k0) < np)
              std::memcpy(sparse_ac2.data() + static_cast<size_t>(k0) * nb, ps.bpt_vals.data() + bi * nb, nb * sizeof(float));
          }
          ac2_p = sparse_ac2.data();
        } else {
          ac2_p = ps.work_ac2.data();
        }
        if (!(de = stage21_dump_file(dir + "/kgrpnt.i32", kg, ug * sizeof(int32_t))).empty() ||
            !(de = stage21_dump_file(dir + "/compda.f32", ps.compda.data(), ps.compda.size() * sizeof(float))).empty() ||
            !(de = stage21_dump_file(dir + "/ac2.f32", ac2_p, n_ac2 * sizeof(float))).empty()) {
          out->err = hdesc1(h) + ": stage21 dump: " + de;
          out->code = "io";
          out->reason = de;
          return;
        }
        const M1PosForcing& fz = need_wind ? ps.forcing : ps.tab.forcing;
        const TTables& tt = ps.tab.t;
        auto di = [](int64_t v) { return std::to_string(v); };
        auto dc = [](uint32_t v) { return "\"" + hex32(v) + "\""; };
        std::string m = "{\"format\":\"swg-stage21-dump-1\",\"label\":" + json_quote(hi.label) + ",\"hour_index\":" + di(h) +
                        ",\"backend\":\"" + std::string(cuda_ ? "cuda" : "cpu") + "\",\"mxc\":" + di(t0.mxc) + ",\"myc\":" + di(t0.myc) +
                        ",\"mcgrd\":" + di(t0.mcgrd) + ",\"mdc\":" + di(t0.mdc) + ",\"msc\":" + di(t0.msc) + ",\"mcmvar\":" + di(t0.mcmvar) +
                        ",\"nbgrpt\":" + di(meta.nbgrpt) + ",\"nbspec\":" + di(meta.nbspec) + ",\"jbotlv\":" + di(meta.jbotlv) +
                        ",\"jdp1\":" + di(meta.jdp1) + ",\"jdp2\":" + di(meta.jdp2) + ",\"jdp3\":" + di(meta.jdp3) +
                        ",\"jwx2\":" + di(meta.jwx2) + ",\"jwy2\":" + di(meta.jwy2) + ",\"jwx3\":" + di(meta.jwx3) +
                        ",\"jwy3\":" + di(meta.jwy3) + ",\"jhsibc\":" + di(ent.ng.jhsibc) + ",\"iwind\":" + di(t0.iwind) +
                        ",\"varwi\":" + di(ent.in0.varwi) + ",\"wlev\":" + stage21_dump_f32(hi.wlev) +
                        ",\"depmin\":" + stage21_dump_f32(t0.depmin) + ",\"u10_eff\":" + stage21_dump_f32(dump_u10) +
                        ",\"wdic_eff\":" + stage21_dump_f32(dump_wdic) + ",\"want_mask\":" + (want_mask ? "true" : "false") +
                        ",\"mask_crc32\":" + dc(hi.mask_crc) + ",\"use_sparse\":" + (use_sparse_base ? "true" : "false") +
                        ",\"fast_rebind_used\":" + (ps.tab.rebind_stamp != 0 ? "true" : "false") +
                        ",\"bnd_written\":" + di(out->bnd_written) + ",\"bnd_masked_skipped\":" + di(out->bnd_masked_skipped) +
                        ",\"forcing_src\":\"" + std::string(need_wind ? "hour" : "tables") + "\",\"crc32\":{" +
                        "\"kgrpnt\":" + dc(crc32_update(0, kg, ug * sizeof(int32_t))) +
                        ",\"compda\":" + dc(stage21_dump_crc(ps.compda)) + ",\"ac2\":" + dc(crc32_update(0, ac2_p, n_ac2 * sizeof(float))) +
                        ",\"kwave\":" + dc(stage21_dump_crc(tt.kwave)) + ",\"cgo\":" + dc(stage21_dump_crc(tt.cgo)) +
                        ",\"sinh2\":" + dc(stage21_dump_crc(tt.sinh2)) + ",\"sbot\":" + dc(stage21_dump_crc(ps.tab.sbot)) +
                        ",\"wpt\":" + dc(stage21_dump_crc(fz.wpt)) + ",\"dirdis\":" + dc(stage21_dump_crc(fz.dirdis)) +
                        ",\"fz_halfp\":" + dc(stage21_dump_crc(fz.fz_halfp)) + ",\"fz_f2pow\":" + dc(stage21_dump_crc(fz.fz_f2pow)) +
                        ",\"fz_fac2\":" + dc(stage21_dump_crc(fz.fz_fac2)) + "},\"sizes\":{\"kwave\":" + di(static_cast<int64_t>(tt.kwave.size())) +
                        ",\"sbot\":" + di(static_cast<int64_t>(ps.tab.sbot.size())) + ",\"wpt\":" + di(static_cast<int64_t>(fz.wpt.size())) +
                        ",\"dirdis\":" + di(static_cast<int64_t>(fz.dirdis.size())) + ",\"fz_halfp\":" + di(static_cast<int64_t>(fz.fz_halfp.size())) +
                        "}}\n";
        if (!(de = stage21_dump_file(meta_p, m.data(), m.size())).empty()) {
          out->err = hdesc1(h) + ": stage21 dump: " + de;
          out->code = "io";
          out->reason = de;
          return;
        }
      }

      (void)j;
      if (cuda_ && pin_slot_base) {
        stage21_pack_slot_to_pin(pin_lay, pin_slot_base, ps.tab, need_wind ? &ps.forcing : nullptr,
                                 use_sparse_base ? ps.bpt_k0.data() : nullptr,
                                 use_sparse_base ? ps.bpt_vals.data() : nullptr, out->nbpt, ps.work_cols.data(),
                                 &out->du, &out->fu, &out->bpt_k0_pin, &out->bpt_vals_pin, &out->cols_pin);
        if (!use_sparse_base) out->dense_ac2 = ps.work_ac2;
      } else {
        out->cpu_tab = ps.tab;
        if (need_wind) out->cpu_forcing = ps.forcing;
        out->dense_ac2 = ps.work_ac2;
        out->cpu_cols = ps.work_cols;
        out->cpu_compda = ps.compda;
      }
    };

    auto check_prep_buf = [&](size_t tid, const HeteroTileBuf& tb) -> bool {
      const Stage21TilePlan& tile = tiles[tid];
      const int32_t T = static_cast<int32_t>(tile.hour_indices.size());
      bool ok = true;
      for (int32_t j = 0; j < T; ++j) {
        if (!tb.slots[static_cast<size_t>(j)].err.empty()) {
          const auto& s = tb.slots[static_cast<size_t>(j)];
          record_err(s.err, s.code.empty() ? "refused" : s.code.c_str(), static_cast<int32_t>(tid),
                     {tile.hour_indices[static_cast<size_t>(j)]}, s.reason);
          ok = false;
        }
      }
      return ok;
    };

    auto check_mat_buf = [&](const HeteroRoiBuf& rb) -> bool {
      bool ok = true;
      for (size_t j = 0; j < rb.hour_indices.size(); ++j) {
        if (!rb.mat_err[j].empty()) {
          const char* code = rb.mat_code[j].empty() ? "refused" : rb.mat_code[j].c_str();
          record_err(rb.mat_err[j], code, rb.tile_id, {rb.hour_indices[j]}, rb.mat_err[j]);
          ok = false;
        }
      }
      return ok;
    };

    auto build_mat_slot = [&](HeteroRoiBuf& rb, size_t j) {
      if (!rb.slot_ok[j]) return;
      const int32_t h = rb.hour_indices[j];
      const bool wm = rb.want_mat[j] != 0;
      const bool ws = rb.want_spec[j] != 0;
      finalize_hour_post(h, rb.tile_id, rb.stream_id, rb.iters[j], rb.accurs[j], rb.bnd_written[j], rb.bnd_skipped[j],
                         wm, wm ? &rb.vals[j] : nullptr, ws, ws ? &rb.spec_raw[j] : nullptr, &rb.mat_err[j],
                         &rb.mat_code[j], &rb.spec_post_us[j]);
    };

    if (ent.workers.size() == 1 || tiles.size() <= 1) {
      // Single-stream wide G=B executor (Stage-21 v4 default): double-buffered CPU prep + async H2D + GPU solve + parallel MAT-5 & SPECOUT!
      Stage21Worker& wk = *ent.workers[0];
      PhaseUs& ph = phase[0];
      std::string werr;
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
      if (cuda_ && !m1pos_cuda_bind_thread(wk.exec.get(), &werr)) {
        record_err("stream 0: " + werr);
      }
#endif
      if (!any_err.load(std::memory_order_acquire) && !tiles.empty()) {
        HeteroTileBuf tbuf[2];
        HeteroRoiBuf rbuf[2];
        for (int b = 0; b < 2; ++b) {
          tbuf[b].slots.resize(static_cast<size_t>(ent.max_tile));
          rbuf[b].vals.assign(static_cast<size_t>(ent.max_tile), std::vector<float>(wk.roi_values.size()));
          rbuf[b].spec_raw.resize(static_cast<size_t>(ent.max_tile));
          rbuf[b].want_mat.resize(static_cast<size_t>(ent.max_tile), 0);
          rbuf[b].want_spec.resize(static_cast<size_t>(ent.max_tile), 0);
          rbuf[b].slot_ok.resize(static_cast<size_t>(ent.max_tile), 0);
          rbuf[b].spec_post_us.resize(static_cast<size_t>(ent.max_tile), 0.0);
          rbuf[b].iters.resize(static_cast<size_t>(ent.max_tile), 0);
          rbuf[b].accurs.resize(static_cast<size_t>(ent.max_tile), 0.0);
          rbuf[b].bnd_written.resize(static_cast<size_t>(ent.max_tile), 0);
          rbuf[b].bnd_skipped.resize(static_cast<size_t>(ent.max_tile), 0);
          rbuf[b].mat_err.resize(static_cast<size_t>(ent.max_tile));
          rbuf[b].mat_code.resize(static_cast<size_t>(ent.max_tile));
        }

        Stage21ThreadPool::Group prep_grp, mat_grp;
        struct GroupGuard {
          Stage21ThreadPool::Group* a;
          Stage21ThreadPool::Group* b;
          ~GroupGuard() {
            a->wait();
            b->wait();
          }
        } grp_guard{&prep_grp, &mat_grp};

        auto launch_prep = [&](size_t tid, int buf_idx) {
          const Stage21TilePlan& tile = tiles[tid];
          const size_t T = tile.hour_indices.size();
          const int32_t tid32 = static_cast<int32_t>(tid);
          char* slab_base = (cuda_ && wk.stage_pin[buf_idx].ptr) ? static_cast<char*>(wk.stage_pin[buf_idx].ptr) : nullptr;
          prep_grp.start(pool, T, [&, tid, buf_idx, tid32, slab_base](size_t j, int32_t pw) {
            char* sbase = slab_base ? (slab_base + j * wk.slot_pin_bytes) : nullptr;
            prep_slot(wk, wk.prep_pool[static_cast<size_t>(pw)], static_cast<int32_t>(j),
                      tiles[tid].hour_indices[j], tid32, sbase, &tbuf[buf_idx].slots[j]);
          });
        };

        // Prime tile 0 into buffer 0
        const auto tp0 = Clock::now();
        launch_prep(0, 0);
        prep_grp.wait();
        ph.tables += us_since(tp0);
        ph.table_builds += static_cast<int64_t>(tiles[0].hour_indices.size());
        size_t prepped_tid = 0;
        int prepped_buf = 0;
        bool prev_mat_active = false;
        int prev_mat_buf = -1;

        for (size_t tid = 0; tid < tiles.size(); ++tid) {
          if (wk.fatal_retired) break;
          const int32_t beh = best_err_hour.load(std::memory_order_acquire);
          if (beh <= suffix_min_hour[tid]) break;
          if (tile_min_hour[tid] >= beh) continue;

          const Stage21TilePlan& tile = tiles[tid];
          const int32_t T = static_cast<int32_t>(tile.hour_indices.size());
          const int32_t tid32 = static_cast<int32_t>(tid);
          auto hdesc1 = [&](int32_t hh) { return "hour " + std::to_string(hh) + " (" + hdesc({hh}) + ")"; };
          int cur = (prepped_tid == tid) ? prepped_buf : 0;
          if (prepped_tid != tid) {
            const auto tp_i = Clock::now();
            launch_prep(tid, cur);
            prep_grp.wait();
            ph.tables += us_since(tp_i);
            ph.table_builds += static_cast<int64_t>(tile.hour_indices.size());
            prepped_tid = tid;
            prepped_buf = cur;
          }
          if (!check_prep_buf(tid, tbuf[cur])) continue;
          const int nxt = cur ^ 1;

          // Step A: enqueue ALL slot uploads for tile `tid` from pinned staging (ZERO per-array sync on CUDA!)
          const auto tu0 = Clock::now();
          bool up_ok = true;
          for (int32_t j = 0; j < T; ++j) {
            const int32_t h = tile.hour_indices[static_cast<size_t>(j)];
            const HeteroSlotData& sd = tbuf[cur].slots[static_cast<size_t>(j)];
            if (cuda_) {
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
              if (!m1pos_cuda_upload_depth_slot_async(wk.exec.get(), j, sd.du, &werr)) {
                record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                up_ok = false;
                break;
              }
              if (need_wind && !m1pos_cuda_upload_forcing_async(wk.exec.get(), j, sd.fu, &werr)) {
                record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                up_ok = false;
                break;
              }
              if (use_sparse_base) {
                if (!m1pos_cuda_upload_state_sparse_async(wk.exec.get(), j, sd.bpt_k0_pin, sd.bpt_vals_pin, sd.nbpt, &werr)) {
                  record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                  up_ok = false;
                  break;
                }
              } else {
                if (!wk.exec->upload_state(j, sd.dense_ac2.data(), nullptr, &werr)) {
                  record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                  up_ok = false;
                  break;
                }
              }
              if (!m1pos_cuda_upload_m1cols_async(wk.exec.get(), j, sd.cols_pin, &werr)) {
                record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                up_ok = false;
                break;
              }
#endif
            } else {
              if (!wk.exec->upload_depth_slot(j, sd.cpu_tab, &werr) ||
                  (need_wind && !wk.exec->upload_forcing(j, sd.cpu_forcing, &werr)) ||
                  !wk.exec->upload_state(j, sd.dense_ac2.data(), nullptr, &werr) ||
                  !wk.exec->upload_m1cols(j, sd.cpu_cols.data(), &werr)) {
                record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                up_ok = false;
                break;
              }
            }
          }
          ph.rebind += us_since(tu0);
          if (!up_ok) {
            drain_worker_dma(wk);
            continue;
          }

          // Step B: overlap tile `tid + 1` CPU prep on prep_threads while GPU solves tile `tid`!
          const bool launched_next =
              (tid + 1 < tiles.size()) && (tile_min_hour[tid + 1] < best_err_hour.load(std::memory_order_acquire));
          if (launched_next) {
            launch_prep(tid + 1, nxt);
            prepped_tid = tid + 1;
            prepped_buf = nxt;
            ph.table_builds += static_cast<int64_t>(tiles[tid + 1].hour_indices.size());
          }

          // Step C: solve tile `tid` (all T heterogeneous depth/mask/wind/bnd hours in parallel on GPU!)
          const auto tv0 = Clock::now();
          M1PosSolveConfig scfg;
          scfg.initial_active.resize(static_cast<size_t>(T));
          for (int32_t j = 0; j < T; ++j) scfg.initial_active[static_cast<size_t>(j)] = j;
          M1PosSolver solver(wk.in, wk.tab, wk.exec.get(), scfg, ent.max_tile);
          if (!wk.exec->reset_counters(&werr) || !solver.begin(&werr) || !solver.run(&werr)) {
            std::vector<int32_t> bad;
            for (int32_t j = 0; j < T; ++j) {
              bool fj = solver.case_failed(j);
              if (!fj) {
                unsigned long long cnt[kM1NumCounters] = {};
                std::string cerr;
                fj = wk.exec->m1_counters(j, cnt, &cerr) && !m1pos_uncovered_events(cnt).empty();
              }
              if (fj) bad.push_back(tile.hour_indices[static_cast<size_t>(j)]);
            }
            const std::vector<int32_t>& fail_hours = bad.empty() ? tile.hour_indices : bad;
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
            if (cuda_) {
              std::string clear_err;
              (void)m1pos_cuda_clear_state(wk.exec.get(), &clear_err);
            }
#endif
            drain_worker_dma(wk);
            record_err("tile " + std::to_string(tid) + " solve: " + werr + " (" + hdesc(fail_hours) + ")",
                       stage21_err_is_non_finite(werr) ? "non_finite" : "refused", tid32, fail_hours, werr);
            if (launched_next) prep_grp.wait();
            continue;
          }
          ph.solve += us_since(tv0);

          // Step D: extract & download ROI + optional SPECOUT for tile `tid` into a buffer disjoint from prev_mat_buf!
          const auto tm0 = Clock::now();
          const int rcur = prev_mat_active ? (prev_mat_buf ^ 1) : 0;
          HeteroRoiBuf& rb = rbuf[rcur];
          rb.tile_id = tid32;
          rb.stream_id = 0;
          rb.hour_indices = tile.hour_indices;
          double tile_spec_ext_us = 0.0;
          for (int32_t j = 0; j < T; ++j) {
            const size_t uj = static_cast<size_t>(j);
            const int32_t h = tile.hour_indices[uj];
            const HeteroSlotData& sd = tbuf[cur].slots[uj];
            const bool want_mat = !hours[static_cast<size_t>(h)].output.empty();
            const bool want_spec = !hours[static_cast<size_t>(h)].specout_out.empty();
            rb.want_mat[uj] = want_mat ? 1 : 0;
            rb.want_spec[uj] = want_spec ? 1 : 0;
            rb.slot_ok[uj] = 0;
            rb.mat_err[uj].clear();
            rb.mat_code[uj].clear();
            rb.spec_post_us[uj] = 0.0;
            SwgRoiOutputs host{want_mat ? rb.vals[uj].data() : nullptr, nullptr, nullptr, nullptr};
            const int32_t act = 0;
            int32_t rs = SWG_ROI_OK;
            bool slot_failed = false;
            if (cuda_) {
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
              void* st_ptr = nullptr;
              const float *d_ac2 = nullptr, *d_dep2 = nullptr, *d_qb = nullptr, *d_dsxs = nullptr, *d_ubot = nullptr;
              if (!m1pos_cuda_roi_view(wk.exec.get(), j, want_mat ? t0.jqb : 0,
                                       (want_mat && meta.has_dissurf) ? meta.jdsxs : 0, want_mat ? t0.jubot : 0,
                                       &st_ptr, &d_ac2, &d_dep2, &d_qb, &d_dsxs, &d_ubot, &werr)) {
                drain_worker_dma(wk);
                record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                slot_failed = true;
              }
              if (!slot_failed && want_mat) {
                SwgRoiState st{SWG_ROI_ABI_VERSION, d_ac2, static_cast<int64_t>(n_ac2), static_cast<int64_t>(nb),
                               SWG_ROI_LAYOUT_DIR_FAST, d_dep2, d_qb, d_dsxs, d_ubot, static_cast<int64_t>(np)};
                SwgRoiOutputs dev{};
                rs = swg_roi_plan_outputs(wk.roi_plan.get(), &dev);
                if (rs == SWG_ROI_OK) {
                  dev.wet_mask = nullptr;
                  dev.witness = nullptr;
                  dev.ac2_sparse = nullptr;
                  rs = swg_roi_extract(wk.roi_plan.get(), &st, &act, 1, &dev, st_ptr);
                }
                if (rs == SWG_ROI_OK) rs = swg_roi_download(wk.roi_plan.get(), &dev, 1, &host, st_ptr);
              }
              if (!slot_failed && rs == SWG_ROI_OK && want_spec) {
                const auto tse0 = Clock::now();
                std::string se = wk.specout_cx->run_stream(d_ac2, d_dep2, st_ptr);
                if (se.empty()) se = wk.specout_cx->fetch_raw_stream(&rb.spec_raw[uj], st_ptr);
                tile_spec_ext_us += us_since(tse0);
                if (!se.empty()) {
                  drain_worker_dma(wk);
                  const std::string why = "specout: " + se;
                  record_err(hdesc1(h) + ": " + why, "refused", tid32, {h}, why);
                  slot_failed = true;
                }
              }
#endif
            } else {
              if (!wk.exec->download_state(j, wk.work_ac2.data(), nullptr, nullptr, &werr)) {
                record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                slot_failed = true;
              }
              if (!slot_failed && want_mat) {
                std::vector<float> cd = sd.cpu_compda;
                if (!wk.exec->download_m1cols(j, wk.work_cols.data(), &werr)) {
                  record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                  slot_failed = true;
                } else if (!solver.materialize(j, wk.work_cols.data(), solver.iters_begun(j), solver.iters_done(j),
                                               cd.data(), &werr, sd.cpu_tab.t.conv_mask.data())) {
                  record_err(hdesc1(h) + ": materialize failed: " + werr, "refused", tid32, {h}, werr);
                  slot_failed = true;
                } else {
                  auto colp = [&](int32_t jc) { return cd.data() + static_cast<size_t>(jc - 1) * np; };
                  std::memcpy(wk.h_cols.data(), colp(t0.jdp2), np * sizeof(float));
                  std::fill(wk.h_cols.begin() + static_cast<std::ptrdiff_t>(np), wk.h_cols.end(), 0.f);
                  if (t0.jqb > 1) std::memcpy(wk.h_cols.data() + np, colp(t0.jqb), np * sizeof(float));
                  if (meta.has_dissurf && meta.jdsxs > 1 && meta.jdsxs <= t0.mcmvar)
                    std::memcpy(wk.h_cols.data() + 2 * np, colp(meta.jdsxs), np * sizeof(float));
                  if (t0.jubot > 1) std::memcpy(wk.h_cols.data() + 3 * np, colp(t0.jubot), np * sizeof(float));
                  SwgRoiState st{SWG_ROI_ABI_VERSION, wk.work_ac2.data(), static_cast<int64_t>(n_ac2), static_cast<int64_t>(nb),
                                 SWG_ROI_LAYOUT_DIR_FAST, wk.h_cols.data(), t0.jqb > 1 ? wk.h_cols.data() + np : nullptr,
                                 meta.has_dissurf ? wk.h_cols.data() + 2 * np : nullptr,
                                 t0.jubot > 1 ? wk.h_cols.data() + 3 * np : nullptr, static_cast<int64_t>(np)};
                  rs = swg_roi_extract(wk.roi_plan.get(), &st, &act, 1, &host, nullptr);
                }
              }
              if (!slot_failed && rs == SWG_ROI_OK && want_spec) {
                const auto tse0 = Clock::now();
                const float* dep2_p = sd.cpu_compda.data() + static_cast<size_t>(t0.jdp2 - 1) * np;
                extract_cpu(ent.specout_plan, wk.work_ac2.data(), dep2_p, &rb.spec_raw[uj]);
                tile_spec_ext_us += us_since(tse0);
              }
            }
            if (!slot_failed && rs != SWG_ROI_OK) {
              drain_worker_dma(wk);
              const std::string why =
                  "roi: " + std::string(swg_roi_status_str(rs)) + ": " + swg_roi_last_error(wk.roi_plan.get());
              record_err(hdesc1(h) + " " + why, "refused", tid32, {h}, why);
              slot_failed = true;
            }
            if (slot_failed) {
              if (wk.fatal_retired) break;
              continue;
            }
            const auto& lg = solver.log(j);
            rb.iters[uj] = static_cast<int32_t>(lg.size());
            rb.accurs[uj] = lg.empty() ? 0.0 : static_cast<double>(lg.back().accur);
            rb.bnd_written[uj] = sd.bnd_written;
            rb.bnd_skipped[uj] = sd.bnd_masked_skipped;
            rb.slot_ok[uj] = 1;
          }
          const double tm_tot = us_since(tm0);
          ph.specout += tile_spec_ext_us;
          ph.roi_mat += std::max(0.0, tm_tot - tile_spec_ext_us);

          // Step E: join previous tile's MAT-5 + SPECOUT finalize/ASCII build before launching current tile's build
          if (prev_mat_active) {
            mat_grp.wait();
            prev_mat_active = false;
            for (size_t pj = 0; pj < rbuf[prev_mat_buf].hour_indices.size(); ++pj)
              ph.specout += rbuf[prev_mat_buf].spec_post_us[pj];
            (void)check_mat_buf(rbuf[prev_mat_buf]);
          }
          mat_grp.start(pool, static_cast<size_t>(T), [&, rcur](size_t j, int32_t) {
            build_mat_slot(rbuf[rcur], j);
          });
          prev_mat_active = true;
          prev_mat_buf = rcur;

          // Step F: wait for tile `tid + 1` prep (already overlapped with GPU solve!)
          if (launched_next) {
            const auto twp0 = Clock::now();
            prep_grp.wait();
            ph.stage += us_since(twp0);
          }
        }
        if (prev_mat_active) {
          const auto twm0 = Clock::now();
          mat_grp.wait();
          const double twm_us = us_since(twm0);
          double post_sp_us = 0.0;
          for (size_t pj = 0; pj < rbuf[prev_mat_buf].hour_indices.size(); ++pj)
            post_sp_us += rbuf[prev_mat_buf].spec_post_us[pj];
          ph.specout += post_sp_us;
          ph.roi_mat += std::max(0.0, twm_us - post_sp_us);
          (void)check_mat_buf(rbuf[prev_mat_buf]);
        }
      }
    } else {
      // Multi-stream heterogeneous workers (caller explicitly set streams > 1 with heterogeneous_wlev: true)
      auto hetero_stream_fn = [&](size_t wid) {
        Stage21Worker& wk = *ent.workers[wid];
        PhaseUs& ph = phase[wid];
        std::string werr;
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
        if (cuda_ && !m1pos_cuda_bind_thread(wk.exec.get(), &werr)) {
          record_err("stream " + std::to_string(wid) + ": " + werr);
          return;
        }
#endif
        HeteroTileBuf tb;
        tb.slots.resize(static_cast<size_t>(ent.max_tile));
        HeteroRoiBuf rb;
        rb.vals.assign(static_cast<size_t>(ent.max_tile), std::vector<float>(wk.roi_values.size()));
        rb.spec_raw.resize(static_cast<size_t>(ent.max_tile));
        rb.want_mat.resize(static_cast<size_t>(ent.max_tile), 0);
        rb.want_spec.resize(static_cast<size_t>(ent.max_tile), 0);
        rb.slot_ok.resize(static_cast<size_t>(ent.max_tile), 0);
        rb.spec_post_us.resize(static_cast<size_t>(ent.max_tile), 0.0);
        rb.iters.resize(static_cast<size_t>(ent.max_tile), 0);
        rb.accurs.resize(static_cast<size_t>(ent.max_tile), 0.0);
        rb.bnd_written.resize(static_cast<size_t>(ent.max_tile), 0);
        rb.bnd_skipped.resize(static_cast<size_t>(ent.max_tile), 0);
        rb.mat_err.resize(static_cast<size_t>(ent.max_tile));
        rb.mat_code.resize(static_cast<size_t>(ent.max_tile));
        while (!wk.fatal_retired) {
          const size_t tid = next_tile.fetch_add(1, std::memory_order_relaxed);
          if (tid >= tiles.size()) break;
          const int32_t beh = best_err_hour.load(std::memory_order_acquire);
          if (beh <= suffix_min_hour[tid]) break;
          if (tile_min_hour[tid] >= beh) continue;
          const Stage21TilePlan& tile = tiles[tid];
          const int32_t T = static_cast<int32_t>(tile.hour_indices.size());
          const int32_t tid32 = static_cast<int32_t>(tid);
          auto hdesc1 = [&](int32_t hh) { return "hour " + std::to_string(hh) + " (" + hdesc({hh}) + ")"; };
          const auto tp0 = Clock::now();
          char* slab_base = (cuda_ && wk.stage_pin[0].ptr) ? static_cast<char*>(wk.stage_pin[0].ptr) : nullptr;
          for (int32_t j = 0; j < T; ++j) {
            char* sbase = slab_base ? (slab_base + static_cast<size_t>(j) * wk.slot_pin_bytes) : nullptr;
            prep_slot(wk, wk.prep_pool[0], j, tile.hour_indices[static_cast<size_t>(j)], tid32, sbase,
                      &tb.slots[static_cast<size_t>(j)]);
          }
          ph.tables += us_since(tp0);
          ph.table_builds += T;
          if (!check_prep_buf(tid, tb)) continue;
          const auto tu0 = Clock::now();
          bool up_ok = true;
          for (int32_t j = 0; j < T; ++j) {
            const int32_t h = tile.hour_indices[static_cast<size_t>(j)];
            const HeteroSlotData& sd = tb.slots[static_cast<size_t>(j)];
            if (cuda_) {
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
              if (!m1pos_cuda_upload_depth_slot_async(wk.exec.get(), j, sd.du, &werr) ||
                  (need_wind && !m1pos_cuda_upload_forcing_async(wk.exec.get(), j, sd.fu, &werr)) ||
                  (use_sparse_base ? !m1pos_cuda_upload_state_sparse_async(wk.exec.get(), j, sd.bpt_k0_pin, sd.bpt_vals_pin, sd.nbpt, &werr)
                                   : !wk.exec->upload_state(j, sd.dense_ac2.data(), nullptr, &werr)) ||
                  !m1pos_cuda_upload_m1cols_async(wk.exec.get(), j, sd.cols_pin, &werr)) {
                drain_worker_dma(wk);
                record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                up_ok = false;
                break;
              }
#endif
            } else {
              if (!wk.exec->upload_depth_slot(j, sd.cpu_tab, &werr) ||
                  (need_wind && !wk.exec->upload_forcing(j, sd.cpu_forcing, &werr)) ||
                  !wk.exec->upload_state(j, sd.dense_ac2.data(), nullptr, &werr) ||
                  !wk.exec->upload_m1cols(j, sd.cpu_cols.data(), &werr)) {
                record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                up_ok = false;
                break;
              }
            }
          }
          ph.rebind += us_since(tu0);
          if (!up_ok) continue;
          const auto tv0 = Clock::now();
          M1PosSolveConfig scfg;
          scfg.initial_active.resize(static_cast<size_t>(T));
          for (int32_t j = 0; j < T; ++j) scfg.initial_active[static_cast<size_t>(j)] = j;
          M1PosSolver solver(wk.in, wk.tab, wk.exec.get(), scfg, ent.max_tile);
          if (!wk.exec->reset_counters(&werr) || !solver.begin(&werr) || !solver.run(&werr)) {
            std::vector<int32_t> bad;
            for (int32_t j = 0; j < T; ++j) {
              bool fj = solver.case_failed(j);
              if (!fj) {
                unsigned long long cnt[kM1NumCounters] = {};
                std::string cerr;
                fj = wk.exec->m1_counters(j, cnt, &cerr) && !m1pos_uncovered_events(cnt).empty();
              }
              if (fj) bad.push_back(tile.hour_indices[static_cast<size_t>(j)]);
            }
            const std::vector<int32_t>& fail_hours = bad.empty() ? tile.hour_indices : bad;
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
            if (cuda_) {
              std::string clear_err;
              (void)m1pos_cuda_clear_state(wk.exec.get(), &clear_err);
            }
#endif
            drain_worker_dma(wk);
            record_err("tile " + std::to_string(tid) + " solve: " + werr + " (" + hdesc(fail_hours) + ")",
                       stage21_err_is_non_finite(werr) ? "non_finite" : "refused", tid32, fail_hours, werr);
            continue;
          }
          ph.solve += us_since(tv0);
          const auto tm0 = Clock::now();
          rb.tile_id = tid32;
          rb.stream_id = static_cast<int32_t>(wid);
          rb.hour_indices = tile.hour_indices;
          double tile_spec_us = 0.0;
          for (int32_t j = 0; j < T; ++j) {
            const size_t uj = static_cast<size_t>(j);
            const int32_t h = tile.hour_indices[uj];
            const HeteroSlotData& sd = tb.slots[uj];
            const bool want_mat = !hours[static_cast<size_t>(h)].output.empty();
            const bool want_spec = !hours[static_cast<size_t>(h)].specout_out.empty();
            rb.want_mat[uj] = want_mat ? 1 : 0;
            rb.want_spec[uj] = want_spec ? 1 : 0;
            rb.slot_ok[uj] = 0;
            rb.mat_err[uj].clear();
            rb.mat_code[uj].clear();
            rb.spec_post_us[uj] = 0.0;
            SwgRoiOutputs host{want_mat ? rb.vals[uj].data() : nullptr, nullptr, nullptr, nullptr};
            const int32_t act = 0;
            int32_t rs = SWG_ROI_OK;
            bool slot_failed = false;
            if (cuda_) {
#if defined(SWG_HAVE_CUDA) && SWG_HAVE_CUDA
              void* st_ptr = nullptr;
              const float *d_ac2 = nullptr, *d_dep2 = nullptr, *d_qb = nullptr, *d_dsxs = nullptr, *d_ubot = nullptr;
              if (!m1pos_cuda_roi_view(wk.exec.get(), j, want_mat ? t0.jqb : 0,
                                       (want_mat && meta.has_dissurf) ? meta.jdsxs : 0, want_mat ? t0.jubot : 0,
                                       &st_ptr, &d_ac2, &d_dep2, &d_qb, &d_dsxs, &d_ubot, &werr)) {
                drain_worker_dma(wk);
                record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                slot_failed = true;
              }
              if (!slot_failed && want_mat) {
                SwgRoiState st{SWG_ROI_ABI_VERSION, d_ac2, static_cast<int64_t>(n_ac2), static_cast<int64_t>(nb),
                               SWG_ROI_LAYOUT_DIR_FAST, d_dep2, d_qb, d_dsxs, d_ubot, static_cast<int64_t>(np)};
                SwgRoiOutputs dev{};
                rs = swg_roi_plan_outputs(wk.roi_plan.get(), &dev);
                if (rs == SWG_ROI_OK) {
                  dev.wet_mask = nullptr;
                  dev.witness = nullptr;
                  dev.ac2_sparse = nullptr;
                  rs = swg_roi_extract(wk.roi_plan.get(), &st, &act, 1, &dev, st_ptr);
                }
                if (rs == SWG_ROI_OK) rs = swg_roi_download(wk.roi_plan.get(), &dev, 1, &host, st_ptr);
              }
              if (!slot_failed && rs == SWG_ROI_OK && want_spec) {
                const auto tse0 = Clock::now();
                std::string se = wk.specout_cx->run_stream(d_ac2, d_dep2, st_ptr);
                if (se.empty()) se = wk.specout_cx->fetch_raw_stream(&rb.spec_raw[uj], st_ptr);
                tile_spec_us += us_since(tse0);
                if (!se.empty()) {
                  drain_worker_dma(wk);
                  const std::string why = "specout: " + se;
                  record_err(hdesc1(h) + ": " + why, "refused", tid32, {h}, why);
                  slot_failed = true;
                }
              }
#endif
            } else {
              if (!wk.exec->download_state(j, wk.work_ac2.data(), nullptr, nullptr, &werr)) {
                record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                slot_failed = true;
              }
              if (!slot_failed && want_mat) {
                std::vector<float> cd = sd.cpu_compda;
                if (!wk.exec->download_m1cols(j, wk.work_cols.data(), &werr) ||
                    !solver.materialize(j, wk.work_cols.data(), solver.iters_begun(j), solver.iters_done(j), cd.data(), &werr,
                                        sd.cpu_tab.t.conv_mask.data())) {
                  record_err(hdesc1(h) + ": " + werr, "refused", tid32, {h}, werr);
                  slot_failed = true;
                } else {
                  auto colp = [&](int32_t jc) { return cd.data() + static_cast<size_t>(jc - 1) * np; };
                  std::memcpy(wk.h_cols.data(), colp(t0.jdp2), np * sizeof(float));
                  std::fill(wk.h_cols.begin() + static_cast<std::ptrdiff_t>(np), wk.h_cols.end(), 0.f);
                  if (t0.jqb > 1) std::memcpy(wk.h_cols.data() + np, colp(t0.jqb), np * sizeof(float));
                  if (meta.has_dissurf && meta.jdsxs > 1 && meta.jdsxs <= t0.mcmvar)
                    std::memcpy(wk.h_cols.data() + 2 * np, colp(meta.jdsxs), np * sizeof(float));
                  if (t0.jubot > 1) std::memcpy(wk.h_cols.data() + 3 * np, colp(t0.jubot), np * sizeof(float));
                  SwgRoiState st{SWG_ROI_ABI_VERSION, wk.work_ac2.data(), static_cast<int64_t>(n_ac2), static_cast<int64_t>(nb),
                                 SWG_ROI_LAYOUT_DIR_FAST, wk.h_cols.data(), t0.jqb > 1 ? wk.h_cols.data() + np : nullptr,
                                 meta.has_dissurf ? wk.h_cols.data() + 2 * np : nullptr,
                                 t0.jubot > 1 ? wk.h_cols.data() + 3 * np : nullptr, static_cast<int64_t>(np)};
                  rs = swg_roi_extract(wk.roi_plan.get(), &st, &act, 1, &host, nullptr);
                }
              }
              if (!slot_failed && rs == SWG_ROI_OK && want_spec) {
                const auto tse0 = Clock::now();
                const float* dep2_p = sd.cpu_compda.data() + static_cast<size_t>(t0.jdp2 - 1) * np;
                extract_cpu(ent.specout_plan, wk.work_ac2.data(), dep2_p, &rb.spec_raw[uj]);
                tile_spec_us += us_since(tse0);
              }
            }
            if (!slot_failed && rs != SWG_ROI_OK) {
              drain_worker_dma(wk);
              const std::string why =
                  "roi: " + std::string(swg_roi_status_str(rs)) + ": " + swg_roi_last_error(wk.roi_plan.get());
              record_err(hdesc1(h) + " " + why, "refused", tid32, {h}, why);
              slot_failed = true;
            }
            if (slot_failed) {
              if (wk.fatal_retired) break;
              continue;
            }
            const auto& lg = solver.log(j);
            rb.iters[uj] = static_cast<int32_t>(lg.size());
            rb.accurs[uj] = lg.empty() ? 0.0 : static_cast<double>(lg.back().accur);
            rb.bnd_written[uj] = sd.bnd_written;
            rb.bnd_skipped[uj] = sd.bnd_masked_skipped;
            rb.slot_ok[uj] = 1;
          }
          for (int32_t j = 0; j < T; ++j) {
            const size_t uj = static_cast<size_t>(j);
            if (!rb.slot_ok[uj]) continue;
            build_mat_slot(rb, uj);
            tile_spec_us += rb.spec_post_us[uj];
          }
          (void)check_mat_buf(rb);
          const double tm_tot = us_since(tm0);
          ph.specout += tile_spec_us;
          ph.roi_mat += std::max(0.0, tm_tot - tile_spec_us);
        }
      };
      std::vector<std::thread> threads;
      threads.reserve(n_workers - 1);
      for (size_t w = 1; w < n_workers; ++w) threads.emplace_back(hetero_stream_fn, w);
      hetero_stream_fn(0);
      for (std::thread& th : threads) th.join();
    }
  } else if (n_workers <= 1) {
    worker_fn(0);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(n_workers - 1);
    for (size_t w = 1; w < n_workers; ++w) threads.emplace_back(worker_fn, w);
    worker_fn(0);
    for (std::thread& th : threads) th.join();
  }
  const double t_comp = us_since(t_comp0);
  if (any_err.load(std::memory_order_acquire)) {
    fail->code = first_code;
    fail->reason = first_reason;
    fail->tile_id = first_tile;
    fail->hour_indices = first_hours;
    return first_err.empty() ? "stage21 worker error" : first_err;
  }
  for (size_t h = 0; h < H; ++h)
    if (!results[h].ok) return "internal: hour " + std::to_string(h) + " produced no result";

  // Collect ROI counters AFTER all streams have finished (swg_roi_counters synchronizes device on CUDA)
  uint64_t atan2_slow = 0, atan2_undecided = 0;
  for (const auto& wk : ent.workers) {
    SwgRoiCounters rc{};
    if (swg_roi_counters(wk->roi_plan.get(), &rc) != SWG_ROI_OK) return "roi counters unavailable";
    atan2_slow += rc.atan2_slow;
    atan2_undecided += rc.atan2_undecided;
  }

  // Phase 3: two-phase batch publication (write & close ALL temp files before renaming ANY!)
  const auto tw0 = Clock::now();
  size_t outputs_published = 0;
  {
    std::vector<PublishItem> pub;
    pub.reserve(H * 2);
    for (size_t h = 0; h < H; ++h) {
      if (!hours[h].output.empty()) pub.push_back({hours[h].output, results[h].mat.data(), results[h].mat.size()});
      if (!hours[h].specout_out.empty())
        pub.push_back({hours[h].specout_out, results[h].specout_ascii.data(), results[h].specout_ascii.size()});
    }
    outputs_published = pub.size();
    if (!(e = publish_batch_two_phase(pub, &fail->outputs_written)).empty()) {
      fail->code = "io";
      fail->phase = 3;
      fail->hour_indices.resize(H);
      for (size_t h = 0; h < H; ++h) fail->hour_indices[h] = static_cast<int32_t>(h);
      return e;
    }
  }
  const double t_write = us_since(tw0);
  if (batch_has_bnd_coords && !ent.have_pinned_bnd_coords) {
    ent.have_pinned_bnd_coords = true;
    ent.pinned_bnd_coords = std::move(batch_bnd_coords);
  }
  if (batch_verified_bn && !ent.have_verified_boundnest) {
    ent.have_verified_boundnest = true;
    ent.verified_boundnest_coords = std::move(batch_verified_bn_coords);
  }
  ++ent.runs;

  std::string hrs = "[";
  for (size_t h = 0; h < H; ++h) {
    if (h > 0) hrs += ",";
    const HourResult& hr = results[h];
    hrs += "{\"hour\":" + std::to_string(h);
    if (!hours[h].label.empty()) hrs += ",\"label\":" + json_quote(hours[h].label);
    // #27/#28: per-hour dynamic KGRPNT report; solver_removed_rc = 0-based [row, col] = [iy-1, ix-1] of the cells the
    // hour's wet_mask marks valid but SWAN 41.51 CGBOUN removed, ascending (row, col). Empty without wet_mask.
    {
      const int32_t mid = hours[h].mask_id;
      std::vector<std::pair<int32_t, int32_t>> rc;
      if (mid >= 0) {
        const std::vector<int32_t>& rm = binds[static_cast<size_t>(mid)].removed_ixiy;
        for (size_t k = 0; k + 1 < rm.size(); k += 2) rc.emplace_back(rm[k + 1] - 1, rm[k] - 1);
        std::sort(rc.begin(), rc.end());
      }
      std::string rcs = "[";
      for (size_t k = 0; k < rc.size(); ++k)
        rcs += (k ? ",[" : "[") + std::to_string(rc[k].first) + "," + std::to_string(rc[k].second) + "]";
      rcs += "]";
      hrs += ",\"wet_mask_crc32\":" + (mid >= 0 ? "\"" + hex32(hours[h].mask_crc) + "\"" : std::string("null")) +
             ",\"active_nodes\":" + std::to_string(mid >= 0 ? binds[static_cast<size_t>(mid)].active_nodes : base_active) +
             ",\"g1\":{\"terminal\":false,\"boundary_ignored\":false,\"solver_removed_rc\":" + rcs + "}";
    }
    hrs += ",\"wlev\":" + num9(hours[h].wlev) + ",\"tile_id\":" + std::to_string(hr.tile_id) +
           ",\"stream_id\":" + std::to_string(hr.stream_id) + ",\"iterations\":" + std::to_string(hr.iterations) +
           ",\"accur\":" + num(hr.accur) + ",\"bnd_written\":" + std::to_string(hr.bnd_written) +
           ",\"bnd_masked_skipped\":" + std::to_string(hr.bnd_masked_skipped);
    if (!hours[h].output.empty()) {
      hrs += ",\"mat_crc32\":\"" + hex32(hr.mat_crc32) + "\",\"mat_bytes\":" + std::to_string(hr.mat.size()) +
             ",\"output\":" + json_quote(hours[h].output);
    } else {
      hrs += ",\"mat_crc32\":null,\"mat_bytes\":0,\"output\":null";
    }
    if (!hours[h].specout_out.empty()) {
      hrs += ",\"specout_crc32\":\"" + hex32(hr.specout_crc32) + "\",\"specout_bytes\":" +
             std::to_string(hr.specout_ascii.size()) + ",\"specout_points\":" + std::to_string(hr.specout_points) +
             ",\"specout_out\":" + json_quote(hours[h].specout_out);
    }
    hrs += "}";
  }
  hrs += "]";

  *o = ",\"name\":" + json_quote(name) + (job.empty() ? std::string() : ",\"job\":" + json_quote(job)) +
       ",\"hours_count\":" + std::to_string(H) + ",\"runs\":" + std::to_string(ent.runs) +
       ",\"wlev_groups\":" + std::to_string(n_wlev_groups) + ",\"tiles_executed\":" + std::to_string(tiles.size()) +
       ",\"streams_used\":" + std::to_string(n_workers) + ",\"grouped\":" + (group_by_wlev ? "true" : "false") +
       ",\"outputs_written\":" + std::to_string(outputs_published) + ",\"wet_masks_distinct\":" + std::to_string(masks.size()) + ",\"roi_atan2_slow\":" + std::to_string(atan2_slow) +
       ",\"roi_atan2_undecided\":" + std::to_string(atan2_undecided) + ",\"hours\":" + hrs +
       ",\"timing_us\":{\"validate_read\":" + num(t_val_read) + ",\"compute_wall\":" + num(t_comp) +
       ",\"write\":" + num(t_write) + ",\"wall\":" + num(us_since(t_wall0)) + "}";
  {
    PhaseUs sum;
    int64_t fast_rb = 0, fast_fb = 0, exact_sw = 0;
    for (const auto& w : ent.workers) {
      fast_rb += w->rb.fast;
      fast_fb += w->rb.fallback;
      exact_sw += w->rb.exact_swpsel;
      for (const auto& ps : w->prep_pool) {
        fast_rb += ps.rb.fast;
        fast_fb += ps.rb.fallback;
        exact_sw += ps.rb.exact_swpsel;
      }
    }
    for (const PhaseUs& p : phase) {
      sum.tables += p.tables;
      sum.rebind += p.rebind;
      sum.forcing += p.forcing;
      sum.stage += p.stage;
      sum.solve += p.solve;
      sum.roi_mat += p.roi_mat;
      sum.specout += p.specout;
      sum.table_builds += p.table_builds;
    }
    uint64_t gu_after = 0, gr_after = 0;
    for (const auto& w : ent.workers) {
      gu_after += w->exec->graph_updates();
      gr_after += w->exec->graph_rebuilds();
    }
    *o += ",\"cuda_sync\":" + json_quote(cuda_sync_) + ",\"heterogeneous_wlev\":" +
          (ent.heterogeneous_wlev ? "true" : "false") + ",\"prep_threads\":" + std::to_string(ent.prep_threads) +
          ",\"table_builds\":" + std::to_string(sum.table_builds) +
          ",\"graph_updates\":" + std::to_string(gu_after - gu_before) +
          ",\"graph_rebuilds\":" + std::to_string(gr_after - gr_before) +
          ",\"validate_read_us\":" + num(t_val_read) +
          ",\"tables_us\":" + num(sum.tables) + ",\"rebind_us\":" + num(sum.rebind) + ",\"forcing_us\":" + num(sum.forcing) +
          ",\"stage_us\":" + num(sum.stage) + ",\"solve_us\":" + num(sum.solve) + ",\"roi_mat_us\":" + num(sum.roi_mat) +
          ",\"specout_us\":" + num(sum.specout) +
          ",\"write_us\":" + num(t_write) + ",\"fast_rebind\":" + (ent.rebind_tpl ? "true" : "false") +
          ",\"fast_rebinds_total\":" + std::to_string(fast_rb) + ",\"fast_rebind_fallbacks_total\":" + std::to_string(fast_fb) +
          ",\"fast_rebind_exact_swpsel_total\":" + std::to_string(exact_sw);
  }
  return "";
}

// #27/#28 zero-GPU bulk mask verification: CGBOUN + ref_only + BGRIDP active/skipped per mask, no solve, no device
// work (works identically on --backend cpu and cuda). Per-mask failures are reported in results[i] (all_ok false).
std::string Server::op_check_stage21_masks(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name", "masks"});
  if (!e.empty()) return e;
  std::string name;
  if (!(e = get_str(r, "name", &name)).empty()) return e;
  auto it = stage21_.find(name);
  if (it == stage21_.end()) return "unknown stage21 basin '" + name + "'";
  const Stage21Entry& ent = *it->second;
  const TInput& t0 = ent.in0.t;
  const JVal* mj = r.get("masks");
  if (!mj || mj->t != JVal::kArr || mj->a.empty() || static_cast<int32_t>(mj->a.size()) > kStage21MaxHours)
    return "'masks' must be a non-empty array of 1.." + std::to_string(kStage21MaxHours) + " objects";
  const int32_t ngrid = t0.mxc * t0.myc;
  std::vector<std::vector<uint8_t>> distinct;
  std::vector<Stage21WetMaskBind> binds;
  std::vector<std::string> bind_err;
  std::multimap<uint32_t, int32_t> by_crc;
  bool all_ok = true;
  std::string res = "[";
  for (size_t i = 0; i < mj->a.size(); ++i) {
    const JVal& m = mj->a[i];
    std::string label, err, crc_hex;
    const Stage21WetMaskBind* b = nullptr;
    if (m.t != JVal::kObj) {
      err = "must be an object";
    } else if (!(err = sub_keys_ok(m, {"label", "wet_mask"})).empty()) {
    } else if (!(err = get_str(m, "label", &label, false)).empty()) {
    } else {
      std::vector<uint8_t> raw;
      if (!(err = read_payload(m.get("wet_mask"), static_cast<int64_t>(ngrid), &raw)).empty()) {
        err = "wet_mask: " + err;
      } else {
        for (int32_t k = 0; k < ngrid && err.empty(); ++k)
          if (raw[static_cast<size_t>(k)] > 1)
            err = "wet_mask: byte " + std::to_string(raw[static_cast<size_t>(k)]) + " > 1 at (ix,iy)=(" +
                  std::to_string(k % t0.mxc + 1) + "," + std::to_string(k / t0.mxc + 1) + ")";
        if (err.empty()) {
          const uint32_t c = crc32_update(0, raw.data(), raw.size());
          crc_hex = hex32(c);
          int32_t id = -1;
          for (auto rg = by_crc.equal_range(c); rg.first != rg.second; ++rg.first)
            if (distinct[static_cast<size_t>(rg.first->second)] == raw) {
              id = rg.first->second;
              break;
            }
          if (id < 0) {
            Stage21WetMaskBind nb;
            std::string be = stage21_bind_wet_mask(t0.mxc, t0.myc, t0.mcgrd, t0.oned, t0.kgrpnt, t0.bgridp,
                                                   ent.meta.nbgrpt, raw.data(), &nb);
            if (be.empty() && !ent.has_bottom && !ent.cgrid_node_exact)
              be = "requires load_stage21 'bottom' + 'bottom_inpgrid' on this grid (CGRID nodes are not exact input-grid "
                   "nodes: masked-hour BOTLEV = SVALQI of the masked bottom)";
            if (be.empty() && ent.has_bottom) {
              std::vector<float> bl(ent.botlev), scr;
              be = stage21_botlev_svalqi(ent.inbottom, raw.data(), t0.mxc, t0.myc, t0.mcgrd, nb.kgrpnt_h.data(),
                                         t0.xcgrid, t0.ycgrid, bl.data(), &scr);
            }
            id = static_cast<int32_t>(distinct.size());
            distinct.push_back(std::move(raw));
            binds.push_back(std::move(nb));
            bind_err.push_back(be);
            by_crc.emplace(c, id);
          }
          b = &binds[static_cast<size_t>(id)];
          err = bind_err[static_cast<size_t>(id)];
        }
      }
    }
    const bool ok = err.empty();
    all_ok = all_ok && ok;
    std::vector<std::pair<int32_t, int32_t>> rc;
    if (b)
      for (size_t k = 0; k + 1 < b->removed_ixiy.size(); k += 2) rc.emplace_back(b->removed_ixiy[k + 1] - 1, b->removed_ixiy[k] - 1);
    std::sort(rc.begin(), rc.end());
    std::string rcs = "[";
    for (size_t k = 0; k < rc.size(); ++k)
      rcs += (k ? ",[" : "[") + std::to_string(rc[k].first) + "," + std::to_string(rc[k].second) + "]";
    rcs += "]";
    if (i > 0) res += ",";
    res += "{\"index\":" + std::to_string(i) + ",\"label\":" + json_quote(label) + ",\"ok\":" + (ok ? "true" : "false") +
           ",\"error\":" + json_quote(err) + ",\"wet_mask_crc32\":" + (crc_hex.empty() ? "null" : json_quote(crc_hex)) +
           ",\"active_nodes\":" + std::to_string(b ? b->active_nodes : 0) +
           ",\"ref_only_nodes\":" + std::to_string(b ? b->ref_only_nodes : 0) +
           ",\"bnd_active\":" + std::to_string(b ? b->bnd_active : 0) +
           ",\"bnd_masked_skipped\":" + std::to_string(b ? b->bnd_masked_skipped : 0) +
           ",\"solver_removed_rc\":" + rcs + "}";
  }
  res += "]";
  *o = ",\"name\":" + json_quote(name) + ",\"checked\":" + std::to_string(mj->a.size()) +
       ",\"all_ok\":" + (all_ok ? "true" : "false") + ",\"distinct_masks\":" + std::to_string(distinct.size()) +
       ",\"results\":" + res;
  return "";
}

std::string Server::op_unload_stage21(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"name"});
  if (!e.empty()) return e;
  std::string name;
  if (!(e = get_str(r, "name", &name)).empty()) return e;
  auto it = stage21_.find(name);
  if (it == stage21_.end()) return "unknown stage21 basin '" + name + "'";
  const int64_t freed_allocs = it->second->dev_allocs_tracked;
  const int64_t freed = it->second->dev_bytes_tracked;
  stage21_.erase(it);
  n_dev_allocs_ = (n_dev_allocs_ >= freed_allocs) ? (n_dev_allocs_ - freed_allocs) : 0;
  dev_bytes_ = (dev_bytes_ >= freed) ? (dev_bytes_ - freed) : 0;
  *o = ",\"name\":" + json_quote(name) + ",\"freed_device_allocs\":" + std::to_string(freed_allocs) +
       ",\"freed_device_bytes\":" + std::to_string(freed) +
       ",\"remaining_stage21_basins\":" + std::to_string(stage21_.size());
  return "";
}

std::string Server::op_stats(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {});
  if (!e.empty()) return e;
  *o = ",\"jobs\":" + std::to_string(jobs_) + ",\"errors\":" + std::to_string(errors_) + ",\"device_allocs\":" +
       std::to_string(n_dev_allocs_) + ",\"device_bytes\":" + std::to_string(dev_bytes_) + ",\"tokens_issued\":" +
       std::to_string(tokens_issued_) + ",\"tokens_consumed\":" + std::to_string(tokens_consumed_) + ",\"stale_tokens\":" +
       std::to_string(stale_tokens_) + ",\"fallbacks\":" + std::to_string(fallbacks_) + ",\"parents\":" +
       std::to_string(parents_.size()) + ",\"plans\":" + std::to_string(plans_.size()) + ",\"ingests\":" +
       std::to_string(ingests_.size()) + ",\"stage21_basins\":" + std::to_string(stage21_.size());
  return "";
}

#if defined(SWG_NEST_FAULT) && SWG_NEST_FAULT != 0
std::string Server::op_fault_arm(const JVal& r, std::string* o) {
  std::string e = keys_ok(r, {"n"});
  if (!e.empty()) return e;
  int64_t n = 0;
  if (!(e = get_int(r, "n", &n, 0, 1000000)).empty()) return e;
  int64_t pending = 0;
  if (!(e = dev_fault_arm(n, &pending)).empty()) return e;
  *o = ",\"pending\":" + std::to_string(pending);
  return "";
}
#endif

int serve_loop(Server* s, std::FILE* in, std::FILE* out) {
  constexpr size_t kMaxLine = 8 << 20;
  std::string line;
  int c;
  bool overflow = false;
  while (!s->shutting_down()) {
    line.clear();
    overflow = false;
    while ((c = std::fgetc(in)) != EOF && c != '\n') {
      if (line.size() < kMaxLine) line += static_cast<char>(c);
      else overflow = true;
    }
    if (c == EOF && line.empty()) break;
    std::string resp;
    if (overflow) resp = "{\"id\":null,\"ok\":false,\"error\":\"request line longer than 8 MiB\"}";
    else if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    else resp = s->handle(line);
    std::fputs(resp.c_str(), out);
    std::fputc('\n', out);
    std::fflush(out);
    if (c == EOF) break;
  }
  return 0;
}

}  // namespace nest
}  // namespace swg
