// Standalone real-DSO timing harness for lane m1a-speed (Class A #8 closure):
// Links ZERO swgcore objects — loads ONE libswg_host*.so via dlopen(), drives the real hosted C-ABI
// (swg_spec_* -> swg_create -> swg_advance(SWG_UNTIL_SOLVE) -> swg_sync(SWG_TO_HOST) -> swg_destroy),
// and measures full real-DSO end-to-end wall time including PIC/ABI boundary, host staging, and
// state readback. Always run in a separate process per DSO so check_single_dso_in_process() holds.
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "abi/swg.h"
#include "capsule/capsule.h"
#include "capsule/crc32.h"

namespace {

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

double median_of(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct SwgApi {
  void* lib = nullptr;
  int32_t (*spec_new)(swg_spec**) = nullptr;
  int32_t (*spec_free)(swg_spec*) = nullptr;
  int32_t (*spec_put_i32)(swg_spec*, const char*, int32_t, int32_t) = nullptr;
  int32_t (*spec_put_logical)(swg_spec*, const char*, int32_t, int32_t) = nullptr;
  int32_t (*spec_put_f32)(swg_spec*, const char*, int32_t, const char*, float) = nullptr;
  int32_t (*spec_put_f64)(swg_spec*, const char*, int32_t, const char*, double) = nullptr;
  int32_t (*spec_put_text)(swg_spec*, const char*, int32_t, const char*) = nullptr;
  int32_t (*spec_put_array)(swg_spec*, const char*, int32_t, int32_t, int32_t, const int64_t*, const int64_t*, const char*, int32_t, int64_t, void*) = nullptr;
  int32_t (*create)(const swg_spec*, swg_handle**) = nullptr;
  int32_t (*advance)(swg_handle*, int32_t, int32_t*) = nullptr;
  int32_t (*sync)(swg_handle*, const swg_spec*, const char*, int32_t, int64_t*) = nullptr;
  int32_t (*destroy)(swg_handle*) = nullptr;
  int32_t (*solve_iterations)(const swg_handle*) = nullptr;
  int32_t (*reason)(const swg_handle*, char*, int32_t) = nullptr;
  const char* (*last_error)(void) = nullptr;

  ~SwgApi() {
    if (lib) dlclose(lib);
  }

  template <class Fn>
  bool load_sym(const char* name, Fn* out) {
    void* sym = dlsym(lib, name);
    if (!sym) {
      std::fprintf(stderr, "bench_dso: missing symbol %s: %s\n", name, dlerror());
      return false;
    }
    *out = reinterpret_cast<Fn>(sym);
    return true;
  }

  bool open(const std::string& path) {
    lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
      std::fprintf(stderr, "bench_dso: dlopen(%s): %s\n", path.c_str(), dlerror());
      return false;
    }
    return load_sym("swg_spec_new", &spec_new) && load_sym("swg_spec_free", &spec_free) &&
           load_sym("swg_spec_put_i32", &spec_put_i32) && load_sym("swg_spec_put_logical", &spec_put_logical) &&
           load_sym("swg_spec_put_f32", &spec_put_f32) && load_sym("swg_spec_put_f64", &spec_put_f64) &&
           load_sym("swg_spec_put_text", &spec_put_text) && load_sym("swg_spec_put_array", &spec_put_array) &&
           load_sym("swg_create", &create) && load_sym("swg_advance", &advance) && load_sym("swg_sync", &sync) &&
           load_sym("swg_destroy", &destroy) && load_sym("swg_solve_iterations", &solve_iterations) &&
           load_sym("swg_reason", &reason) && load_sym("swg_last_error", &last_error);
  }
};

struct SpecBuf {
  const SwgApi* api = nullptr;
  swg_spec* spec = nullptr;
  std::vector<std::string> names;
  std::vector<std::unique_ptr<std::vector<uint8_t>>> bufs;

  ~SpecBuf() {
    if (spec && api) api->spec_free(spec);
  }

  std::vector<uint8_t>* buf(const std::string& n) {
    for (size_t i = 0; i < names.size(); ++i)
      if (names[i] == n) return bufs[i].get();
    return nullptr;
  }

  bool load(const SwgApi& a, const swg::Capsule& cap) {
    api = &a;
    if (spec) api->spec_free(spec);
    spec = nullptr;
    names.clear();
    bufs.clear();
    if (api->spec_new(&spec) != SWG_OK) return false;
    for (const swg::Entry& e : cap.entries()) {
      const swg::EntryMeta& m = e.meta;
      if (m.klass == SWG_META) continue;
      int32_t rc = SWG_OK;
      if (m.rank == 0 && m.dtype == SWG_I32) {
        int32_t v = 0;
        std::memcpy(&v, e.data, 4);
        rc = api->spec_put_i32(spec, m.name.c_str(), m.klass, v);
      } else if (m.rank == 0 && m.dtype == SWG_LOGICAL) {
        int32_t v = 0;
        std::memcpy(&v, e.data, 4);
        rc = api->spec_put_logical(spec, m.name.c_str(), m.klass, v);
      } else if (m.rank == 0 && m.dtype == SWG_F32) {
        float v = 0.0f;
        std::memcpy(&v, e.data, 4);
        rc = api->spec_put_f32(spec, m.name.c_str(), m.klass, m.unit.c_str(), v);
      } else if (m.rank == 0 && m.dtype == SWG_F64) {
        double v = 0.0;
        std::memcpy(&v, e.data, 8);
        rc = api->spec_put_f64(spec, m.name.c_str(), m.klass, m.unit.c_str(), v);
      } else if (m.dtype == SWG_CHAR) {
        rc = api->spec_put_text(spec, m.name.c_str(), m.klass, std::string(reinterpret_cast<const char*>(e.data), e.bytes).c_str());
      } else {
        names.push_back(m.name);
        bufs.emplace_back(new std::vector<uint8_t>(e.bytes));
        if (e.bytes) std::memcpy(bufs.back()->data(), e.data, e.bytes);
        int64_t shape[SWG_MAX_RANK], lb[SWG_MAX_RANK];
        for (int i = 0; i < SWG_MAX_RANK; ++i) {
          shape[i] = m.shape[i];
          lb[i] = m.lbound[i];
        }
        rc = api->spec_put_array(spec, m.name.c_str(), m.klass, m.dtype, m.rank, shape, lb, m.unit.c_str(),
                                 m.has_sentinel ? 1 : 0, m.sentinel, bufs.back()->data());
      }
      if (rc != SWG_OK) return false;
    }
    return true;
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::string dso_path, cap_path;
  std::string executor = "levels";
  std::string mapping = "hybrid";
  std::string layout = "freq";
  std::string profile_tag = "unknown";
  int warmup = 1;
  int runs = 3;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--dso") dso_path = next();
    else if (a == "--capsule") cap_path = next();
    else if (a == "--executor") executor = next();
    else if (a == "--mapping") mapping = next();
    else if (a == "--layout") layout = next();
    else if (a == "--profile") profile_tag = next();
    else if (a == "--warmup") warmup = std::atoi(next().c_str());
    else if (a == "--runs") runs = std::atoi(next().c_str());
    else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      return 2;
    }
  }
  if (dso_path.empty() || cap_path.empty() || runs < 1) {
    std::fprintf(stderr, "usage: bench_dso --dso <libswg_host.so> --capsule <cap.swgc> [--executor levels] [--mapping hybrid] [--layout freq] [--runs 3]\n");
    return 2;
  }

  setenv("SWG_BACKEND", "cuda", 1);
  setenv("SWG_ADMIT", "implemented", 1);
  setenv("SWG_FALLBACK", "none", 1);
  setenv("SWG_RUN_RECORD", "none", 1);

  swg::Capsule cap;
  std::string err;
  if (!cap.load(cap_path, &err)) {
    std::fprintf(stderr, "bench_dso: capsule load: %s\n", err.c_str());
    return 1;
  }

  SwgApi api;
  if (!api.open(dso_path)) return 1;

  std::vector<double> create_ms, adv_ms, sync_ms, full_ms;
  int32_t solve_iters = 0;
  uint32_t state_crc = 0u;

  for (int r = 0; r < warmup + runs; ++r) {
    SpecBuf sb;
    if (!sb.load(api, cap)) {
      std::fprintf(stderr, "bench_dso: spec load failed\n");
      return 1;
    }
    const double t0 = now_ms();
    swg_handle* h = nullptr;
    const int32_t crc = api.create(sb.spec, &h);
    const double t1 = now_ms();
    if (crc != SWG_OK || !h) {
      std::fprintf(stderr, "bench_dso: swg_create failed (%d): %s\n", crc, api.last_error());
      return 1;
    }
    int32_t backend = SWG_BACKEND_FORTRAN;
    const int32_t arc = api.advance(h, SWG_UNTIL_SOLVE, &backend);
    const double t2 = now_ms();
    if (arc != SWG_OK || backend != SWG_BACKEND_CUDA) {
      char rbuf[512] = {};
      api.reason(h, rbuf, sizeof rbuf);
      std::fprintf(stderr, "bench_dso: swg_advance failed (rc=%d backend=%d): %s\n", arc, backend, rbuf);
      api.destroy(h);
      return 1;
    }
    int64_t epoch = 0;
    const int32_t src = api.sync(h, sb.spec, "*", SWG_TO_HOST, &epoch);
    const double t3 = now_ms();
    if (src != SWG_OK) {
      char rbuf[512] = {};
      api.reason(h, rbuf, sizeof rbuf);
      std::fprintf(stderr, "bench_dso: swg_sync failed (rc=%d): %s\n", src, rbuf);
      api.destroy(h);
      return 1;
    }
    solve_iters = api.solve_iterations(h);
    api.destroy(h);
    const double t4 = now_ms();

    uint32_t h_crc = 0u;
    if (auto* b = sb.buf("AC2")) h_crc = swg::crc32_update(h_crc, b->data(), b->size());
    if (auto* b = sb.buf("COMPDA")) h_crc = swg::crc32_update(h_crc, b->data(), b->size());
    state_crc = h_crc;

    if (r >= warmup) {
      create_ms.push_back(t1 - t0);
      adv_ms.push_back(t2 - t1);
      sync_ms.push_back(t3 - t2);
      full_ms.push_back(t4 - t0);
    }
  }

  std::printf("{\"binary_kind\":\"real_dso\",\"dso\":\"%s\",\"profile\":\"%s\",\"executor\":\"%s\",\"mapping\":\"%s\",\"layout\":\"%s\","
              "\"runs\":%d,\"solve_iters\":%d,\"create_ms\":%.4f,\"advance_ms\":%.4f,\"sync_ms\":%.4f,\"full_dso_ms\":%.4f,\"state_crc\":%u}\n",
              dso_path.c_str(), profile_tag.c_str(), executor.c_str(), mapping.c_str(), layout.c_str(), runs, solve_iters,
              median_of(create_ms), median_of(adv_ms), median_of(sync_ms), median_of(full_ms), state_crc);
  return 0;
}
