// One-DSO-per-process enforcement test (ADR-0006 §4, K8).
// Usage: test_tmpl_dso <build-dir> <mode>
//   modes:
//     strict          - dlopen(libswg_host.so, RTLD_LOCAL) alone -> OK
//     prod            - dlopen(libswg_host_prod.so, RTLD_LOCAL) alone -> OK
//     both-direct     - dlopen both with RTLD_LOCAL -> BOTH fail closed with SWG_ERR_STATE
//     both-after-spec - dlopen strict, swg_spec_new OK, then dlopen prod -> swg_create fails closed
//     both-transitive - dlopen libtest_dep_strict.so + libtest_dep_prod.so -> BOTH fail closed
#include <dlfcn.h>

#include <cstdio>
#include <cstring>
#include <string>

#include "abi/swg.h"

namespace {

using FnSpecNew = int32_t (*)(swg_spec**);
using FnSpecFree = int32_t (*)(swg_spec*);
using FnCreate = int32_t (*)(const swg_spec*, swg_handle**);
using FnLastErr = const char* (*)();
using FnDepProbe = int32_t (*)(char*, int32_t);

struct DsoApi {
  void* h = nullptr;
  FnSpecNew spec_new = nullptr;
  FnSpecFree spec_free = nullptr;
  FnCreate create = nullptr;
  FnLastErr last_error = nullptr;
};

bool load_dso(const std::string& path, DsoApi* out) {
  out->h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!out->h) {
    std::fprintf(stderr, "dlopen(%s) failed: %s\n", path.c_str(), dlerror());
    return false;
  }
  out->spec_new = reinterpret_cast<FnSpecNew>(dlsym(out->h, "swg_spec_new"));
  out->spec_free = reinterpret_cast<FnSpecFree>(dlsym(out->h, "swg_spec_free"));
  out->create = reinterpret_cast<FnCreate>(dlsym(out->h, "swg_create"));
  out->last_error = reinterpret_cast<FnLastErr>(dlsym(out->h, "swg_last_error"));
  if (!out->spec_new || !out->spec_free || !out->create || !out->last_error) {
    std::fprintf(stderr, "dlsym missing in %s\n", path.c_str());
    return false;
  }
  return true;
}

bool has_violation(const char* s) { return s && std::strstr(s, "one-DSO-per-process") != nullptr; }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: test_tmpl_dso <lib-dir> <strict|prod|both-direct|both-after-spec|both-transitive> [dep-dir]\n");
    return 2;
  }
  const std::string libdir = argv[1];
  const std::string mode = argv[2];
  const std::string depdir = (argc >= 4) ? argv[3] : (libdir + "/tests/tmpl");
  const std::string p_strict = libdir + "/libswg_host.so";
  const std::string p_prod = libdir + "/libswg_host_prod.so";

  if (mode == "strict" || mode == "prod") {
    DsoApi api;
    if (!load_dso(mode == "strict" ? p_strict : p_prod, &api)) return 1;
    swg_spec* s = nullptr;
    const int32_t rc = api.spec_new(&s);
    if (rc != SWG_OK || !s) {
      std::fprintf(stderr, "FAIL %s: expected SWG_OK, got %d (%s)\n", mode.c_str(), rc, api.last_error());
      return 1;
    }
    api.spec_free(s);
    std::printf("DSO %s OK\n", mode.c_str());
    return 0;
  }

  if (mode == "both-direct") {
    DsoApi a, b;
    if (!load_dso(p_strict, &a) || !load_dso(p_prod, &b)) return 1;
    swg_spec *sa = nullptr, *sb = nullptr;
    const int32_t rca = a.spec_new(&sa);
    const std::string ea = a.last_error();
    const int32_t rcb = b.spec_new(&sb);
    const std::string eb = b.last_error();
    if (rca != SWG_ERR_STATE || !has_violation(ea.c_str()) || rcb != SWG_ERR_STATE || !has_violation(eb.c_str())) {
      std::fprintf(stderr, "FAIL both-direct: rca=%d (%s) rcb=%d (%s)\n", rca, ea.c_str(), rcb, eb.c_str());
      return 1;
    }
    std::printf("DSO both-direct REFUSED OK (%s)\n", ea.c_str());
    return 0;
  }

  if (mode == "both-after-spec") {
    DsoApi a, b;
    if (!load_dso(p_strict, &a)) return 1;
    swg_spec* sa = nullptr;
    if (a.spec_new(&sa) != SWG_OK || !sa) {
      std::fprintf(stderr, "FAIL both-after-spec: initial strict spec_new failed\n");
      return 1;
    }
    if (!load_dso(p_prod, &b)) return 1;
    swg_handle* ha = nullptr;
    const int32_t rc = a.create(sa, &ha);
    const std::string ea = a.last_error();
    a.spec_free(sa);
    if (rc != SWG_ERR_STATE || ha != nullptr || !has_violation(ea.c_str())) {
      std::fprintf(stderr, "FAIL both-after-spec: expected SWG_ERR_STATE, got rc=%d (%s)\n", rc, ea.c_str());
      return 1;
    }
    std::printf("DSO both-after-spec REFUSED OK (%s)\n", ea.c_str());
    return 0;
  }

  if (mode == "both-transitive") {
    const std::string da = depdir + "/libtest_dep_strict.so";
    const std::string db = depdir + "/libtest_dep_prod.so";
    void* ha = dlopen(da.c_str(), RTLD_NOW | RTLD_LOCAL);
    void* hb = dlopen(db.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!ha || !hb) {
      std::fprintf(stderr, "dlopen transitive failed: %s\n", dlerror());
      return 1;
    }
    auto pa = reinterpret_cast<FnDepProbe>(dlsym(ha, "swg_dep_probe_spec"));
    auto pb = reinterpret_cast<FnDepProbe>(dlsym(hb, "swg_dep_probe_spec"));
    if (!pa || !pb) {
      std::fprintf(stderr, "dlsym swg_dep_probe_spec failed\n");
      return 1;
    }
    char ea[512] = {}, eb[512] = {};
    const int32_t rca = pa(ea, static_cast<int32_t>(sizeof ea));
    const int32_t rcb = pb(eb, static_cast<int32_t>(sizeof eb));
    if (rca != SWG_ERR_STATE || !has_violation(ea) || rcb != SWG_ERR_STATE || !has_violation(eb)) {
      std::fprintf(stderr, "FAIL both-transitive: rca=%d (%s) rcb=%d (%s)\n", rca, ea, rcb, eb);
      return 1;
    }
    std::printf("DSO both-transitive REFUSED OK (%s)\n", ea);
    return 0;
  }

  std::fprintf(stderr, "unknown mode '%s'\n", mode.c_str());
  return 2;
}
