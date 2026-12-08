// Probe kernel on the real schedule, cpu backends: serial rank == shuffled legal level order
// (bytes), batch invariance, counters, zero late arena requests; the same-level mutant changes bytes.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

#include "abi/swg.h"
#include "backend/probe_run.h"
#include "capsule/capsule.h"
#include "check.h"
#include "synth.h"

namespace {

bool make_capsule(synth::Case& c, const std::string& prefix, swg::Capsule* cap) {
  setenv("SWG_CAPSULE", prefix.c_str(), 1);
  setenv("SWG_CAPSULE_MAX", "1000000", 1);
  setenv("SWG_RUN_RECORD", "none", 1);
  swg_handle* h = nullptr;
  if (c.build() != SWG_OK || swg_create(c.spec, &h) != SWG_OK) return false;
  char reason[8];
  (void)reason;
  // the capsule name carries the process-wide dispatch number; find it through the record-free API
  swg_destroy(h);
  unsetenv("SWG_CAPSULE");
  std::string err;
  for (int n = 1; n < 100; ++n) {
    char path[512];
    std::snprintf(path, sizeof path, "%s.%04d.swgc", prefix.c_str(), n);
    if (access(path, R_OK) == 0) {
      const bool ok = cap->load(path, &err);
      std::remove(path);
      return ok;
    }
  }
  return false;
}

swg::ProbeResult run(const swg::Capsule& cap, const char* backend, int batch, int offset, uint32_t seed, bool mutant, bool* ok) {
  swg::ProbeOptions o;
  o.backend = backend;
  o.ncase = batch;
  o.case_offset = offset;
  o.iterations = 2;
  o.shuffle_seed = seed;
  o.mutant = mutant;
  swg::ProbeResult r;
  std::string err;
  *ok = swg::run_probe(cap, o, &r, &err);
  if (!*ok) std::printf("  run_probe(%s): %s\n", backend, err.c_str());
  return r;
}

}  // namespace

int main() {
  char tmpl[] = "/tmp/swg_test_probe.XXXXXX";
  const char* dir = mkdtemp(tmpl);
  CHECK(dir != nullptr);
  if (!dir) return 1;
  const std::string prefix = std::string(dir) + "/c";
  const struct { int mxc, myc; bool rep, oned; double excl, dry; } grids[] = {
      {14, 11, false, false, 0.25, 0.15}, {10, 7, true, false, 0.1, 0.1}, {20, 1, false, true, 0.0, 0.1}, {5, 4, true, false, 0.0, 0.0}};
  uint32_t seed = 40;
  for (const auto& g : grids) {
    synth::Case c(g.mxc, g.myc, 6, 4, g.rep, g.oned, g.excl, g.dry, seed++);
    swg::Capsule cap;
    CHECK(make_capsule(c, prefix, &cap));
    bool ok = false;
    const swg::ProbeResult ser = run(cap, "cpu-serial", 1, 0, 1, false, &ok);
    CHECK(ok);
    if (!ok) continue;
    for (int s = 0; s < 4; ++s) CHECK(ser.sweep[s].proven && ser.sweep[s].conflicts > 0);
    CHECK(ser.backend.arena_allocations == 1 && ser.backend.arena_late_requests == 0);
    CHECK(ser.backend.arena_bytes <= ser.budget_bytes);
    uint64_t tasks = 0;
    for (int s = 0; s < 4; ++s) tasks += static_cast<uint64_t>(ser.sweep[s].ntasks);
    CHECK(ser.counters[swg::kCntTasks] == 2 * tasks);  // 2 iterations, every task exactly once per sweep
    CHECK(ser.counters[swg::kCntDryZeroed] + ser.counters[swg::kCntSkippedBoundary] <= ser.counters[swg::kCntTasks]);
    // the state really changed and stayed finite
    bool finite = true;
    for (float v : ser.state) finite = finite && (v - v == 0.0f);
    CHECK(finite);
    // serial rank == shuffled legal level order, for several permutations (bytes)
    for (uint32_t sd = 1; sd <= 5; ++sd) {
      const swg::ProbeResult sh = run(cap, "cpu-shuffled", 1, 0, sd, false, &ok);
      CHECK(ok && sh.state_crc == ser.state_crc && sh.state == ser.state);
      CHECK(ok && sh.counters[swg::kCntRescaled] == ser.counters[swg::kCntRescaled]);
    }
    // batch invariance: case b of a batch equals the single case with offset b
    const swg::ProbeResult b3 = run(cap, "cpu-shuffled", 3, 0, 9, false, &ok);
    CHECK(ok && b3.case_crc.size() == 3 && b3.case_crc[0] == ser.state_crc);
    for (int b = 1; b < 3 && ok; ++b) {
      bool ok1 = false;
      const swg::ProbeResult single = run(cap, "cpu-serial", 1, b, 1, false, &ok1);
      CHECK(ok1 && single.state_crc == b3.case_crc[static_cast<size_t>(b)]);
      CHECK(ok1 && single.state_crc != ser.state_crc);  // the cases really differ
    }
    // MUTANT: a probe that reads a same-level neighbour is rejected by the checker, and running it
    // anyway changes bytes under the shuffled-level backend (2-D grids with interior points only)
    bool okm = false;
    const swg::ProbeResult ms = run(cap, "cpu-serial", 1, 0, 1, true, &okm);
    if (!g.oned && g.mxc > 6) {
      CHECK(okm && !(ms.sweep[0].proven && ms.sweep[1].proven && ms.sweep[2].proven && ms.sweep[3].proven));
      bool differs = false;
      for (uint32_t sd = 1; sd <= 5 && !differs; ++sd) {
        bool ok2 = false;
        const swg::ProbeResult mm = run(cap, "cpu-shuffled", 1, 0, sd, true, &ok2);
        differs = ok2 && mm.state_crc != ms.state_crc;
      }
      CHECK(differs);
    }
  }
  // an unstructured capsule has no structured visitation: the probe refuses it
  {
    synth::Case c(6, 5, 2, 2, false, false, 0.0, 0.0, 77);
    setenv("SWG_CAPSULE", prefix.c_str(), 1);
    swg_handle* h = nullptr;
    CHECK(c.build(5) == SWG_OK && swg_create(c.spec, &h) == SWG_OK);
    swg_destroy(h);
    unsetenv("SWG_CAPSULE");
    swg::Capsule cap;
    std::string err;
    bool found = false;
    for (int n = 1; n < 100 && !found; ++n) {
      char path[512];
      std::snprintf(path, sizeof path, "%s.%04d.swgc", prefix.c_str(), n);
      if (access(path, R_OK) == 0) {
        found = cap.load(path, &err);
        std::remove(path);
      }
    }
    CHECK(found);
    swg::ProbeOptions o;
    swg::ProbeResult r;
    CHECK(!swg::run_probe(cap, o, &r, &err) && err.find("unstructured") != std::string::npos);
  }
  rmdir(dir);
  return t::finish("test_probe");
}
