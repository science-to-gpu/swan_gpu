// C ABI tests: spec rules, gate verdict (cpu-only in M0, fail closed with fallback=none),
// snapshot → simulated progress → restore (bit exact), sync, capsule emission, run record.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

#include "abi/swg.h"
#include "capsule/capsule.h"
#include "check.h"
#include "core/case_data.h"
#include "synth.h"

namespace {

std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

int main() {
  char tmpl[] = "/tmp/swg_test_abi.XXXXXX";
  const char* dir = mkdtemp(tmpl);
  CHECK(dir != nullptr);
  if (!dir) return 1;
  const std::string d(dir), record = d + "/run.jsonl", caps = d + "/caps";
  setenv("SWG_RUN_RECORD", record.c_str(), 1);
  unsetenv("SWG_FALLBACK");
  unsetenv("SWG_TEST_SEAM");
  unsetenv("SWG_CAPSULE");
  setenv("SWG_STATE_CRC", "1", 1);
  CHECK(swg_abi_version() == SWG_ABI_VERSION);

  // --- spec rules
  {
    swg_spec* s = nullptr;
    CHECK(swg_spec_new(&s) == SWG_OK);
    CHECK(swg_spec_put_i32(s, "MXC", SWG_CASE, 3) == SWG_OK);
    CHECK(swg_spec_put_i32(s, "MXC", SWG_CASE, 4) == SWG_ERR_ARG);            // duplicate
    CHECK(swg_spec_put_logical(s, "ONED", SWG_CASE, 2) == SWG_ERR_ARG);       // non-canonical logical
    CHECK(swg_spec_put_i32(s, "bad name", SWG_CASE, 1) == SWG_ERR_ARG);
    const int64_t shape[2] = {INT64_MAX, 16}, lb[2] = {1, 1};
    float x = 0;
    CHECK(swg_spec_put_array(s, "BIG", SWG_STATE, SWG_F32, 2, shape, lb, "", 0, 0, &x) == SWG_ERR_ARG);  // checked product
    const int64_t shape1[1] = {4};
    CHECK(swg_spec_put_array(s, "NULLP", SWG_STATE, SWG_F32, 1, shape1, lb, "", 0, 0, nullptr) == SWG_ERR_ARG);
    CHECK(std::strlen(swg_last_error()) > 0);
    CHECK(swg_spec_free(s) == SWG_OK);
    CHECK(swg_spec_free(s) == SWG_ERR_ARG);                                    // not live any more
    swg_handle* h = nullptr;
    CHECK(swg_create(s, &h) == SWG_ERR_ARG && h == nullptr);                   // freed spec is refused
  }

  // --- default path: gate refuses the device (M0), host runs the Fortran solver, then syncs back
  {
    synth::Case c(9, 7, 4, 3, false, false, 0.2, 0.2, 11);
    CHECK(c.build() == SWG_OK);
    setenv("SWG_CAPSULE", caps.c_str(), 1);
    swg_handle* h = nullptr;
    CHECK(swg_create(c.spec, &h) == SWG_OK && h != nullptr);
    unsetenv("SWG_CAPSULE");
    CHECK(swg_admitted(h) == 0);
    const std::vector<float> before(c.ac2);
    int32_t backend = -1;
    CHECK(swg_advance(h, SWG_UNTIL_SOLVE, &backend) == SWG_CPU_PATH && backend == SWG_BACKEND_FORTRAN);
    CHECK(c.ac2 == before);                                   // the core did not touch host state
    CHECK(swg_restore(h) == SWG_ERR_STATE);                   // no snapshot was taken
    c.ac2[c.ac2.size() - 1] += 1.0f;                          // "the Fortran solver ran"
    int64_t epoch = 0;
    CHECK(swg_sync(h, c.spec, "*", SWG_TO_HOST, &epoch) == SWG_ERR_STATE);  // core owns nothing on this path
    CHECK(swg_sync(h, c.spec, "AC2,NOPE", SWG_FROM_HOST, &epoch) == SWG_ERR_ARG);
    CHECK(swg_sync(h, c.spec, "MXC", SWG_FROM_HOST, &epoch) == SWG_ERR_ARG);  // not a state column
    CHECK(swg_sync(h, c.spec, "*", SWG_FROM_HOST, &epoch) == SWG_OK && epoch == 1);
    CHECK(swg_sync(h, c.spec, "AC2,COMPDA", SWG_FROM_HOST, &epoch) == SWG_OK && epoch == 2);
    CHECK(swg_destroy(h) == SWG_OK);

    // the capsule written at create holds the dispatch-entry state bit-exactly
    swg::Capsule cap;
    std::string err;
    CHECK(cap.load(caps + ".0001.swgc", &err));
    uint64_t n = 0;
    const float* a = cap.f32_array("AC2", &n);
    CHECK(a && n == before.size() && std::memcmp(a, before.data(), n * 4) == 0);
    const int32_t* kg = cap.i32_array("KGRPNT", &n);
    CHECK(kg && n == c.kgrpnt.size() && std::memcmp(kg, c.kgrpnt.data(), n * 4) == 0);
    swg::CaseData cd;
    CHECK(swg::load_case(cap, &cd, &err));
    CHECK(cd.slot1_zero && cd.grid.mcgrd == c.mcgrd);
    std::string text;
    CHECK(cap.get_text("meta.schema", &text) && text == "swg-capsule/1");
    const std::string rec = slurp(record);
    CHECK(rec.find("\"type\":\"run\"") != std::string::npos);
    CHECK(rec.find("\"backend\":\"fortran\"") != std::string::npos);
    CHECK(rec.find("\"gpu_admitted\":false") != std::string::npos);
    CHECK(rec.find("\"PROPSC\":2") != std::string::npos);     // effective options are echoed
    CHECK(rec.find("\"SLOT1.ZERO\"") == std::string::npos);   // derived, not a host option
    CHECK(rec.find("wind.iwind=4 is gpu-implemented") != std::string::npos);  // Stage-2 row since M-S2G (was cpu-only)
    CHECK(rec.find("\"state_crc_pre\":\"") != std::string::npos && rec.find("\"state_crc_post\":\"") != std::string::npos);
  }

  // --- fallback=none fails closed
  {
    synth::Case c(6, 5, 2, 2, false, false, 0.0, 0.0, 3);
    CHECK(c.build() == SWG_OK);
    setenv("SWG_FALLBACK", "none", 1);
    swg_handle* h = nullptr;
    CHECK(swg_create(c.spec, &h) == SWG_OK);
    int32_t backend = -1;
    CHECK(swg_advance(h, SWG_UNTIL_SOLVE, &backend) == SWG_ERR_NO_FALLBACK);
    char reason[256] = {0};
    CHECK(swg_reason(h, reason, sizeof reason) == SWG_OK && std::strstr(reason, "fallback=none") != nullptr);
    CHECK(swg_destroy(h) == SWG_OK);
    setenv("SWG_FALLBACK", "bogus", 1);
    CHECK(swg_create(c.spec, &h) == SWG_ERR_ARG && h != nullptr);
    CHECK(swg_destroy(h) == SWG_OK);
    unsetenv("SWG_FALLBACK");
  }

  // --- seam: snapshot → simulated device progress → restore is bit exact; the mutant is not
  for (int mutant = 0; mutant < 2; ++mutant) {
    synth::Case c(8, 6, 3, 2, true, false, 0.1, 0.1, 5);
    CHECK(c.build() == SWG_OK);
    setenv("SWG_TEST_SEAM", mutant ? "scribble-norestore" : "scribble", 1);
    swg_handle* h = nullptr;
    CHECK(swg_create(c.spec, &h) == SWG_OK);
    CHECK(swg_admitted(h) == 1);
    const std::vector<float> ac2(c.ac2), compda(c.compda);
    int32_t backend = -1;
    CHECK(swg_advance(h, SWG_UNTIL_SOLVE, &backend) == SWG_ERR_STATE);  // progress needs the snapshot first
    CHECK(swg_snapshot(h) == SWG_OK);
    CHECK(swg_advance(h, SWG_UNTIL_SOLVE, &backend) == SWG_CPU_PATH);
    CHECK(std::memcmp(c.ac2.data(), ac2.data(), ac2.size() * 4) != 0);  // state was really perturbed
    CHECK(swg_restore(h) == SWG_OK);
    const bool same = std::memcmp(c.ac2.data(), ac2.data(), ac2.size() * 4) == 0 &&
                      std::memcmp(c.compda.data(), compda.data(), compda.size() * 4) == 0;
    CHECK(same == (mutant == 0));
    CHECK(swg_destroy(h) == SWG_OK);
    unsetenv("SWG_TEST_SEAM");
  }
  {
    const std::string rec = slurp(record);
    CHECK(rec.find("\"test_hooks\":[\"seam-scribble\"]") != std::string::npos);
    CHECK(rec.find("\"restored\":true") != std::string::npos);
    CHECK(rec.find("\"restore_changed_bytes\":0,") == std::string::npos || rec.find("\"scribbled_bytes\":0") != std::string::npos);
  }

  // --- structural blocker: slot 1 not zero at entry is reported by the gate
  {
    synth::Case c(6, 5, 2, 2, false, false, 0.0, 0.0, 4);
    c.ac2[1] = 1.0f;
    CHECK(c.build() == SWG_OK);
    swg_handle* h = nullptr;
    CHECK(swg_create(c.spec, &h) == SWG_OK);
    char reason[256] = {0};
    CHECK(swg_reason(h, reason, sizeof reason) == SWG_OK && std::strstr(reason, "slot 1") != nullptr);
    CHECK(swg_destroy(h) == SWG_OK);
  }

  // --- host buffers are borrowed only while the spec is live
  {
    synth::Case c(6, 5, 2, 2, false, false, 0.0, 0.0, 6);
    CHECK(c.build() == SWG_OK);
    swg_handle* h = nullptr;
    CHECK(swg_create(c.spec, &h) == SWG_OK);
    CHECK(swg_spec_free(c.spec) == SWG_OK);
    c.spec = nullptr;
    CHECK(swg_snapshot(h) == SWG_ERR_STATE);
    CHECK(swg_destroy(h) == SWG_OK);
  }
  std::remove((caps + ".0001.swgc").c_str());
  std::remove(record.c_str());
  rmdir(dir);
  return t::finish("test_abi");
}
