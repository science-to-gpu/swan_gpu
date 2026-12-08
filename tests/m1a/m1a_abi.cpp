// m1a_abi — the C ABI with more than one handle, and the shapes at both ends (ADR-0002 rows 1, 2, 5).
// Everything goes through src/abi/swg.h exactly as a host would use it; host specs are rebuilt from
// capsules (every array in a private, mutable buffer).
//
//   m1a_abi <capsule step 1> <capsule step 2> [--backend cpu|cuda] [--json file]
//       validation binary (linked with src/abi/hooks_validation.cpp): SWG_ADMIT=implemented admits the rows
//         isolated A / isolated B   sequential solves of two different cases in different buffers
//         interleaved A/B           create(A); create(B) -> SWG_ERR_BUSY; advance(A); sync(A) = A's physics
//         dependent A1 -> A2        the SNEXTI chain hands off on the device ONLY with the explicit predecessor
//                                   token (ABI 3); without it, with a stale or foreign token: upload
//         unrelated B in A's buffers  same addresses, no token -> upload, B's own physics (second-pass critic A)
//         shapes at sync / create   transposed or resized AC2 / COMPDA are refused
//         mapping at sync           a destination with another column mapping / state class is refused and the
//                                   result is kept for a valid retry (second-pass critic E)
//         repeated entropy draw     66 issued tokens with a test entropy source whose draw 66 repeats draw 1:
//                                   no token is ever reissued, the stale token 1 uploads (fifth-pass critic A)
//       References are solves in separate processes (fork before any device use).
//   m1a_abi_release <capsule step 1> --expect-release
//       the SAME production objects without the hooks object: SWG_ADMIT / SWG_M1A_* / SWG_TEST_SEAM change
//       nothing (second-pass critic B: no seam, no scribble, no pretended admission).
// Exit 0 = every check passes, 1 = a check fails, 2 = usage / setup.
#include <sys/random.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "abi/swg.h"
#include "capsule/capsule.h"
#include "capsule/crc32.h"
#include "point/tmodel.h"
#include "point/tsolve.h"

// Test entropy source (fifth-pass critic A). This executable defines getrandom(): the token issuer of the
// statically linked production objects (src/abi/tsession.cpp os_random_u64) draws from here, the production
// code has no seam for it. Disarmed it is the kernel's getrandom. Armed, the n-th 8-byte draw returns n, except
// that draw `repeat_at` returns 1 again — the value of draw 1, a deterministic repeated draw.
namespace {
struct TestEntropy {
  bool armed = false;
  unsigned long long draws = 0, repeat_at = 0;
} g_entropy;
}  // namespace
extern "C" ssize_t getrandom(void* buf, size_t n, unsigned int flags) {
  if (g_entropy.armed && n == sizeof(uint64_t)) {
    ++g_entropy.draws;
    const uint64_t v = g_entropy.draws == g_entropy.repeat_at ? 1ull : g_entropy.draws;
    std::memcpy(buf, &v, sizeof v);
    return static_cast<ssize_t>(sizeof v);
  }
  return static_cast<ssize_t>(syscall(SYS_getrandom, buf, n, flags));
}

namespace {

struct Result {
  std::string name, why;
  bool ok;
};
std::vector<Result> g_res;
void add(const std::string& name, bool ok, const std::string& why) { g_res.push_back({name, why, ok}); }

std::string esc(const std::string& s) {
  std::string q;
  for (char ch : s) {
    if (ch == '"' || ch == '\\') q += '\\';
    q += ch == '\n' ? ' ' : ch;
  }
  return q;
}

// lane m1b-rot-lin0-fix (FINDINGS E38): TSolver::finish() coverage of kTCntIntgrlUnderflow. A stub executor
// reports fixed counters; finish() reads nothing else. Pure transport (default config) must still fail closed
// on the SINTGRL underflow arm; the coastal config (TSolveConfig::cover_intgrl_underflow, set by tsession.cpp
// only when coastal_) covers it, leaves the count untouched, and still fails closed on every other uncovered arm.
class CounterStubExec final : public swg::TExec {
 public:
  unsigned long long cnt[swg::kTNumCounters] = {};
  const char* name() const override { return "counter-stub"; }
  bool create(const swg::TExecSpec&, std::string*) override { return true; }
  bool upload_state(int32_t, const swg::real*, const swg::real*, std::string*) override { return true; }
  bool upload_cols(int32_t, const swg::real*, std::string*) override { return true; }
  bool download_state(int32_t, swg::real*, swg::real*, swg::real*, std::string*) override { return true; }
  bool set_active(const int32_t*, int32_t, std::string*, const int32_t*) override { return true; }
  int32_t active_count() const override { return 0; }
  bool set_case_state(int32_t, const swg::CaseState&, bool, std::string*) override { return true; }
  bool get_case_state(int32_t, swg::CaseState*, std::string*) override { return true; }
  bool reset_counters(std::string*) override { return true; }
  bool zero_cols(uint32_t, std::string*) override { return true; }
  bool sweep(int, const swg::TParams&, const int32_t*, std::string*) override { return true; }
  bool sweep_batch(int, const int32_t*, std::string*) override { return true; }
  bool moments(swg::real*, std::string*) override { return true; }
  bool copy_ac1(std::string*) override { return true; }
  bool scatter(int32_t, const int32_t*, const swg::real*, int32_t, std::string*) override { return true; }
  bool replay_task(const swg::TTask&, const swg::TParams&, swg::real*, const swg::real*, swg::real*, swg::real*,
                   unsigned long long*, std::string*) override { return true; }
  bool case_counters(int32_t, unsigned long long out[swg::kTNumCounters], swg::FirstDiag*, std::string*) override {
    std::memcpy(out, cnt, sizeof cnt);
    return true;
  }
  bool counters(unsigned long long out[swg::kTNumCounters], std::string*) override {
    std::memcpy(out, cnt, sizeof cnt);
    return true;
  }
  swg::TExecReport report() const override { return {}; }
  uint64_t launches() const override { return 0; }
  void destroy() override {}
};

// finish() of a one-point solver on the stub with counter `id` set to `n` (id < 0: no event)
// (`also_underflow` > 0: kTCntIntgrlUnderflow additionally set to that count)
bool finish_with(bool coastal, int32_t id, unsigned long long n, unsigned long long* seen, std::string* err,
                 unsigned long long also_underflow = 0) {
  static const int32_t kgrpnt[1] = {1};
  static const float compda[1] = {1.f};  // JDP2 = column 1: one wet point
  swg::TInput in;
  in.mxc = in.myc = in.mcgrd = 1;
  in.mcmvar = 1;
  in.jdp2 = 1;
  in.itermx = 1;
  in.kgrpnt = kgrpnt;
  in.compda = compda;
  in.pnums.assign(21, 0.f);
  swg::TTables tab;
  CounterStubExec ex;
  if (also_underflow) ex.cnt[swg::kTCntIntgrlUnderflow] = also_underflow;
  if (id >= 0) ex.cnt[id] = n;
  swg::TSolveConfig cfg;
  cfg.cover_intgrl_underflow = coastal;
  swg::TSolver solver(in, tab, &ex, cfg, 1);
  const bool ok = solver.finish(err);
  unsigned long long after[swg::kTNumCounters] = {};
  ex.counters(after, nullptr);
  if (seen) *seen = id >= 0 ? after[id] : 0;
  return ok;
}

void solver_coverage_checks() {
  using namespace swg;
  std::string e;
  unsigned long long seen = 0;
  // (a) pure transport: SINTGRL underflow is uncovered -> the solve fails closed
  bool ok = finish_with(false, kTCntIntgrlUnderflow, 1, &seen, &e);
  add("tsolver.transport_still_abandons_on_intgrl_underflow", !ok && e.find("SINTGRL ETOT > 0") != std::string::npos && e.find(": 1 events") != std::string::npos, e);
  // (b) coastal: covered, the event count is left exactly as counted (never masked)
  e.clear();
  ok = finish_with(true, kTCntIntgrlUnderflow, 1, &seen, &e);
  add("tsolver.coastal_covers_intgrl_underflow_and_keeps_count_1", ok && seen == 1 && e.empty(), e + " seen " + std::to_string(seen));
  e.clear();
  ok = finish_with(true, kTCntIntgrlUnderflow, 7, &seen, &e);
  add("tsolver.coastal_covers_intgrl_underflow_and_keeps_count_7", ok && seen == 7 && e.empty(), e + " seen " + std::to_string(seen));
  // both configs pass a clean solve
  e.clear();
  const bool clean_t = finish_with(false, -1, 0, nullptr, &e);
  const bool clean_c = finish_with(true, -1, 0, nullptr, &e);
  add("tsolver.clean_counters_pass_both_configs", clean_t && clean_c, e);
  // (c) coastal: every OTHER uncovered arm still fails the solve closed, alone and alongside the covered one
  for (int32_t i = 0; i < kTNumUncovered; ++i) {
    const int32_t id = kTUncovered[i];
    if (id == kTCntIntgrlUnderflow) continue;
    for (int pass = 0; pass < 2; ++pass) {
      e.clear();
      const bool r = finish_with(true, id, 1, &seen, &e, pass ? 3ull : 0ull);  // pass 1: plus 3 covered underflow events
      add(std::string("tsolver.coastal_still_abandons_on_") + transport_counter_name(id) + (pass ? "_with_intgrl_underflow" : ""),
          !r && e.find("arm without an oracle fixture") != std::string::npos, e);
    }
  }
}

// A host: the arrays of a capsule in private buffers and a live spec that borrows them.
struct Host {
  swg_spec* spec = nullptr;
  std::vector<std::string> names;
  std::vector<std::unique_ptr<std::vector<uint8_t>>> bufs;
  ~Host() {
    if (spec) swg_spec_free(spec);
  }
  std::vector<uint8_t>* buf(const std::string& n) {
    for (size_t i = 0; i < names.size(); ++i)
      if (names[i] == n) return bufs[i].get();
    return nullptr;
  }
  // edits of the declared spec (the buffers keep the capsule's bytes)
  struct Edit {
    const char* swap = nullptr;        // declare the first two axes of this array swapped
    const char* shrink = nullptr;      // declare the last extent of this array one smaller
    const char* exch_a = nullptr;      // exchange the values of these two integer scalars (a column mapping)
    const char* exch_b = nullptr;
    const char* drop = nullptr;        // leave this entry out
    const char* reclass = nullptr;     // declare this entry with class `klass`
    int32_t klass = 0;
    const char* scale_f32 = nullptr;   // multiply element `scale_index` of this REAL array by `scale`
    int64_t scale_index = 0;
    float scale = 1.0f;
    const char* reshape2 = nullptr;    // declare this rank-1 array as rank 2 with extents (n/2, 2)
    const char* lbound0 = nullptr;     // declare this array with lower bound 0
    const char* set_f32_arr = nullptr; // replace element `set_f32_idx` of this F32 array with `set_f32_val`
    int64_t set_f32_idx = 0;
    float set_f32_val = 0.0f;
    const char* set_f32_scalar = nullptr;
    float set_f32_scalar_val = 0.0f;
    const char* set_f64_scalar = nullptr;
    double set_f64_scalar_val = 0.0;
  };
  // (Re)build the spec from a capsule. Existing buffers of the same name and size are reused and
  // overwritten (the same host memory in the next step).
  bool load(const swg::Capsule& cap, const char* swap = nullptr, const char* shrink = nullptr) {
    Edit e;
    e.swap = swap;
    e.shrink = shrink;
    return load(cap, e);
  }
  bool load(const swg::Capsule& cap, const Edit& ed) {
    const char* swap = ed.swap;
    const char* shrink = ed.shrink;
    int32_t va = 0, vb = 0;
    if (ed.exch_a && ed.exch_b) {
      const swg::Entry* ea = cap.find(ed.exch_a);
      const swg::Entry* eb = cap.find(ed.exch_b);
      if (!ea || !eb) return false;
      std::memcpy(&va, ea->data, 4);
      std::memcpy(&vb, eb->data, 4);
    }
    if (spec) swg_spec_free(spec);
    spec = nullptr;
    if (swg_spec_new(&spec) != SWG_OK) return false;
    for (const swg::Entry& e : cap.entries()) {
      swg::EntryMeta m = e.meta;
      if (m.klass == SWG_META) continue;
      if (ed.drop && m.name == ed.drop) continue;
      if (ed.reclass && m.name == ed.reclass) m.klass = ed.klass;
      int32_t rc = SWG_OK;
      if (m.rank == 0 && m.dtype == SWG_I32) {
        int32_t v;
        std::memcpy(&v, e.data, 4);
        if (ed.exch_a && ed.exch_b && m.name == ed.exch_a) v = vb;
        if (ed.exch_a && ed.exch_b && m.name == ed.exch_b) v = va;
        rc = swg_spec_put_i32(spec, m.name.c_str(), m.klass, v);
      } else if (m.rank == 0 && m.dtype == SWG_LOGICAL) {
        int32_t v;
        std::memcpy(&v, e.data, 4);
        rc = swg_spec_put_logical(spec, m.name.c_str(), m.klass, v);
      } else if (m.rank == 0 && m.dtype == SWG_F32) {
        float v;
        std::memcpy(&v, e.data, 4);
        if (ed.set_f32_scalar && m.name == ed.set_f32_scalar) v = ed.set_f32_scalar_val;
        rc = swg_spec_put_f32(spec, m.name.c_str(), m.klass, m.unit.c_str(), v);
      } else if (m.rank == 0 && m.dtype == SWG_F64) {
        double v;
        std::memcpy(&v, e.data, 8);
        if (ed.set_f64_scalar && m.name == ed.set_f64_scalar) v = ed.set_f64_scalar_val;
        rc = swg_spec_put_f64(spec, m.name.c_str(), m.klass, m.unit.c_str(), v);
      } else if (m.dtype == SWG_CHAR) {
        rc = swg_spec_put_text(spec, m.name.c_str(), m.klass, std::string(reinterpret_cast<const char*>(e.data), e.bytes).c_str());
      } else {
        std::vector<uint8_t>* b = buf(m.name);
        if (!b || b->size() != e.bytes + 8) {
          names.push_back(m.name);
          bufs.emplace_back(new std::vector<uint8_t>(e.bytes + 8));
          b = bufs.back().get();
        }
        if (e.bytes) std::memcpy(b->data(), e.data, e.bytes);
        int64_t shape[SWG_MAX_RANK], lb[SWG_MAX_RANK];
        for (int i = 0; i < SWG_MAX_RANK; ++i) {
          shape[i] = m.shape[i];
          lb[i] = m.lbound[i];
        }
        if (swap && m.name == swap) std::swap(shape[0], shape[1]);
        if (shrink && m.name == shrink) shape[m.rank - 1] -= 1;
        if (ed.scale_f32 && m.name == ed.scale_f32) reinterpret_cast<float*>(b->data())[ed.scale_index] *= ed.scale;
        if (ed.set_f32_arr && m.name == ed.set_f32_arr) reinterpret_cast<float*>(b->data())[ed.set_f32_idx] = ed.set_f32_val;
        if (ed.reshape2 && m.name == ed.reshape2 && m.rank == 1) {
          m.rank = 2;
          shape[0] = m.shape[0] / 2;
          shape[1] = 2;
          lb[1] = 1;
        }
        if (ed.lbound0 && m.name == ed.lbound0) lb[0] = 0;
        rc = swg_spec_put_array(spec, m.name.c_str(), m.klass, m.dtype, m.rank, shape, lb, m.unit.c_str(), m.has_sentinel ? 1 : 0, m.sentinel, b->data());
      }
      if (rc != SWG_OK) {
        std::fprintf(stderr, "spec entry %s: %s\n", m.name.c_str(), swg_last_error());
        return false;
      }
    }
    return true;
  }
  void scale_state(float f) {
    for (const char* n : {"AC2", "AC1"}) {
      std::vector<uint8_t>* b = buf(n);
      if (!b) continue;
      float* p = reinterpret_cast<float*>(b->data());
      for (size_t i = 0; i < (b->size() - 8) / 4; ++i) p[i] *= f;
    }
  }
  uint32_t crc() {
    uint32_t c = 0;
    for (const char* n : {"AC2", "COMPDA"}) {
      std::vector<uint8_t>* b = buf(n);
      if (b) c = swg::crc32_update(c, b->data(), b->size() - 8);
    }
    return c;
  }
};

std::string reason(const swg_handle* h) {
  char b[400] = "";
  if (h) swg_reason(h, b, sizeof b);
  return b;
}

// create -> advance -> sync(to host) -> destroy; true when the core solved it on the device path.
// pred: token the host attests as predecessor of this spec's state (0 = none); *token: name of the end state
bool run(Host& host, std::string* why, int32_t* iters = nullptr, int64_t pred = 0, int64_t* token = nullptr) {
  swg_handle* h = nullptr;
  int32_t backend = 0;
  int64_t epoch = 0;
  if (token) *token = 0;
  if (pred != 0 && swg_spec_put_predecessor(host.spec, pred) != SWG_OK) return false;
  int32_t rc = swg_create(host.spec, &h);
  bool ok = rc == SWG_OK && swg_admitted(h) == 1;
  if (ok) ok = swg_advance(h, SWG_UNTIL_SOLVE, &backend) == SWG_OK && backend != SWG_BACKEND_FORTRAN;
  if (ok && iters) *iters = swg_solve_iterations(h);
  if (ok) ok = swg_sync(h, host.spec, "*", SWG_TO_HOST, &epoch) == SWG_OK;
  if (ok && token) ok = swg_state_token(h, token) == SWG_OK && *token != 0;
  if (!ok && why) *why = "rc " + std::to_string(rc) + ": " + reason(h);
  if (h) swg_destroy(h);
  return ok;
}

// the state CRC of one case solved alone in a fresh process (0 = failed)
uint32_t isolated(const swg::Capsule& cap, float scale) {
  int fd[2];
  if (pipe(fd) != 0) return 0;
  const pid_t pid = fork();
  if (pid == 0) {
    close(fd[0]);
    uint32_t c = 0;
    Host host;
    std::string why;
    if (host.load(cap)) {
      if (scale != 1.0f) host.scale_state(scale);
      if (run(host, &why)) c = host.crc();
      else std::fprintf(stderr, "isolated reference: %s\n", why.c_str());
    }
    const ssize_t n = write(fd[1], &c, 4);
    _exit(n == 4 ? 0 : 1);
  }
  close(fd[1]);
  uint32_t c = 0;
  if (read(fd[0], &c, 4) != 4) c = 0;
  close(fd[0]);
  int st = 0;
  waitpid(pid, &st, 0);
  return c;
}

std::string hex(uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof b, "%08x", v);
  return b;
}

// last dispatch line of the run record
std::string last_record(const std::string& path) {
  std::string last, line;
  if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
    int ch;
    while ((ch = std::fgetc(f)) != EOF) {
      if (ch == '\n') {
        if (!line.empty()) last = line;
        line.clear();
      } else {
        line += static_cast<char>(ch);
      }
    }
    std::fclose(f);
  }
  return last;
}

}  // namespace

int main(int argc, char** argv) {
  std::string backend = "cpu", json, cap2_path;
  bool expect_release = false;
  if (argc < 2) {
    std::fprintf(stderr, "usage: m1a_abi <capsule step 1> <capsule step 2> [--backend cpu|cuda] [--json file]\n       m1a_abi_release <capsule> --expect-release\n");
    return 2;
  }
  for (int i = 2; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--backend") && i + 1 < argc) backend = argv[++i];
    else if (!std::strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
    else if (!std::strcmp(argv[i], "--expect-release")) expect_release = true;
    else if (cap2_path.empty() && argv[i][0] != '-') cap2_path = argv[i];
    else return 2;
  }
  std::string err;
  swg::Capsule cap1, cap2;
  if (!cap1.load(argv[1], &err) || (!expect_release && (cap2_path.empty() || !cap2.load(cap2_path, &err)))) {
    std::fprintf(stderr, "%s\n", err.empty() ? "two capsules are needed" : err.c_str());
    return 2;
  }
  const std::string record = (json.empty() ? std::string("m1a_abi") : json) + ".run.jsonl";
  setenv("SWG_RUN_RECORD", record.c_str(), 1);
  setenv("SWG_BACKEND", backend.c_str(), 1);
  setenv("SWG_ADMIT", "implemented", 1);

  solver_coverage_checks();  // host-only TSolver logic: identical in validation and release objects

  if (expect_release) {
    // release objects: no hooks object in this executable -> the variables are not read by anything
    setenv("SWG_M1A_MUTANT", "bsbt", 1);
    // second-pass critic B: the seam test must not exist here — no pretended admission, no scribble, and
    // a snapshot/restore pair around the advance leaves every byte of the host state alone
    setenv("SWG_TEST_SEAM", "scribble-norestore", 1);
    Host a;
    if (!a.load(cap1)) return 2;
    const uint32_t before = a.crc();
    swg_handle* h = nullptr;
    int32_t be = -1;
    const int32_t rc = swg_create(a.spec, &h);
    const bool refused = rc == SWG_OK && swg_admitted(h) == 0;
    const int32_t snap = h ? swg_snapshot(h) : SWG_ERR_ARG;
    const int32_t adv = h ? swg_advance(h, SWG_UNTIL_SOLVE, &be) : SWG_ERR_ARG;
    const uint32_t after_advance = a.crc();
    const int32_t rest = h ? swg_restore(h) : SWG_ERR_ARG;
    add("release.SWG_ADMIT_implemented_admits_nothing", refused && adv == SWG_CPU_PATH && be == SWG_BACKEND_FORTRAN, reason(h));
    add("release.SWG_TEST_SEAM_pretends_no_admission_and_scribbles_nothing", refused && snap == SWG_OK && adv == SWG_CPU_PATH && after_advance == before,
        "admitted " + std::to_string(h ? swg_admitted(h) : -1) + ", state " + hex(after_advance) + " vs " + hex(before) + " after advance");
    add("release.restore_restores_with_SWG_TEST_SEAM_set", rest == SWG_OK && a.crc() == before, "rc " + std::to_string(rest));
    if (h) swg_destroy(h);
    setenv("SWG_TEST_SEAM", "bogus", 1);  // an invalid value is not even looked at
    swg_handle* h2 = nullptr;
    const int32_t rc2 = swg_create(a.spec, &h2);
    add("release.invalid_SWG_TEST_SEAM_value_is_not_read", rc2 == SWG_OK, "rc " + std::to_string(rc2));
    if (h2) swg_destroy(h2);
    unsetenv("SWG_TEST_SEAM");
    const std::string rec = last_record(record);
    add("release.run_record_says_release_binary_and_production_admission",
        rec.find("\"binary\":\"release\"") != std::string::npos && rec.find("\"admission\":\"gpu-validated\"") != std::string::npos &&
            rec.find("\"test_hooks\":[]") != std::string::npos && rec.find("\"scribbled_bytes\":0") != std::string::npos,
        rec.substr(0, 200));
  } else {
    const float kScaleB = 0.5f, kScaleC = 0.25f;
    // references: each case alone in a fresh process. All of them are forked HERE, before this process
    // solves anything: a device context does not survive fork(), a reference forked later fails on cuda.
    const uint32_t ref_a = isolated(cap1, 1.0f), ref_a2 = isolated(cap2, 1.0f), ref_b = isolated(cap2, kScaleB);
    const uint32_t ref_c = isolated(cap2, kScaleC);
    const float kScaleD = 0.375f;  // the unrelated step-2 case of the repeated-draw regression (fifth-pass critic A)
    const uint32_t ref_d = isolated(cap2, kScaleD);
    add("reference.three_cases_solved_alone_in_fresh_processes", ref_a != 0 && ref_a2 != 0 && ref_b != 0 && ref_a != ref_b && ref_a2 != ref_b,
        "A " + hex(ref_a) + " A2 " + hex(ref_a2) + " B " + hex(ref_b));
    add("reference.unrelated_case_solved_alone_in_a_fresh_process", ref_c != 0 && ref_c != ref_a && ref_c != ref_a2 && ref_c != ref_b, "C " + hex(ref_c));

    // ---- isolated A, then isolated B: B is another case (step 2, state x 0.5) in its own buffers
    {
      Host a, b;
      std::string why;
      bool ok = a.load(cap1) && b.load(cap2);
      b.scale_state(kScaleB);
      const bool sa = ok && run(a, &why);
      add("handles.isolated_A_equals_A_alone", sa && a.crc() == ref_a, sa ? hex(a.crc()) + " vs " + hex(ref_a) : why);
      const bool sb = ok && run(b, &why);
      add("handles.isolated_B_after_A_equals_B_alone_no_state_of_A", sb && b.crc() == ref_b, sb ? hex(b.crc()) + " vs " + hex(ref_b) : why);
      const std::string rec = last_record(record);
      add("handles.B_did_not_take_the_device_state_of_A", rec.find("\"handoff\":\"upload\"") != std::string::npos, rec.substr(0, 120));
    }
    // ---- interleaved: create(A); create(B); advance(A); sync(A)
    {
      Host a, b;
      bool ok = a.load(cap1) && b.load(cap2);
      b.scale_state(kScaleB);
      const uint32_t b_before = b.crc();
      swg_handle *ha = nullptr, *hb = nullptr;
      int32_t be = 0;
      int64_t epoch = 0;
      const int32_t ca = ok ? swg_create(a.spec, &ha) : SWG_ERR_ARG;
      const int32_t cb = ok ? swg_create(b.spec, &hb) : SWG_ERR_ARG;
      add("handles.second_live_solve_is_refused_SWG_ERR_BUSY", ca == SWG_OK && swg_admitted(ha) == 1 && cb == SWG_ERR_BUSY && hb != nullptr && swg_admitted(hb) == 0,
          "create(A) " + std::to_string(ca) + ", create(B) " + std::to_string(cb) + ": " + reason(hb));
      const int32_t aa = ha ? swg_advance(ha, SWG_UNTIL_SOLVE, &be) : SWG_ERR_ARG;
      int32_t be_b = 0;
      const int32_t ab = hb ? swg_advance(hb, SWG_UNTIL_SOLVE, &be_b) : SWG_ERR_ARG;
      const int32_t sb = hb ? swg_sync(hb, b.spec, "*", SWG_TO_HOST, &epoch) : SWG_ERR_ARG;
      const int32_t sa = ha ? swg_sync(ha, a.spec, "*", SWG_TO_HOST, &epoch) : SWG_ERR_ARG;
      add("handles.interleaved_A_returns_the_physics_of_A", aa == SWG_OK && sa == SWG_OK && a.crc() == ref_a,
          "advance(A) " + std::to_string(aa) + " sync(A) " + std::to_string(sa) + " state " + hex(a.crc()) + " vs A alone " + hex(ref_a) + " (B alone " + hex(ref_b) + ")");
      add("handles.refused_B_stays_refused_and_untouched", ab == SWG_ERR_BUSY && sb != SWG_OK && b.crc() == b_before,
          "advance(B) " + std::to_string(ab) + " sync(B) " + std::to_string(sb));
      if (ha) swg_destroy(ha);
      if (hb) swg_destroy(hb);
      std::string why;
      const bool again = ok && run(b, &why);
      add("handles.B_after_A_is_destroyed_equals_B_alone", again && b.crc() == ref_b, again ? hex(b.crc()) + " vs " + hex(ref_b) : why);
    }
    // ---- dependent chain A1 -> A2 (SNEXTI as device handoff): the host names the predecessor (ABI 3)
    auto handoff = [&]() {
      const std::string rec = last_record(record);
      return rec.find("\"handoff\":\"device\"") != std::string::npos ? std::string("device")
             : rec.find("\"handoff\":\"upload\"") != std::string::npos ? std::string("upload") : std::string("none");
    };
    int64_t stale = 0;
    {
      Host a;
      std::string why;
      int32_t it1 = 0, it2 = 0;
      int64_t t1 = 0, t2 = 0;
      const bool s1 = a.load(cap1) && run(a, &why, &it1, 0, &t1);
      const uint32_t c1 = a.crc();
      // the host's SNEXTI: the next step's entry state lands in the same arrays; the host attests it
      const bool s2 = s1 && a.load(cap2) && run(a, &why, &it2, t1, &t2);
      const std::string how = handoff();
      add("handles.dependent_chain_A1_then_A2_equals_fresh_solves", s1 && s2 && c1 == ref_a && a.crc() == ref_a2,
          s2 ? "A1 " + hex(c1) + " vs " + hex(ref_a) + ", A2 " + hex(a.crc()) + " vs " + hex(ref_a2) : why);
      add("handles.dependent_chain_with_the_token_hands_off_on_the_device", s2 && how == "device", "handoff " + how);
      add("handles.state_tokens_are_nonzero_and_never_repeat", s2 && t1 != 0 && t2 != 0 && t1 != t2, t1 != t2 ? "distinct" : "equal");
      stale = t1;
    }
    // the same chain in the same buffers WITHOUT the token: a fresh upload, the same physics
    {
      Host a;
      std::string why;
      const bool s1 = a.load(cap1) && run(a, &why);
      const bool s2 = s1 && a.load(cap2) && run(a, &why);
      const std::string how = handoff();
      add("handles.chain_without_a_token_is_uploaded_and_equal", s2 && how == "upload" && a.crc() == ref_a2, s2 ? "handoff " + how + ", " + hex(a.crc()) + " vs " + hex(ref_a2) : why);
    }
    // a token that names an older state (already consumed, other solves since) is not a predecessor
    {
      Host a;
      std::string why;
      const bool s1 = a.load(cap1) && run(a, &why);
      const bool s2 = s1 && a.load(cap2) && run(a, &why, nullptr, stale);
      const std::string how = handoff();
      add("handles.stale_token_is_uploaded_and_equal", s2 && how == "upload" && a.crc() == ref_a2, s2 ? "handoff " + how + ", " + hex(a.crc()) + " vs " + hex(ref_a2) : why);
    }
    // a token is valid for the ONE next create: another solve in between (here a refused, busy one and
    // an independent one) ends it, and a token cannot be presented twice
    {
      Host a, b;
      std::string why;
      int64_t t1 = 0;
      bool ok = a.load(cap1) && b.load(cap2) && run(a, &why, nullptr, 0, &t1);
      b.scale_state(kScaleB);
      const bool sb = ok && run(b, &why);                    // unrelated solve in between
      const bool s2 = sb && a.load(cap2) && run(a, &why, nullptr, t1);
      const std::string how = handoff();
      add("handles.token_after_another_solve_is_uploaded_and_equal", s2 && how == "upload" && b.crc() == ref_b && a.crc() == ref_a2,
          s2 ? "handoff " + how + ", A2 " + hex(a.crc()) + " vs " + hex(ref_a2) : why);
      Host c;
      int64_t t3 = 0;
      ok = c.load(cap1) && run(c, &why, nullptr, 0, &t3);
      const bool c2 = ok && c.load(cap2) && run(c, &why, nullptr, t3);
      const std::string how2 = handoff();
      // "A2 again" from A1's token: the device now holds A2's end state, the token of A1 is spent
      const bool c3 = c2 && c.load(cap2) && run(c, &why, nullptr, t3);
      const std::string how3 = handoff();
      add("handles.token_presented_twice_is_uploaded_the_second_time", c3 && how2 == "device" && how3 == "upload" && c.crc() == ref_a2,
          c3 ? "handoffs " + how2 + ", " + how3 + ", " + hex(c.crc()) + " vs " + hex(ref_a2) : why);
    }
    // the predecessor token with an UNRELATED state in the buffers is the host's false attestation; what
    // the core guarantees is the other direction: no token, no device state (next block)
    // ---- second-pass critic A: an UNRELATED case B in the very host buffers A was solved in (same
    // addresses, same dimensions, IT + 1, fresh spec, no predecessor attested) must be uploaded — it is
    // not the SNEXTI successor of A, whatever the address says
    {
      Host a;
      std::string why;
      const bool s1 = a.load(cap1) && run(a, &why);
      const void* addr1 = a.buf("AC2") ? a.buf("AC2")->data() : nullptr;
      bool s2 = s1 && a.load(cap2);
      const void* addr2 = a.buf("AC2") ? a.buf("AC2")->data() : nullptr;
      if (s2) a.scale_state(kScaleC);
      s2 = s2 && run(a, &why);
      const std::string rec = last_record(record);
      add("handles.unrelated_B_in_the_old_buffers_of_A_equals_B_alone", s2 && addr1 == addr2 && ref_c != 0 && a.crc() == ref_c,
          s2 ? hex(a.crc()) + " vs B alone " + hex(ref_c) + " (same AC2 address: " + (addr1 == addr2 ? "yes" : "no") + ")" : why);
      add("handles.unrelated_B_in_the_old_buffers_of_A_is_uploaded", s2 && rec.find("\"handoff\":\"upload\"") != std::string::npos, rec.substr(0, 120));
    }
    // ---- third-pass critic A: forged-token & opt-in handoff regressions (CPU and CUDA)
    // 1. Read token T1 from solve 1, run an independent solve 2 WITHOUT requesting its token, then submit
    //    T1+1 (and T1, T1-1, T1+2) on unrelated case C -> MUST upload fresh and match isolated C.
    {
      Host a, c;
      std::string why;
      int64_t t1 = 0;
      const bool s1 = a.load(cap1) && run(a, &why, nullptr, 0, &t1);
      bool all_ok = s1 && t1 > 0;
      std::string detail;
      const int64_t guesses[4] = {t1 + 1, t1, t1 - 1, t1 + 2};
      for (int64_t guess : guesses) {
        const bool s2 = all_ok && a.load(cap1) && run(a, &why, nullptr, 0, nullptr);  // unrequested token!
        const bool l3 = s2 && c.load(cap2);
        if (l3) c.scale_state(kScaleC);
        const bool s3 = l3 && run(c, &why, nullptr, guess, nullptr);
        const std::string how = handoff();
        const bool ok = s3 && how == "upload" && c.crc() == ref_c;
        if (!ok && detail.empty()) detail = "guess " + std::to_string(guess) + ": handoff=" + how + " crc=" + hex(c.crc()) + " vs " + hex(ref_c) + " " + why;
        all_ok = all_ok && ok;
      }
      add("handles.forged_token_after_unrequested_solve_is_uploaded", all_ok,
          all_ok ? "all 4 guesses uploaded and matched C alone (" + hex(ref_c) + ")" : detail);
    }
    // 2. Even when solve 2 DOES request its token T2, tokens must be independently unpredictable (not T1+1),
    //    so submitting T1+1 on unrelated case C must still upload fresh and match isolated C.
    {
      Host a, c;
      std::string why;
      int64_t toks[4] = {};
      bool ok = true;
      for (int i = 0; i < 4; ++i) ok = ok && a.load(cap1) && run(a, &why, nullptr, 0, &toks[i]);
      bool nonseq = ok;
      for (int i = 0; i < 4; ++i) {
        if (toks[i] <= 0) nonseq = false;
        for (int j = 0; j < i; ++j)
          if (toks[i] == toks[j]) nonseq = false;
        if (i > 0 && (toks[i] == toks[i - 1] + 1 || toks[i] == toks[i - 1] - 1)) nonseq = false;
        if (i > 1 && (toks[i] - toks[i - 1]) == (toks[i - 1] - toks[i - 2])) nonseq = false;
      }
      // toks[3] is currently armed; submit toks[2]+1 (the old sequential prediction) on unrelated C
      const bool l3 = ok && c.load(cap2);
      if (l3) c.scale_state(kScaleC);
      const bool s3 = l3 && run(c, &why, nullptr, toks[2] + 1, nullptr);
      const std::string how = handoff();
      add("handles.state_tokens_are_unpredictable_and_forged_next_uploads", nonseq && s3 && how == "upload" && c.crc() == ref_c,
          nonseq && s3 ? "handoff " + how + ", " + hex(c.crc()) + " vs " + hex(ref_c)
                       : "nonseq=" + std::to_string(nonseq) + " handoff=" + how + " crc=" + hex(c.crc()) + " vs " + hex(ref_c));
    }
    // ---- fifth-pass critic A: a repeated entropy draw must never reissue a token of this process, however
    // many tokens were issued in between. 66 states are issued through the public ABI while the test entropy
    // source returns 1, 2, .., 65 and then 1 again at draw 66 (the value of token 1). An issuer that only
    // remembers its last 64 tokens hands out token 1 a second time for state 66; the host of an UNRELATED
    // step-2 case that still holds the stale token 1 would then be attested and get the device state of
    // state 66 instead of its own upload. Required: issue 66 draws again (token 67), token 1 names nothing,
    // the unrelated case is uploaded and equals its solve alone.
    {
      Host a, d;
      std::string why;
      int64_t first = 0, latest = 0;
      bool ok = true;
      g_entropy.draws = 0;
      g_entropy.repeat_at = 66;
      g_entropy.armed = true;
      for (int i = 1; i <= 66 && ok; ++i) {
        ok = a.load(cap1) && run(a, &why, nullptr, 0, &latest);
        if (i == 1) first = latest;
      }
      g_entropy.armed = false;
      const unsigned long long draws = g_entropy.draws;
      const bool injected = ok && first == 1 && draws >= 66;  // the issuer drew from the test source
      add("handles.repeated_entropy_draw_never_reissues_a_token", injected && latest != first,
          ok ? "66 issues, " + std::to_string(draws) + " draws, token 1 = " + std::to_string(first) + ", token 66 = " + std::to_string(latest) : why);
      const bool l2 = ok && d.load(cap2);
      if (l2) d.scale_state(kScaleD);
      const bool s2 = l2 && run(d, &why, nullptr, first, nullptr);  // the stale token 1 on the unrelated case
      const std::string how = handoff();
      add("handles.stale_token_after_a_repeated_draw_is_uploaded_and_equal", injected && s2 && how == "upload" && ref_d != 0 && d.crc() == ref_d,
          s2 ? "handoff " + how + ", " + hex(d.crc()) + " vs alone " + hex(ref_d) : why);
    }
    // ---- third- & fourth-pass critic E: non-finite declared parameters refused at create on both CPU and CUDA
    {
      const float qnan = std::numeric_limits<float>::quiet_NaN();
      const float pinf = std::numeric_limits<float>::infinity();
      const float ninf = -std::numeric_limits<float>::infinity();
      const double dnan = std::numeric_limits<double>::quiet_NaN();
      const double dinf = std::numeric_limits<double>::infinity();
      const double dninf = -std::numeric_limits<double>::infinity();
      auto check_refused = [&](const std::string& name, const Host::Edit& ed) {
        Host hst;
        bool ok = hst.load(cap1, ed);
        const uint32_t before = ok ? hst.crc() : 0;
        swg_handle* h = nullptr;
        int32_t be = -1;
        const int32_t rc = ok ? swg_create(hst.spec, &h) : SWG_ERR_ARG;
        const int32_t adm = h ? swg_admitted(h) : -1;
        const int32_t adv = h ? swg_advance(h, SWG_UNTIL_SOLVE, &be) : SWG_ERR_ARG;
        const std::string why = reason(h);
        if (h) swg_destroy(h);
        add(name, ok && rc == SWG_OK && adm == 0 && adv == SWG_CPU_PATH && be == SWG_BACKEND_FORTRAN && hst.crc() == before &&
                      why.find("non-finite") != std::string::npos,
            "admitted=" + std::to_string(adm) + " adv=" + std::to_string(adv) + " why=" + why);
      };
      Host::Edit e_pw;
      e_pw.set_f32_arr = "PWTAIL";
      e_pw.set_f32_idx = 5;
      e_pw.set_f32_val = qnan;
      check_refused("abi.create_refuses_nonfinite_PWTAIL6_NaN", e_pw);
      Host::Edit e_pn;
      e_pn.set_f32_arr = "PNUMS";
      e_pn.set_f32_idx = 3;
      e_pn.set_f32_val = qnan;
      check_refused("abi.create_refuses_nonfinite_PNUMS4_NaN", e_pn);
      Host::Edit e_sc;
      e_sc.set_f32_scalar = "DEPMIN";
      e_sc.set_f32_scalar_val = pinf;
      check_refused("abi.create_refuses_nonfinite_DEPMIN_Inf", e_sc);
      Host::Edit e_rd;
      e_rd.set_f64_scalar = "RDTIM";
      e_rd.set_f64_scalar_val = dinf;
      check_refused("abi.create_refuses_nonfinite_RDTIM_Inf", e_rd);
      Host::Edit e_dt;
      e_dt.set_f64_scalar = "DT";
      e_dt.set_f64_scalar_val = dnan;
      check_refused("abi.create_refuses_nonfinite_DT_NaN", e_dt);
      // fourth-pass critic E: NaN/+Inf/-Inf on DX, TIMCO, PNUMS(5), PWTAIL(1) -> Fortran fallback, unchanged host state
      const std::pair<const char*, float> f32_bad[3] = {{"NaN", qnan}, {"pInf", pinf}, {"nInf", ninf}};
      const std::pair<const char*, double> f64_bad[3] = {{"NaN", dnan}, {"pInf", dinf}, {"nInf", dninf}};
      for (const auto& kv : f32_bad) {
        Host::Edit e_dx;
        e_dx.set_f32_scalar = "DX";
        e_dx.set_f32_scalar_val = kv.second;
        check_refused(std::string("abi.create_refuses_nonfinite_DX_") + kv.first, e_dx);
        Host::Edit e_p5;
        e_p5.set_f32_arr = "PNUMS";
        e_p5.set_f32_idx = 4;
        e_p5.set_f32_val = kv.second;
        check_refused(std::string("abi.create_refuses_nonfinite_PNUMS5_") + kv.first, e_p5);
        Host::Edit e_pw1;
        e_pw1.set_f32_arr = "PWTAIL";
        e_pw1.set_f32_idx = 0;
        e_pw1.set_f32_val = kv.second;
        check_refused(std::string("abi.create_refuses_nonfinite_PWTAIL1_") + kv.first, e_pw1);
      }
      for (const auto& kv : f64_bad) {
        Host::Edit e_tc;
        e_tc.set_f64_scalar = "TIMCO";
        e_tc.set_f64_scalar_val = kv.second;
        check_refused(std::string("abi.create_refuses_nonfinite_TIMCO_") + kv.first, e_tc);
      }
      // fifth-pass critic E: the state itself. The loader leaves AC2/AC1 to the admission predicate (one
      // scan per admission, on the current contents); through the ABI that is still a refusal at create.
      for (const char* st : {"AC2", "AC1"}) {
        const swg::Entry* e = cap1.find(st);
        Host::Edit e_st;
        e_st.set_f32_arr = st;
        e_st.set_f32_idx = e && e->bytes >= 4 ? static_cast<int64_t>(e->bytes / 4) - 1 : 0;  // the last element
        e_st.set_f32_val = qnan;
        check_refused(std::string("abi.create_refuses_nonfinite_") + st + "_NaN", e_st);
      }
    }
    // ---- second-pass critic E: the destination of a sync declares its own column mapping and state class
    {
      Host a, exch, nomap, klass;
      Host::Edit e1, e2, e3;
      e1.exch_a = "JHS";
      e1.exch_b = "JUBOT";
      e2.drop = "JHS";
      e3.reclass = "COMPDA";
      e3.klass = SWG_STEP;
      bool ok = a.load(cap1) && exch.load(cap1, e1) && nomap.load(cap1, e2) && klass.load(cap1, e3);
      const uint32_t exch_before = ok ? exch.crc() : 0;
      swg_handle* h = nullptr;
      int32_t be = 0;
      int64_t epoch = 0;
      ok = ok && swg_create(a.spec, &h) == SWG_OK && swg_advance(h, SWG_UNTIL_SOLVE, &be) == SWG_OK;
      const int32_t r1 = ok ? swg_sync(h, exch.spec, "*", SWG_TO_HOST, &epoch) : 0;
      const std::string why1 = swg_last_error();
      const int32_t r2 = ok ? swg_sync(h, nomap.spec, "*", SWG_TO_HOST, &epoch) : 0;
      const int32_t r3 = ok ? swg_sync(h, klass.spec, "*", SWG_TO_HOST, &epoch) : 0;
      const int32_t r4 = ok ? swg_sync(h, a.spec, "*", SWG_TO_HOST, &epoch) : SWG_ERR_ARG;
      add("abi.sync_refuses_a_destination_with_JHS_and_JUBOT_exchanged", ok && r1 == SWG_ERR_ARG && exch.crc() == exch_before, "rc " + std::to_string(r1) + ": " + why1);
      add("abi.sync_refuses_a_destination_without_its_column_mapping", ok && r2 == SWG_ERR_ARG, "rc " + std::to_string(r2));
      add("abi.sync_refuses_a_destination_COMPDA_outside_the_state_class", ok && r3 == SWG_ERR_ARG, "rc " + std::to_string(r3));
      add("abi.refused_syncs_keep_the_result_for_a_valid_retry", ok && r4 == SWG_OK && a.crc() == ref_a, "rc " + std::to_string(r4) + " state " + hex(a.crc()) + " vs " + hex(ref_a));
      if (h) swg_destroy(h);
    }
    // ---- shapes at the destination of a sync and at create (ADR-0002 row 5)
    {
      Host a, bad_compda, bad_ac2;
      bool ok = a.load(cap1) && bad_compda.load(cap1, nullptr, "COMPDA") && bad_ac2.load(cap1, "AC2");
      swg_handle* h = nullptr;
      int32_t be = 0;
      int64_t epoch = 0;
      ok = ok && swg_create(a.spec, &h) == SWG_OK && swg_advance(h, SWG_UNTIL_SOLVE, &be) == SWG_OK;
      const int32_t r1 = ok ? swg_sync(h, bad_compda.spec, "*", SWG_TO_HOST, &epoch) : 0;
      const int32_t r2 = ok ? swg_sync(h, bad_ac2.spec, "*", SWG_TO_HOST, &epoch) : 0;
      const int32_t r3 = ok ? swg_sync(h, a.spec, "*", SWG_TO_HOST, &epoch) : SWG_ERR_ARG;
      add("abi.sync_refuses_a_COMPDA_of_another_extent", ok && r1 == SWG_ERR_ARG, "rc " + std::to_string(r1) + ": " + swg_last_error());
      add("abi.sync_refuses_an_AC2_with_swapped_axes", ok && r2 == SWG_ERR_ARG, "rc " + std::to_string(r2));
      add("abi.sync_into_the_declared_shapes_still_works", ok && r3 == SWG_OK && a.crc() == ref_a, "rc " + std::to_string(r3));
      if (h) swg_destroy(h);
      swg_handle* hs = nullptr;
      const int32_t rc = swg_create(bad_ac2.spec, &hs);
      add("abi.create_refuses_an_AC2_with_swapped_axes", rc == SWG_OK && swg_admitted(hs) == 0 && reason(hs).find("array AC2") != std::string::npos, reason(hs));
      if (hs) swg_destroy(hs);
    }
  }

  bool all = true;
  std::string j = "{\"backend\":\"" + backend + "\",\"binary\":\"" + (expect_release ? "release objects (no hooks object)" : "validation (hooks object linked)") +
                  "\",\"checks\":{";
  for (size_t i = 0; i < g_res.size(); ++i) {
    all = all && g_res[i].ok;
    std::fprintf(stderr, "%-64s %s  %s\n", g_res[i].name.c_str(), g_res[i].ok ? "ok  " : "FAIL", g_res[i].why.substr(0, 150).c_str());
    j += (i ? ",\"" : "\"") + g_res[i].name + "\":{\"pass\":" + (g_res[i].ok ? "true" : "false") + ",\"why\":\"" + esc(g_res[i].why) + "\"}";
  }
  j += "},\"ok\":" + std::string(all ? "true" : "false") + "}";
  if (!json.empty()) {
    if (std::FILE* f = std::fopen(json.c_str(), "wb")) {
      std::fputs(j.c_str(), f);
      std::fputc('\n', f);
      std::fclose(f);
    }
  }
  return all ? 0 : 1;
}
