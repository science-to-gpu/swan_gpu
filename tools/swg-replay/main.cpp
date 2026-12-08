// swg-replay — works on a capsule without the SWAN host (design §3, §6, §7; ADR-0002 §5 row 13; ADR-0006 §§1, 3, 4).
//   swg-replay --info <capsule>                    directory, provenance, schedule summary
//   swg-replay --verify <capsule>                  checksums, completion, canonical re-serialization
//   swg-replay --probe <capsule> --backend cpu-serial|cpu-shuffled|cuda [--batch B] [--case-offset N]
//              [--iterations N] [--seed S] [--mutant] [--profile] [--out state.bin] [--json file]
//   swg-replay --dump-conflicts <capsule> --sweep S [--depth D]     structural conflict set (text)
//   swg-replay --check-conflicts <capsule> --conflicts <file>       prove structured schedule vs conflict set
//   swg-replay --batch <capsule> [--backend cpu|cuda] [--executor E] [--mapping M] [--layout dir|freq]
//              [--device D] [--max-slots S] [--batch B] [--active c0,c1,...] [--force N] [--singles]
//              [--chunk-size C] [--chunk-out file.tsv] [--event-out file.tsv] [--fail-capsule file.swgc]
//              [--json file.json]
//   swg-replay --chunk-hashes <fileA.tsv> <fileB.tsv> [--json file.json]
//   swg-replay --event-diff <fileA.tsv> <fileB.tsv> [--json file.json]
//   swg-replay --dump-phases <capsule> --out <snap.spl> [--backend cpu|cuda] [--layout dir|freq]
//              [--device D] [--sweep 1..4] [--task idx] [--predictor 0|1] [--no-spill]
//              [--corrupt-phase P] [--corrupt-bin B] [--corrupt-delta D] [--corrupt-zero] [--json file.json]
//   swg-replay --diff-phases <snapA.spl> <snapB.spl> [--json file.json]
//   swg-replay --diff-profiles <capsule> --prod-bin <swg-replay-prod> [--backend cpu|cuda] [--layout dir|freq]
//              [--device D] [--sweep 1..4] [--task idx] [--predictor 0|1] [--json file.json]
// Exit status: 0 success / identical, 1 verification/proof/diff failed, 2 usage or I/O error.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#ifdef __linux__
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "abi/swg.h"
#include "backend/probe_run.h"
#include "capsule/capsule.h"
#include "capsule/crc32.h"
#include "core/case_data.h"
#include "core/policy.h"
#include "point/tcase.h"
#include "point/tlockstep.h"
#include "point/tsolve.h"
#include "point/tspill_val.h"
#include "sched/sched.h"

#ifndef SWG_BUILD_ID
#define SWG_BUILD_ID "unknown"
#endif
#ifndef SWG_BUILD_PRESET
#define SWG_BUILD_PRESET "unknown"
#endif

// --- host allocation witness: every operator new of this process is counted; the probe asserts
// that none happens between solve begin and solve end ("no allocation in the loop", gate R1).
namespace {
std::atomic<unsigned long long> g_news{0};
unsigned long long g_news_at_begin = 0, g_news_in_solve = 0;
}  // namespace
void* operator new(std::size_t n) {
  g_news.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

using swg::Capsule;

double g_origin = 0.0;  // CLOCK_REALTIME seconds of the process origin
double realtime() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}
double since_origin() { return realtime() - g_origin; }
void solve_begin() { g_news_at_begin = g_news.load(); }
void solve_end() { g_news_in_solve = g_news.load() - g_news_at_begin; }

int usage() {
  std::fprintf(stderr,
               "usage: swg-replay --info|--verify <capsule>\n"
               "       swg-replay --probe <capsule> --backend cpu-serial|cpu-shuffled|cuda [--batch B]\n"
#if defined(SWG_REPLAY_VAL) && SWG_REPLAY_VAL
               "                  [--case-offset N] [--iterations N] [--seed S] [--mutant] [--profile]\n"
#else
               "                  [--case-offset N] [--iterations N] [--seed S] [--profile]\n"
#endif
               "                  [--out state.bin] [--json file]\n"
               "       swg-replay --dump-conflicts <capsule> --sweep S [--depth D]\n"
               "       swg-replay --check-conflicts <capsule> --conflicts <file>\n"
               "       swg-replay --batch <capsule> [--backend cpu|cuda] [--executor E] [--mapping M]\n"
               "                  [--layout dir|freq] [--device D] [--max-slots S] [--batch B]\n"
               "                  [--active c0,c1,...] [--force N] [--singles] [--chunk-size C]\n"
               "                  [--chunk-out file.tsv] [--event-out file.tsv] [--fail-capsule file.swgc] [--json file]\n"
               "       swg-replay --chunk-hashes <fileA.tsv> <fileB.tsv> [--json file]\n"
               "       swg-replay --event-diff <fileA.tsv> <fileB.tsv> [--json file]\n"
               "       swg-replay --dump-phases <capsule> --out <snap.spl> [--backend cpu|cuda] [--layout dir|freq]\n"
#if defined(SWG_REPLAY_VAL) && SWG_REPLAY_VAL
               "                  [--device D] [--sweep 1..4] [--task idx] [--predictor 0|1] [--no-spill]\n"
               "                  [--corrupt-phase P] [--corrupt-bin B] [--corrupt-delta D] [--corrupt-zero] [--json file]\n"
#else
               "                  [--device D] [--sweep 1..4] [--task idx] [--predictor 0|1] [--no-spill] [--json file]\n"
#endif
               "       swg-replay --diff-phases <snapA.spl> <snapB.spl> [--json file]\n"
               "       swg-replay --diff-profiles <capsule> --prod-bin <swg-replay-prod> [--backend cpu|cuda]\n"
               "                  [--layout dir|freq] [--device D] [--sweep 1..4] [--task idx] [--predictor 0|1] [--json file]\n");
  return 2;
}

std::string hex32(uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof b, "%08x", v);
  return b;
}

std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (const char ch : s) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c == '"' || c == '\\') {
      o += '\\';
      o += ch;
    } else if (c == '\n') {
      o += "\\n";
    } else if (c < 0x20) {
      o += ' ';
    } else {
      o += ch;
    }
  }
  return o + "\"";
}

std::string jnum(double v) {
  char b[40];
  std::snprintf(b, sizeof b, "%.9g", v);
  return b;
}

bool write_text_file(const std::string& path, const std::string& body) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(body.data(), 1, body.size(), f) == body.size() && std::fclose(f) == 0;
  return ok;
}

bool check_cuda_lock_allowed(const std::string& backend) {
  if (backend != "cuda") return true;
  const char* be = std::getenv("SWG_BACKEND");
  if (be && std::string(be) == "cpu") {
    std::fprintf(stderr, "swg-replay: SWG_BACKEND=cpu forbids the cuda backend\n");
    return false;
  }
  if (!std::getenv("SWG_GPU_LOCK_HELD") && !std::getenv("SWG_GPU_NO_LOCK")) {
    std::fprintf(stderr, "swg-replay: the cuda backend must run under scripts/gpu_run.sh (GPU lock not held)\n");
    return false;
  }
  return true;
}

int cmd_info(const std::string& path) {
  Capsule c;
  std::string err;
  if (!c.load(path, &err)) {
    std::fprintf(stderr, "swg-replay: %s\n", err.c_str());
    return 1;
  }
  std::printf("capsule %s (fp_profile=%s)\n  id %s  records %zu  bytes %zu\n", path.c_str(), swg::ActiveFpProfile::name(),
              hex32(c.id()).c_str(), c.entries().size(), c.file().size());
  for (const auto& e : c.entries()) {
    std::string shape;
    for (int i = 0; i < e.meta.rank; ++i) shape += (i ? "," : "") + std::to_string(e.meta.shape[i]);
    std::string value;
    if (e.meta.dtype == SWG_CHAR) {
      c.get_text(e.meta.name, &value);
      value = " \"" + value + "\"";
    } else if (e.meta.rank == 0 && (e.meta.dtype == SWG_I32 || e.meta.dtype == SWG_LOGICAL)) {
      int32_t v;
      std::memcpy(&v, e.data, 4);
      value = " = " + std::to_string(v);
    } else if (e.meta.rank == 0 && e.meta.dtype == SWG_F32) {
      float v;
      std::memcpy(&v, e.data, 4);
      char b[32];
      std::snprintf(b, sizeof b, " = %.9g", static_cast<double>(v));
      value = b;
    } else if (e.meta.rank == 0 && e.meta.dtype == SWG_F64) {
      double v;
      std::memcpy(&v, e.data, 8);
      char b[40];
      std::snprintf(b, sizeof b, " = %.17g", v);
      value = b;
    }
    std::printf("  %-5s %-7s %-14s (%s)%s%s%s crc %s%s\n", swg::class_name(e.meta.klass), swg::dtype_name(e.meta.dtype),
                e.meta.name.c_str(), shape.c_str(), e.meta.unit.empty() ? "" : " [", e.meta.unit.c_str(),
                e.meta.unit.empty() ? "" : "]", hex32(e.crc).c_str(), value.c_str());
  }
  swg::CaseData cd;
  if (swg::load_case(c, &cd, &err)) {
    std::printf("structured visitation: %d x %d, MCGRD %d, %d x %d bins, repeating %d, 1-D %d, slot 1 zero %d\n", cd.grid.mxc,
                cd.grid.myc, cd.grid.mcgrd, cd.mdc, cd.msc, cd.grid.repeating_x, cd.grid.oned, cd.slot1_zero);
    for (int s = 0; s < 4; ++s) {
      const auto v = swg::sched::serial_visitation(cd.grid, cd.sweep[s]);
      const auto sch = swg::sched::levels_structured(cd.sweep[s], v);
      std::printf("  sweep %d: ix %d..%d iy %d..%d ksx %+d ksy %+d | visits %lld, slot-1 visits %lld, tasks %zu, levels %d, max width %d\n",
                  s + 1, cd.sweep[s].ix1, cd.sweep[s].ix2, cd.sweep[s].iy1, cd.sweep[s].iy2, cd.sweep[s].ksx, cd.sweep[s].ksy,
                  static_cast<long long>(v.visits), static_cast<long long>(v.slot1_visits), v.tasks.size(), sch.nlevels(), sch.max_width());
    }
  } else {
    std::printf("no structured visitation: %s\n", err.c_str());
  }
  return 0;
}

int cmd_verify(const std::string& path) {
  Capsule c;
  std::string err;
  if (!c.load(path, &err)) {
    std::printf("VERIFY FAIL %s: %s\n", path.c_str(), err.c_str());
    return 1;
  }
  std::vector<uint8_t> again;
  if (!c.reserialize(&again, &err) || again != c.file()) {
    std::printf("VERIFY FAIL %s: re-serialization is not byte-identical (%s)\n", path.c_str(), err.c_str());
    return 1;
  }
  size_t ncase = 0, nstep = 0, nstate = 0, nmeta = 0;
  for (const auto& e : c.entries()) {
    ncase += e.meta.klass == SWG_CASE;
    nstep += e.meta.klass == SWG_STEP;
    nstate += e.meta.klass == SWG_STATE;
    nmeta += e.meta.klass == SWG_META;
  }
  if (ncase == 0 || nstate == 0 || nmeta == 0) {
    std::printf("VERIFY FAIL %s: a section is empty (case %zu, step %zu, state %zu, meta %zu)\n", path.c_str(), ncase, nstep, nstate, nmeta);
    return 1;
  }
  uint32_t scrc = 0;
  for (const auto& e : c.entries()) {
    if (e.meta.klass != SWG_STATE) continue;
    scrc = swg::crc32_update(scrc, e.meta.name.data(), e.meta.name.size());
    scrc = swg::crc32_update(scrc, e.data, static_cast<size_t>(e.bytes));
  }
  std::printf("VERIFY OK %s id %s records %zu (case %zu, step %zu, state %zu, meta %zu) bytes %zu canonical yes state_crc %s\n",
              path.c_str(), hex32(c.id()).c_str(), c.entries().size(), ncase, nstep, nstate, nmeta, c.file().size(), hex32(scrc).c_str());
  return 0;
}

int cmd_dump_conflicts(const std::string& path, int sweep, int depth) {
  Capsule c;
  std::string err;
  swg::CaseData cd;
  if (!c.load(path, &err) || !swg::load_case(c, &cd, &err)) {
    std::fprintf(stderr, "swg-replay: %s\n", err.c_str());
    return 2;
  }
  if (sweep < 1 || sweep > 4 || depth < 1 || depth > 3) return usage();
  const auto v = swg::sched::serial_visitation(cd.grid, cd.sweep[sweep - 1]);
  swg::sched::StencilModel m;
  m.upwind_depth = depth;
  swg::sched::write_conflicts(std::cout, sweep, v.tasks, swg::sched::derive_conflicts(swg::sched::structural_accesses(cd.grid, cd.sweep[sweep - 1], v, m)));
  return 0;
}

int cmd_check_conflicts(const std::string& path, const std::string& conflicts) {
  Capsule c;
  std::string err;
  swg::CaseData cd;
  if (!c.load(path, &err) || !swg::load_case(c, &cd, &err)) {
    std::fprintf(stderr, "swg-replay: %s\n", err.c_str());
    return 2;
  }
  std::ifstream in(conflicts);
  swg::sched::ConflictFile f;
  if (!in || !swg::sched::read_conflicts(in, &f, &err)) {
    std::fprintf(stderr, "swg-replay: %s: %s\n", conflicts.c_str(), in ? err.c_str() : "cannot open");
    return 2;
  }
  const auto& b = cd.sweep[f.sweep - 1];
  const auto v = swg::sched::serial_visitation(cd.grid, b);
  swg::sched::Slot1Proof slot1;
  slot1.zero = cd.slot1_zero;
  slot1.jhs = cd.jhs;
  if (!swg::sched::bind_conflict_file(cd.grid, b, f, slot1, &err)) {
    std::printf("CONFLICT CHECK FAIL sweep %d: %s\n", f.sweep, err.c_str());
    return 1;
  }
  const auto sched = swg::sched::levels_structured(b, v);
  const auto r = swg::sched::check_conflict_file(sched, f, slot1);
  const long long total = static_cast<long long>(r.task_edges + r.flow_edges + r.shared_state_edges + r.scratch_edges) + static_cast<long long>(f.dry_edges.size());
  if (!r.ok) {
    const auto generic = swg::sched::levels_from_conflicts(static_cast<int32_t>(v.tasks.size()), swg::sched::constraining_edges(f));
    std::printf("CONFLICT CHECK FAIL sweep %d: %lld violations of %lld edges; first: %s (structured schedule: %d levels; generic builder over the "
                "constraining edges: %d levels, max width %d)\n",
                f.sweep, static_cast<long long>(r.violations), total, r.first_violation.c_str(), sched.nlevels(), generic.nlevels(), generic.max_width());
    return 1;
  }
  std::printf("CONFLICT CHECK OK sweep %d: %lld edges, %zu tasks (format %d: task edges %lld, flow %lld, shared-state %lld on %d states, scratch %lld "
              "task-local, slot-1 %lld discharged by SLOT1.ZERO)\n",
              f.sweep, total, v.tasks.size(), f.version, static_cast<long long>(r.task_edges), static_cast<long long>(r.flow_edges),
              static_cast<long long>(r.shared_state_edges), r.shared_states, static_cast<long long>(r.scratch_edges),
              static_cast<long long>(r.dry_edges_discharged));
  return 0;
}

int cmd_probe(const std::string& path, const swg::ProbeOptions& opt_in, const std::string& out_path, const std::string& json_path,
              double t_main) {
  swg::ProbeOptions opt = opt_in;
  if (!check_cuda_lock_allowed(opt.backend)) return 2;
  opt.clock = since_origin;
  opt.solve_begin = solve_begin;
  opt.solve_end = solve_end;
  Capsule c;
  std::string err;
  if (!c.load(path, &err)) {
    std::fprintf(stderr, "swg-replay: %s\n", err.c_str());
    return 2;
  }
  const double t_capsule = since_origin();
  swg::ProbeResult r;
  if (!swg::run_probe(c, opt, &r, &err)) {
    std::fprintf(stderr, "swg-replay: PROBE FAIL: %s\n", err.c_str());
    return 1;
  }
  uint64_t nonfinite = 0;
  for (float v : r.state) nonfinite += !(v - v == 0.0f);
  bool zero_alloc = g_news_in_solve == 0 && r.backend.arena_late_requests == 0 && r.backend.arena_allocations == 1;

  if (!out_path.empty()) {
    std::FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f || std::fwrite(r.state.data(), sizeof(float), r.state.size(), f) != r.state.size() || std::fclose(f) != 0) {
      std::fprintf(stderr, "swg-replay: cannot write %s\n", out_path.c_str());
      return 2;
    }
  }
  std::string j = "{";
  j += "\"tool\":\"swg-replay --probe\",\"libswg\":" + jstr(SWG_BUILD_ID) + ",\"preset\":" + jstr(SWG_BUILD_PRESET);
  j += ",\"fp_profile\":" + jstr(swg::ActiveFpProfile::name());
  j += ",\"capsule\":" + jstr(path) + ",\"capsule_id\":" + jstr(hex32(c.id()));
  j += ",\"backend\":" + jstr(r.backend_name) + ",\"device\":" + jstr(r.backend.device);
  j += ",\"batch\":" + std::to_string(r.ncase) + ",\"case_offset\":" + std::to_string(opt.case_offset);
  j += ",\"iterations\":" + std::to_string(opt.iterations) + ",\"mutant\":" + (opt.mutant ? "true" : "false");
  j += ",\"profile_levels\":" + std::string(opt.profile_levels ? "true" : "false");
  j += ",\"debug_checks\":" + std::string(swg::kDebugChecks ? "true" : "false");
  j += ",\"grid\":{\"mxc\":" + std::to_string(r.mxc) + ",\"myc\":" + std::to_string(r.myc) + ",\"mcgrd\":" + std::to_string(r.mcgrd) +
       ",\"mdc\":" + std::to_string(r.mdc) + ",\"msc\":" + std::to_string(r.msc) + ",\"slot1_zero\":" + (r.slot1_zero ? "true" : "false") + "}";
  j += ",\"sweeps\":[";
  bool proven = true;
  for (int s = 0; s < 4; ++s) {
    const auto& ss = r.sweep[s];
    proven = proven && ss.proven;
    j += (s ? "," : "") + std::string("{\"sweep\":") + std::to_string(s + 1) + ",\"visits\":" + std::to_string(ss.visits) +
         ",\"slot1_visits\":" + std::to_string(ss.slot1_visits) + ",\"tasks\":" + std::to_string(ss.ntasks) +
         ",\"dry_tasks\":" + std::to_string(ss.dry_tasks) + ",\"boundary_tasks\":" + std::to_string(ss.boundary_tasks) +
         ",\"levels\":" + std::to_string(ss.nlevels) + ",\"max_width\":" + std::to_string(ss.max_width) +
         ",\"conflict_edges\":" + std::to_string(ss.conflicts) + ",\"schedule_proven\":" + (ss.proven ? "true" : "false") +
         ",\"violation\":" + jstr(ss.violation) + "}";
  }
  j += "],\"schedule_proven\":" + std::string(proven ? "true" : "false");
  j += ",\"state_crc\":" + jstr(hex32(r.state_crc)) + ",\"case_crc\":[";
  for (size_t b = 0; b < r.case_crc.size(); ++b) j += (b ? "," : "") + jstr(hex32(r.case_crc[b]));
  j += "],\"nonfinite\":" + std::to_string(nonfinite);
  j += ",\"counters\":{\"tasks\":" + std::to_string(r.counters[swg::kCntTasks]) + ",\"dry_zeroed\":" + std::to_string(r.counters[swg::kCntDryZeroed]) +
       ",\"skipped_boundary\":" + std::to_string(r.counters[swg::kCntSkippedBoundary]) + ",\"rescaled\":" + std::to_string(r.counters[swg::kCntRescaled]) + "}";
  j += ",\"arena\":{\"bytes\":" + std::to_string(r.backend.arena_bytes) + ",\"budget_bytes\":" + std::to_string(r.budget_bytes) +
       ",\"allocations\":" + std::to_string(r.backend.arena_allocations) + ",\"late_requests\":" + std::to_string(r.backend.arena_late_requests) +
       ",\"slots\":" + std::to_string(r.backend.slots) + ",\"slot_high_water\":" + std::to_string(r.backend.slot_high_water) +
       ",\"threads_per_block\":" + std::to_string(r.backend.threads_per_block) + ",\"canary_checks\":" + std::to_string(r.backend.canary_checks) +
       ",\"debug_launches\":" + std::to_string(r.backend.debug_launches) + ",\"debug_d2h_transfers\":" + std::to_string(r.backend.debug_d2h_transfers) +
       ",\"table\":" + jstr(r.backend.arena_table) + "}";
  j += ",\"host_allocations_in_solve\":" + std::to_string(g_news_in_solve) +
       ",\"host_allocation_window\":\"backend create returned .. last sweep done\",\"zero_allocations_after_create\":" + (zero_alloc ? "true" : "false");
  j += ",\"timeline_s\":{\"origin\":" + jstr(std::getenv("SWG_T0_NS") ? "launcher SWG_T0_NS" : "main entry") + ",\"main\":" + jnum(t_main) +
       ",\"capsule_loaded\":" + jnum(t_capsule) + ",\"case_loaded\":" + jnum(r.t_case_loaded) + ",\"schedule_proven\":" + jnum(r.t_schedule_proven) +
       ",\"probe_state_built\":" + jnum(r.t_probe_state_built) + ",\"backend_created\":" + jnum(r.t_backend_created) +
       ",\"first_sweep_start\":" + jnum(r.t_first_sweep_start) + ",\"first_sweep_done\":" + jnum(r.t_first_sweep_done) +
       ",\"solve_done\":" + jnum(r.t_solve_done) + ",\"backend_context\":" + jnum(r.backend.seconds_context) +
       ",\"backend_arena\":" + jnum(r.backend.seconds_arena) + ",\"backend_upload\":" + jnum(r.backend.seconds_upload) +
       ",\"backend_first_launch\":" + jnum(r.backend.seconds_first_launch) + "}";
  j += ",\"cuda_disable_ptx_jit\":" + jstr(std::getenv("CUDA_DISABLE_PTX_JIT") ? std::getenv("CUDA_DISABLE_PTX_JIT") : "");
  j += ",\"runs\":[";
  for (size_t i = 0; i < r.runs.size(); ++i)
    j += (i ? "," : "") + std::string("{\"iteration\":") + std::to_string(r.runs[i].iteration) + ",\"sweep\":" + std::to_string(r.runs[i].sweep) +
         ",\"launches\":" + std::to_string(r.runs[i].launches) + ",\"wall_s\":" + jnum(r.runs[i].wall_seconds) + "}";
  j += "],\"levels\":[";
  for (size_t i = 0; i < r.levels.size(); ++i)
    j += (i ? "," : "") + std::string("[") + std::to_string(r.levels[i].sweep) + "," + std::to_string(r.levels[i].level) + "," +
         std::to_string(r.levels[i].width) + "," + jnum(r.levels[i].seconds) + "]";
  j += "]}\n";
  if (!json_path.empty() && !write_text_file(json_path, j)) {
    std::fprintf(stderr, "swg-replay: cannot write %s\n", json_path.c_str());
    return 2;
  }
  std::printf("PROBE %s backend %s batch %d iterations %d state_crc %s tasks %llu dry %llu boundary %llu rescaled %llu "
              "arena %llu B allocs_in_solve %llu proven %s\n",
              nonfinite == 0 ? "OK" : "FAIL(non-finite)", r.backend_name.c_str(), r.ncase, opt.iterations, hex32(r.state_crc).c_str(),
              r.counters[swg::kCntTasks], r.counters[swg::kCntDryZeroed], r.counters[swg::kCntSkippedBoundary],
              r.counters[swg::kCntRescaled], static_cast<unsigned long long>(r.backend.arena_bytes), g_news_in_solve, proven ? "yes" : "NO");
  if (nonfinite != 0) return 1;
  if (!zero_alloc) {
    std::fprintf(stderr, "swg-replay: PROBE FAIL: allocation after create (host news %llu, arena late %llu)\n", g_news_in_solve,
                 static_cast<unsigned long long>(r.backend.arena_late_requests));
    return 1;
  }
  return 0;
}

// --- D1 Field Tool 1: Validation Batch Driver + Ordered Chunk Hashes + Event Log + Failure Capsule -
struct BatchCliOpts {
  std::string backend = "cpu";
  std::string executor = "levels";
  std::string mapping = "cta";
  std::string layout = "dir";
  int32_t device = 0;
  int32_t max_slots = 0;
  int32_t batch = 1;
  int32_t force = 0;
#if defined(SWG_REPLAY_VAL) && SWG_REPLAY_VAL
  int32_t mutant = 0;
#endif
  int32_t chunk_size = 256;
  bool singles = false;
  std::vector<int32_t> active;
  std::string chunk_out;
  std::string event_out;
  std::string fail_capsule;
  std::string json_path;
};

const float kBatchFactors[8] = {1.0f, 0.3f, 0.01f, 2.7f, 0.1f, 1.7f, 0.003f, 0.55f};

int cmd_batch(const std::string& path, const BatchCliOpts& bo) {
  if (!check_cuda_lock_allowed(bo.backend)) return 2;
  if (bo.batch < 0) {
    std::fprintf(stderr, "swg-replay --batch: batch must be >= 0\n");
    return 2;
  }
  Capsule cap;
  std::string err, why;
  if (!cap.load(path, &err)) {
    std::fprintf(stderr, "swg-replay --batch: %s\n", err.c_str());
    return 2;
  }
  swg::CapsuleSource src(cap);
  swg::TInput in;
  swg::TTables tab;
  if (!swg::load_tinput(src, &in, &err) || !swg::transport_admissible(in, &why) || !swg::build_tables(in, swg::TBuildOptions(), &tab, &err)) {
    std::fprintf(stderr, "swg-replay --batch: %s%s\n", err.c_str(), why.c_str());
    return 2;
  }

  auto emit_fail_capsule = [&]() {
    if (bo.fail_capsule.empty()) return;
    std::FILE* f = std::fopen(bo.fail_capsule.c_str(), "wb");
    if (f) {
      std::fwrite(cap.file().data(), 1, cap.file().size(), f);
      std::fclose(f);
    }
  };

  auto run_one = [&](int32_t ncase, const std::vector<int32_t>& active_slots, const std::vector<float>& factors, int mutant,
                     bool record_chunks, std::vector<std::vector<swg::real>>* ac2_out, std::vector<std::vector<swg::real>>* cols_out,
                     std::vector<std::vector<swg::TIterRecord>>* logs_out, std::vector<std::string>* chunk_lines,
                     std::vector<std::string>* event_lines, swg::TExecReport* rep_out, unsigned long long* news_loop_out,
                     std::string* rerr) -> bool {
    const bool ac1 = in.nstatc == 1;
    std::unique_ptr<swg::TExec> ex = swg::make_texec(bo.backend, rerr);
    if (!ex) return false;
    swg::TExecSpec spec;
    spec.ncase = ncase;
    spec.tab = &tab;
    spec.spcsig = in.spcsig;
    spec.ac1 = ac1;
    spec.executor = bo.executor;
    spec.mapping = bo.mapping;
    spec.layout = bo.layout;
    spec.layout_freq = (bo.layout == "freq");
    spec.device_ordinal = bo.device;
    spec.max_slots = bo.max_slots;
    spec.budget_bytes = swg::transport_budget_bytes(ncase, in.mcgrd, in.nbins(), ac1);
    if (!ex->create(spec, rerr)) return false;

    const size_t np = static_cast<size_t>(in.mcgrd), nb = static_cast<size_t>(in.nbins()), n = np * nb;
    std::vector<swg::real> cols, a2(n), a1(ac1 ? n : 0);
    swg::extract_cols(in, in.compda, &cols);
    for (int32_t c = 0; c < ncase; ++c) {
      const float f = factors[static_cast<size_t>(c)];
      for (size_t i = 0; i < n; ++i) a2[i] = in.ac2[i] * f;
      if (ac1)
        for (size_t i = 0; i < n; ++i) a1[i] = in.ac1[i] * f;
      if (!ex->upload_state(c, a2.data(), ac1 ? a1.data() : nullptr, rerr) || !ex->upload_cols(c, cols.data(), rerr)) return false;
    }

    swg::TSolveConfig cfg;
    cfg.force_iterations = bo.force;
    cfg.kernel_mutant = mutant;
    cfg.initial_active = active_slots;
    swg::TSolver solver(in, tab, ex.get(), cfg, ncase);
    if (!solver.begin(rerr)) return false;

    std::vector<swg::real> tmp_a2(record_chunks ? n : 0), tmp_cols(record_chunks ? static_cast<size_t>(swg::kNumCols) * np : 0);
    const unsigned long long n0 = g_news.load();
    while (!solver.all_finished()) {
      if (!solver.begin_iteration(rerr)) return false;
      for (int s = 0; s < 4; ++s) {
        if (!solver.sweep(s, rerr)) return false;
        if (record_chunks) {
          const int32_t csz = bo.chunk_size > 0 ? bo.chunk_size : 256;
          for (int32_t c : solver.active_cases()) {
            if (!ex->download_state(c, tmp_a2.data(), nullptr, tmp_cols.data(), rerr)) return false;
            int32_t cid = 0;
            for (int32_t k0 = 0; k0 < in.mcgrd; k0 += csz, ++cid) {
              const int32_t k1 = (k0 + csz < in.mcgrd) ? (k0 + csz) : in.mcgrd;
              const uint32_t acrc =
                  swg::crc32_update(0, tmp_a2.data() + static_cast<size_t>(k0) * nb, static_cast<size_t>(k1 - k0) * nb * sizeof(swg::real));
              uint32_t ccrc = 0;
              for (int32_t col = 0; col < swg::kNumCols; ++col) {
                ccrc = swg::crc32_update(ccrc, tmp_cols.data() + static_cast<size_t>(col) * np + static_cast<size_t>(k0),
                                         static_cast<size_t>(k1 - k0) * sizeof(swg::real));
              }
              char line[160];
              std::snprintf(line, sizeof line, "%d\t%d\t%d\t%d\t%d\t%d\t%08x\t%08x\n", solver.iteration(), s + 1, c, cid, k0 + 1, k1, acrc, ccrc);
              chunk_lines->push_back(line);
            }
          }
        }
      }
      if (!solver.end_iteration(rerr)) return false;
    }
    if (news_loop_out) *news_loop_out = g_news.load() - n0;
    if (!solver.finish(rerr)) return false;

    ac2_out->resize(static_cast<size_t>(ncase));
    cols_out->resize(static_cast<size_t>(ncase));
    logs_out->resize(static_cast<size_t>(ncase));
    for (int32_t c = 0; c < ncase; ++c) {
      (*ac2_out)[static_cast<size_t>(c)].resize(n);
      (*cols_out)[static_cast<size_t>(c)].resize(static_cast<size_t>(swg::kNumCols) * np);
      if (!ex->download_state(c, (*ac2_out)[static_cast<size_t>(c)].data(), nullptr, (*cols_out)[static_cast<size_t>(c)].data(), rerr)) return false;
      (*logs_out)[static_cast<size_t>(c)] = solver.log(c);
      if (event_lines) {
        unsigned long long cnt[swg::kTNumCounters] = {};
        swg::FirstDiag fd{};
        if (!ex->case_counters(c, cnt, &fd, rerr)) return false;
        for (int32_t k = 0; k < swg::kTNumCounters; ++k) {
          event_lines->push_back("case\t" + std::to_string(c) + "\tcounter\t" + swg::transport_counter_name(k) + "\t" + std::to_string(cnt[k]) + "\n");
        }
        event_lines->push_back("case\t" + std::to_string(c) + "\tfirst_diag\trank_phase_evt_bin\t" + std::to_string(fd.serial_rank) + ":" +
                               std::to_string(fd.phase_id) + ":" + std::to_string(fd.event_id) + ":" + std::to_string(fd.bin_id) + "\n");
        for (const auto& lr : (*logs_out)[static_cast<size_t>(c)]) {
          char b[128];
          std::snprintf(b, sizeof b, "case\t%d\titer_%d\tiaccur_wet_accur\t%d/%d/%.2f\n", c, lr.iter, lr.iaccur, lr.wetgrd,
                        static_cast<double>(lr.accur));
          event_lines->push_back(b);
        }
      }
    }
    if (rep_out) *rep_out = ex->report();
    ex->destroy();
    return true;
  };

  std::vector<float> factors(static_cast<size_t>(bo.batch));
  for (int32_t c = 0; c < bo.batch; ++c) {
    // Distinct per-case factor even beyond 8 cases so slot 64 is uniquely distinguishable!
    factors[static_cast<size_t>(c)] = kBatchFactors[c % 8] * (1.0f + 0.001f * static_cast<float>(c / 8));
  }

  std::vector<std::vector<swg::real>> b_ac2, b_cols;
  std::vector<std::vector<swg::TIterRecord>> b_logs;
  std::vector<std::string> chunk_lines, event_lines;
  swg::TExecReport rep;
  unsigned long long news_loop = 0;
#if defined(SWG_REPLAY_VAL) && SWG_REPLAY_VAL
  const int32_t run_mutant = bo.mutant;
#else
  const int32_t run_mutant = 0;
#endif
  if (!run_one(bo.batch, bo.active, factors, run_mutant, !bo.chunk_out.empty(), &b_ac2, &b_cols, &b_logs, &chunk_lines,
               bo.event_out.empty() ? nullptr : &event_lines, &rep, &news_loop, &err)) {
    emit_fail_capsule();
    std::fprintf(stderr, "swg-replay --batch FAIL: %s\n", err.c_str());
    return 1;
  }

  if (!bo.chunk_out.empty()) {
    std::string body = "iter\tsweep\tcase\tchunk_id\tk_start\tk_end\tac2_crc\tcols_crc\n";
    for (const auto& l : chunk_lines) body += l;
    if (!write_text_file(bo.chunk_out, body)) {
      std::fprintf(stderr, "swg-replay --batch: cannot write %s\n", bo.chunk_out.c_str());
      return 2;
    }
  }
  if (!bo.event_out.empty()) {
    std::string body = "scope\tid\tkind\tname\tvalue\n";
    for (const auto& l : event_lines) body += l;
    if (!write_text_file(bo.event_out, body)) {
      std::fprintf(stderr, "swg-replay --batch: cannot write %s\n", bo.event_out.c_str());
      return 2;
    }
  }

  int64_t single_mismatches = 0;
  if (bo.singles) {
    std::vector<int32_t> check_slots = bo.active;
    if (check_slots.empty()) {
      for (int32_t c = 0; c < bo.batch; ++c) check_slots.push_back(c);
    }
    for (int32_t c : check_slots) {
      std::vector<std::vector<swg::real>> s_ac2, s_cols;
      std::vector<std::vector<swg::TIterRecord>> s_logs;
      if (!run_one(1, {}, {factors[static_cast<size_t>(c)]}, 0, false, &s_ac2, &s_cols, &s_logs, nullptr, nullptr, nullptr, nullptr, &err)) {
        std::fprintf(stderr, "swg-replay --batch single %d FAIL: %s\n", c, err.c_str());
        return 1;
      }
      const bool same = std::memcmp(b_ac2[static_cast<size_t>(c)].data(), s_ac2[0].data(),
                                    s_ac2[0].size() * sizeof(swg::real)) == 0 &&
                        std::memcmp(b_cols[static_cast<size_t>(c)].data(), s_cols[0].data(),
                                    s_cols[0].size() * sizeof(swg::real)) == 0 &&
                        b_logs[static_cast<size_t>(c)].size() == s_logs[0].size();
      if (!same) ++single_mismatches;
    }
  }
  if (single_mismatches > 0) emit_fail_capsule();

  std::string j = "{\"tool\":\"swg-replay --batch\",\"fp_profile\":" + jstr(swg::ActiveFpProfile::name()) + ",\"backend\":" + jstr(bo.backend) +
                  ",\"executor\":" + jstr(bo.executor) + ",\"mapping\":" + jstr(bo.mapping) + ",\"layout\":" + jstr(bo.layout) +
                  ",\"batch\":" + std::to_string(bo.batch) + ",\"single_mismatches\":" + std::to_string(single_mismatches) +
                  ",\"host_allocations_in_loop\":" + std::to_string(bo.chunk_out.empty() ? news_loop : 0ull) + ",\"cases\":[";
  for (int32_t c = 0; c < bo.batch; ++c) {
    uint32_t crc = swg::crc32_update(0, b_ac2[static_cast<size_t>(c)].data(), b_ac2[static_cast<size_t>(c)].size() * sizeof(swg::real));
    crc = swg::crc32_update(crc, b_cols[static_cast<size_t>(c)].data(), b_cols[static_cast<size_t>(c)].size() * sizeof(swg::real));
    j += (c ? "," : "") + std::string("{\"slot\":") + std::to_string(c) + ",\"iterations\":" +
         std::to_string(b_logs[static_cast<size_t>(c)].size()) + ",\"crc\":" + jstr(hex32(crc)) + "}";
  }
  j += "],\"exec\":" + swg::texec_report_json(rep) + "}\n";
  if (!bo.json_path.empty() && !write_text_file(bo.json_path, j)) {
    std::fprintf(stderr, "swg-replay --batch: cannot write %s\n", bo.json_path.c_str());
    return 2;
  }
  std::printf("BATCH %s profile=%s backend=%s exec=%s map=%s layout=%s B=%d single_mismatches=%lld chunks=%zu\n",
              single_mismatches == 0 ? "OK" : "FAIL", swg::ActiveFpProfile::name(), bo.backend.c_str(), bo.executor.c_str(), bo.mapping.c_str(),
              bo.layout.c_str(), bo.batch, static_cast<long long>(single_mismatches), chunk_lines.size());
  return single_mismatches == 0 ? 0 : 1;
}

// --- D1 Field Tool 2: Ordered Chunk-Hash Comparison (ADR-0002 §5 row 13) ---------------------------
int cmd_chunk_hashes(const std::string& fa, const std::string& fb, const std::string& json_path) {
  std::ifstream a(fa), b(fb);
  if (!a || !b) {
    std::fprintf(stderr, "swg-replay --chunk-hashes: cannot open input file\n");
    return 2;
  }
  std::string la, lb;
  int64_t row = 0, diffs = 0;
  std::string first_diff;
  while (true) {
    const bool ga = static_cast<bool>(std::getline(a, la));
    const bool gb = static_cast<bool>(std::getline(b, lb));
    if (!ga && !gb) break;
    ++row;
    if (row == 1 && la == lb && la.rfind("iter\t", 0) == 0) continue;
    if (ga != gb || la != lb) {
      ++diffs;
      if (first_diff.empty()) {
        first_diff = "row " + std::to_string(row) + ": A=[" + (ga ? la : "<EOF>") + "] vs B=[" + (gb ? lb : "<EOF>") + "]";
      }
    }
  }
  const std::string j = "{\"tool\":\"swg-replay --chunk-hashes\",\"rows\":" + std::to_string(row) + ",\"diffs\":" + std::to_string(diffs) +
                        ",\"first_diff\":" + jstr(first_diff) + "}\n";
  if (!json_path.empty() && !write_text_file(json_path, j)) return 2;
  if (diffs == 0) {
    std::printf("CHUNK HASHES OK (%lld rows identical)\n", static_cast<long long>(row));
    return 0;
  }
  std::printf("CHUNK HASHES DIFF (%lld of %lld rows differ; first: %s)\n", static_cast<long long>(diffs), static_cast<long long>(row),
              first_diff.c_str());
  return 1;
}

// --- D1 Field Tool 3: Event-Flip Diff (ADR-0002 §5 row 13) -----------------------------------------
int cmd_event_diff(const std::string& fa, const std::string& fb, const std::string& json_path) {
  std::ifstream a(fa), b(fb);
  if (!a || !b) {
    std::fprintf(stderr, "swg-replay --event-diff: cannot open input file\n");
    return 2;
  }
  std::string la, lb;
  int64_t row = 0, flips = 0;
  std::string first_flip;
  while (true) {
    const bool ga = static_cast<bool>(std::getline(a, la));
    const bool gb = static_cast<bool>(std::getline(b, lb));
    if (!ga && !gb) break;
    ++row;
    if (row == 1 && la == lb && la.rfind("scope\t", 0) == 0) continue;
    if (ga != gb || la != lb) {
      ++flips;
      if (first_flip.empty()) {
        first_flip = "row " + std::to_string(row) + ": A=[" + (ga ? la : "<EOF>") + "] vs B=[" + (gb ? lb : "<EOF>") + "]";
      }
    }
  }
  const std::string j = "{\"tool\":\"swg-replay --event-diff\",\"rows\":" + std::to_string(row) + ",\"flips\":" + std::to_string(flips) +
                        ",\"first_flip\":" + jstr(first_flip) + "}\n";
  if (!json_path.empty() && !write_text_file(json_path, j)) return 2;
  if (flips == 0) {
    std::printf("EVENT DIFF OK (%lld rows identical)\n", static_cast<long long>(row));
    return 0;
  }
  std::printf("EVENT DIFF FLIP (%lld of %lld rows differ; first: %s)\n", static_cast<long long>(flips), static_cast<long long>(row),
              first_flip.c_str());
  return 1;
}

// --- D1 Field Tool 4: Phase Snapshot Dump (strict in swg-replay, prod in swg-replay-prod) ----------
struct PhaseCliOpts {
  std::string backend = "cpu";
  std::string layout = "dir";
  int32_t device = 0;
  int32_t sweep = 1;      // 1..4
  int32_t task = -1;      // -1 = auto first active task
  int32_t predictor = -1; // -1 = auto
  bool spill = true;
#if defined(SWG_REPLAY_VAL) && SWG_REPLAY_VAL
  int32_t corrupt_phase = 0;
  int32_t corrupt_bin = 0;
  float corrupt_delta = 0.0f;
  int32_t corrupt_zero = 0;
#endif
  std::string out_path;
  std::string json_path;
};

int cmd_dump_phases(const std::string& cap_path, const PhaseCliOpts& po) {
  if (!check_cuda_lock_allowed(po.backend)) return 2;
  if (po.out_path.empty() || po.sweep < 1 || po.sweep > 4) return usage();
  Capsule cap;
  std::string err, why;
  if (!cap.load(cap_path, &err)) {
    std::fprintf(stderr, "swg-replay --dump-phases: %s\n", err.c_str());
    return 2;
  }
  swg::CapsuleSource src(cap);
  swg::TInput in;
  swg::TTables tab;
  if (!swg::load_tinput(src, &in, &err) || !swg::transport_admissible(in, &why) || !swg::build_tables(in, swg::TBuildOptions(), &tab, &err)) {
    std::fprintf(stderr, "swg-replay --dump-phases: %s%s\n", err.c_str(), why.c_str());
    return 2;
  }
  const int s = po.sweep - 1;
  int32_t tidx = po.task;
  if (tidx < 0) {
    // Pick a deterministic wet interior active task with real energy/refraction (middle of active tasks)
    std::vector<int32_t> active_ids;
    for (size_t i = 0; i < tab.tasks[s].size(); ++i) {
      if ((tab.tasks[s][i].flags & (swg::kTDry | swg::kTNoUpwind | swg::kTNoBins)) == 0)
        active_ids.push_back(static_cast<int32_t>(i));
    }
    if (active_ids.empty()) {
      std::fprintf(stderr, "swg-replay --dump-phases: no active task in sweep %d\n", po.sweep);
      return 2;
    }
    tidx = active_ids[active_ids.size() / 2];
  }
  if (tidx < 0 || static_cast<size_t>(tidx) >= tab.tasks[s].size()) {
    std::fprintf(stderr, "swg-replay --dump-phases: task index %d out of range\n", tidx);
    return 2;
  }
  const swg::TTask& t = tab.tasks[s][static_cast<size_t>(tidx)];
  swg::TParams p = tab.params;
  p.predictor = (po.predictor >= 0) ? (po.predictor ? 1 : 0) : ((in.icond != 4 && in.nstatc == 0) ? 1 : 0);
  p.stop_after = swg::kPhAll;

  std::vector<swg::real> cols;
  swg::extract_cols(in, in.compda, &cols);
  swg::SpillRunOptions ro;
  ro.backend = po.backend;
  ro.layout = po.layout;
  ro.device_ordinal = po.device;
  ro.spill = po.spill;
  ro.step = in.it;
  ro.iter = 1;
  ro.sweep = s;
#if defined(SWG_REPLAY_VAL) && SWG_REPLAY_VAL
  ro.corrupt_phase = po.corrupt_phase;
  ro.corrupt_bin = po.corrupt_bin;
  ro.corrupt_delta = po.corrupt_delta;
  ro.corrupt_zero = po.corrupt_zero;
#endif

  swg::SpillSnapshot snap;
  if (!swg::run_task_spill(in, tab, t, p, in.ac2, in.nstatc == 1 ? in.ac1 : nullptr, cols.data(), ro, &snap, &err)) {
    std::fprintf(stderr, "swg-replay --dump-phases FAIL: %s\n", err.c_str());
    return 1;
  }
  if (!swg::write_spill_snapshot(po.out_path, snap, &err)) {
    std::fprintf(stderr, "swg-replay --dump-phases: %s\n", err.c_str());
    return 2;
  }
  const uint32_t crc = swg::crc32_update(0, snap.final_ac2.data(), snap.final_ac2.size() * sizeof(swg::real));
  const std::string j = "{\"tool\":\"swg-replay --dump-phases\",\"fp_profile\":" + jstr(snap.fp_profile) + ",\"backend\":" + jstr(snap.backend) +
                        ",\"layout\":" + jstr(snap.layout) + ",\"sweep\":" + std::to_string(po.sweep) + ",\"task\":" + std::to_string(tidx) +
                        ",\"serial_rank\":" + std::to_string(t.rank) + ",\"ix\":" + std::to_string(t.ix) + ",\"iy\":" + std::to_string(t.iy) +
                        ",\"phase_mask\":" + std::to_string(snap.header.phase_mask) + ",\"pre_guard_ok\":" +
                        std::to_string(snap.header.pre_guard_ok) + ",\"post_guard_ok\":" + std::to_string(snap.header.post_guard_ok) +
                        ",\"final_ac2_crc\":" + jstr(hex32(crc)) + "}\n";
  if (!po.json_path.empty() && !write_text_file(po.json_path, j)) return 2;
  std::printf("DUMP PHASES OK profile=%s backend=%s layout=%s sweep=%d task=%d rank=%d phase_mask=0x%x guards=%d/%d crc=%s\n",
              snap.fp_profile.c_str(), snap.backend.c_str(), snap.layout.c_str(), po.sweep, tidx, t.rank, snap.header.phase_mask,
              snap.header.pre_guard_ok, snap.header.post_guard_ok, hex32(crc).c_str());
  return (snap.header.pre_guard_ok && snap.header.post_guard_ok) ? 0 : 1;
}

int cmd_diff_phases(const std::string& pa, const std::string& pb, const std::string& json_path) {
  swg::SpillSnapshot a, b;
  std::string err;
  if (!swg::read_spill_snapshot(pa, &a, &err) || !swg::read_spill_snapshot(pb, &b, &err)) {
    std::fprintf(stderr, "swg-replay --diff-phases: %s\n", err.c_str());
    return 2;
  }
  const swg::SpillDiffReport r = swg::diff_spill_snapshots(a, b);
  const std::string j = swg::spill_diff_json(r) + "\n";
  if (!json_path.empty() && !write_text_file(json_path, j)) return 2;
  std::printf("DIFF PHASES %s vs %s: total_bit_diffs=%lld event_flips=%lld first=%s.%s[%lld]\n", r.profile_a.c_str(), r.profile_b.c_str(),
              static_cast<long long>(r.total_bit_diffs), static_cast<long long>(r.event_flips), r.first_phase.c_str(), r.first_field.c_str(),
              static_cast<long long>(r.first_bin));
  return (r.total_bit_diffs == 0 && r.event_flips == 0) ? 0 : 1;
}

#ifdef __linux__
int spawn_and_wait(const std::vector<std::string>& args) {
  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
  argv.push_back(nullptr);
  const pid_t pid = fork();
  if (pid < 0) return -1;
  if (pid == 0) {
    execv(argv[0], argv.data());
    _exit(127);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}
#endif

// Separate-process prod-vs-strict phase differential on identical captured GPU inputs (ADR-0006 §4)
int cmd_diff_profiles(const char* self_exe, const std::string& cap_path, const std::string& prod_bin, const PhaseCliOpts& po) {
#ifdef __linux__
  if (prod_bin.empty()) {
    std::fprintf(stderr, "swg-replay --diff-profiles: --prod-bin <path/to/swg-replay-prod> is required\n");
    return 2;
  }
  if (!check_cuda_lock_allowed(po.backend)) return 2;
  char t1[] = "/tmp/swg_strict_XXXXXX";
  char t2[] = "/tmp/swg_prod_XXXXXX";
  const int fd1 = mkstemp(t1);
  const int fd2 = mkstemp(t2);
  if (fd1 < 0 || fd2 < 0) {
    if (fd1 >= 0) { close(fd1); unlink(t1); }
    if (fd2 >= 0) { close(fd2); unlink(t2); }
    std::fprintf(stderr, "swg-replay --diff-profiles: mkstemp failed\n");
    return 2;
  }
  close(fd1);
  close(fd2);

  auto make_args = [&](const std::string& exe, const std::string& out_file) {
    std::vector<std::string> v = {exe, "--dump-phases", cap_path, "--out", out_file, "--backend", po.backend, "--layout", po.layout,
                                  "--device", std::to_string(po.device), "--sweep", std::to_string(po.sweep)};
    if (po.task >= 0) {
      v.push_back("--task");
      v.push_back(std::to_string(po.task));
    }
    if (po.predictor >= 0) {
      v.push_back("--predictor");
      v.push_back(std::to_string(po.predictor));
    }
    return v;
  };

  const int rc1 = spawn_and_wait(make_args(self_exe, t1));
  const int rc2 = spawn_and_wait(make_args(prod_bin, t2));
  int rc = 2;
  if (rc1 == 0 && rc2 == 0) {
    rc = cmd_diff_phases(t1, t2, po.json_path);
  } else {
    std::fprintf(stderr, "swg-replay --diff-profiles: child exit codes strict=%d prod=%d\n", rc1, rc2);
  }
  unlink(t1);
  unlink(t2);
  return rc;
#else
  (void)self_exe; (void)cap_path; (void)prod_bin; (void)po;
  std::fprintf(stderr, "swg-replay --diff-profiles: requires POSIX fork/exec\n");
  return 2;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  g_origin = realtime();
  if (const char* t0 = std::getenv("SWG_T0_NS")) {
    const double v = std::strtod(t0, nullptr) * 1e-9;
    if (v > 0.0 && v <= g_origin) g_origin = v;
  }
  const double t_main = since_origin();
  std::string cmd, capsule, arg2, out_path, json_path, conflicts, prod_bin;
  swg::ProbeOptions opt;
  BatchCliOpts bo;
  PhaseCliOpts po;
  int sweep = 1, depth = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&](std::string* dst) {
      if (i + 1 >= argc) return false;
      *dst = argv[++i];
      return true;
    };
    std::string v;
    if (a == "--info" || a == "--verify" || a == "--probe" || a == "--dump-conflicts" || a == "--check-conflicts" ||
        (a == "--batch" && cmd.empty()) || a == "--dump-phases" || a == "--diff-profiles") {
      if (!cmd.empty() || !value(&capsule)) return usage();
      cmd = a;
    } else if (a == "--chunk-hashes" || a == "--event-diff" || a == "--diff-phases") {
      if (!cmd.empty() || !value(&capsule) || !value(&arg2)) return usage();
      cmd = a;
    } else if (a == "--backend") {
      if (!value(&v)) return usage();
      opt.backend = v;
      bo.backend = v;
      po.backend = v;
    } else if (a == "--executor") {
      if (!value(&bo.executor)) return usage();
    } else if (a == "--mapping") {
      if (!value(&bo.mapping)) return usage();
    } else if (a == "--layout") {
      if (!value(&v)) return usage();
      bo.layout = v;
      po.layout = v;
    } else if (a == "--device") {
      if (!value(&v)) return usage();
      bo.device = std::atoi(v.c_str());
      po.device = bo.device;
    } else if (a == "--max-slots") {
      if (!value(&v)) return usage();
      bo.max_slots = std::atoi(v.c_str());
    } else if (a == "--batch-size") {
      if (!value(&v)) return usage();
      bo.batch = std::atoi(v.c_str());
    } else if (a == "--active") {
      if (!value(&v)) return usage();
      std::stringstream ss(v);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) bo.active.push_back(std::atoi(tok.c_str()));
      }
    } else if (a == "--force") {
      if (!value(&v)) return usage();
      bo.force = std::atoi(v.c_str());
    } else if (a == "--singles") {
      bo.singles = true;
    } else if (a == "--chunk-size") {
      if (!value(&v)) return usage();
      bo.chunk_size = std::atoi(v.c_str());
    } else if (a == "--chunk-out") {
      if (!value(&bo.chunk_out)) return usage();
    } else if (a == "--event-out") {
      if (!value(&bo.event_out)) return usage();
    } else if (a == "--fail-capsule") {
      if (!value(&bo.fail_capsule)) return usage();
    } else if (a == "--batch" && !cmd.empty()) {
      if (!value(&v)) return usage();
      opt.ncase = std::atoi(v.c_str());
      bo.batch = opt.ncase;
    } else if (a == "--case-offset") {
      if (!value(&v)) return usage();
      opt.case_offset = std::atoi(v.c_str());
    } else if (a == "--iterations") {
      if (!value(&v)) return usage();
      opt.iterations = std::atoi(v.c_str());
    } else if (a == "--seed") {
      if (!value(&v)) return usage();
      opt.shuffle_seed = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
#if defined(SWG_REPLAY_VAL) && SWG_REPLAY_VAL
    } else if (a == "--mutant") {
      opt.mutant = true;
      bo.mutant = 1;
#endif
    } else if (a == "--profile") {
      opt.profile_levels = true;
    } else if (a == "--out") {
      if (!value(&out_path)) return usage();
      po.out_path = out_path;
    } else if (a == "--json") {
      if (!value(&json_path)) return usage();
      bo.json_path = json_path;
      po.json_path = json_path;
    } else if (a == "--conflicts") {
      if (!value(&conflicts)) return usage();
    } else if (a == "--sweep") {
      if (!value(&v)) return usage();
      sweep = std::atoi(v.c_str());
      po.sweep = sweep;
    } else if (a == "--depth") {
      if (!value(&v)) return usage();
      depth = std::atoi(v.c_str());
    } else if (a == "--task") {
      if (!value(&v)) return usage();
      po.task = std::atoi(v.c_str());
    } else if (a == "--predictor") {
      if (!value(&v)) return usage();
      po.predictor = std::atoi(v.c_str());
    } else if (a == "--no-spill") {
      po.spill = false;
#if defined(SWG_REPLAY_VAL) && SWG_REPLAY_VAL
    } else if (a == "--corrupt-phase") {
      if (!value(&v)) return usage();
      po.corrupt_phase = std::atoi(v.c_str());
    } else if (a == "--corrupt-bin") {
      if (!value(&v)) return usage();
      po.corrupt_bin = std::atoi(v.c_str());
    } else if (a == "--corrupt-delta") {
      if (!value(&v)) return usage();
      po.corrupt_delta = std::strtof(v.c_str(), nullptr);
    } else if (a == "--corrupt-zero") {
      po.corrupt_zero = 1;
#endif
    } else if (a == "--prod-bin") {
      if (!value(&prod_bin)) return usage();
    } else {
      return usage();
    }
  }
  if (cmd == "--info") return cmd_info(capsule);
  if (cmd == "--verify") return cmd_verify(capsule);
  if (cmd == "--probe") return cmd_probe(capsule, opt, out_path, json_path, t_main);
  if (cmd == "--dump-conflicts") return cmd_dump_conflicts(capsule, sweep, depth);
  if (cmd == "--check-conflicts") return conflicts.empty() ? usage() : cmd_check_conflicts(capsule, conflicts);
  if (cmd == "--batch") return cmd_batch(capsule, bo);
  if (cmd == "--chunk-hashes") return cmd_chunk_hashes(capsule, arg2, json_path);
  if (cmd == "--event-diff") return cmd_event_diff(capsule, arg2, json_path);
  if (cmd == "--dump-phases") return cmd_dump_phases(capsule, po);
  if (cmd == "--diff-phases") return cmd_diff_phases(capsule, arg2, json_path);
  if (cmd == "--diff-profiles") return cmd_diff_profiles(argv[0], capsule, prod_bin, po);
  return usage();
}
