#include "abi/tsession.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <random>
#ifdef __linux__
#include <sys/random.h>
#endif

#include "abi/hooks.h"
#include "point/tlockstep.h"

// defined only by test binaries that count operator new (tests/m1a/m1a_admit.cpp)
extern "C" unsigned long long swg_heap_news() __attribute__((weak));

namespace swg {
namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
std::string num(double v) {
  char b[40];
  std::snprintf(b, sizeof b, "%.6f", v);
  return b;
}
std::string esc(const std::string& s) {
  std::string o;
  for (char ch : s) {
    if (ch == '"' || ch == '\\') o += '\\';
    if (ch == '\n') {
      o += "\\n";
      continue;
    }
    o += ch;
  }
  return o;
}

template <class T>
bool same_vec(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// Are the frozen tables of two epochs identical? (checked by epoch_key AND payload bytes)
bool same_tables(const TTables& a, const TTables& b) {
  if (a.npoint != b.npoint || a.msc != b.msc || a.mdc != b.mdc || a.max_width != b.max_width) return false;
  for (int s = 0; s < 4; ++s)
    if (a.epoch_key[s] != b.epoch_key[s]) return false;
  if (!same_vec(a.kwave, b.kwave) || !same_vec(a.cgo, b.cgo) || !same_vec(a.sinh2, b.sinh2) || !same_vec(a.sigpow, b.sigpow) ||
      !same_vec(a.ecos, b.ecos) || !same_vec(a.esin, b.esin))
    return false;
  for (int s = 0; s < 4; ++s)
    if (!same_vec(a.level_geom[s], b.level_geom[s]) || !same_vec(a.level_state[s], b.level_state[s]) ||
        !same_vec(a.sched[s].level_ptr, b.sched[s].level_ptr))
      return false;
  return true;
}

ValidationHooksFn g_hooks_fn = nullptr;  // set only when hooks_validation.cpp is linked

bool os_random_u64(uint64_t* out) {
#ifdef __linux__
  unsigned char* p = reinterpret_cast<unsigned char*>(out);
  size_t got = 0;
  while (got < sizeof(*out)) {
    const ssize_t n = getrandom(p + got, sizeof(*out) - got, 0);
    if (n > 0) {
      got += static_cast<size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      break;
    }
  }
  if (got == sizeof(*out)) return true;
#endif
  try {
    std::random_device rd;
    *out = (static_cast<uint64_t>(rd()) << 32) | static_cast<uint64_t>(rd());
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace

// Independent unpredictable 63-bit positive token from OS randomness (third-pass critic A: never a
// sequential counter; retries on 0 or collision with any prior token issued in this process; fails
// closed to 0 -> fresh upload if OS entropy is unavailable). Caller holds mu_.
int64_t TransportSession::new_state_token() {
  for (int attempt = 0; attempt < 64; ++attempt) {
    uint64_t r = 0;
    if (!os_random_u64(&r)) return 0;
    const int64_t tok = static_cast<int64_t>(r & 0x7FFFFFFFFFFFFFFFull);
    if (tok != 0 && issued_tokens_.insert(tok).second) return tok;
  }
  return 0;
}

void set_validation_hooks(ValidationHooksFn fn) { g_hooks_fn = fn; }
bool validation_hooks(ValidationHooks* out) {
  if (!g_hooks_fn) return false;
  g_hooks_fn(out);
  return true;
}

// Backend of the transport / coastal slice (M1_PROMOTE_DECISION §6d, lane m2-post29-debt). The production objects never
// read the environment: the override comes only from the validation hooks provider (src/abi/hooks_validation.cpp reads
// SWG_BACKEND into ValidationHooks::m1pos_backend, the same field M1PosSession uses). A release target has no provider,
// so the build default holds: cuda when compiled in, else cpu. A validation override must name a backend of this build.
bool transport_backend_choice(const ValidationHooks& vh, bool have_cuda, std::string* backend, std::string* why) {
  const std::string b = vh.m1pos_backend.empty() ? std::string(have_cuda ? "cuda" : "cpu") : vh.m1pos_backend;
  if (b != "cpu" && b != "cuda") {
    if (why) *why = "validation hook: transport backend must be cpu or cuda, got '" + b + "'";
    return false;
  }
  if (b == "cuda" && !have_cuda) {
    if (why) *why = "validation hook: transport backend cuda but this build has no cuda backend";
    return false;
  }
  *backend = b;
  return true;
}

TransportSession& TransportSession::get() {
  static TransportSession s;
  return s;
}

void TransportSession::drop() {
  have_state_ = false;
  synced_ = false;
  token_eligible_ = false;
  chain_token_ = 0;
  pred_attested_ = false;
  solver_.reset();
}

void TransportSession::expire_token() {
  std::lock_guard<std::mutex> lock(mu_);
  chain_token_ = 0;
  token_eligible_ = false;
}

void TransportSession::not_on_device(const void* owner) {
  std::lock_guard<std::mutex> lock(mu_);
  chain_token_ = 0;  // a solve was announced: the last token names no predecessor any more
  token_eligible_ = false;
  if (owner_ && owner_ != owner) return;  // another handle's solve is pending: its result stays
  owner_ = nullptr;
  have_input_ = false;
  drop();
}

void TransportSession::release(const void* owner) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ != owner) return;
  owner_ = nullptr;
  have_input_ = false;
  token_eligible_ = false;
  solver_.reset();  // borrowed host pointers end with the handle
  // Opt-in handoff (third-pass critic A): if the caller never requested a handoff token via
  // swg_state_token() before destroying the handle, drop the device state so the next solve uploads.
  if (!synced_ || chain_token_ == 0) drop();
}

bool TransportSession::admit(const void* owner, const EntrySource& src, int64_t predecessor, std::string* why, bool* busy) {
  std::lock_guard<std::mutex> lock(mu_);
  if (busy) *busy = false;
  // The token of the last handed-over state is valid for this one announcement only, whoever makes it
  // and however it ends: any other solve in between breaks the chain (the next solve uploads).
  const bool attested = predecessor != 0 && predecessor == chain_token_;
  chain_token_ = 0;
  token_eligible_ = false;
  if (owner_ && owner_ != owner) {
    // ADR-0002 row 1: one live solve; nothing of the owner's pending solve is touched
    if (busy) *busy = true;
    if (why) *why = "busy: another live handle owns the device solve (one live solve per process until per-handle solves exist)";
    return false;
  }
  owner_ = nullptr;
  have_input_ = false;
  pred_attested_ = false;
  solver_.reset();
  in_ = TInput();
  std::string err;
  if (!load_tinput(src, &in_, &err)) {
    if (why) *why = "transport slice: " + err;
    return false;
  }
  coastal_ = false;
  if (!transport_admissible(in_, why)) {
    // lane m1b-coastal-core: a deck with coastal sources goes to the coastal predicate (src/point/coastal_case.h);
    // the transport reason stands for every other deck
    if (in_.ibot == 0 && in_.isurf == 0 && in_.iquad == 0) return false;
    cin_ = CInput();
    if (!load_cinput(src, &cin_, &err)) {
      if (why) *why = "coastal slice: " + err;
      return false;
    }
    std::string why_c;
    if (!coastal_admissible(cin_, &why_c)) {
      if (why) *why = "coastal slice: " + why_c;
      return false;
    }
    in_ = cin_.t;
    coastal_ = true;
  }
  {
    ValidationHooks vh;
    validation_hooks(&vh);
    std::string backend;
    if (!transport_backend_choice(vh, have_texec_cuda(), &backend, why)) return false;
  }
  have_input_ = true;
  owner_ = owner;
  pred_attested_ = attested;
  return true;
}

bool TransportSession::solve(const void* owner, int64_t dispatch, TransportOutcome* out) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ != owner) {
    out->solved = false;
    out->why = "transport session: this handle does not own the pending solve";
    return false;  // the owner's state is not touched
  }
  auto abandon = [&](const std::string& why) {
    out->solved = false;
    out->why = why;
    exec_.reset();  // never reuse a potentially poisoned executor after an abandoned solve
    drop();
    return false;
  };
  if (!have_input_) return abandon("transport session: no admitted input");
  const double t0 = now();
  // ---- validation hooks (each is named in the run record; defaults in a release target: abi/hooks.h)
  ValidationHooks vh;
  validation_hooks(&vh);
  std::string backend, bwhy;
  if (!transport_backend_choice(vh, have_texec_cuda(), &backend, &bwhy)) return abandon(bwhy);
  out->backend = backend;
  std::string hooks;
  auto hook = [&](const std::string& h) { hooks += (hooks.empty() ? "\"" : ",\"") + h + "\""; };
  TBuildOptions bopt;
  TSolveConfig cfg;
  bool skip_ac1 = false, skip_scatter = false;
  int32_t cmut = kCMutNone;
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
  const std::string mutant = vh.mutant;
  if (!mutant.empty()) {
    hook("mutant-" + mutant);
    if (mutant == "bsbt") cfg.kernel_mutant = kMutBsbtCoef;
    else if (mutant == "early-task") bopt.mutant_early_task = bopt.allow_unproven = true;
    else if (mutant == "drop-edge") bopt.mutant_drop_edge = bopt.allow_unproven = true;
    else if (mutant == "dep2") bopt.mutant_sprosd_dep2 = true;
    else if (mutant == "skip-ac1") skip_ac1 = true;
    else if (mutant == "skip-scatter") skip_scatter = true;
    // lane m1b-coastal-core gate mutants (coastal_model.h kCMut*; "stop": SWSTPC stop criterion NPNTS = PNUMS(4)
    // read as a fraction instead of a percentage, swancom1.ftn:2348 ACCUR.GE.PNUMS(4); PNUMS(4) - 1 survived both
    // decks: m1b_sbot accuracies 52.28/93.74/100.00 %, m1b_surf never converges before ITERMX)
    else if (coastal_ && mutant == "sbot") cmut = kCMutSbotCoef;
    else if (coastal_ && mutant == "qb") cmut = kCMutQbBranch;
    else if (coastal_ && mutant == "surf") cmut = kCMutSurfDis;
    else if (coastal_ && mutant == "nolim") cmut = kCMutNoLimiter;
    else if (coastal_ && mutant == "stop" && in_.pnums.size() >= 4) in_.pnums[3] = in_.pnums[3] / 100.f;
    else return abandon("validation hook: unknown mutant '" + mutant + "'");
  }
#endif
  const std::string order = vh.order;
  if (!order.empty()) {
    hook("order-" + order);
    if (backend != "cpu") return abandon("validation hook: a task order needs the cpu backend");
    if (order == "serial") cfg.order = kOrderSerial;
    else if (order == "shuffled") cfg.order = kOrderShuffled;
    else if (order == "topo") cfg.order = kOrderTopo;
    else if (order != "levels") return abandon("validation hook: unknown task order '" + order + "'");
    cfg.seed = vh.seed;
  }
  const long fail_iter = vh.fail_iter;
  const long fail_dispatch = vh.fail_dispatch;
  const bool do_fail = fail_iter > 0 && (fail_dispatch == 0 || fail_dispatch == dispatch);
  if (do_fail) hook("fail-after-" + std::to_string(fail_iter));
  const bool audit = vh.bridge_audit;
  const bool force_upload = vh.force_upload;

  // ---- tables of this epoch
  std::string err;
  TTables fresh;
  if (!build_tables(in_, bopt, &fresh, &err)) return abandon(err);
  CTables cfresh;
  if (coastal_ && !build_coastal_tables(cin_, fresh, &cfresh, &err)) return abandon(err);
  const double t1 = now();
  const bool ac1 = in_.nstatc == 1;
  // boundary points SNEXTI refreshes (swanmain.ftn:7198-7222): flagged entries, list order, the
  // last occurrence of a point wins — the host buffer already holds that final spectrum
  std::vector<int32_t> bnd;
  if (ac1 && in_.have_bgridp && in_.nbgrpt > 0) {
    std::vector<uint8_t> seen(static_cast<size_t>(in_.mcgrd), 0);
    for (int32_t i = 0; i < in_.nbgrpt; ++i) {
      const int32_t k = in_.bgridp[6 * i], flag = in_.bgridp[6 * i + 1];
      if (flag != 1) continue;
      if (k < 1 || k > in_.mcgrd) return abandon("BGRIDP names a point outside the grid");
      if (!seen[static_cast<size_t>(k - 1)]) bnd.push_back(k);
      seen[static_cast<size_t>(k - 1)] = 1;
    }
  }
  // a coastal executor is created per solve (stationary solves; its tables are borrowed from ct_)
  bool reuse = exec_ && !coastal_ && !exec_coastal_ && backend_ == backend && exec_ac1_ == ac1 && exec_scatter_ >= static_cast<int32_t>(bnd.size()) && same_tables(tab_, fresh);
  if (!reuse) {
    exec_.reset();
    drop();
    exec_coastal_ = false;
    tab_ = std::move(fresh);
    TExecSpec spec;
    spec.ncase = 1;
    spec.tab = &tab_;
    spec.spcsig = in_.spcsig;
    spec.ac1 = ac1;
    spec.max_scatter = static_cast<int32_t>(bnd.size());
    if (coastal_) {
      ct_ = std::move(cfresh);
      ct_.cp.mutant = cmut;
      // gate mutants (coastal kCMut* or the transport "bsbt" arm of coastal_action_bin) exist only in the
      // validation-only mutant executors; in a release build make_cexec() fails closed
      std::unique_ptr<CExec> ce = make_cexec(backend, cmut != kCMutNone || cfg.kernel_mutant != 0, &err);
      if (!ce) return abandon(err);
      spec.budget_bytes = coastal_budget_bytes(1, in_.mcgrd, in_.mdc, in_.msc, ct_.cp.nx, ct_.ws_reals, tab_.max_width);
      if (!ce->create_coastal(spec, ct_, &err)) return abandon(err);
      exec_ = std::move(ce);
      exec_coastal_ = true;
    } else {
      exec_ = make_texec(backend, &err);
      if (!exec_) return abandon(err);
      spec.budget_bytes = transport_budget_bytes(1, in_.mcgrd, in_.nbins(), ac1);
      if (!exec_->create(spec, &err)) {
        exec_.reset();
        return abandon(err);
      }
    }
    backend_ = backend;
    exec_ac1_ = ac1;
    exec_scatter_ = spec.max_scatter;
  } else {
    tab_.params = fresh.params;  // per-step constants (RDTIM) are passed with every launch
    tab_.mutant_note = fresh.mutant_note;
  }
  const double t2 = now();

  // ---- state: device handoff of the previous step's end state, or upload
  std::vector<real> cols;
  extract_cols(in_, in_.compda, &cols);
  if (!exec_->upload_cols(0, cols.data(), &err)) return abandon(err);
  // Fresh upload by default. Device handoff only from the EXPLICIT predecessor: the host presented the
  // token of the end state this session handed over, at the very next announcement of a solve
  // (pred_attested_; second-pass critic A — never the address of a host buffer), for the next time step
  // on the same frozen tables.
  const bool device = reuse && have_state_ && synced_ && pred_attested_ && ac1 && in_.have_bgridp && in_.it == state_it_ + 1 && !force_upload;
  const bool attested = pred_attested_;
  pred_attested_ = false;
  int64_t audit_ac2 = -1, audit_ac1 = -1;
  if (device) {
    // SWAN 41.51 swanmain.ftn:7160-7170 SNEXTI: AC1 := AC2 when NSTATC = 1 and (ITERMX > 1 or PROPSC = 3)
    if ((in_.itermx > 1 || in_.propsc == 3) && !skip_ac1 && !exec_->copy_ac1(&err)) return abandon(err);
    if (!bnd.empty() && !skip_scatter) {
      const size_t nb = static_cast<size_t>(in_.nbins());
      std::vector<real> spectra(bnd.size() * nb);
      for (size_t i = 0; i < bnd.size(); ++i)
        std::memcpy(&spectra[i * nb], in_.ac2 + static_cast<size_t>(bnd[i] - 1) * nb, nb * sizeof(real));
      if (!exec_->scatter(0, bnd.data(), spectra.data(), static_cast<int32_t>(bnd.size()), &err)) return abandon(err);
    }
    if (audit) {
      // the device state after its own handoff against the host arrays after the Fortran SNEXTI
      const size_t n = static_cast<size_t>(in_.mcgrd) * static_cast<size_t>(in_.nbins());
      std::vector<real> a2(n), a1(n);
      if (!exec_->download_state(0, a2.data(), a1.data(), nullptr, &err)) return abandon(err);
      audit_ac2 = audit_ac1 = 0;
      const uint32_t* h2 = reinterpret_cast<const uint32_t*>(in_.ac2);
      const uint32_t* h1 = reinterpret_cast<const uint32_t*>(in_.ac1);
      const uint32_t* d2 = reinterpret_cast<const uint32_t*>(a2.data());
      const uint32_t* d1 = reinterpret_cast<const uint32_t*>(a1.data());
      for (size_t i = 0; i < n; ++i) {
        audit_ac2 += h2[i] != d2[i];
        audit_ac1 += h1[i] != d1[i];
      }
      if (audit_ac2 != 0 || audit_ac1 != 0) {
        out->json = "{\"handoff\":\"device\",\"bridge_audit\":{\"ac2_mismatch\":" + std::to_string(audit_ac2) + ",\"ac1_mismatch\":" +
                    std::to_string(audit_ac1) + "},\"test_hooks\":[" + hooks + "]}";
        return abandon("bridge audit: the device state after the SNEXTI handoff differs from the host state (AC2 " + std::to_string(audit_ac2) +
                       " words, AC1 " + std::to_string(audit_ac1) + " words)");
      }
    }
  } else {
    if (!exec_->upload_state(0, in_.ac2, ac1 ? in_.ac1 : nullptr, &err)) return abandon(err);
  }
  have_state_ = false;
  synced_ = false;
  const double t3 = now();

  // ---- the solve
  // FINDINGS E38: the coastal slice covers the SINTGRL underflow arm (UBOT / TMBOT keep 0. exactly as serial
  // SWAN 41.51), like M1-POS / windcap / batch; the event stays counted ("covered" below). Pure transport does not.
  cfg.cover_intgrl_underflow = coastal_;
  solver_.reset(new TSolver(in_, tab_, exec_.get(), cfg, 1));
  if (!solver_->begin(&err)) return abandon(err);
  // R1: nothing below allocates until the loop has ended (the timing samples have their capacity now).
  // Witness: a test binary that counts operator new defines swg_heap_news(); the hosted executable
  // does not, and the field is null there.
  std::vector<double> iter_sec;
  iter_sec.reserve(static_cast<size_t>(std::max(in_.itermx, 1)) + 1);
  const unsigned long long news0 = swg_heap_news ? swg_heap_news() : 0ull;
  unsigned long long news_in_loop = 0;
  while (!solver_->all_finished()) {
    const double ti = now();
    if (!solver_->begin_iteration(&err)) return abandon(err);
    for (int s = 0; s < 4; ++s)
      if (!solver_->sweep(s, &err)) return abandon(err);
    if (!solver_->end_iteration(&err)) return abandon(err);
    out->device_progress = true;
    iter_sec.push_back(now() - ti);
    if (swg_heap_news) news_in_loop = swg_heap_news() - news0;
    if (do_fail && solver_->iteration() >= fail_iter) {
      out->json = "{\"test_hooks\":[" + hooks + "],\"iterations_before_abandon\":" + std::to_string(solver_->iteration()) + "}";
      return abandon("test hook: unvalidated path met after " + std::to_string(solver_->iteration()) + " iterations of device progress");
    }
  }
  // an arm of the kernel without a fixture was taken: the device result is not kept (fail closed)
  if (!solver_->finish(&err)) return abandon(err);
  unsigned long long ccnt[kCNumCounters] = {};
  if (coastal_) {
    // lane m1b-coastal-core: a coastal arm without a fixture (coastal_model.h kCUncovered) fails the solve closed
    if (!static_cast<CExec*>(exec_.get())->coastal_counters(-1, ccnt, &err)) return abandon(err);
    const std::string unc = coastal_uncovered_events(ccnt);
    if (!unc.empty()) return abandon("coastal slice: arm without a fixture taken (" + unc + ")");
  }
  const double t4 = now();
  std::string iter_seconds;
  for (double v : iter_sec) iter_seconds += (iter_seconds.empty() ? "" : ",") + num(v);
  out->log = solver_->log(0);
  out->solved = true;
  have_state_ = true;
  state_it_ = in_.it;
  ++solves_;

  unsigned long long cnt[kTNumCounters] = {};
  exec_->counters(cnt, &err);
  const TExecReport rep = exec_->report();
  std::string j = "{\"backend\":\"" + backend + "\",\"fp_profile\":\"" + std::string(ActiveFpProfile::name()) + "\",\"iterations\":" +
                  std::to_string(out->log.size()) + ",\"accur\":[";
  for (size_t i = 0; i < out->log.size(); ++i) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f", static_cast<double>(out->log[i].accur));
    j += (i ? "," : "") + std::string(b);
  }
  j += "],\"handoff\":\"" + std::string(device ? "device" : "upload") + "\",\"predecessor_attested\":" + (attested ? "true" : "false") +
       ",\"tables_reused\":" + (reuse ? "true" : "false");
  j += ",\"bridge_audit\":" + (audit_ac2 < 0 ? std::string("null")
                                             : "{\"ac2_mismatch\":" + std::to_string(audit_ac2) + ",\"ac1_mismatch\":" + std::to_string(audit_ac1) + "}");
  j += ",\"boundary_points\":" + std::to_string(bnd.size());
  j += ",\"schedule\":{\"levels\":[" + std::to_string(tab_.sched[0].nlevels()) + "," + std::to_string(tab_.sched[1].nlevels()) + "," +
       std::to_string(tab_.sched[2].nlevels()) + "," + std::to_string(tab_.sched[3].nlevels()) + "],\"max_width\":" + std::to_string(tab_.max_width) +
       ",\"proof_edges\":" + std::to_string(tab_.proof_edges) + ",\"proof_violations\":" + std::to_string(tab_.proof_violations) + ",\"war_edges\":" +
       std::to_string(tab_.n_war) + ",\"mutant_note\":\"" + esc(tab_.mutant_note) + "\"}";
  j += ",\"seconds\":{\"tables\":" + num(t1 - t0) + ",\"create\":" + num(t2 - t1) + ",\"state\":" + num(t3 - t2) + ",\"solve\":" + num(t4 - t3) +
       ",\"iterations\":[" + iter_seconds + "]}";
  if (coastal_) {
    j += ",\"slice\":\"coastal\",\"coastal\":{\"mutant\":" + std::to_string(cmut) + ",\"nx\":" + std::to_string(ct_.cp.nx) +
         ",\"ws_reals\":" + std::to_string(ct_.ws_reals) + ",\"limiter\":" + std::to_string(ct_.cp.limiter) + ",\"snl2\":" +
         std::to_string(ct_.cp.snl2) + ",\"sbot_on\":" + std::to_string(ct_.sbot_on) + ",\"budget_bytes\":" +
         std::to_string(coastal_budget_bytes(1, in_.mcgrd, in_.mdc, in_.msc, ct_.cp.nx, ct_.ws_reals, tab_.max_width)) + ",\"counters\":{";
    for (int i = 0; i < kCNumCounters; ++i) j += std::string(i ? ",\"" : "\"") + coastal_counter_name(i) + "\":" + std::to_string(ccnt[i]);
    j += "},\"covered\":{\"" + std::string(transport_counter_name(kTCntIntgrlUnderflow)) + "\":" + std::to_string(cnt[kTCntIntgrlUnderflow]) + "}}";
  } else {
    j += ",\"slice\":\"transport\"";
  }
  j += ",\"heap_news_in_loop\":" + (swg_heap_news ? std::to_string(news_in_loop) : std::string("null"));
  j += ",\"counters\":[";
  for (int i = 0; i < kTNumCounters; ++i) j += (i ? "," : "") + std::to_string(cnt[i]);
  j += "],\"exec\":" + texec_report_json(rep) + ",\"arena_table\":\"" + esc(rep.arena_table) + "\",\"budget_bytes\":" +
       std::to_string(transport_budget_bytes(1, in_.mcgrd, in_.nbins(), ac1)) + ",\"test_hooks\":[" + hooks + "]}";
  out->json = j;
  return true;
}

bool TransportSession::to_host(const void* owner, float* ac2, float* compda, std::string* err) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ != owner) {
    if (err) *err = "transport session: this handle does not own the solved state";
    return false;  // the owner's state is not touched
  }
  if (!solver_ || !have_state_ || !exec_) {
    if (err) *err = "transport session: no solved state to hand over";
    return false;
  }
  const size_t np = static_cast<size_t>(in_.mcgrd);
  const size_t nb = static_cast<size_t>(in_.nbins());
  const size_t ncm = static_cast<size_t>(in_.mcmvar);
  // Atomic staging: download AC2, device columns, and DELHS/DELTM into temporary host buffers FIRST;
  // ONLY commit into caller's AC2 and COMPDA after EVERY copy and materialization step succeeds!
  std::vector<real> staged_ac2(np * nb);
  std::vector<real> devcols(static_cast<size_t>(kNumCols) * np);
  if (!exec_->download_state(0, staged_ac2.data(), nullptr, devcols.data(), err)) {
    have_input_ = false;
    exec_.reset();
    drop();
    return false;
  }
  std::vector<float> staged_compda(compda, compda + np * ncm);
  if (!solver_->materialize(0, devcols.data(), solver_->iters_begun(0), solver_->iters_done(0), staged_compda.data(), err)) {
    have_input_ = false;
    exec_.reset();
    drop();
    return false;
  }
  if (coastal_ && solver_->iters_begun(0) >= 1 && ct_.cp.nx > 0) {
    // lane m1b-coastal-core: the ADDDIS columns are the last writers of their COMPDA columns (JPBOT incl.)
    std::vector<real> xc(static_cast<size_t>(ct_.cp.nx) * np);
    if (!static_cast<CExec*>(exec_.get())->download_xcols(0, xc.data(), err)) {
      have_input_ = false;
      exec_.reset();
      drop();
      return false;
    }
    for (int32_t x = 0; x < ct_.cp.nx; ++x)
      std::memcpy(staged_compda.data() + static_cast<size_t>(ct_.xcol_j[static_cast<size_t>(x)] - 1) * np,
                  xc.data() + static_cast<size_t>(x) * np, np * sizeof(float));
  }
  std::memcpy(ac2, staged_ac2.data(), np * nb * sizeof(float));
  std::memcpy(compda, staged_compda.data(), np * ncm * sizeof(float));
  synced_ = true;
  token_eligible_ = true;
  chain_token_ = 0;  // armed only if the caller explicitly requests a handoff token via issue_token()
  solver_.reset();   // the borrowed host pointers end with this dispatch
  have_input_ = false;
  return true;
}

int64_t TransportSession::issue_token(const void* owner) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ != owner || !have_state_ || !synced_ || !token_eligible_) return 0;
  if (chain_token_ == 0) chain_token_ = new_state_token();
  return chain_token_;
}

}  // namespace swg
