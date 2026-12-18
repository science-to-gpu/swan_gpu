#include "abi/m1pos_session.h"

#include <chrono>
#include <cstdio>
#include <cstring>

#include "abi/hooks.h"
#include "core/policy.h"
#include "point/tlockstep.h"

extern "C" unsigned long long swg_heap_news() __attribute__((weak));

namespace swg {
namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::string num(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.6g", v);
  return b;
}

bool have_m1pos_cuda() {
#if defined(SWG_HAVE_CUDA)
  return true;
#else
  return false;
#endif
}

const char* mode_name(M1PosMode m) {
  switch (m) {
    case kM1ModeFast: return "fast";
    case kM1ModeAdddis: return "adddis";
    case kM1ModeWcapProd: return "wcap_prod";
  }
  return "unknown";
}

}  // namespace

// Review m1b-m1pos §3.7: the release object reads no environment variable; overrides come only from the
// validation hooks provider (src/abi/hooks_validation.cpp), which release DSOs do not contain.
M1PosRunChoice m1pos_run_choice(const ValidationHooks& vh, bool have_cuda) {
  M1PosRunChoice c;
  c.backend = vh.m1pos_backend.empty() ? (have_cuda ? "cuda" : "cpu") : vh.m1pos_backend;
  if (c.backend != "cpu" && c.backend != "cuda") {
    c.why = "validation hook m1pos_backend must be cpu or cuda, got '" + c.backend + "'";
    return c;
  }
  if (c.backend == "cuda" && !have_cuda) {
    c.why = "validation hook m1pos_backend=cuda but this build has no cuda backend";
    return c;
  }
  c.executor = vh.m1pos_executor.empty() ? (c.backend == "cuda" ? "queue" : "levels") : vh.m1pos_executor;
  c.mapping = vh.m1pos_mapping.empty() ? "cta" : vh.m1pos_mapping;
  c.ok = true;
  return c;
}

bool m1pos_collect_counters(M1PosExec* ex, int32_t icase, unsigned long long cnt[kM1NumCounters], std::string* why) {
  std::string err;
  if (ex == nullptr) err = "no executor";
  else if (ex->m1_counters(icase, cnt, &err)) return true;
  if (why) *why = "m1pos counters: " + (err.empty() ? std::string("executor returned failure without a reason") : err);
  return false;
}

M1PosSession& M1PosSession::get() {
  static M1PosSession s;
  return s;
}

void M1PosSession::drop() {
  solver_.reset();
  exec_.reset();
  have_input_ = false;
  have_state_ = false;
}

void M1PosSession::not_on_device(const void* owner) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ != nullptr && owner_ != owner) return;
  drop();
  owner_ = nullptr;
}

void M1PosSession::release(const void* owner) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ == owner) {
    drop();
    owner_ = nullptr;
  }
}

bool M1PosSession::admit(const void* owner, const EntrySource& src, std::string* why, bool* busy) {
  std::lock_guard<std::mutex> lock(mu_);
  if (busy) *busy = false;
  if (owner_ != nullptr && owner_ != owner) {
    if (busy) *busy = true;
    if (why) *why = "m1pos session: another live handle owns the device solve";
    return false;
  }
  M1PosInput in;
  if (!load_m1pos_input(src, &in, why)) return false;
  if (!m1pos_admissible(in, why)) return false;
  in_ = std::move(in);
  have_input_ = true;
  have_state_ = false;
  owner_ = owner;
  return true;
}

bool M1PosSession::solve(const void* owner, int64_t dispatch, M1PosOutcome* out) {
  std::lock_guard<std::mutex> lock(mu_);
  *out = M1PosOutcome{};
  if (owner_ != owner) {
    out->why = "m1pos session: this handle does not own the pending solve";
    return false;
  }
  auto abandon = [&](const std::string& why) {
    out->solved = false;
    out->why = why;
    drop();
    return false;
  };
  if (!have_input_) return abandon("m1pos session: no admitted input");

  const double t0 = now();
  ValidationHooks vh;
  validation_hooks(&vh);
  const M1PosRunChoice run = m1pos_run_choice(vh, have_m1pos_cuda());
  if (!run.ok) return abandon(run.why);
  const std::string& backend = run.backend;
  out->backend = backend;
  std::string hooks;
  auto hook = [&](const std::string& h) { hooks += (hooks.empty() ? "\"" : ",\"") + h + "\""; };
  if (!vh.m1pos_backend.empty()) hook("backend-" + vh.m1pos_backend);
  if (!vh.m1pos_executor.empty()) hook("executor-" + vh.m1pos_executor);
  if (!vh.m1pos_mapping.empty()) hook("mapping-" + vh.m1pos_mapping);
  if (vh.m1pos_counters_fault) hook("counters-fault");
  const std::string mutant = vh.mutant;

  M1PosBuildOptions bopt;
  M1PosSolveConfig cfg;
  int32_t mut = kM1MutNone;
  bool need_mut_exec = false;
  if (!mutant.empty()) {
    hook("mutant-" + mutant);
    if (mutant == "sbot") { mut = kM1MutSbotCoef; need_mut_exec = true; }
    else if (mutant == "surf") { mut = kM1MutSurfDis; need_mut_exec = true; }
    else if (mutant == "qb") { mut = kM1MutQbBranch; need_mut_exec = true; }
    else if (mutant == "wcap-guard") { mut = kM1MutWcapGuard; need_mut_exec = true; }
    else if (mutant == "coslat") { mut = kM1MutCoslatOmit; need_mut_exec = true; }
    else if (mutant == "dspher") { mut = kM1MutDspherSkip; need_mut_exec = true; }
    else if (mutant == "precor") { mut = kM1MutPrecorDrop; need_mut_exec = true; }
    else if (mutant == "snl2") { mut = kM1MutSnl2Sign; need_mut_exec = true; }
    else if (mutant == "dcta") { mut = kM1MutDctaSwap; need_mut_exec = true; }
    else if (mutant == "lta") { mut = kM1MutLtaUrsell; need_mut_exec = true; }
    else if (mutant == "nolim") { mut = kM1MutNoLimiter; need_mut_exec = true; }
    else if (mutant == "bsbt") { mut = kM1MutBsbtCoef; need_mut_exec = true; }
    else if (mutant == "nstat-rdtim") { mut = kM1MutNstatRdtim; need_mut_exec = true; }
    else if (mutant == "dyndep-cas") { mut = kM1MutDyndepCas; need_mut_exec = true; }
    else if (mutant == "sandl") { mut = kM1MutSandlCoef; need_mut_exec = true; }
    else if (mutant == "swind3") { mut = kM1MutSwind3; need_mut_exec = true; }
    else if (mutant == "swcap-komen") { mut = kM1MutSwcapKomen; need_mut_exec = true; }
    else if (mutant == "early-task") { bopt.tb.mutant_early_task = bopt.tb.allow_unproven = true; }
    else if (mutant == "drop-edge") { bopt.tb.mutant_drop_edge = bopt.tb.allow_unproven = true; }
    else if (mutant == "dep2") { bopt.tb.mutant_sprosd_dep2 = true; }
    else if (mutant == "stop" && in_.t.pnums.size() >= 4) { in_.t.pnums[3] /= 100.f; }
    else return abandon("validation hook: unknown m1pos mutant '" + mutant + "'");
  }
  bopt.mutant = mut;

  const std::string order = vh.order;
  if (!order.empty()) {
    hook("order-" + order);
    if (backend != "cpu") return abandon("validation hook: task order requires cpu backend");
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

  std::string err;
  M1PosTables fresh;
  if (!build_m1pos_tables(in_, bopt, &fresh, &err)) return abandon(err);
  const double t1 = now();

  exec_.reset();
  tab_ = std::move(fresh);
  exec_ = make_m1pos_exec(backend, tab_.mode, need_mut_exec, &err);
  if (!exec_) return abandon(err);

  TExecSpec spec;
  spec.ncase = 1;
  spec.tab = &tab_.t;
  spec.spcsig = in_.t.spcsig;
  spec.ac1 = (in_.t.nstatc == 1) && (in_.t.itermx > 1 || in_.t.propsc == 3);
  spec.executor = run.executor;
  spec.mapping = run.mapping;
  spec.allow_unproven_dag = bopt.tb.allow_unproven;
  spec.budget_bytes = m1pos_budget_bytes(
      1, 1, in_.t.mcgrd, in_.t.mdc, in_.t.msc, tab_.base.ncols_dev, tab_.ws_reals, tab_.t.max_width, !tab_.sbot.empty(),
      !tab_.coslat.empty(), tab_.base.iwind != 0, tab_.forcing.frozen_p_ok, tab_.base.itriad, tab_.base.triad.msc4d,
      static_cast<int32_t>(tab_.af11.size()), spec.ac1, tab_.has_dyndep_itfre, tab_.has_sl, 1, tab_.base.iquad,
      tab_.xnl_plan_bytes);
  M1PosExecOptions eopt;
  eopt.canary = kM1CanaryNone;
  eopt.frozen_p = true;
  eopt.adddis_path = kM1AdddisPathAuto;
  eopt.nforcing = 1;
  if (!exec_->create_m1pos(spec, tab_, eopt, &err)) return abandon(err);
  const double t2 = now();

  solver_ = std::make_unique<M1PosSolver>(in_, tab_, exec_.get(), cfg, 1);
  if (!exec_->upload_state(0, in_.t.ac2, spec.ac1 ? in_.t.ac1 : nullptr, &err)) return abandon(err);
  std::vector<real> init_cols(static_cast<size_t>(tab_.base.ncols_dev) * static_cast<size_t>(in_.t.mcgrd));
  solver_->pack_m1cols(in_.t.compda, init_cols.data());
  if (!exec_->upload_m1cols(0, init_cols.data(), &err)) return abandon(err);
  if (!exec_->reset_counters(&err)) return abandon(err);
  const double t3 = now();

  if (!solver_->begin(&err)) return abandon(err);
  std::vector<double> iter_sec;
  iter_sec.reserve(static_cast<size_t>(in_.t.itermx) + 1);
  uint64_t news_in_loop = 0;
  while (!solver_->all_finished()) {
    const double ti = now();
    const uint64_t news0 = swg_heap_news ? swg_heap_news() : 0;
    if (!solver_->begin_iteration(&err)) return abandon(err);
    for (int s = 0; s < 4; ++s)
      if (!solver_->sweep(s, &err)) return abandon(err);
    if (!solver_->end_iteration(&err)) return abandon(err);
    iter_sec.push_back(now() - ti);
    if (swg_heap_news) news_in_loop += (swg_heap_news() - news0);
    if (do_fail && solver_->iteration() >= fail_iter) {
      out->json = "{\"slice\":\"m1pos\",\"test_hooks\":[" + hooks + "],\"iterations_before_abandon\":" +
                  std::to_string(solver_->iteration()) + "}";
      return abandon("test hook: unvalidated path met after " + std::to_string(solver_->iteration()) + " iterations");
    }
  }
  if (!solver_->finish(&err)) return abandon(err);
  const double t4 = now();

  // Review m1b-m1pos §3.7: the device event counters are evidence (AGENTS §3: a guard that changes a value is
  // counted and reported). An unreadable count abandons the solve; the host keeps its own state (CPU path).
  unsigned long long cnt[kM1NumCounters] = {};
  if (!m1pos_collect_counters(exec_.get(), vh.m1pos_counters_fault ? 1 : -1, cnt, &err)) return abandon(err);
  const TExecReport rep = exec_->report();

  out->log = solver_->log(0);
  out->solved = true;
  have_state_ = true;

  std::string iter_seconds;
  for (double v : iter_sec) iter_seconds += (iter_seconds.empty() ? "" : ",") + num(v);
  std::string j = "{\"slice\":\"m1pos\",\"mode\":\"" + std::string(mode_name(tab_.mode)) + "\",\"backend\":\"" + backend +
                  "\",\"fp_profile\":\"" + std::string(ActiveFpProfile::name()) + "\",\"iterations\":" +
                  std::to_string(out->log.size()) + ",\"accur\":[";
  for (size_t i = 0; i < out->log.size(); ++i) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f", static_cast<double>(out->log[i].accur));
    j += (i ? "," : "") + std::string(b);
  }
  j += "],\"precor\":{\"enabled\":" + std::string(tab_.precor ? "true" : "false") + ",\"attest\":[";
  const auto& att = solver_->precor_attest();
  for (size_t i = 0; i < att.size() && i < 2; ++i) {
    j += (i ? "," : "") + std::string("{\"iter\":") + std::to_string(att[i].iter) + ",\"iwind\":" + std::to_string(att[i].iwind) +
         ",\"iwcap\":" + std::to_string(att[i].iwcap) + ",\"iquad\":" + std::to_string(att[i].iquad) + ",\"pn20\":" +
         num(static_cast<double>(att[i].pn20)) + ",\"pn30\":" + num(static_cast<double>(att[i].pn30)) + "}";
  }
  j += "]},\"r1_arena_bytes\":" + std::to_string(rep.arena_bytes) + ",\"ncols_dev\":" + std::to_string(tab_.base.ncols_dev) +
       ",\"ws_reals\":" + std::to_string(tab_.ws_reals);
  if (tab_.has_xnl) {
    j += ",\"xnl_crown_events\":" + std::to_string(exec_->xnl_crown_events()) +
         ",\"xnl_plan_device_bytes\":" + std::to_string(exec_->xnl_plan_device_bytes());
  }
  j += ",\"heap_news_in_loop\":" +
       (swg_heap_news ? std::to_string(news_in_loop) : std::string("null")) + ",\"seconds\":{\"tables\":" + num(t1 - t0) +
       ",\"create\":" + num(t2 - t1) + ",\"state\":" + num(t3 - t2) + ",\"solve\":" + num(t4 - t3) + ",\"iterations\":[" +
       iter_seconds + "]},\"counters\":{";
  for (int32_t i = 0; i < kM1NumCounters; ++i)
    j += std::string(i ? ",\"" : "\"") + m1pos_counter_name(i) + "\":" + std::to_string(cnt[i]);
  j += "},\"exec\":" + texec_report_json(rep) + ",\"test_hooks\":[" + hooks + "]}";
  out->json = j;
  return true;
}

bool M1PosSession::to_host(const void* owner, float* ac2, float* compda, std::string* err) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ != owner) {
    if (err) *err = "m1pos session: this handle does not own the solved state";
    return false;
  }
  if (!solver_ || !have_state_ || !exec_) {
    if (err) *err = "m1pos session: no solved state to hand over";
    return false;
  }
  // Transactional stage-before-commit: download into staging buffers BEFORE mutating caller's AC2/COMPDA
  const size_t np = static_cast<size_t>(in_.t.mcgrd);
  const size_t n_ac2 = np * static_cast<size_t>(in_.t.nbins());
  std::vector<real> staged_ac2(n_ac2);
  std::vector<real> staged_cols(static_cast<size_t>(tab_.base.ncols_dev) * np);
  if (!exec_->download_state(0, staged_ac2.data(), nullptr, nullptr, err) ||
      !exec_->download_m1cols(0, staged_cols.data(), err)) {
    drop();
    return false;
  }
  // review m6-fullphys-speed B1 (lane m2-post29-debt): materialize first (it leaves `compda` untouched on failure), then
  // commit AC2, so a failed materialize hands over neither array.
  if (!solver_->materialize(0, staged_cols.data(), solver_->iters_begun(0), solver_->iters_done(0), compda, err)) {
    drop();
    return false;
  }
  std::memcpy(ac2, staged_ac2.data(), n_ac2 * sizeof(float));
  solver_.reset();
  have_input_ = false;
  have_state_ = false;
  return true;
}

}  // namespace swg
