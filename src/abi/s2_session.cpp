// Transactional hosted session for the Stage-2 full-SWAN structured executor (lane stage2-s2-session-glue, M-S2G).
// Contract: src/abi/s2_session.h (FINDINGS E46). A prod-profile core (SWG_FP_PROFILE_PROD) carries no Stage-2 executor:
// there the session is a refusing stub (V4-PROD covers no Stage-2 row; kValidatedCap caps prod anyway).
#include "abi/s2_session.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "abi/hooks.h"
#include "abi/swg.h"
#include "core/policy.h"

#include "s2/s2_case.h"  // complete types for the generation members (header only in the prod stub)
#if !(defined(SWG_FP_PROFILE_PROD) && SWG_FP_PROFILE_PROD)
#include "s2/s2_exec.h"
#endif

namespace swg {

const std::vector<const char*>& s2_state_map_names() {
  // every dimension of AC2/COMPDA and every COMPDA column index the Stage-2 loader reads (s2_load_capsule_raw)
  static const std::vector<const char*> kNames = {
      "MDC",    "MSC",    "MCGRD",  "MCMVAR", "JDP1",   "JDP2",   "JDPSAV", "JHS",    "JHSIBC", "JQB",
      "JUBOT",  "JPBOT",  "JURSEL", "JBIPH",  "JBOTLV", "JGAMMA", "JUSTAR", "JZEL",   "JTAUW",  "JFRC2",
      "JWX2",   "JWY2",   "JVX1",   "JVX2",   "JVY1",   "JVY2",   "JWLV2",  "JNPLA2", "JTURB2", "JMUDL1",
      "JMUDL2", "JAICE2", "JHICE2", "JDHS",   "JDTM",   "JSETUP", "JDISS",  "JLEAK",  "JDSXW",  "JDSXS",
      "JDSXB",  "JDSXL",  "JDSXV",  "JDSXT",  "JDSXM",  "JDSXI",  "JGSXW",  "JGENR",  "JRSXQ",  "JRSXT",
      "JRSXB",  "JRSXC",  "JREDS",  "JTSXG",  "JTSXT",  "JTSXS",  "JTRAN",  "JRADS",
  };
  return kNames;
}

S2Session& S2Session::get() {
  static S2Session s;
  return s;
}

S2Session::S2Session() = default;
S2Session::~S2Session() = default;

void S2Session::drop_step() {
  have_step_ = false;
  srfbeat_ = false;
  have_state_ = false;
  std::vector<float>().swap(step_ac2_);
  std::vector<float>().swap(step_ac1_);
  std::vector<float>().swap(step_compda_);
  std::vector<float>().swap(staged_ac2_);
  std::vector<float>().swap(staged_compda_);
  std::vector<float>().swap(staged_ebig_);
  staged_ntf_ = 0;
}

void S2Session::not_on_device(const void* owner) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ != nullptr && owner_ != owner) return;
  drop_step();
  owner_ = nullptr;
}

void S2Session::release(const void* owner) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ == owner) {
    drop_step();
    owner_ = nullptr;
  }
}

S2SessionStats S2Session::stats() {
  std::lock_guard<std::mutex> lock(mu_);
  return stats_;
}

bool S2Session::owns_srfbeat(const void* owner) {
  std::lock_guard<std::mutex> lock(mu_);
  return owner_ == owner && have_step_ && srfbeat_;
}

#if defined(SWG_FP_PROFILE_PROD) && SWG_FP_PROFILE_PROD

bool S2Session::admit(const void* owner, const EntrySource& /*src*/, std::string* why, bool* busy,
                      bool /*release_only*/) {
  std::lock_guard<std::mutex> lock(mu_);
  if (busy) *busy = false;
  if (owner_ != nullptr && owner_ != owner) {
    if (busy) *busy = true;
    if (why) *why = "s2 session: another live handle owns the device solve";
    return false;
  }
  if (why) *why = "s2 session: the Stage-2 executor is not part of the prod FP profile (V4-PROD covers no Stage-2 row)";
  return false;
}

bool S2Session::solve(const void* /*owner*/, int64_t /*dispatch*/, S2Outcome* out) {
  *out = S2Outcome{};
  out->why = "s2 session: not available in the prod FP profile";
  return false;
}

bool S2Session::to_host(const void* /*owner*/, float* /*ac2*/, float* /*compda*/, std::string* err) {
  if (err) *err = "s2 session: not available in the prod FP profile";
  return false;
}

bool S2Session::srfb_to_host(const void* /*owner*/, float* /*ebig*/, int64_t, int64_t, int64_t, std::string* err) {
  if (err) *err = "s2 session: not available in the prod FP profile";
  return false;
}

#else  // strict profile

namespace {

std::string num_str(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.6g", v);
  return b;
}

const char* s2_counter_name(int32_t i) {
  using namespace swg::s2;
  switch (i) {
    case kS2CntTasks: return "tasks";
    case kS2CntDryZeroed: return "dry_zeroed";
    case kS2CntNoUpwind: return "no_upwind";
    case kS2CntNoBins: return "no_bins";
    case kS2CntEmaxRescale: return "emax_rescale";
    case kS2CntSwsipIter: return "swsip_iter";
    case kS2CntSwsipNoConv: return "swsip_noconv";
    case kS2CntRescaledRows: return "rescaled_rows";
    case kS2CntLimitUp: return "limit_up";
    case kS2CntLimitDown: return "limit_down";
    case kS2CntObstCross: return "obst_cross";
    case kS2CntDiffracPasses: return "diffrac_passes";
    case kS2CntQcmErr: return "qcm_err";
    case kS2CntSt6Err: return "st6_err";
    case kS2CntUncovered: return "uncovered";
    case kS2CntDragEcmwfErr: return "drag_ecmwf_err";
    case kS2CntXnlErr: return "xnl_err";
    case kS2CntSetupErr: return "setup_err";
    case kS2CntObstMsgErr: return "obst_msgerr";
    default: return "unknown";
  }
}

bool read_i32(const EntrySource& src, const char* name, int32_t* out) {
  EntryMeta m;
  const void* p = src.find(name, &m);
  uint64_t count = 0, bytes = 0;
  if (!p || !entry_extent(m, &count, &bytes, nullptr) || count != 1 || m.rank != 0 ||
      (m.dtype != SWG_I32 && m.dtype != SWG_LOGICAL)) {
    return false;
  }
  std::memcpy(out, p, 4);
  return true;
}

bool read_text(const EntrySource& src, const char* name, std::string* out) {
  EntryMeta m;
  const void* p = src.find(name, &m);
  uint64_t count = 0, bytes = 0;
  if (!p || !entry_extent(m, &count, &bytes, nullptr) || m.dtype != SWG_CHAR || m.rank != 1) return false;
  out->assign(static_cast<const char*>(p), static_cast<size_t>(bytes));
  return true;
}

// Borrowed F32 state array with its exact element count (validated through entry_extent).
bool read_state_f32(const EntrySource& src, const char* name, const float** data, size_t* n) {
  EntryMeta m;
  const void* p = src.find(name, &m);
  uint64_t count = 0, bytes = 0;
  if (!entry_extent(m, &count, &bytes, nullptr) || m.dtype != SWG_F32 || bytes != count * sizeof(float)) return false;
  if (count > 0 && !p) return false;
  *data = static_cast<const float*>(p);
  *n = static_cast<size_t>(count);
  return true;
}

void put_u64(std::vector<uint8_t>* k, uint64_t v) {
  for (int i = 0; i < 8; ++i) k->push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put_str(std::vector<uint8_t>* k, const std::string& s) {
  put_u64(k, s.size());
  k->insert(k->end(), s.begin(), s.end());
}

// Byte-exact canonical record of every spec entry that the derived tables, schedules and admission may depend on:
// everything except the mutable step state (AC2, AC1, COMPDA, the step counter IT, the SAVE'd MODGAM flag, which
// S2StepInput carries) and the clock. Entry order is part of the key (the host emits a fixed
// order; a reordered spec simply builds a new generation).
bool generation_key(const EntrySource& src, std::vector<uint8_t>* key, std::string* why) {
  std::vector<std::string> names;
  src.list_names(&names);
  if (names.empty()) {
    if (why) *why = "s2 session fail-closed: the spec does not enumerate its entries";
    return false;
  }
  key->clear();
  put_u64(key, names.size());
  for (const std::string& n : names) {
    if (n == "AC2" || n == "AC1" || n == "COMPDA" || n == "IT" || n == "MODGAM" || n == "TIMCO") continue;
    EntryMeta m;
    const void* p = src.find(n, &m);
    uint64_t count = 0, bytes = 0;
    if (!entry_extent(m, &count, &bytes, nullptr) || (bytes > 0 && !p)) {
      if (why) *why = "s2 session fail-closed: malformed spec entry " + n;
      return false;
    }
    put_str(key, n);
    put_str(key, m.unit);
    put_u64(key, static_cast<uint64_t>(static_cast<uint32_t>(m.klass)));
    put_u64(key, static_cast<uint64_t>(static_cast<uint32_t>(m.dtype)));
    put_u64(key, static_cast<uint64_t>(static_cast<uint32_t>(m.rank)));
    for (int32_t r = 0; r < m.rank && r < kMaxRank; ++r) {
      put_u64(key, static_cast<uint64_t>(m.shape[r]));
      put_u64(key, static_cast<uint64_t>(m.lbound[r]));
    }
    put_u64(key, m.has_sentinel ? 1u : 0u);
    put_u64(key, static_cast<uint64_t>(m.sentinel));
    put_u64(key, bytes);
    if (bytes > 0) {
      const uint8_t* b = static_cast<const uint8_t*>(p);
      key->insert(key->end(), b, b + bytes);
    }
  }
  return true;
}

}  // namespace

bool S2Session::admit(const void* owner, const EntrySource& src, std::string* why, bool* busy, bool release_only) {
  std::lock_guard<std::mutex> lock(mu_);
  if (busy) *busy = false;
  if (owner_ != nullptr && owner_ != owner) {
    if (busy) *busy = true;
    if (why) *why = "s2 session: another live handle owns the device solve";
    return false;
  }
  auto refuse = [&](const std::string& msg) {
    if (why) *why = msg;
    return false;
  };
  // Defense-in-depth (L0364, lane v23-s2-obs-diffr): outside SWG_ADMIT=implemented validation (release builds have no
  // hooks object) the session admits ONLY the promoted release scope (s2_release_admissible: OBSTACLE / DIFFRACTION
  // cases inside the oracle-proven allowlist); every other Stage-2 combination stays gpu-implemented. The caller's
  // release_only flag can only narrow admission. Cheap pre-filter on the two scalars BEFORE any session state is
  // touched: a non-obstacle / non-diffraction release create leaves the session exactly as it was.
  bool release = release_only;
  {
    ValidationHooks vh;
    if (!validation_hooks(&vh) || !vh.admit_implemented) release = true;
  }
  if (release) {
    int32_t numobs = 0, idiffr = 0;
    if (!read_i32(src, "NUMOBS", &numobs) || !read_i32(src, "IDIFFR", &idiffr)) {
      return refuse("s2 session is gpu-implemented outside the release scope (NUMOBS/IDIFFR not exported)");
    }
    if (!(numobs > 0 || idiffr == 1)) {
      return refuse("s2 session is gpu-implemented outside the release scope (NUMOBS == 0 and IDIFFR == 0: not an "
                    "OBSTACLE/DIFFRACTION case)");
    }
  }
  // a refused create leaves no step state behind (the published generation is untouched)
  drop_step();
  owner_ = nullptr;

  std::string stage_txt = "SOLVE";
  {
    EntryMeta m;
    if (src.find("SWG.STAGE", &m) && !read_text(src, "SWG.STAGE", &stage_txt)) {
      return refuse("s2 session fail-closed: malformed SWG.STAGE");
    }
  }
  s2::S2Stage stage;
  if (stage_txt == "SOLVE") {
    stage = s2::S2Stage::Solve;
  } else if (stage_txt == "SRFBEAT") {
    stage = s2::S2Stage::Srfbeat;
  } else {
    return refuse("s2 session: unknown stage '" + stage_txt + "'");
  }

  int32_t optg = 0;
  if (!read_i32(src, "OPTG", &optg) || (optg != 1 && optg != 3)) {
    return refuse("s2 session: OPTG not in {1, 3} (structured grids only)");
  }
  // Host PRINT parity (host/src/swghost.f90 SOLVE_PRINT reproduces SWCOMP for ITEST 0/1 only; ocpmix.ftn STRACE
  // with ITRACE > 0 prints from every solver routine the device path never enters).
  int32_t itest = -1, itrace = -1, isurf = -1, out_qb = -1;
  if (!read_i32(src, "ITEST", &itest) || itest < 0 || itest > 1) {
    return refuse("s2 fail-closed: ITEST not in {0, 1} (only the SWCOMP PRINT lines of TEST 0/1 are reproduced)");
  }
  if (!read_i32(src, "ITRACE", &itrace) || itrace != 0) {
    return refuse("s2 fail-closed: subroutine trace is on (ITRACE /= 0) or ITRACE not exported by the host");
  }
  // FINDINGS S10/S15: with ISURF = 0 SWAN's FRABRE leaves QB undefined (oracle quirk Q1)
  if (!read_i32(src, "ISURF", &isurf)) return refuse("s2 fail-closed: ISURF not exported");
  if (isurf == 0 && (!read_i32(src, "OUTREQ.QB", &out_qb) || out_qb != 0)) {
    return refuse("s2 fail-closed: an output request reads QB with ISURF = 0 (oracle quirk Q1), or the host did not report the requests");
  }

  // DIFFRACTION: SWOUTP reads M_DIFFR::DIFPARAM directly for the DIFPAR output quantity (OVKEYW(49),
  // swanout1.ftn:2730-2741). SWAN fills it inside SWCOMP (DIFPAR, swancom1.ftn:1675), which a hosted solve replaces,
  // and the session does not hand DIFPARAM back: a run that writes DIFPAR stays on the Fortran path (fail-closed).
  {
    int32_t idiffr = -1, out_difpar = -1;
    if (!read_i32(src, "IDIFFR", &idiffr)) return refuse("s2 fail-closed: IDIFFR not exported");
    if (idiffr != 0 && (!read_i32(src, "OUTREQ.DIFPARAM", &out_difpar) || out_difpar != 0)) {
      return refuse("s2 fail-closed: an output request reads DIFPARAM with DIFFRACTION on (M_DIFFR::DIFPARAM is not "
                    "returned to the host), or the host did not report the requests");
    }
  }
  // step counter IT (PUT_STEP) and SWCOMM4 MODGAM (PUT_STAGE2): step state, not part of the generation
  int32_t step_it = 0, step_modgam = -1;
  if (!read_i32(src, "IT", &step_it) || step_it < 1) {
    return refuse("s2 session fail-closed: step counter IT missing or < 1");
  }
  if (!read_i32(src, "MODGAM", &step_modgam) || (step_modgam != 0 && step_modgam != 1)) {
    return refuse("s2 session fail-closed: MODGAM missing or not a Fortran LOGICAL");
  }

  // mutable step state (validated against the generation by s2_step_admissible below)
  const float *ac2 = nullptr, *ac1 = nullptr, *compda = nullptr;
  size_t nac2 = 0, nac1 = 0, ncompda = 0;
  if (!read_state_f32(src, "AC2", &ac2, &nac2) || !read_state_f32(src, "COMPDA", &compda, &ncompda)) {
    return refuse("s2 session fail-closed: AC2/COMPDA missing or malformed");
  }
  if (!read_state_f32(src, "AC1", &ac1, &nac1)) {
    ac1 = nullptr;
    nac1 = 0;
  }
  s2::S2StepInput in;
  in.ac2 = ac2;
  in.nac2 = nac2;
  in.ac1 = ac1;
  in.nac1 = nac1;
  in.compda = compda;
  in.ncompda = ncompda;
  in.it = step_it;
  in.modgam = step_modgam;

  std::vector<uint8_t> key;
  if (!generation_key(src, &key, why)) return false;

  std::string serr;
  bool warm = false;
  if (gen_ && gen_->stage() == stage && key == gen_key_) {
    std::string werr;
    warm = s2::s2_step_admissible(*gen_, in, &werr);
    // the published generation passed s2_admissible when it was built (possibly under SWG_ADMIT=implemented):
    // a release create re-checks the scope on it (s2_admissible + s2_release_scope == s2_release_admissible)
    if (warm && release && !s2::s2_release_scope(gen_->c(), &serr)) return refuse(serr);
    // ... and the release state scope on the NEW step COMPDA (wet points, dry slot 1, finite read columns)
    if (warm && release && !s2::s2_release_step_scope(*gen_, in, &serr)) return refuse(serr);
  }
  if (!warm) {
    // Build the replacement generation completely before publishing it; the old one stays on any failure.
    const auto t0 = std::chrono::steady_clock::now();
    s2::S2Case raw;
    std::unique_ptr<s2::S2HostedAux> aux(new s2::S2HostedAux());
    std::unique_ptr<const s2::S2PreparedCase> pc;
    if (!s2::s2_load_hosted(src, stage, &raw, aux.get(), &serr)) {
      ++stats_.failed_replacements;
      return refuse(serr.empty() ? "s2 session: hosted case not admitted" : serr);
    }
    // release scope on the raw options BEFORE the derived tables are built (refuses without building anything)
    if (release && !s2::s2_release_scope(raw, &serr)) {
      ++stats_.failed_replacements;
      return refuse(serr);
    }
    if (!s2::s2_prepare_hosted(std::move(raw), *aux, stage, &pc, &serr) || !pc) {
      ++stats_.failed_replacements;
      return refuse(serr.empty() ? "s2 session: hosted case not admitted" : serr);
    }
    // s2_prepare_hosted ran the full s2_admissible() on the finalized case: together with the scope check on that
    // same finalized case this is s2_release_admissible() (without counting a second admission)
    if (release && !s2::s2_release_scope(pc->c(), &serr)) {
      ++stats_.failed_replacements;
      return refuse(serr);
    }
    if (!s2::s2_step_admissible(*pc, in, &serr)) {
      ++stats_.failed_replacements;
      return refuse(serr);
    }
    if (release && !s2::s2_release_step_scope(*pc, in, &serr)) {
      ++stats_.failed_replacements;
      return refuse(serr);
    }
    // PRINT-parity refusals of the candidate, BEFORE it replaces the published generation (E46: a refused
    // replacement leaves the old generation, its key and the counters of built generations untouched). A published
    // generation passed them, and a warm reuse has the same key, hence the same PNUMS and obstacles.
    {
      const s2::S2Case& nc = pc->c();
      const s2::S2Params& gp = nc.p;
      // SETUP2D with IAMOUT = 2 prints one line per SOR sweep (swancom1.ftn:12071-12075): not reproduced by the
      // host PRINT path, so the configuration stays on the Fortran path (fail-closed PRINT parity). PNUMS(24) is
      // finite and bounded by s2_admissible before this integer conversion.
      if (gp.lsetup > 0 && gp.oned == 0 && static_cast<int32_t>(gp.setup_c.pnums24) == 2) {
        ++stats_.failed_replacements;
        return refuse("s2 fail-closed: SETUP2D with PNUMS(24) = 2 prints every SOR sweep (PRINT parity not reproduced)");
      }
      // OBSTACLE DAM DANGREMOND (TRTYPE = 2): SWTRCF writes one 'Transmission:' PRINT line per obstacle crossing
      // inside the sweep, unconditionally (swanser.ftn:3197-3209) -> not reproduced by the host PRINT path
      for (const phys::ObstacleDesc& ob : nc.obsts) {
        if (ob.trtype == 2) {
          ++stats_.failed_replacements;
          return refuse("s2 fail-closed: OBSTACLE DAM DANGREMOND prints every crossing inside the sweep "
                        "(swanser.ftn:3206, PRINT parity not reproduced)");
        }
      }
    }
    gen_ = std::move(pc);
    gen_aux_ = std::move(aux);
    gen_key_ = std::move(key);
    ++stats_.generations_built;
    stats_.generation = gen_->generation();
    stats_.last_prepare_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  } else {
    ++stats_.warm_reuses;
  }

  // own the step state: nothing of the host buffers is referenced after create returns
  step_ac2_.assign(ac2, ac2 + nac2);
  if (nac1 > 0) {
    step_ac1_.assign(ac1, ac1 + nac1);
  } else {
    step_ac1_.clear();
  }
  step_compda_.assign(compda, compda + ncompda);
  step_it_ = step_it;
  step_modgam_ = step_modgam;
  have_step_ = true;
  srfbeat_ = (stage == s2::S2Stage::Srfbeat);
  have_state_ = false;
  owner_ = owner;
  ++stats_.admissions;
  return true;
}

bool S2Session::solve(const void* owner, int64_t dispatch, S2Outcome* out) {
  std::lock_guard<std::mutex> lock(mu_);
  (void)dispatch;
  *out = S2Outcome{};
  if (owner_ != owner) {
    out->why = "s2 session: this handle does not own the pending solve";
    return false;
  }
  auto abandon = [&](const std::string& why) {
    out->solved = false;
    out->why = why;
    drop_step();
    return false;
  };
  if (!have_step_ || !gen_) return abandon("s2 session: no admitted case");

  // Release objects read no environment variable: backend override comes only from ValidationHooks.
  ValidationHooks vh;
  validation_hooks(&vh);
  const bool have_cuda = s2::s2_cuda_available();
  std::string backend = vh.m1pos_backend.empty() ? (have_cuda ? "cuda" : "cpu") : vh.m1pos_backend;
  if (backend != "cpu" && backend != "cuda") {
    return abandon("validation hook SWG_BACKEND must be cpu or cuda, got '" + backend + "'");
  }
  if (backend == "cuda" && !have_cuda) {
    return abandon("validation hook SWG_BACKEND=cuda but this build has no cuda backend");
  }
  if (!vh.mutant.empty()) {
    return abandon("validation hook: mutant '" + vh.mutant + "' not supported by the s2 session");
  }
  std::string hooks;
  if (!vh.m1pos_backend.empty()) hooks = "\"backend-" + vh.m1pos_backend + "\"";

  s2::S2StepInput in;
  in.ac2 = step_ac2_.data();
  in.nac2 = step_ac2_.size();
  in.ac1 = step_ac1_.empty() ? nullptr : step_ac1_.data();
  in.nac1 = step_ac1_.size();
  in.compda = step_compda_.data();
  in.ncompda = step_compda_.size();
  in.it = step_it_;
  in.modgam = step_modgam_;

  const s2::S2Params& p = gen_->c().p;
  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  if (srfbeat_) {
    // SwanIEMsrfbeat stage: host-side table work only (SwanIEM.ftn90 runs serially on the host in SWAN too)
    backend = "cpu";
    std::vector<float> ebig;
    int32_t ntf = 0;
    if (!s2::s2_surfbeat_stage_prepared(*gen_, *gen_aux_, in, &ebig, &ntf, &err)) {
      return abandon(err.empty() ? "s2 SRFBEAT stage failed" : err);
    }
    stats_.last_solve_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    staged_ebig_ = std::move(ebig);
    staged_ntf_ = ntf;
    out->backend = backend;
    out->json = "{\"slice\":\"s2\",\"stage\":\"SRFBEAT\",\"backend\":\"cpu\",\"fp_profile\":\"" +
                std::string(ActiveFpProfile::name()) + "\",\"generation\":" + std::to_string(gen_->generation()) +
                ",\"ntf\":" + std::to_string(ntf) + ",\"wall_ms\":" + num_str(stats_.last_solve_ms) +
                ",\"test_hooks\":[" + hooks + "]}";
  } else {
    s2::S2State st;
    s2::S2IterLog log;
    const bool ok = (backend == "cuda") ? s2::s2_solve_prepared_cuda(*gen_, in, &st, &log, &err)
                                        : s2::s2_solve_prepared_cpu(*gen_, in, &st, &log, &err);
    if (!ok) return abandon(err.empty() ? "s2 executor failed" : err);
    stats_.last_solve_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t* cnt = st.stats.counters;
    if (cnt[s2::kS2CntUncovered] != 0u || cnt[s2::kS2CntQcmErr] != 0u || cnt[s2::kS2CntSt6Err] != 0u ||
        cnt[s2::kS2CntXnlErr] != 0u || cnt[s2::kS2CntSetupErr] != 0u || cnt[s2::kS2CntDragEcmwfErr] != 0u ||
        cnt[s2::kS2CntObstMsgErr] != 0u) {
      return abandon("s2 executor hit a fail-closed counter (uncovered=" + std::to_string(cnt[s2::kS2CntUncovered]) +
                     ", qcm=" + std::to_string(cnt[s2::kS2CntQcmErr]) + ", st6=" + std::to_string(cnt[s2::kS2CntSt6Err]) +
                     ", xnl=" + std::to_string(cnt[s2::kS2CntXnlErr]) + ", setup=" +
                     std::to_string(cnt[s2::kS2CntSetupErr]) + ", drag=" + std::to_string(cnt[s2::kS2CntDragEcmwfErr]) +
                     (cnt[s2::kS2CntObstMsgErr] != 0u
                          ? ", obst_msgerr=" + std::to_string(cnt[s2::kS2CntObstMsgErr]) +
                                ": SWAN writes MSGERR/PRINT inside the sweep (Kt^2 + Kr^2 > 1, swanser.ftn:3427)"
                          : std::string()) +
                     ")");
    }
    if (st.ac2.size() != step_ac2_.size() || st.compda.size() != step_compda_.size() ||
        log.accur.size() != static_cast<size_t>(st.stats.iters_run) || log.nwet.size() != log.accur.size() ||
        log.iaccur.size() != log.accur.size() || log.setup.size() != log.accur.size()) {
      return abandon("s2 session: executor returned inconsistent extents");
    }
    out->log.reserve(log.accur.size());
    for (size_t i = 0; i < log.accur.size(); ++i) {
      TIterRecord rec{};
      rec.iter = static_cast<int32_t>(i + 1);
      rec.accur = log.accur[i];
      rec.wetgrd = log.nwet[i];
      rec.iaccur = log.iaccur[i];
      out->log.push_back(rec);
      const s2::S2SetupLine& sl = log.setup[i];
      S2PrintSetup ps;
      ps.ran = sl.ran;
      ps.it = sl.it;
      ps.iconv = sl.iconv;
      ps.iamout = sl.iamout;
      ps.resm0 = sl.resm0;
      ps.resm = sl.resm;
      ps.reps = sl.reps;
      out->setup_log.push_back(ps);
    }
    std::string j = "{\"slice\":\"s2\",\"stage\":\"SOLVE\",\"backend\":\"" + backend + "\",\"fp_profile\":\"" +
                    std::string(ActiveFpProfile::name()) + "\",\"generation\":" + std::to_string(gen_->generation()) +
                    ",\"generations_built\":" + std::to_string(stats_.generations_built) + ",\"warm_reuses\":" +
                    std::to_string(stats_.warm_reuses) + ",\"it\":" + std::to_string(step_it_) + ",\"modgam_in\":" +
                    std::to_string(step_modgam_) + ",\"mxc\":" + std::to_string(p.mxc) + ",\"myc\":" +
                    std::to_string(p.myc) + ",\"mdc\":" + std::to_string(p.mdc) + ",\"msc\":" + std::to_string(p.msc) +
                    ",\"iterations\":" + std::to_string(out->log.size()) + ",\"accur\":[";
    for (size_t i = 0; i < out->log.size(); ++i) {
      char b[32];
      std::snprintf(b, sizeof b, "%.2f", static_cast<double>(out->log[i].accur));
      j += (i ? "," : "") + std::string(b);
    }
    j += "],\"wall_ms\":" + num_str(stats_.last_solve_ms);
    if (p.iquad == 51 || p.iquad == 52 || p.iquad == 53) {
      j += ",\"xnl_hoist_passes\":" + std::to_string(st.stats.xnl_hoist_passes) +
           ",\"xnl_crown_events\":" + std::to_string(st.stats.xnl_crown_events) +
           ",\"xnl_plan_device_bytes\":" + std::to_string(st.stats.xnl_plan_device_bytes);
    }
    j += ",\"counters\":{";
    for (int32_t i = 0; i < s2::kS2NumCounters; ++i) {
      j += std::string(i ? ",\"" : "\"") + s2_counter_name(i) + "\":" + std::to_string(cnt[i]);
    }
    j += "},\"test_hooks\":[" + hooks + "]}";
    staged_ac2_ = std::move(st.ac2);
    staged_compda_ = std::move(st.compda);
    out->backend = backend;
    out->json = std::move(j);
  }
  ++stats_.solves;
  have_state_ = true;
  out->solved = true;
  return true;
}

bool S2Session::to_host(const void* owner, float* ac2, float* compda, std::string* err) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ != owner) {
    if (err) *err = "s2 session: this handle does not own the solved state";
    return false;
  }
  if (!have_step_ || !have_state_ || srfbeat_ || !gen_) {
    if (err) *err = "s2 session: no solved SOLVE-stage state to hand over";
    return false;
  }
  if (!ac2 || !compda) {
    if (err) *err = "s2 session: null host buffer";
    return false;
  }
  const s2::S2Case& c = gen_->c();
  if (staged_ac2_.size() != c.ac2_init.size() || staged_compda_.size() != c.compda_init.size()) {
    if (err) *err = "s2 session: staged buffer size mismatch";
    drop_step();
    return false;
  }
  // Commit both host buffers only after every precondition is verified.
  std::memcpy(compda, staged_compda_.data(), staged_compda_.size() * sizeof(float));
  std::memcpy(ac2, staged_ac2_.data(), staged_ac2_.size() * sizeof(float));
  drop_step();
  return true;
}

bool S2Session::srfb_to_host(const void* owner, float* ebig, int64_t mdc, int64_t ntf, int64_t mcgrd,
                             std::string* err) {
  std::lock_guard<std::mutex> lock(mu_);
  if (owner_ != owner) {
    if (err) *err = "s2 session: this handle does not own the solved state";
    return false;
  }
  if (!have_step_ || !have_state_ || !srfbeat_ || !gen_) {
    if (err) *err = "s2 session: no solved SRFBEAT-stage state to hand over";
    return false;
  }
  const s2::S2Params& p = gen_->c().p;
  if (!ebig || mdc != p.mdc || mcgrd != p.mcgrd || ntf != staged_ntf_ || ntf < 1 ||
      staged_ebig_.size() != static_cast<size_t>(mdc) * static_cast<size_t>(ntf) * static_cast<size_t>(mcgrd)) {
    if (err) *err = "s2 session: SRFB.EBIG destination does not have the shape (MDC, NTF, MCGRD) of the solve";
    return false;
  }
  std::memcpy(ebig, staged_ebig_.data(), staged_ebig_.size() * sizeof(float));
  drop_step();
  return true;
}

#endif  // strict profile

}  // namespace swg
