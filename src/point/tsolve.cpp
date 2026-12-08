#include "point/tsolve.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

namespace swg {
namespace {

// MAX(1.E-20, x) as gfortran evaluates it (x if x > 1.E-20, else 1.E-20; also for NaN)
inline float max_tiny(float x) { return x > 1.e-20f ? x : 1.e-20f; }

// SWAN 41.51 ocpmix.ftn:2070-2078 EQREAL. With EPS = EPSILON*|a-b| (or TINY when that is 0) the
// inner test |a-b| < EPS can only hold for |a-b| = 0, which takes the other branch: EQREAL is
// exactly |a-b| <= TINY(1.). Written out literally.
inline bool eqreal(float a, float b) {
  const float tiny = 1.17549435e-38f, epsilon = 1.1920929e-07f;
  float eps = epsilon * std::fabs(a - b);
  if (eps == 0.f) eps = tiny;
  if (std::fabs(a - b) > tiny) return std::fabs(a - b) < eps;
  return true;
}

}  // namespace

// SWAN 41.51 swancom1.ftn:5075-5109 INSAC
void transport_insac(const TInput& in, const uint8_t* wet, const uint8_t* visited, const real* mom, TConv* c) {
  for (int32_t k = 0; k < in.mcgrd; ++k) {
    if (!visited[k]) continue;
    const size_t i = static_cast<size_t>(k);
    if (wet[k]) {
      const float sme_b = mom[2 * i] * in.frintf * in.ddir;
      const float sme_t = mom[2 * i + 1] * in.frintf * in.ddir;
      if (sme_b <= 0.f) {
        c->sacc2[i] = 1.e-20f;
        c->hsac2[i] = 1.e-20f;
      } else {
        c->sacc2[i] = max_tiny(sme_t / sme_b);
        c->hsac2[i] = max_tiny(4.f * std::sqrt(sme_b));
      }
    } else {
      c->sacc2[i] = 0.f;
      c->hsac2[i] = 0.f;
    }
  }
}

// SWAN 41.51 swancom1.ftn:9770-9920 SWSTPC (IQCM = 0, NPTST = 0, serial). The three grid loops act
// on one point each, so they are fused per point; the counters are order-free integers.
void transport_swstpc(const TInput& in, const uint8_t* wet, const uint8_t* visited, const real* mom, TConv* c, TIterRecord* rec) {
  const float pi2 = 2.f * in.pi;
  auto P = [&](int n) { return in.pnums[static_cast<size_t>(n - 1)]; };
  int32_t wetgrd = 0, iaccur = 0;
  int64_t nonfinite = 0;
  for (int32_t k = 0; k < in.mcgrd; ++k) {
    if (!visited[k]) continue;
    const size_t i = static_cast<size_t>(k);
    c->delhs[i] = 0.f;
    c->deltm[i] = 0.f;
    if (!wet[k]) {
      c->hsac0[i] = 0.f;
      c->hsac1[i] = 0.f;
      c->sacc0[i] = 0.f;
      c->sacc1[i] = 0.f;
      continue;
    }
    c->hsac0[i] = max_tiny(c->hsac1[i]);
    c->hsac1[i] = max_tiny(c->hsac2[i]);
    c->sacc0[i] = max_tiny(c->sacc1[i]);
    c->sacc1[i] = max_tiny(c->sacc2[i]);
    ++wetgrd;
    if (!std::isfinite(mom[2 * i]) || !std::isfinite(mom[2 * i + 1])) ++nonfinite;
    const float xmom0 = mom[2 * i] * in.frintf * in.ddir;
    const float xmom1 = mom[2 * i + 1] * in.frintf * in.ddir;
    if (xmom0 > 0.f) {
      c->hsac2[i] = max_tiny(4.f * std::sqrt(xmom0));
      c->sacc2[i] = max_tiny(xmom1 / xmom0);
    } else {
      c->hsac2[i] = 1.e-20f;
      c->sacc2[i] = 1.e-20f;
    }
    const float hsabs = std::fabs(c->hsac2[i] - c->hsac1[i]);
    const float hsrel = hsabs / c->hsac2[i];
    const float tmabs = std::fabs((pi2 / c->sacc2[i]) - (pi2 / c->sacc1[i]));
    const float tmrel = tmabs / c->sacc2[i];
    const float hsdifo = c->hsdifc[i];
    c->hsdifc[i] = 0.5f * (c->hsac2[i] - c->hsac0[i]);
    const float hscurv = std::fabs(c->hsdifc[i] - hsdifo) / c->hsac2[i];
    const float tmdifo = c->tmdifc[i];
    c->tmdifc[i] = 0.5f * (c->sacc2[i] - c->sacc0[i]);
    const float tmcurv = std::fabs(c->tmdifc[i] - tmdifo) / c->sacc2[i];
    c->delhs[i] = hsabs;
    c->deltm[i] = (eqreal(c->sacc1[i], 1.e-20f) || eqreal(c->sacc2[i], 1.e-20f)) ? 0.f : tmabs;
    const bool lconv = (hsabs <= P(2) || (hsrel <= P(1) && hscurv <= P(15))) && (tmcurv <= P(16) && (tmrel <= P(1) || tmabs <= P(3)));
    if (lconv) ++iaccur;
  }
  rec->iaccur = iaccur;
  rec->wetgrd = wetgrd;
  rec->nonfinite = nonfinite;
  // ACCUR = CEILING(REAL(IACCUR) * 10000. / REAL(WETGRD))/100.
  const float ratio = static_cast<float>(iaccur) * 10000.f / static_cast<float>(wetgrd);
  rec->ratio = ratio;
  rec->accur = static_cast<float>(static_cast<int32_t>(std::ceil(ratio))) / 100.f;
}

TSolver::TSolver(const TInput& in, const TTables& tab, TExec* ex, const TSolveConfig& cfg, int32_t ncase)
    : in_(in), tab_(tab), ex_(ex), cfg_(cfg), ncase_(ncase), dev_conv_(ex && ex->has_device_conv()) {
  const size_t np = static_cast<size_t>(in.mcgrd);
  wet_.assign(np, 0);
  visited_.assign(np, 0);
  const float* dep2 = in.col(in.jdp2);
  for (size_t k = 0; k < np; ++k) wet_[k] = dep2[k] > in.depmin ? 1 : 0;
  for (int64_t i = 0; i < static_cast<int64_t>(in.mxc) * in.myc; ++i) visited_[static_cast<size_t>(in.kgrpnt[i] - 1)] = 1;
  const int32_t jcol[kNumCols] = {in.jhs, in.jubot, in.jpbot, in.jqb, in.jursel, in.jbiph};
  for (int32_t c = 0; c < kNumCols; ++c)
    if (std::find(in.zero_cols.begin(), in.zero_cols.end(), jcol[c]) != in.zero_cols.end()) zero_mask_ |= 1u << c;
  conv_.resize(static_cast<size_t>(ncase));
  if (!dev_conv_) mom_.assign(static_cast<size_t>(ncase) * np * 2, real(0));
  conv_sum_.assign(static_cast<size_t>(ncase), ConvCaseSummary{});
  delhs_tmp_.assign(np, real(0));
  deltm_tmp_.assign(np, real(0));
  conv_params_.frintf = in.frintf;
  conv_params_.ddir = in.ddir;
  conv_params_.pi2 = 2.f * in.pi;
  conv_params_.p1 = in.pnums[0];
  conv_params_.p2 = in.pnums[1];
  conv_params_.p3 = in.pnums[2];
  conv_params_.p4 = in.pnums[3];
  conv_params_.p15 = in.pnums[14];
  conv_params_.p16 = in.pnums[15];
  conv_params_.p21 = in.pnums[20];
  conv_params_.itermx = in.itermx;
  conv_params_.mutant = cfg.conv_mutant;
  log_.resize(static_cast<size_t>(ncase));
  // no host allocation inside the iteration loop (R1): the log has its final capacity now
  for (auto& l : log_) l.reserve(static_cast<size_t>(std::max(in.itermx, cfg.force_iterations)) + 1);
  begun_.assign(static_cast<size_t>(ncase), 0);
  active_list_.reserve(static_cast<size_t>(ncase));
  case_active_.assign(static_cast<size_t>(ncase), 0);
  case_status_.assign(static_cast<size_t>(ncase), kCaseRetired);
  case_nonfinite_.assign(static_cast<size_t>(ncase), 0);
  case_fail_iter_.assign(static_cast<size_t>(ncase), 0);
  // the non-default execution orders (cpu tests) get their arrays now, not in the loop
  if (cfg.order != kOrderLevels) {
    size_t nmax = 0;
    for (int s = 0; s < 4; ++s) {
      order_[s].reserve(tab.level_tasks[s].size());
      nmax = std::max(nmax, tab.level_tasks[s].size());
    }
    if (cfg.order == kOrderTopo) {
      topo_at_.assign(np, -1);
      topo_indeg_.assign(nmax, 0);
      topo_ready_.assign(nmax, 0);
      topo_succ_.assign(4 * nmax, 0);
      topo_sptr_.assign(nmax + 1, 0);
    }
  }
}

bool TSolver::begin(std::string* err) {
  if (fatal_) {
    if (err) *err = fatal_err_;
    return false;
  }
  if (dev_conv_) {
    if (!ex_->conv_begin(conv_params_, err)) return false;
  } else {
    const size_t np = static_cast<size_t>(in_.mcgrd);
    if (!ex_->moments(mom_.data(), err)) return false;
    for (int32_t c = 0; c < ncase_; ++c) {
      TConv& cv = conv_[static_cast<size_t>(c)];
      // swancom1.ftn:1144-1151
      cv.hsac1.assign(np, 99999.f);
      cv.hsac2.assign(np, 0.f);
      cv.sacc1.assign(np, 0.f);
      cv.sacc2.assign(np, 0.f);
      cv.hsac0.assign(np, 0.f);
      cv.sacc0.assign(np, 0.f);
      cv.hsdifc.assign(np, 0.f);
      cv.tmdifc.assign(np, 0.f);
      cv.delhs.assign(np, 0.f);
      cv.deltm.assign(np, 0.f);
      transport_insac(in_, wet_.data(), visited_.data(), &mom_[static_cast<size_t>(c) * np * 2], &cv);
    }
  }
  for (int32_t c = 0; c < ncase_; ++c) {
    log_[static_cast<size_t>(c)].clear();
    begun_[static_cast<size_t>(c)] = 0;
    case_status_[static_cast<size_t>(c)] = kCaseRetired;
    case_nonfinite_[static_cast<size_t>(c)] = 0;
    case_fail_iter_[static_cast<size_t>(c)] = 0;
  }
  iter_ = 0;
  active_list_.clear();
  std::fill(case_active_.begin(), case_active_.end(), uint8_t(0));
  if (!cfg_.initial_active.empty()) {
    for (int32_t c : cfg_.initial_active) {
      if (c < 0 || c >= ncase_ || case_active_[static_cast<size_t>(c)] != 0) {
        if (err) *err = "transport solve: invalid or duplicate initial active slot " + std::to_string(c);
        return false;
      }
      case_active_[static_cast<size_t>(c)] = 1;
      case_status_[static_cast<size_t>(c)] = kCaseActive;
      active_list_.push_back(c);
    }
    if (!ex_->set_active(active_list_.data(), static_cast<int32_t>(active_list_.size()), err)) return false;
  } else {
    for (int32_t c = 0; c < ncase_; ++c) {
      case_active_[static_cast<size_t>(c)] = 1;
      case_status_[static_cast<size_t>(c)] = kCaseActive;
      active_list_.push_back(c);
    }
    if (ex_->active_count() != ncase_) {
      if (!ex_->set_active(active_list_.data(), ncase_, err)) return false;
    }
  }
  return true;
}

bool TSolver::make_orders(std::string* err) {
  for (int s = 0; s < 4; ++s) {
    std::vector<int32_t>& o = order_[s];
    o.clear();
    const std::vector<TTask>& tk = tab_.level_tasks[s];
    const int32_t n = static_cast<int32_t>(tk.size());
    if (cfg_.order == kOrderLevels || n == 0) continue;
    o.resize(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) o[static_cast<size_t>(i)] = i;
    std::mt19937 rng(cfg_.seed * 7919u + static_cast<uint32_t>(iter_) * 31u + static_cast<uint32_t>(s));
    if (cfg_.order == kOrderSerial) {
      std::sort(o.begin(), o.end(), [&](int32_t a, int32_t b) { return tk[static_cast<size_t>(a)].rank < tk[static_cast<size_t>(b)].rank; });
    } else if (cfg_.order == kOrderShuffled) {
      const std::vector<int32_t>& lp = tab_.sched[s].level_ptr;
      for (size_t l = 0; l + 1 < lp.size(); ++l) std::shuffle(o.begin() + lp[l], o.begin() + lp[l + 1], rng);
    } else {  // kOrderTopo: Kahn's algorithm with a random choice among the ready tasks (preallocated work arrays)
      std::vector<int32_t>&at = topo_at_, &indeg = topo_indeg_, &ready = topo_ready_, &succ = topo_succ_, &sptr = topo_sptr_;
      std::fill(at.begin(), at.end(), -1);
      for (int32_t i = 0; i < n; ++i) at[static_cast<size_t>(tk[static_cast<size_t>(i)].k[0] - 1)] = i;
      for (int32_t i = 0; i < n; ++i) sptr[static_cast<size_t>(i)] = indeg[static_cast<size_t>(i)] = 0;
      sptr[static_cast<size_t>(n)] = 0;
      // read-after-write edges writer w -> reader i; pass 0 counts, pass 1 fills the CSR rows
      for (int pass = 0; pass < 2; ++pass) {
        for (int32_t i = 0; i < n; ++i) {
          const TTask& t = tk[static_cast<size_t>(i)];
          if (t.flags & (kTDry | kTNoUpwind | kTNoBins)) continue;  // reads no other point
          const int32_t nread = (t.flags & kTSordup) ? 4 : 2;
          const int32_t src[4] = {t.k[1], t.k[2], t.k[5], t.k[6]};
          for (int32_t j = 0; j < nread; ++j) {
            const int32_t w = src[j] > 1 ? at[static_cast<size_t>(src[j] - 1)] : -1;
            if (w < 0 || w == i) continue;
            if (pass == 0) {
              ++sptr[static_cast<size_t>(w) + 1];
              ++indeg[static_cast<size_t>(i)];
            } else {
              succ[static_cast<size_t>(sptr[static_cast<size_t>(w)]++)] = i;
            }
          }
        }
        if (pass == 0) {
          for (int32_t i = 0; i < n; ++i) sptr[static_cast<size_t>(i) + 1] += sptr[static_cast<size_t>(i)];
        } else {
          for (int32_t i = n; i > 0; --i) sptr[static_cast<size_t>(i)] = sptr[static_cast<size_t>(i) - 1];
          sptr[0] = 0;
        }
      }
      size_t nready = 0, pos = 0;
      for (int32_t i = 0; i < n; ++i)
        if (indeg[static_cast<size_t>(i)] == 0) ready[nready++] = i;
      while (nready > 0) {
        const size_t pick = static_cast<size_t>(rng() % nready);
        const int32_t i = ready[pick];
        ready[pick] = ready[--nready];
        o[pos++] = i;
        for (int32_t e = sptr[static_cast<size_t>(i)]; e < sptr[static_cast<size_t>(i) + 1]; ++e) {
          const int32_t j = succ[static_cast<size_t>(e)];
          if (--indeg[static_cast<size_t>(j)] == 0) ready[nready++] = j;
        }
      }
      if (pos != static_cast<size_t>(n)) {
        // never a silent fallback to the level order (ADR-0002 row 4): name one task of a cycle
        int32_t w = -1;
        for (int32_t i = 0; i < n && w < 0; ++i)
          if (indeg[static_cast<size_t>(i)] > 0) w = i;
        if (err)
          *err = "topological order of sweep " + std::to_string(s + 1) + ": " + std::to_string(static_cast<size_t>(n) - pos) + " of " + std::to_string(n) +
                 " tasks are on or behind a dependency cycle (cycle witness: task rank " + std::to_string(tk[static_cast<size_t>(w)].rank) + " at point k=" +
                 std::to_string(tk[static_cast<size_t>(w)].k[0]) + " still waits for " + std::to_string(indeg[static_cast<size_t>(w)]) + " writer(s))";
        return false;
      }
    }
    // attestation of the order that runs: sweeps with an explicit order, tasks not at their level-order position
    ++order_sweeps_;
    for (int32_t i = 0; i < n; ++i) order_displaced_ += o[static_cast<size_t>(i)] != i;
  }
  return true;
}

bool TSolver::begin_iteration(std::string* err) {
  if (fatal_) {
    if (err) *err = fatal_err_;
    return false;
  }
  ++iter_;
  for (int32_t c : active_list_) begun_[static_cast<size_t>(c)] = iter_;
  if (!make_orders(err)) return false;
  // swancom1.ftn:1495-1529: the dissipation/leak/... columns and JQB are cleared for every active case
  if (zero_mask_ != 0 && !ex_->zero_cols(zero_mask_, err)) return false;
  return true;
}

bool TSolver::sweep(int s, std::string* err) {
  if (fatal_) {
    if (err) *err = fatal_err_;
    return false;
  }
  TParams p = tab_.params;
  // swancom1.ftn:3455: first-guess predictor in iteration 1 of a stationary solve
  p.predictor = (in_.icond != 4 && iter_ == 1 && in_.nstatc == 0) ? 1 : 0;
  p.stop_after = kPhAll;
  p.mutant = cfg_.kernel_mutant;
  return ex_->sweep(s, p, order_[s].empty() ? nullptr : order_[s].data(), err);
}

bool TSolver::end_iteration(std::string* err) {
  if (fatal_) {
    if (err) *err = fatal_err_;
    return false;
  }
  std::string cerr;
  if (dev_conv_) {
    if (!ex_->conv_step(conv_params_, iter_, cfg_.force_iterations > 0, conv_sum_.data(), &cerr)) {
      fatal_ = true;
      fatal_err_ = cerr.empty() ? "transport solve: convergence step failed; solver poisoned" : cerr;
      if (err) *err = fatal_err_;
      return false;
    }
  } else {
    const size_t np = static_cast<size_t>(in_.mcgrd);
    if (!ex_->moments(mom_.data(), &cerr)) {
      fatal_ = true;
      fatal_err_ = cerr.empty() ? "transport solve: moments download failed; solver poisoned" : cerr;
      if (err) *err = fatal_err_;
      return false;
    }
    const float p21 = in_.pnums[20], p4 = in_.pnums[3];
    for (int32_t c : active_list_) {
      TIterRecord hrec;
      hrec.iter = iter_;
      transport_swstpc(in_, wet_.data(), visited_.data(), &mom_[static_cast<size_t>(c) * np * 2], &conv_[static_cast<size_t>(c)], &hrec);
      ConvCaseSummary sum{};
      sum.iaccur = hrec.iaccur;
      sum.wetgrd = hrec.wetgrd;
      sum.nonfinite = static_cast<uint32_t>(hrec.nonfinite);
      sum.ratio = hrec.ratio;
      sum.accur = hrec.accur;
      // swancom1.ftn:2348-2349: IF ((ITER.NE.1 .OR. PNUMS(21).EQ.0.) .AND. ACCUR.GE.PNUMS(4)) GOTO 470
      sum.stop = ((iter_ != 1 || p21 == 0.f) && hrec.accur >= p4) ? 1 : 0;
      conv_sum_[static_cast<size_t>(c)] = sum;
    }
  }
  bool any_retired = false;
  int32_t first_fail_slot = -1;
  for (int32_t c : active_list_) {
    const ConvCaseSummary& sum = conv_sum_[static_cast<size_t>(c)];
    TIterRecord rec;
    rec.iter = iter_;
    rec.iaccur = sum.iaccur;
    rec.wetgrd = sum.wetgrd;
    rec.nonfinite = static_cast<int64_t>(sum.nonfinite);
    rec.ratio = sum.ratio;
    rec.accur = sum.accur;
    if (rec.nonfinite != 0) {
      rec.stop = false;
      log_[static_cast<size_t>(c)].push_back(rec);
      case_status_[static_cast<size_t>(c)] = kCaseFailedNonFinite;
      case_nonfinite_[static_cast<size_t>(c)] = rec.nonfinite;
      case_fail_iter_[static_cast<size_t>(c)] = iter_;
      case_active_[static_cast<size_t>(c)] = 0;
      any_retired = true;
      if (first_fail_slot < 0) first_fail_slot = c;
      continue;
    }
    rec.stop = sum.stop != 0;
    log_[static_cast<size_t>(c)].push_back(rec);
    bool done;
    if (cfg_.force_iterations > 0) done = iter_ >= cfg_.force_iterations;
    else done = rec.stop || iter_ >= in_.itermx;
    if (done) {
      case_status_[static_cast<size_t>(c)] = rec.stop ? kCaseConverged : kCaseMaxIter;
      case_active_[static_cast<size_t>(c)] = 0;
      any_retired = true;
    } else {
      case_status_[static_cast<size_t>(c)] = kCaseActive;
    }
  }
  if (any_retired) {
    // Compact active_list_ in place preserving order (ZERO allocation!)
    size_t w = 0;
    for (size_t i = 0; i < active_list_.size(); ++i) {
      const int32_t c = active_list_[i];
      if (case_active_[static_cast<size_t>(c)]) active_list_[w++] = c;
    }
    active_list_.resize(w);
    std::string aerr;
    if (!ex_->set_active(active_list_.empty() ? nullptr : active_list_.data(), static_cast<int32_t>(active_list_.size()), &aerr)) {
      fatal_ = true;
      fatal_err_ = aerr.empty() ? "transport solve: active list update failed; solver poisoned" : aerr;
      if (err) *err = fatal_err_;
      return false;
    }
  }
  // Single-case solves fail fast (preserving hosted & lockstep contract); multi-slot batches isolate
  // failed slots cleanly via case_status() so healthy peers finish all iterations and materialize exact state.
  if (first_fail_slot >= 0 && ncase_ == 1) {
    if (err)
      *err = "transport solve: non-finite action at " + std::to_string(case_nonfinite_[static_cast<size_t>(first_fail_slot)]) +
             " wet points in iteration " + std::to_string(iter_);
    return false;
  }
  return true;
}

bool TSolver::run(std::string* err) {
  while (!all_finished()) {
    if (!begin_iteration(err)) return false;
    for (int s = 0; s < 4; ++s)
      if (!sweep(s, err)) return false;
    if (!end_iteration(err)) return false;
  }
  return finish(err);
}

bool TSolver::finish(std::string* err) {
  if (fatal_) {
    if (err) *err = fatal_err_;
    return false;
  }
  unsigned long long cnt[kTNumCounters] = {};
  if (!ex_->counters(cnt, err)) return false;
  static const char* const what[kTNumUncovered] = {"SPREDT negative first guess clamped", "SOLMAT pivot guard", "STRSD outflow through the lower sector edge",
                                                   "STRSD outflow through the upper sector edge",
                                                   "SINTGRL ETOT > 0 with UB2 or AB2 not positive"};
  for (int32_t i = 0; i < kTNumUncovered; ++i) {
    // covered arm (TSolveConfig::cover_intgrl_underflow): counted and reported by the caller, not a failure
    if (kTUncovered[i] == kTCntIntgrlUnderflow && cfg_.cover_intgrl_underflow) continue;
    if (cnt[kTUncovered[i]] != 0) {
      if (err)
        *err = std::string("transport solve: an arm without an oracle fixture was taken (") + what[i] + ": " + std::to_string(cnt[kTUncovered[i]]) +
               " events); the result is not kept";
      return false;
    }
  }
  int32_t nfail = 0, first_fail = -1;
  for (int32_t c = 0; c < ncase_; ++c) {
    if (case_failed(c)) {
      ++nfail;
      if (first_fail < 0) first_fail = c;
    }
  }
  if (nfail > 0) {
    if (err)
      *err = "transport solve: " + std::to_string(nfail) + " of " + std::to_string(ncase_) +
             " case(s) failed with non-finite action (first: slot " + std::to_string(first_fail) + ", " +
             std::to_string(case_nonfinite_[static_cast<size_t>(first_fail)]) + " wet points in iteration " +
             std::to_string(case_fail_iter_[static_cast<size_t>(first_fail)]) + ")";
    return false;
  }
  return true;
}

bool TSolver::materialize(int32_t icase, const real* devcols, int32_t iters_begun, int32_t iters_done, float* compda,
                          std::string* err) const {
  if (fatal_) {
    if (err) *err = fatal_err_;
    return false;
  }
  if (icase < 0 || icase >= ncase_) {
    if (err) *err = "transport solve materialize: case index out of range";
    return false;
  }
  if (case_failed(icase)) {
    if (err)
      *err = "transport solve materialize: slot " + std::to_string(icase) + " failed with non-finite action (" +
             std::to_string(case_nonfinite_[static_cast<size_t>(icase)]) + " wet points in iteration " +
             std::to_string(case_fail_iter_[static_cast<size_t>(icase)]) + ")";
    return false;
  }
  if (!devcols || !compda) {
    if (err) *err = "transport solve materialize: null buffer pointer";
    return false;
  }
  // Atomic staging: fetch DELHS/DELTM into staging buffers FIRST; NEVER mutate caller's `compda` on failure!
  const size_t np = static_cast<size_t>(in_.mcgrd);
  if (iters_done >= 1) {
    if (dev_conv_) {
      if (!ex_->download_conv_del(icase, delhs_tmp_.data(), deltm_tmp_.data(), err)) return false;
    } else {
      const TConv& cv = conv_[static_cast<size_t>(icase)];
      if (cv.delhs.size() < np || cv.deltm.size() < np) {
        if (err) *err = "transport solve materialize: host convergence arrays not initialized";
        return false;
      }
      std::memcpy(delhs_tmp_.data(), cv.delhs.data(), np * sizeof(real));
      std::memcpy(deltm_tmp_.data(), cv.deltm.data(), np * sizeof(real));
    }
  }
  auto col = [&](int32_t j) { return compda + static_cast<size_t>(j - 1) * np; };
  if (iters_begun >= 1)
    for (int32_t z : in_.zero_cols) std::memset(col(z), 0, np * sizeof(float));
  const int32_t jcol[kNumCols] = {in_.jhs, in_.jubot, in_.jpbot, in_.jqb, in_.jursel, in_.jbiph};
  for (int32_t c = 0; c < kNumCols; ++c) std::memcpy(col(jcol[c]), devcols + static_cast<size_t>(c) * np, np * sizeof(float));
  if (iters_done >= 1) {
    float* dhs = col(in_.jdhs);
    float* dtm = col(in_.jdtm);
    for (size_t k = 0; k < np; ++k)
      if (visited_[k]) {
        dhs[k] = delhs_tmp_[k];
        dtm[k] = deltm_tmp_[k];
      }
  }
  return true;
}

}  // namespace swg
