#include "point/m1pos_solve.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

namespace swg {

M1PosSolver::M1PosSolver(const M1PosInput& in, const M1PosTables& tab, M1PosExec* ex, const M1PosSolveConfig& cfg, int32_t ncase)
    : in_(in), tab_(tab), ex_(ex), cfg_(cfg), ncase_(ncase), dev_conv_(ex && ex->has_device_conv()) {
  const TInput& t = in.t;
  const size_t np = static_cast<size_t>(t.mcgrd);
  wet_.assign(np, 0);
  visited_.assign(np, 0);
  const float* dep2 = t.col(t.jdp2);
  for (size_t k = 0; k < np; ++k) wet_[k] = dep2[k] > t.depmin ? 1 : 0;
  for (int64_t i = 0; i < static_cast<int64_t>(t.mxc) * t.myc; ++i) visited_[static_cast<size_t>(t.kgrpnt[i] - 1)] = 1;

  // Base zero mask from zero_cols + explicit JURSEL/JBIPH zeroing when ITRIAD > 0 (swancom1.ftn:1526-1533)
  const int32_t jcol[kNumCols] = {t.jhs, t.jubot, t.jpbot, t.jqb, t.jursel, t.jbiph};
  for (int32_t c = 0; c < kNumCols; ++c)
    if (std::find(t.zero_cols.begin(), t.zero_cols.end(), jcol[c]) != t.zero_cols.end()) zero_mask_ |= (1u << c);
  if (t.itriad > 0) {
    zero_mask_ |= (1u << kColURSELL);
    zero_mask_ |= (1u << kColBIPH);
  }

  conv_.resize(static_cast<size_t>(ncase));
  if (!dev_conv_) mom_.assign(static_cast<size_t>(ncase) * np * 2, 0.f);
  conv_sum_.assign(static_cast<size_t>(ncase), ConvCaseSummary{});
  delhs_tmp_.assign(np, real(0));
  deltm_tmp_.assign(np, real(0));
  conv_params_.frintf = t.frintf;
  conv_params_.ddir = t.ddir;
  conv_params_.pi2 = 2.f * t.pi;
  conv_params_.p1 = t.pnums[0];
  conv_params_.p2 = t.pnums[1];
  conv_params_.p3 = t.pnums[2];
  conv_params_.p4 = t.pnums[3];
  conv_params_.p15 = t.pnums[14];
  conv_params_.p16 = t.pnums[15];
  conv_params_.p21 = t.pnums[20];
  conv_params_.itermx = t.itermx;
  conv_params_.mutant = cfg.conv_mutant;

  log_.resize(static_cast<size_t>(ncase));
  const size_t max_it = static_cast<size_t>(std::max(t.itermx, cfg.force_iterations)) + 1;
  for (auto& l : log_) l.reserve(max_it);
  attest_.reserve(max_it);
  begun_.assign(static_cast<size_t>(ncase), 0);
  active_list_.reserve(static_cast<size_t>(ncase));
  case_active_.assign(static_cast<size_t>(ncase), 0);
  case_status_.assign(static_cast<size_t>(ncase), kCaseRetired);
  case_nonfinite_.assign(static_cast<size_t>(ncase), 0);
  case_fail_iter_.assign(static_cast<size_t>(ncase), 0);

  if (cfg.order != kOrderLevels) {
    size_t nmax = 0;
    for (int s = 0; s < 4; ++s) {
      order_[s].reserve(tab.t.level_tasks[s].size());
      nmax = std::max(nmax, tab.t.level_tasks[s].size());
    }
    if (cfg.order == kOrderTopo) {
      topo_at_.assign(np, -1);
      topo_indeg_.assign(nmax, 0);
      topo_ready_.assign(nmax, 0);
      topo_succ_.assign(6 * nmax, 0);  // upwind_depth <= 3 (PROPSC=3 S&L reads up to 6 upwind AC2 points)
      topo_sptr_.assign(nmax + 1, 0);
    }
  }
}

bool M1PosSolver::begin(std::string* err) {
  if (fatal_) {
    if (err) *err = fatal_err_;
    return false;
  }
  if (in_.t.iquad == 51 || in_.t.iquad == 52 || in_.t.iquad == 53) {
    std::string sup_why;
    if (!m1pos_supported(in_, &sup_why)) {
      fatal_ = true;
      fatal_err_ = "m1pos solve: " + sup_why;
      if (err) *err = fatal_err_;
      return false;
    }
  }
  if (ex_ && ex_->ndepth() > 1 && !dev_conv_) {
    fatal_ = true;
    fatal_err_ = "m1pos solve: ndepth > 1 requires per-slot device convergence (host base-mask fallback refused)";
    if (err) *err = fatal_err_;
    return false;
  }
  const TInput& t = in_.t;
  const size_t np = static_cast<size_t>(t.mcgrd);
  if (dev_conv_) {
    if (!ex_->conv_begin(conv_params_, err)) return false;
  } else {
    if (!ex_->moments(mom_.data(), err)) return false;
    for (int32_t c = 0; c < ncase_; ++c) {
      TConv& cv = conv_[static_cast<size_t>(c)];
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
      transport_insac(t, wet_.data(), visited_.data(), &mom_[static_cast<size_t>(c) * np * 2], &cv);
    }
  }
  for (int32_t c = 0; c < ncase_; ++c) {
    log_[static_cast<size_t>(c)].clear();
    begun_[static_cast<size_t>(c)] = 0;
    case_status_[static_cast<size_t>(c)] = kCaseRetired;
    case_nonfinite_[static_cast<size_t>(c)] = 0;
    case_fail_iter_[static_cast<size_t>(c)] = 0;
  }
  attest_.clear();
  iter_ = 0;
  active_list_.clear();
  std::fill(case_active_.begin(), case_active_.end(), uint8_t(0));
  if (!cfg_.initial_active.empty()) {
    for (int32_t c : cfg_.initial_active) {
      if (c < 0 || c >= ncase_ || case_active_[static_cast<size_t>(c)] != 0) {
        if (err) *err = "m1pos solve: invalid or duplicate initial active slot " + std::to_string(c);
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

bool M1PosSolver::make_orders(std::string* err) {
  for (int s = 0; s < 4; ++s) {
    std::vector<int32_t>& o = order_[s];
    o.clear();
    const std::vector<TTask>& tk = tab_.t.level_tasks[s];
    const int32_t n = static_cast<int32_t>(tk.size());
    if (cfg_.order == kOrderLevels || n == 0) continue;
    o.resize(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) o[static_cast<size_t>(i)] = i;
    std::mt19937 rng(cfg_.seed * 7919u + static_cast<uint32_t>(iter_) * 31u + static_cast<uint32_t>(s));
    if (cfg_.order == kOrderSerial) {
      std::sort(o.begin(), o.end(), [&](int32_t a, int32_t b) { return tk[static_cast<size_t>(a)].rank < tk[static_cast<size_t>(b)].rank; });
    } else if (cfg_.order == kOrderShuffled) {
      const std::vector<int32_t>& lp = tab_.t.sched[s].level_ptr;
      for (size_t l = 0; l + 1 < lp.size(); ++l) std::shuffle(o.begin() + lp[l], o.begin() + lp[l + 1], rng);
    } else {
      std::vector<int32_t>&at = topo_at_, &indeg = topo_indeg_, &ready = topo_ready_, &succ = topo_succ_, &sptr = topo_sptr_;
      std::fill(at.begin(), at.end(), -1);
      for (int32_t i = 0; i < n; ++i) at[static_cast<size_t>(tk[static_cast<size_t>(i)].k[0] - 1)] = i;
      for (int32_t i = 0; i < n; ++i) sptr[static_cast<size_t>(i)] = indeg[static_cast<size_t>(i)] = 0;
      sptr[static_cast<size_t>(n)] = 0;
      for (int pass = 0; pass < 2; ++pass) {
        for (int32_t i = 0; i < n; ++i) {
          const TTask& t = tk[static_cast<size_t>(i)];
          if (t.flags & (kTDry | kTNoUpwind | kTNoBins)) continue;
          const bool is_sl = tab_.has_sl && i < static_cast<int32_t>(tab_.sl_tasks[s].size()) &&
                             tab_.sl_tasks[s][static_cast<size_t>(i)].active != 0;
          const int32_t nread = is_sl ? 6 : ((t.flags & kTSordup) ? 4 : 2);
          const int32_t k8 = is_sl ? tab_.sl_tasks[s][static_cast<size_t>(i)].k[0] : 1;
          const int32_t k9 = is_sl ? tab_.sl_tasks[s][static_cast<size_t>(i)].k[1] : 1;
          const int32_t src[6] = {t.k[1], t.k[2], t.k[5], t.k[6], k8, k9};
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
        if (err) *err = "m1pos topological order: dependency cycle in sweep " + std::to_string(s + 1);
        return false;
      }
    }
    ++order_sweeps_;
    for (int32_t i = 0; i < n; ++i) order_displaced_ += o[static_cast<size_t>(i)] != i;
  }
  return true;
}

bool M1PosSolver::begin_iteration(std::string* err) {
  if (fatal_) {
    if (err) *err = fatal_err_;
    return false;
  }
  ++iter_;
  for (int32_t c : active_list_) begun_[static_cast<size_t>(c)] = iter_;
  if (!make_orders(err)) return false;
  if ((zero_mask_ != 0 || tab_.extra_zero != 0) && !ex_->zero_cols(zero_mask_, err)) return false;

  // Apply per-iteration TParams + M1PosParams (with all 5 PRECOR iter-1 overrides / iter-2 restores)
  TParams tp = tab_.t.params;
  tp.predictor = (in_.t.icond != 4 && iter_ == 1 && in_.t.nstatc == 0) ? 1 : 0;
  tp.stop_after = kPhAll;
  const M1PosParams mp = m1pos_iter_params(tab_, iter_, cfg_.canary, cfg_.frozen_p, cfg_.adddis_path);
  if (tab_.base.mutant == kM1MutBsbtCoef) tp.mutant = kMutBsbtCoef;
  if (!ex_->set_iter_params(iter_, tp, mp, err)) return false;

  if (attest_.size() < attest_.capacity()) {
    M1PosPrecorAttest a;
    a.iter = iter_;
    a.precor = tab_.precor;
    a.iwind = mp.iwind;
    a.iwcap = mp.iwcap;
    a.iquad = mp.iquad;
    a.pn20 = mp.pn20;
    a.pn30 = mp.pn30;
    attest_.push_back(a);
  }
  return true;
}

bool M1PosSolver::sweep(int s, std::string* err) {
  if (fatal_) {
    if (err) *err = fatal_err_;
    return false;
  }
  return ex_->sweep_batch(s, order_[s].empty() ? nullptr : order_[s].data(), err);
}

bool M1PosSolver::end_iteration(std::string* err) {
  if (fatal_) {
    if (err) *err = fatal_err_;
    return false;
  }
  const TInput& t = in_.t;
  std::string cerr;
  if (dev_conv_) {
    if (!ex_->conv_step(conv_params_, iter_, cfg_.force_iterations > 0, conv_sum_.data(), &cerr)) {
      fatal_ = true;
      fatal_err_ = cerr.empty() ? "m1pos solve: convergence step failed; solver poisoned" : cerr;
      if (err) *err = fatal_err_;
      return false;
    }
  } else {
    const size_t np = static_cast<size_t>(t.mcgrd);
    if (!ex_->moments(mom_.data(), &cerr)) {
      fatal_ = true;
      fatal_err_ = cerr.empty() ? "m1pos solve: moments download failed; solver poisoned" : cerr;
      if (err) *err = fatal_err_;
      return false;
    }
    const float p21 = t.pnums[20], p4 = t.pnums[3];
    for (int32_t c : active_list_) {
      TIterRecord hrec;
      hrec.iter = iter_;
      transport_swstpc(t, wet_.data(), visited_.data(), &mom_[static_cast<size_t>(c) * np * 2], &conv_[static_cast<size_t>(c)], &hrec);
      ConvCaseSummary sum{};
      sum.iaccur = hrec.iaccur;
      sum.wetgrd = hrec.wetgrd;
      sum.nonfinite = static_cast<uint32_t>(hrec.nonfinite);
      sum.ratio = hrec.ratio;
      sum.accur = hrec.accur;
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
    else done = rec.stop || iter_ >= t.itermx;
    if (done) {
      case_status_[static_cast<size_t>(c)] = rec.stop ? kCaseConverged : kCaseMaxIter;
      case_active_[static_cast<size_t>(c)] = 0;
      any_retired = true;
    } else {
      case_status_[static_cast<size_t>(c)] = kCaseActive;
    }
  }

  if (any_retired) {
    size_t w = 0;
    for (size_t i = 0; i < active_list_.size(); ++i) {
      const int32_t c = active_list_[i];
      if (case_active_[static_cast<size_t>(c)]) active_list_[w++] = c;
    }
    active_list_.resize(w);
    std::string aerr;
    if (!ex_->set_active(active_list_.empty() ? nullptr : active_list_.data(), static_cast<int32_t>(active_list_.size()), &aerr)) {
      fatal_ = true;
      fatal_err_ = aerr.empty() ? "m1pos solve: active list update failed; solver poisoned" : aerr;
      if (err) *err = fatal_err_;
      return false;
    }
  }
  // Single-case solves fail fast; multi-slot batches isolate failed slots so healthy peers finish cleanly.
  if (first_fail_slot >= 0 && ncase_ == 1) {
    if (err)
      *err = "m1pos solve: non-finite action at " + std::to_string(case_nonfinite_[static_cast<size_t>(first_fail_slot)]) +
             " wet points in iteration " + std::to_string(iter_);
    return false;
  }
  return true;
}

bool M1PosSolver::finish(std::string* err) {
  if (fatal_) {
    if (err) *err = fatal_err_;
    return false;
  }
  unsigned long long cnt[kM1NumCounters] = {};
  if (!ex_->m1_counters(-1, cnt, err)) return false;
  const std::string unc = m1pos_uncovered_events(cnt);
  if (!unc.empty()) {
    if (err) *err = "m1pos solve: uncovered arm taken (" + unc + "); result not kept";
    return false;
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
      *err = "m1pos solve: " + std::to_string(nfail) + " of " + std::to_string(ncase_) +
             " case(s) failed with non-finite action (first: slot " + std::to_string(first_fail) + ", " +
             std::to_string(case_nonfinite_[static_cast<size_t>(first_fail)]) + " wet points in iteration " +
             std::to_string(case_fail_iter_[static_cast<size_t>(first_fail)]) + ")";
    return false;
  }
  return true;
}

bool M1PosSolver::run(std::string* err) {
  if (fatal_) {
    if (err) *err = fatal_err_;
    return false;
  }
  while (!all_finished()) {
    if (!begin_iteration(err)) return false;
    for (int s = 0; s < 4; ++s)
      if (!sweep(s, err)) return false;
    if (!end_iteration(err)) return false;
  }
  return finish(err);
}

void M1PosSolver::pack_m1cols(const float* compda, real* devcols) const {
  const TInput& t = in_.t;
  const size_t np = static_cast<size_t>(t.mcgrd);
  const int32_t jcol[kNumCols] = {t.jhs, t.jubot, t.jpbot, t.jqb, t.jursel, t.jbiph};
  for (int32_t c = 0; c < kNumCols; ++c)
    std::memcpy(devcols + static_cast<size_t>(c) * np, compda + static_cast<size_t>(jcol[c] - 1) * np, np * sizeof(float));
  for (int32_t i = 0; i < tab_.nextra; ++i)
    std::memcpy(devcols + static_cast<size_t>(kNumCols + i) * np, compda + static_cast<size_t>(tab_.extra_j[i] - 1) * np, np * sizeof(float));
}

bool M1PosSolver::materialize(int32_t icase, const real* devcols, int32_t iters_begun, int32_t iters_done, float* compda,
                              std::string* err, const uint8_t* conv_mask_override) const {
  if (fatal_) {
    if (err) *err = fatal_err_;
    return false;
  }
  if (icase < 0 || icase >= ncase_) {
    if (err) *err = "m1pos solve materialize: case index out of range";
    return false;
  }
  if (case_failed(icase)) {
    if (err)
      *err = "m1pos solve materialize: slot " + std::to_string(icase) + " failed with non-finite action (" +
             std::to_string(case_nonfinite_[static_cast<size_t>(icase)]) + " wet points in iteration " +
             std::to_string(case_fail_iter_[static_cast<size_t>(icase)]) + ")";
    return false;
  }
  if (!devcols || !compda) {
    if (err) *err = "m1pos solve materialize: null buffer pointer";
    return false;
  }
  const TInput& t = in_.t;
  const size_t np = static_cast<size_t>(t.mcgrd);
  // Atomic staging: fetch DELHS/DELTM FIRST so caller `compda` stays untouched on any D2H error!
  if (iters_done >= 1) {
    if (dev_conv_) {
      if (!ex_->download_conv_del(icase, delhs_tmp_.data(), deltm_tmp_.data(), err)) return false;
    } else {
      const TConv& cv = conv_[static_cast<size_t>(icase)];
      if (cv.delhs.size() < np || cv.deltm.size() < np) {
        if (err) *err = "m1pos solve materialize: host convergence arrays not initialized";
        return false;
      }
      std::memcpy(delhs_tmp_.data(), cv.delhs.data(), np * sizeof(real));
      std::memcpy(deltm_tmp_.data(), cv.deltm.data(), np * sizeof(real));
    }
  }
  auto col = [&](int32_t j) { return compda + static_cast<size_t>(j - 1) * np; };
  if (iters_begun >= 1)
    for (int32_t z : t.zero_cols) std::memset(col(z), 0, np * sizeof(float));
  const int32_t jcol[kNumCols] = {t.jhs, t.jubot, t.jpbot, t.jqb, t.jursel, t.jbiph};
  for (int32_t c = 0; c < kNumCols; ++c) std::memcpy(col(jcol[c]), devcols + static_cast<size_t>(c) * np, np * sizeof(float));
  for (int32_t i = 0; i < tab_.nextra; ++i)
    std::memcpy(col(tab_.extra_j[i]), devcols + static_cast<size_t>(kNumCols + i) * np, np * sizeof(float));
  if (iters_done >= 1) {
    float* dhs = col(t.jdhs);
    float* dtm = col(t.jdtm);
    for (size_t k = 0; k < np; ++k) {
      const bool vis = conv_mask_override ? ((conv_mask_override[k] & kConvMaskVisited) != 0u) : (visited_[k] != 0u);
      if (vis) {
        dhs[k] = delhs_tmp_[k];
        dtm[k] = deltm_tmp_[k];
      }
    }
  }
  return true;
}

}  // namespace swg
