// Validation-only CPU SpillPhase / NoSpill replay & snapshot I/O + diff (ADR-0006 §1, §4).
#include "point/tspill_val.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include "core/lane.h"
#include "phys/transport_point.h"
#include "point/texec.h"

namespace swg {
namespace {

constexpr uint32_t kSpillMagic = 0x53504C31u;  // "SPL1"
constexpr int32_t kSpillGuardWords = 16;

template <class LayoutPolicy>
void copy_to_layout(real* dst, const real* src, int32_t mdc, int32_t msc) {
  const int32_t nb = mdc * msc;
  if constexpr (!LayoutPolicy::is_freq_fast) {
    std::memcpy(dst, src, static_cast<size_t>(nb) * sizeof(real));
  } else {
    for (int32_t is = 0; is < msc; ++is)
      for (int32_t id = 0; id < mdc; ++id) dst[id * msc + is] = src[is * mdc + id];
  }
}

template <class LayoutPolicy>
void copy_from_layout(real* dst, const real* src, int32_t mdc, int32_t msc) {
  const int32_t nb = mdc * msc;
  if constexpr (!LayoutPolicy::is_freq_fast) {
    std::memcpy(dst, src, static_cast<size_t>(nb) * sizeof(real));
  } else {
    for (int32_t is = 0; is < msc; ++is)
      for (int32_t id = 0; id < mdc; ++id) dst[is * mdc + id] = src[id * msc + is];
  }
}

template <class LayoutPolicy, class SpillPolicy>
bool exec_cpu_one(const TInput& in, const TTables& tab, const TTask& t, const TParams& p, const real* ac2_in, const real* ac1_in,
                  const real* cols_in, const SpillRunOptions& opt, SpillSnapshot* out, std::string* err) {
  const int32_t np = in.mcgrd, mdc = in.mdc, msc = in.msc, nb = mdc * msc;
  if (t.k[0] < 1 || t.k[0] > np) {
    if (err) *err = "spill_cpu: task k[0] out of range";
    return false;
  }
  if (opt.resident_slot < 0 || opt.resident_slot > 64) {
    if (err) *err = "spill_cpu: resident_slot out of range 0..64";
    return false;
  }
  const int32_t rslot = opt.resident_slot;
  const size_t nslots_case = static_cast<size_t>(rslot) + 1u;
  const size_t per_case_ac = static_cast<size_t>(np) * static_cast<size_t>(nb);
  const size_t per_case_cols = static_cast<size_t>(kNumCols) * static_cast<size_t>(np);
  const int32_t ws_reals = transport_workspace(mdc, msc);
  const int32_t stride = ws_reals + 2 * kSpillGuardWords;

  std::vector<real> ac2(nslots_case * per_case_ac, real(0));
  std::vector<real> ac1(in.nstatc == 1 ? nslots_case * per_case_ac : 0, real(0));
  std::vector<real> cols(nslots_case * per_case_cols, real(0));
  std::vector<real> slot(static_cast<size_t>(stride), std::numeric_limits<real>::quiet_NaN());

  real canary;
  std::memcpy(&canary, &kTCanaryBits, sizeof canary);
  for (int32_t i = 0; i < kSpillGuardWords; ++i) {
    slot[static_cast<size_t>(i)] = canary;
    slot[static_cast<size_t>(stride - 1 - i)] = canary;
  }

  const size_t slot_ac_off = static_cast<size_t>(rslot) * per_case_ac;
  const size_t slot_col_off = static_cast<size_t>(rslot) * per_case_cols;
  for (int i = 0; i < 7; ++i) {
    if (t.k[i] < 1 || t.k[i] > np) continue;
    const size_t off = static_cast<size_t>(t.k[i] - 1) * static_cast<size_t>(nb);
    copy_to_layout<LayoutPolicy>(ac2.data() + slot_ac_off + off, ac2_in + off, mdc, msc);
  }
  const size_t k0 = static_cast<size_t>(t.k[0] - 1);
  if (in.nstatc == 1 && ac1_in) {
    copy_to_layout<LayoutPolicy>(ac1.data() + slot_ac_off + k0 * static_cast<size_t>(nb), ac1_in + k0 * static_cast<size_t>(nb), mdc, msc);
  }
  for (int32_t c = 0; c < kNumCols; ++c) {
    const size_t at = static_cast<size_t>(c) * static_cast<size_t>(np) + k0;
    cols[slot_col_off + at] = cols_in[at];
  }

  out->fp_profile = ActiveFpProfile::name();
  out->backend = "cpu";
  out->layout = LayoutPolicy::name();
  out->mdc = mdc;
  out->msc = msc;
  out->nbins = nb;
  out->header = phys::PhaseSpillHeader{};
  out->prep_mask.assign(static_cast<size_t>(mdc), real(0));
  out->prep_ca.assign(static_cast<size_t>(msc), real(0));
  out->prep_cx.assign(static_cast<size_t>(msc), real(0));
  out->prep_cy.assign(static_cast<size_t>(msc), real(0));
  out->pred_ac2.assign(static_cast<size_t>(nb), real(0));
  out->intgrl_ac2.assign(static_cast<size_t>(nb), real(0));
  out->intgrl_cols.assign(static_cast<size_t>(kNumCols), real(0));
  out->action_mat.assign(static_cast<size_t>(4) * static_cast<size_t>(nb), real(0));
  out->solpre_mat.assign(static_cast<size_t>(4) * static_cast<size_t>(nb), real(0));
  out->solve_ac2.assign(static_cast<size_t>(nb), real(0));
  out->rescale_ac2.assign(static_cast<size_t>(nb), real(0));
  out->exit_ac2.assign(static_cast<size_t>(nb), real(0));
  out->exit_cols.assign(static_cast<size_t>(kNumCols), real(0));
  out->final_ac2.assign(static_cast<size_t>(nb), real(0));
  out->final_cols.assign(static_cast<size_t>(kNumCols), real(0));

#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
  phys::PhaseSpillSink sink{};
  sink.corrupt_phase = opt.corrupt_phase;
  sink.corrupt_bin = opt.corrupt_bin;
  sink.corrupt_delta = opt.corrupt_delta;
  sink.corrupt_zero = opt.corrupt_zero;
#else
  phys::PhaseSpillSinkRO sink{};
#endif
  sink.target_slot = rslot;
  sink.target_task = 0;
  sink.generation = opt.generation;
  sink.header = &out->header;
  sink.prep_mask = out->prep_mask.data();
  sink.prep_ca = out->prep_ca.data();
  sink.prep_cx = out->prep_cx.data();
  sink.prep_cy = out->prep_cy.data();
  sink.pred_ac2 = out->pred_ac2.data();
  sink.intgrl_ac2 = out->intgrl_ac2.data();
  sink.intgrl_cols = out->intgrl_cols.data();
  sink.action_mat = out->action_mat.data();
  sink.solpre_mat = out->solpre_mat.data();
  sink.solve_ac2 = out->solve_ac2.data();
  sink.rescale_ac2 = out->rescale_ac2.data();
  sink.exit_ac2 = out->exit_ac2.data();
  sink.exit_cols = out->exit_cols.data();

  const TTaskGeom tg = task_geom_of(t);
  const TTaskState ts = task_state_of(t);
  std::vector<CaseState> cases(nslots_case);
  CaseState& cs = cases[static_cast<size_t>(rslot)];
  cs.logical_id = opt.logical_id;
  cs.resident_slot = rslot;
  cs.step = opt.step;
  cs.iter = opt.iter;
  cs.params = p;
  cs.predictor = p.predictor;
  cs.first_diag_packed = kNoDiagPacked;

  TViews v{};
  v.ac2 = ac2.data();
  v.ac1 = (in.nstatc == 1) ? ac1.data() : nullptr;
  v.cols = cols.data();
  v.cases = cases.data();
  v.kwave = tab.kwave.data();
  v.cgo = tab.cgo.data();
  v.sinh2 = tab.sinh2.data();
  v.spcsig = in.spcsig;
  v.sigpow = tab.sigpow.data();
  v.ecos = tab.ecos.data();
  v.esin = tab.esin.data();
  v.geom = &tg;
  v.tstate = &ts;
  v.slots = slot.data();
  v.npoint = np;
  v.mdc = mdc;
  v.msc = msc;
  v.nbins = nb;
  v.ntasks = 1;
  v.sweep = opt.sweep;
  v.slot_stride = stride;
  v.slot_guard = kSpillGuardWords;
  v.spill = SpillPolicy::enabled ? static_cast<void*>(&sink) : nullptr;

  // Check pre-guard
  bool pre_ok = true;
  for (int32_t i = 0; i < kSpillGuardWords; ++i) {
    uint32_t a, b;
    std::memcpy(&a, &slot[static_cast<size_t>(i)], 4);
    std::memcpy(&b, &slot[static_cast<size_t>(stride - 1 - i)], 4);
    if (a != kTCanaryBits || b != kTCanaryBits) pre_ok = false;
  }

  using Fn = TransportPointFn<LayoutPolicy, ActiveFpProfile, SpillPolicy, SharedGroup>;
  auto pw = Fn::make_workspace(v, 0, nullptr);
  SerialLane lane;
  CaseHandle ch{opt.logical_id, rslot, opt.compact_ordinal};
  TaskHandle th{0, tg.rank, 0};
  Fn::run(v, ch, th, pw, lane);

  bool post_ok = true;
  for (int32_t i = 0; i < kSpillGuardWords; ++i) {
    uint32_t a, b;
    std::memcpy(&a, &slot[static_cast<size_t>(i)], 4);
    std::memcpy(&b, &slot[static_cast<size_t>(stride - 1 - i)], 4);
    if (a != kTCanaryBits || b != kTCanaryBits) post_ok = false;
  }
  out->header.pre_guard_ok = pre_ok ? 1 : 0;
  out->header.post_guard_ok = post_ok ? 1 : 0;

  copy_from_layout<LayoutPolicy>(out->final_ac2.data(), ac2.data() + slot_ac_off + k0 * static_cast<size_t>(nb), mdc, msc);
  for (int32_t c = 0; c < kNumCols; ++c)
    out->final_cols[static_cast<size_t>(c)] = cols[slot_col_off + static_cast<size_t>(c) * static_cast<size_t>(np) + k0];
  std::memcpy(out->final_counts, cs.counters, sizeof(out->final_counts));
  out->final_first_diag = cs.first_diag_packed;
  return true;
}

uint32_t float_ulp_dist(float a, float b) {
  if (!std::isfinite(a) || !std::isfinite(b)) return 0xFFFFFFFFu;
  int32_t ia, ib;
  std::memcpy(&ia, &a, 4);
  std::memcpy(&ib, &b, 4);
  // Map signed-magnitude IEEE-754 to ordered signed int
  const uint32_t ua = (ia < 0) ? (0x80000000u - static_cast<uint32_t>(ia)) : (static_cast<uint32_t>(ia) + 0x80000000u);
  const uint32_t ub = (ib < 0) ? (0x80000000u - static_cast<uint32_t>(ib)) : (static_cast<uint32_t>(ib) + 0x80000000u);
  return ua >= ub ? (ua - ub) : (ub - ua);
}

void diff_vec(const char* phase, const char* field, const std::vector<real>& a, const std::vector<real>& b, SpillDiffReport* rep) {
  PhaseDiffEntry e;
  e.phase = phase;
  e.field = field;
  const size_t n = a.size() < b.size() ? a.size() : b.size();
  e.total_words = static_cast<int64_t>(n);
  for (size_t i = 0; i < n; ++i) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    if (ua != ub) {
      if (e.first_bin < 0) {
        e.first_bin = static_cast<int64_t>(i);
        e.first_a = a[i];
        e.first_b = b[i];
      }
      ++e.bit_diffs;
      const double da = static_cast<double>(a[i]), db = static_cast<double>(b[i]);
      const double ab = std::fabs(da - db);
      const double dn = std::fabs(da) > std::fabs(db) ? std::fabs(da) : std::fabs(db);
      const double rl = dn > 0.0 ? ab / dn : ab;
      if (ab > e.max_abs) e.max_abs = ab;
      if (rl > e.max_rel) e.max_rel = rl;
      const uint32_t ulp = float_ulp_dist(a[i], b[i]);
      if (ulp > e.max_ulp) e.max_ulp = ulp;
    }
  }
  rep->total_bit_diffs += e.bit_diffs;
  if (e.bit_diffs > 0 && rep->first_phase.empty()) {
    rep->first_phase = phase;
    rep->first_field = field;
    rep->first_bin = e.first_bin;
  }
  rep->phases.push_back(std::move(e));
}

template <class T>
bool wr_pod(std::FILE* f, const T& v) {
  return std::fwrite(&v, sizeof(T), 1, f) == 1;
}
template <class T>
bool rd_pod(std::FILE* f, T* v) {
  return std::fread(v, sizeof(T), 1, f) == 1;
}
bool wr_str(std::FILE* f, const std::string& s) {
  const uint32_t n = static_cast<uint32_t>(s.size());
  return wr_pod(f, n) && (n == 0 || std::fwrite(s.data(), 1, n, f) == n);
}
bool rd_str(std::FILE* f, std::string* s) {
  uint32_t n = 0;
  if (!rd_pod(f, &n) || n > (1u << 20)) return false;
  s->resize(n);
  return n == 0 || std::fread(&(*s)[0], 1, n, f) == n;
}
bool wr_vec(std::FILE* f, const std::vector<real>& v) {
  const uint32_t n = static_cast<uint32_t>(v.size());
  return wr_pod(f, n) && (n == 0 || std::fwrite(v.data(), sizeof(real), n, f) == n);
}
bool rd_vec(std::FILE* f, std::vector<real>* v) {
  uint32_t n = 0;
  if (!rd_pod(f, &n) || n > (1u << 26)) return false;
  v->resize(n);
  return n == 0 || std::fread(v->data(), sizeof(real), n, f) == n;
}

}  // namespace

bool run_task_spill_cpu(const TInput& in, const TTables& tab, const TTask& t, const TParams& p, const real* ac2_in, const real* ac1_in,
                        const real* cols_in, const SpillRunOptions& opt, SpillSnapshot* out, std::string* err) {
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
  using ActiveSpill = SpillPhase;
#else
  using ActiveSpill = SpillReadOnly;
#endif
  if (opt.layout == "dir") {
    return opt.spill ? exec_cpu_one<DirFast, ActiveSpill>(in, tab, t, p, ac2_in, ac1_in, cols_in, opt, out, err)
                     : exec_cpu_one<DirFast, NoSpill>(in, tab, t, p, ac2_in, ac1_in, cols_in, opt, out, err);
  }
  if (opt.layout == "freq") {
    return opt.spill ? exec_cpu_one<FreqFast, ActiveSpill>(in, tab, t, p, ac2_in, ac1_in, cols_in, opt, out, err)
                     : exec_cpu_one<FreqFast, NoSpill>(in, tab, t, p, ac2_in, ac1_in, cols_in, opt, out, err);
  }
  if (err) *err = "spill_cpu: unknown layout '" + opt.layout + "'";
  return false;
}

#if !defined(SWG_HAVE_CUDA)
bool run_task_spill_cuda(const TInput&, const TTables&, const TTask&, const TParams&, const real*, const real*, const real*, const SpillRunOptions&,
                         SpillSnapshot*, std::string* err) {
  if (err) *err = "spill_cuda: built without CUDA";
  return false;
}
#endif

bool run_task_spill(const TInput& in, const TTables& tab, const TTask& t, const TParams& p, const real* ac2_in, const real* ac1_in,
                    const real* cols_in, const SpillRunOptions& opt, SpillSnapshot* out, std::string* err) {
  if (opt.backend == "cpu") return run_task_spill_cpu(in, tab, t, p, ac2_in, ac1_in, cols_in, opt, out, err);
  if (opt.backend == "cuda") return run_task_spill_cuda(in, tab, t, p, ac2_in, ac1_in, cols_in, opt, out, err);
  if (err) *err = "spill: unknown backend '" + opt.backend + "'";
  return false;
}

bool write_spill_snapshot(const std::string& path, const SpillSnapshot& s, std::string* err) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    if (err) *err = "spill: cannot write " + path;
    return false;
  }
  const bool ok = wr_pod(f, kSpillMagic) && wr_str(f, s.fp_profile) && wr_str(f, s.backend) && wr_str(f, s.layout) && wr_pod(f, s.mdc) &&
                  wr_pod(f, s.msc) && wr_pod(f, s.nbins) && wr_pod(f, s.header) && wr_vec(f, s.prep_mask) && wr_vec(f, s.prep_ca) &&
                  wr_vec(f, s.prep_cx) && wr_vec(f, s.prep_cy) && wr_vec(f, s.pred_ac2) && wr_vec(f, s.intgrl_ac2) && wr_vec(f, s.intgrl_cols) &&
                  wr_vec(f, s.action_mat) && wr_vec(f, s.solpre_mat) && wr_vec(f, s.solve_ac2) && wr_vec(f, s.rescale_ac2) && wr_vec(f, s.exit_ac2) &&
                  wr_vec(f, s.exit_cols) && wr_vec(f, s.final_ac2) && wr_vec(f, s.final_cols) &&
                  (std::fwrite(s.final_counts, sizeof(unsigned long long), kTNumCounters, f) == kTNumCounters) && wr_pod(f, s.final_first_diag);
  std::fclose(f);
  if (!ok && err) *err = "spill: write failed for " + path;
  return ok;
}

bool read_spill_snapshot(const std::string& path, SpillSnapshot* s, std::string* err) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    if (err) *err = "spill: cannot open " + path;
    return false;
  }
  uint32_t magic = 0;
  const bool ok = rd_pod(f, &magic) && magic == kSpillMagic && rd_str(f, &s->fp_profile) && rd_str(f, &s->backend) && rd_str(f, &s->layout) &&
                  rd_pod(f, &s->mdc) && rd_pod(f, &s->msc) && rd_pod(f, &s->nbins) && rd_pod(f, &s->header) && rd_vec(f, &s->prep_mask) &&
                  rd_vec(f, &s->prep_ca) && rd_vec(f, &s->prep_cx) && rd_vec(f, &s->prep_cy) && rd_vec(f, &s->pred_ac2) &&
                  rd_vec(f, &s->intgrl_ac2) && rd_vec(f, &s->intgrl_cols) && rd_vec(f, &s->action_mat) && rd_vec(f, &s->solpre_mat) &&
                  rd_vec(f, &s->solve_ac2) && rd_vec(f, &s->rescale_ac2) && rd_vec(f, &s->exit_ac2) && rd_vec(f, &s->exit_cols) &&
                  rd_vec(f, &s->final_ac2) && rd_vec(f, &s->final_cols) &&
                  (std::fread(s->final_counts, sizeof(unsigned long long), kTNumCounters, f) == kTNumCounters) && rd_pod(f, &s->final_first_diag);
  std::fclose(f);
  if (!ok && err) *err = "spill: corrupt or truncated snapshot " + path;
  return ok;
}

SpillDiffReport diff_spill_snapshots(const SpillSnapshot& a, const SpillSnapshot& b) {
  SpillDiffReport r;
  r.profile_a = a.fp_profile;
  r.profile_b = b.fp_profile;
  if (a.header.phase_mask & (1u << phys::kPhasePrep)) {
    diff_vec("prep", "mask", a.prep_mask, b.prep_mask, &r);
    diff_vec("prep", "ca", a.prep_ca, b.prep_ca, &r);
    diff_vec("prep", "cx", a.prep_cx, b.prep_cx, &r);
    diff_vec("prep", "cy", a.prep_cy, b.prep_cy, &r);
  }
  if ((a.header.phase_mask | b.header.phase_mask) & (1u << phys::kPhasePred)) {
    diff_vec("pred", "AC2", a.pred_ac2, b.pred_ac2, &r);
  }
  if ((a.header.phase_mask | b.header.phase_mask) & (1u << phys::kPhaseIntgrl)) {
    diff_vec("intgrl", "AC2", a.intgrl_ac2, b.intgrl_ac2, &r);
    diff_vec("intgrl", "cols", a.intgrl_cols, b.intgrl_cols, &r);
  }
  if ((a.header.phase_mask | b.header.phase_mask) & (1u << phys::kPhaseAction)) {
    diff_vec("action", "SWMATR", a.action_mat, b.action_mat, &r);
  }
  if ((a.header.phase_mask | b.header.phase_mask) & (1u << phys::kPhaseSolpre)) {
    diff_vec("solpre", "SWMATR", a.solpre_mat, b.solpre_mat, &r);
  }
  if ((a.header.phase_mask | b.header.phase_mask) & (1u << phys::kPhaseSolve)) {
    diff_vec("solve", "AC2", a.solve_ac2, b.solve_ac2, &r);
  }
  if ((a.header.phase_mask | b.header.phase_mask) & (1u << phys::kPhaseRescale)) {
    diff_vec("rescale", "AC2", a.rescale_ac2, b.rescale_ac2, &r);
  }
  diff_vec("exit", "AC2", a.final_ac2, b.final_ac2, &r);
  diff_vec("exit", "cols", a.final_cols, b.final_cols, &r);

  for (int32_t i = 0; i < kTNumCounters; ++i) {
    if (a.final_counts[i] != b.final_counts[i]) {
      ++r.event_flips;
      r.event_flip_notes.push_back(std::string(transport_counter_name(i)) + ": " + std::to_string(a.final_counts[i]) + " vs " +
                                   std::to_string(b.final_counts[i]));
    }
  }
  if (a.final_first_diag != b.final_first_diag) {
    ++r.event_flips;
    r.event_flip_notes.push_back("first_diag_packed: " + std::to_string(a.final_first_diag) + " vs " + std::to_string(b.final_first_diag));
  }
  return r;
}

std::string spill_diff_json(const SpillDiffReport& r) {
  auto d = [](double v) {
    char b[48];
    std::snprintf(b, sizeof b, "%.9g", v);
    return std::string(b);
  };
  std::string j = "{\"profile_a\":\"" + r.profile_a + "\",\"profile_b\":\"" + r.profile_b + "\",\"total_bit_diffs\":" +
                  std::to_string(r.total_bit_diffs) + ",\"event_flips\":" + std::to_string(r.event_flips) + ",\"first_phase\":\"" + r.first_phase +
                  "\",\"first_field\":\"" + r.first_field + "\",\"first_bin\":" + std::to_string(r.first_bin) + ",\"event_flip_notes\":[";
  for (size_t i = 0; i < r.event_flip_notes.size(); ++i) j += (i ? ",\"" : "\"") + r.event_flip_notes[i] + "\"";
  j += "],\"phases\":[";
  for (size_t i = 0; i < r.phases.size(); ++i) {
    const auto& p = r.phases[i];
    j += (i ? "," : "") + std::string("{\"phase\":\"") + p.phase + "\",\"field\":\"" + p.field + "\",\"words\":" + std::to_string(p.total_words) +
         ",\"bit_diffs\":" + std::to_string(p.bit_diffs) + ",\"first_bin\":" + std::to_string(p.first_bin) + ",\"max_abs\":" + d(p.max_abs) +
         ",\"max_rel\":" + d(p.max_rel) + ",\"max_ulp\":" + std::to_string(p.max_ulp) + "}";
  }
  j += "]}";
  return j;
}

}  // namespace swg
