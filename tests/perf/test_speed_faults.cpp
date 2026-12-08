// Dedicated fail-first fault-injection, phase-boundary, release-refusal & SMEM-alignment suite
// for lane m1a-speed r1 closure (linked against mutant-free release swgcore + hooks_validation.cpp
// + -Wl,--wrap=cudaMemcpy on CUDA builds):
//   1. Class A #1: atomic COMPDA/AC2 staging on DELHS, DELTM, and devcols D2H failure
//      (CPU mock TExec + CUDA direct TSolver::materialize + CUDA hosted C-ABI swg_sync/swg_state_token).
//   2. Class A #2a: transactional conv_step summary D2H failure latches fatal poison, refuses all
//      subsequent retries/materialization until full destroy+create reset, clean recovery matches ref.
//   3. Class A #2b: multi-case (B=2) wet NaN retires failed slot (kCaseFailedNonFinite) while healthy
//      peer finishes all iterations matching standalone B=1 reference bit-for-bit; failed slot refuses
//      materialize without touching COMPDA; solver.finish() reports failed slot.
//   4. Class A #3: all 7 supported stop_after values (0..6) x predictor={0,1} on actual executing
//      SmemOnly specializations (levels:cta:freq, levels:warp:freq, queue:warp:freq; slots==0) match
//      CPU bit-for-bit on AC2/COMPDA/counters/FirstDiag; invalid stop_after (-1, 7, 99) refused before
//      any mutation on CPU & CUDA.
//   5. Class A #6: release swgcore refuses every mutant ID fail-closed (CPU & CUDA).
//   6. Item #9: odd-MSC (36x31, 3*31=93 -> 96 reals) 16-byte SMEM alignment & debug head/tail canaries
//      for BOTH unsplit and opt-in split across levels/queue/cta/warp/hybrid.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#if defined(SWG_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

#include "abi/swg.h"
#include "capsule/capsule.h"
#include "point/tcase.h"
#include "point/texec.h"
#include "point/tmodel.h"
#include "point/tsolve.h"
#include "sched/sched.h"

#if defined(SWG_HAVE_CUDA)
namespace {
struct MemcpyFaultHook {
  bool armed = false;
  size_t match_bytes = 0;         // 0 = match any D2H size
  int target_hit = 1;             // 1-based matching D2H hit to fail
  int hits = 0;
  int triggered = 0;
  cudaError_t fail_code = cudaErrorUnknown;

  void arm(size_t bytes, int hit_ordinal = 1) {
    armed = true;
    match_bytes = bytes;
    target_hit = hit_ordinal;
    hits = 0;
    triggered = 0;
  }
  void disarm() { armed = false; }
} g_d2h_fault;
}  // namespace

extern "C" {
cudaError_t __real_cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  if (g_d2h_fault.armed && kind == cudaMemcpyDeviceToHost &&
      (g_d2h_fault.match_bytes == 0 || count == g_d2h_fault.match_bytes)) {
    ++g_d2h_fault.hits;
    if (g_d2h_fault.hits == g_d2h_fault.target_hit) {
      ++g_d2h_fault.triggered;
      return g_d2h_fault.fail_code;
    }
  }
  return __real_cudaMemcpy(dst, src, count, kind);
}
}
#endif

namespace {

struct CheckRec {
  std::string name;
  bool ok = false;
  std::string detail;
};
std::vector<CheckRec> g_checks;

void record(const std::string& name, bool ok, const std::string& detail) {
  g_checks.push_back({name, ok, detail});
  std::printf("[speed-faults] %-66s %s (%s)\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
  std::fflush(stdout);
}

std::string json_esc(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') out.push_back('\\');
    out.push_back(c == '\n' ? ' ' : c);
  }
  return out;
}

uint32_t fbits(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof u);
  return u;
}

int64_t diff_words(const float* a, const float* b, size_t n) {
  int64_t d = 0;
  for (size_t i = 0; i < n; ++i) d += (fbits(a[i]) != fbits(b[i]));
  return d;
}

std::vector<swg::real> pack_cols(const swg::TInput& in) {
  std::vector<swg::real> cols(static_cast<size_t>(swg::kNumCols) * static_cast<size_t>(in.mcgrd));
  const int32_t jcol[swg::kNumCols] = {in.jhs, in.jubot, in.jpbot, in.jqb, in.jursel, in.jbiph};
  for (int32_t j = 0; j < swg::kNumCols; ++j)
    std::memcpy(&cols[static_cast<size_t>(j) * static_cast<size_t>(in.mcgrd)], in.col(jcol[j]),
                static_cast<size_t>(in.mcgrd) * sizeof(swg::real));
  return cols;
}

// Forwarding TExec wrapper that injects a deterministic download_conv_del failure on CPU.
class FailingDelExec final : public swg::TExec {
 public:
  explicit FailingDelExec(std::unique_ptr<swg::TExec> inner) : inner_(std::move(inner)) {}
  bool fail_del = false;
  int del_calls = 0;

  const char* name() const override { return inner_->name(); }
  bool create(const swg::TExecSpec& spec, std::string* err) override { return inner_->create(spec, err); }
  bool upload_state(int32_t icase, const swg::real* ac2, const swg::real* ac1, std::string* err) override {
    return inner_->upload_state(icase, ac2, ac1, err);
  }
  bool upload_cols(int32_t icase, const swg::real* cols, std::string* err) override { return inner_->upload_cols(icase, cols, err); }
  bool download_state(int32_t icase, swg::real* ac2, swg::real* ac1, swg::real* cols, std::string* err) override {
    return inner_->download_state(icase, ac2, ac1, cols, err);
  }
  bool set_active(const int32_t* slots, int32_t n, std::string* err, const int32_t* logical_ids = nullptr) override {
    return inner_->set_active(slots, n, err, logical_ids);
  }
  int32_t active_count() const override { return inner_->active_count(); }
  bool set_case_state(int32_t icase, const swg::CaseState& cs, bool reset_counters, std::string* err) override {
    return inner_->set_case_state(icase, cs, reset_counters, err);
  }
  bool get_case_state(int32_t icase, swg::CaseState* cs, std::string* err) override { return inner_->get_case_state(icase, cs, err); }
  bool reset_counters(std::string* err) override { return inner_->reset_counters(err); }
  bool zero_cols(uint32_t colmask, std::string* err) override { return inner_->zero_cols(colmask, err); }
  bool sweep(int s, const swg::TParams& p, const int32_t* order, std::string* err) override { return inner_->sweep(s, p, order, err); }
  bool sweep_batch(int s, const int32_t* order, std::string* err) override { return inner_->sweep_batch(s, order, err); }
  bool moments(swg::real* m, std::string* err) override { return inner_->moments(m, err); }
  bool has_device_conv() const override { return inner_->has_device_conv(); }
  bool conv_begin(const swg::ConvParams& cp, std::string* err) override { return inner_->conv_begin(cp, err); }
  bool conv_step(const swg::ConvParams& cp, int32_t iter, bool force_active, swg::ConvCaseSummary* out, std::string* err) override {
    return inner_->conv_step(cp, iter, force_active, out, err);
  }
  bool download_conv_del(int32_t icase, swg::real* delhs, swg::real* deltm, std::string* err) override {
    ++del_calls;
    if (fail_del) {
      if (err) *err = "injected download_conv_del failure";
      return false;
    }
    return inner_->download_conv_del(icase, delhs, deltm, err);
  }
  bool copy_ac1(std::string* err) override { return inner_->copy_ac1(err); }
  bool scatter(int32_t icase, const int32_t* k, const swg::real* spectra, int32_t n, std::string* err) override {
    return inner_->scatter(icase, k, spectra, n, err);
  }
  bool replay_task(const swg::TTask& t, const swg::TParams& p, swg::real* ac2, const swg::real* ac1, swg::real* cols, swg::real* slot,
                   unsigned long long cnt[swg::kTNumCounters], std::string* err) override {
    return inner_->replay_task(t, p, ac2, ac1, cols, slot, cnt, err);
  }
  bool case_counters(int32_t icase, unsigned long long out[swg::kTNumCounters], swg::FirstDiag* fd, std::string* err) override {
    return inner_->case_counters(icase, out, fd, err);
  }
  bool counters(unsigned long long out[swg::kTNumCounters], std::string* err) override { return inner_->counters(out, err); }
  swg::TExecReport report() const override { return inner_->report(); }
  uint64_t launches() const override { return inner_->launches(); }
  void destroy() override { inner_->destroy(); }

 private:
  std::unique_ptr<swg::TExec> inner_;
};

// Minimal hosted spec helper (mirrors tests/m1a/m1a_abi.cpp)
struct HostedSpec {
  swg_spec* spec = nullptr;
  std::vector<std::string> names;
  std::vector<std::unique_ptr<std::vector<uint8_t>>> bufs;
  ~HostedSpec() {
    if (spec) swg_spec_free(spec);
  }
  std::vector<uint8_t>* buf(const std::string& n) {
    for (size_t i = 0; i < names.size(); ++i)
      if (names[i] == n) return bufs[i].get();
    return nullptr;
  }
  bool load(const swg::Capsule& cap) {
    if (spec) swg_spec_free(spec);
    spec = nullptr;
    names.clear();
    bufs.clear();
    if (swg_spec_new(&spec) != SWG_OK) return false;
    for (const swg::Entry& e : cap.entries()) {
      const swg::EntryMeta& m = e.meta;
      if (m.klass == SWG_META) continue;
      int32_t rc = SWG_OK;
      if (m.rank == 0 && m.dtype == SWG_I32) {
        int32_t v = 0;
        std::memcpy(&v, e.data, 4);
        rc = swg_spec_put_i32(spec, m.name.c_str(), m.klass, v);
      } else if (m.rank == 0 && m.dtype == SWG_LOGICAL) {
        int32_t v = 0;
        std::memcpy(&v, e.data, 4);
        rc = swg_spec_put_logical(spec, m.name.c_str(), m.klass, v);
      } else if (m.rank == 0 && m.dtype == SWG_F32) {
        float v = 0.0f;
        std::memcpy(&v, e.data, 4);
        rc = swg_spec_put_f32(spec, m.name.c_str(), m.klass, m.unit.c_str(), v);
      } else if (m.rank == 0 && m.dtype == SWG_F64) {
        double v = 0.0;
        std::memcpy(&v, e.data, 8);
        rc = swg_spec_put_f64(spec, m.name.c_str(), m.klass, m.unit.c_str(), v);
      } else if (m.dtype == SWG_CHAR) {
        rc = swg_spec_put_text(spec, m.name.c_str(), m.klass, std::string(reinterpret_cast<const char*>(e.data), e.bytes).c_str());
      } else {
        names.push_back(m.name);
        bufs.emplace_back(new std::vector<uint8_t>(e.bytes));
        if (e.bytes) std::memcpy(bufs.back()->data(), e.data, e.bytes);
        int64_t shape[SWG_MAX_RANK], lb[SWG_MAX_RANK];
        for (int i = 0; i < SWG_MAX_RANK; ++i) {
          shape[i] = m.shape[i];
          lb[i] = m.lbound[i];
        }
        rc = swg_spec_put_array(spec, m.name.c_str(), m.klass, m.dtype, m.rank, shape, lb, m.unit.c_str(),
                                m.has_sentinel ? 1 : 0, m.sentinel, bufs.back()->data());
      }
      if (rc != SWG_OK) return false;
    }
    return true;
  }
};

// Synthetic small 36x31 (odd MSC=31: 3*31=93 reals -> padded to 96 reals = 384 B for 16B alignment) deck.
struct OddMsc31Deck {
  std::vector<int32_t> kgrpnt;
  std::vector<float> xc, yc, spcsig, spcdir, compda, ac2;
  swg::TInput in;

  void build(int32_t propsc) {
    const int32_t mxc = 24, myc = 20, mdc = 36, msc = 31;
    kgrpnt.assign(static_cast<size_t>(mxc * myc), 1);
    xc.resize(static_cast<size_t>(mxc * myc));
    yc.resize(static_cast<size_t>(mxc * myc));
    int32_t next_k = 2;
    for (int32_t iy = 1; iy <= myc; ++iy) {
      for (int32_t ix = 1; ix <= mxc; ++ix) {
        const size_t idx = static_cast<size_t>(iy - 1) * static_cast<size_t>(mxc) + static_cast<size_t>(ix - 1);
        xc[idx] = static_cast<float>(ix - 1) * 200.0f;
        yc[idx] = static_cast<float>(iy - 1) * 200.0f;
        const bool island = (ix >= 10 && ix <= 13 && iy >= 8 && iy <= 11);
        if (!island) kgrpnt[idx] = next_k++;
      }
    }
    const int32_t mcgrd = next_k - 1;
    const float pi = 3.14159265358979323846f;
    const float ddir = 2.0f * pi / static_cast<float>(mdc);
    const float f_lo = 0.04f, f_hi = 1.0f;
    const float frintf = std::log(f_hi / f_lo) / static_cast<float>(msc - 1);
    spcsig.resize(static_cast<size_t>(msc));
    for (int32_t is = 0; is < msc; ++is) spcsig[static_cast<size_t>(is)] = 2.0f * pi * f_lo * std::exp(static_cast<float>(is) * frintf);
    spcdir.assign(static_cast<size_t>(6 * mdc), 0.0f);
    for (int32_t id = 0; id < mdc; ++id) {
      const float th = (static_cast<float>(id) + 0.5f) * ddir;
      spcdir[static_cast<size_t>(id)] = th;
      spcdir[static_cast<size_t>(mdc + id)] = std::cos(th);
      spcdir[static_cast<size_t>(2 * mdc + id)] = std::sin(th);
    }
    const int32_t mcmvar = 12;
    compda.assign(static_cast<size_t>(mcgrd) * static_cast<size_t>(mcmvar), 0.0f);
    for (int32_t k = 1; k < mcgrd; ++k) {
      // Include a few dry points (depth < depmin) as well as varying wet depths
      const float d = (k % 29 == 0) ? 0.01f : (4.0f + 26.0f * (static_cast<float>(k % 20) / 20.0f));
      compda[static_cast<size_t>(k)] = d;
      compda[static_cast<size_t>(mcgrd) + static_cast<size_t>(k)] = d;
    }
    const int32_t nb = mdc * msc;
    ac2.assign(static_cast<size_t>(mcgrd) * static_cast<size_t>(nb), 0.0f);
    for (int32_t iy = 1; iy <= myc; ++iy) {
      for (int32_t ix = 1; ix <= mxc; ++ix) {
        const int32_t k = kgrpnt[static_cast<size_t>(iy - 1) * static_cast<size_t>(mxc) + static_cast<size_t>(ix - 1)];
        if (k <= 1) continue;
        const float amp = (ix <= 2 || iy <= 2) ? 0.04f : 0.003f;
        for (int32_t is = 0; is < msc; ++is) {
          const float sf = std::exp(-0.2f * static_cast<float>((is - 12) * (is - 12)));
          for (int32_t id = 0; id < mdc; ++id)
            ac2[static_cast<size_t>(k - 1) * static_cast<size_t>(nb) + static_cast<size_t>(is * mdc + id)] =
                amp * sf * (1.0f + 0.02f * static_cast<float>(id % 7));
        }
      }
    }
    in = swg::TInput{};
    in.optg = 1;
    in.mxc = mxc;
    in.myc = myc;
    in.mcgrd = mcgrd;
    in.mdc = mdc;
    in.msc = msc;
    in.mcmvar = mcmvar;
    in.propsc = propsc;
    in.propfl = 0;
    in.nstatc = 0;
    in.itermx = 6;
    in.icond = 0;
    in.irefr = 1;
    in.brescl = 1;
    in.fulcir = 1;
    in.csetup = 1;
    in.depmin = 0.05f;
    in.ddir = ddir;
    in.frintf = frintf;
    in.grav = 9.81f;
    in.pi = pi;
    in.pnums.assign(40, 0.0f);
    in.pnums[0] = 0.02f;
    in.pnums[1] = 0.02f;
    in.pnums[2] = 0.02f;
    in.pnums[3] = 98.0f;
    in.pnums[5] = 0.5f;
    in.pnums[14] = 0.005f;
    in.pnums[15] = 0.005f;
    in.pnums[20] = 1.0f;
    in.pwtail.assign(8, 0.0f);
    in.pwtail[5] = 0.25f;
    in.jdp1 = 1;
    in.jdp2 = 2;
    in.jhs = 3;
    in.jubot = 4;
    in.jpbot = 5;
    in.jqb = 6;
    in.jursel = 7;
    in.jbiph = 8;
    in.jdhs = 9;
    in.jdtm = 10;
    in.zero_cols = {in.jqb};
    in.kgrpnt = kgrpnt.data();
    in.xcgrid = xc.data();
    in.ycgrid = yc.data();
    in.spcsig = spcsig.data();
    in.spcdir = spcdir.data();
    in.compda = compda.data();
    in.ac2 = ac2.data();
    in.grid.mxc = mxc;
    in.grid.myc = myc;
    in.grid.mcgrd = mcgrd;
    in.grid.kgrpnt = kgrpnt.data();
    in.grid.repeating_x = false;
    in.grid.oned = false;
    for (int s = 0; s < 4; ++s) in.sweep[s] = swg::sched::serial_sweep_bounds(mxc, myc, false, false, s + 1);
  }
};

// ============================================================================
// TEST 1: Class A #1 (CPU mock download_conv_del fail -> atomic COMPDA)
// ============================================================================
void test_fault1_cpu_atomic_compda(const swg::TInput& in, const swg::TTables& tab) {
  auto ex = std::unique_ptr<FailingDelExec>(new FailingDelExec(swg::make_texec_cpu()));
  swg::TExecSpec sp;
  sp.ncase = 1;
  sp.tab = &tab;
  sp.spcsig = in.spcsig;
  sp.ac1 = (in.nstatc == 1);
  sp.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), sp.ac1);
  sp.executor = "levels";
  std::string err;
  bool ok = ex->create(sp, &err);
  std::vector<swg::real> cols = pack_cols(in);
  ok = ok && ex->upload_state(0, in.ac2, sp.ac1 ? in.ac1 : nullptr, &err) && ex->upload_cols(0, cols.data(), &err);
  swg::TSolveConfig cfg;
  cfg.force_iterations = 3;
  swg::TSolver solver(in, tab, ex.get(), cfg, 1);
  ok = ok && solver.begin(&err) && solver.run(&err);
  std::vector<swg::real> out_ac2(static_cast<size_t>(in.mcgrd) * static_cast<size_t>(in.nbins()));
  std::vector<swg::real> devcols(static_cast<size_t>(swg::kNumCols) * static_cast<size_t>(in.mcgrd));
  ok = ok && ex->download_state(0, out_ac2.data(), nullptr, devcols.data(), &err);

  const size_t ncompda = static_cast<size_t>(in.mcgrd) * static_cast<size_t>(in.mcmvar);
  std::vector<float> orig_compda(in.compda, in.compda + ncompda);
  // Plant recognizable sentinel values in JHS, JDHS, JDTM so ANY partial write is instantly caught
  for (int32_t k = 0; k < in.mcgrd; ++k) {
    orig_compda[static_cast<size_t>(in.jhs - 1) * static_cast<size_t>(in.mcgrd) + static_cast<size_t>(k)] = 777.25f;
    if (in.jdhs > 0) orig_compda[static_cast<size_t>(in.jdhs - 1) * static_cast<size_t>(in.mcgrd) + static_cast<size_t>(k)] = 888.5f;
    if (in.jdtm > 0) orig_compda[static_cast<size_t>(in.jdtm - 1) * static_cast<size_t>(in.mcgrd) + static_cast<size_t>(k)] = 999.75f;
  }
  std::vector<float> test_compda = orig_compda;
  ex->fail_del = true;
  std::string merr;
  const bool fail_ret = solver.materialize(0, devcols.data(), solver.iters_begun(0), solver.iters_done(0), test_compda.data(), &merr);
  const int64_t touched_words = diff_words(orig_compda.data(), test_compda.data(), ncompda);

  ex->fail_del = false;
  std::string ok_err;
  const bool ok_ret = solver.materialize(0, devcols.data(), solver.iters_begun(0), solver.iters_done(0), test_compda.data(), &ok_err);
  const int64_t changed_on_success = diff_words(orig_compda.data(), test_compda.data(), ncompda);

  const bool pass = ok && !fail_ret && !merr.empty() && touched_words == 0 && ok_ret && changed_on_success > 0;
  record("fault1.cpu_materialize_download_conv_del_fail_atomic_compda", pass,
         "fail_ret=" + std::to_string(fail_ret ? 1 : 0) + " touched_on_fail=" + std::to_string(touched_words) +
             " ok_ret=" + std::to_string(ok_ret ? 1 : 0) + " changed_on_ok=" + std::to_string(changed_on_success));
}

// ============================================================================
// TEST 2 & 3: Class A #1 (CUDA direct materialize + hosted C-ABI swg_sync)
// ============================================================================
#if defined(SWG_HAVE_CUDA)
void test_fault1_cuda_direct_and_hosted(const swg::Capsule& cap, const swg::TInput& in, const swg::TTables& tab) {
  const size_t np = static_cast<size_t>(in.mcgrd);
  const size_t nb = static_cast<size_t>(in.nbins());
  const size_t ncompda = np * static_cast<size_t>(in.mcmvar);

  // Reference CPU materialize after 3 iters
  std::vector<float> cpu_compda(in.compda, in.compda + ncompda);
  {
    auto cex = swg::make_texec_cpu();
    swg::TExecSpec sp;
    sp.ncase = 1;
    sp.tab = &tab;
    sp.spcsig = in.spcsig;
    sp.ac1 = (in.nstatc == 1);
    sp.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), sp.ac1);
    std::string err;
    std::vector<swg::real> cols = pack_cols(in);
    cex->create(sp, &err);
    cex->upload_state(0, in.ac2, sp.ac1 ? in.ac1 : nullptr, &err);
    cex->upload_cols(0, cols.data(), &err);
    swg::TSolveConfig cfg;
    cfg.force_iterations = 3;
    swg::TSolver solver(in, tab, cex.get(), cfg, 1);
    solver.begin(&err);
    solver.run(&err);
    std::vector<swg::real> a2(np * nb), dcols(static_cast<size_t>(swg::kNumCols) * np);
    cex->download_state(0, a2.data(), nullptr, dcols.data(), &err);
    solver.materialize(0, dcols.data(), solver.iters_begun(0), solver.iters_done(0), cpu_compda.data(), &err);
  }

  // Part A: Direct CUDA TSolver::materialize failing 1st (DELHS) and 2nd (DELTM) np*4 D2H
  {
    auto gex = swg::make_texec_cuda();
    swg::TExecSpec sp;
    sp.ncase = 1;
    sp.tab = &tab;
    sp.spcsig = in.spcsig;
    sp.ac1 = (in.nstatc == 1);
    sp.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), sp.ac1);
    sp.executor = "levels";
    sp.mapping = "hybrid";
    sp.layout = "freq";
    std::string err;
    std::vector<swg::real> cols = pack_cols(in);
    bool ok = gex->create(sp, &err) && gex->upload_state(0, in.ac2, sp.ac1 ? in.ac1 : nullptr, &err) && gex->upload_cols(0, cols.data(), &err);
    swg::TSolveConfig cfg;
    cfg.force_iterations = 3;
    swg::TSolver solver(in, tab, gex.get(), cfg, 1);
    ok = ok && solver.begin(&err) && solver.run(&err);
    std::vector<swg::real> a2(np * nb), dcols(static_cast<size_t>(swg::kNumCols) * np);
    ok = ok && gex->download_state(0, a2.data(), nullptr, dcols.data(), &err);

    std::vector<float> orig_compda(in.compda, in.compda + ncompda);
    std::vector<float> c1 = orig_compda, c2 = orig_compda, c3 = orig_compda;

    g_d2h_fault.arm(np * sizeof(swg::real), 1);  // fail DELHS D2H
    std::string e1;
    const bool r1 = solver.materialize(0, dcols.data(), solver.iters_begun(0), solver.iters_done(0), c1.data(), &e1);
    const int trig1 = g_d2h_fault.triggered;
    g_d2h_fault.disarm();
    const int64_t diff1 = diff_words(orig_compda.data(), c1.data(), ncompda);

    g_d2h_fault.arm(np * sizeof(swg::real), 2);  // fail DELTM D2H (after DELHS copied into staging!)
    std::string e2;
    const bool r2 = solver.materialize(0, dcols.data(), solver.iters_begun(0), solver.iters_done(0), c2.data(), &e2);
    const int trig2 = g_d2h_fault.triggered;
    g_d2h_fault.disarm();
    const int64_t diff2 = diff_words(orig_compda.data(), c2.data(), ncompda);

    std::string e3;
    const bool r3 = solver.materialize(0, dcols.data(), solver.iters_begun(0), solver.iters_done(0), c3.data(), &e3);
    const int64_t diff_cpu = diff_words(cpu_compda.data(), c3.data(), ncompda);

    const bool pass = ok && !r1 && trig1 == 1 && diff1 == 0 && !r2 && trig2 == 1 && diff2 == 0 && r3 && diff_cpu == 0;
    record("fault1.cuda_direct_materialize_delhs_deltm_d2h_fail_atomic", pass,
           "delhs_fail=" + std::to_string(!r1) + "/trig=" + std::to_string(trig1) + "/diff=" + std::to_string(diff1) +
               " deltm_fail=" + std::to_string(!r2) + "/trig=" + std::to_string(trig2) + "/diff=" + std::to_string(diff2) +
               " ok_diff_cpu=" + std::to_string(diff_cpu));

    // Part A2 (r2 Class A #1 closure): Direct CudaTExecImpl::download_state with prefilled caller
    // buffers (AC2 + AC1 + 6 columns): rejecting 6-col D2H, rejecting AC1 D2H, or passing non-resident
    // AC1 must ALL return false with 0 words changed in AC2, AC1, and columns!
    {
      const size_t nc = static_cast<size_t>(swg::kNumCols) * np;
      // 1) Stationary executor: reject 6-col copy & reject non-resident AC1
      std::vector<swg::real> sent_ac2(np * nb, 123.25f), sent_ac1(np * nb, 456.5f), sent_cols(nc, 789.75f);
      std::vector<swg::real> dst_ac2 = sent_ac2, dst_ac1 = sent_ac1, dst_cols = sent_cols;
      g_d2h_fault.arm(nc * sizeof(swg::real), 1);  // fail 6-column D2H AFTER AC2 D2H succeeded!
      std::string de1;
      const bool dr1 = gex->download_state(0, dst_ac2.data(), nullptr, dst_cols.data(), &de1);
      const int dtrig1 = g_d2h_fault.triggered;
      g_d2h_fault.disarm();
      const int64_t dac2_1 = diff_words(sent_ac2.data(), dst_ac2.data(), np * nb);
      const int64_t dcol_1 = diff_words(sent_cols.data(), dst_cols.data(), nc);

      std::string de_nonres;
      const bool dr_nonres = gex->download_state(0, dst_ac2.data(), dst_ac1.data(), dst_cols.data(), &de_nonres);
      const int64_t dac2_nr = diff_words(sent_ac2.data(), dst_ac2.data(), np * nb);
      const int64_t dac1_nr = diff_words(sent_ac1.data(), dst_ac1.data(), np * nb);
      const int64_t dcol_nr = diff_words(sent_cols.data(), dst_cols.data(), nc);

      // 2) Resident AC1 executor (sp.ac1 = true): prefilled AC2 + AC1 + 6 cols, fail 6-col D2H AND fail AC1 D2H!
      auto gex_ac1 = swg::make_texec_cuda();
      swg::TExecSpec sp1 = sp;
      sp1.ac1 = true;
      sp1.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), true);
      std::string e_ac1;
      bool ok_ac1 = gex_ac1->create(sp1, &e_ac1) &&
                    gex_ac1->upload_state(0, in.ac2, in.ac2, &e_ac1) &&
                    gex_ac1->upload_cols(0, cols.data(), &e_ac1);
      std::vector<swg::real> b_ac2 = sent_ac2, b_ac1 = sent_ac1, b_cols = sent_cols;
      g_d2h_fault.arm(nc * sizeof(swg::real), 1);  // fail 6-col D2H AFTER BOTH AC2 & AC1 D2H succeeded!
      std::string de2;
      const bool dr2 = ok_ac1 && gex_ac1->download_state(0, b_ac2.data(), b_ac1.data(), b_cols.data(), &de2);
      const int dtrig2 = g_d2h_fault.triggered;
      g_d2h_fault.disarm();
      const int64_t dac2_2 = diff_words(sent_ac2.data(), b_ac2.data(), np * nb);
      const int64_t dac1_2 = diff_words(sent_ac1.data(), b_ac1.data(), np * nb);
      const int64_t dcol_2 = diff_words(sent_cols.data(), b_cols.data(), nc);

      g_d2h_fault.arm(np * nb * sizeof(swg::real), 2);  // fail AC1 D2H (2nd np*nb*4 copy, AFTER AC2 succeeded!)
      std::string de3;
      const bool dr3 = ok_ac1 && gex_ac1->download_state(0, b_ac2.data(), b_ac1.data(), b_cols.data(), &de3);
      const int dtrig3 = g_d2h_fault.triggered;
      g_d2h_fault.disarm();
      const int64_t dac2_3 = diff_words(sent_ac2.data(), b_ac2.data(), np * nb);
      const int64_t dac1_3 = diff_words(sent_ac1.data(), b_ac1.data(), np * nb);
      const int64_t dcol_3 = diff_words(sent_cols.data(), b_cols.data(), nc);

      // Clean download succeeds and matches uploaded state bit-for-bit
      std::string de_ok;
      const bool dr_ok = ok_ac1 && gex_ac1->download_state(0, b_ac2.data(), b_ac1.data(), b_cols.data(), &de_ok);
      const int64_t ok_ac2_d = diff_words(in.ac2, b_ac2.data(), np * nb);
      const int64_t ok_ac1_d = diff_words(in.ac2, b_ac1.data(), np * nb);
      const int64_t ok_col_d = diff_words(cols.data(), b_cols.data(), nc);

      const bool pass_dl = ok && ok_ac1 &&
                           (!dr1 && dtrig1 == 1 && dac2_1 == 0 && dcol_1 == 0) &&
                           (!dr_nonres && dac2_nr == 0 && dac1_nr == 0 && dcol_nr == 0) &&
                           (!dr2 && dtrig2 == 1 && dac2_2 == 0 && dac1_2 == 0 && dcol_2 == 0) &&
                           (!dr3 && dtrig3 == 1 && dac2_3 == 0 && dac1_3 == 0 && dcol_3 == 0) &&
                           (dr_ok && ok_ac2_d == 0 && ok_ac1_d == 0 && ok_col_d == 0);
      record("fault1.cuda_direct_download_state_cols_and_ac1_fail_atomic", pass_dl,
             "stat_cols(trig=" + std::to_string(dtrig1) + ",ac2d=" + std::to_string(dac2_1) + ",cold=" + std::to_string(dcol_1) +
                 ") nonres_ac1(ac2d=" + std::to_string(dac2_nr) + ") ac1_cols(trig=" + std::to_string(dtrig2) +
                 ",ac2d=" + std::to_string(dac2_2) + ",ac1d=" + std::to_string(dac1_2) + ",cold=" + std::to_string(dcol_2) +
                 ") ac1_fail(trig=" + std::to_string(dtrig3) + ",ac2d=" + std::to_string(dac2_3) + ",ac1d=" + std::to_string(dac1_3) +
                 ") ok(d=" + std::to_string(ok_ac2_d + ok_ac1_d + ok_col_d) + ")");
    }
  }

  // Part B: Real hosted C-ABI swg_create/swg_advance/swg_sync/swg_state_token failing cols, DELHS, DELTM D2H!
  {
    setenv("SWG_BACKEND", "cuda", 1);
    setenv("SWG_ADMIT", "implemented", 1);
    setenv("SWG_FALLBACK", "none", 1);
    setenv("SWG_EXECUTOR", "levels", 1);
    setenv("SWG_MAPPING", "hybrid", 1);
    setenv("SWG_LAYOUT", "freq", 1);
    setenv("SWG_RUN_RECORD", "none", 1);

    auto run_hosted = [&](size_t fail_bytes, int fail_hit, int32_t* sync_rc, int64_t* tok_out, int64_t* ac2_diff,
                          int64_t* compda_diff, int* trig_out, std::vector<uint8_t>* final_ac2,
                          std::vector<uint8_t>* final_compda) -> bool {
      HostedSpec hs;
      if (!hs.load(cap)) return false;
      std::vector<uint8_t> snap_ac2 = *hs.buf("AC2");
      std::vector<uint8_t> snap_compda = *hs.buf("COMPDA");
      swg_handle* h = nullptr;
      if (swg_create(hs.spec, &h) != SWG_OK || !h) return false;
      int32_t backend = SWG_BACKEND_FORTRAN;
      const int32_t adv_rc = swg_advance(h, SWG_UNTIL_SOLVE, &backend);
      if (adv_rc != SWG_OK || backend != SWG_BACKEND_CUDA) {
        swg_destroy(h);
        return false;
      }
      if (fail_bytes > 0) g_d2h_fault.arm(fail_bytes, fail_hit);
      int64_t epoch = 0;
      *sync_rc = swg_sync(h, hs.spec, "*", SWG_TO_HOST, &epoch);
      *trig_out = g_d2h_fault.triggered;
      g_d2h_fault.disarm();
      *tok_out = -1;
      swg_state_token(h, tok_out);
      *ac2_diff = diff_words(reinterpret_cast<const float*>(snap_ac2.data()),
                             reinterpret_cast<const float*>(hs.buf("AC2")->data()), snap_ac2.size() / sizeof(float));
      *compda_diff = diff_words(reinterpret_cast<const float*>(snap_compda.data()),
                                reinterpret_cast<const float*>(hs.buf("COMPDA")->data()), snap_compda.size() / sizeof(float));
      if (final_ac2) *final_ac2 = *hs.buf("AC2");
      if (final_compda) *final_compda = *hs.buf("COMPDA");
      swg_destroy(h);
      return true;
    };

    // Clean reference first
    int32_t rc_ref = 0;
    int64_t tok_ref = 0, ad_ref = 0, cd_ref = 0;
    int tr_ref = 0;
    std::vector<uint8_t> ref_ac2, ref_compda;
    bool ok = run_hosted(0, 0, &rc_ref, &tok_ref, &ad_ref, &cd_ref, &tr_ref, &ref_ac2, &ref_compda) &&
              rc_ref == SWG_OK && tok_ref != 0 && ad_ref > 0 && cd_ref > 0;

    // 1. Fail cols D2H (after AC2 D2H succeeded into staging!)
    int32_t rc_c = 0;
    int64_t tok_c = -1, ad_c = -1, cd_c = -1;
    int tr_c = 0;
    ok = ok && run_hosted(static_cast<size_t>(swg::kNumCols) * np * sizeof(swg::real), 1, &rc_c, &tok_c, &ad_c, &cd_c, &tr_c, nullptr, nullptr);

    // 2. Fail DELHS D2H (after AC2 + cols D2H succeeded!)
    int32_t rc_h = 0;
    int64_t tok_h = -1, ad_h = -1, cd_h = -1;
    int tr_h = 0;
    ok = ok && run_hosted(np * sizeof(swg::real), 1, &rc_h, &tok_h, &ad_h, &cd_h, &tr_h, nullptr, nullptr);

    // 3. Fail DELTM D2H (after AC2 + cols + DELHS succeeded!)
    int32_t rc_t = 0;
    int64_t tok_t = -1, ad_t = -1, cd_t = -1;
    int tr_t = 0;
    ok = ok && run_hosted(np * sizeof(swg::real), 2, &rc_t, &tok_t, &ad_t, &cd_t, &tr_t, nullptr, nullptr);

    // 4. Clean recovery solve AFTER failed to_host resets poisoned executor
    int32_t rc_rec = 0;
    int64_t tok_rec = 0, ad_rec = 0, cd_rec = 0;
    int tr_rec = 0;
    std::vector<uint8_t> rec_ac2, rec_compda;
    ok = ok && run_hosted(0, 0, &rc_rec, &tok_rec, &ad_rec, &cd_rec, &tr_rec, &rec_ac2, &rec_compda);
    const int64_t rec_ac2_diff = (rec_ac2.size() == ref_ac2.size())
                                     ? diff_words(reinterpret_cast<const float*>(ref_ac2.data()),
                                                  reinterpret_cast<const float*>(rec_ac2.data()), ref_ac2.size() / 4)
                                     : -1;
    const int64_t rec_compda_diff = (rec_compda.size() == ref_compda.size())
                                        ? diff_words(reinterpret_cast<const float*>(ref_compda.data()),
                                                     reinterpret_cast<const float*>(rec_compda.data()), ref_compda.size() / 4)
                                        : -1;

    const bool pass = ok &&
                      (rc_c < 0 && tr_c == 1 && tok_c == 0 && ad_c == 0 && cd_c == 0) &&
                      (rc_h < 0 && tr_h == 1 && tok_h == 0 && ad_h == 0 && cd_h == 0) &&
                      (rc_t < 0 && tr_t == 1 && tok_t == 0 && ad_t == 0 && cd_t == 0) &&
                      (rc_rec == SWG_OK && tok_rec != 0 && rec_ac2_diff == 0 && rec_compda_diff == 0);
    record("fault1.cuda_hosted_cabi_sync_fail_atomic_ac2_compda_zero_token", pass,
           "cols(rc=" + std::to_string(rc_c) + ",ac2d=" + std::to_string(ad_c) + ",cd=" + std::to_string(cd_c) + ",tok=" + std::to_string(tok_c) +
               ") delhs(rc=" + std::to_string(rc_h) + ",ac2d=" + std::to_string(ad_h) + ",cd=" + std::to_string(cd_h) + ",tok=" + std::to_string(tok_h) +
               ") deltm(rc=" + std::to_string(rc_t) + ",ac2d=" + std::to_string(ad_t) + ",cd=" + std::to_string(cd_t) + ",tok=" + std::to_string(tok_t) +
               ") rec(ac2d=" + std::to_string(rec_ac2_diff) + ",cd=" + std::to_string(rec_compda_diff) + ")");
  }
}

// ============================================================================
// TEST 4: Class A #2a (conv_step summary D2H failure -> fatal poison & clean reset)
// ============================================================================
void test_fault2a_cuda_conv_step_d2h_poison(const swg::TInput& in, const swg::TTables& tab) {
  const size_t np = static_cast<size_t>(in.mcgrd);
  const size_t nb = static_cast<size_t>(in.nbins());
  const size_t ncompda = np * static_cast<size_t>(in.mcmvar);
  std::vector<swg::real> cols = pack_cols(in);

  auto run_clean_b2 = [&](std::vector<swg::real>* ac2_0, std::vector<float>* compda_0, std::vector<swg::TIterRecord>* log_0) -> bool {
    auto ex = swg::make_texec_cuda();
    swg::TExecSpec sp;
    sp.ncase = 2;
    sp.tab = &tab;
    sp.spcsig = in.spcsig;
    sp.ac1 = (in.nstatc == 1);
    sp.budget_bytes = swg::transport_budget_bytes(2, in.mcgrd, in.nbins(), sp.ac1);
    sp.executor = "levels";
    sp.mapping = "hybrid";
    sp.layout = "freq";
    std::string err;
    if (!ex->create(sp, &err)) return false;
    for (int c = 0; c < 2; ++c) {
      if (!ex->upload_state(c, in.ac2, sp.ac1 ? in.ac1 : nullptr, &err) || !ex->upload_cols(c, cols.data(), &err)) return false;
    }
    swg::TSolveConfig cfg;
    cfg.force_iterations = 3;
    swg::TSolver solver(in, tab, ex.get(), cfg, 2);
    if (!solver.begin(&err) || !solver.run(&err)) return false;
    ac2_0->resize(np * nb);
    std::vector<swg::real> dcols(static_cast<size_t>(swg::kNumCols) * np);
    if (!ex->download_state(0, ac2_0->data(), nullptr, dcols.data(), &err)) return false;
    compda_0->assign(in.compda, in.compda + ncompda);
    if (!solver.materialize(0, dcols.data(), solver.iters_begun(0), solver.iters_done(0), compda_0->data(), &err)) return false;
    *log_0 = solver.log(0);
    return true;
  };

  std::vector<swg::real> ref_ac2, rec_ac2;
  std::vector<float> ref_compda, rec_compda;
  std::vector<swg::TIterRecord> ref_log, rec_log;
  bool ok = run_clean_b2(&ref_ac2, &ref_compda, &ref_log);

  // Run 2 clean iterations so HSAC0/1/2 & SACC0/1/2 are populated, then fail conv_step D2H on iter 3!
  auto ex = swg::make_texec_cuda();
  swg::TExecSpec sp;
  sp.ncase = 2;
  sp.tab = &tab;
  sp.spcsig = in.spcsig;
  sp.ac1 = (in.nstatc == 1);
  sp.budget_bytes = swg::transport_budget_bytes(2, in.mcgrd, in.nbins(), sp.ac1);
  sp.executor = "levels";
  sp.mapping = "hybrid";
  sp.layout = "freq";
  std::string err;
  ok = ok && ex->create(sp, &err);
  for (int c = 0; c < 2; ++c)
    ok = ok && ex->upload_state(c, in.ac2, sp.ac1 ? in.ac1 : nullptr, &err) && ex->upload_cols(c, cols.data(), &err);
  swg::TSolveConfig cfg;
  cfg.force_iterations = 5;
  swg::TSolver solver(in, tab, ex.get(), cfg, 2);
  ok = ok && solver.begin(&err);
  for (int it = 0; it < 2; ++it) {
    ok = ok && solver.begin_iteration(&err);
    for (int s = 0; s < 4; ++s) ok = ok && solver.sweep(s, &err);
    ok = ok && solver.end_iteration(&err);
  }
  // Iter 3: run begin_iteration + 4 sweeps, then fail the 2*sizeof(ConvCaseSummary) D2H in end_iteration!
  ok = ok && solver.begin_iteration(&err);
  for (int s = 0; s < 4; ++s) ok = ok && solver.sweep(s, &err);
  g_d2h_fault.arm(2u * sizeof(swg::ConvCaseSummary), 1);
  std::string fail_err;
  const bool end_ret = solver.end_iteration(&fail_err);
  const int trig = g_d2h_fault.triggered;
  g_d2h_fault.disarm();

  // After disarming fault hook, EVERY retry/read/materialize on poisoned solver & executor MUST fail cleanly!
  std::string e_retry_end, e_retry_begin, e_retry_sweep, e_retry_fin, e_retry_mat, e_ex_conv, e_ex_dl, e_ex_del;
  const bool r_end = solver.end_iteration(&e_retry_end);
  const bool r_beg = solver.begin_iteration(&e_retry_begin);
  const bool r_swp = solver.sweep(0, &e_retry_sweep);
  const bool r_fin = solver.finish(&e_retry_fin);
  std::vector<float> tmp_compda(in.compda, in.compda + ncompda);
  std::vector<swg::real> dummy_dcols(static_cast<size_t>(swg::kNumCols) * np, 0.0f);
  const bool r_mat = solver.materialize(0, dummy_dcols.data(), 2, 2, tmp_compda.data(), &e_retry_mat);
  swg::ConvParams cp{};
  std::vector<swg::ConvCaseSummary> csum(2);
  const bool r_ex_conv = ex->conv_step(cp, 3, true, csum.data(), &e_ex_conv);
  std::vector<swg::real> tmp_ac2(np * nb);
  const bool r_ex_dl = ex->download_state(0, tmp_ac2.data(), nullptr, dummy_dcols.data(), &e_ex_dl);
  std::vector<swg::real> dh(np), dt(np);
  const bool r_ex_del = ex->download_conv_del(0, dh.data(), dt.data(), &e_ex_del);
  const bool fatal_flag = solver.is_fatal();

  // Destroy poisoned executor and verify clean recreate matches healthy reference bit-for-bit!
  ex->destroy();
  ex.reset();
  const bool rec_ok = run_clean_b2(&rec_ac2, &rec_compda, &rec_log);
  const int64_t rec_ac2_d = rec_ok ? diff_words(ref_ac2.data(), rec_ac2.data(), ref_ac2.size()) : -1;
  const int64_t rec_cd_d = rec_ok ? diff_words(ref_compda.data(), rec_compda.data(), ref_compda.size()) : -1;

  const bool all_refused = (!r_end && !r_beg && !r_swp && !r_fin && !r_mat && !r_ex_conv && !r_ex_dl && !r_ex_del);
  const bool pass = ok && !end_ret && trig == 1 && fatal_flag && all_refused && rec_ok && rec_ac2_d == 0 && rec_cd_d == 0;
  record("fault2a.cuda_conv_step_d2h_fail_poisons_blocks_retry_until_reset", pass,
         "end_ret=" + std::to_string(end_ret) + " trig=" + std::to_string(trig) + " fatal=" + std::to_string(fatal_flag) +
             " all_refused=" + std::to_string(all_refused) + " rec_ac2d=" + std::to_string(rec_ac2_d) +
             " rec_cdd=" + std::to_string(rec_cd_d));
}

// ============================================================================
// TEST 5: Class A #2b (B=2 wet NaN retires bad slot, healthy peer matches B=1 bit-for-bit!)
// ============================================================================
void test_fault2b_cuda_batch_nan_isolation(const swg::TInput& in, const swg::TTables& tab) {
  const size_t np = static_cast<size_t>(in.mcgrd);
  const size_t nb = static_cast<size_t>(in.nbins());
  const size_t ncompda = np * static_cast<size_t>(in.mcmvar);
  std::vector<swg::real> cols = pack_cols(in);

  // Pick a wet visited interior point from sweep 0 tasks
  int32_t wet_k = -1;
  for (const swg::TTask& t : tab.tasks[0]) {
    const int32_t k0 = t.k[0] - 1;
    if (k0 > 0 && in.col(in.jdp2)[k0] > in.depmin) {
      wet_k = k0;
      break;
    }
  }
  if (wet_k < 0) {
    record("fault2b.cuda_batch_wet_nan_peer_isolation", false, "no wet point found");
    return;
  }

  struct RefRun {
    std::vector<swg::real> ac2;
    std::vector<float> compda;
    std::vector<swg::TIterRecord> log;
  };
  auto run_b1_ref = [&](const std::string& exec_name, const std::string& map_name, RefRun* out) -> bool {
    auto ex = swg::make_texec_cuda();
    swg::TExecSpec sp;
    sp.ncase = 1;
    sp.tab = &tab;
    sp.spcsig = in.spcsig;
    sp.ac1 = (in.nstatc == 1);
    sp.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), sp.ac1);
    sp.executor = exec_name;
    sp.mapping = map_name;
    sp.layout = "freq";
    std::string err;
    if (!ex->create(sp, &err) || !ex->upload_state(0, in.ac2, sp.ac1 ? in.ac1 : nullptr, &err) || !ex->upload_cols(0, cols.data(), &err))
      return false;
    swg::TSolveConfig cfg;
    cfg.force_iterations = 5;
    swg::TSolver solver(in, tab, ex.get(), cfg, 1);
    if (!solver.begin(&err) || !solver.run(&err)) return false;
    out->ac2.resize(np * nb);
    std::vector<swg::real> dcols(static_cast<size_t>(swg::kNumCols) * np);
    if (!ex->download_state(0, out->ac2.data(), nullptr, dcols.data(), &err)) return false;
    out->compda.assign(in.compda, in.compda + ncompda);
    if (!solver.materialize(0, dcols.data(), solver.iters_begun(0), solver.iters_done(0), out->compda.data(), &err)) return false;
    out->log = solver.log(0);
    return true;
  };

  auto run_b2_nan = [&](const std::string& exec_name, const std::string& map_name, int bad_slot, const RefRun& ref,
                        std::string* why) -> bool {
    const int good_slot = 1 - bad_slot;
    auto ex = swg::make_texec_cuda();
    swg::TExecSpec sp;
    sp.ncase = 2;
    sp.tab = &tab;
    sp.spcsig = in.spcsig;
    sp.ac1 = (in.nstatc == 1);
    sp.budget_bytes = swg::transport_budget_bytes(2, in.mcgrd, in.nbins(), sp.ac1);
    sp.executor = exec_name;
    sp.mapping = map_name;
    sp.layout = "freq";
    std::string err;
    if (!ex->create(sp, &err)) {
      *why = "create:" + err;
      return false;
    }
    std::vector<swg::real> bad_ac2(in.ac2, in.ac2 + np * nb);
    for (size_t b = 0; b < nb; ++b) bad_ac2[static_cast<size_t>(wet_k) * nb + b] = std::numeric_limits<float>::quiet_NaN();
    for (int c = 0; c < 2; ++c) {
      const swg::real* src = (c == bad_slot) ? bad_ac2.data() : in.ac2;
      if (!ex->upload_state(c, src, sp.ac1 ? in.ac1 : nullptr, &err) || !ex->upload_cols(c, cols.data(), &err)) {
        *why = "upload:" + err;
        return false;
      }
    }
    swg::TSolveConfig cfg;
    cfg.force_iterations = 5;
    swg::TSolver solver(in, tab, ex.get(), cfg, 2);
    if (!solver.begin(&err)) {
      *why = "begin:" + err;
      return false;
    }
    for (int it = 0; it < 5; ++it) {
      if (!solver.begin_iteration(&err)) {
        *why = "beg_it:" + err;
        return false;
      }
      for (int s = 0; s < 4; ++s) {
        if (!solver.sweep(s, &err)) {
          *why = "sweep:" + err;
          return false;
        }
      }
      if (!solver.end_iteration(&err)) {
        *why = "end_it:" + err;
        return false;
      }
      if (it == 0) {
        if (solver.case_status(bad_slot) != swg::kCaseFailedNonFinite || !solver.finished(bad_slot) ||
            solver.finished(good_slot) || solver.active_count() != 1 || solver.case_nonfinite(bad_slot) <= 0) {
          *why = "iter1_status_bad";
          return false;
        }
      }
    }
    std::string fin_err;
    const bool fin_ret = solver.finish(&fin_err);
    if (fin_ret) {
      *why = "finish_should_report_failed_slot";
      return false;
    }
    if (solver.log(good_slot).size() != ref.log.size()) {
      *why = "good_log_len_mismatch";
      return false;
    }
    for (size_t i = 0; i < ref.log.size(); ++i) {
      const auto& a = solver.log(good_slot)[i];
      const auto& b = ref.log[i];
      if (a.iaccur != b.iaccur || a.wetgrd != b.wetgrd || fbits(a.accur) != fbits(b.accur) || fbits(a.ratio) != fbits(b.ratio) ||
          a.nonfinite != 0) {
        *why = "good_log_mismatch_it" + std::to_string(i + 1);
        return false;
      }
    }
    std::vector<swg::real> good_ac2(np * nb), good_dcols(static_cast<size_t>(swg::kNumCols) * np);
    if (!ex->download_state(good_slot, good_ac2.data(), nullptr, good_dcols.data(), &err)) {
      *why = "dl_good:" + err;
      return false;
    }
    std::vector<float> good_compda(in.compda, in.compda + ncompda);
    if (!solver.materialize(good_slot, good_dcols.data(), solver.iters_begun(good_slot), solver.iters_done(good_slot),
                            good_compda.data(), &err)) {
      *why = "mat_good:" + err;
      return false;
    }
    const int64_t ad = diff_words(ref.ac2.data(), good_ac2.data(), np * nb);
    const int64_t cd = diff_words(ref.compda.data(), good_compda.data(), ncompda);
    // Failed slot must refuse materialize without touching compda!
    std::vector<float> bad_compda_orig(in.compda, in.compda + ncompda);
    std::vector<float> bad_compda_test = bad_compda_orig;
    std::string bad_merr;
    const bool bad_mat = solver.materialize(bad_slot, good_dcols.data(), solver.iters_begun(bad_slot), solver.iters_done(bad_slot),
                                            bad_compda_test.data(), &bad_merr);
    const int64_t bad_touched = diff_words(bad_compda_orig.data(), bad_compda_test.data(), ncompda);
    if (ad != 0 || cd != 0 || bad_mat || bad_touched != 0) {
      *why = "ad=" + std::to_string(ad) + ",cd=" + std::to_string(cd) + ",bad_mat=" + std::to_string(bad_mat) +
             ",bad_touched=" + std::to_string(bad_touched);
      return false;
    }
    *why = "ok(bad_nf=" + std::to_string(solver.case_nonfinite(bad_slot)) + ")";
    return true;
  };

  RefRun ref_lev, ref_q;
  bool ok = run_b1_ref("levels", "hybrid", &ref_lev) && run_b1_ref("queue", "warp", &ref_q);
  std::string w1, w2, w3;
  const bool p1 = ok && run_b2_nan("levels", "hybrid", 1, ref_lev, &w1);
  const bool p2 = ok && run_b2_nan("levels", "hybrid", 0, ref_lev, &w2);
  const bool p3 = ok && run_b2_nan("queue", "warp", 1, ref_q, &w3);
  record("fault2b.cuda_batch_wet_nan_peer_isolation_levels_and_queue", p1 && p2 && p3,
         "lev_bad1=" + w1 + " lev_bad0=" + w2 + " q_bad1=" + w3);
}
#endif

// ============================================================================
// TEST 6: Class A #3 (All 7 stop_after phases x predictor={0,1} on SmemOnly + invalid refusal)
// ============================================================================
void test_fault3_stop_after_phases(const swg::TInput& in, const swg::TTables& tab, bool use_cuda) {
  const size_t np = static_cast<size_t>(in.mcgrd);
  const size_t nb = static_cast<size_t>(in.nbins());
  const size_t ncols = static_cast<size_t>(swg::kNumCols) * np;
  std::vector<swg::real> init_cols = pack_cols(in);

  // Verify valid_stop_after helper itself
  bool v_ok = true;
  for (int32_t ph = 0; ph <= 6; ++ph) v_ok = v_ok && swg::valid_stop_after(ph);
  for (int32_t bad : {-99, -1, 7, 8, 99}) v_ok = v_ok && !swg::valid_stop_after(bad);

  struct PhaseOut {
    std::vector<swg::real> ac2;
    std::vector<swg::real> cols;
    unsigned long long cnt[swg::kTNumCounters] = {};
    swg::FirstDiag fd{};
    int32_t slots = -1;
  };

  auto run_one = [&](bool cuda, const std::string& ex_name, const std::string& mp_name, int32_t stop_after, int32_t pred,
                     PhaseOut* out, std::string* why) -> bool {
    auto ex = cuda ? swg::make_texec_cuda() : swg::make_texec_cpu();
    swg::TExecSpec sp;
    sp.ncase = 1;
    sp.tab = &tab;
    sp.spcsig = in.spcsig;
    sp.ac1 = (in.nstatc == 1);
    sp.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), sp.ac1);
    sp.executor = ex_name;
    sp.mapping = mp_name;
    sp.layout = cuda ? "freq" : "dir";
    std::string err;
    if (!ex->create(sp, &err) || !ex->upload_state(0, in.ac2, sp.ac1 ? in.ac1 : nullptr, &err) ||
        !ex->upload_cols(0, init_cols.data(), &err)) {
      *why = "setup:" + err;
      return false;
    }
    swg::TParams p = tab.params;
    p.predictor = pred;
    p.mutant = 0;
    p.stop_after = stop_after;
    if (!ex->sweep(0, p, nullptr, &err)) {
      *why = "sweep:" + err;
      return false;
    }
    out->ac2.resize(np * nb);
    out->cols.resize(ncols);
    if (!ex->download_state(0, out->ac2.data(), nullptr, out->cols.data(), &err) ||
        !ex->case_counters(0, out->cnt, &out->fd, &err)) {
      *why = "dl:" + err;
      return false;
    }
    out->slots = ex->report().slots;
    return true;
  };

  // Run CPU reference for all 7 phases x predictor {0, 1}
  PhaseOut cpu_ref[2][7];
  std::string why;
  bool sem_ok = v_ok;
  for (int pred = 0; pred <= 1; ++pred) {
    for (int ph = 0; ph <= 6; ++ph) {
      if (!run_one(false, "levels", "", ph, pred, &cpu_ref[pred][ph], &why)) {
        record("fault3.stop_after_cpu_ref", false, "pred=" + std::to_string(pred) + " ph=" + std::to_string(ph) + " " + why);
        return;
      }
    }
    // Check semantic phase boundaries on CPU reference:
    //   kPhPred (1): for pred==0 SPREDT is skipped (AC2 unchanged); for pred==1 SPREDT runs (updates AC2);
    //                in both cases cols are unchanged vs initial.
    const swg::real* post_pred_ac2 = cpu_ref[pred][swg::kPhPred].ac2.data();
    if (pred == 0) {
      sem_ok = sem_ok && (diff_words(in.ac2, post_pred_ac2, np * nb) == 0);
    }
    sem_ok = sem_ok && (diff_words(init_cols.data(), cpu_ref[pred][swg::kPhPred].cols.data(), ncols) == 0);
    //   kPhIntgrl (2): cols updated (non-predictor), AC2 == post-pred AC2, kTCntSolved == 0
    sem_ok = sem_ok && (diff_words(post_pred_ac2, cpu_ref[pred][swg::kPhIntgrl].ac2.data(), np * nb) == 0);
    sem_ok = sem_ok && (cpu_ref[pred][swg::kPhIntgrl].cnt[swg::kTCntSolved] == 0);
    if (pred == 0) {
      sem_ok = sem_ok && (diff_words(init_cols.data(), cpu_ref[pred][swg::kPhIntgrl].cols.data(), ncols) > 0);
    }
    //   kPhAction (3) & kPhSolpre (4): AC2 == post-pred AC2, kTCntSolved > 0
    for (int ph : {swg::kPhAction, swg::kPhSolpre}) {
      sem_ok = sem_ok && (diff_words(post_pred_ac2, cpu_ref[pred][ph].ac2.data(), np * nb) == 0);
      sem_ok = sem_ok && (cpu_ref[pred][ph].cnt[swg::kTCntSolved] > 0);
    }
    //   kPhSolve (5): AC2 updated vs post-pred AC2, kTCntRescaledRows == 0
    sem_ok = sem_ok && (diff_words(post_pred_ac2, cpu_ref[pred][swg::kPhSolve].ac2.data(), np * nb) > 0);
    sem_ok = sem_ok && (cpu_ref[pred][swg::kPhSolve].cnt[swg::kTCntRescaledRows] == 0);
    //   kPhRescale (6) == kPhAll (0) bit-for-bit
    sem_ok = sem_ok && (diff_words(cpu_ref[pred][swg::kPhRescale].ac2.data(), cpu_ref[pred][swg::kPhAll].ac2.data(), np * nb) == 0);
    sem_ok = sem_ok && (diff_words(cpu_ref[pred][swg::kPhRescale].cols.data(), cpu_ref[pred][swg::kPhAll].cols.data(), ncols) == 0);
  }

  // Test invalid stop_after refusal BEFORE mutation on CPU (and CUDA if enabled)
  auto test_invalid = [&](bool cuda) -> bool {
    auto ex = cuda ? swg::make_texec_cuda() : swg::make_texec_cpu();
    swg::TExecSpec sp;
    sp.ncase = 1;
    sp.tab = &tab;
    sp.spcsig = in.spcsig;
    sp.ac1 = (in.nstatc == 1);
    sp.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), sp.ac1);
    sp.executor = "levels";
    sp.mapping = cuda ? "warp" : "";
    sp.layout = cuda ? "freq" : "dir";
    std::string err;
    if (!ex->create(sp, &err) || !ex->upload_state(0, in.ac2, sp.ac1 ? in.ac1 : nullptr, &err) ||
        !ex->upload_cols(0, init_cols.data(), &err))
      return false;
    for (int32_t bad : {-1, 7, 99}) {
      swg::TParams bp = tab.params;
      bp.predictor = 0;
      bp.mutant = 0;
      bp.stop_after = bad;
      if (ex->sweep(0, bp, nullptr, &err)) return false;
      swg::CaseState cs{};
      cs.params = bp;
      if (ex->set_case_state(0, cs, false, &err)) return false;
      std::vector<swg::real> ra2(in.ac2, in.ac2 + np * nb), rcols = init_cols,
                             rslot(static_cast<size_t>(swg::transport_workspace(in.mdc, in.msc)), 0.0f);
      unsigned long long rcnt[swg::kTNumCounters] = {};
      if (!tab.tasks[0].empty() && ex->replay_task(tab.tasks[0][0], bp, ra2.data(), nullptr, rcols.data(), rslot.data(), rcnt, &err))
        return false;
    }
    // Verify state untouched after all invalid rejections!
    std::vector<swg::real> a2(np * nb), cols(ncols);
    unsigned long long cnt[swg::kTNumCounters] = {};
    if (!ex->download_state(0, a2.data(), nullptr, cols.data(), &err) || !ex->counters(cnt, &err)) return false;
    if (diff_words(in.ac2, a2.data(), np * nb) != 0 || diff_words(init_cols.data(), cols.data(), ncols) != 0) return false;
    for (int i = 0; i < swg::kTNumCounters; ++i)
      if (cnt[i] != 0) return false;
    return true;
  };
  const bool cpu_inv_ok = test_invalid(false);
  record("fault3.cpu_stop_after_semantics_and_invalid_refusal", sem_ok && cpu_inv_ok,
         "sem_ok=" + std::to_string(sem_ok) + " invalid_refused_unmutated=" + std::to_string(cpu_inv_ok));

  if (!use_cuda) return;
#if defined(SWG_HAVE_CUDA)
  const std::pair<std::string, std::string> cuda_specs[] = {
      {"levels", "cta"},
      {"levels", "warp"},
      {"queue", "warp"},
  };
  bool cuda_ok = test_invalid(true);
  int64_t total_ac2_d = 0, total_col_d = 0, total_cnt_d = 0, total_fd_d = 0, max_slots = 0;
  std::string first_bad;
  for (const auto& cm : cuda_specs) {
    for (int pred = 0; pred <= 1; ++pred) {
      for (int ph = 0; ph <= 6; ++ph) {
        PhaseOut got;
        std::string w;
        if (!run_one(true, cm.first, cm.second, ph, pred, &got, &w)) {
          cuda_ok = false;
          if (first_bad.empty()) first_bad = cm.first + ":" + cm.second + " ph=" + std::to_string(ph) + " " + w;
          continue;
        }
        max_slots = std::max<int64_t>(max_slots, got.slots);
        if (got.slots != 0) {
          cuda_ok = false;
          if (first_bad.empty()) first_bad = cm.first + ":" + cm.second + " slots=" + std::to_string(got.slots);
        }
        const PhaseOut& ref = cpu_ref[pred][ph];
        const int64_t ad = diff_words(ref.ac2.data(), got.ac2.data(), np * nb);
        const int64_t cd = diff_words(ref.cols.data(), got.cols.data(), ncols);
        int64_t kd = 0;
        for (int i = 0; i < swg::kTNumCounters; ++i) kd += (ref.cnt[i] != got.cnt[i]);
        const int64_t fdd = (ref.fd.valid != got.fd.valid || ref.fd.serial_rank != got.fd.serial_rank ||
                             ref.fd.phase_id != got.fd.phase_id || ref.fd.event_id != got.fd.event_id ||
                             ref.fd.bin_id != got.fd.bin_id)
                                ? 1
                                : 0;
        total_ac2_d += ad;
        total_col_d += cd;
        total_cnt_d += kd;
        total_fd_d += fdd;
        if (ad || cd || kd || fdd) {
          cuda_ok = false;
          if (first_bad.empty())
            first_bad = cm.first + ":" + cm.second + " pred=" + std::to_string(pred) + " ph=" + std::to_string(ph) +
                        " ad=" + std::to_string(ad) + " cd=" + std::to_string(cd) + " kd=" + std::to_string(kd) +
                        " fd=" + std::to_string(fdd);
        }
      }
    }
  }
  record("fault3.cuda_smem_only_stop_after_all_7_phases_x_pred_and_invalid", cuda_ok,
         "max_slots=" + std::to_string(max_slots) + " ac2d=" + std::to_string(total_ac2_d) +
             " cold=" + std::to_string(total_col_d) + " cntd=" + std::to_string(total_cnt_d) +
             " fdd=" + std::to_string(total_fd_d) + (first_bad.empty() ? "" : " bad=" + first_bad));
#endif
}

// ============================================================================
// TEST 7: Class A #6 (Release swgcore refuses every mutant fail-closed!)
// ============================================================================
void test_fault6_release_mutant_refusal(const swg::TInput& in, const swg::TTables& tab, bool use_cuda) {
  auto run_for = [&](bool cuda) -> bool {
    auto ex = cuda ? swg::make_texec_cuda() : swg::make_texec_cpu();
    swg::TExecSpec sp;
    sp.ncase = 1;
    sp.tab = &tab;
    sp.spcsig = in.spcsig;
    sp.ac1 = (in.nstatc == 1);
    sp.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), sp.ac1);
    sp.executor = "levels";
    sp.mapping = cuda ? "hybrid" : "";
    sp.layout = cuda ? "freq" : "dir";
    std::string err;
    std::vector<swg::real> cols = pack_cols(in);
    if (!ex->create(sp, &err) || !ex->upload_state(0, in.ac2, sp.ac1 ? in.ac1 : nullptr, &err) || !ex->upload_cols(0, cols.data(), &err))
      return false;
    for (int32_t m : {swg::kMutBsbtCoef, swg::kMutSintgrlReorder, swg::kMutSplitEarlyPub, swg::kMutSplitRhsOrder}) {
      swg::TParams p = tab.params;
      p.predictor = 0;
      p.mutant = m;
      p.stop_after = swg::kPhAll;
      if (ex->sweep(0, p, nullptr, &err)) return false;
      swg::CaseState cs{};
      cs.params = p;
      if (ex->set_case_state(0, cs, false, &err)) return false;
    }
    swg::ConvParams cp{};
    cp.mutant = swg::kConvMutDropIaccur;
    swg::ConvCaseSummary sum{};
    if (ex->conv_step(cp, 1, false, &sum, &err)) return false;
    return true;
  };
  const bool cpu_ok = run_for(false);
  bool cuda_ok = true;
#if defined(SWG_HAVE_CUDA)
  if (use_cuda) cuda_ok = run_for(true);
#else
  (void)use_cuda;
#endif
  record("fault6.release_swgcore_refuses_all_mutants_fail_closed", cpu_ok && cuda_ok,
         "cpu_refused=" + std::to_string(cpu_ok) + " cuda_refused=" + std::to_string(cuda_ok));
}

// ============================================================================
// TEST 8: Item #9 (Odd MSC=31 16B SMEM alignment & debug head/tail canaries)
// ============================================================================
#if defined(SWG_HAVE_CUDA)
void test_fault9_msc31_smem_alignment_and_debug_canaries() {
  OddMsc31Deck d;
  d.build(/*propsc=*/2);  // SORDUP on 36x31
  swg::TTables tab;
  std::string err;
  if (!swg::build_tables(d.in, swg::TBuildOptions{}, &tab, &err)) {
    record("fault9.msc31_smem_16b_alignment_and_debug_canaries", false, "build_tables:" + err);
    return;
  }
  const size_t np = static_cast<size_t>(d.in.mcgrd);
  const size_t nb = static_cast<size_t>(d.in.nbins());
  const size_t ncols = static_cast<size_t>(swg::kNumCols) * np;
  std::vector<swg::real> init_cols = pack_cols(d.in);

  // CPU reference (3 forced iters)
  std::vector<swg::real> ref_ac2(np * nb), ref_cols(ncols);
  {
    auto cex = swg::make_texec_cpu();
    swg::TExecSpec sp;
    sp.ncase = 1;
    sp.tab = &tab;
    sp.spcsig = d.in.spcsig;
    sp.budget_bytes = swg::transport_budget_bytes(1, d.in.mcgrd, d.in.nbins(), false);
    cex->create(sp, &err);
    cex->upload_state(0, d.in.ac2, nullptr, &err);
    cex->upload_cols(0, init_cols.data(), &err);
    swg::TSolveConfig cfg;
    cfg.force_iterations = 3;
    swg::TSolver solver(d.in, tab, cex.get(), cfg, 1);
    solver.begin(&err);
    solver.run(&err);
    cex->download_state(0, ref_ac2.data(), nullptr, ref_cols.data(), &err);
  }

  const std::pair<std::string, std::string> specs[] = {
      {"levels", "cta"},
      {"levels", "warp"},
      {"levels", "hybrid"},
      {"queue", "warp"},
  };
  bool ok = true;
  uint64_t min_canaries = std::numeric_limits<uint64_t>::max();
  uint64_t total_split_a = 0;
  std::string bad;
  for (bool enable_split : {false, true}) {
    for (const auto& cm : specs) {
      auto gex = swg::make_texec_cuda();
      swg::TExecSpec sp;
      sp.ncase = 1;
      sp.tab = &tab;
      sp.spcsig = d.in.spcsig;
      sp.budget_bytes = swg::transport_budget_bytes(1, d.in.mcgrd, d.in.nbins(), false);
      sp.executor = cm.first;
      sp.mapping = cm.second;
      sp.layout = "freq";
      sp.enable_ab_split = enable_split;
      sp.check_each_sweep = true;
      if (!gex->create(sp, &err) || !gex->upload_state(0, d.in.ac2, nullptr, &err) || !gex->upload_cols(0, init_cols.data(), &err)) {
        ok = false;
        bad = cm.first + ":" + cm.second + " create:" + err;
        continue;
      }
      swg::TSolveConfig cfg;
      cfg.force_iterations = 3;
      swg::TSolver solver(d.in, tab, gex.get(), cfg, 1);
      if (!solver.begin(&err) || !solver.run(&err)) {
        ok = false;
        bad = cm.first + ":" + cm.second + " split=" + std::to_string(enable_split) + " run:" + err;
        continue;
      }
      std::vector<swg::real> a2(np * nb), cols(ncols);
      if (!gex->download_state(0, a2.data(), nullptr, cols.data(), &err)) {
        ok = false;
        bad = cm.first + ":" + cm.second + " dl:" + err;
        continue;
      }
      const swg::TExecReport rep = gex->report();
      const int64_t ad = diff_words(ref_ac2.data(), a2.data(), np * nb);
      const int64_t cd = diff_words(ref_cols.data(), cols.data(), ncols);
      const bool align_ok = (rep.smem_bytes > 0 && (rep.smem_bytes % 16) == 0);
      const bool split_ok = enable_split ? (rep.split_a_sweeps > 0) : (rep.split_a_sweeps == 0);
      const bool canary_ok = (!swg::kTDebugChecks) || (rep.canary_checks > 0);
      min_canaries = std::min(min_canaries, rep.canary_checks);
      if (enable_split) total_split_a += rep.split_a_sweeps;
      if (ad != 0 || cd != 0 || rep.slots != 0 || !align_ok || !split_ok || !canary_ok) {
        ok = false;
        if (bad.empty())
          bad = cm.first + ":" + cm.second + " split=" + std::to_string(enable_split) + " ad=" + std::to_string(ad) +
                " cd=" + std::to_string(cd) + " slots=" + std::to_string(rep.slots) + " smemB=" + std::to_string(rep.smem_bytes) +
                " canaries=" + std::to_string(rep.canary_checks);
      }
    }
  }
  record("fault9.msc31_smem_16b_alignment_and_debug_canaries", ok,
         "debug=" + std::to_string(swg::kTDebugChecks ? 1 : 0) + " min_canaries=" + std::to_string(min_canaries) +
             " opt_in_split_a_sweeps=" + std::to_string(total_split_a) + (bad.empty() ? "" : " bad=" + bad));
}
#endif

}  // namespace

int main(int argc, char** argv) {
  std::string cap_path, json_path;
  bool use_cuda = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--capsule") cap_path = next();
    else if (a == "--cuda") use_cuda = true;
    else if (a == "--json") json_path = next();
    else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      return 2;
    }
  }
  if (cap_path.empty()) {
    std::fprintf(stderr, "usage: test_speed_faults --capsule <sordup.swgc> [--cuda] [--json out.json]\n");
    return 2;
  }

  swg::Capsule cap;
  swg::TInput in;
  swg::TTables tab;
  std::string err;
  if (!cap.load(cap_path, &err)) {
    std::fprintf(stderr, "capsule load: %s\n", err.c_str());
    return 2;
  }
  swg::CapsuleSource src(cap);
  if (!swg::load_tinput(src, &in, &err) || !swg::build_tables(in, swg::TBuildOptions{}, &tab, &err)) {
    std::fprintf(stderr, "input/tables: %s\n", err.c_str());
    return 2;
  }

  test_fault1_cpu_atomic_compda(in, tab);
  test_fault3_stop_after_phases(in, tab, use_cuda);
  test_fault6_release_mutant_refusal(in, tab, use_cuda);
#if defined(SWG_HAVE_CUDA)
  if (use_cuda) {
    test_fault1_cuda_direct_and_hosted(cap, in, tab);
    test_fault2a_cuda_conv_step_d2h_poison(in, tab);
    test_fault2b_cuda_batch_nan_isolation(in, tab);
    test_fault9_msc31_smem_alignment_and_debug_canaries();
  }
#endif

  int failed = 0;
  for (const auto& c : g_checks)
    if (!c.ok) ++failed;

  if (!json_path.empty()) {
    std::ofstream f(json_path);
    f << "{\n  \"pass\": " << (failed == 0 ? "true" : "false") << ",\n  \"debug_checks\": " << (swg::kTDebugChecks ? "true" : "false")
      << ",\n  \"checks\": [\n";
    for (size_t i = 0; i < g_checks.size(); ++i) {
      f << "    {\"name\": \"" << json_esc(g_checks[i].name) << "\", \"ok\": " << (g_checks[i].ok ? "true" : "false")
        << ", \"detail\": \"" << json_esc(g_checks[i].detail) << "\"}" << (i + 1 < g_checks.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
  }
  std::printf("[speed-faults] %zu/%zu PASS (debug_checks=%d)\n", g_checks.size() - static_cast<size_t>(failed), g_checks.size(),
              swg::kTDebugChecks ? 1 : 0);
  return failed == 0 ? 0 : 1;
}
