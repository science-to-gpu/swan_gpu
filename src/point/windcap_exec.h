// Execution layer of the wind / whitecapping / spherical slice: a TExec (so the transport solve driver
// TSolver runs it unchanged: zero list, four sweeps, convergence record, SWSTPC, stop test) over the unified
// Executor<WindCapPointFn<LayoutPolicy, FpProfile, Math>, ...>, plus the slice's own surface:
//   - kWNumCols device columns per case (the six transport ones + JUSTAR and the ADDDIS targets),
//   - per-iteration WParams (PRECOR iteration 1 = TParams::predictor in a stationary solve),
//   - kWNumCounters exact per-case counters and the slice's uncovered-arm check,
//   - a V0 phase-capture replay of one task (WCapture).
// Layout: DirFast only (FreqFast for this slice is m1a-speed's business; refused here).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "point/texec.h"
#include "point/windcap_case.h"

namespace swg {

struct WExecOptions {
  int32_t canary = 0;      // kWCanary* bits
  bool frozen_p = true;    // SWCAP takes P from the frozen tables when allowed (both profiles; --live-p turns it off)
  bool capture = false;    // reserve the V0 capture buffers
};

// Host copy of one task's phase capture (canonical DirFast order is,id; [kWNumCols] column snapshots)
struct WCaptureHost {
  int32_t have_src_wcap = 0, wcap_active = 0, have_mw = 0;
  float ufric_src = 0, fpm_src = 0;
  float mw[11] = {};
  int32_t mwdef[11] = {};
  std::vector<float> cad, cad_in, pred_ac2, wind_ra, wind_da, wcap_ra, wcap_da, src_ra, src_da, gen0, gen1, dis1, alimw, groww, act_ra, act_da,
      act_la, act_ua, tr01, tr11, tr02, tr12, spre_ra, spre_da, spre_la, spre_ua, solve_ac2, resc_ac2, exit_ac2;
  std::vector<float> cols_intgrl, cols_adddis, cols_exit;
};
constexpr int32_t kWCapArrays = 29;  // [nb] arrays of WCapture

class WExec : public TExec {
 public:
  // create with the slice's tables (TExecSpec::tab must be &wt->t)
  virtual bool wcreate(const TExecSpec& spec, const WTables* wt, const WExecOptions& opt, std::string* err) = 0;
  // all kWNumCols device columns of a case, [kWNumCols][npoint]
  virtual bool upload_wcols(int32_t icase, const real* cols, std::string* err) = 0;
  virtual bool download_wcols(int32_t icase, real* cols, std::string* err) = 0;
  virtual bool wcounters(unsigned long long out[kWNumCounters], std::string* err) = 0;
  virtual bool wcase_counters(int32_t icase, unsigned long long out[kWNumCounters], std::string* err) = 0;
  // V0: one task on case 0 with phase capture. ac2: full canonical state (rows of the stencil are uploaded,
  // the own row is returned); cols: [kWNumCols][npoint] (own entries uploaded and returned).
  virtual bool wreplay(int s, const TTask& t, bool iter1, real* ac2, real* cols, WCaptureHost* cap, unsigned long long cnt[kWNumCounters],
                       std::string* err) = 0;
  virtual void set_options(const WExecOptions& opt) = 0;

  // the base TExec surface this slice does not support
  bool set_case_state(int32_t, const CaseState&, bool, std::string* err) override { return unsupported(err, "set_case_state"); }
  bool get_case_state(int32_t, CaseState*, std::string* err) override { return unsupported(err, "get_case_state"); }
  bool copy_ac1(std::string* err) override { return unsupported(err, "copy_ac1"); }
  bool scatter(int32_t, const int32_t*, const real*, int32_t, std::string* err) override { return unsupported(err, "scatter"); }
  bool replay_task(const TTask&, const TParams&, real*, const real*, real*, real*, unsigned long long*, std::string* err) override {
    return unsupported(err, "replay_task (use wreplay)");
  }
  bool create(const TExecSpec&, std::string* err) override { return unsupported(err, "create (use wcreate)"); }
  bool upload_cols(int32_t, const real*, std::string* err) override { return unsupported(err, "upload_cols (use upload_wcols)"); }

 protected:
  static bool unsupported(std::string* err, const char* what) {
    if (err) *err = std::string("windcap executor: ") + what + " is not supported";
    return false;
  }
};

std::unique_ptr<WExec> make_wexec_cpu();
std::unique_ptr<WExec> make_wexec_cuda();  // nullptr when built without cuda

// The slice's uncovered arms (kTUncovered + kWUncovered) taken in `cnt`: false + *err names the first.
bool windcap_check_uncovered(const unsigned long long cnt[kWNumCounters], std::string* err);

// Per-option memory budget: transport budget + the extra columns + the frozen tables
uint64_t windcap_budget_bytes(int32_t ncase, int32_t npoint, int32_t mdc, int32_t msc);

}  // namespace swg
