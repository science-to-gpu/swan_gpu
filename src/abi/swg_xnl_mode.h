// ADR-0008 Explicit Fail-Closed Parser & Validator for SWG_XNL_MODE and SWG_XNL_LAG.
//
// Authority: docs/adr/ADR-0008-exact-xnl-wrt-gpu.md & docs/consortium/XNL_WRT_RESOLUTION.md.
// Contracts consumed (read-only): src/phys/xnl/xnl_plan_contract.h.
//
// Rules:
//   - SWG_XNL_MODE defaults to XnlMode::kStrict (0 IEEE-754 bit diffs vs SWAN 41.51 bbd80445).
//   - SWG_XNL_MODE=fast requires explicit opt-in (`allow_fast_opt_in == true`); NEVER silent!
//   - Any unknown string -> XnlPlanStatus::kRefusedInvalidMode (fail-closed).
//   - SWG_XNL_LAG defaults to 1 (every iteration); SWG_XNL_LAG=2 is stationary-only, requires
//     XnlMode::kFast, and mandates >= 2 fresh confirming iterations before STOPC; any other
//     string or non-stationary lag -> XnlPlanStatus::kRefusedInvalidMode (fail-closed).
//   - Compile-time mutant kXnlCrownMutSilentFast activates ONLY under template<bool kMutants=true>.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "phys/xnl/xnl_plan_contract.h"

namespace swg {
namespace abi {

struct XnlModeConfig {
  phys::xnl::XnlMode mode = phys::xnl::XnlMode::kStrict;
  int32_t lag_stride = 1;           // 1 = fresh every iter (default), 2 = stationary lag opt-in
  int32_t min_confirm_iters = 0;    // 0 when lag_stride == 1; >= 2 fresh confirming iters when lag_stride == 2
  bool fast_explicitly_set = false; // true iff caller/env explicitly requested "fast"
};

inline const char* xnl_mode_name(phys::xnl::XnlMode m) noexcept {
  return (m == phys::xnl::XnlMode::kFast) ? "fast" : "strict";
}

// Pure string parser for SWG_XNL_MODE (strict default, fast opt-in only, unknown -> kRefusedInvalidMode).
// Under template<bool kMutants=true> with mutant == kXnlCrownMutSilentFast, silently activates kFast
// so validation tests prove silent fast activation is caught and killed.
template <bool kMutants = false>
inline phys::xnl::XnlPlanStatus parse_xnl_mode(const char* mode_str, bool allow_fast_opt_in, int32_t mutant,
                                               phys::xnl::XnlMode* out_mode, bool* out_explicit_fast = nullptr,
                                               std::string* err = nullptr) {
  using phys::xnl::XnlMode;
  using phys::xnl::XnlPlanStatus;
  if (!out_mode) {
    if (err) *err = "parse_xnl_mode: null out_mode";
    return XnlPlanStatus::kRuntimeError;
  }
  if (out_explicit_fast) *out_explicit_fast = false;
  *out_mode = XnlMode::kStrict;

  if (mode_str == nullptr || mode_str[0] == '\0') {
    if constexpr (kMutants) {
      if (mutant == phys::xnl::kXnlCrownMutSilentFast) {
        *out_mode = XnlMode::kFast;
        if (out_explicit_fast) *out_explicit_fast = false;
        return XnlPlanStatus::kOk;
      }
    } else {
      (void)mutant;
    }
    return XnlPlanStatus::kOk;
  }

  if (std::strcmp(mode_str, "strict") == 0) {
    if constexpr (kMutants) {
      if (mutant == phys::xnl::kXnlCrownMutSilentFast) {
        *out_mode = XnlMode::kFast;
        if (out_explicit_fast) *out_explicit_fast = false;
        return XnlPlanStatus::kOk;
      }
    }
    *out_mode = XnlMode::kStrict;
    return XnlPlanStatus::kOk;
  }

  if (std::strcmp(mode_str, "fast") == 0) {
    if (!allow_fast_opt_in) {
      if (err) *err = "SWG_XNL_MODE=fast refused fail-closed (explicit gpu-implemented opt-in required)";
      return XnlPlanStatus::kRefusedInvalidMode;
    }
    *out_mode = XnlMode::kFast;
    if (out_explicit_fast) *out_explicit_fast = true;
    return XnlPlanStatus::kOk;
  }

  if (err) {
    *err = std::string("SWG_XNL_MODE='") + mode_str +
           "' refused fail-closed (expected 'strict' or opt-in 'fast')";
  }
  return XnlPlanStatus::kRefusedInvalidMode;
}

// Pure string parser for SWG_XNL_LAG ("1" default, "2" stationary-only opt-in with >=2 fresh confirming iters).
inline phys::xnl::XnlPlanStatus parse_xnl_lag(const char* lag_str, bool is_stationary, int32_t* out_lag,
                                              int32_t* out_confirm_iters = nullptr, std::string* err = nullptr) {
  using phys::xnl::XnlPlanStatus;
  if (!out_lag) {
    if (err) *err = "parse_xnl_lag: null out_lag";
    return XnlPlanStatus::kRuntimeError;
  }
  *out_lag = 1;
  if (out_confirm_iters) *out_confirm_iters = 0;

  if (lag_str == nullptr || lag_str[0] == '\0' || std::strcmp(lag_str, "1") == 0) {
    return XnlPlanStatus::kOk;
  }

  if (std::strcmp(lag_str, "2") == 0) {
    if (!is_stationary) {
      if (err) *err = "SWG_XNL_LAG=2 refused fail-closed (stationary NSTATC=0 runs only)";
      return XnlPlanStatus::kRefusedInvalidMode;
    }
    *out_lag = 2;
    if (out_confirm_iters) *out_confirm_iters = 2;
    return XnlPlanStatus::kOk;
  }

  if (err) {
    *err = std::string("SWG_XNL_LAG='") + lag_str + "' refused fail-closed (expected '1' or stationary '2')";
  }
  return XnlPlanStatus::kRefusedInvalidMode;
}

// Combined fail-closed parser validating both SWG_XNL_MODE and SWG_XNL_LAG together.
// Enforces: SWG_XNL_LAG=2 requires SWG_XNL_MODE=fast (Mode 1 strict MUST remain 0-bit-diff fresh every iter).
template <bool kMutants = false>
inline phys::xnl::XnlPlanStatus parse_xnl_env_options(const char* mode_str, const char* lag_str,
                                                      bool is_stationary, bool allow_fast_opt_in,
                                                      int32_t mutant, XnlModeConfig* out,
                                                      std::string* err = nullptr) {
  using phys::xnl::XnlMode;
  using phys::xnl::XnlPlanStatus;
  if (!out) {
    if (err) *err = "parse_xnl_env_options: null out";
    return XnlPlanStatus::kRuntimeError;
  }
  XnlModeConfig cfg{};
  const XnlPlanStatus ms =
      parse_xnl_mode<kMutants>(mode_str, allow_fast_opt_in, mutant, &cfg.mode, &cfg.fast_explicitly_set, err);
  if (ms != XnlPlanStatus::kOk) return ms;

  const XnlPlanStatus ls =
      parse_xnl_lag(lag_str, is_stationary, &cfg.lag_stride, &cfg.min_confirm_iters, err);
  if (ls != XnlPlanStatus::kOk) return ls;

  if (cfg.lag_stride == 2 && cfg.mode != XnlMode::kFast) {
    if (err) *err = "SWG_XNL_LAG=2 refused fail-closed in strict mode (requires SWG_XNL_MODE=fast)";
    return XnlPlanStatus::kRefusedInvalidMode;
  }
  if (cfg.lag_stride == 2 && cfg.min_confirm_iters < 2) {
    if (err) *err = "SWG_XNL_LAG=2 requires >= 2 fresh confirming iterations";
    return XnlPlanStatus::kRefusedInvalidMode;
  }
  *out = cfg;
  return XnlPlanStatus::kOk;
}

// Convenience wrapper reading process environment variables SWG_XNL_MODE and SWG_XNL_LAG.
template <bool kMutants = false>
inline phys::xnl::XnlPlanStatus read_xnl_env_options(bool is_stationary, bool allow_fast_opt_in,
                                                     int32_t mutant, XnlModeConfig* out,
                                                     std::string* err = nullptr) {
  const char* mode_env = std::getenv("SWG_XNL_MODE");
  const char* lag_env = std::getenv("SWG_XNL_LAG");
  return parse_xnl_env_options<kMutants>(mode_env, lag_env, is_stationary, allow_fast_opt_in, mutant, out, err);
}

// Helper for Mode-2 F5 stationary lag: determines whether iteration `iter` may reuse lagged MEMNL4
// or must evaluate fresh (always fresh on iter==1, on even/odd cadence, or when confirming STOPC).
inline bool xnl_lag_must_refresh(const XnlModeConfig& cfg, int32_t iter, int32_t fresh_confirm_count,
                                 bool near_converged) noexcept {
  if (cfg.lag_stride <= 1 || cfg.mode != phys::xnl::XnlMode::kFast) return true;
  if (iter <= 1) return true;
  if (near_converged || fresh_confirm_count > 0) return true;
  return ((iter - 1) % cfg.lag_stride) == 0;
}

}  // namespace abi
}  // namespace swg
