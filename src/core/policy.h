// Compile-time execution policies of SWAN_GPU (ADR-0002 row 3, ADR-0004 §3, ADR-0006 §§1,3,4).
// Single-source header: builds identically for CPU and CUDA backends.
//
// Policies:
//   LayoutPolicy  DirFast (SWAN host order: is*MDC + id) | FreqFast (id*MSC + is)
//   FpProfile     StrictProfile (--fmad=false / -ffp-contract=off) | ProdProfile (--fmad=true / -ffp-contract=fast)
//   GroupPolicy   SharedGroup (G=1 zero-overhead direct view, compile-time constant group 0)
//   SpillPolicy   NoSpill (production/release: zero spill code/overhead) | SpillPhase (validation targets only)
#pragma once
#include <cstdint>

#include "core/fn.h"

namespace swg {

// --- Compile-time bin layout policies (ADR-0002 row 3, ADR-0006 §1) --------------------------------
// Offsets inside one spectrum are 32-bit (MDC*MSC << 2^31); only the [case][point] base is 64-bit.
struct DirFast {
  static constexpr bool is_dir_fast = true;
  static constexpr bool is_freq_fast = false;
  static constexpr const char* name() { return "dir"; }
  SWG_FN static int32_t off(int32_t id, int32_t is, int32_t mdc, int32_t /*msc*/) { return is * mdc + id; }
};

struct FreqFast {
  static constexpr bool is_dir_fast = false;
  static constexpr bool is_freq_fast = true;
  static constexpr const char* name() { return "freq"; }
  SWG_FN static int32_t off(int32_t id, int32_t is, int32_t /*mdc*/, int32_t msc) { return id * msc + is; }
};

// Logical strided bin view for one spectrum A(id, is) (0-based id in [0, mdc), is in [0, msc)).
template <class T, class LayoutPolicy>
struct BinView {
  T* p;
  int32_t mdc, msc;
  SWG_FN T& operator()(int32_t id, int32_t is) const { return p[LayoutPolicy::off(id, is, mdc, msc)]; }
};

// --- Compile-time floating-point profiles (ADR-0004 §3, ADR-0006 §4 K8) ----------------------------
// Each release DSO (libswg_host.so vs libswg_host_prod.so) compiles every profile-sensitive host and
// device object with its own compiler flags AND its own distinct profile type so symbols never collide.
struct StrictProfile {
  static constexpr bool is_strict = true;
  static constexpr bool is_prod = false;
  static constexpr const char* name() { return "strict"; }
  // Strict: never contracts multiply-add (enforced by --fmad=false / -ffp-contract=off)
  SWG_FN static real madd(real a, real b, real c) { return a * b + c; }
};

struct ProdProfile {
  static constexpr bool is_strict = false;
  static constexpr bool is_prod = true;
  static constexpr const char* name() { return "prod"; }
  // Prod: targeted FMA allowed (--fmad=true / -ffp-contract=fast; NEVER -use_fast_math)
  SWG_FN static real madd(real a, real b, real c) {
#if defined(__CUDA_ARCH__)
    return fmaf(a, b, c);
#else
    return a * b + c;
#endif
  }
};

#if defined(SWG_FP_PROFILE_PROD) && SWG_FP_PROFILE_PROD
using ActiveFpProfile = ProdProfile;
#else
using ActiveFpProfile = StrictProfile;
#endif

// --- Compile-time group policy (ADR-0005 §2.1, ADR-0006 §3) ----------------------------------------
// G=1 zero-overhead direct view specialization: group_of() is a compile-time constant 0, so the
// compiler eliminates every dependent group-indirection load (verified by compile-time proof + SASS).
struct SharedGroup {
  static constexpr bool is_shared = true;
  static constexpr int32_t kFixedGroup = 0;
  static constexpr const char* name() { return "G=1"; }
  SWG_FN static int32_t group_of(int32_t /*resident_slot*/, const int32_t* /*case_group*/) { return 0; }
};

// Deferred runtime G>1 interface shape (runtime wiring owned by m2-inverse; not instantiated for
// transport execution in m1a-tmpl).
struct IndexedGroup {
  static constexpr bool is_shared = false;
  static constexpr const char* name() { return "G>1"; }
  SWG_FN static int32_t group_of(int32_t resident_slot, const int32_t* case_group) {
    return case_group ? case_group[resident_slot] : 0;
  }
};

// --- Compile-time phase spill policy (ADR-0006 §1) -------------------------------------------------
// NoSpill       : production/release DSOs (zero spill code, zero branches, zero register overhead).
// SpillReadOnly : shipped swg-replay / swg-replay-prod (read-only phase snapshot capture; ZERO
//                 corruption/mutant fields or branches compiled into host or device code!).
// SpillPhase    : validation targets ONLY (SWG_VALIDATION_MUTANTS=1: snapshot + fault injection).
struct NoSpill {
  static constexpr bool enabled = false;
  static constexpr bool allow_corrupt = false;
  static constexpr const char* name() { return "nospill"; }
};

struct SpillReadOnly {
  static constexpr bool enabled = true;
  static constexpr bool allow_corrupt = false;
  static constexpr const char* name() { return "spill_readonly"; }
};

#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
struct SpillPhase {
  static constexpr bool enabled = true;
  static constexpr bool allow_corrupt = true;
  static constexpr const char* name() { return "spill_phase"; }
};
#endif

}  // namespace swg
