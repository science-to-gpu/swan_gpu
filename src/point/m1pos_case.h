// Host side of the unified M1-POS / M1-POS+ slice (lane m1b-m1pos-integrate, ADR-0006 §§1, 3).
// Loads all M1b inputs, enforces fail-closed admission, builds epoch-bound host tables (compiled with
// -ffp-contract=off in BOTH strict and prod profiles), supports per-case forcing tables for B=8 P2,
// and implements all 5 PRECOR iter-1 overrides & iter-2 restores.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "point/m1pos_model.h"
#include "point/tcase.h"

namespace swg {

struct M1PosInput {
  TInput t;
  std::vector<float> pbot;    // PBOT(>=3; SWAN exports SIZE(PBOT) = MBOT; IBOT 2/3 need >= 5: PBOT(2) cfw, PBOT(4) Mf, PBOT(5) kn)
  std::vector<float> psurf;   // PSURF(>=2)
  std::vector<float> pwind;   // PWIND(40)
  std::vector<float> pwcap;   // PWCAP(15)
  std::vector<float> pquad;   // PQUAD(>=5)
  std::vector<float> ptriad;  // PTRIAD(>=10)
  int32_t ifrsrf = -1;
  int32_t idisrf = -1;
  int32_t varfr = -1;
  int32_t idrag = 0;
  int32_t iwccur = 0;
  int32_t varwi = 0;
  int32_t jwx2 = 0, jwy2 = 0, jaice2 = 0;
  int32_t jtgt[kM1NumTargets] = {};
  float u10 = 0.f, wdic = 0.f, alpc = 0.f, frinth = 0.f, rearth = 0.f;
  // Newly exported host scalars (swghost.f90 PUT_CASE; absent in legacy capsules unless supplied)
  bool have_yoffs = false;
  float yoffs = 0.f;
  bool have_xoffs = false;
  float xoffs = 0.f;
  bool have_cdcap = false;
  float cdcap = 0.f;
  bool have_tcoll = false;
  int32_t tcoll = 0;
  bool have_msc4d = false;
  int32_t msc4d = 0;
  bool have_icewind = false;
  float icewind = 0.f;
  // lane m1b-promote-debt (swghost.f90 PUT_CASE next to DNORTH; absent in older capsules)
  bool have_bnaut = false;   // SET NAUTICAL convention: 0 Cartesian, 1 Nautical (validated in {0, 1})
  int32_t bnaut = 0;
  bool have_nbspec = false;  // number of boundary spectra (SWCOMM2 NBSPEC); M1-POS refuses an unexported NBSPEC
  int32_t nbspec = 0;
  // lane m3-varcf-b1 (swghost.f90 PUT_CASE JFRC2/JFRC3; absent in older capsules): COMPDA column of the variable
  // friction coefficient FRCOEF (VARFR, swanpre1.ftn:4351-4357, swanmain.ftn:5214-5219); 1 (= unused) otherwise
  bool have_jfrc2 = false;
  int32_t jfrc2 = 1;
  bool have_jfrc3 = false;
  int32_t jfrc3 = 1;
};

struct M1PosBuildOptions {
  TBuildOptions tb;
  int32_t mutant = kM1MutNone;
  bool q3_canary = false;
};

// Forcing-epoch frozen tables (can be shared G_f=1 or per-case G_f=B for heterogeneous P2 batches).
struct M1PosForcing {
  std::vector<M1PosWPoint> wpt;  // [npoint]
  std::vector<real> dirdis;      // [npoint * mdc]
  std::vector<real> fz_halfp;    // [npoint * msc]
  std::vector<real> fz_f2pow;    // [npoint * msc]
  std::vector<real> fz_fac2;     // [npoint * msc]
  bool frozen_p_ok = false;
};

struct M1PosTables {
  TTables t;
  std::vector<real> sigpow6;     // [6 * msc]
  std::vector<real> dep2;        // [npoint]
  std::vector<SbotEntry> sbot;   // [npoint * msc] (empty if ibot == 0); IBOT 2/3: facb = (SPCSIG/SINH(KD))**2
  std::vector<real> frcoef;      // [npoint] COMPDA(:,JFRC2) (IBOT 2/3 with VARFR; empty otherwise)
  std::vector<real> coslat;      // [npoint] (empty if kspher == 0)
  std::vector<real> tanlat;      // [npoint] (empty if kspher == 0)
  std::vector<real> af11;        // [snl2.mscmax] (empty if iquad == 0)
  std::vector<real> qtl1;        // DCTA [2 * msc4d] (empty if itriad != 5)
  std::vector<int16_t> pair_is1; // DCTA [msc4d] 0-based IS1
  std::vector<int16_t> pair_is2; // DCTA [msc4d] 0-based IS2
  std::vector<real> lta_qtl2;    // LTA [npoint * 2 * msc] (empty if itriad != 1)
  M1PosForcing forcing;          // default case-0 / shared forcing epoch
  M1PosParams base{};
  M1PosPrecorState precor_saved{};
  bool precor = false;           // IWIND >= 3 && NSTATC == 0 && ICOND != 4
  M1PosMode mode = kM1ModeFast;
  int32_t nextra = 0;            // distinct extra device columns beyond kNumCols
  int32_t extra_j[kM1MaxExtraCols] = {};
  uint32_t extra_zero = 0;       // bit i -> extra_j[i] in zero_cols
  int32_t ws_reals = 0;
  int64_t sbot_on = 0;
  int64_t sph_checked = 0;
  int64_t dspher_points = 0;
  int64_t snl2_sector_tasks = 0;
};

bool load_m1pos_input(const EntrySource& src, M1PosInput* out, std::string* err);
// What the M1-POS implementation computes (option domains, host exports, column aliasing). Kernel-level unit
// tests of synthetic decks use this; it is NOT an admission predicate.
bool m1pos_supported(const M1PosInput& in, std::string* why);
// Admission of a solve (hosted session, swg-serve, lockstep/bench tools): m1pos_supported AND every arm has an
// oracle fixture (review m1b-m1pos-2026-12-07 §3.4: unfixtured arms are refused with a specific reason).
bool m1pos_admissible(const M1PosInput& in, std::string* why);
bool build_m1pos_forcing(const M1PosInput& in, const TTables& t, const float* wx_col, const float* wy_col, float u10, float wdic,
                         bool varwi, M1PosForcing* out, std::string* err);
bool build_m1pos_tables(const M1PosInput& in, const M1PosBuildOptions& opt, M1PosTables* out, std::string* err);

// Applies all 5 PRECOR iter-1 overrides (iter == 1) or restores user values from precor_saved (iter >= 2).
// If mutant == kM1MutPrecorDrop, iter-1 overrides are intentionally skipped (gate mutant).
M1PosParams m1pos_iter_params(const M1PosTables& tab, int32_t iter, int32_t canary, bool frozen_p, int32_t adddis_path = kM1AdddisPathAuto);

// Host reference of DCTA QTRI2 for one wet/dry point (used in V0 bitwise proof against on-the-fly dcta_regen_qtl2).
void m1pos_dcta_qtl2_ref_point(const M1PosTables& tab, int32_t msc, const float* spcsig, float grav, float dep, float depmin,
                               real* out_qtl2);

// Uncovered-event summary; empty string when clean.
std::string m1pos_uncovered_events(const unsigned long long cnt[kM1NumCounters]);

// Exact COMPDA column target names in kM1Tgt* order.
const char* const* m1pos_target_names();

// Integer scalar names that define COMPDA/grid state mapping for swg_sync(SWG_TO_HOST).
const std::vector<const char*>& m1pos_state_map_names();

// Stored DCTA QTL2 [k][2*msc4d] soft cap of the M1-POS executors (m1pos_exec_cpu.cpp / m1pos_exec_cuda.cu kSoftCapBytes):
// a deck whose stored QTL2 is larger always runs the on-the-fly QTL2 (10^6-pt DCTA: 3.97 GB -> OTF, R1 <= 7.2 GB).
constexpr uint64_t kM1Qtl2StoredSoftCapBytes = 256ull * 1024ull * 1024ull;

// Memory budget of one M1-POS executor arena (an upper bound of the arena the cpu and cuda executors plan; review
// m6-fullphys-speed B8, lane m2-post29-debt). Every region of m1pos_exec_{cpu,cuda} is counted with its 256-byte arena
// alignment: AC2, columns, case states, convergence history [B][kConvNumArrays][k] + summary [B] + mask [k] (INSAC /
// SWSTPC on the device), convergence record, depth tables, CLOC + CGO/CLOC (SMEM-tile SPROSD tables), spectral tables,
// SBOT (+ the IBOT 2/3 VARFR FRCOEF plane [k], counted with SBOT), COSLAT/TANLAT, forcing epochs, AF11, DCTA QTL1 +
// pairs, LTA QTL2, the 4 sweep views, the 4 task geometry/state tables, the worker slots, the cuda queue executor's
// schedule (executor_cuda.cuh plan_and_reserve: queue slots + dependency counters 2 x 4 B per task instance = 8*B*np,
// and per sweep the indegree, root and successor tables, <= 4 x (4 + 4 + 12) B per task = 80*np; lane m3-varcf-b1,
// closes review #30 Class-B #2 D-30-B2: above B*np ~ 8.4M these outgrew the 64 MiB slack), plus the stored DCTA QTL2
// allowance when it is <= kM1Qtl2StoredSoftCapBytes (so hosted, serve and batch arenas may keep QTL2 stored exactly
// like the bench/lockstep tools) and a 64 MiB schedule slack.
// Non-decreasing in ncase and nforcing (FullPhysEngine::max_cases relies on it) and in npoint except where the stored
// QTL2 crosses the soft cap (above it the executors run OTF and the allowance is dropped).
uint64_t m1pos_budget_bytes(int32_t ncase, int32_t nforcing, int32_t npoint, int32_t mdc, int32_t msc, int32_t ncols_dev,
                            int32_t ws_reals, int32_t max_width, bool has_sbot, bool has_sph, bool has_wind, bool has_wcap,
                            int32_t itriad, int32_t msc4d, int32_t af11_len);

}  // namespace swg
