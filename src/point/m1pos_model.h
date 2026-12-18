// Unified M1-POS / M1-POS+ point data model (lane m1b-m1pos-integrate, ADR-0006 §§1, 3).
// Composes ALL three merged M1b physics families into one single-source PointFn:
//   - Coastal: SBOT (IBOT=1), FRABRE/SSURF (ISURF=1), EMAX rescale, PHILIM, SWSTPC
//   - Wind / Whitecapping / Spherical: WINDP1 (VARWI=T/F, IDRAG=1/2), PRECOR (all 5 overrides),
//     WNDPAR (IWIND=2), SWIND5 (IWIND=5), SWCAP (IWCAP=7, frozen-P), COSLAT, DSPHER, WINDP3
//   - Nonlinear / Triads: single consolidated SWSNL2 (IQUAD=2, compact UE/SA1/SA2 + REDC0/1(:,:,1)),
//     SWLTA (ITRIAD=1) & SWDCTA (ITRIAD=5, on-the-fly wet-point QTL2, R1 <= 7.2 GB) + REDC0/1(:,:,2)
//   - Unified non-contracted ADDDIS (strict + prod bitwise parity between prepared and serial fold)
//   - First-class per-case forcing stride (0 for shared, npoint for distinct-forcing B=8 P2)
//   - Compile-time mutant isolation (template<bool kMutants>, 0 mutant code in release DSOs)
#pragma once
#include <cstddef>
#include <cstdint>

#include "core/fn.h"
#include "core/handles.h"
#include "core/policy.h"
#include "phys/sbot.h"
#include "phys/snl2.h"
#include "phys/triad.h"
#include "point/tmodel.h"

namespace swg {

using phys::SbotEntry;

// Compile-time physics modes of M1PosPointFn (zero code duplication, if constexpr specialization):
//   kM1ModeFast     : full M1b physics without ADDDIS (haringvliet01, canairy_parent, canairy_nest,
//                     m1b_sbot, m1b_wcap_calm, m1b_spherical, m1b_nl_triad*) — minimal regs & slots
//   kM1ModeAdddis   : full M1b physics + unified non-contracted ADDDIS (m1b_surf, m1b_wind_cap,
//                     m1b_roi_surfspot_*) — all 8 live source/transport terms
//   kM1ModeWcapProd : wind + wcap + spherical + ADDDIS without SSURF/FRABRE/NL — literally 0 FP64
//                     instructions in the prod cubin (machine-verifiable prod WCAP SASS proof)
enum M1PosMode : int32_t {
  kM1ModeFast = 0,
  kM1ModeAdddis = 1,
  kM1ModeWcapProd = 2,
};

// ADDDIS COMPDA targets in exact SWAN statement order (swancom5.ftn:5117-5147), plus JUSTAR and JLEAK.
enum : int32_t {
  kM1TgtUSTAR = 0,
  kM1TgtLEAK,
  kM1TgtDSXW,  // ADISSIP(1) whitecapping
  kM1TgtDSXS,  // ADISSIP(2) surf breaking
  kM1TgtDSXB,  // ADISSIP(3) bottom friction
  kM1TgtDSXL,  // ADISSIP(4) swell
  kM1TgtDSXV,  // ADISSIP(5) vegetation
  kM1TgtDSXT,  // ADISSIP(6) turbulence
  kM1TgtDSXM,  // ADISSIP(7) mud
  kM1TgtDSXI,  // ADISSIP(8) ice
  kM1TgtDISS,  // SUM(ADISSIP)
  kM1TgtGSXW,  // AGENERT(1) wind
  kM1TgtGENR,  // SUM(AGENERT)
  kM1TgtRSXQ,  // AREDIST(1) quadruplets
  kM1TgtRSXT,  // AREDIST(2) triads
  kM1TgtRSXB,  // AREDIST(3) Bragg
  kM1TgtRSXC,  // AREDIST(4) QC
  kM1TgtREDS,  // SUM(AREDIST)
  kM1TgtTSXG,  // ATRANSP(1) xy
  kM1TgtTSXT,  // ATRANSP(2) theta
  kM1TgtTSXS,  // ATRANSP(3) sigma
  kM1TgtTRAN,  // SUM(ATRANSP)
  kM1TgtRADS,  // ARADSTR
  kM1NumTargets
};

constexpr int32_t kM1MaxExtraCols = kM1NumTargets;
constexpr int32_t kM1MaxCols = kNumCols + kM1MaxExtraCols;  // 6 base + up to 23 distinct targets

// M1-POS extended counters (per case, stored in M1PosCaseState::counters[kTNumCounters..]).
enum : int32_t {
  kM1CntEmaxRescale = kTNumCounters,  // SINTGRL ETOT > EMAX rescale
  kM1CntEmaxClamp,                    // SINTGRL MAX(0., fac*AC2) changed a value (uncovered)
  kM1CntQbZero,                       // FRABRE B <= 0.2
  kM1CntQbPartial,                    // FRABRE 0.2 < B < 1
  kM1CntQbOne,                        // FRABRE B >= 1
  kM1CntSurfNone,                     // SSURF BB <= 0 or BB == QB
  kM1CntSurfBbLt1,                    // SSURF BB < 1
  kM1CntSurfBbGe1,                    // SSURF BB >= 1
  kM1CntWindTasks,                    // IWIND >= 1 active tasks
  kM1CntWndpar,                       // PRECOR iter-1 WNDPAR tasks
  kM1CntWcapActive,                   // SWCAP IWCAP=7 active
  kM1CntWcapSkipped,                  // SWCAP IWCAP=7 guard returned early
  kM1CntDspher,                       // DSPHER spherical CAD correction applied
  kM1CntQ2Zero,                       // Q2 zero-energy task (undefined moments poisoned under Q2 canary)
  kM1CntTriadActive,                  // SWLTA/SWDCTA Ursell >= PTRIAD(5) active
  kM1CntTriadSkipped,                 // SWLTA/SWDCTA Ursell < PTRIAD(5) skipped
  kM1CntDctaOtfRegen,                 // SWDCTA on-the-fly wet-point QTL2 regeneration executed
  kM1CntSnl2Tasks,                    // SWSNL2 executed (URSELL < PTRIAD(3))
  kM1CntSnl2Skipped,                  // SWSNL2 skipped (URSELL >= PTRIAD(3))
  kM1CntSnl2Floor,                    // SWSNL2 MAX(1e-18, AC2*SIGPI) hit floor
  kM1CntAdddis,                       // ADDDIS executed
  kM1CntAdddisSerial,                 // ADDDIS fell back to (or was forced into) serial reference fold
  kM1CntLimitUp,                      // PHILIM upper clamp
  kM1CntLimitDown,                    // PHILIM lower clamp
  kM1CntWindp3Clamp,                  // WINDP3 clamp (PRECOR iter 1)
  kM1CntNonFinite,                    // non-finite value detected in SOURCE or ADDDIS (uncovered, fail closed)
  kM1CntNlUncovered,                  // RANGE4 / PERCIR / MOD bound violation (uncovered, fail closed)
  kM1CntEmaxNegZero,                  // SINTGRL MAX(0., fac*AC2) normalised -0.0f -> +0.0f (AGENTS §3 guard count; strict & prod)
  // lane m3-varcf-b1: SBOT IBOT = 2 (Collins) / IBOT = 3 (Madsen) per-point CFBOT (swancom2.ftn:334-386) branch census
  kM1CntSbotCf,                       // IBOT 2/3 CFBOT evaluated (wet task, SINTGRL lead)
  kM1CntSbotNewton,                   // Madsen ABRBOT/AKN > 1.57: Newton-Raphson FW
  kM1CntSbotFw03,                     // Madsen ABRBOT/AKN <= 1.57: FW = 0.3
  kM1CntSbotAknDefault,               // Madsen AKN == 0 -> 0.001
  kM1CntSbotNoConv,                   // Madsen Newton 50 steps without |CDUM-ADUM| < 1e-4 (oracle WRITEs, keeps ADUM)
  kM1CntSbotDevUncovered,             // IBOT 2/3 reached a device kernel (b2 not landed: uncovered, fail closed)
  // lane m3-nstat-fullphys (SP-B): NSTATC=1 full physics, DYNDEP=1 + ITFRE=1 (SWSIP), PROPSC=3 (S&L)
  kM1CntNstatTime,                    // NSTATC=1 nonstationary RDTIM term applied (BSBT or SANDL)
  kM1CntDyndepCas,                    // DYNDEP=1 + ITFRE=1 STRSSI + SWSIP executed
  kM1CntSwsipIter,                    // SWSIP penta-diagonal iterations performed
  kM1CntSwsipNoConv,                  // SWSIP ICONV == 0 (AC2 restored from AC2OLD, INOCNV += 1)
  kM1CntSandlTasks,                   // PROPSC=3 PROPSL==3 13-point SANDL tasks executed
  kM1CntSandlDowngrade,               // PROPSC=3 downgraded to PROPSL==1 BSBT tasks
  // lane v24-m1pos-komen: GEN3 KOMEN (IWIND=3 SWIND3 + IWCAP=1 Komen 1984)
  kM1CntSwind3,                       // IWIND=3 SWIND3 tasks executed
  kM1CntWcapKomen,                    // IWCAP=1 Komen 1984 whitecapping active
  kM1NumCounters
};

inline const char* m1pos_counter_name(int32_t id) {
  if (id >= 0 && id < kTNumCounters) return transport_counter_name(id);
  static const char* const kNames[kM1NumCounters - kTNumCounters] = {
      "emax_rescale",   "emax_clamp",    "qb_zero",      "qb_partial",    "qb_one",        "surf_none",
      "surf_bb_lt1",    "surf_bb_ge1",   "wind_tasks",   "wndpar",        "wcap_active",   "wcap_skipped",
      "dspher",         "q2_zero",       "triad_active", "triad_skipped", "dcta_otf_regen","snl2_tasks",
      "snl2_skipped",   "snl2_floor",    "adddis",       "adddis_serial", "limit_up",      "limit_down",
      "windp3_clamp",   "non_finite",    "nl_uncovered",  "emax_negzero",  "sbot_cf",       "sbot_newton",
      "sbot_fw03",      "sbot_akn_default", "sbot_noconv", "sbot_dev_uncovered",
      "nstat_time",     "dyndep_cas",    "swsip_iter",   "swsip_noconv",  "sandl_tasks",   "sandl_downgrade",
      "swind3",         "wcap_komen",
  };
  return (id >= kTNumCounters && id < kM1NumCounters) ? kNames[id - kTNumCounters] : "unknown";
}

// Fail-closed uncovered arms of M1-POS.
// Note: kTCntIntgrlUnderflow IS covered & witnessed bit-exact (m1b-wind-cap-sph m1b_wind_cap_uf, 0/48.7M diffs).
constexpr int32_t kM1Uncovered[] = {
    kTCntPredClamp, kTCntPivotGuard, kTCntStrsdLowOut, kTCntStrsdUpOut,
    kM1CntEmaxClamp, kM1CntNonFinite, kM1CntNlUncovered, kM1CntSbotDevUncovered,
};
constexpr int32_t kM1NumUncovered = 8;

// Q2/Q3 poison canaries (runtime diagnostic bitmask, NOT mutants — never change any valid output).
constexpr int32_t kM1CanaryNone = 0;
constexpr int32_t kM1CanaryQ2Moments = 1;  // poison non-reset M_WCAP moments to sNaN when ETOT <= 0
constexpr int32_t kM1CanaryQ3Cad = 2;      // materialise CAD with out-of-sector slots poisoned to sNaN
constexpr uint32_t kM1SnanBits = 0x7FA15C3Du;

// Validation-only gate mutants (compiled ONLY when kMutants == true; completely absent in release DSOs!).
enum : int32_t {
  kM1MutNone = 0,
  kM1MutSbotCoef = 1,       // SBOT FACB *= (1 + 2^-20)
  kM1MutSurfDis = 2,        // SSURF temp2 *= (1 + 2^-20) (DOUBLE)
  kM1MutQbBranch = 3,       // FRABRE partial QB forced to 0
  kM1MutWcapGuard = 4,      // SWCAP drops ETOT <= 0 guard (poisoned Q2 sNaN escapes!)
  kM1MutCoslatOmit = 5,     // Spherical FXY2 omits COSLAT ratio
  kM1MutDspherSkip = 6,     // Spherical skips DSPHER CAD correction
  kM1MutPrecorDrop = 7,     // PRECOR iter-1 overrides dropped
  kM1MutSnl2Sign = 8,       // DIA lambda direction sign flipped
  kM1MutDctaSwap = 9,       // DCTA QTRI2 plane 0/1 weights swapped
  kM1MutLtaUrsell = 10,     // LTA Ursell >= PTRIAD(5) branch inverted
  kM1MutNoLimiter = 11,     // PHILIM action limiter skipped
  kM1MutBsbtCoef = 12,      // ACTION FXY1 *= (1 + 2^-22)
  kM1MutNstatRdtim = 13,    // NSTATC=1 drops RDTIM time-derivative term
  kM1MutDyndepCas = 14,     // DYNDEP=1 zeroes CAS frequency-shift velocity
  kM1MutSandlCoef = 15,     // PROPSC=3 SANDL FXY1 *= (1 + 2^-20)
  // Stage-21 v4 (G=B heterogeneous & SMEM-DISSURF) deletion-sensitive validation mutants (C2):
  kM1MutDepthPtStrideZero = 16,    // zeroes depth_pt_stride in M1PosViews
  kM1MutDepthTaskStrideZero = 17,  // zeroes depth_task_stride in M1PosViews
  kM1MutConvMaskStrideZero = 18,   // zeroes conv_mask mask_stride in INSAC/SWSTPC
  kM1MutDsxsPostSolveAold = 19,    // uses post-RESCALE act1 instead of aold in c_dis2 d0s
  kM1MutDsxsIdOuterOrder = 20,     // folds c_dis2 in (id outer, is inner) instead of SWAN (is outer, id inner)
  kM1MutJdissDropDis13 = 21,       // drops dis1 (WCAP) and dis3 (SBOT) from JDISS = SUM(ADISSIP)
  // lane v24-m1pos-komen: GEN3 KOMEN (IWIND=3 SWIND3 + IWCAP=1 Komen 1984) validation-only mutants
  kM1MutSwind3 = 22,               // SWIND3 factor 28.0 *= 1.0001 (0x3f800347, absent in release)
  kM1MutSwcapKomen = 23,           // SWCAP IWCAP=1 s_term *= 1.0001 (0x3f800347, absent in release)
};

// Extra 13-point stencil indices for PROPSC=3 S&L (SWAN 41.51 swancom1.ftn:3063-3142 SWOMPU).
// TTaskGeom holds KCGRD(1..7); this side-table holds KCGRD(8..13) and the PROPSL==3 active bit (0 B when PROPSC != 3).
struct M1PosSlTask {
  int32_t k[6] = {1, 1, 1, 1, 1, 1};  // 1-based KCGRD(8..13) = {IND8, IND9, IND10, IND11, IND12, IND13}
  int32_t active = 0;                 // 1 if PROPSL == 3 on an active wet point; 0 if downgraded to BSBT or inactive
  int32_t pad = 0;
};

// Non-mutant execution path selector for ADDDIS equivalence proof (strict + prod):
// Forces the full SWAN-ordered serial ADDDIS fold instead of the prepared fast path (not a mutant:
// both paths MUST produce bitwise-identical COMPDA in BOTH strict AND prod!).
constexpr int32_t kM1AdddisPathAuto = 0;
constexpr int32_t kM1AdddisPathForceSerial = 1;

// Per-point forcing-epoch frozen wind data (host WINDP1 + WNDPAR frozen constants).
struct M1PosWPoint {
  real ufric[2];   // [0] = PRECOR iter-1 (IWIND=2), [1] = user IWIND (>= 3)
  real fpm[2];
  real wind10[2];
  real thetaw, ctw, stw;
  int32_t idwmin, idwmax;
  real sigpkd, alpmd;
  real dep2;
};

// All FIVE PRECOR-overridden settings (swancom1.ftn:1619-1643), stored per case for save/restore & capsule attestation.
struct M1PosPrecorState {
  int32_t iwind = 0;
  int32_t iwcap = 0;
  int32_t iquad = 0;
  real pn20 = real(1000);  // PNUMS(20): PHILIM max change per bin
  real pn30 = real(0);     // PNUMS(30): SOLPRE under-relaxation ALFA
};

// Per-task scalar scratch indices inside ws.scal[].
enum : int32_t {
  kMS_Etot = 0,
  kMS_Resc,
  kMS_Fac,
  kMS_Hm,
  kMS_Qb,
  kMS_Hs,
  kMS_Ubot,
  kMS_Cfbot,        // SBOT CFBOT of IBOT 2/3 (lead -> SOURCE bins); the slot held a never-read TMBOT copy before m3-varcf-b1
  kMS_Actot,
  kMS_Edrktot,
  kMS_Ektot,
  kMS_Etot1,
  kMS_Etot2,
  kMS_Etot4,
  kMS_KmWam,
  kMS_Km01,
  kMS_SigmWam,
  kMS_Sigm10,
  kMS_Sigm01,
  kMS_Ursell,
  kMS_Biphas,
  kMS_Alpm,
  kMS_SurfTemp1Lo,  // double temp1 (2 reals)
  kMS_SurfTemp1Hi,
  kMS_SurfTemp2Lo,  // double temp2 (2 reals)
  kMS_SurfTemp2Hi,
  kMS_AdddisSerial,
  kMS_Chain0,       // 9 parallel ADDDIS chains (dis1, dis2, dis3, gen1, red1, red2, tr1, tr2, arad)
  kMS_Chain1,
  kMS_Chain2,
  kMS_Chain3,
  kMS_Chain4,
  kMS_Chain5,
  kMS_Chain6,
  kMS_Chain7,
  kMS_Chain8,
  kMS_Count
};

// Compact workspace offsets (in reals from slot_base) computed once at create.
struct M1PosWsOff {
  // Base PointWorkspace [0 .. 4*nb + 4*msc + mdc): ra, da, la, ua, ca, cx, cy, fs, mask
  int32_t fs2 = 0;       // [msc] post-EMAX-rescale direction fold
  int32_t wcap = 0;      // [msc] SWCAP WCAP(IS)
  int32_t alim1d = 0;    // [msc] WNDPAR ALIM1D(IS)
  int32_t cttmp = 0;     // [mdc] DSPHER CTTMP(ID)
  int32_t scal = 0;      // [kMS_Count]
  int32_t groww = 0;     // [nb] WNDPAR GROWW (0/1) — only when iwind_base > 0
  int32_t aold = 0;      // [nb] SOLPRE AC2OLD — only when limiter can be active
  int32_t cad = 0;       // [nb] Q3 sNaN canary materialised CAD — only when q3_canary enabled
  // Nonlinear scratch (only when triads or DIA can be active):
  //   tri_buf: LTA SA+SA3 (2*mdc*lta_rows) OR DCTA SAN+SAP (2*nb); 0 if itriad==0
  //   nl_tmp : max(compact DIA UE+SA1+SA2, DCTA otf kp+qtl2, LTA ed_tmp) — reused sequentially!
  int32_t tri_buf = 0;
  int32_t nl_tmp = 0;
  // ADDDIS bin arrays — ONLY allocated when ladds == 1 (0 bytes on Haringvliet & Canairy!)
  int32_t d0s = 0, d1s = 0, d1b = 0;     // surf DISC0/1, sbot DISC1
  int32_t g0 = 0, g1 = 0;                // wind GENC0/1
  int32_t r0q = 0, r1q = 0;              // DIA REDC0/1(:,:,1)
  int32_t r0t = 0, r1t = 0;              // triad REDC0/1(:,:,2)
  int32_t t01 = 0, t11 = 0, t02 = 0, t12 = 0;  // TRAC0/1(:,:,1..2)
  // DYNDEP=1 + ITFRE=1 (STRSSI + SWSIP) scratch — ONLY allocated when dyndep_itfre (0 bytes when DYNDEP == 0!)
  int32_t imat5l = -1, imat6u = -1;      // [nb] sigma-space lower/upper diagonals
  int32_t cmatda = -1, cmatla = -1, cmatua = -1, cmat5l = -1, cmat6u = -1, sip_res = -1;  // [nb] SWSIP ILU + residual
  int32_t loperi = -1, upperi = -1;      // [msc] SWSIP periodic theta boundary coeffs
  int32_t t03 = -1, t13 = -1;            // [nb] TRAC0/1(:,:,3) (only when ladds && dyndep_itfre)
  int32_t total = 0;
};

inline M1PosWsOff m1pos_ws_layout(int32_t mdc, int32_t msc, bool need_groww, bool need_aold, bool need_cad,
                                  int32_t itriad, const TriadConst& tc, bool has_snl2, const Snl2Const& qc, bool ladds,
                                  bool dyndep_itfre = false) {
  const int32_t nb = mdc * msc;
  M1PosWsOff o;
  int32_t cur = transport_workspace(mdc, msc);  // ra, da, la, ua, ca, cx, cy, fs, mask
  o.fs2 = cur;     cur += msc;
  o.wcap = cur;    cur += msc;
  o.alim1d = cur;  cur += msc;
  o.cttmp = cur;   cur += mdc;
  o.scal = cur;    cur += kMS_Count;
  if (need_groww) { o.groww = cur; cur += nb; } else { o.groww = -1; }
  if (need_aold)  { o.aold = cur;  cur += nb; } else { o.aold = -1; }
  if (need_cad)   { o.cad = cur;   cur += nb; } else { o.cad = -1; }

  int64_t tri_reals = 0;
  int64_t tmp_reals = 0;
  if (itriad == 1) {
    tri_reals = 2 * static_cast<int64_t>(mdc) * tc.lta_rows;
    if (msc > tmp_reals) tmp_reals = msc;
  } else if (itriad == 5) {
    tri_reals = dcta_scratch_reals(mdc, msc);
    const int64_t otf = dcta_otf_tmp_reals(msc, tc.msc4d);
    if (otf > tmp_reals) tmp_reals = otf;
  }
  if (has_snl2) {
    const int64_t dia = snl2_compact_scratch_reals(qc, mdc);
    if (dia > tmp_reals) tmp_reals = dia;
  }
  o.tri_buf = tri_reals > 0 ? cur : -1;
  cur += static_cast<int32_t>(tri_reals);
  o.nl_tmp = tmp_reals > 0 ? cur : -1;
  cur += static_cast<int32_t>(tmp_reals);

  if (ladds) {
    o.d0s = cur; cur += nb;
    o.d1s = cur; cur += nb;
    o.d1b = cur; cur += nb;
    o.g0  = cur; cur += nb;
    o.g1  = cur; cur += nb;
    o.r0q = cur; cur += nb;
    o.r1q = cur; cur += nb;
    o.r0t = cur; cur += nb;
    o.r1t = cur; cur += nb;
    o.t01 = cur; cur += nb;
    o.t11 = cur; cur += nb;
    o.t02 = cur; cur += nb;
    o.t12 = cur; cur += nb;
  } else {
    o.d0s = o.d1s = o.d1b = o.g0 = o.g1 = o.r0q = o.r1q = o.r0t = o.r1t = o.t01 = o.t11 = o.t02 = o.t12 = -1;
  }
  if (dyndep_itfre) {
    o.imat5l = cur; cur += nb;
    o.imat6u = cur; cur += nb;
    o.cmatda = cur; cur += nb;
    o.cmatla = cur; cur += nb;
    o.cmatua = cur; cur += nb;
    o.cmat5l = cur; cur += nb;
    o.cmat6u = cur; cur += nb;
    o.sip_res = cur; cur += nb;
    o.loperi = cur; cur += msc;
    o.upperi = cur; cur += msc;
    if (ladds) {
      o.t03 = cur; cur += nb;
      o.t13 = cur; cur += nb;
    } else {
      o.t03 = o.t13 = -1;
    }
  } else {
    o.imat5l = o.imat6u = o.cmatda = o.cmatla = o.cmatua = o.cmat5l = o.cmat6u = o.sip_res = o.loperi = o.upperi = o.t03 = o.t13 = -1;
  }
  o.total = cur;
  return o;
}

// Per-case physics parameters (updated per iteration on PRECOR iter 1 -> iter 2).
struct M1PosParams {
  int32_t mxc = 0, myc = 0;
  int32_t ibot = 0, isurf = 0;
  int32_t iwind = 0, iwcap = 0, iquad = 0, itriad = 0;
  int32_t wvar = 0;          // 0 = PRECOR iter-1 (IWIND=2), 1 = user IWIND (>= 3)
  int32_t dirdis_pow = 0;    // 1 on PRECOR iter 1 (IGEN=3): use frozen DIRDIS table
  int32_t frozen_p = 0;      // 1 = use frozen Westhuysen P tables when IWCAP == 7
  int32_t kspher = 0;        // KSPHER > 0
  int32_t dspher = 0;        // KSPHER > 0 && IREFR != 0
  int32_t limiter = 0;       // PNUMS(20) < 100 && MSC > 3 (0 during PRECOR iter 1!)
  int32_t ladds = 0;         // LADDS
  int32_t dsxs_fast = 0;     // 1 when LADDS=1 has ONLY JDSXS (DISSURF) active -> runs SMEM kM1ModeFast!
  int32_t adddis_path = 0;   // kM1AdddisPathAuto | kM1AdddisPathForceSerial
  int32_t canary = 0;        // kM1CanaryQ2Moments | kM1CanaryQ3Cad
  int32_t mutant = 0;        // kM1Mut* (ignored unless kMutants == true)
  int32_t fulcir = 1;
  int32_t icur = 0;
  int32_t varfr = 0;         // VARFR (IBOT 2/3: FRCOEF = COMPDA(:,JFRC2) through M1PosViews::frcoef)
  int32_t itermx = 1;        // ITERMX (STRSXY/SANDL ACOLD = AC2 when ITERMX == 1 else AC1)
  int32_t propsc = 1;        // PROPSC (1=BSBT, 2=SORDUP, 3=S&L)
  int32_t dyndep_itfre = 0;  // 1 when (DYNDEP || ICUR) && ITFRE != 0 && INT(PNUMS(8)) == 1 (STRSSI + SWSIP)
  int32_t sip_maxit = 20;    // NINT(PNUMS(14)) SWSIP max iterations
  int32_t ncols_dev = kNumCols;
  int32_t tgt[kM1NumTargets] = {};  // device column index (0..ncols_dev-1) or -1 if unused
  // Physical constants & parameter arrays
  real grav = 0, pi = 0, pi2 = 0, ddir = 0, frintf = 0, frinth = 0, rearth = 0;
  real psurf1 = 0, psurf2 = 0, kteta = real(1);
  real pn7 = real(0.5);      // PNUMS(7) CSS frequency-shift blending
  real sip_reps = real(1.e-4);  // PNUMS(12) SWSIP relative residual tolerance
  real wavage = real(0);     // WAVAGE anti-GSE wave age (PROPSC=3; default 0)
  real pn20 = real(1000), pn28 = real(0), pn30 = real(0);
  real pwind1 = 0, pwind2 = 0, pwind3 = 0, pwind4 = 0, pwind5 = 0, pwind6abs = 0, pwind9 = 0, pwind10 = 0, pwind11 = 0;
  real pwcap1 = 0, pwcap2 = 0, pwcap9 = 0, pwcap10 = 0, pwcap11 = 0, brkd = 0;
  real pbot4 = 0;            // PBOT(4) Madsen Mf (IBOT = 3)
  real frc_const = 0;        // VARFR = .FALSE.: PBOT(2) Collins cfw (IBOT = 2) / PBOT(5) Madsen kn (IBOT = 3)
  real pwtail4 = 0, pwtail5 = 0, pwtail6 = 0, pwtail7 = 0, pwtail8 = 0;
  Snl2Const snl2;
  TriadConst triad;
  M1PosWsOff ws;
};

// Cache-line isolated per-case state in device arena (ADR-0006 §3).
struct alignas(128) M1PosCaseState {
  int32_t logical_id = 0;
  int32_t resident_slot = 0;
  int32_t group_id = 0;
  int32_t step = 0;
  int32_t iter = 0;           // 1-based current iteration
  int32_t predictor = 0;      // SPREDT active on this iteration
  int32_t precor_active = 0;  // 1 during PRECOR iter-1 overrides, 0 after restore
  int32_t icond = 0;
  int32_t status = kCaseActive;
  real modgam = real(0);
  TParams params{};
  M1PosParams mp{};
  alignas(128) unsigned long long first_diag_packed = kNoDiagPacked;
  unsigned long long counters[kM1NumCounters] = {};
};
static_assert(offsetof(M1PosCaseState, first_diag_packed) >= 128,
              "M1PosCaseState counters must sit on a separate 128B cache line from read-only params");

// Pointer-backed views passed by value into Executor kernels (ADR-0006 §1).
struct M1PosViews {
  real* ac2 = nullptr;                 // [capacity][npoint][nbins]
  const real* ac1 = nullptr;           // nonstationary only (null for stationary)
  real* cols = nullptr;                // [capacity][ncols_dev][npoint]
  M1PosCaseState* cases = nullptr;     // [capacity]
  // Depth-epoch tables (per-case when depth_pt_stride == npoint / depth_task_stride == ntasks, shared when 0)
  int64_t depth_pt_stride = 0;
  int64_t depth_task_stride = 0;
  // Shared or per-slot depth/grid-epoch tables
  const real* dep2 = nullptr;          // [G_d][npoint]
  const real* kwave = nullptr;         // [G_d][npoint][msc]
  const real* cgo = nullptr;           // [G_d][npoint][msc]
  const real* sinh2 = nullptr;         // [G_d][npoint][msc]
  const real* spcsig = nullptr;        // [msc]
  const real* sigpow6 = nullptr;       // [6][msc] SIGPOW(:,1..6)
  const real* ecos = nullptr;          // [mdc]
  const real* esin = nullptr;          // [mdc]
  const SbotEntry* sbot = nullptr;     // [G_d][npoint][msc] (null if ibot == 0); IBOT 2/3: facb = (SPCSIG/SINH(KD))**2
  const real* frcoef = nullptr;        // [G_d][npoint] COMPDA(:,JFRC2) (VARFR, IBOT 2/3)
  const real* coslat = nullptr;        // [npoint] (null if kspher == 0)
  const real* tanlat = nullptr;        // [npoint] (null if kspher == 0)
  // Forcing-epoch tables (per-case when forcing_pt_stride == npoint, shared when 0)
  int64_t forcing_pt_stride = 0;
  const M1PosWPoint* wpt = nullptr;    // [G_f][npoint]
  const real* dirdis = nullptr;        // [G_f][npoint][mdc]
  const real* fz_halfp = nullptr;      // [G_f][npoint][msc]
  const real* fz_f2pow = nullptr;      // [G_f][npoint][msc]
  const real* fz_fac2 = nullptr;       // [G_f][npoint][msc]
  // Nonlinear tables (NO QTRI2 stored for DCTA ITRIAD=5 — regenerated on-the-fly!)
  const real* af11 = nullptr;          // [snl2.mscmax] (null if iquad == 0)
  const real* qtl1 = nullptr;          // DCTA [2*msc4d] (null if itriad != 5)
  const int16_t* pair_is1 = nullptr;   // DCTA [msc4d] 0-based IS1
  const int16_t* pair_is2 = nullptr;   // DCTA [msc4d] 0-based IS2
  const real* lta_qtl2 = nullptr;      // LTA [npoint][2*msc] (null if itriad != 1)
  // Schedule
  const TTaskGeom* geom = nullptr;     // [ntasks]
  const TTaskState* tstate = nullptr;  // [ntasks]
  // Nonstationary DYNDEP / PROPSC=3 S&L optional tables (all nullptr / 0 bytes when unused)
  const real* cas = nullptr;           // [npoint][msc] SPROSD CAS(k,is) for DYNDEP=1 + ITFRE=1
  const real* cgo_dep1 = nullptr;      // [npoint][msc] SWAPAR(DEP1) group velocity for PROPSC=3 (aliases cgo when DEP1==DEP2)
  const M1PosSlTask* sl_task = nullptr;  // [ntasks] PROPSC=3 13-point stencil & PROPSL==3 flag
  // Worker slots
  real* slots = nullptr;
  int32_t npoint = 0, mdc = 0, msc = 0, nbins = 0;
  int32_t ntasks = 0, sweep = 0, ncols_dev = kNumCols;
  int32_t slot_stride = 0, slot_guard = 0, smem_reals = 0;
};

}  // namespace swg
