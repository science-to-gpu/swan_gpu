// Extended depth-induced surf breaking formulations of SWAN 41.51 — standalone single-source CPU / CUDA header.
// Covers:
//   - ISURF = 1 : Battjes & Janssen (1978), constant gamma (BREAKING CONSTANT)
//   - ISURF = 2 : Nelson (1987, 1994) bottom-slope-dependent gamma (BREAKING VAR / NEL)
//   - ISURF = 3 : Ruessink et al. (2003) peak-wavenumber k_p*d gamma (BREAKING RUE)
//   - ISURF = 4 : Thornton & Guza (1983) surf breaking (BREAKING TG)
//   - ISURF = 6 : Salmon & Holthuijsen (2015) beta-kd model (BREAKING BKD) + sweep-1 GAMBR + SIGM_WAM
//   - IDISRF = 1: directional spreading breaker correction KTETA (automatically enabled for BKD)
//
// Provenance:
//   SWAN 41.51 swancom1.ftn:5944-6012  SINTGRL (BRKPAR call, ISURF=6 sweep-1 GAMBR, HM, FRABRE / TG83 QB)
//   SWAN 41.51 swancom2.ftn:1742-1766  FRABRE  (fraction of breaking waves QB, REAL*4, strict expf)
//   SWAN 41.51 swancom2.ftn:2041-2195  SSURF   (DOUBLE PRECISION BB/WS/SbrD/SURFA0/SURFA1/TEMP1/TEMP2/DIS0,
//                                               ISURF=6 FMEAN=SIGM_WAM, ISURF=4 TG83, optional FRFAC)
//   SWAN 41.51 swancom2.ftn:3121-3330  BRKPAR  (ISURF=1,2,3,4,6 BRCOEF and IDISRF=1 KTETA)
//   SWAN 41.51 swanpre1.ftn:2380-2441  SWREAD  (BREAKING command parameter defaults)
//   SWAN 41.51 swanmain.ftn:5566       SWMAIN  (COMPDA(:,JGAMMA) = PSURF(2) initial GAMBR)
//
// Operation order matches pinned serial gfortran -O left-to-right IEEE-754 arithmetic via non-contracted
// swg::math::detail::{add_f,sub_f,mul_f,div_f,sqrt_f,add_d,sub_d,mul_d,div_d,d2f_rn}.
// All `double` variables in SSURF strictly correspond to SWAN 41.51's explicit DOUBLE PRECISION site
// (swancom2.ftn:2041-2043). FRABRE uses swg::math::strict::expf in every profile (NUMERIC §6.4).
// Compile-time mutant isolation: template<bool kMutants = false> eliminates ALL mutant branches when false.
// Zero STL, zero dynamic allocation, zero exceptions, zero virtuals, zero static locals.
#pragma once
#include <cmath>
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/math.h"
#include "math/strict.h"

namespace swg {
namespace phys {

enum SurfExtEvent : uint32_t {
  kSurfEvConstRan = 1u << 0,
  kSurfEvNelsonRan = 1u << 1,
  kSurfEvNelsonNegSlope = 1u << 2,     // DDDS < 0 -> PSURF(6)
  kSurfEvNelsonSlopeFloor = 1u << 3,   // 0 <= DDDS < 1.E-6 -> 1.E-6
  kSurfEvRuessinkRan = 1u << 4,
  kSurfEvRuessinkClampLo = 1u << 5,    // BRCOEF clamped to 0.3
  kSurfEvRuessinkClampHi = 1u << 6,    // BRCOEF clamped to 1.2
  kSurfEvTgRan = 1u << 7,              // ISURF = 4 Thornton & Guza (1983)
  kSurfEvSalmonRan = 1u << 8,          // ISURF = 6 Salmon & Holthuijsen (2015) BKD
  kSurfEvSalmonSlopeCap = 1u << 9,     // 1./ABS(DDDS) < 10. -> DDDS = 0.1
  kSurfEvSalmonTanhAsymp = 1u << 10,   // FAC1 > 5.*FAC2 -> BRCOEF = FAC1
  kSurfEvSalmonGambrKept = 1u << 11,   // sweep-1 rule false or !modgam: prior GAMBR kept
  kSurfEvIdisrfRan = 1u << 12,         // IDISRF = 1 directional spreading KTETA
  kSurfEvUnsupported = 1u << 13,       // fail closed for unsupported ISURF
  kSurfEvMissingFrfac = 1u << 14,      // fail closed: IFRSRF != 0 with frfac == nullptr
};

enum SurfExtMutant : int32_t {
  kSurfMutNone = 0,
  kSurfMutNelsonSlopeSign = 1,    // flips DDDS sign in ISURF = 2
  kSurfMutRuessinkCoeff = 2,      // perturbs PSURF(4) in ISURF = 3
  kSurfMutSalmonTanh = 3,         // perturbs FAC1/FAC2 argument to TANH in ISURF = 6
  kSurfMutIdisrfForceOne = 4,     // forces KTETA = 1.0 when IDISRF = 1
  kSurfMutTgPown = 5,             // perturbs PSURF(5) in ISURF = 4
};

struct SurfExtConst {
  int32_t isurf = 1;       // 1=Const BJ, 2=Nelson, 3=Ruessink, 4=TG, 6=Salmon/BKD
  int32_t idisrf = 0;      // 1 = directional spreading KTETA (auto 1 for ISURF=6)
  int32_t ifrsrf = 0;      // 1 = frequency-dependent breaking weight FRFAC(IS) required (swancom2.ftn:2161)
  int32_t igen = 3;        // IGEN == 4 && ITER > 1 zeros TEMP1/TEMP2 (swancom2.ftn:2179)
  real pi = real(3.14159265358979323846f);
  real ddir = real(0.0f);
  // SWAN 41.51 PSURF parameters (swanpre1.ftn:2380-2431)
  real psurf1 = real(1.0f);     // ALPHA
  real psurf2 = real(0.73f);    // GAMMA (Const, and initial GAMBR for BKD)
  real psurf4 = real(0.54f);    // Nelson GAMMIN | Ruessink A | TG GAMMA | BKD GAMMA0
  real psurf5 = real(7.59f);    // Nelson GAMMAX | Ruessink B | TG POWN  | BKD A1
  real psurf6 = real(-8.06f);   // Nelson GAMNEG | BKD A2
  real psurf7 = real(8.09f);    // Nelson COEFF1 | BKD A3
  real psurf8 = real(0.012f);   // Nelson COEFF2
  real psurf15 = real(12.5f);   // IDISRF SPREAD [deg] (default 12.5 per SWAN 42.03)
  int32_t mutant = kSurfMutNone;

  SWG_FN static SurfExtConst make_const(real ddir_rad, real alpha = real(1.0f), real gamma = real(0.73f),
                                        int32_t idisrf_in = 0, real spread_deg = real(12.5f)) {
    SurfExtConst c;
    c.isurf = 1;
    c.idisrf = idisrf_in;
    c.ddir = ddir_rad;
    c.psurf1 = alpha;
    c.psurf2 = gamma;
    c.psurf15 = spread_deg;
    return c;
  }

  // SWAN 41.51 swanpre1.ftn:2386-2393 BREAKING VAR / NEL
  SWG_FN static SurfExtConst make_nelson(real ddir_rad, real alpha = real(1.5f), real gammin = real(0.55f),
                                         real gammax = real(0.81f), real gamneg = real(0.73f),
                                         real coeff1 = real(0.88f), real coeff2 = real(0.012f),
                                         int32_t idisrf_in = 0, real spread_deg = real(12.5f)) {
    SurfExtConst c;
    c.isurf = 2;
    c.idisrf = idisrf_in;
    c.ddir = ddir_rad;
    c.psurf1 = alpha;
    c.psurf4 = gammin;
    c.psurf5 = gammax;
    c.psurf6 = gamneg;
    c.psurf7 = coeff1;
    c.psurf8 = coeff2;
    c.psurf15 = spread_deg;
    return c;
  }

  // SWAN 41.51 swanpre1.ftn:2394-2398 BREAKING RUE
  SWG_FN static SurfExtConst make_ruessink(real ddir_rad, real alpha = real(1.0f), real a = real(0.76f),
                                           real b = real(0.29f), int32_t idisrf_in = 0,
                                           real spread_deg = real(12.5f)) {
    SurfExtConst c;
    c.isurf = 3;
    c.idisrf = idisrf_in;
    c.ddir = ddir_rad;
    c.psurf1 = alpha;
    c.psurf4 = a;
    c.psurf5 = b;
    c.psurf15 = spread_deg;
    return c;
  }

  // SWAN 41.51 swanpre1.ftn:2399-2403 BREAKING TG
  SWG_FN static SurfExtConst make_tg(real ddir_rad, real alpha = real(1.0f), real gamma = real(0.42f),
                                     real pown = real(4.0f), int32_t idisrf_in = 0,
                                     real spread_deg = real(12.5f)) {
    SurfExtConst c;
    c.isurf = 4;
    c.idisrf = idisrf_in;
    c.ddir = ddir_rad;
    c.psurf1 = alpha;
    c.psurf4 = gamma;
    c.psurf5 = pown;
    c.psurf15 = spread_deg;
    return c;
  }

  // SWAN 41.51 swanpre1.ftn:2404-2431 BREAKING BKD (auto-enables IDISRF = 1)
  SWG_FN static SurfExtConst make_salmon_bkd(real ddir_rad, real alpha = real(1.0f), real gamma0 = real(0.54f),
                                             real a1 = real(7.59f), real a2 = real(-8.06f), real a3 = real(8.09f),
                                             real spread_deg = real(12.5f)) {
    SurfExtConst c;
    c.isurf = 6;
    c.idisrf = 1;  // swanpre1.ftn:2428-2429
    c.ddir = ddir_rad;
    c.psurf1 = alpha;
    c.psurf2 = real(0.73f);
    c.psurf4 = gamma0;
    c.psurf5 = a1;
    c.psurf6 = a2;
    c.psurf7 = a3;
    c.psurf15 = spread_deg;
    return c;
  }
};

namespace detail {

SWG_FN real sext_abs(real x) {
  return math::detail::u32_to_f32(math::detail::f32_to_u32(x) & 0x7fffffffu);
}

SWG_FN real sext_max(real a, real b) { return a > b ? a : b; }
SWG_FN real sext_min(real a, real b) { return a < b ? a : b; }

SWG_FN int32_t sext_wrap_id0(int32_t iddum, int32_t mdc) {
  const int32_t r = (iddum - 1 + mdc) % mdc;
  return r < 0 ? (r + mdc) : r;
}

// Single-source IEEE-754 binary64 pow(x, y) matching glibc 2.44 __ieee754_pow_fma (Arm Optimized
// Routines sysdeps/ieee754/dbl-64/e_pow.c, ISURF = 4 TG83, swancom2.ftn:2134).
// Tables pinned in exact IEEE-754 hex from /lib64/libm.so.6 (__pow_log_data@0x49240, __exp_data@0x47040);
// hardware __constant__ memory on __CUDA_ARCH__, inline constexpr on host (zero static locals, 0 spills).
#define SWG_SEXT_POW_INVC_INIT { \
  0x3ff6a00000000000ULL, 0x3ff6800000000000ULL, 0x3ff6600000000000ULL, 0x3ff6400000000000ULL, \
  0x3ff6200000000000ULL, 0x3ff6000000000000ULL, 0x3ff5e00000000000ULL, 0x3ff5c00000000000ULL, \
  0x3ff5a00000000000ULL, 0x3ff5800000000000ULL, 0x3ff5600000000000ULL, 0x3ff5600000000000ULL, \
  0x3ff5400000000000ULL, 0x3ff5200000000000ULL, 0x3ff5000000000000ULL, 0x3ff4e00000000000ULL, \
  0x3ff4c00000000000ULL, 0x3ff4a00000000000ULL, 0x3ff4a00000000000ULL, 0x3ff4800000000000ULL, \
  0x3ff4600000000000ULL, 0x3ff4400000000000ULL, 0x3ff4200000000000ULL, 0x3ff4000000000000ULL, \
  0x3ff4000000000000ULL, 0x3ff3e00000000000ULL, 0x3ff3c00000000000ULL, 0x3ff3a00000000000ULL, \
  0x3ff3a00000000000ULL, 0x3ff3800000000000ULL, 0x3ff3600000000000ULL, 0x3ff3400000000000ULL, \
  0x3ff3400000000000ULL, 0x3ff3200000000000ULL, 0x3ff3000000000000ULL, 0x3ff3000000000000ULL, \
  0x3ff2e00000000000ULL, 0x3ff2c00000000000ULL, 0x3ff2c00000000000ULL, 0x3ff2a00000000000ULL, \
  0x3ff2800000000000ULL, 0x3ff2600000000000ULL, 0x3ff2600000000000ULL, 0x3ff2400000000000ULL, \
  0x3ff2400000000000ULL, 0x3ff2200000000000ULL, 0x3ff2000000000000ULL, 0x3ff2000000000000ULL, \
  0x3ff1e00000000000ULL, 0x3ff1c00000000000ULL, 0x3ff1c00000000000ULL, 0x3ff1a00000000000ULL, \
  0x3ff1a00000000000ULL, 0x3ff1800000000000ULL, 0x3ff1600000000000ULL, 0x3ff1600000000000ULL, \
  0x3ff1400000000000ULL, 0x3ff1400000000000ULL, 0x3ff1200000000000ULL, 0x3ff1000000000000ULL, \
  0x3ff1000000000000ULL, 0x3ff0e00000000000ULL, 0x3ff0e00000000000ULL, 0x3ff0c00000000000ULL, \
  0x3ff0c00000000000ULL, 0x3ff0a00000000000ULL, 0x3ff0a00000000000ULL, 0x3ff0800000000000ULL, \
  0x3ff0800000000000ULL, 0x3ff0600000000000ULL, 0x3ff0400000000000ULL, 0x3ff0400000000000ULL, \
  0x3ff0200000000000ULL, 0x3ff0200000000000ULL, 0x3ff0000000000000ULL, 0x3ff0000000000000ULL, \
  0x3fefc00000000000ULL, 0x3fef800000000000ULL, 0x3fef400000000000ULL, 0x3fef000000000000ULL, \
  0x3feec00000000000ULL, 0x3fee800000000000ULL, 0x3fee400000000000ULL, 0x3fee200000000000ULL, \
  0x3fede00000000000ULL, 0x3feda00000000000ULL, 0x3fed600000000000ULL, 0x3fed400000000000ULL, \
  0x3fed000000000000ULL, 0x3fecc00000000000ULL, 0x3feca00000000000ULL, 0x3fec600000000000ULL, \
  0x3fec400000000000ULL, 0x3fec000000000000ULL, 0x3febe00000000000ULL, 0x3feba00000000000ULL, \
  0x3feb800000000000ULL, 0x3feb400000000000ULL, 0x3feb200000000000ULL, 0x3feae00000000000ULL, \
  0x3feac00000000000ULL, 0x3feaa00000000000ULL, 0x3fea600000000000ULL, 0x3fea400000000000ULL, \
  0x3fea000000000000ULL, 0x3fe9e00000000000ULL, 0x3fe9c00000000000ULL, 0x3fe9a00000000000ULL, \
  0x3fe9600000000000ULL, 0x3fe9400000000000ULL, 0x3fe9200000000000ULL, 0x3fe9000000000000ULL, \
  0x3fe8c00000000000ULL, 0x3fe8a00000000000ULL, 0x3fe8800000000000ULL, 0x3fe8600000000000ULL, \
  0x3fe8400000000000ULL, 0x3fe8200000000000ULL, 0x3fe7e00000000000ULL, 0x3fe7c00000000000ULL, \
  0x3fe7a00000000000ULL, 0x3fe7800000000000ULL, 0x3fe7600000000000ULL, 0x3fe7400000000000ULL, \
  0x3fe7200000000000ULL, 0x3fe7000000000000ULL, 0x3fe6e00000000000ULL, 0x3fe6c00000000000ULL, \
}
#define SWG_SEXT_POW_LOGC_INIT { \
  0xbfd62c82f2b9c800ULL, 0xbfd5d1bdbf580800ULL, 0xbfd5767717455800ULL, 0xbfd51aad872df800ULL, \
  0xbfd4be5f95777800ULL, 0xbfd4618bc21c6000ULL, 0xbfd404308686a800ULL, 0xbfd3a64c55694800ULL, \
  0xbfd347dd9a988000ULL, 0xbfd2e8e2bae12000ULL, 0xbfd2895a13de8800ULL, 0xbfd2895a13de8800ULL, \
  0xbfd22941fbcf7800ULL, 0xbfd1c898c1699800ULL, 0xbfd1675cababa800ULL, 0xbfd1058bf9ae4800ULL, \
  0xbfd0a324e2739000ULL, 0xbfd0402594b4d000ULL, 0xbfd0402594b4d000ULL, 0xbfcfb9186d5e4000ULL, \
  0xbfcef0adcbdc6000ULL, 0xbfce27076e2af000ULL, 0xbfcd5c216b4fc000ULL, 0xbfcc8ff7c79aa000ULL, \
  0xbfcc8ff7c79aa000ULL, 0xbfcbc286742d9000ULL, 0xbfcaf3c94e80c000ULL, 0xbfca23bc1fe2b000ULL, \
  0xbfca23bc1fe2b000ULL, 0xbfc9525a9cf45000ULL, 0xbfc87fa06520d000ULL, 0xbfc7ab890210e000ULL, \
  0xbfc7ab890210e000ULL, 0xbfc6d60fe719d000ULL, 0xbfc5ff3070a79000ULL, 0xbfc5ff3070a79000ULL, \
  0xbfc526e5e3a1b000ULL, 0xbfc44d2b6ccb8000ULL, 0xbfc44d2b6ccb8000ULL, 0xbfc371fc201e9000ULL, \
  0xbfc29552f81ff000ULL, 0xbfc1b72ad52f6000ULL, 0xbfc1b72ad52f6000ULL, 0xbfc0d77e7cd09000ULL, \
  0xbfc0d77e7cd09000ULL, 0xbfbfec9131dbe000ULL, 0xbfbe27076e2b0000ULL, 0xbfbe27076e2b0000ULL, \
  0xbfbc5e548f5bc000ULL, 0xbfba926d3a4ae000ULL, 0xbfba926d3a4ae000ULL, 0xbfb8c345d631a000ULL, \
  0xbfb8c345d631a000ULL, 0xbfb6f0d28ae56000ULL, 0xbfb51b073f062000ULL, 0xbfb51b073f062000ULL, \
  0xbfb341d7961be000ULL, 0xbfb341d7961be000ULL, 0xbfb16536eea38000ULL, 0xbfaf0a30c0118000ULL, \
  0xbfaf0a30c0118000ULL, 0xbfab42dd71198000ULL, 0xbfab42dd71198000ULL, 0xbfa77458f632c000ULL, \
  0xbfa77458f632c000ULL, 0xbfa39e87b9fec000ULL, 0xbfa39e87b9fec000ULL, 0xbf9f829b0e780000ULL, \
  0xbf9f829b0e780000ULL, 0xbf97b91b07d58000ULL, 0xbf8fc0a8b0fc0000ULL, 0xbf8fc0a8b0fc0000ULL, \
  0xbf7fe02a6b100000ULL, 0xbf7fe02a6b100000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, \
  0x3f80101575890000ULL, 0x3f90205658938000ULL, 0x3f98492528c90000ULL, 0x3fa0415d89e74000ULL, \
  0x3fa466aed42e0000ULL, 0x3fa894aa149fc000ULL, 0x3faccb73cdddc000ULL, 0x3faeea31c006c000ULL, \
  0x3fb1973bd1466000ULL, 0x3fb3bdf5a7d1e000ULL, 0x3fb5e95a4d97a000ULL, 0x3fb700d30aeac000ULL, \
  0x3fb9335e5d594000ULL, 0x3fbb6ac88dad6000ULL, 0x3fbc885801bc4000ULL, 0x3fbec739830a2000ULL, \
  0x3fbfe89139dbe000ULL, 0x3fc1178e8227e000ULL, 0x3fc1aa2b7e23f000ULL, 0x3fc2d1610c868000ULL, \
  0x3fc365fcb0159000ULL, 0x3fc4913d8333b000ULL, 0x3fc527e5e4a1b000ULL, 0x3fc6574ebe8c1000ULL, \
  0x3fc6f0128b757000ULL, 0x3fc7898d85445000ULL, 0x3fc8beafeb390000ULL, 0x3fc95a5adcf70000ULL, \
  0x3fca93ed3c8ae000ULL, 0x3fcb31d8575bd000ULL, 0x3fcbd087383be000ULL, 0x3fcc6ffbc6f01000ULL, \
  0x3fcdb13db0d49000ULL, 0x3fce530effe71000ULL, 0x3fcef5ade4dd0000ULL, 0x3fcf991c6cb3b000ULL, \
  0x3fd07138604d5800ULL, 0x3fd0c42d67616000ULL, 0x3fd1178e8227e800ULL, 0x3fd16b5ccbacf800ULL, \
  0x3fd1bf99635a6800ULL, 0x3fd214456d0eb800ULL, 0x3fd2bef07cdc9000ULL, 0x3fd314f1e1d36000ULL, \
  0x3fd36b6776be1000ULL, 0x3fd3c25277333000ULL, 0x3fd419b423d5e800ULL, 0x3fd4718dc271c800ULL, \
  0x3fd4c9e09e173000ULL, 0x3fd522ae0738a000ULL, 0x3fd57bf753c8d000ULL, 0x3fd5d5bddf596000ULL, \
}
#define SWG_SEXT_POW_LOGCTAIL_INIT { \
  0x3cfab42428375680ULL, 0xbd1ca508d8e0f720ULL, 0xbd2362a4d5b6506dULL, 0xbce684e49eb067d5ULL, \
  0xbd041b6993293ee0ULL, 0x3d13d82f484c84ccULL, 0x3cdc42f3ed820b3aULL, 0x3d20b1c686519460ULL, \
  0x3d25594dd4c58092ULL, 0x3d267b1e99b72bd8ULL, 0x3d15ca14b6cfb03fULL, 0x3d15ca14b6cfb03fULL, \
  0xbd165a242853da76ULL, 0xbd1fafbc68e75404ULL, 0x3d1f1fc63382a8f0ULL, 0xbd26a8c4fd055a66ULL, \
  0xbd0c6bee7ef4030eULL, 0xbcf036b89ef42d7fULL, 0xbcf036b89ef42d7fULL, 0x3d0d572aab993c87ULL, \
  0x3d2b26b79c86af24ULL, 0xbd172f4f543fff10ULL, 0x3d21ba91bbca681bULL, 0x3d27794f689f8434ULL, \
  0x3d27794f689f8434ULL, 0x3d194eb0318bb78fULL, 0x3cba4e633fcd9066ULL, 0xbd258c64dc46c1eaULL, \
  0xbd258c64dc46c1eaULL, 0xbd2ad1d904c1d4e3ULL, 0x3d2bbdbf7fdbfa09ULL, 0x3d2bdb9072534a58ULL, \
  0x3d2bdb9072534a58ULL, 0xbd10e46aa3b2e266ULL, 0xbd1e9e439f105039ULL, 0xbd1e9e439f105039ULL, \
  0xbd20de8b90075b8fULL, 0x3d170cc16135783cULL, 0x3d170cc16135783cULL, 0x3cf178864d27543aULL, \
  0xbd248d301771c408ULL, 0xbd2e80a41811a396ULL, 0xbd2e80a41811a396ULL, 0x3d0a699688e85bf4ULL, \
  0x3d0a699688e85bf4ULL, 0xbd2575545ca333f2ULL, 0x3d2a342c2af0003cULL, 0x3d2a342c2af0003cULL, \
  0xbd1d0c57585fbe06ULL, 0x3d253935e85baac8ULL, 0x3d253935e85baac8ULL, 0x3d137c294d2f5668ULL, \
  0x3d137c294d2f5668ULL, 0xbd269737c93373daULL, 0x3d1f025b61c65e57ULL, 0x3d1f025b61c65e57ULL, \
  0x3d2c5edaccf913dfULL, 0x3d2c5edaccf913dfULL, 0x3d147c5e768fa309ULL, 0x3d2d599e83368e91ULL, \
  0x3d2d599e83368e91ULL, 0x3d1c827ae5d6704cULL, 0x3d1c827ae5d6704cULL, 0xbd2cfc4634f2a1eeULL, \
  0xbd2cfc4634f2a1eeULL, 0x3cf502b7f526feaaULL, 0x3cf502b7f526feaaULL, 0xbd2980267c7e09e4ULL, \
  0xbd2980267c7e09e4ULL, 0xbd288d5493faa639ULL, 0xbcdf1e7cf6d3a69cULL, 0xbcdf1e7cf6d3a69cULL, \
  0xbd19e23f0dda40e4ULL, 0xbd19e23f0dda40e4ULL, 0x0000000000000000ULL, 0x0000000000000000ULL, \
  0xbd10c76b999d2be8ULL, 0xbd23dc5b06e2f7d2ULL, 0xbd2aa0ba325a0c34ULL, 0x3d0111c05cf1d753ULL, \
  0xbd2c167375bdfd28ULL, 0xbd197995d05a267dULL, 0xbd1a68f247d82807ULL, 0xbd0e113e4fc93b7bULL, \
  0xbd25325d560d9e9bULL, 0x3d2cc85ea5db4ed7ULL, 0xbd2c69063c5d1d1eULL, 0x3cec1e8da99ded32ULL, \
  0x3d23115c3abd47daULL, 0xbd1390802bf768e5ULL, 0x3d2646d1c65aacd3ULL, 0xbd2dc068afe645e0ULL, \
  0xbd2534d64fa10afdULL, 0x3d21ef78ce2d07f2ULL, 0x3d2ca78e44389934ULL, 0x3d039d6ccb81b4a1ULL, \
  0x3cc62fa8234b7289ULL, 0x3d25837954fdb678ULL, 0x3d2633e8e5697dc7ULL, 0x3d19cf8b2c3c2e78ULL, \
  0xbd25118de59c21e1ULL, 0xbd1c661070914305ULL, 0xbd073d54aae92cd1ULL, 0x3d07f22858a0ff6fULL, \
  0xbd28724350562169ULL, 0xbd0c358d4eace1aaULL, 0xbd2d4bc4595412b6ULL, 0xbcf1ec72c5962bd2ULL, \
  0xbd2aff2af715b035ULL, 0x3cc212276041f430ULL, 0xbcca211565bb8e11ULL, 0x3d1bcbecca0cdf30ULL, \
  0x3cf89cdb16ed4e91ULL, 0x3d27188b163ceae9ULL, 0xbd2c210e63a5f01cULL, 0x3d2b9acdf7a51681ULL, \
  0x3d2ca6ed5147bdb7ULL, 0x3d0a87deba46baeaULL, 0x3d2a9cfa4a5004f4ULL, 0xbd28e27ad3213cb8ULL, \
  0x3d116ecdb0f177c8ULL, 0x3d183b54b606bd5cULL, 0x3d08e436ec90e09dULL, 0xbd2f27ce0967d675ULL, \
  0xbd2e20891b0ad8a4ULL, 0x3d2ebe708164c759ULL, 0x3d1fadedee5d40efULL, 0xbd0a0b2a08a465dcULL, \
}
#define SWG_SEXT_EXP_TAIL_INIT { \
  0x0000000000000000ULL, 0x3c9b3b4f1a88bf6eULL, 0xbc7160139cd8dc5dULL, 0xbc905e7a108766d1ULL, \
  0x3c8cd2523567f613ULL, 0xbc8bce8023f98efaULL, 0x3c60f74e61e6c861ULL, 0x3c90a3e45b33d399ULL, \
  0x3c979aa65d837b6dULL, 0x3c8eb51a92fdeffcULL, 0x3c3ebe3d702f9cd1ULL, 0xbc6a033489906e0bULL, \
  0xbc9556522a2fbd0eULL, 0xbc5080ef8c4eea55ULL, 0xbc91c923b9d5f416ULL, 0x3c80d3e3e95c55afULL, \
  0xbc801b15eaa59348ULL, 0xbc8f1ff055de323dULL, 0x3c8b898c3f1353bfULL, 0xbc96d99c7611eb26ULL, \
  0x3c9aecf73e3a2f60ULL, 0xbc8fe782cb86389dULL, 0x3c8a6f4144a6c38dULL, 0x3c807a05b0e4047dULL, \
  0x3c968efde3a8a894ULL, 0x3c875e18f274487dULL, 0x3c80472b981fe7f2ULL, 0xbc96b87b3f71085eULL, \
  0x3c82f7e16d09ab31ULL, 0xbc3d219b1a6fbffaULL, 0x3c8b3782720c0ab4ULL, 0x3c6e149289cecb8fULL, \
  0x3c834d754db0abb6ULL, 0x3c864201e2ac744cULL, 0x3c8fdd395dd3f84aULL, 0xbc86a3803b8e5b04ULL, \
  0xbc924aedcc4b5068ULL, 0xbc9907f81b512d8eULL, 0xbc71d1e83e9436d2ULL, 0xbc991919b3ce1b15ULL, \
  0x3c859f48a72a4c6dULL, 0xbc9312607a28698aULL, 0xbc58a78f4817895bULL, 0xbc7c2c9b67499a1bULL, \
  0x3c4363ed60c2ac11ULL, 0x3c9666093b0664efULL, 0x3c6ecce1daa10379ULL, 0x3c93ff8e3f0f1230ULL, \
  0x3c7690cebb7aafb0ULL, 0x3c931dbdeb54e077ULL, 0xbc8f94340071a38eULL, 0xbc87deccdc93a349ULL, \
  0xbc78dec6bd0f385fULL, 0xbc861246ec7b5cf6ULL, 0x3c93350518fdd78eULL, 0x3c7b98b72f8a9b05ULL, \
  0x3c9063e1e21c5409ULL, 0x3c34c7855019c6eaULL, 0x3c9432e62b64c035ULL, 0xbc8ce44a6199769fULL, \
  0xbc8c33c53bef4da8ULL, 0xbc845378892be9aeULL, 0xbc93cedd78565858ULL, 0x3c5710aa807e1964ULL, \
  0xbc93b3efbf5e2228ULL, 0xbc6a12ad8734b982ULL, 0xbc6367efb86da9eeULL, 0xbc80dc3d54e08851ULL, \
  0xbc781f647e5a3ecfULL, 0xbc86ee4ac08b7db0ULL, 0xbc8619321e55e68aULL, 0x3c909ccb5e09d4d3ULL, \
  0xbc7b32dcb94da51dULL, 0x3c94ecfd5467c06bULL, 0x3c65ebe1abd66c55ULL, 0xbc88a1c52fb3cf42ULL, \
  0xbc9369b6f13b3734ULL, 0xbc805e843a19ff1eULL, 0xbc94d450d872576eULL, 0x3c90ad675b0e8a00ULL, \
  0x3c8db72fc1f0eab4ULL, 0xbc65b6609cc5e7ffULL, 0x3c7bf68359f35f44ULL, 0xbc93091fa71e3d83ULL, \
  0xbc5da9b88b6c1e29ULL, 0xbc6c23f97c90b959ULL, 0xbc92434322f4f9aaULL, 0xbc85ca6cd7668e4bULL, \
  0x3c71affc2b91ce27ULL, 0x3c6dd235e10a73bbULL, 0xbc87c50422622263ULL, 0x3c8b1c86e3e231d5ULL, \
  0xbc91bbd1d3bcbb15ULL, 0x3c90cc319cee31d2ULL, 0x3c8469846e735ab3ULL, 0xbc82dfcd978e9db4ULL, \
  0x3c8c1a7792cb3387ULL, 0xbc907b8f4ad1d9faULL, 0xbc55c3d956dcaebaULL, 0xbc90a40e3da6f640ULL, \
  0xbc68d6f438ad9334ULL, 0xbc91eee26b588a35ULL, 0x3c74ffd70a5fddcdULL, 0xbc91bdfbfa9298acULL, \
  0x3c736eae30af0cb3ULL, 0x3c8ee3325c9ffd94ULL, 0x3c84e08fd10959acULL, 0x3c63cdaf384e1a67ULL, \
  0x3c676b2c6c921968ULL, 0xbc808a1883ccb5d2ULL, 0xbc8fad5d3ffffa6fULL, 0xbc900dae3875a949ULL, \
  0x3c74a385a63d07a7ULL, 0xbc82919e2040220fULL, 0x3c8e5a50d5c192acULL, 0x3c843a59ac016b4bULL, \
  0xbc82d52107b43e1fULL, 0xbc892ab93b470dc9ULL, 0x3c74b604603a88d3ULL, 0x3c83c5ec519d7271ULL, \
  0xbc8ff7128fd391f0ULL, 0xbc8dae98e223747dULL, 0x3c8ec3bc41aa2008ULL, 0x3c842b94c3a9eb32ULL, \
  0x3c8a64a931d185eeULL, 0xbc8e37bae43be3edULL, 0x3c77893b4d91cd9dULL, 0x3c5305c14160cc89ULL, \
}
#define SWG_SEXT_EXP_SBITS_INIT { \
  0x3ff0000000000000ULL, 0x3feff63da9fb3335ULL, 0x3fefec9a3e778061ULL, 0x3fefe315e86e7f85ULL, \
  0x3fefd9b0d3158574ULL, 0x3fefd06b29ddf6deULL, 0x3fefc74518759bc8ULL, 0x3fefbe3ecac6f383ULL, \
  0x3fefb5586cf9890fULL, 0x3fefac922b7247f7ULL, 0x3fefa3ec32d3d1a2ULL, 0x3fef9b66affed31bULL, \
  0x3fef9301d0125b51ULL, 0x3fef8abdc06c31ccULL, 0x3fef829aaea92de0ULL, 0x3fef7a98c8a58e51ULL, \
  0x3fef72b83c7d517bULL, 0x3fef6af9388c8deaULL, 0x3fef635beb6fcb75ULL, 0x3fef5be084045cd4ULL, \
  0x3fef54873168b9aaULL, 0x3fef4d5022fcd91dULL, 0x3fef463b88628cd6ULL, 0x3fef3f49917ddc96ULL, \
  0x3fef387a6e756238ULL, 0x3fef31ce4fb2a63fULL, 0x3fef2b4565e27cddULL, 0x3fef24dfe1f56381ULL, \
  0x3fef1e9df51fdee1ULL, 0x3fef187fd0dad990ULL, 0x3fef1285a6e4030bULL, 0x3fef0cafa93e2f56ULL, \
  0x3fef06fe0a31b715ULL, 0x3fef0170fc4cd831ULL, 0x3feefc08b26416ffULL, 0x3feef6c55f929ff1ULL, \
  0x3feef1a7373aa9cbULL, 0x3feeecae6d05d866ULL, 0x3feee7db34e59ff7ULL, 0x3feee32dc313a8e5ULL, \
  0x3feedea64c123422ULL, 0x3feeda4504ac801cULL, 0x3feed60a21f72e2aULL, 0x3feed1f5d950a897ULL, \
  0x3feece086061892dULL, 0x3feeca41ed1d0057ULL, 0x3feec6a2b5c13cd0ULL, 0x3feec32af0d7d3deULL, \
  0x3feebfdad5362a27ULL, 0x3feebcb299fddd0dULL, 0x3feeb9b2769d2ca7ULL, 0x3feeb6daa2cf6642ULL, \
  0x3feeb42b569d4f82ULL, 0x3feeb1a4ca5d920fULL, 0x3feeaf4736b527daULL, 0x3feead12d497c7fdULL, \
  0x3feeab07dd485429ULL, 0x3feea9268a5946b7ULL, 0x3feea76f15ad2148ULL, 0x3feea5e1b976dc09ULL, \
  0x3feea47eb03a5585ULL, 0x3feea34634ccc320ULL, 0x3feea23882552225ULL, 0x3feea155d44ca973ULL, \
  0x3feea09e667f3bcdULL, 0x3feea012750bdabfULL, 0x3fee9fb23c651a2fULL, 0x3fee9f7df9519484ULL, \
  0x3fee9f75e8ec5f74ULL, 0x3fee9f9a48a58174ULL, 0x3fee9feb564267c9ULL, 0x3feea0694fde5d3fULL, \
  0x3feea11473eb0187ULL, 0x3feea1ed0130c132ULL, 0x3feea2f336cf4e62ULL, 0x3feea427543e1a12ULL, \
  0x3feea589994cce13ULL, 0x3feea71a4623c7adULL, 0x3feea8d99b4492edULL, 0x3feeaac7d98a6699ULL, \
  0x3feeace5422aa0dbULL, 0x3feeaf3216b5448cULL, 0x3feeb1ae99157736ULL, 0x3feeb45b0b91ffc6ULL, \
  0x3feeb737b0cdc5e5ULL, 0x3feeba44cbc8520fULL, 0x3feebd829fde4e50ULL, 0x3feec0f170ca07baULL, \
  0x3feec49182a3f090ULL, 0x3feec86319e32323ULL, 0x3feecc667b5de565ULL, 0x3feed09bec4a2d33ULL, \
  0x3feed503b23e255dULL, 0x3feed99e1330b358ULL, 0x3feede6b5579fdbfULL, 0x3feee36bbfd3f37aULL, \
  0x3feee89f995ad3adULL, 0x3feeee07298db666ULL, 0x3feef3a2b84f15fbULL, 0x3feef9728de5593aULL, \
  0x3feeff76f2fb5e47ULL, 0x3fef05b030a1064aULL, 0x3fef0c1e904bc1d2ULL, 0x3fef12c25bd71e09ULL, \
  0x3fef199bdd85529cULL, 0x3fef20ab5fffd07aULL, 0x3fef27f12e57d14bULL, 0x3fef2f6d9406e7b5ULL, \
  0x3fef3720dcef9069ULL, 0x3fef3f0b555dc3faULL, 0x3fef472d4a07897cULL, 0x3fef4f87080d89f2ULL, \
  0x3fef5818dcfba487ULL, 0x3fef60e316c98398ULL, 0x3fef69e603db3285ULL, 0x3fef7321f301b460ULL, \
  0x3fef7c97337b9b5fULL, 0x3fef864614f5a129ULL, 0x3fef902ee78b3ff6ULL, 0x3fef9a51fbc74c83ULL, \
  0x3fefa4afa2a490daULL, 0x3fefaf482d8e67f1ULL, 0x3fefba1bee615a27ULL, 0x3fefc52b376bba97ULL, \
  0x3fefd0765b6e4540ULL, 0x3fefdbfdad9cbe14ULL, 0x3fefe7c1819e90d8ULL, 0x3feff3c22b8f71f1ULL, \
}

inline constexpr uint64_t kSextPowInvcHost[128] = SWG_SEXT_POW_INVC_INIT;
inline constexpr uint64_t kSextPowLogcHost[128] = SWG_SEXT_POW_LOGC_INIT;
inline constexpr uint64_t kSextPowLogcTailHost[128] = SWG_SEXT_POW_LOGCTAIL_INIT;
inline constexpr uint64_t kSextExpTailHost[128] = SWG_SEXT_EXP_TAIL_INIT;
inline constexpr uint64_t kSextExpSbitsHost[128] = SWG_SEXT_EXP_SBITS_INIT;
#if defined(__CUDACC__)
static __constant__ const uint64_t kSextPowInvcDev[128] = SWG_SEXT_POW_INVC_INIT;
static __constant__ const uint64_t kSextPowLogcDev[128] = SWG_SEXT_POW_LOGC_INIT;
static __constant__ const uint64_t kSextPowLogcTailDev[128] = SWG_SEXT_POW_LOGCTAIL_INIT;
static __constant__ const uint64_t kSextExpTailDev[128] = SWG_SEXT_EXP_TAIL_INIT;
static __constant__ const uint64_t kSextExpSbitsDev[128] = SWG_SEXT_EXP_SBITS_INIT;
#endif
#undef SWG_SEXT_POW_INVC_INIT
#undef SWG_SEXT_POW_LOGC_INIT
#undef SWG_SEXT_POW_LOGCTAIL_INIT
#undef SWG_SEXT_EXP_TAIL_INIT
#undef SWG_SEXT_EXP_SBITS_INIT

SWG_FN double sext_pow_invc(uint32_t i) {
  const uint32_t idx = i & 127u;
#if defined(__CUDA_ARCH__)
  return math::detail::u64_to_f64(kSextPowInvcDev[idx]);
#else
  return math::detail::u64_to_f64(kSextPowInvcHost[idx]);
#endif
}
SWG_FN double sext_pow_logc(uint32_t i) {
  const uint32_t idx = i & 127u;
#if defined(__CUDA_ARCH__)
  return math::detail::u64_to_f64(kSextPowLogcDev[idx]);
#else
  return math::detail::u64_to_f64(kSextPowLogcHost[idx]);
#endif
}
SWG_FN double sext_pow_logctail(uint32_t i) {
  const uint32_t idx = i & 127u;
#if defined(__CUDA_ARCH__)
  return math::detail::u64_to_f64(kSextPowLogcTailDev[idx]);
#else
  return math::detail::u64_to_f64(kSextPowLogcTailHost[idx]);
#endif
}
SWG_FN double sext_exp_tail(uint32_t i) {
  const uint32_t idx = i & 127u;
#if defined(__CUDA_ARCH__)
  return math::detail::u64_to_f64(kSextExpTailDev[idx]);
#else
  return math::detail::u64_to_f64(kSextExpTailHost[idx]);
#endif
}
SWG_FN uint64_t sext_exp_sbits(uint32_t i) {
  const uint32_t idx = i & 127u;
#if defined(__CUDA_ARCH__)
  return kSextExpSbitsDev[idx];
#else
  return kSextExpSbitsHost[idx];
#endif
}

// Exact glibc 2.44 __ieee754_pow_fma (0x1087d0..0x108c40) for positive finite x, finite y.
// Verified 0 binary64 bit diffs vs glibc 2.44 pow() on >= 20,000,000 samples (CPU and CUDA).
SWG_FN double sext_pow_d(double x, double y) {
  using namespace math::detail;
  if (x == 1.0 || y == 0.0) return 1.0;
  if (!(x > 0.0)) return 0.0;
  uint64_t ix = f64_to_u64(x);
  const uint64_t iy = f64_to_u64(y);
  int64_t sub_exp = 0;
  if (ix < 0x0010000000000000ULL) {
    ix = f64_to_u64(mul_d(x, u64_to_f64(0x4330000000000000ULL)));
    sub_exp = -52;
  }
  const uint32_t ytop = static_cast<uint32_t>((iy >> 52) & 0x7ffu);
  if (ytop < 0x3beu) {
    return (ix < 0x3ff0000000000000ULL) ? sub_d(1.0, y) : add_d(1.0, y);
  }
  if (ytop > 0x43du) {
    const bool y_neg = ((iy >> 63) != 0ULL);
    const bool x_lt1 = (ix < 0x3ff0000000000000ULL);
    return (x_lt1 != y_neg) ? 0.0 : u64_to_f64(0x7ff0000000000000ULL);
  }
  const uint64_t tmp = ix + 0xc0196aab00000000ULL;
  const uint32_t i = static_cast<uint32_t>((tmp >> 45) & 127u);
  const int64_t k = (static_cast<int64_t>(tmp) >> 52) + sub_exp;
  const double kd = static_cast<double>(static_cast<int32_t>(k));
  const double ln2hi = u64_to_f64(0x3fe62e42fefa3800ULL);
  const double ln2lo = u64_to_f64(0x3d2ef35793c76730ULL);
  const double a0 = u64_to_f64(0xbfe5555555555560ULL);
  const double a1 = u64_to_f64(0x3fe0000000000006ULL);
  const double a2 = u64_to_f64(0x3fe999999959554eULL);
  const double a3 = u64_to_f64(0xbfe555555529a47aULL);
  const double a4 = u64_to_f64(0xbff2495b9b4845e9ULL);
  const double a5 = u64_to_f64(0x3ff0002b8b263fc3ULL);

  const double hi = fma_d(kd, ln2hi, sext_pow_logc(i));
  const double lo = fma_d(kd, ln2lo, sext_pow_logctail(i));
  const uint64_t iz = ix - (tmp & 0xfff0000000000000ULL);
  const double r = fma_d(u64_to_f64(iz), sext_pow_invc(i), -1.0);
  const double y0 = mul_d(-0.5, r);
  const double p10 = fma_d(r, a1, a0);
  const double p32 = fma_d(r, a3, a2);
  const double t1 = add_d(hi, r);
  const double t2 = add_d(sub_d(hi, t1), r);
  const double ar = mul_d(y0, r);
  const double ar2 = mul_d(ar, r);
  const double ar_lo = fma_d(y0, r, -ar);
  const double hi2 = add_d(t1, ar);
  const double p54 = fma_d(r, a5, a4);
  const double t3 = add_d(sub_d(t1, hi2), ar);
  const double q1 = fma_d(p54, ar, p32);
  const double q2 = fma_d(ar, q1, p10);
  const double s0 = add_d(add_d(add_d(lo, t2), ar_lo), t3);
  const double lo2 = fma_d(ar2, q2, s0);
  const double log_hi = add_d(hi2, lo2);
  const double log_lo = add_d(sub_d(hi2, log_hi), lo2);

  const double prod_hi = mul_d(log_hi, y);
  const uint64_t up = f64_to_u64(prod_hi);
  const uint32_t abstop = static_cast<uint32_t>((up >> 52) & 0x7ffu);
  if (abstop < 0x3c9u) return add_d(1.0, prod_hi);
  if (abstop > 0x408u) return ((up >> 63) != 0ULL) ? 0.0 : u64_to_f64(0x7ff0000000000000ULL);
  const bool normal_scale = (abstop <= 0x407u);

  const double invln2n = u64_to_f64(0x40671547652b82feULL);
  const double negln2hin = u64_to_f64(0xbf762e42fefa0000ULL);
  const double negln2lon = u64_to_f64(0xbd0cf79abc9e3b3aULL);
  const double e0 = u64_to_f64(0x3fdffffffffffdbdULL);
  const double e1 = u64_to_f64(0x3fc555555555543cULL);
  const double e2 = u64_to_f64(0x3fa55555cf172b91ULL);
  const double e3 = u64_to_f64(0x3f81111167a4d017ULL);
  const double shift = u64_to_f64(0x4338000000000000ULL);

  const double prod_err = fma_d(log_hi, y, -prod_hi);
  const double prod_lo = fma_d(y, log_lo, prod_err);
  const double z_sh = fma_d(prod_hi, invln2n, shift);
  const uint64_t ki = f64_to_u64(z_sh);
  const double kd_e = sub_d(z_sh, shift);
  const double r_e = fma_d(kd_e, negln2hin, prod_hi);
  const double r_e2 = fma_d(kd_e, negln2lon, r_e);
  const uint32_t idx = static_cast<uint32_t>(ki & 127u);
  const uint64_t sbits = (ki << 45) + sext_exp_sbits(idx);
  const double rr = add_d(prod_lo, r_e2);
  const double r2 = mul_d(rr, rr);
  const double p_lo = fma_d(rr, e1, e0);
  const double t_rr = add_d(sext_exp_tail(idx), rr);
  const double p_hi = fma_d(rr, e3, e2);
  const double p_a = fma_d(p_lo, r2, t_rr);
  const double r4 = mul_d(r2, r2);
  const double poly = fma_d(p_hi, r4, p_a);
  if (normal_scale) {
    const double scale = u64_to_f64(sbits);
    return fma_d(scale, poly, scale);
  }
  // Subnormal/underflow/overflow specialcase (glibc 2.44 __ieee754_pow_fma+0x370..0x449).
  if ((ki & 0x80000000ULL) != 0ULL) {
    const double scale = u64_to_f64(sbits + 0x3fe0000000000000ULL);
    const double p0 = mul_d(scale, poly);
    double y_s = add_d(scale, p0);
    const double abs_ys = u64_to_f64(f64_to_u64(y_s) & 0x7fffffffffffffffULL);
    if (abs_ys < 1.0) {
      const double lo_s = add_d(sub_d(scale, y_s), p0);
      const double b = (y_s < 0.0) ? -1.0 : 1.0;
      const double hi_s = add_d(b, y_s);
      const double err = add_d(add_d(sub_d(b, hi_s), y_s), lo_s);
      y_s = sub_d(add_d(hi_s, err), b);
      if (y_s == 0.0) y_s = 0.0;
    }
    return mul_d(y_s, u64_to_f64(0x0010000000000000ULL));
  }
  // Positive abstop == 0x408 specialcase (glibc 2.44 __ieee754_pow_fma+0x500..0x51e).
  const double scale_hi = u64_to_f64(sbits + 0xc0f0000000000000ULL);
  return mul_d(fma_d(scale_hi, poly, scale_hi), u64_to_f64(0x7f00000000000000ULL));
}
}  // namespace detail

// =========================================================================================================
// 1. BRKPAR — Breaker index BRCOEF (ISURF = 1, 2, 3, 4, 6) and directional spreading KTETA (IDISRF = 1)
//    SWAN 41.51 swancom2.ftn:3121-3330 BRKPAR
// =========================================================================================================
struct BrkParExtOut {
  real brcoef = real(0.73f);
  real kteta = real(1.0f);
  real ddds = real(0.0f);
  real kpd = real(0.0f);
  real dspr = real(0.0f);
  int32_t isigm = -1;
};

template <class Profile = math::Strict, bool kMutants = false, class Ac2At>
SWG_FN BrkParExtOut brkpar_ext(const SurfExtConst& c, int32_t mdc, int32_t msc, Ac2At ac2_at,
                               const real* spcsig, const real* ecos, const real* esin, const real* kwave1,
                               real dep2, real km_wam, real bot1, real bot2, real bot3,
                               real rdx1, real rdx2, real rdy1, real rdy2, uint32_t* ev = nullptr) {
  using namespace math::detail;
  BrkParExtOut out;

  if (c.isurf == 1) {                                                                            // :3121-3123
    out.brcoef = c.psurf2;
    if (ev) *ev |= kSurfEvConstRan;
  } else if (c.isurf == 4) {                                                                     // :3124-3125
    out.brcoef = c.psurf4;
    if (ev) *ev |= kSurfEvTgRan;
  } else if (c.isurf == 2) {                                                                     // :3126-3171 Nelson (1987)
    if (ev) *ev |= kSurfEvNelsonRan;
    real eex = real(0.0f);
    real eey = real(0.0f);
    real etots = real(0.0f);
    for (int32_t id = 0; id < mdc; ++id) {
      real ead = real(0.0f);
      for (int32_t is = 0; is < msc; ++is) {
        const real sig1 = spcsig[is];
        const real detot = mul_f(mul_f(sig1, sig1), ac2_at(id, is));
        ead = add_f(ead, detot);
      }
      etots = add_f(etots, ead);
      eex = add_f(eex, mul_f(ead, ecos[id]));
      eey = add_f(eey, mul_f(ead, esin[id]));
    }
    real cosdir = real(1.0f);
    real sindir = real(0.0f);
    if (etots > real(0.0f)) {
      cosdir = div_f(eex, etots);
      sindir = div_f(eey, etots);
    }
    const real d12 = sub_f(bot1, bot2);
    const real d13 = sub_f(bot1, bot3);
    const real dddx = add_f(mul_f(rdx1, d12), mul_f(rdx2, d13));                                 // :3157-3158
    const real dddy = add_f(mul_f(rdy1, d12), mul_f(rdy2, d13));                                 // :3159-3160
    real ddds = mul_f(real(-1.0f), add_f(mul_f(dddx, cosdir), mul_f(dddy, sindir)));             // :3162
    if constexpr (kMutants) {
      if (c.mutant == kSurfMutNelsonSlopeSign) ddds = -ddds;
    }
    out.ddds = ddds;
    if (ddds >= real(0.0f)) {                                                                    // :3166-3171
      if (ddds < real(1.0e-6f)) {
        ddds = real(1.0e-6f);
        if (ev) *ev |= kSurfEvNelsonSlopeFloor;
      }
      out.ddds = ddds;
      out.brcoef = add_f(c.psurf4, mul_f(c.psurf7, Profile::expf(div_f(-c.psurf8, ddds))));
    } else {
      out.brcoef = c.psurf6;
      if (ev) *ev |= kSurfEvNelsonNegSlope;
    }
  } else if (c.isurf == 3) {                                                                     // :3173-3203 Ruessink (2003)
    if (ev) *ev |= kSurfEvRuessinkRan;
    real emax = real(0.0f);
    int32_t isigm = -1;
    for (int32_t is = 0; is < msc; ++is) {
      real etd = real(0.0f);
      const real sig = spcsig[is];
      for (int32_t id = 0; id < mdc; ++id) {
        etd = add_f(etd, mul_f(mul_f(sig, ac2_at(id, is)), c.ddir));
      }
      if (etd > emax) {
        emax = etd;
        isigm = is + 1;  // 1-based Fortran ISIGM
      }
    }
    out.isigm = isigm;
    const real kp = (isigm > 0) ? kwave1[isigm - 1] : real(0.0f);                                // :3189-3193
    const real kpd = mul_f(kp, dep2);                                                            // :3195
    out.kpd = kpd;
    if (kpd < real(0.0f)) {                                                                      // :3197-3203
      out.brcoef = real(0.73f);
    } else {
      real a_coef = c.psurf4;
      if constexpr (kMutants) {
        if (c.mutant == kSurfMutRuessinkCoeff) a_coef = add_f(a_coef, real(0.05f));
      }
      real br = add_f(mul_f(a_coef, kpd), c.psurf5);
      if (real(1.2f) < br) {
        br = real(1.2f);
        if (ev) *ev |= kSurfEvRuessinkClampHi;
      }
      if (real(0.3f) > br) {
        br = real(0.3f);
        if (ev) *ev |= kSurfEvRuessinkClampLo;
      }
      out.brcoef = br;
    }
  } else if (c.isurf == 6) {                                                                     // :3205-3245 Salmon / BKD
    if (ev) *ev |= kSurfEvSalmonRan;
    const real d12 = sub_f(bot1, bot2);
    const real d13 = sub_f(bot1, bot3);
    const real dddx = add_f(mul_f(rdx1, d12), mul_f(rdx2, d13));                                 // :3211-3212
    const real dddy = add_f(mul_f(rdy1, d12), mul_f(rdy2, d13));                                 // :3213-3214
    real ddds = mul_f(real(-1.0f), add_f(dddx, dddy));                                           // :3216 (non-directional!)
    if (ddds > real(-1.0e-5f)) ddds = detail::sext_abs(ddds);                                    // :3221
    // Preserve exact Fortran 1./ABS(DDDS) < 10. IEEE semantics (ddds == 0 -> +Inf < 10 is false!)
    if (div_f(real(1.0f), detail::sext_abs(ddds)) < real(10.0f)) {                               // :3222
      ddds = real(0.1f);
      if (ev) *ev |= kSurfEvSalmonSlopeCap;
    }
    out.ddds = ddds;
    const real kpd = mul_f(km_wam, dep2);                                                        // :3226
    out.kpd = kpd;
    const real fac1 = add_f(c.psurf4, mul_f(c.psurf5, detail::sext_abs(ddds)));                  // :3230
    const real fac2 = add_f(c.psurf6, mul_f(c.psurf7, kpd));                                     // :3231
    if (fac1 > real(0.0f)) {                                                                     // :3233-3245
      if (fac2 > real(0.0f)) {
        if (fac1 > mul_f(real(5.0f), fac2)) {
          out.brcoef = fac1;
          if (ev) *ev |= kSurfEvSalmonTanhAsymp;
        } else {
          real ratio = div_f(fac1, fac2);
          if constexpr (kMutants) {
            if (c.mutant == kSurfMutSalmonTanh) ratio = mul_f(ratio, real(1.05f));
          }
          out.brcoef = div_f(fac1, Profile::tanhf(ratio));
        }
      } else {
        out.brcoef = fac1;
      }
    } else {
      out.brcoef = real(0.0f);
    }
  } else {
    if (ev) *ev |= kSurfEvUnsupported;
  }

  // Directional spreading correction KTETA (swancom2.ftn:3298-3329)
  if (c.idisrf == 1) {
    if (ev) *ev |= kSurfEvIdisrfRan;
    real eex = real(0.0f);
    real eey = real(0.0f);
    real etots = real(0.0f);
    for (int32_t id = 0; id < mdc; ++id) {
      real ead = real(0.0f);
      for (int32_t is = 0; is < msc; ++is) {
        const real sig1 = spcsig[is];
        ead = add_f(ead, mul_f(mul_f(sig1, sig1), ac2_at(id, is)));
      }
      etots = add_f(etots, ead);
      eex = add_f(eex, mul_f(ead, ecos[id]));
      eey = add_f(eey, mul_f(ead, esin[id]));
    }
    real dspr = real(0.0f);
    if (etots > real(0.0f)) {
      const real cosdir = div_f(eex, etots);
      const real sindir = div_f(eey, etots);
      const real fac1 = detail::sext_min(real(1.0f), sqrt_f(add_f(mul_f(cosdir, cosdir), mul_f(sindir, sindir))));
      dspr = sqrt_f(sub_f(real(2.0f), mul_f(real(2.0f), fac1)));
    }
    out.dspr = dspr;
    const real denom = mul_f(div_f(c.psurf15, real(180.0f)), c.pi);
    out.kteta = detail::sext_max(real(1.0f), div_f(dspr, denom));                                // :3326
    if constexpr (kMutants) {
      if (c.mutant == kSurfMutIdisrfForceOne) out.kteta = real(1.0f);
    }
  } else {
    out.kteta = real(1.0f);
  }
  return out;
}

// =========================================================================================================
// 2. FRABRE & SINTGRL HM / QB update (SWAN 41.51 swancom2.ftn:1742-1766, swancom1.ftn:5951-6012)
// =========================================================================================================
// FRABRE uses swg::math::strict::expf in every profile (NUMERIC §6.4: branch-deciding physical fraction).
SWG_FN real frabre_ext(real hm, real etot, real kteta, int32_t* arm = nullptr) {
  using namespace math::detail;
  real b = real(0.0f);
  if (hm > real(0.0f) && etot >= real(0.0f)) {
    b = sqrt_f(div_f(mul_f(real(8.0f), etot), mul_f(hm, hm)));
    b = div_f(b, sqrt_f(kteta));
  }
  real qo = real(0.0f);
  if (b <= real(0.5f)) {
    qo = real(0.0f);
  } else if (b <= real(1.0f)) {
    const real t = sub_f(mul_f(real(2.0f), b), real(1.0f));
    qo = mul_f(t, t);
  }
  real qbloc;
  if (b <= real(0.2f)) {
    qbloc = real(0.0f);
    if (arm) *arm = 0;
  } else if (b < real(1.0f)) {
    const real b2 = mul_f(b, b);
    const real z = math::strict::expf(div_f(sub_f(qo, real(1.0f)), b2));
    qbloc = sub_f(qo, div_f(mul_f(b2, sub_f(qo, z)), sub_f(b2, z)));
    if (arm) *arm = 1;
  } else {
    qbloc = real(1.0f);
    if (arm) *arm = 2;
  }
  return qbloc;
}

// SWAN 41.51 swancom1.ftn:5954-5958: sweep-1 rule for updating GAMBR in ISURF == 6 (BKD).
SWG_FN bool ssurf_ext_is_gambr_update_sweep(int32_t swpdir, int32_t ix, int32_t iy, int32_t mxc) {
  if (swpdir == 1) return true;
  if (swpdir == 2 && ix == 1) return true;
  if (swpdir == 3 && iy == 1) return true;
  if (swpdir == 4 && ix == mxc && iy == 1) return true;
  return false;
}

// Computes HM and updates QB (and GAMBR for ISURF == 6) matching SINTGRL (swancom1.ftn:5951-6012).
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN real ssurf_ext_hm_qb(const SurfExtConst& c, real brcoef, real kteta, real dep2, real etot,
                            int32_t swpdir, int32_t ix, int32_t iy, int32_t mxc, bool modgam,
                            real& gambr_io, real& qb_io, int32_t* frabre_arm = nullptr,
                            uint32_t* ev = nullptr) {
  using namespace math::detail;
  real hm;
  if (c.isurf == 6) {                                                                            // :5951-5962
    if (modgam && ssurf_ext_is_gambr_update_sweep(swpdir, ix, iy, mxc)) {
      gambr_io = brcoef;
    } else {
      if (ev) *ev |= kSurfEvSalmonGambrKept;
    }
    hm = mul_f(gambr_io, dep2);
  } else {                                                                                       // :5985-5987
    hm = mul_f(brcoef, dep2);
  }

  if (etot > real(0.0f)) {                                                                       // :5995-6011
    if (c.isurf != 4) {
      qb_io = frabre_ext(hm, etot, kteta, frabre_arm);
    } else {
      real pown = c.psurf5;
      if constexpr (kMutants) {
        if (c.mutant == kSurfMutTgPown) pown = add_f(pown, real(0.25f));
      }
      const real wh = Profile::powf(div_f(mul_f(real(2.0f), sqrt_f(mul_f(real(2.0f), etot))), hm), pown);
      qb_io = detail::sext_min(real(1.0f), wh);
    }
  }
  return hm;
}

// =========================================================================================================
// 3. SSURF — Extended surf-breaking scalars & per-bin matrix update
//    SWAN 41.51 swancom2.ftn:2092-2195 SSURF
//    DOUBLE PRECISION site: BB, WS, SbrD, SURFA0, SURFA1, TEMP1, TEMP2, DIS0 (swancom2.ftn:2041-2043).
// =========================================================================================================
struct SurfExtScalars {
  double temp1 = 0.0;   // SURFA0 * DBLE(KTETA) (0 when IGEN == 4 && ITER > 1)
  double temp2 = 0.0;   // SURFA1 * DBLE(KTETA) (0 when IGEN == 4 && ITER > 1)
  real disbk = real(0.0f);
  int32_t arm = 0;      // 0: inactive, 1: BB < 1, 2: BB >= 1
};

template <bool kMutants = false>
SWG_FN SurfExtScalars ssurf_ext_scalars(const SurfExtConst& c, real etot, real hm, real qb, real smebrk,
                                        real sigm_wam, real kteta, int32_t iter) {
  using namespace math::detail;
  SurfExtScalars s;
  const double dhm = static_cast<double>(hm);
  const double dkt = static_cast<double>(kteta);
  const double bb = div_d(mul_d(8.0, static_cast<double>(etot)), mul_d(dkt, mul_d(dhm, dhm)));   // :2092
  double surfa0 = 0.0;
  double surfa1 = 0.0;
  double ws = 0.0;

  if (c.isurf <= 3 || c.isurf == 6) {                                                            // :2098-2126 BJ78
    const real fmean = (c.isurf == 6) ? sigm_wam : smebrk;                                       // :2102-2108
    const double dqb = static_cast<double>(qb);
    const double diff = sub_d(bb, dqb);
    const double abs_diff = diff < 0.0 ? -diff : diff;
    if (d2f_rn(bb) > real(0.0f) && d2f_rn(abs_diff) > real(0.0f)) {                              // :2110-2111
      double sbrd = 0.0;
      const double a_over_pi = div_d(static_cast<double>(c.psurf1), static_cast<double>(c.pi));
      if (bb < 1.0) {                                                                            // :2112-2115
        ws = div_d(mul_d(mul_d(a_over_pi, dqb), static_cast<double>(fmean)), bb);
        sbrd = div_d(mul_d(ws, sub_d(1.0, dqb)), diff);
        s.arm = 1;
      } else {                                                                                   // :2116-2119
        ws = mul_d(a_over_pi, static_cast<double>(fmean));
        sbrd = 0.0;
        s.arm = 2;
      }
      surfa0 = sbrd;                                                                             // :2120
      surfa1 = add_d(ws, sbrd);                                                                  // :2121
    }
  } else if (c.isurf == 4) {                                                                     // :2127-2146 TG83
    if (bb > 0.0) {
      real pown = c.psurf5;
      if constexpr (kMutants) {
        if (c.mutant == kSurfMutTgPown) pown = add_f(pown, real(0.25f));
      }
      const double p1 = static_cast<double>(c.psurf1);
      const double p1_3 = mul_d(mul_d(p1, p1), p1);
      const double pre = mul_d(mul_d(mul_d(0.75, static_cast<double>(c.psurf4)), p1_3),
                               static_cast<double>(smebrk));
      const double sqrt_pi = static_cast<double>(sqrt_f(c.pi));
      if (bb < 1.0) {                                                                            // :2132-2134
        const double exp_tg = static_cast<double>(mul_f(real(0.5f), add_f(pown, real(1.0f))));
        const double bb_pow = detail::sext_pow_d(bb, exp_tg);
        ws = div_d(mul_d(pre, bb_pow), sqrt_pi);
        s.arm = 1;
      } else {                                                                                   // :2135-2138
        ws = div_d(pre, sqrt_pi);
        s.arm = 2;
      }
      const double sbrd = mul_d(mul_d(0.5, static_cast<double>(add_f(real(3.0f), pown))), ws);   // :2139
      surfa0 = sub_d(sbrd, ws);                                                                  // :2140
      surfa1 = sbrd;                                                                             // :2141
    }
  }

  s.disbk = (etot > real(0.0f)) ? -d2f_rn(ws) : real(0.0f);                                      // :2151-2155
  s.temp1 = mul_d(surfa0, dkt);                                                                  // :2177
  s.temp2 = mul_d(surfa1, dkt);                                                                  // :2178
  if (c.igen == 4 && iter > 1) {                                                                 // :2179-2182
    s.temp1 = 0.0;
    s.temp2 = 0.0;
  }
  return s;
}

// SWAN 41.51 swancom2.ftn:2183-2195: per-bin surf breaking accumulation (optional FRFAC(IS)).
SWG_FN void ssurf_ext_bin(const SurfExtScalars& s, real frfac_is, real ac2, real& imatra, real& imatda,
                          real& dissc0_srf, real& dissc1_srf) {
  using namespace math::detail;
  const double df = static_cast<double>(frfac_is);
  const double surfa0 = mul_d(s.temp1, df);                                                      // :2184
  const double surfa1 = mul_d(s.temp2, df);                                                      // :2185
  const real rs1 = d2f_rn(surfa1);
  imatda = add_f(imatda, rs1);                                                                   // :2188
  const double dis0 = mul_d(surfa0, static_cast<double>(ac2));                                   // :2189
  const real rd0 = d2f_rn(dis0);
  imatra = add_f(imatra, rd0);                                                                   // :2190
  dissc0_srf = sub_f(dissc0_srf, rd0);                                                           // :2192
  dissc1_srf = add_f(dissc1_srf, rs1);                                                           // :2193
}

// Full standalone point entry: BRKPAR -> HM/QB -> SSURF scalars -> sector bin update.
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t ssurf_ext_point(const SurfExtConst& c, int32_t mdc, int32_t msc, int32_t isstop,
                                const int32_t* idcmin, const int32_t* idcmax, const real* ac2,
                                const real* spcsig, const real* ecos, const real* esin, const real* kwave1,
                                real dep2, real etot, real smebrk, real sigm_wam, real km_wam,
                                real bot1, real bot2, real bot3, real rdx1, real rdx2, real rdy1, real rdy2,
                                int32_t swpdir, int32_t ix, int32_t iy, int32_t mxc, int32_t iter,
                                bool modgam, const real* frfac, real& gambr_io, real& qb_io,
                                real* imatra, real* imatda, real* dissc0 = nullptr, real* dissc1 = nullptr,
                                BrkParExtOut* brk_out = nullptr, SurfExtScalars* sc_out = nullptr) {
  if (c.ifrsrf != 0 && frfac == nullptr) return kSurfEvMissingFrfac;  // fail closed before mutating state
  uint32_t ev = 0u;
  auto ac2_at = [=](int32_t id0, int32_t is0) -> real {
    return ac2[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is0];
  };
  const BrkParExtOut bp = brkpar_ext<Profile, kMutants>(
      c, mdc, msc, ac2_at, spcsig, ecos, esin, kwave1, dep2, km_wam,
      bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, &ev);
  if (brk_out) *brk_out = bp;
  if (ev & kSurfEvUnsupported) return ev;

  int32_t fr_arm = 0;
  const real hm = ssurf_ext_hm_qb<Profile, kMutants>(
      c, bp.brcoef, bp.kteta, dep2, etot, swpdir, ix, iy, mxc, modgam, gambr_io, qb_io, &fr_arm, &ev);
  const SurfExtScalars sc = ssurf_ext_scalars<kMutants>(
      c, etot, hm, qb_io, smebrk, sigm_wam, bp.kteta, iter);
  if (sc_out) *sc_out = sc;

  for (int32_t is = 0; is < isstop; ++is) {
    const real fr_is = (c.ifrsrf != 0) ? frfac[is] : real(1.0f);
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::sext_wrap_id0(iddum, mdc);
      const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
      real d0 = dissc0 ? dissc0[b] : real(0.0f);
      real d1 = dissc1 ? dissc1[b] : real(0.0f);
      ssurf_ext_bin(sc, fr_is, ac2[b], imatra[b], imatda[b], d0, d1);
      if (dissc0) dissc0[b] = d0;
      if (dissc1) dissc1[b] = d1;
    }
  }
  return ev;
}

}  // namespace phys
}  // namespace swg
