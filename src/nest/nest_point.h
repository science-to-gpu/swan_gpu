// Parent → nest boundary spectra (SWAN NESTOUT), single-source point functions (cpu + cuda).
//
// One output location of the nest perimeter = one point task. The static geometry (which corners,
// which weights) is built once on the host by nest_handoff.cpp with SWAN's own float arithmetic; the
// functions here evaluate everything that depends on the parent state (AC2) and depth (COMPDA JDP2),
// so a new parent state, a tide or a bathymetry update reuse the same plan.
//
// Provenance (SWAN 41.51, NESTOUT request = RTYPE 'SPRC', swanpre2.ftn:2010):
//   SWOUTP   swanout1.ftn:19-523     request loop: SWOEXC → SWOEXD (depth via SWIPOL) → SWSPEC
//   SWIPOL   swanout1.ftn:2944-3046  depth at the output location (REAL*8 weights)
//   SWSPEC   swanout2.ftn:1719-2079  NODATA when DEP <= 0 or EQREAL(DEP, OVEXCV(4))
//   SWCMSP   swanout2.ftn:2082-2418  range test, ECLL = OFAC*ACLL*SPCSIG (OTYPE=2: relative freq.)
//   SWOINA   swanout1.ftn:4943-5148  bilinear action density, dry corner → exception
//   WRSPEC   swanser.ftn:5448-5579   EFAC, ZERO/FACTOR, NINT(ACLOC/EFAC)
// Operation order and literal kinds follow the Fortran (default REAL = float, SWIPOL weights REAL*8).
#pragma once
#include <cstdint>

#include "core/fn.h"

namespace swg {
namespace nest {

// per-location status, the three spectrum headings SWAN writes (and RESPEC reads)
enum : int32_t { kFactor = 0, kZero = 1, kNoData = 2 };

// Static part of one output location. Corner indices are 0-based compressed point indices
// (KGRPNT - 1); every index is in [0, MCGRD) (checked by the plan builder).
struct PlanPoint {
  // SWIPOL swanout1.ftn:2944-3046 (depth DEP at the output location)
  int32_t ip_static_exc;  // FOUTP = EXCVAL whatever the depths (XC/YC <= -0.5 or OUTSID by range)
  int32_t ip_indx[4];     // INDX(JC) - 1
  int32_t ip_chk[4];      // corner takes the dry test DEP2(INDX).LE.DEPMIN (WW >= 0.01 and INDX > 1)
  int32_t pad0;
  double ip_ww[4];        // WW(JC) (REAL*8) after the static zeroing (WW < 0.01, INDX <= 1)
  double ip_sumww;        // SUM(WW(1:4))
  // SWCMSP range test + SWOINA swanout1.ftn:4943-5148
  int32_t sp_static_nodata;  // SWCMSP GOTO 800 (outside the grid) or SWOINA SUMWW <= 0.01
  int32_t sp_indx[4];
  int32_t sp_chk[4];
  float sp_ww[4];            // WW(JC) after the static zeroing
  float sp_sumww;            // SUM(WW(1:4))
  int32_t pad1;
};

// Scalars of the extraction (SWAN module variables at SWOUTP time).
struct ExtractScalars {
  float depmin;    // DEPMIN (SWCOMM3)
  float ovexcv4;   // OVEXCV(4), depth exception value (swanmain.ftn:1959, default -99.)
  float ofac;      // OFAC: 1. or RHO*GRAV when INRHOG=1 (swanout2.ftn:1964-1968)
  float pow10dec;  // 10.**(-DEC_SPEC) as libgcc __powisf2 computes it (swanser.ftn:5568)
  float pi;        // PI (SWCOMM3)
  int32_t mdc, msc;
  int32_t pad;
};

// LOGICAL FUNCTION EQREAL ocpmix.ftn:1959-2081: true when |a-b| <= TINY (and for NaN)
SWG_FN bool eqreal(float a, float b) {
  const float d = (a - b) < 0.0f ? -(a - b) : (a - b);
  float eps = 1.1920929e-07f * d;  // EPSILON(REAL1)*ABS(REAL1-REAL2)
  if (eps == 0.0f) eps = 1.17549435e-38f;
  if (d > 1.17549435e-38f) return d < eps;
  return true;
}

// Status of one location from the depths; kFactor here means "spectrum is computed" (ZERO is decided
// by WRSPEC after the maximum). *dep_out = DEP as SWOEXD/SWIPOL computed it.
SWG_FN int32_t point_status(const PlanPoint& p, const float* dep2, const ExtractScalars& s, float* dep_out) {
  // SWIPOL swanout1.ftn:2990-3036
  float dep;
  if (p.ip_static_exc) {
    dep = s.ovexcv4;
  } else {
    bool outsid = false;
    for (int jc = 0; jc < 4; ++jc) {
#if SWG_NEST_MUTANT == 3
      // MUTANT 3: dry-point mask dropped
#else
      if (p.ip_chk[jc] && dep2[p.ip_indx[jc]] <= s.depmin) outsid = true;  // swanout1.ftn:3016
#endif
    }
    if (outsid) {
      dep = s.ovexcv4;
    } else if (p.ip_sumww > static_cast<double>(0.1f)) {  // SUMWW.GT.0.1 (REAL literal) swanout1.ftn:3028
      double sum = 0.0;                                   // SUM(WW*FINP(INDX)) in REAL*8, JC = 1..4
      for (int jc = 0; jc < 4; ++jc) sum = sum + p.ip_ww[jc] * static_cast<double>(dep2[p.ip_indx[jc]]);
      dep = static_cast<float>(sum / p.ip_sumww);
    } else {
      dep = s.ovexcv4;
    }
  }
  *dep_out = dep;
  // SWSPEC swanout2.ftn:2009-2014
  if (dep <= 0.0f || eqreal(dep, s.ovexcv4)) return kNoData;
  // SWCMSP swanout2.ftn:2251-2262 (DEP.LE.0 already excluded), SWOINA EXCPT swanout1.ftn:5101-5124
  if (p.sp_static_nodata) return kNoData;
  for (int jc = 0; jc < 4; ++jc) {
#if SWG_NEST_MUTANT != 3
    if (p.sp_chk[jc] && dep2[p.sp_indx[jc]] <= s.depmin) return kNoData;  // swanout1.ftn:5106
#endif
  }
  return kFactor;
}

// ECLL of bin b = ID + IS*MDC (0-based, ACLOC(ID,ISIGM) order): SWOINA bilinear sum, SWCMSP scaling.
// ac2 = AC2(MDC,MSC,MCGRD) of ONE case; sig = SPCSIG(IS).
SWG_FN float bin_energy(const PlanPoint& p, const float* ac2, int64_t nbin, int64_t b, float sig, float ofac) {
  float acl = 0.0f;  // ACLOC = 0. swanout1.ftn:5076
  for (int jc = 0; jc < 4; ++jc) {
#if SWG_NEST_MUTANT == 1
    // MUTANT 1: wrong bilinear weight (corners 2 and 3 swapped)
    const int kc = jc == 1 ? 2 : (jc == 2 ? 1 : jc);
    if (p.sp_ww[kc] > 1.e-6f) acl = acl + p.sp_ww[kc] * ac2[static_cast<int64_t>(p.sp_indx[jc]) * nbin + b];
#else
    if (p.sp_ww[jc] > 1.e-6f) acl = acl + p.sp_ww[jc] * ac2[static_cast<int64_t>(p.sp_indx[jc]) * nbin + b];
#endif
  }
  if (p.sp_sumww < 0.999999f) acl = acl / p.sp_sumww;  // swanout1.ftn:5117-5122
  return ofac * acl * sig;                              // ECLL = OFAC * ACLL * SPCSIG(ISIGM) swanout2.ftn:2276
}

// WRSPEC swanser.ftn:5555-5561: contribution of one value to the maximum EFAC
SWG_FN float efac_term(float a) { return a >= 0.0f ? a : 10.0f * (a < 0.0f ? -a : a); }

// WRSPEC swanser.ftn:5568: EFAC = 1.01 * EFAC * 10.**(-DEC_SPEC)
SWG_FN float efac_scale(float efac_max, const ExtractScalars& s) { return 1.01f * efac_max * s.pow10dec; }

// WRSPEC swanser.ftn:5571: the FACTOR written to the file, EFAC * 2. * PI**2 / 180.
SWG_FN float factor_out(float efac, const ExtractScalars& s) { return efac * 2.0f * (s.pi * s.pi) / 180.0f; }

// WRSPEC swanser.ftn:5575: NINT(ACLOC(ID,IS)/EFAC) — gfortran lowers NINT to lroundf (round half away
// from zero); the integer is written with I4 and RESPEC reads it back as REAL, so the file-equivalent
// value is the rounded quotient as a float with -0 normalised to +0 (|q| <= 9901 by construction).
SWG_FN float quantize(float ecll, float efac) {
  const float r = ::roundf(ecll / efac);
  return r == 0.0f ? 0.0f : r;
}

// Position of value (ID, IS) in a location's [MSC][MDC] table (file row = IS, column = ID).
SWG_FN int64_t value_index(int64_t id, int64_t is, int64_t mdc, int64_t msc) {
#if SWG_NEST_MUTANT == 2
  (void)mdc;
  return is + id * msc;  // MUTANT 2: frequency/direction index swap
#else
  (void)msc;
  return id + is * mdc;
#endif
}

}  // namespace nest
}  // namespace swg
