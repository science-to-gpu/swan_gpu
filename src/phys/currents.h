// Ambient currents (ICUR = 1, `INPGRID CURRENT` + `READINP CURRENT`) of the structured scheme: point-level physics.
//
// Provenance (every function below cites its own lines):
//   SWAN 41.51 swancom5.ftn:852-1126    SPROXY  CAX = CGO*ECOS (+ UX2(KCGRD(IC))), CAY = CGO*ESIN (+ UY2(KCGRD(IC)))
//   SWAN 41.51 swancom5.ftn:229-851     SWPSEL  ICUR > 0: ANYBIN decided per frequency (562-578); IDTOT < 3 widened to 3
//                                               (707-714); ISSTOP >= MIN(4,MSC) (728); blocking diagnostics (752-790)
//   SWAN 41.51 swancom5.ftn:1127-1760   SPROSD  current gradients DUXDX..DUYDY (1491-1516), CAST1..CAST5, Csigma
//                                               CAS (1615-1619) and Ctheta CAD (1621-1624) with currents
//   SWAN 41.51 swancom5.ftn:1761-1929   DSPHER  CAD -= (CAX*ECOS + CAY*ESIN)*ECOS*TANLAT/REARTH, CAX INCLUDING the current
//   SWAN 41.51 swancom5.ftn:3068-3383   STRSSI  implicit frequency-space (sigma) transport, PNUMS(8) = 1 (default)
//   SWAN 41.51 swancom1.ftn:5439-5450   ACTION  STRSSI only for (DYNDEP .OR. ICUR = 1) .AND. ITFRE /= 0
//   SWAN 41.51 swancom3.ftn:791-812     WINDP1  relative wind RWX = AWX - UX2, RWY = AWY - UY2; WIND10; THETAW
//   SWAN 41.51 swancom2.ftn:517-541     SBOT    IBOT = 2 (Collins) .AND. ICUR = 1 .AND. PBOT(1) > 0: current term
//   SWAN 41.51 swanpre1.ftn:4862-4866   SPCDIR(ID,4..6) = COSCOS, SINCOS, SINSIN (passed to SPROSD as COSCOS = SPCDIR(1,4),
//                                               SINSIN = SPCDIR(1,6), SINCOS = SPCDIR(1,5): swancom1.ftn:3388)
//
// Precision: everything is default REAL (no SWAN DOUBLE site is involved). Transcendentals are host-frozen with the
// oracle's libm (ADR-0002 §4 / phys/swind.h pattern): SINH(2*KD1) of SPROSD is the existing DepthEpoch table
// (math/frozen_tables.h build_sprosd_sinh2kd_table), (SPCSIG/SINH(KD))**2 of SBOT the existing SBOT table, and
// ATAN2/MOD of the relative wind are evaluated on the host per point (ForcingEpoch: invalidated by UX2/UY2).
// Every device expression keeps the Fortran evaluation order (left to right, parentheses honoured, x**2 = x*x,
// no contraction: -ffp-contract=off / --fmad=false).
//
// Not covered here — integration debt, fail closed in the case admission (never guessed):
//   * the solver change of ICUR = 1: STRSSI fills IMAT5L/IMAT6U, so the per-point system is solved by the SIP solver
//     (swancom1.ftn:3678-3690, 4027-4033) instead of the tridiagonal SOLMAT, and SOLMAT's ANYBIN reset runs for every
//     point (swancom1.ftn:6204-6215, ICUR = 1 .OR. .NOT.FULCIR);
//   * triads skipped in iteration 1 with currents (swancom1.ftn:7554 `ICUR.EQ.0 .OR. ITER.GT.1`);
//   * IWCCUR = 1 whitecapping current term (swancom2.ftn:2596-2600), IQCM /= 0 (QC model), IDIFFR = 1 (diffraction),
//     PNUMS(29) frequency-dependent refraction limiter (powf), STRSSB (PNUMS(8) = 2), NSTATC = 1 with DYNDEP (CAST2).
//   * SPROSD writes CAS/CAD only for IDDUM = IDDLOW-1 .. IDDTOP+1 (swancom5.ftn:1585): the other directions keep the
//     values of the previous task (ORACLE_QUIRKS Q3 pattern). The functions below are per (ID, IS) and the caller must
//     prove that no stale slot is read (the existing kWCanaryQ3Cad canary pattern of phys/spherical.h).
#pragma once
#include <cmath>
#include <cstdint>

#include "core/fn.h"
#include "phys/curvilinear.h"

namespace swg {
namespace phys {

// ---- SPROXY ------------------------------------------------------------------------------------------------------
// SWAN 41.51 swancom5.ftn:1072-1073 then 1093-1094 SPROXY (IDIFFR = 0): two Fortran statements, two roundings.
//   CAX(ID,IS,IC) = CGO(IS,IC) * ECOS(ID);   CAX(ID,IS,IC) = CAX(ID,IS,IC) + UX2(KCGRD(IC))
SWG_FN real curr_cax(real cgo, real ecos, real ux) {
  const real c = cgo * ecos;
  return c + ux;
}
SWG_FN real curr_cay(real cgo, real esin, real uy) {
  const real c = cgo * esin;
  return c + uy;
}

// ---- SWPSEL (ICUR = 1) -------------------------------------------------------------------------------------------
// SWAN 41.51 swancom5.ftn:562-566 SWPSEL: with ICUR > 0 every (ID, IS) is decided from its own CAX/CAY(ID,IS,1)
// (the current makes the sweep sector frequency dependent; with ICUR = 0 only IS = 1 is evaluated, line 576).
SWG_FN bool curr_anybin(real cgo1, real ecos, real esin, real ux1, real uy1, const CurvMetric& m) {
  return curv_in_sweep(curr_cax(cgo1, ecos, ux1), curr_cay(cgo1, esin, uy1), m);
}

// SWAN 41.51 swancom5.ftn:704-718 SWPSEL (IDDLOW /= 9999 branch, ICUR = 1): a direction range narrower than three bins
// is widened so that SPROSD/STRSD see a centred stencil. Returns the (possibly widened) IDTOT; iddlow/iddtop updated.
SWG_FN int32_t curr_widen_dirs(int32_t* iddlow, int32_t* iddtop) {
  int32_t idtot = (*iddtop - *iddlow) + 1;  // swancom5.ftn:707
  if (idtot < 3) {                          // swancom5.ftn:709
    *iddtop = *iddtop + 1;                  // swancom5.ftn:710
    if (idtot == 1) *iddlow = *iddlow - 1;  // swancom5.ftn:711
    idtot = 3;                              // swancom5.ftn:712
  }
  return idtot;
}

// SWAN 41.51 swancom5.ftn:728 SWPSEL: ISSTOP = MAX(MIN(4,MSC),ISSTOP) with currents (the four lowest frequencies are
// always part of the frequency solve; ISSLOW = 1 was set on line 726).
SWG_FN int32_t curr_isstop(int32_t isstop, int32_t msc) {
  const int32_t lo = msc < 4 ? msc : 4;
  return isstop > lo ? isstop : lo;
}

// ---- SPROSD (ICUR = 1, IQCM = 0, IDIFFR = 0) --------------------------------------------------------------------
// Point-level terms of SPROSD (independent of IS and ID).
struct CurrSprosdPoint {
  real dhdx, dhdy;                        // depth gradient (centred)
  real duxdx, duxdy, duydx, duydy;        // current gradients (centred)
  real cast2, cast3, cast4;               // CAST2 = 0 (stationary or .NOT.DYNDEP), CAST3 = UX*DHDX, CAST4 = UY*DHDY
};

// SWAN 41.51 swancom5.ftn:1486-1516 (and 1543-1546 CAST2 = 0 for NSTATC = 0 .OR. .NOT.DYNDEP) SPROSD.
//   dloc[0..4] = DEP2(KCG1..KCG5); ux/uy[0..4] = UX2/UY2(KCG1..KCG5); cur_on = (ICUR = 1 .AND. IQCM = 0).
// The DEP1 <= DEPMIN guard of the five points (swancom5.ftn:1422-1435: CAD = CAS = 0, GOTO 900) is the caller's
// (it is the same `cadzero` flag the transport kernels already carry).
SWG_FN CurrSprosdPoint curr_sprosd_point(const CurvMetric& m, const real dloc[5], const real ux[5], const real uy[5], bool cur_on) {
  CurrSprosdPoint p;
  p.dhdx = curv_ddx(m, dloc[1], dloc[2], dloc[3], dloc[4]);  // swancom5.ftn:1486
  p.dhdy = curv_ddy(m, dloc[1], dloc[2], dloc[3], dloc[4]);  // swancom5.ftn:1489
  if (cur_on) {                                              // swancom5.ftn:1491
    p.duxdx = curv_ddx(m, ux[1], ux[2], ux[3], ux[4]);       // swancom5.ftn:1496-1497
    p.duxdy = curv_ddy(m, ux[1], ux[2], ux[3], ux[4]);       // swancom5.ftn:1501-1502
    p.duydx = curv_ddx(m, uy[1], uy[2], uy[3], uy[4]);       // swancom5.ftn:1506-1507
    p.duydy = curv_ddy(m, uy[1], uy[2], uy[3], uy[4]);       // swancom5.ftn:1511-1512
    p.cast3 = ux[0] * p.dhdx;                                // swancom5.ftn:1514
    p.cast4 = uy[0] * p.dhdy;                                // swancom5.ftn:1515
  } else {
    p.duxdx = real(0);
    p.duxdy = real(0);
    p.duydx = real(0);
    p.duydy = real(0);
    p.cast3 = real(0);
    p.cast4 = real(0);
  }
  p.cast2 = real(0);  // swancom5.ftn:1545 (NSTATC = 0 .OR. .NOT.DYNDEP; the DYNDEP branch 1548 is refused)
  return p;
}

// Frequency-level terms of SPROSD (one IS).
struct CurrSprosdFreq {
  real dcdx, dcdy;    // phase-speed gradient (PNUMS(32) = 1, default)
  real coef;          // SPCSIG / SINH(2*KD1)
  real cast1, cast5;  // KWAVE(IS,1)*COEF, CGO(IS,1)*KWAVE(IS,1)
  real cg_over_c;     // CGLOC1/CLOC1 (the parenthesised factor of CAD_TMP, line 1593)
};

// SWAN 41.51 swancom5.ftn:1553-1581 SPROSD, one IS. kw[0..4] = KWAVE(IS,1..5); cgo1 = CGO(IS,1);
// vlsinh = SINH(2.*MIN(KWAVE(IS,1)*DLOC1, 30.)) from the host-frozen table (swancom5.ftn:1576-1578).
SWG_FN CurrSprosdFreq curr_sprosd_freq(const CurvMetric& m, real spcsig, const real kw[5], real cgo1, real vlsinh) {
  CurrSprosdFreq f;
  const real cloc1 = spcsig / kw[0];  // swancom5.ftn:1561
  const real cloc2 = spcsig / kw[1];  // swancom5.ftn:1562
  const real cloc3 = spcsig / kw[2];  // swancom5.ftn:1563
  const real cloc4 = spcsig / kw[3];  // swancom5.ftn:1564
  const real cloc5 = spcsig / kw[4];  // swancom5.ftn:1565
  f.dcdx = curv_ddx(m, cloc2, cloc3, cloc4, cloc5);  // swancom5.ftn:1571
  f.dcdy = curv_ddy(m, cloc2, cloc3, cloc4, cloc5);  // swancom5.ftn:1572
  f.coef = spcsig / vlsinh;                          // swancom5.ftn:1579
  f.cast1 = kw[0] * f.coef;                          // swancom5.ftn:1580
  f.cast5 = cgo1 * kw[0];                            // swancom5.ftn:1581
  f.cg_over_c = cgo1 / cloc1;                        // swancom5.ftn:1593 (CGLOC1/CLOC1)
  return f;
}

// SWAN 41.51 swancom5.ftn:1593 SPROSD, PNUMS(32) = 1: CAD_TMP = (CGLOC1/CLOC1)*(ESIN(ID)*DCDX - ECOS(ID)*DCDY)
SWG_FN real curr_cad_tmp(const CurrSprosdFreq& f, real ecos, real esin) { return f.cg_over_c * (esin * f.dcdx - ecos * f.dcdy); }

// SWAN 41.51 swancom5.ftn:1615-1619 SPROSD, ICUR /= 0, IDIFFR = 0 (Csigma):
//   CAS = CAST1*(CAST2+CAST3+CAST4) - CAST5*(COSCOS*DUXDX + SINCOS*(DUXDY+DUYDX) + SINSIN*DUYDY)
SWG_FN real curr_cas(const CurrSprosdPoint& p, const CurrSprosdFreq& f, real coscos, real sincos, real sinsin) {
  const real s234 = (p.cast2 + p.cast3) + p.cast4;
  const real shear = (coscos * p.duxdx + sincos * (p.duxdy + p.duydx)) + sinsin * p.duydy;
  return f.cast1 * s234 - f.cast5 * shear;
}

// SWAN 41.51 swancom5.ftn:1621-1624 SPROSD, ICUR /= 0, IDIFFR = 0 (Ctheta):
//   CAD = CAD_TMP + SINCOS*(DUXDX-DUYDY) + SINSIN*DUYDX - COSCOS*DUXDY
SWG_FN real curr_cad(const CurrSprosdPoint& p, real cad_tmp, real coscos, real sincos, real sinsin) {
  return ((cad_tmp + sincos * (p.duxdx - p.duydy)) + sinsin * p.duydx) - coscos * p.duxdy;
}

// SWAN 41.51 swancom5.ftn:1603-1604 SPROSD, ICUR = 0 control (stationary: CAST2 = 0, so CAS = CAST1*0):
SWG_FN real curr_cas_nocur(const CurrSprosdPoint& p, const CurrSprosdFreq& f) { return f.cast1 * p.cast2; }

// SWAN 41.51 swancom5.ftn:1680-1702 SPROSD Csigma CFL limiter (PNUMS(33) = 1; default off), non-IEM branch:
//   FAC2 = ALPHA*FRINTF*SPCSIG(IS); FAC = FAC2*(|(RDX1+RDX2)*CAX| + |(RDY1+RDY2)*CAY|);
//   IF (|CAS| > FAC) CAS = CAS*FAC/|CAS|
SWG_FN real curr_cas_cfl(real cas, real alpha, real frintf, real spcsig, const CurvMetric& m, real cax, real cay) {
  const real fac2 = alpha * frintf * spcsig;
  const real fac = fac2 * curv_cfl_weight(m, cax, cay);
  const real acas = cas < real(0) ? -cas : cas;
  return acas > fac ? cas * fac / acas : cas;
}

// SWAN 41.51 swancom5.ftn:1915-1921 DSPHER: CAD -= (CAX*ECOS + CAY*ESIN)*CTTMP, with CAX/CAY of SPROXY INCLUDING the
// current (curr_cax/curr_cay); CTTMP = ECOS*TANLAT/REARTH (phys/spherical.h sph_cttmp).
SWG_FN real curr_dspher(real cad, real cax, real cay, real ecos, real esin, real cttmp) {
  return cad - (cax * ecos + cay * esin) * cttmp;
}

// ---- STRSSI (implicit sigma-space transport, PNUMS(8) = 1) -------------------------------------------------------
// Inputs of one (ID, IS) of STRSSI. is1/ism: IS = 1 / IS = MSC. c1,c2,c3 = CAS(ID,IS-1..IS+1,1) (c1 = 0 for IS = 1,
// c3 = c2 for IS = MSC, as STRSSI sets them); bin1/bin3 = ANYBIN(ID,IS-1/IS+1) (.FALSE. outside); a1/a3 = AC2 of the
// neighbour bins when they are NOT solved in this sweep (else 0); ds, s1, s3 as set on swancom5.ftn:3255-3287.
struct CurrSsiIn {
  bool is1, ism;
  real c1, c2, c3;
  bool bin1, bin3;
  real a1, a3;
  real ds, s1, s3;
  real pnums7;  // PNUMS(7) = 0.5 (swanmain.ftn:1496)
};
// Matrix entries of the same (ID, IS), updated in place in the Fortran order (IMAT5L before IMATDA etc. per line).
struct CurrSsiRow {
  real* imat5l;
  real* imatda;
  real* imat6u;
  real* imatra;
  real* trac0;  // TRAC0(ID,IS,3) or nullptr (transport diagnostics, swancom5.ftn:3349)
  real* trac1;  // TRAC1(ID,IS,3) or nullptr (swancom5.ftn:3350)
};

// SWAN 41.51 swancom5.ftn:3290-3350 STRSSI, loop body for one (ID, IS).
SWG_FN void curr_strssi(const CurrSsiIn& in, const CurrSsiRow& r) {
  const real pnh = real(1.) / (real(2.) * in.ds);  // swancom5.ftn:3290
  const real pn1 = (real(1.) - in.pnums7) * pnh;   // swancom5.ftn:3291
  const real pn2 = (real(1.) + in.pnums7) * pnh;   // swancom5.ftn:3292
  const real eps = real(1.E-8);
  real pcd1, pcd2, pcd3;
  // lower face (IS-1/2), swancom5.ftn:3296-3305
  if (in.c1 > eps && in.c2 > eps) {
    pcd1 = pn2 * in.c1;
    pcd2 = pn1 * in.c2;
  } else if (in.c1 < -eps && in.c2 < -eps) {
    pcd1 = pn1 * in.c1;
    pcd2 = pn2 * in.c2;
  } else {
    pcd1 = pnh * in.c1;
    pcd2 = pnh * in.c2;
  }
  real rhs12 = real(0.);  // swancom5.ftn:3307
  real tc12 = real(0.);   // swancom5.ftn:3308
  real diag12;
  if (in.is1 && in.c2 < real(0.)) {  // swancom5.ftn:3309
    diag12 = -pcd1 - pcd2;           // swancom5.ftn:3311
  } else {
    diag12 = -pcd2;  // swancom5.ftn:3313
    if (in.bin1) {
      *r.imat5l = *r.imat5l - pcd1;  // swancom5.ftn:3315
    } else {
      rhs12 = pcd1 * in.a1;  // swancom5.ftn:3317
      tc12 = rhs12 * in.s1;  // swancom5.ftn:3318
    }
  }
  // upper face (IS+1/2), swancom5.ftn:3322-3331
  if (in.c2 > eps && in.c3 > eps) {
    pcd2 = pn2 * in.c2;
    pcd3 = pn1 * in.c3;
  } else if (in.c2 < -eps && in.c3 < -eps) {
    pcd2 = pn1 * in.c2;
    pcd3 = pn2 * in.c3;
  } else {
    pcd2 = pnh * in.c2;
    pcd3 = pnh * in.c3;
  }
  real rhs23 = real(0.);  // swancom5.ftn:3333
  real tc23 = real(0.);   // swancom5.ftn:3334
  real diag23;
  if (in.ism && in.c2 > real(0.)) {  // swancom5.ftn:3335
    diag23 = pcd2 + pcd3;            // swancom5.ftn:3337
  } else {
    diag23 = pcd2;  // swancom5.ftn:3339
    if (in.bin3) {
      *r.imat6u = *r.imat6u + pcd3;  // swancom5.ftn:3341
    } else {
      rhs23 = -(pcd3 * in.a3);  // swancom5.ftn:3343 (Fortran: unary minus binds weaker than *)
      tc23 = rhs23 * in.s3;   // swancom5.ftn:3344
    }
  }
  *r.imatda = (*r.imatda + diag12) + diag23;  // swancom5.ftn:3347
  *r.imatra = (*r.imatra + rhs12) + rhs23;    // swancom5.ftn:3348
  if (r.trac0) *r.trac0 = (*r.trac0 - tc12) - tc23;    // swancom5.ftn:3349
  if (r.trac1) *r.trac1 = (*r.trac1 + diag12) + diag23;  // swancom5.ftn:3350
}

// SWAN 41.51 swancom5.ftn:3255-3287 STRSSI: DS, S1, S3 of one IS (0-based is, msc bins, spcsig[0..msc-1]).
SWG_FN void curr_strssi_ds(int32_t is, int32_t msc, const real* spcsig, real* ds, real* s1, real* s3) {
  if (is == 0) {
    *ds = spcsig[is + 1] - spcsig[is];  // swancom5.ftn:3265
    *s1 = real(0.);
    *s3 = spcsig[is + 1];
  } else if (is == msc - 1) {
    *ds = spcsig[is] - spcsig[is - 1];  // swancom5.ftn:3275
    *s1 = spcsig[is - 1];
    *s3 = real(0.);
  } else {
    *ds = real(0.5) * (spcsig[is + 1] - spcsig[is - 1]);  // swancom5.ftn:3285
    *s1 = spcsig[is - 1];
    *s3 = spcsig[is + 1];
  }
}

// ---- SBOT (IBOT = 2 Collins) current term ------------------------------------------------------------------------
// SWAN 41.51 swancom2.ftn:525-532 SBOT: IBOT = 2 .AND. ICUR = 1 .AND. PBOT(1) > 0:
//   CURR = UX2*ECOS + UY2*ESIN; UC = ABS(CURR); SBOTEO = FACB + PBOT(1)*UC*(SPCSIG/SINH(KD))**2
// facb = CFBOT(IS)*(SPCSIG/SINH(KD))**2 (line 520) and sig_sinh_sq = (SPCSIG/SINH(KD))**2 come from the host table.
SWG_FN real curr_sbot_collins(real facb, real pbot1, real ux, real uy, real ecos, real esin, real sig_sinh_sq) {
  const real curr = ux * ecos + uy * esin;            // swancom2.ftn:528
  const real uc = curr < real(0) ? -curr : curr;      // swancom2.ftn:529
  return facb + pbot1 * uc * sig_sinh_sq;             // swancom2.ftn:531-532 ((PBOT1*UC)*SQ, then + FACB)
}

// ---- host: relative wind (ForcingEpoch) --------------------------------------------------------------------------
// SWAN 41.51 swancom3.ftn:800-812 WINDP1: RWX = AWX - UX2(KCGRD(1)); RWY = AWY - UY2(KCGRD(1));
//   WIND10 = SQRT(RWX**2+RWY**2); THETAW = MOD(ATAN2(RWY,RWX) + PI2, PI2) if WIND10 > 0 else 0.
// Host only (atan2f/fmodf of the oracle's libm, phys/swind.h windp1_host pattern); the result feeds WindP1In.
inline void curr_relative_wind(float awx, float awy, float ux, float uy, bool icur, float pi2, float* rwx, float* rwy, float* wind10,
                               float* thetaw) {
  *rwx = icur ? awx - ux : awx;  // swancom3.ftn:801/804
  *rwy = icur ? awy - uy : awy;  // swancom3.ftn:802/805
  *wind10 = std::sqrt(*rwx * *rwx + *rwy * *rwy);  // swancom3.ftn:808
  if (*wind10 > 0.f) {
    const float t = std::atan2(*rwy, *rwx);  // swancom3.ftn:810
    *thetaw = std::fmod(t + pi2, pi2);       // swancom3.ftn:811
  } else {
    *thetaw = 0.f;
  }
}

// SWAN 41.51 swancom5.ftn:784-786 SWPSEL (blocking diagnostics, only reached when the lowest frequency is blocked):
// |U| > SQRT(GRAV*DEP) at point 1. Host admission helper: a case whose oracle PRINT/Errfile reports a blocked lowest
// frequency (MSGERR level 2, swancom5.ftn:752-754) is refused, never solved.
inline bool curr_supercritical(float ux, float uy, float dep, float grav) {
  const float group = std::sqrt(grav * dep);
  const float uabs = std::sqrt(ux * ux + uy * uy);
  return uabs > group;
}

}  // namespace phys
}  // namespace swg
