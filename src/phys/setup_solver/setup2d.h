// Wave-induced set-up (LSETUP = 1, and the LSETUP = 2 Dirichlet variant of SETUP2D): single-source point functions,
// the exact serial reference executor and the level-scheduled primitives of the CUDA executor (setup_cuda.cuh).
//
// Provenance (pristine SWAN 41.51, external/swan4151/swan4151):
//   SETUPP   swancom1.ftn:9949-10497   radiation stress, 1D Euler set-up, 2D forces, SUPCOR shift, depth update,
//                                       inundation of dry points
//   SETUP2D  swancom1.ftn:10503-12123  contravariant base vectors JCTA, Poisson RHS, 9-point matrix AMAT (interior,
//                                       4 edges, 4 corners, dry/land neighbours, ghost folds), LSETUP = 2 Dirichlet rows,
//                                       adaptive SOR (RELAX = -1: Young's optimum with Hageman-Young switching)
//   KSCIP1   swanser.ftn:558-725       dispersion (reused: swg::phys::kscip1_point, mud_ice.h, verified 0 ULP)
//
// Array layouts are those of the Fortran caller (1-based INDX = KGRPNT(IX,IY), INDX = 1 is the land/dummy point):
//   KGRPNT(IX,IY)        kgrpnt[(IY-1)*MXC + IX-1]          XCGRID/YCGRID likewise
//   SETPDA(INDX,c)       setpda[(c-1)*MCGRD + INDX-1]       c = 1 WFRCX, 2 WFRCY, 3..5 RSXX/RSXY/RSYY,
//                                                           6..14 AMAT(:,1..9), 15 RHS, 16..23 JCTA(:,2,2,2)
//   JCTA(INDX,a,b,c)     jcta[(INDX-1) + MCGRD*((a-1) + 2*(b-1) + 4*(c-1))]
//   AC2(ID,IS,INDX)      ac2[(ID-1) + MDC*((IS-1) + MSC*(INDX-1))]      SPCDIR(ID,k) spcdir[(k-1)*MDC + ID-1]
//
// Operation order is the Fortran order (left to right, no contraction: strict build -ffp-contract=off / --fmad=false).
// SETUP2D's region code (interior / 4 edges / 4 corners) is expressed as one generic point routine: a region is the
// ordered subset of the faces R, L, U, B that exist at (IX,IY); a face's factor is "full" (no 0.5, DEPF = sum) exactly when
// the point lies on the boundary perpendicular to that face (IX = 1|MXC for R/L, IY = 1|MYC for U/B), and every
// region folds its ghost coefficients with its own table (kFold*).  The SOR stencil of a region subtracts the present
// AMAT columns 2..9 in ascending order.  tests/setup_solver checks every array of SETPDA bit for bit against the
// compiled pristine SETUPP/SETUP2D objects on grids that populate every region.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/mud_ice.h"

namespace swg {
namespace phys {
namespace setup {

// ---------------------------------------------------------------------------------------------------------------
// constants, events, layout

struct SetupConst {
  int32_t mxc = 0, myc = 0, mcgrd = 0, mdc = 0, msc = 0;
  real depmin = real(0.05f), grav = real(9.81f), ddir = real(0.0f), frintf = real(0.0f);
  int32_t oned = 0;                         // ONED (1D mode)
  real cospc = real(1.0f), sinpc = real(0.0f);  // COSPC/SINPC (1D mode orientation)
  int32_t lsetup = 1;                       // LSETUP (1: SUPCOR shift, 2: Dirichlet nesting rows in SETUP2D)
  real psetup2 = real(0.0f);                // PSETUP(2) = SUPCOR
  real pnums23 = real(1.0e-6f);             // PNUMS(23) REPS
  real pnums24 = real(0.0f);                // PNUMS(24) IAMOUT
  real pnums25 = real(1000.0f);             // PNUMS(25) MAXIT
};

constexpr int32_t kMstpda = 23;  // swancom1.ftn:1130 MSTPDA

// Events (bit set, never change a value): every event is a condition the oracle reports or a condition it does not define.
enum : uint32_t {
  kSetupEvDrySetupMsg = 1u << 0,    // MSGERR(2,'Set-up in dry point ...') swancom1.ftn:10423-10430 (warning only)
  kSetupEvNoRefPoint = 1u << 1,     // IDXMAX = 0 (no wet point with DEPSAV > 0): the oracle reads SETUP2(0) (out of
                                    // bounds, undefined); the SUPCOR shift is skipped and the run must be refused
  kSetupEvSorNoConv = 1u << 2,      // CSETUP = .FALSE.: no convergence within MAXIT (swancom1.ftn:12104-12107)
  kSetupEvSorDiverged = 1u << 3,    // RESM > 1.E8: SETUP = 0 (swancom1.ftn:12066-12070, 12106)
  kSetupEvSorSerialPath = 1u << 4,  // CUDA executor fell back to the serial SOR (land row not provably invariant)
  kSetupEvDegenerate = 1u << 5,     // 2D call with MXC < 2 or MYC < 2 (Fortran would index out of bounds): refused
  kSetupEvInundated = 1u << 6,      // at least one dry point inundated (swancom1.ftn:10487-10490), informational
};

SWG_FN int32_t kg(const int32_t* kgrpnt, int32_t mxc, int32_t ix, int32_t iy) { return kgrpnt[(iy - 1) * mxc + (ix - 1)]; }
SWG_FN real gxy(const real* g, int32_t mxc, int32_t ix, int32_t iy) { return g[(iy - 1) * mxc + (ix - 1)]; }
SWG_FN int64_t pda(int32_t mcgrd, int32_t c, int32_t indx) {
  return static_cast<int64_t>(c - 1) * mcgrd + (indx - 1);
}
SWG_FN int64_t jct(int32_t mcgrd, int32_t a, int32_t b, int32_t c, int32_t indx) {
  return static_cast<int64_t>(indx - 1) + static_cast<int64_t>(mcgrd) * ((a - 1) + 2 * (b - 1) + 4 * (c - 1));
}
SWG_FN bool wet(const real* dep, int32_t indx, real depmin) { return indx > 1 && dep[indx - 1] > depmin; }

// ---------------------------------------------------------------------------------------------------------------
// SETUPP part 1: radiation stresses (swancom1.ftn:10216-10272), one grid point

// Writes SETPDA(INDX,3..5) of a wet point (the caller zeroes SETPDA first, swancom1.ftn:10214).
SWG_FN void setupp_radstress_point(const SetupConst& c, int32_t indx, const real* ac2, const real* dep2,
                                   const real* spcsig, const real* spcdir, real* setpda) {
  real rsxx = real(0.0f), rsxy = real(0.0f), rsyy = real(0.0f);
  const real deploc = dep2[indx - 1];
  const real* a = ac2 + static_cast<int64_t>(c.mdc) * c.msc * (indx - 1);
  for (int32_t is = 0; is < c.msc; ++is) {
    const real sig = spcsig[is];
    const DispParams dp = kscip1_point(sig, deploc, c.grav);  // KSCIP1(1,SIG,DEPLOC,K,CG,N,ND)
    const real ck = dp.cg * dp.k;
    for (int32_t id = 0; id < c.mdc; ++id) {
      const real eloc = sig * a[id + c.mdc * is];
      rsxx = rsxx + (ck * spcdir[3 * c.mdc + id] + ck - sig / real(2.0f)) * eloc;
      rsxy = rsxy + ck * spcdir[4 * c.mdc + id] * eloc;
      rsyy = rsyy + (ck * spcdir[5 * c.mdc + id] + ck - sig / real(2.0f)) * eloc;
    }
  }
  if (c.oned) {
    setpda[pda(c.mcgrd, 3, indx)] =
        c.ddir * c.frintf * ((c.cospc * rsxx + c.sinpc * rsxy) * c.cospc + (c.cospc * rsxy + c.sinpc * rsyy) * c.sinpc);
  } else {
    setpda[pda(c.mcgrd, 3, indx)] = rsxx * c.ddir * c.frintf;
    setpda[pda(c.mcgrd, 4, indx)] = rsxy * c.ddir * c.frintf;
    setpda[pda(c.mcgrd, 5, indx)] = rsyy * c.ddir * c.frintf;
  }
}

// DEPMAX/IDXMAX candidate (swancom1.ftn:10222-10228): strict '>' in (IY,IX) loop order from DEPMAX = 0 -> the first
// occurrence of the largest DEPSAV > 0 among wet points.  key = loop order (iy-1)*mxc + ix-1, -1 = start state.
struct DepMax {
  real dep;
  int32_t order;
  int32_t indx;
};
SWG_FN bool depmax_better(const DepMax& a, const DepMax& b) {
  return a.dep > b.dep || (a.dep == b.dep && a.order < b.order);
}

// ---------------------------------------------------------------------------------------------------------------
// SETUPP part 2a: 1D forward Euler along one row (swancom1.ftn:10274-10299)

SWG_FN void setupp_1d_row(const SetupConst& c, int32_t iy, const int32_t* kgrpnt, const real* dep2, const real* setpda,
                          real* setup2) {
  setup2[kg(kgrpnt, c.mxc, 1, iy) - 1] = real(0.0f);
  for (int32_t ix = 1; ix <= c.mxc - 1; ++ix) {
    const int32_t indx = kg(kgrpnt, c.mxc, ix, iy);
    const int32_t indxr = kg(kgrpnt, c.mxc, ix + 1, iy);
    const real dp1 = dep2[indx - 1];
    const real dp2 = dep2[indxr - 1];
    if (indx > 1 && dp1 > c.depmin && indxr > 1 && dp2 > c.depmin) {
      const real eta1 = setup2[indx - 1];
      const real sxx1 = setpda[pda(c.mcgrd, 3, indx)];
      const real sxx2 = setpda[pda(c.mcgrd, 3, indxr)];
      setup2[indxr - 1] = eta1 + (sxx1 - sxx2) / (real(0.5f) * (dp2 + dp1));
    } else {
      setup2[indxr - 1] = real(0.0f);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// SETUPP part 2b: 2D wave forces (swancom1.ftn:10304-10399), one grid point (writes SETPDA(INDX,1..2) of wet points)

SWG_FN void setupp_force_point(const SetupConst& c, int32_t ix, int32_t iy, const int32_t* kgrpnt, const real* dep2,
                               const real* xcg, const real* ycg, real* setpda) {
  const int32_t mxc = c.mxc, myc = c.myc, m = c.mcgrd;
  const int32_t indx = kg(kgrpnt, mxc, ix, iy);
  const real deploc = dep2[indx - 1];
  if (!(indx > 1 && deploc > c.depmin)) return;
  int32_t ixlo, ixup, iylo, iyup;
  if (ix == 1) {
    ixlo = 1;
    ixup = 2;
  } else if (ix == mxc) {
    ixlo = mxc - 1;
    ixup = mxc;
  } else {
    ixlo = ix - 1;
    ixup = ix + 1;
  }
  if (dep2[kg(kgrpnt, mxc, ixlo, iy) - 1] <= c.depmin) ixlo = ix;
  if (dep2[kg(kgrpnt, mxc, ixup, iy) - 1] <= c.depmin) ixup = ix;
  const int32_t indxl = kg(kgrpnt, mxc, ixlo, iy);
  const int32_t indxr = kg(kgrpnt, mxc, ixup, iy);
  const real rrdi = (ixlo == ixup) ? real(1.0e-20f) : real(1.0f) / static_cast<real>(ixup - ixlo);
  if (iy == 1) {
    iylo = 1;
    iyup = 2;
  } else if (iy == myc) {
    iylo = myc - 1;
    iyup = myc;
  } else {
    iylo = iy - 1;
    iyup = iy + 1;
  }
  if (dep2[kg(kgrpnt, mxc, ix, iylo) - 1] <= c.depmin) iylo = iy;
  if (dep2[kg(kgrpnt, mxc, ix, iyup) - 1] <= c.depmin) iyup = iy;
  const int32_t indxb = kg(kgrpnt, mxc, ix, iylo);
  const int32_t indxu = kg(kgrpnt, mxc, ix, iyup);
  const real rrdj = (iylo == iyup) ? real(1.0e-20f) : real(1.0f) / static_cast<real>(iyup - iylo);
  const real dxi = rrdi * (gxy(xcg, mxc, ixup, iy) - gxy(xcg, mxc, ixlo, iy));
  const real dyi = rrdi * (gxy(ycg, mxc, ixup, iy) - gxy(ycg, mxc, ixlo, iy));
  const real dxj = rrdj * (gxy(xcg, mxc, ix, iyup) - gxy(xcg, mxc, ix, iylo));
  const real dyj = rrdj * (gxy(ycg, mxc, ix, iyup) - gxy(ycg, mxc, ix, iylo));
  const real rsxxi = rrdi * (setpda[pda(m, 3, indxr)] - setpda[pda(m, 3, indxl)]);
  const real rsxxj = rrdj * (setpda[pda(m, 3, indxu)] - setpda[pda(m, 3, indxb)]);
  const real rsxyi = rrdi * (setpda[pda(m, 4, indxr)] - setpda[pda(m, 4, indxl)]);
  const real rsxyj = rrdj * (setpda[pda(m, 4, indxu)] - setpda[pda(m, 4, indxb)]);
  const real rsyyi = rrdi * (setpda[pda(m, 5, indxr)] - setpda[pda(m, 5, indxl)]);
  const real rsyyj = rrdj * (setpda[pda(m, 5, indxu)] - setpda[pda(m, 5, indxb)]);
  real dix, diy, djx, djy;
  if (ixlo == ixup && iylo == iyup) {
    dix = real(0.0f);
    diy = real(0.0f);
    djx = real(0.0f);
    djy = real(0.0f);
  } else if (ixlo == ixup) {
    const real ds2 = dxj * dxj + dyj * dyj;  // DXJ**2 + DYJ**2 (gfortran: x*x)
    dix = real(0.0f);
    diy = real(0.0f);
    djx = dxj / ds2;
    djy = dyj / ds2;
  } else if (iylo == iyup) {
    const real ds2 = dxi * dxi + dyi * dyi;
    dix = dxi / ds2;
    diy = dyi / ds2;
    djx = real(0.0f);
    djy = real(0.0f);
  } else {
    const real ddet = dxi * dyj - dxj * dyi;
    dix = dyj / ddet;
    diy = -dxj / ddet;
    djx = -dyi / ddet;
    djy = dxi / ddet;
  }
  setpda[pda(m, 1, indx)] = -(rsxxi * dix + rsxxj * djx + rsxyi * diy + rsxyj * djy);
  setpda[pda(m, 2, indx)] = -(rsxyi * dix + rsxyj * djx + rsyyi * diy + rsyyj * djy);
}

// ---------------------------------------------------------------------------------------------------------------
// SETUP2D part 1: JCTA (swancom1.ftn:10703-10812), one grid point (INDX > 1 only)

SWG_FN void setup2d_jcta_point(const SetupConst& c, int32_t ix, int32_t iy, const int32_t* kgrpnt, const real* x,
                               const real* y, real* jcta) {
  const int32_t mxc = c.mxc, myc = c.myc, m = c.mcgrd;
  const int32_t indx = kg(kgrpnt, mxc, ix, iy);
  if (indx <= 1) return;
  if (ix <= mxc - 1) {
    if (iy == 1) {  // :10705-10717
      jcta[jct(m, 1, 1, 1, indx)] =
          real(0.5f) * (gxy(y, mxc, ix + 1, 2) + gxy(y, mxc, ix, 2) - gxy(y, mxc, ix + 1, 1) - gxy(y, mxc, ix, 1));
      jcta[jct(m, 1, 1, 2, indx)] =
          real(0.5f) * (gxy(x, mxc, ix + 1, 1) + gxy(x, mxc, ix, 1) - gxy(x, mxc, ix + 1, 2) - gxy(x, mxc, ix, 2));
    } else if (iy <= myc - 1) {  // :10719-10733
      jcta[jct(m, 1, 1, 1, indx)] = real(0.25f) * (gxy(y, mxc, ix + 1, iy + 1) + gxy(y, mxc, ix, iy + 1) -
                                                   gxy(y, mxc, ix + 1, iy - 1) - gxy(y, mxc, ix, iy - 1));
      jcta[jct(m, 1, 1, 2, indx)] = real(0.25f) * (gxy(x, mxc, ix + 1, iy - 1) + gxy(x, mxc, ix, iy - 1) -
                                                   gxy(x, mxc, ix + 1, iy + 1) - gxy(x, mxc, ix, iy + 1));
    }
    if (iy == myc) {  // :10735-10746 (after the IY = 1 loop: wins when MYC = 1, never in 2D)
      jcta[jct(m, 1, 1, 1, indx)] = real(0.5f) * (gxy(y, mxc, ix + 1, myc) + gxy(y, mxc, ix, myc) -
                                                  gxy(y, mxc, ix + 1, myc - 1) - gxy(y, mxc, ix, myc - 1));
      jcta[jct(m, 1, 1, 2, indx)] = real(0.5f) * (gxy(x, mxc, ix + 1, myc - 1) + gxy(x, mxc, ix, myc - 1) -
                                                  gxy(x, mxc, ix + 1, myc) - gxy(x, mxc, ix, myc));
    }
  }
  if (iy <= myc - 1) {  // :10749-10757
    jcta[jct(m, 2, 1, 1, indx)] = gxy(y, mxc, ix, iy + 1) - gxy(y, mxc, ix, iy);
    jcta[jct(m, 2, 1, 2, indx)] = gxy(x, mxc, ix, iy) - gxy(x, mxc, ix, iy + 1);
  }
  if (ix <= mxc - 1) {  // :10762-10770
    jcta[jct(m, 1, 2, 1, indx)] = gxy(y, mxc, ix, iy) - gxy(y, mxc, ix + 1, iy);
    jcta[jct(m, 1, 2, 2, indx)] = gxy(x, mxc, ix + 1, iy) - gxy(x, mxc, ix, iy);
  }
  if (iy <= myc - 1) {  // :10775-10812 (IX = 1, interior, IX = MXC in this order)
    if (ix == 1) {
      jcta[jct(m, 2, 2, 1, indx)] =
          real(0.5f) * (gxy(y, mxc, 1, iy + 1) + gxy(y, mxc, 1, iy) - gxy(y, mxc, 2, iy + 1) - gxy(y, mxc, 2, iy));
      jcta[jct(m, 2, 2, 2, indx)] =
          real(0.5f) * (gxy(x, mxc, 2, iy + 1) + gxy(x, mxc, 2, iy) - gxy(x, mxc, 1, iy + 1) - gxy(x, mxc, 1, iy));
    } else if (ix <= mxc - 1) {
      jcta[jct(m, 2, 2, 1, indx)] = real(0.25f) * (gxy(y, mxc, ix - 1, iy + 1) + gxy(y, mxc, ix - 1, iy) -
                                                   gxy(y, mxc, ix + 1, iy + 1) - gxy(y, mxc, ix + 1, iy));
      jcta[jct(m, 2, 2, 2, indx)] = real(0.25f) * (gxy(x, mxc, ix + 1, iy + 1) + gxy(x, mxc, ix + 1, iy) -
                                                   gxy(x, mxc, ix - 1, iy + 1) - gxy(x, mxc, ix - 1, iy));
    }
    if (ix == mxc) {
      jcta[jct(m, 2, 2, 1, indx)] = real(0.5f) * (gxy(y, mxc, mxc - 1, iy + 1) + gxy(y, mxc, mxc - 1, iy) -
                                                  gxy(y, mxc, mxc, iy + 1) - gxy(y, mxc, mxc, iy));
      jcta[jct(m, 2, 2, 2, indx)] = real(0.5f) * (gxy(x, mxc, mxc, iy + 1) + gxy(x, mxc, mxc, iy) -
                                                  gxy(x, mxc, mxc - 1, iy + 1) - gxy(x, mxc, mxc - 1, iy));
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// SETUP2D part 2: RHS (swancom1.ftn:10817-11064) and AMAT (swancom1.ftn:11069-11781) of one wet grid point

// Region ghost folds: column g folded as A(t1) += 2*A(g); A(t2) -= A(g); A(g) = 0, in the Fortran order.  Expanded
// with constant indices so the 9 coefficients stay in registers (no local memory on the device).
// region index: 0 interior, 1 bottom (IY=1), 2 top (IY=MYC), 3 left (IX=1), 4 right (IX=MXC),
//               5 (1,1), 6 (MXC,1), 7 (1,MYC), 8 (MXC,MYC)
#define SWG_SETUP_FOLD(G, T1, T2)            \
  do {                                       \
    a[T1] = a[T1] + real(2.0f) * a[G];       \
    a[T2] = a[T2] - a[G];                    \
    a[G] = real(0.0f);                       \
  } while (0)
SWG_FN void apply_folds(int32_t region, real (&a)[10]) {
  switch (region) {
    case 1: SWG_SETUP_FOLD(2, 5, 7); SWG_SETUP_FOLD(3, 1, 8); SWG_SETUP_FOLD(4, 6, 9); break;  // :11239-11247
    case 2: SWG_SETUP_FOLD(7, 5, 2); SWG_SETUP_FOLD(8, 1, 3); SWG_SETUP_FOLD(9, 6, 4); break;  // :11326-11334
    case 3: SWG_SETUP_FOLD(2, 3, 4); SWG_SETUP_FOLD(5, 1, 6); SWG_SETUP_FOLD(7, 8, 9); break;  // :11413-11421
    case 4: SWG_SETUP_FOLD(4, 3, 2); SWG_SETUP_FOLD(6, 1, 5); SWG_SETUP_FOLD(9, 8, 7); break;  // :11500-11508
    case 5: SWG_SETUP_FOLD(3, 1, 8); SWG_SETUP_FOLD(4, 6, 9); SWG_SETUP_FOLD(5, 1, 6); SWG_SETUP_FOLD(7, 8, 9); break;  // :11564-11575
    case 6: SWG_SETUP_FOLD(2, 5, 7); SWG_SETUP_FOLD(3, 1, 8); SWG_SETUP_FOLD(6, 1, 5); SWG_SETUP_FOLD(9, 8, 7); break;  // :11630-11641
    case 7: SWG_SETUP_FOLD(8, 1, 3); SWG_SETUP_FOLD(9, 6, 4); SWG_SETUP_FOLD(2, 3, 4); SWG_SETUP_FOLD(5, 1, 6); break;  // :11696-11707
    case 8: SWG_SETUP_FOLD(7, 5, 2); SWG_SETUP_FOLD(8, 1, 3); SWG_SETUP_FOLD(4, 3, 2); SWG_SETUP_FOLD(6, 1, 5); break;  // :11762-11773
    default: break;
  }
}
#undef SWG_SETUP_FOLD
SWG_FN int32_t region_of(int32_t mxc, int32_t myc, int32_t ix, int32_t iy) {
  const bool l = ix == 1, r = ix == mxc, b = iy == 1, t = iy == myc;
  if (l && b) return 5;
  if (r && b) return 6;
  if (l && t) return 7;
  if (r && t) return 8;
  if (b) return 1;
  if (t) return 2;
  if (l) return 3;
  if (r) return 4;
  return 0;
}

// Assemble RHS(INDX) and AMAT(INDX,1..9) of grid point (IX,IY) in Fortran order; INDX = 1 (land) is not handled here
// (setup2d_land_row): every land visit of the serial code yields AMAT(1,:) = identity, RHS(1) = 0.
SWG_FN void setup2d_assemble_point(const SetupConst& c, int32_t ix, int32_t iy, const int32_t* kgrpnt, const real* depth,
                                   const real* wfrcx, const real* wfrcy, const real* jcta, real* amat, real* rhs) {
  const int32_t mxc = c.mxc, myc = c.myc, m = c.mcgrd;
  const int32_t indx = kg(kgrpnt, mxc, ix, iy);
  if (indx <= 1) return;
  const real dm = c.depmin;
  const bool has_r = ix < mxc, has_l = ix > 1, has_u = iy < myc, has_b = iy > 1;
  const bool full_x = ix == 1 || ix == mxc;  // R/L faces on the IX boundary: factor 1, DEPF = sum
  const bool full_y = iy == 1 || iy == myc;  // U/B faces on the IY boundary
  const int32_t indxr = has_r ? kg(kgrpnt, mxc, ix + 1, iy) : 0;
  const int32_t indxl = has_l ? kg(kgrpnt, mxc, ix - 1, iy) : 0;
  const int32_t indxu = has_u ? kg(kgrpnt, mxc, ix, iy + 1) : 0;
  const int32_t indxb = has_b ? kg(kgrpnt, mxc, ix, iy - 1) : 0;
  const int32_t i0 = indx - 1;
  real a[10];
  for (int32_t k = 0; k < 10; ++k) a[k] = real(0.0f);
  real r = real(0.0f);
  if (wet(depth, indx, dm)) {
    // ---- RHS (swancom1.ftn:10817-11064) ----
    if (has_r && wet(depth, indxr, dm)) {
      const real sx = wfrcx[i0] + wfrcx[indxr - 1], sy = wfrcy[i0] + wfrcy[indxr - 1];
      const real j1 = jcta[jct(m, 1, 1, 1, indx)], j2 = jcta[jct(m, 1, 1, 2, indx)];
      if (full_x) {
        r = r - j1 * sx - j2 * sy;
      } else {
        r = r - real(0.5f) * j1 * sx - real(0.5f) * j2 * sy;
      }
    }
    if (has_l && wet(depth, indxl, dm)) {
      const real sx = wfrcx[indxl - 1] + wfrcx[i0], sy = wfrcy[indxl - 1] + wfrcy[i0];
      const real j1 = jcta[jct(m, 1, 1, 1, indxl)], j2 = jcta[jct(m, 1, 1, 2, indxl)];
      if (full_x) {
        r = r + j1 * sx + j2 * sy;
      } else {
        r = r + real(0.5f) * j1 * sx + real(0.5f) * j2 * sy;
      }
    }
    if (has_u && wet(depth, indxu, dm)) {
      const real sx = wfrcx[i0] + wfrcx[indxu - 1], sy = wfrcy[i0] + wfrcy[indxu - 1];
      const real j1 = jcta[jct(m, 2, 2, 1, indx)], j2 = jcta[jct(m, 2, 2, 2, indx)];
      if (full_y) {
        r = r - j1 * sx - j2 * sy;
      } else {
        r = r - real(0.5f) * j1 * sx - real(0.5f) * j2 * sy;
      }
    }
    if (has_b && wet(depth, indxb, dm)) {
      const real sx = wfrcx[indxb - 1] + wfrcx[i0], sy = wfrcy[indxb - 1] + wfrcy[i0];
      const real j1 = jcta[jct(m, 2, 2, 1, indxb)], j2 = jcta[jct(m, 2, 2, 2, indxb)];
      if (full_y) {
        r = r + j1 * sx + j2 * sy;
      } else {
        r = r + real(0.5f) * j1 * sx + real(0.5f) * j2 * sy;
      }
    }
    // ---- AMAT (swancom1.ftn:11075-11160 interior; edges/corners 11170-11781) ----
    if (has_r && wet(depth, indxr, dm)) {  // face R: own JCTA(INDX,1,..)
      const real depf = full_x ? depth[i0] + depth[indxr - 1] : real(0.5f) * (depth[i0] + depth[indxr - 1]);
      const real j111 = jcta[jct(m, 1, 1, 1, indx)], j112 = jcta[jct(m, 1, 1, 2, indx)];
      const real j121 = jcta[jct(m, 1, 2, 1, indx)], j122 = jcta[jct(m, 1, 2, 2, indx)];
      const real jac = j111 * j122 - j112 * j121;
      const real fact = (jac != real(0.0f)) ? -depf / jac : real(0.0f);
      real contrb = fact * (j111 * j111 + j112 * j112);
      a[1] = a[1] - contrb;
      a[6] = a[6] + contrb;
      contrb = fact * (j111 * j121 + j112 * j122);
      a[3] = a[3] - real(0.25f) * contrb;
      a[4] = a[4] - real(0.25f) * contrb;
      a[8] = a[8] + real(0.25f) * contrb;
      a[9] = a[9] + real(0.25f) * contrb;
    }
    if (has_l && wet(depth, indxl, dm)) {  // face L: JCTA(INDXL,1,..)
      const real depf = full_x ? depth[indxl - 1] + depth[i0] : real(0.5f) * (depth[indxl - 1] + depth[i0]);
      const real j111 = jcta[jct(m, 1, 1, 1, indxl)], j112 = jcta[jct(m, 1, 1, 2, indxl)];
      const real j121 = jcta[jct(m, 1, 2, 1, indxl)], j122 = jcta[jct(m, 1, 2, 2, indxl)];
      const real jac = j111 * j122 - j112 * j121;
      const real fact = (jac != real(0.0f)) ? -depf / jac : real(0.0f);
      real contrb = -fact * (j111 * j111 + j112 * j112);
      a[1] = a[1] + contrb;
      a[5] = a[5] - contrb;
      contrb = -fact * (j111 * j121 + j112 * j122);
      a[2] = a[2] - real(0.25f) * contrb;
      a[3] = a[3] - real(0.25f) * contrb;
      a[7] = a[7] + real(0.25f) * contrb;
      a[8] = a[8] + real(0.25f) * contrb;
    }
    if (has_u && wet(depth, indxu, dm)) {  // face U: own JCTA(INDX,2,..)
      const real depf = full_y ? depth[i0] + depth[indxu - 1] : real(0.5f) * (depth[i0] + depth[indxu - 1]);
      const real j211 = jcta[jct(m, 2, 1, 1, indx)], j212 = jcta[jct(m, 2, 1, 2, indx)];
      const real j221 = jcta[jct(m, 2, 2, 1, indx)], j222 = jcta[jct(m, 2, 2, 2, indx)];
      const real jac = j211 * j222 - j212 * j221;
      const real fact = (jac != real(0.0f)) ? -depf / jac : real(0.0f);
      real contrb = fact * (j221 * j221 + j222 * j222);
      a[1] = a[1] - contrb;
      a[8] = a[8] + contrb;
      contrb = fact * (j221 * j211 + j222 * j212);
      a[5] = a[5] - real(0.25f) * contrb;
      a[6] = a[6] + real(0.25f) * contrb;
      a[7] = a[7] - real(0.25f) * contrb;
      a[9] = a[9] + real(0.25f) * contrb;
    }
    if (has_b && wet(depth, indxb, dm)) {  // face B: JCTA(INDXB,2,..)
      const real depf = full_y ? depth[indxb - 1] + depth[i0] : real(0.5f) * (depth[indxb - 1] + depth[i0]);
      const real j211 = jcta[jct(m, 2, 1, 1, indxb)], j212 = jcta[jct(m, 2, 1, 2, indxb)];
      const real j221 = jcta[jct(m, 2, 2, 1, indxb)], j222 = jcta[jct(m, 2, 2, 2, indxb)];
      const real jac = j211 * j222 - j212 * j221;
      const real fact = (jac != real(0.0f)) ? -depf / jac : real(0.0f);
      real contrb = -fact * (j221 * j221 + j222 * j222);
      a[1] = a[1] + contrb;
      a[3] = a[3] - contrb;
      contrb = -fact * (j221 * j211 + j222 * j212);
      a[2] = a[2] - real(0.25f) * contrb;
      a[4] = a[4] + real(0.25f) * contrb;
      a[5] = a[5] - real(0.25f) * contrb;
      a[6] = a[6] + real(0.25f) * contrb;
    }
    apply_folds(region_of(mxc, myc, ix, iy), a);
  }
  if (a[1] == real(0.0f)) {  // IF ( AMAT(INDX,1).EQ.0. ): identity row, RHS = 0
    for (int32_t k = 2; k <= 9; ++k) a[k] = real(0.0f);
    a[1] = real(1.0f);
    r = real(0.0f);
  }
  for (int32_t k = 1; k <= 9; ++k) amat[pda(m, k, indx)] = a[k];
  rhs[i0] = r;
}

// Land row: when any grid point has INDX = 1, the serial code ends with AMAT(1,:) = (1,0,..,0), RHS(1) = 0.
SWG_FN void setup2d_land_row(int32_t mcgrd, real* amat, real* rhs) {
  for (int32_t k = 1; k <= 9; ++k) amat[pda(mcgrd, k, 1)] = (k == 1) ? real(1.0f) : real(0.0f);
  rhs[0] = real(0.0f);
}

// LSETUP = 2 Dirichlet rows on the four boundaries (swancom1.ftn:11783-11809), one boundary point.
SWG_FN void setup2d_dirichlet_point(const SetupConst& c, int32_t ix, int32_t iy, const int32_t* kgrpnt,
                                    const real* depth, const real* setup, real* amat, real* rhs) {
  const int32_t indx = kg(kgrpnt, c.mxc, ix, iy);
  for (int32_t k = 1; k <= 9; ++k) amat[pda(c.mcgrd, k, indx)] = (k == 1) ? real(1.0f) : real(0.0f);
  rhs[indx - 1] = wet(depth, indx, c.depmin) ? setup[indx - 1] : real(0.0f);
}

// ---------------------------------------------------------------------------------------------------------------
// SETUP2D part 3: SOR (swancom1.ftn:11814-12121)

// Neighbour of column k (2..9): 2 LB, 3 B, 4 RB, 5 L, 6 R, 7 LU, 8 U, 9 RU.
SWG_FN void col_offset(int32_t k, int32_t& dx, int32_t& dy) {
  dx = (k == 2 || k == 5 || k == 7) ? -1 : ((k == 4 || k == 6 || k == 9) ? 1 : 0);
  dy = (k <= 4) ? -1 : ((k >= 7) ? 1 : 0);
}

// One SOR visit of (IX,IY): returns SETPI, stores it, and RES = |SETUP_old - SETPI|.
SWG_FN real sor_visit(int32_t mxc, int32_t myc, int32_t mcgrd, int32_t ix, int32_t iy, const int32_t* kgrpnt,
                      const real* amat, const real* rhs, real xom, real* setup) {
  const int32_t indx = kg(kgrpnt, mxc, ix, iy);
  real setpi = rhs[indx - 1];
  for (int32_t k = 2; k <= 9; ++k) {
    int32_t dx, dy;
    col_offset(k, dx, dy);
    const int32_t jx = ix + dx, jy = iy + dy;
    if (jx < 1 || jx > mxc || jy < 1 || jy > myc) continue;  // column absent in this region's stencil
    setpi = setpi - amat[pda(mcgrd, k, indx)] * setup[kg(kgrpnt, mxc, jx, jy) - 1];
  }
  setpi = xom * setpi / amat[pda(mcgrd, 1, indx)] + (real(1.0f) - xom) * setup[indx - 1];
  const real d = setup[indx - 1] - setpi;
  const real res = math::detail::u32_to_f32(math::detail::f32_to_u32(d) & 0x7fffffffu);
  setup[indx - 1] = setpi;
  return res;
}

// Iteration control (scalar part of the SOR loop): identical on every executor.
struct SorCtl {
  int32_t it, iconv, maxit, iamout, ii;
  real resm, resmo, resmi, resm0, xom, xomeg, rhov, reps;
  int32_t csetup;
};

SWG_FN SorCtl sor_begin(const SetupConst& c) {
  SorCtl s;
  s.reps = c.pnums23;
  s.iamout = static_cast<int32_t>(c.pnums24);  // INT(): truncation toward zero
  s.maxit = static_cast<int32_t>(c.pnums25);
  s.csetup = 1;
  // RELAX = -1. (PARAMETER): RHOV estimate from MCGRD (swancom1.ftn:11822-11833)
  if (c.mcgrd < 100) {
    s.rhov = real(1.0f) - real(1.0f) / static_cast<real>(c.mcgrd);
  } else if (c.mcgrd < 1000) {
    s.rhov = real(1.0f) - real(3.0f) / static_cast<real>(c.mcgrd);
  } else {
    s.rhov = real(1.0f) - real(10.0f) / static_cast<real>(c.mcgrd);
  }
  s.xomeg = real(2.0f) / (real(1.0f) + sqrt_r(real(1.0f) - s.rhov * s.rhov));
  s.it = 0;
  s.iconv = 0;
  s.resm = real(1.0f);
  s.xom = real(1.0f);
  s.ii = 0;  // read only after XOM = XOMEG sets II = -10 (Fortran leaves it undefined before)
  s.resmo = real(0.0f);
  s.resmi = real(0.0f);
  s.resm0 = real(0.0f);
  return s;
}
// Loop head (label 10): true -> run one more SOR sweep.  Starts the sweep (RESMO, RESM, ICONV).
SWG_FN bool sor_head(SorCtl& s) {
  if (!(s.iconv == 0 && s.it < s.maxit)) return false;
  s.it = s.it + 1;
  s.iconv = 1;
  s.resmo = s.resm;
  s.resm = real(0.0f);
  return true;
}
// Loop tail after the sweep with RESM = max residual of the sweep (swancom1.ftn:12066-12100).
SWG_FN void sor_tail(SorCtl& s, real resm) {
  s.resm = resm;
  if (s.resm > real(1.0e8f)) {
    s.it = s.maxit + 1;
    s.iconv = 0;
    return;  // GOTO 10: the head test fails
  }
  if (s.iamout == 3 && s.it == 1) s.resm0 = s.resm;
  if (s.resm > s.reps) {
    if (s.xom != real(1.0f)) {
      s.ii = s.ii + 1;
      if (s.ii == 0) s.resmi = s.resm;
      if (s.ii > 0 && s.resm > real(10.0f) * s.resmi * math::strict::powi(s.xomeg - real(1.0f), s.ii)) s.xom = real(1.0f);
    } else {
      const real xl = s.resm / s.resmo;
      if (xl > real(0.9f) * s.rhov * s.rhov) {
        s.xom = s.xomeg;
        s.ii = -10;
      }
    }
    s.iconv = 0;
  }
}
// After the loop (swancom1.ftn:12104-12107): returns true when SETUP must be zeroed (RESM > 1.E8).
SWG_FN bool sor_finish(SorCtl& s, uint32_t& ev) {
  if (s.iconv == 0) {
    s.csetup = 0;
    ev |= kSetupEvSorNoConv;
    if (s.resm > real(1.0e8f)) {
      ev |= kSetupEvSorDiverged;
      return true;
    }
  }
  return false;
}

// One full SOR sweep in the serial order: interior rows, bottom row, top row, left column, right column, 4 corners.
SWG_FN real sor_sweep_serial(const SetupConst& c, const int32_t* kgrpnt, const real* amat, const real* rhs, real xom,
                             real* setup) {
  const int32_t mxc = c.mxc, myc = c.myc, m = c.mcgrd;
  real resm = real(0.0f);
  auto acc = [&](real res) {
    if (res > resm) resm = res;
  };
  for (int32_t iy = 2; iy <= myc - 1; ++iy)
    for (int32_t ix = 2; ix <= mxc - 1; ++ix) acc(sor_visit(mxc, myc, m, ix, iy, kgrpnt, amat, rhs, xom, setup));
  for (int32_t ix = 2; ix <= mxc - 1; ++ix) acc(sor_visit(mxc, myc, m, ix, 1, kgrpnt, amat, rhs, xom, setup));
  for (int32_t ix = 2; ix <= mxc - 1; ++ix) acc(sor_visit(mxc, myc, m, ix, myc, kgrpnt, amat, rhs, xom, setup));
  for (int32_t iy = 2; iy <= myc - 1; ++iy) acc(sor_visit(mxc, myc, m, 1, iy, kgrpnt, amat, rhs, xom, setup));
  for (int32_t iy = 2; iy <= myc - 1; ++iy) acc(sor_visit(mxc, myc, m, mxc, iy, kgrpnt, amat, rhs, xom, setup));
  acc(sor_visit(mxc, myc, m, 1, 1, kgrpnt, amat, rhs, xom, setup));
  acc(sor_visit(mxc, myc, m, mxc, 1, kgrpnt, amat, rhs, xom, setup));
  acc(sor_visit(mxc, myc, m, 1, myc, kgrpnt, amat, rhs, xom, setup));
  acc(sor_visit(mxc, myc, m, mxc, myc, kgrpnt, amat, rhs, xom, setup));
  return resm;
}

// Interior wavefront schedule of one SOR sweep: level L = IX + 2*IY (IX, IY in 2..MXC-1 / 2..MYC-1).  A point reads
// the new values of (IX-1,IY), (IX-1..IX+1,IY-1) (levels L-1..L-3) and the old values of (IX+1,IY), (IX-1..IX+1,IY+1)
// (levels L+1..L+3): points of one level are independent and every level sees exactly the serial versions.
SWG_FN int32_t wf_level_min(int32_t, int32_t) { return 2 + 2 * 2; }
SWG_FN int32_t wf_level_max(int32_t mxc, int32_t myc) { return (mxc - 1) + 2 * (myc - 1); }
SWG_FN int32_t wf_iy_lo(int32_t mxc, int32_t lvl) {
  const int32_t a = lvl - (mxc - 1);  // IX <= MXC-1  ->  IY >= ceil((L - (MXC-1)) / 2)
  const int32_t lo = (a <= 0) ? 0 : (a + 1) / 2;
  return lo < 2 ? 2 : lo;
}
SWG_FN int32_t wf_iy_hi(int32_t myc, int32_t lvl) {
  const int32_t hi = (lvl - 2) / 2;  // IX >= 2
  return hi > myc - 1 ? myc - 1 : hi;
}

// Exactness precondition of the level-scheduled SOR: every land visit (INDX = 1) of the serial loop must be a no-op.
// With AMAT(1,:) = identity, RHS(1) = +0 and SETUP(1) = +0, a visit computes +0 - (+-0) ... = +0 and leaves +0 as long as
// every value it reads is finite; the CUDA executor checks finiteness after every sweep and otherwise restarts serially.
SWG_FN bool land_row_invariant(int32_t mcgrd, const real* amat, const real* rhs, const real* setup) {
  using math::detail::f32_to_u32;
  if (f32_to_u32(setup[0]) != 0u || f32_to_u32(rhs[0]) != 0u) return false;
  if (f32_to_u32(amat[pda(mcgrd, 1, 1)]) != 0x3f800000u) return false;
  for (int32_t k = 2; k <= 9; ++k)
    if (f32_to_u32(amat[pda(mcgrd, k, 1)]) != 0u) return false;
  return true;
}
SWG_FN bool finite_f(real x) { return (math::detail::f32_to_u32(x) & 0x7f800000u) != 0x7f800000u; }

// ---------------------------------------------------------------------------------------------------------------
// SETUPP part 3: SUPCOR shift (swancom1.ftn:10410-10434), depth update (10438-10445), inundation (10449-10496)

SWG_FN void setupp_shift_point(const SetupConst& c, int32_t indx, real s_upcor, const real* dep2, real* setup2,
                               uint32_t& ev) {
  if (indx <= 1) return;
  if (dep2[indx - 1] > c.depmin) {
    setup2[indx - 1] = setup2[indx - 1] - s_upcor;
  } else {
    const real v = setup2[indx - 1];
    const real av = math::detail::u32_to_f32(math::detail::f32_to_u32(v) & 0x7fffffffu);
    if (av > real(1.0e-7f)) ev |= kSetupEvDrySetupMsg;  // MSGERR(2,'Set-up in dry point with index ...')
  }
}

// Inundation of one dry point (reads the current SETUP2 of its 4 neighbours, LINK order 1..4).  Serial order (IY,IX);
// level-schedulable on anti-diagonals IX + IY (left/lower neighbours new, right/upper old).
SWG_FN void setupp_inundate_point(const SetupConst& c, int32_t ix, int32_t iy, const int32_t* kgrpnt,
                                  const real* depsav, real* setup2, real* dep2, uint32_t& ev) {
  const int32_t mxc = c.mxc, myc = c.myc;
  const int32_t indx = kg(kgrpnt, mxc, ix, iy);
  if (indx <= 1) return;
  if (!(dep2[indx - 1] <= c.depmin)) return;
  for (int32_t link = 1; link <= 4; ++link) {
    int32_t indxl = 0;
    bool neighb = true;
    if (link == 1) {
      if (ix == 1) neighb = false; else { indxl = kg(kgrpnt, mxc, ix - 1, iy); if (indxl <= 1) neighb = false; }
    } else if (link == 2) {
      if (iy == 1) neighb = false; else { indxl = kg(kgrpnt, mxc, ix, iy - 1); if (indxl <= 1) neighb = false; }
    } else if (link == 3) {
      if (ix == mxc) neighb = false; else { indxl = kg(kgrpnt, mxc, ix + 1, iy); if (indxl <= 1) neighb = false; }
    } else {
      if (iy == myc) neighb = false; else { indxl = kg(kgrpnt, mxc, ix, iy + 1); if (indxl <= 1) neighb = false; }
    }
    if (neighb) {
      if (depsav[indx - 1] + setup2[indxl - 1] > c.depmin) {
        setup2[indx - 1] = setup2[indxl - 1];
        dep2[indx - 1] = depsav[indx - 1] + setup2[indxl - 1];
        ev |= kSetupEvInundated;
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Serial reference executor: SETUPP exactly as the Fortran loops run.  Workspace: none (SETPDA is the caller's).
// Returns the event set; out_csetup receives CSETUP (1 when the SOR converged or the 1D path ran), out_iters the SOR
// iteration count of the last call.

struct SetupIo {
  const int32_t* kgrpnt;
  const real* ac2;
  const real* xcgrid;
  const real* ycgrid;
  const real* spcsig;
  const real* spcdir;
  const real* depsav;
  real* dep2;
  real* setup2;
  real* setpda;  // MCGRD x 23
};

struct SetupResult {
  uint32_t ev;
  int32_t csetup;
  int32_t sor_iters;
  int32_t idxmax;
  // SETUP2D's PRINT record (swancom1.ftn:12104-12121), read only by the host PRINT path (record-only, no math):
  // sor_ran = the SOR loop ran in this call, IT, ICONV, IAMOUT = INT(PNUMS(24)), RESM0, RESM, REPS = PNUMS(23)
  int32_t sor_ran;
  int32_t sor_iconv;
  int32_t sor_iamout;
  real sor_resm0;
  real sor_resm;
  real sor_reps;
};
#define SWG_SETUP_RESULT_INIT(ev, csetup) SetupResult{(ev), (csetup), 0, 0, 0, 0, 0, real(0.0f), real(0.0f), real(0.0f)}

// copies the SOR control state of a finished SETUP2D loop into the PRINT record
SWG_FN void setup_record_sor(SetupResult& r, int32_t it, int32_t iconv, int32_t iamout, real resm0, real resm, real reps) {
  r.sor_ran = 1;
  r.sor_iters = it;
  r.sor_iconv = iconv;
  r.sor_iamout = iamout;
  r.sor_resm0 = resm0;
  r.sor_resm = resm;
  r.sor_reps = reps;
}

// SETUP2D serial (swancom1.ftn:10503-12123): WFRCX/WFRCY = SETPDA(:,1..2), AMAT = SETPDA(:,6..14), RHS = SETPDA(:,15),
// JCTA = SETPDA(:,16..23); SETUP in/out.
SWG_FN SetupResult setup2d_serial(const SetupConst& c, const int32_t* kgrpnt, const real* xcg, const real* ycg,
                                  const real* depth, real* setpda, real* setup) {
  SetupResult res = SWG_SETUP_RESULT_INIT(0u, 1);
  const int32_t mxc = c.mxc, myc = c.myc, m = c.mcgrd;
  if (mxc < 2 || myc < 2) {
    res.ev |= kSetupEvDegenerate;
    return res;
  }
  real* wfrcx = setpda + pda(m, 1, 1);
  real* wfrcy = setpda + pda(m, 2, 1);
  real* amat = setpda + pda(m, 6, 1);
  real* rhs = setpda + pda(m, 15, 1);
  real* jcta = setpda + pda(m, 16, 1);
  for (int64_t k = 0; k < static_cast<int64_t>(m) * 9; ++k) amat[k] = real(0.0f);
  for (int64_t k = 0; k < static_cast<int64_t>(m) * 8; ++k) jcta[k] = real(0.0f);
  for (int32_t k = 0; k < m; ++k) rhs[k] = real(0.0f);
  for (int32_t iy = 1; iy <= myc; ++iy)
    for (int32_t ix = 1; ix <= mxc; ++ix) setup2d_jcta_point(c, ix, iy, kgrpnt, xcg, ycg, jcta);
  bool land = false;
  for (int32_t iy = 1; iy <= myc; ++iy)
    for (int32_t ix = 1; ix <= mxc; ++ix) {
      setup2d_assemble_point(c, ix, iy, kgrpnt, depth, wfrcx, wfrcy, jcta, amat, rhs);
      if (kg(kgrpnt, mxc, ix, iy) <= 1) land = true;
    }
  if (land) setup2d_land_row(m, amat, rhs);
  if (c.lsetup == 2) {
    for (int32_t iy = 1; iy <= myc; ++iy)
      for (int32_t ix = 1; ix <= mxc; ++ix)
        if (ix == 1 || ix == mxc || iy == 1 || iy == myc) setup2d_dirichlet_point(c, ix, iy, kgrpnt, depth, setup, amat, rhs);
  }
  SorCtl s = sor_begin(c);
  while (sor_head(s)) sor_tail(s, sor_sweep_serial(c, kgrpnt, amat, rhs, s.xom, setup));
  if (sor_finish(s, res.ev))
    for (int32_t k = 0; k < m; ++k) setup[k] = real(0.0f);
  res.csetup = s.csetup;
  setup_record_sor(res, s.it, s.iconv, s.iamout, s.resm0, s.resm, s.reps);
  return res;
}

SWG_FN SetupResult setupp_serial(const SetupConst& c, const SetupIo& io) {
  SetupResult res = SWG_SETUP_RESULT_INIT(0u, 1);
  const int32_t mxc = c.mxc, myc = c.myc, m = c.mcgrd;
  DepMax best{real(0.0f), -1, 0};
  for (int64_t k = 0; k < static_cast<int64_t>(m) * kMstpda; ++k) io.setpda[k] = real(0.0f);
  for (int32_t iy = 1; iy <= myc; ++iy)
    for (int32_t ix = 1; ix <= mxc; ++ix) {
      const int32_t indx = kg(io.kgrpnt, mxc, ix, iy);
      if (indx > 1 && io.dep2[indx - 1] > c.depmin) {
        if (io.depsav[indx - 1] > best.dep) best = DepMax{io.depsav[indx - 1], (iy - 1) * mxc + ix - 1, indx};
        setupp_radstress_point(c, indx, io.ac2, io.dep2, io.spcsig, io.spcdir, io.setpda);
      }
    }
  res.idxmax = best.indx;
  if (c.oned) {
    for (int32_t iy = 1; iy <= myc; ++iy) setupp_1d_row(c, iy, io.kgrpnt, io.dep2, io.setpda, io.setup2);
  } else {
    for (int32_t iy = 1; iy <= myc; ++iy)
      for (int32_t ix = 1; ix <= mxc; ++ix)
        setupp_force_point(c, ix, iy, io.kgrpnt, io.dep2, io.xcgrid, io.ycgrid, io.setpda);
    const SetupResult r2 = setup2d_serial(c, io.kgrpnt, io.xcgrid, io.ycgrid, io.dep2, io.setpda, io.setup2);
    res.ev |= r2.ev;
    res.csetup = r2.csetup;
    if (r2.sor_ran != 0) setup_record_sor(res, r2.sor_iters, r2.sor_iconv, r2.sor_iamout, r2.sor_resm0, r2.sor_resm, r2.sor_reps);
    if (r2.ev & kSetupEvDegenerate) return res;
  }
  if (c.lsetup == 1) {
    if (best.indx <= 0) {
      res.ev |= kSetupEvNoRefPoint;
    } else {
      const real s_updp = io.setup2[best.indx - 1];
      const real s_upcor = s_updp - c.psetup2;
      for (int32_t iy = 1; iy <= myc; ++iy)
        for (int32_t ix = 1; ix <= mxc; ++ix)
          setupp_shift_point(c, kg(io.kgrpnt, mxc, ix, iy), s_upcor, io.dep2, io.setup2, res.ev);
    }
  }
  for (int32_t iy = 1; iy <= myc; ++iy)
    for (int32_t ix = 1; ix <= mxc; ++ix) {
      const int32_t indx = kg(io.kgrpnt, mxc, ix, iy);
      if (indx > 1) io.dep2[indx - 1] = io.depsav[indx - 1] + io.setup2[indx - 1];
    }
  for (int32_t iy = 1; iy <= myc; ++iy)
    for (int32_t ix = 1; ix <= mxc; ++ix) setupp_inundate_point(c, ix, iy, io.kgrpnt, io.depsav, io.setup2, io.dep2, res.ev);
  return res;
}

}  // namespace setup
}  // namespace phys
}  // namespace swg
