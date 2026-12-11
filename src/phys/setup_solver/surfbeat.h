// Surfbeat (Infragravity Energy Model, LSRFB = 1) and piecewise-constant basis change CHGBAS: single-source SWG_FN
// point/row routines and exact serial reference executors (CUDA executors live in surfbeat_cuda.cuh).
//
// Provenance (pristine SWAN 41.51, external/swan4151/swan4151):
//   CHGBAS          swanser.ftn:5151-5395    piecewise-constant conservative x-basis change (periodic & non-periodic)
//   SwanIEMinitig   SwanIEM.ftn90:78-322     IG spectrum refill (UNIF & LOG via CHGBAS), SIGPOW, Ebig copy, W/S/N zero
//   SwanIEMmeanwav  SwanIEM.ftn90:324-486    HS (no tail), offshore E(id,is), uniform freq grid, CHGBAS -> E0
//   SwanIEMncalc    SwanIEM.ftn90:488-677    bichromatic short-wave pair threshold selection -> iwt, itt, iss, ntf
//   SwanIEMsrfbeat  SwanIEM.ftn90:679-1228   bound IG wave forcing, cross-shore evolution (flux + biphase), Ebig
//   KSCIP1          swanser.ftn:558-725      reused from src/phys/mud_ice.h (kscip1_point, verified 0 ULP)
//
// Array layouts match Fortran column-major storage:
//   KGRPNT(IX,IY)        kgrpnt[(IY-1)*MXC + (IX-1)]          (1-based INDX; INDX = 1 is land/dummy)
//   AC2(ID,IS,INDX)      ac2[(ID-1) + MDC*((IS-1) + MSC*(INDX-1))]
//   SPCDIR(ID,k)         spcdir[(k-1)*MDC + (ID-1)]           (k = 1..6)
//   E0(ID,IS)            e0[(ID-1) + MDC*(IS-1)]              (IS = 1..nf)
//   Ebig(ID,IF,INDX)     ebig[(ID-1) + MDC*((IF-1) + ntf*(INDX-1))]
//   SIGPOW(IS,p)         sigpow[(IS-1) + MSC*(p-1)]           (p = 1..6)
//
// Transcendentals use zero-ULP single-source strict helpers only (no libdevice transcendentals):
//   sinf/expf/logf       swg::math::strict::{sinf, expf, logf}
//   cosf                 swg::phys::obst_detail::cos_r
//   asinf/atanf          swg::phys::smath::{asinf_cr, atanf_cr}
//   NINT/FLOOR/CEILING   swg::phys::smath::{nint_i, floor_i, ceil_i}
// Single-source device subset (swg-kernels): raw pointers & PODs only, zero STL/alloc/I/O, zero bare double.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/mud_ice.h"
#include "phys/obstacles.h"
#include "phys/setup_solver/setup_math.h"

namespace swg {
namespace phys {
namespace srfb {

// Events (bit set, never silent masking).
enum : uint32_t {
  kChgbasEvNotIncreasing = 1u << 0,  // MSGERR(2): X2 not strictly increasing (swanser.ftn:5255-5256)
  kChgbasEvEndlessLoop = 1u << 1,    // MSGERR(2): IADD > 99 in periodic shift (swanser.ftn:5301-5310)
  kChgbasEvInterpErr = 1u << 2,      // MSGERR(3): RUPP < RLOW (swanser.ftn:5349-5352)
  kSrfbEvTooMuchMissing = 1u << 3,   // MSGERR(4): e_trs > 0.1 in SwanIEMncalc (SwanIEM.ftn90:649-652)
  kSrfbEvJdlMdcAlias = 1u << 4,      // jdl == MDC in SwanIEMsrfbeat:1201 (Ebig(MDC+1,jfl,ind) aliases flat off+1)
  kSrfbEvJdlOobGuard = 1u << 5,      // jdl == MDC && jfl == ntf && ind == mcgrd: Ebig(MDC+1,ntf,MCGRD) OOB guarded
  kSrfbEvJflOutOfRange = 1u << 6,    // jfl < 1 || jfl > ntf defensive guard
  kSrfbEvFreqTooShort = 1u << 7,     // SwanIEMinitig LOG: ntf > nf_avail (SwanIEM.ftn90:255 reads freq(1:ntf))
};

// ---------------------------------------------------------------------------------------------------------------
// CHGBAS — piecewise-constant conservative x-basis change (SWAN 41.51 swanser.ftn:5151-5395)

SWG_FN uint32_t chgbas_point(const real* x1, const real* x2, real period, const real* y1, real* y2, int32_t n1,
                             int32_t n2) {
  uint32_t ev = 0u;
  for (int32_t i2 = 0; i2 < n2; ++i2) y2[i2] = real(0.0f);
  if (n1 < 2 || n2 < 2) return ev;

  for (int32_t i2 = 1; i2 < n2; ++i2) {
    if (x2[i2] <= x2[i2 - 1]) ev |= kChgbasEvNotIncreasing;
  }

  // swanser.ftn:5259-5260
  const real x2lo = real(1.5f) * x2[0] - real(0.5f) * x2[1];
  const real x2hi = real(1.5f) * x2[n2 - 1] - real(0.5f) * x2[n2 - 2];

  // swanser.ftn:5265-5371
  for (int32_t i1 = 0; i1 < n1; ++i1) {
    if (smath::fabs_f(y1[i1]) < real(1.0e-20f)) continue;

    real x1a = (i1 == 0) ? (real(1.5f) * x1[0] - real(0.5f) * x1[1]) : (real(0.5f) * (x1[i1] + x1[i1 - 1]));
    real x1b = (i1 == n1 - 1) ? (real(1.5f) * x1[n1 - 1] - real(0.5f) * x1[n1 - 2])
                              : (real(0.5f) * (x1[i1] + x1[i1 + 1]));

    if (x1a > x1b) {
      const real rr = x1a;
      x1a = x1b;
      x1b = rr;
    }

    bool twice = false;
    if (period <= real(0.0f)) {
      if (x1a > x2hi) continue;
      if (x1b < x2lo) continue;
    } else {
      int32_t iadd = 0;
      while (x1b > x2hi) {
        x1a = x1a - period;
        x1b = x1b - period;
        ++iadd;
        if (iadd > 99) {
          ev |= kChgbasEvEndlessLoop;
          if (iadd > 10000) break;
        }
      }
      while (x1a < x2lo) {
        x1a = x1a + period;
        x1b = x1b + period;
        ++iadd;
        if (iadd > 99) {
          ev |= kChgbasEvEndlessLoop;
          if (iadd > 10000) break;
        }
      }
      if (x1a > x2hi) continue;
      if (x1b < x2lo) continue;
      if (x1a < x2lo && x1a + period < x2hi) twice = true;
      if (x1b > x2hi && x1b - period > x2lo) twice = true;
    }

    // label 100 loop (runs at most twice: initial + wrapped sector boundary)
    for (int32_t pass = 0; pass < 2; ++pass) {
      for (int32_t i2 = 0; i2 < n2; ++i2) {
        const real x2a = (i2 == 0) ? x2lo : (real(0.5f) * (x2[i2] + x2[i2 - 1]));
        const real x2b = (i2 == n2 - 1) ? x2hi : (real(0.5f) * (x2[i2] + x2[i2 + 1]));
        real rlow = real(0.0f);
        if (x1a < x2b) {
          rlow = (x1a > x2a) ? x1a : x2a;
        } else {
          continue;
        }
        real rupp = real(0.0f);
        if (x1b > x2a) {
          rupp = (x1b < x2b) ? x1b : x2b;
        } else {
          continue;
        }
        if (rupp < rlow) {
          ev |= kChgbasEvInterpErr;
        } else {
          y2[i2] = y2[i2] + y1[i1] * (rupp - rlow);
        }
      }
      if (!twice) break;
      if (x1a < x2lo) {
        x1a = x1a + period;
        x1b = x1b + period;
      }
      if (x1b > x2hi) {
        x1a = x1a - period;
        x1b = x1b - period;
      }
      twice = false;
    }
  }

  // swanser.ftn:5373-5383
  for (int32_t i2 = 0; i2 < n2; ++i2) {
    real cellen = real(0.0f);
    if (i2 == 0) {
      cellen = x2[1] - x2[0];
    } else if (i2 == n2 - 1) {
      cellen = x2[n2 - 1] - x2[n2 - 2];
    } else {
      cellen = real(0.5f) * (x2[i2 + 1] - x2[i2 - 1]);
    }
    y2[i2] = y2[i2] / cellen;
  }
  return ev;
}

// ---------------------------------------------------------------------------------------------------------------
// Constants & descriptors for SwanIEM routines

struct IemConst {
  int32_t mxc = 0, myc = 0, mcgrd = 0, mdc = 0, msc = 0;
  real depmin = real(0.05f);
  real dx = real(1.0f);
  real grav = real(9.81f);
  real pi = real(3.14159265358979323846f);
  real pi2 = real(6.28318530717958647692f);
  real ddir = real(0.0f);
  real frintf = real(0.0f);
  real rho = real(1025.0f);   // PWIND(17)
  real gamma = real(0.73f);   // PSURF(2)
  real dfiem = real(0.01f);   // module SwanIEM::dfiem
  real e_trsh = real(0.05f);  // module SwanIEM::e_trsh
  int32_t nmax = 3000;        // module SwanIEM::nmax
  int32_t sflog = 0;          // 0 = UNIF, 1 = LOG
};

struct IemPair {
  int32_t is1;  // 1-based into freq(1:nf) and E0(:,is1)
  int32_t id1;  // 1-based into SPCDIR(id1,3) and E0(id1,:)
  int32_t is2;
  int32_t id2;
  int32_t jfl;  // 1-based IG frequency bin = abs(nint(w_l/df))
};

// ---------------------------------------------------------------------------------------------------------------
// SwanIEMmeanwav (SWAN 41.51 SwanIEM.ftn90:324-486)

// Compute HS(indx) at one grid point from AC2(:,:,indx) (SwanIEM.ftn90:419-433).
SWG_FN real iem_meanwav_hs_point(int32_t mdc, int32_t msc, real frintf, real ddir, const real* spcsig,
                                 const real* ac2_pt) {
  real m0 = real(0.0f);
  for (int32_t is = 0; is < msc; ++is) {
    real s = real(0.0f);
    for (int32_t id = 0; id < mdc; ++id) s = s + ac2_pt[id + mdc * is];
    const real sig = spcsig[is];
    const real sum0 = ((s * (sig * sig)) * frintf) * ddir;
    m0 = m0 + sum0;
  }
  return (m0 > real(1.0e-8f)) ? (real(4.0f) * sqrt_r(m0)) : real(0.0f);
}

// Compute nf and uniform freq(1:nf) (SwanIEM.ftn90:450-460).
SWG_FN int32_t iem_meanwav_nf(const IemConst& c, const real* spcsig) {
  const real df = c.pi2 * c.dfiem;
  const real fmin = spcsig[0];
  const real fmax = spcsig[c.msc - 1];
  return smath::nint_i((fmax - fmin) / df) + 1;
}

SWG_FN void iem_meanwav_fill_freq(const IemConst& c, real fmin, int32_t nf, real* freq_out) {
  const real df = c.pi2 * c.dfiem;
  freq_out[0] = fmin;
  for (int32_t is = 1; is < nf; ++is) freq_out[is] = freq_out[is - 1] + df;
}

// Interpolate one direction id (0-based) of offshore variance density to E0(id, 1:nf) (SwanIEM.ftn90:437-482).
// Caller supplies scratch spec1[msc] and spec2[nf].
SWG_FN uint32_t iem_meanwav_dir_e0(const IemConst& c, int32_t id, int32_t nf, const real* spcsig, const real* freq,
                                   const real* ac2_offshore, real* spec1, real* spec2, real* e0_out) {
  const real df = c.pi2 * c.dfiem;
  for (int32_t is = 0; is < c.msc; ++is) {
    spec1[is] = ac2_offshore[id + c.mdc * is] * spcsig[is];
  }
  const uint32_t ev = chgbas_point(spcsig, freq, real(0.0f), spec1, spec2, c.msc, nf);
  for (int32_t is = 0; is < nf; ++is) {
    e0_out[id + c.mdc * is] = (((c.rho * c.grav) * spec2[is]) * df) * c.ddir;
  }
  return ev;
}

// Exact serial executor of SwanIEMmeanwav (SwanIEM.ftn90:412-485).
// Caller provides: hs_out[mcgrd], freq_out[nf], e0_out[mdc*nf], spec1_tmp[msc], spec2_tmp[nf].
SWG_FN uint32_t iem_meanwav_serial(const IemConst& c, const int32_t* kgrpnt, const real* ac2, const real* hsibc,
                                   const real* spcsig, real* hs_out, int32_t& nf_out, real* freq_out, real* e0_out,
                                   real* spec1_tmp, real* spec2_tmp) {
  int32_t last_offshore_ind = 0;
  for (int32_t iy = 0; iy < c.myc; ++iy) {
    for (int32_t ix = 0; ix < c.mxc; ++ix) {
      const int32_t indx = kgrpnt[iy * c.mxc + ix];
      const real* ac2_pt = ac2 + static_cast<size_t>(indx - 1) * static_cast<size_t>(c.mdc * c.msc);
      hs_out[indx - 1] = iem_meanwav_hs_point(c.mdc, c.msc, c.frintf, c.ddir, spcsig, ac2_pt);
      if (hsibc[indx - 1] > real(1.0e-25f)) last_offshore_ind = indx;
    }
  }
  nf_out = iem_meanwav_nf(c, spcsig);
  iem_meanwav_fill_freq(c, spcsig[0], nf_out, freq_out);
  uint32_t ev = 0u;
  if (last_offshore_ind > 0) {
    const real* ac2_off = ac2 + static_cast<size_t>(last_offshore_ind - 1) * static_cast<size_t>(c.mdc * c.msc);
    for (int32_t id = 0; id < c.mdc; ++id) {
      ev |= iem_meanwav_dir_e0(c, id, nf_out, spcsig, freq_out, ac2_off, spec1_tmp, spec2_tmp, e0_out);
    }
  } else {
    for (int32_t i = 0; i < c.mdc * nf_out; ++i) e0_out[i] = real(0.0f);
  }
  return ev;
}

// ---------------------------------------------------------------------------------------------------------------
// SwanIEMncalc (SWAN 41.51 SwanIEM.ftn90:488-677)

struct IemNcalcResult {
  int32_t ntf = 0;
  int32_t nnf = 0;
  int32_t nif = 0;
  int32_t nff = 0;
  int32_t nic = 0;
  real e_trs = real(0.0f);
  uint32_t ev = 0u;
};

// Exact serial/single-thread executor of SwanIEMncalc (SwanIEM.ftn90:583-676).
// Caller supplies: iwt_out[mdc*nf], itt_out[mdc*nf], iss_out[nnf_cap], iw_tmp[nnf_cap]
// where nnf_cap >= ceiling((freq[nf-1]/pi2)/dfiem).
SWG_FN IemNcalcResult iem_ncalc_exec(const IemConst& c, int32_t nf, const real* freq, const real* e0, int32_t* iwt_out,
                                     int32_t* itt_out, int32_t* iss_out, int32_t* iw_tmp) {
  IemNcalcResult r;
  const real flow = freq[0] / c.pi2;
  const real fhig = freq[nf - 1] / c.pi2;
  r.ntf = smath::ceil_i(flow / c.dfiem);
  r.nnf = smath::ceil_i(fhig / c.dfiem);

  // maxval(E0) (SwanIEM.ftn90:609)
  real emax = e0[0];
  const int32_t tot = c.mdc * nf;
  for (int32_t i = 1; i < tot; ++i) {
    if (e0[i] > emax) emax = e0[i];
  }

  const real d_trs = real(0.01f);
  int32_t nic = 1000000;
  real e_trs = real(0.01f);
  int32_t nif = 0;

  // SwanIEM.ftn90:616-647
  while (nic > c.nmax || e_trs < c.e_trsh) {
    const real thr = e_trs * emax;
    int32_t k = 0;
    for (int32_t j = 0; j < r.nnf; ++j) iw_tmp[j] = 0;
    for (int32_t id = 1; id <= c.mdc; ++id) {
      for (int32_t is = 1; is <= nf; ++is) {
        if (e0[(id - 1) + c.mdc * (is - 1)] > thr) {
          iwt_out[k] = is;
          itt_out[k] = id;
          ++k;
          if (is >= 1 && is <= r.nnf) ++iw_tmp[is - 1];
        }
      }
    }
    nif = k;
    nic = 0;
    for (int32_t j = 1; j <= r.nnf - 1; ++j) {
      const int32_t jhi = (j + r.ntf < r.nnf) ? (j + r.ntf) : r.nnf;
      int32_t s = 0;
      for (int32_t m = j + 1; m <= jhi; ++m) s += iw_tmp[m - 1];
      nic += iw_tmp[j - 1] * s;
    }
    e_trs = e_trs + d_trs;
  }

  if (e_trs > real(0.1f)) r.ev |= kSrfbEvTooMuchMissing;

  int32_t nff = 0;
  for (int32_t j = 0; j < r.nnf; ++j) {
    if (iw_tmp[j] > 0) {
      iss_out[nff] = iw_tmp[j];
      ++nff;
    }
  }
  r.nif = nif;
  r.nff = nff;
  r.nic = nic;
  r.e_trs = e_trs;
  return r;
}

// ---------------------------------------------------------------------------------------------------------------
// SwanIEMsrfbeat (SWAN 41.51 SwanIEM.ftn90:679-1228)

// Step 1: point cg(ind) and n(ind) from local Tm-1,0 (SwanIEM.ftn90:899-933).
SWG_FN void iem_srfbeat_cg_n_point(const IemConst& c, real deploc, const real* spcsig, const real* ac2_pt,
                                   real& cg_out, real& n_out) {
  if (deploc > c.depmin) {
    real m0 = real(0.0f);
    real m1 = real(0.0f);
    for (int32_t is = 0; is < c.msc; ++is) {
      real s = real(0.0f);
      for (int32_t id = 0; id < c.mdc; ++id) s = s + ac2_pt[id + c.mdc * is];
      const real sig = spcsig[is];
      const real sum0 = ((s * (sig * sig)) * c.frintf) * c.ddir;
      m0 = m0 + sum0;
      m1 = m1 + sum0 / sig;
    }
    const real wm = (m0 > real(1.0e-8f) && m1 > real(1.0e-8f)) ? (m0 / m1) : real(10.0f);
    const DispParams dp = kscip1_point(wm, deploc, c.grav);
    cg_out = dp.cg;
    n_out = dp.n;
  } else {
    cg_out = real(0.0f);
  }
}

// Enumerate all active bichromatic pairs (j, k) in exact serial (floop, sloop) order (SwanIEM.ftn90:937-966,1173).
SWG_FN int32_t iem_srfbeat_enum_pairs(const IemConst& c, int32_t ntf, int32_t nif, int32_t nff, const int32_t* iwt,
                                      const int32_t* itt, const int32_t* iss, const real* freq, IemPair* pairs_out,
                                      int32_t max_pairs) {
  if (nif <= 0 || nff <= 0) return 0;
  const real df = (real(2.0f) * c.pi) * c.dfiem;
  const real max_df = static_cast<real>(ntf) * df;
  const int32_t j_end = nif - iss[nff - 1];
  int32_t np = 0;
  for (int32_t j = 1; j <= j_end; ++j) {
    const int32_t is1 = iwt[j - 1];
    const int32_t id1 = itt[j - 1];
    const real w1 = freq[is1 - 1];
    for (int32_t k = j; k <= nif; ++k) {
      const int32_t is2 = iwt[k - 1];
      const int32_t id2 = itt[k - 1];
      const real w2 = freq[is2 - 1];
      const real deltaf = smath::fabs_f(w1 - w2);
      if (deltaf > real(0.0f) && !(deltaf > max_df)) {
        const int32_t jfl_raw = smath::nint_i(deltaf / df);
        const int32_t jfl = jfl_raw < 0 ? -jfl_raw : jfl_raw;
        if (pairs_out != nullptr && np < max_pairs) {
          pairs_out[np] = IemPair{is1, id1, is2, id2, jfl};
        }
        ++np;
      }
    }
  }
  return np;
}

// Per-point forcing outputs of SwanIEMsrfbeat (SwanIEM.ftn90:980-1066).
struct IemPointForce {
  real thetab;
  real costb;
  real sintb;
  real cgx;
  real kblx;
  real f1;
  real f2;
  real f3;
  real kbly_west;  // valid when is_west && wet
};

// Compute phase velocity ci1, ci2 at west boundary point indf (SwanIEM.ftn90:984-995).
SWG_FN void iem_srfbeat_west_ci(const IemConst& c, real w1, real w2, real deploc, real& ci1, real& ci2) {
  const real k1 = kscip1_point(w1, deploc, c.grav).k;
  const real k2 = kscip1_point(w2, deploc, c.grav).k;
  ci1 = w1 / k1;
  ci2 = w2 / k2;
}

// Compute forcing fields at one grid point (ix, iy) for one active pair (SwanIEM.ftn90:980-1066).
SWG_FN IemPointForce iem_srfbeat_forcing_point(const IemConst& c, real w1, real w2, real sinth1, real sinth2, real e1,
                                               real ci1, real ci2, int32_t ind, bool is_west, real deploc, real cg_loc,
                                               real n_loc, real hs_loc, real hs_west) {
  IemPointForce out{real(0.0f), real(1.0f), real(0.0f), real(0.0f), real(0.0f),
                    real(0.0f), real(0.0f), real(0.0f), real(0.0f)};
  if (ind > 1 && deploc > c.depmin) {
    const real k1 = kscip1_point(w1, deploc, c.grav).k;
    const real k2 = kscip1_point(w2, deploc, c.grav).k;
    const real c1 = w1 / k1;
    const real c2 = w2 / k2;
    const real c1_ref = is_west ? c1 : ci1;
    const real c2_ref = is_west ? c2 : ci2;

    const real theta1 = smath::asinf_cr((c1 * sinth1) / c1_ref);
    const real theta2 = smath::asinf_cr((c2 * sinth2) / c2_ref);
    const real st1 = math::strict::sinf(theta1);
    const real ct1 = obst_detail::cos_r(theta1);
    const real st2 = math::strict::sinf(theta2);
    const real ct2 = obst_detail::cos_r(theta2);
    const real dtheta = (theta2 - theta1) + c.pi;

    const real thetam = smath::atanf_cr((k1 * st1 + k2 * st2) / (k1 * ct1 + k2 * ct2));
    const real costm = obst_detail::cos_r(thetam);
    const real sintm = math::strict::sinf(thetam);

    const real tb = smath::atanf_cr((k1 * st1 - k2 * st2) / (k1 * ct1 - k2 * ct2));
    const real ctb = obst_detail::cos_r(tb);
    const real stb = math::strict::sinf(tb);

    out.thetab = tb;
    out.costb = ctb;
    out.sintb = stb;
    out.cgx = cg_loc * costm;

    const real kl = sqrt_r((k1 * k1 + k2 * k2) + (((real(2.0f) * k1) * k2) * obst_detail::cos_r(dtheta)));
    out.kblx = kl * ctb;
    if (is_west) out.kbly_west = kl * stb;

    real ev = ((e1 * hs_loc) * hs_loc) / (hs_west * hs_west);
    const real hmax = c.gamma * deploc;
    const real hr = hmax / hs_loc;
    const real qb = math::strict::expf(-(hr * hr));
    const real one_m_qb = real(1.0f) - qb;
    ev = ev * (one_m_qb > real(0.01f) ? one_m_qb : real(0.01f));

    const real shatxx = (n_loc * (costm * costm + real(1.0f)) - real(0.5f)) * ev;
    const real shatxy = ((n_loc * sintm) * costm) * ev;
    const real shatyy = (n_loc * (sintm * sintm + real(1.0f)) - real(0.5f)) * ev;

    out.f1 = shatxx / c.rho;
    out.f2 = shatxy / c.rho;
    out.f3 = shatyy / c.rho;
  }
  return out;
}

// Compute directional bin jdl (1..MDC) and split weights (w0, w1) for one wet point (SwanIEM.ftn90:1189-1202).
SWG_FN void iem_srfbeat_deposit_weights(const IemConst& c, real thetab_loc, real z_loc, int32_t& jdl_out, real& w0_out,
                                        real& w1_out) {
  const real dth = c.ddir;
  const real hdth = real(0.5f) * dth;
  const real idth = (thetab_loc - hdth) / dth;
  const int32_t fl_idth = smath::floor_i(idth);
  int32_t jdl = fl_idth + 1;
  if (jdl < 1) jdl = jdl + c.mdc;
  const real fdb = idth - static_cast<real>(fl_idth);
  const real az = smath::fabs_f(z_loc);
  const real az2 = az * az;
  const real a0 = ((real(1.0f) - fdb) * real(0.5f)) * az2;
  const real a1 = (fdb * real(0.5f)) * az2;
  jdl_out = jdl;
  w0_out = (a0 > real(0.0f)) ? a0 : real(0.0f);
  w1_out = (a1 > real(0.0f)) ? a1 : real(0.0f);
}

// Evolution march along one row iy (0-based) for one active pair (SwanIEM.ftn90:1076-1168, 1182-1205).
// Input per-point forcing arrays are indexed by ix (0..mxc-1) for this row iy (stride 1).
// Writes jdl_row[ix] (0 if dry/land, else 1..MDC), w0_row[ix], w1_row[ix].
SWG_FN void iem_srfbeat_evolve_row(const IemConst& c, real w_l, real kbly, const int32_t* kgrpnt_row, const real* dep2,
                                   const real* cg, const real* thetab_row, const real* costb_row, const real* sintb_row,
                                   const real* cgx_row, const real* kblx_row, const real* f1_row, const real* f2_row,
                                   const real* f3_row, int32_t* jdl_row, real* w0_row, real* w1_row) {
  const int32_t indf = kgrpnt_row[0];
  real deploc = dep2[indf - 1];
  const real kblx0 = kblx_row[0];
  const real gd0 = c.grav * deploc;
  real mu = real(1.0f) - (w_l * w_l - (gd0 * kbly) * kbly) / ((gd0 * kblx0) * kblx0);
  const real eta0 = (f1_row[0] + ((real(2.0f) * f2_row[0]) * kbly) / kblx0) / ((mu * c.grav) * deploc);
  real z_cur = smath::fabs_f(eta0);
  real ut_prev = (cg[indf - 1] * z_cur) / deploc;
  real fluxb = ((((real(0.5f) * c.rho) * cgx_row[0]) * deploc) * ut_prev) * ut_prev;
  real biph = real(0.0f);
  real sinbp = real(0.0f);
  real cosbp = real(1.0f);

  if (indf > 1 && deploc > c.depmin) {
    iem_srfbeat_deposit_weights(c, thetab_row[0], z_cur, jdl_row[0], w0_row[0], w1_row[0]);
  } else {
    jdl_row[0] = 0;
    w0_row[0] = real(0.0f);
    w1_row[0] = real(0.0f);
  }

  for (int32_t ix = 1; ix < c.mxc; ++ix) {
    const int32_t ind = kgrpnt_row[ix];
    const int32_t indl = kgrpnt_row[ix - 1];
    deploc = dep2[ind - 1];
    if (ind > 1 && deploc > c.depmin) {
      const real ub = ut_prev * costb_row[ix];
      const real vb = ut_prev * sintb_row[ix];
      const real rt =
          (((real(0.5f) * c.rho) * ((kblx_row[ix] * ub) * f1_row[ix] + (kbly * vb) * f2_row[ix])) * sinbp);
      fluxb = fluxb + c.dx * rt;
      const real ut_cur = sqrt_r((real(2.0f) * smath::fabs_f(fluxb)) / ((c.rho * cgx_row[ix]) * deploc));
      z_cur = (ut_cur * deploc) / cg[ind - 1];
      const real gd = c.grav * deploc;
      mu = real(1.0f) - (w_l * w_l - (gd * kbly) * kbly) / ((gd * kblx_row[ix]) * kblx_row[ix]);
      const real t1 = (real(-0.5f) * kblx_row[ix]) * mu;
      const real rval = (c.grav * deploc) * smath::fabs_f(z_cur);
      const real t2 = (real(0.5f) * f1_row[ix]) / rval;
      const real t4 = f2_row[ix] / rval;
      const real t6 = (real(0.5f) * f3_row[ix]) / rval;
      const real f1x = (f1_row[ix] - f1_row[ix - 1]) / c.dx;
      const real cgdx = ((cg[ind - 1] / costb_row[ix]) - (cg[indl - 1] / costb_row[ix - 1])) / c.dx;
      const real t3 = (real(2.0f) * f1x) / f1_row[ix] - (costb_row[ix] * cgdx) / cg[ind - 1];
      const real f2x = (f2_row[ix] - f2_row[ix - 1]) / c.dx;
      real t5 = real(0.0f);
      if (f2_row[ix] != real(0.0f) || (f2x != real(0.0f) && kbly != real(0.0f))) {
        t5 = ((f2x / f2_row[ix]) * kbly) / kblx_row[ix];
      }
      const real cphi = ((t1 + t2 * (kblx_row[ix] * cosbp - t3 * sinbp)) + t4 * (kbly * cosbp - t5 * sinbp)) -
                        t6 * (((kbly * kbly) / kblx_row[ix]) * sinbp);
      biph = biph + c.dx * cphi;
      sinbp = math::strict::sinf(biph);
      cosbp = obst_detail::cos_r(biph);
      ut_prev = ut_cur;
      iem_srfbeat_deposit_weights(c, thetab_row[ix], z_cur, jdl_row[ix], w0_row[ix], w1_row[ix]);
    } else {
      ut_prev = real(0.0f);
      jdl_row[ix] = 0;
      w0_row[ix] = real(0.0f);
      w1_row[ix] = real(0.0f);
    }
  }
}

// Scratch buffers for iem_srfbeat_serial (caller-allocated, all length >= mxc*myc except cg/n length mcgrd).
struct IemSrfbeatScratch {
  real* cg;      // mcgrd
  real* n;       // mcgrd
  real* thetab;  // mxc * myc
  real* costb;   // mxc * myc
  real* sintb;   // mxc * myc
  real* cgx;     // mxc * myc
  real* kblx;    // mxc * myc
  real* f1;      // mxc * myc
  real* f2;      // mxc * myc
  real* f3;      // mxc * myc
  int32_t* jdl;  // mxc
  real* w0;      // mxc
  real* w1;      // mxc
};

// Exact serial reference executor of SwanIEMsrfbeat (SwanIEM.ftn90:855-1227).
SWG_FN uint32_t iem_srfbeat_serial(const IemConst& c, int32_t ntf, int32_t nif, int32_t nff, const int32_t* iwt,
                                   const int32_t* itt, const int32_t* iss, const real* freq, const real* e0,
                                   const real* hs, const real* ac2, const real* dep2, const real* spcdir,
                                   const int32_t* kgrpnt, const real* spcsig, IemSrfbeatScratch sc, real* ebig_out) {
  uint32_t ev = 0u;
  const size_t total_ebig =
      static_cast<size_t>(c.mdc) * static_cast<size_t>(ntf) * static_cast<size_t>(c.mcgrd);
  for (size_t i = 0; i < total_ebig; ++i) ebig_out[i] = real(0.0f);

  sc.cg[0] = real(0.0f);
  sc.n[0] = real(0.0f);
  for (int32_t ind = 2; ind <= c.mcgrd; ++ind) {
    const real* ac2_pt = ac2 + static_cast<size_t>(ind - 1) * static_cast<size_t>(c.mdc * c.msc);
    iem_srfbeat_cg_n_point(c, dep2[ind - 1], spcsig, ac2_pt, sc.cg[ind - 1], sc.n[ind - 1]);
  }
  if (nif <= 0 || nff <= 0) return ev;

  const real df = (real(2.0f) * c.pi) * c.dfiem;
  const real max_df = static_cast<real>(ntf) * df;
  const int32_t j_end = nif - iss[nff - 1];
  const real* sinth_arr = spcdir + 2 * c.mdc;  // SPCDIR(:,3)

  for (int32_t j = 1; j <= j_end; ++j) {
    const int32_t is1 = iwt[j - 1];
    const int32_t id1 = itt[j - 1];
    const real sinth1 = sinth_arr[id1 - 1];
    const real w1 = freq[is1 - 1];

    for (int32_t k = j; k <= nif; ++k) {
      const int32_t is2 = iwt[k - 1];
      const int32_t id2 = itt[k - 1];
      const real sinth2 = sinth_arr[id2 - 1];
      const real w2 = freq[is2 - 1];
      const real deltaf = smath::fabs_f(w1 - w2);
      if (!(deltaf > real(0.0f) && !(deltaf > max_df))) continue;

      const real w_l = deltaf;
      const real e1 = real(2.0f) * sqrt_r(e0[(id1 - 1) + c.mdc * (is1 - 1)] * e0[(id2 - 1) + c.mdc * (is2 - 1)]);
      real kbly = real(0.0f);
      real ci1 = real(1.0f);
      real ci2 = real(1.0f);

      for (int32_t iy = 0; iy < c.myc; ++iy) {
        const int32_t indf = kgrpnt[iy * c.mxc];
        const real hs_west = hs[indf - 1];
        for (int32_t ix = 0; ix < c.mxc; ++ix) {
          const int32_t pt = iy * c.mxc + ix;
          const int32_t ind = kgrpnt[pt];
          const real deploc = dep2[ind - 1];
          const bool is_west = (ind == indf);
          if (is_west && ind > 1 && deploc > c.depmin) {
            iem_srfbeat_west_ci(c, w1, w2, deploc, ci1, ci2);
          }
          const IemPointForce pf = iem_srfbeat_forcing_point(c, w1, w2, sinth1, sinth2, e1, ci1, ci2, ind, is_west,
                                                             deploc, sc.cg[ind - 1], sc.n[ind - 1], hs[ind - 1],
                                                             hs_west);
          sc.thetab[pt] = pf.thetab;
          sc.costb[pt] = pf.costb;
          sc.sintb[pt] = pf.sintb;
          sc.cgx[pt] = pf.cgx;
          sc.kblx[pt] = pf.kblx;
          sc.f1[pt] = pf.f1;
          sc.f2[pt] = pf.f2;
          sc.f3[pt] = pf.f3;
          if (is_west && ind > 1 && deploc > c.depmin) kbly = pf.kbly_west;
        }
      }

      const int32_t jfl_raw = smath::nint_i(w_l / df);
      const int32_t jfl = jfl_raw < 0 ? -jfl_raw : jfl_raw;
      if (jfl < 1 || jfl > ntf) {
        ev |= kSrfbEvJflOutOfRange;
        continue;
      }

      for (int32_t iy = 0; iy < c.myc; ++iy) {
        const int32_t row = iy * c.mxc;
        iem_srfbeat_evolve_row(c, w_l, kbly, kgrpnt + row, dep2, sc.cg, sc.thetab + row, sc.costb + row, sc.sintb + row,
                               sc.cgx + row, sc.kblx + row, sc.f1 + row, sc.f2 + row, sc.f3 + row, sc.jdl, sc.w0,
                               sc.w1);
        for (int32_t ix = 0; ix < c.mxc; ++ix) {
          const int32_t jdl = sc.jdl[ix];
          if (jdl <= 0) continue;
          const int32_t ind = kgrpnt[row + ix];
          const size_t off =
              static_cast<size_t>((ind - 1) * ntf + (jfl - 1)) * static_cast<size_t>(c.mdc) +
              static_cast<size_t>(jdl - 1);
          ebig_out[off] = ebig_out[off] + sc.w0[ix];
          if (jdl == c.mdc) ev |= kSrfbEvJdlMdcAlias;
          if (off + 1u < total_ebig) {
            ebig_out[off + 1u] = ebig_out[off + 1u] + sc.w1[ix];
          } else {
            ev |= kSrfbEvJdlOobGuard;
          }
        }
      }
    }
  }
  return ev;
}

// ---------------------------------------------------------------------------------------------------------------
// SwanIEMinitig (SWAN 41.51 SwanIEM.ftn90:78-322)

struct IemInitigHeader {
  int32_t msc_ig = 0;
  real frintf_ig = real(0.0f);
  real frinth_ig = real(0.0f);
};

// Compute new IG frequency grid dimensions and SPCSIG/SIGPOW (SwanIEM.ftn90:172-281).
SWG_FN IemInitigHeader iem_initig_plan(const IemConst& c, int32_t ntf, real spcsig1_old) {
  IemInitigHeader h;
  const real df = c.pi2 * c.dfiem;
  if (c.sflog == 0) {
    h.msc_ig = ntf;
    h.frintf_ig = c.frintf;
    h.frinth_ig = real(0.0f);  // unchanged in UNIF mode
  } else {
    const real slow = df;
    const real shig = spcsig1_old;
    h.msc_ig = smath::nint_i(math::strict::logf(shig / slow) / c.frintf) + 1;
    h.frintf_ig = math::strict::logf(shig / slow) / static_cast<real>(h.msc_ig - 1);
    const real sfac = math::strict::expf(h.frintf_ig);
    h.frinth_ig = sqrt_r(sfac);
  }
  return h;
}

SWG_FN void iem_initig_fill_spcsig_sigpow(const IemConst& c, const IemInitigHeader& h, real* spcsig_out,
                                          real* sigpow_out) {
  const real df = c.pi2 * c.dfiem;
  if (c.sflog == 0) {
    spcsig_out[0] = df;
    for (int32_t is = 1; is < h.msc_ig; ++is) spcsig_out[is] = spcsig_out[is - 1] + df;
  } else {
    const real sfac = math::strict::expf(h.frintf_ig);
    spcsig_out[0] = df;
    for (int32_t is = 1; is < h.msc_ig; ++is) spcsig_out[is] = spcsig_out[is - 1] * sfac;
  }
  for (int32_t is = 0; is < h.msc_ig; ++is) {
    const real s1 = spcsig_out[is];
    const real s2 = s1 * s1;
    const real s3 = s1 * s2;
    const real s4 = s1 * s3;
    const real s5 = s1 * s4;
    const real s6 = s1 * s5;
    sigpow_out[is + 0 * h.msc_ig] = s1;
    sigpow_out[is + 1 * h.msc_ig] = s2;
    sigpow_out[is + 2 * h.msc_ig] = s3;
    sigpow_out[is + 3 * h.msc_ig] = s4;
    sigpow_out[is + 4 * h.msc_ig] = s5;
    sigpow_out[is + 5 * h.msc_ig] = s6;
  }
}

// Fill AC2(:, :, indx) and Ebig_out(:, :, indx) for one (indx, id) (1-based indx, 0-based id).
// SwanIEM.ftn90:197-263, 289.
// Note SwanIEM.ftn90:255 verbatim: CHGBAS receives module `freq` (first ntf entries), while spec1 divides by `freqs`.
SWG_FN uint32_t iem_initig_point_dir(const IemConst& c, int32_t ntf, int32_t msc_ig, int32_t indx, int32_t id,
                                     const real* freq_mod, const real* freqs_unif, const real* spcsig_ig,
                                     const real* ebig_in, real* spec1_tmp, real* spec2_tmp, real* ac2_out,
                                     real* ebig_out) {
  const real df = c.pi2 * c.dfiem;
  const real denom_df_ddir = df * c.ddir;
  const size_t base_in = static_cast<size_t>(indx - 1) * static_cast<size_t>(c.mdc * ntf);
  const size_t base_out = static_cast<size_t>(indx - 1) * static_cast<size_t>(c.mdc * msc_ig);
  uint32_t ev = 0u;
  if (c.sflog == 0) {
    for (int32_t is = 0; is < msc_ig; ++is) {
      const real v = (ebig_in[base_in + static_cast<size_t>(id + c.mdc * is)] / spcsig_ig[is]) / denom_df_ddir;
      ac2_out[base_out + static_cast<size_t>(id + c.mdc * is)] = v;
      ebig_out[base_out + static_cast<size_t>(id + c.mdc * is)] = v;
    }
  } else {
    for (int32_t is = 0; is < ntf; ++is) {
      spec1_tmp[is] = (ebig_in[base_in + static_cast<size_t>(id + c.mdc * is)] / freqs_unif[is]) / denom_df_ddir;
    }
    ev = chgbas_point(freq_mod, spcsig_ig, real(0.0f), spec1_tmp, spec2_tmp, ntf, msc_ig);
    for (int32_t is = 0; is < msc_ig; ++is) {
      const real v = spec2_tmp[is];
      ac2_out[base_out + static_cast<size_t>(id + c.mdc * is)] = v;
      ebig_out[base_out + static_cast<size_t>(id + c.mdc * is)] = v;
    }
  }
  return ev;
}

// Exact serial reference executor of SwanIEMinitig (SwanIEM.ftn90:172-321).
// Caller supplies: spcsig_out[msc_ig], sigpow_out[msc_ig*6], ac2_out[mdc*msc_ig*mcgrd], ebig_out[mdc*msc_ig*mcgrd],
// freqs_tmp[ntf], spec1_tmp[ntf], spec2_tmp[msc_ig].
SWG_FN uint32_t iem_initig_serial(const IemConst& c, int32_t ntf, int32_t nf_avail, real spcsig1_old,
                                  const int32_t* kgrpnt, const real* freq_mod, const real* ebig_in,
                                  IemInitigHeader& hdr_out, real* spcsig_out, real* sigpow_out, real* ac2_out,
                                  real* ebig_out, real* freqs_tmp, real* spec1_tmp, real* spec2_tmp) {
  uint32_t ev = 0u;
  hdr_out = iem_initig_plan(c, ntf, spcsig1_old);
  iem_initig_fill_spcsig_sigpow(c, hdr_out, spcsig_out, sigpow_out);
  const real df = c.pi2 * c.dfiem;
  if (c.sflog != 0) {
    if (ntf > nf_avail) ev |= kSrfbEvFreqTooShort;
    freqs_tmp[0] = df;
    for (int32_t is = 1; is < ntf; ++is) freqs_tmp[is] = freqs_tmp[is - 1] + df;
  }
  for (int32_t indx = 1; indx <= c.mcgrd; ++indx) {
    for (int32_t id = 0; id < c.mdc; ++id) {
      ev |= iem_initig_point_dir(c, ntf, hdr_out.msc_ig, indx, id, freq_mod, freqs_tmp, spcsig_out, ebig_in, spec1_tmp,
                                 spec2_tmp, ac2_out, ebig_out);
    }
  }
  // Zero W, S, N boundaries on AC2 (SwanIEM.ftn90:299-320)
  const size_t stride = static_cast<size_t>(c.mdc * hdr_out.msc_ig);
  for (int32_t iy = 0; iy < c.myc; ++iy) {
    const int32_t indx = kgrpnt[iy * c.mxc];
    real* dst = ac2_out + static_cast<size_t>(indx - 1) * stride;
    for (size_t k = 0; k < stride; ++k) dst[k] = real(0.0f);
  }
  for (int32_t ix = 0; ix < c.mxc; ++ix) {
    const int32_t inds = kgrpnt[ix];
    real* dsts = ac2_out + static_cast<size_t>(inds - 1) * stride;
    for (size_t k = 0; k < stride; ++k) dsts[k] = real(0.0f);
    const int32_t indn = kgrpnt[(c.myc - 1) * c.mxc + ix];
    real* dstn = ac2_out + static_cast<size_t>(indn - 1) * stride;
    for (size_t k = 0; k < stride; ++k) dstn[k] = real(0.0f);
  }
  return ev;
}

}  // namespace srfb
}  // namespace phys
}  // namespace swg
