// FFTPACK 5.1 complex 2-D FFT (double precision) as used by SWAN 41.51 quasi-coherent modelling
// (lane stage2-qcm-gen4, M-S2D). Single-source CPU/CUDA, templated on the Lane abstraction (core/lane.h):
// SerialLane on the CPU, BlockLane on CUDA (one CTA per point task, threads stride over independent butterflies,
// block barriers between dependent phases). Every butterfly keeps FFTPACK's expression and evaluation order with
// explicit-rounding FP64 primitives (math/bits.h), so the result is bitwise the one of the pinned serial oracle
// (gfortran 14.3 -O, x86-64 baseline, no FMA) on every backend and for every thread count.
//
// Provenance (SWAN 41.51 fftpack51.ftn90):
//   cfft2f  2169-2314   cfft2b  2024-2168   cfftmf 2559-2694   cfftmb 2422-2558   cfft2i 2315-2421 (host)
//   cmfm1f  4610-4704   cmfm1b  4515-4609   cfftmi 2695-2775 (host)  r8_mcfti1 / r8_factor / r8_tables (host)
//   cmf2kf  2884-3003   cmf2kb  2776-2883   cmf3kf 3140-3295   cmf3kb 3004-3139
//   cmf4kf  3450-3625   cmf4kb  3296-3449   cmf5kf 3826-4061   cmf5kb 3626-3825
//   cmfgkf  4281-4514   cmfgkb  4062-4280
// Callers: SwanQCM.ftn90:893,914 (SWQCDFT), 1110,1131 (SWQCUFT) cfft2f; 2598 (SWQCSURF) cfft2b, 2626 cfft2f;
// swancom1.ftn:1316,1356 cfft2i.
//
// Array conventions: a complex(kind=8) array is an interleaved double array (re, im). Fortran's
// cc(2,in1,l1,ido,ip) / ch(2,in2,l1,ip,ido) / wa(ido,ip-1,2) / cc1(2,in1,lid,ip) are addressed through the
// index helpers below with 1-based Fortran subscripts (linear address arithmetic, exactly as gfortran: the
// first extent in1 = inc is smaller than the m1 range for lot > 1, which Fortran never bound-checks).
//
// Host-only (not SWG_FN): cfft2i and the size plan, which need double log/cos/sin from the host libm
// (glibc 2.44, the same libm the oracle executes); the device consumes the initialised wsave and the plan.
// Device side: no allocation, I/O, exceptions, virtuals, STL, statics or globals. xerfft's message on stdout is
// the only oracle side effect not reproduced (the returned ier is).
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/lane.h"
#include "math/bits.h"

#include <cmath>

namespace swg {
namespace phys {
namespace qcm {
namespace fft {

namespace d = swg::math::detail;

// ---------------------------------------------------------------------------------------------------------
// Fortran address helpers (1-based subscripts -> 0-based double offsets)
// ---------------------------------------------------------------------------------------------------------
// cc(2,in1,l1,ido,ip): (r, m1, k, i, j)
SWG_FN int64_t at_cc(int32_t r, int32_t m1, int32_t k, int32_t i, int32_t j, int32_t in1, int32_t l1, int32_t ido) {
  return static_cast<int64_t>(r - 1) +
         2 * (static_cast<int64_t>(m1 - 1) +
              static_cast<int64_t>(in1) * (static_cast<int64_t>(k - 1) +
                                           static_cast<int64_t>(l1) * (static_cast<int64_t>(i - 1) +
                                                                       static_cast<int64_t>(ido) * (j - 1))));
}
// ch(2,in2,l1,ip,ido): (r, m2, k, j, i)
SWG_FN int64_t at_ch(int32_t r, int32_t m2, int32_t k, int32_t j, int32_t i, int32_t in2, int32_t l1, int32_t ip) {
  return static_cast<int64_t>(r - 1) +
         2 * (static_cast<int64_t>(m2 - 1) +
              static_cast<int64_t>(in2) * (static_cast<int64_t>(k - 1) +
                                           static_cast<int64_t>(l1) * (static_cast<int64_t>(j - 1) +
                                                                       static_cast<int64_t>(ip) * (i - 1))));
}
// cc1(2,in1,lid,ip) / ch1(2,in2,lid,ip): (r, m, ki, j)
SWG_FN int64_t at_c1(int32_t r, int32_t m, int32_t ki, int32_t j, int32_t in, int32_t lid) {
  return static_cast<int64_t>(r - 1) +
         2 * (static_cast<int64_t>(m - 1) + static_cast<int64_t>(in) * (static_cast<int64_t>(ki - 1) +
                                                                       static_cast<int64_t>(lid) * (j - 1)));
}
// wa(ido,ip-1,2): (i, j, r)
SWG_FN int64_t at_wa(int32_t i, int32_t j, int32_t r, int32_t ido, int32_t ipm1) {
  return static_cast<int64_t>(i - 1) +
         static_cast<int64_t>(ido) * (static_cast<int64_t>(j - 1) + static_cast<int64_t>(ipm1) * (r - 1));
}

SWG_FN double A(double a, double b) { return d::add_d(a, b); }
SWG_FN double S(double a, double b) { return d::sub_d(a, b); }
SWG_FN double M(double a, double b) { return d::mul_d(a, b); }

// Twiddle products. Forward (conjugate twiddle):  re = w1*dr + w2*di, im = w1*di - w2*dr
//                   Backward:                     re = w1*dr - w2*di, im = w1*di + w2*dr
template <bool kFwd>
SWG_FN double tw_re(double w1, double w2, double dr, double di) {
  return kFwd ? A(M(w1, dr), M(w2, di)) : S(M(w1, dr), M(w2, di));
}
template <bool kFwd>
SWG_FN double tw_im(double w1, double w2, double dr, double di) {
  return kFwd ? S(M(w1, di), M(w2, dr)) : A(M(w1, di), M(w2, dr));
}

// Common kernel argument block (cmf?k? argument lists).
struct KArgs {
  int32_t lot, ido, l1, na;
  double* cc;
  int32_t im1, in1;
  double* ch;
  int32_t im2, in2;
  const double* wa;
};

// Branch selection shared by the radix-2..5 kernels:
//   forward : ido > 1 -> out-of-place unscaled (label 102); else na == 1 -> out-of-place scaled (106);
//             else in-place scaled (101 / do loop)
//   backward: ido > 1 .or. na == 1 -> out-of-place unscaled (102); else in-place unscaled
enum KPath : int32_t { kInPlace = 0, kOutScaled = 1, kOutPlain = 2 };
template <bool kFwd>
SWG_FN int32_t kpath(int32_t ido, int32_t na) {
  if (kFwd) return ido > 1 ? kOutPlain : (na == 1 ? kOutScaled : kInPlace);
  return (ido > 1 || na == 1) ? kOutPlain : kInPlace;
}

// ---------------------------------------------------------------------------------------------------------
// radix 2: cmf2kf (fftpack51.ftn90:2884-3003), cmf2kb (2776-2883)
// ---------------------------------------------------------------------------------------------------------
template <bool kFwd, class Lane>
SWG_FN void cmf2k(const Lane& lane, const KArgs& a) {
  const int32_t ip = 2;
  const int32_t path = kpath<kFwd>(a.ido, a.na);
  const double sn = d::div_d(1.0, static_cast<double>(2 * a.l1));  // only read on scaled forward paths
  if (path == kInPlace) {
    lane.for_bins(a.l1 * a.lot, [&](int32_t t) {
      const int32_t mi = t % a.lot, k = t / a.lot + 1, m1 = 1 + mi * a.im1;
      double* cc = a.cc;
      for (int32_t r = 1; r <= 2; ++r) {
        const double x1 = cc[at_cc(r, m1, k, 1, 1, a.in1, a.l1, a.ido)];
        const double x2 = cc[at_cc(r, m1, k, 1, 2, a.in1, a.l1, a.ido)];
        if (kFwd) {
          cc[at_cc(r, m1, k, 1, 2, a.in1, a.l1, a.ido)] = M(sn, S(x1, x2));
          cc[at_cc(r, m1, k, 1, 1, a.in1, a.l1, a.ido)] = M(sn, A(x1, x2));
        } else {
          cc[at_cc(r, m1, k, 1, 2, a.in1, a.l1, a.ido)] = S(x1, x2);
          cc[at_cc(r, m1, k, 1, 1, a.in1, a.l1, a.ido)] = A(x1, x2);
        }
      }
    });
    return;
  }
  lane.for_bins(a.ido * a.l1 * a.lot, [&](int32_t t) {
    const int32_t mi = t % a.lot, k = (t / a.lot) % a.l1 + 1, i = t / (a.lot * a.l1) + 1;
    const int32_t m1 = 1 + mi * a.im1, m2 = 1 + mi * a.im2;
    const double* cc = a.cc;
    double* ch = a.ch;
    const double c11 = cc[at_cc(1, m1, k, i, 1, a.in1, a.l1, a.ido)], c12 = cc[at_cc(1, m1, k, i, 2, a.in1, a.l1, a.ido)];
    const double c21 = cc[at_cc(2, m1, k, i, 1, a.in1, a.l1, a.ido)], c22 = cc[at_cc(2, m1, k, i, 2, a.in1, a.l1, a.ido)];
    if (path == kOutScaled) {  // forward, ido == 1, na == 1 (label 106)
      ch[at_ch(1, m2, k, 1, 1, a.in2, a.l1, ip)] = M(sn, A(c11, c12));
      ch[at_ch(1, m2, k, 2, 1, a.in2, a.l1, ip)] = M(sn, S(c11, c12));
      ch[at_ch(2, m2, k, 1, 1, a.in2, a.l1, ip)] = M(sn, A(c21, c22));
      ch[at_ch(2, m2, k, 2, 1, a.in2, a.l1, ip)] = M(sn, S(c21, c22));
    } else if (i == 1) {
      ch[at_ch(1, m2, k, 1, 1, a.in2, a.l1, ip)] = A(c11, c12);
      ch[at_ch(1, m2, k, 2, 1, a.in2, a.l1, ip)] = S(c11, c12);
      ch[at_ch(2, m2, k, 1, 1, a.in2, a.l1, ip)] = A(c21, c22);
      ch[at_ch(2, m2, k, 2, 1, a.in2, a.l1, ip)] = S(c21, c22);
    } else {
      ch[at_ch(1, m2, k, 1, i, a.in2, a.l1, ip)] = A(c11, c12);
      const double tr2 = S(c11, c12);
      ch[at_ch(2, m2, k, 1, i, a.in2, a.l1, ip)] = A(c21, c22);
      const double ti2 = S(c21, c22);
      const double w1 = a.wa[at_wa(i, 1, 1, a.ido, 1)], w2 = a.wa[at_wa(i, 1, 2, a.ido, 1)];
      ch[at_ch(2, m2, k, 2, i, a.in2, a.l1, ip)] = tw_im<kFwd>(w1, w2, tr2, ti2);
      ch[at_ch(1, m2, k, 2, i, a.in2, a.l1, ip)] = tw_re<kFwd>(w1, w2, tr2, ti2);
    }
  });
}

// ---------------------------------------------------------------------------------------------------------
// radix 3: cmf3kf (3140-3295), cmf3kb (3004-3139). taui = -/+0.866025403784439D+00, taur = -0.5D+00
// ---------------------------------------------------------------------------------------------------------
template <bool kFwd, class Lane>
SWG_FN void cmf3k(const Lane& lane, const KArgs& a) {
  const int32_t ip = 3;
  const double taui = kFwd ? -0.866025403784439 : 0.866025403784439;
  const double taur = -0.5;
  const int32_t path = kpath<kFwd>(a.ido, a.na);
  const double sn = d::div_d(1.0, static_cast<double>(3 * a.l1));
  const int32_t ni = path == kOutPlain ? a.ido : 1;
  lane.for_bins(ni * a.l1 * a.lot, [&](int32_t t) {
    const int32_t mi = t % a.lot, k = (t / a.lot) % a.l1 + 1, i = t / (a.lot * a.l1) + 1;
    const int32_t m1 = 1 + mi * a.im1, m2 = 1 + mi * a.im2;
    double* cc = a.cc;
    double* ch = a.ch;
    const double c11 = cc[at_cc(1, m1, k, i, 1, a.in1, a.l1, a.ido)], c12 = cc[at_cc(1, m1, k, i, 2, a.in1, a.l1, a.ido)],
                 c13 = cc[at_cc(1, m1, k, i, 3, a.in1, a.l1, a.ido)];
    const double c21 = cc[at_cc(2, m1, k, i, 1, a.in1, a.l1, a.ido)], c22 = cc[at_cc(2, m1, k, i, 2, a.in1, a.l1, a.ido)],
                 c23 = cc[at_cc(2, m1, k, i, 3, a.in1, a.l1, a.ido)];
    const double tr2 = A(c12, c13);
    const double cr2 = A(c11, M(taur, tr2));
    const double o11 = A(c11, tr2);
    const double ti2 = A(c22, c23);
    const double ci2 = A(c21, M(taur, ti2));
    const double o21 = A(c21, ti2);
    const double cr3 = M(taui, S(c12, c13));
    const double ci3 = M(taui, S(c22, c23));
    if (path == kInPlace) {
      if (kFwd) {
        cc[at_cc(1, m1, k, 1, 1, a.in1, a.l1, a.ido)] = M(sn, o11);
        cc[at_cc(2, m1, k, 1, 1, a.in1, a.l1, a.ido)] = M(sn, o21);
        cc[at_cc(1, m1, k, 1, 2, a.in1, a.l1, a.ido)] = M(sn, S(cr2, ci3));
        cc[at_cc(1, m1, k, 1, 3, a.in1, a.l1, a.ido)] = M(sn, A(cr2, ci3));
        cc[at_cc(2, m1, k, 1, 2, a.in1, a.l1, a.ido)] = M(sn, A(ci2, cr3));
        cc[at_cc(2, m1, k, 1, 3, a.in1, a.l1, a.ido)] = M(sn, S(ci2, cr3));
      } else {
        cc[at_cc(1, m1, k, 1, 1, a.in1, a.l1, a.ido)] = o11;
        cc[at_cc(2, m1, k, 1, 1, a.in1, a.l1, a.ido)] = o21;
        cc[at_cc(1, m1, k, 1, 2, a.in1, a.l1, a.ido)] = S(cr2, ci3);
        cc[at_cc(1, m1, k, 1, 3, a.in1, a.l1, a.ido)] = A(cr2, ci3);
        cc[at_cc(2, m1, k, 1, 2, a.in1, a.l1, a.ido)] = A(ci2, cr3);
        cc[at_cc(2, m1, k, 1, 3, a.in1, a.l1, a.ido)] = S(ci2, cr3);
      }
    } else if (path == kOutScaled) {
      ch[at_ch(1, m2, k, 1, 1, a.in2, a.l1, ip)] = M(sn, o11);
      ch[at_ch(2, m2, k, 1, 1, a.in2, a.l1, ip)] = M(sn, o21);
      ch[at_ch(1, m2, k, 2, 1, a.in2, a.l1, ip)] = M(sn, S(cr2, ci3));
      ch[at_ch(1, m2, k, 3, 1, a.in2, a.l1, ip)] = M(sn, A(cr2, ci3));
      ch[at_ch(2, m2, k, 2, 1, a.in2, a.l1, ip)] = M(sn, A(ci2, cr3));
      ch[at_ch(2, m2, k, 3, 1, a.in2, a.l1, ip)] = M(sn, S(ci2, cr3));
    } else if (i == 1) {
      ch[at_ch(1, m2, k, 1, 1, a.in2, a.l1, ip)] = o11;
      ch[at_ch(2, m2, k, 1, 1, a.in2, a.l1, ip)] = o21;
      ch[at_ch(1, m2, k, 2, 1, a.in2, a.l1, ip)] = S(cr2, ci3);
      ch[at_ch(1, m2, k, 3, 1, a.in2, a.l1, ip)] = A(cr2, ci3);
      ch[at_ch(2, m2, k, 2, 1, a.in2, a.l1, ip)] = A(ci2, cr3);
      ch[at_ch(2, m2, k, 3, 1, a.in2, a.l1, ip)] = S(ci2, cr3);
    } else {
      ch[at_ch(1, m2, k, 1, i, a.in2, a.l1, ip)] = o11;
      ch[at_ch(2, m2, k, 1, i, a.in2, a.l1, ip)] = o21;
      const double dr2 = S(cr2, ci3), dr3 = A(cr2, ci3), di2 = A(ci2, cr3), di3 = S(ci2, cr3);
      const double w11 = a.wa[at_wa(i, 1, 1, a.ido, 2)], w12 = a.wa[at_wa(i, 1, 2, a.ido, 2)];
      const double w21 = a.wa[at_wa(i, 2, 1, a.ido, 2)], w22 = a.wa[at_wa(i, 2, 2, a.ido, 2)];
      ch[at_ch(2, m2, k, 2, i, a.in2, a.l1, ip)] = tw_im<kFwd>(w11, w12, dr2, di2);
      ch[at_ch(1, m2, k, 2, i, a.in2, a.l1, ip)] = tw_re<kFwd>(w11, w12, dr2, di2);
      ch[at_ch(2, m2, k, 3, i, a.in2, a.l1, ip)] = tw_im<kFwd>(w21, w22, dr3, di3);
      ch[at_ch(1, m2, k, 3, i, a.in2, a.l1, ip)] = tw_re<kFwd>(w21, w22, dr3, di3);
    }
  });
}

// ---------------------------------------------------------------------------------------------------------
// radix 4: cmf4kf (3450-3625), cmf4kb (3296-3449)
//   forward : tr4 = c2(2) - c2(4), ti4 = c1(4) - c1(2);  backward: tr4 = c2(4) - c2(2), ti4 = c1(2) - c1(4)
// ---------------------------------------------------------------------------------------------------------
template <bool kFwd, class Lane>
SWG_FN void cmf4k(const Lane& lane, const KArgs& a) {
  const int32_t ip = 4;
  const int32_t path = kpath<kFwd>(a.ido, a.na);
  const double sn = d::div_d(1.0, static_cast<double>(4 * a.l1));
  const int32_t ni = path == kOutPlain ? a.ido : 1;
  lane.for_bins(ni * a.l1 * a.lot, [&](int32_t t) {
    const int32_t mi = t % a.lot, k = (t / a.lot) % a.l1 + 1, i = t / (a.lot * a.l1) + 1;
    const int32_t m1 = 1 + mi * a.im1, m2 = 1 + mi * a.im2;
    double* cc = a.cc;
    double* ch = a.ch;
    double c1[5], c2[5];
    for (int32_t j = 1; j <= 4; ++j) {
      c1[j] = cc[at_cc(1, m1, k, i, j, a.in1, a.l1, a.ido)];
      c2[j] = cc[at_cc(2, m1, k, i, j, a.in1, a.l1, a.ido)];
    }
    const double ti1 = S(c2[1], c2[3]);
    const double ti2 = A(c2[1], c2[3]);
    const double tr4 = kFwd ? S(c2[2], c2[4]) : S(c2[4], c2[2]);
    const double ti3 = A(c2[2], c2[4]);
    const double tr1 = S(c1[1], c1[3]);
    const double tr2 = A(c1[1], c1[3]);
    const double ti4 = kFwd ? S(c1[4], c1[2]) : S(c1[2], c1[4]);
    const double tr3 = A(c1[2], c1[4]);
    const double o11 = A(tr2, tr3), o13 = S(tr2, tr3), o21 = A(ti2, ti3), o23 = S(ti2, ti3);
    const double o12 = A(tr1, tr4), o14 = S(tr1, tr4), o22 = A(ti1, ti4), o24 = S(ti1, ti4);
    if (path == kInPlace) {
      const bool sc = kFwd;
      cc[at_cc(1, m1, k, 1, 1, a.in1, a.l1, a.ido)] = sc ? M(sn, o11) : o11;
      cc[at_cc(1, m1, k, 1, 3, a.in1, a.l1, a.ido)] = sc ? M(sn, o13) : o13;
      cc[at_cc(2, m1, k, 1, 1, a.in1, a.l1, a.ido)] = sc ? M(sn, o21) : o21;
      cc[at_cc(2, m1, k, 1, 3, a.in1, a.l1, a.ido)] = sc ? M(sn, o23) : o23;
      cc[at_cc(1, m1, k, 1, 2, a.in1, a.l1, a.ido)] = sc ? M(sn, o12) : o12;
      cc[at_cc(1, m1, k, 1, 4, a.in1, a.l1, a.ido)] = sc ? M(sn, o14) : o14;
      cc[at_cc(2, m1, k, 1, 2, a.in1, a.l1, a.ido)] = sc ? M(sn, o22) : o22;
      cc[at_cc(2, m1, k, 1, 4, a.in1, a.l1, a.ido)] = sc ? M(sn, o24) : o24;
    } else if (path == kOutScaled || i == 1) {
      const bool sc = path == kOutScaled;
      ch[at_ch(1, m2, k, 1, 1, a.in2, a.l1, ip)] = sc ? M(sn, o11) : o11;
      ch[at_ch(1, m2, k, 3, 1, a.in2, a.l1, ip)] = sc ? M(sn, o13) : o13;
      ch[at_ch(2, m2, k, 1, 1, a.in2, a.l1, ip)] = sc ? M(sn, o21) : o21;
      ch[at_ch(2, m2, k, 3, 1, a.in2, a.l1, ip)] = sc ? M(sn, o23) : o23;
      ch[at_ch(1, m2, k, 2, 1, a.in2, a.l1, ip)] = sc ? M(sn, o12) : o12;
      ch[at_ch(1, m2, k, 4, 1, a.in2, a.l1, ip)] = sc ? M(sn, o14) : o14;
      ch[at_ch(2, m2, k, 2, 1, a.in2, a.l1, ip)] = sc ? M(sn, o22) : o22;
      ch[at_ch(2, m2, k, 4, 1, a.in2, a.l1, ip)] = sc ? M(sn, o24) : o24;
    } else {
      ch[at_ch(1, m2, k, 1, i, a.in2, a.l1, ip)] = o11;
      const double cr3 = o13;
      ch[at_ch(2, m2, k, 1, i, a.in2, a.l1, ip)] = o21;
      const double ci3 = o23, cr2 = o12, cr4 = o14, ci2 = o22, ci4 = o24;
      const double w11 = a.wa[at_wa(i, 1, 1, a.ido, 3)], w12 = a.wa[at_wa(i, 1, 2, a.ido, 3)];
      const double w21 = a.wa[at_wa(i, 2, 1, a.ido, 3)], w22 = a.wa[at_wa(i, 2, 2, a.ido, 3)];
      const double w31 = a.wa[at_wa(i, 3, 1, a.ido, 3)], w32 = a.wa[at_wa(i, 3, 2, a.ido, 3)];
      ch[at_ch(1, m2, k, 2, i, a.in2, a.l1, ip)] = tw_re<kFwd>(w11, w12, cr2, ci2);
      ch[at_ch(2, m2, k, 2, i, a.in2, a.l1, ip)] = tw_im<kFwd>(w11, w12, cr2, ci2);
      ch[at_ch(1, m2, k, 3, i, a.in2, a.l1, ip)] = tw_re<kFwd>(w21, w22, cr3, ci3);
      ch[at_ch(2, m2, k, 3, i, a.in2, a.l1, ip)] = tw_im<kFwd>(w21, w22, cr3, ci3);
      ch[at_ch(1, m2, k, 4, i, a.in2, a.l1, ip)] = tw_re<kFwd>(w31, w32, cr4, ci4);
      ch[at_ch(2, m2, k, 4, i, a.in2, a.l1, ip)] = tw_im<kFwd>(w31, w32, cr4, ci4);
    }
  });
}

// ---------------------------------------------------------------------------------------------------------
// radix 5: cmf5kf (3826-4061), cmf5kb (3626-3825)
//   ti11 = -/+0.9510565162951536D+00, ti12 = -/+0.5877852522924731D+00 (forward / backward)
//   tr11 = 0.3090169943749474D+00,   tr12 = -0.8090169943749474D+00
// ---------------------------------------------------------------------------------------------------------
template <bool kFwd, class Lane>
SWG_FN void cmf5k(const Lane& lane, const KArgs& a) {
  const int32_t ip = 5;
  const double ti11 = kFwd ? -0.9510565162951536 : 0.9510565162951536;
  const double ti12 = kFwd ? -0.5877852522924731 : 0.5877852522924731;
  const double tr11 = 0.3090169943749474;
  const double tr12 = -0.8090169943749474;
  const int32_t path = kpath<kFwd>(a.ido, a.na);
  const double sn = d::div_d(1.0, static_cast<double>(5 * a.l1));
  const int32_t ni = path == kOutPlain ? a.ido : 1;
  lane.for_bins(ni * a.l1 * a.lot, [&](int32_t t) {
    const int32_t mi = t % a.lot, k = (t / a.lot) % a.l1 + 1, i = t / (a.lot * a.l1) + 1;
    const int32_t m1 = 1 + mi * a.im1, m2 = 1 + mi * a.im2;
    double* cc = a.cc;
    double* ch = a.ch;
    double c1[6], c2[6];
    for (int32_t j = 1; j <= 5; ++j) {
      c1[j] = cc[at_cc(1, m1, k, i, j, a.in1, a.l1, a.ido)];
      c2[j] = cc[at_cc(2, m1, k, i, j, a.in1, a.l1, a.ido)];
    }
    const double ti5 = S(c2[2], c2[5]);
    const double ti2 = A(c2[2], c2[5]);
    const double ti4 = S(c2[3], c2[4]);
    const double ti3 = A(c2[3], c2[4]);
    const double tr5 = S(c1[2], c1[5]);
    const double tr2 = A(c1[2], c1[5]);
    const double tr4 = S(c1[3], c1[4]);
    const double tr3 = A(c1[3], c1[4]);
    const double o11 = A(A(c1[1], tr2), tr3);
    const double o21 = A(A(c2[1], ti2), ti3);
    const double cr2 = A(A(c1[1], M(tr11, tr2)), M(tr12, tr3));
    const double ci2 = A(A(c2[1], M(tr11, ti2)), M(tr12, ti3));
    const double cr3 = A(A(c1[1], M(tr12, tr2)), M(tr11, tr3));
    const double ci3 = A(A(c2[1], M(tr12, ti2)), M(tr11, ti3));
    const double cr5 = A(M(ti11, tr5), M(ti12, tr4));
    const double ci5 = A(M(ti11, ti5), M(ti12, ti4));
    const double cr4 = S(M(ti12, tr5), M(ti11, tr4));
    const double ci4 = S(M(ti12, ti5), M(ti11, ti4));
    const double o12 = S(cr2, ci5), o15 = A(cr2, ci5), o22 = A(ci2, cr5), o23 = A(ci3, cr4);
    const double o13 = S(cr3, ci4), o14 = A(cr3, ci4), o24 = S(ci3, cr4), o25 = S(ci2, cr5);
    if (path == kInPlace) {
      const bool sc = kFwd;
      cc[at_cc(1, m1, k, 1, 1, a.in1, a.l1, a.ido)] = sc ? M(sn, o11) : o11;
      cc[at_cc(2, m1, k, 1, 1, a.in1, a.l1, a.ido)] = sc ? M(sn, o21) : o21;
      cc[at_cc(1, m1, k, 1, 2, a.in1, a.l1, a.ido)] = sc ? M(sn, o12) : o12;
      cc[at_cc(1, m1, k, 1, 5, a.in1, a.l1, a.ido)] = sc ? M(sn, o15) : o15;
      cc[at_cc(2, m1, k, 1, 2, a.in1, a.l1, a.ido)] = sc ? M(sn, o22) : o22;
      cc[at_cc(2, m1, k, 1, 3, a.in1, a.l1, a.ido)] = sc ? M(sn, o23) : o23;
      cc[at_cc(1, m1, k, 1, 3, a.in1, a.l1, a.ido)] = sc ? M(sn, o13) : o13;
      cc[at_cc(1, m1, k, 1, 4, a.in1, a.l1, a.ido)] = sc ? M(sn, o14) : o14;
      cc[at_cc(2, m1, k, 1, 4, a.in1, a.l1, a.ido)] = sc ? M(sn, o24) : o24;
      cc[at_cc(2, m1, k, 1, 5, a.in1, a.l1, a.ido)] = sc ? M(sn, o25) : o25;
    } else if (path == kOutScaled || i == 1) {
      const bool sc = path == kOutScaled;
      ch[at_ch(1, m2, k, 1, 1, a.in2, a.l1, ip)] = sc ? M(sn, o11) : o11;
      ch[at_ch(2, m2, k, 1, 1, a.in2, a.l1, ip)] = sc ? M(sn, o21) : o21;
      ch[at_ch(1, m2, k, 2, 1, a.in2, a.l1, ip)] = sc ? M(sn, o12) : o12;
      ch[at_ch(1, m2, k, 5, 1, a.in2, a.l1, ip)] = sc ? M(sn, o15) : o15;
      ch[at_ch(2, m2, k, 2, 1, a.in2, a.l1, ip)] = sc ? M(sn, o22) : o22;
      ch[at_ch(2, m2, k, 3, 1, a.in2, a.l1, ip)] = sc ? M(sn, o23) : o23;
      ch[at_ch(1, m2, k, 3, 1, a.in2, a.l1, ip)] = sc ? M(sn, o13) : o13;
      ch[at_ch(1, m2, k, 4, 1, a.in2, a.l1, ip)] = sc ? M(sn, o14) : o14;
      ch[at_ch(2, m2, k, 4, 1, a.in2, a.l1, ip)] = sc ? M(sn, o24) : o24;
      ch[at_ch(2, m2, k, 5, 1, a.in2, a.l1, ip)] = sc ? M(sn, o25) : o25;
    } else {
      ch[at_ch(1, m2, k, 1, i, a.in2, a.l1, ip)] = o11;
      ch[at_ch(2, m2, k, 1, i, a.in2, a.l1, ip)] = o21;
      const double dr3 = o13, dr4 = o14, di3 = o23, di4 = o24, dr5 = o15, dr2 = o12, di5 = o25, di2 = o22;
      const double drs[4] = {dr2, dr3, dr4, dr5};
      const double dis[4] = {di2, di3, di4, di5};
      for (int32_t j = 2; j <= 5; ++j) {
        const double w1 = a.wa[at_wa(i, j - 1, 1, a.ido, 4)], w2 = a.wa[at_wa(i, j - 1, 2, a.ido, 4)];
        ch[at_ch(1, m2, k, j, i, a.in2, a.l1, ip)] = tw_re<kFwd>(w1, w2, drs[j - 2], dis[j - 2]);
        ch[at_ch(2, m2, k, j, i, a.in2, a.l1, ip)] = tw_im<kFwd>(w1, w2, drs[j - 2], dis[j - 2]);
      }
    }
  });
}

// ---------------------------------------------------------------------------------------------------------
// generic odd radix: cmfgkf (4281-4514), cmfgkb (4062-4280). cc/cc1 and ch/ch1 alias (called with c,c / ch,ch);
// lid = l1*ido. Phases are separated by block barriers; within a phase every task owns disjoint elements.
// ---------------------------------------------------------------------------------------------------------
template <bool kFwd, class Lane>
SWG_FN void cmfgk(const Lane& lane, int32_t ip, int32_t lid, const KArgs& a) {
  const int32_t ipp2 = ip + 2;
  const int32_t ipph = (ip + 1) / 2;
  const int32_t lot = a.lot, in1 = a.in1, in2 = a.in2;
  double* cc1 = a.cc;
  double* ch1 = a.ch;
  const int32_t nkm = lid * lot;
  // loops 110 + 111/112: ch1(·,1) = cc1(·,1); ch1(j), ch1(jc) = cc1(j) +/- cc1(jc), j = 2..ipph
  lane.for_bins(ipph * nkm, [&](int32_t t) {
    const int32_t mi = t % lot, ki = (t / lot) % lid + 1, j = t / nkm + 1;
    const int32_t m1 = 1 + mi * a.im1, m2 = 1 + mi * a.im2;
    if (j == 1) {
      ch1[at_c1(1, m2, ki, 1, in2, lid)] = cc1[at_c1(1, m1, ki, 1, in1, lid)];
      ch1[at_c1(2, m2, ki, 1, in2, lid)] = cc1[at_c1(2, m1, ki, 1, in1, lid)];
    } else {
      const int32_t jc = ipp2 - j;
      const double x1j = cc1[at_c1(1, m1, ki, j, in1, lid)], x1c = cc1[at_c1(1, m1, ki, jc, in1, lid)];
      const double x2j = cc1[at_c1(2, m1, ki, j, in1, lid)], x2c = cc1[at_c1(2, m1, ki, jc, in1, lid)];
      ch1[at_c1(1, m2, ki, j, in2, lid)] = A(x1j, x1c);
      ch1[at_c1(1, m2, ki, jc, in2, lid)] = S(x1j, x1c);
      ch1[at_c1(2, m2, ki, j, in2, lid)] = A(x2j, x2c);
      ch1[at_c1(2, m2, ki, jc, in2, lid)] = S(x2j, x2c);
    }
  });
  lane.barrier();
  // loop 118/117 (l == 1: cc1(·,1) += ch1(·,j), j ascending) and loop 116 (l = 2..ipph): disjoint cc1 targets
  lane.for_bins(ipph * nkm, [&](int32_t t) {
    const int32_t mi = t % lot, ki = (t / lot) % lid + 1, l = t / nkm + 1;
    const int32_t m1 = 1 + mi * a.im1, m2 = 1 + mi * a.im2;
    if (l == 1) {
      double s1 = cc1[at_c1(1, m1, ki, 1, in1, lid)];
      double s2 = cc1[at_c1(2, m1, ki, 1, in1, lid)];
      for (int32_t j = 2; j <= ipph; ++j) {
        s1 = A(s1, ch1[at_c1(1, m2, ki, j, in2, lid)]);
        s2 = A(s2, ch1[at_c1(2, m2, ki, j, in2, lid)]);
      }
      cc1[at_c1(1, m1, ki, 1, in1, lid)] = s1;
      cc1[at_c1(2, m1, ki, 1, in1, lid)] = s2;
      return;
    }
    const int32_t lc = ipp2 - l;
    const double wl1 = a.wa[at_wa(1, l - 1, 1, a.ido, ip - 1)];
    const double wl2 = a.wa[at_wa(1, l - 1, 2, a.ido, ip - 1)];
    const double mw2 = kFwd ? -wl2 : wl2;  // -wa(1,l-1,2)*x == (-wa)*x exactly
    double r1l = A(ch1[at_c1(1, m2, ki, 1, in2, lid)], M(wl1, ch1[at_c1(1, m2, ki, 2, in2, lid)]));
    double r1c = M(mw2, ch1[at_c1(1, m2, ki, ip, in2, lid)]);
    double r2l = A(ch1[at_c1(2, m2, ki, 1, in2, lid)], M(wl1, ch1[at_c1(2, m2, ki, 2, in2, lid)]));
    double r2c = M(mw2, ch1[at_c1(2, m2, ki, ip, in2, lid)]);
    for (int32_t j = 3; j <= ipph; ++j) {
      const int32_t jc = ipp2 - j;
      const int32_t idlj = ((l - 1) * (j - 1)) % ip;
      const double war = a.wa[at_wa(1, idlj, 1, a.ido, ip - 1)];
      const double wa2 = a.wa[at_wa(1, idlj, 2, a.ido, ip - 1)];
      const double wai = kFwd ? -wa2 : wa2;
      r1l = A(r1l, M(war, ch1[at_c1(1, m2, ki, j, in2, lid)]));
      r1c = A(r1c, M(wai, ch1[at_c1(1, m2, ki, jc, in2, lid)]));
      r2l = A(r2l, M(war, ch1[at_c1(2, m2, ki, j, in2, lid)]));
      r2c = A(r2c, M(wai, ch1[at_c1(2, m2, ki, jc, in2, lid)]));
    }
    cc1[at_c1(1, m1, ki, l, in1, lid)] = r1l;
    cc1[at_c1(1, m1, ki, lc, in1, lid)] = r1c;
    cc1[at_c1(2, m1, ki, l, in1, lid)] = r2l;
    cc1[at_c1(2, m1, ki, lc, in1, lid)] = r2c;
  });
  lane.barrier();
  const bool inplace = kFwd ? (a.ido == 1 && a.na != 1) : !(a.ido > 1 || a.na == 1);
  const bool scaled = kFwd && a.ido == 1;
  const double sn = d::div_d(1.0, static_cast<double>(ip * a.l1));
  if (inplace) {
    // forward loops 149 + 120/119 (scaled), backward loop 119 analogue (unscaled)
    lane.for_bins(ipph * nkm, [&](int32_t t) {
      const int32_t mi = t % lot, ki = (t / lot) % lid + 1, j = t / nkm + 1;
      const int32_t m1 = 1 + mi * a.im1;
      if (j == 1) {
        if (scaled) {
          cc1[at_c1(1, m1, ki, 1, in1, lid)] = M(sn, cc1[at_c1(1, m1, ki, 1, in1, lid)]);
          cc1[at_c1(2, m1, ki, 1, in1, lid)] = M(sn, cc1[at_c1(2, m1, ki, 1, in1, lid)]);
        }
        return;
      }
      const int32_t jc = ipp2 - j;
      const double a1j = cc1[at_c1(1, m1, ki, j, in1, lid)], a2j = cc1[at_c1(2, m1, ki, j, in1, lid)];
      const double a1c = cc1[at_c1(1, m1, ki, jc, in1, lid)], a2c = cc1[at_c1(2, m1, ki, jc, in1, lid)];
      const double n1j = S(a1j, a2c), n1c = A(a1j, a2c), n2c = S(a2j, a1c), n2j = A(a2j, a1c);
      cc1[at_c1(1, m1, ki, j, in1, lid)] = scaled ? M(sn, n1j) : n1j;
      cc1[at_c1(2, m1, ki, jc, in1, lid)] = scaled ? M(sn, n2c) : n2c;
      cc1[at_c1(2, m1, ki, j, in1, lid)] = scaled ? M(sn, n2j) : n2j;
      cc1[at_c1(1, m1, ki, jc, in1, lid)] = scaled ? M(sn, n1c) : n1c;
    });
    return;
  }
  // forward 146/145/144 (scaled, ido == 1, na == 1) or 136/135/134 (unscaled); backward 136 analogue
  lane.for_bins(ipph * nkm, [&](int32_t t) {
    const int32_t mi = t % lot, ki = (t / lot) % lid + 1, j = t / nkm + 1;
    const int32_t m1 = 1 + mi * a.im1, m2 = 1 + mi * a.im2;
    if (j == 1) {
      const double x1 = cc1[at_c1(1, m1, ki, 1, in1, lid)], x2 = cc1[at_c1(2, m1, ki, 1, in1, lid)];
      ch1[at_c1(1, m2, ki, 1, in2, lid)] = scaled ? M(sn, x1) : x1;
      ch1[at_c1(2, m2, ki, 1, in2, lid)] = scaled ? M(sn, x2) : x2;
      return;
    }
    const int32_t jc = ipp2 - j;
    const double a1j = cc1[at_c1(1, m1, ki, j, in1, lid)], a2j = cc1[at_c1(2, m1, ki, j, in1, lid)];
    const double a1c = cc1[at_c1(1, m1, ki, jc, in1, lid)], a2c = cc1[at_c1(2, m1, ki, jc, in1, lid)];
    const double n1j = S(a1j, a2c), n2j = A(a2j, a1c), n1c = A(a1j, a2c), n2c = S(a2j, a1c);
    ch1[at_c1(1, m2, ki, j, in2, lid)] = scaled ? M(sn, n1j) : n1j;
    ch1[at_c1(2, m2, ki, j, in2, lid)] = scaled ? M(sn, n2j) : n2j;
    ch1[at_c1(1, m2, ki, jc, in2, lid)] = scaled ? M(sn, n1c) : n1c;
    ch1[at_c1(2, m2, ki, jc, in2, lid)] = scaled ? M(sn, n2c) : n2c;
  });
  if (a.ido == 1) return;  // forward: ido == 1 here only on the scaled 146 path; backward: explicit return
  lane.barrier();
  // loops 131/130 (j = 1, all i), 123/122 (j >= 2, i = 1), 126/125/124 (j >= 2, i >= 2, twiddled):
  // cc(2,in1,l1,ip,ido) written from ch(2,in2,l1,ido,ip) (layouts swapped w.r.t. the radix-2..5 kernels)
  const int32_t l1 = a.l1, ido = a.ido;
  lane.for_bins(ip * ido * l1 * lot, [&](int32_t t) {
    const int32_t mi = t % lot, k = (t / lot) % l1 + 1, i = (t / (lot * l1)) % ido + 1, j = t / (lot * l1 * ido) + 1;
    const int32_t m1 = 1 + mi * a.im1, m2 = 1 + mi * a.im2;
    // cc(r,m1,k,j,i) with cc dims (2,in1,l1,ip,ido); ch(r,m2,k,i,j) with ch dims (2,in2,l1,ido,ip)
    const int64_t oc1 = at_ch(1, m1, k, j, i, in1, l1, ip), oc2 = at_ch(2, m1, k, j, i, in1, l1, ip);
    const double h1 = ch1[at_cc(1, m2, k, i, j, in2, l1, ido)];
    const double h2 = ch1[at_cc(2, m2, k, i, j, in2, l1, ido)];
    if (j == 1 || i == 1) {
      cc1[oc1] = h1;
      cc1[oc2] = h2;
    } else {
      const double w1 = a.wa[at_wa(i, j - 1, 1, ido, ip - 1)], w2 = a.wa[at_wa(i, j - 1, 2, ido, ip - 1)];
      cc1[oc1] = kFwd ? A(M(w1, h1), M(w2, h2)) : S(M(w1, h1), M(w2, h2));
      cc1[oc2] = kFwd ? S(M(w1, h2), M(w2, h1)) : A(M(w1, h2), M(w2, h1));
    }
  });
}

// ---------------------------------------------------------------------------------------------------------
// cmfm1f (4610-4704) / cmfm1b (4515-4609): factor loop. fnf = wsave(iw1), fac = wsave(iw1+1 ...) (doubles).
// ---------------------------------------------------------------------------------------------------------
template <bool kFwd, class Lane>
SWG_FN void cmfm1(const Lane& lane, int32_t lot, int32_t jump, int32_t n, int32_t inc, double* c, double* ch,
                  const double* wa, double fnf, const double* fac) {
  const int32_t nf = static_cast<int32_t>(fnf);
  int32_t na = 0;
  int32_t l1 = 1;
  int32_t iw = 1;
  for (int32_t k1 = 1; k1 <= nf; ++k1) {
    const int32_t ip = static_cast<int32_t>(fac[k1 - 1]);
    const int32_t l2 = ip * l1;
    const int32_t ido = n / l2;
    const int32_t lid = l1 * ido;
    KArgs a;
    a.lot = lot;
    a.ido = ido;
    a.l1 = l1;
    a.na = na;
    a.wa = wa + (iw - 1);
    if (na == 0) {
      a.cc = c; a.im1 = jump; a.in1 = inc; a.ch = ch; a.im2 = 1; a.in2 = lot;
    } else {
      a.cc = ch; a.im1 = 1; a.in1 = lot; a.ch = c; a.im2 = jump; a.in2 = inc;
    }
    if (ip == 2) cmf2k<kFwd>(lane, a);
    else if (ip == 3) cmf3k<kFwd>(lane, a);
    else if (ip == 4) cmf4k<kFwd>(lane, a);
    else if (ip == 5) cmf5k<kFwd>(lane, a);
    else cmfgk<kFwd>(lane, ip, lid, a);
    lane.barrier();
    l1 = l2;
    iw = iw + (ip - 1) * (ido + ido);
    if (ip <= 5) na = 1 - na;
  }
}

// Size plan of one cfft2f/cfft2b call (all integer except FFTPACK's int(log(real(n,8))/log(2D0)), which is
// evaluated on the host with the oracle's libm). Built by fft2_plan() below.
struct Fft2Plan {
  int32_t ldim, l, m;
  int32_t ier_pre;    // cfft2f/b early return (5: ldim < l, 2: lensav, 3: lenwrk) -- no transform
  int32_t ier_m;      // cfftmf/b #1 (dimension 2, n = m) ier1: the transform still runs, then cfft2? returns 20
  int32_t ier_l;      // cfftmf/b #2 (dimension 1, n = l) ier1: transform runs, ier = 20
  int32_t iw;         // 1-based wsave offset of the m-dimension tables: 2*l + int(log2 l) + 3
};

// cfft2f (2169-2314) / cfft2b (2024-2168). c: complex(kind=8) c(ldim,m) interleaved. Returns ier.
template <bool kFwd, class Lane>
SWG_FN int32_t cfft2(const Lane& lane, const Fft2Plan& p, double* c, const double* wsave, double* work) {
  if (p.ier_pre != 0) return p.ier_pre;
  // call cfftm?(l, 1, m, ldim, c, ..., wsave(iw), ..., work, ...)
  if (p.m != 1) {
    const double* ws = wsave + (p.iw - 1);
    cmfm1<kFwd>(lane, p.l, 1, p.m, p.ldim, c, work, ws, ws[2 * p.m], ws + 2 * p.m + 1);
  }
  if (p.ier_m != 0) return 20;
  // call cfftm?(m, ldim, l, 1, c, ..., wsave(1), ..., work, ...)
  if (p.l != 1) cmfm1<kFwd>(lane, p.m, p.ldim, p.l, 1, c, work, wsave, wsave[2 * p.l], wsave + 2 * p.l + 1);
  if (p.ier_l != 0) return 20;
  return 0;
}

template <class Lane>
SWG_FN int32_t cfft2f(const Lane& lane, const Fft2Plan& p, double* c, const double* wsave, double* work) {
  return cfft2<true>(lane, p, c, wsave, work);
}
template <class Lane>
SWG_FN int32_t cfft2b(const Lane& lane, const Fft2Plan& p, double* c, const double* wsave, double* work) {
  return cfft2<false>(lane, p, c, wsave, work);
}

// ---------------------------------------------------------------------------------------------------------
// Host-only: FFTPACK integer log2 (int(log(real(n,kind=8))/log(2.0D+00))), plans and cfft2i (wsave init).
// ---------------------------------------------------------------------------------------------------------
inline int32_t ilog2_fftpack(int32_t n) {
  const double ln = std::log(static_cast<double>(n));
  const double l2 = std::log(2.0);
  return static_cast<int32_t>(ln / l2);
}

// xercon (fftpack51.ftn90): .true. when the (inc, jump, n, lot) access pattern is valid
inline bool xercon(int32_t inc, int32_t jump, int32_t n, int32_t lot) {
  int32_t i = inc, j = jump;
  while (j != 0) {
    const int32_t jnew = i % j;
    i = j;
    j = jnew;
  }
  const int32_t lcm = (inc * jump) / i;
  return !(lcm <= (n - 1) * inc && lcm <= (lot - 1) * jump);
}

// cfftmf/cfftmb argument checks (2559-2694): ier = 1, 2, 3, 4 (the transform still runs)
inline int32_t cfftm_ier(int32_t lot, int32_t jump, int32_t n, int32_t inc, int32_t lenc, int32_t lensav, int32_t lenwrk) {
  if (lenc < (lot - 1) * jump + inc * (n - 1) + 1) return 1;
  if (lensav < 2 * n + ilog2_fftpack(n) + 4) return 2;
  if (lenwrk < 2 * lot * n) return 3;
  if (!xercon(inc, jump, n, lot)) return 4;
  return 0;
}

inline Fft2Plan fft2_plan(int32_t ldim, int32_t l, int32_t m, int32_t lensav, int32_t lenwrk) {
  Fft2Plan p{};
  p.ldim = ldim;
  p.l = l;
  p.m = m;
  const int32_t lg_l = ilog2_fftpack(l), lg_m = ilog2_fftpack(m);
  if (ldim < l) p.ier_pre = 5;
  else if (lensav < 2 * l + lg_l + 2 * m + lg_m + 8) p.ier_pre = 2;
  else if (lenwrk < 2 * l * m) p.ier_pre = 3;
  p.iw = 2 * l + lg_l + 3;
  if (p.ier_pre == 0) {
    p.ier_m = cfftm_ier(l, 1, m, ldim, (l - 1) + ldim * (m - 1) + 1, 2 * m + lg_m + 4, 2 * l * m);
    p.ier_l = cfftm_ier(m, ldim, l, 1, (m - 1) * ldim + l, 2 * l + lg_l + 4, 2 * m * l);
  }
  return p;
}

// r8_factor (fftpack51.ftn90)
inline void r8_factor(int32_t n, int32_t& nf, double* fac) {
  int32_t nl = n;
  nf = 0;
  int32_t j = 0, ntry = 0;
  while (1 < nl) {
    j = j + 1;
    if (j == 1) ntry = 4;
    else if (j == 2) ntry = 2;
    else if (j == 3) ntry = 3;
    else if (j == 4) ntry = 5;
    else ntry = ntry + 2;
    for (;;) {
      const int32_t nq = nl / ntry;
      const int32_t nr = nl - ntry * nq;
      if (nr != 0) break;
      nf = nf + 1;
      fac[nf - 1] = static_cast<double>(ntry);
      nl = nq;
    }
  }
}

// r8_tables (fftpack51.ftn90): wa(ido,ip-1,2) of cos/sin twiddles (host libm cos/sin = the oracle's)
inline void r8_tables(int32_t ido, int32_t ip, double* wa) {
  const double tpi = 8.0 * 0x1.921fb54442d18p-1;  // 8.0D+00 * atan(1.0D+00), folded by gfortran
  const double argz = tpi / static_cast<double>(ip);
  const double arg1 = tpi / static_cast<double>(ido * ip);
  for (int32_t j = 2; j <= ip; ++j) {
    const double arg2 = static_cast<double>(j - 1) * arg1;
    for (int32_t i = 1; i <= ido; ++i) {
      const double arg3 = static_cast<double>(i - 1) * arg2;
      wa[at_wa(i, j - 1, 1, ido, ip - 1)] = std::cos(arg3);
      wa[at_wa(i, j - 1, 2, ido, ip - 1)] = std::sin(arg3);
    }
    if (5 < ip) {
      const double arg4 = static_cast<double>(j - 1) * argz;
      wa[at_wa(1, j - 1, 1, ido, ip - 1)] = std::cos(arg4);
      wa[at_wa(1, j - 1, 2, ido, ip - 1)] = std::sin(arg4);
    }
  }
}

// r8_mcfti1 (fftpack51.ftn90)
inline void r8_mcfti1(int32_t n, double* wa, double& fnf, double* fac) {
  int32_t nf = 0;
  r8_factor(n, nf, fac);
  fnf = static_cast<double>(nf);
  int32_t iw = 1, l1 = 1;
  for (int32_t k1 = 1; k1 <= nf; ++k1) {
    const int32_t ip = static_cast<int32_t>(fac[k1 - 1]);
    const int32_t l2 = l1 * ip;
    const int32_t ido = n / l2;
    r8_tables(ido, ip, wa + (iw - 1));
    iw = iw + (ip - 1) * (ido + ido);
    l1 = l2;
  }
}

// cfftmi (2695-2775): returns ier (2: lensav too small; the tables are still written, as in FFTPACK)
inline int32_t cfftmi(int32_t n, double* wsave, int32_t lensav) {
  int32_t ier = 0;
  if (lensav < 2 * n + ilog2_fftpack(n) + 4) ier = 2;
  if (n == 1) return ier;
  const int32_t iw1 = n + n + 1;
  r8_mcfti1(n, wsave, wsave[iw1 - 1], wsave + iw1);
  return ier;
}

// cfft2i (2315-2421): initialise wsave for an l x m transform. Returns ier (2 or 20).
inline int32_t cfft2i(int32_t l, int32_t m, double* wsave, int32_t lensav) {
  const int32_t lg_l = ilog2_fftpack(l), lg_m = ilog2_fftpack(m);
  if (lensav < 2 * l + lg_l + 2 * m + lg_m + 8) return 2;
  if (cfftmi(l, wsave, 2 * l + lg_l + 4) != 0) return 20;
  if (cfftmi(m, wsave + (2 * l + lg_l + 3) - 1, 2 * m + lg_m + 4) != 0) return 20;
  return 0;
}

}  // namespace fft
}  // namespace qcm
}  // namespace phys
}  // namespace swg
