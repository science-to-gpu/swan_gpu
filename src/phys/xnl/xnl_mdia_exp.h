// Single-source CPU + CUDA implementation of SWAN 41.51:
//   - IQUAD = 4 : SWSNL4 (Multiple DIA, Hashimoto 1999) over 1..MDIA components -> MEMNL4
//   - IQUAD = 8 : SWSNL8 (piecewise-constant full-circle explicit DIA) -> MEMNL4
//   - FILNL3    : Patankar split of MEMNL4 -> IMATRA/IMATDA & REDC0/REDC1
//
// Provenance:
//   SWAN 41.51 swancom1.ftn:7668-7731  SOURCE  (IQUAD=4 MDIA loop, IQUAD=8 SWSNL8, FILNL3)
//   SWAN 41.51 swancom4.ftn:1977-2379  SWSNL4  (MDIA component evaluation & accumulation into MEMNL4)
//   SWAN 41.51 swancom4.ftn:2382-2666  SWSNL8  (piecewise-constant explicit DIA -> MEMNL4)
//   SWAN 41.51 swancom4.ftn:2770-2784  FILNL3  (Patankar split of MEMNL4)
//
// Operation order matches pinned serial gfortran -O left-to-right IEEE-754 arithmetic via
// swg::math::detail::{add_f,sub_f,mul_f,div_f} and swg::math::strict::expf (0 ULP CPU == CUDA == glibc 2.44).
// Compile-time mutant isolation: template<bool kMutants = false> eliminates ALL mutant branches when false.
// Zero STL, zero allocation, zero I/O, zero exceptions, zero virtuals, zero static locals, zero bare double,
// zero CUDA extended-lambda requirement.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/xnl/xnl_types.h"

namespace swg {
namespace phys {
namespace xnl {

namespace mdia_detail {

SWG_FN real max_r(real a, real b) { return a > b ? a : b; }

// Exact SWAN 41.51 periodic directional wrap: ID = MOD(IDDUM - 1 + MDC, MDC) + 1 -> 0-based [0..mdc-1].
SWG_FN int32_t wrap_id0(int32_t iddum, int32_t mdc) {
  int32_t r = (iddum - 1 + mdc) % mdc;
  return r < 0 ? (r + mdc) : r;
}

SWG_FN real load2d(const real* arr, int32_t r, int32_t col, int32_t row0, int32_t col0, int32_t w) {
  return arr[static_cast<int64_t>(r - row0) * w + (col - col0)];
}

}  // namespace mdia_detail

struct Dia48CompactGeom {
  int32_t maxd = 0;
  int32_t ue_rows = 0, ue_w = 0;
  int32_t sa_row0 = 0, sa_rows = 0, sa_w = 0;
  int64_t off_sa1 = 0, off_sa2 = 0, total = 0;
};

SWG_FN Dia48CompactGeom dia48_compact_geom(const Dia4Comp& q, int32_t mdc) {
  Dia48CompactGeom g;
  g.maxd = q.idm1 > q.idp1 ? q.idm1 : q.idp1;
  g.ue_rows = q.ishgh - q.islow + 1;
  g.ue_w = mdc + 2 * g.maxd;
  g.sa_row0 = 1 - q.isp1;
  g.sa_rows = q.ischg - g.sa_row0 + 1;
  g.sa_w = mdc + 2 * g.maxd;
  const int64_t ue_sz = static_cast<int64_t>(g.ue_rows) * g.ue_w;
  const int64_t sa_sz = static_cast<int64_t>(g.sa_rows) * g.sa_w;
  g.off_sa1 = ue_sz;
  g.off_sa2 = ue_sz + sa_sz;
  g.total = ue_sz + 2 * sa_sz;
  return g;
}

SWG_FN int64_t dia48_scratch_reals(const Dia4Comp& q, int32_t mdc) {
  return dia48_compact_geom(q, mdc).total;
}

SWG_FN int64_t mdia4_max_scratch_reals(const Dia4Comp* comps, int32_t mdia, int32_t mdc) {
  int64_t mx = 0;
  for (int32_t k = 0; k < mdia; ++k) {
    const int64_t sz = dia48_compact_geom(comps[k], mdc).total;
    if (sz > mx) mx = sz;
  }
  return mx;
}

// =========================================================================================================
// 1. IQUAD = 4 — Single MDIA component SWSNL4 (SWAN 41.51 swancom4.ftn:1977-2379)
// =========================================================================================================
template <class Lane, bool kMutants = false, class Ac2At>
SWG_FN uint32_t swsnl4_component(Lane& lane, const Dia4Comp& q, int32_t idia_1based, int32_t mdc, int32_t msc,
                                 Ac2At ac2_at, const real* spcsig, const real* af11, real dep, real kmespc,
                                 real* scratch, real* memnl4_out) {
  using namespace math::detail;
  const Dia48CompactGeom cg = dia48_compact_geom(q, mdc);
  const int32_t mx = cg.maxd;
  const int32_t idlow = 1 - mx;
  const int32_t idhgh = mdc + mx;
  if (q.islow < q.msc4mi || q.ishgh > q.msc4ma || idlow < q.mdc4mi || idhgh > q.mdc4ma ||
      cg.sa_row0 < q.islow || q.isclw != 1) {
    return kXnlEvRange4Fail;
  }

  real* const ue = scratch;
  real* const sa1 = scratch + cg.off_sa1;
  real* const sa2 = scratch + cg.off_sa2;
  const int32_t ue_w = cg.ue_w, islow = q.islow, ishgh = q.ishgh;
  const int32_t sa_w = cg.sa_w, sa_row0 = cg.sa_row0;
  const int32_t tid = lane.begin();
  const int32_t step = lane.stride();

  // swancom4.ftn:2221-2227 CONS (strict expf matching glibc 2.44)
  const real x = mdia_detail::max_r(mul_f(mul_f(real(0.75f), dep), kmespc), real(0.5f));
  const real x2 = mdia_detail::max_r(real(-1.0e15f), mul_f(q.snlcs3, x));
  const real cons = mul_f(q.snlc1,
                          add_f(real(1.0f),
                                mul_f(mul_f(div_f(q.snlcs1, x), sub_f(real(1.0f), mul_f(q.snlcs2, x))),
                                      math::strict::expf(x2))));
  const real jacobi = q.jacobi;

  // swancom4.ftn:2207-2214, 2231-2236 UE(IS, IDDUM)
  const int32_t n1 = (msc - islow + 1) * ue_w;
  for (int32_t i = tid; i < n1; i += step) {
    const int32_t r = i / ue_w;
    const int32_t cc = i - r * ue_w;
    const int32_t is = islow + r;
    real val = real(0.0f);
    if (is >= 1) {
      const int32_t iddum = idlow + cc;
      const int32_t id0 = mdia_detail::wrap_id0(iddum, mdc);
      val = mul_f(mul_f(ac2_at(id0, is - 1), spcsig[is - 1]), jacobi);
    }
    ue[static_cast<int64_t>(r) * ue_w + cc] = val;
  }
  lane.barrier();

  // swancom4.ftn:2238-2242 FACHFR high-frequency tail
  const real fachfr = q.fachfr;
  for (int32_t cc = tid; cc < ue_w; cc += step) {
    for (int32_t is = msc + 1; is <= ishgh; ++is) {
      ue[static_cast<int64_t>(is - islow) * ue_w + cc] =
          mul_f(ue[static_cast<int64_t>(is - 1 - islow) * ue_w + cc], fachfr);
    }
  }
  lane.barrier();

  // Zero SA1 / SA2 across full compact window
  const int32_t nsa = cg.sa_rows * sa_w;
  for (int32_t i = tid; i < nsa; i += step) {
    sa1[i] = real(0.0f);
    sa2[i] = real(0.0f);
  }
  lane.barrier();

  // swancom4.ftn:2247-2292 unfolded interactions for IS = ISCLW..ISCHG, ID = 1..MDC
  const int32_t is_cnt = q.ischg - q.isclw + 1;
  const int32_t isp = q.isp, isp1 = q.isp1, ism = q.ism, ism1 = q.ism1;
  const int32_t idp = q.idp, idp1 = q.idp1, idm = q.idm, idm1 = q.idm1;
  const real a1 = q.awg[0], a2 = q.awg[1], a3 = q.awg[2], a4 = q.awg[3];
  const real a5 = q.awg[4], a6 = q.awg[5], a7 = q.awg[6], a8 = q.awg[7];
  const real dal1 = q.dal1, dal2 = q.dal2, dal3 = q.dal3;
  const real c1 = q.cnl4_1;
  real c2 = q.cnl4_2;
  if constexpr (kMutants) {
    if (q.mutant == kXnlMutMdia4BiasCnl4) c2 = mul_f(c2, real(0.9f));
  }
  const int32_t msc4mi = q.msc4mi, isclw = q.isclw;
  const int32_t n_inter = is_cnt * mdc;

  for (int32_t i = tid; i < n_inter; i += step) {
    const int32_t r_is = i / mdc;
    const int32_t id = 1 + (i - r_is * mdc);
    const int32_t is = isclw + r_is;
    const real e00 = mdia_detail::load2d(ue, is, id, islow, idlow, ue_w);
    const real ep1 = add_f(add_f(add_f(mul_f(a1, mdia_detail::load2d(ue, is + isp1, id + idp1, islow, idlow, ue_w)),
                                       mul_f(a2, mdia_detail::load2d(ue, is + isp1, id + idp, islow, idlow, ue_w))),
                                 mul_f(a3, mdia_detail::load2d(ue, is + isp, id + idp1, islow, idlow, ue_w))),
                           mul_f(a4, mdia_detail::load2d(ue, is + isp, id + idp, islow, idlow, ue_w)));
    const real em1 = add_f(add_f(add_f(mul_f(a5, mdia_detail::load2d(ue, is + ism1, id - idm1, islow, idlow, ue_w)),
                                       mul_f(a6, mdia_detail::load2d(ue, is + ism1, id - idm, islow, idlow, ue_w))),
                                 mul_f(a7, mdia_detail::load2d(ue, is + ism, id - idm1, islow, idlow, ue_w))),
                           mul_f(a8, mdia_detail::load2d(ue, is + ism, id - idm, islow, idlow, ue_w)));
    const real ep2 = add_f(add_f(add_f(mul_f(a1, mdia_detail::load2d(ue, is + isp1, id - idp1, islow, idlow, ue_w)),
                                       mul_f(a2, mdia_detail::load2d(ue, is + isp1, id - idp, islow, idlow, ue_w))),
                                 mul_f(a3, mdia_detail::load2d(ue, is + isp, id - idp1, islow, idlow, ue_w))),
                           mul_f(a4, mdia_detail::load2d(ue, is + isp, id - idp, islow, idlow, ue_w)));
    const real em2 = add_f(add_f(add_f(mul_f(a5, mdia_detail::load2d(ue, is + ism1, id + idm1, islow, idlow, ue_w)),
                                       mul_f(a6, mdia_detail::load2d(ue, is + ism1, id + idm, islow, idlow, ue_w))),
                                 mul_f(a7, mdia_detail::load2d(ue, is + ism, id + idm1, islow, idlow, ue_w))),
                           mul_f(a8, mdia_detail::load2d(ue, is + ism, id + idm, islow, idlow, ue_w)));
    const real factor = mul_f(mul_f(cons, af11[is - msc4mi]), e00);
    const real sa1a = mul_f(mul_f(e00, add_f(mul_f(ep1, dal1), mul_f(em1, dal2))), c1);
    const real sa1b = sub_f(sa1a, mul_f(mul_f(mul_f(ep1, em1), dal3), c2));
    const real sa2a = mul_f(mul_f(e00, add_f(mul_f(ep2, dal1), mul_f(em2, dal2))), c1);
    const real sa2b = sub_f(sa2a, mul_f(mul_f(mul_f(ep2, em2), dal3), c2));
    const int64_t idx = static_cast<int64_t>(is - sa_row0) * sa_w + (id - idlow);
    sa1[idx] = mul_f(factor, sa1b);
    sa2[idx] = mul_f(factor, sa2b);
  }
  lane.barrier();

  // swancom4.ftn:2297-2305 periodic fold ID = 1 .. IDHGH - MDC (= mx)
  if (mx > 0) {
    const int32_t n_fold = is_cnt * mx;
    for (int32_t i = tid; i < n_fold; i += step) {
      const int32_t r_is = i / mx;
      const int32_t id = 1 + (i - r_is * mx);
      const int32_t id0 = 1 - id;
      const int32_t is = isclw + r_is;
      const int64_t row_off = static_cast<int64_t>(is - sa_row0) * sa_w;
      sa1[row_off + (mdc + id - idlow)] = sa1[row_off + (id - idlow)];
      sa2[row_off + (mdc + id - idlow)] = sa2[row_off + (id - idlow)];
      sa1[row_off + (id0 - idlow)] = sa1[row_off + (mdc + id0 - idlow)];
      sa2[row_off + (id0 - idlow)] = sa2[row_off + (mdc + id0 - idlow)];
    }
    lane.barrier();
  }

  // swancom4.ftn:2310-2335 SFNL -> MEMNL4(J, I)
  const int32_t n_out = msc * mdc;
  for (int32_t k = tid; k < n_out; k += step) {
    const int32_t I = 1 + k / mdc;
    const int32_t J = 1 + k % mdc;
    real sfnl = mul_f(real(-2.0f), add_f(mdia_detail::load2d(sa1, I, J, sa_row0, idlow, sa_w),
                                         mdia_detail::load2d(sa2, I, J, sa_row0, idlow, sa_w)));
    sfnl = add_f(sfnl, mul_f(a1, add_f(mdia_detail::load2d(sa1, I - isp1, J - idp1, sa_row0, idlow, sa_w),
                                       mdia_detail::load2d(sa2, I - isp1, J + idp1, sa_row0, idlow, sa_w))));
    sfnl = add_f(sfnl, mul_f(a2, add_f(mdia_detail::load2d(sa1, I - isp1, J - idp, sa_row0, idlow, sa_w),
                                       mdia_detail::load2d(sa2, I - isp1, J + idp, sa_row0, idlow, sa_w))));
    sfnl = add_f(sfnl, mul_f(a3, add_f(mdia_detail::load2d(sa1, I - isp, J - idp1, sa_row0, idlow, sa_w),
                                       mdia_detail::load2d(sa2, I - isp, J + idp1, sa_row0, idlow, sa_w))));
    sfnl = add_f(sfnl, mul_f(a4, add_f(mdia_detail::load2d(sa1, I - isp, J - idp, sa_row0, idlow, sa_w),
                                       mdia_detail::load2d(sa2, I - isp, J + idp, sa_row0, idlow, sa_w))));
    sfnl = add_f(sfnl, mul_f(a5, add_f(mdia_detail::load2d(sa1, I - ism1, J + idm1, sa_row0, idlow, sa_w),
                                       mdia_detail::load2d(sa2, I - ism1, J - idm1, sa_row0, idlow, sa_w))));
    sfnl = add_f(sfnl, mul_f(a6, add_f(mdia_detail::load2d(sa1, I - ism1, J + idm, sa_row0, idlow, sa_w),
                                       mdia_detail::load2d(sa2, I - ism1, J - idm, sa_row0, idlow, sa_w))));
    sfnl = add_f(sfnl, mul_f(a7, add_f(mdia_detail::load2d(sa1, I - ism, J + idm1, sa_row0, idlow, sa_w),
                                       mdia_detail::load2d(sa2, I - ism, J - idm1, sa_row0, idlow, sa_w))));
    sfnl = add_f(sfnl, mul_f(a8, add_f(mdia_detail::load2d(sa1, I - ism, J + idm, sa_row0, idlow, sa_w),
                                       mdia_detail::load2d(sa2, I - ism, J - idm, sa_row0, idlow, sa_w))));
    const real sigpi = mul_f(spcsig[I - 1], jacobi);
    const real term = div_f(sfnl, sigpi);
    const int64_t b = static_cast<int64_t>(J - 1) + static_cast<int64_t>(mdc) * (I - 1);
    if (idia_1based == 1) {
      memnl4_out[b] = term;
    } else {
      memnl4_out[b] = add_f(memnl4_out[b], term);
    }
  }
  lane.barrier();
  return kXnlEvMdia4Ran;
}

// Full MDIA loop over IDIA = 1..MDIA (swancom1.ftn:7676-7688).
template <class Lane, bool kMutants = false, class Ac2At>
SWG_FN uint32_t swsnl4_mdia_point(Lane& lane, const Dia4Comp* comps, const real* af11_pool, int32_t mdia,
                                  int32_t mdc, int32_t msc, Ac2At ac2_at, const real* spcsig, real dep,
                                  real kmespc, real* scratch, real* memnl4_out) {
  if (mdia <= 0 || comps == nullptr || af11_pool == nullptr) return kXnlEvUnsupported;
  int32_t n_run = mdia;
  if constexpr (kMutants) {
    if (comps[0].mutant == kXnlMutMdia4DropLast && mdia > 1) n_run = mdia - 1;
  }
  uint32_t ev = kXnlEvNone;
  for (int32_t k = 0; k < n_run; ++k) {
    const uint32_t e = swsnl4_component<Lane, kMutants>(
        lane, comps[k], k + 1, mdc, msc, ac2_at, spcsig, af11_pool + comps[k].af11_offset,
        dep, kmespc, scratch, memnl4_out);
    ev |= e;
    if ((e & kXnlEvRange4Fail) != 0u) return ev;
  }
  return ev;
}

// =========================================================================================================
// 2. IQUAD = 8 — SWSNL8 (piecewise-constant full-circle explicit DIA, swancom4.ftn:2382-2666)
// =========================================================================================================
template <class Lane, bool kMutants = false, class Ac2At>
SWG_FN uint32_t swsnl8_compute_memnl4(Lane& lane, const Dia4Comp& q, int32_t mdc, int32_t msc, Ac2At ac2_at,
                                      const real* spcsig, const real* af11, real dep, real kmespc,
                                      real* scratch, real* memnl4_out) {
  using namespace math::detail;
  const Dia48CompactGeom cg = dia48_compact_geom(q, mdc);
  const int32_t mx = cg.maxd;
  const int32_t idlow = 1 - mx;
  const int32_t idhgh = mdc + mx;
  if (q.islow < q.msc4mi || q.ishgh > q.msc4ma || idlow < q.mdc4mi || idhgh > q.mdc4ma ||
      cg.sa_row0 < q.islow || q.isclw != 1) {
    return kXnlEvRange4Fail;
  }

  real* const ue = scratch;
  real* const sa1 = scratch + cg.off_sa1;
  real* const sa2 = scratch + cg.off_sa2;
  const int32_t ue_w = cg.ue_w, islow = q.islow, ishgh = q.ishgh;
  const int32_t sa_w = cg.sa_w, sa_row0 = cg.sa_row0;
  const int32_t tid = lane.begin();
  const int32_t step = lane.stride();

  // swancom4.ftn:2573-2579 CONS (strict expf)
  const real x = mdia_detail::max_r(mul_f(mul_f(real(0.75f), dep), kmespc), real(0.5f));
  const real x2 = mdia_detail::max_r(real(-1.0e15f), mul_f(q.snlcs3, x));
  const real cons = mul_f(q.snlc1,
                          add_f(real(1.0f),
                                mul_f(mul_f(div_f(q.snlcs1, x), sub_f(real(1.0f), mul_f(q.snlcs2, x))),
                                      math::strict::expf(x2))));
  const real jacobi = q.jacobi;

  // swancom4.ftn:2583-2588 UE(IS, IDDUM)
  const int32_t n1 = (msc - islow + 1) * ue_w;
  for (int32_t i = tid; i < n1; i += step) {
    const int32_t r = i / ue_w;
    const int32_t cc = i - r * ue_w;
    const int32_t is = islow + r;
    real val = real(0.0f);
    if (is >= 1) {
      const int32_t iddum = idlow + cc;
      const int32_t id0 = mdia_detail::wrap_id0(iddum, mdc);
      val = mul_f(mul_f(ac2_at(id0, is - 1), spcsig[is - 1]), jacobi);
    }
    ue[static_cast<int64_t>(r) * ue_w + cc] = val;
  }
  lane.barrier();

  // swancom4.ftn:2590-2594 FACHFR tail
  const real fachfr = q.fachfr;
  for (int32_t cc = tid; cc < ue_w; cc += step) {
    for (int32_t is = msc + 1; is <= ishgh; ++is) {
      ue[static_cast<int64_t>(is - islow) * ue_w + cc] =
          mul_f(ue[static_cast<int64_t>(is - 1 - islow) * ue_w + cc], fachfr);
    }
  }
  lane.barrier();

  // Zero SA1 / SA2 across compact window
  const int32_t nsa = cg.sa_rows * sa_w;
  for (int32_t i = tid; i < nsa; i += step) {
    sa1[i] = real(0.0f);
    sa2[i] = real(0.0f);
  }
  lane.barrier();

  // swancom4.ftn:2599-2620 unfolded piecewise-constant interactions
  const int32_t is_cnt = q.ischg - q.isclw + 1;
  int32_t ispp = q.ispp;
  const int32_t ismm = q.ismm, idpp = q.idpp, idmm = q.idmm;
  if constexpr (kMutants) {
    if (q.mutant == kXnlMutSnl8ShiftOff && ispp < q.isp1) ispp = ispp + 1;
    else if (q.mutant == kXnlMutSnl8ShiftOff && ispp > q.isp) ispp = ispp - 1;
  }
  const real dal1 = q.dal1, dal2 = q.dal2, dal3 = q.dal3, pq2 = q.pquad2;
  const int32_t msc4mi = q.msc4mi, isclw = q.isclw;
  const int32_t n_inter = is_cnt * mdc;

  for (int32_t i = tid; i < n_inter; i += step) {
    const int32_t r_is = i / mdc;
    const int32_t id = 1 + (i - r_is * mdc);
    const int32_t is = isclw + r_is;
    const real e00 = mdia_detail::load2d(ue, is, id, islow, idlow, ue_w);
    const real ep1 = mdia_detail::load2d(ue, is + ispp, id + idpp, islow, idlow, ue_w);
    const real em1 = mdia_detail::load2d(ue, is + ismm, id - idmm, islow, idlow, ue_w);
    const real ep2 = mdia_detail::load2d(ue, is + ispp, id - idpp, islow, idlow, ue_w);
    const real em2 = mdia_detail::load2d(ue, is + ismm, id + idmm, islow, idlow, ue_w);
    const real factor = mul_f(mul_f(mul_f(cons, af11[is - msc4mi]), pq2), e00);
    const real sa1a = mul_f(e00, add_f(mul_f(ep1, dal1), mul_f(em1, dal2)));
    const real sa1b = sub_f(sa1a, mul_f(mul_f(ep1, em1), dal3));
    const real sa2a = mul_f(e00, add_f(mul_f(ep2, dal1), mul_f(em2, dal2)));
    const real sa2b = sub_f(sa2a, mul_f(mul_f(ep2, em2), dal3));
    const int64_t idx = static_cast<int64_t>(is - sa_row0) * sa_w + (id - idlow);
    sa1[idx] = mul_f(factor, sa1b);
    sa2[idx] = mul_f(factor, sa2b);
  }
  lane.barrier();

  // swancom4.ftn:2625-2633 periodic fold
  bool do_fold = (mx > 0);
  if constexpr (kMutants) {
    if (q.mutant == kXnlMutSnl8DropFold) do_fold = false;
  }
  if (do_fold) {
    const int32_t n_fold = is_cnt * mx;
    for (int32_t i = tid; i < n_fold; i += step) {
      const int32_t r_is = i / mx;
      const int32_t id = 1 + (i - r_is * mx);
      const int32_t id0 = 1 - id;
      const int32_t is = isclw + r_is;
      const int64_t row_off = static_cast<int64_t>(is - sa_row0) * sa_w;
      sa1[row_off + (mdc + id - idlow)] = sa1[row_off + (id - idlow)];
      sa2[row_off + (mdc + id - idlow)] = sa2[row_off + (id - idlow)];
      sa1[row_off + (id0 - idlow)] = sa1[row_off + (mdc + id0 - idlow)];
      sa2[row_off + (id0 - idlow)] = sa2[row_off + (mdc + id0 - idlow)];
    }
    lane.barrier();
  }

  // swancom4.ftn:2638-2650 SFNL -> MEMNL4(J, I) = SFNL(I, J) / SIGPI
  const int32_t n_out = msc * mdc;
  for (int32_t k = tid; k < n_out; k += step) {
    const int32_t I = 1 + k / mdc;
    const int32_t J = 1 + k % mdc;
    real sfnl = mul_f(real(-2.0f), add_f(mdia_detail::load2d(sa1, I, J, sa_row0, idlow, sa_w),
                                         mdia_detail::load2d(sa2, I, J, sa_row0, idlow, sa_w)));
    sfnl = add_f(sfnl, add_f(mdia_detail::load2d(sa1, I - ispp, J - idpp, sa_row0, idlow, sa_w),
                             mdia_detail::load2d(sa2, I - ispp, J + idpp, sa_row0, idlow, sa_w)));
    sfnl = add_f(sfnl, add_f(mdia_detail::load2d(sa1, I - ismm, J + idmm, sa_row0, idlow, sa_w),
                             mdia_detail::load2d(sa2, I - ismm, J - idmm, sa_row0, idlow, sa_w)));
    const real sigpi = mul_f(spcsig[I - 1], jacobi);
    memnl4_out[static_cast<int64_t>(J - 1) + static_cast<int64_t>(mdc) * (I - 1)] = div_f(sfnl, sigpi);
  }
  lane.barrier();
  return kXnlEvSnl8Ran;
}

// =========================================================================================================
// 3. FILNL3 — Patankar split of MEMNL4 -> IMATRA/IMATDA & REDC0/REDC1 (swancom4.ftn:2770-2784)
// =========================================================================================================
template <class Lane, bool kMutants = false>
SWG_FN uint32_t xnl_filnl3_point(Lane& lane, int32_t mdc, int32_t isstop, const int32_t* idcmin,
                                 const int32_t* idcmax, const real* ac2, const real* memnl4,
                                 real* imatra, real* imatda, real* redc0 = nullptr, real* redc1 = nullptr,
                                 int32_t mutant = kXnlMutNone) {
  using namespace math::detail;
  int32_t ndmax = 0;
  for (int32_t i = 1; i <= isstop; ++i) {
    const int32_t w = idcmax[i - 1] - idcmin[i - 1] + 1;
    if (w > ndmax) ndmax = w;
  }
  const int32_t ntot = isstop * ndmax;
  const int32_t tid = lane.begin();
  const int32_t step = lane.stride();
  for (int32_t k = tid; k < ntot; k += step) {
    const int32_t is = 1 + k / ndmax;
    const int32_t iddum = idcmin[is - 1] + k % ndmax;
    if (iddum > idcmax[is - 1]) continue;
    const int32_t id0 = mdia_detail::wrap_id0(iddum, mdc);
    const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * (is - 1);
    const real m = memnl4[b];
    if (m > real(0.0f)) {
      imatra[b] = add_f(imatra[b], m);
      if (redc0) redc0[b] = add_f(redc0[b], m);
    } else {
      const real denom = mdia_detail::max_r(real(1.0e-18f), ac2[b]);
      const real dq = div_f(m, denom);
      if constexpr (kMutants) {
        if (mutant != kXnlMutFilnl3DropDiag) imatda[b] = sub_f(imatda[b], dq);
      } else {
        imatda[b] = sub_f(imatda[b], dq);
      }
      if (redc1) redc1[b] = add_f(redc1[b], dq);
    }
  }
  lane.barrier();
  return kXnlEvFilnl3Ran;
}

}  // namespace xnl
}  // namespace phys
}  // namespace swg
