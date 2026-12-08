// Extended nonlinear quadruplet & triad formulations of SWAN 41.51 — standalone single-source CPU / CUDA header.
// Covers:
//   - IQUAD = 1 : SWSNL1  semi-implicit DIA (SA1/SA2 + Jacobian DA1C/P/M, DA2C/P/M, DSNL/PI3, PERCIR folding)
//   - IQUAD = 3 : SWSNL3 + FILNL3 full-circle explicit DIA (MEMNL4 + Patankar split)
//   - ITRIAD = 2: SPB (Becq-Girard et al. 1999) + ITRIAD = 3 (FTIM) via TCOEF, FAC3WW, SWFTIM
//
// Provenance:
//   SWAN 41.51 swancom1.ftn:7594-7665  SOURCE  (Ursell predicate, RANGE4, SWSNL1/SWSNL3+FILNL3, SWFTIM)
//   SWAN 41.51 swancom4.ftn:310-318    FAC4WW  (WWSWG(1..8) = WWAWG(1..8)**2)
//   SWAN 41.51 swancom4.ftn:631-655    RANGE4  (IQUAD < 3 vs IQUAD == 3 full-circle IDLOW/IDHGH)
//   SWAN 41.51 swancom4.ftn:916-1148   SWSNL1  (semi-implicit DIA, PERCIR fold, SFNL/SIGPI, DSNL/PI3)
//   SWAN 41.51 swancom4.ftn:1785-1931  SWSNL3  (full-circle explicit DIA -> MEMNL4)
//   SWAN 41.51 swancom4.ftn:2770-2784  FILNL3  (Patankar split of MEMNL4 -> IMATRA/IMATDA, REDC0/1(:,:,1))
//   SWAN 41.51 swancom4.ftn:2999-3179  TCOEF   (transfer functions ITRF = 1 FG, 2 MS, 3 Bredmose, 4 QuadWave)
//   SWAN 41.51 swancom4.ftn:3430-3609  FAC3WW  (ITRIAD = 2 SPB & ITRIAD = 3 FTIM: QTRI1 & QTRI2 tables)
//   SWAN 41.51 swancom4.ftn:5099-5309  SWFTIM  (collinear sum + diff CSUM/CDIF, 2*CSUM - 4*CDIF, Patankar)
//   SWAN 41.51 swanser.ftn:694-715     KSCIP1  (dispersion wavenumber K3 for FAC3WW)
//
// Operation order matches pinned serial gfortran -O left-to-right IEEE-754 arithmetic via non-contracted
// swg::math::detail::{add_f,sub_f,mul_f,div_f,sqrt_f}. Transcendentals in CONS / BIPH / TCOEF follow
// NUMERIC §6.4 (strict expf / sinf / tanhf / logf / powf).
// Compile-time mutant isolation: template<bool kMutants = false> eliminates ALL mutant branches when false.
// Zero STL, zero dynamic allocation, zero exceptions, zero virtuals, zero static locals, zero bare double.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/math.h"
#include "math/strict.h"

namespace swg {
namespace phys {

enum NlExtEvent : uint32_t {
  kNlExtEvRange4Fail = 1u << 0,
  kNlExtEvSnl1Ran = 1u << 1,
  kNlExtEvSnl1Percir = 1u << 2,
  kNlExtEvSnl3Ran = 1u << 3,
  kNlExtEvFilnl3Ran = 1u << 4,
  kNlExtEvFilnl3Floor = 1u << 5,
  kNlExtEvSpbUrsOff = 1u << 6,
  kNlExtEvSpbRan = 1u << 7,
  kNlExtEvFtimRan = 1u << 8,
  kNlExtEvSpbIdwWindow = 1u << 9,
  kNlExtEvSpbFloor = 1u << 10,
  kNlExtEvUnsupported = 1u << 11,
};

enum NlExtMutant : int32_t {
  kNlExtMutNone = 0,
  kNlExtMutSnl1DropDsnl = 1,   // zeros DSNL diagonal Jacobian in SWSNL1
  kNlExtMutSnl3DropFold = 2,   // skips periodic SA1/SA2 folding in SWSNL3
  kNlExtMutSpbCdifScale = 3,   // perturbs 4.*CDIF -> 3.5*CDIF in SWFTIM (SPB/FTIM)
  kNlExtMutSpbKbBias = 4,      // perturbs KB in FAC3WW SPB
};

// Serial single-thread Lane adapter for standalone host / single-thread calls (zero overhead).
struct SerialNlLane {
  template <class Fn>
  SWG_FN void for_bins(int32_t n, Fn fn) const {
    for (int32_t i = 0; i < n; ++i) fn(i);
  }
  SWG_FN void barrier() const {}
};

namespace detail {

SWG_FN real nlext_abs(real x) {
  return math::detail::u32_to_f32(math::detail::f32_to_u32(x) & 0x7fffffffu);
}

// Fortran SIGN(a, b): magnitude |a| with IEEE sign bit of b.
SWG_FN real nlext_sign(real a, real b) {
  const uint32_t ua = math::detail::f32_to_u32(a) & 0x7fffffffu;
  const uint32_t sb = math::detail::f32_to_u32(b) & 0x80000000u;
  return math::detail::u32_to_f32(ua | sb);
}

SWG_FN real nlext_max(real a, real b) { return a > b ? a : b; }
SWG_FN real nlext_min(real a, real b) { return a < b ? a : b; }

SWG_FN int32_t nlext_wrap_id0(int32_t iddum, int32_t mdc) {
  const int32_t r = (iddum - 1 + mdc) % mdc;
  return r < 0 ? (r + mdc) : r;
}

}  // namespace detail

// =========================================================================================================
// 1. IQUAD = 1 — SWSNL1 (Semi-implicit DIA, SWAN 41.51 swancom4.ftn:916-1148)
// =========================================================================================================
struct DiaExtConst {
  int32_t idp = 0, idp1 = 0, idm = 0, idm1 = 0;
  int32_t isp = 0, isp1 = 0, ism = 0, ism1 = 0;
  int32_t islow = 0, ishgh = 0, isclw = 0, ischg = 0;
  int32_t msc4mi = 0, msc4ma = 0, mdc4mi = 0, mdc4ma = 0;
  real awg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};  // WWAWG(1..8)
  real swg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};  // WWSWG(1..8) = WWAWG**2
  real snlc1 = real(0.0f);
  real dal1 = real(0.0f), dal2 = real(0.0f), dal3 = real(0.0f);
  real fachfr = real(0.0f);
  real pquad2 = real(3.0e7f);
  real snlcs1 = real(5.5f), snlcs2 = real(0.833f), snlcs3 = real(-1.25f);
  real pi = real(3.14159265358979323846f);
  real jacobi = real(6.28318530717958647692f);  // 2. * PI
  real pi3 = real(248.05021344239853f);         // (2. * PI)**3 (SWSNL1:1104)
  int32_t mutant = kNlExtMutNone;
};

// Populates WWSWG = WWAWG**2 (FAC4WW:310-318), JACOBI = 2*PI, PI3 = (2*PI)**3 (SWSNL1:1104).
SWG_FN void dia_ext_init_derived(DiaExtConst& q) {
  using namespace math::detail;
  for (int32_t k = 0; k < 8; ++k) q.swg[k] = mul_f(q.awg[k], q.awg[k]);
  q.jacobi = mul_f(real(2.0f), q.pi);
  q.pi3 = mul_f(mul_f(q.jacobi, q.jacobi), q.jacobi);
}

struct Snl1CompactGeom {
  int32_t maxd = 0;
  int32_t ue_rows = 0, ue_w = 0;
  int32_t sa_row0 = 0, sa_rows = 0, sa_w = 0;
  int64_t sa_sz = 0;
  int64_t off_sa1 = 0;  // 8 contiguous planes of size sa_sz: SA1, SA2, DA1C, DA1P, DA1M, DA2C, DA2P, DA2M
  int64_t total = 0;
};

SWG_FN Snl1CompactGeom snl1_compact_geom(const DiaExtConst& q, int32_t mdc) {
  Snl1CompactGeom g;
  g.maxd = q.idm1 > q.idp1 ? q.idm1 : q.idp1;
  g.ue_rows = q.ishgh - q.islow + 1;
  g.ue_w = mdc + 4 * g.maxd;
  g.sa_row0 = 1 - q.isp1;
  g.sa_rows = q.ischg - g.sa_row0 + 1;
  g.sa_w = mdc + 2 * g.maxd;
  const int64_t ue_sz = static_cast<int64_t>(g.ue_rows) * g.ue_w;
  g.sa_sz = static_cast<int64_t>(g.sa_rows) * g.sa_w;
  g.off_sa1 = ue_sz;
  g.total = ue_sz + 8 * g.sa_sz;
  return g;
}

SWG_FN int64_t snl1_compact_scratch_reals(const DiaExtConst& q, int32_t mdc) {
  return snl1_compact_geom(q, mdc).total;
}

struct Snl1Prepared {
  const real* sa1 = nullptr;
  const real* sa2 = nullptr;
  const real* da1c = nullptr;
  const real* da1p = nullptr;
  const real* da1m = nullptr;
  const real* da2c = nullptr;
  const real* da2p = nullptr;
  const real* da2m = nullptr;
  int32_t sa_row0 = 0, sa_w = 0, sa_c0 = 0;
  bool active = false;
};

// Phase A of SWSNL1 (SWAN 41.51 swancom4.ftn:916-1099): supports BOTH sweep-sector AND PERCIR folding.
template <bool kMutants = false, class Lane, class Ac2At>
SWG_FN uint32_t snl1_prepare_compact(Lane& lane, const DiaExtConst& q, int32_t mdc, int32_t msc,
                                     Ac2At ac2_at, const real* spcsig, const real* af11, real dep,
                                     real kmespc, int32_t iddlow, int32_t iddtop, real* scratch,
                                     Snl1Prepared* prep) {
  using namespace math::detail;
  *prep = Snl1Prepared{};
  const Snl1CompactGeom cg = snl1_compact_geom(q, mdc);
  const int32_t mx = cg.maxd;
  const int32_t idlow = iddlow - mx;
  const int32_t idhgh = iddtop + mx;
  if (q.islow < q.msc4mi || q.ishgh > q.msc4ma || idlow < q.mdc4mi || idhgh > q.mdc4ma) {
    return kNlExtEvRange4Fail;
  }

  // SWAN 41.51 swancom4.ftn:982-995 PERCIR vs sector bounds
  const bool percir = (iddlow == 1 && iddtop == mdc);
  const int32_t iiid = percir ? 0 : mx;
  const int32_t idclow = percir ? 1 : idlow;
  const int32_t idchgh = percir ? mdc : idhgh;
  const int32_t ue_c0 = idlow - iiid;
  const int32_t ue_n = (idhgh + iiid) - ue_c0 + 1;
  const int32_t sa_c0 = idlow;
  const int32_t sa_n = idhgh - idlow + 1;
  if (cg.sa_row0 < q.islow || q.isclw != 1 || ue_n > cg.ue_w || sa_n > cg.sa_w || ue_n <= 0 || sa_n <= 0) {
    return kNlExtEvRange4Fail;
  }

  real* const ue = scratch;
  real* const sa1 = scratch + cg.off_sa1;
  real* const sa2 = sa1 + cg.sa_sz;
  real* const da1c = sa2 + cg.sa_sz;
  real* const da1p = da1c + cg.sa_sz;
  real* const da1m = da1p + cg.sa_sz;
  real* const da2c = da1m + cg.sa_sz;
  real* const da2p = da2c + cg.sa_sz;
  real* const da2m = da2p + cg.sa_sz;

  const int32_t ue_w = cg.ue_w, islow = q.islow, ishgh = q.ishgh;
  const int32_t sa_w = cg.sa_w, sa_row0 = cg.sa_row0;

  // swancom4.ftn:974-977 CONS (strict expf in every profile, NUMERIC §6.4)
  const real x = detail::nlext_max(mul_f(mul_f(real(0.75f), dep), kmespc), real(0.5f));
  const real x2 = detail::nlext_max(mul_f(q.snlcs3, x), real(-1.0e15f));
  const real cons = mul_f(q.snlc1, add_f(real(1.0f),
      mul_f(mul_f(div_f(q.snlcs1, x), sub_f(real(1.0f), mul_f(q.snlcs2, x))), math::strict::expf(x2))));
  const real jacobi = q.jacobi;

  // swancom4.ftn:951-953, 1000-1005 UE(IS, IDDUM)
  const int32_t n1 = (msc - islow + 1) * ue_n;
  lane.for_bins(n1, [=](int32_t i) {
    const int32_t r = i / ue_n;
    const int32_t cc = i - r * ue_n;
    const int32_t is = islow + r;
    real val = real(0.0f);
    if (is >= 1) {
      const int32_t iddum = ue_c0 + cc;
      const int32_t id0 = detail::nlext_wrap_id0(iddum, mdc);
      val = mul_f(mul_f(ac2_at(id0, is - 1), spcsig[is - 1]), jacobi);
    }
    ue[static_cast<int64_t>(r) * ue_w + cc] = val;
  });
  lane.barrier();

  // swancom4.ftn:1009-1013 high-frequency tail
  const real fachfr = q.fachfr;
  lane.for_bins(ue_n, [=](int32_t cc) {
    for (int32_t is = msc + 1; is <= ishgh; ++is) {
      ue[static_cast<int64_t>(is - islow) * ue_w + cc] =
          mul_f(ue[static_cast<int64_t>(is - 1 - islow) * ue_w + cc], fachfr);
    }
  });
  lane.barrier();

  // Zero all 8 SA/DA planes across (sa_rows x sa_n) before populating [isclw..ischg, idclow..idchgh]
  const int32_t nsa = cg.sa_rows * sa_n;
  lane.for_bins(nsa, [=](int32_t i) {
    const int32_t r = i / sa_n;
    const int32_t cc = i - r * sa_n;
    const int64_t idx = static_cast<int64_t>(r) * sa_w + cc;
    sa1[idx] = real(0.0f);
    sa2[idx] = real(0.0f);
    da1c[idx] = real(0.0f);
    da1p[idx] = real(0.0f);
    da1m[idx] = real(0.0f);
    da2c[idx] = real(0.0f);
    da2p[idx] = real(0.0f);
    da2m[idx] = real(0.0f);
  });
  lane.barrier();

  // swancom4.ftn:1018-1071 SA1, SA2, DA1C/P/M, DA2C/P/M
  const int32_t id_cnt = idchgh - idclow + 1;
  const int32_t is_cnt = q.ischg - q.isclw + 1;
  const int32_t isp = q.isp, isp1 = q.isp1, ism = q.ism, ism1 = q.ism1;
  const int32_t idp = q.idp, idp1 = q.idp1, idm = q.idm, idm1 = q.idm1;
  const real a1 = q.awg[0], a2 = q.awg[1], a3 = q.awg[2], a4 = q.awg[3];
  const real a5 = q.awg[4], a6 = q.awg[5], a7 = q.awg[6], a8 = q.awg[7];
  const real dal1 = q.dal1, dal2 = q.dal2, dal3 = q.dal3, pq2 = q.pquad2;
  const int32_t msc4mi = q.msc4mi, isclw = q.isclw;

  lane.for_bins(is_cnt * id_cnt, [=](int32_t i) {
    const int32_t r_is = i / id_cnt;
    const int32_t c_id = i - r_is * id_cnt;
    const int32_t is = isclw + r_is;
    const int32_t id = idclow + c_id;
    auto U = [=](int32_t rr, int32_t col) -> real {
      return ue[static_cast<int64_t>(rr - islow) * ue_w + (col - ue_c0)];
    };
    const real e00 = U(is, id);
    const real ep1 = add_f(add_f(add_f(mul_f(a1, U(is + isp1, id + idp1)), mul_f(a2, U(is + isp1, id + idp))),
                                 mul_f(a3, U(is + isp, id + idp1))),
                           mul_f(a4, U(is + isp, id + idp)));
    const real em1 = add_f(add_f(add_f(mul_f(a5, U(is + ism1, id - idm1)), mul_f(a6, U(is + ism1, id - idm))),
                                 mul_f(a7, U(is + ism, id - idm1))),
                           mul_f(a8, U(is + ism, id - idm)));
    const real ep2 = add_f(add_f(add_f(mul_f(a1, U(is + isp1, id - idp1)), mul_f(a2, U(is + isp1, id - idp))),
                                 mul_f(a3, U(is + isp, id - idp1))),
                           mul_f(a4, U(is + isp, id - idp)));
    const real em2 = add_f(add_f(add_f(mul_f(a5, U(is + ism1, id + idm1)), mul_f(a6, U(is + ism1, id + idm))),
                                 mul_f(a7, U(is + ism, id + idm1))),
                           mul_f(a8, U(is + ism, id + idm)));
    const real cons_af = mul_f(cons, af11[is - msc4mi]);
    const real factor = mul_f(cons_af, e00);                                                     // :1042
    const real sa1a = mul_f(mul_f(e00, add_f(mul_f(ep1, dal1), mul_f(em1, dal2))), pq2);         // :1044
    const real sa1b = sub_f(sa1a, mul_f(mul_f(mul_f(ep1, em1), dal3), pq2));                     // :1045
    const real sa2a = mul_f(mul_f(e00, add_f(mul_f(ep2, dal1), mul_f(em2, dal2))), pq2);         // :1046
    const real sa2b = sub_f(sa2a, mul_f(mul_f(mul_f(ep2, em2), dal3), pq2));                     // :1047

    const int64_t idx = static_cast<int64_t>(is - sa_row0) * sa_w + (id - sa_c0);
    sa1[idx] = mul_f(factor, sa1b);                                                              // :1049
    sa2[idx] = mul_f(factor, sa2b);                                                              // :1050
    da1c[idx] = mul_f(cons_af, add_f(sa1a, sa1b));                                               // :1063
    da1p[idx] = mul_f(mul_f(factor, sub_f(mul_f(dal1, e00), mul_f(dal3, em1))), pq2);            // :1064
    da1m[idx] = mul_f(mul_f(factor, sub_f(mul_f(dal2, e00), mul_f(dal3, ep1))), pq2);            // :1065
    da2c[idx] = mul_f(cons_af, add_f(sa2a, sa2b));                                               // :1067
    da2p[idx] = mul_f(mul_f(factor, sub_f(mul_f(dal1, e00), mul_f(dal3, em2))), pq2);            // :1068
    da2m[idx] = mul_f(mul_f(factor, sub_f(mul_f(dal2, e00), mul_f(dal3, ep2))), pq2);            // :1069
  });
  lane.barrier();

  // swancom4.ftn:1076-1099 PERCIR periodic folding
  if (percir) {
    const int32_t nfold = idhgh - mdc;
    if (nfold > 0) {
      lane.for_bins(is_cnt * nfold, [=](int32_t i) {
        const int32_t r_is = i / nfold;
        const int32_t id = 1 + (i - r_is * nfold);
        const int32_t id0 = 1 - id;
        const int32_t is = isclw + r_is;
        const int64_t row_off = static_cast<int64_t>(is - sa_row0) * sa_w;
        const int64_t dst_hi = row_off + (mdc + id - sa_c0);
        const int64_t src_lo = row_off + (id - sa_c0);
        const int64_t dst_lo = row_off + (id0 - sa_c0);
        const int64_t src_hi = row_off + (mdc + id0 - sa_c0);
        sa1[dst_hi] = sa1[src_lo];
        sa2[dst_hi] = sa2[src_lo];
        da1c[dst_hi] = da1c[src_lo];
        da1p[dst_hi] = da1p[src_lo];
        da1m[dst_hi] = da1m[src_lo];
        da2c[dst_hi] = da2c[src_lo];
        da2p[dst_hi] = da2p[src_lo];
        da2m[dst_hi] = da2m[src_lo];

        sa1[dst_lo] = sa1[src_hi];
        sa2[dst_lo] = sa2[src_hi];
        da1c[dst_lo] = da1c[src_hi];
        da1p[dst_lo] = da1p[src_hi];
        da1m[dst_lo] = da1m[src_hi];
        da2c[dst_lo] = da2c[src_hi];
        da2p[dst_lo] = da2p[src_hi];
        da2m[dst_lo] = da2m[src_hi];
      });
      lane.barrier();
    }
  }

  prep->sa1 = sa1;
  prep->sa2 = sa2;
  prep->da1c = da1c;
  prep->da1p = da1p;
  prep->da1m = da1m;
  prep->da2c = da2c;
  prep->da2p = da2p;
  prep->da2m = da2m;
  prep->sa_row0 = sa_row0;
  prep->sa_w = sa_w;
  prep->sa_c0 = sa_c0;
  prep->active = true;
  (void)kMutants;
  return kNlExtEvSnl1Ran | (percir ? kNlExtEvSnl1Percir : 0u);
}

// Phase B of SWSNL1 (SWAN 41.51 swancom4.ftn:1104-1148): SFNL/SIGPI -> IMATRA/REDC0, DSNL/PI3 -> IMATDA/REDC1.
template <bool kMutants = false>
SWG_FN void snl1_bin(const DiaExtConst& q, const Snl1Prepared& p, int32_t I, int32_t J, real spcsig_i,
                     real& imatra, real& imatda, real& redc0_q, real& redc1_q) {
  using namespace math::detail;
  auto at = [&](const real* arr, int32_t r, int32_t col) -> real {
    return arr[static_cast<int64_t>(r - p.sa_row0) * p.sa_w + (col - p.sa_c0)];
  };
  real sfnl = mul_f(real(-2.0f), add_f(at(p.sa1, I, J), at(p.sa2, I, J)));
  sfnl = add_f(sfnl, mul_f(q.awg[0], add_f(at(p.sa1, I - q.isp1, J - q.idp1), at(p.sa2, I - q.isp1, J + q.idp1))));
  sfnl = add_f(sfnl, mul_f(q.awg[1], add_f(at(p.sa1, I - q.isp1, J - q.idp), at(p.sa2, I - q.isp1, J + q.idp))));
  sfnl = add_f(sfnl, mul_f(q.awg[2], add_f(at(p.sa1, I - q.isp, J - q.idp1), at(p.sa2, I - q.isp, J + q.idp1))));
  sfnl = add_f(sfnl, mul_f(q.awg[3], add_f(at(p.sa1, I - q.isp, J - q.idp), at(p.sa2, I - q.isp, J + q.idp))));
  sfnl = add_f(sfnl, mul_f(q.awg[4], add_f(at(p.sa1, I - q.ism1, J + q.idm1), at(p.sa2, I - q.ism1, J - q.idm1))));
  sfnl = add_f(sfnl, mul_f(q.awg[5], add_f(at(p.sa1, I - q.ism1, J + q.idm), at(p.sa2, I - q.ism1, J - q.idm))));
  sfnl = add_f(sfnl, mul_f(q.awg[6], add_f(at(p.sa1, I - q.ism, J + q.idm1), at(p.sa2, I - q.ism, J - q.idm1))));
  sfnl = add_f(sfnl, mul_f(q.awg[7], add_f(at(p.sa1, I - q.ism, J + q.idm), at(p.sa2, I - q.ism, J - q.idm))));

  real dsnl = mul_f(real(-2.0f), add_f(at(p.da1c, I, J), at(p.da2c, I, J)));
  dsnl = add_f(dsnl, mul_f(q.swg[0], add_f(at(p.da1p, I - q.isp1, J - q.idp1), at(p.da2p, I - q.isp1, J + q.idp1))));
  dsnl = add_f(dsnl, mul_f(q.swg[1], add_f(at(p.da1p, I - q.isp1, J - q.idp), at(p.da2p, I - q.isp1, J + q.idp))));
  dsnl = add_f(dsnl, mul_f(q.swg[2], add_f(at(p.da1p, I - q.isp, J - q.idp1), at(p.da2p, I - q.isp, J + q.idp1))));
  dsnl = add_f(dsnl, mul_f(q.swg[3], add_f(at(p.da1p, I - q.isp, J - q.idp), at(p.da2p, I - q.isp, J + q.idp))));
  dsnl = add_f(dsnl, mul_f(q.swg[4], add_f(at(p.da1m, I - q.ism1, J + q.idm1), at(p.da2m, I - q.ism1, J - q.idm1))));
  dsnl = add_f(dsnl, mul_f(q.swg[5], add_f(at(p.da1m, I - q.ism1, J + q.idm), at(p.da2m, I - q.ism1, J - q.idm))));
  dsnl = add_f(dsnl, mul_f(q.swg[6], add_f(at(p.da1m, I - q.ism, J + q.idm1), at(p.da2m, I - q.ism, J - q.idm1))));
  dsnl = add_f(dsnl, mul_f(q.swg[7], add_f(at(p.da1m, I - q.ism, J + q.idm), at(p.da2m, I - q.ism, J - q.idm))));

  if constexpr (kMutants) {
    if (q.mutant == kNlExtMutSnl1DropDsnl) dsnl = real(0.0f);
  }

  const real sigpi = mul_f(spcsig_i, q.jacobi);
  const real s_term = div_f(sfnl, sigpi);
  const real d_term = div_f(dsnl, q.pi3);
  redc0_q = add_f(redc0_q, s_term);                                                              // :1135
  redc1_q = add_f(redc1_q, d_term);                                                              // :1136
  imatra = add_f(imatra, s_term);                                                                // :1138
  imatda = sub_f(imatda, d_term);                                                                // :1139
}

template <class Lane, bool kMutants = false>
SWG_FN uint32_t snl1_point(Lane& lane, const DiaExtConst& q, int32_t mdc, int32_t msc, const real* ac2,
                           const real* spcsig, const real* af11, real dep, real kmespc, int32_t iddlow,
                           int32_t iddtop, int32_t isstop, const int32_t* idcmin, const int32_t* idcmax,
                           real* scratch, real* imatra, real* imatda, real* redc0 = nullptr,
                           real* redc1 = nullptr) {
  auto ac2_at = [=](int32_t id0, int32_t is0) -> real {
    return ac2[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is0];
  };
  Snl1Prepared prep;
  const uint32_t ev = snl1_prepare_compact<kMutants>(
      lane, q, mdc, msc, ac2_at, spcsig, af11, dep, kmespc, iddlow, iddtop, scratch, &prep);
  if (!prep.active) return ev;

  int32_t ndmax = 0;
  for (int32_t i = 1; i <= isstop; ++i) {
    const int32_t w = idcmax[i - 1] - idcmin[i - 1] + 1;
    if (w > ndmax) ndmax = w;
  }
  lane.for_bins(isstop * ndmax, [=](int32_t k) {
    const int32_t i = 1 + k / ndmax;
    const int32_t j = idcmin[i - 1] + k % ndmax;
    if (j > idcmax[i - 1]) return;
    const int32_t id0 = detail::nlext_wrap_id0(j, mdc);
    const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * (i - 1);
    real r0 = redc0 ? redc0[b] : real(0.0f);
    real r1 = redc1 ? redc1[b] : real(0.0f);
    snl1_bin<kMutants>(q, prep, i, j, spcsig[i - 1], imatra[b], imatda[b], r0, r1);
    if (redc0) redc0[b] = r0;
    if (redc1) redc1[b] = r1;
  });
  lane.barrier();
  return ev;
}

// =========================================================================================================
// 2. IQUAD = 3 — SWSNL3 + FILNL3 (Full-circle explicit DIA, SWAN 41.51 swancom4.ftn:1785-1931, 2770-2784)
// =========================================================================================================
// SWAN 41.51 swancom1.ftn:7639-7658: recompute predicate for SWSNL3 MEMNL4 (always on ITER == 1).
SWG_FN bool snl3_should_recompute(int32_t iter, int32_t swpdir, int32_t ix, int32_t iy, int32_t mxc) {
  if (iter <= 0) return false;
  if (iter == 1) return true;  // swancom1.ftn:7639-7648: every sweep on iteration 1
  if (swpdir == 1) return true;
  if (swpdir == 2 && ix == 1) return true;
  if (swpdir == 3 && iy == 1) return true;
  if (swpdir == 4 && ix == mxc && iy == 1) return true;
  return false;
}

struct Snl3CompactGeom {
  int32_t maxd = 0;
  int32_t ue_rows = 0, ue_w = 0;
  int32_t sa_row0 = 0, sa_rows = 0, sa_w = 0;
  int64_t off_sa1 = 0, off_sa2 = 0, total = 0;
};

SWG_FN Snl3CompactGeom snl3_compact_geom(const DiaExtConst& q, int32_t mdc) {
  Snl3CompactGeom g;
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

SWG_FN int64_t snl3_compact_scratch_reals(const DiaExtConst& q, int32_t mdc) {
  return snl3_compact_geom(q, mdc).total;
}

// Full-circle SWSNL3 -> MEMNL4(ID, IS) (layout id0 + mdc * is0, SWAN 41.51 swancom4.ftn:1785-1931).
template <class Lane, bool kMutants = false, class Ac2At>
SWG_FN uint32_t snl3_compute_memnl4(Lane& lane, const DiaExtConst& q, int32_t mdc, int32_t msc,
                                    Ac2At ac2_at, const real* spcsig, const real* af11, real dep,
                                    real kmespc, real* scratch, real* memnl4_out) {
  using namespace math::detail;
  const Snl3CompactGeom cg = snl3_compact_geom(q, mdc);
  const int32_t mx = cg.maxd;
  // RANGE4 IQUAD == 3 (swancom4.ftn:646-649): IDLOW = 1 - mx, IDHGH = mdc + mx
  const int32_t idlow = 1 - mx;
  const int32_t idhgh = mdc + mx;
  if (q.islow < q.msc4mi || q.ishgh > q.msc4ma || idlow < q.mdc4mi || idhgh > q.mdc4ma ||
      cg.sa_row0 < q.islow || q.isclw != 1) {
    return kNlExtEvRange4Fail;
  }

  real* const ue = scratch;
  real* const sa1 = scratch + cg.off_sa1;
  real* const sa2 = scratch + cg.off_sa2;
  const int32_t ue_w = cg.ue_w, islow = q.islow, ishgh = q.ishgh;
  const int32_t sa_w = cg.sa_w, sa_row0 = cg.sa_row0;

  // swancom4.ftn:1828-1831 CONS (strict expf in every profile, NUMERIC §6.4)
  const real x = detail::nlext_max(mul_f(mul_f(real(0.75f), dep), kmespc), real(0.5f));
  const real x2 = detail::nlext_max(mul_f(q.snlcs3, x), real(-1.0e15f));
  const real cons = mul_f(q.snlc1, add_f(real(1.0f),
      mul_f(mul_f(div_f(q.snlcs1, x), sub_f(real(1.0f), mul_f(q.snlcs2, x))), math::strict::expf(x2))));
  const real jacobi = q.jacobi;

  // swancom4.ftn:1835-1840 UE(IS, IDLOW..IDHGH)
  const int32_t n1 = (msc - islow + 1) * ue_w;
  lane.for_bins(n1, [=](int32_t i) {
    const int32_t r = i / ue_w;
    const int32_t cc = i - r * ue_w;
    const int32_t is = islow + r;
    real val = real(0.0f);
    if (is >= 1) {
      const int32_t iddum = idlow + cc;
      const int32_t id0 = detail::nlext_wrap_id0(iddum, mdc);
      val = mul_f(mul_f(ac2_at(id0, is - 1), spcsig[is - 1]), jacobi);
    }
    ue[static_cast<int64_t>(r) * ue_w + cc] = val;
  });
  lane.barrier();

  // swancom4.ftn:1842-1846 FACHFR tail
  const real fachfr = q.fachfr;
  lane.for_bins(ue_w, [=](int32_t cc) {
    for (int32_t is = msc + 1; is <= ishgh; ++is) {
      ue[static_cast<int64_t>(is - islow) * ue_w + cc] =
          mul_f(ue[static_cast<int64_t>(is - 1 - islow) * ue_w + cc], fachfr);
    }
  });
  lane.barrier();

  // Zero SA1 / SA2 across full compact window
  const int32_t nsa = cg.sa_rows * sa_w;
  lane.for_bins(nsa, [=](int32_t i) {
    sa1[i] = real(0.0f);
    sa2[i] = real(0.0f);
  });
  lane.barrier();

  // swancom4.ftn:1851-1895 unfolded interactions for IS = ISCLW..ISCHG, ID = 1..MDC
  const int32_t is_cnt = q.ischg - q.isclw + 1;
  const int32_t isp = q.isp, isp1 = q.isp1, ism = q.ism, ism1 = q.ism1;
  const int32_t idp = q.idp, idp1 = q.idp1, idm = q.idm, idm1 = q.idm1;
  const real a1 = q.awg[0], a2 = q.awg[1], a3 = q.awg[2], a4 = q.awg[3];
  const real a5 = q.awg[4], a6 = q.awg[5], a7 = q.awg[6], a8 = q.awg[7];
  const real dal1 = q.dal1, dal2 = q.dal2, dal3 = q.dal3, pq2 = q.pquad2;
  const int32_t msc4mi = q.msc4mi, isclw = q.isclw;

  lane.for_bins(is_cnt * mdc, [=](int32_t i) {
    const int32_t r_is = i / mdc;
    const int32_t id = 1 + (i - r_is * mdc);
    const int32_t is = isclw + r_is;
    auto U = [=](int32_t rr, int32_t col) -> real {
      return ue[static_cast<int64_t>(rr - islow) * ue_w + (col - idlow)];
    };
    const real e00 = U(is, id);
    const real ep1 = add_f(add_f(add_f(mul_f(a1, U(is + isp1, id + idp1)), mul_f(a2, U(is + isp1, id + idp))),
                                 mul_f(a3, U(is + isp, id + idp1))),
                           mul_f(a4, U(is + isp, id + idp)));
    const real em1 = add_f(add_f(add_f(mul_f(a5, U(is + ism1, id - idm1)), mul_f(a6, U(is + ism1, id - idm))),
                                 mul_f(a7, U(is + ism, id - idm1))),
                           mul_f(a8, U(is + ism, id - idm)));
    const real ep2 = add_f(add_f(add_f(mul_f(a1, U(is + isp1, id - idp1)), mul_f(a2, U(is + isp1, id - idp))),
                                 mul_f(a3, U(is + isp, id - idp1))),
                           mul_f(a4, U(is + isp, id - idp)));
    const real em2 = add_f(add_f(add_f(mul_f(a5, U(is + ism1, id + idm1)), mul_f(a6, U(is + ism1, id + idm))),
                                 mul_f(a7, U(is + ism, id + idm1))),
                           mul_f(a8, U(is + ism, id + idm)));
    const real factor = mul_f(mul_f(cons, af11[is - msc4mi]), e00);
    const real sa1a = mul_f(mul_f(e00, add_f(mul_f(ep1, dal1), mul_f(em1, dal2))), pq2);
    const real sa1b = sub_f(sa1a, mul_f(mul_f(mul_f(ep1, em1), dal3), pq2));
    const real sa2a = mul_f(mul_f(e00, add_f(mul_f(ep2, dal1), mul_f(em2, dal2))), pq2);
    const real sa2b = sub_f(sa2a, mul_f(mul_f(mul_f(ep2, em2), dal3), pq2));
    const int64_t idx = static_cast<int64_t>(is - sa_row0) * sa_w + (id - idlow);
    sa1[idx] = mul_f(factor, sa1b);
    sa2[idx] = mul_f(factor, sa2b);
  });
  lane.barrier();

  // swancom4.ftn:1900-1908 periodic fold ID = 1 .. IDHGH - MDC (= mx)
  bool do_fold = (mx > 0);
  if constexpr (kMutants) {
    if (q.mutant == kNlExtMutSnl3DropFold) do_fold = false;
  }
  if (do_fold) {
    lane.for_bins(is_cnt * mx, [=](int32_t i) {
      const int32_t r_is = i / mx;
      const int32_t id = 1 + (i - r_is * mx);
      const int32_t id0 = 1 - id;
      const int32_t is = isclw + r_is;
      const int64_t row_off = static_cast<int64_t>(is - sa_row0) * sa_w;
      sa1[row_off + (mdc + id - idlow)] = sa1[row_off + (id - idlow)];
      sa2[row_off + (mdc + id - idlow)] = sa2[row_off + (id - idlow)];
      sa1[row_off + (id0 - idlow)] = sa1[row_off + (mdc + id0 - idlow)];
      sa2[row_off + (id0 - idlow)] = sa2[row_off + (mdc + id0 - idlow)];
    });
    lane.barrier();
  }

  // swancom4.ftn:1913-1931 SFNL -> MEMNL4(J, I) = SFNL(I, J) / SIGPI
  lane.for_bins(msc * mdc, [=](int32_t k) {
    const int32_t I = 1 + k / mdc;
    const int32_t J = 1 + k % mdc;
    auto S1 = [=](int32_t r, int32_t col) -> real {
      return sa1[static_cast<int64_t>(r - sa_row0) * sa_w + (col - idlow)];
    };
    auto S2 = [=](int32_t r, int32_t col) -> real {
      return sa2[static_cast<int64_t>(r - sa_row0) * sa_w + (col - idlow)];
    };
    real sfnl = mul_f(real(-2.0f), add_f(S1(I, J), S2(I, J)));
    sfnl = add_f(sfnl, mul_f(a1, add_f(S1(I - isp1, J - idp1), S2(I - isp1, J + idp1))));
    sfnl = add_f(sfnl, mul_f(a2, add_f(S1(I - isp1, J - idp), S2(I - isp1, J + idp))));
    sfnl = add_f(sfnl, mul_f(a3, add_f(S1(I - isp, J - idp1), S2(I - isp, J + idp1))));
    sfnl = add_f(sfnl, mul_f(a4, add_f(S1(I - isp, J - idp), S2(I - isp, J + idp))));
    sfnl = add_f(sfnl, mul_f(a5, add_f(S1(I - ism1, J + idm1), S2(I - ism1, J - idm1))));
    sfnl = add_f(sfnl, mul_f(a6, add_f(S1(I - ism1, J + idm), S2(I - ism1, J - idm))));
    sfnl = add_f(sfnl, mul_f(a7, add_f(S1(I - ism, J + idm1), S2(I - ism, J - idm1))));
    sfnl = add_f(sfnl, mul_f(a8, add_f(S1(I - ism, J + idm), S2(I - ism, J - idm))));
    const real sigpi = mul_f(spcsig[I - 1], jacobi);
    memnl4_out[static_cast<int64_t>(J - 1) + static_cast<int64_t>(mdc) * (I - 1)] = div_f(sfnl, sigpi);
  });
  lane.barrier();
  return kNlExtEvSnl3Ran;
}

// FILNL3 (SWAN 41.51 swancom4.ftn:2770-2784): Patankar split of MEMNL4 -> IMATRA/IMATDA & REDC0/1(:,:,1).
template <class Lane>
SWG_FN uint32_t filnl3_point(Lane& lane, int32_t mdc, int32_t isstop, const int32_t* idcmin,
                             const int32_t* idcmax, const real* ac2, const real* memnl4,
                             real* imatra, real* imatda, real* redc0 = nullptr, real* redc1 = nullptr) {
  using namespace math::detail;
  int32_t ndmax = 0;
  for (int32_t i = 1; i <= isstop; ++i) {
    const int32_t w = idcmax[i - 1] - idcmin[i - 1] + 1;
    if (w > ndmax) ndmax = w;
  }
  lane.for_bins(isstop * ndmax, [=](int32_t k) {
    const int32_t is = 1 + k / ndmax;
    const int32_t iddum = idcmin[is - 1] + k % ndmax;
    if (iddum > idcmax[is - 1]) return;
    const int32_t id0 = detail::nlext_wrap_id0(iddum, mdc);
    const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * (is - 1);
    const real m = memnl4[b];
    if (m > real(0.0f)) {                                                                        // :2774-2776
      imatra[b] = add_f(imatra[b], m);
      if (redc0) redc0[b] = add_f(redc0[b], m);
    } else {                                                                                     // :2777-2782
      // MAX(1.E-18, AC2) -> gfortran maxss operand order: first arg 1.E-18
      const real denom = detail::nlext_max(real(1.0e-18f), ac2[b]);
      const real dq = div_f(m, denom);
      imatda[b] = sub_f(imatda[b], dq);
      if (redc1) redc1[b] = add_f(redc1[b], dq);
    }
  });
  lane.barrier();
  return kNlExtEvFilnl3Ran;
}

// =========================================================================================================
// 3. ITRIAD = 2 (SPB, Becq-Girard et al. 1999) & ITRIAD = 3 (FTIM)
//    SWAN 41.51 swancom4.ftn:2999-3179 TCOEF, :3430-3609 FAC3WW, :5099-5309 SWFTIM
// =========================================================================================================
struct SpbConst {
  int32_t itriad = 2;       // 2 = SPB (Becq-Girard et al. 1999), 3 = FTIM
  int32_t itrf = 2;         // transfer func: 1=FG, 2=Madsen-Sorensen (SPB default), 3=Bredmose, 4=QuadWave
  real ptriad1 = real(0.90f);  // TRFAC (SPB default 0.90 per swanpre1.ftn:3379)
  real ptriad4 = real(0.63f);  // URCRIT
  real ptriad5 = real(0.1f);   // URSLIM (Ursell activation threshold)
  real ptriad6 = real(0.95f);  // SPB a (KB = a*KM + b)
  real ptriad7 = real(0.0f);   // SPB b
  real ptriad8 = real(-1.0f);  // DINT [deg], or -1. for full directional integration (SPB default)
  real pi = real(3.14159265358979323846f);
  real pi2 = real(6.28318530717958647692f);
  real grav = real(9.81f);
  real ddir = real(0.0f);
  real frintf = real(0.0f);
  real depmin = real(0.05f);
  int32_t idw = -1;            // NINT(PWDTH / (2*DDIR)) when ptriad8 != -1., else -1
  int32_t fulcir = 1;
  int32_t mutant = kNlExtMutNone;
};

// Exact total pair count J_max = SUM_{is1=1..msc} ((is1 - 1) + msc) = msc * (3 * msc - 1) / 2.
SWG_FN int32_t spb_pair_count(int32_t msc) { return (msc * (3 * msc - 1)) / 2; }

// Scratch reals needed for swftim_point: E[msc] + ED[msc] + CSUM[mdc*msc] + CDIF[mdc*msc] + ED_ALL[msc].
SWG_FN int64_t swftim_scratch_reals(int32_t mdc, int32_t msc) {
  return 2 * static_cast<int64_t>(mdc) * msc + static_cast<int64_t>(msc);
}

// SWAN 41.51 swanser.ftn:694-715 KSCIP1 wavenumber K only (used by FAC3WW for K3).
SWG_FN real spb_kscip1_k(real sig, real dep, real grav) {
  using namespace math::detail;
  const real rootdg = sqrt_f(div_f(dep, grav));
  const real snd = mul_f(sig, rootdg);
  if (snd >= real(2.5f)) {
    return div_f(mul_f(sig, sig), grav);
  }
  if (snd < real(1.0e-6f)) {
    return div_f(snd, dep);
  }
  const real snd2 = mul_f(snd, snd);
  const real p2 = mul_f(snd2, snd2);
  const real p3 = mul_f(p2, snd2);
  const real p4 = mul_f(p2, p2);
  const real poly = add_f(sub_f(add_f(add_f(real(1.0f), mul_f(real(0.666f), snd2)),
                                      mul_f(real(0.445f), p2)),
                                mul_f(real(0.105f), p3)),
                          mul_f(real(0.272f), p4));
  const real c = sqrt_f(div_f(mul_f(grav, dep), add_f(snd2, div_f(real(1.0f), poly))));
  return div_f(sig, c);
}

// SWAN 41.51 swancom4.ftn:2999-3179 TCOEF (ITRF = 1 FG, 2 Madsen-Sorensen, 3 Bredmose, 4 QuadWave1D).
template <class Profile = math::Strict>
SWG_FN void spb_tcoef(int32_t itrf, real w1, real w2, real w12, real k1, real k2, real k12,
                      real dep, real grav, real* r_out, real* s_out) {
  using namespace math::detail;
  real r = real(0.0f);
  real s = real(1.0f);
  if (!(w1 != real(0.0f)) || !(k1 != real(0.0f))) {                                              // :3136
    *r_out = r;
    *s_out = s;
    return;
  }
  const real dep2 = mul_f(dep, dep);                                                             // :3140
  const real dep3 = mul_f(dep2, dep);                                                            // :3141
  const real b = div_f(real(1.0f), real(15.0f));                                                 // :3143
  const real b2 = mul_f(real(2.0f), b);                                                          // :3144
  const real b3 = add_f(b, div_f(real(1.0f), real(3.0f)));                                       // :3145

  if (itrf == 1) {                                                                               // :3147-3150 FG
    r = mul_f(real(0.75f), w1);
    s = mul_f(-dep, sqrt_f(mul_f(grav, dep)));
  } else if (itrf == 2) {                                                                        // :3152-3159 MS
    const real k2_k12 = mul_f(k2, k12);
    const real prod = detail::nlext_sign(detail::nlext_max(real(1.0e-20f), detail::nlext_abs(k2_k12)), k2_k12);
    const real ksum = add_f(k2, k12);
    r = mul_f(add_f(real(0.5f), div_f(mul_f(w2, w12), mul_f(mul_f(grav, dep), prod))), mul_f(ksum, ksum));
    const real k1_3 = mul_f(mul_f(k1, k1), k1);
    const real t1 = mul_f(mul_f(grav, dep), k1);
    const real t2 = mul_f(mul_f(mul_f(b2, grav), dep3), k1_3);
    const real t3 = mul_f(mul_f(mul_f(b3, dep2), k1), mul_f(w1, w1));
    s = mul_f(div_f(real(-2.0f), grav), sub_f(add_f(t1, t2), t3));
  } else if (itrf == 3 || itrf == 4) {                                                           // :3161-3175 Bredmose / QuadWave
    const real a1 = real(1.0f), a2 = real(0.4f), a3 = real(5.5f);
    const real klm = add_f(k2, k12);
    const real wlm2 = mul_f(mul_f(grav, klm), Profile::tanhf(mul_f(klm, dep)));
    const real abs_klm = detail::nlext_abs(klm);
    const real fac1 = mul_f(mul_f(abs_klm, dep), Profile::powf(div_f(abs_klm, detail::nlext_abs(k1)), a1));
    real fac2 = Profile::expf(-Profile::powf(div_f(fac1, a3), a2));
    if (itrf == 3) fac2 = real(1.0f);
    const real w2_w12 = mul_f(w2, w12);
    const real prod = detail::nlext_sign(detail::nlext_max(real(1.0e-20f), detail::nlext_abs(w2_w12)), w2_w12);
    const real p1_in = add_f(mul_f(mul_f(wlm2, k2), k12),
                             mul_f(mul_f(w1, klm), add_f(mul_f(k2, w12), mul_f(k12, w2))));
    const real p2 = div_f(mul_f(mul_f(real(-0.5f), fac2), wlm2), grav);
    const real p2_in = sub_f(mul_f(w2, w12), mul_f(w1, w1));
    // Exact left-to-right: (-0.5 * FAC2 * GRAV / PROD) * p1_in - (0.5 * FAC2 * WLM2 / GRAV) * p2_in
    const real term1 = mul_f(div_f(mul_f(mul_f(real(-0.5f), fac2), grav), prod), p1_in);
    const real term2 = mul_f(p2, p2_in);
    r = add_f(term1, term2);
    s = div_f(sub_f(mul_f(w1, w1), wlm2), sub_f(k1, klm));
  }
  *r_out = r;
  *s_out = s;
}

// Depth-independent QTRI1 interpolation table for FAC3WW (ITRIAD = 2 or 3, swancom4.ftn:3473-3484, 3548-3559).
// Outputs: qtri1_wis[npairs], qtri1_is3[npairs] (1-based Fortran IS3, 0 when out of spectral range).
template <class Profile = math::Strict>
SWG_FN void spb_build_qtri1(const SpbConst& t, int32_t msc, const real* spcsig,
                            real* qtri1_wis, int32_t* qtri1_is3) {
  using namespace math::detail;
  const real sig0 = spcsig[0];
  const real sig_max = spcsig[msc - 1];
  int32_t j = 0;
  for (int32_t is1 = 0; is1 < msc; ++is1) {
    const real sig1 = spcsig[is1];
    // Sum interactions: IS2 = 1 .. IS1-1
    for (int32_t is2 = 0; is2 < is1; ++is2) {
      const real sig3 = sub_f(sig1, spcsig[is2]);
      if (sig3 > sig0) {
        const real isb = div_f(Profile::logf(div_f(sig3, sig0)), t.frintf);
        const int32_t is3_0 = static_cast<int32_t>(isb);
        qtri1_wis[j] = sub_f(isb, static_cast<real>(is3_0));
        qtri1_is3[j] = is3_0 + 1;  // 1-based Fortran IS3
      } else {
        qtri1_wis[j] = real(0.0f);
        qtri1_is3[j] = 0;
      }
      ++j;
    }
    // Difference interactions: IS2 = 1 .. MSC
    for (int32_t is2 = 0; is2 < msc; ++is2) {
      const real sig3 = add_f(sig1, spcsig[is2]);
      if (sig3 < sig_max) {
        const real isb = div_f(Profile::logf(div_f(sig3, sig0)), t.frintf);
        const int32_t is3_0 = static_cast<int32_t>(isb);
        qtri1_wis[j] = sub_f(isb, static_cast<real>(is3_0));
        qtri1_is3[j] = is3_0 + 1;
      } else {
        qtri1_wis[j] = real(0.0f);
        qtri1_is3[j] = 0;
      }
      ++j;
    }
  }
}

// Per-point QTRI2(J, 1..4) table builder for FAC3WW (ITRIAD = 2 SPB or 3 FTIM, swancom4.ftn:3440-3607).
// SoA layout: qtri2_out[k * npairs + j] for k in {0, 1, 2, 3} matching Fortran QTL2(J, k+1).
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN void spb_build_qtri2_point(const SpbConst& t, int32_t msc, const real* spcsig, const real* kw1,
                                  const real* cg1, real dep, real* qtri2_out) {
  using namespace math::detail;
  const int32_t npairs = spb_pair_count(msc);
  real* const q0 = qtri2_out;
  real* const q1 = qtri2_out + npairs;
  real* const q2 = qtri2_out + 2 * static_cast<int64_t>(npairs);
  real* const q3 = qtri2_out + 3 * static_cast<int64_t>(npairs);
  const bool wet = (dep > t.depmin);

  int32_t j = 0;
  for (int32_t is1 = 0; is1 < msc; ++is1) {
    const real sig1 = spcsig[is1];
    const real k1 = wet ? kw1[is1] : real(-1.0f);
    const real cg_1 = wet ? cg1[is1] : real(0.0f);

    // Sum interactions: IS2 = 1 .. IS1-1 (swancom4.ftn:3459-3530)
    for (int32_t is2 = 0; is2 < is1; ++is2) {
      const real sig2 = spcsig[is2];
      const real k2 = wet ? kw1[is2] : real(-1.0f);
      const real sig3 = sub_f(sig1, sig2);
      const real k3 = wet ? spb_kscip1_k(sig3, dep, t.grav) : real(-1.0f);
      const real dk = sub_f(add_f(k3, k2), k1);                                                  // :3496
      const real df = div_f(mul_f(t.frintf, sig2), t.pi2);                                       // :3497
      real rint = real(0.0f);
      if (wet) {                                                                                 // :3501-3512
        real rr = real(0.0f), ss = real(1.0f);
        spb_tcoef<Profile>(t.itrf, sig1, sig2, sig3, k1, k2, k3, dep, t.grav, &rr, &ss);
        rint = div_f(rr, ss);
        q1[j] = rint;
        spb_tcoef<Profile>(t.itrf, sig2, sig1, -sig3, k2, k1, -k3, dep, t.grav, &rr, &ss);
        q2[j] = div_f(rr, ss);
        spb_tcoef<Profile>(t.itrf, sig3, sig1, -sig2, k3, k1, -k2, dep, t.grav, &rr, &ss);
        q3[j] = div_f(rr, ss);
      } else {
        q1[j] = real(0.0f);
        q2[j] = real(0.0f);
        q3[j] = real(0.0f);
      }
      real ft = real(0.0f);
      if (t.itriad == 2) {                                                                       // :3517-3521 SPB
        const real km = detail::nlext_min(detail::nlext_min(k1, k2), k3);
        real kb = add_f(mul_f(t.ptriad6, km), t.ptriad7);
        if constexpr (kMutants) {
          if (t.mutant == kNlExtMutSpbKbBias) kb = add_f(kb, real(0.02f));
        }
        ft = div_f(mul_f(kb, df), add_f(mul_f(dk, dk), mul_f(kb, kb)));
      } else {                                                                                   // :3522-3526 FTIM
        ft = div_f(df, detail::nlext_max(detail::nlext_abs(dk), mul_f(real(0.1f), k1)));
      }
      q0[j] = mul_f(mul_f(mul_f(t.ptriad1, ft), cg_1), rint);                                    // :3528
      ++j;
    }

    // Difference interactions: IS2 = 1 .. MSC (swancom4.ftn:3534-3605)
    for (int32_t is2 = 0; is2 < msc; ++is2) {
      const real sig2 = spcsig[is2];
      const real k2 = wet ? kw1[is2] : real(-1.0f);
      const real sig3 = add_f(sig1, sig2);
      const real k3 = wet ? spb_kscip1_k(sig3, dep, t.grav) : real(-1.0f);
      const real dk = sub_f(add_f(k1, k2), k3);                                                  // :3571
      const real df = div_f(mul_f(t.frintf, sig2), t.pi2);                                       // :3572
      real rint = real(0.0f);
      if (wet) {                                                                                 // :3576-3587
        real rr = real(0.0f), ss = real(1.0f);
        spb_tcoef<Profile>(t.itrf, sig3, sig2, sig1, k3, k2, k1, dep, t.grav, &rr, &ss);
        q1[j] = div_f(rr, ss);
        spb_tcoef<Profile>(t.itrf, sig2, sig3, -sig1, k2, k3, -k1, dep, t.grav, &rr, &ss);
        q2[j] = div_f(rr, ss);
        spb_tcoef<Profile>(t.itrf, sig1, sig3, -sig2, k1, k3, -k2, dep, t.grav, &rr, &ss);
        rint = div_f(rr, ss);
        q3[j] = rint;
      } else {
        q1[j] = real(0.0f);
        q2[j] = real(0.0f);
        q3[j] = real(0.0f);
      }
      real ft = real(0.0f);
      if (t.itriad == 2) {                                                                       // :3592-3596 SPB
        const real km = detail::nlext_min(detail::nlext_min(k1, k2), k3);
        real kb = add_f(mul_f(t.ptriad6, km), t.ptriad7);
        if constexpr (kMutants) {
          if (t.mutant == kNlExtMutSpbKbBias) kb = add_f(kb, real(0.02f));
        }
        ft = div_f(mul_f(kb, df), add_f(mul_f(dk, dk), mul_f(kb, kb)));
      } else {                                                                                   // :3597-3601 FTIM
        ft = div_f(df, detail::nlext_max(detail::nlext_abs(dk), mul_f(real(0.1f), k1)));
      }
      q0[j] = mul_f(mul_f(mul_f(t.ptriad1, ft), cg_1), rint);                                    // :3603
      ++j;
    }
  }
}

// SWFTIM point kernel for ITRIAD = 2 (SPB) & ITRIAD = 3 (FTIM) (SWAN 41.51 swancom4.ftn:5099-5306).
// scratch requires >= swftim_scratch_reals(mdc, msc) reals.
template <class Lane, bool kMutants = false>
SWG_FN uint32_t swftim_point(Lane& lane, const SpbConst& t, int32_t mdc, int32_t msc, const real* ac2,
                             const real* spcsig, const real* qtri1_wis, const int32_t* qtri1_is3,
                             const real* qtri2, real ursell, real biph, int32_t iddlow, int32_t iddtop,
                             int32_t isstop, const int32_t* idcmin, const int32_t* idcmax, real* scratch,
                             real* imatra, real* imatda, real* redc0 = nullptr, real* redc1 = nullptr) {
  using namespace math::detail;
  if (t.itriad != 2 && t.itriad != 3) return kNlExtEvUnsupported;
  if (ursell < t.ptriad5) return kNlExtEvSpbUrsOff;                                              // :5108

  const real sinbph = (t.itriad == 2) ? real(1.0f) : math::strict::sinf(-biph);                  // :5112-5116
  const int32_t idw = t.idw;
  const int32_t npairs = spb_pair_count(msc);
  const real* const q0 = qtri2;
  const real* const q1 = qtri2 + npairs;
  const real* const q2 = qtri2 + 2 * static_cast<int64_t>(npairs);
  const real* const q3 = qtri2 + 3 * static_cast<int64_t>(npairs);

  real* const csum = scratch;
  real* const cdif = scratch + static_cast<int64_t>(mdc) * msc;
  real* const ed_all = scratch + 2 * static_cast<int64_t>(mdc) * msc;

  // Zero CSUM / CDIF
  lane.for_bins(2 * mdc * msc, [=](int32_t i) { csum[i] = real(0.0f); });
  lane.barrier();

  const real pi2 = mul_f(real(2.0f), t.pi);
  if (idw == -1) {                                                                               // :5129-5131
    lane.for_bins(msc, [=](int32_t is0) {
      real s = real(0.0f);
      for (int32_t id = 0; id < mdc; ++id) {
        s = add_f(s, ac2[static_cast<int64_t>(id) + static_cast<int64_t>(mdc) * is0]);
      }
      ed_all[is0] = mul_f(mul_f(mul_f(s, pi2), spcsig[is0]), t.ddir);
    });
    lane.barrier();
  }

  const int32_t nii = iddtop - iddlow + 1;
  const real sig0 = spcsig[0];
  const real sig_max = spcsig[msc - 1];
  const real ddir = t.ddir;
  const int32_t fulcir = t.fulcir;

  // Per active sweep direction II = IDDLOW..IDDTOP (parallel over directions, exact Fortran J/IP/IM order!)
  lane.for_bins(nii, [=](int32_t k) {
    const int32_t ii = iddlow + k;
    const int32_t id0 = detail::nlext_wrap_id0(ii, mdc);
    auto E_of = [=](int32_t is0) -> real {
      return mul_f(mul_f(ac2[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is0], pi2), spcsig[is0]);
    };
    int32_t id1 = ii - idw;
    int32_t id2 = ii + idw;
    if (!fulcir) {
      if (id1 < 1) id1 = 1;
      if (id2 > mdc) id2 = mdc;
    }
    auto ED_of = [=](int32_t is0) -> real {
      if (idw == -1) return ed_all[is0];
      real s = real(0.0f);
      for (int32_t iddum = id1; iddum <= id2; ++iddum) {
        const int32_t idd0 = detail::nlext_wrap_id0(iddum, mdc);
        s = add_f(s, ac2[static_cast<int64_t>(idd0) + static_cast<int64_t>(mdc) * is0]);
      }
      s = mul_f(mul_f(s, pi2), spcsig[is0]);
      if (idw != 0) s = mul_f(s, ddir);
      return s;
    };

    int32_t j = 0;
    for (int32_t ip = 0; ip < msc; ++ip) {
      const real e0 = E_of(ip);
      const real ed0 = ED_of(ip);
      const real w0 = spcsig[ip];
      real csum_acc = real(0.0f);
      // Sum contribution: IM = 1 .. IP-1 (swancom4.ftn:5171-5221)
      for (int32_t im = 0; im < ip; ++im) {
        const real em = E_of(im);
        const real edm = ED_of(im);
        const real wpm = sub_f(w0, spcsig[im]);
        real epm = real(0.0f);
        real edpm = real(0.0f);
        if (wpm > sig0) {
          const real wis = qtri1_wis[j];
          const int32_t ipm0 = qtri1_is3[j] - 1;
          const real omw = sub_f(real(1.0f), wis);
          epm = add_f(mul_f(omw, E_of(ipm0)), mul_f(wis, E_of(ipm0 + 1)));
          edpm = add_f(mul_f(omw, ED_of(ipm0)), mul_f(wis, ED_of(ipm0 + 1)));
        }
        const real ee1 = mul_f(real(0.5f), add_f(mul_f(em, edpm), mul_f(edm, epm)));
        const real ee2 = mul_f(real(0.5f), add_f(mul_f(e0, edpm), mul_f(ed0, epm)));
        const real ee3 = mul_f(real(0.5f), add_f(mul_f(em, ed0), mul_f(edm, e0)));
        const real ft = mul_f(q0[j], sinbph);
        const real stri = sub_f(sub_f(mul_f(q1[j], ee1), mul_f(q2[j], ee2)), mul_f(q3[j], ee3));
        csum_acc = add_f(csum_acc, mul_f(ft, stri));
        ++j;
      }
      csum[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * ip] = csum_acc;

      real cdif_acc = real(0.0f);
      // Difference contribution: IM = 1 .. MSC (swancom4.ftn:5225-5275)
      for (int32_t im = 0; im < msc; ++im) {
        const real em = E_of(im);
        const real edm = ED_of(im);
        const real wpm = add_f(w0, spcsig[im]);
        real epm = real(0.0f);
        real edpm = real(0.0f);
        if (wpm < sig_max) {
          const real wis = qtri1_wis[j];
          const int32_t ipm0 = qtri1_is3[j] - 1;
          const real omw = sub_f(real(1.0f), wis);
          epm = add_f(mul_f(omw, E_of(ipm0)), mul_f(wis, E_of(ipm0 + 1)));
          edpm = add_f(mul_f(omw, ED_of(ipm0)), mul_f(wis, ED_of(ipm0 + 1)));
        }
        const real ee1 = mul_f(real(0.5f), add_f(mul_f(em, ed0), mul_f(edm, e0)));
        const real ee2 = mul_f(real(0.5f), add_f(mul_f(e0, edpm), mul_f(ed0, epm)));
        const real ee3 = mul_f(real(0.5f), add_f(mul_f(em, edpm), mul_f(edm, epm)));
        const real ft = mul_f(q0[j], sinbph);
        const real stri = sub_f(sub_f(mul_f(q1[j], ee1), mul_f(q2[j], ee2)), mul_f(q3[j], ee3));
        cdif_acc = add_f(cdif_acc, mul_f(ft, stri));
        ++j;
      }
      cdif[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * ip] = cdif_acc;
    }
  });
  lane.barrier();

  // Assemble STRI = 2.*CSUM - 4.*CDIF and apply Patankar split (swancom4.ftn:5283-5304)
  real cdif_coef = real(4.0f);
  if constexpr (kMutants) {
    if (t.mutant == kNlExtMutSpbCdifScale) cdif_coef = real(3.5f);
  }
  int32_t ndmax = 0;
  for (int32_t i = 1; i <= isstop; ++i) {
    const int32_t w = idcmax[i - 1] - idcmin[i - 1] + 1;
    if (w > ndmax) ndmax = w;
  }
  lane.for_bins(isstop * ndmax, [=](int32_t k) {
    const int32_t is = 1 + k / ndmax;
    const int32_t iddum = idcmin[is - 1] + k % ndmax;
    if (iddum > idcmax[is - 1]) return;
    const int32_t id0 = detail::nlext_wrap_id0(iddum, mdc);
    const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * (is - 1);
    const real sigpi = mul_f(spcsig[is - 1], pi2);
    const real stri = sub_f(mul_f(real(2.0f), csum[b]), mul_f(cdif_coef, cdif[b]));              // :5288
    if (stri > real(0.0f)) {                                                                     // :5294-5296
      const real dq = div_f(stri, sigpi);
      imatra[b] = add_f(imatra[b], dq);
      if (redc0) redc0[b] = add_f(redc0[b], dq);
    } else {                                                                                     // :5297-5302
      const real denom = detail::nlext_max(real(1.0e-18f), mul_f(ac2[b], sigpi));
      const real dq = div_f(stri, denom);
      imatda[b] = sub_f(imatda[b], dq);
      if (redc1) redc1[b] = add_f(redc1[b], dq);
    }
  });
  lane.barrier();

  uint32_t ev = (t.itriad == 2) ? kNlExtEvSpbRan : kNlExtEvFtimRan;
  if (idw != -1) ev |= kNlExtEvSpbIdwWindow;
  return ev;
}

}  // namespace phys
}  // namespace swg
