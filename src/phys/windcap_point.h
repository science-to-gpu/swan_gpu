// WindCapPointFn<LayoutPolicy, FpProfile, Math, kCapture>: the structured point task of SWOMPU with wind input,
// whitecapping, spherical coordinates and ADDDIS, composed from the transport phase headers (ADR-0006 §1).
//
//   Phase 0 : transport_prep.h  (SWOMPU early exits, SWPSEL mask, SPROSD ca/cx/cy) + spherical.h DSPHER CTTMP
//             WINDP1 values from the frozen per-point table; COMPDA(K,JUSTAR) = UFRIC  (swancom1.ftn:3410-3421)
//   Phase 1 : transport_pred.h  (SPREDT, iteration 1)
//   Phase 2 : transport_intgrl.h (SINTGRL, JHS) + swcap.h M_WCAP moments (task-local)
//   Phase 3 : SOURCE (swancom1.ftn:7293-7517): IMATRA = IMATDA = 0, wind (swind.h WNDPAR | SWIND5), SWCAP IWCAP = 7
//             ACTION (swancom1.ftn:5373-5478): SORDUP / STRSXY (Cartesian or spherical) + STRSD, TRAC0/TRAC1
//             SOLPRE (transport_solpre.h)
//   Phase 4 : SOLMAT + RESCALE (transport_solmat.h, transport_rescale.h)
//   Phase 5 : ADDDIS (swancom5.ftn:4838-5155) when LADDS — serial fold, the oracle's order
//   Phase 6 : WINDP3 (swancom3.ftn:1378-1547) for IWIND 1/2 (PRECOR iteration 1)
// PHILIM (PNUMS(20) < 100) and the nonstationary terms are refused by the admission (point/windcap_case.h).
//
// Order of SWOMPU kept exactly: WINDP1 before the predictor, SINTGRL after SPREDT, SOURCE before ACTION,
// ADDDIS on the solved spectrum, WINDP3 last. Every accumulation keeps the oracle's operation order.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/handles.h"
#include "core/lane.h"
#include "core/policy.h"
#include "math/bits.h"
#include "math/math.h"
#include "phys/spherical.h"
#include "phys/swcap.h"
#include "phys/swind.h"
#include "phys/transport_intgrl.h"
#include "phys/transport_pred.h"
#include "phys/transport_prep.h"
#include "phys/transport_rescale.h"
#include "phys/transport_solmat.h"
#include "phys/transport_solpre.h"
#include "phys/workspace.h"
#include "point/windcap_model.h"

namespace swg {
namespace phys {

template <class LayoutPolicy>
struct WWorkspace : PointWorkspace<LayoutPolicy> {
  real* wcap = nullptr;    // [msc]
  real* alim1d = nullptr;  // [msc]
  real* cttmp = nullptr;   // [mdc]
  real* scal = nullptr;    // [kWScal]
  real* groww = nullptr;   // [nb]
  real* gen0 = nullptr;    // [nb]
  real* gen1 = nullptr;    // [nb]
  real* tr01 = nullptr;    // [nb]
  real* tr11 = nullptr;
  real* tr02 = nullptr;
  real* tr12 = nullptr;
  real* cad = nullptr;     // [nb]
};

SWG_FN real w_snan() { return math::detail::u32_to_f32(kWSnanBits); }

// ADDDIS arithmetic (swancom5.ftn:4885-5148): every operation explicitly rounded, never contracted. The prod profile
// contracts a*b+c into an FMA (--fmad=true, -ffp-contract=fast) and does so differently in the prepared chain (product
// stored, added later) and in the serial fold (product fused into the accumulation): 2.67e-7 relative on
// JDISS/JGSXW/JDSXW (critic, adddis-prod-probe.json). With these the two paths round every term identically in strict
// AND prod, i.e. both are the oracle's REAL*4 order. CUDA: __fmul_rn/__fadd_rn/__fsub_rn are never fused; host: the
// product passes an empty asm (the compiler cannot see through it, so it cannot fuse it into the following add).
SWG_FN real ad_mul(real a, real b) {
#if defined(__CUDA_ARCH__)
  return __fmul_rn(a, b);
#else
  real p = a * b;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  __asm__("" : "+x"(p));
#elif defined(__GNUC__) && defined(__aarch64__)
  __asm__("" : "+w"(p));
#else
  volatile real vp = p;
  p = vp;
#endif
  return p;
#endif
}
SWG_FN real ad_add(real a, real b) { return math::detail::add_f(a, b); }
SWG_FN real ad_sub(real a, real b) { return math::detail::sub_f(a, b); }
SWG_FN real ad_abs(real a) { return a < real(0) ? -a : a; }  // the oracle's ABS as written (sign flip, -0 kept)
// Leader chain + column store: sums of already-rounded values only (no product anywhere in reach), so a plain add
// cannot be contracted and rounds exactly like add.rn. It is kept plain on purpose: the explicit add.rn of __fadd_rn
// constrains ptxas scheduling of this dependent chain, +9.1 ms/it (+15.5 %) on wind_cap prod B=1 [M] (67.8 vs 58.6
// ms/it, bit-identical traces). Every operand that is a product goes through ad_mul first (prepared pass, serial fold).
SWG_FN real ch_add(real a, real b) { return a + b; }
SWG_FN real ch_sub(real a, real b) { return a - b; }

// Source of one bin (SOURCE, swancom1.ftn:7293-7512): wind term then whitecapping.
struct WSrc {
  real ra_w, da_w;  // after the wind term
  real ra, da;      // after SWCAP
  real g0, g1, d1;  // GENC0(.,.,1), GENC1(.,.,1), DISSC1(.,.,1)
  bool groww;
  bool grow_event;
};

// ---- ACTION of one bin, source-initialised (imatra/imatda carry SOURCE's values) -----------------------
struct WActionScalars {
  int32_t mdc, msc, nb, idcmin, idcmax, fulcir;
  bool sordup, cadzero, kspher, omit_coslat;
  real rdx0, rdx1, rdy0, rdy1;
  real cl1, cl2, cl3, cl6, cl7;  // COSLAT(1,2,3,6,7) (KSPHER > 0)
  real pnh, pn1, pn2;
};

template <class LayoutPolicy, class Lane, class CadAt>
SWG_FN void wc_action_bin(int32_t bi, int32_t id, int32_t is, const WActionScalars& a, BinView<const real, LayoutPolicy> own,
                          BinView<const real, LayoutPolicy> u2, BinView<const real, LayoutPolicy> u3, BinView<const real, LayoutPolicy> u6,
                          BinView<const real, LayoutPolicy> u7, const real* cg1, const real* cg2, const real* cg3, const real* cg6,
                          const real* cg7, const real* ecos, const real* esin, const real* mask, CadAt cad_at, Lane& lane, real& imatra,
                          real& imatda, real& imatla, real& imatua, real& tr01, real& tr11, real& tr02, real& tr12, uint32_t& out_counts_packed,
                          uint32_t& min_out_tag) {
  // SWAN 41.51 swancom1.ftn:5373-5391 ACTION: IMATLA = IMATUA = 0, TRAC0 = TRAC1 = 0
  imatla = real(0);
  imatua = real(0);
  tr01 = real(0);
  tr11 = real(0);
  tr02 = real(0);
  tr12 = real(0);
  if (!t_in_sector(id + 1, a.idcmin, a.idcmax, a.mdc)) return;
  const real rdx0 = a.rdx0, rdx1 = a.rdx1, rdy0 = a.rdy0, rdy1 = a.rdy1;
  const real cax1 = cg1[is] * ecos[id], cay1 = cg1[is] * esin[id];
  const real cax2 = cg2[is] * ecos[id], cay2 = cg2[is] * esin[id];
  const real cax3 = cg3[is] * ecos[id], cay3 = cg3[is] * esin[id];
  real fxy1, fxy2;
  if (a.sordup) {
    // SWAN 41.51 swancom5.ftn:2446-2535 SORDUP
    const real cax6 = cg6[is] * ecos[id], cay6 = cg6[is] * esin[id];
    const real cax7 = cg7[is] * ecos[id], cay7 = cg7[is] * esin[id];
    const real xmu1 = rdx0 * cax1 + rdy0 * cay1, ymu1 = rdx1 * cax1 + rdy1 * cay1;
    const real a2 = u2(id, is), a3 = u3(id, is), a6 = u6(id, is), a7 = u7(id, is);
    if (ymu1 > xmu1) {
      fxy1 = real(1.5) * xmu1 + real(1.5) * ymu1;
      if (a.kspher) {
        fxy2 = sph_sordup_fxy2(rdx0, rdx1, rdy0, rdy1, a2, a3, a6, a7, cax2, cax3, cax6, cax7, cay2, cay3, cay6, cay7, a.cl1, a.cl2, a.cl3, a.cl6,
                               a.cl7, a.omit_coslat);
      } else {
        const real xmu2 = rdx0 * cax2 + rdy0 * cay2;
        const real ymu3 = rdx1 * cax3 + rdy1 * cay3;
        const real xmu6 = rdx0 * cax6 + rdy0 * cay6;
        const real ymu7 = rdx1 * cax7 + rdy1 * cay7;
        fxy2 = a2 * real(2.0) * xmu2 - a6 * real(0.5) * xmu6 + a3 * real(2.0) * ymu3 - a7 * real(0.5) * ymu7;
      }
    } else {
      fxy1 = real(1.5) * ymu1 + real(1.5) * xmu1;
      if (a.kspher) {
        fxy2 = sph_sordup_fxy2(rdx0, rdx1, rdy0, rdy1, a2, a3, a6, a7, cax2, cax3, cax6, cax7, cay2, cay3, cay6, cay7, a.cl1, a.cl2, a.cl3, a.cl6,
                               a.cl7, a.omit_coslat);
      } else {
        const real xmu2 = rdx0 * cax2 + rdy0 * cay2;
        const real ymu3 = rdx1 * cax3 + rdy1 * cay3;
        const real xmu6 = rdx0 * cax6 + rdy0 * cay6;
        const real ymu7 = rdx1 * cax7 + rdy1 * cay7;
        fxy2 = a3 * real(2.0) * ymu3 - a7 * real(0.5) * ymu7 + a2 * real(2.0) * xmu2 - a6 * real(0.5) * xmu6;
      }
    }
  } else {
    // SWAN 41.51 swancom5.ftn:2140-2167 STRSXY (BSBT, NUMOBS = 0: TCF = 1.), NSTATC = 0
    fxy1 = (rdx0 + rdx1) * cax1 + (rdy0 + rdy1) * cay1;
    const real a2 = u2(id, is), a3 = u3(id, is);
    if (a.kspher) {
      fxy2 = sph_bsbt_fxy2(rdx0, rdx1, rdy0, rdy1, cax2, cay2, a2, cax3, cay3, a3, a.cl1, a.cl2, a.cl3, a.omit_coslat);
    } else {
      fxy2 = rdx0 * cax2 * a2 + rdx1 * cax3 * a3 + rdy0 * cay2 * a2 + rdy1 * cay3 * a3;
    }
  }
  imatra = imatra + fxy2;
  imatda = imatda + fxy1;
  tr01 = tr01 - fxy2;  // swancom5.ftn:2193-2194 / 2531-2532
  tr11 = tr11 + fxy1;
  // SWAN 41.51 swancom5.ftn:3950-4038 STRSD (IREFR /= 0, PROPFL = 0)
  if (mask[id] != real(0)) {
    const real c2 = cad_at(id, is);
    int32_t iidm, iidp;
    real c1, c3, a1 = real(0), a3 = real(0);
    bool bin1, bin3;
    if (a.fulcir || id > 0) {
      iidm = id > 0 ? id : a.mdc;
      c1 = cad_at(iidm - 1, is);
      bin1 = mask[iidm - 1] != real(0);
      if (!bin1) a1 = own(iidm - 1, is);
    } else {
      iidm = 0;
      c1 = c2;
      bin1 = false;
      a1 = real(0);
    }
    if (a.fulcir || id < a.mdc - 1) {
      iidp = id < a.mdc - 1 ? id + 2 : 1;
      c3 = cad_at(iidp - 1, is);
      bin3 = mask[iidp - 1] != real(0);
      if (!bin3) a3 = own(iidp - 1, is);
    } else {
      iidp = 0;
      c3 = c2;
      bin3 = false;
      a3 = real(0);
    }
    real pcd1, pcd2, pcd3;
    if (c1 > real(1.e-8) && c2 > real(1.e-8)) {
      pcd1 = a.pn2 * c1;
      pcd2 = a.pn1 * c2;
    } else if (c1 < real(-1.e-8) && c2 < real(-1.e-8)) {
      pcd1 = a.pn1 * c1;
      pcd2 = a.pn2 * c2;
    } else {
      pcd1 = a.pnh * c1;
      pcd2 = a.pnh * c2;
    }
    real rhs12 = real(0), diag12;
    if (iidm == 0 && c2 < real(0)) {
      out_counts_packed += 1u;  // LEAKC1 = -C2: arm without a fixture (fails the solve closed)
      const uint32_t tag = (static_cast<uint32_t>(kTCntStrsdLowOut) << 24) | static_cast<uint32_t>(bi & 0xFFFFFF);
      if (tag < min_out_tag) min_out_tag = tag;
      diag12 = -pcd1 - pcd2;
    } else {
      diag12 = -pcd2;
      if (bin1) imatla = imatla - pcd1;
      else rhs12 = pcd1 * a1;
    }
    if (c2 > real(1.e-8) && c3 > real(1.e-8)) {
      pcd2 = a.pn2 * c2;
      pcd3 = a.pn1 * c3;
    } else if (c2 < real(-1.e-8) && c3 < real(-1.e-8)) {
      pcd2 = a.pn1 * c2;
      pcd3 = a.pn2 * c3;
    } else {
      pcd2 = a.pnh * c2;
      pcd3 = a.pnh * c3;
    }
    real rhs23 = real(0), diag23;
    if (iidp == 0 && c2 > real(0)) {
      out_counts_packed += (1u << 16);
      const uint32_t tag = (static_cast<uint32_t>(kTCntStrsdUpOut) << 24) | static_cast<uint32_t>(bi & 0xFFFFFF);
      if (tag < min_out_tag) min_out_tag = tag;
      diag23 = pcd2 + pcd3;
    } else {
      diag23 = pcd2;
      if (bin3) imatua = imatua + pcd3;
      else rhs23 = -pcd3 * a3;
    }
    imatda = imatda + diag12 + diag23;
    imatra = imatra + rhs12 + rhs23;
    tr02 = tr02 - rhs12 - rhs23;  // swancom5.ftn:4030-4031
    tr12 = tr12 + diag12 + diag23;
  }
  (void)lane;
}

template <class LayoutPolicy, class FpProfile = ActiveFpProfile, class M = math::DefaultProfile, bool kCapture = false>
struct WindCapPointFn {
  using Layout = LayoutPolicy;
  using Fp = FpProfile;
  using WorkspaceView = WWorkspace<LayoutPolicy>;
  static constexpr bool kSmemResident = false;

  SWG_FN static int32_t serial_rank(const WViews& v, int32_t task_idx) { return v.geom[task_idx].rank; }

  SWG_FN static WWorkspace<LayoutPolicy> make_workspace(const WViews& v, int32_t worker_slot, real* /*smem*/) {
    WWorkspace<LayoutPolicy> ws;
    const int32_t mdc = v.mdc, msc = v.msc, nb = v.nbins;
    real* const w = v.slots + static_cast<int64_t>(worker_slot) * v.slot_stride + v.slot_guard;
    ws.slot_base = w;
    ws.slot_interior = v.slot_stride - 2 * v.slot_guard;
    ws.mdc = mdc;
    ws.msc = msc;
    ws.nbins = nb;
    ws.ra = BinView<real, LayoutPolicy>{w, mdc, msc};
    ws.da = BinView<real, LayoutPolicy>{w + nb, mdc, msc};
    ws.la = BinView<real, LayoutPolicy>{w + 2 * nb, mdc, msc};
    ws.ua = BinView<real, LayoutPolicy>{w + 3 * nb, mdc, msc};
    ws.ca = w + 4 * nb;
    ws.cx = ws.ca + msc;
    ws.cy = ws.cx + msc;
    ws.fs = ws.cy + msc;
    ws.mask = ws.fs + msc;
    ws.wcap = ws.mask + mdc;
    ws.alim1d = ws.wcap + msc;
    ws.cttmp = ws.alim1d + msc;
    ws.scal = ws.cttmp + mdc;
    ws.groww = ws.scal + kWScal;
    ws.gen0 = ws.groww + nb;
    ws.gen1 = ws.gen0 + nb;
    ws.tr01 = ws.gen1 + nb;
    ws.tr11 = ws.tr01 + nb;
    ws.tr02 = ws.tr11 + nb;
    ws.tr12 = ws.tr02 + nb;
    ws.cad = ws.tr12 + nb;
    return ws;
  }

  template <class Lane>
  SWG_FN static void poison(const WViews&, WWorkspace<LayoutPolicy>& ws, Lane& lane, real val) {
    real* const sb = ws.slot_base;
    lane.for_bins(ws.slot_interior, [=](int32_t i) { sb[i] = val; });
    lane.barrier();
  }

  // copy n reals (capture, validation replay only)
  template <class Lane>
  SWG_FN static void cap_copy(Lane& lane, real* dst, const real* src, int32_t n) {
    if (dst == nullptr) return;
    lane.for_bins(n, [=](int32_t i) { dst[i] = src[i]; });
    lane.barrier();
  }
  template <class Lane>
  SWG_FN static void cap_cols(Lane& lane, real* dst, const real* cols, int64_t np, int64_t kown) {
    if (dst == nullptr) return;
    lane.for_bins(kWNumCols, [=](int32_t c) { dst[c] = cols[static_cast<int64_t>(c) * np + kown]; });
    lane.barrier();
  }

  template <class Lane>
  SWG_FN static void run(const WViews& v, CaseHandle c, TaskHandle th, WWorkspace<LayoutPolicy>& ws, Lane& lane) {
    using TBins = BinView<real, LayoutPolicy>;
    using TCBins = BinView<const real, LayoutPolicy>;
    const int32_t slot = c.resident_slot;
    const int32_t itask = th.task_idx;
    const TTaskGeom& g = v.geom[itask];
    const TTaskState& st = v.tstate[itask];
    WCaseState& cs = v.cases[slot];
    const TParams& p = cs.params;
    const WParams& wp = cs.wp;
    const int32_t nb = v.nbins, mdc = v.mdc, msc = v.msc;
    const int64_t np = v.npoint;
    const int64_t kown = ldg_ro(&g.k[0]) - 1;
    real* const base = v.ac2 + static_cast<int64_t>(slot) * np * nb;
    const TBins own{base + kown * nb, mdc, msc};
    const TCBins own_c{own.p, mdc, msc};
    real* const cols = v.cols + static_cast<int64_t>(slot) * kWNumCols * np;
    const bool lead = lane.leader();
    WCapture* const cap = kCapture ? v.cap : nullptr;
    auto col_ptr = [=](int32_t t) -> real* {
      const int32_t dc = wp.tgt[t];
      return dc >= 0 ? cols + static_cast<int64_t>(dc) * np + kown : nullptr;
    };

    // ---- Phase 0 early exits (SWAN 41.51 swancom1.ftn:3289-3409 SWOMPU) ---------------------------------
    if (lead) lane.count_add_u64(cs.counters, kTCntTasks, 1ull);
    const int32_t st_flags = ldg_ro(&st.flags);
    if (st_flags & kTDry) {
      lane.for_bins(nb, [=](int32_t bi) {
        const int32_t is = bi / mdc, id = bi - is * mdc;
        own(id, is) = real(0);
      });
      if (lead) {
        cols[static_cast<int64_t>(kColHS) * np + kown] = real(0);
        lane.count_add_u64(cs.counters, kTCntDryZeroed, 1ull);
      }
      lane.barrier();
      if constexpr (kCapture) {
        cap_copy(lane, cap->exit_ac2, own.p, nb);
        cap_cols(lane, cap->cols_exit, cols, np, kown);
      }
      return;
    }
    if (st_flags & kTNoUpwind) {
      if (lead) lane.count_add_u64(cs.counters, kTCntNoUpwind, 1ull);
      return;
    }
    if (st_flags & kTNoBins) {
      if (lead) lane.count_add_u64(cs.counters, kTCntNoBins, 1ull);
      return;
    }

    const real* const cg1 = v.cgo + kown * msc;
    const real* const kw1 = v.kwave + kown * msc;
    const bool cadzero = (st_flags & kTCadZero) != 0;
    const bool dspher = wp.dspher != 0 && wp.wmutant != kWMutDspherSkipped;
    const real* const ecos = v.ecos;
    const real* const esin = v.esin;

    // ---- Phase 0: prep (SWPSEL mask + SPROSD ca/cx/cy), DSPHER CTTMP ------------------------------------
    {
      const real* const kw2 = v.kwave + static_cast<int64_t>(ldg_ro(&g.k[1]) - 1) * msc;
      const real* const kw3 = v.kwave + static_cast<int64_t>(ldg_ro(&g.k[2]) - 1) * msc;
      const real* const kw4 = v.kwave + static_cast<int64_t>(ldg_ro(&g.k[3]) - 1) * msc;
      const real* const kw5 = v.kwave + static_cast<int64_t>(ldg_ro(&g.k[4]) - 1) * msc;
      transport_prep_active(g, cadzero, mdc, msc, cg1, kw1, kw2, kw3, kw4, kw5, v.spcsig, ecos, esin, ws, lane);
    }
    if (dspher) {
      // SWAN 41.51 swancom5.ftn:1915-1918 DSPHER: TANLAT = TAN(DEGRAD*(YCGRID+YOFFS)); CTTMP = ECOS*TANLAT/REARTH
      const real tanlat = ldg_ro(&v.tanlat[kown]);
      const real rearth = wp.rearth;
      real* const cttmp = ws.cttmp;
      lane.for_bins(mdc, [=](int32_t id) { cttmp[id] = sph_cttmp(ecos[id], tanlat, rearth); });
      lane.barrier();
      if (lead) lane.count_add_u64(cs.counters, kWCntDspher, 1ull);
    }
    const real* const ca = ws.ca;
    const real* const cx = ws.cx;
    const real* const cy = ws.cy;
    const real* const cttmp_c = ws.cttmp;
    const real* const mask = ws.mask;
    auto cad_eval = [=](int32_t id, int32_t is) -> real {
      return sph_cad(cadzero, ca[is], cx[is], cy[is], esin[id], ecos[id], cg1[is], dspher, dspher ? cttmp_c[id] : real(0));
    };
    const int32_t idcmin = ldg_ro(&st.idcmin), idcmax = ldg_ro(&st.idcmax);
    const bool cad_mat = kCapture || (wp.canary & kWCanaryQ3Cad) != 0;
    if (cad_mat) {
      // Q3 canary: every CAD slot := sNaN, then only the directions STRSD reads (sector bins with ANYBIN and
      // their two neighbours, swancom5.ftn:3962-3988) get SPROSD + DSPHER values.
      real* const cad = ws.cad;
      const real snan = w_snan();
      lane.for_bins(nb, [=](int32_t bi) { cad[bi] = snan; });
      lane.barrier();
      if (lead) {
        lane_lead_read(lane);
        const int32_t fulcir = wp.fulcir;
        for (int32_t id = 0; id < mdc; ++id) {
          if (!t_in_sector(id + 1, idcmin, idcmax, mdc) || mask[id] == real(0)) continue;
          int32_t ids[3] = {id, -1, -1};
          if (fulcir || id > 0) ids[1] = id > 0 ? id - 1 : mdc - 1;
          if (fulcir || id < mdc - 1) ids[2] = id < mdc - 1 ? id + 1 : 0;
          for (int32_t j = 0; j < 3; ++j) {
            if (ids[j] < 0) continue;
            for (int32_t is = 0; is < msc; ++is)
              cad[static_cast<int64_t>(LayoutPolicy::off(ids[j], is, mdc, msc))] = cad_eval(ids[j], is);
          }
        }
        lane_lead_write(lane);
      }
      lane.barrier();
      lane_lanes_read_lead(lane);
      if constexpr (kCapture) {
        cap_copy(lane, cap->cad, ws.cad, nb);
        if (cap->cad_in != nullptr) {
          real* const ci = cap->cad_in;
          lane.for_bins(nb, [=](int32_t bi) {
            const int32_t is = bi / mdc, id = bi - is * mdc;
            ci[LayoutPolicy::off(id, is, mdc, msc)] = cadzero ? real(0) : ca[is] * (esin[id] * cx[is] - ecos[id] * cy[is]);
          });
          lane.barrier();
        }
      }
    }

    // ---- WINDP1 (frozen table): UFRIC, FPM; COMPDA(K,JUSTAR) = UFRIC (swancom1.ftn:3410-3421) ------------
    const int32_t iwind = wp.iwind, iwcap = wp.iwcap, wvar = wp.wvar;
    const WPoint* const wpt = v.wpt + kown;
    real ufric = real(1.E-15), fpm = real(1.E-15);
    if (iwind >= 1) {
      ufric = ldg_ro(&wpt->ufric[wvar]);
      fpm = ldg_ro(&wpt->fpm[wvar]);
      if (iwind != 4 && lead) {
        real* const pu = col_ptr(kWTgtUSTAR);
        if (pu) *pu = ufric;
      }
    }

    // ---- Phase 1: pred (SPREDT) --------------------------------------------------------------------------
    if (ldg_ro(&cs.predictor)) {
      const TCBins u2{base + static_cast<int64_t>(ldg_ro(&g.k[1]) - 1) * nb, mdc, msc};
      const TCBins u3{base + static_cast<int64_t>(ldg_ro(&g.k[2]) - 1) * nb, mdc, msc};
      uint32_t pred_cnt[1] = {0u};
      uint64_t pred_diag = kNoDiagPacked;
      transport_pred_run(g, st, mdc, nb, own, u2, u3, cg1, ecos, esin, ws, lane, pred_cnt[0], pred_diag);
      static constexpr int32_t kPredIds[1] = {kTCntPredClamp};
      lane.flush_counts_and_diag(cs.counters, kPredIds, pred_cnt, &cs.first_diag_packed, pred_diag, kNoDiagPacked);
      if constexpr (kCapture) {
        lane.barrier();
        cap_copy(lane, cap->pred_ac2, own.p, nb);
      }
    }

    // ---- Phase 2: SINTGRL + JHS, M_WCAP moments ---------------------------------------------------------
    real* const scal = ws.scal;
    {
      const real* const sp1 = v.sigpow;
      const real* const sp2 = v.sigpow + msc;
      const real* const sp3 = v.sigpow + 2 * msc;
      const real* const sp5 = v.sigpow + 4 * msc;
      const real* const sh2 = v.sinh2 + kown * msc;
      uint64_t intgrl_diag = kNoDiagPacked;
      const IntgrlOut io = transport_intgrl_run(mdc, msc, np, kown, ldg_ro(&g.rank), p, own_c, sp1, sp2, sp3, sh2, cols, ws, lane, intgrl_diag);
      if (lead) {
        if (io.underflow) {
          lane.count_add_u64(cs.counters, kTCntIntgrlUnderflow, 1ull);
          if (intgrl_diag != kNoDiagPacked) lane.min_u64(&cs.first_diag_packed, intgrl_diag);
        }
        scal[kWsEtot] = io.etot;
        WMoments m;
        if (io.etot > real(0.)) {
          m = wcap_moments<M>(ws.fs, sp1, sp2, sp3, sp5, kw1, msc, p.frintf_x_ddir, p.frintf, io.etot, ldg_ro(&wpt->dep2), wp.grav, wp.pwtail5,
                              wp.pwtail7, wp.pwtail8);
        } else {
          // swancom1.ftn:5789-5792 reset moments only; the others keep the module's left-over value in SWAN (Q2)
          m.km_wam = real(10.);
          m.km01 = real(10.);
          m.sigm01 = real(10.);
          m.sigm_10 = real(10.);
          const real q2 = (wp.canary & kWCanaryQ2Moments) ? w_snan() : real(0);
          m.actot = q2;
          m.edrktot = q2;
          m.ektot = q2;
          m.etot1 = q2;
          m.etot2 = q2;
          m.etot4 = q2;
          m.sigm_wam = q2;
          m.def = (1u << 6) | (1u << 7) | (1u << 9) | (1u << 10);
          lane.count_add_u64(cs.counters, kWCntQ2Zero, 1ull);
        }
        scal[kWsActot] = m.actot;
        scal[kWsEdrktot] = m.edrktot;
        scal[kWsEktot] = m.ektot;
        scal[kWsEtot1] = m.etot1;
        scal[kWsEtot2] = m.etot2;
        scal[kWsEtot4] = m.etot4;
        scal[kWsKmWam] = m.km_wam;
        scal[kWsKm01] = m.km01;
        scal[kWsSigmWam] = m.sigm_wam;
        scal[kWsSigm10] = m.sigm_10;
        scal[kWsSigm01] = m.sigm01;
        scal[kWsMwDef] = static_cast<real>(m.def);
        lane_lead_write(lane);
      }
      lane.barrier();
      lane_lanes_read_lead(lane);
      if constexpr (kCapture) cap_cols(lane, cap->cols_intgrl, cols, np, kown);
    }
    WMoments mw;
    mw.actot = scal[kWsActot];
    mw.edrktot = scal[kWsEdrktot];
    mw.ektot = scal[kWsEktot];
    mw.etot1 = scal[kWsEtot1];
    mw.etot2 = scal[kWsEtot2];
    mw.etot4 = scal[kWsEtot4];
    mw.km_wam = scal[kWsKmWam];
    mw.km01 = scal[kWsKm01];
    mw.sigm_wam = scal[kWsSigmWam];
    mw.sigm_10 = scal[kWsSigm10];
    mw.sigm01 = scal[kWsSigm01];
    mw.def = static_cast<uint32_t>(scal[kWsMwDef]);
    const real etot = scal[kWsEtot];

    // ---- Phase 3a: SOURCE preparation (WNDPAR ALPM/ALIM1D, SWCAP WCAP(IS)) -----------------------------
    const int32_t idwmin = ldg_ro(&wpt->idwmin), idwmax = ldg_ro(&wpt->idwmax);
    const real ctw = ldg_ro(&wpt->ctw), stw = ldg_ro(&wpt->stw);
    const real wind10 = ldg_ro(&wpt->wind10[wvar]);
    const real sigpkd = ldg_ro(&wpt->sigpkd);
    const real* const dirdis = v.dirdis + kown * mdc;
    if (iwind == 2) {
      if (lead) {
        lane_lead_read(lane);
        // WNDPAR: FPM = SIGPKD; WINDP2 with FPM (swancom3.ftn:410, 419-421)
        const real etotw = windp2_etotw(own_c, v.spcsig, msc, mdc, idwmin, idwmax, sigpkd, wp.frinth, wp.frintf, wp.ddir, wp.pwtail6);
        int32_t arms = 0;
        scal[kWsAlpm] = wndpar_alpm<M>(etotw, wind10, wp.grav, wp.pwind5, wp.pwind6abs, wp.pwind10, ldg_ro(&wpt->alpmd), &arms);
        if (arms & 1) lane.count_add_u64(cs.counters, kWCntEdmlCap, 1ull);
        if (arms & 2) lane.count_add_u64(cs.counters, kWCntEdmlFloor, 1ull);
        lane.count_add_u64(cs.counters, kWCntWndpar, 1ull);
        lane_lead_write(lane);
      }
      lane.barrier();
      lane_lanes_read_lead(lane);
      const real alpm = scal[kWsAlpm];
      real* const alim1d = ws.alim1d;
      const real* const spcsig = v.spcsig;
      lane.for_bins(msc, [=](int32_t is) { alim1d[is] = wndpar_alim1d<M>(alpm, kw1[is], cg1[is], spcsig[is], sigpkd); });
      lane.barrier();
      // WNDPAR's FPM = SIGPKD (swancom3.ftn:372) is a local of WNDPAR: SOURCE keeps WINDP1's FPM
    }
    if (lead && iwind >= 1) lane.count_add_u64(cs.counters, kWCntWindTasks, 1ull);
    bool wcap_on = false;
    if (iwcap == 7) {
      wcap_on = swcap7_active(etot, mw, wp.wmutant == kWMutWcapGuardDropped);
      if (lead) lane.count_add_u64(cs.counters, wcap_on ? kWCntWcapActive : kWCntWcapSkipped, 1ull);
      if (wcap_on) {
        real* const wcap = ws.wcap;
        const real* const spcsig = v.spcsig;
        const bool frozen = wp.frozen_p != 0;
        const real* const fz_h = v.fz_halfp + kown * msc;
        const real* const fz_p = v.fz_f2pow + kown * msc;
        const real* const fz_f = v.fz_fac2 + kown * msc;
        const real uf = ufric;
        lane.for_bins(msc, [=](int32_t is) {
          wcap[is] = swcap7_wcap<M>(own_c, is, mdc, spcsig[is], kw1[is], cg1[is], uf, etot, mw, wp.pi2, wp.ddir, wp.grav, wp.pwcap1, wp.brkd,
                                    frozen, frozen ? fz_h[is] : real(0), frozen ? fz_p[is] : real(0), frozen ? fz_f[is] : real(0));
        });
        lane.barrier();
      }
    }
    if constexpr (kCapture) {
      if (lead) {
        cap->ufric_src = ufric;
        cap->fpm_src = fpm;
        cap->have_src_wcap = iwcap == 7 ? 1 : 0;
        cap->wcap_active = wcap_on ? 1 : 0;
        for (int i = 0; i < 11; ++i) cap->mwdef[i] = static_cast<int32_t>((mw.def >> i) & 1u);
        cap->mw[0] = mw.actot;
        cap->mw[1] = mw.edrktot;
        cap->mw[2] = mw.ektot;
        cap->mw[3] = mw.etot1;
        cap->mw[4] = mw.etot2;
        cap->mw[5] = mw.etot4;
        cap->mw[6] = mw.km_wam;
        cap->mw[7] = mw.km01;
        cap->mw[8] = mw.sigm_wam;
        cap->mw[9] = mw.sigm_10;
        cap->mw[10] = mw.sigm01;
        cap->have_mw = 1;
      }
      lane.barrier();
    }

    // ---- Phase 3b: SOURCE per bin + ACTION + SOLPRE ------------------------------------------------------
    const int64_t k2m = static_cast<int64_t>(ldg_ro(&g.k[1]) - 1);
    const int64_t k3m = static_cast<int64_t>(ldg_ro(&g.k[2]) - 1);
    const int64_t k6m = static_cast<int64_t>(ldg_ro(&g.k[5]) - 1);
    const int64_t k7m = static_cast<int64_t>(ldg_ro(&g.k[6]) - 1);
    const TCBins u2{base + k2m * nb, mdc, msc};
    const TCBins u3{base + k3m * nb, mdc, msc};
    const TCBins u6{base + k6m * nb, mdc, msc};
    const TCBins u7{base + k7m * nb, mdc, msc};
    const real* const cg2 = v.cgo + k2m * msc;
    const real* const cg3 = v.cgo + k3m * msc;
    const real* const cg6 = v.cgo + k6m * msc;
    const real* const cg7 = v.cgo + k7m * msc;
    const bool sordup = (st_flags & kTSordup) != 0;
    WActionScalars act;
    act.mdc = mdc;
    act.msc = msc;
    act.nb = nb;
    act.idcmin = idcmin;
    act.idcmax = idcmax;
    act.fulcir = ldg_ro(&p.fulcir);
    act.sordup = sordup;
    act.cadzero = cadzero;
    act.kspher = wp.kspher != 0;
    act.omit_coslat = wp.wmutant == kWMutCoslatOmitted;
    act.rdx0 = ldg_ro(&g.rdx[0]);
    act.rdx1 = ldg_ro(&g.rdx[1]);
    act.rdy0 = ldg_ro(&g.rdy[0]);
    act.rdy1 = ldg_ro(&g.rdy[1]);
    act.cl1 = act.cl2 = act.cl3 = act.cl6 = act.cl7 = real(1);
    if (act.kspher) {
      act.cl1 = ldg_ro(&v.coslat[kown]);
      act.cl2 = ldg_ro(&v.coslat[k2m]);
      act.cl3 = ldg_ro(&v.coslat[k3m]);
      if (sordup) {
        act.cl6 = ldg_ro(&v.coslat[k6m]);
        act.cl7 = ldg_ro(&v.coslat[k7m]);
      }
    }
    act.pnh = ldg_ro(&p.pnh);
    act.pn1 = ldg_ro(&p.pn1);
    act.pn2 = ldg_ro(&p.pn2);

    // twopi / FACTA of WNDPAR (swancom3.ftn:405, 451)
    const real twopi = real(2.) * wp.pi;
    const real facta = wp.pwind1 * wp.pi * (wp.pwind9 * wp.pwind9) * (wp.pwind11 * wp.pwind11) / (wp.grav * wp.grav);
    const real* const alim1d_c = ws.alim1d;
    const real* const wcap_c = ws.wcap;
    const real* const spcsig = v.spcsig;
    const real* const kwv = kw1;
    const bool dirdis_pow = wp.dirdis_pow != 0;
    const real two_over_pi = real(2.) / wp.pi;
    auto source_bin = [=](int32_t id, int32_t is) -> WSrc {
      WSrc s;
      s.ra = real(0);  // swancom1.ftn:7294-7295 IMATRA = 0., IMATDA = 0.
      s.da = real(0);
      s.g0 = real(0);
      s.g1 = real(0);
      s.d1 = real(0);
      s.groww = false;
      s.grow_event = false;
      const bool insec = t_in_sector(id + 1, idcmin, idcmax, mdc);
      const real ac2cen = own_c(id, is);
      const real cosdif = ecos[id] * ctw + esin[id] * stw;  // SPCDIR(ID,2)*CTW + SPCDIR(ID,3)*STW
      if (iwind == 2) {
        // WNDPAR ALIMW/GROWW (swancom3.ftn:442-460): IDWMIN..IDWMAX only, else .FALSE./0.
        real alimw = real(0);
        if (w_in_range(id, idwmin, idwmax, mdc)) {
          const real dd = dirdis_pow ? dirdis[id] : two_over_pi * (cosdif * cosdif);
          alimw = alim1d_c[is] * dd;
          s.groww = ac2cen <= alimw;
        }
        if (insec) {
          const WndparBin r = wndpar_bin(s.groww, ac2cen, alimw, cosdif, spcsig[is], sigpkd, wind10, kwv[is], facta, twopi, wp.pwind2, wp.pwind3,
                                         wp.pwind4, wp.pwind9, wp.grav);
          s.ra = s.ra + r.exp_;
          s.da = s.da + r.imp_;
          s.g0 = s.g0 + r.exp_;
          s.g1 = s.g1 - r.imp_;
          s.grow_event = s.groww;
        }
      } else if (iwind == 5) {
        if (insec && w_in_range(id, idwmin, idwmax, mdc)) {
          const real temp3 = swind5_temp3(ufric, kwv[is], spcsig[is], iwcap);
          const real swineb = swind5_swineb(temp3, cosdif, spcsig[is], iwcap);
          s.ra = s.ra + swineb * ac2cen;
          s.g0 = s.g0 + swineb * ac2cen;
        }
      }
      s.ra_w = s.ra;
      s.da_w = s.da;
      if (wcap_on && insec) {
        s.da = s.da + wcap_c[is];  // swancom2.ftn:2615-2616
        s.d1 = s.d1 + wcap_c[is];
      }
      return s;
    };
    const real* const cad_c = ws.cad;
    auto cad_at = [=](int32_t id, int32_t is) -> real {
      return cad_mat ? cad_c[LayoutPolicy::off(id, is, mdc, msc)] : cad_eval(id, is);
    };
    real* const w = ws.slot_base;
    real* const groww_w = ws.groww;
    real* const gen0_w = ws.gen0;
    real* const gen1_w = ws.gen1;
    real* const tr01_w = ws.tr01;
    real* const tr11_w = ws.tr11;
    real* const tr02_w = ws.tr02;
    real* const tr12_w = ws.tr12;
    uint32_t out_counts_packed = 0u, min_out_tag = 0xFFFFFFFFu;
    uint32_t src_cnt[2] = {0u, 0u};  // groww bins, non-finite source
    lane.for_bins(nb, [&](int32_t bi) {
      const int32_t is = bi / mdc, id = bi - is * mdc;
      const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
      const WSrc s = source_bin(id, is);
      src_cnt[0] += s.grow_event ? 1u : 0u;
      const uint32_t ur = math::detail::f32_to_u32(s.ra), ud = math::detail::f32_to_u32(s.da);
      src_cnt[1] += ((ur & 0x7f800000u) == 0x7f800000u || (ud & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;
      groww_w[bo] = s.groww ? real(1) : real(0);
      gen0_w[bo] = s.g0;
      gen1_w[bo] = s.g1;
      if constexpr (kCapture) {
        cap->wind_ra[bo] = s.ra_w;
        cap->wind_da[bo] = s.da_w;
        cap->wcap_ra[bo] = s.ra;
        cap->wcap_da[bo] = s.da;
        cap->src_ra[bo] = s.ra;
        cap->src_da[bo] = s.da;
        cap->gen0[bo] = s.g0;
        cap->gen1[bo] = s.g1;
        cap->dis1[bo] = s.d1;
        cap->groww[bo] = s.groww ? real(1) : real(0);
        cap->alimw[bo] = real(0);
        if (iwind == 2 && w_in_range(id, idwmin, idwmax, mdc)) {
          const real cosdif = ecos[id] * ctw + esin[id] * stw;
          cap->alimw[bo] = alim1d_c[is] * (dirdis_pow ? dirdis[id] : two_over_pi * (cosdif * cosdif));
        }
      }
      real imatra = s.ra, imatda = s.da, imatla, imatua, t01, t11, t02, t12;
      wc_action_bin<LayoutPolicy>(bi, id, is, act, own_c, u2, u3, u6, u7, cg1, cg2, cg3, cg6, cg7, ecos, esin, mask, cad_at, lane, imatra, imatda,
                                  imatla, imatua, t01, t11, t02, t12, out_counts_packed, min_out_tag);
      if constexpr (kCapture) {
        cap->act_ra[bo] = imatra;
        cap->act_da[bo] = imatda;
        cap->act_la[bo] = imatla;
        cap->act_ua[bo] = imatua;
      }
      transport_solpre_bin(id, is, act.fulcir, own_c, mask, lane, imatra, imatda, imatla, imatua);
      w[bo] = imatra;
      w[nb + bo] = imatda;
      w[2 * nb + bo] = imatla;
      w[3 * nb + bo] = imatua;
      tr01_w[bo] = t01;
      tr11_w[bo] = t11;
      tr02_w[bo] = t02;
      tr12_w[bo] = t12;
    });
    lane.barrier();
    {
      static constexpr int32_t kSrcIds[2] = {kWCntGrowBins, kWCntNonfiniteSource};
      lane.flush_counts_and_diag(cs.counters, kSrcIds, src_cnt, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
    }
    if (!act.fulcir) {
      const uint32_t out_cnt[2] = {out_counts_packed & 0xFFFFu, out_counts_packed >> 16};
      const int32_t srank = ldg_ro(&g.rank);
      const uint64_t out_diag = (min_out_tag != 0xFFFFFFFFu) ? ((static_cast<uint64_t>(static_cast<uint32_t>(srank >= 0 ? srank : 0)) << 32) |
                                                               (static_cast<uint64_t>(kPhaseAction) << 28) | static_cast<uint64_t>(min_out_tag))
                                                            : kNoDiagPacked;
      static constexpr int32_t kOutIds[2] = {kTCntStrsdLowOut, kTCntStrsdUpOut};
      lane.flush_counts_and_diag(cs.counters, kOutIds, out_cnt, &cs.first_diag_packed, out_diag, kNoDiagPacked);
    }
    if (lead) lane.count_add_u64(cs.counters, kTCntSolved, 1ull);
    if constexpr (kCapture) {
      cap_copy(lane, cap->tr01, ws.tr01, nb);
      cap_copy(lane, cap->tr11, ws.tr11, nb);
      cap_copy(lane, cap->tr02, ws.tr02, nb);
      cap_copy(lane, cap->tr12, ws.tr12, nb);
      cap_copy(lane, cap->spre_ra, w, nb);
      cap_copy(lane, cap->spre_da, w + nb, nb);
      cap_copy(lane, cap->spre_la, w + 2 * nb, nb);
      cap_copy(lane, cap->spre_ua, w + 3 * nb, nb);
    }

    // ---- Phase 4: SOLMAT + RESCALE -----------------------------------------------------------------------
    {
      const int32_t srank = ldg_ro(&g.rank);
      const TBins ra{w, mdc, msc}, da{w + nb, mdc, msc}, la{w + 2 * nb, mdc, msc}, ua{w + 3 * nb, mdc, msc};
      uint32_t p4_cnt[3] = {0u, 0u, 0u};
      uint64_t p4_diag = kNoDiagPacked;
      if constexpr (kCapture) {
        lane.for_bins(msc, [&](int32_t is) { transport_solmat_freq(is, mdc, idcmin, idcmax, srank, own, ra, da, la, ua, p4_cnt[0], p4_diag); });
        lane.barrier();
        cap_copy(lane, cap->solve_ac2, own.p, nb);
        lane.for_bins(msc, [&](int32_t is) { transport_rescale_freq(is, mdc, idcmin, idcmax, srank, own, lane, p4_cnt[1], p4_cnt[2], p4_diag); });
        lane.barrier();
        cap_copy(lane, cap->resc_ac2, own.p, nb);
      } else {
        lane.for_bins(msc, [&](int32_t is) {
          transport_solmat_freq(is, mdc, idcmin, idcmax, srank, own, ra, da, la, ua, p4_cnt[0], p4_diag);
          transport_rescale_freq(is, mdc, idcmin, idcmax, srank, own, lane, p4_cnt[1], p4_cnt[2], p4_diag);
        });
      }
      static constexpr int32_t kP4Ids[3] = {kTCntPivotGuard, kTCntNegBins, kTCntRescaledRows};
      lane.flush_counts_and_diag(cs.counters, kP4Ids, p4_cnt, &cs.first_diag_packed, p4_diag, kNoDiagPacked);
    }

    // ---- Phase 5: ADDDIS (LADDS), fold in the oracle's order ------------------------------------------------
    // The oracle's loop (swancom5.ftn:4885-5148) is one serial chain over (ISC, IDC) with ~17 dependent
    // accumulations per bin, 13 of them adding terms that are structurally +0 on every reachable arm of this
    // slice (DISC0, DISC1 of II>1, REDC*, TRAC*3, LEAKC1). Pass 1 (parallel) proves bit for bit that each of them
    // IS +0 for this task (finite ACT1..ACT5); pass 2 (parallel) evaluates the four live contributions per bin with
    // the oracle's expressions, in place (bin bo reads/writes only its own entries); the leader then runs the chain
    // with the identities x - (+0) == x (every x) and x + (+0) == x (every x but -0, applied once: idempotent),
    // i.e. the same IEEE results in the same order. Any doubt -> the full serial reference fold (counted).
    if (wp.ladds) {
      lane.barrier();  // every frequency row of the solved spectrum is complete
      const real ddir_a = wp.ddir, frintf_a = wp.frintf;
      const real* const spcsig_a = v.spcsig;
      const bool fulcir_a = wp.fulcir != 0;
      real* const leakp = lead ? col_ptr(kWTgtLEAK) : nullptr;
      uint32_t zbad = 0u;
      lane.for_bins(nb, [&](int32_t bi) {
        const int32_t isc = bi / mdc, idc = bi - isc * mdc;
        if (mask[idc] == real(0)) return;
        const real dsdd = ad_mul(ad_mul(ddir_a, frintf_a), spcsig_a[isc]);
        const real sdsdd = ad_mul(dsdd, spcsig_a[isc]);
        const int32_t idm = (idc - 1 + mdc) % mdc, idp = (idc + 1) % mdc;
        const real act1 = own_c(idc, isc);
        const real s2 = isc == 0 ? real(0.) : spcsig_a[isc - 1];
        const real act2 = isc == 0 ? real(0.) : own_c(idc, isc - 1);
        const real s3 = isc == msc - 1 ? real(0.) : spcsig_a[isc + 1];
        const real act3 = isc == msc - 1 ? real(0.) : own_c(idc, isc + 1);
        const real act4 = (!fulcir_a && idc == 0) ? real(0.) : own_c(idm, isc);
        const real act5 = (!fulcir_a && idc == mdc - 1) ? real(0.) : own_c(idp, isc);
        const real zdr = ad_mul(sdsdd, ad_add(real(0), ad_mul(real(0), act1)));  // DISC0 + DISC1*ACT1 (II>1), REDC0 + REDC1*ACT1
        const real ztr = ad_mul(dsdd, ad_add(ad_add(ad_add(real(0), ad_mul(ad_mul(real(0), spcsig_a[isc]), act1)), ad_mul(ad_mul(real(0), s2), act2)),
                                             ad_mul(ad_mul(real(0), s3), act3)));
        // finite: x - x == +0 exactly for finite x, NaN otherwise
        const bool finite = math::detail::f32_to_u32(act1 - act1) == 0u && math::detail::f32_to_u32(act4 - act4) == 0u &&
                            math::detail::f32_to_u32(act5 - act5) == 0u;
        if (!finite || math::detail::f32_to_u32(zdr) != 0u || math::detail::f32_to_u32(ztr) != 0u) zbad = 1u;
      });
      if (lead) {
        // LEAK + (+-0) leaves every value but -0 / NaN unchanged (LEAKC1 = 0, ACT1 finite); -0 / NaN / Inf -> reference
        const uint32_t lb = leakp ? math::detail::f32_to_u32(*leakp) : 0u;
        scal[kWsAdddisSerial] = (lb == 0x80000000u || (lb & 0x7F800000u) == 0x7F800000u) ? real(1) : real(0);
        lane_lead_write(lane);
      }
      lane.barrier();
      lane_lanes_read_lead(lane);
      const bool serial = lane.any(zbad != 0u) || scal[kWsAdddisSerial] != real(0) || wp.wmutant == kWPathAdddisSerial;
      if (!serial) {
        real* const gen0_a = ws.gen0;
        real* const gen1_a = ws.gen1;
        real* const tr01_a = ws.tr01;
        real* const tr02_a = ws.tr02;
        const real* const tr11_a = ws.tr11;
        const real* const tr12_a = ws.tr12;
        const real* const wcap_a = ws.wcap;
        lane.for_bins(nb, [&](int32_t bi) {
          const int32_t isc = bi / mdc, idc = bi - isc * mdc;
          if (mask[idc] == real(0)) return;
          const real dsdd = ad_mul(ad_mul(ddir_a, frintf_a), spcsig_a[isc]);
          const real sdsdd = ad_mul(dsdd, spcsig_a[isc]);
          const int32_t idm = (idc - 1 + mdc) % mdc, idp = (idc + 1) % mdc;
          const real act1 = own_c(idc, isc);
          const real act4 = (!fulcir_a && idc == 0) ? real(0.) : own_c(idm, isc);
          const real act5 = (!fulcir_a && idc == mdc - 1) ? real(0.) : own_c(idp, isc);
          const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(idc, isc, mdc, msc));
          const bool insec = t_in_sector(idc + 1, idcmin, idcmax, mdc);
          const real disc1 = (wcap_on && insec) ? ad_add(real(0), wcap_a[isc]) : real(0);
          const real c_dis0 = ad_mul(sdsdd, ad_add(real(0), ad_mul(disc1, act1)));
          const real c_gen = ad_mul(sdsdd, ad_add(gen0_a[bo], ad_mul(gen1_a[bo], act1)));
          const real c_tr0 = ad_mul(sdsdd, ad_add(tr01_a[bo], ad_mul(tr11_a[bo], act1)));
          const real imatla = w[2 * nb + bo], imatua = w[3 * nb + bo];
          const real c_tr1 =
              ad_mul(sdsdd, ad_add(ad_add(ad_add(tr02_a[bo], ad_mul(tr12_a[bo], act1)), ad_mul(imatla, act4)), ad_mul(imatua, act5)));
          gen0_a[bo] = c_gen;
          gen1_a[bo] = c_dis0;
          tr01_a[bo] = c_tr0;
          tr02_a[bo] = c_tr1;
        });
        lane.barrier();
      }
      if (lead) {
        lane_lead_read(lane);
        if (serial) {
          windcap_adddis(own_c, v.spcsig, mdc, msc, wp, mask, w, ws, wcap_on, idcmin, idcmax, col_ptr);
          lane.count_add_u64(cs.counters, kWCntAdddisSerial, 1ull);
        } else {
          windcap_adddis_chain(mdc, msc, mask, ws, col_ptr);
        }
        lane.count_add_u64(cs.counters, kWCntAdddis, 1ull);
        lane_lead_write(lane);
      }
      lane.barrier();
      lane_lanes_read_lead(lane);
    }
    if constexpr (kCapture) {
      lane.barrier();
      cap_cols(lane, cap->cols_adddis, cols, np, kown);
    }

    // ---- Phase 6: WINDP3 (IWIND 1/2, swancom3.ftn:1520-1532) ---------------------------------------------
    if (iwind == 1 || iwind == 2) {
      lane.barrier();
      uint32_t w3_cnt[1] = {0u};
      const real* const groww_c = ws.groww;
      lane.for_bins(nb, [&](int32_t bi) {
        const int32_t is = bi / mdc, id = bi - is * mdc;
        if (!t_in_sector(id + 1, idcmin, idcmax, mdc)) return;
        const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
        real alimw = real(0);
        if (w_in_range(id, idwmin, idwmax, mdc)) {
          const real cosdif = ecos[id] * ctw + esin[id] * stw;
          alimw = alim1d_c[is] * (dirdis_pow ? dirdis[id] : two_over_pi * (cosdif * cosdif));
        }
        const bool gw = groww_c[bo] != real(0);
        const real ac2cen = own(id, is);
        if (gw && ac2cen > alimw) {
          own(id, is) = alimw;
          ++w3_cnt[0];
        }
        if (!gw && ac2cen < alimw) {
          own(id, is) = alimw;
          ++w3_cnt[0];
        }
      });
      static constexpr int32_t kW3Ids[1] = {kWCntWindp3Clamp};
      lane.flush_counts_and_diag(cs.counters, kW3Ids, w3_cnt, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
    }
    if constexpr (kCapture) {
      lane.barrier();
      cap_copy(lane, cap->exit_ac2, own.p, nb);
      cap_cols(lane, cap->cols_exit, cols, np, kown);
    }
  }

  // ADDDIS chain on the precomputed live contributions (gen0 = AGEN term, gen1 = ADIS(1) term, tr01 / tr02 =
  // ATRA(1) / ATRA(2) terms); the structural +0 terms are proven +0 by the caller. Same operations, same order as
  // windcap_adddis below (the reference): ADIS(II>1), AREDS(*), ATRA(3) stay +0; LEAK unchanged (not -0 / NaN).
  template <class ColPtr>
  SWG_FN static void windcap_adddis_chain(int32_t mdc, int32_t msc, const real* mask, const WWorkspace<LayoutPolicy>& ws, ColPtr col_ptr) {
    real adis0 = real(0.), agen0 = real(0.), atr0 = real(0.), atr1 = real(0.), arad = real(0.);
    for (int32_t isc = 0; isc < msc; ++isc) {
      for (int32_t idc = 0; idc < mdc; ++idc) {
        if (mask[idc] == real(0)) continue;  // ANYBIN(IDC,ISC)
        const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(idc, isc, mdc, msc));
        const real c_dis0 = ws.gen1[bo], c_gen = ws.gen0[bo], c_tr0 = ws.tr01[bo], c_tr1 = ws.tr02[bo];
        adis0 = ch_add(adis0, c_dis0);
        arad = ch_sub(arad, c_dis0);  // II = 2..8: ARADSTR - (+0) == ARADSTR
        agen0 = ch_add(agen0, c_gen);
        arad = ch_add(arad, c_gen);
        arad = ch_add(arad, real(0));  // AREDS (4 x +0): idempotent, maps only -0 to +0
        atr0 = ch_add(atr0, ad_abs(c_tr0));
        arad = ch_sub(arad, c_tr0);
        atr1 = ch_add(atr1, ad_abs(c_tr1));
        arad = ch_sub(arad, c_tr1);  // ATRA(3): ARADSTR - (+0) == ARADSTR
        arad = ad_abs(arad);         // ARADSTR = ABS(ARADSTR)
      }
    }
    real adis[kWMDISP], agen[kWMGENR], ared[kWMREDS], atr[kWMTRNP];
    for (int32_t i = 0; i < kWMDISP; ++i) adis[i] = real(0.);
    for (int32_t i = 0; i < kWMREDS; ++i) ared[i] = real(0.);
    adis[0] = adis0;
    agen[0] = agen0;
    atr[0] = atr0;
    atr[1] = atr1;
    atr[2] = real(0.);
    windcap_adddis_store(adis, agen, ared, atr, arad, col_ptr);
  }

  template <class ColPtr>
  SWG_FN static void windcap_adddis_store(const real (&adis)[kWMDISP], const real (&agen)[kWMGENR], const real (&ared)[kWMREDS],
                                          const real (&atr)[kWMTRNP], real arad, ColPtr col_ptr) {
    auto add = [&](int32_t t, real val) {
      real* const pc = col_ptr(t);
      if (pc) *pc = ch_add(*pc, val);
    };
    auto sum = [](const real* a, int32_t n) {
      real s = real(0);
      for (int32_t i = 0; i < n; ++i) s = ch_add(s, a[i]);
      return s;
    };
    for (int32_t i = 0; i < kWMDISP; ++i) add(kWTgtDSXW + i, adis[i]);  // DSXWCP .. DSXICE
    add(kWTgtDISS, sum(adis, kWMDISP));
    add(kWTgtGSXW, agen[0]);
    add(kWTgtGENR, sum(agen, kWMGENR));
    for (int32_t i = 0; i < kWMREDS; ++i) add(kWTgtRSXQ + i, ared[i]);
    add(kWTgtREDS, sum(ared, kWMREDS));
    for (int32_t i = 0; i < kWMTRNP; ++i) add(kWTgtTSXG + i, atr[i]);
    add(kWTgtTRAN, sum(atr, kWMTRNP));
    add(kWTgtRADS, arad);
  }

  // ADDDIS (swancom5.ftn:4885-5148), FULCIR or not; LEAKC1 = 0 on every reachable arm (outflow arms fail closed).
  template <class ColPtr>
  SWG_FN static void windcap_adddis(BinView<const real, LayoutPolicy> own, const real* spcsig, int32_t mdc, int32_t msc, const WParams& wp,
                                    const real* mask, const real* w, const WWorkspace<LayoutPolicy>& ws, bool wcap_on, int32_t idcmin,
                                    int32_t idcmax, ColPtr col_ptr) {
    const int32_t nb = mdc * msc;
    real adis[kWMDISP], agen[kWMGENR], ared[kWMREDS], atr[kWMTRNP];
    for (int32_t i = 0; i < kWMDISP; ++i) adis[i] = real(0.);
    for (int32_t i = 0; i < kWMGENR; ++i) agen[i] = real(0.);
    for (int32_t i = 0; i < kWMREDS; ++i) ared[i] = real(0.);
    for (int32_t i = 0; i < kWMTRNP; ++i) atr[i] = real(0.);
    real arad = real(0.);
    real* const pleak = col_ptr(kWTgtLEAK);
    real leak = pleak ? *pleak : real(0);
    const real ddir = wp.ddir, frintf = wp.frintf;
    for (int32_t isc = 0; isc < msc; ++isc) {
      const real dsdd = ad_mul(ad_mul(ddir, frintf), spcsig[isc]);
      const real sdsdd = ad_mul(dsdd, spcsig[isc]);
      for (int32_t idc = 0; idc < mdc; ++idc) {
        if (mask[idc] == real(0)) continue;  // ANYBIN(IDC,ISC)
        const int32_t idm = (idc - 1 + mdc) % mdc, idp = (idc + 1) % mdc;
        const real s1 = spcsig[isc];
        const real act1 = own(idc, isc);
        const real s2 = isc == 0 ? real(0.) : spcsig[isc - 1];
        const real act2 = isc == 0 ? real(0.) : own(idc, isc - 1);
        const real s3 = isc == msc - 1 ? real(0.) : spcsig[isc + 1];
        const real act3 = isc == msc - 1 ? real(0.) : own(idc, isc + 1);
        const real act4 = (!wp.fulcir && idc == 0) ? real(0.) : own(idm, isc);
        const real act5 = (!wp.fulcir && idc == mdc - 1) ? real(0.) : own(idp, isc);
        const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(idc, isc, mdc, msc));
        const real leakc1 = real(0);
        leak = ad_add(leak, ad_mul(ad_mul(sdsdd, leakc1), act1));
        const bool insec = t_in_sector(idc + 1, idcmin, idcmax, mdc);
        for (int32_t ii = 0; ii < kWMDISP; ++ii) {
          const real disc0 = real(0);
          const real disc1 = (ii == 0 && wcap_on && insec) ? ad_add(real(0), ws.wcap[isc]) : real(0);
          const real acontr = ad_mul(sdsdd, ad_add(disc0, ad_mul(disc1, act1)));
          adis[ii] = ad_add(adis[ii], acontr);
          arad = ad_sub(arad, acontr);
        }
        for (int32_t ii = 0; ii < kWMGENR; ++ii) {
          const real acontr = ad_mul(sdsdd, ad_add(ws.gen0[bo], ad_mul(ws.gen1[bo], act1)));
          agen[ii] = ad_add(agen[ii], acontr);
          arad = ad_add(arad, acontr);
        }
        for (int32_t ii = 0; ii < kWMREDS; ++ii) {
          const real redc0 = real(0), redc1 = real(0);
          const real acontr = ad_mul(sdsdd, ad_add(redc0, ad_mul(redc1, act1)));
          ared[ii] = ad_add(ared[ii], ad_abs(acontr));
          arad = ad_add(arad, acontr);
        }
        {
          const real acontr = ad_mul(sdsdd, ad_add(ws.tr01[bo], ad_mul(ws.tr11[bo], act1)));
          atr[0] = ad_add(atr[0], ad_abs(acontr));
          arad = ad_sub(arad, acontr);
        }
        {
          const real imatla = w[2 * nb + bo], imatua = w[3 * nb + bo];
          const real acontr =
              ad_mul(sdsdd, ad_add(ad_add(ad_add(ws.tr02[bo], ad_mul(ws.tr12[bo], act1)), ad_mul(imatla, act4)), ad_mul(imatua, act5)));
          atr[1] = ad_add(atr[1], ad_abs(acontr));
          arad = ad_sub(arad, acontr);
        }
        {
          const real trac03 = real(0), trac13 = real(0), imat5l = real(0), imat6u = real(0);
          const real acontr = ad_mul(dsdd, ad_add(ad_add(ad_add(trac03, ad_mul(ad_mul(trac13, s1), act1)), ad_mul(ad_mul(imat5l, s2), act2)),
                                                  ad_mul(ad_mul(imat6u, s3), act3)));
          atr[2] = ad_add(atr[2], ad_abs(acontr));
          arad = ad_sub(arad, acontr);
        }
        arad = ad_abs(arad);  // ARADSTR = ABS(ARADSTR)
      }
    }
    if (pleak) *pleak = leak;
    windcap_adddis_store(adis, agen, ared, atr, arad, col_ptr);
  }
};

}  // namespace phys

using phys::WindCapPointFn;

}  // namespace swg
