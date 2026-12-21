// Strict stationary source operators. Same ordering as phys/{snl2,triad,
// swind,swcap,m1pos_sbot,ssurf}.h at 0fa4f3a. Integer interpolation
// indices and geometry are held fixed. Only live arithmetic is lifted.
#pragma once
#include "adjoint/ops/adj_ops.h"
#include "adjoint/contract/adj_contract.h"
#include "phys/triad.h"
#include "core/lane.h"

namespace swg::adj {
template<class T> struct Sources : ops<T> {
  using M = ops<T>;
  using D = WideT<T>;
  using M::sqrt_r;
  using M::add_f;
  using M::mul_f;
  using M::sub_f;
  using M::div_f;
  // gfortran -O lowers Fortran MAX(a, b) for REAL*4 to `maxss b, a` (AT&T), i.e. a > b ? a : b with the
  // FIRST operand returned on a strict "greater". Only NaN and signed-zero inputs tell the orders apart.
  static T gt_sel(T a, T b) { return a > b ? a : b; }
  // Prepared compact SA1/SA2 view for per-bin SFNL evaluation.
  struct Snl2Prepared {
    T cons{};
    const T* sa1 = nullptr;
    const T* sa2 = nullptr;
    int32_t sa_row0 = 0, sa_w = 0, sa_c0 = 0;
    int32_t idp = 0, idp1 = 0;
    bool active = false;
  };

  // Phase A of SWSNL2 (SWAN 41.51 swancom4.ftn:502 RANGE4 + :1367-1525 UE, SA1, SA2) in compact slot storage.
  // Checks RANGE4 bounds, PERCIR, negative MOD argument, and compact width invariants (fail closed).
  // Caller supplies scratch of at least snl2_compact_scratch_reals(q, mdc) reals.
  template <class Lane, class Ac2At>
  static uint32_t snl2_prepare_compact(Lane& lane, const Snl2Const& q, int32_t mdc, int32_t msc, Ac2At ac2_at, const T* spcsig,
                                       const T* af11, T dep, T kmespc, int32_t iddlow, int32_t iddtop, T* scratch,
                                       Snl2Prepared* prep) {
    *prep = Snl2Prepared{};
    const Snl2CompactGeom cg = snl2_compact_geom(q, mdc);
    const int32_t mx = cg.maxd;
    // RANGE4 (swancom4.ftn:513-522): IDLOW / IDHGH for IQUAD < 3
    const int32_t idlow = iddlow - mx;
    const int32_t idhgh = iddtop + mx;
    if (q.islow < q.msc4mi || q.ishgh > q.msc4ma || idlow < q.mdc4mi || idhgh > q.mdc4ma) return kNlEvRange4 | kNlEvUncovered;
    // swancom4.ftn:1435 PERCIR arm: unreachable through admitted transport -> fail closed
    if (iddlow == 1 && iddtop == mdc) return kNlEvPercir | kNlEvUncovered;
    // Compact UE / SA / MOD bounds proof (m1b-coastal-core coastal_case.cpp:283-300)
    const int32_t iiid = mx;
    const int32_t ue_c0 = idlow - iiid;
    const int32_t ue_n = (idhgh + iiid) - ue_c0 + 1;
    const int32_t sa_c0 = idlow;
    const int32_t sa_n = idhgh - idlow + 1;
    if (cg.sa_row0 < q.islow || q.isclw != 1 || ue_c0 - 1 + mdc < 0 || ue_n > cg.ue_w || sa_n > cg.sa_w || ue_n <= 0 || sa_n <= 0)
      return kNlEvRange4 | kNlEvUncovered;

    T* const ue = scratch;
    T* const sa1 = scratch + cg.off_sa1;
    T* const sa2 = scratch + cg.off_sa2;
    const int32_t ue_w = cg.ue_w, islow = q.islow, ishgh = q.ishgh;
    const int32_t sa_w = cg.sa_w, sa_row0 = cg.sa_row0;

    // swancom4.ftn:1415-1419 CONS (strict expf in every profile, NUMERIC §6.4)
    const T x = gt_sel(T(0.75) * dep * kmespc, T(0.5));  // MAX(0.75*DEP2*KMESPC, 0.5)
    const T x2 = gt_sel(q.snlcs3 * x, T(-1.e15));           // MAX(-1.E15, SNLCS3*X)
    const T cons = q.snlc1 * (T(1) + q.snlcs1 / x * (T(1) - q.snlcs2 * x) * M::expf(x2));
    const T jacobi = q.jacobi;

    // swancom4.ftn:1404, 1452-1457 UE(IS,IDDUM) = AC2(ID,IS)*SPCSIG(IS)*JACOBI; rows IS < 1 zeroed
    const int32_t n1 = (msc - islow + 1) * ue_n;
    lane.for_bins(n1, [=](int32_t i) {
      const int32_t r = i / ue_n;
      const int32_t cc = i - r * ue_n;
      const int32_t is = islow + r;
      T val = T(0);
      if (is >= 1) {
        const int32_t iddum = ue_c0 + cc;
        const int32_t id0 = (iddum - 1 + mdc) % mdc;  // non-negative proven by ue_c0 - 1 + mdc >= 0
        val = ac2_at(id0, is - 1) * spcsig[is - 1] * jacobi;
      }
      ue[static_cast<int64_t>(r) * ue_w + cc] = val;
    });
    lane.barrier();

    // swancom4.ftn:1461-1465 UE(IS,ID) = UE(IS-1,ID) * FACHFR, IS = MSC+1..ISHGH (sequential in IS per column)
    const T fachfr = q.fachfr;
    lane.for_bins(ue_n, [=](int32_t cc) {
      for (int32_t is = msc + 1; is <= ishgh; ++is)
        ue[static_cast<int64_t>(is - islow) * ue_w + cc] = ue[static_cast<int64_t>(is - 1 - islow) * ue_w + cc] * fachfr;
    });
    lane.barrier();

    // swancom4.ftn:1469-1510 SA1 / SA2 (rows sa_row0..0 zeroed, rows 1..ischg evaluated)
    const int32_t isp = q.isp, isp1 = q.isp1, ism = q.ism, ism1 = q.ism1;
    int32_t idp = q.idp, idp1 = q.idp1;
    const int32_t idm = q.idm, idm1 = q.idm1;
    const T a1 = q.awg[0], a2 = q.awg[1], a3 = q.awg[2], a4 = q.awg[3];
    const T a5 = q.awg[4], a6 = q.awg[5], a7 = q.awg[6], a8 = q.awg[7];
    const int32_t nsa = cg.sa_rows * sa_n;
    lane.for_bins(nsa, [=](int32_t i) {
      const int32_t r = i / sa_n;
      const int32_t cc = i - r * sa_n;
      const int32_t is = sa_row0 + r;
      const int32_t id = sa_c0 + cc;
      T s1 = T(0), s2 = T(0);
      if (is >= 1) {
        auto U = [=](int32_t rr, int32_t col) -> T { return ue[static_cast<int64_t>(rr - islow) * ue_w + (col - ue_c0)]; };
        const T e00 = U(is, id);
        const T ep1 = a1 * U(is + isp1, id + idp1) + a2 * U(is + isp1, id + idp) + a3 * U(is + isp, id + idp1) + a4 * U(is + isp, id + idp);
        const T em1 = a5 * U(is + ism1, id - idm1) + a6 * U(is + ism1, id - idm) + a7 * U(is + ism, id - idm1) + a8 * U(is + ism, id - idm);
        const T ep2 = a1 * U(is + isp1, id - idp1) + a2 * U(is + isp1, id - idp) + a3 * U(is + isp, id - idp1) + a4 * U(is + isp, id - idp);
        const T em2 = a5 * U(is + ism1, id + idm1) + a6 * U(is + ism1, id + idm) + a7 * U(is + ism, id + idm1) + a8 * U(is + ism, id + idm);
        const T factor = cons * af11[is - q.msc4mi] * e00;
        const T sa1a = e00 * (ep1 * q.dal1 + em1 * q.dal2) * q.pquad2;
        const T sa1b = sa1a - ep1 * em1 * q.dal3 * q.pquad2;
        const T sa2a = e00 * (ep2 * q.dal1 + em2 * q.dal2) * q.pquad2;
        const T sa2b = sa2a - ep2 * em2 * q.dal3 * q.pquad2;
        s1 = factor * sa1b;
        s2 = factor * sa2b;
      }
      sa1[static_cast<int64_t>(r) * sa_w + cc] = s1;
      sa2[static_cast<int64_t>(r) * sa_w + cc] = s2;
    });
    lane.barrier();

    prep->cons = cons;
    prep->sa1 = sa1;
    prep->sa2 = sa2;
    prep->sa_row0 = sa_row0;
    prep->sa_w = sa_w;
    prep->sa_c0 = sa_c0;
    prep->idp = idp;
    prep->idp1 = idp1;
    prep->active = true;
    return kNlEvSnl2Ran;
  }

  // Phase B of SWSNL2 for one bin (I = is+1, J = IDDUM in IDCMIN(I)..IDCMAX(I)), SWAN 41.51 swancom4.ftn:1520-1548.
  // Updates IMATRA / IMATDA and REDC0 / REDC1 (:,:,1) in registers; sets *floor_hit if AC2*SIGPI < 1E-18.
  static void snl2_bin(const Snl2Const& q, const Snl2Prepared& p, int32_t I, int32_t J, T spcsig_i, T ac2_val, T& imatra,
                       T& imatda, T& redc0_q, T& redc1_q, bool* floor_hit = nullptr) {
    auto S1 = [&](int32_t r, int32_t col) -> T { return p.sa1[static_cast<int64_t>(r - p.sa_row0) * p.sa_w + (col - p.sa_c0)]; };
    auto S2 = [&](int32_t r, int32_t col) -> T { return p.sa2[static_cast<int64_t>(r - p.sa_row0) * p.sa_w + (col - p.sa_c0)]; };
    const T sfnl = -T(2) * (S1(I, J) + S2(I, J)) + q.awg[0] * (S1(I - q.isp1, J - p.idp1) + S2(I - q.isp1, J + p.idp1)) +
                      q.awg[1] * (S1(I - q.isp1, J - p.idp) + S2(I - q.isp1, J + p.idp)) +
                      q.awg[2] * (S1(I - q.isp, J - p.idp1) + S2(I - q.isp, J + p.idp1)) +
                      q.awg[3] * (S1(I - q.isp, J - p.idp) + S2(I - q.isp, J + p.idp)) +
                      q.awg[4] * (S1(I - q.ism1, J + q.idm1) + S2(I - q.ism1, J - q.idm1)) +
                      q.awg[5] * (S1(I - q.ism1, J + q.idm) + S2(I - q.ism1, J - q.idm)) +
                      q.awg[6] * (S1(I - q.ism, J + q.idm1) + S2(I - q.ism, J - q.idm1)) +
                      q.awg[7] * (S1(I - q.ism, J + q.idm) + S2(I - q.ism, J - q.idm));
    const T sigpi = spcsig_i * q.jacobi;
    if (sfnl > T(0)) {
      const T dq = sfnl / sigpi;
      imatra = imatra + dq;
      redc0_q = redc0_q + dq;
    } else {
      const T x = ac2_val * sigpi;
      if (floor_hit && x < T(1.e-18)) *floor_hit = true;
      const T dq = sfnl / gt_sel(x, T(1.e-18));  // MAX(1.E-18, AC2*SIGPI)
      imatda = imatda - dq;
      redc1_q = redc1_q + dq;
    }
  }
  // ---------------------------------------------------------------------------------------------------------
  // On-the-fly wet-point DCTA QTL2 regeneration (SWAN 41.51 swancom4.ftn:3630-3700 FAC3WW).
  // Eliminates the 3.97 GB QTRI2 table at 10^6 points (R1 <= 7.2 GB). Uses device-resident KWAVE(:,1), CGO(:,1),
  // DEP2, QTRI1(MSC4D,2) and pair_is1/pair_is2 (0-based IS1<IS2 for each pair j=0..msc4d-1).
  // Non-contracted mul_f/add_f for K3 interpolation guarantees bitwise parity (0 diffs) with host FAC3WW in
  // BOTH strict AND prod profiles. Only msc calls to strict::powf(kw1[is], p) per active wet point.
  template <class Lane>
  static void dcta_regen_qtl2(Lane& lane, int32_t msc, int32_t m4, T p, T dep, const T* kw1, const T* cg1, const T* qtl1,
                              const int16_t* pair_is1, const int16_t* pair_is2, T* kp_tmp, T* qtl2_out) {
    lane.for_bins(msc, [=](int32_t is) { kp_tmp[is] = M::powf(ldg_ro(&kw1[is]), p); });
    lane.barrier();
    lane.for_bins(m4, [=](int32_t j) {
      const T wis = ldg_ro(&qtl1[j]);
      const int32_t is3 = static_cast<int32_t>(ldg_ro(&qtl1[j + m4]));
      if (is3 == 0) {
        qtl2_out[j] = T(0);
        qtl2_out[j + m4] = T(0);
        return;
      }
      const int32_t is1 = static_cast<int32_t>(ldg_ro(&pair_is1[j]));
      const int32_t is2 = static_cast<int32_t>(ldg_ro(&pair_is2[j]));
      const T k1 = ldg_ro(&kw1[is1]);
      const T k2 = ldg_ro(&kw1[is2]);
      const T cg_1 = ldg_ro(&cg1[is1]);
      const T cg_2 = ldg_ro(&cg1[is2]);
      const T one_m_wis = sub_f(T(1), wis);
      const T k3 = add_f(mul_f(one_m_wis, ldg_ro(&kw1[is3 - 1])),
                                          mul_f(wis, ldg_ro(&kw1[is3])));
      const T km = add_f(add_f(k1, k2), k3) / T(3);
      T a = mul_f(km, dep);
      T ft;
      if (a > T(6)) {
        ft = T(1) / a;
      } else {
        a = mul_f(a, a);
        ft = T(1) / (T(1) + a / (T(3) + a / (T(5) + a / (T(7) + a / (T(9) + a / T(11))))));
      }
      const T ft2 = mul_f(ft, ft);
      const T f4 = mul_f(ft2, ft2);
      qtl2_out[j] = mul_f(mul_f(f4, cg_1), kp_tmp[is1]);
      qtl2_out[j + m4] = mul_f(mul_f(f4, cg_2), kp_tmp[is2]);
    });
    lane.barrier();
  }

  // ---------------------------------------------------------------------------------------------------------
  // Prepared LTA view (SA, SA3 in scratch) for fused per-bin accumulation.
  struct LtaPrepared {
    const T* sa = nullptr;
    const T* sa3 = nullptr;
    bool active = false;
  };

  // SWAN 41.51 swancom4.ftn:3937-4070 SWLTA preparation (SA, SA3). ed_tmp needs >= msc reals (can overlap DIA scratch).
  template <class Lane, class Ac2At>
  static uint32_t lta_prepare(Lane& lane, const TriadConst& t, int32_t mdc, int32_t msc, Ac2At ac2_at, const T* spcsig,
                              const T* qtl2, T smebrk, T ursell, T biph, int32_t iddlow, int32_t iddtop, T* sa_buf,
                              T* ed_tmp, LtaPrepared* prep) {
    *prep = LtaPrepared{};
    const T pi = t.pi;
    const int32_t rows = t.lta_rows;
    T* const sa = sa_buf;
    T* const sa3 = sa_buf + static_cast<int64_t>(mdc) * rows;
    auto sat = [=](int32_t id, int32_t is) -> int64_t { return (id - 1) + static_cast<int64_t>(mdc) * (is - 1); };

    // 3944-3945 SA = 0., SA3 = 0.
    lane.for_bins(2 * mdc * rows, [=](int32_t i) { sa[i] = T(0); });
    lane.barrier();

    // 3949-3956 ISMAX
    int32_t ismax = 1;
    for (int32_t is = 1; is <= msc; ++is)
      if (spcsig[is - 1] < t.ptriad[1] * smebrk) ismax = is;
    {
      const int32_t c2 = msc + t.isp1[0], c3 = msc + t.isp1[1];
      const int32_t c = c2 < c3 ? c2 : c3;
      ismax = ismax < c ? ismax : c;
    }
    if (t.itriad == 1 && !(t.ptriad[1] != T(-1))) ismax = msc;

    // 3960 IF ( .NOT.URSELL.LT.PTRIAD(5) )
    bool on = !(ursell < t.ptriad[4]);
    if (!on) return kNlEvTriadUrsOff;

    const T sinbph = M::sinf(-biph);  // 3964
    const int32_t idw = t.idw;
    if (idw == -1) {
      lane.for_bins(msc, [=](int32_t k) {
        T s = T(0);
        for (int32_t id = 0; id < mdc; ++id) s = s + ac2_at(id, k);
        ed_tmp[k] = s * T(2) * pi * spcsig[k] * t.ddir;
      });
      lane.barrier();
    }
    const int32_t nii = iddtop - iddlow + 1;
    lane.for_bins(nii, [=](int32_t k) {
      const int32_t ii = iddlow + k;
      const int32_t id = (ii - 1 + mdc) % mdc + 1;
      auto E = [=](int32_t is) -> T { return ac2_at(id - 1, is - 1) * T(2) * pi * spcsig[is - 1]; };
      int32_t id1 = ii - idw, id2 = ii + idw;
      if (!t.fulcir) {
        id1 = id1 > 1 ? id1 : 1;
        id2 = id2 < mdc ? id2 : mdc;
      }
      auto ED = [=](int32_t is) -> T {
        if (idw == -1) return ed_tmp[is - 1];
        T s = T(0);
        for (int32_t iddum = id1; iddum <= id2; ++iddum) s = s + ac2_at((iddum - 1 + mdc) % mdc, is - 1);
        s = s * T(2) * pi * spcsig[is - 1];
        if (idw != 0) s = s * t.ddir;
        return s;
      };
      for (int32_t is = 1; is <= ismax; ++is) {
        const T e0 = E(is), ed0 = ED(is);
        T em, edm;
        if (is > -t.ism1[0]) {
          em = t.wism[0] * E(is + t.ism1[0]) + t.wism1[0] * E(is + t.ism[0]);
          edm = t.wism[0] * ED(is + t.ism1[0]) + t.wism1[0] * ED(is + t.ism[0]);
        } else {
          em = T(0);
          edm = T(0);
        }
        T ft = qtl2[is - 1] * sinbph;
        sa[sat(id, is)] = gt_sel(ft * (edm * (em - e0) - ed0 * em), T(0));
        T epm, edpm;
        if (is > -t.ism1[1]) {
          epm = t.wism[1] * E(is + t.ism1[1]) + t.wism1[1] * E(is + t.ism[1]);
          edpm = t.wism[1] * ED(is + t.ism1[1]) + t.wism1[1] * ED(is + t.ism[1]);
        } else {
          epm = T(0);
          edpm = T(0);
        }
        if (is > -t.ism1[2]) {
          em = t.wism[2] * E(is + t.ism1[2]) + t.wism1[2] * E(is + t.ism[2]);
          edm = t.wism[2] * ED(is + t.ism1[2]) + t.wism1[2] * ED(is + t.ism[2]);
        } else {
          em = T(0);
          edm = T(0);
        }
        const T ee1 = T(0.5) * (em * edpm + edm * epm);
        const T ee2 = T(0.5) * (e0 * edpm + ed0 * epm);
        const T ee3 = T(0.5) * (em * ed0 + edm * e0);
        ft = qtl2[(is - 1) + msc] * sinbph;
        sa3[sat(id, is)] = gt_sel(ft * (ee1 - ee2 - ee3), T(0));
      }
    });
    lane.barrier();
    prep->sa = sa;
    prep->sa3 = sa3;
    prep->active = true;
    return kNlEvTriadUrsOn | (idw != -1 ? kNlEvLtaIdw : 0u);
  }

  // SWAN 41.51 swancom4.ftn:4073-4105 SWLTA per-bin matrix & REDC0/1(:,:,2) update (id0, is0 are 0-based).
  static void lta_bin(const TriadConst& t, const LtaPrepared& p, int32_t mdc, int32_t id0, int32_t is0, T spcsig_i, T cg,
                      T ac2_val, T& imatra, T& imatda, T& redc0_t, T& redc1_t) {
    auto sat = [=](int32_t id1, int32_t is1) -> int64_t { return (id1 - 1) + static_cast<int64_t>(mdc) * (is1 - 1); };
    const int32_t id = id0 + 1, is = is0 + 1;
    const T sigpi = spcsig_i * T(2) * t.pi;
    T stri = p.sa[sat(id, is)] - T(2) * (t.wisp[0] * p.sa[sat(id, is + t.isp1[0])] + t.wisp1[0] * p.sa[sat(id, is + t.isp[0])]);
    stri = stri + p.sa3[sat(id, is)] - T(2) * (t.wisp[1] * p.sa3[sat(id, is + t.isp1[1])] + t.wisp1[1] * p.sa3[sat(id, is + t.isp[1])]);
    stri = cg * stri;
    if (stri > T(0)) {
      const T dq = stri / sigpi;
      imatra = imatra + dq;
      redc0_t = redc0_t + dq;
    } else {
      const T dq = stri / gt_sel(ac2_val * sigpi, T(1.e-18));
      imatda = imatda - dq;
      redc1_t = redc1_t + dq;
    }
  }
  // Prepared DCTA view (SAN, SAP in scratch + beta) for fused per-bin accumulation.
  struct DctaPrepared {
    const T* san = nullptr;
    const T* sap = nullptr;
    T beta = T(0);
    bool active = false;
  };

  // SWAN 41.51 swancom4.ftn:4296-4377 SWDCTA preparation given a QTL2 row (stored or on-the-fly regenerated).
  template <class Lane, class Ac2At>
  static uint32_t dcta_prepare_with_qtl2(Lane& lane, const TriadConst& t, int32_t mdc, int32_t msc, Ac2At ac2_at, const T* spcsig,
                                         const T* qtl1, const T* qtl2, T sigm, T ursell, T biph, T dep,
                                         int32_t iddlow, int32_t iddtop, T* san_sap_buf, DctaPrepared* prep) {
    *prep = DctaPrepared{};
    if (ursell < t.ptriad[4]) return kNlEvTriadUrsOff;  // 4306
    T* const san = san_sap_buf;
    T* const sap = san_sap_buf + static_cast<int64_t>(mdc) * msc;
    const int32_t m4 = t.msc4d;
    const T p = t.ptriad[1];
    const T sinbph = M::sinf(-biph);  // 4310
    const T km = sigm / sqrt_r(t.grav * dep);    // 4314
    const T ft = dep * sigm;
    const T ft2 = ft * ft;
    const T beta = t.ptriad[0] / ft2 * sinbph * M::powf(km, T(2) - p);  // 4317
    int32_t k1 = 0, k2 = 1;
    const int32_t nii = iddtop - iddlow + 1;
    const T frintf = t.frintf;
    const T sig0 = ldg_ro(&spcsig[0]);
    if (nii <= mdc) {
      // Exact SWAN 41.51 swancom4.ftn:4325-4362 addition order per active (id0, is0) bin:
      //   1) is1 = 1..is-1 with is2 = is (outer IS1 < IS hitting inner IS2 == IS in ascending IS1 order)
      //   2) is1 = is with is2 = is+1..msc (outer IS1 == IS sweeping inner IS2 in ascending IS2 order)
      // Parallelised across (is0 outer, k inner) -> 100% coalesced ac2/san/sap, broadcast qtl1/qtl2,
      // zero warp divergence within each frequency, zero global RMWs, bitwise identical to Fortran!
      const T* const q2_1 = qtl2 + static_cast<int64_t>(m4) * k1;
      const T* const q2_2 = qtl2 + static_cast<int64_t>(m4) * k2;
      lane.for_bins(msc * nii, [=](int32_t idx) {
        const int32_t is0 = idx / nii;
        const int32_t k = idx - is0 * nii;
        const int32_t is = is0 + 1;
        const int32_t id0 = (iddlow + k - 1 + mdc) % mdc;
        const T sig_is = ldg_ro(&spcsig[is0]);
        const T e_is = ac2_at(id0, is0) * sig_is;
        T san_acc = T(0), sap_acc = T(0);
        // Part 1: is1 = 1 .. is - 1, is2 = is
        int32_t j0 = is - 2;
        for (int32_t is1 = 1; is1 < is; ++is1) {
          const T sig1 = ldg_ro(&spcsig[is1 - 1]);
          if (sig_is - sig1 > sig0) {
            const T wis = ldg_ro(&qtl1[j0]);
            const int32_t is3 = static_cast<int32_t>(ldg_ro(&qtl1[j0 + m4]));
            const T e1 = ac2_at(id0, is1 - 1) * sig1;
            const T e3 = (T(1) - wis) * (ac2_at(id0, is3 - 1) * ldg_ro(&spcsig[is3 - 1])) +
                            wis * (ac2_at(id0, is3) * ldg_ro(&spcsig[is3]));
            const T stri1 = q2_1[j0] * e3 * e1;
            const T stri2 = q2_2[j0] * e3 * e_is;
            san_acc = san_acc + stri2 * frintf * sig1;
            sap_acc = sap_acc + stri1 * frintf * sig1;
          }
          j0 += (msc - 1 - is1);
        }
        // Part 2: is1 = is, is2 = is + 1 .. msc
        j0 = ((is - 1) * (2 * msc - is)) / 2;
        for (int32_t is2 = is + 1; is2 <= msc; ++is2, ++j0) {
          const T sig2 = ldg_ro(&spcsig[is2 - 1]);
          if (sig2 - sig_is > sig0) {
            const T wis = ldg_ro(&qtl1[j0]);
            const int32_t is3 = static_cast<int32_t>(ldg_ro(&qtl1[j0 + m4]));
            const T e2 = ac2_at(id0, is2 - 1) * sig2;
            const T e3 = (T(1) - wis) * (ac2_at(id0, is3 - 1) * ldg_ro(&spcsig[is3 - 1])) +
                            wis * (ac2_at(id0, is3) * ldg_ro(&spcsig[is3]));
            const T stri1 = q2_1[j0] * e3 * e_is;
            const T stri2 = q2_2[j0] * e3 * e2;
            san_acc = san_acc + stri1 * frintf * sig2;
            sap_acc = sap_acc + stri2 * frintf * sig2;
          }
        }
        const int64_t b = id0 + static_cast<int64_t>(mdc) * is0;
        san[b] = san_acc;
        sap[b] = sap_acc;
      });
    } else {
      lane.for_bins(2 * mdc * msc, [=](int32_t i) { san[i] = T(0); });  // 4301-4302
      lane.barrier();
      lane.for_bins(nii, [=](int32_t k) {
        const int32_t id0 = (iddlow + k - 1 + mdc) % mdc;
        auto E = [=](int32_t is) -> T { return ac2_at(id0, is - 1) * spcsig[is - 1]; };  // 4324
        int32_t j = 0;
        for (int32_t is1 = 1; is1 <= msc; ++is1) {
          const T sig1 = spcsig[is1 - 1];
          const T e1 = E(is1);
          for (int32_t is2 = is1 + 1; is2 <= msc; ++is2) {
            const T sig2 = spcsig[is2 - 1];
            const T e2 = E(is2);
            const T sig3 = sig2 - sig1;
            ++j;
            if (sig3 > sig0) {
              const T wis = qtl1[j - 1];
              const int32_t is3 = static_cast<int32_t>(qtl1[(j - 1) + m4]);
              const T e3 = (T(1) - wis) * E(is3) + wis * E(is3 + 1);
              const T stri1 = qtl2[(j - 1) + static_cast<int64_t>(m4) * k1] * e3 * e1;
              const T stri2 = qtl2[(j - 1) + static_cast<int64_t>(m4) * k2] * e3 * e2;
              const int64_t b1 = id0 + static_cast<int64_t>(mdc) * (is1 - 1);
              const int64_t b2 = id0 + static_cast<int64_t>(mdc) * (is2 - 1);
              san[b1] = san[b1] + stri1 * frintf * sig2;
              sap[b1] = sap[b1] + stri2 * frintf * sig2;
              san[b2] = san[b2] + stri2 * frintf * sig1;
              sap[b2] = sap[b2] + stri1 * frintf * sig1;
            }
          }
        }
      });
    }
    lane.barrier();
    prep->san = san;
    prep->sap = sap;
    prep->beta = beta;
    prep->active = true;
    return kNlEvTriadUrsOn | kNlEvDctaPairs;
  }
  // SWAN 41.51 swancom4.ftn:4381-4399 SWDCTA per-bin matrix & REDC0/1(:,:,2) update (id0, is0 are 0-based).
  static void dcta_bin(const DctaPrepared& p, int32_t mdc, int32_t id0, int32_t is0, T cg, T ac2_val, T& imatra, T& imatda,
                       T& redc0_t, T& redc1_t) {
    const int64_t b = id0 + static_cast<int64_t>(mdc) * is0;
    const T dp = p.beta * cg * p.sap[b];  // 4389-4391
    imatra = imatra + dp;
    redc0_t = redc0_t + dp;
    const T dn = p.beta * cg * p.san[b] / gt_sel(T(1.e-18), ac2_val);  // 4393-4396 (reversed maxss)
    imatda = imatda + dn;
    redc1_t = redc1_t - dn;  // NOTE sign: REDC1 = REDC1 - STRI
  }
  static bool w_in_range(int32_t id0, int32_t lo, int32_t hi, int32_t mdc) {
    if (hi < lo) return false;
    if (hi - lo + 1 >= mdc) return true;
    int32_t d = (id0 + 1 - lo) % mdc;
    if (d < 0) d += mdc;
    return lo + d <= hi;
  }
  static int32_t w_wrap(int32_t iddum, int32_t mdc) { return ((iddum - 1 + mdc) % mdc + mdc) % mdc; }  // 0-based ID

  // WINDP2 (swancom3.ftn:1300-1333): ETOTW over the wind sector above 0.7 FPM; serial fold (leader only)
  template <class Bins>
  static T windp2_etotw(const Bins& own, const T* spcsig, int32_t msc, int32_t mdc, int32_t idwmin, int32_t idwmax, T fpm,
                           T frinth, T frintf, T ddir, T pwtail6) {
    int32_t isfpm = msc - 1;
    T facint = T(0);
    for (int32_t is = 0; is < msc; ++is) {
      const T sig = spcsig[is];
      if (frinth * sig > (T(0.7) * fpm)) {
        isfpm = is;
        facint = (frinth - T(0.7) * fpm / sig) / (frinth - T(1.) / frinth);
        break;
      }
    }
    T etotw = T(0), sig = T(0), atotd = T(0);
    for (int32_t is = isfpm; is < msc; ++is) {
      sig = spcsig[is];
      atotd = T(0);
      for (int32_t iddum = idwmin; iddum <= idwmax; ++iddum) atotd = atotd + own(w_wrap(iddum, mdc), is);
      if (is == isfpm) etotw = etotw + facint * frintf * (sig * sig) * ddir * atotd;
      else etotw = etotw + frintf * (sig * sig) * ddir * atotd;
    }
    etotw = etotw + pwtail6 * (sig * sig) * ddir * atotd;
    return etotw;
  }

  // WNDPAR ALPM (swancom3.ftn:396-408). *edml_arms: bit 0 = EDML took PWIND(10), bit 1 = EDML took 1.E-25.
  static T wndpar_alpm(T etotw, T wind10, T grav, T pwind5, T pwind6abs, T pwind10, T alpmd, int32_t* edml_arms) {
    const T w2 = wind10 * wind10;
    const T w4 = w2 * w2;  // WIND10**4 (gfortran: (x*x)*(x*x))
    T edml = (grav * grav * etotw) / w4;
    if (pwind10 < edml) {
      edml = pwind10;
      *edml_arms |= 1;
    }
    if (edml < T(1.e-25)) {
      edml = T(1.e-25);
      *edml_arms |= 2;
    }
    T alpm = pwind5 * M::powf(T(1.) / edml, pwind6abs);
    if (T(0.0081) > alpm) alpm = T(0.0081);
    T m = alpmd > alpm ? alpmd : alpm;  // MAX(ALPMD, ALPM)
    return T(0.155) < m ? T(0.155) : m;
  }

  // WNDPAR ALIM1D(IS) (swancom3.ftn:436-441)
  static T wndpar_alim1d(T alpm, T k, T cg, T sig, T sigpkd) {
    const T temp1 = alpm / (T(2.) * (k * k * k) * cg);
    T arg2 = sigpkd / sig;
    if (T(2.) < arg2) arg2 = T(2.);
    const T a4 = (arg2 * arg2) * (arg2 * arg2);
    const T temp2 = M::expf((T(-5.) / T(4.)) * a4);
    return temp1 * temp2 / sig;
  }

  // WNDPAR source of one bin (swancom3.ftn:466-528), AICELOC = 0
  struct WndparBin {
    T exp_, imp_;
  };
  static WndparBin wndpar_bin(bool groww, T ac2cen, T alimw, T cosdif, T sigma, T sigpkd, T wind10, T kwave, T facta,
                              T twopi, T pwind2, T pwind3, T pwind4, T pwind9, T grav) {
    WndparBin r{T(0), T(0)};
    const T sigtpi = sigma * twopi;
    const T cinv = kwave / sigma;
    const T factb = pwind2 * pwind9 * sigma / twopi;
    if (groww) {
      T adum;
      if (sigma >= (T(0.7) * sigpkd)) {
        const T wc = wind10 * cosdif;
        const T wc2 = wc * wc;
        adum = facta * (wc2 * wc2);
        const T q = adum / sigtpi;
        adum = T(0.) > q ? T(0.) : q;
      } else {
        adum = T(0.);
      }
      const T b0 = ((wind10 * cinv) * cosdif - pwind3);
      T bdum = T(0.) > b0 ? T(0.) : b0;
      bdum = factb * bdum * T(5.);
      r.exp_ = adum + bdum * ac2cen;
    } else if (ac2cen > T(0.)) {
      T tauinv;
      if (cosdif < T(0.)) {
        tauinv = T(0.);
      } else {
        const T cabs = cosdif < T(0) ? -cosdif : cosdif;
        tauinv = ((sigma * sigma) * wind10 * cabs) / (pwind4 * grav * (twopi * twopi));
      }
      r.exp_ = tauinv * alimw;
      r.imp_ = tauinv;
    }
    return r;
  }

  // SWIND5 TEMP3(IS) (swancom3.ftn:2885-2888) and the bin term (2897-2909), AICELOC = 0
  static T swind5_temp3(T ufric, T kwave, T sigma, int32_t iwcap) {
    T cof1 = T(0.04), cof2 = T(0.00544), cof3 = T(0.000055);
    if (iwcap == 7) {
      cof1 = T(0.04);
      cof2 = T(0.00552);
      cof3 = T(0.000052);
    }
    const T ustac1 = (ufric * kwave) / sigma;
    const T ustac2 = ustac1 * ustac1;
    return (cof1 * ustac2 + cof2 * ustac1 + cof3);
  }
  static T swind5_swineb(T temp3, T cosdif, T sigma, int32_t iwcap) {
    const T cof4 = iwcap == 7 ? T(0.000302) : T(0.00031);
    const T s = temp3 * cosdif - cof4;
    const T t = s * sigma;
    return T(0.) > t ? T(0.) : t;
  }
  struct WMoments {
    T actot, edrktot, ektot, etot1, etot2, etot4, km_wam, km01, sigm_wam, sigm_10, sigm01;
    uint32_t def;  // bit i: moment i was assigned in this task
  };
  // SWCAP IWCAP = 7 guards (swancom2.ftn:2453-2457)
  static bool swcap7_active(T etot, const WMoments& m, bool drop_etot_guard) {
    if (!drop_etot_guard && etot <= T(0.)) return false;
    if (m.etot2 <= T(0.)) return false;
    if (m.etot4 <= T(0.)) return false;
    if (m.actot <= T(0.)) return false;
    if (m.edrktot <= T(0.)) return false;
    return true;
  }

  // SWCAP IWCAP = 7 WCAP(IS) (swancom2.ftn:2556-2592). own(id,is) = AC2(:,:,K); one IS per call (any lane).
  // frozen: half_p, f2pow, fac2 from math::frozen::build_westhuysen_p_tables (ForcingEpoch, IWIND = 5, IDRAG 1/2/4).
  template <class Bins>
  static T swcap7_wcap(const Bins& own, int32_t is, int32_t mdc, T sig, T k, T cgo, T ufric, T etot, const WMoments& m,
                          T pi2, T ddir, T grav, T pwcap1_user, T brkd, bool frozen, T half_p_f, T f2pow_f, T fac2_f, Census* census=nullptr) {
    // C_K(IS) = PWCAP1 * (1. - PWCAP10 + PWCAP10 * (KWAVE/KM_WAM)**N1) * (STP_OV/STP_PM)**N2,
    //   PWCAP1 = 3.00E-5, PWCAP2 = 3.02E-3, PWCAP9 = 2., PWCAP10 = 0., PWCAP11 = 1. (local constants, 2557-2561)
    const T pwcap1 = T(3.00E-5), pwcap2 = T(3.02E-3), pwcap9 = T(2.), pwcap10 = T(0.), pwcap11 = T(1.);
    const T stp_ov = m.km_wam * M::sqrt_r(etot);
    const T stp_pm = M::sqrt_r(pwcap2);
    const T n1 = pwcap11;
    const T n2 = T(2.) * pwcap9;
    const T c_k = pwcap1 * (T(1.) - pwcap10 + pwcap10 * M::powf(k / m.km_wam, n1)) * M::powf(stp_ov / stp_pm, n2);
    // EF(IS) = SUM over ID of AC2*SPCSIG*PI2*DDIR (swancom2.ftn:2571-2574)
    T ef = T(0.);
    for (int32_t id = 0; id < mdc; ++id) ef = ef + own(id, is) * sig * pi2 * ddir;
    const T b = (T(1.) / pi2) * cgo * (k * k * k) * ef;
    const T bb = b / brkd;
    if(census) census->arm(value(bb),bb>T(0),census->bb_zero,census->bb_live,census->min_bb);
    if constexpr(!std::is_same_v<T,float>)
      differentiable(bb>T(0)||!perturb(bb),"WESTH live singularity");
    const T fbr = T(0.5) * (T(1.) + M::tanhf(T(10.) * (M::sqrt_r(bb) - T(1.))));
    T half_p, fac2, f2pow;
    if (frozen) {
      half_p = half_p_f;
      fac2 = fac2_f;
      f2pow = f2pow_f;
    } else {
      const T p = T(3.) + M::tanhf(T(25.76) * (ufric * k / sig - T(0.1)));
      half_p = p / T(2.);
      fac2 = M::sqrt_r(grav * k);
      f2pow = M::powf(fac2 / sig, half_p - T(1.));
    }
    const T fac1 = M::powf(bb, half_p);
    // WCAP = FBR*PWCAP(1)*FAC1*(FAC2/SIG)**(P/2.-1.)*FAC2 + (1.-FBR)*C_K*SIGM_10*(KWAVE/KM_WAM)
    return (T(1)-fbr)*c_k*m.sigm_10*(k/m.km_wam) + fbr*pwcap1_user*fac1*f2pow*fac2;
  }
  struct M1SbotCf {
    T cfbot;
    int32_t arm;  // 0 Collins, 1 Madsen Newton-Raphson, 2 Madsen FW = 0.3
    bool akn_default;
    bool noconv;
  };

  // SWAN 41.51 swancom2.ftn:334-386 (see header). frc = FRCOEF(KCGRD(1)) with VARFR, else PBOT(2) (IBOT 2) / PBOT(5) (IBOT 3).
  static M1SbotCf m1_sbot_cfbot(int32_t ibot, T frc, T pbot4, T ubot, T abrbot, T grav, Trace& trace) {
    M1SbotCf r{T(0), 0, false, false};
    if (ibot == 2) {
      r.cfbot = div_f(mul_f(frc, ubot), grav);  // swancom2.ftn:347
      return r;
    }
    T akn = frc;
    if (!(akn != T(0))) {  // swancom2.ftn:358 (a NaN AKN stays NaN, as in the oracle)
      akn = T(0.001f);
      r.akn_default = true;
    }
    T fw;
    if (div_f(abrbot, akn) > T(1.57f)) {  // swancom2.ftn:363
      const T xdum = add_f(pbot4, M::log10f(div_f(abrbot, akn)));
      T adum = T(0.3f);
      bool conv = false;
      for (int32_t j = 1; j <= 50; ++j) {  // swancom2.ftn:370-377 DO 28
        trace.mark(Madsen, true);
        const T cdum = adum;
        const T ddum = div_f(sub_f(add_f(adum, M::log10f(adum)), xdum), add_f(T(1), div_f(T(1), adum)));
        adum = sub_f(adum, ddum);
        const T dd = sub_f(cdum, adum);
        if ((dd < T(0) ? -dd : dd) < T(1.e-4f)) {
          conv = true;
          break;
        }
      }
      trace.counters[kAdjCntMadsenLimit] += !conv;
      r.noconv = !conv;
      fw = div_f(T(1), mul_f(T(16), mul_f(adum, adum)));  // swancom2.ftn:380
      r.arm = 1;
    } else {
      fw = T(0.3f);  // swancom2.ftn:382
      r.arm = 2;
    }
    // swancom2.ftn:384; SQRT(2.) = 0x3fb504f3 (correctly rounded, folded by gfortran)
    r.cfbot = div_f(mul_f(ubot, fw), mul_f(math::detail::u32_to_f32(0x3fb504f3u), grav));
    return r;
  }
  // SWAN 41.51 swancom2.ftn:1742-1766 FRABRE. `arm` (witness): 0 = QB 0 (B <= 0.2), 1 = partial (0.2 < B < 1), 2 = QB 1.
  static T frabre(T hm, T etot, T kteta, int32_t* arm) {
    T b;
    if (hm > T(0) && etot >= T(0)) {
      b = sqrt_r(T(8) * etot / (hm * hm));
      b = b / sqrt_r(kteta);
    } else {
      b = T(0);
    }
    double db=0;
    if constexpr(std::is_same_v<T,tan>) { db=b.d; b.d=1.; }
    T qo = T(0);  // QO is assigned for B <= 1 only and read only for B < 1 (swancom2.ftn:1749-1753)
    if (b <= T(0.5)) {
      qo = T(0);
    } else if (b <= T(1)) {
      const T t = T(2) * b - T(1);
      qo = t * t;  // (2.*B - 1.)**2: constant integer power, inlined as one multiply by gfortran
    }
    T qbloc;
    if (b <= T(0.2)) {
      qbloc = T(0);
      *arm = 0;
    } else if (b < T(1)) {
      const T b2 = b * b;
      const T z = M::expf((qo - T(1)) / b2);
      qbloc = qo - b2 * (qo - z) / (b2 - z);  // QO - (B2*(QO-Z))/(B2-Z): left-to-right * and /
      *arm = 1;
    } else {
      qbloc = T(1);
      *arm = 2;
    }
    if constexpr(std::is_same_v<T,tan>) qbloc.d*=db;
    return qbloc;
  }

  // SSURF scalars of one point (ISURF = 1). DOUBLE PRECISION: SWAN's own site (swancom2.ftn:2041-2043).
  struct SurfScalars {
    D temp1, temp2;  // SURFA0 * KTETA, SURFA1 * KTETA (FRFAC = 1 for IFRSRF = 0)
    T disbk;           // DISBK = -REAL(WS) (ETOT > 0) else 0
    int32_t arm;          // 0: no dissipation (BB <= 0 or BB = QB), 1: BB < 1, 2: BB >= 1
  };

  // SWAN 41.51 swancom2.ftn:2092-2155, 2177-2178 (ISURF = 1, IGEN = 3: the IGEN = 4 reset does not apply).
  static SurfScalars ssurf_scalars(T etot, T hm, T qb, T smebrk, T kteta, T psurf1, T pi) {
    SurfScalars s;
    const D dhm = static_cast<D>(hm);
    const D bb = 8.0 * static_cast<D>(etot) / (static_cast<D>(kteta) * (dhm * dhm));  // DBLE(HM)**2 = one multiply
    D surfa0 = 0.0, surfa1 = 0.0, ws = 0.0;
    const T fmean = smebrk;  // ISURF /= 6
    const D dqb = static_cast<D>(qb);
    if (static_cast<T>(bb) > T(0) && static_cast<T>(bb - dqb < 0.0 ? -(bb - dqb) : (bb - dqb)) > T(0)) {
      D sbrd;
      if (bb < 1.0) {
        ws = (static_cast<D>(psurf1) / static_cast<D>(pi)) * dqb * static_cast<D>(fmean) / bb;
        sbrd = ws * (1.0 - dqb) / (bb - dqb);
        s.arm = 1;
      } else {
        ws = (static_cast<D>(psurf1) / static_cast<D>(pi)) * static_cast<D>(fmean);
        sbrd = 0.0;
        s.arm = 2;
      }
      surfa0 = sbrd;
      surfa1 = ws + sbrd;
    } else {
      surfa0 = 0.0;
      surfa1 = 0.0;
      s.arm = 0;
    }
    s.disbk = etot > T(0) ? -static_cast<T>(ws) : T(0);
    s.temp1 = surfa0 * static_cast<D>(kteta);
    s.temp2 = surfa1 * static_cast<D>(kteta);
    return s;
  }

  // One sector bin (swancom2.ftn:2184-2193; FRFAC(IS) = 1. so SURFA0/1 = TEMP1/2 * 1.0D0 = TEMP1/2 exactly):
  //   IMATDA += REAL(SURFA1) ; DIS0 = SURFA0 * DBLE(AC2) ; IMATRA += REAL(DIS0)
  //   DISSC0(:,:,2) -= REAL(DIS0) ; DISSC1(:,:,2) += REAL(SURFA1)
  static void ssurf_bin(const SurfScalars& s, T ac2, T& imatra, T& imatda, T& dissc0_srf, T& dissc1_srf) {
    const D surfa0 = s.temp1 * 1.0;
    const D surfa1 = s.temp2 * 1.0;
    const T rs1 = static_cast<T>(surfa1);
    imatda = imatda + rs1;
    const D dis0 = surfa0 * static_cast<D>(ac2);
    const T rd0 = static_cast<T>(dis0);
    imatra = imatra + rd0;
    dissc0_srf = dissc0_srf - rd0;
    dissc1_srf = dissc1_srf + rs1;
  }
};
} // namespace swg::adj
