// SWSNL2 — consolidated single DIA quadruplet source term (IQUAD = 2), single source for cpu / cuda.
// Provenance:
//   SWAN 41.51 swancom1.ftn:7594-7630 SOURCE (Ursell call predicate URSELL < PTRIAD(3), RANGE4, SWSNL2)
//   SWAN 41.51 swancom4.ftn:502-525   RANGE4 (IQUAD < 3 bounds)
//   SWAN 41.51 swancom4.ftn:1184-1550 SWSNL2 (compact UE/SA1/SA2, SFNL, IMATRA/IMATDA & REDC0/1(:,:,1))
//
// Consolidates m1b-coastal-core's compact UE/SA1/SA2 storage + REDC0/1(:,:,1) writes + UE/MOD bounds proof
// behind m1b-nl-triad's explicit IDDLOW/IDDTOP/ISSTOP/IDCMIN/IDCMAX interface and Ursell predicate.
// Operation order follows the gfortran -O object code of the pinned oracle (bbd80445...): left-to-right,
// no contraction, per-site maxss operand order via gt_sel(), strict expf in every profile (NUMERIC §6.4).
// Compile-time mutant isolation: template<bool kMutants> compiles ALL mutant arms out when kMutants == false.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/strict.h"

namespace swg {

// gfortran -O lowers Fortran MAX(a, b) for REAL*4 to `maxss b, a` (AT&T), i.e. a > b ? a : b with the
// FIRST operand returned on a strict "greater". Only NaN and signed-zero inputs tell the orders apart.
SWG_FN real gt_sel(real a, real b) { return a > b ? a : b; }

// Event / witness bits (per task instance), reported by harnesses and gates.
enum NlEvent : uint32_t {
  kNlEvPercir = 1u << 0,         // SWSNL2 PERCIR arm (uncovered, fail closed)
  kNlEvRange4 = 1u << 1,         // RANGE4 / compact UE / MOD bound violation (fail closed)
  kNlEvSnl2Ran = 1u << 2,        // URSELL < PTRIAD(3): SWSNL2 executed
  kNlEvSnl2Skip = 1u << 3,       // URSELL >= PTRIAD(3): quadruplets skipped
  kNlEvTriadRan = 1u << 4,       // triad stage entered (ITRIAD > 0, ICUR == 0 or ITER > 1)
  kNlEvTriadUrsOn = 1u << 5,     // .NOT. URSELL < PTRIAD(5): triad contribution computed
  kNlEvTriadUrsOff = 1u << 6,    // URSELL < PTRIAD(5): triad contribution zero
  kNlEvUrsellSet = 1u << 7,      // SINTGRL sweep-1 rule: URSELL / BIPHAS recomputed at this visit
  kNlEvUrsellKept = 1u << 8,     // SINTGRL sweep-1 rule false: COMPDA URSELL / BIPHAS kept
  kNlEvEtotZero = 1u << 9,       // SINTGRL ETOT <= 0: KM_WAM = SIGM01 = 10
  kNlEvLtaIdw = 1u << 10,        // SWLTA directional window (PTRIAD(8) != -1)
  kNlEvDctaPairs = 1u << 11,     // SWDCTA collinear pair loop executed
  kNlEvUncovered = 1u << 12,     // any uncovered combination (the case fails closed)
  kNlEvUrsGe10 = 1u << 13,       // witness: URSELL >= 10 at this point (fixture census)
};

struct Snl2Const {
  // FAC4WW WWINT(1..20)
  int32_t idp = 0, idp1 = 0, idm = 0, idm1 = 0, isp = 0, isp1 = 0, ism = 0, ism1 = 0;
  int32_t islow = 0, ishgh = 0, isclw = 0, ischg = 0;
  int32_t msc4mi = 0, msc4ma = 0, mdc4mi = 0, mdc4ma = 0, mscmax = 0, mdcmax = 0;
  real awg[8] = {0, 0, 0, 0, 0, 0, 0, 0};              // WWAWG(1..8)
  real snlc1 = 0, dal1 = 0, dal2 = 0, dal3 = 0;
  real fachfr = 0;                                      // 1. / XIS**PWTAIL(1) (swancom1.ftn:7601), host powf
  real pquad2 = 0, snlcs1 = 0, snlcs2 = 0, snlcs3 = 0;  // PQUAD(2..5)
  real jacobi = 0;                                      // 2. * PI (runtime product, swancom4.ftn:1427)
  int32_t mutant = 0;                                   // validation-only (kMutants=true): 1 = DIA lambda sign flip
};

// Compact layout descriptors for one prepared SWSNL2 task in a bounded worker slot.
struct Snl2CompactGeom {
  int32_t maxd = 0;
  int32_t ue_rows = 0, ue_w = 0;
  int32_t sa_row0 = 0, sa_rows = 0, sa_w = 0;
  int64_t off_sa1 = 0, off_sa2 = 0, total = 0;
};

SWG_FN Snl2CompactGeom snl2_compact_geom(const Snl2Const& q, int32_t mdc) {
  Snl2CompactGeom g;
  g.maxd = q.idm1 > q.idp1 ? q.idm1 : q.idp1;
  g.ue_rows = q.ishgh - q.islow + 1;
  g.ue_w = mdc + 4 * g.maxd;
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

SWG_FN int64_t snl2_compact_scratch_reals(const Snl2Const& q, int32_t mdc) {
  return snl2_compact_geom(q, mdc).total;
}

// Legacy upper-bound scratch size (3 x MSCMAX x MDCMAX) kept for existing V0 harnesses; always >= compact.
SWG_FN int64_t snl2_scratch_reals(const Snl2Const& q) {
  return 3 * static_cast<int64_t>(q.mscmax) * q.mdcmax;
}

// SWAN 41.51 swancom1.ftn:7594 Ursell call predicate for quadruplets.
SWG_FN bool snl2_ursell_active(real ursell, real ptriad3) { return ursell < ptriad3; }

// Prepared compact SA1/SA2 view for per-bin SFNL evaluation.
struct Snl2Prepared {
  const real* sa1 = nullptr;
  const real* sa2 = nullptr;
  int32_t sa_row0 = 0, sa_w = 0, sa_c0 = 0;
  int32_t idp = 0, idp1 = 0;
  bool active = false;
};

// Phase A of SWSNL2 (SWAN 41.51 swancom4.ftn:502 RANGE4 + :1367-1525 UE, SA1, SA2) in compact slot storage.
// Checks RANGE4 bounds, PERCIR, negative MOD argument, and compact width invariants (fail closed).
// Caller supplies scratch of at least snl2_compact_scratch_reals(q, mdc) reals.
template <bool kMutants = false, class Lane, class Ac2At>
SWG_FN uint32_t snl2_prepare_compact(Lane& lane, const Snl2Const& q, int32_t mdc, int32_t msc, Ac2At ac2_at, const real* spcsig,
                                     const real* af11, real dep, real kmespc, int32_t iddlow, int32_t iddtop, real* scratch,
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

  real* const ue = scratch;
  real* const sa1 = scratch + cg.off_sa1;
  real* const sa2 = scratch + cg.off_sa2;
  const int32_t ue_w = cg.ue_w, islow = q.islow, ishgh = q.ishgh;
  const int32_t sa_w = cg.sa_w, sa_row0 = cg.sa_row0;

  // swancom4.ftn:1415-1419 CONS (strict expf in every profile, NUMERIC §6.4)
  const real x = gt_sel(real(0.75) * dep * kmespc, real(0.5));  // MAX(0.75*DEP2*KMESPC, 0.5)
  const real x2 = gt_sel(q.snlcs3 * x, real(-1.e15));           // MAX(-1.E15, SNLCS3*X)
  const real cons = q.snlc1 * (real(1) + q.snlcs1 / x * (real(1) - q.snlcs2 * x) * math::strict::expf(x2));
  const real jacobi = q.jacobi;

  // swancom4.ftn:1404, 1452-1457 UE(IS,IDDUM) = AC2(ID,IS)*SPCSIG(IS)*JACOBI; rows IS < 1 zeroed
  const int32_t n1 = (msc - islow + 1) * ue_n;
  lane.for_bins(n1, [=](int32_t i) {
    const int32_t r = i / ue_n;
    const int32_t cc = i - r * ue_n;
    const int32_t is = islow + r;
    real val = real(0);
    if (is >= 1) {
      const int32_t iddum = ue_c0 + cc;
      const int32_t id0 = (iddum - 1 + mdc) % mdc;  // non-negative proven by ue_c0 - 1 + mdc >= 0
      val = ac2_at(id0, is - 1) * spcsig[is - 1] * jacobi;
    }
    ue[static_cast<int64_t>(r) * ue_w + cc] = val;
  });
  lane.barrier();

  // swancom4.ftn:1461-1465 UE(IS,ID) = UE(IS-1,ID) * FACHFR, IS = MSC+1..ISHGH (sequential in IS per column)
  const real fachfr = q.fachfr;
  lane.for_bins(ue_n, [=](int32_t cc) {
    for (int32_t is = msc + 1; is <= ishgh; ++is)
      ue[static_cast<int64_t>(is - islow) * ue_w + cc] = ue[static_cast<int64_t>(is - 1 - islow) * ue_w + cc] * fachfr;
  });
  lane.barrier();

  // swancom4.ftn:1469-1510 SA1 / SA2 (rows sa_row0..0 zeroed, rows 1..ischg evaluated)
  const int32_t isp = q.isp, isp1 = q.isp1, ism = q.ism, ism1 = q.ism1;
  int32_t idp = q.idp, idp1 = q.idp1;
  if constexpr (kMutants) {
    // validation-only mutant: swaps the + and - lambda directions of the DIA quadruplet
    if (q.mutant == 1) {
      idp = -q.idp;
      idp1 = -q.idp1;
    }
  }
  const int32_t idm = q.idm, idm1 = q.idm1;
  const real a1 = q.awg[0], a2 = q.awg[1], a3 = q.awg[2], a4 = q.awg[3];
  const real a5 = q.awg[4], a6 = q.awg[5], a7 = q.awg[6], a8 = q.awg[7];
  const int32_t nsa = cg.sa_rows * sa_n;
  lane.for_bins(nsa, [=](int32_t i) {
    const int32_t r = i / sa_n;
    const int32_t cc = i - r * sa_n;
    const int32_t is = sa_row0 + r;
    const int32_t id = sa_c0 + cc;
    real s1 = real(0), s2 = real(0);
    if (is >= 1) {
      auto U = [=](int32_t rr, int32_t col) -> real { return ue[static_cast<int64_t>(rr - islow) * ue_w + (col - ue_c0)]; };
      const real e00 = U(is, id);
      const real ep1 = a1 * U(is + isp1, id + idp1) + a2 * U(is + isp1, id + idp) + a3 * U(is + isp, id + idp1) + a4 * U(is + isp, id + idp);
      const real em1 = a5 * U(is + ism1, id - idm1) + a6 * U(is + ism1, id - idm) + a7 * U(is + ism, id - idm1) + a8 * U(is + ism, id - idm);
      const real ep2 = a1 * U(is + isp1, id - idp1) + a2 * U(is + isp1, id - idp) + a3 * U(is + isp, id - idp1) + a4 * U(is + isp, id - idp);
      const real em2 = a5 * U(is + ism1, id + idm1) + a6 * U(is + ism1, id + idm) + a7 * U(is + ism, id + idm1) + a8 * U(is + ism, id + idm);
      const real factor = cons * af11[is - q.msc4mi] * e00;
      const real sa1a = e00 * (ep1 * q.dal1 + em1 * q.dal2) * q.pquad2;
      const real sa1b = sa1a - ep1 * em1 * q.dal3 * q.pquad2;
      const real sa2a = e00 * (ep2 * q.dal1 + em2 * q.dal2) * q.pquad2;
      const real sa2b = sa2a - ep2 * em2 * q.dal3 * q.pquad2;
      s1 = factor * sa1b;
      s2 = factor * sa2b;
    }
    sa1[static_cast<int64_t>(r) * sa_w + cc] = s1;
    sa2[static_cast<int64_t>(r) * sa_w + cc] = s2;
  });
  lane.barrier();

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
SWG_FN void snl2_bin(const Snl2Const& q, const Snl2Prepared& p, int32_t I, int32_t J, real spcsig_i, real ac2_val, real& imatra,
                     real& imatda, real& redc0_q, real& redc1_q, bool* floor_hit = nullptr) {
  auto S1 = [&](int32_t r, int32_t col) -> real { return p.sa1[static_cast<int64_t>(r - p.sa_row0) * p.sa_w + (col - p.sa_c0)]; };
  auto S2 = [&](int32_t r, int32_t col) -> real { return p.sa2[static_cast<int64_t>(r - p.sa_row0) * p.sa_w + (col - p.sa_c0)]; };
  const real sfnl = -real(2) * (S1(I, J) + S2(I, J)) + q.awg[0] * (S1(I - q.isp1, J - p.idp1) + S2(I - q.isp1, J + p.idp1)) +
                    q.awg[1] * (S1(I - q.isp1, J - p.idp) + S2(I - q.isp1, J + p.idp)) +
                    q.awg[2] * (S1(I - q.isp, J - p.idp1) + S2(I - q.isp, J + p.idp1)) +
                    q.awg[3] * (S1(I - q.isp, J - p.idp) + S2(I - q.isp, J + p.idp)) +
                    q.awg[4] * (S1(I - q.ism1, J + q.idm1) + S2(I - q.ism1, J - q.idm1)) +
                    q.awg[5] * (S1(I - q.ism1, J + q.idm) + S2(I - q.ism1, J - q.idm)) +
                    q.awg[6] * (S1(I - q.ism, J + q.idm1) + S2(I - q.ism, J - q.idm1)) +
                    q.awg[7] * (S1(I - q.ism, J + q.idm) + S2(I - q.ism, J - q.idm));
  const real sigpi = spcsig_i * q.jacobi;
  if (sfnl > real(0)) {
    const real dq = sfnl / sigpi;
    imatra = imatra + dq;
    redc0_q = redc0_q + dq;
  } else {
    const real x = ac2_val * sigpi;
    if (floor_hit && x < real(1.e-18)) *floor_hit = true;
    const real dq = sfnl / gt_sel(x, real(1.e-18));  // MAX(1.E-18, AC2*SIGPI)
    imatda = imatda - dq;
    redc1_q = redc1_q + dq;
  }
}

// Helper: recover J = IDDUM in [idcmin_i, idcmax_i] for a 0-based direction index id0 in [0, mdc-1].
// Returns true and sets *j_out if id0 belongs to the sector of this frequency.
SWG_FN bool snl2_sector_j(int32_t id0, int32_t idcmin_i, int32_t idcmax_i, int32_t mdc, int32_t* j_out) {
  const int32_t id1 = id0 + 1;
  if (id1 >= idcmin_i && id1 <= idcmax_i) {
    *j_out = id1;
    return true;
  }
  if (id1 - mdc >= idcmin_i && id1 - mdc <= idcmax_i) {
    *j_out = id1 - mdc;
    return true;
  }
  if (id1 + mdc >= idcmin_i && id1 + mdc <= idcmax_i) {
    *j_out = id1 + mdc;
    return true;
  }
  return false;
}

// Standalone SWSNL2 entry point (delegates to the single consolidated DIA body above).
// Compatible with existing V0 harnesses (nl_v0); optionally writes REDC0/1(:,:,1) when non-null.
template <class Lane, bool kMutants = true>
SWG_FN uint32_t snl2_point(Lane& lane, const Snl2Const& q, int32_t mdc, int32_t msc, const real* ac2, const real* spcsig,
                           const real* af11, real dep, real kmespc, int32_t iddlow, int32_t iddtop, int32_t isstop,
                           const int32_t* idcmin, const int32_t* idcmax, real* scratch, real* imatra, real* imatda,
                           real* redc0 = nullptr, real* redc1 = nullptr) {
  auto ac2_at = [=](int32_t id0, int32_t is0) -> real { return ac2[id0 + static_cast<int64_t>(mdc) * is0]; };
  Snl2Prepared prep;
  const uint32_t ev = snl2_prepare_compact<kMutants>(lane, q, mdc, msc, ac2_at, spcsig, af11, dep, kmespc, iddlow, iddtop, scratch, &prep);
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
    const int32_t id = (j - 1 + mdc) % mdc + 1;
    const int64_t b = (id - 1) + static_cast<int64_t>(mdc) * (i - 1);
    real r0 = redc0 ? redc0[b] : real(0);
    real r1 = redc1 ? redc1[b] : real(0);
    snl2_bin(q, prep, i, j, spcsig[i - 1], ac2[b], imatra[b], imatda[b], r0, r1);
    if (redc0) redc0[b] = r0;
    if (redc1) redc1[b] = r1;
  });
  lane.barrier();
  return ev;
}

}  // namespace swg
