// Host side of the coastal slice (lane m1b-coastal-core). Compiled with -ffp-contract=off in every
// profile (cmake/coastal_targets.cmake): the run tables are part of the strict result.
#include "point/coastal_case.h"

#include <cmath>
#include <cstring>

#include "abi/swg.h"

namespace swg {
namespace {

struct CReader {
  const EntrySource& src;
  std::string* err;
  bool ok = true;
  bool fail(const std::string& m) {
    if (ok && err) *err = "coastal input: " + m;
    ok = false;
    return false;
  }
  bool geti(const char* name, int32_t* v, bool required = true) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p || !entry_extent(m, &count, &bytes, nullptr) || count != 1 || (m.dtype != SWG_I32 && m.dtype != SWG_LOGICAL)) {
      if (required) fail(std::string("missing integer ") + name);
      return false;
    }
    std::memcpy(v, p, 4);
    return true;
  }
  // rank-1 REAL array with lower bound 1 and at least `need` elements, all finite
  bool vec(const char* name, size_t need, std::vector<float>* out) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    if (!p) return fail(std::string("missing array ") + name);
    uint64_t count = 0, bytes = 0;
    if (!entry_extent(m, &count, &bytes, nullptr) || m.dtype != SWG_F32 || m.rank != 1 || m.lbound[0] != 1 || count < need)
      return fail(std::string("malformed array ") + name);
    const float* f = static_cast<const float*>(p);
    out->assign(f, f + count);
    for (size_t i = 0; i < out->size(); ++i)
      if (!std::isfinite((*out)[i])) return fail(std::string("non-finite ") + name + "(" + std::to_string(i + 1) + ")");
    return true;
  }
};

// ADDDIS targets in statement order (swancom5.ftn:5130-5150)
const char* const kStmtCols[kCNumStmt] = {"JDSXW", "JDSXS", "JDSXB", "JDSXL", "JDSXV", "JDSXT", "JDSXM", "JDSXI", "JDISS", "JGSXW", "JGENR",
                                          "JRSXQ", "JRSXT", "JRSXB", "JRSXC", "JREDS", "JTSXG", "JTSXT", "JTSXS", "JTRAN", "JRADS"};

// gfortran powi chain for the constant exponent 11 (verified in the oracle disassembly):
// x2 = x*x ; x3 = x2*x ; x6 = x3*x3 ; x5 = x3*x2 ; x11 = x5*x6
float powi11(float x) {
  const float x2 = x * x;
  const float x3 = x2 * x;
  const float x6 = x3 * x3;
  const float x5 = x3 * x2;
  return x5 * x6;
}

}  // namespace

bool load_cinput(const EntrySource& src, CInput* out, std::string* err) {
  CInput in;
  if (!load_tinput(src, &in.t, err)) return false;
  CReader r{src, err};
  r.vec("PBOT", 3, &in.pbot);
  r.vec("PSURF", 2, &in.psurf);
  r.vec("PQUAD", 5, &in.pquad);
  r.vec("PTRIAD", 3, &in.ptriad);
  r.geti("IFRSRF", &in.ifrsrf, false);
  r.geti("IDISRF", &in.idisrf, false);
  r.geti("VARFR", &in.varfr, false);
  for (int k = 0; k < kCNumStmt; ++k) r.geti(kStmtCols[k], &in.jstmt[k]);
  r.geti("JLEAK", &in.jleak);
  if (!r.ok) return false;
  for (int k = 0; k < kCNumStmt; ++k)
    if (in.jstmt[k] < 1 || in.jstmt[k] > in.t.mcmvar) return r.fail(std::string(kStmtCols[k]) + " outside 1..MCMVAR");
  if (in.jleak < 1 || in.jleak > in.t.mcmvar) return r.fail("JLEAK outside 1..MCMVAR");
  *out = std::move(in);
  return true;
}

bool coastal_admissible(const CInput& ci, std::string* why) {
  auto no = [&](const std::string& m) {
    if (why) *why = "coastal slice: " + m;
    return false;
  };
  const TInput& in = ci.t;
  auto P = [&](int n) { return in.pnums[static_cast<size_t>(n - 1)]; };
  if (in.ibot != 0 && in.ibot != 1) return no("IBOT /= 0, 1 (only the JONSWAP friction has a fixture)");
  if (in.isurf != 0 && in.isurf != 1) return no("ISURF /= 0, 1 (only constant-gamma Battjes-Janssen breaking has a fixture)");
  if (in.iquad != 0 && in.iquad != 2) return no("IQUAD /= 0, 2 (only the semi-implicit DIA has a fixture)");
  if (in.ibot == 0 && in.isurf == 0 && in.iquad == 0) return no("no coastal source term is active (transport slice)");
  if (in.iwind != 0 || in.iwcap != 0 || in.itriad != 0) return no("wind, whitecapping or triads are active");
  if (in.nstatc != 0) return no("nonstationary run (the coastal slice has stationary fixtures only)");
  if (in.isurf == 1) {
    if (ci.ifrsrf != 0) return no("IFRSRF /= 0 (frequency-dependent breaking) or not exported by the host");
    if (ci.idisrf != 0) return no("IDISRF /= 0 (directional breaking, KTETA /= 1) or not exported by the host");
    if (!(ci.psurf[1] > 0.f)) return no("PSURF(2) <= 0");
  }
  if (in.ibot == 1 && ci.varfr != 0) return no("VARFR (variable friction) or not exported by the host");
  if (in.iquad == 2 && !(0.f < ci.ptriad[2])) return no("PTRIAD(3) <= 0: SWSNL2 is not called (URSELL = 0 is not below it)");
  if (in.iquad == 2 && in.msc < 4) return no("MSC < 4 (FAC4WW frequency ratio)");
  if (in.isurf == 0 && in.out_qb != 0) return no("an output request reads QB with ISURF = 0 (oracle quirk Q1), or the host did not report the requests");
  if (P(20) < 100.f && in.isurf == 0) return no("action limiter with ISURF = 0 reads QB (oracle quirk Q1)");
  // every transport condition, on this input with the coastal options masked
  TInput m = in;
  m.ibot = 0;
  m.isurf = 0;
  m.iquad = 0;
  m.ladds = 0;
  m.out_qb = 0;
  m.pnums[19] = 1000.f;
  if (!transport_admissible(m, why)) return false;
  if (in.isurf == 1) {
    const float* q = in.col(in.jqb);
    for (int32_t k = 0; k < in.mcgrd; ++k)
      if (!std::isfinite(q[k])) return no("non-finite COMPDA(:,JQB)");
  }
  // ADDDIS targets: never a column the solve reads or owns (JDP*, JHS, JUBOT, JURSEL, JBIPH, JDHS, JDTM, JQB)
  if (in.ladds) {
    for (int k = 0; k <= kCNumStmt; ++k) {
      const int32_t j = k < kCNumStmt ? ci.jstmt[k] : ci.jleak;
      for (int32_t f : {in.jdp1, in.jdp2, in.jhs, in.jubot, in.jursel, in.jbiph, in.jdhs, in.jdtm, in.jqb})
        if (j == f) return no("an ADDDIS column aliases a column the solve reads or owns");
      bool zeroed = false;
      for (int32_t z : in.zero_cols) zeroed = zeroed || z == j;
      if (!zeroed) return no("an ADDDIS column is not cleared per iteration");
    }
  }
  return true;
}

bool coastal_fac4ww(const CInput& ci, CParams* cp, std::vector<real>* af11, std::string* err) {
  const TInput& in = ci.t;
  const int32_t msc = in.msc, mdc = in.mdc;
  const float* sig = in.spcsig;
  const float pq1 = ci.pquad[0];
  // SWAN 41.51 swancom4.ftn:237-454 FAC4WW
  const int32_t msc2 = static_cast<int32_t>(static_cast<float>(msc) / 2.0f);
  const int32_t msc1 = msc2 - 1;
  if (msc1 < 1) {
    if (err) *err = "coastal tables: FAC4WW needs MSC >= 4";
    return false;
  }
  const float xis = sig[msc2 - 1] / sig[msc1 - 1];
  const float g2 = in.grav * in.grav;
  const float snlc1 = 1.f / (g2 * g2);  // 1./GRAV**4
  const float lamm = 1.f - pq1, lamp = pq1 + 1.f;
  const float lamm2 = lamm * lamm, lamp2 = lamp * lamp;  // (1-PQUAD(1))**2, (1+PQUAD(1))**2
  const float lamm4 = lamm2 * lamm2, lamp4 = lamp2 * lamp2;
  const float delth3 = std::acos((lamm4 + 4.f - lamp4) / (4.f * lamm2));
  const float aux1 = std::sin(delth3);
  const float delth4 = std::asin(-(aux1 * lamm2 / lamp2));
  const float dal1 = 1.f / lamp4;  // 1./(1.+PQUAD(1))**4
  const float dal2 = 1.f / lamm4;
  const float dal3 = 2.f * dal1 * dal2;
  const float cidp = std::fabs(delth4 / in.ddir);
  const int32_t idp = static_cast<int32_t>(cidp), idp1 = idp + 1;
  const float widp = cidp - static_cast<float>(idp), widp1 = 1.f - widp;
  const float cidm = std::fabs(delth3 / in.ddir);
  const int32_t idm = static_cast<int32_t>(cidm), idm1 = idm + 1;
  const float widm = cidm - static_cast<float>(idm), widm1 = 1.f - widm;
  const float xisln = std::log(xis);
  const int32_t isp = static_cast<int32_t>(std::log(lamp) / xisln), isp1 = isp + 1;
  const float pisp = __builtin_powif(xis, isp), pisp1 = __builtin_powif(xis, isp1);  // XIS**ISP: __powisf2
  const float wisp = (lamp - pisp) / (pisp1 - pisp), wisp1 = 1.f - wisp;
  const int32_t ism = static_cast<int32_t>(std::log(lamm) / xisln), ism1 = ism - 1;
  const float pism = __builtin_powif(xis, ism), pism1 = __builtin_powif(xis, ism1);
  const float wism = (pism - lamm) / (pism - pism1), wism1 = 1.f - wism;
  const int32_t islow = 1 + ism1, ishgh = msc + isp1 - ism1, ischg = msc - ism1;
  const int32_t maxd = idm1 > idp1 ? idm1 : idp1;
  if (!(std::isfinite(xis) && std::isfinite(delth3) && std::isfinite(delth4) && std::isfinite(wisp) && std::isfinite(wism)) || isp < 0 || ism > 0 ||
      maxd >= mdc || islow > 1 || ishgh < msc || ischg < msc) {
    if (err) *err = "coastal tables: FAC4WW constants outside the covered shape (non-finite or unexpected index range)";
    return false;
  }
  cp->snlc1 = snlc1;
  cp->dal1 = dal1;
  cp->dal2 = dal2;
  cp->dal3 = dal3;
  cp->awg[0] = widp * wisp;
  cp->awg[1] = widp1 * wisp;
  cp->awg[2] = widp * wisp1;
  cp->awg[3] = widp1 * wisp1;
  cp->awg[4] = widm * wism;
  cp->awg[5] = widm1 * wism;
  cp->awg[6] = widm * wism1;
  cp->awg[7] = widm1 * wism1;
  cp->idp = idp;
  cp->idp1 = idp1;
  cp->idm = idm;
  cp->idm1 = idm1;
  cp->isp = isp;
  cp->isp1 = isp1;
  cp->ism = ism;
  cp->ism1 = ism1;
  cp->islow = islow;
  cp->ishgh = ishgh;
  cp->ischg = ischg;
  cp->maxd = maxd;
  // AF11(IS) = (SPCSIG(IS)/(2.*PI))**11, IS = 1..MSC; FREQ = FREQ*XIS ; AF11(IS) = FREQ**11 above MSC (:441-452)
  const float twopi = 2.f * in.pi;
  af11->assign(static_cast<size_t>(ischg), 0.f);
  for (int32_t is = 1; is <= msc; ++is) (*af11)[static_cast<size_t>(is - 1)] = powi11(sig[is - 1] / twopi);
  float freq = sig[msc - 1] / twopi;
  for (int32_t is = msc + 1; is <= ischg; ++is) {
    freq = freq * xis;
    (*af11)[static_cast<size_t>(is - 1)] = powi11(freq);
  }
  // SOURCE (swancom1.ftn:7602): FACHFR = 1. / XIS ** PWTAIL(1) (real exponent: libm powf)
  cp->fachfr = 1.f / std::pow(xis, in.pwtail[0]);
  cp->jacobi = 2.f * in.pi;  // SWSNL2 :1413 JACOBI = 2. * PI
  cp->pq2 = ci.pquad[1];
  cp->snlcs1 = ci.pquad[2];
  cp->snlcs2 = ci.pquad[3];
  cp->snlcs3 = ci.pquad[4];
  if (!std::isfinite(cp->fachfr)) {
    if (err) *err = "coastal tables: non-finite FACHFR";
    return false;
  }
  for (float a : *af11)
    if (!std::isfinite(a)) {
      if (err) *err = "coastal tables: non-finite AF11";
      return false;
    }
  return true;
}

bool build_coastal_tables(const CInput& ci, const TTables& tab, CTables* out, std::string* err) {
  const TInput& in = ci.t;
  auto bad = [&](const std::string& m) {
    if (err) *err = "coastal tables: " + m;
    return false;
  };
  CTables t;
  CParams& cp = t.cp;
  const int32_t msc = in.msc, mdc = in.mdc, np = in.mcgrd;
  cp.ibot = in.ibot;
  cp.isurf = in.isurf;
  cp.snl2 = (in.iquad == 2 && 0.f < ci.ptriad[2]) ? 1 : 0;  // swancom1.ftn:7594 IF (URSELL(K) < PTRIAD(3)), URSELL = 0
  cp.limiter = (in.pnums[19] < 100.f && msc > 3) ? 1 : 0;   // swancom1.ftn:3786 + PHILIM IF (MSC > 3)
  cp.ladds = in.ladds ? 1 : 0;
  cp.psurf1 = ci.psurf[0];
  cp.psurf2 = ci.psurf[1];
  cp.pi = in.pi;
  cp.kteta = 1.f;  // BRKPAR swancom2.ftn:3328 (IDISRF = 0)
  cp.pn20 = in.pnums[19];
  cp.pn28 = in.pnums[27];
  cp.pwtail5 = in.pwtail[4];
  cp.pwtail7 = in.pwtail[6];
  if (cp.snl2 && !coastal_fac4ww(ci, &cp, &t.af11, err)) return false;
  if (in.iquad == 2 && !cp.snl2) return bad("IQUAD = 2 without the SWSNL2 call has no fixture");

  // xslots: the distinct ADDDIS target columns (statement order, then JLEAK)
  if (cp.ladds) {
    auto slot_of = [&](int32_t j) {
      for (size_t i = 0; i < t.xcol_j.size(); ++i)
        if (t.xcol_j[i] == j) return static_cast<int32_t>(i);
      t.xcol_j.push_back(j);
      return static_cast<int32_t>(t.xcol_j.size() - 1);
    };
    for (int k = 0; k < kCNumStmt; ++k) cp.stmt_slot[k] = slot_of(ci.jstmt[k]);
    cp.leak_slot = slot_of(ci.jleak);
    cp.pbot_slot = -1;
    for (size_t i = 0; i < t.xcol_j.size(); ++i)
      if (t.xcol_j[i] == in.jpbot) cp.pbot_slot = static_cast<int32_t>(i);
    cp.nx = static_cast<int32_t>(t.xcol_j.size());
  }

  // SWSNL2 compact array geometry and the per-task conditions (RANGE4 bounds, MOD arguments)
  if (cp.snl2) {
    cp.ue_rows = cp.ishgh - cp.islow + 1;
    cp.ue_w = mdc + 4 * cp.maxd;
    cp.sa_row0 = 1 - cp.isp1;
    cp.sa_rows = cp.ischg - cp.sa_row0 + 1;
    cp.sa_w = mdc + 2 * cp.maxd;
    // MSC4MI..MSC4MA = ISLOW..ISHGH, MDC4MI..MDC4MA = 1-MDC-MAXD .. 2*MDC+MAXD (FAC4WW :285-292)
    const int32_t mdc4mi = 1 - mdc - cp.maxd, mdc4ma = mdc + mdc + cp.maxd;
    if (cp.sa_row0 < cp.islow) return bad("SA rows below MSC4MI");
    for (int s = 0; s < 4; ++s)
      for (const TTaskState& st : tab.level_state[s]) {
        if (st.flags & (kTDry | kTNoUpwind | kTNoBins)) continue;
        ++t.sector_tasks;
        const int32_t lo = st.idcmin, hi = st.idcmax;
        if (lo < 1 - mdc || hi > mdc || hi < lo || hi - lo + 1 > mdc) return bad("direction sector outside -MDC+1..MDC or wider than MDC");
        const bool percir = lo == 1 && hi == mdc;
        t.percir_tasks += percir ? 1 : 0;
        // SWSNL2 PERCIR (swancom4.ftn:1473-1483: full-circle sweep sector, reachable with currents / 1-D only):
        // no oracle fixture witnesses it, so the coastal slice refuses it (Fortran path)
        if (percir) return bad("full-circle sweep sector (SWSNL2 PERCIR) has no fixture");
        const int32_t idlow = lo - cp.maxd, idhgh = hi + cp.maxd;  // RANGE4 (IQUAD = 2)
        if (idlow < mdc4mi || idhgh > mdc4ma) return bad("RANGE4 bounds error (SWAN prints an error line) has no fixture");
        const int32_t iiid = percir ? 0 : cp.maxd;
        if (idlow - iiid - 1 + mdc < 0) return bad("negative MOD argument in SWSNL2");
        if ((idhgh + iiid) - (idlow - iiid) + 1 > cp.ue_w) return bad("UE columns exceed the compact width");
        if (idhgh - idlow + 1 > cp.sa_w) return bad("SA columns exceed the compact width");
        if (percir && idhgh - mdc > cp.maxd) return bad("PERCIR copy beyond MAXD");
      }
  }
  cp.ws = coastal_ws(mdc, msc, cp.ue_rows, cp.ue_w, cp.sa_rows, cp.sa_w);
  t.ws_reals = cp.ws.total;

  // DEP2 and the SBOT factors (swancom2.ftn:333, 517-523): FACB = CFBOT * (SPCSIG / SINH(KD))**2 for KD < 10
  const float* dep2 = in.col(in.jdp2);
  t.dep2.assign(dep2, dep2 + np);
  if (cp.ibot == 1) {
    const float cfbot = ci.pbot[2] / (in.grav * in.grav);
    t.sbot.assign(static_cast<size_t>(np) * static_cast<size_t>(msc), SbotEntry{0.f, 0});
    for (int32_t k = 0; k < np; ++k) {
      if (!(dep2[k] > in.depmin) || !(dep2[k] > 0.f)) continue;
      for (int32_t is = 0; is < msc; ++is) {
        const float kd = tab.kwave[static_cast<size_t>(k) * static_cast<size_t>(msc) + static_cast<size_t>(is)] * dep2[k];
        if (kd < 10.f) {
          const float q = in.spcsig[is] / std::sinh(kd);
          SbotEntry& e = t.sbot[static_cast<size_t>(k) * static_cast<size_t>(msc) + static_cast<size_t>(is)];
          e.facb = cfbot * (q * q);
          e.on = 1;
          if (!std::isfinite(e.facb)) return bad("non-finite SBOT factor");
          ++t.sbot_on;
        }
      }
    }
  }
  *out = std::move(t);
  return true;
}

std::string coastal_uncovered_events(const unsigned long long cnt[kCNumCounters]) {
  std::string s;
  for (int32_t i = 0; i < kCNumUncovered; ++i)
    if (cnt[kCUncovered[i]] != 0)
      s += (s.empty() ? "" : ", ") + std::string(coastal_counter_name(kCUncovered[i])) + ": " + std::to_string(cnt[kCUncovered[i]]);
  return s;
}

}  // namespace swg
