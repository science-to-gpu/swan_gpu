// Host side of the unified M1-POS / M1-POS+ slice (lane m1b-m1pos-integrate).
// Compiled with -ffp-contract=off in BOTH strict and prod profiles (cmake/m1pos_targets.cmake):
// frozen host tables are part of the strict reference.
#include "point/m1pos_case.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>

#include "abi/hooks.h"
#include "abi/swg.h"
#include "abi/swg_xnl_mode.h"
#include "math/frozen_tables.h"
#include "math/strict.h"
#include "phys/conv_reduce.h"
#include "phys/m1pos_fast.h"
#include "phys/spherical.h"
#include "phys/swind.h"
#include "phys/transport_prep.h"
#include "phys/workspace.h"

namespace swg {
namespace {

struct M1Reader {
  const EntrySource& src;
  std::string* err;
  bool ok = true;
  bool fail(const std::string& m) {
    if (ok && err) *err = "m1pos input: " + m;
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
  bool getf(const char* name, float* v, bool required = true) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p || !entry_extent(m, &count, &bytes, nullptr) || count != 1 || m.dtype != SWG_F32) {
      if (required) fail(std::string("missing real ") + name);
      return false;
    }
    std::memcpy(v, p, 4);
    if (!std::isfinite(*v)) return fail(std::string("non-finite real ") + name);
    return true;
  }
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

const char* const kM1TargetNames[kM1NumTargets] = {
    "JUSTAR", "JLEAK", "JDSXW", "JDSXS", "JDSXB", "JDSXL", "JDSXV", "JDSXT", "JDSXM", "JDSXI", "JDISS", "JGSXW",
    "JGENR",  "JRSXQ", "JRSXT", "JRSXB", "JRSXC", "JREDS", "JTSXG", "JTSXT", "JTSXS", "JTRAN", "JRADS",
};

// gfortran powi chains (verified in oracle disassembly)
float powi11(float x) {
  const float x2 = x * x;
  const float x3 = x2 * x;
  const float x6 = x3 * x3;
  const float x5 = x3 * x2;
  return x5 * x6;
}
float powi4(float x) {
  const float x2 = x * x;
  return x2 * x2;
}
float powi3(float x) { return x * (x * x); }
float log_const(float c) { return static_cast<float>(std::log(static_cast<double>(c))); }
float maxs(float a, float b) { return a > b ? a : b; }

// SWAN 41.51 swancom4.ftn:2999 TCOEF (ITRIAD = 1)
void m1_tcoef(int32_t itrf, float grav, float w1, float w2, float w12, float k1, float k2, float k12, float dep, float* r, float* s) {
  *r = 0.f;
  *s = 1.f;
  if (!(w1 != 0.f) || !(k1 != 0.f)) return;
  const float dep_2 = dep * dep;
  const float dep_3 = powi3(dep);
  const float b = 1.f / 15.f;
  const float b2 = 2.f * b;
  const float b3 = b + 1.f / 3.f;
  if (itrf == 1) {
    *r = 0.75f * w1;
    *s = -dep * std::sqrt(grav * dep);
  } else if (itrf == 2) {
    const float p = std::copysign(maxs(std::fabs(k2 * k12), 1.e-20f), k2 * k12);
    const float kk = k2 + k12;
    *r = (0.5f + ((w2 * w12) / (grav * dep * p))) * (kk * kk);
    *s = (-2.f / grav) * ((grav * dep * k1) + (b2 * grav * dep_3 * powi3(k1)) - (b3 * dep_2 * k1 * (w1 * w1)));
  } else if (itrf == 3 || itrf == 4) {
    const float klm = k2 + k12;
    const float wlm2 = grav * klm * std::tanh(klm * dep);
    const float fac1 = std::fabs(klm) * dep * (std::fabs(klm) / std::fabs(k1));
    float fac2 = std::exp(-std::pow(fac1 / 5.5f, 0.4f));
    if (itrf == 3) fac2 = 1.f;
    const float p = std::copysign(maxs(std::fabs(w2 * w12), 1.e-20f), w2 * w12);
    *r = -(0.5f * fac2 * grav / p * (wlm2 * k2 * k12 + w1 * klm * (k2 * w12 + k12 * w2))) - 0.5f * fac2 * wlm2 / grav * (w2 * w12 - w1 * w1);
    *s = (w1 * w1 - wlm2) / (k1 - klm);
  }
}

}  // namespace

const char* const* m1pos_target_names() { return kM1TargetNames; }

const std::vector<const char*>& m1pos_state_map_names() {
  static const std::vector<const char*> kNames = {
      "MCGRD",  "MCMVAR", "MDC",    "MSC",    "JHS",    "JUBOT",  "JPBOT",  "JQB",    "JURSEL", "JBIPH",
      "JDHS",   "JDTM",   "JDP1",   "JDP2",   "JWX2",   "JWY2",   "JUSTAR", "JLEAK",  "JDSXW",  "JDSXS",
      "JDSXB",  "JDSXL",  "JDSXV",  "JDSXT",  "JDSXM",  "JDSXI",  "JDISS",  "JGSXW",  "JGENR",  "JRSXQ",
      "JRSXT",  "JRSXB",  "JRSXC",  "JREDS",  "JTSXG",  "JTSXT",  "JTSXS",  "JTRAN",  "JRADS",
  };
  return kNames;
}

bool load_m1pos_input(const EntrySource& src, M1PosInput* out, std::string* err) {
  M1PosInput in;
  if (!load_tinput(src, &in.t, err)) return false;
  M1Reader r{src, err};
  r.vec("PBOT", 3, &in.pbot);
  r.vec("PSURF", 2, &in.psurf);
  r.vec("PWIND", 40, &in.pwind);
  r.vec("PWCAP", 15, &in.pwcap);
  r.vec("PQUAD", 5, &in.pquad);
  r.vec("PTRIAD", 10, &in.ptriad);
  r.geti("IFRSRF", &in.ifrsrf, false);
  r.geti("IDISRF", &in.idisrf, false);
  r.geti("VARFR", &in.varfr, false);
  r.geti("IDRAG", &in.idrag);
  r.geti("IWCCUR", &in.iwccur);
  r.geti("VARWI", &in.varwi);
  r.geti("JWX2", &in.jwx2);
  r.geti("JWY2", &in.jwy2);
  r.geti("JAICE2", &in.jaice2);
  for (int32_t i = 0; i < kM1NumTargets; ++i) r.geti(kM1TargetNames[i], &in.jtgt[i]);
  r.getf("U10", &in.u10);
  r.getf("WDIC", &in.wdic);
  r.getf("ALPC", &in.alpc);
  r.getf("FRINTH", &in.frinth);
  r.getf("REARTH", &in.rearth);
  in.have_yoffs = r.getf("YOFFS", &in.yoffs, false);
  in.have_xoffs = r.getf("XOFFS", &in.xoffs, false);
  in.have_cdcap = r.getf("CDCAP", &in.cdcap, false);
  in.have_tcoll = r.geti("TCOLL", &in.tcoll, false);
  in.have_msc4d = r.geti("MSC4D", &in.msc4d, false);
  in.have_icewind = r.getf("ICEWIND", &in.icewind, false);
  in.have_bnaut = r.geti("BNAUT", &in.bnaut, false);
  in.have_nbspec = r.geti("NBSPEC", &in.nbspec, false);
  in.have_jfrc2 = r.geti("JFRC2", &in.jfrc2, false);
  in.have_jfrc3 = r.geti("JFRC3", &in.jfrc3, false);
  in.have_wavage = r.getf("WAVAGE", &in.wavage, false);
  in.have_xnl_iq_search = r.geti("XNL.IQ_SEARCH", &in.xnl_iq_search, false);
  in.have_xnl_cfg_present = r.geti("XNL.CFG_EXISTS", &in.xnl_cfg_present, false);
  if (!in.have_xnl_cfg_present) {
    in.have_xnl_cfg_present = r.geti("XNL.CFG_FOUND", &in.xnl_cfg_present, false);
  }
  if (!r.ok) return false;
  for (int32_t i = 0; i < kM1NumTargets; ++i)
    if (in.jtgt[i] < 1 || in.jtgt[i] > in.t.mcmvar) return r.fail(std::string(kM1TargetNames[i]) + " outside 1..MCMVAR");
  *out = std::move(in);
  return true;
}

bool m1pos_supported(const M1PosInput& in, std::string* why) {
  auto no = [&](const std::string& m) {
    if (why) *why = "m1pos: " + m;
    return false;
  };
  const TInput& t = in.t;
  auto P = [&](int n) { return t.pnums[static_cast<size_t>(n - 1)]; };

  // Transport base checks with every M1b + SP-B option masked (fail closed on anything else!)
  {
    TInput tt = t;
    if (tt.itest == 0 || tt.itest == 1) tt.itest = 1;  // Canairy decks have ITEST=0; Haringvliet has ITEST=1
    tt.nstatc = 0;
    tt.icond = 0;
    tt.dyndep = 0;
    if (tt.propsc == 3) tt.propsc = 1;
    tt.kspher = 0;
    tt.ibot = 0;
    tt.isurf = 0;
    tt.iwind = 0;
    tt.iwcap = 0;
    tt.iquad = 0;
    tt.itriad = 0;
    tt.ladds = 0;
    tt.out_qb = 0;
    tt.pnums[19] = 1000.f;  // PNUMS(20): PHILIM checked below
    tt.pnums[29] = 0.f;     // PNUMS(30): under-relaxation ALFA checked below
    std::string tw;
    if (!transport_admissible(tt, &tw)) return no(tw);
  }

  // Nonstationary (NSTATC=1), hotstart (ICOND=4), dynamic depth (DYNDEP=1 + ITFRE=1), S&L (PROPSC=3) checks
  if (t.nstatc != 0 && t.nstatc != 1) return no("NSTATC not in {0, 1}");
  if (t.icond < 0 || t.icond > 4) return no("ICOND not in {0, 1, 2, 3, 4}");
  if (t.dyndep != 0 && t.dyndep != 1) return no("DYNDEP not in {0, 1}");
  if (t.propsc < 1 || t.propsc > 3) return no("PROPSC not in {1, 2, 3}");
  if (t.propsc == 2 && t.nstatc != 0) return no("SORDUP (PROPSC=2) is stationary only (NSTATC /= 0)");
  if (t.propsc == 3 && t.nstatc == 0) return no("S&L (PROPSC=3) is nonstationary only (NSTATC == 0)");
  if (t.nstatc == 1) {
    if (!t.have_rdtim || !std::isfinite(t.rdtim) || !(t.rdtim > 0.0)) return no("nonstationary run without positive finite RDTIM");
    if ((t.itermx > 1 || t.propsc == 3) && t.ac1 == nullptr) return no("nonstationary run with ITERMX > 1 or PROPSC=3 requires AC1");
    if (t.propsc == 3 && (!t.have_dt || !std::isfinite(t.dt) || !(t.dt > 0.0))) return no("PROPSC=3 (S&L) requires positive finite DT");
  }
  if (t.dyndep != 0) {
    if (t.itfre != 1) return no("DYNDEP=1 requires ITFRE=1");
    if (!(P(8) >= 1.f && P(8) < 2.f)) return no("DYNDEP=1 requires implicit frequency scheme INT(PNUMS(8)) == 1 (SWSIP)");
    if (t.msc < 2) return no("DYNDEP=1 SWSIP requires MSC >= 2");
    if (!(P(12) > 0.f)) return no("DYNDEP=1 SWSIP requires PNUMS(12) > 0");
    if (!(P(13) > -0.5f && P(13) < 0.5f)) return no("DYNDEP=1 SWSIP with PNUMS(13) /= 0 (solver diagnostic output) not covered");
    if (!(P(14) >= 0.5f && P(14) <= 1000000.f) || std::lround(P(14)) < 1)
      return no("DYNDEP=1 SWSIP requires NINT(PNUMS(14)) in 1..1000000");
  }
  if (t.propsc == 3) {
    if (!in.have_wavage) return no("PROPSC=3 (S&L) requires WAVAGE exported by the host (anti-GSE guard)");
    if (!std::isfinite(in.wavage) || !(in.wavage >= 0.f)) return no("non-finite or negative WAVAGE");
    if (in.wavage > 0.f) return no("PROPSC=3 anti-GSE (WAVAGE > 0) has no oracle fixture (fail-closed)");
  }
  if (t.sigpow == nullptr) return no("SIGPOW not exported by the host");
  if (!(P(30) >= 0.f)) return no("negative PNUMS(30) under-relaxation");

  // Supported M1b option domains
  if (t.ibot < 0 || t.ibot > 3) return no("IBOT not in {0, 1, 2, 3}");
  if (t.isurf != 0 && t.isurf != 1) return no("ISURF not in {0, 1}");
  if (t.iquad != 0 && t.iquad != 2 && t.iquad != 51 && t.iquad != 52 && t.iquad != 53)
    return no("IQUAD not in {0, 2, 51, 52, 53}");
  if (t.itriad != 0 && t.itriad != 1 && t.itriad != 5) return no("ITRIAD not in {0, 1, 5}");
  if (t.iwind != 0 && t.iwind != 3 && t.iwind != 5) return no("IWIND not in {0, 3, 5}");
  if (t.iwcap != 0 && t.iwcap != 1 && t.iwcap != 7) return no("IWCAP not in {0, 1, 7}");
  if ((t.iwind == 5) != (t.iwcap == 7)) return no("IWIND=5 requires IWCAP=7 and vice versa");
  if ((t.iwind == 3) != (t.iwcap == 1)) return no("IWIND=3 requires IWCAP=1 and vice versa");
  if (t.iwind == 3 && t.iquad == 0)
    return no("GEN3 KOMEN (IWIND=3) with IQUAD=0 is refused by SWAN 41.51 (swanmain.ftn:6856-6860)");
  if ((t.iwind == 3 || t.iwcap == 1) && (t.iquad == 51 || t.iquad == 52 || t.iquad == 53))
    return no("GEN3 KOMEN (IWIND=3, IWCAP=1) with IQUAD=51/52/53 XNL has no oracle fixture (fail-closed)");
  if (t.kspher != 0 && t.kspher != 1) return no("KSPHER not in {0, 1}");

  // Must actually have at least one M1b/SP-B feature (pure transport stays on TransportSession; note SWAN sets
  // ICOND=4 after step 1 of every nonstationary run in swanmain.ftn:775, which has no solver effect for NSTATC=1)
  const bool has_m1_feat = t.ibot != 0 || t.isurf != 0 || t.iquad != 0 || t.itriad != 0 || t.iwind != 0 || t.iwcap != 0 ||
                           t.kspher != 0 || t.ladds != 0 || (t.icond == 4 && t.nstatc == 0) || t.dyndep != 0 ||
                           t.propsc == 3;
  if (!has_m1_feat)
    return no(t.nstatc != 0 ? "no M1b physics or spherical option active (nonstationary pure transport: use transport slice)"
                            : "no M1b physics or spherical option active (use transport slice)");

  // Coastal / breaking / Q1 rules
  if (t.ibot == 1 && in.varfr != 0) return no("VARFR /= 0 (variable bottom friction) or not exported");
  // SBOT IBOT = 2 Collins / IBOT = 3 Madsen (swancom2.ftn:334-386; lane m3-varcf-b1, host executor only, see admissible)
  if (t.ibot == 2 || t.ibot == 3) {
    if (in.varfr != 0 && in.varfr != 1) return no("VARFR not exported (IBOT 2/3 read FRCOEF when VARFR)");
    if (in.pbot.size() < 5) return no("PBOT exported with fewer than 5 elements (IBOT 2/3 read PBOT(2) / PBOT(4..5))");
    if (t.ibot == 2 && t.icur != 0) return no("IBOT=2 with currents (ICUR /= 0: Collins current term PBOT(1), swancom2.ftn:529-536)");
    if (t.ibot == 3 && !std::isfinite(in.pbot[3])) return no("non-finite PBOT(4) (Madsen Mf)");
    if (in.varfr == 0) {
      if (!std::isfinite(in.pbot[t.ibot == 2 ? 1 : 4])) return no("non-finite PBOT friction coefficient");
    } else {
      if (!in.have_jfrc2) return no("VARFR with IBOT 2/3 but JFRC2 not exported by the host (older capsule)");
      if (in.jfrc2 < 2 || in.jfrc2 > t.mcmvar) return no("JFRC2 outside 2..MCMVAR with VARFR");
      const float* fr = t.col(in.jfrc2);
      for (int32_t k = 0; k < t.mcgrd; ++k)
        if (!std::isfinite(fr[k])) return no("non-finite COMPDA(:,JFRC2) friction coefficient");
      // FRCOEF is read during the solve: no column the solve writes or clears may alias it
      const int32_t wr[] = {t.jdp1, t.jdp2, t.jhs, t.jubot, t.jursel, t.jbiph, t.jdhs, t.jdtm, t.jqb, t.jpbot};
      for (int32_t j : wr)
        if (j == in.jfrc2) return no("JFRC2 aliases a solve column");
      for (int32_t z : t.zero_cols)
        if (z == in.jfrc2) return no("JFRC2 is in the per-iteration zero list");
      for (int32_t i = 0; i < kM1NumTargets; ++i) {
        const bool used = (i == kM1TgtUSTAR) ? (t.iwind != 0) : (t.ladds != 0);
        if (used && in.jtgt[i] == in.jfrc2) return no(std::string("JFRC2 aliases the target column ") + kM1TargetNames[i]);
      }
    }
  }
  if (t.isurf == 1) {
    if (in.ifrsrf != 0) return no("IFRSRF /= 0 or not exported");
    if (in.idisrf != 0) return no("IDISRF /= 0 or not exported");
    if (!(in.psurf[1] > 0.f)) return no("PSURF(2) <= 0");
    const float* q = t.col(t.jqb);
    for (int32_t k = 0; k < t.mcgrd; ++k)
      if (!std::isfinite(q[k])) return no("non-finite COMPDA(:,JQB)");
  } else {
    if (t.out_qb != 0) return no("output request reads QB with ISURF=0 (oracle quirk Q1)");
    if (P(20) < 100.f) return no("PHILIM action limiter with ISURF=0 reads QB (oracle quirk Q1)");
  }

  // Wind & whitecapping rules
  if (in.alpc != 0.f) return no("ALPC /= 0");
  if (t.iice != 0 || in.jaice2 != 1) return no("ice active");
  if (t.iwind != 0) {
    if (in.idrag != 1) return no("IDRAG /= 1 (only Wu drag is covered)");
    if (!in.have_cdcap) return no("CDCAP not exported by the host");
    if (!(in.pwind[30] <= 1.e-20f)) return no("SWIND0 (PWIND(31) > 1e-20) not covered");
    if (in.iwccur != 0) return no("IWCCUR /= 0");
    if (in.varwi) {
      if (in.jwx2 < 2 || in.jwx2 > t.mcmvar || in.jwy2 < 2 || in.jwy2 > t.mcmvar)
        return no("JWX2/JWY2 out of range for VARWI=.TRUE.");
      const float* wx = t.col(in.jwx2);
      const float* wy = t.col(in.jwy2);
      for (int32_t k = 0; k < t.mcgrd; ++k)
        if (!std::isfinite(wx[k]) || !std::isfinite(wy[k])) return no("non-finite wind field WX2/WY2");
    } else {
      if (!(in.u10 >= 0.f)) return no("negative U10");
    }
    if (in.jtgt[kM1TgtUSTAR] < 1 || in.jtgt[kM1TgtUSTAR] > t.mcmvar) return no("JUSTAR out of range");
    if (t.iwcap == 7 && !(in.pwcap[11] > 0.f)) return no("PWCAP(12) <= 0");
    if (t.iwcap == 1) {
      if (!(in.pwcap[0] >= 0.f) || !std::isfinite(in.pwcap[0])) return no("invalid PWCAP(1) CDS2");
      if (!(in.pwcap[1] > 0.f) || !std::isfinite(in.pwcap[1])) return no("PWCAP(2) STPM <= 0");
      if (!std::isfinite(in.pwcap[8]) || !std::isfinite(in.pwcap[9]) || !std::isfinite(in.pwcap[10]))
        return no("non-finite PWCAP(9..11)");
    }
  }

  // Spherical rules
  if (t.kspher > 0) {
    if (!in.have_yoffs) return no("spherical grid without YOFFS (not exported by the host)");
    if (!(in.rearth > 0.f)) return no("REARTH <= 0");
    if (t.irefr == 0) return no("spherical grid with IREFR=0");
  }

  // Nonlinear (DIA + Exact XNL/WRT + Triads) rules
  if (in.have_xnl_iq_search && in.xnl_iq_search != 0) return no("XNL.IQ_SEARCH != 0 refused fail-closed (L0314)");
  if (in.have_xnl_cfg_present && in.xnl_cfg_present != 0)
    return no("XNL.CFG_EXISTS != 0 external xnl4v5.cfg refused fail-closed (L0314)");
  if (t.iquad == 2) {
    if (t.msc < 4 || t.mdc < 2) return no("spectral grid too small for FAC4WW");
    if (!(in.ptriad[2] > 0.f)) return no("PTRIAD(3) <= 0 with IQUAD=2");
  }
  if (t.iquad == 51 || t.iquad == 52 || t.iquad == 53) {
    if (t.msc < 4 || t.mdc < 2) return no("spectral grid too small for XNL/WRT");
    if (t.msc > 255 || t.mdc > 255) return no("spectral grid exceeds 255 for 2-Ring XNL/WRT");
    if (!(in.ptriad[2] > 0.f)) return no("PTRIAD(3) <= 0 with IQUAD=51/52/53");
    if (t.fulcir == 0) return no("IQUAD=51/52/53 hoisted M1-POS requires full circle (FULCIR /= 0)");
    if (t.kreptx != 0) return no("IQUAD=51/52/53 hoisted M1-POS refuses KREPTX /= 0");
    if (t.ladds != 0) return no("IQUAD=51/52/53 hoisted M1-POS refuses LADDS /= 0 (use S2)");
    if (t.dyndep != 0 || t.propsc == 3)
      return no("IQUAD=51/52/53 hoisted M1-POS refuses DYNDEP=1 / PROPSC=3 (use S2)");
    if (!in.have_xnl_iq_search || in.xnl_iq_search != 0)
      return no("IQUAD=51/52/53 requires authoritative XNL.IQ_SEARCH == 0 (L0314)");
    if (!in.have_xnl_cfg_present || in.xnl_cfg_present != 0)
      return no("IQUAD=51/52/53 requires authoritative XNL.CFG_EXISTS == 0 (L0314)");
    const bool precor_xnl = (t.iwind >= 3 && t.nstatc == 0 && t.icond != 4);
    const bool lpredt_iter1_xnl = (t.nstatc == 0 && t.icond != 4 && !precor_xnl);
    if (lpredt_iter1_xnl)
      return no("IQUAD=51/52/53 stationary cold-start without PRECOR hits LPREDT iter 1 (use S2)");
    const char* mode_s = in.xnl_mode_override ? in.xnl_mode_override : std::getenv("SWG_XNL_MODE");
    const char* lag_s = in.xnl_lag_override ? in.xnl_lag_override : std::getenv("SWG_XNL_LAG");
    abi::XnlModeConfig xmc{};
    std::string xerr;
    if (abi::parse_xnl_env_options<false>(mode_s, lag_s, t.nstatc == 0, in.xnl_allow_fast_opt_in, 0, &xmc, &xerr) !=
        phys::xnl::XnlPlanStatus::kOk) {
      return no(xerr);
    }
    if (xmc.mode == phys::xnl::XnlMode::kFast) {
      if (t.iquad == 53) {
        return no("SWG_XNL_MODE=fast refused fail-closed for IQUAD=53: F4 Froude ladder fails G2 against M1(h_exact) "
                  "due to SWAN 0.01 m q_symmetry cliffs (research-only in tests/xnl_fast)");
      }
      return no("SWG_XNL_MODE=fast refused fail-closed in M1-POS solver: Deep F1+F2 achieves ~1.68x single-eval vs "
                "real 38 us/pt Mode-1 2-Ring (< 3.0x G3 threshold; standalone research in tests/xnl_fast)");
    }
  }
  if (t.itriad > 0) {
    if (t.ibiph != 1) return no("IBIPH /= 1 with triads");
    if (t.msc < 4 || t.mdc < 2) return no("spectral grid too small for FAC3WW");
    if (t.itriad == 1) {
      const int32_t itrf = static_cast<int32_t>(in.ptriad[9]);
      if (itrf < 1 || itrf > 4) return no("PTRIAD(10) outside 1..4 for LTA");
    } else if (t.itriad == 5) {
      if (!in.have_tcoll || in.tcoll == 0) return no("ITRIAD=5 requires TCOLL=.TRUE. (collinear DCTA) exported by the host");
      if (in.have_msc4d && in.msc4d != t.msc * (t.msc - 1) / 2) return no("MSC4D mismatch with MSC*(MSC-1)/2");
    }
  }

  // Column aliasing audit: targets (JUSTAR when iwind!=0, ADDDIS targets when ladds!=0)
  std::vector<int32_t> fixed = {t.jdp1, t.jdp2, t.jhs, t.jubot, t.jursel, t.jbiph, t.jdhs, t.jdtm, t.jqb};
  if (t.iwind != 0 && in.varwi != 0) {
    fixed.push_back(in.jwx2);
    fixed.push_back(in.jwy2);
  }
  for (int32_t i = 0; i < kM1NumTargets; ++i) {
    const bool used = (i == kM1TgtUSTAR) ? (t.iwind != 0) : (t.ladds != 0);
    if (!used) continue;
    const int32_t j = in.jtgt[i];
    if (j < 1 || j > t.mcmvar) return no(std::string("target column ") + kM1TargetNames[i] + " out of range");
    for (int32_t f : fixed)
      if (j == f && !(j == 1 || j == t.jpbot))
        return no(std::string("target column ") + kM1TargetNames[i] + " aliases a fixed solve column");
    if (i == kM1TgtUSTAR) {
      if (j != 1) {
        for (int32_t z : t.zero_cols)
          if (z == j) return no("JUSTAR is in the per-iteration zero list");
      }
      if (t.ladds)
        for (int32_t k = 1; k < kM1NumTargets; ++k)
          if (in.jtgt[k] == j && j != 1 && j != t.jpbot) return no("JUSTAR aliases a live ADDDIS column");
    } else if (t.ladds) {
      bool zeroed = false;
      for (int32_t z : t.zero_cols) zeroed = zeroed || z == j;
      if (!zeroed) return no(std::string("ADDDIS target ") + kM1TargetNames[i] + " is not cleared per iteration");
    }
  }
  return true;
}

// Review m1b-m1pos-2026-12-07 §3.4 (lane m1b-promote-debt): arms the implementation computes but no oracle fixture
// exercises are refused here, each with its own reason. An arm is admitted again only with an oracle fixture
// (and a manager DECISION), never by editing this list to fit a deck.
namespace {

// LADDS=1 (an output quantity needs ADDDIS) source-term compositions that a pinned oracle fixture with a serial
// ADDDIS comparison covers, constrained explicitly by (terms, kspher, PROPSC, IBOT, VARFR). A composition is admitted
// only on an exact match to a proven fixture tuple (review stage1-seal-and-compare27-2026-12-08 Lane A #1).
// Lane m1b-admit-promote (Sol #4, review m2-inverse-fullphys-2026-12-07): the full-physics compositions of the
// m2-inverse-fullphys DISSURF fixtures (gate_r2b ds_{har,fix,mart}_cuda Cartesian SORDUP IBOT=1 VARFR=0, ds_nest_cuda
// spherical BSBT IBOT=1 VARFR=0) and m1b_nl_triad (Cartesian SORDUP IBOT=0 VARFR=0), plus m3-varcf SBOT-only VARFR=1
// fixtures and m3-stage1-seal Cartesian BSBT m3_ladds_dissurf (IBOT=1 VARFR=0 and IBOT=2/3 VARFR=1).
enum : uint32_t { kTermSbot = 1u, kTermSurf = 2u, kTermWind = 4u, kTermQuad = 8u, kTermLta = 16u, kTermDcta = 32u };
enum : uint32_t {
  kPropBsbt = 1u << 1,
  kPropSordup = 1u << 2,
  kPropSl = 1u << 3,
  kIbot0 = 1u << 0,
  kIbot1 = 1u << 1,
  kIbot2 = 1u << 2,
  kIbot3 = 1u << 3,
  kVarfr0 = 1u << 0,
  kVarfr1 = 1u << 1,
};
struct LaddsFixture {
  uint32_t terms;
  int32_t kspher;
  uint32_t propsc_mask;
  uint32_t ibot_mask;
  uint32_t varfr_mask;
  const char* deck;
};
const LaddsFixture kLaddsFixtures[] = {
    // M1b / M2-FP Cartesian SORDUP fixtures (IBOT=0 or IBOT=1 JONSWAP, VARFR=0)
    {kTermSbot, 0, kPropSordup, kIbot1, kVarfr0, "m1b_sbot"},
    {kTermSbot | kTermSurf | kTermQuad, 0, kPropSordup, kIbot1, kVarfr0, "m1b_surf"},
    {kTermWind, 0, kPropSordup, kIbot0, kVarfr0, "m1b_wind_cap"},
    {kTermSurf | kTermQuad | kTermLta, 0, kPropSordup, kIbot0, kVarfr0, "m1b_nl_triad_lta"},
    {kTermSurf | kTermQuad | kTermDcta, 0, kPropSordup, kIbot0, kVarfr0, "m1b_nl_triad"},
    {kTermSbot | kTermSurf | kTermWind | kTermQuad | kTermDcta, 0, kPropSordup, kIbot1, kVarfr0,
     "ds_har, ds_fix, ds_mart, m1b_roi_surfspot_a/b"},
    // M2-FP spherical BSBT fixture (IBOT=1 JONSWAP, VARFR=0)
    {kTermSbot | kTermSurf | kTermWind | kTermDcta, 1, kPropBsbt, kIbot1, kVarfr0, "ds_nest (canairy_nest + DISSURF)"},
    // lanes m3-varcf-b1/b2: SBOT-only ADDDIS (DISBOT) with Collins/Madsen + VARFR=1
    {kTermSbot, 0, kPropSordup, kIbot2 | kIbot3, kVarfr1, "m3_ibot2_collins_varfr, m3_ibot3_madsen_varfr"},
    {kTermSbot, 1, kPropBsbt, kIbot2 | kIbot3, kVarfr1, "m3_ibot2_sph_varfr, m3_ibot3_sph_varfr"},
    // lane m3-stage1-seal (D-CANAIRY-DISSURF): Cartesian BSBT SBOT+SURF+WIND+DCTA (IQUAD=0) — exact 3 proven tuples:
    //   (IBOT=1, VARFR=0) and (IBOT in {2,3}, VARFR=1) (real Tenerife children + 6h NONSTAT under validation opt-in)
    {kTermSbot | kTermSurf | kTermWind | kTermDcta, 0, kPropBsbt, kIbot1, kVarfr0,
     "m3_ladds_dissurf (BSBT IBOT=1 VARFR=0; real Tenerife JONSWAP children)"},
    {kTermSbot | kTermSurf | kTermWind | kTermDcta, 0, kPropBsbt, kIbot2 | kIbot3, kVarfr1,
     "m3_ladds_dissurf (BSBT IBOT=2/3 VARFR=1; real Tenerife Collins/Madsen children)"},
};

uint32_t m1pos_terms(const TInput& t) {
  uint32_t m = 0;
  if (t.ibot != 0) m |= kTermSbot;
  if (t.isurf != 0) m |= kTermSurf;
  if (t.iwind != 0) m |= kTermWind;
  if (t.iquad != 0) m |= kTermQuad;
  if (t.itriad == 1) m |= kTermLta;
  if (t.itriad == 5) m |= kTermDcta;
  return m;
}

std::string terms_text(uint32_t m) {
  std::string s;
  const char* names[] = {"SBOT", "SURF", "WIND+WCAP", "QUAD", "LTA", "DCTA"};
  for (int i = 0; i < 6; ++i)
    if (m & (1u << i)) s += (s.empty() ? "" : "+") + std::string(names[i]);
  return s.empty() ? std::string("none") : s;
}

}  // namespace

bool m1pos_admissible_for_status(const M1PosInput& in, FeatureStatus admit_from, std::string* why) {
  if (!m1pos_supported(in, why)) return false;
  auto no = [&](const std::string& m) {
    if (why) *why = "m1pos: " + m;
    return false;
  };
  const TInput& t = in.t;
  // 0. SBOT IBOT = 2 Collins / IBOT = 3 Madsen (+ VARFR): oracle fixtures m3_ibot{2,3}_*_varfr & m3_ladds_dissurf,
  //    exact single-source port (lane m3-varcf-b1 CPU, lane m3-varcf-b2 device, phys/m1pos_sbot.h). m1pos_supported
  //    holds the arm checks (PBOT size, ICUR = 0 for Collins, JFRC2). Release admission is governed by the feature rows
  //    friction.ibot = 2/3 and friction.varfr = 1 (promoted strict sm_61 L0302; prod/unval-arch capped by kValidatedCap)
  //    and the exact (terms, kspher, PROPSC, IBOT, VARFR) LADDS=1 fixture allowlist below.
  // 1. PNUMS(30) under-relaxation (swancom1.ftn:6182-6192): no oracle fixture; transport refuses it too.
  if (t.pnums[29] != 0.f) return no("PNUMS(30) /= 0 under-relaxation has no oracle fixture (unfixtured arm, review §3.4)");
  // 2. spherical x IQUAD=2/51/52/53:
  //    v2.3.0 (lane v23-m1pos-nstat-sph / v23-release-flip): spherical x IQUAD=2 DIA is promoted to gpu-validated
  //    (fixtures m3_sph_iquad2_dia, m3_sph_sordup_dia; strict sm_61 [M], sm_120 cubin [M] / parity [I] L0613 / native [U]).
  //    spherical x IQUAD=51/52/53 XNL has no oracle fixture (unconditionally refused).
  if (t.kspher > 0 && (t.iquad == 51 || t.iquad == 52 || t.iquad == 53))
    return no("spherical grid (KSPHER>0) with IQUAD=51/52/53 XNL has no oracle fixture (unfixtured arm, review §3.4)");
  // 3. spherical x SORDUP / S&L / nonstationary / DYNDEP:
  //    v2.3.0 (lane v23-m1pos-nstat-sph / v23-release-flip): stationary spherical x SORDUP (PROPSC=2) is promoted to
  //    gpu-validated (fixtures m1b_spherical, m3_sph_sordup_fullphys, m3_sph_sordup_dia).
  //    spherical x S&L (PROPSC=3) has no oracle fixture (unconditionally refused).
  //    spherical x nonstationary / DYNDEP (KSPHER>0 && (NSTATC!=0 || DYNDEP!=0)) has no pinned oracle fixture and is
  //    refused at FeatureStatus::GpuValidated (Pass-1 A1: SP-B release scope is Cartesian nonstationary full physics).
  if (t.kspher > 0 && t.propsc == 3)
    return no("spherical grid (KSPHER>0) with S&L (PROPSC=3) has no oracle fixture (unfixtured arm, review §3.4)");
  if (admit_from == FeatureStatus::GpuValidated && t.kspher > 0 && (t.nstatc != 0 || t.dyndep != 0))
    return no("spherical grid (KSPHER>0) with nonstationary / DYNDEP has no oracle fixture (unfixtured arm, review §3.4)");
  // 4. composed LADDS=1 ADDDIS: only exact (terms, kspher, PROPSC, IBOT, VARFR) tuples of a pinned fixture deck.
  if (t.ladds) {
    if (t.iwind == 3 || t.iwcap == 1)
      return no("LADDS=1 (ADDDIS output) with GEN3 KOMEN (IWIND=3, IWCAP=1) has no oracle fixture (unfixtured arm, review §3.4)");
    const uint32_t m = m1pos_terms(t);
    const uint32_t pb = (t.propsc >= 1 && t.propsc <= 3) ? (1u << t.propsc) : 0u;
    const uint32_t ib = (t.ibot >= 0 && t.ibot <= 3) ? (1u << t.ibot) : 0u;
    const uint32_t vb = (in.varfr == 1) ? kVarfr1 : ((in.varfr == 0 || (t.ibot == 0 && in.varfr == -1)) ? kVarfr0 : 0u);
    bool covered = false;
    for (const LaddsFixture& f : kLaddsFixtures)
      covered = covered || (f.terms == m && f.kspher == t.kspher && (f.propsc_mask & pb) != 0u &&
                            (f.ibot_mask & ib) != 0u && (f.varfr_mask & vb) != 0u);
    if (!covered)
      return no("LADDS=1 (ADDDIS output) composed with " + terms_text(m) + (t.kspher > 0 ? " on a spherical grid" : "") +
                " (PROPSC=" + std::to_string(t.propsc) + ", IBOT=" + std::to_string(t.ibot) +
                ", VARFR=" + std::to_string(in.varfr == 1 ? 1 : 0) + ") has no oracle fixture (unfixtured arm, review §3.4)");
  }
  // 5. DCTA pair count: never skip the MSC4D check (an unexported MSC4D is refused, not assumed).
  if (t.itriad == 5 && !in.have_msc4d) return no("ITRIAD=5 without an exported MSC4D (host export missing, review §3.4)");
  // 6. boundary spectra: never assume NBSPEC. Stationary boundary spectra are imposed in AC2 by SWAN's own host
  //    before the solve (Canairy parent NBSPEC>0 and nest are fixtured); an unexported or negative NBSPEC is refused.
  if (!in.have_nbspec) return no("NBSPEC not exported by the host (older capsule; boundary spectra never assumed, review §3.4)");
  if (in.nbspec < 0) return no("NBSPEC < 0");
  // BNAUT (absent in older capsules): when present it must be a canonical logical.
  if (in.have_bnaut && in.bnaut != 0 && in.bnaut != 1) return no("BNAUT outside {0, 1}");
  // 7. Exact 4-Wave WRT/XNL (IQUAD=51/52/53) x SP-B (NSTATC!=0 / ICOND=4 / DYNDEP!=0 / PROPSC=3):
  //    v2.3.0 promotes Cartesian SP-B (nonstationary full physics, ICOND=4 hotstart, DYNDEP=1 + ITFRE=1, PROPSC=3 S&L)
  //    for non-XNL decks, while Exact 4-Wave WRT/XNL (IQUAD=51/52/53) release remains strictly stationary Cartesian
  //    PRECOR cold-start only (m1pos_supported also refuses DYNDEP!=0 / PROPSC=3 unconditionally).
  //    Refuse XNL x SP-B at FeatureStatus::GpuValidated across EVERY entry (hosted session, swg-serve, FullPhysEngine,
  //    m1pos_bench) while keeping validation-only xnl_m1pos_icond4 / xnl_hoist_unit (SWG_ADMIT=implemented) intact.
  if (admit_from == FeatureStatus::GpuValidated &&
      (t.iquad == 51 || t.iquad == 52 || t.iquad == 53) &&
      (t.nstatc != 0 || t.icond == 4 || t.dyndep != 0 || t.propsc == 3)) {
    return no("IQUAD=51/52/53 with nonstationary / ICOND=4 / DYNDEP=1 / PROPSC=3 is gpu-implemented only (requires SWG_ADMIT=implemented)");
  }
  // 8. ADR-0008 hoisted exact 2-Ring WRT/XNL (IQUAD=51/52/53) promoted to gpu-validated (strict sm_61 + sm_120, v2.2.0):
  //    release admission is governed by the feature rows quadruplets.iquad = 51/52/53 (prod/unval-arch capped by
  //    kValidatedCap in src/abi/gate.cpp), the strict Mode-1 / L0314 / PRECOR / FULCIR / LADDS=0 guards in
  //    m1pos_supported(), the spherical refusal above, and clause 7 (XNL x NSTATC!=0 / ICOND=4 / DYNDEP!=0 / PROPSC=3).
  // 9. GEN3 KOMEN (IWIND=3, IWCAP=1) promoted to gpu-validated in v2.4.0 (lanes v24-m1pos-komen / v24-flip-code):
  //    plain GEN3 KOMEN (IDRAG=1 Wu, no AGROW, IQUAD=2 DIA, LADDS=0; Cartesian stationary/nonstationary and spherical
  //    stationary) is release-admitted across hosted swangpu, swg-serve, and FullPhysEngine, governed by the
  //    wind.iwind=3 and whitecapping.iwcap=1 feature rows (prod/unval-arch capped by kValidatedCap in gate.cpp),
  //    m1pos_supported() (IDRAG=1, SWIND0/AGROW=0, IWIND=3<->IWCAP=1, IQUAD!=0, no XNL), clause 3 (no spherical
  //    NSTATC/DYNDEP), and clause 4 (no LADDS=1 x KOMEN).
  return true;
}

bool m1pos_admissible(const M1PosInput& in, std::string* why) {
  ValidationHooks vh;
  const FeatureStatus admit_from =
      (validation_hooks(&vh) && vh.admit_implemented) ? FeatureStatus::GpuImplemented : FeatureStatus::GpuValidated;
  return m1pos_admissible_for_status(in, admit_from, why);
}

float westhuysen_tanh(float arg) {
  // TANH(ARG) of swancom2.ftn:2583; every float ARG >= kTanhOneF (0x41102cb4 = 9.01091385f, the least float with
  // tanhf == 1 such that all larger floats also give 1 on this libm) returns exactly 1.0f. NaN takes std::tanh.
  return (arg >= kTanhOneF) ? 1.0f : std::tanh(arg);
}

bool build_m1pos_forcing(const M1PosInput& in, const TTables& T, const float* wx_col, const float* wy_col, float u10, float wdic,
                         bool varwi, M1PosForcing* out, std::string* err) {
  const TInput& t = in.t;
  const int32_t np = T.npoint, mdc = T.mdc, msc = T.msc;
  const size_t unp = static_cast<size_t>(np), umdc = static_cast<size_t>(mdc), umsc = static_cast<size_t>(msc);
  const float pi2 = 2.f * t.pi;
  const float* dep2 = t.col(t.jdp2);
  // D-S21-SPEED: every output element below is written for every (ip, id/is) before it is read, so the vectors
  // keep their capacity and are resized (no zero fill) — wpt points are reset field-complete per point.
  out->wpt.resize(unp);
  out->wpt[0] = M1PosWPoint{};
  out->frozen_p_ok = false;

  if (t.iwind == 0) {
    out->dirdis.clear();
    out->fz_halfp.clear();
    out->fz_f2pow.clear();
    out->fz_fac2.clear();
    for (int32_t k = 0; k < np; ++k) {
      out->wpt[static_cast<size_t>(k)] = M1PosWPoint{};
      out->wpt[static_cast<size_t>(k)].dep2 = dep2[k];
    }
    return true;
  }

  std::vector<float> thetaw(unp, 0.f), uf1(unp, 0.f);
  const float awx_uni = varwi ? 0.f : (u10 * std::cos(wdic));
  const float awy_uni = varwi ? 0.f : (u10 * std::sin(wdic));
  // D-S21-SPEED: every value below is a deterministic function of its input bits, so a result is reused ONLY when
  // the inputs are bitwise identical (uniform wind: WINDP1 inputs are the same at every point k >= 1).
  phys::WindP1Out o_uni[2];
  float ctw_uni = 0.f, stw_uni = 0.f;
  bool have_uni = false;
  for (int32_t k = 1; k < np; ++k) {
    M1PosWPoint& w = out->wpt[static_cast<size_t>(k)];
    w = M1PosWPoint{};
    if (!varwi && have_uni) {
      for (int v = 0; v < 2; ++v) {
        w.ufric[v] = o_uni[v].ufric;
        w.fpm[v] = o_uni[v].fpm;
        w.wind10[v] = o_uni[v].wind10;
      }
      w.thetaw = o_uni[1].thetaw;
      w.ctw = ctw_uni;  // COS/SIN of the same THETAW bits (computed once below)
      w.stw = stw_uni;
      w.idwmin = o_uni[1].idwmin;
      w.idwmax = o_uni[1].idwmax;
      w.dep2 = dep2[k];
      if (dep2[k] > t.depmin) phys::wndpar_frozen_host(t.grav, t.pi, dep2[k], o_uni[0].wind10, &w.sigpkd, &w.alpmd);
      thetaw[static_cast<size_t>(k)] = w.thetaw;
      uf1[static_cast<size_t>(k)] = o_uni[1].ufric;
      continue;
    }
    phys::WindP1In a{};
    a.idrag = in.idrag;
    a.mdc = mdc;
    a.awx = varwi ? wx_col[k] : awx_uni;
    a.awy = varwi ? wy_col[k] : awy_uni;
    a.spcdir1 = t.spcdir[0];
    a.spcdirm = t.spcdir[mdc - 1];
    a.pi = t.pi;
    a.pi2 = pi2;
    a.ddir = t.ddir;
    a.grav = t.grav;
    a.cdcap = in.cdcap;
    a.pwind12 = in.pwind[11];
    a.pwind13 = in.pwind[12];
    phys::WindP1Out o[2];
    a.iwind = 2;
    phys::windp1_host(a, &o[0]);
    a.iwind = t.iwind;
    phys::windp1_host(a, &o[1]);
    for (int v = 0; v < 2; ++v) {
      w.ufric[v] = o[v].ufric;
      w.fpm[v] = o[v].fpm;
      w.wind10[v] = o[v].wind10;
    }
    w.thetaw = o[1].thetaw;
    w.ctw = std::cos(w.thetaw);
    w.stw = std::sin(w.thetaw);
    w.idwmin = o[1].idwmin;
    w.idwmax = o[1].idwmax;
    w.dep2 = dep2[k];
    if (dep2[k] > t.depmin) phys::wndpar_frozen_host(t.grav, t.pi, dep2[k], o[0].wind10, &w.sigpkd, &w.alpmd);
    thetaw[static_cast<size_t>(k)] = w.thetaw;
    uf1[static_cast<size_t>(k)] = o[1].ufric;
    if (!varwi) {
      o_uni[0] = o[0];
      o_uni[1] = o[1];
      ctw_uni = w.ctw;
      stw_uni = w.stw;
      have_uni = true;
    }
  }
  out->dirdis.resize(unp * umdc);
  // DIRDIS row of point ip depends only on THETAW(ip) (and SPCDIR): same THETAW bits -> copy the previous row.
  // Rows ip >= 1 (lane stage21-fast-rebind) evaluate math::frozen::build_wndpar_dirdis_table element for element with
  // COS/SIN(THETAW) taken from w.ctw / w.stw (the same libm calls on the same THETAW, computed above) and the exact
  // shortcut COSDIF <= 0 -> +0 (MAX(0., COSDIF) = +-0 and (+-0)**0.6 = +0, 0.434917 * +0 = +0; NaN keeps the POW).
  const float* ecs = T.ecos.data();
  const float* esn = T.esin.data();
  for (size_t ip = 0; ip < unp; ++ip) {
    float* row = out->dirdis.data() + ip * umdc;
    if (ip > 0 && std::memcmp(&thetaw[ip], &thetaw[ip - 1], sizeof(float)) == 0) {
      std::memcpy(row, row - umdc, umdc * sizeof(float));
    } else if (ip == 0) {
      math::frozen::build_wndpar_dirdis_table(1, umdc, ecs, esn, &thetaw[ip], row);
    } else {
      const float ctw = out->wpt[ip].ctw, stw = out->wpt[ip].stw;
      for (size_t id = 0; id < umdc; ++id) {
        const float cosdif = ecs[id] * ctw + esn[id] * stw;
        row[id] = (cosdif <= 0.0f) ? 0.0f : 0.434917f * std::pow(cosdif, 0.6f);
      }
    }
  }

  out->frozen_p_ok = t.iwcap == 7 && math::frozen::can_freeze_westhuysen_p(t.iwind, in.idrag);
  if (out->frozen_p_ok) {
    out->fz_halfp.resize(unp * umsc);
    out->fz_f2pow.resize(unp * umsc);
    out->fz_fac2.resize(unp * umsc);
    // math::frozen::build_westhuysen_p_tables (swancom2.ftn:2583,2588,2590-2592) element for element, inlined:
    // Element (ip, is) depends only on (UFRIC(ip), KWAVE(ip, is), SPCSIG(is), GRAV): per IS the last evaluated input
    // pair is kept and reused when both inputs are bitwise equal (deep water: KWAVE = SPCSIG**2/GRAV at every point);
    // FAC2 = SQRT(GRAV*KWAVE) alone is reused per IS on equal KWAVE bits, and TANH(ARG) = 1 for ARG >= kTanhOneF
    // (westhuysen_tanh: exhaustively proven against this libm by test_stage21_fast_rebind).
    if (!math::frozen::can_freeze_westhuysen_p(t.iwind, in.idrag)) {
      if (err) *err = "m1pos tables: frozen Westhuysen P table refused";
      return false;
    }
    const float grav = t.grav;
    const float* sigv = t.spcsig;
    const float* kwv = T.kwave.data();
    float* const hp = out->fz_halfp.data();
    float* const fp = out->fz_f2pow.data();
    float* const f2 = out->fz_fac2.data();
    std::vector<uint32_t> last_uf(umsc, 0u), last_k(umsc, 0u), last_k2(umsc, 0u);
    std::vector<size_t> last_idx(umsc, SIZE_MAX);
    std::vector<float> last_fac2(umsc, 0.f);
    std::vector<uint8_t> have_fac2(umsc, 0);
    for (size_t ip = 0; ip < unp; ++ip) {
      const float uf = uf1[ip];
      uint32_t ub = 0u;
      std::memcpy(&ub, &uf, 4);
      for (size_t is = 0; is < umsc; ++is) {
        const size_t idx = ip * umsc + is;
        const float k = kwv[idx];
        uint32_t kb = 0u;
        std::memcpy(&kb, &k, 4);
        const size_t li = last_idx[is];
        if (li != SIZE_MAX && last_uf[is] == ub && last_k[is] == kb) {
          hp[idx] = hp[li];
          fp[idx] = fp[li];
          f2[idx] = f2[li];
          continue;
        }
        const float sig = sigv[is];
        const float arg = 25.76f * (uf * k / sig - 0.1f);
        const float p = 3.0f + westhuysen_tanh(arg);
        const float half_p = p * 0.5f;
        float fac2;
        if (have_fac2[is] && last_k2[is] == kb) {
          fac2 = last_fac2[is];
        } else {
          fac2 = std::sqrt(grav * k);
          last_fac2[is] = fac2;
          last_k2[is] = kb;
          have_fac2[is] = 1;
        }
        hp[idx] = half_p;
        fp[idx] = std::pow(fac2 / sig, half_p - 1.0f);
        f2[idx] = fac2;
        last_uf[is] = ub;
        last_k[is] = kb;
        last_idx[is] = idx;
      }
    }
  } else {
    out->fz_halfp.clear();
    out->fz_f2pow.clear();
    out->fz_fac2.clear();
  }
  return true;
}

namespace {
// The transport-slice view build_m1pos_tables hands to build_tables (M1-POS physics off, PROPSC 3 -> 1, KSPHER 0).
TInput m1pos_transport_view(const TInput& t) {
  TInput tt = t;
  if (tt.itest == 0 || tt.itest == 1) tt.itest = 1;
  tt.nstatc = 0;
  tt.icond = 0;
  tt.dyndep = 0;
  if (tt.propsc == 3) tt.propsc = 1;
  tt.kspher = 0;
  tt.ibot = 0;
  tt.isurf = 0;
  tt.iwind = 0;
  tt.iwcap = 0;
  tt.iquad = 0;
  tt.itriad = 0;
  tt.ladds = 0;
  tt.out_qb = 0;
  tt.pnums[19] = 1000.f;
  tt.pnums[29] = 0.f;
  return tt;
}
}  // namespace

bool build_m1pos_tables(const M1PosInput& in, const M1PosBuildOptions& opt, M1PosTables* out, std::string* err) {
  auto bad = [&](const std::string& m) {
    if (err) *err = "m1pos tables: " + m;
    return false;
  };
  M1PosTables tab;
  const TInput& t = in.t;
  const TInput tt = m1pos_transport_view(t);
  if (!build_tables(tt, opt.tb, &tab.t, err)) return false;

  TTables& T = tab.t;
  T.params.nstatc = t.nstatc;
  T.params.rdtim = (t.nstatc == 1) ? t.rdtim : 0.0;
  const int32_t np = T.npoint, mdc = T.mdc, msc = T.msc;
  const size_t unp = static_cast<size_t>(np), umsc = static_cast<size_t>(msc);
  tab.sigpow6.assign(t.sigpow, t.sigpow + 6 * umsc);
  const float* dep2 = t.col(t.jdp2);
  tab.dep2.assign(dep2, dep2 + np);

  // ---- Spherical metrics (SWGEOM swancom5.ftn:197-206) + sector invariance proof --------------------------
  if (t.kspher > 0) {
    std::vector<float> cl, tl;
    phys::sph_point_tables(t.mxc, t.myc, t.kgrpnt, t.ycgrid, np, t.pi, in.yoffs, &cl, &tl);
    tab.coslat.assign(cl.begin(), cl.end());
    tab.tanlat.assign(tl.begin(), tl.end());
    for (float x : cl) tab.dspher_points += (x != 0.f);
    const float lendeg = phys::sph_lendeg(in.rearth, t.pi);
    for (int s = 0; s < 4; ++s) {
      // check == false (D-S21-SPEED): level_tasks[s] and tasks[s] hold the SAME task records (k, RDX, RDY) as
      // level_geom[s] (tcase.cpp build_tables: task_geom_of of the same TTask), whose sector check just passed for
      // every task, so their discarded re-check cannot differ: only the scaling is applied and the counter advances
      // by exactly what the re-check would have counted (MDC per task with K(1) > 1).
      auto patch = [&](int32_t k0, real* rdx, real* rdy, bool check) -> bool {
        const real ox[2] = {rdx[0], rdx[1]}, oy[2] = {rdy[0], rdy[1]};
        if (k0 <= 1) return true;
        phys::sph_scale_metrics(tab.coslat[static_cast<size_t>(k0 - 1)], lendeg, rdx, rdy);
        if (!check) {
          tab.sph_checked += mdc;
          return true;
        }
        const real cgo11 = T.cgo[static_cast<size_t>(k0 - 1) * umsc];
        for (int32_t id = 0; id < mdc; ++id) {
          ++tab.sph_checked;
          if (phys::t_anybin(cgo11, T.ecos[static_cast<size_t>(id)], T.esin[static_cast<size_t>(id)], ox, oy) !=
              phys::t_anybin(cgo11, T.ecos[static_cast<size_t>(id)], T.esin[static_cast<size_t>(id)], rdx, rdy))
            return false;
        }
        return true;
      };
      for (TTaskGeom& g : T.level_geom[s])
        if (!patch(g.k[0], g.rdx, g.rdy, true)) return bad("spherical metric scaling changes SWPSEL sector");
      for (TTask& k : T.level_tasks[s]) patch(k.k[0], k.rdx, k.rdy, false);
      for (TTask& k : T.tasks[s]) patch(k.k[0], k.rdx, k.rdy, false);
    }
  }

  // ---- DYNDEP=1 + ITFRE=1 SPROSD CAS table (SWAN 41.51 swancom5.ftn:1543-1603, ICUR = 0) -----------------
  tab.has_dyndep_itfre = (t.dyndep != 0 && t.itfre != 0);
  if (tab.has_dyndep_itfre) {
    if (msc < 2) return bad("DYNDEP=1 SWSIP requires MSC >= 2");
    for (int s = 0; s < 4; ++s) {
      for (const TTaskState& lst : T.level_state[s]) {
        if (lst.flags & (kTDry | kTNoUpwind | kTNoBins)) continue;
        if (lst.idcmax - lst.idcmin + 1 < 2) return bad("DYNDEP=1 SWSIP requires >= 2 active directions per sweep sector");
      }
    }
    const float* dep1 = t.col(t.jdp1);
    tab.cas.assign(unp * umsc, 0.f);
    if (t.nstatc == 1) {
      for (int32_t kp = 0; kp < np; ++kp) {
        const float dloc1 = dep2[kp];
        if (!(dloc1 > t.depmin) || !(dloc1 > 0.f)) continue;
        // SWAN 41.51 swancom5.ftn:1548: RDTIM is REAL*8 -> promote (DLOC1 - DEP1) to DOUBLE, narrow CAST2 to REAL*4
        const float cast2 = static_cast<float>(static_cast<double>(dloc1 - dep1[kp]) * t.rdtim);
        for (int32_t is = 0; is < msc; ++is) {
          const float kw = T.kwave[static_cast<size_t>(kp) * umsc + static_cast<size_t>(is)];
          float kd1 = kw * dloc1;
          if (kd1 > 30.f) kd1 = 30.f;
          const float vlsinh = std::sinh(2.f * kd1);
          const float coef = t.spcsig[is] / vlsinh;
          const float cast1 = kw * coef;
          const float cval = cast1 * cast2;
          if (!std::isfinite(cval)) return bad("non-finite SPROSD CAS");
          tab.cas[static_cast<size_t>(kp) * umsc + static_cast<size_t>(is)] = cval;
        }
      }
    }
  }

  // ---- PROPSC=3 (S&L third-order nonstationary scheme: 13-pt stencil, SWAPAR(DEP1), upwind_depth=3 DAG) --
  tab.has_sl = (t.propsc == 3);
  if (tab.has_sl) {
    const float* dep1 = t.col(t.jdp1);
    bool dep1_diff = false;
    for (int32_t kp = 0; kp < np; ++kp) {
      uint32_t b1 = 0u, b2 = 0u;
      std::memcpy(&b1, &dep1[kp], 4);
      std::memcpy(&b2, &dep2[kp], 4);
      if (b1 != b2) {
        dep1_diff = true;
        break;
      }
    }
    if (dep1_diff) {
      // SWAN 41.51 swancom1.ftn:3302-3335 SWOMPU: SWAPAR(COMPDA(:,JDP1)) for CAX1/CAY1
      tab.cgo_dep1.assign(unp * umsc, 0.f);
      std::vector<float> kw1_tmp(umsc), cg1_tmp(umsc);
      for (int32_t kp = 0; kp < np; ++kp) {
        if (dep1[kp] > t.depmin && dep1[kp] > 0.f) {
          kscip1(msc, t.spcsig, dep1[kp], t.grav, kw1_tmp.data(), cg1_tmp.data());
          for (int32_t is = 0; is < msc; ++is) {
            if (!std::isfinite(cg1_tmp[static_cast<size_t>(is)])) return bad("non-finite SWAPAR(DEP1) CGO");
            tab.cgo_dep1[static_cast<size_t>(kp) * umsc + static_cast<size_t>(is)] = cg1_tmp[static_cast<size_t>(is)];
          }
        }
      }
    }
    T.n_raw = T.n_war = T.n_waw = 0;
    T.proof_edges = T.proof_violations = 0;
    T.proof_first.clear();
    for (int s = 0; s < 4; ++s) {
      const sched::SweepBounds& b = t.sweep[s];
      const sched::Visitation vis = sched::serial_visitation(t.grid, b);
      const size_t ntask_u = T.level_tasks[s].size();
      const int32_t ntask = static_cast<int32_t>(ntask_u);
      tab.sl_tasks[s].assign(ntask_u, M1PosSlTask{});
      for (size_t ti = 0; ti < ntask_u; ++ti) {
        const TTask& ltk = T.level_tasks[s][ti];
        const TTaskGeom& lg = T.level_geom[s][ti];
        const TTaskState& lst = T.level_state[s][ti];
        if (lst.flags & (kTDry | kTNoUpwind | kTNoBins)) continue;
        // SWAN 41.51 swancom1.ftn:3040-3142 SWOMPU 13-point stencil & exact PROPSL downgrade
        int32_t ixc[14], iyc[14], kc[14];
        for (int ic = 0; ic < 14; ++ic) ixc[ic] = iyc[ic] = kc[ic] = 1;
        ixc[1] = ltk.ix;              iyc[1] = ltk.iy;              kc[1] = lg.k[0];
        ixc[2] = ltk.ix + b.ksx;      iyc[2] = ltk.iy;
        ixc[3] = ltk.ix;              iyc[3] = ltk.iy + b.ksy;
        ixc[4] = ltk.ix;              iyc[4] = ltk.iy - b.ksy;
        ixc[5] = ltk.ix - b.ksx;      iyc[5] = ltk.iy;
        ixc[6] = ltk.ix + 2 * b.ksx;  iyc[6] = ltk.iy;
        ixc[7] = ltk.ix;              iyc[7] = ltk.iy + 2 * b.ksy;
        ixc[8] = ltk.ix + 3 * b.ksx;  iyc[8] = ltk.iy;
        ixc[9] = ltk.ix;              iyc[9] = ltk.iy + 3 * b.ksy;
        ixc[10] = ltk.ix + b.ksx;     iyc[10] = ltk.iy + b.ksy;
        ixc[11] = ltk.ix + b.ksx;     iyc[11] = ltk.iy - b.ksy;
        ixc[12] = ltk.ix - b.ksx;     iyc[12] = ltk.iy - b.ksy;
        ixc[13] = ltk.ix - b.ksx;     iyc[13] = ltk.iy + b.ksy;
        int32_t propsl = 3;
        for (int ic = 2; ic <= 13; ++ic) {
          bool inside = true;
          if (ixc[ic] < 1 || ixc[ic] > t.mxc || iyc[ic] < 1 || iyc[ic] > t.myc) {
            propsl = (ic <= 3) ? 0 : 1;
            inside = false;
          }
          kc[ic] = inside ? t.grid.kg(ixc[ic], iyc[ic]) : 1;
          if (dep2[kc[ic] - 1] <= t.depmin) propsl = 1;
          if (t.nstatc > 0 && dep1[kc[ic] - 1] <= t.depmin) propsl = 1;
        }
        M1PosSlTask& sl = tab.sl_tasks[s][ti];
        for (int j = 0; j < 6; ++j) sl.k[j] = kc[8 + j];
        sl.active = (propsl == 3) ? 1 : 0;
        if (sl.active) {
          ++tab.sl_active_tasks;
          // SWAN 41.51 swancom5.ftn:2862-2893 SANDL CFL check (MYU > 10 emits MSGERR(2) warning in PRINT)
          const float dx1d = (lg.rdx[0] == 0.f) ? 0.f : (1.f / lg.rdx[0]);
          const float dy1d = (lg.rdy[0] == 0.f) ? 0.f : (1.f / lg.rdy[0]);
          const float dx2d = (lg.rdx[1] == 0.f) ? 0.f : (1.f / lg.rdx[1]);
          const float dy2d = (lg.rdy[1] == 0.f) ? 0.f : (1.f / lg.rdy[1]);
          const float dxmyu = std::sqrt(dy1d * dy1d + dx1d * dx1d);
          const float dymyu = std::sqrt(dy2d * dy2d + dx2d * dx2d);
          const float mn = dxmyu < dymyu ? dxmyu : dymyu;
          const float cgo11 = T.cgo[static_cast<size_t>(lg.k[0] - 1) * umsc];
          const float myu = static_cast<float>(std::fabs(t.dt * static_cast<double>(cgo11) / static_cast<double>(mn)));
          if (myu > tab.sl_max_myu) tab.sl_max_myu = myu;
          if (!std::isfinite(myu) || myu > 10.0f)
            return bad("PROPSC=3 (S&L) CFL MYU > 10.0 (SWAN emits MSGERR(2) warning; use PROP BSBT)");
        } else {
          ++tab.sl_downgraded_tasks;
        }
      }
      // Rebuild conflict DAG for upwind_depth = 3 (S&L reads AC2 at IND2, IND3, IND6, IND7, IND8, IND9)
      sched::StencilModel sm;
      sm.upwind_depth = 3;
      const std::vector<sched::Conflict> conf3 = sched::derive_conflicts(sched::structural_accesses(t.grid, b, vis, sm));
      for (const sched::Conflict& cf : conf3) {
        if (cf.kind == sched::kRAW) ++T.n_raw;
        else if (cf.kind == sched::kWAR) ++T.n_war;
        else ++T.n_waw;
      }
      const sched::CheckResult chk3 = sched::check_schedule(T.sched[s], ntask, conf3);
      T.proof_edges += chk3.edges_checked;
      T.proof_violations += chk3.violations;
      if (!chk3.ok && T.proof_first.empty()) T.proof_first = "sweep " + std::to_string(s + 1) + ": " + chk3.first_violation;
      if (!chk3.ok && !opt.tb.allow_unproven) return bad("PROPSC=3 schedule proof failed: " + chk3.first_violation);
      sched::Dag d3;
      if (!sched::dag_from_conflicts(ntask, conf3, &d3, err)) return false;
      const sched::DagCheck dc3 = sched::check_dag(d3, ntask, conf3);
      if (!dc3.ok && !opt.tb.allow_unproven) return bad("PROPSC=3 DAG proof failed: " + dc3.first_violation);
      SweepSchedule& es = T.exec_sched[s];
      es.ntasks = ntask;
      es.level_ptr = T.sched[s].level_ptr;
      es.max_width = T.sched[s].max_width();
      es.dag_proven = dc3.ok;
      es.dag_violation = dc3.first_violation;
      es.succ2.clear();  // depth-3 S&L must use CSR conflict DAG, never 2-successor BSBT shortcut
      std::vector<int32_t> pos(ntask_u, 0);
      for (size_t i = 0; i < ntask_u; ++i) pos[static_cast<size_t>(T.sched[s].order[i])] = static_cast<int32_t>(i);
      es.rank_order = pos;
      es.succ_ptr.assign(ntask_u + 1, 0);
      es.succ.resize(d3.succ.size());
      es.indeg.assign(ntask_u, 0);
      for (size_t i = 0; i < ntask_u; ++i) {
        const size_t orig = static_cast<size_t>(T.sched[s].order[i]);
        const int64_t next_off = static_cast<int64_t>(es.succ_ptr[i]) + (static_cast<int64_t>(d3.succ_ptr[orig + 1]) - d3.succ_ptr[orig]);
        if (next_off > static_cast<int64_t>(INT32_MAX)) return bad("PROPSC=3 CSR successor offset exceeds 32-bit limit");
        es.succ_ptr[i + 1] = static_cast<int32_t>(next_off);
        es.indeg[i] = d3.indeg[orig];
      }
      for (size_t i = 0; i < ntask_u; ++i) {
        const size_t orig = static_cast<size_t>(T.sched[s].order[i]);
        const int32_t sb = es.succ_ptr[i];
        int32_t out_i = sb;
        for (int32_t e = d3.succ_ptr[orig]; e < d3.succ_ptr[orig + 1]; ++e)
          es.succ[static_cast<size_t>(out_i++)] = pos[static_cast<size_t>(d3.succ[static_cast<size_t>(e)])];
        std::sort(es.succ.begin() + sb, es.succ.begin() + out_i);
      }
      es.roots.clear();
      for (size_t i = 0; i < ntask_u; ++i)
        if (es.indeg[i] == 0) es.roots.push_back(static_cast<int32_t>(i));
    }
  }

  // ---- SBOT factors (IBOT = 1, swancom2.ftn:333, 517-523) -------------------------------------------------
  // IBOT = 2/3 (lane m3-varcf-b1): CFBOT depends on the task's UBOT/ABRBOT (SINTGRL) and is computed in the point
  // function (phys/m1pos_sbot.h m1_sbot_cfbot); the table holds the depth-epoch factor (SPCSIG/SINH(KD))**2 of swancom2.ftn:520,
  // FACB = CFBOT * factor (every executor; device port lane m3-varcf-b2).
  if (t.ibot == 2 || t.ibot == 3) {
    if (in.pbot.size() < 5) return bad("PBOT with fewer than 5 elements for IBOT 2/3");
    tab.sbot.assign(unp * umsc, SbotEntry{0.f, 0});
    for (int32_t k = 0; k < np; ++k) {
      if (!(dep2[k] > t.depmin) || !(dep2[k] > 0.f)) continue;
      for (int32_t is = 0; is < msc; ++is) {
        const float kd = T.kwave[static_cast<size_t>(k) * umsc + static_cast<size_t>(is)] * dep2[k];
        if (kd < 10.f) {
          const float q = t.spcsig[is] / std::sinh(kd);
          SbotEntry& e = tab.sbot[static_cast<size_t>(k) * umsc + static_cast<size_t>(is)];
          e.facb = q * q;
          e.on = 1;
          if (!std::isfinite(e.facb)) return bad("non-finite SBOT factor");
          ++tab.sbot_on;
        }
      }
    }
    if (in.varfr != 0) {
      if (!in.have_jfrc2 || in.jfrc2 < 2 || in.jfrc2 > t.mcmvar) return bad("VARFR without a valid JFRC2");
      const float* fr = t.col(in.jfrc2);
      tab.frcoef.assign(fr, fr + np);
    }
  }
  if (t.ibot == 1) {
    const float cfbot = in.pbot[2] / (t.grav * t.grav);
    tab.sbot.assign(unp * umsc, SbotEntry{0.f, 0});
    for (int32_t k = 0; k < np; ++k) {
      if (!(dep2[k] > t.depmin) || !(dep2[k] > 0.f)) continue;
      for (int32_t is = 0; is < msc; ++is) {
        const float kd = T.kwave[static_cast<size_t>(k) * umsc + static_cast<size_t>(is)] * dep2[k];
        if (kd < 10.f) {
          const float q = t.spcsig[is] / std::sinh(kd);
          SbotEntry& e = tab.sbot[static_cast<size_t>(k) * umsc + static_cast<size_t>(is)];
          e.facb = cfbot * (q * q);
          e.on = 1;
          if (!std::isfinite(e.facb)) return bad("non-finite SBOT factor");
          ++tab.sbot_on;
        }
      }
    }
  }

  // ---- Forcing epoch (WINDP1 / WNDPAR / frozen Westhuysen P) ----------------------------------------------
  const float* wx_col = (t.iwind != 0 && in.varwi != 0) ? t.col(in.jwx2) : nullptr;
  const float* wy_col = (t.iwind != 0 && in.varwi != 0) ? t.col(in.jwy2) : nullptr;
  if (opt.skip_forcing && t.iwind != 0) {
    // Caller uploads its own per-case forcing for EVERY solved case (Stage-21 rebind path): only the shape flag the
    // executors key on is set; wpt/dirdis/P tables stay empty (an executor create() would refuse them).
    tab.forcing = M1PosForcing{};
    tab.forcing.frozen_p_ok = t.iwcap == 7 && math::frozen::can_freeze_westhuysen_p(t.iwind, in.idrag);
  } else if (!build_m1pos_forcing(in, T, wx_col, wy_col, in.u10, in.wdic, in.varwi != 0, &tab.forcing, err)) {
    return false;
  }

  // ---- Nonlinear tables: FAC4WW (IQUAD = 2) + FAC3WW (ITRIAD = 1 or 5; NO stored QTRI2 for DCTA!) --------
  M1PosParams& mp = tab.base;
  mp = M1PosParams{};
  mp.triad.itriad = t.itriad;
  mp.triad.pi = t.pi;
  mp.triad.grav = t.grav;
  mp.triad.ddir = t.ddir;
  mp.triad.frintf = t.frintf;
  mp.triad.fulcir = t.fulcir;
  for (int i = 0; i < 10; ++i) mp.triad.ptriad[i] = in.ptriad[static_cast<size_t>(i)];

  if (t.iquad == 2) {
    // SWAN 41.51 swancom4.ftn:60 FAC4WW
    Snl2Const& q = mp.snl2;
    const float* sig = t.spcsig;
    const float lam = in.pquad[0];
    const int32_t msc2 = static_cast<int32_t>(static_cast<float>(msc) / 2.0f);
    const int32_t msc1 = msc2 - 1;
    if (msc1 < 1) return bad("FAC4WW needs MSC >= 4");
    const float xis = sig[msc2 - 1] / sig[msc1 - 1];
    q.snlc1 = 1.f / powi4(t.grav);
    const float lamm = 1.f - lam, lamp = 1.f + lam;
    const float lamm2 = lamm * lamm, lamp2 = lamp * lamp;
    const float lamm4 = lamm2 * lamm2, lamp4 = lamp2 * lamp2;
    const float delth3 = std::acos((lamm4 + 4.f - lamp4) / (4.f * lamm2));
    const float aux1 = std::sin(delth3);
    const float delth4 = std::asin(-(aux1 * lamm2 / lamp2));
    q.dal1 = 1.f / lamp4;
    q.dal2 = 1.f / lamm4;
    q.dal3 = 2.f * q.dal1 * q.dal2;
    const float cidp = std::fabs(delth4 / t.ddir);
    q.idp = static_cast<int32_t>(cidp);
    q.idp1 = q.idp + 1;
    const float widp = cidp - static_cast<float>(q.idp), widp1 = 1.f - widp;
    const float cidm = std::fabs(delth3 / t.ddir);
    q.idm = static_cast<int32_t>(cidm);
    q.idm1 = q.idm + 1;
    const float widm = cidm - static_cast<float>(q.idm), widm1 = 1.f - widm;
    const float xisln = std::log(xis);
    q.isp = static_cast<int32_t>(std::log(lamp) / xisln);
    q.isp1 = q.isp + 1;
    const float pisp = math::strict::powi(xis, q.isp), pisp1 = math::strict::powi(xis, q.isp1);
    const float wisp = (lamp - pisp) / (pisp1 - pisp), wisp1 = 1.f - wisp;
    q.ism = static_cast<int32_t>(std::log(lamm) / xisln);
    q.ism1 = q.ism - 1;
    const float pism = math::strict::powi(xis, q.ism), pism1 = math::strict::powi(xis, q.ism1);
    const float wism = (pism - lamm) / (pism - pism1), wism1 = 1.f - wism;
    q.islow = 1 + q.ism1;
    q.ishgh = msc + q.isp1 - q.ism1;
    q.isclw = 1;
    q.ischg = msc - q.ism1;
    const int32_t mx = q.idm1 > q.idp1 ? q.idm1 : q.idp1;
    q.msc4mi = q.islow;
    q.msc4ma = q.ishgh;
    q.mdc4mi = 1 - mdc - mx;
    q.mdc4ma = mdc + mdc + mx;
    q.mscmax = q.msc4ma - q.msc4mi + 1;
    q.mdcmax = q.mdc4ma - q.mdc4mi + 1;
    q.awg[0] = widp * wisp;
    q.awg[1] = widp1 * wisp;
    q.awg[2] = widp * wisp1;
    q.awg[3] = widp1 * wisp1;
    q.awg[4] = widm * wism;
    q.awg[5] = widm1 * wism;
    q.awg[6] = widm * wism1;
    q.awg[7] = widm1 * wism1;
    q.pquad2 = in.pquad[1];
    q.snlcs1 = in.pquad[2];
    q.snlcs2 = in.pquad[3];
    q.snlcs3 = in.pquad[4];
    q.fachfr = 1.f / std::pow(xis, t.pwtail[0]);
    q.jacobi = 2.f * t.pi;
    if (!(std::isfinite(xis) && std::isfinite(delth3) && std::isfinite(delth4) && std::isfinite(wisp) && std::isfinite(wism) &&
          std::isfinite(q.fachfr)) ||
        q.isp < 0 || q.ism > 0 || mx >= mdc || q.islow > 1 || q.ishgh < msc || q.ischg < msc)
      return bad("FAC4WW constants outside covered shape");

    tab.af11.assign(static_cast<size_t>(q.mscmax), 0.f);
    auto af = [&](int32_t is) -> float& { return tab.af11[static_cast<size_t>(is - q.msc4mi)]; };
    const float twopi = 2.f * t.pi;
    for (int32_t is = 1; is <= msc; ++is) af(is) = powi11(sig[is - 1] / twopi);
    float freq = sig[msc - 1] / twopi;
    for (int32_t is = msc + 1; is <= q.ishgh; ++is) {
      freq = freq * xis;
      af(is) = powi11(freq);
    }
    freq = sig[0] / twopi;
    for (int32_t is = 0; is >= q.islow; --is) {
      freq = freq / xis;
      af(is) = powi11(freq);
    }
    for (float a : tab.af11)
      if (!std::isfinite(a)) return bad("non-finite AF11");

    // Static RANGE4 / PERCIR / MOD / compact-buffer proof across all 4 sweeps
    const Snl2CompactGeom cg = snl2_compact_geom(q, mdc);
    if (cg.sa_row0 < q.islow) return bad("SWSNL2 SA rows below MSC4MI");
    for (int s = 0; s < 4; ++s) {
      for (const TTaskState& st : T.level_state[s]) {
        if (st.flags & (kTDry | kTNoUpwind | kTNoBins)) continue;
        ++tab.snl2_sector_tasks;
        const int32_t lo = st.idcmin, hi = st.idcmax;
        if (lo < 1 - mdc || hi > mdc || hi < lo || hi - lo + 1 > mdc) return bad("SWSNL2 sector outside -MDC+1..MDC");
        if (lo == 1 && hi == mdc) return bad("SWSNL2 full-circle PERCIR sector has no fixture");
        const int32_t idlow = lo - cg.maxd, idhgh = hi + cg.maxd;
        if (idlow < q.mdc4mi || idhgh > q.mdc4ma) return bad("SWSNL2 RANGE4 bounds exceeded");
        if (idlow - cg.maxd - 1 + mdc < 0) return bad("SWSNL2 negative MOD argument");
        if ((idhgh + cg.maxd) - (idlow - cg.maxd) + 1 > cg.ue_w) return bad("SWSNL2 compact UE width exceeded");
        if (idhgh - idlow + 1 > cg.sa_w) return bad("SWSNL2 compact SA width exceeded");
      }
    }
  } else if (t.iquad == 51 || t.iquad == 52 || t.iquad == 53) {
    // ADR-0008 hoisted exact 2-Ring XNL/WRT (IQUAD=51/52/53; SWAN 41.51 mod_xnl4v5.ftn90)
    // Fail closed at table build BEFORE touching outputs if any M1-POS XNL admission guard fails.
    std::string sup_why;
    if (!m1pos_supported(in, &sup_why)) {
      return bad(sup_why);
    }
    const real rad2deg = real(180.0f) / t.pi;
    const real dird1 = t.spcdir[0] * rad2deg;
    const real dird_last = t.spcdir[static_cast<size_t>(mdc - 1)] * rad2deg;
    tab.xnl_cfg = phys::xnl::xnl_make_config(t.iquad - 50, 3, t.grav, -t.pwtail[0], t.depmin, dird1, dird_last, t.pi);
    tab.xnl_cfg.iq_search = in.xnl_iq_search;
    if (!phys::xnl::xnl_crown_strict_admissible(tab.xnl_cfg)) {
      return bad("XNL config inadmissible for hoisted M1-POS (L0314 / full-circle check)");
    }
    std::vector<std::pair<const real*, int32_t>> depth_groups;
    if (np > 1) depth_groups.emplace_back(dep2 + 1, np - 1);
    for (const auto& grp : opt.xnl_extra_depth_groups) {
      if (!grp.empty()) depth_groups.emplace_back(grp.data(), static_cast<int32_t>(grp.size()));
    }
    if (!opt.xnl_extra_depths.empty()) {
      const size_t stride = (np > 1) ? static_cast<size_t>(np - 1) : 0u;
      if (stride > 0u && (opt.xnl_extra_depths.size() % stride) == 0u) {
        const size_t n_extra = opt.xnl_extra_depths.size() / stride;
        for (size_t g = 0; g < n_extra; ++g) {
          depth_groups.emplace_back(opt.xnl_extra_depths.data() + g * stride, static_cast<int32_t>(stride));
        }
      } else {
        depth_groups.emplace_back(opt.xnl_extra_depths.data(), static_cast<int32_t>(opt.xnl_extra_depths.size()));
      }
    }
    auto rplan = std::make_shared<phys::xnl::XnlRingPlanHost>();
    const phys::xnl::XnlPlanStatus pst =
        rplan->build_groups<false>(tab.xnl_cfg, t.spcsig, t.spcdir, msc, mdc, depth_groups);
    if (pst != phys::xnl::XnlPlanStatus::kOk) {
      return bad("XnlRingPlanHost::build failed (status=" + std::to_string(static_cast<int32_t>(pst)) + ")");
    }
    tab.xnl_spcdir.assign(t.spcdir, t.spcdir + mdc);
    tab.xnl_plan_bytes = static_cast<uint64_t>(rplan->device_bytes()) + sizeof(uint32_t);
    tab.xnl_ring_plan = std::move(rplan);
    tab.has_xnl = true;
  }

  if (t.itriad == 1) {
    // SWAN 41.51 swancom4.ftn:3306-3345 FAC3WW ITRIAD = 1
    TriadConst& tc = mp.triad;
    const float* sig = t.spcsig;
    const int32_t i2 = static_cast<int32_t>(static_cast<float>(msc) / 2.f);
    const int32_t i1 = i2 - 1;
    const float xis = sig[i2 - 1] / sig[i1 - 1];
    const float xisln = std::log(xis);
    auto P = [&](int n) { return math::strict::powi(xis, n); };
    tc.isp[0] = static_cast<int32_t>(log_const(2.f) / xisln);
    tc.isp1[0] = tc.isp[0] + 1;
    tc.wisp[0] = (2.f - P(tc.isp[0])) / (P(tc.isp1[0]) - P(tc.isp[0]));
    tc.wisp1[0] = 1.f - tc.wisp[0];
    tc.ism[0] = static_cast<int32_t>(log_const(0.5f) / xisln);
    tc.ism1[0] = tc.ism[0] - 1;
    tc.wism[0] = (P(tc.ism[0]) - 0.5f) / (P(tc.ism[0]) - P(tc.ism1[0]));
    tc.wism1[0] = 1.f - tc.wism[0];
    tc.isp[1] = static_cast<int32_t>(log_const(3.f) / xisln);
    tc.isp1[1] = tc.isp[1] + 1;
    tc.wisp[1] = (3.f - P(tc.isp[1])) / (P(tc.isp1[1]) - P(tc.isp[1]));
    tc.wisp1[1] = 1.f - tc.wisp[1];
    const float third = 1.f / 3.f, twothird = 2.f / 3.f;
    tc.ism[1] = static_cast<int32_t>(log_const(third) / xisln);
    tc.ism1[1] = tc.ism[1] - 1;
    tc.wism[1] = (P(tc.ism[1]) - third) / (P(tc.ism[1]) - P(tc.ism1[1]));
    tc.wism1[1] = 1.f - tc.wism[1];
    tc.ism[2] = static_cast<int32_t>(log_const(twothird) / xisln);
    tc.ism1[2] = tc.ism[2] - 1;
    tc.wism[2] = (P(tc.ism[2]) - twothird) / (P(tc.ism[2]) - P(tc.ism1[2]));
    tc.wism1[2] = 1.f - tc.wism[2];
    tc.lta_rows = msc + (tc.isp1[0] > tc.isp1[1] ? tc.isp1[0] : tc.isp1[1]);
    if (tc.ptriad[7] != -1.f) {
      const float pwdth = tc.ptriad[7] * t.pi / 180.f;
      tc.idw = static_cast<int32_t>(std::lround(pwdth / (2.f * t.ddir)));
    } else {
      tc.idw = -1;
    }
    // Build compact LTA QTRI2 [npoint][2*msc] (small: 2*msc = 64 reals/pt -> 256 MB at 10^6 pts)
    tab.lta_qtl2.assign(unp * static_cast<size_t>(2 * msc), 0.f);
    const int32_t itrf = static_cast<int32_t>(tc.ptriad[9]);
    std::vector<float> kw(umsc), cg(umsc);
    for (int32_t k = 0; k < np; ++k) {
      const float dep = dep2[k];
      const bool wet = dep > t.depmin;
      if (wet) {
        kscip1(msc, sig, dep, t.grav, kw.data(), cg.data());
      } else {
        std::fill(kw.begin(), kw.end(), -1.f);
      }
      auto K = [&](int32_t is) { return kw[static_cast<size_t>(is - 1)]; };
      float* out_p = tab.lta_qtl2.data() + static_cast<size_t>(k) * static_cast<size_t>(2 * msc);
      for (int32_t is = 1; is <= msc; ++is) {
        const float w0 = sig[is - 1], wn0 = K(is), c0 = w0 / wn0;
        float wm = 0.f, wnm = 0.f, wpm = 0.f, wnpm = 0.f, r = 0.f, s = 1.f, rint = 0.f;
        if (is > -tc.ism1[0]) {
          wm = tc.wism[0] * sig[is + tc.ism1[0] - 1] + tc.wism1[0] * sig[is + tc.ism[0] - 1];
          wnm = tc.wism[0] * K(is + tc.ism1[0]) + tc.wism1[0] * K(is + tc.ism[0]);
        }
        if (wet) {
          m1_tcoef(itrf, t.grav, w0, wm, wm, wn0, wnm, wnm, dep, &r, &s);
          rint = r / s;
        }
        out_p[is - 1] = tc.ptriad[0] * c0 * (rint * rint);
        wm = wnm = wpm = wnpm = 0.f;
        rint = 0.f;
        if (is > -tc.ism1[1]) {
          wpm = tc.wism[1] * sig[is + tc.ism1[1] - 1] + tc.wism1[1] * sig[is + tc.ism[1] - 1];
          wnpm = tc.wism[1] * K(is + tc.ism1[1]) + tc.wism1[1] * K(is + tc.ism[1]);
        }
        if (is > -tc.ism1[2]) {
          wm = tc.wism[2] * sig[is + tc.ism1[2] - 1] + tc.wism1[2] * sig[is + tc.ism[2] - 1];
          wnm = tc.wism[2] * K(is + tc.ism1[2]) + tc.wism1[2] * K(is + tc.ism[2]);
        }
        if (wet) {
          m1_tcoef(itrf, t.grav, w0, wm, wpm, wn0, wnm, wnpm, dep, &r, &s);
          rint = r / s;
        }
        out_p[msc + is - 1] = tc.ptriad[0] * c0 * (rint * rint);
      }
    }
  } else if (t.itriad == 5) {
    // SWAN 41.51 swancom4.ftn:3615-3630 FAC3WW ITRIAD = 5 (collinear DCTA).
    // NO per-point QTRI2 stored (saves 3.968 GB at 10^6 pts -> R1 <= 7.2 GB!); regenerated on-the-fly on device!
    TriadConst& tc = mp.triad;
    const float* sig = t.spcsig;
    tc.msc4d = msc * (msc - 1) / 2;
    tab.qtl1.assign(static_cast<size_t>(2 * tc.msc4d), 0.f);
    tab.pair_is1.assign(static_cast<size_t>(tc.msc4d), 0);
    tab.pair_is2.assign(static_cast<size_t>(tc.msc4d), 0);
    int32_t j = 0;
    for (int32_t is1 = 1; is1 <= msc; ++is1) {
      for (int32_t is2 = is1 + 1; is2 <= msc; ++is2) {
        const float sig3 = std::fabs(sig[is2 - 1] - sig[is1 - 1]);
        tab.pair_is1[static_cast<size_t>(j)] = static_cast<int16_t>(is1 - 1);
        tab.pair_is2[static_cast<size_t>(j)] = static_cast<int16_t>(is2 - 1);
        if (sig3 > sig[0]) {
          const float isb = std::log(sig3 / sig[0]) / t.frintf;
          int32_t is3 = static_cast<int32_t>(isb);
          const float wis = isb - static_cast<float>(is3);
          is3 = is3 + 1;
          if (is3 + 1 > msc) return bad("FAC3WW DCTA: IS3+1 > MSC");
          tab.qtl1[static_cast<size_t>(j)] = wis;
          tab.qtl1[static_cast<size_t>(j + tc.msc4d)] = static_cast<float>(is3);
        }
        ++j;
      }
    }
  }

  // ---- Deduplicated COMPDA column map --------------------------------------------------------------------
  tab.nextra = 0;
  tab.extra_zero = 0u;
  for (int32_t i = 0; i < kM1MaxExtraCols; ++i) tab.extra_j[i] = 0;
  const int32_t tcol[kNumCols] = {t.jhs, t.jubot, t.jpbot, t.jqb, t.jursel, t.jbiph};
  auto devcol = [&](int32_t j) -> int32_t {
    for (int32_t c = 0; c < kNumCols; ++c)
      if (tcol[c] == j) return c;
    for (int32_t i = 0; i < tab.nextra; ++i)
      if (tab.extra_j[i] == j) return kNumCols + i;
    const int32_t i = tab.nextra++;
    tab.extra_j[i] = j;
    if (std::find(t.zero_cols.begin(), t.zero_cols.end(), j) != t.zero_cols.end()) tab.extra_zero |= (1u << i);
    return kNumCols + i;
  };
  // Detect DISSURF-only ADDDIS (all operational Stage-21 with_dissurf basins, canairy_nest with_dissurf, and
  // m3_ladds_dissurf DISSURF-only): SWAN 41.51 unconditionally allocates JDISS=2 (swanmain.ftn:1761) and
  // JLEAK=21 (swanmain.ftn:1780). Require full circle (FULCIR != 0, so LEAKC1 == 0 identically per
  // swancom1.ftn:5384 & swancom5.ftn:4234/4272/5371/5433), ISURF >= 1, IFRSRF == 0, no DYNDEP+ITFRE or
  // PROPSC=3 S&L, JDSXS > 1, JLEAK (if > 1) in zero_cols, every other ADDDIS target besides JDSXS/JDISS/JLEAK
  // unused (<= 1), and no aliasing among {JDSXS, JDISS, JLEAK, JPBOT, JUSTAR} -> route through SMEM-resident
  // kM1ModeFast with zero extra SMEM/global workspace bytes and exact bit-for-bit JDSXS + JDISS + JLEAK!
  auto in_zero_cols = [&](int32_t j) {
    return std::find(t.zero_cols.begin(), t.zero_cols.end(), j) != t.zero_cols.end();
  };
  const int32_t j_dsxs = in.jtgt[kM1TgtDSXS];
  const int32_t j_diss = in.jtgt[kM1TgtDISS];
  const int32_t j_leak = in.jtgt[kM1TgtLEAK];
  const int32_t j_ustar = (t.iwind != 0) ? in.jtgt[kM1TgtUSTAR] : 1;
  bool dsxs_only_fast = !opt.force_generic_adddis && (t.ladds != 0) && (t.fulcir != 0) && (t.isurf >= 1) && (in.ifrsrf == 0) &&
                        !tab.has_dyndep_itfre && !tab.has_sl && (j_dsxs > 1) && (j_leak <= 1 || in_zero_cols(j_leak)) &&
                        (j_dsxs != t.jpbot) && (j_dsxs != j_ustar) &&
                        (j_diss <= 1 || (j_diss != j_dsxs && j_diss != t.jpbot && j_diss != j_ustar)) &&
                        (j_leak <= 1 || (j_leak != j_dsxs && j_leak != j_diss && j_leak != t.jpbot && j_leak != j_ustar));
  if (dsxs_only_fast) {
    for (int32_t i = kM1TgtDSXW; i < kM1NumTargets; ++i) {
      if (i != kM1TgtDSXS && i != kM1TgtDISS && in.jtgt[i] > 1) {
        dsxs_only_fast = false;
        break;
      }
    }
  }
  for (int32_t i = 0; i < kM1NumTargets; ++i) {
    const bool used = (i == kM1TgtUSTAR)
                          ? (t.iwind >= 1 && t.iwind != 4)
                          : (dsxs_only_fast ? (i == kM1TgtDSXS || i == kM1TgtDISS || i == kM1TgtLEAK) : (t.ladds != 0));
    mp.tgt[i] = used ? devcol(in.jtgt[i]) : -1;
  }
  mp.ncols_dev = kNumCols + tab.nextra;

  // ---- Parameters & PRECOR saved state (all 5 overrides) -------------------------------------------------
  mp.mxc = t.mxc;
  mp.myc = t.myc;
  mp.ibot = t.ibot;
  mp.isurf = t.isurf;
  mp.iwind = t.iwind;
  mp.iwcap = t.iwcap;
  mp.iquad = t.iquad;
  mp.itriad = t.itriad;
  mp.wvar = t.iwind >= 3 ? 1 : 0;
  mp.dirdis_pow = 0;
  mp.frozen_p = 0;
  mp.kspher = t.kspher > 0 ? 1 : 0;
  mp.dspher = (t.kspher > 0 && t.irefr != 0) ? 1 : 0;
  mp.pn20 = t.pnums[19];
  mp.pn28 = t.pnums[27];
  mp.pn30 = t.pnums[29];
  mp.limiter = (mp.pn20 < 100.f && msc > 3) ? 1 : 0;
  mp.ladds = t.ladds ? 1 : 0;
  mp.dsxs_fast = dsxs_only_fast ? 1 : 0;
  mp.adddis_path = kM1AdddisPathAuto;
  mp.canary = opt.q3_canary ? kM1CanaryQ3Cad : kM1CanaryNone;
  mp.mutant = opt.mutant;
  mp.fulcir = t.fulcir;
  mp.icur = t.icur;
  mp.varfr = (t.ibot == 2 || t.ibot == 3) && in.varfr != 0 ? 1 : 0;
  mp.itermx = t.itermx;
  mp.propsc = t.propsc;
  mp.dyndep_itfre = tab.has_dyndep_itfre ? 1 : 0;
  mp.sip_maxit = tab.has_dyndep_itfre ? static_cast<int32_t>(std::lround(t.pnums[13])) : 20;
  mp.pn7 = t.pnums[6];
  mp.sip_reps = tab.has_dyndep_itfre ? t.pnums[11] : 1.e-4f;
  mp.wavage = (t.propsc == 3 && in.have_wavage) ? in.wavage : 0.f;
  mp.pbot4 = (t.ibot == 3) ? in.pbot[3] : 0.f;
  mp.frc_const = (t.ibot == 2) ? in.pbot[1] : ((t.ibot == 3) ? in.pbot[4] : 0.f);
  mp.grav = t.grav;
  mp.pi = t.pi;
  mp.pi2 = 2.f * t.pi;
  mp.ddir = t.ddir;
  mp.frintf = t.frintf;
  mp.frinth = in.frinth;
  mp.rearth = in.rearth;
  mp.psurf1 = in.psurf[0];
  mp.psurf2 = in.psurf[1];
  mp.kteta = 1.f;
  mp.pwind1 = in.pwind[0];
  mp.pwind2 = in.pwind[1];
  mp.pwind3 = in.pwind[2];
  mp.pwind4 = in.pwind[3];
  mp.pwind5 = in.pwind[4];
  mp.pwind6abs = std::fabs(in.pwind[5]);
  mp.pwind9 = in.pwind[8];
  mp.pwind10 = in.pwind[9];
  mp.pwind11 = in.pwind[10];
  mp.pwcap1 = in.pwcap[0];
  mp.pwcap2 = in.pwcap[1];
  mp.pwcap9 = in.pwcap[8];
  mp.pwcap10 = in.pwcap[9];
  mp.pwcap11 = in.pwcap[10];
  mp.brkd = in.pwcap[11];
  mp.pwtail4 = t.pwtail[3];
  mp.pwtail5 = t.pwtail[4];
  mp.pwtail6 = t.pwtail[5];
  mp.pwtail7 = t.pwtail[6];
  mp.pwtail8 = t.pwtail[7];

  tab.precor = (t.iwind >= 3 && t.nstatc == 0 && t.icond != 4);
  tab.precor_saved.iwind = t.iwind;
  tab.precor_saved.iwcap = t.iwcap;
  tab.precor_saved.iquad = t.iquad;
  tab.precor_saved.pn20 = t.pnums[19];
  tab.precor_saved.pn30 = t.pnums[29];

  // Select minimal compile-time kernel mode (kM1ModeWcapProd stays strictly zero-FP64 in prod -> stationary NSTATC=0 only)
  if (t.ladds == 0 || dsxs_only_fast) {
    tab.mode = kM1ModeFast;
  } else if (t.ibot == 0 && t.isurf == 0 && t.iquad == 0 && t.itriad == 0 && mp.limiter == 0 && t.nstatc == 0 && !tab.has_sl &&
             !tab.has_dyndep_itfre) {
    tab.mode = kM1ModeWcapProd;
  } else {
    tab.mode = kM1ModeAdddis;
  }

  // Workspace layout
  const bool need_groww = (t.iwind != 0);
  const bool need_aold = (mp.limiter != 0 || tab.has_dyndep_itfre || dsxs_only_fast);  // SWSIP / dsxs_fast CPU fallback
  mp.ws = m1pos_ws_layout(mdc, msc, need_groww, need_aold, opt.q3_canary, t.itriad, mp.triad, t.iquad == 2, mp.snl2,
                          (t.ladds != 0 && !dsxs_only_fast), tab.has_dyndep_itfre);
  tab.ws_reals = mp.ws.total;

  *out = std::move(tab);
  return true;
}

// =====================================================================================================================
// D-S21-SPEED (lane stage21-fast-rebind): Stage-21 base-topology fast rebind (m1pos_case.h). Every per-hour value is
// produced by the same expression, in the same order, as build_tables / build_m1pos_tables; only depth-independent
// values are taken from the base build.
namespace {

std::atomic<uint64_t> g_rebind_token{0};

// SWAN 41.51 swancom5.ftn:170-192 SWGEOM (KREPTX = 0, 2D, KSPHER = 0) exactly as build_tables evaluates it.
void swgeom_task(const TInput& in, int32_t ix, int32_t iy, int32_t ksx, int32_t ksy, real rdx[2], real rdy[2]) {
  auto X = [&](int32_t i, int32_t j) { return in.xcgrid[static_cast<int64_t>(j - 1) * in.mxc + (i - 1)]; };
  auto Y = [&](int32_t i, int32_t j) { return in.ycgrid[static_cast<int64_t>(j - 1) * in.mxc + (i - 1)]; };
  const float dx1 = X(ix, iy) - X(ix + ksx, iy);
  const float dy1 = Y(ix, iy) - Y(ix + ksx, iy);
  const float dx2 = X(ix, iy) - X(ix, iy + ksy);
  const float dy2 = Y(ix, iy) - Y(ix, iy + ksy);
  const float det = dy2 * dx1 - dy1 * dx2;
  rdx[0] = dy2 / det;
  rdy[0] = -dx2 / det;
  rdx[1] = -dy1 / det;
  rdy[1] = dx1 / det;
}

// Interval of CGO(1) on which every product of the SWPSEL chain CAX = CGO*ECOS, CAY = CGO*ESIN, CAX*RDX(i),
// CAY*RDY(i) is either an exact signed zero (a zero factor) or a NORMAL float of the factors' sign, for axis-aligned
// metrics ((RDX1 == 0 || RDY1 == 0) && (RDX2 == 0 || RDY2 == 0): CAXMID / CAYMID are one such product plus a signed
// zero). Then CAXMID >= 0, CAYMID >= 0 and == 0 depend on the factor signs only, i.e. not on CGO(1). Bounds are
// computed in double from exact float products (2^-100 / 2^100 keep >= 2^24 margin to the normal range).
bool sector_invariance(const real rdx[2], const real rdy[2], const float* ecos, const float* esin, int32_t mdc, double* lo, double* hi) {
  if (!((rdx[0] == 0.f || rdy[0] == 0.f) && (rdx[1] == 0.f || rdy[1] == 0.f))) return false;
  for (int i = 0; i < 2; ++i)
    if (!std::isfinite(rdx[i]) || !std::isfinite(rdy[i])) return false;
  const double kLo = std::ldexp(1.0, -100), kHi = std::ldexp(1.0, 100);
  double l = std::ldexp(1.0, -120), h = kHi;
  auto need = [&](double m) {
    if (m == 0.0) return;
    l = std::max(l, kLo / m);
    h = std::min(h, kHi / m);
  };
  for (int32_t id = 0; id < mdc; ++id) {
    const double e = std::fabs(static_cast<double>(ecos[id])), f = std::fabs(static_cast<double>(esin[id]));
    if (!std::isfinite(e) || !std::isfinite(f)) return false;
    need(e);
    need(f);
    for (int i = 0; i < 2; ++i) {
      need(e * std::fabs(static_cast<double>(rdx[i])));
      need(f * std::fabs(static_cast<double>(rdy[i])));
    }
  }
  if (!(l < h)) return false;
  *lo = l;
  *hi = h;
  return true;
}

}  // namespace

bool m1pos_rebind_template_build(const M1PosInput& in, M1PosTables* base_tab, M1PosRebindTemplate* tpl, std::string* why) {
  auto no = [&](const std::string& m) {
    if (why) *why = "fast rebind template: " + m;
    return false;
  };
  const TInput& t = in.t;
  const M1PosTables& B = *base_tab;
  const TTables& T = B.t;
  if (t.oned != 0 || t.kreptx != 0) return no("ONED / KREPTX deck");
  if (B.has_sl || B.has_dyndep_itfre || B.base.itriad == 1) return no("PROPSC 3 / DYNDEP+ITFRE / ITRIAD 1 tables are depth-coupled");
  if (B.base.mutant != kM1MutNone || T.params.mutant != 0 || !T.mutant_note.empty()) return no("mutant base build");
  if (T.proof_violations != 0 || T.swpsel_errors != 0) return no("base schedule not proven");
  const TInput tv = m1pos_transport_view(t);
  if (tv.propsc != 1 && tv.propsc != 2) return no("PROPSC outside {1, 2}");
  if (T.npoint != t.mcgrd || T.msc != t.msc || T.mdc != t.mdc || t.mxc <= 0 || t.myc <= 0) return no("dimension mismatch");
  for (int s = 0; s < 4; ++s)
    if (!T.exec_sched[s].dag_proven || T.sched[s].order.size() != T.tasks[s].size() || T.level_geom[s].size() != T.tasks[s].size())
      return no("base sweep " + std::to_string(s + 1) + " schedule not proven");
  const int32_t mdc = t.mdc, msc = t.msc;
  const size_t umsc = static_cast<size_t>(msc);
  M1PosRebindTemplate& P = *tpl;
  P = M1PosRebindTemplate{};
  P.tview = tv;
  P.mxc = t.mxc;
  P.myc = t.myc;
  P.mcgrd = t.mcgrd;
  P.mdc = mdc;
  P.msc = msc;
  P.propsc = tv.propsc;
  P.xcgrid = t.xcgrid;
  P.ycgrid = t.ycgrid;
  P.spcsig = t.spcsig;
  P.spcdir = t.spcdir;
  depth_const_init(tv, &P.dc);
  const size_t ngrid = static_cast<size_t>(t.mxc) * static_cast<size_t>(t.myc);
  P.kgrpnt_base.assign(t.kgrpnt, t.kgrpnt + ngrid);
  P.coslat_base = B.coslat;
  P.tanlat_base = B.tanlat;
  P.base_param_ep = T.epoch_key[0].param_epoch;
  const bool sph = t.kspher > 0;
  const float lendeg = sph ? phys::sph_lendeg(in.rearth, t.pi) : 0.f;
  if (sph && B.coslat.size() != static_cast<size_t>(t.mcgrd)) return no("spherical tables missing");
  std::vector<uint8_t> anybin(static_cast<size_t>(mdc));
  for (int s = 0; s < 4; ++s) {
    const sched::SweepBounds& b = tv.sweep[s];
    const std::vector<TTask>& tk = T.tasks[s];
    const size_t n = tk.size();
    std::vector<M1PosRebindTask>& R = P.task[s];
    R.assign(n, M1PosRebindTask{});
    for (size_t j = 0; j < n; ++j) R[static_cast<size_t>(T.sched[s].order[j])].pos = static_cast<int32_t>(j);
    for (size_t i = 0; i < n; ++i) {
      const TTask& k = tk[i];
      M1PosRebindTask& r = R[i];
      for (int c = 0; c < 7; ++c) r.kc[c] = k.k[c];
      r.rank = k.rank;
      r.ix = k.ix;
      r.iy = k.iy;
      // stencil points 2..7 of build_tables (swancom1.ftn:3040-3147 SWOMPU)
      const int32_t ixc[8] = {0, k.ix, k.ix + b.ksx, k.ix, k.ix, k.ix - b.ksx, k.ix + 2 * b.ksx, k.ix};
      const int32_t iyc[8] = {0, k.iy, k.iy, k.iy + b.ksy, k.iy - b.ksy, k.iy, k.iy, k.iy + 2 * b.ksy};
      for (int ic = 2; ic <= 7; ++ic)
        if (ixc[ic] < 1 || ixc[ic] > t.mxc || iyc[ic] < 1 || iyc[ic] > t.myc) r.outside |= static_cast<uint8_t>(1u << ic);
      const real z2[2] = {0, 0};
      for (int c = 0; c < 2; ++c) {
        r.rdx0_f[c] = z2[c];
        r.rdy0_f[c] = z2[c];
      }
      if (sph) phys::sph_scale_metrics(B.coslat[static_cast<size_t>(k.k[0] - 1)], lendeg, r.rdx0_f, r.rdy0_f);
      r.has_geom = (k.k[1] > 1 && k.k[2] > 1) ? 1 : 0;
      if (r.has_geom) {
        swgeom_task(tv, k.ix, k.iy, b.ksx, b.ksy, r.rdx, r.rdy);
        r.geom_finite = (std::isfinite(r.rdx[0]) && std::isfinite(r.rdx[1]) && std::isfinite(r.rdy[0]) && std::isfinite(r.rdy[1])) ? 1 : 0;
        for (int c = 0; c < 2; ++c) {
          r.rdx_f[c] = r.rdx[c];
          r.rdy_f[c] = r.rdy[c];
        }
        if (sph) phys::sph_scale_metrics(B.coslat[static_cast<size_t>(k.k[0] - 1)], lendeg, r.rdx_f, r.rdy_f);
        ++P.ntasks_geom;
        double lo = 0.0, hi = -1.0, lo2 = 0.0, hi2 = -1.0;
        bool inv = r.geom_finite && sector_invariance(r.rdx, r.rdy, T.ecos.data(), T.esin.data(), mdc, &lo, &hi);
        if (inv && sph) {
          inv = sector_invariance(r.rdx_f, r.rdy_f, T.ecos.data(), T.esin.data(), mdc, &lo2, &hi2);
          lo = std::max(lo, lo2);
          hi = std::min(hi, hi2);
          inv = inv && lo < hi;
        }
        const float cref = 1.f;
        if (inv && lo <= static_cast<double>(cref) && static_cast<double>(cref) <= hi) {
          int64_t e = 0, z = 0;
          r.idtot = swpsel_sector_exact(tv, T.ecos.data(), T.esin.data(), cref, r.rdx, r.rdy, anybin, &r.idcmin, &r.idcmax, &e, &z);
          r.sec_errors = static_cast<int32_t>(e);
          r.sec_zeros = static_cast<int32_t>(z);
          if (r.idtot > 0)
            for (int32_t id = 0; id < mdc; ++id) {
              if (!anybin[static_cast<size_t>(id)]) continue;
              if (id < 64) r.mask_lo |= (UINT64_C(1) << id);
              else if (id < 128) r.mask_hi |= (UINT64_C(1) << (id - 64));
            }
          bool sph_ok = true;
          if (sph)
            for (int32_t id = 0; id < mdc && sph_ok; ++id)
              sph_ok = phys::t_anybin(cref, T.ecos[static_cast<size_t>(id)], T.esin[static_cast<size_t>(id)], r.rdx, r.rdy) ==
                       phys::t_anybin(cref, T.ecos[static_cast<size_t>(id)], T.esin[static_cast<size_t>(id)], r.rdx_f, r.rdy_f);
          if (sph_ok) {
            r.sec_cached = 1;
            r.cg_lo = lo;
            r.cg_hi = hi;
            ++P.ntasks_cached;
          }
        }
      }
      // self-check against the base build (same expressions): the base's active tasks carry exactly these metrics
      const bool active = !(k.flags & (kTDry | kTNoUpwind));
      const real* ex = active ? r.rdx_f : r.rdx0_f;
      const real* ey = active ? r.rdy_f : r.rdy0_f;
      if (std::memcmp(ex, k.rdx, sizeof(k.rdx)) != 0 || std::memcmp(ey, k.rdy, sizeof(k.rdy)) != 0)
        return no("sweep " + std::to_string(s + 1) + " task " + std::to_string(i) + " metrics differ from the base build");
      if (active && !(k.flags & kTNoBins) && r.sec_cached) {
        const float cgo11 = T.cgo[static_cast<size_t>(k.k[0] - 1) * umsc];
        if (static_cast<double>(cgo11) >= r.cg_lo && static_cast<double>(cgo11) <= r.cg_hi &&
            (r.idcmin != k.idcmin || r.idcmax != k.idcmax))
          return no("sweep " + std::to_string(s + 1) + " task " + std::to_string(i) + " cached sector differs from the base build");
      }
    }
  }
  P.base = B;
  // per-hour arrays are rewritten by every m1pos_fast_rebind: keep only the depth-independent structure
  for (std::vector<real>* v : {&P.base.t.kwave, &P.base.t.cgo, &P.base.t.sinh2, &P.base.t.cloc, &P.base.t.cgo_div_cloc, &P.base.dep2})
    std::vector<real>().swap(*v);
  std::vector<uint8_t>().swap(P.base.t.conv_mask);
  std::vector<SbotEntry>().swap(P.base.sbot);
  for (int s = 0; s < 4; ++s) {
    std::vector<TTask>().swap(P.base.t.tasks[s]);
    std::vector<TTask>().swap(P.base.t.level_tasks[s]);
    std::vector<TTaskGeom>().swap(P.base.t.level_geom[s]);
    std::vector<TTaskState>().swap(P.base.t.level_state[s]);
  }
  P.base.forcing = M1PosForcing{};
  P.token = ++g_rebind_token;
  P.base.sched_token = P.token;
  base_tab->sched_token = P.token;
  return true;
}

bool m1pos_fast_rebind(const M1PosRebindTemplate& P, const M1PosInput& in, const M1PosBuildOptions& opt, M1PosTables* out,
                       M1PosRebindScratch* scr, std::string* why) {
  auto no = [&](const std::string& m) {
    out->sched_token = 0;
    out->rebind_stamp = 0;
    if (why) *why = m;
    if (scr) {
      ++scr->fallback;
      scr->prev_valid = false;
    }
    return false;
  };
  if (P.token == 0) return no("no template");
  const TInput& t = in.t;
  if (opt.mutant != kM1MutNone || opt.q3_canary || opt.tb.mutant_sprosd_dep2 || opt.tb.mutant_early_task || opt.tb.mutant_drop_edge ||
      opt.tb.allow_unproven || (opt.force_generic_adddis && out->base.dsxs_fast != 0))
    return no("mutant / canary / generic-adddis build options");
  if (t.mxc != P.mxc || t.myc != P.myc || t.mcgrd != P.mcgrd || t.mdc != P.mdc || t.msc != P.msc || t.xcgrid != P.xcgrid ||
      t.ycgrid != P.ycgrid || t.spcsig != P.spcsig || t.spcdir != P.spcdir || t.grid.kgrpnt != t.kgrpnt || t.compda == nullptr)
    return no("hour input does not borrow the template's base arrays");
  const int32_t np = t.mcgrd, mdc = t.mdc, msc = t.msc;
  const size_t unp = static_cast<size_t>(np), umsc = static_cast<size_t>(msc), ntab = unp * umsc;
  const size_t ngrid = static_cast<size_t>(t.mxc) * static_cast<size_t>(t.myc);
  const bool same_kg = (t.kgrpnt == P.kgrpnt_base.data()) ||
                       std::memcmp(t.kgrpnt, P.kgrpnt_base.data(), ngrid * sizeof(int32_t)) == 0;
  // KGRPNT_h subset proof + active-slot table: every cell keeps its base slot or is 1 (stage21_bind_wet_mask)
  const uint8_t* on = nullptr;
  if (!same_kg) {
    scr->slot_on.assign(unp, uint8_t(0));
    for (size_t g = 0; g < ngrid; ++g) {
      const int32_t kh = t.kgrpnt[g], kb = P.kgrpnt_base[g];
      if (kh != kb && kh != 1) return no("KGRPNT_h is not a subset of KGRPNT_base");
      if (kh > 1 && kh <= np) scr->slot_on[static_cast<size_t>(kh - 1)] = 1;
    }
    on = scr->slot_on.data();
  }
  auto ph_t = std::chrono::steady_clock::now();
  auto ph = [&](int i) {
    const auto n = std::chrono::steady_clock::now();
    scr->phase_ms[i] += std::chrono::duration<double, std::milli>(n - ph_t).count();
    ph_t = n;
  };
  const uint64_t in_stamp = out->rebind_stamp;
  out->rebind_stamp = 0;  // the per-hour fields are rewritten from here on: no delta reference until success
  if (out->sched_token != P.token) {
    *out = P.base;  // structure (schedules, constants) of the template; per-hour arrays are refilled below
    out->sched_token = 0;
  }
  M1PosTables& tab = *out;
  TTables& T = tab.t;
  const TInput& tv = P.tview;
  const float depmin = t.depmin;
  const float* dep1 = t.col(t.jdp1);
  const float* dep2 = t.col(t.jdp2);
  if (depmin != P.dc.depmin || t.grav != P.dc.grav) return no("DEPMIN / GRAV differ from the template");

  ph(0);
  // ---- SWAPAR / SINTGRL / SPROSD depth tables (build_tables) + SBOT depth factor (build_m1pos_tables) --------------
  for (int a = 0; a < 4; ++a) T.kscip_arms[a] = 0;
  T.kwave.resize(ntab);
  T.cgo.resize(ntab);
  T.sinh2.resize(ntab);
  T.cloc.resize(ntab);
  T.cgo_div_cloc.resize(ntab);
  tab.dep2.assign(dep2, dep2 + np);
  const int32_t ibot = t.ibot;
  const bool sbot12 = (ibot == 1 || ibot == 2 || ibot == 3);
  if ((ibot == 2 || ibot == 3) && in.pbot.size() < 5) return no("PBOT with fewer than 5 elements for IBOT 2/3");
  const float cfbot = (ibot == 1) ? in.pbot[2] / (t.grav * t.grav) : 0.f;
  if (sbot12) tab.sbot.resize(ntab);
  else tab.sbot.clear();
  tab.sbot_on = 0;
  scr->sinh_kd.resize(umsc);
  float* const sk = scr->sinh_kd.data();
  for (int32_t k = 0; k < np; ++k) {
    const size_t o = static_cast<size_t>(k) * umsc;
    const float d = dep2[k];
    depth_row_exact(P.dc, d, &T.kwave[o], &T.cgo[o], &T.sinh2[o], &T.cloc[o], &T.cgo_div_cloc[o], sk, T.kscip_arms);
    if (!sbot12) continue;
    SbotEntry* sb = &tab.sbot[o];
    if (!(d > depmin) || !(d > 0.f)) {
      for (int32_t is = 0; is < msc; ++is) sb[is] = SbotEntry{0.f, 0};
      continue;
    }
    for (int32_t is = 0; is < msc; ++is) {
      // swancom2.ftn:517-523: KD = KWAVE*DEP2 (the product depth_row_exact clamps); KD < 10 => MIN(30, KD) == KD and
      // sk[is] == SINH(KD) of the same libm call
      const float kd = T.kwave[o + static_cast<size_t>(is)] * d;
      if (kd < 10.f) {
        const float q = t.spcsig[is] / sk[is];
        SbotEntry& e = sb[is];
        e.facb = (ibot == 1) ? cfbot * (q * q) : q * q;
        e.on = 1;
        if (!std::isfinite(e.facb)) return no("non-finite SBOT factor");
        ++tab.sbot_on;
      } else {
        sb[is] = SbotEntry{0.f, 0};
      }
    }
  }
  if ((ibot == 2 || ibot == 3) && in.varfr != 0) {
    if (!in.have_jfrc2 || in.jfrc2 < 2 || in.jfrc2 > t.mcmvar) return no("VARFR without a valid JFRC2");
    const float* fr = t.col(in.jfrc2);
    tab.frcoef.assign(fr, fr + np);
  }
  ph(1);
  // conv mask: bit 1 = wet (DEP2 > DEPMIN), bit 0 = referenced by KGRPNT (build_tables, same loops)
  T.conv_mask.assign(unp, uint8_t(0));
  for (int32_t k = 0; k < np; ++k)
    if (dep2[k] > depmin) T.conv_mask[static_cast<size_t>(k)] |= uint8_t(2);
  for (size_t g = 0; g < ngrid; ++g) {
    const int32_t k1 = t.kgrpnt[g];
    if (k1 >= 1 && k1 <= np) T.conv_mask[static_cast<size_t>(k1 - 1)] |= uint8_t(1);
  }
  // ---- epoch keys (ADR-0006 §3) ----------------------------------------------------------------------------------
  const uint64_t depth_ep = tables_depth_epoch(t, false);  // DEPMIN, DEP1, DEP2 of the hour (= the transport view's)
  const uint64_t param_ep = same_kg ? P.base_param_ep : [&]() {
    TInput pv = tv;
    pv.kgrpnt = t.kgrpnt;
    pv.compda = t.compda;
    return tables_param_epoch(pv);
  }();
  ph(2);
  // ---- tasks (build_tables task loop; SWGEOM from the template, SWPSEL reused only when CGO(1)-invariant) ---------
  // A task record is a function of the template (static) and, per hour, of: the state of its seven stencil slots
  // (DEP2 <= DEPMIN, DEP1 <= DEPMIN, slot masked) and, for an active task, of whether its CGO(1) lies in the cached
  // sector's invariance interval (else of CGO(1) itself: exact SWPSEL). Delta pass: when *out holds this scratch's
  // previous successful result (same object, same stamp), a task whose seven slot states are unchanged and whose
  // sector is cached-and-in-interval (now and at its last evaluation) keeps its records; every other task is rebuilt.
  T.swpsel_errors = 0;
  T.swpsel_zero = 0;
  T.sectors = 0;
  T.sector_single = 0;
  T.max_sector_dirs = 0;
  const bool sph = t.kspher > 0;
  int64_t live_tasks = 0;
  scr->anybin.resize(static_cast<size_t>(mdc));
  const float* ecos = T.ecos.data();
  const float* esin = T.esin.data();
  const int32_t propsc = P.propsc;
  const int32_t icmax = (propsc != 1) ? 7 : 5;
  scr->cur_state.resize(unp);
  for (size_t k = 0; k < unp; ++k)
    scr->cur_state[k] = static_cast<uint8_t>((dep2[k] <= depmin ? 1u : 0u) | (dep1[k] <= depmin ? 2u : 0u) |
                                             ((on && k > 0 && !on[k]) ? 4u : 0u));
  bool delta = scr->prev_valid && scr->prev_out == out && in_stamp != 0 && scr->prev_stamp == in_stamp &&
               scr->prev_token == P.token && scr->prev_state.size() == unp;
  for (int s = 0; s < 4 && delta; ++s) delta = scr->task_exact[s].size() == P.task[s].size() && T.tasks[s].size() == P.task[s].size();
  scr->prev_valid = false;
  // chg[k] = slot k changed state since the previous hour (all 1 without a valid previous result)
  scr->prev_state.resize(unp);
  uint8_t* const chg = scr->prev_state.data();
  for (size_t k = 0; k < unp; ++k) chg[k] = delta ? static_cast<uint8_t>(chg[k] != scr->cur_state[k]) : uint8_t(1);
  int64_t rebuilt = 0;
  for (int s = 0; s < 4; ++s) {
    T.epoch_key[s] = TTaskEpochKey{depth_ep, UINT64_C(0), param_ep, s};
    T.max_sector_dirs_sweep[s] = 0;
    const std::vector<M1PosRebindTask>& R = P.task[s];
    const size_t n = R.size();
    T.tasks[s].resize(n);
    T.level_tasks[s].resize(n);
    T.level_geom[s].resize(n);
    T.level_state[s].resize(n);
    scr->task_exact[s].resize(n);
    uint8_t* const texact = scr->task_exact[s].data();
    // sector counters of an active record (build_tables: sectors, max_sector_dirs(_sweep), sector_single)
    auto count = [&](int32_t idtot) {
      if (idtot > 0) {
        ++T.sectors;
        if (idtot > T.max_sector_dirs_sweep[s]) T.max_sector_dirs_sweep[s] = idtot;
        if (idtot > T.max_sector_dirs) T.max_sector_dirs = idtot;
      }
      if (idtot == 1) ++T.sector_single;
    };
    for (size_t i = 0; i < n; ++i) {
      const M1PosRebindTask& r = R[i];
      if (delta && !texact[i]) {
        uint8_t c = 0;
        for (int cc = 0; cc < 7; ++cc) c |= chg[static_cast<size_t>(r.kc[cc] - 1)];
        if (!c) {
          const TTask& old = T.tasks[s][i];
          if (old.flags & (kTDry | kTNoUpwind)) {  // inactive record: no sector, no CGO dependence
            live_tasks += (r.kc[0] <= 1 || (scr->cur_state[static_cast<size_t>(r.kc[0] - 1)] & 4u)) ? 0 : 1;
            continue;
          }
          const float cgo11 = T.cgo[static_cast<size_t>(old.k[0] - 1) * umsc];
          if (r.sec_cached && static_cast<double>(cgo11) >= r.cg_lo && static_cast<double>(cgo11) <= r.cg_hi) {
            ++live_tasks;
            T.swpsel_errors += r.sec_errors;
            T.swpsel_zero += r.sec_zeros;
            count((old.flags & kTNoBins) ? 0 : r.idtot);
            continue;
          }
        }
      }
      ++rebuilt;
      TTask tk{};
      tk.ix = r.ix;
      tk.iy = r.iy;
      tk.idcmin = 9;
      tk.idcmax = -9;
      uint64_t mask_lo = 0, mask_hi = 0;
      texact[i] = 0;
      int32_t kc[8];
      kc[0] = 1;
      for (int c = 0; c < 7; ++c) {
        const int32_t kb = r.kc[c];
        kc[c + 1] = (on && kb > 1 && !on[static_cast<size_t>(kb - 1)]) ? 1 : kb;
      }
      const bool orphan = (kc[1] <= 1);  // own cell masked: the hour's visitation has no such task
      if (orphan) {
        // no-op task (kTNoUpwind early return): reads and writes nothing, exactly like an unvisited cell
        for (int c = 0; c < 7; ++c) tk.k[c] = r.kc[c];
        tk.rank = r.rank;
        tk.flags = kTNoUpwind;
        for (int c = 0; c < 2; ++c) {
          tk.rdx[c] = r.rdx0_f[c];
          tk.rdy[c] = r.rdy0_f[c];
        }
      } else {
        ++live_tasks;
        tk.rank = r.rank;  // serial visit rank of the grid loop (sched::serial_visitation counts every cell): mask-independent
        int32_t propsl = propsc;
        for (int ic = 2; ic <= 7; ++ic) {
          if (r.outside & (1u << ic)) {
            if (ic <= icmax) {
              if (ic <= 3) propsl = 0;
              else if (propsc > 1) propsl = 1;
            }
          }
          if (ic <= icmax && propsc > 1) {
            if (dep2[kc[ic] - 1] <= depmin) propsl = 1;
          }
        }
        for (int ic = 1; ic <= 7; ++ic) tk.k[ic - 1] = kc[ic];
        bool active = false;
        if (dep2[kc[1] - 1] <= depmin) {
          tk.flags = kTDry;  // swancom1.ftn:3289
        } else if (kc[2] <= 1 || kc[3] <= 1) {
          tk.flags = kTNoUpwind;  // swancom1.ftn:3299-3300
        } else {
          active = true;
          if (!r.has_geom || !r.geom_finite) return no("task metrics unavailable or non-finite");
          const float cgo11 = T.cgo[static_cast<size_t>(kc[1] - 1) * umsc];
          int32_t idtot;
          if (r.sec_cached && static_cast<double>(cgo11) >= r.cg_lo && static_cast<double>(cgo11) <= r.cg_hi) {
            idtot = r.idtot;
            tk.idcmin = r.idcmin;
            tk.idcmax = r.idcmax;
            T.swpsel_errors += r.sec_errors;
            T.swpsel_zero += r.sec_zeros;
            if (idtot > 0) {
              mask_lo = r.mask_lo;
              mask_hi = r.mask_hi;
            }
          } else {
            ++scr->exact_swpsel;
            texact[i] = 1;
            idtot = swpsel_sector_exact(tv, ecos, esin, cgo11, r.rdx, r.rdy, scr->anybin, &tk.idcmin, &tk.idcmax, &T.swpsel_errors,
                                        &T.swpsel_zero);
            if (idtot > 0)
              for (int32_t id = 0; id < mdc; ++id) {
                if (!scr->anybin[static_cast<size_t>(id)]) continue;
                if (id < 64) mask_lo |= (UINT64_C(1) << id);
                else if (id < 128) mask_hi |= (UINT64_C(1) << (id - 64));
              }
            if (sph)  // build_m1pos_tables spherical sector invariance check (swancom5.ftn:197-206 scaling)
              for (int32_t id = 0; id < mdc; ++id)
                if (phys::t_anybin(cgo11, ecos[id], esin[id], r.rdx, r.rdy) != phys::t_anybin(cgo11, ecos[id], esin[id], r.rdx_f, r.rdy_f))
                  return no("spherical metric scaling changes SWPSEL sector");
          }
          if (idtot <= 0) tk.flags |= kTNoBins;
          count(idtot);
          // swancom5.ftn:1422-1426 SPROSD guard on DEP1 of the five-point stencil
          bool cadzero = false;
          for (int ic = 1; ic <= 5; ++ic) cadzero = cadzero || kc[ic] == 1 || dep1[kc[ic] - 1] <= depmin;
          if (cadzero) tk.flags |= kTCadZero;
          if (propsl == 2) tk.flags |= kTSordup;
        }
        const real* fx = active ? r.rdx_f : r.rdx0_f;
        const real* fy = active ? r.rdy_f : r.rdy0_f;
        for (int c = 0; c < 2; ++c) {
          tk.rdx[c] = fx[c];
          tk.rdy[c] = fy[c];
        }
      }
      const size_t p = static_cast<size_t>(r.pos);
      T.tasks[s][i] = tk;
      T.level_tasks[s][p] = tk;
      T.level_geom[s][p] = task_geom_of(tk);
      T.level_state[s][p] = task_state_of(tk, mask_lo, mask_hi);
    }
  }
  scr->tasks_rebuilt += rebuilt;
  ph(3);
  if (T.swpsel_errors != 0 || T.swpsel_zero != 0 || T.sector_single != 0) return no("SWPSEL arm refused by build_tables");
  if (tables_first_nonfinite_f32(T.kwave.data(), static_cast<int64_t>(ntab)) >= 0 ||
      tables_first_nonfinite_f32(T.cgo.data(), static_cast<int64_t>(ntab)) >= 0 ||
      tables_first_nonfinite_f32(T.sinh2.data(), static_cast<int64_t>(ntab)) >= 0)
    return no("non-finite depth table");
  // ---- spherical tables of the hour's KGRPNT (phys::sph_point_tables: slots not referenced keep 0) ----------------
  if (sph) {
    tab.coslat.resize(unp);
    tab.tanlat.resize(unp);
    tab.dspher_points = 0;
    for (size_t k = 0; k < unp; ++k) {
      const bool keep = (on == nullptr) || on[k];
      tab.coslat[k] = keep ? P.coslat_base[k] : 0.f;
      tab.tanlat[k] = keep ? P.tanlat_base[k] : 0.f;
      tab.dspher_points += (tab.coslat[k] != 0.f);
    }
    // build_m1pos_tables counts MDC per patched record of level_geom, level_tasks and tasks (K(1) > 1)
    tab.sph_checked = 3 * static_cast<int64_t>(mdc) * live_tasks;
  }
  ph(4);
  // ---- forcing epoch ----------------------------------------------------------------------------------------------
  if (opt.skip_forcing && t.iwind != 0) {
    tab.forcing.wpt.clear();
    tab.forcing.dirdis.clear();
    tab.forcing.fz_halfp.clear();
    tab.forcing.fz_f2pow.clear();
    tab.forcing.fz_fac2.clear();
    tab.forcing.frozen_p_ok = t.iwcap == 7 && math::frozen::can_freeze_westhuysen_p(t.iwind, in.idrag);
  } else {
    const float* wx_col = (t.iwind != 0 && in.varwi != 0) ? t.col(in.jwx2) : nullptr;
    const float* wy_col = (t.iwind != 0 && in.varwi != 0) ? t.col(in.jwy2) : nullptr;
    std::string ferr;
    if (!build_m1pos_forcing(in, T, wx_col, wy_col, in.u10, in.wdic, in.varwi != 0, &tab.forcing, &ferr)) return no(ferr);
  }
  // ---- SWSNL2 sector proof of the hour's tasks (build_m1pos_tables IQUAD = 2) ---------------------------------------
  tab.snl2_sector_tasks = 0;
  if (t.iquad == 2) {
    const Snl2Const& q = tab.base.snl2;
    const Snl2CompactGeom cg = snl2_compact_geom(q, mdc);
    for (int s = 0; s < 4; ++s) {
      for (const TTaskState& st : T.level_state[s]) {
        if (st.flags & (kTDry | kTNoUpwind | kTNoBins)) continue;
        ++tab.snl2_sector_tasks;
        const int32_t lo = st.idcmin, hi = st.idcmax;
        if (lo < 1 - mdc || hi > mdc || hi < lo || hi - lo + 1 > mdc) return no("SWSNL2 sector outside -MDC+1..MDC");
        if (lo == 1 && hi == mdc) return no("SWSNL2 full-circle PERCIR sector");
        const int32_t idlow = lo - cg.maxd, idhgh = hi + cg.maxd;
        if (idlow < q.mdc4mi || idhgh > q.mdc4ma) return no("SWSNL2 RANGE4 bounds exceeded");
        if (idlow - cg.maxd - 1 + mdc < 0) return no("SWSNL2 negative MOD argument");
        if ((idhgh + cg.maxd) - (idlow - cg.maxd) + 1 > cg.ue_w) return no("SWSNL2 compact UE width exceeded");
        if (idhgh - idlow + 1 > cg.sa_w) return no("SWSNL2 compact SA width exceeded");
      }
    }
  }
  ph(5);
  tab.sched_token = P.token;
  tab.rebind_stamp = ++g_rebind_token;
  scr->prev_state.swap(scr->cur_state);  // this hour's slot states become the delta reference of the next call
  scr->prev_stamp = tab.rebind_stamp;
  scr->prev_out = out;
  scr->prev_token = P.token;
  scr->prev_valid = true;
  ++scr->fast;
  return true;
}

M1PosParams m1pos_iter_params(const M1PosTables& tab, int32_t iter, int32_t canary, bool frozen_p, int32_t adddis_path) {
  M1PosParams p = tab.base;
  if (tab.precor && iter == 1 && p.mutant != kM1MutPrecorDrop) {
    // SWAN 41.51 swancom1.ftn:1619-1636: ALL FIVE PRECOR iter-1 overrides
    p.iwind = 2;
    p.iwcap = 0;
    p.iquad = 0;
    p.pn20 = 1.e22f;
    p.pn30 = 0.f;
    p.limiter = 0;
    p.wvar = 0;
    p.dirdis_pow = 1;  // ITER == 1 && IGEN == 3
  } else if (tab.precor && iter >= 2) {
    // SWAN 41.51 swancom1.ftn:1637-1642: restore ALL FIVE from saved user state
    p.iwind = tab.precor_saved.iwind;
    p.iwcap = tab.precor_saved.iwcap;
    p.iquad = tab.precor_saved.iquad;
    p.pn20 = tab.precor_saved.pn20;
    p.pn30 = tab.precor_saved.pn30;
    p.limiter = (p.pn20 < 100.f && tab.t.msc > 3) ? 1 : 0;
    p.wvar = p.iwind >= 3 ? 1 : 0;
    p.dirdis_pow = 0;
  }
  p.canary = canary;
  p.frozen_p = (frozen_p && tab.forcing.frozen_p_ok && p.iwcap == 7) ? 1 : 0;
  p.adddis_path = adddis_path;
  // Re-attach mutant flags to TriadConst & Snl2Const (triad.h: 2=DCTA swap, 3=LTA Ursell; snl2.h: 1=DIA sign)
  p.triad.mutant = (p.mutant == kM1MutDctaSwap) ? 2 : (p.mutant == kM1MutLtaUrsell ? 3 : 0);
  p.snl2.mutant = (p.mutant == kM1MutSnl2Sign) ? 1 : 0;
  return p;
}

void m1pos_dcta_qtl2_ref_point(const M1PosTables& tab, int32_t msc, const float* spcsig, float grav, float dep, float depmin,
                               real* out_qtl2) {
  const int32_t m4 = tab.base.triad.msc4d;
  const float p = tab.base.triad.ptriad[1];
  for (int32_t i = 0; i < 2 * m4; ++i) out_qtl2[i] = 0.f;
  if (!(dep > depmin)) return;
  std::vector<float> kw(static_cast<size_t>(msc)), cg(static_cast<size_t>(msc));
  kscip1(msc, spcsig, dep, grav, kw.data(), cg.data());
  int32_t j = 0;
  for (int32_t is1 = 1; is1 <= msc; ++is1) {
    const float k1 = kw[static_cast<size_t>(is1 - 1)], cg1 = cg[static_cast<size_t>(is1 - 1)];
    for (int32_t is2 = is1 + 1; is2 <= msc; ++is2) {
      const float k2 = kw[static_cast<size_t>(is2 - 1)], cg2 = cg[static_cast<size_t>(is2 - 1)];
      const float wis = tab.qtl1[static_cast<size_t>(j)];
      const int32_t is3 = static_cast<int32_t>(tab.qtl1[static_cast<size_t>(j + m4)]);
      if (is3 > 0) {
        const float k3 = (1.f - wis) * kw[static_cast<size_t>(is3 - 1)] + wis * kw[static_cast<size_t>(is3)];
        const float km = (k1 + k2 + k3) / 3.f;
        float a = km * dep;
        float ft;
        if (a > 6.f) {
          ft = 1.f / a;
        } else {
          a = a * a;
          ft = 1.f / (1.f + a / (3.f + a / (5.f + a / (7.f + a / (9.f + a / 11.f)))));
        }
        const float f4 = powi4(ft);
        out_qtl2[j] = f4 * cg1 * std::pow(k1, p);
        out_qtl2[j + m4] = f4 * cg2 * std::pow(k2, p);
      }
      ++j;
    }
  }
}

std::string m1pos_uncovered_events(const unsigned long long cnt[kM1NumCounters]) {
  std::string s;
  for (int32_t i = 0; i < kM1NumUncovered; ++i) {
    const int32_t id = kM1Uncovered[i];
    if (cnt[id] != 0ull)
      s += (s.empty() ? "" : ", ") + std::string(m1pos_counter_name(id)) + ": " + std::to_string(cnt[id]);
  }
  return s;
}

uint64_t m1pos_budget_bytes(int32_t ncase, int32_t nforcing, int32_t npoint, int32_t mdc, int32_t msc, int32_t ncols_dev,
                            int32_t ws_reals, int32_t max_width, bool has_sbot, bool has_sph, bool has_wind, bool has_wcap,
                            int32_t itriad, int32_t msc4d, int32_t af11_len, bool has_ac1, bool has_dyndep_itfre, bool has_sl,
                            int32_t ndepth, int32_t iquad, uint64_t xnl_plan_bytes) {
  const uint64_t b = static_cast<uint64_t>(ncase > 0 ? ncase : 1);
  const uint64_t bf = static_cast<uint64_t>(nforcing > 0 ? nforcing : 1);
  const uint64_t gd = static_cast<uint64_t>(ndepth > 1 ? ndepth : 1);
  const uint64_t np = static_cast<uint64_t>(npoint > 0 ? npoint : 0);
  const uint64_t umdc = static_cast<uint64_t>(mdc > 0 ? mdc : 0), umsc = static_cast<uint64_t>(msc > 0 ? msc : 0);
  const uint64_t nb = umdc * umsc;
  const uint64_t rs = sizeof(real);
  // one arena region: rounded up to the arena's 256-byte alignment (core/arena.h reserve)
  auto al = [](uint64_t n) { return (n + 255ull) & ~255ull; };
  uint64_t bytes = 0;
  // per-case state: AC2 (+ optional AC1 for nonstationary), columns, case states, convergence history + summary, conv record
  bytes += al(b * np * nb * rs);
  if (has_ac1) bytes += al(b * np * nb * rs);
  bytes += al(b * static_cast<uint64_t>(ncols_dev > 0 ? ncols_dev : 0) * np * rs);
  bytes += al(b * sizeof(M1PosCaseState));
  bytes += al(b * static_cast<uint64_t>(phys::kConvNumArrays) * np * rs);
  bytes += al(b * sizeof(phys::ConvCaseSummary));
  bytes += al(gd * (np > 0 ? np : 1));  // conv mask [gd][k] (uint8)
  bytes += al(b * np * 2 * rs);
  // depth/grid tables (gd = 1 shared or gd = B heterogeneous depth epochs): DEP2, KWAVE / CGO / SINH2,
  // CLOC + CGO/CLOC (SMEM-tile SPROSD tables), spectral tables, 4 sweep views, task geometry/state (<= np tasks per sweep)
  bytes += al(gd * np * rs);
  bytes += 3 * al(gd * np * umsc * rs);
  bytes += 2 * al(gd * np * umsc * rs);
  bytes += al(static_cast<uint64_t>(7 * msc + 2 * mdc) * rs);
  bytes += al(4 * sizeof(phys::M1PosFastViews));
  bytes += 4 * (al(gd * np * sizeof(TTaskGeom)) + al(gd * np * sizeof(TTaskState)));
  if (has_sbot) bytes += al(gd * np * umsc * sizeof(SbotEntry)) + al(gd * np * rs);  // + IBOT 2/3 VARFR FRCOEF [gd][k]
  if (has_sph) bytes += 2 * al(np * rs);
  if (has_dyndep_itfre) bytes += al(np * umsc * rs);  // SPROSD CAS [k][msc]
  if (has_sl) bytes += al(np * umsc * rs) + 4 * al(np * sizeof(M1PosSlTask));  // optional CGO_DEP1 [k][msc] + 4x M1PosSlTask
  // forcing-epoch tables (bf = 1 shared or bf = B distinct)
  if (has_wind) {
    bytes += al(bf * np * sizeof(M1PosWPoint));
    bytes += al(bf * np * umdc * rs);
  }
  if (has_wcap) bytes += 3 * al(bf * np * umsc * rs);
  // nonlinear tables: AF11, LTA QTL2 [gd][k][2*msc], DCTA QTL1 [2*msc4d] + pair_is1/pair_is2 [msc4d]
  if (af11_len > 0) bytes += al(static_cast<uint64_t>(af11_len) * rs);
  if (itriad == 1) bytes += al(gd * np * 2 * umsc * rs);
  if (itriad == 5 && msc4d > 0) {
    const uint64_t m4 = static_cast<uint64_t>(msc4d);
    bytes += al(2 * m4 * rs) + 2 * al(m4 * sizeof(int16_t));
    // stored DCTA QTL2 allowance (the executors store it only under the soft cap; above it they run OTF)
    const uint64_t q2 = gd * np * 2 * m4 * rs;
    if (q2 <= kM1Qtl2StoredSoftCapBytes) bytes += al(q2);
  }
  // cuda queue executor schedule (executor_cuda.cuh plan_and_reserve, review #30 Class-B #2 D-30-B2): "queue slots" +
  // "queue dependency counters" = inst = B * maxtasks int32 each (maxtasks <= np), and per sweep "queue indegrees"
  // (n + 1), "queue roots" (<= n + 1) and the successors: fixed form 2n + 2 (BSBT succ2, <= 2 per task) or CSR index
  // n + 1 + entries; SORDUP (upwind depth 2) reaches <= 4 successors per task ([M] 3.75 / task on m3_ibot2_collins_varfr,
  // review m3-varcf-b1 B1 = D-34-B1): the term is 4n + 2 words, <= 28 B per task + 3 regions of slack
  const uint64_t csr_deg = has_sl ? 6ull : 4ull;  // upwind_depth=3 S&L reaches <= 6 successors/task vs <= 4 for SORDUP
  bytes += 2 * al(b * np * sizeof(int32_t));
  bytes += 4 * (al((np + 1) * sizeof(int32_t)) + al((np + 1) * sizeof(int32_t)) + al((np + 1) * sizeof(int32_t)) +
                al((csr_deg * np + 2) * sizeof(int32_t)));
  // ADR-0008 hoisted 2-Ring XNL/WRT (IQUAD=51/52/53): MEMNL4 [B][np][nb] + resident 2-Ring slab + worklist/pt_gen (0 B/pt pair scratch!)
  if (iquad == 51 || iquad == 52 || iquad == 53) {
    bytes += al(b * np * nb * rs);
    if (xnl_plan_bytes > 0) bytes += al(xnl_plan_bytes);
    bytes += al(b * np * (12ull * sizeof(int32_t) + rs + sizeof(uint8_t) + sizeof(uint32_t) + sizeof(uint64_t)) + 4096ull);
  }
  // worker scratch slots (capped at min(max_width * b, 2048) workers on device) + 64 MiB alignment/schedule slack
  const uint64_t slots = std::min<uint64_t>(static_cast<uint64_t>(max_width > 0 ? max_width : 1) * b, 2048ull);
  bytes += slots * static_cast<uint64_t>(ws_reals + 2 * kSlotGuard) * rs;
  bytes += 64ull * 1024ull * 1024ull;
  return bytes;
}

}  // namespace swg
