// Host side of the unified M1-POS / M1-POS+ slice (lane m1b-m1pos-integrate).
// Compiled with -ffp-contract=off in BOTH strict and prod profiles (cmake/m1pos_targets.cmake):
// frozen host tables are part of the strict reference.
#include "point/m1pos_case.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "abi/swg.h"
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

  // Transport base checks with every M1b option masked (fail closed on anything else!)
  {
    TInput tt = t;
    if (tt.itest == 0 || tt.itest == 1) tt.itest = 1;  // Canairy decks have ITEST=0; Haringvliet has ITEST=1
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

  if (t.nstatc != 0) return no("nonstationary run (M1-POS is stationary)");
  if (t.sigpow == nullptr) return no("SIGPOW not exported by the host");
  if (!(P(30) >= 0.f)) return no("negative PNUMS(30) under-relaxation");

  // Supported M1b option domains
  if (t.ibot < 0 || t.ibot > 3) return no("IBOT not in {0, 1, 2, 3}");
  if (t.isurf != 0 && t.isurf != 1) return no("ISURF not in {0, 1}");
  if (t.iquad != 0 && t.iquad != 2) return no("IQUAD not in {0, 2}");
  if (t.itriad != 0 && t.itriad != 1 && t.itriad != 5) return no("ITRIAD not in {0, 1, 5}");
  if (t.iwind != 0 && t.iwind != 5) return no("IWIND not in {0, 5}");
  if (t.iwcap != 0 && t.iwcap != 7) return no("IWCAP not in {0, 7}");
  if ((t.iwind == 5) != (t.iwcap == 7)) return no("IWIND=5 requires IWCAP=7 and vice versa");
  if (t.kspher != 0 && t.kspher != 1) return no("KSPHER not in {0, 1}");

  // Must actually have at least one M1b physics or spherical or ITEST=0 feature (pure transport stays on TransportSession)
  if (t.ibot == 0 && t.isurf == 0 && t.iquad == 0 && t.itriad == 0 && t.iwind == 0 && t.iwcap == 0 && t.kspher == 0 && !t.ladds)
    return no("no M1b physics or spherical option active (use transport slice)");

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
    if (!(in.pwcap[11] > 0.f)) return no("PWCAP(12) <= 0");
  }

  // Spherical rules
  if (t.kspher > 0) {
    if (!in.have_yoffs) return no("spherical grid without YOFFS (not exported by the host)");
    if (!(in.rearth > 0.f)) return no("REARTH <= 0");
    if (t.irefr == 0) return no("spherical grid with IREFR=0");
  }

  // Nonlinear (DIA + Triads) rules
  if (t.iquad == 2) {
    if (t.msc < 4 || t.mdc < 2) return no("spectral grid too small for FAC4WW");
    if (!(in.ptriad[2] > 0.f)) return no("PTRIAD(3) <= 0 with IQUAD=2");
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
// ADDDIS comparison covers, per grid kind (kspher: 0 Cartesian, 1 spherical; spherical x IQUAD=2 and spherical x
// SORDUP stay refused above). Bits: the active terms of the deck; a composition is admitted only on an exact match.
// Lane m1b-admit-promote (Sol #4, review m2-inverse-fullphys-2026-12-07): the full-physics compositions of the
// m2-inverse-fullphys DISSURF fixtures (gate_r2b ds_{har,fix,mart}_cuda Cartesian, ds_nest_cuda spherical BSBT:
// AC2 + Ssurf bitwise vs pinned serial SWAN 41.51) and m1b_nl_triad (SURF+QUAD+DCTA), each also run live through
// the release host by scripts/gate_m1b_admit_promote.sh (every output incl. the binary MAT ADDDIS quantities and the
// unformatted hotfile byte-identical to serial).
enum : uint32_t { kTermSbot = 1u, kTermSurf = 2u, kTermWind = 4u, kTermQuad = 8u, kTermLta = 16u, kTermDcta = 32u };
struct LaddsFixture {
  uint32_t terms;
  int32_t kspher;
  const char* deck;
  int32_t ibot_lo = 0;  // > 0: the fixture covers only IBOT >= ibot_lo (its SBOT arm)
};
const LaddsFixture kLaddsFixtures[] = {
    {kTermSbot, 0, "m1b_sbot"},
    {kTermSbot | kTermSurf | kTermQuad, 0, "m1b_surf"},
    {kTermWind, 0, "m1b_wind_cap"},
    {kTermSurf | kTermQuad | kTermLta, 0, "m1b_nl_triad_lta"},
    {kTermSbot | kTermSurf | kTermWind | kTermQuad | kTermDcta, 0, "ds_har, ds_fix, ds_mart, m1b_roi_surfspot_a/b"},
    {kTermSbot | kTermSurf | kTermWind | kTermDcta, 1, "ds_nest (canairy_nest + DISSURF)"},
    {kTermSurf | kTermQuad | kTermDcta, 0, "m1b_nl_triad"},
    // lanes m3-varcf-b1/b2: spherical BSBT SBOT-only ADDDIS with Collins / Madsen + VARFR (DISBOT in the BLOCK output)
    {kTermSbot, 1, "m3_ibot2_sph_varfr, m3_ibot3_sph_varfr", 2},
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

bool m1pos_admissible(const M1PosInput& in, std::string* why) {
  if (!m1pos_supported(in, why)) return false;
  auto no = [&](const std::string& m) {
    if (why) *why = "m1pos: " + m;
    return false;
  };
  const TInput& t = in.t;
  // 0. SBOT IBOT = 2 Collins / IBOT = 3 Madsen (+ VARFR): oracle fixtures m3_ibot{2,3}_*_varfr, exact single-source port
  //    (lane m3-varcf-b1 CPU, lane m3-varcf-b2 device, phys/m1pos_sbot.h). m1pos_supported holds the arm checks (PBOT
  //    size, ICUR = 0 for Collins, JFRC2). Release admission is decided by the feature rows friction.ibot = 2/3 and
  //    friction.varfr = 1, which are gpu-implemented only (src/abi/gate.cpp): SWG_ADMIT=implemented on validation targets.
  // 1. PNUMS(30) under-relaxation (swancom1.ftn:6182-6192): no oracle fixture; transport refuses it too.
  if (t.pnums[29] != 0.f) return no("PNUMS(30) /= 0 under-relaxation has no oracle fixture (unfixtured arm, review §3.4)");
  // 2. spherical x IQUAD=2: Canairy (spherical) runs IQUAD=0, Haringvliet (IQUAD=2) is Cartesian.
  if (t.kspher > 0 && t.iquad == 2)
    return no("spherical grid (KSPHER>0) with IQUAD=2 DIA has no oracle fixture (unfixtured arm, review §3.4)");
  // 3. spherical x SORDUP: the spherical fixtures (Canairy parent/nest) run BSBT.
  if (t.kspher > 0 && t.propsc == 2)
    return no("spherical grid (KSPHER>0) with SORDUP (PROPSC=2) has no oracle fixture (unfixtured arm, review §3.4)");
  // 4. composed LADDS=1 ADDDIS: only the term sets of a fixture deck.
  if (t.ladds) {
    const uint32_t m = m1pos_terms(t);
    bool covered = false;
    for (const LaddsFixture& f : kLaddsFixtures)
      covered = covered || (f.terms == m && f.kspher == t.kspher && (f.ibot_lo == 0 || t.ibot >= f.ibot_lo));
    if (!covered)
      return no("LADDS=1 (ADDDIS output) composed with " + terms_text(m) + (t.kspher > 0 ? " on a spherical grid" : "") +
                " has no oracle fixture (unfixtured arm, review §3.4)");
  }
  // 5. DCTA pair count: never skip the MSC4D check (an unexported MSC4D is refused, not assumed).
  if (t.itriad == 5 && !in.have_msc4d) return no("ITRIAD=5 without an exported MSC4D (host export missing, review §3.4)");
  // 6. boundary spectra: never assume NBSPEC. Stationary boundary spectra are imposed in AC2 by SWAN's own host
  //    before the solve (Canairy parent NBSPEC>0 and nest are fixtured); an unexported or negative NBSPEC is refused.
  if (!in.have_nbspec) return no("NBSPEC not exported by the host (older capsule; boundary spectra never assumed, review §3.4)");
  if (in.nbspec < 0) return no("NBSPEC < 0");
  // BNAUT (absent in older capsules): when present it must be a canonical logical.
  if (in.have_bnaut && in.bnaut != 0 && in.bnaut != 1) return no("BNAUT outside {0, 1}");
  return true;
}

bool build_m1pos_forcing(const M1PosInput& in, const TTables& T, const float* wx_col, const float* wy_col, float u10, float wdic,
                         bool varwi, M1PosForcing* out, std::string* err) {
  const TInput& t = in.t;
  const int32_t np = T.npoint, mdc = T.mdc, msc = T.msc;
  const size_t unp = static_cast<size_t>(np), umdc = static_cast<size_t>(mdc), umsc = static_cast<size_t>(msc);
  const float pi2 = 2.f * t.pi;
  const float* dep2 = t.col(t.jdp2);
  out->wpt.assign(unp, M1PosWPoint{});
  out->dirdis.clear();
  out->fz_halfp.clear();
  out->fz_f2pow.clear();
  out->fz_fac2.clear();
  out->frozen_p_ok = false;

  if (t.iwind == 0) {
    for (int32_t k = 0; k < np; ++k) out->wpt[static_cast<size_t>(k)].dep2 = dep2[k];
    return true;
  }

  std::vector<float> thetaw(unp, 0.f), uf1(unp, 0.f);
  const float awx_uni = varwi ? 0.f : (u10 * std::cos(wdic));
  const float awy_uni = varwi ? 0.f : (u10 * std::sin(wdic));
  for (int32_t k = 1; k < np; ++k) {
    M1PosWPoint& w = out->wpt[static_cast<size_t>(k)];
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
  }
  out->dirdis.assign(unp * umdc, 0.f);
  math::frozen::build_wndpar_dirdis_table(unp, umdc, T.ecos.data(), T.esin.data(), thetaw.data(), out->dirdis.data());

  out->frozen_p_ok = t.iwcap == 7 && math::frozen::can_freeze_westhuysen_p(t.iwind, in.idrag);
  if (out->frozen_p_ok) {
    out->fz_halfp.assign(unp * umsc, 0.f);
    out->fz_f2pow.assign(unp * umsc, 0.f);
    out->fz_fac2.assign(unp * umsc, 0.f);
    if (!math::frozen::build_westhuysen_p_tables(t.iwind, in.idrag, unp, umsc, t.grav, uf1.data(), T.kwave.data(), t.spcsig,
                                                 out->fz_halfp.data(), out->fz_f2pow.data(), out->fz_fac2.data())) {
      if (err) *err = "m1pos tables: frozen Westhuysen P table refused";
      return false;
    }
  }
  return true;
}

bool build_m1pos_tables(const M1PosInput& in, const M1PosBuildOptions& opt, M1PosTables* out, std::string* err) {
  auto bad = [&](const std::string& m) {
    if (err) *err = "m1pos tables: " + m;
    return false;
  };
  M1PosTables tab;
  const TInput& t = in.t;
  TInput tt = t;
  if (tt.itest == 0 || tt.itest == 1) tt.itest = 1;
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
  if (!build_tables(tt, opt.tb, &tab.t, err)) return false;

  TTables& T = tab.t;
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
      auto patch = [&](int32_t k0, real* rdx, real* rdy) -> bool {
        const real ox[2] = {rdx[0], rdx[1]}, oy[2] = {rdy[0], rdy[1]};
        if (k0 <= 1) return true;
        phys::sph_scale_metrics(tab.coslat[static_cast<size_t>(k0 - 1)], lendeg, rdx, rdy);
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
        if (!patch(g.k[0], g.rdx, g.rdy)) return bad("spherical metric scaling changes SWPSEL sector");
      for (TTask& k : T.level_tasks[s]) patch(k.k[0], k.rdx, k.rdy);
      for (TTask& k : T.tasks[s]) patch(k.k[0], k.rdx, k.rdy);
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
  if (!build_m1pos_forcing(in, T, wx_col, wy_col, in.u10, in.wdic, in.varwi != 0, &tab.forcing, err)) return false;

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
  for (int32_t i = 0; i < kM1NumTargets; ++i) {
    const bool used = (i == kM1TgtUSTAR) ? (t.iwind >= 1 && t.iwind != 4) : (t.ladds != 0);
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
  mp.adddis_path = kM1AdddisPathAuto;
  mp.canary = opt.q3_canary ? kM1CanaryQ3Cad : kM1CanaryNone;
  mp.mutant = opt.mutant;
  mp.fulcir = t.fulcir;
  mp.icur = t.icur;
  mp.varfr = (t.ibot == 2 || t.ibot == 3) && in.varfr != 0 ? 1 : 0;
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

  // Select minimal compile-time kernel mode
  if (t.ladds == 0) {
    tab.mode = kM1ModeFast;
  } else if (t.ibot == 0 && t.isurf == 0 && t.iquad == 0 && t.itriad == 0 && mp.limiter == 0) {
    tab.mode = kM1ModeWcapProd;
  } else {
    tab.mode = kM1ModeAdddis;
  }

  // Workspace layout
  const bool need_groww = (t.iwind != 0);
  const bool need_aold = (mp.limiter != 0);
  mp.ws = m1pos_ws_layout(mdc, msc, need_groww, need_aold, opt.q3_canary, t.itriad, mp.triad, t.iquad == 2, mp.snl2, t.ladds != 0);
  tab.ws_reals = mp.ws.total;

  *out = std::move(tab);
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
                            int32_t itriad, int32_t msc4d, int32_t af11_len) {
  const uint64_t b = static_cast<uint64_t>(ncase > 0 ? ncase : 1);
  const uint64_t bf = static_cast<uint64_t>(nforcing > 0 ? nforcing : 1);
  const uint64_t np = static_cast<uint64_t>(npoint > 0 ? npoint : 0);
  const uint64_t umdc = static_cast<uint64_t>(mdc > 0 ? mdc : 0), umsc = static_cast<uint64_t>(msc > 0 ? msc : 0);
  const uint64_t nb = umdc * umsc;
  const uint64_t rs = sizeof(real);
  // one arena region: rounded up to the arena's 256-byte alignment (core/arena.h reserve)
  auto al = [](uint64_t n) { return (n + 255ull) & ~255ull; };
  uint64_t bytes = 0;
  // per-case state: AC2, columns, case states, convergence history + summary, convergence record (moments)
  bytes += al(b * np * nb * rs);
  bytes += al(b * static_cast<uint64_t>(ncols_dev > 0 ? ncols_dev : 0) * np * rs);
  bytes += al(b * sizeof(M1PosCaseState));
  bytes += al(b * static_cast<uint64_t>(phys::kConvNumArrays) * np * rs);
  bytes += al(b * sizeof(phys::ConvCaseSummary));
  bytes += al(np > 0 ? np : 1);  // conv mask [k] (uint8)
  bytes += al(b * np * 2 * rs);
  // shared depth/grid tables: DEP2, KWAVE / CGO / SINH2, CLOC + CGO/CLOC (counted always: the cuda executor reserves
  // them whenever the SMEM tile runs), spectral tables, 4 sweep views, task geometry/state (<= np tasks per sweep)
  bytes += al(np * rs);
  bytes += 3 * al(np * umsc * rs);
  bytes += 2 * al(np * umsc * rs);
  bytes += al(static_cast<uint64_t>(7 * msc + 2 * mdc) * rs);
  bytes += al(4 * sizeof(phys::M1PosFastViews));
  bytes += 4 * (al(np * sizeof(TTaskGeom)) + al(np * sizeof(TTaskState)));
  if (has_sbot) bytes += al(np * umsc * sizeof(SbotEntry)) + al(np * rs);  // + IBOT 2/3 VARFR FRCOEF [k]
  if (has_sph) bytes += 2 * al(np * rs);
  // forcing-epoch tables (bf = 1 shared or bf = B distinct)
  if (has_wind) {
    bytes += al(bf * np * sizeof(M1PosWPoint));
    bytes += al(bf * np * umdc * rs);
  }
  if (has_wcap) bytes += 3 * al(bf * np * umsc * rs);
  // nonlinear tables: AF11, LTA QTL2 [k][2*msc], DCTA QTL1 [2*msc4d] + pair_is1/pair_is2 [msc4d]
  if (af11_len > 0) bytes += al(static_cast<uint64_t>(af11_len) * rs);
  if (itriad == 1) bytes += al(np * 2 * umsc * rs);
  if (itriad == 5 && msc4d > 0) {
    const uint64_t m4 = static_cast<uint64_t>(msc4d);
    bytes += al(2 * m4 * rs) + 2 * al(m4 * sizeof(int16_t));
    // stored DCTA QTL2 allowance (the executors store it only under the soft cap; above it they run OTF)
    const uint64_t q2 = np * 2 * m4 * rs;
    if (q2 <= kM1Qtl2StoredSoftCapBytes) bytes += al(q2);
  }
  // cuda queue executor schedule (executor_cuda.cuh plan_and_reserve, review #30 Class-B #2 D-30-B2): "queue slots" +
  // "queue dependency counters" = inst = B * maxtasks int32 each (maxtasks <= np), and per sweep "queue indegrees"
  // (n + 1), "queue roots" (<= n + 1) and the successors: fixed form 2n + 2 (BSBT succ2, <= 2 per task) or CSR index
  // n + 1 + entries; SORDUP (upwind depth 2) reaches <= 4 successors per task ([M] 3.75 / task on m3_ibot2_collins_varfr,
  // review m3-varcf-b1 B1 = D-34-B1): the term is 4n + 2 words, <= 28 B per task + 3 regions of slack
  bytes += 2 * al(b * np * sizeof(int32_t));
  bytes += 4 * (al((np + 1) * sizeof(int32_t)) + al((np + 1) * sizeof(int32_t)) + al((np + 1) * sizeof(int32_t)) +
                al((4 * np + 2) * sizeof(int32_t)));
  // worker scratch slots (capped at min(max_width * b, 2048) workers on device) + 64 MiB alignment/schedule slack
  const uint64_t slots = std::min<uint64_t>(static_cast<uint64_t>(max_width > 0 ? max_width : 1) * b, 2048ull);
  bytes += slots * static_cast<uint64_t>(ws_reals + 2 * kSlotGuard) * rs;
  bytes += 64ull * 1024ull * 1024ull;
  return bytes;
}

}  // namespace swg
