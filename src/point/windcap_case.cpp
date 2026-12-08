// Host side of the wind / whitecapping / spherical slice: load, admission, tables (see windcap_case.h).
#include "point/windcap_case.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "abi/swg.h"
#include "capsule/capsule.h"
#include "math/frozen_tables.h"
#include "phys/spherical.h"
#include "phys/swind.h"
#include "phys/transport_prep.h"

namespace swg {
namespace {

struct WReader {
  const EntrySource& src;
  std::string* err;
  bool ok = true;
  bool fail(const std::string& m) {
    if (ok && err) *err = "windcap input: " + m;
    ok = false;
    return false;
  }
  bool geti(const char* name, int32_t* v) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p || !entry_extent(m, &count, &bytes, nullptr) || count != 1 || (m.dtype != SWG_I32 && m.dtype != SWG_LOGICAL))
      return fail(std::string("missing integer ") + name);
    std::memcpy(v, p, 4);
    return true;
  }
  bool getf(const char* name, float* v) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p || !entry_extent(m, &count, &bytes, nullptr) || count != 1 || m.dtype != SWG_F32) return fail(std::string("missing real ") + name);
    std::memcpy(v, p, 4);
    if (!std::isfinite(*v)) return fail(std::string("non-finite real ") + name);
    return true;
  }
  bool getfv(const char* name, int64_t n, std::vector<float>* v) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    if (!p || m.dtype != SWG_F32 || m.rank != 1 || m.shape[0] != n || m.lbound[0] != 1)
      return fail(std::string("missing or malformed real vector ") + name + "(" + std::to_string(n) + ")");
    v->resize(static_cast<size_t>(n));
    std::memcpy(v->data(), p, static_cast<size_t>(n) * 4);
    for (float x : *v)
      if (!std::isfinite(x)) return fail(std::string("non-finite value in ") + name);
    return true;
  }
};

// COMPDA column names of the targets, kWTgt* order
const char* const kTgtNames[kWNumTargets] = {"JUSTAR", "JLEAK", "JDSXW", "JDSXS", "JDSXB", "JDSXL", "JDSXV", "JDSXT",
                                             "JDSXM",  "JDSXI", "JDISS", "JGSXW", "JGENR", "JRSXQ", "JRSXT", "JRSXB",
                                             "JRSXC",  "JREDS", "JTSXG", "JTSXT", "JTSXS", "JTRAN", "JRADS"};

inline float ulp_up(float x) { return std::nextafter(x, INFINITY); }

}  // namespace

bool load_winput(const EntrySource& src, WInput* in, std::string* err) {
  if (!load_tinput(src, &in->t, err)) return false;
  WReader r{src, err};
  const TInput& t = in->t;
  in->iwind = t.iwind;
  in->iwcap = t.iwcap;
  in->kspher = t.kspher;
  in->ladds = t.ladds;
  in->iice = t.iice;
  if (!r.geti("IDRAG", &in->idrag) || !r.geti("IWCCUR", &in->iwccur) || !r.geti("VARWI", &in->varwi) || !r.geti("JWX2", &in->jwx2) ||
      !r.geti("JWY2", &in->jwy2) || !r.geti("JAICE2", &in->jaice2))
    return false;
  for (int32_t i = 0; i < kWNumTargets; ++i)
    if (!r.geti(kTgtNames[i], &in->jtgt[i])) return false;
  in->justar = in->jtgt[kWTgtUSTAR];
  if (!r.getf("U10", &in->u10) || !r.getf("WDIC", &in->wdic) || !r.getf("ALPC", &in->alpc) || !r.getf("FRINTH", &in->frinth) ||
      !r.getf("REARTH", &in->rearth))
    return false;
  if (!r.getfv("PWIND", 40, &in->pwind) || !r.getfv("PWCAP", 15, &in->pwcap)) return false;
  return true;
}

bool windcap_admissible(const WInput& in, std::string* why) {
  auto no = [&](const std::string& m) {
    if (why) *why = "windcap slice: " + m;
    return false;
  };
  // the transport part: every option this slice adds is masked, everything else must be admitted there
  {
    TInput tt = in.t;
    tt.kspher = 0;
    tt.iwind = 0;
    tt.iwcap = 0;
    tt.ladds = 0;
    std::string w;
    if (!transport_admissible(tt, &w)) return no(w);
  }
  const TInput& t = in.t;
  if (t.nstatc != 0) return no("nonstationary run (wind/whitecapping fixtures are stationary)");
  if (t.sigpow == nullptr) return no("SIGPOW not exported by the host");
  if (in.iwind != 0 && in.iwind != 5) return no("IWIND not in {0, 5} (only GEN3 WESTH Yan input has a fixture)");
  if (in.iwcap != 0 && in.iwcap != 7) return no("IWCAP not in {0, 7}");
  if ((in.iwind == 5) != (in.iwcap == 7)) return no("IWIND = 5 without IWCAP = 7 or vice versa (no fixture)");
  if (in.iwind != 0) {
    // IDRAG = 2 (Charnock-type drag) builds the same frozen table but no fixture runs it: fail closed
    if (in.idrag != 1) return no("IDRAG /= 1 (only the Wu drag formula has a fixture)");
    if (!in.have_cdcap) return no("CDCAP not supplied (not exported by the host)");
    if (!(in.pwind[30] <= 1.e-20f)) return no("SWIND0 (PWIND(31) > 1E-20) is not covered");
    if (in.iwccur != 0) return no("IWCCUR /= 0");
    if (!in.varwi) return no("uniform wind (VARWI = .FALSE.) has no fixture");
    for (int32_t j : {in.jwx2, in.jwy2})
      if (j < 2 || j > t.mcmvar) return no("wind columns JWX2/JWY2 out of range");
    if (in.justar < 1 || in.justar > t.mcmvar) return no("JUSTAR out of range");
    if (!(in.pwcap[11] > 0.f)) return no("PWCAP(12) <= 0");
  }
  if (in.alpc != 0.f) return no("ALPC /= 0");
  if (in.iice != 0 || in.jaice2 != 1) return no("ice");
  // combinations no fixture runs (m1b_wind_cap: Cartesian + wind + LADDS; m1b_wcap_calm: Cartesian + wind, LADDS off;
  // m1b_spherical: spherical, no wind, LADDS off)
  if (in.kspher > 0 && in.iwind != 0) return no("spherical grid with wind (no fixture combines them)");
  if (in.ladds != 0 && in.iwind == 0) return no("ADDDIS (LADDS) without wind (no fixture)");
  if (in.kspher > 0) {
    if (!in.have_yoffs) return no("spherical grid without YOFFS (not exported by the host)");
    if (!(in.rearth > 0.f)) return no("REARTH <= 0");
    if (t.irefr == 0) return no("spherical grid with IREFR = 0");
  }
  // column aliasing: every target / JUSTAR must be column 1 (the alias of every unrequested column), JPBOT,
  // or a column the slice owns alone
  const int32_t fixed[] = {t.jdp1, t.jdp2, t.jhs, t.jubot, t.jursel, t.jbiph, t.jdhs, t.jdtm, t.jqb, in.jwx2, in.jwy2};
  for (int32_t i = 0; i < kWNumTargets; ++i) {
    const bool used = (i == kWTgtUSTAR) ? in.iwind != 0 : in.ladds != 0;
    if (!used) continue;
    const int32_t j = in.jtgt[i];
    if (j < 1 || j > t.mcmvar) return no(std::string("target column ") + kTgtNames[i] + " out of range");
    for (int32_t f : fixed)
      if (j == f && !(j == 1 || j == t.jpbot)) return no(std::string("target column ") + kTgtNames[i] + " aliases a column the solve reads");
    if (i == kWTgtUSTAR) {
      for (int32_t z : t.zero_cols)
        if (z == j) return no("JUSTAR is in the per-iteration zero list");
      if (in.ladds)
        for (int32_t k = 1; k < kWNumTargets; ++k)
          if (in.jtgt[k] == j) return no("JUSTAR aliases an ADDDIS target");
    }
  }
  return true;
}

bool build_wtables(const WInput& in, const WBuildOptions& opt, WTables* out, std::string* err) {
  const TInput& t = in.t;
  TInput tt = t;
  tt.kspher = 0;
  tt.iwind = 0;
  tt.iwcap = 0;
  tt.ladds = 0;
  if (!build_tables(tt, opt.tb, &out->t, err)) return false;
  TTables& T = out->t;
  const int32_t np = T.npoint, mdc = T.mdc, msc = T.msc;
  const size_t unp = static_cast<size_t>(np), umsc = static_cast<size_t>(msc), umdc = static_cast<size_t>(mdc);
  out->sigpow6.assign(t.sigpow, t.sigpow + 6 * umsc);

  // ---- spherical metrics (SWGEOM swancom5.ftn:197-206) + sector invariance ---------------------------------
  out->sph_checked = 0;
  out->dspher_points = 0;
  if (in.kspher > 0) {
    std::vector<float> cl, tl;
    phys::sph_point_tables(t.mxc, t.myc, t.kgrpnt, t.ycgrid, np, t.pi, in.yoffs, &cl, &tl);
    out->coslat.assign(cl.begin(), cl.end());
    out->tanlat.assign(tl.begin(), tl.end());
    for (float x : cl) out->dspher_points += x != 0.f;
    const float lendeg = phys::sph_lendeg(in.rearth, t.pi);
    for (int s = 0; s < 4; ++s) {
      auto patch = [&](int32_t k0, real* rdx, real* rdy) -> bool {
        const real ox[2] = {rdx[0], rdx[1]}, oy[2] = {rdy[0], rdy[1]};
        if (k0 <= 1) return true;
        phys::sph_scale_metrics(out->coslat[static_cast<size_t>(k0 - 1)], lendeg, rdx, rdy);
        const real cgo11 = T.cgo[static_cast<size_t>(k0 - 1) * umsc];
        for (int32_t id = 0; id < mdc; ++id) {
          ++out->sph_checked;
          if (phys::t_anybin(cgo11, T.ecos[static_cast<size_t>(id)], T.esin[static_cast<size_t>(id)], ox, oy) !=
              phys::t_anybin(cgo11, T.ecos[static_cast<size_t>(id)], T.esin[static_cast<size_t>(id)], rdx, rdy))
            return false;
        }
        return true;
      };
      for (TTaskGeom& g : T.level_geom[s])
        if (!patch(g.k[0], g.rdx, g.rdy)) {
          if (err) *err = "windcap tables: spherical metric scaling changes the SWPSEL sector of a task (refused, no fixture)";
          return false;
        }
      for (TTask& k : T.level_tasks[s]) patch(k.k[0], k.rdx, k.rdy);
      for (TTask& k : T.tasks[s]) patch(k.k[0], k.rdx, k.rdy);
    }
  }

  // ---- forcing tables -------------------------------------------------------------------------------------
  out->wpt.assign(unp, WPoint{});
  std::vector<float> thetaw(unp, 0.f), uf1(unp, 0.f);
  const float pi2 = 2.f * t.pi;
  const float* dep2 = t.col(t.jdp2);
  if (in.iwind != 0) {
    const float* wx = t.col(in.jwx2);
    const float* wy = t.col(in.jwy2);
    for (int32_t k = 1; k < np; ++k) {
      WPoint& w = out->wpt[static_cast<size_t>(k)];
      phys::WindP1In a{};
      a.idrag = in.idrag;
      a.mdc = mdc;
      a.awx = wx[k];
      a.awy = wy[k];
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
      a.iwind = in.iwind;
      phys::windp1_host(a, &o[1]);
      for (int v = 0; v < 2; ++v) {
        w.ufric[v] = o[v].ufric;
        w.fpm[v] = o[v].fpm;
        w.wind10[v] = o[v].wind10;
      }
      w.thetaw = o[1].thetaw;
      w.ctw = std::cos(w.thetaw);  // swancom3.ftn:373-374 / 2888-2889
      w.stw = std::sin(w.thetaw);
      w.idwmin = o[1].idwmin;
      w.idwmax = o[1].idwmax;
      w.dep2 = dep2[k];
      if (dep2[k] > t.depmin) phys::wndpar_frozen_host(t.grav, t.pi, dep2[k], o[0].wind10, &w.sigpkd, &w.alpmd);
      thetaw[static_cast<size_t>(k)] = w.thetaw;
      uf1[static_cast<size_t>(k)] = o[1].ufric;
    }
  } else {
    for (int32_t k = 0; k < np; ++k) out->wpt[static_cast<size_t>(k)].dep2 = dep2[k];
  }
  out->dirdis.assign(unp * umdc, 0.f);
  if (in.iwind != 0) {
    math::frozen::build_wndpar_dirdis_table(unp, umdc, T.ecos.data(), T.esin.data(), thetaw.data(), out->dirdis.data());
    if (opt.mutant == kWMutDirdisCorrupt)
      for (float& x : out->dirdis) x = ulp_up(x);
  }
  out->frozen_p_ok = in.iwcap == 7 && math::frozen::can_freeze_westhuysen_p(in.iwind, in.idrag);
  out->fz_halfp.assign(unp * umsc, 0.f);
  out->fz_f2pow.assign(unp * umsc, 0.f);
  out->fz_fac2.assign(unp * umsc, 0.f);
  if (out->frozen_p_ok) {
    if (!math::frozen::build_westhuysen_p_tables(in.iwind, in.idrag, unp, umsc, t.grav, uf1.data(), T.kwave.data(), t.spcsig, out->fz_halfp.data(),
                                                 out->fz_f2pow.data(), out->fz_fac2.data())) {
      if (err) *err = "windcap tables: frozen P refused";
      return false;
    }
    if (opt.mutant == kWMutFrozenPCorrupt)
      for (float& x : out->fz_halfp) x = ulp_up(x);
  }

  // ---- column map ---------------------------------------------------------------------------------------------
  WParams& b = out->base;
  b = WParams{};
  out->nextra = 0;
  out->extra_zero = 0;
  for (int32_t i = 0; i < kWMaxExtraCols; ++i) out->extra_j[i] = 0;
  const int32_t tcol[kNumCols] = {t.jhs, t.jubot, t.jpbot, t.jqb, t.jursel, t.jbiph};
  auto devcol = [&](int32_t j) -> int32_t {
    for (int32_t c = 0; c < kNumCols; ++c)
      if (tcol[c] == j) return c;
    for (int32_t i = 0; i < out->nextra; ++i)
      if (out->extra_j[i] == j) return kNumCols + i;
    const int32_t i = out->nextra++;
    out->extra_j[i] = j;
    if (std::find(t.zero_cols.begin(), t.zero_cols.end(), j) != t.zero_cols.end()) out->extra_zero |= 1u << i;
    return kNumCols + i;
  };
  for (int32_t i = 0; i < kWNumTargets; ++i) {
    const bool used = (i == kWTgtUSTAR) ? (in.iwind >= 1 && in.iwind != 4) : in.ladds != 0;
    b.tgt[i] = used ? devcol(in.jtgt[i]) : -1;
  }

  // ---- parameters ---------------------------------------------------------------------------------------------
  b.iwind = in.iwind;
  b.iwcap = in.iwcap;
  b.wvar = in.iwind >= 3 ? 1 : 0;
  b.dirdis_pow = 0;
  b.ladds = in.ladds ? 1 : 0;
  b.kspher = in.kspher > 0 ? 1 : 0;
  b.dspher = (in.kspher > 0 && t.irefr != 0) ? 1 : 0;
  b.canary = 0;
  b.wmutant = opt.mutant;
  b.frozen_p = 0;
  b.fulcir = t.fulcir;
  b.grav = t.grav;
  b.pi = t.pi;
  b.pi2 = pi2;
  b.ddir = t.ddir;
  b.frintf = t.frintf;
  b.frinth = in.frinth;
  b.rearth = in.rearth;
  b.pwind1 = in.pwind[0];
  b.pwind2 = in.pwind[1];
  b.pwind3 = in.pwind[2];
  b.pwind4 = in.pwind[3];
  b.pwind5 = in.pwind[4];
  b.pwind6abs = std::fabs(in.pwind[5]);
  b.pwind9 = in.pwind[8];
  b.pwind10 = in.pwind[9];
  b.pwind11 = in.pwind[10];
  b.pwcap1 = in.pwcap[0];
  b.brkd = in.pwcap[11];
  b.pwtail4 = t.pwtail[3];
  b.pwtail5 = t.pwtail[4];
  b.pwtail6 = t.pwtail[5];
  b.pwtail7 = t.pwtail[6];
  b.pwtail8 = t.pwtail[7];
  out->precor = in.iwind >= 3 && t.nstatc == 0 && t.icond != 4;
  return true;
}

WParams windcap_iter_params(const WTables& tab, bool iter1, int32_t canary, bool frozen_p) {
  WParams w = tab.base;
  if (iter1 && tab.precor && w.wmutant != kWMutPrecorDropped) {
    // swancom1.ftn:1631-1633: IWIND = 2, IWCAP = 0 (IQUAD = 0, PNUMS(20) = 1E22, PNUMS(30) = 0 are no-ops here)
    w.iwind = 2;
    w.iwcap = 0;
    w.wvar = 0;
    w.dirdis_pow = 1;  // WNDPAR: ITER = 1 .AND. IGEN = 3 (IGEN = 3 admitted)
  }
  w.canary = canary;
  w.frozen_p = (frozen_p && tab.frozen_p_ok && w.iwcap == 7) ? 1 : 0;
  return w;
}

}  // namespace swg
