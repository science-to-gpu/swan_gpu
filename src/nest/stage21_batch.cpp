// operational Stage-21 persistent multi-hour batched coastal runner helpers (lane m2-stage21-serve).
// Compiled with -ffp-contract=off in BOTH strict and prod profiles (src/nest/nest.cmake).
#include "nest/stage21_batch.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>

#include "nest/nest_bnd.h"
#include "phys/qcm/qcm.h"

#ifndef SWG_STAGE21_MUTANT
#define SWG_STAGE21_MUTANT 0
#endif

namespace swg {
namespace nest {

namespace {

uint32_t f32_bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  return u;
}

std::set<int32_t> stage21_solve_cols(const M1PosInput& in) {
  const TInput& t = in.t;
  std::set<int32_t> s;
  for (int32_t j : {t.jdp1, t.jdp2, t.jhs, t.jubot, t.jpbot, t.jqb, t.jursel, t.jbiph, t.jdhs, t.jdtm, in.jaice2})
    if (j > 1) s.insert(j);
  for (int32_t i = 0; i < kM1NumTargets; ++i)
    if (in.jtgt[i] > 1) s.insert(in.jtgt[i]);
  if (in.have_jfrc2 && in.jfrc2 > 1) s.insert(in.jfrc2);
  if (in.have_jfrc3 && in.jfrc3 > 1) s.insert(in.jfrc3);
  for (int32_t j : t.zero_cols)
    if (j > 1) s.insert(j);
  return s;
}

}  // namespace

uint32_t stage21_wlev_bits(float wlev) {
  if (wlev == 0.f) wlev = 0.f;
  return f32_bits(wlev);
}

std::string stage21_validate_base(const Capsule& cap, const M1PosInput& in, Stage21BaseMeta* meta) {
  const TInput& t = in.t;
  if (t.nstatc != 0) return "stage21 requires a stationary base capsule (NSTATC == 0)";
  if (t.icond != 0) return "stage21 requires a cold-start base capsule (ICOND == 0)";
  if (t.mcgrd < 2 || t.mxc < 1 || t.myc < 1 || t.mdc < 1 || t.msc < 1) return "stage21: empty computational grid";

  bool varwlv = false;
  if (cap.get_logical("VARWLV", &varwlv) && varwlv) return "stage21 refuses spatially variable water level (VARWLV == .TRUE.)";

  Stage21BaseMeta m;
  if (!cap.get_f32("WLEV", &m.base_wlev)) return "stage21: base capsule missing WLEV";
  if (!std::isfinite(m.base_wlev)) return "stage21: base capsule WLEV is not finite";
  if (!cap.get_i32("JBOTLV", &m.jbotlv) || m.jbotlv < 2 || m.jbotlv > t.mcmvar)
    return "stage21: base capsule missing valid JBOTLV in 2..MCMVAR";
  m.jdp1 = t.jdp1;
  m.jdp2 = t.jdp2;
  if (m.jdp2 < 2 || m.jdp2 > t.mcmvar) return "stage21: base capsule JDP2 outside 2..MCMVAR";
  if (m.jdp1 < 1 || m.jdp1 > t.mcmvar) return "stage21: base capsule JDP1 outside 1..MCMVAR";
  if (!cap.get_i32("JDP3", &m.jdp3)) m.jdp3 = 1;
  if (m.jdp3 < 1 || m.jdp3 > t.mcmvar) return "stage21: base capsule JDP3 outside 1..MCMVAR";

  // Verify SWRBC depth invariant bitwise on base capsule: DEP2 = JDP1 = JDP3 = BOTLEV + WLEV (slot 1 kept)
  const float* bot = t.col(m.jbotlv);
  const float* d2 = t.col(m.jdp2);
  const float* d1 = m.jdp1 > 1 ? t.col(m.jdp1) : nullptr;
  const float* d3 = m.jdp3 > 1 ? t.col(m.jdp3) : nullptr;
  for (int32_t k = 1; k < t.mcgrd; ++k) {
    if (!std::isfinite(bot[k])) return "stage21: base capsule BOTLEV non-finite at k=" + std::to_string(k + 1);
    const float depw = bot[k] + m.base_wlev;  // SWAN 41.51 swanmain.ftn:5166 DEPW = DEP + WLEV
    if (!std::isfinite(depw)) return "stage21: base capsule BOTLEV + WLEV non-finite at k=" + std::to_string(k + 1);
    if (f32_bits(d2[k]) != f32_bits(depw))
      return "stage21: base capsule DEP2 != BOTLEV + WLEV at k=" + std::to_string(k + 1);
    if (d1 && f32_bits(d1[k]) != f32_bits(depw))
      return "stage21: base capsule JDP1 != BOTLEV + WLEV at k=" + std::to_string(k + 1);
    if (d3 && f32_bits(d3[k]) != f32_bits(depw))
      return "stage21: base capsule JDP3 != BOTLEV + WLEV at k=" + std::to_string(k + 1);
  }

  const std::set<int32_t> solve = stage21_solve_cols(in);
  std::set<int32_t> forcing_cols;
  auto check_forcing_col = [&](const char* nm, int32_t j) -> std::string {
    if (j < 2 || j > t.mcmvar) return std::string("stage21: ") + nm + " = " + std::to_string(j) + " outside 2..MCMVAR";
    if (solve.count(j)) return std::string("stage21: ") + nm + " = " + std::to_string(j) + " aliases a solve column";
    if (j == m.jbotlv || j == m.jdp3) return std::string("stage21: ") + nm + " = " + std::to_string(j) + " aliases a depth column";
    if (!forcing_cols.insert(j).second)
      return std::string("stage21: ") + nm + " = " + std::to_string(j) + " aliases another forcing column";
    return "";
  };

  if (t.iwind != 0 && in.varwi != 0) {
    m.jwx2 = in.jwx2;
    m.jwy2 = in.jwy2;
    std::string e;
    if (!(e = check_forcing_col("JWX2", m.jwx2)).empty() || !(e = check_forcing_col("JWY2", m.jwy2)).empty()) return e;
    if (!cap.get_i32("JWX3", &m.jwx3) || !cap.get_i32("JWY3", &m.jwy3))
      return "stage21: base capsule missing JWX3/JWY3 for VARWI wind";
    if (m.jwx3 > 1) {
      if (!(e = check_forcing_col("JWX3", m.jwx3)).empty()) return e;
      if (std::memcmp(t.col(m.jwx3), t.col(m.jwx2), static_cast<size_t>(t.mcgrd) * sizeof(float)) != 0)
        return "stage21: base capsule COMPDA(:,JWX3) != COMPDA(:,JWX2)";
    }
    if (m.jwy3 > 1) {
      if (!(e = check_forcing_col("JWY3", m.jwy3)).empty()) return e;
      if (std::memcmp(t.col(m.jwy3), t.col(m.jwy2), static_cast<size_t>(t.mcgrd) * sizeof(float)) != 0)
        return "stage21: base capsule COMPDA(:,JWY3) != COMPDA(:,JWY2)";
    }
  }

  // Boundary geometry & spectrum index table (swanpre2.ftn:3838-3847, swanmain.ftn:7202-7229)
  if (!t.have_bgridp || t.nbgrpt <= 0 || !t.bgridp)
    return "stage21: base capsule has no BGRIDP boundary point table";
  if (!in.have_nbspec || in.nbspec <= 0)
    return "stage21: base capsule has no NBSPEC boundary spectrum count";
  m.nbgrpt = t.nbgrpt;
  m.nbspec = in.nbspec;
  if (!cap.get_i32("JHSIBC", &m.jhsibc)) return "stage21: base capsule missing JHSIBC";
  {
    std::string e = check_forcing_col("JHSIBC", m.jhsibc);
    if (!e.empty()) return e;
  }
  int32_t active_bpts = 0;
  for (int32_t i = 0; i < m.nbgrpt; ++i) {
    const int32_t indxgr = t.bgridp[6 * i + 0];
    const int32_t flag = t.bgridp[6 * i + 1];
    if (flag != 0 && flag != 1)
      return "stage21: unsupported BGRIDP flag " + std::to_string(flag) + " at entry " + std::to_string(i + 1);
    if (flag != 1) continue;
    const int32_t k1 = t.bgridp[6 * i + 3];
    const int32_t k2 = t.bgridp[6 * i + 5];
    if (indxgr < 1 || indxgr > t.mcgrd)
      return "stage21: BGRIDP INDXGR out of range at entry " + std::to_string(i + 1);
    if (k1 < 1 || k1 > m.nbspec || k2 < 1 || k2 > m.nbspec)
      return "stage21: BGRIDP spectrum index out of 1..NBSPEC at entry " + std::to_string(i + 1);
    ++active_bpts;
  }
  if (active_bpts == 0) return "stage21: base capsule BGRIDP has zero active boundary entries";

  // ROI / output scalars
  if (t.pwtail.empty()) return "stage21: base capsule without PWTAIL";
  if (!cap.get_f32("RHO", &m.rho)) return "stage21: base capsule without RHO";
  if (!cap.get_f32("DNORTH", &m.dnorth)) return "stage21: base capsule without DNORTH";
  if (!cap.get_f32("ALPC", &m.alpc)) return "stage21: base capsule without ALPC";
  if (!cap.get_i32("JDSXS", &m.jdsxs)) m.jdsxs = 1;
  m.has_dissurf = (m.jdsxs > 1 && t.ladds != 0);
  int32_t cap_bn = -1;
  bool bl = false;
  if (cap.get_i32("BNAUT", &cap_bn)) {
    m.have_cap_bnaut = true;
    m.bnaut = cap_bn ? 1 : 0;
  } else if (cap.get_logical("BNAUT", &bl)) {
    m.have_cap_bnaut = true;
    m.bnaut = bl ? 1 : 0;
  } else {
    m.have_cap_bnaut = false;
    m.bnaut = 1;
  }
  if (!cap.get_i32("INRHOG", &m.inrhog)) m.inrhog = 0;

  *meta = m;
  return "";
}

std::string stage21_apply_wlev(const float* botlev, int32_t mcgrd, float wlev, int32_t jdp1, int32_t jdp2,
                               int32_t jdp3, float* compda) {
  if (!botlev || !compda || mcgrd < 2) return "stage21_apply_wlev: invalid grid or buffer";
  if (!std::isfinite(wlev)) return "stage21: non-finite wlev";
  if (jdp2 < 2) return "stage21_apply_wlev: invalid JDP2";
#if SWG_STAGE21_MUTANT == 1
  // Validation-only gate mutant (stale_wlev): intentionally skip WLEV update, keeping base DEP2/JDP1/JDP3.
  (void)jdp1;
  (void)jdp3;
  return "";
#else
  const size_t np = static_cast<size_t>(mcgrd);
  float* const c2 = compda + static_cast<size_t>(jdp2 - 1) * np;
  float* const c1 = jdp1 > 1 ? compda + static_cast<size_t>(jdp1 - 1) * np : nullptr;
  float* const c3 = jdp3 > 1 ? compda + static_cast<size_t>(jdp3 - 1) * np : nullptr;
  // SWAN 41.51 swanmain.ftn:5156-5172 SWRBC: slot 1 (index 0) keeps base sentinel; INDX = 2..MCGRD updated.
  for (int32_t k = 1; k < mcgrd; ++k) {
    const float depw = botlev[k] + wlev;
    if (!std::isfinite(depw)) return "stage21: non-finite depth (BOTLEV + wlev) at k=" + std::to_string(k + 1);
    c2[k] = depw;
    if (c1) c1[k] = depw;
    if (c3) c3[k] = depw;
  }
  return "";
#endif
}

std::string stage21_unpack_wind(Stage21WindFormat fmt, const uint8_t* raw, size_t raw_bytes, int32_t mxc, int32_t myc,
                                int32_t mcgrd, const int32_t* kgrpnt, float base_wx0, float base_wy0,
                                std::vector<float>* wx_out, std::vector<float>* wy_out) {
  if (!raw || !wx_out || !wy_out || mcgrd < 2) return "wind: invalid buffer or grid";
  if (fmt == Stage21WindFormat::kMcgrd) {
    const size_t expect = static_cast<size_t>(mcgrd) * 2u * sizeof(float);
    if (raw_bytes != expect)
      return "wind (mcgrd): byte count " + std::to_string(raw_bytes) + " != expected " + std::to_string(expect);
    const float* f = reinterpret_cast<const float*>(raw);
    const size_t np = static_cast<size_t>(mcgrd);
    for (size_t i = 0; i < 2u * np; ++i) {
      if (!std::isfinite(f[i])) return "wind (mcgrd): non-finite value at index " + std::to_string(i);
    }
    wx_out->assign(f, f + np);
    wy_out->assign(f + np, f + 2u * np);
    (*wx_out)[0] = base_wx0;
    (*wy_out)[0] = base_wy0;
    return "";
  }
  if (fmt == Stage21WindFormat::kGrid) {
    if (!kgrpnt || mxc < 1 || myc < 1) return "wind (grid): invalid grid dimensions or KGRPNT";
    const size_t nnode = static_cast<size_t>(mxc) * static_cast<size_t>(myc);
    const size_t expect = nnode * 2u * sizeof(float);
    if (raw_bytes != expect)
      return "wind (grid): byte count " + std::to_string(raw_bytes) + " != expected " + std::to_string(expect);
    const float* f = reinterpret_cast<const float*>(raw);
    for (size_t i = 0; i < 2u * nnode; ++i) {
      if (!std::isfinite(f[i])) return "wind (grid): non-finite value at index " + std::to_string(i);
    }
    const size_t np = static_cast<size_t>(mcgrd);
    wx_out->assign(np, 0.f);
    wy_out->assign(np, 0.f);
    (*wx_out)[0] = base_wx0;
    (*wy_out)[0] = base_wy0;
    std::vector<uint8_t> seen(np, 0);
    seen[0] = 1;
    for (size_t idx = 0; idx < nnode; ++idx) {
      const int32_t k = kgrpnt[idx];
      if (k < 1 || k > mcgrd) return "wind (grid): KGRPNT out of range at node " + std::to_string(idx);
      if (k > 1) {
        (*wx_out)[static_cast<size_t>(k - 1)] = f[idx];
        (*wy_out)[static_cast<size_t>(k - 1)] = f[nnode + idx];
        seen[static_cast<size_t>(k - 1)] = 1;
      }
    }
    for (size_t k = 1; k < np; ++k) {
      if (!seen[k]) return "wind (grid): KGRPNT did not populate computational slot " + std::to_string(k + 1);
    }
    return "";
  }
  return "wind: unknown binary wind format";
}

std::string stage21_wind_ingrids_validate(const Stage21WindInGrids& w) {
  if (!std::isfinite(w.coswc) || !std::isfinite(w.sinwc)) return "wind (inpgrid): COSWC/SINWC not finite";
  if (std::fabs(w.coswc) > 1.f || std::fabs(w.sinwc) > 1.f) return "wind (inpgrid): |COSWC|,|SINWC| > 1";
  constexpr float kMaxCoord = 1.0e17f;  // E43: SVALQI ixb/iyb can never evaluate inf - inf
  const Stage21WindInGrid* gs[2] = {&w.g5, &w.g6};
  for (int i = 0; i < 2; ++i) {
    const Stage21WindInGrid& g = *gs[i];
    const std::string nm = i == 0 ? "WIND.G5" : "WIND.G6";
    if (g.igtype != 1) return "wind (inpgrid): " + nm + " IGTYPE " + std::to_string(g.igtype) + " != 1 (regular)";
    if (g.mxg < 2 || g.myg < 2) return "wind (inpgrid): " + nm + " needs MXG >= 2 and MYG >= 2";
    // E43: MXG/MYG are bare header scalars; 2 x MXG x MYG x 4 bytes must stay <= 4 GiB (no int64/size_t wrap)
    if (static_cast<uint64_t>(g.mxg) * static_cast<uint64_t>(g.myg) > kStage21WindInpgridMaxNodes)
      return "wind (inpgrid): " + nm + " MXG x MYG exceeds " + std::to_string(kStage21WindInpgridMaxNodes) + " nodes";
    if (!std::isfinite(g.xpg) || !std::isfinite(g.ypg) || !std::isfinite(g.cospg) || !std::isfinite(g.sinpg) ||
        !std::isfinite(g.dxg) || !std::isfinite(g.dyg) || !std::isfinite(g.excfld))
      return "wind (inpgrid): " + nm + " geometry not finite";
    if (!(g.dxg > 0.f) || !(g.dyg > 0.f)) return "wind (inpgrid): " + nm + " DXG/DYG must be > 0";
    if (std::fabs(g.cospg) > 1.f || std::fabs(g.sinpg) > 1.f) return "wind (inpgrid): " + nm + " |COSPG|,|SINPG| > 1";
    if (std::fabs(g.xpg) > kMaxCoord || std::fabs(g.ypg) > kMaxCoord)
      return "wind (inpgrid): " + nm + " |XPG|,|YPG| > 1e17";
  }
  if (w.g5.mxg != w.g6.mxg || w.g5.myg != w.g6.myg) return "wind (inpgrid): WIND.G5 and WIND.G6 extents differ";
  return "";
}

std::string stage21_wind_inpgrid_swrbc(const uint8_t* raw, size_t raw_bytes, int32_t mxc, int32_t myc, int32_t mcgrd,
                                       const int32_t* kgrpnt, const float* xcgrid, const float* ycgrid,
                                       const Stage21WindInGrids& w, float base_wx0, float base_wy0,
                                       std::vector<float>* wx_out, std::vector<float>* wy_out) {
  if (!raw || !wx_out || !wy_out || mcgrd < 2) return "wind (inpgrid): invalid buffer or grid";
  if (!kgrpnt || !xcgrid || !ycgrid || mxc < 1 || myc < 1) return "wind (inpgrid): invalid grid dimensions or KGRPNT";
  std::string e = stage21_wind_ingrids_validate(w);
  if (!e.empty()) return e;
  if (static_cast<uint64_t>(w.g5.mxg) * static_cast<uint64_t>(w.g5.myg) > kStage21WindInpgridMaxNodes)
    return "wind (inpgrid): MXG x MYG too large";
  const size_t nnode = static_cast<size_t>(w.g5.mxg) * static_cast<size_t>(w.g5.myg);
  const size_t expect = nnode * 2u * sizeof(float);
  if (raw_bytes != expect)
    return "wind (inpgrid): byte count " + std::to_string(raw_bytes) + " != expected " + std::to_string(expect) +
           " (2 x MXG x MYG x 4 of INPGRID WIND)";
  std::vector<float> f(2u * nnode);
  std::memcpy(f.data(), raw, expect);
  for (size_t i = 0; i < 2u * nnode; ++i) {
    if (!std::isfinite(f[i])) return "wind (inpgrid): non-finite value at index " + std::to_string(i);
  }
  auto ingrid = [](const Stage21WindInGrid& s, const float* arr) {
    swg::phys::qcm::InGrid g;
    g.igtype = s.igtype;
    g.mxg = s.mxg;
    g.myg = s.myg;
    g.xpg = s.xpg;
    g.ypg = s.ypg;
    g.cospg = s.cospg;
    g.sinpg = s.sinpg;
    g.dxg = s.dxg;
    g.dyg = s.dyg;
    g.excfld = s.excfld;
    g.arr = arr;
    return g;
  };
  const swg::phys::qcm::InGrid gu = ingrid(w.g5, f.data());          // WXI
  const swg::phys::qcm::InGrid gv = ingrid(w.g6, f.data() + nnode);  // WYI
  const size_t np = static_cast<size_t>(mcgrd);
  wx_out->assign(np, 0.f);
  wy_out->assign(np, 0.f);
  (*wx_out)[0] = base_wx0;
  (*wy_out)[0] = base_wy0;
  std::vector<uint8_t> seen(np, 0);
  seen[0] = 1;
  // SWAN 41.51 swanmain.ftn:5133-5146 SWRBC: DO IX = 1, MXC; DO IY = 1, MYC; INDX = KGRPNT; skip INDX == 1
  for (int32_t ix = 0; ix < mxc; ++ix)
    for (int32_t iy = 0; iy < myc; ++iy) {
      const size_t idx = static_cast<size_t>(ix) + static_cast<size_t>(iy) * static_cast<size_t>(mxc);
      const int32_t k = kgrpnt[idx];
      if (k < 1 || k > mcgrd) return "wind (inpgrid): KGRPNT out of range at node " + std::to_string(idx);
      if (k == 1) continue;
      const float xp = xcgrid[idx], yp = ycgrid[idx];  // swanmain.ftn:5148-5149
      // E43/E53: non-finite or huge coords would reach static_cast<int32_t>(NaN) inside SVALQI
      if (!std::isfinite(xp) || !std::isfinite(yp) || std::fabs(xp) > 1.0e17f || std::fabs(yp) > 1.0e17f)
        return "wind (inpgrid): CGRID node " + std::to_string(idx) + " coordinates non-finite or > 1e17";
      int32_t st = 0;
      const float uu = swg::phys::qcm::detail::svalqi(xp, yp, gu, 0, &st);  // swanmain.ftn:5226
      const float vv = swg::phys::qcm::detail::svalqi(xp, yp, gv, 0, &st);  // swanmain.ftn:5227
      if (st != 0) return "wind (inpgrid): SVALQI status " + std::to_string(st);
      if (!std::isfinite(uu) || !std::isfinite(vv) || swg::phys::qcm::detail::eqreal(uu, gu.excfld) ||
          swg::phys::qcm::detail::eqreal(vv, gv.excfld))
        return "wind (inpgrid): CGRID node (ix,iy)=(" + std::to_string(ix + 1) + "," + std::to_string(iy + 1) +
               ") interpolates to the INPGRID WIND EXCEPTION value or to a non-finite value";
      // swanmain.ftn:5228-5229 (REAL*4, -ffp-contract=off): -UU*SINWC parses as -(UU*SINWC)
      const float wx = uu * w.coswc + vv * w.sinwc;
      const float wy = -(uu * w.sinwc) + vv * w.coswc;
      if (!std::isfinite(wx) || !std::isfinite(wy))
        return "wind (inpgrid): non-finite rotated wind at node " + std::to_string(idx);
      (*wx_out)[static_cast<size_t>(k - 1)] = wx;
      (*wy_out)[static_cast<size_t>(k - 1)] = wy;
      seen[static_cast<size_t>(k - 1)] = 1;
    }
  for (size_t k = 1; k < np; ++k) {
    if (!seen[k]) return "wind (inpgrid): KGRPNT did not populate computational slot " + std::to_string(k + 1);
  }
  return "";
}

void stage21_write_wind_compda(const float* wx, const float* wy, int32_t mcgrd, int32_t jwx2, int32_t jwy2,
                               int32_t jwx3, int32_t jwy3, float* compda) {
#if SWG_STAGE21_MUTANT == 2
  // Validation-only gate mutant (stale_wind): intentionally skip per-hour wind update.
  (void)wx;
  (void)wy;
  (void)mcgrd;
  (void)jwx2;
  (void)jwy2;
  (void)jwx3;
  (void)jwy3;
  (void)compda;
#else
  const size_t np = static_cast<size_t>(mcgrd);
  const size_t bytes = np * sizeof(float);
  if (jwx2 > 1) std::memcpy(compda + static_cast<size_t>(jwx2 - 1) * np, wx, bytes);
  if (jwy2 > 1) std::memcpy(compda + static_cast<size_t>(jwy2 - 1) * np, wy, bytes);
  // SWAN 41.51 swanmain.ftn:5229-5230 SWRBC: mirror into JWX3/JWY3 when allocated (> 1).
  if (jwx3 > 1) std::memcpy(compda + static_cast<size_t>(jwx3 - 1) * np, wx, bytes);
  if (jwy3 > 1) std::memcpy(compda + static_cast<size_t>(jwy3 - 1) * np, wy, bytes);
#endif
}

bool Stage21BndCoords::operator==(const Stage21BndCoords& o) const {
  if (coord_kind != o.coord_kind || xy.size() != o.xy.size()) return false;
  for (size_t i = 0; i < xy.size(); ++i) {
    uint64_t a = 0, b = 0;
    const double va = (xy[i] == 0.0) ? 0.0 : xy[i];
    const double vb = (o.xy[i] == 0.0) ? 0.0 : o.xy[i];
    std::memcpy(&a, &va, 8);
    std::memcpy(&b, &vb, 8);
    if (a != b) return false;
  }
  return true;
}

std::string stage21_parse_spc_files(const NestInGrid& ng, const std::vector<std::string>& ascii_texts,
                                    int32_t expected_nspec, std::vector<float>* bspecs_out,
                                    Stage21BndCoords* coords_out, NestBnd* single_bnd_out) {
  if (!bspecs_out) return "bnd: null output buffer";
  if (ascii_texts.empty()) return "bnd: spc_paths must not be empty";
  if (expected_nspec <= 0) return "bnd: expected_nspec must be positive";
  const size_t nbin = static_cast<size_t>(ng.mdc) * static_cast<size_t>(ng.msc);
  std::vector<float> all;
  all.reserve(static_cast<size_t>(expected_nspec) * nbin);
  Stage21BndCoords coords;
  coords.xy.reserve(static_cast<size_t>(expected_nspec) * 2u);
  const int32_t expect_ck = (ng.kspher > 0) ? kLonLat : kLocations;
  int32_t total_loc = 0;
  for (size_t i = 0; i < ascii_texts.size(); ++i) {
    NestBnd b;
    std::string e = read_ascii(ascii_texts[i], &b);
    if (!e.empty()) return "bnd spc[" + std::to_string(i) + "]: " + e;
    if (b.coord_kind != expect_ck) {
      return "bnd spc[" + std::to_string(i) + "]: coordinate kind (" +
             (b.coord_kind == kLonLat ? "LONLAT" : "LOCATIONS") + ") does not match deck KSPHER=" +
             std::to_string(ng.kspher);
    }
    if (coords.coord_kind < 0) coords.coord_kind = b.coord_kind;
    std::vector<float> bs;
    e = respec_nest(ng, b, &bs);
    if (!e.empty()) return "bnd spc[" + std::to_string(i) + "]: " + e;
    total_loc += b.n_loc;
    if (total_loc > expected_nspec) {
      return "bnd: total spectra count exceeds base NBSPEC (" + std::to_string(expected_nspec) + ")";
    }
    all.insert(all.end(), bs.begin(), bs.end());
    coords.xy.insert(coords.xy.end(), b.xy.begin(), b.xy.end());
    if (single_bnd_out && ascii_texts.size() == 1) *single_bnd_out = std::move(b);
  }
  if (total_loc != expected_nspec) {
    return "bnd: total spectra count " + std::to_string(total_loc) + " != base NBSPEC " + std::to_string(expected_nspec);
  }
  *bspecs_out = std::move(all);
  if (coords_out) *coords_out = std::move(coords);
  return "";
}

std::string stage21_check_boundnest_bgridp(const NestInGrid& ng, const NestBnd& bnd, const int32_t* base_bgridp,
                                           int32_t base_nbgrpt) {
  if (!base_bgridp || base_nbgrpt <= 0) return "bnd: invalid base BGRIDP";
  auto active_tuples = [](const int32_t* bg, int32_t n) {
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(n) * 4u);
    for (int32_t i = 0; i < n; ++i) {
      if (bg[6 * i + 1] != 1) continue;
      out.push_back(bg[6 * i + 0]);  // INDXGR
      out.push_back(bg[6 * i + 2]);  // W1 * 1000
      out.push_back(bg[6 * i + 3]);  // K1
      out.push_back(bg[6 * i + 5]);  // K2
    }
    return out;
  };
  const std::vector<int32_t> base_act = active_tuples(base_bgridp, base_nbgrpt);
  for (bool closed : {true, false}) {
    std::vector<int32_t> cand;
    const std::string e = swbcpt_bgridp(ng, bnd, closed, &cand);
    if (!e.empty()) continue;
    if (active_tuples(cand.data(), static_cast<int32_t>(cand.size() / 6)) == base_act) return "";
  }
  return "bnd: BOUNDNEST1 location coordinates/order do not match base capsule BGRIDP";
}

std::string stage21_apply_bspecs_bgridp(const NestInGrid& ng, const float* bspecs, int32_t nspec,
                                        const int32_t* bgridp, int32_t nbgrpt, float* ac2, float* compda,
                                        int32_t* n_written, const uint8_t* slot_on, int32_t* n_skipped) {
  if (n_skipped) *n_skipped = 0;
  if (!bspecs || !bgridp || !ac2 || nspec <= 0 || nbgrpt <= 0) return "bnd: invalid BSPECS or BGRIDP";
#if SWG_STAGE21_MUTANT == 3
  (void)slot_on;
  // Validation-only gate mutant (stale_bnd): intentionally skip per-hour boundary injection.
  (void)ng;
  (void)compda;
  if (n_written) *n_written = 0;
  return "";
#else
  const size_t nbin = static_cast<size_t>(ng.mdc) * static_cast<size_t>(ng.msc);
  int32_t nw = 0;
  // SWAN 41.51 swanmain.ftn:7202-7229 SNEXTI: identical path for BOUNDNEST1 and BOUNDSPEC SEGMENT IJ
  for (int32_t i = 0; i < nbgrpt; ++i) {
    const int32_t indxgr = bgridp[6 * i + 0];
    const int32_t flag = bgridp[6 * i + 1];
    if (flag != 1) continue;
    const float w1 = 0.001f * static_cast<float>(bgridp[6 * i + 2]);
    const int32_t k1 = bgridp[6 * i + 3];
    const float w2 = 1.f - w1;
    const int32_t k2 = bgridp[6 * i + 5];
    if (indxgr < 1 || indxgr > ng.mcgrd || k1 < 1 || k1 > nspec || k2 < 1 || k2 > nspec)
      return "bnd: BGRIDP index out of range";
    // #27 wet_mask: SWAN 41.51 SWBCPT (swanpre2.ftn:5780-5815) has no BGRIDP entry for a KGRPNT == 1 endpoint
    if (slot_on && !slot_on[indxgr - 1]) {
      if (n_skipped) ++*n_skipped;
      continue;
    }
    float* dst = ac2 + static_cast<size_t>(indxgr - 1) * nbin;
    sintrp(w1, w2, bspecs + static_cast<size_t>(k1 - 1) * nbin, bspecs + static_cast<size_t>(k2 - 1) * nbin, dst,
           ng.spcdir, ng.spcsig, ng.mdc, ng.msc, ng.ddir, ng.frintf, ng.fulcir);
    if (compda && ng.jhsibc >= 1) {
      float etot = 0.f;
      for (int32_t is = 0; is < ng.msc; ++is) {
        const float sig2 = ng.spcsig[is] * ng.spcsig[is];
        for (int32_t id = 0; id < ng.mdc; ++id)
          etot = etot + sig2 * dst[static_cast<size_t>(is) * static_cast<size_t>(ng.mdc) + static_cast<size_t>(id)];
      }
      const float hs = (etot > 0.f) ? (4.f * std::sqrt(ng.frintf * ng.ddir * etot)) : 0.f;
      compda[static_cast<size_t>(ng.jhsibc - 1) * static_cast<size_t>(ng.mcgrd) + static_cast<size_t>(indxgr - 1)] = hs;
    }
    ++nw;
  }
  if (n_written) *n_written = nw;
  return "";
#endif
}

#if defined(SWG_STAGE21_MUTANT) && SWG_STAGE21_MUTANT == 3
std::string stage21_apply_bspecs_bgridp_sparse(const NestInGrid& ng, const float* bspecs, int32_t nspec,
                                               const int32_t* bgridp, int32_t nbgrpt, float* compda,
                                               std::vector<int32_t>* bpt_k0_out, std::vector<float>* bpt_vals_out,
                                               int32_t* n_written, const float* mutant_base_ac2,
                                               const uint8_t* slot_on, int32_t* n_skipped) {
  if (n_skipped) *n_skipped = 0;
  // Validation-only gate mutant (stale_bnd) on the actual release sparse path: scatter base hour-0 boundary spectra
  // through m1_scatter_bpt_ac2_kernel instead of applying per-hour BSPECS.
  if (!bgridp || !bpt_k0_out || !bpt_vals_out || nspec <= 0 || nbgrpt <= 0) return "bnd: invalid BSPECS or BGRIDP";
  (void)bspecs;
  bpt_k0_out->clear();
  bpt_vals_out->clear();
  const size_t nbin = static_cast<size_t>(ng.mdc) * static_cast<size_t>(ng.msc);
  std::map<int32_t, size_t> k0_to_slot;
  int32_t nw = 0;
  std::vector<float> tmp(nbin, 0.f);
  for (int32_t i = 0; i < nbgrpt; ++i) {
    const int32_t indxgr = bgridp[6 * i + 0];
    const int32_t flag = bgridp[6 * i + 1];
    if (flag != 1) continue;
    if (indxgr < 1 || indxgr > ng.mcgrd) return "bnd: BGRIDP index out of range";
    const int32_t k0 = indxgr - 1;
    if (slot_on && !slot_on[k0]) {
      if (n_skipped) ++*n_skipped;
      continue;
    }
    if (mutant_base_ac2) {
      std::memcpy(tmp.data(), mutant_base_ac2 + static_cast<size_t>(k0) * nbin, nbin * sizeof(float));
    } else {
      std::fill(tmp.begin(), tmp.end(), 0.f);
    }
    auto it = k0_to_slot.find(k0);
    if (it == k0_to_slot.end()) {
      const size_t slot = bpt_k0_out->size();
      k0_to_slot.emplace(k0, slot);
      bpt_k0_out->push_back(k0);
      bpt_vals_out->insert(bpt_vals_out->end(), tmp.begin(), tmp.end());
    } else {
      std::memcpy(bpt_vals_out->data() + it->second * nbin, tmp.data(), nbin * sizeof(float));
    }
    ++nw;
  }
  (void)compda;
  if (n_written) *n_written = nw;
  return "";
}
#else
std::string stage21_apply_bspecs_bgridp_sparse(const NestInGrid& ng, const float* bspecs, int32_t nspec,
                                               const int32_t* bgridp, int32_t nbgrpt, float* compda,
                                               std::vector<int32_t>* bpt_k0_out, std::vector<float>* bpt_vals_out,
                                               int32_t* n_written, const uint8_t* slot_on, int32_t* n_skipped) {
  if (n_skipped) *n_skipped = 0;
  if (!bspecs || !bgridp || !bpt_k0_out || !bpt_vals_out || nspec <= 0 || nbgrpt <= 0)
    return "bnd: invalid BSPECS or BGRIDP";
  bpt_k0_out->clear();
  bpt_vals_out->clear();
  const size_t nbin = static_cast<size_t>(ng.mdc) * static_cast<size_t>(ng.msc);
  // Deduplicate active INDXGR preserving SWAN's exact last-writer-wins semantics for data-race-free GPU scatter.
  std::map<int32_t, size_t> k0_to_slot;
  int32_t nw = 0;
  std::vector<float> tmp(nbin);
  for (int32_t i = 0; i < nbgrpt; ++i) {
    const int32_t indxgr = bgridp[6 * i + 0];
    const int32_t flag = bgridp[6 * i + 1];
    if (flag != 1) continue;
    const float w1 = 0.001f * static_cast<float>(bgridp[6 * i + 2]);
    const int32_t k1 = bgridp[6 * i + 3];
    const float w2 = 1.f - w1;
    const int32_t k2 = bgridp[6 * i + 5];
    if (indxgr < 1 || indxgr > ng.mcgrd || k1 < 1 || k1 > nspec || k2 < 1 || k2 > nspec)
      return "bnd: BGRIDP index out of range";
    // #27 wet_mask: SWAN 41.51 SWBCPT (swanpre2.ftn:5780-5815) has no BGRIDP entry for a KGRPNT == 1 endpoint
    if (slot_on && !slot_on[indxgr - 1]) {
      if (n_skipped) ++*n_skipped;
      continue;
    }
    sintrp(w1, w2, bspecs + static_cast<size_t>(k1 - 1) * nbin, bspecs + static_cast<size_t>(k2 - 1) * nbin,
           tmp.data(), ng.spcdir, ng.spcsig, ng.mdc, ng.msc, ng.ddir, ng.frintf, ng.fulcir);
    const int32_t k0 = indxgr - 1;
    auto it = k0_to_slot.find(k0);
    if (it == k0_to_slot.end()) {
      const size_t slot = bpt_k0_out->size();
      k0_to_slot.emplace(k0, slot);
      bpt_k0_out->push_back(k0);
      bpt_vals_out->insert(bpt_vals_out->end(), tmp.begin(), tmp.end());
    } else {
      std::memcpy(bpt_vals_out->data() + it->second * nbin, tmp.data(), nbin * sizeof(float));
    }
    if (compda && ng.jhsibc >= 1) {
      float etot = 0.f;
      for (int32_t is = 0; is < ng.msc; ++is) {
        const float sig2 = ng.spcsig[is] * ng.spcsig[is];
        for (int32_t id = 0; id < ng.mdc; ++id)
          etot = etot + sig2 * tmp[static_cast<size_t>(is) * static_cast<size_t>(ng.mdc) + static_cast<size_t>(id)];
      }
      const float hs = (etot > 0.f) ? (4.f * std::sqrt(ng.frintf * ng.ddir * etot)) : 0.f;
      compda[static_cast<size_t>(ng.jhsibc - 1) * static_cast<size_t>(ng.mcgrd) + static_cast<size_t>(k0)] = hs;
    }
    ++nw;
  }
  if (n_written) *n_written = nw;
  return "";
}
#endif

bool stage21_ac2_interior_is_zero(const float* ac2, int32_t mcgrd, int32_t nbin, const int32_t* bgridp, int32_t nbgrpt) {
  if (!ac2 || mcgrd < 1 || nbin < 1) return false;
  std::vector<uint8_t> is_bpt(static_cast<size_t>(mcgrd), 0);
  if (bgridp && nbgrpt > 0) {
    for (int32_t i = 0; i < nbgrpt; ++i) {
      if (bgridp[6 * i + 1] != 1) continue;
      const int32_t k = bgridp[6 * i + 0];
      if (k >= 1 && k <= mcgrd) is_bpt[static_cast<size_t>(k - 1)] = 1;
    }
  }
  const size_t unb = static_cast<size_t>(nbin);
  for (int32_t k = 0; k < mcgrd; ++k) {
    if (is_bpt[static_cast<size_t>(k)]) continue;
    const float* p = ac2 + static_cast<size_t>(k) * unb;
    for (size_t b = 0; b < unb; ++b)
      if (f32_bits(p[b]) != 0u) return false;
  }
  return true;
}

void stage21_plan_tiles(const std::vector<float>& wlevs, int32_t max_tile, bool group_by_wlev,
                        std::vector<Stage21TilePlan>* tiles, int32_t* n_wlev_groups) {
  tiles->clear();
  if (max_tile < 1) max_tile = 1;
  std::set<uint32_t> distinct;
  for (float w : wlevs) distinct.insert(stage21_wlev_bits(w));
  if (n_wlev_groups) *n_wlev_groups = static_cast<int32_t>(distinct.size());

  if (!group_by_wlev) {
    tiles->reserve(wlevs.size());
    for (size_t i = 0; i < wlevs.size(); ++i) {
      Stage21TilePlan tp;
      tp.wlev = (wlevs[i] == 0.f) ? 0.f : wlevs[i];
      tp.wlev_bits = stage21_wlev_bits(tp.wlev);
      tp.hour_indices.push_back(static_cast<int32_t>(i));
      tiles->push_back(std::move(tp));
    }
    return;
  }

  // Group by exact IEEE-754 float32 bits in deterministic first-seen order.
  std::vector<uint32_t> group_order;
  std::map<uint32_t, std::pair<float, std::vector<int32_t>>> groups;
  for (size_t i = 0; i < wlevs.size(); ++i) {
    const float w = (wlevs[i] == 0.f) ? 0.f : wlevs[i];
    const uint32_t bits = stage21_wlev_bits(w);
    auto it = groups.find(bits);
    if (it == groups.end()) {
      group_order.push_back(bits);
      groups.emplace(bits, std::make_pair(w, std::vector<int32_t>{static_cast<int32_t>(i)}));
    } else {
      it->second.second.push_back(static_cast<int32_t>(i));
    }
  }

  for (uint32_t bits : group_order) {
    const auto& g = groups[bits];
    const std::vector<int32_t>& idxs = g.second;
    for (size_t pos = 0; pos < idxs.size(); pos += static_cast<size_t>(max_tile)) {
      const size_t end = (pos + static_cast<size_t>(max_tile) < idxs.size()) ? (pos + static_cast<size_t>(max_tile)) : idxs.size();
      Stage21TilePlan tp;
      tp.wlev = g.first;
      tp.wlev_bits = bits;
      tp.hour_indices.assign(idxs.begin() + static_cast<std::ptrdiff_t>(pos), idxs.begin() + static_cast<std::ptrdiff_t>(end));
      tiles->push_back(std::move(tp));
    }
  }
}

void stage21_plan_tiles_masked(const std::vector<float>& wlevs, const std::vector<int32_t>& mask_ids, int32_t max_tile,
                               bool group_by_wlev, std::vector<Stage21TilePlan>* tiles, int32_t* n_groups) {
  tiles->clear();
  if (max_tile < 1) max_tile = 1;
  const size_t H = wlevs.size();
  auto mid = [&](size_t i) -> int32_t { return i < mask_ids.size() ? mask_ids[i] : -1; };
  std::set<std::pair<uint32_t, int32_t>> distinct;
  for (size_t i = 0; i < H; ++i) distinct.insert({stage21_wlev_bits(wlevs[i]), mid(i)});
  if (n_groups) *n_groups = static_cast<int32_t>(distinct.size());
  if (!group_by_wlev) {
    tiles->reserve(H);
    for (size_t i = 0; i < H; ++i) {
      Stage21TilePlan tp;
      tp.wlev = (wlevs[i] == 0.f) ? 0.f : wlevs[i];
      tp.wlev_bits = stage21_wlev_bits(tp.wlev);
      tp.mask_id = mid(i);
      tp.hour_indices.push_back(static_cast<int32_t>(i));
      tiles->push_back(std::move(tp));
    }
    return;
  }
  // Group by exact (WLEV float32 bits, exact raw-mask identity) in deterministic first-seen order.
  std::vector<std::pair<uint32_t, int32_t>> order;
  std::map<std::pair<uint32_t, int32_t>, std::pair<float, std::vector<int32_t>>> groups;
  for (size_t i = 0; i < H; ++i) {
    const float w = (wlevs[i] == 0.f) ? 0.f : wlevs[i];
    const std::pair<uint32_t, int32_t> key{stage21_wlev_bits(w), mid(i)};
    auto it = groups.find(key);
    if (it == groups.end()) {
      order.push_back(key);
      groups.emplace(key, std::make_pair(w, std::vector<int32_t>{static_cast<int32_t>(i)}));
    } else {
      it->second.second.push_back(static_cast<int32_t>(i));
    }
  }
  for (const auto& key : order) {
    const auto& g = groups[key];
    const std::vector<int32_t>& idxs = g.second;
    for (size_t pos = 0; pos < idxs.size(); pos += static_cast<size_t>(max_tile)) {
      const size_t end = std::min(pos + static_cast<size_t>(max_tile), idxs.size());
      Stage21TilePlan tp;
      tp.wlev = g.first;
      tp.wlev_bits = key.first;
      tp.mask_id = key.second;
      tp.hour_indices.assign(idxs.begin() + static_cast<std::ptrdiff_t>(pos), idxs.begin() + static_cast<std::ptrdiff_t>(end));
      tiles->push_back(std::move(tp));
    }
  }
}

void stage21_plan_tiles_hetero(const std::vector<float>& wlevs, const std::vector<int32_t>& mask_ids, int32_t max_tile,
                               bool group_by_wlev, std::vector<Stage21TilePlan>* tiles, int32_t* n_groups) {
  tiles->clear();
  if (max_tile < 1) max_tile = 1;
  const size_t H = wlevs.size();
  auto mid = [&](size_t i) -> int32_t { return i < mask_ids.size() ? mask_ids[i] : -1; };
  std::set<std::pair<uint32_t, int32_t>> distinct;
  for (size_t i = 0; i < H; ++i) distinct.insert({stage21_wlev_bits(wlevs[i]), mid(i)});
  if (n_groups) *n_groups = static_cast<int32_t>(distinct.size());
  if (H == 0) return;

  std::vector<int32_t> order(H);
  for (size_t i = 0; i < H; ++i) order[i] = static_cast<int32_t>(i);
  if (group_by_wlev) {
    // Sort deterministically by (mask_id, wlev_bits, hour_idx) for fast-rebind delta reuse & matched convergence iters.
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      const int32_t ma = mid(static_cast<size_t>(a)), mb = mid(static_cast<size_t>(b));
      if (ma != mb) return ma < mb;
      const uint32_t wa = stage21_wlev_bits(wlevs[static_cast<size_t>(a)]);
      const uint32_t wb = stage21_wlev_bits(wlevs[static_cast<size_t>(b)]);
      if (wa != wb) return wa < wb;
      return a < b;
    });
  }

  for (size_t pos = 0; pos < H; pos += static_cast<size_t>(max_tile)) {
    const size_t end = std::min(pos + static_cast<size_t>(max_tile), H);
    const int32_t h0 = order[pos];
    Stage21TilePlan tp;
    tp.wlev = (wlevs[static_cast<size_t>(h0)] == 0.f) ? 0.f : wlevs[static_cast<size_t>(h0)];
    tp.wlev_bits = stage21_wlev_bits(tp.wlev);
    tp.mask_id = mid(static_cast<size_t>(h0));
    tp.hour_indices.assign(order.begin() + static_cast<std::ptrdiff_t>(pos), order.begin() + static_cast<std::ptrdiff_t>(end));
    tiles->push_back(std::move(tp));
  }
}

namespace {

// SWAN 41.51 swanpre1.ftn:5770-5800 PVALID: inside 1..MXC x 1..MYC and KGRPNT(IX,IY) > 1.
struct CgGrid {
  int32_t mxc, myc;
  std::vector<int32_t> kg;  // Fortran KGRPNT(MXC,MYC) linear order: (ix-1) + (iy-1)*mxc
  bool pvalid(int32_t ix, int32_t iy) const {
    if (ix < 1 || iy < 1 || ix > mxc || iy > myc) return false;
    return kg[static_cast<size_t>(iy - 1) * static_cast<size_t>(mxc) + static_cast<size_t>(ix - 1)] > 1;
  }
  int32_t& at(int32_t ix, int32_t iy) {
    return kg[static_cast<size_t>(iy - 1) * static_cast<size_t>(mxc) + static_cast<size_t>(ix - 1)];
  }
  // SWAN 41.51 swanpre1.ftn:5803-5880 VALIDBP (WNP is an output argument; it keeps the value of the LAST call).
  bool validbp(int32_t ix, int32_t iy, int32_t* wnp) const {
    bool v = true;
    int32_t w = 0;
    if (pvalid(ix - 1, iy)) w = w + 1;
    if (pvalid(ix, iy - 1)) w = w + 1;
    if (pvalid(ix + 1, iy)) w = w + 1;
    if (pvalid(ix, iy + 1)) w = w + 1;
    *wnp = w;
    if (w == 0) v = false;
    if (w == 1) v = false;
    if ((w == 2) && ((pvalid(ix, iy - 1) && pvalid(ix, iy + 1)) || (pvalid(ix - 1, iy) && pvalid(ix + 1, iy)) ||
                     (pvalid(ix - 1, iy) && pvalid(ix, iy + 1) && !pvalid(ix - 1, iy + 1)) ||
                     (pvalid(ix - 1, iy) && pvalid(ix, iy - 1) && !pvalid(ix - 1, iy - 1)) ||
                     (pvalid(ix + 1, iy) && pvalid(ix, iy - 1) && !pvalid(ix + 1, iy - 1)) ||
                     (pvalid(ix + 1, iy) && pvalid(ix, iy + 1) && !pvalid(ix + 1, iy + 1))))
      v = false;
    if ((w == 3) && ((!pvalid(ix - 1, iy) && !pvalid(ix + 1, iy - 1) && !pvalid(ix + 1, iy + 1)) ||
                     (!pvalid(ix + 1, iy) && !pvalid(ix - 1, iy - 1) && !pvalid(ix - 1, iy + 1)) ||
                     (!pvalid(ix, iy - 1) && !pvalid(ix - 1, iy + 1) && !pvalid(ix + 1, iy + 1)) ||
                     (!pvalid(ix, iy + 1) && !pvalid(ix - 1, iy - 1) && !pvalid(ix + 1, iy - 1))))
      v = false;
    return v;
  }
  // SWAN 41.51 swanpre1.ftn:6120-6155 SEPARAREA: sequential IFs, the last true one wins.
  void separarea(int32_t ix, int32_t iy, int32_t* idir) const {
    if (!pvalid(ix - 1, iy + 1) && !pvalid(ix, iy - 1)) *idir = 1;
    if (!pvalid(ix - 1, iy - 1) && !pvalid(ix + 1, iy)) *idir = 2;
    if (!pvalid(ix + 1, iy - 1) && !pvalid(ix, iy + 1)) *idir = 3;
    if (!pvalid(ix + 1, iy + 1) && !pvalid(ix - 1, iy)) *idir = 4;
    // mirrored situation
    if (!pvalid(ix - 1, iy - 1) && !pvalid(ix, iy + 1)) *idir = 4;
    if (!pvalid(ix + 1, iy - 1) && !pvalid(ix - 1, iy)) *idir = 1;
    if (!pvalid(ix + 1, iy + 1) && !pvalid(ix, iy - 1)) *idir = 2;
    if (!pvalid(ix - 1, iy + 1) && !pvalid(ix + 1, iy)) *idir = 3;
  }
};

}  // namespace

std::string stage21_cgboun(int32_t mxc, int32_t myc, const uint8_t* mask, std::vector<uint8_t>* active_out,
                           std::vector<int32_t>* removed_ixiy) {
  if (!mask || !active_out || !removed_ixiy) return "cgboun: null argument";
  if (mxc < 1 || myc < 1 || static_cast<int64_t>(mxc) * static_cast<int64_t>(myc) > (int64_t(1) << 28))
    return "cgboun: invalid MXC/MYC";
  removed_ixiy->clear();
  const size_t ng = static_cast<size_t>(mxc) * static_cast<size_t>(myc);
  CgGrid g{mxc, myc, std::vector<int32_t>(ng, 1)};
  // SWAN 41.51 swanpre1.ftn:5267-5313 SWDIM numbering: DO IX = 1, MXC; DO IY = 1, MYC; MCGRD = MCGRD + 1.
  int32_t mcgrd = 1;
  for (int32_t ix = 1; ix <= mxc; ++ix)
    for (int32_t iy = 1; iy <= myc; ++iy) {
      const uint8_t m = mask[static_cast<size_t>(iy - 1) * static_cast<size_t>(mxc) + static_cast<size_t>(ix - 1)];
      if (m > 1) return "cgboun: mask byte > 1 at (ix,iy)=(" + std::to_string(ix) + "," + std::to_string(iy) + ")";
      if (m == 1) g.at(ix, iy) = ++mcgrd;
    }
  // SWAN 41.51 swanpre1.ftn:5583-5700 CGBOUN 2-D branch, serial (NGRBGL == 0).
  std::vector<uint8_t> scannd(static_cast<size_t>(mcgrd) + 1, 0);  // SCANND(1..MCGRD)
  auto sc = [&](int32_t icgrd) -> uint8_t& { return scannd[static_cast<size_t>(icgrd)]; };
  // IXNEW/IYNEW are CGBOUN locals that persist across boundary traces: the SEPARAREA call at a trace start
  // (swanpre1.ftn:5641) reads the values left by the PREVIOUS trace (its closing probe). The first trace start is
  // the first surviving cell in scan order, whose (ix-1,iy) and (ix,iy-1) are invalid -> WNP <= 2, so the undefined
  // initial values are provably never read; `have_new` enforces that proof fail-closed.
  int32_t ixnew = 0, iynew = 0;
  bool have_new = false;
  const int64_t kMaxSteps = 16 * static_cast<int64_t>(ng) + 64;
  int64_t steps = 0;
  auto remove = [&](int32_t ix, int32_t iy) {
    removed_ixiy->push_back(ix);
    removed_ixiy->push_back(iy);
  };
  for (int32_t ixc = 1; ixc <= mxc; ++ixc) {
    for (int32_t iyc = 1; iyc <= myc; ++iyc) {
      const int32_t icgrd = g.at(ixc, iyc);
      if (icgrd <= 1) continue;
      int32_t wnp = 0, wtmp = 0;
      if (!g.validbp(ixc, iyc, &wnp) ||
          (!g.validbp(ixc - 1, iyc, &wtmp) && !g.validbp(ixc + 1, iyc, &wtmp) && !g.validbp(ixc, iyc - 1, &wtmp) &&
           !g.validbp(ixc, iyc + 1, &wtmp))) {
        g.at(ixc, iyc) = 1;
        sc(icgrd) = 1;
        remove(ixc, iyc);
      }
      if (sc(icgrd) != 0) continue;
      if (g.pvalid(ixc - 1, iyc)) continue;
      if (!g.validbp(ixc, iyc, &wnp)) continue;
      int32_t ixold = ixc, iyold = iyc;
      sc(g.at(ixold, iyold)) = 1;
      int32_t idir = 4;
      if (wnp == 3) {
        if (!have_new) return "cgboun: SEPARAREA would read undefined IXNEW/IYNEW (unsupported mask topology)";
        g.separarea(ixnew, iynew, &idir);
      }
      for (;;) {
        if (++steps > kMaxSteps) return "cgboun: boundary trace did not close (non-terminating in SWAN 41.51)";
        if (idir == 1) {
          ixnew = ixold + 1;
          iynew = iyold;
        } else if (idir == 2) {
          ixnew = ixold;
          iynew = iyold + 1;
        } else if (idir == 3) {
          ixnew = ixold - 1;
          iynew = iyold;
        } else if (idir == 4) {
          ixnew = ixold;
          iynew = iyold - 1;
        }
        have_new = true;
        if (g.pvalid(ixnew, iynew) && g.validbp(ixnew, iynew, &wnp)) {
          if (sc(g.at(ixnew, iynew)) >= 1) break;  // GOTO 70
          sc(g.at(ixnew, iynew)) = 1;
          ixold = ixnew;
          iyold = iynew;
          idir = idir - 1;
          if (wnp == 3) g.separarea(ixnew, iynew, &idir);
          if (idir == 0) idir = 4;
        } else {
          idir = idir + 1;
          int32_t wtmp2 = 0;
          if (!g.validbp(ixnew, iynew, &wtmp2) && g.pvalid(ixnew, iynew)) {
            g.at(ixnew, iynew) = 1;
            remove(ixnew, iynew);
            sc(1) = 1;  // SCANND(KGRPNT(IXNEW,IYNEW)) with KGRPNT already 1
          }
          if (idir == 5) idir = 1;
        }
      }
    }
  }
  active_out->assign(ng, 0);
  for (size_t i = 0; i < ng; ++i) (*active_out)[i] = g.kg[i] > 1 ? 1 : 0;
  return "";
}

std::string stage21_bind_wet_mask(int32_t mxc, int32_t myc, int32_t mcgrd, bool oned, const int32_t* kgrpnt_base,
                                  const int32_t* bgridp, int32_t nbgrpt, const uint8_t* mask, Stage21WetMaskBind* out) {
  if (!kgrpnt_base || !mask || !out || mcgrd < 2) return "wet_mask: invalid arguments";
  out->kgrpnt_h.clear();
  out->slot_on.clear();
  out->removed_ixiy.clear();
  out->active_nodes = out->ref_only_nodes = out->bnd_active = out->bnd_masked_skipped = 0;
  if (oned) return "wet_mask: ONED decks are not supported (CGBOUN 1-D branch)";
  std::vector<uint8_t> active;
  std::string e = stage21_cgboun(mxc, myc, mask, &active, &out->removed_ixiy);
  if (!e.empty()) return "wet_mask: " + e;
  const size_t ng = static_cast<size_t>(mxc) * static_cast<size_t>(myc);
  out->kgrpnt_h.assign(ng, 1);
  out->slot_on.assign(static_cast<size_t>(mcgrd), 0);
  std::string first_ref;
  for (size_t i = 0; i < ng; ++i) {
    if (!active[i]) continue;
    const int32_t kb = kgrpnt_base[i];
    if (kb <= 1 || kb > mcgrd) {
      if (out->ref_only_nodes++ == 0)
        first_ref = "(ix,iy)=(" + std::to_string(i % static_cast<size_t>(mxc) + 1) + "," +
                    std::to_string(i / static_cast<size_t>(mxc) + 1) + ")";
      continue;
    }
    out->kgrpnt_h[i] = kb;
    out->slot_on[static_cast<size_t>(kb - 1)] = 1;
    ++out->active_nodes;
  }
  for (int32_t ib = 0; ib < nbgrpt; ++ib) {
    if (!bgridp || bgridp[6 * ib + 1] != 1) continue;
    const int32_t kb = bgridp[6 * ib + 0];
    if (kb < 1 || kb > mcgrd) return "wet_mask: BGRIDP index out of range";
    if (out->slot_on[static_cast<size_t>(kb - 1)]) ++out->bnd_active;
    else ++out->bnd_masked_skipped;
  }
  if (out->ref_only_nodes > 0)
    return "wet_mask: " + std::to_string(out->ref_only_nodes) + " active cell(s) not in the base capsule KGRPNT (ref_only), first " +
           first_ref;
  if (out->active_nodes == 0) return "wet_mask: no active computational cell remains after CGBOUN";
  if (nbgrpt > 0 && out->bnd_active == 0)
    return "wet_mask: all " + std::to_string(out->bnd_masked_skipped) +
           " BGRIDP boundary points are masked or removed by CGBOUN (no active boundary)";
  return "";
}

int32_t stage21_count_wet_active(const int32_t* kgrpnt_h, int32_t ngrid, const float* botlev, int32_t mcgrd, float wlev,
                                 float depmin) {
  int32_t n = 0;
  for (int32_t i = 0; i < ngrid; ++i) {
    const int32_t k = kgrpnt_h[i];
    if (k <= 1 || k > mcgrd) continue;
    const float depw = botlev[k - 1] + wlev;  // SWAN 41.51 swanmain.ftn:5156-5172 SWRBC
    if (depw > depmin) ++n;
  }
  return n;
}

int32_t stage21_apply_inactive_dep(const int32_t* kgrpnt_h, int32_t ngrid, int32_t mcgrd, int32_t jdp1, int32_t jdp2,
                                   int32_t jdp3, float* compda) {
  std::vector<uint8_t> on(static_cast<size_t>(mcgrd), 0);
  for (int32_t i = 0; i < ngrid; ++i) {
    const int32_t k = kgrpnt_h[i];
    if (k > 1 && k <= mcgrd) on[static_cast<size_t>(k - 1)] = 1;
  }
  const size_t np = static_cast<size_t>(mcgrd);
  int32_t n = 0;
  for (int32_t k = 1; k < mcgrd; ++k) {
    if (on[static_cast<size_t>(k)]) continue;
    for (int32_t jc : {jdp1, jdp2, jdp3})
      if (jc > 1) compda[static_cast<size_t>(jc - 1) * np + static_cast<size_t>(k)] = -999.0f;
    ++n;
  }
  return n;
}

std::vector<std::string> stage21_default_qty(bool has_dissurf, bool has_isurf) {
  std::vector<std::string> q = {"DEP", "HS", "RTP", "TM01", "DIR", "DSPR"};
  if (has_isurf) q.push_back("QB");
  if (has_dissurf) q.push_back("DISSURF");
  return q;
}

#if defined(SWG_STAGE21_MUTANT) && SWG_STAGE21_MUTANT != 0
const char* stage21_mutant_name() {
#if SWG_STAGE21_MUTANT == 1
  return "stale_wlev";
#elif SWG_STAGE21_MUTANT == 2
  return "stale_wind";
#elif SWG_STAGE21_MUTANT == 3
  return "stale_bnd";
#endif
}
#endif


// ---------------------------------------------------------------------------------------------------------------
// #27 rev 2.2: INPGRID BOTTOM + SVALQI BOTLEV of a masked hour (swanmain.ftn:5150-5157, 5573ff)
std::string stage21_inbottom_make(double xpinp, double ypinp, double alpinp, int64_t mxinp, int64_t myinp,
                                  double dxinp, double dyinp, double excval, float xoffs, float yoffs, int32_t mxc,
                                  int32_t myc, std::vector<float> raw, Stage21InBottom* out) {
  if (!out) return "bottom: null output";
  if (!std::isfinite(xpinp) || !std::isfinite(ypinp) || !std::isfinite(alpinp) || !std::isfinite(dxinp) ||
      !std::isfinite(dyinp) || !std::isfinite(excval))
    return "bottom_inpgrid: non-finite value";
  if (alpinp != 0.0) return "bottom_inpgrid: alpinp must be 0 (rotated input grids are not supported)";
  if (mxinp != static_cast<int64_t>(mxc) - 1 || myinp != static_cast<int64_t>(myc) - 1)
    return "bottom_inpgrid: mxinp/myinp must equal MXC-1/MYC-1 (" + std::to_string(mxc - 1) + "/" +
           std::to_string(myc - 1) + ": wet_mask indexes bottom.bot)";
  if (myc < 2) return "bottom_inpgrid: 1-D grids are not supported";
  const float dxg = static_cast<float>(dxinp), dyg = static_cast<float>(dyinp);
  if (!(dxg > 0.0f) || !(dyg > 0.0f) || !std::isfinite(dxg) || !std::isfinite(dyg))
    return "bottom_inpgrid: dxinp/dyinp must be finite and > 0";
  if (std::fabs(xpinp) > 1e17 || std::fabs(ypinp) > 1e17) return "bottom_inpgrid: |xpinp|/|ypinp| > 1e17";
  const size_t n = static_cast<size_t>(mxc) * static_cast<size_t>(myc);
  if (raw.size() != n) return "bottom: " + std::to_string(raw.size()) + " values, expected MXC*MYC = " + std::to_string(n);
  for (size_t i = 0; i < n; ++i)
    if (!std::isfinite(raw[i])) return "bottom: non-finite value at index " + std::to_string(i);
  Stage21InBottom b;
  b.mxg = mxc;
  b.myg = myc;
  // READXY (swanser.ftn:163-180): the CGRID origin set XOFFS/YOFFS; XX = 0 when EQREAL(XOFFS, REAL(XTMP))
  // (OPTG 1), else REAL(XTMP - DBLE(XOFFS)).
  b.xpg = swg::phys::qcm::detail::eqreal(xoffs, static_cast<float>(xpinp)) ? 0.0f
                                                               : static_cast<float>(xpinp - static_cast<double>(xoffs));
  b.ypg = swg::phys::qcm::detail::eqreal(yoffs, static_cast<float>(ypinp)) ? 0.0f
                                                               : static_cast<float>(ypinp - static_cast<double>(yoffs));
  b.dxg = dxg;
  b.dyg = dyg;
  b.excfld = static_cast<float>(excval);
  if (!std::isfinite(b.excfld)) return "bottom: excval is not a finite REAL*4";
  b.raw = std::move(raw);
  *out = std::move(b);
  return "";
}

std::string stage21_botlev_svalqi(const Stage21InBottom& b, const uint8_t* mask, int32_t mxc, int32_t myc,
                                  int32_t mcgrd, const int32_t* kgrpnt, const float* xcgrid, const float* ycgrid,
                                  float* botlev, std::vector<float>* scratch) {
  if (!kgrpnt || !xcgrid || !ycgrid || !botlev || !scratch) return "botlev: null buffer";
  if (b.mxg != mxc || b.myg != myc || mxc < 2 || myc < 2) return "botlev: bottom grid differs from MXC x MYC";
  const size_t n = static_cast<size_t>(mxc) * static_cast<size_t>(myc);
  if (b.raw.size() != n) return "botlev: bottom not bound";
  const float* arr = b.raw.data();
  if (mask) {
    scratch->assign(b.raw.begin(), b.raw.end());
    for (size_t i = 0; i < n; ++i)
      if (mask[i] == 0) (*scratch)[i] = b.excfld;
    arr = scratch->data();
  }
  swg::phys::qcm::InGrid g;
  g.igtype = 1;
  g.mxg = b.mxg;
  g.myg = b.myg;
  g.xpg = b.xpg;
  g.ypg = b.ypg;
  g.cospg = 1.0f;  // ALPINP = 0: ALPG = PI2*(0 - NINT(0)) = 0
  g.sinpg = 0.0f;
  g.dxg = b.dxg;
  g.dyg = b.dyg;
  g.excfld = b.excfld;
  g.arr = arr;
  for (int32_t iy = 0; iy < myc; ++iy)
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const size_t i = static_cast<size_t>(ix) + static_cast<size_t>(iy) * static_cast<size_t>(mxc);
      const int32_t k = kgrpnt[i];
      if (k <= 1) continue;
      if (k > mcgrd) return "botlev: KGRPNT out of range";
      int32_t st = 0;
      const float d = swg::phys::qcm::detail::svalqi(xcgrid[i], ycgrid[i], g, 1, &st);
      if (st != 0) return "botlev: SVALQI status " + std::to_string(st);
      if (!std::isfinite(d) || swg::phys::qcm::detail::eqreal(d, g.excfld))
        return "botlev: active node (ix,iy)=(" + std::to_string(ix + 1) + "," + std::to_string(iy + 1) +
               ") interpolates to EXCEPTION/non-finite";
      botlev[k - 1] = d;
    }
  return "";
}


int32_t stage21_cgrid_inexact_nodes(int32_t mxc, int32_t myc, const int32_t* kgrpnt, const float* xcgrid,
                                    const float* ycgrid, float xpc, float ypc, float alpc, float cospc, float sinpc,
                                    float dx, float dy) {
  if (!kgrpnt || !xcgrid || !ycgrid || mxc < 2 || myc < 2) return -1;
  int32_t bad = 0;
  const bool ok_grid = alpc == 0.0f && cospc == 1.0f && sinpc == 0.0f && dx > 0.0f && dy > 0.0f;
  for (int32_t iy = 0; iy < myc; ++iy)
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const size_t i = static_cast<size_t>(ix) + static_cast<size_t>(iy) * static_cast<size_t>(mxc);
      if (kgrpnt[i] <= 1) continue;
      if (!ok_grid) {
        ++bad;
        continue;
      }
      // SVALQI swanmain.ftn IXB/IYB (REAL*4, no contraction: -ffp-contract=off)
      const float dxp = xcgrid[i] - xpc, dyp = ycgrid[i] - ypc;
      const float ixb = (dxp * cospc + dyp * sinpc) / dx;
      const float iyb = (-(dxp * sinpc) + dyp * cospc) / dy;
      if (ixb != static_cast<float>(ix) || iyb != static_cast<float>(iy)) ++bad;
    }
  return bad;
}

bool stage21_err_is_non_finite(const std::string& err) {
  return err.find("non-finite") != std::string::npos || err.find("non_finite") != std::string::npos;
}

}  // namespace nest
}  // namespace swg
