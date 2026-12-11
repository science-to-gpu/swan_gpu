// Host-side precomputation tables & multi-depth cache for SWAN 41.51:
//   - FAC4WW / MDIA table builder (IQUAD = 4 & IQUAD = 8)
//   - XNL / WRT interaction table builder (IQUAD = 51, 52, 53; zero disk .BQF I/O, zero mutable globals)
//   - Exact-order CSR pair schedule builder for zero-atomic 2-stage parallel GPU execution
//
// Provenance:
//   SWAN 41.51 swancom4.ftn:230-498       FAC4WW (MDIA & SWSNL8 counters, weights, AF11)
//   SWAN 41.51 swanmain.ftn:1415-1423     MDIA defaults (MDIA=6, LAMBDA, CNL4_1/2 * (2*PI)^9)
//   SWAN 41.51 serv_xnl4v5.ftn90:3-716    y_gauleg, z_intp1, z_polyarea, z_root2
//   SWAN 41.51 mod_xnl4v5.ftn90:459-839   xnl_init
//   SWAN 41.51 mod_xnl4v5.ftn90:1444-1655 q_chkconfig
//   SWAN 41.51 mod_xnl4v5.ftn90:1888-2676 q_cmplocus, q_ctrgrid
//   SWAN 41.51 mod_xnl4v5.ftn90:3820-5532 q_locpos, q_makegrid, q_modify, q_nearest, q_polar2
//   SWAN 41.51 mod_xnl4v5.ftn90:5534-6093 q_setconfig, q_searchgrid
//   SWAN 41.51 mod_xnl4v5.ftn90:6473-7306 q_symmetry, q_weight, q_loc_w1w3
//   SWAN 41.51 mod_xnl4v5.ftn90:7743-8988 x_cosk, x_cple, x_flocus, x_jacobian, x_disper,
//                                         x_locus1, x_locus2, xc_hh, tanz, cosz, xc_webb
//
// Host-only header (uses std::vector for owning read-only host tables; never compiled for __CUDA_ARCH__).
// All FP32 arithmetic uses explicit non-contracted math::detail::{add_f,sub_f,mul_f,div_f,sqrt_f};
// explicit FP64 sites match SWAN's own DOUBLE PRECISION / REAL(KIND=8) declarations verbatim
// (xc_webb:8916-8921, x_flocus:8039, y_gauleg:12-15).
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

#include "math/bits.h"
#include "math/strict.h"
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_types.h"

namespace swg {
namespace phys {
namespace xnl {

// =========================================================================================================
// 1. Host FAC4WW & MDIA builder (SWAN 41.51 swancom4.ftn:230-498, swanmain.ftn:1415-1423)
// =========================================================================================================
struct Dia4Table {
  std::vector<Dia4Comp> comps;
  std::vector<real> af11_pool;
};

// Build one Dia4Comp + append its AF11(MSC4MI:MSC4MA) slice to af11_pool.
inline Dia4Comp fac4ww_build_one(const real* spcsig, int32_t msc, int32_t mdc, real ddir, real grav,
                                 real pwtail1, real lambda, real pquad2, real cnl4_1, real cnl4_2,
                                 real snlcs1, real snlcs2, real snlcs3, real pi,
                                 std::vector<real>& af11_pool) {
  using namespace math::detail;
  Dia4Comp q;
  // SWAN 41.51 swancom4.ftn:237-239
  const int32_t msc2 = msc / 2;
  const int32_t msc1 = msc2 - 1;
  const real xis = div_f(spcsig[msc2 - 1], spcsig[msc1 - 1]);

  // swancom4.ftn:243-253
  const real g2 = mul_f(grav, grav);
  q.snlc1 = div_f(real(1.0f), mul_f(g2, g2));
  const real omm = sub_f(real(1.0f), lambda);
  const real opp = add_f(real(1.0f), lambda);
  const real lamm2 = mul_f(omm, omm);
  const real lamp2 = mul_f(opp, opp);
  const real arg3 = div_f(sub_f(add_f(mul_f(lamm2, lamm2), real(4.0f)), mul_f(lamp2, lamp2)),
                          mul_f(real(4.0f), lamm2));
  const real delth3 = std::acos(arg3);
  const real aux1 = math::strict::sinf(delth3);
  const real delth4 = std::asin(div_f(mul_f(-aux1, lamm2), lamp2));

  q.dal1 = div_f(real(1.0f), mul_f(lamp2, lamp2));
  q.dal2 = div_f(real(1.0f), mul_f(lamm2, lamm2));
  q.dal3 = mul_f(mul_f(real(2.0f), q.dal1), q.dal2);

  // swancom4.ftn:257-278
  const real cidp = eval_detail::abs_f(div_f(delth4, ddir));
  q.idp = static_cast<int32_t>(cidp);
  q.idp1 = q.idp + 1;
  const real widp = sub_f(cidp, static_cast<real>(q.idp));
  const real widp1 = sub_f(real(1.0f), widp);

  const real cidm = eval_detail::abs_f(div_f(delth3, ddir));
  q.idm = static_cast<int32_t>(cidm);
  q.idm1 = q.idm + 1;
  const real widm = sub_f(cidm, static_cast<real>(q.idm));
  const real widm1 = sub_f(real(1.0f), widm);

  const real xisln = math::strict::logf(xis);
  q.isp = static_cast<int32_t>(div_f(math::strict::logf(opp), xisln));
  q.isp1 = q.isp + 1;
  const real xisp = math::strict::powi(xis, q.isp);
  const real xisp1 = math::strict::powi(xis, q.isp1);
  const real wisp = div_f(sub_f(opp, xisp), sub_f(xisp1, xisp));
  const real wisp1 = sub_f(real(1.0f), wisp);

  q.ism = static_cast<int32_t>(div_f(math::strict::logf(omm), xisln));
  q.ism1 = q.ism - 1;
  const real xism = math::strict::powi(xis, q.ism);
  const real xism1 = math::strict::powi(xis, q.ism1);
  const real wism = div_f(sub_f(xism, omm), sub_f(xism, xism1));
  const real wism1 = sub_f(real(1.0f), wism);

  // swancom4.ftn:282-294
  const int32_t mx = q.idm1 > q.idp1 ? q.idm1 : q.idp1;
  q.islow = 1 + q.ism1;
  q.ishgh = msc + q.isp1 - q.ism1;
  q.isclw = 1;
  q.ischg = msc - q.ism1;
  q.idlow = 1 - mdc - mx;
  q.idhgh = mdc + mdc + mx;
  q.msc4mi = q.islow;
  q.msc4ma = q.ishgh;
  q.mdc4mi = q.idlow;
  q.mdc4ma = q.idhgh;

  // swancom4.ftn:298-318
  q.awg[0] = mul_f(widp, wisp);
  q.awg[1] = mul_f(widp1, wisp);
  q.awg[2] = mul_f(widp, wisp1);
  q.awg[3] = mul_f(widp1, wisp1);
  q.awg[4] = mul_f(widm, wism);
  q.awg[5] = mul_f(widm1, wism);
  q.awg[6] = mul_f(widm, wism1);
  q.awg[7] = mul_f(widm1, wism1);
  for (int32_t i = 0; i < 8; ++i) q.swg[i] = mul_f(q.awg[i], q.awg[i]);

  // swancom4.ftn:323-384 piecewise-constant counters ISPP/IDPP/ISMM/IDMM
  if (q.awg[0] < q.awg[1]) {
    if (q.awg[1] < q.awg[2]) {
      if (q.awg[2] < q.awg[3]) { q.ispp = q.isp; q.idpp = q.idp; }
      else { q.ispp = q.isp; q.idpp = q.idp1; }
    } else if (q.awg[1] < q.awg[3]) { q.ispp = q.isp; q.idpp = q.idp; }
    else { q.ispp = q.isp1; q.idpp = q.idp; }
  } else if (q.awg[0] < q.awg[2]) {
    if (q.awg[2] < q.awg[3]) { q.ispp = q.isp; q.idpp = q.idp; }
    else { q.ispp = q.isp; q.idpp = q.idp1; }
  } else if (q.awg[0] < q.awg[3]) { q.ispp = q.isp; q.idpp = q.idp; }
  else { q.ispp = q.isp1; q.idpp = q.idp1; }

  if (q.awg[4] < q.awg[5]) {
    if (q.awg[5] < q.awg[6]) {
      if (q.awg[6] < q.awg[7]) { q.ismm = q.ism; q.idmm = q.idm; }
      else { q.ismm = q.ism; q.idmm = q.idm1; }
    } else if (q.awg[5] < q.awg[7]) { q.ismm = q.ism; q.idmm = q.idm; }
    else { q.ismm = q.ism1; q.idmm = q.idm; }
  } else if (q.awg[4] < q.awg[6]) {
    if (q.awg[6] < q.awg[7]) { q.ismm = q.ism; q.idmm = q.idm; }
    else { q.ismm = q.ism; q.idmm = q.idm1; }
  } else if (q.awg[4] < q.awg[7]) { q.ismm = q.ism; q.idmm = q.idm; }
  else { q.ismm = q.ism1; q.idmm = q.idm1; }

  q.fachfr = div_f(real(1.0f), math::strict::powf(xis, pwtail1));
  q.cnl4_1 = cnl4_1;
  q.cnl4_2 = cnl4_2;
  q.pquad2 = pquad2;
  q.snlcs1 = snlcs1;
  q.snlcs2 = snlcs2;
  q.snlcs3 = snlcs3;
  q.pi = pi;
  q.jacobi = mul_f(real(2.0f), pi);

  // swancom4.ftn:431-455 AF11(MSC4MI:MSC4MA)
  // Exact gfortran -O x**11 addition chain (oracle/build/serial/swancom4.o <fac4ww_> 0xb69..0xb8c):
  //   x2 = x * x; x3 = x2 * x; x6 = x3 * x3; x5 = x3 * x2; x11 = x5 * x6
  auto pow11_gf = [](real v) -> real {
    const real v2 = mul_f(v, v);
    const real v3 = mul_f(v2, v);
    const real v6 = mul_f(v3, v3);
    const real v5 = mul_f(v3, v2);
    return mul_f(v5, v6);
  };
  const int32_t len = q.msc4ma - q.msc4mi + 1;
  q.af11_offset = static_cast<int32_t>(af11_pool.size());
  q.af11_len = len;
  af11_pool.resize(af11_pool.size() + static_cast<size_t>(len), real(0.0f));
  real* const af = af11_pool.data() + q.af11_offset;
  const real pi2 = q.jacobi;
  for (int32_t is = 1; is <= msc; ++is) {
    af[is - q.msc4mi] = pow11_gf(div_f(spcsig[is - 1], pi2));
  }
  real freq = div_f(spcsig[msc - 1], pi2);
  for (int32_t is = msc + 1; is <= q.ishgh; ++is) {
    freq = mul_f(freq, xis);
    af[is - q.msc4mi] = pow11_gf(freq);
  }
  freq = div_f(spcsig[0], pi2);
  for (int32_t is = 0; is >= q.islow; --is) {
    freq = div_f(freq, xis);
    af[is - q.msc4mi] = pow11_gf(freq);
  }
  return q;
}

// Build SWAN 41.51 default 6-component MDIA table (swanmain.ftn:1417-1423).
inline Dia4Table mdia4_build_default(const real* spcsig, int32_t msc, int32_t mdc, real ddir, real grav,
                                     real pwtail1, real snlcs1, real snlcs2, real snlcs3, real pi) {
  using namespace math::detail;
  constexpr int32_t kMdia = 6;
  constexpr real kLam[kMdia] = {0.08f, 0.09f, 0.11f, 0.15f, 0.16f, 0.29f};
  constexpr real kCnl[kMdia] = {8.77f, -13.82f, 10.02f, -15.92f, 14.41f, 0.65f};
  const real pi2_9 = math::strict::powi(mul_f(real(2.0f), pi), 9);

  Dia4Table tab;
  tab.comps.reserve(kMdia);
  for (int32_t k = 0; k < kMdia; ++k) {
    const real c = mul_f(kCnl[k], pi2_9);
    tab.comps.push_back(fac4ww_build_one(spcsig, msc, mdc, ddir, grav, pwtail1, kLam[k], real(3.0e7f),
                                         c, c, snlcs1, snlcs2, snlcs3, pi, tab.af11_pool));
  }
  return tab;
}

// =========================================================================================================
// 2. Host XNL / WRT Configuration & Precomputation (mod_xnl4v5.ftn90 + serv_xnl4v5.ftn90)
// =========================================================================================================

// Populate XnlConfig defaults matching mod_xnl4v5.ftn90:q_setconfig + xnl_init + m_constants:init_constants.
inline XnlConfig xnl_make_config(int32_t iquad_123, int32_t iq_grid, real grav, real pftail,
                                 real depmin, real dird1, real dird_last, real pi) {
  using namespace math::detail;
  XnlConfig cfg;
  cfg.iquad = iquad_123;
  cfg.iq_grid = iq_grid;
  cfg.q_grav = grav;
  cfg.qf_tail = pftail;
  cfg.q_mindepth = depmin;
  cfg.q_maxdepth = real(2000.0f);
  cfg.q_dstep = real(0.1f);
  cfg.q_dird1 = dird1;
  cfg.q_dird2 = dird_last;
  cfg.pi = pi;
  cfg.pih = mul_f(real(0.5f), pi);
  cfg.dera = div_f(pi, real(180.0f));
  cfg.rade = div_f(real(180.0f), pi);
  cfg.sqrtg = sqrt_f(grav);

  // q_setconfig defaults (mod_xnl4v5.ftn90:5654-5718)
  cfg.nlocus0 = 30;
  cfg.iq_compact = 1;
  cfg.id_facmax = 2;
  cfg.iq_filt = 1;
  cfg.iq_gauleg = 0;
  cfg.iq_interp = 1;
  cfg.iq_locus = 2;
  cfg.iq_lump = 0;
  cfg.iq_mod = 1;
  cfg.iq_nsimp = 0;
  cfg.iq_qrule = 1;
  cfg.iq_search = 0;
  cfg.iq_sym = 1;
  cfg.iq_tail = 1;
  cfg.qf_krat = real(2.5f);
  cfg.qf_dmax = real(75.0f);
  cfg.qf_frac = real(0.1f);
  cfg.q_sector = real(120.0f);
  cfg.ff_tail = real(0.75f);

  if (iquad_123 == 1) {
    cfg.iq_geom = 0;
    cfg.iq_dscale = 0;
    cfg.iq_disp = 1;
    cfg.iq_cple = 1;
  } else if (iquad_123 == 2) {
    cfg.iq_geom = 0;
    cfg.iq_dscale = 1;
    cfg.iq_disp = 1;
    cfg.iq_cple = 1;
  } else if (iquad_123 == 3) {
    cfg.iq_geom = 0;
    cfg.iq_dscale = 0;
    cfg.iq_disp = 2;
    cfg.iq_cple = 2;
  }
  cfg.klocus = cfg.nlocus0;
  cfg.mlocus = static_cast<int32_t>(mul_f(real(1.3f), static_cast<real>(cfg.nlocus0)));
  return cfg;
}

// Owning host spectral grid arrays.
struct XnlSpectralHost {
  XnlSpectralView view;
  std::vector<real> q_f, q_df, q_sig, q_dsig, q_k, q_dk, q_kpow, q_cg, q_xk, q_sk, q_a, q_ad;

  bool build(const XnlConfig& cfg, int32_t nkq, int32_t naq, real sigma0, real sigma_last, real depth) {
    if (!xnl_config_admissible(cfg) || nkq <= 0 || naq <= 0) return false;
    q_f.resize(static_cast<size_t>(nkq));
    q_df.resize(static_cast<size_t>(nkq));
    q_sig.resize(static_cast<size_t>(nkq));
    q_dsig.resize(static_cast<size_t>(nkq));
    q_k.resize(static_cast<size_t>(nkq));
    q_dk.resize(static_cast<size_t>(nkq));
    q_kpow.resize(static_cast<size_t>(nkq));
    q_cg.resize(static_cast<size_t>(nkq));
    q_xk.resize(static_cast<size_t>(nkq + 1));
    q_sk.resize(static_cast<size_t>(nkq + 1));
    q_a.resize(static_cast<size_t>(naq));
    q_ad.resize(static_cast<size_t>(naq));
    xnl_q_init_arrays(cfg, nkq, naq, sigma0, sigma_last, depth,
                      q_f.data(), q_df.data(), q_sig.data(), q_dsig.data(), q_k.data(), q_dk.data(),
                      q_kpow.data(), q_cg.data(), q_xk.data(), q_sk.data(), q_a.data(), q_ad.data(), &view);
    return true;
  }
};

// Owning host interaction table for one depth grid.
struct XnlTableHost {
  int32_t mkq = 0, maq = 0, klocus = 0, bq_key = 99999;
  real s_depth = real(2000.0f);
  std::vector<int32_t> quad_nloc;
  std::vector<int32_t> quad_ik2, quad_ia2, quad_ik4, quad_ia4;
  std::vector<real> quad_w1k2, quad_w2k2, quad_w3k2, quad_w4k2;
  std::vector<real> quad_w1k4, quad_w2k4, quad_w3k4, quad_w4k4;
  std::vector<real> quad_zz, quad_t2, quad_t4;

  XnlTableView view() const {
    XnlTableView v;
    v.mkq = mkq;
    v.maq = maq;
    v.klocus = klocus;
    v.bq_key = bq_key;
    v.s_depth = s_depth;
    v.quad_nloc = quad_nloc.data();
    v.quad_ik2 = quad_ik2.data();
    v.quad_ia2 = quad_ia2.data();
    v.quad_ik4 = quad_ik4.data();
    v.quad_ia4 = quad_ia4.data();
    v.quad_w1k2 = quad_w1k2.data();
    v.quad_w2k2 = quad_w2k2.data();
    v.quad_w3k2 = quad_w3k2.data();
    v.quad_w4k2 = quad_w4k2.data();
    v.quad_w1k4 = quad_w1k4.data();
    v.quad_w2k4 = quad_w2k4.data();
    v.quad_w3k4 = quad_w3k4.data();
    v.quad_w4k4 = quad_w4k4.data();
    v.quad_zz = quad_zz.data();
    v.quad_t2 = quad_t2.data();
    v.quad_t4 = quad_t4.data();
    return v;
  }
};

// Owning host exact-order pair schedule.
struct XnlPairScheduleHost {
  int32_t n_pairs = 0, n_bins = 0, n_updates = 0;
  std::vector<int16_t> pair_ik1, pair_ia1, pair_ik3, pair_ia3;
  std::vector<int32_t> bin_offset;
  std::vector<uint32_t> bin_upd_code;

  XnlPairScheduleView view() const {
    XnlPairScheduleView v;
    v.n_pairs = n_pairs;
    v.n_bins = n_bins;
    v.n_updates = n_updates;
    v.pair_ik1 = pair_ik1.data();
    v.pair_ia1 = pair_ia1.data();
    v.pair_ik3 = pair_ik3.data();
    v.pair_ia3 = pair_ia3.data();
    v.bin_offset = bin_offset.data();
    v.bin_upd_code = bin_upd_code.data();
    return v;
  }
};

namespace tab_detail {

inline real sign_f(real a, real b) {
  const uint32_t ua = math::detail::f32_to_u32(a) & 0x7fffffffu;
  const uint32_t sb = math::detail::f32_to_u32(b) & 0x80000000u;
  return math::detail::u32_to_f32(ua | sb);
}

// SWAN 41.51 mod_xnl4v5.ftn90:8820-8834 tanz & cosz
inline real xnl_tanz(real x) {
  if (x > real(20.0f)) x = real(25.0f);
  return math::strict::tanhf(x);
}

inline real xnl_cosz(real x) {
  if (x > real(20.0f)) x = real(25.0f);
  return std::cosh(x);
}

// SWAN 41.51 mod_xnl4v5.ftn90:8196-8296 x_disper
template <bool kMutants = false>
inline real xnl_x_disper(const XnlConfig& cfg, real k, real d) {
  using namespace math::detail;
  const real kd = mul_f(k, d);
  int32_t id = cfg.iq_disp;
  if constexpr (kMutants) {
    if (cfg.mutant == kXnlMutWrtForceDeepDisp) id = 1;
  }
  if (kd > real(20.0f)) id = 1;
  if (id == 1) return sqrt_f(mul_f(cfg.q_grav, k));
  if (id == 2) return sqrt_f(mul_f(mul_f(cfg.q_grav, k), math::strict::tanhf(mul_f(k, d))));
  return real(-1.0f);
}

// SWAN 41.51 mod_xnl4v5.ftn90:8838-8987 xc_webb
// Preserves SWAN's exact DOUBLE PRECISION wsqp12/wsq12/wsqm13/wsq13/wsqm14/wsq14 promotions!
template <bool kMutants = false>
inline real xnl_xc_webb(real k1x, real k1y, real k2x, real k2y, real k3x, real k3y, real k4x, real k4y,
                        real grav, int32_t mutant = kXnlMutNone) {
  using namespace math::detail;
  const real pi = mul_f(real(4.0f), std::atan(real(1.0f)));
  const real pi4 = mul_f(real(0.25f), pi);
  const real eps = real(1.0e-30f);

  const real k1 = sqrt_f(add_f(mul_f(k1x, k1x), mul_f(k1y, k1y)));
  const real k2 = sqrt_f(add_f(mul_f(k2x, k2x), mul_f(k2y, k2y)));
  const real k3 = sqrt_f(add_f(mul_f(k3x, k3x), mul_f(k3y, k3y)));
  const real k4 = sqrt_f(add_f(mul_f(k4x, k4x), mul_f(k4y, k4y)));

  const real w1 = sqrt_f(k1);
  const real w2 = sqrt_f(k2);
  const real w3 = sqrt_f(k3);
  const real w4 = sqrt_f(k4);

  const real dot12 = add_f(mul_f(k1x, k2x), mul_f(k1y, k2y));
  const real dot13 = add_f(mul_f(k1x, k3x), mul_f(k1y, k3y));
  const real dot14 = add_f(mul_f(k1x, k4x), mul_f(k1y, k4y));
  const real dot23 = add_f(mul_f(k2x, k3x), mul_f(k2y, k3y));
  const real dot24 = add_f(mul_f(k2x, k4x), mul_f(k2y, k4y));
  const real dot34 = add_f(mul_f(k3x, k4x), mul_f(k3y, k4y));

  // Explicit SWAN DOUBLE PRECISION sites (mod_xnl4v5.ftn90:8916-8921)
  const real sx12 = add_f(k1x, k2x), sy12 = add_f(k1y, k2y);
  const double wsqp12 = static_cast<double>(sqrt_f(add_f(mul_f(sx12, sx12), mul_f(sy12, sy12))));
  const real sw12 = add_f(w1, w2);
  const double wsq12 = static_cast<double>(mul_f(sw12, sw12));

  const real dx13 = sub_f(k1x, k3x), dy13 = sub_f(k1y, k3y);
  const double wsqm13 = static_cast<double>(sqrt_f(add_f(mul_f(dx13, dx13), mul_f(dy13, dy13))));
  const real dw13 = sub_f(w1, w3);
  const double wsq13 = static_cast<double>(mul_f(dw13, dw13));

  const real dx14 = sub_f(k1x, k4x), dy14 = sub_f(k1y, k4y);
  const double wsqm14 = static_cast<double>(sqrt_f(add_f(mul_f(dx14, dx14), mul_f(dy14, dy14))));
  const real dw14 = sub_f(w1, w4);
  const double wsq14 = static_cast<double>(mul_f(dw14, dw14));

  const real z12 = d2f_rn(sub_d(wsqp12, wsq12));
  const real z13 = d2f_rn(sub_d(wsqm13, wsq13));
  const real z14 = d2f_rn(sub_d(wsqm14, wsq14));

  real z = d2f_rn(mul_d(mul_d(mul_d(2.0, wsq12), static_cast<double>(sub_f(mul_f(k1, k2), dot12))),
                        static_cast<double>(sub_f(mul_f(k3, k4), dot34))));
  const real p1 = div_f(z, add_f(z12, eps));

  z = d2f_rn(mul_d(mul_d(mul_d(2.0, wsq13), static_cast<double>(add_f(mul_f(k1, k3), dot13))),
                   static_cast<double>(add_f(mul_f(k2, k4), dot24))));
  const real p2 = div_f(z, add_f(z13, eps));

  z = d2f_rn(mul_d(mul_d(mul_d(2.0, wsq14), static_cast<double>(add_f(mul_f(k1, k4), dot14))),
                   static_cast<double>(add_f(mul_f(k2, k3), dot23))));
  const real p3 = div_f(z, add_f(z14, eps));

  const real p4 = mul_f(real(0.5f),
                        add_f(add_f(mul_f(dot12, dot34), mul_f(dot13, dot24)), mul_f(dot14, dot23)));
  const real p5 = d2f_rn(mul_d(mul_d(static_cast<double>(mul_f(real(0.25f), add_f(dot13, dot24))), wsq13), wsq13));
  const real p6 = d2f_rn(mul_d(mul_d(static_cast<double>(mul_f(real(-0.25f), add_f(dot12, dot34))), wsq12), wsq12));
  const real p7 = d2f_rn(mul_d(mul_d(static_cast<double>(mul_f(real(0.25f), add_f(dot14, dot23))), wsq14), wsq14));
  real c25 = real(2.5f);
  if constexpr (kMutants) {
    if (mutant == kXnlMutWrtBiasWebb) c25 = real(2.0f);
  }
  const real p8 = mul_f(mul_f(mul_f(mul_f(c25, k1), k2), k3), k4);
  const real p9 = d2f_rn(mul_d(mul_d(mul_d(wsq12, wsq13), wsq14),
                               static_cast<double>(add_f(add_f(add_f(k1, k2), k3), k4))));

  real dwebb = add_f(add_f(add_f(add_f(add_f(add_f(add_f(add_f(p1, p2), p3), p4), p5), p6), p7), p8), p9);
  const real num = mul_f(mul_f(mul_f(mul_f(grav, grav), pi4), dwebb), dwebb);
  const real den = add_f(mul_f(mul_f(mul_f(w1, w2), w3), w4), eps);
  return div_f(num, den);
}

// SWAN 41.51 mod_xnl4v5.ftn90:8511-8818 xc_hh (Herterich-Hasselmann finite-depth coupling)
template <bool kMutants = false>
inline real xnl_xc_hh(real w1x0, real w1y0, real w2x0, real w2y0, real w3x0, real w3y0, real h,
                      int32_t mutant = kXnlMutNone) {
  using namespace math::detail;
  constexpr real pi4 = real(0.785398163f);
  constexpr real eps = real(1.0e-20f);
  constexpr real g = real(9.81f);
  const real gsq = mul_f(g, g);

  real k1x0 = w1x0, k1y0 = w1y0;
  real k2x0 = w2x0, k2y0 = w2y0;
  real k3x0 = w3x0, k3y0 = w3y0;

  const real s_tab[3][3] = {
      {real(1.0f), real(1.0f), real(-1.0f)},
      {real(1.0f), real(-1.0f), real(1.0f)},
      {real(-1.0f), real(1.0f), real(1.0f)},
  };

  real scpl[3] = {real(0.0f), real(0.0f), real(0.0f)};
  real last_om1 = real(0.0f), last_om2 = real(0.0f), last_om3 = real(0.0f);

  for (int32_t pass = 0; pass < 3; ++pass) {
    if (pass > 0) {
      const real zx = k1x0, zy = k1y0;
      k1x0 = k2x0; k1y0 = k2y0;
      k2x0 = k3x0; k2y0 = k3y0;
      k3x0 = zx;   k3y0 = zy;
    }
    const real s1 = s_tab[pass][0], s2 = s_tab[pass][1], s3 = s_tab[pass][2];
    const real k1x = mul_f(s1, k1x0), k1y = mul_f(s1, k1y0);
    const real k2x = mul_f(s2, k2x0), k2y = mul_f(s2, k2y0);
    const real k3x = mul_f(s3, k3x0), k3y = mul_f(s3, k3y0);

    const real k1 = sqrt_f(add_f(mul_f(k1x, k1x), mul_f(k1y, k1y)));
    const real k2 = sqrt_f(add_f(mul_f(k2x, k2x), mul_f(k2y, k2y)));
    const real k3 = sqrt_f(add_f(mul_f(k3x, k3x), mul_f(k3y, k3y)));

    const real tnz1 = xnl_tanz(mul_f(k1, h));
    const real tnz2 = xnl_tanz(mul_f(k2, h));
    const real tnz3 = xnl_tanz(mul_f(k3, h));
    const real csz1 = xnl_cosz(mul_f(k1, h));
    const real csz2 = xnl_cosz(mul_f(k2, h));
    const real csz3 = xnl_cosz(mul_f(k3, h));

    const real om1 = sqrt_f(mul_f(mul_f(g, k1), tnz1));
    const real om2 = sqrt_f(mul_f(mul_f(g, k2), tnz2));
    const real om3 = sqrt_f(mul_f(mul_f(g, k3), tnz3));
    last_om1 = om1; last_om2 = om2; last_om3 = om3;

    const real som1 = mul_f(s1, om1);
    const real som2 = mul_f(s2, om2);
    const real som3 = mul_f(s3, om3);
    const real dot23 = add_f(mul_f(k2x, k3x), mul_f(k2y, k3y));

    const real k23x = add_f(k2x, k3x);
    const real k23y = add_f(k2y, k3y);
    const real k23 = sqrt_f(add_f(mul_f(k23x, k23x), mul_f(k23y, k23y)));
    const real tnz23 = xnl_tanz(mul_f(k23, h));
    const real csz23 = xnl_cosz(mul_f(k23, h));

    const real omsq23 = mul_f(mul_f(g, k23), tnz23);
    const real dot123 = add_f(mul_f(k1x, k23x), mul_f(k1y, k23y));

    const real s23 = add_f(som2, som3);
    const real s123 = add_f(add_f(som1, som2), som3);
    real c05 = real(0.5f);
    if constexpr (kMutants) {
      if (mutant == kXnlMutWrtBiasHh) c05 = real(0.45f);
    }

    // DI = -(som2+som3)*(k2*k3*tnz2*tnz3 - dot23) + 0.5*(som2*k3^2/csz3^2 + som3*k2^2/csz2^2)
    const real di_a = mul_f(-s23, sub_f(mul_f(mul_f(mul_f(k2, k3), tnz2), tnz3), dot23));
    const real di_b = mul_f(c05, add_f(div_f(mul_f(som2, mul_f(k3, k3)), mul_f(csz3, csz3)),
                                       div_f(mul_f(som3, mul_f(k2, k2)), mul_f(csz2, csz2))));
    const real di = add_f(di_a, di_b);

    // E = 0.5/g * (dot23 - som2*som3/gsq * (om2^2 + om3^2 + som2*som3))
    const real om1_2 = mul_f(om1, om1);
    const real om2_2 = mul_f(om2, om2);
    const real om3_2 = mul_f(om3, om3);
    const real e = mul_f(div_f(real(0.5f), g),
                         sub_f(dot23, mul_f(div_f(mul_f(som2, som3), gsq),
                                            add_f(add_f(om2_2, om3_2), mul_f(som2, som3)))));

    // p1 = 2.*(som1+som2+som3)*(om1**2.*omsq23/gsq - dot123)
    const real p1 = mul_f(mul_f(real(2.0f), s123), sub_f(div_f(mul_f(om1_2, omsq23), gsq), dot123));
    const real p2 = div_f(mul_f(-som1, mul_f(k23, k23)), mul_f(csz23, csz23));
    const real p3 = div_f(mul_f(-s23, mul_f(k1, k1)), mul_f(csz1, csz1));

    // Pass 1 includes + eps in denominator; Pass 2 & Pass 3 do not (mod_xnl4v5:8623, 8705, 8787)
    real den1 = sub_f(omsq23, mul_f(s23, s23));
    if (pass == 0) den1 = add_f(den1, eps);
    const real t1 = mul_f(div_f(di, den1), add_f(add_f(p1, p2), p3));
    const real t2 = mul_f(div_f(mul_f(-di, som1), gsq), add_f(om1_2, omsq23));

    const real csz1_p4 = (pass == 2) ? xnl_cosz(mul_f(k1, h)) : csz1;
    const real p4 = div_f(mul_f(g, mul_f(k1, k1)), mul_f(csz1_p4, csz1_p4));
    const real som1_3 = mul_f(mul_f(som1, som1), som1);
    const real t3 = mul_f(e, sub_f(sub_f(div_f(mul_f(som1_3, s23), g), mul_f(g, dot123)), p4));

    const real t4 = mul_f(mul_f(div_f(mul_f(real(0.5f), som1), gsq), dot23),
                          add_f(mul_f(s123, add_f(om2_2, om3_2)), mul_f(mul_f(som2, som3), s23)));

    // T5 = -0.5*som1*om2^2*k3^2/gsq*(som1+som2+2.*som3) - 0.5*som1*om3^2*k2^2/gsq*(som1+2.*som2+som3)
    const real t5a = mul_f(div_f(mul_f(mul_f(mul_f(real(-0.5f), som1), om2_2), mul_f(k3, k3)), gsq),
                           add_f(add_f(som1, som2), mul_f(real(2.0f), som3)));
    const real t5b = mul_f(div_f(mul_f(mul_f(mul_f(real(0.5f), som1), om3_2), mul_f(k2, k2)), gsq),
                           add_f(add_f(som1, mul_f(real(2.0f), som2)), som3));
    const real t5 = sub_f(t5a, t5b);

    scpl[pass] = add_f(add_f(add_f(add_f(t1, t2), t3), t4), t5);
  }

  const real stot = add_f(add_f(scpl[0], scpl[1]), scpl[2]);
  const real om4 = sub_f(add_f(last_om2, last_om3), last_om1);
  const real dsq = div_f(mul_f(mul_f(mul_f(stot, stot), pi4), gsq),
                         add_f(mul_f(mul_f(mul_f(last_om1, last_om2), last_om3), om4), eps));
  return mul_f(dsq, gsq);
}

// SWAN 41.51 mod_xnl4v5.ftn90:7843-7956 x_cple
template <bool kMutants = false>
inline real xnl_x_cple(real k1x, real k1y, real k2x, real k2y, real k3x, real k3y, real k4x, real k4y,
                       int32_t iq_cple, real depth, real grav, int32_t mutant = kXnlMutNone) {
  if (iq_cple == 1) return xnl_xc_webb<kMutants>(k1x, k1y, k2x, k2y, k3x, k3y, k4x, k4y, grav, mutant);
  if (iq_cple == 2) return xnl_xc_hh<kMutants>(k4x, k4y, k3x, k3y, k2x, k2y, depth, mutant);
  return real(0.0f);
}

// SWAN 41.51 mod_xnl4v5.ftn90:8068-8194 x_jacobian
inline real xnl_x_jacobian(const XnlConfig& cfg, real q_depth, real x2, real y2, real x4, real y4) {
  using namespace math::detail;
  const real k2m = sqrt_f(add_f(mul_f(x2, x2), mul_f(y2, y2)));
  const real k4m = sqrt_f(add_f(mul_f(x4, x4), mul_f(y4, y4)));
  const real ang2 = std::atan2(x2, y2);  // verbatim (x2, y2) order from mod_xnl4v5.ftn90:8162!
  const real ang4 = std::atan2(x4, y4);
  const real k2md = mul_f(k2m, q_depth);
  const real k4md = mul_f(k4m, q_depth);
  const real sig2 = sqrt_f(mul_f(mul_f(cfg.q_grav, k2m), math::strict::tanhf(k2md)));
  const real sig4 = sqrt_f(mul_f(mul_f(cfg.q_grav, k4m), math::strict::tanhf(k4md)));

  real cg2, cg4;
  if (k2md > real(20.0f)) {
    cg2 = div_f(mul_f(real(0.5f), cfg.q_grav), sig2);
  } else {
    cg2 = mul_f(div_f(sig2, k2m), add_f(real(0.5f), div_f(k2md, eval_detail::sinh_strict(mul_f(real(2.0f), k2md)))));
  }
  if (k4md > real(20.0f)) {
    cg4 = div_f(mul_f(real(0.5f), cfg.q_grav), sig4);
  } else {
    cg4 = mul_f(div_f(sig4, k4m), add_f(real(0.5f), div_f(k4md, eval_detail::sinh_strict(mul_f(real(2.0f), k4md)))));
  }

  const real cg2x = mul_f(cg2, std::cos(ang2));
  const real cg2y = mul_f(cg2, math::strict::sinf(ang2));
  const real cg4x = mul_f(cg4, std::cos(ang4));
  const real cg4y = mul_f(cg4, math::strict::sinf(ang4));
  const real dx = sub_f(cg2x, cg4x);
  const real dy = sub_f(cg2y, cg4y);
  return sqrt_f(add_f(mul_f(dx, dx), mul_f(dy, dy)));
}

// SWAN 41.51 serv_xnl4v5.ftn90:3-42 y_gauleg (explicit SWAN DOUBLE PRECISION site)
inline void xnl_y_gauleg(real x1, real x2, real* x, real* w, int32_t n) {
  constexpr double eps = 3.0e-14;
  const int32_t m = (n + 1) / 2;
  const double xm = 0.5 * (static_cast<double>(x2) + static_cast<double>(x1));
  const double xl = 0.5 * (static_cast<double>(x2) - static_cast<double>(x1));
  for (int32_t i = 1; i <= m; ++i) {
    double z = std::cos(3.141592654 * (static_cast<double>(i) - 0.25) / (static_cast<double>(n) + 0.5));
    double pp = 0.0;
    for (;;) {
      double p1 = 1.0, p2 = 0.0;
      for (int32_t j = 1; j <= n; ++j) {
        const double p3 = p2;
        p2 = p1;
        p1 = ((2.0 * static_cast<double>(j) - 1.0) * z * p2 - (static_cast<double>(j) - 1.0) * p3) /
             static_cast<double>(j);
      }
      pp = static_cast<double>(n) * (z * p1 - p2) / (z * z - 1.0);
      const double z1 = z;
      z = z1 - p1 / pp;
      if (std::fabs(z - z1) <= eps) break;
    }
    x[i - 1] = math::detail::d2f_rn(xm - xl * z);
    x[n - i] = math::detail::d2f_rn(xm + xl * z);
    w[i - 1] = math::detail::d2f_rn(2.0 * xl / ((1.0 - z * z) * pp * pp));
    w[n - i] = w[i - 1];
  }
}

// SWAN 41.51 serv_xnl4v5.ftn90:119-323 z_intp1
inline int32_t xnl_z_intp1(const real* x1, const real* y1, const real* x2, real* y2, int32_t n1, int32_t n2) {
  using namespace math::detail;
  constexpr real eps = real(1.0e-20f);
  if (n1 == 1) {
    for (int32_t i = 0; i < n2; ++i) y2[i] = y1[0];
    return 0;
  }
  real xmin1 = x1[0], xmax1 = x1[0];
  for (int32_t i = 1; i < n1; ++i) {
    if (x1[i] < xmin1) xmin1 = x1[i];
    if (x1[i] > xmax1) xmax1 = x1[i];
  }
  real xmin2 = x2[0], xmax2 = x2[0];
  for (int32_t i = 1; i < n2; ++i) {
    if (x2[i] < xmin2) xmin2 = x2[i];
    if (x2[i] > xmax2) xmax2 = x2[i];
  }
  if (eval_detail::abs_f(sub_f(xmin1, xmax1)) < eps || eval_detail::abs_f(sub_f(x1[0], x1[n1 - 1])) < eps) return 2;
  if ((eval_detail::abs_f(sub_f(xmin2, xmax2)) < eps || eval_detail::abs_f(sub_f(x2[0], x2[n2 - 1])) < eps) && n2 > 1) return 3;

  if (x1[0] < x1[n1 - 1]) {
    for (int32_t i = 0; i < n1 - 1; ++i) if (x1[i] > x1[i + 1]) return 1;
    for (int32_t i = 0; i < n2 - 1; ++i) if (x2[i] > x2[i + 1]) return 10;
  } else {
    for (int32_t i = 0; i < n1 - 1; ++i) if (x1[i] < x1[i + 1]) return 2;
    for (int32_t i = 0; i < n2 - 1; ++i) if (x2[i] < x2[i + 1]) return 20;
  }

  int32_t i1 = 0;  // 0-based
  real s1 = x1[0];
  for (int32_t i2 = 0; i2 < n2; ++i2) {
    const real s2 = x2[i2];
    while (s1 <= s2 && i1 < n1 - 1) {
      ++i1;
      s1 = x1[i1];
    }
    if (i1 == 0) {
      y2[i2] = y1[0];
    } else {
      const real ds = sub_f(s2, x1[i1 - 1]);
      const real fac = div_f(ds, sub_f(x1[i1], x1[i1 - 1]));
      y2[i2] = add_f(y1[i1 - 1], mul_f(fac, sub_f(y1[i1], y1[i1 - 1])));
    }
    if (i2 == n2 - 1 && s2 > s1) y2[n2 - 1] = y1[n1 - 1];
  }
  return 0;
}

// SWAN 41.51 serv_xnl4v5.ftn90:326-432 z_polyarea
inline real xnl_z_polyarea(const real* xpol, const real* ypol, int32_t npol) {
  using namespace math::detail;
  if (npol <= 1) return real(0.0f);
  real xmin = xpol[0], xmax = xpol[0], ymin = ypol[0], ymax = ypol[0];
  for (int32_t i = 1; i < npol; ++i) {
    if (xpol[i] < xmin) xmin = xpol[i];
    if (xpol[i] > xmax) xmax = xpol[i];
    if (ypol[i] < ymin) ymin = ypol[i];
    if (ypol[i] > ymax) ymax = ypol[i];
  }
  const real xmean = mul_f(real(0.5f), add_f(xmin, xmax));
  const real ymean = mul_f(real(0.5f), add_f(ymin, ymax));
  real area = real(0.0f);
  for (int32_t i = 0; i < npol; ++i) {
    const int32_t j = (i + 1 == npol) ? 0 : (i + 1);
    const real xa = xpol[i], ya = ypol[i], xb = xpol[j], yb = ypol[j];
    const real darea = mul_f(real(0.5f),
                             sub_f(mul_f(sub_f(xa, xmean), sub_f(yb, ymean)),
                                   mul_f(sub_f(xb, xmean), sub_f(ya, ymean))));
    area = add_f(area, darea);
  }
  return area;
}

// SWAN 41.51 serv_xnl4v5.ftn90:503-716 z_root2 (Ridders' method)
template <class Fn>
inline real xnl_z_root2(Fn func, real x1, real x2, real xacc, int32_t* ierr_out) {
  using namespace math::detail;
  constexpr int32_t maxit = 20;
  constexpr real unused = real(-1.11e30f);
  int32_t ierr = 0;
  real xx1 = x1, xx2 = x2;
  if (xx1 > xx2) {
    const real tmp = xx1;
    xx1 = xx2;
    xx2 = tmp;
  }
  real fl = func(xx1);
  real fh = func(xx2);
  real zriddr = unused;

  if ((fl > real(0.0f) && fh < real(0.0f)) || (fl < real(0.0f) && fh > real(0.0f))) {
    real xl = xx1, xh = xx2;
    for (int32_t iter = 1; iter <= maxit; ++iter) {
      const real xm = mul_f(real(0.5f), add_f(xl, xh));
      const real fm = func(xm);
      const real s = sqrt_f(sub_f(mul_f(fm, fm), mul_f(fl, fh)));
      if (s == real(0.0f)) {
        *ierr_out = ierr;
        return zriddr;
      }
      const real xnew = add_f(xm, mul_f(sub_f(xm, xl), div_f(mul_f(sign_f(real(1.0f), sub_f(fl, fh)), fm), s)));
      if (eval_detail::abs_f(sub_f(xnew, zriddr)) <= xacc) {
        *ierr_out = ierr;
        return zriddr;
      }
      zriddr = xnew;
      const real fnew = func(zriddr);
      if (fnew == real(0.0f)) {
        *ierr_out = ierr;
        return zriddr;
      }
      if (sign_f(fm, fnew) != fm) {
        xl = xm; fl = fm; xh = zriddr; fh = fnew;
      } else if (sign_f(fl, fnew) != fl) {
        xh = zriddr; fh = fnew;
      } else if (sign_f(fh, fnew) != fh) {
        xl = zriddr; fl = fnew;
      } else {
        *ierr_out = 1;
        return zriddr;
      }
      if (eval_detail::abs_f(sub_f(xh, xl)) <= xacc) {
        *ierr_out = ierr;
        return zriddr;
      }
    }
    *ierr_out = 2;
    return zriddr;
  } else if (fl == real(0.0f)) {
    *ierr_out = 0;
    return xx1;
  } else if (fh == real(0.0f)) {
    *ierr_out = 0;
    return xx2;
  } else {
    *ierr_out = 3;
    return real(0.0f);
  }
}

// SWAN 41.51 mod_xnl4v5.ftn90:7160-7306 q_loc_w1w3 (verbatim including line 7267 radians/180 quirk!)
inline void xnl_q_loc_w1w3(real k1x, real k1y, real k3x, real k3y, int32_t npts,
                           real* k2x, real* k2y, real* k4x, real* k4y, real* s) {
  using namespace math::detail;
  const real dir1 = std::atan2(k1y, k1x);
  const real dir3 = std::atan2(k3y, k3x);
  // Verbatim mod_xnl4v5.ftn90:7267: 0.5*(180 - abs(180 - abs(dir3 - dir1)))
  real dirs = mul_f(real(0.5f), sub_f(real(180.0f), eval_detail::abs_f(sub_f(real(180.0f), eval_detail::abs_f(sub_f(dir3, dir1))))));
  const real k1m = sqrt_f(add_f(mul_f(k1x, k1x), mul_f(k1y, k1y)));
  const real xk0 = mul_f(k1m, std::cos(dirs));
  const real yk0 = mul_f(k1m, math::strict::sinf(dirs));
  const real dk0 = div_f(real(3.01f), sub_f(static_cast<real>(npts), real(1.0f)));
  dirs = add_f(dirs, dir1);
  const real cd = std::cos(dirs);
  const real sd = math::strict::sinf(dirs);
  const int32_t half_n = npts / 2;
  for (int32_t ipt = 1; ipt <= npts; ++ipt) {
    const real w2 = mul_f(mul_f(real(2.0f), static_cast<real>(ipt - half_n)), dk0);
    const real xx2 = mul_f(w2, xk0);
    const real yy2 = yk0;
    k2x[ipt - 1] = sub_f(mul_f(xx2, cd), mul_f(yy2, sd));
    k2y[ipt - 1] = add_f(mul_f(yy2, cd), mul_f(xx2, sd));
    const real xx4 = xx2;
    const real yy4 = -yy2;
    k4x[ipt - 1] = sub_f(mul_f(xx4, cd), mul_f(yy4, sd));
    k4y[ipt - 1] = add_f(mul_f(yy4, cd), mul_f(xx4, sd));
    s[ipt - 1] = mul_f(mul_f(static_cast<real>(ipt - 1), dk0), xk0);
  }
}

// SWAN 41.51 mod_xnl4v5.ftn90:5104-5257 q_nearest
inline void xnl_q_nearest(int32_t nkq, int32_t& ik, int32_t& ia, real& w1, real& w2, real& w3, real& w4) {
  real w_max = real(0.0f);
  int32_t ik_max = ik, ia_max = ia, iw_max = 1;
  if (w1 >= w_max) { iw_max = 1; w_max = w1; ik_max = ik;     ia_max = ia; }
  if (w2 >= w_max) { iw_max = 2; w_max = w2; ik_max = ik + 1; ia_max = ia; }
  if (w3 >= w_max) { iw_max = 3; w_max = w3; ik_max = ik;     ia_max = ia + 1; }
  if (w4 >= w_max) { iw_max = 4; w_max = w4; ik_max = ik + 1; ia_max = ia + 1; }
  w1 = w2 = w3 = w4 = real(0.0f);
  ik = ik_max;
  ia = ia_max;
  if (ik > nkq) ik = nkq;
  if (ik < 1) ik = 1;
  if (iw_max == 1) w1 = real(1.0f);
  if (iw_max == 2) w2 = real(1.0f);
  if (iw_max == 3) w3 = real(1.0f);
  if (iw_max == 4) w4 = real(1.0f);
}

// SWAN 41.51 mod_xnl4v5.ftn90:6473-6570 q_symmetry
inline void xnl_q_symmetry(int32_t iq_sym, real k1x, real k1y, real k3x, real k3y,
                           const real* k4x, const real* k4y, real* symfac, int32_t nloc) {
  using namespace math::detail;
  for (int32_t i = 0; i < nloc; ++i) symfac[i] = real(1.0f);
  if (iq_sym == 1) {
    const real dx13 = sub_f(k1x, k3x), dy13 = sub_f(k1y, k3y);
    const real dk13 = add_f(mul_f(dx13, dx13), mul_f(dy13, dy13));
    for (int32_t i = 0; i < nloc; ++i) {
      const real dx14 = sub_f(k1x, k4x[i]), dy14 = sub_f(k1y, k4y[i]);
      const real dk14 = add_f(mul_f(dx14, dx14), mul_f(dy14, dy14));
      if (dk13 >= dk14) symfac[i] = real(0.0f);
    }
  }
}

struct RealBuf {
  std::vector<real> v;
  void resize(size_t n) { v.resize(n); }
  real* data() { return v.data(); }
  const real* data() const { return v.data(); }
  real& operator[](int32_t i) { return v[static_cast<size_t>(i)]; }
  const real& operator[](int32_t i) const { return v[static_cast<size_t>(i)]; }
};

// Per-locus workspace replacing module m_xnldata temporary arrays (re-entrant, thread-safe!).
struct LocusWork {
  real px = 0.0f, py = 0.0f, pmag = 0.0f, pang = 0.0f, q = 0.0f;
  real kmid = 0.0f, kmidx = 0.0f, kmidy = 0.0f;
  int32_t nlocus1 = 0, nlocus = 0;
  RealBuf x2_loc, y2_loc, x4_loc, y4_loc, s_loc, ds_loc, jac_loc, cple_loc, sym_loc;
  RealBuf a_pol, c_pol, k_pol;
  RealBuf x2_mod, y2_mod, x4_mod, y4_mod, s_mod, ds_mod, jac_mod, cple_mod, sym_mod;
  RealBuf k2m_mod, k2a_mod, k4m_mod, k4a_mod;
  RealBuf wk_k2, wa_k2, wt_k2, wk_k4, wa_k4, wt_k4;

  explicit LocusWork(int32_t mlocus) {
    const size_t n = static_cast<size_t>(mlocus + 4);
    x2_loc.resize(n); y2_loc.resize(n); x4_loc.resize(n); y4_loc.resize(n);
    s_loc.resize(n); ds_loc.resize(n); jac_loc.resize(n); cple_loc.resize(n); sym_loc.resize(n);
    a_pol.resize(n); c_pol.resize(n); k_pol.resize(n);
    x2_mod.resize(n); y2_mod.resize(n); x4_mod.resize(n); y4_mod.resize(n);
    s_mod.resize(n); ds_mod.resize(n); jac_mod.resize(n); cple_mod.resize(n); sym_mod.resize(n);
    k2m_mod.resize(n); k2a_mod.resize(n); k4m_mod.resize(n); k4a_mod.resize(n);
    wk_k2.resize(n); wa_k2.resize(n); wt_k2.resize(n);
    wk_k4.resize(n); wa_k4.resize(n); wt_k4.resize(n);
  }
};

// SWAN 41.51 mod_xnl4v5.ftn90:7958-8066 x_flocus (explicit SWAN REAL(KIND=8) w2, w4 site!)
template <bool kMutants = false>
inline real xnl_x_flocus(const XnlConfig& cfg, const LocusWork& lw, real q_depth, real kxx, real kyy) {
  using namespace math::detail;
  int32_t id = cfg.iq_disp;
  if constexpr (kMutants) {
    if (cfg.mutant == kXnlMutWrtForceDeepDisp) id = 1;
  }
  if (id == 1) {
    const real s2 = add_f(mul_f(kxx, kxx), mul_f(kyy, kyy));
    const double w2 = static_cast<double>(mul_f(cfg.sqrtg, math::strict::powf(s2, real(0.25f))));
    const real ax = add_f(kxx, lw.px), ay = add_f(kyy, lw.py);
    const real s4 = add_f(mul_f(ax, ax), mul_f(ay, ay));
    const double w4 = static_cast<double>(mul_f(cfg.sqrtg, math::strict::powf(s4, real(0.25f))));
    return d2f_rn(sub_d(add_d(static_cast<double>(lw.q), w2), w4));
  }
  if (id == 2) {
    const real k2m = sqrt_f(add_f(mul_f(kxx, kxx), mul_f(kyy, kyy)));
    const real ax = add_f(kxx, lw.px), ay = add_f(kyy, lw.py);
    const real k4m = sqrt_f(add_f(mul_f(ax, ax), mul_f(ay, ay)));
    const double w2 = static_cast<double>(xnl_x_disper<kMutants>(cfg, k2m, q_depth));
    const double w4 = static_cast<double>(xnl_x_disper<kMutants>(cfg, k4m, q_depth));
    return d2f_rn(sub_d(add_d(static_cast<double>(lw.q), w2), w4));
  }
  return real(-1.0f);
}

// SWAN 41.51 mod_xnl4v5.ftn90:8298-8399 x_locus1
template <bool kMutants = false>
inline real xnl_x_locus1(const XnlConfig& cfg, const LocusWork& lw, real q_depth, real k2) {
  using namespace math::detail;
  int32_t id = cfg.iq_disp;
  if constexpr (kMutants) {
    if (cfg.mutant == kXnlMutWrtForceDeepDisp) id = 1;
  }
  if (id == 1) {
    const real w2 = mul_f(cfg.sqrtg, sqrt_f(k2));
    const real w4 = mul_f(cfg.sqrtg, sqrt_f(eval_detail::abs_f(add_f(-lw.pmag, k2))));
    return sub_f(add_f(lw.q, w2), w4);
  }
  if (id == 2) {
    const real k4 = eval_detail::abs_f(add_f(-lw.pmag, k2));
    const real w2 = xnl_x_disper<kMutants>(cfg, k2, q_depth);
    const real w4 = xnl_x_disper<kMutants>(cfg, k4, q_depth);
    return sub_f(add_f(lw.q, w2), w4);
  }
  return real(-1.0f);
}

// SWAN 41.51 mod_xnl4v5.ftn90:8401-8509 x_locus2
template <bool kMutants = false>
inline real xnl_x_locus2(const XnlConfig& cfg, const LocusWork& lw, real q_depth, real lam) {
  using namespace math::detail;
  const real kk2x = sub_f(lw.kmidx, mul_f(lam, lw.py));
  const real kk2y = add_f(lw.kmidy, mul_f(lam, lw.px));
  const real kk2m = sqrt_f(add_f(mul_f(kk2x, kk2x), mul_f(kk2y, kk2y)));
  const real kk4x = add_f(kk2x, lw.px);
  const real kk4y = add_f(kk2y, lw.py);
  const real kk4m = sqrt_f(add_f(mul_f(kk4x, kk4x), mul_f(kk4y, kk4y)));
  int32_t id = cfg.iq_disp;
  if constexpr (kMutants) {
    if (cfg.mutant == kXnlMutWrtForceDeepDisp) id = 1;
  }
  if (id == 1) {
    const real w2 = mul_f(cfg.sqrtg, sqrt_f(kk2m));
    const real w4 = mul_f(cfg.sqrtg, sqrt_f(kk4m));
    return sub_f(add_f(lw.q, w2), w4);
  }
  if (id == 2) {
    const real w2 = xnl_x_disper<kMutants>(cfg, kk2m, q_depth);
    const real w4 = xnl_x_disper<kMutants>(cfg, kk4m, q_depth);
    return sub_f(add_f(lw.q, w2), w4);
  }
  return real(-1.0f);
}

// SWAN 41.51 mod_xnl4v5.ftn90:7743-7841 x_cosk
template <bool kMutants = false>
inline real xnl_x_cosk(const XnlConfig& cfg, const LocusWork& lw, real q_depth, real k) {
  using namespace math::detail;
  int32_t id = cfg.iq_disp;
  if constexpr (kMutants) {
    if (cfg.mutant == kXnlMutWrtForceDeepDisp) id = 1;
  }
  real res = real(0.0f);
  if (id == 1) {
    const real qq = div_f(lw.q, sqrt_f(cfg.q_grav));
    const real s = add_f(qq, sqrt_f(k));
    const real s2 = mul_f(s, s);
    const real s4 = mul_f(s2, s2);
    res = div_f(sub_f(sub_f(s4, mul_f(k, k)), mul_f(lw.pmag, lw.pmag)),
                mul_f(mul_f(real(2.0f), k), lw.pmag));
  } else {
    const real wk = add_f(lw.q, xnl_x_disper<kMutants>(cfg, k, q_depth));
    const real kz = xnl_z_wnumb(wk, q_depth, cfg.q_grav);
    res = div_f(sub_f(sub_f(mul_f(kz, kz), mul_f(k, k)), mul_f(lw.pmag, lw.pmag)),
                mul_f(mul_f(real(2.0f), k), lw.pmag));
  }
  if (res < real(-1.0f)) res = real(-1.0f);
  if (res > real(1.0f)) res = real(1.0f);
  return res;
}

// SWAN 41.51 mod_xnl4v5.ftn90:3820-4214 q_locpos
template <bool kMutants = false>
inline bool xnl_q_locpos(const XnlConfig& cfg, LocusWork& lw, real q_depth,
                         real& ka, real& kb, real& km, real& kw, real& loclen) {
  using namespace math::detail;
  const real eps = u32_to_f32(0x34000000u);  // Fortran EPSILON(1.) = 2^-23
  constexpr int32_t maxiter = 20;

  const real kpx = -lw.px, kpy = -lw.py;
  const real kp = sqrt_f(add_f(mul_f(kpx, kpx), mul_f(kpy, kpy)));
  const real zp = xnl_x_locus1<kMutants>(cfg, lw, q_depth, kp);

  int32_t id = cfg.iq_disp;
  if constexpr (kMutants) {
    if (cfg.mutant == kXnlMutWrtForceDeepDisp) id = 1;
  }
  if (id == 1) {
    const real qs = div_f(lw.q, cfg.sqrtg);
    const real qsq = mul_f(qs, qs);
    if (qs < real(0.0f)) {
      const real t = mul_f(real(0.5f), add_f(-qs, sqrt_f(sub_f(mul_f(real(2.0f), lw.pmag), qsq))));
      ka = mul_f(t, t);
      const real tb = div_f(add_f(lw.pmag, qsq), mul_f(real(2.0f), qs));
      kb = mul_f(tb, tb);
    } else {
      const real t = mul_f(real(0.5f), add_f(-qs, sqrt_f(sub_f(mul_f(real(2.0f), lw.pmag), qsq))));
      ka = -mul_f(t, t);
      const real tb = div_f(sub_f(lw.pmag, qsq), mul_f(real(2.0f), qs));
      kb = mul_f(tb, tb);
    }
  } else {
    auto f1 = [&](real k2) -> real { return xnl_x_locus1<kMutants>(cfg, lw, q_depth, k2); };
    int32_t ierr = 0;
    if (lw.q < real(0.0f)) {
      real kk1 = real(0.0f), kk2 = kp;
      real kacc = mul_f(mul_f(real(10.0f), eval_detail::max_f(kk1, kk2)), eps);
      ka = xnl_z_root2(f1, kk1, kk2, kacc, &ierr);

      kk1 = kp; kk2 = kp;
      real zz1 = zp, zz2 = zp;
      int32_t iter = 0;
      while (!(mul_f(zz1, zz2) < real(0.0f)) && iter < maxiter) {
        ++iter;
        kk2 = mul_f(kk2, real(2.0f));
        zz2 = f1(kk2);
      }
      if (iter >= maxiter) return false;
      kacc = mul_f(mul_f(real(10.0f), eval_detail::max_f(kk1, kk2)), eps);
      kb = xnl_z_root2(f1, kk1, kk2, kacc, &ierr);
    } else {
      real kk1 = real(0.0f), kk2 = -kp;
      real zz1 = f1(kk1), zz2 = f1(kk2);
      int32_t iter = 0;
      while (!(mul_f(zz1, zz2) < real(0.0f)) && iter < maxiter) {
        ++iter;
        kk2 = mul_f(kk2, real(2.0f));
        zz2 = f1(kk2);
      }
      if (iter >= maxiter) return false;
      real kacc = mul_f(mul_f(real(10.0f), eval_detail::max_f(eval_detail::abs_f(kk1), eval_detail::abs_f(kk2))), eps);
      ka = xnl_z_root2(f1, kk1, kk2, kacc, &ierr);

      kk1 = real(0.0f); kk2 = kp;
      zz1 = f1(kk1); zz2 = f1(kk2);
      iter = 0;
      while (!(mul_f(zz1, zz2) < real(0.0f)) && iter < maxiter) {
        ++iter;
        kk2 = mul_f(kk2, real(2.0f));
        zz2 = f1(kk2);
      }
      if (iter >= maxiter) return false;
      kacc = mul_f(mul_f(real(10.0f), eval_detail::max_f(kk1, kk2)), eps);
      kb = xnl_z_root2(f1, kk1, kk2, kacc, &ierr);
    }
  }

  lw.kmid = mul_f(real(0.5f), add_f(ka, kb));
  km = lw.kmid;
  if (lw.q < real(0.0f)) {
    const real ang = add_f(lw.pang, mul_f(real(2.0f), cfg.pih));
    lw.kmidx = mul_f(lw.kmid, std::cos(ang));
    lw.kmidy = mul_f(lw.kmid, math::strict::sinf(ang));
  } else {
    lw.kmidx = mul_f(lw.kmid, std::cos(lw.pang));
    lw.kmidy = mul_f(lw.kmid, math::strict::sinf(lw.pang));
  }

  // mod_xnl4v5.ftn90:4135-4177 width at midpoint
  const real beta1 = real(0.0f);
  const real kk1x = lw.kmidx, kk1y = lw.kmidy;
  real beta2 = real(0.5f);
  real kk2x = sub_f(lw.kmidx, mul_f(beta2, lw.py));
  real kk2y = add_f(lw.kmidy, mul_f(beta2, lw.px));
  real zz1 = xnl_x_flocus<kMutants>(cfg, lw, q_depth, kk1x, kk1y);
  real zz2 = xnl_x_flocus<kMutants>(cfg, lw, q_depth, kk2x, kk2y);
  int32_t iter = 0;
  while (mul_f(zz1, zz2) > real(0.0f) && iter < maxiter) {
    ++iter;
    kk2x = sub_f(lw.kmidx, mul_f(beta2, lw.py));
    kk2y = add_f(lw.kmidy, mul_f(beta2, lw.px));
    zz1 = xnl_x_flocus<kMutants>(cfg, lw, q_depth, kk1x, kk1y);
    zz2 = xnl_x_flocus<kMutants>(cfg, lw, q_depth, kk2x, kk2y);
    beta2 = mul_f(beta2, real(2.0f));
  }
  const real bacc = mul_f(mul_f(real(10.0f), eval_detail::max_f(beta1, beta2)), eps);
  int32_t ierr = 0;
  auto f2 = [&](real lam) -> real { return xnl_x_locus2<kMutants>(cfg, lw, q_depth, lam); };
  const real betaw = xnl_z_root2(f2, beta1, beta2, bacc, &ierr);
  if (ierr > 0) return false;
  kw = mul_f(betaw, lw.pmag);

  // mod_xnl4v5.ftn90:4185-4202 ellipse circumference estimate
  const real aa = mul_f(real(0.5f), eval_detail::abs_f(sub_f(ka, kb)));
  const real bb = kw;
  real mm = real(0.0f);
  if (aa > bb) {
    const real r = div_f(bb, aa);
    mm = sub_f(real(1.0f), mul_f(r, r));
  } else {
    const real r = div_f(aa, bb);
    mm = sub_f(real(1.0f), mul_f(r, r));
  }
  const real mm1 = sub_f(real(1.0f), mm);
  constexpr real a1 = real(0.4630151f), a2 = real(0.1077812f);
  constexpr real b1 = real(0.2452727f), b2 = real(0.0412496f);
  const real mxab = eval_detail::max_f(aa, bb);
  if (mm1 == real(0.0f)) {
    loclen = mul_f(real(4.0f), mxab);
  } else {
    const real mm1_2 = mul_f(mm1, mm1);
    const real p_a = add_f(add_f(real(1.0f), mul_f(a1, mm1)), mul_f(a2, mm1_2));
    const real p_b = mul_f(add_f(mul_f(b1, mm1), mul_f(b2, mm1_2)), math::strict::logf(div_f(real(1.0f), mm1)));
    loclen = mul_f(mul_f(real(4.0f), mxab), add_f(p_a, p_b));
  }
  return true;
}

// SWAN 41.51 mod_xnl4v5.ftn90:5259-5531 q_polar2
template <bool kMutants = false>
inline void xnl_q_polar2(const XnlConfig& cfg, LocusWork& lw, real q_depth,
                         real kmin, real kmax, real loclen) {
  using namespace math::detail;
  int32_t npol = (cfg.nlocus0 + 1) / 2 + 1;
  const int32_t mpol = cfg.mlocus / 2;

  if (cfg.iq_locus == 1) {
    const real dk = div_f(sub_f(kmax, kmin), static_cast<real>(npol - 1));
    for (int32_t ipol = 1; ipol <= npol; ++ipol) {
      lw.k_pol[ipol - 1] = add_f(kmin, mul_f(static_cast<real>(ipol - 1), dk));
      lw.c_pol[ipol - 1] = xnl_x_cosk<kMutants>(cfg, lw, q_depth, lw.k_pol[ipol - 1]);
    }
  } else if (cfg.iq_locus == 2) {
    int32_t ipol = 1;
    lw.k_pol[0] = kmin;
    lw.c_pol[0] = real(-1.0f);
    real kold = kmin;
    real cosold = real(-1.0f);
    real dk0 = div_f(sub_f(kmax, kmin), static_cast<real>(npol));
    const real dsz = div_f(loclen, static_cast<real>(cfg.nlocus0));
    constexpr int32_t npass = 3;
    dk0 = div_f(dk0, real(2.0f));
    real dk = dk0;
    real dke = dk;
    int32_t iend = 0;

    while (lw.k_pol[ipol - 1] < kmax && iend == 0 && ipol < mpol) {
      real knew = kmax, dkold = real(0.0f), cosnew = real(-1.0f);
      for (int32_t ipass = 1; ipass <= npass; ++ipass) {
        const real cand = add_f(lw.k_pol[ipol - 1], dk);
        knew = kmax < cand ? kmax : cand;
        dkold = sub_f(knew, lw.k_pol[ipol - 1]);
        cosnew = xnl_x_cosk<kMutants>(cfg, lw, q_depth, knew);
        const real ang1 = add_f(lw.pang, std::acos(cosold));
        const real ang2 = add_f(lw.pang, std::acos(cosnew));
        const real kk1 = kold, kk2 = knew;
        const real arg = sub_f(add_f(mul_f(kk1, kk1), mul_f(kk2, kk2)),
                               mul_f(mul_f(mul_f(real(2.0f), kk1), kk2), std::cos(sub_f(ang1, ang2))));
        const real dsnew = sqrt_f(eval_detail::abs_f(arg));
        if (dsnew > real(0.0f)) dke = div_f(mul_f(dk, dsz), dsnew);
        dk = dke;
      }
      ++ipol;
      lw.k_pol[ipol - 1] = add_f(lw.k_pol[ipol - 2], dkold);
      lw.c_pol[ipol - 1] = cosnew;
      kold = knew;
      cosold = cosnew;
      if (eval_detail::abs_f(dkold) < mul_f(real(0.0005f), sub_f(kmax, kmin))) iend = 1;
    }
    if (lw.k_pol[ipol - 1] < kmax && ipol < mpol) {
      ++ipol;
      lw.c_pol[ipol - 1] = real(-1.0f);
      lw.k_pol[ipol - 1] = kmax;
    }
    npol = ipol;
  } else {
    const real kratio = math::strict::powf(div_f(kmax, kmin),
                                           div_f(real(1.0f), sub_f(static_cast<real>(npol), real(1.0f))));
    for (int32_t ipol = 1; ipol <= npol; ++ipol) {
      lw.k_pol[ipol - 1] = mul_f(kmin, math::strict::powf(kratio, static_cast<real>(ipol - 1)));
      lw.c_pol[ipol - 1] = xnl_x_cosk<kMutants>(cfg, lw, q_depth, lw.k_pol[ipol - 1]);
    }
  }

  lw.nlocus1 = 2 * npol - 2;
  lw.a_pol[0] = add_f(lw.pang, std::acos(lw.c_pol[0]));
  lw.c_pol[0] = std::cos(lw.a_pol[0]);
  for (int32_t ipol = 2; ipol <= npol; ++ipol) {
    const int32_t jpol = 2 * npol - ipol;
    const real ac = std::acos(lw.c_pol[ipol - 1]);
    lw.a_pol[ipol - 1] = add_f(lw.pang, ac);
    lw.a_pol[jpol - 1] = sub_f(lw.pang, ac);
    lw.c_pol[jpol - 1] = std::cos(lw.a_pol[jpol - 1]);
    lw.k_pol[jpol - 1] = lw.k_pol[ipol - 1];
  }
  for (int32_t ipol = 0; ipol < lw.nlocus1; ++ipol) {
    lw.x2_loc[ipol] = mul_f(lw.k_pol[ipol], std::cos(lw.a_pol[ipol]));
    lw.y2_loc[ipol] = mul_f(lw.k_pol[ipol], math::strict::sinf(lw.a_pol[ipol]));
  }
}

// SWAN 41.51 mod_xnl4v5.ftn90:1888-2192 q_cmplocus
template <bool kMutants = false>
inline bool xnl_q_cmplocus(const XnlConfig& cfg, LocusWork& lw, real q_depth,
                           real k1x, real k1y, real k3x, real k3y) {
  using namespace math::detail;
  constexpr real eps_q = real(0.001f);

  lw.px = sub_f(k1x, k3x);
  lw.py = sub_f(k1y, k3y);
  lw.pmag = sqrt_f(add_f(mul_f(lw.px, lw.px), mul_f(lw.py, lw.py)));
  lw.pang = std::atan2(lw.py, lw.px);
  const real k1m = sqrt_f(add_f(mul_f(k1x, k1x), mul_f(k1y, k1y)));
  const real k3m = sqrt_f(add_f(mul_f(k3x, k3x), mul_f(k3y, k3y)));
  const real w1 = xnl_x_disper<kMutants>(cfg, k1m, q_depth);
  const real w3 = xnl_x_disper<kMutants>(cfg, k3m, q_depth);
  lw.q = sub_f(w1, w3);

  if (eval_detail::abs_f(lw.q) < eps_q) {
    xnl_q_loc_w1w3(k1x, k1y, k3x, k3y, cfg.nlocus0,
                   lw.x2_loc.data(), lw.y2_loc.data(), lw.x4_loc.data(), lw.y4_loc.data(), lw.s_loc.data());
    lw.nlocus1 = cfg.nlocus0;
    const real ds0 = sub_f(lw.s_loc[1], lw.s_loc[0]);
    for (int32_t i = 0; i < lw.nlocus1; ++i) lw.ds_loc[i] = ds0;
  } else {
    real ka = 0.0f, kb = 0.0f, km = 0.0f, kw = 0.0f, loclen = 0.0f;
    if (!xnl_q_locpos<kMutants>(cfg, lw, q_depth, ka, kb, km, kw, loclen)) return false;
    xnl_q_polar2<kMutants>(cfg, lw, q_depth, ka, kb, loclen);

    // Area sanity check (mod_xnl4v5.ftn90:2091-2117)
    const real area1 = xnl_z_polyarea(lw.x2_loc.data(), lw.y2_loc.data(), lw.nlocus1);
    const real area2 = mul_f(mul_f(mul_f(mul_f(real(2.0f), cfg.pih), sub_f(kb, ka)), real(0.5f)), kw);
    const real ratio = eval_detail::max_f(div_f(area1, area2), div_f(area2, area1));
    if (ratio > real(1.5f) && div_f(k3m, k1m) < real(100.0f)) return false;

    for (int32_t i = 0; i < lw.nlocus1; ++i) {
      lw.x4_loc[i] = add_f(lw.x2_loc[i], lw.px);
      lw.y4_loc[i] = add_f(lw.y2_loc[i], lw.py);
    }
  }

  lw.s_loc[0] = real(0.0f);
  for (int32_t iloc = 0; iloc < lw.nlocus1; ++iloc) {
    if (!(eval_detail::abs_f(lw.q) < eps_q)) {
      const int32_t ip1 = (iloc + 1 == lw.nlocus1) ? 0 : (iloc + 1);
      const int32_t im1 = (iloc == 0) ? (lw.nlocus1 - 1) : (iloc - 1);
      const real dxp = sub_f(lw.x2_loc[iloc], lw.x2_loc[ip1]);
      const real dyp = sub_f(lw.y2_loc[iloc], lw.y2_loc[ip1]);
      const real dxm = sub_f(lw.x2_loc[iloc], lw.x2_loc[im1]);
      const real dym = sub_f(lw.y2_loc[iloc], lw.y2_loc[im1]);
      const real dsp = sqrt_f(add_f(mul_f(dxp, dxp), mul_f(dyp, dyp)));
      const real dsm = sqrt_f(add_f(mul_f(dxm, dxm), mul_f(dym, dym)));
      if (iloc + 1 < lw.nlocus1) lw.s_loc[iloc + 1] = add_f(lw.s_loc[iloc], dsp);
      lw.ds_loc[iloc] = mul_f(real(0.5f), add_f(dsp, dsm));
    }
    lw.jac_loc[iloc] = xnl_x_jacobian(cfg, q_depth, lw.x2_loc[iloc], lw.y2_loc[iloc],
                                      lw.x4_loc[iloc], lw.y4_loc[iloc]);
    lw.cple_loc[iloc] = xnl_x_cple<kMutants>(k1x, k1y, lw.x2_loc[iloc], lw.y2_loc[iloc],
                                             k3x, k3y, lw.x4_loc[iloc], lw.y4_loc[iloc],
                                             cfg.iq_cple, q_depth, cfg.q_grav, cfg.mutant);
  }
  return true;
}

// SWAN 41.51 mod_xnl4v5.ftn90:4636-5102 q_modify
inline bool xnl_q_modify(const XnlConfig& cfg, LocusWork& lw, real k1x, real k1y, real k3x, real k3y) {
  using namespace math::detail;
  constexpr real q_eps = real(1.0e-5f);

  if (cfg.iq_mod == 0) {
    lw.nlocus = lw.nlocus1;
    for (int32_t i = 0; i < lw.nlocus; ++i) {
      lw.x2_mod[i] = lw.x2_loc[i];
      lw.y2_mod[i] = lw.y2_loc[i];
      lw.x4_mod[i] = lw.x4_loc[i];
      lw.y4_mod[i] = lw.y4_loc[i];
      lw.s_mod[i] = lw.s_loc[i];
      lw.ds_mod[i] = lw.ds_loc[i];
      lw.jac_mod[i] = lw.jac_loc[i];
      lw.cple_mod[i] = lw.cple_loc[i];
    }
    xnl_q_symmetry(cfg.iq_sym, k1x, k1y, k3x, k3y, lw.x4_mod.data(), lw.y4_mod.data(), lw.sym_mod.data(), lw.nlocus);
  } else {
    int32_t nold = lw.nlocus1;
    const bool closed = eval_detail::abs_f(lw.q) > q_eps;
    if (closed) ++nold;

    int32_t nnew = cfg.nlocus0;
    if (cfg.iq_gauleg > 0) nnew = cfg.iq_gauleg;
    else if (cfg.iq_nsimp > 0) nnew = cfg.iq_nsimp;
    else if (cfg.iq_lump > 0) nnew = cfg.iq_lump;

    RealBuf sold, snew;
    sold.resize(static_cast<size_t>(nold));
    snew.resize(static_cast<size_t>(nnew));

    real slen = real(0.0f);
    if (!closed) {
      slen = lw.s_loc[nold - 1];
      for (int32_t i = 0; i < nold; ++i) sold[i] = lw.s_loc[i];
    } else {
      for (int32_t i = 0; i < nold - 1; ++i) {
        sold[i] = lw.s_loc[i];
        slen = add_f(slen, lw.ds_loc[i]);
      }
      sold[nold - 1] = slen;
      lw.s_loc[nold - 1] = slen;
      lw.x2_loc[nold - 1] = lw.x2_loc[0];
      lw.y2_loc[nold - 1] = lw.y2_loc[0];
      lw.x4_loc[nold - 1] = lw.x4_loc[0];
      lw.y4_loc[nold - 1] = lw.y4_loc[0];
      lw.jac_loc[nold - 1] = lw.jac_loc[0];
      lw.cple_loc[nold - 1] = lw.cple_loc[0];
    }

    if (cfg.iq_gauleg > 0 && cfg.iq_qrule == 3) {
      nnew = cfg.iq_gauleg;
      xnl_y_gauleg(real(0.0f), slen, snew.data(), lw.ds_mod.data(), nnew);
    } else if (cfg.iq_nsimp > 9 && cfg.iq_qrule == 2) {
      nnew = cfg.iq_nsimp;
      const real dsnew = div_f(slen, static_cast<real>(nnew));
      for (int32_t i = 1; i <= nnew; ++i) {
        snew[i - 1] = mul_f(static_cast<real>(i - 1), dsnew);
        lw.ds_mod[i - 1] = mul_f(div_f(dsnew, real(3.0f)),
                                 add_f(real(2.0f), mul_f(real(2.0f), static_cast<real>((i + 1) % 2))));
      }
    } else {
      const real dsnew = closed ? div_f(slen, static_cast<real>(nnew))
                                : div_f(slen, sub_f(static_cast<real>(nnew), real(1.0f)));
      for (int32_t i = 0; i < nnew; ++i) {
        snew[i] = mul_f(static_cast<real>(i), dsnew);
        lw.ds_mod[i] = dsnew;
      }
    }

    int32_t jerr = 0;
    jerr += xnl_z_intp1(sold.data(), lw.x2_loc.data(), snew.data(), lw.x2_mod.data(), nold, nnew);
    jerr += xnl_z_intp1(sold.data(), lw.y2_loc.data(), snew.data(), lw.y2_mod.data(), nold, nnew);
    jerr += xnl_z_intp1(sold.data(), lw.x4_loc.data(), snew.data(), lw.x4_mod.data(), nold, nnew);
    jerr += xnl_z_intp1(sold.data(), lw.y4_loc.data(), snew.data(), lw.y4_mod.data(), nold, nnew);
    jerr += xnl_z_intp1(sold.data(), lw.s_loc.data(), snew.data(), lw.s_mod.data(), nold, nnew);
    xnl_q_symmetry(cfg.iq_sym, k1x, k1y, k3x, k3y, lw.x4_mod.data(), lw.y4_mod.data(), lw.sym_mod.data(), nnew);

    if (cfg.iq_lump > 0) {
      const real diold = div_f(slen, static_cast<real>(closed ? (nold - 1) : nold));
      const real dinew = div_f(slen, static_cast<real>(nnew));
      for (int32_t i = 0; i < nnew; ++i) lw.ds_mod[i] = real(0.0f);
      xnl_q_symmetry(cfg.iq_sym, k1x, k1y, k3x, k3y, lw.x4_loc.data(), lw.y4_loc.data(), lw.sym_loc.data(), nold);
      const int32_t nlim = closed ? (nold - 1) : lw.nlocus1;
      for (int32_t iloc = 1; iloc <= nlim; ++iloc) {
        int32_t jloc = 1;
        if (!closed) {
          jloc = static_cast<int32_t>(std::floor(div_f(mul_f(static_cast<real>(iloc - 1), diold), dinew))) + 1;
        } else {
          jloc = static_cast<int32_t>(std::floor(add_f(div_f(mul_f(static_cast<real>(iloc - 1), diold), dinew),
                                                       real(1.49999f))));
          jloc = ((jloc - 1 + nnew) % nnew) + 1;
        }
        const real term = mul_f(div_f(mul_f(lw.cple_loc[iloc - 1], lw.ds_loc[iloc - 1]),
                                      lw.jac_loc[iloc - 1]),
                                lw.sym_loc[iloc - 1]);
        lw.ds_mod[jloc - 1] = add_f(lw.ds_mod[jloc - 1], term);
        lw.jac_mod[jloc - 1] = real(1.0f);
        lw.cple_mod[jloc - 1] = real(1.0f);
      }
      for (int32_t i = 0; i < nnew; ++i) lw.sym_mod[i] = real(1.0f);
    } else {
      jerr += xnl_z_intp1(sold.data(), lw.jac_loc.data(), snew.data(), lw.jac_mod.data(), nold, nnew);
      jerr += xnl_z_intp1(sold.data(), lw.cple_loc.data(), snew.data(), lw.cple_mod.data(), nold, nnew);
    }
    if (closed && jerr > 0) return false;
    lw.nlocus = nnew;
  }

  for (int32_t i = 0; i < lw.nlocus; ++i) {
    const real k2x = lw.x2_mod[i], k2y = lw.y2_mod[i];
    const real k4x = lw.x4_mod[i], k4y = lw.y4_mod[i];
    lw.k2m_mod[i] = sqrt_f(add_f(mul_f(k2x, k2x), mul_f(k2y, k2y)));
    lw.k4m_mod[i] = sqrt_f(add_f(mul_f(k4x, k4x), mul_f(k4y, k4y)));
    lw.k2a_mod[i] = mul_f(std::atan2(k2y, k2x), cfg.rade);
    lw.k4a_mod[i] = mul_f(std::atan2(k4y, k4x), cfg.rade);
  }
  return true;
}

// SWAN 41.51 mod_xnl4v5.ftn90:6935-7158 q_weight
inline void xnl_q_weight(const XnlConfig& cfg, const XnlSpectralView& sp, LocusWork& lw) {
  using namespace math::detail;
  const int32_t nkq = sp.nkq;
  for (int32_t i = 0; i < lw.nlocus; ++i) {
    const real k2m = lw.k2m_mod[i], k2a = lw.k2a_mod[i];
    const real k4m = lw.k4m_mod[i], k4a = lw.k4a_mod[i];
    lw.wt_k2[i] = real(0.0f);
    lw.wt_k4[i] = real(0.0f);
    lw.wa_k2[i] = add_f(div_f(sub_f(k2a, sp.q_ang1), sp.q_deltad), real(1.0f));
    lw.wa_k4[i] = add_f(div_f(sub_f(k4a, sp.q_ang1), sp.q_deltad), real(1.0f));

    if (cfg.iq_disp == 1 && cfg.iq_geom == 1) {
      const real lkf = math::strict::logf(sp.q_kfac);
      lw.wk_k2[i] = add_f(real(1.0f), div_f(math::strict::logf(div_f(k2m, sp.kqmin)), lkf));
      lw.wt_k2[i] = real(1.0f);
      lw.wk_k4[i] = add_f(real(1.0f), div_f(math::strict::logf(div_f(k4m, sp.kqmin)), lkf));
      lw.wt_k4[i] = real(1.0f);
      const real ff2 = lw.wk_k2[i], gg2 = std::floor(ff2);
      lw.wk_k2[i] = add_f(gg2, div_f(sub_f(math::strict::powf(sp.q_kfac, sub_f(ff2, gg2)), real(1.0f)),
                                     sub_f(sp.q_kfac, real(1.0f))));
      const real ff4 = lw.wk_k4[i], gg4 = std::floor(ff4);
      lw.wk_k4[i] = add_f(gg4, div_f(sub_f(math::strict::powf(sp.q_kfac, sub_f(ff4, gg4)), real(1.0f)),
                                     sub_f(sp.q_kfac, real(1.0f))));
    } else {
      auto locate_k = [&](real km, real& wk_out, real& wt_out) {
        int32_t jpos = 1;  // 1-based
        while (jpos <= nkq && km > sp.q_k[jpos - 1]) ++jpos;
        if (km <= sp.q_k[0]) {
          wk_out = div_f(km, sp.q_k[0]);
          wt_out = real(0.0f);
        } else if (km < sp.q_k[nkq - 1] && km > sp.q_k[0]) {
          const real dk = sub_f(sp.q_k[jpos - 1], sp.q_k[jpos - 2]);
          wk_out = add_f(static_cast<real>(jpos - 1), div_f(sub_f(km, sp.q_k[jpos - 2]), dk));
          wt_out = real(1.0f);
        } else {
          const real cand = add_f(static_cast<real>(nkq), div_f(sub_f(km, sp.q_k[nkq - 1]), sp.q_sk[nkq]));
          wk_out = sp.wk_max < cand ? sp.wk_max : cand;
          wt_out = math::strict::powf(div_f(km, sp.q_k[nkq - 1]), sub_f(sp.qk_tail, real(1.0f)));
        }
      };
      locate_k(k2m, lw.wk_k2[i], lw.wt_k2[i]);
      locate_k(k4m, lw.wk_k4[i], lw.wt_k4[i]);
    }
  }
}

}  // namespace tab_detail

// Build one complete interaction table (replaces Q_MAKEGRID + .BQF file, mod_xnl4v5.ftn90:4217-4634).
// Note: sp holds Q_INIT arrays at the caller's depth (matching xnl_init:798 -> q_ctrgrid:2594-2596 where
// q_k was computed at raw depth while q_makegrid evaluates dispersion/coupling/Jacobian at stepped s_depth!).
template <bool kMutants = false>
inline bool xnl_build_table(const XnlConfig& cfg, const XnlSpectralView& sp, int32_t bq_key, real s_depth,
                            XnlTableHost& out) {
  using namespace math::detail;
  if (!xnl_config_admissible(cfg)) return false;
  const int32_t nkq = sp.nkq;
  const int32_t mkq = sp.mkq;
  const int32_t maq = sp.maq;
  const int32_t klocus = cfg.klocus;
  const size_t nslots = static_cast<size_t>(mkq) * static_cast<size_t>(maq);
  const size_t nelems = nslots * static_cast<size_t>(klocus);

  out.mkq = mkq;
  out.maq = maq;
  out.klocus = klocus;
  out.bq_key = bq_key;
  out.s_depth = s_depth;

  out.quad_nloc.assign(nslots, -1);
  out.quad_ik2.assign(nelems, 0);
  out.quad_ia2.assign(nelems, 0);
  out.quad_ik4.assign(nelems, 0);
  out.quad_ia4.assign(nelems, 0);
  out.quad_w1k2.assign(nelems, real(0.0f));
  out.quad_w2k2.assign(nelems, real(0.0f));
  out.quad_w3k2.assign(nelems, real(0.0f));
  out.quad_w4k2.assign(nelems, real(0.0f));
  out.quad_w1k4.assign(nelems, real(0.0f));
  out.quad_w2k4.assign(nelems, real(0.0f));
  out.quad_w3k4.assign(nelems, real(0.0f));
  out.quad_w4k4.assign(nelems, real(0.0f));
  out.quad_zz.assign(nelems, real(0.0f));
  out.quad_t2.assign(nelems, real(0.0f));
  out.quad_t4.assign(nelems, real(0.0f));

  tab_detail::LocusWork lw(cfg.mlocus);
  const int32_t nkq1 = (cfg.iq_geom == 0 || cfg.iq_disp != 1) ? nkq : 1;

  for (int32_t ikq1 = 1; ikq1 <= nkq1; ++ikq1) {
    const real kk1 = sp.q_k[ikq1 - 1];
    const real a1_rad = mul_f(sp.q_ad[sp.iaref - 1], cfg.dera);
    const real k1x = mul_f(kk1, std::cos(a1_rad));
    const real k1y = mul_f(kk1, math::strict::sinf(a1_rad));

    for (int32_t ikq3 = ikq1; ikq3 <= nkq; ++ikq3) {
      const real kk3 = sp.q_k[ikq3 - 1];
      for (int32_t iaq3 = sp.iag1; iaq3 <= sp.iag2; ++iaq3) {
        if (iaq3 == sp.iag1 && ikq3 == ikq1) continue;

        const real a3_rad = mul_f(sp.q_ad[iaq3 - 1], cfg.dera);
        const real k3x = mul_f(kk3, std::cos(a3_rad));
        const real k3y = mul_f(kk3, math::strict::sinf(a3_rad));

        if (!tab_detail::xnl_q_cmplocus<kMutants>(cfg, lw, s_depth, k1x, k1y, k3x, k3y)) return false;
        if (!tab_detail::xnl_q_modify(cfg, lw, k1x, k1y, k3x, k3y)) return false;
        tab_detail::xnl_q_weight(cfg, sp, lw);

        const int32_t kmem = (ikq3 - ikq1 + 1) - (ikq1 - 2 * nkq - 2) * (ikq1 - 1) / 2;
        const int32_t amem = iaq3 - sp.iaref + 1;
        const int32_t slot = (kmem - 1) * maq + (amem - 1);
        const int32_t base = slot * klocus;

        int32_t nzloc = 0;
        for (int32_t iloc = 0; iloc < lw.nlocus; ++iloc) {
          int32_t ik2 = static_cast<int32_t>(std::floor(lw.wk_k2[iloc]));
          int32_t ia2 = static_cast<int32_t>(std::floor(lw.wa_k2[iloc]));
          real wk = sub_f(lw.wk_k2[iloc], static_cast<real>(ik2));
          real wa = sub_f(lw.wa_k2[iloc], static_cast<real>(ia2));
          real w1k2 = mul_f(sub_f(real(1.0f), wk), sub_f(real(1.0f), wa));
          real w2k2 = mul_f(wk, sub_f(real(1.0f), wa));
          real w3k2 = mul_f(sub_f(real(1.0f), wk), wa);
          real w4k2 = mul_f(wk, wa);

          int32_t ik4 = static_cast<int32_t>(std::floor(lw.wk_k4[iloc]));
          int32_t ia4 = static_cast<int32_t>(std::floor(lw.wa_k4[iloc]));
          wk = sub_f(lw.wk_k4[iloc], static_cast<real>(ik4));
          wa = sub_f(lw.wa_k4[iloc], static_cast<real>(ia4));
          real w1k4 = mul_f(sub_f(real(1.0f), wk), sub_f(real(1.0f), wa));
          real w2k4 = mul_f(wk, sub_f(real(1.0f), wa));
          real w3k4 = mul_f(sub_f(real(1.0f), wk), wa);
          real w4k4 = mul_f(wk, wa);

          if (cfg.iq_interp == 2) {
            tab_detail::xnl_q_nearest(nkq, ik2, ia2, w1k2, w2k2, w3k2, w4k2);
            tab_detail::xnl_q_nearest(nkq, ik4, ia4, w1k4, w2k4, w3k4, w4k4);
          }

          if (cfg.iq_geom == 0) {
            if (ik2 == 0) {
              ik2 = 1;
              w1k2 = add_f(w1k2, w2k2); w2k2 = real(0.0f);
              w3k2 = add_f(w3k2, w4k2); w4k2 = real(0.0f);
            }
            if (ik4 == 0) {
              ik4 = 1;
              w1k4 = add_f(w1k4, w2k4); w2k4 = real(0.0f);
              w3k4 = add_f(w3k4, w4k4); w4k4 = real(0.0f);
            }
          }

          // mod_xnl4v5.ftn90:4501 left-to-right: ((cple_mod * ds_mod) * sym_mod) / jac_mod
          const real zz = div_f(mul_f(mul_f(lw.cple_mod[iloc], lw.ds_mod[iloc]), lw.sym_mod[iloc]),
                                lw.jac_mod[iloc]);
          int32_t jloc = iloc;
          if (cfg.iq_compact == 1 && eval_detail::abs_f(zz) > real(1.0e-15f)) {
            jloc = nzloc;
            ++nzloc;
          }
          const size_t dst = static_cast<size_t>(base + jloc);
          out.quad_zz[dst] = zz;
          out.quad_ik2[dst] = ik2;
          out.quad_ia2[dst] = ia2;
          out.quad_ik4[dst] = ik4;
          out.quad_ia4[dst] = ia4;
          out.quad_w1k2[dst] = w1k2;
          out.quad_w2k2[dst] = w2k2;
          out.quad_w3k2[dst] = w3k2;
          out.quad_w4k2[dst] = w4k2;
          out.quad_w1k4[dst] = w1k4;
          out.quad_w2k4[dst] = w2k4;
          out.quad_w3k4[dst] = w3k4;
          out.quad_w4k4[dst] = w4k4;
          out.quad_t2[dst] = lw.wt_k2[iloc];
          out.quad_t4[dst] = lw.wt_k4[iloc];
        }
        out.quad_nloc[static_cast<size_t>(slot)] = (cfg.iq_compact == 1) ? nzloc : lw.nlocus;
      }
    }
  }
  return true;
}

// Build exact-order CSR pair schedule for the zero-atomic 2-stage parallel GPU kernel.
// Guarantees Stage-2 per-bin reduction executes additions/subtractions in EXACT Fortran (ik1,ia1,ik3,ia3) order!
inline XnlPairScheduleHost xnl_build_pair_schedule(const XnlConfig& cfg, const XnlSpectralView& sp,
                                                   const XnlTableView& tab, bool include_all_pairs = false) {
  using namespace math::detail;
  XnlPairScheduleHost sch;
  if (!xnl_config_admissible(cfg)) return sch;
  const int32_t nkq = sp.nkq;
  const int32_t naq = sp.naq;
  const int32_t nbins = nkq * naq;

  sch.n_bins = nbins;
  std::vector<std::vector<uint32_t>> per_bin(static_cast<size_t>(nbins));

  for (int32_t ik1 = 1; ik1 <= nkq; ++ik1) {
    const int32_t jk3 = (cfg.iq_sym == 0) ? 1 : ik1;
    for (int32_t ia1 = sp.iaq1; ia1 <= sp.iaq2; ++ia1) {
      for (int32_t ik3 = jk3; ik3 <= nkq; ++ik3) {
        const real k_rat = eval_detail::max_f(div_f(sp.q_k[ik1 - 1], sp.q_k[ik3 - 1]),
                                              div_f(sp.q_k[ik3 - 1], sp.q_k[ik1 - 1]));
        // For finite depth (iquad==3), leave small k_rat safety margin so nearby raw depths can share schedule;
        // Stage 1 enforces exact runtime k_rat <= qf_krat!
        const real krat_lim = (cfg.iquad == 3) ? mul_f(cfg.qf_krat, real(1.25f)) : cfg.qf_krat;
        if (!include_all_pairs && cfg.iq_filt != 0 && k_rat > krat_lim) continue;

        for (int32_t ia3 = 1; ia3 <= naq; ++ia3) {
          if (ik1 == ik3 && ia1 == ia3) continue;
          const real a_dif = sub_f(real(180.0f),
                                   eval_detail::abs_f(sub_f(real(180.0f),
                                                            eval_detail::abs_f(sub_f(sp.q_ad[ia1 - 1], sp.q_ad[ia3 - 1])))));
          if (!include_all_pairs && cfg.iq_filt != 0 && a_dif > cfg.qf_dmax) continue;

          // Check nloc > 0 in reference table (empty loci always contribute exact +0.0f)
          int32_t it1 = ia1, it3 = ia3;
          int32_t iadif = eval_detail::abs_i(it1 - it3);
          if (cfg.iq_grid == 3) {
            const int32_t nhalf = naq / 2;
            if (iadif > nhalf) {
              if (it1 > nhalf) it1 -= naq;
              if (it3 > nhalf) it3 -= naq;
            }
            iadif = (naq - eval_detail::abs_i(naq - 2 * eval_detail::abs_i(it1 - it3))) / 2;
          }
          const int32_t amem = iadif + 1;
          const int32_t jk1 = (cfg.iq_geom == 0) ? eval_detail::min_i(ik1, ik3) : 1;
          const int32_t jk3_m = (cfg.iq_geom == 0) ? eval_detail::max_i(ik1, ik3) : (eval_detail::abs_i(ik1 - ik3) + 1);
          const int32_t kmem = (cfg.iq_geom == 0)
                                   ? ((jk3_m - jk1 + 1) - (jk1 - 2 * nkq - 2) * (jk1 - 1) / 2)
                                   : (eval_detail::abs_i(ik1 - ik3) + 1);
          const int32_t slot = (kmem - 1) * tab.maq + (amem - 1);
          if (tab.quad_nloc[slot] <= 0) continue;

          const uint32_t pid = static_cast<uint32_t>(sch.pair_ik1.size());
          sch.pair_ik1.push_back(static_cast<int16_t>(ik1));
          sch.pair_ia1.push_back(static_cast<int16_t>(ia1));
          sch.pair_ik3.push_back(static_cast<int16_t>(ik3));
          sch.pair_ia3.push_back(static_cast<int16_t>(ia3));

          int32_t ja3 = ia3;
          if (cfg.iq_grid == 1 && ia3 < sp.iaref) ja3 = naq - ia3 + 1;
          const int32_t b1 = (ia1 - 1) * nkq + (ik1 - 1);
          const int32_t b3 = (ja3 - 1) * nkq + (ik3 - 1);
          per_bin[static_cast<size_t>(b1)].push_back((pid << 1) | 0u);  // + t13 * w3
          per_bin[static_cast<size_t>(b3)].push_back((pid << 1) | 1u);  // - t13 * w1
        }
      }
    }
  }

  sch.n_pairs = static_cast<int32_t>(sch.pair_ik1.size());
  sch.bin_offset.resize(static_cast<size_t>(nbins + 1), 0);
  int32_t cur = 0;
  for (int32_t b = 0; b < nbins; ++b) {
    sch.bin_offset[static_cast<size_t>(b)] = cur;
    cur += static_cast<int32_t>(per_bin[static_cast<size_t>(b)].size());
  }
  sch.bin_offset[static_cast<size_t>(nbins)] = cur;
  sch.n_updates = cur;
  sch.bin_upd_code.reserve(static_cast<size_t>(cur));
  for (int32_t b = 0; b < nbins; ++b) {
    const auto& pb = per_bin[static_cast<size_t>(b)];
    sch.bin_upd_code.insert(sch.bin_upd_code.end(), pb.begin(), pb.end());
  }
  return sch;
}

// Multi-depth in-memory database replacing SWAN's quadXXXXX.bqf disk cache (XNL_INIT + Q_CTRGRID).
struct XnlDatabase {
  XnlConfig cfg;
  int32_t nkq = 0, naq = 0;
  std::vector<real> sigma;
  std::vector<XnlSpectralHost> grid_specs;
  std::vector<XnlTableHost> tables;
  std::vector<XnlPairScheduleHost> schedules;

  template <bool kMutants = false>
  bool init(const XnlConfig& c, const real* sig_in, int32_t nsig, int32_t ndir,
            const real* depths, int32_t ndepth, bool include_all_pairs = false,
            uint32_t* events = nullptr) {
    // Validate admissibility & arguments BEFORE mutating any member of *this (strong fail-closed safety:
    // a refused or failed call leaves any previously populated database 100% bit-unchanged).
    if (!xnl_config_admissible(c)) {
      if (events) *events |= kXnlEvUnsupported;
      return false;
    }
    if (sig_in == nullptr || nsig <= 0 || ndir <= 0 || ndepth <= 0 || depths == nullptr) {
      return false;
    }

    std::vector<real> tmp_sigma(sig_in, sig_in + nsig);
    std::vector<XnlSpectralHost> tmp_specs;
    std::vector<XnlTableHost> tmp_tables;
    std::vector<XnlPairScheduleHost> tmp_schedules;

    for (int32_t id = 0; id < ndepth; ++id) {
      const real d_raw = (c.iquad == 1 || c.iquad == 2) ? c.q_maxdepth : depths[id];
      if (d_raw < c.q_mindepth) continue;

      real s_depth = c.q_maxdepth;
      const int32_t bq_key = xnl_quantize_depth(c.iq_disp, d_raw, c.q_dstep, c.q_maxdepth, &s_depth);

      // Exact cache-hit check matching Q_CTRGRID lastquadfile / existing .bqf
      bool found = false;
      for (const auto& t : tmp_tables) {
        if (t.bq_key == bq_key) {
          found = true;
          break;
        }
      }
      if (!found) {
        XnlSpectralHost sp;
        if (!sp.build(c, nsig, ndir, tmp_sigma[0], tmp_sigma[static_cast<size_t>(nsig - 1)], d_raw)) {
          if (events) *events |= kXnlEvUnsupported;
          return false;
        }
        XnlTableHost tab;
        if (!xnl_build_table<kMutants>(c, sp.view, bq_key, s_depth, tab)) return false;
        XnlPairScheduleHost sch = xnl_build_pair_schedule(c, sp.view, tab.view(), include_all_pairs);
        tmp_specs.push_back(std::move(sp));
        tmp_tables.push_back(std::move(tab));
        tmp_schedules.push_back(std::move(sch));
      }
      if (c.iquad == 1 && ndepth > 0) break;  // mod_xnl4v5.ftn90:806
    }
    if (tmp_tables.empty()) return false;

    // Atomic commit on success only.
    cfg = c;
    nkq = nsig;
    naq = ndir;
    sigma = std::move(tmp_sigma);
    grid_specs = std::move(tmp_specs);
    tables = std::move(tmp_tables);
    schedules = std::move(tmp_schedules);
    return true;
  }

  // Locate table index matching Q_CTRGRID (mod_xnl4v5.ftn90:2381-2556) for probe depth q_depth_probe.
  int32_t probe_table_ctrgrid(real q_depth_probe) const {
    using namespace math::detail;
    if (!xnl_config_admissible(cfg)) return -1;
    const real d_eff = (cfg.iquad == 1 || cfg.iquad == 2) ? cfg.q_maxdepth : q_depth_probe;
    real s_dep_probe = real(0.0f);
    const int32_t key = xnl_quantize_depth(cfg.iq_disp, d_eff, cfg.q_dstep, cfg.q_maxdepth, &s_dep_probe);
    for (size_t i = 0; i < tables.size(); ++i) {
      if (tables[i].bq_key != key) continue;
      // mod_xnl4v5.ftn90:2551: abs(z_depth - s_depth) > 0.09 and iq_disp > 1 -> invalid
      if (cfg.iq_disp > 1 && eval_detail::abs_f(sub_f(tables[i].s_depth, s_dep_probe)) > real(0.09f)) continue;
      return static_cast<int32_t>(i);
    }
    return -1;
  }

  // Locate table index by quantized depth key (returns -1 if missing).
  int32_t find_table_index(real depth) const {
    return probe_table_ctrgrid(depth);
  }

  // L0314 DECISION — Q_SEARCHGRID (iq_search != 0) is refused fail-closed on GPU/port:
  // Upstream SWAN 41.51 mod_xnl4v5.ftn90:389,5947,7518 mutates cross-point module global q_scale
  // and leaves it 0.0 in .bss on cold exact hits, violating AGENTS.md §3 (design §4.6 shared
  // mutable state across point calls -> must remain on the embedded serial SWAN CPU path).
  // Leaves *q_scale_inout bit-unchanged, sets kXnlEvUnsupported, and returns -1 unconditionally.
  int32_t search_nearest_table(real depth, const real* aspec, const real* angle, real* q_scale_inout,
                               uint32_t* events) const {
    (void)depth;
    (void)aspec;
    (void)angle;
    (void)q_scale_inout;
    if (events) *events |= kXnlEvUnsupported;
    return -1;
  }
};

}  // namespace xnl
}  // namespace phys
}  // namespace swg
