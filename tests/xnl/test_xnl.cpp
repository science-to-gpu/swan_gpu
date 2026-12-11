// Single-source CPU + CUDA verification harness for lane stage2-xnl-exact (M-S2C):
//   - IQUAD = 4  : MDIA (Hashimoto 1999) 6-component SWSNL4 + FAC4WW + FILNL3
//   - IQUAD = 8  : Piecewise-constant explicit DIA SWSNL8 + FAC4WW + FILNL3
//   - IQUAD = 51 : Deep-water XNL / WRT (IQ_QUAD=1, XC_WEBB, Q_ADDTAIL, SWINTFXNL, FILNL3)
//   - IQUAD = 52 : Deep-water XNL / WRT + WAM/HH depth scaling (IQ_QUAD=2, Q_DSCALE)
//   - IQUAD = 53 : Full finite-depth XNL / WRT (IQ_QUAD=3, IQ_DISP=2, XC_HH, multi-depth BQF)
//
// Verifies 0 BIT DIFFS (exact raw IEEE-754 bit identity) on BOTH CPU and CUDA against
// verbatim compiled oracle/build/serial/*.o outputs from xnl_ref_driver, PLUS 14/14 live mutants
// with compile-time isolation verification!
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "math/bits.h"
#include "phys/xnl/xnl_cuda.cuh"
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_mdia_exp.h"
#include "phys/xnl/xnl_tables.h"
#include "phys/xnl/xnl_types.h"

using namespace swg;
using namespace swg::phys::xnl;

namespace {

constexpr int32_t kInMagic = 0x584E4C31;
constexpr int32_t kOutMagic = 0x584E4C32;
constexpr int32_t kMdcDia = 24;
constexpr int32_t kMscDia = 21;
constexpr int32_t kPtsDia = 2;
constexpr int32_t kMdcXnl = 24;
constexpr int32_t kMscXnl = 15;
constexpr int32_t kPts51 = 3;
constexpr int32_t kPts52 = 3;
constexpr int32_t kPts53 = 5;
constexpr int32_t kNwnumb = 16;
constexpr int32_t kNcple = 8;
constexpr real kPiSwan = real(3.1415927410125732421875f);  // SWAN 41.51 PI = 3.1415927
constexpr real kGrav = real(9.81f);
constexpr real kDepMin = real(0.05f);

struct Inputs {
  std::vector<real> dia_spcsig;
  real dia_ddir = real(0.0f);
  real dia_pwtail1 = real(4.0f);
  std::vector<real> dia_ac2;     // [kPtsDia * kMdcDia * kMscDia]
  std::vector<real> dia_dep;     // [kPtsDia]
  std::vector<real> dia_kmespc;  // [kPtsDia]
  std::vector<int32_t> dia_idcmin, dia_idcmax;

  std::vector<real> wnumb_w, wnumb_d;
  std::vector<real> cple_k;  // [kNcple * 8]
  std::vector<real> cple_h;  // [kNcple]

  std::vector<real> xnl_sigma;    // [kMscXnl]
  std::vector<real> xnl_dir_rad;  // [kMdcXnl]
  real xnl_pwtail1 = real(4.0f);
  std::vector<real> xnl_ac2;      // [kPts51 * kMdcXnl * kMscXnl]
  std::vector<real> xnl_dep52;    // [kPts52]
  std::vector<real> xnl_dep53;    // [kPts53]
  std::vector<int32_t> xnl_idcmin, xnl_idcmax;
};

struct RefOutputs {
  std::vector<real> wnumb, cmpcg, xc_webb, xc_hh, dscale;
  std::vector<real> mdia4_mem, mdia4_ra, mdia4_da, mdia4_r0, mdia4_r1;
  std::vector<int32_t> snl8_wwint;
  std::vector<real> snl8_mem, snl8_ra, snl8_da, snl8_r0, snl8_r1;
  int32_t mkq = 0, maq = 0, klocus = 0;
  std::vector<int32_t> tab51_nloc, tab53_nloc;
  std::vector<real> tab51_zz, tab53_zz;
  std::vector<real> x51_xnl, x51_diag, x51_mem, x51_ra, x51_da;
  std::vector<real> x52_xnl, x52_diag, x52_mem;
  std::vector<real> x53_xnl, x53_diag, x53_mem;
};

// Build deterministic directional JONSWAP-like test spectra in SWAN (dir, sig) layout.
void fill_spectrum(int32_t mdc, int32_t msc, const real* spcsig, const real* dir_rad,
                   real fp_hz, real th0_rad, real spread_p, real scale, real swell_amp,
                   real* out_ac2) {
  for (int32_t is = 0; is < msc; ++is) {
    const real f = spcsig[is] / (real(2.0f) * kPiSwan);
    const real r = f / fp_hz;
    const real r4 = r * r * r * r;
    const real pm = std::exp(-1.25f / r4) / (r4 * r);
    const real sig_j = (f <= fp_hz) ? 0.07f : 0.09f;
    const real g_exp = std::exp(-0.5f * ((f - fp_hz) / (sig_j * fp_hz)) * ((f - fp_hz) / (sig_j * fp_hz)));
    const real ef = scale * pm * std::pow(3.3f, g_exp);
    const real f_sw = 0.095f;
    const real rs = f / f_sw;
    const real ef_sw = swell_amp * std::exp(-12.0f * (rs - 1.0f) * (rs - 1.0f));
    for (int32_t id = 0; id < mdc; ++id) {
      const real dth = dir_rad[id] - th0_rad;
      const real c = std::cos(0.5f * dth);
      const real d1 = std::pow(c * c, spread_p);
      const real dth2 = dir_rad[id] - (th0_rad + 0.9f);
      const real c2 = std::cos(0.5f * dth2);
      const real d2 = std::pow(c2 * c2, 4.0f);
      const real e2d = ef * d1 + ef_sw * d2;
      out_ac2[is * mdc + id] = e2d / spcsig[is];
    }
  }
}

Inputs build_inputs() {
  Inputs in;
  // DIA spectral grid (MDC=24, MSC=21, f=0.05..1.0 Hz)
  in.dia_spcsig.resize(kMscDia);
  const real fmin_d = 0.05f, fmax_d = 1.0f;
  const real q_d = std::pow(fmax_d / fmin_d, 1.0f / static_cast<real>(kMscDia - 1));
  for (size_t i = 0; i < static_cast<size_t>(kMscDia); ++i) {
    in.dia_spcsig[i] = real(2.0f) * kPiSwan * fmin_d * std::pow(q_d, static_cast<real>(i));
  }
  in.dia_ddir = real(2.0f) * kPiSwan / static_cast<real>(kMdcDia);
  in.dia_pwtail1 = 4.0f;
  std::vector<real> dia_dir(kMdcDia);
  for (size_t i = 0; i < static_cast<size_t>(kMdcDia); ++i) dia_dir[i] = static_cast<real>(i) * in.dia_ddir;

  in.dia_ac2.assign(static_cast<size_t>(kPtsDia * kMdcDia * kMscDia), 0.0f);
  fill_spectrum(kMdcDia, kMscDia, in.dia_spcsig.data(), dia_dir.data(), 0.14f, 0.25f, 3.0f, 0.08f, 0.02f,
                in.dia_ac2.data());
  fill_spectrum(kMdcDia, kMscDia, in.dia_spcsig.data(), dia_dir.data(), 0.18f, -0.40f, 2.0f, 0.05f, 0.015f,
                in.dia_ac2.data() + kMdcDia * kMscDia);
  in.dia_dep = {18.5f, 6.2f};
  in.dia_kmespc = {0.065f, 0.082f};
  in.dia_idcmin.assign(kMscDia, 1);
  in.dia_idcmax.assign(kMscDia, 8);

  // Service & coupling test vectors
  in.wnumb_w = {0.3f, 0.5f, 0.8f, 1.2f, 1.8f, 2.5f, 3.5f, 5.0f,
                0.4f, 0.9f, 1.5f, 2.2f, 4.0f, 6.0f, -1.0f, 1.0f};
  in.wnumb_d = {1.5f, 4.0f, 7.0f, 12.0f, 20.0f, 40.0f, 80.0f, 200.0f,
                50.0f, 15.0f, 5.0f, 2.5f, 1.0f, 0.5f, 10.0f, -2.0f};

  in.cple_k = {
      // k1x, k1y, k2x, k2y, k3x, k3y, k4x, k4y (non-degenerate quadruplets)
      0.08f, 0.00f, 0.09f, 0.04f, 0.10f, 0.01f, 0.07f, 0.03f,
      0.12f, 0.02f, 0.07f, -0.05f, 0.11f, -0.02f, 0.08f, -0.01f,
      0.05f, 0.03f, 0.06f, 0.07f, 0.04f, 0.05f, 0.07f, 0.05f,
      0.20f, -0.04f, 0.15f, 0.10f, 0.22f, 0.03f, 0.13f, 0.03f,
      0.35f, 0.10f, 0.25f, -0.15f, 0.30f, -0.02f, 0.30f, -0.03f,
      0.03f, 0.01f, 0.04f, -0.02f, 0.035f, 0.005f, 0.035f, -0.015f,
      0.60f, 0.20f, 0.50f, -0.30f, 0.55f, -0.05f, 0.55f, -0.05f,
      1.20f, 0.30f, 0.90f, -0.40f, 1.10f, 0.10f, 1.00f, -0.20f,
  };
  in.cple_h = {4.0f, 7.0f, 12.0f, 5.5f, 3.0f, 8.0f, 25.0f, 40.0f};

  // XNL spectral grid (MDC=24, MSC=15, f=0.06..0.60 Hz — matches m5_xnl_wrt* decks!)
  in.xnl_sigma.resize(kMscXnl);
  const real fmin_x = 0.06f, fmax_x = 0.60f;
  const real q_x = std::pow(fmax_x / fmin_x, 1.0f / static_cast<real>(kMscXnl - 1));
  for (size_t i = 0; i < static_cast<size_t>(kMscXnl); ++i) {
    in.xnl_sigma[i] = real(2.0f) * kPiSwan * fmin_x * std::pow(q_x, static_cast<real>(i));
  }
  in.xnl_dir_rad.resize(kMdcXnl);
  const real ddir_x = real(2.0f) * kPiSwan / static_cast<real>(kMdcXnl);
  for (size_t i = 0; i < static_cast<size_t>(kMdcXnl); ++i) {
    in.xnl_dir_rad[i] = static_cast<real>(i) * ddir_x;
  }
  in.xnl_pwtail1 = 4.0f;
  in.xnl_ac2.assign(static_cast<size_t>(kPts51 * kMdcXnl * kMscXnl), 0.0f);
  fill_spectrum(kMdcXnl, kMscXnl, in.xnl_sigma.data(), in.xnl_dir_rad.data(), 0.145f, 0.18f, 3.0f, 0.12f, 0.00f,
                in.xnl_ac2.data());
  fill_spectrum(kMdcXnl, kMscXnl, in.xnl_sigma.data(), in.xnl_dir_rad.data(), 0.165f, 0.55f, 2.0f, 0.09f, 0.04f,
                in.xnl_ac2.data() + kMdcXnl * kMscXnl);
  fill_spectrum(kMdcXnl, kMscXnl, in.xnl_sigma.data(), in.xnl_dir_rad.data(), 0.130f, 1.10f, 5.0f, 0.15f, 0.01f,
                in.xnl_ac2.data() + 2 * kMdcXnl * kMscXnl);
  in.xnl_dep52 = {4.0f, 8.5f, 60.0f};
  in.xnl_dep53 = {12.0f, 7.0f, 4.0f, 7.34f, 7.32f};
  in.xnl_idcmin.assign(kMscXnl, 1);
  in.xnl_idcmax.assign(kMscXnl, 9);
  return in;
}

template <class T>
void write_vec(std::ofstream& f, const std::vector<T>& v) {
  f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
}

template <class T>
void write_val(std::ofstream& f, const T& v) {
  f.write(reinterpret_cast<const char*>(&v), static_cast<std::streamsize>(sizeof(T)));
}

template <class T>
bool read_vec(std::ifstream& f, std::vector<T>& v, size_t n) {
  v.resize(n);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
  return static_cast<bool>(f);
}

template <class T>
bool read_val(std::ifstream& f, T& v) {
  f.read(reinterpret_cast<char*>(&v), static_cast<std::streamsize>(sizeof(T)));
  return static_cast<bool>(f);
}

bool dump_inputs(const std::string& path, const Inputs& in) {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  write_val(f, kInMagic);
  write_val(f, kMdcDia);
  write_val(f, kMscDia);
  write_val(f, kMdcXnl);
  write_val(f, kMscXnl);
  write_vec(f, in.dia_spcsig);
  write_val(f, in.dia_ddir);
  write_val(f, in.dia_pwtail1);
  write_vec(f, in.dia_ac2);
  write_vec(f, in.dia_dep);
  write_vec(f, in.dia_kmespc);
  write_vec(f, in.dia_idcmin);
  write_vec(f, in.dia_idcmax);
  write_vec(f, in.wnumb_w);
  write_vec(f, in.wnumb_d);
  write_vec(f, in.cple_k);
  write_vec(f, in.cple_h);
  write_vec(f, in.xnl_sigma);
  write_vec(f, in.xnl_dir_rad);
  write_val(f, in.xnl_pwtail1);
  write_vec(f, in.xnl_ac2);
  write_vec(f, in.xnl_dep52);
  write_vec(f, in.xnl_dep53);
  write_vec(f, in.xnl_idcmin);
  write_vec(f, in.xnl_idcmax);
  return static_cast<bool>(f);
}

bool load_ref(const std::string& path, RefOutputs& r) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  int32_t magic = 0;
  if (!read_val(f, magic) || magic != kOutMagic) return false;
  const size_t n_dia_all = static_cast<size_t>(kPtsDia * kMdcDia * kMscDia);
  const size_t n_xnl_1 = static_cast<size_t>(kMdcXnl * kMscXnl);
  bool ok = true;
  ok = ok && read_vec(f, r.wnumb, kNwnumb) && read_vec(f, r.cmpcg, kNwnumb);
  ok = ok && read_vec(f, r.xc_webb, kNcple) && read_vec(f, r.xc_hh, kNcple) && read_vec(f, r.dscale, 4);
  ok = ok && read_vec(f, r.mdia4_mem, n_dia_all) && read_vec(f, r.mdia4_ra, n_dia_all);
  ok = ok && read_vec(f, r.mdia4_da, n_dia_all) && read_vec(f, r.mdia4_r0, n_dia_all) && read_vec(f, r.mdia4_r1, n_dia_all);
  ok = ok && read_vec(f, r.snl8_wwint, 24) && read_vec(f, r.snl8_mem, n_dia_all) && read_vec(f, r.snl8_ra, n_dia_all);
  ok = ok && read_vec(f, r.snl8_da, n_dia_all) && read_vec(f, r.snl8_r0, n_dia_all) && read_vec(f, r.snl8_r1, n_dia_all);
  ok = ok && read_val(f, r.mkq) && read_val(f, r.maq) && read_val(f, r.klocus);
  const size_t nslots = static_cast<size_t>(r.mkq) * static_cast<size_t>(r.maq);
  const size_t nelems = nslots * static_cast<size_t>(r.klocus);
  ok = ok && read_vec(f, r.tab51_nloc, nslots) && read_vec(f, r.tab51_zz, nelems);
  ok = ok && read_vec(f, r.x51_xnl, kPts51 * n_xnl_1) && read_vec(f, r.x51_diag, kPts51 * n_xnl_1);
  ok = ok && read_vec(f, r.x51_mem, kPts51 * n_xnl_1) && read_vec(f, r.x51_ra, n_xnl_1) && read_vec(f, r.x51_da, n_xnl_1);
  ok = ok && read_vec(f, r.x52_xnl, kPts52 * n_xnl_1) && read_vec(f, r.x52_diag, kPts52 * n_xnl_1) && read_vec(f, r.x52_mem, kPts52 * n_xnl_1);
  ok = ok && read_vec(f, r.tab53_nloc, nslots) && read_vec(f, r.tab53_zz, nelems);
  ok = ok && read_vec(f, r.x53_xnl, kPts53 * n_xnl_1) && read_vec(f, r.x53_diag, kPts53 * n_xnl_1) && read_vec(f, r.x53_mem, kPts53 * n_xnl_1);
  return ok;
}

struct DiffStats {
  size_t diffs = 0;
  uint32_t max_ulp = 0;
  size_t first_idx = 0;
  real first_got = 0.0f, first_want = 0.0f;
};

DiffStats compare_bits(const real* got, const real* want, size_t n) {
  DiffStats ds;
  for (size_t i = 0; i < n; ++i) {
    const uint32_t ug = math::detail::f32_to_u32(got[i]);
    const uint32_t uw = math::detail::f32_to_u32(want[i]);
    if (ug != uw) {
      if (ds.diffs == 0) {
        ds.first_idx = i;
        ds.first_got = got[i];
        ds.first_want = want[i];
      }
      ++ds.diffs;
      const uint32_t ulp = (ug > uw) ? (ug - uw) : (uw - ug);
      if (ulp > ds.max_ulp) ds.max_ulp = ulp;
    }
  }
  return ds;
}

size_t compare_i32(const int32_t* got, const int32_t* want, size_t n) {
  size_t d = 0;
  for (size_t i = 0; i < n; ++i) {
    if (got[i] != want[i]) ++d;
  }
  return d;
}

// Compare active zz entries [0..nloc-1] per (kmem, amem) slot (slots with nloc <= 0 are unused in Fortran).
DiffStats compare_active_zz(const XnlTableHost& tab, const std::vector<int32_t>& ref_nloc,
                            const std::vector<real>& ref_zz) {
  DiffStats ds;
  const size_t nslots = ref_nloc.size();
  for (size_t s = 0; s < nslots; ++s) {
    const int32_t nl = ref_nloc[s];
    if (nl <= 0) continue;
    for (int32_t il = 0; il < nl; ++il) {
      const size_t idx = s * static_cast<size_t>(tab.klocus) + static_cast<size_t>(il);
      const uint32_t ug = math::detail::f32_to_u32(tab.quad_zz[idx]);
      const uint32_t uw = math::detail::f32_to_u32(ref_zz[idx]);
      if (ug != uw) {
        if (ds.diffs == 0) {
          ds.first_idx = idx;
          ds.first_got = tab.quad_zz[idx];
          ds.first_want = ref_zz[idx];
        }
        ++ds.diffs;
        const uint32_t ulp = (ug > uw) ? (ug - uw) : (uw - ug);
        if (ulp > ds.max_ulp) ds.max_ulp = ulp;
      }
    }
  }
  return ds;
}

// CPU runner for the 2-stage exact-order schedule (proves bit-identity with serial loop!).
template <bool kMutants = false>
uint32_t run_xnl_2stage_cpu(const XnlConfig& cfg, const XnlSpectralView& sp, const XnlTableView& tab,
                            const XnlPairScheduleView& sched, const real* aspec, const real* sigma,
                            const real* angle, real depth, real q_scale, real* xnl_out, real* diag_out) {
  const int32_t nkq = sp.nkq, naq = sp.naq, nbins = nkq * naq;
  std::vector<real> nspec(static_cast<size_t>(nbins), 0.0f);
  std::vector<real> cg(static_cast<size_t>(nkq), 0.0f);
  std::vector<real> dsig(static_cast<size_t>(nkq), 0.0f);
  std::vector<real> p_t13(static_cast<size_t>(sched.n_pairs), 0.0f);
  std::vector<real> p_d1(static_cast<size_t>(sched.n_pairs), 0.0f);
  std::vector<real> p_d3(static_cast<size_t>(sched.n_pairs), 0.0f);
  std::vector<uint8_t> p_act(static_cast<size_t>(sched.n_pairs), 0u);

  const real eff_depth = (cfg.iquad == 1 || cfg.iquad == 2) ? cfg.q_maxdepth : depth;
  if (eff_depth < cfg.q_mindepth) {
    for (int32_t i = 0; i < nbins; ++i) { xnl_out[i] = 0.0f; if (diag_out) diag_out[i] = 0.0f; }
    return kXnlEvDepthTooShallow;
  }
  uint32_t ev = (cfg.iquad == 1) ? kXnlEvWrt51Ran : ((cfg.iquad == 2) ? kXnlEvWrt52Ran : kXnlEvWrt53Ran);
  real qn_max = -1.0e38f;
  for (int32_t ik = 0; ik < nkq; ++ik) {
    cg[static_cast<size_t>(ik)] = xnl_z_cmpcg(sigma[ik], eff_depth, cfg.q_grav);
    for (int32_t ia = 0; ia < naq; ++ia) {
      const size_t b = static_cast<size_t>(ia * nkq + ik);
      nspec[b] = math::detail::mul_f(math::detail::div_f(aspec[b], sp.q_k[ik]), cg[static_cast<size_t>(ik)]);
      if (ik == 0 && ia == 0) qn_max = nspec[b];
      else if (nspec[b] > qn_max) qn_max = nspec[b];
    }
  }
  for (int32_t p = 0; p < sched.n_pairs; ++p) {
    xnl_eval_pair_stage1<kMutants>(cfg, sp, tab, sched, nspec.data(), qn_max, q_scale, p,
                                   p_t13.data(), p_d1.data(), p_d3.data(), p_act.data(), &ev);
  }
  for (int32_t b = 0; b < nbins; ++b) {
    xnl_reduce_bin_stage2<kMutants>(cfg, sp, sched, cg.data(), p_t13.data(), p_d1.data(), p_d3.data(),
                                    p_act.data(), b, xnl_out, diag_out);
  }
  if (cfg.iq_tail == 1) {
    xnl_q_addtail<kMutants>(xnl_out, diag_out, sp.q_sig, nkq, naq, cfg.ff_tail, cfg.qf_tail, &ev, cfg.mutant);
  }
  if (cfg.iq_dscale == 1) {
    const real df = xnl_q_dscale<kMutants>(aspec, sigma, angle, nkq, naq, depth, cfg.q_grav,
                                           dsig.data(), &ev, cfg.mutant);
    for (int32_t i = 0; i < nbins; ++i) xnl_out[i] = math::detail::mul_f(xnl_out[i], df);
  }
  return ev;
}

struct FailedNumeric {
  std::string name;
  size_t diffs = 0;
  uint32_t max_ulp = 0;
};

struct CheckLog {
  int32_t passed = 0;
  int32_t failed = 0;
  int32_t numeric_failed = 0;
  size_t total_numeric_bit_diffs = 0;
  std::vector<FailedNumeric> failed_numeric_details;

  void check_f32(const char* name, const real* got, const real* want, size_t n) {
    const DiffStats ds = compare_bits(got, want, n);
    if (ds.diffs == 0) {
      ++passed;
      std::printf("[PASS] %s (%zu f32, 0 bit diffs)\n", name, n);
    } else {
      ++failed;
      ++numeric_failed;
      total_numeric_bit_diffs += ds.diffs;
      failed_numeric_details.push_back({name, ds.diffs, ds.max_ulp});
      std::printf("[FAIL] %s (%zu/%zu bit diffs, max_ulp=%u, first[%zu] got=%.9g want=%.9g)\n",
                  name, ds.diffs, n, ds.max_ulp, ds.first_idx,
                  static_cast<double>(ds.first_got), static_cast<double>(ds.first_want));
    }
  }

  void check_i32(const char* name, const int32_t* got, const int32_t* want, size_t n) {
    const size_t d = compare_i32(got, want, n);
    if (d == 0) {
      ++passed;
      std::printf("[PASS] %s (%zu i32, 0 diffs)\n", name, n);
    } else {
      ++failed;
      ++numeric_failed;
      total_numeric_bit_diffs += d;
      failed_numeric_details.push_back({name, d, 0u});
      std::printf("[FAIL] %s (%zu/%zu i32 diffs)\n", name, d, n);
    }
  }

  void check_bool(const char* name, bool cond, const char* detail = "") {
    if (cond) {
      ++passed;
      std::printf("[PASS] %s %s\n", name, detail);
    } else {
      ++failed;
      std::printf("[FAIL] %s %s\n", name, detail);
    }
  }
};

#if defined(__CUDACC__)
#define CUDA_CHECK(call)                                                                     \
  do {                                                                                       \
    cudaError_t err__ = (call);                                                              \
    if (err__ != cudaSuccess) {                                                              \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
      std::exit(99);                                                                         \
    }                                                                                        \
  } while (0)
#endif

}  // namespace

int main(int argc, char** argv) {
  std::string dump_path, ref_path, json_path;
  bool self_test = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dump-inputs") == 0 && i + 1 < argc) dump_path = argv[++i];
    else if (std::strcmp(argv[i], "--fortran-ref") == 0 && i + 1 < argc) ref_path = argv[++i];
    else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    else if (std::strcmp(argv[i], "--self-test") == 0) self_test = true;
  }

  const Inputs in = build_inputs();
  if (!dump_path.empty()) {
    if (!dump_inputs(dump_path, in)) {
      std::fprintf(stderr, "[FAIL] Could not write inputs to %s\n", dump_path.c_str());
      return 2;
    }
    std::printf("[PASS] Wrote inputs to %s\n", dump_path.c_str());
    if (ref_path.empty() && !self_test) return 0;
  }

  if (self_test) {
    // Standalone CTest smoke check (no external ref_outputs.bin required): verifies table build,
    // 2-stage == serial exact bit identity, MDIA4/SWSNL8 execution, and fail-closed guards.
    CheckLog slog;
    SerialXnlLane sl;
    const size_t n_xnl_1 = static_cast<size_t>(kMdcXnl * kMscXnl);
    const real dird0 = math::detail::div_f(math::detail::mul_f(in.xnl_dir_rad[0], real(180.0f)), kPiSwan);
    const real dird_last = math::detail::div_f(math::detail::mul_f(in.xnl_dir_rad[kMdcXnl - 1], real(180.0f)), kPiSwan);
    XnlConfig cfg51 = xnl_make_config(1, 3, kGrav, -in.xnl_pwtail1, kDepMin, dird0, dird_last, kPiSwan);
    XnlDatabase db51;
    const real dep51[1] = {50.0f};
    slog.check_bool("self_iquad51_db_init", db51.init<false>(cfg51, in.xnl_sigma.data(), kMscXnl, kMdcXnl, dep51, 1));
    std::vector<real> aq(n_xnl_1), nsp(n_xnl_1), cg(kMscXnl), ds(kMscXnl);
    xnl_transpose_swan_to_xnl(in.xnl_ac2.data(), aq.data(), kMdcXnl, kMscXnl);
    std::vector<real> x_ser(n_xnl_1), d_ser(n_xnl_1), x_2s(n_xnl_1), d_2s(n_xnl_1);
    xnl_main_point_serial<false>(cfg51, db51.grid_specs[0].view, db51.tables[0].view(),
                                 aq.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(), 50.0f, 1.0f,
                                 nsp.data(), cg.data(), ds.data(), x_ser.data(), d_ser.data());
    run_xnl_2stage_cpu<false>(cfg51, db51.grid_specs[0].view, db51.tables[0].view(), db51.schedules[0].view(),
                              aq.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(), 50.0f, 1.0f,
                              x_2s.data(), d_2s.data());
    slog.check_f32("self_iquad51_2stage_vs_serial_xnl", x_2s.data(), x_ser.data(), n_xnl_1);
    slog.check_f32("self_iquad51_2stage_vs_serial_diag", d_2s.data(), d_ser.data(), n_xnl_1);
    Dia4Table mdia_tab = mdia4_build_default(in.dia_spcsig.data(), kMscDia, kMdcDia, in.dia_ddir, kGrav,
                                             in.dia_pwtail1, 5.5f, 0.833f, -1.25f, kPiSwan);
    std::vector<real> dscr(static_cast<size_t>(mdia4_max_scratch_reals(mdia_tab.comps.data(), static_cast<int32_t>(mdia_tab.comps.size()), kMdcDia)), 0.0f);
    std::vector<real> dm4(static_cast<size_t>(kMdcDia * kMscDia), 0.0f);
    const Ac2FlatView av{in.dia_ac2.data(), kMdcDia};
    const uint32_t ev4 = swsnl4_mdia_point<SerialXnlLane, false>(sl, mdia_tab.comps.data(), mdia_tab.af11_pool.data(),
                                                                 static_cast<int32_t>(mdia_tab.comps.size()), kMdcDia, kMscDia, av,
                                                                 in.dia_spcsig.data(), in.dia_dep[0], in.dia_kmespc[0], dscr.data(), dm4.data());
    slog.check_bool("self_mdia4_ran", ev4 == kXnlEvMdia4Ran);
    std::printf("XNL_self SUMMARY: passed=%d failed=%d\n", slog.passed, slog.failed);
    return slog.failed == 0 ? 0 : 1;
  }

  if (ref_path.empty()) {
    std::fprintf(stderr, "Usage: %s [--dump-inputs in.bin] [--self-test] --fortran-ref ref.bin [--json out.json]\n", argv[0]);
    return 2;
  }

  RefOutputs ref;
  if (!load_ref(ref_path, ref)) {
    std::fprintf(stderr, "[FAIL] Could not load verbatim Fortran ref %s\n", ref_path.c_str());
    return 2;
  }

  CheckLog log;
  SerialXnlLane serial_lane;

  // =========================================================================
  // 1. Service & Coupling routines vs verbatim serv_xnl4v5.o & mod_xnl4v5.o
  // =========================================================================
  std::vector<real> got_wnumb(kNwnumb), got_cmpcg(kNwnumb);
  for (size_t i = 0; i < static_cast<size_t>(kNwnumb); ++i) {
    got_wnumb[i] = xnl_z_wnumb(in.wnumb_w[i], in.wnumb_d[i], kGrav);
    got_cmpcg[i] = xnl_z_cmpcg(in.wnumb_w[i], in.wnumb_d[i], kGrav);
  }
  log.check_f32("cpu_z_wnumb_vs_o", got_wnumb.data(), ref.wnumb.data(), kNwnumb);
  log.check_f32("cpu_z_cmpcg_vs_o", got_cmpcg.data(), ref.cmpcg.data(), kNwnumb);

  std::vector<real> got_webb(kNcple), got_hh(kNcple);
  for (size_t i = 0; i < static_cast<size_t>(kNcple); ++i) {
    const real* kv = in.cple_k.data() + i * 8;
    got_webb[i] = tab_detail::xnl_xc_webb<false>(kv[0], kv[1], kv[2], kv[3], kv[4], kv[5], kv[6], kv[7], kGrav);
    got_hh[i] = tab_detail::xnl_xc_hh<false>(kv[0], kv[1], kv[2], kv[3], kv[4], kv[5], in.cple_h[i]);
  }
  log.check_f32("cpu_xc_webb_vs_o", got_webb.data(), ref.xc_webb.data(), kNcple);
  log.check_f32("cpu_xc_hh_vs_o", got_hh.data(), ref.xc_hh.data(), kNcple);

  // Q_DSCALE (3 depths + zero-energy)
  const size_t n_xnl_1 = static_cast<size_t>(kMdcXnl * kMscXnl);
  std::vector<real> aquad0(n_xnl_1), aquad_zero(n_xnl_1, 0.0f), dsig_tmp(kMscXnl);
  xnl_transpose_swan_to_xnl(in.xnl_ac2.data(), aquad0.data(), kMdcXnl, kMscXnl);
  std::vector<real> got_dscale(4);
  uint32_t ev_ds = 0u;
  got_dscale[0] = xnl_q_dscale<false>(aquad0.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(),
                                      kMscXnl, kMdcXnl, in.xnl_dep52[0], kGrav, dsig_tmp.data(), &ev_ds);
  got_dscale[1] = xnl_q_dscale<false>(aquad0.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(),
                                      kMscXnl, kMdcXnl, in.xnl_dep52[1], kGrav, dsig_tmp.data(), &ev_ds);
  got_dscale[2] = xnl_q_dscale<false>(aquad0.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(),
                                      kMscXnl, kMdcXnl, in.xnl_dep52[2], kGrav, dsig_tmp.data(), &ev_ds);
  got_dscale[3] = xnl_q_dscale<false>(aquad_zero.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(),
                                      kMscXnl, kMdcXnl, in.xnl_dep52[0], kGrav, dsig_tmp.data(), &ev_ds);
  log.check_f32("cpu_q_dscale_vs_o", got_dscale.data(), ref.dscale.data(), 4);
  log.check_bool("cpu_q_dscale_zero_event", (ev_ds & kXnlEvDscaleZeroE) != 0u);

  // =========================================================================
  // 2. IQUAD = 4 (MDIA 6-component SWSNL4 + FAC4WW + FILNL3)
  // =========================================================================
  Dia4Table mdia_tab = mdia4_build_default(in.dia_spcsig.data(), kMscDia, kMdcDia, in.dia_ddir, kGrav,
                                           in.dia_pwtail1, 5.5f, 0.833f, -1.25f, kPiSwan);
  const int64_t mdia_scr_sz = mdia4_max_scratch_reals(mdia_tab.comps.data(), static_cast<int32_t>(mdia_tab.comps.size()), kMdcDia);
  std::vector<real> dia_scr(static_cast<size_t>(mdia_scr_sz), 0.0f);
  const size_t n_dia_1 = static_cast<size_t>(kMdcDia * kMscDia);
  std::vector<real> got_m4_mem(kPtsDia * n_dia_1, 0.0f);
  std::vector<real> got_m4_ra(kPtsDia * n_dia_1, 0.0f), got_m4_da(kPtsDia * n_dia_1, 0.0f);
  std::vector<real> got_m4_r0(kPtsDia * n_dia_1, 0.0f), got_m4_r1(kPtsDia * n_dia_1, 0.0f);

  for (int32_t pt = 0; pt < kPtsDia; ++pt) {
    const real* ac2p = in.dia_ac2.data() + static_cast<size_t>(pt) * n_dia_1;
    const Ac2FlatView ac2_at{ac2p, kMdcDia};
    const uint32_t ev = swsnl4_mdia_point<SerialXnlLane, false>(
        serial_lane, mdia_tab.comps.data(), mdia_tab.af11_pool.data(), static_cast<int32_t>(mdia_tab.comps.size()),
        kMdcDia, kMscDia, ac2_at, in.dia_spcsig.data(), in.dia_dep[static_cast<size_t>(pt)], in.dia_kmespc[static_cast<size_t>(pt)],
        dia_scr.data(), got_m4_mem.data() + static_cast<size_t>(pt) * n_dia_1);
    log.check_bool(pt == 0 ? "cpu_mdia4_ev_pt0" : "cpu_mdia4_ev_pt1", ev == kXnlEvMdia4Ran);
    xnl_filnl3_point<SerialXnlLane, false>(
        serial_lane, kMdcDia, kMscDia, in.dia_idcmin.data(), in.dia_idcmax.data(),
        ac2p, got_m4_mem.data() + static_cast<size_t>(pt) * n_dia_1,
        got_m4_ra.data() + static_cast<size_t>(pt) * n_dia_1,
        got_m4_da.data() + static_cast<size_t>(pt) * n_dia_1,
        got_m4_r0.data() + static_cast<size_t>(pt) * n_dia_1,
        got_m4_r1.data() + static_cast<size_t>(pt) * n_dia_1);
  }
  log.check_f32("cpu_iquad4_mdia_memnl4_vs_o", got_m4_mem.data(), ref.mdia4_mem.data(), kPtsDia * n_dia_1);
  log.check_f32("cpu_iquad4_filnl3_imatra_vs_o", got_m4_ra.data(), ref.mdia4_ra.data(), kPtsDia * n_dia_1);
  log.check_f32("cpu_iquad4_filnl3_imatda_vs_o", got_m4_da.data(), ref.mdia4_da.data(), kPtsDia * n_dia_1);
  log.check_f32("cpu_iquad4_filnl3_redc0_vs_o", got_m4_r0.data(), ref.mdia4_r0.data(), kPtsDia * n_dia_1);
  log.check_f32("cpu_iquad4_filnl3_redc1_vs_o", got_m4_r1.data(), ref.mdia4_r1.data(), kPtsDia * n_dia_1);

  // =========================================================================
  // 3. IQUAD = 8 (SWSNL8 piecewise-constant explicit DIA + FAC4WW + FILNL3)
  // =========================================================================
  std::vector<real> snl8_af11;
  Dia4Comp snl8_comp = fac4ww_build_one(in.dia_spcsig.data(), kMscDia, kMdcDia, in.dia_ddir, kGrav,
                                        in.dia_pwtail1, 0.25f, 3.0e7f, 0.0f, 0.0f,
                                        5.5f, 0.833f, -1.25f, kPiSwan, snl8_af11);
  const int32_t snl8_mx = snl8_comp.idm1 > snl8_comp.idp1 ? snl8_comp.idm1 : snl8_comp.idp1;
  const int32_t got_wwint[24] = {
      snl8_comp.idp, snl8_comp.idp1, snl8_comp.idm, snl8_comp.idm1,
      snl8_comp.isp, snl8_comp.isp1, snl8_comp.ism, snl8_comp.ism1,
      snl8_comp.islow, snl8_comp.ishgh, snl8_comp.isclw, snl8_comp.ischg,
      1 - snl8_mx, kMdcDia + snl8_mx, snl8_comp.msc4mi, snl8_comp.msc4ma,
      snl8_comp.mdc4mi, snl8_comp.mdc4ma, snl8_comp.msc4ma - snl8_comp.msc4mi + 1,
      snl8_comp.mdc4ma - snl8_comp.mdc4mi + 1,
      snl8_comp.idpp, snl8_comp.idmm, snl8_comp.ispp, snl8_comp.ismm,
  };
  log.check_i32("cpu_iquad8_fac4ww_wwint_vs_o", got_wwint, ref.snl8_wwint.data(), 24);

  const int64_t snl8_scr_sz = dia48_scratch_reals(snl8_comp, kMdcDia);
  std::vector<real> snl8_scr(static_cast<size_t>(snl8_scr_sz), 0.0f);
  std::vector<real> got_s8_mem(kPtsDia * n_dia_1, 0.0f);
  std::vector<real> got_s8_ra(kPtsDia * n_dia_1, 0.0f), got_s8_da(kPtsDia * n_dia_1, 0.0f);
  std::vector<real> got_s8_r0(kPtsDia * n_dia_1, 0.0f), got_s8_r1(kPtsDia * n_dia_1, 0.0f);
  for (int32_t pt = 0; pt < kPtsDia; ++pt) {
    const real* ac2p = in.dia_ac2.data() + static_cast<size_t>(pt) * n_dia_1;
    const Ac2FlatView ac2_at{ac2p, kMdcDia};
    const uint32_t ev = swsnl8_compute_memnl4<SerialXnlLane, false>(
        serial_lane, snl8_comp, kMdcDia, kMscDia, ac2_at, in.dia_spcsig.data(), snl8_af11.data(),
        in.dia_dep[static_cast<size_t>(pt)], in.dia_kmespc[static_cast<size_t>(pt)], snl8_scr.data(),
        got_s8_mem.data() + static_cast<size_t>(pt) * n_dia_1);
    log.check_bool(pt == 0 ? "cpu_snl8_ev_pt0" : "cpu_snl8_ev_pt1", ev == kXnlEvSnl8Ran);
    xnl_filnl3_point<SerialXnlLane, false>(
        serial_lane, kMdcDia, kMscDia, in.dia_idcmin.data(), in.dia_idcmax.data(),
        ac2p, got_s8_mem.data() + static_cast<size_t>(pt) * n_dia_1,
        got_s8_ra.data() + static_cast<size_t>(pt) * n_dia_1,
        got_s8_da.data() + static_cast<size_t>(pt) * n_dia_1,
        got_s8_r0.data() + static_cast<size_t>(pt) * n_dia_1,
        got_s8_r1.data() + static_cast<size_t>(pt) * n_dia_1);
  }
  log.check_f32("cpu_iquad8_snl8_memnl4_vs_o", got_s8_mem.data(), ref.snl8_mem.data(), kPtsDia * n_dia_1);
  log.check_f32("cpu_iquad8_filnl3_imatra_vs_o", got_s8_ra.data(), ref.snl8_ra.data(), kPtsDia * n_dia_1);
  log.check_f32("cpu_iquad8_filnl3_imatda_vs_o", got_s8_da.data(), ref.snl8_da.data(), kPtsDia * n_dia_1);
  log.check_f32("cpu_iquad8_filnl3_redc0_vs_o", got_s8_r0.data(), ref.snl8_r0.data(), kPtsDia * n_dia_1);
  log.check_f32("cpu_iquad8_filnl3_redc1_vs_o", got_s8_r1.data(), ref.snl8_r1.data(), kPtsDia * n_dia_1);

  // =========================================================================
  // 4. IQUAD = 51 (Deep-water XNL / WRT: table + serial + 2-stage CPU + FILNL3)
  // =========================================================================
  const real dird0 = math::detail::div_f(math::detail::mul_f(in.xnl_dir_rad[0], real(180.0f)), kPiSwan);
  const real dird_last = math::detail::div_f(math::detail::mul_f(in.xnl_dir_rad[kMdcXnl - 1], real(180.0f)), kPiSwan);
  XnlConfig cfg51 = xnl_make_config(1, 3, kGrav, -in.xnl_pwtail1, kDepMin, dird0, dird_last, kPiSwan);
  XnlDatabase db51;
  const real dep51_arr[1] = {50.0f};
  log.check_bool("cpu_iquad51_db_init", db51.init<false>(cfg51, in.xnl_sigma.data(), kMscXnl, kMdcXnl, dep51_arr, 1));
  log.check_i32("cpu_iquad51_table_nloc_vs_o", db51.tables[0].quad_nloc.data(), ref.tab51_nloc.data(), ref.tab51_nloc.size());
  {
    const DiffStats zds = compare_active_zz(db51.tables[0], ref.tab51_nloc, ref.tab51_zz);
    log.check_bool("cpu_iquad51_table_zz_vs_o", zds.diffs == 0,
                   zds.diffs == 0 ? "(0 bit diffs across all active loci)" : "(DIFF)");
  }

  std::vector<real> got_51_xnl(kPts51 * n_xnl_1), got_51_diag(kPts51 * n_xnl_1), got_51_mem(kPts51 * n_xnl_1);
  std::vector<real> got_51_xnl_2s(kPts51 * n_xnl_1), got_51_diag_2s(kPts51 * n_xnl_1);
  std::vector<real> nsp_scr(n_xnl_1), cg_scr(kMscXnl);
  for (int32_t pt = 0; pt < kPts51; ++pt) {
    std::vector<real> aq(n_xnl_1);
    xnl_transpose_swan_to_xnl(in.xnl_ac2.data() + static_cast<size_t>(pt) * n_xnl_1, aq.data(), kMdcXnl, kMscXnl);
    xnl_main_point_serial<false>(cfg51, db51.grid_specs[0].view, db51.tables[0].view(),
                                 aq.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(), 50.0f, 1.0f,
                                 nsp_scr.data(), cg_scr.data(), dsig_tmp.data(),
                                 got_51_xnl.data() + static_cast<size_t>(pt) * n_xnl_1,
                                 got_51_diag.data() + static_cast<size_t>(pt) * n_xnl_1);
    xnl_transpose_xnl_to_swan(got_51_xnl.data() + static_cast<size_t>(pt) * n_xnl_1,
                              got_51_mem.data() + static_cast<size_t>(pt) * n_xnl_1, kMdcXnl, kMscXnl);
    run_xnl_2stage_cpu<false>(cfg51, db51.grid_specs[0].view, db51.tables[0].view(), db51.schedules[0].view(),
                              aq.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(), 50.0f, 1.0f,
                              got_51_xnl_2s.data() + static_cast<size_t>(pt) * n_xnl_1,
                              got_51_diag_2s.data() + static_cast<size_t>(pt) * n_xnl_1);
  }
  log.check_f32("cpu_iquad51_serial_xnl_vs_o", got_51_xnl.data(), ref.x51_xnl.data(), kPts51 * n_xnl_1);
  log.check_f32("cpu_iquad51_serial_diag_vs_o", got_51_diag.data(), ref.x51_diag.data(), kPts51 * n_xnl_1);
  log.check_f32("cpu_iquad51_swintfxnl_mem_vs_o", got_51_mem.data(), ref.x51_mem.data(), kPts51 * n_xnl_1);
  log.check_f32("cpu_iquad51_2stage_xnl_vs_o", got_51_xnl_2s.data(), ref.x51_xnl.data(), kPts51 * n_xnl_1);
  log.check_f32("cpu_iquad51_2stage_diag_vs_o", got_51_diag_2s.data(), ref.x51_diag.data(), kPts51 * n_xnl_1);

  std::vector<real> got_51_ra(n_xnl_1, 0.0f), got_51_da(n_xnl_1, 0.0f);
  xnl_filnl3_point<SerialXnlLane, false>(serial_lane, kMdcXnl, kMscXnl, in.xnl_idcmin.data(), in.xnl_idcmax.data(),
                                         in.xnl_ac2.data(), got_51_mem.data(), got_51_ra.data(), got_51_da.data());
  log.check_f32("cpu_iquad51_filnl3_imatra_vs_o", got_51_ra.data(), ref.x51_ra.data(), n_xnl_1);
  log.check_f32("cpu_iquad51_filnl3_imatda_vs_o", got_51_da.data(), ref.x51_da.data(), n_xnl_1);

  // =========================================================================
  // 5. IQUAD = 52 (Deep-water XNL / WRT + WAM/HH Q_DSCALE across 3 depths)
  // =========================================================================
  XnlConfig cfg52 = xnl_make_config(2, 3, kGrav, -in.xnl_pwtail1, kDepMin, dird0, dird_last, kPiSwan);
  XnlDatabase db52;
  log.check_bool("cpu_iquad52_db_init", db52.init<false>(cfg52, in.xnl_sigma.data(), kMscXnl, kMdcXnl, in.xnl_dep52.data(), 1));
  std::vector<real> got_52_xnl(kPts52 * n_xnl_1), got_52_diag(kPts52 * n_xnl_1), got_52_mem(kPts52 * n_xnl_1);
  for (int32_t pt = 0; pt < kPts52; ++pt) {
    std::vector<real> aq(n_xnl_1);
    xnl_transpose_swan_to_xnl(in.xnl_ac2.data() + static_cast<size_t>(pt) * n_xnl_1, aq.data(), kMdcXnl, kMscXnl);
    xnl_main_point_serial<false>(cfg52, db52.grid_specs[0].view, db52.tables[0].view(),
                                 aq.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(), in.xnl_dep52[static_cast<size_t>(pt)], 1.0f,
                                 nsp_scr.data(), cg_scr.data(), dsig_tmp.data(),
                                 got_52_xnl.data() + static_cast<size_t>(pt) * n_xnl_1,
                                 got_52_diag.data() + static_cast<size_t>(pt) * n_xnl_1);
    xnl_transpose_xnl_to_swan(got_52_xnl.data() + static_cast<size_t>(pt) * n_xnl_1,
                              got_52_mem.data() + static_cast<size_t>(pt) * n_xnl_1, kMdcXnl, kMscXnl);
  }
  log.check_f32("cpu_iquad52_xnl_vs_o", got_52_xnl.data(), ref.x52_xnl.data(), kPts52 * n_xnl_1);
  log.check_f32("cpu_iquad52_diag_vs_o", got_52_diag.data(), ref.x52_diag.data(), kPts52 * n_xnl_1);
  log.check_f32("cpu_iquad52_swintfxnl_mem_vs_o", got_52_mem.data(), ref.x52_mem.data(), kPts52 * n_xnl_1);

  // =========================================================================
  // 6. IQUAD = 53 (Full finite-depth XNL / WRT: XC_HH, multi-depth + 7.34/7.32!)
  // =========================================================================
  XnlConfig cfg53 = xnl_make_config(3, 3, kGrav, -in.xnl_pwtail1, kDepMin, dird0, dird_last, kPiSwan);
  XnlDatabase db53;
  log.check_bool("cpu_iquad53_db_init", db53.init<false>(cfg53, in.xnl_sigma.data(), kMscXnl, kMdcXnl, in.xnl_dep53.data(), kPts53));
  log.check_bool("cpu_iquad53_4_unique_depths", db53.tables.size() == 4, "(12.0, 7.0, 4.0, 7.3)");
  const int32_t idx_7m = db53.find_table_index(7.0f);
  log.check_bool("cpu_iquad53_find_7m", idx_7m >= 0);
  const size_t idx_7m_u = static_cast<size_t>(idx_7m);
  log.check_i32("cpu_iquad53_7m_table_nloc_vs_o", db53.tables[idx_7m_u].quad_nloc.data(), ref.tab53_nloc.data(), ref.tab53_nloc.size());
  {
    const DiffStats zds = compare_active_zz(db53.tables[idx_7m_u], ref.tab53_nloc, ref.tab53_zz);
    log.check_bool("cpu_iquad53_7m_table_zz_vs_o", zds.diffs == 0,
                   zds.diffs == 0 ? "(0 bit diffs across all active finite-depth loci)" : "(DIFF)");
  }

  std::vector<real> got_53_xnl(kPts53 * n_xnl_1), got_53_diag(kPts53 * n_xnl_1), got_53_mem(kPts53 * n_xnl_1);
  for (int32_t pt = 0; pt < kPts53; ++pt) {
    const int32_t spec_i = pt % kPts51;
    std::vector<real> aq(n_xnl_1);
    xnl_transpose_swan_to_xnl(in.xnl_ac2.data() + static_cast<size_t>(spec_i) * n_xnl_1, aq.data(), kMdcXnl, kMscXnl);
    const real d_pt = in.xnl_dep53[static_cast<size_t>(pt)];
    const size_t tidx = static_cast<size_t>(db53.find_table_index(d_pt));
    XnlSpectralHost sp_pt;
    sp_pt.build(cfg53, kMscXnl, kMdcXnl, in.xnl_sigma[0], in.xnl_sigma[kMscXnl - 1], d_pt);
    xnl_main_point_serial<false>(cfg53, sp_pt.view, db53.tables[tidx].view(),
                                 aq.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(), d_pt, 1.0f,
                                 nsp_scr.data(), cg_scr.data(), dsig_tmp.data(),
                                 got_53_xnl.data() + static_cast<size_t>(pt) * n_xnl_1,
                                 got_53_diag.data() + static_cast<size_t>(pt) * n_xnl_1);
    xnl_transpose_xnl_to_swan(got_53_xnl.data() + static_cast<size_t>(pt) * n_xnl_1,
                              got_53_mem.data() + static_cast<size_t>(pt) * n_xnl_1, kMdcXnl, kMscXnl);
  }
  log.check_f32("cpu_iquad53_xnl_vs_o", got_53_xnl.data(), ref.x53_xnl.data(), kPts53 * n_xnl_1);
  log.check_f32("cpu_iquad53_diag_vs_o", got_53_diag.data(), ref.x53_diag.data(), kPts53 * n_xnl_1);
  log.check_f32("cpu_iquad53_swintfxnl_mem_vs_o", got_53_mem.data(), ref.x53_mem.data(), kPts53 * n_xnl_1);

  // Guard checks: depth < DEPMIN fail-closed + unsupported iquad + Q_SEARCHGRID nearest lookup
  {
    std::vector<real> x_sh(n_xnl_1, 1.0f), d_sh(n_xnl_1, 1.0f);
    const uint32_t ev_sh = xnl_main_point_serial<false>(
        cfg53, db53.grid_specs[0].view, db53.tables[0].view(), aquad0.data(), in.xnl_sigma.data(),
        in.xnl_dir_rad.data(), 0.01f, 1.0f, nsp_scr.data(), cg_scr.data(), dsig_tmp.data(), x_sh.data(), d_sh.data());
    bool all_zero = true;
    for (real v : x_sh) if (v != 0.0f) all_zero = false;
    log.check_bool("cpu_guard_depth_too_shallow", (ev_sh == kXnlEvDepthTooShallow) && all_zero);

    XnlConfig cfg_bad = cfg51;
    cfg_bad.iquad = 99;
    std::vector<real> x_sent(n_xnl_1, -7.25f), d_sent(n_xnl_1, 3.75f);
    const std::vector<real> x_sent_ref = x_sent, d_sent_ref = d_sent;
    const uint32_t ev_bad = xnl_main_point_serial<false>(
        cfg_bad, db51.grid_specs[0].view, db51.tables[0].view(), aquad0.data(), in.xnl_sigma.data(),
        in.xnl_dir_rad.data(), 50.0f, 1.0f, nsp_scr.data(), cg_scr.data(), dsig_tmp.data(),
        x_sent.data(), d_sent.data());
    log.check_bool("cpu_guard_unsupported_iquad",
                   ev_bad == kXnlEvUnsupported &&
                       compare_bits(x_sent.data(), x_sent_ref.data(), n_xnl_1).diffs == 0 &&
                       compare_bits(d_sent.data(), d_sent_ref.data(), n_xnl_1).diffs == 0);
  }

  // 6b. L0314 Fail-closed iq_search != 0 refusal across EVERY CPU/host callable entry!
  //     Verifies iq_search in {1, -1, 2} returns error/false + kXnlEvUnsupported with ALL
  //     caller sentinel outputs bit-unchanged.
  {
    const real kSentX = -12.375f, kSentD = 9.625f, kSentQsc = 1.31043756f;
    const std::vector<real> x_sent_ref(n_xnl_1, kSentX), d_sent_ref(n_xnl_1, kSentD);
    for (int32_t bad_search : {1, -1, 2}) {
      XnlConfig cfg_sg = cfg53;
      cfg_sg.iq_search = bad_search;

      // (1) XnlDatabase::init refuses fail-closed & leaves database empty
      XnlDatabase db_refuse;
      uint32_t ev_db = 0u;
      const bool init_ok = db_refuse.init<false>(cfg_sg, in.xnl_sigma.data(), kMscXnl, kMdcXnl,
                                                 in.xnl_dep53.data(), kPts53, false, &ev_db);
      char name_buf[96];
      std::snprintf(name_buf, sizeof(name_buf), "cpu_refuse_iq_search_%d_db_init", bad_search);
      log.check_bool(name_buf, !init_ok && ev_db == kXnlEvUnsupported && db_refuse.tables.empty() &&
                                   db_refuse.grid_specs.empty() && db_refuse.schedules.empty());

      // (2) XnlSpectralHost::build, xnl_build_table, xnl_build_pair_schedule refuse fail-closed
      XnlSpectralHost sp_refuse;
      const bool sp_ok = sp_refuse.build(cfg_sg, kMscXnl, kMdcXnl, in.xnl_sigma[0], in.xnl_sigma[kMscXnl - 1], 7.3f);
      XnlTableHost tab_refuse;
      tab_refuse.bq_key = 777;
      const bool tab_ok = xnl_build_table<false>(cfg_sg, db53.grid_specs[0].view, 73, 7.3f, tab_refuse);
      const XnlPairScheduleHost sch_refuse = xnl_build_pair_schedule(cfg_sg, db53.grid_specs[0].view, db53.tables[0].view());
      std::snprintf(name_buf, sizeof(name_buf), "cpu_refuse_iq_search_%d_builders", bad_search);
      log.check_bool(name_buf, !sp_ok && sp_refuse.q_k.empty() && !tab_ok && tab_refuse.bq_key == 777 &&
                                   tab_refuse.quad_zz.empty() && sch_refuse.n_pairs == 0 && sch_refuse.n_updates == 0);

      // (3) XnlDatabase::search_nearest_table unconditionally refuses fail-closed leaving q_scale untouched
      real qsc_sent = kSentQsc;
      uint32_t ev_sg = 0u;
      const int32_t sg_idx = db53.search_nearest_table(7.24995f, aquad0.data(), in.xnl_dir_rad.data(), &qsc_sent, &ev_sg);
      std::snprintf(name_buf, sizeof(name_buf), "cpu_refuse_iq_search_%d_search_nearest", bad_search);
      log.check_bool(name_buf, sg_idx == -1 && ev_sg == kXnlEvUnsupported &&
                                   math::detail::f32_to_u32(qsc_sent) == math::detail::f32_to_u32(kSentQsc));

      // (4) xnl_main_point_serial refuses fail-closed leaving sentinel output buffers bit-identical
      std::vector<real> x_buf = x_sent_ref, d_buf = d_sent_ref;
      const uint32_t ev_ser = xnl_main_point_serial<false>(
          cfg_sg, db53.grid_specs[0].view, db53.tables[0].view(), aquad0.data(), in.xnl_sigma.data(),
          in.xnl_dir_rad.data(), 7.24995f, 1.0f, nsp_scr.data(), cg_scr.data(), dsig_tmp.data(),
          x_buf.data(), d_buf.data());
      std::snprintf(name_buf, sizeof(name_buf), "cpu_refuse_iq_search_%d_serial_eval", bad_search);
      log.check_bool(name_buf, ev_ser == kXnlEvUnsupported &&
                                   compare_bits(x_buf.data(), x_sent_ref.data(), n_xnl_1).diffs == 0 &&
                                   compare_bits(d_buf.data(), d_sent_ref.data(), n_xnl_1).diffs == 0);

      // (5) Low-level stage1 / stage2 / t13v4_pair entries refuse fail-closed leaving sentinels bit-identical
      real t13_s = kSentX, d1_s = kSentD, d3_s = kSentQsc;
      uint32_t ev_p = 0u, ev_s1 = 0u;
      xnl_t13v4_pair(cfg_sg, db53.grid_specs[0].view, db53.tables[0].view(), aquad0.data(),
                     1, 1, 2, 2, &t13_s, &d1_s, &d3_s, &ev_p);
      real pt13_s = kSentX, pd1_s = kSentD, pd3_s = kSentQsc;
      uint8_t pact_s = 0x5Au;
      xnl_eval_pair_stage1<false>(cfg_sg, db53.grid_specs[0].view, db53.tables[0].view(),
                                  db53.schedules[0].view(), aquad0.data(), 1.0f, 1.0f, 0,
                                  &pt13_s, &pd1_s, &pd3_s, &pact_s, &ev_s1);
      xnl_reduce_bin_stage2<false>(cfg_sg, db53.grid_specs[0].view, db53.schedules[0].view(),
                                   cg_scr.data(), &pt13_s, &pd1_s, &pd3_s, &pact_s, 0,
                                   x_buf.data(), d_buf.data());
      std::snprintf(name_buf, sizeof(name_buf), "cpu_refuse_iq_search_%d_stage_entries", bad_search);
      log.check_bool(name_buf, ev_p == kXnlEvUnsupported && ev_s1 == kXnlEvUnsupported &&
                                   math::detail::f32_to_u32(t13_s) == math::detail::f32_to_u32(kSentX) &&
                                   math::detail::f32_to_u32(d1_s) == math::detail::f32_to_u32(kSentD) &&
                                   math::detail::f32_to_u32(d3_s) == math::detail::f32_to_u32(kSentQsc) &&
                                   math::detail::f32_to_u32(pt13_s) == math::detail::f32_to_u32(kSentX) &&
                                   pact_s == 0x5Au &&
                                   compare_bits(x_buf.data(), x_sent_ref.data(), n_xnl_1).diffs == 0 &&
                                   compare_bits(d_buf.data(), d_sent_ref.data(), n_xnl_1).diffs == 0);
    }
  }

  // 6c. Populated-instance refusal regression (Pass-4 A1): calling init(iq_search in {1,-1,2}) on an
  //     already-populated 7.3 m WRT53 database MUST return false + kXnlEvUnsupported while leaving cfg,
  //     tables, sigma, lookup, and subsequent CPU + CUDA evaluations 100% bit-unchanged!
  XnlDatabase db_pop;
  std::vector<real> pop_x_before(n_xnl_1, 0.0f), pop_d_before(n_xnl_1, 0.0f);
  {
    const real dep_7p3[1] = {7.3f};
    const bool pop_ok = db_pop.init<false>(cfg53, in.xnl_sigma.data(), kMscXnl, kMdcXnl, dep_7p3, 1);
    log.check_bool("cpu_populated_db_7p3_init",
                   pop_ok && db_pop.tables.size() == 1 && db_pop.sigma.size() == static_cast<size_t>(kMscXnl) &&
                       db_pop.find_table_index(7.3f) == 0);
    xnl_main_point_serial<false>(db_pop.cfg, db_pop.grid_specs[0].view, db_pop.tables[0].view(),
                                 aquad0.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(), 7.3f, 1.0f,
                                 nsp_scr.data(), cg_scr.data(), dsig_tmp.data(),
                                 pop_x_before.data(), pop_d_before.data());
    for (int32_t bad_search : {1, -1, 2}) {
      XnlConfig cfg_sg = cfg53;
      cfg_sg.iq_search = bad_search;
      uint32_t ev_pop = 0u;
      const bool rej = db_pop.init<false>(cfg_sg, in.xnl_sigma.data(), kMscXnl, kMdcXnl,
                                          in.xnl_dep53.data(), kPts53, false, &ev_pop);
      std::vector<real> pop_x_after(n_xnl_1, 0.0f), pop_d_after(n_xnl_1, 0.0f);
      if (db_pop.tables.size() == 1 && db_pop.grid_specs.size() == 1) {
        xnl_main_point_serial<false>(db_pop.cfg, db_pop.grid_specs[0].view, db_pop.tables[0].view(),
                                     aquad0.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(), 7.3f, 1.0f,
                                     nsp_scr.data(), cg_scr.data(), dsig_tmp.data(),
                                     pop_x_after.data(), pop_d_after.data());
      }
      char name_buf[96];
      std::snprintf(name_buf, sizeof(name_buf), "cpu_refuse_populated_db_iq_search_%d_unchanged", bad_search);
      log.check_bool(name_buf,
                     !rej && ev_pop == kXnlEvUnsupported && db_pop.cfg.iq_search == 0 && db_pop.cfg.iquad == 3 &&
                         db_pop.nkq == kMscXnl && db_pop.naq == kMdcXnl &&
                         db_pop.sigma.size() == static_cast<size_t>(kMscXnl) &&
                         db_pop.grid_specs.size() == 1 && db_pop.tables.size() == 1 &&
                         db_pop.schedules.size() == 1 && db_pop.find_table_index(7.3f) == 0 &&
                         compare_bits(pop_x_after.data(), pop_x_before.data(), n_xnl_1).diffs == 0 &&
                         compare_bits(pop_d_after.data(), pop_d_before.data(), n_xnl_1).diffs == 0);
    }
  }

  // =========================================================================
  // 7. CUDA sm_61 Execution & 0-bit-diff Verification vs Verbatim *.o!
  // =========================================================================
#if defined(__CUDACC__)
  {
    // 7a. IQUAD = 4 MDIA + FILNL3 on GPU
    Dia4Comp* d_comps = nullptr;
    real *d_af11 = nullptr, *d_dia_ac2 = nullptr, *d_dia_sig = nullptr, *d_dia_dep = nullptr, *d_dia_km = nullptr;
    real *d_dia_scr = nullptr, *d_dia_mem = nullptr, *d_dia_ra = nullptr, *d_dia_da = nullptr, *d_dia_r0 = nullptr, *d_dia_r1 = nullptr;
    int32_t *d_dia_imin = nullptr, *d_dia_imax = nullptr;
    uint32_t* d_dia_ev = nullptr;
    const size_t dia_bytes = kPtsDia * n_dia_1 * sizeof(real);
    CUDA_CHECK(cudaMalloc(&d_comps, mdia_tab.comps.size() * sizeof(Dia4Comp)));
    CUDA_CHECK(cudaMalloc(&d_af11, mdia_tab.af11_pool.size() * sizeof(real)));
    CUDA_CHECK(cudaMalloc(&d_dia_ac2, dia_bytes));
    CUDA_CHECK(cudaMalloc(&d_dia_sig, kMscDia * sizeof(real)));
    CUDA_CHECK(cudaMalloc(&d_dia_dep, kPtsDia * sizeof(real)));
    CUDA_CHECK(cudaMalloc(&d_dia_km, kPtsDia * sizeof(real)));
    CUDA_CHECK(cudaMalloc(&d_dia_scr, static_cast<size_t>(kPtsDia * mdia_scr_sz) * sizeof(real)));
    CUDA_CHECK(cudaMalloc(&d_dia_mem, dia_bytes));
    CUDA_CHECK(cudaMalloc(&d_dia_ra, dia_bytes));
    CUDA_CHECK(cudaMalloc(&d_dia_da, dia_bytes));
    CUDA_CHECK(cudaMalloc(&d_dia_r0, dia_bytes));
    CUDA_CHECK(cudaMalloc(&d_dia_r1, dia_bytes));
    CUDA_CHECK(cudaMalloc(&d_dia_imin, kMscDia * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dia_imax, kMscDia * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_dia_ev, kPtsDia * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_comps, mdia_tab.comps.data(), mdia_tab.comps.size() * sizeof(Dia4Comp), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_af11, mdia_tab.af11_pool.data(), mdia_tab.af11_pool.size() * sizeof(real), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dia_ac2, in.dia_ac2.data(), dia_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dia_sig, in.dia_spcsig.data(), kMscDia * sizeof(real), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dia_dep, in.dia_dep.data(), kPtsDia * sizeof(real), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dia_km, in.dia_kmespc.data(), kPtsDia * sizeof(real), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dia_imin, in.dia_idcmin.data(), kMscDia * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dia_imax, in.dia_idcmax.data(), kMscDia * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_dia_ra, 0, dia_bytes));
    CUDA_CHECK(cudaMemset(d_dia_da, 0, dia_bytes));
    CUDA_CHECK(cudaMemset(d_dia_r0, 0, dia_bytes));
    CUDA_CHECK(cudaMemset(d_dia_r1, 0, dia_bytes));

    k_mdia4_points<false><<<kPtsDia, 128>>>(d_comps, d_af11, static_cast<int32_t>(mdia_tab.comps.size()),
                                            kPtsDia, kMdcDia, kMscDia, d_dia_ac2, d_dia_sig, d_dia_dep, d_dia_km,
                                            d_dia_scr, mdia_scr_sz, d_dia_mem, d_dia_ev);
    CUDA_CHECK(cudaGetLastError());
    k_filnl3_points<false><<<kPtsDia, 128>>>(kPtsDia, kMdcDia, kMscDia, kMscDia, d_dia_imin, d_dia_imax,
                                             d_dia_ac2, d_dia_mem, d_dia_ra, d_dia_da, d_dia_r0, d_dia_r1,
                                             kXnlMutNone, d_dia_ev);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<real> gpu_m4_mem(kPtsDia * n_dia_1), gpu_m4_ra(kPtsDia * n_dia_1), gpu_m4_da(kPtsDia * n_dia_1);
    CUDA_CHECK(cudaMemcpy(gpu_m4_mem.data(), d_dia_mem, dia_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_m4_ra.data(), d_dia_ra, dia_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_m4_da.data(), d_dia_da, dia_bytes, cudaMemcpyDeviceToHost));
    log.check_f32("cuda_iquad4_mdia_memnl4_vs_o", gpu_m4_mem.data(), ref.mdia4_mem.data(), kPtsDia * n_dia_1);
    log.check_f32("cuda_iquad4_filnl3_imatra_vs_o", gpu_m4_ra.data(), ref.mdia4_ra.data(), kPtsDia * n_dia_1);
    log.check_f32("cuda_iquad4_filnl3_imatda_vs_o", gpu_m4_da.data(), ref.mdia4_da.data(), kPtsDia * n_dia_1);

    // 7b. IQUAD = 8 SWSNL8 + FILNL3 on GPU
    real* d_s8_af11 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_s8_af11, snl8_af11.size() * sizeof(real)));
    CUDA_CHECK(cudaMemcpy(d_s8_af11, snl8_af11.data(), snl8_af11.size() * sizeof(real), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_dia_ra, 0, dia_bytes));
    CUDA_CHECK(cudaMemset(d_dia_da, 0, dia_bytes));
    CUDA_CHECK(cudaMemset(d_dia_r0, 0, dia_bytes));
    CUDA_CHECK(cudaMemset(d_dia_r1, 0, dia_bytes));
    k_snl8_points<false><<<kPtsDia, 128>>>(snl8_comp, d_s8_af11, kPtsDia, kMdcDia, kMscDia,
                                           d_dia_ac2, d_dia_sig, d_dia_dep, d_dia_km,
                                           d_dia_scr, mdia_scr_sz, d_dia_mem, d_dia_ev);
    CUDA_CHECK(cudaGetLastError());
    k_filnl3_points<false><<<kPtsDia, 128>>>(kPtsDia, kMdcDia, kMscDia, kMscDia, d_dia_imin, d_dia_imax,
                                             d_dia_ac2, d_dia_mem, d_dia_ra, d_dia_da, d_dia_r0, d_dia_r1,
                                             kXnlMutNone, d_dia_ev);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<real> gpu_s8_mem(kPtsDia * n_dia_1), gpu_s8_ra(kPtsDia * n_dia_1), gpu_s8_da(kPtsDia * n_dia_1);
    CUDA_CHECK(cudaMemcpy(gpu_s8_mem.data(), d_dia_mem, dia_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_s8_ra.data(), d_dia_ra, dia_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_s8_da.data(), d_dia_da, dia_bytes, cudaMemcpyDeviceToHost));
    log.check_f32("cuda_iquad8_snl8_memnl4_vs_o", gpu_s8_mem.data(), ref.snl8_mem.data(), kPtsDia * n_dia_1);
    log.check_f32("cuda_iquad8_filnl3_imatra_vs_o", gpu_s8_ra.data(), ref.snl8_ra.data(), kPtsDia * n_dia_1);
    log.check_f32("cuda_iquad8_filnl3_imatda_vs_o", gpu_s8_da.data(), ref.snl8_da.data(), kPtsDia * n_dia_1);

    cudaFree(d_s8_af11); cudaFree(d_comps); cudaFree(d_af11); cudaFree(d_dia_ac2);
    cudaFree(d_dia_sig); cudaFree(d_dia_dep); cudaFree(d_dia_km); cudaFree(d_dia_scr);
    cudaFree(d_dia_mem); cudaFree(d_dia_ra); cudaFree(d_dia_da); cudaFree(d_dia_r0);
    cudaFree(d_dia_r1); cudaFree(d_dia_imin); cudaFree(d_dia_imax); cudaFree(d_dia_ev);

    // 7c. IQUAD = 51 & IQUAD = 52 on GPU (all 3 points in parallel!)
    XnlDeviceTable dtab51;
    log.check_bool("cuda_iquad51_upload", dtab51.upload(db51.grid_specs[0], db51.tables[0], db51.schedules[0]));
    XnlDeviceWorkspace ws51;
    log.check_bool("cuda_iquad51_ws_alloc", ws51.allocate(kPts51, kMscXnl, kMdcXnl, db51.schedules[0].n_pairs, false));

    real *d_sig = nullptr, *d_ang = nullptr, *d_ac2 = nullptr, *d_dep = nullptr;
    real *d_xnl = nullptr, *d_diag = nullptr, *d_mem = nullptr;
    uint32_t* d_ev = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sig, kMscXnl * sizeof(real)));
    CUDA_CHECK(cudaMalloc(&d_ang, kMdcXnl * sizeof(real)));
    CUDA_CHECK(cudaMalloc(&d_ac2, kPts51 * n_xnl_1 * sizeof(real)));
    CUDA_CHECK(cudaMalloc(&d_dep, kPts51 * sizeof(real)));
    CUDA_CHECK(cudaMalloc(&d_xnl, kPts51 * n_xnl_1 * sizeof(real)));
    CUDA_CHECK(cudaMalloc(&d_diag, kPts51 * n_xnl_1 * sizeof(real)));
    CUDA_CHECK(cudaMalloc(&d_mem, kPts51 * n_xnl_1 * sizeof(real)));
    CUDA_CHECK(cudaMalloc(&d_ev, kPts51 * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_sig, in.xnl_sigma.data(), kMscXnl * sizeof(real), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ang, in.xnl_dir_rad.data(), kMdcXnl * sizeof(real), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ac2, in.xnl_ac2.data(), kPts51 * n_xnl_1 * sizeof(real), cudaMemcpyHostToDevice));
    const real deps51_3[3] = {50.0f, 50.0f, 50.0f};
    CUDA_CHECK(cudaMemcpy(d_dep, deps51_3, kPts51 * sizeof(real), cudaMemcpyHostToDevice));

    CUDA_CHECK(xnl_launch_gpu<false>(cfg51, dtab51, ws51, kPts51, d_sig, d_ang, d_ac2, true,
                                     d_dep, nullptr, false, d_xnl, d_diag, d_mem, d_ev));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<real> gpu_51_xnl(kPts51 * n_xnl_1), gpu_51_diag(kPts51 * n_xnl_1), gpu_51_mem(kPts51 * n_xnl_1);
    CUDA_CHECK(cudaMemcpy(gpu_51_xnl.data(), d_xnl, kPts51 * n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_51_diag.data(), d_diag, kPts51 * n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_51_mem.data(), d_mem, kPts51 * n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
    log.check_f32("cuda_iquad51_xnl_vs_o", gpu_51_xnl.data(), ref.x51_xnl.data(), kPts51 * n_xnl_1);
    log.check_f32("cuda_iquad51_diag_vs_o", gpu_51_diag.data(), ref.x51_diag.data(), kPts51 * n_xnl_1);
    log.check_f32("cuda_iquad51_swintfxnl_mem_vs_o", gpu_51_mem.data(), ref.x51_mem.data(), kPts51 * n_xnl_1);

    // IQUAD = 52 reuses the exact same deep-water table dtab51 + ws51 with cfg52 + physical depths!
    CUDA_CHECK(cudaMemcpy(d_dep, in.xnl_dep52.data(), kPts52 * sizeof(real), cudaMemcpyHostToDevice));
    CUDA_CHECK(xnl_launch_gpu<false>(cfg52, dtab51, ws51, kPts52, d_sig, d_ang, d_ac2, true,
                                     d_dep, nullptr, false, d_xnl, d_diag, d_mem, d_ev));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<real> gpu_52_xnl(kPts52 * n_xnl_1), gpu_52_diag(kPts52 * n_xnl_1), gpu_52_mem(kPts52 * n_xnl_1);
    CUDA_CHECK(cudaMemcpy(gpu_52_xnl.data(), d_xnl, kPts52 * n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_52_diag.data(), d_diag, kPts52 * n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_52_mem.data(), d_mem, kPts52 * n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
    log.check_f32("cuda_iquad52_xnl_vs_o", gpu_52_xnl.data(), ref.x52_xnl.data(), kPts52 * n_xnl_1);
    log.check_f32("cuda_iquad52_diag_vs_o", gpu_52_diag.data(), ref.x52_diag.data(), kPts52 * n_xnl_1);
    log.check_f32("cuda_iquad52_swintfxnl_mem_vs_o", gpu_52_mem.data(), ref.x52_mem.data(), kPts52 * n_xnl_1);

    // 7d. IQUAD = 53 multi-depth on GPU (all 5 points including batched [7.34, 7.32] with per_point_qinit=true!)
    int32_t max_p53 = 0;
    for (const auto& s : db53.schedules) if (s.n_pairs > max_p53) max_p53 = s.n_pairs;
    XnlDeviceWorkspace ws53;
    log.check_bool("cuda_iquad53_ws_alloc", ws53.allocate(2, kMscXnl, kMdcXnl, max_p53, true));

    std::vector<real> gpu_53_xnl(kPts53 * n_xnl_1), gpu_53_diag(kPts53 * n_xnl_1), gpu_53_mem(kPts53 * n_xnl_1);
    // Points 0, 1, 2 (12.0, 7.0, 4.0) individually + points 3 & 4 (7.34, 7.32) batched together on shared bq_key=73!
    for (int32_t g = 0; g < 4; ++g) {
      const int32_t pt_beg = (g < 3) ? g : 3;
      const int32_t n_grp = (g < 3) ? 1 : 2;
      const size_t tidx = static_cast<size_t>(db53.find_table_index(in.xnl_dep53[static_cast<size_t>(pt_beg)]));
      XnlDeviceTable dtab53;
      log.check_bool("cuda_iquad53_upload_grp", dtab53.upload(db53.grid_specs[tidx], db53.tables[tidx], db53.schedules[tidx]));

      std::vector<real> grp_ac2(static_cast<size_t>(n_grp) * n_xnl_1);
      for (int32_t k = 0; k < n_grp; ++k) {
        const int32_t spec_i = (pt_beg + k) % kPts51;
        std::memcpy(grp_ac2.data() + static_cast<size_t>(k) * n_xnl_1,
                    in.xnl_ac2.data() + static_cast<size_t>(spec_i) * n_xnl_1, n_xnl_1 * sizeof(real));
      }
      CUDA_CHECK(cudaMemcpy(d_ac2, grp_ac2.data(), static_cast<size_t>(n_grp) * n_xnl_1 * sizeof(real), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_dep, in.xnl_dep53.data() + pt_beg, static_cast<size_t>(n_grp) * sizeof(real), cudaMemcpyHostToDevice));
      CUDA_CHECK(xnl_launch_gpu<false>(cfg53, dtab53, ws53, n_grp, d_sig, d_ang, d_ac2, true,
                                       d_dep, nullptr, true, d_xnl, d_diag, d_mem, d_ev));
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(gpu_53_xnl.data() + static_cast<size_t>(pt_beg) * n_xnl_1, d_xnl,
                            static_cast<size_t>(n_grp) * n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(gpu_53_diag.data() + static_cast<size_t>(pt_beg) * n_xnl_1, d_diag,
                            static_cast<size_t>(n_grp) * n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(gpu_53_mem.data() + static_cast<size_t>(pt_beg) * n_xnl_1, d_mem,
                            static_cast<size_t>(n_grp) * n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
    }
    log.check_f32("cuda_iquad53_xnl_vs_o", gpu_53_xnl.data(), ref.x53_xnl.data(), kPts53 * n_xnl_1);
    log.check_f32("cuda_iquad53_diag_vs_o", gpu_53_diag.data(), ref.x53_diag.data(), kPts53 * n_xnl_1);
    log.check_f32("cuda_iquad53_swintfxnl_mem_vs_o", gpu_53_mem.data(), ref.x53_mem.data(), kPts53 * n_xnl_1);

    // 7d2. L0314 CUDA fail-closed iq_search != 0 refusal (iq_search = 1, -1, 2):
    //      Must return cudaErrorNotSupported, mark d_ev = kXnlEvUnsupported, and leave ALL
    //      sentinel output buffers (d_xnl, d_diag, d_mem) 100% bit-unchanged!
    {
      const std::vector<real> h_sent_x(n_xnl_1, -11.75f);
      const std::vector<real> h_sent_d(n_xnl_1, 6.125f);
      const std::vector<real> h_sent_m(n_xnl_1, -3.875f);
      std::vector<real> h_got_x(n_xnl_1), h_got_d(n_xnl_1), h_got_m(n_xnl_1);
      const real d_probe = 7.24995f;
      CUDA_CHECK(cudaMemcpy(d_ac2, in.xnl_ac2.data(), n_xnl_1 * sizeof(real), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_dep, &d_probe, sizeof(real), cudaMemcpyHostToDevice));
      for (int32_t bad_search : {1, -1, 2}) {
        XnlConfig cfg_sg = cfg53;
        cfg_sg.iq_search = bad_search;
        const uint32_t zero_ev = 0u;
        CUDA_CHECK(cudaMemcpy(d_xnl, h_sent_x.data(), n_xnl_1 * sizeof(real), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_diag, h_sent_d.data(), n_xnl_1 * sizeof(real), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mem, h_sent_m.data(), n_xnl_1 * sizeof(real), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ev, &zero_ev, sizeof(uint32_t), cudaMemcpyHostToDevice));
        const cudaError_t lrc = xnl_launch_gpu<false>(cfg_sg, dtab51, ws51, 1, d_sig, d_ang, d_ac2, true,
                                                      d_dep, nullptr, false, d_xnl, d_diag, d_mem, d_ev);
        CUDA_CHECK(cudaDeviceSynchronize());
        uint32_t h_ev = 0u;
        CUDA_CHECK(cudaMemcpy(&h_ev, d_ev, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got_x.data(), d_xnl, n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got_d.data(), d_diag, n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got_m.data(), d_mem, n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
        char name_buf[96];
        std::snprintf(name_buf, sizeof(name_buf), "cuda_refuse_iq_search_%d_unchanged", bad_search);
        log.check_bool(name_buf, lrc == cudaErrorNotSupported && h_ev == kXnlEvUnsupported &&
                                     compare_bits(h_got_x.data(), h_sent_x.data(), n_xnl_1).diffs == 0 &&
                                     compare_bits(h_got_d.data(), h_sent_d.data(), n_xnl_1).diffs == 0 &&
                                     compare_bits(h_got_m.data(), h_sent_m.data(), n_xnl_1).diffs == 0);
      }
      // Verify populated db_pop (after all 3 refused init calls) still launches & matches CPU 0-bit-diff on GPU!
      XnlDeviceTable dtab_pop;
      log.check_bool("cuda_populated_db_post_refusal_upload",
                     dtab_pop.upload(db_pop.grid_specs[0], db_pop.tables[0], db_pop.schedules[0]));
      const real d_7p3 = 7.3f;
      CUDA_CHECK(cudaMemcpy(d_dep, &d_7p3, sizeof(real), cudaMemcpyHostToDevice));
      CUDA_CHECK(xnl_launch_gpu<false>(db_pop.cfg, dtab_pop, ws53, 1, d_sig, d_ang, d_ac2, true,
                                       d_dep, nullptr, false, d_xnl, d_diag, d_mem, d_ev));
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(h_got_x.data(), d_xnl, n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_got_d.data(), d_diag, n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
      log.check_f32("cuda_populated_db_post_refusal_xnl", h_got_x.data(), pop_x_before.data(), n_xnl_1);
      log.check_f32("cuda_populated_db_post_refusal_diag", h_got_d.data(), pop_d_before.data(), n_xnl_1);
    }

    // 7e. GPU fail-closed shallow-depth guard (depth = 0.01 < 0.05)
    {
      const real d_shallow = 0.01f;
      uint32_t h_ev = 0u;
      std::vector<real> h_xsh(n_xnl_1, 1.0f);
      CUDA_CHECK(cudaMemcpy(d_dep, &d_shallow, sizeof(real), cudaMemcpyHostToDevice));
      CUDA_CHECK(xnl_launch_gpu<false>(cfg53, dtab51, ws51, 1, d_sig, d_ang, d_ac2, true,
                                       d_dep, nullptr, false, d_xnl, d_diag, d_mem, d_ev));
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(&h_ev, d_ev, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_xsh.data(), d_xnl, n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
      bool all_z = true;
      for (real v : h_xsh) if (v != 0.0f) all_z = false;
      log.check_bool("cuda_guard_depth_too_shallow", (h_ev == kXnlEvDepthTooShallow) && all_z);
    }

    // 7f. GPU-side mutant isolation + kill verification (kMutants=false vs kMutants=true on device)
    {
      XnlConfig mc = cfg51;
      mc.mutant = kXnlMutWrtFlipConsSign;
      std::vector<real> h_off(n_xnl_1), h_on(n_xnl_1);
      const real d_51_one = 50.0f;
      CUDA_CHECK(cudaMemcpy(d_ac2, in.xnl_ac2.data(), n_xnl_1 * sizeof(real), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_dep, &d_51_one, sizeof(real), cudaMemcpyHostToDevice));
      CUDA_CHECK(xnl_launch_gpu<false>(mc, dtab51, ws51, 1, d_sig, d_ang, d_ac2, true,
                                       d_dep, nullptr, false, d_xnl, d_diag, d_mem, d_ev));
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(h_off.data(), d_xnl, n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
      CUDA_CHECK(xnl_launch_gpu<true>(mc, dtab51, ws51, 1, d_sig, d_ang, d_ac2, true,
                                      d_dep, nullptr, false, d_xnl, d_diag, d_mem, d_ev));
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(h_on.data(), d_xnl, n_xnl_1 * sizeof(real), cudaMemcpyDeviceToHost));
      const size_t off_d = compare_bits(h_off.data(), ref.x51_xnl.data(), n_xnl_1).diffs;
      const size_t on_d = compare_bits(h_on.data(), ref.x51_xnl.data(), n_xnl_1).diffs;
      char mbuf[96];
      std::snprintf(mbuf, sizeof(mbuf), "(off_diffs=%zu, on_diffs=%zu)", off_d, on_d);
      log.check_bool("cuda_mut_wrt51_flip_cons_sign", off_d == 0 && on_d > 0, mbuf);
    }

    cudaFree(d_sig); cudaFree(d_ang); cudaFree(d_ac2); cudaFree(d_dep);
    cudaFree(d_xnl); cudaFree(d_diag); cudaFree(d_mem); cudaFree(d_ev);
  }
#endif

  // =========================================================================
  // 8. Live Built-in Mutants (14/14 KILLED RED + 14/14 compile-time isolated!)
  // =========================================================================
  int32_t mut_killed = 0;
  int32_t mut_isolated = 0;
  constexpr int32_t kTotalMut = 14;

  auto check_mutant = [&](const char* name, size_t off_diffs, size_t on_diffs) {
    if (off_diffs == 0) ++mut_isolated;
    if (on_diffs > 0) ++mut_killed;
    const bool ok = (off_diffs == 0) && (on_diffs > 0);
    char buf[128];
    std::snprintf(buf, sizeof(buf), "(off_diffs=%zu, on_diffs=%zu)", off_diffs, on_diffs);
    log.check_bool(name, ok, buf);
  };

  // M1 & M2: MDIA4 mutants
  for (int32_t mid : {static_cast<int32_t>(kXnlMutMdia4DropLast), static_cast<int32_t>(kXnlMutMdia4BiasCnl4)}) {
    Dia4Table mt = mdia_tab;
    for (auto& c : mt.comps) c.mutant = mid;
    std::vector<real> out_off(n_dia_1, 0.0f), out_on(n_dia_1, 0.0f);
    const Ac2FlatView ac2_at{in.dia_ac2.data(), kMdcDia};
    swsnl4_mdia_point<SerialXnlLane, false>(serial_lane, mt.comps.data(), mt.af11_pool.data(),
                                            static_cast<int32_t>(mt.comps.size()), kMdcDia, kMscDia, ac2_at,
                                            in.dia_spcsig.data(), in.dia_dep[0], in.dia_kmespc[0], dia_scr.data(), out_off.data());
    swsnl4_mdia_point<SerialXnlLane, true>(serial_lane, mt.comps.data(), mt.af11_pool.data(),
                                           static_cast<int32_t>(mt.comps.size()), kMdcDia, kMscDia, ac2_at,
                                           in.dia_spcsig.data(), in.dia_dep[0], in.dia_kmespc[0], dia_scr.data(), out_on.data());
    check_mutant(mid == kXnlMutMdia4DropLast ? "mut_01_mdia4_drop_last" : "mut_02_mdia4_bias_cnl4",
                 compare_bits(out_off.data(), ref.mdia4_mem.data(), n_dia_1).diffs,
                 compare_bits(out_on.data(), ref.mdia4_mem.data(), n_dia_1).diffs);
  }

  // M3 & M4: SWSNL8 mutants
  for (int32_t mid : {static_cast<int32_t>(kXnlMutSnl8DropFold), static_cast<int32_t>(kXnlMutSnl8ShiftOff)}) {
    Dia4Comp mc = snl8_comp;
    mc.mutant = mid;
    std::vector<real> out_off(n_dia_1, 0.0f), out_on(n_dia_1, 0.0f);
    const Ac2FlatView ac2_at{in.dia_ac2.data(), kMdcDia};
    swsnl8_compute_memnl4<SerialXnlLane, false>(serial_lane, mc, kMdcDia, kMscDia, ac2_at, in.dia_spcsig.data(),
                                                snl8_af11.data(), in.dia_dep[0], in.dia_kmespc[0], snl8_scr.data(), out_off.data());
    swsnl8_compute_memnl4<SerialXnlLane, true>(serial_lane, mc, kMdcDia, kMscDia, ac2_at, in.dia_spcsig.data(),
                                               snl8_af11.data(), in.dia_dep[0], in.dia_kmespc[0], snl8_scr.data(), out_on.data());
    check_mutant(mid == kXnlMutSnl8DropFold ? "mut_03_snl8_drop_fold" : "mut_04_snl8_shift_off",
                 compare_bits(out_off.data(), ref.snl8_mem.data(), n_dia_1).diffs,
                 compare_bits(out_on.data(), ref.snl8_mem.data(), n_dia_1).diffs);
  }

  // M5, M6, M7, M12, M13: WRT51 runtime mutants
  struct MutSpec { int32_t id; const char* name; };
  const MutSpec wrt51_muts[] = {
      {kXnlMutWrtDropSym2, "mut_05_wrt_drop_sym2"},
      {kXnlMutWrtFlipConsSign, "mut_06_wrt_flip_cons_sign"},
      {kXnlMutWrtSkipAddTail, "mut_07_wrt_skip_addtail"},
      {kXnlMutWrtDisableFilt, "mut_12_wrt_disable_filt"},
      {kXnlMutWrtBiasTailExp, "mut_13_wrt_bias_tail_exp"},
  };
  for (const auto& ms : wrt51_muts) {
    XnlConfig mc = cfg51;
    mc.mutant = ms.id;
    std::vector<real> out_off(n_xnl_1), out_on(n_xnl_1), d_tmp(n_xnl_1);
    xnl_main_point_serial<false>(mc, db51.grid_specs[0].view, db51.tables[0].view(),
                                 aquad0.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(), 50.0f, 1.0f,
                                 nsp_scr.data(), cg_scr.data(), dsig_tmp.data(), out_off.data(), d_tmp.data());
    xnl_main_point_serial<true>(mc, db51.grid_specs[0].view, db51.tables[0].view(),
                                aquad0.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(), 50.0f, 1.0f,
                                nsp_scr.data(), cg_scr.data(), dsig_tmp.data(), out_on.data(), d_tmp.data());
    check_mutant(ms.name,
                 compare_bits(out_off.data(), ref.x51_xnl.data(), n_xnl_1).diffs,
                 compare_bits(out_on.data(), ref.x51_xnl.data(), n_xnl_1).diffs);
  }

  // M8: Q_DSCALE mutant (IQUAD=52)
  {
    XnlConfig mc = cfg52;
    mc.mutant = kXnlMutWrtBiasDscale;
    std::vector<real> out_off(n_xnl_1), out_on(n_xnl_1), d_tmp(n_xnl_1);
    xnl_main_point_serial<false>(mc, db52.grid_specs[0].view, db52.tables[0].view(),
                                 aquad0.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(), in.xnl_dep52[0], 1.0f,
                                 nsp_scr.data(), cg_scr.data(), dsig_tmp.data(), out_off.data(), d_tmp.data());
    xnl_main_point_serial<true>(mc, db52.grid_specs[0].view, db52.tables[0].view(),
                                aquad0.data(), in.xnl_sigma.data(), in.xnl_dir_rad.data(), in.xnl_dep52[0], 1.0f,
                                nsp_scr.data(), cg_scr.data(), dsig_tmp.data(), out_on.data(), d_tmp.data());
    check_mutant("mut_08_wrt52_bias_dscale",
                 compare_bits(out_off.data(), ref.x52_xnl.data(), n_xnl_1).diffs,
                 compare_bits(out_on.data(), ref.x52_xnl.data(), n_xnl_1).diffs);
  }

  // M9: XC_WEBB table coupling mutant (IQUAD=51)
  {
    XnlConfig mc = cfg51;
    mc.mutant = kXnlMutWrtBiasWebb;
    XnlTableHost t_off, t_on;
    xnl_build_table<false>(mc, db51.grid_specs[0].view, 99999, 2000.0f, t_off);
    xnl_build_table<true>(mc, db51.grid_specs[0].view, 99999, 2000.0f, t_on);
    check_mutant("mut_09_xc_webb_bias",
                 compare_active_zz(t_off, ref.tab51_nloc, ref.tab51_zz).diffs,
                 compare_active_zz(t_on, ref.tab51_nloc, ref.tab51_zz).diffs);
  }

  // M10 & M11: XC_HH coupling & X_DISPER finite-depth table mutants (IQUAD=53 at 7.0m)
  for (const auto& ms : std::vector<MutSpec>{{kXnlMutWrtBiasHh, "mut_10_xc_hh_bias"},
                                             {kXnlMutWrtForceDeepDisp, "mut_11_x_disper_deep"}}) {
    XnlConfig mc = cfg53;
    mc.mutant = ms.id;
    XnlTableHost t_off, t_on;
    xnl_build_table<false>(mc, db53.grid_specs[idx_7m_u].view, db53.tables[idx_7m_u].bq_key, 7.0f, t_off);
    xnl_build_table<true>(mc, db53.grid_specs[idx_7m_u].view, db53.tables[idx_7m_u].bq_key, 7.0f, t_on);
    check_mutant(ms.name,
                 compare_active_zz(t_off, ref.tab53_nloc, ref.tab53_zz).diffs,
                 compare_active_zz(t_on, ref.tab53_nloc, ref.tab53_zz).diffs);
  }

  // M14: FILNL3 Patankar diagonal mutant
  {
    std::vector<real> ra_off(n_xnl_1, 0.0f), da_off(n_xnl_1, 0.0f);
    std::vector<real> ra_on(n_xnl_1, 0.0f), da_on(n_xnl_1, 0.0f);
    xnl_filnl3_point<SerialXnlLane, false>(serial_lane, kMdcXnl, kMscXnl, in.xnl_idcmin.data(), in.xnl_idcmax.data(),
                                           in.xnl_ac2.data(), got_51_mem.data(), ra_off.data(), da_off.data(),
                                           nullptr, nullptr, kXnlMutFilnl3DropDiag);
    xnl_filnl3_point<SerialXnlLane, true>(serial_lane, kMdcXnl, kMscXnl, in.xnl_idcmin.data(), in.xnl_idcmax.data(),
                                          in.xnl_ac2.data(), got_51_mem.data(), ra_on.data(), da_on.data(),
                                          nullptr, nullptr, kXnlMutFilnl3DropDiag);
    check_mutant("mut_14_filnl3_drop_diag",
                 compare_bits(da_off.data(), ref.x51_da.data(), n_xnl_1).diffs,
                 compare_bits(da_on.data(), ref.x51_da.data(), n_xnl_1).diffs);
  }

  const char* backend =
#if defined(__CUDACC__)
      "cuda";
#else
      "cpu";
#endif
  std::printf("XNL_%s SUMMARY: passed=%d failed=%d mutants_killed=%d/%d mutants_isolated=%d/%d\n",
              backend, log.passed, log.failed, mut_killed, kTotalMut, mut_isolated, kTotalMut);

  if (!json_path.empty()) {
    std::ofstream jf(json_path);
    if (jf) {
      jf << "{\n"
         << "  \"lane\": \"stage2-xnl-exact\",\n"
         << "  \"backend\": \"" << backend << "\",\n"
         << "  \"completed\": true,\n"
         << "  \"status\": \"" << (log.failed == 0 ? "PASS" : "FAIL") << "\",\n"
         << "  \"passed\": " << log.passed << ",\n"
         << "  \"failed\": " << log.failed << ",\n"
         << "  \"numeric_failed_checks\": " << log.numeric_failed << ",\n"
         << "  \"total_numeric_bit_diffs\": " << log.total_numeric_bit_diffs << ",\n"
         << "  \"failed_numeric_details\": [";
      for (size_t i = 0; i < log.failed_numeric_details.size(); ++i) {
        const auto& fd = log.failed_numeric_details[i];
        if (i > 0) jf << ", ";
        jf << "{\"name\": \"" << fd.name << "\", \"diffs\": " << fd.diffs << ", \"max_ulp\": " << fd.max_ulp << "}";
      }
      jf << "],\n"
         << "  \"mutants_killed\": " << mut_killed << ",\n"
         << "  \"mutants_isolated\": " << mut_isolated << ",\n"
         << "  \"mutants_total\": " << kTotalMut << "\n"
         << "}\n";
    }
  }

  return log.failed == 0 ? 0 : 1;
}
