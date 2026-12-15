// Stage-2 Full-SWAN Structured Executor — CPU + CUDA public API and shared single-source
// iteration-boundary helpers (SWBIPM, DIFPAR setup, iter-start resets, deterministic level permutation).
// Lane stage2-s2-structured (M-S2W1).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "core/fn.h"
#include "math/bits.h"
#include "phys/diffraction.h"
#include "s2/s2_case.h"
#include "s2/s2_geom.h"
#include "s2/s2_model.h"
#include "s2/s2_xnl_hoist.h"

namespace swg {
namespace s2 {

// Public CPU and CUDA Stage-2 structured executor entry points.
// Both enforce s2_admissible(c, err) fail-closed BEFORE touching any byte of `state` or GPU memory.
// If `perm_seed != 0`, tasks within each conflict-verified DAG level are deterministically permuted
// to prove exact order invariance (zero bit diffs vs canonical serial visitation order).
bool s2_cuda_available();
bool s2_solve_cpu(const S2Case& c, S2State* state, std::string* err, uint32_t perm_seed = 0u);
bool s2_solve_cuda(const S2Case& c, S2State* state, std::string* err, uint32_t perm_seed = 0u);
struct S2IterLog;
// ADR-0008 extended entry points with explicit hoisting, shadow validation, mode/lag, and pluggable hook controls.
bool s2_solve_cpu_xnl(const S2Case& c, const S2XnlRunOptions& xopt, S2State* state, std::string* err,
                      uint32_t perm_seed = 0u, S2IterLog* log = nullptr);
bool s2_solve_cuda_xnl(const S2Case& c, const S2XnlRunOptions& xopt, S2State* state, std::string* err,
                       uint32_t perm_seed = 0u, S2IterLog* log = nullptr);

// Per-iteration convergence record of a solve (SWCOMP's ACCUR / wet-point count / IACCUR after every iteration,
// swancom1.ftn:2270-2352), consumed by the hosted PRINT of the session (host/src/swghost.f90 SOLVE_PRINT).
// SETUP2D's PRINT record of one iteration (phys::setup::SetupResult sor_* fields; ran == 0: no SOR in that iteration)
struct S2SetupLine {
  int32_t ran = 0, it = 0, iconv = 0, iamout = 0;
  real resm0 = real(0.0f), resm = real(0.0f), reps = real(0.0f);
};
struct S2IterLog {
  std::vector<real> accur;
  std::vector<int32_t> nwet, iaccur;
  std::vector<S2SetupLine> setup;
  void push(real a, int32_t w, int32_t i, const S2SetupLine& s) {
    accur.push_back(a);
    nwet.push_back(w);
    iaccur.push_back(i);
    setup.push_back(s);
  }
};
inline S2SetupLine s2_setup_line(int32_t ran, int32_t it, int32_t iconv, int32_t iamout, real resm0, real resm, real reps) {
  S2SetupLine l;
  l.ran = ran;
  l.it = it;
  l.iconv = iconv;
  l.iamout = iamout;
  l.resm0 = resm0;
  l.resm = resm;
  l.reps = reps;
  return l;
}

// The step view of a case's own state witnesses (ac2_init / ac1_init / compda_init).
S2StepInput s2_case_step_input(const S2Case& c);

// Prepared-session entries (lane stage2-s2-session-glue, FINDINGS E46). They accept ONLY an S2PreparedCase,
// which s2_prepare_hosted alone can create after the full s2_admissible() revalidation of an owned copy; the
// mutable step state is admitted by s2_step_admissible() on every call. No derived table is rebuilt here.
bool s2_solve_prepared_cpu(const S2PreparedCase& pc, const S2StepInput& in, S2State* state, S2IterLog* log,
                           std::string* err);
bool s2_solve_prepared_cuda(const S2PreparedCase& pc, const S2StepInput& in, S2State* state, S2IterLog* log,
                            std::string* err);

// SRFBEAT stage (swanmain.ftn:787-797): recomputes SwanIEMmeanwav + SwanIEMncalc from the step state, requires the
// host's products (HS column, nf, freq, E0, ntf, nif, nff, iwt, itt, iss) to be bit-identical, then runs
// SwanIEMsrfbeat. *ebig receives Ebig(MDC, NTF, MCGRD) (direction fastest) only on success.
bool s2_surfbeat_stage_prepared(const S2PreparedCase& pc, const S2HostedAux& aux, const S2StepInput& in,
                                std::vector<real>* ebig, int32_t* ntf, std::string* err);

// Runtime design §4.1 serial read-version audit across all 4 sweeps using the exact s2_build_stencil()
// neighbor set (proving zero RAW/WAR/WAW or read-version mismatches under level-scheduled & permuted order).
struct S2ReadVersionAudit {
  int64_t total_reads_checked = 0;
  int64_t version_mismatches = 0;
  int64_t waw_conflicts = 0;
  int64_t intra_level_hazards = 0;
  int64_t final_ver_mismatches = 0;
  bool ok() const noexcept {
    return total_reads_checked > 0 && version_mismatches == 0 && waw_conflicts == 0 &&
           intra_level_hazards == 0 && final_ver_mismatches == 0;
  }
};
bool s2_audit_read_versions_cpu(const S2Case& c, uint32_t perm_seed, S2ReadVersionAudit* out,
                                std::string* err);

// ---------------------------------------------------------------------------------------------------------
// Shared single-source iteration-boundary helpers (used identically by CPU and CUDA executors)
// ---------------------------------------------------------------------------------------------------------

SWG_FN phys::DiffracGrid s2_make_diffrac_grid(const S2DeviceViews& v) {
  phys::DiffracGrid g{};
  g.mxc = v.p.mxc;
  g.myc = v.p.myc;
  g.mcgrd = v.p.mcgrd;
  g.kgrpnt = v.kgrpnt;
  g.dep2 = (v.p.jdp2 >= 0) ? (v.compda + static_cast<int64_t>(v.p.jdp2) * v.p.mcgrd) : nullptr;
  g.xcgrid = v.xcgrid;
  g.ycgrid = v.ycgrid;
  g.cross = v.cross;
  return g;
}

// SWAN 41.51 swancom1.ftn:1496-1590 — per-iteration resets for grid point k0 in [0, mcgrd-1].
SWG_FN void s2_init_iter_point(const S2DeviceViews& v, int32_t k0) {
  const S2Params& p = v.p;
  const int64_t mc = static_cast<int64_t>(p.mcgrd);
  auto zcol = [&](int32_t col) {
    if (col >= 0 && col < p.mcmvar) {
      v.compda[static_cast<int64_t>(col) * mc + k0] = real(0.0f);
    }
  };
  zcol(p.jdiss);
  zcol(p.jleak);
  zcol(p.jdsxb);
  zcol(p.jdsxs);
  zcol(p.jdsxw);
  zcol(p.jdsxm);
  zcol(p.jdsxv);
  zcol(p.jdsxi);
  zcol(p.jdsxt);
  zcol(p.jdsxl);
  zcol(p.jgenr);
  zcol(p.jgsxw);
  zcol(p.jreds);
  zcol(p.jrsxq);
  zcol(p.jrsxt);
  zcol(p.jrsxb);
  zcol(p.jrsxc);
  zcol(p.jtran);
  zcol(p.jtsxg);
  zcol(p.jtsxt);
  zcol(p.jtsxs);
  zcol(p.jrads);
  zcol(p.jqb);

  if (p.itriad > 0 || p.isurf == 7) {
    zcol(p.jursel);
    zcol(p.jbiph);
  }

  const int64_t base = static_cast<int64_t>(k0) * p.nb;
  if (p.iquad >= 3 && v.memnl4) {
    for (int32_t b = 0; b < p.nb; ++b) v.memnl4[base + b] = real(0.0f);
  }
  if (p.ibrag == 3 && v.membrg) {
    for (int32_t b = 0; b < p.nb; ++b) v.membrg[base + b] = real(0.0f);
  }
  if (p.iqcm > 0 && v.memqcm) {
    for (int32_t b = 0; b < p.nb; ++b) v.memqcm[base + b] = real(0.0f);
  }
  if (p.isurf > 0 && p.igen == 4 && v.memqcb) {
    for (int32_t b = 0; b < p.nb; ++b) v.memqcb[base + b] = real(0.0f);
  }
  if (p.iwind == 8 && v.memsina && v.memsinb) {
    for (int32_t b = 0; b < p.nb; ++b) {
      v.memsina[base + b] = real(0.0f);
      v.memsinb[base + b] = real(0.0f);
    }
  }
}

// SWAN 41.51 swancom4.ftn:5781-5807 SWBIPM boundary peak wavenumber contribution at (ix, iy) (1-based).
SWG_FN void s2_swbipm_kw_point(const S2Params& p, int32_t k1, const real* ac2_all,
                                      const real* spcsig, const real* dep2, const real* hsibc,
                                      int32_t& hit_out, real& kw_out) {
  using namespace math::detail;
  hit_out = 0;
  kw_out = real(0.0f);
  if (k1 < 1 || k1 > p.mcgrd) return;
  const int32_t k0 = k1 - 1;
  if (!(hsibc[k0] > real(1.0e-25f))) return;
  hit_out = 1;

  const real* const ac = ac2_all + static_cast<int64_t>(k0) * p.nb;
  real emax = real(0.0f);
  int32_t ispk = -1;
  for (int32_t is = 0; is < p.msc; ++is) {
    real et = real(0.0f);
    const real sig = spcsig[is];
    for (int32_t id = 0; id < p.mdc; ++id) {
      et = add_f(et, mul_f(sig, ac[is * p.mdc + id]));
    }
    if (et > emax) {
      emax = et;
      ispk = is;
    }
  }
  const real sigma1 = (ispk >= 0) ? spcsig[ispk] : spcsig[0];
  const real deploc = dep2[k0];
  if (deploc > p.depmin) {
    const real rootdg = sqrt_f(div_f(deploc, p.grav));
    const real wgd = mul_f(rootdg, p.grav);
    real kw1 = real(0.0f), cg1 = real(0.0f);
    phys::diffrac_detail::kscip1_kcg(sigma1, deploc, p.grav, rootdg, wgd, kw1, cg1);
    kw_out = kw1;
  } else {
    kw_out = real(0.0f);
  }
}

// Single-source exact IEEE-754 floor/ceil for finite single-precision floats (zero STL / cmath on device).
SWG_FN int32_t s2_ceil_i32(real x) {
  const int32_t t = static_cast<int32_t>(x);
  return (x > static_cast<real>(t)) ? (t + 1) : t;
}

SWG_FN int32_t s2_floor_i32(real x) {
  const int32_t t = static_cast<int32_t>(x);
  return (x < static_cast<real>(t)) ? (t - 1) : t;
}

// SWAN 41.51 swancom4.ftn:5815-5853 SWBIPM smoothing half-widths (MLX, MLY).
SWG_FN void s2_swbipm_compute_box(const S2Params& p, int32_t k_cnt, real kw_sum,
                                         int32_t& mlx_out, int32_t& mly_out) {
  using namespace math::detail;
  real lpar = p.ptriad[8];  // PTRIAD(9)
  real kw = real(1.0f);
  if (k_cnt >= 1) {
    kw = div_f(kw_sum, static_cast<real>(k_cnt));
  } else {
    kw = real(1.0f);
    lpar = real(0.0f);
  }
  const real lw = div_f(mul_f(lpar, p.pi2), kw);
  int32_t mlx = 0, mly = 0;
  if (p.oned == 0) {
    real dxa = real(1.0f), dya = real(1.0f);
    if (p.optg == 1) {
      const real c2 = mul_f(p.cospc, p.cospc);
      const real s2 = mul_f(p.sinpc, p.sinpc);
      dxa = add_f(mul_f(p.dx, c2), mul_f(p.dy, s2));
      dya = add_f(mul_f(p.dx, s2), mul_f(p.dy, c2));
    } else if (p.optg == 3) {
      dxa = div_f(add_f(p.xclen, p.yclen), static_cast<real>(p.mxc + p.myc));
      dya = dxa;
    }
    const real rt2 = sqrt_f(real(2.0f));
    const real cx = static_cast<real>(s2_ceil_i32(div_f(div_f(lw, dxa), rt2)));
    const real cy = static_cast<real>(s2_ceil_i32(div_f(div_f(lw, dya), rt2)));
    mlx = s2_floor_i32(div_f(cx, real(2.0f)));
    mly = s2_floor_i32(div_f(cy, real(2.0f)));
    if (lpar != real(0.0f)) {
      if (mlx < 1) mlx = 1;
      if (mly < 1) mly = 1;
    }
  } else {
    const real cx = static_cast<real>(s2_ceil_i32(div_f(lw, p.dx)));
    mlx = s2_floor_i32(div_f(cx, real(2.0f)));
    if (lpar != real(0.0f) && mlx < 1) mlx = 1;
    mly = 0;
  }
  mlx_out = mlx;
  mly_out = mly;
}

// SWAN 41.51 swancom4.ftn:5872-5895 SWBIPM 2D box smoothing at (ix, iy) (1-based).
SWG_FN void s2_swbipm_smooth_point(const S2Params& p, const int32_t* kgrpnt, int32_t ix,
                                          int32_t iy, int32_t mlx, int32_t mly, const real* bphtmp,
                                          real* biphas) {
  using namespace math::detail;
  const int32_t ind = s2_kgrpnt(kgrpnt, p.mxc, ix, iy);
  if (ind <= 1) return;
  int32_t k = 0;
  real beta = real(0.0f);
  for (int32_t j = -mly; j <= mly; ++j) {
    int32_t iyj = iy + j;
    if (iyj < 1) iyj = 1;
    if (iyj > p.myc) iyj = p.myc;
    for (int32_t i = -mlx; i <= mlx; ++i) {
      ++k;
      int32_t ixi = ix + i;
      if (ixi < 1) ixi = 1;
      if (ixi > p.mxc) ixi = p.mxc;
      const int32_t indl = s2_kgrpnt(kgrpnt, p.mxc, ixi, iyj);
      if (indl > 1) beta = add_f(beta, bphtmp[indl - 1]);
    }
  }
  biphas[ind - 1] = (k >= 1) ? div_f(beta, static_cast<real>(k)) : bphtmp[ind - 1];
}

// Deterministic SplitMix64 Fisher-Yates shuffle within every DAG level (host helper).
inline void s2_permute_levels(const S2SweepSched& sc, uint32_t seed, int32_t iter,
                              std::vector<int32_t>* ix_out, std::vector<int32_t>* iy_out) {
  *ix_out = sc.level_ix;
  *iy_out = sc.level_iy;
  if (seed == 0u || sc.level_ptr.size() < 2) return;
  uint64_t st = (static_cast<uint64_t>(seed) * uint64_t{0x9e3779b97f4a7c15ULL}) ^
                (static_cast<uint64_t>(iter) * uint64_t{0xbf58476d1ce4e5b9ULL}) ^
                (static_cast<uint64_t>(sc.swpdir) * uint64_t{0x94d049bb133111ebULL});
  auto next_u64 = [&]() -> uint64_t {
    st += uint64_t{0x9e3779b97f4a7c15ULL};
    uint64_t z = st;
    z = (z ^ (z >> 30)) * uint64_t{0xbf58476d1ce4e5b9ULL};
    z = (z ^ (z >> 27)) * uint64_t{0x94d049bb133111ebULL};
    return z ^ (z >> 31);
  };
  const size_t nlev = sc.level_ptr.size() - 1;
  for (size_t lv = 0; lv < nlev; ++lv) {
    const int32_t beg = sc.level_ptr[lv];
    const int32_t end = sc.level_ptr[lv + 1];
    for (int32_t i = end - 1; i > beg; --i) {
      const int32_t span = i - beg + 1;
      const int32_t j = beg + static_cast<int32_t>(next_u64() % static_cast<uint64_t>(span));
      std::swap((*ix_out)[static_cast<size_t>(i)], (*ix_out)[static_cast<size_t>(j)]);
      std::swap((*iy_out)[static_cast<size_t>(i)], (*iy_out)[static_cast<size_t>(j)]);
    }
  }
}

// Compute effective PRECOR sweep parameters for a given 1-based iteration (SWAN 41.51 swancom1.ftn:1613-1645).
inline S2SweepArgs s2_make_sweep_args(const S2Params& p, int32_t iter, int32_t swpdir, int32_t ksx,
                                      int32_t ksy, int32_t modgam) {
  S2SweepArgs sa{};
  sa.iter = iter;
  sa.swpdir = swpdir;
  sa.ksx = ksx;
  sa.ksy = ksy;
  sa.modgam = modgam;
  const bool precor = (p.iwind >= 3 && p.nstatc == 0 && p.icond != 4);
  if (precor && iter == 1) {
    sa.iwind_eff = 2;
    sa.iwcap_eff = 0;
    sa.iquad_eff = 0;
    sa.pnums20_eff = real(1.0e22f);
    sa.pnums30_eff = real(0.0f);
  } else {
    sa.iwind_eff = p.iwind;
    sa.iwcap_eff = p.iwcap;
    sa.iquad_eff = p.iquad;
    sa.pnums20_eff = p.pnums[19];
    sa.pnums30_eff = p.pnums[29];
  }
  return sa;
}

}  // namespace s2
}  // namespace swg
