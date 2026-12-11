// CPU level-scheduled OPTG=5 unstructured mesh executor.
#include "unstruct/unstruct_exec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "core/lane.h"
#include "unstruct/unstruct_point.h"

#ifndef SWG_UNSTRUCT_MUTANTS
#define SWG_UNSTRUCT_MUTANTS 0
#endif

namespace swg {
namespace unstruct {
namespace {

constexpr bool kUnstructMutantsEnabled = (SWG_UNSTRUCT_MUTANTS != 0);

// Deterministic xorshift32 for reproducible within-level vertex permutations.
uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

}  // namespace

UnstructLevelSched prepare_run_schedule(const UnstructLevelSched& base, uint32_t perm_seed,
                                        bool merge_levels_mutant) {
  UnstructLevelSched out = base;
  if (merge_levels_mutant) {
    // Deliberate DAG mutant: collapse all levels into one single level in REVERSED vertex order,
    // breaking RAW/WAR serial dependency edges deterministically.
    out.level_ptr.clear();
    out.level_ptr.push_back(0);
    out.level_ptr.push_back(static_cast<int32_t>(out.level_verts.size()));
    std::reverse(out.level_verts.begin(), out.level_verts.end());
    out.max_width = static_cast<int32_t>(out.level_verts.size());
    return out;
  }
  if (perm_seed != 0u) {
    uint32_t rng = perm_seed;
    const int32_t nl = out.nlevels();
    for (int32_t l = 0; l < nl; ++l) {
      const int32_t lo = out.level_ptr[static_cast<size_t>(l)];
      const int32_t hi = out.level_ptr[static_cast<size_t>(l + 1)];
      for (int32_t i = hi - 1; i > lo; --i) {
        const int32_t j = lo + static_cast<int32_t>(xorshift32(rng) % static_cast<uint32_t>(i - lo + 1));
        std::swap(out.level_verts[static_cast<size_t>(i)], out.level_verts[static_cast<size_t>(j)]);
      }
    }
  }
  return out;
}

bool unstruct_solve_cpu(const UnstructCase& c, UnstructState* state, const UnstructRunOpts& opts,
                        UnstructSolveStats* stats, std::string* err) {
  if (!state) {
    if (err) *err = "unstruct_solve_cpu: null state";
    return false;
  }
  if (!kUnstructMutantsEnabled && opts.mutant != kUnsMutNone) {
    if (err) *err = "unstruct_solve_cpu: mutants disabled in release build";
    return false;
  }
  if (!c.p.have_wavage || !std::isfinite(c.p.wavage) || c.p.wavage != real(0.0f)) {
    if (err)
      *err = "unstruct_solve_cpu: fail-closed on missing/non-zero/non-finite WAVAGE (anti-GSE SwanGSECorr not admitted)";
    return false;
  }

  const auto t0 = std::chrono::steady_clock::now();
  UnstructParams p = c.p;
  if constexpr (kUnstructMutantsEnabled) p.mutant = opts.mutant;
  const int32_t nv = p.nverts;
  const int32_t nb = p.nb;
  const int32_t itermx = (opts.max_iters_override > 0) ? opts.max_iters_override : p.itermx;

  if (state->ac2.size() != static_cast<size_t>(nv) * static_cast<size_t>(nb) ||
      state->compda.size() != static_cast<size_t>(nv) * static_cast<size_t>(p.mcmvar)) {
    if (err) *err = "unstruct_solve_cpu: state buffer size mismatch";
    return false;
  }

  // Convergence arrays initialized identically to SwanCompUnstruc.ftn90:424-429
  std::vector<real> hscurr(static_cast<size_t>(nv), real(0.0f));
  std::vector<real> hsprev(static_cast<size_t>(nv), real(99999.0f));
  std::vector<real> hsdifc(static_cast<size_t>(nv), real(0.0f));
  std::vector<real> tmcurr(static_cast<size_t>(nv), real(0.0f));
  std::vector<real> tmprev(static_cast<size_t>(nv), real(0.0f));
  std::vector<real> tmdifc(static_cast<size_t>(nv), real(0.0f));

  std::vector<uint8_t> active = c.active;
  std::vector<int32_t> updated(static_cast<size_t>(p.nnz), 0);
  std::vector<real> slot(static_cast<size_t>(c.ws.total_reals), real(0.0f));
  unsigned long long counters[kUnsNumCounters] = {};

  UnstructDeviceViews v{};
  v.p = p;
  v.ws = c.ws;
  v.vcell_ptr = c.vcell_ptr.data();
  v.vcell = c.vcell.data();
  v.vnextcell = c.vnextcell.data();
  v.vmarker = c.vmarker.data();
  v.vert_x = c.vert_x.data();
  v.vert_y = c.vert_y.data();
  v.coslat = c.coslat.empty() ? nullptr : c.coslat.data();
  v.tanlat = c.tanlat.empty() ? nullptr : c.tanlat.data();
  v.cells = c.cells.data();
  v.spcsig = c.spcsig.data();
  v.spcdir_th = c.spcdir_th.data();
  v.ecos = c.ecos.data();
  v.esin = c.esin.data();
  v.coscos = c.coscos.data();
  v.sincos = c.sincos.data();
  v.sinsin = c.sinsin.data();
  v.sigpow = c.sigpow.data();
  v.wind_pts = c.wind_pts.empty() ? nullptr : c.wind_pts.data();
  v.af11 = c.af11.empty() ? nullptr : c.af11.data();
  v.qtl1 = c.qtl1.empty() ? nullptr : c.qtl1.data();
  v.qtl2 = c.qtl2.empty() ? nullptr : c.qtl2.data();
  v.ac2 = state->ac2.data();
  v.ac1 = c.init_ac1.empty() ? nullptr : c.init_ac1.data();
  v.compda = state->compda.data();
  v.active = active.data();
  v.updated = updated.data();
  v.hscurr = hscurr.data();
  v.hsprev = hsprev.data();
  v.hsdifc = hsdifc.data();
  v.tmcurr = tmcurr.data();
  v.tmprev = tmprev.data();
  v.tmdifc = tmdifc.data();
  v.slots = slot.data();
  v.n_slots = 1;
  v.counters = counters;

  const bool merge_mut = kUnstructMutantsEnabled && (opts.mutant == kUnsMutDropDagEdge);
  std::vector<UnstructLevelSched> swp_scheds(static_cast<size_t>(p.nsweep));
  for (int32_t s = 0; s < p.nsweep; ++s) {
    swp_scheds[static_cast<size_t>(s)] = prepare_run_schedule(
        c.sweep_scheds[static_cast<size_t>(s)],
        opts.perm_seed ? (opts.perm_seed + static_cast<uint32_t>(s * 17)) : 0u, merge_mut);
  }
  const UnstructLevelSched swp1_sched = prepare_run_schedule(
      c.sweep1_sched, opts.perm_seed ? (opts.perm_seed + 997u) : 0u, merge_mut);

  UnstructSolveStats st;
  st.backend = "cpu";
  SerialLane lane;

  const bool fguess_on = (p.fguess != 0) && !(kUnstructMutantsEnabled && opts.mutant == kUnsMutDisableFguess);

  for (int32_t iter = 1; iter <= itermx; ++iter) {
    // Per-iteration COMPDA zeroing (SwanCompUnstruc.ftn90:683-712)
    if (p.itriad > 0) {
      if (p.jursel >= 0) std::fill_n(v.compda + static_cast<int64_t>(p.jursel) * nv, nv, real(0.0f));
      if (p.jbiph >= 0) std::fill_n(v.compda + static_cast<int64_t>(p.jbiph) * nv, nv, real(0.0f));
    }
    if (p.jqb >= 0) std::fill_n(v.compda + static_cast<int64_t>(p.jqb) * nv, nv, real(0.0f));

    // Reset updated flags; tag & zero inactive vertices (SwanCompUnstruc.ftn90:790-811)
    std::fill(updated.begin(), updated.end(), 0);
    for (int32_t iv = 0; iv < nv; ++iv) {
      if (active[static_cast<size_t>(iv)] == 0u) {
        for (int32_t k = c.vcell_ptr[static_cast<size_t>(iv)]; k < c.vcell_ptr[static_cast<size_t>(iv + 1)]; ++k) {
          updated[static_cast<size_t>(k)] = c.vcell[static_cast<size_t>(k)] + 1;
        }
        std::fill_n(v.ac2 + static_cast<int64_t>(iv) * nb, nb, real(0.0f));
      }
    }

    // Effective fguess settings for iter == 1 (SwanCompUnstruc.ftn90:731-766)
    UnstructSweepArgs sa{};
    sa.iter = iter;
    if (fguess_on && iter == 1) {
      sa.eff_iwind = 2;
      sa.eff_iwcap = 0;
      sa.eff_iquad = 0;
      sa.eff_pn20 = real(1.0e22f);
      sa.eff_pn30 = real(0.0f);
    } else {
      sa.eff_iwind = p.iwind;
      sa.eff_iwcap = p.iwcap;
      sa.eff_iquad = p.iquad;
      sa.eff_pn20 = p.pnums[19];
      sa.eff_pn30 = p.pnums[29];
    }

    // Number of sweeps for this iteration (SwanCompUnstruc.ftn90:827-835)
    const int32_t n = (iter < p.itswp || p.fulcir == 0) ? p.nsweep : 1;
    sa.n_sweeps = n;
    real sdir = math::detail::add_f(p.asort, math::detail::div_f(p.pi, static_cast<real>(n)));
    const real sdir_step = math::detail::div_f(p.pi2, static_cast<real>(n));

    for (int32_t swpdir = 1; swpdir <= n; ++swpdir) {
      sa.swpdir = swpdir;
      sa.sdir = sdir;
      const UnstructLevelSched& sched = (n == 1) ? swp1_sched : swp_scheds[static_cast<size_t>(swpdir - 1)];
      const int32_t nl = sched.nlevels();
      for (int32_t l = 0; l < nl; ++l) {
        const int32_t lo = sched.level_ptr[static_cast<size_t>(l)];
        const int32_t hi = sched.level_ptr[static_cast<size_t>(l + 1)];
        for (int32_t idx = lo; idx < hi; ++idx) {
          const int32_t ivert0 = sched.level_verts[static_cast<size_t>(idx)];
          unstruct_solve_vertex<kUnstructMutantsEnabled>(&v, ivert0, sa, slot.data(), lane);
        }
      }
      sdir = math::detail::add_f(sdir, sdir_step);
    }

    // Convergence check (SwanCompUnstruc.ftn90:1484-1515)
    real* delhs = (p.jdhs >= 0) ? (v.compda + static_cast<int64_t>(p.jdhs) * nv) : nullptr;
    real* deltm = (p.jdtm >= 0) ? (v.compda + static_cast<int64_t>(p.jdtm) * nv) : nullptr;
    int32_t nwetp = 0;
    int32_t npacc = 0;
    if (p.stop_mode == 0) {
      real hsmean = real(0.0f), tmmean = real(0.0f);
      for (int32_t iv = 0; iv < nv; ++iv) {
        if (active[static_cast<size_t>(iv)] != 0u) {
          ++nwetp;
          hsmean = math::detail::add_f(hsmean, hscurr[static_cast<size_t>(iv)]);
          tmmean = math::detail::add_f(tmmean, tmcurr[static_cast<size_t>(iv)]);
        }
      }
      if (nwetp > 0) {
        hsmean = math::detail::div_f(hsmean, static_cast<real>(nwetp));
        tmmean = math::detail::div_f(tmmean, static_cast<real>(nwetp));
      }
      for (int32_t iv = 0; iv < nv; ++iv) {
        npacc += unstruct_conv_accur_vertex(iv, p.mdc, p.msc, p.pi2, p.frintf, p.ddir,
                                            p.pnums[0], p.pnums[14], p.pnums[15], hsmean, tmmean,
                                            active[static_cast<size_t>(iv)], v.spcsig, v.ac2,
                                            hscurr.data(), tmcurr.data(), delhs, deltm);
      }
    } else {
      for (int32_t iv = 0; iv < nv; ++iv) {
        if (active[static_cast<size_t>(iv)] != 0u) ++nwetp;
        npacc += unstruct_conv_stopc_vertex(iv, p.mdc, p.msc, p.pi2, p.frintf, p.ddir,
                                            p.pnums[0], p.pnums[1], p.pnums[2], p.pnums[14], p.pnums[15],
                                            active[static_cast<size_t>(iv)], v.spcsig, v.ac2,
                                            hscurr.data(), hsprev.data(), hsdifc.data(),
                                            tmcurr.data(), tmprev.data(), tmdifc.data(), delhs, deltm);
      }
    }
    real accur = unstruct_conv_pct(npacc, nwetp);
    if (iter == 1) accur = real(-9999.0f);

    st.log.push_back(UnstructIterLog{iter, accur, nwetp, npacc, n});
    st.iterations = iter;
    if (accur >= p.pnums[3]) break;
  }

  const auto t1 = std::chrono::steady_clock::now();
  st.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  for (int32_t i = 0; i < kUnsNumCounters; ++i) st.counters[i] = static_cast<uint64_t>(counters[i]);
  if (stats) *stats = std::move(st);
  return true;
}

}  // namespace unstruct
}  // namespace swg
