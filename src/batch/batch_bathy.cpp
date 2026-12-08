// Host loops of the update_bathymetry() point functions (lane m2-inverse-engine): the CPU backend's update and the
// reference the CUDA kernels (batch_bathy.cu) are checked against. Same single-source functions (batch_bathy.h).
#include <cstring>

#include "batch/batch_exec.h"

#ifndef SWG_BATCH_MUTANTS
#define SWG_BATCH_MUTANTS 0
#endif

namespace swg {
namespace batch {

// swgbatch (release) compiles every engine source with SWG_BATCH_MUTANTS = 0: no mutant arm exists in its objects;
// swgbatch_val (validation tools only) compiles them again with SWG_BATCH_MUTANTS = 1.
bool batch_mutants_compiled() { return SWG_BATCH_MUTANTS != 0; }

void update_set_cpu(const BPlan& p, const float* botlev, int32_t layout, float wlev, float cfbot, real* dep2, real* kw, real* cg, real* s2,
                    SbotEntry* sbot, TTaskState* const ts[4], int64_t cnt[kBNumCounters]) {
  const int32_t np = p.np, msc = p.msc;
  int32_t c[kBNumCounters];
  // DEP2 = JDP1 = BOTLEV + WLEV (swanmain.ftn:5152-5172); slot 1 keeps the base value (permanent mask)
  for (int32_t k = 0; k < np; ++k) {
    if (k == 0) {
      dep2[0] = p.dep_slot1;
      if (dep2[0] > p.depmin) cnt[kBCntSlot1Wet] += 1;
      continue;
    }
    const int32_t node = p.knode[static_cast<size_t>(k)];
    const float bot = layout == 0 ? botlev[node] : botlev[k];
    if (!b_finite(bot)) cnt[kBCntNonFinite] += 1;
    dep2[k] = bathy_depth(bot, wlev);
    if (!b_finite(dep2[k])) cnt[kBCntNonFinite] += 1;
    if (dep2[k] > p.depmin) cnt[kBCntWet] += 1;
  }
  const real* sig = p.spec.data();
  for (int32_t k = 0; k < np; ++k) {
    for (int32_t is = 0; is < msc; ++is) {
      std::memset(c, 0, sizeof c);
      const BathyEntry e = bathy_entry(dep2[k], sig[is], p.grav, p.depmin, p.ibot, cfbot, c, p.mutant);
      const size_t i = static_cast<size_t>(k) * static_cast<size_t>(msc) + static_cast<size_t>(is);
      kw[i] = e.kw;
      cg[i] = e.cg;
      s2[i] = e.s2;
      if (sbot) sbot[i] = SbotEntry{e.facb, e.sbot_on};
      for (int32_t j = 0; j < kBNumCounters; ++j) cnt[j] += c[j];
    }
  }
  const real* ecos = p.spec.data() + 4 * msc;
  const real* esin = ecos + p.mdc;
  for (int s = 0; s < 4; ++s) {
    for (int32_t t = 0; t < p.ntasks[s]; ++t) {
      std::memset(c, 0, sizeof c);
      ts[s][t] = bathy_task_state(p.bgeo[s][static_cast<size_t>(t)], p.btp, dep2, dep2, cg, msc, ecos, esin, c, p.mutant);
      for (int32_t j = 0; j < kBNumCounters; ++j) cnt[j] += c[j];
    }
  }
}

}  // namespace batch
}  // namespace swg
