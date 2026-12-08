// Point-phase replay (design §6, D1): every recorded point task of an oracle savepoint file is re-run
// (on the cpu lane, or on a given executor = the device kernel) from its recorded ENTRY versions (stencil spectra and columns as the oracle saw them),
// stopped after each phase, and compared bit for bit with the oracle's phase records. The first
// divergences are reported with step, iteration, sweep, serial rank, phase and bin.
//
// The reader fails closed (second-pass critic, finding 4). Before any task is replayed the point records
// of the solve are checked as a whole: strict group grammar (entry.stencil ... exit.COMPDA, no record
// outside a group, no second entry while a group is open, no duplicate field, one key per group, no open
// group at the end), the exact group census of the fixture's selection (every `every`-th serial rank from
// `every_offset`, iterations pt_iter_lo..pt_iter_hi, all sweeps; coordinates = the oracle's visit record)
// and the exact ordered field census of every group with kind and ORDERED extents. A violation is an
// error (replay_points returns false). Non-finite FP32 words in a compared array (either side) or in an
// entry version are counted and fail the replay before any comparison; integer words are not judged.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "point/swgsp.h"
#include "point/tcase.h"
#include "point/texec.h"

namespace swg {

struct PointReplayOptions {
  int32_t isolve = 1;      // solve of the savepoint file that matches the capsule
  int32_t mutant = 0;      // kMut* of the kernel
  int32_t max_report = 8;  // divergences listed
  // null: the cpu lane runs in place. Else every task runs through this executor's replay_task
  // (created for one case on the same tables) — the device kernel judged phase by phase.
  TExec* exec = nullptr;
  // Guard fixture (a deck outside the admitted space, e.g. time-dependent depth): compare the entry,
  // selection and SPROSD records only; the later phases of such a deck are not the slice's code.
  bool guard_only = false;
  // Selection the fixture was recorded with (tests/m1a/mkfixtures.sh: SWG_SP_EVERY=53,7 SWG_SP_PT_ITERS=1:2
  // SWG_SP_PT_SWEEPS=all). every = 0: the group census is not checked (files recorded with SWG_SP_POINTS;
  // the report then says group_census "unchecked" — never a gate fixture).
  int32_t every = 53, every_offset = 7, pt_iter_lo = 1, pt_iter_hi = 2;
};

struct PointReplayReport {
  int64_t visits = 0, slot1_visits = 0, tasks = 0;
  int64_t checks = 0, values = 0, mismatches = 0, masked_q1 = 0;
  int64_t nonfinite = 0;                 // non-finite FP32 words in compared arrays / entry versions (must be 0)
  int64_t groups = 0, fields = 0;        // point record groups and records whose kind and shape were checked
  bool group_census_exact = false;       // the groups are exactly those of the selection
  // branch witnesses (task classes met in the fixture)
  int64_t n_dry = 0, n_noupwind = 0, n_nobins = 0, n_active = 0, n_pred = 0, n_sordup = 0, n_bsbt = 0, n_downgraded = 0,
          n_cadzero = 0, n_refr = 0, n_rot_geom = 0, n_dep1_ne_dep2 = 0,
          n_guard_dep = 0;  // tasks whose SPROSD depth guard differs between DEP1 and DEP2
  unsigned long long counters[kTNumCounters] = {};
  unsigned long long witness[kTNumWitness + 1] = {};  // per-arm witnesses of the complete task runs (cpu lane); last: reads across thread groups without a barrier
  std::vector<std::string> first;  // first divergences
};

bool replay_points(const TInput& in, const TTables& tab, const SpFile& sp, const PointReplayOptions& opt,
                   PointReplayReport* rep, std::string* err);

std::string point_replay_json(const PointReplayReport& r);
extern const char* const kTWitnessName[kTNumWitness];

}  // namespace swg
