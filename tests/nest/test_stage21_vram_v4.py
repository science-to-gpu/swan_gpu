#!/usr/bin/env python3
"""End-to-end verification & benchmark suite for lane stage21-vram-v4 (incl. Critique #9 C1-C3 & P2-2..P2-5).

Covers all 3 pillars on dev-host (sm_61) with 0 IEEE-754 bit diffs vs pinned serial SWAN 41.51 (bbd80445):
  1. SMEM-resident DISSURF-only (`dsxs_fast`: JDSXS + JDISS + JLEAK) in M1PosFast (`m3_ladds_dissurf`
     JONSWAP/Collins/Madsen, Tenerife `bs_ds`, `canairy_nest` `with_dissurf`, `kM1MutSurfDis` mutant catch,
     `DISSURF+DISBOT` isolation).
  2. Heterogeneous depth-epoch (`ndepth = G = B`) `M1PosExec` on CUDA (`graph`, `levels`, `queue`) and CPU,
     plus P2-3 (`ndepth > 1 && !dev_conv_` refusal) and P2-4 (`CudaM1PosExec<true>` helper parity).
  3. Pipelined multi-thread `swg-serve` Stage-21 v4 (`heterogeneous_wlev`, `prep_threads`, `max_tile="auto"`,
     dynamic `/proc/meminfo` `max_pin_bytes` & `tile_limited_by`/`slot_pin_bytes`/`pinned_total`/`graph_updates`
     telemetry, pinned double-buffered async H2D, `format="inpgrid"` with `-0.0f` wind + `wet_mask` + `with_dissurf`,
     `H mod B != 0` + 2nd `run_stage21` on same executor with `graph_rebuilds == 0`, fail-closed negative probes
     incl. Critique #7 F4 legacy capsule refusal text & real VRAM OOM rollback, live Stage-21 mutants under
     `heterogeneous_wlev=true`, C1 raw-state matrix on `AC2/JDSXS/JDISS/JLEAK/QB/ACCUR`, C2 6 deletion-sensitive
     mutants killed on `G=B` & `SMEM-DISSURF`, C3 budget/occupancy/concurrency checks, and `sm_61`-labeled benchmark JSON).

Subcommands:
  --mode stage   CPU-only fixture staging & pinned serial SWAN 41.51 reference runs (on SWG_CPUS).
  --mode drive   GPU-locked verification, C1-C3 harness, negative probes, and sm_61 benchmark JSON.
  --mode all     stage then drive (only when already inside scripts/gpu_run.sh).
"""
import argparse
import copy
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests", "lib"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import swg_evidence as ev  # noqa: E402
from gate_stage21_batch import (  # noqa: E402
    BOUNDSPEC_FILES,
    DYN_HOURS,
    QTY_7,
    QTY_8,
    WLEVS_16,
    WLEVS_CAN4,
    ServeClient,
    crc32_file,
    dyn_bottom_spec,
    env_cpus,
    make_boundspec_deck,
    make_canairy_deck,
    mat_compare,
    pinned_sha,
    print_removed_rc,
    run_parallel_cpu,
)
from stage21_wind_probe_kit import f32_exact, fmt32  # noqa: E402


C1_C2_HARNESS_CPP = r'''
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "capsule/capsule.h"
#include "nest/stage21_batch.h"
#include "point/m1pos_case.h"
#include "point/m1pos_exec.h"
#include "point/m1pos_solve.h"
#include "point/swgsp.h"

using namespace swg;
using namespace swg::nest;

namespace {

uint32_t fbits(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  return u;
}

float u32_to_f32(uint32_t u) {
  float x = 0.f;
  std::memcpy(&x, &u, 4);
  return x;
}

std::vector<uint8_t> read_file_bytes(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct LoadedCap {
  Capsule cap;
  M1PosInput in;
  M1PosTables base_tab;
  M1PosRebindTemplate tpl;
  std::vector<float> base_compda;
  std::vector<float> base_ac2;
  std::vector<float> botlev;
  Stage21BaseMeta meta;
};

bool load_cap(const std::string& path, bool need_tpl, LoadedCap* out, std::string* err, bool force_generic = false) {
  if (!out->cap.load(path, err)) return false;
  if (!load_m1pos_input(CapsuleSource(out->cap), &out->in, err)) return false;
  M1PosBuildOptions bopt;
  bopt.force_generic_adddis = force_generic;
  if (!build_m1pos_tables(out->in, bopt, &out->base_tab, err)) return false;
  if (need_tpl) {
    if (!m1pos_rebind_template_build(out->in, &out->base_tab, &out->tpl, err)) return false;
  }
  const TInput& t = out->in.t;
  out->base_compda.assign(t.compda, t.compda + static_cast<size_t>(t.mcgrd) * t.mcmvar);
  out->base_ac2.assign(t.ac2, t.ac2 + static_cast<size_t>(t.mcgrd) * t.nbins());
  std::string se = stage21_validate_base(out->cap, out->in, &out->meta);
  if (!se.empty()) {
    out->meta = Stage21BaseMeta{};
    out->meta.jdp1 = t.jdp1;
    out->meta.jdp2 = t.jdp2;
    out->meta.jdp3 = 1;
    (void)out->cap.get_i32("JDP3", &out->meta.jdp3);
    out->meta.jbotlv = 0;
    (void)out->cap.get_i32("JBOTLV", &out->meta.jbotlv);
  }
  if (out->meta.jbotlv >= 2 && out->meta.jbotlv <= t.mcmvar) {
    const float* b = out->base_compda.data() + static_cast<size_t>(out->meta.jbotlv - 1) * t.mcgrd;
    out->botlev.assign(b, b + t.mcgrd);
  }
  return true;
}

struct SlotCase {
  float wlev = 0.f;
  std::vector<int32_t> kgrpnt;
  std::vector<float> compda;
  std::vector<float> ac2;
  M1PosTables tab;
  M1PosForcing frc;
  std::vector<real> cols_in;
};

bool build_slot_case(const LoadedCap& lc, const Stage21InBottom* inbot, float wlev, const std::string& mask_path,
                     SlotCase* sc, std::string* err, bool force_generic = false) {
  const TInput& t = lc.in.t;
  const int32_t np = t.mcgrd;
  sc->wlev = wlev;
  sc->compda = lc.base_compda;
  sc->ac2 = lc.base_ac2;
  std::vector<float> bot = lc.botlev;
  if (!mask_path.empty()) {
    std::vector<uint8_t> mb = read_file_bytes(mask_path);
    if (static_cast<int32_t>(mb.size()) != t.mxc * t.myc) {
      *err = "bad mask size";
      return false;
    }
    Stage21WetMaskBind bind;
    std::string be = stage21_bind_wet_mask(t.mxc, t.myc, np, t.oned != 0, t.kgrpnt, t.bgridp, lc.meta.nbgrpt, mb.data(), &bind);
    if (!be.empty()) { *err = be; return false; }
    sc->kgrpnt = std::move(bind.kgrpnt_h);
    if (inbot) {
      std::vector<float> scr;
      be = stage21_botlev_svalqi(*inbot, mb.data(), t.mxc, t.myc, np, sc->kgrpnt.data(), t.xcgrid, t.ycgrid, bot.data(), &scr);
      if (!be.empty()) { *err = be; return false; }
      if (lc.meta.jbotlv >= 2 && lc.meta.jbotlv <= t.mcmvar) {
        std::memcpy(sc->compda.data() + static_cast<size_t>(lc.meta.jbotlv - 1) * np, bot.data(),
                    static_cast<size_t>(np) * sizeof(float));
      }
    }
  } else {
    sc->kgrpnt.assign(t.kgrpnt, t.kgrpnt + static_cast<size_t>(t.mxc) * t.myc);
  }
  stage21_apply_wlev(bot.data(), np, wlev, lc.meta.jdp1, lc.meta.jdp2, lc.meta.jdp3, sc->compda.data());
  if (!mask_path.empty()) {
    stage21_apply_inactive_dep(sc->kgrpnt.data(), t.mxc * t.myc, np, lc.meta.jdp1, lc.meta.jdp2, lc.meta.jdp3, sc->compda.data());
  }
  M1PosInput in_h = lc.in;
  in_h.t.xcgrid = lc.in.t.xcgrid;
  in_h.t.ycgrid = lc.in.t.ycgrid;
  in_h.t.spcsig = lc.in.t.spcsig;
  in_h.t.spcdir = lc.in.t.spcdir;
  in_h.t.compda = sc->compda.data();
  in_h.t.kgrpnt = sc->kgrpnt.data();
  in_h.t.grid.kgrpnt = sc->kgrpnt.data();
  sc->tab = lc.base_tab;
  M1PosRebindScratch rscr;
  M1PosBuildOptions bopt;
  bopt.force_generic_adddis = force_generic;
  std::string why;
  if (!m1pos_fast_rebind(lc.tpl, in_h, bopt, &sc->tab, &rscr, &why)) {
    *err = "m1pos_fast_rebind failed: " + why;
    return false;
  }
  if (sc->tab.base.iwind != 0) {
    const float* wx = in_h.varwi ? (sc->compda.data() + static_cast<size_t>(in_h.jwx2 - 1) * np) : nullptr;
    const float* wy = in_h.varwi ? (sc->compda.data() + static_cast<size_t>(in_h.jwy2 - 1) * np) : nullptr;
    if (!build_m1pos_forcing(in_h, sc->tab.t, wx, wy, in_h.u10, in_h.wdic, in_h.varwi, &sc->frc, err)) return false;
  }
  sc->cols_in.assign(static_cast<size_t>(sc->tab.base.ncols_dev) * np, 0.f);
  const int32_t jcol[kNumCols] = {t.jhs, t.jubot, t.jpbot, t.jqb, t.jursel, t.jbiph};
  for (int32_t c = 0; c < kNumCols; ++c)
    std::memcpy(sc->cols_in.data() + static_cast<size_t>(c) * np, sc->compda.data() + static_cast<size_t>(jcol[c] - 1) * np,
                static_cast<size_t>(np) * sizeof(float));
  for (int32_t i = 0; i < sc->tab.nextra; ++i)
    std::memcpy(sc->cols_in.data() + static_cast<size_t>(kNumCols + i) * np,
                sc->compda.data() + static_cast<size_t>(sc->tab.extra_j[i] - 1) * np,
                static_cast<size_t>(np) * sizeof(float));
  return true;
}

struct RawOut {
  std::vector<real> ac2;
  std::vector<float> compda;            // full materialized COMPDA(1..np, 1..MCMVAR): [(j-1)*np + k]
  int32_t mcmvar = 0;
  std::vector<int32_t> active_slots;    // 0-based active computational nodes mapped from serial KGRPNT
  std::vector<int32_t> active_ser_slots;// matching 0-based serial KGRPNT slots (for bit-flip self-tests)
  int32_t iters = 0;
  std::vector<float> accur_log;
  std::vector<uint32_t> iaccur_log;     // exact IEEE-754 float32 bits of REAL(IACCUR) (zero rounding!)
  std::vector<uint32_t> wetgrd_log;     // exact IEEE-754 float32 bits of REAL(WETGRD) (zero rounding!)
};

// Load pristine serial SWAN 41.51 ground truth from an attested SWGSP savepoint (iter.AC2, ALL j=1..MCMVAR
// of iter.COMPDA, solve.KGRPNT, and the complete per-iteration iter.log + iter.conv accuracy sequence —
// failing closed on missing/duplicate/bad-size/non-finite iter.log or iter.conv and preserving raw float32 bits!).
bool load_sp_truth(const std::string& sp_path, const LoadedCap& lc, const int32_t* kgrpnt_gpu, RawOut* ref, std::string* err) {
  SpFile sp;
  if (!sp.open(sp_path, err)) return false;
  const TInput& t = lc.in.t;
  const int32_t np_base = t.mcgrd;
  const int32_t nb = t.nbins();
  const size_t ngrid = static_cast<size_t>(t.mxc) * static_cast<size_t>(t.myc);
  const SpRecord* kg_rec = sp.first("solve.KGRPNT");
  if (!kg_rec) { *err = "savepoint missing solve.KGRPNT: " + sp_path; return false; }
  std::vector<int32_t> kg_ser;
  if (!sp.read_i32(*kg_rec, &kg_ser, err)) return false;
  if (kg_ser.size() != ngrid) { *err = "solve.KGRPNT size mismatch"; return false; }

  const int32_t* kg_g = kgrpnt_gpu ? kgrpnt_gpu : t.kgrpnt;
  std::map<int32_t, const SpRecord*> log_rec, conv_rec, ac2_rec, cd_rec;
  int32_t max_it = 0;
  for (const SpRecord& r : sp.records()) {
    if (r.name == "iter.log") {
      if (r.iter <= 0) { *err = "invalid iter.log iter <= 0"; return false; }
      if (!log_rec.emplace(r.iter, &r).second) { *err = "duplicate iter.log for iter " + std::to_string(r.iter); return false; }
      if (r.iter > max_it) max_it = r.iter;
    } else if (r.name == "iter.conv") {
      if (r.iter <= 0) { *err = "invalid iter.conv iter <= 0"; return false; }
      if (!conv_rec.emplace(r.iter, &r).second) { *err = "duplicate iter.conv for iter " + std::to_string(r.iter); return false; }
    } else if (r.name == "iter.AC2") {
      if (r.iter <= 0) { *err = "invalid iter.AC2 iter <= 0"; return false; }
      if (!ac2_rec.emplace(r.iter, &r).second) { *err = "duplicate iter.AC2 for iter " + std::to_string(r.iter); return false; }
    } else if (r.name == "iter.COMPDA") {
      if (r.iter <= 0) { *err = "invalid iter.COMPDA iter <= 0"; return false; }
      if (!cd_rec.emplace(r.iter, &r).second) { *err = "duplicate iter.COMPDA for iter " + std::to_string(r.iter); return false; }
    }
  }
  if (max_it <= 0 || !ac2_rec.count(max_it) || !cd_rec.count(max_it)) {
    *err = "savepoint missing final iter.AC2/iter.COMPDA: " + sp_path;
    return false;
  }
  for (const auto& kv : conv_rec)
    if (kv.first > max_it) { *err = "savepoint trailing iter.conv past max_it: iter " + std::to_string(kv.first); return false; }
  for (const auto& kv : ac2_rec)
    if (kv.first > max_it) { *err = "savepoint trailing iter.AC2 past max_it: iter " + std::to_string(kv.first); return false; }
  for (const auto& kv : cd_rec)
    if (kv.first > max_it) { *err = "savepoint trailing iter.COMPDA past max_it: iter " + std::to_string(kv.first); return false; }
  for (int32_t it = 1; it <= max_it; ++it) {
    if (!log_rec.count(it)) { *err = "savepoint missing iter.log for iter " + std::to_string(it); return false; }
    if (!conv_rec.count(it)) { *err = "savepoint missing iter.conv for iter " + std::to_string(it); return false; }
  }
  if (log_rec.size() != static_cast<size_t>(max_it) || conv_rec.size() != log_rec.size()) {
    *err = "savepoint iter.conv/iter.log count mismatch";
    return false;
  }
  ref->iters = max_it;
  ref->accur_log.clear();
  ref->iaccur_log.clear();
  ref->wetgrd_log.clear();
  for (int32_t it = 1; it <= max_it; ++it) {
    std::vector<float> lg, cv;
    if (!sp.read_f32(*log_rec[it], &lg, err) || lg.size() != 5) { *err = "bad iter.log"; return false; }
    if (!sp.read_f32(*conv_rec[it], &cv, err) || cv.size() != 6) { *err = "bad iter.conv"; return false; }
    for (float v : lg)
      if (!std::isfinite(v)) { *err = "non-finite iter.log at iter " + std::to_string(it); return false; }
    for (float v : cv)
      if (!std::isfinite(v)) { *err = "non-finite iter.conv at iter " + std::to_string(it); return false; }
    if (fbits(cv[4]) != fbits(lg[1])) {
      *err = "iter.conv ACCUR != iter.log ACCUR at iter " + std::to_string(it);
      return false;
    }
    ref->accur_log.push_back(lg[1]);
    ref->iaccur_log.push_back(fbits(cv[1]));
    ref->wetgrd_log.push_back(fbits(cv[2]));
  }

  const SpRecord& ar = *ac2_rec[max_it];
  const SpRecord& cr = *cd_rec[max_it];
  const int32_t np_ser = ar.shape[2];
  const int32_t mcmvar_ser = cr.shape[1];
  if (ar.shape[0] != t.mdc || ar.shape[1] != t.msc || cr.shape[0] != np_ser || mcmvar_ser != t.mcmvar) {
    *err = "savepoint AC2/COMPDA shape or MCMVAR mismatch";
    return false;
  }
  std::vector<float> ser_ac2, ser_cd;
  if (!sp.read_f32(ar, &ser_ac2, err) || !sp.read_f32(cr, &ser_cd, err)) return false;

  ref->ac2.assign(static_cast<size_t>(np_base) * nb, 0.f);
  ref->compda.assign(static_cast<size_t>(mcmvar_ser) * np_base, 0.f);
  ref->mcmvar = mcmvar_ser;
  ref->active_slots.clear();
  ref->active_ser_slots.clear();

  std::vector<uint8_t> seen(static_cast<size_t>(np_base), 0);
  for (size_t g = 0; g < ngrid; ++g) {
    const int32_t ks = kg_ser[g];
    const int32_t kg = kg_g[g];
    if ((ks > 1) != (kg > 1)) {
      *err = "serial KGRPNT wet topology mismatch at cell " + std::to_string(g);
      return false;
    }
    if (ks <= 1) continue;
    const int32_t ks0 = ks - 1, kg0 = kg - 1;
    if (ks0 < 0 || ks0 >= np_ser || kg0 < 0 || kg0 >= np_base) { *err = "KGRPNT index out of range"; return false; }
    if (seen[kg0]) continue;
    seen[kg0] = 1;
    ref->active_slots.push_back(kg0);
    ref->active_ser_slots.push_back(ks0);
    std::memcpy(ref->ac2.data() + static_cast<size_t>(kg0) * nb,
                ser_ac2.data() + static_cast<size_t>(ks0) * nb,
                static_cast<size_t>(nb) * sizeof(float));
    for (int32_t j = 1; j <= mcmvar_ser; ++j) {
      ref->compda[static_cast<size_t>(j - 1) * np_base + kg0] = ser_cd[static_cast<size_t>(j - 1) * np_ser + ks0];
    }
  }
  return !ref->active_slots.empty();
}

struct RawDiffs {
  int64_t ac2 = 0, dsxs = 0, diss = 0, leak = 0, qb = 0, other_cols = 0;
  int64_t iter_diff = 0, accur_seq_diff = 0, iaccur_seq_diff = 0, wetgrd_seq_diff = 0;
  int32_t first_other_j = 0;
  int32_t cols_compared = 0;
  int64_t total() const {
    return ac2 + dsxs + diss + leak + qb + other_cols + iter_diff + accur_seq_diff + iaccur_seq_diff + wetgrd_seq_diff;
  }
};

// Compare EVERY real materialized COMPDA column j = 2..MCMVAR (skipping ONLY SWAN's unread dummy sink j == 1)
// plus AC2 and the complete per-iteration (ACCUR, IACCUR, WETGRD) sequence!
RawDiffs compare_raw(const RawOut& a, const RawOut& b, const M1PosInput& in, const M1PosTables& tab) {
  RawDiffs d;
  d.iter_diff = (a.iters != b.iters) ? 1 : 0;
  if (a.accur_log.size() != b.accur_log.size()) {
    d.accur_seq_diff = 1;
  } else {
    for (size_t i = 0; i < a.accur_log.size(); ++i)
      if (fbits(a.accur_log[i]) != fbits(b.accur_log[i])) ++d.accur_seq_diff;
  }
  if (a.iaccur_log.size() != b.iaccur_log.size()) {
    d.iaccur_seq_diff = 1;
  } else {
    for (size_t i = 0; i < a.iaccur_log.size(); ++i)
      if (a.iaccur_log[i] != b.iaccur_log[i]) ++d.iaccur_seq_diff;
  }
  if (a.wetgrd_log.size() != b.wetgrd_log.size()) {
    d.wetgrd_seq_diff = 1;
  } else {
    for (size_t i = 0; i < a.wetgrd_log.size(); ++i)
      if (a.wetgrd_log[i] != b.wetgrd_log[i]) ++d.wetgrd_seq_diff;
  }
  const int32_t np = in.t.mcgrd;
  const int32_t nb = tab.t.mdc * tab.t.msc;
  const int32_t mcmvar = in.t.mcmvar;
  d.cols_compared = (mcmvar >= 2) ? (mcmvar - 1) : 0;
  if (a.mcmvar != mcmvar || b.mcmvar != mcmvar ||
      a.compda.size() != static_cast<size_t>(mcmvar) * np ||
      b.compda.size() != static_cast<size_t>(mcmvar) * np) {
    d.other_cols = 1;
    return d;
  }
  const int32_t j_dsxs = in.jtgt[kM1TgtDSXS];
  const int32_t j_diss = in.jtgt[kM1TgtDISS];
  const int32_t j_leak = in.jtgt[kM1TgtLEAK];
  const int32_t j_qb = in.t.jqb;
  for (int32_t k : b.active_slots) {
    const size_t aoff = static_cast<size_t>(k) * nb;
    for (int32_t bi = 0; bi < nb; ++bi)
      if (fbits(a.ac2[aoff + bi]) != fbits(b.ac2[aoff + bi])) ++d.ac2;
    for (int32_t j = 2; j <= mcmvar; ++j) {
      const size_t off = static_cast<size_t>(j - 1) * np + k;
      if (fbits(a.compda[off]) != fbits(b.compda[off])) {
        if (j == j_dsxs) ++d.dsxs;
        else if (j == j_diss) ++d.diss;
        else if (j == j_leak) ++d.leak;
        else if (j == j_qb) ++d.qb;
        else {
          ++d.other_cols;
          if (d.first_other_j == 0) d.first_other_j = j;
        }
      }
    }
  }
  return d;
}

void fill_log(const std::vector<TIterRecord>& lg, RawOut* out) {
  out->iters = static_cast<int32_t>(lg.size());
  out->accur_log.clear();
  out->iaccur_log.clear();
  out->wetgrd_log.clear();
  for (const TIterRecord& r : lg) {
    out->accur_log.push_back(r.accur);
    out->iaccur_log.push_back(fbits(static_cast<float>(r.iaccur)));
    out->wetgrd_log.push_back(fbits(static_cast<float>(r.wetgrd)));
  }
}

bool solve_batch(const LoadedCap& lc, const std::vector<const SlotCase*>& slots, const std::string& backend,
                 const std::string& executor, const std::string& mapping, int32_t cap_b, bool mutants, int32_t mut_id,
                 bool do_second_run, std::vector<RawOut>* out1, std::vector<RawOut>* out2,
                 uint64_t* arena_bytes_out, uint64_t* graph_rebuilds_out, std::string* err, TExecReport* rep_out = nullptr) {
  M1PosTables tab_create = lc.base_tab;
  tab_create.base.mutant = mut_id;
  std::unique_ptr<M1PosExec> ex = make_m1pos_exec(backend, tab_create.mode, mutants, err);
  if (!ex) return false;
  TExecSpec spec;
  spec.ncase = cap_b;
  spec.tab = &tab_create.t;
  spec.spcsig = lc.in.t.spcsig;
  spec.ac1 = false;
  spec.executor = executor;
  spec.mapping = mapping;
  spec.budget_bytes = uint64_t(8ull << 30);
  M1PosExecOptions eopt;
  eopt.canary = kM1CanaryNone;
  eopt.frozen_p = true;
  eopt.adddis_path = kM1AdddisPathAuto;
  eopt.nforcing = cap_b;
  eopt.ndepth = (cap_b > 1) ? cap_b : 1;
  if (!ex->create_m1pos(spec, tab_create, eopt, err)) return false;
  if (arena_bytes_out) *arena_bytes_out = ex->report().arena_bytes;
  if (rep_out) *rep_out = ex->report();

  auto run_one = [&](const std::vector<const SlotCase*>& cur, std::vector<RawOut>* out) -> bool {
    const int32_t B = static_cast<int32_t>(cur.size());
    for (int32_t j = 0; j < B; ++j) {
      if (!ex->upload_depth_slot(j, cur[j]->tab, err)) return false;
      if (tab_create.base.iwind != 0) {
        if (!ex->upload_forcing(j, cur[j]->frc, err)) return false;
      }
      if (!ex->upload_state(j, cur[j]->ac2.data(), nullptr, err)) return false;
      if (!ex->upload_m1cols(j, cur[j]->cols_in.data(), err)) return false;
    }
    if (!ex->reset_counters(err)) return false;
    M1PosSolveConfig scfg;
    scfg.frozen_p = true;
    for (int32_t j = 0; j < B; ++j) scfg.initial_active.push_back(j);
    M1PosSolver solver(lc.in, tab_create, ex.get(), scfg, cap_b);
    if (!solver.begin(err) || !solver.run(err)) return false;
    out->resize(B);
    const int32_t np = lc.in.t.mcgrd;
    const size_t n_ac2 = static_cast<size_t>(np) * lc.in.t.nbins();
    const size_t n_cols = static_cast<size_t>(tab_create.base.ncols_dev) * np;
    std::vector<real> devcols(n_cols);
    for (int32_t j = 0; j < B; ++j) {
      (*out)[j].ac2.resize(n_ac2);
      (*out)[j].mcmvar = lc.in.t.mcmvar;
      (*out)[j].compda = cur[j]->compda;
      if (!ex->download_state(j, (*out)[j].ac2.data(), nullptr, nullptr, err)) return false;
      if (!ex->download_m1cols(j, devcols.data(), err)) return false;
      if (!solver.materialize(j, devcols.data(), solver.iters_begun(j), solver.iters_done(j), (*out)[j].compda.data(),
                              err, cur[j]->tab.t.conv_mask.data()))
        return false;
      fill_log(solver.log(j), &(*out)[j]);
    }
    return true;
  };

  const uint64_t gr0 = ex->graph_rebuilds();
  if (!run_one(slots, out1)) return false;
  if (do_second_run && out2) {
    // 2nd solve on SAME loaded executor with H mod B != 0 (3 active slots for B=8, 1 active slot for B=4)
    std::vector<const SlotCase*> sub;
    const size_t nsub = (cap_b >= 8 && slots.size() >= 3) ? 3 : 1;
    for (size_t k = 0; k < nsub; ++k) sub.push_back(slots[slots.size() - nsub + k]);
    if (!run_one(sub, out2)) return false;
  }
  if (graph_rebuilds_out) *graph_rebuilds_out = ex->graph_rebuilds() - gr0;
  return true;
}

bool solve_single_exec(const LoadedCap& lc, const SlotCase* sc, const std::string& backend,
                       const std::string& executor, const std::string& mapping, RawOut* out, std::string* err,
                       TExecReport* rep_out = nullptr) {
  const M1PosTables& tab = sc ? sc->tab : lc.base_tab;
  std::unique_ptr<M1PosExec> ex = make_m1pos_exec(backend, tab.mode, false, err);
  if (!ex) return false;
  TExecSpec spec;
  spec.ncase = 1;
  spec.tab = &tab.t;
  spec.spcsig = lc.in.t.spcsig;
  spec.ac1 = false;
  spec.executor = executor;
  spec.mapping = mapping;
  spec.budget_bytes = uint64_t(4ull << 30);
  M1PosExecOptions eopt;
  eopt.frozen_p = true;
  eopt.nforcing = 1;
  eopt.ndepth = 1;
  if (!ex->create_m1pos(spec, tab, eopt, err)) return false;
  if (rep_out) *rep_out = ex->report();
  if (sc && tab.base.iwind != 0 && !ex->upload_forcing(0, sc->frc, err)) return false;
  const real* ac2_p = sc ? sc->ac2.data() : lc.base_ac2.data();
  std::vector<real> cols_in;
  if (sc) {
    cols_in = sc->cols_in;
  } else {
    const TInput& t = lc.in.t;
    const int32_t np = t.mcgrd;
    cols_in.assign(static_cast<size_t>(tab.base.ncols_dev) * np, 0.f);
    const int32_t jcol[kNumCols] = {t.jhs, t.jubot, t.jpbot, t.jqb, t.jursel, t.jbiph};
    for (int32_t c = 0; c < kNumCols; ++c)
      std::memcpy(cols_in.data() + static_cast<size_t>(c) * np, lc.base_compda.data() + static_cast<size_t>(jcol[c] - 1) * np,
                  static_cast<size_t>(np) * sizeof(float));
    for (int32_t i = 0; i < tab.nextra; ++i)
      std::memcpy(cols_in.data() + static_cast<size_t>(kNumCols + i) * np,
                  lc.base_compda.data() + static_cast<size_t>(tab.extra_j[i] - 1) * np,
                  static_cast<size_t>(np) * sizeof(float));
  }
  if (!ex->upload_state(0, ac2_p, nullptr, err)) return false;
  if (!ex->upload_m1cols(0, cols_in.data(), err)) return false;
  if (!ex->reset_counters(err)) return false;
  M1PosInput in_h = lc.in;
  if (sc) { in_h.t.compda = sc->compda.data(); in_h.t.kgrpnt = sc->kgrpnt.data(); in_h.t.grid.kgrpnt = sc->kgrpnt.data(); }
  M1PosSolveConfig scfg;
  scfg.frozen_p = true;
  M1PosSolver solver(in_h, tab, ex.get(), scfg, 1);
  if (!solver.begin(err) || !solver.run(err)) return false;
  const int32_t np = lc.in.t.mcgrd;
  out->ac2.resize(static_cast<size_t>(np) * lc.in.t.nbins());
  out->mcmvar = lc.in.t.mcmvar;
  out->compda = sc ? sc->compda : lc.base_compda;
  std::vector<real> devcols(static_cast<size_t>(tab.base.ncols_dev) * np);
  if (!ex->download_state(0, out->ac2.data(), nullptr, nullptr, err)) return false;
  if (!ex->download_m1cols(0, devcols.data(), err)) return false;
  if (!solver.materialize(0, devcols.data(), solver.iters_begun(0), solver.iters_done(0), out->compda.data(), err,
                          sc ? sc->tab.t.conv_mask.data() : nullptr))
    return false;
  fill_log(solver.log(0), out);
  return true;
}

// A7-1: Column accumulation overflow from finite dis2/sum_d (JDSXS or JDISS) -> kM1CntNonFinite > 0 & fail closed!
// Works identically on BOTH fast (dsxs_fast) AND generic (force_generic_adddis=true -> kM1ModeAdddis) paths!
bool test_a7_col_overflow(const LoadedCap& lc, const SlotCase& sc, const RawOut& ref, const std::string& backend,
                          bool target_diss, uint64_t* nf_cnt_out, std::string* fail_err_out) {
  std::string err;
  M1PosTables tab = sc.tab;
  tab.base.ddir = 1.0e37f;
  std::unique_ptr<M1PosExec> ex = make_m1pos_exec(backend, tab.mode, false, &err);
  if (!ex) { *fail_err_out = err; return false; }
  TExecSpec spec;
  spec.ncase = 1; spec.tab = &tab.t; spec.spcsig = lc.in.t.spcsig;
  spec.executor = "levels"; spec.mapping = (backend == "cuda") ? "warp" : "cta";
  spec.budget_bytes = uint64_t(4ull << 30);
  M1PosExecOptions eopt; eopt.frozen_p = true; eopt.nforcing = 1; eopt.ndepth = 1;
  if (!ex->create_m1pos(spec, tab, eopt, &err)) { *fail_err_out = err; return false; }
  if (tab.base.iwind != 0 && !ex->upload_forcing(0, sc.frc, &err)) { *fail_err_out = err; return false; }
  if (!ex->upload_state(0, sc.ac2.data(), nullptr, &err)) { *fail_err_out = err; return false; }
  if (!ex->upload_m1cols(0, sc.cols_in.data(), &err)) { *fail_err_out = err; return false; }
  if (!ex->reset_counters(&err)) { *fail_err_out = err; return false; }
  M1PosInput in_h = lc.in;
  in_h.t.compda = sc.compda.data(); in_h.t.kgrpnt = sc.kgrpnt.data(); in_h.t.grid.kgrpnt = sc.kgrpnt.data();
  M1PosSolveConfig scfg; scfg.frozen_p = true; scfg.force_iterations = 1;
  M1PosSolver solver(in_h, tab, ex.get(), scfg, 1);
  if (!solver.begin(&err) || !solver.begin_iteration(&err) || !solver.sweep(0, &err)) { *fail_err_out = err; return false; }
  unsigned long long cnt0[kM1NumCounters] = {};
  (void)ex->m1_counters(0, cnt0, &err);
  if (cnt0[kM1CntNonFinite] != 0) { *fail_err_out = "unexpected non_finite before seeding column"; return false; }
  const int32_t np = lc.in.t.mcgrd;
  std::vector<real> cols(static_cast<size_t>(tab.base.ncols_dev) * np);
  if (!ex->download_m1cols(0, cols.data(), &err)) { *fail_err_out = err; return false; }
  const int32_t dc = target_diss ? tab.base.tgt[kM1TgtDISS] : tab.base.tgt[kM1TgtDSXS];
  const int32_t ref_j = target_diss ? lc.in.jtgt[kM1TgtDISS] : lc.in.jtgt[kM1TgtDSXS];
  int32_t seeded = 0;
  for (int32_t k : ref.active_slots) {
    const float rv = ref.compda[static_cast<size_t>(ref_j - 1) * np + k];
    if (rv != 0.f && std::isfinite(rv)) {
      cols[static_cast<size_t>(dc) * np + k] = (rv < 0.f) ? -3.4028234e38f : 3.4028234e38f;
      ++seeded;
    }
  }
  if (seeded == 0) { *fail_err_out = "no nonzero active point found to seed overflow"; return false; }
  if (!ex->upload_m1cols(0, cols.data(), &err)) { *fail_err_out = err; return false; }
  bool ok_step = solver.sweep(1, &err) && solver.sweep(2, &err) && solver.sweep(3, &err) && solver.end_iteration(&err);
  bool ok_fin = ok_step ? solver.finish(&err) : false;
  unsigned long long cnt[kM1NumCounters] = {};
  std::string cerr;
  (void)ex->m1_counters(0, cnt, &cerr);
  *nf_cnt_out = cnt[kM1CntNonFinite];
  *fail_err_out = err;
  return (!ok_fin) && (*nf_cnt_out > 0) && (err.find("non_finite") != std::string::npos);
}

// A7-2: Folded-sum overflow from strictly finite per-bin terms (works on BOTH fast AND generic kM1ModeAdddis!)
bool test_a7_fold_sum_overflow(const LoadedCap& lc, const SlotCase& sc, const std::string& backend,
                               uint64_t* nf_cnt_out, std::string* fail_err_out,
                               int32_t adddis_path = kM1AdddisPathAuto, float ddir_ov = 1.0e37f,
                               float frintf_ov = 3.0f, float ac2_scale = 50.0f, uint64_t* serial_cnt_out = nullptr) {
  std::string err;
  M1PosTables tab = sc.tab;
  tab.base.ddir = ddir_ov;
  tab.base.frintf = frintf_ov;
  std::vector<float> ac2_big(sc.ac2.size());
  for (size_t i = 0; i < sc.ac2.size(); ++i) ac2_big[i] = sc.ac2[i] * ac2_scale;
  std::unique_ptr<M1PosExec> ex = make_m1pos_exec(backend, tab.mode, false, &err);
  if (!ex) { *fail_err_out = err; return false; }
  TExecSpec spec;
  spec.ncase = 1; spec.tab = &tab.t; spec.spcsig = lc.in.t.spcsig;
  spec.executor = "levels"; spec.mapping = (backend == "cuda") ? "warp" : "cta";
  spec.budget_bytes = uint64_t(4ull << 30);
  M1PosExecOptions eopt; eopt.frozen_p = true; eopt.nforcing = 1; eopt.ndepth = 1; eopt.adddis_path = adddis_path;
  if (!ex->create_m1pos(spec, tab, eopt, &err)) { *fail_err_out = err; return false; }
  if (tab.base.iwind != 0 && !ex->upload_forcing(0, sc.frc, &err)) { *fail_err_out = err; return false; }
  if (!ex->upload_state(0, ac2_big.data(), nullptr, &err)) { *fail_err_out = err; return false; }
  if (!ex->upload_m1cols(0, sc.cols_in.data(), &err)) { *fail_err_out = err; return false; }
  if (!ex->reset_counters(&err)) { *fail_err_out = err; return false; }
  M1PosInput in_h = lc.in;
  in_h.t.compda = sc.compda.data(); in_h.t.kgrpnt = sc.kgrpnt.data(); in_h.t.grid.kgrpnt = sc.kgrpnt.data();
  M1PosSolveConfig scfg; scfg.frozen_p = true; scfg.force_iterations = 1;
  M1PosSolver solver(in_h, tab, ex.get(), scfg, 1);
  bool ok_run = solver.begin(&err) && solver.run(&err);
  unsigned long long cnt[kM1NumCounters] = {};
  std::string cerr;
  (void)ex->m1_counters(0, cnt, &cerr);
  *nf_cnt_out = cnt[kM1CntNonFinite];
  if (serial_cnt_out) *serial_cnt_out = cnt[kM1CntAdddisSerial];
  *fail_err_out = err;
  return (!ok_run) && (*nf_cnt_out > 0) && (err.find("non_finite") != std::string::npos);
}

// A7-3: Generic ADDDIS serial JLEAK non-finite guard (seeded +Inf triggers auto serial fallback -> kM1CntNonFinite!)
bool test_a7_gen_jleak_inf(const LoadedCap& lc, const SlotCase& sc, const RawOut& ref, const std::string& backend,
                           uint64_t* nf_cnt_out, uint64_t* ser_cnt_out, std::string* fail_err_out) {
  std::string err;
  M1PosTables tab = sc.tab;
  std::unique_ptr<M1PosExec> ex = make_m1pos_exec(backend, tab.mode, false, &err);
  if (!ex) { *fail_err_out = err; return false; }
  TExecSpec spec;
  spec.ncase = 1; spec.tab = &tab.t; spec.spcsig = lc.in.t.spcsig;
  spec.executor = "levels"; spec.mapping = (backend == "cuda") ? "warp" : "cta";
  spec.budget_bytes = uint64_t(4ull << 30);
  M1PosExecOptions eopt; eopt.frozen_p = true; eopt.nforcing = 1; eopt.ndepth = 1;
  if (!ex->create_m1pos(spec, tab, eopt, &err)) { *fail_err_out = err; return false; }
  if (tab.base.iwind != 0 && !ex->upload_forcing(0, sc.frc, &err)) { *fail_err_out = err; return false; }
  if (!ex->upload_state(0, sc.ac2.data(), nullptr, &err)) { *fail_err_out = err; return false; }
  if (!ex->upload_m1cols(0, sc.cols_in.data(), &err)) { *fail_err_out = err; return false; }
  if (!ex->reset_counters(&err)) { *fail_err_out = err; return false; }
  M1PosInput in_h = lc.in;
  in_h.t.compda = sc.compda.data(); in_h.t.kgrpnt = sc.kgrpnt.data(); in_h.t.grid.kgrpnt = sc.kgrpnt.data();
  M1PosSolveConfig scfg; scfg.frozen_p = true; scfg.force_iterations = 1;
  M1PosSolver solver(in_h, tab, ex.get(), scfg, 1);
  if (!solver.begin(&err) || !solver.begin_iteration(&err) || !solver.sweep(0, &err)) { *fail_err_out = err; return false; }
  const int32_t np = lc.in.t.mcgrd;
  std::vector<real> cols(static_cast<size_t>(tab.base.ncols_dev) * np);
  if (!ex->download_m1cols(0, cols.data(), &err)) { *fail_err_out = err; return false; }
  const int32_t dc = tab.base.tgt[kM1TgtLEAK];
  if (dc < 0 || ref.active_slots.empty()) { *fail_err_out = "no JLEAK column or active slot"; return false; }
  cols[static_cast<size_t>(dc) * np + ref.active_slots[0]] = std::numeric_limits<float>::infinity();
  if (!ex->upload_m1cols(0, cols.data(), &err)) { *fail_err_out = err; return false; }
  bool ok_step = solver.sweep(1, &err) && solver.sweep(2, &err) && solver.sweep(3, &err) && solver.end_iteration(&err);
  bool ok_fin = ok_step ? solver.finish(&err) : false;
  unsigned long long cnt[kM1NumCounters] = {};
  std::string cerr;
  (void)ex->m1_counters(0, cnt, &cerr);
  *nf_cnt_out = cnt[kM1CntNonFinite];
  *ser_cnt_out = cnt[kM1CntAdddisSerial];
  *fail_err_out = err;
  return (!ok_fin) && (*nf_cnt_out > 0) && (*ser_cnt_out > 0) && (err.find("non_finite") != std::string::npos);
}

// P2-3 dummy executor with ndepth() == 2 and has_device_conv() == false
class DummyNoDevConvExec final : public M1PosExec {
 public:
  bool create_m1pos(const TExecSpec&, const M1PosTables&, const M1PosExecOptions&, std::string*) override { return true; }
  bool upload_forcing(int32_t, const M1PosForcing&, std::string*) override { return true; }
  bool upload_m1cols(int32_t, const real*, std::string*) override { return true; }
  bool download_m1cols(int32_t, real*, std::string*) override { return true; }
  bool set_iter_params(int32_t, const TParams&, const M1PosParams&, std::string*) override { return true; }
  bool m1_counters(int32_t, unsigned long long[kM1NumCounters], std::string*) override { return true; }
  void set_options(const M1PosExecOptions&) override {}
  int32_t ncols_dev() const override { return kNumCols; }
  int32_t slot_reals() const override { return 0; }
  M1PosMode mode() const override { return kM1ModeFast; }
  int32_t ndepth() const override { return 2; }
  bool has_device_conv() const override { return false; }
  bool upload_state(int32_t, const real*, const real*, std::string*) override { return true; }
  bool download_state(int32_t, real*, real*, real*, std::string*) override { return true; }
  bool set_active(const int32_t*, int32_t, std::string*, const int32_t*) override { return true; }
  int32_t active_count() const override { return 0; }
  bool reset_counters(std::string*) override { return true; }
  bool zero_cols(uint32_t, std::string*) override { return true; }
  bool sweep(int, const TParams&, const int32_t*, std::string*) override { return true; }
  bool sweep_batch(int, const int32_t*, std::string*) override { return true; }
  bool moments(real*, std::string*) override { return true; }
  bool case_counters(int32_t, unsigned long long[kTNumCounters], FirstDiag*, std::string*) override { return true; }
  const char* name() const override { return "dummy_no_dev_conv"; }
  bool counters(unsigned long long[kTNumCounters], std::string*) override { return true; }
  uint64_t launches() const override { return 0; }
  void destroy() override {}
  TExecReport report() const override { return TExecReport{}; }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 23) {
    std::fprintf(stderr, "usage: c1_c2_harness <bs_ds> <bs_no> <m3_db> <bot.f32> <c10> <c25> <c60> <c25s> "
                         "<sp_ds0..4> <sp_no0..3> <sp_db0..3> <out.json>\n");
    return 2;
  }
  const std::string p_ds = argv[1], p_no = argv[2], p_db = argv[3], p_bot = argv[4];
  const std::string p_c10 = argv[5], p_c25 = argv[6], p_c60 = argv[7], p_c25s = argv[8];
  std::string sp_ds[5], sp_no[4], sp_db[4];
  for (int i = 0; i < 5; ++i) sp_ds[i] = argv[9 + i];
  for (int i = 0; i < 4; ++i) sp_no[i] = argv[14 + i];
  for (int i = 0; i < 4; ++i) sp_db[i] = argv[18 + i];
  const std::string p_out = argv[22];

  std::string err;
  LoadedCap lc_ds, lc_no, lc_db, lc_ds_gen;
  if (!load_cap(p_ds, true, &lc_ds, &err, false) || !load_cap(p_no, true, &lc_no, &err, false) ||
      !load_cap(p_db, true, &lc_db, &err, false) || !load_cap(p_ds, true, &lc_ds_gen, &err, true)) {
    std::fprintf(stderr, "load_cap failed: %s\n", err.c_str());
    return 2;
  }
  std::vector<uint8_t> braw = read_file_bytes(p_bot);
  std::vector<float> bvals(braw.size() / 4);
  std::memcpy(bvals.data(), braw.data(), braw.size());
  Stage21InBottom inbot;
  float xoffs = 0.f, yoffs = 0.f;
  lc_ds.cap.get_f32("XOFFS", &xoffs);
  lc_ds.cap.get_f32("YOFFS", &yoffs);
  std::string be = stage21_inbottom_make(-16.82, 27.99, 0.0, 314, 245, 0.000509554140127389, 0.0004489795918367469,
                                         -999.0, xoffs, yoffs, lc_ds.in.t.mxc, lc_ds.in.t.myc, std::move(bvals), &inbot);
  if (!be.empty()) { std::fprintf(stderr, "inbottom failed: %s\n", be.c_str()); return 2; }

  const float wlevs[5] = {-0.85f, -0.45f, -0.15f, 0.25f, 0.80f};
  const std::string masks[5] = {p_c10, p_c25, p_c60, p_c25s, ""};
  SlotCase ds_slots[5];
  for (int i = 0; i < 5; ++i) {
    if (!build_slot_case(lc_ds, &inbot, wlevs[i], masks[i], &ds_slots[i], &err, false)) {
      std::fprintf(stderr, "build ds slot %d failed: %s\n", i, err.c_str());
      return 2;
    }
  }
  SlotCase ds_gen_slot0;
  if (!build_slot_case(lc_ds_gen, &inbot, wlevs[0], masks[0], &ds_gen_slot0, &err, true)) {
    std::fprintf(stderr, "build ds_gen slot 0 failed: %s\n", err.c_str());
    return 2;
  }
  SlotCase no_slots[4];
  for (int i = 0; i < 4; ++i) {
    if (!build_slot_case(lc_no, &inbot, wlevs[i], masks[i], &no_slots[i], &err, false)) {
      std::fprintf(stderr, "build no slot %d failed: %s\n", i, err.c_str());
      return 2;
    }
  }
  const float db_wlevs[4] = {0.0f, -0.35f, 0.35f, 1.25f};
  SlotCase db_slots[4];
  for (int i = 0; i < 4; ++i) {
    if (!build_slot_case(lc_db, nullptr, db_wlevs[i], "", &db_slots[i], &err, false)) {
      std::fprintf(stderr, "build db slot %d failed: %s\n", i, err.c_str());
      return 2;
    }
  }

  // --- A1 Ground truth: Pristine serial SWAN 41.51 savepoints (.swgsp, provenance-verified vs bbd80445!)
  RawOut ref_ds[5], ref_no[4], ref_db[4];
  for (int i = 0; i < 5; ++i) {
    if (!load_sp_truth(sp_ds[i], lc_ds, ds_slots[i].kgrpnt.data(), &ref_ds[i], &err)) {
      std::fprintf(stderr, "load_sp_truth ds[%d] failed: %s\n", i, err.c_str()); return 2;
    }
  }
  for (int i = 0; i < 4; ++i) {
    if (!load_sp_truth(sp_no[i], lc_no, no_slots[i].kgrpnt.data(), &ref_no[i], &err)) {
      std::fprintf(stderr, "load_sp_truth no[%d] failed: %s\n", i, err.c_str()); return 2;
    }
  }
  for (int i = 0; i < 4; ++i) {
    if (!load_sp_truth(sp_db[i], lc_db, db_slots[i].kgrpnt.data(), &ref_db[i], &err)) {
      std::fprintf(stderr, "load_sp_truth db[%d] failed: %s\n", i, err.c_str()); return 2;
    }
  }

  std::string js = "{";
  bool all_ok = true;
  std::mutex chk_mu;
  auto add_check = [&](const std::string& nm, bool ok, const std::string& detail) {
    std::lock_guard<std::mutex> lk(chk_mu);
    if (!ok) all_ok = false;
    if (js.size() > 1) js += ",";
    js += "\"" + nm + "\":{\"pass\":" + std::string(ok ? "true" : "false") + detail + "}";
    std::fprintf(stdout, "[c1c2 %s] %s %s\n", ok ? "PASS" : "FAIL", nm.c_str(), detail.c_str());
    std::fflush(stdout);
  };
  std::vector<std::function<void()>> cpu_jobs;

  const bool distinct_iters = (ref_ds[0].iters != ref_ds[2].iters || ref_ds[0].iters != ref_ds[4].iters ||
                               ref_ds[0].wetgrd_log.back() != ref_ds[2].wetgrd_log.back());
  const bool db_distinct = (ref_db[0].wetgrd_log.back() != ref_db[3].wetgrd_log.back() &&
                            ref_db[0].iters != ref_db[3].iters &&
                            fbits(ref_db[0].accur_log.back()) != fbits(ref_db[1].accur_log.back()));
  add_check("c1_setup_serial_sp_distinct_masks_and_dsxs_jdiss_jleak",
            lc_ds.base_tab.base.dsxs_fast == 1 && lc_ds.base_tab.base.tgt[kM1TgtDSXS] >= 0 &&
            lc_ds.base_tab.base.tgt[kM1TgtDISS] >= 0 && lc_ds.base_tab.base.tgt[kM1TgtLEAK] >= 0 &&
            lc_ds_gen.base_tab.mode == kM1ModeAdddis && lc_ds_gen.base_tab.base.dsxs_fast == 0 &&
            lc_db.base_tab.mode == kM1ModeAdddis && distinct_iters && db_distinct,
            ",\"mcmvar_ds\":" + std::to_string(lc_ds.in.t.mcmvar) +
            ",\"mcmvar_db\":" + std::to_string(lc_db.in.t.mcmvar) +
            ",\"iters\":[" + std::to_string(ref_ds[0].iters) + "," + std::to_string(ref_ds[1].iters) + "," +
            std::to_string(ref_ds[2].iters) + "," + std::to_string(ref_ds[3].iters) + "," + std::to_string(ref_ds[4].iters) +
            "],\"db_wetgrd\":[" + std::to_string(static_cast<int32_t>(u32_to_f32(ref_db[0].wetgrd_log.back()))) + "," +
            std::to_string(static_cast<int32_t>(u32_to_f32(ref_db[1].wetgrd_log.back()))) + "," +
            std::to_string(static_cast<int32_t>(u32_to_f32(ref_db[2].wetgrd_log.back()))) + "," +
            std::to_string(static_cast<int32_t>(u32_to_f32(ref_db[3].wetgrd_log.back()))) + "]");

  // --- A1 Negative self-tests: prove 1-bit flips in ANY real COMPDA col j=2..MCMVAR (incl. j=8 JDP2, j=4 JQB,
  //     j=2 JDISS, j=JDHS) AND 1-bit flips in iter=2 iter.conv IACCUR (+4) & WETGRD (+8) inside real .swgsp
  //     copies on disk are caught, and missing iter.conv fails closed!
  {
    const std::string scratch_sp = p_out + ".a1_scratch.swgsp";
    SpFile sp0;
    std::string sperr;
    const SpRecord* cr0 = nullptr;
    const SpRecord* cv_last = nullptr;
    const SpRecord* cv_iter2 = nullptr;
    int32_t max_it0 = 0;
    if (sp0.open(sp_ds[0], &sperr)) {
      for (const SpRecord& r : sp0.records()) {
        if (r.name == "iter.COMPDA" && r.iter >= max_it0) { max_it0 = r.iter; cr0 = &r; }
        if (r.name == "iter.conv" && r.iter == 2) cv_iter2 = &r;
      }
      for (const SpRecord& r : sp0.records())
        if (r.name == "iter.conv" && r.iter == max_it0) cv_last = &r;
    }
    const std::vector<uint8_t> sp_bytes = read_file_bytes(sp_ds[0]);
    const int32_t ks0 = ref_ds[0].active_ser_slots.empty() ? 0 : ref_ds[0].active_ser_slots[0];
    const int32_t np_ser0 = cr0 ? cr0->shape[0] : 0;
    auto run_flip = [&](const std::string& nm, int32_t col_j, int want_bucket) {
      bool ok = false;
      int64_t tot = -1, bkt = -1;
      int32_t foj = 0;
      if (cr0 && col_j >= 2 && col_j <= cr0->shape[1] && !sp_bytes.empty()) {
        std::vector<uint8_t> mod = sp_bytes;
        const size_t byte_off = static_cast<size_t>(cr0->offset) +
                                (static_cast<size_t>(col_j - 1) * static_cast<size_t>(np_ser0) + static_cast<size_t>(ks0)) * 4u;
        if (byte_off + 4 <= mod.size()) {
          uint32_t u = 0;
          std::memcpy(&u, mod.data() + byte_off, 4);
          u ^= 1u;
          std::memcpy(mod.data() + byte_off, &u, 4);
          {
            std::ofstream sf(scratch_sp, std::ios::binary);
            sf.write(reinterpret_cast<const char*>(mod.data()), static_cast<std::streamsize>(mod.size()));
          }
          RawOut rf;
          std::string lerr;
          if (load_sp_truth(scratch_sp, lc_ds, ds_slots[0].kgrpnt.data(), &rf, &lerr)) {
            RawDiffs df = compare_raw(ref_ds[0], rf, lc_ds.in, lc_ds.base_tab);
            tot = df.total();
            foj = df.first_other_j;
            if (want_bucket == 0) bkt = df.other_cols;
            else if (want_bucket == 1) bkt = df.qb;
            else if (want_bucket == 2) bkt = df.diss;
            ok = (tot == 1 && bkt == 1);
          }
          std::remove(scratch_sp.c_str());
        }
      }
      add_check(nm, ok, ",\"col_j\":" + std::to_string(col_j) + ",\"total_diffs\":" + std::to_string(tot) +
                        ",\"bucket_diffs\":" + std::to_string(bkt) + ",\"first_other_j\":" + std::to_string(foj));
    };
    run_flip("a1_neg_compda_bitflip_j8_jdp2", lc_ds.in.t.jdp2, 0);
    run_flip("a1_neg_compda_bitflip_j4_jqb", lc_ds.in.t.jqb, 1);
    run_flip("a1_neg_compda_bitflip_j2_jdiss", lc_ds.in.jtgt[kM1TgtDISS], 2);
    run_flip("a1_neg_compda_bitflip_jdhs", lc_ds.in.t.jdhs, 0);

    // Exact 1-bit flip in iter=2 iter.conv payload +4 (IACCUR) and +8 (WETGRD) MUST each score 1 diff!
    auto run_conv_flip = [&](const std::string& nm, size_t payload_off, bool is_wetgrd) {
      bool ok = false;
      int64_t tot = -1, fld = -1;
      std::string lerr;
      if (cv_iter2 && !sp_bytes.empty()) {
        std::vector<uint8_t> mod = sp_bytes;
        const size_t byte_off = static_cast<size_t>(cv_iter2->offset) + payload_off;
        if (byte_off + 4 <= mod.size()) {
          uint32_t u = 0;
          std::memcpy(&u, mod.data() + byte_off, 4);
          u ^= 1u;
          std::memcpy(mod.data() + byte_off, &u, 4);
          {
            std::ofstream sf(scratch_sp, std::ios::binary);
            sf.write(reinterpret_cast<const char*>(mod.data()), static_cast<std::streamsize>(mod.size()));
          }
          RawOut rf;
          if (load_sp_truth(scratch_sp, lc_ds, ds_slots[0].kgrpnt.data(), &rf, &lerr)) {
            RawDiffs df = compare_raw(ref_ds[0], rf, lc_ds.in, lc_ds.base_tab);
            tot = df.total();
            fld = is_wetgrd ? df.wetgrd_seq_diff : df.iaccur_seq_diff;
            ok = (tot == 1 && fld == 1);
          }
          std::remove(scratch_sp.c_str());
        }
      }
      add_check(nm, ok, ",\"payload_off\":" + std::to_string(payload_off) + ",\"total_diffs\":" + std::to_string(tot) +
                        ",\"field_diffs\":" + std::to_string(fld) + (lerr.empty() ? "" : (",\"err\":\"" + lerr + "\"")));
    };
    run_conv_flip("a1_neg_conv_bitflip_iter2_iaccur", 4u, false);
    run_conv_flip("a1_neg_conv_bitflip_iter2_wetgrd", 8u, true);

    bool noconv_ok = false;
    std::string nc_err;
    if (cv_last && cv_last->offset >= 112 && !sp_bytes.empty()) {
      std::vector<uint8_t> mod = sp_bytes;
      const size_t name_off = static_cast<size_t>(cv_last->offset - 112 + 8);
      if (name_off + 9 <= mod.size() && std::memcmp(mod.data() + name_off, "iter.conv", 9) == 0) {
        std::memcpy(mod.data() + name_off, "iter.xnv ", 9);
        {
          std::ofstream sf(scratch_sp, std::ios::binary);
          sf.write(reinterpret_cast<const char*>(mod.data()), static_cast<std::streamsize>(mod.size()));
        }
        RawOut rf;
        const bool loaded = load_sp_truth(scratch_sp, lc_ds, ds_slots[0].kgrpnt.data(), &rf, &nc_err);
        noconv_ok = (!loaded) && (nc_err.find("missing iter.conv") != std::string::npos);
        std::remove(scratch_sp.c_str());
      }
    }
    add_check("a1_neg_missing_iter_conv_fails_closed", noconv_ok, ",\"err\":\"" + nc_err + "\"");

    // Trailing iter.conv at iter = max_it + 1 (valid, NaN cv[1], and shortened n1=1/nbytes=4) MUST all fail closed!
    auto run_trailing_conv = [&](const std::string& nm, int mode) {
      // mode: 0=valid copy, 1=NaN cv[1], 2=shortened n1=1, nbytes=4
      bool ok = false;
      bool sp_opened = false;
      std::string terr;
      if (cv_iter2 && cv_iter2->offset >= 112 && !sp_bytes.empty() && !sp0.records().empty()) {
        const size_t hdr_off = static_cast<size_t>(cv_iter2->offset - 112);
        const size_t pay_off = static_cast<size_t>(cv_iter2->offset);
        if (pay_off + 24 <= sp_bytes.size()) {
          std::vector<uint8_t> mod = sp_bytes;
          unsigned char hdr[112];
          std::memcpy(hdr, sp_bytes.data() + hdr_off, 112);
          int32_t it_new = max_it0 + 1;
          std::memcpy(hdr + 40 + 8 * 4, &it_new, 4);  // w[8] = iter
          int64_t next_seq = sp0.records().back().seq + 1;
          std::memcpy(hdr + 96, &next_seq, 8);
          std::vector<uint8_t> pay(sp_bytes.begin() + pay_off, sp_bytes.begin() + pay_off + 24);
          if (mode == 1) {
            float nan_v = std::numeric_limits<float>::quiet_NaN();
            std::memcpy(pay.data() + 4, &nan_v, 4);
          } else if (mode == 2) {
            int32_t n1 = 1;
            int64_t nb4 = 4;
            std::memcpy(hdr + 40 + 3 * 4, &n1, 4);  // w[3] = shape[0] = 1
            std::memcpy(hdr + 104, &nb4, 8);        // nbytes = 4
            pay.resize(4);
          }
          mod.insert(mod.end(), hdr, hdr + 112);
          mod.insert(mod.end(), pay.begin(), pay.end());
          {
            std::ofstream sf(scratch_sp, std::ios::binary);
            sf.write(reinterpret_cast<const char*>(mod.data()), static_cast<std::streamsize>(mod.size()));
          }
          SpFile chk;
          std::string chk_err;
          sp_opened = chk.open(scratch_sp, &chk_err);
          RawOut rf;
          const bool loaded = load_sp_truth(scratch_sp, lc_ds, ds_slots[0].kgrpnt.data(), &rf, &terr);
          ok = sp_opened && (!loaded) && (terr.find("trailing iter.conv") != std::string::npos);
          std::remove(scratch_sp.c_str());
        }
      }
      add_check(nm, ok, ",\"sp_opened\":" + std::string(sp_opened ? "true" : "false") + ",\"err\":\"" + terr + "\"");
    };
    run_trailing_conv("a1_neg_trailing_conv_valid", 0);
    run_trailing_conv("a1_neg_trailing_conv_nan", 1);
    run_trailing_conv("a1_neg_trailing_conv_short", 2);
  }

  // Capture exact CUDA launch geometry (threads_per_block, smem_bytes, residency_blocks) for BOTH mappings on ds_0!
  TExecReport rep_ds_warp{}, rep_ds_cta{};

  // --- COMPLETE 63-row C1 Matrix (NO sampling, NO omissions! Every backend x mapping x executor x B in {1,4,8}
  //     across with_dissurf, no_dissurf, AND DISSURF+DISBOT vs attested serial SWAN savepoints comparing ALL
  //     materialized COMPDA columns j=2..MCMVAR + AC2 + complete per-iteration ACCUR/IACCUR/WETGRD sequence!)
  auto check_c1_row = [&](const std::string& tag, const LoadedCap& lc, const SlotCase* slots_arr, const RawOut* refs_arr,
                          const std::string& be_nm, const std::string& exec_nm, const std::string& map_nm,
                          const std::vector<int>& idxs, int32_t cap_b, bool second_run, TExecReport* rep_capture = nullptr) {
    std::vector<const SlotCase*> ptrs;
    for (int id : idxs) ptrs.push_back(&slots_arr[id]);
    std::vector<RawOut> o1, o2;
    uint64_t ab = 0, gr = 0;
    bool ok = false;
    std::string detail;
    std::string lerr;
    if (cap_b == 1) {
      RawOut r1;
      ok = solve_single_exec(lc, ptrs[0], be_nm, exec_nm, map_nm, &r1, &lerr, rep_capture);
      if (ok) {
        RawDiffs d = compare_raw(r1, refs_arr[idxs[0]], lc.in, lc.base_tab);
        ok = (d.total() == 0);
        detail = ",\"ac2\":" + std::to_string(d.ac2) + ",\"dsxs\":" + std::to_string(d.dsxs) +
                 ",\"diss\":" + std::to_string(d.diss) + ",\"leak\":" + std::to_string(d.leak) +
                 ",\"qb\":" + std::to_string(d.qb) + ",\"other\":" + std::to_string(d.other_cols) +
                 ",\"first_other_j\":" + std::to_string(d.first_other_j) +
                 ",\"cols_compared\":" + std::to_string(d.cols_compared) +
                 ",\"accur_seq\":" + std::to_string(d.accur_seq_diff) + ",\"iters_checked\":" + std::to_string(r1.iters);
      } else {
        detail = ",\"err\":\"" + lerr + "\"";
      }
    } else {
      ok = solve_batch(lc, ptrs, be_nm, exec_nm, map_nm, cap_b, false, kM1MutNone, second_run, &o1, &o2, &ab, &gr, &lerr, rep_capture);
      if (ok) {
        int64_t ac2 = 0, dsxs = 0, diss = 0, leak = 0, qb = 0, oth = 0, aseq = 0, meta = 0;
        int32_t foj = 0, ccmp = 0;
        for (size_t j = 0; j < idxs.size(); ++j) {
          RawDiffs d = compare_raw(o1[j], refs_arr[idxs[j]], lc.in, lc.base_tab);
          ac2 += d.ac2; dsxs += d.dsxs; diss += d.diss; leak += d.leak; qb += d.qb; oth += d.other_cols;
          aseq += d.accur_seq_diff; meta += d.iter_diff + d.iaccur_seq_diff + d.wetgrd_seq_diff;
          if (foj == 0 && d.first_other_j != 0) foj = d.first_other_j;
          ccmp = d.cols_compared;
        }
        if (second_run) {
          const size_t nsub = o2.size();
          for (size_t k = 0; k < nsub; ++k) {
            const int id = idxs[idxs.size() - nsub + k];
            RawDiffs d2 = compare_raw(o2[k], refs_arr[id], lc.in, lc.base_tab);
            ac2 += d2.ac2; dsxs += d2.dsxs; diss += d2.diss; leak += d2.leak; qb += d2.qb; oth += d2.other_cols;
            aseq += d2.accur_seq_diff; meta += d2.iter_diff + d2.iaccur_seq_diff + d2.wetgrd_seq_diff;
            if (foj == 0 && d2.first_other_j != 0) foj = d2.first_other_j;
          }
        }
        ok = (ac2 + dsxs + diss + leak + qb + oth + aseq + meta == 0) && (gr == 0);
        detail = ",\"ac2\":" + std::to_string(ac2) + ",\"dsxs\":" + std::to_string(dsxs) +
                 ",\"diss\":" + std::to_string(diss) + ",\"leak\":" + std::to_string(leak) +
                 ",\"qb\":" + std::to_string(qb) + ",\"other\":" + std::to_string(oth) +
                 ",\"first_other_j\":" + std::to_string(foj) + ",\"cols_compared\":" + std::to_string(ccmp) +
                 ",\"accur_seq\":" + std::to_string(aseq) + ",\"meta\":" + std::to_string(meta) +
                 ",\"graph_rebuilds\":" + std::to_string(gr);
      } else {
        detail = ",\"err\":\"" + lerr + "\"";
      }
    }
    add_check(tag, ok, detail);
  };

  // (1) Complete C1 with_dissurf matrix (21 rows): {cuda warp, cuda block} x {levels, graph, queue} x {B=1,4,8} + cpu levels x {B=1,4,8}
  const std::vector<int> idx_b1 = {0};
  const std::vector<int> idx_ds4 = {0, 1, 2, 4};
  const std::vector<int> idx_ds8 = {0, 1, 2, 3, 4, 1, 2, 0};
  for (const char* mp : {"warp", "cta"}) {
    for (const char* ex : {"levels", "graph", "queue"}) {
      const std::string pfx = std::string("c1_ds_cuda_") + mp + "_" + ex;
      TExecReport* rcap = (std::string(ex) == "levels") ? ((std::string(mp) == "warp") ? &rep_ds_warp : &rep_ds_cta) : nullptr;
      check_c1_row(pfx + "_b1", lc_ds, ds_slots, ref_ds, "cuda", ex, mp, idx_b1, 1, false, rcap);
      check_c1_row(pfx + "_b4", lc_ds, ds_slots, ref_ds, "cuda", ex, mp, idx_ds4, 4, true);
      check_c1_row(pfx + "_b8", lc_ds, ds_slots, ref_ds, "cuda", ex, mp, idx_ds8, 8, true);
    }
  }
  cpu_jobs.push_back([&]() { check_c1_row("c1_ds_cpu_levels_b1", lc_ds, ds_slots, ref_ds, "cpu", "levels", "cta", idx_b1, 1, false); });
  cpu_jobs.push_back([&]() { check_c1_row("c1_ds_cpu_levels_b4", lc_ds, ds_slots, ref_ds, "cpu", "levels", "cta", idx_ds4, 4, true); });
  cpu_jobs.push_back([&]() { check_c1_row("c1_ds_cpu_levels_b8", lc_ds, ds_slots, ref_ds, "cpu", "levels", "cta", idx_ds8, 8, true); });

  // (2) Complete C1 no_dissurf matrix (21 rows): {cuda warp, cuda block} x {levels, graph, queue} x {B=1,4,8} + cpu levels x {B=1,4,8}
  const std::vector<int> idx_no4 = {0, 1, 2, 3};
  const std::vector<int> idx_no8 = {0, 1, 2, 3, 1, 2, 3, 0};
  for (const char* mp : {"warp", "cta"}) {
    for (const char* ex : {"levels", "graph", "queue"}) {
      const std::string pfx = std::string("c1_nods_cuda_") + mp + "_" + ex;
      check_c1_row(pfx + "_b1", lc_no, no_slots, ref_no, "cuda", ex, mp, idx_b1, 1, false);
      check_c1_row(pfx + "_b4", lc_no, no_slots, ref_no, "cuda", ex, mp, idx_no4, 4, true);
      check_c1_row(pfx + "_b8", lc_no, no_slots, ref_no, "cuda", ex, mp, idx_no8, 8, true);
    }
  }
  cpu_jobs.push_back([&]() { check_c1_row("c1_nods_cpu_levels_b1", lc_no, no_slots, ref_no, "cpu", "levels", "cta", idx_b1, 1, false); });
  cpu_jobs.push_back([&]() { check_c1_row("c1_nods_cpu_levels_b4", lc_no, no_slots, ref_no, "cpu", "levels", "cta", idx_no4, 4, true); });
  cpu_jobs.push_back([&]() { check_c1_row("c1_nods_cpu_levels_b8", lc_no, no_slots, ref_no, "cpu", "levels", "cta", idx_no8, 8, true); });

  // (3) Complete C1 DISSURF+DISBOT (kM1ModeAdddis) matrix (21 rows): {cuda warp, cuda block} x {levels, graph, queue} x {B=1,4,8}
  //     + cpu levels x {B=1,4,8} with 4 heterogeneous depths (moving wet/dry shoreline) + H mod B != 0 2nd run!
  const std::vector<int> idx_db4 = {0, 1, 2, 3};
  const std::vector<int> idx_db8 = {0, 1, 2, 3, 2, 1, 3, 0};
  for (const char* mp : {"warp", "cta"}) {
    for (const char* ex : {"levels", "graph", "queue"}) {
      const std::string pfx = std::string("c1_ds_db_cuda_") + mp + "_" + ex;
      check_c1_row(pfx + "_b1", lc_db, db_slots, ref_db, "cuda", ex, mp, idx_b1, 1, false);
      check_c1_row(pfx + "_b4", lc_db, db_slots, ref_db, "cuda", ex, mp, idx_db4, 4, true);
      check_c1_row(pfx + "_b8", lc_db, db_slots, ref_db, "cuda", ex, mp, idx_db8, 8, true);
    }
  }
  cpu_jobs.push_back([&]() { check_c1_row("c1_ds_db_cpu_levels_b1", lc_db, db_slots, ref_db, "cpu", "levels", "cta", idx_b1, 1, false); });
  cpu_jobs.push_back([&]() { check_c1_row("c1_ds_db_cpu_levels_b4", lc_db, db_slots, ref_db, "cpu", "levels", "cta", idx_db4, 4, true); });
  cpu_jobs.push_back([&]() { check_c1_row("c1_ds_db_cpu_levels_b8", lc_db, db_slots, ref_db, "cpu", "levels", "cta", idx_db8, 8, true); });

  // --- C2: ALL 6 deletion-sensitive mutants killed on BOTH CUDA AND CPU (6/6 CUDA + 6/6 CPU!)
  std::vector<const SlotCase*> m2_slots = {&ds_slots[0], &ds_slots[2]};
  std::vector<const SlotCase*> m2_sub_sup = {&ds_slots[0], &ds_slots[4]};
  auto run_mut = [&](const std::string& nm, const std::string& be_nm, int32_t mut_id, int want_field,
                     const std::vector<const SlotCase*>& sl, const RawOut& ref0, const RawOut& ref1) {
    // want_field: 0=any_slot1, 1=wetgrd_or_accur_slot1, 2=dsxs_slot0, 3=diss_slot0, 4=fail_closed_nonfinite
    std::vector<RawOut> mo;
    std::string merr;
    bool ran = solve_batch(lc_ds, sl, be_nm, "levels", be_nm == "cuda" ? "warp" : "cta", 2, true, mut_id, false,
                           &mo, nullptr, nullptr, nullptr, &merr);
    if (!ran) {
      const bool fc = (want_field == 4) && (merr.find("uncovered arm taken") != std::string::npos) &&
                      (merr.find("non_finite") != std::string::npos);
      add_check(nm, fc, ",\"fail_closed_err\":\"" + merr + "\"");
      return;
    }
    RawDiffs d0 = compare_raw(mo[0], ref0, lc_ds.in, lc_ds.base_tab);
    RawDiffs d1 = compare_raw(mo[1], ref1, lc_ds.in, lc_ds.base_tab);
    bool killed = false;
    if (want_field == 0) killed = (d1.ac2 > 0 || d1.dsxs > 0 || d1.diss > 0);
    else if (want_field == 1) killed = (d1.wetgrd_seq_diff > 0 || d1.accur_seq_diff > 0 || d1.iter_diff > 0);
    else if (want_field == 2) killed = (d0.dsxs > 0 || d1.dsxs > 0);
    else if (want_field == 3) killed = (d0.diss > 0 || d1.diss > 0);
    add_check(nm, killed,
              ",\"s0_dsxs\":" + std::to_string(d0.dsxs) + ",\"s0_diss\":" + std::to_string(d0.diss) +
              ",\"s1_ac2\":" + std::to_string(d1.ac2) + ",\"s1_wetgrd_diff\":" + std::to_string(d1.wetgrd_seq_diff) +
              ",\"s1_accur_diff\":" + std::to_string(d1.accur_seq_diff));
  };
  run_mut("c2_mut_depth_pt_stride_zero_cuda", "cuda", kM1MutDepthPtStrideZero, 0, m2_slots, ref_ds[0], ref_ds[2]);
  run_mut("c2_mut_depth_task_stride_zero_finite_cuda", "cuda", kM1MutDepthTaskStrideZero, 0, m2_sub_sup, ref_ds[0], ref_ds[4]);
  run_mut("c2_mut_depth_task_stride_zero_failclosed_cuda", "cuda", kM1MutDepthTaskStrideZero, 4, m2_slots, ref_ds[0], ref_ds[2]);
  run_mut("c2_mut_conv_mask_stride_zero_cuda", "cuda", kM1MutConvMaskStrideZero, 1, m2_slots, ref_ds[0], ref_ds[2]);
  run_mut("c2_mut_dsxs_post_solve_aold_cuda", "cuda", kM1MutDsxsPostSolveAold, 2, m2_slots, ref_ds[0], ref_ds[2]);
  run_mut("c2_mut_dsxs_id_outer_order_cuda", "cuda", kM1MutDsxsIdOuterOrder, 2, m2_slots, ref_ds[0], ref_ds[2]);
  run_mut("c2_mut_jdiss_drop_dis13_cuda", "cuda", kM1MutJdissDropDis13, 3, m2_slots, ref_ds[0], ref_ds[2]);
  cpu_jobs.push_back([&]() { run_mut("c2_mut_depth_pt_stride_zero_cpu", "cpu", kM1MutDepthPtStrideZero, 0, m2_slots, ref_ds[0], ref_ds[2]); });
  cpu_jobs.push_back([&]() { run_mut("c2_mut_depth_task_stride_zero_finite_cpu", "cpu", kM1MutDepthTaskStrideZero, 0, m2_sub_sup, ref_ds[0], ref_ds[4]); });
  cpu_jobs.push_back([&]() { run_mut("c2_mut_depth_task_stride_zero_failclosed_cpu", "cpu", kM1MutDepthTaskStrideZero, 4, m2_slots, ref_ds[0], ref_ds[2]); });
  cpu_jobs.push_back([&]() { run_mut("c2_mut_conv_mask_stride_zero_cpu", "cpu", kM1MutConvMaskStrideZero, 1, m2_slots, ref_ds[0], ref_ds[2]); });
  cpu_jobs.push_back([&]() { run_mut("c2_mut_dsxs_post_solve_aold_cpu", "cpu", kM1MutDsxsPostSolveAold, 2, m2_slots, ref_ds[0], ref_ds[2]); });
  cpu_jobs.push_back([&]() { run_mut("c2_mut_dsxs_id_outer_order_cpu", "cpu", kM1MutDsxsIdOuterOrder, 2, m2_slots, ref_ds[0], ref_ds[2]); });
  cpu_jobs.push_back([&]() { run_mut("c2_mut_jdiss_drop_dis13_cpu", "cpu", kM1MutJdissDropDis13, 3, m2_slots, ref_ds[0], ref_ds[2]); });

  // --- A2: kM1AdddisPathForceSerial on dsxs_fast tables MUST be refused fail-closed on BOTH CUDA and CPU!
  for (const char* b : {"cuda", "cpu"}) {
    std::string a2err;
    std::unique_ptr<M1PosExec> ex = make_m1pos_exec(b, lc_ds.base_tab.mode, false, &a2err);
    TExecSpec spec;
    spec.ncase = 1; spec.tab = &lc_ds.base_tab.t; spec.spcsig = lc_ds.in.t.spcsig;
    spec.executor = "levels"; spec.mapping = (std::string(b) == "cuda") ? "warp" : "cta";
    spec.budget_bytes = uint64_t(4ull << 30);
    M1PosExecOptions eopt;
    eopt.frozen_p = true;
    eopt.adddis_path = kM1AdddisPathForceSerial;
    const bool ok_cr = ex && ex->create_m1pos(spec, lc_ds.base_tab, eopt, &a2err);
    add_check(std::string("a2_refuse_force_serial_on_dsxs_fast_") + b,
              !ok_cr && a2err.find("force_generic_adddis") != std::string::npos,
              ",\"err\":\"" + a2err + "\"");
  }

  // --- A7: Non-finite folded sums & column accumulation overflow caught fail-closed on BOTH fast (dsxs_fast)
  //     AND generic (force_generic_adddis=true -> kM1ModeAdddis, incl. serial JLEAK) on BOTH CUDA AND CPU!
  {
    uint64_t nf_s = 0, nf_d = 0, nf_f = 0;
    std::string es, ed, ef;
    const bool ok_s = test_a7_col_overflow(lc_ds, ds_slots[0], ref_ds[0], "cuda", false, &nf_s, &es);
    const bool ok_d = test_a7_col_overflow(lc_ds, ds_slots[0], ref_ds[0], "cuda", true, &nf_d, &ed);
    const bool ok_f = test_a7_fold_sum_overflow(lc_ds, ds_slots[0], "cuda", &nf_f, &ef);
    add_check("a7_col_overflow_dsxs_cuda", ok_s, ",\"non_finite\":" + std::to_string(nf_s) + ",\"err\":\"" + es + "\"");
    add_check("a7_col_overflow_diss_cuda", ok_d, ",\"non_finite\":" + std::to_string(nf_d) + ",\"err\":\"" + ed + "\"");
    add_check("a7_fold_sum_overflow_cuda", ok_f, ",\"non_finite\":" + std::to_string(nf_f) + ",\"err\":\"" + ef + "\"");

    uint64_t g_nfs = 0, g_nfd = 0, g_nff = 0, g_nfl = 0, g_sl = 0, g_nff_ser = 0, g_sser = 0;
    std::string ges, ged, gef, gel, geser;
    const bool g_oks = test_a7_col_overflow(lc_ds_gen, ds_gen_slot0, ref_ds[0], "cuda", false, &g_nfs, &ges);
    const bool g_okd = test_a7_col_overflow(lc_ds_gen, ds_gen_slot0, ref_ds[0], "cuda", true, &g_nfd, &ged);
    const bool g_okf = test_a7_fold_sum_overflow(lc_ds_gen, ds_gen_slot0, "cuda", &g_nff, &gef);
    const bool g_okl = test_a7_gen_jleak_inf(lc_ds_gen, ds_gen_slot0, ref_ds[0], "cuda", &g_nfl, &g_sl, &gel);
    const bool g_okser = test_a7_fold_sum_overflow(lc_ds_gen, ds_gen_slot0, "cuda", &g_nff_ser, &geser,
                                                   kM1AdddisPathForceSerial, 1.0e38f, 1.0e3f, 1.0f, &g_sser) && (g_sser > 0);
    add_check("a7_gen_col_overflow_dsxs_cuda", g_oks, ",\"non_finite\":" + std::to_string(g_nfs) + ",\"err\":\"" + ges + "\"");
    add_check("a7_gen_col_overflow_diss_cuda", g_okd, ",\"non_finite\":" + std::to_string(g_nfd) + ",\"err\":\"" + ged + "\"");
    add_check("a7_gen_fold_sum_overflow_cuda", g_okf, ",\"non_finite\":" + std::to_string(g_nff) + ",\"err\":\"" + gef + "\"");
    add_check("a7_gen_jleak_inf_serial_cuda", g_okl, ",\"non_finite\":" + std::to_string(g_nfl) + ",\"adddis_serial\":" + std::to_string(g_sl) + ",\"err\":\"" + gel + "\"");
    add_check("a7_gen_jleak_finite_sdsdd_overflow_serial_cuda", g_okser, ",\"non_finite\":" + std::to_string(g_nff_ser) + ",\"adddis_serial\":" + std::to_string(g_sser) + ",\"err\":\"" + geser + "\"");
  }
  cpu_jobs.push_back([&]() {
    uint64_t nf_s = 0; std::string es;
    const bool ok_s = test_a7_col_overflow(lc_ds, ds_slots[0], ref_ds[0], "cpu", false, &nf_s, &es);
    add_check("a7_col_overflow_dsxs_cpu", ok_s, ",\"non_finite\":" + std::to_string(nf_s) + ",\"err\":\"" + es + "\"");
  });
  cpu_jobs.push_back([&]() {
    uint64_t nf_d = 0; std::string ed;
    const bool ok_d = test_a7_col_overflow(lc_ds, ds_slots[0], ref_ds[0], "cpu", true, &nf_d, &ed);
    add_check("a7_col_overflow_diss_cpu", ok_d, ",\"non_finite\":" + std::to_string(nf_d) + ",\"err\":\"" + ed + "\"");
  });
  cpu_jobs.push_back([&]() {
    uint64_t nf_f = 0; std::string ef;
    const bool ok_f = test_a7_fold_sum_overflow(lc_ds, ds_slots[0], "cpu", &nf_f, &ef);
    add_check("a7_fold_sum_overflow_cpu", ok_f, ",\"non_finite\":" + std::to_string(nf_f) + ",\"err\":\"" + ef + "\"");
  });
  cpu_jobs.push_back([&]() {
    uint64_t nf = 0; std::string e;
    const bool ok = test_a7_col_overflow(lc_ds_gen, ds_gen_slot0, ref_ds[0], "cpu", false, &nf, &e);
    add_check("a7_gen_col_overflow_dsxs_cpu", ok, ",\"non_finite\":" + std::to_string(nf) + ",\"err\":\"" + e + "\"");
  });
  cpu_jobs.push_back([&]() {
    uint64_t nf = 0; std::string e;
    const bool ok = test_a7_col_overflow(lc_ds_gen, ds_gen_slot0, ref_ds[0], "cpu", true, &nf, &e);
    add_check("a7_gen_col_overflow_diss_cpu", ok, ",\"non_finite\":" + std::to_string(nf) + ",\"err\":\"" + e + "\"");
  });
  cpu_jobs.push_back([&]() {
    uint64_t nf = 0; std::string e;
    const bool ok = test_a7_fold_sum_overflow(lc_ds_gen, ds_gen_slot0, "cpu", &nf, &e);
    add_check("a7_gen_fold_sum_overflow_cpu", ok, ",\"non_finite\":" + std::to_string(nf) + ",\"err\":\"" + e + "\"");
  });
  cpu_jobs.push_back([&]() {
    uint64_t nf = 0, sc = 0; std::string e;
    const bool ok = test_a7_gen_jleak_inf(lc_ds_gen, ds_gen_slot0, ref_ds[0], "cpu", &nf, &sc, &e);
    add_check("a7_gen_jleak_inf_serial_cpu", ok, ",\"non_finite\":" + std::to_string(nf) + ",\"adddis_serial\":" + std::to_string(sc) + ",\"err\":\"" + e + "\"");
  });
  cpu_jobs.push_back([&]() {
    uint64_t nf = 0, sc = 0; std::string e;
    const bool ok = test_a7_fold_sum_overflow(lc_ds_gen, ds_gen_slot0, "cpu", &nf, &e,
                                              kM1AdddisPathForceSerial, 1.0e38f, 1.0e3f, 1.0f, &sc) && (sc > 0);
    add_check("a7_gen_jleak_finite_sdsdd_overflow_serial_cpu", ok, ",\"non_finite\":" + std::to_string(nf) + ",\"adddis_serial\":" + std::to_string(sc) + ",\"err\":\"" + e + "\"");
  });
  // Run queued CPU-only C1/C2/A7 jobs in parallel across 4 threads (strictly bounded within SWG_CPUS affinity!)
  {
    std::atomic<size_t> next_j{0};
    std::vector<std::thread> ths;
    for (int t = 0; t < 4; ++t) {
      ths.emplace_back([&]() {
        while (true) {
          const size_t i = next_j.fetch_add(1, std::memory_order_relaxed);
          if (i >= cpu_jobs.size()) break;
          cpu_jobs[i]();
        }
      });
    }
    for (auto& th : ths) th.join();
  }

  // --- P2-3: M1PosSolver refuses ndepth > 1 && !dev_conv_
  {
    DummyNoDevConvExec dex;
    M1PosSolveConfig scfg;
    M1PosSolver slv(lc_ds.in, lc_ds.base_tab, &dex, scfg, 2);
    std::string perr;
    const bool ok_beg = slv.begin(&perr);
    add_check("p2_3_refuse_ndepth_without_dev_conv", !ok_beg && perr.find("ndepth > 1") != std::string::npos,
              ",\"err\":\"" + perr + "\"");
  }

  // --- P2-4: m1pos_cuda_* async/rebind/roi helpers work identically on CudaM1PosExec<true, kM1ModeFast>!
  {
    std::unique_ptr<M1PosExec> mex = make_m1pos_exec("cuda", kM1ModeFast, /*mutants=*/true, &err);
    bool ok = (mex != nullptr);
    if (ok) {
      TExecSpec spec;
      spec.ncase = 2; spec.tab = &lc_ds.base_tab.t; spec.spcsig = lc_ds.in.t.spcsig;
      spec.executor = "graph"; spec.mapping = "warp"; spec.budget_bytes = uint64_t(4ull << 30);
      M1PosExecOptions eopt; eopt.frozen_p = true; eopt.nforcing = 2; eopt.ndepth = 2;
      ok = m1pos_cuda_create_stream_rebindable(mex.get(), spec, lc_ds.base_tab, eopt, 600, &err);
      if (ok) {
        M1PosDepthSlotUpload du;
        const M1PosTables& tb = ds_slots[0].tab;
        du.sched_token = tb.sched_token;
        du.npoint = tb.t.npoint; du.mdc = tb.t.mdc; du.msc = tb.t.msc; du.ncols_dev = tb.base.ncols_dev;
        du.max_sector_dirs = tb.t.max_sector_dirs;
        du.dep2 = tb.dep2.data(); du.kwave = tb.t.kwave.data(); du.cgo = tb.t.cgo.data(); du.sinh2 = tb.t.sinh2.data();
        du.cloc = tb.t.cloc.empty() ? nullptr : tb.t.cloc.data();
        du.cgo_div_cloc = tb.t.cgo_div_cloc.empty() ? nullptr : tb.t.cgo_div_cloc.data();
        du.conv_mask = tb.t.conv_mask.data();
        du.sbot = tb.sbot.empty() ? nullptr : tb.sbot.data(); du.sbot_count = tb.sbot.size();
        for (int s = 0; s < 4; ++s) {
          du.ntasks[s] = static_cast<int32_t>(tb.t.level_geom[s].size());
          du.geom[s] = tb.t.level_geom[s].data();
          du.tstate[s] = tb.t.level_state[s].data();
        }
        M1PosForcingUpload fu;
        fu.wpt = ds_slots[0].frc.wpt.data(); fu.dirdis = ds_slots[0].frc.dirdis.data();
        fu.fz_halfp = ds_slots[0].frc.fz_halfp.data(); fu.fz_f2pow = ds_slots[0].frc.fz_f2pow.data(); fu.fz_fac2 = ds_slots[0].frc.fz_fac2.data();
        void* strm = nullptr;
        const float *pa = nullptr, *pd = nullptr, *pq = nullptr, *ps = nullptr, *pu = nullptr;
        ok = m1pos_cuda_upload_depth_slot_async(mex.get(), 0, du, &err) &&
             m1pos_cuda_upload_forcing_async(mex.get(), 0, fu, &err) &&
             m1pos_cuda_upload_m1cols_async(mex.get(), 0, ds_slots[0].cols_in.data(), &err) &&
             m1pos_cuda_stream_sync(mex.get(), &err) &&
             m1pos_cuda_roi_view(mex.get(), 0, lc_ds.in.t.jqb, lc_ds.meta.jdsxs, lc_ds.in.t.jubot, &strm, &pa, &pd, &pq, &ps, &pu, &err) &&
             (ps != nullptr && pd != nullptr) &&
             m1pos_cuda_clear_state(mex.get(), &err);
      }
    }
    add_check("p2_4_cuda_helpers_on_mutant_exec", ok, ok ? "" : (",\"err\":\"" + err + "\""));
  }

  // --- C3 Budget: predicted m1pos_budget_bytes vs measured arena_bytes at B=1 and B=8
  for (int32_t B : {1, 8}) {
    const M1PosTables& tb = lc_ds.base_tab;
    const TInput& t = lc_ds.in.t;
    const uint64_t pred = m1pos_budget_bytes(B, B, t.mcgrd, t.mdc, t.msc, tb.base.ncols_dev, tb.ws_reals, tb.t.max_width,
                                             !tb.sbot.empty(), !tb.coslat.empty(), tb.base.iwind != 0, tb.forcing.frozen_p_ok,
                                             tb.base.itriad, tb.base.triad.msc4d, static_cast<int32_t>(tb.af11.size()),
                                             false, false, false, B);
    std::unique_ptr<M1PosExec> ex = make_m1pos_exec("cuda", tb.mode, false, &err);
    TExecSpec spec;
    spec.ncase = B; spec.tab = &tb.t; spec.spcsig = t.spcsig; spec.executor = "queue"; spec.mapping = "warp";
    spec.budget_bytes = pred + (64ull << 20);
    M1PosExecOptions eopt;
    eopt.frozen_p = true; eopt.nforcing = B; eopt.ndepth = B;
    bool ok = ex && ex->create_m1pos(spec, tb, eopt, &err);
    uint64_t meas = ok ? ex->report().arena_bytes : 0;
    ok = ok && meas > 0 && meas <= pred;
    add_check("c3_budget_b" + std::to_string(B), ok,
              ",\"predicted\":" + std::to_string(pred) + ",\"measured\":" + std::to_string(meas));
  }

  js += ",\"_launch_geom\":{"
        "\"warp\":{\"threads_per_block\":" + std::to_string(rep_ds_warp.threads_per_block) +
        ",\"smem_bytes\":" + std::to_string(rep_ds_warp.smem_bytes) +
        ",\"residency_blocks\":" + std::to_string(rep_ds_warp.residency_blocks) + "},"
        "\"cta\":{\"threads_per_block\":" + std::to_string(rep_ds_cta.threads_per_block) +
        ",\"smem_bytes\":" + std::to_string(rep_ds_cta.smem_bytes) +
        ",\"residency_blocks\":" + std::to_string(rep_ds_cta.residency_blocks) + "}}";
  js += "}\n";
  std::ofstream fo(p_out);
  fo << js;
  return all_ok ? 0 : 1;
}
'''


def die(msg):
    sys.stderr.write(f"[test_stage21_vram_v4] {msg}\n")
    sys.exit(2)


def is_strict_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def strip_swgc_records(src_path, dst_path, drop_prefixes):
    """Copy a SWGCAPS1 capsule dropping records matching drop_prefixes, recomputing SWGCEND1 trailer."""
    with open(src_path, "rb") as f:
        data = f.read()
    if len(data) < 16 or data[:8] != b"SWGCAPS1":
        die(f"{src_path}: bad SWGCAPS1 header")
    out = bytearray(data[:16])
    off = 16
    kept_crcs = []
    dropped = []
    while off < len(data):
        if data[off:off + 8] == b"SWGCEND1":
            break
        rec_start = off
        magic, _klass, _dtype, _rank = struct.unpack_from("<IIII", data, off)
        if magic != 0x43455253:
            die(f"{src_path}: bad record magic at {off}")
        _count, nbytes, _flags, name_len, unit_len, _res, _sent = struct.unpack_from("<QQIIIIq", data, off + 80)
        off += 120
        name = data[off:off + name_len].decode("ascii")
        pad = (8 - (name_len + unit_len) % 8) % 8
        off += name_len + unit_len + pad
        ppad = (8 - nbytes % 8) % 8
        off += nbytes + ppad
        rec_crc, _zero = struct.unpack_from("<II", data, off)
        off += 8
        if any(name.startswith(p) for p in drop_prefixes):
            dropped.append(name)
        else:
            out.extend(data[rec_start:off])
            kept_crcs.append(rec_crc)
    if not dropped:
        die(f"{src_path}: no records matched {drop_prefixes}")
    crc_buf = struct.pack(f"<{len(kept_crcs)}I", *kept_crcs)
    trailer_crc = zlib.crc32(crc_buf) & 0xFFFFFFFF
    out.extend(b"SWGCEND1")
    out.extend(struct.pack("<II", len(kept_crcs), trailer_crc))
    with open(dst_path, "wb") as f:
        f.write(out)
    return dropped


def parse_wind_ascii_to_inpgrid_f32(dat_path, f32_path, mxg=30, myg=20):
    """Parse SWAN IDLA=4 ASCII wind file (2 * mxg * myg floats) using exact f32_exact -> binary32."""
    with open(dat_path, encoding="ascii") as f:
        toks = f.read().split()
    n = mxg * myg
    if len(toks) != 2 * n:
        die(f"{dat_path}: expected {2 * n} tokens, got {len(toks)}")
    vals = [f32_exact(t) for t in toks]
    raw = struct.pack(f"<{2 * n}f", *vals)
    with open(f32_path, "wb") as f:
        f.write(raw)
    b_, c_ = crc32_file(f32_path)
    return {"path": f32_path, "bytes": b_, "crc32": c_}


def make_neg0_wind_inpgrid(src_dat, dst_dat, dst_f32, mxg=30, myg=20):
    """Derive a 30x20 wind grid containing genuine -0.0f cells (all-neg0 3x3 block + neg0 beside >0)."""
    with open(src_dat, encoding="ascii") as f:
        toks = f.read().split()
    n = mxg * myg
    if len(toks) != 2 * n:
        die(f"{src_dat}: expected {2 * n} tokens")
    vals = [f32_exact(t) for t in toks]
    u = list(vals[:n])
    v = list(vals[n:])
    for iy in (4, 5, 6):
        for ix in (8, 9, 10):
            u[iy * mxg + ix] = -0.0
            v[iy * mxg + ix] = -0.0
    u[5 * mxg + 12] = -0.0
    v[5 * mxg + 13] = -0.0
    lines = []
    for arr in (u, v):
        for i in range(0, n, 10):
            lines.append(" ".join(fmt32(x) for x in arr[i:i + 10]))
    with open(dst_dat, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")
    with open(dst_dat, encoding="ascii") as f:
        back = [f32_exact(t) for t in f.read().split()]
    raw_want = struct.pack(f"<{n}f", *u) + struct.pack(f"<{n}f", *v)
    raw_back = struct.pack(f"<{2 * n}f", *back)
    if raw_want != raw_back:
        die("neg0 wind decimal text did not round-trip binary32 identically")
    with open(dst_f32, "wb") as f:
        f.write(raw_want)
    b_, c_ = crc32_file(dst_f32)
    return {"path": dst_f32, "bytes": b_, "crc32": c_}


def stage_extra(kit, work, build, serial_exe):
    kit = os.path.abspath(kit)
    work = os.path.abspath(work)
    build = os.path.abspath(build)
    serial_exe = os.path.abspath(serial_exe)
    cpus_str, cpus_list = env_cpus()
    swangpu_val = os.path.join(build, "val", "host", "swangpu")
    for p in (serial_exe, swangpu_val):
        if not os.path.isfile(p):
            die(f"missing binary: {p}")
    s_sha = ev.sha256_file(serial_exe)
    if s_sha != pinned_sha():
        die(f"serial oracle sha256 mismatch: {s_sha} != {pinned_sha()}")

    info = ev.load_strict(os.path.join(kit, "kit.json"))
    os.makedirs(work, exist_ok=True)
    for sub in ("m3", "can4_ds", "dyn_ds", "caps", "ref", "winds"):
        os.makedirs(os.path.join(work, sub), exist_ok=True)

    cap_jobs = []
    serial_jobs = []

    m3_src = os.path.join(ROOT, "tests", "cases", "m3_ladds_dissurf")
    m3_cases = [
        ("m3_jonswap_ds_only", "INPUT.swn", ["m3_ladds.bot"], True),
        ("m3_collins_ds_only", "INPUT_collins_varfr.swn", ["m3_ladds.bot", "m3_ladds_col.frc"], True),
        ("m3_madsen_ds_only", "INPUT_madsen_varfr.swn", ["m3_ladds.bot", "m3_ladds_mad.frc"], True),
        ("m3_jonswap_ds_db", "INPUT.swn", ["m3_ladds.bot"], False),
    ]
    m3_meta = {}
    for cid, deck_fn, files, drop_disbot in m3_cases:
        rdir = os.path.join(work, "m3", cid)
        os.makedirs(rdir, exist_ok=True)
        txt = open(os.path.join(m3_src, deck_fn), encoding="ascii").read()
        if drop_disbot:
            if "DISSURF DISBOT" not in txt:
                die(f"{deck_fn}: expected 'DISSURF DISBOT'")
            txt = txt.replace("DISSURF DISBOT", "DISSURF")
        with open(os.path.join(rdir, "INPUT"), "w", encoding="ascii") as f:
            f.write(txt)
        for fn in files:
            dst = os.path.join(rdir, fn)
            if os.path.lexists(dst):
                os.unlink(dst)
            os.symlink(os.path.join(m3_src, fn), dst)
        cap_base = os.path.join(work, "caps", cid)
        cap_p = cap_base + ".0001.swgc"
        if not os.path.isfile(cap_p):
            cap_jobs.append((f"cap_{cid}", [swangpu_val], rdir,
                             {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu",
                              "SWG_CAPSULE": cap_base, "SWG_CAPSULE_MAX": "1"}))
        ref_mat = os.path.join(work, "ref", f"{cid}.mat")
        ser_dir = os.path.join(work, "m3", f"{cid}_ser")
        os.makedirs(ser_dir, exist_ok=True)
        with open(os.path.join(ser_dir, "INPUT"), "w", encoding="ascii") as f:
            f.write(txt)
        for fn in files:
            dst = os.path.join(ser_dir, fn)
            if os.path.lexists(dst):
                os.unlink(dst)
            os.symlink(os.path.join(m3_src, fn), dst)
        if not os.path.isfile(ref_mat):
            serial_jobs.append((f"ser_{cid}", [serial_exe], ser_dir, {}, "m3_ladds.mat", ref_mat, None))
        m3_meta[cid] = {"rdir": rdir, "cap": cap_p, "ref_mat": ref_mat, "ds_only": drop_disbot}

    can4_ds_meta = []
    for h in range(4):
        rdir = os.path.join(work, "can4_ds", f"h{h:02d}")
        os.makedirs(rdir, exist_ok=True)
        bname = f"can4_h{h:02d}.spc"
        deck = make_canairy_deck(WLEVS_CAN4[h], f"wind_h{h:02d}.dat", bname, two_computes=False)
        if "DSPR QB" not in deck:
            die("make_canairy_deck: expected 'DSPR QB'")
        deck = deck.replace("DSPR QB", "DSPR QB DISSURF")
        with open(os.path.join(rdir, "INPUT"), "w", encoding="ascii") as f:
            f.write(deck)
        for lnk, target in (
            ("nest.bot", os.path.join(kit, "assets", "nest.bot")),
            (f"wind_h{h:02d}.dat", os.path.join(kit, "winds", f"wind_h{h:02d}.dat")),
            (bname, os.path.join(kit, "spcs", bname)),
        ):
            p = os.path.join(rdir, lnk)
            if os.path.lexists(p):
                os.unlink(p)
            os.symlink(target, p)
        if h == 0:
            cap_base = os.path.join(work, "caps", "can4_ds_base")
            if not os.path.isfile(cap_base + ".0001.swgc"):
                cap_jobs.append(("cap_can4_ds", [swangpu_val], rdir,
                                 {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu",
                                  "SWG_CAPSULE": cap_base, "SWG_CAPSULE_MAX": "1"}))
        ref_mat = os.path.join(work, "ref", f"can4_ds_h{h:02d}.mat")
        if not os.path.isfile(ref_mat):
            serial_jobs.append((f"ser_can4_ds_h{h:02d}", [serial_exe], rdir, {}, "stage21.mat", ref_mat, None))
        can4_ds_meta.append({"hour": h, "wlev": WLEVS_CAN4[h], "spc": os.path.join(kit, "spcs", bname), "ref_mat": ref_mat})

    dyn_ds_specs = [(0, "c10", False), (1, "c25", True), (2, "c60", False), (5, "c25s", False)]
    dyn_ds_meta = []
    for h, mkey, use_neg0 in dyn_ds_specs:
        rdir = os.path.join(work, "dyn_ds", f"h{h:02d}")
        os.makedirs(rdir, exist_ok=True)
        if use_neg0:
            wdat = os.path.join(work, "winds", f"wind_neg0_h{h:02d}.dat")
            wf32 = os.path.join(work, "winds", f"wind_neg0_h{h:02d}_inpgrid.f32")
            wspec = make_neg0_wind_inpgrid(os.path.join(kit, "winds", f"wind_h{h:02d}.dat"), wdat, wf32)
            wname = f"wind_neg0_h{h:02d}.dat"
        else:
            wdat = os.path.join(kit, "winds", f"wind_h{h:02d}.dat")
            wf32 = os.path.join(work, "winds", f"wind_h{h:02d}_inpgrid.f32")
            wspec = parse_wind_ascii_to_inpgrid_f32(wdat, wf32)
            wname = f"wind_h{h:02d}.dat"
        deck = make_boundspec_deck(WLEVS_16[h], wname, BOUNDSPEC_FILES, with_dissurf=True)
        with open(os.path.join(rdir, "INPUT"), "w", encoding="ascii") as f:
            f.write(deck)
        links = [("nest.bot", info["dyn"]["masks"][mkey]["bot"]), (wname, wdat)]
        for k in range(6):
            links.append((BOUNDSPEC_FILES[k], os.path.join(kit, "spcs", f"h{h:02d}_{BOUNDSPEC_FILES[k]}")))
        for lnk, target in links:
            p = os.path.join(rdir, lnk)
            if os.path.lexists(p):
                os.unlink(p)
            os.symlink(target, p)
        ref_mat = os.path.join(work, "ref", f"dyn_ds_h{h:02d}.mat")
        ref_pr = os.path.join(work, "ref", f"dyn_ds_h{h:02d}.PRINT")
        if not os.path.isfile(ref_mat):
            serial_jobs.append((f"ser_dyn_ds_h{h:02d}", [serial_exe], rdir, {}, "stage21.mat", ref_mat, ref_pr))
        dyn_ds_meta.append({
            "hour": h, "mask": mkey, "wlev": WLEVS_16[h], "neg0": use_neg0,
            "wind_inpgrid": wspec, "ref_mat": ref_mat, "ref_print": ref_pr,
        })

    legacy_cap = os.path.join(work, "caps", "legacy_no_wind_g5.0001.swgc")
    dropped = strip_swgc_records(os.path.join(kit, "caps", "bs_no_base.0001.swgc"), legacy_cap, ("WIND.G5.", "WIND.G6."))

    # A1: Locate/build instrumented serial SWAN 41.51 oracle (inst) and capture attested .swgsp savepoints
    # for all 10 C1 raw-state ground-truth cases (5 ds_slots + 4 no_slots + m3_jonswap_ds_db), proving
    # byte-for-byte SHA-256 identity between inst/swan.exe (with SWG_SP_FILE) and pristine serial/swan.exe (bbd80445)!
    inst_exe = os.path.join(ROOT, "oracle", "build", "inst", "swan.exe")
    if not os.path.isfile(inst_exe):
        inst_main = os.environ.get("SWG_INST_EXE", os.path.join(ROOT, "oracle", "build", "inst", "swan.exe"))
        if os.path.isfile(inst_main):
            inst_exe = inst_main
        else:
            p_bi = subprocess.run([os.path.join(ROOT, "scripts", "build_oracle.sh"), "inst"],
                                  cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
            if p_bi.returncode != 0 or not os.path.isfile(inst_exe):
                die(f"failed to build oracle inst: rc={p_bi.returncode}\n{p_bi.stdout.decode('utf-8','replace')[-400:]}")
    inst_sha = ev.sha256_file(inst_exe)

    c1_sp_dir = os.path.join(work, "c1_sp")
    os.makedirs(c1_sp_dir, exist_ok=True)
    c1_sp_meta = {"ds": [], "no": [], "db": [], "inst_exe": inst_exe, "inst_exe_sha256": inst_sha}
    sp_jobs = []
    sp_verify = []

    def queue_c1_sp(cid, deck_txt, links, mat_nm):
        sp_p = os.path.join(c1_sp_dir, f"{cid}.swgsp")
        ser_mat = os.path.join(c1_sp_dir, f"{cid}_ser.mat")
        inst_mat = os.path.join(c1_sp_dir, f"{cid}_inst.mat")
        prov_p = os.path.join(c1_sp_dir, f"{cid}.provenance.json")
        d_ser = os.path.join(c1_sp_dir, f"{cid}_ser")
        d_inst = os.path.join(c1_sp_dir, f"{cid}_inst")
        deck_sha = hashlib.sha256(deck_txt.encode("ascii")).hexdigest()
        inputs_sha = {lnk: ev.sha256_file(tgt) for lnk, tgt in sorted(links)}
        for d in (d_ser, d_inst):
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "INPUT"), "w", encoding="ascii") as f:
                f.write(deck_txt)
            for lnk, tgt in links:
                p = os.path.join(d, lnk)
                if os.path.lexists(p):
                    os.unlink(p)
                os.symlink(tgt, p)
        # NEVER reuse cached savepoints by existence alone: verify EVERY digest in provenance sidecar & both dirs fail-closed!
        ok_reuse, _why = verify_single_sp_provenance(
            prov_p, sp_p, ser_mat, inst_mat, d_ser, d_inst,
            expected_serial_sha=s_sha, work_root=work, expected_inst_sha=inst_sha,
            expected_deck_sha=deck_sha, expected_inputs_sha=inputs_sha,
        )
        if not ok_reuse:
            for stale in (sp_p, ser_mat, inst_mat, prov_p):
                if os.path.exists(stale):
                    os.remove(stale)
            sp_jobs.append((f"c1_ser_{cid}", [serial_exe], d_ser, {}))
            sp_jobs.append((f"c1_inst_{cid}", [inst_exe], d_inst,
                            {"SWG_SP_FILE": sp_p, "SWG_SP_ITERSTATE": "all"}))
        sp_verify.append((cid, d_ser, d_inst, mat_nm, ser_mat, inst_mat, sp_p, prov_p, deck_sha, inputs_sha))
        return {
            "id": cid, "sp": sp_p, "ser_mat": ser_mat, "inst_mat": inst_mat,
            "prov": prov_p, "ser_dir": d_ser, "inst_dir": d_inst,
        }

    for grp, cid, deck_txt, links, mat_nm in c1_sp_specs(kit, info):
        c1_sp_meta[grp].append(queue_c1_sp(cid, deck_txt, links, mat_nm))

    if cap_jobs:
        print(f"[v4 stage] running {len(cap_jobs)} capsule captures on CPUs {cpus_str} ...", flush=True)
        cres = run_parallel_cpu(cap_jobs, cpus_list, timeout_s=600)
        for nm, (rc, _w, log_p) in cres.items():
            if rc != 0:
                txt = open(log_p, errors="replace").read()[-400:]
                die(f"capture {nm} failed rc={rc}: {txt}")

    if serial_jobs:
        print(f"[v4 stage] running {len(serial_jobs)} serial SWAN 41.51 (bbd80445) ref jobs on CPUs {cpus_str} ...", flush=True)
        sjob_list = [(nm, cmd, cwd, env) for (nm, cmd, cwd, env, _m, _rm, _rp) in serial_jobs]
        sres = run_parallel_cpu(sjob_list, cpus_list, timeout_s=600)
        by_nm = {x[0]: x for x in serial_jobs}
        for nm, (rc, _w, log_p) in sorted(sres.items()):
            if rc != 0:
                txt = open(log_p, errors="replace").read()[-400:]
                die(f"serial {nm} failed rc={rc}: {txt}")
            _nm, _cmd, cwd, _env, mat_nm, ref_mat, ref_pr = by_nm[nm]
            src_mat = os.path.join(cwd, mat_nm)
            if not os.path.isfile(src_mat):
                die(f"serial {nm} produced no {mat_nm}")
            shutil.move(src_mat, ref_mat)
            if ref_pr:
                shutil.copyfile(os.path.join(cwd, "PRINT"), ref_pr)

    if sp_jobs:
        print(f"[v4 stage] running {len(sp_jobs)} serial+inst savepoint attestation jobs on CPUs {cpus_str} ...", flush=True)
        spres = run_parallel_cpu(sp_jobs, cpus_list, timeout_s=600)
        for nm, (rc, _w, log_p) in sorted(spres.items()):
            if rc != 0:
                txt = open(log_p, errors="replace").read()[-400:]
                die(f"savepoint job {nm} failed rc={rc}: {txt}")
    sp_attest = {}
    for cid, d_ser, d_inst, mat_nm, ser_mat, inst_mat, sp_p, prov_p, deck_sha, inputs_sha in sp_verify:
        if os.path.isfile(os.path.join(d_ser, mat_nm)):
            shutil.move(os.path.join(d_ser, mat_nm), ser_mat)
        if os.path.isfile(os.path.join(d_inst, mat_nm)):
            shutil.move(os.path.join(d_inst, mat_nm), inst_mat)
        if not (os.path.isfile(ser_mat) and os.path.isfile(inst_mat) and os.path.isfile(sp_p)):
            die(f"c1 savepoint {cid}: missing output ({ser_mat}, {inst_mat}, {sp_p})")
        s1, s2 = ev.sha256_file(ser_mat), ev.sha256_file(inst_mat)
        if s1 != s2:
            die(f"c1 savepoint {cid}: inst/swan.exe MAT sha256 {s2} != serial bbd80445 sha256 {s1}!")
        sp_sha = ev.sha256_file(sp_p)
        prov = {
            "id": cid,
            "serial_exe": serial_exe,
            "inst_exe": inst_exe,
            "serial_exe_sha256": s_sha,
            "inst_exe_sha256": inst_sha,
            "ser_dir_name": os.path.basename(d_ser),
            "inst_dir_name": os.path.basename(d_inst),
            "deck_sha256": deck_sha,
            "inputs_sha256": inputs_sha,
            "sp_sha256": sp_sha,
            "ser_mat_sha256": s1,
            "inst_mat_sha256": s2,
            "inst_eq_serial": True,
        }
        ev.atomic_dump_json(prov, prov_p)
        sp_attest[cid] = prov
    c1_sp_meta["attestation"] = sp_attest

    for ent in dyn_ds_meta:
        ent["serial_removed_rc"] = print_removed_rc(ent["ref_print"])

    manifest = {
        "serial_exe": serial_exe,
        "serial_exe_sha256": s_sha,
        "m3": m3_meta,
        "can4_ds_cap": os.path.join(work, "caps", "can4_ds_base.0001.swgc"),
        "can4_ds": can4_ds_meta,
        "dyn_ds": dyn_ds_meta,
        "c1_sp": c1_sp_meta,
        "legacy_cap": legacy_cap,
        "legacy_dropped": dropped,
    }
    ev.atomic_dump_json(manifest, os.path.join(work, "v4_manifest.json"))
    print(f"[v4 stage] manifest ready at {os.path.join(work, 'v4_manifest.json')}", flush=True)
    return 0


def c1_sp_specs(kit, info):
    """Canonical deck & linked-input specification for all 13 C1 savepoints (shared by --mode stage and --mode drive)."""
    c1_wlevs = [-0.85, -0.45, -0.15, 0.25, 0.80]
    c1_masks = ["c10", "c25", "c60", "c25s", None]
    db_wlevs = [0.0, -0.35, 0.35, 1.25]
    h0_links_base = [("wind_h00.dat", os.path.join(kit, "winds", "wind_h00.dat"))] + [
        (BOUNDSPEC_FILES[k], os.path.join(kit, "spcs", f"h00_{BOUNDSPEC_FILES[k]}")) for k in range(6)
    ]
    specs = []
    for i, (wl, mk) in enumerate(zip(c1_wlevs, c1_masks)):
        bot_p = info["dyn"]["masks"][mk]["bot"] if mk else os.path.join(kit, "assets", "nest.bot")
        links = [("nest.bot", bot_p)] + h0_links_base
        specs.append(("ds", f"ds_{i}", make_boundspec_deck(wl, "wind_h00.dat", BOUNDSPEC_FILES, with_dissurf=True), links, "stage21.mat"))
        if i < 4:
            specs.append(("no", f"no_{i}", make_boundspec_deck(wl, "wind_h00.dat", BOUNDSPEC_FILES, with_dissurf=False), links, "stage21.mat"))
    m3_src = os.path.join(ROOT, "tests", "cases", "m3_ladds_dissurf")
    db_txt_base = open(os.path.join(m3_src, "INPUT.swn"), encoding="ascii").read()
    if "SET DEPMIN 0.05" not in db_txt_base:
        die("m3_ladds_dissurf INPUT.swn missing 'SET DEPMIN 0.05'")
    for i, wl in enumerate(db_wlevs):
        db_txt_i = db_txt_base if wl == 0.0 else db_txt_base.replace("SET DEPMIN 0.05", f"SET LEVEL {wl:.4f}\nSET DEPMIN 0.05", 1)
        specs.append(("db", f"db_{i}", db_txt_i, [("m3_ladds.bot", os.path.join(m3_src, "m3_ladds.bot"))], "m3_ladds.mat"))
    return specs


def _is_within_root(path, root):
    if not path or not root:
        return False
    try:
        r_real = os.path.realpath(root)
        p_real = os.path.realpath(path)
        return os.path.commonpath([r_real, p_real]) == r_real
    except ValueError:
        return False


def verify_single_sp_provenance(prov_p, sp_p, ser_mat, inst_mat, ser_dir, inst_dir,
                                expected_serial_sha, work_root,
                                expected_inst_sha=None, expected_deck_sha=None, expected_inputs_sha=None):
    """Fail-closed end-to-end verification of a C1 savepoint provenance sidecar AND all on-disk inputs/decks/outputs."""
    for lbl, p in (("prov", prov_p), ("sp", sp_p), ("ser_mat", ser_mat), ("inst_mat", inst_mat),
                   ("ser_dir", ser_dir), ("inst_dir", inst_dir)):
        if not p:
            return False, f"missing {lbl} path"
        if not _is_within_root(p, work_root):
            return False, f"{lbl} escapes work_root ({work_root}): {p}"
    if not os.path.isfile(prov_p):
        return False, f"missing provenance sidecar: {prov_p}"
    for lbl, p in (("sp", sp_p), ("ser_mat", ser_mat), ("inst_mat", inst_mat)):
        if not os.path.isfile(p):
            return False, f"missing {lbl}: {p}"
    for lbl, d in (("ser_dir", ser_dir), ("inst_dir", inst_dir)):
        if not os.path.isdir(d):
            return False, f"missing {lbl}: {d}"
    try:
        prov = ev.load_strict(prov_p)
    except Exception as exc:
        return False, f"malformed provenance {prov_p}: {exc}"
    if not isinstance(prov, dict):
        return False, f"provenance not dict: {prov_p}"
    if prov.get("inst_eq_serial") is not True:
        return False, "inst_eq_serial is not True"
    if prov.get("serial_exe_sha256") != expected_serial_sha:
        return False, f"serial_exe_sha256 mismatch: {prov.get('serial_exe_sha256')} != {expected_serial_sha}"
    if expected_inst_sha is not None and prov.get("inst_exe_sha256") != expected_inst_sha:
        return False, f"inst_exe_sha256 mismatch: {prov.get('inst_exe_sha256')} != {expected_inst_sha}"
    if prov.get("ser_dir_name") != os.path.basename(ser_dir) or prov.get("inst_dir_name") != os.path.basename(inst_dir):
        return False, "ser_dir_name/inst_dir_name mismatch"
    want_deck = prov.get("deck_sha256")
    want_inputs = prov.get("inputs_sha256")
    if not want_deck or not isinstance(want_inputs, dict) or not want_inputs:
        return False, "missing deck_sha256 or inputs_sha256"
    if expected_deck_sha is not None and want_deck != expected_deck_sha:
        return False, f"deck_sha256 mismatch vs live spec: {want_deck} != {expected_deck_sha}"
    if expected_inputs_sha is not None and want_inputs != expected_inputs_sha:
        return False, "inputs_sha256 mismatch vs live spec"
    # Rehash BOTH ser_dir/INPUT and inst_dir/INPUT AND EVERY linked input file in BOTH directories on disk!
    for dtag, d in (("ser_dir", ser_dir), ("inst_dir", inst_dir)):
        inp_p = os.path.join(d, "INPUT")
        if not _is_within_root(inp_p, d) or not os.path.isfile(inp_p):
            return False, f"{dtag}: missing or escaped INPUT: {inp_p}"
        got_deck = ev.sha256_file(inp_p)
        if got_deck != want_deck:
            return False, f"{dtag}/INPUT deck_sha256 mismatch: {got_deck} != {want_deck}"
        for fname, exp_h in sorted(want_inputs.items()):
            if not isinstance(fname, str) or not fname or "/" in fname or "\\" in fname or fname in (".", ".."):
                return False, f"{dtag}: invalid input filename {fname!r}"
            fp = os.path.join(d, fname)
            if not os.path.isfile(fp):
                return False, f"{dtag}: missing linked input {fname}"
            got_h = ev.sha256_file(fp)
            if got_h != exp_h:
                return False, f"{dtag}/{fname} sha256 mismatch: {got_h} != {exp_h}"
    sp_sha = ev.sha256_file(sp_p)
    if sp_sha != prov.get("sp_sha256"):
        return False, f"sp_sha256 mismatch: {sp_sha} != {prov.get('sp_sha256')}"
    s1 = ev.sha256_file(ser_mat)
    s2 = ev.sha256_file(inst_mat)
    if s1 != s2:
        return False, f"ser_mat {s1} != inst_mat {s2}"
    if s1 != prov.get("ser_mat_sha256") or s2 != prov.get("inst_mat_sha256"):
        return False, "MAT sha256 does not match provenance sidecar"
    return True, prov


def verify_c1_sp_provenance(man, expected_serial_sha, work_root, kit=None, info=None):
    """Verify ALL 13 C1 savepoint provenance sidecars, live expected deck/input specs, oracle binaries,
    and BOTH staged serial+inst directories' on-disk INPUT & linked input files fail-closed before drive."""
    if man.get("serial_exe_sha256") != expected_serial_sha:
        return False, f"manifest serial_exe_sha256 {man.get('serial_exe_sha256')} != {expected_serial_sha}", 0
    ser_exe = man.get("serial_exe", "")
    if not ser_exe or not os.path.isfile(ser_exe) or ev.sha256_file(ser_exe) != expected_serial_sha:
        return False, f"serial_exe missing or sha256 mismatch: {ser_exe}", 0
    c1_sp = man.get("c1_sp") or {}
    inst_exe = c1_sp.get("inst_exe", "")
    inst_sha = c1_sp.get("inst_exe_sha256")
    if not inst_exe or not inst_sha or not os.path.isfile(inst_exe) or ev.sha256_file(inst_exe) != inst_sha:
        return False, f"inst_exe missing or sha256 mismatch: {inst_exe}", 0
    ds_list = c1_sp.get("ds") or []
    no_list = c1_sp.get("no") or []
    db_list = c1_sp.get("db") or []
    if len(ds_list) != 5 or len(no_list) != 4 or not isinstance(db_list, list) or len(db_list) != 4:
        return False, "v4_manifest.json missing 5 ds / 4 no / 4 db c1_sp entries (re-run --mode stage)", 0
    live_specs = {}
    if kit is not None and info is not None:
        for _grp, cid, deck_txt, links, _mat_nm in c1_sp_specs(kit, info):
            d_sha = hashlib.sha256(deck_txt.encode("ascii")).hexdigest()
            i_sha = {lnk: ev.sha256_file(tgt) for lnk, tgt in sorted(links)}
            live_specs[cid] = (d_sha, i_sha)
    att = c1_sp.get("attestation") or {}
    verified = 0
    for ent in ds_list + no_list + db_list:
        cid = ent.get("id")
        prov_p = ent.get("prov", "")
        exp_deck, exp_inputs = live_specs.get(cid, (None, None))
        if live_specs and (exp_deck is None or exp_inputs is None):
            return False, f"{cid}: unexpected c1_sp id not in live spec", verified
        ok, res = verify_single_sp_provenance(
            prov_p, ent.get("sp", ""), ent.get("ser_mat", ""), ent.get("inst_mat", ""),
            ent.get("ser_dir", ""), ent.get("inst_dir", ""),
            expected_serial_sha=expected_serial_sha, work_root=work_root,
            expected_inst_sha=inst_sha, expected_deck_sha=exp_deck, expected_inputs_sha=exp_inputs,
        )
        if not ok:
            return False, f"{cid}: {res}", verified
        if att.get(cid) != res:
            return False, f"{cid}: manifest attestation does not match on-disk provenance sidecar", verified
        verified += 1
    return True, "ok", verified


def run_lockstep_json(exe, cap, extra_args):
    cmd = [exe, cap] + extra_args
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    out = p.stdout.decode("utf-8", "replace").strip()
    lines = [ln for ln in out.splitlines() if ln.strip().startswith("{")]
    if not lines:
        die(f"m1pos_lockstep produced no JSON (rc={p.returncode}): {p.stderr.decode('utf-8','replace')[-300:]}")
    return p.returncode, ev.loads_strict(lines[-1])


def compile_and_run_c1_c2(build, work, kit, man):
    """Compile and run embedded C1 raw-state matrix + C2 6 mutants + P2-3 + P2-4 + C3 budget harness."""
    cpp_p = os.path.join(work, "c1_c2_harness.cpp")
    exe_p = os.path.join(work, "c1_c2_harness")
    res_p = os.path.join(work, "c1_c2_result.json")
    with open(cpp_p, "w", encoding="utf-8") as f:
        f.write(C1_C2_HARNESS_CPP)
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    cuda_lib = os.path.join(cuda_home, "lib")
    if not os.path.isfile(os.path.join(cuda_lib, "libcudart.so")):
        cuda_lib = os.path.join(cuda_home, "lib64")
    if not os.path.isfile(os.path.join(cuda_lib, "libcudart.so")):
        cuda_lib = os.path.join(cuda_home, "targets", "x86_64-linux", "lib")
    cxx = os.environ.get("CUDAHOSTCXX") or shutil.which("g++") or "g++"
    cmd = [
        cxx, "-O2", "-std=c++17", "-DSWG_HAVE_CUDA=1", "-ffp-contract=off",
        "-I", os.path.join(ROOT, "src"), cpp_p, "-o", exe_p,
        "-Wl,--whole-archive", os.path.join(build, "libswg_m1pos_val.a"), "-Wl,--no-whole-archive",
        os.path.join(build, "libswgnest.a"), os.path.join(build, "libswgcore.a"), os.path.join(build, "libswgroi.a"),
        f"-L{cuda_lib}", f"-Wl,-rpath,{cuda_lib}", "-lcudart", "-lpthread", "-ldl", "-lm",
    ]
    p_b = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    if p_b.returncode != 0:
        die(f"c1_c2_harness compile failed rc={p_b.returncode}:\n{p_b.stdout.decode('utf-8','replace')[-1200:]}")
    dyn_bot, _ = dyn_bottom_spec(kit)
    c1_sp = man.get("c1_sp") or {}
    if not c1_sp or len(c1_sp.get("ds", [])) != 5 or len(c1_sp.get("no", [])) != 4 or len(c1_sp.get("db", [])) != 4:
        die("v4_manifest.json missing 5 ds / 4 no / 4 db c1_sp savepoints (re-run --mode stage)")
    run_cmd = [
        exe_p,
        os.path.join(kit, "caps", "bs_ds_base.0001.swgc"),
        os.path.join(kit, "caps", "bs_no_base.0001.swgc"),
        man["m3"]["m3_jonswap_ds_db"]["cap"],
        dyn_bot["path"],
        os.path.join(kit, "masks", "c10.u8"),
        os.path.join(kit, "masks", "c25.u8"),
        os.path.join(kit, "masks", "c60.u8"),
        os.path.join(kit, "masks", "c25s.u8"),
        *[x["sp"] for x in c1_sp["ds"]],
        *[x["sp"] for x in c1_sp["no"]],
        *[x["sp"] for x in c1_sp["db"]],
        res_p,
    ]
    p_r = subprocess.run(run_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1200)
    print(p_r.stdout.decode("utf-8", "replace"), end="", flush=True)
    if not os.path.isfile(res_p):
        die(f"c1_c2_harness produced no JSON (rc={p_r.returncode})")
    data = ev.load_strict(res_p)
    for p_rm in (exe_p, cpp_p):
        if os.path.exists(p_rm):
            os.remove(p_rm)
    return p_r.returncode, data


def check_cuobjdump_occupancy(build, launch_geom, drv_override=None):
    """Verify strict & prod kSmemNoDia/kSmemDia regs, 0 spills/local, AND real CUDA driver occupancy at BOTH
    0 bytes AND exact actual launch geometry + dynamic SMEM bytes for BOTH WarpLane and BlockLane.
    Fails closed on ANY CUDA driver error, missing reading, or strict/prod parity mismatch!"""
    profiles = (
        ("rel_strict", os.path.join(build, "libswg_host.so")),
        ("rel_prod", os.path.join(build, "libswg_host_prod.so")),
    )
    if not isinstance(launch_geom, dict):
        return False, {"error": "missing launch_geom"}
    wg = launch_geom.get("warp") or {}
    cg = launch_geom.get("cta") or {}
    for nm, g in (("warp", wg), ("cta", cg)):
        if (not is_strict_int(g.get("threads_per_block")) or g["threads_per_block"] <= 0
                or not is_strict_int(g.get("smem_bytes")) or g["smem_bytes"] <= 0):
            return False, {"error": f"invalid actual launch_geom[{nm}]: {g}"}

    cuda_drv = drv_override
    ctx = ctypes.c_void_p(0)
    try:
        if cuda_drv is None:
            cuda_drv = ctypes.CDLL("libcuda.so.1")
        if cuda_drv.cuInit(0) != 0:
            return False, {"error": "cuInit failed"}
        dev = ctypes.c_int(0)
        if cuda_drv.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return False, {"error": "cuDeviceGet failed"}
        if cuda_drv.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) != 0 or not ctx.value:
            return False, {"error": "cuCtxCreate_v2 failed"}
    except OSError as exc:
        return False, {"error": f"libcuda load failed: {exc}"}

    want_keys = ("E1_BlockLane", "E1_WarpLane", "E2_BlockLane", "E2_WarpLane")
    out = {"launch_geom": launch_geom}
    all_ok = True
    try:
        for pname, so_p in profiles:
            p = subprocess.run(["cuobjdump", "--dump-resource-usage", so_p],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            if p.returncode != 0:
                return False, {pname: {"rc": p.returncode, "stderr": p.stderr.decode("utf-8", "replace")[:200]}}
            txt = p.stdout.decode("utf-8", "replace")
            found = {}
            sym_map = {}
            lines = txt.splitlines()
            for i, ln in enumerate(lines):
                if "level_kernel" in ln and "M1FastVariant" in ln and i + 1 < len(lines):
                    m_sym = re.search(r"Function\s+(\S+?):", ln)
                    m_var = re.search(r"M1FastVariantE(\d+)", ln)
                    m_lane = "BlockLane" if "BlockLane" in ln else ("WarpLane" if "WarpLane" in ln else "other")
                    m_reg = re.search(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", lines[i + 1])
                    if m_var and m_reg and m_sym:
                        k = f"E{m_var.group(1)}_{m_lane}"
                        reg, stk, lmem = int(m_reg.group(1)), int(m_reg.group(2)), int(m_reg.group(4))
                        found[k] = {"reg": reg, "stack": stk, "local": lmem}
                        sym_map[k] = m_sym.group(1)

            # Query REAL hardware occupancy via CUDA Driver API on extracted sm_61 CUBINs!
            # ANY non-zero CUDA driver error on ANY query fails closed immediately!
            td = tempfile.mkdtemp(prefix="swg_occ_")
            query_err = None
            try:
                pe = subprocess.run(["cuobjdump", "--extract-elf", "all", so_p],
                                    cwd=td, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
                if pe.returncode != 0:
                    query_err = f"cuobjdump --extract-elf failed rc={pe.returncode}"
                else:
                    for fn in sorted(os.listdir(td)):
                        if not fn.endswith(".cubin"):
                            continue
                        mod = ctypes.c_void_p(0)
                        if cuda_drv.cuModuleLoad(ctypes.byref(mod), os.path.join(td, fn).encode("utf-8")) != 0:
                            continue
                        try:
                            for k, sym in sym_map.items():
                                if k not in want_keys or "cuda_occ_blocks_per_sm_actual_smem" in found[k]:
                                    continue
                                cuf = ctypes.c_void_p(0)
                                if cuda_drv.cuModuleGetFunction(ctypes.byref(cuf), mod, sym.encode("ascii")) == 0:
                                    is_blk = "BlockLane" in k
                                    g = cg if is_blk else wg
                                    bsz0 = 128 if is_blk else 32
                                    bsza = g["threads_per_block"]
                                    smem_a = g["smem_bytes"]
                                    n0 = ctypes.c_int(0)
                                    na = ctypes.c_int(0)
                                    r0 = cuda_drv.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                                        ctypes.byref(n0), cuf, bsz0, ctypes.c_size_t(0))
                                    ra = cuda_drv.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                                        ctypes.byref(na), cuf, bsza, ctypes.c_size_t(smem_a))
                                    if r0 != 0:
                                        query_err = f"{pname}/{k} 0-smem cuOccupancy error rc={r0}"
                                        all_ok = False
                                        break
                                    if ra != 0:
                                        query_err = f"{pname}/{k} actual-smem({smem_a}B, {bsza}T) cuOccupancy error rc={ra}"
                                        all_ok = False
                                        break
                                    found[k]["cuda_occ_blocks_per_sm_0smem"] = n0.value
                                    found[k]["cuda_occ_blocks_per_sm_actual_smem"] = na.value
                                    found[k]["actual_threads_per_block"] = bsza
                                    found[k]["actual_smem_bytes"] = smem_a
                            if query_err is not None:
                                break
                        finally:
                            cuda_drv.cuModuleUnload(mod)
                        if query_err is not None:
                            break
            finally:
                shutil.rmtree(td, ignore_errors=True)

            if query_err is not None:
                found["_query_error"] = query_err
            p_ok = (query_err is None) and all(
                k in found
                and found[k]["reg"] <= 96 and found[k]["stack"] == 0 and found[k]["local"] == 0
                and is_strict_int(found[k].get("cuda_occ_blocks_per_sm_0smem"))
                and found[k]["cuda_occ_blocks_per_sm_0smem"] >= (5 if "BlockLane" in k else 20)
                and is_strict_int(found[k].get("cuda_occ_blocks_per_sm_actual_smem"))
                and found[k]["cuda_occ_blocks_per_sm_actual_smem"] > 0
                for k in want_keys
            )
            out[pname] = found
            if not p_ok:
                all_ok = False
    finally:
        if cuda_drv and ctx.value:
            cuda_drv.cuCtxDestroy_v2(ctx)
    # Require strict and prod real hardware occupancy to match identically on ALL 4 kernels at BOTH 0B and actual SMEM!
    if all_ok:
        for k in want_keys:
            for fld in ("cuda_occ_blocks_per_sm_0smem", "cuda_occ_blocks_per_sm_actual_smem"):
                if out["rel_strict"][k].get(fld) != out["rel_prod"][k].get(fld):
                    all_ok = False
    return all_ok, out


def drive_v4(kit, work, build, out_path, bench_out_path):
    ev.unlink_stale(out_path)
    ev.unlink_stale(bench_out_path)
    kit = os.path.abspath(kit)
    work = os.path.abspath(work)
    build = os.path.abspath(build)
    info = ev.load_strict(os.path.join(kit, "kit.json"))
    man = ev.load_strict(os.path.join(work, "v4_manifest.json"))

    serve_rel = os.path.join(build, "swg-serve")
    swangpu_exe = os.path.join(build, "host", "swangpu")
    lockstep_exe = os.path.join(build, "m1pos_lockstep")
    for p in (serve_rel, swangpu_exe, lockstep_exe):
        if not os.path.isfile(p):
            die(f"missing binary: {p}")

    odir = os.path.join(work, "out")
    if os.path.isdir(odir):
        shutil.rmtree(odir)
    os.makedirs(odir, exist_ok=True)

    checks = []

    def check(name, ok, **kw):
        checks.append({"name": name, "pass": bool(ok), **kw})
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}" + ("" if ok else f"  {json.dumps(kw)[:220]}"), flush=True)

    def score_mats(label, pairs, qty_list):
        tot_c = tot_m = 0
        notes = []
        for ours_p, ref_p in pairs:
            c, m, nts = mat_compare(ours_p, ref_p, qty_list)
            tot_c += c
            tot_m += m
            if nts:
                notes.extend(nts[:3])
        check(label, tot_c > 0 and tot_m == 0, compared_floats=tot_c, bit_diffs=tot_m, notes=notes[:6])

    # =========================================================================
    # A1 PROVENANCE: Fail-closed end-to-end verification of all 13 C1 savepoints + 7 negative self-tests!
    # =========================================================================
    want_serial_sha = pinned_sha()
    prov_ok, prov_msg, prov_n = verify_c1_sp_provenance(man, want_serial_sha, work, kit=kit, info=info)
    check("a1.c1_sp_provenance_verified", prov_ok and prov_n == 13, verified=prov_n, msg=prov_msg)
    if not prov_ok:
        die(f"C1 savepoint provenance verification failed: {prov_msg}")

    # Negative self-tests (in private td_prov scratch copy ONLY — NEVER mutating real symlinks or repo files!):
    td_prov = tempfile.mkdtemp(prefix="swg_prov_neg_", dir=work)
    try:
        db0 = man["c1_sp"]["db"][0]
        t_sp = os.path.join(td_prov, "db_0.swgsp")
        t_sm = os.path.join(td_prov, "db_0_ser.mat")
        t_im = os.path.join(td_prov, "db_0_inst.mat")
        t_pr = os.path.join(td_prov, "db_0.provenance.json")
        t_sdir = os.path.join(td_prov, "db_0_ser")
        t_idir = os.path.join(td_prov, "db_0_inst")
        shutil.copyfile(db0["sp"], t_sp)
        shutil.copyfile(db0["ser_mat"], t_sm)
        shutil.copyfile(db0["inst_mat"], t_im)
        shutil.copyfile(db0["prov"], t_pr)
        shutil.copytree(db0["ser_dir"], t_sdir, symlinks=True)
        shutil.copytree(db0["inst_dir"], t_idir, symlinks=True)
        man_clone = copy.deepcopy(man)
        man_clone["c1_sp"]["db"][0] = {
            "id": "db_0", "sp": t_sp, "ser_mat": t_sm, "inst_mat": t_im,
            "prov": t_pr, "ser_dir": t_sdir, "inst_dir": t_idir,
        }
        ok_base, msg_base, n_base = verify_c1_sp_provenance(man_clone, want_serial_sha, work, kit=kit, info=info)
        check("a1.neg_prov_clone_baseline_valid", ok_base and n_base == 13, msg=str(msg_base))

        # (1) & (2) Mutate db_0_ser/INPUT and db_0_inst/INPUT separately (DEPMIN 0.05 -> 0.06)
        for tag, dcur in (("ser", t_sdir), ("inst", t_idir)):
            inp_p = os.path.join(dcur, "INPUT")
            assert not os.path.islink(inp_p), f"refusing to mutate symlink: {inp_p}"
            orig_txt = open(inp_p, encoding="ascii").read()
            assert "DEPMIN 0.05" in orig_txt
            open(inp_p, "w", encoding="ascii").write(orig_txt.replace("DEPMIN 0.05", "DEPMIN 0.06", 1))
            ok_m, msg_m, _ = verify_c1_sp_provenance(man_clone, want_serial_sha, work, kit=kit, info=info)
            open(inp_p, "w", encoding="ascii").write(orig_txt)
            check(f"a1.neg_prov_mutated_{tag}_input_rejected",
                  (not ok_m) and ("deck_sha256 mismatch" in str(msg_m)), msg=str(msg_m))

        # (3) & (4) Mutate linked m3_ladds.bot (first '1' -> '2') in private db_0_ser and db_0_inst separately
        for tag, dcur in (("ser", t_sdir), ("inst", t_idir)):
            bot_p = os.path.join(dcur, "m3_ladds.bot")
            orig_target = os.readlink(bot_p) if os.path.islink(bot_p) else None
            orig_bot = open(bot_p, encoding="ascii").read()
            assert "1" in orig_bot
            os.unlink(bot_p)
            assert not os.path.islink(bot_p)
            open(bot_p, "w", encoding="ascii").write(orig_bot.replace("1", "2", 1))
            ok_b, msg_b, _ = verify_c1_sp_provenance(man_clone, want_serial_sha, work, kit=kit, info=info)
            os.unlink(bot_p)
            if orig_target is not None:
                os.symlink(orig_target, bot_p)
            else:
                open(bot_p, "w", encoding="ascii").write(orig_bot)
            check(f"a1.neg_prov_mutated_{tag}_bot_rejected",
                  (not ok_b) and ("m3_ladds.bot sha256 mismatch" in str(msg_b)), msg=str(msg_b))

        # (5) Flip 1 bit inside .swgsp payload (NOT header byte 0!)
        assert not os.path.islink(t_sp)
        sp_sz = os.path.getsize(t_sp)
        pay_off = min(256, sp_sz - 1)
        with open(t_sp, "r+b") as f:
            f.seek(pay_off)
            bp = f.read(1)
            f.seek(pay_off)
            f.write(bytes([bp[0] ^ 0x01]))
        ok_tamp, msg_tamp, _ = verify_c1_sp_provenance(man_clone, want_serial_sha, work, kit=kit, info=info)
        with open(t_sp, "r+b") as f:
            f.seek(pay_off)
            f.write(bp)
        check("a1.neg_sp_provenance_tampered_sp_rejected",
              (not ok_tamp) and ("sp_sha256 mismatch" in str(msg_tamp)), msg=str(msg_tamp))

        # (6) Path escape outside work_root
        man_esc = copy.deepcopy(man_clone)
        man_esc["c1_sp"]["db"][0]["sp"] = os.path.join(ROOT, "README.md")
        ok_esc, msg_esc, _ = verify_c1_sp_provenance(man_esc, want_serial_sha, work, kit=kit, info=info)
        check("a1.neg_prov_path_escape_rejected",
              (not ok_esc) and ("escapes work_root" in str(msg_esc)), msg=str(msg_esc))

        # (7) Missing provenance sidecar
        os.remove(t_pr)
        ok_miss, msg_miss, _ = verify_c1_sp_provenance(man_clone, want_serial_sha, work, kit=kit, info=info)
        check("a1.neg_sp_provenance_missing_sidecar_rejected",
              (not ok_miss) and ("missing provenance" in str(msg_miss)), msg=str(msg_miss))
    finally:
        shutil.rmtree(td_prov, ignore_errors=True)

    # =========================================================================
    # C1 RAW-STATE MATRIX (63 rows, j=2..MCMVAR) + C2 6 MUTANTS + A1/A2/A7 + P2-3 + P2-4 + C3 BUDGET
    # =========================================================================
    c12_rc, c12_data = compile_and_run_c1_c2(build, work, kit, man)
    launch_geom = c12_data.pop("_launch_geom", None)
    for k, v in sorted(c12_data.items()):
        check(f"c12.{k}", v.get("pass") is True, **{kk: vv for kk, vv in v.items() if kk != "pass"})
    check("c12.harness_rc0", c12_rc == 0, rc=c12_rc)

    # =========================================================================
    # C3/A8 OCCUPANCY: cuobjdump regs + REAL CUDA driver occupancy at BOTH 0B and ACTUAL dynamic SMEM
    #                  for BOTH WarpLane & BlockLane across strict & prod, PLUS fail-closed negative test!
    # =========================================================================
    occ_ok, occ_info = check_cuobjdump_occupancy(build, launch_geom)
    check("c3.cuobjdump_smem_regs_and_occupancy", occ_ok, kernels=occ_info)

    class _FailNonzeroSmemDrv:
        def __init__(self, real_drv):
            self._real = real_drv

        def cuOccupancyMaxActiveBlocksPerMultiprocessor(self, num_blocks, func, block_size, dyn_smem):
            sz = dyn_smem.value if isinstance(dyn_smem, ctypes.c_size_t) else int(dyn_smem)
            if sz != 0:
                return 1  # CUDA_ERROR_INVALID_VALUE only on nonzero dynamic SMEM!
            return self._real.cuOccupancyMaxActiveBlocksPerMultiprocessor(num_blocks, func, block_size, dyn_smem)

        def __getattr__(self, name):
            return getattr(self._real, name)

    neg_occ_ok, neg_occ_info = check_cuobjdump_occupancy(build, launch_geom, drv_override=_FailNonzeroSmemDrv(ctypes.CDLL("libcuda.so.1")))
    check("c3.neg_occupancy_fails_closed_on_nonzero_smem_error",
          neg_occ_ok is False,
          strict_err=(neg_occ_info.get("rel_strict") or {}).get("_query_error"),
          prod_err=(neg_occ_info.get("rel_prod") or {}).get("_query_error"))

    # =========================================================================
    # PILLAR 1: M1PosFast SMEM-resident DISSURF-only (`dsxs_fast`)
    # =========================================================================
    cli_env = dict(os.environ, LC_ALL="C")
    for cid in ("m3_jonswap_ds_only", "m3_collins_ds_only", "m3_madsen_ds_only"):
        cm = man["m3"][cid]
        mat_p = os.path.join(cm["rdir"], "m3_ladds.mat")
        if os.path.exists(mat_p):
            os.remove(mat_p)
        p = subprocess.run([swangpu_exe], cwd=cm["rdir"], env=cli_env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        check(f"p1.{cid}.swangpu_rc0", p.returncode == 0 and os.path.isfile(mat_p), rc=p.returncode)
        if p.returncode == 0 and os.path.isfile(mat_p):
            score_mats(f"p1.{cid}.cuda_vs_serial_0bit", [(mat_p, cm["ref_mat"])], QTY_8)

        rc_cu, j_cu = run_lockstep_json(lockstep_exe, cm["cap"], ["--backend", "cuda", "--mapping", "warp"])
        rc_cpu, j_cpu = run_lockstep_json(lockstep_exe, cm["cap"], ["--backend", "cpu"])
        rc_ser, j_ser = run_lockstep_json(lockstep_exe, cm["cap"],
                                          ["--backend", "cuda", "--mapping", "warp", "--force-serial-adddis"])
        check(
            f"p1.{cid}.smem_dsxs_eq_cpu_and_generic_serial_0bit",
            rc_cu == 0 and rc_cpu == 0 and rc_ser == 0
            and j_cu.get("smem_tile") is True and j_cu.get("no_dia") is True
            and j_cu.get("dsxs_fast") is True and j_cu.get("mode") == "fast"
            and j_cu.get("counters", {}).get("adddis_serial", -1) == 0
            and j_cpu.get("smem_tile") is False
            and j_ser.get("smem_tile") is False and j_ser.get("dsxs_fast") is False
            and j_ser.get("mode") == "adddis"
            and is_strict_int(j_cu.get("counters", {}).get("adddis"))
            and j_cu["counters"]["adddis"] > 0
            and j_ser.get("counters", {}).get("adddis_serial", 0) == j_ser.get("counters", {}).get("adddis", -1)
            and j_ser.get("counters", {}).get("adddis_serial", 0) > 0
            and j_cu.get("final_ac2_crc32") == j_cpu.get("final_ac2_crc32")
            and j_cu.get("final_compda_crc32") == j_cpu.get("final_compda_crc32")
            and j_cu.get("final_ac2_crc32") == j_ser.get("final_ac2_crc32")
            and j_cu.get("final_compda_crc32") == j_ser.get("final_compda_crc32"),
            cu_smem=j_cu.get("smem_tile"), cu_mode=j_cu.get("mode"),
            ser_smem=j_ser.get("smem_tile"), ser_mode=j_ser.get("mode"),
            ser_adddis_serial=j_ser.get("counters", {}).get("adddis_serial"),
            cu_ac2=j_cu.get("final_ac2_crc32"), ser_ac2=j_ser.get("final_ac2_crc32"),
            cu_cd=j_cu.get("final_compda_crc32"), ser_cd=j_ser.get("final_compda_crc32"),
        )

    cm_db = man["m3"]["m3_jonswap_ds_db"]
    rc_db_cu, j_db_cu = run_lockstep_json(lockstep_exe, cm_db["cap"], ["--backend", "cuda", "--mapping", "warp"])
    rc_db_cpu, j_db_cpu = run_lockstep_json(lockstep_exe, cm_db["cap"], ["--backend", "cpu"])
    check(
        "p1.m3_ds_db.stays_adddis_and_eq_cpu",
        rc_db_cu == 0 and rc_db_cpu == 0
        and j_db_cu.get("smem_tile") is False
        and j_db_cu.get("final_ac2_crc32") == j_db_cpu.get("final_ac2_crc32")
        and j_db_cu.get("final_compda_crc32") == j_db_cpu.get("final_compda_crc32"),
        cu_smem=j_db_cu.get("smem_tile"),
        cu_cd=j_db_cu.get("final_compda_crc32"), cpu_cd=j_db_cpu.get("final_compda_crc32"),
    )

    bs_ds_cap = os.path.join(kit, "caps", "bs_ds_base.0001.swgc")
    for mtag, mcap in (("m3_ds_only", man["m3"]["m3_jonswap_ds_only"]["cap"]), ("tenerife_bs_ds", bs_ds_cap)):
        rc_c, j_c = run_lockstep_json(lockstep_exe, mcap, ["--backend", "cuda", "--mapping", "warp"])
        rc_m, j_m = run_lockstep_json(lockstep_exe, mcap, ["--backend", "cuda", "--mapping", "warp", "--mutant", "surf"])
        check(
            f"p1.mutant_surf_caught.{mtag}",
            rc_c == 0 and j_c.get("smem_tile") is True and j_m.get("smem_tile") is True
            and (j_m.get("final_compda_crc32") != j_c.get("final_compda_crc32")
                 or j_m.get("final_ac2_crc32") != j_c.get("final_ac2_crc32")),
            clean_cd=j_c.get("final_compda_crc32"), mut_cd=j_m.get("final_compda_crc32"),
            smem_tile=j_m.get("smem_tile"),
        )

    t0 = time.monotonic()
    rc_bs_cu, j_bs_cu = run_lockstep_json(lockstep_exe, bs_ds_cap, ["--backend", "cuda", "--mapping", "warp", "--executor", "graph"])
    bs_cu_wall = time.monotonic() - t0
    rc_bs_cpu, j_bs_cpu = run_lockstep_json(lockstep_exe, bs_ds_cap, ["--backend", "cpu"])
    rc_bs_ser, j_bs_ser = run_lockstep_json(lockstep_exe, bs_ds_cap,
                                            ["--backend", "cuda", "--mapping", "warp", "--force-serial-adddis"])
    check(
        "p1.tenerife_bs_ds.lockstep_smem_eq_cpu_and_generic_serial_0bit",
        rc_bs_cu == 0 and rc_bs_cpu == 0 and rc_bs_ser == 0
        and j_bs_cu.get("smem_tile") is True and j_bs_cu.get("no_dia") is True
        and j_bs_cu.get("dsxs_fast") is True and j_bs_cu.get("mode") == "fast"
        and j_bs_cu.get("counters", {}).get("adddis_serial", -1) == 0
        and j_bs_cpu.get("smem_tile") is False
        and j_bs_ser.get("smem_tile") is False and j_bs_ser.get("dsxs_fast") is False
        and j_bs_ser.get("mode") == "adddis"
        and j_bs_ser.get("counters", {}).get("adddis_serial", 0) == j_bs_ser.get("counters", {}).get("adddis", -1)
        and j_bs_ser.get("counters", {}).get("adddis_serial", 0) > 0
        and j_bs_cu.get("final_ac2_crc32") == j_bs_cpu.get("final_ac2_crc32")
        and j_bs_cu.get("final_compda_crc32") == j_bs_cpu.get("final_compda_crc32")
        and j_bs_cu.get("final_ac2_crc32") == j_bs_ser.get("final_ac2_crc32")
        and j_bs_cu.get("final_compda_crc32") == j_bs_ser.get("final_compda_crc32"),
        cu_wall_s=round(bs_cu_wall, 4), arena_bytes=j_bs_cu.get("arena_bytes"),
        ser_smem=j_bs_ser.get("smem_tile"), ser_mode=j_bs_ser.get("mode"),
        ser_adddis_serial=j_bs_ser.get("counters", {}).get("adddis_serial"),
    )

    # =========================================================================
    # PILLAR 2 + PILLAR 3: Heterogeneous G=B swg-serve Parity, P2-5 Telemetry & Negative Probes
    # =========================================================================
    hours16 = info["hours_16"]
    dyn = info["dyn"]
    dyn_bot, dyn_inp = dyn_bottom_spec(kit)

    def mk_bs_hour(h, out_p, wind_fmt="mcgrd", label=None):
        hm = hours16[h]
        wm = hm[wind_fmt]
        return {
            "label": label or f"h{h:02d}",
            "wlev": hm["wlev"],
            "wind": {"format": wind_fmt, "path": wm["path"], "bytes": wm["bytes"], "crc32": wm["crc32"]},
            "bnd": {"spc_paths": [x["path"] for x in hm["spcs"]], "crc32s": [x["crc32"] for x in hm["spcs"]]},
            "output": out_p,
        }

    def mk_dyn_hour(h, mkey, out_p):
        r = mk_bs_hour(h, out_p, label=f"dyn_h{h:02d}")
        if mkey is not None:
            m = dyn["masks"][mkey]
            r["wet_mask"] = {"path": m["path"], "bytes": m["bytes"], "crc32": m["crc32"]}
        return r

    srv = ServeClient(serve_rel, [kit, work], backend="cuda")
    try:
        # (1) canairy_nest with_dissurf 4 distinct-wlev hours in ONE heterogeneous tile
        ld_can_ds = srv.must({
            "op": "load_stage21", "name": "can4_ds",
            "capsule": man["can4_ds_cap"],
            "heterogeneous_wlev": True, "max_tile": 4, "executor": "graph",
        })
        check(
            "p1_p2.canairy_with_dissurf.load_flags",
            ld_can_ds.get("heterogeneous_wlev") is True
            and ld_can_ds.get("dsxs_fast") is True
            and ld_can_ds.get("smem_tile") is True
            and ld_can_ds.get("no_dia") is True
            and ld_can_ds.get("mode") == "fast"
            and ld_can_ds.get("tile_limited_by") == "explicit"
            and is_strict_int(ld_can_ds.get("slot_pin_bytes")) and ld_can_ds["slot_pin_bytes"] > 0
            and is_strict_int(ld_can_ds.get("pinned_total")) and ld_can_ds["pinned_total"] > 0
            and ld_can_ds.get("ndepth") == 4 and ld_can_ds.get("effective_tile") == 4
            and ld_can_ds.get("streams") == 1,
            load=ld_can_ds,
        )
        can_hrs = []
        for ent in man["can4_ds"]:
            h = ent["hour"]
            wm = hours16[h]["mcgrd"]
            can_hrs.append({
                "label": f"can4_ds_h{h:02d}", "wlev": ent["wlev"],
                "wind": {"format": "mcgrd", "path": wm["path"], "bytes": wm["bytes"], "crc32": wm["crc32"]},
                "bnd": {"spc_paths": [ent["spc"]]},
                "output": os.path.join(odir, f"can4_ds_h{h:02d}.mat"),
            })
        r_can_ds = srv.must({"op": "run_stage21", "name": "can4_ds", "hours": can_hrs, "group_by_wlev": True})
        check("p1_p2.canairy_with_dissurf.single_tile",
              r_can_ds.get("tiles_executed") == 1 and r_can_ds.get("graph_rebuilds") == 0
              and is_strict_int(r_can_ds.get("graph_updates")),
              tiles=r_can_ds.get("tiles_executed"), gr=r_can_ds.get("graph_rebuilds"), gu=r_can_ds.get("graph_updates"))
        score_mats(
            "p1_p2.canairy_with_dissurf.b4_vs_serial_0bit",
            [(os.path.join(odir, f"can4_ds_h{e['hour']:02d}.mat"), e["ref_mat"]) for e in man["can4_ds"]],
            QTY_8,
        )
        srv.must({"op": "unload_stage21", "name": "can4_ds"})

        # (2) Tenerife bs_ds (with_dissurf, 8 distinct-wlev hours) across graph/levels/queue/auto/prep_threads/max_pin_bytes
        b1_ds_hrs_meta = {}
        srv.must({"op": "load_stage21", "name": "bs_ds_b1", "capsule": bs_ds_cap, "streams": 1, "max_tile": 1})
        r_ds_b1 = srv.must({
            "op": "run_stage21", "name": "bs_ds_b1",
            "hours": [mk_bs_hour(h, os.path.join(odir, f"bs_ds_b1_h{h:02d}.mat")) for h in range(8)],
        })
        for hr in r_ds_b1["hours"]:
            b1_ds_hrs_meta[hr["label"]] = (hr["iterations"], hr["accur"], hr["mat_crc32"])
        srv.must({"op": "unload_stage21", "name": "bs_ds_b1"})

        auto_default_tile = 0
        pt8_crcs = None
        pt1_crcs = None
        for tag, lcfg, want_tiles in (
            ("b4_levels", {"heterogeneous_wlev": True, "max_tile": 4, "executor": "levels", "prep_threads": 0}, 2),
            ("b4_queue", {"heterogeneous_wlev": True, "max_tile": 4, "executor": "queue", "prep_threads": 0}, 2),
            ("b8_graph_auto_pt", {"heterogeneous_wlev": True, "max_tile": 8, "executor": "graph", "prep_threads": 0}, 1),
            ("b8_graph_pt1", {"heterogeneous_wlev": True, "max_tile": 8, "executor": "graph", "prep_threads": 1}, 1),
            ("auto_vram_graph", {"heterogeneous_wlev": True, "max_tile": "auto", "executor": "graph"}, None),
        ):
            nm = f"bs_ds_{tag}"
            req = {"op": "load_stage21", "name": nm, "capsule": bs_ds_cap}
            req.update(lcfg)
            ld = srv.must(req)
            st0 = srv.must({"op": "stats"})
            hrs = [mk_bs_hour(h, os.path.join(odir, f"{nm}_h{h:02d}.mat")) for h in range(8)]
            r = srv.must({"op": "run_stage21", "name": nm, "hours": hrs, "group_by_wlev": True})
            st1 = srv.must({"op": "stats"})
            eff_tile = ld.get("effective_tile")
            if tag == "auto_vram_graph":
                auto_default_tile = eff_tile
            if tag == "b8_graph_auto_pt":
                pt8_crcs = [hr["mat_crc32"] for hr in r["hours"]]
            if tag == "b8_graph_pt1":
                pt1_crcs = [hr["mat_crc32"] for hr in r["hours"]]
            exp_tiles = want_tiles if want_tiles is not None else math.ceil(8 / eff_tile)
            iter_match = all(
                (hr["iterations"], hr["accur"], hr["mat_crc32"]) == b1_ds_hrs_meta[hr["label"]]
                for hr in r["hours"]
            )
            want_lim = "explicit" if lcfg.get("max_tile") != "auto" else ld.get("tile_limited_by")
            check(
                f"p2_p3.bs_ds.{tag}.telemetry_and_0alloc",
                ld.get("heterogeneous_wlev") is True
                and ld.get("dsxs_fast") is True and ld.get("smem_tile") is True and ld.get("no_dia") is True
                and ld.get("mode") == "fast" and isinstance(ld.get("stored_qtl2_active"), bool)
                and is_strict_int(ld.get("slot_pin_bytes")) and ld["slot_pin_bytes"] > 0
                and is_strict_int(ld.get("pinned_total")) and ld["pinned_total"] > 0
                and is_strict_int(ld.get("max_pin_bytes")) and ld["max_pin_bytes"] >= (2 << 30)
                and ld.get("tile_limited_by") in ("vram", "pin", "max", "explicit")
                and ld.get("tile_limited_by") == want_lim
                and is_strict_int(eff_tile) and 2 <= eff_tile <= 64
                and ld.get("ndepth") == eff_tile
                and r.get("tiles_executed") == exp_tiles
                and r.get("graph_rebuilds") == 0
                and st0.get("device_allocs") == st1.get("device_allocs")
                and iter_match,
                eff_tile=eff_tile, limited_by=ld.get("tile_limited_by"),
                max_pin=ld.get("max_pin_bytes"), pin_tot=ld.get("pinned_total"),
                tiles=r.get("tiles_executed"), gr=r.get("graph_rebuilds"),
                allocs=(st0.get("device_allocs"), st1.get("device_allocs")), iter_match=iter_match,
            )
            score_mats(
                f"p2_p3.bs_ds.{tag}.vs_serial_0bit",
                [(os.path.join(odir, f"{nm}_h{h:02d}.mat"), os.path.join(kit, "ref", f"bs_ds_h{h:02d}.mat"))
                 for h in range(8)],
                QTY_8,
            )
            if tag == "b4_levels":
                # Also verify H mod B != 0 (5 hours on B=4) + 2nd run on SAME executor!
                hrs5 = [mk_bs_hour(h, os.path.join(odir, f"{nm}_run2_h{h:02d}.mat")) for h in (0, 2, 4, 6, 7)]
                r2 = srv.must({"op": "run_stage21", "name": nm, "hours": hrs5, "group_by_wlev": True})
                check("c3.bs_ds.h_mod_b_nonzero_2nd_run",
                      r2.get("tiles_executed") == 2 and r2.get("graph_rebuilds") == 0,
                      tiles=r2.get("tiles_executed"), gr=r2.get("graph_rebuilds"))
                score_mats(
                    "c3.bs_ds.h_mod_b_nonzero_2nd_run_0bit",
                    [(os.path.join(odir, f"{nm}_run2_h{h:02d}.mat"), os.path.join(kit, "ref", f"bs_ds_h{h:02d}.mat"))
                     for h in (0, 2, 4, 6, 7)],
                    QTY_8,
                )
            srv.must({"op": "unload_stage21", "name": nm})

        check("c3.prep_threads_1_eq_8_crcs", pt1_crcs is not None and pt1_crcs == pt8_crcs,
              n=len(pt1_crcs or []))

        # P2-5 explicit max_pin_bytes cap switches tile_limited_by -> "pin" and bounds pinned_total!
        pin_cap = 600 * 1024 * 1024
        ld_pin = srv.must({
            "op": "load_stage21", "name": "bs_ds_pin_cap", "capsule": bs_ds_cap,
            "heterogeneous_wlev": True, "max_tile": "auto", "max_pin_bytes": pin_cap, "executor": "graph",
        })
        check(
            "p2_5.max_pin_bytes_override_limits_tile",
            ld_pin.get("tile_limited_by") == "pin"
            and is_strict_int(ld_pin.get("pinned_total")) and ld_pin["pinned_total"] <= pin_cap
            and is_strict_int(ld_pin.get("effective_tile")) and ld_pin["effective_tile"] < auto_default_tile
            and ld_pin.get("max_pin_bytes") == pin_cap,
            tile_limited_by=ld_pin.get("tile_limited_by"), pinned_total=ld_pin.get("pinned_total"),
            eff_tile=ld_pin.get("effective_tile"), auto_default_tile=auto_default_tile,
        )
        srv.must({"op": "unload_stage21", "name": "bs_ds_pin_cap"})

        # (3) Tenerife dyn (no_dissurf, 8 mixed wet_mask + unmasked + distinct wlev hours)
        bs_no_cap = os.path.join(kit, "caps", "bs_no_base.0001.swgc")
        dyn_ser_rc = {}
        for ent in dyn["hours"]:
            dyn_ser_rc[f"dyn_h{ent['hour']:02d}"] = ent.get("serial_removed_rc", [])

        srv.must({"op": "load_stage21", "name": "dyn_b1", "capsule": bs_no_cap, "streams": 1, "max_tile": 1,
                  "bottom": dyn_bot, "bottom_inpgrid": dyn_inp})
        r_dyn_b1 = srv.must({
            "op": "run_stage21", "name": "dyn_b1",
            "hours": [mk_dyn_hour(h, k, os.path.join(odir, f"dyn_b1_h{h:02d}.mat")) for h, k in DYN_HOURS],
        })
        b1_dyn_meta = {hr["label"]: (hr["iterations"], hr["accur"], hr["mat_crc32"]) for hr in r_dyn_b1["hours"]}
        srv.must({"op": "unload_stage21", "name": "dyn_b1"})

        dyn_s1_crcs = None
        dyn_s2_crcs = None
        for tag, lcfg, want_tiles in (
            ("b4_graph", {"heterogeneous_wlev": True, "max_tile": 4, "executor": "graph"}, 2),
            ("b4_levels", {"heterogeneous_wlev": True, "max_tile": 4, "executor": "levels"}, 2),
            ("b4_queue", {"heterogeneous_wlev": True, "max_tile": 4, "executor": "queue"}, 2),
            ("b8_graph_1tile", {"heterogeneous_wlev": True, "max_tile": 8, "executor": "graph"}, 1),
            ("s2_b4_graph", {"heterogeneous_wlev": True, "streams": 2, "max_tile": 4, "executor": "graph"}, 2),
        ):
            nm = f"dyn_{tag}"
            req = {"op": "load_stage21", "name": nm, "capsule": bs_no_cap, "bottom": dyn_bot, "bottom_inpgrid": dyn_inp}
            req.update(lcfg)
            ld = srv.must(req)
            hrs = [mk_dyn_hour(h, k, os.path.join(odir, f"{nm}_h{h:02d}.mat")) for h, k in DYN_HOURS]
            r = srv.must({"op": "run_stage21", "name": nm, "hours": hrs, "group_by_wlev": True})
            if tag == "b4_graph":
                dyn_s1_crcs = [hr["mat_crc32"] for hr in r["hours"]]
                # H mod B != 0 (5 mixed masked hours on B=4 graph) + 2nd run on SAME executor!
                hrs5 = [mk_dyn_hour(h, k, os.path.join(odir, f"{nm}_r2_h{h:02d}.mat")) for h, k in DYN_HOURS[:5]]
                r2 = srv.must({"op": "run_stage21", "name": nm, "hours": hrs5, "group_by_wlev": True})
                check("c3.dyn.h_mod_b_nonzero_2nd_run_graph",
                      r2.get("tiles_executed") == 2 and r2.get("graph_rebuilds") == 0,
                      tiles=r2.get("tiles_executed"), gr=r2.get("graph_rebuilds"))
                pairs2 = [
                    (os.path.join(odir, f"{nm}_r2_h{h:02d}.mat"),
                     os.path.join(kit, "ref", f"bs_no_h{h:02d}.mat" if k is None else f"dyn_h{h:02d}.mat"))
                    for h, k in DYN_HOURS[:5]
                ]
                score_mats("c3.dyn.h_mod_b_nonzero_2nd_run_graph_0bit", pairs2, QTY_7)
            if tag == "s2_b4_graph":
                dyn_s2_crcs = [hr["mat_crc32"] for hr in r["hours"]]
            rc_ok = all((hr.get("g1") or {}).get("solver_removed_rc", []) == dyn_ser_rc[hr["label"]] for hr in r["hours"])
            iter_ok = all((hr["iterations"], hr["accur"], hr["mat_crc32"]) == b1_dyn_meta[hr["label"]] for hr in r["hours"])
            check(
                f"p2_p3.dyn.{tag}.tile_rc_iter_match",
                ld.get("heterogeneous_wlev") is True and r.get("tiles_executed") == want_tiles
                and r.get("graph_rebuilds") == 0 and rc_ok and iter_ok,
                tiles=r.get("tiles_executed"), gr=r.get("graph_rebuilds"), rc_ok=rc_ok, iter_ok=iter_ok,
            )
            pairs = []
            for h, k in DYN_HOURS:
                ref_p = os.path.join(kit, "ref", f"bs_no_h{h:02d}.mat" if k is None else f"dyn_h{h:02d}.mat")
                pairs.append((os.path.join(odir, f"{nm}_h{h:02d}.mat"), ref_p))
            score_mats(f"p2_p3.dyn.{tag}.vs_serial_0bit", pairs, QTY_7)
            srv.must({"op": "unload_stage21", "name": nm})

        check("c3.streams_1_eq_2_crcs", dyn_s1_crcs is not None and dyn_s1_crcs == dyn_s2_crcs,
              n=len(dyn_s1_crcs or []))

        # (4) Tenerife dyn_ds: with_dissurf + dynamic wet_mask + format="inpgrid" (incl. raw -0.0f wind) in ONE B=4 tile!
        ld_dds = srv.must({
            "op": "load_stage21", "name": "dyn_ds_b4",
            "capsule": bs_ds_cap, "bottom": dyn_bot, "bottom_inpgrid": dyn_inp,
            "heterogeneous_wlev": True, "max_tile": 4, "executor": "graph",
        })
        dds_hrs = []
        for ent in man["dyn_ds"]:
            h = ent["hour"]
            hm = hours16[h]
            m = dyn["masks"][ent["mask"]]
            w = ent["wind_inpgrid"]
            dds_hrs.append({
                "label": f"dyn_ds_h{h:02d}", "wlev": ent["wlev"],
                "wind": {"format": "inpgrid", "path": w["path"], "bytes": w["bytes"], "crc32": w["crc32"]},
                "bnd": {"spc_paths": [x["path"] for x in hm["spcs"]], "crc32s": [x["crc32"] for x in hm["spcs"]]},
                "wet_mask": {"path": m["path"], "bytes": m["bytes"], "crc32": m["crc32"]},
                "output": os.path.join(odir, f"dyn_ds_h{h:02d}.mat"),
            })
        r_dds = srv.must({"op": "run_stage21", "name": "dyn_ds_b4", "hours": dds_hrs, "group_by_wlev": True})
        dds_rc_ok = all(
            (hr.get("g1") or {}).get("solver_removed_rc", []) == man["dyn_ds"][i]["serial_removed_rc"]
            for i, hr in enumerate(r_dds["hours"])
        )
        check(
            "p1_p2_p3.dyn_ds_inpgrid_neg0.load_and_rc",
            ld_dds.get("dsxs_fast") is True and ld_dds.get("wind_inpgrid") is True
            and ld_dds.get("ndepth") == 4 and r_dds.get("tiles_executed") == 1
            and r_dds.get("graph_rebuilds") == 0 and dds_rc_ok,
            tiles=r_dds.get("tiles_executed"), gr=r_dds.get("graph_rebuilds"), rc_ok=dds_rc_ok,
        )
        score_mats(
            "p1_p2_p3.dyn_ds_inpgrid_neg0.b4_vs_serial_0bit",
            [(os.path.join(odir, f"dyn_ds_h{e['hour']:02d}.mat"), e["ref_mat"]) for e in man["dyn_ds"]],
            QTY_8,
        )

        # (5) Fail-closed negative probes inside heterogeneous B=4 tile (on live dyn_ds_b4!)
        neg_dir = os.path.join(odir, "neg")
        os.makedirs(neg_dir, exist_ok=True)
        ovf_p = os.path.join(neg_dir, "ovf_wind.f32")
        with open(hours16[0]["mcgrd"]["path"], "rb") as f:
            ovf_wb = bytearray(f.read())
        n_f32 = len(ovf_wb) // 4
        struct.pack_into(f"<{n_f32}f", ovf_wb, 0, *([1e38] * n_f32))
        with open(ovf_p, "wb") as f:
            f.write(ovf_wb)
        ovf_b, ovf_crc = crc32_file(ovf_p)
        nf_hrs = [mk_bs_hour(h, os.path.join(neg_dir, f"nf_h{h}.mat"), label=f"ok_h{h}") for h in (0, 1, 2, 3)]
        nf_hrs[2]["label"] = "bad_nf_h2"
        nf_hrs[2]["wind"] = {"format": "mcgrd", "path": ovf_p, "bytes": ovf_b, "crc32": ovf_crc}
        r_nf = srv.call({"op": "run_stage21", "name": "dyn_ds_b4", "hours": nf_hrs, "group_by_wlev": True})
        fail_nf = r_nf.get("failure") or {}
        leaked_nf = [f for f in os.listdir(neg_dir) if f.endswith(".mat") or ".swgtmp." in f]
        check(
            "neg.hetero_b4_nonfinite_pinpoint_h2",
            r_nf.get("ok") is False
            and is_strict_int(r_nf.get("outputs_written")) and r_nf["outputs_written"] == 0
            and fail_nf.get("code") == "non_finite"
            and fail_nf.get("hour_indices") == [2]
            and fail_nf.get("hour_labels") == ["bad_nf_h2"]
            and len(leaked_nf) == 0,
            reply=r_nf, leaked=leaked_nf,
        )

        refo_mask_p = os.path.join(kit, "masks", "r_refonly.u8")
        if not os.path.isfile(refo_mask_p):
            m0 = dyn["masks"]["c25"]
            refo = bytearray(open(m0["path"], "rb").read())
            base_land = {i for i, t in enumerate(open(os.path.join(kit, "assets", "nest.bot")).read().split())
                         if float(t) == -999.0}
            blk = next(i for i in sorted(base_land)
                       if i % 315 + 2 < 315 and i // 315 + 2 < 246
                       and all((i + dx + dy * 315) in base_land for dx in (0, 1, 2) for dy in (0, 1, 2)))
            for dx in (0, 1, 2):
                for dy in (0, 1, 2):
                    refo[blk + dx + dy * 315] = 1
            refo_mask_p = os.path.join(neg_dir, "r_refonly.u8")
            with open(refo_mask_p, "wb") as f:
                f.write(bytes(refo))
        rb_, rc_ = crc32_file(refo_mask_p)
        rm_hrs = [mk_dyn_hour(h, k, os.path.join(neg_dir, f"rm_h{h}.mat")) for h, k in ((0, "c10"), (1, "c25"), (2, "c60"))]
        h_badm = mk_bs_hour(3, os.path.join(neg_dir, "rm_bad.mat"), label="bad_refonly")
        h_badm["wet_mask"] = {"path": refo_mask_p, "bytes": rb_, "crc32": rc_}
        rm_hrs.append(h_badm)
        r_rm = srv.call({"op": "run_stage21", "name": "dyn_ds_b4", "hours": rm_hrs, "group_by_wlev": True})
        fail_rm = r_rm.get("failure") or {}
        leaked_rm = [f for f in os.listdir(neg_dir) if f.endswith(".mat") or ".swgtmp." in f]
        check(
            "neg.hetero_b4_refonly_mask_refused",
            r_rm.get("ok") is False
            and is_strict_int(r_rm.get("outputs_written")) and r_rm["outputs_written"] == 0
            and fail_rm.get("code") == "refused"
            and len(leaked_rm) == 0,
            reply=r_rm, leaked=leaked_rm,
        )

        post_p = os.path.join(odir, "post_neg_h00.mat")
        r_post = srv.must({"op": "run_stage21", "name": "dyn_ds_b4", "hours": [mk_bs_hour(0, post_p)]})
        check("neg.hetero_post_refusal_healthy", r_post.get("ok") is True)
        score_mats("neg.hetero_post_refusal_0bit", [(post_p, os.path.join(kit, "ref", "bs_ds_h00.mat"))], QTY_8)
        srv.must({"op": "unload_stage21", "name": "dyn_ds_b4"})

        ld_leg = srv.must({"op": "load_stage21", "name": "leg_f4", "capsule": man["legacy_cap"], "streams": 1, "max_tile": 1})
        w0_in = man["dyn_ds"][0]["wind_inpgrid"]
        h_leg = mk_bs_hour(0, os.path.join(neg_dir, "leg_f4.mat"))
        h_leg["wind"] = {"format": "inpgrid", "path": w0_in["path"], "bytes": w0_in["bytes"], "crc32": w0_in["crc32"]}
        r_leg = srv.call({"op": "run_stage21", "name": "leg_f4", "hours": [h_leg]})
        err_leg = str(r_leg.get("error", ""))
        check(
            "neg.f4_legacy_capsule_refusal_text",
            ld_leg.get("wind_inpgrid") is False
            and r_leg.get("ok") is False
            and is_strict_int(r_leg.get("outputs_written")) and r_leg["outputs_written"] == 0
            and (r_leg.get("failure") or {}).get("code") == "refused"
            and "recapture the base capsule with current swangpu_val" in err_leg
            and "use mcgrd/grid" not in err_leg
            and not os.path.exists(os.path.join(neg_dir, "leg_f4.mat")),
            wind_inpgrid=ld_leg.get("wind_inpgrid"), error=err_leg, failure=r_leg.get("failure"),
        )
        srv.must({"op": "unload_stage21", "name": "leg_f4"})

        # A3: max_pin_bytes=1 MUST refuse BEFORE any device or pinned-host allocation (auto AND explicit max_tile=1!)
        st_pin0 = srv.must({"op": "stats"})
        r_pin_auto = srv.call({
            "op": "load_stage21", "name": "pin1_auto", "capsule": bs_ds_cap,
            "heterogeneous_wlev": True, "max_tile": "auto", "max_pin_bytes": 1,
        })
        st_pin1 = srv.must({"op": "stats"})
        r_pin_exp = srv.call({
            "op": "load_stage21", "name": "pin1_exp", "capsule": bs_ds_cap,
            "heterogeneous_wlev": True, "max_tile": 1, "max_pin_bytes": 1,
        })
        st_pin2 = srv.must({"op": "stats"})
        check(
            "neg.a3_max_pin_bytes_1_refused_0alloc",
            r_pin_auto.get("ok") is False and "max_pin_bytes" in str(r_pin_auto.get("error", ""))
            and r_pin_exp.get("ok") is False and "max_pin_bytes" in str(r_pin_exp.get("error", ""))
            and st_pin1.get("device_allocs") == st_pin0.get("device_allocs")
            and st_pin1.get("device_bytes") == st_pin0.get("device_bytes")
            and st_pin2.get("device_allocs") == st_pin0.get("device_allocs")
            and st_pin2.get("device_bytes") == st_pin0.get("device_bytes"),
            err_auto=str(r_pin_auto.get("error", ""))[:140],
            err_exp=str(r_pin_exp.get("error", ""))[:140],
        )

        # A5 Phase 1: hour 0 all-dry wet_mask (CGBOUN/refused) MUST beat hour 1 missing wind file path!
        srv.must({
            "op": "load_stage21", "name": "a5_p1", "capsule": bs_ds_cap,
            "bottom": dyn_bot, "bottom_inpgrid": dyn_inp,
            "heterogeneous_wlev": True, "max_tile": 2, "prep_threads": 4,
        })
        dry_mask_p = os.path.join(neg_dir, "all_dry.u8")
        with open(dry_mask_p, "wb") as f:
            f.write(b"\x00" * (315 * 246))
        db_, dc_ = crc32_file(dry_mask_p)
        h_a5_0 = mk_bs_hour(0, os.path.join(neg_dir, "a5_h0.mat"), label="dry_h0")
        h_a5_0["wet_mask"] = {"path": dry_mask_p, "bytes": db_, "crc32": dc_}
        h_a5_1 = mk_bs_hour(1, os.path.join(neg_dir, "a5_h1.mat"), label="missing_wind_h1")
        h_a5_1["wind"] = {
            "format": "mcgrd", "path": os.path.join(neg_dir, "does_not_exist_wind.f32"),
            "bytes": h_a5_1["wind"]["bytes"], "crc32": h_a5_1["wind"]["crc32"],
        }
        r_a5_p1 = srv.call({"op": "run_stage21", "name": "a5_p1", "hours": [h_a5_0, h_a5_1]})
        f_a5_p1 = r_a5_p1.get("failure") or {}
        check(
            "neg.a5_phase1_lowest_hour_beats_later_missing_wind",
            r_a5_p1.get("ok") is False and r_a5_p1.get("outputs_written") == 0
            and f_a5_p1.get("hour_indices") == [0]
            and f_a5_p1.get("hour_labels") == ["dry_h0"]
            and f_a5_p1.get("code") == "refused",
            reply=r_a5_p1,
        )
        srv.must({"op": "unload_stage21", "name": "a5_p1"})

        # A5 Phase 2: streams=2 with BOTH tile 0 (hour 0) and tile 1 (hour 1) failing concurrently MUST
        # deterministically select tile 0 / hour 0 across repeated runs!
        srv.must({
            "op": "load_stage21", "name": "a5_p2", "capsule": bs_ds_cap,
            "heterogeneous_wlev": True, "streams": 2, "max_tile": 1, "executor": "levels", "prep_threads": 2,
        })
        a5_p2_tiles = []
        a5_p2_hrs = []
        for rep_i in range(3):
            h0_f = mk_bs_hour(0, os.path.join(neg_dir, f"a5p2_{rep_i}_h0.mat"), label="fail_t0")
            h0_f["wind"] = {"format": "mcgrd", "path": ovf_p, "bytes": ovf_b, "crc32": ovf_crc}
            h1_f = mk_bs_hour(1, os.path.join(neg_dir, f"a5p2_{rep_i}_h1.mat"), label="fail_t1")
            h1_f["wind"] = {"format": "mcgrd", "path": ovf_p, "bytes": ovf_b, "crc32": ovf_crc}
            rr = srv.call({"op": "run_stage21", "name": "a5_p2", "hours": [h0_f, h1_f], "group_by_wlev": False})
            ff = rr.get("failure") or {}
            a5_p2_tiles.append(ff.get("tile_id"))
            a5_p2_hrs.append(ff.get("hour_indices"))
        check(
            "neg.a5_phase2_deterministic_lowest_tile",
            a5_p2_tiles == [0, 0, 0] and a5_p2_hrs == [[0], [0], [0]],
            tiles=a5_p2_tiles, hours=a5_p2_hrs,
        )
        srv.must({"op": "unload_stage21", "name": "a5_p2"})
    finally:
        rc_srv = srv.close()
        check("p2_p3.serve_rel_clean_exit", ev.rc_ok(rc_srv), rc=rc_srv)

    # A6: Phase-3b renameat failure inside a directory literally named 'after committing 77 of' MUST report
    # exact numeric outputs_written=1 (NOT 77 parsed from path text!)
    a6_c = os.path.join(work, "fail_renameat2.c")
    a6_so = os.path.join(work, "fail_renameat2.so")
    with open(a6_c, "w", encoding="utf-8") as f:
        f.write(
            "#define _GNU_SOURCE\n"
            "#include <dlfcn.h>\n"
            "#include <errno.h>\n"
            "#include <stdatomic.h>\n"
            "static atomic_int g_cnt = 0;\n"
            "int renameat(int odf, const char* op, int ndf, const char* np) {\n"
            "  int (*real_fn)(int, const char*, int, const char*) = dlsym(RTLD_NEXT, \"renameat\");\n"
            "  if (atomic_fetch_add(&g_cnt, 1) == 1) { errno = EIO; return -1; }\n"
            "  return real_fn(odf, op, ndf, np);\n"
            "}\n"
        )
    cc_bin = shutil.which("gcc") or shutil.which("cc") or "gcc"
    p_a6c = subprocess.run([cc_bin, "-shared", "-fPIC", "-O2", a6_c, "-o", a6_so, "-ldl"],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    if p_a6c.returncode != 0:
        die(f"A6 shim compile failed: {p_a6c.stdout.decode('utf-8','replace')[-300:]}")
    a6_dir = os.path.join(odir, "after committing 77 of")
    os.makedirs(a6_dir, exist_ok=True)
    s_a6 = ServeClient(serve_rel, [kit, work], backend="cuda", env_extra={"LD_PRELOAD": a6_so})
    try:
        s_a6.must({
            "op": "load_stage21", "name": "a6", "capsule": bs_ds_cap,
            "heterogeneous_wlev": True, "max_tile": 2, "executor": "graph",
        })
        p_a6_0 = os.path.join(a6_dir, "h0.mat")
        p_a6_1 = os.path.join(a6_dir, "h1.mat")
        r_a6 = s_a6.call({
            "op": "run_stage21", "name": "a6",
            "hours": [mk_bs_hour(0, p_a6_0), mk_bs_hour(1, p_a6_1)],
            "group_by_wlev": False,
        })
        f_a6 = r_a6.get("failure") or {}
        err_a6 = str(r_a6.get("error", ""))
        check(
            "neg.a6_phase3_renameat_numeric_commit_count",
            r_a6.get("ok") is False
            and is_strict_int(r_a6.get("outputs_written")) and r_a6["outputs_written"] == 1
            and f_a6.get("code") == "io"
            and "after committing 77 of" in err_a6
            and "after committing 1 of 2" in err_a6
            and os.path.isfile(p_a6_0) and not os.path.exists(p_a6_1),
            outputs_written=r_a6.get("outputs_written"), error=err_a6[:180],
            h0_exists=os.path.isfile(p_a6_0), h1_exists=os.path.exists(p_a6_1),
        )
        s_a6.must({"op": "unload_stage21", "name": "a6"})
    finally:
        s_a6.close()
        for p_rm in (a6_c, a6_so):
            if os.path.exists(p_rm):
                os.remove(p_rm)

    # (6) CPU backend heterogeneous G=B (ndepth=4) parity on BOTH bs_ds (with_dissurf) AND dyn (wet_mask)
    s_cpu = ServeClient(serve_rel, [kit, work], backend="cpu")
    try:
        ld_c_ds = s_cpu.must({
            "op": "load_stage21", "name": "cpu_ds4", "capsule": bs_ds_cap,
            "heterogeneous_wlev": True, "max_tile": 4,
        })
        r_c_ds = s_cpu.must({
            "op": "run_stage21", "name": "cpu_ds4",
            "hours": [mk_bs_hour(h, os.path.join(odir, f"cpu_ds4_h{h:02d}.mat")) for h in range(4)],
            "group_by_wlev": True,
        })
        check("p2.cpu_backend_hetero_ds4.load_and_tile",
              ld_c_ds.get("heterogeneous_wlev") is True and ld_c_ds.get("ndepth") == 4 and r_c_ds.get("tiles_executed") == 1,
              load=ld_c_ds, tiles=r_c_ds.get("tiles_executed"))
        score_mats(
            "p2.cpu_backend_hetero_ds4.vs_serial_0bit",
            [(os.path.join(odir, f"cpu_ds4_h{h:02d}.mat"), os.path.join(kit, "ref", f"bs_ds_h{h:02d}.mat")) for h in range(4)],
            QTY_8,
        )
        s_cpu.must({"op": "unload_stage21", "name": "cpu_ds4"})

        ld_c_dyn = s_cpu.must({
            "op": "load_stage21", "name": "cpu_dyn4", "capsule": bs_no_cap,
            "bottom": dyn_bot, "bottom_inpgrid": dyn_inp,
            "heterogeneous_wlev": True, "max_tile": 4,
        })
        c_dyn_sub = [(0, "c10"), (1, "c25"), (4, None), (5, "c25s")]
        r_c_dyn = s_cpu.must({
            "op": "run_stage21", "name": "cpu_dyn4",
            "hours": [mk_dyn_hour(h, k, os.path.join(odir, f"cpu_dyn4_h{h:02d}.mat")) for h, k in c_dyn_sub],
            "group_by_wlev": True,
        })
        check("p2.cpu_backend_hetero_dyn4.tile",
              ld_c_dyn.get("ndepth") == 4 and r_c_dyn.get("tiles_executed") == 1,
              tiles=r_c_dyn.get("tiles_executed"))
        score_mats(
            "p2.cpu_backend_hetero_dyn4.vs_serial_0bit",
            [(os.path.join(odir, f"cpu_dyn4_h{h:02d}.mat"),
              os.path.join(kit, "ref", f"bs_no_h{h:02d}.mat" if k is None else f"dyn_h{h:02d}.mat"))
             for h, k in c_dyn_sub],
            QTY_7,
        )
        s_cpu.must({"op": "unload_stage21", "name": "cpu_dyn4"})
    finally:
        rc_cpu_s = s_cpu.close()
        check("p2.cpu_backend_clean_exit", ev.rc_ok(rc_cpu_s), rc=rc_cpu_s)

    # (7) SWG_SERVE_FAST_REBIND=0 refuses heterogeneous_wlev=true cleanly
    s_nofr = ServeClient(serve_rel, [kit, work], backend="cuda", env_extra={"SWG_SERVE_FAST_REBIND": "0"})
    try:
        r_nofr = s_nofr.call({
            "op": "load_stage21", "name": "nofr", "capsule": bs_ds_cap,
            "heterogeneous_wlev": True, "max_tile": 4,
        })
        check("neg.fast_rebind_off_refuses_hetero",
              r_nofr.get("ok") is False and "fast-rebind" in str(r_nofr.get("error", "")),
              reply=r_nofr)
    finally:
        s_nofr.close()

    # (8) ndepth > 1 real VRAM OOM rollback (single-stream max_tile=64 AND partial multi-stream streams=2 max_tile=24)
    s_oom = ServeClient(serve_rel, [kit, work], backend="cuda")
    try:
        st_f0 = s_oom.must({"op": "stats"})
        r_oom1 = s_oom.call({
            "op": "load_stage21", "name": "oom_s1", "capsule": bs_ds_cap,
            "heterogeneous_wlev": True, "streams": 1, "max_tile": 64, "max_pin_bytes": 16 << 30,
        })
        st_f1 = s_oom.must({"op": "stats"})
        r_oom2 = s_oom.call({
            "op": "load_stage21", "name": "oom_s2", "capsule": bs_ds_cap,
            "heterogeneous_wlev": True, "streams": 2, "max_tile": 24, "max_pin_bytes": 16 << 30,
        })
        st_f2 = s_oom.must({"op": "stats"})
        s_oom.must({
            "op": "load_stage21", "name": "oom_ok", "capsule": bs_ds_cap,
            "heterogeneous_wlev": True, "max_tile": 4, "executor": "graph",
        })
        r_oom_ok = s_oom.must({
            "op": "run_stage21", "name": "oom_ok",
            "hours": [mk_bs_hour(h, os.path.join(odir, f"oom_ok_h{h:02d}.mat")) for h in range(4)],
            "group_by_wlev": True,
        })
        s_oom.must({"op": "unload_stage21", "name": "oom_ok"})
        st_f3 = s_oom.must({"op": "stats"})
        check(
            "neg.ndepth_oom_rollback_and_recovery",
            r_oom1.get("ok") is False and r_oom2.get("ok") is False
            and st_f1.get("device_allocs") == st_f0.get("device_allocs")
            and st_f1.get("device_bytes") == st_f0.get("device_bytes")
            and st_f2.get("device_allocs") == st_f0.get("device_allocs")
            and st_f2.get("device_bytes") == st_f0.get("device_bytes")
            and st_f3.get("device_allocs") == st_f0.get("device_allocs")
            and st_f3.get("device_bytes") == st_f0.get("device_bytes")
            and r_oom_ok.get("ok") is True,
            err1=str(r_oom1.get("error", ""))[:120],
            err2=str(r_oom2.get("error", ""))[:120],
        )
        score_mats(
            "neg.ndepth_oom_recovery_0bit",
            [(os.path.join(odir, f"oom_ok_h{h:02d}.mat"), os.path.join(kit, "ref", f"bs_ds_h{h:02d}.mat")) for h in range(4)],
            QTY_8,
        )
    finally:
        s_oom.close()

    # (9) Live Stage-21 mutants under heterogeneous_wlev=true, max_tile=4 (all 3 caught!)
    for mkey, mbin in (
        ("stale_wlev", os.path.join(build, "swg-serve_s21_mut_wlev")),
        ("stale_wind", os.path.join(build, "swg-serve_s21_mut_wind")),
        ("stale_bnd", os.path.join(build, "swg-serve_s21_mut_bnd")),
    ):
        sm = ServeClient(mbin, [kit, work], backend="cuda")
        try:
            sm.must({
                "op": "load_stage21", "name": "m", "capsule": bs_ds_cap,
                "heterogeneous_wlev": True, "max_tile": 4, "executor": "graph",
            })
            mr = sm.must({
                "op": "run_stage21", "name": "m",
                "hours": [mk_bs_hour(h, os.path.join(odir, f"hmut_{mkey}_h{h:02d}.mat")) for h in range(4)],
                "group_by_wlev": True,
            })
            sm.must({"op": "unload_stage21", "name": "m"})
            diffs = sum(1 for hr in mr["hours"] if hr["mat_crc32"] != b1_ds_hrs_meta[hr["label"]][2])
            check(f"mut.hetero_b4.{mkey}_caught", diffs > 0, differing_hours=diffs)
        finally:
            sm.close()

    # =========================================================================
    # MEASURED dev-host (sm_61 ONLY) WALL-CLOCK BENCHMARK JSON (bench_v4_sm61.json)
    # =========================================================================
    bdir = os.path.join(work, "bench_out")
    if os.path.isdir(bdir):
        shutil.rmtree(bdir)
    os.makedirs(bdir, exist_ok=True)
    cart = dyn["cart"]
    mkeys = sorted(dyn["masks"].keys())
    dcart_cap = os.path.join(kit, "caps", "dcart_base.0001.swgc")

    def mk_bench_ds_hours(n, tag):
        out = []
        for i in range(n):
            hm = hours16[i % 16]
            out.append({
                "label": f"{tag}{i:02d}", "wlev": round(-0.90 + 0.0813 * i, 4),
                "wind": {"format": "mcgrd", "path": hm["mcgrd"]["path"], "bytes": hm["mcgrd"]["bytes"],
                         "crc32": hm["mcgrd"]["crc32"]},
                "bnd": {"spc_paths": [x["path"] for x in hm["spcs"]], "crc32s": [x["crc32"] for x in hm["spcs"]]},
                "output": os.path.join(bdir, f"ds_{tag}{i:02d}.mat"),
            })
        return out

    def mk_bench_dcart_hours(n, tag):
        out = []
        for i in range(n):
            ch = cart["hours"][i % len(cart["hours"])]
            m = dyn["masks"][mkeys[i % len(mkeys)]]
            out.append({
                "label": f"{tag}{i:02d}", "wlev": round(-0.60 + 0.0437 * i, 4),
                "wind": {"u10": cart["u10"] + 0.25 * (i % 7), "wdic": cart["wdic"] + 0.05 * (i % 5)},
                "bnd": {"spc_paths": [x["path"] for x in ch["spcs"]], "crc32s": [x["crc32"] for x in ch["spcs"]]},
                "wet_mask": {"path": m["path"], "bytes": m["bytes"], "crc32": m["crc32"]},
                "output": os.path.join(bdir, f"dc_{tag}{i:02d}.mat"),
            })
        return out

    bench = {
        "benchmark_scope": "sm_61_dev_host_only",
        "scope_note": "Measured [M] on dev-host GTX 1080 Ti (sm_61, 28 SMs, 11 GiB VRAM). RTX 5090 (sm_120, 170 SMs, 32 GiB) scaling is [U] until measured on target hardware.",
        "host": os.uname().nodename,
        "affinity": sorted(os.sched_getaffinity(0)),
        "serve_exe": serve_rel,
        "serve_sha256": ev.sha256_file(serve_rel),
        "cuobjdump_smem_occupancy": occ_info,
        "p1_lockstep_tenerife_bs_ds_smem_s": round(bs_cu_wall, 4),
        "suites": {},
    }
    ds_configs = [
        ("v3_generic_b1_s1", {"heterogeneous_wlev": False, "force_generic_adddis": True, "streams": 1, "max_tile": 1, "prep_threads": 1}),
        ("v3_generic_b1_s4", {"heterogeneous_wlev": False, "force_generic_adddis": True, "streams": 4, "max_tile": 1, "prep_threads": 1}),
        ("v4_smem_b1_s1", {"heterogeneous_wlev": False, "force_generic_adddis": False, "streams": 1, "max_tile": 1, "prep_threads": 1}),
        ("v4_smem_b1_s4", {"heterogeneous_wlev": False, "force_generic_adddis": False, "streams": 4, "max_tile": 1, "prep_threads": 1}),
        ("v4_gb_graph_b8", {"heterogeneous_wlev": True, "streams": 1, "max_tile": 8, "executor": "graph", "prep_threads": 0}),
        ("v4_gb_levels_b8", {"heterogeneous_wlev": True, "streams": 1, "max_tile": 8, "executor": "levels", "prep_threads": 0}),
        ("v4_gb_graph_auto", {"heterogeneous_wlev": True, "streams": 1, "max_tile": "auto", "executor": "graph", "prep_threads": 0}),
    ]
    dc_configs = [
        ("v3_b1_s1", {"heterogeneous_wlev": False, "streams": 1, "max_tile": 1, "prep_threads": 1}),
        ("v3_b1_s4", {"heterogeneous_wlev": False, "streams": 4, "max_tile": 1, "prep_threads": 1}),
        ("v4_gb_graph_b8", {"heterogeneous_wlev": True, "streams": 1, "max_tile": 8, "executor": "graph", "prep_threads": 0}),
        ("v4_gb_levels_b8", {"heterogeneous_wlev": True, "streams": 1, "max_tile": 8, "executor": "levels", "prep_threads": 0}),
        ("v4_gb_graph_auto", {"heterogeneous_wlev": True, "streams": 1, "max_tile": "auto", "executor": "graph", "prep_threads": 0}),
    ]
    phases = ("validate_read_us", "tables_us", "rebind_us", "forcing_us", "stage_us", "solve_us", "roi_mat_us", "write_us")

    sb = ServeClient(serve_rel, [kit, work], backend="cuda")
    try:
        for sname, cap, nhrs, mk_fn, cfgs in (
            ("bs_ds_16h_with_dissurf", bs_ds_cap, 16, mk_bench_ds_hours, ds_configs),
            ("dcart_32h_masked", dcart_cap, 32, mk_bench_dcart_hours, dc_configs),
        ):
            suite_res = {"hours": nhrs, "configs": {}}
            ref_crcs = None
            for cname, cfg in cfgs:
                bname = f"bench_{sname}_{cname}"
                lreq = {"op": "load_stage21", "name": bname, "capsule": cap}
                lreq.update(cfg)
                ld = sb.must(lreq)
                if cfg.get("force_generic_adddis"):
                    if ld.get("mode") != "adddis" or ld.get("smem_tile") is not False or ld.get("dsxs_fast") is not False:
                        die(f"{cname}: expected generic adddis baseline, got {ld}")
                elif sname == "bs_ds_16h_with_dissurf":
                    if ld.get("mode") != "fast" or ld.get("smem_tile") is not True or ld.get("dsxs_fast") is not True:
                        die(f"{cname}: expected SMEM dsxs_fast path, got {ld}")
                sb.must({"op": "run_stage21", "name": bname, "hours": mk_fn(2, f"w_{cname}_"), "group_by_wlev": True})
                st0 = sb.must({"op": "stats"})
                hrs = mk_fn(nhrs, f"t_{cname}_")
                t0 = time.monotonic()
                r = sb.must({"op": "run_stage21", "name": bname, "hours": hrs, "group_by_wlev": True})
                wall = time.monotonic() - t0
                st1 = sb.must({"op": "stats"})
                sb.must({"op": "unload_stage21", "name": bname})
                crcs = [hr["mat_crc32"] for hr in r["hours"]]
                if ref_crcs is None:
                    ref_crcs = crcs
                    crc_diffs = 0
                else:
                    crc_diffs = sum(1 for a, b in zip(crcs, ref_crcs) if a != b)
                check(
                    f"bench.{sname}.{cname}.crc_eq_v3_b1_and_0alloc",
                    crc_diffs == 0 and st0.get("device_allocs") == st1.get("device_allocs")
                    and r.get("graph_rebuilds") == 0,
                    crc_diffs=crc_diffs, wall_s=round(wall, 4), ms_per_h=round(wall * 1000.0 / nhrs, 2),
                    mode=ld.get("mode"), smem_tile=ld.get("smem_tile"), dsxs_fast=ld.get("dsxs_fast"),
                    eff_tile=ld.get("effective_tile"), limited_by=ld.get("tile_limited_by"),
                    tiles=r.get("tiles_executed"),
                )
                entry = {
                    "load_us": ld.get("load_us"),
                    "effective_tile": ld.get("effective_tile"),
                    "ndepth": ld.get("ndepth"),
                    "tile_limited_by": ld.get("tile_limited_by"),
                    "slot_pin_bytes": ld.get("slot_pin_bytes"),
                    "pinned_total": ld.get("pinned_total"),
                    "max_pin_bytes": ld.get("max_pin_bytes"),
                    "prep_threads": ld.get("prep_threads"),
                    "mode": ld.get("mode"),
                    "dsxs_fast": ld.get("dsxs_fast"),
                    "smem_tile": ld.get("smem_tile"),
                    "no_dia": ld.get("no_dia"),
                    "stored_qtl2_active": ld.get("stored_qtl2_active"),
                    "tiles_executed": r.get("tiles_executed"),
                    "graph_updates": r.get("graph_updates"),
                    "graph_rebuilds": r.get("graph_rebuilds"),
                    "fast_rebinds_total": r.get("fast_rebinds_total"),
                    "client_wall_s": round(wall, 5),
                    "ms_per_hour": round(wall * 1000.0 / nhrs, 3),
                    "timing_us": r.get("timing_us"),
                    "crc_diffs_vs_v3_b1": crc_diffs,
                    "device_allocs_delta": (st1.get("device_allocs") or 0) - (st0.get("device_allocs") or 0),
                }
                for ph in phases:
                    entry[ph] = r.get(ph)
                suite_res["configs"][cname] = entry
                for hr_req in hrs:
                    if os.path.exists(hr_req["output"]):
                        os.remove(hr_req["output"])
            v4_g8 = suite_res["configs"]["v4_gb_graph_b8"]["client_wall_s"]
            v4_ga = suite_res["configs"]["v4_gb_graph_auto"]["client_wall_s"]
            if sname == "bs_ds_16h_with_dissurf":
                g_s1 = suite_res["configs"]["v3_generic_b1_s1"]["client_wall_s"]
                g_s4 = suite_res["configs"]["v3_generic_b1_s4"]["client_wall_s"]
                s_s1 = suite_res["configs"]["v4_smem_b1_s1"]["client_wall_s"]
                s_s4 = suite_res["configs"]["v4_smem_b1_s4"]["client_wall_s"]
                suite_res["speedup_v4_auto_vs_v3_generic_s1"] = round(g_s1 / v4_ga, 3) if v4_ga > 0 else 0.0
                suite_res["speedup_v4_auto_vs_v3_generic_s4"] = round(g_s4 / v4_ga, 3) if v4_ga > 0 else 0.0
                suite_res["speedup_v4_auto_vs_v4_smem_s1"] = round(s_s1 / v4_ga, 3) if v4_ga > 0 else 0.0
                suite_res["speedup_v4_auto_vs_v4_smem_s4"] = round(s_s4 / v4_ga, 3) if v4_ga > 0 else 0.0
                print(
                    f"[BENCH sm_61] {sname}: v3_generic_s1={g_s1*1000/nhrs:.1f}ms/h  v3_generic_s4={g_s4*1000/nhrs:.1f}ms/h  "
                    f"v4_smem_s4={s_s4*1000/nhrs:.1f}ms/h  v4_graph_b8={v4_g8*1000/nhrs:.1f}ms/h  "
                    f"v4_graph_auto={v4_ga*1000/nhrs:.1f}ms/h ({suite_res['speedup_v4_auto_vs_v3_generic_s4']:.2f}x vs generic s4, "
                    f"tile={suite_res['configs']['v4_gb_graph_auto']['effective_tile']}, "
                    f"limited_by={suite_res['configs']['v4_gb_graph_auto']['tile_limited_by']})",
                    flush=True,
                )
            else:
                base_s1 = suite_res["configs"]["v3_b1_s1"]["client_wall_s"]
                base_s4 = suite_res["configs"]["v3_b1_s4"]["client_wall_s"]
                suite_res["speedup_v4_b8_vs_v3_b1_s1"] = round(base_s1 / v4_g8, 3) if v4_g8 > 0 else 0.0
                suite_res["speedup_v4_b8_vs_v3_b1_s4"] = round(base_s4 / v4_g8, 3) if v4_g8 > 0 else 0.0
                suite_res["speedup_v4_auto_vs_v3_b1_s1"] = round(base_s1 / v4_ga, 3) if v4_ga > 0 else 0.0
                suite_res["speedup_v4_auto_vs_v3_b1_s4"] = round(base_s4 / v4_ga, 3) if v4_ga > 0 else 0.0
                print(
                    f"[BENCH sm_61] {sname}: v3_s1={base_s1*1000/nhrs:.1f}ms/h  v3_s4={base_s4*1000/nhrs:.1f}ms/h  "
                    f"v4_graph_b8={v4_g8*1000/nhrs:.1f}ms/h ({suite_res['speedup_v4_b8_vs_v3_b1_s1']:.2f}x vs s1)  "
                    f"v4_graph_auto={v4_ga*1000/nhrs:.1f}ms/h (tile={suite_res['configs']['v4_gb_graph_auto']['effective_tile']}, "
                    f"limited_by={suite_res['configs']['v4_gb_graph_auto']['tile_limited_by']})",
                    flush=True,
                )
            bench["suites"][sname] = suite_res
    finally:
        sb.close()
        shutil.rmtree(bdir, ignore_errors=True)

    passed = sum(1 for c in checks if c["pass"])
    failed = len(checks) - passed
    verdict = "PASS" if failed == 0 and len(checks) > 0 else "FAIL"
    gate = {
        "lane": "stage21-vram-v4",
        "verdict": verdict,
        "passed": passed,
        "failed": failed,
        "total": len(checks),
        "oracle_sha256": man["serial_exe_sha256"],
        "bench_json": os.path.abspath(bench_out_path),
        "checks": checks,
    }
    ev.atomic_dump_json(bench, bench_out_path)
    ev.atomic_dump_json(gate, out_path)
    print(f"[v4 gate] {verdict} ({passed}/{len(checks)}) -> {out_path}", flush=True)
    return 0 if verdict == "PASS" else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("stage", "drive", "all"), default="all")
    ap.add_argument("--kit", required=True, help="existing s21_kit staged by gate_stage21_batch.py stage")
    ap.add_argument("--work", required=True, help="scratch work dir for v4 extra fixtures/outputs")
    ap.add_argument("--build", default="build/cuda")
    ap.add_argument("--serial-exe", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--bench-out", default="")
    a = ap.parse_args()
    serial_exe = a.serial_exe or os.environ.get("SWG_SERIAL_EXE") or os.path.join(ROOT, "oracle", "build", "serial", "swan.exe")
    if a.mode in ("stage", "all"):
        rc = stage_extra(a.kit, a.work, a.build, serial_exe)
        if rc != 0:
            return rc
    if a.mode in ("drive", "all"):
        out_p = a.out or os.path.join(a.work, "v4_gate.json")
        bench_p = a.bench_out or os.path.join(a.work, "bench_v4_sm61.json")
        return drive_v4(a.kit, a.work, a.build, out_p, bench_p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
