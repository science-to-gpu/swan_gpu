// lane stage21-fast-rebind (D-S21-SPEED): bit-exactness of the Stage-21 base-topology fast rebind
// (m1pos_fast_rebind) against the full build_m1pos_tables, of the hoisted depth row (depth_row_exact) and of the
// DIRDIS shortcut against verbatim copies of the pre-lane code, plus an optional 1-core micro benchmark.
//
//   test_stage21_fast_rebind                       synthetic checks (CTest; no capsule needed)
//   test_stage21_fast_rebind --kit DIR [--bench N] + capsule checks on the staged gate kit
//                                                    (tests/nest/gate_stage21_batch.py stage):
//     (a) dcart (Cartesian, axis-aligned) unmasked + masked hours     (b) bs_no (spherical, variable wind) hours
//     (c) dcart with skewed XCGRID/YCGRID (non-axis-aligned: every sector runs the exact SWPSEL fallback)
//     (d) rewetting: cells dry at the base WLEV and wet at the hour   (e) coastal masks (orphan tasks, kTNoUpwind)
//     (f) KSCIP1 arm counters and all table counters equal           (h) non-finite DEP2 -> fast path refuses
//     masked hours: every surviving task equals the hour's full build, the base DAG contains every edge of the
//     hour's DAG between surviving tasks with a strictly increasing level, orphan tasks are no-ops.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "math/frozen_tables.h"
#include "nest/stage21_batch.h"
#include "point/m1pos_case.h"
#include "point/tcase.h"

namespace {

int g_fail = 0;
int g_checks = 0;
void check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    ++g_fail;
  }
}
uint32_t fb(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  return u;
}
template <class T>
bool same_vec(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}
double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- verbatim pre-lane reference code (main @ 4d9dd59) ---------------------------------------------------------------
inline float ref_fmin_f(float a, float x) { return x < a ? x : a; }
// tcase.cpp build_tables depth loop (one point), kscip1 unchanged (swg::kscip1)
void ref_depth_point(const float* spcsig, int32_t msc, float grav, float depmin, float d, float* kw, float* cg, float* s2, float* cl,
                     float* ca, int64_t* arms) {
  volatile float kd_clamp_v = 30.f;
  const float kd_clamp = kd_clamp_v;
  const float sinh_clamp = std::sinh(kd_clamp);
  for (int32_t is = 0; is < msc; ++is) s2[is] = 0.f;
  if (d <= depmin) {
    for (int32_t is = 0; is < msc; ++is) {
      kw[is] = -1.f;
      cg[is] = 0.f;
      cl[is] = spcsig[is] / (-1.f);
      ca[is] = cg[is] / cl[is];
    }
  } else {
    swg::kscip1(msc, spcsig, d, grav, kw, cg, arms);
    for (int32_t is = 0; is < msc; ++is) {
      const float kd30 = ref_fmin_f(30.f, kw[is] * d);
      const float s = (kd30 == kd_clamp) ? sinh_clamp : std::sinh(kd30);
      s2[is] = s * s;
      const float cloc_is = spcsig[is] / kw[is];
      cl[is] = cloc_is;
      ca[is] = cg[is] / cloc_is;
    }
  }
}

// ---- synthetic checks (no capsule) -----------------------------------------------------------------------------------
void test_depth_row_synthetic(float depmin) {
  const int32_t msc = 32;
  std::vector<float> sig(msc);
  const float pi = 3.14159265f;
  for (int32_t is = 0; is < msc; ++is) sig[static_cast<size_t>(is)] = 2.f * pi * 0.0521f * std::pow(1.1f, static_cast<float>(is));
  swg::TInput in;
  in.msc = msc;
  in.grav = 9.81f;
  in.depmin = depmin;
  in.spcsig = sig.data();
  swg::TDepthConst dc;
  swg::depth_const_init(in, &dc);
  std::vector<float> depths = {-999.f, 0.f, 0.05f, std::nextafter(0.05f, 1.f), 0.1f, 1.f, 2.5f, 10.f, 37.5f, 100.f, 1000.f, 5000.f,
                               1e-30f, 1e30f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()};
  // depths that put SND exactly on 2.5 / 1e-6 for some IS (exact-threshold arm) and KD near the 30 clamp
  for (int32_t is = 0; is < msc; ++is) {
    const float s = sig[static_cast<size_t>(is)];
    const float d25 = (2.5f / s) * (2.5f / s) * in.grav;
    depths.push_back(d25);
    depths.push_back(std::nextafter(d25, 0.f));
    depths.push_back(std::nextafter(d25, 1e9f));
    depths.push_back(30.f * in.grav / (s * s));
    // scan +-400 ulps around the SND == 2.5 / 1e-6 depths for exact hits of the threshold arm (arms[3])
    for (float target : {2.5f, 1.e-6f}) {
      float d = (target / s) * (target / s) * in.grav;
      for (int i = 0; i < 400; ++i) d = std::nextafter(d, 0.f);
      for (int i = 0; i < 800; ++i, d = std::nextafter(d, 1e30f))
        if (d > in.depmin && s * std::sqrt(d / in.grav) == target) depths.push_back(d);
    }
  }
  std::mt19937 rng(12345u);
  std::uniform_real_distribution<float> u(-3.f, 4.f);
  for (int i = 0; i < 4000; ++i) depths.push_back(std::pow(10.f, u(rng)));
  std::vector<float> a(5 * msc), b(5 * msc), sk(msc);
  int64_t arms_a[4] = {0, 0, 0, 0}, arms_b[4] = {0, 0, 0, 0};
  int64_t bad = 0;
  for (float d : depths) {
    ref_depth_point(sig.data(), msc, in.grav, in.depmin, d, &a[0], &a[msc], &a[2 * msc], &a[3 * msc], &a[4 * msc], arms_a);
    swg::depth_row_exact(dc, d, &b[0], &b[msc], &b[2 * msc], &b[3 * msc], &b[4 * msc], sk.data(), arms_b);
    if (!same_vec(a, b)) ++bad;
    if (d > in.depmin)  // the SINH(MIN(30,KD)) row the SBOT factor reuses
      for (int32_t is = 0; is < msc; ++is) {
        const float kd = b[static_cast<size_t>(is)] * d;
        if (kd < 10.f && fb(sk[static_cast<size_t>(is)]) != fb(std::sinh(kd))) ++bad;
      }
  }
  check(bad == 0, "depth_row_exact == verbatim build_tables depth loop (+ SINH(KD) reuse) on " + std::to_string(depths.size()) +
                      " depths, mismatches " + std::to_string(bad));
  check(std::memcmp(arms_a, arms_b, sizeof arms_a) == 0, "depth_row_exact KSCIP1 arm counters == verbatim");
  check(arms_a[0] > 0 && arms_a[1] > 0 && (depmin > 0.f || arms_a[2] > 0) && arms_a[3] > 0,
        "synthetic depths reach all four KSCIP1 arm counters (" + std::to_string(arms_a[0]) + "," + std::to_string(arms_a[1]) + "," +
            std::to_string(arms_a[2]) + "," + std::to_string(arms_a[3]) + ")");
}

void test_dirdis_synthetic() {
  // DIRDIS shortcut (m1pos_case.cpp build_m1pos_forcing): COSDIF <= 0 -> +0, else 0.434917*COSDIF**0.6
  const int32_t mdc = 36;
  const float pi = 3.14159265f;
  std::vector<float> ec(mdc), es(mdc);
  for (int32_t id = 0; id < mdc; ++id) {
    const float th = (static_cast<float>(id) + 0.5f) * (2.f * pi / static_cast<float>(mdc));
    ec[static_cast<size_t>(id)] = std::cos(th);
    es[static_cast<size_t>(id)] = std::sin(th);
  }
  check(fb(std::pow(0.0f, 0.6f)) == 0u && fb(std::pow(-0.0f, 0.6f)) == 0u, "pow(+-0, 0.6f) == +0 (libm)");
  std::vector<float> ref(mdc), got(mdc);
  int64_t bad = 0, zero_hits = 0;
  std::vector<float> th = {0.f, pi / 2.f, pi, 1.5f * pi, -0.f};
  std::mt19937 rng(777u);
  std::uniform_real_distribution<float> u(-4.f, 8.f);
  for (int i = 0; i < 20000; ++i) th.push_back(u(rng));
  for (int32_t id = 0; id < mdc; ++id) th.push_back(std::atan2(-ec[static_cast<size_t>(id)], es[static_cast<size_t>(id)]));  // COSDIF ~ 0
  for (float t : th) {
    swg::math::frozen::build_wndpar_dirdis_table(1, mdc, ec.data(), es.data(), &t, ref.data());
    const float ctw = std::cos(t), stw = std::sin(t);
    for (int32_t id = 0; id < mdc; ++id) {
      const float cosdif = ec[static_cast<size_t>(id)] * ctw + es[static_cast<size_t>(id)] * stw;
      if (cosdif == 0.f) ++zero_hits;
      got[static_cast<size_t>(id)] = (cosdif <= 0.0f) ? 0.0f : 0.434917f * std::pow(cosdif, 0.6f);
    }
    if (!same_vec(ref, got)) ++bad;
  }
  // NaN THETAW keeps the POW (NaN row in both)
  float tn = std::numeric_limits<float>::quiet_NaN();
  swg::math::frozen::build_wndpar_dirdis_table(1, mdc, ec.data(), es.data(), &tn, ref.data());
  check(std::isnan(ref[0]), "DIRDIS of NaN THETAW is NaN (shortcut must not apply)");
  check(bad == 0, "DIRDIS shortcut == build_wndpar_dirdis_table on " + std::to_string(th.size()) + " THETAW, mismatches " + std::to_string(bad));
  (void)zero_hits;
}

// ---- capsule-based checks -------------------------------------------------------------------------------------------
struct Base {
  std::string name;
  swg::Capsule cap;
  swg::M1PosInput in0;
  swg::nest::Stage21BaseMeta meta;
  std::vector<float> compda0;
  std::vector<float> botlev;
  std::vector<float> skew_x, skew_y;  // (c) skewed grid copies
  bool ok = false;
};

bool load_base(const std::string& path, Base* b) {
  std::string err;
  if (!b->cap.load(path, &err)) {
    std::fprintf(stderr, "capsule %s: %s\n", path.c_str(), err.c_str());
    return false;
  }
  if (!swg::load_m1pos_input(swg::CapsuleSource(b->cap), &b->in0, &err)) {
    std::fprintf(stderr, "load_m1pos_input %s: %s\n", path.c_str(), err.c_str());
    return false;
  }
  const std::string e = swg::nest::stage21_validate_base(b->cap, b->in0, &b->meta);
  if (!e.empty()) {
    std::fprintf(stderr, "stage21_validate_base %s: %s\n", path.c_str(), e.c_str());
    return false;
  }
  const swg::TInput& t = b->in0.t;
  b->compda0.assign(t.compda, t.compda + static_cast<size_t>(t.mcgrd) * static_cast<size_t>(t.mcmvar));
  const float* bl = t.compda + static_cast<size_t>(b->meta.jbotlv - 1) * static_cast<size_t>(t.mcgrd);
  b->botlev.assign(bl, bl + t.mcgrd);
  b->in0.t.compda = b->compda0.data();
  b->ok = true;
  return true;
}

struct Hour {
  std::vector<float> compda;
  std::vector<int32_t> kgrpnt_h;
  std::vector<uint8_t> slot_on;
  swg::M1PosInput in;
};

// Stage-21 hour exactly as serve.cpp run_stage21 prepares it (WLEV via stage21_apply_wlev; wet_mask: CGBOUN-bound
// KGRPNT_h + orphaned slots DEP = -999 via stage21_apply_inactive_dep). wind (optional): [2][MCGRD] JWX2/JWY2.
bool make_hour(const Base& b, float wlev, const std::vector<uint8_t>* mask, const std::vector<float>* wind, Hour* h, std::string* err) {
  const swg::TInput& t = b.in0.t;
  h->compda = b.compda0;
  std::string e = swg::nest::stage21_apply_wlev(b.botlev.data(), t.mcgrd, wlev, b.meta.jdp1, b.meta.jdp2, b.meta.jdp3, h->compda.data());
  if (!e.empty()) {
    *err = e;
    return false;
  }
  h->in = b.in0;
  h->in.t.compda = h->compda.data();
  h->kgrpnt_h.clear();
  h->slot_on.clear();
  if (mask) {
    swg::nest::Stage21WetMaskBind bind;
    e = swg::nest::stage21_bind_wet_mask(t.mxc, t.myc, t.mcgrd, t.oned != 0, t.kgrpnt, t.bgridp, b.meta.nbgrpt, mask->data(), &bind);
    if (!e.empty()) {
      *err = e;
      return false;
    }
    h->kgrpnt_h = bind.kgrpnt_h;
    h->slot_on = bind.slot_on;
    (void)swg::nest::stage21_apply_inactive_dep(h->kgrpnt_h.data(), t.mxc * t.myc, t.mcgrd, b.meta.jdp1, b.meta.jdp2, b.meta.jdp3,
                                                h->compda.data());
    h->in.t.kgrpnt = h->kgrpnt_h.data();
    h->in.t.grid.kgrpnt = h->kgrpnt_h.data();
  }
  if (wind) {
    const size_t np = static_cast<size_t>(t.mcgrd);
    swg::nest::stage21_write_wind_compda(wind->data(), wind->data() + np, t.mcgrd, b.meta.jwx2, b.meta.jwy2, b.meta.jwx3, b.meta.jwy3,
                                         h->compda.data());
  }
  return true;
}

bool same_task(const swg::TTask& a, const swg::TTask& b) {
  return std::memcmp(a.k, b.k, sizeof a.k) == 0 && a.flags == b.flags && a.idcmin == b.idcmin && a.idcmax == b.idcmax && a.rank == b.rank &&
         a.ix == b.ix && a.iy == b.iy && std::memcmp(a.rdx, b.rdx, sizeof a.rdx) == 0 && std::memcmp(a.rdy, b.rdy, sizeof a.rdy) == 0;
}
bool same_geom(const swg::TTaskGeom& a, const swg::TTaskGeom& b) {
  return std::memcmp(a.k, b.k, sizeof a.k) == 0 && a.rank == b.rank && a.ix == b.ix && a.iy == b.iy &&
         std::memcmp(a.rdx, b.rdx, sizeof a.rdx) == 0 && std::memcmp(a.rdy, b.rdy, sizeof a.rdy) == 0;
}
bool same_state(const swg::TTaskState& a, const swg::TTaskState& b) {
  return a.flags == b.flags && a.idcmin == b.idcmin && a.idcmax == b.idcmax && a.sector_mask_lo == b.sector_mask_lo &&
         a.sector_mask_hi == b.sector_mask_hi;
}
bool same_sched(const swg::SweepSchedule& a, const swg::SweepSchedule& b) {
  return a.ntasks == b.ntasks && a.level_ptr == b.level_ptr && a.rank_order == b.rank_order && a.max_width == b.max_width &&
         a.succ_ptr == b.succ_ptr && a.succ == b.succ && a.indeg == b.indeg && a.roots == b.roots && a.succ2 == b.succ2 &&
         a.dag_proven == b.dag_proven && a.dag_violation == b.dag_violation;
}
bool same_forcing(const swg::M1PosForcing& a, const swg::M1PosForcing& b) {
  return same_vec(a.wpt, b.wpt) && same_vec(a.dirdis, b.dirdis) && same_vec(a.fz_halfp, b.fz_halfp) && same_vec(a.fz_f2pow, b.fz_f2pow) &&
         same_vec(a.fz_fac2, b.fz_fac2) && a.frozen_p_ok == b.frozen_p_ok;
}
bool same_sbot(const std::vector<swg::SbotEntry>& a, const std::vector<swg::SbotEntry>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (fb(a[i].facb) != fb(b[i].facb) || a[i].on != b[i].on) return false;
  return true;
}

// Depth-dependent + depth-independent fields shared by the masked and unmasked comparisons.
std::string diff_common(const swg::M1PosTables& f, const swg::M1PosTables& r) {
  const swg::TTables& a = f.t;
  const swg::TTables& b = r.t;
  if (a.npoint != b.npoint || a.msc != b.msc || a.mdc != b.mdc) return "dims";
  if (!same_vec(a.kwave, b.kwave)) return "kwave";
  if (!same_vec(a.cgo, b.cgo)) return "cgo";
  if (!same_vec(a.sinh2, b.sinh2)) return "sinh2";
  if (!same_vec(a.cloc, b.cloc)) return "cloc";
  if (!same_vec(a.cgo_div_cloc, b.cgo_div_cloc)) return "cgo_div_cloc";
  if (!same_vec(a.sigpow, b.sigpow) || !same_vec(a.ecos, b.ecos) || !same_vec(a.esin, b.esin)) return "sigpow/ecos/esin";
  if (!same_vec(a.conv_mask, b.conv_mask)) return "conv_mask";
  for (int s = 0; s < 4; ++s)
    if (!(a.epoch_key[s] == b.epoch_key[s])) return "epoch_key " + std::to_string(s);
  if (std::memcmp(a.kscip_arms, b.kscip_arms, sizeof a.kscip_arms) != 0) return "kscip_arms";
  if (a.swpsel_errors != b.swpsel_errors || a.sectors != b.sectors || a.sector_single != b.sector_single || a.swpsel_zero != b.swpsel_zero)
    return "sector counters";
  if (a.max_sector_dirs != b.max_sector_dirs || std::memcmp(a.max_sector_dirs_sweep, b.max_sector_dirs_sweep, sizeof a.max_sector_dirs_sweep) != 0)
    return "max_sector_dirs";
  if (std::memcmp(&a.params, &b.params, sizeof a.params) != 0) return "TParams";
  if (!same_vec(f.sigpow6, r.sigpow6) || !same_vec(f.dep2, r.dep2)) return "sigpow6/dep2";
  if (!same_sbot(f.sbot, r.sbot) || f.sbot_on != r.sbot_on) return "sbot";
  if (!same_vec(f.frcoef, r.frcoef)) return "frcoef";
  if (!same_vec(f.coslat, r.coslat) || !same_vec(f.tanlat, r.tanlat) || f.dspher_points != r.dspher_points) return "coslat/tanlat";
  if (f.sph_checked != r.sph_checked) return "sph_checked " + std::to_string(f.sph_checked) + " vs " + std::to_string(r.sph_checked);
  if (!same_vec(f.af11, r.af11) || !same_vec(f.qtl1, r.qtl1) || !same_vec(f.pair_is1, r.pair_is1) || !same_vec(f.pair_is2, r.pair_is2) ||
      !same_vec(f.lta_qtl2, r.lta_qtl2) || !same_vec(f.cas, r.cas) || !same_vec(f.cgo_dep1, r.cgo_dep1))
    return "nonlinear tables";
  if (!same_forcing(f.forcing, r.forcing)) return "forcing";
  if (std::memcmp(&f.base, &r.base, sizeof f.base) != 0) return "M1PosParams";
  if (std::memcmp(&f.precor_saved, &r.precor_saved, sizeof f.precor_saved) != 0 || f.precor != r.precor) return "precor";
  if (f.has_dyndep_itfre != r.has_dyndep_itfre || f.has_sl != r.has_sl || f.mode != r.mode || f.nextra != r.nextra ||
      std::memcmp(f.extra_j, r.extra_j, sizeof f.extra_j) != 0 || f.extra_zero != r.extra_zero || f.ws_reals != r.ws_reals)
    return "mode/columns/ws";
  if (f.snl2_sector_tasks != r.snl2_sector_tasks) return "snl2_sector_tasks";
  if (f.sl_active_tasks != r.sl_active_tasks || f.sl_downgraded_tasks != r.sl_downgraded_tasks) return "sl counters";
  return "";
}

// Unmasked hour: the fast rebind equals the full build field for field.
std::string diff_full(const swg::M1PosTables& f, const swg::M1PosTables& r) {
  std::string d = diff_common(f, r);
  if (!d.empty()) return d;
  const swg::TTables& a = f.t;
  const swg::TTables& b = r.t;
  for (int s = 0; s < 4; ++s) {
    const std::string S = " sweep " + std::to_string(s + 1);
    if (a.tasks[s].size() != b.tasks[s].size()) return "ntasks" + S;
    for (size_t i = 0; i < a.tasks[s].size(); ++i)
      if (!same_task(a.tasks[s][i], b.tasks[s][i])) return "task " + std::to_string(i) + S;
    for (size_t i = 0; i < a.level_tasks[s].size(); ++i)
      if (!same_task(a.level_tasks[s][i], b.level_tasks[s][i])) return "level_task " + std::to_string(i) + S;
    if (a.level_geom[s].size() != b.level_geom[s].size() || a.level_state[s].size() != b.level_state[s].size()) return "level sizes" + S;
    for (size_t i = 0; i < a.level_geom[s].size(); ++i)
      if (!same_geom(a.level_geom[s][i], b.level_geom[s][i]) || !same_state(a.level_state[s][i], b.level_state[s][i]))
        return "level geom/state " + std::to_string(i) + S;
    if (a.sched[s].level_of != b.sched[s].level_of || a.sched[s].level_ptr != b.sched[s].level_ptr || a.sched[s].order != b.sched[s].order)
      return "sched" + S;
    if (!same_sched(a.exec_sched[s], b.exec_sched[s])) return "exec_sched" + S;
    if (a.visits[s] != b.visits[s]) return "visits" + S;
  }
  if (a.max_width != b.max_width || a.max_levels != b.max_levels || a.proof_edges != b.proof_edges || a.proof_violations != b.proof_violations ||
      a.n_raw != b.n_raw || a.n_war != b.n_war || a.n_waw != b.n_waw)
    return "schedule summary";
  return "";
}

// Masked hour: superset schedule. Surviving tasks equal the hour's full build; orphans are kTNoUpwind no-ops; the
// base DAG holds every edge of the hour's DAG (by task identity) and orders it by level.
std::string diff_masked(const swg::M1PosTables& f, const swg::M1PosTables& r, int64_t* orphans_out) {
  std::string d = diff_common(f, r);
  if (!d.empty()) return d;
  const swg::TTables& a = f.t;
  const swg::TTables& b = r.t;
  int64_t orphans = 0;
  for (int s = 0; s < 4; ++s) {
    const std::string S = " sweep " + std::to_string(s + 1);
    // serial-order match: fast serial index of every surviving task
    std::vector<int32_t> fidx;  // full serial i -> fast serial index
    size_t j = 0;
    for (size_t i = 0; i < a.tasks[s].size(); ++i) {
      const swg::TTask& ft = a.tasks[s][i];
      if (j < b.tasks[s].size() && ft.ix == b.tasks[s][j].ix && ft.iy == b.tasks[s][j].iy) {
        if (!same_task(ft, b.tasks[s][j])) {
          const swg::TTask& bt = b.tasks[s][j];
          char buf[512];
          std::snprintf(buf, sizeof buf, " fast(k=%d,%d,%d,%d,%d,%d,%d fl=%d idc=%d..%d rank=%d ix=%d iy=%d) full(k=%d,%d,%d,%d,%d,%d,%d fl=%d idc=%d..%d rank=%d)",
                        ft.k[0], ft.k[1], ft.k[2], ft.k[3], ft.k[4], ft.k[5], ft.k[6], ft.flags, ft.idcmin, ft.idcmax, ft.rank, ft.ix, ft.iy,
                        bt.k[0], bt.k[1], bt.k[2], bt.k[3], bt.k[4], bt.k[5], bt.k[6], bt.flags, bt.idcmin, bt.idcmax, bt.rank);
          return "surviving task " + std::to_string(j) + S + buf;
        }
        fidx.push_back(static_cast<int32_t>(i));
        ++j;
      } else {
        ++orphans;
        if (ft.flags != swg::kTNoUpwind) return "orphan task not a kTNoUpwind no-op" + S;
      }
    }
    if (j != b.tasks[s].size()) return "surviving tasks missing" + S;
    // level arrays: geom/state of every fast level position equals the task record it was built from
    std::vector<int32_t> fpos(a.tasks[s].size()), bpos(b.tasks[s].size());
    for (size_t p = 0; p < a.sched[s].order.size(); ++p) fpos[static_cast<size_t>(a.sched[s].order[p])] = static_cast<int32_t>(p);
    for (size_t p = 0; p < b.sched[s].order.size(); ++p) bpos[static_cast<size_t>(b.sched[s].order[p])] = static_cast<int32_t>(p);
    for (size_t i = 0; i < a.tasks[s].size(); ++i) {
      const size_t p = static_cast<size_t>(fpos[i]);
      if (!same_task(a.level_tasks[s][p], a.tasks[s][i]) || !same_geom(a.level_geom[s][p], swg::task_geom_of(a.tasks[s][i])))
        return "level record mismatch" + S;
    }
    for (size_t jj = 0; jj < b.tasks[s].size(); ++jj) {
      const size_t pf = static_cast<size_t>(fpos[static_cast<size_t>(fidx[jj])]);
      const size_t pb = static_cast<size_t>(bpos[jj]);
      if (!same_geom(a.level_geom[s][pf], b.level_geom[s][pb]) || !same_state(a.level_state[s][pf], b.level_state[s][pb]))
        return "surviving level geom/state" + S;
    }
    // DAG superset: every edge u -> v of the hour's DAG is an edge of the base DAG with level(u) < level(v)
    const swg::SweepSchedule& eb = b.exec_sched[s];
    const swg::SweepSchedule& ea = a.exec_sched[s];
    std::vector<int32_t> lev_a(a.tasks[s].size(), 0);
    for (size_t l = 0; l + 1 < ea.level_ptr.size(); ++l)
      for (int32_t p = ea.level_ptr[l]; p < ea.level_ptr[l + 1]; ++p) lev_a[static_cast<size_t>(p)] = static_cast<int32_t>(l);
    int64_t edges = 0;
    for (size_t pu = 0; pu < b.tasks[s].size(); ++pu) {
      const int32_t su = b.sched[s].order[pu];  // full serial index
      const int32_t fu = fpos[static_cast<size_t>(fidx[static_cast<size_t>(su)])];
      for (int32_t e = eb.succ_ptr[pu]; e < eb.succ_ptr[pu + 1]; ++e) {
        const int32_t sv = b.sched[s].order[static_cast<size_t>(eb.succ[static_cast<size_t>(e)])];
        const int32_t fv = fpos[static_cast<size_t>(fidx[static_cast<size_t>(sv)])];
        bool found = false;
        for (int32_t q = ea.succ_ptr[static_cast<size_t>(fu)]; q < ea.succ_ptr[static_cast<size_t>(fu) + 1] && !found; ++q)
          found = ea.succ[static_cast<size_t>(q)] == fv;
        if (!found || !(lev_a[static_cast<size_t>(fu)] < lev_a[static_cast<size_t>(fv)])) return "hour DAG edge not in base DAG" + S;
        ++edges;
      }
    }
    if (edges == 0 && b.tasks[s].size() > 1) return "no DAG edges compared" + S;
  }
  *orphans_out = orphans;
  return "";
}

std::vector<uint8_t> read_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// (g) TANH saturation of the frozen Westhuysen P table (m1pos_case.cpp westhuysen_tanh): kTanhOneF is the least float
// with tanhf == 1; exhaustive: every float >= kTanhOneF (up to +inf) gives exactly 1 on this libm.
void test_tanh_saturation(bool exhaustive) {
  check(fb(swg::kTanhOneF) == 0x41102cb4u, "kTanhOneF bits 0x41102cb4");
  const float below = std::nextafter(swg::kTanhOneF, 0.f);
  check(std::tanh(swg::kTanhOneF) == 1.0f && std::tanh(below) < 1.0f, "tanhf(kTanhOneF) == 1 and tanhf(prev float) < 1");
  std::vector<float> xs = {0.f, -0.f, below, swg::kTanhOneF, std::nextafter(swg::kTanhOneF, 99.f), 9.0109133f, 9.f, 22.f, -9.02f,
                           -2.576f, std::numeric_limits<float>::max(), std::numeric_limits<float>::infinity(),
                           -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(),
                           std::numeric_limits<float>::denorm_min()};
  std::mt19937 rng(4242u);
  std::uniform_real_distribution<float> u(-30.f, 30.f), un(8.9f, 9.1f);
  for (int i = 0; i < 200000; ++i) xs.push_back(i & 1 ? u(rng) : un(rng));
  int64_t bad = 0, sat = 0;
  for (float x : xs) {
    const float a = swg::westhuysen_tanh(x), r = std::tanh(x);
    if (!(fb(a) == fb(r) || (std::isnan(a) && std::isnan(r)))) ++bad;
    if (x >= swg::kTanhOneF) ++sat;
  }
  check(bad == 0 && sat > 0, "westhuysen_tanh == std::tanh bitwise on " + std::to_string(xs.size()) + " args (" + std::to_string(sat) +
                                 " saturated), mismatches " + std::to_string(bad));
  if (exhaustive) {
    int64_t viol = 0, n = 0;
    for (uint32_t ub = fb(swg::kTanhOneF); ub <= 0x7f800000u; ++ub, ++n) {
      float x;
      std::memcpy(&x, &ub, 4);
      if (std::tanh(x) != 1.0f) ++viol;
    }
    check(viol == 0, "exhaustive: tanhf(x) == 1 for all " + std::to_string(n) + " floats x >= kTanhOneF (violations " +
                         std::to_string(viol) + ")");
  }
}

// Independent reference of the forcing tables (build_m1pos_forcing is shared by the full build and the fast rebind):
// DIRDIS rows vs math::frozen::build_wndpar_dirdis_table(THETAW) and the frozen Westhuysen tables vs
// math::frozen::build_westhuysen_p_tables(UFRIC[1], KWAVE), bitwise. *nsat: elements with TANH argument >= kTanhOneF.
std::string check_forcing_ref(const swg::M1PosTables& tab, const swg::M1PosInput& in, int64_t* nsat) {
  const swg::M1PosForcing& f = tab.forcing;
  const swg::TTables& T = tab.t;
  const swg::TInput& t = in.t;
  const size_t np = static_cast<size_t>(T.npoint), mdc = static_cast<size_t>(T.mdc), msc = static_cast<size_t>(T.msc);
  if (t.iwind == 0) return "";
  if (f.wpt.size() != np || f.dirdis.size() != np * mdc) return "forcing sizes";
  std::vector<float> row(mdc);
  for (size_t ip = 0; ip < np; ++ip) {
    const float th = f.wpt[ip].thetaw;
    swg::math::frozen::build_wndpar_dirdis_table(1, mdc, T.ecos.data(), T.esin.data(), &th, row.data());
    if (std::memcmp(row.data(), f.dirdis.data() + ip * mdc, mdc * sizeof(float)) != 0) return "DIRDIS row " + std::to_string(ip);
  }
  if (!f.frozen_p_ok) return "";
  if (f.fz_halfp.size() != np * msc || f.fz_f2pow.size() != np * msc || f.fz_fac2.size() != np * msc) return "Westhuysen sizes";
  std::vector<float> hp(msc), fp(msc), f2(msc);
  for (size_t ip = 0; ip < np; ++ip) {
    const float uf = ip == 0 ? 0.f : f.wpt[ip].ufric[1];
    if (!swg::math::frozen::build_westhuysen_p_tables(t.iwind, in.idrag, 1, msc, t.grav, &uf, &T.kwave[ip * msc], t.spcsig, hp.data(),
                                                      fp.data(), f2.data()))
      return "reference refused";
    for (size_t is = 0; is < msc; ++is) {
      const size_t i = ip * msc + is;
      if (fb(hp[is]) != fb(f.fz_halfp[i]) || fb(fp[is]) != fb(f.fz_f2pow[i]) || fb(f2[is]) != fb(f.fz_fac2[i]))
        return "Westhuysen P (ip " + std::to_string(ip) + ", is " + std::to_string(is) + ")";
      const float arg = 25.76f * (uf * T.kwave[i] / t.spcsig[is] - 0.1f);
      if (arg >= swg::kTanhOneF) ++*nsat;
    }
  }
  return "";
}

struct Counts {
  int64_t rewet = 0, exact_sw = 0, cached = 0, tasks = 0, rebuilt = 0, tanh_sat = 0;
};

// Builds the template from b, then for every hour: full build vs fast rebind (fresh and in-place reuse).
void run_deck(Base& b, const std::vector<float>& wlevs, const std::vector<std::vector<uint8_t>>& masks,
              const std::vector<std::vector<float>>& winds, bool skip_forcing, const std::string& label, bool expect_cached,
              int bench) {
  std::string err;
  swg::M1PosBuildOptions bopt0;
  swg::M1PosTables base_tab;
  check(swg::build_m1pos_tables(b.in0, bopt0, &base_tab, &err), label + ": base build: " + err);
  swg::M1PosRebindTemplate tpl;
  const bool tok = swg::m1pos_rebind_template_build(b.in0, &base_tab, &tpl, &err);
  check(tok, label + ": template: " + err);
  if (!tok) return;
  check(base_tab.sched_token == tpl.token && tpl.token != 0, label + ": template token");
  std::printf("[%s] template: %lld tasks with metrics, %lld with CGO-invariant sector\n", label.c_str(),
              static_cast<long long>(tpl.ntasks_geom), static_cast<long long>(tpl.ntasks_cached));
  if (expect_cached) check(tpl.ntasks_cached == tpl.ntasks_geom, label + ": every axis-aligned task has a cached sector");
  else check(tpl.ntasks_cached == 0, label + ": non-axis-aligned grid caches no sector");
  // which tasks are dry at the base: rewetting witness
  std::vector<uint8_t> base_dry[4];
  for (int s = 0; s < 4; ++s)
    for (const swg::TTask& tk : base_tab.t.tasks[s]) base_dry[s].push_back((tk.flags & swg::kTDry) ? 1 : 0);

  swg::M1PosBuildOptions bopt;
  bopt.skip_forcing = skip_forcing;
  swg::M1PosTables reuse = base_tab;  // the worker's table object: in-place across hours
  swg::M1PosRebindScratch scr;
  Counts c;
  double t_full = 0, t_fast = 0;
  int nh = 0;
  for (size_t ih = 0; ih < wlevs.size(); ++ih) {
    // an empty mask entry = unmasked hour (masked <-> unmasked alternation of the in-place delta pass)
    const std::vector<uint8_t>* mk = (masks.empty() || masks[ih % masks.size()].empty()) ? nullptr : &masks[ih % masks.size()];
    const std::vector<float>* wd = winds.empty() ? nullptr : &winds[ih % winds.size()];
    if (wd && wd->size() != 2 * static_cast<size_t>(b.in0.t.mcgrd)) {
      check(false, label + ": wind payload size");
      continue;
    }
    Hour h;
    if (!make_hour(b, wlevs[ih], mk, wd, &h, &err)) {
      check(false, label + ": hour " + std::to_string(ih) + ": " + err);
      continue;
    }
    const std::string H = label + " hour " + std::to_string(ih) + " wlev " + std::to_string(wlevs[ih]) + (mk ? " masked" : "");
    swg::M1PosTables full, fresh;
    const double t0 = now_ms();
    const bool okf = swg::build_m1pos_tables(h.in, bopt, &full, &err);
    const double t1 = now_ms();
    check(okf, H + ": full build: " + err);
    const int64_t sw0 = scr.exact_swpsel, rb0 = scr.tasks_rebuilt;
    std::string why;
    const double t2 = now_ms();
    const bool oka = swg::m1pos_fast_rebind(tpl, h.in, bopt, &reuse, &scr, &why);
    const double t3 = now_ms();
    check(oka, H + ": fast rebind (in place): " + why);
    swg::M1PosRebindScratch scr2;
    const bool okb = swg::m1pos_fast_rebind(tpl, h.in, bopt, &fresh, &scr2, &why);
    check(okb, H + ": fast rebind (fresh): " + why);
    if (!okf || !oka || !okb) continue;
    t_full += t1 - t0;
    t_fast += t3 - t2;
    ++nh;
    c.exact_sw += scr.exact_swpsel - sw0;
    int64_t ntask = 0;
    for (int s4 = 0; s4 < 4; ++s4) ntask += static_cast<int64_t>(reuse.t.tasks[s4].size());
    c.tasks += ntask;
    c.rebuilt += scr.tasks_rebuilt - rb0;
    if (ih == 0) check(scr.tasks_rebuilt - rb0 == ntask, H + ": first in-place hour rebuilds every task (no delta reference)");
    check(reuse.sched_token == tpl.token, H + ": token set");
    int64_t orphans = 0;
    const std::string d1 = mk ? diff_masked(reuse, full, &orphans) : diff_full(reuse, full);
    check(d1.empty(), H + ": fast(in place) vs full: " + d1);
    const std::string d2 = mk ? diff_masked(fresh, full, &orphans) : diff_full(fresh, full);
    check(d2.empty(), H + ": fast(fresh) vs full: " + d2);
    if (mk) check(orphans > 0, H + ": coastal removal produces orphan tasks");
    if (!skip_forcing) {
      int64_t ns = 0;
      const std::string fr = check_forcing_ref(reuse, h.in, &ns);
      check(fr.empty(), H + ": forcing (in place) vs frozen-table reference: " + fr);
      const std::string fr2 = check_forcing_ref(fresh, h.in, &ns);
      check(fr2.empty(), H + ": forcing (fresh) vs frozen-table reference: " + fr2);
      c.tanh_sat += ns;
    }
    for (int s = 0; s < 4; ++s)
      for (size_t i = 0; i < reuse.t.tasks[s].size() && i < base_dry[s].size(); ++i)
        if (base_dry[s][i] && !(reuse.t.tasks[s][i].flags & (swg::kTDry | swg::kTNoUpwind))) ++c.rewet;
  }
  if (expect_cached) check(c.exact_sw == 0, label + ": axis-aligned hours never need the exact SWPSEL");
  else check(c.exact_sw > 0, label + ": skewed grid exercises the exact SWPSEL fallback (" + std::to_string(c.exact_sw) + ")");
  std::printf("[%s] %d hours: full build %.1f ms/h, fast rebind %.1f ms/h (%.2fx), rewetted tasks %lld, exact SWPSEL %lld, "
              "delta pass rebuilt %lld of %lld task records\n",
              label.c_str(), nh, nh ? t_full / nh : 0.0, nh ? t_fast / nh : 0.0, (t_fast > 0 ? t_full / t_fast : 0.0),
              static_cast<long long>(c.rewet), static_cast<long long>(c.exact_sw), static_cast<long long>(c.rebuilt),
              static_cast<long long>(c.tasks));
  if (nh > 1 && expect_cached) check(c.rebuilt < c.tasks, label + ": delta pass keeps unchanged task records");
  if (!skip_forcing) std::printf("[%s] forcing reference: %lld saturated TANH elements\n", label.c_str(), static_cast<long long>(c.tanh_sat));
  if (label.find("storm") != std::string::npos) check(c.tanh_sat > 0, label + ": storm winds exercise the TANH saturation (g)");
  if (label.find("rewet") != std::string::npos) check(c.rewet > 0, label + ": rewetting witness (cells dry at base WLEV, active at hour)");
  if (bench > 0 && !wlevs.empty()) {
    Hour h;
    std::vector<double> tf, ts;
    for (int r = 0; r < bench; ++r) {
      const size_t ih = static_cast<size_t>(r) % wlevs.size();
      if (!make_hour(b, wlevs[ih] + 0.001f * static_cast<float>(r), masks.empty() ? nullptr : &masks[ih % masks.size()],
                     winds.empty() ? nullptr : &winds[ih % winds.size()], &h, &err))
        break;
      swg::M1PosTables full;
      double t0 = now_ms();
      (void)swg::build_m1pos_tables(h.in, bopt, &full, &err);
      double t1 = now_ms();
      std::string why;
      (void)swg::m1pos_fast_rebind(tpl, h.in, bopt, &reuse, &scr, &why);
      double t2 = now_ms();
      tf.push_back(t1 - t0);
      ts.push_back(t2 - t1);
    }
    std::sort(tf.begin(), tf.end());
    std::sort(ts.begin(), ts.end());
    if (!tf.empty())
      std::printf("[%s] bench %d: median full %.2f ms, fast %.2f ms (%.2fx)\n", label.c_str(), bench, tf[tf.size() / 2], ts[ts.size() / 2],
                  tf[tf.size() / 2] / ts[ts.size() / 2]);
  }
}

// (h) a non-finite DEP2 on a wet active point: the fast path refuses (the full build reports the exact error)
void test_nonfinite(Base& b) {
  std::string err;
  swg::M1PosTables base_tab;
  if (!swg::build_m1pos_tables(b.in0, swg::M1PosBuildOptions{}, &base_tab, &err)) return;
  swg::M1PosRebindTemplate tpl;
  if (!swg::m1pos_rebind_template_build(b.in0, &base_tab, &tpl, &err)) return;
  Hour h;
  if (!make_hour(b, 0.f, nullptr, nullptr, &h, &err)) return;
  const swg::TInput& t = h.in.t;
  float* dep2 = h.compda.data() + static_cast<size_t>(t.jdp2 - 1) * static_cast<size_t>(t.mcgrd);
  int32_t kk = -1;
  for (int32_t k = 1; k < t.mcgrd && kk < 0; ++k)
    if (dep2[k] > 5.f) kk = k;
  dep2[kk] = std::numeric_limits<float>::quiet_NaN();
  swg::M1PosTables out = base_tab, full;
  swg::M1PosRebindScratch scr;
  std::string why;
  const bool fast = swg::m1pos_fast_rebind(tpl, h.in, swg::M1PosBuildOptions{}, &out, &scr, &why);
  check(!fast && out.sched_token == 0 && scr.fallback == 1, "(h) NaN DEP2: fast rebind refuses and clears the token (" + why + ")");
  const bool okf = swg::build_m1pos_tables(h.in, swg::M1PosBuildOptions{}, &full, &err);
  check(!okf && err.find("non-finite") != std::string::npos, "(h) NaN DEP2: full build fails with a non-finite error: " + err);
  // a KGRPNT that is not a subset of the base (a new slot number): refused
  Hour h2;
  if (!make_hour(b, 0.f, nullptr, nullptr, &h2, &err)) return;
  std::vector<int32_t> kg(t.kgrpnt, t.kgrpnt + static_cast<size_t>(t.mxc) * static_cast<size_t>(t.myc));
  for (int32_t& v : kg)
    if (v > 2) {
      v = 2;
      break;
    }
  h2.in.t.kgrpnt = kg.data();
  h2.in.t.grid.kgrpnt = kg.data();
  check(!swg::m1pos_fast_rebind(tpl, h2.in, swg::M1PosBuildOptions{}, &out, &scr, &why), "(h) non-subset KGRPNT refused: " + why);
}

// (c) skewed (non-axis-aligned) grid: Y += 1e-4 * DX * IX, X += 1e-4 * DY * IY in copies of the capsule's arrays
void skew_grid(Base& b) {
  swg::TInput& t = b.in0.t;
  const size_t n = static_cast<size_t>(t.mxc) * static_cast<size_t>(t.myc);
  b.skew_x.assign(t.xcgrid, t.xcgrid + n);
  b.skew_y.assign(t.ycgrid, t.ycgrid + n);
  const float dx = t.xcgrid[1] - t.xcgrid[0];
  const float dy = t.ycgrid[static_cast<size_t>(t.mxc)] - t.ycgrid[0];
  for (int32_t iy = 0; iy < t.myc; ++iy)
    for (int32_t ix = 0; ix < t.mxc; ++ix) {
      const size_t g = static_cast<size_t>(iy) * static_cast<size_t>(t.mxc) + static_cast<size_t>(ix);
      b.skew_y[g] = t.ycgrid[g] + 1e-4f * dx * static_cast<float>(ix);
      b.skew_x[g] = t.xcgrid[g] + 1e-4f * dy * static_cast<float>(iy);
    }
  t.xcgrid = b.skew_x.data();
  t.ycgrid = b.skew_y.data();
}

}  // namespace

int main(int argc, char** argv) {
  std::string kit;
  int bench = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--kit" && i + 1 < argc) kit = argv[++i];
    else if (a == "--bench" && i + 1 < argc) bench = std::atoi(argv[++i]);
  }
  test_depth_row_synthetic(0.05f);
  test_depth_row_synthetic(0.f);
  test_dirdis_synthetic();
  test_tanh_saturation(!kit.empty());
  if (!kit.empty()) {
    const std::vector<float> wl = {-0.6f, -0.2f, 0.25f, 0.9f, 1.6f};
    std::vector<std::vector<uint8_t>> masks;
    for (const char* m : {"c10", "c25", "c25s", "c60"}) {
      std::vector<uint8_t> v = read_file(kit + "/masks/" + m + ".u8");
      if (!v.empty()) masks.push_back(std::move(v));
    }
    std::vector<std::vector<float>> winds;
    for (int hh = 0; hh < 3; ++hh) {
      char p[64];
      std::snprintf(p, sizeof p, "/winds/wind_h%02d_mcgrd.f32", hh);
      std::vector<uint8_t> raw = read_file(kit + p);
      std::vector<float> w(raw.size() / 4);
      if (!raw.empty()) std::memcpy(w.data(), raw.data(), w.size() * 4);
      if (!w.empty()) winds.push_back(std::move(w));
    }
    {
      Base dc;
      if (load_base(kit + "/caps/dcart_base.0001.swgc", &dc)) {
        run_deck(dc, wl, {}, {}, true, "dcart unmasked rewet (a,d)", true, bench);
        run_deck(dc, wl, masks, {}, true, "dcart masked (a,e)", true, bench);
        run_deck(dc, {-0.3f, 0.4f}, masks, {}, false, "dcart masked +forcing", true, 0);
        if (masks.size() >= 3) {  // in-place delta pass across masked <-> unmasked and mask <-> mask hours
          const std::vector<std::vector<uint8_t>> alt = {masks[0], {}, masks[2], masks[1], {}, {}, masks[masks.size() - 1], masks[0]};
          run_deck(dc, {0.3f, 0.3f, -0.5f, 0.2f, 1.2f, 1.2f, -0.1f, 0.3f}, alt, {}, true, "dcart mask alternation delta (a,d,e)", true, 0);
        }
        test_nonfinite(dc);
        Base sk;
        if (load_base(kit + "/caps/dcart_base.0001.swgc", &sk)) {
          skew_grid(sk);
          run_deck(sk, {-0.3f, 0.6f}, {}, {}, true, "dcart skewed (c)", false, 0);
          run_deck(sk, {0.2f}, masks, {}, true, "dcart skewed masked (c,e)", false, 0);
          if (!masks.empty())
            run_deck(sk, {0.2f, -0.4f, 0.2f}, {masks[0], {}, masks[0]}, {}, true, "dcart skewed mask alternation (c,e)", false, 0);
        }
      } else {
        check(false, "kit: dcart capsule");
      }
    }
    {
      Base bs;
      if (load_base(kit + "/caps/bs_no_base.0001.swgc", &bs)) {
        check(bs.in0.t.kspher > 0, "bs_no is spherical");
        run_deck(bs, wl, {}, winds, true, "bs_no spherical rewet (b,d)", true, bench);
        run_deck(bs, {0.1f, 0.7f}, {}, winds, false, "bs_no +variable-wind forcing (b)", true, 0);
        {
          std::vector<std::vector<float>> storm = winds;  // x4 winds: TANH argument >= kTanhOneF at high frequencies
          for (auto& w : storm)
            for (float& v : w) v *= 4.f;
          run_deck(bs, {0.3f, -0.2f}, {}, storm, false, "bs_no storm-wind forcing (b,g)", true, 0);
        }
        // spherical + coastal masks: cut every cell whose base BOTLEV is below a threshold (CGBOUN then binds them)
        std::vector<std::vector<uint8_t>> bmasks;
        const swg::TInput& t = bs.in0.t;
        for (float thr : {0.5f, 2.f, 6.f}) {
          std::vector<uint8_t> m(static_cast<size_t>(t.mxc) * static_cast<size_t>(t.myc), 0);
          for (size_t g = 0; g < m.size(); ++g) {
            const int32_t k = t.kgrpnt[g];
            m[g] = (k > 1 && bs.botlev[static_cast<size_t>(k - 1)] > thr) ? 1 : 0;
          }
          bmasks.push_back(std::move(m));
        }
        run_deck(bs, {-0.4f, 0.3f, 1.1f}, bmasks, winds, true, "bs_no spherical masked (b,e)", true, 0);
        run_deck(bs, {0.5f}, bmasks, winds, false, "bs_no spherical masked +forcing (b,e)", true, 0);
        run_deck(bs, {0.2f, 0.2f, -0.6f, 0.9f, 0.4f}, {bmasks[0], {}, bmasks[2], bmasks[1], {}}, winds, true,
                 "bs_no spherical mask alternation delta (b,d,e)", true, 0);
      } else {
        check(false, "kit: bs_no capsule");
      }
    }
  }
  std::printf("test_stage21_fast_rebind: %d checks, %d failures\n", g_checks, g_fail);
  return g_fail == 0 ? 0 : 1;
}
