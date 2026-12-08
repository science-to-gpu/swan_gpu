// Host driver of the inverse-batch engine (lane m2-inverse-engine): see batch_engine.h.
#include "batch/batch_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

#include "point/tcase.h"

#ifndef SWG_BATCH_MUTANTS
#define SWG_BATCH_MUTANTS 0
#endif

namespace swg {
namespace batch {
namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

bool fail(std::string* err, const std::string& m) {
  if (err) *err = "batch engine: " + m;
  return false;
}

bool same_bits(const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; }

}  // namespace

Engine::Engine() = default;
Engine::~Engine() = default;

bool Engine::create(const std::string& capsule_path, const EngineConfig& cfg, std::string* err) {
  if (created_) return fail(err, "already created");
  cfg_ = cfg;
  if (cfg.capacity < 1) return fail(err, "capacity < 1");
  if (cfg.ngroups < 1 || cfg.ngroups > cfg.capacity) return fail(err, "ngroups must be in 1 .. capacity");
  if (cfg.backend != "cpu" && cfg.backend != "cuda") return fail(err, "unknown backend '" + cfg.backend + "'");
  if (cfg.mutant < 0 || cfg.mutant >= kBNumMutants) return fail(err, "unknown mutant");
  if (cfg.mutant != 0 && !batch_mutants_compiled()) return fail(err, "gate mutants are compiled out of this build (validation-only swgbatch_val)");
  if (!std::isfinite(cfg.wlev)) return fail(err, "non-finite WLEV");
  if (!cap_.load(capsule_path, err)) return false;
  // (e) inverse configuration guard on the deck itself, before anything touches a device
  {
    SwgInverseConfig ic;
    swg_inverse_default_config(&ic);
    float alpc = 0.f;
    int32_t v = 0;
    bool varwlv = true, oned = true;
    if (!cap_.get_f32("ALPC", &alpc)) return fail(err, "capsule without ALPC");
    ic.alpc_deg = static_cast<double>(alpc);
    auto I = [&](const char* n, int32_t* dst) {
      if (!cap_.get_i32(n, &v)) return false;
      *dst = v;
      return true;
    };
    if (!I("NUMOBS", &ic.numobs) || !I("LSETUP", &ic.lsetup) || !I("ICUR", &ic.icur) || !I("OPTG", &ic.optg) || !I("KREPTX", &ic.kreptx) ||
        !I("KSPHER", &ic.kspher) || !I("NSTATC", &ic.nstatc) || !I("IQCM", &ic.iqcm) || !I("IDIFFR", &ic.idiffr) || !cap_.get_logical("ONED", &oned))
      return fail(err, "capsule without the inverse-scope options");
    ic.oned = oned ? 1 : 0;
    char why[256] = {0};
    if (swg_inverse_validate_config(&ic, why, static_cast<int32_t>(sizeof why)) != SWG_ROI_OK) return fail(err, std::string("refused: ") + why);
    if (!cap_.get_logical("VARWLV", &varwlv) || varwlv) return fail(err, "refused: spatially varying water level (VARWLV) or not exported");
    int32_t icond = -1;
    if (!cap_.get_i32("ICOND", &icond) || icond != 0) return fail(err, "refused: the base deck is not a cold start (ICOND /= 0)");
  }
  CapsuleSource src(cap_);
  if (!load_cinput(src, &in_, err)) return false;
  {
    std::string why;
    if (!coastal_admissible(in_, &why)) return fail(err, "refused: " + why);
  }
  if (!build_tables(in_.t, TBuildOptions{}, &tab_, err)) return false;
  if (!build_coastal_tables(in_, tab_, &ct_, err)) return false;
  if (!build_plan(err)) return false;
  ex_ = cfg.backend == "cuda" ? make_bexec_cuda() : make_bexec_cpu();
  if (!ex_) return fail(err, "no " + cfg.backend + " backend in this build");
  if (!ex_->create(plan_, err)) return false;
  planned_bytes_ = ex_->stats().arena_bytes;
  if (cfg.plan_only) return true;  // nothing allocated; every other call fails (not created)
  const int32_t np = plan_.np, G = cfg.ngroups;
  group_set_.resize(static_cast<size_t>(G));
  gparams_.assign(static_cast<size_t>(G), GroupParams{});
  gwet_.assign(static_cast<size_t>(G), std::vector<uint8_t>(static_cast<size_t>(np), 0));
  dep2_tmp_.assign(static_cast<size_t>(np), 0.f);
  GroupParams& base = base_gp_;
  base.wlev = cfg.wlev;
  base.psurf1 = ct_.cp.psurf1;
  base.psurf2 = ct_.cp.psurf2;
  base.cfjon = in_.pbot.size() > 2 ? in_.pbot[2] : 0.f;
  // every group starts on the base deck's tables (computed by the backend's own update path); one spare set
  spare_set_ = G;
  for (int32_t g = 0; g < G; ++g) {
    group_set_[static_cast<size_t>(g)] = g;
    int64_t cnt[kBNumCounters] = {};
    const float cfbot = base.cfjon / (in_.t.grav * in_.t.grav);
    if (!ex_->update_set(g, base_botlev_.data(), 1, false, base.wlev, cfbot, base.psurf1, base.psurf2, cnt, dep2_tmp_.data(), err)) return false;
    for (int32_t i = 0; i < kBNumRefuse; ++i)
      if (cnt[kBRefuse[i]] != 0) return fail(err, std::string("base deck tables reach an arm without a fixture (") + bathy_counter_name(kBRefuse[i]) + ")");
    gparams_[static_cast<size_t>(g)] = base;
    for (int32_t k = 0; k < np; ++k) gwet_[static_cast<size_t>(g)][static_cast<size_t>(k)] = dep2_tmp_[static_cast<size_t>(k)] > in_.t.depmin ? 1 : 0;
  }
  const size_t C = static_cast<size_t>(cfg.capacity);
  slot_group_.assign(C, 0);
  slot_init_.assign(C, kInitCold);
  slot_icond_.assign(C, 0);
  slot_has_state_.assign(C, 0);
  slot_armed_.assign(C, 0);
  slot_bnd_pending_.assign(C, 0);
  slot_solved_.assign(C, 0);
  slot_iters_.assign(C, 0);
  slot_hist_.assign(C, 0);
  case_set_host_.assign(C, 0);
  visited_.assign(static_cast<size_t>(np), 0);
  for (int64_t i = 0; i < static_cast<int64_t>(in_.t.mxc) * in_.t.myc; ++i) visited_[static_cast<size_t>(in_.t.kgrpnt[i] - 1)] = 1;
  conv_.resize(C);
  for (TConv& c : conv_) {
    for (std::vector<float>* a : {&c.hsac0, &c.hsac1, &c.hsac2, &c.sacc0, &c.sacc1, &c.sacc2, &c.hsdifc, &c.tmdifc, &c.delhs, &c.deltm})
      a->assign(static_cast<size_t>(np), 0.f);
  }
  log_.resize(C);
  for (auto& l : log_) l.reserve(static_cast<size_t>(std::max(in_.t.itermx, 1)) + 1);
  mom_.assign(C * static_cast<size_t>(np) * 2, 0.f);
  act_.reserve(C);
  act_tmp_.reserve(C);
  {
    const int32_t jcol[kNumCols] = {in_.t.jhs, in_.t.jubot, in_.t.jpbot, in_.t.jqb, in_.t.jursel, in_.t.jbiph};
    for (int32_t c = 0; c < kNumCols; ++c)
      if (std::find(in_.t.zero_cols.begin(), in_.t.zero_cols.end(), jcol[c]) != in_.t.zero_cols.end()) zero_mask_ |= 1u << c;
  }
  if (!publish_case_sets(err)) return false;
  created_ = true;
  const double t0 = now();
  if (!self_check(err)) {
    created_ = false;
    return false;
  }
  self_check_s_ = now() - t0;
#if SWG_BATCH_MUTANTS
  if (cfg_.mutant == kBMutKscipCoef) plan_.mutant = kBMutKscipCoef;
#endif
  return true;
}

bool Engine::build_plan(std::string* err) {
  const TInput& t = in_.t;
  BPlan& p = plan_;
  p.cap = cfg_.capacity;
  p.nsets = cfg_.ngroups + 1;
  p.np = t.mcgrd;
  p.mdc = t.mdc;
  p.msc = t.msc;
  p.nb = t.mdc * t.msc;
  p.mxc = t.mxc;
  p.myc = t.myc;
  p.sched = tab_.exec_sched;
  p.cp = ct_.cp;
  p.cp.mutant = 0;
  p.tp = tab_.params;
  p.ws_reals = ct_.ws_reals;
  p.ibot = t.ibot;
  p.grav = t.grav;
  p.depmin = t.depmin;
  p.executor = cfg_.executor;
  p.device = cfg_.device;
  p.budget = cfg_.budget;
  p.plan_only = cfg_.plan_only;
  // kBMutKscipCoef models a defect of the rebuild path only: armed after the create-time self-check (below)
  p.mutant = cfg_.mutant == kBMutKscipCoef ? 0 : cfg_.mutant;
  p.af11 = ct_.af11;
  // spectral tables: spcsig, sigpow(3), ecos, esin
  p.spec.assign(t.spcsig, t.spcsig + t.msc);
  p.spec.insert(p.spec.end(), tab_.sigpow.begin(), tab_.sigpow.end());
  p.spec.insert(p.spec.end(), tab_.ecos.begin(), tab_.ecos.end());
  p.spec.insert(p.spec.end(), tab_.esin.begin(), tab_.esin.end());
  // compressed point -> node (regular grid: every active point is exactly one node)
  p.knode.assign(static_cast<size_t>(t.mcgrd), -1);
  for (int32_t n = 0; n < t.mxc * t.myc; ++n) {
    const int32_t k = t.kgrpnt[n];
    if (k <= 1) continue;
    if (k > t.mcgrd || p.knode[static_cast<size_t>(k - 1)] != -1) return fail(err, "refused: KGRPNT is not a one-to-one node map");
    p.knode[static_cast<size_t>(k - 1)] = n;
  }
  for (int32_t k = 1; k < t.mcgrd; ++k)
    if (p.knode[static_cast<size_t>(k)] < 0) return fail(err, "refused: a compressed point without a grid node");
  // BOTLEV and the base depth: DEP2 = JDP1 = BOTLEV + WLEV (swanmain.ftn:5152-5172) bitwise, slot 1 kept
  int32_t jbotlv = 0;
  if (!cap_.get_i32("JBOTLV", &jbotlv) || jbotlv < 1 || jbotlv > t.mcmvar) return fail(err, "capsule without JBOTLV");
  const float* bot = t.col(jbotlv);
  const float* dep2 = t.col(t.jdp2);
  const float* dep1 = t.col(t.jdp1);
  base_botlev_.assign(bot, bot + t.mcgrd);
  p.dep_slot1 = dep2[0];
  for (int32_t k = 1; k < t.mcgrd; ++k) {
    const float d = bathy_depth(bot[k], cfg_.wlev);
    if (!same_bits(&d, &dep2[k], 4) || !same_bits(&d, &dep1[k], 4))
      return fail(err, "refused: the base deck's depth is not BOTLEV + WLEV bitwise at k = " + std::to_string(k + 1) + " (WLEV of the deck?)");
  }
  // geometry: the base level geometry with the SWGEOM metrics of EVERY task whose upwind points exist (rewetting)
  auto X = [&](int32_t ix, int32_t iy) { return t.xcgrid[static_cast<int64_t>(iy - 1) * t.mxc + (ix - 1)]; };
  auto Y = [&](int32_t ix, int32_t iy) { return t.ycgrid[static_cast<int64_t>(iy - 1) * t.mxc + (ix - 1)]; };
  for (int s = 0; s < 4; ++s) {
    const sched::SweepBounds& b = t.sweep[s];
    p.ntasks[s] = static_cast<int32_t>(tab_.level_geom[s].size());
    p.geom[s] = tab_.level_geom[s];
    p.bgeo[s].resize(p.geom[s].size());
    if (cfg_.mutant == kBMutStaleState) p.base_state[s] = tab_.level_state[s];
    for (size_t i = 0; i < p.geom[s].size(); ++i) {
      TTaskGeom& g = p.geom[s][i];
      BTaskGeo& bg = p.bgeo[s][i];
      const int32_t ixc[8] = {0, g.ix, g.ix + b.ksx, g.ix, g.ix, g.ix - b.ksx, g.ix + 2 * b.ksx, g.ix};
      const int32_t iyc[8] = {0, g.iy, g.iy, g.iy + b.ksy, g.iy - b.ksy, g.iy, g.iy, g.iy + 2 * b.ksy};
      bg.outside = 0;
      for (int ic = 2; ic <= 7; ++ic)
        if (ixc[ic] < 1 || ixc[ic] > t.mxc || iyc[ic] < 1 || iyc[ic] > t.myc) bg.outside |= 1 << (ic - 2);
      for (int ic = 0; ic < 7; ++ic) bg.k[ic] = g.k[ic];
      bg.has_metric = (g.k[1] > 1 && g.k[2] > 1) ? 1 : 0;
      if (bg.has_metric) {
        // SWAN 41.51 swancom5.ftn:170-192 SWGEOM (KREPTX = 0, 2D, KSPHER = 0) — tcase.cpp build_tables order
        const float dx1 = X(ixc[1], iyc[1]) - X(ixc[2], iyc[2]);
        const float dy1 = Y(ixc[1], iyc[1]) - Y(ixc[2], iyc[2]);
        const float dx2 = X(ixc[1], iyc[1]) - X(ixc[3], iyc[3]);
        const float dy2 = Y(ixc[1], iyc[1]) - Y(ixc[3], iyc[3]);
        const float det = dy2 * dx1 - dy1 * dx2;
        real rdx[2] = {dy2 / det, -dy1 / det}, rdy[2] = {-dx2 / det, dx1 / det};
        if (!std::isfinite(rdx[0]) || !std::isfinite(rdx[1]) || !std::isfinite(rdy[0]) || !std::isfinite(rdy[1]))
          return fail(err, "refused: non-finite grid geometry (SWGEOM) at a potentially wet task");
        const TTaskState& bs = tab_.level_state[s][i];
        if (!(bs.flags & (kTDry | kTNoUpwind)) &&
            (!same_bits(rdx, g.rdx, sizeof rdx) || !same_bits(rdy, g.rdy, sizeof rdy)))
          return fail(err, "internal: SWGEOM recomputation differs from the transport tables");
        g.rdx[0] = rdx[0];
        g.rdx[1] = rdx[1];
        g.rdy[0] = rdy[0];
        g.rdy[1] = rdy[1];
      } else {
        g.rdx[0] = g.rdx[1] = g.rdy[0] = g.rdy[1] = 0.f;
      }
      bg.rdx[0] = g.rdx[0];
      bg.rdx[1] = g.rdx[1];
      bg.rdy[0] = g.rdy[0];
      bg.rdy[1] = g.rdy[1];
    }
  }
  p.btp.mdc = t.mdc;
  p.btp.propsc = t.propsc;
  p.btp.nstatc = t.nstatc;
  p.btp.fulcir = t.fulcir;
  p.btp.depmin = t.depmin;
  p.btp.coastal_snl2 = ct_.cp.snl2;
  p.btp.maxd = ct_.cp.maxd;
  p.btp.mdc4mi = 1 - t.mdc - ct_.cp.maxd;
  p.btp.mdc4ma = t.mdc + t.mdc + ct_.cp.maxd;
  p.btp.ue_w = ct_.cp.ue_w;
  p.btp.sa_w = ct_.cp.sa_w;
  // cold entry columns (the base deck's COMPDA columns of the device: identical for every bathymetry, measured)
  const int32_t jcol[kNumCols] = {t.jhs, t.jubot, t.jpbot, t.jqb, t.jursel, t.jbiph};
  p.base_cols.resize(static_cast<size_t>(kNumCols) * U(t.mcgrd));
  for (int32_t c = 0; c < kNumCols; ++c) std::memcpy(&p.base_cols[static_cast<size_t>(c) * U(t.mcgrd)], t.col(jcol[c]), static_cast<size_t>(t.mcgrd) * 4);
  // boundary rows: distinct BGRIDP points in list order; the cold entry AC2 must be +0 everywhere else (measured)
  if (!t.have_bgridp) return fail(err, "capsule without BGRIDP");
  std::vector<uint8_t> isb(static_cast<size_t>(t.mcgrd), 0);
  for (int32_t i = 0; i < t.nbgrpt; ++i) {
    const int32_t k = t.bgridp[6 * i];
    if (k < 2 || k > t.mcgrd) return fail(err, "refused: BGRIDP names slot 1 or a point outside the grid");
    if (isb[static_cast<size_t>(k - 1)]) continue;
    isb[static_cast<size_t>(k - 1)] = 1;
    p.bnd_k.push_back(k - 1);
  }
  const size_t nb = static_cast<size_t>(p.nb);
  const uint32_t* a = reinterpret_cast<const uint32_t*>(t.ac2);
  for (int32_t k = 0; k < t.mcgrd; ++k) {
    if (isb[static_cast<size_t>(k)]) continue;
    for (size_t i = 0; i < nb; ++i)
      if (a[static_cast<size_t>(k) * nb + i] != 0u) return fail(err, "refused: the cold entry AC2 is not +0 outside the boundary rows (k = " + std::to_string(k + 1) + ")");
  }
  p.base_bnd.resize(p.bnd_k.size() * nb);
  for (size_t i = 0; i < p.bnd_k.size(); ++i) std::memcpy(&p.base_bnd[i * nb], t.ac2 + static_cast<size_t>(p.bnd_k[i]) * nb, nb * 4);
  // ROI columns: QB (ISURF = 1 computes it), DISSURF = the ADDDIS column of JDSXS
  p.qb_valid = t.isurf == 1 ? 1 : 0;
  int32_t jdsxs = 0;
  cap_.get_i32("JDSXS", &jdsxs);
  p.dsxs_slot = -1;
  for (size_t i = 0; i < ct_.xcol_j.size(); ++i)
    if (ct_.xcol_j[i] == jdsxs && jdsxs > 1) p.dsxs_slot = static_cast<int32_t>(i);
  build_report_ = "{\"np\":" + std::to_string(p.np) + ",\"mdc\":" + std::to_string(p.mdc) + ",\"msc\":" + std::to_string(p.msc) + ",\"tasks\":[" +
                  std::to_string(p.ntasks[0]) + "," + std::to_string(p.ntasks[1]) + "," + std::to_string(p.ntasks[2]) + "," + std::to_string(p.ntasks[3]) +
                  "],\"nbnd\":" + std::to_string(p.bnd_k.size()) + ",\"nx\":" + std::to_string(p.cp.nx) + ",\"ws_reals\":" + std::to_string(p.ws_reals) +
                  ",\"dsxs_slot\":" + std::to_string(p.dsxs_slot) + "}";
  return true;
}

// The backend's own rebuild of the base deck must equal the host builders (tcase.cpp build_tables,
// coastal_case.cpp build_coastal_tables) bit for bit, on every create (cheap: one set, one D2H).
bool Engine::self_check(std::string* err) {
  std::vector<real> dep2, kw, cg, s2;
  std::vector<SbotEntry> sb;
  std::vector<TTaskState> ts[4];
  if (!download_tables(0, &dep2, &kw, &cg, &s2, &sb, ts, err)) return false;
  const size_t np = static_cast<size_t>(plan_.np), tbl = np * static_cast<size_t>(plan_.msc);
  if (!same_bits(dep2.data(), in_.t.col(in_.t.jdp2), np * 4)) return fail(err, "self-check: device DEP2 differs from COMPDA(:,JDP2)");
  if (!same_bits(kw.data(), tab_.kwave.data(), tbl * 4)) return fail(err, "self-check: device KWAVE differs from build_tables");
  if (!same_bits(cg.data(), tab_.cgo.data(), tbl * 4)) return fail(err, "self-check: device CGO differs from build_tables");
  if (!same_bits(s2.data(), tab_.sinh2.data(), tbl * 4)) return fail(err, "self-check: device SINH2 differs from build_tables");
  if (plan_.ibot) {
    for (size_t i = 0; i < tbl; ++i)
      if (!same_bits(&sb[i].facb, &ct_.sbot[i].facb, 4) || sb[i].on != ct_.sbot[i].on) return fail(err, "self-check: device SBOT differs from build_coastal_tables");
  }
  for (int s = 0; s < 4; ++s)
    for (size_t i = 0; i < ts[s].size(); ++i) {
      const TTaskState &a = ts[s][i], &b = tab_.level_state[s][i];
      if (a.flags != b.flags || a.idcmin != b.idcmin || a.idcmax != b.idcmax || a.sector_mask_lo != b.sector_mask_lo || a.sector_mask_hi != b.sector_mask_hi)
        return fail(err, "self-check: device task state of sweep " + std::to_string(s + 1) + " task " + std::to_string(i) + " differs from build_tables");
    }
  return true;
}

bool Engine::compare_group_tables(int32_t g, const std::string& capsule_path, TableDiff* d, std::string* err) {
  if (!created_) return fail(err, "not created");
  if (g < 0 || g >= cfg_.ngroups) return fail(err, "group out of range");
  *d = TableDiff{};
  Capsule cap;
  if (!cap.load(capsule_path, err)) return false;
  CapsuleSource src(cap);
  CInput in;
  if (!load_cinput(src, &in, err)) return false;
  if (in.t.mcgrd != in_.t.mcgrd || in.t.mdc != in_.t.mdc || in.t.msc != in_.t.msc || in.t.mxc != in_.t.mxc || in.t.myc != in_.t.myc)
    return fail(err, "reference capsule has another grid");
  if (std::memcmp(in.t.kgrpnt, in_.t.kgrpnt, static_cast<size_t>(in.t.mxc) * static_cast<size_t>(in.t.myc) * 4) != 0)
    return fail(err, "reference capsule has another KGRPNT");
  TTables tab;
  CTables ct;
  if (!build_tables(in.t, TBuildOptions{}, &tab, err)) return false;
  if (!build_coastal_tables(in, tab, &ct, err)) return false;
  for (int s = 0; s < 4; ++s)
    if (tab.level_state[s].size() != tab_.level_state[s].size()) return fail(err, "reference schedule differs (sweep " + std::to_string(s + 1) + ")");
  std::vector<real> dep2, kw, cg, s2;
  std::vector<SbotEntry> sb;
  std::vector<TTaskState> ts[4];
  if (!download_tables(g, &dep2, &kw, &cg, &s2, &sb, ts, err)) return false;
  const size_t np = static_cast<size_t>(plan_.np), tbl = np * static_cast<size_t>(plan_.msc);
  const float* rdep = in.t.col(in.t.jdp2);
  for (size_t k = 1; k < np; ++k) {  // k = 0 is SWAN's permanent-dry slot 1
    d->dep2 += !same_bits(&dep2[k], &rdep[k], 4);
    d->wet += (dep2[k] > in_.t.depmin) != (rdep[k] > in.t.depmin);
    ++d->compared;
  }
  for (size_t i = 0; i < tbl; ++i) {
    d->kwave += !same_bits(&kw[i], &tab.kwave[i], 4);
    d->cgo += !same_bits(&cg[i], &tab.cgo[i], 4);
    d->sinh2 += !same_bits(&s2[i], &tab.sinh2[i], 4);
    if (plan_.ibot) {
      d->sbot += !same_bits(&sb[i].facb, &ct.sbot[i].facb, 4) || sb[i].on != ct.sbot[i].on;
      d->sbot_on += ct.sbot[i].on != 0;
    }
    d->compared += 3;
  }
  for (int s = 0; s < 4; ++s)
    for (size_t i = 0; i < ts[s].size(); ++i) {
      const TTaskState &a = ts[s][i], &b = tab.level_state[s][i];
      d->task_state += a.flags != b.flags || a.idcmin != b.idcmin || a.idcmax != b.idcmax || a.sector_mask_lo != b.sector_mask_lo ||
                       a.sector_mask_hi != b.sector_mask_hi;
      d->dry_tasks += (b.flags & kTDry) != 0;
      ++d->compared;
    }
  return true;
}

bool Engine::publish_case_sets(std::string* err) {
  for (size_t c = 0; c < slot_group_.size(); ++c) case_set_host_[c] = group_set_[static_cast<size_t>(slot_group_[c])];
  return ex_->set_case_sets(case_set_host_.data(), err);
}

bool Engine::update_group(int32_t g, const float* botlev, int32_t layout, bool device_mem, const GroupParams& gp, UpdateReport* rep, std::string* err) {
  UpdateReport local;
  UpdateReport& r = rep ? *rep : local;
  r = UpdateReport{};
  const double t0 = now();
  if (!created_) return fail(err, "not created");
  if (g < 0 || g >= cfg_.ngroups) return fail(err, "group out of range");
  if (layout != 0 && layout != 1) return fail(err, "BOTLEV layout must be 0 (nodes) or 1 (compressed)");
  if (!std::isfinite(gp.wlev) || !std::isfinite(gp.psurf1) || !std::isfinite(gp.psurf2) || !std::isfinite(gp.cfjon))
    return fail(err, "non-finite group parameter");
  if (in_.t.isurf == 1 && !(gp.psurf2 > 0.f)) return fail(err, "refused: PSURF(2) (gamma) <= 0");
  if (in_.t.isurf == 0 && (gp.psurf1 != ct_.cp.psurf1 || gp.psurf2 != ct_.cp.psurf2)) return fail(err, "refused: breaking parameters without ISURF = 1");
  if (in_.t.ibot == 0 && gp.cfjon != base_gp_.cfjon) return fail(err, "refused: friction coefficient without IBOT = 1");
  if (!botlev && device_mem) return fail(err, "device_mem without a BOTLEV pointer");
  // botlev == nullptr: parameter-only update from the group's CURRENT BOTLEV (the compressed copy its published set
  // was built from; arena memory of the backend), never the base deck's
  const float* bl = botlev ? botlev : ex_->set_botlev(group_set_[static_cast<size_t>(g)]);
  const int32_t lay = botlev ? layout : 1;
  const bool dev = botlev ? device_mem : cfg_.backend == "cuda";
  if (!bl) return fail(err, "no BOTLEV of the group's table set");
  const float cfbot = gp.cfjon / (in_.t.grav * in_.t.grav);  // coastal_case.cpp: PBOT(3) / (GRAV*GRAV)
  const int32_t set = spare_set_;
  if (!ex_->update_set(set, bl, lay, dev, gp.wlev, cfbot, gp.psurf1, gp.psurf2, r.cnt, dep2_tmp_.data(), err)) return false;
  r.seconds = now() - t0;
  for (int32_t i = 0; i < kBNumRefuse; ++i)
    if (r.cnt[kBRefuse[i]] != 0)
      r.why += std::string(r.why.empty() ? "arm without an oracle fixture: " : ", ") + bathy_counter_name(kBRefuse[i]) + " = " +
               std::to_string(r.cnt[kBRefuse[i]]);
  if (!r.why.empty()) return true;  // refused, nothing published (the spare set stays the spare)
  if (r.cnt[kBCntWet] == 0) {
    r.why = "no wet grid point (the accuracy ratio of SWSTPC is undefined)";
    return true;
  }
  for (int32_t k : plan_.bnd_k) r.bnd_dry += dep2_tmp_[static_cast<size_t>(k)] > in_.t.depmin ? 0 : 1;
  if (r.bnd_dry != 0) {
    r.why = "a boundary row lies on a dry point (no fixture)";
    return true;
  }
  const int32_t old = group_set_[static_cast<size_t>(g)];
  group_set_[static_cast<size_t>(g)] = set;
  spare_set_ = old;
  if (!publish_case_sets(err)) {
    group_set_[static_cast<size_t>(g)] = old;  // roll back
    spare_set_ = set;
    std::string e2;
    publish_case_sets(&e2);
    return false;
  }
  gparams_[static_cast<size_t>(g)] = gp;
  std::vector<uint8_t>& w = gwet_[static_cast<size_t>(g)];
  for (size_t k = 0; k < w.size(); ++k) w[k] = dep2_tmp_[k] > in_.t.depmin ? 1 : 0;
  for (size_t c = 0; c < slot_group_.size(); ++c)
    if (slot_group_[c] == g) {  // new tables: no solved view, re-init before the next solve
      slot_solved_[c] = 0;
      slot_armed_[c] = 0;
    }
  r.accepted = true;
  r.set = set;
  r.seconds = now() - t0;
  return true;
}

bool Engine::assign(const int32_t* slots, const int32_t* groups, int32_t n, std::string* err) {
  if (!created_) return fail(err, "not created");
  if (n < 0 || (n > 0 && (!slots || !groups))) return fail(err, "bad assignment arrays");
  std::vector<uint8_t> seen(static_cast<size_t>(cfg_.capacity), 0);
  for (int32_t i = 0; i < n; ++i) {
    if (slots[i] < 0 || slots[i] >= cfg_.capacity) return fail(err, "slot out of range");
    if (groups[i] < 0 || groups[i] >= cfg_.ngroups) return fail(err, "group out of range");
    if (seen[static_cast<size_t>(slots[i])]++) return fail(err, "duplicate slot");
  }
  std::vector<int32_t> old = slot_group_;
  for (int32_t i = 0; i < n; ++i) {
    const size_t c = static_cast<size_t>(slots[i]);
    if (slot_group_[c] != groups[i]) slot_solved_[c] = 0;
    slot_armed_[c] = 0;  // an assigned slot is solved only after an explicit init
    slot_group_[c] = groups[i];
  }
  if (!publish_case_sets(err)) {
    slot_group_ = old;
    std::string e2;
    publish_case_sets(&e2);
    return false;
  }
  return true;
}

bool Engine::init(const int32_t* slots, int32_t n, int32_t mode, const int32_t* src, std::string* err) {
  if (!created_) return fail(err, "not created");
  if (mode != kInitCold && mode != kInitWarm && mode != kInitResetFrom) return fail(err, "unknown init mode");
  if (n < 0 || (n > 0 && !slots) || (mode == kInitResetFrom && n > 0 && !src)) return fail(err, "bad init arrays");
  std::vector<uint8_t> tgt(static_cast<size_t>(cfg_.capacity), 0);
  for (int32_t i = 0; i < n; ++i) {
    if (slots[i] < 0 || slots[i] >= cfg_.capacity) return fail(err, "slot out of range");
    if (tgt[static_cast<size_t>(slots[i])]++) return fail(err, "duplicate slot");
  }
  for (int32_t i = 0; i < n; ++i) {
    const int32_t c = slots[i];
    if (mode == kInitWarm && !slot_has_state_[static_cast<size_t>(c)]) return fail(err, "warm start of slot " + std::to_string(c) + " without a state");
    if (mode == kInitResetFrom) {
      const int32_t s = src[i];
      if (s < 0 || s >= cfg_.capacity) return fail(err, "source slot out of range");
      if (!slot_has_state_[static_cast<size_t>(s)]) return fail(err, "source slot " + std::to_string(s) + " has no state");
      if (s != c && tgt[static_cast<size_t>(s)]) return fail(err, "source slot " + std::to_string(s) + " is re-initialised in the same call");
    }
  }
  for (int32_t i = 0; i < n; ++i) {
    const int32_t c = slots[i];
    const int32_t s = mode == kInitCold ? -1 : (mode == kInitWarm ? c : src[i]);
    const int32_t icond = mode == kInitCold ? 0 : 4;
    if (!ex_->load_case(c, s, true, icond, err)) {
      slot_has_state_[static_cast<size_t>(c)] = 0;
      slot_armed_[static_cast<size_t>(c)] = 0;
      return false;
    }
    // AC2 is now the entry state: a cold entry (0 + boundary rows) seeds nothing; an ICOND = 4 entry is a valid state
    slot_has_state_[static_cast<size_t>(c)] = mode == kInitCold ? 0 : 1;
    slot_armed_[static_cast<size_t>(c)] = 1;
    slot_bnd_pending_[static_cast<size_t>(c)] = 0;  // the slot's boundary rows are the applied ones
    slot_init_[static_cast<size_t>(c)] = mode;
    slot_icond_[static_cast<size_t>(c)] = icond;
    slot_solved_[static_cast<size_t>(c)] = 0;
    slot_iters_[static_cast<size_t>(c)] = 0;
  }
  return true;
}

bool Engine::set_boundary_rows(int32_t slot, const float* rows, std::string* err) {
  if (!created_) return fail(err, "not created");
  if (slot < 0 || slot >= cfg_.capacity) return fail(err, "slot out of range");
  if (rows) {
    const size_t n = plan_.bnd_k.size() * static_cast<size_t>(plan_.nb);
    for (size_t i = 0; i < n; ++i)
      if (!std::isfinite(rows[i]) || rows[i] < 0.f) return fail(err, "refused: boundary action density non-finite or negative");
  }
  if (!ex_->set_boundary(slot, rows, err)) return false;
  // takes effect at the next init of the slot: disarm (no solve with the old entry), keep the AC2 seed (WARM after a
  // new nest boundary is the ADR-0005 §2.4 continuation)
  slot_armed_[static_cast<size_t>(slot)] = 0;
  slot_bnd_pending_[static_cast<size_t>(slot)] = 1;
  return true;
}

bool Engine::copy_boundary(int32_t dst, int32_t src, std::string* err) {
  if (!created_) return fail(err, "not created");
  if (dst < 0 || dst >= cfg_.capacity || src < 0 || src >= cfg_.capacity) return fail(err, "slot out of range");
  if (slot_bnd_pending_[static_cast<size_t>(src)])
    return fail(err, "slot " + std::to_string(src) + " has no state: its boundary changed since its last init (applied spectra not held)");
  if (!ex_->copy_boundary(dst, src, err)) return false;
  if (dst != src) {
    slot_armed_[static_cast<size_t>(dst)] = 0;
    slot_bnd_pending_[static_cast<size_t>(dst)] = 1;
  }
  return true;
}

// (d) Pre-transformed nest boundary spectra: one spectrum per BGRIDP boundary row, at exactly that row's grid point
// (problem coordinates bitwise), on the deck's own spectral axes (swg_nestbnd_validate).
bool Engine::set_boundary(int32_t slot, const SwgNestBndDesc* d, std::string* err) {
  if (!created_) return fail(err, "not created");
  // slot and exact shape BEFORE the descriptor validator (lane m2-inverse-fullphys r2, Sol r1 #1): swg_nestbnd_validate
  // reads the deck's SPCSIG over d->msc and SPCDIR over d->mdc entries, so an oversized MDC / MSC must never reach it
  if (slot < 0 || slot >= cfg_.capacity) return fail(err, "slot out of range");
  if (!d) return set_boundary_rows(slot, nullptr, err);
  if (d->abi_version != SWG_ROI_ABI_VERSION) return fail(err, "refused: boundary descriptor ABI version");
  if (d->mdc != plan_.mdc || d->msc != plan_.msc || d->n_bpts != nbnd()) return fail(err, "refused: boundary set does not match the deck's boundary rows");
  if (!d->spectra || !d->xp || !d->yp || !d->spcsig || !d->spcdir) return fail(err, "refused: boundary descriptor with a NULL array");
  std::vector<float> dir1(static_cast<size_t>(plan_.mdc));
  for (int32_t id = 0; id < plan_.mdc; ++id) dir1[static_cast<size_t>(id)] = in_.t.spcdir[id];
  char why[256] = {0};
  if (swg_nestbnd_validate(d, in_.t.spcsig, dir1.data(), why, static_cast<int32_t>(sizeof why)) != SWG_ROI_OK) return fail(err, std::string("refused: ") + why);
  for (int32_t i = 0; i < d->n_bpts; ++i) {
    const int32_t n = plan_.knode[static_cast<size_t>(plan_.bnd_k[static_cast<size_t>(i)])];
    const float x = in_.t.xcgrid[n], y = in_.t.ycgrid[n];
    if (!same_bits(&x, &d->xp[i], 4) || !same_bits(&y, &d->yp[i], 4))
      return fail(err, "refused: boundary point " + std::to_string(i) + " is not the deck's boundary row point (coordinates differ)");
  }
  const size_t nb = static_cast<size_t>(plan_.nb);
  std::vector<float> rows(static_cast<size_t>(d->n_bpts) * nb);
  for (int32_t i = 0; i < d->n_bpts; ++i)
    for (int32_t is = 0; is < plan_.msc; ++is)
      for (int32_t id = 0; id < plan_.mdc; ++id) {
        const size_t o = d->layout == SWG_ROI_LAYOUT_DIR_FAST ? U(is) * U(plan_.mdc) + U(id) : U(id) * U(plan_.msc) + U(is);
        rows[U(i) * nb + U(is) * U(plan_.mdc) + U(id)] = d->spectra[static_cast<size_t>(i) * nb + o];
      }
  return set_boundary_rows(slot, rows.data(), err);
}

bool Engine::solve(const int32_t* slots, int32_t n, Receipt* out, std::string* err) {
  if (!created_) return fail(err, "not created");
  if (n < 1 || !slots || !out) return fail(err, "bad solve arrays");
  std::vector<uint8_t> seen(static_cast<size_t>(cfg_.capacity), 0);
  for (int32_t i = 0; i < n; ++i) {
    if (slots[i] < 0 || slots[i] >= cfg_.capacity) return fail(err, "slot out of range");
    if (seen[static_cast<size_t>(slots[i])]++) return fail(err, "duplicate slot");
    if (!slot_armed_[static_cast<size_t>(slots[i])])
      return fail(err, "slot " + std::to_string(slots[i]) +
                           " is not initialised (init() required after create / assign / group update / set_boundary / solve)");
  }
  // the init is consumed by this solve (also when it fails): the next solve needs a new explicit init
  for (int32_t i = 0; i < n; ++i) slot_armed_[static_cast<size_t>(slots[i])] = 0;
  const size_t np = static_cast<size_t>(plan_.np);
  const TInput& t = in_.t;
  auto abandon = [&](const std::string& e) {
    for (int32_t i = 0; i < n; ++i) {  // state unknown: no seed, re-init required
      slot_has_state_[static_cast<size_t>(slots[i])] = 0;
      slot_solved_[static_cast<size_t>(slots[i])] = 0;
    }
    if (err) *err = e;
    return false;
  };
  for (int32_t i = 0; i < n; ++i) {
    out[i] = Receipt{};
    out[i].slot = slots[i];
    out[i].group = slot_group_[static_cast<size_t>(slots[i])];
    out[i].init_mode = slot_init_[static_cast<size_t>(slots[i])];
    out[i].icond = slot_icond_[static_cast<size_t>(slots[i])];
  }
  act_.assign(slots, slots + n);
  std::string e;
  if (!ex_->set_active(act_.data(), n, &e) || !ex_->moments(mom_.data(), &e)) return abandon(e);
  for (int32_t i = 0; i < n; ++i) {
    const size_t c = static_cast<size_t>(act_[static_cast<size_t>(i)]);
    TConv& cv = conv_[c];
    // kBMutStaleHistory: an ICOND = 4 entry keeps the convergence history of the slot's previous solve
    const bool keep = SWG_BATCH_MUTANTS && cfg_.mutant == kBMutStaleHistory && slot_init_[c] != kInitCold && slot_hist_[c] != 0;
    if (!keep) {
      // swancom1.ftn:1144-1151, then INSAC (swancom1.ftn:5075-5109) on the entry state
      std::fill(cv.hsac1.begin(), cv.hsac1.end(), 99999.f);
      for (std::vector<float>* a : {&cv.hsac2, &cv.sacc1, &cv.sacc2, &cv.hsac0, &cv.sacc0, &cv.hsdifc, &cv.tmdifc, &cv.delhs, &cv.deltm})
        std::fill(a->begin(), a->end(), 0.f);
      transport_insac(t, gwet_[static_cast<size_t>(slot_group_[c])].data(), visited_.data(), &mom_[static_cast<size_t>(i) * np * 2], &cv);
    }
    log_[c].clear();
    slot_iters_[c] = 0;
    slot_solved_[c] = 0;
  }
  // index of each slot in the receipts
  std::vector<int32_t> rix(static_cast<size_t>(cfg_.capacity), -1);
  for (int32_t i = 0; i < n; ++i) rix[static_cast<size_t>(slots[i])] = i;
  int32_t iter = 0;
  while (!act_.empty()) {
    ++iter;
    if (!ex_->begin_iteration(iter, zero_mask_, &e)) return abandon(e);
    for (int s = 0; s < 4; ++s)
      if (!ex_->sweep(s, &e)) return abandon(e);
    if (!ex_->moments(mom_.data(), &e)) return abandon(e);
    act_tmp_.clear();
    for (size_t i = 0; i < act_.size(); ++i) {
      const size_t c = static_cast<size_t>(act_[i]);
      TIterRecord rec;
      rec.iter = iter;
      transport_swstpc(t, gwet_[static_cast<size_t>(slot_group_[c])].data(), visited_.data(), &mom_[i * np * 2], &conv_[c], &rec);
      // swancom1.ftn:2348-2349: IF ((ITER.NE.1 .OR. PNUMS(21).EQ.0.) .AND. ACCUR.GE.PNUMS(4)) GOTO 470
      rec.stop = (iter != 1 || t.pnums[20] == 0.f) && rec.accur >= t.pnums[3];
      log_[c].push_back(rec);
      slot_iters_[c] = iter;
      slot_hist_[c] = 1;
      Receipt& r = out[rix[c]];
      r.iterations = iter;
      r.accur_last = rec.accur;
      r.wet_points = rec.wetgrd;
      bool done = rec.stop || iter >= t.itermx;
      if (rec.nonfinite != 0) {
        r.status = kRcFailed;
        r.why = "non-finite action at " + std::to_string(rec.nonfinite) + " wet points in iteration " + std::to_string(iter);
        done = true;
      } else if (done) {
        r.status = rec.stop ? kRcConverged : kRcMaxIter;
      }
      if (!done) act_tmp_.push_back(act_[i]);
    }
    if (act_tmp_.size() != act_.size()) {
      act_.swap(act_tmp_);
      if (!ex_->set_active(act_.empty() ? nullptr : act_.data(), static_cast<int32_t>(act_.size()), &e)) return abandon(e);
    }
  }
  // per case: an arm of the point kernel without a fixture fails that case closed (kTUncovered, kCUncovered)
  for (int32_t i = 0; i < n; ++i) {
    const int32_t c = slots[i];
    Receipt& r = out[i];
    unsigned long long tc[kTNumCounters], cc[kCNumCounters];
    if (!ex_->case_counters(c, tc, cc, &e)) return abandon(e);
    r.intgrl_underflow = static_cast<int64_t>(tc[kTCntIntgrlUnderflow]);
    for (int32_t j = 0; j < kTNumUncovered && r.status != kRcFailed; ++j) {
      bool covered = false;
      for (int32_t q = 0; q < kBNumCoveredTransportArms; ++q) covered = covered || kBCoveredTransportArms[q] == kTUncovered[j];
      if (!covered && tc[kTUncovered[j]] != 0) {
        r.status = kRcFailed;
        r.why = std::string("transport arm without a fixture: ") + transport_counter_name(kTUncovered[j]);
      }
    }
    const std::string unc = coastal_uncovered_events(cc);
    if (r.status != kRcFailed && !unc.empty()) {
      r.status = kRcFailed;
      r.why = "coastal arm without a fixture: " + unc;
    }
    const TConv& cv = conv_[static_cast<size_t>(c)];
    const std::vector<uint8_t>& w = gwet_[static_cast<size_t>(slot_group_[static_cast<size_t>(c)])];
    float mh = 0.f, mt = 0.f;
    for (size_t k = 0; k < np; ++k)
      if (visited_[k] && w[k]) {
        mh = std::max(mh, cv.delhs[k]);
        mt = std::max(mt, cv.deltm[k]);
      }
    r.max_dhs = mh;
    r.max_dtm = mt;
    slot_solved_[static_cast<size_t>(c)] = r.status != kRcFailed ? 1 : 0;
    slot_has_state_[static_cast<size_t>(c)] = r.status != kRcFailed ? 1 : 0;  // a failed case seeds nothing
  }
  if (!ex_->gather_roi(slots, n, &e)) return abandon(e);
  return true;
}

bool Engine::download(int32_t slot, float* ac2, float* compda, std::string* err) {
  if (!created_) return fail(err, "not created");
  if (slot < 0 || slot >= cfg_.capacity) return fail(err, "slot out of range");
  const TInput& t = in_.t;
  const size_t np = static_cast<size_t>(plan_.np);
  std::vector<real> cols(static_cast<size_t>(kNumCols) * np), xc(static_cast<size_t>(plan_.cp.nx) * np);
  if (!ex_->download_case(slot, ac2, cols.data(), xc.data(), err)) return false;
  if (!compda) return true;
  std::memcpy(compda, t.compda, np * static_cast<size_t>(t.mcmvar) * 4);
  auto col = [&](int32_t j) { return compda + static_cast<size_t>(j - 1) * np; };
  std::vector<real> dep2(np);
  const int32_t set = group_set_[static_cast<size_t>(slot_group_[static_cast<size_t>(slot)])];
  if (!ex_->download_set(set, dep2.data(), nullptr, nullptr, nullptr, nullptr, nullptr, err)) return false;
  int32_t jdp3 = 0;
  cap_.get_i32("JDP3", &jdp3);
  for (int32_t j : {t.jdp1, t.jdp2, jdp3})
    if (j > 1) std::memcpy(col(j), dep2.data(), np * 4);
  const int32_t iters = slot_iters_[static_cast<size_t>(slot)];
  // TSolver::materialize: zero list, device columns, JDHS/JDTM of the last SWSTPC, then the ADDDIS columns
  if (iters >= 1)
    for (int32_t z : t.zero_cols) std::memset(col(z), 0, np * 4);
  const int32_t jcol[kNumCols] = {t.jhs, t.jubot, t.jpbot, t.jqb, t.jursel, t.jbiph};
  for (int32_t c = 0; c < kNumCols; ++c) std::memcpy(col(jcol[c]), cols.data() + static_cast<size_t>(c) * np, np * 4);
  if (iters >= 1) {
    const TConv& cv = conv_[static_cast<size_t>(slot)];
    for (size_t k = 0; k < np; ++k)
      if (visited_[k]) {
        col(t.jdhs)[k] = cv.delhs[k];
        col(t.jdtm)[k] = cv.deltm[k];
      }
    for (int32_t x = 0; x < plan_.cp.nx; ++x)
      std::memcpy(col(ct_.xcol_j[static_cast<size_t>(x)]), xc.data() + static_cast<size_t>(x) * np, np * 4);
  }
  return true;
}

bool Engine::download_tables(int32_t g, std::vector<real>* dep2, std::vector<real>* kw, std::vector<real>* cg, std::vector<real>* s2,
                             std::vector<SbotEntry>* sbot, std::vector<TTaskState> ts[4], std::string* err) {
  if (!ex_) return fail(err, "not created");
  if (g < 0 || g >= cfg_.ngroups) return fail(err, "group out of range");
  const size_t np = static_cast<size_t>(plan_.np), tbl = np * static_cast<size_t>(plan_.msc);
  size_t ntot = 0;
  for (int s = 0; s < 4; ++s) ntot += static_cast<size_t>(plan_.ntasks[s]);
  dep2->resize(np);
  kw->resize(tbl);
  cg->resize(tbl);
  s2->resize(tbl);
  sbot->resize(plan_.ibot ? tbl : 0);
  std::vector<TTaskState> all(ntot);
  const int32_t set = group_set_.empty() ? g : group_set_[static_cast<size_t>(g)];
  if (!ex_->download_set(set, dep2->data(), kw->data(), cg->data(), s2->data(), plan_.ibot ? sbot->data() : nullptr, all.data(), err)) return false;
  size_t o = 0;
  for (int s = 0; s < 4; ++s) {
    ts[s].assign(all.begin() + static_cast<std::ptrdiff_t>(o), all.begin() + static_cast<std::ptrdiff_t>(o + static_cast<size_t>(plan_.ntasks[s])));
    o += static_cast<size_t>(plan_.ntasks[s]);
  }
  return true;
}

SwgRoiState Engine::roi_state() const {
  if (!ex_) {
    SwgRoiState s{};
    s.abi_version = SWG_ROI_ABI_VERSION;
    return s;
  }
  return ex_->views();
}
bool Engine::stream_wait(void* stream, std::string* err) { return ex_ ? ex_->stream_wait(stream, err) : fail(err, "not created"); }
bool Engine::reader_fence(void* stream, std::string* err) { return ex_ ? ex_->reader_fence(stream, err) : fail(err, "not created"); }
bool Engine::synchronize(std::string* err) { return ex_ ? ex_->synchronize(err) : fail(err, "not created"); }
BStats Engine::stats() const { return ex_ ? ex_->stats() : BStats{}; }

}  // namespace batch
}  // namespace swg
