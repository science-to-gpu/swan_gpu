// batch_tool -- oracle driver of the inverse-batch engine (lane m2-inverse-engine; run by scripts/gate_m2_inverse.sh).
//
//   batch_tool --capsule <base.swgc> --plan <plan.json> --out <result.json> [--backend cpu|cuda] [--capacity B]
//              [--groups G] [--executor levels] [--mutant m] [--wlev w] [--repeat n]
//
// plan.json:
//   {"groups": [{"g": 0, "bot": "<IDLA-3 bottom file or null>", "wlev": 0, "psurf1": 1.0, "psurf2": 0.73,
//                "cfjon": 0.038, "device": false}, ...],
//    "steps": [{"op": "assign", "slots": [..], "groups": [..]},
//              {"op": "init", "slots": [..], "mode": "cold|warm|reset", "src": [..]},
//              {"op": "boundary", "slot": s, "capsule": "<capsule whose entry boundary rows are ingested>"},
//              {"op": "solve", "slots": [..]},
//              {"op": "compare", "slot": s, "hot": "<oracle hotfile>", "roi": "<out .bin or null>"}]}
// Every group update, solve and comparison is reported in the result JSON (no verdict here: the gate scores it).
// compare: AC2 of the slot vs the oracle's unformatted hotfile word by word; roi: all 12 swg_roi quantities of
// every grid node extracted from the engine's zero-copy views (cpu or cuda plan as the backend), written as raw
// float32 [MYC*MXC][12] (the gate compares them with SWAN's BLOCK .mat bitwise).
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "batch/batch_engine.h"
#include "nest/json.h"
#include "nest/nest_handoff.h"
#include "roi/roi_capi.h"

using swg::nest::JVal;

namespace {

[[noreturn]] void die(const std::string& m) {
  std::fprintf(stderr, "[batch_tool] FAIL %s\n", m.c_str());
  std::exit(2);
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::string num(double v) {
  char b[64];
  std::snprintf(b, sizeof b, "%.9g", v);
  return b;
}

std::string read_text(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) die("cannot read " + p);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// IDLA 3 bottom file (FREE format): MXC*MYC values, x fastest, starting south; parsed with strtof (gfortran
// list-directed REAL input is correctly rounded as well)
std::vector<float> read_bot(const std::string& p, size_t n) {
  const std::string t = read_text(p);
  std::vector<float> v;
  v.reserve(n);
  const char* s = t.c_str();
  char* e = nullptr;
  while (*s) {
    while (*s == ' ' || *s == '\n' || *s == '\r' || *s == '\t' || *s == ',') ++s;
    if (!*s) break;
    const float x = std::strtof(s, &e);
    if (e == s) die("bad number in " + p);
    v.push_back(x);
    s = e;
  }
  if (v.size() != n) die(p + ": " + std::to_string(v.size()) + " values, the grid has " + std::to_string(n));
  return v;
}

std::vector<int32_t> ints(const JVal* a, const char* what) {
  if (!a || a->t != JVal::kArr) die(std::string("plan: missing array ") + what);
  std::vector<int32_t> v;
  for (const JVal& x : a->a) v.push_back(static_cast<int32_t>(x.n));
  return v;
}

double numv(const JVal& o, const char* k, double def) {
  const JVal* v = o.get(k);
  return v && v->t == JVal::kNum ? v->n : def;
}

}  // namespace

int main(int argc, char** argv) {
  std::string capsule, plan_path, out_path, backend = "cpu", executor = "levels";
  int32_t capacity = 1, groups = 1, mutant = 0, repeat = 1;
  float wlev = 0.f;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) die("missing value for " + a);
      return argv[++i];
    };
    if (a == "--capsule") capsule = next();
    else if (a == "--plan") plan_path = next();
    else if (a == "--out") out_path = next();
    else if (a == "--backend") backend = next();
    else if (a == "--executor") executor = next();
    else if (a == "--capacity") capacity = std::atoi(next().c_str());
    else if (a == "--groups") groups = std::atoi(next().c_str());
    else if (a == "--mutant") mutant = std::atoi(next().c_str());
    else if (a == "--repeat") repeat = std::atoi(next().c_str());
    else if (a == "--wlev") wlev = std::strtof(next().c_str(), nullptr);
    else die("unknown option " + a);
  }
  if (capsule.empty() || plan_path.empty() || out_path.empty()) die("usage: --capsule --plan --out required");
  JVal plan;
  const std::string perr = swg::nest::parse_json(read_text(plan_path), &plan, 8u << 20, 32);
  if (!perr.empty()) die("plan: " + perr);

  swg::batch::EngineConfig cfg;
  cfg.backend = backend;
  cfg.capacity = capacity;
  cfg.ngroups = groups;
  cfg.executor = executor;
  cfg.mutant = mutant;
  cfg.wlev = wlev;
  swg::batch::Engine eng;
  std::string err;
  const double t0 = now();
  if (!eng.create(capsule, cfg, &err)) die("create: " + err);
  const double t_create = now() - t0;
  const swg::TInput& t = eng.input().t;
  const size_t nodes = static_cast<size_t>(t.mxc) * static_cast<size_t>(t.myc);
  std::string j = "{\"backend\":\"" + backend + "\",\"executor\":\"" + executor + "\",\"capacity\":" + std::to_string(capacity) + ",\"groups\":" +
                  std::to_string(groups) + ",\"mutant\":" + std::to_string(mutant) + ",\"create_seconds\":" + num(t_create) + ",\"self_check_seconds\":" +
                  num(eng.self_check_seconds()) + ",\"plan\":" + eng.build_report();

  // ---- groups
  j += ",\"updates\":[";
  const JVal* gl = plan.get("groups");
  bool first = true;
  void* dbot = nullptr;
  if (gl && gl->t == JVal::kArr) {
    for (const JVal& g : gl->a) {
      const int32_t gi = static_cast<int32_t>(numv(g, "g", 0));
      swg::batch::GroupParams gp = eng.group_params(gi < groups && gi >= 0 ? gi : 0);
      gp.wlev = static_cast<float>(numv(g, "wlev", gp.wlev));
      gp.psurf1 = static_cast<float>(numv(g, "psurf1", gp.psurf1));
      gp.psurf2 = static_cast<float>(numv(g, "psurf2", gp.psurf2));
      gp.cfjon = static_cast<float>(numv(g, "cfjon", gp.cfjon));
      const JVal* bp = g.get("bot");
      std::vector<float> bot;
      if (bp && bp->t == JVal::kStr) bot = read_bot(bp->s, nodes);
      const JVal* dv = g.get("device");
      const bool device = dv && dv->t == JVal::kBool && dv->b;
      const float* src = bot.empty() ? nullptr : bot.data();
      if (device && src) {
        if (!dbot && swg_roi_dev_alloc(static_cast<int64_t>(nodes * 4), &dbot) != SWG_ROI_OK) die("device BOTLEV allocation");
        if (swg_roi_dev_copy(dbot, src, static_cast<int64_t>(nodes * 4), SWG_ROI_COPY_H2D) != SWG_ROI_OK) die("device BOTLEV copy");
        src = static_cast<const float*>(dbot);
      }
      swg::batch::UpdateReport r;
      if (!eng.update_group(gi, src, 0, device && src, gp, &r, &err)) die("update group " + std::to_string(gi) + ": " + err);
      j += std::string(first ? "" : ",") + "{\"g\":" + std::to_string(gi) + ",\"accepted\":" + (r.accepted ? "true" : "false") + ",\"why\":" +
           swg::nest::json_quote(r.why) + ",\"set\":" + std::to_string(r.set) + ",\"device\":" + (device ? "true" : "false") + ",\"seconds\":" +
           num(r.seconds) + ",\"bnd_dry\":" + std::to_string(r.bnd_dry) + ",\"counters\":{";
      for (int32_t c = 0; c < swg::batch::kBNumCounters; ++c)
        j += std::string(c ? ",\"" : "\"") + swg::batch::bathy_counter_name(c) + "\":" + std::to_string(r.cnt[c]);
      j += "}}";
      first = false;
    }
  }
  j += "]";
  if (dbot) swg_roi_dev_free(dbot);

  // ROI plan over every node and every quantity (backend of the engine)
  SwgRoiPlan* roi = nullptr;
  SwgRoiSwanParams prm;
  swg_roi_default_params(&prm);
  std::vector<float> dir6(t.spcdir, t.spcdir + static_cast<size_t>(t.mdc) * 6);
  std::vector<int32_t> roi_nodes(nodes);
  for (size_t n = 0; n < nodes; ++n) roi_nodes[n] = static_cast<int32_t>(n);
  std::vector<int32_t> qty(SWG_ROI_NQTY);
  for (int32_t q = 0; q < SWG_ROI_NQTY; ++q) qty[static_cast<size_t>(q)] = q;
  auto make_roi = [&]() {
    if (roi) return;
    SwgRoiGrid g{SWG_ROI_ABI_VERSION, t.mxc, t.myc, t.mcgrd, t.mdc, t.msc, t.kgrpnt, t.spcsig, dir6.data()};
    SwgRoiSwanParams& p = prm;
    p.ddir = t.ddir;
    p.frintf = t.frintf;
    p.frinth = std::sqrt(std::exp(t.frintf));
    p.pwtail1 = t.pwtail[0];
    p.pi = t.pi;
    p.depmin = t.depmin;
    p.grav = t.grav;
    SwgRoiSelection s{SWG_ROI_ABI_VERSION, capacity, static_cast<int32_t>(nodes), roi_nodes.data(), SWG_ROI_NQTY, qty.data(), 0, nullptr,
                      SWG_ROI_LAYOUT_DIR_FAST, 1, 0};
    const int32_t st = swg_roi_plan_create(backend == "cuda" ? SWG_ROI_BACKEND_CUDA : SWG_ROI_BACKEND_CPU, &g, &p, &s, &roi);
    if (st != SWG_ROI_OK) die(std::string("roi plan: ") + swg_roi_last_error(nullptr));
  };

  // ---- steps
  j += ",\"steps\":[";
  first = true;
  const JVal* sl = plan.get("steps");
  if (!sl || sl->t != JVal::kArr) die("plan: missing steps");
  for (const JVal& s : sl->a) {
    const JVal* opv = s.get("op");
    if (!opv || opv->t != JVal::kStr) die("plan: step without op");
    const std::string op = opv->s;
    j += first ? "{" : ",{";
    first = false;
    j += "\"op\":\"" + op + "\"";
    if (op == "assign") {
      const std::vector<int32_t> a = ints(s.get("slots"), "slots"), g = ints(s.get("groups"), "groups");
      if (a.size() != g.size()) die("assign: sizes differ");
      if (!eng.assign(a.data(), g.data(), static_cast<int32_t>(a.size()), &err)) die("assign: " + err);
    } else if (op == "init") {
      const std::vector<int32_t> a = ints(s.get("slots"), "slots");
      const std::string m = s.get("mode") && s.get("mode")->t == JVal::kStr ? s.get("mode")->s : "cold";
      const int32_t mode = m == "cold" ? swg::batch::kInitCold : (m == "warm" ? swg::batch::kInitWarm : swg::batch::kInitResetFrom);
      std::vector<int32_t> src;
      if (mode == swg::batch::kInitResetFrom) src = ints(s.get("src"), "src");
      if (!eng.init(a.data(), static_cast<int32_t>(a.size()), mode, src.empty() ? nullptr : src.data(), &err)) die("init: " + err);
      j += ",\"mode\":\"" + m + "\"";
    } else if (op == "boundary") {
      const int32_t slot = static_cast<int32_t>(numv(s, "slot", -1));
      const JVal* cp = s.get("capsule");
      if (!cp || cp->t != JVal::kStr) die("boundary: capsule required");
      swg::Capsule c;
      if (!c.load(cp->s, &err)) die("boundary capsule: " + err);
      uint64_t n = 0;
      const float* a2 = c.f32_array("AC2", &n);
      if (!a2 || n != static_cast<uint64_t>(t.mcgrd) * static_cast<uint64_t>(t.nbins())) die("boundary capsule: AC2 shape");
      // the ingestion path: a SwgNestBndDesc of the boundary rows at their grid points (src/nest boundary arrays)
      const swg::batch::BPlan& p = eng.plan();
      const size_t nb = static_cast<size_t>(p.nb);
      std::vector<float> spectra(p.bnd_k.size() * nb), xp(p.bnd_k.size()), yp(p.bnd_k.size()), dir1(static_cast<size_t>(t.mdc));
      for (size_t i = 0; i < p.bnd_k.size(); ++i) {
        std::memcpy(&spectra[i * nb], a2 + static_cast<size_t>(p.bnd_k[i]) * nb, nb * 4);
        xp[i] = t.xcgrid[p.knode[static_cast<size_t>(p.bnd_k[i])]];
        yp[i] = t.ycgrid[p.knode[static_cast<size_t>(p.bnd_k[i])]];
      }
      for (int32_t id = 0; id < t.mdc; ++id) dir1[static_cast<size_t>(id)] = t.spcdir[id];
      SwgNestBndDesc d{SWG_ROI_ABI_VERSION, static_cast<int32_t>(p.bnd_k.size()), t.mdc, t.msc, SWG_ROI_LAYOUT_DIR_FAST, 0, spectra.data(), xp.data(),
                       yp.data(), t.spcsig, dir1.data(), 0.0};
      if (!eng.set_boundary(slot, &d, &err)) die("boundary: " + err);
      j += ",\"slot\":" + std::to_string(slot) + ",\"rows\":" + std::to_string(p.bnd_k.size());
    } else if (op == "tables") {
      // update_bathymetry vs SWAN: the group's tables against the cold capsule of the same deck
      const int32_t gi = static_cast<int32_t>(numv(s, "g", -1));
      const JVal* cp = s.get("capsule");
      if (!cp || cp->t != JVal::kStr) die("tables: capsule required");
      swg::batch::Engine::TableDiff d;
      if (!eng.compare_group_tables(gi, cp->s, &d, &err)) die("tables: " + err);
      j += ",\"g\":" + std::to_string(gi) + ",\"capsule\":" + swg::nest::json_quote(cp->s) + ",\"compared\":" + std::to_string(d.compared) +
           ",\"dep2\":" + std::to_string(d.dep2) + ",\"wet\":" + std::to_string(d.wet) + ",\"kwave\":" + std::to_string(d.kwave) + ",\"cgo\":" +
           std::to_string(d.cgo) + ",\"sinh2\":" + std::to_string(d.sinh2) + ",\"sbot\":" + std::to_string(d.sbot) + ",\"task_state\":" +
           std::to_string(d.task_state) + ",\"sbot_on\":" + std::to_string(d.sbot_on) + ",\"dry_tasks\":" + std::to_string(d.dry_tasks);
    } else if (op == "solve") {
      const std::vector<int32_t> a = ints(s.get("slots"), "slots");
      std::vector<swg::batch::Receipt> rc(a.size());
      std::vector<double> secs;
      for (int32_t r = 0; r < std::max(1, repeat); ++r) {
        if (r > 0) {
          // timing repeats re-run the same solve from the same initial state (warm repeats: reset to the same mode)
          std::vector<int32_t> cold;
          for (size_t i = 0; i < a.size(); ++i) cold.push_back(a[i]);
          if (!eng.init(cold.data(), static_cast<int32_t>(cold.size()), swg::batch::kInitCold, nullptr, &err)) die("repeat init: " + err);
        }
        const double ts = now();
        if (!eng.solve(a.data(), static_cast<int32_t>(a.size()), rc.data(), &err)) die("solve: " + err);
        if (!eng.synchronize(&err)) die("sync: " + err);
        secs.push_back(now() - ts);
      }
      j += ",\"seconds\":[";
      for (size_t i = 0; i < secs.size(); ++i) j += (i ? "," : "") + num(secs[i]);
      j += "],\"receipts\":[";
      for (size_t i = 0; i < rc.size(); ++i) {
        const swg::batch::Receipt& r = rc[i];
        j += std::string(i ? "," : "") + "{\"slot\":" + std::to_string(r.slot) + ",\"group\":" + std::to_string(r.group) + ",\"status\":" +
             std::to_string(r.status) + ",\"init_mode\":" + std::to_string(r.init_mode) + ",\"icond\":" + std::to_string(r.icond) + ",\"iterations\":" +
             std::to_string(r.iterations) + ",\"wet_points\":" + std::to_string(r.wet_points) + ",\"accur_last\":" + num(r.accur_last) +
             ",\"intgrl_underflow\":" + std::to_string(r.intgrl_underflow) + ",\"max_dhs\":" + num(r.max_dhs) + ",\"max_dtm\":" + num(r.max_dtm) + ",\"why\":" + swg::nest::json_quote(r.why) + ",\"accur\":[";
        const auto& lg = eng.log(r.slot);
        for (size_t k = 0; k < lg.size(); ++k) {
          char b[32];
          std::snprintf(b, sizeof b, "%.2f", static_cast<double>(lg[k].accur));
          j += (k ? "," : "") + std::string(b);
        }
        j += "]}";
      }
      j += "]";
    } else if (op == "compare") {
      const int32_t slot = static_cast<int32_t>(numv(s, "slot", -1));
      j += ",\"slot\":" + std::to_string(slot);
      const size_t nb = static_cast<size_t>(t.nbins()), np = static_cast<size_t>(t.mcgrd);
      std::vector<float> ac2(np * nb);
      if (!eng.download(slot, ac2.data(), nullptr, &err)) die("download: " + err);
      const JVal* hp = s.get("hot");
      if (hp && hp->t == JVal::kStr) {
        swg::nest::HotFile hf;
        const std::string e = swg::nest::read_hotfile(hp->s, t.mcgrd, &hf);
        if (!e.empty()) die("hotfile: " + e);
        int64_t mism = 0, rows = 0, first_k = -1;
        for (size_t k = 0; k < np; ++k) {
          int64_t m = 0;
          for (size_t i = 0; i < nb; ++i) m += std::memcmp(&ac2[k * nb + i], &hf.ac2[k * nb + i], 4) != 0;
          if (m) {
            ++rows;
            if (first_k < 0) first_k = static_cast<int64_t>(k) + 1;
          }
          mism += m;
        }
        j += ",\"hot\":" + swg::nest::json_quote(hp->s) + ",\"ac2_words\":" + std::to_string(np * nb) + ",\"ac2_mismatch\":" + std::to_string(mism) +
             ",\"rows_mismatch\":" + std::to_string(rows) + ",\"first_k\":" + std::to_string(first_k);
      }
      const JVal* rp = s.get("roi");
      if (rp && rp->t == JVal::kStr) {
        make_roi();
        SwgRoiState st = eng.roi_state();
        SwgRoiOutputs dev{};
        if (swg_roi_plan_outputs(roi, &dev) != SWG_ROI_OK) die("roi outputs");
        if (!eng.stream_wait(nullptr, &err)) die(err);
        if (swg_roi_extract(roi, &st, &slot, 1, &dev, nullptr) != SWG_ROI_OK) die(std::string("roi extract: ") + swg_roi_last_error(roi));
        std::vector<float> vals(nodes * SWG_ROI_NQTY);
        std::vector<uint8_t> wet(nodes);
        SwgRoiOutputs host{vals.data(), wet.data(), nullptr, nullptr};
        if (swg_roi_download(roi, nullptr, 1, &host, nullptr) != SWG_ROI_OK) die("roi download");
        std::FILE* f = std::fopen(rp->s.c_str(), "wb");
        if (!f || std::fwrite(vals.data(), 4, vals.size(), f) != vals.size() || std::fclose(f) != 0) die("cannot write " + rp->s);
        int64_t nwet = 0;
        for (uint8_t w : wet) nwet += w;
        j += ",\"roi\":" + swg::nest::json_quote(rp->s) + ",\"roi_values\":" + std::to_string(vals.size()) + ",\"roi_wet\":" + std::to_string(nwet) +
             ",\"ovexcv\":[";
        for (int32_t q = 0; q < SWG_ROI_NQTY; ++q) j += (q ? "," : "") + num(prm.ovexcv[q]);
        j += "]";
      }
    } else {
      die("plan: unknown op " + op);
    }
    j += "}";
  }
  j += "]";
  if (roi) swg_roi_plan_destroy(roi);
  const swg::batch::BStats bs = eng.stats();
  j += ",\"stats\":{\"device\":" + swg::nest::json_quote(bs.device) + ",\"arena_bytes\":" + std::to_string(bs.arena_bytes) + ",\"arena_allocations\":" +
       std::to_string(bs.arena_allocations) + ",\"launches\":" + std::to_string(bs.launches) + ",\"aux_launches\":" + std::to_string(bs.aux_launches) +
       ",\"h2d\":" + std::to_string(bs.h2d) + ",\"h2d_bytes\":" + std::to_string(bs.h2d_bytes) + ",\"d2h\":" + std::to_string(bs.d2h) + ",\"d2h_bytes\":" +
       std::to_string(bs.d2h_bytes) + ",\"d2d\":" + std::to_string(bs.d2d) + ",\"d2d_bytes\":" + std::to_string(bs.d2d_bytes) + "}}";
  std::FILE* f = std::fopen(out_path.c_str(), "w");
  if (!f || std::fputs(j.c_str(), f) < 0 || std::fclose(f) != 0) die("cannot write " + out_path);
  return 0;
}
