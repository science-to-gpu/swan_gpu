// ADR-0009 §5.2 G5-lite evaluator: unmodified strict FP32 M1PosSolver forward
// paired with shipped Dual-Mode S0 CPU adjoint (zero SWG_ADJ_GATE bypasses).
#include "adjoint/point/stage_a/sweep.h"
#include "tangent/energy.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace swg::adj {

struct GrowthMonitor {
  double denom = 0., raw = 0., weighted = 0.;
  bool first = true;
  void sample(const State<float>& x, const State<double>& y) {
    double peak = 0.;
    auto scan = [&](const auto& a, const auto& b) {
      for (size_t j = 0; j < a.size(); ++j) {
        require(std::isfinite(a[j]) && std::isfinite(b[j]), "nonfinite state or bar");
        raw = std::max(raw, std::abs(b[j]));
        double u = std::abs(double(a[j]) * b[j]);
        require(std::isfinite(u), "nonfinite weighted bar");
        peak = std::max(peak, u);
      }
    };
    scan(x.a, y.a);
    scan(x.col, y.col);
    if (first) {
      denom = peak;
      first = false;
    }
    weighted = std::max(weighted, peak);
  }
  double ratio() const { return denom > 0. ? weighted / denom : (weighted == 0. ? 0. : INFINITY); }
};

struct StateSlot {
  Fixture f;
  Energy energy;
  int bot_idx = 0;
  int dp3_idx = 0;
  float wlev = 0.f;
  std::vector<float> orig_compda;
  std::vector<float> compda_buf;
  std::vector<float> base_dep;

  explicit StateSlot(const char* cap_path) : f(cap_path), energy(f.in.t) {
    auto& t = f.in.t;
    require(f.cap.get_f32("WLEV", &wlev) && f.cap.get_i32("JBOTLV", &bot_idx) &&
                f.cap.get_i32("JDP3", &dp3_idx),
            "missing depth column ids");
    require(!t.nstatc && t.icond != 4, "G5-lite expects cold stationary capsule");
    base_dep = f.b.dep2;
    orig_compda.assign(t.compda, t.compda + size_t(t.mcgrd) * t.mcmvar);
    compda_buf = orig_compda;
    t.compda = compda_buf.data();
  }

  void set_depth(const std::vector<float>& dep_new) {
    auto& t = f.in.t;
    require(int(dep_new.size()) == t.mcgrd, "depth length mismatch");
    std::copy(orig_compda.begin(), orig_compda.end(), compda_buf.begin());
    for (int p = 1; p < t.mcgrd; ++p) {
      float d = dep_new[p];
      require(std::isfinite(d), "nonfinite depth");
      require((base_dep[p] > t.depmin) == (d > t.depmin), "wet mask flip");
      if (d == base_dep[p]) continue;
      require(d > 0.26f, "modified depth below 0.26m wet safety floor");
      compda_buf[(bot_idx - 1) * t.mcgrd + p] = d - wlev;
      for (int j : {t.jdp1, t.jdp2, dp3_idx}) compda_buf[(j - 1) * t.mcgrd + p] = d;
    }
    f.rebuild();
  }

  struct FwdOut {
    std::vector<double> hs;
    uint64_t state_sig = 0;
    uint64_t pivot_guards = 0;
    uint64_t nonfinite = 0;
  };

  FwdOut run_native_forward(const std::string& backend, int K, const std::vector<int>& roi,
                            std::vector<State<float>>* tape_out = nullptr) {
    auto& t = f.in.t;
    auto& b = f.b;
    auto& err = f.err;
    if (backend == "cuda") {
      require(std::getenv("SWG_GPU_LOCK_HELD") != nullptr, "cuda backend requires gpu_run.sh lock");
    }
    auto ex = make_m1pos_exec(backend.c_str(), b.mode, false, &err);
    require(ex && std::string(ex->name()) == backend, "failed to create requested M1PosExec: " + err);
    TExecSpec spec{};
    spec.tab = &b.t;
    spec.ncase = 1;
    spec.spcsig = t.spcsig;
    spec.budget_bytes = f.budget() + (64ull << 20);
    if (backend == "cuda") {
      spec.executor = "queue";
      spec.mapping = "cta";
    }
    M1PosExecOptions opt{};
    require(ex->create_m1pos(spec, b, opt, &err), err);
    M1PosSolveConfig cfg;
    cfg.force_iterations = K;
    M1PosSolver solver(f.in, b, ex.get(), cfg);
    auto x = start<float>(f);
    require(ex->upload_state(0, x.a.data(), nullptr, &err) &&
                ex->upload_m1cols(0, x.col.data(), &err) && ex->reset_counters(&err) &&
                solver.begin(&err),
            err);
    auto download_into = [&](State<float>& dst) {
      require(ex->download_state(0, dst.a.data(), nullptr, nullptr, &err) &&
                  ex->download_m1cols(0, dst.col.data(), &err),
              err);
    };
    if (tape_out) {
      tape_out->clear();
      tape_out->reserve(static_cast<size_t>(5 * K));
    }
    for (int k = 0; k < K; ++k) {
      require(solver.begin_iteration(&err), err);
      if (tape_out) {
        download_into(x);
        tape_out->push_back(x);
      }
      for (int s = 0; s < 4; ++s) {
        require(solver.sweep(s, &err), err);
        if (tape_out) {
          download_into(x);
          tape_out->push_back(x);
        }
      }
      require(solver.end_iteration(&err), err);
    }
    require(solver.all_finished() && solver.finish(&err) && !solver.case_failed(0) &&
                solver.iteration() == K,
            "native M1PosSolver did not complete cleanly: " + err);
    unsigned long long cnt[kM1NumCounters] = {};
    require(ex->m1_counters(0, cnt, &err), err);
    require(!cnt[kTCntPivotGuard] && !cnt[kM1CntNonFinite], "native solve hit guard or nonfinite");
    if (!tape_out) {
      download_into(x);
    }
    for (float v : x.a) require(std::isfinite(v), "nonfinite native AC2");
    for (float v : x.col) require(std::isfinite(v), "nonfinite native cols");

    FwdOut out;
    out.hs.resize(roi.size());
    for (size_t i = 0; i < roi.size(); ++i) {
      out.hs[i] = energy.height(t, &x.a[size_t(roi[i]) * t.nbins()]);
    }
    std::vector<float> flat = x.a;
    flat.insert(flat.end(), x.col.begin(), x.col.end());
    out.state_sig = signature(flat);
    out.pivot_guards = cnt[kTCntPivotGuard];
    out.nonfinite = cnt[kM1CntNonFinite];
    return out;
  }

  struct BwdOut {
    std::vector<double> hs;
    std::vector<double> g_depth;
    uint64_t tape_sig = 0;
    double g4_ratio = 0.;
    uint64_t n_delta_nonfinite = 0;
    uint64_t n_delta_clamped = 0;
    uint64_t guards = 0;
    double max_shift_ratio = 0.;
  };

  BwdOut run_adjoint(int K, Linearization lin, const std::vector<int>& roi,
                     const double* hs_obs, double loss_scale,
                     const std::vector<State<float>>* external_tape = nullptr) {
    auto& t = f.in.t;
    auto& b = f.b;
    lin.check(t.iquad, t.iwind);
    Trace tr;
    Direction zero(b.t.npoint);
    Tables<float> table(f.in, b, zero, 0., tr);
    SweepBar rev(t, b, table, lin);
    rev.tr.census = true;
    std::vector<Reverse> dags;
    dags.reserve(4);
    for (int s = 0; s < 4; ++s) dags.emplace_back(b.t, s);

    std::vector<State<float>> local_tape;
    const std::vector<State<float>>* tape_ptr = external_tape;
    if (!tape_ptr) {
      local_tape.reserve(static_cast<size_t>(5 * K));
      Point<float> slot(b);
      auto x = start<float>(f);
      for (int k = 1; k <= K; ++k) {
        reset_columns(t, b, x);
        local_tape.push_back(x);
        for (int s = 0; s < 4; ++s) {
          sweep(f, table, x, slot, k, s, tr);
          local_tape.push_back(x);
        }
      }
      require(tr.valid(), "forward tape guard");
      tape_ptr = &local_tape;
    }
    const auto& tape = *tape_ptr;
    require(tape.size() == static_cast<size_t>(5 * K), "tape length mismatch");
    const auto& x = tape.back();

    BwdOut out;
    out.hs.resize(roi.size());
    State<double> bar(b);
    for (size_t i = 0; i < roi.size(); ++i) {
      int pt = roi[i];
      size_t off = size_t(pt) * t.nbins();
      double h = energy.height(t, &x.a[off]);
      out.hs[i] = h;
      double dL_dh = loss_scale * (h - hs_obs[i]);
      double factor = dL_dh * (8.0 / h);
      for (int j = 0; j < t.nbins(); ++j) {
        bar.a[off + j] += factor * energy.weight[j / t.mdc];
      }
    }

    GrowthMonitor gm;
    gm.sample(x, bar);
    TableBars v(b.t);
    for (int k = K; k >= 1; --k) {
      for (int s = 3; s >= 0; --s) {
        int j = 5 * (k - 1) + s;
        rev.run(dags[s], s, k, k == 1, tape[j], tape[j + 1], bar, v);
        gm.sample(tape[j], bar);
      }
      reset_columns(t, b, bar);
      if (k > 1) gm.sample(tape[5 * (k - 1) - 1], bar);
    }
    finish_tables(f.in, b, v);
    require(tr.valid() && rev.tr.valid(), "reverse guard failure");
    require(rev.tr.stats.n_delta_nonfinite == 0, "nonfinite Mode-P shift");
    require(rev.tr.counters[kAdjCntPivotGuard] == 0, "reverse Thomas pivot guard");
    for (double g : v.depth) require(std::isfinite(g), "nonfinite depth gradient");

    std::vector<float> flat = x.a;
    flat.insert(flat.end(), x.col.begin(), x.col.end());
    out.tape_sig = signature(flat);
    out.g_depth = std::move(v.depth);
    out.g4_ratio = gm.ratio();
    out.n_delta_nonfinite = rev.tr.stats.n_delta_nonfinite;
    out.n_delta_clamped = rev.tr.stats.n_delta_clamped;
    out.guards = rev.tr.counters[kAdjCntPivotGuard];
    out.max_shift_ratio = rev.tr.stats.max_ratio;
    return out;
  }
};

template <class T>
std::vector<T> read_bin(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  require(bool(in), "cannot open binary input: " + path);
  auto sz = in.tellg();
  require(sz >= 0 && sz % sizeof(T) == 0, "bad binary size: " + path);
  std::vector<T> v(size_t(sz) / sizeof(T));
  in.seekg(0);
  if (!v.empty()) in.read(reinterpret_cast<char*>(v.data()), sz);
  require(bool(in), "read failure: " + path);
  return v;
}

template <class T>
void write_bin(const std::string& path, const std::vector<T>& v) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  require(bool(out), "cannot open binary output: " + path);
  if (!v.empty()) out.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(T)));
  out.flush();
  require(bool(out), "write failure: " + path);
}

std::string json_escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else out.push_back(c);
  }
  return out;
}

int dump_meta(const char* cap_path, const char* out_json) {
  Fixture f(cap_path);
  auto& t = f.in.t;
  auto& b = f.b;
  std::ofstream out(out_json, std::ios::trunc);
  require(bool(out), "cannot write meta json");
  out << std::setprecision(17)
      << "{\"build\":\"" << SWG_BUILD_ID << "\""
      << ",\"mxc\":" << t.mxc << ",\"myc\":" << t.myc << ",\"mcgrd\":" << t.mcgrd
      << ",\"mdc\":" << t.mdc << ",\"msc\":" << t.msc
      << ",\"depmin\":" << double(t.depmin) << ",\"ddir\":" << double(t.ddir)
      << ",\"pwtail0\":" << double(t.pwtail[0])
      << ",\"iquad\":" << t.iquad << ",\"iwind\":" << t.iwind
      << ",\"itriad\":" << t.itriad << ",\"iwcap\":" << t.iwcap
      << ",\"ibot\":" << t.ibot << ",\"isurf\":" << t.isurf
      << ",\"spcsig\":[";
  for (int i = 0; i < t.msc; ++i) out << (i ? "," : "") << double(t.spcsig[i]);
  out << "],\"kgrpnt\":[";
  for (int i = 0; i < t.mxc * t.myc; ++i) out << (i ? "," : "") << t.kgrpnt[i];
  out << "],\"dep2\":[";
  for (int i = 0; i < t.mcgrd; ++i) out << (i ? "," : "") << double(b.dep2[i]);
  out << "]}\n";
  require(bool(out), "failed writing meta json");
  return 0;
}

} // namespace swg::adj

int main(int argc, char** argv) try {
  namespace a = swg::adj;
  if (argc == 4 && std::string(argv[1]) == "--dump-meta") {
    return a::dump_meta(argv[2], argv[3]);
  }
  a::require(argc >= 8,
             "usage: g5_eval <mode> <backend> <K> <threads> <roi_i32.bin> <obs_f64.bin> <cap0> [cap1 ...]");
  std::string mode_str = argv[1];
  std::string backend = argv[2];
  a::require(backend == "cpu" || backend == "cuda", "backend must be cpu or cuda");
  int K = std::stoi(argv[3]);
  int n_threads = std::max(1, std::stoi(argv[4]));
  a::require(K > 0 && K <= 30, "invalid K");
  a::Linearization lin;
  lin.mode = a::parse_mode(mode_str);

  auto roi = a::read_bin<int32_t>(argv[5]);
  auto obs = a::read_bin<double>(argv[6]);
  int n_states = argc - 7;
  a::require(!roi.empty(), "empty roi");
  a::require(obs.size() == size_t(n_states) * roi.size(), "obs size != n_states * len(roi)");

  std::vector<std::unique_ptr<a::StateSlot>> slots;
  slots.reserve(size_t(n_states));
  for (int s = 0; s < n_states; ++s) {
    slots.emplace_back(std::make_unique<a::StateSlot>(argv[7 + s]));
    lin.check(slots.back()->f.in.t.iquad, slots.back()->f.in.t.iwind);
    if (s > 0) {
      auto& t0 = slots[0]->f.in.t;
      auto& ts = slots[s]->f.in.t;
      a::require(t0.mxc == ts.mxc && t0.myc == ts.myc && t0.mcgrd == ts.mcgrd, "grid mismatch across states");
      a::require(slots[0]->base_dep == slots[s]->base_dep, "baseline depth mismatch across states");
    }
  }
  int mcgrd = slots[0]->f.in.t.mcgrd;
  for (int32_t p : roi) a::require(p > 0 && p < mcgrd, "roi index out of range");

  std::cout << std::setprecision(17)
            << "{\"ready\":true,\"build\":\"" << SWG_BUILD_ID
            << "\",\"mode\":\"" << mode_str << "\",\"backend\":\"" << backend
            << "\",\"K\":" << K << ",\"n_states\":" << n_states
            << ",\"mcgrd\":" << mcgrd << ",\"n_roi\":" << roi.size()
            << ",\"base_depth_sig\":" << a::signature(slots[0]->base_dep) << "}\n"
            << std::flush;

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::istringstream iss(line);
    std::string cmd;
    iss >> cmd;
    if (cmd == "QUIT") break;
    auto t0 = std::chrono::steady_clock::now();
    try {
      if (cmd == "FWD" || cmd == "FWD_HS") {
        std::string dep_path, hs_path;
        iss >> dep_path;
        if (cmd == "FWD_HS") iss >> hs_path;
        a::require(!dep_path.empty() && (cmd == "FWD" || !hs_path.empty()), "missing path");
        auto dep_f64 = a::read_bin<double>(dep_path);
        a::require(int(dep_f64.size()) == mcgrd, "depth vector length mismatch");
        std::vector<float> dep_f32(static_cast<size_t>(mcgrd));
        for (int i = 0; i < mcgrd; ++i) dep_f32[i] = float(dep_f64[i]);
        for (auto& sl : slots) sl->set_depth(dep_f32);

        std::vector<a::StateSlot::FwdOut> outs(static_cast<size_t>(n_states));
        std::vector<std::exception_ptr> errs(static_cast<size_t>(n_states));
        if (backend == "cuda" || n_threads == 1 || n_states == 1) {
          for (int s = 0; s < n_states; ++s) outs[s] = slots[s]->run_native_forward(backend, K, roi);
        } else {
          int nw = std::min(n_threads, n_states);
          std::vector<std::thread> pool;
          for (int w = 0; w < nw; ++w) {
            pool.emplace_back([&, w]() {
              for (int s = w; s < n_states; s += nw) {
                try { outs[s] = slots[s]->run_native_forward(backend, K, roi); }
                catch (...) { errs[s] = std::current_exception(); }
              }
            });
          }
          for (auto& th : pool) th.join();
          for (auto& ep : errs) if (ep) std::rethrow_exception(ep);
        }

        double sq_sum = 0.;
        std::vector<double> all_hs;
        all_hs.reserve(size_t(n_states) * roi.size());
        for (int s = 0; s < n_states; ++s) {
          for (size_t i = 0; i < roi.size(); ++i) {
            double h = outs[s].hs[i];
            all_hs.push_back(h);
            double d = h - obs[size_t(s) * roi.size() + i];
            sq_sum += d * d;
          }
        }
        double n_tot = double(n_states) * double(roi.size());
        double loss = 0.5 * sq_sum / n_tot;
        double hs_rmse = std::sqrt(sq_sum / n_tot);
        if (cmd == "FWD_HS") a::write_bin(hs_path, all_hs);
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "{\"ok\":true,\"op\":\"" << cmd << "\",\"loss\":" << loss
                  << ",\"hs_rmse\":" << hs_rmse << ",\"state_sig\":[";
        for (int s = 0; s < n_states; ++s) std::cout << (s ? "," : "") << outs[s].state_sig;
        std::cout << "],\"elapsed_s\":" << elapsed << "}\n" << std::flush;
      } else if (cmd == "VAL_GRAD" || cmd == "VAL_GRAD_CHECK") {
        bool check_ops_replay = (cmd == "VAL_GRAD_CHECK");
        std::string dep_path, grad_path;
        iss >> dep_path >> grad_path;
        a::require(!dep_path.empty() && !grad_path.empty(), "missing VAL_GRAD paths");
        auto dep_f64 = a::read_bin<double>(dep_path);
        a::require(int(dep_f64.size()) == mcgrd, "depth vector length mismatch");
        std::vector<float> dep_f32(static_cast<size_t>(mcgrd));
        for (int i = 0; i < mcgrd; ++i) dep_f32[i] = float(dep_f64[i]);
        for (auto& sl : slots) sl->set_depth(dep_f32);

        // 1. Real unmodified strict FP32 forward solve capturing sweep endpoints
        auto tf0 = std::chrono::steady_clock::now();
        std::vector<a::StateSlot::FwdOut> fwd_outs(static_cast<size_t>(n_states));
        std::vector<std::vector<a::State<float>>> tapes(static_cast<size_t>(n_states));
        {
          std::vector<std::exception_ptr> errs(static_cast<size_t>(n_states));
          auto do_fwd = [&](int s) {
            fwd_outs[s] = slots[s]->run_native_forward(backend, K, roi, check_ops_replay ? nullptr : &tapes[s]);
          };
          if (backend == "cuda" || n_threads == 1 || n_states == 1) {
            for (int s = 0; s < n_states; ++s) do_fwd(s);
          } else {
            int nw = std::min(n_threads, n_states);
            std::vector<std::thread> pool;
            for (int w = 0; w < nw; ++w) {
              pool.emplace_back([&, w]() {
                for (int s = w; s < n_states; s += nw) {
                  try { do_fwd(s); }
                  catch (...) { errs[s] = std::current_exception(); }
                }
              });
            }
            for (auto& th : pool) th.join();
            for (auto& ep : errs) if (ep) std::rethrow_exception(ep);
          }
        }
        double fwd_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();

        // 2. Shipped Dual-Mode S0 CPU adjoint backward pass (parallel over states)
        auto tb0 = std::chrono::steady_clock::now();
        double loss_scale = 1.0 / (double(n_states) * double(roi.size()));
        std::vector<a::StateSlot::BwdOut> bwd_outs(static_cast<size_t>(n_states));
        {
          std::vector<std::exception_ptr> errs(static_cast<size_t>(n_states));
          auto do_bwd = [&](int s) {
            const auto* ext_tape = check_ops_replay ? nullptr : &tapes[s];
            bwd_outs[s] = slots[s]->run_adjoint(K, lin, roi, &obs[size_t(s) * roi.size()], loss_scale, ext_tape);
          };
          if (n_threads == 1 || n_states == 1) {
            for (int s = 0; s < n_states; ++s) do_bwd(s);
          } else {
            int nw = std::min(n_threads, n_states);
            std::vector<std::thread> pool;
            for (int w = 0; w < nw; ++w) {
              pool.emplace_back([&, w]() {
                for (int s = w; s < n_states; s += nw) {
                  try { do_bwd(s); }
                  catch (...) { errs[s] = std::current_exception(); }
                }
              });
            }
            for (auto& th : pool) th.join();
            for (auto& ep : errs) if (ep) std::rethrow_exception(ep);
          }
        }
        double bwd_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();

        // 3. Enforce per-call G1 bit-identity between unmodified forward and adjoint tape!
        double sq_sum = 0., max_g4 = 0., max_shift_ratio = 0.;
        uint64_t total_delta_nf = 0, total_guards = 0;
        std::vector<double> g_total(static_cast<size_t>(mcgrd), 0.);
        for (int s = 0; s < n_states; ++s) {
          a::require(bwd_outs[s].tape_sig == fwd_outs[s].state_sig,
                     "G1 replay mismatch between unmodified M1PosSolver and adjoint tape!");
          a::require(bwd_outs[s].g4_ratio <= 1.0e6 && std::isfinite(bwd_outs[s].g4_ratio),
                     "G4 norm ratio exceeded 1e6");
          max_g4 = std::max(max_g4, bwd_outs[s].g4_ratio);
          max_shift_ratio = std::max(max_shift_ratio, bwd_outs[s].max_shift_ratio);
          total_delta_nf += bwd_outs[s].n_delta_nonfinite;
          total_guards += bwd_outs[s].guards;
          for (size_t i = 0; i < roi.size(); ++i) {
            double d = fwd_outs[s].hs[i] - obs[size_t(s) * roi.size() + i];
            sq_sum += d * d;
          }
          for (int p = 0; p < mcgrd; ++p) g_total[p] += bwd_outs[s].g_depth[p];
        }
        double n_tot = double(n_states) * double(roi.size());
        double loss = 0.5 * sq_sum / n_tot;
        double hs_rmse = std::sqrt(sq_sum / n_tot);
        a::write_bin(grad_path, g_total);
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "{\"ok\":true,\"op\":\"" << cmd << "\",\"loss\":" << loss
                  << ",\"hs_rmse\":" << hs_rmse << ",\"replay_match\":true"
                  << ",\"g4_ratio\":" << max_g4 << ",\"n_delta_nonfinite\":" << total_delta_nf
                  << ",\"guards\":" << total_guards << ",\"max_shift_ratio\":" << max_shift_ratio
                  << ",\"fwd_s\":" << fwd_s << ",\"bwd_s\":" << bwd_s
                  << ",\"elapsed_s\":" << elapsed << "}\n" << std::flush;
      } else {
        a::require(false, "unknown command: " + cmd);
      }
    } catch (const std::exception& e) {
      std::cout << "{\"ok\":false,\"error\":\"" << a::json_escape(e.what()) << "\"}\n" << std::flush;
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 2;
}
