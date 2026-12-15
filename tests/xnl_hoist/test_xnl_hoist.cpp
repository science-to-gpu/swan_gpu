// ADR-0008 Pre-Sweep XNL Hoisting & M1-POS FILNL3 Fast Path Test Harness (Lane xnl-hoist-wire).
//
// Modes:
//   --unit                        : swg_xnl_mode.h parser + silent-fast mutant + xnl_hoist_input prep
//                                   + S2/M1-POS fail-closed refusal matrix (both strict & prod profiles!)
//   --s2-capsule <cap1[,cap2..]>  : S2 hoisted + shadow comparator + bit-identity vs pinned bbd80445 .hot
//                                   + 3-seed permutations + custom XnlHoistEvalFn hook + 4 crown mutants
//   --m1pos-capsule <cap>         : M1-POS kSmemMemnl4 B=1 & B=4/8 mixed batch (active_cases[], G=B)
//                                   + bit-identity vs pinned bbd80445 .hot + VRAM admission refusal
//                                   + custom M1PosXnlEvalFn hook + crown mutants
//
// Compile defines:
//   SWG_XNL_HOIST_TEST_MUTANTS (0 or 1)
//   SWG_XNL_HOIST_TEST_PROD    (0 or 1)
//   SWG_XNL_HOIST_NO_S2        (0 or 1; 1 for prod build where swgs2 is strict-only)
//   SWG_XNL_HOIST_HAS_CUDA     (0 or 1)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "abi/gate.h"
#include "abi/swg_xnl_mode.h"
#include "capsule/capsule.h"
#include "point/m1pos_case.h"
#include "point/m1pos_exec.h"
#include "point/m1pos_solve.h"
#include "point/m1pos_xnl_contract.h"
#include "point/swgsp.h"
#include "phys/xnl/xnl_2ring_adapter.h"

#if !defined(SWG_XNL_HOIST_NO_S2) || SWG_XNL_HOIST_NO_S2 == 0
#include "s2/s2_case.h"
#include "s2/s2_exec.h"
#include "s2/s2_xnl_hoist.h"
#endif

#ifndef SWG_XNL_HOIST_TEST_MUTANTS
#define SWG_XNL_HOIST_TEST_MUTANTS 0
#endif
#ifndef SWG_XNL_HOIST_TEST_PROD
#define SWG_XNL_HOIST_TEST_PROD 0
#endif
#ifndef SWG_XNL_HOIST_NO_S2
#define SWG_XNL_HOIST_NO_S2 0
#endif
#ifndef SWG_XNL_HOIST_HAS_CUDA
#define SWG_XNL_HOIST_HAS_CUDA 0
#endif

namespace {

using swg::real;

uint32_t fbits(real x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

struct DiffStats {
  int64_t bit_diffs = 0;
  int64_t nonfinite = 0;
  int64_t first_idx = -1;
  double max_abs = 0.0;
  real first_a = real(0.0f);
  real first_b = real(0.0f);
};

DiffStats compare_vec(const std::vector<real>& a, const std::vector<real>& b) {
  DiffStats d{};
  if (a.empty() || b.empty() || a.size() != b.size()) {
    d.bit_diffs = 1;
    return d;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    const bool fin = std::isfinite(a[i]) && std::isfinite(b[i]);
    if (!fin) ++d.nonfinite;
    if (!fin || fbits(a[i]) != fbits(b[i])) {
      ++d.bit_diffs;
      if (d.first_idx < 0) {
        d.first_idx = static_cast<int64_t>(i);
        d.first_a = a[i];
        d.first_b = b[i];
      }
      if (fin) {
        const double ad = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (ad > d.max_abs) d.max_abs = ad;
      }
    }
  }
  return d;
}

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos < s.size()) {
    const size_t c = s.find(',', pos);
    if (c == std::string::npos) {
      out.push_back(s.substr(pos));
      break;
    }
    out.push_back(s.substr(pos, c - pos));
    pos = c + 1;
  }
  return out;
}

bool check_cond(bool ok, const std::string& msg) {
  if (!ok) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
  }
  return true;
}

// =========================================================================================================
// 1. Unit Tests: swg_xnl_mode.h + xnl_hoist_input + Refusal Matrix (BOTH strict & prod profiles!)
// =========================================================================================================
struct SyntheticM1PosDeck {
  swg::M1PosInput in;
  std::vector<int32_t> kgrpnt;
  std::vector<float> xc, yc, spcsig, spcdir, sigpow, ac2, compda;
};

SyntheticM1PosDeck make_synth_m1pos_xnl(int32_t iquad, bool with_precor, bool with_icond4, bool nstatc) {
  SyntheticM1PosDeck d;
  const int32_t mxc = 6, myc = 5, mcgrd = mxc * myc + 1, mdc = 12, msc = 8;
  const int32_t mcmvar = 45;
  d.kgrpnt.resize(static_cast<size_t>(mxc * myc));
  d.xc.resize(static_cast<size_t>(mxc * myc));
  d.yc.resize(static_cast<size_t>(mxc * myc));
  for (int32_t iy = 0; iy < myc; ++iy) {
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const size_t g = static_cast<size_t>(iy * mxc + ix);
      d.kgrpnt[g] = static_cast<int32_t>(g) + 2;
      d.xc[g] = static_cast<float>(ix) * 1000.0f;
      d.yc[g] = static_cast<float>(iy) * 1000.0f;
    }
  }
  const float pi = 3.14159265358979323846f;
  const float ddir = 2.0f * pi / static_cast<float>(mdc);
  d.spcsig.resize(static_cast<size_t>(msc));
  const float f0 = 0.06f, f1 = 0.60f;
  const float r = std::pow(f1 / f0, 1.0f / static_cast<float>(msc - 1));
  for (int32_t is = 0; is < msc; ++is) {
    d.spcsig[static_cast<size_t>(is)] = 2.0f * pi * f0 * std::pow(r, static_cast<float>(is));
  }
  const float frintf = std::log(r);
  d.spcdir.assign(static_cast<size_t>(mdc * 6), 0.0f);
  for (int32_t id = 0; id < mdc; ++id) {
    const float th = (static_cast<float>(id) + 0.5f) * ddir;
    const float c = std::cos(th), s = std::sin(th);
    d.spcdir[static_cast<size_t>(id)] = th;
    d.spcdir[static_cast<size_t>(mdc + id)] = c;
    d.spcdir[static_cast<size_t>(2 * mdc + id)] = s;
    d.spcdir[static_cast<size_t>(3 * mdc + id)] = c * c;
    d.spcdir[static_cast<size_t>(4 * mdc + id)] = c * s;
    d.spcdir[static_cast<size_t>(5 * mdc + id)] = s * s;
  }
  d.sigpow.assign(static_cast<size_t>(6 * msc), 0.0f);
  for (int32_t is = 0; is < msc; ++is) {
    float p = d.spcsig[static_cast<size_t>(is)];
    for (int32_t k = 0; k < 6; ++k) {
      d.sigpow[static_cast<size_t>(k * msc + is)] = p;
      p *= d.spcsig[static_cast<size_t>(is)];
    }
  }
  d.ac2.assign(static_cast<size_t>(mcgrd * mdc * msc), 0.0f);
  for (int32_t i = 1; i < mcgrd; ++i) {
    for (int32_t is = 0; is < msc; ++is) {
      const float amp = 0.05f / (1.0f + 0.2f * static_cast<float>(is * is));
      for (int32_t id = 0; id < mdc; ++id) {
        d.ac2[static_cast<size_t>(i * mdc * msc + is * mdc + id)] =
            amp * (1.0f + 0.35f * d.spcdir[static_cast<size_t>(mdc + id)]);
      }
    }
  }
  d.compda.assign(static_cast<size_t>(mcmvar * mcgrd), 0.0f);
  auto& t = d.in.t;
  t.optg = 1;
  t.mxc = mxc;
  t.myc = myc;
  t.mcgrd = mcgrd;
  t.mdc = mdc;
  t.msc = msc;
  t.mcmvar = mcmvar;
  t.oned = 0;
  t.kreptx = 0;
  t.fulcir = 1;
  t.itest = 1;
  t.nstatc = nstatc ? 1 : 0;
  t.icond = with_icond4 ? 4 : 0;
  t.itermx = 3;
  t.igen = 3;
  t.brescl = 1;
  t.propsc = 1;
  t.propfl = 0;
  t.itrace = 0;
  t.out_qb = 0;
  t.have_bgridp = true;
  t.dyndep = 0;
  t.itfre = 1;
  t.irefr = 1;
  t.kspher = 0;
  t.ibot = 1;
  t.isurf = 1;
  t.iwind = with_precor ? 5 : 0;
  t.iwcap = with_precor ? 7 : 0;
  t.iquad = iquad;
  t.itriad = 0;
  t.ibiph = 1;
  t.ladds = 0;
  t.iice = 0;
  t.icur = 0;
  t.acupda = 1;
  t.pi = pi;
  t.grav = 9.81f;
  t.depmin = 0.05f;
  t.ddir = ddir;
  t.frintf = frintf;
  t.have_rdtim = nstatc;
  t.rdtim = nstatc ? (1.0 / 600.0) : 0.0;
  t.have_dt = nstatc;
  t.dt = nstatc ? 600.0 : 0.0;
  t.pnums.assign(40, 0.0f);
  t.pnums[0] = 0.02f;
  t.pnums[1] = 0.02f;
  t.pnums[2] = 0.02f;
  t.pnums[3] = 98.0f;
  t.pnums[5] = 0.5f;
  t.pnums[6] = 0.5f;
  t.pnums[19] = 1000.0f;
  t.pnums[20] = 1.0f;
  t.pnums[27] = 1.0f;
  t.pnums[29] = 0.0f;
  t.pnums[31] = 1.0f;
  t.pwtail.assign(10, 0.0f);
  t.pwtail[0] = 4.0f;
  t.pwtail[4] = 0.25f;
  t.pwtail[5] = 0.33333334f;
  t.pwtail[6] = 0.5f;
  t.pwtail[7] = 1.0f;
  t.jdp1 = 2;
  t.jdp2 = 3;
  t.jhs = 4;
  t.jubot = 5;
  t.jpbot = 6;
  t.jqb = 7;
  t.jursel = 8;
  t.jbiph = 9;
  t.jdhs = 10;
  t.jdtm = 11;
  for (int32_t k = 1; k < mcgrd; ++k) {
    d.compda[static_cast<size_t>((t.jdp1 - 1) * mcgrd + k)] = 25.0f;
    d.compda[static_cast<size_t>((t.jdp2 - 1) * mcgrd + k)] = 25.0f;
  }
  t.kgrpnt = d.kgrpnt.data();
  t.xcgrid = d.xc.data();
  t.ycgrid = d.yc.data();
  t.spcsig = d.spcsig.data();
  t.spcdir = d.spcdir.data();
  t.sigpow = d.sigpow.data();
  t.ac2 = d.ac2.data();
  t.ac1 = nstatc ? d.ac2.data() : nullptr;
  t.compda = d.compda.data();
  t.grid = swg::sched::StructGrid{mxc, myc, mcgrd, false, false, d.kgrpnt.data()};
  for (int s = 0; s < 4; ++s) t.sweep[s] = swg::sched::serial_sweep_bounds(mxc, myc, false, false, s + 1);

  d.in.pbot = {0.067f, 0.015f, 0.038f, 0.05f, 0.05f};
  d.in.psurf = {1.0f, 0.73f};
  d.in.pwind.assign(40, 0.0f);
  d.in.pwind[0] = 188.0f;
  d.in.pwind[1] = 0.59f;
  d.in.pwind[2] = 0.12f;
  d.in.pwind[3] = 250.0f;
  d.in.pwind[4] = 0.0023f;
  d.in.pwind[5] = -0.2233f;
  d.in.pwind[8] = -0.56f;
  d.in.pwind[9] = -3.0f;
  d.in.pwind[10] = 20.0f;
  d.in.pwcap.assign(15, 0.0f);
  d.in.pwcap[0] = 5.0e-5f;
  d.in.pwcap[11] = 1.75e-3f;
  d.in.pquad = {0.25f, 3.0e7f, 5.5f, 0.8333333f, -1.25f};
  d.in.ptriad = {0.1f, 2.2f, 10.0f, 0.2f, 0.01f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
  d.in.ifrsrf = 0;
  d.in.idisrf = 0;
  d.in.varfr = 0;
  d.in.idrag = 1;
  d.in.iwccur = 0;
  d.in.varwi = 0;
  d.in.jwx2 = 1;
  d.in.jwy2 = 1;
  d.in.jaice2 = 1;
  for (int32_t i = 0; i < swg::kM1NumTargets; ++i) d.in.jtgt[i] = 1;
  d.in.u10 = with_precor ? 12.0f : 0.0f;
  d.in.wdic = 0.0f;
  d.in.alpc = 0.0f;
  d.in.frinth = 0.5f * frintf;
  d.in.rearth = 6.3661977e6f;
  d.in.have_cdcap = true;
  d.in.cdcap = 0.0025f;
  d.in.have_bnaut = true;
  d.in.bnaut = 0;
  d.in.have_nbspec = true;
  d.in.nbspec = 0;
  d.in.have_wavage = true;
  d.in.wavage = 0.0f;
  d.in.have_xnl_iq_search = true;
  d.in.xnl_iq_search = 0;
  d.in.have_xnl_cfg_present = true;
  d.in.xnl_cfg_present = 0;
  return d;
}

// Helper: read final iter.COMPDA and per-iter iter.conv from byte-attested inst-oracle sp.swgsp.
// iter.conv is REAL*4(6) = (kind, float(IACCUR), float(WETGRD), ratio, ACCUR, PNUMS(4)) (tlockstep.cpp:363).
struct SpConvRec {
  int32_t iter = 0;
  int32_t iaccur = 0;
  int32_t wetgrd = 0;
  float accur = 0.0f;
};
struct SpAttestedRef {
  int32_t max_iter = 0;
  std::vector<real> final_compda;
  std::vector<SpConvRec> iter_conv;  // [iter-1], strictly iter == 1..max_iter
};

// Astra A6: require a complete, unique, strictly increasing 1..max_iter sequence of iter.conv records!
bool validate_sp_conv_sequence(const std::vector<SpConvRec>& recs, int32_t max_iter, std::string* err) {
  if (max_iter <= 0) {
    if (err) *err = "sp.swgsp max_iter must be > 0";
    return false;
  }
  if (static_cast<int32_t>(recs.size()) != max_iter) {
    if (err) {
      *err = "sp.swgsp iter.conv record count (" + std::to_string(recs.size()) + ") != max_iter (" +
             std::to_string(max_iter) + ")";
    }
    return false;
  }
  for (int32_t i = 0; i < max_iter; ++i) {
    if (recs[static_cast<size_t>(i)].iter != i + 1) {
      if (err) {
        *err = "sp.swgsp iter.conv non-contiguous/duplicate iter id at index " + std::to_string(i) + ": got " +
               std::to_string(recs[static_cast<size_t>(i)].iter) + ", expected " + std::to_string(i + 1);
      }
      return false;
    }
  }
  return true;
}

// Astra A6: compare EVERY iteration 1..N (count + iaccur + wetgrd + exact IEEE-754 bits of accur)!
int64_t compare_sp_conv_all_iters(const std::vector<SpConvRec>& ref, int32_t iters_run,
                                  const std::vector<int32_t>& got_iaccur, const std::vector<int32_t>& got_wetgrd,
                                  const std::vector<real>& got_accur) {
  const size_t n = ref.size();
  if (n == 0u || iters_run != static_cast<int32_t>(n) || got_iaccur.size() != n || got_wetgrd.size() != n ||
      got_accur.size() != n) {
    return 1 + static_cast<int64_t>(std::abs(static_cast<int64_t>(n) - static_cast<int64_t>(got_accur.size())));
  }
  int64_t diffs = 0;
  for (size_t i = 0; i < n; ++i) {
    if (got_iaccur[i] != ref[i].iaccur || got_wetgrd[i] != ref[i].wetgrd ||
        fbits(got_accur[i]) != fbits(ref[i].accur)) {
      ++diffs;
    }
  }
  return diffs;
}

bool load_sp_attested_ref(const std::string& sp_path, SpAttestedRef* out, std::string* err) {
  swg::SpFile sp;
  if (!sp.open(sp_path, err)) return false;
  int32_t max_it = 0;
  const swg::SpRecord* final_cd_rec = nullptr;
  out->iter_conv.clear();
  for (const swg::SpRecord& r : sp.records()) {
    if (r.name == "iter.COMPDA" && r.iter >= max_it) {
      max_it = r.iter;
      final_cd_rec = &r;
    } else if (r.name == "iter.conv") {
      if (r.iter < 1) {
        if (err) *err = "sp.swgsp iter.conv has invalid iter=" + std::to_string(r.iter);
        return false;
      }
      std::vector<float> cv;
      if (!sp.read_f32(r, &cv, err)) return false;
      if (cv.size() < 5) {
        if (err) *err = "sp.swgsp iter.conv record truncated (size=" + std::to_string(cv.size()) + ")";
        return false;
      }
      out->iter_conv.push_back(SpConvRec{r.iter, static_cast<int32_t>(cv[1]), static_cast<int32_t>(cv[2]), cv[4]});
    }
  }
  if (!final_cd_rec || max_it <= 0) {
    if (err) *err = "sp.swgsp missing iter.COMPDA records";
    return false;
  }
  if (!validate_sp_conv_sequence(out->iter_conv, max_it, err)) return false;
  out->max_iter = max_it;
  if (!sp.read_f32(*final_cd_rec, &out->final_compda, err)) return false;
  return true;
}

// Custom eval hook injecting kXnlCrownNonFiniteGuard into work_events (R6 B1 fatal latch unit test).
swg::phys::xnl::XnlPlanStatus inject_nonfinite_cpu_hook(const swg::phys::xnl::XnlHoistLaunchArgs& args,
                                                        void* /*backend_ctx*/, void* /*stream_or_null*/,
                                                        std::string* /*err*/) {
  if (args.work_events && args.n_work > 0) {
    args.work_events[0] |= swg::phys::xnl::kXnlCrownNonFiniteGuard;
  }
  return swg::phys::xnl::XnlPlanStatus::kOk;
}

int run_unit_tests(bool use_cuda, const std::string& json_path) {
  using swg::abi::XnlModeConfig;
  using swg::abi::parse_xnl_env_options;
  using swg::abi::xnl_lag_must_refresh;
  using swg::phys::xnl::XnlMode;
  using swg::phys::xnl::XnlPlanStatus;

  std::cout << "=== XNL Hoist Unit & Refusal Tests (mutants=" << SWG_XNL_HOIST_TEST_MUTANTS
            << ", prod=" << SWG_XNL_HOIST_TEST_PROD << ", cuda=" << (use_cuda ? 1 : 0) << ") ===\n";
  bool ok = true;
  bool r_kreptx = false, r_iq_search = false, r_cfg = false, r_mode = false, r_lag = false;
  bool wb_kreptx = false, wb_iq_search = false, wb_cfg = false, wb_mode = false, wb_lag = false;
  bool r1_overlap_ok = false, r2_ptrs_refused_ok = !use_cuda, r6_nonfinite_ok = false;
  bool a6_selftest_ok = false;
  std::string err;

  // 0. Astra A6 fail-first self-check: flipping 1 bit of ACCUR in iter 1 or 2 OR removing an early record MUST fail!
  {
    const std::vector<SpConvRec> ref3 = {
        SpConvRec{1, 10, 20, 50.0f},
        SpConvRec{2, 18, 20, 90.0f},
        SpConvRec{3, 20, 20, 100.0f},
    };
    const std::vector<int32_t> iac3 = {10, 18, 20};
    const std::vector<int32_t> wet3 = {20, 20, 20};
    const std::vector<real> acc3 = {real(50.0f), real(90.0f), real(100.0f)};
    std::string verr;
    bool s_ok = validate_sp_conv_sequence(ref3, 3, &verr) &&
                compare_sp_conv_all_iters(ref3, 3, iac3, wet3, acc3) == 0;
    // Flip bit 0 of ACCUR in iter 1, iter 2, iter 3 -> EVERY ONE MUST FAIL!
    for (size_t idx = 0; idx < 3; ++idx) {
      std::vector<real> acc_mut = acc3;
      uint32_t bits = fbits(acc_mut[idx]) ^ 1u;
      std::memcpy(&acc_mut[idx], &bits, sizeof(bits));
      s_ok &= (compare_sp_conv_all_iters(ref3, 3, iac3, wet3, acc_mut) == 1);
    }
    // Remove iter 1 or iter 2 -> validate_sp_conv_sequence MUST FAIL!
    const std::vector<SpConvRec> drop1 = {ref3[1], ref3[2]};
    const std::vector<SpConvRec> drop2 = {ref3[0], ref3[2]};
    const std::vector<SpConvRec> dup2 = {ref3[0], ref3[1], SpConvRec{2, 18, 20, 90.0f}};
    s_ok &= !validate_sp_conv_sequence(drop1, 3, &verr);
    s_ok &= !validate_sp_conv_sequence(drop2, 3, &verr);
    s_ok &= !validate_sp_conv_sequence(dup2, 3, &verr);
    a6_selftest_ok = s_ok;
    ok &= check_cond(a6_selftest_ok, "A6 per-iter iter.conv fail-first selftest (iter 1/2/3 bit-flip + drop/dup)");
  }

  // 1. swg_xnl_mode.h fail-closed parser
  {
    XnlModeConfig cfg{};
    ok &= check_cond(parse_xnl_env_options<false>(nullptr, nullptr, true, false, 0, &cfg, &err) == XnlPlanStatus::kOk,
                     "default strict/lag=1 ok");
    ok &= check_cond(cfg.mode == XnlMode::kStrict && cfg.lag_stride == 1 && !cfg.fast_explicitly_set,
                     "default is strict lag=1");

    ok &= check_cond(parse_xnl_env_options<false>("strict", "1", true, false, 0, &cfg, &err) == XnlPlanStatus::kOk &&
                         cfg.mode == XnlMode::kStrict && cfg.lag_stride == 1,
                     "explicit strict/1 ok");

    ok &= check_cond(parse_xnl_env_options<false>("fast", nullptr, true, false, 0, &cfg, &err) ==
                         XnlPlanStatus::kRefusedInvalidMode,
                     "fast without opt-in refused fail-closed");

    ok &= check_cond(parse_xnl_env_options<false>("fast", "1", true, true, 0, &cfg, &err) == XnlPlanStatus::kOk &&
                         cfg.mode == XnlMode::kFast && cfg.fast_explicitly_set,
                     "fast with opt-in ok");

    ok &= check_cond(parse_xnl_env_options<false>("bogus", nullptr, true, true, 0, &cfg, &err) ==
                         XnlPlanStatus::kRefusedInvalidMode,
                     "unknown SWG_XNL_MODE refused fail-closed");

    ok &= check_cond(parse_xnl_env_options<false>("strict", "2", true, true, 0, &cfg, &err) ==
                         XnlPlanStatus::kRefusedInvalidMode,
                     "SWG_XNL_LAG=2 refused in strict mode");

    ok &= check_cond(parse_xnl_env_options<false>("fast", "2", false, true, 0, &cfg, &err) ==
                         XnlPlanStatus::kRefusedInvalidMode,
                     "SWG_XNL_LAG=2 refused on nonstationary");

    ok &= check_cond(parse_xnl_env_options<false>("fast", "2", true, true, 0, &cfg, &err) == XnlPlanStatus::kOk &&
                         cfg.lag_stride == 2 && cfg.min_confirm_iters == 2,
                     "SWG_XNL_LAG=2 stationary fast ok with >=2 confirming iters");

    ok &= check_cond(xnl_lag_must_refresh(cfg, 1, 0, false) && !xnl_lag_must_refresh(cfg, 2, 0, false) &&
                         xnl_lag_must_refresh(cfg, 3, 0, false) && xnl_lag_must_refresh(cfg, 2, 1, false) &&
                         xnl_lag_must_refresh(cfg, 2, 0, true),
                     "xnl_lag_must_refresh cadence + confirming iters");

    ok &= check_cond(parse_xnl_env_options<false>("fast", "3", true, true, 0, &cfg, &err) ==
                         XnlPlanStatus::kRefusedInvalidMode,
                     "SWG_XNL_LAG=3 refused fail-closed");

    // Mutant kXnlCrownMutSilentFast check:
    // Release (kMutants=false): compiled out -> MUST remain kStrict!
    ok &= check_cond(parse_xnl_env_options<false>(nullptr, nullptr, true, false,
                                                  swg::phys::xnl::kXnlCrownMutSilentFast, &cfg, &err) ==
                             XnlPlanStatus::kOk &&
                         cfg.mode == XnlMode::kStrict,
                     "kXnlCrownMutSilentFast is compiled out when kMutants=false");
    // Validation (kMutants=true): silently flips to kFast with fast_explicitly_set==false -> CAUGHT & KILLED!
    ok &= check_cond(parse_xnl_env_options<true>(nullptr, nullptr, true, false,
                                                 swg::phys::xnl::kXnlCrownMutSilentFast, &cfg, &err) ==
                             XnlPlanStatus::kOk &&
                         cfg.mode == XnlMode::kFast && !cfg.fast_explicitly_set,
                     "kXnlCrownMutSilentFast mutant killed under kMutants=true");
  }

  // 2. Frozen contract xnl_check_hoist_admissible refusal checks
  {
    const auto cfg_ok = swg::phys::xnl::xnl_make_config(3, 3, real(9.81f), real(-4.0f), real(0.05f), real(0.0f),
                                                        real(330.0f), real(3.14159265f));
    ok &= check_cond(swg::xnl_check_hoist_admissible(53, 2, false, 0, cfg_ok) == swg::XnlHoistRefusal::kAdmitted,
                     "admissible IQUAD=53 iter 2");
    ok &= check_cond(swg::xnl_check_hoist_admissible(53, 1, true, 0, cfg_ok) == swg::XnlHoistRefusal::kLpredtIter1,
                     "refuse LPREDT iter 1");
    ok &= check_cond(swg::xnl_check_hoist_admissible(53, 2, false, 1, cfg_ok) == swg::XnlHoistRefusal::kKreptxNonZero,
                     "refuse KREPTX != 0");
    auto cfg_search = cfg_ok;
    cfg_search.iq_search = 1;
    ok &= check_cond(swg::xnl_check_hoist_admissible(53, 2, false, 0, cfg_search) ==
                         swg::XnlHoistRefusal::kSearchGridForbidden,
                     "refuse iq_search != 0 (L0314)");
    auto cfg_sec = cfg_ok;
    cfg_sec.iq_grid = 1;
    ok &= check_cond(swg::xnl_check_hoist_admissible(53, 2, false, 0, cfg_sec) ==
                         swg::XnlHoistRefusal::kNonFullCircle,
                     "refuse iq_grid != 3");
  }

#if !SWG_XNL_HOIST_NO_S2
  // 3. Pure local xnl_hoist_input() EMAX rescale & URSELL gate WITHOUT mutating AC2
  {
    const int32_t mdc = 12, msc = 8;
    const real pi = real(3.14159265358979323846f);
    const real ddir = real(2.0f) * pi / static_cast<real>(mdc);
    std::vector<real> spcsig(static_cast<size_t>(msc)), sp1(static_cast<size_t>(msc)), sp2(static_cast<size_t>(msc));
    const real r = std::pow(real(0.6f / 0.06f), real(1.0f) / static_cast<real>(msc - 1));
    const real frintf = std::log(r);
    for (int32_t is = 0; is < msc; ++is) {
      spcsig[static_cast<size_t>(is)] = real(2.0f) * pi * real(0.06f) * std::pow(r, static_cast<real>(is));
      sp1[static_cast<size_t>(is)] = spcsig[static_cast<size_t>(is)];
      sp2[static_cast<size_t>(is)] = sp1[static_cast<size_t>(is)] * sp1[static_cast<size_t>(is)];
    }
    // High action on shallow 1.0 m depth -> triggers ETOT > EMAX rescale!
    std::vector<real> ac2(static_cast<size_t>(mdc * msc), real(5.0f));
    const std::vector<real> ac2_copy = ac2;
    const auto prep = swg::s2::xnl_hoist_input<false>(
        ac2.data(), mdc, msc, real(1.0f), sp1.data(), sp2.data(), frintf, ddir, real(9.81f),
        real(0.33333334f), real(0.5f), real(0.73f), real(10.0f), /*acupda=*/1, /*isurf=*/1, /*iqcm=*/0, /*itriad=*/0, 0);
    ok &= check_cond(prep.eligible && prep.emax_rescaled && prep.emax_scale < real(1.0f) && prep.emax_scale > real(0.0f),
                     "xnl_hoist_input triggers EMAX rescale cleanly");
    ok &= check_cond(compare_vec(ac2, ac2_copy).bit_diffs == 0, "xnl_hoist_input does NOT mutate AC2");

    // Mutant kXnlCrownMutDropPreRescale drops emax_scale to 1.0f!
    const auto prep_mut = swg::s2::xnl_hoist_input<true>(
        ac2.data(), mdc, msc, real(1.0f), sp1.data(), sp2.data(), frintf, ddir, real(9.81f),
        real(0.33333334f), real(0.5f), real(0.73f), real(10.0f), 1, 1, 0, 0,
        swg::phys::xnl::kXnlCrownMutDropPreRescale);
    ok &= check_cond(!prep_mut.emax_rescaled && prep_mut.emax_scale == real(1.0f),
                     "kXnlCrownMutDropPreRescale mutant drops pre-rescale");

    // URSELL >= PTRIAD(3) with ITRIAD > 0 on shallow 0.5 m depth -> eligible == false
    std::vector<real> ac2_urs(static_cast<size_t>(mdc * msc), real(1.0e-3f));
    const auto prep_urs = swg::s2::xnl_hoist_input<false>(
        ac2_urs.data(), mdc, msc, real(0.5f), sp1.data(), sp2.data(), frintf, ddir, real(9.81f),
        real(0.33333334f), real(0.5f), real(0.73f), real(0.05f), 1, /*isurf=*/0, 0, /*itriad=*/1, 0);
    ok &= check_cond(!prep_urs.eligible && prep_urs.ursell >= real(0.05f),
                     "xnl_hoist_input skips URSELL >= PTRIAD(3)");
  }
#endif

  // 4. M1-POS admission & REAL solve-level sentinel refusal matrix (Astra A7; runs in BOTH strict AND prod!)
  {
    std::string why;
    // Clean Cartesian stationary PRECOR IQUAD=51/52/53 (promoted to gpu-validated in v2.2.0; spherical KSPHER>0 refused)
    for (int32_t iq : {51, 52, 53}) {
      auto d = make_synth_m1pos_xnl(iq, /*precor=*/true, /*icond4=*/false, /*nstatc=*/false);
      ok &= check_cond(swg::m1pos_supported(d.in, &why), "m1pos_supported PRECOR IQUAD=" + std::to_string(iq) + ": " + why);
      ok &= check_cond(swg::m1pos_admissible_for_status(d.in, swg::FeatureStatus::GpuValidated, &why),
                       "m1pos GpuValidated admits Cartesian stationary PRECOR IQUAD=" + std::to_string(iq) + ": " + why);
      ok &= check_cond(swg::m1pos_admissible_for_status(d.in, swg::FeatureStatus::GpuImplemented, &why),
                       "m1pos GpuImplemented admits PRECOR IQUAD=" + std::to_string(iq) + ": " + why);
      d.in.t.kspher = 1;
      ok &= check_cond(!swg::m1pos_admissible_for_status(d.in, swg::FeatureStatus::GpuValidated, &why),
                       "m1pos GpuValidated refuses spherical KSPHER=1 IQUAD=" + std::to_string(iq));
      ok &= check_cond(!swg::m1pos_admissible_for_status(d.in, swg::FeatureStatus::GpuImplemented, &why),
                       "m1pos GpuImplemented refuses spherical KSPHER=1 IQUAD=" + std::to_string(iq));
    }
    // Build one valid base table for IQUAD=51 and IQUAD=53 so we can drive REAL solve-level sentinel checks!
    auto d_good51 = make_synth_m1pos_xnl(51, /*precor=*/true, /*icond4=*/false, /*nstatc=*/false);
    auto d_good53 = make_synth_m1pos_xnl(53, /*precor=*/true, /*icond4=*/false, /*nstatc=*/false);
    swg::M1PosTables tab_good51{}, tab_good53{};
    std::string gerr;
    const bool built_good = swg::build_m1pos_tables(d_good51.in, {}, &tab_good51, &gerr) &&
                            swg::build_m1pos_tables(d_good53.in, {}, &tab_good53, &gerr);
    ok &= check_cond(built_good, "build_m1pos_tables clean 51/53 for solve-level sentinel probes: " + gerr);

    // Astra A7: real solve-level sentinel probe — verify refusal in BOTH build_m1pos_tables AND
    // M1PosSolver::begin/run/materialize on CPU (and CUDA when enabled), checking sentinel AC2, m1cols, compda 100% intact!
    auto check_m1pos_refusal_sentinel = [&](const swg::M1PosInput& in_bad, const swg::M1PosTables& tab_ref,
                                            const std::string& tag, bool* out_ref, bool* out_wb,
                                            const char* expect_why_substr = nullptr) -> bool {
      std::string rwhy, berr;
      const bool sup_ref = !swg::m1pos_supported(in_bad, &rwhy);
      const bool substr_ok = (!expect_why_substr) || (rwhy.find(expect_why_substr) != std::string::npos);
      swg::M1PosTables tab_bad{};
      const bool build_ref = !swg::build_m1pos_tables(in_bad, {}, &tab_bad, &berr) && !tab_bad.has_xnl &&
                             (tab_bad.xnl_ring_plan == nullptr);
      bool solve_ref = true;
      bool sent_intact = true;
      if (built_good) {
        const size_t nbin_r = static_cast<size_t>(tab_ref.t.npoint) * static_cast<size_t>(tab_ref.t.mdc) *
                              static_cast<size_t>(tab_ref.t.msc);
        const size_t ncols_r = static_cast<size_t>(tab_ref.base.ncols_dev) * static_cast<size_t>(tab_ref.t.npoint);
        const size_t ncd_r = static_cast<size_t>(in_bad.t.mcmvar) * static_cast<size_t>(in_bad.t.mcgrd);
        float s_ac2_v = 0.0f, s_col_v = 0.0f, s_cd_v = 0.0f;
        const uint32_t b_ac2 = 0x3f123456u, b_col = 0x3f654321u, b_cd = 0x3f2468acu;
        std::memcpy(&s_ac2_v, &b_ac2, sizeof(s_ac2_v));
        std::memcpy(&s_col_v, &b_col, sizeof(s_col_v));
        std::memcpy(&s_cd_v, &b_cd, sizeof(s_cd_v));
        const std::vector<real> ac2_sent(nbin_r, s_ac2_v);
        const std::vector<real> cols_sent(ncols_r, s_col_v);
        const std::vector<real> cd_orig(ncd_r, s_cd_v);
        std::vector<std::string> backends = {"cpu"};
        if (use_cuda) backends.push_back("cuda");
        for (const std::string& be : backends) {
          std::string eerr;
          auto ex = swg::make_m1pos_exec(be, tab_ref.mode, false, &eerr);
          if (!ex) {
            solve_ref = false;
            sent_intact = false;
            continue;
          }
          swg::TExecSpec sp;
          sp.tab = &tab_ref.t;
          sp.spcsig = in_bad.t.spcsig;
          sp.ncase = 1;
          sp.executor = "levels";
          sp.mapping = (be == "cuda") ? "cta" : "thread";
          sp.budget_bytes = swg::m1pos_budget_bytes(
              1, 1, tab_ref.t.npoint, tab_ref.t.mdc, tab_ref.t.msc, tab_ref.base.ncols_dev, tab_ref.ws_reals,
              tab_ref.t.max_width, !tab_ref.sbot.empty(), !tab_ref.coslat.empty(), tab_ref.base.iwind != 0,
              tab_ref.forcing.frozen_p_ok, tab_ref.base.itriad, tab_ref.base.triad.msc4d,
              static_cast<int32_t>(tab_ref.af11.size()), false, tab_ref.has_dyndep_itfre, tab_ref.has_sl, 1,
              tab_ref.base.iquad, tab_ref.xnl_plan_bytes);
          swg::M1PosExecOptions eo;
          if (!ex->create_m1pos(sp, tab_ref, eo, &eerr) ||
              !ex->upload_state(0, ac2_sent.data(), nullptr, &eerr) ||
              !ex->upload_m1cols(0, cols_sent.data(), &eerr)) {
            solve_ref = false;
            sent_intact = false;
            continue;
          }
          swg::M1PosSolver sol(in_bad, tab_ref, ex.get(), {}, 1);
          std::string serr1, serr2, serr3;
          std::vector<real> cd_sent = cd_orig;
          const bool beg_ref = !sol.begin(&serr1);
          const bool run_ref = !sol.run(&serr2);
          const bool mat_ref = !sol.materialize(0, cols_sent.data(), 0, 0, cd_sent.data(), &serr3);
          solve_ref &= (beg_ref && run_ref && mat_ref);
          std::vector<real> ac2_after(nbin_r, real(0.0f));
          std::vector<real> cols_after(ncols_r, real(0.0f));
          const bool dl_ok = ex->download_state(0, ac2_after.data(), nullptr, nullptr, &eerr) &&
                             ex->download_m1cols(0, cols_after.data(), &eerr);
          const bool intact_be = dl_ok && compare_vec(ac2_after, ac2_sent).bit_diffs == 0 &&
                                 compare_vec(cols_after, cols_sent).bit_diffs == 0 &&
                                 compare_vec(cd_sent, cd_orig).bit_diffs == 0;
          sent_intact &= intact_be;
        }
      } else {
        solve_ref = false;
        sent_intact = false;
      }
      const bool ref_ok = sup_ref && substr_ok && build_ref && solve_ref;
      const bool wb_ok = ref_ok && sent_intact;
      if (out_ref) *out_ref = ref_ok;
      if (out_wb) *out_wb = wb_ok;
      return check_cond(wb_ok, tag + " (refused=" + std::to_string(ref_ok) +
                                   ", sentinels_intact=" + std::to_string(sent_intact) + ")");
    };

    // Refusal: LPREDT iter 1 (stationary cold-start without PRECOR)
    {
      auto d = make_synth_m1pos_xnl(51, /*precor=*/false, /*icond4=*/false, /*nstatc=*/false);
      ok &= check_m1pos_refusal_sentinel(d.in, tab_good51, "m1pos refuses LPREDT iter-1 without PRECOR", nullptr, nullptr);
    }
    // Admitted at GpuImplemented, refused at GpuValidated: ICOND=4 warm-start without PRECOR
    {
      auto d = make_synth_m1pos_xnl(53, /*precor=*/false, /*icond4=*/true, /*nstatc=*/false);
      ok &= check_cond(!swg::m1pos_admissible_for_status(d.in, swg::FeatureStatus::GpuValidated, &why),
                       "m1pos GpuValidated refuses ICOND=4 IQUAD=53");
      ok &= check_cond(swg::m1pos_admissible_for_status(d.in, swg::FeatureStatus::GpuImplemented, &why),
                       "m1pos admits ICOND=4 IQUAD=53: " + why);
    }
    // Admitted at GpuImplemented, refused at GpuValidated: NSTATC=1 without PRECOR
    {
      auto d = make_synth_m1pos_xnl(53, /*precor=*/false, /*icond4=*/false, /*nstatc=*/true);
      ok &= check_cond(!swg::m1pos_admissible_for_status(d.in, swg::FeatureStatus::GpuValidated, &why),
                       "m1pos GpuValidated refuses NSTATC=1 IQUAD=53");
      ok &= check_cond(swg::m1pos_admissible_for_status(d.in, swg::FeatureStatus::GpuImplemented, &why),
                       "m1pos admits NSTATC=1 IQUAD=53: " + why);
    }
    // Refusal: KREPTX != 0
    {
      auto d = make_synth_m1pos_xnl(51, true, false, false);
      d.in.t.kreptx = 1;
      ok &= check_m1pos_refusal_sentinel(d.in, tab_good51, "m1pos refuses KREPTX!=0", &r_kreptx, &wb_kreptx);
    }
    // Refusal: XNL.IQ_SEARCH != 0 (L0314)
    {
      auto d = make_synth_m1pos_xnl(51, true, false, false);
      d.in.xnl_iq_search = 1;
      ok &= check_m1pos_refusal_sentinel(d.in, tab_good51, "m1pos refuses iq_search!=0 (L0314)", &r_iq_search,
                                         &wb_iq_search);
    }
    // Refusal: XNL.CFG_EXISTS != 0 (external xnl4v5.cfg)
    {
      auto d = make_synth_m1pos_xnl(51, true, false, false);
      d.in.xnl_cfg_present = 1;
      ok &= check_m1pos_refusal_sentinel(d.in, tab_good51, "m1pos refuses xnl4v5.cfg", &r_cfg, &wb_cfg);
    }
    // Refusal: invalid SWG_XNL_MODE / unauthorized fast / invalid SWG_XNL_LAG
    {
      auto d = make_synth_m1pos_xnl(51, true, false, false);
      bool r1 = false, w1 = false, r2 = false, w2 = false, r3 = false, w3 = false, r4 = false, w4 = false;
      d.in.xnl_mode_override = "bogus";
      ok &= check_m1pos_refusal_sentinel(d.in, tab_good51, "m1pos refuses SWG_XNL_MODE=bogus", &r1, &w1);
      d.in.xnl_mode_override = "fast";
      d.in.xnl_allow_fast_opt_in = false;
      ok &= check_m1pos_refusal_sentinel(d.in, tab_good51, "m1pos refuses unauthorized SWG_XNL_MODE=fast", &r2, &w2);
      d.in.xnl_allow_fast_opt_in = true;
      ok &= check_m1pos_refusal_sentinel(d.in, tab_good51, "m1pos refuses SWG_XNL_MODE=fast deep (<3x)", &r3, &w3);
      auto d53 = make_synth_m1pos_xnl(53, true, false, false);
      d53.in.xnl_mode_override = "fast";
      d53.in.xnl_allow_fast_opt_in = true;
      ok &= check_m1pos_refusal_sentinel(d53.in, tab_good53, "m1pos refuses SWG_XNL_MODE=fast IQUAD=53 F4 cliff", &r4,
                                         &w4, "cliff");
      r_mode = r1 && r2 && r3 && r4;
      wb_mode = w1 && w2 && w3 && w4;

      bool rl2 = false, wl2 = false, rl7 = false, wl7 = false;
      d.in.xnl_mode_override = "strict";
      d.in.xnl_lag_override = "2";
      ok &= check_m1pos_refusal_sentinel(d.in, tab_good51, "m1pos refuses SWG_XNL_LAG=2 in strict mode", &rl2, &wl2);
      d.in.xnl_lag_override = "7";
      ok &= check_m1pos_refusal_sentinel(d.in, tab_good51, "m1pos refuses SWG_XNL_LAG=7", &rl7, &wl7);
      r_lag = rl2 && rl7;
      wb_lag = wl2 && wl7;
    }
  }

  // 5. R1 (Astra A1 / Fable A1): IQUAD=53 overlapping 0.1 m key provenance (7.34 m vs 7.26 m -> key 73)
  //    + R2 (upload_depth_slot_ptrs fail-closed on active XNL CUDA) + R6 B1 (kXnlCrownNonFiniteGuard fatal latch)
  {
    auto d0 = make_synth_m1pos_xnl(53, /*precor=*/false, /*icond4=*/true, /*nstatc=*/false);
    auto d1 = make_synth_m1pos_xnl(53, /*precor=*/false, /*icond4=*/true, /*nstatc=*/false);
    const int32_t np = d0.in.t.mcgrd;
    for (int32_t k = 1; k < np; ++k) {
      d0.compda[static_cast<size_t>((d0.in.t.jdp1 - 1) * np + k)] = 7.34f;
      d0.compda[static_cast<size_t>((d0.in.t.jdp2 - 1) * np + k)] = 7.34f;
      d1.compda[static_cast<size_t>((d1.in.t.jdp1 - 1) * np + k)] = 7.26f;
      d1.compda[static_cast<size_t>((d1.in.t.jdp2 - 1) * np + k)] = 7.26f;
    }
    swg::M1PosTables tab0_only{}, tab1_indep{};
    std::string berr;
    bool ov_ok = swg::build_m1pos_tables(d0.in, {}, &tab0_only, &berr) &&
                 swg::build_m1pos_tables(d1.in, {}, &tab1_indep, &berr);
    ok &= check_cond(ov_ok, "R1 synth build_m1pos_tables 7.34/7.26: " + berr);

    // 5a. Unseeded (73, 7.26) MUST fail closed on upload_depth_slot (CPU & CUDA) BEFORE mutating slot state!
    swg::M1PosInput d1_rebind_in = d0.in;
    d1_rebind_in.t.compda = d1.compda.data();
    d1_rebind_in.t.ac2 = d1.ac2.data();
    swg::M1PosRebindTemplate tpl0;
    swg::M1PosTables tab1_rebound0;
    swg::M1PosRebindScratch scr0;
    std::string rwhy;
    if (ov_ok && swg::m1pos_rebind_template_build(d0.in, &tab0_only, &tpl0, &rwhy) &&
        swg::m1pos_fast_rebind(tpl0, d1_rebind_in, {}, &tab1_rebound0, &scr0, &rwhy)) {
      auto check_unseeded_refusal = [&](const std::string& be) -> bool {
        auto ex = swg::make_m1pos_exec(be, tab0_only.mode, false, &berr);
        if (!ex) return false;
        swg::TExecSpec sp;
        sp.tab = &tab0_only.t;
        sp.spcsig = d0.in.t.spcsig;
        sp.ncase = 2;
        sp.executor = "levels";
        sp.mapping = (be == "cuda") ? "cta" : "thread";
        sp.budget_bytes = swg::m1pos_budget_bytes(
            2, 1, tab0_only.t.npoint, tab0_only.t.mdc, tab0_only.t.msc, tab0_only.base.ncols_dev, tab0_only.ws_reals,
            tab0_only.t.max_width, !tab0_only.sbot.empty(), !tab0_only.coslat.empty(), false, false, 0, 0, 0, false,
            false, false, 2, 53, tab0_only.xnl_plan_bytes);
        swg::M1PosExecOptions eo;
        eo.ndepth = 2;
        eo.nforcing = 1;
        if (!ex->create_m1pos(sp, tab0_only, eo, &berr)) return false;
        std::string uerr;
        const bool refused = !ex->upload_depth_slot(1, tab1_rebound0, &uerr);
        return refused;
      };
      const bool cpu_ref = check_unseeded_refusal("cpu");
      ok &= check_cond(cpu_ref, "R1 CPU upload_depth_slot refuses unseeded (73, 7.26 m) fail-closed");
      ov_ok &= cpu_ref;
      if (use_cuda) {
        const bool gpu_ref = check_unseeded_refusal("cuda");
        ok &= check_cond(gpu_ref, "R1 CUDA upload_depth_slot refuses unseeded (73, 7.26 m) fail-closed");
        ov_ok &= gpu_ref;
      }
    } else {
      ov_ok = false;
      ok &= check_cond(false, "R1 template/rebind setup failed: " + rwhy);
    }

    // 5b. Seeded via xnl_extra_depth_groups: B=3 G=B active {0,1} -> 0 bit diffs vs independent 7.34/7.26 solves!
    swg::M1PosBuildOptions bopt_grp;
    bopt_grp.xnl_extra_depth_groups.emplace_back(d1.compda.data() + static_cast<size_t>((d1.in.t.jdp2 - 1) * np + 1),
                                                 d1.compda.data() + static_cast<size_t>((d1.in.t.jdp2 - 1) * np + np));
    swg::M1PosTables base_grp, tab0_g, tab1_g;
    swg::M1PosRebindTemplate tpl_grp;
    swg::M1PosRebindScratch scr_grp;
    if (ov_ok && swg::build_m1pos_tables(d0.in, bopt_grp, &base_grp, &berr) &&
        base_grp.xnl_ring_plan->tables.size() == 2u &&
        swg::m1pos_rebind_template_build(d0.in, &base_grp, &tpl_grp, &rwhy) &&
        swg::m1pos_fast_rebind(tpl_grp, d0.in, {}, &tab0_g, &scr_grp, &rwhy) &&
        swg::m1pos_fast_rebind(tpl_grp, d1_rebind_in, {}, &tab1_g, &scr_grp, &rwhy)) {
      const size_t nbin_s = static_cast<size_t>(np) * static_cast<size_t>(d0.in.t.mdc) * static_cast<size_t>(d0.in.t.msc);
      auto solve_single = [&](const std::string& be_s, const swg::M1PosInput& in_s, const swg::M1PosTables& t_s,
                              std::vector<real>* out_v) -> bool {
        auto ex = swg::make_m1pos_exec(be_s, t_s.mode, false, &berr);
        if (!ex) return false;
        swg::TExecSpec sp;
        sp.tab = &t_s.t;
        sp.spcsig = in_s.t.spcsig;
        sp.ncase = 1;
        sp.executor = "levels";
        sp.mapping = (be_s == "cuda") ? "cta" : "thread";
        sp.budget_bytes = swg::m1pos_budget_bytes(
            1, 1, t_s.t.npoint, t_s.t.mdc, t_s.t.msc, t_s.base.ncols_dev, t_s.ws_reals, t_s.t.max_width,
            !t_s.sbot.empty(), !t_s.coslat.empty(), false, false, 0, 0, 0, false, false, false, 1, 53,
            t_s.xnl_plan_bytes);
        swg::M1PosExecOptions eo;
        if (!ex->create_m1pos(sp, t_s, eo, &berr)) return false;
        swg::M1PosSolver sol(in_s, t_s, ex.get(), {}, 1);
        std::vector<real> cols(static_cast<size_t>(t_s.base.ncols_dev) * static_cast<size_t>(np));
        sol.pack_m1cols(in_s.t.compda, cols.data());
        if (!ex->upload_state(0, in_s.t.ac2, nullptr, &berr) || !ex->upload_m1cols(0, cols.data(), &berr) ||
            !sol.begin(&berr) || !sol.run(&berr)) return false;
        out_v->assign(nbin_s, real(0.0f));
        return ex->download_state(0, out_v->data(), nullptr, nullptr, &berr);
      };
      std::vector<real> ref0_cpu, ref1_cpu;
      ov_ok &= solve_single("cpu", d0.in, tab0_only, &ref0_cpu) && solve_single("cpu", d1.in, tab1_indep, &ref1_cpu);
      // Confirm 7.34 m and 7.26 m ACTUALLY produce distinct solutions (non-vacuous probe!)
      ov_ok &= check_cond(compare_vec(ref0_cpu, ref1_cpu).bit_diffs > 0, "R1 non-vacuous: 7.34 m != 7.26 m solutions");

      auto run_gb_pair = [&](const std::string& be, bool test_ptrs_refusal) -> bool {
        std::vector<real> ref0_be = ref0_cpu, ref1_be = ref1_cpu;
        if (be == "cuda") {
          if (!solve_single("cuda", d0.in, tab0_only, &ref0_be) || !solve_single("cuda", d1.in, tab1_indep, &ref1_be)) {
            return false;
          }
#if !SWG_XNL_HOIST_TEST_PROD
          if (compare_vec(ref0_be, ref0_cpu).bit_diffs != 0 || compare_vec(ref1_be, ref1_cpu).bit_diffs != 0) {
            return check_cond(false, "R1 strict CUDA B=1 vs CPU B=1 mismatch");
          }
#endif
        }
        auto ex = swg::make_m1pos_exec(be, base_grp.mode, false, &berr);
        if (!ex) return false;
        swg::TExecSpec sp;
        sp.tab = &base_grp.t;
        sp.spcsig = d0.in.t.spcsig;
        sp.ncase = 3;
        sp.executor = "levels";
        sp.mapping = (be == "cuda") ? "cta" : "thread";
        sp.budget_bytes = swg::m1pos_budget_bytes(
            3, 1, base_grp.t.npoint, base_grp.t.mdc, base_grp.t.msc, base_grp.base.ncols_dev, base_grp.ws_reals,
            base_grp.t.max_width, !base_grp.sbot.empty(), !base_grp.coslat.empty(), false, false, 0, 0, 0, false,
            false, false, 3, 53, base_grp.xnl_plan_bytes);
        swg::M1PosExecOptions eo;
        eo.ndepth = 3;
        eo.nforcing = 1;
        if (!ex->create_m1pos(sp, base_grp, eo, &berr)) return false;
        if (!ex->upload_depth_slot(0, tab0_g, &berr) || !ex->upload_depth_slot(1, tab1_g, &berr) ||
            !ex->upload_depth_slot(2, tab0_g, &berr)) return false;
        if (test_ptrs_refusal) {
          swg::M1PosDepthSlotUpload u{};
          u.sched_token = tab0_g.sched_token;
          u.npoint = tab0_g.t.npoint;
          u.mdc = tab0_g.t.mdc;
          u.msc = tab0_g.t.msc;
          u.ncols_dev = tab0_g.base.ncols_dev;
          u.dep2 = tab0_g.dep2.data();
          u.kwave = tab0_g.t.kwave.data();
          u.cgo = tab0_g.t.cgo.data();
          u.sinh2 = tab0_g.t.sinh2.data();
          u.conv_mask = tab0_g.t.conv_mask.data();
          std::string perr;
          const bool ptrs_ref = !ex->upload_depth_slot_ptrs(1, u, false, &perr) &&
                                (perr.find("unsupported with XNL active") != std::string::npos);
          r2_ptrs_refused_ok = ptrs_ref;
          ok &= check_cond(ptrs_ref, "R2 CUDA upload_depth_slot_ptrs refuses active XNL fail-closed: " + perr);
        }
        swg::M1PosSolveConfig scfg;
        scfg.initial_active = {0, 1};
        swg::M1PosSolver sol(d0.in, base_grp, ex.get(), scfg, 3);
        std::vector<real> cols(static_cast<size_t>(base_grp.base.ncols_dev) * static_cast<size_t>(np));
        sol.pack_m1cols(d0.in.t.compda, cols.data());
        for (int32_t c = 0; c < 3; ++c) {
          if (!ex->upload_state(c, d0.in.t.ac2, nullptr, &berr) || !ex->upload_m1cols(c, cols.data(), &berr)) return false;
        }
        if (!sol.begin(&berr) || !sol.run(&berr)) return false;
        std::vector<real> out0(nbin_s), out1(nbin_s), out2(nbin_s);
        if (!ex->download_state(0, out0.data(), nullptr, nullptr, &berr) ||
            !ex->download_state(1, out1.data(), nullptr, nullptr, &berr) ||
            !ex->download_state(2, out2.data(), nullptr, nullptr, &berr)) return false;
        const int64_t d0_diff = compare_vec(out0, ref0_be).bit_diffs;
        const int64_t d1_diff = compare_vec(out1, ref1_be).bit_diffs;
        const int64_t d2_diff = compare_vec(out2, d0.ac2).bit_diffs;
        return check_cond(d0_diff == 0 && d1_diff == 0 && d2_diff == 0,
                          "R1 " + be + " B=3 G=B overlapping key 73 (7.34/7.26 m) diffs=" +
                              std::to_string(d0_diff) + "/" + std::to_string(d1_diff) + "/" + std::to_string(d2_diff));
      };
      ov_ok &= run_gb_pair("cpu", false);
      if (use_cuda) ov_ok &= run_gb_pair("cuda", true);
    } else {
      ov_ok = false;
      ok &= check_cond(false, "R1 seeded multi-group plan build failed: " + berr + " / " + rwhy);
    }
    r1_overlap_ok = ov_ok;
    ok &= r1_overlap_ok;

    // 5c. R6 B1 / Opus B5: kXnlCrownNonFiniteGuard MUST latch fatal in M1-POS CPU (and CUDA when enabled)!
    {
      auto ex = swg::make_m1pos_exec("cpu", tab0_only.mode, false, &berr);
      bool nf_ok = (ex != nullptr);
      if (nf_ok) {
        swg::TExecSpec sp;
        sp.tab = &tab0_only.t;
        sp.spcsig = d0.in.t.spcsig;
        sp.ncase = 1;
        sp.executor = "levels";
        sp.mapping = "thread";
        sp.budget_bytes = swg::m1pos_budget_bytes(
            1, 1, tab0_only.t.npoint, tab0_only.t.mdc, tab0_only.t.msc, tab0_only.base.ncols_dev, tab0_only.ws_reals,
            tab0_only.t.max_width, !tab0_only.sbot.empty(), !tab0_only.coslat.empty(), false, false, 0, 0, 0, false,
            false, false, 1, 53, tab0_only.xnl_plan_bytes);
        swg::M1PosExecOptions eo;
        nf_ok &= ex->create_m1pos(sp, tab0_only, eo, &berr);
        ex->set_xnl_eval_hook(&inject_nonfinite_cpu_hook, nullptr);
        swg::M1PosSolver sol(d0.in, tab0_only, ex.get(), {}, 1);
        std::vector<real> cols(static_cast<size_t>(tab0_only.base.ncols_dev) * static_cast<size_t>(np));
        sol.pack_m1cols(d0.in.t.compda, cols.data());
        nf_ok &= ex->upload_state(0, d0.in.t.ac2, nullptr, &berr) && ex->upload_m1cols(0, cols.data(), &berr) &&
                 sol.begin(&berr);
        std::string ferr;
        const bool run_failed = !sol.run(&ferr) && (ferr.find("kXnlCrownNonFiniteGuard") != std::string::npos);
        unsigned long long ctmp[swg::kM1NumCounters] = {};
        std::string cerr2;
        const bool latched = !ex->m1_counters(-1, ctmp, &cerr2) &&
                             (cerr2.find("kXnlCrownNonFiniteGuard") != std::string::npos);
        nf_ok &= run_failed && latched;
        ok &= check_cond(nf_ok, "R6 B1 M1-POS CPU kXnlCrownNonFiniteGuard latches fatal: " + ferr);
      }
      r6_nonfinite_ok = nf_ok;
    }
  }

  if (!json_path.empty()) {
    std::ofstream jf(json_path);
    jf << "{\n"
       << "  \"mode\": \"unit\",\n"
       << "  \"mutants\": " << SWG_XNL_HOIST_TEST_MUTANTS << ",\n"
       << "  \"prod\": " << SWG_XNL_HOIST_TEST_PROD << ",\n"
       << "  \"cuda\": " << (use_cuda ? "true" : "false") << ",\n"
       << "  \"kreptx_nonzero_refused\": " << (r_kreptx ? "true" : "false") << ",\n"
       << "  \"kreptx_nonzero_writes_blocked\": " << (wb_kreptx ? "true" : "false") << ",\n"
       << "  \"iq_search_nonzero_refused\": " << (r_iq_search ? "true" : "false") << ",\n"
       << "  \"iq_search_nonzero_writes_blocked\": " << (wb_iq_search ? "true" : "false") << ",\n"
       << "  \"external_xnl4v5_cfg_refused\": " << (r_cfg ? "true" : "false") << ",\n"
       << "  \"external_xnl4v5_cfg_writes_blocked\": " << (wb_cfg ? "true" : "false") << ",\n"
       << "  \"invalid_swg_xnl_mode_refused\": " << (r_mode ? "true" : "false") << ",\n"
       << "  \"invalid_swg_xnl_mode_writes_blocked\": " << (wb_mode ? "true" : "false") << ",\n"
       << "  \"invalid_swg_xnl_lag_refused\": " << (r_lag ? "true" : "false") << ",\n"
       << "  \"invalid_swg_xnl_lag_writes_blocked\": " << (wb_lag ? "true" : "false") << ",\n"
       << "  \"a6_iter_conv_selftest_ok\": " << (a6_selftest_ok ? "true" : "false") << ",\n"
       << "  \"r1_overlap_ok\": " << (r1_overlap_ok ? "true" : "false") << ",\n"
       << "  \"r2_ptrs_refused_ok\": " << (r2_ptrs_refused_ok ? "true" : "false") << ",\n"
       << "  \"r6_nonfinite_fatal_ok\": " << (r6_nonfinite_ok ? "true" : "false") << ",\n"
       << "  \"pass\": " << (ok ? "true" : "false") << "\n"
       << "}\n";
  }

  std::cout << (ok ? "[PASS] All unit & refusal tests passed.\n" : "[FAIL] Unit tests failed.\n");
  return ok ? 0 : 1;
}

#if !SWG_XNL_HOIST_NO_S2
// =========================================================================================================
// 2. S2 Capsule Shadow, Bit-Identity, Permutation, Hook & Mutant Tests
// =========================================================================================================
struct HookWrapCtx {
  swg::s2::XnlHoistEvalFn inner_fn = nullptr;
  void* inner_ctx = nullptr;
  uint64_t calls = 0;
  uint64_t work_items = 0;
};

swg::phys::xnl::XnlPlanStatus hook_eval_wrap(const swg::phys::xnl::XnlHoistLaunchArgs& args, void* backend_ctx,
                                             void* stream_or_null, std::string* err) {
  auto* h = static_cast<HookWrapCtx*>(backend_ctx);
  h->calls += 1ull;
  h->work_items += static_cast<uint64_t>(args.n_work);
  return h->inner_fn(args, h->inner_ctx, stream_or_null, err);
}

int run_s2_capsule(const std::string& cap_csv, const std::string& hot_path, const std::string& sp_path, bool use_cuda,
                   bool use_shadow, int32_t perms, bool expect_emax, bool expect_ursell_skip, bool expect_inlevel,
                   bool test_mutants, bool test_hook, bool test_adversarial, const std::string& json_path) {
  using namespace swg::s2;
  const std::vector<std::string> caps = split_csv(cap_csv);
  if (caps.empty()) {
    std::cerr << "empty --s2-capsule\n";
    return 2;
  }

  std::string err;
  S2Case c{};
  std::vector<real> prev_ac2;
  S2State st_cpu{}, st_cuda{};
  S2IterLog log_cpu{}, log_cuda{};
  S2XnlRunOptions xopt{};
  xopt.enable_hoist = true;
  xopt.enable_shadow = use_shadow;

  uint64_t tot_hoist_pts_cpu = 0, tot_hoist_passes_cpu = 0, tot_inlevel_cpu = 0;
  uint64_t tot_emax_cpu = 0, tot_urs_skip_cpu = 0, tot_shadow_bins_cpu = 0, tot_shadow_mm_cpu = 0;
  uint64_t tot_hoist_pts_cuda = 0, tot_hoist_passes_cuda = 0, tot_inlevel_cuda = 0;
  uint64_t tot_emax_cuda = 0, tot_urs_skip_cuda = 0, tot_shadow_bins_cuda = 0, tot_shadow_mm_cuda = 0;
  uint32_t crown_ev_cpu = 0u, crown_ev_cuda = 0u;
  uint64_t plan_dev_bytes_cuda = 0ull;

  for (size_t si = 0; si < caps.size(); ++si) {
    S2Case step_c{};
    if (!s2_load_capsule_file(caps[si], &step_c, &err)) {
      std::cerr << "s2_load_capsule(" << caps[si] << ") failed: " << err << "\n";
      return 2;
    }
    if (!s2_admissible(step_c, &err)) {
      std::cerr << "s2_admissible(" << caps[si] << ") failed: " << err << "\n";
      return 2;
    }
    if (si > 0 && step_c.p.nstatc == 1) {
      // Verify step-to-step bit-exact chaining: previous step's solved AC2 must equal next capsule's AC1!
      if (!step_c.ac1_init.empty()) {
        const DiffStats dch = compare_vec(prev_ac2, step_c.ac1_init);
        if (dch.bit_diffs != 0) {
          std::cerr << "[FAIL] S2 NSTATC step " << si << " CPU prev_ac2 vs next cap ac1_init bit_diffs="
                    << dch.bit_diffs << "\n";
          return 1;
        }
      }
      step_c.ac1_init = prev_ac2;
    }
    if (!s2_solve_cpu_xnl(step_c, xopt, &st_cpu, &err, 0u, &log_cpu)) {
      std::cerr << "s2_solve_cpu_xnl failed: " << err << "\n";
      return 2;
    }
    tot_hoist_pts_cpu += st_cpu.stats.xnl_hoist_points;
    tot_hoist_passes_cpu += st_cpu.stats.xnl_hoist_passes;
    tot_inlevel_cpu += st_cpu.stats.xnl_inlevel_points;
    tot_emax_cpu += st_cpu.stats.xnl_shadow.points_emax_rescaled;
    tot_urs_skip_cpu += st_cpu.stats.xnl_shadow.points_skipped_ursell;
    tot_shadow_bins_cpu += st_cpu.stats.xnl_shadow.shadow_bins_checked;
    tot_shadow_mm_cpu += st_cpu.stats.xnl_shadow.shadow_mismatch;
    crown_ev_cpu |= st_cpu.stats.xnl_crown_events;

    if (use_cuda) {
      S2Case step_g = step_c;
      if (si > 0 && step_g.p.nstatc == 1) {
        if (!step_g.ac1_init.empty()) {
          const DiffStats dchg = compare_vec(st_cuda.ac2, step_g.ac1_init);
          if (dchg.bit_diffs != 0) {
            std::cerr << "[FAIL] S2 NSTATC step " << si << " CUDA prev_ac2 vs next cap ac1_init bit_diffs="
                      << dchg.bit_diffs << "\n";
            return 1;
          }
        }
        step_g.ac1_init = st_cuda.ac2;
      }
      if (!s2_solve_cuda_xnl(step_g, xopt, &st_cuda, &err, 0u, &log_cuda)) {
        std::cerr << "s2_solve_cuda_xnl failed: " << err << "\n";
        return 2;
      }
      tot_hoist_pts_cuda += st_cuda.stats.xnl_hoist_points;
      tot_hoist_passes_cuda += st_cuda.stats.xnl_hoist_passes;
      tot_inlevel_cuda += st_cuda.stats.xnl_inlevel_points;
      tot_emax_cuda += st_cuda.stats.xnl_shadow.points_emax_rescaled;
      tot_urs_skip_cuda += st_cuda.stats.xnl_shadow.points_skipped_ursell;
      tot_shadow_bins_cuda += st_cuda.stats.xnl_shadow.shadow_bins_checked;
      tot_shadow_mm_cuda += st_cuda.stats.xnl_shadow.shadow_mismatch;
      crown_ev_cuda |= st_cuda.stats.xnl_crown_events;
      if (st_cuda.stats.xnl_plan_device_bytes > plan_dev_bytes_cuda) {
        plan_dev_bytes_cuda = st_cuda.stats.xnl_plan_device_bytes;
      }
    }
    prev_ac2 = st_cpu.ac2;
    c = std::move(step_c);
  }

  bool ok = true;
  int64_t cpu_hot_diffs = 0, cuda_hot_diffs = 0, cuda_cpu_ac2_diffs = 0, cuda_cpu_cd_diffs = 0;
  int64_t perm_diffs = 0;

  if (!hot_path.empty()) {
    std::vector<real> hot_ac2;
    if (!s2_read_swan_hotfile(hot_path, c.p.mxc, c.p.myc, c.p.mcgrd, c.p.mdc, c.p.msc, &hot_ac2, &err)) {
      std::cerr << "s2_read_swan_hotfile failed: " << err << "\n";
      return 2;
    }
    const DiffStats dc = compare_vec(st_cpu.ac2, hot_ac2);
    cpu_hot_diffs = dc.bit_diffs;
    ok &= check_cond(dc.bit_diffs == 0 && dc.nonfinite == 0,
                     "S2 CPU hoisted vs bbd80445 .hot bit_diffs=" + std::to_string(dc.bit_diffs) +
                         " first_idx=" + std::to_string(dc.first_idx));
    if (use_cuda) {
      const DiffStats dg = compare_vec(st_cuda.ac2, hot_ac2);
      cuda_hot_diffs = dg.bit_diffs;
      ok &= check_cond(dg.bit_diffs == 0 && dg.nonfinite == 0,
                       "S2 CUDA hoisted vs bbd80445 .hot bit_diffs=" + std::to_string(dg.bit_diffs) +
                           " first_idx=" + std::to_string(dg.first_idx));
    }
  }

  if (use_cuda) {
    const DiffStats da = compare_vec(st_cuda.ac2, st_cpu.ac2);
    const DiffStats dd = compare_vec(st_cuda.compda, st_cpu.compda);
    cuda_cpu_ac2_diffs = da.bit_diffs;
    cuda_cpu_cd_diffs = dd.bit_diffs;
    ok &= check_cond(da.bit_diffs == 0 && dd.bit_diffs == 0,
                     "S2 CUDA vs CPU hoisted ac2_diffs=" + std::to_string(da.bit_diffs) +
                         " compda_diffs=" + std::to_string(dd.bit_diffs));
  }
  int64_t acc_compared = static_cast<int64_t>(log_cpu.accur.size());
  int64_t acc_diffs = 0;
  int64_t oracle_cd_compared = 0, oracle_cd_diffs = 0;
  int64_t oracle_acc_compared = 0, oracle_acc_diffs = 0;
  if (!sp_path.empty()) {
    SpAttestedRef sp_ref{};
    if (!load_sp_attested_ref(sp_path, &sp_ref, &err)) {
      std::cerr << "load_sp_attested_ref(" << sp_path << ") failed: " << err << "\n";
      return 2;
    }
    const int32_t np_s = c.p.mcgrd;
    const int32_t mcm_s = c.p.mcmvar;
    auto cmp_sp_compda = [&](const std::vector<real>& got) -> int64_t {
      int64_t df = 0;
      if (got.size() != sp_ref.final_compda.size()) return 1;
      for (int32_t j = 1; j <= mcm_s; ++j) {
        if (c.p.isurf == 0 && (j - 1) == c.p.jqb) continue;
        const size_t off = static_cast<size_t>(j - 1) * static_cast<size_t>(np_s);
        for (int32_t k = 0; k < np_s; ++k) {
          if (fbits(got[off + static_cast<size_t>(k)]) != fbits(sp_ref.final_compda[off + static_cast<size_t>(k)])) {
            ++df;
          }
        }
      }
      return df;
    };
    oracle_cd_compared = static_cast<int64_t>(sp_ref.final_compda.size());
    const int64_t cd_cpu_sp = cmp_sp_compda(st_cpu.compda);
    oracle_cd_diffs += cd_cpu_sp;
    if (use_cuda) oracle_cd_diffs += cmp_sp_compda(st_cuda.compda);
    ok &= check_cond(oracle_cd_diffs == 0,
                     "S2 COMPDA vs attested bbd80445 sp.swgsp bit_diffs=" + std::to_string(oracle_cd_diffs));
    // Astra A6: compare EVERY iteration 1..N (complete unique sequence verified in load_sp_attested_ref!) on BOTH CPU & CUDA!
    oracle_acc_compared = static_cast<int64_t>(sp_ref.iter_conv.size());
    const int64_t cpu_sp_acc_diffs =
        compare_sp_conv_all_iters(sp_ref.iter_conv, st_cpu.stats.iters_run, log_cpu.iaccur, log_cpu.nwet, log_cpu.accur);
    oracle_acc_diffs += cpu_sp_acc_diffs;
    if (use_cuda) {
      oracle_acc_diffs += compare_sp_conv_all_iters(sp_ref.iter_conv, st_cuda.stats.iters_run, log_cuda.iaccur,
                                                    log_cuda.nwet, log_cuda.accur);
    }
    ok &= check_cond(oracle_acc_compared > 0 && oracle_acc_diffs == 0,
                     "S2 ALL-iter accuracy_log (" + std::to_string(oracle_acc_compared) +
                         " iters) vs attested bbd80445 sp.swgsp diffs=" + std::to_string(oracle_acc_diffs));
  }
  if (use_cuda) {
    if (st_cpu.stats.iters_run != st_cuda.stats.iters_run || st_cpu.stats.converged != st_cuda.stats.converged ||
        log_cpu.accur.size() != log_cuda.accur.size() || log_cpu.iaccur.size() != log_cuda.iaccur.size() ||
        log_cpu.nwet.size() != log_cuda.nwet.size()) {
      acc_diffs = 1;
    } else {
      for (size_t i = 0; i < log_cpu.accur.size(); ++i) {
        if (log_cpu.iaccur[i] != log_cuda.iaccur[i] || log_cpu.nwet[i] != log_cuda.nwet[i] ||
            fbits(log_cpu.accur[i]) != fbits(log_cuda.accur[i])) {
          ++acc_diffs;
        }
      }
    }
    ok &= check_cond(acc_diffs == 0, "S2 CUDA vs CPU ALL-iter accuracy_log diffs=" + std::to_string(acc_diffs));
  }

  if (use_shadow) {
    ok &= check_cond(tot_shadow_mm_cpu == 0,
                     "S2 CPU shadow_mismatch=" + std::to_string(tot_shadow_mm_cpu));
    if (!expect_inlevel || tot_hoist_pts_cpu > 0) {
      ok &= check_cond(tot_shadow_bins_cpu > 0, "S2 CPU shadow_bins_checked > 0");
    }
    if (use_cuda) {
      ok &= check_cond(tot_shadow_mm_cuda == 0,
                       "S2 CUDA shadow_mismatch=" + std::to_string(tot_shadow_mm_cuda));
      if (!expect_inlevel || tot_hoist_pts_cuda > 0) {
        ok &= check_cond(tot_shadow_bins_cuda > 0, "S2 CUDA shadow_bins_checked > 0");
      }
    }
  }
  if (expect_emax) {
    ok &= check_cond(tot_emax_cpu > 0, "expected active EMAX rescale (cpu=" + std::to_string(tot_emax_cpu) + ")");
    if (use_cuda) {
      ok &= check_cond(tot_emax_cuda == tot_emax_cpu,
                       "CUDA EMAX rescale count matches CPU (" + std::to_string(tot_emax_cuda) + " vs " +
                           std::to_string(tot_emax_cpu) + ")");
    }
  }
  if (expect_ursell_skip) {
    ok &= check_cond(tot_urs_skip_cpu > 0 && tot_hoist_pts_cpu > 0,
                     "expected URSELL flip (skipped=" + std::to_string(tot_urs_skip_cpu) +
                         ", hoisted=" + std::to_string(tot_hoist_pts_cpu) + ")");
    if (use_cuda) {
      ok &= check_cond(tot_urs_skip_cuda == tot_urs_skip_cpu,
                       "CUDA URSELL skip count matches CPU");
    }
  }
  if (tot_hoist_pts_cpu > 0) {
    ok &= check_cond(((crown_ev_cpu & swg::phys::xnl::kXnlCrown2RingRan) != 0u) &&
                         ((crown_ev_cpu & swg::phys::xnl::kXnlCrownPullPFallback) == 0u),
                     "S2 CPU kXnlCrown2RingRan strictly asserted (ev=" + std::to_string(crown_ev_cpu) + ")");
  }
  if (use_cuda && tot_hoist_pts_cuda > 0) {
    ok &= check_cond(((crown_ev_cuda & swg::phys::xnl::kXnlCrown2RingRan) != 0u) &&
                         ((crown_ev_cuda & swg::phys::xnl::kXnlCrownPullPFallback) == 0u),
                     "S2 CUDA kXnlCrown2RingRan strictly asserted (ev=" + std::to_string(crown_ev_cuda) + ")");
  }
  if (expect_inlevel) {
    ok &= check_cond(tot_inlevel_cpu > 0, "expected in-level fallback points > 0");
    if (use_cuda) {
      ok &= check_cond(tot_inlevel_cuda == tot_inlevel_cpu, "CUDA in-level points match CPU");
    }
  }

  // 3-seed point-order permutations
  if (perms > 0 && caps.size() == 1) {
    S2XnlRunOptions popt{};
    popt.enable_hoist = true;
    popt.enable_shadow = false;
    for (int32_t k = 1; k <= perms; ++k) {
      const uint32_t sd = static_cast<uint32_t>(101 * k);
      S2State sp_cpu{};
      if (!s2_solve_cpu_xnl(c, popt, &sp_cpu, &err, sd)) {
        std::cerr << "S2 CPU perm " << k << " failed: " << err << "\n";
        return 2;
      }
      perm_diffs += compare_vec(st_cpu.ac2, sp_cpu.ac2).bit_diffs;
      perm_diffs += compare_vec(st_cpu.compda, sp_cpu.compda).bit_diffs;
      if (use_cuda) {
        S2State sp_cuda{};
        if (!s2_solve_cuda_xnl(c, popt, &sp_cuda, &err, sd)) {
          std::cerr << "S2 CUDA perm " << k << " failed: " << err << "\n";
          return 2;
        }
        perm_diffs += compare_vec(st_cuda.ac2, sp_cuda.ac2).bit_diffs;
        perm_diffs += compare_vec(st_cuda.compda, sp_cuda.compda).bit_diffs;
      }
    }
    ok &= check_cond(perm_diffs == 0, "S2 3-seed permutation bit_diffs=" + std::to_string(perm_diffs));
  }

  // Custom pluggable XnlHoistEvalFn hook verification (wraps Lane A's 2-Ring CPU adapter!)
  if (test_hook && caps.size() == 1) {
    swg::phys::xnl::Xnl2RingCpuAdapter bctx{};
    bctx.plan = c.xnl_ring_plan.get();
    HookWrapCtx hctx{&swg::phys::xnl::Xnl2RingCpuAdapter::eval_hook<false>, &bctx, 0, 0};
    S2XnlRunOptions hopt{};
    hopt.enable_hoist = true;
    hopt.eval_fn = &hook_eval_wrap;
    hopt.eval_ctx = &hctx;
    S2State st_h{};
    ok &= check_cond(s2_solve_cpu_xnl(c, hopt, &st_h, &err, 0u), "S2 custom hook solve ok: " + err);
    ok &= check_cond(hctx.calls > 0 && hctx.calls == st_h.stats.xnl_hoist_passes,
                     "S2 custom hook calls=" + std::to_string(hctx.calls));
    ok &= check_cond((bctx.crown_events_or & swg::phys::xnl::kXnlCrown2RingRan) != 0u,
                     "S2 custom hook 2-Ring telemetry asserted");
    ok &= check_cond(compare_vec(st_h.ac2, st_cpu.ac2).bit_diffs == 0, "S2 custom hook 0 bit diffs");
  }

  // Mutant kills (validation build SWG_XNL_HOIST_TEST_MUTANTS=1)
  int64_t mut106_comp = 0, mut106_mm = 0;
  int64_t mut107_comp = 0, mut107_mm = 0;
  int64_t mut108_comp = 0, mut108_mm = 0;
  if (test_mutants && caps.size() == 1) {
#if SWG_XNL_HOIST_TEST_MUTANTS
    // M1: kXnlCrownMutStaleGen (first prove normal force_stale_gen FAILS CLOSED, then mutant bypasses!)
    {
      S2XnlRunOptions sopt{};
      sopt.enable_hoist = true;
      sopt.force_stale_gen = true;
      S2State st_fail{};
      std::string serr;
      const bool ctrl_refused_cpu = !s2_solve_cpu_xnl(c, sopt, &st_fail, &serr, 0u);
      ok &= check_cond(ctrl_refused_cpu, "S2 CPU stale generation fails closed cleanly");
      bool ctrl_refused_gpu = true;
      if (use_cuda) {
        ctrl_refused_gpu = !s2_solve_cuda_xnl(c, sopt, &st_fail, &serr, 0u);
        ok &= check_cond(ctrl_refused_gpu, "S2 CUDA stale generation fails closed cleanly");
      }
      sopt.crown_mutant = swg::phys::xnl::kXnlCrownMutStaleGen;
      const bool mut_byp_cpu = s2_solve_cpu_xnl(c, sopt, &st_fail, &serr, 0u);
      ok &= check_cond(mut_byp_cpu, "S2 CPU kXnlCrownMutStaleGen bypasses stale guard (mutant witnessed)");
      mut108_comp += 1;
      if (ctrl_refused_cpu && mut_byp_cpu) mut108_mm += 1;
      if (use_cuda) {
        const bool mut_byp_gpu = s2_solve_cuda_xnl(c, sopt, &st_fail, &serr, 0u);
        ok &= check_cond(mut_byp_gpu, "S2 CUDA kXnlCrownMutStaleGen bypasses stale guard (mutant witnessed)");
        mut108_comp += 1;
        if (ctrl_refused_gpu && mut_byp_gpu) mut108_mm += 1;
      }
    }
    // M2: kXnlCrownMutSkipBndStrip
    {
      S2XnlRunOptions bopt{};
      bopt.enable_hoist = true;
      bopt.enable_shadow = true;
      bopt.crown_mutant = swg::phys::xnl::kXnlCrownMutSkipBndStrip;
      S2State st_m{};
      std::string merr;
      const bool ran = s2_solve_cpu_xnl(c, bopt, &st_m, &merr, 0u);
      const int64_t bdiff = ran ? compare_vec(st_m.ac2, st_cpu.ac2).bit_diffs : 1;
      const int64_t mm = (!ran ? 1 : 0) + static_cast<int64_t>(st_m.stats.xnl_shadow.shadow_mismatch) + (ran ? bdiff : 0);
      mut107_comp += static_cast<int64_t>(st_cpu.ac2.size());
      mut107_mm += mm;
      ok &= check_cond(mm > 0, "S2 CPU kXnlCrownMutSkipBndStrip killed");
      if (use_cuda) {
        S2State st_mg{};
        const bool rang = s2_solve_cuda_xnl(c, bopt, &st_mg, &merr, 0u);
        const int64_t bdiffg = rang ? compare_vec(st_mg.ac2, st_cuda.ac2).bit_diffs : 1;
        const int64_t mmg = (!rang ? 1 : 0) + static_cast<int64_t>(st_mg.stats.xnl_shadow.shadow_mismatch) +
                            (rang ? bdiffg : 0);
        mut107_comp += static_cast<int64_t>(st_cuda.ac2.size());
        mut107_mm += mmg;
        ok &= check_cond(mmg > 0, "S2 CUDA kXnlCrownMutSkipBndStrip killed");
      }
    }
    // M3: kXnlCrownMutDropPreRescale (only meaningful when expect_emax is true)
    if (expect_emax) {
      S2XnlRunOptions eopt{};
      eopt.enable_hoist = true;
      eopt.enable_shadow = true;
      eopt.crown_mutant = swg::phys::xnl::kXnlCrownMutDropPreRescale;
      S2State st_m{};
      std::string merr;
      ok &= check_cond(s2_solve_cpu_xnl(c, eopt, &st_m, &merr, 0u), "S2 CPU DropPreRescale ran: " + merr);
      const int64_t ediff_c = compare_vec(st_m.ac2, st_cpu.ac2).bit_diffs;
      mut106_comp += static_cast<int64_t>(st_cpu.ac2.size());
      mut106_mm += ediff_c;
      ok &= check_cond(st_m.stats.xnl_shadow.shadow_mismatch > 0 && ediff_c > 0,
                       "S2 CPU kXnlCrownMutDropPreRescale killed by shadow & AC2 diffs");
      if (use_cuda) {
        S2State st_mg{};
        ok &= check_cond(s2_solve_cuda_xnl(c, eopt, &st_mg, &merr, 0u), "S2 CUDA DropPreRescale ran: " + merr);
        const int64_t ediff_g = compare_vec(st_mg.ac2, st_cuda.ac2).bit_diffs;
        mut106_comp += static_cast<int64_t>(st_cuda.ac2.size());
        mut106_mm += ediff_g;
        ok &= check_cond(st_mg.stats.xnl_shadow.shadow_mismatch > 0 && ediff_g > 0,
                         "S2 CUDA kXnlCrownMutDropPreRescale killed by shadow & AC2 diffs");
      }
    }
#else
    std::cerr << "--test-mutants requires test_xnl_hoist_val (SWG_XNL_HOIST_TEST_MUTANTS=1)\n";
    return 2;
#endif
  }

  // Adversarial R3 (IDIFFR!=0 guard), R4 (tampered ring plan trust), R6 B1 (NonFiniteGuard fatal), R10 (direct refusals)
  bool adv_idiffr_ok = true, adv_tamper_ok = true, adv_nonfinite_ok = true, adv_refusals_ok = true;
  if (test_adversarial && caps.size() == 1) {
    auto sentinel_intact = [](const S2State& st, const std::vector<real>& sent) -> bool {
      return st.ac2.size() == sent.size() && compare_vec(st.ac2, sent).bit_diffs == 0;
    };
    const std::vector<real> sent_ac2(16, real(42.5f));

    // R3 (Fable A3 / Opus A3): IDIFFR != 0 MUST disable S2 hoisting (hoist_pts == 0, inlevel_pts > 0)!
    {
      S2Case c_dif = c;
      c_dif.p.idiffr = 1;
      c_dif.p.pdiffr[0] = real(0.2f);
      c_dif.p.pdiffr[1] = real(1.0f);
      c_dif.p.pdiffr[2] = real(1.0f);
      c_dif.p.diffrac.idiffr = 1;
      c_dif.p.diffrac.smpar = real(0.2f);
      c_dif.p.diffrac.smnum = real(1.0f);
      c_dif.p.diffrac.cgmod = real(1.0f);
      S2XnlRunOptions h_on{}, h_off{};
      h_on.enable_hoist = true;
      h_off.enable_hoist = false;
      S2State sd_c1{}, sd_c0{};
      std::string derr;
      bool dif_ok = s2_solve_cpu_xnl(c_dif, h_on, &sd_c1, &derr, 0u) &&
                    s2_solve_cpu_xnl(c_dif, h_off, &sd_c0, &derr, 0u) &&
                    sd_c1.stats.xnl_hoist_points == 0ull && sd_c1.stats.xnl_inlevel_points > 0ull &&
                    compare_vec(sd_c1.ac2, sd_c0.ac2).bit_diffs == 0;
      if (use_cuda && dif_ok) {
        S2State sd_g1{};
        dif_ok &= s2_solve_cuda_xnl(c_dif, h_on, &sd_g1, &derr, 0u) &&
                  sd_g1.stats.xnl_hoist_points == 0ull && sd_g1.stats.xnl_inlevel_points > 0ull &&
                  compare_vec(sd_g1.ac2, sd_c0.ac2).bit_diffs == 0;
      }
      adv_idiffr_ok = dif_ok;
      ok &= check_cond(dif_ok, "R3 S2 IDIFFR=1 forces hoist_candidate=false (hoist_pts==0, exact in-level): " + derr);
    }

    // R4 (Astra A3): zeroing records[0].zz while keeping plan_hash & tables.size() MUST fail closed & keep sentinel!
    {
      S2Case c_bad = c;
      bool t_ok = (c_bad.xnl_ring_plan != nullptr && !c_bad.xnl_ring_plan->records.empty());
      if (t_ok) {
        auto tampered = std::make_shared<swg::phys::xnl::XnlRingPlanHost>(*c_bad.xnl_ring_plan);
        tampered->records[0].zz = real(0.0f);
        c_bad.xnl_ring_plan = tampered;
        std::string terr;
        S2State st_s{};
        st_s.ac2 = sent_ac2;
        S2XnlRunOptions opt_t{};
        opt_t.enable_hoist = true;
        t_ok &= !s2_admissible(c_bad, &terr);
        t_ok &= !s2_solve_cpu_xnl(c_bad, opt_t, &st_s, &terr, 0u) && sentinel_intact(st_s, sent_ac2);
        if (use_cuda) {
          t_ok &= !s2_solve_cuda_xnl(c_bad, opt_t, &st_s, &terr, 0u) && sentinel_intact(st_s, sent_ac2);
        }
      }
      adv_tamper_ok = t_ok;
      ok &= check_cond(t_ok, "R4 S2 refuses tampered XnlRingPlanHost records[].zz with sentinel AC2 intact");
    }

    // R6 B1 (Fable B1 / Opus B5): kXnlCrownNonFiniteGuard MUST fail closed in S2 CPU & leave sentinel intact!
    {
      S2XnlRunOptions nf_opt{};
      nf_opt.enable_hoist = true;
      nf_opt.eval_fn = &inject_nonfinite_cpu_hook;
      S2State st_s{};
      st_s.ac2 = sent_ac2;
      std::string nferr;
      const bool nf_ref = !s2_solve_cpu_xnl(c, nf_opt, &st_s, &nferr, 0u) &&
                          (nferr.find("kXnlCrownNonFiniteGuard") != std::string::npos) &&
                          sentinel_intact(st_s, sent_ac2);
      adv_nonfinite_ok = nf_ref;
      ok &= check_cond(nf_ref, "R6 B1 S2 CPU kXnlCrownNonFiniteGuard fails closed & preserves sentinel: " + nferr);
    }

    // R10 (Astra A7): direct solve-level refusals (L0314 iq_search, xnl4v5.cfg, mode bogus/fast, lag 2/7)
    {
      auto check_s2_refusal = [&](const S2Case& bad_c, const S2XnlRunOptions& bad_o, const char* tag) -> bool {
        S2State st_s{};
        st_s.ac2 = sent_ac2;
        std::string rerr;
        bool r = !s2_solve_cpu_xnl(bad_c, bad_o, &st_s, &rerr, 0u) && !rerr.empty() && sentinel_intact(st_s, sent_ac2);
        if (use_cuda) {
          rerr.clear();
          r &= !s2_solve_cuda_xnl(bad_c, bad_o, &st_s, &rerr, 0u) && !rerr.empty() && sentinel_intact(st_s, sent_ac2);
        }
        return check_cond(r, std::string("R10 S2 direct solve refusal ") + tag + " (sentinel preserved)");
      };
      bool rf = true;
      {
        S2Case cb = c;
        cb.p.xnl_iq_search = 1;
        rf &= check_s2_refusal(cb, S2XnlRunOptions{}, "xnl_iq_search=1");
      }
      {
        S2Case cb = c;
        cb.p.xnl_cfg.iq_search = 1;
        rf &= check_s2_refusal(cb, S2XnlRunOptions{}, "xnl_cfg.iq_search=1");
      }
      {
        S2Case cb = c;
        cb.p.xnl_cfg_present = 1;
        rf &= check_s2_refusal(cb, S2XnlRunOptions{}, "xnl4v5.cfg");
      }
      for (const char* m : {"bogus", "fast"}) {
        S2XnlRunOptions ob{};
        ob.mode_override = m;
        ob.allow_fast_opt_in = (std::strcmp(m, "fast") == 0);
        rf &= check_s2_refusal(c, ob, m);
      }
      for (const char* lg : {"2", "7"}) {
        S2XnlRunOptions ob{};
        ob.lag_override = lg;
        rf &= check_s2_refusal(c, ob, (std::string("lag=") + lg).c_str());
      }
      adv_refusals_ok = rf;
      ok &= adv_refusals_ok;
    }
  }

  if (!json_path.empty()) {
    std::ofstream jf(json_path);
    jf << "{\n"
       << "  \"mode\": \"s2\",\n"
       << "  \"capsule\": \"" << cap_csv << "\",\n"
       << "  \"iquad\": " << c.p.iquad << ",\n"
       << "  \"ac2_compared\": " << st_cpu.ac2.size() << ",\n"
       << "  \"oracle_ac2_bins_compared\": " << (!hot_path.empty() ? st_cpu.ac2.size() : 0u) << ",\n"
       << "  \"oracle_cpu_ac2_bit_diffs\": " << cpu_hot_diffs << ",\n"
       << "  \"oracle_cuda_ac2_bit_diffs\": " << cuda_hot_diffs << ",\n"
       << "  \"oracle_ac2_bit_diffs\": " << (cpu_hot_diffs + cuda_hot_diffs) << ",\n"
       << "  \"compda_compared\": " << st_cpu.compda.size() << ",\n"
       << "  \"accuracy_compared\": " << acc_compared << ",\n"
       << "  \"accuracy_diffs\": " << acc_diffs << ",\n"
       << "  \"oracle_compda_compared\": " << oracle_cd_compared << ",\n"
       << "  \"oracle_compda_bit_diffs\": " << oracle_cd_diffs << ",\n"
       << "  \"oracle_accuracy_compared\": " << oracle_acc_compared << ",\n"
       << "  \"oracle_accuracy_diffs\": " << oracle_acc_diffs << ",\n"
       << "  \"cpu_hot_bit_diffs\": " << cpu_hot_diffs << ",\n"
       << "  \"cuda_hot_bit_diffs\": " << cuda_hot_diffs << ",\n"
       << "  \"cuda_cpu_ac2_diffs\": " << cuda_cpu_ac2_diffs << ",\n"
       << "  \"cuda_cpu_compda_diffs\": " << cuda_cpu_cd_diffs << ",\n"
       << "  \"cpu_vs_cuda_ac2_regression_diffs\": " << cuda_cpu_ac2_diffs << ",\n"
       << "  \"cpu_vs_cuda_compda_regression_diffs\": " << cuda_cpu_cd_diffs << ",\n"
       << "  \"cpu_vs_cuda_accuracy_regression_diffs\": " << acc_diffs << ",\n"
       << "  \"perm_diffs\": " << perm_diffs << ",\n"
       << "  \"cpu_hoist_passes\": " << tot_hoist_passes_cpu << ",\n"
       << "  \"cpu_hoist_points\": " << tot_hoist_pts_cpu << ",\n"
       << "  \"cpu_inlevel_points\": " << tot_inlevel_cpu << ",\n"
       << "  \"cpu_emax_rescaled\": " << tot_emax_cpu << ",\n"
       << "  \"cpu_ursell_skipped\": " << tot_urs_skip_cpu << ",\n"
       << "  \"cpu_shadow_bins\": " << tot_shadow_bins_cpu << ",\n"
       << "  \"cpu_shadow_mismatch\": " << tot_shadow_mm_cpu << ",\n"
       << "  \"cuda_hoist_passes\": " << tot_hoist_passes_cuda << ",\n"
       << "  \"cuda_hoist_points\": " << tot_hoist_pts_cuda << ",\n"
       << "  \"cuda_inlevel_points\": " << tot_inlevel_cuda << ",\n"
       << "  \"cuda_emax_rescaled\": " << tot_emax_cuda << ",\n"
       << "  \"cuda_ursell_skipped\": " << tot_urs_skip_cuda << ",\n"
       << "  \"cuda_shadow_bins\": " << tot_shadow_bins_cuda << ",\n"
       << "  \"cuda_shadow_mismatch\": " << tot_shadow_mm_cuda << ",\n"
       << "  \"cpu_crown_events\": " << crown_ev_cpu << ",\n"
       << "  \"cuda_crown_events\": " << crown_ev_cuda << ",\n"
       << "  \"cuda_plan_device_bytes\": " << plan_dev_bytes_cuda << ",\n"
       << "  \"adv_idiffr_ok\": " << (adv_idiffr_ok ? "true" : "false") << ",\n"
       << "  \"adv_tamper_ok\": " << (adv_tamper_ok ? "true" : "false") << ",\n"
       << "  \"adv_nonfinite_ok\": " << (adv_nonfinite_ok ? "true" : "false") << ",\n"
       << "  \"adv_refusals_ok\": " << (adv_refusals_ok ? "true" : "false") << ",\n"
       << "  \"mut_106_compared\": " << mut106_comp << ",\n"
       << "  \"mut_106_mismatches\": " << mut106_mm << ",\n"
       << "  \"mut_107_compared\": " << mut107_comp << ",\n"
       << "  \"mut_107_mismatches\": " << mut107_mm << ",\n"
       << "  \"mut_108_compared\": " << mut108_comp << ",\n"
       << "  \"mut_108_mismatches\": " << mut108_mm << ",\n"
       << "  \"pass\": " << (ok ? "true" : "false") << "\n"
       << "}\n";
  }

  std::cout << (ok ? "[PASS]" : "[FAIL]") << " S2 cap=" << cap_csv << " cpu_hot_diffs=" << cpu_hot_diffs
            << " cuda_hot_diffs=" << cuda_hot_diffs << " shadow_mm=" << tot_shadow_mm_cpu << "/" << tot_shadow_mm_cuda
            << " hoist_pts=" << tot_hoist_pts_cpu << " emax=" << tot_emax_cpu << " urs_skip=" << tot_urs_skip_cpu
            << " inlevel=" << tot_inlevel_cpu << " perm_diffs=" << perm_diffs << "\n";
  return ok ? 0 : 1;
}
#endif  // !SWG_XNL_HOIST_NO_S2

// =========================================================================================================
// 3. M1-POS kSmemMemnl4 Multi-Iter E2E (B=1 & B=4/8 Mixed Batch, G=B, active_cases[], VRAM Refusal, Mutants)
// =========================================================================================================
bool run_m1pos_once(const std::string& backend, bool mutants, const swg::M1PosInput& in, const swg::M1PosTables& tab,
                    int32_t ncase, bool g_eq_b, const std::vector<const swg::M1PosTables*>& slot_tabs,
                    const std::vector<std::vector<real>>& init_ac2, const std::vector<int32_t>& active_init,
                    std::vector<std::vector<real>>* out_ac2, uint64_t* out_gen, bool* out_xnl_active,
                    unsigned long long out_cnt[swg::kM1NumCounters], bool force_stale, int32_t crown_mut,
                    swg::M1PosXnlEvalFn hook_fn, void* hook_ctx, uint64_t budget_override, std::string* err,
                    uint32_t* out_crown_ev = nullptr, uint64_t* out_plan_bytes = nullptr,
                    std::vector<real>* out_cols0 = nullptr, std::vector<swg::TIterRecord>* out_log0 = nullptr,
                    std::vector<real>* out_full_compda0 = nullptr,
                    const std::vector<const float*>& slot_compdas = {}) {
  auto ex = swg::make_m1pos_exec(backend, tab.mode, mutants, err);
  if (!ex) return false;

  swg::TExecSpec spec;
  spec.tab = &tab.t;
  spec.spcsig = in.t.spcsig;
  spec.ncase = ncase;
  spec.ac1 = (in.t.nstatc == 1 && in.t.itermx > 1);
  spec.executor = "levels";
  spec.mapping = (backend == "cuda") ? "cta" : "thread";
  const int32_t ndepth = g_eq_b ? ncase : 1;
  const int32_t nforcing = (g_eq_b && tab.base.iwind != 0) ? ncase : 1;
  spec.budget_bytes =
      budget_override > 0
          ? budget_override
          : swg::m1pos_budget_bytes(ncase, nforcing, tab.t.npoint, tab.t.mdc, tab.t.msc, tab.base.ncols_dev,
                                    tab.ws_reals, tab.t.max_width, !tab.sbot.empty(), !tab.coslat.empty(),
                                    tab.base.iwind != 0, tab.forcing.frozen_p_ok, tab.base.itriad,
                                    tab.base.triad.msc4d, static_cast<int32_t>(tab.af11.size()), spec.ac1,
                                    tab.has_dyndep_itfre, tab.has_sl, ndepth, tab.base.iquad, tab.xnl_plan_bytes);

  swg::M1PosExecOptions eopt;
  eopt.ndepth = ndepth;
  eopt.nforcing = nforcing;
  if (!ex->create_m1pos(spec, tab, eopt, err)) return false;

  if (crown_mut != swg::phys::xnl::kXnlCrownMutNone) {
    if (!ex->set_xnl_crown_mutant(crown_mut, err)) return false;
  }
  if (force_stale) ex->set_xnl_force_stale_gen(true);
  if (hook_fn) ex->set_xnl_eval_hook(hook_fn, hook_ctx);

  if (g_eq_b) {
    for (int32_t c = 0; c < ncase; ++c) {
      if (!ex->upload_depth_slot(c, *slot_tabs[static_cast<size_t>(c)], err)) return false;
      if (tab.base.iwind != 0 && !ex->upload_forcing(c, slot_tabs[static_cast<size_t>(c)]->forcing, err)) return false;
    }
  }

  swg::M1PosSolveConfig scfg;
  scfg.initial_active = active_init;
  swg::M1PosSolver solver(in, tab, ex.get(), scfg, ncase);
  std::vector<real> devcols(static_cast<size_t>(tab.base.ncols_dev) * static_cast<size_t>(tab.t.npoint));
  if (slot_compdas.empty()) {
    solver.pack_m1cols(in.t.compda, devcols.data());
  }

  for (int32_t c = 0; c < ncase; ++c) {
    const real* ac = init_ac2[static_cast<size_t>(c)].data();
    if (!slot_compdas.empty()) {
      const float* cd_c = slot_compdas[static_cast<size_t>(c)] ? slot_compdas[static_cast<size_t>(c)] : in.t.compda;
      solver.pack_m1cols(cd_c, devcols.data());
    }
    if (!ex->upload_state(c, ac, spec.ac1 ? ac : nullptr, err)) return false;
    if (!ex->upload_m1cols(c, devcols.data(), err)) return false;
  }
  if (!solver.begin(err)) return false;
  const bool run_ok = solver.run(err);
  if (out_cnt) {
    (void)ex->m1_counters(-1, out_cnt, err);
  }
  if (!run_ok) return false;

  const size_t nbin = static_cast<size_t>(tab.t.npoint) * static_cast<size_t>(tab.t.mdc) * static_cast<size_t>(tab.t.msc);
  out_ac2->resize(static_cast<size_t>(ncase));
  for (int32_t c = 0; c < ncase; ++c) {
    (*out_ac2)[static_cast<size_t>(c)].assign(nbin, real(0.0f));
    if (!ex->download_state(c, (*out_ac2)[static_cast<size_t>(c)].data(), nullptr, nullptr, err)) return false;
  }
  if (out_cols0 && ncase > 0) {
    out_cols0->assign(static_cast<size_t>(tab.base.ncols_dev) * static_cast<size_t>(tab.t.npoint), real(0.0f));
    if (!ex->download_m1cols(0, out_cols0->data(), err)) return false;
  }
  if (out_full_compda0 && ncase > 0) {
    std::vector<real> tmp_cols(static_cast<size_t>(tab.base.ncols_dev) * static_cast<size_t>(tab.t.npoint), real(0.0f));
    if (!ex->download_m1cols(0, tmp_cols.data(), err)) return false;
    out_full_compda0->assign(in.t.compda, in.t.compda + static_cast<size_t>(in.t.mcmvar) * static_cast<size_t>(in.t.mcgrd));
    if (!solver.materialize(0, tmp_cols.data(), solver.iters_begun(0), solver.iters_done(0), out_full_compda0->data(), err)) {
      return false;
    }
  }
  if (out_log0 && ncase > 0) {
    *out_log0 = solver.log(0);
  }
  if (out_gen) *out_gen = ex->xnl_generation();
  if (out_xnl_active) *out_xnl_active = ex->xnl_memnl4_active();
  if (out_crown_ev) *out_crown_ev = ex->xnl_crown_events();
  if (out_plan_bytes) *out_plan_bytes = ex->xnl_plan_device_bytes();
  if (out_cnt) {
    if (!ex->m1_counters(-1, out_cnt, err)) return false;
  }
  return true;
}

int run_m1pos_capsule(const std::string& cap_path, const std::string& hot_path, const std::string& sp_path,
                      const std::string& batch_caps_csv, const std::string& batch_hots_csv, bool use_cuda,
                      int32_t batch_n, bool test_g_eq_b, bool test_mutants, bool test_vram_refusal,
                      const std::string& json_path) {
  std::string err;
  swg::Capsule cap;
  if (!cap.load(cap_path, &err)) {
    std::cerr << "Capsule::load(" << cap_path << ") failed: " << err << "\n";
    return 2;
  }
  swg::M1PosInput in;
  if (!swg::load_m1pos_input(swg::CapsuleSource(cap), &in, &err)) {
    std::cerr << "load_m1pos_input failed: " << err << "\n";
    return 2;
  }

  bool ok = true;
  std::string why;
  const bool expect_rel_admit = (in.t.nstatc == 0 && in.t.icond != 4 && in.t.dyndep == 0 &&
                                 in.t.propsc != 3 && in.t.kspher == 0);
  if (expect_rel_admit) {
    ok &= check_cond(swg::m1pos_admissible_for_status(in, swg::FeatureStatus::GpuValidated, &why),
                     "M1-POS GpuValidated admits stationary PRECOR IQUAD=" + std::to_string(in.t.iquad) + ": " + why);
  } else {
    ok &= check_cond(!swg::m1pos_admissible_for_status(in, swg::FeatureStatus::GpuValidated, &why),
                     "M1-POS GpuValidated refuses ICOND=4/NSTATC=1/DYNDEP/PROPSC=3/KSPHER>0 IQUAD=" +
                         std::to_string(in.t.iquad));
  }
  ok &= check_cond(swg::m1pos_admissible_for_status(in, swg::FeatureStatus::GpuImplemented, &why),
                   "M1-POS GpuImplemented admits IQUAD=" + std::to_string(in.t.iquad) + ": " + why);

  swg::M1PosTables tab;
  swg::M1PosBuildOptions bopt;
  if (!swg::build_m1pos_tables(in, bopt, &tab, &err)) {
    std::cerr << "build_m1pos_tables failed: " << err << "\n";
    return 2;
  }
  ok &= check_cond(tab.has_xnl && tab.mode == swg::kM1ModeFast, "tab.has_xnl && kM1ModeFast");

  const size_t nbin = static_cast<size_t>(tab.t.npoint) * static_cast<size_t>(tab.t.mdc) * static_cast<size_t>(tab.t.msc);
  std::vector<real> ac2_0(in.t.ac2, in.t.ac2 + nbin);

  // 1. B=1 CPU and CUDA vs bbd80445 .hot + attested COMPDA + accuracy_log
  std::vector<std::vector<real>> cpu_b1, cuda_b1;
  std::vector<real> cpu_cols0, cuda_cols0, cpu_full_cd0, cuda_full_cd0;
  std::vector<swg::TIterRecord> cpu_log0, cuda_log0;
  uint64_t cpu_gen = 0, cuda_gen = 0, cuda_plan_bytes = 0;
  uint32_t cpu_crown_ev = 0u, cuda_crown_ev = 0u;
  bool cpu_xact = false, cuda_xact = false;
  unsigned long long cpu_cnt[swg::kM1NumCounters] = {}, cuda_cnt[swg::kM1NumCounters] = {};
  const bool use_mut = (SWG_XNL_HOIST_TEST_MUTANTS != 0);

  if (!run_m1pos_once("cpu", use_mut, in, tab, 1, false, {&tab}, {ac2_0}, {}, &cpu_b1, &cpu_gen, &cpu_xact, cpu_cnt,
                      false, 0, nullptr, nullptr, 0, &err, &cpu_crown_ev, nullptr, &cpu_cols0, &cpu_log0,
                      &cpu_full_cd0)) {
    std::cerr << "M1-POS CPU B=1 failed: " << err << "\n";
    return 2;
  }
  ok &= check_cond(cpu_xact && cpu_gen > 0, "M1-POS CPU xnl_memnl4_active && gen>0");
  ok &= check_cond(((cpu_crown_ev & swg::phys::xnl::kXnlCrown2RingRan) != 0u) &&
                       ((cpu_crown_ev & swg::phys::xnl::kXnlCrownPullPFallback) == 0u),
                   "M1-POS CPU kXnlCrown2RingRan strictly asserted (ev=" + std::to_string(cpu_crown_ev) + ")");
  ok &= check_cond(swg::m1pos_uncovered_events(cpu_cnt).empty(),
                   "M1-POS CPU 0 uncovered events: " + swg::m1pos_uncovered_events(cpu_cnt));

  if (use_cuda) {
    if (!run_m1pos_once("cuda", use_mut, in, tab, 1, false, {&tab}, {ac2_0}, {}, &cuda_b1, &cuda_gen, &cuda_xact,
                        cuda_cnt, false, 0, nullptr, nullptr, 0, &err, &cuda_crown_ev, &cuda_plan_bytes, &cuda_cols0,
                        &cuda_log0, &cuda_full_cd0)) {
      std::cerr << "M1-POS CUDA B=1 failed: " << err << "\n";
      return 2;
    }
    ok &= check_cond(cuda_xact && cuda_gen > 0, "M1-POS CUDA xnl_memnl4_active && gen>0");
    ok &= check_cond(((cuda_crown_ev & swg::phys::xnl::kXnlCrown2RingRan) != 0u) &&
                         ((cuda_crown_ev & swg::phys::xnl::kXnlCrownPullPFallback) == 0u),
                     "M1-POS CUDA kXnlCrown2RingRan strictly asserted (ev=" + std::to_string(cuda_crown_ev) + ")");
    ok &= check_cond(swg::m1pos_uncovered_events(cuda_cnt).empty(),
                     "M1-POS CUDA 0 uncovered events: " + swg::m1pos_uncovered_events(cuda_cnt));
  }

  int64_t cpu_hot_diffs = 0, cuda_hot_diffs = 0, cuda_cpu_diffs = 0, cuda_cpu_compda_diffs = 0;
  int64_t acc_diffs = 0, batch_diffs = 0;
  int64_t oracle_ac2_bins = 0, oracle_cpu_ac2_diffs = 0, oracle_cuda_ac2_diffs = 0;
  int64_t batch_oracle_slots = 0, batch_oracle_cpu_diffs = 0, batch_oracle_cuda_diffs = 0;
  int64_t batch_inactive_diffs = 0, batch_cpu_cuda_reg_diffs = 0;
  int64_t oracle_cd_compared = 0, oracle_cd_diffs = 0;
  int64_t oracle_acc_compared = 0, oracle_acc_diffs = 0;
  if (!sp_path.empty()) {
    SpAttestedRef sp_ref{};
    if (!load_sp_attested_ref(sp_path, &sp_ref, &err)) {
      std::cerr << "load_sp_attested_ref(" << sp_path << ") failed: " << err << "\n";
      return 2;
    }
    const int32_t np_m = in.t.mcgrd;
    const int32_t mcm_m = in.t.mcmvar;
    auto cmp_m1_sp_cd = [&](const std::vector<real>& got) -> int64_t {
      int64_t df = 0;
      if (got.size() != sp_ref.final_compda.size()) return 1;
      for (int32_t j = 1; j <= mcm_m; ++j) {
        if (j == 1 && tab.base.dsxs_fast != 0) continue;
        if (in.t.isurf == 0 && j == in.t.jqb) continue;
        const size_t off = static_cast<size_t>(j - 1) * static_cast<size_t>(np_m);
        for (int32_t k = 0; k < np_m; ++k) {
          if (fbits(got[off + static_cast<size_t>(k)]) != fbits(sp_ref.final_compda[off + static_cast<size_t>(k)])) {
            ++df;
          }
        }
      }
      return df;
    };
    oracle_cd_compared = static_cast<int64_t>(sp_ref.final_compda.size());
    oracle_cd_diffs += cmp_m1_sp_cd(cpu_full_cd0);
    if (use_cuda) oracle_cd_diffs += cmp_m1_sp_cd(cuda_full_cd0);
    ok &= check_cond(oracle_cd_diffs == 0,
                     "M1-POS COMPDA vs attested bbd80445 sp.swgsp bit_diffs=" + std::to_string(oracle_cd_diffs));
    // Astra A6: compare EVERY iteration 1..N via compare_sp_conv_all_iters on BOTH CPU and CUDA!
    oracle_acc_compared = static_cast<int64_t>(sp_ref.iter_conv.size());
    auto cmp_m1_sp_acc = [&](const std::vector<swg::TIterRecord>& lg) -> int64_t {
      std::vector<int32_t> iacc, nwet;
      std::vector<real> acc;
      iacc.reserve(lg.size());
      nwet.reserve(lg.size());
      acc.reserve(lg.size());
      for (const auto& rec : lg) {
        iacc.push_back(rec.iaccur);
        nwet.push_back(rec.wetgrd);
        acc.push_back(rec.accur);
      }
      return compare_sp_conv_all_iters(sp_ref.iter_conv, static_cast<int32_t>(lg.size()), iacc, nwet, acc);
    };
    oracle_acc_diffs += cmp_m1_sp_acc(cpu_log0);
    if (use_cuda) oracle_acc_diffs += cmp_m1_sp_acc(cuda_log0);
    ok &= check_cond(oracle_acc_compared > 0 && oracle_acc_diffs == 0,
                     "M1-POS ALL-iter accuracy_log (" + std::to_string(oracle_acc_compared) +
                         " iters) vs attested bbd80445 sp.swgsp diffs=" + std::to_string(oracle_acc_diffs));
  }
#if !SWG_XNL_HOIST_NO_S2
  if (!hot_path.empty()) {
    std::vector<real> hot_ac2;
    if (!swg::s2::s2_read_swan_hotfile(hot_path, in.t.mxc, in.t.myc, in.t.mcgrd, in.t.mdc, in.t.msc, &hot_ac2, &err)) {
      std::cerr << "s2_read_swan_hotfile failed: " << err << "\n";
      return 2;
    }
    oracle_ac2_bins += static_cast<int64_t>(nbin);
    const DiffStats dc = compare_vec(cpu_b1[0], hot_ac2);
    cpu_hot_diffs = dc.bit_diffs;
    oracle_cpu_ac2_diffs += dc.bit_diffs;
    ok &= check_cond(dc.bit_diffs == 0 && dc.nonfinite == 0,
                     "M1-POS CPU B=1 vs bbd80445 .hot bit_diffs=" + std::to_string(dc.bit_diffs) +
                         " first_idx=" + std::to_string(dc.first_idx));
    if (use_cuda) {
      const DiffStats dg = compare_vec(cuda_b1[0], hot_ac2);
      cuda_hot_diffs = dg.bit_diffs;
      oracle_cuda_ac2_diffs += dg.bit_diffs;
      ok &= check_cond(dg.bit_diffs == 0 && dg.nonfinite == 0,
                       "M1-POS CUDA B=1 vs bbd80445 .hot bit_diffs=" + std::to_string(dg.bit_diffs) +
                           " first_idx=" + std::to_string(dg.first_idx));
    }
  }
#else
  (void)hot_path;
#endif
  if (use_cuda) {
    const DiffStats dcg = compare_vec(cuda_b1[0], cpu_b1[0]);
    const DiffStats dcd = compare_vec(cuda_cols0, cpu_cols0);
    cuda_cpu_diffs = dcg.bit_diffs;
    cuda_cpu_compda_diffs = dcd.bit_diffs;
    ok &= check_cond(dcg.bit_diffs == 0 && dcd.bit_diffs == 0,
                     "M1-POS CUDA vs CPU B=1 bit_diffs=" + std::to_string(dcg.bit_diffs) +
                         " compda_diffs=" + std::to_string(dcd.bit_diffs));
    if (cuda_log0.size() != cpu_log0.size()) {
      acc_diffs = 1;
    } else {
      for (size_t i = 0; i < cpu_log0.size(); ++i) {
        if (std::memcmp(&cuda_log0[i], &cpu_log0[i], sizeof(swg::TIterRecord)) != 0) ++acc_diffs;
      }
    }
    ok &= check_cond(acc_diffs == 0, "M1-POS CUDA vs CPU accuracy_log diffs=" + std::to_string(acc_diffs));
  }

  // 2. Mixed batch B=batch_n (with active_cases[] subsetting + optional G=B distinct depth slots!)
  //    Astra A5: when --batch-caps & --batch-hots are given, EVERY active slot 0..batch_n-2 uses its OWN
  //    real SWAN capsule input and is compared on BOTH CPU and CUDA directly against its OWN pristine
  //    bbd80445 oracle hotfile (NEVER port-CPU singles as oracle evidence)!
  if (batch_n > 1) {
    const std::vector<std::string> b_caps = split_csv(batch_caps_csv);
    const std::vector<std::string> b_hots = split_csv(batch_hots_csv);
    const bool use_oracle_batch = (!b_caps.empty() || !b_hots.empty());
    std::vector<int32_t> act_list;
    for (int32_t c = 0; c < batch_n - 1; ++c) act_list.push_back(c);

    std::vector<std::vector<real>> init_b(static_cast<size_t>(batch_n));
    std::vector<const float*> slot_compdas(static_cast<size_t>(batch_n), in.t.compda);
    std::vector<swg::M1PosTables> g_tabs;
    std::vector<const swg::M1PosTables*> slot_ptrs;
    std::vector<std::vector<float>> g_compdas;
    bool use_gb = false;
    swg::M1PosTables base_for_batch = tab;

    if (use_oracle_batch) {
#if SWG_XNL_HOIST_NO_S2
      std::cerr << "--batch-hots requires s2_read_swan_hotfile (non-prod build)\n";
      return 2;
#else
      std::vector<swg::Capsule> slot_caps;
      std::vector<swg::M1PosInput> slot_ins;
      std::vector<std::vector<real>> slot_oracle_hots;
      if (static_cast<int32_t>(b_caps.size()) != batch_n - 1 || static_cast<int32_t>(b_hots.size()) != batch_n - 1) {
        std::cerr << "[FAIL] --batch-caps (" << b_caps.size() << ") and --batch-hots (" << b_hots.size()
                  << ") must each supply exact batch_n-1=" << (batch_n - 1) << " active slots\n";
        return 2;
      }
      slot_caps.resize(static_cast<size_t>(batch_n - 1));
      slot_ins.resize(static_cast<size_t>(batch_n - 1));
      slot_oracle_hots.resize(static_cast<size_t>(batch_n - 1));
      for (int32_t c = 0; c < batch_n - 1; ++c) {
        if (!slot_caps[static_cast<size_t>(c)].load(b_caps[static_cast<size_t>(c)], &err) ||
            !swg::load_m1pos_input(swg::CapsuleSource(slot_caps[static_cast<size_t>(c)]),
                                   &slot_ins[static_cast<size_t>(c)], &err)) {
          std::cerr << "load active slot " << c << " capsule failed: " << err << "\n";
          return 2;
        }
        if (!swg::s2::s2_read_swan_hotfile(b_hots[static_cast<size_t>(c)], in.t.mxc, in.t.myc, in.t.mcgrd, in.t.mdc,
                                           in.t.msc, &slot_oracle_hots[static_cast<size_t>(c)], &err)) {
          std::cerr << "read active slot " << c << " oracle hotfile failed: " << err << "\n";
          return 2;
        }
        init_b[static_cast<size_t>(c)].assign(slot_ins[static_cast<size_t>(c)].t.ac2,
                                              slot_ins[static_cast<size_t>(c)].t.ac2 + nbin);
        slot_compdas[static_cast<size_t>(c)] = slot_ins[static_cast<size_t>(c)].t.compda;
        if (c > 0) {
          const int64_t sep = compare_vec(slot_oracle_hots[static_cast<size_t>(c)], slot_oracle_hots[0]).bit_diffs;
          ok &= check_cond(sep > 0, "A5 non-vacuous: active slot " + std::to_string(c) +
                                        " pristine bbd80445 hot differs from slot 0 (" + std::to_string(sep) + " bins)");
        }
      }
      // Inactive slot batch_n-1 gets a distinct sentinel AC2 pattern -> MUST remain 100% untouched!
      init_b[static_cast<size_t>(batch_n - 1)].assign(nbin, real(7.25f));
      slot_compdas[static_cast<size_t>(batch_n - 1)] = in.t.compda;

      if (test_g_eq_b) {
        swg::M1PosBuildOptions bopt_gb;
        for (int32_t c = 1; c < batch_n - 1; ++c) {
          const float* dep_c = slot_ins[static_cast<size_t>(c)].t.col(slot_ins[static_cast<size_t>(c)].t.jdp2);
          bopt_gb.xnl_extra_depth_groups.emplace_back(dep_c + 1, dep_c + in.t.mcgrd);
        }
        if (!swg::build_m1pos_tables(in, bopt_gb, &base_for_batch, &err)) {
          std::cerr << "[FAIL] Requested G=B build_m1pos_tables failed (no silent G=1 fallback): " << err << "\n";
          return 2;
        }
        swg::M1PosRebindTemplate tpl;
        if (!swg::m1pos_rebind_template_build(in, &base_for_batch, &tpl, &why)) {
          std::cerr << "[FAIL] Requested G=B m1pos_rebind_template_build failed (no silent G=1 fallback): " << why << "\n";
          return 2;
        }
        g_tabs.resize(static_cast<size_t>(batch_n));
        swg::M1PosRebindScratch scr;
        for (int32_t c = 0; c < batch_n; ++c) {
          swg::M1PosInput in_c = in;
          if (c < batch_n - 1) {
            in_c.t.compda = slot_ins[static_cast<size_t>(c)].t.compda;
            in_c.t.ac2 = slot_ins[static_cast<size_t>(c)].t.ac2;
          }
          if (!swg::m1pos_fast_rebind(tpl, in_c, {}, &g_tabs[static_cast<size_t>(c)], &scr, &why)) {
            std::cerr << "[FAIL] Requested G=B m1pos_fast_rebind failed for slot " << c << ": " << why << "\n";
            return 2;
          }
          slot_ptrs.push_back(&g_tabs[static_cast<size_t>(c)]);
        }
        use_gb = true;
      } else {
        slot_ptrs.assign(static_cast<size_t>(batch_n), &tab);
        base_for_batch = tab;
      }

      std::vector<std::vector<real>> batch_cpu, batch_cuda;
      if (!run_m1pos_once("cpu", use_mut, in, base_for_batch, batch_n, use_gb, slot_ptrs, init_b, act_list, &batch_cpu,
                          nullptr, nullptr, nullptr, false, 0, nullptr, nullptr, 0, &err, nullptr, nullptr, nullptr,
                          nullptr, nullptr, slot_compdas)) {
        std::cerr << "M1-POS CPU batch failed: " << err << "\n";
        return 2;
      }
      for (int32_t c = 0; c < batch_n - 1; ++c) {
        const DiffStats d_o = compare_vec(batch_cpu[static_cast<size_t>(c)], slot_oracle_hots[static_cast<size_t>(c)]);
        batch_oracle_cpu_diffs += d_o.bit_diffs;
        oracle_cpu_ac2_diffs += d_o.bit_diffs;
        oracle_ac2_bins += static_cast<int64_t>(nbin);
      }
      batch_oracle_slots = batch_n - 1;
      batch_inactive_diffs +=
          compare_vec(batch_cpu[static_cast<size_t>(batch_n - 1)], init_b[static_cast<size_t>(batch_n - 1)]).bit_diffs;

      if (use_cuda) {
        if (!run_m1pos_once("cuda", use_mut, in, base_for_batch, batch_n, use_gb, slot_ptrs, init_b, act_list,
                            &batch_cuda, nullptr, nullptr, nullptr, false, 0, nullptr, nullptr, 0, &err, nullptr,
                            nullptr, nullptr, nullptr, nullptr, slot_compdas)) {
          std::cerr << "M1-POS CUDA batch failed: " << err << "\n";
          return 2;
        }
        for (int32_t c = 0; c < batch_n - 1; ++c) {
          const DiffStats d_o =
              compare_vec(batch_cuda[static_cast<size_t>(c)], slot_oracle_hots[static_cast<size_t>(c)]);
          batch_oracle_cuda_diffs += d_o.bit_diffs;
          oracle_cuda_ac2_diffs += d_o.bit_diffs;
          batch_cpu_cuda_reg_diffs +=
              compare_vec(batch_cuda[static_cast<size_t>(c)], batch_cpu[static_cast<size_t>(c)]).bit_diffs;
        }
        batch_inactive_diffs +=
            compare_vec(batch_cuda[static_cast<size_t>(batch_n - 1)], init_b[static_cast<size_t>(batch_n - 1)])
                .bit_diffs;
      }
      batch_diffs = batch_oracle_cpu_diffs + batch_oracle_cuda_diffs + batch_inactive_diffs;
      ok &= check_cond(batch_oracle_cpu_diffs == 0 && batch_oracle_cuda_diffs == 0 && batch_inactive_diffs == 0 &&
                           batch_cpu_cuda_reg_diffs == 0,
                       "M1-POS B=" + std::to_string(batch_n) + (use_gb ? " G=B" : " G=1") + " ALL " +
                           std::to_string(batch_oracle_slots) + " active slots vs pristine bbd80445 hotfiles: cpu=" +
                           std::to_string(batch_oracle_cpu_diffs) + " cuda=" + std::to_string(batch_oracle_cuda_diffs) +
                           " inactive=" + std::to_string(batch_inactive_diffs) +
                           " reg_cpu_cuda=" + std::to_string(batch_cpu_cuda_reg_diffs));
#endif
    } else {
      // Fallback self-consistency batch (used only by quick compute-sanitizer invocations without --batch-hots):
      for (int32_t c = 0; c < batch_n; ++c) {
        init_b[static_cast<size_t>(c)] = ac2_0;
        const float scale = 1.0f + 0.1f * static_cast<float>(c);
        for (size_t i = 0; i < nbin; ++i) init_b[static_cast<size_t>(c)][i] = ac2_0[i] * scale;
      }
      if (test_g_eq_b) {
        swg::M1PosBuildOptions bopt_gb;
        const float* base_dep2 = in.t.col(in.t.jdp2);
        for (int32_t c = 1; c < batch_n; ++c) {
          const float dmul = 1.0f + 0.02f * static_cast<float>(c);
          std::vector<real> grp_deps;
          grp_deps.reserve(static_cast<size_t>(in.t.mcgrd > 1 ? in.t.mcgrd - 1 : 0));
          for (int32_t k = 1; k < in.t.mcgrd; ++k) grp_deps.push_back(base_dep2[k] * dmul);
          bopt_gb.xnl_extra_depth_groups.push_back(std::move(grp_deps));
        }
        if (!swg::build_m1pos_tables(in, bopt_gb, &base_for_batch, &err)) {
          std::cerr << "[FAIL] Requested G=B build_m1pos_tables failed (no silent G=1 fallback): " << err << "\n";
          return 2;
        }
        swg::M1PosRebindTemplate tpl;
        if (!swg::m1pos_rebind_template_build(in, &base_for_batch, &tpl, &why)) {
          std::cerr << "[FAIL] Requested G=B m1pos_rebind_template_build failed (no silent G=1 fallback): " << why << "\n";
          return 2;
        }
        g_tabs.resize(static_cast<size_t>(batch_n));
        g_compdas.resize(static_cast<size_t>(batch_n));
        swg::M1PosRebindScratch scr;
        for (int32_t c = 0; c < batch_n; ++c) {
          swg::M1PosInput in_c = in;
          g_compdas[static_cast<size_t>(c)].assign(in.t.compda, in.t.compda + in.t.mcmvar * in.t.mcgrd);
          const float dmul = 1.0f + 0.02f * static_cast<float>(c);
          for (int32_t k = 1; k < in.t.mcgrd; ++k) {
            g_compdas[static_cast<size_t>(c)][static_cast<size_t>((in.t.jdp1 - 1) * in.t.mcgrd + k)] *= dmul;
            g_compdas[static_cast<size_t>(c)][static_cast<size_t>((in.t.jdp2 - 1) * in.t.mcgrd + k)] *= dmul;
          }
          in_c.t.compda = g_compdas[static_cast<size_t>(c)].data();
          if (!swg::m1pos_fast_rebind(tpl, in_c, {}, &g_tabs[static_cast<size_t>(c)], &scr, &why)) {
            std::cerr << "[FAIL] Requested G=B m1pos_fast_rebind failed for case " << c << ": " << why << "\n";
            return 2;
          }
          slot_ptrs.push_back(&g_tabs[static_cast<size_t>(c)]);
        }
        use_gb = true;
      } else {
        slot_ptrs.assign(static_cast<size_t>(batch_n), &tab);
        base_for_batch = tab;
      }
      std::vector<std::vector<real>> batch_cpu, batch_cuda;
      if (!run_m1pos_once("cpu", use_mut, in, base_for_batch, batch_n, use_gb, slot_ptrs, init_b, act_list, &batch_cpu,
                          nullptr, nullptr, nullptr, false, 0, nullptr, nullptr, 0, &err)) {
        std::cerr << "M1-POS CPU batch failed: " << err << "\n";
        return 2;
      }
      batch_inactive_diffs +=
          compare_vec(batch_cpu[static_cast<size_t>(batch_n - 1)], init_b[static_cast<size_t>(batch_n - 1)]).bit_diffs;
      if (use_cuda) {
        if (!run_m1pos_once("cuda", use_mut, in, base_for_batch, batch_n, use_gb, slot_ptrs, init_b, act_list,
                            &batch_cuda, nullptr, nullptr, nullptr, false, 0, nullptr, nullptr, 0, &err)) {
          std::cerr << "M1-POS CUDA batch failed: " << err << "\n";
          return 2;
        }
        for (int32_t c = 0; c < batch_n; ++c) {
          batch_cpu_cuda_reg_diffs +=
              compare_vec(batch_cuda[static_cast<size_t>(c)], batch_cpu[static_cast<size_t>(c)]).bit_diffs;
        }
        batch_inactive_diffs +=
            compare_vec(batch_cuda[static_cast<size_t>(batch_n - 1)], init_b[static_cast<size_t>(batch_n - 1)])
                .bit_diffs;
      }
      batch_diffs = batch_inactive_diffs + batch_cpu_cuda_reg_diffs;
      ok &= check_cond(batch_diffs == 0,
                       "M1-POS B=" + std::to_string(batch_n) + (use_gb ? " G=B" : " G=1") +
                           " regression batch_diffs=" + std::to_string(batch_diffs));
    }
  }

  // 3. Pre-solve VRAM admission refusal (budget smaller than MEMNL4 + XNL plan)
  if (test_vram_refusal) {
    std::vector<std::vector<real>> dummy;
    std::string verr;
    ok &= check_cond(!run_m1pos_once("cpu", use_mut, in, tab, 1, false, {&tab}, {ac2_0}, {}, &dummy, nullptr, nullptr,
                                     nullptr, false, 0, nullptr, nullptr, /*budget_override=*/1024ull, &verr),
                     "M1-POS CPU refuses tiny VRAM budget fail-closed");
    if (use_cuda) {
      ok &= check_cond(!run_m1pos_once("cuda", use_mut, in, tab, 1, false, {&tab}, {ac2_0}, {}, &dummy, nullptr,
                                       nullptr, nullptr, false, 0, nullptr, nullptr, /*budget_override=*/1024ull, &verr),
                       "M1-POS CUDA refuses tiny VRAM budget fail-closed");
    }
  }

  // 4. Mutant kills on M1-POS kSmemMemnl4 (validation build)
  if (test_mutants) {
#if SWG_XNL_HOIST_TEST_MUTANTS
    // Stale generation guard + kXnlCrownMutStaleGen mutant
    std::vector<std::vector<real>> stale_out;
    unsigned long long scnt[swg::kM1NumCounters] = {};
    std::string serr;
    const bool ran_norm = run_m1pos_once("cpu", true, in, tab, 1, false, {&tab}, {ac2_0}, {}, &stale_out, nullptr,
                                         nullptr, scnt, /*force_stale=*/true, 0, nullptr, nullptr, 0, &serr);
    ok &= check_cond(!ran_norm || scnt[swg::kM1CntNlUncovered] > 0,
                     "M1-POS CPU stale generation triggers kM1CntNlUncovered fail-closed");
    std::memset(scnt, 0, sizeof(scnt));
    ok &= check_cond(run_m1pos_once("cpu", true, in, tab, 1, false, {&tab}, {ac2_0}, {}, &stale_out, nullptr, nullptr,
                                    scnt, /*force_stale=*/true, swg::phys::xnl::kXnlCrownMutStaleGen, nullptr, nullptr,
                                    0, &serr) &&
                         scnt[swg::kM1CntNlUncovered] == 0,
                     "M1-POS CPU kXnlCrownMutStaleGen mutant bypasses stale guard");
    if (use_cuda) {
      std::memset(scnt, 0, sizeof(scnt));
      const bool ran_g = run_m1pos_once("cuda", true, in, tab, 1, false, {&tab}, {ac2_0}, {}, &stale_out, nullptr,
                                        nullptr, scnt, /*force_stale=*/true, 0, nullptr, nullptr, 0, &serr);
      ok &= check_cond(!ran_g || scnt[swg::kM1CntNlUncovered] > 0,
                       "M1-POS CUDA stale generation triggers kM1CntNlUncovered fail-closed");
      std::memset(scnt, 0, sizeof(scnt));
      ok &= check_cond(run_m1pos_once("cuda", true, in, tab, 1, false, {&tab}, {ac2_0}, {}, &stale_out, nullptr, nullptr,
                                      scnt, /*force_stale=*/true, swg::phys::xnl::kXnlCrownMutStaleGen, nullptr,
                                      nullptr, 0, &serr) &&
                           scnt[swg::kM1CntNlUncovered] == 0,
                       "M1-POS CUDA kXnlCrownMutStaleGen mutant bypasses stale guard");
    }
    // SkipBndStrip mutant (killed fail-closed by per-point pt_gen kM1CntNlUncovered OR by AC2 bit diffs!)
    std::vector<std::vector<real>> bnd_out;
    std::memset(scnt, 0, sizeof(scnt));
    const bool bnd_cpu_ran = run_m1pos_once("cpu", true, in, tab, 1, false, {&tab}, {ac2_0}, {}, &bnd_out, nullptr,
                                            nullptr, scnt, false, swg::phys::xnl::kXnlCrownMutSkipBndStrip, nullptr,
                                            nullptr, 0, &serr);
    const bool bnd_cpu_killed = (!bnd_cpu_ran && scnt[swg::kM1CntNlUncovered] > 0) ||
                                (bnd_cpu_ran && !bnd_out.empty() && compare_vec(bnd_out[0], cpu_b1[0]).bit_diffs > 0);
    ok &= check_cond(bnd_cpu_killed, "M1-POS CPU SkipBndStrip killed (uncovered=" +
                                         std::to_string(scnt[swg::kM1CntNlUncovered]) + ")");
    if (use_cuda) {
      bnd_out.clear();
      std::memset(scnt, 0, sizeof(scnt));
      const bool bnd_gpu_ran = run_m1pos_once("cuda", true, in, tab, 1, false, {&tab}, {ac2_0}, {}, &bnd_out, nullptr,
                                              nullptr, scnt, false, swg::phys::xnl::kXnlCrownMutSkipBndStrip, nullptr,
                                              nullptr, 0, &serr);
      const bool bnd_gpu_killed = (!bnd_gpu_ran && scnt[swg::kM1CntNlUncovered] > 0) ||
                                  (bnd_gpu_ran && !bnd_out.empty() && compare_vec(bnd_out[0], cuda_b1[0]).bit_diffs > 0);
      ok &= check_cond(bnd_gpu_killed, "M1-POS CUDA SkipBndStrip killed (uncovered=" +
                                           std::to_string(scnt[swg::kM1CntNlUncovered]) + ")");
    }
#else
    std::cerr << "--test-mutants requires test_xnl_hoist_val (SWG_XNL_HOIST_TEST_MUTANTS=1)\n";
    return 2;
#endif
  }

  if (!json_path.empty()) {
    std::ofstream jf(json_path);
    jf << "{\n"
       << "  \"mode\": \"m1pos\",\n"
       << "  \"capsule\": \"" << cap_path << "\",\n"
       << "  \"iquad\": " << in.t.iquad << ",\n"
       << "  \"batch\": " << batch_n << ",\n"
       << "  \"ac2_compared\": " << nbin << ",\n"
       << "  \"oracle_ac2_bins_compared\": " << oracle_ac2_bins << ",\n"
       << "  \"oracle_cpu_ac2_bit_diffs\": " << oracle_cpu_ac2_diffs << ",\n"
       << "  \"oracle_cuda_ac2_bit_diffs\": " << oracle_cuda_ac2_diffs << ",\n"
       << "  \"oracle_ac2_bit_diffs\": " << (oracle_cpu_ac2_diffs + oracle_cuda_ac2_diffs) << ",\n"
       << "  \"batch_oracle_slots_compared\": " << batch_oracle_slots << ",\n"
       << "  \"batch_oracle_cpu_bit_diffs\": " << batch_oracle_cpu_diffs << ",\n"
       << "  \"batch_oracle_cuda_bit_diffs\": " << batch_oracle_cuda_diffs << ",\n"
       << "  \"batch_inactive_untouched_diffs\": " << batch_inactive_diffs << ",\n"
       << "  \"compda_compared\": " << cpu_cols0.size() << ",\n"
       << "  \"accuracy_compared\": " << cpu_log0.size() << ",\n"
       << "  \"accuracy_diffs\": " << acc_diffs << ",\n"
       << "  \"oracle_compda_compared\": " << oracle_cd_compared << ",\n"
       << "  \"oracle_compda_bit_diffs\": " << oracle_cd_diffs << ",\n"
       << "  \"oracle_accuracy_compared\": " << oracle_acc_compared << ",\n"
       << "  \"oracle_accuracy_diffs\": " << oracle_acc_diffs << ",\n"
       << "  \"g_eq_b_verified\": " << (test_g_eq_b ? "true" : "false") << ",\n"
       << "  \"cpu_hot_bit_diffs\": " << cpu_hot_diffs << ",\n"
       << "  \"cuda_hot_bit_diffs\": " << cuda_hot_diffs << ",\n"
       << "  \"cuda_cpu_bit_diffs\": " << cuda_cpu_diffs << ",\n"
       << "  \"cuda_cpu_compda_diffs\": " << cuda_cpu_compda_diffs << ",\n"
       << "  \"cpu_vs_cuda_ac2_regression_diffs\": " << (cuda_cpu_diffs + batch_cpu_cuda_reg_diffs) << ",\n"
       << "  \"cpu_vs_cuda_compda_regression_diffs\": " << cuda_cpu_compda_diffs << ",\n"
       << "  \"cpu_vs_cuda_accuracy_regression_diffs\": " << acc_diffs << ",\n"
       << "  \"batch_bit_diffs\": " << batch_diffs << ",\n"
       << "  \"cpu_generation\": " << cpu_gen << ",\n"
       << "  \"cuda_generation\": " << cuda_gen << ",\n"
       << "  \"cpu_crown_events\": " << cpu_crown_ev << ",\n"
       << "  \"cuda_crown_events\": " << cuda_crown_ev << ",\n"
       << "  \"cuda_plan_device_bytes\": " << cuda_plan_bytes << ",\n"
       << "  \"pass\": " << (ok ? "true" : "false") << "\n"
       << "}\n";
  }

  std::cout << (ok ? "[PASS]" : "[FAIL]") << " M1-POS cap=" << cap_path << " iquad=" << in.t.iquad
            << " cpu_hot_diffs=" << cpu_hot_diffs << " cuda_hot_diffs=" << cuda_hot_diffs
            << " cuda_cpu_diffs=" << cuda_cpu_diffs << " batch_diffs=" << batch_diffs << " gen=" << cpu_gen << "/"
            << cuda_gen << "\n";
  return ok ? 0 : 1;
}

#if !SWG_XNL_HOIST_NO_S2
// =========================================================================================================
// 4. R1 / Astra A1 & A5 Exact Oracle Reproducer: IQUAD=53 Overlapping 0.1 m Key (7.34 m & 7.26 m -> key 73)
//    Two fresh bbd80445 oracle runs (cap0/hot0 @ 7.34 m, cap1/hot1 @ 7.26 m), B=3 G=B active {0, 1}!
// =========================================================================================================
int run_overlap_oracle(const std::string& cap0_p, const std::string& hot0_p, const std::string& cap1_p,
                       const std::string& hot1_p, bool use_cuda, const std::string& json_path) {
  std::string err, why;
  swg::Capsule cap0, cap1;
  if (!cap0.load(cap0_p, &err) || !cap1.load(cap1_p, &err)) {
    std::cerr << "overlap Capsule::load failed: " << err << "\n";
    return 2;
  }
  swg::M1PosInput in0, in1;
  if (!swg::load_m1pos_input(swg::CapsuleSource(cap0), &in0, &err) ||
      !swg::load_m1pos_input(swg::CapsuleSource(cap1), &in1, &err)) {
    std::cerr << "overlap load_m1pos_input failed: " << err << "\n";
    return 2;
  }
  std::vector<real> hot0, hot1;
  if (!swg::s2::s2_read_swan_hotfile(hot0_p, in0.t.mxc, in0.t.myc, in0.t.mcgrd, in0.t.mdc, in0.t.msc, &hot0, &err) ||
      !swg::s2::s2_read_swan_hotfile(hot1_p, in1.t.mxc, in1.t.myc, in1.t.mcgrd, in1.t.mdc, in1.t.msc, &hot1, &err)) {
    std::cerr << "overlap s2_read_swan_hotfile failed: " << err << "\n";
    return 2;
  }
  const int64_t hot0_vs_hot1 = compare_vec(hot0, hot1).bit_diffs;
  bool ok = check_cond(hot0_vs_hot1 > 0,
                       "R1 oracle non-vacuous: fresh bbd80445 7.34 m vs 7.26 m differ in " +
                           std::to_string(hot0_vs_hot1) + " AC2 words");

  // 1. Unseeded (73, 7.26 m) MUST fail closed BEFORE mutating slot 1!
  swg::M1PosInput in1_rebind = in0;
  in1_rebind.t.compda = in1.t.compda;
  in1_rebind.t.ac2 = in1.t.ac2;
  swg::M1PosTables tab0_unseeded{}, tab1_unseeded_rb{};
  swg::M1PosRebindTemplate tpl_u;
  swg::M1PosRebindScratch scr_u;
  bool unseeded_cpu_refused = false, unseeded_cuda_refused = !use_cuda;
  if (!swg::build_m1pos_tables(in0, {}, &tab0_unseeded, &err) ||
      !swg::m1pos_rebind_template_build(in0, &tab0_unseeded, &tpl_u, &why) ||
      !swg::m1pos_fast_rebind(tpl_u, in1_rebind, {}, &tab1_unseeded_rb, &scr_u, &why)) {
    std::cerr << "overlap unseeded setup failed: " << err << " / " << why << "\n";
    return 2;
  }
  auto test_unseeded = [&](const std::string& be) -> bool {
    auto ex = swg::make_m1pos_exec(be, tab0_unseeded.mode, false, &err);
    if (!ex) return false;
    swg::TExecSpec sp;
    sp.tab = &tab0_unseeded.t;
    sp.spcsig = in0.t.spcsig;
    sp.ncase = 3;
    sp.executor = "levels";
    sp.mapping = (be == "cuda") ? "cta" : "thread";
    sp.budget_bytes = swg::m1pos_budget_bytes(
        3, 3, tab0_unseeded.t.npoint, tab0_unseeded.t.mdc, tab0_unseeded.t.msc, tab0_unseeded.base.ncols_dev,
        tab0_unseeded.ws_reals, tab0_unseeded.t.max_width, !tab0_unseeded.sbot.empty(), !tab0_unseeded.coslat.empty(),
        tab0_unseeded.base.iwind != 0, tab0_unseeded.forcing.frozen_p_ok, tab0_unseeded.base.itriad,
        tab0_unseeded.base.triad.msc4d, static_cast<int32_t>(tab0_unseeded.af11.size()), false,
        tab0_unseeded.has_dyndep_itfre, tab0_unseeded.has_sl, 3, tab0_unseeded.base.iquad, tab0_unseeded.xnl_plan_bytes);
    swg::M1PosExecOptions eo;
    eo.ndepth = 3;
    eo.nforcing = 3;
    if (!ex->create_m1pos(sp, tab0_unseeded, eo, &err)) return false;
    std::string uerr;
    return !ex->upload_depth_slot(1, tab1_unseeded_rb, &uerr);
  };
  unseeded_cpu_refused = test_unseeded("cpu");
  ok &= check_cond(unseeded_cpu_refused, "R1 oracle CPU refuses unseeded (73, 7.26 m) fail-closed");
  if (use_cuda) {
    unseeded_cuda_refused = test_unseeded("cuda");
    ok &= check_cond(unseeded_cuda_refused, "R1 oracle CUDA refuses unseeded (73, 7.26 m) fail-closed");
  }

  // 2. Per-group seeded B=3 G=B active {0, 1} against BOTH fresh bbd80445 hotfiles!
  swg::M1PosBuildOptions bopt;
  const float* dep1 = in1.t.col(in1.t.jdp2);
  bopt.xnl_extra_depth_groups.emplace_back(dep1 + 1, dep1 + in1.t.mcgrd);
  swg::M1PosTables base_tab{}, slot0_tab{}, slot1_tab{};
  swg::M1PosRebindTemplate tpl;
  swg::M1PosRebindScratch scr;
  if (!swg::build_m1pos_tables(in0, bopt, &base_tab, &err) ||
      !swg::m1pos_rebind_template_build(in0, &base_tab, &tpl, &why) ||
      !swg::m1pos_fast_rebind(tpl, in0, {}, &slot0_tab, &scr, &why) ||
      !swg::m1pos_fast_rebind(tpl, in1_rebind, {}, &slot1_tab, &scr, &why)) {
    std::cerr << "overlap seeded setup failed: " << err << " / " << why << "\n";
    return 2;
  }
  const size_t nbin = static_cast<size_t>(in0.t.mcgrd) * static_cast<size_t>(in0.t.mdc) * static_cast<size_t>(in0.t.msc);
  std::vector<real> init0(in0.t.ac2, in0.t.ac2 + nbin);
  std::vector<real> init1(in1.t.ac2, in1.t.ac2 + nbin);
  std::vector<real> init2(nbin, real(7.5f));
  std::vector<std::vector<real>> cpu_out, cuda_out;
  if (!run_m1pos_once("cpu", false, in0, base_tab, 3, true, {&slot0_tab, &slot1_tab, &slot0_tab},
                      {init0, init1, init2}, {0, 1}, &cpu_out, nullptr, nullptr, nullptr, false, 0, nullptr, nullptr,
                      0, &err)) {
    std::cerr << "overlap CPU B=3 G=B failed: " << err << "\n";
    return 2;
  }
  const int64_t cpu_d0 = compare_vec(cpu_out[0], hot0).bit_diffs;
  const int64_t cpu_d1 = compare_vec(cpu_out[1], hot1).bit_diffs;
  const int64_t cpu_d2 = compare_vec(cpu_out[2], init2).bit_diffs;
  ok &= check_cond(cpu_d0 == 0 && cpu_d1 == 0 && cpu_d2 == 0,
                   "R1 oracle CPU B=3 G=B (7.34/7.26 m) vs fresh bbd80445 diffs=" +
                       std::to_string(cpu_d0) + "/" + std::to_string(cpu_d1) + "/" + std::to_string(cpu_d2));

  int64_t cuda_d0 = 0, cuda_d1 = 0, cuda_d2 = 0;
  if (use_cuda) {
    if (!run_m1pos_once("cuda", false, in0, base_tab, 3, true, {&slot0_tab, &slot1_tab, &slot0_tab},
                        {init0, init1, init2}, {0, 1}, &cuda_out, nullptr, nullptr, nullptr, false, 0, nullptr, nullptr,
                        0, &err)) {
      std::cerr << "overlap CUDA B=3 G=B failed: " << err << "\n";
      return 2;
    }
    cuda_d0 = compare_vec(cuda_out[0], hot0).bit_diffs;
    cuda_d1 = compare_vec(cuda_out[1], hot1).bit_diffs;
    cuda_d2 = compare_vec(cuda_out[2], init2).bit_diffs;
    ok &= check_cond(cuda_d0 == 0 && cuda_d1 == 0 && cuda_d2 == 0,
                     "R1 oracle CUDA B=3 G=B (7.34/7.26 m) vs fresh bbd80445 diffs=" +
                         std::to_string(cuda_d0) + "/" + std::to_string(cuda_d1) + "/" + std::to_string(cuda_d2));
  }

  if (!json_path.empty()) {
    std::ofstream jf(json_path);
    jf << "{\n"
       << "  \"mode\": \"overlap_oracle\",\n"
       << "  \"n_tables\": " << base_tab.xnl_ring_plan->tables.size() << ",\n"
       << "  \"hot0_vs_hot1_diffs\": " << hot0_vs_hot1 << ",\n"
       << "  \"unseeded_cpu_refused\": " << (unseeded_cpu_refused ? "true" : "false") << ",\n"
       << "  \"unseeded_cuda_refused\": " << (unseeded_cuda_refused ? "true" : "false") << ",\n"
       << "  \"cpu_slot0_diffs\": " << cpu_d0 << ",\n"
       << "  \"cpu_slot1_diffs\": " << cpu_d1 << ",\n"
       << "  \"cpu_slot2_untouched_diffs\": " << cpu_d2 << ",\n"
       << "  \"cuda_slot0_diffs\": " << cuda_d0 << ",\n"
       << "  \"cuda_slot1_diffs\": " << cuda_d1 << ",\n"
       << "  \"cuda_slot2_untouched_diffs\": " << cuda_d2 << ",\n"
       << "  \"pass\": " << (ok ? "true" : "false") << "\n"
       << "}\n";
  }
  std::cout << (ok ? "[PASS]" : "[FAIL]") << " R1 overlap oracle B=3 G=B (7.34/7.26 m): cpu=" << cpu_d0 << "/"
            << cpu_d1 << " cuda=" << cuda_d0 << "/" << cuda_d1 << " tables=" << base_tab.xnl_ring_plan->tables.size()
            << "\n";
  return ok ? 0 : 1;
}
#endif

}  // namespace

int main(int argc, char** argv) {
  bool do_unit = false, use_cuda = false, use_shadow = true;
  bool expect_emax = false, expect_ursell_skip = false, expect_inlevel = false;
  bool test_mutants = false, test_hook = false, test_g_eq_b = false, test_vram_refusal = false;
  bool test_adversarial = false, do_overlap = false;
  int32_t perms = 0, batch_n = 1;
  std::string s2_cap, m1_cap, hot_path, sp_path, json_path, batch_caps_csv, batch_hots_csv;
  std::string ov_cap0, ov_hot0, ov_cap1, ov_hot1;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--unit") do_unit = true;
    else if (a == "--s2-capsule" && i + 1 < argc) s2_cap = argv[++i];
    else if (a == "--m1pos-capsule" && i + 1 < argc) m1_cap = argv[++i];
    else if (a == "--hot" && i + 1 < argc) hot_path = argv[++i];
    else if (a == "--sp" && i + 1 < argc) sp_path = argv[++i];
    else if (a == "--batch-caps" && i + 1 < argc) batch_caps_csv = argv[++i];
    else if (a == "--batch-hots" && i + 1 < argc) batch_hots_csv = argv[++i];
    else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
    else if (a == "--cuda") use_cuda = true;
    else if (a == "--no-shadow") use_shadow = false;
    else if (a == "--shadow") use_shadow = true;
    else if (a == "--perms" && i + 1 < argc) perms = std::atoi(argv[++i]);
    else if (a == "--batch" && i + 1 < argc) batch_n = std::atoi(argv[++i]);
    else if (a == "--g-eq-b") test_g_eq_b = true;
    else if (a == "--expect-emax") expect_emax = true;
    else if (a == "--expect-ursell-skip") expect_ursell_skip = true;
    else if (a == "--expect-inlevel") expect_inlevel = true;
    else if (a == "--test-mutants") test_mutants = true;
    else if (a == "--test-hook") test_hook = true;
    else if (a == "--test-vram-refusal") test_vram_refusal = true;
    else if (a == "--test-adversarial") test_adversarial = true;
    else if (a == "--test-overlap-oracle" && i + 4 < argc) {
      do_overlap = true;
      ov_cap0 = argv[++i];
      ov_hot0 = argv[++i];
      ov_cap1 = argv[++i];
      ov_hot1 = argv[++i];
    } else {
      std::cerr << "Unknown arg: " << a << "\n";
      return 2;
    }
  }

  if (do_unit) return run_unit_tests(use_cuda, json_path);
#if !SWG_XNL_HOIST_NO_S2
  if (do_overlap) {
    return run_overlap_oracle(ov_cap0, ov_hot0, ov_cap1, ov_hot1, use_cuda, json_path);
  }
  if (!s2_cap.empty()) {
    return run_s2_capsule(s2_cap, hot_path, sp_path, use_cuda, use_shadow, perms, expect_emax, expect_ursell_skip,
                          expect_inlevel, test_mutants, test_hook, test_adversarial, json_path);
  }
#else
  (void)use_shadow;
  (void)expect_emax;
  (void)expect_ursell_skip;
  (void)expect_inlevel;
  (void)test_hook;
  (void)test_adversarial;
  (void)do_overlap;
  (void)perms;
#endif
  if (!m1_cap.empty()) {
    return run_m1pos_capsule(m1_cap, hot_path, sp_path, batch_caps_csv, batch_hots_csv, use_cuda, batch_n, test_g_eq_b,
                             test_mutants, test_vram_refusal, json_path);
  }
  std::cerr << "Usage: test_xnl_hoist (--unit | --s2-capsule <cap> | --m1pos-capsule <cap> | --test-overlap-oracle ...) ...\n";
  return 2;
}
