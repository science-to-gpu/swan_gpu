// Unit & integration tests for lane m6-fullphys-speed (ADR-0006):
//   1. Stored vs OTF DCTA QTL2 bitwise parity (0 bit diffs in BOTH strict AND prod).
//   2. IQUAD=0 specialization (no_dia_active() == true) bitwise parity vs kGeneric fallback & CPU reference.
//   3. Single-owner device INSAC/SWSTPC convergence parity vs CPU reference (iters_done, DELHS/DELTM materialize,
//      compact conv_d2h_bytes <= 64 B/case/iter on CUDA).
//   4. Multi-slot wet-NaN isolation (B=4, inject NaN in slot 1 -> slot 1 fails cleanly with case_failed(1) == true,
//      slots 0/2/3 finish clean and bitwise identical to standalone clean runs).
//   5. ForceStored budget fail-closed & Auto OTF fallback when budget fits OTF but not stored QTL2.
//   6. Persistent coop/queue x cta/warp B=8 IQUAD=0 + DCTA slot invariant (slots >= workers > 0, 0 diffs).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/policy.h"
#include "point/m1pos_case.h"
#include "point/m1pos_exec.h"
#include "point/m1pos_solve.h"

namespace {

uint32_t fbits(float x) {
  uint32_t u = 0u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

struct SynthCase {
  int32_t mxc = 8, myc = 8, mcgrd = 65, mdc = 36, msc = 16, mcmvar = 30;
  std::vector<int32_t> kgrpnt;
  std::vector<float> xc, yc, spcsig, sigpow, spcdir, compda, ac2;
  swg::M1PosInput in;
  swg::M1PosTables tab;
};

bool build_synth(int32_t iquad, int32_t itriad, int32_t itermx, SynthCase* out, std::string* err) {
  SynthCase& s = *out;
  const int32_t mxc = s.mxc, myc = s.myc, mdc = s.mdc, msc = s.msc;
  const int32_t mcgrd = mxc * myc + 1;
  s.mcgrd = mcgrd;
  s.kgrpnt.resize(static_cast<size_t>(mxc) * static_cast<size_t>(myc));
  s.xc.resize(static_cast<size_t>(mxc) * static_cast<size_t>(myc));
  s.yc.resize(static_cast<size_t>(mxc) * static_cast<size_t>(myc));
  for (int32_t iy = 0; iy < myc; ++iy) {
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const size_t idx = static_cast<size_t>(ix) + static_cast<size_t>(iy) * static_cast<size_t>(mxc);
      s.kgrpnt[idx] = static_cast<int32_t>(idx) + 2;
      s.xc[idx] = static_cast<float>(ix) * 200.f;
      s.yc[idx] = static_cast<float>(iy) * 200.f;
    }
  }
  const float pi = 3.14159265f;
  const float f0 = 0.0521f, f1 = 1.0f;
  const float fr = std::pow(f1 / f0, 1.f / static_cast<float>(msc - 1));
  s.spcsig.resize(static_cast<size_t>(msc));
  s.sigpow.resize(static_cast<size_t>(6 * msc));
  for (int32_t is = 0; is < msc; ++is) {
    const float sig = 2.f * pi * f0 * std::pow(fr, static_cast<float>(is));
    s.spcsig[static_cast<size_t>(is)] = sig;
    for (int32_t p = 0; p < 6; ++p)
      s.sigpow[static_cast<size_t>(p * msc + is)] = std::pow(sig, static_cast<float>(p + 1));
  }
  s.spcdir.assign(static_cast<size_t>(6 * mdc), 0.f);
  const float ddir = 2.f * pi / static_cast<float>(mdc);
  for (int32_t id = 0; id < mdc; ++id) {
    const float th = (static_cast<float>(id) + 0.5f) * ddir;
    const float c = std::cos(th), sn = std::sin(th);
    s.spcdir[static_cast<size_t>(id)] = th;
    s.spcdir[static_cast<size_t>(mdc + id)] = c;
    s.spcdir[static_cast<size_t>(2 * mdc + id)] = sn;
    s.spcdir[static_cast<size_t>(3 * mdc + id)] = c * c;
    s.spcdir[static_cast<size_t>(4 * mdc + id)] = c * sn;
    s.spcdir[static_cast<size_t>(5 * mdc + id)] = sn * sn;
  }

  s.compda.assign(static_cast<size_t>(mcgrd) * static_cast<size_t>(s.mcmvar), 0.f);
  for (int32_t k = 1; k < mcgrd; ++k) {
    // Shallow coastal depths 2.2..6.2 m so BOTH DCTA (Ursell > 0.01) AND DIA (Ursell < 10) fire!
    const float d = 4.2f + 1.8f * std::sin(static_cast<float>(k % mxc) * 0.5f) * std::cos(static_cast<float>(k / mxc) * 0.4f);
    s.compda[static_cast<size_t>(1) * static_cast<size_t>(mcgrd) + static_cast<size_t>(k)] = d;  // JDP1 = 2
    s.compda[static_cast<size_t>(4) * static_cast<size_t>(mcgrd) + static_cast<size_t>(k)] = d;  // JDP2 = 5
  }

  const size_t nb = static_cast<size_t>(mdc) * static_cast<size_t>(msc);
  s.ac2.assign(static_cast<size_t>(mcgrd) * nb, 0.f);
  for (int32_t k = 1; k < mcgrd; ++k) {
    for (int32_t is = 0; is < msc; ++is) {
      const float env = 1.5e-2f * std::exp(-0.18f * static_cast<float>((is - 5) * (is - 5)));
      for (int32_t id = 0; id < mdc; ++id) {
        const float dirw = 0.5f + 0.5f * std::cos(static_cast<float>(id) * ddir - 0.3f);
        s.ac2[static_cast<size_t>(k) * nb + static_cast<size_t>(is) * static_cast<size_t>(mdc) + static_cast<size_t>(id)] =
            env * dirw * dirw;
      }
    }
  }

  swg::M1PosInput& in = s.in;
  swg::TInput& t = in.t;
  t.optg = 1;
  t.mxc = mxc;
  t.myc = myc;
  t.mcgrd = mcgrd;
  t.mdc = mdc;
  t.msc = msc;
  t.mcmvar = s.mcmvar;
  t.propsc = 1;
  t.propfl = 0;
  t.nstatc = 0;
  t.itermx = itermx;
  t.icond = 1;
  t.igen = 3;
  t.kspher = 0;
  t.ibot = 1;
  t.isurf = 1;
  t.iwind = 5;
  t.iwcap = 7;
  t.iquad = iquad;
  t.itriad = itriad;
  t.ibiph = 1;
  t.irefr = 1;
  t.itfre = 1;
  t.acupda = 1;
  t.brescl = 1;
  t.fulcir = 1;
  t.csetup = 1;
  t.ladds = 0;
  t.itest = 0;
  t.itrace = 0;
  t.out_qb = 0;
  t.depmin = 0.05f;
  t.ddir = ddir;
  t.frintf = std::log(fr);
  t.grav = 9.81f;
  t.pi = pi;
  t.pnums.assign(40, 0.f);
  t.pnums[0] = 0.02f;
  t.pnums[1] = 0.02f;
  t.pnums[2] = 0.02f;
  t.pnums[3] = 98.f;
  t.pnums[19] = 0.1f;
  t.pnums[20] = 1.f;
  t.pnums[27] = 1.f;
  t.pnums[31] = 1.f;
  t.pwtail.assign(10, 0.f);
  t.pwtail[0] = 4.f;
  t.pwtail[3] = 1.f / 3.f;
  t.pwtail[4] = 0.25f;
  t.pwtail[5] = 0.2f;
  t.pwtail[6] = 1.f / 3.f;
  t.pwtail[7] = 0.5f;
  t.jdp1 = 2;
  t.jdp2 = 5;
  t.jubot = 3;
  t.jqb = 4;
  t.jdhs = 6;
  t.jdtm = 20;
  t.jhs = 26;
  t.jursel = 27;
  t.jbiph = 29;
  t.jpbot = 1;
  t.zero_cols = {1, 4};
  t.kgrpnt = s.kgrpnt.data();
  t.xcgrid = s.xc.data();
  t.ycgrid = s.yc.data();
  t.spcsig = s.spcsig.data();
  t.spcdir = s.spcdir.data();
  t.sigpow = s.sigpow.data();
  t.compda = s.compda.data();
  t.ac2 = s.ac2.data();
  t.grid.mxc = mxc;
  t.grid.myc = myc;
  t.grid.mcgrd = mcgrd;
  t.grid.kgrpnt = s.kgrpnt.data();
  for (int sw = 0; sw < 4; ++sw) t.sweep[sw] = swg::sched::serial_sweep_bounds(mxc, myc, false, false, sw + 1);

  in.pbot = {0.f, 0.f, 0.038f};
  in.psurf = {1.f, 0.73f};
  in.pwind.assign(40, 0.f);
  in.pwind[0] = 188.f;
  in.pwind[1] = 0.59f;
  in.pwind[2] = 0.12f;
  in.pwind[3] = 250.f;
  in.pwind[4] = 0.0023f;
  in.pwind[5] = -0.2233f;
  in.pwind[8] = 0.5f;
  in.pwind[9] = -0.56f;
  in.pwind[10] = 0.0035f;
  in.pwind[11] = 0.0012f;
  in.pwind[12] = 0.0001f;
  in.pwcap.assign(15, 0.f);
  in.pwcap[0] = 5.e-5f;
  in.pwcap[11] = 1.75e-3f;
  in.pquad = {0.25f, 3.e7f, 5.5f, 0.8333333f, -1.25f};
  in.ptriad = {0.1f, 2.2f, 10.f, 0.2f, 0.01f, 0.f, 0.f, -1.f, 0.f, 1.f};
  in.ifrsrf = 0;
  in.idisrf = 0;
  in.varfr = 0;
  in.idrag = 1;
  in.iwccur = 0;
  in.varwi = 0;
  in.u10 = 12.f;
  in.wdic = 0.15f;
  in.jwx2 = 1;
  in.jwy2 = 1;
  in.jaice2 = 1;
  for (int i = 0; i < swg::kM1NumTargets; ++i) in.jtgt[i] = 1;
  in.frinth = std::sqrt(fr) - 1.f / std::sqrt(fr);
  in.rearth = 6366197.7f;
  in.have_yoffs = true;
  in.yoffs = 0.f;
  in.have_cdcap = true;
  in.cdcap = 99999.f;
  in.have_tcoll = true;
  in.tcoll = 1;
  in.have_msc4d = true;
  in.msc4d = msc * (msc - 1) / 2;

  swg::M1PosBuildOptions bopt;
  return swg::build_m1pos_tables(in, bopt, &s.tab, err);
}

struct RunOut {
  std::vector<float> ac2;
  std::vector<float> compda;
  int32_t iters_done = 0;
  bool stored_qtl2 = false;
  bool no_dia = false;
  bool smem_tile = false;
  uint64_t conv_d2h_bytes = 0;
  uint64_t dcta_otf_cnt = 0;
};

bool run_one(const SynthCase& s, const std::string& backend, const std::string& executor, const std::string& mapping,
             swg::M1Qtl2Mode qmode, bool force_global, RunOut* ro, std::string* err) {
  auto ex = swg::make_m1pos_exec(backend, s.tab.mode, false, err);
  if (!ex) return false;
  swg::TExecSpec spec;
  spec.ncase = 1;
  spec.tab = &s.tab.t;
  spec.spcsig = s.spcsig.data();
  spec.executor = executor;
  spec.mapping = mapping;
  spec.force_global_fallback = force_global;
  spec.budget_bytes = swg::m1pos_budget_bytes(1, 1, s.mcgrd, s.mdc, s.msc, s.tab.base.ncols_dev, s.tab.ws_reals, s.tab.t.max_width,
                                              !s.tab.sbot.empty(), !s.tab.coslat.empty(), s.tab.base.iwind != 0,
                                              s.tab.forcing.frozen_p_ok, s.tab.base.itriad, s.tab.base.triad.msc4d,
                                              static_cast<int32_t>(s.tab.af11.size()));
  swg::M1PosExecOptions eopt;
  eopt.qtl2_mode = qmode;
  if (!ex->create_m1pos(spec, s.tab, eopt, err)) return false;

  swg::M1PosSolveConfig cfg;
  swg::M1PosSolver sol(s.in, s.tab, ex.get(), cfg, 1);
  std::vector<swg::real> cols(static_cast<size_t>(s.tab.base.ncols_dev) * static_cast<size_t>(s.mcgrd));
  sol.pack_m1cols(s.compda.data(), cols.data());
  if (!ex->upload_state(0, s.ac2.data(), nullptr, err) || !ex->upload_m1cols(0, cols.data(), err) || !ex->reset_counters(err) ||
      !sol.begin(err) || !sol.run(err) || !sol.finish(err))
    return false;

  ro->ac2.resize(s.ac2.size());
  ro->compda = s.compda;
  if (!ex->download_state(0, ro->ac2.data(), nullptr, nullptr, err) || !ex->download_m1cols(0, cols.data(), err)) return false;
  if (!sol.materialize(0, cols.data(), sol.iters_begun(0), sol.iters_done(0), ro->compda.data(), err)) return false;

  unsigned long long cnt[swg::kM1NumCounters] = {};
  if (!ex->m1_counters(0, cnt, err)) return false;
  ro->iters_done = sol.iters_done(0);
  ro->stored_qtl2 = ex->stored_qtl2_active();
  ro->no_dia = ex->no_dia_active();
  ro->smem_tile = ex->smem_tile_active();
  ro->conv_d2h_bytes = ex->report().conv_d2h_bytes;
  ro->dcta_otf_cnt = cnt[swg::kM1CntDctaOtfRegen];
  return true;
}

int64_t diff_bits(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return -1;
  int64_t d = 0;
  for (size_t i = 0; i < a.size(); ++i)
    if (fbits(a[i]) != fbits(b[i])) ++d;
  return d;
}

int64_t count_nonfinite(const std::vector<float>& a) {
  int64_t n = 0;
  for (float v : a)
    if (!std::isfinite(v)) ++n;
  return n;
}

}  // namespace

int main(int argc, char** argv) {
  std::string backend = "cpu";
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--backend") backend = argv[++i];
  }
  const bool strict = swg::ActiveFpProfile::is_strict;
  std::string err;

  // 1. Stored vs OTF DCTA QTL2 bitwise parity (IQUAD=2, ITRIAD=5)
  SynthCase s_dia;
  if (!build_synth(2, 5, 4, &s_dia, &err)) {
    std::fprintf(stderr, "FAIL build_synth(dia): %s\n", err.c_str());
    return 1;
  }
  RunOut cpu_dia;
  if (!run_one(s_dia, "cpu", "levels", "cta", swg::M1Qtl2Mode::ForceOtf, false, &cpu_dia, &err)) {
    std::fprintf(stderr, "FAIL cpu dia otf: %s\n", err.c_str());
    return 1;
  }
  {
    RunOut r_stored, r_otf;
    if (!run_one(s_dia, backend, "levels", "cta", swg::M1Qtl2Mode::ForceStored, false, &r_stored, &err) ||
        !run_one(s_dia, backend, "levels", "cta", swg::M1Qtl2Mode::ForceOtf, false, &r_otf, &err)) {
      std::fprintf(stderr, "FAIL stored/otf %s: %s\n", backend.c_str(), err.c_str());
      return 1;
    }
    if (!r_stored.stored_qtl2 || r_otf.stored_qtl2 || r_stored.dcta_otf_cnt != 0 || r_otf.dcta_otf_cnt == 0) {
      std::fprintf(stderr, "FAIL qtl2 activation flags: stored=%d/%llu otf=%d/%llu\n", int(r_stored.stored_qtl2),
                   static_cast<unsigned long long>(r_stored.dcta_otf_cnt), int(r_otf.stored_qtl2),
                   static_cast<unsigned long long>(r_otf.dcta_otf_cnt));
      return 1;
    }
    if (count_nonfinite(r_stored.ac2) != 0 || count_nonfinite(r_otf.ac2) != 0) {
      std::fprintf(stderr, "FAIL nonfinite in stored/otf\n");
      return 1;
    }
    // B3: stored vs OTF DCTA QTL2 MUST be bitwise identical in BOTH strict AND prod!
    const int64_t d1 = diff_bits(r_stored.ac2, r_otf.ac2);
    const int64_t d1c = diff_bits(r_stored.compda, r_otf.compda);
    if (d1 != 0 || d1c != 0 || r_stored.iters_done != r_otf.iters_done) {
      std::fprintf(stderr, "FAIL %s stored vs otf diffs: d1=%lld d1c=%lld it=%d/%d\n", swg::ActiveFpProfile::name(),
                   static_cast<long long>(d1), static_cast<long long>(d1c), r_stored.iters_done, r_otf.iters_done);
      return 1;
    }
    if (strict) {
      const int64_t d2 = diff_bits(r_stored.ac2, cpu_dia.ac2);
      const int64_t d3 = diff_bits(r_stored.compda, cpu_dia.compda);
      if (d2 != 0 || d3 != 0 || r_stored.iters_done != cpu_dia.iters_done) {
        std::fprintf(stderr, "FAIL strict stored vs cpu diffs: d2=%lld d3=%lld it=%d/%d\n", static_cast<long long>(d2),
                     static_cast<long long>(d3), r_stored.iters_done, cpu_dia.iters_done);
        return 1;
      }
    }
    if (backend == "cuda") {
      // Compact device convergence D2H: <= 64 B/case/iter (plus 2*np*4 only on materialize(), not counted in conv_d2h_bytes)
      const uint64_t max_expected = static_cast<uint64_t>(r_stored.iters_done) * sizeof(swg::ConvCaseSummary);
      if (!r_stored.smem_tile || r_stored.conv_d2h_bytes == 0 || r_stored.conv_d2h_bytes > max_expected) {
        std::fprintf(stderr, "FAIL cuda smem_tile=%d conv_d2h_bytes=%llu max=%llu\n", int(r_stored.smem_tile),
                     static_cast<unsigned long long>(r_stored.conv_d2h_bytes), static_cast<unsigned long long>(max_expected));
        return 1;
      }
    }
  }

  // 2. IQUAD=0 specialization (no_dia_active) bitwise parity vs kGeneric fallback & CPU (cta + warp + queue)
  SynthCase s_nodia;
  if (!build_synth(0, 5, 4, &s_nodia, &err)) {
    std::fprintf(stderr, "FAIL build_synth(nodia): %s\n", err.c_str());
    return 1;
  }
  RunOut cpu_nodia;
  if (!run_one(s_nodia, "cpu", "levels", "cta", swg::M1Qtl2Mode::Auto, false, &cpu_nodia, &err)) {
    std::fprintf(stderr, "FAIL cpu nodia: %s\n", err.c_str());
    return 1;
  }
  {
    const char* execs[2] = {"levels", "queue"};
    const char* maps[2] = {"cta", "warp"};
    const int ne = (backend == "cuda") ? 2 : 1;
    const int nm = (backend == "cuda") ? 2 : 1;
    for (int ie = 0; ie < ne; ++ie) {
      for (int im = 0; im < nm; ++im) {
        RunOut r_fast, r_gen;
        if (!run_one(s_nodia, backend, execs[ie], maps[im], swg::M1Qtl2Mode::Auto, false, &r_fast, &err) ||
            !run_one(s_nodia, backend, execs[ie], maps[im], swg::M1Qtl2Mode::Auto, true, &r_gen, &err)) {
          std::fprintf(stderr, "FAIL nodia %s/%s: %s\n", execs[ie], maps[im], err.c_str());
          return 1;
        }
        if (backend == "cuda" && (!r_fast.no_dia || !r_fast.smem_tile || r_gen.smem_tile)) {
          std::fprintf(stderr, "FAIL nodia flags: fast=(%d,%d) gen=(%d)\n", int(r_fast.no_dia), int(r_fast.smem_tile),
                       int(r_gen.smem_tile));
          return 1;
        }
        if (count_nonfinite(r_fast.ac2) != 0) {
          std::fprintf(stderr, "FAIL nodia nonfinite\n");
          return 1;
        }
        if (strict) {
          const int64_t df = diff_bits(r_fast.ac2, cpu_nodia.ac2);
          const int64_t dg = diff_bits(r_fast.ac2, r_gen.ac2);
          const int64_t dc = diff_bits(r_fast.compda, cpu_nodia.compda);
          if (df != 0 || dg != 0 || dc != 0 || r_fast.iters_done != cpu_nodia.iters_done) {
            std::fprintf(stderr, "FAIL nodia strict %s/%s: df=%lld dg=%lld dc=%lld it=%d/%d\n", execs[ie], maps[im],
                         static_cast<long long>(df), static_cast<long long>(dg), static_cast<long long>(dc), r_fast.iters_done,
                         cpu_nodia.iters_done);
            return 1;
          }
        }
      }
    }
  }

  // 3. Multi-slot wet-NaN isolation (B=4, inject NaN in slot 1 wet point)
  {
    const int32_t B = 4;
    auto ex = swg::make_m1pos_exec(backend, s_nodia.tab.mode, false, &err);
    if (!ex) {
      std::fprintf(stderr, "FAIL nan-iso exec: %s\n", err.c_str());
      return 1;
    }
    swg::TExecSpec spec;
    spec.ncase = B;
    spec.tab = &s_nodia.tab.t;
    spec.spcsig = s_nodia.spcsig.data();
    spec.executor = "levels";
    spec.mapping = "cta";
    spec.budget_bytes = swg::m1pos_budget_bytes(B, 1, s_nodia.mcgrd, s_nodia.mdc, s_nodia.msc, s_nodia.tab.base.ncols_dev,
                                                s_nodia.tab.ws_reals, s_nodia.tab.t.max_width, !s_nodia.tab.sbot.empty(),
                                                !s_nodia.tab.coslat.empty(), s_nodia.tab.base.iwind != 0,
                                                s_nodia.tab.forcing.frozen_p_ok, s_nodia.tab.base.itriad,
                                                s_nodia.tab.base.triad.msc4d, static_cast<int32_t>(s_nodia.tab.af11.size()));
    swg::M1PosExecOptions eopt;
    if (!ex->create_m1pos(spec, s_nodia.tab, eopt, &err)) {
      std::fprintf(stderr, "FAIL nan-iso create: %s\n", err.c_str());
      return 1;
    }
    swg::M1PosSolveConfig cfg;
    swg::M1PosSolver sol(s_nodia.in, s_nodia.tab, ex.get(), cfg, B);
    std::vector<swg::real> cols(static_cast<size_t>(s_nodia.tab.base.ncols_dev) * static_cast<size_t>(s_nodia.mcgrd));
    sol.pack_m1cols(s_nodia.compda.data(), cols.data());
    std::vector<float> bad_ac2 = s_nodia.ac2;
    // Poison upwind boundary wet point k=1 (ix=0, iy=0): never overwritten by SPREDT, propagates NaN downwind!
    const size_t nb = static_cast<size_t>(s_nodia.mdc * s_nodia.msc);
    for (size_t bi = 0; bi < nb; ++bi) bad_ac2[nb + bi] = std::numeric_limits<float>::quiet_NaN();
    for (int32_t c = 0; c < B; ++c) {
      const float* src = (c == 1) ? bad_ac2.data() : s_nodia.ac2.data();
      if (!ex->upload_state(c, src, nullptr, &err) || !ex->upload_m1cols(c, cols.data(), &err)) {
        std::fprintf(stderr, "FAIL nan-iso upload: %s\n", err.c_str());
        return 1;
      }
    }
    if (!ex->reset_counters(&err) || !sol.begin(&err)) {
      std::fprintf(stderr, "FAIL nan-iso begin: %s\n", err.c_str());
      return 1;
    }
    std::string run_err;
    const bool run_ok = sol.run(&run_err);
    if (run_ok || sol.is_fatal() || !sol.case_failed(1) || sol.case_nonfinite(1) <= 0 || sol.case_failed(0) || sol.case_failed(2) ||
        sol.case_failed(3) || sol.iters_done(0) != cpu_nodia.iters_done || sol.iters_done(2) != cpu_nodia.iters_done ||
        sol.iters_done(3) != cpu_nodia.iters_done) {
      std::fprintf(stderr, "FAIL nan-iso status: run_ok=%d fatal=%d f=[%d,%d,%d,%d] nf1=%lld it=[%d,%d,%d,%d]\n", int(run_ok),
                   int(sol.is_fatal()), int(sol.case_failed(0)), int(sol.case_failed(1)), int(sol.case_failed(2)),
                   int(sol.case_failed(3)), static_cast<long long>(sol.case_nonfinite(1)), sol.iters_done(0), sol.iters_done(1),
                   sol.iters_done(2), sol.iters_done(3));
      return 1;
    }
    if (strict) {
      std::vector<float> got(s_nodia.ac2.size());
      for (int32_t c : {0, 2, 3}) {
        if (!ex->download_state(c, got.data(), nullptr, nullptr, &err) || diff_bits(got, cpu_nodia.ac2) != 0) {
          std::fprintf(stderr, "FAIL nan-iso clean slot %d mismatch\n", c);
          return 1;
        }
      }
    }
  }

  // 4. Budget fail-closed on ForceStored & Auto OTF fallback when budget fits OTF but not stored QTL2
  {
    // Measure exact OTF arena size first
    uint64_t otf_bytes = 0, stored_bytes = 0;
    {
      auto ex = swg::make_m1pos_exec(backend, s_dia.tab.mode, false, &err);
      swg::TExecSpec spec;
      spec.ncase = 1;
      spec.tab = &s_dia.tab.t;
      spec.spcsig = s_dia.spcsig.data();
      spec.executor = "levels";
      spec.mapping = "cta";
      spec.budget_bytes = uint64_t(256) * 1024 * 1024;
      swg::M1PosExecOptions eopt;
      eopt.qtl2_mode = swg::M1Qtl2Mode::ForceOtf;
      if (!ex->create_m1pos(spec, s_dia.tab, eopt, &err)) {
        std::fprintf(stderr, "FAIL probe otf: %s\n", err.c_str());
        return 1;
      }
      otf_bytes = ex->report().arena_bytes;
    }
    {
      auto ex = swg::make_m1pos_exec(backend, s_dia.tab.mode, false, &err);
      swg::TExecSpec spec;
      spec.ncase = 1;
      spec.tab = &s_dia.tab.t;
      spec.spcsig = s_dia.spcsig.data();
      spec.executor = "levels";
      spec.mapping = "cta";
      spec.budget_bytes = uint64_t(256) * 1024 * 1024;
      swg::M1PosExecOptions eopt;
      eopt.qtl2_mode = swg::M1Qtl2Mode::ForceStored;
      if (!ex->create_m1pos(spec, s_dia.tab, eopt, &err)) {
        std::fprintf(stderr, "FAIL probe stored: %s\n", err.c_str());
        return 1;
      }
      stored_bytes = ex->report().arena_bytes;
    }
    if (stored_bytes <= otf_bytes) {
      std::fprintf(stderr, "FAIL expected stored_bytes (%llu) > otf_bytes (%llu)\n",
                   static_cast<unsigned long long>(stored_bytes), static_cast<unsigned long long>(otf_bytes));
      return 1;
    }
    // Tight budget = otf_bytes: ForceStored MUST fail closed, Auto MUST succeed via OTF fallback!
    {
      auto ex = swg::make_m1pos_exec(backend, s_dia.tab.mode, false, &err);
      swg::TExecSpec spec;
      spec.ncase = 1;
      spec.tab = &s_dia.tab.t;
      spec.spcsig = s_dia.spcsig.data();
      spec.executor = "levels";
      spec.mapping = "cta";
      spec.budget_bytes = otf_bytes;
      swg::M1PosExecOptions eopt;
      eopt.qtl2_mode = swg::M1Qtl2Mode::ForceStored;
      std::string dummy_err;
      if (ex->create_m1pos(spec, s_dia.tab, eopt, &dummy_err)) {
        std::fprintf(stderr, "FAIL ForceStored did NOT fail closed under tight budget\n");
        return 1;
      }
    }
    {
      auto ex = swg::make_m1pos_exec(backend, s_dia.tab.mode, false, &err);
      swg::TExecSpec spec;
      spec.ncase = 1;
      spec.tab = &s_dia.tab.t;
      spec.spcsig = s_dia.spcsig.data();
      spec.executor = "levels";
      spec.mapping = "cta";
      spec.budget_bytes = otf_bytes;
      swg::M1PosExecOptions eopt;
      eopt.qtl2_mode = swg::M1Qtl2Mode::Auto;
      if (!ex->create_m1pos(spec, s_dia.tab, eopt, &err) || ex->stored_qtl2_active()) {
        std::fprintf(stderr, "FAIL Auto OTF fallback failed (stored=%d, err=%s)\n", int(ex->stored_qtl2_active()), err.c_str());
        return 1;
      }
    }
  }

  // 5. Persistent coop/queue x cta/warp B=8 IQUAD=0 + DCTA slot invariant (A1: slots >= workers > 0)
  {
    const int32_t B = 8;
    const char* execs[2] = {"coop", "queue"};
    const char* maps[2] = {"cta", "warp"};
    const int ne = (backend == "cuda") ? 2 : 1;
    const int nm = (backend == "cuda") ? 2 : 1;
    for (int ie = 0; ie < ne; ++ie) {
      for (int im = 0; im < nm; ++im) {
        auto ex = swg::make_m1pos_exec(backend, s_nodia.tab.mode, false, &err);
        if (!ex) {
          std::fprintf(stderr, "FAIL nodia-b8 exec %s/%s: %s\n", execs[ie], maps[im], err.c_str());
          return 1;
        }
        swg::TExecSpec spec;
        spec.ncase = B;
        spec.tab = &s_nodia.tab.t;
        spec.spcsig = s_nodia.spcsig.data();
        spec.executor = (backend == "cuda") ? execs[ie] : "levels";
        spec.mapping = (backend == "cuda") ? maps[im] : "cta";
        spec.budget_bytes = uint64_t(256) * 1024 * 1024;
        swg::M1PosExecOptions eopt;
        eopt.qtl2_mode = swg::M1Qtl2Mode::ForceOtf;
        if (!ex->create_m1pos(spec, s_nodia.tab, eopt, &err)) {
          std::fprintf(stderr, "FAIL nodia-b8 create %s/%s: %s\n", execs[ie], maps[im], err.c_str());
          return 1;
        }
        const swg::TExecReport& rep = ex->report();
        if (backend == "cuda" && (!ex->no_dia_active() || rep.workers <= 0 || rep.slots < rep.workers)) {
          std::fprintf(stderr, "FAIL nodia-b8 slot invariant %s/%s: no_dia=%d workers=%d slots=%d\n", execs[ie], maps[im],
                       int(ex->no_dia_active()), rep.workers, rep.slots);
          return 1;
        }
        swg::M1PosSolveConfig cfg;
        swg::M1PosSolver sol(s_nodia.in, s_nodia.tab, ex.get(), cfg, B);
        std::vector<swg::real> cols(static_cast<size_t>(s_nodia.tab.base.ncols_dev) * static_cast<size_t>(s_nodia.mcgrd));
        sol.pack_m1cols(s_nodia.compda.data(), cols.data());
        for (int32_t c = 0; c < B; ++c) {
          if (!ex->upload_state(c, s_nodia.ac2.data(), nullptr, &err) || !ex->upload_m1cols(c, cols.data(), &err)) {
            std::fprintf(stderr, "FAIL nodia-b8 upload %s/%s: %s\n", execs[ie], maps[im], err.c_str());
            return 1;
          }
        }
        if (!ex->reset_counters(&err) || !sol.begin(&err) || !sol.run(&err) || !sol.finish(&err)) {
          std::fprintf(stderr, "FAIL nodia-b8 solve %s/%s: %s\n", execs[ie], maps[im], err.c_str());
          return 1;
        }
        std::vector<float> got(s_nodia.ac2.size());
        for (int32_t c = 0; c < B; ++c) {
          if (!ex->download_state(c, got.data(), nullptr, nullptr, &err) || count_nonfinite(got) != 0) {
            std::fprintf(stderr, "FAIL nodia-b8 download/nonfinite %s/%s slot %d\n", execs[ie], maps[im], c);
            return 1;
          }
          if (strict && diff_bits(got, cpu_nodia.ac2) != 0) {
            std::fprintf(stderr, "FAIL nodia-b8 strict mismatch %s/%s slot %d\n", execs[ie], maps[im], c);
            return 1;
          }
        }
      }
    }
  }

  std::printf("{\"ok\":true,\"backend\":\"%s\",\"fp_profile\":\"%s\",\"checks\":5}\n", backend.c_str(), swg::ActiveFpProfile::name());
  return 0;
}
