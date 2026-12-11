// Unit & V0 equivalence tests for unified M1-POS / M1-POS+ (lane m1b-m1pos-integrate).
// Compiled & run in BOTH strict and prod profiles (m1pos_unit & m1pos_unit_prod):
//   1. On-the-fly wet-point DCTA QTL2 (dcta_regen_qtl2) == stored host FAC3WW QTRI2 (0 bit diffs across depths/freqs!)
//   2. Unified non-contracted ADDDIS prepared fast path == forced serial reference fold (0 bit diffs across ALL 23
//      COMPDA targets in BOTH strict AND prod builds!)
//   3. All 5 PRECOR iter-1 overrides (IWIND=2, IWCAP=0, IQUAD=0, PNUMS(20)=1e22, PNUMS(30)=0) & iter-2 restore!
//   4. Canairy nest_in (CGBOUN + SWBCPT + RESPEC + CHGBAS + SINTRP) unit + optional real capsule/nestbnd verification!
//   5. Lane m2-post29-debt (review m6-fullphys-speed B1): M1PosSolver::materialize is [[nodiscard]] (compile probe
//      m1pos_materialize_nodiscard) and every failure returns false with a reason and leaves COMPDA untouched.
//   6. Lane m2-post29-debt (review B8): m1pos_budget_bytes is an upper bound of the REAL cpu (and cuda) executor arena
//      with the stored DCTA QTL2 of a hosted/serve shape (B = 1, 2, 4, 8), tight (slack <= 64 MiB + worker slots), and
//      covers every large region (AC2, convergence history, CLOC + CGO/CLOC, ...) of the 10^6-pt OTF R1 shape (<= 7.2 GB)
//      and of a stored-QTL2 shape just under the 256 MiB cap; non-decreasing in B and in the forcing count.
//   7. Lane m3-varcf-b1 (review #30 Class-B #2, D-30-B2): the budget counts the cuda queue executor schedule
//      (executor_cuda.cuh: 8*B*np instance arrays + per-sweep indegree/root/successor tables) on its own: at high B
//      (B*np > 8.4M, where 8*B*np alone exceeds the 64 MiB slack) budget - slots - slack still covers every large region
//      + the queue schedule; the 10^6-pt B = 1 R1 shapes stay <= 7.2 GB.
//   8. Lane m3-varcf-b1: SBOT IBOT = 2 Collins / IBOT = 3 Madsen + VARFR (swancom2.ftn:334-386): m1pos_supported accepts
//      them, m1pos_admissible admits them since lane m3-varcf-b2 (release refusal = the gpu-implemented feature rows), the
//      support predicate refuses every unsafe input (no JFRC2, JFRC2 aliasing, non-finite FRCOEF, PBOT < 5, Collins
//      currents), build_m1pos_tables builds the (SPCSIG/SINH(KD))**2 table + FRCOEF plane, and the single-source CFBOT
//      (phys/m1pos_sbot.h) takes every arm (Collins, Madsen Newton, FW = 0.3, AKN = 0 -> 0.001) in the oracle's order.
//   7b. D-34-B1 (lane m3-varcf-b2): SORDUP CSR successors <= 4 per task fit the 4n + 2 budget term (structural + 4.3M pts).
//   9. Lane m3-varcf-b2: m1_log10f == the host libm log10f (strided 2^32 in ctest; --log10f-exhaustive: all 2^32).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "core/lane.h"
#include "core/policy.h"
#include "nest/nest_bnd.h"
#include "nest/nest_in.h"
#include "nest/nest_point.h"
#include "phys/conv_reduce.h"
#include "phys/m1pos_sbot.h"
#include "phys/triad.h"
#include "point/m1pos_case.h"
#include "point/m1pos_exec.h"
#include "point/m1pos_solve.h"
#include "phys/m1pos_fast.h"
#include "phys/m1pos_point.h"

namespace {

int g_fails = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    ++g_fails;
  }
}

uint32_t fbits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}

struct FullDeck {
  int32_t mxc = 6, myc = 5, mcgrd = 31, mdc = 36, msc = 32, mcmvar = 60;
  std::vector<int32_t> kgrpnt;
  std::vector<float> xc, yc, spcsig, spcdir, sigpow, compda, ac2;
  swg::M1PosInput in;

  explicit FullDeck(bool ladds, int32_t mxc_in = 6, int32_t myc_in = 5, float dx_in = 100.f, int32_t msc_in = 32)
      : mxc(mxc_in), myc(myc_in), mcgrd(mxc_in * myc_in + 1), msc(msc_in) {
    kgrpnt.resize(static_cast<size_t>(mxc * myc));
    xc.resize(static_cast<size_t>(mxc * myc));
    yc.resize(static_cast<size_t>(mxc * myc));
    int32_t k = 1;
    for (int32_t iy = 0; iy < myc; ++iy) {
      for (int32_t ix = 0; ix < mxc; ++ix) {
        const size_t idx = static_cast<size_t>(ix + iy * mxc);
        kgrpnt[idx] = ++k;
        xc[idx] = static_cast<float>(ix) * dx_in;
        yc[idx] = static_cast<float>(iy) * dx_in;
      }
    }
    mcgrd = k;
    spcsig.resize(static_cast<size_t>(msc));
    sigpow.resize(static_cast<size_t>(6 * msc));
    // Haringvliet 32-freq logarithmic grid: 0.0521 Hz .. 1.0 Hz
    const float f0 = 0.0521f, f1 = 1.0f;
    const float fr = std::pow(f1 / f0, 1.f / static_cast<float>(msc - 1));
    const float pi = 3.14159265f;
    for (int32_t is = 0; is < msc; ++is) {
      const float s = 2.f * pi * f0 * std::pow(fr, static_cast<float>(is));
      spcsig[static_cast<size_t>(is)] = s;
      for (int32_t p = 0; p < 6; ++p)
        sigpow[static_cast<size_t>(p * msc + is)] = std::pow(s, static_cast<float>(p + 1));
    }
    spcdir.resize(static_cast<size_t>(6 * mdc), 0.f);
    const float ddir = 2.f * pi / static_cast<float>(mdc);
    for (int32_t id = 0; id < mdc; ++id) {
      const float th = (static_cast<float>(id) + 0.5f) * ddir;
      const float c = std::cos(th), s = std::sin(th);
      spcdir[static_cast<size_t>(id)] = th;
      spcdir[static_cast<size_t>(mdc + id)] = c;
      spcdir[static_cast<size_t>(2 * mdc + id)] = s;
      spcdir[static_cast<size_t>(3 * mdc + id)] = c * c;
      spcdir[static_cast<size_t>(4 * mdc + id)] = c * s;
      spcdir[static_cast<size_t>(5 * mdc + id)] = s * s;
    }
    compda.assign(static_cast<size_t>(mcgrd * mcmvar), 0.f);
    ac2.assign(static_cast<size_t>(mcgrd * mdc * msc), 0.f);

    swg::TInput& t = in.t;
    t.optg = 1;
    t.mxc = mxc;
    t.myc = myc;
    t.mcgrd = mcgrd;
    t.mdc = mdc;
    t.msc = msc;
    t.mcmvar = mcmvar;
    t.propsc = 1;
    t.propfl = 0;
    t.nstatc = 0;
    t.itermx = 2;
    t.icond = 1;
    t.igen = 3;
    t.kspher = 0;
    t.ibot = 1;
    t.isurf = 1;
    t.iwind = 5;
    t.iwcap = 7;
    t.iquad = 2;
    t.itriad = 5;
    t.ibiph = 1;
    t.irefr = 1;
    t.itfre = 1;
    t.acupda = 1;
    t.brescl = 1;
    t.fulcir = 1;
    t.csetup = 1;
    t.ladds = ladds ? 1 : 0;
    t.itest = 1;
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
    t.pnums[19] = 0.1f;   // PHILIM active
    t.pnums[20] = 1.f;
    t.pnums[27] = 1.f;
    t.pnums[29] = 0.05f;  // PNUMS(30) under-relaxation active!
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

    // Assign distinct COMPDA columns for every ADDDIS target when ladds is on so all 23 are observable!
    in.jtgt[swg::kM1TgtUSTAR] = 30;
    for (int i = 1; i < swg::kM1NumTargets; ++i) {
      in.jtgt[i] = ladds ? (30 + i) : 1;
      if (ladds) t.zero_cols.push_back(30 + i);
    }

    // Shallow-to-deep depth ramp (triggers SBOT, SSURF, WIND, WCAP, DIA, AND DCTA!)
    for (int32_t i = 1; i < mcgrd; ++i) {
      const float d = 1.2f + 0.35f * static_cast<float>(i);
      compda[static_cast<size_t>((t.jdp1 - 1) * mcgrd + i)] = d;
      compda[static_cast<size_t>((t.jdp2 - 1) * mcgrd + i)] = d;
      // Nonzero incoming spectrum so all 8 ADDDIS terms fire!
      for (int32_t is = 0; is < msc; ++is) {
        const float amp = 0.08f / (1.f + 0.15f * static_cast<float>(is * is));
        for (int32_t id = 0; id < mdc; ++id)
          ac2[static_cast<size_t>(i * mdc * msc + is * mdc + id)] = amp * (1.f + 0.3f * std::cos(spcdir[static_cast<size_t>(id)]));
      }
    }
    t.kgrpnt = kgrpnt.data();
    t.xcgrid = xc.data();
    t.ycgrid = yc.data();
    t.spcsig = spcsig.data();
    t.spcdir = spcdir.data();
    t.sigpow = sigpow.data();
    t.compda = compda.data();
    t.ac2 = ac2.data();
    t.grid.mxc = mxc;
    t.grid.myc = myc;
    t.grid.mcgrd = mcgrd;
    t.grid.kgrpnt = kgrpnt.data();
    for (int s = 0; s < 4; ++s) t.sweep[s] = swg::sched::serial_sweep_bounds(mxc, myc, false, false, s + 1);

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
    in.wdic = 0.15358898f;
    in.jwx2 = 1;
    in.jwy2 = 1;
    in.jaice2 = 1;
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
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::string nest_cap_path, nest_bnd_path;
  bool log10f_exhaustive = false;
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--log10f-exhaustive") log10f_exhaustive = true;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--nest-capsule") nest_cap_path = argv[++i];
    else if (std::string(argv[i]) == "--nest-bnd") nest_bnd_path = argv[++i];
  }

  FullDeck deck(true);
  std::string err;
  // kernel-level synthetic deck (LADDS=1 composed, PNUMS(30)): m1pos_supported, not the fixture admission (§3.4)
  const bool adm_ok = swg::m1pos_supported(deck.in, &err);
  check(adm_ok, "full deck admissible: " + err);

  swg::M1PosTables tab;
  swg::M1PosBuildOptions bopt;
  const bool tab_ok = swg::build_m1pos_tables(deck.in, bopt, &tab, &err);
  check(tab_ok, "build_m1pos_tables: " + err);

  // ---- Test 1: On-the-fly wet-point DCTA QTL2 bitwise == stored host FAC3WW QTRI2 -----------------------
  int64_t qtl2_diffs = 0, qtl2_checked = 0;
  {
    const int32_t msc = deck.msc, m4 = tab.base.triad.msc4d;
    const float depths[] = {0.2f, 0.75f, 1.5f, 3.0f, 6.0f, 12.5f, 25.0f, 80.0f, 500.0f};
    std::vector<swg::real> ref(static_cast<size_t>(2 * m4));
    std::vector<swg::real> kp(static_cast<size_t>(msc)), otf(static_cast<size_t>(2 * m4));
    std::vector<float> kw(static_cast<size_t>(msc)), cg(static_cast<size_t>(msc));
    swg::SerialLane lane;
    for (float dep : depths) {
      swg::m1pos_dcta_qtl2_ref_point(tab, msc, deck.spcsig.data(), deck.in.t.grav, dep, deck.in.t.depmin, ref.data());
      swg::kscip1(msc, deck.spcsig.data(), dep, deck.in.t.grav, kw.data(), cg.data());
      swg::dcta_regen_qtl2(lane, msc, m4, tab.base.triad.ptriad[1], dep, kw.data(), cg.data(), tab.qtl1.data(),
                           tab.pair_is1.data(), tab.pair_is2.data(), kp.data(), otf.data());
      for (int32_t i = 0; i < 2 * m4; ++i) {
        ++qtl2_checked;
        if (fbits(ref[static_cast<size_t>(i)]) != fbits(otf[static_cast<size_t>(i)])) ++qtl2_diffs;
      }
    }
    check(qtl2_diffs == 0 && qtl2_checked > 0, "OTF DCTA QTL2 bitwise == stored QTRI2 (diffs=" + std::to_string(qtl2_diffs) + ")");
  }

  // ---- Test 2: All 5 PRECOR iter-1 overrides & iter-2 restore -------------------------------------------
  {
    check(tab.precor, "PRECOR enabled for stationary IWIND=5 ICOND=1");
    const swg::M1PosParams p1 = swg::m1pos_iter_params(tab, 1, 0, true);
    const swg::M1PosParams p2 = swg::m1pos_iter_params(tab, 2, 0, true);
    check(p1.iwind == 2 && p1.iwcap == 0 && p1.iquad == 0 && p1.pn20 == 1.e22f && p1.pn30 == 0.f && p1.limiter == 0,
          "PRECOR iter 1 overrides ALL FIVE (IWIND=2, IWCAP=0, IQUAD=0, PNUMS(20)=1e22, PNUMS(30)=0)");
    check(p2.iwind == 5 && p2.iwcap == 7 && p2.iquad == 2 && p2.pn20 == 0.1f && p2.pn30 == 0.05f && p2.limiter == 1,
          "PRECOR iter 2 restores ALL FIVE user values");
  }

  // ---- Test 3: Unified non-contracted ADDDIS prepared fast path == forced serial fold (strict & prod!) --
  int64_t adddis_diffs = 0;
  unsigned long long cnt_fast[swg::kM1NumCounters] = {}, cnt_ser[swg::kM1NumCounters] = {};
  {
    auto run_with_path = [&](int32_t path, std::vector<float>* out_ac2, std::vector<float>* out_compda,
                             unsigned long long cnt[swg::kM1NumCounters]) -> bool {
      auto ex = swg::make_m1pos_exec("cpu", tab.mode, false, &err);
      if (!ex) return false;
      swg::TExecSpec spec;
      spec.ncase = 1;
      spec.tab = &tab.t;
      spec.spcsig = deck.spcsig.data();
      spec.budget_bytes = swg::m1pos_budget_bytes(1, 1, deck.mcgrd, deck.mdc, deck.msc, tab.base.ncols_dev, tab.ws_reals,
                                                  tab.t.max_width, true, false, true, true, 5, tab.base.triad.msc4d,
                                                  static_cast<int32_t>(tab.af11.size()));
      swg::M1PosExecOptions eopt;
      eopt.adddis_path = path;
      if (!ex->create_m1pos(spec, tab, eopt, &err)) return false;
      swg::M1PosSolveConfig cfg;
      cfg.adddis_path = path;
      cfg.force_iterations = 2;
      swg::M1PosSolver solver(deck.in, tab, ex.get(), cfg, 1);
      std::vector<swg::real> cols(static_cast<size_t>(tab.base.ncols_dev) * static_cast<size_t>(deck.mcgrd));
      solver.pack_m1cols(deck.compda.data(), cols.data());
      if (!ex->upload_state(0, deck.ac2.data(), nullptr, &err) || !ex->upload_m1cols(0, cols.data(), &err) ||
          !ex->reset_counters(&err) || !solver.begin(&err) || !solver.run(&err))
        return false;
      out_ac2->resize(deck.ac2.size());
      out_compda->assign(deck.compda.begin(), deck.compda.end());
      if (!ex->download_state(0, out_ac2->data(), nullptr, nullptr, &err) || !ex->download_m1cols(0, cols.data(), &err) ||
          !ex->m1_counters(0, cnt, &err))
        return false;
      return solver.materialize(0, cols.data(), solver.iters_begun(0), solver.iters_done(0), out_compda->data(), &err);
    };
    std::vector<float> a_fast, c_fast, a_ser, c_ser;
    check(run_with_path(swg::kM1AdddisPathAuto, &a_fast, &c_fast, cnt_fast), "ADDDIS prepared fast path run: " + err);
    check(run_with_path(swg::kM1AdddisPathForceSerial, &a_ser, &c_ser, cnt_ser), "ADDDIS forced serial path run: " + err);
    check(cnt_fast[swg::kM1CntAdddis] > 0 && cnt_fast[swg::kM1CntAdddisSerial] == 0, "prepared fast path ran (0 serial fallbacks)");
    check(cnt_ser[swg::kM1CntAdddisSerial] == cnt_ser[swg::kM1CntAdddis] && cnt_ser[swg::kM1CntAdddis] > 0,
          "forced serial path ran on every ADDDIS task");
    check(cnt_fast[swg::kM1CntSnl2Tasks] > 0 && cnt_fast[swg::kM1CntTriadActive] > 0 && cnt_fast[swg::kM1CntWcapActive] > 0,
          "all physics terms (SBOT, SSURF, WIND, WCAP, DIA, DCTA) fired on full deck");
    for (size_t i = 0; i < c_fast.size(); ++i)
      if (fbits(c_fast[i]) != fbits(c_ser[i])) ++adddis_diffs;
    for (size_t i = 0; i < a_fast.size(); ++i)
      if (fbits(a_fast[i]) != fbits(a_ser[i])) ++adddis_diffs;
    check(adddis_diffs == 0, "unified ADDDIS prepared == forced serial bitwise across all 23 columns (diffs=" +
                                 std::to_string(adddis_diffs) + ")");
  }

  // ---- Test 4: Optional real Canairy nest_in bitwise check against capsule AC2 & BGRIDP -----------------
  int64_t nest_bgridp_diffs = -1, nest_ac2_diffs = -1, nest_hsibc_diffs = -1;
  int32_t nest_bnd_written = 0;
  if (!nest_cap_path.empty() && !nest_bnd_path.empty()) {
    swg::Capsule cap;
    check(cap.load(nest_cap_path, &err), "load nest capsule: " + err);
    swg::M1PosInput nin;
    check(swg::load_m1pos_input(swg::CapsuleSource(cap), &nin, &err), "load nest M1PosInput: " + err);
    swg::nest::NestBnd bnd;
    std::string be = swg::nest::read_ascii_file(nest_bnd_path, &bnd);
    check(be.empty(), "read nestbnd ASCII: " + be);
    if (be.empty()) {
      float rho = 1025.f, dnorth = 90.f;
      int32_t jhsibc = 1;
      if (const swg::Entry* er = cap.find("RHO"); er && er->bytes == 4) std::memcpy(&rho, er->data, 4);
      if (const swg::Entry* ed = cap.find("DNORTH"); ed && ed->bytes == 4) std::memcpy(&dnorth, ed->data, 4);
      if (const swg::Entry* ej = cap.find("JHSIBC"); ej && ej->bytes == 4) std::memcpy(&jhsibc, ej->data, 4);
      swg::nest::NestInGrid ng;
      ng.mxc = nin.t.mxc;
      ng.myc = nin.t.myc;
      ng.mcgrd = nin.t.mcgrd;
      ng.mdc = nin.t.mdc;
      ng.msc = nin.t.msc;
      ng.kspher = nin.t.kspher;
      ng.fulcir = nin.t.fulcir;
      ng.jhsibc = jhsibc;
      ng.pi = nin.t.pi;
      ng.rho = rho;
      ng.grav = nin.t.grav;
      ng.ddir = nin.t.ddir;
      ng.frintf = nin.t.frintf;
      ng.dnorth = dnorth;
      ng.xoffs = nin.have_xoffs ? nin.xoffs : 0.f;
      ng.yoffs = nin.have_yoffs ? nin.yoffs : 0.f;
      ng.pwtail1 = nin.t.pwtail[0];
      ng.kgrpnt = nin.t.kgrpnt;
      ng.xcgrid = nin.t.xcgrid;
      ng.ycgrid = nin.t.ycgrid;
      ng.spcsig = nin.t.spcsig;
      ng.spcdir = nin.t.spcdir;

      // Verify CGBOUN + SWBCPT reproduces SWAN's BGRIDP
      std::vector<int32_t> computed_bgp;
      std::string se = swg::nest::swbcpt_bgridp(ng, bnd, true, &computed_bgp);
      check(se.empty(), "swbcpt_bgridp: " + se);
      if (se.empty() && nin.t.have_bgridp) {
        nest_bgridp_diffs = 0;
        if (static_cast<int32_t>(computed_bgp.size()) != nin.t.nbgrpt * 6) {
          nest_bgridp_diffs = std::abs(static_cast<int64_t>(computed_bgp.size()) - static_cast<int64_t>(nin.t.nbgrpt) * 6);
        } else {
          for (size_t i = 0; i < computed_bgp.size(); ++i)
            if (computed_bgp[i] != nin.t.bgridp[i]) ++nest_bgridp_diffs;
        }
        check(nest_bgridp_diffs == 0, "CGBOUN/SWBCPT BGRIDP exact == SWAN (" + std::to_string(nest_bgridp_diffs) + " diffs)");
      }
      // Verify apply_nest_bnd reproduces SWAN's boundary AC2 & COMPDA(:,JHSIBC)
      std::vector<float> test_ac2(static_cast<size_t>(nin.t.mcgrd) * static_cast<size_t>(nin.t.nbins()), 0.f);
      std::vector<float> test_compda(static_cast<size_t>(nin.t.mcgrd) * static_cast<size_t>(nin.t.mcmvar), 0.f);
      std::string ae = swg::nest::apply_nest_bnd(ng, bnd, true, nullptr, 0, test_ac2.data(), test_compda.data(), &nest_bnd_written);
      check(ae.empty(), "apply_nest_bnd: " + ae);
      if (ae.empty() && nin.t.have_bgridp) {
        nest_ac2_diffs = 0;
        nest_hsibc_diffs = 0;
        const size_t nbin = static_cast<size_t>(nin.t.nbins());
        for (int32_t i = 0; i < nin.t.nbgrpt; ++i) {
          if (nin.t.bgridp[6 * i + 1] != 1) continue;
          const int32_t k = nin.t.bgridp[6 * i + 0] - 1;
          for (size_t b = 0; b < nbin; ++b)
            if (fbits(test_ac2[static_cast<size_t>(k) * nbin + b]) != fbits(nin.t.ac2[static_cast<size_t>(k) * nbin + b]))
              ++nest_ac2_diffs;
          const size_t hidx = static_cast<size_t>(jhsibc - 1) * static_cast<size_t>(nin.t.mcgrd) + static_cast<size_t>(k);
          if (fbits(test_compda[hidx]) != fbits(nin.t.compda[hidx])) ++nest_hsibc_diffs;
        }
        check(nest_ac2_diffs == 0 && nest_hsibc_diffs == 0,
              "apply_nest_bnd AC2/JHSIBC bitwise == SWAN serial (ac2_diffs=" + std::to_string(nest_ac2_diffs) +
                  ", hsibc_diffs=" + std::to_string(nest_hsibc_diffs) + ")");
      }
    }
  }


  // ---- Test 5 (B1): materialize fails closed with a reason and leaves COMPDA untouched ----------------------
  int32_t b1_probes = 0;
  {
    std::string e5;
    auto ex = swg::make_m1pos_exec("cpu", tab.mode, false, &e5);
    check(ex != nullptr, "B1 cpu executor: " + e5);
    swg::TExecSpec spec;
    spec.ncase = 1;
    spec.tab = &tab.t;
    spec.spcsig = deck.spcsig.data();
    spec.budget_bytes = swg::m1pos_budget_bytes(1, 1, deck.mcgrd, deck.mdc, deck.msc, tab.base.ncols_dev, tab.ws_reals, tab.t.max_width,
                                                !tab.sbot.empty(), !tab.coslat.empty(), tab.base.iwind != 0, tab.forcing.frozen_p_ok,
                                                tab.base.itriad, tab.base.triad.msc4d, static_cast<int32_t>(tab.af11.size()));
    swg::M1PosExecOptions eopt;
    swg::M1PosSolveConfig cfg;
    cfg.force_iterations = 2;
    if (ex && ex->create_m1pos(spec, tab, eopt, &e5)) {
      swg::M1PosSolver solver(deck.in, tab, ex.get(), cfg, 1);
      std::vector<swg::real> cols(static_cast<size_t>(tab.base.ncols_dev) * static_cast<size_t>(deck.mcgrd));
      solver.pack_m1cols(deck.compda.data(), cols.data());
      const bool ran = ex->upload_state(0, deck.ac2.data(), nullptr, &e5) && ex->upload_m1cols(0, cols.data(), &e5) &&
                       ex->reset_counters(&e5) && solver.begin(&e5) && solver.run(&e5) && ex->download_m1cols(0, cols.data(), &e5);
      check(ran, "B1 solve: " + e5);
      if (ran) {
        std::vector<float> cd(deck.compda.begin(), deck.compda.end());
        const std::vector<float> before = cd;
        std::string me;
        auto untouched = [&] { return std::memcmp(cd.data(), before.data(), cd.size() * sizeof(float)) == 0; };
        const bool r_range = solver.materialize(1, cols.data(), solver.iters_begun(0), solver.iters_done(0), cd.data(), &me);
        check(!r_range && me.find("out of range") != std::string::npos && untouched(), "B1 materialize case 1 of 1 must fail closed: " + me);
        ++b1_probes;
        me.clear();
        const bool r_neg = solver.materialize(-1, cols.data(), solver.iters_begun(0), solver.iters_done(0), cd.data(), &me);
        check(!r_neg && !me.empty() && untouched(), "B1 materialize case -1 must fail closed: " + me);
        ++b1_probes;
        me.clear();
        const bool r_cols = solver.materialize(0, nullptr, solver.iters_begun(0), solver.iters_done(0), cd.data(), &me);
        check(!r_cols && me.find("null buffer") != std::string::npos && untouched(), "B1 materialize without columns must fail closed: " + me);
        ++b1_probes;
        me.clear();
        const bool r_cd = solver.materialize(0, cols.data(), solver.iters_begun(0), solver.iters_done(0), nullptr, &me);
        check(!r_cd && me.find("null buffer") != std::string::npos, "B1 materialize without COMPDA must fail closed: " + me);
        ++b1_probes;
        me.clear();
        const bool r_ok = solver.materialize(0, cols.data(), solver.iters_begun(0), solver.iters_done(0), cd.data(), &me);
        check(r_ok && me.empty() && !untouched(), "B1 positive control: materialize must succeed and write COMPDA: " + me);
        ++b1_probes;
      }
    } else {
      check(false, "B1 create_m1pos: " + e5);
    }
  }
  check(b1_probes == 5, "B1 probe census");

  // ---- Test 6 (B8): m1pos_budget_bytes vs the real executor arenas and the large analytic shapes ---------------
  int32_t b8_probes = 0;
  uint64_t r1_budget_36x32 = 0, r1_budget_36x31 = 0, q2_shape_budget = 0;
  {
    const uint64_t kSlack = 64ull * 1024ull * 1024ull;
    const uint64_t rs = sizeof(swg::real);
    auto budget_of = [&](int32_t B, int32_t bf, int32_t np, int32_t mdc, int32_t msc, int32_t m4) {
      return swg::m1pos_budget_bytes(B, bf, np, mdc, msc, tab.base.ncols_dev, tab.ws_reals, tab.t.max_width, true, true, true, true, 5,
                                     m4, static_cast<int32_t>(tab.af11.size()));
    };
    auto slots_of = [&](int32_t B, int32_t maxw) {
      return std::min<uint64_t>(static_cast<uint64_t>(maxw > 0 ? maxw : 1) * static_cast<uint64_t>(B), 2048ull) *
             static_cast<uint64_t>(tab.ws_reals + 2 * swg::kSlotGuard) * rs;
    };
    // (a) real arenas: the hosted/serve budget formula (all of this deck's terms) admits the arena WITH stored QTL2
    std::vector<std::string> backends = {"cpu"};
#if defined(SWG_HAVE_CUDA)
    backends.push_back("cuda");
#endif
    for (const std::string& be : backends) {
      for (int32_t B : {1, 2, 4, 8}) {
        std::string e6;
        auto ex = swg::make_m1pos_exec(be, tab.mode, false, &e6);
        swg::TExecSpec spec;
        spec.ncase = B;
        spec.tab = &tab.t;
        spec.spcsig = deck.spcsig.data();
        spec.budget_bytes = swg::m1pos_budget_bytes(B, 1, deck.mcgrd, deck.mdc, deck.msc, tab.base.ncols_dev, tab.ws_reals,
                                                    tab.t.max_width, !tab.sbot.empty(), !tab.coslat.empty(), tab.base.iwind != 0,
                                                    tab.forcing.frozen_p_ok, tab.base.itriad, tab.base.triad.msc4d,
                                                    static_cast<int32_t>(tab.af11.size()));
        swg::M1PosExecOptions eopt;  // qtl2_mode Auto: stored when <= 256 MiB and within the budget
        const bool made = ex && ex->create_m1pos(spec, tab, eopt, &e6);
        const uint64_t arena = made ? ex->report().arena_bytes : 0;
        const uint64_t slack = spec.budget_bytes - std::min(spec.budget_bytes, arena);
        const bool stored = made && ex->stored_qtl2_active();
        check(made && arena > 0 && arena <= spec.budget_bytes && stored && slack <= kSlack + slots_of(B, tab.t.max_width) + (1u << 20),
              "B8 " + be + " B=" + std::to_string(B) + ": arena " + std::to_string(arena) + " <= budget " +
                  std::to_string(spec.budget_bytes) + " with stored QTL2 (" + (stored ? "yes" : "no") + "), slack " +
                  std::to_string(slack) + ": " + e6);
        std::printf("{\"b8_arena\":\"%s\",\"B\":%d,\"arena_bytes\":%llu,\"budget_bytes\":%llu,\"stored_qtl2\":%s,\"smem_tile\":%s}\n",
                    be.c_str(), B, static_cast<unsigned long long>(arena), static_cast<unsigned long long>(spec.budget_bytes),
                    stored ? "true" : "false", made && ex->smem_tile_active() ? "true" : "false");
        ++b8_probes;
      }
    }
    // (b) large shapes: every big region of m1pos_exec_cuda.cu is inside the budget (minus slots and the 64 MiB slack)
    auto regions = [&](int32_t B, int32_t np, int32_t mdc, int32_t msc) {
      const uint64_t b = static_cast<uint64_t>(B), k = static_cast<uint64_t>(np), nb = static_cast<uint64_t>(mdc) * static_cast<uint64_t>(msc);
      const uint64_t ks = k * static_cast<uint64_t>(msc) * rs;
      return b * k * nb * rs                                                     // AC2
             + b * static_cast<uint64_t>(tab.base.ncols_dev) * k * rs           // columns
             + b * static_cast<uint64_t>(swg::phys::kConvNumArrays) * k * rs    // convergence history (INSAC/SWSTPC)
             + b * sizeof(swg::phys::ConvCaseSummary) + k                       // summary + conv mask
             + b * k * 2 * rs                                                   // convergence record
             + k * rs + 3 * ks                                                  // DEP2, KWAVE / CGO / SINH2
             + 2 * ks                                                           // CLOC + CGO/CLOC (SMEM tile)
             + k * static_cast<uint64_t>(msc) * sizeof(swg::SbotEntry) + 2 * k * rs  // SBOT, COSLAT/TANLAT
             + k * sizeof(swg::M1PosWPoint) + k * static_cast<uint64_t>(mdc) * rs + 3 * ks   // WPoint, DIRDIS, frozen P
             + 4 * k * (sizeof(swg::TTaskGeom) + sizeof(swg::TTaskState));    // task geometry / state, 4 sweeps (<= k tasks)
    };
    auto q2_of = [&](int32_t np, int32_t m4) { return static_cast<uint64_t>(np) * uint64_t{2} * static_cast<uint64_t>(m4) * rs; };
    struct Shape {
      const char* name;
      int32_t np, mdc, msc;
    };
    const int32_t m4_32 = 32 * 31 / 2, m4_31 = 31 * 30 / 2;  // DCTA pair count msc*(msc-1)/2 (upper bound of MSC4D)
    const int32_t np_q2 = static_cast<int32_t>((swg::kM1Qtl2StoredSoftCapBytes - (uint64_t{8} << 20)) / (uint64_t{2} * static_cast<uint64_t>(m4_32) * rs));
    const Shape shapes[] = {{"r1_1e6_36x32", 1000 * 1000 + 1, 36, 32}, {"r1_1e6_36x31", 1000 * 1000 + 1, 36, 31},
                            {"stored_qtl2_36x32", np_q2, 36, 32}};
    for (const Shape& sh : shapes) {
      const int32_t m4 = sh.msc == 32 ? m4_32 : m4_31;
      const uint64_t bud = budget_of(1, 1, sh.np, sh.mdc, sh.msc, m4);
      const uint64_t reg = regions(1, sh.np, sh.mdc, sh.msc);
      const uint64_t q2 = q2_of(sh.np, m4);
      const bool store = q2 <= swg::kM1Qtl2StoredSoftCapBytes;
      const uint64_t covered = bud - std::min(bud, slots_of(1, tab.t.max_width) + kSlack);
      bool ok = covered >= reg + (store ? q2 : 0);
      if (!store) ok = ok && bud < reg + q2 && bud <= 7200000000ull;  // OTF: no stored allowance, R1 <= 7.2 GB
      check(ok, std::string("B8 shape ") + sh.name + ": budget " + std::to_string(bud) + " must cover regions " + std::to_string(reg) +
                    (store ? " + stored QTL2 " + std::to_string(q2) : std::string(" (OTF, <= 7.2 GB)")));
      std::printf("{\"b8_shape\":\"%s\",\"npoint\":%d,\"budget_bytes\":%llu,\"regions\":%llu,\"qtl2_bytes\":%llu,\"stored_allowance\":%s}\n",
                  sh.name, sh.np, static_cast<unsigned long long>(bud), static_cast<unsigned long long>(reg),
                  static_cast<unsigned long long>(q2), store ? "true" : "false");
      if (sh.msc == 32 && !store) r1_budget_36x32 = bud;
      if (sh.msc == 31) r1_budget_36x31 = bud;
      if (store) q2_shape_budget = bud;
      ++b8_probes;
    }
    // (c) monotone in B and in the forcing count (FullPhysEngine::max_cases bisection)
    bool mono = true;
    for (int32_t B = 1; B < 256; ++B)
      mono = mono && budget_of(B + 1, 1, 50000, 36, 32, m4_32) >= budget_of(B, 1, 50000, 36, 32, m4_32) &&
             budget_of(B, B + 1, 50000, 36, 32, m4_32) >= budget_of(B, B, 50000, 36, 32, m4_32);
    check(mono, "B8 m1pos_budget_bytes non-decreasing in B and nforcing");
    ++b8_probes;
  }
  check(b8_probes == static_cast<int32_t>(4 * (1
#if defined(SWG_HAVE_CUDA)
                                                 + 1
#endif
                                                 )) + 4,
        "B8 probe census");
  // ---- Test 7 (D-30-B2): queue schedule term at high B (B*np > 8.4M) -------------------------------------------
  int32_t q_probes = 0;
  {
    const uint64_t kSlack = 64ull * 1024ull * 1024ull;
    const uint64_t rs = sizeof(swg::real);
    const int32_t m4_32 = 32 * 31 / 2;
    auto al = [](uint64_t n) { return (n + 255ull) & ~255ull; };
    struct QShape {
      int32_t B, np;
    };
    const QShape qs[] = {{64, 200001}, {256, 50001}, {1024, 10001}, {9, 1000001}};
    for (const QShape& q : qs) {
      const uint64_t b = static_cast<uint64_t>(q.B), k = static_cast<uint64_t>(q.np);
      // executor_cuda.cuh plan_and_reserve (queue): "queue slots" + "queue dependency counters" = B * maxtasks int32 each,
      // per sweep "queue indegrees" (n + 1), "queue roots" (<= n + 1), successors (fixed 2n + 2 | CSR (n + 1) + (<= 4n + 1),
      // SORDUP <= 4 successors per task: D-34-B1)
      const uint64_t queue = 2 * al(b * k * 4) + 4 * (3 * al((k + 1) * 4) + al((4 * k + 2) * 4));
      const uint64_t nb = 36ull * 32ull, ks = k * 32ull * rs;
      const uint64_t reg = b * k * nb * rs + b * static_cast<uint64_t>(tab.base.ncols_dev) * k * rs +
                           b * static_cast<uint64_t>(swg::phys::kConvNumArrays) * k * rs + b * sizeof(swg::phys::ConvCaseSummary) + k +
                           b * k * 2 * rs + k * rs + 5 * ks + k * 32ull * sizeof(swg::SbotEntry) + k * rs + 2 * k * rs +
                           k * sizeof(swg::M1PosWPoint) + k * 36ull * rs + 3 * ks + 4 * k * (sizeof(swg::TTaskGeom) + sizeof(swg::TTaskState));
      const uint64_t bud = swg::m1pos_budget_bytes(q.B, 1, q.np, 36, 32, tab.base.ncols_dev, tab.ws_reals, tab.t.max_width, true, true,
                                                   true, true, 5, m4_32, static_cast<int32_t>(tab.af11.size()));
      const uint64_t slots = std::min<uint64_t>(static_cast<uint64_t>(tab.t.max_width > 0 ? tab.t.max_width : 1) * b, 2048ull) *
                             static_cast<uint64_t>(tab.ws_reals + 2 * swg::kSlotGuard) * rs;
      const uint64_t covered = bud - std::min(bud, slots + kSlack);
      const bool high_b = b * k > 8400000ull && 8ull * b * k > kSlack;  // the case the 64 MiB slack alone did not cover
      check(high_b && covered >= reg + queue,
            "D-30-B2 B=" + std::to_string(q.B) + " np=" + std::to_string(q.np) + ": budget - slots - slack " + std::to_string(covered) +
                " must cover regions " + std::to_string(reg) + " + queue schedule " + std::to_string(queue));
      std::printf("{\"d30b2_shape\":\"B%d_np%d\",\"budget_bytes\":%llu,\"regions\":%llu,\"queue_bytes\":%llu,\"covered\":%llu}\n", q.B, q.np,
                  static_cast<unsigned long long>(bud), static_cast<unsigned long long>(reg), static_cast<unsigned long long>(queue),
                  static_cast<unsigned long long>(covered));
      ++q_probes;
    }
    check(r1_budget_36x32 > 0 && r1_budget_36x32 <= 7200000000ull && r1_budget_36x31 > 0 && r1_budget_36x31 <= 7200000000ull,
          "D-30-B2: 10^6-pt B=1 R1 budgets (36x32, 36x31) stay <= 7.2 GB with the queue term");
    ++q_probes;
  }
  check(q_probes == 5, "D-30-B2 probe census");

  // ---- Test 7b (D-34-B1, lane m3-varcf-b2): SORDUP CSR successors ---------------------------------------------------
  //   (a) structural: a task has at most 4 upwind predecessors (k2, k3 at distance 1 and k6, k7 at distance 2 for SORDUP,
  //       swancom1.ftn SORDUP stencil), so every sweep's conflict DAG has succ.size() <= 4 * ntasks and the CSR reservation
  //       succ.size() + 1 (executor_cuda.cuh) fits the 4n + 2 budget term; checked on a SORDUP build of the synthetic deck.
  //   (b) analytic: B = 1 at np = 4.3M (> 4.2M, where the old 2n + 2 term's 16n shortfall exceeded the 64 MiB slack):
  //       budget - slots - slack covers every large region + the queue schedule with 4n CSR successors per sweep.
  //   (c) R1: the 10^6-pt B = 1 budgets stay <= 7.2 GB (Test 6 r1_budget_*), now including the 4n + 2 term.
  int32_t d34_probes = 0;
  double d34_succ_per_task = 0.0;
  {
    FullDeck ds(false);
    ds.in.t.propsc = 2;  // SORDUP (upwind depth 2)
    ds.in.t.iquad = 0;   // keep the deck inside m1pos_supported
    swg::M1PosTables ts;
    std::string why;
    const bool built = swg::build_m1pos_tables(ds.in, swg::M1PosBuildOptions{}, &ts, &why);
    check(built, "D-34-B1 SORDUP synthetic tables: " + why);
    if (built) {
      for (int s = 0; s < 4; ++s) {
        const swg::SweepSchedule& es = ts.t.exec_sched[s];
        const int64_t n = es.ntasks, e = static_cast<int64_t>(es.succ.size());
        check(n > 0 && e <= 4 * n && e + 1 <= 4 * n + 2,
              "D-34-B1 sweep " + std::to_string(s + 1) + ": CSR successors " + std::to_string(e) + " <= 4 * ntasks " + std::to_string(4 * n));
        if (n > 0) d34_succ_per_task = std::max(d34_succ_per_task, static_cast<double>(e) / static_cast<double>(n));
      }
      check(d34_succ_per_task > 2.0, "D-34-B1: the SORDUP probe exceeds 2 successors per task (the old term's assumption)");
      ++d34_probes;
    }
    const uint64_t kSlack = 64ull * 1024ull * 1024ull;
    const uint64_t rs = sizeof(swg::real);
    const int32_t m4_32 = 32 * 31 / 2;
    auto al = [](uint64_t n) { return (n + 255ull) & ~255ull; };
    const uint64_t k = 4300001ull, nb = 36ull * 32ull, ks = k * 32ull * rs;
    const uint64_t queue_csr4 = 2 * al(k * 4) + 4 * (3 * al((k + 1) * 4) + al((4 * k + 1) * 4));
    const uint64_t reg = k * nb * rs + static_cast<uint64_t>(tab.base.ncols_dev) * k * rs +
                         static_cast<uint64_t>(swg::phys::kConvNumArrays) * k * rs + sizeof(swg::phys::ConvCaseSummary) + k + k * 2 * rs +
                         k * rs + 5 * ks + k * 32ull * sizeof(swg::SbotEntry) + k * rs + 2 * k * rs + k * sizeof(swg::M1PosWPoint) +
                         k * 36ull * rs + 3 * ks + 4 * k * (sizeof(swg::TTaskGeom) + sizeof(swg::TTaskState));
    const uint64_t bud = swg::m1pos_budget_bytes(1, 1, static_cast<int32_t>(k), 36, 32, tab.base.ncols_dev, tab.ws_reals, tab.t.max_width,
                                                 true, true, true, true, 5, m4_32, static_cast<int32_t>(tab.af11.size()));
    const uint64_t slots = std::min<uint64_t>(static_cast<uint64_t>(tab.t.max_width > 0 ? tab.t.max_width : 1), 2048ull) *
                           static_cast<uint64_t>(tab.ws_reals + 2 * swg::kSlotGuard) * rs;
    const uint64_t covered = bud - std::min(bud, slots + kSlack);
    check(covered >= reg + queue_csr4, "D-34-B1 B=1 np=4300001: budget - slots - slack " + std::to_string(covered) +
                                           " must cover regions " + std::to_string(reg) + " + queue (4n CSR) " + std::to_string(queue_csr4));
    std::printf("{\"d34b1_shape\":\"B1_np4300001\",\"budget_bytes\":%llu,\"regions\":%llu,\"queue_bytes\":%llu,\"covered\":%llu,"
                "\"sordup_succ_per_task\":%.4f}\n",
                static_cast<unsigned long long>(bud), static_cast<unsigned long long>(reg), static_cast<unsigned long long>(queue_csr4),
                static_cast<unsigned long long>(covered), d34_succ_per_task);
    ++d34_probes;
    check(r1_budget_36x32 > 0 && r1_budget_36x32 <= 7200000000ull && r1_budget_36x31 > 0 && r1_budget_36x31 <= 7200000000ull,
          "D-34-B1: 10^6-pt B=1 R1 budgets stay <= 7.2 GB with the 4n + 2 successor term");
    ++d34_probes;
  }
  check(d34_probes == 3, "D-34-B1 probe census");

  // ---- Test 8: SBOT IBOT = 2 / 3 + VARFR (lane m3-varcf-b1) ------------------------------------------------
  int32_t sb_probes = 0;
  {
    auto sup = [&](const swg::M1PosInput& x, const char* want_sub) {
      std::string why;
      const bool ok = swg::m1pos_supported(x, &why);
      return want_sub == nullptr ? ok : (!ok && why.find(want_sub) != std::string::npos);
    };
    const int32_t jfrc = 55;  // free COMPDA column of the synthetic deck (targets 30..52, solve columns <= 29)
    for (int32_t ibot : {2, 3}) {
      FullDeck d2(true);
      d2.in.t.ibot = ibot;
      d2.in.pbot = {0.f, 0.015f, 0.038f, -0.08f, 0.05f, 2.65f, 0.0001f, 10.f, 30.f};
      d2.in.varfr = 0;
      std::string why;
      check(sup(d2.in, nullptr), "IBOT=" + std::to_string(ibot) + " constant friction is m1pos_supported");
      // lane m3-varcf-b2: the slice predicate admits IBOT 2/3; release refusal is the gpu-implemented feature row (the
      // synthetic deck's PNUMS(30) / LADDS arms are unfixtured: switched off for the admission probe)
      auto adm = [&](swg::M1PosInput x, std::string* w) {
        x.t.pnums[29] = 0.f;
        x.t.ladds = 0;
        x.have_nbspec = true;
        x.nbspec = 0;
        return swg::m1pos_admissible(x, w);
      };
      {
        const bool a = adm(d2.in, &why);
        check(a, "IBOT=" + std::to_string(ibot) + " admitted by m1pos_admissible: " + why);
      }
      // VARFR plane
      d2.in.varfr = 1;
      check(sup(d2.in, "JFRC2 not exported"), "VARFR without exported JFRC2 refused (older capsule)");
      d2.in.have_jfrc2 = true;
      d2.in.jfrc2 = jfrc;
      for (int32_t k = 0; k < d2.mcgrd; ++k)
        d2.compda[static_cast<size_t>((jfrc - 1) * d2.mcgrd + k)] =
            (k == 7) ? 0.f : ((k % 3 == 0) ? (ibot == 2 ? 0.06f : 0.1f) : (ibot == 2 ? 0.015f : 0.005f));
      check(sup(d2.in, nullptr), "IBOT=" + std::to_string(ibot) + " VARFR is m1pos_supported");
      {
        const bool a = adm(d2.in, &why);
        check(a, "IBOT=" + std::to_string(ibot) + " VARFR admitted by m1pos_admissible: " + why);
      }
      {
        swg::M1PosInput x = d2.in;
        x.jfrc2 = x.t.jhs;
        check(sup(x, "JFRC2 aliases a solve column"), "JFRC2 aliasing JHS refused");
        x.jfrc2 = x.jtgt[3];
        check(sup(x, "JFRC2 aliases the target column") || sup(x, "zero list"), "JFRC2 aliasing an ADDDIS target refused");
        x.jfrc2 = 1;
        check(sup(x, "JFRC2 outside"), "JFRC2 = 1 with VARFR refused");
        x = d2.in;
        x.pbot.resize(3);
        check(sup(x, "fewer than 5"), "PBOT(<5) with IBOT 2/3 refused");
        x = d2.in;
        x.varfr = -1;
        check(sup(x, "VARFR not exported"), "unexported VARFR with IBOT 2/3 refused");
        x = d2.in;
        x.t.icur = 1;
        if (ibot == 2) check(sup(x, "currents"), "Collins with currents refused");
      }
      {
        FullDeck d3(true);
        d3.compda = d2.compda;
        d3.in = d2.in;
        d3.in.t.compda = d3.compda.data();
        d3.compda[static_cast<size_t>((jfrc - 1) * d3.mcgrd + 5)] = std::nanf("");
        std::string w3;
        swg::m1pos_supported(d3.in, &w3);
        // the transport base check refuses a non-finite COMPDA column first; the JFRC2 rule backs it up
        check(sup(d3.in, "non-finite COMPDA"), "non-finite FRCOEF refused: " + w3);
      }
      // tables (every executor since lane m3-varcf-b2)
      swg::M1PosTables t2;
      swg::M1PosBuildOptions o2;
      const bool built = swg::build_m1pos_tables(d2.in, o2, &t2, &why);
      check(built, "IBOT=" + std::to_string(ibot) + " host tables: " + why);
      if (built) {
        int64_t fdiff = 0, sdiff = 0, son = 0;
        const float* dep = d2.in.t.col(d2.in.t.jdp2);
        for (int32_t k = 0; k < d2.mcgrd; ++k) {
          if (fbits(t2.frcoef[static_cast<size_t>(k)]) != fbits(d2.compda[static_cast<size_t>((jfrc - 1) * d2.mcgrd + k)])) ++fdiff;
          for (int32_t is = 0; is < d2.msc; ++is) {
            const swg::SbotEntry e = t2.sbot[static_cast<size_t>(k * d2.msc + is)];
            const float kd = t2.t.kwave[static_cast<size_t>(k * d2.msc + is)] * dep[k];
            const bool on = dep[k] > d2.in.t.depmin && dep[k] > 0.f && kd < 10.f;
            const float q = d2.spcsig[static_cast<size_t>(is)] / std::sinh(kd);
            if ((e.on != 0) != on || (on && fbits(e.facb) != fbits(q * q))) ++sdiff;
            son += on;
          }
        }
        check(fdiff == 0 && t2.frcoef.size() == static_cast<size_t>(d2.mcgrd), "FRCOEF plane == COMPDA(:,JFRC2) bitwise");
        check(sdiff == 0 && son > 0, "SBOT IBOT 2/3 table == (SPCSIG/SINH(KD))**2 bitwise (" + std::to_string(sdiff) + " diffs)");
        check(t2.base.varfr == 1 && t2.base.ibot == ibot &&
                  fbits(t2.base.frc_const) == fbits(ibot == 2 ? 0.015f : 0.05f) && fbits(t2.base.pbot4) == fbits(ibot == 3 ? -0.08f : 0.f),
              "IBOT 2/3 params: varfr, frc_const = PBOT(2)|PBOT(5), pbot4 = PBOT(4)");
      }
      sb_probes += 1;
    }
    // CFBOT helper arms (oracle operation order, REAL*4)
    const float g = 9.81f, sq2g = std::sqrt(2.f) * g;
    {
      const swg::phys::M1SbotCf c = swg::phys::m1_sbot_cfbot(2, 0.06f, -0.08f, 0.73f, 0.4f, g);
      check(c.arm == 0 && fbits(c.cfbot) == fbits(0.06f * 0.73f / g), "Collins CFBOT = CFW*UBOT/GRAV bitwise");
    }
    {
      const swg::phys::M1SbotCf c = swg::phys::m1_sbot_cfbot(3, 0.f, -0.08f, 0.5f, 0.6f, g);
      check(c.akn_default && c.arm == 1 && !c.noconv && c.cfbot > 0.f, "Madsen AKN = 0 -> 0.001 and Newton arm");
      // independent transcription of swancom2.ftn:363-384 with AKN = 0.001
      float xdum = -0.08f + std::log10(0.6f / 0.001f), adum = 0.3f;
      for (int j = 1; j <= 50; ++j) {
        const float cdum = adum;
        const float ddum = (adum + std::log10(adum) - xdum) / (1.f + (1.f / adum));
        adum = adum - ddum;
        if (std::fabs(cdum - adum) < 1.e-4f) break;
      }
      const float fw = 1.f / (16.f * (adum * adum));
      check(fbits(c.cfbot) == fbits(0.5f * fw / sq2g), "Madsen Newton CFBOT == transcription bitwise");
    }
    {
      const swg::phys::M1SbotCf c = swg::phys::m1_sbot_cfbot(3, 0.1f, -0.08f, 0.2f, 0.15f, g);  // 0.15/0.1 = 1.5 <= 1.57
      check(c.arm == 2 && !c.akn_default && fbits(c.cfbot) == fbits(0.2f * 0.3f / sq2g), "Madsen FW = 0.3 arm bitwise");
    }
    {
      const swg::phys::M1SbotCf c = swg::phys::m1_sbot_cfbot(3, 0.005f, -0.08f, 0.f, 0.001f, g);  // ETOT = 0 defaults
      check(c.arm == 2 && c.cfbot == 0.f, "Madsen with SINTGRL defaults (UBOT 0, ABRBOT 0.001): CFBOT = 0");
    }
    {
      const swg::phys::M1SbotCf c = swg::phys::m1_sbot_cfbot(3, std::nanf(""), -0.08f, 0.5f, 0.6f, g);
      // .NOT. AKN.NE.0. is false for NaN (AKN stays NaN) and ABRBOT/AKN > 1.57 is false: FW = 0.3, as in the oracle
      check(!c.akn_default && c.arm == 2 && fbits(c.cfbot) == fbits(0.5f * 0.3f / sq2g), "Madsen NaN AKN takes the FW = 0.3 arm");
    }
    sb_probes += 5;
  }
  check(sb_probes == 7, "SBOT IBOT 2/3 probe census");

  // ---- Test 9 (lane m3-varcf-b2): single-source m1_log10f == the host libm log10f (glibc 2.44, correctly rounded) --------
  //   ctest: every 4093rd binary32 pattern over all 2^32 (incl. NaN / negative / subnormal / Inf), the hard-case table
  //   entries, and the special values; --log10f-exhaustive: all 2^32 patterns (the derivation of the hard-case table).
  //   The CUDA build evaluates the same IEEE operations (math/bits.h __dadd_rn / __dmul_rn / __ddiv_rn / __double2float_rn).
  long long log10f_checked = 0, log10f_diffs = 0;
  {
    auto one = [&](uint32_t u) {
      float x;
      std::memcpy(&x, &u, 4);
      const float a = swg::phys::m1_log10f(x), b = std::log10(x);
      ++log10f_checked;
      if (fbits(a) != fbits(b)) {
        if (++log10f_diffs <= 8) std::fprintf(stderr, "log10f(%08x): m1 %08x libm %08x\n", u, fbits(a), fbits(b));
      }
    };
    const uint64_t step = log10f_exhaustive ? 1ull : 4093ull;
    for (uint64_t u = 0; u <= 0xffffffffull; u += step) one(static_cast<uint32_t>(u));
    for (int32_t i = 0; i < swg::phys::sbot23::kLog10fExcN; ++i) one(swg::phys::sbot23::log10f_exc_in(i));
    for (uint32_t u : {0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f800001u, 0xffc00001u, 0x00000001u,
                       0x3f800000u, 0x41200000u, 0x501502f9u, 0x3fc8f5c3u /* 1.57 */, 0x3e99999au /* 0.3 */})
      one(u);
    check(log10f_diffs == 0, "m1_log10f == libm log10f on " + std::to_string(log10f_checked) + " patterns (" +
                                 std::to_string(log10f_diffs) + " diffs)");
  }

  // ---- Test 10 (lane m3-nstat-fullphys, SP-B): NSTATC=1 full physics, ICOND=4 hotstart, DYNDEP=1+ITFRE=1 SWSIP, PROPSC=3 S&L ----
  int32_t spb_probes = 0;
  {
    auto run_cpu_deck = [&](const swg::M1PosInput& min, const swg::M1PosTables& mtab, const float* ac1_in, int32_t force_it,
                            int32_t ord, uint32_t seed_v, std::vector<float>* out_ac2, std::vector<float>* out_ac1,
                            std::vector<float>* out_compda, unsigned long long cnt[swg::kM1NumCounters], bool do_copy_ac1,
                            std::string* rerr) -> bool {
      auto ex = swg::make_m1pos_exec("cpu", mtab.mode, false, rerr);
      if (!ex) return false;
      const bool need_ac1 = (min.t.nstatc == 1) && (min.t.itermx > 1 || min.t.propsc == 3);
      swg::TExecSpec spec;
      spec.ncase = 1;
      spec.tab = &mtab.t;
      spec.spcsig = min.t.spcsig;
      spec.ac1 = need_ac1;
      spec.budget_bytes = swg::m1pos_budget_bytes(
          1, 1, min.t.mcgrd, min.t.mdc, min.t.msc, mtab.base.ncols_dev, mtab.ws_reals, mtab.t.max_width, !mtab.sbot.empty(),
          !mtab.coslat.empty(), mtab.base.iwind != 0, mtab.forcing.frozen_p_ok, mtab.base.itriad, mtab.base.triad.msc4d,
          static_cast<int32_t>(mtab.af11.size()), spec.ac1, mtab.has_dyndep_itfre, mtab.has_sl);
      swg::M1PosExecOptions eopt;
      if (!ex->create_m1pos(spec, mtab, eopt, rerr)) return false;
      check(ex->report().arena_bytes <= spec.budget_bytes, "SP-B arena_bytes <= m1pos_budget_bytes");
      swg::M1PosSolveConfig cfg;
      cfg.order = ord;
      cfg.seed = seed_v;
      cfg.force_iterations = force_it;
      swg::M1PosSolver solver(min, mtab, ex.get(), cfg, 1);
      std::vector<swg::real> cols(static_cast<size_t>(mtab.base.ncols_dev) * static_cast<size_t>(min.t.mcgrd));
      solver.pack_m1cols(min.t.compda, cols.data());
      if (!ex->upload_state(0, min.t.ac2, need_ac1 ? ac1_in : nullptr, rerr) || !ex->upload_m1cols(0, cols.data(), rerr) ||
          !ex->reset_counters(rerr) || !solver.begin(rerr) || !solver.run(rerr) || !solver.finish(rerr))
        return false;
      if (do_copy_ac1 && need_ac1) {
        if (!ex->copy_ac1(rerr)) return false;
      }
      const size_t n_ac = static_cast<size_t>(min.t.mcgrd) * static_cast<size_t>(min.t.nbins());
      const size_t n_cd = static_cast<size_t>(min.t.mcgrd) * static_cast<size_t>(min.t.mcmvar);
      out_ac2->resize(n_ac);
      if (out_ac1) out_ac1->resize(need_ac1 ? n_ac : 0);
      out_compda->assign(min.t.compda, min.t.compda + n_cd);
      if (!ex->download_state(0, out_ac2->data(), (out_ac1 && need_ac1) ? out_ac1->data() : nullptr, nullptr, rerr) ||
          !ex->download_m1cols(0, cols.data(), rerr) || !ex->m1_counters(0, cnt, rerr))
        return false;
      return solver.materialize(0, cols.data(), solver.iters_begun(0), solver.iters_done(0), out_compda->data(), rerr);
    };

    // (10a) NSTATC=1 BSBT full physics: ITERMX=2 with AC1 + copy_ac1 handoff, and ITERMX=1 without AC1
    {
      FullDeck dn(false);
      dn.in.t.nstatc = 1;
      dn.in.t.pnums[29] = 0.f;
      dn.in.t.have_rdtim = true;
      dn.in.t.rdtim = 1.0 / 60.0;
      dn.in.t.itermx = 2;
      std::vector<float> ac1_init(dn.ac2.size());
      for (size_t i = 0; i < ac1_init.size(); ++i) ac1_init[i] = 0.5f * dn.ac2[i];
      dn.in.t.ac1 = ac1_init.data();
      std::string e10;
      swg::M1PosTables tn;
      check(swg::m1pos_supported(dn.in, &e10), "10a NSTATC=1 BSBT supported: " + e10);
      check(swg::build_m1pos_tables(dn.in, swg::M1PosBuildOptions{}, &tn, &e10), "10a NSTATC=1 BSBT tables: " + e10);
      check(!tn.precor && tn.t.params.nstatc == 1 && tn.t.params.rdtim == 1.0 / 60.0, "10a NSTATC=1 disables PRECOR & restores RDTIM");
      std::vector<float> a_out, ac1_out, cd_out;
      unsigned long long cnt[swg::kM1NumCounters] = {};
      check(run_cpu_deck(dn.in, tn, ac1_init.data(), 2, swg::kOrderLevels, 1, &a_out, &ac1_out, &cd_out, cnt, false, &e10),
            "10a NSTATC=1 BSBT ITERMX=2 solve: " + e10);
      check(cnt[swg::kM1CntNstatTime] > 0 && cnt[swg::kM1CntNonFinite] == 0, "10a NSTATC=1 time counter fired, 0 non-finite");
      int64_t ac1_mutated = 0;
      for (size_t i = 0; i < ac1_init.size(); ++i)
        if (fbits(ac1_out[i]) != fbits(ac1_init[i])) ++ac1_mutated;
      check(ac1_mutated == 0, "10a AC1 stays read-only during a timestep solve");
      // copy_ac1 multi-timestep handoff copies device AC2 -> AC1 bitwise
      std::vector<float> a_out2, ac1_after, cd_out2;
      unsigned long long cnt2[swg::kM1NumCounters] = {};
      check(run_cpu_deck(dn.in, tn, ac1_init.data(), 2, swg::kOrderLevels, 1, &a_out2, &ac1_after, &cd_out2, cnt2, true, &e10),
            "10a NSTATC=1 copy_ac1 solve: " + e10);
      int64_t copy_diffs = 0;
      for (size_t i = 0; i < a_out2.size(); ++i)
        if (fbits(ac1_after[i]) != fbits(a_out2[i])) ++copy_diffs;
      check(copy_diffs == 0, "10a copy_ac1 copies device AC2 -> AC1 bitwise");
      // ITERMX=1 without AC1 (ACOLD reads AC2)
      dn.in.t.itermx = 1;
      dn.in.t.ac1 = nullptr;
      swg::M1PosTables tn1;
      check(swg::m1pos_supported(dn.in, &e10) && swg::build_m1pos_tables(dn.in, swg::M1PosBuildOptions{}, &tn1, &e10),
            "10a NSTATC=1 ITERMX=1 (no AC1) tables: " + e10);
      std::vector<float> a_it1, cd_it1;
      unsigned long long cnt1[swg::kM1NumCounters] = {};
      check(run_cpu_deck(dn.in, tn1, nullptr, 1, swg::kOrderLevels, 1, &a_it1, nullptr, &cd_it1, cnt1, false, &e10),
            "10a NSTATC=1 ITERMX=1 solve: " + e10);
      check(cnt1[swg::kM1CntNstatTime] > 0 && cnt1[swg::kM1CntNonFinite] == 0, "10a ITERMX=1 time term fired cleanly");
      ++spb_probes;
    }

    // (10b) Hosted ICOND=4 hotstart disables PRECOR & SPREDT (swancom1.ftn:1453,3460)
    {
      FullDeck dh(false);
      dh.in.t.icond = 4;
      dh.in.t.pnums[29] = 0.f;
      std::string e10;
      swg::M1PosTables th;
      check(swg::m1pos_supported(dh.in, &e10) && swg::build_m1pos_tables(dh.in, swg::M1PosBuildOptions{}, &th, &e10),
            "10b ICOND=4 hotstart tables: " + e10);
      check(!th.precor, "10b ICOND=4 disables PRECOR");
      const swg::M1PosParams p1 = swg::m1pos_iter_params(th, 1, 0, true);
      check(p1.iwind == 5 && p1.iwcap == 7 && p1.iquad == 2 && p1.pn20 == 0.1f && p1.limiter == 1,
            "10b ICOND=4 iter 1 keeps user IWIND=5/IWCAP=7/IQUAD=2/PHILIM without PRECOR override");
      std::vector<float> a_h, cd_h;
      unsigned long long cnt_h[swg::kM1NumCounters] = {};
      check(run_cpu_deck(dh.in, th, nullptr, 1, swg::kOrderLevels, 1, &a_h, nullptr, &cd_h, cnt_h, false, &e10),
            "10b ICOND=4 hotstart solve: " + e10);
      check(cnt_h[swg::kM1CntWndpar] == 0 && cnt_h[swg::kTCntPredClamp] == 0 && cnt_h[swg::kM1CntWcapActive] > 0 &&
                cnt_h[swg::kM1CntSnl2Tasks] > 0,
            "10b ICOND=4 skips WINDP1/SPREDT and runs full IWIND=5/IWCAP=7/IQUAD=2 on iter 1");
      ++spb_probes;
    }

    // (10c) DYNDEP=1 + ITFRE=1 + SWSIP: exact SPROSD CAS (both signs), SWSIP solve, ADDDIS JTSXS, DEP1==DEP2 control
    {
      FullDeck dd(true);
      dd.in.t.nstatc = 1;
      dd.in.t.pnums[29] = 0.f;
      dd.in.t.have_rdtim = true;
      dd.in.t.rdtim = 1.0 / 60.0;
      dd.in.t.dyndep = 1;
      dd.in.t.itfre = 1;
      dd.in.t.pnums[6] = 0.5f;
      dd.in.t.pnums[7] = 1.f;
      dd.in.t.pnums[11] = 1.e-4f;
      dd.in.t.pnums[12] = 0.f;
      dd.in.t.pnums[13] = 20.f;
      dd.in.t.itermx = 2;
      std::vector<float> ac1_d(dd.ac2.begin(), dd.ac2.end());
      dd.in.t.ac1 = ac1_d.data();
      // Rising depth on slots 1..15 (CAS > 0), falling depth on slots 16..mcgrd-1 (CAS < 0); slot 0 stays dry 0
      for (int32_t i = 1; i < dd.mcgrd; ++i) {
        const float d2 = dd.compda[static_cast<size_t>((dd.in.t.jdp2 - 1) * dd.mcgrd + i)];
        dd.compda[static_cast<size_t>((dd.in.t.jdp1 - 1) * dd.mcgrd + i)] = (i <= 15) ? (d2 - 0.5f) : (d2 + 0.4f);
      }
      std::string e10;
      swg::M1PosTables td;
      check(swg::m1pos_supported(dd.in, &e10) && swg::build_m1pos_tables(dd.in, swg::M1PosBuildOptions{}, &td, &e10),
            "10c DYNDEP=1 tables: " + e10);
      check(td.has_dyndep_itfre && td.cas.size() == static_cast<size_t>(dd.mcgrd) * static_cast<size_t>(dd.msc),
            "10c DYNDEP=1 builds CAS table");
      int64_t cas_diffs = 0, cas_pos = 0, cas_neg = 0;
      for (int32_t kp = 0; kp < dd.mcgrd; ++kp) {
        const float d1 = dd.compda[static_cast<size_t>((dd.in.t.jdp1 - 1) * dd.mcgrd + kp)];
        const float d2 = dd.compda[static_cast<size_t>((dd.in.t.jdp2 - 1) * dd.mcgrd + kp)];
        const float cast2 = static_cast<float>(static_cast<double>(d2 - d1) * dd.in.t.rdtim);
        for (int32_t is = 0; is < dd.msc; ++is) {
          float want = 0.f;
          if (d2 > dd.in.t.depmin && d2 > 0.f) {
            const float kw = td.t.kwave[static_cast<size_t>(kp * dd.msc + is)];
            float kd1 = kw * d2;
            if (kd1 > 30.f) kd1 = 30.f;
            want = kw * (dd.spcsig[static_cast<size_t>(is)] / std::sinh(2.f * kd1)) * cast2;
          }
          const float got = td.cas[static_cast<size_t>(kp * dd.msc + is)];
          if (fbits(got) != fbits(want)) ++cas_diffs;
          if (got > 0.f) ++cas_pos;
          if (got < 0.f) ++cas_neg;
        }
      }
      check(cas_diffs == 0 && cas_pos > 0 && cas_neg > 0,
            "10c SPROSD CAS bitwise == transcription with both rising & falling signs (diffs=" + std::to_string(cas_diffs) + ")");
      std::vector<float> a_dyn, cd_dyn;
      unsigned long long cnt_d[swg::kM1NumCounters] = {};
      check(run_cpu_deck(dd.in, td, ac1_d.data(), 2, swg::kOrderLevels, 1, &a_dyn, nullptr, &cd_dyn, cnt_d, false, &e10),
            "10c DYNDEP=1 SWSIP solve: " + e10);
      check(cnt_d[swg::kM1CntDyndepCas] > 0 && cnt_d[swg::kM1CntSwsipIter] > 0 && cnt_d[swg::kM1CntSwsipNoConv] == 0 &&
                cnt_d[swg::kM1CntNonFinite] == 0 && cnt_d[swg::kM1CntAdddis] > 0 &&
                cnt_d[swg::kM1CntAdddisSerial] == cnt_d[swg::kM1CntAdddis],
            "10c SWSIP converged (0 noconv, 0 non-finite) and routed LADDS=1 through serial ADDDIS");
      int64_t tsxs_nz = 0;
      const int32_t jtsxs = dd.in.jtgt[swg::kM1TgtTSXS];
      for (int32_t i = 1; i < dd.mcgrd; ++i)
        if (cd_dyn[static_cast<size_t>((jtsxs - 1) * dd.mcgrd + i)] != 0.f) ++tsxs_nz;
      check(tsxs_nz > 0, "10c DYNDEP=1 ADDDIS populates JTSXS frequency-shift transport column");
      // Control: DEP1 == DEP2 (CAS == 0) -> SWSIP agrees closely with DYNDEP=0 SOLMAT
      FullDeck d0(false), d1(false);
      auto prep_ctrl = [&](FullDeck& dk, int32_t dyndep) {
        dk.in.t.nstatc = 1;
        dk.in.t.pnums[29] = 0.f;
        dk.in.t.have_rdtim = true;
        dk.in.t.rdtim = 1.0 / 60.0;
        dk.in.t.dyndep = dyndep;
        dk.in.t.itfre = 1;
        dk.in.t.pnums[6] = 0.5f;
        dk.in.t.pnums[7] = 1.f;
        dk.in.t.pnums[11] = 1.e-6f;
        dk.in.t.pnums[12] = 0.f;
        dk.in.t.pnums[13] = 40.f;
        dk.in.t.itermx = 2;
      };
      prep_ctrl(d0, 0);
      prep_ctrl(d1, 1);
      std::vector<float> ac1_c(d0.ac2.begin(), d0.ac2.end());
      d0.in.t.ac1 = ac1_c.data();
      d1.in.t.ac1 = ac1_c.data();
      swg::M1PosTables tc0, tc1;
      check(swg::build_m1pos_tables(d0.in, swg::M1PosBuildOptions{}, &tc0, &e10) &&
                swg::build_m1pos_tables(d1.in, swg::M1PosBuildOptions{}, &tc1, &e10),
            "10c DEP1==DEP2 control tables: " + e10);
      std::vector<float> a_c0, cd_c0, a_c1, cd_c1;
      unsigned long long cc0[swg::kM1NumCounters] = {}, cc1[swg::kM1NumCounters] = {};
      check(run_cpu_deck(d0.in, tc0, ac1_c.data(), 1, swg::kOrderLevels, 1, &a_c0, nullptr, &cd_c0, cc0, false, &e10) &&
                run_cpu_deck(d1.in, tc1, ac1_c.data(), 1, swg::kOrderLevels, 1, &a_c1, nullptr, &cd_c1, cc1, false, &e10),
            "10c DEP1==DEP2 control solves: " + e10);
      double max_ctrl_diff = 0.0, max_ref = 0.0;
      for (size_t i = 0; i < a_c0.size(); ++i) {
        const double d = std::fabs(static_cast<double>(a_c1[i]) - static_cast<double>(a_c0[i]));
        if (d > max_ctrl_diff) max_ctrl_diff = d;
        const double r = std::fabs(static_cast<double>(a_c0[i]));
        if (r > max_ref) max_ref = r;
      }
      check(max_ref > 0.0 && max_ctrl_diff <= 1.e-4 * max_ref,
            "10c DEP1==DEP2 SWSIP matches DYNDEP=0 SOLMAT (max_diff=" + std::to_string(max_ctrl_diff) +
                ", max_ref=" + std::to_string(max_ref) + ")");
      ++spb_probes;
    }

    // (10d) PROPSC=3 S&L: 13-pt stencil, dry-neighbor downgrade, upwind_depth=3 DAG, 4-order bit identity, CFL refusal
    {
      FullDeck dsl(false, 12, 10, 200.f, 16);
      dsl.in.t.nstatc = 1;
      dsl.in.t.propsc = 3;
      dsl.in.t.pnums[29] = 0.f;
      dsl.in.t.have_rdtim = true;
      dsl.in.t.rdtim = 1.0 / 60.0;
      dsl.in.t.have_dt = true;
      dsl.in.t.dt = 60.0;
      dsl.in.t.itermx = 2;
      dsl.in.have_wavage = true;
      dsl.in.wavage = 0.f;
      // Smooth 2..7.6 m depths (MYU <= 2.6 < 10 at dt=60s) + dry NE corner block (ix>=9, iy>=7) for PROPSL=1 downgrades
      for (int32_t iy = 0; iy < dsl.myc; ++iy) {
        for (int32_t ix = 0; ix < dsl.mxc; ++ix) {
          const int32_t kp = dsl.kgrpnt[static_cast<size_t>(ix + iy * dsl.mxc)] - 1;
          const float dep = (ix >= 9 && iy >= 7) ? 0.f : (2.0f + 0.4f * static_cast<float>((ix + iy) % 15));
          dsl.compda[static_cast<size_t>((dsl.in.t.jdp1 - 1) * dsl.mcgrd + kp)] = dep;
          dsl.compda[static_cast<size_t>((dsl.in.t.jdp2 - 1) * dsl.mcgrd + kp)] = dep;
        }
      }
      std::vector<float> ac1_sl(dsl.ac2.size());
      for (size_t i = 0; i < ac1_sl.size(); ++i) ac1_sl[i] = 0.6f * dsl.ac2[i];
      dsl.in.t.ac1 = ac1_sl.data();
      std::string e10;
      swg::M1PosTables tsl;
      check(swg::m1pos_supported(dsl.in, &e10) && swg::build_m1pos_tables(dsl.in, swg::M1PosBuildOptions{}, &tsl, &e10),
            "10d PROPSC=3 S&L tables: " + e10);
      check(tsl.has_sl && tsl.sl_active_tasks > 0 && tsl.sl_downgraded_tasks > 0 && tsl.t.proof_violations == 0 &&
                tsl.cgo_dep1.empty(),
            "10d S&L built active + downgraded tasks with 0 proof violations & zero cgo_dep1 when DEP1==DEP2");
      for (int s = 0; s < 4; ++s) {
        const swg::SweepSchedule& es = tsl.t.exec_sched[s];
        check(es.succ2.empty() && !es.roots.empty() && es.ntasks > 0 &&
                  static_cast<int64_t>(es.succ.size()) <= 6 * static_cast<int64_t>(es.ntasks),
              "10d S&L sweep " + std::to_string(s + 1) + " uses <= 6*n CSR schedule with non-empty roots");
      }
      // Run all 4 task execution orders on CPU and require 0 bit diffs!
      std::vector<float> a_lev, cd_lev;
      unsigned long long cnt_lev[swg::kM1NumCounters] = {};
      check(run_cpu_deck(dsl.in, tsl, ac1_sl.data(), 2, swg::kOrderLevels, 1, &a_lev, nullptr, &cd_lev, cnt_lev, false, &e10),
            "10d PROPSC=3 kOrderLevels solve: " + e10);
      check(cnt_lev[swg::kM1CntSandlTasks] > 0 && cnt_lev[swg::kM1CntSandlDowngrade] > 0 && cnt_lev[swg::kM1CntNstatTime] > 0 &&
                cnt_lev[swg::kM1CntNonFinite] == 0,
            "10d PROPSC=3 fired both active S&L and BSBT-downgrade tasks with 0 non-finite");
      for (const int32_t ord : {swg::kOrderSerial, swg::kOrderShuffled, swg::kOrderTopo}) {
        std::vector<float> a_o, cd_o;
        unsigned long long cnt_o[swg::kM1NumCounters] = {};
        check(run_cpu_deck(dsl.in, tsl, ac1_sl.data(), 2, ord, 42, &a_o, nullptr, &cd_o, cnt_o, false, &e10),
              "10d PROPSC=3 order solve: " + e10);
        int64_t odiffs = 0;
        for (size_t i = 0; i < a_lev.size(); ++i)
          if (fbits(a_o[i]) != fbits(a_lev[i])) ++odiffs;
        for (size_t i = 0; i < cd_lev.size(); ++i)
          if (fbits(cd_o[i]) != fbits(cd_lev[i])) ++odiffs;
        check(odiffs == 0, "10d PROPSC=3 upwind_depth=3 DAG order bit-identical (diffs=" + std::to_string(odiffs) + ")");
      }
      // DEP1 != DEP2 allocates cgo_dep1 via kscip1(DEP1)
      dsl.compda[static_cast<size_t>((dsl.in.t.jdp1 - 1) * dsl.mcgrd + 2)] += 0.5f;
      swg::M1PosTables tsl_d1;
      check(swg::build_m1pos_tables(dsl.in, swg::M1PosBuildOptions{}, &tsl_d1, &e10) &&
                tsl_d1.cgo_dep1.size() == static_cast<size_t>(dsl.mcgrd) * static_cast<size_t>(dsl.msc),
            "10d PROPSC=3 builds cgo_dep1 when DEP1 != DEP2");
      // CFL guard MYU > 10 fails closed
      dsl.in.t.dt = 600.0;
      dsl.in.t.rdtim = 1.0 / 600.0;
      swg::M1PosTables tsl_bad;
      std::string cfl_err;
      check(!swg::build_m1pos_tables(dsl.in, swg::M1PosBuildOptions{}, &tsl_bad, &cfl_err) &&
                cfl_err.find("MYU > 10") != std::string::npos,
            "10d PROPSC=3 refuses CFL MYU > 10: " + cfl_err);
      // A2 anti-GSE fail-closed: PROPSC=3 refuses missing WAVAGE and WAVAGE > 0
      {
        swg::M1PosInput wmiss = dsl.in;
        wmiss.have_wavage = false;
        std::string we;
        check(!swg::m1pos_supported(wmiss, &we) && we.find("WAVAGE") != std::string::npos,
              "10d PROPSC=3 refuses missing WAVAGE export: " + we);
        swg::M1PosInput wgse = dsl.in;
        wgse.have_wavage = true;
        wgse.wavage = 43200.f;  // 12 HR
        we.clear();
        check(!swg::m1pos_supported(wgse, &we) && we.find("WAVAGE > 0") != std::string::npos,
              "10d PROPSC=3 refuses anti-GSE WAVAGE > 0: " + we);
      }
      ++spb_probes;
    }

    // (10e) SINTGRL EMAX rescale MAX(0., fac*AC2) (swancom1.ftn:5819): IEEE -0.0f -> +0.0f is exact Fortran
    // and device-counted in kM1CntEmaxNegZero in both strict and prod, while true x < 0 or NaN stays strictly
    // fail-closed in kM1CntEmaxClamp (witnessed bit-exact on operational martianez & punta-hidalgo-este).
    {
      const float pos = 1.25f, pzero = 0.0f, nzero = -0.0f, neg = -1.e-30f;
      const float qnan = std::numeric_limits<float>::quiet_NaN();
      float out = 0.f;
      check(!swg::phys::m1_max0_changed(pos, true, &out) && fbits(out) == fbits(pos), "10e m1_max0 +1.25");
      check(!swg::phys::m1_max0_changed(pzero, true, &out) && fbits(out) == 0u, "10e m1_max0 +0.0");
      check(!swg::phys::m1_max0_changed(nzero, true, &out) && fbits(out) == 0u, "10e m1_max0 -0.0 -> +0.0 allowed");
      check(swg::phys::m1_max0_changed(neg, true, &out) && fbits(out) == 0u, "10e m1_max0 -1e-30 stays uncovered");
      check(swg::phys::m1_max0_changed(qnan, true, &out) && fbits(out) == 0u, "10e m1_max0 NaN stays uncovered");
      check(!swg::phys::m1f_max0_changed(pos, true, &out) && fbits(out) == fbits(pos), "10e m1f_max0 +1.25");
      check(!swg::phys::m1f_max0_changed(pzero, true, &out) && fbits(out) == 0u, "10e m1f_max0 +0.0");
      check(!swg::phys::m1f_max0_changed(nzero, true, &out) && fbits(out) == 0u, "10e m1f_max0 -0.0 -> +0.0 allowed");
      check(swg::phys::m1f_max0_changed(neg, true, &out) && fbits(out) == 0u, "10e m1f_max0 -1e-30 stays uncovered");
      check(swg::phys::m1f_max0_changed(qnan, true, &out) && fbits(out) == 0u, "10e m1f_max0 NaN stays uncovered");
      // End-to-end CPU M1PosPointFn solve with ETOT > EMAX and one -0.0f bin vs one -1e-30f bin:
      FullDeck em(false);
      em.in.t.icond = 4;  // skip SPREDT predictor so iter-1 SINTGRL sees the exact seeded AC2 bins
      em.in.t.pnums[29] = 0.f;
      for (int32_t k = 1; k < em.mcgrd; ++k) {
        em.compda[static_cast<size_t>((em.in.t.jdp1 - 1) * em.mcgrd + k)] = 0.2f;
        em.compda[static_cast<size_t>((em.in.t.jdp2 - 1) * em.mcgrd + k)] = 0.2f;
      }
      const size_t nb = static_cast<size_t>(em.mdc) * static_cast<size_t>(em.msc);
      for (int32_t k = 1; k < em.mcgrd; ++k) {
        for (size_t bi = 0; bi < nb; ++bi) em.ac2[static_cast<size_t>(k) * nb + bi] = 1.0f;
      }
      const int32_t k_int = em.kgrpnt[static_cast<size_t>(2 + 2 * em.mxc)] - 1;
      em.ac2[static_cast<size_t>(k_int) * nb] = -0.0f;
      std::string em_err;
      swg::M1PosTables em_tab;
      check(swg::m1pos_supported(em.in, &em_err) && swg::build_m1pos_tables(em.in, swg::M1PosBuildOptions{}, &em_tab, &em_err),
            "10e EMAX -0.0f tables: " + em_err);
      std::vector<float> em_a, em_cd;
      unsigned long long em_cnt[swg::kM1NumCounters] = {};
      check(run_cpu_deck(em.in, em_tab, nullptr, 1, swg::kOrderLevels, 1, &em_a, nullptr, &em_cd, em_cnt, false, &em_err),
            "10e EMAX -0.0f solve succeeded: " + em_err);
      check(em_cnt[swg::kM1CntEmaxRescale] > 0 && em_cnt[swg::kM1CntEmaxNegZero] > 0 && em_cnt[swg::kM1CntEmaxClamp] == 0,
            "10e EMAX -0.0f counted in emax_negzero with emax_clamp==0");
      em.ac2[static_cast<size_t>(k_int) * nb] = -1.e-10f;
      unsigned long long em_cnt_neg[swg::kM1NumCounters] = {};
      std::string neg_err;
      const bool neg_ok = run_cpu_deck(em.in, em_tab, nullptr, 1, swg::kOrderLevels, 1, &em_a, nullptr, &em_cd, em_cnt_neg, false, &neg_err);
      check(!neg_ok && neg_err.find("emax_clamp") != std::string::npos,
            "10e EMAX true negative -1e-10f stays fail-closed in emax_clamp (err=" + neg_err + ")");
    }

    // (10f) KSCIP1 exact threshold (SND == 2.5f, 1e-6f) & shallow-water arm (SND < 1e-6f) bit-exact vs
    // verbatim oracle/build/serial/swanser.o (swanser.ftn:694-725, L0333; operational la-tejita 04Z).
    {
      const float grav = 9.81f, d = 9.81f;  // sqrt(d/grav) == 1.0f -> snd == sig exactly
      const float sig[7] = {2.5f, std::nextafterf(2.5f, 0.f), std::nextafterf(2.5f, 10.f),
                            1.e-6f, std::nextafterf(1.e-6f, 0.f), 5.e-7f, std::nextafterf(1.e-6f, 1.f)};
      const uint32_t exp_k[7] = {0x3F231950u, 0x3F23216Au, 0x3F231952u, 0x33DAE858u, 0x33DAE857u, 0x335AE858u, 0x33DAE85Au};
      const uint32_t exp_cg[7] = {0x3FFB22D2u, 0x3FFB1C51u, 0x3FFB22D0u, 0x411CF5C3u, 0x411CF5C3u, 0x411CF5C3u, 0x411CF5C3u};
      float kw[7] = {}, cg[7] = {};
      int64_t arms[4] = {};
      swg::kscip1(7, sig, d, grav, kw, cg, arms);
      check(arms[0] == 2 && arms[1] == 3 && arms[2] == 2 && arms[3] == 2, "10f KSCIP1 arm census (2 deep, 3 mid, 2 shallow, 2 tie)");
      for (int i = 0; i < 7; ++i) {
        check(fbits(kw[i]) == exp_k[i] && fbits(cg[i]) == exp_cg[i], "10f KSCIP1 bit-exact vs verbatim swanser.o idx=" + std::to_string(i));
      }
      // Also prove build_m1pos_tables succeeds cleanly on a wet cell hitting SND == 2.5f exactly!
      FullDeck dk_tie(false);
      float dhit = 0.f;
      for (int32_t is = 0; is < dk_tie.msc && dhit == 0.f; ++is) {
        float cand = dk_tie.in.t.grav * (2.5f / dk_tie.spcsig[static_cast<size_t>(is)]) * (2.5f / dk_tie.spcsig[static_cast<size_t>(is)]);
        for (int s = 0; s < 400; ++s) cand = std::nextafterf(cand, 0.f);
        for (int s = 0; s < 800 && dhit == 0.f; ++s, cand = std::nextafterf(cand, 1.e30f))
          if (dk_tie.spcsig[static_cast<size_t>(is)] * std::sqrt(cand / dk_tie.in.t.grav) == 2.5f) dhit = cand;
      }
      check(dhit > 0.f, "10f found exact SND==2.5f depth on FullDeck spectral grid");
      dk_tie.compda[static_cast<size_t>((dk_tie.in.t.jdp1 - 1) * dk_tie.mcgrd + 2)] = dhit;
      dk_tie.compda[static_cast<size_t>((dk_tie.in.t.jdp2 - 1) * dk_tie.mcgrd + 2)] = dhit;
      swg::M1PosTables t_tie;
      std::string err_tie;
      check(swg::build_m1pos_tables(dk_tie.in, swg::M1PosBuildOptions{}, &t_tie, &err_tie) && t_tie.t.kscip_arms[3] >= 1,
            "10f build_m1pos_tables admits SND==2.5f tie cleanly: " + err_tie);
    }
  }
  check(spb_probes == 4, "SP-B probe census");

  std::printf("{\"ok\":%s,\"fp_profile\":\"%s\",\"qtl2_checked\":%lld,\"qtl2_diffs\":%lld,\"adddis_diffs\":%lld,"
              "\"nest_bgridp_diffs\":%lld,\"nest_ac2_diffs\":%lld,\"nest_hsibc_diffs\":%lld,\"nest_bnd_written\":%d,"
              "\"b1_probes\":%d,\"b8_probes\":%d,\"r1_budget_36x32\":%llu,\"r1_budget_36x31\":%llu,\"q2_shape_budget\":%llu,"
              "\"d30b2_probes\":%d,\"d34b1_probes\":%d,\"sbot23_probes\":%d,\"spb_probes\":%d,\"log10f_checked\":%lld,\"log10f_diffs\":%lld,\"failures\":%d}\n",
              g_fails == 0 ? "true" : "false", swg::ActiveFpProfile::name(),
              static_cast<long long>(qtl2_checked), static_cast<long long>(qtl2_diffs),
              static_cast<long long>(adddis_diffs), static_cast<long long>(nest_bgridp_diffs),
              static_cast<long long>(nest_ac2_diffs), static_cast<long long>(nest_hsibc_diffs),
              nest_bnd_written, b1_probes, b8_probes, static_cast<unsigned long long>(r1_budget_36x32),
              static_cast<unsigned long long>(r1_budget_36x31), static_cast<unsigned long long>(q2_shape_budget), q_probes, d34_probes, sb_probes,
              spb_probes, static_cast<long long>(log10f_checked), static_cast<long long>(log10f_diffs), g_fails);
  return g_fails == 0 ? 0 : 1;
}
