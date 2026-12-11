// lane/stage2-setup-surfbeat: bit-exact comparison of the single-source port (src/phys/setup_solver) against the
// verbatim compiled pristine SWAN 41.51 objects (records written by swan_ref_driver.f90).
//   CPU build:  g++ -x c++  -> serial reference executors
//   CUDA build: nvcc -x cu  -> serial executors on the host AND the CUDA executors on the device, both compared
// Usage: test_setup_solver --ref <records> [--only <prefix>]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "phys/setup_solver/obst_ext.h"
#include "phys/setup_solver/setup2d.h"
#include "phys/setup_solver/surfbeat.h"
#include "phys/setup_solver/unstruct_diff_force.h"
#ifdef __CUDACC__
#include "phys/setup_solver/d_m4_cuda.cuh"
#include "phys/setup_solver/setup_cuda.cuh"
#include "phys/setup_solver/surfbeat_cuda.cuh"
#endif
#include "rec_io.h"

using swg::real;
using swg_test::RecFile;
using swg_test::bitdiff;
namespace su = swg::phys::setup;
namespace sb = swg::phys::srfb;

namespace {

int g_fail = 0;
size_t g_cmp = 0;

void check(const std::string& name, size_t nd, size_t n) {
  g_cmp += n;
  if (nd != 0) {
    ++g_fail;
    std::printf("[FAIL] %s: %zu / %zu words differ\n", name.c_str(), nd, n);
  }
}

void check_i(const std::string& name, const std::vector<int32_t>& ref, const int32_t* got, size_t n) {
  g_cmp += n;
  if (ref.size() != n) {
    ++g_fail;
    std::printf("[FAIL] %s: size mismatch ref=%zu got=%zu\n", name.c_str(), ref.size(), n);
    return;
  }
  size_t nd = 0;
  for (size_t i = 0; i < n; ++i) {
    if (ref[i] != got[i]) {
      if (nd < 5) std::printf("  [diff] %s[%zu]: ref=%d got=%d\n", name.c_str(), i, ref[i], got[i]);
      ++nd;
    }
  }
  if (nd != 0) {
    ++g_fail;
    std::printf("[FAIL] %s: %zu / %zu ints differ\n", name.c_str(), nd, n);
  }
}

void check_i1(const std::string& name, int32_t ref, int32_t got) {
  ++g_cmp;
  if (ref != got) {
    ++g_fail;
    std::printf("[FAIL] %s: ref=%d got=%d\n", name.c_str(), ref, got);
  }
}

// ----------------------------------------------------------------------------------------------- SETUPP
struct SetupCase {
  su::SetupConst c;
  std::vector<int32_t> kgr;
  std::vector<real> xcg, ycg, spcsig, spcdir, ac2, depsav, dep2, setup2;
};

SetupCase load_setup(const RecFile& rf, const std::string& t) {
  SetupCase s;
  const std::vector<int32_t> ic = rf.i(t + ".iconst");
  const std::vector<real> cp = rf.f(t + ".cpar");
  s.c.mxc = ic[0];
  s.c.myc = ic[1];
  s.c.mcgrd = ic[2];
  s.c.mdc = ic[3];
  s.c.msc = ic[4];
  s.c.oned = ic[5];
  s.c.lsetup = ic[6];
  s.c.depmin = cp[0];
  s.c.grav = cp[1];
  s.c.ddir = cp[2];
  s.c.frintf = cp[3];
  s.c.cospc = cp[4];
  s.c.sinpc = cp[5];
  s.c.psetup2 = cp[6];
  s.c.pnums23 = cp[7];
  s.c.pnums24 = cp[8];
  s.c.pnums25 = cp[9];
  s.kgr = rf.i(t + ".kgrpnt");
  s.xcg = rf.f(t + ".xcgrid");
  s.ycg = rf.f(t + ".ycgrid");
  s.spcsig = rf.f(t + ".spcsig");
  s.spcdir = rf.f(t + ".spcdir");
  s.ac2 = rf.f(t + ".ac2");
  s.depsav = rf.f(t + ".depsav");
  s.dep2 = rf.f(t + ".dep2_in");
  s.setup2 = rf.f(t + ".setup2_in");
  return s;
}

void compare_setup(const RecFile& rf, const std::string& t, const char* exec, const std::vector<real>& setpda,
                   const std::vector<real>& setup2, const std::vector<real>& dep2, int32_t csetup) {
  const std::string p = t + "[" + exec + "]";
  check(p + ".setpda", bitdiff(p + ".setpda", rf.f(t + ".out.setpda"), setpda.data(), setpda.size()), setpda.size());
  check(p + ".setup2", bitdiff(p + ".setup2", rf.f(t + ".out.setup2"), setup2.data(), setup2.size()), setup2.size());
  check(p + ".dep2", bitdiff(p + ".dep2", rf.f(t + ".out.dep2"), dep2.data(), dep2.size()), dep2.size());
  check_i1(p + ".csetup", rf.i1(t + ".out.csetup"), csetup);
}

void run_setup(const RecFile& rf, const std::string& t) {
  SetupCase s = load_setup(rf, t);
  std::vector<real> setpda(static_cast<size_t>(s.c.mcgrd) * su::kMstpda, real(0.0f));
  std::vector<real> setup2 = s.setup2, dep2 = s.dep2;
  su::SetupIo io{s.kgr.data(), s.ac2.data(), s.xcg.data(), s.ycg.data(), s.spcsig.data(), s.spcdir.data(),
                 s.depsav.data(), dep2.data(), setup2.data(), setpda.data()};
  const su::SetupResult r = su::setupp_serial(s.c, io);
  std::printf("  %-12s serial: grid %dx%d mcgrd %d nwet %d  SOR it %d csetup %d ev 0x%02x idxmax %d\n", t.c_str(),
              s.c.mxc, s.c.myc, s.c.mcgrd, rf.i1(t + ".nwet"), r.sor_iters, r.csetup, r.ev, r.idxmax);
  compare_setup(rf, t, "serial", setpda, setup2, dep2, r.csetup);
#ifdef __CUDACC__
  std::vector<real> setpda_g(setpda.size(), real(0.0f));
  std::vector<real> setup2_g = s.setup2, dep2_g = s.dep2;
  su::cuda::SetupDeviceRun g = su::cuda::setupp_device(s.c, s.kgr, s.xcg, s.ycg, s.spcsig, s.spcdir, s.ac2, s.depsav,
                                                       dep2_g, setup2_g, setpda_g);
  std::printf("  %-12s cuda:   SOR it %d csetup %d ev 0x%02x levels %d\n", t.c_str(), g.res.sor_iters, g.res.csetup,
              g.res.ev, g.levels);
  compare_setup(rf, t, "cuda", setpda_g, setup2_g, dep2_g, g.res.csetup);
  if (g.err != cudaSuccess || g.res.sor_iters != r.sor_iters || (g.res.ev & ~su::kSetupEvSorSerialPath) != r.ev ||
      g.res.idxmax != r.idxmax || g.res.csetup != r.csetup) {
    ++g_fail;
    std::printf("[FAIL] %s cuda vs serial iterations/events differ\n", t.c_str());
  }
#endif
}

// ----------------------------------------------------------------------------------------------- CHGBAS
void run_chgbas(const RecFile& rf, const std::string& t) {
  const std::vector<int32_t> ic = rf.i(t + ".iconst");
  const int32_t n1 = ic[0], n2 = ic[1];
  const real period = rf.f(t + ".period")[0];
  const std::vector<real> x1 = rf.f(t + ".x1");
  const std::vector<real> x2 = rf.f(t + ".x2");
  const std::vector<real> y1 = rf.f(t + ".y1");
  std::vector<real> y2(static_cast<size_t>(n2), real(0.0f));
  const uint32_t ev = sb::chgbas_point(x1.data(), x2.data(), period, y1.data(), y2.data(), n1, n2);
  const int32_t leverr = rf.i1(t + ".out.leverr");
  std::printf("  %-12s serial: n1=%d n2=%d period=%.2f ev=0x%02x leverr=%d\n", t.c_str(), n1, n2,
              static_cast<double>(period), ev, leverr);
  check(t + "[serial].y2", bitdiff(t + "[serial].y2", rf.f(t + ".out.y2"), y2.data(), y2.size()), y2.size());
  check_i1(t + "[serial].ev_has_err", leverr > 0 ? 1 : 0, ev != 0u ? 1 : 0);
#ifdef __CUDACC__
  std::vector<real> y2_g;
  sb::cuda::ChgbasDeviceRun g = sb::cuda::chgbas_device(x1, x2, period, y1, y2_g);
  check(t + "[cuda].y2", bitdiff(t + "[cuda].y2", rf.f(t + ".out.y2"), y2_g.data(), y2_g.size()), y2_g.size());
  check_i1(t + "[cuda].ev", static_cast<int32_t>(ev), static_cast<int32_t>(g.ev));
  if (g.err != cudaSuccess) {
    ++g_fail;
    std::printf("[FAIL] %s cuda error %d\n", t.c_str(), static_cast<int>(g.err));
  }
#endif
}

// ----------------------------------------------------------------------------------------------- SwanIEM Surfbeat
void run_surfbeat(const RecFile& rf, const std::string& t) {
  const std::vector<int32_t> ic = rf.i(t + ".iconst");
  const std::vector<real> cp = rf.f(t + ".cpar");
  sb::IemConst c;
  c.mxc = ic[0];
  c.myc = ic[1];
  c.mcgrd = ic[2];
  c.mdc = ic[3];
  c.msc = ic[4];
  c.nmax = ic[5];
  c.sflog = ic[6];
  const int32_t only_ncalc = ic[7];
  c.depmin = cp[0];
  c.dx = cp[1];
  c.grav = cp[2];
  c.pi = cp[3];
  c.pi2 = cp[4];
  c.ddir = cp[5];
  c.frintf = cp[6];
  c.rho = cp[7];
  c.gamma = cp[8];
  c.dfiem = cp[9];
  c.e_trsh = cp[10];
  const real sig1_old = cp[11];

  const std::vector<int32_t> kgr = rf.i(t + ".kgrpnt");
  const std::vector<real> ac2 = rf.f(t + ".ac2");
  const std::vector<real> dep2 = rf.f(t + ".dep2");
  const std::vector<real> hsibc = rf.f(t + ".hsibc");
  const std::vector<real> spcsig = rf.f(t + ".spcsig");
  const std::vector<real> spcdir = rf.f(t + ".spcdir");

  // 1. SwanIEMmeanwav
  const int32_t nf_pred = sb::iem_meanwav_nf(c, spcsig.data());
  std::vector<real> hs(static_cast<size_t>(c.mcgrd), real(0.0f));
  std::vector<real> freq(static_cast<size_t>(nf_pred), real(0.0f));
  std::vector<real> e0(static_cast<size_t>(c.mdc * nf_pred), real(0.0f));
  std::vector<real> s1(static_cast<size_t>(c.msc)), s2(static_cast<size_t>(nf_pred));
  int32_t nf = 0;
  const uint32_t ev_mw = sb::iem_meanwav_serial(c, kgr.data(), ac2.data(), hsibc.data(), spcsig.data(), hs.data(), nf,
                                                freq.data(), e0.data(), s1.data(), s2.data());
  check_i1(t + "[serial].nf", rf.i1(t + ".out.nf"), nf);
  check(t + "[serial].hs", bitdiff(t + "[serial].hs", rf.f(t + ".out.hs"), hs.data(), hs.size()), hs.size());
  check(t + "[serial].freq", bitdiff(t + "[serial].freq", rf.f(t + ".out.freq"), freq.data(), freq.size()),
        freq.size());
  check(t + "[serial].e0", bitdiff(t + "[serial].e0", rf.f(t + ".out.e0"), e0.data(), e0.size()), e0.size());

  // 2. SwanIEMncalc
  const int32_t nnf_cap = std::max(1, swg::phys::smath::ceil_i((freq[static_cast<size_t>(nf - 1)] / c.pi2) / c.dfiem));
  std::vector<int32_t> iwt(static_cast<size_t>(c.mdc * nf)), itt(static_cast<size_t>(c.mdc * nf));
  std::vector<int32_t> iss(static_cast<size_t>(nnf_cap)), iw(static_cast<size_t>(nnf_cap));
  const sb::IemNcalcResult nr =
      sb::iem_ncalc_exec(c, nf, freq.data(), e0.data(), iwt.data(), itt.data(), iss.data(), iw.data());
  iwt.resize(static_cast<size_t>(nr.nif));
  itt.resize(static_cast<size_t>(nr.nif));
  iss.resize(static_cast<size_t>(nr.nff));
  check_i1(t + "[serial].ntf", rf.i1(t + ".out.ntf"), nr.ntf);
  check_i1(t + "[serial].nif", rf.i1(t + ".out.nif"), nr.nif);
  check_i1(t + "[serial].nff", rf.i1(t + ".out.nff"), nr.nff);
  const int32_t ncalc_err = rf.i1(t + ".out.ncalc_err");
  check_i1(t + "[serial].ncalc_missing_ev", ncalc_err >= 4 ? 1 : 0, (nr.ev & sb::kSrfbEvTooMuchMissing) ? 1 : 0);
  check_i(t + "[serial].iwt", rf.i(t + ".out.iwt"), iwt.data(), iwt.size());
  check_i(t + "[serial].itt", rf.i(t + ".out.itt"), itt.data(), itt.size());
  check_i(t + "[serial].iss", rf.i(t + ".out.iss"), iss.data(), iss.size());

#ifdef __CUDACC__
  std::vector<real> hs_g, freq_g, e0_g;
  sb::cuda::MeanwavDeviceRun mw_g = sb::cuda::iem_meanwav_device(c, kgr, ac2, hsibc, spcsig, hs_g, freq_g, e0_g);
  check_i1(t + "[cuda].nf", rf.i1(t + ".out.nf"), mw_g.nf);
  check(t + "[cuda].hs", bitdiff(t + "[cuda].hs", rf.f(t + ".out.hs"), hs_g.data(), hs_g.size()), hs_g.size());
  check(t + "[cuda].freq", bitdiff(t + "[cuda].freq", rf.f(t + ".out.freq"), freq_g.data(), freq_g.size()),
        freq_g.size());
  check(t + "[cuda].e0", bitdiff(t + "[cuda].e0", rf.f(t + ".out.e0"), e0_g.data(), e0_g.size()), e0_g.size());
  std::vector<int32_t> iwt_g, itt_g, iss_g;
  sb::cuda::NcalcDeviceRun nc_g = sb::cuda::iem_ncalc_device(c, nf, freq_g, e0_g, iwt_g, itt_g, iss_g);
  check_i1(t + "[cuda].ntf", nr.ntf, nc_g.res.ntf);
  check_i1(t + "[cuda].nif", nr.nif, nc_g.res.nif);
  check_i1(t + "[cuda].nff", nr.nff, nc_g.res.nff);
  check_i1(t + "[cuda].ncalc_ev", static_cast<int32_t>(nr.ev), static_cast<int32_t>(nc_g.res.ev));
  check_i(t + "[cuda].iwt", rf.i(t + ".out.iwt"), iwt_g.data(), iwt_g.size());
  check_i(t + "[cuda].itt", rf.i(t + ".out.itt"), itt_g.data(), itt_g.size());
  check_i(t + "[cuda].iss", rf.i(t + ".out.iss"), iss_g.data(), iss_g.size());
  if (mw_g.err != cudaSuccess || nc_g.err != cudaSuccess) {
    ++g_fail;
    std::printf("[FAIL] %s cuda meanwav/ncalc err\n", t.c_str());
  }
#endif

  if (only_ncalc != 0) {
    std::printf("  %-12s serial: nf=%d ntf=%d nif=%d nff=%d ev_mw=0x%02x ev_nc=0x%02x (only_ncalc)\n", t.c_str(), nf,
                nr.ntf, nr.nif, nr.nff, ev_mw, nr.ev);
    return;
  }

  // 3. SwanIEMsrfbeat
  const size_t npts = static_cast<size_t>(c.mxc * c.myc);
  std::vector<real> cg(static_cast<size_t>(c.mcgrd)), n_arr(static_cast<size_t>(c.mcgrd));
  std::vector<real> tb(npts), ctb(npts), stb(npts), cgx(npts), kblx(npts), f1(npts), f2(npts), f3(npts);
  std::vector<int32_t> jdl(static_cast<size_t>(c.mxc));
  std::vector<real> w0(static_cast<size_t>(c.mxc)), w1(static_cast<size_t>(c.mxc));
  sb::IemSrfbeatScratch sc{cg.data(),   n_arr.data(), tb.data(), ctb.data(), stb.data(), cgx.data(), kblx.data(),
                           f1.data(),   f2.data(),    f3.data(), jdl.data(), w0.data(),  w1.data()};
  std::vector<real> ebig(static_cast<size_t>(c.mdc * nr.ntf * c.mcgrd), real(0.0f));
  const uint32_t ev_sb =
      sb::iem_srfbeat_serial(c, nr.ntf, nr.nif, nr.nff, iwt.data(), itt.data(), iss.data(), freq.data(), e0.data(),
                             hs.data(), ac2.data(), dep2.data(), spcdir.data(), kgr.data(), spcsig.data(), sc,
                             ebig.data());
  check(t + "[serial].ebig", bitdiff(t + "[serial].ebig", rf.f(t + ".out.ebig"), ebig.data(), ebig.size()),
        ebig.size());

  // 4. SwanIEMinitig
  const sb::IemInitigHeader plan = sb::iem_initig_plan(c, nr.ntf, sig1_old);
  std::vector<real> spcsig_ig(static_cast<size_t>(plan.msc_ig));
  std::vector<real> sigpow_ig(static_cast<size_t>(plan.msc_ig * 6));
  std::vector<real> ac2_ig(static_cast<size_t>(c.mdc * plan.msc_ig * c.mcgrd));
  std::vector<real> ebig_ig(static_cast<size_t>(c.mdc * plan.msc_ig * c.mcgrd));
  std::vector<real> freqs_t(static_cast<size_t>(nr.ntf)), sp1_t(static_cast<size_t>(nr.ntf)),
      sp2_t(static_cast<size_t>(plan.msc_ig));
  sb::IemInitigHeader hdr;
  const uint32_t ev_ig =
      sb::iem_initig_serial(c, nr.ntf, nf, sig1_old, kgr.data(), freq.data(), ebig.data(), hdr, spcsig_ig.data(),
                            sigpow_ig.data(), ac2_ig.data(), ebig_ig.data(), freqs_t.data(), sp1_t.data(),
                            sp2_t.data());
  check_i1(t + "[serial].msc_ig", rf.i1(t + ".out.msc_ig"), hdr.msc_ig);
  if (c.sflog != 0) {
    check(t + "[serial].frintf_ig",
          bitdiff(t + "[serial].frintf_ig", rf.f(t + ".out.frintf_ig"), &hdr.frintf_ig, 1), 1);
    check(t + "[serial].frinth_ig",
          bitdiff(t + "[serial].frinth_ig", rf.f(t + ".out.frinth_ig"), &hdr.frinth_ig, 1), 1);
  }
  check(t + "[serial].spcsig_ig",
        bitdiff(t + "[serial].spcsig_ig", rf.f(t + ".out.spcsig_ig"), spcsig_ig.data(), spcsig_ig.size()),
        spcsig_ig.size());
  check(t + "[serial].sigpow_ig",
        bitdiff(t + "[serial].sigpow_ig", rf.f(t + ".out.sigpow_ig"), sigpow_ig.data(), sigpow_ig.size()),
        sigpow_ig.size());
  check(t + "[serial].ac2_ig",
        bitdiff(t + "[serial].ac2_ig", rf.f(t + ".out.ac2_ig"), ac2_ig.data(), ac2_ig.size()), ac2_ig.size());
  check(t + "[serial].ebig_ig",
        bitdiff(t + "[serial].ebig_ig", rf.f(t + ".out.ebig_ig"), ebig_ig.data(), ebig_ig.size()), ebig_ig.size());

  std::printf("  %-12s serial: nf=%d ntf=%d nif=%d msc_ig=%d ev_sb=0x%02x ev_ig=0x%02x\n", t.c_str(), nf, nr.ntf,
              nr.nif, hdr.msc_ig, ev_sb, ev_ig);

#ifdef __CUDACC__
  std::vector<real> ebig_g;
  sb::cuda::SrfbeatDeviceRun sb_g = sb::cuda::iem_srfbeat_device(c, nr.ntf, nr.nif, nr.nff, iwt, itt, iss, freq, e0, hs,
                                                                 ac2, dep2, spcdir, kgr, spcsig, ebig_g);
  check(t + "[cuda].ebig", bitdiff(t + "[cuda].ebig", rf.f(t + ".out.ebig"), ebig_g.data(), ebig_g.size()),
        ebig_g.size());
  check_i1(t + "[cuda].ev_sb", static_cast<int32_t>(ev_sb), static_cast<int32_t>(sb_g.ev));

  std::vector<real> spcsig_ig_g, sigpow_ig_g, ac2_ig_g, ebig_ig_g;
  sb::cuda::InitigDeviceRun ig_g = sb::cuda::iem_initig_device(c, nr.ntf, nf, sig1_old, kgr, freq, ebig_g, spcsig_ig_g,
                                                               sigpow_ig_g, ac2_ig_g, ebig_ig_g);
  check_i1(t + "[cuda].msc_ig", hdr.msc_ig, ig_g.hdr.msc_ig);
  check(t + "[cuda].spcsig_ig",
        bitdiff(t + "[cuda].spcsig_ig", rf.f(t + ".out.spcsig_ig"), spcsig_ig_g.data(), spcsig_ig_g.size()),
        spcsig_ig_g.size());
  check(t + "[cuda].sigpow_ig",
        bitdiff(t + "[cuda].sigpow_ig", rf.f(t + ".out.sigpow_ig"), sigpow_ig_g.data(), sigpow_ig_g.size()),
        sigpow_ig_g.size());
  check(t + "[cuda].ac2_ig",
        bitdiff(t + "[cuda].ac2_ig", rf.f(t + ".out.ac2_ig"), ac2_ig_g.data(), ac2_ig_g.size()), ac2_ig_g.size());
  check(t + "[cuda].ebig_ig",
        bitdiff(t + "[cuda].ebig_ig", rf.f(t + ".out.ebig_ig"), ebig_ig_g.data(), ebig_ig_g.size()), ebig_ig_g.size());
  std::printf("  %-12s cuda:   npairs=%d ev_sb=0x%02x ev_ig=0x%02x\n", t.c_str(), sb_g.npairs, sb_g.ev, ig_g.ev);
  if (sb_g.err != cudaSuccess || ig_g.err != cudaSuccess) {
    ++g_fail;
    std::printf("[FAIL] %s cuda srfbeat/initig err\n", t.c_str());
  }
#endif
}

// ----------------------------------------------------------------------------------------------- Obstacles (#44)
void load_obs3(const RecFile& rf, const std::string& t, std::vector<swg::phys::ObstacleDesc>& obs,
               std::vector<std::vector<real>>& ox, std::vector<std::vector<real>>& oy) {
  const std::vector<int32_t> nc = rf.i(t + ".obs_ncrpts");
  obs.resize(3);
  ox.resize(3);
  oy.resize(3);
  for (int i = 0; i < 3; ++i) {
    const std::string s = std::to_string(i + 1);
    ox[static_cast<size_t>(i)] = rf.f(t + ".obs_x" + s);
    oy[static_cast<size_t>(i)] = rf.f(t + ".obs_y" + s);
    obs[static_cast<size_t>(i)].ncrpts = nc[static_cast<size_t>(i)];
    obs[static_cast<size_t>(i)].xcrp = ox[static_cast<size_t>(i)].data();
    obs[static_cast<size_t>(i)].ycrp = oy[static_cast<size_t>(i)].data();
  }
}

void run_obst(const RecFile& rf, const std::string& t) {
  const std::vector<int32_t> ic = rf.i(t + ".iconst");
  std::vector<swg::phys::ObstacleDesc> obs;
  std::vector<std::vector<real>> ox, oy;
  load_obs3(rf, t, obs, ox, oy);

  if (t == "ob_swobst") {
    const int32_t mxc = ic[0], myc = ic[1], mcgrd = ic[2], numobs = ic[3];
    const std::vector<int32_t> kgr = rf.i(t + ".kgrpnt");
    const std::vector<real> xcg = rf.f(t + ".xcgrid");
    const std::vector<real> ycg = rf.f(t + ".ycgrid");
    std::vector<int32_t> cross(static_cast<size_t>(2 * mcgrd), 0);
    swg::phys::swobst_build_cross(mxc, myc, mcgrd, kgr.data(), xcg.data(), ycg.data(), numobs, obs.data(),
                                  cross.data());
    check_i(t + "[serial].cross", rf.i(t + ".out.cross"), cross.data(), cross.size());
    // Also verify disjoint per-point swobst_point_cross matches identically
    std::vector<int32_t> cross_pt(static_cast<size_t>(2 * mcgrd), 0);
    for (int32_t iy = 0; iy < myc; ++iy) {
      for (int32_t ix = 0; ix < mxc; ++ix) {
        su::swobst_point_cross(ix, iy, mxc, kgr.data(), xcg.data(), ycg.data(), numobs, obs.data(), cross_pt.data());
      }
    }
    check_i(t + "[pt].cross", rf.i(t + ".out.cross"), cross_pt.data(), cross_pt.size());
    std::printf("  %-12s serial: grid %dx%d mcgrd %d numobs %d\n", t.c_str(), mxc, myc, mcgrd, numobs);
#ifdef __CUDACC__
    std::vector<int32_t> cross_g;
    const cudaError_t e = su::cuda::swobst_device(mxc, myc, mcgrd, kgr, xcg, ycg, obs, ox, oy, cross_g);
    check_i(t + "[cuda].cross", rf.i(t + ".out.cross"), cross_g.data(), cross_g.size());
    if (e != cudaSuccess) {
      ++g_fail;
      std::printf("[FAIL] %s cuda err %d\n", t.c_str(), static_cast<int>(e));
    }
#endif
  } else {
    const int32_t nverts = ic[0], nfaces = ic[1], numobs = ic[2];
    const std::vector<real> vx = rf.f(t + ".vertx");
    const std::vector<real> vy = rf.f(t + ".verty");
    const std::vector<int32_t> fm = rf.i(t + ".fmarker");
    const std::vector<int32_t> fv1 = rf.i(t + ".face_v1");
    const std::vector<int32_t> fv2 = rf.i(t + ".face_v2");
    std::vector<int32_t> cross(static_cast<size_t>(nfaces), 0);
    su::swan_find_obstacles_serial(nfaces, fm.data(), fv1.data(), fv2.data(), vx.data(), vy.data(), numobs, obs.data(),
                                   cross.data());
    check_i(t + "[serial].cross", rf.i(t + ".out.cross"), cross.data(), cross.size());
    int32_t nhits = 0;
    for (int32_t v : cross)
      if (v > 0) ++nhits;
    std::printf("  %-12s serial: nverts %d nfaces %d numobs %d hits %d\n", t.c_str(), nverts, nfaces, numobs, nhits);
#ifdef __CUDACC__
    std::vector<int32_t> cross_g;
    const cudaError_t e = su::cuda::swan_find_obstacles_device(nfaces, fm, fv1, fv2, vx, vy, obs, ox, oy, cross_g);
    check_i(t + "[cuda].cross", rf.i(t + ".out.cross"), cross_g.data(), cross_g.size());
    if (e != cudaSuccess) {
      ++g_fail;
      std::printf("[FAIL] %s cuda err %d\n", t.c_str(), static_cast<int>(e));
    }
#endif
  }
}

// ----------------------------------------------------------------------------------------------- SPREDT
void run_spredt(const RecFile& rf, const std::string& t) {
  const std::vector<int32_t> ic = rf.i(t + ".iconst");
  const std::vector<real> cp = rf.f(t + ".cpar");
  su::SpredtConst c;
  c.mxc = ic[0];
  c.myc = ic[1];
  c.mcgrd = ic[2];
  c.mdc = ic[3];
  c.msc = ic[4];
  c.optg = ic[5];
  c.ccurv = ic[6];
  c.kspher = ic[7];
  c.numobs = ic[8];
  c.acupda = ic[9];
  const int32_t swpdir = ic[10];
  const int32_t isstop = ic[11];
  c.degrad = cp[0];
  c.yoffs = cp[1];
  c.lendeg = cp[2];
  const real rdx[2] = {cp[3], cp[4]};
  const real rdy[2] = {cp[5], cp[6]};

  const std::vector<int32_t> kc = rf.i(t + ".kcgrd");
  const std::vector<int32_t> ixc = rf.i(t + ".ixcgrd");
  const std::vector<int32_t> iyc = rf.i(t + ".iycgrd");
  const std::vector<real> xcg = rf.f(t + ".xcgrid");
  const std::vector<real> ycg = rf.f(t + ".ycgrid");
  const std::vector<real> cax = rf.f(t + ".cax");
  const std::vector<real> cay = rf.f(t + ".cay");
  const std::vector<int32_t> idcmin = rf.i(t + ".idcmin");
  const std::vector<int32_t> idcmax = rf.i(t + ".idcmax");
  const std::vector<int32_t> anybin_i = rf.i(t + ".anybin");
  std::vector<uint8_t> anybin(anybin_i.size());
  for (size_t i = 0; i < anybin_i.size(); ++i) anybin[i] = anybin_i[i] != 0 ? 1u : 0u;
  const std::vector<real> obredf = rf.f(t + ".obredf");
  std::vector<real> ac2 = rf.f(t + ".ac2_in");

  su::spredt_point(c, swpdir, isstop, kc.data(), ixc.data(), iyc.data(), rdx, rdy, xcg.data(), ycg.data(), cax.data(),
                   cay.data(), idcmin.data(), idcmax.data(), anybin.data(), obredf.data(), ac2.data());
  check(t + "[serial].ac2", bitdiff(t + "[serial].ac2", rf.f(t + ".out.ac2"), ac2.data(), ac2.size()), ac2.size());
  std::printf("  %-12s serial: optg=%d ccurv=%d sph=%d obs=%d up=%d swp=%d\n", t.c_str(), c.optg, c.ccurv, c.kspher,
              c.numobs, c.acupda, swpdir);
#ifdef __CUDACC__
  std::vector<real> ac2_g = rf.f(t + ".ac2_in");
  su::cuda::SpredtPointArgs a;
  a.swpdir = swpdir;
  a.isstop = isstop;
  for (int k = 0; k < 3; ++k) {
    a.kcgrd[k] = kc[static_cast<size_t>(k)];
    a.ixcgrd[k] = ixc[static_cast<size_t>(k)];
    a.iycgrd[k] = iyc[static_cast<size_t>(k)];
  }
  a.rdx[0] = rdx[0];
  a.rdx[1] = rdx[1];
  a.rdy[0] = rdy[0];
  a.rdy[1] = rdy[1];
  const cudaError_t e = su::cuda::spredt_device(c, a, xcg, ycg, cax, cay, idcmin, idcmax, anybin, obredf, ac2_g);
  check(t + "[cuda].ac2", bitdiff(t + "[cuda].ac2", rf.f(t + ".out.ac2"), ac2_g.data(), ac2_g.size()), ac2_g.size());
  if (e != cudaSuccess) {
    ++g_fail;
    std::printf("[FAIL] %s cuda err %d\n", t.c_str(), static_cast<int>(e));
  }
#endif
}

// ----------------------------------------------------------------------------------------------- SwanIntgratSpc
void run_intgrat(const RecFile& rf, const std::string& t) {
  const std::vector<int32_t> ic = rf.i(t + ".iconst");
  const std::vector<real> cp = rf.f(t + ".cpar");
  su::UnstructConst c;
  c.mdc = ic[0];
  c.msc = ic[1];
  const int32_t itype = ic[2];
  const real p_in = cp[0], fmin = cp[1], fmax = cp[2];
  c.pwtail1 = cp[3];
  const real uloc = cp[4], vloc = cp[5];
  c.alcq = cp[6];
  c.ddir = cp[7];
  c.grav = cp[8];

  const std::vector<real> spcsig = rf.f(t + ".spcsig");
  const std::vector<real> theta = rf.f(t + ".theta");
  const std::vector<real> wpar = rf.f(t + ".wpar");
  const std::vector<real> ecs = rf.f(t + ".ecs");
  const std::vector<real> acloc = rf.f(t + ".acloc");

  uint32_t ev = 0u;
  const real val = su::swan_intgrat_spc(c, p_in, fmin, fmax, spcsig.data(), theta.data(), wpar.data(), ecs.data(), uloc,
                                        vloc, acloc.data(), itype, &ev);
  check(t + "[serial].val", bitdiff(t + "[serial].val", rf.f(t + ".out.val"), &val, 1), 1);
  const int32_t leverr = rf.i1(t + ".out.leverr");
  check_i1(t + "[serial].tail_err", leverr > 0 ? 1 : 0, (ev & su::kUnstrEvTailPowerTooSmall) ? 1 : 0);
  std::printf("  %-12s serial: itype=%d msc=%d val=%.6e ev=0x%02x\n", t.c_str(), itype, c.msc,
              static_cast<double>(val), ev);
#ifdef __CUDACC__
  su::cuda::IntgratDeviceRun g =
      su::cuda::swan_intgrat_spc_device(c, p_in, fmin, fmax, spcsig, theta, wpar, ecs, uloc, vloc, acloc, itype);
  check(t + "[cuda].val", bitdiff(t + "[cuda].val", rf.f(t + ".out.val"), &g.val, 1), 1);
  check_i1(t + "[cuda].ev", static_cast<int32_t>(ev), static_cast<int32_t>(g.ev));
  if (g.err != cudaSuccess) {
    ++g_fail;
    std::printf("[FAIL] %s cuda err %d\n", t.c_str(), static_cast<int>(g.err));
  }
#endif
}

// ----------------------------------------------------------------------------------------------- SwanDiffPar + Force
void run_unstruct_diff_force(const RecFile& rf, const std::string& t) {
  const std::vector<int32_t> ic = rf.i(t + ".iconst");
  const std::vector<real> cp = rf.f(t + ".cpar");
  const int32_t nverts = ic[0], ncells = ic[1];
  su::UnstructConst c;
  c.mdc = ic[3];
  c.msc = ic[4];
  c.kspher = ic[5];
  c.depmin = cp[0];
  c.grav = cp[1];
  c.rho = cp[2];
  c.ddir = cp[3];
  c.frintf = cp[4];
  c.pwtail1 = cp[5];
  c.degrad = cp[6];
  c.yoffs = cp[7];
  c.lendeg = cp[8];

  const std::vector<real> xcu = rf.f(t + ".xcugrd");
  const std::vector<real> ycu = rf.f(t + ".ycugrd");
  const std::vector<real> vy = rf.f(t + ".verty");
  const std::vector<int32_t> vm = rf.i(t + ".vmarker");
  const std::vector<int32_t> voff = rf.i(t + ".voff");
  const std::vector<int32_t> vcid = rf.i(t + ".vcid");
  const std::vector<int32_t> vnxt = rf.i(t + ".vnxt");
  const std::vector<int32_t> cv1 = rf.i(t + ".cv1");
  const std::vector<int32_t> cv2 = rf.i(t + ".cv2");
  const std::vector<int32_t> cv3 = rf.i(t + ".cv3");
  const std::vector<real> ccx = rf.f(t + ".ccx");
  const std::vector<real> ccy = rf.f(t + ".ccy");
  const std::vector<real> carea = rf.f(t + ".carea");
  const std::vector<real> spcsig = rf.f(t + ".spcsig");
  const std::vector<real> spcdir = rf.f(t + ".spcdir");
  const std::vector<real> ac2 = rf.f(t + ".ac2");
  const std::vector<real> dep2 = rf.f(t + ".dep2");
  const std::vector<real> hs = rf.f(t + ".hs");

  su::UnstructMeshView mv{nverts,     ncells,     xcu.data(),  ycu.data(),  vy.data(),   vm.data(),
                          voff.data(), vcid.data(), vnxt.data(), cv1.data(), cv2.data(), cv3.data(),
                          ccx.data(),  ccy.data(), carea.data()};

  // SwanDiffPar
  std::vector<real> hs_t(static_cast<size_t>(nverts)), k_t(static_cast<size_t>(nverts)),
      cg_t(static_cast<size_t>(nverts));
  std::vector<real> kl_t(static_cast<size_t>(c.msc)), cgl_t(static_cast<size_t>(c.msc)),
      ones(static_cast<size_t>(c.mdc));
  std::vector<real> difp(static_cast<size_t>(nverts)), difdx(static_cast<size_t>(nverts)),
      difdy(static_cast<size_t>(nverts));
  const uint32_t ev_dp =
      su::swan_diffpar_serial(c, mv, ac2.data(), dep2.data(), spcsig.data(), hs_t.data(), k_t.data(), cg_t.data(),
                              kl_t.data(), cgl_t.data(), ones.data(), difp.data(), difdx.data(), difdy.data());
  check(t + "[serial].difparam",
        bitdiff(t + "[serial].difparam", rf.f(t + ".out.difparam"), difp.data(), difp.size()), difp.size());
  check(t + "[serial].difpardx",
        bitdiff(t + "[serial].difpardx", rf.f(t + ".out.difpardx"), difdx.data(), difdx.size()), difdx.size());
  check(t + "[serial].difpardy",
        bitdiff(t + "[serial].difpardy", rf.f(t + ".out.difpardy"), difdy.data(), difdy.size()), difdy.size());

  // SwanComputeForce
  std::vector<real> sxx(static_cast<size_t>(nverts)), sxy(static_cast<size_t>(nverts)),
      syy(static_cast<size_t>(nverts));
  std::vector<real> fx(static_cast<size_t>(nverts)), fy(static_cast<size_t>(nverts));
  const uint32_t ev_fc = su::swan_compute_force_serial(c, mv, ac2.data(), dep2.data(), hs.data(), spcsig.data(),
                                                       spcdir.data(), sxx.data(), sxy.data(), syy.data(), fx.data(),
                                                       fy.data());
  check(t + "[serial].fx", bitdiff(t + "[serial].fx", rf.f(t + ".out.fx"), fx.data(), fx.size()), fx.size());
  check(t + "[serial].fy", bitdiff(t + "[serial].fy", rf.f(t + ".out.fy"), fy.data(), fy.size()), fy.size());
  const int32_t f_err = rf.i1(t + ".out.force_err");
  check_i1(t + "[serial].force_area_ev", f_err > 0 ? 1 : 0, (ev_fc & su::kUnstrEvNonPosDualArea) ? 1 : 0);
  std::printf("  %-12s serial: nv=%d nc=%d sph=%d ev_dp=0x%02x ev_fc=0x%02x\n", t.c_str(), nverts, ncells, c.kspher,
              ev_dp, ev_fc);

#ifdef __CUDACC__
  std::vector<real> difp_g, difdx_g, difdy_g;
  su::cuda::UnstructDeviceRun dp_g = su::cuda::swan_diffpar_device(
      c, nverts, ncells, xcu, ycu, vy, vm, voff, vcid, vnxt, cv1, cv2, cv3, ccx, ccy, carea, ac2, dep2, spcsig, difp_g,
      difdx_g, difdy_g);
  check(t + "[cuda].difparam",
        bitdiff(t + "[cuda].difparam", rf.f(t + ".out.difparam"), difp_g.data(), difp_g.size()), difp_g.size());
  check(t + "[cuda].difpardx",
        bitdiff(t + "[cuda].difpardx", rf.f(t + ".out.difpardx"), difdx_g.data(), difdx_g.size()), difdx_g.size());
  check(t + "[cuda].difpardy",
        bitdiff(t + "[cuda].difpardy", rf.f(t + ".out.difpardy"), difdy_g.data(), difdy_g.size()), difdy_g.size());
  check_i1(t + "[cuda].ev_dp", static_cast<int32_t>(ev_dp), static_cast<int32_t>(dp_g.ev));

  std::vector<real> fx_g, fy_g;
  su::cuda::UnstructDeviceRun fc_g = su::cuda::swan_compute_force_device(
      c, nverts, ncells, xcu, ycu, vy, vm, voff, vcid, vnxt, cv1, cv2, cv3, ccx, ccy, ac2, dep2, hs, spcsig, spcdir,
      fx_g, fy_g);
  check(t + "[cuda].fx", bitdiff(t + "[cuda].fx", rf.f(t + ".out.fx"), fx_g.data(), fx_g.size()), fx_g.size());
  check(t + "[cuda].fy", bitdiff(t + "[cuda].fy", rf.f(t + ".out.fy"), fy_g.data(), fy_g.size()), fy_g.size());
  check_i1(t + "[cuda].ev_fc", static_cast<int32_t>(ev_fc), static_cast<int32_t>(fc_g.ev));
  if (dp_g.err != cudaSuccess || fc_g.err != cudaSuccess) {
    ++g_fail;
    std::printf("[FAIL] %s cuda diff/force err\n", t.c_str());
  }
#endif
}

// ----------------------------------------------------------------------------------------------- SWOMPU BSBT fallback
// Exhaustive check of all 4 sweep directions x PROPSL={1,2,3} x every stencil link slot (swancom1.ftn:3157-3235),
// CPU and CUDA parity.
void run_swompu_bsbt_table() {
  // Exact (dir1b, kc_slot1b) link tables from SWAN 41.51 swancom1.ftn:3160-3228
  static const int32_t kTab3[4][10][2] = {
      {{1, 1}, {2, 1}, {1, 2}, {2, 2}, {1, 3}, {2, 3}, {2, 4}, {1, 5}, {1, 6}, {2, 7}},
      {{1, 2}, {2, 1}, {1, 6}, {2, 2}, {1, 10}, {2, 3}, {2, 4}, {1, 1}, {1, 8}, {2, 7}},
      {{1, 2}, {2, 3}, {1, 6}, {2, 10}, {1, 10}, {2, 7}, {2, 1}, {1, 1}, {1, 8}, {2, 9}},
      {{1, 1}, {2, 3}, {1, 2}, {2, 10}, {1, 3}, {2, 7}, {2, 1}, {1, 5}, {1, 6}, {2, 9}},
  };
  static const int32_t kTab2[4][4][2] = {
      {{1, 1}, {2, 1}, {1, 2}, {2, 3}},
      {{1, 2}, {2, 1}, {1, 6}, {2, 3}},
      {{1, 2}, {2, 3}, {1, 6}, {2, 7}},
      {{1, 1}, {2, 3}, {1, 2}, {2, 7}},
  };
  // Assign distinct 1-based grid point IDs 2..11 to KCGRD(1..10) so every (dir, slot) is unique in CROSS(1:2, 1:11)
  const int32_t kc[10] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  std::vector<int32_t> q_propsl, q_swp, q_kc, q_expect;
  // Build one cross table per unique test? Better: pack all 11 points, test zero-cross + each single (dir,slot) bit.
  std::vector<int32_t> cross_zero(22, 0);
  for (int32_t swp = 1; swp <= 4; ++swp) {
    check_i1("swompu_p3_clean_s" + std::to_string(swp), 3,
             su::swompu_obstacle_bsbt_fallback(1, 3, swp, kc, cross_zero.data()));
    check_i1("swompu_p2_clean_s" + std::to_string(swp), 2,
             su::swompu_obstacle_bsbt_fallback(1, 2, swp, kc, cross_zero.data()));
    check_i1("swompu_noobs_s" + std::to_string(swp), 3,
             su::swompu_obstacle_bsbt_fallback(0, 3, swp, kc, cross_zero.data()));
    for (int32_t dir = 1; dir <= 2; ++dir) {
      for (int32_t slot = 1; slot <= 10; ++slot) {
        std::vector<int32_t> cr(22, 0);
        cr[static_cast<size_t>((kc[slot - 1] - 1) * 2 + (dir - 1))] = 1;
        bool hit3 = false, hit2 = false;
        for (int i = 0; i < 10; ++i)
          if (kTab3[swp - 1][i][0] == dir && kTab3[swp - 1][i][1] == slot) hit3 = true;
        for (int i = 0; i < 4; ++i)
          if (kTab2[swp - 1][i][0] == dir && kTab2[swp - 1][i][1] == slot) hit2 = true;
        const int32_t got3 = su::swompu_obstacle_bsbt_fallback(1, 3, swp, kc, cr.data());
        const int32_t got2 = su::swompu_obstacle_bsbt_fallback(1, 2, swp, kc, cr.data());
        check_i1("swompu_p3", hit3 ? 1 : 3, got3);
        check_i1("swompu_p2", hit2 ? 1 : 2, got2);
      }
    }
  }
#ifdef __CUDACC__
  // Also run a batched CUDA query covering PROPSL=2/3 x SWPDIR=1..4 with both clean and obstacle-crossed stencils
  std::vector<int32_t> cross_mix(22, 0);
  cross_mix[static_cast<size_t>((kc[9] - 1) * 2 + 0)] = 2;  // CROSS(1, KCGRD(10)): hits PROPSL=3 swp=2,3 only (not swp=1,4, not PROPSL=2)
  cross_mix[static_cast<size_t>((kc[5] - 1) * 2 + 0)] = 1;  // CROSS(1, KCGRD(6)):  hits PROPSL=3 all swp & PROPSL=2 swp=2,3
  for (int32_t pr = 2; pr <= 3; ++pr) {
    for (int32_t swp = 1; swp <= 4; ++swp) {
      q_propsl.push_back(pr);
      q_swp.push_back(swp);
      q_kc.insert(q_kc.end(), kc, kc + 10);
      q_expect.push_back(su::swompu_obstacle_bsbt_fallback(1, pr, swp, kc, cross_mix.data()));
    }
  }
  std::vector<int32_t> q_got;
  const cudaError_t e = su::cuda::swompu_bsbt_device(1, q_propsl, q_swp, q_kc, cross_mix, q_got);
  check_i("swompu_bsbt[cuda]", q_expect, q_got.data(), q_got.size());
  if (e != cudaSuccess) {
    ++g_fail;
    std::printf("[FAIL] swompu_bsbt cuda err %d\n", static_cast<int>(e));
  }
#endif
  std::printf("  %-12s serial: 4 sweeps x PROPSL={2,3} x 20 links verified\n", "swompu_bsbt");
}

// ----------------------------------------------------------------------------------------------- Strict Schema Audit
// Validates exact record set, record kinds (1=real32, 2=int32), exact lengths, AND branch-defining input selectors
// for ALL 52 verbatim reference cases before any comparison runs. Rejects any omission, truncation, extra record,
// or case relabeling (e.g. substituting su_small.* for su_lsetup2.*, or shortening *.iconst from 8 to 7 words).

struct FieldSpec {
  std::string field;
  int32_t kind;
  size_t len;
};

bool check_exact_fields(const RecFile& rf, const std::string& tag, const std::set<std::string>& actual_fields,
                        const std::vector<FieldSpec>& specs) {
  bool ok = true;
  std::set<std::string> exp_names;
  for (const FieldSpec& fs : specs) {
    exp_names.insert(fs.field);
    const std::string full = tag + "." + fs.field;
    const swg_test::Rec* r = rf.find(full);
    if (!r) {
      ++g_fail;
      std::printf("[FAIL] schema %s: missing required record '%s'\n", tag.c_str(), full.c_str());
      ok = false;
      continue;
    }
    if (r->kind != fs.kind) {
      ++g_fail;
      std::printf("[FAIL] schema %s: record '%s' kind=%d expected=%d\n", tag.c_str(), full.c_str(), r->kind, fs.kind);
      ok = false;
    }
    if (r->w.size() != fs.len) {
      ++g_fail;
      std::printf("[FAIL] schema %s: record '%s' len=%zu expected=%zu\n", tag.c_str(), full.c_str(), r->w.size(),
                  fs.len);
      ok = false;
    }
  }
  for (const std::string& f : actual_fields) {
    if (!exp_names.count(f)) {
      ++g_fail;
      std::printf("[FAIL] schema %s: unexpected extra record '%s.%s'\n", tag.c_str(), tag.c_str(), f.c_str());
      ok = false;
    }
  }
  return ok;
}

bool req_cond(const std::string& tag, bool cond, const char* msg) {
  if (!cond) {
    ++g_fail;
    std::printf("[FAIL] schema %s: %s\n", tag.c_str(), msg);
    return false;
  }
  return true;
}

bool validate_setup_schema(const RecFile& rf, const std::string& tag, const std::set<std::string>& fields) {
  struct SuSpec {
    const char* tag;
    int32_t mxc, myc, mcgrd, oned, lsetup, has_land, dep1_wet, s1_nz, psu2_nz, maxit, iamout, ac_huge, ties, isol, s0_nz;
  };
  static const SuSpec kSpecs[] = {
      {"su_small",    9,  8,   69, 0, 1, 1, 0, 0, 0, 1000, 2, 0, 0, 0, 0},
      {"su_mid",     31, 23,  683, 0, 1, 1, 0, 0, 1, 1000, 3, 0, 0, 0, 0},
      {"su_big",     45, 25, 1084, 0, 1, 1, 0, 0, 0, 1000, 0, 0, 0, 0, 0},
      {"su_dep1wet", 13, 11,  140, 0, 1, 1, 1, 0, 0, 1000, 0, 0, 0, 0, 0},
      {"su_noland",  12,  9,  109, 0, 1, 0, 0, 0, 0, 1000, 0, 0, 0, 0, 0},
      {"su_lsetup2", 14, 10,  137, 0, 2, 1, 0, 0, 0, 1000, 0, 0, 0, 0, 1},
      {"su_my2",      7,  2,   15, 0, 1, 0, 0, 0, 0, 1000, 0, 0, 0, 0, 0},
      {"su_mx2",      2,  6,   13, 0, 1, 0, 0, 0, 0, 1000, 0, 0, 0, 0, 0},
      {"su_2x2",      2,  2,    5, 0, 1, 0, 0, 0, 0, 1000, 0, 0, 0, 0, 0},
      {"su_noconv",  17, 13,  218, 0, 1, 1, 0, 0, 0,    4, 1, 0, 0, 0, 0},
      {"su_diverge", 11,  9,   96, 0, 1, 1, 0, 0, 0, 1000, 0, 1, 0, 0, 0},
      {"su_ties",    10,  8,   77, 0, 1, 1, 0, 0, 0, 1000, 0, 0, 1, 0, 0},
      {"su_isol",    12, 10,  121, 0, 1, 0, 0, 0, 0, 1000, 0, 0, 0, 1, 0},
      {"su_s1nz",    11,  9,   96, 0, 1, 1, 0, 1, 0, 1000, 0, 0, 0, 0, 0},
      {"su_1d",      60,  1,   61, 1, 1, 0, 0, 0, 1, 1000, 0, 0, 0, 0, 0},
      {"su_1d_land", 40,  1,   40, 1, 1, 1, 0, 0, 0, 1000, 0, 0, 0, 0, 0},
  };
  const SuSpec* sp = nullptr;
  for (const SuSpec& s : kSpecs)
    if (tag == s.tag) sp = &s;
  if (!req_cond(tag, sp != nullptr, "unknown su_* spec")) return false;
  const size_t nxy = static_cast<size_t>(sp->mxc) * static_cast<size_t>(sp->myc);
  const size_t mcg = static_cast<size_t>(sp->mcgrd);
  const std::vector<FieldSpec> fspecs = {
      {"iconst", 2, 8},       {"cpar", 1, 16},        {"kgrpnt", 2, nxy},
      {"xcgrid", 1, nxy},     {"ycgrid", 1, nxy},     {"spcsig", 1, 12},
      {"spcdir", 1, 96},      {"ac2", 1, 16u * 12u * mcg},
      {"depsav", 1, mcg},     {"dep2_in", 1, mcg},    {"setup2_in", 1, mcg},
      {"out.setpda", 1, 23u * mcg}, {"out.setup2", 1, mcg}, {"out.dep2", 1, mcg},
      {"out.csetup", 2, 1},   {"nwet", 2, 1},
  };
  if (!check_exact_fields(rf, tag, fields, fspecs)) return false;

  const std::vector<int32_t> ic = rf.i(tag + ".iconst");
  const std::vector<real> cp = rf.f(tag + ".cpar");
  const std::vector<int32_t> kgr = rf.i(tag + ".kgrpnt");
  const std::vector<real> depsav = rf.f(tag + ".depsav");
  const std::vector<real> dep2 = rf.f(tag + ".dep2_in");
  const std::vector<real> setup2 = rf.f(tag + ".setup2_in");
  const std::vector<real> ac2 = rf.f(tag + ".ac2");

  bool ok = true;
  ok &= req_cond(tag, ic[0] == sp->mxc && ic[1] == sp->myc && ic[2] == sp->mcgrd, "iconst grid dims mismatch");
  ok &= req_cond(tag, ic[3] == 16 && ic[4] == 12 && ic[7] == 0, "iconst mdc/msc/pad mismatch");
  ok &= req_cond(tag, ic[5] == sp->oned && ic[6] == sp->lsetup, "iconst oned/lsetup selector mismatch");
  ok &= req_cond(tag, (cp[6] != real(0.0f)) == (sp->psu2_nz != 0), "cpar psetup2 selector mismatch");
  ok &= req_cond(tag, static_cast<int32_t>(cp[8]) == sp->iamout && static_cast<int32_t>(cp[9]) == sp->maxit,
                 "cpar iamout/maxit selector mismatch");
  bool has_land = false;
  for (int32_t v : kgr)
    if (v == 1) has_land = true;
  ok &= req_cond(tag, has_land == (sp->has_land != 0), "land presence selector mismatch");
  ok &= req_cond(tag, (dep2[0] > cp[0] && depsav[0] > cp[0]) == (sp->dep1_wet != 0), "dep1 wet selector mismatch");
  ok &= req_cond(tag, (setup2[0] != real(0.0f)) == (sp->s1_nz != 0), "setup2(1) nonzero selector mismatch");
  bool s0_bdy_nz = false;
  for (size_t i = 1; i < setup2.size(); ++i)
    if (setup2[i] != real(0.0f)) s0_bdy_nz = true;
  ok &= req_cond(tag, s0_bdy_nz == (sp->s0_nz != 0), "initial setup2 nonzero selector mismatch");
  real ac_max = real(0.0f);
  for (real v : ac2)
    if (v > ac_max) ac_max = v;
  ok &= req_cond(tag, (ac_max > real(1.0e8f)) == (sp->ac_huge != 0), "ac2 divergence-scale selector mismatch");
  if (sp->ties != 0) {
    real dmax = real(-1.0e30f);
    for (size_t i = 1; i < depsav.size(); ++i)
      if (dep2[i] > cp[0] && depsav[i] > dmax) dmax = depsav[i];
    int nmax = 0;
    for (size_t i = 1; i < depsav.size(); ++i)
      if (dep2[i] > cp[0] && depsav[i] == dmax) ++nmax;
    ok &= req_cond(tag, nmax >= 2, "su_ties requires >= 2 wet points tied at max(depsav)");
  }
  if (sp->isol != 0) {
    const int32_t i11 = kgr[0], i21 = kgr[1], i12 = kgr[static_cast<size_t>(sp->mxc)];
    ok &= req_cond(tag, i11 > 1 && dep2[static_cast<size_t>(i11 - 1)] > cp[0] &&
                            dep2[static_cast<size_t>(i21 - 1)] <= cp[0] &&
                            dep2[static_cast<size_t>(i12 - 1)] <= cp[0],
                   "su_isol requires wet (1,1) isolated by dry (2,1) and (1,2)");
  }
  if (tag == "su_big") ok &= req_cond(tag, cp[5] < real(0.0f), "su_big requires negative sinpc (-20 deg)");
  return ok;
}

bool validate_chgbas_schema(const RecFile& rf, const std::string& tag, const std::set<std::string>& fields) {
  struct CbSpec {
    const char* tag;
    int32_t n1, n2, periodic, decreasing, endless, noninc;
  };
  static const CbSpec kSpecs[] = {
      {"cb_nonper", 10, 12, 0, 0, 0, 0},
      {"cb_rev",     8,  7, 0, 1, 0, 0},
      {"cb_per",     9,  8, 1, 0, 0, 0},
      {"cb_err",     4,  4, 1, 0, 1, 0},
      {"cb_noninc",  4,  4, 0, 0, 0, 1},
  };
  const CbSpec* sp = nullptr;
  for (const CbSpec& s : kSpecs)
    if (tag == s.tag) sp = &s;
  if (!req_cond(tag, sp != nullptr, "unknown cb_* spec")) return false;
  const size_t n1 = static_cast<size_t>(sp->n1), n2 = static_cast<size_t>(sp->n2);
  const std::vector<FieldSpec> fspecs = {
      {"iconst", 2, 4}, {"period", 1, 1}, {"x1", 1, n1}, {"x2", 1, n2},
      {"y1", 1, n1},    {"out.y2", 1, n2}, {"out.leverr", 2, 1},
  };
  if (!check_exact_fields(rf, tag, fields, fspecs)) return false;

  const std::vector<int32_t> ic = rf.i(tag + ".iconst");
  const real per = rf.f1(tag + ".period");
  const std::vector<real> x1 = rf.f(tag + ".x1");
  const std::vector<real> x2 = rf.f(tag + ".x2");
  bool ok = true;
  ok &= req_cond(tag, ic[0] == sp->n1 && ic[1] == sp->n2 && ic[2] == 0 && ic[3] == 0, "iconst mismatch");
  ok &= req_cond(tag, (per > real(0.0f)) == (sp->periodic != 0), "period selector mismatch");
  ok &= req_cond(tag, (x1.front() > x1.back()) == (sp->decreasing != 0), "x1 direction selector mismatch");
  bool has_noninc = false;
  for (size_t i = 1; i < x2.size(); ++i)
    if (x2[i] <= x2[i - 1]) has_noninc = true;
  ok &= req_cond(tag, has_noninc == (sp->noninc != 0), "x2 non-increasing selector mismatch");
  if (sp->periodic != 0) {
    const bool triggers_endless = ((x1.back() - x2.back()) / per > real(99.0f));
    ok &= req_cond(tag, triggers_endless == (sp->endless != 0), "periodic IADD>99 selector mismatch");
  }
  return ok;
}

bool validate_surfbeat_schema(const RecFile& rf, const std::string& tag, const std::set<std::string>& fields) {
  // Exact fixed expected lengths & branch selectors per tag (never trust incoming stream scalars for sizing).
  struct SbSpec {
    const char* tag;
    int32_t nmax, sflog, only_ncalc;
    int32_t nf, ntf, nif, nff, msc_ig;
    real dfiem, e_trsh;
  };
  static const SbSpec kSpecs[] = {
      {"sb_unif",    3000, 0, 0, 19, 4, 30, 8,  4, real(0.015f), real(0.05f)},
      {"sb_log",     3000, 1, 0, 19, 4, 30, 8, 12, real(0.015f), real(0.05f)},
      {"sb_missing",    2, 0, 1, 19, 4,  2, 2,  0, real(0.015f), real(0.05f)},
  };
  const SbSpec* sp = nullptr;
  for (const SbSpec& s : kSpecs)
    if (tag == s.tag) sp = &s;
  if (!req_cond(tag, sp != nullptr, "unknown sb_* spec")) return false;

  std::vector<FieldSpec> fspecs = {
      {"iconst", 2, 12},        {"cpar", 1, 16},
      {"kgrpnt", 2, 72},        {"ac2", 1, 16u * 14u * 72u},
      {"dep2", 1, 72},          {"hsibc", 1, 72},
      {"spcsig", 1, 14},        {"spcdir", 1, 96},
      {"out.hs", 1, 72},        {"out.nf", 2, 1},
      {"out.freq", 1, static_cast<size_t>(sp->nf)},
      {"out.e0", 1, 16u * static_cast<size_t>(sp->nf)},
      {"out.ntf", 2, 1},        {"out.nif", 2, 1},
      {"out.nff", 2, 1},        {"out.ncalc_err", 2, 1},
      {"out.iwt", 2, static_cast<size_t>(sp->nif)},
      {"out.itt", 2, static_cast<size_t>(sp->nif)},
      {"out.iss", 2, static_cast<size_t>(sp->nff)},
  };
  if (sp->only_ncalc == 0) {
    fspecs.push_back({"out.ebig", 1, 16u * static_cast<size_t>(sp->ntf) * 72u});
    fspecs.push_back({"out.msc_ig", 2, 1});
    fspecs.push_back({"out.frintf_ig", 1, 1});
    fspecs.push_back({"out.frinth_ig", 1, 1});
    fspecs.push_back({"out.spcsig_ig", 1, static_cast<size_t>(sp->msc_ig)});
    fspecs.push_back({"out.sigpow_ig", 1, 6u * static_cast<size_t>(sp->msc_ig)});
    fspecs.push_back({"out.ac2_ig", 1, 16u * static_cast<size_t>(sp->msc_ig) * 72u});
    fspecs.push_back({"out.ebig_ig", 1, 16u * static_cast<size_t>(sp->msc_ig) * 72u});
  }
  if (!check_exact_fields(rf, tag, fields, fspecs)) return false;

  const std::vector<int32_t> ic = rf.i(tag + ".iconst");
  const std::vector<real> cp = rf.f(tag + ".cpar");
  bool ok = true;
  ok &= req_cond(tag, ic[0] == 12 && ic[1] == 6 && ic[2] == 72 && ic[3] == 16 && ic[4] == 14 &&
                          ic[5] == sp->nmax && ic[6] == sp->sflog && ic[7] == sp->only_ncalc &&
                          ic[8] == 0 && ic[9] == 0 && ic[10] == 0 && ic[11] == 0,
                 "iconst surfbeat dims/nmax/sflog/only_ncalc selector mismatch");
  ok &= req_cond(tag, cp[9] == sp->dfiem && cp[10] == sp->e_trsh, "cpar dfiem/e_trsh selector mismatch");
  ok &= req_cond(tag, rf.i1(tag + ".out.nf") == sp->nf && rf.i1(tag + ".out.ntf") == sp->ntf &&
                          rf.i1(tag + ".out.nif") == sp->nif && rf.i1(tag + ".out.nff") == sp->nff,
                 "surfbeat output dim scalars mismatch fixed spec");
  if (sp->only_ncalc == 0) {
    ok &= req_cond(tag, rf.i1(tag + ".out.msc_ig") == sp->msc_ig, "out.msc_ig mismatch fixed spec");
  }
  return ok;
}

bool validate_obst_schema(const RecFile& rf, const std::string& tag, const std::set<std::string>& fields) {
  if (tag == "ob_swobst") {
    const std::vector<FieldSpec> fspecs = {
        {"iconst", 2, 4},     {"obs_ncrpts", 2, 3}, {"obs_x1", 1, 3}, {"obs_y1", 1, 3},
        {"obs_x2", 1, 2},     {"obs_y2", 1, 2},     {"obs_x3", 1, 3}, {"obs_y3", 1, 3},
        {"kgrpnt", 2, 120},   {"xcgrid", 1, 120},   {"ycgrid", 1, 120}, {"out.cross", 2, 238},
    };
    if (!check_exact_fields(rf, tag, fields, fspecs)) return false;
    const std::vector<int32_t> ic = rf.i(tag + ".iconst");
    const std::vector<int32_t> nc = rf.i(tag + ".obs_ncrpts");
    bool ok = req_cond(tag, ic[0] == 12 && ic[1] == 10 && ic[2] == 119 && ic[3] == 3, "iconst mismatch");
    ok &= req_cond(tag, nc[0] == 3 && nc[1] == 2 && nc[2] == 3, "obs_ncrpts mismatch");
    return ok;
  }
  if (tag == "ob_unstr") {
    const std::vector<FieldSpec> fspecs = {
        {"iconst", 2, 4},   {"obs_ncrpts", 2, 3}, {"obs_x1", 1, 3}, {"obs_y1", 1, 3},
        {"obs_x2", 1, 2},   {"obs_y2", 1, 2},     {"obs_x3", 1, 2}, {"obs_y3", 1, 2},
        {"vertx", 1, 63},   {"verty", 1, 63},     {"fmarker", 2, 158},
        {"face_v1", 2, 158}, {"face_v2", 2, 158}, {"out.cross", 2, 158},
    };
    if (!check_exact_fields(rf, tag, fields, fspecs)) return false;
    const std::vector<int32_t> ic = rf.i(tag + ".iconst");
    const std::vector<int32_t> nc = rf.i(tag + ".obs_ncrpts");
    const std::vector<real> ox2 = rf.f(tag + ".obs_x2");
    const std::vector<real> oy2 = rf.f(tag + ".obs_y2");
    const std::vector<real> vx = rf.f(tag + ".vertx");
    const std::vector<real> vy = rf.f(tag + ".verty");
    const std::vector<int32_t> fm = rf.i(tag + ".fmarker");
    const std::vector<int32_t> fv1 = rf.i(tag + ".face_v1");
    const std::vector<int32_t> fv2 = rf.i(tag + ".face_v2");
    bool ok = req_cond(tag, ic[0] == 63 && ic[1] == 158 && ic[2] == 3 && ic[3] == 0, "iconst mismatch");
    ok &= req_cond(tag, nc[0] == 3 && nc[1] == 2 && nc[2] == 2, "obs_ncrpts mismatch");
    ok &= req_cond(tag, ox2[0] < real(0.0f) && ox2[1] > real(0.0f), "obs_x2 must cross west boundary (FMARKER==1)");
    int32_t nbdy = 0, nint = 0, nbdy_cross = 0;
    for (size_t i = 0; i < fm.size(); ++i) {
      if (fm[i] == 1) {
        ++nbdy;
        const int32_t a = fv1[i] - 1, b = fv2[i] - 1;
        if (a >= 0 && a < 63 && b >= 0 && b < 63 &&
            swg::phys::swan_cross_obstacle(vx[static_cast<size_t>(a)], vx[static_cast<size_t>(b)],
                                           vy[static_cast<size_t>(a)], vy[static_cast<size_t>(b)], ox2[0], ox2[1],
                                           oy2[0], oy2[1])) {
          ++nbdy_cross;
        }
      } else if (fm[i] == 0) {
        ++nint;
      }
    }
    ok &= req_cond(tag, nbdy == 28 && nint == 130, "ob_unstr.fmarker must have exact 28 boundary (1) and 130 interior (0) faces");
    ok &= req_cond(tag, nbdy_cross >= 1, "ob_unstr must have >= 1 boundary face crossed by obstacle 2");
    return ok;
  }
  return req_cond(tag, false, "unknown ob_* spec");
}

bool validate_spredt_schema(const RecFile& rf, const std::string& tag, const std::set<std::string>& fields) {
  struct SpSpec {
    const char* tag;
    int32_t mdc, msc, optg, ccurv, kspher, numobs, acupda, swpdir, isstop;
  };
  static const SpSpec kSpecs[] = {
      {"sp_curv_s1",  15, 6, 3, 1, 0, 1, 1, 1, 6},
      {"sp_curv_s2",  15, 6, 3, 1, 0, 1, 1, 2, 6},
      {"sp_curv_s3",  15, 6, 3, 1, 0, 1, 1, 3, 6},
      {"sp_curv_s4",  15, 6, 3, 1, 0, 1, 1, 4, 6},
      {"sp_curv_sph", 16, 6, 3, 1, 1, 0, 1, 2, 6},
      {"sp_curv_no",  16, 6, 3, 1, 0, 0, 0, 1, 6},
      {"sp_reg_obs",  16, 6, 1, 0, 0, 1, 1, 1, 5},
      {"sp_reg_no",   16, 6, 1, 0, 0, 0, 1, 1, 5},
      {"sp_reg_noup", 16, 6, 1, 0, 0, 1, 0, 1, 5},
  };
  const SpSpec* sp = nullptr;
  for (const SpSpec& s : kSpecs)
    if (tag == s.tag) sp = &s;
  if (!req_cond(tag, sp != nullptr, "unknown sp_* spec")) return false;
  const size_t mdc = static_cast<size_t>(sp->mdc), msc = static_cast<size_t>(sp->msc);
  const std::vector<FieldSpec> fspecs = {
      {"iconst", 2, 12}, {"cpar", 1, 8},       {"kcgrd", 2, 3},   {"ixcgrd", 2, 3}, {"iycgrd", 2, 3},
      {"xcgrid", 1, 25}, {"ycgrid", 1, 25},    {"cax", 1, mdc * msc * 3u},
      {"cay", 1, mdc * msc * 3u},              {"idcmin", 2, msc}, {"idcmax", 2, msc},
      {"anybin", 2, mdc * msc},                {"obredf", 1, mdc * msc * 2u},
      {"ac2_in", 1, mdc * msc * 6u},           {"out.ac2", 1, mdc * msc * 6u},
  };
  if (!check_exact_fields(rf, tag, fields, fspecs)) return false;
  const std::vector<int32_t> ic = rf.i(tag + ".iconst");
  return req_cond(tag,
                  ic[0] == 5 && ic[1] == 5 && ic[2] == 6 && ic[3] == sp->mdc && ic[4] == sp->msc &&
                      ic[5] == sp->optg && ic[6] == sp->ccurv && ic[7] == sp->kspher && ic[8] == sp->numobs &&
                      ic[9] == sp->acupda && ic[10] == sp->swpdir && ic[11] == sp->isstop,
                  "iconst SPREDT mode/sweep/obs/update selector mismatch");
}

bool validate_intgrat_schema(const RecFile& rf, const std::string& tag, const std::set<std::string>& fields) {
  // fmax_mode: 0 = inf (>100), 1 = finite tail (spcsig[msc-1] < fmax <= 100), 2 = interior clip (fmax < spcsig[msc-1])
  struct IgSpec {
    const char* tag;
    int32_t msc, itype, fmax_mode, tail_err, has_cur;
    real p_exp;
  };
  static const IgSpec kSpecs[] = {
      {"ig_t1_inf",  10, 1, 0, 0, 0, real(0.0f)},
      {"ig_t1_fin",  10, 1, 1, 0, 0, real(1.5f)},
      {"ig_t1_clip", 10, 1, 2, 0, 0, real(1.0f)},
      {"ig_t1_err",  10, 1, 0, 1, 0, real(3.5f)},
      {"ig_t1_msc3",  3, 1, 0, 0, 0, real(0.0f)},
      {"ig_t2_inf",  10, 2, 0, 0, 1, real(1.0f)},
      {"ig_t2_fin",  10, 2, 1, 0, 1, real(1.0f)},
      {"ig_t2_clip", 10, 2, 2, 0, 1, real(1.0f)},
      {"ig_t3_inf",  10, 3, 0, 0, 0, real(1.0f)},
      {"ig_t3_fin",  10, 3, 1, 0, 0, real(1.0f)},
      {"ig_t3_clip", 10, 3, 2, 0, 0, real(1.0f)},
      {"ig_t4_inf",  10, 4, 0, 0, 0, real(1.0f)},
      {"ig_t4_fin",  10, 4, 1, 0, 0, real(1.0f)},
      {"ig_t4_clip", 10, 4, 2, 0, 0, real(1.0f)},
  };
  const IgSpec* sp = nullptr;
  for (const IgSpec& s : kSpecs)
    if (tag == s.tag) sp = &s;
  if (!req_cond(tag, sp != nullptr, "unknown ig_* spec")) return false;
  const size_t msc = static_cast<size_t>(sp->msc);
  const std::vector<FieldSpec> fspecs = {
      {"iconst", 2, 4},    {"cpar", 1, 12},    {"spcsig", 1, msc}, {"theta", 1, 12},
      {"wpar", 1, msc},    {"ecs", 1, 12},     {"acloc", 1, 12u * msc},
      {"out.val", 1, 1},   {"out.leverr", 2, 1},
  };
  if (!check_exact_fields(rf, tag, fields, fspecs)) return false;
  const std::vector<int32_t> ic = rf.i(tag + ".iconst");
  const std::vector<real> cp = rf.f(tag + ".cpar");
  const std::vector<real> sig = rf.f(tag + ".spcsig");
  bool ok = true;
  ok &= req_cond(tag, ic[0] == 12 && ic[1] == sp->msc && ic[2] == sp->itype && ic[3] == 0,
                 "iconst mdc/msc/itype selector mismatch");
  ok &= req_cond(tag, cp[0] == sp->p_exp, "cpar p selector mismatch");
  const real fmin = cp[1], fmax = cp[2], pwt1 = cp[3];
  if (sp->fmax_mode == 0) {
    ok &= req_cond(tag, fmin == real(0.0f) && fmax > real(100.0f), "expected fmin==0 and fmax>100");
  } else if (sp->fmax_mode == 1) {
    ok &= req_cond(tag, fmin > sig.front() && fmax > sig.back() && fmax <= real(100.0f),
                   "expected interior fmin and finite tail fmax in (spcsig(MSC), 100]");
  } else {
    ok &= req_cond(tag, fmin > sig.front() && fmax < sig.back() && fmax > fmin,
                   "expected interior clip fmin/fmax inside spcsig range");
  }
  ok &= req_cond(tag, (pwt1 <= cp[0] + real(1.0f)) == (sp->tail_err != 0), "PWTAIL<=q selector mismatch");
  ok &= req_cond(tag, (cp[4] != real(0.0f) && cp[5] != real(0.0f) && cp[6] != real(0.0f)) == (sp->has_cur != 0),
                 "current (uloc,vloc,alcq) selector mismatch");
  return ok;
}

bool validate_unstruct_schema(const RecFile& rf, const std::string& tag, const std::set<std::string>& fields) {
  int32_t exp_sph = -1;
  bool exp_neg_dual = false;
  if (tag == "ud_cart") {
    exp_sph = 0;
  } else if (tag == "ud_sph") {
    exp_sph = 1;
  } else if (tag == "ud_neg") {
    exp_sph = 0;
    exp_neg_dual = true;
  } else {
    return req_cond(tag, false, "unknown ud_* spec");
  }
  const std::vector<FieldSpec> fspecs = {
      {"iconst", 2, 8},       {"cpar", 1, 12},        {"xcugrd", 1, 63},     {"ycugrd", 1, 63},
      {"verty", 1, 63},       {"vmarker", 2, 63},     {"voff", 2, 64},       {"vcid", 2, 288},
      {"vnxt", 2, 288},       {"cv1", 2, 96},         {"cv2", 2, 96},        {"cv3", 2, 96},
      {"ccx", 1, 96},         {"ccy", 1, 96},         {"carea", 1, 96},      {"spcsig", 1, 10},
      {"spcdir", 1, 96},      {"ac2", 1, 16u * 10u * 63u}, {"dep2", 1, 63},  {"hs", 1, 63},
      {"out.difparam", 1, 63}, {"out.difpardx", 1, 63}, {"out.difpardy", 1, 63},
      {"out.fx", 1, 63},      {"out.fy", 1, 63},      {"out.force_err", 2, 1},
  };
  if (!check_exact_fields(rf, tag, fields, fspecs)) return false;
  const std::vector<int32_t> ic = rf.i(tag + ".iconst");
  const std::vector<real> cp = rf.f(tag + ".cpar");
  bool ok = true;
  ok &= req_cond(tag, ic[0] == 63 && ic[1] == 96 && ic[2] == 288 && ic[3] == 16 && ic[4] == 10 &&
                          ic[5] == exp_sph && ic[6] == 0 && ic[7] == 0,
                 "iconst unstructured dims/kspher selector mismatch");
  ok &= req_cond(tag, (cp[7] > real(0.0f)) == (exp_sph != 0), "cpar yoffs selector mismatch");
  // Check input dual-centroid area sign directly from input topology (distinguishes ud_neg from ud_cart)
  const std::vector<int32_t> vm = rf.i(tag + ".vmarker");
  const std::vector<int32_t> voff = rf.i(tag + ".voff");
  const std::vector<int32_t> vcid = rf.i(tag + ".vcid");
  const std::vector<int32_t> vnxt = rf.i(tag + ".vnxt");
  const std::vector<real> ccx = rf.f(tag + ".ccx");
  const std::vector<real> ccy = rf.f(tag + ".ccy");
  bool has_nonpos_dual = false;
  for (int32_t v = 0; v < 63; ++v) {
    if (vm[static_cast<size_t>(v)] == 1) continue;
    double area = 0.0;
    for (int32_t jc = voff[static_cast<size_t>(v)]; jc < voff[static_cast<size_t>(v + 1)]; ++jc) {
      const int32_t c0 = vcid[static_cast<size_t>(jc)] - 1;
      const int32_t c1 = vnxt[static_cast<size_t>(jc)] - 1;
      const double x0 = static_cast<double>(ccx[static_cast<size_t>(c0)]);
      const double y0 = static_cast<double>(ccy[static_cast<size_t>(c0)]);
      const double x1 = static_cast<double>(ccx[static_cast<size_t>(c1)]);
      const double y1 = static_cast<double>(ccy[static_cast<size_t>(c1)]);
      area = (area + x0 * y1) - x1 * y0;
    }
    if (area <= 0.0) has_nonpos_dual = true;
  }
  ok &= req_cond(tag, has_nonpos_dual == exp_neg_dual, "dual-centroid non-positive area selector mismatch");
  return ok;
}

bool validate_case_schema(const RecFile& rf, const std::string& tag, const std::set<std::string>& fields) {
  if (tag.compare(0, 3, "su_") == 0) return validate_setup_schema(rf, tag, fields);
  if (tag.compare(0, 3, "cb_") == 0) return validate_chgbas_schema(rf, tag, fields);
  if (tag.compare(0, 3, "sb_") == 0) return validate_surfbeat_schema(rf, tag, fields);
  if (tag.compare(0, 3, "ob_") == 0) return validate_obst_schema(rf, tag, fields);
  if (tag.compare(0, 3, "sp_") == 0) return validate_spredt_schema(rf, tag, fields);
  if (tag.compare(0, 3, "ig_") == 0) return validate_intgrat_schema(rf, tag, fields);
  if (tag.compare(0, 3, "ud_") == 0) return validate_unstruct_schema(rf, tag, fields);
  return req_cond(tag, false, "unrecognized case family");
}

// Cryptographic pin (L0314 DECISION): exact SHA-256 of the deterministic pristine SWAN 41.51 (bbd80445)
// swan_ref_driver.f90 binary record stream (verified bit-identical under MALLOC_PERTURB_=42 and 173).
// Checked unconditionally on raw file bytes before any parsing/comparison on BOTH CPU and CUDA (no bypass flag).
constexpr const char* kExpectedPristineRefSha256 = "bdb5fa6e6eb2ebe6a73ef2612f77806b70f819f133436c9ac26864c7b1b22e21";

// Exact census of all 52 verbatim-record cases produced by swan_ref_driver.f90 (plus 1 SWOMPU table = 53 total).
// Full runs (no --only) require EVERY expected case to be present and schema-valid, with zero missing or unknown cases.
constexpr const char* kExpectedVerbatimCases[] = {
    // 16 SETUPP / SETUP2D regimes
    "su_small",    "su_mid",      "su_big",     "su_dep1wet", "su_noland",   "su_lsetup2",
    "su_my2",      "su_mx2",      "su_2x2",     "su_noconv",  "su_diverge",  "su_ties",
    "su_isol",     "su_s1nz",     "su_1d",      "su_1d_land",
    // 5 CHGBAS regimes
    "cb_nonper",   "cb_rev",      "cb_per",     "cb_err",     "cb_noninc",
    // 3 SwanIEM surfbeat regimes
    "sb_unif",     "sb_log",      "sb_missing",
    // 2 obstacle crossing regimes (SWOBST + SwanFindObstacles/SwanCrossObstacle)
    "ob_swobst",   "ob_unstr",
    // 9 SPREDT regimes (curvilinear Cart/Sph + regular OBREDF)
    "sp_curv_s1",  "sp_curv_s2",  "sp_curv_s3", "sp_curv_s4", "sp_curv_sph", "sp_curv_no",
    "sp_reg_obs",  "sp_reg_no",   "sp_reg_noup",
    // 14 SwanIntgratSpc regimes (itype = 1..4)
    "ig_t1_inf",   "ig_t1_fin",   "ig_t1_clip", "ig_t1_err",  "ig_t1_msc3",
    "ig_t2_inf",   "ig_t2_fin",   "ig_t2_clip",
    "ig_t3_inf",   "ig_t3_fin",   "ig_t3_clip",
    "ig_t4_inf",   "ig_t4_fin",   "ig_t4_clip",
    // 3 unstructured SwanDiffPar + SwanComputeForce regimes
    "ud_cart",     "ud_sph",      "ud_neg",
};
constexpr size_t kExpectedVerbatimCount = sizeof(kExpectedVerbatimCases) / sizeof(kExpectedVerbatimCases[0]);
static_assert(kExpectedVerbatimCount == 52u, "expected 52 verbatim reference cases");

}  // namespace

int main(int argc, char** argv) try {
  std::string ref, only;
  for (int k = 1; k < argc; ++k) {
    if (!std::strcmp(argv[k], "--ref") && k + 1 < argc) ref = argv[++k];
    else if (!std::strcmp(argv[k], "--only") && k + 1 < argc) only = argv[++k];
    else {
      std::fprintf(stderr, "usage: %s --ref <records> [--only <prefix>]\n", argv[0]);
      return 2;
    }
  }
  if (ref.empty()) {
    std::fprintf(stderr, "--ref required\n");
    return 2;
  }
  std::vector<uint8_t> raw;
  swg_test::read_file_bytes(ref.c_str(), &raw);
  const std::string actual_sha = swg_test::sha256_bytes_hex(raw.data(), raw.size());
  if (actual_sha != kExpectedPristineRefSha256) {
    std::fprintf(stderr, "[FAIL] reference stream SHA-256 mismatch: expected %s got %s (%s)\n",
                 kExpectedPristineRefSha256, actual_sha.c_str(), ref.c_str());
    return 1;
  }
  const RecFile rf = RecFile::load_from_bytes(raw, ref);

  // Build exact expected set and group every record in stream under its case tag.
  std::set<std::string> expected_set(kExpectedVerbatimCases, kExpectedVerbatimCases + kExpectedVerbatimCount);
  std::map<std::string, std::set<std::string>> tag_fields;
  for (const std::string& n : rf.order()) {
    const size_t dot = n.find('.');
    if (dot == std::string::npos || dot == 0u || dot + 1u >= n.size()) {
      ++g_fail;
      std::printf("[FAIL] schema: malformed record name '%s'\n", n.c_str());
      continue;
    }
    const std::string tag = n.substr(0, dot);
    const std::string field = n.substr(dot + 1u);
    if (!expected_set.count(tag)) {
      ++g_fail;
      std::printf("[FAIL] schema: unexpected case tag '%s' in record '%s'\n", tag.c_str(), n.c_str());
      continue;
    }
    tag_fields[tag].insert(field);
  }

  int ncase = 0;
  int nexpected_run = 0;
  int nverbatim_run = 0;
  for (size_t idx = 0; idx < kExpectedVerbatimCount; ++idx) {
    const std::string t(kExpectedVerbatimCases[idx]);
    if (!only.empty() && t.compare(0, only.size(), only) != 0) continue;
    ++nexpected_run;
    auto it = tag_fields.find(t);
    if (it == tag_fields.end() || !it->second.count("iconst")) {
      ++g_fail;
      std::printf("[FAIL] missing required case: %s\n", t.c_str());
      continue;
    }
    if (!validate_case_schema(rf, t, it->second)) continue;
    if (t.compare(0, 3, "su_") == 0) {
      run_setup(rf, t);
    } else if (t.compare(0, 3, "cb_") == 0) {
      run_chgbas(rf, t);
    } else if (t.compare(0, 3, "sb_") == 0) {
      run_surfbeat(rf, t);
    } else if (t.compare(0, 3, "ob_") == 0) {
      run_obst(rf, t);
    } else if (t.compare(0, 3, "sp_") == 0) {
      run_spredt(rf, t);
    } else if (t.compare(0, 3, "ig_") == 0) {
      run_intgrat(rf, t);
    } else if (t.compare(0, 3, "ud_") == 0) {
      run_unstruct_diff_force(rf, t);
    }
    ++nverbatim_run;
    ++ncase;
  }

  int nswompu_run = 0;
  if (only.empty() || std::string("swompu_bsbt").compare(0, only.size(), only) == 0) {
    ++nexpected_run;
    run_swompu_bsbt_table();
    ++nswompu_run;
    ++ncase;
  }

  if (only.empty()) {
    if (nverbatim_run != static_cast<int>(kExpectedVerbatimCount) || nswompu_run != 1 || ncase != 53) {
      ++g_fail;
      std::printf("[FAIL] full census mismatch: executed %d/%d (verbatim %d/52, swompu %d/1)\n", ncase, 53,
                  nverbatim_run, nswompu_run);
    }
    std::printf("[setup_solver] cases %d/53 (%d verbatim + %d swompu), words compared %zu, failures %d\n", ncase,
                nverbatim_run, nswompu_run, g_cmp, g_fail);
  } else {
    if (nexpected_run == 0 || ncase != nexpected_run) {
      ++g_fail;
      std::printf("[FAIL] filtered census mismatch for --only=%s: executed %d/%d\n", only.c_str(), ncase, nexpected_run);
    }
    std::printf("[setup_solver] cases %d/%d (filtered --only=%s), words compared %zu, failures %d\n", ncase,
                nexpected_run, only.c_str(), g_cmp, g_fail);
  }
  if (ncase == 0 || g_cmp == 0u) return 1;
  return g_fail == 0 ? 0 : 1;
} catch (const std::exception& e) {
  std::fprintf(stderr, "[FAIL] exception: %s\n", e.what());
  return 1;
}
