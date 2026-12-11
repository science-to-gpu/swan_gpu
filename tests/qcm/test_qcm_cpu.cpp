// Comprehensive CPU 0-bit-diff verification of src/phys/qcm/{qcm_fft,qcm_init,qcm}.h against the
// PRISTINE compiled SWAN 41.51 serial oracle objects (oracle/build/serial/*.o via qcm_ref_bridge.f90),
// plus WitnessLane completeness (all 29 QcmWitness arms + 0 missing barriers) and fail-closed status checks
// (lane stage2-qcm-gen4, M-S2D).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "qcm_test_common.h"

namespace {

using namespace swg_qcm_test;

struct Suite {
  int passed = 0;
  int failed = 0;
  std::vector<std::string> details;

  void check(const std::string& name, bool ok, const std::string& info = "") {
    if (ok) {
      ++passed;
      std::printf("  [PASS] %s%s%s\n", name.c_str(), info.empty() ? "" : " : ", info.c_str());
    } else {
      ++failed;
      std::printf("  [FAIL] %s%s%s\n", name.c_str(), info.empty() ? "" : " : ", info.c_str());
    }
    details.push_back(std::string(ok ? "PASS " : "FAIL ") + name + (info.empty() ? "" : " " + info));
  }

  void check_f32(const std::string& name, const float* got, const float* expected, int64_t n) {
    const DiffInfo d = diff_f32(got, expected, n);
    char buf[160];
    if (d.count == 0) {
      std::snprintf(buf, sizeof(buf), "0/%lld bit diffs", static_cast<long long>(n));
    } else {
      std::snprintf(buf, sizeof(buf), "%llu/%lld diffs (first idx=%lld got=0x%08llx ref=0x%08llx)",
                    static_cast<unsigned long long>(d.count), static_cast<long long>(n),
                    static_cast<long long>(d.first_idx), static_cast<unsigned long long>(d.first_got),
                    static_cast<unsigned long long>(d.first_ref));
    }
    check(name, d.count == 0, buf);
  }

  void check_f64(const std::string& name, const double* got, const double* expected, int64_t n) {
    const DiffInfo d = diff_f64(got, expected, n);
    char buf[180];
    if (d.count == 0) {
      std::snprintf(buf, sizeof(buf), "0/%lld bit diffs", static_cast<long long>(n));
    } else {
      std::snprintf(buf, sizeof(buf), "%llu/%lld diffs (first idx=%lld got=0x%016llx ref=0x%016llx)",
                    static_cast<unsigned long long>(d.count), static_cast<long long>(n),
                    static_cast<long long>(d.first_idx), static_cast<unsigned long long>(d.first_got),
                    static_cast<unsigned long long>(d.first_ref));
    }
    check(name, d.count == 0, buf);
  }
};

// ---------------------------------------------------------------------------------------------------------
// A. FFTPACK 5.1 FP64 2-D complex FFT (cfft2i, cfft2f, cfft2b): radices 2, 3, 4, 5, and generic (7, 11, 13)
// ---------------------------------------------------------------------------------------------------------
void test_fft(Suite& S, const swg::WitnessLane& lane) {
  struct SizeCase {
    int32_t ldim, l, m;
  };
  const SizeCase cases[] = {
      {2, 2, 2},     {4, 4, 4},     {5, 5, 3},     {8, 6, 8},     {7, 7, 7},
      {10, 9, 10},   {11, 11, 6},   {14, 12, 15},  {13, 13, 14},  {16, 16, 12},
  };
  Rng rng(0xFF751001ULL);
  for (const SizeCase& sc : cases) {
    const int32_t lensav = 2 * sc.l + qfft::ilog2_fftpack(sc.l) + 2 * sc.m + qfft::ilog2_fftpack(sc.m) + 8;
    const int32_t lenwrk = 2 * sc.l * sc.m;
    std::vector<double> ws_port(static_cast<size_t>(lensav), 0.0);
    std::vector<double> ws_ref(static_cast<size_t>(lensav), 0.0);
    const int32_t ier_p = qfft::cfft2i(sc.l, sc.m, ws_port.data(), lensav);
    int32_t ier_r = -99;
    qcmref_cfft2i(sc.l, sc.m, ws_ref.data(), lensav, &ier_r);
    const qfft::Fft2Plan plan = qfft::fft2_plan(sc.ldim, sc.l, sc.m, lensav, lenwrk);

    char tag[64];
    std::snprintf(tag, sizeof(tag), "cfft2i(%dx%d,ldim=%d)", sc.l, sc.m, sc.ldim);
    S.check(std::string(tag) + "_ier", ier_p == 0 && ier_r == 0);
    S.check_f64(std::string(tag) + "_wsave", ws_port.data(), ws_ref.data(), lensav);

    const int64_t n = 2LL * sc.ldim * sc.m;
    std::vector<double> c0(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) c0[static_cast<size_t>(i)] = rng.uniform_d(-3.5, 3.5);

    for (int dir : {1, -1}) {
      std::vector<double> c_p = c0, c_r = c0;
      std::vector<double> wk_p(static_cast<size_t>(lenwrk), 0.0);
      std::vector<double> wk_r(static_cast<size_t>(lenwrk), 0.0);
      const int32_t e_p =
          (dir > 0) ? qfft::cfft2f(lane, plan, c_p.data(), ws_port.data(), wk_p.data())
                    : qfft::cfft2b(lane, plan, c_p.data(), ws_port.data(), wk_p.data());
      int32_t e_r = -99;
      qcmref_cfft2(dir, sc.ldim, sc.l, sc.m, c_r.data(), ws_ref.data(), lensav, wk_r.data(), lenwrk, &e_r);
      std::snprintf(tag, sizeof(tag), "cfft2%s(%dx%d,ld=%d)", dir > 0 ? "f" : "b", sc.l, sc.m, sc.ldim);
      S.check(std::string(tag) + "_ier", e_p == 0 && e_r == 0);
      S.check_f64(tag, c_p.data(), c_r.data(), n);
    }
  }
  // Error-path checks (fail-closed ier /= 0 matching FFTPACK 5.1; note fftpack51.o xerfft calls STOP on error)
  double dummy[16] = {};
  const int32_t ier_port = qfft::cfft2i(8, 8, dummy, 4);
  const qfft::Fft2Plan bad_ld = qfft::fft2_plan(4, 8, 8, 64, 128);
  const qfft::Fft2Plan bad_sv = qfft::fft2_plan(8, 8, 8, 4, 128);
  const qfft::Fft2Plan bad_wk = qfft::fft2_plan(8, 8, 8, 64, 8);
  S.check("cfft2i_short_lensav_err", ier_port == 2);
  S.check("fft2_plan_err_codes", bad_ld.ier_pre == 5 && bad_sv.ier_pre == 2 && bad_wk.ier_pre == 3);
}

// ---------------------------------------------------------------------------------------------------------
// B. tukeywin & SVALQI (2-D rotated, boundaries, EXCFLD, 1-D MYG=1, IGTYPE /= 1 fail-closed)
// ---------------------------------------------------------------------------------------------------------
void test_tukey_and_svalqi(Suite& S, const swg::WitnessLane& lane) {
  const float pi_ref = 3.1415927f;
  {
    int32_t ip[64] = {};
    float rp[64] = {};
    rp[ref::kRpPi] = pi_ref;
    qcmref_set_case(ip, rp);
  }
  for (int32_t n : {2, 3, 4, 5, 7, 8, 12, 16, 17}) {
    std::vector<double> a_p(static_cast<size_t>(n * n), -1.0);
    std::vector<double> a_r(static_cast<size_t>(n * n), -1.0);
    qcm::tukeywin(lane, a_p.data(), n, pi_ref);
    qcmref_tukeywin(a_r.data(), n);
    char tag[48];
    std::snprintf(tag, sizeof(tag), "tukeywin(n=%d)", n);
    S.check_f64(tag, a_p.data(), a_r.data(), static_cast<int64_t>(n) * n);
  }

  // SVALQI 2-D rotated regular grid with EXCFLD corners
  QcmFixture f = make_rich_fixture(0x5A101001ULL);
  f.g_depth.arr[static_cast<size_t>(3 + f.g_depth.mxg * 3)] = f.g_depth.excfld;  // 1 excluded corner
  f.g_depth.arr[static_cast<size_t>(6 + f.g_depth.mxg * 5)] = f.g_depth.excfld;  // pair of excluded corners
  f.g_depth.arr[static_cast<size_t>(7 + f.g_depth.mxg * 5)] = f.g_depth.excfld;
  f.g_depth.arr[static_cast<size_t>(6 + f.g_depth.mxg * 6)] = f.g_depth.excfld;  // 3 excluded corners
  f.g_depth.arr[static_cast<size_t>(7 + f.g_depth.mxg * 6)] = f.g_depth.excfld;  // all 4 excluded corners
  f.sync_ref();

  const qcm::InGrid g2 = f.g_depth.view();
  const float pts[][2] = {
      {50.0f, 40.0f},   {110.0f, 95.0f},  {60.0f, 50.0f},   {130.0f, 100.0f},
      {135.0f, 118.0f}, {-21.0f, -31.0f}, {-80.0f, -80.0f}, {500.0f, 500.0f},
      {0.0f, 0.0f},     {200.0f, 140.0f},
  };
  std::vector<float> got_v, ref_v;
  int32_t st = qcm::kQcmOk;
  for (int32_t zero : {0, 1}) {
    for (const auto& xy : pts) {
      got_v.push_back(qcm::detail::svalqi(xy[0], xy[1], g2, zero, &st));
      ref_v.push_back(qcmref_svalqi(xy[0], xy[1], 1, zero));
    }
  }
  S.check("svalqi_2d_status_ok", st == qcm::kQcmOk);
  S.check_f32("svalqi_2d_rotated_excfld", got_v.data(), ref_v.data(), static_cast<int64_t>(got_v.size()));

  // SVALQI 1-D grid (MYG = 1)
  f.g_wlev.mxg = 10;
  f.g_wlev.myg = 1;
  f.g_wlev.arr.assign(10u, 0.0f);
  for (int32_t i = 0; i < 10; ++i) f.g_wlev.arr[static_cast<size_t>(i)] = 0.1f * static_cast<float>(i + 1);
  f.g_wlev.arr[4] = f.g_wlev.excfld;
  f.g_wlev.arr[5] = f.g_wlev.excfld;
  f.sync_ref();
  const qcm::InGrid g1 = f.g_wlev.view();
  got_v.clear();
  ref_v.clear();
  for (int32_t zero : {0, 1}) {
    for (float x : {-80.0f, -21.0f, 0.0f, 45.0f, 70.0f, 95.0f, 115.0f, 250.0f}) {
      got_v.push_back(qcm::detail::svalqi(x, 12.0f, g1, zero, &st));
      ref_v.push_back(qcmref_svalqi(x, 12.0f, 7, zero));
    }
  }
  S.check("svalqi_1d_status_ok", st == qcm::kQcmOk);
  S.check_f32("svalqi_1d_myg1_excfld", got_v.data(), ref_v.data(), static_cast<int64_t>(got_v.size()));

  // Fail-closed on IGTYPE /= 1
  qcm::InGrid gbad = g2;
  gbad.igtype = 3;
  int32_t st_bad = qcm::kQcmOk;
  (void)qcm::detail::svalqi(50.0f, 40.0f, gbad, 0, &st_bad);
  S.check("svalqi_igtype3_fail_closed", (st_bad & qcm::kQcmUnsupportedIgtype) != 0);
}

// ---------------------------------------------------------------------------------------------------------
// C. SWQCINIT (host setup) across 6 regimes: sector, full-circle GEN4, explicit KXY, qmax_raised,
//    too_coarse, and sdev_missing
// ---------------------------------------------------------------------------------------------------------
void test_swqcinit(Suite& S) {
  struct InitCase {
    std::string name;
    bool fulcir;
    int32_t igen, isurf;
    int32_t mkxc, mkyc;
    float pscat[7];
    bool zero_energy;
    bool coarse_spec;
  };
  const InitCase cases[] = {
      {"swqcinit_sector_iqcm1", false, 3, 1, -1, -1, {1.0f, 99999.0f, 0, 0, 0, 0, 1.5f}, false, false},
      {"swqcinit_circle_gen4", true, 4, 1, -1, -1, {1.0f, 99999.0f, 0, 0, 0, 0, 1.2f}, false, false},
      {"swqcinit_explicit_kxy", false, 4, 1, 14, 12, {0.8f, 0.5f, -0.02f, -0.15f, 0.30f, 0.30f, 1.0f}, false, false},
      {"swqcinit_qmax_raised", false, 3, 1, -1, -1, {99999.0f, 0.005f, 0, 0, 0, 0, 1.0f}, false, false},
      {"swqcinit_too_coarse", false, 3, 1, -1, -1, {1.0f, 99999.0f, 0, 0, 0, 0, 1.0f}, false, true},
      {"swqcinit_sdev_missing", false, 3, 1, -1, -1, {1.0f, 99999.0f, 0, 0, 0, 0, 1.0f}, true, false},
  };

  for (const InitCase& ic : cases) {
    QcmFixture f = make_rich_fixture(0x14170001ULL);
    f.fulcir = ic.fulcir ? 1 : 0;
    f.igen = ic.igen;
    f.isurf = ic.isurf;
    f.mkxc = ic.mkxc;
    f.mkyc = ic.mkyc;
    f.mxd = 0;
    f.myd = 0;
    f.ncoz = 0;
    f.lensav = 0;
    f.lensvd = 0;
    f.lenwft = 0;
    f.lenwfd = 0;
    for (int i = 0; i < 7; ++i) f.pscat[i] = ic.pscat[i];

    // Configure directions for fulcir vs sector
    f.mdc = ic.coarse_spec ? 6 : 24;
    f.msc = ic.coarse_spec ? 4 : 16;
    const float dmin = ic.fulcir ? 0.0f : -0.78539816f;
    const float dmax = ic.fulcir ? f.pi2 : 0.78539816f;
    f.ddir = ic.fulcir ? (f.pi2 / static_cast<float>(f.mdc)) : ((dmax - dmin) / static_cast<float>(f.mdc - 1));
    f.spcdir.assign(static_cast<size_t>(f.mdc * 6), 0.0f);
    for (int32_t id = 0; id < f.mdc; ++id) {
      const float th = dmin + f.ddir * static_cast<float>(id);
      const float c = std::cos(th), s = std::sin(th);
      f.spcdir[static_cast<size_t>(id + f.mdc * 0)] = th;
      f.spcdir[static_cast<size_t>(id + f.mdc * 1)] = c;
      f.spcdir[static_cast<size_t>(id + f.mdc * 2)] = s;
      f.spcdir[static_cast<size_t>(id + f.mdc * 3)] = c * c;
      f.spcdir[static_cast<size_t>(id + f.mdc * 4)] = c * s;
      f.spcdir[static_cast<size_t>(id + f.mdc * 5)] = s * s;
    }
    const float smin = 0.3769911f, smax = 1.8849556f;
    f.frintf = std::log(smax / smin) / static_cast<float>(f.msc - 1);
    f.spcsig.resize(static_cast<size_t>(f.msc));
    for (int32_t is = 0; is < f.msc; ++is) f.spcsig[static_cast<size_t>(is)] = smin * std::exp(f.frintf * static_cast<float>(is));

    // Boundary points: 3 incoming boundary points (type 1) + 1 non-incoming point (type 2)
    f.nbgrpt = 4;
    std::vector<int32_t> bgridp(static_cast<size_t>(6 * f.nbgrpt), 0);
    const int32_t b_ics[4] = {2, 12, 22, 32};
    const int32_t b_typ[4] = {1, 1, 2, 1};
    for (int ib = 0; ib < 4; ++ib) {
      bgridp[static_cast<size_t>(6 * ib + 0)] = b_ics[ib];
      bgridp[static_cast<size_t>(6 * ib + 1)] = b_typ[ib];
    }

    // Build peaked directional-frequency spectrum at boundary points
    f.ac2.assign(static_cast<size_t>(f.mdc * f.msc * f.mcgrd), 0.0f);
    if (!ic.zero_energy) {
      for (int ib = 0; ib < 4; ++ib) {
        const int32_t kc = b_ics[ib];
        for (int32_t is = 0; is < f.msc; ++is) {
          const float df = (f.spcsig[static_cast<size_t>(is)] - 0.65f) / (ic.coarse_spec ? 0.04f : 0.18f);
          const float ef = std::exp(-df * df);
          for (int32_t id = 0; id < f.mdc; ++id) {
            const float th = f.spcdir[static_cast<size_t>(id)];
            const float dt = th / (ic.coarse_spec ? 0.05f : 0.25f);
            const size_t o = static_cast<size_t>(id + f.mdc * (is + f.msc * (kc - 1)));
            f.ac2[o] = 0.05f * ef * std::exp(-dt * dt) * (1.0f + 0.15f * static_cast<float>(ib));
          }
        }
      }
    }

    qcm::QcmInitIn in;
    in.mdc = f.mdc;
    in.msc = f.msc;
    in.mcgrd = f.mcgrd;
    in.nbgrpt = f.nbgrpt;
    in.bgridp = bgridp.data();
    in.ac2 = f.ac2.data();
    in.dep2 = f.dep2.data();
    in.spcsig = f.spcsig.data();
    in.spcdir = f.spcdir.data();
    in.frintf = f.frintf;
    in.ddir = f.ddir;
    in.grav = f.grav;
    in.depmin = f.depmin;
    in.pi = f.pi;
    in.pi2 = f.pi2;
    in.fulcir = ic.fulcir;
    for (int i = 0; i < 7; ++i) in.pscat[i] = f.pscat[i];
    in.mkxc = ic.mkxc;
    in.mkyc = ic.mkyc;
    in.isurf = ic.isurf;
    in.igen = ic.igen;
    in.pnums2 = f.pnums2;

    const qcm::QcmInitOut out = qcm::swqcinit(in);

    // Run verbatim SWAN 41.51 SWQCINIT
    int32_t ip[64] = {};
    float rp[64] = {};
    ip[ref::kIpMdc] = f.mdc;
    ip[ref::kIpMsc] = f.msc;
    ip[ref::kIpMxc] = f.mxc;
    ip[ref::kIpMyc] = f.myc;
    ip[ref::kIpMcgrd] = f.mcgrd;
    ip[ref::kIpIgen] = f.igen;
    ip[ref::kIpIqcm] = 1;
    ip[ref::kIpIsurf] = f.isurf;
    ip[ref::kIpMkxc] = ic.mkxc;
    ip[ref::kIpMkyc] = ic.mkyc;
    ip[ref::kIpFulcir] = f.fulcir;
    ip[ref::kIpNbgrpt] = f.nbgrpt;
    rp[ref::kRpGrav] = f.grav;
    rp[ref::kRpDepmin] = f.depmin;
    rp[ref::kRpFrintf] = f.frintf;
    rp[ref::kRpDdir] = f.ddir;
    rp[ref::kRpPi] = f.pi;
    rp[ref::kRpPi2] = f.pi2;
    rp[ref::kRpPnums2] = f.pnums2;
    for (int i = 0; i < 7; ++i) rp[ref::kRpPscat0 + i] = f.pscat[i];
    qcmref_set_case(ip, rp);
    (void)qcmref_leverr();
    qcmref_swqcinit(bgridp.data(), f.dep2.data(), f.ac2.data(), f.spcsig.data(), f.spcdir.data());
    int32_t io[10] = {};
    float ro[1] = {};
    qcmref_get_init(io, ro);
    (void)qcmref_leverr();

    if (ic.zero_energy) {
      S.check(ic.name + "_flag", out.sdev_missing && io[9] >= 3);
      continue;
    }

    const bool dims_ok = (out.mkxc == io[0]) && (out.mkyc == io[1]) && (out.ncoz == io[2]) &&
                         (out.mxd == io[3]) && (out.myd == io[4]) && (out.lensav == io[5]) &&
                         (out.lensvd == io[6]) && (out.lenwft == io[7]) && (out.lenwfd == io[8]) &&
                         (f2u(out.pnums2) == f2u(ro[0]));
    char buf[160];
    std::snprintf(buf, sizeof(buf), "mk=(%d,%d) ncoz=%d md=(%d,%d) sav=(%d,%d) flags=(tc=%d,qr=%d)",
                  out.mkxc, out.mkyc, out.ncoz, out.mxd, out.myd, out.lensav, out.lensvd,
                  out.too_coarse ? 1 : 0, out.qmax_raised ? 1 : 0);
    S.check(ic.name + "_scalars", dims_ok, buf);

    std::vector<float> r_kx(static_cast<size_t>(io[0])), r_ky(static_cast<size_t>(io[1])),
        r_xpsc(static_cast<size_t>(io[2]));
    std::vector<float> r_xpd(static_cast<size_t>(io[3] > 0 ? io[3] : 1)),
        r_ypd(static_cast<size_t>(io[4] > 0 ? io[4] : 1)), r_kxd(static_cast<size_t>(io[3] > 0 ? io[3] : 1)),
        r_kyd(static_cast<size_t>(io[4] > 0 ? io[4] : 1));
    qcmref_get_axes(r_kx.data(), r_ky.data(), r_xpsc.data(), r_xpd.data(), r_ypd.data(), r_kxd.data(), r_kyd.data());
    S.check_f32(ic.name + "_kx", out.kx.data(), r_kx.data(), out.mkxc);
    S.check_f32(ic.name + "_ky", out.ky.data(), r_ky.data(), out.mkyc);
    S.check_f32(ic.name + "_xpsc", out.xpsc.data(), r_xpsc.data(), out.ncoz);
    if (ic.igen == 4 && ic.isurf > 0) {
      S.check_f32(ic.name + "_xpd", out.xpd.data(), r_xpd.data(), out.mxd);
      S.check_f32(ic.name + "_ypd", out.ypd.data(), r_ypd.data(), out.myd);
      S.check_f32(ic.name + "_kxd", out.kxd.data(), r_kxd.data(), out.mxd);
      S.check_f32(ic.name + "_kyd", out.kyd.data(), r_kyd.data(), out.myd);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------
// D-J. All SwanQCM point routines + full QCSOURCE orchestration (0 bit diffs vs verbatim SwanQCM.o)
// ---------------------------------------------------------------------------------------------------------
void test_point_routines(Suite& S, const swg::WitnessLane& lane) {
  // D1. SWQCDFT: shoal (varwlv=0), shoal+varwlv=1+excfld, flat, deep, dry
  {
    auto run_dft = [&](const std::string& tag, QcmFixture& f) {
      f.sync_ref();
      HostWork wp, wr;
      wp.resize(f.work_sizes());
      wr.resize(f.work_sizes());
      // Pre-fill sentinel values so dry/flat/deep zeroing is also checked!
      std::fill(wp.sigft.begin(), wp.sigft.end(), 1.2345f);
      std::fill(wp.cgft.begin(), wp.cgft.end(), -2.3456f);
      wr.sigft = wp.sigft;
      wr.cgft = wp.cgft;
      const qcm::QcmConst c = f.make_const();
      qcm::QcmWork wv = wp.view();
      const int32_t st = qcm::swqcdft(lane, c, f.pt, f.dep2.data(), f.kwave_full.data(), f.cgo_full.data(), wv,
                                      wp.sigft.data(), wp.cgft.data());
      std::vector<double> ws_r = f.wsave;
      qcmref_swqcdft(wr.sigft.data(), wr.cgft.data(), f.dep2.data(), f.kwave_full.data(), f.cgo_full.data(),
                     wr.cft.data(), wr.rft.data(), wr.sft.data(), wr.wft.data(), ws_r.data());
      S.check(tag + "_status", st == qcm::kQcmOk);
      S.check_f32(tag + "_sigft", wp.sigft.data(), wr.sigft.data(), static_cast<int64_t>(wp.sigft.size()));
      S.check_f32(tag + "_cgft", wp.cgft.data(), wr.cgft.data(), static_cast<int64_t>(wp.cgft.size()));
    };

    QcmFixture f1 = make_rich_fixture(0xDF700001ULL);
    run_dft("swqcdft_shoal_varwlv0", f1);

    // Variable water level + excluded depth samples + deep frequency bin (kwave * dep > 10)
    QcmFixture f2 = make_rich_fixture(0xDF700002ULL);
    f2.varwlv = 1;
    f2.g_depth.arr[static_cast<size_t>(5 + f2.g_depth.mxg * 4)] = f2.g_depth.excfld;
    f2.kwave_full[static_cast<size_t>(f2.msc - 1)] = 3.5f;  // 3.5 * dep (~5 m) > 10 -> kWDftCycleDeep!
    run_dft("swqcdft_varwlv1_exc_deep", f2);

    // Flat bottom -> kWDftCycleFlat
    QcmFixture f3 = make_rich_fixture(0xDF700003ULL);
    std::fill(f3.g_depth.arr.begin(), f3.g_depth.arr.end(), 5.0f);
    run_dft("swqcdft_flat", f3);

    // Dry point -> kWDftDry
    QcmFixture f4 = make_rich_fixture(0xDF700004ULL);
    f4.dep2[static_cast<size_t>(f4.pt.kcgrd[0] - 1)] = 0.01f;
    run_dft("swqcdft_dry", f4);
  }

  // E. SWQCUFT: rotated current, cgmx clamp, zero-current skip, dry
  {
    auto run_uft = [&](const std::string& tag, QcmFixture& f) {
      f.sync_ref();
      HostWork wp, wr;
      wp.resize(f.work_sizes());
      wr.resize(f.work_sizes());
      std::fill(wp.uxft.begin(), wp.uxft.end(), 0.777f);
      std::fill(wp.uyft.begin(), wp.uyft.end(), -0.888f);
      wr.uxft = wp.uxft;
      wr.uyft = wp.uyft;
      const qcm::QcmConst c = f.make_const();
      qcm::QcmWork wv = wp.view();
      const int32_t st = qcm::swqcuft(lane, c, f.pt, f.dep2.data(), f.ux2.data(), f.uy2.data(), wv,
                                      wp.uxft.data(), wp.uyft.data());
      std::vector<double> ws_r = f.wsave;
      qcmref_swqcuft(wr.uxft.data(), wr.uyft.data(), f.dep2.data(), f.ux2.data(), f.uy2.data(),
                     wr.cft.data(), wr.rft.data(), wr.sft.data(), wr.wft.data(), ws_r.data());
      S.check(tag + "_status", st == qcm::kQcmOk);
      S.check_f32(tag + "_uxft", wp.uxft.data(), wr.uxft.data(), static_cast<int64_t>(wp.uxft.size()));
      S.check_f32(tag + "_uyft", wp.uyft.data(), wr.uyft.data(), static_cast<int64_t>(wp.uyft.size()));
    };

    QcmFixture f1 = make_rich_fixture(0xAF700001ULL);
    run_uft("swqcuft_rotated", f1);

    // Clamp branch (pnums18 > 0 and fast current > pnums18 * sqrt(g*d))
    QcmFixture f2 = make_rich_fixture(0xAF700002ULL);
    f2.pnums18 = 0.05f;
    for (float& v : f2.g_ux.arr) v *= 6.0f;
    for (float& v : f2.g_uy.arr) v *= 6.0f;
    run_uft("swqcuft_clamp", f2);

    // Zero current skip
    QcmFixture f3 = make_rich_fixture(0xAF700003ULL);
    std::fill(f3.g_ux.arr.begin(), f3.g_ux.arr.end(), 0.0f);
    std::fill(f3.g_uy.arr.begin(), f3.g_uy.arr.end(), 0.0f);
    std::fill(f3.ux2.begin(), f3.ux2.end(), 0.0f);
    std::fill(f3.uy2.begin(), f3.uy2.end(), 0.0f);
    run_uft("swqcuft_zero_skip", f3);

    // Dry point
    QcmFixture f4 = make_rich_fixture(0xAF700004ULL);
    f4.dep2[static_cast<size_t>(f4.pt.kcgrd[0] - 1)] = 0.02f;
    run_uft("swqcuft_dry", f4);
  }

  // F. SWQCWIG: PROPSL=2, PROPSL=1, dry stencil neighbor, k=0, inside/outside, fail-closed PROPSL=3
  {
    auto run_wig = [&](const std::string& tag, QcmFixture& f) {
      f.sync_ref();
      HostWork wp, wr;
      wp.resize(f.work_sizes());
      wr.resize(f.work_sizes());
      const qcm::QcmConst c = f.make_const();
      const int32_t st = qcm::swqcwig(lane, c, f.pt, f.ac2.data(), f.dep2.data(),
                                      wp.w.data(), wp.dwdx.data(), wp.dwdy.data());
      qcmref_swqcwig(wr.w.data(), wr.dwdx.data(), wr.dwdy.data(), f.ac2.data(), f.dep2.data(),
                     f.pt.rdx, f.pt.rdy, f.spcdir.data(), f.spcsig.data());
      S.check(tag + "_status", st == qcm::kQcmOk);
      S.check_f32(tag + "_W", wp.w.data(), wr.w.data(), static_cast<int64_t>(wp.w.size()));
      S.check_f32(tag + "_dwdx", wp.dwdx.data(), wr.dwdx.data(), static_cast<int64_t>(wp.dwdx.size()));
      S.check_f32(tag + "_dwdy", wp.dwdy.data(), wr.dwdy.data(), static_cast<int64_t>(wp.dwdy.size()));
    };

    QcmFixture f2 = make_rich_fixture(0x91600002ULL);
    f2.propsl = 2;
    run_wig("swqcwig_propsl2", f2);

    QcmFixture f1 = make_rich_fixture(0x91600001ULL);
    f1.propsl = 1;
    f1.dep2[static_cast<size_t>(f1.pt.kcgrd[3] - 1)] = 0.01f;  // dry 2nd upwind neighbor
    run_wig("swqcwig_propsl1_drynbr", f1);

    // Fail-closed on PROPSL=3
    QcmFixture fbad = f2;
    fbad.propsl = 3;
    HostWork wb;
    wb.resize(fbad.work_sizes());
    const int32_t st_bad = qcm::swqcwig(lane, fbad.make_const(), fbad.pt, fbad.ac2.data(), fbad.dep2.data(),
                                        wb.w.data(), wb.dwdx.data(), wb.dwdy.data());
    S.check("swqcwig_propsl3_fail_closed", (st_bad & qcm::kQcmUndefinedPropsl) != 0);
  }

  // G. SWQCSCAT: IQCM=1 (depth only), IQCM=2 (current only), IQCM=1+ICUR=1 (both), dry
  {
    auto run_scat = [&](const std::string& tag, QcmFixture& f) {
      f.sync_ref();
      HostWork wp, wr;
      wp.resize(f.work_sizes());
      wr.resize(f.work_sizes());
      const qcm::QcmConst c = f.make_const();
      qcm::QcmWork wv = wp.view();
      // Populate W/dwdx/dwdy and sigft/cgft/uxft/uyft from our verified routines
      if (f.iqcm == 1)
        (void)qcm::swqcdft(lane, c, f.pt, f.dep2.data(), f.kwave_full.data(), f.cgo_full.data(), wv,
                           wp.sigft.data(), wp.cgft.data());
      if (f.icur == 1)
        (void)qcm::swqcuft(lane, c, f.pt, f.dep2.data(), f.ux2.data(), f.uy2.data(), wv,
                           wp.uxft.data(), wp.uyft.data());
      (void)qcm::swqcwig(lane, c, f.pt, f.ac2.data(), f.dep2.data(), wp.w.data(), wp.dwdx.data(), wp.dwdy.data());

      const size_t nsp = static_cast<size_t>(f.mdc * f.msc);
      std::vector<float> mem_p(nsp, 0.0f);
      std::vector<float> mem_r(static_cast<size_t>(f.mdc * f.msc * f.mcgrd), 0.0f);
      qcm::swqcscat(lane, c, f.pt, wp.w.data(), wp.dwdx.data(), wp.dwdy.data(), wp.sigft.data(), wp.cgft.data(),
                    wp.uxft.data(), wp.uyft.data(), f.dep2.data(), f.kwave_full.data(), f.cgo_full.data(),
                    wp.arr.data(), mem_p.data());
      qcmref_swqcscat(mem_r.data(), wp.w.data(), wp.dwdx.data(), wp.dwdy.data(), wp.sigft.data(), wp.cgft.data(),
                      wp.uxft.data(), wp.uyft.data(), f.dep2.data(), f.kwave_full.data(), f.cgo_full.data(),
                      f.spcdir.data(), f.spcsig.data());
      const float* ref_pt = mem_r.data() + nsp * static_cast<size_t>(f.pt.kcgrd[0] - 1);
      S.check_f32(tag + "_memqcm", mem_p.data(), ref_pt, static_cast<int64_t>(nsp));
    };

    QcmFixture f1 = make_rich_fixture(0x5CA70001ULL);
    f1.iqcm = 1;
    f1.icur = 0;
    run_scat("swqcscat_iqcm1_depth", f1);

    QcmFixture f2 = make_rich_fixture(0x5CA70002ULL);
    f2.iqcm = 2;
    f2.icur = 1;
    run_scat("swqcscat_iqcm2_curr", f2);

    QcmFixture f3 = make_rich_fixture(0x5CA70003ULL);
    f3.iqcm = 1;
    f3.icur = 1;
    run_scat("swqcscat_iqcm1_both", f3);

    QcmFixture f4 = make_rich_fixture(0x5CA70004ULL);
    f4.dep2[static_cast<size_t>(f4.pt.kcgrd[0] - 1)] = 0.01f;
    run_scat("swqcscat_dry", f4);
  }

  // H. SWQCSURF + BDISS + VARCHK: active keep + boundary outside, zero-disbk, varchk positive-varD iter, dry, fail-closed OPTG
  {
    auto run_surf = [&](const std::string& tag, QcmFixture& f) {
      f.sync_ref();
      HostWork wp, wr;
      wp.resize(f.work_sizes());
      wr.resize(f.work_sizes());
      const qcm::QcmConst c = f.make_const();
      qcm::QcmWork wv = wp.view();
      const size_t nsp = static_cast<size_t>(f.mdc * f.msc);
      std::vector<float> mem_p(nsp, 0.25f);
      std::vector<float> mem_r(static_cast<size_t>(f.mdc * f.msc * f.mcgrd), 0.25f);
      const int32_t st = qcm::swqcsurf(lane, c, f.pt, f.ac2.data(), f.dep2.data(), f.kwave_full.data(),
                                       f.cgo_full.data(), wv, mem_p.data());
      std::vector<double> ws_r = f.wsavd;
      qcmref_swqcsurf(mem_r.data(), f.ac2.data(), f.dep2.data(), wr.cfd.data(), wr.wfd.data(), ws_r.data(),
                      f.kwave_full.data(), f.cgo_full.data(), f.spcdir.data(), f.spcsig.data());
      const float* ref_pt = mem_r.data() + nsp * static_cast<size_t>(f.pt.kcgrd[0] - 1);
      S.check(tag + "_status", st == qcm::kQcmOk);
      S.check_f32(tag + "_memqcb", mem_p.data(), ref_pt, static_cast<int64_t>(nsp));
    };

    // Active breaking near grid boundary so BDISS hits BOTH inside and outside!
    QcmFixture f1 = make_rich_fixture(0x5A8F0001ULL);
    f1.pt.ix = 2;
    f1.pt.iy = 2;
    f1.pt.kcgrd[0] = f1.kgrpgl[static_cast<size_t>(1 + f1.mxc * 1)];
    f1.pt.xp = f1.xcg[static_cast<size_t>(1 + f1.mxc * 1)];
    f1.pt.yp = f1.ycg[static_cast<size_t>(1 + f1.mxc * 1)];
    run_surf("swqcsurf_active_bdiss_edge", f1);

    // Zero dissipation -> kWSurfZero
    QcmFixture f2 = make_rich_fixture(0x5A8F0002ULL);
    std::fill(f2.disbk0.begin(), f2.disbk0.end(), 0.0f);
    run_surf("swqcsurf_zero_disbk", f2);

    // Positive varD -> triggers VARCHK loop (kWSurfVarchkIter):
    //   (a) all-positive disbk0 stays varD > 0 after 2 iters -> keep=false (zero)
    QcmFixture f3 = make_rich_fixture(0x5A8F0003ULL);
    for (float& v : f3.disbk0) v = -v;
    run_surf("swqcsurf_varchk_iter_zero", f3);

    //   (b) tiny positive center + strong negative surroundings -> initial varD > 0 flips to varD < 0 on VARCHK iter 1
    //       so keep=true produces non-zero rescaled memqcb (directly exercises 0.99 / 1.01 rescaling coefficients!)
    QcmFixture f3b = make_rich_fixture(0x5A8F003BULL);
    for (float& v : f3b.disbk0) v = -0.06f;
    f3b.disbk0[static_cast<size_t>(f3b.pt.kcgrd[0] - 1)] = 2.0e-4f;
    run_surf("swqcsurf_varchk_converge_keep", f3b);

    // Dry point -> kWSurfDry
    QcmFixture f4 = make_rich_fixture(0x5A8F0004ULL);
    f4.dep2[static_cast<size_t>(f4.pt.kcgrd[0] - 1)] = 0.01f;
    run_surf("swqcsurf_dry", f4);

    // Fail-closed OPTG=3 & OPTG=5
    for (int32_t bad_optg : {3, 5}) {
      QcmFixture fb = f1;
      fb.optg = bad_optg;
      HostWork wb;
      wb.resize(fb.work_sizes());
      qcm::QcmWork wv = wb.view();
      std::vector<float> mp(static_cast<size_t>(fb.mdc * fb.msc), 0.0f);
      const int32_t st = qcm::swqcsurf(lane, fb.make_const(), fb.pt, fb.ac2.data(), fb.dep2.data(),
                                       fb.kwave_full.data(), fb.cgo_full.data(), wv, mp.data());
      S.check("swqcsurf_optg" + std::to_string(bad_optg) + "_fail_closed", (st & qcm::kQcmUnsupportedOptg) != 0);
    }
  }

  // I. FILQCM: wrap-around sweep bins (normal + wide > MDC), TESTFL=1 & TESTFL=0
  {
    auto run_fil = [&](const std::string& tag, QcmFixture& f, bool wide) {
      if (wide) {
        f.idcmin[0] = 1;
        f.idcmax[0] = f.mdc + 4;  // > MDC -> hits kWSweepWide serial leader loop!
      }
      f.sync_ref();
      Rng rng(wide ? 0xF1100002ULL : 0xF1100001ULL);
      const size_t nsp = static_cast<size_t>(f.mdc * f.msc);
      std::vector<float> im_p(nsp), im_r(nsp);
      std::vector<float> red_p(nsp * ref::kSwanMreds), red_r(nsp * ref::kSwanMreds);
      std::vector<float> dis_p(nsp * ref::kSwanMdisp), dis_r(nsp * ref::kSwanMdisp);
      std::vector<float> plq_p(nsp * static_cast<size_t>(f.nptst), 0.0f),
          plq_r(nsp * static_cast<size_t>(f.nptst), 0.0f);
      std::vector<float> plb_p(nsp * static_cast<size_t>(f.nptst), 0.0f),
          plb_r(nsp * static_cast<size_t>(f.nptst), 0.0f);
      std::vector<float> memq_full(nsp * static_cast<size_t>(f.mcgrd), 0.0f);
      std::vector<float> memb_full(nsp * static_cast<size_t>(f.mcgrd), 0.0f);
      const size_t pt_off = nsp * static_cast<size_t>(f.pt.kcgrd[0] - 1);
      for (size_t i = 0; i < nsp; ++i) {
        im_p[i] = im_r[i] = rng.uniform_f(-1.0f, 1.0f);
        memq_full[pt_off + i] = rng.uniform_f(-0.5f, 0.5f);
        memb_full[pt_off + i] = rng.uniform_f(-0.4f, 0.1f);
      }
      for (size_t i = 0; i < red_p.size(); ++i) red_p[i] = red_r[i] = rng.uniform_f(-0.2f, 0.2f);
      for (size_t i = 0; i < dis_p.size(); ++i) dis_p[i] = dis_r[i] = rng.uniform_f(-0.2f, 0.2f);

      const qcm::QcmConst c = f.make_const();
      const size_t tp_off = nsp * static_cast<size_t>(f.iptst - 1);
      qcm::filqcm(lane, c, f.isstop, f.idcmin.data(), f.idcmax.data(),
                  memq_full.data() + pt_off, memb_full.data() + pt_off, im_p.data(),
                  red_p.data() + 3 * nsp, dis_p.data() + 1 * nsp,
                  f.testfl ? (plq_p.data() + tp_off) : nullptr,
                  f.testfl ? (plb_p.data() + tp_off) : nullptr);
      qcmref_filqcm(im_r.data(), f.idcmin.data(), f.idcmax.data(), f.isstop,
                    memq_full.data(), memb_full.data(), plq_r.data(), plb_r.data(), red_r.data(), dis_r.data());
      S.check_f32(tag + "_imatra", im_p.data(), im_r.data(), static_cast<int64_t>(nsp));
      S.check_f32(tag + "_redc0", red_p.data(), red_r.data(), static_cast<int64_t>(red_p.size()));
      S.check_f32(tag + "_dissc0", dis_p.data(), dis_r.data(), static_cast<int64_t>(dis_p.size()));
      S.check_f32(tag + "_plqcs", plq_p.data(), plq_r.data(), static_cast<int64_t>(plq_p.size()));
      S.check_f32(tag + "_plwbrk", plb_p.data(), plb_r.data(), static_cast<int64_t>(plb_p.size()));
    };

    QcmFixture f1 = make_rich_fixture(0xF1100010ULL);
    run_fil("filqcm_wrap_testfl1", f1, false);
    QcmFixture f2 = make_rich_fixture(0xF1100020ULL);
    f2.testfl = 0;
    run_fil("filqcm_wide_testfl0", f2, true);
  }

  // J. Full QCSOURCE orchestration across all 5 operational modes + fail-closed checks
  {
    struct SrcCase {
      std::string name;
      int32_t igen, iqcm, icur, isurf, iter, swpdir, ix, iy;
    };
    const SrcCase scases[] = {
        {"qcsource_iqcm1_swp1", 3, 1, 0, 1, 2, 1, 5, 4},
        {"qcsource_iqcm1_swp2_reuse", 3, 1, 0, 1, 2, 2, 5, 4},
        {"qcsource_iqcm2_curr", 3, 2, 1, 1, 2, 1, 5, 4},
        {"qcsource_gen4_iter1", 4, 1, 0, 1, 1, 1, 5, 4},
        {"qcsource_gen4_iter2_full", 4, 1, 0, 1, 2, 1, 5, 4},
        {"qcsource_gen4_curr_swp4_corner", 4, 1, 1, 1, 2, 4, 10, 1},
    };
    for (const SrcCase& sc : scases) {
      const uint64_t seed = UINT64_C(0xC5000000) + static_cast<uint64_t>(sc.igen * 100 + sc.iqcm * 10 + sc.iter);
      QcmFixture f = make_rich_fixture(seed);
      f.igen = sc.igen;
      f.iqcm = sc.iqcm;
      f.icur = sc.icur;
      f.isurf = sc.isurf;
      f.pt.ix = sc.ix;
      f.pt.iy = sc.iy;
      f.pt.kcgrd[0] = f.kgrpgl[static_cast<size_t>((sc.ix - 1) + f.mxc * (sc.iy - 1))];
      f.pt.xp = f.xcg[static_cast<size_t>((sc.ix - 1) + f.mxc * (sc.iy - 1))];
      f.pt.yp = f.ycg[static_cast<size_t>((sc.ix - 1) + f.mxc * (sc.iy - 1))];
      f.sync_ref();

      const size_t nsp = static_cast<size_t>(f.mdc * f.msc);
      const size_t pt_off = nsp * static_cast<size_t>(f.pt.kcgrd[0] - 1);
      const size_t tp_off = nsp * static_cast<size_t>(f.iptst - 1);
      Rng rng(0xC500BEEFULL);

      std::vector<float> imra_p(nsp), imra_r(nsp), imda_p(nsp), imda_r(nsp);
      std::vector<float> dis0_p(nsp * ref::kSwanMdisp), dis0_r(nsp * ref::kSwanMdisp);
      std::vector<float> dis1_p(nsp * ref::kSwanMdisp), dis1_r(nsp * ref::kSwanMdisp);
      std::vector<float> gen0_p(nsp * ref::kSwanMgenr), gen0_r(nsp * ref::kSwanMgenr);
      std::vector<float> gen1_p(nsp * ref::kSwanMgenr), gen1_r(nsp * ref::kSwanMgenr);
      std::vector<float> red0_p(nsp * ref::kSwanMreds), red0_r(nsp * ref::kSwanMreds);
      std::vector<float> red1_p(nsp * ref::kSwanMreds), red1_r(nsp * ref::kSwanMreds);
      std::vector<float> plq_p(nsp * static_cast<size_t>(f.nptst), 0.0f),
          plq_r(nsp * static_cast<size_t>(f.nptst), 0.0f);
      std::vector<float> plb_p(nsp * static_cast<size_t>(f.nptst), 0.0f),
          plb_r(nsp * static_cast<size_t>(f.nptst), 0.0f);
      std::vector<float> memq_p(nsp, 0.0f), memq_r(nsp * static_cast<size_t>(f.mcgrd), 0.0f);
      std::vector<float> memb_p(nsp, 0.0f), memb_r(nsp * static_cast<size_t>(f.mcgrd), 0.0f);

      for (size_t i = 0; i < nsp; ++i) {
        imra_p[i] = imra_r[i] = rng.uniform_f(-0.3f, 0.3f);
        imda_p[i] = imda_r[i] = rng.uniform_f(0.0f, 0.5f);
        memq_p[i] = memq_r[pt_off + i] = rng.uniform_f(-0.1f, 0.1f);
        memb_p[i] = memb_r[pt_off + i] = rng.uniform_f(-0.1f, 0.05f);
      }
      for (size_t i = 0; i < dis0_p.size(); ++i) {
        dis0_p[i] = dis0_r[i] = rng.uniform_f(-0.1f, 0.1f);
        dis1_p[i] = dis1_r[i] = rng.uniform_f(-0.1f, 0.1f);
      }
      for (size_t i = 0; i < gen0_p.size(); ++i) {
        gen0_p[i] = gen0_r[i] = rng.uniform_f(-0.1f, 0.1f);
        gen1_p[i] = gen1_r[i] = rng.uniform_f(-0.1f, 0.1f);
      }
      for (size_t i = 0; i < red0_p.size(); ++i) {
        red0_p[i] = red0_r[i] = rng.uniform_f(-0.1f, 0.1f);
        red1_p[i] = red1_r[i] = rng.uniform_f(-0.1f, 0.1f);
      }

      HostWork wp, wr;
      wp.resize(f.work_sizes());
      wr.resize(f.work_sizes());
      qcm::QcmWork wv = wp.view();

      qcm::QcmMats mt;
      mt.imatra = imra_p.data();
      mt.imatda = imda_p.data();
      mt.dissc0 = dis0_p.data();
      mt.dissc1 = dis1_p.data();
      mt.mdisp = ref::kSwanMdisp;
      mt.genc0 = gen0_p.data();
      mt.genc1 = gen1_p.data();
      mt.mgenr = ref::kSwanMgenr;
      mt.redc0 = red0_p.data();
      mt.redc1 = red1_p.data();
      mt.mreds = ref::kSwanMreds;
      mt.plqcs = plq_p.data() + tp_off;
      mt.plwbrk = plb_p.data() + tp_off;

      float disbk1_p = f.disbk1[static_cast<size_t>(f.pt.kcgrd[0] - 1)];
      const int32_t st = qcm::qcsource(lane, f.make_const(), f.pt, sc.iter, sc.swpdir, f.ac2.data(), f.dep2.data(),
                                       f.ux2.data(), f.uy2.data(), f.kwave_full.data(), f.cgo_full.data(), f.isstop,
                                       f.idcmin.data(), f.idcmax.data(), f.sin, mt, wv, memq_p.data(), memb_p.data(),
                                       &disbk1_p);

      const float surf_sc[6] = {f.sin.etot, f.sin.hm, f.sin.qb, f.sin.smebrk, f.sin.kteta, 0.1f};
      std::vector<double> ws_ft = f.wsave, ws_fd = f.wsavd;
      qcmref_qcsource(imra_r.data(), imda_r.data(), sc.iter, f.ac2.data(), f.dep2.data(), f.ux2.data(), f.uy2.data(),
                      sc.swpdir, sc.ix, sc.iy, f.pt.rdx, f.pt.rdy, f.kwave_full.data(), f.cgo_full.data(),
                      wr.sigft.data(), wr.cgft.data(), wr.uxft.data(), wr.uyft.data(), memq_r.data(), memb_r.data(),
                      plq_r.data(), plb_r.data(), dis0_r.data(), dis1_r.data(), gen0_r.data(), gen1_r.data(),
                      red0_r.data(), red1_r.data(), f.spcsig.data(), f.spcdir.data(), f.idcmin.data(),
                      f.idcmax.data(), f.isstop, surf_sc, wr.cft.data(), wr.rft.data(), wr.sft.data(),
                      wr.wft.data(), ws_ft.data(), wr.cfd.data(), wr.wfd.data(), ws_fd.data());
      std::vector<float> disbk1_r(static_cast<size_t>(f.mcgrd), 0.0f);
      qcmref_get_disbk1(disbk1_r.data());

      S.check(sc.name + "_status", st == qcm::kQcmOk);
      S.check_f32(sc.name + "_imatra", imra_p.data(), imra_r.data(), static_cast<int64_t>(nsp));
      S.check_f32(sc.name + "_imatda", imda_p.data(), imda_r.data(), static_cast<int64_t>(nsp));
      S.check_f32(sc.name + "_dissc0", dis0_p.data(), dis0_r.data(), static_cast<int64_t>(dis0_p.size()));
      S.check_f32(sc.name + "_dissc1", dis1_p.data(), dis1_r.data(), static_cast<int64_t>(dis1_p.size()));
      S.check_f32(sc.name + "_genc0", gen0_p.data(), gen0_r.data(), static_cast<int64_t>(gen0_p.size()));
      S.check_f32(sc.name + "_genc1", gen1_p.data(), gen1_r.data(), static_cast<int64_t>(gen1_p.size()));
      S.check_f32(sc.name + "_redc0", red0_p.data(), red0_r.data(), static_cast<int64_t>(red0_p.size()));
      S.check_f32(sc.name + "_redc1", red1_p.data(), red1_r.data(), static_cast<int64_t>(red1_p.size()));
      S.check_f32(sc.name + "_plqcs", plq_p.data(), plq_r.data(), static_cast<int64_t>(plq_p.size()));
      S.check_f32(sc.name + "_plwbrk", plb_p.data(), plb_r.data(), static_cast<int64_t>(plb_p.size()));
      S.check_f32(sc.name + "_memqcm", memq_p.data(), memq_r.data() + pt_off, static_cast<int64_t>(nsp));
      S.check_f32(sc.name + "_memqcb", memb_p.data(), memb_r.data() + pt_off, static_cast<int64_t>(nsp));
      S.check(sc.name + "_disbk1", f2u(disbk1_p) == f2u(disbk1_r[static_cast<size_t>(f.pt.kcgrd[0] - 1)]));
    }

    // Fail-closed guards in qcsource: unsupported ISURF=4, IFRSRF=1, OPTG=5
    QcmFixture fb = make_rich_fixture(0xBAD00001ULL);
    HostWork wb;
    wb.resize(fb.work_sizes());
    qcm::QcmWork wv = wb.view();
    const size_t nsp = static_cast<size_t>(fb.mdc * fb.msc);
    std::vector<float> z(nsp * 8, 0.0f);
    qcm::QcmMats mt;
    mt.imatra = z.data();
    mt.imatda = z.data();
    mt.dissc0 = z.data();
    mt.dissc1 = z.data();
    mt.mdisp = 2;
    mt.genc0 = z.data();
    mt.genc1 = z.data();
    mt.mgenr = 1;
    mt.redc0 = z.data();
    mt.redc1 = z.data();
    mt.mreds = 4;
    float d1 = 0.0f;

    fb.igen = 4;
    fb.isurf = 4;
    int32_t st1 = qcm::qcsource(lane, fb.make_const(), fb.pt, 1, 1, fb.ac2.data(), fb.dep2.data(), fb.ux2.data(),
                                fb.uy2.data(), fb.kwave_full.data(), fb.cgo_full.data(), fb.isstop, fb.idcmin.data(),
                                fb.idcmax.data(), fb.sin, mt, wv, z.data(), z.data(), &d1);
    S.check("qcsource_isurf4_fail_closed", (st1 & qcm::kQcmUnsupportedSurf) != 0);

    fb.isurf = 1;
    fb.ifrsrf = 1;
    int32_t st2 = qcm::qcsource(lane, fb.make_const(), fb.pt, 1, 1, fb.ac2.data(), fb.dep2.data(), fb.ux2.data(),
                                fb.uy2.data(), fb.kwave_full.data(), fb.cgo_full.data(), fb.isstop, fb.idcmin.data(),
                                fb.idcmax.data(), fb.sin, mt, wv, z.data(), z.data(), &d1);
    S.check("qcsource_ifrsrf1_fail_closed", (st2 & qcm::kQcmUnsupportedSurf) != 0);

    fb.igen = 3;
    fb.ifrsrf = 0;
    fb.optg = 5;
    int32_t st3 = qcm::qcsource(lane, fb.make_const(), fb.pt, 1, 1, fb.ac2.data(), fb.dep2.data(), fb.ux2.data(),
                                fb.uy2.data(), fb.kwave_full.data(), fb.cgo_full.data(), fb.isstop, fb.idcmin.data(),
                                fb.idcmax.data(), fb.sin, mt, wv, z.data(), z.data(), &d1);
    S.check("qcsource_optg5_fail_closed", (st3 & qcm::kQcmUnsupportedOptg) != 0);

    // Pass-1 A1 regression: mixed excluded/wet 2x2 depth [-999,5,5,5], EXCFLD=-999, VARWLV=1, IGTYPE(7)=2
    // Must return kQcmUnsupportedIgtype with ZERO output writes in both swqcdft and qcsource.
    {
      QcmFixture fa = make_rich_fixture(0xA1000001ULL);
      fa.ncoz = 2;
      fa.xpsc = {0.0f, 25.0f};
      fa.rebuild_fft_plans();
      fa.pt.xp = 0.0f;
      fa.pt.yp = 0.0f;
      fa.dep2[static_cast<size_t>(fa.pt.kcgrd[0] - 1)] = 5.0f;
      fa.g_depth.igtype = 1;
      fa.g_depth.mxg = 2;
      fa.g_depth.myg = 2;
      fa.g_depth.xpg = 0.0f;
      fa.g_depth.ypg = 0.0f;
      fa.g_depth.cospg = 1.0f;
      fa.g_depth.sinpg = 0.0f;
      fa.g_depth.dxg = 25.0f;
      fa.g_depth.dyg = 25.0f;
      fa.g_depth.excfld = -999.0f;
      fa.g_depth.arr = {-999.0f, 5.0f, 5.0f, 5.0f};
      fa.varwlv = 1;
      fa.g_wlev.igtype = 2;

      HostWork wa;
      wa.resize(fa.work_sizes());
      std::fill(wa.sigft.begin(), wa.sigft.end(), 7.25f);
      std::fill(wa.cgft.begin(), wa.cgft.end(), -8.5f);
      const std::vector<float> sig_exp = wa.sigft, cg_exp = wa.cgft;
      const int32_t st_dft = qcm::swqcdft(lane, fa.make_const(), fa.pt, fa.dep2.data(), fa.kwave_full.data(),
                                          fa.cgo_full.data(), wa.view(), wa.sigft.data(), wa.cgft.data());
      const bool dft_untouched = (diff_f32(wa.sigft.data(), sig_exp.data(), static_cast<int64_t>(sig_exp.size())).count == 0) &&
                                 (diff_f32(wa.cgft.data(), cg_exp.data(), static_cast<int64_t>(cg_exp.size())).count == 0);
      S.check("swqcdft_a1_mixed_exc_igtype_refused_nowrite",
              st_dft == qcm::kQcmUnsupportedIgtype && dft_untouched);

      const size_t nsp_a = static_cast<size_t>(fa.mdc * fa.msc);
      std::vector<float> imra(nsp_a, 3.25f), imda(nsp_a, 4.5f), mq(nsp_a, -1.5f), mb(nsp_a, -2.5f);
      std::vector<float> dis0(nsp_a * 2, 0.5f), dis1(nsp_a * 2, 0.5f), gen0(nsp_a, 0.5f), gen1(nsp_a, 0.5f);
      std::vector<float> red0(nsp_a * 4, 0.5f), red1(nsp_a * 4, 0.5f);
      const std::vector<float> imra_s = imra, imda_s = imda, mq_s = mq, mb_s = mb;
      qcm::QcmMats ma;
      ma.imatra = imra.data();
      ma.imatda = imda.data();
      ma.dissc0 = dis0.data();
      ma.dissc1 = dis1.data();
      ma.mdisp = 2;
      ma.genc0 = gen0.data();
      ma.genc1 = gen1.data();
      ma.mgenr = 1;
      ma.redc0 = red0.data();
      ma.redc1 = red1.data();
      ma.mreds = 4;
      float db1 = 9.75f;
      const int32_t st_src = qcm::qcsource(lane, fa.make_const(), fa.pt, 2, 1, fa.ac2.data(), fa.dep2.data(),
                                           fa.ux2.data(), fa.uy2.data(), fa.kwave_full.data(), fa.cgo_full.data(),
                                           fa.isstop, fa.idcmin.data(), fa.idcmax.data(), fa.sin, ma, wa.view(),
                                           mq.data(), mb.data(), &db1);
      const bool src_untouched = (diff_f32(imra.data(), imra_s.data(), static_cast<int64_t>(nsp_a)).count == 0) &&
                                 (diff_f32(imda.data(), imda_s.data(), static_cast<int64_t>(nsp_a)).count == 0) &&
                                 (diff_f32(mq.data(), mq_s.data(), static_cast<int64_t>(nsp_a)).count == 0) &&
                                 (diff_f32(mb.data(), mb_s.data(), static_cast<int64_t>(nsp_a)).count == 0) &&
                                 (f2u(db1) == f2u(9.75f));
      S.check("qcsource_a1_mixed_exc_igtype_refused_nowrite",
              st_src == qcm::kQcmUnsupportedIgtype && src_untouched);

      // Also verify swqcuft rejects unsupported IGTYPE before writing uxft/uyft
      fa.g_wlev.igtype = 1;
      fa.g_ux.igtype = 2;
      std::fill(wa.uxft.begin(), wa.uxft.end(), 6.25f);
      std::fill(wa.uyft.begin(), wa.uyft.end(), -6.75f);
      const std::vector<float> ux_exp = wa.uxft, uy_exp = wa.uyft;
      const int32_t st_uft = qcm::swqcuft(lane, fa.make_const(), fa.pt, fa.dep2.data(), fa.ux2.data(), fa.uy2.data(),
                                          wa.view(), wa.uxft.data(), wa.uyft.data());
      const bool uft_untouched = (diff_f32(wa.uxft.data(), ux_exp.data(), static_cast<int64_t>(ux_exp.size())).count == 0) &&
                                 (diff_f32(wa.uyft.data(), uy_exp.data(), static_cast<int64_t>(uy_exp.size())).count == 0);
      S.check("swqcuft_a1_igtype2_refused_nowrite",
              st_uft == qcm::kQcmUnsupportedIgtype && uft_untouched);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string json_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
  }

  qcmref_init();

  unsigned long long wit[qcm::kQcmNumWitness + 1] = {};
  swg::WitnessLane lane;
  lane.w = wit;
  lane.barrier_err_slot = qcm::kQcmNumWitness;

  Suite S;
  test_fft(S, lane);
  test_tukey_and_svalqi(S, lane);
  test_swqcinit(S);
  test_point_routines(S, lane);

  // Check witness completeness (all 29 QcmWitness branches hit >= 1) and 0 missing barriers
  int wit_hit = 0;
  for (int i = 0; i < qcm::kQcmNumWitness; ++i) {
    if (wit[i] > 0) ++wit_hit;
    else std::printf("  [WARN] witness %d not hit!\n", i);
  }
  S.check("witness_all_29_branches_hit", wit_hit == qcm::kQcmNumWitness,
          std::to_string(wit_hit) + "/" + std::to_string(qcm::kQcmNumWitness));
  S.check("witness_zero_barrier_errors", wit[qcm::kQcmNumWitness] == 0,
          "barrier_errs=" + std::to_string(wit[qcm::kQcmNumWitness]));

  const bool pass = (S.failed == 0);
  std::printf("test_qcm_cpu: %d/%d PASS (%d FAIL), witnesses %d/%d, barrier_errs %llu -> %s\n",
              S.passed, S.passed + S.failed, S.failed, wit_hit, static_cast<int>(qcm::kQcmNumWitness),
              wit[qcm::kQcmNumWitness], pass ? "PASS" : "FAIL");

  if (!json_path.empty()) {
    std::ofstream jf(json_path);
    jf << "{\n"
       << "  \"passed\": " << S.passed << ",\n"
       << "  \"failed\": " << S.failed << ",\n"
       << "  \"total\": " << (S.passed + S.failed) << ",\n"
       << "  \"witnesses_hit\": " << wit_hit << ",\n"
       << "  \"witnesses_total\": " << static_cast<int>(qcm::kQcmNumWitness) << ",\n"
       << "  \"barrier_errors\": " << wit[qcm::kQcmNumWitness] << ",\n"
       << "  \"verdict\": \"" << (pass ? "PASS" : "FAIL") << "\"\n"
       << "}\n";
  }

  return pass ? 0 : 1;
}
