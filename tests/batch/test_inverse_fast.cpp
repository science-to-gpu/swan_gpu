// lane m2-inverse-fast: FullPhysEngine R2 row gate (release negatives), R4 table epochs (stale-table mutant) and the host-RAM
// accounting of the lazy seeds (src/batch/batch_fullphys.{h,cpp}).
//
//   test_inverse_fast[_val|_prodcap|_archcap|_prodcap_val] [--capsule <swgc>] [--friction-capsule <VARFR swgc>]
//                                                          [--backend cpu|cuda] [--json <out>]
//
// Part 1 (always, ctest; no physics data): synthetic option capsules (rank-0 int32 / logical entries only) through
//   FullPhysEngine::create. The gate runs before anything else is read, so a refusal names the feature gate; an admitted
//   deck fails later (no M1-POS input in the capsule) with another reason. Expectations follow the variant:
//     cap = gpu-validated (strict build of a validated arch) or gpu-implemented (prod / unvalidated arch: _prodcap and
//     _archcap compile src/abi/gate.cpp into this test with SWG_FP_PROFILE_PROD=1 / SWG_VALIDATED_CUDA_ARCHS_OK=0, so the
//     production cap code itself is exercised); a validation variant (_val: hooks provider linked) admits gpu-implemented
//     rows only under SWG_ADMIT=implemented; a release variant ignores SWG_ADMIT.
//   R4 pure: fp_epoch_check(equal) passes, (mismatch) and (0 = never built) fail closed naming both epochs.
// Part 2 (--capsule: a real M1-POS base deck, e.g. the P4 kit's inverse_profiles/FIX-WD-5/capsule.swgc):
//   admission string, strictly increasing table epochs (create, update, refused update unchanged), exact host bytes per slot
//   (one AC2 + 4 ROI columns + boundary rows), executor reuse across solves bit-identical to a fresh executor, an update
//   drops the cached executor (fresh epoch, identical result), and in a _val build the stale-table mutant
//   kFpMutNoExecInval fails the solve closed with "stale table epoch" (every requested slot loses its state).
// Part 3 (--friction-capsule: a VARFR IBOT 2/3 base deck, e.g. a capsule of tests/cases/m3_ibot3_madsen_varfr; lane
//   m3-varcf-b2, canAIry_waves ABI (f) sand vs volcanic reef): FullPhysEngine::update_friction on G = 2 groups — group 0 keeps
//   the deck's own sand/reef FRCOEF field (rewritten through update_friction: same group CRC, new epoch), group 1 gets the
//   swapped field (sand <-> reef). Refused updates (NaN / Inf / shape / range / null) keep every CRC and epoch. One G = 2
//   solve equals two standalone G = 1 solves bit for bit (the deck as is; a fresh engine with the swapped field), the two
//   groups differ, and in a _val build the stale-table mutant kFpMutNoExecInval (update_friction keeps the cached executor)
//   fails the next solve closed with "stale table epoch". The serial SWAN 41.51 parity of the swapped field is the lane's
//   batch_fp_tool proof (a variant deck run by the pinned oracle).
#if defined(SWG_TIF_CAP_PROD)
#undef SWG_FP_PROFILE_PROD
#define SWG_FP_PROFILE_PROD 1
#include "abi/gate.cpp"  // NOLINT: the production cap code compiled under the prod profile (test-only TU)
#elif defined(SWG_TIF_CAP_ARCH)
#undef SWG_VALIDATED_CUDA_ARCHS_OK
#define SWG_VALIDATED_CUDA_ARCHS_OK 0
#include "abi/gate.cpp"  // NOLINT: the production cap code compiled for an unvalidated CUDA arch (test-only TU)
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

#include "abi/gate.h"
#include "abi/swg.h"
#include "batch/batch_fullphys.h"
#include "capsule/capsule.h"
#include "capsule/crc32.h"
#include "point/m1pos_case.h"
#include "sched/sched.h"

namespace {

int g_fail = 0, g_pass = 0;
void check(bool ok, const std::string& what) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}
bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

#if defined(SWG_TIF_VAL)
constexpr bool kVal = true;
#else
constexpr bool kVal = false;
#endif
#if defined(SWG_TIF_CAP_PROD) || defined(SWG_TIF_CAP_ARCH) || (defined(SWG_FP_PROFILE_PROD) && SWG_FP_PROFILE_PROD) || \
    !SWG_VALIDATED_CUDA_ARCHS_OK
constexpr bool kCapped = true;
#else
constexpr bool kCapped = false;
#endif

std::string write_opts_capsule(const std::string& dir, const std::string& name, const std::map<std::string, int32_t>& iopt,
                               const std::map<std::string, int32_t>& lopt) {
  const std::string path = dir + "/" + name + ".swgc";
  swg::FileSink sink(path);
  swg::CapsuleWriter w(sink);
  std::string err;
  bool ok = sink.ok() && w.begin();
  for (const auto& kv : iopt) {
    swg::EntryMeta m;
    m.name = kv.first;
    m.klass = SWG_CASE;
    m.dtype = SWG_I32;
    ok = ok && w.put(m, &kv.second, &err);
  }
  for (const auto& kv : lopt) {
    swg::EntryMeta m;
    m.name = kv.first;
    m.klass = SWG_CASE;
    m.dtype = SWG_LOGICAL;
    ok = ok && w.put(m, &kv.second, &err);
  }
  ok = ok && w.finish() && sink.close();
  if (!ok) {
    std::fprintf(stderr, "cannot write %s: %s\n", path.c_str(), err.c_str());
    std::exit(2);
  }
  return path;
}

// Complete synthetic NSTATC=1 ITERMX=1 BSBT full-physics capsule (every individual row gpu-validated, ICOND=0, VARWLV=0,
// matching SWAN's nonstationary default): critic Pass-1 A1 release-negative probe for FullPhysEngine::create!
std::string write_full_nstat_bsbt_capsule(const std::string& dir, const std::string& name) {
  const std::string path = dir + "/" + name + ".swgc";
  swg::FileSink sink(path);
  swg::CapsuleWriter w(sink);
  std::string err;
  bool ok = sink.ok() && w.begin();
  auto put_i = [&](const char* k, int32_t v) {
    swg::EntryMeta m; m.name = k; m.klass = SWG_CASE; m.dtype = SWG_I32;
    ok = ok && w.put(m, &v, &err);
  };
  auto put_l = [&](const char* k, int32_t v) {
    swg::EntryMeta m; m.name = k; m.klass = SWG_CASE; m.dtype = SWG_LOGICAL;
    ok = ok && w.put(m, &v, &err);
  };
  auto put_f = [&](const char* k, float v) {
    swg::EntryMeta m; m.name = k; m.klass = SWG_CASE; m.dtype = SWG_F32;
    ok = ok && w.put(m, &v, &err);
  };
  auto put_d = [&](const char* k, double v) {
    swg::EntryMeta m; m.name = k; m.klass = SWG_STEP; m.dtype = SWG_F64;
    ok = ok && w.put(m, &v, &err);
  };
  auto put_arr = [&](const char* k, int32_t cls, int32_t dt, std::initializer_list<int64_t> sh, const void* p) {
    swg::EntryMeta m; m.name = k; m.klass = cls; m.dtype = dt; m.rank = static_cast<int32_t>(sh.size());
    size_t i = 0; for (int64_t d : sh) { m.shape[i] = d; m.lbound[i] = 1; ++i; }
    ok = ok && w.put(m, p, &err);
  };
  const int32_t mxc = 6, myc = 5, mdc = 36, msc = 12, mcmvar = 60;
  std::vector<int32_t> kgrpnt(static_cast<size_t>(mxc * myc), 1);
  std::vector<float> xc(static_cast<size_t>(mxc * myc)), yc(static_cast<size_t>(mxc * myc));
  int32_t k = 1;
  for (int32_t iy = 0; iy < myc; ++iy)
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const size_t idx = static_cast<size_t>(ix + iy * mxc);
      kgrpnt[idx] = ++k;
      xc[idx] = static_cast<float>(ix) * 200.f;
      yc[idx] = static_cast<float>(iy) * 200.f;
    }
  const int32_t mcgrd = k;
  const float pi = 3.14159265f, fr = 1.1f, ddir = 2.f * pi / static_cast<float>(mdc);
  std::vector<float> spcsig(static_cast<size_t>(msc)), sigpow(static_cast<size_t>(6 * msc));
  for (int32_t is = 0; is < msc; ++is) {
    const float s = 0.25f * std::pow(fr, static_cast<float>(is));
    spcsig[static_cast<size_t>(is)] = s;
    for (int32_t p = 0; p < 6; ++p) sigpow[static_cast<size_t>(p * msc + is)] = std::pow(s, static_cast<float>(p + 1));
  }
  std::vector<float> spcdir(static_cast<size_t>(6 * mdc), 0.f);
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
  const int32_t jdp1 = 2, jdp2 = 5, jdp3 = 7, jbotlv = 8, jubot = 3, jqb = 4, jdhs = 6, jdtm = 20, jhs = 26, jursel = 27, jbiph = 29;
  std::vector<float> compda(static_cast<size_t>(mcgrd * mcmvar), 0.f);
  for (int32_t i = 1; i < mcgrd; ++i) {
    compda[static_cast<size_t>((jdp1 - 1) * mcgrd + i)] = 15.f;
    compda[static_cast<size_t>((jdp2 - 1) * mcgrd + i)] = 15.f;
    compda[static_cast<size_t>((jdp3 - 1) * mcgrd + i)] = 15.f;
    compda[static_cast<size_t>((jbotlv - 1) * mcgrd + i)] = 15.f;
  }
  std::vector<float> ac2(static_cast<size_t>(mcgrd * mdc * msc), 0.f);
  std::vector<float> pn(40, 0.f);
  pn[0] = 0.02f; pn[1] = 0.02f; pn[2] = 0.02f; pn[3] = 98.f; pn[19] = 0.1f; pn[20] = 1.f; pn[27] = 1.f; pn[31] = 1.f;
  std::vector<float> pw(10, 0.f);
  pw[0] = 4.f; pw[3] = 1.f / 3.f; pw[4] = 0.25f; pw[5] = 0.2f; pw[6] = 1.f / 3.f; pw[7] = 0.5f;
  std::vector<float> pbot = {0.f, 0.f, 0.038f}, psurf = {1.f, 0.73f};
  std::vector<float> pwind(40, 0.f);
  pwind[0] = 188.f; pwind[1] = 0.59f; pwind[2] = 0.12f; pwind[3] = 250.f; pwind[4] = 0.0023f; pwind[5] = -0.2233f;
  pwind[8] = 0.5f; pwind[9] = -0.56f; pwind[10] = 0.0035f; pwind[11] = 0.0012f; pwind[12] = 0.0001f;
  std::vector<float> pwcap(15, 0.f);
  pwcap[0] = 5.e-5f; pwcap[11] = 1.75e-3f;
  std::vector<float> pquad = {0.25f, 3.e7f, 5.5f, 0.8333333f, -1.25f};
  std::vector<float> ptriad = {0.1f, 2.2f, 10.f, 0.2f, 0.01f, 0.f, 0.f, -1.f, 0.f, 1.f};
  int32_t sw_ix1[4], sw_ix2[4], sw_iy1[4], sw_iy2[4], sw_ksx[4], sw_ksy[4], sw_iystep[4];
  for (int s = 0; s < 4; ++s) {
    const auto b = swg::sched::serial_sweep_bounds(mxc, myc, false, false, s + 1);
    sw_ix1[s] = b.ix1; sw_ix2[s] = b.ix2; sw_iy1[s] = b.iy1; sw_iy2[s] = b.iy2;
    sw_ksx[s] = b.ksx; sw_ksy[s] = b.ksy; sw_iystep[s] = b.iystep;
  }
  put_i("OPTG", 1); put_i("MXC", mxc); put_i("MYC", myc); put_i("MCGRD", mcgrd);
  put_i("MDC", mdc); put_i("MSC", msc); put_i("MCMVAR", mcmvar);
  put_l("ONED", 0); put_i("KREPTX", 0); put_i("KSPHER", 0); put_l("PARLL", 0); put_i("NPROC", 1);
  put_i("PROPSC", 1); put_i("PROPFL", 0); put_i("NSTATC", 1); put_i("ITERMX", 1);
  put_i("ICOND", 0); put_i("IGEN", 3); put_i("IWIND", 5); put_i("IWCAP", 7); put_i("IQUAD", 2);
  put_i("ITRIAD", 5); put_i("IBOT", 1); put_i("ISURF", 1); put_i("ICUR", 0); put_l("LSETUP", 0);
  put_i("IDIFFR", 0); put_i("NUMOBS", 0); put_i("IVEG", 0); put_i("IMUD", 0); put_i("IICE", 0);
  put_i("ITURBV", 0); put_i("IBRAG", 0); put_i("IQCM", 0); put_l("LSRFB", 0); put_i("IREFR", 1);
  put_i("ITFRE", 1); put_l("DYNDEP", 0); put_l("ACUPDA", 1); put_l("BRESCL", 1); put_l("LADDS", 0);
  put_l("FULCIR", 1); put_l("CSETUP", 1); put_i("NPTST", 0); put_i("ITEST", 1); put_i("IT", 1);
  put_i("MTC", 1); put_i("OUTREQ.QB", 0); put_i("IBIPH", 1); put_i("ITRACE", 0);
  put_i("JDP1", jdp1); put_i("JDP2", jdp2); put_i("JDP3", jdp3); put_i("JBOTLV", jbotlv);
  put_i("JHS", jhs); put_i("JUBOT", jubot); put_i("JPBOT", 1); put_i("JQB", jqb);
  put_i("JURSEL", jursel); put_i("JBIPH", jbiph); put_i("JDHS", jdhs); put_i("JDTM", jdtm);
  put_i("IDRAG", 1); put_i("IWCCUR", 0); put_l("VARWI", 0); put_l("VARWLV", 0);
  put_i("IFRSRF", 0); put_i("IDISRF", 0); put_l("VARFR", 0); put_i("JWX2", 1); put_i("JWY2", 1); put_i("JAICE2", 1);
  const char* const* tnames = swg::m1pos_target_names();
  for (int i = 0; i < swg::kM1NumTargets; ++i) put_i(tnames[i], 1);
  put_f("DEPMIN", 0.05f); put_f("DDIR", ddir); put_f("FRINTF", std::log(fr)); put_f("GRAV", 9.81f);
  put_f("PI", pi); put_f("RHO", 1025.f); put_f("DNORTH", 90.f); put_f("U10", 12.f); put_f("WDIC", 0.15f);
  put_f("ALPC", 0.f); put_f("FRINTH", std::sqrt(fr) - 1.f / std::sqrt(fr)); put_f("REARTH", 6366197.7f);
  put_f("CDCAP", 99999.f); put_f("XOFFS", 0.f); put_f("YOFFS", 0.f); put_f("WAVAGE", 0.f);
  put_l("TCOLL", 1); put_i("MSC4D", msc * (msc - 1) / 2); put_i("NBSPEC", 0); put_l("BNAUT", 0);
  put_i("NBGRPT", 0);
  put_d("RDTIM", 1.0 / 60.0);
  put_arr("KGRPNT", SWG_CASE, SWG_I32, {mxc, myc}, kgrpnt.data());
  put_arr("XCGRID", SWG_CASE, SWG_F32, {mxc, myc}, xc.data());
  put_arr("YCGRID", SWG_CASE, SWG_F32, {mxc, myc}, yc.data());
  put_arr("SPCSIG", SWG_CASE, SWG_F32, {msc}, spcsig.data());
  put_arr("SPCDIR", SWG_CASE, SWG_F32, {mdc, 6}, spcdir.data());
  put_arr("SIGPOW", SWG_CASE, SWG_F32, {msc, 6}, sigpow.data());
  put_arr("COMPDA", SWG_STATE, SWG_F32, {mcgrd, mcmvar}, compda.data());
  put_arr("AC2", SWG_STATE, SWG_F32, {mdc, msc, mcgrd}, ac2.data());
  put_arr("PNUMS", SWG_CASE, SWG_F32, {40}, pn.data());
  put_arr("PWTAIL", SWG_CASE, SWG_F32, {10}, pw.data());
  put_arr("PBOT", SWG_CASE, SWG_F32, {3}, pbot.data());
  put_arr("PSURF", SWG_CASE, SWG_F32, {2}, psurf.data());
  put_arr("PWIND", SWG_CASE, SWG_F32, {40}, pwind.data());
  put_arr("PWCAP", SWG_CASE, SWG_F32, {15}, pwcap.data());
  put_arr("PQUAD", SWG_CASE, SWG_F32, {5}, pquad.data());
  put_arr("PTRIAD", SWG_CASE, SWG_F32, {10}, ptriad.data());
  put_i("SWEEP.COUNT", 4);
  put_arr("SWEEP.IX1", SWG_CASE, SWG_I32, {4}, sw_ix1);
  put_arr("SWEEP.IX2", SWG_CASE, SWG_I32, {4}, sw_ix2);
  put_arr("SWEEP.IY1", SWG_CASE, SWG_I32, {4}, sw_iy1);
  put_arr("SWEEP.IY2", SWG_CASE, SWG_I32, {4}, sw_iy2);
  put_arr("SWEEP.KSX", SWG_CASE, SWG_I32, {4}, sw_ksx);
  put_arr("SWEEP.KSY", SWG_CASE, SWG_I32, {4}, sw_ksy);
  put_arr("SWEEP.IYSTEP", SWG_CASE, SWG_I32, {4}, sw_iystep);
  ok = ok && w.finish() && sink.close();
  if (!ok) {
    std::fprintf(stderr, "cannot write %s: %s\n", path.c_str(), err.c_str());
    std::exit(2);
  }
  return path;
}

// a deck whose every reachable row is in the gpu-validated table (strict sm_61 promotion, L0243)
std::map<std::string, int32_t> validated_opts() {
  return {{"ICOND", 0}, {"OPTG", 1},  {"ONED", 0},  {"KREPTX", 0}, {"KSPHER", 0}, {"NSTATC", 0}, {"PROPSC", 2},
          {"IWIND", 5}, {"IWCAP", 7}, {"IQUAD", 2}, {"ITRIAD", 1}, {"ISURF", 1},  {"IBOT", 1}};
}

std::string try_create(const std::string& path) {
  swg::batch::FullPhysEngine e;
  swg::batch::FpConfig cfg;
  std::string err;
  const bool ok = e.create(path, cfg, &err);
  return ok ? std::string("CREATED") : err;
}

void part1(const std::string& dir) {
  const bool cap_ok = swg::validated_cap() == (kCapped ? swg::FeatureStatus::GpuImplemented : swg::FeatureStatus::GpuValidated);
  check(cap_ok, std::string("validated_cap() of this variant is ") + swg::feature_status_name(swg::validated_cap()));
  const std::map<std::string, int32_t> lv = {{"VARWLV", 0}};
  for (const char* admit : {"", "implemented"}) {
    if (*admit) setenv("SWG_ADMIT", admit, 1);
    else unsetenv("SWG_ADMIT");
    const bool lane = kVal && *admit;  // only a validation target honours SWG_ADMIT=implemented
    const std::string tag = std::string(" [SWG_ADMIT=") + admit + "]";
    // (a) every row gpu-validated in the table: admitted unless the build caps validated rows (prod / unvalidated arch)
    {
      const std::string r = try_create(write_opts_capsule(dir, "validated", validated_opts(), lv));
      const bool want_refuse = kCapped && !lane;
      check(want_refuse == has(r, "feature gate"), "validated rows" + tag + ": " + r);
      if (!want_refuse) check(r != "CREATED" && !r.empty(), "validated rows pass the gate, then fail on the missing input" + tag + ": " + r);
    }
    // (a2) lane m3-stage1-seal (D-38-B1 promoted L0302): IBOT=2 Collins, IBOT=3 Madsen, VARFR=1 are gpu-validated on
    //      strict sm_61 (pass the row gate in release strict, still capped & refused on prod / unvalidated arch unless
    //      _val + SWG_ADMIT=implemented!)
    for (const auto& kv : std::vector<std::pair<std::string, int32_t>>{{"IBOT", 2}, {"IBOT", 3}, {"VARFR", 1}}) {
      auto o = validated_opts();
      auto l2 = lv;
      if (kv.first == "VARFR") {
        o["IBOT"] = 3;
        l2["VARFR"] = 1;  // logical option
      } else {
        o[kv.first] = kv.second;
      }
      const std::string r = try_create(write_opts_capsule(dir, "promo_" + kv.first + "_" + std::to_string(kv.second), o, l2));
      const bool want_refuse = kCapped && !lane;
      check(want_refuse == has(r, "feature gate") && r != "CREATED",
            "promoted row " + kv.first + "=" + std::to_string(kv.second) + tag + ": " + r);
    }
    // (b) v2.3.0 promoted rows (SP-B: PROPSC=3, ICOND=4, DYNDEP=1 + ITFRE=1; S2: NUMOBS=1, IDIFFR=1):
    //     pass the row gate in uncapped strict release builds (then fail cleanly on ICOND!=0 / missing capsule inputs /
    //     stationary-only FullPhysEngine checks — never CREATED); still capped & refused at the feature gate on
    //     prod / unvalidated arch unless _val + SWG_ADMIT=implemented!
    for (const auto& kv : std::vector<std::pair<std::string, int32_t>>{
             {"PROPSC", 3}, {"ICOND", 4}, {"DYNDEP", 1}, {"NUMOBS", 1}, {"IDIFFR", 1}}) {
      auto o = validated_opts();
      auto l2 = lv;
      if (kv.first == "DYNDEP") {
        l2["DYNDEP"] = 1;  // logical option
        o["ITFRE"] = 1;
      } else {
        o[kv.first] = kv.second;
      }
      const std::string r = try_create(write_opts_capsule(dir, "promo23_" + kv.first, o, l2));
      const bool want_refuse = kCapped && !lane;
      check(want_refuse == has(r, "feature gate") && r != "CREATED",
            "v2.3.0 promoted row " + kv.first + "=" + std::to_string(kv.second) + tag + ": " + r);
    }
    // (b1) lane stage2-s2-session-glue (M-S2G): Stage-2 structured rows are gpu-implemented (Merge #58 executor via the
    //      hosted S2Session): a release target refuses them at the gate; a validation target under SWG_ADMIT=implemented
    //      passes the gate and is refused afterwards by the inverse engine's own input / slice checks (never CREATED)
    for (const auto& kv : std::vector<std::pair<std::string, int32_t>>{{"IBOT", 4}, {"ICUR", 1}, {"OPTG", 3}, {"IWIND", 4}}) {
      auto o = validated_opts();
      o[kv.first] = kv.second;
      const std::string r = try_create(write_opts_capsule(dir, "s2row_" + kv.first, o, lv));
      const bool want_refuse = !lane;
      check(want_refuse == has(r, "feature gate") && r != "CREATED",
            "gpu-implemented Stage-2 row " + kv.first + "=" + std::to_string(kv.second) + tag + ": " + r);
    }
    // (b2) unvalidated rows (cpu-only in the table): refused by every build, SWG_ADMIT or not
    for (const auto& kv : std::vector<std::pair<std::string, int32_t>>{{"KSPHER", 2}}) {
      auto o = validated_opts();
      o[kv.first] = kv.second;
      const std::string r = try_create(write_opts_capsule(dir, "row_" + kv.first, o, lv));
      check(has(r, "feature gate"), "unvalidated row " + kv.first + "=" + std::to_string(kv.second) + tag + ": " + r);
    }
    // (c) structural blockers: distributed host, slot 1 not +0, no OPTG
    {
      auto o = validated_opts();
      o["PARLL"] = 1;
      check(has(try_create(write_opts_capsule(dir, "parll", o, lv)), "feature gate"), "PARLL blocker" + tag);
      auto o2 = validated_opts();
      o2.erase("OPTG");
      check(has(try_create(write_opts_capsule(dir, "nooptg", o2, lv)), "feature gate"), "missing OPTG blocker" + tag);
    }
    // (d) the gate runs before anything else is read: a warm-start deck with an unvalidated row names the gate
    {
      auto o = validated_opts();
      o["ICOND"] = 4;
      o["KSPHER"] = 2;  // still cpu-only (IBOT=4 is a gpu-implemented Stage-2 row since M-S2G)
      check(has(try_create(write_opts_capsule(dir, "first", o, lv)), "feature gate"), "gate before ICOND" + tag);
    }
    // (e) v2.3.0 FullPhysEngine stationary guard: COMPLETE NSTATC=1 ITERMX=1 BSBT full-physics capsule (every
    //     individual row is gpu-validated in strict builds, ICOND=0, VARWLV=0). FullPhysEngine is ADR-0005's stationary
    //     inverse engine (spec.ac1=false, JDP1=JDP2=BOTLEV+WLEV) and MUST refuse NSTATC!=0 fail-closed in EVERY build
    //     (capped builds without lane at feature gate; uncapped builds / lane at FullPhysEngine::create).
    {
      const std::string spb_cap = write_full_nstat_bsbt_capsule(dir, "spb_nstat_itermx1");
      swg::batch::FullPhysEngine e;
      swg::batch::FpConfig cfg;
      std::string err;
      const bool ok = e.create(spb_cap, cfg, &err);
      check(!ok, "SP-B NSTATC=1 ITERMX=1 BSBT must be refused by FullPhysEngine" + tag + (ok ? " (CREATED!)" : ": " + err));
      if (kCapped && !lane)
        check(has(err, "feature gate"), "SP-B capped release refuses at feature gate" + tag + ": " + err);
      else
        check(has(err, "stationary base decks only"), "FullPhysEngine refuses nonstationary base deck" + tag + ": " + err);
    }
  }
  unsetenv("SWG_ADMIT");
  // R4 pure: epoch check
  std::string e;
  check(swg::batch::fp_epoch_check(7, 7, &e), "equal epochs pass");
  e.clear();
  check(!swg::batch::fp_epoch_check(6, 7, &e) && has(e, "stale table epoch") && has(e, "epoch 6") && has(e, "epoch 7"),
        "mismatched epoch fails closed: " + e);
  e.clear();
  check(!swg::batch::fp_epoch_check(0, 0, &e) && has(e, "stale table epoch"), "epoch 0 (never built) fails closed");
  check(swg::batch::fp_default_mapping("cpu", "levels", 16).empty(), "cpu default mapping is empty");
  check(swg::batch::fp_default_mapping("cuda", "levels", 16) == "warp" && swg::batch::fp_default_mapping("cuda", "queue", 4) == "warp",
        "cuda default mapping: warp from 4 cases");
  check(swg::batch::fp_default_mapping("cuda", "levels", 1) == "cta" && swg::batch::fp_default_mapping("cuda", "levels", 3) == "cta",
        "cuda default mapping: cta below 4 cases");
}

std::string ac2_crc(const swg::batch::FullPhysEngine& e, int32_t s) {
  int64_t n = 0;
  const float* p = e.state_view(s, &n);
  if (!p) return "none";
  return std::to_string(swg::crc32_update(0, p, static_cast<size_t>(n) * 4)) + "/" + std::to_string(n);
}

void part2(const std::string& capsule, const std::string& backend, std::string* json) {
  using namespace swg::batch;
  std::string err;
  FpConfig cfg;
  cfg.backend = backend;
  cfg.capacity = 4;
  cfg.ngroups = 2;
  cfg.slot_group = {0, 0, 1, 1};
  FullPhysEngine e;
  if (!e.create(capsule, cfg, &err)) {
    check(false, "create real capsule: " + err);
    return;
  }
  check(e.admission() == (kVal && getenv("SWG_ADMIT") && std::string(getenv("SWG_ADMIT")) == "implemented" ? "gpu-implemented" : "gpu-validated"),
        "admission " + e.admission());
  // R4 epochs: strictly increasing, one per build
  const uint64_t e0 = e.table_epoch(0), e1 = e.table_epoch(1);
  check(e0 >= 1 && e1 > e0, "create epochs " + std::to_string(e0) + " < " + std::to_string(e1));
  // host bytes: exact accounting, < 1/2 of the old 3 x AC2 per slot
  const uint64_t np = static_cast<uint64_t>(e.mcgrd()), nb = static_cast<uint64_t>(e.nbins());
  const uint64_t want = 4 * (np * nb + 4 * np + static_cast<uint64_t>(e.nbnd()) * nb);
  check(e.host_bytes_per_slot() == want, "host_bytes_per_slot " + std::to_string(e.host_bytes_per_slot()) + " == " + std::to_string(want));
  check(2 * e.host_bytes_per_slot() <= 3 * 4 * np * nb, "host bytes per slot cut >= 2x vs 3 x AC2");
  // a refused update (NaN BOTLEV) leaves the epoch unchanged
  std::vector<float> bot;
  check(FullPhysEngine::capsule_botlev(capsule, &bot, &err), "capsule BOTLEV");
  std::vector<float> badbot = bot;
  badbot[1] = std::nanf("");
  check(!e.update_bathymetry(1, badbot.data(), static_cast<int64_t>(badbot.size()), 0.f, &err) && e.table_epoch(1) == e1,
        "refused update keeps epoch");
  // solve A: slots 0,1 (group 0) cold
  FpReceipt r[2];
  const int32_t sl[2] = {0, 1};
  auto arm_solve = [&](const char* what) {
    bool ok = e.init(0, kFpInitCold, -1, &err) && e.init(1, kFpInitCold, -1, &err);
    ok = ok && e.solve(sl, 2, r, &err);
    if (!ok) std::fprintf(stderr, "%s: %s\n", what, err.c_str());
    return ok;
  };
  check(arm_solve("solve A"), "solve A");
  const std::string a0 = ac2_crc(e, 0), a1 = ac2_crc(e, 1);
  check(a0 == a1 && a0 != "none", "two identical cold slots identical");
  const int64_t reuse0 = e.executor_reuses();
  // solve B: same (group, icond, ncase): the cached executor is reused, bit-identical
  check(arm_solve("solve B"), "solve B (reuse)");
  check(e.executor_reuses() == reuse0 + 1, "executor reused");
  check(ac2_crc(e, 0) == a0, "reused executor bit-identical");
  // update group 0 to the SAME bathymetry: a new epoch, the cached executor dropped (fresh build, identical result)
  check(e.update_bathymetry(0, nullptr, 0, 0.f, &err), "update g0 keep: " + err);
  check(e.table_epoch(0) > e1, "update epoch strictly increasing");
  const int64_t reuse1 = e.executor_reuses();
  check(arm_solve("solve C"), "solve C (after update)");
  check(e.executor_reuses() == reuse1, "no reuse across an update");
  check(ac2_crc(e, 0) == a0, "post-update cold solve identical");
  // WARM from the slot's own snapshot (lazy seed, assembled at upload): solved, finite, distinct from the cold state
  check(e.init(0, kFpInitWarm, -1, &err) && e.solve(sl, 1, r, &err) && e.has_state(0), "warm self solve: " + err);
  *json += "\"ac2_crc\":\"" + a0 + "\",\"epochs\":[" + std::to_string(e0) + "," + std::to_string(e1) + "," + std::to_string(e.table_epoch(0)) +
           "],\"host_bytes_per_slot\":" + std::to_string(e.host_bytes_per_slot()) + ",\"reuses\":" + std::to_string(e.executor_reuses());
  // R4 stale-table mutant (validation objects only): the update keeps the cached executor; the epoch check must refuse
  if (fp_mutants_compiled()) {
    FpConfig mc = cfg;
    mc.mutant = kFpMutNoExecInval;
    FullPhysEngine m;
    check(m.create(capsule, mc, &err), "mutant create: " + err);
    bool ok = m.init(0, kFpInitCold, -1, &err) && m.init(1, kFpInitCold, -1, &err) && m.solve(sl, 2, r, &err);
    check(ok, "mutant solve 1: " + err);
    check(m.update_bathymetry(0, nullptr, 0, 0.f, &err), "mutant update: " + err);
    err.clear();
    ok = m.init(0, kFpInitCold, -1, &err) && m.init(1, kFpInitCold, -1, &err);
    const bool solved = ok && m.solve(sl, 2, r, &err);
    check(!solved && has(err, "stale table epoch"), "stale-table mutant fails closed: " + err);
    check(!m.has_state(0) && !m.has_state(1) && r[0].status == kFpFailed && r[1].status == kFpFailed, "mutant: slots lost their state");
    // the next solve rebuilds (the failed executor is dropped) and equals the reference
    ok = m.init(0, kFpInitCold, -1, &err) && m.init(1, kFpInitCold, -1, &err) && m.solve(sl, 2, r, &err);
    check(ok && ac2_crc(m, 0) == a0, "after the refusal a fresh executor solves identically: " + err);
    *json += ",\"mutant_err\":\"stale table epoch\"";
  }
}

void part3(const std::string& capsule, const std::string& backend, std::string* json) {
  using namespace swg::batch;
  std::string err;
  FpConfig cfg;
  cfg.backend = backend;
  cfg.capacity = 2;
  cfg.ngroups = 2;
  cfg.slot_group = {0, 1};
  FullPhysEngine e;
  // the friction rows are gpu-implemented: only a validation target under SWG_ADMIT=implemented admits the deck; a release
  // target (and a validation target without SWG_ADMIT) must refuse it at the feature gate (release-negative)
  const bool lane = kVal && getenv("SWG_ADMIT") && std::string(getenv("SWG_ADMIT")) == "implemented";
  const bool created = e.create(capsule, cfg, &err);
  *json += ",\"friction_release_refused\":" + std::string(!created && has(err, "feature gate") ? "true" : "false");
  if (!lane) {
    check(!created && has(err, "feature gate") && has(err, "gpu-implemented"), "VARFR deck refused at the feature gate (release): " + err);
    return;
  }
  if (!created) {
    check(false, "create VARFR capsule: " + err);
    return;
  }
  check(e.admission() == "gpu-implemented", "VARFR deck admission " + e.admission());
  check(e.has_friction_plane(), "VARFR deck has the FRCOEF plane");
  std::vector<float> base, swapped;
  check(FullPhysEngine::capsule_frcoef(capsule, &base, &err), "capsule FRCOEF: " + err);
  if (base.size() != static_cast<size_t>(e.mcgrd())) return;
  float lo = 1e30f, hi = 0.f;
  for (size_t k = 1; k < base.size(); ++k)
    if (base[k] != 0.f) {
      lo = std::min(lo, base[k]);
      hi = std::max(hi, base[k]);
    }
  swapped = base;
  int64_t nswap = 0;
  for (size_t k = 1; k < swapped.size(); ++k) {
    if (swapped[k] == lo) { swapped[k] = hi; ++nswap; }
    else if (swapped[k] == hi) { swapped[k] = lo; ++nswap; }
  }
  check(lo < hi && nswap > 0, "sand/reef field has two classes (" + std::to_string(nswap) + " points swapped)");
  const int64_t n = static_cast<int64_t>(base.size());
  // refused updates: every CRC and epoch unchanged
  const uint64_t e1 = e.table_epoch(1);
  const uint32_t c0 = e.group_crc(0), c1 = e.group_crc(1);
  {
    std::vector<float> bad = swapped;
    bad[bad.size() / 2] = std::nanf("");
    std::string w;
    bool r = !e.update_friction(1, bad.data(), n, &w);
    bad = swapped;
    bad.back() = INFINITY;
    r = r && !e.update_friction(1, bad.data(), n, &w);
    r = r && !e.update_friction(1, swapped.data(), n - 1, &w) && !e.update_friction(2, swapped.data(), n, &w) &&
        !e.update_friction(1, nullptr, n, &w);
    check(r && e.table_epoch(1) == e1 && e.group_crc(1) == c1 && e.group_crc(0) == c0, "refused friction updates change nothing");
  }
  check(e.update_friction(1, swapped.data(), n, &err), "update_friction g1 (reef <-> sand): " + err);
  check(e.table_epoch(1) > e1 && e.group_crc(1) != c1, "g1: new epoch and new tables");
  const uint64_t e0 = e.table_epoch(0);
  check(e.update_friction(0, base.data(), n, &err), "update_friction g0 (own field): " + err);
  check(e.table_epoch(0) > e0 && e.group_crc(0) == c0, "g0: same field -> new epoch, identical group CRC");
  FpReceipt r[2];
  const int32_t sl[2] = {0, 1};
  bool ok = e.init(0, kFpInitCold, -1, &err) && e.init(1, kFpInitCold, -1, &err) && e.solve(sl, 2, r, &err);
  check(ok, "G=2 sand-vs-reef solve: " + err);
  const std::string a0 = ac2_crc(e, 0), a1 = ac2_crc(e, 1);
  check(a0 != "none" && a1 != "none" && a0 != a1, "the two friction groups differ");
  // standalone references (G = 1): the deck as is, and a fresh engine with the swapped field
  auto standalone = [&](const std::vector<float>* field) {
    FpConfig sc = cfg;
    sc.capacity = 1;
    sc.ngroups = 1;
    sc.slot_group = {0};
    FullPhysEngine s;
    std::string w;
    FpReceipt rr[1];
    const int32_t s0[1] = {0};
    bool k = s.create(capsule, sc, &w);
    if (k && field) k = s.update_friction(0, field->data(), n, &w);
    k = k && s.init(0, kFpInitCold, -1, &w) && s.solve(s0, 1, rr, &w);
    if (!k) std::fprintf(stderr, "standalone: %s\n", w.c_str());
    return k ? ac2_crc(s, 0) : std::string("failed");
  };
  check(standalone(nullptr) == a0, "G=2 group 0 == standalone deck solve bitwise");
  check(standalone(&swapped) == a1, "G=2 group 1 == standalone swapped-field solve bitwise");
  *json += ",\"friction\":{\"swapped\":" + std::to_string(nswap) + ",\"ac2_g0\":\"" + a0 + "\",\"ac2_g1\":\"" + a1 +
           "\",\"iter_g0\":" + std::to_string(r[0].iterations) + ",\"iter_g1\":" + std::to_string(r[1].iterations);
  if (fp_mutants_compiled()) {
    FpConfig mc = cfg;
    mc.mutant = kFpMutNoExecInval;
    FullPhysEngine m;
    check(m.create(capsule, mc, &err), "mutant create: " + err);
    const int32_t s0[1] = {0};
    ok = m.init(0, kFpInitCold, -1, &err) && m.solve(s0, 1, r, &err);
    check(ok, "mutant solve 1: " + err);
    check(m.update_friction(0, swapped.data(), n, &err), "mutant update_friction: " + err);
    err.clear();
    const bool solved = m.init(0, kFpInitCold, -1, &err) && m.solve(s0, 1, r, &err);
    check(!solved && has(err, "stale table epoch") && !m.has_state(0) && r[0].status == kFpFailed,
          "stale-table mutant (update_friction) fails closed: " + err);
    ok = m.init(0, kFpInitCold, -1, &err) && m.solve(s0, 1, r, &err);
    check(ok && ac2_crc(m, 0) == a1, "after the refusal a fresh executor solves the swapped field identically: " + err);
    *json += ",\"mutant_err\":\"stale table epoch\"";
  }
  *json += "}";
}

}  // namespace

int main(int argc, char** argv) {
  std::string capsule, fcapsule, backend = "cpu", jpath;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--capsule" && i + 1 < argc) capsule = argv[++i];
    else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
    else if (a == "--friction-capsule" && i + 1 < argc) fcapsule = argv[++i];
    else if (a == "--json" && i + 1 < argc) jpath = argv[++i];
    else {
      std::fprintf(stderr, "usage: %s [--capsule <swgc>] [--friction-capsule <swgc>] [--backend cpu|cuda] [--json <out>]\n", argv[0]);
      return 2;
    }
  }
  const char* admit0 = getenv("SWG_ADMIT");
  const std::string admit_env = admit0 ? admit0 : "";
  char tmpl[] = "/tmp/swg_tif_XXXXXX";
  const char* dir = mkdtemp(tmpl);
  if (!dir) return 2;
  part1(dir);
  for (const char* n : {"validated", "row_IBOT", "row_ICUR", "row_OPTG", "row_IWIND", "impl_IBOT", "impl_VARFR",
                        "promo_IBOT_2", "promo_IBOT_3", "promo_VARFR_1", "promo23_PROPSC", "promo23_ICOND",
                        "promo23_DYNDEP", "promo23_NUMOBS", "promo23_IDIFFR", "s2row_IBOT", "s2row_ICUR",
                        "s2row_OPTG", "s2row_IWIND", "row_KSPHER", "spb_nstat_itermx1", "parll", "nooptg", "first"})
    std::remove((std::string(dir) + "/" + n + ".swgc").c_str());
  rmdir(dir);
  if (!admit_env.empty()) setenv("SWG_ADMIT", admit_env.c_str(), 1);  // part 1 cleared it; parts 2/3 see the caller's value
  std::string json = "{\"variant_val\":" + std::string(kVal ? "true" : "false") + ",\"capped\":" + (kCapped ? "true" : "false");
  if (!capsule.empty()) {
    json += ",\"backend\":\"" + backend + "\",";
    part2(capsule, backend, &json);
  }
  if (!fcapsule.empty()) {
    if (capsule.empty()) json += ",\"backend\":\"" + backend + "\"";
    part3(fcapsule, backend, &json);
  }
  json += ",\"pass\":" + std::to_string(g_pass) + ",\"fail\":" + std::to_string(g_fail) + "}";
  std::printf("%s\n", json.c_str());
  if (!jpath.empty()) {
    FILE* f = std::fopen(jpath.c_str(), "w");
    if (f) {
      std::fprintf(f, "%s\n", json.c_str());
      std::fclose(f);
    }
  }
  return g_fail == 0 ? 0 : 1;
}
