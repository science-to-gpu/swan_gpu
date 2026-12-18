// Release-isolation & fail-closed admission tests for unified M1-POS / M1-POS+ (lane m1b-m1pos-integrate).
// Linked against RELEASE swgcore / swgcore_prod ONLY (zero validation hooks, weak mutant factories unresolved).
// Tests:
//   1. Weak mutant executor factories fail closed in release builds (both strict & prod, CPU & CUDA).
//   2. C ABI swg_create refuses M1-POS combinations even when SWG_ADMIT=implemented is in the environment!
//   3. Direct m1pos_admissible fails closed on unsupported options, missing host exports (YOFFS, CDCAP, TCOLL),
//      nonstationary M1b, IDRAG=2, ITRIAD=5 with TCOLL=0, IBIPH=2, ISURF=0 with PHILIM/OUTREQ.QB, ITEST=2, etc.
//   4. Lane m1b-promote-debt (review m1b-m1pos-2026-12-07 §3.4): every unfixtured arm is refused with its own reason
//      (PNUMS(30), spherical x IQUAD=2, spherical x SORDUP, composed LADDS=1, ITRIAD=5 without MSC4D, unexported
//      NBSPEC), the fixtured shapes stay admitted, BNAUT is validated when present.
//   5. Review §3.7: the release M1-POS run choice ignores SWG_BACKEND / SWG_M1POS_EXECUTOR / SWG_M1POS_MAPPING in the
//      environment; a failed m1_counters read fails closed.
//   6. Lane m1b-admit-promote: the feature gate per FP profile (strict build: the 22 rows are gpu-validated and the
//      fixtured deck shapes pass the row gate WITHOUT SWG_ADMIT; prod build: every row is capped at gpu-implemented,
//      refused at gpu-validated, admitted only at the validation level gpu-implemented); cpu-only rows (unstructured,
//      currents, obstacles, set-up, diffraction, ...) and distributed hosts refused in both profiles; Sol #4: the
//      registered LADDS=1 compositions (Cartesian SBOT+SURF+WIND+QUAD+DCTA, spherical BSBT SBOT+SURF+WIND+DCTA,
//      Cartesian SURF+QUAD+DCTA) are admitted, every neighbouring unlisted composition refused (printed "ladds_arm").
//   7. Lane m2-post29-debt (M1_PROMOTE_DECISION §6e): the validated-arch cap. kCapped = prod profile OR a cuda build whose
//      architecture is outside SWG_VALIDATED_CUDA_ARCHS (SWG_VALIDATED_CUDA_ARCHS_OK=0): every gpu-validated row is capped
//      at gpu-implemented, refused at the release level, admitted at the validation level (SWG_ADMIT=implemented, CP2 P1).
//      m1pos_admit_unval_arch = this source with SWG_M1POS_ADMIT_UNVAL_ARCH=1: src/abi/gate.cpp compiled into this TU with
//      SWG_VALIDATED_CUDA_ARCHS_OK=0 (it replaces the library's gate object), i.e. the sm_120-class strict release gate.
//   8. Lane m2-post29-debt (§6d): the release transport/coastal backend choice ignores SWG_BACKEND (no hooks provider).
//   Capsule mode: m1pos_admit --capsule <file> --expect admit|refuse prints one JSON line (admission, reason,
//   BNAUT, NBSPEC, term set, feature-gate verdict of this build's profile) for a real dispatch-entry capsule
//   (tests/m1pos/test_promote_debt.py, tests/m1pos/test_admit_promote.py).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "abi/gate.h"
#include "abi/hooks.h"
#include "abi/m1pos_session.h"
#include "capsule/capsule.h"
#include "abi/swg.h"
#include "core/policy.h"
#include "point/m1pos_case.h"
#include "point/m1pos_exec.h"

#if defined(SWG_M1POS_ADMIT_UNVAL_ARCH) && SWG_M1POS_ADMIT_UNVAL_ARCH
// release-negative build of an unvalidated architecture: the feature gate of this executable is gate.cpp compiled with
// SWG_VALIDATED_CUDA_ARCHS_OK=0 (its symbols are defined here, so the archive's gate object is never linked)
#undef SWG_VALIDATED_CUDA_ARCHS_OK
#define SWG_VALIDATED_CUDA_ARCHS_OK 0
#include "abi/gate.cpp"
#endif

namespace swg {
// src/abi/tsession.cpp (M1_PROMOTE_DECISION §6d): backend choice of the transport / coastal slice
bool transport_backend_choice(const ValidationHooks& vh, bool have_cuda, std::string* backend, std::string* why);
}  // namespace swg

namespace {

// §6e: the profile / architecture cap this build must have (independent of gate.cpp: derived from the same macros here)
constexpr bool kArchOk = SWG_VALIDATED_CUDA_ARCHS_OK != 0;
constexpr bool kCapped = swg::ActiveFpProfile::is_prod || !kArchOk;
const char* cap_name() { return kCapped ? (swg::ActiveFpProfile::is_prod ? "prod" : "unvalidated-arch") : "strict"; }

int g_fails = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    ++g_fails;
  }
}

struct SyntheticM1Pos {
  int32_t mxc = 6, myc = 5, mcgrd = 31, mdc = 36, msc = 12, mcmvar = 60;
  std::vector<int32_t> kgrpnt;
  std::vector<float> xc, yc, spcsig, spcdir, sigpow, compda, ac2;
  swg::M1PosInput in;

  SyntheticM1Pos() {
    kgrpnt.resize(static_cast<size_t>(mxc * myc));
    xc.resize(static_cast<size_t>(mxc * myc));
    yc.resize(static_cast<size_t>(mxc * myc));
    int32_t k = 1;
    for (int32_t iy = 0; iy < myc; ++iy) {
      for (int32_t ix = 0; ix < mxc; ++ix) {
        const size_t idx = static_cast<size_t>(ix + iy * mxc);
        kgrpnt[idx] = ++k;
        xc[idx] = static_cast<float>(ix) * 0.01f;
        yc[idx] = static_cast<float>(iy) * 0.01f;
      }
    }
    mcgrd = k;
    spcsig.resize(static_cast<size_t>(msc));
    sigpow.resize(static_cast<size_t>(6 * msc));
    const float fr = 1.1f;
    for (int32_t is = 0; is < msc; ++is) {
      const float s = 0.25f * std::pow(fr, static_cast<float>(is));
      spcsig[static_cast<size_t>(is)] = s;
      for (int32_t p = 0; p < 6; ++p)
        sigpow[static_cast<size_t>(p * msc + is)] = std::pow(s, static_cast<float>(p + 1));
    }
    spcdir.resize(static_cast<size_t>(6 * mdc), 0.f);
    const float pi = 3.14159265f;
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
    t.itermx = 5;
    t.icond = 1;
    t.igen = 3;
    t.kspher = 0;  // Cartesian (Haringvliet shape: SBOT+SURF+WIND+QUAD+DCTA); spherical x IQUAD=2 has no fixture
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
    t.pnums[29] = 0.f;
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
    // Wet depths on slots 2..mcgrd, slot 1 dry (0); col 30 = non-aliasing JFRC2 friction field for VARFR=1 probes
    for (int32_t i = 1; i < mcgrd; ++i) {
      compda[static_cast<size_t>((t.jdp1 - 1) * mcgrd + i)] = 15.f;
      compda[static_cast<size_t>((t.jdp2 - 1) * mcgrd + i)] = 15.f;
      compda[static_cast<size_t>((30 - 1) * mcgrd + i)] = 0.015f;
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
    in.wdic = 0.15f;
    in.jwx2 = 1;
    in.jwy2 = 1;
    in.jaice2 = 1;
    for (int i = 0; i < swg::kM1NumTargets; ++i) in.jtgt[i] = 1;
    in.frinth = std::sqrt(fr) - 1.f / std::sqrt(fr);
    in.rearth = 6366197.7f;
    in.have_yoffs = true;
    in.yoffs = 27.78f;
    in.have_xoffs = true;
    in.xoffs = -16.5f;
    in.have_cdcap = true;
    in.cdcap = 99999.f;
    in.have_tcoll = true;
    in.tcoll = 1;
    in.have_msc4d = true;
    in.msc4d = msc * (msc - 1) / 2;
    in.have_nbspec = true;
    in.nbspec = 4;
    in.have_bnaut = true;
    in.bnaut = 0;
  }
};

std::string json_str(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (static_cast<unsigned char>(c) < 0x20) continue;
    o += c;
  }
  return o + "\"";
}

class MapOptions final : public swg::OptionSource {
 public:
  explicit MapOptions(std::map<std::string, int64_t> m) : m_(std::move(m)) {}
  bool get_int(const std::string& k, int64_t* v) const override {
    auto it = m_.find(k);
    if (it == m_.end()) return false;
    *v = it->second;
    return true;
  }

 private:
  std::map<std::string, int64_t> m_;
};

std::string terms_of(const swg::TInput& t) {
  std::string s;
  auto add = [&](bool on, const char* n) {
    if (on) s += (s.empty() ? "" : "+") + std::string(n);
  };
  add(t.ibot != 0, "SBOT");
  add(t.isurf != 0, "SURF");
  add(t.iwind != 0, "WIND");
  add(t.iquad != 0, "QUAD");
  add(t.itriad == 1, "LTA");
  add(t.itriad == 5, "DCTA");
  return s.empty() ? std::string("none") : s;
}

std::string gate_json(const swg::GateVerdict& g) {
  std::string rows;
  size_t nval = 0, nimpl = 0, nother = 0;
  for (const swg::GateRow& r : g.rows) {
    if (r.status == swg::FeatureStatus::GpuValidated) ++nval;
    else if (r.status == swg::FeatureStatus::GpuImplemented) ++nimpl;
    else ++nother;
  }
  return std::string("{\"admitted\":") + (g.gpu_admitted ? "true" : "false") + ",\"rows\":" + std::to_string(g.rows.size()) +
         ",\"validated\":" + std::to_string(nval) + ",\"implemented\":" + std::to_string(nimpl) +
         ",\"other\":" + std::to_string(nother) + ",\"reason\":" + json_str(g.reason) + "}";
}

int capsule_mode(const std::string& path, const std::string& expect) {
  swg::Capsule cap;
  std::string err;
  if (!cap.load(path, &err)) {
    std::fprintf(stderr, "capsule load failed: %s\n", err.c_str());
    return 2;
  }
  swg::M1PosInput in;
  const bool loaded = swg::load_m1pos_input(swg::CapsuleSource(cap), &in, &err);
  std::string why;
  const bool admitted = loaded && swg::m1pos_admissible(in, &why);
  if (!loaded) why = err;
  const bool ok = (expect == "admit") == admitted;
  // feature gate of THIS build's profile over the capsule's rank-0 integer / logical options (as abi.cpp swg_create and
  // serve.cpp load_m1pos; SLOT1.ZERO is derived by the host path and not re-derived here), at the release level
  // (gpu-validated) and at the validation level (gpu-implemented)
  std::map<std::string, int64_t> iopt;
  for (const swg::Entry& ce : cap.entries()) {
    if (ce.meta.rank != 0 || (ce.meta.dtype != SWG_I32 && ce.meta.dtype != SWG_LOGICAL) || ce.bytes != 4) continue;
    int32_t v;
    std::memcpy(&v, ce.data, 4);
    iopt[ce.meta.name] = v;
  }
  const MapOptions mo(iopt);
  const swg::GateVerdict g_rel = swg::evaluate_gate(mo, swg::FeatureStatus::GpuValidated);
  const swg::GateVerdict g_val = swg::evaluate_gate(mo, swg::FeatureStatus::GpuImplemented);
  std::printf("{\"capsule\":%s,\"loaded\":%s,\"admitted\":%s,\"expect\":%s,\"reason\":%s,\"have_bnaut\":%s,\"bnaut\":%d,"
              "\"have_nbspec\":%s,\"nbspec\":%d,\"kspher\":%d,\"iquad\":%d,\"propsc\":%d,\"ladds\":%d,\"itriad\":%d,"
              "\"terms\":%s,\"pnums30\":%.9g,\"fp_profile\":\"%s\",\"gate_release\":%s,\"gate_validation\":%s,\"ok\":%s}\n",
              json_str(path).c_str(), loaded ? "true" : "false", admitted ? "true" : "false", json_str(expect).c_str(),
              json_str(why).c_str(), in.have_bnaut ? "true" : "false", in.bnaut, in.have_nbspec ? "true" : "false", in.nbspec,
              in.t.kspher, in.t.iquad, in.t.propsc, in.t.ladds, in.t.itriad, json_str(loaded ? terms_of(in.t) : "").c_str(),
              loaded && in.t.pnums.size() >= 30 ? static_cast<double>(in.t.pnums[29]) : -1.0, swg::ActiveFpProfile::name(),
              gate_json(g_rel).c_str(), gate_json(g_val).c_str(), ok ? "true" : "false");
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 5 && std::string(argv[1]) == "--capsule" && std::string(argv[3]) == "--expect" &&
      (std::string(argv[4]) == "admit" || std::string(argv[4]) == "refuse"))
    return capsule_mode(argv[2], argv[4]);
  if (argc != 1) {
    std::fprintf(stderr, "usage: m1pos_admit [--capsule <file> --expect admit|refuse]\n");
    return 2;
  }
  // 1. Release mutant executor isolation: weak factories MUST be null & fail closed!
  {
    std::string err;
    auto e_cpu = swg::make_m1pos_exec("cpu", swg::kM1ModeFast, true, &err);
    check(e_cpu == nullptr && !err.empty(), "release cpu mutant executor must fail closed");
    err.clear();
    auto e_cuda = swg::make_m1pos_exec("cuda", swg::kM1ModeFast, true, &err);
    check(e_cuda == nullptr && !err.empty(), "release cuda mutant executor must fail closed");
  }

  // 2. Release C ABI admission with SWG_ADMIT=implemented in env (ignored: release targets have no hooks provider).
  //    prod: the row gate refuses (every row capped at gpu-implemented). strict (lane m1b-admit-promote): the rows are
  //    gpu-validated, so the decision moves to the slice predicates, which refuse this synthetic spec (no tables, and
  //    spherical x IQUAD=2 has no fixture) -> still the Fortran path, never a device solve.
  {
    ::setenv("SWG_ADMIT", "implemented", 1);
    ::setenv("SWG_RUN_RECORD", "off", 1);
    swg_spec* sp = nullptr;
    check(swg_spec_new(&sp) == SWG_OK, "swg_spec_new");
    swg_spec_put_i32(sp, "OPTG", SWG_CASE, 1);
    swg_spec_put_logical(sp, "ONED", SWG_CASE, 0);
    swg_spec_put_i32(sp, "KREPTX", SWG_CASE, 0);
    swg_spec_put_i32(sp, "KSPHER", SWG_CASE, 1);
    swg_spec_put_i32(sp, "NSTATC", SWG_CASE, 0);
    swg_spec_put_i32(sp, "PROPSC", SWG_CASE, 1);
    swg_spec_put_i32(sp, "IWIND", SWG_CASE, 5);
    swg_spec_put_i32(sp, "IWCAP", SWG_CASE, 7);
    swg_spec_put_i32(sp, "IQUAD", SWG_CASE, 2);
    swg_spec_put_i32(sp, "ITRIAD", SWG_CASE, 5);
    swg_spec_put_i32(sp, "ISURF", SWG_CASE, 1);
    swg_spec_put_i32(sp, "IBOT", SWG_CASE, 1);
    swg_handle* h = nullptr;
    check(swg_create(sp, &h) == SWG_OK, "swg_create");
    check(swg_admitted(h) == 0, "release binary MUST refuse this synthetic M1-POS spec even with SWG_ADMIT=implemented");
    char reason[512] = {0};
    check(swg_reason(h, reason, sizeof reason) == SWG_OK, "swg_reason");
    const std::string rs(reason);
    if (kCapped)
      check(rs.find("reachable feature rows are not gpu-validated") != std::string::npos &&
                rs.find("is gpu-implemented") != std::string::npos,
            std::string(cap_name()) + " release: the row gate must refuse (rows capped at gpu-implemented), got '" + rs + "'");
    else
      check(rs.find("feature rows are not") == std::string::npos && !rs.empty(),
            "strict release: rows are gpu-validated, the refusal must come from a slice predicate, got '" + rs + "'");
    std::printf("{\"abi_release\":true,\"admitted\":%s,\"reason\":%s}\n", swg_admitted(h) ? "true" : "false", json_str(rs).c_str());
    int32_t be = -1;
    check(swg_advance(h, SWG_UNTIL_SOLVE, &be) == SWG_CPU_PATH && be == SWG_BACKEND_FORTRAN,
          "release swg_advance MUST return SWG_CPU_PATH / FORTRAN");
    swg_destroy(h);
    swg_spec_free(sp);
  }

  // 2b. Lane m3-nstat-fullphys / v23-release-flip (SP-B): after v2.3.0 promotion, uncapped strict release C ABI MUST
  //     admit all 4 SP-B arms (nonstationary fullphys, stationary ICOND=4, DYNDEP=1+ITFRE=1, PROPSC=3 S&L), while
  //     capped builds (prod / unvalidated arch) MUST refuse at row gate even with SWG_ADMIT=implemented, AND XNL
  //     (IQUAD=51) x SP-B MUST stay refused in release builds even with SWG_ADMIT=implemented!
  {
    ::setenv("SWG_ADMIT", "implemented", 1);
    ::setenv("SWG_RUN_RECORD", "off", 1);
    SyntheticM1Pos full;
    std::vector<float> full_ac1(full.ac2.size(), 0.f);
    int32_t sw_ix1[4], sw_ix2[4], sw_iy1[4], sw_iy2[4], sw_ksx[4], sw_ksy[4], sw_iystep[4];
    for (int s = 0; s < 4; ++s) {
      sw_ix1[s] = full.in.t.sweep[s].ix1;
      sw_ix2[s] = full.in.t.sweep[s].ix2;
      sw_iy1[s] = full.in.t.sweep[s].iy1;
      sw_iy2[s] = full.in.t.sweep[s].iy2;
      sw_ksx[s] = full.in.t.sweep[s].ksx;
      sw_ksy[s] = full.in.t.sweep[s].ksy;
      sw_iystep[s] = full.in.t.sweep[s].iystep;
    }
    auto check_spb_abi = [&](const char* label, int32_t nstatc, int32_t propsc, int32_t icond, int32_t dyndep,
                             int32_t iquad, bool expect_refuse_strict, const char* strict_sub) {
      swg_spec* sp = nullptr;
      check(swg_spec_new(&sp) == SWG_OK, std::string("SP-B abi spec_new ") + label);
      auto put_i = [&](const char* k, int32_t v) { swg_spec_put_i32(sp, k, SWG_CASE, v); };
      auto put_l = [&](const char* k, int32_t v) { swg_spec_put_logical(sp, k, SWG_CASE, v); };
      auto put_f = [&](const char* k, float v) { swg_spec_put_f32(sp, k, SWG_CASE, "", v); };
      auto put_d = [&](const char* k, double v) { swg_spec_put_f64(sp, k, SWG_STEP, "", v); };
      const int64_t lb3[3] = {1, 1, 1};
      auto put_a1 = [&](const char* k, int32_t cls, int32_t dt, int64_t n, void* p) {
        swg_spec_put_array(sp, k, cls, dt, 1, &n, lb3, "", 0, 0, p);
      };
      auto put_a2 = [&](const char* k, int32_t cls, int32_t dt, int64_t n0, int64_t n1, void* p) {
        const int64_t sh[2] = {n0, n1};
        swg_spec_put_array(sp, k, cls, dt, 2, sh, lb3, "", 0, 0, p);
      };
      auto put_a3 = [&](const char* k, int32_t cls, int32_t dt, int64_t n0, int64_t n1, int64_t n2, void* p) {
        const int64_t sh[3] = {n0, n1, n2};
        swg_spec_put_array(sp, k, cls, dt, 3, sh, lb3, "", 0, 0, p);
      };
      const swg::TInput& t = full.in.t;
      put_i("OPTG", t.optg); put_i("MXC", t.mxc); put_i("MYC", t.myc); put_i("MCGRD", t.mcgrd);
      put_i("MDC", t.mdc); put_i("MSC", t.msc); put_i("MCMVAR", t.mcmvar);
      put_l("ONED", 0); put_i("KREPTX", 0); put_i("KSPHER", 0); put_l("PARLL", 0); put_i("NPROC", 1);
      put_i("PROPSC", propsc); put_i("PROPFL", 0); put_i("NSTATC", nstatc); put_i("ITERMX", 4);
      put_i("ICOND", icond); put_i("IGEN", 3); put_i("IWIND", 5); put_i("IWCAP", 7); put_i("IQUAD", iquad);
      if (iquad == 51 || iquad == 52 || iquad == 53) {
        put_i("XNL.IQ_SEARCH", 0);
        put_l("XNL.CFG_EXISTS", 0);
      }
      put_i("ITRIAD", 5); put_i("IBOT", 1); put_i("ISURF", 1); put_i("ICUR", 0); put_l("LSETUP", 0);
      put_i("IDIFFR", 0); put_i("NUMOBS", 0); put_i("IVEG", 0); put_i("IMUD", 0); put_i("IICE", 0);
      put_i("ITURBV", 0); put_i("IBRAG", 0); put_i("IQCM", 0); put_l("LSRFB", 0); put_i("IREFR", 1);
      put_i("ITFRE", 1); put_l("DYNDEP", dyndep); put_l("ACUPDA", 1); put_l("BRESCL", 1); put_l("LADDS", 0);
      put_l("FULCIR", 1); put_l("CSETUP", 1); put_i("NPTST", 0); put_i("ITEST", 1); put_i("IT", 1);
      put_i("MTC", 1); put_i("OUTREQ.QB", 0); put_i("IBIPH", 1); put_i("ITRACE", 0);
      put_i("JDP1", t.jdp1); put_i("JDP2", t.jdp2); put_i("JHS", t.jhs); put_i("JUBOT", t.jubot);
      put_i("JPBOT", t.jpbot); put_i("JQB", t.jqb); put_i("JURSEL", t.jursel); put_i("JBIPH", t.jbiph);
      put_i("JDHS", t.jdhs); put_i("JDTM", t.jdtm);
      put_i("IDRAG", 1); put_i("IWCCUR", 0); put_l("VARWI", 0); put_i("IFRSRF", 0); put_i("IDISRF", 0);
      put_l("VARFR", 0); put_i("JWX2", 1); put_i("JWY2", 1); put_i("JAICE2", 1);
      const char* const* tnames = swg::m1pos_target_names();
      for (int i = 0; i < swg::kM1NumTargets; ++i) put_i(tnames[i], full.in.jtgt[i]);
      put_f("DEPMIN", t.depmin); put_f("DDIR", t.ddir); put_f("FRINTF", t.frintf); put_f("GRAV", t.grav);
      put_f("PI", t.pi); put_f("U10", full.in.u10); put_f("WDIC", full.in.wdic); put_f("ALPC", 0.f);
      put_f("FRINTH", full.in.frinth); put_f("REARTH", full.in.rearth); put_f("CDCAP", full.in.cdcap);
      put_l("TCOLL", 1); put_i("MSC4D", full.in.msc4d); put_i("NBSPEC", full.in.nbspec); put_l("BNAUT", 0);
      put_f("WAVAGE", 0.f);
      if (nstatc == 1) { put_d("RDTIM", 1.0 / 60.0); put_d("DT", 60.0); }
      std::vector<float> pn = t.pnums;
      if (dyndep != 0) { pn[6] = 0.5f; pn[7] = 1.f; pn[11] = 1.e-4f; pn[12] = 0.f; pn[13] = 20.f; }
      put_a2("KGRPNT", SWG_CASE, SWG_I32, t.mxc, t.myc, full.kgrpnt.data());
      put_a2("XCGRID", SWG_CASE, SWG_F32, t.mxc, t.myc, full.xc.data());
      put_a2("YCGRID", SWG_CASE, SWG_F32, t.mxc, t.myc, full.yc.data());
      put_a1("SPCSIG", SWG_CASE, SWG_F32, t.msc, full.spcsig.data());
      put_a2("SPCDIR", SWG_CASE, SWG_F32, t.mdc, 6, full.spcdir.data());
      put_a2("SIGPOW", SWG_CASE, SWG_F32, t.msc, 6, full.sigpow.data());
      put_a2("COMPDA", SWG_STATE, SWG_F32, t.mcgrd, t.mcmvar, full.compda.data());
      put_a3("AC2", SWG_STATE, SWG_F32, t.mdc, t.msc, t.mcgrd, full.ac2.data());
      if (nstatc == 1) put_a3("AC1", SWG_STATE, SWG_F32, t.mdc, t.msc, t.mcgrd, full_ac1.data());
      put_a1("PNUMS", SWG_CASE, SWG_F32, static_cast<int64_t>(pn.size()), pn.data());
      put_a1("PWTAIL", SWG_CASE, SWG_F32, static_cast<int64_t>(t.pwtail.size()), const_cast<float*>(t.pwtail.data()));
      put_a1("PBOT", SWG_CASE, SWG_F32, static_cast<int64_t>(full.in.pbot.size()), full.in.pbot.data());
      put_a1("PSURF", SWG_CASE, SWG_F32, static_cast<int64_t>(full.in.psurf.size()), full.in.psurf.data());
      put_a1("PWIND", SWG_CASE, SWG_F32, static_cast<int64_t>(full.in.pwind.size()), full.in.pwind.data());
      put_a1("PWCAP", SWG_CASE, SWG_F32, static_cast<int64_t>(full.in.pwcap.size()), full.in.pwcap.data());
      put_a1("PQUAD", SWG_CASE, SWG_F32, static_cast<int64_t>(full.in.pquad.size()), full.in.pquad.data());
      put_a1("PTRIAD", SWG_CASE, SWG_F32, static_cast<int64_t>(full.in.ptriad.size()), full.in.ptriad.data());
      put_i("SWEEP.COUNT", 4);
      put_a1("SWEEP.IX1", SWG_CASE, SWG_I32, 4, sw_ix1); put_a1("SWEEP.IX2", SWG_CASE, SWG_I32, 4, sw_ix2);
      put_a1("SWEEP.IY1", SWG_CASE, SWG_I32, 4, sw_iy1); put_a1("SWEEP.IY2", SWG_CASE, SWG_I32, 4, sw_iy2);
      put_a1("SWEEP.KSX", SWG_CASE, SWG_I32, 4, sw_ksx); put_a1("SWEEP.KSY", SWG_CASE, SWG_I32, 4, sw_ksy);
      put_a1("SWEEP.IYSTEP", SWG_CASE, SWG_I32, 4, sw_iystep);
      swg_handle* h = nullptr;
      check(swg_create(sp, &h) == SWG_OK, std::string("SP-B abi swg_create ") + label);
      char rbuf[512] = {0};
      check(swg_reason(h, rbuf, sizeof rbuf) == SWG_OK, std::string("SP-B abi swg_reason ") + label);
      const std::string rs(rbuf);
      if (kCapped || expect_refuse_strict) {
        check(swg_admitted(h) == 0, std::string("SP-B release MUST refuse ") + label + " even with SWG_ADMIT=implemented");
        if (kCapped)
          check(rs.find("is gpu-implemented") != std::string::npos,
                std::string("SP-B ") + cap_name() + " release must refuse " + label + " at row gate, got '" + rs + "'");
        else
          check(rs.find(strict_sub) != std::string::npos,
                std::string("SP-B strict release must refuse ") + label + " with '" + strict_sub + "', got '" + rs + "'");
        int32_t be = -1;
        check(swg_advance(h, SWG_UNTIL_SOLVE, &be) == SWG_CPU_PATH && be == SWG_BACKEND_FORTRAN,
              std::string("SP-B release swg_advance ") + label + " MUST return SWG_CPU_PATH / FORTRAN");
      } else {
        check(swg_admitted(h) == 1,
              std::string("SP-B uncapped strict release MUST admit ") + label + ", got refused: '" + rs + "'");
      }
      swg_destroy(h);
      swg_spec_free(sp);
    };
    check_spb_abi("NSTATC=1 BSBT fullphys", 1, 1, 0, 0, 2, false, "");
    check_spb_abi("NSTATC=0 ICOND=4 hotstart", 0, 1, 4, 0, 2, false, "");
    check_spb_abi("NSTATC=1 DYNDEP=1 ITFRE=1", 1, 1, 0, 1, 2, false, "");
    check_spb_abi("NSTATC=1 PROPSC=3 S&L", 1, 3, 0, 0, 2, false, "");
    // Critique #12 #2: XNL (IQUAD=51) x SP-B MUST stay refused in release builds even after SP-B promotion!
    check_spb_abi("XNL IQUAD=51 x NSTATC=1", 1, 1, 0, 0, 51, true, "IQUAD=51/52/53");
    check_spb_abi("XNL IQUAD=51 x ICOND=4", 0, 1, 4, 0, 51, true, "IQUAD=51/52/53");
    // v2.4.0 GEN3 KOMEN (IWIND=3, IWCAP=1, IQUAD=2) release C ABI admission (uncapped strict admits, capped refuses at gate)
    {
      auto check_komen_abi = [&](const char* label, int32_t iquad, bool expect_refuse_strict, const char* strict_sub) {
        swg_spec* sp = nullptr;
        check(swg_spec_new(&sp) == SWG_OK, std::string("KOMEN abi spec_new ") + label);
        auto put_i = [&](const char* k, int32_t v) { swg_spec_put_i32(sp, k, SWG_CASE, v); };
        auto put_l = [&](const char* k, int32_t v) { swg_spec_put_logical(sp, k, SWG_CASE, v); };
        auto put_f = [&](const char* k, float v) { swg_spec_put_f32(sp, k, SWG_CASE, "", v); };
        const int64_t lb3[3] = {1, 1, 1};
        auto put_a1 = [&](const char* k, int32_t cls, int32_t dt, int64_t n, void* p) {
          swg_spec_put_array(sp, k, cls, dt, 1, &n, lb3, "", 0, 0, p);
        };
        auto put_a2 = [&](const char* k, int32_t cls, int32_t dt, int64_t n0, int64_t n1, void* p) {
          const int64_t sh[2] = {n0, n1};
          swg_spec_put_array(sp, k, cls, dt, 2, sh, lb3, "", 0, 0, p);
        };
        auto put_a3 = [&](const char* k, int32_t cls, int32_t dt, int64_t n0, int64_t n1, int64_t n2, void* p) {
          const int64_t sh[3] = {n0, n1, n2};
          swg_spec_put_array(sp, k, cls, dt, 3, sh, lb3, "", 0, 0, p);
        };
        const swg::TInput& t = full.in.t;
        std::vector<float> pwcap = full.in.pwcap;
        pwcap[0] = 2.36e-5f;
        pwcap[1] = 3.02e-3f;
        put_i("OPTG", t.optg); put_i("MXC", t.mxc); put_i("MYC", t.myc); put_i("MCGRD", t.mcgrd);
        put_i("MDC", t.mdc); put_i("MSC", t.msc); put_i("MCMVAR", t.mcmvar);
        put_l("ONED", 0); put_i("KREPTX", 0); put_i("KSPHER", 0); put_l("PARLL", 0); put_i("NPROC", 1);
        put_i("PROPSC", 2); put_i("PROPFL", 0); put_i("NSTATC", 0); put_i("ITERMX", 4);
        put_i("ICOND", 0); put_i("IGEN", 3); put_i("IWIND", 3); put_i("IWCAP", 1); put_i("IQUAD", iquad);
        put_i("ITRIAD", 5); put_i("IBOT", 1); put_i("ISURF", 1); put_i("ICUR", 0); put_l("LSETUP", 0);
        put_i("IDIFFR", 0); put_i("NUMOBS", 0); put_i("IVEG", 0); put_i("IMUD", 0); put_i("IICE", 0);
        put_i("ITURBV", 0); put_i("IBRAG", 0); put_i("IQCM", 0); put_l("LSRFB", 0); put_i("IREFR", 1);
        put_i("ITFRE", 1); put_l("DYNDEP", 0); put_l("ACUPDA", 1); put_l("BRESCL", 1); put_l("LADDS", 0);
        put_l("FULCIR", 1); put_l("CSETUP", 1); put_i("NPTST", 0); put_i("ITEST", 1); put_i("IT", 1);
        put_i("MTC", 1); put_i("OUTREQ.QB", 0); put_i("IBIPH", 1); put_i("ITRACE", 0);
        put_i("JDP1", t.jdp1); put_i("JDP2", t.jdp2); put_i("JHS", t.jhs); put_i("JUBOT", t.jubot);
        put_i("JPBOT", t.jpbot); put_i("JQB", t.jqb); put_i("JURSEL", t.jursel); put_i("JBIPH", t.jbiph);
        put_i("JDHS", t.jdhs); put_i("JDTM", t.jdtm);
        put_i("IDRAG", 1); put_i("IWCCUR", 0); put_l("VARWI", 0); put_i("IFRSRF", 0); put_i("IDISRF", 0);
        put_l("VARFR", 0); put_i("JWX2", 1); put_i("JWY2", 1); put_i("JAICE2", 1);
        const char* const* tnames = swg::m1pos_target_names();
        for (int i = 0; i < swg::kM1NumTargets; ++i) put_i(tnames[i], full.in.jtgt[i]);
        put_f("DEPMIN", t.depmin); put_f("DDIR", t.ddir); put_f("FRINTF", t.frintf); put_f("GRAV", t.grav);
        put_f("PI", t.pi); put_f("U10", full.in.u10); put_f("WDIC", full.in.wdic); put_f("ALPC", 0.f);
        put_f("FRINTH", full.in.frinth); put_f("REARTH", full.in.rearth); put_f("CDCAP", full.in.cdcap);
        put_l("TCOLL", 1); put_i("MSC4D", full.in.msc4d); put_i("NBSPEC", full.in.nbspec); put_l("BNAUT", 0);
        put_f("WAVAGE", 0.f);
        std::vector<float> pn = t.pnums;
        put_a2("KGRPNT", SWG_CASE, SWG_I32, t.mxc, t.myc, full.kgrpnt.data());
        put_a2("XCGRID", SWG_CASE, SWG_F32, t.mxc, t.myc, full.xc.data());
        put_a2("YCGRID", SWG_CASE, SWG_F32, t.mxc, t.myc, full.yc.data());
        put_a1("SPCSIG", SWG_CASE, SWG_F32, t.msc, full.spcsig.data());
        put_a2("SPCDIR", SWG_CASE, SWG_F32, t.mdc, 6, full.spcdir.data());
        put_a2("SIGPOW", SWG_CASE, SWG_F32, t.msc, 6, full.sigpow.data());
        put_a2("COMPDA", SWG_STATE, SWG_F32, t.mcgrd, t.mcmvar, full.compda.data());
        put_a3("AC2", SWG_STATE, SWG_F32, t.mdc, t.msc, t.mcgrd, full.ac2.data());
        put_a1("PNUMS", SWG_CASE, SWG_F32, static_cast<int64_t>(pn.size()), pn.data());
        put_a1("PWTAIL", SWG_CASE, SWG_F32, static_cast<int64_t>(t.pwtail.size()), const_cast<float*>(t.pwtail.data()));
        put_a1("PBOT", SWG_CASE, SWG_F32, static_cast<int64_t>(full.in.pbot.size()), full.in.pbot.data());
        put_a1("PSURF", SWG_CASE, SWG_F32, static_cast<int64_t>(full.in.psurf.size()), full.in.psurf.data());
        put_a1("PWIND", SWG_CASE, SWG_F32, static_cast<int64_t>(full.in.pwind.size()), full.in.pwind.data());
        put_a1("PWCAP", SWG_CASE, SWG_F32, static_cast<int64_t>(pwcap.size()), pwcap.data());
        put_a1("PQUAD", SWG_CASE, SWG_F32, static_cast<int64_t>(full.in.pquad.size()), full.in.pquad.data());
        put_a1("PTRIAD", SWG_CASE, SWG_F32, static_cast<int64_t>(full.in.ptriad.size()), full.in.ptriad.data());
        put_i("SWEEP.COUNT", 4);
        put_a1("SWEEP.IX1", SWG_CASE, SWG_I32, 4, sw_ix1); put_a1("SWEEP.IX2", SWG_CASE, SWG_I32, 4, sw_ix2);
        put_a1("SWEEP.IY1", SWG_CASE, SWG_I32, 4, sw_iy1); put_a1("SWEEP.IY2", SWG_CASE, SWG_I32, 4, sw_iy2);
        put_a1("SWEEP.KSX", SWG_CASE, SWG_I32, 4, sw_ksx); put_a1("SWEEP.KSY", SWG_CASE, SWG_I32, 4, sw_ksy);
        put_a1("SWEEP.IYSTEP", SWG_CASE, SWG_I32, 4, sw_iystep);
        swg_handle* h = nullptr;
        check(swg_create(sp, &h) == SWG_OK, std::string("KOMEN abi swg_create ") + label);
        char rbuf[512] = {0};
        check(swg_reason(h, rbuf, sizeof rbuf) == SWG_OK, std::string("KOMEN abi swg_reason ") + label);
        const std::string rs(rbuf);
        if (kCapped || expect_refuse_strict) {
          check(swg_admitted(h) == 0, std::string("KOMEN release MUST refuse ") + label);
          if (kCapped)
            check(rs.find("is gpu-implemented") != std::string::npos,
                  std::string("KOMEN ") + cap_name() + " release must refuse " + label + " at row gate, got '" + rs + "'");
          else
            check(rs.find(strict_sub) != std::string::npos,
                  std::string("KOMEN strict release must refuse ") + label + " with '" + strict_sub + "', got '" + rs + "'");
        } else {
          check(swg_admitted(h) == 1,
                std::string("KOMEN uncapped strict release MUST admit ") + label + ", got refused: '" + rs + "'");
        }
        swg_destroy(h);
        swg_spec_free(sp);
      };
      check_komen_abi("plain GEN3 KOMEN IQUAD=2", 2, false, "");
      check_komen_abi("N1 GEN3 KOMEN IQUAD=0", 0, true, "IQUAD=0");
    }
  }

  // 3. Direct m1pos_admissible positive + comprehensive fail-closed negative matrix
  SyntheticM1Pos base;
  std::string why;
  const bool base_ok = swg::m1pos_admissible(base.in, &why);
  check(base_ok, "valid full M1-POS input admitted: " + why);

  auto must_refuse = [&](const char* label, auto mutate) {
    swg::M1PosInput m = base.in;
    mutate(m);
    std::string w;
    check(!swg::m1pos_admissible(m, &w) && !w.empty(), std::string("must refuse ") + label);
  };

  must_refuse("nonstationary missing RDTIM/AC1", [](swg::M1PosInput& m) { m.t.nstatc = 1; });
  must_refuse("missing YOFFS with KSPHER=1", [](swg::M1PosInput& m) { m.t.kspher = 1; m.t.iquad = 0; m.have_yoffs = false; });
  must_refuse("missing CDCAP with IWIND=5", [](swg::M1PosInput& m) { m.have_cdcap = false; });
  must_refuse("missing TCOLL with ITRIAD=5", [](swg::M1PosInput& m) { m.have_tcoll = false; });
  must_refuse("TCOLL=0 (noncollinear DCTA)", [](swg::M1PosInput& m) { m.tcoll = 0; });
  must_refuse("MSC4D mismatch", [](swg::M1PosInput& m) { m.msc4d += 1; });
  must_refuse("IDRAG=2", [](swg::M1PosInput& m) { m.idrag = 2; });
  must_refuse("IWIND=5 without IWCAP=7", [](swg::M1PosInput& m) { m.t.iwcap = 0; });
  must_refuse("IBIPH=2 with triads", [](swg::M1PosInput& m) { m.t.ibiph = 2; });
  must_refuse("ISURF=0 with PHILIM (Q1)", [](swg::M1PosInput& m) { m.t.isurf = 0; m.t.pnums[19] = 0.1f; });
  must_refuse("ISURF=0 with OUTREQ.QB (Q1)", [](swg::M1PosInput& m) { m.t.isurf = 0; m.t.pnums[19] = 1000.f; m.t.out_qb = 1; });
  must_refuse("ITEST=2", [](swg::M1PosInput& m) { m.t.itest = 2; });
  must_refuse("ICUR=1", [](swg::M1PosInput& m) { m.t.icur = 1; });
  must_refuse("VARFR=1", [](swg::M1PosInput& m) { m.varfr = 1; });
  must_refuse("IFRSRF=1", [](swg::M1PosInput& m) { m.ifrsrf = 1; });
  must_refuse("ITRIAD=2 (not ported)", [](swg::M1PosInput& m) { m.t.itriad = 2; });
  must_refuse("IQUAD=3 (not ported)", [](swg::M1PosInput& m) { m.t.iquad = 3; });
  must_refuse("pure transport (no M1b physics)", [](swg::M1PosInput& m) {
    m.t.kspher = 0; m.t.ibot = 0; m.t.isurf = 0; m.t.iwind = 0; m.t.iwcap = 0; m.t.iquad = 0; m.t.itriad = 0; m.t.ladds = 0;
  });

  // 4. Review §3.4 unfixtured arms: each refused with its own reason (fail-first: main admitted every one of them)
  auto refuse_why = [&](const char* label, const char* reason, auto mutate) {
    swg::M1PosInput m = base.in;
    mutate(m);
    std::string w;
    const bool adm = swg::m1pos_admissible(m, &w);
    check(!adm && w.find(reason) != std::string::npos, std::string("§3.4 must refuse ") + label + " with '" + reason + "', got " +
                                                         (adm ? "ADMITTED" : "'" + w + "'"));
    std::printf("{\"arm\":%s,\"refused\":%s,\"reason\":%s}\n", json_str(label).c_str(), adm ? "false" : "true",
                json_str(w).c_str());
  };
  std::vector<float> arm_ac1(base.ac2.size(), 0.f);
  refuse_why("PNUMS(30) under-relaxation", "PNUMS(30)", [](swg::M1PosInput& m) { m.t.pnums[29] = 0.05f; });
  refuse_why("spherical x IQUAD=51", "IQUAD=51", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 51; m.have_xnl_iq_search = true; m.xnl_iq_search = 0;
    m.have_xnl_cfg_present = true; m.xnl_cfg_present = 0;
  });
  refuse_why("spherical x PROPSC=3 (S&L)", "PROPSC=3", [&](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.t.nstatc = 1; m.t.propsc = 3;
    m.t.have_rdtim = true; m.t.rdtim = 1.0 / 60.0; m.t.have_dt = true; m.t.dt = 60.0;
    m.t.ac1 = arm_ac1.data(); m.have_wavage = true; m.wavage = 0.f;
  });
  refuse_why("spherical x NSTATC=1", "nonstationary / DYNDEP", [&](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.t.propsc = 1; m.t.nstatc = 1;
    m.t.have_rdtim = true; m.t.rdtim = 1.0 / 60.0; m.t.ac1 = arm_ac1.data();
  });
  refuse_why("spherical x DYNDEP=1", "nonstationary / DYNDEP", [&](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.t.propsc = 1; m.t.nstatc = 1; m.t.dyndep = 1; m.t.itfre = 1;
    m.t.have_rdtim = true; m.t.rdtim = 1.0 / 60.0; m.t.ac1 = arm_ac1.data();
    m.t.pnums[7] = 1.f; m.t.pnums[11] = 1.e-4f; m.t.pnums[12] = 0.f; m.t.pnums[13] = 20.f;
  });
  // Opus v23 Pass-2 P2.6 #1 (lane v24-contracts-docker): the probe above sets NSTATC=1 as well, so a mutant that deletes
  // `|| t.dyndep != 0` from the spherical refusal (m1pos_case.cpp, KSPHER>0 && (NSTATC!=0 || DYNDEP!=0)) survived every
  // shipped test. This STAT-first shape (NSTATC=0, DYNDEP=1, the dispatch-1 state of a COMPUTE STAT -> COMPUTE NONSTAT
  // deck with INPGRID WLEV NONSTAT) reaches the arm through DYNDEP alone; its Cartesian twin below must stay admitted, so
  // the only clause refusing it is the spherical DYNDEP arm (deletion-sensitive by construction). Plain check()s, no
  // "arm" record: test_admit_promote.py pins the exact ordered ADMIT_ARMS manifest of the printed records.
  {
    auto sph_stat_dyndep = [](swg::M1PosInput& m, int32_t kspher) {
      m.t.kspher = kspher; m.t.iquad = 0; m.t.propsc = 1; m.t.nstatc = 0; m.t.dyndep = 1; m.t.itfre = 1;
      m.t.pnums[7] = 1.f; m.t.pnums[11] = 1.e-4f; m.t.pnums[12] = 0.f; m.t.pnums[13] = 20.f;
    };
    swg::M1PosInput sph = base.in, cart = base.in;
    sph_stat_dyndep(sph, 1);
    sph_stat_dyndep(cart, 0);
    std::string ws, wc;
    const bool sph_adm = swg::m1pos_admissible(sph, &ws);
    check(!sph_adm && ws.find("nonstationary / DYNDEP") != std::string::npos,
          "P2.6 #1: spherical x DYNDEP=1 with NSTATC=0 (STAT-first) must be refused by the spherical DYNDEP arm, got " +
              (sph_adm ? std::string("ADMITTED") : "'" + ws + "'"));
    check(swg::m1pos_admissible(cart, &wc),
          "P2.6 #1: Cartesian twin of the STAT-first DYNDEP=1 probe (NSTATC=0, KSPHER=0) must stay admitted: " + wc);
  }
  refuse_why("XNL IQUAD=51 x NSTATC=1", "IQUAD=51/52/53", [&](swg::M1PosInput& m) {
    m.t.iquad = 51; m.t.nstatc = 1; m.t.have_rdtim = true; m.t.rdtim = 1.0 / 60.0;
    m.t.ac1 = arm_ac1.data(); m.have_xnl_iq_search = true; m.xnl_iq_search = 0;
    m.have_xnl_cfg_present = true; m.xnl_cfg_present = 0;
  });
  refuse_why("XNL IQUAD=51 x ICOND=4", "IQUAD=51/52/53", [](swg::M1PosInput& m) {
    m.t.iquad = 51; m.t.icond = 4; m.have_xnl_iq_search = true; m.xnl_iq_search = 0;
    m.have_xnl_cfg_present = true; m.xnl_cfg_present = 0;
  });
  // (the former arm "composed LADDS=1 coastal+wind+NL" is the registered ds_har composition since Sol #4; its place
  //  in the 9-arm census is taken by the nearest unlisted composition: the same deck with LTA instead of DCTA)
  refuse_why("composed LADDS=1 SBOT+SURF+WIND+QUAD+LTA (unlisted)", "LADDS=1", [](swg::M1PosInput& m) {
    m.t.itriad = 1; m.t.ladds = 1;  // PTRIAD(10) = 1 in the base: a valid LTA arm
  });
  refuse_why("hosted spherical LADDS=1", "LADDS=1", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.t.itriad = 0; m.t.ibot = 0; m.t.isurf = 0; m.t.pnums[19] = 1.e22f; m.t.ladds = 1;
  });
  refuse_why("ITRIAD=5 without exported MSC4D", "MSC4D", [](swg::M1PosInput& m) { m.have_msc4d = false; });
  refuse_why("unexported NBSPEC (older capsule)", "NBSPEC", [](swg::M1PosInput& m) { m.have_nbspec = false; });
  refuse_why("NBSPEC < 0", "NBSPEC", [](swg::M1PosInput& m) { m.nbspec = -1; });
  refuse_why("BNAUT outside {0,1}", "BNAUT", [](swg::M1PosInput& m) { m.bnaut = 2; });

  auto admit_shape = [&](const char* label, auto mutate) {
    swg::M1PosInput m = base.in;
    mutate(m);
    std::string w;
    check(swg::m1pos_admissible(m, &w), std::string("fixtured shape must stay admitted: ") + label + ": " + w);
  };
  admit_shape("haringvliet01 shape (Cartesian SBOT+SURF+WIND+QUAD+DCTA, LADDS=0)", [](swg::M1PosInput&) {});
  admit_shape("canairy shape (spherical, IQUAD=0, BSBT, NAUTICAL)", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.bnaut = 1;
  });
  admit_shape("spherical x IQUAD=2 DIA (promoted v2.3.0)", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 2; m.t.propsc = 1; m.bnaut = 1;
  });
  admit_shape("spherical x SORDUP (promoted v2.3.0)", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.t.propsc = 2; m.bnaut = 1;
  });
  admit_shape("spherical x SORDUP x IQUAD=2 DIA (promoted v2.3.0)", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 2; m.t.propsc = 2; m.bnaut = 1;
  });
  admit_shape("older capsule without BNAUT", [](swg::M1PosInput& m) { m.have_bnaut = false; });
  admit_shape("NBSPEC=0 exported", [](swg::M1PosInput& m) { m.nbspec = 0; });
  admit_shape("m1b_wind_cap LADDS=1 shape (Cartesian SORDUP WIND+WCAP, IBOT=0)", [](swg::M1PosInput& m) {
    m.t.propsc = 2; m.t.ibot = 0; m.t.isurf = 0; m.t.pnums[19] = 1.e22f; m.t.iquad = 0; m.t.itriad = 0; m.t.ladds = 1;
  });
  admit_shape("m1b_sbot LADDS=1 shape (Cartesian SORDUP SBOT, IBOT=1 VARFR=0)", [](swg::M1PosInput& m) {
    m.t.propsc = 2; m.t.isurf = 0; m.t.pnums[19] = 1.e22f; m.t.iwind = 0; m.t.iwcap = 0; m.t.iquad = 0; m.t.itriad = 0; m.t.ladds = 1;
  });

  // 6a. Sol #4 (lane m1b-admit-promote): the registered serial-ADDDIS compositions are admitted; every neighbouring
  //     unlisted composition and every unfixtured arm on top of a registered one is refused with its own reason.
  admit_shape("ds_har/ds_fix/ds_mart/surfspot LADDS=1 shape (Cartesian SORDUP SBOT+SURF+WIND+QUAD+DCTA, IBOT=1 VARFR=0)",
              [](swg::M1PosInput& m) { m.t.propsc = 2; m.t.ladds = 1; });
  admit_shape("ds_nest LADDS=1 shape (spherical BSBT SBOT+SURF+WIND+DCTA, IBOT=1 VARFR=0, NAUTICAL)", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.propsc = 1; m.t.iquad = 0; m.bnaut = 1; m.t.ladds = 1;
  });
  admit_shape("m1b_nl_triad LADDS=1 shape (Cartesian SORDUP SURF+QUAD+DCTA, IBOT=0)", [](swg::M1PosInput& m) {
    m.t.propsc = 2; m.t.ibot = 0; m.t.iwind = 0; m.t.iwcap = 0; m.t.ladds = 1;
  });
  // lane m3-stage1-seal (D-CANAIRY-DISSURF + Pass-1 A1): exact 3 proven Cartesian BSBT tuples ONLY:
  //   (IBOT=1, VARFR=0) and (IBOT in {2,3}, VARFR=1)
  auto set_varfr_bot = [](swg::M1PosInput& m, int32_t ibot, int32_t varfr) {
    m.t.ibot = ibot;
    m.pbot = {0.f, 0.015f, 0.038f, -0.08f, 0.05f, 2.65f, 0.0001f, 10.f, 30.f};
    m.varfr = varfr;
    if (varfr == 1) { m.have_jfrc2 = true; m.jfrc2 = 30; }
  };
  admit_shape("m3_ladds_dissurf shape (Cartesian BSBT SBOT+SURF+WIND+DCTA, IBOT=1 VARFR=0)", [](swg::M1PosInput& m) {
    m.t.propsc = 1; m.t.iquad = 0; m.t.ladds = 1; m.t.ibot = 1; m.varfr = 0;
  });
  admit_shape("m3_ladds_dissurf shape (Cartesian BSBT SBOT+SURF+WIND+DCTA, IBOT=2 Collins VARFR=1)", [&](swg::M1PosInput& m) {
    m.t.propsc = 1; m.t.iquad = 0; m.t.ladds = 1; set_varfr_bot(m, 2, 1);
  });
  admit_shape("m3_ladds_dissurf shape (Cartesian BSBT SBOT+SURF+WIND+DCTA, IBOT=3 Madsen VARFR=1)", [&](swg::M1PosInput& m) {
    m.t.propsc = 1; m.t.iquad = 0; m.t.ladds = 1; set_varfr_bot(m, 3, 1);
  });
  // Cartesian SORDUP SBOT-only VARFR=1 (m3_ibot2_collins_varfr / m3_ibot3_madsen_varfr)
  admit_shape("m3_ibot2_collins_varfr shape (Cartesian SORDUP LADDS=1 SBOT IBOT=2 VARFR=1)", [&](swg::M1PosInput& m) {
    m.t.propsc = 2; m.t.isurf = 0; m.t.pnums[19] = 1.e22f; m.t.out_qb = 0; m.t.iwind = 0; m.t.iwcap = 0; m.t.iquad = 0;
    m.t.itriad = 0; m.t.ladds = 1; set_varfr_bot(m, 2, 1);
  });
  admit_shape("m3_ibot3_madsen_varfr shape (Cartesian SORDUP LADDS=1 SBOT IBOT=3 VARFR=1)", [&](swg::M1PosInput& m) {
    m.t.propsc = 2; m.t.isurf = 0; m.t.pnums[19] = 1.e22f; m.t.out_qb = 0; m.t.iwind = 0; m.t.iwcap = 0; m.t.iquad = 0;
    m.t.itriad = 0; m.t.ladds = 1; set_varfr_bot(m, 3, 1);
  });
  int ladds_arms = 0;
  auto ladds_arm = [&](const char* label, const char* reason, auto mutate) {
    swg::M1PosInput m = base.in;
    mutate(m);
    std::string w;
    const bool adm = swg::m1pos_admissible(m, &w);
    check(!adm && w.find(reason) != std::string::npos, std::string("Sol #4 must refuse ") + label + " with '" + reason + "', got " +
                                                         (adm ? "ADMITTED" : "'" + w + "'"));
    std::printf("{\"ladds_arm\":%s,\"refused\":%s,\"reason\":%s}\n", json_str(label).c_str(), adm ? "false" : "true",
                json_str(w).c_str());
    ++ladds_arms;
  };
  ladds_arm("Cartesian LADDS=1 QUAD+DCTA (no fixture)", "LADDS=1", [](swg::M1PosInput& m) {
    m.t.ibot = 0; m.t.isurf = 0; m.t.pnums[19] = 1.e22f; m.t.out_qb = 0; m.t.iwind = 0; m.t.iwcap = 0; m.t.ladds = 1;
  });
  ladds_arm("Cartesian LADDS=1 SURF+WIND+QUAD+DCTA (no SBOT)", "LADDS=1", [](swg::M1PosInput& m) { m.t.ibot = 0; m.t.ladds = 1; });
  ladds_arm("Cartesian LADDS=1 SBOT+SURF+QUAD+DCTA (no WIND)", "LADDS=1", [](swg::M1PosInput& m) {
    m.t.iwind = 0; m.t.iwcap = 0; m.t.ladds = 1;
  });
  ladds_arm("Cartesian LADDS=1 SBOT+SURF+WIND (no triads, no QUAD)", "LADDS=1",
            [](swg::M1PosInput& m) { m.t.iquad = 0; m.t.itriad = 0; m.t.ladds = 1; });
  ladds_arm("Cartesian LADDS=1 SURF+WIND+QUAD+LTA", "LADDS=1", [](swg::M1PosInput& m) {
    m.t.ibot = 0; m.t.itriad = 1; m.t.ladds = 1;
  });
  ladds_arm("spherical LADDS=1 SBOT+SURF+WIND+QUAD+DCTA (IQUAD=2)", "LADDS=1", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.bnaut = 1; m.t.ladds = 1;
  });
  ladds_arm("spherical LADDS=1 SBOT+SURF+WIND+DCTA with SORDUP", "LADDS=1", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.t.propsc = 2; m.bnaut = 1; m.t.ladds = 1;
  });
  ladds_arm("spherical LADDS=1 SBOT+SURF+WIND+LTA", "LADDS=1", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.t.itriad = 1; m.bnaut = 1; m.t.ladds = 1;
  });
  ladds_arm("spherical LADDS=1 SBOT+SURF+WIND (no triads)", "LADDS=1", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.t.itriad = 0; m.bnaut = 1; m.t.ladds = 1;
  });
  ladds_arm("spherical LADDS=1 SURF+WIND+DCTA (no SBOT)", "LADDS=1", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.t.ibot = 0; m.bnaut = 1; m.t.ladds = 1;
  });
  ladds_arm("spherical LADDS=1 SURF+QUAD+DCTA (nl_triad set, IQUAD=2)", "LADDS=1", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.ibot = 0; m.t.iwind = 0; m.t.iwcap = 0; m.t.ladds = 1;
  });
  ladds_arm("Cartesian LADDS=1 registered set with PNUMS(30)=0.05", "PNUMS(30)", [](swg::M1PosInput& m) {
    m.t.propsc = 2; m.t.pnums[29] = 0.05f; m.t.ladds = 1;
  });
  ladds_arm("spherical LADDS=1 registered set with PNUMS(30)=0.05", "PNUMS(30)", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.bnaut = 1; m.t.pnums[29] = 0.05f; m.t.ladds = 1;
  });
  ladds_arm("Cartesian LADDS=1 registered set without exported MSC4D", "MSC4D", [](swg::M1PosInput& m) {
    m.t.propsc = 2; m.have_msc4d = false; m.t.ladds = 1;
  });
  ladds_arm("spherical LADDS=1 registered set without exported MSC4D", "MSC4D", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.bnaut = 1; m.have_msc4d = false; m.t.ladds = 1;
  });
  ladds_arm("spherical LADDS=1 registered set without exported NBSPEC", "NBSPEC", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.bnaut = 1; m.have_nbspec = false; m.t.ladds = 1;
  });
  ladds_arm("Cartesian LADDS=1 nl_triad set with NBSPEC < 0", "NBSPEC", [](swg::M1PosInput& m) {
    m.t.propsc = 2; m.t.ibot = 0; m.t.iwind = 0; m.t.iwcap = 0; m.nbspec = -1; m.t.ladds = 1;
  });
  ladds_arm("spherical LADDS=1 registered set with BNAUT=2", "BNAUT", [](swg::M1PosInput& m) {
    m.t.kspher = 1; m.t.iquad = 0; m.bnaut = 2; m.t.ladds = 1;
  });
  check(ladds_arms == 18, "Sol #4 ladds_arm census");
  // lane m3-varcf-b2 + m3-stage1-seal Pass-1 A1: exact (terms, kspher, PROPSC, IBOT, VARFR) LADDS=1 allowlist checks
  auto sph_sbot = [&](swg::M1PosInput& m, int32_t ibot, int32_t varfr) {
    m.t.kspher = 1; m.t.propsc = 1; m.t.iquad = 0; m.t.isurf = 0; m.t.iwind = 0; m.t.iwcap = 0; m.t.itriad = 0;
    m.t.pnums[19] = 1.e22f; m.t.out_qb = 0; m.bnaut = 1; m.t.ladds = 1;
    set_varfr_bot(m, ibot, varfr);
  };
  admit_shape("m3_ibot2_sph_varfr shape (spherical BSBT LADDS=1 SBOT IBOT=2 VARFR=1)",
              [&](swg::M1PosInput& m) { sph_sbot(m, 2, 1); });
  admit_shape("m3_ibot3_sph_varfr shape (spherical BSBT LADDS=1 SBOT IBOT=3 VARFR=1)",
              [&](swg::M1PosInput& m) { sph_sbot(m, 3, 1); });
  refuse_why("spherical LADDS=1 SBOT-only with IBOT=1 (unfixtured)", "LADDS=1",
             [&](swg::M1PosInput& m) { sph_sbot(m, 1, 0); });
  // Pass-1 A1 release-negative refusals: unfixtured (PROPSC, IBOT, VARFR) tuples MUST be refused!
  refuse_why("A1(a) Cartesian m3_ladds_dissurf with fixed-friction Collins (IBOT=2, VARFR=0, PROPSC=1)", "LADDS=1",
             [&](swg::M1PosInput& m) { m.t.propsc = 1; m.t.iquad = 0; m.t.ladds = 1; set_varfr_bot(m, 2, 0); });
  refuse_why("A1(a2) Cartesian m3_ladds_dissurf with fixed-friction Madsen (IBOT=3, VARFR=0, PROPSC=1)", "LADDS=1",
             [&](swg::M1PosInput& m) { m.t.propsc = 1; m.t.iquad = 0; m.t.ladds = 1; set_varfr_bot(m, 3, 0); });
  refuse_why("A1(b) Cartesian m3_ladds_dissurf with SORDUP (IBOT=1, VARFR=0, PROPSC=2)", "LADDS=1",
             [&](swg::M1PosInput& m) { m.t.propsc = 2; m.t.iquad = 0; m.t.ladds = 1; m.t.ibot = 1; m.varfr = 0; });
  refuse_why("A1(b2) Cartesian m3_ladds_dissurf Collins+VARFR with SORDUP (IBOT=2, VARFR=1, PROPSC=2)", "LADDS=1",
             [&](swg::M1PosInput& m) { m.t.propsc = 2; m.t.iquad = 0; m.t.ladds = 1; set_varfr_bot(m, 2, 1); });
  refuse_why("A1(c) spherical ds_nest with Collins VARFR=1 (IBOT=2)", "LADDS=1",
             [&](swg::M1PosInput& m) { m.t.kspher = 1; m.t.propsc = 1; m.t.iquad = 0; m.bnaut = 1; m.t.ladds = 1; set_varfr_bot(m, 2, 1); });
  refuse_why("A1(c2) spherical ds_nest with Madsen VARFR=0 (IBOT=3)", "LADDS=1",
             [&](swg::M1PosInput& m) { m.t.kspher = 1; m.t.propsc = 1; m.t.iquad = 0; m.bnaut = 1; m.t.ladds = 1; set_varfr_bot(m, 3, 0); });
  refuse_why("A1(c3) Cartesian ds_har SORDUP with Collins VARFR=1 (IBOT=2)", "LADDS=1",
             [&](swg::M1PosInput& m) { m.t.propsc = 2; m.t.ladds = 1; set_varfr_bot(m, 2, 1); });
  refuse_why("A1(d) spherical SBOT-only IBOT=2 with constant friction (VARFR=0)", "LADDS=1",
             [&](swg::M1PosInput& m) { sph_sbot(m, 2, 0); });
  refuse_why("A1(d2) spherical SBOT-only IBOT=3 with constant friction (VARFR=0)", "LADDS=1",
             [&](swg::M1PosInput& m) { sph_sbot(m, 3, 0); });
  refuse_why("A1(d3) Cartesian SBOT-only IBOT=2 with constant friction (VARFR=0)", "LADDS=1",
             [&](swg::M1PosInput& m) {
               m.t.propsc = 2; m.t.isurf = 0; m.t.pnums[19] = 1.e22f; m.t.out_qb = 0; m.t.iwind = 0; m.t.iwcap = 0;
               m.t.iquad = 0; m.t.itriad = 0; m.t.ladds = 1; set_varfr_bot(m, 2, 0);
             });

  // 6a-spb. Lane m3-nstat-fullphys (SP-B): release m1pos_admissible refusal (even with SWG_ADMIT=implemented in env!)
  //         + lane-level (GpuImplemented) positive & negative matrix (incl. A1 shared predicate & A2 WAVAGE fail-closed).
  {
    ::setenv("SWG_ADMIT", "implemented", 1);
    std::vector<float> spb_ac1(base.ac2.size(), 0.f);
    auto set_nstat = [&](swg::M1PosInput& m, bool with_ac1 = true, bool with_dt = false) {
      m.t.nstatc = 1;
      m.t.have_rdtim = true;
      m.t.rdtim = 1.0 / 60.0;
      m.t.ac1 = with_ac1 ? spb_ac1.data() : nullptr;
      if (with_dt) { m.t.have_dt = true; m.t.dt = 60.0; }
    };
    auto set_dyndep = [&](swg::M1PosInput& m) {
      set_nstat(m, true, false);
      m.t.dyndep = 1;
      m.t.itfre = 1;
      m.t.pnums[6] = 0.5f;
      m.t.pnums[7] = 1.f;
      m.t.pnums[11] = 1.e-4f;
      m.t.pnums[12] = 0.f;
      m.t.pnums[13] = 20.f;
    };
    auto set_sl = [&](swg::M1PosInput& m, bool with_ac1 = true, bool with_dt = true, bool with_wavage = true, float wv = 0.f) {
      set_nstat(m, with_ac1, with_dt);
      m.t.propsc = 3;
      m.have_wavage = with_wavage;
      m.wavage = wv;
    };
    auto spb_admit_shape = [&](const char* label, auto mutate) {
      swg::M1PosInput m = base.in;
      mutate(m);
      std::string wr, wl;
      // v2.3.0 promoted SP-B: BOTH release m1pos_admissible AND lane-level GpuImplemented MUST admit valid SP-B shapes!
      const bool rel_adm = swg::m1pos_admissible(m, &wr);
      check(rel_adm, std::string("SP-B promoted release m1pos_admissible must admit ") + label + ": " + wr);
      const bool lane_adm = swg::m1pos_admissible_for_status(m, swg::FeatureStatus::GpuImplemented, &wl);
      check(lane_adm, std::string("SP-B lane GpuImplemented must admit ") + label + ": " + wl);
    };
    spb_admit_shape("SP-B NSTATC=1 BSBT fullphys ITERMX=5", [&](swg::M1PosInput& m) { set_nstat(m); });
    spb_admit_shape("SP-B NSTATC=1 BSBT fullphys ITERMX=1 (no AC1)", [&](swg::M1PosInput& m) {
      set_nstat(m, false);
      m.t.itermx = 1;
    });
    spb_admit_shape("SP-B stationary ICOND=4 hotstart BSBT", [](swg::M1PosInput& m) { m.t.icond = 4; });
    spb_admit_shape("SP-B stationary ICOND=4 hotstart SORDUP", [](swg::M1PosInput& m) { m.t.icond = 4; m.t.propsc = 2; });
    spb_admit_shape("SP-B nonstationary ICOND=4 BSBT", [&](swg::M1PosInput& m) { set_nstat(m); m.t.icond = 4; });
    spb_admit_shape("SP-B DYNDEP=1 + ITFRE=1 SWSIP", [&](swg::M1PosInput& m) { set_dyndep(m); });
    spb_admit_shape("SP-B PROPSC=3 S&L fullphys (WAVAGE=0 exported)", [&](swg::M1PosInput& m) { set_sl(m); });

    // Critique #12 #2: XNL (IQUAD=51/52/53) x SP-B MUST stay refused at FeatureStatus::GpuValidated!
    for (int32_t iq : {51, 52, 53}) {
      auto xnl_spb_rel_refuse = [&](const char* tag, bool lane_also_refuses, auto mutate) {
        swg::M1PosInput m = base.in;
        m.t.iquad = iq;
        m.have_xnl_iq_search = true;
        m.xnl_iq_search = 0;
        m.have_xnl_cfg_present = true;
        m.xnl_cfg_present = 0;
        mutate(m);
        std::string wr, wl;
        const bool rel_adm = swg::m1pos_admissible(m, &wr);
        check(!rel_adm && wr.find("IQUAD=51/52/53") != std::string::npos,
              std::string("XNL IQ=") + std::to_string(iq) + " " + tag + " release MUST refuse, got " +
                  (rel_adm ? "ADMITTED" : "'" + wr + "'"));
        const bool lane_adm = swg::m1pos_admissible_for_status(m, swg::FeatureStatus::GpuImplemented, &wl);
        if (lane_also_refuses)
          check(!lane_adm, std::string("XNL IQ=") + std::to_string(iq) + " " + tag + " lane MUST refuse: " + wl);
        else
          check(lane_adm, std::string("XNL IQ=") + std::to_string(iq) + " " + tag + " lane keeps validation admit: " + wl);
      };
      xnl_spb_rel_refuse("NSTATC=1", false, [&](swg::M1PosInput& m) { set_nstat(m); });
      xnl_spb_rel_refuse("ICOND=4", false, [](swg::M1PosInput& m) { m.t.icond = 4; });
      xnl_spb_rel_refuse("DYNDEP=1", true, [&](swg::M1PosInput& m) { set_dyndep(m); });
      xnl_spb_rel_refuse("PROPSC=3", true, [&](swg::M1PosInput& m) { set_sl(m); });
    }

    auto spb_refuse = [&](const char* label, const char* sub, auto mutate) {
      swg::M1PosInput m = base.in;
      mutate(m);
      std::string w;
      const bool adm = swg::m1pos_admissible_for_status(m, swg::FeatureStatus::GpuImplemented, &w);
      check(!adm && w.find(sub) != std::string::npos,
            std::string("SP-B must refuse ") + label + " with '" + sub + "', got " + (adm ? "ADMITTED" : "'" + w + "'"));
    };
    spb_refuse("PROPSC=2 (SORDUP) with NSTATC=1", "SORDUP", [&](swg::M1PosInput& m) { set_nstat(m); m.t.propsc = 2; });
    spb_refuse("PROPSC=3 (S&L) with NSTATC=0", "S&L", [](swg::M1PosInput& m) { m.t.propsc = 3; });
    spb_refuse("NSTATC=1 with RDTIM <= 0", "RDTIM", [&](swg::M1PosInput& m) { set_nstat(m); m.t.rdtim = 0.0; });
    spb_refuse("NSTATC=1 ITERMX>1 missing AC1", "AC1", [&](swg::M1PosInput& m) { set_nstat(m, false); });
    spb_refuse("PROPSC=3 missing AC1 even when ITERMX=1", "AC1", [&](swg::M1PosInput& m) {
      set_sl(m, false, true);
      m.t.itermx = 1;
    });
    spb_refuse("PROPSC=3 missing DT", "DT", [&](swg::M1PosInput& m) { set_sl(m, true, false); });
    spb_refuse("DYNDEP=1 with ITFRE=0", "ITFRE /= 1", [&](swg::M1PosInput& m) { set_dyndep(m); m.t.itfre = 0; });
    spb_refuse("DYNDEP=1 with PNUMS(8)=2 (explicit SOLMT1)", "PNUMS(8)", [&](swg::M1PosInput& m) {
      set_dyndep(m);
      m.t.pnums[7] = 2.f;
    });
    spb_refuse("DYNDEP=1 with PNUMS(12)<=0", "PNUMS(12)", [&](swg::M1PosInput& m) { set_dyndep(m); m.t.pnums[11] = 0.f; });
    spb_refuse("DYNDEP=1 with PNUMS(13)/=0", "PNUMS(13)", [&](swg::M1PosInput& m) { set_dyndep(m); m.t.pnums[12] = 1.f; });
    spb_refuse("DYNDEP=1 with PNUMS(14)<1", "PNUMS(14)", [&](swg::M1PosInput& m) { set_dyndep(m); m.t.pnums[13] = 0.f; });
    // Critic Pass-1 A2: WAVAGE fail-closed for PROPSC=3 (missing export, WAVAGE > 0, negative, NaN)
    spb_refuse("PROPSC=3 missing WAVAGE export", "WAVAGE", [&](swg::M1PosInput& m) { set_sl(m, true, true, false, 0.f); });
    spb_refuse("PROPSC=3 with anti-GSE WAVAGE > 0", "WAVAGE > 0", [&](swg::M1PosInput& m) { set_sl(m, true, true, true, 43200.f); });
    spb_refuse("PROPSC=3 with negative WAVAGE", "WAVAGE", [&](swg::M1PosInput& m) { set_sl(m, true, true, true, -1.f); });
    spb_refuse("PROPSC=3 with NaN WAVAGE", "WAVAGE", [&](swg::M1PosInput& m) {
      set_sl(m, true, true, true, std::nanf(""));
    });
    // spherical x PROPSC=3: supported at kernel level, refused at admission (no spherical S&L fixture)
    {
      swg::M1PosInput m = base.in;
      set_sl(m);
      m.t.kspher = 1;
      m.t.iquad = 0;
      std::string ws, wa;
      check(swg::m1pos_supported(m, &ws), "SP-B spherical x PROPSC=3 must be m1pos_supported: " + ws);
      check(!swg::m1pos_admissible_for_status(m, swg::FeatureStatus::GpuImplemented, &wa) && wa.find("S&L") != std::string::npos,
            "SP-B spherical x PROPSC=3 must be refused by m1pos_admissible: " + wa);
    }
    // Promoted m1a_nonstat2 step 2 shape (NSTATC=1, ICOND=4, PROPSC=1, pure transport): MUST stay on TransportSession!
    {
      swg::M1PosInput m = base.in;
      set_nstat(m);
      m.t.icond = 4;
      m.t.kspher = 0; m.t.ibot = 0; m.t.isurf = 0; m.t.iwind = 0; m.t.iwcap = 0; m.t.iquad = 0; m.t.itriad = 0; m.t.ladds = 0;
      m.t.pnums[19] = 1000.f;
      std::string w;
      check(!swg::m1pos_admissible_for_status(m, swg::FeatureStatus::GpuImplemented, &w) &&
                w.find("nonstationary") != std::string::npos && w.find("use transport slice") != std::string::npos,
            "m1a_nonstat2 step-2 pure transport (NSTATC=1, ICOND=4) must still defer to transport slice, got '" + w + "'");
    }
    // 6a-v24-komen. v2.4.0 promoted GEN3 KOMEN (IWIND=3, IWCAP=1): plain KOMEN admitted under GpuValidated AND
    // GpuImplemented; Opus N1 (IWIND=3 && IQUAD=0) and all unpromoted KOMEN combinations refused fail-closed.
    {
      auto make_komen = [&]() {
        swg::M1PosInput m = base.in;
        m.t.iwind = 3;
        m.t.iwcap = 1;
        m.t.iquad = 2;
        m.idrag = 1;
        m.pwcap[0] = 2.36e-5f;
        m.pwcap[1] = 3.02e-3f;
        return m;
      };
      auto komen_admit = [&](const char* label, auto mutate) {
        swg::M1PosInput m = make_komen();
        mutate(m);
        std::string wr, wl;
        check(swg::m1pos_admissible(m, &wr), std::string("v2.4 KOMEN release must admit ") + label + ": " + wr);
        check(swg::m1pos_admissible_for_status(m, swg::FeatureStatus::GpuImplemented, &wl),
              std::string("v2.4 KOMEN lane must admit ") + label + ": " + wl);
      };
      komen_admit("Cartesian stationary SORDUP", [](swg::M1PosInput& m) { m.t.propsc = 2; });
      komen_admit("Cartesian stationary BSBT", [](swg::M1PosInput& m) { m.t.propsc = 1; });
      komen_admit("Cartesian stationary ICOND=4 hotstart", [](swg::M1PosInput& m) { m.t.icond = 4; });
      komen_admit("Cartesian NSTATC=1 BSBT", [&](swg::M1PosInput& m) { set_nstat(m); });
      komen_admit("Cartesian NSTATC=1 PROPSC=3 S&L + DYNDEP=1", [&](swg::M1PosInput& m) {
        set_dyndep(m);
        set_sl(m);
      });
      komen_admit("spherical stationary SORDUP", [](swg::M1PosInput& m) {
        m.t.kspher = 1; m.t.propsc = 2; m.bnaut = 1;
      });
      komen_admit("spherical stationary BSBT", [](swg::M1PosInput& m) {
        m.t.kspher = 1; m.t.propsc = 1; m.bnaut = 1;
      });

      // Opus Pass-1 N1: IWIND=3 && IQUAD=0 MUST be refused in m1pos_supported AND both admission levels!
      {
        swg::M1PosInput m = make_komen();
        m.t.iquad = 0;
        std::string ws, wr, wl;
        check(!swg::m1pos_supported(m, &ws) && ws.find("GEN3 KOMEN (IWIND=3) with IQUAD=0") != std::string::npos,
              "N1: m1pos_supported must refuse IWIND=3 && IQUAD=0, got '" + ws + "'");
        check(!swg::m1pos_admissible(m, &wr) && wr.find("IQUAD=0") != std::string::npos,
              "N1: release m1pos_admissible must refuse IWIND=3 && IQUAD=0, got '" + wr + "'");
        check(!swg::m1pos_admissible_for_status(m, swg::FeatureStatus::GpuImplemented, &wl) && wl.find("IQUAD=0") != std::string::npos,
              "N1: lane GpuImplemented must refuse IWIND=3 && IQUAD=0, got '" + wl + "'");
      }

      auto komen_refuse_both = [&](const char* label, const char* sub, auto mutate) {
        swg::M1PosInput m = make_komen();
        mutate(m);
        std::string wr, wl;
        const bool ar = swg::m1pos_admissible(m, &wr);
        const bool al = swg::m1pos_admissible_for_status(m, swg::FeatureStatus::GpuImplemented, &wl);
        check(!ar && wr.find(sub) != std::string::npos,
              std::string("v2.4 KOMEN release must refuse ") + label + " with '" + sub + "', got " +
                  (ar ? "ADMITTED" : "'" + wr + "'"));
        check(!al && wl.find(sub) != std::string::npos,
              std::string("v2.4 KOMEN lane must refuse ") + label + " with '" + sub + "', got " +
                  (al ? "ADMITTED" : "'" + wl + "'"));
      };
      komen_refuse_both("XNL IQUAD=51 x KOMEN", "IQUAD=51/52/53", [](swg::M1PosInput& m) {
        m.t.iquad = 51; m.have_xnl_iq_search = true; m.xnl_iq_search = 0;
        m.have_xnl_cfg_present = true; m.xnl_cfg_present = 0;
      });
      komen_refuse_both("DRAG FIT (IDRAG=2)", "IDRAG", [](swg::M1PosInput& m) { m.idrag = 2; });
      komen_refuse_both("AGROW (PWIND(31) > 1e-20)", "SWIND0", [](swg::M1PosInput& m) { m.pwind[30] = 0.0015f; });
      komen_refuse_both("LADDS=1 x KOMEN", "LADDS=1", [](swg::M1PosInput& m) { m.t.propsc = 2; m.t.ladds = 1; });
      komen_refuse_both("IWIND=3 && IWCAP=7", "IWIND=5 requires IWCAP=7", [](swg::M1PosInput& m) { m.t.iwcap = 7; });
      komen_refuse_both("IWIND=3 && IWCAP=0", "IWIND=3 requires IWCAP=1", [](swg::M1PosInput& m) { m.t.iwcap = 0; });
      komen_refuse_both("IWIND=0 && IWCAP=1", "IWIND=3 requires IWCAP=1", [](swg::M1PosInput& m) { m.t.iwind = 0; });
      // spherical x KOMEN x (NSTATC=1 | DYNDEP=1): refused at GpuValidated by clause 3
      {
        swg::M1PosInput m1 = make_komen(), m2 = make_komen();
        m1.t.kspher = 1; set_nstat(m1);
        m2.t.kspher = 1; m2.t.dyndep = 1; m2.t.itfre = 1;
        m2.t.pnums[7] = 1.f; m2.t.pnums[11] = 1.e-4f; m2.t.pnums[12] = 0.f; m2.t.pnums[13] = 20.f;
        std::string w1, w2;
        check(!swg::m1pos_admissible(m1, &w1) && w1.find("nonstationary / DYNDEP") != std::string::npos,
              "v2.4 KOMEN release must refuse spherical x NSTATC=1, got '" + w1 + "'");
        check(!swg::m1pos_admissible(m2, &w2) && w2.find("nonstationary / DYNDEP") != std::string::npos,
              "v2.4 KOMEN release must refuse spherical x DYNDEP=1 (NSTATC=0), got '" + w2 + "'");
      }
    }
    ::unsetenv("SWG_ADMIT");
  }

  // 6b. Feature gate per FP profile (lane m1b-admit-promote). Shapes of the fixtured decks: strict build -> admitted at
  //     the release level (gpu-validated) with every row gpu-validated; prod build -> every row gpu-implemented, refused
  //     at the release level, admitted only at the validation level (SWG_ADMIT=implemented in a validation target).
  int gate_probes = 0;
  const std::map<std::string, int64_t> kBase = {{"OPTG", 1},  {"ONED", 0},  {"KREPTX", 0}, {"KSPHER", 0}, {"NSTATC", 0},
                                                {"PROPSC", 2}, {"IWIND", 0}, {"IWCAP", 0},  {"IQUAD", 0},  {"ITRIAD", 0},
                                                {"ISURF", 0},  {"IBOT", 0}};
  auto with = [&](std::initializer_list<std::pair<const std::string, int64_t>> kv) {
    std::map<std::string, int64_t> m = kBase;
    for (const auto& p : kv) m[p.first] = p.second;
    return m;
  };
  auto gate_shape = [&](const char* label, const std::map<std::string, int64_t>& o) {
    const MapOptions mo(o);
    const swg::GateVerdict rel = swg::evaluate_gate(mo, swg::FeatureStatus::GpuValidated);
    const swg::GateVerdict val = swg::evaluate_gate(mo, swg::FeatureStatus::GpuImplemented);
    const swg::FeatureStatus want = kCapped ? swg::FeatureStatus::GpuImplemented : swg::FeatureStatus::GpuValidated;
    bool rows_ok = !rel.rows.empty();
    for (const swg::GateRow& r : rel.rows) rows_ok = rows_ok && r.status == want;
    const bool rel_ok = kCapped ? !rel.gpu_admitted : rel.gpu_admitted;
    check(rows_ok && rel_ok && val.gpu_admitted,
          std::string("gate shape ") + label + " (" + cap_name() + "): release " + gate_json(rel) + " validation " +
              gate_json(val));
    std::printf("{\"gate_shape\":%s,\"release\":%s,\"validation\":%s}\n", json_str(label).c_str(), gate_json(rel).c_str(),
                gate_json(val).c_str());
    ++gate_probes;
  };
  gate_shape("refrac / transport SORDUP stationary", with({}));
  gate_shape("transport BSBT nonstationary (m1a_nonstat2)", with({{"PROPSC", 1}, {"NSTATC", 1}}));
  gate_shape("transport BSBT nonstationary step 2 (m1a_nonstat2 ICOND=4)", with({{"PROPSC", 1}, {"NSTATC", 1}, {"ICOND", 4}}));
  gate_shape("coastal SBOT+SURF+QUAD (m1b_surf)", with({{"IBOT", 1}, {"ISURF", 1}, {"IQUAD", 2}}));
  gate_shape("haringvliet01 (SBOT+SURF+WIND+QUAD+DCTA)",
             with({{"IBOT", 1}, {"ISURF", 1}, {"IQUAD", 2}, {"IWIND", 5}, {"IWCAP", 7}, {"ITRIAD", 5}}));
  gate_shape("canairy parent/nest (spherical BSBT SBOT+SURF+WIND+DCTA)",
             with({{"KSPHER", 1}, {"PROPSC", 1}, {"IBOT", 1}, {"ISURF", 1}, {"IWIND", 5}, {"IWCAP", 7}, {"ITRIAD", 5}}));
  gate_shape("m1b_nl_triad_lta (SURF+QUAD+LTA)", with({{"ISURF", 1}, {"IQUAD", 2}, {"ITRIAD", 1}}));
  // cpu-only rows and structural blockers: refused at BOTH levels in BOTH profiles
  auto gate_refuse = [&](const char* label, const std::map<std::string, int64_t>& o, const char* reason) {
    const MapOptions mo(o);
    const swg::GateVerdict rel = swg::evaluate_gate(mo, swg::FeatureStatus::GpuValidated);
    const swg::GateVerdict val = swg::evaluate_gate(mo, swg::FeatureStatus::GpuImplemented);
    // the reason names the FIRST row that is not admissible: at the validation level that is the cpu-only row in both
    // profiles; at the release level of a prod build the capped gpu-implemented rows come first
    check(!rel.gpu_admitted && !val.gpu_admitted && val.reason.find(reason) != std::string::npos &&
              (kCapped || rel.reason.find(reason) != std::string::npos),
          std::string("gate must refuse ") + label + " with '" + reason + "': release " + gate_json(rel) + " validation " + gate_json(val));
    std::printf("{\"gate_refuse\":%s,\"release\":%s,\"validation\":%s}\n", json_str(label).c_str(), gate_json(rel).c_str(),
                gate_json(val).c_str());
    ++gate_probes;
  };
  // still cpu-only values and structural blockers (refused at BOTH levels in BOTH profiles)
  gate_refuse("KSPHER=2", with({{"KSPHER", 2}}), "grid.spherical=2 is cpu-only");
  gate_refuse("missing NSTATC", [&] { auto m = with({}); m.erase("NSTATC"); return m; }(), "mode.nstatc=-1 is cpu-only");
  gate_refuse("missing OPTG", [&] { auto m = with({}); m.erase("OPTG"); return m; }(), "normalized state has no OPTG");
  gate_refuse("distributed host (PARLL=1)", with({{"PARLL", 1}}), "distributed host");
  gate_refuse("distributed host (NPROC=2)", with({{"NPROC", 2}}), "distributed host");
  gate_refuse("slot 1 not +0", with({{"SLOT1.ZERO", 0}}), "permanent-dry slot 1");
  // lane m3-stage1-seal (L0302 promotion after D-38-B1 closed L0289+L0300): SBOT Collins/Madsen + VARFR are
  // gpu-validated on strict sm_61 (still refused on prod & unvalidated arch via kValidatedCap!).
  gate_shape("IBOT=2 Collins (promoted strict sm_61)", with({{"IBOT", 2}}));
  gate_shape("IBOT=3 Madsen (promoted strict sm_61)", with({{"IBOT", 3}}));
  gate_shape("IBOT=2 + VARFR (promoted strict sm_61)", with({{"IBOT", 2}, {"VARFR", 1}}));
  gate_shape("IBOT=3 + VARFR (m3_ibot3_sph_varfr shape, promoted strict sm_61)",
             with({{"KSPHER", 1}, {"PROPSC", 1}, {"IBOT", 3}, {"VARFR", 1}}));
  gate_shape("VARFR alone (IBOT=1 + VARFR=1 row gate, promoted strict sm_61)", with({{"IBOT", 1}, {"VARFR", 1}}));
  // v2.3.0 promoted rows (SP-B: PROPSC=3, ICOND=4, DYNDEP=1, ITFRE=1; S2: NUMOBS>0, IDIFFR=1):
  // gpu-validated on strict sm_61/sm_120 (still capped & refused on prod / unvalidated arch via kValidatedCap!)
  gate_shape("S&L (PROPSC=3)", with({{"NSTATC", 1}, {"PROPSC", 3}}));
  gate_shape("Hotstart stationary (ICOND=4, NSTATC=0)", with({{"NSTATC", 0}, {"ICOND", 4}}));
  gate_shape("Dynamic depth (DYNDEP=1)", with({{"NSTATC", 1}, {"PROPSC", 1}, {"DYNDEP", 1}}));
  gate_shape("Dynamic depth + ITFRE=1 (DYNDEP=1, ITFRE=1)", with({{"NSTATC", 1}, {"PROPSC", 1}, {"DYNDEP", 1}, {"ITFRE", 1}}));
  gate_shape("obstacles (NUMOBS=1)", with({{"NUMOBS", 1}}));
  gate_shape("diffraction (IDIFFR=1)", with({{"IDIFFR", 1}}));
  // v2.4.0 promoted rows (OPTG=5 unstructured, GEN3 KOMEN IWIND=3 + IWCAP=1):
  // gpu-validated on strict sm_61/sm_120 (still capped & refused on prod / unvalidated arch via kValidatedCap!)
  gate_shape("unstructured grid (OPTG=5)", with({{"OPTG", 5}}));
  gate_shape("Komen whitecapping (IWCAP=1)", with({{"IWCAP", 1}}));
  gate_shape("wind IWIND=3", with({{"IWIND", 3}}));
  auto gate_impl = [&](const char* label, const std::map<std::string, int64_t>& o, const char* reason) {
    const MapOptions mo(o);
    const swg::GateVerdict rel = swg::evaluate_gate(mo, swg::FeatureStatus::GpuValidated);
    const swg::GateVerdict val = swg::evaluate_gate(mo, swg::FeatureStatus::GpuImplemented);
    check(!rel.gpu_admitted && val.gpu_admitted && (kCapped || rel.reason.find(reason) != std::string::npos),
          std::string("gate must hold ") + label + " at gpu-implemented ('" + reason + "'): release " + gate_json(rel) +
              " validation " + gate_json(val));
    std::printf("{\"gate_impl\":%s,\"release\":%s,\"validation\":%s}\n", json_str(label).c_str(), gate_json(rel).c_str(),
                gate_json(val).c_str());
    ++gate_probes;
  };
  // lane stage2-s2-session-glue (M-S2G): remaining Stage-2 structured values (Merge #58 executor via S2Session) are
  // gpu-implemented ONLY (release refuses, validation admits under SWG_ADMIT=implemented; prod/unvalidated arch capped)
  gate_impl("curvilinear grid", with({{"OPTG", 3}}), "grid.type=curvilinear is gpu-implemented");
  gate_impl("1-D grid", with({{"ONED", 1}}), "grid.oned=1 is gpu-implemented");
  gate_impl("repeating x", with({{"KREPTX", 1}}), "grid.repeating_x=1 is gpu-implemented");
  gate_impl("currents (ICUR=1)", with({{"ICUR", 1}}), "current.icur=1 is gpu-implemented");
  gate_impl("set-up (LSETUP=1)", with({{"LSETUP", 1}}), "setup.lsetup=1 is gpu-implemented");
  gate_impl("vegetation (IVEG=1)", with({{"IVEG", 1}}), "vegetation.iveg=1 is gpu-implemented");
  gate_impl("mud (IMUD=1)", with({{"IMUD", 1}}), "mud.imud=1 is gpu-implemented");
  gate_impl("ice (IICE=1)", with({{"IICE", 1}}), "ice.iice=1 is gpu-implemented");
  gate_impl("turbulence (ITURBV=1)", with({{"ITURBV", 1}}), "turbulence.iturbv=1 is gpu-implemented");
  gate_impl("Bragg (IBRAG=1)", with({{"IBRAG", 1}}), "bragg.ibrag=1 is gpu-implemented");
  gate_impl("QC modelling (IQCM=1)", with({{"IQCM", 1}}), "qcm.iqcm=1 is gpu-implemented");
  gate_impl("surf beat (LSRFB=1)", with({{"LSRFB", 1}}), "surfbeat.lsrfb=1 is gpu-implemented");
  gate_impl("IQUAD=1", with({{"IQUAD", 1}}), "quadruplets.iquad=1 is gpu-implemented");
  gate_impl("ITRIAD=2", with({{"ITRIAD", 2}}), "triads.itriad=2 is gpu-implemented");
  gate_impl("ISURF=2", with({{"ISURF", 2}}), "breaking.isurf=2 is gpu-implemented");
  gate_impl("IBOT=4", with({{"IBOT", 4}}), "friction.ibot=4 is gpu-implemented");
  gate_impl("OFF REF (IREFR=0)", with({{"IREFR", 0}}), "propagation.irefr=0 is gpu-implemented");
  gate_impl("GEN1 (IGEN=1)", with({{"IGEN", 1}}), "generation.igen=1 is gpu-implemented");
  gate_impl("alternative wind drag (IDRAG=2 with IWIND=5)", with({{"IWIND", 5}, {"IWCAP", 7}, {"IDRAG", 2}}), "wind.idrag=2 is gpu-implemented");
  gate_impl("alternative biphase (IBIPH=2 with ITRIAD=5)", with({{"ITRIAD", 5}, {"IBIPH", 2}}), "triads.ibiph=2 is gpu-implemented");
  gate_impl("freq-dependent breaking (IFRSRF=1)", with({{"ISURF", 1}, {"IFRSRF", 1}}), "breaking.ifrsrf=1 is gpu-implemented");
  gate_impl("directional breaking (IDISRF=1)", with({{"ISURF", 1}, {"IDISRF", 1}}), "breaking.idisrf=1 is gpu-implemented");
  gate_impl("OFF RESCALE (BRESCL=0)", with({{"BRESCL", 0}}), "limiter.brescl=0 is gpu-implemented");
  // NUMOBS is a presence row: any count > 0 maps to the one "obstacles.numobs=>0" row (promoted v2.3.0 -> want_cap;
  // outside the probe census, which test_admit_promote.py pins at 50)
  {
    const swg::FeatureStatus want_cap = kCapped ? swg::FeatureStatus::GpuImplemented : swg::FeatureStatus::GpuValidated;
    const MapOptions mo(with({{"NUMOBS", 7}}));
    const swg::GateVerdict rel = swg::evaluate_gate(mo, swg::FeatureStatus::GpuValidated);
    int n_obs = 0;
    for (const swg::GateRow& r : rel.rows) {
      if (r.id == "obstacles.numobs") n_obs += (r.value == ">0" && r.status == want_cap) ? 1 : 100;
    }
    check(n_obs == 1 && rel.gpu_admitted == !kCapped,
          "NUMOBS=7 emits exactly one obstacles.numobs=>0 row at validated_cap");
  }
  // Verify propagation.itfre=1 row is emitted alongside depth.dyndep=1 at validated_cap (promoted v2.3.0)
  {
    const swg::FeatureStatus want_cap = kCapped ? swg::FeatureStatus::GpuImplemented : swg::FeatureStatus::GpuValidated;
    const MapOptions mo(with({{"NSTATC", 1}, {"PROPSC", 1}, {"DYNDEP", 1}, {"ITFRE", 1}}));
    const swg::GateVerdict rel = swg::evaluate_gate(mo, swg::FeatureStatus::GpuValidated);
    bool saw_dyndep = false, saw_itfre = false;
    for (const swg::GateRow& r : rel.rows) {
      if (r.id == "depth.dyndep" && r.value == "1" && r.status == want_cap) saw_dyndep = true;
      if (r.id == "propagation.itfre" && r.value == "1" && r.status == want_cap) saw_itfre = true;
    }
    check(saw_dyndep && saw_itfre && rel.gpu_admitted == !kCapped,
          "DYNDEP=1 + ITFRE=1 must emit both depth.dyndep=1 and propagation.itfre=1 at validated_cap");
  }
  check(gate_probes == 50, "gate probe census");

  // 7. §6e validated-arch cap: the gate's cap equals the cap this build must have; every one of the 46 promoted table rows
  //    reaches exactly that status (gpu-validated for a strict build of a validated arch, gpu-implemented otherwise).
  {
    const swg::FeatureStatus want_cap = kCapped ? swg::FeatureStatus::GpuImplemented : swg::FeatureStatus::GpuValidated;
    check(swg::validated_cap() == want_cap, std::string("validated_cap() of this build must be ") + swg::feature_status_name(want_cap) +
                                                " (" + cap_name() + "), got " + swg::feature_status_name(swg::validated_cap()));
    // the 46 promoted (id, value) rows of features.yaml (22 M1 + 3 D-38-B1 + 9 D-M5-ROWS + 3 v2.2.0 XNL + 6 v2.3.0 + 3 v2.4.0),
    // each probed on refrac base
    const std::vector<std::vector<std::pair<const char*, int64_t>>> kRowProbes = {
        {{"PROPSC", 1}}, {{"PROPSC", 2}}, {{"PROPSC", 3}}, {{"NSTATC", 0}}, {{"NSTATC", 1}}, {{"IWIND", 0}},
        {{"IWIND", 3}},  {{"IWIND", 5}},  {{"IWCAP", 0}},  {{"IWCAP", 1}},  {{"IWCAP", 7}},  {{"IQUAD", 0}},
        {{"IQUAD", 2}},  {{"IQUAD", 51}}, {{"IQUAD", 52}}, {{"IQUAD", 53}}, {{"ITRIAD", 0}}, {{"ITRIAD", 1}},
        {{"ITRIAD", 5}}, {{"ISURF", 0}},  {{"ISURF", 1}},  {{"IBOT", 0}},   {{"IBOT", 1}},   {{"IBOT", 2}},
        {{"IBOT", 3}},   {{"VARFR", 0}},  {{"VARFR", 1}},  {{"DYNDEP", 0}}, {{"DYNDEP", 1}, {"ITFRE", 1}},
        {{"ICOND", 4}},  {{"NUMOBS", 1}}, {{"IDIFFR", 1}}, {{"IREFR", 1}},  {{"IGEN", 3}},   {{"IFRSRF", 0}},
        {{"IDISRF", 0}}, {{"BRESCL", 1}}, {{"KSPHER", 0}}, {{"KSPHER", 1}}, {{"OPTG", 1}},   {{"OPTG", 5}},
        {{"ONED", 0}},   {{"KREPTX", 0}},
    };
    std::map<std::string, int> seen;
    for (const auto& kvs : kRowProbes) {
      std::map<std::string, int64_t> m = kBase;
      std::string lbl;
      for (const auto& kv : kvs) {
        m[kv.first] = kv.second;
        if (!lbl.empty()) lbl += "+";
        lbl += std::string(kv.first) + "=" + std::to_string(kv.second);
      }
      const MapOptions mo(m);
      const swg::GateVerdict rel = swg::evaluate_gate(mo, swg::FeatureStatus::GpuValidated);
      const swg::GateVerdict val = swg::evaluate_gate(mo, swg::FeatureStatus::GpuImplemented);
      bool all = !rel.rows.empty();
      for (const swg::GateRow& r : rel.rows) {
        all = all && r.status == want_cap;
        seen[r.id + "=" + r.value] = 1;
      }
      check(all && rel.gpu_admitted == !kCapped && val.gpu_admitted,
            std::string("arch cap probe ") + lbl + " (" + cap_name() + "): release " + gate_json(rel) + " validation " +
                gate_json(val));
    }
    check(seen.size() == 46, "arch cap probes must reach all 46 promoted rows, reached " + std::to_string(seen.size()));
    std::printf("arch_scope: validated_cuda_archs_ok=%d fp_profile=%s cap=%s rows_reached=%zu\n", kArchOk ? 1 : 0,
                swg::ActiveFpProfile::name(), swg::feature_status_name(swg::validated_cap()), seen.size());
  }

  // 5. Review §3.7: release run choice ignores the environment; failed counters fail closed
  {
    ::setenv("SWG_BACKEND", "cpu", 1);
    ::setenv("SWG_M1POS_EXECUTOR", "graph", 1);
    ::setenv("SWG_M1POS_MAPPING", "warp", 1);
    swg::ValidationHooks vh;
    const bool have_hooks = swg::validation_hooks(&vh);
    check(!have_hooks, "release target must have no validation hooks provider");
    for (const bool have_cuda : {false, true}) {
      const swg::M1PosRunChoice c = swg::m1pos_run_choice(vh, have_cuda);
      check(c.ok && c.backend == (have_cuda ? "cuda" : "cpu") && c.executor == (have_cuda ? "queue" : "levels") &&
                c.mapping == "cta",
            "release run choice must ignore SWG_BACKEND/SWG_M1POS_EXECUTOR/SWG_M1POS_MAPPING, got " + c.backend + "/" +
                c.executor + "/" + c.mapping);
    }
    // 8. §6d: the transport / coastal slice of a release target ignores SWG_BACKEND as well (build default only)
    for (const char* envb : {"cpu", "cuda", "fpga"}) {
      ::setenv("SWG_BACKEND", envb, 1);
      swg::ValidationHooks tvh;
      check(!swg::validation_hooks(&tvh), "release target must have no validation hooks provider (transport)");
      for (const bool have_cuda : {false, true}) {
        std::string tb, twhy;
        const bool tok = swg::transport_backend_choice(tvh, have_cuda, &tb, &twhy);
        check(tok && tb == (have_cuda ? "cuda" : "cpu"),
              std::string("release transport backend must ignore SWG_BACKEND=") + envb + ", got '" + tb + "' " + twhy);
      }
    }
    std::printf("transport_backend: release ignores SWG_BACKEND (cpu/cuda/fpga x have_cuda 0/1)\n");
    ::unsetenv("SWG_BACKEND");
    ::unsetenv("SWG_M1POS_EXECUTOR");
    ::unsetenv("SWG_M1POS_MAPPING");
    {
      swg::ValidationHooks tv;  // a validation provider's override is honoured, and validated against this build
      std::string tb, twhy;
      tv.m1pos_backend = "cpu";
      check(swg::transport_backend_choice(tv, true, &tb, &twhy) && tb == "cpu", "transport hook override cpu must be honoured");
      tv.m1pos_backend = "fpga";
      check(!swg::transport_backend_choice(tv, true, &tb, &twhy) && twhy.find("cpu or cuda") != std::string::npos,
            "transport hook override with an unknown backend must be refused");
      tv.m1pos_backend = "cuda";
      twhy.clear();
      check(!swg::transport_backend_choice(tv, false, &tb, &twhy) && twhy.find("no cuda backend") != std::string::npos,
            "transport hook override cuda without a cuda build must be refused");
    }
    swg::ValidationHooks bad;
    bad.m1pos_backend = "fpga";
    check(!swg::m1pos_run_choice(bad, true).ok, "hook override with an unknown backend must be refused");
    bad.m1pos_backend = "cuda";
    check(!swg::m1pos_run_choice(bad, false).ok, "hook override cuda without a cuda build must be refused");
    bad.m1pos_backend = "cpu";
    bad.m1pos_executor = "graph";
    const swg::M1PosRunChoice hv = swg::m1pos_run_choice(bad, true);
    check(hv.ok && hv.backend == "cpu" && hv.executor == "graph", "hook override (validation provider) must be honoured");
    unsigned long long cnt[swg::kM1NumCounters];
    std::string cwhy;
    check(!swg::m1pos_collect_counters(nullptr, -1, cnt, &cwhy) && !cwhy.empty(), "counters of no executor must fail closed");
    std::string err;
    auto ex = swg::make_m1pos_exec("cpu", swg::kM1ModeFast, false, &err);
    check(ex != nullptr, "release cpu executor: " + err);
    if (ex) {
      cwhy.clear();
      check(!swg::m1pos_collect_counters(ex.get(), -1, cnt, &cwhy) && cwhy.find("m1pos counters") != std::string::npos,
            "counters of an uncreated executor must fail closed: " + cwhy);
    }
  }

  std::printf("{\"ok\":%s,\"fp_profile\":\"%s\",\"failures\":%d,\"ladds_arms\":%d,\"gate_probes\":%d,\"validated_archs_ok\":%s,"
              "\"validated_cap\":\"%s\"}\n",
              g_fails == 0 ? "true" : "false", swg::ActiveFpProfile::name(), g_fails, ladds_arms, gate_probes, kArchOk ? "true" : "false",
              swg::feature_status_name(swg::validated_cap()));
  return g_fails == 0 ? 0 : 1;
}
