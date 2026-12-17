// Prepared-session contract of the hosted Stage-2 slice (lane stage2-s2-session-glue, M-S2G; FINDINGS E46).
//
// Validation build (test_s2_session: swgcore_val + hooks, SWG_ADMIT=implemented):
//   P1  direct contract: s2_load_hosted copies (caller mutation of the source after load changes nothing), the
//       S2PreparedCase is immutable / only s2_prepare_hosted creates it, prepared CPU solve == public s2_solve_cpu
//   P2  hosted session cold -> warm: the second create of an unchanged configuration reuses the generation with
//       0 table rebuilds (s2_invariant_counters) and returns bit-identical AC2/COMPDA; external wall time reported
//   P3  warm continuation: step k+1 starts from the synced state of step k, runs warm (0 rebuilds) and equals a
//       fresh public s2_solve_cpu of the same step state bit for bit
//   P4  caller mutation after upload (create -> scribble host AC2/COMPDA -> advance) has no effect on the result
//   P5  failed replacement (an invalid case after a published generation) is refused, keeps the generation (id,
//       stats) and a following valid create is warm again; failed advance (abandoned solve) leaves the host state
//       untouched, releases the device and the next create admits; restore after a failed advance is a no-op
//   P6  SWG_ERR_BUSY across the 4 session families (16 ordered pairs incl. S2->S2), B untouched, A completes, B
//       admits after destroy(A); transport token expiry when the interrupting busy create is S2, when an S2 create
//       consumes the one-next-create token, and swg_state_token after a busy S2 create
//   P7  sync contract: wrong column set / SRFB.EBIG on a SOLVE-stage handle refused before any write
//   P8  dependency change (CASE parameter, depth) -> new generation / exact == fresh public solve of the new case
//   P9  transactional PRINT-parity refusal (critic Pass-1 A4): a candidate generation refused for SETUP2D PNUMS(24) = 2
//       never replaces the published one (generation, generations_built, warm_reuses unchanged; failed_replacements
//       +1 per attempt, retry included); the next valid create of the published configuration is warm and exact
//   P10 integer-cast / overflow probes (critic Pass-1 A6, run under ASan+UBSan): QCM MKXC/MKYC = INT32_MIN through
//       s2_prepare_hosted, NaN / huge PNUMS(24) / PNUMS(25) through the hosted session, and the step inputs IT and
//       MODGAM (IT < 1, MODGAM not 0/1) through the prepared entry and the hosted session: refused, never UB
// Release build (test_s2_session_release: swgcore, no hooks object): SWG_ADMIT=implemented is ignored, the S2 spec is
//   refused at the gate (gpu-implemented row), advance returns -4 with SWG_FALLBACK=none and the CPU path with cpu.
// Both twins: V23a-d release scope of the hosted S2 slice (lane v23-s2-obs-diffr; see v23_release_scope below).
// Real hosted capsules (--caps <a.swgc> ...): P2/P3-style cold == warm == fresh on each capsule, CPU and (when built)
//   CUDA backends (backend override through the validation hook SWG_BACKEND only).
#define main test_unstruct_busy_main  // reuse the cross-slice synthetic spec builders of lane stage2-host-abi-wire
#include "../unstruct/test_unstruct_busy.cpp"
#undef main

#include <sys/stat.h>

#include <chrono>
#include <limits>
#include <map>

#include "abi/gate.h"
#include "abi/s2_session.h"
#include "s2/s2_case.h"
#include "s2/s2_exec.h"
#if defined(SWG_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

#ifndef SWG_S2_SESSION_VALIDATION
#define SWG_S2_SESSION_VALIDATION 1
#endif
#if !SWG_S2_SESSION_VALIDATION
#pragma GCC diagnostic ignored "-Wunused-function"  // the release twin runs only the refusal block
#endif

namespace {

using swg::s2::S2Case;
using swg::s2::S2State;

std::string g_tmp;  // per-process scratch directory (TMPDIR or /tmp)

// ------------------------------------------------------------------------------------------------ capsule writer
struct TEnt {
  swg::EntryMeta m;
  std::vector<uint8_t> d;
  bool text = false;
  std::string txt;
};

// Entry list of a synthetic hosted spec, written as a capsule (single source of truth for the swg_spec built by
// OwnedSpec::load_capsule and for the direct-API CapsuleSource).
struct TSpec {
  std::vector<TEnt> e;
  std::map<std::string, int32_t> ovr;  // integer / logical overrides applied at put time

  TEnt& add(const std::string& n, int32_t klass, int32_t dtype, std::vector<int64_t> shape, const void* p, size_t bytes,
            const char* unit = "", bool sentinel = false) {
    TEnt t;
    t.m.name = n;
    t.m.unit = unit;
    t.m.klass = klass;
    t.m.dtype = dtype;
    t.m.rank = static_cast<int32_t>(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) t.m.shape[i] = shape[i];
    t.m.has_sentinel = sentinel;
    t.m.sentinel = sentinel ? 1 : 0;
    t.d.assign(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + bytes);
    e.push_back(std::move(t));
    return e.back();
  }
  void i32(const std::string& n, int32_t v, int32_t klass = SWG_CASE) {
    auto it = ovr.find(n);
    if (it != ovr.end()) v = it->second;
    add(n, klass, SWG_I32, {}, &v, 4);
  }
  void lgc(const std::string& n, bool b) {
    int32_t v = b ? 1 : 0;
    auto it = ovr.find(n);
    if (it != ovr.end()) v = it->second;
    add(n, SWG_CASE, SWG_LOGICAL, {}, &v, 4);
  }
  void f32(const std::string& n, float v, const char* unit = "") { add(n, SWG_CASE, SWG_F32, {}, &v, 4, unit); }
  void f64(const std::string& n, double v, const char* unit = "") { add(n, SWG_STEP, SWG_F64, {}, &v, 8, unit); }
  void text(const std::string& n, const std::string& s, int32_t klass) {
    TEnt t;
    t.m.name = n;
    t.m.klass = klass;
    t.m.dtype = SWG_CHAR;
    t.text = true;
    t.txt = s;
    e.push_back(std::move(t));
  }
  void af(const std::string& n, int32_t klass, std::vector<int64_t> sh, const std::vector<float>& v, const char* u = "") {
    add(n, klass, SWG_F32, std::move(sh), v.data(), v.size() * sizeof(float), u);
  }
  void ai(const std::string& n, std::vector<int64_t> sh, const std::vector<int32_t>& v, bool sentinel = false) {
    add(n, SWG_CASE, SWG_I32, std::move(sh), v.data(), v.size() * sizeof(int32_t), "", sentinel);
  }
  TEnt* find(const std::string& n) {
    for (auto& t : e)
      if (t.m.name == n) return &t;
    return nullptr;
  }
  std::vector<float> fvec(const std::string& n) {
    TEnt* t = find(n);
    std::vector<float> v;
    if (t) {
      v.resize(t->d.size() / 4);
      if (!v.empty()) std::memcpy(v.data(), t->d.data(), t->d.size());
    }
    return v;
  }
  void set_fvec(const std::string& n, const std::vector<float>& v) {
    TEnt* t = find(n);
    check(t && t->d.size() == v.size() * 4, "set_fvec " + n);
    if (t && t->d.size() == v.size() * 4) std::memcpy(t->d.data(), v.data(), t->d.size());
  }
  bool write(const std::string& path) {
    swg::FileSink sink(path);
    if (!sink.ok()) return false;
    swg::CapsuleWriter w(sink);
    std::string err;
    bool ok = w.begin();
    for (const auto& t : e) {
      if (!ok) break;
      ok = t.text ? w.put_text(t.m.name, t.m.klass, t.txt, &err) : w.put(t.m, t.d.empty() ? nullptr : t.d.data(), &err);
      if (!ok) std::fprintf(stderr, "capsule put %s: %s\n", t.m.name.c_str(), err.c_str());
    }
    ok = ok && w.finish() && sink.close();
    return ok;
  }
};

// ------------------------------------------------------------------------------------------------ synthetic S2 case
// Regular 6 x 5 Cartesian grid, IREFR = 0 (OFF REFRAC): refused by the transport base predicate (tcase.cpp requires
// IREFR = 1) and therefore by Transport and M1Pos, admitted by the Stage-2 slice only. JONSWAP friction + constant
// gamma breaking keep sources active so that warm / fresh / mutated runs are discriminating.
struct S2Synth {
  int32_t mxc = 6, myc = 5, mdc = 12, msc = 10, mcmvar = 60, itermx = 3;
  float ac2_scale = 1.0f;
  int32_t irefr = 0;
  float dep = 8.0f;
};

void build_s2_spec(TSpec* s, const S2Synth& o, const std::vector<float>* ac2_in = nullptr,
                   const std::vector<float>* compda_in = nullptr) {
  const int32_t mxc = o.mxc, myc = o.myc, mdc = o.mdc, msc = o.msc, mcmvar = o.mcmvar;
  const int32_t mcgrd = 1 + mxc * myc;
  const float pi = 3.14159265f;
  const float pi2 = 2.f * pi;
  const float flow = pi2 * 0.05f, fhig = pi2 * 0.5f;
  const float frintf = std::log(fhig / flow) / static_cast<float>(msc - 1);
  const float xis = std::exp(frintf);
  const float ddir = pi2 / static_cast<float>(mdc);
  const float dx = 50.f, dy = 50.f;

  s->text("SWAN.VERSION", "41.51-synth", SWG_CASE);
  s->text("SWG.STAGE", "SOLVE", SWG_STEP);
  s->i32("OPTG", 1); s->i32("MXC", mxc); s->i32("MYC", myc); s->i32("MCGRD", mcgrd);
  s->i32("MDC", mdc); s->i32("MSC", msc); s->i32("MCMVAR", mcmvar);
  s->lgc("PARLL", false); s->i32("NPROC", 1); s->i32("KREPTX", 0); s->lgc("ONED", false); s->i32("KSPHER", 0);
  s->i32("NSTATC", 0); s->i32("NSTATM", 0); s->i32("ITERMX", o.itermx); s->i32("ICOND", 0);
  s->i32("PROPSC", 1); s->i32("PROPFL", 0); s->i32("FULCIR", 1); s->i32("ACUPDA", 1); s->i32("BRESCL", 1);
  s->i32("LADDS", 0); s->i32("DYNDEP", 0); s->i32("CSETUP", 1); s->i32("OFFSRC", 0);
  s->lgc("VARWI", false); s->lgc("VARFR", false); s->lgc("VARWLV", false); s->lgc("VARNPL", false);
  s->lgc("VARMUD", false); s->lgc("VARTUR", false); s->lgc("VARAICE", false); s->lgc("VARHICE", false);
  s->i32("CCURV", 0); s->lgc("TCOLL", true); s->i32("MSC4D", 0); s->i32("NPTST", 0);
  s->i32("IGEN", 3); s->i32("IWIND", 0); s->i32("IDRAG", 1); s->i32("IWCAP", 0); s->i32("IWCCUR", 0);
  s->i32("IQUAD", 0); s->i32("ITRIAD", 0); s->i32("IBIPH", 1); s->i32("ISURF", 1); s->i32("IFRSRF", 0);
  s->i32("IDISRF", 0); s->i32("IBOT", 1); s->i32("ICUR", 0); s->i32("IDIFFR", 0); s->i32("LSETUP", 0);
  s->i32("LSRFB", 0); s->i32("NUMOBS", 0); s->i32("IREFR", o.irefr); s->i32("ITFRE", 1); s->i32("IMUD", 0);
  s->i32("IVEG", 0); s->i32("ITURBV", 0); s->i32("IBRAG", 0); s->i32("IQCM", 0); s->i32("IICE", 0);
  s->i32("XNL.IQ_SEARCH", 0); s->i32("XNL.CFG_EXISTS", 0);
  s->i32("ITEST", 1); s->i32("ITRACE", 0); s->i32("MTC", 1); s->i32("OUTREQ.QB", 0); s->i32("BNAUT", 0);
  s->i32("NBSPEC", 0); s->i32("NBGRPT", 0);
  s->i32("IT", 1, SWG_STEP);
  s->lgc("MODGAM", true);  // SWCOMM4 MODGAM (PUT_STAGE2): S2StepInput, not part of the generation key
  s->f64("DT", 0.0, "s"); s->f64("TIMCO", 0.0, "s"); s->f64("RDTIM", 0.0, "1/s");
  s->f32("WAVAGE", 0.f, "s");
  s->f32("DEPMIN", 0.05f, "m"); s->f32("DX", dx, "m"); s->f32("DY", dy, "m"); s->f32("DDIR", ddir, "rad");
  s->f32("FRINTF", frintf); s->f32("FRINTH", std::sqrt(xis)); s->f32("GRAV", 9.81f, "m/s2");
  s->f32("RHO", 1025.f, "kg/m3"); s->f32("PI", pi); s->f32("U10", 0.f, "m/s"); s->f32("WDIC", 0.f, "rad");
  s->f32("ALPC", 0.f, "rad"); s->f32("XPC", 0.f, "m"); s->f32("YPC", 0.f, "m");
  s->f32("XCLEN", dx * static_cast<float>(mxc - 1), "m"); s->f32("YCLEN", dy * static_cast<float>(myc - 1), "m");
  s->f32("REARTH", 6378000.f, "m"); s->f32("XOFFS", 0.f, "m"); s->f32("YOFFS", 0.f, "m");
  s->f32("CDCAP", 99999.f); s->f32("ICEWIND", 0.f); s->f32("WLEV", 0.f, "m");

  std::vector<float> pnums(40, 0.f);
  pnums[0] = 0.02f; pnums[1] = 0.02f; pnums[2] = 0.02f; pnums[3] = 98.f; pnums[14] = 0.005f; pnums[15] = 0.005f;
  pnums[19] = 0.1f; pnums[20] = 1.f; pnums[22] = 1.0e-6f; pnums[24] = 1000.f; pnums[29] = 0.f; pnums[36] = 98.f;
  std::vector<float> pwind(40, 0.f);
  const float pw[19] = {188.f, 0.59f, 0.12f, 250.f, 0.0023f, -0.223f, 0.f, -0.56f, 0.13f, 0.0036f,
                        0.01f, 0.00123f, 0.28f, 0.011f, 1.28f, 1025.f, 0.41f, 0.01f, 0.0015f};
  for (int i = 0; i < 19; ++i) pwind[static_cast<size_t>(i)] = pw[i];
  pwind[30] = 0.0015f;
  std::vector<float> pwcap(16, 0.f);
  pwcap[0] = 2.36e-5f; pwcap[1] = 3.02e-3f; pwcap[2] = 2.f; pwcap[3] = 1.f; pwcap[8] = 0.5f; pwcap[9] = 1.f;
  pwcap[11] = 1.f;
  std::vector<float> pbot(10, 0.f); pbot[0] = 0.067f; pbot[1] = 0.038f; pbot[2] = 0.038f;
  std::vector<float> psurf(20, 0.f); psurf[0] = 1.f; psurf[1] = 0.73f;
  std::vector<float> ptriad(12, 0.f); ptriad[0] = 0.05f; ptriad[1] = 2.5f; ptriad[2] = 10.f; ptriad[3] = 0.2f;
  ptriad[4] = 0.01f;
  std::vector<float> pquad(10, 0.f); pquad[0] = 0.25f; pquad[1] = 3.0e7f; pquad[2] = 5.5f; pquad[3] = 0.833f;
  pquad[4] = -1.25f;
  std::vector<float> pwtail(10, 0.f);
  pwtail[0] = 4.f; pwtail[1] = 2.5f; pwtail[2] = 5.f; pwtail[3] = 3.f;
  for (int ip = 0; ip <= 3; ++ip) {
    const float pp = pwtail[0] - static_cast<float>(ip);
    pwtail[static_cast<size_t>(4 + ip)] = 1.f / (pp * (1.f + pp * (std::sqrt(xis) - 1.f)));
  }
  s->af("PNUMS", SWG_CASE, {40}, pnums); s->af("PWIND", SWG_CASE, {40}, pwind); s->af("PWCAP", SWG_CASE, {16}, pwcap);
  s->af("PBOT", SWG_CASE, {10}, pbot); s->af("PSURF", SWG_CASE, {20}, psurf); s->af("PTRIAD", SWG_CASE, {12}, ptriad);
  s->af("PQUAD", SWG_CASE, {10}, pquad); s->af("PWTAIL", SWG_CASE, {10}, pwtail);

  // COMPDA columns (1-based; column 1 is SWAN's alias of every unrequested column)
  int32_t col = 2;
  auto C = [&](const char* n) { s->i32(n, col++); };
  C("JDP1"); C("JDP2"); C("JDPSAV"); C("JHS"); C("JHSIBC"); C("JQB"); C("JUBOT"); C("JPBOT"); C("JURSEL"); C("JBIPH");
  C("JBOTLV"); C("JGAMMA"); C("JUSTAR"); C("JZEL"); C("JTAUW"); C("JWX2"); C("JWY2"); C("JDHS"); C("JDTM");
  C("JDISS"); C("JLEAK"); C("JDSXW"); C("JDSXS"); C("JDSXB"); C("JDSXL"); C("JDSXV"); C("JDSXT"); C("JDSXM");
  C("JDSXI"); C("JGSXW"); C("JGENR"); C("JRSXQ"); C("JRSXT"); C("JRSXB"); C("JRSXC"); C("JREDS"); C("JTSXG");
  C("JTSXT"); C("JTSXS"); C("JTRAN"); C("JRADS");
  for (const char* n : {"JVX1", "JVX2", "JVY1", "JVY2", "JWLV2", "JFRC2", "JFRC3", "JNPLA2", "JTURB2", "JMUDL1",
                        "JMUDL2", "JAICE2", "JHICE2", "JSETUP"}) {
    s->i32(n, 1);
  }
  check(col - 1 <= mcmvar, "synthetic S2 columns fit MCMVAR");

  std::vector<float> spcsig(static_cast<size_t>(msc)), sigpow(static_cast<size_t>(6 * msc));
  for (int32_t is = 0; is < msc; ++is) {
    const float sg = (is == 0) ? flow : spcsig[static_cast<size_t>(is - 1)] * xis;
    spcsig[static_cast<size_t>(is)] = sg;
    float pwv = sg;
    for (int32_t k = 0; k < 6; ++k) {
      sigpow[static_cast<size_t>(k * msc + is)] = pwv;
      pwv = pwv * sg;
    }
  }
  std::vector<float> spcdir(static_cast<size_t>(6 * mdc));
  for (int32_t id = 0; id < mdc; ++id) {
    const float th = (static_cast<float>(id) + 0.5f) * ddir;
    const float c = std::cos(th), sn = std::sin(th);
    spcdir[static_cast<size_t>(id)] = th;
    spcdir[static_cast<size_t>(mdc + id)] = c;
    spcdir[static_cast<size_t>(2 * mdc + id)] = sn;
    spcdir[static_cast<size_t>(3 * mdc + id)] = c * c;
    spcdir[static_cast<size_t>(4 * mdc + id)] = c * sn;
    spcdir[static_cast<size_t>(5 * mdc + id)] = sn * sn;
  }
  s->af("SPCSIG", SWG_CASE, {msc}, spcsig, "rad/s");
  s->af("SPCDIR", SWG_CASE, {mdc, 6}, spcdir, "rad");
  s->af("SIGPOW", SWG_CASE, {msc, 6}, sigpow);

  std::vector<int32_t> kgrpnt(static_cast<size_t>(mxc * myc));
  std::vector<float> xc(static_cast<size_t>(mxc * myc)), yc(static_cast<size_t>(mxc * myc));
  int32_t k = 1;
  for (int32_t iy = 0; iy < myc; ++iy) {
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const size_t idx = static_cast<size_t>(ix + iy * mxc);
      kgrpnt[idx] = ++k;
      xc[idx] = static_cast<float>(ix) * dx;
      yc[idx] = static_cast<float>(iy) * dy;
    }
  }
  s->ai("KGRPNT", {mxc, myc}, kgrpnt, true);
  s->af("XCGRID", SWG_CASE, {mxc, myc}, xc, "m");
  s->af("YCGRID", SWG_CASE, {mxc, myc}, yc, "m");
  s->i32("SWEEP.COUNT", 4);
  std::vector<int32_t> sw[7];
  for (auto& v : sw) v.resize(4);
  for (size_t sc = 0; sc < 4; ++sc) {
    const auto b = swg::sched::serial_sweep_bounds(mxc, myc, false, false, static_cast<int32_t>(sc + 1));
    sw[0][sc] = b.ix1; sw[1][sc] = b.ix2; sw[2][sc] = b.iy1; sw[3][sc] = b.iy2;
    sw[4][sc] = b.ksx; sw[5][sc] = b.ksy; sw[6][sc] = b.iystep;
  }
  static const char* const kSw[7] = {"SWEEP.IX1", "SWEEP.IX2", "SWEEP.IY1", "SWEEP.IY2",
                                     "SWEEP.KSX", "SWEEP.KSY", "SWEEP.IYSTEP"};
  for (int i = 0; i < 7; ++i) s->ai(kSw[i], {4}, sw[i]);

  const size_t nb = static_cast<size_t>(mdc * msc);
  std::vector<float> ac2(nb * static_cast<size_t>(mcgrd), 0.f);
  std::vector<float> compda(static_cast<size_t>(mcgrd) * static_cast<size_t>(mcmvar), 0.f);
  if (ac2_in) {
    ac2 = *ac2_in;
  } else {
    // a JONSWAP-like incoming sea on the western column, small energy elsewhere
    for (int32_t iy = 0; iy < myc; ++iy) {
      for (int32_t ix = 0; ix < mxc; ++ix) {
        const size_t kp = static_cast<size_t>(kgrpnt[static_cast<size_t>(ix + iy * mxc)] - 1);
        for (int32_t is = 0; is < msc; ++is) {
          for (int32_t id = 0; id < mdc; ++id) {
            const float th = spcdir[static_cast<size_t>(id)];
            const float cth = std::cos(th);
            const float shape = std::exp(-static_cast<float>((is - 4) * (is - 4)) / 4.f);
            const float dirs = cth > 0.f ? cth * cth : 0.f;
            const float base = (ix == 0 ? 2.0e-2f : 1.0e-5f) * o.ac2_scale;
            ac2[kp * nb + static_cast<size_t>(is * mdc + id)] = base * shape * dirs / spcsig[static_cast<size_t>(is)];
          }
        }
      }
    }
  }
  if (compda_in) {
    compda = *compda_in;
  } else {
    for (int32_t kp = 1; kp < mcgrd; ++kp) {
      const float d = o.dep - 0.5f * static_cast<float>((kp - 1) % mxc);
      for (int32_t c0 : {1, 2, 3}) compda[static_cast<size_t>(c0) * static_cast<size_t>(mcgrd) + static_cast<size_t>(kp)] = d;
      // HSIBC: offshore boundary marker on the western column (SWAN HSOBND)
      if ((kp - 1) % mxc == 0) compda[static_cast<size_t>(5) * static_cast<size_t>(mcgrd) + static_cast<size_t>(kp)] = 0.5f;
    }
  }
  s->af("AC2", SWG_STATE, {mdc, msc, mcgrd}, ac2, "m2s2/rad2");
  s->add("AC1", SWG_STATE, SWG_F32, {0, 0, 0}, nullptr, 0, "m2s2/rad2");
  s->af("COMPDA", SWG_STATE, {mcgrd, mcmvar}, compda);
}

// ------------------------------------------------------------------------------------------------ helpers
struct HostRun {
  int32_t create = 0, advance = 0, sync = 0;
  bool admitted = false;
  std::string why;
  std::vector<float> ac2, compda;
  double wall_ms = 0.0;  // external wall time create -> sync
};

const float* spec_buf(OwnedSpec& s, const char* n, size_t* count) {
  for (size_t i = 0; i < s.arr_names.size(); ++i) {
    if (s.arr_names[i] == n) {
      *count = (s.bufs[i]->size() - 8) / sizeof(float);
      return reinterpret_cast<const float*>(s.bufs[i]->data());
    }
  }
  *count = 0;
  return nullptr;
}
float* spec_buf_mut(OwnedSpec& s, const char* n, size_t* count) { return const_cast<float*>(spec_buf(s, n, count)); }

// create -> snapshot -> [mutate] -> advance -> sync -> destroy on an OwnedSpec; host buffers read after sync
HostRun host_run(OwnedSpec& s, bool scribble_after_create = false) {
  HostRun r;
  swg_handle* h = nullptr;
  const auto t0 = std::chrono::steady_clock::now();
  r.create = swg_create(s.spec, &h);
  r.admitted = h && swg_admitted(h) == 1;
  r.why = reason(h);
  if (r.create == SWG_OK && r.admitted) {
    swg_snapshot(h);
    if (scribble_after_create) {
      size_t n = 0;
      float* a = spec_buf_mut(s, "AC2", &n);
      for (size_t i = 0; i < n; ++i) a[i] = a[i] * 3.f + 1.f;
      float* cd = spec_buf_mut(s, "COMPDA", &n);
      for (size_t i = 0; i < n; i += 7) cd[i] = 1234.5f;
    }
    int32_t be = 0;
    r.advance = swg_advance(h, SWG_UNTIL_SOLVE, &be);
    if (r.advance == SWG_OK) {
      int64_t ep = 0;
      r.sync = swg_sync(h, s.spec, "*", SWG_TO_HOST, &ep);
    }
    r.why = reason(h);
  }
  const auto t1 = std::chrono::steady_clock::now();
  r.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (h) swg_destroy(h);
  size_t n = 0;
  const float* a = spec_buf(s, "AC2", &n);
  if (a) r.ac2.assign(a, a + n);
  const float* cd = spec_buf(s, "COMPDA", &n);
  if (cd) r.compda.assign(cd, cd + n);
  return r;
}

bool bits_equal(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// fresh public reference: strict loader (full revalidation) + public s2_solve_cpu on the same capsule
bool fresh_public(const std::string& cap_path, S2State* st, std::string* err) {
  swg::Capsule cap;
  if (!cap.load(cap_path, err)) return false;
  swg::CapsuleSource src(cap);
  S2Case c;
  if (!swg::s2::s2_load_capsule(src, &c, err)) return false;
  return swg::s2::s2_solve_cpu(c, st, err);
}

uint64_t rebuilds() { return swg::s2::s2_invariant_counters().rebuilds; }

std::string write_s2(const std::string& tag, const S2Synth& o, const std::vector<float>* ac2 = nullptr,
                     const std::vector<float>* compda = nullptr, std::map<std::string, int32_t> ovr = {}) {
  TSpec t;
  t.ovr = std::move(ovr);
  build_s2_spec(&t, o, ac2, compda);
  const std::string path = g_tmp + "/" + tag + ".swgc";
  check(t.write(path), "write capsule " + path);
  return path;
}

// ------------------------------------------------------------------------------------------------ P1 direct contract
void p1_direct(const std::string& cap_path) {
  swg::Capsule cap;
  std::string err;
  check(cap.load(cap_path, &err), "P1 load capsule: " + err);
  swg::CapsuleSource src(cap);
  S2Case raw;
  swg::s2::S2HostedAux aux;
  const bool loaded = swg::s2::s2_load_hosted(src, swg::s2::S2Stage::Solve, &raw, &aux, &err);
  check(loaded, "P1 s2_load_hosted: " + err);
  if (!loaded) return;
  const std::vector<float> ac2_copy = raw.ac2_init;
  std::unique_ptr<const swg::s2::S2PreparedCase> pc;
  check(swg::s2::s2_prepare_hosted(std::move(raw), aux, swg::s2::S2Stage::Solve, &pc, &err) && pc,
        "P1 s2_prepare_hosted: " + err);
  if (!pc) return;
  // the prepared case owns its data: scribbling the capsule's source bytes changes nothing
  {
    std::vector<uint8_t>& bytes = const_cast<std::vector<uint8_t>&>(cap.file());
    for (size_t i = 64; i < bytes.size(); i += 3) bytes[i] ^= 0x5Au;
  }
  check(bits_equal(pc->c().ac2_init, ac2_copy), "P1 prepared case unaffected by mutation of the caller's source");
  // prepared CPU solve == public solve of the same case (copy the prepared case: the public entry revalidates it)
  S2State ps, fs;
  swg::s2::S2IterLog log;
  const uint64_t r0 = rebuilds();
  check(swg::s2::s2_solve_prepared_cpu(*pc, swg::s2::s2_case_step_input(pc->c()), &ps, &log, &err),
        "P1 prepared solve: " + err);
  check(rebuilds() == r0, "P1 prepared solve rebuilt " + std::to_string(rebuilds() - r0) + " tables (want 0)");
  S2Case pub = pc->c();
  check(swg::s2::s2_solve_cpu(pub, &fs, &err), "P1 public solve: " + err);
  check(bits_equal(ps.ac2, fs.ac2) && bits_equal(ps.compda, fs.compda), "P1 prepared == public (AC2, COMPDA bits)");
  check(log.accur.size() == static_cast<size_t>(ps.stats.iters_run) && !log.accur.empty(), "P1 iteration log length");
  // a step state with a different DEP2 is refused by the prepared entry only if a derived table reads DEP2; with
  // non-finite AC2 it is always refused, without touching the output state
  std::vector<float> bad = pc->c().ac2_init;
  bad[bad.size() / 2] = std::nanf("");
  swg::s2::S2StepInput in = swg::s2::s2_case_step_input(pc->c());
  in.ac2 = bad.data();
  S2State untouched;
  untouched.ac2.assign(3, 7.f);
  check(!swg::s2::s2_solve_prepared_cpu(*pc, in, &untouched, nullptr, &err) && untouched.ac2.size() == 3,
        "P1 non-finite step AC2 refused before touching the state");
  in = swg::s2::s2_case_step_input(pc->c());
  in.nac2 -= 1;
  check(!swg::s2::s2_solve_prepared_cpu(*pc, in, &untouched, nullptr, &err), "P1 short step AC2 refused");
  // SRFBEAT stage solve on a SOLVE generation is refused
  std::vector<float> eb;
  int32_t ntf = 0;
  check(!swg::s2::s2_surfbeat_stage_prepared(*pc, aux, swg::s2::s2_case_step_input(pc->c()), &eb, &ntf, &err),
        "P1 SRFBEAT helper refuses a SOLVE generation");
}

// ------------------------------------------------------------------------------------------------ V23 release scope
// lane v23-s2-obs-diffr (v2.3.0 OBSTACLE + DIFFRACTION promotion), run by BOTH twins (validation and release):
//   V23a s2_release_admissible accepts DIFFRACTION, OBSTACLE and OBSTACLE+DIFFRACTION cases of the allowlist and
//        refuses a Stage-2 case with neither (the leak probe: s2_admissible alone accepts it);
//   V23b negative matrix: every non-promoted combination (curvilinear, currents, mud, vegetation, ice, set-up,
//        XNL, nonstationary, LADDS, GEN3 KOMEN, GEN1/2/4, spherical, S&L, ...) is refused by s2_release_scope with
//        its own reason and by s2_release_admissible;
//   V23c the hosted session in release scope (release_only = true; implied in the release twin, which has no hooks):
//        a non-obstacle / non-diffraction capsule is refused BEFORE any session state is touched (admissions,
//        generations, failed replacements unchanged); a DIFFRACTION capsule is admitted, solved and handed over bit
//        for bit equal to the public s2_solve_cpu;
//   V23d (release twin) swg_create of the DIFFRACTION capsule: while the diffraction.idiffr row is gpu-implemented the
//        gate refuses it; once a release flips the row it must be admitted by the s2 slice and be bit-identical.
std::string json_escape_min(const std::string& in) {
  std::string o;
  for (char ch : in) {
    if (ch == '"' || ch == '\\') o += '\\';
    if (static_cast<unsigned char>(ch) < 0x20) continue;
    o += ch;
  }
  return o;
}

struct V23Neg {
  const char* name;
  const char* why;  // fragment of the s2_release_scope reason
  void (*mut)(S2Case*);
};

// The release allowlist is the option space of real SWAN decks: PNUMS(32) = 1 (SWAN's default refraction formulation)
// and PWIND(31) = 0 (no GEN3 ... AGROW, swanmain.ftn:1746); the generic synthetic spec carries other values.
void v23_real_defaults(TSpec* t) {
  std::vector<float> pn = t->fvec("PNUMS");
  pn[31] = 1.f;
  t->set_fvec("PNUMS", pn);
  std::vector<float> pw = t->fvec("PWIND");
  pw[30] = 0.f;
  t->set_fvec("PWIND", pw);
}

// DIFFRACTION capsule (IDIFFR = 1, PDIFFR(1..3) = 0.2 / 5 / 1) of the release allowlist; extra integer overrides and an
// optional step COMPDA (same generation key: COMPDA is step state)
std::string write_v23_diffr(const std::string& tag, const S2Synth& rs, std::map<std::string, int32_t> extra = {},
                            const std::vector<float>* compda = nullptr) {
  TSpec td;
  td.ovr = {{"IDIFFR", 1}};
  for (const auto& kv : extra) td.ovr[kv.first] = kv.second;
  build_s2_spec(&td, rs, nullptr, compda);
  v23_real_defaults(&td);
  std::vector<float> pd(10, 0.f);
  pd[0] = 0.2f;
  pd[1] = 5.f;
  pd[2] = 1.f;
  td.af("PDIFFR", SWG_CASE, {10}, pd);
  td.i32("OUTREQ.DIFPARAM", 0);
  const std::string path = g_tmp + "/" + tag + ".swgc";
  check(td.write(path), "V23 write diffraction capsule " + tag);
  return path;
}

// integer after "<key>=" in a fail-closed abandonment reason (-1: absent or malformed)
long long reason_counter(const std::string& why, const char* key) {
  const std::string k = std::string(key) + "=";
  size_t at = why.find(k);
  if (at == std::string::npos || why.find(k, at + 1) != std::string::npos) return -1;
  at += k.size();
  if (at >= why.size() || why[at] < '0' || why[at] > '9') return -1;
  return std::strtoll(why.c_str() + at, nullptr, 10);
}

// A genuine REFLTST abandonment (critic Pass-1 A3): obst_msgerr > 0 and every other fail-closed counter 0
bool abandoned_on_obst_msgerr(const std::string& why) {
  if (reason_counter(why, "obst_msgerr") <= 0) return false;
  for (const char* k : {"uncovered", "qcm", "st6", "xnl", "setup", "drag"})
    if (reason_counter(why, k) != 0) return false;
  return why.find("Kt^2 + Kr^2 > 1") != std::string::npos;
}

void v23_release_scope(int* checks_run) {
  std::string err;
  S2Synth rs;
  rs.irefr = 1;  // the release allowlist requires refraction on (IREFR = 1)
  // DIFFRACTION capsule and a capsule with neither feature
  const std::string cap_d = write_v23_diffr("v23_diffr", rs);
  std::string cap_n;
  {
    TSpec tn;
    build_s2_spec(&tn, rs);
    v23_real_defaults(&tn);
    cap_n = g_tmp + "/v23_none.swgc";
    check(tn.write(cap_n), "V23 write plain capsule");
  }
  // A3 scorer self-check: the abandonment parser accepts only a real obst_msgerr > 0 with all other counters 0
  check(abandoned_on_obst_msgerr("s2 executor hit a fail-closed counter (uncovered=0, qcm=0, st6=0, xnl=0, setup=0, "
                                 "drag=0, obst_msgerr=22: SWAN writes MSGERR/PRINT inside the sweep (Kt^2 + Kr^2 > 1, "
                                 "swanser.ftn:3427))") &&
            !abandoned_on_obst_msgerr("s2 executor hit a fail-closed counter (uncovered=1, qcm=0, st6=0, xnl=0, setup=0, "
                                      "drag=0, obst_msgerr=0: SWAN writes MSGERR/PRINT inside the sweep (Kt^2 + Kr^2 > "
                                      "1, swanser.ftn:3427))") &&
            !abandoned_on_obst_msgerr("s2 executor hit a fail-closed counter (uncovered=1, qcm=0, st6=0, xnl=0, setup=0, "
                                      "drag=0)") &&
            !abandoned_on_obst_msgerr("uncovered=1, qcm=0, st6=0, xnl=0, setup=0, drag=0, obst_msgerr=3: Kt^2 + Kr^2 > 1") &&
            !abandoned_on_obst_msgerr("uncovered=0, qcm=0, st6=0, xnl=0, setup=0, drag=0, obst_msgerr=3, obst_msgerr=0"),
        "V23 A3 abandonment parser rejects obst_msgerr=0 / absent / other counters / duplicated keys");

  S2Case cd, cn, co, cod;
  check(swg::s2::s2_load_capsule_file(cap_d, &cd, &err), "V23a strict load diffraction capsule: " + err);
  check(cd.p.idiffr == 1 && cd.p.numobs == 0, "V23a diffraction capsule has IDIFFR = 1, NUMOBS = 0");
  check(swg::s2::s2_load_capsule_file(cap_n, &cn, &err), "V23a strict load plain capsule: " + err);
  // one breakwater (constant transmission 0.4 + specular reflection 0.3) across the middle of the 6 x 5 grid
  auto attach = [&](const std::string& cap, S2Case* c, const char* tag) {
    check(swg::s2::s2_load_capsule_file_raw(cap, c, &err), std::string("V23a raw load ") + tag + ": " + err);
    swg::phys::ObstacleDesc ob;
    ob.trtype = 0;
    ob.trcoef[0] = 0.4f;
    ob.rftyp1 = 1;
    ob.rfcoef[0] = 0.3f;
    swg::s2::s2_attach_obstacles(c, {ob}, {{125.f, 125.f}}, {{-10.f, 160.f}});
    check(swg::s2::s2_finalize_host_tables(c, &err) && swg::s2::s2_admissible(*c, &err),
          std::string("V23a finalize + s2_admissible ") + tag + ": " + err);
  };
  attach(cap_n, &co, "obstacle");
  attach(cap_d, &cod, "obstacle+diffraction");
  int64_t ncross = 0;
  for (int32_t v : cod.cross) ncross += (v != 0);
  check(co.p.numobs == 1 && cod.p.numobs == 1 && cod.p.idiffr == 1 && ncross > 0,
        "V23a obstacle cases carry NUMOBS = 1 and a populated CROSS (" + std::to_string(ncross) + " crossings)");

  std::string w;
  check(swg::s2::s2_release_admissible(cd, &w), "V23a release admits DIFFRACTION: " + w);
  check(swg::s2::s2_release_admissible(co, &w), "V23a release admits OBSTACLE: " + w);
  check(swg::s2::s2_release_admissible(cod, &w), "V23a release admits OBSTACLE+DIFFRACTION: " + w);
  w.clear();
  check(swg::s2::s2_admissible(cn, &err) && !swg::s2::s2_release_admissible(cn, &w) &&
            w.find("NUMOBS == 0 and IDIFFR == 0") != std::string::npos && w.find("gpu-implemented") != std::string::npos,
        "V23a leak probe: s2_admissible accepts, s2_release_admissible refuses NUMOBS == 0 && IDIFFR == 0 (" + w + ")");
  ++*checks_run;

  // V23b: the negative matrix on the OBSTACLE+DIFFRACTION case (one option changed per probe)
  static const V23Neg kNeg[] = {
      {"curvilinear", "OPTG != 1", [](S2Case* c) { c->p.optg = 3; }},
      {"oned", "ONED != 0", [](S2Case* c) { c->p.oned = 1; }},
      {"repeating_x", "KREPTX != 0", [](S2Case* c) { c->p.kreptx = 1; }},
      {"spherical", "KSPHER != 0", [](S2Case* c) { c->p.kspher = 1; }},
      {"nonstat", "NSTATC/NSTATM != 0", [](S2Case* c) { c->p.nstatc = 1; }},
      {"nonstat_m", "NSTATC/NSTATM != 0", [](S2Case* c) { c->p.nstatm = 1; }},
      {"hotstart_icond4", "ICOND not in", [](S2Case* c) { c->p.icond = 4; }},
      {"dyndep", "DYNDEP != 0", [](S2Case* c) { c->p.dyndep = 1; }},
      {"current", "ICUR != 0", [](S2Case* c) { c->p.icur = 1; }},
      {"sector", "FULCIR != 1", [](S2Case* c) { c->p.fulcir = 0; }},
      {"s_and_l", "PROPSC not in", [](S2Case* c) { c->p.propsc = 3; }},
      {"diffr_sordup", "IDIFFR = 1 with PROPSC != 1", [](S2Case* c) { c->p.propsc = 2; }},
      {"refrac_off", "IREFR != 1", [](S2Case* c) { c->p.irefr = 0; }},
      {"fshift_off", "ITFRE != 1", [](S2Case* c) { c->p.itfre = 0; }},
      {"rescale_off", "BRESCL != 1", [](S2Case* c) { c->p.brescl = 0; }},
      {"ladds", "LADDS != 0", [](S2Case* c) { c->p.ladds = 1; }},
      {"underrelax_pnums30", "PNUMS(30)", [](S2Case* c) { c->p.pnums[29] = 0.01f; }},
      {"wavage", "WAVAGE", [](S2Case* c) { c->p.wavage = 1.f; }},
      {"gen1", "IGEN != 3", [](S2Case* c) { c->p.igen = 1; }},
      {"gen2", "IGEN != 3", [](S2Case* c) { c->p.igen = 2; }},
      {"gen4", "IGEN != 3", [](S2Case* c) { c->p.igen = 4; }},
      {"gen3_komen", "IWIND not in", [](S2Case* c) { c->p.iwind = 3; c->p.iwcap = 1; }},
      {"janssen", "IWIND not in", [](S2Case* c) { c->p.iwind = 4; }},
      {"st6", "IWIND not in", [](S2Case* c) { c->p.iwind = 8; c->p.iwcap = 8; }},
      {"drag_zijlema", "IDRAG != 1", [](S2Case* c) { c->p.iwind = 5; c->p.iwcap = 7; c->p.idrag = 2; }},
      {"wcap_komen", "IWCAP not in", [](S2Case* c) { c->p.iwcap = 1; }},
      {"xnl51", "IQUAD not in", [](S2Case* c) { c->p.iquad = 51; }},
      {"xnl53", "IQUAD not in", [](S2Case* c) { c->p.iquad = 53; }},
      {"mdia", "IQUAD not in", [](S2Case* c) { c->p.iquad = 4; }},
      {"triad_spb", "ITRIAD not in", [](S2Case* c) { c->p.itriad = 2; }},
      {"triad_lta11", "ITRIAD not in", [](S2Case* c) { c->p.itriad = 11; }},
      {"biphase", "IBIPH != 1", [](S2Case* c) { c->p.itriad = 5; c->p.ibiph = 2; }},
      {"surf_tg", "ISURF not in", [](S2Case* c) { c->p.isurf = 4; }},
      {"surf_salmon", "ISURF not in", [](S2Case* c) { c->p.isurf = 7; }},
      {"ifrsrf", "IFRSRF != 0", [](S2Case* c) { c->p.ifrsrf = 1; }},
      {"idisrf", "IDISRF != 0", [](S2Case* c) { c->p.idisrf = 1; }},
      {"fric_ripples", "IBOT not in", [](S2Case* c) { c->p.ibot = 5; }},
      {"fric_var", "IBOT not in", [](S2Case* c) { c->p.ibot = 4; }},
      {"setup", "LSETUP != 0", [](S2Case* c) { c->p.lsetup = 1; }},
      {"surfbeat", "LSRFB != 0", [](S2Case* c) { c->p.lsrfb = 1; }},
      {"qcm", "IQCM != 0", [](S2Case* c) { c->p.iqcm = 1; }},
      {"vegetation", "IVEG != 0", [](S2Case* c) { c->p.iveg = 1; }},
      {"mud", "IMUD != 0", [](S2Case* c) { c->p.imud = 1; }},
      {"ice", "IICE != 0", [](S2Case* c) { c->p.iice = 4; }},
      {"turbulence", "ITURBV != 0", [](S2Case* c) { c->p.iturbv = 1; }},
      {"bragg", "IBRAG != 0", [](S2Case* c) { c->p.ibrag = 4; }},
      {"var_mud", "VARNPL/VARMUD", [](S2Case* c) { c->p.varmud = 1; }},
      {"obst_dam_dang", "TRTYPE not in", [](S2Case* c) { c->obsts[0].trtype = 2; }},
      {"obst_trans1d", "TRTYPE not in", [](S2Case* c) { c->obsts[0].trtype = 11; }},
      {"obst_trans2d", "TRTYPE not in", [](S2Case* c) { c->obsts[0].trtype = 12; }},
      {"idiffr_2", "IDIFFR not in", [](S2Case* c) { c->p.idiffr = 2; }},
      // critic Pass-1 A1: oracle quirk Q1 (ISURF = 0 with the action limiter on: PHILIM reads the undefined QB)
      {"q1_off_brea_limiter", "oracle quirk Q1", [](S2Case* c) { c->p.isurf = 0; }},
      {"q1_westh_off_brea", "oracle quirk Q1",
       [](S2Case* c) { c->p.isurf = 0; c->p.iwind = 5; c->p.iwcap = 7; c->p.iquad = 2; }},
      // critic Pass-1 A2: biphase arms without triads, all-dry / non-finite state, unfixtured numerics and fields
      {"biph3_triads_off", "IBIPH not in {0, 1}", [](S2Case* c) { c->p.itriad = 0; c->p.ibiph = 3; }},
      {"biph2_triads_off", "IBIPH not in {0, 1}", [](S2Case* c) { c->p.itriad = 0; c->p.ibiph = 2; }},
      {"all_dry", "no wet grid point", [](S2Case* c) {
         auto* d = c->compda_init.data() + static_cast<size_t>(c->p.jdp2) * static_cast<size_t>(c->p.mcgrd);
         for (int32_t k = 0; k < c->p.mcgrd; ++k) d[k] = 0.f;
       }},
      {"slot1_wet", "DEP2(1) > DEPMIN", [](S2Case* c) {
         c->compda_init[static_cast<size_t>(c->p.jdp2) * static_cast<size_t>(c->p.mcgrd)] = 5.f;
       }},
      {"dep2_nan", "non-finite COMPDA(:,JDP2)", [](S2Case* c) {
         c->compda_init[static_cast<size_t>(c->p.jdp2) * static_cast<size_t>(c->p.mcgrd) + 3u] = std::nanf("");
       }},
      {"qb_nan", "non-finite COMPDA(:,JQB)", [](S2Case* c) {
         c->compda_init[static_cast<size_t>(c->p.jqb) * static_cast<size_t>(c->p.mcgrd) + 3u] = std::nanf("");
       }},
      {"wx2_inf", "non-finite COMPDA(:,JWX2)", [](S2Case* c) {
         c->compda_init[static_cast<size_t>(c->p.jwx2) * static_cast<size_t>(c->p.mcgrd) + 2u] = std::numeric_limits<float>::infinity();
       }},
      {"wy2_nan", "non-finite COMPDA(:,JWY2)", [](S2Case* c) {
         c->compda_init[static_cast<size_t>(c->p.jwy2) * static_cast<size_t>(c->p.mcgrd) + 2u] = std::nanf("");
       }},
      {"frc2_nan", "non-finite COMPDA(:,JFRC2)", [](S2Case* c) {
         c->p.jfrc2 = c->p.jzel;
         c->compda_init[static_cast<size_t>(c->p.jzel) * static_cast<size_t>(c->p.mcgrd) + 4u] = std::nanf("");
       }},
      {"wlv2_nan", "non-finite COMPDA(:,JWLV2)", [](S2Case* c) {
         c->p.jwlv2 = c->p.jzel;
         c->compda_init[static_cast<size_t>(c->p.jzel) * static_cast<size_t>(c->p.mcgrd) + 4u] = std::nanf("");
       }},
      {"alpc_rotated", "ALPC != 0", [](S2Case* c) { c->p.alpc = 0.5235988f; }},
      {"agrow_swind0", "PWIND(31) > 1e-20", [](S2Case* c) { c->p.pwind[30] = 0.0015f; }},
      {"accur_pnums21", "PNUMS(21) != 1", [](S2Case* c) { c->p.pnums[20] = 0.f; }},
      {"refrac_pnums32", "INT(PNUMS(32)) != 1", [](S2Case* c) { c->p.pnums[31] = 0.f; }},
      {"cas_pnums29", "INT(PNUMS(29|33|35)) != 0", [](S2Case* c) { c->p.pnums[28] = 1.f; }},
      {"cad_pnums33", "INT(PNUMS(29|33|35)) != 0", [](S2Case* c) { c->p.pnums[32] = 1.f; }},
      {"frlim_pnums35", "INT(PNUMS(29|33|35)) != 0", [](S2Case* c) { c->p.pnums[34] = -1.f; }},
      {"var_wlev", "VARWLV != 0", [](S2Case* c) { c->p.varwlv = 1; }},
      {"var_wind", "VARWI != 0", [](S2Case* c) { c->p.varwi = 1; }},
      {"var_fric", "VARFR != 0", [](S2Case* c) { c->p.varfr = 1; }},
      {"var_fric_ibot1", "VARFR != 0", [](S2Case* c) { c->p.ibot = 1; c->p.varfr = 1; }},
      {"westh_wind_no_wcap", "IWIND = 5 without IWCAP = 7", [](S2Case* c) { c->p.iwind = 5; c->p.iwcap = 0; }},
  };
  int nneg = 0;
  for (const V23Neg& n : kNeg) {
    S2Case m = cod;
    n.mut(&m);
    std::string ws, wa;
    const bool scope = swg::s2::s2_release_scope(m, &ws);
    const bool adm = swg::s2::s2_release_admissible(m, &wa);
    check(!scope && !adm && ws.find(n.why) != std::string::npos && ws.find("gpu-implemented") != std::string::npos,
          std::string("V23b release refuses ") + n.name + " (scope=" + ws + " | admissible=" + wa + ")");
    ++nneg;
  }
  // A1 on every promoted shape (DIFFRACTION, OBSTACLE, OBSTACLE+DIFFRACTION): GEN3 WESTH + OFF BREA + limiter on is
  // refused; the same cases with the limiter off (SWAN's OFF QUAD path, PNUMS(20) = 1e20) stay in scope
  const char* const q1_names[3] = {"DIFFRACTION", "OBSTACLE", "OBSTACLE+DIFFRACTION"};
  const S2Case* const q1_cases[3] = {&cd, &co, &cod};
  for (int qi = 0; qi < 3; ++qi) {
    const char* const q1_name = q1_names[qi];
    S2Case m = *q1_cases[qi];
    m.p.isurf = 0;
    m.p.iwind = 5;
    m.p.iwcap = 7;
    m.p.iquad = 2;
    std::string ws;
    check(!swg::s2::s2_release_scope(m, &ws) && ws.find("oracle quirk Q1") != std::string::npos,
          std::string("V23b Q1 refuses GEN3 WESTH + OFF BREA + limiter on ") + q1_name + " (" + ws + ")");
    m.p.pnums[19] = 1.0e20f;
    m.p.iquad = 0;
    ws.clear();
    check(swg::s2::s2_release_scope(m, &ws), std::string("V23b ISURF = 0 with the limiter off stays in scope ") +
                                                 q1_name + " (" + ws + ")");
    ++nneg;
  }
  std::printf("{\"v23_release_negatives\":%d}\n", nneg);
  ++*checks_run;

  // V23c: hosted session in release scope
  {
    swg::Capsule cap;
    check(cap.load(cap_n, &err), "V23c load plain capsule: " + err);
    swg::CapsuleSource src(cap);
    const swg::S2SessionStats st0 = swg::S2Session::get().stats();
    const uint64_t r0 = rebuilds();
    int owner = 0;
    std::string why;
    bool busy = false;
    const bool ok = swg::S2Session::get().admit(&owner, src, &why, &busy, true);
    if (ok) swg::S2Session::get().release(&owner);
    const swg::S2SessionStats st1 = swg::S2Session::get().stats();
    check(!ok && !busy && why.find("NUMOBS == 0 and IDIFFR == 0") != std::string::npos &&
              why.find("gpu-implemented") != std::string::npos && st1.admissions == st0.admissions &&
              st1.generations_built == st0.generations_built &&
              st1.failed_replacements == st0.failed_replacements && rebuilds() == r0,
          "V23c release-scope session refuses the plain Stage-2 capsule before touching state (why=" + why + ")");
  }
  {
    S2State fr;
    check(fresh_public(cap_d, &fr, &err), "V23c fresh public diffraction solve: " + err);
    swg::Capsule cap;
    check(cap.load(cap_d, &err), "V23c load diffraction capsule: " + err);
    swg::CapsuleSource src(cap);
    int owner = 0;
    std::string why;
    bool busy = false;
    const bool ok = swg::S2Session::get().admit(&owner, src, &why, &busy, true);
    check(ok && !busy, "V23c release-scope session admits the DIFFRACTION capsule (why=" + why + ")");
    if (ok) {
      swg::S2Outcome out;
      const bool solved = swg::S2Session::get().solve(&owner, 1, &out);
      std::vector<float> ac2(fr.ac2.size(), -1.f), compda(fr.compda.size(), -1.f);
      std::string terr;
      const bool handed = solved && swg::S2Session::get().to_host(&owner, ac2.data(), compda.data(), &terr);
      check(solved && handed && bits_equal(ac2, fr.ac2) && bits_equal(compda, fr.compda),
            "V23c release-scope DIFFRACTION solve [" + out.backend + "] == public s2_solve_cpu bit for bit (" +
                out.why + terr + ")");
      std::int64_t passes = -1;
      const size_t at = out.json.find("\"diffrac_passes\":");
      if (at != std::string::npos) passes = std::strtoll(out.json.c_str() + at + 17, nullptr, 10);
      check(passes > 0, "V23c diffraction branch taken (diffrac_passes=" + std::to_string(passes) + ")");
      swg::S2Session::get().release(&owner);
    }
  }
  // V23c hosted negatives (critic Pass-1 A1/A2) through the release-scope session. (1) warm path: the DIFFRACTION
  // generation is published; a step of the SAME spec whose COMPDA has a non-finite QB keeps the generation key (COMPDA
  // is step state) and s2_step_admissible, so only the release state scope on the step can refuse it: no replacement
  // attempted (failed_replacements, generations_built unchanged)
  {
    S2Case base;
    check(swg::s2::s2_load_capsule_file(cap_d, &base, &err), "V23c reload diffraction capsule: " + err);
    std::vector<float> cq(base.compda_init.begin(), base.compda_init.end());
    cq[static_cast<size_t>(base.p.jqb) * static_cast<size_t>(base.p.mcgrd) + 3u] = std::nanf("");
    std::vector<float> dry(base.compda_init.begin(), base.compda_init.end());
    for (size_t k = 0; k < static_cast<size_t>(base.p.mcgrd); ++k)
      dry[static_cast<size_t>(base.p.jdp2) * static_cast<size_t>(base.p.mcgrd) + k] = 0.f;
    struct HNeg {
      const char* tag;
      std::string cap;
      const char* why;
      bool warm;
    };
    const HNeg hn[] = {
        {"warm_qb_nan", write_v23_diffr("v23_warm_qb_nan", rs, {}, &cq), "non-finite COMPDA(:,JQB)", true},
        {"all_dry", write_v23_diffr("v23_all_dry", rs, {}, &dry), "no wet grid point", false},
        {"q1_limiter", write_v23_diffr("v23_q1", rs, {{"ISURF", 0}}), "oracle quirk Q1", false},
        {"biph3_triads_off", write_v23_diffr("v23_biph3", rs, {{"IBIPH", 3}}), "IBIPH not in {0, 1}", false},
    };
    for (const HNeg& h : hn) {
      swg::Capsule cap;
      check(cap.load(h.cap, &err), std::string("V23c load ") + h.tag + ": " + err);
      swg::CapsuleSource src(cap);
      const swg::S2SessionStats st0 = swg::S2Session::get().stats();
      int owner = 0;
      std::string why;
      bool busy = false;
      const bool ok = swg::S2Session::get().admit(&owner, src, &why, &busy, true);
      if (ok) swg::S2Session::get().release(&owner);
      const swg::S2SessionStats st1 = swg::S2Session::get().stats();
      const bool warm_ok = !h.warm || (st1.failed_replacements == st0.failed_replacements &&
                                       st1.generations_built == st0.generations_built && st1.generation == st0.generation);
      check(!ok && !busy && why.find(h.why) != std::string::npos && why.find("gpu-implemented") != std::string::npos &&
                st1.admissions == st0.admissions && warm_ok,
            std::string("V23c release-scope session refuses ") + h.tag + (h.warm ? " on the warm path" : "") +
                " (why=" + why + ")");
      std::remove(h.cap.c_str());
    }
  }
  ++*checks_run;
#if !SWG_S2_SESSION_VALIDATION
  // V23d: release swg_create of the DIFFRACTION capsule (gate first, then the release-scope S2 slice).
  // Post-flip (v2.3.0): an uncapped strict release build MUST admit and solve bit-identically; a capped release
  // build (prod / unvalidated CUDA arch, kValidatedCap == GpuImplemented) MUST refuse at the feature gate.
  {
    setenv("SWG_FALLBACK", "none", 1);
    S2State fr;
    check(fresh_public(cap_d, &fr, &err), "V23d fresh public diffraction solve: " + err);
    OwnedSpec s;
    check(s.load_capsule(cap_d, "v23_release_diffr"), "V23d load spec");
    const HostRun hr = host_run(s);
    const bool uncapped = swg::validated_cap() == swg::FeatureStatus::GpuValidated;
    if (uncapped) {
      check(hr.admitted && hr.create == SWG_OK && hr.advance == SWG_OK && hr.sync == SWG_OK && bits_equal(hr.ac2, fr.ac2) &&
                bits_equal(hr.compda, fr.compda),
            "V23d uncapped release MUST admit the promoted DIFFRACTION case and solve it bit-identically (why=" +
                hr.why + ")");
    } else {
      check(!hr.admitted && hr.create == SWG_OK && hr.why.find("is gpu-implemented") != std::string::npos,
            "V23d capped release MUST refuse DIFFRACTION at the feature gate (why=" + hr.why + ")");
    }
    std::printf("{\"v23_release_create\":\"%s\"}\n", hr.admitted ? "admitted" : "refused_by_gate");
  }
  ++*checks_run;
#endif
  std::remove(cap_d.c_str());
  std::remove(cap_n.c_str());
}

// --release-caps <hosted.swgc> ... (lane v23-s2-obs-diffr gate, tests/s2/test_v23_obs_diffr.py): every real hosted
// capsule of a v23 deck through the RELEASE-scope session path: s2_release_admissible on the strict public loader,
// S2Session::admit(release_only = true), solve on the build's default backend, to_host, bit-compared with the public
// s2_solve_cpu. One JSON line per capsule; a fail-closed counter abandonment is reported, never hidden.
int v23_release_caps(const std::vector<std::string>& caps) {
  int bad = 0;
  for (const std::string& cp : caps) {
    std::string err, why, rwhy, terr;
    S2Case c;
    swg::Capsule cap;
    const bool loaded = cap.load(cp, &err);
    swg::CapsuleSource src(cap);
    const bool strict = loaded && swg::s2::s2_load_capsule(src, &c, &err);
    const bool rel = strict && swg::s2::s2_release_admissible(c, &rwhy);
    int owner = 0;
    bool busy = false;
    const bool admitted = loaded && swg::S2Session::get().admit(&owner, src, &why, &busy, true);
    bool solved = false, handed = false, equal = false;
    std::string backend, swhy;
    if (admitted) {
      swg::S2Outcome out;
      solved = swg::S2Session::get().solve(&owner, 1, &out);
      backend = out.backend;
      swhy = out.why;
      if (solved) {
        S2State fr;
        if (fresh_public(cp, &fr, &err)) {
          std::vector<float> ac2(fr.ac2.size(), -1.f), compda(fr.compda.size(), -1.f);
          handed = swg::S2Session::get().to_host(&owner, ac2.data(), compda.data(), &terr);
          equal = handed && bits_equal(ac2, fr.ac2) && bits_equal(compda, fr.compda);
        }
      }
      swg::S2Session::get().release(&owner);
    }
    const bool abandoned_msgerr = admitted && !solved && abandoned_on_obst_msgerr(swhy);
    if (!(rel && admitted && ((solved && equal) || abandoned_msgerr))) ++bad;
    std::printf("{\"release_cap\":\"%s\",\"release_admissible\":%s,\"admitted\":%s,\"solved\":%s,"
                "\"backend\":\"%s\",\"bits_equal_public_cpu\":%s,\"abandoned_obst_msgerr\":%s,\"why\":\"%s\"}\n",
                cp.c_str(), rel ? "true" : "false", admitted ? "true" : "false", solved ? "true" : "false",
                backend.c_str(), equal ? "true" : "false", abandoned_msgerr ? "true" : "false",
                json_escape_min(rel ? (admitted ? swhy : why) : rwhy + err).c_str());
  }
  std::printf("v23_release_caps: caps=%zu bad=%d\n", caps.size(), bad);
  return bad == 0 ? 0 : 1;
}

// --release-refuse-caps <hosted.swgc> ... (lane v23-s2-obs-diffr gate, critic Pass-1 A1/A2): real hosted capsules of
// decks OUTSIDE the release scope (GEN3 WESTH + OFF BREA + OBSTACLE / DIFFRAC, TRIAD BIPH DEWIT + OFF TRIAD, all-dry,
// AGROW, rotated grid): the strict loader must accept the capsule, s2_release_admissible must refuse it and the
// release-scope session must refuse it without solving. One JSON line per capsule (both reasons, for the scorer).
int v23_release_refuse_caps(const std::vector<std::string>& caps) {
  int bad = 0;
  for (const std::string& cp : caps) {
    std::string err, why, rwhy;
    S2Case c;
    swg::Capsule cap;
    const bool loaded = cap.load(cp, &err);
    swg::CapsuleSource src(cap);
    const bool strict = loaded && swg::s2::s2_load_capsule(src, &c, &err);
    const bool rel = strict && swg::s2::s2_release_admissible(c, &rwhy);
    int owner = 0;
    bool busy = false;
    const bool admitted = loaded && swg::S2Session::get().admit(&owner, src, &why, &busy, true);
    if (admitted) swg::S2Session::get().release(&owner);
    if (!strict || rel || admitted || busy) ++bad;
    std::printf("{\"release_refuse_cap\":\"%s\",\"strict_loaded\":%s,\"release_admissible\":%s,\"admitted\":%s,"
                "\"scope_why\":\"%s\",\"session_why\":\"%s\"}\n",
                cp.c_str(), strict ? "true" : "false", rel ? "true" : "false", admitted ? "true" : "false",
                json_escape_min(strict ? rwhy : err).c_str(), json_escape_min(why).c_str());
  }
  std::printf("v23_release_refuse_caps: caps=%zu bad=%d\n", caps.size(), bad);
  return bad == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  const char* td = std::getenv("TMPDIR");
  g_tmp = std::string(td && *td ? td : "/tmp") + "/swg_s2_session_" + std::to_string(static_cast<long>(getpid()));
  if (mkdir(g_tmp.c_str(), 0700) != 0) {
    std::fprintf(stderr, "cannot create %s\n", g_tmp.c_str());
    return 2;
  }
  std::vector<std::string> real_caps, release_caps, refuse_caps;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--caps") {
      while (i + 1 < argc && argv[i + 1][0] != '-') real_caps.push_back(argv[++i]);
    } else if (std::string(argv[i]) == "--release-caps") {
      while (i + 1 < argc && argv[i + 1][0] != '-') release_caps.push_back(argv[++i]);
    } else if (std::string(argv[i]) == "--release-refuse-caps") {
      while (i + 1 < argc && argv[i + 1][0] != '-') refuse_caps.push_back(argv[++i]);
    } else {
      std::fprintf(stderr,
                   "usage: %s [--caps <hosted.swgc> ...] [--release-caps <hosted.swgc> ...] "
                   "[--release-refuse-caps <hosted.swgc> ...]\n",
                   argv[0]);
      return 2;
    }
  }
  if (!release_caps.empty() || !refuse_caps.empty()) {
    int rc = 0;
    if (!release_caps.empty()) rc |= v23_release_caps(release_caps);
    if (!refuse_caps.empty()) rc |= v23_release_refuse_caps(refuse_caps);
    rmdir(g_tmp.c_str());
    return rc;
  }
  const std::string rec_path = g_tmp + "/run.jsonl";
  setenv("SWG_ADMIT", "implemented", 1);
  setenv("SWG_FALLBACK", "none", 1);
  setenv("SWG_RUN_RECORD", rec_path.c_str(), 1);
  if (!std::getenv("SWG_BACKEND")) setenv("SWG_BACKEND", "cpu", 1);
#if defined(SWG_HAVE_CUDA)
  // Exit-order guard (pre-existing, not S2): TransportSession keeps its CUDA executor between solves (tsession.cpp
  // reuse at :312) inside a function-local static that is constructed at the first swg_create. Created before the CUDA
  // runtime, its destructor ran AFTER the runtime's own exit teardown, so the retained 26,504-byte transport arena was
  // never freed (compute-sanitizer leak; reproduces with main's test_unstruct_busy). Initializing the runtime first
  // makes the exit handlers run LIFO: TransportSession frees its executor, then the runtime tears down; memcheck
  // --leak-check full then checks that this release really happens. Owner fix proposed via INBOX.
  if (std::string(std::getenv("SWG_BACKEND")) == "cuda") cudaFree(nullptr);
#endif

  std::vector<std::string> made;
  const S2Synth base;
  const std::string cap_a = write_s2("s2_a", base);
  made.push_back(cap_a);
  int checks_run = 0;

#if SWG_S2_SESSION_VALIDATION
  // ---------------------------------------------------------------- P1
  p1_direct(cap_a);
  ++checks_run;

  // ---------------------------------------------------------------- P2 cold -> warm, == fresh public
  S2State fresh;
  std::string err;
  check(fresh_public(cap_a, &fresh, &err), "P2 fresh public solve: " + err);
  HostRun cold, warm;
  uint64_t gen_cold = 0;
  {
    OwnedSpec s;
    check(s.load_capsule(cap_a, "s2_cold"), "P2 load spec");
    const swg::S2SessionStats st0 = swg::S2Session::get().stats();
    cold = host_run(s);
    const swg::S2SessionStats st1 = swg::S2Session::get().stats();
    check(cold.create == SWG_OK && cold.admitted && cold.advance == SWG_OK && cold.sync == SWG_OK,
          "P2 cold hosted S2 solve (create=" + std::to_string(cold.create) + " adv=" + std::to_string(cold.advance) +
              " sync=" + std::to_string(cold.sync) + " why=" + cold.why + ")");
    check(last_record_line(rec_path).find("\"slice\":\"s2\"") != std::string::npos,
          "P2 run record names slice s2: " + last_record_line(rec_path));
    check(st1.generations_built == st0.generations_built + 1, "P2 cold create built one generation");
    gen_cold = st1.generation;
  }
  {
    OwnedSpec s;
    check(s.load_capsule(cap_a, "s2_warm"), "P2 load spec (warm)");
    const swg::S2SessionStats st0 = swg::S2Session::get().stats();
    const uint64_t r0 = rebuilds();
    warm = host_run(s);
    const uint64_t r1 = rebuilds();
    const swg::S2SessionStats st1 = swg::S2Session::get().stats();
    check(warm.create == SWG_OK && warm.admitted && warm.advance == SWG_OK && warm.sync == SWG_OK,
          "P2 warm hosted S2 solve (why=" + warm.why + ")");
    check(st1.warm_reuses == st0.warm_reuses + 1 && st1.generations_built == st0.generations_built &&
              st1.generation == gen_cold,
          "P2 warm create reused generation " + std::to_string(gen_cold));
    check(r1 == r0, "P2 warm solve rebuilt " + std::to_string(r1 - r0) + " tables (want 0)");
  }
  {
    TSpec t0;
    build_s2_spec(&t0, base);
    const std::vector<float> ac2_0 = t0.fvec("AC2");
    size_t nch = 0;
    for (size_t i = 0; i < ac2_0.size() && i < cold.ac2.size(); ++i) nch += (ac2_0[i] != cold.ac2[i]) ? 1u : 0u;
    std::printf("{\"p2_changed_ac2\":%zu,\"of\":%zu,\"iters\":%d}\n", nch, ac2_0.size(), fresh.stats.iters_run);
    check(nch > ac2_0.size() / 4, "P2 the solve changes AC2 (discriminating case)");
  }
  check(bits_equal(cold.ac2, fresh.ac2) && bits_equal(cold.compda, fresh.compda), "P2 cold hosted == fresh public");
  check(bits_equal(warm.ac2, fresh.ac2) && bits_equal(warm.compda, fresh.compda), "P2 warm hosted == fresh public");
  std::printf("{\"p2\":{\"cold_wall_ms\":%.3f,\"warm_wall_ms\":%.3f,\"prepare_ms\":%.3f}}\n", cold.wall_ms, warm.wall_ms,
              swg::S2Session::get().stats().last_prepare_ms);
  ++checks_run;

  // ---------------------------------------------------------------- P3 warm continuation (3 steps)
  {
    std::vector<float> ac2 = cold.ac2, compda = cold.compda;
    // the synthetic stationary case reaches its fixed point within one solve (upwind Gauss-Seidel, linear sources):
    // each continuation step updates the incoming western boundary spectra like SNEXTI does, so that the warm
    // step has to do real work
    const size_t nb = static_cast<size_t>(base.mdc * base.msc);
    for (int step = 2; step <= 4; ++step) {
      for (int32_t iy = 0; iy < base.myc; ++iy) {
        const size_t kp0 = static_cast<size_t>(1 + iy * base.mxc);
        for (size_t b = 0; b < nb; ++b) ac2[kp0 * nb + b] *= 1.f + 0.1f * static_cast<float>(step);
      }
      const std::vector<float> ac2_in = ac2;
      const std::string cp = write_s2("s2_step" + std::to_string(step), base, &ac2, &compda);
      made.push_back(cp);
      S2State fr;
      check(fresh_public(cp, &fr, &err), "P3 fresh public step " + std::to_string(step) + ": " + err);
      OwnedSpec s;
      check(s.load_capsule(cp, "s2_step"), "P3 load spec");
      const uint64_t r0 = rebuilds();
      const swg::S2SessionStats st0 = swg::S2Session::get().stats();
      const HostRun hr = host_run(s);
      const swg::S2SessionStats st1 = swg::S2Session::get().stats();
      check(hr.advance == SWG_OK && hr.sync == SWG_OK, "P3 step " + std::to_string(step) + " hosted: " + hr.why);
      check(rebuilds() == r0 && st1.warm_reuses == st0.warm_reuses + 1,
            "P3 step " + std::to_string(step) + " warm (0 rebuilds, reused generation)");
      check(bits_equal(hr.ac2, fr.ac2) && bits_equal(hr.compda, fr.compda),
            "P3 step " + std::to_string(step) + " warm continuation == fresh public");
      check(!bits_equal(hr.ac2, ac2_in), "P3 step " + std::to_string(step) + " advanced the state");
      ac2 = hr.ac2;
      compda = hr.compda;
    }
    ++checks_run;
  }

  // ---------------------------------------------------------------- P4 caller mutation after upload
  {
    OwnedSpec s;
    check(s.load_capsule(cap_a, "s2_mut"), "P4 load spec");
    const HostRun hr = host_run(s, /*scribble_after_create=*/true);
    check(hr.advance == SWG_OK && hr.sync == SWG_OK, "P4 hosted solve after host scribble: " + hr.why);
    check(bits_equal(hr.ac2, fresh.ac2) && bits_equal(hr.compda, fresh.compda),
          "P4 host mutation between create and advance has no effect (session owns the step state)");
    ++checks_run;
  }

  // ---------------------------------------------------------------- P5 failed replacement / failed advance / rollback
  {
    const swg::S2SessionStats st0 = swg::S2Session::get().stats();
    // invalid replacement: NaN in a CASE parameter array (PSURF) -> s2_load_hosted / prepare refuse
    TSpec bad;
    build_s2_spec(&bad, base);
    std::vector<float> ps = bad.fvec("PSURF");
    ps[1] = std::nanf("");
    bad.set_fvec("PSURF", ps);
    const std::string bp = g_tmp + "/s2_bad.swgc";
    check(bad.write(bp), "P5 write bad capsule");
    made.push_back(bp);
    OwnedSpec sb;
    check(sb.load_capsule(bp, "s2_bad"), "P5 load bad spec");
    const uint32_t crc0 = sb.state_crc();
    swg_handle* h = nullptr;
    const int32_t c = swg_create(sb.spec, &h);
    int32_t be = 0;
    const int32_t a = h ? swg_advance(h, SWG_UNTIL_SOLVE, &be) : SWG_ERR_ARG;
    check(c == SWG_OK && h && swg_admitted(h) == 0 && a == SWG_ERR_NO_FALLBACK && sb.state_crc() == crc0,
          "P5 invalid replacement refused, fallback none -> -4, host untouched (create=" + std::to_string(c) +
              " adv=" + std::to_string(a) + " why=" + reason(h) + ")");
    if (h) swg_destroy(h);
    const swg::S2SessionStats st1 = swg::S2Session::get().stats();
    check(st1.failed_replacements == st0.failed_replacements + 1 && st1.generation == st0.generation &&
              st1.generations_built == st0.generations_built,
          "P5 failed replacement kept generation " + std::to_string(st0.generation));
    // the following valid create is warm again and exact
    OwnedSpec s;
    check(s.load_capsule(cap_a, "s2_after_bad"), "P5 load good spec");
    const uint64_t r0 = rebuilds();
    const HostRun hr = host_run(s);
    check(hr.advance == SWG_OK && rebuilds() == r0 && swg::S2Session::get().stats().warm_reuses == st1.warm_reuses + 1,
          "P5 valid create after failed replacement is warm (why=" + hr.why + ")");
    check(bits_equal(hr.ac2, fresh.ac2) && bits_equal(hr.compda, fresh.compda), "P5 result after failed replacement exact");

    // failed advance: an abandoned solve (validation hook selects an unavailable backend) leaves the host untouched
    if (!swg::s2::s2_cuda_available()) {
      OwnedSpec sf;
      check(sf.load_capsule(cap_a, "s2_fail_adv"), "P5 load spec (failed advance)");
      const uint32_t crc = sf.state_crc();
      setenv("SWG_BACKEND", "cuda", 1);
      swg_handle* hf = nullptr;
      const int32_t cf = swg_create(sf.spec, &hf);
      int32_t bf = 0;
      check(cf == SWG_OK && hf && swg_admitted(hf) == 1 && swg_snapshot(hf) == SWG_OK, "P5 failed-advance create");
      const int32_t af = hf ? swg_advance(hf, SWG_UNTIL_SOLVE, &bf) : SWG_ERR_ARG;
      int64_t ep = 0;
      const int32_t sf_rc = hf ? swg_sync(hf, sf.spec, "*", SWG_TO_HOST, &ep) : SWG_ERR_ARG;
      check(af == SWG_ERR_NO_FALLBACK && sf_rc != SWG_OK && sf.state_crc() == crc,
            "P5 abandoned solve: -4, no sync, host untouched (adv=" + std::to_string(af) + ")");
      check(hf && swg_restore(hf) == SWG_OK && sf.state_crc() == crc, "P5 restore after failed advance is a no-op");
      if (hf) swg_destroy(hf);
      setenv("SWG_BACKEND", "cpu", 1);
      OwnedSpec s2;
      check(s2.load_capsule(cap_a, "s2_after_fail"), "P5 load spec after failed advance");
      const HostRun ok2 = host_run(s2);
      check(ok2.advance == SWG_OK && bits_equal(ok2.ac2, fresh.ac2), "P5 next create after failed advance admits, exact");
    }
    // destroy without advance releases the session; the generation survives (next create warm)
    {
      OwnedSpec sd;
      check(sd.load_capsule(cap_a, "s2_destroy"), "P5 load spec (destroy)");
      swg_handle* hd = nullptr;
      check(swg_create(sd.spec, &hd) == SWG_OK && hd && swg_admitted(hd) == 1, "P5 create (destroy without advance)");
      if (hd) swg_destroy(hd);
      OwnedSpec s3;
      check(s3.load_capsule(cap_a, "s2_recreate"), "P5 load spec (recreate)");
      const swg::S2SessionStats sa = swg::S2Session::get().stats();
      const HostRun ok3 = host_run(s3);
      check(ok3.advance == SWG_OK && swg::S2Session::get().stats().warm_reuses == sa.warm_reuses + 1 &&
                bits_equal(ok3.ac2, fresh.ac2),
            "P5 destroy/recreate: warm and exact");
    }
    ++checks_run;
  }

  // ---------------------------------------------------------------- P6 busy matrix (4 families) + token expiry
  {
    auto make4 = [&](int idx, OwnedSpec* out) -> bool {
      if (idx == 3) return out->load_capsule(cap_a, "s2");
      const std::string none[3];
      return make_spec(idx, none, false, out);
    };
    int pairs = 0;
    for (int ai = 0; ai < 4; ++ai) {
      for (int bi = 0; bi < 4; ++bi) {
        OwnedSpec sa, sb;
        check(make4(ai, &sa) && make4(bi, &sb), "P6 build specs");
        const std::string tag = "P6 " + sa.label + "->" + sb.label;
        const uint32_t bcrc = sb.state_crc();
        swg_handle *ha = nullptr, *hb = nullptr, *hb2 = nullptr;
        const int32_t ca = swg_create(sa.spec, &ha);
        check(ca == SWG_OK && ha && swg_admitted(ha) == 1, tag + ": A admits (" + reason(ha) + ")");
        const int32_t cb = swg_create(sb.spec, &hb);
        int32_t be = 0;
        int64_t ep = 0;
        const int32_t ab = hb ? swg_advance(hb, SWG_UNTIL_SOLVE, &be) : SWG_ERR_ARG;
        const int32_t yb = hb ? swg_sync(hb, sb.spec, "*", SWG_TO_HOST, &ep) : SWG_ERR_ARG;
        check(cb == SWG_ERR_BUSY && hb && swg_admitted(hb) == 0 && ab == SWG_ERR_BUSY && yb != SWG_OK &&
                  sb.state_crc() == bcrc,
              tag + ": B busy (-8), refused advance/sync, B untouched (create=" + std::to_string(cb) + ")");
        if (hb) swg_destroy(hb);
        check(ha && swg_snapshot(ha) == SWG_OK && swg_advance(ha, SWG_UNTIL_SOLVE, &be) == SWG_OK &&
                  swg_sync(ha, sa.spec, "*", SWG_TO_HOST, &ep) == SWG_OK,
              tag + ": A completes after busy B (" + reason(ha) + ")");
        if (ha) swg_destroy(ha);
        check(swg_create(sb.spec, &hb2) == SWG_OK && hb2 && swg_admitted(hb2) == 1, tag + ": B admits after destroy(A)");
        if (hb2) swg_destroy(hb2);
        ++pairs;
      }
    }
    check(pairs == 16, "P6 16 ordered pairs");

    // token expiry when the interrupting busy create is S2, and when an S2 create consumes the one-next-create token
    auto step = [&](OwnedSpec& sp, int64_t tok, int64_t* out_tok, std::string* rec) -> bool {
      if (tok != 0) check(swg_spec_put_predecessor(sp.spec, tok) == SWG_OK, "put_predecessor");
      swg_handle* h = nullptr;
      int32_t be = 0;
      int64_t ep = 0;
      if (swg_create(sp.spec, &h) != SWG_OK || !h || swg_admitted(h) != 1) {
        if (h) swg_destroy(h);
        return false;
      }
      const bool ok = swg_snapshot(h) == SWG_OK && swg_advance(h, SWG_UNTIL_SOLVE, &be) == SWG_OK &&
                      swg_sync(h, sp.spec, "*", SWG_TO_HOST, &ep) == SWG_OK;
      if (ok && out_tok) swg_state_token(h, out_tok);
      swg_destroy(h);
      if (rec) *rec = last_record_line(rec_path);
      return ok;
    };
    const std::string none2[2];
    uint32_t ref_crc = 0;
    {
      OwnedSpec s2;
      std::string rec;
      check(make_nonstat_spec(2, none2, false, &s2), "P6 token ref step 2");
      s2.scale_state(0.5f);
      check(step(s2, 0, nullptr, &rec) && rec.find("\"handoff\":\"upload\"") != std::string::npos, "P6 token ref upload");
      ref_crc = s2.state_crc();
    }
    // (a) busy S2 create expires the token
    {
      OwnedSpec s1, sb, s2;
      check(make_nonstat_spec(1, none2, false, &s1) && sb.load_capsule(cap_a, "s2") &&
                make_nonstat_spec(2, none2, false, &s2),
            "P6a specs");
      swg_handle *ha = nullptr, *hb = nullptr;
      int32_t be = 0;
      int64_t ep = 0, tok = 0;
      check(swg_create(s1.spec, &ha) == SWG_OK && swg_snapshot(ha) == SWG_OK &&
                swg_advance(ha, SWG_UNTIL_SOLVE, &be) == SWG_OK && swg_sync(ha, s1.spec, "*", SWG_TO_HOST, &ep) == SWG_OK &&
                swg_state_token(ha, &tok) == SWG_OK && tok != 0,
            "P6a transport step 1 + token");
      check(swg_create(sb.spec, &hb) == SWG_ERR_BUSY, "P6a S2 create busy (-8)");
      int64_t tok_after = -1;
      check(swg_state_token(ha, &tok_after) == SWG_OK && tok_after == 0, "P6a swg_state_token after busy S2 is 0");
      if (hb) swg_destroy(hb);
      if (ha) swg_destroy(ha);
      s2.scale_state(0.5f);
      std::string rec;
      check(step(s2, tok, nullptr, &rec) && rec.find("\"handoff\":\"upload\"") != std::string::npos &&
                s2.state_crc() == ref_crc,
            "P6a expired token -> upload, exact: " + rec);
    }
    // (b) an admitted S2 create consumes the one-next-create token
    {
      OwnedSpec s1, ss, s2;
      check(make_nonstat_spec(1, none2, false, &s1) && ss.load_capsule(cap_a, "s2") &&
                make_nonstat_spec(2, none2, false, &s2),
            "P6b specs");
      int64_t tok = 0;
      check(step(s1, 0, &tok, nullptr) && tok != 0, "P6b transport step 1 + token");
      check(step(ss, 0, nullptr, nullptr), "P6b S2 solve in between");
      s2.scale_state(0.5f);
      std::string rec;
      check(step(s2, tok, nullptr, &rec) && rec.find("\"handoff\":\"upload\"") != std::string::npos &&
                s2.state_crc() == ref_crc,
            "P6b token after an S2 create -> upload, exact: " + rec);
    }
    ++checks_run;
  }

  // ---------------------------------------------------------------- P7 sync contract
  {
    OwnedSpec s;
    check(s.load_capsule(cap_a, "s2_sync"), "P7 load spec");
    const uint32_t crc = s.state_crc();
    swg_handle* h = nullptr;
    int32_t be = 0;
    int64_t ep = 0;
    check(swg_create(s.spec, &h) == SWG_OK && h && swg_admitted(h) == 1 && swg_advance(h, SWG_UNTIL_SOLVE, &be) == SWG_OK,
          "P7 create+advance");
    {
      // SETUP2D PRINT record getter: no set-up in this case -> ran = 0 for every iteration, range checked
      const int32_t n = swg_solve_iterations(h);
      int32_t ran = -1, nit = -1, iconv = -1, iam = -1;
      float r0 = -1.f, r1 = -1.f, re = -1.f;
      bool all_zero = n > 0;
      for (int32_t i = 1; i <= n; ++i) {
        all_zero = all_zero && swg_solve_setup(h, i, &ran, &nit, &iconv, &iam, &r0, &r1, &re) == SWG_OK && ran == 0 &&
                   nit == 0 && r0 == 0.f && r1 == 0.f;
      }
      check(all_zero, "P7 swg_solve_setup: ran = 0 on every iteration of a case without set-up");
      check(swg_solve_setup(h, n + 1, &ran, &nit, &iconv, &iam, &r0, &r1, &re) == SWG_ERR_ARG &&
                swg_solve_setup(h, 0, &ran, &nit, &iconv, &iam, &r0, &r1, &re) == SWG_ERR_ARG &&
                swg_solve_setup(h, 1, nullptr, &nit, &iconv, &iam, &r0, &r1, &re) == SWG_ERR_ARG,
            "P7 swg_solve_setup range / null checks");
    }
    check(swg_sync(h, s.spec, "SRFB.EBIG", SWG_TO_HOST, &ep) != SWG_OK && s.state_crc() == crc,
          "P7 SRFB.EBIG sync on a SOLVE handle refused, host untouched");
    check(swg_sync(h, s.spec, "AC2", SWG_TO_HOST, &ep) != SWG_OK && s.state_crc() == crc,
          "P7 partial column sync refused, host untouched");
    check(swg_sync(h, s.spec, "*", SWG_TO_HOST, &ep) == SWG_OK, "P7 whole-state sync after refusals");
    check(swg_sync(h, s.spec, "*", SWG_TO_HOST, &ep) != SWG_OK, "P7 second sync refused (state handed over once)");
    if (h) swg_destroy(h);
    ++checks_run;
  }

  // ---------------------------------------------------------------- P8 dependency change -> new generation
  {
    // (a) a CASE parameter the derived tables / kernels read (JONSWAP friction coefficient PBOT(1))
    TSpec tf;
    build_s2_spec(&tf, base);
    std::vector<float> pb = tf.fvec("PBOT");
    pb[0] = 0.019f;  // SWAN JONSWAP: PBOT(3) is the coefficient read by SBOT (swanpre1.ftn FRIC JON)
    pb[1] = 0.019f;
    pb[2] = 0.019f;
    tf.set_fvec("PBOT", pb);
    const std::string pf = g_tmp + "/s2_pbot.swgc";
    check(tf.write(pf), "P8 write PBOT capsule");
    made.push_back(pf);
    S2State fr;
    check(fresh_public(pf, &fr, &err), "P8 fresh public (PBOT): " + err);
    OwnedSpec s;
    check(s.load_capsule(pf, "s2_pbot"), "P8 load spec (PBOT)");
    const swg::S2SessionStats st0 = swg::S2Session::get().stats();
    const HostRun hr = host_run(s);
    const swg::S2SessionStats st1 = swg::S2Session::get().stats();
    check(hr.advance == SWG_OK && st1.generations_built == st0.generations_built + 1 &&
              st1.warm_reuses == st0.warm_reuses && st1.generation != st0.generation,
          "P8 PBOT change built a new generation (why=" + hr.why + ")");
    check(bits_equal(hr.ac2, fr.ac2) && bits_equal(hr.compda, fr.compda) && !bits_equal(hr.ac2, fresh.ac2),
          "P8 PBOT change == fresh public of the changed case, != the old case");
    // (b) a depth change (COMPDA step state): whatever the generation decision, the result equals a fresh solve
    S2Synth deeper = base;
    deeper.dep = 5.0f;
    const std::string pd = write_s2("s2_dep", deeper);
    made.push_back(pd);
    S2State fd;
    check(fresh_public(pd, &fd, &err), "P8 fresh public (depth): " + err);
    OwnedSpec sd;
    check(sd.load_capsule(pd, "s2_dep"), "P8 load spec (depth)");
    const HostRun hd = host_run(sd);
    check(hd.advance == SWG_OK && bits_equal(hd.ac2, fd.ac2) && bits_equal(hd.compda, fd.compda) &&
              !bits_equal(hd.ac2, fresh.ac2),
          "P8 depth change == fresh public of the changed case (why=" + hd.why + ")");
    ++checks_run;
  }

  // ---------------------------------------------------------------- P9 transactional PRINT-parity refusal (A4)
  {
    // the same synthetic case with SETUP 2D on (LSETUP = 1, own JSETUP column, PSETUP) and SETUP2D IAMOUT = PNUMS(24)
    auto setup_spec = [&](const std::string& tag, float iamout, float maxit, bool nan24) {
      TSpec t;
      t.ovr = {{"LSETUP", 1}, {"JSETUP", 43}};
      build_s2_spec(&t, base);
      t.af("PSETUP", SWG_CASE, {4}, std::vector<float>(4, 0.f));
      std::vector<float> pn = t.fvec("PNUMS");
      pn[23] = nan24 ? std::nanf("") : iamout;
      pn[24] = maxit;
      t.set_fvec("PNUMS", pn);
      const std::string p = g_tmp + "/" + tag + ".swgc";
      check(t.write(p), "P9 write " + tag);
      made.push_back(p);
      return p;
    };
    // publish cap_a's generation (cold or warm, whatever the earlier blocks left)
    {
      OwnedSpec s;
      check(s.load_capsule(cap_a, "s2_p9_pub"), "P9 load spec (publish)");
      const HostRun hr = host_run(s);
      check(hr.advance == SWG_OK && bits_equal(hr.ac2, fresh.ac2), "P9 publish cap_a generation (why=" + hr.why + ")");
    }
    const std::string p_iam2 = setup_spec("s2_setup_iam2", 2.f, 1000.f, false);
    const swg::S2SessionStats st0 = swg::S2Session::get().stats();
    for (int attempt = 1; attempt <= 2; ++attempt) {
      OwnedSpec s;
      check(s.load_capsule(p_iam2, "s2_iam2"), "P9 load spec (IAMOUT = 2)");
      const uint32_t crc = s.state_crc();
      const HostRun hr = host_run(s);
      const swg::S2SessionStats st1 = swg::S2Session::get().stats();
      check(hr.create == SWG_OK && !hr.admitted && hr.why.find("PNUMS(24) = 2") != std::string::npos &&
                s.state_crc() == crc,
            "P9 IAMOUT = 2 refused for PRINT parity, attempt " + std::to_string(attempt) + " (why=" + hr.why + ")");
      check(st1.generation == st0.generation && st1.generations_built == st0.generations_built &&
                st1.warm_reuses == st0.warm_reuses && st1.admissions == st0.admissions &&
                st1.failed_replacements == st0.failed_replacements + static_cast<uint64_t>(attempt),
            "P9 refused candidate never published, attempt " + std::to_string(attempt) + " (gen " +
                std::to_string(st0.generation) + "->" + std::to_string(st1.generation) + ", built " +
                std::to_string(st0.generations_built) + "->" + std::to_string(st1.generations_built) + ", warm " +
                std::to_string(st0.warm_reuses) + "->" + std::to_string(st1.warm_reuses) + ", failed " +
                std::to_string(st0.failed_replacements) + "->" + std::to_string(st1.failed_replacements) + ")");
    }
    {
      OwnedSpec s;
      check(s.load_capsule(cap_a, "s2_p9_after"), "P9 load spec (after refusals)");
      const uint64_t r0 = rebuilds();
      const swg::S2SessionStats st1 = swg::S2Session::get().stats();
      const HostRun hr = host_run(s);
      const swg::S2SessionStats st2 = swg::S2Session::get().stats();
      check(hr.advance == SWG_OK && rebuilds() == r0 && st2.warm_reuses == st1.warm_reuses + 1 &&
                st2.generations_built == st1.generations_built && st2.generation == st0.generation,
            "P9 published generation still warm after the refused candidates (why=" + hr.why + ")");
      check(bits_equal(hr.ac2, fresh.ac2) && bits_equal(hr.compda, fresh.compda), "P9 result after refusals exact");
    }
    // positive control: the same SETUP case with IAMOUT = 0 is admitted and solved (the refusal above was the
    // PRINT-parity check, not some other defect of the synthetic set-up spec)
    {
      const std::string p_iam0 = setup_spec("s2_setup_iam0", 0.f, 1000.f, false);
      OwnedSpec s;
      check(s.load_capsule(p_iam0, "s2_iam0"), "P9 load spec (IAMOUT = 0)");
      const HostRun hr = host_run(s);
      check(hr.create == SWG_OK && hr.admitted && hr.advance == SWG_OK && hr.sync == SWG_OK,
            "P9 control: SETUP 2D with IAMOUT = 0 admitted and solved (why=" + hr.why + ")");
    }
    ++checks_run;

    // ---------------------------------------------------------------- P10 integer-cast / overflow probes (A6)
    // (a) QCM post-SWQCINIT MKXC/MKYC = INT32_MIN (and mixed extremes): the user candidate (mkxc - 1, mkyc - 1) is
    //     formed only for mkxc, mkyc >= 2; s2_prepare_hosted refuses without signed overflow
    {
      swg::Capsule cap;
      check(cap.load(cap_a, &err), "P10 load capsule: " + err);
      swg::CapsuleSource src(cap);
      const int32_t probes[4][2] = {{INT32_MIN, INT32_MIN}, {INT32_MIN, 5}, {5, INT32_MIN}, {INT32_MAX, INT32_MAX}};
      for (const auto& pr : probes) {
        S2Case raw;
        swg::s2::S2HostedAux aux;
        check(swg::s2::s2_load_hosted(src, swg::s2::S2Stage::Solve, &raw, &aux, &err), "P10 s2_load_hosted: " + err);
        aux.qcm = true;
        aux.mkxc = pr[0];
        aux.mkyc = pr[1];
        std::unique_ptr<const swg::s2::S2PreparedCase> pc;
        std::string perr;
        check(!swg::s2::s2_prepare_hosted(std::move(raw), aux, swg::s2::S2Stage::Solve, &pc, &perr) && !pc,
              "P10 QCM MKXC/MKYC = (" + std::to_string(pr[0]) + ", " + std::to_string(pr[1]) + ") refused");
      }
    }
    // (b) PNUMS(24) IAMOUT / PNUMS(25) MAXIT outside the int32 range or NaN: refused by s2_admissible before any
    //     integer conversion, the published generation is kept
    {
      struct Bad { const char* tag; float iam; float maxit; bool nan; const char* frag; };
      const Bad bads[4] = {{"s2_iam_huge", 3.0e9f, 1000.f, false, "PNUMS integer-cast slot out of safe range"},
                           {"s2_iam_neghuge", -3.0e9f, 1000.f, false, "PNUMS integer-cast slot out of safe range"},
                           {"s2_maxit_huge", 0.f, 1.0e30f, false, "PNUMS integer-cast slot out of safe range"},
                           {"s2_iam_nan", 0.f, 1000.f, true, "non-finite"}};
      for (const Bad& b : bads) {
        const std::string p = setup_spec(b.tag, b.iam, b.maxit, b.nan);
        OwnedSpec s;
        check(s.load_capsule(p, b.tag), std::string("P10 load spec ") + b.tag);
        const swg::S2SessionStats st1 = swg::S2Session::get().stats();
        const HostRun hr = host_run(s);
        const swg::S2SessionStats st2 = swg::S2Session::get().stats();
        check(!hr.admitted && hr.why.find(b.frag) != std::string::npos &&
                  st2.failed_replacements == st1.failed_replacements + 1 && st2.generation == st1.generation,
              std::string("P10 ") + b.tag + " refused before the integer cast (why=" + hr.why + ")");
      }
    }
    // (c) step inputs: IT < 1 and MODGAM not a LOGICAL are refused by the prepared entry and the hosted session
    {
      swg::Capsule cap;
      check(cap.load(cap_a, &err), "P10 load capsule (step): " + err);
      swg::CapsuleSource src(cap);
      S2Case raw;
      swg::s2::S2HostedAux aux;
      std::unique_ptr<const swg::s2::S2PreparedCase> pc;
      check(swg::s2::s2_load_hosted(src, swg::s2::S2Stage::Solve, &raw, &aux, &err) &&
                swg::s2::s2_prepare_hosted(std::move(raw), aux, swg::s2::S2Stage::Solve, &pc, &err) && pc,
            "P10 prepare (step): " + err);
      if (pc) {
        S2State untouched;
        untouched.ac2.assign(3, 7.f);
        swg::s2::S2StepInput in = swg::s2::s2_case_step_input(pc->c());
        in.it = 0;
        check(!swg::s2::s2_solve_prepared_cpu(*pc, in, &untouched, nullptr, &err) && untouched.ac2.size() == 3,
              "P10 prepared entry refuses IT = 0");
        in = swg::s2::s2_case_step_input(pc->c());
        in.it = INT32_MIN;
        check(!swg::s2::s2_solve_prepared_cpu(*pc, in, &untouched, nullptr, &err), "P10 prepared entry refuses IT < 0");
        in = swg::s2::s2_case_step_input(pc->c());
        in.modgam = 2;
        check(!swg::s2::s2_solve_prepared_cpu(*pc, in, &untouched, nullptr, &err) && untouched.ac2.size() == 3,
              "P10 prepared entry refuses MODGAM = 2");
      }
      const std::pair<const char*, int32_t> hb[3] = {{"IT", 0}, {"IT", INT32_MIN}, {"MODGAM", 7}};
      const char* const hb_frag[3] = {"step counter IT", "step counter IT", "MODGAM missing or not a Fortran LOGICAL"};
      int hb_i = 0;
      for (const auto& b : hb) {
        const char* frag = hb_frag[hb_i++];
        const std::string tag = std::string("s2_step_") + b.first + "_" + std::to_string(b.second);
        std::string p;
        if (std::string(b.first) == "MODGAM") {
          // a LOGICAL entry is canonical (0/1) by construction (the capsule writer and swg_spec_put refuse others):
          // the probe carries MODGAM as an I32 scalar, which read_i32 accepts and the session must range-check
          TSpec t;
          build_s2_spec(&t, base);
          TEnt* e = t.find("MODGAM");
          check(e != nullptr, "P10 MODGAM entry");
          if (e) {
            e->m.dtype = SWG_I32;
            std::memcpy(e->d.data(), &b.second, 4);
          }
          p = g_tmp + "/" + tag + ".swgc";
          check(t.write(p), "P10 write " + tag);
        } else {
          p = write_s2(tag, base, nullptr, nullptr, {{b.first, b.second}});
        }
        made.push_back(p);
        OwnedSpec s;
        check(s.load_capsule(p, tag), "P10 load spec " + tag);
        const HostRun hr = host_run(s);
        check(!hr.admitted && hr.why.find(frag) != std::string::npos, "P10 hosted " + tag + " refused (why=" + hr.why + ")");
      }
    }
    ++checks_run;
  }

  // ---------------------------------------------------------------- P11 validated-rows-only combo needs SWG_ADMIT=implemented
  // Regression for L0364: a deck whose individual feature rows are ALL gpu-validated (IREFR=1, PROPSC=1, IBOT=1,
  // ISURF=1) but whose combination is refused by Transport/M1Pos (PNUMS(30)=0.01 under-relaxation) must NOT enter
  // S2Session unless SWG_ADMIT=implemented is set; with SWG_ADMIT=implemented it runs on S2Session bit-identically.
  {
    S2Synth val_rows = base;
    val_rows.irefr = 1;
    TSpec t;
    build_s2_spec(&t, val_rows);
    std::vector<float> pn = t.fvec("PNUMS");
    pn[31] = 1.f;   // PNUMS(32) = 1: standard refraction formulation so M1Pos reaches the PNUMS(30) guard
    pn[29] = 0.01f;  // PNUMS(30) /= 0: M1Pos refuses ("PNUMS(30) /= 0 under-relaxation"), S2 admits
    t.set_fvec("PNUMS", pn);
    const std::string p_val = g_tmp + "/s2_val_rows_alfa.swgc";
    check(t.write(p_val), "P11 write validated-rows-only combo");
    made.push_back(p_val);
    S2State fr;
    check(fresh_public(p_val, &fr, &err), "P11 fresh public: " + err);
    // (a) Without SWG_ADMIT=implemented: refused fail-closed with M1Pos's refusal reason, S2Session never entered
    unsetenv("SWG_ADMIT");
    {
      OwnedSpec s;
      check(s.load_capsule(p_val, "s2_p11_no_admit"), "P11 load spec (no SWG_ADMIT)");
      const uint32_t crc = s.state_crc();
      const swg::S2SessionStats st0 = swg::S2Session::get().stats();
      swg_handle* h = nullptr;
      const int32_t c = swg_create(s.spec, &h);
      int32_t be = 0;
      const int32_t a = h ? swg_advance(h, SWG_UNTIL_SOLVE, &be) : SWG_ERR_ARG;
      const std::string why = reason(h);
      const swg::S2SessionStats st1 = swg::S2Session::get().stats();
      check(c == SWG_OK && h && swg_admitted(h) == 0 && a == SWG_ERR_NO_FALLBACK && s.state_crc() == crc &&
                why.find("PNUMS(30)") != std::string::npos && st1.admissions == st0.admissions,
            "P11 without SWG_ADMIT=implemented refuses validated-rows combo via M1Pos (create=" + std::to_string(c) +
                " adv=" + std::to_string(a) + " why=" + why + ")");
      if (h) swg_destroy(h);
      // Direct S2Session::admit defense-in-depth check without SWG_ADMIT=implemented
      swg::Capsule cap;
      check(cap.load(p_val, &err), "P11 load capsule direct: " + err);
      swg::CapsuleSource csrc(cap);
      std::string dwhy;
      bool dbusy = false;
      int dummy_owner = 0;
      const bool direct_ok = swg::S2Session::get().admit(&dummy_owner, csrc, &dwhy, &dbusy);
      if (direct_ok) swg::S2Session::get().release(&dummy_owner);
      check(!direct_ok && !dbusy && dwhy.find("gpu-implemented") != std::string::npos,
            "P11 direct S2Session::admit refuses without SWG_ADMIT=implemented (why=" + dwhy + ")");
    }
    // (b) With SWG_ADMIT=implemented: admitted & solved bit-identically by S2Session
    setenv("SWG_ADMIT", "implemented", 1);
    {
      OwnedSpec s;
      check(s.load_capsule(p_val, "s2_p11_admit"), "P11 load spec (with SWG_ADMIT)");
      const swg::S2SessionStats st0 = swg::S2Session::get().stats();
      const HostRun hr = host_run(s);
      const swg::S2SessionStats st1 = swg::S2Session::get().stats();
      check(hr.create == SWG_OK && hr.admitted && hr.advance == SWG_OK && hr.sync == SWG_OK &&
                st1.admissions == st0.admissions + 1 && bits_equal(hr.ac2, fr.ac2) && bits_equal(hr.compda, fr.compda),
            "P11 with SWG_ADMIT=implemented admits & solves on S2Session bit-identically (why=" + hr.why + ")");
    }
    ++checks_run;
  }

  // ---------------------------------------------------------------- real hosted capsules
  for (const std::string& cp : real_caps) {
    swg::Capsule cap;
    if (!cap.load(cp, &err)) {
      check(false, "real capsule " + cp + ": " + err);
      continue;
    }
    swg::CapsuleSource src(cap);
    std::string stage = "SOLVE";
    cap.get_text("SWG.STAGE", &stage);
    for (const char* be : {"cpu", "cuda"}) {
      if (std::string(be) == "cuda" && !swg::s2::s2_cuda_available()) continue;
      setenv("SWG_BACKEND", be, 1);
      OwnedSpec s1, s2;
      check(s1.load_capsule(cp, "real") && s2.load_capsule(cp, "real"), "real load " + cp);
      const swg::S2SessionStats sa = swg::S2Session::get().stats();
      const HostRun a = host_run(s1);
      // the prepared case is backend-agnostic (the backend is not part of the generation key): on the CUDA pass the
      // first run reuses the generation the CPU pass built, so it is only "cold" when it built a generation itself
      const bool first_built = swg::S2Session::get().stats().generations_built == sa.generations_built + 1;
      const uint64_t r0 = rebuilds();
      const swg::S2SessionStats st0 = swg::S2Session::get().stats();
      const HostRun b = host_run(s2);
      const swg::S2SessionStats st1 = swg::S2Session::get().stats();
      if (stage != "SOLVE") continue;  // SRFBEAT capsules are exercised by the hosted gate (Ebig sync)
      check(a.advance == SWG_OK && b.advance == SWG_OK, "real " + cp + " [" + be + "] hosted solve: " + a.why + " / " + b.why);
      check(rebuilds() == r0 && st1.warm_reuses == st0.warm_reuses + 1, "real " + cp + " [" + be + "] warm with 0 rebuilds");
      check(bits_equal(a.ac2, b.ac2) && bits_equal(a.compda, b.compda), "real " + cp + " [" + be + "] cold == warm");
      std::printf("{\"real\":\"%s\",\"backend\":\"%s\",\"first_built_generation\":%s,\"first_ms\":%.3f,"
                  "\"warm_ms\":%.3f,\"prepare_ms\":%.3f}\n",
                  cp.c_str(), be, first_built ? "true" : "false", a.wall_ms, b.wall_ms, st1.last_prepare_ms);
    }
    setenv("SWG_BACKEND", "cpu", 1);
    ++checks_run;
  }
#else
  // ---------------------------------------------------------------- release: SWG_ADMIT ignored, S2 rows refused
  {
    OwnedSpec s;
    check(s.load_capsule(cap_a, "s2_release"), "R load spec");
    const uint32_t crc = s.state_crc();
    swg_handle* h = nullptr;
    const int32_t c = swg_create(s.spec, &h);
    int32_t be = 0;
    const int32_t a = h ? swg_advance(h, SWG_UNTIL_SOLVE, &be) : SWG_ERR_ARG;
    const std::string why = reason(h);
    check(c == SWG_OK && h && swg_admitted(h) == 0 && a == SWG_ERR_NO_FALLBACK && s.state_crc() == crc &&
              why.find("propagation.irefr=0 is gpu-implemented") != std::string::npos,
          "R release refuses the S2 row whatever SWG_ADMIT says (create=" + std::to_string(c) + " adv=" +
              std::to_string(a) + " why=" + why + ")");
    if (h) swg_destroy(h);
    setenv("SWG_FALLBACK", "cpu", 1);
    swg_handle* h2 = nullptr;
    check(swg_create(s.spec, &h2) == SWG_OK && h2 && swg_advance(h2, SWG_UNTIL_SOLVE, &be) == SWG_CPU_PATH &&
              s.state_crc() == crc,
          "R release with fallback cpu takes the Fortran path");
    if (h2) swg_destroy(h2);
    check(swg::S2Session::get().stats().admissions == 0, "R release S2Session never admitted");
    ++checks_run;
  }
  // ---------------------------------------------------------------- R2 release: all-validated rows, M1Pos-refused combo
  // Regression for L0364: even when EVERY individual feature row is gpu-validated (IREFR=1, PROPSC=1, IBOT=1, ISURF=1)
  // so evaluate_gate() passes, an unpromoted combination refused by Transport/M1Pos (PNUMS(30)=0.01) MUST NOT fall
  // through into the gpu-implemented S2Session in a release build (SWG_ADMIT=implemented is ignored).
  {
    setenv("SWG_FALLBACK", "none", 1);
    setenv("SWG_ADMIT", "implemented", 1);
    S2Synth val_rows = base;
    val_rows.irefr = 1;
    TSpec t;
    build_s2_spec(&t, val_rows);
    std::vector<float> pn = t.fvec("PNUMS");
    pn[31] = 1.f;   // PNUMS(32) = 1: standard refraction formulation so M1Pos reaches the PNUMS(30) guard
    pn[29] = 0.01f;  // PNUMS(30) /= 0: M1Pos refuses, S2 would admit if ungated
    t.set_fvec("PNUMS", pn);
    const std::string p_val = g_tmp + "/s2_release_val_rows_alfa.swgc";
    check(t.write(p_val), "R2 write validated-rows-only combo");
    made.push_back(p_val);
    OwnedSpec s;
    check(s.load_capsule(p_val, "s2_release_r2"), "R2 load spec");
    const uint32_t crc = s.state_crc();
    swg_handle* h = nullptr;
    const int32_t c = swg_create(s.spec, &h);
    int32_t be = 0;
    const int32_t a = h ? swg_advance(h, SWG_UNTIL_SOLVE, &be) : SWG_ERR_ARG;
    const std::string why = reason(h);
    check(c == SWG_OK && h && swg_admitted(h) == 0 && a == SWG_ERR_NO_FALLBACK && s.state_crc() == crc &&
              why.find("PNUMS(30)") != std::string::npos,
          "R2 release refuses validated-rows combo instead of entering S2Session (create=" + std::to_string(c) +
              " adv=" + std::to_string(a) + " admitted=" + std::to_string(h ? swg_admitted(h) : -1) + " why=" + why +
              ")");
    if (h) swg_destroy(h);
    // Direct S2Session::admit defense-in-depth check in release build
    swg::Capsule cap;
    std::string cerr;
    check(cap.load(p_val, &cerr), "R2 load capsule direct: " + cerr);
    swg::CapsuleSource csrc(cap);
    std::string dwhy;
    bool dbusy = false;
    int dummy_owner = 0;
    const bool direct_ok = swg::S2Session::get().admit(&dummy_owner, csrc, &dwhy, &dbusy);
    if (direct_ok) swg::S2Session::get().release(&dummy_owner);
    check(!direct_ok && !dbusy && dwhy.find("gpu-implemented") != std::string::npos,
          "R2 release direct S2Session::admit refuses fail-closed (why=" + dwhy + ")");
    check(swg::S2Session::get().stats().admissions == 0, "R2 release S2Session admissions still 0");
    ++checks_run;
  }
#endif

  // ---------------------------------------------------------------- V23 release scope (both twins; runs last so the
  // release twin's "S2Session never admitted" checks above keep their meaning)
  v23_release_scope(&checks_run);

  for (const std::string& p : made) std::remove(p.c_str());
  std::remove(rec_path.c_str());
  rmdir(g_tmp.c_str());
  std::printf("test_s2_session (%s): checks=%d real_caps=%zu fails=%d\n",
              SWG_S2_SESSION_VALIDATION ? "validation" : "release", checks_run, real_caps.size(), g_fails);
  return g_fails == 0 ? 0 : 1;
}
