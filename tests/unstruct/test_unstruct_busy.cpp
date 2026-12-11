// Cross-slice ADR-0002 row-1 single-live-solve (SWG_ERR_BUSY) verification (lane stage2-host-abi-wire, M-S2W2).
// Verifies that ANY live admitted solve in {unstruct, transport, m1pos} causes a second swg_create() in ANY
// slice (all 9 ordered pairs) to fail closed with SWG_ERR_BUSY (-8) regardless of slice selection order,
// leaves the refused spec untouched, preserves the first live solve through advance+sync+destroy, and lets
// the second solve admit cleanly once the first handle is destroyed.
//
// Usage:
//   test_unstruct_busy                                          (standalone synthetic specs, runs in ctest)
//   test_unstruct_busy --caps <unstruct.swgc> <trans.swgc> <m1pos.swgc>  (real hosted capsules)
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "abi/swg.h"
#include "capsule/capsule.h"
#include "capsule/crc32.h"
#include "sched/sched.h"
#include "unstruct/unstruct_case.h"
#include "unstruct/unstruct_geom.h"

namespace {

int g_fails = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    ++g_fails;
  }
}

std::string reason(const swg_handle* h) {
  char b[512] = "";
  if (h) swg_reason(h, b, sizeof b);
  return b;
}

struct OwnedSpec {
  std::string label;
  swg_spec* spec = nullptr;
  std::vector<std::string> arr_names;
  std::vector<std::unique_ptr<std::vector<uint8_t>>> bufs;

  OwnedSpec() = default;
  OwnedSpec(const OwnedSpec&) = delete;
  OwnedSpec& operator=(const OwnedSpec&) = delete;
  ~OwnedSpec() { clear(); }

  void clear() {
    if (spec) {
      swg_spec_free(spec);
      spec = nullptr;
    }
    arr_names.clear();
    bufs.clear();
  }

  void* alloc_buf(const std::string& name, size_t bytes) {
    arr_names.push_back(name);
    bufs.emplace_back(new std::vector<uint8_t>(bytes + 8, 0));
    return bufs.back()->data();
  }

  uint32_t state_crc() const {
    uint32_t c = 0;
    for (size_t i = 0; i < arr_names.size(); ++i) {
      if (arr_names[i] == "AC2" || arr_names[i] == "COMPDA") {
        c = swg::crc32_update(c, bufs[i]->data(), bufs[i]->size() - 8);
      }
    }
    return c;
  }

  void scale_state(float factor) {
    for (size_t i = 0; i < arr_names.size(); ++i) {
      if (arr_names[i] == "AC2" || arr_names[i] == "AC1") {
        const size_t n = (bufs[i]->size() - 8) / sizeof(float);
        float* p = reinterpret_cast<float*>(bufs[i]->data());
        for (size_t j = 0; j < n; ++j) p[j] *= factor;
      }
    }
  }

  bool load_capsule(const std::string& path, const std::string& lbl) {
    clear();
    label = lbl;
    swg::Capsule cap;
    std::string err;
    if (!cap.load(path, &err)) {
      std::fprintf(stderr, "capsule load %s: %s\n", path.c_str(), err.c_str());
      return false;
    }
    if (swg_spec_new(&spec) != SWG_OK) return false;
    for (const auto& e : cap.entries()) {
      const swg::EntryMeta& m = e.meta;
      int32_t rc = SWG_OK;
      if (m.rank == 0 && m.dtype == SWG_I32) {
        int32_t v = 0;
        std::memcpy(&v, e.data, 4);
        rc = swg_spec_put_i32(spec, m.name.c_str(), m.klass, v);
      } else if (m.rank == 0 && m.dtype == SWG_LOGICAL) {
        int32_t v = 0;
        std::memcpy(&v, e.data, 4);
        rc = swg_spec_put_logical(spec, m.name.c_str(), m.klass, v);
      } else if (m.rank == 0 && m.dtype == SWG_F32) {
        float v = 0.f;
        std::memcpy(&v, e.data, 4);
        rc = swg_spec_put_f32(spec, m.name.c_str(), m.klass, m.unit.c_str(), v);
      } else if (m.rank == 0 && m.dtype == SWG_F64) {
        double v = 0.0;
        std::memcpy(&v, e.data, 8);
        rc = swg_spec_put_f64(spec, m.name.c_str(), m.klass, m.unit.c_str(), v);
      } else if (m.dtype == SWG_CHAR) {
        rc = swg_spec_put_text(spec, m.name.c_str(), m.klass,
                               std::string(reinterpret_cast<const char*>(e.data), e.bytes).c_str());
      } else {
        void* dst = alloc_buf(m.name, static_cast<size_t>(e.bytes));
        if (e.bytes) std::memcpy(dst, e.data, static_cast<size_t>(e.bytes));
        int64_t sh[SWG_MAX_RANK], lb[SWG_MAX_RANK];
        for (int i = 0; i < SWG_MAX_RANK; ++i) {
          sh[i] = m.shape[i];
          lb[i] = m.lbound[i];
        }
        rc = swg_spec_put_array(spec, m.name.c_str(), m.klass, m.dtype, m.rank, sh, lb, m.unit.c_str(),
                                m.has_sentinel ? 1 : 0, m.sentinel, e.bytes ? dst : nullptr);
      }
      if (rc != SWG_OK) {
        std::fprintf(stderr, "capsule entry %s (%s): %s\n", m.name.c_str(), path.c_str(), swg_last_error());
        return false;
      }
    }
    return true;
  }
};

// Helper to populate common spectral + parameter arrays into an OwnedSpec.
void put_common_scalars_and_params(OwnedSpec* s, int32_t mdc, int32_t msc, int32_t mcmvar) {
  auto I = [&](const char* n, int32_t v) { check(swg_spec_put_i32(s->spec, n, SWG_CASE, v) == SWG_OK, n); };
  auto L = [&](const char* n, bool v) { check(swg_spec_put_logical(s->spec, n, SWG_CASE, v ? 1 : 0) == SWG_OK, n); };
  auto F = [&](const char* n, float v, const char* u = "") { check(swg_spec_put_f32(s->spec, n, SWG_CASE, u, v) == SWG_OK, n); };
  auto D = [&](const char* n, double v, const char* u = "") { check(swg_spec_put_f64(s->spec, n, SWG_STEP, u, v) == SWG_OK, n); };

  const float pi = 3.14159265f;
  const float fr = 1.1f;
  const float frintf = std::log(fr);
  const float ddir = 2.f * pi / static_cast<float>(mdc);

  check(swg_spec_put_text(s->spec, "SWAN.VERSION", SWG_CASE, "41.51-synth") == SWG_OK, "SWAN.VERSION");
  check(swg_spec_put_text(s->spec, "SWG.STAGE", SWG_STEP, "SOLVE") == SWG_OK, "SWG.STAGE");
  I("MDC", mdc); I("MSC", msc); I("MCMVAR", mcmvar);
  L("PARLL", false); I("NPROC", 1); I("KREPTX", 0); L("ONED", false); I("KSPHER", 0);
  I("NSTATC", 0); I("ITERMX", 2); I("ICOND", 1); I("ICUR", 0); I("LSETUP", 0); I("IDIFFR", 0);
  I("NUMOBS", 0); I("IVEG", 0); I("IMUD", 0); I("IICE", 0); I("VARAICE", 0); I("ITURBV", 0);
  I("IBRAG", 0); I("IQCM", 0); I("LSRFB", 0); I("IREFR", 1); I("ITFRE", 1); I("DYNDEP", 0);
  I("ACUPDA", 1); I("BRESCL", 1); I("LADDS", 0); I("FULCIR", 1); I("CSETUP", 1); I("OFFSRC", 0);
  I("NPTST", 0); I("ITEST", 1); I("ITRACE", 0); I("MTC", 1); I("OUTREQ.QB", 0); I("IBIPH", 1);
  I("IFRSRF", 0); I("IDISRF", 0); I("VARFR", 0); I("VARWI", 0); I("IWCCUR", 0); I("TCOLL", 1);
  I("MSC4D", 0); I("BNAUT", 0); I("NBSPEC", 0); I("NBGRPT", 0);
  check(swg_spec_put_i32(s->spec, "IT", SWG_STEP, 1) == SWG_OK, "IT");
  D("DT", 0.0, "s"); D("TIMCO", 0.0, "s"); D("RDTIM", 0.0, "1/s");

  F("DEPMIN", 0.05f, "m"); F("DDIR", ddir, "rad"); F("FRINTF", frintf); F("FRINTH", 0.5f * frintf);
  F("GRAV", 9.81f, "m/s2"); F("RHO", 1025.f, "kg/m3"); F("PI", pi); F("REARTH", 6378000.f, "m");
  F("YOFFS", 0.f, "m"); F("XOFFS", 0.f, "m"); F("ALPC", 0.f, "rad"); F("CDCAP", 99999.f);
  F("ICEWIND", 0.f); F("WAVAGE", 0.f, "s");

  // Unique 1-based COMPDA columns inside 2..mcmvar (column 1 is SWAN's sentinel slot)
  int32_t col = 2;
  auto C = [&](const char* n) { I(n, col++); };
  C("JDP1"); C("JDP2"); C("JHS"); C("JUBOT"); C("JPBOT"); C("JQB"); C("JURSEL"); C("JBIPH");
  C("JDHS"); C("JDTM"); C("JWX2"); C("JWY2");
  I("JVX2", 1); I("JVY2", 1); I("JFRC2", 1); I("JFRC3", 1); I("JAICE2", 1); I("JMUDL2", 1);
  C("JZEL"); C("JTAUW");
  C("JUSTAR"); C("JLEAK"); C("JDSXW"); C("JDSXS"); C("JDSXB"); C("JDSXL"); C("JDSXV");
  C("JDSXT"); C("JDSXM"); C("JDSXI"); C("JDISS"); C("JGSXW"); C("JGENR"); C("JRSXQ");
  C("JRSXT"); C("JRSXB"); C("JRSXC"); C("JREDS"); C("JTSXG"); C("JTSXT"); C("JTSXS");
  C("JTRAN"); C("JRADS");
  check(col - 1 <= mcmvar, "mcmvar fits all synthetic columns");

  const int64_t one[4] = {1, 1, 1, 1};
  auto put_f32_arr = [&](const char* n, const std::vector<int64_t>& sh, const std::vector<float>& vals, const char* u = "") {
    void* dst = s->alloc_buf(n, vals.size() * sizeof(float));
    std::memcpy(dst, vals.data(), vals.size() * sizeof(float));
    check(swg_spec_put_array(s->spec, n, SWG_CASE, SWG_F32, static_cast<int32_t>(sh.size()), sh.data(), one, u, 0, 0, dst) == SWG_OK, n);
  };

  std::vector<float> spcsig(static_cast<size_t>(msc));
  std::vector<float> sigpow(static_cast<size_t>(msc) * 6);
  for (int32_t is = 0; is < msc; ++is) {
    const float sg = 0.5f * std::pow(fr, static_cast<float>(is));
    spcsig[static_cast<size_t>(is)] = sg;
    for (int32_t p = 0; p < 6; ++p)
      sigpow[static_cast<size_t>(p * msc + is)] = std::pow(sg, static_cast<float>(p + 1));
  }
  std::vector<float> spcdir(static_cast<size_t>(mdc) * 6, 0.f);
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
  put_f32_arr("SPCSIG", {msc}, spcsig, "rad/s");
  put_f32_arr("SIGPOW", {msc, 6}, sigpow);
  put_f32_arr("SPCDIR", {mdc, 6}, spcdir, "rad");

  std::vector<float> pnums(40, 0.f);
  pnums[0] = 0.02f; pnums[1] = 0.02f; pnums[2] = 0.02f; pnums[3] = 98.f;
  pnums[19] = 1000.f; pnums[20] = 1.f; pnums[22] = 0.5f; pnums[23] = 0.5f; pnums[31] = 1.f;
  std::vector<float> pwtail(10, 0.f);
  pwtail[0] = 4.f; pwtail[1] = 2.5f; pwtail[2] = 5.f; pwtail[3] = 3.f;
  pwtail[4] = 0.5f; pwtail[5] = 0.25f; pwtail[6] = 0.33333334f; pwtail[7] = 0.5f;
  std::vector<float> pwind(40, 0.f);
  pwind[0] = 188.f; pwind[1] = 0.59f; pwind[2] = 0.12f; pwind[3] = 250.f; pwind[4] = 0.0023f;
  pwind[5] = -0.223f; pwind[6] = 0.f; pwind[7] = -0.56f; pwind[8] = 0.00125f; pwind[9] = 0.0036f;
  pwind[10] = 0.00123f; pwind[11] = 1.f; pwind[12] = 0.13f; pwind[13] = 0.01f; pwind[14] = 1.28f;
  pwind[15] = 1025.f; pwind[16] = 0.41f; pwind[30] = 0.f;
  std::vector<float> pwcap(15, 0.f);
  pwcap[0] = 2.36e-5f; pwcap[1] = 3.02e-3f; pwcap[2] = 2.f; pwcap[3] = 1.f; pwcap[4] = 1.f;
  pwcap[9] = 0.00175f; pwcap[10] = 2.f; pwcap[11] = 0.5f; pwcap[12] = 0.00005f; pwcap[13] = 0.001f;
  std::vector<float> pbot(10, 0.f); pbot[0] = 0.067f; pbot[1] = 0.038f; pbot[2] = 0.067f;
  std::vector<float> psurf(10, 0.f); psurf[0] = 1.f; psurf[1] = 0.73f;
  std::vector<float> ptriad(10, 0.f); ptriad[0] = 0.1f; ptriad[1] = 2.5f; ptriad[2] = 10.f; ptriad[3] = 0.2f; ptriad[4] = 0.01f;
  std::vector<float> pquad(10, 0.f); pquad[0] = 0.25f; pquad[1] = 3.0e7f; pquad[2] = 5.5f; pquad[3] = 0.8333333f; pquad[4] = -1.25f;

  put_f32_arr("PNUMS", {40}, pnums);
  put_f32_arr("PWTAIL", {10}, pwtail);
  put_f32_arr("PWIND", {40}, pwind);
  put_f32_arr("PWCAP", {15}, pwcap);
  put_f32_arr("PBOT", {10}, pbot);
  put_f32_arr("PSURF", {10}, psurf);
  put_f32_arr("PTRIAD", {10}, ptriad);
  put_f32_arr("PQUAD", {10}, pquad);
}

void build_synth_regular(OwnedSpec* s, bool m1pos, const std::string& lbl) {
  s->clear();
  s->label = lbl;
  check(swg_spec_new(&s->spec) == SWG_OK, "swg_spec_new");
  const int32_t mxc = 4, myc = 4, mdc = 12, msc = 8, mcmvar = 48;
  const int32_t mcgrd = 1 + mxc * myc;
  put_common_scalars_and_params(s, mdc, msc, mcmvar);

  auto I = [&](const char* n, int32_t v) { check(swg_spec_put_i32(s->spec, n, SWG_CASE, v) == SWG_OK, n); };
  auto F = [&](const char* n, float v, const char* u = "") { check(swg_spec_put_f32(s->spec, n, SWG_CASE, u, v) == SWG_OK, n); };
  I("OPTG", 1); I("MXC", mxc); I("MYC", myc); I("MCGRD", mcgrd);
  I("PROPSC", 1); I("PROPFL", 0);
  if (m1pos) {
    I("IGEN", 3); I("IBOT", 1); I("ISURF", 1); I("IWIND", 5); I("IDRAG", 1); I("IWCAP", 7); I("IQUAD", 2); I("ITRIAD", 0);
    F("U10", 10.f, "m/s"); F("WDIC", 0.f, "rad");
  } else {
    I("IGEN", 3); I("IBOT", 0); I("ISURF", 0); I("IWIND", 0); I("IDRAG", 1); I("IWCAP", 0); I("IQUAD", 0); I("ITRIAD", 0);
    F("U10", 0.f, "m/s"); F("WDIC", 0.f, "rad");
  }

  const int64_t one[4] = {1, 1, 1, 1};
  std::vector<int32_t> kgrpnt(static_cast<size_t>(mxc * myc));
  std::vector<float> xc(static_cast<size_t>(mxc * myc)), yc(static_cast<size_t>(mxc * myc));
  int32_t k = 1;
  for (int32_t iy = 0; iy < myc; ++iy) {
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const size_t idx = static_cast<size_t>(ix + iy * mxc);
      kgrpnt[idx] = ++k;
      xc[idx] = static_cast<float>(ix) * 100.f;
      yc[idx] = static_cast<float>(iy) * 100.f;
    }
  }
  auto put_i = [&](const char* n, const std::vector<int64_t>& sh, const std::vector<int32_t>& v, bool sent = false) {
    void* dst = s->alloc_buf(n, v.size() * sizeof(int32_t));
    std::memcpy(dst, v.data(), v.size() * sizeof(int32_t));
    check(swg_spec_put_array(s->spec, n, SWG_CASE, SWG_I32, static_cast<int32_t>(sh.size()), sh.data(), one, "",
                             sent ? 1 : 0, sent ? 1 : 0, dst) == SWG_OK, n);
  };
  auto put_f = [&](const char* n, int32_t kl, const std::vector<int64_t>& sh, const std::vector<float>& v, const char* u = "") {
    void* dst = s->alloc_buf(n, v.size() * sizeof(float));
    std::memcpy(dst, v.data(), v.size() * sizeof(float));
    check(swg_spec_put_array(s->spec, n, kl, SWG_F32, static_cast<int32_t>(sh.size()), sh.data(), one, u, 0, 0, dst) == SWG_OK, n);
  };
  put_i("KGRPNT", {mxc, myc}, kgrpnt, true);
  put_f("XCGRID", SWG_CASE, {mxc, myc}, xc, "m");
  put_f("YCGRID", SWG_CASE, {mxc, myc}, yc, "m");
  I("SWEEP.COUNT", 4);
  std::vector<int32_t> sw[7];
  for (int i = 0; i < 7; ++i) sw[i].resize(4);
  for (size_t sc = 0; sc < 4; ++sc) {
    const auto b = swg::sched::serial_sweep_bounds(mxc, myc, false, false, static_cast<int32_t>(sc + 1));
    sw[0][sc] = b.ix1; sw[1][sc] = b.ix2; sw[2][sc] = b.iy1; sw[3][sc] = b.iy2;
    sw[4][sc] = b.ksx; sw[5][sc] = b.ksy; sw[6][sc] = b.iystep;
  }
  static const char* const kSwNames[7] = {
      "SWEEP.IX1", "SWEEP.IX2", "SWEEP.IY1", "SWEEP.IY2", "SWEEP.KSX", "SWEEP.KSY", "SWEEP.IYSTEP"};
  for (int i = 0; i < 7; ++i) put_i(kSwNames[i], {4}, sw[i], false);

  std::vector<float> ac2(static_cast<size_t>(mdc) * static_cast<size_t>(msc) * static_cast<size_t>(mcgrd), 0.f);
  // Seed small positive energy at non-slot-1 points
  for (int32_t kp = 1; kp < mcgrd; ++kp) {
    ac2[static_cast<size_t>(kp) * static_cast<size_t>(mdc * msc) + 1] = 1.0e-3f;
  }
  std::vector<float> compda(static_cast<size_t>(mcgrd) * static_cast<size_t>(mcmvar), 0.f);
  // JDP1 = col 2 (0-based 1), JDP2 = col 3 (0-based 2)
  for (int32_t kp = 1; kp < mcgrd; ++kp) {
    compda[static_cast<size_t>(1 * mcgrd + kp)] = 10.f;
    compda[static_cast<size_t>(2 * mcgrd + kp)] = 10.f;
  }
  put_f("AC2", SWG_STATE, {mdc, msc, mcgrd}, ac2, "m2s2/rad2");
  const int64_t z3[3] = {0, 0, 0};
  check(swg_spec_put_array(s->spec, "AC1", SWG_STATE, SWG_F32, 3, z3, one, "m2s2/rad2", 0, 0, nullptr) == SWG_OK, "AC1");
  put_f("COMPDA", SWG_STATE, {mcgrd, mcmvar}, compda);
}

void build_synth_unstruct(OwnedSpec* s, const std::string& lbl) {
  s->clear();
  s->label = lbl;
  check(swg_spec_new(&s->spec) == SWG_OK, "swg_spec_new");
  const int32_t nverts = 4, ncells = 2, nsweep = 4, mdc = 12, msc = 8, mcmvar = 48;
  put_common_scalars_and_params(s, mdc, msc, mcmvar);

  auto I = [&](const char* n, int32_t v) { check(swg_spec_put_i32(s->spec, n, SWG_CASE, v) == SWG_OK, n); };
  auto F = [&](const char* n, float v, const char* u = "") { check(swg_spec_put_f32(s->spec, n, SWG_CASE, u, v) == SWG_OK, n); };
  I("OPTG", 5); I("UNS.TOPOLOGY", 1); I("NVERTS", nverts); I("NCELLS", ncells);
  I("MXC", nverts); I("MYC", 1); I("MCGRD", nverts);
  I("UNS.NSWEEP", nsweep); I("UNS.ITSWP", 4);
  I("PROPSC", 1); I("PROPFL", 0);
  I("IGEN", 3); I("IBOT", 0); I("ISURF", 0); I("IWIND", 0); I("IDRAG", 1); I("IWCAP", 0); I("IQUAD", 0); I("ITRIAD", 0);
  F("U10", 0.f, "m/s"); F("WDIC", 0.f, "rad"); F("UNS.ASORT", 0.f, "rad");

  // 2-triangle square: v1=(0,0), v2=(100,0), v3=(100,100), v4=(0,100)
  // cell 1 = (1,2,3), cell 2 = (1,3,4)
  const float vx[4] = {0.f, 100.f, 100.f, 0.f};
  const float vy[4] = {0.f, 0.f, 100.f, 100.f};
  std::vector<float> vertxy = {0.f, 0.f, 100.f, 0.f, 100.f, 100.f, 0.f, 100.f};
  std::vector<int32_t> vatti = {1, 0, 1, 0, 1, 0, 1, 0};  // (vmarker, vbc)
  std::vector<int32_t> cellv = {1, 2, 3, 1, 3, 4};
  // vcell CSR (1-based): v1->{1,2}, v2->{1}, v3->{1,2}, v4->{2}
  std::vector<int32_t> vcptr = {1, 3, 4, 6, 7};
  std::vector<int32_t> vcell = {1, 2, 1, 1, 2, 2};
  const int32_t nnz = static_cast<int32_t>(vcell.size());
  std::vector<int32_t> flist(static_cast<size_t>(nverts * nsweep));
  for (int32_t sw = 0; sw < nsweep; ++sw) {
    for (int32_t v = 0; v < nverts; ++v) flist[static_cast<size_t>(sw * nverts + v)] = v + 1;
  }

  const float pi = 3.14159265f;
  const float pi2 = 2.f * pi;
  const swg::unstruct::UnstructCellGeom cg[2] = {
      swg::unstruct::unstruct_cell_geom(1, 2, 3, vx, vy, pi),
      swg::unstruct::unstruct_cell_geom(1, 3, 4, vx, vy, pi),
  };
  std::vector<int32_t> swpmask(static_cast<size_t>(nnz * nsweep), 0);
  std::vector<int32_t> swpmask1(static_cast<size_t>(nnz), 0);
  for (int32_t sw = 1; sw <= nsweep; ++sw) {
    const float sdir = swg::unstruct::unstruct_sweep_sdir(0.f, pi, pi2, sw, nsweep);
    for (int32_t iv = 0; iv < nverts; ++iv) {
      for (int32_t k = vcptr[static_cast<size_t>(iv)] - 1; k < vcptr[static_cast<size_t>(iv + 1)] - 1; ++k) {
        const auto& c = cg[vcell[static_cast<size_t>(k)] - 1];
        int32_t kl = 0;
        for (int32_t j = 0; j < 3; ++j) if (c.v[j] == iv + 1) kl = j;
        swpmask[static_cast<size_t>(k + (sw - 1) * nnz)] =
            swg::unstruct::unstruct_in_sweep(c.th1[kl], c.th2[kl], 0.f, pi, pi2, sw, nsweep, sdir) ? 1 : 0;
      }
    }
  }
  {
    const float sdir1 = swg::unstruct::unstruct_sweep_sdir(0.f, pi, pi2, 1, 1);
    for (int32_t iv = 0; iv < nverts; ++iv) {
      for (int32_t k = vcptr[static_cast<size_t>(iv)] - 1; k < vcptr[static_cast<size_t>(iv + 1)] - 1; ++k) {
        const auto& c = cg[vcell[static_cast<size_t>(k)] - 1];
        int32_t kl = 0;
        for (int32_t j = 0; j < 3; ++j) if (c.v[j] == iv + 1) kl = j;
        swpmask1[static_cast<size_t>(k)] =
            swg::unstruct::unstruct_in_sweep(c.th1[kl], c.th2[kl], 0.f, pi, pi2, 1, 1, sdir1) ? 1 : 0;
      }
    }
  }

  const int64_t one[4] = {1, 1, 1, 1};
  auto put_i = [&](const char* n, const std::vector<int64_t>& sh, const std::vector<int32_t>& v) {
    void* dst = s->alloc_buf(n, v.size() * sizeof(int32_t));
    std::memcpy(dst, v.data(), v.size() * sizeof(int32_t));
    check(swg_spec_put_array(s->spec, n, SWG_CASE, SWG_I32, static_cast<int32_t>(sh.size()), sh.data(), one, "", 0, 0, dst) == SWG_OK, n);
  };
  auto put_f = [&](const char* n, int32_t kl, const std::vector<int64_t>& sh, const std::vector<float>& v, const char* u = "") {
    void* dst = s->alloc_buf(n, v.size() * sizeof(float));
    std::memcpy(dst, v.data(), v.size() * sizeof(float));
    check(swg_spec_put_array(s->spec, n, kl, SWG_F32, static_cast<int32_t>(sh.size()), sh.data(), one, u, 0, 0, dst) == SWG_OK, n);
  };

  put_f("UNS.VERTXY", SWG_CASE, {2, nverts}, vertxy, "m");
  put_i("UNS.VATTI", {2, nverts}, vatti);
  put_i("UNS.CELLV", {3, ncells}, cellv);
  put_i("UNS.VCELL.PTR", {nverts + 1}, vcptr);
  put_i("UNS.VCELL", {nnz}, vcell);
  put_i("UNS.FLIST", {nverts, nsweep}, flist);
  put_i("UNS.SWPMASK", {nnz, nsweep}, swpmask);
  put_i("UNS.SWPMASK1", {nnz}, swpmask1);

  std::vector<float> ac2(static_cast<size_t>(mdc * msc * nverts), 0.f);
  for (int32_t v = 0; v < nverts; ++v) ac2[static_cast<size_t>(v * mdc * msc + 1)] = 1.0e-3f;
  std::vector<float> compda(static_cast<size_t>(nverts * mcmvar), 0.f);
  for (int32_t v = 0; v < nverts; ++v) {
    compda[static_cast<size_t>(1 * nverts + v)] = 10.f;
    compda[static_cast<size_t>(2 * nverts + v)] = 10.f;
  }
  put_f("AC2", SWG_STATE, {mdc, msc, nverts}, ac2, "m2s2/rad2");
  const int64_t z3[3] = {0, 0, 0};
  check(swg_spec_put_array(s->spec, "AC1", SWG_STATE, SWG_F32, 3, z3, one, "m2s2/rad2", 0, 0, nullptr) == SWG_OK, "AC1");
  put_f("COMPDA", SWG_STATE, {nverts, mcmvar}, compda);
}

void build_synth_nonstat_transport(OwnedSpec* s, int32_t it, const std::string& lbl) {
  s->clear();
  s->label = lbl;
  check(swg_spec_new(&s->spec) == SWG_OK, "swg_spec_new");
  const int32_t mxc = 4, myc = 4, mdc = 12, msc = 8, mcmvar = 48;
  const int32_t mcgrd = 1 + mxc * myc;

  auto I = [&](const char* n, int32_t v, int32_t kl = SWG_CASE) { check(swg_spec_put_i32(s->spec, n, kl, v) == SWG_OK, n); };
  auto L = [&](const char* n, bool v) { check(swg_spec_put_logical(s->spec, n, SWG_CASE, v ? 1 : 0) == SWG_OK, n); };
  auto F = [&](const char* n, float v, const char* u = "") { check(swg_spec_put_f32(s->spec, n, SWG_CASE, u, v) == SWG_OK, n); };
  auto D = [&](const char* n, double v, const char* u = "") { check(swg_spec_put_f64(s->spec, n, SWG_STEP, u, v) == SWG_OK, n); };

  const float pi = 3.14159265f;
  const float fr = 1.1f;
  const float frintf = std::log(fr);
  const float ddir = 2.f * pi / static_cast<float>(mdc);

  check(swg_spec_put_text(s->spec, "SWAN.VERSION", SWG_CASE, "41.51-synth") == SWG_OK, "SWAN.VERSION");
  check(swg_spec_put_text(s->spec, "SWG.STAGE", SWG_STEP, "SOLVE") == SWG_OK, "SWG.STAGE");
  I("OPTG", 1); I("MXC", mxc); I("MYC", myc); I("MCGRD", mcgrd);
  I("MDC", mdc); I("MSC", msc); I("MCMVAR", mcmvar);
  L("PARLL", false); I("NPROC", 1); I("KREPTX", 0); L("ONED", false); I("KSPHER", 0);
  I("NSTATC", 1); I("ITERMX", 2); I("ICOND", it == 1 ? 1 : 4);
  I("PROPSC", 1); I("PROPFL", 0);
  I("IGEN", 3); I("IBOT", 0); I("ISURF", 0); I("IWIND", 0); I("IDRAG", 1); I("IWCAP", 0); I("IQUAD", 0); I("ITRIAD", 0);
  I("ICUR", 0); I("LSETUP", 0); I("IDIFFR", 0); I("NUMOBS", 0); I("IVEG", 0); I("IMUD", 0); I("IICE", 0); I("VARAICE", 0);
  I("ITURBV", 0); I("IBRAG", 0); I("IQCM", 0); I("LSRFB", 0); I("IREFR", 1); I("ITFRE", 1); I("DYNDEP", 0);
  I("ACUPDA", 1); I("BRESCL", 1); I("LADDS", 0); I("FULCIR", 1); I("CSETUP", 1); I("OFFSRC", 0);
  I("NPTST", 0); I("ITEST", 1); I("ITRACE", 0); I("MTC", 2); I("OUTREQ.QB", 0); I("IBIPH", 1);
  I("NBGRPT", 0);
  I("IT", it, SWG_STEP);
  D("DT", 600.0, "s");
  D("TIMCO", static_cast<double>(it) * 600.0, "s");
  D("RDTIM", 1.0 / 600.0, "1/s");

  F("DEPMIN", 0.05f, "m"); F("DDIR", ddir, "rad"); F("FRINTF", frintf); F("FRINTH", 0.5f * frintf);
  F("GRAV", 9.81f, "m/s2"); F("RHO", 1025.f, "kg/m3"); F("PI", pi); F("REARTH", 6378000.f, "m");
  F("U10", 0.f, "m/s"); F("WDIC", 0.f, "rad"); F("ALPC", 0.f, "rad"); F("WAVAGE", 0.f, "s");

  int32_t col = 2;
  auto C = [&](const char* n) { I(n, col++); };
  C("JDP1"); C("JDP2"); C("JHS"); C("JUBOT"); C("JPBOT"); C("JQB"); C("JURSEL"); C("JBIPH");
  C("JDHS"); C("JDTM"); C("JWX2"); C("JWY2");
  I("JVX2", 1); I("JVY2", 1); I("JFRC2", 1); I("JFRC3", 1); I("JAICE2", 1); I("JMUDL2", 1);
  C("JZEL"); C("JTAUW");
  C("JUSTAR"); C("JLEAK"); C("JDSXW"); C("JDSXS"); C("JDSXB"); C("JDSXL"); C("JDSXV");
  C("JDSXT"); C("JDSXM"); C("JDSXI"); C("JDISS"); C("JGSXW"); C("JGENR"); C("JRSXQ");
  C("JRSXT"); C("JRSXB"); C("JRSXC"); C("JREDS"); C("JTSXG"); C("JTSXT"); C("JTSXS");
  C("JTRAN"); C("JRADS");

  const int64_t one[4] = {1, 1, 1, 1};
  auto put_i = [&](const char* n, const std::vector<int64_t>& sh, const std::vector<int32_t>& v, bool sent = false) {
    void* dst = s->alloc_buf(n, v.size() * sizeof(int32_t));
    std::memcpy(dst, v.data(), v.size() * sizeof(int32_t));
    check(swg_spec_put_array(s->spec, n, SWG_CASE, SWG_I32, static_cast<int32_t>(sh.size()), sh.data(), one, "",
                             sent ? 1 : 0, sent ? 1 : 0, dst) == SWG_OK, n);
  };
  auto put_f = [&](const char* n, int32_t kl, const std::vector<int64_t>& sh, const std::vector<float>& v, const char* u = "") {
    void* dst = s->alloc_buf(n, v.size() * sizeof(float));
    std::memcpy(dst, v.data(), v.size() * sizeof(float));
    check(swg_spec_put_array(s->spec, n, kl, SWG_F32, static_cast<int32_t>(sh.size()), sh.data(), one, u, 0, 0, dst) == SWG_OK, n);
  };

  std::vector<float> spcsig(static_cast<size_t>(msc)), sigpow(static_cast<size_t>(msc) * 6);
  for (int32_t is = 0; is < msc; ++is) {
    const float sg = 0.5f * std::pow(fr, static_cast<float>(is));
    spcsig[static_cast<size_t>(is)] = sg;
    for (int32_t p = 0; p < 6; ++p)
      sigpow[static_cast<size_t>(p * msc + is)] = std::pow(sg, static_cast<float>(p + 1));
  }
  std::vector<float> spcdir(static_cast<size_t>(mdc) * 6, 0.f);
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
  put_f("SPCSIG", SWG_CASE, {msc}, spcsig, "rad/s");
  put_f("SIGPOW", SWG_CASE, {msc, 6}, sigpow);
  put_f("SPCDIR", SWG_CASE, {mdc, 6}, spcdir, "rad");

  std::vector<float> pnums(40, 0.f);
  pnums[0] = 0.02f; pnums[1] = 0.02f; pnums[2] = 0.02f; pnums[3] = 98.f;
  pnums[19] = 1000.f; pnums[20] = 1.f; pnums[22] = 0.5f; pnums[23] = 0.5f; pnums[31] = 1.f;
  std::vector<float> pwtail(10, 0.f);
  pwtail[0] = 4.f; pwtail[1] = 2.5f; pwtail[2] = 5.f; pwtail[3] = 3.f;
  pwtail[4] = 0.5f; pwtail[5] = 0.25f; pwtail[6] = 0.33333334f; pwtail[7] = 0.5f;
  put_f("PNUMS", SWG_CASE, {40}, pnums);
  put_f("PWTAIL", SWG_CASE, {10}, pwtail);

  std::vector<int32_t> kgrpnt(static_cast<size_t>(mxc * myc));
  std::vector<float> xc(static_cast<size_t>(mxc * myc)), yc(static_cast<size_t>(mxc * myc));
  int32_t k = 1;
  for (int32_t iy = 0; iy < myc; ++iy) {
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const size_t idx = static_cast<size_t>(ix + iy * mxc);
      kgrpnt[idx] = ++k;
      xc[idx] = static_cast<float>(ix) * 100.f;
      yc[idx] = static_cast<float>(iy) * 100.f;
    }
  }
  put_i("KGRPNT", {mxc, myc}, kgrpnt, true);
  put_f("XCGRID", SWG_CASE, {mxc, myc}, xc, "m");
  put_f("YCGRID", SWG_CASE, {mxc, myc}, yc, "m");
  I("SWEEP.COUNT", 4);
  std::vector<int32_t> sw[7];
  for (int i = 0; i < 7; ++i) sw[i].resize(4);
  for (size_t sc = 0; sc < 4; ++sc) {
    const auto b = swg::sched::serial_sweep_bounds(mxc, myc, false, false, static_cast<int32_t>(sc + 1));
    sw[0][sc] = b.ix1; sw[1][sc] = b.ix2; sw[2][sc] = b.iy1; sw[3][sc] = b.iy2;
    sw[4][sc] = b.ksx; sw[5][sc] = b.ksy; sw[6][sc] = b.iystep;
  }
  static const char* const kSwNames[7] = {
      "SWEEP.IX1", "SWEEP.IX2", "SWEEP.IY1", "SWEEP.IY2", "SWEEP.KSX", "SWEEP.KSY", "SWEEP.IYSTEP"};
  for (int i = 0; i < 7; ++i) put_i(kSwNames[i], {4}, sw[i], false);

  std::vector<float> ac2(static_cast<size_t>(mdc * msc * mcgrd), 0.f);
  std::vector<float> ac1(static_cast<size_t>(mdc * msc * mcgrd), 0.f);
  for (int32_t kp = 1; kp < mcgrd; ++kp) {
    for (int32_t ib = 0; ib < mdc * msc; ++ib) {
      ac2[static_cast<size_t>(kp * mdc * msc + ib)] = 1.0e-3f * static_cast<float>(1 + (ib % 5));
      ac1[static_cast<size_t>(kp * mdc * msc + ib)] = 1.0e-3f * static_cast<float>(1 + (ib % 5));
    }
  }
  std::vector<float> compda(static_cast<size_t>(mcgrd * mcmvar), 0.f);
  for (int32_t kp = 1; kp < mcgrd; ++kp) {
    compda[static_cast<size_t>(1 * mcgrd + kp)] = 10.f;
    compda[static_cast<size_t>(2 * mcgrd + kp)] = 10.f;
  }
  put_f("AC2", SWG_STATE, {mdc, msc, mcgrd}, ac2, "m2s2/rad2");
  put_f("AC1", SWG_STATE, {mdc, msc, mcgrd}, ac1, "m2s2/rad2");
  put_f("COMPDA", SWG_STATE, {mcgrd, mcmvar}, compda);
}

std::string last_record_line(const std::string& path) {
  std::ifstream in(path);
  std::string line, last;
  while (std::getline(in, line)) {
    if (!line.empty()) last = line;
  }
  return last;
}

bool make_nonstat_spec(int step, const std::string nonstat_caps[2], bool use_nonstat_caps, OwnedSpec* out) {
  if (use_nonstat_caps) return out->load_capsule(nonstat_caps[step - 1], "nonstat_step" + std::to_string(step));
  build_synth_nonstat_transport(out, step, "synth_nonstat_step" + std::to_string(step));
  return out->spec != nullptr;
}

bool make_spec(int idx, const std::string caps[3], bool use_caps, OwnedSpec* out) {
  static const char* const kNames[3] = {"unstruct", "transport", "m1pos"};
  if (use_caps) return out->load_capsule(caps[idx], kNames[idx]);
  if (idx == 0) build_synth_unstruct(out, kNames[0]);
  else if (idx == 1) build_synth_regular(out, false, kNames[1]);
  else build_synth_regular(out, true, kNames[2]);
  return out->spec != nullptr;
}

}  // namespace

int main(int argc, char** argv) {
  bool use_caps = false;
  bool use_nonstat_caps = false;
  std::string caps[3];
  std::string nonstat_caps[2];
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--caps" && i + 3 < argc) {
      use_caps = true;
      caps[0] = argv[++i];
      caps[1] = argv[++i];
      caps[2] = argv[++i];
    } else if (std::string(argv[i]) == "--nonstat" && i + 2 < argc) {
      use_nonstat_caps = true;
      nonstat_caps[0] = argv[++i];
      nonstat_caps[1] = argv[++i];
    } else {
      std::fprintf(stderr, "usage: %s [--caps <unstruct.swgc> <transport.swgc> <m1pos.swgc>] [--nonstat <ns1.swgc> <ns2.swgc>]\n", argv[0]);
      return 2;
    }
  }

  // Enable gpu-implemented rows in validation binary and capture run records in a temp JSONL file.
  const std::string rec_path = "/tmp/swg_unstruct_busy_" + std::to_string(static_cast<long>(getpid())) + ".jsonl";
  std::remove(rec_path.c_str());
  setenv("SWG_ADMIT", "implemented", 1);
  setenv("SWG_FALLBACK", "none", 1);
  setenv("SWG_RUN_RECORD", rec_path.c_str(), 1);
  if (!std::getenv("SWG_BACKEND")) setenv("SWG_BACKEND", "cpu", 1);

  int pairs_checked = 0;
  for (int a_idx = 0; a_idx < 3; ++a_idx) {
    for (int b_idx = 0; b_idx < 3; ++b_idx) {
      OwnedSpec sa, sb;
      check(make_spec(a_idx, caps, use_caps, &sa), "build spec A");
      check(make_spec(b_idx, caps, use_caps, &sb), "build spec B");
      const std::string tag = sa.label + "->" + sb.label;

      swg_handle *ha = nullptr, *hb = nullptr, *hb2 = nullptr;
      const uint32_t b_crc_before = sb.state_crc();

      const int32_t ca = swg_create(sa.spec, &ha);
      check(ca == SWG_OK && ha != nullptr && swg_admitted(ha) == 1,
            tag + ": first swg_create(A) must admit (rc=" + std::to_string(ca) + ", why=" + reason(ha) + ")");

      const int32_t cb = swg_create(sb.spec, &hb);
      check(cb == SWG_ERR_BUSY && hb != nullptr && swg_admitted(hb) == 0,
            tag + ": second swg_create(B) must return SWG_ERR_BUSY (rc=" + std::to_string(cb) +
                ", admitted=" + std::to_string(hb ? swg_admitted(hb) : -1) + ", why=" + reason(hb) + ")");

      int32_t be_b = 0;
      const int32_t ab = hb ? swg_advance(hb, SWG_UNTIL_SOLVE, &be_b) : SWG_ERR_ARG;
      int64_t ep_b = 0;
      const int32_t sy_b = hb ? swg_sync(hb, sb.spec, "*", SWG_TO_HOST, &ep_b) : SWG_ERR_ARG;
      check(ab == SWG_ERR_BUSY && sy_b != SWG_OK && sb.state_crc() == b_crc_before,
            tag + ": busy handle B stays refused and leaves B state untouched");

      if (hb) check(swg_destroy(hb) == SWG_OK, tag + ": destroy busy handle B");

      // Destroying refused B must NOT disturb live owner A: A must still snapshot, advance, sync cleanly.
      int32_t be_a = 0;
      int64_t ep_a = 0;
      check(ha && swg_snapshot(ha) == SWG_OK, tag + ": snapshot(A)");
      check(ha && swg_advance(ha, SWG_UNTIL_SOLVE, &be_a) == SWG_OK,
            tag + ": advance(A) after busy B (why=" + reason(ha) + ")");
      check(ha && swg_sync(ha, sa.spec, "*", SWG_TO_HOST, &ep_a) == SWG_OK,
            tag + ": sync(A) after busy B (why=" + reason(ha) + ")");
      if (ha) check(swg_destroy(ha) == SWG_OK, tag + ": destroy live owner A");

      // After A is destroyed, B must now admit cleanly (ownership released).
      const int32_t cb2 = swg_create(sb.spec, &hb2);
      check(cb2 == SWG_OK && hb2 != nullptr && swg_admitted(hb2) == 1,
            tag + ": swg_create(B) after destroy(A) must admit (rc=" + std::to_string(cb2) +
                ", why=" + reason(hb2) + ")");
      if (hb2) check(swg_destroy(hb2) == SWG_OK, tag + ": destroy B after re-admit");
      ++pairs_checked;
    }
  }

  // ---- Pass-2 critic A2 regression: transport predecessor token MUST expire on a busy swg_create
  // (swg.h:69-78: valid only for the ONE next swg_create of the process, even if that create returns -8).
  int token_checks = 0;
  {
    auto run_step = [&](OwnedSpec& sp, int64_t pred_tok, int64_t* out_tok, std::string* out_rec) -> bool {
      if (pred_tok != 0) check(swg_spec_put_predecessor(sp.spec, pred_tok) == SWG_OK, "put_predecessor");
      swg_handle* h = nullptr;
      int32_t be = 0;
      int64_t ep = 0;
      if (swg_create(sp.spec, &h) != SWG_OK || !h || swg_admitted(h) != 1) {
        if (h) swg_destroy(h);
        return false;
      }
      const bool ok = swg_snapshot(h) == SWG_OK &&
                      swg_advance(h, SWG_UNTIL_SOLVE, &be) == SWG_OK &&
                      swg_sync(h, sp.spec, "*", SWG_TO_HOST, &ep) == SWG_OK;
      if (ok && out_tok) {
        int64_t tok_tmp = 0;
        if (swg_state_token(h, &tok_tmp) == SWG_OK) *out_tok = tok_tmp;
      }
      swg_destroy(h);
      if (out_rec) *out_rec = last_record_line(rec_path);
      return ok;
    };

    // 1. Fresh-upload reference CRC of step 2 with scaled host spectra (factor 0.5)
    uint32_t ref_upload_crc = 0;
    {
      OwnedSpec s2;
      std::string rec;
      check(make_nonstat_spec(2, nonstat_caps, use_nonstat_caps, &s2), "token_ref: load step 2");
      s2.scale_state(0.5f);
      check(run_step(s2, 0, nullptr, &rec), "token_ref: run step 2 upload");
      check(rec.find("\"handoff\":\"upload\"") != std::string::npos, "token_ref: expected handoff=upload, got " + rec);
      ref_upload_crc = s2.state_crc();
      ++token_checks;
    }

    // 2. Positive discrimination control: uninterrupted step 1 -> token -> step 2 (scaled 0.5) MUST use handoff=device
    // and produce a DIFFERENT state CRC than fresh upload (proving host scaling vs device handoff is observable).
    uint32_t pos_device_crc = 0;
    {
      OwnedSpec s1, s2;
      int64_t tok = 0;
      std::string rec2;
      check(make_nonstat_spec(1, nonstat_caps, use_nonstat_caps, &s1), "token_pos: load step 1");
      check(run_step(s1, 0, &tok, nullptr) && tok != 0, "token_pos: step 1 issued non-zero token");
      check(make_nonstat_spec(2, nonstat_caps, use_nonstat_caps, &s2), "token_pos: load step 2");
      s2.scale_state(0.5f);
      check(run_step(s2, tok, nullptr, &rec2), "token_pos: step 2 with valid token");
      pos_device_crc = s2.state_crc();
      check(rec2.find("\"handoff\":\"device\"") != std::string::npos, "token_pos: expected handoff=device, got " + rec2);
      check(pos_device_crc != ref_upload_crc, "token_pos: handoff=device CRC must differ from fresh-upload CRC");
      ++token_checks;
    }

    // 3. Exact Pass-2 critic scenario across ALL 3 interrupting slices {unstruct, transport, m1pos}:
    // solve & sync step-1 A -> issue token -> create B (returns -8 SWG_ERR_BUSY) -> destroy B & A ->
    // present expired token to scaled step 2 -> MUST use handoff=upload and equal ref_upload_crc!
    for (int b_idx = 0; b_idx < 3; ++b_idx) {
      OwnedSpec s1, sb, s2;
      check(make_nonstat_spec(1, nonstat_caps, use_nonstat_caps, &s1), "token_busy: load step 1");
      check(make_spec(b_idx, caps, use_caps, &sb), "token_busy: load interrupting B");
      const std::string tag = "token_expire_by_" + sb.label;

      swg_handle *ha = nullptr, *hb = nullptr;
      int32_t be_a = 0;
      int64_t ep_a = 0;
      check(swg_create(s1.spec, &ha) == SWG_OK && ha != nullptr && swg_admitted(ha) == 1, tag + ": create(A)");
      check(swg_snapshot(ha) == SWG_OK && swg_advance(ha, SWG_UNTIL_SOLVE, &be_a) == SWG_OK &&
                swg_sync(ha, s1.spec, "*", SWG_TO_HOST, &ep_a) == SWG_OK,
            tag + ": solve+sync(A)");
      int64_t tok = 0;
      check(swg_state_token(ha, &tok) == SWG_OK && tok != 0,
            tag + ": swg_state_token(A) must be non-zero before interruption");

      const int32_t cb = swg_create(sb.spec, &hb);
      check(cb == SWG_ERR_BUSY && hb != nullptr && swg_admitted(hb) == 0,
            tag + ": interrupting swg_create(B) must return SWG_ERR_BUSY (rc=" + std::to_string(cb) + ")");
      if (hb) check(swg_destroy(hb) == SWG_OK, tag + ": destroy(B)");
      if (ha) check(swg_destroy(ha) == SWG_OK, tag + ": destroy(A)");

      std::string rec2;
      check(make_nonstat_spec(2, nonstat_caps, use_nonstat_caps, &s2), tag + ": load step 2");
      s2.scale_state(0.5f);
      check(run_step(s2, tok, nullptr, &rec2), tag + ": run step 2 with expired token");
      const uint32_t got_crc = s2.state_crc();
      check(rec2.find("\"handoff\":\"upload\"") != std::string::npos,
            tag + ": expired token MUST trigger handoff=upload, got " + rec2);
      check(got_crc == ref_upload_crc && got_crc != pos_device_crc,
            tag + ": state CRC must equal fresh upload (got " + std::to_string(got_crc) +
                ", want " + std::to_string(ref_upload_crc) + ", device=" + std::to_string(pos_device_crc) + ")");
      ++token_checks;
    }

    // 4. Pre-token expiry: sync A -> busy B (-8) BEFORE calling swg_state_token(A) -> swg_state_token(A) must return 0.
    {
      OwnedSpec s1, sb;
      check(make_nonstat_spec(1, nonstat_caps, use_nonstat_caps, &s1), "pre_token: load step 1");
      check(make_spec(0, caps, use_caps, &sb), "pre_token: load unstruct B");
      swg_handle *ha = nullptr, *hb = nullptr;
      int32_t be_a = 0;
      int64_t ep_a = 0;
      check(swg_create(s1.spec, &ha) == SWG_OK && ha != nullptr, "pre_token: create(A)");
      check(swg_snapshot(ha) == SWG_OK && swg_advance(ha, SWG_UNTIL_SOLVE, &be_a) == SWG_OK &&
                swg_sync(ha, s1.spec, "*", SWG_TO_HOST, &ep_a) == SWG_OK,
            "pre_token: solve+sync(A)");
      check(swg_create(sb.spec, &hb) == SWG_ERR_BUSY && hb != nullptr, "pre_token: busy(B)");
      int64_t tok_after = -1;
      check(swg_state_token(ha, &tok_after) == SWG_OK && tok_after == 0,
            "pre_token: swg_state_token(A) must yield 0 after busy B");
      if (hb) swg_destroy(hb);
      if (ha) swg_destroy(ha);
      ++token_checks;
    }
  }

  std::remove(rec_path.c_str());
  std::printf("test_unstruct_busy (%s, nonstat=%s): pairs=%d token_checks=%d fails=%d\n",
              use_caps ? "real-capsules" : "synthetic",
              use_nonstat_caps ? "real-m1a_nonstat2" : "synthetic",
              pairs_checked, token_checks, g_fails);
  return g_fails == 0 ? 0 : 1;
}
