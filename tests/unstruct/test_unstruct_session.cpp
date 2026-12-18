// Release-scope verification of the hosted OPTG=5 unstructured slice (lane v24-unstruct-promo, SWAN_GPU v2.4.0).
// Built twice (src/unstruct/unstruct.cmake): test_unstruct_session (validation core + SWG_ADMIT hooks) and
// test_unstruct_session_release (release core, no hooks). Mirrors tests/s2/test_s2_session.cpp V23a-d.
//
//   V24a  in-scope synthetic variants (Cartesian / spherical, stationary / nonstationary, every fixtured
//         (IWIND, IWCAP) pair, IBOT 0..3, ISURF 0 / 1, IQUAD 0 / 2, ITRIAD 0 / 1 / 5) are admitted by
//         unstruct_release_admissible AND by UnstructSession::admit(release_only = true).
//   V24b  >= 60 single-field negatives: unstruct_release_admissible refuses each one with its pre-registered reason,
//         the release-scope session refuses it with the same reason, owns nothing afterwards, and the in-scope base
//         is admitted again right after (no state left behind). Validation twin: the same mutations that only the
//         release scope refuses are still admitted by the gpu-implemented path (release_only = false,
//         SWG_ADMIT=implemented), so the release scope only narrows admission.
//   V24c  repeated-create (warm) state scope: an admitted ISURF = 1 case, released, re-created from the same spec with a
//         NaN in COMPDA(:,JQB) / AC2 / DEP2 is refused; the clean spec is admitted again.
//   V24d  (release twin) swg_create of the in-scope synthetic spec: while features.yaml keeps grid.type=unstructured
//         gpu-implemented the feature gate refuses it ("refused_by_gate"); once the row is gpu-validated (Wave-2) an
//         uncapped strict build MUST admit it and solve it bit-identically to the public unstruct_solve_cpu.
//
// Gate modes (tests/unstruct/test_v24_unstruct_promo.py):
//   --release-caps <hosted.swgc> ...         real in-scope capsules: scope + release session admit + solve + to_host,
//                                            bits equal to the public unstruct_solve_cpu (one JSON line per capsule).
//   --release-refuse-caps <hosted.swgc> ...  real out-of-scope capsules: refused by scope AND release session.
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "abi/gate.h"
#include "abi/swg.h"
#include "abi/unstruct_session.h"
#include "capsule/capsule.h"
#include "math/bits.h"
#include "unstruct/unstruct_case.h"
#include "unstruct/unstruct_exec.h"
#include "unstruct/unstruct_geom.h"

#ifndef SWG_UNSTRUCT_SESSION_VALIDATION
#define SWG_UNSTRUCT_SESSION_VALIDATION 1
#endif

namespace {

using swg::EntryMeta;
using swg::EntrySource;
namespace un = swg::unstruct;

int g_fails = 0;
int g_checks = 0;

void check(bool cond, const std::string& msg) {
  ++g_checks;
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    ++g_fails;
  }
}

std::string json_escape_min(const std::string& s) {
  std::string o;
  for (char ch : s) {
    if (ch == '"' || ch == '\\') {
      o += '\\';
      o += ch;
    } else if (static_cast<unsigned char>(ch) < 0x20) {
      o += ' ';
    } else {
      o += ch;
    }
  }
  return o;
}

bool bits_equal(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (swg::math::detail::f32_to_u32(a[i]) != swg::math::detail::f32_to_u32(b[i])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------------------------------- MemSource
// In-memory EntrySource with every dtype the host exports; exportable to a swg_spec for the hosted ABI.
class MemSource final : public EntrySource {
 public:
  struct Item {
    EntryMeta meta;
    std::vector<uint8_t> bytes;
  };

  void put_scalar(const std::string& name, int32_t klass, int32_t dtype, const void* v, size_t n) {
    Item it;
    it.meta.name = name;
    it.meta.klass = klass;
    it.meta.dtype = dtype;
    it.meta.rank = 0;
    it.bytes.assign(static_cast<const uint8_t*>(v), static_cast<const uint8_t*>(v) + n);
    items_[name] = std::move(it);
  }
  void i32(const std::string& n, int32_t v, int32_t klass = SWG_CASE) { put_scalar(n, klass, SWG_I32, &v, 4); }
  void lgc(const std::string& n, int32_t v) { put_scalar(n, SWG_CASE, SWG_LOGICAL, &v, 4); }
  void f32(const std::string& n, float v) { put_scalar(n, SWG_CASE, SWG_F32, &v, 4); }
  void f64(const std::string& n, double v) { put_scalar(n, SWG_STEP, SWG_F64, &v, 8); }
  void text(const std::string& n, const std::string& v, int32_t klass = SWG_CASE) {
    Item it;
    it.meta.name = n;
    it.meta.klass = klass;
    it.meta.dtype = SWG_CHAR;
    it.meta.rank = 1;
    it.meta.shape[0] = static_cast<int64_t>(v.size());
    it.bytes.assign(v.begin(), v.end());
    items_[n] = std::move(it);
  }
  template <typename T>
  void arr(const std::string& n, int32_t klass, int32_t dtype, const std::vector<int64_t>& sh, const std::vector<T>& v) {
    Item it;
    it.meta.name = n;
    it.meta.klass = klass;
    it.meta.dtype = dtype;
    it.meta.rank = static_cast<int32_t>(sh.size());
    for (size_t r = 0; r < sh.size(); ++r) it.meta.shape[r] = sh[r];
    it.bytes.resize(v.size() * sizeof(T));
    if (!v.empty()) std::memcpy(it.bytes.data(), v.data(), it.bytes.size());
    items_[n] = std::move(it);
  }
  void erase(const std::string& n) { items_.erase(n); }
  float* f32_data(const std::string& n) {
    auto it = items_.find(n);
    return it == items_.end() ? nullptr : reinterpret_cast<float*>(it->second.bytes.data());
  }
  const void* find(const std::string& name, EntryMeta* meta) const override {
    auto it = items_.find(name);
    if (it == items_.end()) return nullptr;
    if (meta) *meta = it->second.meta;
    return it->second.bytes.data();
  }
  void list_names(std::vector<std::string>* names) const override {
    for (const auto& kv : items_) names->push_back(kv.first);
  }
  const std::map<std::string, Item>& items() const { return items_; }

 private:
  std::map<std::string, Item> items_;
};

// swg_spec built from a MemSource (the spec keeps pointers to the owned array buffers).
struct OwnedSpec {
  swg_spec* spec = nullptr;
  std::vector<std::string> names;
  std::vector<std::unique_ptr<std::vector<uint8_t>>> bufs;
  OwnedSpec() = default;
  OwnedSpec(const OwnedSpec&) = delete;
  OwnedSpec& operator=(const OwnedSpec&) = delete;
  ~OwnedSpec() {
    if (spec) swg_spec_free(spec);
  }
  bool build(const MemSource& m) {
    if (swg_spec_new(&spec) != SWG_OK) return false;
    for (const auto& kv : m.items()) {
      const EntryMeta& e = kv.second.meta;
      const std::vector<uint8_t>& b = kv.second.bytes;
      int32_t rc = SWG_OK;
      if (e.rank == 0 && e.dtype == SWG_I32) {
        int32_t v;
        std::memcpy(&v, b.data(), 4);
        rc = swg_spec_put_i32(spec, e.name.c_str(), e.klass, v);
      } else if (e.rank == 0 && e.dtype == SWG_LOGICAL) {
        int32_t v;
        std::memcpy(&v, b.data(), 4);
        rc = swg_spec_put_logical(spec, e.name.c_str(), e.klass, v);
      } else if (e.rank == 0 && e.dtype == SWG_F32) {
        float v;
        std::memcpy(&v, b.data(), 4);
        rc = swg_spec_put_f32(spec, e.name.c_str(), e.klass, "", v);
      } else if (e.rank == 0 && e.dtype == SWG_F64) {
        double v;
        std::memcpy(&v, b.data(), 8);
        rc = swg_spec_put_f64(spec, e.name.c_str(), e.klass, "", v);
      } else if (e.dtype == SWG_CHAR) {
        rc = swg_spec_put_text(spec, e.name.c_str(), e.klass, std::string(b.begin(), b.end()).c_str());
      } else {
        names.push_back(e.name);
        bufs.emplace_back(new std::vector<uint8_t>(b.size() + 8, 0));
        if (!b.empty()) std::memcpy(bufs.back()->data(), b.data(), b.size());
        const int64_t one[4] = {1, 1, 1, 1};
        rc = swg_spec_put_array(spec, e.name.c_str(), e.klass, e.dtype, e.rank, e.shape, one, "", 0, 0,
                                b.empty() ? nullptr : bufs.back()->data());
      }
      if (rc != SWG_OK) {
        std::fprintf(stderr, "spec entry %s: %s\n", e.name.c_str(), swg_last_error());
        return false;
      }
    }
    return true;
  }
  std::vector<float> arr(const std::string& n) const {
    for (size_t i = 0; i < names.size(); ++i) {
      if (names[i] == n) {
        const size_t cnt = (bufs[i]->size() - 8) / sizeof(float);
        const float* p = reinterpret_cast<const float*>(bufs[i]->data());
        return std::vector<float>(p, p + cnt);
      }
    }
    return {};
  }
};

// ---------------------------------------------------------------------------------------------------- base case
constexpr int32_t kNv = 4, kNc = 2, kNsweep = 4, kMdc = 12, kMsc = 8, kMcmvar = 48;
// 1-based COMPDA columns of the synthetic spec (column 1 = SWAN's alias of every unrequested column)
constexpr int32_t kJDP1 = 2, kJDP2 = 3, kJQB = 7, kJWX2 = 13, kJWY2 = 14, kJFRC2 = 15, kJWLV2 = 16;

void put_params(MemSource* s) {
  std::vector<float> pnums(40, 0.f);
  pnums[0] = 0.02f; pnums[1] = 0.02f; pnums[2] = 0.02f; pnums[3] = 98.f;
  pnums[19] = 1000.f; pnums[20] = 1.f; pnums[22] = 0.5f; pnums[23] = 0.5f; pnums[31] = 1.f;
  std::vector<float> pwtail(10, 0.f);
  pwtail[0] = 4.f; pwtail[1] = 2.5f; pwtail[2] = 5.f; pwtail[3] = 3.f;
  pwtail[4] = 0.5f; pwtail[5] = 0.25f; pwtail[6] = 0.33333334f; pwtail[7] = 0.5f;
  std::vector<float> pwind(40, 0.f);
  pwind[0] = 188.f; pwind[1] = 0.59f; pwind[2] = 0.12f; pwind[3] = 250.f; pwind[4] = 0.0023f;
  pwind[5] = -0.223f; pwind[7] = -0.56f; pwind[8] = 0.00125f; pwind[9] = 0.0036f;
  pwind[10] = 0.00123f; pwind[11] = 1.f; pwind[12] = 0.13f; pwind[13] = 0.01f; pwind[14] = 1.28f;
  pwind[15] = 1025.f; pwind[16] = 0.41f;
  std::vector<float> pwcap(15, 0.f);
  pwcap[0] = 2.36e-5f; pwcap[1] = 3.02e-3f; pwcap[2] = 2.f; pwcap[3] = 1.f; pwcap[4] = 1.f;
  pwcap[9] = 0.00175f; pwcap[10] = 2.f; pwcap[11] = 0.5f; pwcap[12] = 0.00005f; pwcap[13] = 0.001f;
  std::vector<float> pbot(10, 0.f);
  pbot[0] = 0.067f; pbot[1] = 0.038f; pbot[2] = 0.067f; pbot[4] = 0.05f;
  std::vector<float> psurf(10, 0.f);
  psurf[0] = 1.f; psurf[1] = 0.73f;
  std::vector<float> ptriad(10, 0.f);
  ptriad[0] = 0.1f; ptriad[1] = 2.5f; ptriad[2] = 10.f; ptriad[3] = 0.2f; ptriad[4] = 0.01f;
  std::vector<float> pquad(10, 0.f);
  pquad[0] = 0.25f; pquad[1] = 3.0e7f; pquad[2] = 5.5f; pquad[3] = 0.8333333f; pquad[4] = -1.25f;
  s->arr("PNUMS", SWG_CASE, SWG_F32, {40}, pnums);
  s->arr("PWTAIL", SWG_CASE, SWG_F32, {10}, pwtail);
  s->arr("PWIND", SWG_CASE, SWG_F32, {40}, pwind);
  s->arr("PWCAP", SWG_CASE, SWG_F32, {15}, pwcap);
  s->arr("PBOT", SWG_CASE, SWG_F32, {10}, pbot);
  s->arr("PSURF", SWG_CASE, SWG_F32, {10}, psurf);
  s->arr("PTRIAD", SWG_CASE, SWG_F32, {10}, ptriad);
  s->arr("PQUAD", SWG_CASE, SWG_F32, {10}, pquad);
}

// In-scope synthetic OPTG=5 case: 2-triangle square, pure propagation (IWIND = IWCAP = ISURF = IBOT = 0, limiter
// off), stationary, Cartesian. Every scalar the hosted Fortran front end exports for OPTG = 5 is present.
MemSource make_base() {
  MemSource s;
  const float pi = 3.14159265f, fr = 1.1f, frintf = std::log(fr), ddir = 2.f * pi / static_cast<float>(kMdc);
  s.text("SWAN.VERSION", "41.51-synth");
  s.text("SWG.STAGE", "SOLVE", SWG_STEP);
  s.i32("OPTG", 5); s.i32("UNS.TOPOLOGY", 1); s.i32("NVERTS", kNv); s.i32("NCELLS", kNc);
  s.i32("MXC", kNv); s.i32("MYC", 1); s.i32("MCGRD", kNv); s.i32("UNS.NSWEEP", kNsweep); s.i32("UNS.ITSWP", 4);
  s.i32("MDC", kMdc); s.i32("MSC", kMsc); s.i32("MCMVAR", kMcmvar);
  s.lgc("PARLL", 0); s.i32("NPROC", 1); s.i32("KREPTX", 0); s.lgc("ONED", 0); s.i32("KSPHER", 0);
  s.i32("NSTATC", 0); s.i32("NSTATM", 0); s.i32("ITERMX", 2); s.i32("ICOND", 0); s.i32("ICUR", 0);
  s.i32("LSETUP", 0); s.i32("IDIFFR", 0); s.i32("NUMOBS", 0); s.i32("IVEG", 0); s.i32("IMUD", 0); s.i32("IICE", 0);
  s.i32("VARAICE", 0); s.i32("ITURBV", 0); s.i32("IBRAG", 0); s.i32("IQCM", 0); s.i32("LSRFB", 0);
  s.i32("IREFR", 1); s.i32("ITFRE", 1); s.i32("DYNDEP", 0); s.i32("ACUPDA", 1); s.i32("BRESCL", 1); s.i32("LADDS", 0);
  s.i32("FULCIR", 1); s.i32("CSETUP", 1); s.lgc("OFFSRC", 0); s.i32("NPTST", 0); s.i32("ITEST", 1); s.i32("ITRACE", 0);
  s.i32("MTC", 1); s.i32("OUTREQ.QB", 0); s.i32("IBIPH", 0); s.i32("IFRSRF", 0); s.i32("IDISRF", 0);
  s.lgc("VARFR", 0); s.lgc("VARWI", 0); s.lgc("VARWLV", 0); s.i32("IWCCUR", 0); s.lgc("TCOLL", 1);
  s.i32("MSC4D", 0); s.i32("BNAUT", 0); s.i32("NBSPEC", 0); s.i32("NBGRPT", 0); s.i32("IT", 1, SWG_STEP);
  s.i32("PROPSC", 1); s.i32("PROPFL", 0);
  s.i32("IGEN", 3); s.i32("IBOT", 0); s.i32("ISURF", 0); s.i32("IWIND", 0); s.i32("IDRAG", 1); s.i32("IWCAP", 0);
  s.i32("IQUAD", 0); s.i32("ITRIAD", 0);
  s.f64("DT", 0.0); s.f64("TIMCO", 0.0); s.f64("RDTIM", 0.0);
  s.f32("DEPMIN", 0.05f); s.f32("DDIR", ddir); s.f32("FRINTF", frintf); s.f32("FRINTH", 0.5f * frintf);
  s.f32("GRAV", 9.81f); s.f32("RHO", 1025.f); s.f32("PI", pi); s.f32("REARTH", 6378000.f); s.f32("YOFFS", 0.f);
  s.f32("XOFFS", 0.f); s.f32("ALPC", 0.f); s.f32("CDCAP", 99999.f); s.f32("ICEWIND", 0.f); s.f32("WAVAGE", 0.f);
  s.f32("U10", 0.f); s.f32("WDIC", 0.f); s.f32("UNS.ASORT", 0.f);
  // COMPDA columns (1-based, unique inside 2..MCMVAR; unrequested ones alias column 1)
  s.i32("JDP1", kJDP1); s.i32("JDP2", kJDP2); s.i32("JHS", 4); s.i32("JUBOT", 5); s.i32("JPBOT", 6);
  s.i32("JQB", kJQB); s.i32("JURSEL", 8); s.i32("JBIPH", 9); s.i32("JDHS", 10); s.i32("JDTM", 11);
  s.i32("JUSTAR", 12); s.i32("JWX2", kJWX2); s.i32("JWY2", kJWY2); s.i32("JFRC2", 1); s.i32("JWLV2", 1);
  s.i32("JVX2", 1); s.i32("JVY2", 1); s.i32("JAICE2", 1); s.i32("JMUDL2", 1); s.i32("JZEL", 17); s.i32("JTAUW", 18);
  put_params(&s);

  std::vector<float> spcsig(kMsc), sigpow(static_cast<size_t>(kMsc) * 6), spcdir(static_cast<size_t>(kMdc) * 6);
  for (int32_t is = 0; is < kMsc; ++is) {
    const float sg = 0.5f * std::pow(fr, static_cast<float>(is));
    spcsig[static_cast<size_t>(is)] = sg;
    for (int32_t p = 0; p < 6; ++p) sigpow[static_cast<size_t>(p * kMsc + is)] = std::pow(sg, static_cast<float>(p + 1));
  }
  for (int32_t id = 0; id < kMdc; ++id) {
    const float th = (static_cast<float>(id) + 0.5f) * ddir, c = std::cos(th), sn = std::sin(th);
    spcdir[static_cast<size_t>(id)] = th;
    spcdir[static_cast<size_t>(kMdc + id)] = c;
    spcdir[static_cast<size_t>(2 * kMdc + id)] = sn;
    spcdir[static_cast<size_t>(3 * kMdc + id)] = c * c;
    spcdir[static_cast<size_t>(4 * kMdc + id)] = c * sn;
    spcdir[static_cast<size_t>(5 * kMdc + id)] = sn * sn;
  }
  s.arr("SPCSIG", SWG_CASE, SWG_F32, {kMsc}, spcsig);
  s.arr("SIGPOW", SWG_CASE, SWG_F32, {kMsc, 6}, sigpow);
  s.arr("SPCDIR", SWG_CASE, SWG_F32, {kMdc, 6}, spcdir);

  // 2-triangle square: v1=(0,0) v2=(100,0) v3=(100,100) v4=(0,100); cells (1,2,3), (1,3,4)
  const float vx[4] = {0.f, 100.f, 100.f, 0.f}, vy[4] = {0.f, 0.f, 100.f, 100.f};
  const std::vector<float> vertxy = {0.f, 0.f, 100.f, 0.f, 100.f, 100.f, 0.f, 100.f};
  const std::vector<int32_t> vatti = {1, 0, 1, 0, 1, 0, 1, 0};
  const std::vector<int32_t> cellv = {1, 2, 3, 1, 3, 4};
  const std::vector<int32_t> vcptr = {1, 3, 4, 6, 7};
  const std::vector<int32_t> vcell = {1, 2, 1, 1, 2, 2};
  const int32_t nnz = static_cast<int32_t>(vcell.size());
  std::vector<int32_t> flist(static_cast<size_t>(kNv * kNsweep));
  for (int32_t sw = 0; sw < kNsweep; ++sw)
    for (int32_t v = 0; v < kNv; ++v) flist[static_cast<size_t>(sw * kNv + v)] = v + 1;
  const float pi2 = 2.f * pi;
  const un::UnstructCellGeom cg[2] = {un::unstruct_cell_geom(1, 2, 3, vx, vy, pi),
                                      un::unstruct_cell_geom(1, 3, 4, vx, vy, pi)};
  std::vector<int32_t> swpmask(static_cast<size_t>(nnz * kNsweep), 0), swpmask1(static_cast<size_t>(nnz), 0);
  auto mask = [&](int32_t sw, int32_t nsw, int32_t* dst) {
    const float sdir = un::unstruct_sweep_sdir(0.f, pi, pi2, sw, nsw);
    for (int32_t iv = 0; iv < kNv; ++iv) {
      for (int32_t k = vcptr[static_cast<size_t>(iv)] - 1; k < vcptr[static_cast<size_t>(iv + 1)] - 1; ++k) {
        const auto& c = cg[vcell[static_cast<size_t>(k)] - 1];
        int32_t kl = 0;
        for (int32_t j = 0; j < 3; ++j)
          if (c.v[j] == iv + 1) kl = j;
        dst[k] = un::unstruct_in_sweep(c.th1[kl], c.th2[kl], 0.f, pi, pi2, sw, nsw, sdir) ? 1 : 0;
      }
    }
  };
  for (int32_t sw = 1; sw <= kNsweep; ++sw) mask(sw, kNsweep, swpmask.data() + static_cast<size_t>((sw - 1) * nnz));
  mask(1, 1, swpmask1.data());
  s.arr("UNS.VERTXY", SWG_CASE, SWG_F32, {2, kNv}, vertxy);
  s.arr("UNS.VATTI", SWG_CASE, SWG_I32, {2, kNv}, vatti);
  s.arr("UNS.CELLV", SWG_CASE, SWG_I32, {3, kNc}, cellv);
  s.arr("UNS.VCELL.PTR", SWG_CASE, SWG_I32, {kNv + 1}, vcptr);
  s.arr("UNS.VCELL", SWG_CASE, SWG_I32, {nnz}, vcell);
  s.arr("UNS.FLIST", SWG_CASE, SWG_I32, {kNv, kNsweep}, flist);
  s.arr("UNS.SWPMASK", SWG_CASE, SWG_I32, {nnz, kNsweep}, swpmask);
  s.arr("UNS.SWPMASK1", SWG_CASE, SWG_I32, {nnz}, swpmask1);

  std::vector<float> ac2(static_cast<size_t>(kMdc * kMsc * kNv), 0.f);
  for (int32_t v = 0; v < kNv; ++v) ac2[static_cast<size_t>(v * kMdc * kMsc + 1)] = 1.0e-3f;
  std::vector<float> compda(static_cast<size_t>(kNv * kMcmvar), 0.f);
  for (int32_t v = 0; v < kNv; ++v) {
    compda[static_cast<size_t>((kJDP1 - 1) * kNv + v)] = 10.f;
    compda[static_cast<size_t>((kJDP2 - 1) * kNv + v)] = 10.f;
  }
  s.arr("AC2", SWG_STATE, SWG_F32, {kMdc, kMsc, kNv}, ac2);
  s.arr("AC1", SWG_STATE, SWG_F32, {kMdc, kMsc, kNv}, std::vector<float>(ac2.size(), 0.f));
  s.arr("COMPDA", SWG_STATE, SWG_F32, {kNv, kMcmvar}, compda);
  return s;
}

void set_pnums(MemSource* s, int32_t idx1, float v) { s->f32_data("PNUMS")[idx1 - 1] = v; }
void set_pwind(MemSource* s, int32_t idx1, float v) { s->f32_data("PWIND")[idx1 - 1] = v; }
void set_col(MemSource* s, int32_t j1, int32_t v0, float v) { s->f32_data("COMPDA")[(j1 - 1) * kNv + v0] = v; }
void fill_col(MemSource* s, int32_t j1, float v) {
  for (int32_t k = 0; k < kNv; ++k) set_col(s, j1, k, v);
}

using Mut = std::function<void(MemSource*)>;
const float kNaN = std::numeric_limits<float>::quiet_NaN();
const float kInf = std::numeric_limits<float>::infinity();

// ---------------------------------------------------------------------------------------------------- probes
bool scope_admits(const EntrySource& src, std::string* why) {
  un::UnstructCase c;
  return un::unstruct_release_admissible(src, &c, why);
}

bool session_admits(const EntrySource& src, bool release_only, std::string* why, bool* busy) {
  int owner = 0;
  const bool ok = swg::UnstructSession::get().admit(&owner, src, why, busy, release_only);
  if (ok) swg::UnstructSession::get().release(&owner);
  return ok;
}

struct Positive {
  const char* tag;
  Mut mut;
};

std::vector<Positive> positives() {
  return {
      {"base_pure_propagation", [](MemSource*) {}},
      {"isurf1_jonswap", [](MemSource* s) { s->i32("ISURF", 1); s->i32("IBOT", 1); }},
      {"ibot2_collins", [](MemSource* s) { s->i32("IBOT", 2); }},
      {"ibot3_madsen", [](MemSource* s) { s->i32("IBOT", 3); }},
      {"westh_wind", [](MemSource* s) {
         s->i32("IWIND", 5); s->i32("IWCAP", 7); s->i32("ISURF", 1); s->i32("IQUAD", 2); s->f32("U10", 10.f);
         set_pnums(s, 20, 1.f);
       }},
      {"komen_wind", [](MemSource* s) {
         s->i32("IWIND", 3); s->i32("IWCAP", 1); s->i32("ISURF", 1); s->i32("IQUAD", 2); s->f32("U10", 10.f);
         set_pnums(s, 20, 1.f);
       }},
      {"swell_westh_wcap", [](MemSource* s) { s->i32("IWCAP", 7); s->i32("ISURF", 1); }},
      {"dcta_triads", [](MemSource* s) {
         s->i32("ITRIAD", 5); s->i32("IBIPH", 1); s->i32("ISURF", 1); s->i32("IBOT", 1);
       }},
      {"lta_triads", [](MemSource* s) {
         s->i32("ITRIAD", 1); s->i32("IBIPH", 1); s->i32("ISURF", 1); s->f32_data("PTRIAD")[9] = 4.f;
       }},
      {"spherical", [](MemSource* s) { s->i32("KSPHER", 1); }},
      {"nonstationary_first_step", [](MemSource* s) {
         s->i32("NSTATC", 1); s->i32("NSTATM", 1); s->f64("RDTIM", 1.0 / 600.0);
       }},
      {"nonstationary_continuation_icond4", [](MemSource* s) {
         s->i32("NSTATC", 1); s->i32("NSTATM", 1); s->f64("RDTIM", 1.0 / 600.0); s->i32("ICOND", 4);
       }},
      {"itest0", [](MemSource* s) { s->i32("ITEST", 0); }},
      {"limiter_on_with_breaking", [](MemSource* s) { s->i32("ISURF", 1); set_pnums(s, 20, 1.f); }},
      {"qb_output_with_breaking", [](MemSource* s) { s->i32("ISURF", 1); s->i32("OUTREQ.QB", 1); }},
      {"allocated_fields_finite", [](MemSource* s) {
         s->i32("JFRC2", kJFRC2); s->i32("JWLV2", kJWLV2); fill_col(s, kJFRC2, 0.05f); fill_col(s, kJWLV2, 0.3f);
       }},
      {"one_dry_vertex", [](MemSource* s) { set_col(s, kJDP2, 0, -1.f); }},
      // AC1 is read only by a nonstationary step with ITERMX > 1 (critic v24 A1): elsewhere it is neither loaded nor read
      {"stationary_ac1_nan_unused", [](MemSource* s) { s->f32_data("AC1")[5] = kNaN; }},
      {"nonstationary_itermx1_ac1_nan_unused", [](MemSource* s) {
         s->i32("NSTATC", 1); s->i32("NSTATM", 1); s->f64("RDTIM", 1.0 / 600.0); s->i32("ITERMX", 1);
         s->f32_data("AC1")[5] = kNaN;
       }},
      {"nonstationary_ac1_finite", [](MemSource* s) {
         s->i32("NSTATC", 1); s->i32("NSTATM", 1); s->f64("RDTIM", 1.0 / 600.0); s->i32("ICOND", 4);
         s->f32_data("AC1")[1] = 2.0e-3f;
       }},
  };
}

struct Negative {
  const char* tag;
  Mut mut;
  const char* why;       // pre-registered substring of the refusal reason (scope AND session)
  bool val_admits;       // the validation (gpu-implemented) path still admits it: only the release scope refuses
};

std::vector<Negative> negatives() {
  return {
      // host / mode scalars
      {"parll", [](MemSource* s) { s->lgc("PARLL", 1); }, "PARLL", false},
      {"oned", [](MemSource* s) { s->lgc("ONED", 1); }, "ONED", false},
      {"nptst", [](MemSource* s) { s->i32("NPTST", 1); }, "NPTST", false},
      {"itest2", [](MemSource* s) { s->i32("ITEST", 2); }, "ITEST", false},
      {"itest_missing", [](MemSource* s) { s->erase("ITEST"); }, "ITEST", false},
      {"itrace", [](MemSource* s) { s->i32("ITRACE", 1); }, "ITRACE", false},
      {"kreptx", [](MemSource* s) { s->i32("KREPTX", 1); }, "KREPTX", false},
      {"kreptx_missing", [](MemSource* s) { s->erase("KREPTX"); }, "KREPTX", true},
      {"lsrfb", [](MemSource* s) { s->i32("LSRFB", 1); }, "LSRFB", false},
      {"lsrfb_missing", [](MemSource* s) { s->erase("LSRFB"); }, "LSRFB", true},
      {"numobs", [](MemSource* s) { s->i32("NUMOBS", 1); }, "NUMOBS", false},
      {"idiffr", [](MemSource* s) { s->i32("IDIFFR", 1); }, "IDIFFR", false},
      {"lsetup", [](MemSource* s) { s->i32("LSETUP", 1); }, "LSETUP", false},
      {"varwlv", [](MemSource* s) { s->lgc("VARWLV", 1); }, "VARWLV", true},
      {"varwlv_missing", [](MemSource* s) { s->erase("VARWLV"); }, "VARWLV", true},
      {"alpc", [](MemSource* s) { s->f32("ALPC", 0.5f); }, "ALPC", true},
      {"alpc_nan", [](MemSource* s) { s->f32("ALPC", kNaN); }, "ALPC", true},
      {"alpc_missing", [](MemSource* s) { s->erase("ALPC"); }, "ALPC", true},
      {"wavage_gse", [](MemSource* s) { s->f32("WAVAGE", 3600.f); }, "WAVAGE", false},
      {"wavage_missing", [](MemSource* s) { s->erase("WAVAGE"); }, "WAVAGE", false},
      // mode
      {"nstatc2", [](MemSource* s) { s->i32("NSTATC", 2); }, "NSTATC", false},
      {"nstatm_mismatch", [](MemSource* s) { s->i32("NSTATM", 1); }, "NSTATM", true},
      {"nstatm_missing", [](MemSource* s) { s->erase("NSTATM"); }, "NSTATM", true},
      {"kspher2", [](MemSource* s) { s->i32("KSPHER", 2); }, "KSPHER", false},
      {"icond1_default", [](MemSource* s) { s->i32("ICOND", 1); }, "ICOND", true},
      {"icond2_initpar", [](MemSource* s) { s->i32("ICOND", 2); }, "ICOND", true},
      {"icond3_initzero", [](MemSource* s) { s->i32("ICOND", 3); }, "ICOND", true},
      {"icond4_stationary_hotstart", [](MemSource* s) { s->i32("ICOND", 4); }, "ICOND", true},
      {"icond3_nonstationary", [](MemSource* s) {
         s->i32("NSTATC", 1); s->i32("NSTATM", 1); s->f64("RDTIM", 1.0 / 600.0); s->i32("ICOND", 3);
       }, "ICOND", true},
      {"dyndep", [](MemSource* s) { s->i32("DYNDEP", 1); }, "DYNDEP", false},
      {"icur", [](MemSource* s) { s->i32("ICUR", 1); }, "ICUR", false},
      {"iwccur", [](MemSource* s) { s->i32("IWCCUR", 1); }, "IWCCUR", true},
      {"fulcir0_sector", [](MemSource* s) { s->i32("FULCIR", 0); }, "FULCIR", true},
      // numerics
      {"irefr0", [](MemSource* s) { s->i32("IREFR", 0); }, "IREFR", true},
      {"itfre0", [](MemSource* s) { s->i32("ITFRE", 0); }, "ITFRE", true},
      {"brescl0", [](MemSource* s) { s->i32("BRESCL", 0); }, "BRESCL", true},
      {"acupda0", [](MemSource* s) { s->i32("ACUPDA", 0); }, "ACUPDA", true},
      {"ladds", [](MemSource* s) { s->i32("LADDS", 1); }, "LADDS", false},
      {"offsrc", [](MemSource* s) { s->lgc("OFFSRC", 1); }, "OFFSRC", true},
      {"pnums30_relax", [](MemSource* s) { set_pnums(s, 30, 0.01f); }, "PNUMS(30)", true},
      {"pnums21_accur", [](MemSource* s) { set_pnums(s, 21, 0.f); }, "PNUMS(21)", true},
      {"pnums32_2", [](MemSource* s) { set_pnums(s, 32, 2.f); }, "PNUMS(32)", true},
      {"pnums32_nan", [](MemSource* s) { set_pnums(s, 32, kNaN); }, "PNUMS(32)", false},
      {"pnums29_1", [](MemSource* s) { set_pnums(s, 29, 1.f); }, "PNUMS(29|33|35)", true},
      {"pnums33_1", [](MemSource* s) { set_pnums(s, 33, 1.f); }, "PNUMS(29|33|35)", true},
      {"pnums35_1", [](MemSource* s) { set_pnums(s, 35, 1.f); }, "PNUMS(29|33|35)", true},
      {"varwi", [](MemSource* s) { s->lgc("VARWI", 1); }, "VARWI", true},
      {"varfr", [](MemSource* s) {
         s->lgc("VARFR", 1); s->i32("JFRC2", kJFRC2); s->i32("IBOT", 1); fill_col(s, kJFRC2, 0.05f);
       }, "VARFR", true},
      // source terms
      {"igen1", [](MemSource* s) { s->i32("IGEN", 1); }, "IGEN", true},
      {"igen2", [](MemSource* s) { s->i32("IGEN", 2); }, "IGEN", true},
      {"iwind1_gen1", [](MemSource* s) { s->i32("IWIND", 1); s->f32("U10", 10.f); }, "IWIND", true},
      {"iwind2_gen2", [](MemSource* s) { s->i32("IWIND", 2); s->f32("U10", 10.f); }, "IWIND", true},
      {"iwind4_janssen", [](MemSource* s) { s->i32("IWIND", 4); s->i32("IWCAP", 2); }, "IWIND", false},
      {"iwcap2_janssen", [](MemSource* s) { s->i32("IWIND", 3); s->i32("IWCAP", 2); }, "IWCAP", true},
      {"pair_westh_komenwcap", [](MemSource* s) { s->i32("IWIND", 5); s->i32("IWCAP", 1); }, "(IWIND, IWCAP)", true},
      {"pair_westh_nowcap", [](MemSource* s) { s->i32("IWIND", 5); s->i32("IWCAP", 0); }, "(IWIND, IWCAP)", true},
      {"pair_komen_westhwcap", [](MemSource* s) { s->i32("IWIND", 3); s->i32("IWCAP", 7); }, "(IWIND, IWCAP)", true},
      {"pair_nowind_komenwcap", [](MemSource* s) { s->i32("IWCAP", 1); }, "(IWIND, IWCAP)", true},
      {"pair_komen_nowcap", [](MemSource* s) { s->i32("IWIND", 3); s->i32("IWCAP", 0); s->f32("U10", 10.f); },
       "(IWIND, IWCAP)", true},
      {"idrag2_fit", [](MemSource* s) { s->i32("IWIND", 5); s->i32("IWCAP", 7); s->i32("IDRAG", 2); }, "IDRAG", true},
      {"agrow", [](MemSource* s) { s->i32("IWIND", 5); s->i32("IWCAP", 7); set_pwind(s, 31, 0.0015f); }, "PWIND(31)", true},
      {"iquad3", [](MemSource* s) { s->i32("IQUAD", 3); }, "IQUAD", false},
      {"iquad2_ptriad3_zero", [](MemSource* s) { s->i32("IQUAD", 2); s->f32_data("PTRIAD")[2] = 0.f; }, "PTRIAD(3)", true},
      {"itriad2_spb", [](MemSource* s) { s->i32("ITRIAD", 2); s->i32("IBIPH", 1); }, "ITRIAD", false},
      {"itriad5_noncollinear", [](MemSource* s) { s->i32("ITRIAD", 5); s->i32("IBIPH", 1); s->lgc("TCOLL", 0); }, "TCOLL", false},
      {"itriad5_biph3", [](MemSource* s) { s->i32("ITRIAD", 5); s->i32("IBIPH", 3); }, "IBIPH", false},
      {"itriad0_biph3_dewit", [](MemSource* s) { s->i32("IBIPH", 3); }, "IBIPH not in {0, 1}", true},
      {"itriad0_biph2_saprykina", [](MemSource* s) { s->i32("IBIPH", 2); }, "IBIPH not in {0, 1}", true},
      {"isurf2", [](MemSource* s) { s->i32("ISURF", 2); }, "ISURF", false},
      {"q1_limiter_on_no_breaking", [](MemSource* s) { set_pnums(s, 20, 1.f); }, "oracle quirk Q1", true},
      {"q1_limiter_99", [](MemSource* s) { set_pnums(s, 20, 99.9f); }, "oracle quirk Q1", true},
      {"q1_qb_output_no_breaking", [](MemSource* s) { s->i32("OUTREQ.QB", 1); }, "oracle quirk Q1", true},
      {"outreq_qb_missing", [](MemSource* s) { s->erase("OUTREQ.QB"); }, "OUTREQ.QB", true},
      {"ifrsrf", [](MemSource* s) { s->i32("ISURF", 1); s->i32("IFRSRF", 1); }, "IFRSRF", false},
      {"psurf2_zero", [](MemSource* s) { s->i32("ISURF", 1); s->f32_data("PSURF")[1] = 0.f; }, "PSURF(2)", true},
      {"ibot4_jonswap_var", [](MemSource* s) { s->i32("IBOT", 4); }, "IBOT", false},
      {"imud", [](MemSource* s) { s->i32("IMUD", 1); }, "IMUD", false},
      // mutable state (cold path; V24c below repeats them on a repeated create)
      {"all_dry", [](MemSource* s) { fill_col(s, kJDP2, 0.f); }, "no wet vertex", true},
      {"dep2_nan", [](MemSource* s) { set_col(s, kJDP2, 2, kNaN); }, "JDP2", true},
      {"dep2_inf", [](MemSource* s) { set_col(s, kJDP2, 1, kInf); }, "JDP2", true},
      {"ac2_nan", [](MemSource* s) { s->f32_data("AC2")[5] = kNaN; }, "non-finite AC2", true},
      {"qb_nan_breaking", [](MemSource* s) { s->i32("ISURF", 1); set_col(s, kJQB, 1, kNaN); }, "JQB", true},
      {"frc2_nan", [](MemSource* s) { s->i32("JFRC2", kJFRC2); set_col(s, kJFRC2, 0, kNaN); }, "JFRC2", true},
      {"wx2_nan", [](MemSource* s) { set_col(s, kJWX2, 3, kNaN); }, "JWX2", true},
      {"wy2_inf", [](MemSource* s) { set_col(s, kJWY2, 3, -kInf); }, "JWY2", true},
      {"wlv2_nan", [](MemSource* s) { s->i32("JWLV2", kJWLV2); set_col(s, kJWLV2, 0, kNaN); }, "JWLV2", true},
      {"jwlv2_missing", [](MemSource* s) { s->erase("JWLV2"); }, "JWLV2", true},
      // critic v24 A1: AC1 (previous time level) of a nonstationary step with ITERMX > 1
      {"ac1_nan_nonstat", [](MemSource* s) {
         s->i32("NSTATC", 1); s->i32("NSTATM", 1); s->f64("RDTIM", 1.0 / 600.0); s->f32_data("AC1")[5] = kNaN;
       }, "non-finite AC1", true},
      {"ac1_inf_nonstat_icond4", [](MemSource* s) {
         s->i32("NSTATC", 1); s->i32("NSTATM", 1); s->f64("RDTIM", 1.0 / 600.0); s->i32("ICOND", 4);
         s->f32_data("AC1")[kMdc * kMsc * 2 + 3] = -kInf;
       }, "non-finite AC1", true},
      {"ac1_short_nonstat", [](MemSource* s) {
         s->i32("NSTATC", 1); s->i32("NSTATM", 1); s->f64("RDTIM", 1.0 / 600.0);
         s->arr("AC1", SWG_STATE, SWG_F32, {kMdc, kMsc, kNv - 1}, std::vector<float>(kMdc * kMsc * (kNv - 1), 0.f));
       }, "AC1", false},
      // critic v24 A2.1: NaN-bypassed scope comparisons (now refused by the loader's finiteness check first)
      {"pwind31_nan_agrow", [](MemSource* s) { s->i32("IWIND", 5); s->i32("IWCAP", 7); set_pwind(s, 31, kNaN); },
       "PWIND(31)", false},
      {"q1_pnums20_nan", [](MemSource* s) { set_pnums(s, 20, kNaN); }, "PNUMS(20)", false},
      // critic v24 A2.2: parameter / spectral arrays and positive physical scalars
      {"pbot3_nan", [](MemSource* s) { s->i32("IBOT", 1); s->f32_data("PBOT")[2] = kNaN; }, "PBOT(3)", false},
      {"psurf1_nan", [](MemSource* s) { s->i32("ISURF", 1); s->f32_data("PSURF")[0] = kNaN; }, "PSURF(1)", false},
      {"pwcap1_nan", [](MemSource* s) { s->i32("IWCAP", 7); s->f32_data("PWCAP")[0] = kNaN; }, "PWCAP(1)", false},
      {"pwcap_inf_unused_slot", [](MemSource* s) { s->f32_data("PWCAP")[14] = kInf; }, "PWCAP(15)", false},
      {"pwtail_nan", [](MemSource* s) { s->f32_data("PWTAIL")[0] = kNaN; }, "PWTAIL(1)", false},
      {"spcsig_nan", [](MemSource* s) { s->f32_data("SPCSIG")[0] = kNaN; }, "SPCSIG", false},
      {"spcsig_nonpositive", [](MemSource* s) { s->f32_data("SPCSIG")[0] = 0.f; }, "SPCSIG", false},
      {"spcsig_not_increasing", [](MemSource* s) { s->f32_data("SPCSIG")[3] = s->f32_data("SPCSIG")[2]; },
       "strictly increasing", false},
      {"spcdir_nan", [](MemSource* s) { s->f32_data("SPCDIR")[kMdc + 2] = kNaN; }, "SPCDIR", false},
      {"sigpow_inf", [](MemSource* s) { s->f32_data("SIGPOW")[kMsc * 3] = kInf; }, "SIGPOW", false},
      {"vertxy_nan", [](MemSource* s) { s->f32_data("UNS.VERTXY")[3] = kNaN; }, "UNS.VERTXY", false},
      {"depmin_negative", [](MemSource* s) { s->f32("DEPMIN", -1.f); }, "DEPMIN", false},
      {"grav_zero", [](MemSource* s) { s->f32("GRAV", 0.f); }, "GRAV", false},
      {"ddir_zero", [](MemSource* s) { s->f32("DDIR", 0.f); }, "DDIR", false},
      {"rho_zero", [](MemSource* s) { s->f32("RHO", 0.f); }, "RHO", false},
      {"frintf_negative", [](MemSource* s) { s->f32("FRINTF", -0.1f); }, "FRINTF", false},
      {"frinth_zero", [](MemSource* s) { s->f32("FRINTH", 0.f); }, "FRINTH", false},
      {"pi_zero", [](MemSource* s) { s->f32("PI", 0.f); }, "PI", false},
      {"rearth_zero", [](MemSource* s) { s->f32("REARTH", 0.f); }, "REARTH", false},
      {"pquad1_nan_dia", [](MemSource* s) { s->i32("IQUAD", 2); s->f32_data("PQUAD")[0] = kNaN; }, "PQUAD(1)", false},
      {"pquad1_half_dia", [](MemSource* s) { s->i32("IQUAD", 2); s->f32_data("PQUAD")[0] = 0.5f; }, "PQUAD(1)", false},
      {"pquad1_zero_dia", [](MemSource* s) { s->i32("IQUAD", 2); s->f32_data("PQUAD")[0] = 0.f; }, "PQUAD(1)", false},
      // critic v24 A2.3: float -> int casts (PNUMS(21) in the loader, PTRIAD(10) in nl_admissible, PNUMS(29|32|33|35))
      {"pnums21_nan", [](MemSource* s) { set_pnums(s, 21, kNaN); }, "PNUMS(21)", false},
      {"pnums21_huge", [](MemSource* s) { set_pnums(s, 21, 3.0e9f); }, "PNUMS(21)", false},
      {"pnums29_huge", [](MemSource* s) { set_pnums(s, 29, -3.0e9f); }, "PNUMS(29)", false},
      {"pnums35_huge", [](MemSource* s) { set_pnums(s, 35, 1.0e30f); }, "PNUMS(35)", false},
      {"ptriad10_nan_lta", [](MemSource* s) {
         s->i32("ITRIAD", 1); s->i32("IBIPH", 1); s->i32("ISURF", 1); s->f32_data("PTRIAD")[9] = kNaN;
       }, "PTRIAD(10)", false},
      {"ptriad10_huge_lta", [](MemSource* s) {
         s->i32("ITRIAD", 1); s->i32("IBIPH", 1); s->i32("ISURF", 1); s->f32_data("PTRIAD")[9] = 1.0e30f;
       }, "PTRIAD(10)", false},
      {"ptriad10_half_lta", [](MemSource* s) {
         s->i32("ITRIAD", 1); s->i32("IBIPH", 1); s->i32("ISURF", 1); s->f32_data("PTRIAD")[9] = 0.5f;
       }, "PTRIAD(10)", false},
      // critic v24 A2.4: a scalar the solve reads is refused when missing, never defaulted
      {"yoffs_missing_spherical", [](MemSource* s) { s->i32("KSPHER", 1); s->erase("YOFFS"); }, "YOFFS", false},
      {"yoffs_missing_cartesian", [](MemSource* s) { s->erase("YOFFS"); }, "YOFFS", true},
      {"yoffs_nan", [](MemSource* s) { s->f32("YOFFS", kNaN); }, "YOFFS", false},
      {"cdcap_missing_wind", [](MemSource* s) {
         s->i32("IWIND", 5); s->i32("IWCAP", 7); s->f32("U10", 10.f); s->erase("CDCAP");
       }, "CDCAP", false},
      {"cdcap_missing_nowind", [](MemSource* s) { s->erase("CDCAP"); }, "CDCAP", true},
  };
}

void run_matrix() {
  // V24a: in-scope variants
  {
    int n = 0;
    for (const Positive& pz : positives()) {
      MemSource s = make_base();
      pz.mut(&s);
      std::string why, swhy;
      bool busy = false;
      const bool sc = scope_admits(s, &why);
      const bool se = session_admits(s, true, &swhy, &busy);
      check(sc && se && !busy, std::string("V24a in-scope ") + pz.tag + " admitted by scope + release session (scope='" +
                                   why + "', session='" + swhy + "')");
      ++n;
    }
    std::printf("{\"v24_release_positives\":%d}\n", n);
  }
  // V24b: single-field negatives
  int n_neg = 0;
  for (const Negative& ng : negatives()) {
    MemSource s = make_base();
    ng.mut(&s);
    std::string why, swhy;
    bool busy = false;
    const bool sc = scope_admits(s, &why);
    const bool se = session_admits(s, true, &swhy, &busy);
    check(!sc && why.find(ng.why) != std::string::npos,
          std::string("V24b scope refuses ") + ng.tag + " with '" + ng.why + "' (why='" + why + "')");
    check(!se && !busy && swhy.find(ng.why) != std::string::npos,
          std::string("V24b release session refuses ") + ng.tag + " with '" + ng.why + "' (why='" + swhy + "')");
    // refusals carry the gpu-implemented label when the scope (not the loader) refused
    if (why.find("unstruct release scope") != std::string::npos) {
      check(why.find("gpu-implemented") != std::string::npos, std::string("V24b ") + ng.tag + " reason labelled");
    }
    // nothing left behind: the in-scope base is admitted right after the refusal
    {
      MemSource b = make_base();
      std::string bw;
      bool bb = false;
      check(session_admits(b, true, &bw, &bb), std::string("V24b base admitted after refused ") + ng.tag + ": " + bw);
    }
#if SWG_UNSTRUCT_SESSION_VALIDATION
    // validation twin: the gpu-implemented path is unchanged (only narrowing in release)
    setenv("SWG_ADMIT", "implemented", 1);
    std::string vwhy;
    bool vbusy = false;
    const bool va = session_admits(s, false, &vwhy, &vbusy);
    unsetenv("SWG_ADMIT");
    check(va == ng.val_admits, std::string("V24b validation path ") + (ng.val_admits ? "still admits " : "refuses ") +
                                   ng.tag + " (admitted=" + (va ? "1" : "0") + ", why='" + vwhy + "')");
#endif
    ++n_neg;
  }
  std::printf("{\"v24_release_negatives\":%d}\n", n_neg);

  // V24c: repeated create of one owner (the unstruct session rebuilds the case on every create, so the release state
  // scope runs on the COMPDA / AC2 of each create): admitted, released, poisoned -> refused, clean -> admitted again
  {
    struct Poison {
      const char* tag;
      Mut mut;
      const char* why;
      bool nonstat;  // base = nonstationary continuation step (NSTATC = 1, ICOND = 4, ITERMX = 2: AC1 is read)
    };
    const Poison poisons[] = {
        {"qb_nan", [](MemSource* s) { set_col(s, kJQB, 2, kNaN); }, "non-finite COMPDA(:,JQB)", false},
        {"ac2_inf", [](MemSource* s) { s->f32_data("AC2")[7] = kInf; }, "non-finite AC2", false},
        {"dep2_nan", [](MemSource* s) { set_col(s, kJDP2, 0, kNaN); }, "non-finite COMPDA(:,JDP2)", false},
        {"all_dry", [](MemSource* s) { fill_col(s, kJDP2, 0.01f); }, "no wet vertex", false},
        // critic v24 A1 (v24_uns_nstat_fullphys.0002.swgc: finite AC2, qNaN in AC1 at a wet vertex)
        {"ac1_nan_nonstat", [](MemSource* s) { s->f32_data("AC1")[kMdc * kMsc * 1 + 1] = kNaN; }, "non-finite AC1",
         true},
        {"ac1_inf_nonstat", [](MemSource* s) { s->f32_data("AC1")[kMdc * kMsc * 3 + 7] = kInf; }, "non-finite AC1",
         true},
    };
    int n = 0;
    for (const Poison& pz : poisons) {
      MemSource s = make_base();
      s.i32("ISURF", 1);
      if (pz.nonstat) {
        s.i32("NSTATC", 1); s.i32("NSTATM", 1); s.f64("RDTIM", 1.0 / 600.0); s.i32("ICOND", 4);
      }
      int owner = 0;
      std::string w1, w2, w3;
      bool b = false;
      const bool a1 = swg::UnstructSession::get().admit(&owner, s, &w1, &b, true);
      swg::UnstructSession::get().release(&owner);
      MemSource p = s;
      pz.mut(&p);
      const bool a2 = swg::UnstructSession::get().admit(&owner, p, &w2, &b, true);
      if (a2) swg::UnstructSession::get().release(&owner);
      const bool a3 = swg::UnstructSession::get().admit(&owner, s, &w3, &b, true);
      if (a3) swg::UnstructSession::get().release(&owner);
      check(a1 && !a2 && w2.find(pz.why) != std::string::npos && w2.find("gpu-implemented") != std::string::npos && a3,
            std::string("V24c repeated-create state scope ") + pz.tag + " (first='" + w1 + "', poisoned='" + w2 +
                "', clean='" + w3 + "')");
      ++n;
    }
    std::printf("{\"v24_release_warm_refusals\":%d}\n", n);
  }

#if !SWG_UNSTRUCT_SESSION_VALIDATION
  // V24d: release swg_create of the in-scope synthetic spec (gate first, then the release-scope unstruct slice)
  {
    setenv("SWG_FALLBACK", "none", 1);
    MemSource s = make_base();
    un::UnstructCase c;
    std::string err;
    check(un::load_unstruct_case(s, &c, &err), "V24d public load: " + err);
    un::UnstructState fr = un::make_initial_state(c);
    un::UnstructRunOpts ro;
    check(un::unstruct_solve_cpu(c, &fr, ro, nullptr, &err), "V24d public CPU solve: " + err);
    OwnedSpec sp;
    check(sp.build(s), "V24d spec");
    swg_handle* h = nullptr;
    const int32_t cr = swg_create(sp.spec, &h);
    const bool admitted = (cr == SWG_OK && h && swg_admitted(h) == 1);
    char rb[1024] = "";
    if (h) swg_reason(h, rb, sizeof rb);
    const std::string why = rb;
    if (admitted) {
      int32_t be = 0;
      int64_t ep = 0;
      const bool ok = swg_advance(h, SWG_UNTIL_SOLVE, &be) == SWG_OK && swg_sync(h, sp.spec, "*", SWG_TO_HOST, &ep) == SWG_OK;
      check(ok && swg::validated_cap() == swg::FeatureStatus::GpuValidated && bits_equal(sp.arr("AC2"), fr.ac2) &&
                bits_equal(sp.arr("COMPDA"), fr.compda),
            "V24d admitted release create solves bit-identically to the public unstruct_solve_cpu (why=" + why + ")");
    } else {
      check(cr == SWG_OK && why.find("is gpu-implemented") != std::string::npos,
            "V24d refused release create is refused at the feature gate (why=" + why + ")");
    }
    if (h) swg_destroy(h);
    std::printf("{\"v24_release_create\":\"%s\"}\n", admitted ? "admitted" : "refused_by_gate");
    unsetenv("SWG_FALLBACK");
  }
#endif
}

// ---------------------------------------------------------------------------------------------------- gate modes
int release_caps(const std::vector<std::string>& caps) {
  int bad = 0;
  for (const std::string& cp : caps) {
    std::string err, rwhy, why, swhy, terr;
    swg::Capsule cap;
    const bool loaded = cap.load(cp, &err);
    swg::CapsuleSource src(cap);
    un::UnstructCase c;
    const bool strict = loaded && un::load_unstruct_case(src, &c, &err);
    const bool rel = strict && un::unstruct_release_scope(c, &rwhy);
    int owner = 0;
    bool busy = false;
    const bool admitted = loaded && swg::UnstructSession::get().admit(&owner, src, &why, &busy, true);
    bool solved = false, equal = false;
    std::string backend;
    if (admitted) {
      swg::UnstructOutcome out;
      solved = swg::UnstructSession::get().solve(&owner, 1, &out);
      backend = out.backend;
      swhy = out.why;
      if (solved) {
        un::UnstructState fr = un::make_initial_state(c);
        un::UnstructRunOpts ro;
        std::string e2;
        if (un::unstruct_solve_cpu(c, &fr, ro, nullptr, &e2)) {
          std::vector<float> ac2(fr.ac2.size(), -1.f), compda(fr.compda.size(), -1.f);
          const bool handed = swg::UnstructSession::get().to_host(&owner, ac2.data(), compda.data(), &terr);
          equal = handed && bits_equal(ac2, fr.ac2) && bits_equal(compda, fr.compda);
        }
      }
      swg::UnstructSession::get().release(&owner);
    }
    if (!(rel && admitted && solved && equal)) ++bad;
    std::printf("{\"release_cap\":\"%s\",\"release_admissible\":%s,\"admitted\":%s,\"solved\":%s,\"backend\":\"%s\","
                "\"bits_equal_public_cpu\":%s,\"why\":\"%s\"}\n",
                cp.c_str(), rel ? "true" : "false", admitted ? "true" : "false", solved ? "true" : "false",
                backend.c_str(), equal ? "true" : "false",
                json_escape_min(rel ? (admitted ? swhy : why) : rwhy + err).c_str());
  }
  std::printf("v24_release_caps: caps=%zu bad=%d\n", caps.size(), bad);
  return bad == 0 ? 0 : 1;
}

int release_refuse_caps(const std::vector<std::string>& caps) {
  int bad = 0;
  for (const std::string& cp : caps) {
    std::string err, rwhy, why;
    swg::Capsule cap;
    const bool loaded = cap.load(cp, &err);
    swg::CapsuleSource src(cap);
    un::UnstructCase c;
    // the strict loader may itself refuse (load-level fail-closed option, e.g. WAVAGE > 0 / NUMOBS > 0): that refusal
    // is the release refusal too, reported as scope_why
    const bool strict = loaded && un::load_unstruct_case(src, &c, &err);
    const bool rel = strict && un::unstruct_release_scope(c, &rwhy);
    int owner = 0;
    bool busy = false;
    const bool admitted = loaded && swg::UnstructSession::get().admit(&owner, src, &why, &busy, true);
    if (admitted) swg::UnstructSession::get().release(&owner);
    if (!loaded || rel || admitted || busy) ++bad;
    std::printf("{\"release_refuse_cap\":\"%s\",\"capsule_loaded\":%s,\"strict_loaded\":%s,\"release_admissible\":%s,"
                "\"admitted\":%s,\"scope_why\":\"%s\",\"session_why\":\"%s\"}\n",
                cp.c_str(), loaded ? "true" : "false", strict ? "true" : "false", rel ? "true" : "false",
                admitted ? "true" : "false", json_escape_min(strict ? rwhy : err).c_str(),
                json_escape_min(why).c_str());
  }
  std::printf("v24_release_refuse_caps: caps=%zu bad=%d\n", caps.size(), bad);
  return bad == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------- poison mode
// EntrySource overlay on a real hosted capsule: replaced / erased entries on top of the unchanged capsule.
class OverlaySource final : public EntrySource {
 public:
  explicit OverlaySource(const EntrySource& base) : base_(base) {}
  const void* find(const std::string& name, EntryMeta* meta) const override {
    if (erased_.count(name)) return nullptr;
    auto it = over_.find(name);
    if (it != over_.end()) {
      if (meta) *meta = it->second.meta;
      return it->second.bytes.data();
    }
    return base_.find(name, meta);
  }
  void list_names(std::vector<std::string>* names) const override {
    std::vector<std::string> b;
    base_.list_names(&b);
    for (const std::string& n : b) {
      if (!erased_.count(n)) names->push_back(n);
    }
  }
  void erase(const std::string& n) { erased_[n] = 1; }
  // copy of the base entry (scalar or array) with element idx replaced; false when absent / not f32 / out of range
  bool set_f32(const std::string& n, uint64_t idx, float v) {
    EntryMeta m;
    const void* p = base_.find(n, &m);
    uint64_t cnt = 0, nb = 0;
    if (!p || m.dtype != SWG_F32 || !swg::entry_extent(m, &cnt, &nb, nullptr) || idx >= cnt) return false;
    MemSource::Item it;
    it.meta = m;
    it.bytes.assign(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + nb);
    std::memcpy(it.bytes.data() + idx * 4u, &v, 4);
    over_[n] = std::move(it);
    return true;
  }

 private:
  const EntrySource& base_;
  std::map<std::string, MemSource::Item> over_;
  std::map<std::string, int> erased_;
};

// Critic v24 A1 / A2 vectors replayed on every real in-scope hosted capsule: the clean capsule is admitted (release
// scope + release session), each single poison is refused by both with its pre-registered reason, and nothing aborts
// (the loader guards precede every float->int cast and FAC4WW).
int release_poison_caps(const std::vector<std::string>& caps) {
  int bad = 0, probes = 0, ac1_probes = 0;
  struct Probe {
    const char* tag;
    const char* why;
    std::function<bool(OverlaySource*, const un::UnstructCase&)> apply;  // false = not applicable to this capsule
  };
  const std::vector<Probe> probes_def = {
      {"ac1_nan_wet_vertex", "non-finite AC1",
       [](OverlaySource* o, const un::UnstructCase& c) {
         if (!(c.p.nstatc == 1 && c.p.itermx > 1)) return false;
         for (int32_t v = 0; v < c.p.nverts; ++v) {
           if (c.active[static_cast<size_t>(v)] && c.vbc[static_cast<size_t>(v)] == 0) {
             return o->set_f32("AC1", static_cast<uint64_t>(v) * static_cast<uint64_t>(c.p.nb) +
                                          static_cast<uint64_t>(c.p.nb / 2), kNaN);
           }
         }
         return false;
       }},
      {"pwind31_nan", "PWIND(31)", [](OverlaySource* o, const un::UnstructCase&) { return o->set_f32("PWIND", 30, kNaN); }},
      {"pnums20_nan", "PNUMS(20)", [](OverlaySource* o, const un::UnstructCase&) { return o->set_f32("PNUMS", 19, kNaN); }},
      {"pnums21_nan", "PNUMS(21)", [](OverlaySource* o, const un::UnstructCase&) { return o->set_f32("PNUMS", 20, kNaN); }},
      {"pbot3_nan", "PBOT(3)", [](OverlaySource* o, const un::UnstructCase&) { return o->set_f32("PBOT", 2, kNaN); }},
      {"psurf1_nan", "PSURF(1)", [](OverlaySource* o, const un::UnstructCase&) { return o->set_f32("PSURF", 0, kNaN); }},
      {"pwcap1_nan", "PWCAP(1)", [](OverlaySource* o, const un::UnstructCase&) { return o->set_f32("PWCAP", 0, kNaN); }},
      {"ptriad10_nan", "PTRIAD(10)", [](OverlaySource* o, const un::UnstructCase&) { return o->set_f32("PTRIAD", 9, kNaN); }},
      {"pquad1_nan", "PQUAD(1)", [](OverlaySource* o, const un::UnstructCase&) { return o->set_f32("PQUAD", 0, kNaN); }},
      {"pquad1_half", "PQUAD(1)",
       [](OverlaySource* o, const un::UnstructCase& c) { return c.p.iquad > 0 && o->set_f32("PQUAD", 0, 0.5f); }},
      {"spcsig1_nan", "SPCSIG", [](OverlaySource* o, const un::UnstructCase&) { return o->set_f32("SPCSIG", 0, kNaN); }},
      {"depmin_negative", "DEPMIN", [](OverlaySource* o, const un::UnstructCase&) { return o->set_f32("DEPMIN", 0, -1.f); }},
      {"grav_zero", "GRAV", [](OverlaySource* o, const un::UnstructCase&) { return o->set_f32("GRAV", 0, 0.f); }},
      {"ddir_zero", "DDIR", [](OverlaySource* o, const un::UnstructCase&) { return o->set_f32("DDIR", 0, 0.f); }},
      {"yoffs_missing", "YOFFS", [](OverlaySource* o, const un::UnstructCase&) { o->erase("YOFFS"); return true; }},
      {"cdcap_missing", "CDCAP", [](OverlaySource* o, const un::UnstructCase&) { o->erase("CDCAP"); return true; }},
  };
  for (const std::string& cp : caps) {
    std::string err, rwhy, why;
    swg::Capsule cap;
    const bool loaded = cap.load(cp, &err);
    swg::CapsuleSource src(cap);
    un::UnstructCase c;
    const bool base_rel = loaded && un::unstruct_release_admissible(src, &c, &rwhy);
    int owner = 0;
    bool busy = false;
    const bool base_adm = loaded && swg::UnstructSession::get().admit(&owner, src, &why, &busy, true);
    if (base_adm) swg::UnstructSession::get().release(&owner);
    if (!base_rel || !base_adm) {
      ++bad;
      std::printf("{\"poison_cap\":\"%s\",\"probe\":\"clean\",\"release_admissible\":%s,\"admitted\":%s,"
                  "\"scope_why\":\"%s\",\"session_why\":\"%s\",\"why_ok\":false}\n",
                  cp.c_str(), base_rel ? "true" : "false", base_adm ? "true" : "false",
                  json_escape_min(rwhy + err).c_str(), json_escape_min(why).c_str());
      continue;
    }
    for (const Probe& pr : probes_def) {
      OverlaySource o(src);
      if (!pr.apply(&o, c)) continue;
      std::string pw, sw;
      un::UnstructCase pc;
      const bool rel = un::unstruct_release_admissible(o, &pc, &pw);
      int ow = 0;
      bool b2 = false;
      const bool adm = swg::UnstructSession::get().admit(&ow, o, &sw, &b2, true);
      if (adm) swg::UnstructSession::get().release(&ow);
      const bool why_ok = pw.find(pr.why) != std::string::npos && sw.find(pr.why) != std::string::npos;
      if (rel || adm || b2 || !why_ok) ++bad;
      ++probes;
      if (std::strncmp(pr.tag, "ac1_", 4) == 0) ++ac1_probes;
      std::printf("{\"poison_cap\":\"%s\",\"probe\":\"%s\",\"release_admissible\":%s,\"admitted\":%s,"
                  "\"scope_why\":\"%s\",\"session_why\":\"%s\",\"why_ok\":%s}\n",
                  cp.c_str(), pr.tag, rel ? "true" : "false", adm ? "true" : "false", json_escape_min(pw).c_str(),
                  json_escape_min(sw).c_str(), why_ok ? "true" : "false");
    }
  }
  std::printf("v24_release_poison_caps: caps=%zu probes=%d ac1_probes=%d bad=%d\n", caps.size(), probes, ac1_probes,
              bad);
  return bad == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> rel_caps, refuse_caps, poison_caps;
  std::vector<std::string>* cur = nullptr;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--release-caps") {
      cur = &rel_caps;
    } else if (a == "--release-refuse-caps") {
      cur = &refuse_caps;
    } else if (a == "--release-poison-caps") {
      cur = &poison_caps;
    } else if (cur && a.rfind("--", 0) != 0) {
      cur->push_back(a);
    } else {
      std::fprintf(stderr,
                   "usage: %s [--release-caps <hosted.swgc> ...] [--release-refuse-caps <hosted.swgc> ...] "
                   "[--release-poison-caps <hosted.swgc> ...]\n",
                   argv[0]);
      return 2;
    }
  }
  // the release scope is a pure function of the case: never let the caller's environment widen it
  unsetenv("SWG_ADMIT");
  if (!rel_caps.empty() || !refuse_caps.empty() || !poison_caps.empty()) {
    int rc = 0;
    if (!rel_caps.empty()) rc |= release_caps(rel_caps);
    if (!refuse_caps.empty()) rc |= release_refuse_caps(refuse_caps);
    if (!poison_caps.empty()) rc |= release_poison_caps(poison_caps);
    return rc;
  }
  run_matrix();
  std::printf("test_unstruct_session%s: checks=%d fails=%d validated_cap=%s\n",
              SWG_UNSTRUCT_SESSION_VALIDATION ? "" : "_release", g_checks, g_fails,
              swg::feature_status_name(swg::validated_cap()));
  return g_fails == 0 ? 0 : 1;
}
