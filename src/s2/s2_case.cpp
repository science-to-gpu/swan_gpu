// Stage-2 Full-SWAN Structured Executor — host capsule loader, fail-closed admission gate,
// conflict-checked 4-sweep DAG builder, host table builder, and structured HOTFILE reader
// (lane stage2-s2-structured, M-S2W1; compiled with -ffp-contract=off).
#include "s2/s2_case.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

#include "abi/swg.h"
#include "phys/qcm/qcm_fft.h"
#include "point/nl_tables.h"
#include "point/tcase.h"
#include "s2/s2_geom.h"
#include "sched/dag.h"
#include "sched/sched.h"

namespace swg {
namespace s2 {
namespace {

struct S2Reader {
  const EntrySource& src;
  std::string* err;
  bool ok = true;

  bool fail(const std::string& m) {
    if (ok && err) *err = "s2: " + m;
    ok = false;
    return false;
  }

  bool geti(const char* name, int32_t* v, bool required = true) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p || !entry_extent(m, &count, &bytes, nullptr) || count != 1 ||
        (m.dtype != SWG_I32 && m.dtype != SWG_LOGICAL)) {
      if (required) fail(std::string("missing integer/logical ") + name);
      return false;
    }
    std::memcpy(v, p, 4);
    return true;
  }

  bool getf(const char* name, float* v, bool required = true) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p || !entry_extent(m, &count, &bytes, nullptr) || count != 1 || m.dtype != SWG_F32) {
      if (required) fail(std::string("missing f32 ") + name);
      return false;
    }
    std::memcpy(v, p, 4);
    if (!std::isfinite(*v)) return fail(std::string("non-finite f32 ") + name);
    return true;
  }

  bool getd(const char* name, double* v, bool required = true) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p || !entry_extent(m, &count, &bytes, nullptr) || count != 1 || m.dtype != SWG_F64) {
      if (required) fail(std::string("missing f64 ") + name);
      return false;
    }
    std::memcpy(v, p, 8);
    if (!std::isfinite(*v)) return fail(std::string("non-finite f64 ") + name);
    return true;
  }

  const float* arr_f32(const char* name, int32_t rank, const int64_t* expect_shape,
                       uint64_t* out_cnt = nullptr, bool required = true) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p || !entry_extent(m, &count, &bytes, nullptr) || m.dtype != SWG_F32 || m.rank != rank) {
      if (required) fail(std::string("missing or malformed f32 array ") + name);
      return nullptr;
    }
    for (int32_t r = 0; r < rank; ++r) {
      if (expect_shape && expect_shape[r] >= 0 && m.shape[r] != expect_shape[r]) {
        if (required) fail(std::string("unexpected shape on ") + name);
        return nullptr;
      }
    }
    if (out_cnt) *out_cnt = count;
    return static_cast<const float*>(p);
  }

  const int32_t* arr_i32(const char* name, int32_t rank, const int64_t* expect_shape,
                         uint64_t* out_cnt = nullptr, bool required = true) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p || !entry_extent(m, &count, &bytes, nullptr) || m.dtype != SWG_I32 || m.rank != rank) {
      if (required) fail(std::string("missing or malformed i32 array ") + name);
      return nullptr;
    }
    for (int32_t r = 0; r < rank; ++r) {
      if (expect_shape && expect_shape[r] >= 0 && m.shape[r] != expect_shape[r]) {
        if (required) fail(std::string("unexpected shape on ") + name);
        return nullptr;
      }
    }
    if (out_cnt) *out_cnt = count;
    return static_cast<const int32_t*>(p);
  }

  int32_t get_col0(const char* name, int32_t mcmvar, bool required = false) {
    int32_t v = 0;
    if (!geti(name, &v, required)) return -1;
    if (v < 1 || v > mcmvar) {
      fail(std::string("column index ") + name + " out of [1, MCMVAR]");
      return -1;
    }
    return v - 1;
  }

  void copy_f32_arr(const char* name, float* dst, int32_t cap, int32_t min_len, bool required = true) {
    uint64_t cnt = 0;
    const float* ptr = arr_f32(name, 1, nullptr, &cnt, required);
    if (!ptr) return;
    if (cnt < static_cast<uint64_t>(min_len)) {
      fail(std::string("short f32 array ") + name + " (got " + std::to_string(cnt) +
           ", need >= " + std::to_string(min_len) + ")");
      return;
    }
    const uint64_t n = (cnt < static_cast<uint64_t>(cap)) ? cnt : static_cast<uint64_t>(cap);
    for (uint64_t i = 0; i < n; ++i) {
      if (!std::isfinite(ptr[i])) {
        fail(std::string("non-finite entry in f32 array ") + name);
        return;
      }
      dst[i] = ptr[i];
    }
  }
};

struct FortranRecFile {
  std::FILE* f = nullptr;
  ~FortranRecFile() {
    if (f) std::fclose(f);
  }
  bool rec(std::vector<uint8_t>* out, std::string* err) {
    uint32_t n0 = 0, n1 = 0;
    if (std::fread(&n0, 4, 1, f) != 1) {
      if (err) *err = "hotfile: unexpected EOF reading record header";
      return false;
    }
    if (n0 > (1u << 29)) {
      if (err) *err = "hotfile: record exceeds 512 MiB";
      return false;
    }
    out->resize(n0);
    if (n0 > 0 && std::fread(out->data(), 1, n0, f) != n0) {
      if (err) *err = "hotfile: truncated record payload";
      return false;
    }
    if (std::fread(&n1, 4, 1, f) != 1 || n1 != n0) {
      if (err) *err = "hotfile: record trailer mismatch";
      return false;
    }
    return true;
  }
  bool i32s(int32_t* dst, size_t n, std::string* err) {
    std::vector<uint8_t> r;
    if (!rec(&r, err)) return false;
    if (r.size() != n * 4u) {
      if (err) *err = "hotfile: unexpected i32 record byte count";
      return false;
    }
    std::memcpy(dst, r.data(), n * 4u);
    return true;
  }
};

// =================================================================================================
// Overflow-safe size_t arithmetic and padding-free, NaN/-0.0-safe bit-exact comparators
// =================================================================================================
bool mul_size_checked(size_t a, size_t b, size_t* out) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
  *out = a * b;
  return true;
}

bool mul3_size_checked(size_t a, size_t b, size_t c, size_t* out) {
  size_t ab = 0u;
  return mul_size_checked(a, b, &ab) && mul_size_checked(ab, c, out);
}

bool mul4_size_checked(size_t a, size_t b, size_t c, size_t d, size_t* out) {
  size_t abc = 0u;
  return mul3_size_checked(a, b, c, &abc) && mul_size_checked(abc, d, out);
}

bool all_finite_arr(const real* a, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i])) return false;
  }
  return true;
}

bool all_bounded_arr(const real* a, size_t n, real lim) {
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i]) || std::fabs(a[i]) > lim) return false;
  }
  return true;
}

bool bit_eq_f32(float a, float b) {
  uint32_t ua = 0u, ub = 0u;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

bool bit_eq_f64(double a, double b) {
  uint64_t ua = 0u, ub = 0u;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

bool bit_eq_arr_f32(const real* a, const real* b, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (!bit_eq_f32(a[i], b[i])) return false;
  }
  return true;
}

bool bit_eq_vec_f32(const std::vector<real>& a, const std::vector<real>& b) {
  return a.size() == b.size() && bit_eq_arr_f32(a.data(), b.data(), a.size());
}

bool bit_eq_vec_f64(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!bit_eq_f64(a[i], b[i])) return false;
  }
  return true;
}

bool bit_eq_wind_ext(const phys::WindExtConst& a, const phys::WindExtConst& b) {
  return a.iwind == b.iwind && a.iwcap == b.iwcap && a.igen == b.igen &&
         bit_eq_f32(a.pi, b.pi) && bit_eq_f32(a.pi2, b.pi2) && bit_eq_f32(a.grav, b.grav) &&
         bit_eq_f32(a.ddir, b.ddir) && bit_eq_f32(a.xis, b.xis) && bit_eq_f32(a.frinth, b.frinth) &&
         bit_eq_f32(a.frintf, b.frintf) && bit_eq_f32(a.pwtail6, b.pwtail6) &&
         bit_eq_f32(a.icewind, b.icewind) && bit_eq_f32(a.pwind1, b.pwind1) &&
         bit_eq_f32(a.pwind2, b.pwind2) && bit_eq_f32(a.pwind3, b.pwind3) &&
         bit_eq_f32(a.pwind4, b.pwind4) && bit_eq_f32(a.pwind5, b.pwind5) &&
         bit_eq_f32(a.pwind6, b.pwind6) && bit_eq_f32(a.pwind9, b.pwind9) &&
         bit_eq_f32(a.pwind10, b.pwind10) && bit_eq_f32(a.pwind11, b.pwind11) &&
         bit_eq_f32(a.pwind12, b.pwind12) && bit_eq_f32(a.pwind13, b.pwind13) &&
         bit_eq_f32(a.pwind14, b.pwind14) && bit_eq_f32(a.pwind15, b.pwind15) &&
         bit_eq_f32(a.pwind16, b.pwind16) && bit_eq_f32(a.pwind17, b.pwind17) &&
         bit_eq_f32(a.pwind31, b.pwind31) && a.mutant == b.mutant;
}

bool bit_eq_drag_ext(const phys::DragExtConst& a, const phys::DragExtConst& b) {
  return a.iwind == b.iwind && a.idrag == b.idrag && bit_eq_f32(a.pi, b.pi) &&
         bit_eq_f32(a.grav, b.grav) && bit_eq_f32(a.ddir, b.ddir) && bit_eq_f32(a.frintf, b.frintf) &&
         bit_eq_f32(a.cdcap, b.cdcap) && bit_eq_f32(a.uscap, b.uscap) && bit_eq_f32(a.cdfac, b.cdfac) &&
         bit_eq_f32(a.pwind12, b.pwind12) && bit_eq_f32(a.pwind13, b.pwind13) && a.mutant == b.mutant;
}

bool bit_eq_st6_synced(const phys::St6Const& a, const phys::St6Const& b) {
  return bit_eq_f32(a.pi, b.pi) && bit_eq_f32(a.grav, b.grav) && bit_eq_f32(a.ddir, b.ddir) &&
         bit_eq_f32(a.frintf, b.frintf) && bit_eq_f32(a.rhoa, b.rhoa) && bit_eq_f32(a.rhow, b.rhow) &&
         bit_eq_f32(a.rhoaw, b.rhoaw) && bit_eq_f32(a.pwind31, b.pwind31) &&
         bit_eq_f32(a.icewind, b.icewind);
}

bool bit_eq_wcap_ext(const phys::WcapExtConst& a, const phys::WcapExtConst& b) {
  return a.iwcap == b.iwcap && a.icur == b.icur && a.iwccur == b.iwccur &&
         bit_eq_f32(a.pi2, b.pi2) && bit_eq_f32(a.grav, b.grav) && bit_eq_f32(a.ddir, b.ddir) &&
         bit_eq_f32(a.pwcap1, b.pwcap1) && bit_eq_f32(a.pwcap2, b.pwcap2) &&
         bit_eq_f32(a.pwcap3, b.pwcap3) && bit_eq_f32(a.pwcap4, b.pwcap4) &&
         bit_eq_f32(a.pwcap9, b.pwcap9) && bit_eq_f32(a.pwcap10, b.pwcap10) &&
         bit_eq_f32(a.pwcap11, b.pwcap11) && bit_eq_f32(a.pwcap12, b.pwcap12) &&
         bit_eq_f32(a.pwcap14, b.pwcap14) && a.mutant == b.mutant;
}

bool bit_eq_wcap_ext2(const phys::WcapExt2Const& a, const phys::WcapExt2Const& b) {
  return a.iwcap == b.iwcap && bit_eq_f32(a.pi, b.pi) && bit_eq_f32(a.grav, b.grav) &&
         bit_eq_f32(a.pwcap1, b.pwcap1) && bit_eq_f32(a.pwcap2, b.pwcap2) &&
         bit_eq_f32(a.pwcap5, b.pwcap5) && bit_eq_f32(a.pwcap6, b.pwcap6) &&
         bit_eq_f32(a.pwcap7, b.pwcap7) && bit_eq_f32(a.pwcap8, b.pwcap8) &&
         bit_eq_f32(a.pwcap9, b.pwcap9) && bit_eq_f32(a.pwcap10, b.pwcap10) &&
         bit_eq_f32(a.pwcap11, b.pwcap11) && a.mutant == b.mutant;
}

bool bit_eq_surf_ext(const phys::SurfExtConst& a, const phys::SurfExtConst& b) {
  return a.isurf == b.isurf && a.idisrf == b.idisrf && a.ifrsrf == b.ifrsrf && a.igen == b.igen &&
         bit_eq_f32(a.pi, b.pi) && bit_eq_f32(a.ddir, b.ddir) && bit_eq_f32(a.psurf1, b.psurf1) &&
         bit_eq_f32(a.psurf2, b.psurf2) && bit_eq_f32(a.psurf4, b.psurf4) &&
         bit_eq_f32(a.psurf5, b.psurf5) && bit_eq_f32(a.psurf6, b.psurf6) &&
         bit_eq_f32(a.psurf7, b.psurf7) && bit_eq_f32(a.psurf8, b.psurf8) &&
         bit_eq_f32(a.psurf15, b.psurf15) && a.mutant == b.mutant;
}

bool bit_eq_surf_ext2(const phys::SurfExt2Const& a, const phys::SurfExt2Const& b) {
  return a.isurf == b.isurf && a.idisrf == b.idisrf && a.ifrsrf == b.ifrsrf && a.igen == b.igen &&
         bit_eq_f32(a.pi, b.pi) && bit_eq_f32(a.pi2, b.pi2) && bit_eq_f32(a.ddir, b.ddir) &&
         bit_eq_f32(a.frintf, b.frintf) && bit_eq_f32(a.pwtail1, b.pwtail1) &&
         bit_eq_f32(a.psurf1, b.psurf1) && bit_eq_f32(a.psurf2, b.psurf2) &&
         bit_eq_f32(a.psurf4, b.psurf4) && bit_eq_f32(a.psurf5, b.psurf5) &&
         bit_eq_f32(a.psurf15, b.psurf15) && bit_eq_f32(a.psurf16, b.psurf16) &&
         bit_eq_f32(a.psurf17, b.psurf17) && bit_eq_f32(a.psurf18, b.psurf18) && a.mutant == b.mutant;
}

bool bit_eq_sbot_ext(const phys::SbotExtConst& a, const phys::SbotExtConst& b) {
  return a.ibot == b.ibot && bit_eq_f32(a.pi, b.pi) && bit_eq_f32(a.grav, b.grav) &&
         bit_eq_f32(a.pbot6, b.pbot6) && bit_eq_f32(a.pbot7, b.pbot7) &&
         bit_eq_f32(a.pbot8, b.pbot8) && bit_eq_f32(a.pbot9, b.pbot9) && a.mutant == b.mutant;
}

bool bit_eq_biph_ext(const phys::BiphaseExtConst& a, const phys::BiphaseExtConst& b) {
  return a.ibiph == b.ibiph && bit_eq_f32(a.pi, b.pi) && bit_eq_f32(a.pi2, b.pi2) &&
         bit_eq_f32(a.grav, b.grav) && bit_eq_f32(a.ddir, b.ddir) &&
         bit_eq_f32(a.ptriad4, b.ptriad4) && bit_eq_f32(a.ptriad9, b.ptriad9) && a.mutant == b.mutant;
}

bool bit_eq_diffrac(const phys::DiffracParams& a, const phys::DiffracParams& b) {
  return a.idiffr == b.idiffr && bit_eq_f32(a.smpar, b.smpar) && bit_eq_f32(a.smnum, b.smnum) &&
         bit_eq_f32(a.cgmod, b.cgmod) && a.optg == b.optg && a.kspher == b.kspher &&
         a.numobs == b.numobs && bit_eq_f32(a.dx, b.dx) && bit_eq_f32(a.dy, b.dy) &&
         bit_eq_f32(a.cospc, b.cospc) && bit_eq_f32(a.sinpc, b.sinpc) &&
         bit_eq_f32(a.depmin, b.depmin) && bit_eq_f32(a.grav, b.grav) &&
         bit_eq_f32(a.degrad, b.degrad) && bit_eq_f32(a.lendeg, b.lendeg) &&
         bit_eq_f32(a.yoffs, b.yoffs) && bit_eq_f32(a.ddir, b.ddir) &&
         bit_eq_f32(a.frintf, b.frintf) && bit_eq_f32(a.frinth, b.frinth) &&
         bit_eq_f32(a.pwtail1, b.pwtail1);
}

bool bit_eq_snl2(const Snl2Const& a, const Snl2Const& b) {
  return a.idp == b.idp && a.idp1 == b.idp1 && a.idm == b.idm && a.idm1 == b.idm1 &&
         a.isp == b.isp && a.isp1 == b.isp1 && a.ism == b.ism && a.ism1 == b.ism1 &&
         a.islow == b.islow && a.ishgh == b.ishgh && a.isclw == b.isclw && a.ischg == b.ischg &&
         a.msc4mi == b.msc4mi && a.msc4ma == b.msc4ma && a.mdc4mi == b.mdc4mi && a.mdc4ma == b.mdc4ma &&
         a.mscmax == b.mscmax && a.mdcmax == b.mdcmax &&
         bit_eq_arr_f32(a.awg, b.awg, 8u) &&
         bit_eq_f32(a.snlc1, b.snlc1) && bit_eq_f32(a.dal1, b.dal1) &&
         bit_eq_f32(a.dal2, b.dal2) && bit_eq_f32(a.dal3, b.dal3) &&
         bit_eq_f32(a.fachfr, b.fachfr) && bit_eq_f32(a.pquad2, b.pquad2) &&
         bit_eq_f32(a.snlcs1, b.snlcs1) && bit_eq_f32(a.snlcs2, b.snlcs2) &&
         bit_eq_f32(a.snlcs3, b.snlcs3) && bit_eq_f32(a.jacobi, b.jacobi) &&
         a.mutant == b.mutant;
}

bool bit_eq_dia_ext(const phys::DiaExtConst& a, const phys::DiaExtConst& b) {
  return a.idp == b.idp && a.idp1 == b.idp1 && a.idm == b.idm && a.idm1 == b.idm1 &&
         a.isp == b.isp && a.isp1 == b.isp1 && a.ism == b.ism && a.ism1 == b.ism1 &&
         a.islow == b.islow && a.ishgh == b.ishgh && a.isclw == b.isclw && a.ischg == b.ischg &&
         a.msc4mi == b.msc4mi && a.msc4ma == b.msc4ma && a.mdc4mi == b.mdc4mi && a.mdc4ma == b.mdc4ma &&
         bit_eq_arr_f32(a.awg, b.awg, 8u) && bit_eq_arr_f32(a.swg, b.swg, 8u) &&
         bit_eq_f32(a.snlc1, b.snlc1) && bit_eq_f32(a.dal1, b.dal1) &&
         bit_eq_f32(a.dal2, b.dal2) && bit_eq_f32(a.dal3, b.dal3) &&
         bit_eq_f32(a.fachfr, b.fachfr) && bit_eq_f32(a.pquad2, b.pquad2) &&
         bit_eq_f32(a.snlcs1, b.snlcs1) && bit_eq_f32(a.snlcs2, b.snlcs2) &&
         bit_eq_f32(a.snlcs3, b.snlcs3) && bit_eq_f32(a.pi, b.pi) &&
         bit_eq_f32(a.jacobi, b.jacobi) && bit_eq_f32(a.pi3, b.pi3) && a.mutant == b.mutant;
}

bool bit_eq_triad_common(const TriadConst& a, const TriadConst& b) {
  return bit_eq_arr_f32(a.ptriad, b.ptriad, 10u) && bit_eq_f32(a.pi, b.pi) &&
         bit_eq_f32(a.grav, b.grav) && bit_eq_f32(a.ddir, b.ddir) &&
         bit_eq_f32(a.frintf, b.frintf) && a.fulcir == b.fulcir;
}

bool bit_eq_triad_full(const TriadConst& a, const TriadConst& b) {
  return a.itriad == b.itriad && bit_eq_triad_common(a, b) &&
         a.isp[0] == b.isp[0] && a.isp[1] == b.isp[1] &&
         a.isp1[0] == b.isp1[0] && a.isp1[1] == b.isp1[1] &&
         bit_eq_arr_f32(a.wisp, b.wisp, 2u) && bit_eq_arr_f32(a.wisp1, b.wisp1, 2u) &&
         a.ism[0] == b.ism[0] && a.ism[1] == b.ism[1] && a.ism[2] == b.ism[2] &&
         a.ism1[0] == b.ism1[0] && a.ism1[1] == b.ism1[1] && a.ism1[2] == b.ism1[2] &&
         bit_eq_arr_f32(a.wism, b.wism, 3u) && bit_eq_arr_f32(a.wism1, b.wism1, 3u) &&
         a.idw == b.idw && a.lta_rows == b.lta_rows && a.msc4d == b.msc4d && a.mutant == b.mutant;
}

bool bit_eq_spb(const phys::SpbConst& a, const phys::SpbConst& b) {
  return a.itriad == b.itriad && a.itrf == b.itrf &&
         bit_eq_f32(a.ptriad1, b.ptriad1) && bit_eq_f32(a.ptriad4, b.ptriad4) &&
         bit_eq_f32(a.ptriad5, b.ptriad5) && bit_eq_f32(a.ptriad6, b.ptriad6) &&
         bit_eq_f32(a.ptriad7, b.ptriad7) && bit_eq_f32(a.ptriad8, b.ptriad8) &&
         bit_eq_f32(a.pi, b.pi) && bit_eq_f32(a.pi2, b.pi2) && bit_eq_f32(a.grav, b.grav) &&
         bit_eq_f32(a.ddir, b.ddir) && bit_eq_f32(a.frintf, b.frintf) &&
         bit_eq_f32(a.depmin, b.depmin) && a.idw == b.idw && a.fulcir == b.fulcir &&
         a.mutant == b.mutant;
}

bool bit_eq_lta11(const phys::Lta11Const& a, const phys::Lta11Const& b) {
  return a.itriad == b.itriad && a.itrf == b.itrf &&
         bit_eq_f32(a.ptriad1, b.ptriad1) && bit_eq_f32(a.ptriad2, b.ptriad2) &&
         bit_eq_f32(a.ptriad5, b.ptriad5) && bit_eq_f32(a.pi, b.pi) && bit_eq_f32(a.grav, b.grav) &&
         bit_eq_f32(a.ddir, b.ddir) && bit_eq_f32(a.depmin, b.depmin) &&
         a.isp2 == b.isp2 && a.isp1_2 == b.isp1_2 &&
         bit_eq_f32(a.wisp2, b.wisp2) && bit_eq_f32(a.wisp1_2, b.wisp1_2) &&
         a.ism21 == b.ism21 && a.ism1_21 == b.ism1_21 &&
         bit_eq_f32(a.wism21, b.wism21) && bit_eq_f32(a.wism1_21, b.wism1_21) &&
         a.idw == b.idw && a.fulcir == b.fulcir && a.lta_rows == b.lta_rows && a.mutant == b.mutant;
}

bool bit_eq_dia4_comp(const phys::xnl::Dia4Comp& a, const phys::xnl::Dia4Comp& b) {
  return a.idp == b.idp && a.idp1 == b.idp1 && a.idm == b.idm && a.idm1 == b.idm1 &&
         a.isp == b.isp && a.isp1 == b.isp1 && a.ism == b.ism && a.ism1 == b.ism1 &&
         a.islow == b.islow && a.ishgh == b.ishgh && a.isclw == b.isclw && a.ischg == b.ischg &&
         a.idlow == b.idlow && a.idhgh == b.idhgh &&
         a.msc4mi == b.msc4mi && a.msc4ma == b.msc4ma && a.mdc4mi == b.mdc4mi && a.mdc4ma == b.mdc4ma &&
         a.idpp == b.idpp && a.idmm == b.idmm && a.ispp == b.ispp && a.ismm == b.ismm &&
         bit_eq_arr_f32(a.awg, b.awg, 8u) && bit_eq_arr_f32(a.swg, b.swg, 8u) &&
         bit_eq_f32(a.snlc1, b.snlc1) && bit_eq_f32(a.dal1, b.dal1) &&
         bit_eq_f32(a.dal2, b.dal2) && bit_eq_f32(a.dal3, b.dal3) &&
         bit_eq_f32(a.fachfr, b.fachfr) && bit_eq_f32(a.cnl4_1, b.cnl4_1) &&
         bit_eq_f32(a.cnl4_2, b.cnl4_2) && bit_eq_f32(a.pquad2, b.pquad2) &&
         bit_eq_f32(a.snlcs1, b.snlcs1) && bit_eq_f32(a.snlcs2, b.snlcs2) &&
         bit_eq_f32(a.snlcs3, b.snlcs3) && bit_eq_f32(a.pi, b.pi) &&
         bit_eq_f32(a.jacobi, b.jacobi) && a.af11_offset == b.af11_offset &&
         a.af11_len == b.af11_len && a.mutant == b.mutant;
}

bool bit_eq_xnl_cfg(const phys::xnl::XnlConfig& a, const phys::xnl::XnlConfig& b) {
  return a.iquad == b.iquad && a.iq_grid == b.iq_grid && a.iq_disp == b.iq_disp &&
         a.iq_cple == b.iq_cple && a.iq_geom == b.iq_geom && a.iq_dscale == b.iq_dscale &&
         a.iq_filt == b.iq_filt && a.iq_compact == b.iq_compact && a.iq_interp == b.iq_interp &&
         a.iq_locus == b.iq_locus && a.iq_mod == b.iq_mod && a.iq_sym == b.iq_sym &&
         a.iq_tail == b.iq_tail && a.iq_search == b.iq_search && a.iq_lump == b.iq_lump &&
         a.iq_gauleg == b.iq_gauleg && a.iq_nsimp == b.iq_nsimp && a.iq_qrule == b.iq_qrule &&
         a.id_facmax == b.id_facmax && a.nlocus0 == b.nlocus0 && a.klocus == b.klocus &&
         a.mlocus == b.mlocus &&
         bit_eq_f32(a.qf_krat, b.qf_krat) && bit_eq_f32(a.qf_dmax, b.qf_dmax) &&
         bit_eq_f32(a.qf_frac, b.qf_frac) && bit_eq_f32(a.ff_tail, b.ff_tail) &&
         bit_eq_f32(a.q_sector, b.q_sector) && bit_eq_f32(a.q_dstep, b.q_dstep) &&
         bit_eq_f32(a.q_mindepth, b.q_mindepth) && bit_eq_f32(a.q_maxdepth, b.q_maxdepth) &&
         bit_eq_f32(a.q_grav, b.q_grav) && bit_eq_f32(a.qf_tail, b.qf_tail) &&
         bit_eq_f32(a.q_dird1, b.q_dird1) && bit_eq_f32(a.q_dird2, b.q_dird2) &&
         bit_eq_f32(a.pi, b.pi) && bit_eq_f32(a.pih, b.pih) && bit_eq_f32(a.dera, b.dera) &&
         bit_eq_f32(a.rade, b.rade) && bit_eq_f32(a.sqrtg, b.sqrtg) && a.mutant == b.mutant;
}

bool bit_eq_xnl_spec_host(const phys::xnl::XnlSpectralHost& a, const phys::xnl::XnlSpectralHost& b) {
  const phys::xnl::XnlSpectralView& va = a.view;
  const phys::xnl::XnlSpectralView& vb = b.view;
  if (!(va.nkq == vb.nkq && va.naq == vb.naq && va.mkq == vb.mkq && va.maq == vb.maq &&
        va.klocus == vb.klocus && va.iaref == vb.iaref && va.iaq1 == vb.iaq1 && va.iaq2 == vb.iaq2 &&
        va.iag1 == vb.iag1 && va.iag2 == vb.iag2 && va.iamax == vb.iamax && va.ncirc == vb.ncirc &&
        bit_eq_f32(va.q_depth, vb.q_depth) && bit_eq_f32(va.fqmin, vb.fqmin) &&
        bit_eq_f32(va.fqmax, vb.fqmax) && bit_eq_f32(va.kqmin, vb.kqmin) &&
        bit_eq_f32(va.kqmax, vb.kqmax) && bit_eq_f32(va.q_ffac, vb.q_ffac) &&
        bit_eq_f32(va.q_kfac, vb.q_kfac) && bit_eq_f32(va.q_ang1, vb.q_ang1) &&
        bit_eq_f32(va.q_ang2, vb.q_ang2) && bit_eq_f32(va.q_deltad, vb.q_deltad) &&
        bit_eq_f32(va.q_delta, vb.q_delta) && bit_eq_f32(va.qk_tail, vb.qk_tail) &&
        bit_eq_f32(va.wk_max, vb.wk_max) && bit_eq_f32(va.sk_max, vb.sk_max))) {
    return false;
  }
  return bit_eq_vec_f32(a.q_f, b.q_f) && bit_eq_vec_f32(a.q_df, b.q_df) &&
         bit_eq_vec_f32(a.q_sig, b.q_sig) && bit_eq_vec_f32(a.q_dsig, b.q_dsig) &&
         bit_eq_vec_f32(a.q_k, b.q_k) && bit_eq_vec_f32(a.q_dk, b.q_dk) &&
         bit_eq_vec_f32(a.q_kpow, b.q_kpow) && bit_eq_vec_f32(a.q_cg, b.q_cg) &&
         bit_eq_vec_f32(a.q_xk, b.q_xk) && bit_eq_vec_f32(a.q_sk, b.q_sk) &&
         bit_eq_vec_f32(a.q_a, b.q_a) && bit_eq_vec_f32(a.q_ad, b.q_ad);
}

bool bit_eq_xnl_ring_plan(const phys::xnl::XnlRingPlanHost& a, const phys::xnl::XnlRingPlanHost& b) {
  if (!bit_eq_xnl_cfg(a.cfg, b.cfg) || a.mode != b.mode || a.nkq != b.nkq || a.naq != b.naq ||
      a.isig_tail != b.isig_tail || a.max_ring_classes != b.max_ring_classes ||
      a.plan_hash != b.plan_hash || a.compute_content_hash() != a.plan_hash) {
    return false;
  }
  if (!bit_eq_xnl_spec_host(a.base_spec_host, b.base_spec_host) ||
      !bit_eq_vec_f32(a.sigma_in_and_delta, b.sigma_in_and_delta) ||
      !bit_eq_vec_f32(a.sigma_in, b.sigma_in) || !bit_eq_vec_f32(a.angle_in, b.angle_in)) {
    return false;
  }
  if (a.tables.size() != b.tables.size() ||
      a.table_first_raw_depth_bits != b.table_first_raw_depth_bits ||
      a.rings.size() != b.rings.size() || a.classes.size() != b.classes.size() ||
      a.records.size() != b.records.size() || a.ibeta_tab != b.ibeta_tab ||
      a.row_ring_offset != b.row_ring_offset || a.key_to_table != b.key_to_table ||
      a.key_and_first_bits_to_table != b.key_and_first_bits_to_table) {
    return false;
  }
  for (size_t i = 0; i < a.tables.size(); ++i) {
    const auto& ma = a.tables[i];
    const auto& mb = b.tables[i];
    if (ma.bq_key != mb.bq_key || !bit_eq_f32(ma.s_depth, mb.s_depth) ||
        !bit_eq_f32(ma.first_raw_depth, mb.first_raw_depth) ||
        ma.n_records != mb.n_records || ma.n_classes != mb.n_classes || ma.n_rings != mb.n_rings ||
        ma.rec_base != mb.rec_base || ma.class_base != mb.class_base || ma.ring_base != mb.ring_base) {
      return false;
    }
  }
  for (size_t i = 0; i < a.rings.size(); ++i) {
    const auto& ra = a.rings[i];
    const auto& rb = b.rings[i];
    if (ra.ik1 != rb.ik1 || ra.ik3 != rb.ik3 || ra.class_offset != rb.class_offset ||
        ra.class_count != rb.class_count || ra.flags != rb.flags) {
      return false;
    }
  }
  for (size_t i = 0; i < a.classes.size(); ++i) {
    const auto& ca = a.classes[i];
    const auto& cb = b.classes[i];
    if (ca.ik1 != cb.ik1 || ca.ik3 != cb.ik3 || ca.s_delta_a != cb.s_delta_a ||
        ca.itrans != cb.itrans || ca.nloc != cb.nloc || ca.rec_offset != cb.rec_offset ||
        !bit_eq_f32(ca.z_sum_abs, cb.z_sum_abs)) {
      return false;
    }
  }
  for (size_t i = 0; i < a.records.size(); ++i) {
    const auto& xa = a.records[i];
    const auto& xb = b.records[i];
    if (xa.ik2 != xb.ik2 || xa.ia2 != xb.ia2 || xa.ik4 != xb.ik4 || xa.ia4 != xb.ia4 ||
        !bit_eq_f32(xa.w1k2, xb.w1k2) || !bit_eq_f32(xa.w2k2, xb.w2k2) ||
        !bit_eq_f32(xa.w3k2, xb.w3k2) || !bit_eq_f32(xa.w4k2, xb.w4k2) ||
        !bit_eq_f32(xa.w1k4, xb.w1k4) || !bit_eq_f32(xa.w2k4, xb.w2k4) ||
        !bit_eq_f32(xa.w3k4, xb.w3k4) || !bit_eq_f32(xa.w4k4, xb.w4k4) ||
        !bit_eq_f32(xa.zz, xb.zz) || !bit_eq_f32(xa.t2, xb.t2) || !bit_eq_f32(xa.t4, xb.t4)) {
      return false;
    }
  }
  return true;
}

bool bit_eq_xnl_table_host(const phys::xnl::XnlTableHost& a, const phys::xnl::XnlTableHost& b) {
  return a.mkq == b.mkq && a.maq == b.maq && a.klocus == b.klocus && a.bq_key == b.bq_key &&
         bit_eq_f32(a.s_depth, b.s_depth) &&
         a.quad_nloc == b.quad_nloc && a.quad_ik2 == b.quad_ik2 && a.quad_ia2 == b.quad_ia2 &&
         a.quad_ik4 == b.quad_ik4 && a.quad_ia4 == b.quad_ia4 &&
         bit_eq_vec_f32(a.quad_w1k2, b.quad_w1k2) && bit_eq_vec_f32(a.quad_w2k2, b.quad_w2k2) &&
         bit_eq_vec_f32(a.quad_w3k2, b.quad_w3k2) && bit_eq_vec_f32(a.quad_w4k2, b.quad_w4k2) &&
         bit_eq_vec_f32(a.quad_w1k4, b.quad_w1k4) && bit_eq_vec_f32(a.quad_w2k4, b.quad_w2k4) &&
         bit_eq_vec_f32(a.quad_w3k4, b.quad_w3k4) && bit_eq_vec_f32(a.quad_w4k4, b.quad_w4k4) &&
         bit_eq_vec_f32(a.quad_zz, b.quad_zz) && bit_eq_vec_f32(a.quad_t2, b.quad_t2) &&
         bit_eq_vec_f32(a.quad_t4, b.quad_t4);
}

bool bit_eq_xnl_sched_host(const phys::xnl::XnlPairScheduleHost& a,
                           const phys::xnl::XnlPairScheduleHost& b) {
  return a.n_pairs == b.n_pairs && a.n_bins == b.n_bins && a.n_updates == b.n_updates &&
         a.pair_ik1 == b.pair_ik1 && a.pair_ia1 == b.pair_ia1 &&
         a.pair_ik3 == b.pair_ik3 && a.pair_ia3 == b.pair_ia3 &&
         a.bin_offset == b.bin_offset && a.bin_upd_code == b.bin_upd_code;
}

bool bit_eq_xnl_db(const phys::xnl::XnlDatabase& a, const phys::xnl::XnlDatabase& b) {
  if (!bit_eq_xnl_cfg(a.cfg, b.cfg) || a.nkq != b.nkq || a.naq != b.naq ||
      !bit_eq_vec_f32(a.sigma, b.sigma)) {
    return false;
  }
  const size_t nt = b.tables.size();
  if (a.grid_specs.size() != nt || a.tables.size() != nt || a.schedules.size() != nt ||
      b.grid_specs.size() != nt || b.schedules.size() != nt) {
    return false;
  }
  for (size_t i = 0; i < nt; ++i) {
    if (!bit_eq_xnl_spec_host(a.grid_specs[i], b.grid_specs[i])) return false;
    if (!bit_eq_xnl_table_host(a.tables[i], b.tables[i])) return false;
    if (!bit_eq_xnl_sched_host(a.schedules[i], b.schedules[i])) return false;
  }
  return true;
}

bool bit_eq_fft2_plan(const phys::qcm::fft::Fft2Plan& a, const phys::qcm::fft::Fft2Plan& b) {
  return a.ldim == b.ldim && a.l == b.l && a.m == b.m &&
         a.ier_pre == b.ier_pre && a.ier_m == b.ier_m && a.ier_l == b.ier_l && a.iw == b.iw;
}

bool bit_eq_ingrid_meta(const phys::qcm::InGrid& a, const phys::qcm::InGrid& b) {
  return a.igtype == b.igtype && a.mxg == b.mxg && a.myg == b.myg &&
         bit_eq_f32(a.xpg, b.xpg) && bit_eq_f32(a.ypg, b.ypg) &&
         bit_eq_f32(a.cospg, b.cospg) && bit_eq_f32(a.sinpg, b.sinpg) &&
         bit_eq_f32(a.dxg, b.dxg) && bit_eq_f32(a.dyg, b.dyg) &&
         bit_eq_f32(a.excfld, b.excfld);
}

bool bit_eq_qcm_const(const phys::qcm::QcmConst& a, const phys::qcm::QcmConst& b) {
  return a.mdc == b.mdc && a.msc == b.msc && a.mxc == b.mxc && a.myc == b.myc &&
         bit_eq_f32(a.grav, b.grav) && bit_eq_f32(a.depmin, b.depmin) &&
         bit_eq_f32(a.frintf, b.frintf) && bit_eq_f32(a.ddir, b.ddir) && bit_eq_f32(a.pi, b.pi) &&
         a.propsl == b.propsl && a.optg == b.optg && a.igen == b.igen && a.iqcm == b.iqcm &&
         a.isurf == b.isurf && a.ifrsrf == b.ifrsrf && a.icur == b.icur && a.testfl == b.testfl &&
         a.mkxc == b.mkxc && a.mkyc == b.mkyc && a.ncoz == b.ncoz && a.mxd == b.mxd && a.myd == b.myd &&
         bit_eq_fft2_plan(a.plan_ft, b.plan_ft) && bit_eq_fft2_plan(a.plan_fd, b.plan_fd) &&
         bit_eq_ingrid_meta(a.g_depth, b.g_depth) && bit_eq_ingrid_meta(a.g_ux, b.g_ux) &&
         bit_eq_ingrid_meta(a.g_uy, b.g_uy) && bit_eq_ingrid_meta(a.g_wlev, b.g_wlev) &&
         bit_eq_f32(a.wlev, b.wlev) && a.varwlv == b.varwlv &&
         bit_eq_f32(a.cosvc, b.cosvc) && bit_eq_f32(a.sinvc, b.sinvc) &&
         bit_eq_f32(a.pnums18, b.pnums18) && bit_eq_f32(a.xpc, b.xpc) && bit_eq_f32(a.ypc, b.ypc) &&
         bit_eq_f32(a.cospc, b.cospc) && bit_eq_f32(a.sinpc, b.sinpc) &&
         bit_eq_f32(a.dx, b.dx) && bit_eq_f32(a.dy, b.dy) &&
         a.mxcgl == b.mxcgl && a.mycgl == b.mycgl && bit_eq_f32(a.psurf1, b.psurf1);
}

bool bit_eq_setup_const(const phys::setup::SetupConst& a, const phys::setup::SetupConst& b) {
  return a.mxc == b.mxc && a.myc == b.myc && a.mcgrd == b.mcgrd && a.mdc == b.mdc && a.msc == b.msc &&
         bit_eq_f32(a.depmin, b.depmin) && bit_eq_f32(a.grav, b.grav) &&
         bit_eq_f32(a.ddir, b.ddir) && bit_eq_f32(a.frintf, b.frintf) && a.oned == b.oned &&
         bit_eq_f32(a.cospc, b.cospc) && bit_eq_f32(a.sinpc, b.sinpc) && a.lsetup == b.lsetup &&
         bit_eq_f32(a.psetup2, b.psetup2) && bit_eq_f32(a.pnums23, b.pnums23) &&
         bit_eq_f32(a.pnums24, b.pnums24) && bit_eq_f32(a.pnums25, b.pnums25);
}

bool bit_eq_iem_const(const phys::srfb::IemConst& a, const phys::srfb::IemConst& b) {
  return a.mxc == b.mxc && a.myc == b.myc && a.mcgrd == b.mcgrd && a.mdc == b.mdc && a.msc == b.msc &&
         bit_eq_f32(a.depmin, b.depmin) && bit_eq_f32(a.dx, b.dx) && bit_eq_f32(a.grav, b.grav) &&
         bit_eq_f32(a.pi, b.pi) && bit_eq_f32(a.pi2, b.pi2) && bit_eq_f32(a.ddir, b.ddir) &&
         bit_eq_f32(a.frintf, b.frintf) && bit_eq_f32(a.rho, b.rho) && bit_eq_f32(a.gamma, b.gamma) &&
         bit_eq_f32(a.dfiem, b.dfiem) && bit_eq_f32(a.e_trsh, b.e_trsh) &&
         a.nmax == b.nmax && a.sflog == b.sflog;
}

// Strict InGrid validator shared by s2_attach_qcm AND s2_admissible.
// svalqi (qcm.h:219-261) requires mxg >= 2 (ib1 = mxg - 1 >= 1 -> arr[ib1 - 1] & arr[ib1] valid)
// and myg >= 1, finite positive dxg (and dyg when myg > 1), and exact overflow-free mxg * myg size.
bool validate_ingrid(const phys::qcm::InGrid& g, const std::vector<real>* vec, bool required,
                     const char* gname, std::string* err) {
  auto no = [&](const std::string& m) {
    if (err) *err = std::string("s2 fail-closed: QCM InGrid ") + gname + " " + m;
    return false;
  };
  const bool present = (g.mxg != 0 || g.myg != 0 || g.arr != nullptr || (vec != nullptr && !vec->empty()));
  if (!required && !present) return true;
  if (g.igtype != 1) return no("igtype != 1");
  if (g.mxg < 2 || g.myg < 1) return no("requires mxg >= 2 and myg >= 1 (svalqi bounds)");
  if (!std::isfinite(g.xpg) || !std::isfinite(g.ypg) ||
      !std::isfinite(g.cospg) || !std::isfinite(g.sinpg) || !std::isfinite(g.excfld)) {
    return no("non-finite origin/angle/excfld");
  }
  // SWAN sets COSPG/SINPG = COS/SIN(ALPINP) in [-1, 1]; bounding rotation <= 1 and
  // origins/coordinates <= 1e17 guarantees svalqi ixb/iyb can never evaluate inf - inf = NaN.
  constexpr real kMaxQcmCoord = real(1.0e17f);
  if (std::fabs(g.cospg) > real(1.0f) || std::fabs(g.sinpg) > real(1.0f)) {
    return no("cospg/sinpg magnitude exceeds 1.0 (must lie in [-1, 1])");
  }
  if (std::fabs(g.xpg) > kMaxQcmCoord || std::fabs(g.ypg) > kMaxQcmCoord) {
    return no("xpg/ypg coordinate magnitude exceeds 1e17");
  }
  if (!std::isfinite(g.dxg) || !(g.dxg > real(0.0f))) return no("non-finite or <= 0 dxg");
  if (g.myg > 1) {
    if (!std::isfinite(g.dyg) || !(g.dyg > real(0.0f))) return no("non-finite or <= 0 dyg");
  } else if (!std::isfinite(g.dyg)) {
    return no("non-finite dyg");
  }
  size_t need = 0u;
  if (!mul_size_checked(static_cast<size_t>(g.mxg), static_cast<size_t>(g.myg), &need)) {
    return no("mxg * myg size_t overflow");
  }
  if (need > (std::numeric_limits<size_t>::max() / sizeof(real))) {
    return no("mxg * myg byte size overflow");
  }
  if (vec != nullptr) {
    if (vec->size() != need) return no("backing vector size mismatch");
    if (!all_finite_arr(vec->data(), need)) return no("non-finite backing array entry");
  } else {
    if (g.arr == nullptr) return no("null arr pointer");
    if (!all_finite_arr(g.arr, need)) return no("non-finite arr entry");
  }
  return true;
}

bool validate_qcm_init_in_scat(const phys::qcm::QcmInitIn& qin, std::string* err) {
  auto no = [&](const std::string& m) {
    if (err) *err = "s2 fail-closed: QCM init_in " + m;
    return false;
  };
  if (!all_finite_arr(qin.pscat, 7u)) return no("non-finite pscat");
  if (!(qin.pscat[0] > real(0.0f)) || !(qin.pscat[1] > real(0.0f))) return no("pscat[0..1] <= 0");
  const bool auto_k = (qin.mkxc == -1 && qin.mkyc == -1);
  const bool man_k = (qin.mkxc >= 1 && qin.mkyc >= 1);
  if (!auto_k && !man_k) return no("invalid mkxc/mkyc (must be both -1 or both >= 1)");
  if (auto_k && !(qin.pscat[6] > real(0.0f))) return no("pscat[6] (rfac) <= 0");
  if ((qin.pscat[4] != real(0.0f) || qin.pscat[5] != real(0.0f)) &&
      (!(qin.pscat[4] > real(0.0f)) || !(qin.pscat[5] > real(0.0f)))) {
    return no("explicit kxlen/kylen must be both > 0");
  }
  return true;
}

bool s2_populate_derived_tables(S2Case* c, std::string* err);
bool s2_populate_qcm(S2Case* c, const phys::qcm::QcmInitIn& qin, const phys::qcm::InGrid& g_depth,
                     const phys::qcm::InGrid& g_ux, const phys::qcm::InGrid& g_uy,
                     const phys::qcm::InGrid& g_wlev, bool copy_ingrid_data, std::string* err);
bool s2_build_sweep_schedules(S2Case* c, std::string* err);

// Invariant-work witnesses (lane stage2-s2-session-glue, S2InvariantCounters in s2_case.h).
std::atomic<uint64_t> g_s2_rebuilds{0};
std::atomic<uint64_t> g_s2_admissions{0};

}  // namespace

S2InvariantCounters s2_invariant_counters() {
  S2InvariantCounters k;
  k.rebuilds = g_s2_rebuilds.load(std::memory_order_relaxed);
  k.admissions = g_s2_admissions.load(std::memory_order_relaxed);
  return k;
}

bool s2_admissible(const S2Case& c, std::string* err) {
  g_s2_admissions.fetch_add(1u, std::memory_order_relaxed);
  auto no = [&](const std::string& why) {
    if (err) *err = "s2 fail-closed: " + why;
    return false;
  };
  const S2Params& p = c.p;

  // ===============================================================================================
  // Phase 1: 100% overflow-free size_t raw-input validation BEFORE ANY allocation or multiplication
  // ===============================================================================================
  if (p.parll != 0) return no("PARLL != 0 (MPI unsupported; reference is serial SWAN 41.51)");
#if !defined(SWG_S2_MUTANTS) || !SWG_S2_MUTANTS
  if (p.mutant != 0) return no("mutant != 0 refused in release build (SWG_S2_MUTANTS=0)");
#endif
  if (p.optg != 1 && p.optg != 3) return no("OPTG not in {1, 3} (structured executor only)");
  if (p.nstatc != 0 && p.nstatc != 1) return no("NSTATC not in {0, 1}");
  if (p.nstatm != 0 && p.nstatm != 1) return no("NSTATM not in {0, 1}");
  if (p.nstatc == 1 && (!p.have_dt || !p.have_rdtim || !std::isfinite(p.dt) || !(p.dt > 0.0) ||
                        !std::isfinite(p.rdtim) || !(p.rdtim > 0.0))) {
    return no("NSTATC=1 requires authoritative finite DT > 0 and RDTIM > 0");
  }

  // Validate core grid/spectral/state dimensions FIRST against actual already-allocated raw vectors
  // using overflow-free size_t arithmetic (guarantees ZERO signed overflow or absurd allocation!).
  if (p.mxc < 1 || p.myc < 1 || p.mcgrd < 2) return no("invalid grid dimensions MXC/MYC/MCGRD");
  if (p.mdc < 1 || p.msc < 1) return no("invalid spectral dimensions MDC/MSC");
  if (p.mcmvar < 1) return no("invalid MCMVAR");
  if (p.micmax < 5) return no("invalid MICMAX");
  if (p.itermx < 1) return no("ITERMX < 1");

  const size_t mxc_u = static_cast<size_t>(p.mxc);
  const size_t myc_u = static_cast<size_t>(p.myc);
  const size_t mc_u = static_cast<size_t>(p.mcgrd);
  const size_t mdc_u = static_cast<size_t>(p.mdc);
  const size_t msc_u = static_cast<size_t>(p.msc);
  const size_t mcmvar_u = static_cast<size_t>(p.mcmvar);

  size_t ngrid = 0u;
  if (!mul_size_checked(mxc_u, myc_u, &ngrid) ||
      ngrid > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return no("MXC * MYC overflow");
  }
  if (c.kgrpnt.size() != ngrid) return no("KGRPNT size mismatch");
  if (c.xcgrid.size() != ngrid || c.ycgrid.size() != ngrid) return no("XCGRID/YCGRID size mismatch");

  size_t nb_u = 0u;
  if (!mul_size_checked(mdc_u, msc_u, &nb_u) ||
      nb_u > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      p.nb < 0 || static_cast<size_t>(p.nb) != nb_u) {
    return no("invalid spectral dimensions MDC*MSC / NB");
  }
  if (c.spcsig.size() != msc_u) return no("SPCSIG size mismatch");
  size_t spcdir_u = 0u, sigpow_u = 0u;
  if (!mul_size_checked(6u, mdc_u, &spcdir_u) || c.spcdir.size() != spcdir_u) {
    return no("SPCDIR size mismatch");
  }
  if (!mul_size_checked(6u, msc_u, &sigpow_u) || c.sigpow.size() != sigpow_u) {
    return no("SIGPOW size mismatch");
  }
  size_t nac = 0u;
  if (!mul_size_checked(mc_u, nb_u, &nac) || c.ac2_init.size() != nac) {
    return no("AC2 size mismatch");
  }
  if (p.nstatc > 0 && c.ac1_init.size() != nac) return no("NSTATC=1 AC1 size mismatch");
  size_t ncomp = 0u;
  if (!mul_size_checked(mcmvar_u, mc_u, &ncomp) || c.compda_init.size() != ncomp) {
    return no("COMPDA size mismatch");
  }

  // Raw array element checks (all in size_t)
  for (size_t i = 0; i < ngrid; ++i) {
    if (c.kgrpnt[i] < 1 || c.kgrpnt[i] > p.mcgrd) return no("KGRPNT entry out of [1, MCGRD]");
  }
  if (!all_finite_arr(c.xcgrid.data(), ngrid) || !all_finite_arr(c.ycgrid.data(), ngrid)) {
    return no("XCGRID/YCGRID contains non-finite entry");
  }
  for (size_t is = 0; is < msc_u; ++is) {
    if (!std::isfinite(c.spcsig[is]) || !(c.spcsig[is] > real(0.0f))) {
      return no("SPCSIG non-finite or <= 0");
    }
    if (is > 0 && !(c.spcsig[is] > c.spcsig[is - 1u])) {
      return no("SPCSIG must be strictly increasing");
    }
  }
  if (!all_finite_arr(c.spcdir.data(), spcdir_u)) return no("SPCDIR contains non-finite entry");
  if (!all_finite_arr(c.sigpow.data(), sigpow_u)) return no("SIGPOW contains non-finite entry");
  if (!all_finite_arr(c.ac2_init.data(), nac)) return no("AC2 contains non-finite entry");
  if (p.nstatc > 0 && !all_finite_arr(c.ac1_init.data(), nac)) {
    return no("AC1 contains non-finite entry");
  }

  // BGRIDP overflow-free size_t check (never compute signed 6 * nbgrpt!)
  if (c.nbgrpt < 0) return no("NBGRPT < 0");
  if (c.nbgrpt > 0) {
    if ((c.bgridp.size() % 6u) != 0u ||
        (c.bgridp.size() / 6u) != static_cast<size_t>(c.nbgrpt)) {
      return no("BGRIDP size mismatch (expected 6 * NBGRPT)");
    }
    for (size_t i = 0; i < static_cast<size_t>(c.nbgrpt); ++i) {
      const int32_t idx = c.bgridp[6u * i];
      if (idx < 1 || idx > p.mcgrd) return no("BGRIDP grid index out of [1, MCGRD]");
    }
  } else if (!c.bgridp.empty()) {
    return no("NBGRPT == 0 with non-empty BGRIDP");
  }

  // Unused legacy fields must remain empty (never populated by s2_finalize_host_tables)
  if (!c.pair_is1.empty() || !c.pair_is2.empty()) {
    return no("pair_is1/pair_is2 must be empty (unused in S2 executor)");
  }

  // Control switches & physical scalars
  if (p.icond < 0 || p.icond > 4) return no("ICOND not in {0..4}");
  if (p.acupda != 0 && p.acupda != 1) return no("ACUPDA not in {0, 1}");
  if (p.ladds != 0 && p.ladds != 1) return no("LADDS not in {0, 1}");
  if (p.varwi != 0 && p.varwi != 1) return no("VARWI not in {0, 1}");
  if (p.varfr != 0 && p.varfr != 1) return no("VARFR not in {0, 1}");
  if (p.varwlv != 0 && p.varwlv != 1) return no("VARWLV not in {0, 1}");
  if (p.varnpl != 0 && p.varnpl != 1) return no("VARNPL not in {0, 1}");
  if (p.varmud != 0 && p.varmud != 1) return no("VARMUD not in {0, 1}");
  if (p.vartur != 0 && p.vartur != 1) return no("VARTUR not in {0, 1}");
  if (p.varaice != 0 && p.varaice != 1) return no("VARAICE not in {0, 1}");
  if (p.varhice != 0 && p.varhice != 1) return no("VARHICE not in {0, 1}");
  if (p.ccurv != 0 && p.ccurv != 1) return no("CCURV not in {0, 1}");
  if (p.tcoll != 0 && p.tcoll != 1) return no("TCOLL not in {0, 1}");
  if (p.msc4d < 0) return no("MSC4D < 0");

  if (!std::isfinite(p.depmin) || !(p.depmin > real(0.0f))) return no("DEPMIN non-finite or <= 0");
  if (!std::isfinite(p.grav) || !(p.grav > real(0.0f))) return no("GRAV non-finite or <= 0");
  if (!std::isfinite(p.rho) || !(p.rho > real(0.0f))) return no("RHO non-finite or <= 0");
  if (!std::isfinite(p.ddir) || !(p.ddir > real(0.0f))) return no("DDIR non-finite or <= 0");
  if (!std::isfinite(p.frintf) || !(p.frintf > real(0.0f))) return no("FRINTF non-finite or <= 0");
  if (!std::isfinite(p.frinth) || !(p.frinth > real(0.0f))) return no("FRINTH non-finite or <= 0");
  if (!std::isfinite(p.pi) || !(p.pi > real(0.0f))) return no("PI non-finite or <= 0");
  if (!std::isfinite(p.dx) || !std::isfinite(p.dy) || !std::isfinite(p.alpc) ||
      !std::isfinite(p.u10) || !std::isfinite(p.wdic) || !std::isfinite(p.xpc) ||
      !std::isfinite(p.ypc) || !std::isfinite(p.xclen) || !std::isfinite(p.yclen) ||
      !std::isfinite(p.rearth) || !std::isfinite(p.xoffs) || !std::isfinite(p.yoffs) ||
      !std::isfinite(p.cdcap) || !std::isfinite(p.uscap) || !std::isfinite(p.cdfac) ||
      !std::isfinite(p.icewind) || !std::isfinite(p.wlev) || !std::isfinite(p.cosvc) ||
      !std::isfinite(p.sinvc) || !std::isfinite(p.pice1) || !std::isfinite(p.pice2)) {
    return no("non-finite physical or grid scalar");
  }
  if (p.optg == 1 && (!(p.dx > real(0.0f)) || (p.oned == 0 && !(p.dy > real(0.0f))))) {
    return no("OPTG=1 requires DX > 0 (and DY > 0 in 2D)");
  }

  // All 10 SWAN parameter arrays must be finite before any integer cast or table derivation
  if (!all_finite_arr(p.pnums, 40u) || !all_finite_arr(p.pwind, 40u) ||
      !all_finite_arr(p.pwcap, 16u) || !all_finite_arr(p.pbot, 10u) ||
      !all_finite_arr(p.psurf, 20u) || !all_finite_arr(p.ptriad, 12u) ||
      !all_finite_arr(p.pquad, 10u) || !all_finite_arr(p.psetup, 4u) ||
      !all_finite_arr(p.pdiffr, 10u) || !all_finite_arr(p.pwtail, 10u)) {
    return no("non-finite entry in SWAN parameter array");
  }
  // Guard integer-converted PNUMS flags against float-to-int32 UB
  // (23 = PNUMS(24) IAMOUT and 24 = PNUMS(25) MAXIT of SETUP2D, swancom1.ftn:11815-11816 INT())
  for (int32_t k : {7, 23, 24, 28, 31, 32, 34}) {
    if (std::fabs(p.pnums[k]) > real(1.0e7f)) return no("PNUMS integer-cast slot out of safe range");
  }

  // Anti-GSE WAVAGE strict missingness sentinel
  if (!p.have_wavage) return no("WAVAGE missing (anti-GSE guard)");
  if (!std::isfinite(p.wavage) || p.wavage < real(0.0f)) return no("WAVAGE non-finite or negative");
  if (p.wavage > real(0.0f)) return no("WAVAGE > 0 (anti-GSE diffusion not admitted)");

  if (p.propfl != 0) return no("PROPFL != 0 (SWFLXD flux limiter not admitted)");
  if (p.nptst != 0) return no("NPTST != 0 (test-point printouts not admitted)");
  if (p.propsc < 1 || p.propsc > 3) return no("PROPSC not in {1, 2, 3}");
  if (p.kspher != 0 && p.kspher != 1) return no("KSPHER not in {0, 1}");
  if (p.kreptx != 0 && p.kreptx != 1) return no("KREPTX not in {0, 1}");
  if (p.oned != 0 && p.oned != 1) return no("ONED not in {0, 1}");
  if (p.oned != 0 && p.myc != 1) return no("ONED=1 requires MYC=1");
  if (p.kreptx != 0 && p.optg != 1) return no("KREPTX=1 requires OPTG=1 regular grid");
  if (p.fulcir != 0 && p.fulcir != 1) return no("FULCIR not in {0, 1}");
  if (p.brescl != 0 && p.brescl != 1) return no("BRESCL not in {0, 1}");
  if (p.irefr != 0 && p.irefr != 1) return no("IREFR not in {0, 1}");
  if (p.itfre != 0 && p.itfre != 1) return no("ITFRE not in {0, 1}");
  if (p.icur != 0 && p.icur != 1) return no("ICUR not in {0, 1}");
  if (p.dyndep != 0 && p.dyndep != 1) return no("DYNDEP not in {0, 1}");

  if (p.igen < 1 || p.igen > 4) return no("IGEN not in {1, 2, 3, 4}");
  if (p.iwind != 0 && p.iwind != 1 && p.iwind != 2 && p.iwind != 3 &&
      p.iwind != 4 && p.iwind != 5 && p.iwind != 8) {
    return no("IWIND not in {0, 1, 2, 3, 4, 5, 8}");
  }
  if (p.iwind > 0 && (p.idrag < 1 || p.idrag > 6)) return no("IDRAG not in {1..6}");
  if (p.iwcap != 0 && p.iwcap != 1 && p.iwcap != 2 && p.iwcap != 3 &&
      p.iwcap != 4 && p.iwcap != 5 && p.iwcap != 7 && p.iwcap != 8) {
    return no("IWCAP not in {0, 1, 2, 3, 4, 5, 7, 8}");
  }
  if (p.iwccur != 0 && p.iwccur != 1) return no("IWCCUR not in {0, 1}");
  if (p.iwind == 8 || p.iwcap == 8) {
    if (!p.have_aux_st6) return no("ST6 (IWIND=8/IWCAP=8) auxiliary parameters missing (have_aux_st6=false)");
    if (p.st6.swell_model < 0 || p.st6.swell_model > 3) return no("ST6 invalid swell_model");
    if (!std::isfinite(p.st6.wndscl) || !std::isfinite(p.st6.a1sds) || !std::isfinite(p.st6.a2sds) ||
        !std::isfinite(p.st6.p1sds) || !std::isfinite(p.st6.p2sds) || !std::isfinite(p.st6.rdcoef) ||
        !std::isfinite(p.st6.cdsv) || !std::isfinite(p.st6.feswell) || !std::isfinite(p.st6.b1z)) {
      return no("ST6 non-finite parameter");
    }
  }

  // Quadruplets (DIA 1..3, MDIA 4, SWSNL8 8, Exact XNL/WRT 51..53)
  if (p.have_xnl_iq_search && p.xnl_iq_search != 0) {
    return no("XNL.IQ_SEARCH != 0 refused fail-closed (L0314)");
  }
  if (p.have_xnl_cfg_present && p.xnl_cfg_present != 0) {
    return no("XNL.CFG_EXISTS != 0 external xnl4v5.cfg override refused fail-closed");
  }
  if (p.iquad != 0 && p.iquad != 1 && p.iquad != 2 && p.iquad != 3 &&
      p.iquad != 4 && p.iquad != 8 && p.iquad != 51 && p.iquad != 52 && p.iquad != 53) {
    return no("IQUAD not in {0, 1, 2, 3, 4, 8, 51, 52, 53}");
  }
  if (p.iquad > 0 && (p.msc < 4 || p.mdc < 2)) {
    return no("IQUAD > 0 requires MSC >= 4 and MDC >= 2");
  }
  if ((p.iquad == 1 || p.iquad == 2 || p.iquad == 3 || p.iquad == 8) &&
      (!(p.pquad[0] > real(0.0f)) || !(p.pquad[0] < real(0.414f)))) {
    return no("IQUAD=1/2/3/8 PQUAD(1) lambda out of (0, 0.414)");
  }
  if (p.iquad == 51 || p.iquad == 52 || p.iquad == 53) {
    if (!p.have_xnl_iq_search) {
      return no("XNL.IQ_SEARCH missing (authoritative L0314 guard required for IQUAD=51/52/53)");
    }
    if (!p.have_xnl_cfg_present) {
      return no("XNL.CFG_EXISTS missing (authoritative L0314 guard required for IQUAD=51/52/53)");
    }
    if (p.xnl_iq_search != 0 || !phys::xnl::xnl_config_admissible(p.xnl_cfg)) {
      return no("XNL config inadmissible (L0314: iq_search != 0 or invalid iquad/iq_grid)");
    }
    if (p.xnl_cfg_present != 0) {
      return no("external xnl4v5.cfg override refused fail-closed");
    }
    if (p.xnl_lag_stride != 1 && p.xnl_lag_stride != 2) {
      return no("XNL lag stride not in {1, 2}");
    }
    if (p.xnl_lag_stride == 2 && (p.nstatc != 0 || p.xnl_mode != phys::xnl::XnlMode::kFast)) {
      return no("XNL lag=2 requires stationary NSTATC=0 and explicit SWG_XNL_MODE=fast");
    }
  }

  // Triads & Biphase
  if (p.itriad != 0 && p.itriad != 1 && p.itriad != 2 && p.itriad != 3 &&
      p.itriad != 5 && p.itriad != 11) {
    return no("ITRIAD not in {0, 1, 2, 3, 5, 11}");
  }
  if (p.itriad > 0 && (p.msc < 4 || p.mdc < 2)) {
    return no("ITRIAD > 0 requires MSC >= 4 and MDC >= 2");
  }
  if (p.itriad == 5 && p.tcoll == 0) return no("ITRIAD=5 non-collinear (TCOLL=0) not admitted");
  if (p.ibiph < 0 || p.ibiph > 3) return no("IBIPH not in {0, 1, 2, 3}");
  if (p.itriad > 0) {
    if (std::fabs(p.ptriad[9]) > real(1.0e6f) || std::fabs(p.ptriad[7]) > real(1.0e6f)) {
      return no("PTRIAD(8)/PTRIAD(10) out of safe range");
    }
    if (p.itriad == 1) {
      const int32_t itrf = static_cast<int32_t>(p.ptriad[9]);
      if (itrf < 1 || itrf > 4) return no("ITRIAD=1 requires PTRIAD(10) ITRF in {1..4}");
    } else if (p.itriad == 11 && static_cast<int32_t>(p.ptriad[9]) != 2) {
      return no("ITRIAD=11 requires PTRIAD(10) ITRF == 2");
    }
  }

  // Surf breaking
  if (p.isurf != 0 && p.isurf != 1 && p.isurf != 2 && p.isurf != 3 &&
      p.isurf != 4 && p.isurf != 6 && p.isurf != 7) {
    return no("ISURF not in {0, 1, 2, 3, 4, 6, 7}");
  }
  if (p.ifrsrf != 0 && p.ifrsrf != 1) return no("IFRSRF not in {0, 1}");
  if (p.idisrf != 0 && p.idisrf != 1) return no("IDISRF not in {0, 1}");

  // Bottom friction
  if (p.ibot < 0 || p.ibot > 5) return no("IBOT not in {0, 1, 2, 3, 4, 5}");

  // Frequency-shift solver selection
  if ((p.icur != 0 || p.dyndep != 0) && p.itfre != 0) {
    const int32_t p8 = static_cast<int32_t>(p.pnums[7]);
    if (p8 != 0 && p8 != 1 && p8 != 2) return no("INT(PNUMS(8)) not in {0, 1, 2}");
  }

  // Special physics raw auxiliary validation (all size_t overflow-free)
  if (p.iveg < 0 || p.iveg > 2) return no("IVEG not in {0, 1, 2}");
  if (p.iveg > 0) {
    if (!p.have_aux_veg || p.veg_ilmax <= 0 ||
        c.veg_layers.size() != static_cast<size_t>(p.veg_ilmax)) {
      return no("IVEG > 0 auxiliary VegParams/layers missing");
    }
    for (const phys::VegLayer& vl : c.veg_layers) {
      if (!std::isfinite(vl.layh) || !std::isfinite(vl.diam) ||
          !std::isfinite(vl.nstems) || !std::isfinite(vl.drag)) {
        return no("IVEG > 0 non-finite VegLayer entry");
      }
    }
  }
  if (p.iturbv != 0 && p.iturbv != 1) return no("ITURBV not in {0, 1}");
  if (p.iturbv > 0) {
    if (!p.have_aux_turb) return no("ITURBV=1 auxiliary S2TurbParams missing");
    if (!std::isfinite(p.turb.pturbv1) || !std::isfinite(p.turb.pturbv2) ||
        !std::isfinite(p.turb.turb_const)) {
      return no("ITURBV=1 non-finite S2TurbParams");
    }
  }
  if (p.imud != 0 && p.imud != 1) return no("IMUD not in {0, 1}");
  if (p.imud > 0) {
    if (!p.have_aux_mud || p.mud.imud != p.imud) return no("IMUD=1 auxiliary MudParams missing/mismatch");
    if (!std::isfinite(p.mud.dm_const) || !std::isfinite(p.mud.rhom) ||
        !std::isfinite(p.mud.kinvism) || !std::isfinite(p.mud.rhow) ||
        !std::isfinite(p.mud.kinvisw) || !std::isfinite(p.mud.grav)) {
      return no("IMUD=1 non-finite MudParams");
    }
  }
  if (p.iice < 0 || p.iice > 6) return no("IICE not in {0..6}");
  if (p.iice >= 3) {
    if (!p.have_aux_ice || p.ice.iice != p.iice) return no("IICE >= 3 auxiliary IceParams missing/mismatch");
    if (!all_finite_arr(p.ice.psice, 8u) || !std::isfinite(p.ice.pi2)) {
      return no("IICE >= 3 non-finite IceParams");
    }
  }
  if (p.ibrag < 0 || p.ibrag > 4) return no("IBRAG not in {0..4}");
  if (p.ibrag >= 1 && p.ibrag <= 4) {
    if (!p.have_aux_brag || p.brag.ibrag != p.ibrag) {
      return no("IBRAG in {1..4} auxiliary Bragg data missing/mismatch");
    }
    if (!std::isfinite(p.brag.pbrag1) || !std::isfinite(p.brag.pbrag2)) {
      return no("IBRAG non-finite pbrag1/pbrag2");
    }
    if (p.ibrag == 1) {
      size_t need = 0u;
      if (!mul4_size_checked(mdc_u, mdc_u, msc_u, mc_u, &need) || c.fbdxy.size() != need) {
        return no("IBRAG=1 fbdxy size mismatch");
      }
      if (!c.fb.empty()) {
        if (p.brag.mkbx < 2 || p.brag.mkby < 2 ||
            !std::isfinite(p.brag.dkbx) || !(p.brag.dkbx > real(0.0f)) ||
            !std::isfinite(p.brag.dkby) || !(p.brag.dkby > real(0.0f)) ||
            !(p.brag.pbrag2 > real(0.0f))) {
          return no("IBRAG=1 with fb has invalid mkbx/mkby/dkbx/dkby/pbrag2");
        }
        size_t fb_need = 0u;
        if (!mul3_size_checked(static_cast<size_t>(p.brag.mkbx), static_cast<size_t>(p.brag.mkby),
                               mc_u, &fb_need) ||
            c.fb.size() != fb_need) {
          return no("IBRAG=1 fb size mismatch");
        }
      }
    } else if (p.ibrag == 2 || p.ibrag == 3) {
      if (p.brag.mkbx < 2 || p.brag.mkby < 2 ||
          !std::isfinite(p.brag.dkbx) || !(p.brag.dkbx > real(0.0f)) ||
          !std::isfinite(p.brag.dkby) || !(p.brag.dkby > real(0.0f)) ||
          !(p.brag.pbrag2 > real(0.0f))) {
        return no("IBRAG=2,3 invalid mkbx/mkby/dkbx/dkby/pbrag2");
      }
      size_t need = 0u;
      if (!mul3_size_checked(static_cast<size_t>(p.brag.mkbx), static_cast<size_t>(p.brag.mkby),
                             mc_u, &need) ||
          c.fb.size() != need) {
        return no("IBRAG=2,3 fb size mismatch");
      }
    }
  }

  // QCM / GEN4 raw input & InGrid validation (mxg >= 2 strictly enforced!)
  if (p.iqcm < 0 || p.iqcm > 2) return no("IQCM not in {0, 1, 2}");
  if (p.iqcm > 0 || p.igen == 4) {
    if (!p.have_aux_qcm || !c.has_qcm_init_in) {
      return no("QCM/GEN4 auxiliary QcmConst/qcm_init_in missing");
    }
    if (p.optg != 1) return no("QCM/GEN4 requires OPTG=1 regular grid");
    if (p.propsc != 1 && p.propsc != 2) return no("QCM/GEN4 requires PROPSC in {1, 2}");
    if (p.msc < 4 || p.mdc < 2) return no("QCM/GEN4 requires MSC >= 4 and MDC >= 2");
    if (p.igen == 4 && p.isurf > 0 &&
        ((p.isurf != 1 && p.isurf != 2 && p.isurf != 3 && p.isurf != 7) || p.ifrsrf != 0)) {
      return no("QCM GEN4 surf breaking only supports ISURF in {1,2,3,7} and IFRSRF=0");
    }
    if (p.igen == 4 && p.isurf > 0 && (p.mxc < 2 || p.myc < 2)) {
      return no("QCM GEN4 breaking requires MXC >= 2 and MYC >= 2 (BDISS bilinear bounds)");
    }
    constexpr real kMaxQcmCoord = real(1.0e17f);
    if (std::fabs(p.xpc) > kMaxQcmCoord || std::fabs(p.ypc) > kMaxQcmCoord ||
        !all_bounded_arr(c.xcgrid.data(), ngrid, kMaxQcmCoord) ||
        !all_bounded_arr(c.ycgrid.data(), ngrid, kMaxQcmCoord)) {
      return no("QCM/GEN4 grid coordinates (xpc/ypc/xcgrid/ycgrid) exceed 1e17 magnitude bound");
    }
    if (!all_bounded_arr(c.spcdir.data(), mdc_u, real(1.0e6f))) {
      return no("QCM/GEN4 SPCDIR angles exceed safe magnitude bound");
    }
    if (p.iqcm > 0 && p.icur == 1 &&
        (std::fabs(p.cosvc) > real(1.0f) || std::fabs(p.sinvc) > real(1.0f))) {
      return no("QCM current rotation cosvc/sinvc magnitude exceeds 1.0");
    }
    if (!validate_qcm_init_in_scat(c.qcm_init_in, err)) return false;
    const phys::qcm::QcmConst& qc = c.qcm;
    const bool need_dep_grid = (p.iqcm == 1 || (p.igen == 4 && p.isurf > 0));
    if (!validate_ingrid(qc.g_depth, &c.qcm_depth_arr, need_dep_grid, "g_depth", err)) return false;
    const bool need_cur_grid = (p.iqcm > 0 && p.icur == 1);
    if (!validate_ingrid(qc.g_ux, &c.qcm_ux_arr, need_cur_grid, "g_ux", err)) return false;
    if (!validate_ingrid(qc.g_uy, &c.qcm_uy_arr, need_cur_grid, "g_uy", err)) return false;
    const bool need_wlv_grid = (p.iqcm == 1 && (p.varwlv != 0 || qc.varwlv != 0));
    if (!validate_ingrid(qc.g_wlev, &c.qcm_wlev_arr, need_wlv_grid, "g_wlev", err)) return false;
  }

  // Diffraction & obstacles (overflow-free size_t checks)
  if (p.idiffr != 0 && p.idiffr != 1) return no("IDIFFR not in {0, 1}");
  if (p.idiffr == 1 && (p.pdiffr[1] < real(0.0f) || p.pdiffr[1] > real(10000.0f))) {
    return no("IDIFFR=1 PDIFFR(2) smoothing count out of [0, 10000]");
  }
  if (p.numobs < 0) return no("NUMOBS < 0");
  if (p.numobs > 0) {
    const size_t nobs_u = static_cast<size_t>(p.numobs);
    if (!p.have_aux_obs || c.obsts.size() != nobs_u) {
      return no("NUMOBS > 0 auxiliary ObstacleDesc array missing");
    }
    if (c.obst_xcrp.size() != nobs_u || c.obst_ycrp.size() != nobs_u) {
      return no("NUMOBS > 0 obst_xcrp/obst_ycrp outer size mismatch");
    }
    for (size_t i = 0; i < nobs_u; ++i) {
      const phys::ObstacleDesc& ob = c.obsts[i];
      if (ob.trtype != 0 && ob.trtype != 1 && ob.trtype != 2 && ob.trtype != 11 && ob.trtype != 12) {
        return no("NUMOBS > 0 unsupported obstacle trtype");
      }
      if ((ob.trtype == 0 && !std::isfinite(ob.trcoef[0])) ||
          ((ob.trtype == 1 || ob.trtype == 2) && !all_finite_arr(ob.trcoef, 3u))) {
        return no("NUMOBS > 0 non-finite obstacle transmission coefficients");
      }
      // SWAN 41.51 swanpre1.ftn:1154-1245 leaves RFTYP2/3/RFCOEF unwritten when RFTYP1==0
      // and FBCOEF unwritten when FBTYP1==0; validate strictly whenever active.
      if (ob.rftyp1 != 0 && ob.rftyp1 != 1) return no("NUMOBS > 0 invalid obstacle rftyp1");
      if (ob.rftyp1 == 1) {
        if ((ob.rftyp2 != 0 && ob.rftyp2 != 1) || (ob.rftyp3 != 0 && ob.rftyp3 != 1)) {
          return no("NUMOBS > 0 invalid obstacle rftyp2/rftyp3");
        }
        if (!std::isfinite(ob.rfcoef[0]) ||
            (ob.rftyp2 == 1 && !std::isfinite(ob.rfcoef[1])) ||
            (ob.rftyp3 == 1 && !all_finite_arr(ob.rfcoef + 2, 4u))) {
          return no("NUMOBS > 0 non-finite obstacle reflection coefficients");
        }
      }
      if (ob.fbtyp1 != 0 && ob.fbtyp1 != 1) return no("NUMOBS > 0 invalid obstacle fbtyp1");
      if (ob.fbtyp1 == 1) {
        if (ob.fbtyp2 != 0 && ob.fbtyp2 != 1) return no("NUMOBS > 0 invalid obstacle fbtyp2");
        if (!all_finite_arr(ob.fbcoef, 3u)) {
          return no("NUMOBS > 0 non-finite obstacle freeboard coefficients");
        }
      }
      if (ob.ncrpts < 2 ||
          c.obst_xcrp[i].size() != static_cast<size_t>(ob.ncrpts) ||
          c.obst_ycrp[i].size() != static_cast<size_t>(ob.ncrpts) ||
          !all_finite_arr(c.obst_xcrp[i].data(), c.obst_xcrp[i].size()) ||
          !all_finite_arr(c.obst_ycrp[i].data(), c.obst_ycrp[i].size())) {
        return no("NUMOBS > 0 obstacle polyline size or finiteness mismatch");
      }
      if (ob.trtype == 11 &&
          (i >= c.obst_trcf1d.size() || c.obst_trcf1d[i].size() != msc_u ||
           !all_finite_arr(c.obst_trcf1d[i].data(), msc_u))) {
        return no("NUMOBS > 0 obstacle trcf1d size mismatch");
      }
      if (ob.trtype == 12 &&
          (i >= c.obst_trcf2d.size() || c.obst_trcf2d[i].size() != nb_u ||
           !all_finite_arr(c.obst_trcf2d[i].data(), nb_u))) {
        return no("NUMOBS > 0 obstacle trcf2d size mismatch");
      }
    }
    size_t cross_need = 0u;
    if (!mul_size_checked(2u, mc_u, &cross_need) || c.cross.size() != cross_need) {
      return no("NUMOBS > 0 CROSS array size mismatch");
    }
    for (int32_t cr : c.cross) {
      if (cr < 0 || cr > p.numobs) return no("NUMOBS > 0 CROSS entry out of [0, NUMOBS]");
    }
  }

  // Setup (LSETUP = 0, 1, 2) & Surfbeat (LSRFB = 0, 1) — Merge #54
  if (p.lsetup < 0 || p.lsetup > 2) return no("LSETUP not in {0, 1, 2}");
  if (p.lsetup > 0) {
    if (p.jdpsav < 0 || p.jsetup < 0) return no("LSETUP > 0 missing JDPSAV/JSETUP column index");
    if (p.oned == 0 && (p.mxc < 2 || p.myc < 2)) return no("LSETUP > 0 2D requires MXC >= 2 and MYC >= 2");
    if (p.pnums[24] < real(0.0f)) return no("LSETUP > 0 PNUMS(25) MAXIT < 0");
  }
  if (p.lsrfb != 0 && p.lsrfb != 1) return no("LSRFB not in {0, 1}");
  if (p.lsrfb == 1) {
    if (p.optg != 1) return no("LSRFB=1 requires OPTG=1 regular grid");
    if (p.oned != 0) return no("LSRFB=1 not allowed in 1D mode (ONED=1)");
    if (p.nstatc != 0) return no("LSRFB=1 not allowed in nonstationary mode (NSTATC=1)");
    if (p.alpc != real(0.0f)) return no("LSRFB=1 requires ALPC == 0");
    if (p.jhsibc < 0) return no("LSRFB=1 missing JHSIBC column index");
    if (!std::isfinite(p.srfb_dfiem) || !(p.srfb_dfiem > real(0.0f)) ||
        !std::isfinite(p.srfb_e_trsh) || p.srfb_e_trsh < real(0.0f) ||
        p.srfb_nmax <= 0 || (p.srfb_sflog != 0 && p.srfb_sflog != 1)) {
      return no("LSRFB=1 invalid dfiem/e_trsh/nmax/sflog");
    }
    if (p.srfb_ntf > 0 && (c.ebig.size() != nac || !all_finite_arr(c.ebig.data(), nac))) {
      return no("LSRFB=1 Pass-2 EBIG size/finiteness mismatch");
    }
  }

  // Validate ALL COMPDA column indices strictly in {-1} U [0, MCMVAR - 1]
  // and enforce SWAN 41.51 pairwise distinctness across all allocated (> 0, i.e., 1-based > 1) columns.
  // Safe to allocate seen_col(mcmvar_u): mcmvar_u * mc_u == c.compda_init.size() was proven above!
  const int32_t all_cols[] = {
      p.jdp1,   p.jdp2,   p.jdpsav, p.jhs,    p.jhsibc, p.jqb,    p.jubot,  p.jpbot,
      p.jursel, p.jbiph,  p.jbotlv, p.jgamma, p.justar, p.jzel,   p.jtauw,  p.jfrc2,
      p.jwx2,   p.jwy2,   p.jvx1,   p.jvx2,   p.jvy1,   p.jvy2,   p.jwlv2,  p.jnpla2,
      p.jturb2, p.jmudl1, p.jmudl2, p.jaice2, p.jhice2, p.jdhs,   p.jdtm,   p.jsetup,
      p.jdiss,  p.jleak,  p.jdsxw,  p.jdsxs,  p.jdsxb,  p.jdsxl,  p.jdsxv,  p.jdsxt,
      p.jdsxm,  p.jdsxi,  p.jgsxw,  p.jgenr,  p.jrsxq,  p.jrsxt,  p.jrsxb,  p.jrsxc,
      p.jreds,  p.jtsxg,  p.jtsxt,  p.jtsxs,  p.jtran,  p.jrads,
  };
  std::vector<uint8_t> seen_col(mcmvar_u, 0u);
  for (int32_t col : all_cols) {
    if (col < -1 || col >= p.mcmvar) {
      return no("COMPDA column index out of [-1, MCMVAR - 1]");
    }
    if (col > 0) {
      if (seen_col[static_cast<size_t>(col)] != 0u) {
        return no("duplicate active COMPDA column index (columns > 0 must be pairwise distinct)");
      }
      seen_col[static_cast<size_t>(col)] = 1u;
    }
  }

  // Authoritative spatial-forcing flag missingness guards
  if ((p.iwind > 0 || p.jwx2 > 0 || p.jwy2 > 0) && !p.have_varwi) {
    return no("VARWI missing while wind forcing or JWX2/JWY2 is active");
  }
  if ((p.ibot > 0 || p.jfrc2 > 0) && !p.have_varfr) {
    return no("VARFR missing while bottom friction or JFRC2 is active");
  }
  if (p.jwlv2 > 0 && !p.have_varwlv) {
    return no("VARWLV missing while JWLV2 > 1 is allocated");
  }
  if ((p.iice > 0 || p.jaice2 > 0) && !p.have_varaice) {
    return no("VARAICE missing while IICE > 0 or JAICE2 > 1 is allocated");
  }
  if ((p.iice >= 3 || p.jhice2 > 0) && !p.have_varhice) {
    return no("VARHICE missing while IICE >= 3 or JHICE2 > 1 is allocated");
  }
  if ((p.iveg > 0 || p.jnpla2 > 0) && !p.have_varnpl) {
    return no("VARNPL missing while IVEG > 0 or JNPLA2 > 1 is allocated");
  }
  if ((p.imud > 0 || p.jmudl2 > 0 || p.jmudl1 > 0) && !p.have_varmud) {
    return no("VARMUD missing while IMUD > 0 or JMUDL1/2 > 1 is allocated");
  }
  if ((p.iturbv > 0 || p.jturb2 > 0) && !p.have_vartur) {
    return no("VARTUR missing while ITURBV > 0 or JTURB2 > 1 is allocated");
  }

  // Exact SWAN 41.51 VAR* <-> dynamic COMPDA column allocation invariants (swanpre1.ftn:2575,2757,4355,4478-4526)
  if ((p.varaice != 0) != (p.jaice2 > 0)) {
    return no("VARAICE inconsistent with JAICE2 allocation (swanpre1.ftn:4510-4513)");
  }
  if ((p.varhice != 0) != (p.jhice2 > 0)) {
    return no("VARHICE inconsistent with JHICE2 allocation (swanpre1.ftn:4520-4523)");
  }
  if ((p.varnpl != 0) != (p.jnpla2 > 0)) {
    return no("VARNPL inconsistent with JNPLA2 allocation (swanpre1.ftn:4478-4481)");
  }
  if ((p.varmud != 0) != (p.jmudl2 > 0) || (p.varmud != 0) != (p.jmudl1 > 0)) {
    return no("VARMUD inconsistent with JMUDL1/JMUDL2 allocation (swanpre1.ftn:4498-4503)");
  }
  if ((p.vartur != 0) != (p.jturb2 > 0)) {
    return no("VARTUR inconsistent with JTURB2 allocation (swanpre1.ftn:2754-2757,4488-4491)");
  }
  if (p.iturbv > 0 && p.turb.vartur != p.vartur) {
    return no("S2TurbParams.vartur inconsistent with VARTUR");
  }
  if ((p.varfr != 0 || p.ibot == 5) != (p.jfrc2 > 0)) {
    return no("VARFR/IBOT=5 inconsistent with JFRC2 allocation (swanpre1.ftn:2575,4353-4355)");
  }

  // Required active COMPDA column indices (> 0, never dummy slot 0 = Fortran 1)
  if (p.jdp2 <= 0 || p.jdp1 <= 0) return no("missing allocated JDP1/JDP2 column index (> 0)");
  if (p.jhs <= 0 || p.jqb <= 0 || p.jubot <= 0 || p.jpbot < 0) {
    return no("missing allocated JHS/JQB/JUBOT/JPBOT column index");
  }
  if ((p.itriad > 0 || p.isurf == 7) && (p.jursel <= 0 || p.jbiph <= 0)) {
    return no("missing allocated JURSEL/JBIPH column index");
  }
  if ((p.isurf == 2 || p.isurf == 6 || p.isurf == 7 || p.ibiph == 2 || p.ibiph == 3) && p.jbotlv <= 0) {
    return no("missing allocated JBOTLV column index");
  }
  if ((p.isurf == 6 || p.isurf == 7) && p.jgamma <= 0) return no("missing allocated JGAMMA column index");
  if (p.iwind == 4 && (p.justar <= 0 || p.jzel <= 0 || p.jtauw <= 0)) {
    return no("IWIND=4 missing allocated JUSTAR/JZEL/JTAUW column index");
  }
  if (p.lsetup > 0 && (p.jdpsav <= 0 || p.jsetup <= 0)) {
    return no("LSETUP > 0 missing allocated JDPSAV/JSETUP column index");
  }
  if (p.varwi != 0 && (p.jwx2 <= 0 || p.jwy2 <= 0)) return no("VARWI=1 missing allocated JWX2/JWY2");
  if (p.varwlv != 0 && p.jwlv2 <= 0) return no("VARWLV=1 missing allocated JWLV2");
  if (p.icur != 0 && (p.jvx2 <= 0 || p.jvy2 <= 0)) return no("ICUR=1 missing allocated JVX2/JVY2");
  if (p.ibiph == 3 && p.jhsibc <= 0) return no("IBIPH=3 missing allocated JHSIBC");
  if (p.lsrfb == 1 && p.jhsibc <= 0) return no("LSRFB=1 missing allocated JHSIBC");

  // Validate DEP1/DEP2 entries are finite before derived-table builders read them
  if (!all_finite_arr(c.compda_init.data() + static_cast<size_t>(p.jdp1) * mc_u, mc_u) ||
      !all_finite_arr(c.compda_init.data() + static_cast<size_t>(p.jdp2) * mc_u, mc_u)) {
    return no("COMPDA DEP1/DEP2 contains non-finite entry");
  }

  // ===============================================================================================
  // Phase 2: Re-derive ALL finalize/attach outputs on a clean scratch S2Case from validated raw
  // inputs ONLY, and require exact bit-for-bit equality across every derived scalar, pack & vector.
  // ===============================================================================================
  {
    S2Case ref{};
    ref.p = p;
    // Wipe EVERY derived scalar & struct on ref.p so nothing can match by accidental copy from c.p
    ref.p.nb = 0;
    ref.p.pi2 = real(0.0f);
    ref.p.degrad = real(0.0f);
    ref.p.lendeg = real(0.0f);
    ref.p.cospc = real(0.0f);
    ref.p.sinpc = real(0.0f);
    ref.p.xis = real(0.0f);
    ref.p.wind_ext = phys::WindExtConst{};
    ref.p.drag_ext = phys::DragExtConst{};
    ref.p.wcap_ext = phys::WcapExtConst{};
    ref.p.wcap_ext2 = phys::WcapExt2Const{};
    ref.p.dia_ext = phys::DiaExtConst{};
    ref.p.snl2 = Snl2Const{};
    ref.p.triad = TriadConst{};
    ref.p.spb = phys::SpbConst{};
    ref.p.lta11 = phys::Lta11Const{};
    ref.p.surf_ext = phys::SurfExtConst{};
    ref.p.surf_ext2 = phys::SurfExt2Const{};
    ref.p.sbot_ext = phys::SbotExtConst{};
    ref.p.biph_ext = phys::BiphaseExtConst{};
    ref.p.diffrac = phys::DiffracParams{};
    ref.p.veg_ilmax = 0;
    ref.p.qtl2_len = 0;
    ref.p.mdia = 0;
    ref.p.xnl_cfg = phys::xnl::XnlConfig{};
    ref.p.setup_c = phys::setup::SetupConst{};
    ref.p.iem_c = phys::srfb::IemConst{};
    if (ref.p.have_aux_st6) {
      ref.p.st6.pi = real(0.0f);
      ref.p.st6.grav = real(0.0f);
      ref.p.st6.ddir = real(0.0f);
      ref.p.st6.frintf = real(0.0f);
      ref.p.st6.rhoa = real(0.0f);
      ref.p.st6.rhow = real(0.0f);
      ref.p.st6.rhoaw = real(0.0f);
      ref.p.st6.pwind31 = real(0.0f);
      ref.p.st6.icewind = real(0.0f);
    }
    if (ref.p.have_aux_mud) ref.p.mud.grav = real(0.0f);
    if (ref.p.have_aux_ice) ref.p.ice.pi2 = real(0.0f);
    if (ref.p.have_aux_turb) ref.p.turb.vartur = -1;

    ref.spcsig = c.spcsig;
    ref.spcdir = c.spcdir;
    if (p.iveg > 0) ref.veg_layers = c.veg_layers;
    if (p.kspher > 0) {
      ref.kgrpnt = c.kgrpnt;
      ref.ycgrid = c.ycgrid;
    }
    const bool has_qcm = (p.iqcm > 0 || p.igen == 4);
    const bool need_ref_compda = (p.itriad == 1 || p.itriad == 5 ||
                                  p.iquad == 51 || p.iquad == 52 || p.iquad == 53 ||
                                  (p.ibrag == 1 && !c.fb.empty()) || has_qcm);
    if (need_ref_compda) ref.compda_init = c.compda_init;
    if (p.ibrag == 1 && !c.fb.empty()) ref.fb = c.fb;
    if (has_qcm) {
      ref.ac2_init = c.ac2_init;
      ref.bgridp = c.bgridp;
      ref.nbgrpt = c.nbgrpt;
    }

    std::string rerr;
    if (!s2_populate_derived_tables(&ref, &rerr)) {
      return no("derived table re-derivation failed: " + rerr);
    }

    // Compare unconditionally derived scalars & const packs
    if (p.nb != ref.p.nb ||
        !bit_eq_f32(p.pi2, ref.p.pi2) || !bit_eq_f32(p.degrad, ref.p.degrad) ||
        !bit_eq_f32(p.lendeg, ref.p.lendeg) || !bit_eq_f32(p.cospc, ref.p.cospc) ||
        !bit_eq_f32(p.sinpc, ref.p.sinpc) || !bit_eq_f32(p.xis, ref.p.xis)) {
      return no("derived scalar mismatch (pi2/degrad/lendeg/cospc/sinpc/xis)");
    }
    if (!bit_eq_wind_ext(p.wind_ext, ref.p.wind_ext)) return no("derived WindExtConst mismatch");
    if (!bit_eq_drag_ext(p.drag_ext, ref.p.drag_ext)) return no("derived DragExtConst mismatch");
    if (p.have_aux_st6 && !bit_eq_st6_synced(p.st6, ref.p.st6)) return no("derived St6Const mismatch");
    if (!bit_eq_wcap_ext(p.wcap_ext, ref.p.wcap_ext)) return no("derived WcapExtConst mismatch");
    if (!bit_eq_wcap_ext2(p.wcap_ext2, ref.p.wcap_ext2)) return no("derived WcapExt2Const mismatch");
    if (!bit_eq_surf_ext(p.surf_ext, ref.p.surf_ext)) return no("derived SurfExtConst mismatch");
    if (!bit_eq_surf_ext2(p.surf_ext2, ref.p.surf_ext2)) return no("derived SurfExt2Const mismatch");
    if (!bit_eq_sbot_ext(p.sbot_ext, ref.p.sbot_ext)) return no("derived SbotExtConst mismatch");
    if (!bit_eq_biph_ext(p.biph_ext, ref.p.biph_ext)) return no("derived BiphaseExtConst mismatch");
    if (!bit_eq_diffrac(p.diffrac, ref.p.diffrac)) return no("derived DiffracParams mismatch");
    if (!bit_eq_triad_common(p.triad, ref.p.triad)) return no("derived TriadConst common fields mismatch");
    if (p.have_aux_mud && !bit_eq_f32(p.mud.grav, ref.p.mud.grav)) return no("derived MudParams.grav mismatch");
    if (p.have_aux_ice && !bit_eq_f32(p.ice.pi2, ref.p.ice.pi2)) return no("derived IceParams.pi2 mismatch");
    if (p.have_aux_turb && p.turb.vartur != ref.p.turb.vartur) return no("derived S2TurbParams.vartur mismatch");
    if (p.iveg > 0 && p.veg_ilmax != ref.p.veg_ilmax) return no("derived veg_ilmax mismatch");
    if (!bit_eq_setup_const(p.setup_c, ref.p.setup_c)) return no("derived SetupConst mismatch");
    if (!bit_eq_iem_const(p.iem_c, ref.p.iem_c)) return no("derived IemConst mismatch");

    // Spherical latitude tables
    if (p.kspher > 0) {
      if (!bit_eq_vec_f32(c.coslat, ref.coslat) || !bit_eq_vec_f32(c.tanlat, ref.tanlat)) {
        return no("KSPHER > 0 derived coslat/tanlat mismatch");
      }
    }

    // Quadruplet derived packs & tables
    if (p.iquad == 1 || p.iquad == 2 || p.iquad == 3) {
      if (!bit_eq_snl2(p.snl2, ref.p.snl2) || !bit_eq_dia_ext(p.dia_ext, ref.p.dia_ext) ||
          !bit_eq_vec_f32(c.af11, ref.af11)) {
        return no("IQUAD=1/2/3 derived snl2/dia_ext/af11 mismatch");
      }
    } else if (p.iquad == 4 || p.iquad == 8) {
      if (p.mdia != ref.p.mdia || c.dia4_comps.size() != ref.dia4_comps.size() ||
          !bit_eq_vec_f32(c.dia4_af11_pool, ref.dia4_af11_pool)) {
        return no("IQUAD=4/8 derived mdia/dia4_comps/af11_pool mismatch");
      }
      for (size_t i = 0; i < ref.dia4_comps.size(); ++i) {
        if (!bit_eq_dia4_comp(c.dia4_comps[i], ref.dia4_comps[i])) {
          return no("IQUAD=4/8 derived Dia4Comp mismatch");
        }
      }
    } else if (p.iquad == 51 || p.iquad == 52 || p.iquad == 53) {
      if (!bit_eq_xnl_cfg(p.xnl_cfg, ref.p.xnl_cfg) || !bit_eq_xnl_db(c.xnl_db, ref.xnl_db)) {
        return no("IQUAD=51/52/53 derived XnlConfig/XnlDatabase mismatch");
      }
      const bool has_c_plan = (c.xnl_ring_plan != nullptr);
      const bool has_r_plan = (ref.xnl_ring_plan != nullptr);
      if (has_c_plan != has_r_plan ||
          (has_c_plan && !bit_eq_xnl_ring_plan(*c.xnl_ring_plan, *ref.xnl_ring_plan))) {
        return no("IQUAD=51/52/53 derived XnlRingPlanHost content/hash mismatch");
      }
    }

    // Triad derived packs & tables
    if (p.itriad == 1 || p.itriad == 5) {
      if (!bit_eq_triad_full(p.triad, ref.p.triad) || p.qtl2_len != ref.p.qtl2_len ||
          !bit_eq_vec_f32(c.qtl1, ref.qtl1) || !bit_eq_vec_f32(c.qtl2, ref.qtl2)) {
        return no("ITRIAD=1/5 derived TriadConst/qtl1/qtl2 mismatch");
      }
    } else if (p.itriad == 2 || p.itriad == 3) {
      if (!bit_eq_spb(p.spb, ref.p.spb) || !bit_eq_vec_f32(c.qtl1, ref.qtl1) ||
          c.qtl1_is3 != ref.qtl1_is3) {
        return no("ITRIAD=2/3 derived SpbConst/qtl1/qtl1_is3 mismatch");
      }
    } else if (p.itriad == 11) {
      if (!bit_eq_lta11(p.lta11, ref.p.lta11)) {
        return no("ITRIAD=11 derived Lta11Const mismatch");
      }
    }

    // Bragg IBRAG=1 derived FBDXY (when FB is present)
    if (p.ibrag == 1 && !c.fb.empty()) {
      if (!bit_eq_vec_f32(c.fbdxy, ref.fbdxy)) {
        return no("IBRAG=1 derived fbdxy mismatch");
      }
    }

    // QCM / GEN4 full re-derivation & bit-comparison
    if (has_qcm) {
      phys::qcm::QcmInitIn ref_qin{};
      for (int32_t j = 0; j < 7; ++j) ref_qin.pscat[j] = c.qcm_init_in.pscat[j];
      ref_qin.mkxc = c.qcm_init_in.mkxc;
      ref_qin.mkyc = c.qcm_init_in.mkyc;
      ref_qin.mdc = ref.p.mdc;
      ref_qin.msc = ref.p.msc;
      ref_qin.mcgrd = ref.p.mcgrd;
      ref_qin.nbgrpt = ref.nbgrpt;
      ref_qin.bgridp = ref.bgridp.empty() ? nullptr : ref.bgridp.data();
      ref_qin.ac2 = ref.ac2_init.data();
      ref_qin.dep2 = ref.compda_init.data() + static_cast<size_t>(ref.p.jdp2) * mc_u;
      ref_qin.spcsig = ref.spcsig.data();
      ref_qin.spcdir = ref.spcdir.data();
      ref_qin.frintf = ref.p.frintf;
      ref_qin.ddir = ref.p.ddir;
      ref_qin.grav = ref.p.grav;
      ref_qin.depmin = ref.p.depmin;
      ref_qin.pi = ref.p.pi;
      ref_qin.pi2 = ref.p.pi2;
      ref_qin.fulcir = (ref.p.fulcir != 0);
      ref_qin.isurf = ref.p.isurf;
      ref_qin.igen = ref.p.igen;
      ref_qin.pnums2 = ref.p.pnums[1];

      phys::qcm::InGrid gd_v = c.qcm.g_depth;
      gd_v.arr = c.qcm_depth_arr.empty() ? nullptr : c.qcm_depth_arr.data();
      phys::qcm::InGrid gux_v = c.qcm.g_ux;
      gux_v.arr = c.qcm_ux_arr.empty() ? nullptr : c.qcm_ux_arr.data();
      phys::qcm::InGrid guy_v = c.qcm.g_uy;
      guy_v.arr = c.qcm_uy_arr.empty() ? nullptr : c.qcm_uy_arr.data();
      phys::qcm::InGrid gwlv_v = c.qcm.g_wlev;
      gwlv_v.arr = c.qcm_wlev_arr.empty() ? nullptr : c.qcm_wlev_arr.data();

      if (!s2_populate_qcm(&ref, ref_qin, gd_v, gux_v, guy_v, gwlv_v, /*copy_ingrid_data=*/false, &rerr)) {
        return no("QCM re-derivation failed: " + rerr);
      }
      if (!bit_eq_qcm_const(c.qcm, ref.qcm) ||
          !bit_eq_vec_f32(c.qcm_kx, ref.qcm_kx) || !bit_eq_vec_f32(c.qcm_ky, ref.qcm_ky) ||
          !bit_eq_vec_f32(c.qcm_xpsc, ref.qcm_xpsc) || !bit_eq_vec_f32(c.qcm_xpd, ref.qcm_xpd) ||
          !bit_eq_vec_f32(c.qcm_ypd, ref.qcm_ypd) || !bit_eq_vec_f32(c.qcm_kxd, ref.qcm_kxd) ||
          !bit_eq_vec_f32(c.qcm_kyd, ref.qcm_kyd) || !bit_eq_vec_f64(c.qcm_wsave, ref.qcm_wsave) ||
          !bit_eq_vec_f64(c.qcm_wsavd, ref.qcm_wsavd)) {
        return no("QCM/GEN4 derived QcmConst or table mismatch against S2Params/inputs");
      }
    }
  }

  // ===============================================================================================
  // Phase 3: Full 4-sweep DAG schedule verification against the input grid & conflict graph
  // ===============================================================================================
  sched::StructGrid sg{};
  sg.mxc = p.mxc;
  sg.myc = p.myc;
  sg.mcgrd = p.mcgrd;
  sg.repeating_x = (p.kreptx > 0);
  sg.oned = (p.oned != 0);
  sg.kgrpnt = c.kgrpnt.data();
  sched::StencilModel sm{};
  sm.upwind_depth = p.propsc;
  sm.axial_downwind = (p.iqcm > 0 || p.igen == 4);
  std::vector<int32_t> grid_to_tid(ngrid, -1);
  for (int32_t s = 0; s < 4; ++s) {
    const int32_t sw = s + 1;
    const S2SweepSched& sc = c.sched[s];
    const sched::SweepBounds b = sched::serial_sweep_bounds(p.mxc, p.myc, sg.repeating_x, sg.oned, sw);
    const sched::Visitation vis = sched::serial_visitation(sg, b);
    const size_t ntasks_u = vis.tasks.size();
    if (ntasks_u == 0u || ntasks_u > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      return no("sweep visitation has invalid task count");
    }
    const int32_t ntasks = static_cast<int32_t>(ntasks_u);
    if (sc.swpdir != sw || sc.ksx != b.ksx || sc.ksy != b.ksy ||
        sc.ix1 != b.ix1 || sc.ix2 != b.ix2 || sc.iy1 != b.iy1 || sc.iy2 != b.iy2 ||
        sc.iystep != b.iystep) {
      return no("sweep schedule bounds mismatch for sweep " + std::to_string(sw));
    }
    if (sc.level_ptr.size() < 2u || sc.level_ptr.front() != 0 || sc.level_ptr.back() != ntasks) {
      return no("sweep schedule level_ptr empty or count mismatch for sweep " + std::to_string(sw));
    }
    if (sc.level_ix.size() != ntasks_u || sc.level_iy.size() != ntasks_u) {
      return no("sweep schedule task coordinate size mismatch for sweep " + std::to_string(sw));
    }
    int32_t actual_max_width = 0;
    for (size_t l = 0; l + 1 < sc.level_ptr.size(); ++l) {
      if (sc.level_ptr[l] < 0 || sc.level_ptr[l + 1] < sc.level_ptr[l]) {
        return no("sweep schedule level_ptr non-monotonic for sweep " + std::to_string(sw));
      }
      const int32_t w = sc.level_ptr[l + 1] - sc.level_ptr[l];
      if (w > actual_max_width) actual_max_width = w;
    }
    if (sc.max_width != actual_max_width) {
      return no("sweep schedule max_width mismatch for sweep " + std::to_string(sw));
    }
    std::fill(grid_to_tid.begin(), grid_to_tid.end(), -1);
    for (int32_t tid = 0; tid < ntasks; ++tid) {
      const int32_t ix = vis.tasks[static_cast<size_t>(tid)].ix;
      const int32_t iy = vis.tasks[static_cast<size_t>(tid)].iy;
      grid_to_tid[static_cast<size_t>(iy - 1) * mxc_u + static_cast<size_t>(ix - 1)] = tid;
    }
    std::vector<int32_t> order(ntasks_u, -1);
    std::vector<uint8_t> seen(ntasks_u, 0u);
    for (int32_t i = 0; i < ntasks; ++i) {
      const int32_t ix = sc.level_ix[static_cast<size_t>(i)];
      const int32_t iy = sc.level_iy[static_cast<size_t>(i)];
      if (ix < 1 || ix > p.mxc || iy < 1 || iy > p.myc) {
        return no("sweep schedule task (ix,iy) out of grid bounds for sweep " + std::to_string(sw));
      }
      const int32_t tid = grid_to_tid[static_cast<size_t>(iy - 1) * mxc_u + static_cast<size_t>(ix - 1)];
      if (tid < 0 || seen[static_cast<size_t>(tid)] != 0u) {
        return no("sweep schedule missing/duplicate task for sweep " + std::to_string(sw));
      }
      seen[static_cast<size_t>(tid)] = 1u;
      order[static_cast<size_t>(i)] = tid;
    }
    sched::Schedule sch{};
    sch.level_ptr = sc.level_ptr;
    sch.order = std::move(order);
    sch.level_of.assign(ntasks_u, -1);
    for (size_t l = 0; l + 1 < sc.level_ptr.size(); ++l) {
      for (int32_t i = sc.level_ptr[l]; i < sc.level_ptr[l + 1]; ++i) {
        sch.level_of[static_cast<size_t>(sch.order[static_cast<size_t>(i)])] = static_cast<int32_t>(l);
      }
    }
    const std::vector<sched::Access> trace = sched::structural_accesses(sg, b, vis, sm);
    const std::vector<sched::Conflict> conf = sched::derive_conflicts(trace);
    const sched::CheckResult chk = sched::check_schedule(sch, ntasks, conf);
    if (!chk.ok) {
      return no("sweep schedule conflict check failed for sweep " + std::to_string(sw) + ": " + chk.first_violation);
    }
  }
  return true;
}

// =========================================================================================================
// Release scope of the hosted S2 slice: OBSTACLE + DIFFRACTION (lane v23-s2-obs-diffr, v2.3.0; s2_case.h).
// The allowlist is exactly the option space of the pinned serial-oracle decks tests/s2/decks/v23_* (SWAN 41.51
// bbd80445, 0 IEEE-754 bit diffs CPU + CUDA): regular Cartesian 2-D grid, stationary, GEN3 WESTH or no wind,
// BSBT / SORDUP, DIA or no quadruplets, DCTA / LTA triads, Battjes-Janssen breaking, JONSWAP / COLLINS / MADSEN
// friction, obstacles with constant / Goda transmission, specular / diffuse / frequency-dependent reflection and
// freeboard dependence, and Holthuijsen (2003) diffraction. Everything else keeps its gpu-implemented status.
// =========================================================================================================
bool s2_release_scope(const S2Case& c, std::string* why) {
  auto no = [&](const std::string& w) {
    if (why) *why = "s2 release scope (outside the promoted OBSTACLE/DIFFRACTION scope, gpu-implemented): " + w;
    return false;
  };
  const S2Params& p = c.p;
  // the release S2 slice exists ONLY for obstacle / diffraction cases: every other Stage-2 deck (also one whose
  // feature rows are all gpu-validated but whose combination Transport / M1Pos refuse) never leaks into it
  if (!(p.numobs > 0 || p.idiffr == 1)) return no("NUMOBS == 0 and IDIFFR == 0 (not an OBSTACLE/DIFFRACTION case)");
  if (p.numobs < 0) return no("NUMOBS < 0");
  if (p.idiffr != 0 && p.idiffr != 1) return no("IDIFFR not in {0, 1}");
  // grid & mode
  if (p.optg != 1) return no("OPTG != 1 (curvilinear / unstructured grids)");
  if (p.oned != 0) return no("ONED != 0 (1-D mode)");
  if (p.kreptx != 0) return no("KREPTX != 0 (repeating grid)");
  if (p.kspher != 0) return no("KSPHER != 0 (spherical coordinates: no spherical obstacle/diffraction oracle deck)");
  if (p.ccurv != 0) return no("CCURV != 0");
  if (p.nstatc != 0 || p.nstatm != 0) return no("NSTATC/NSTATM != 0 (nonstationary mode)");
  if (p.icond < 0 || p.icond > 3) return no("ICOND not in {0, 1, 2, 3} (ICOND = 4 hotstart continuation)");
  if (p.dyndep != 0) return no("DYNDEP != 0 (dynamic depth)");
  if (p.icur != 0) return no("ICUR != 0 (ambient current)");
  if (p.fulcir != 1) return no("FULCIR != 1 (directional sector)");
  // numerics
  if (p.propsc != 1 && p.propsc != 2) return no("PROPSC not in {1, 2} (S&L)");
  // SWAN forces BSBT whenever diffraction is on (swanmain.ftn:4354-4359 PROPSS = PROPSN = 1): no oracle run can
  // produce IDIFFR = 1 with SORDUP, so such a spec is outside the proven scope
  if (p.idiffr == 1 && p.propsc != 1) return no("IDIFFR = 1 with PROPSC != 1 (SWAN forces BSBT with diffraction)");
  if (p.irefr != 1) return no("IREFR != 1 (refraction off)");
  if (p.itfre != 1) return no("ITFRE != 1 (frequency shift off)");
  if (p.brescl != 1) return no("BRESCL != 1 (rescaling off)");
  if (p.acupda != 1) return no("ACUPDA != 1");
  if (p.ladds != 0) return no("LADDS != 0");
  if (p.pnums[29] != real(0.0f)) return no("PNUMS(30) != 0 (under-relaxation)");
  // numerics flags of the fixtured decks (tcase.cpp / m1pos_case.cpp; Fortran INT() without a float->int cast)
  if (p.pnums[20] != real(1.0f)) return no("PNUMS(21) != 1 (stopping criterion other than SWSTPC)");
  if (!(p.pnums[31] >= real(1.0f) && p.pnums[31] < real(2.0f))) return no("INT(PNUMS(32)) != 1 (refraction formulation)");
  if (!(p.pnums[28] > real(-1.0f) && p.pnums[28] < real(1.0f)) || !(p.pnums[32] > real(-1.0f) && p.pnums[32] < real(1.0f)) ||
      !(p.pnums[34] > real(-1.0f) && p.pnums[34] < real(1.0f))) {
    return no("INT(PNUMS(29|33|35)) != 0 (CAS/CAD limiter or frequency-dependent refraction factor)");
  }
  if (p.alpc != real(0.0f)) return no("ALPC != 0 (rotated computational grid)");
  if (p.have_wavage && p.wavage != real(0.0f)) return no("WAVAGE != 0 (anti-GSE diffusion)");
  if (p.varnpl != 0 || p.varmud != 0 || p.vartur != 0 || p.varaice != 0 || p.varhice != 0) {
    return no("VARNPL/VARMUD/VARTUR/VARAICE/VARHICE != 0");
  }
  // input fields of the fixtured decks are constant: variable water level (WLEV2 feeds SWTRCF), wind and friction
  // fields have no release oracle deck
  if (p.varwlv != 0) return no("VARWLV != 0 (variable water level)");
  if (p.varwi != 0) return no("VARWI != 0 (variable wind field)");
  if (p.varfr != 0) return no("VARFR != 0 (variable bottom friction)");
  // source terms
  if (p.igen != 3) return no("IGEN != 3 (GEN1 / GEN2 / GEN4)");
  if (p.iwind != 0 && p.iwind != 5) return no("IWIND not in {0, 5} (only GEN3 WESTH wind input)");
  if (p.iwind != 0 && p.idrag != 1) return no("IDRAG != 1 (only the default Wu drag)");
  if (p.iwcap != 0 && p.iwcap != 7) return no("IWCAP not in {0, 7} (only GEN3 WESTH whitecapping)");
  if (p.iwind == 5 && p.iwcap != 7) return no("IWIND = 5 without IWCAP = 7 (WESTH wind input without WESTH whitecapping)");
  // SWIND0 linear growth (GEN3 ... AGROW, swancom1.ftn:7418)
  if (p.pwind[30] > real(1.0e-20f)) return no("PWIND(31) > 1e-20 (SWIND0 linear wind growth, AGROW)");
  if (p.iwccur != 0) return no("IWCCUR != 0");
  if (p.iquad != 0 && p.iquad != 2) return no("IQUAD not in {0, 2} (MDIA / XNL / other DIA variants)");
  if (p.itriad != 0 && p.itriad != 1 && p.itriad != 5) return no("ITRIAD not in {0, 1, 5}");
  if (p.itriad != 0 && p.ibiph != 1) return no("IBIPH != 1 with triads on");
  // SWAN 41.51 runs SWBIPM whenever IBIPH = 3 (swancom1.ftn:1681), also with triads off (TRIAD BIPH DEWIT followed by
  // OFF TRIAD / OFF SOURCES), and IBIPH = 2 calls PEREXC (swancom1.ftn:5920): only IBIPH = 0 (default,
  // swanmain.ftn:1378) and IBIPH = 1 (TRIAD default Eldeberky, swanpre1.ftn:3441) are fixtured
  if (p.ibiph != 0 && p.ibiph != 1) return no("IBIPH not in {0, 1} (SWBIPM De Wit / Saprykina biphase arms)");
  if (p.isurf != 0 && p.isurf != 1) return no("ISURF not in {0, 1} (only Battjes-Janssen breaking)");
  // oracle quirk Q1 (FINDINGS S10/S15; m1pos_case.cpp / coastal_case.cpp): with ISURF = 0 SWAN skips BRKPAR and FRABRE
  // reads an unassigned KTETA, so QB is undefined; the action limiter PHILIM branches on QB_LOC < PNUMS(28) whenever
  // PNUMS(20) < 100 (swancom1.ftn:3791, 7990). Without breaking the limiter must be off (SWAN switches it off itself
  // with OFF QUAD, swanmain.ftn:6916-6920)
  if (p.isurf == 0 && p.pnums[19] < real(100.0f)) {
    return no("ISURF = 0 with the action limiter on (PNUMS(20) < 100): PHILIM reads the undefined QB (oracle quirk Q1)");
  }
  if (p.ifrsrf != 0) return no("IFRSRF != 0");
  if (p.idisrf != 0) return no("IDISRF != 0");
  if (p.ibot < 0 || p.ibot > 3) return no("IBOT not in {0, 1, 2, 3}");
  if (p.lsetup != 0) return no("LSETUP != 0 (wave set-up)");
  if (p.lsrfb != 0) return no("LSRFB != 0 (surf beat)");
  if (p.iqcm != 0) return no("IQCM != 0 (QCM)");
  if (p.iveg != 0) return no("IVEG != 0 (vegetation)");
  if (p.imud != 0) return no("IMUD != 0 (mud)");
  if (p.iice != 0) return no("IICE != 0 (sea ice)");
  if (p.iturbv != 0) return no("ITURBV != 0 (turbulent viscosity)");
  if (p.ibrag != 0) return no("IBRAG != 0 (Bragg scattering)");
  // obstacle variants: TRANSm / DAM GODA with REFL (RSPEC | RDIFF, RFD) and FREEboard [QUAY]; d'Angremond (TRTYPE 2,
  // PRINT lines inside the sweep) and TRANS1D / TRANS2D (TRTYPE 11 / 12) have no release oracle deck
  if (p.numobs > 0) {
    if (c.obsts.size() != static_cast<size_t>(p.numobs)) return no("NUMOBS != obstacle descriptor count");
    for (const phys::ObstacleDesc& ob : c.obsts) {
      if (ob.trtype != 0 && ob.trtype != 1) return no("obstacle TRTYPE not in {0, 1} (DAM DANG / TRANS1D / TRANS2D)");
    }
  }
  return s2_release_state_scope(c, c.compda_init.data(), c.compda_init.size(), why);
}

// The state part of the release scope: the COMPDA a solve starts from (s2_load_hosted copies it into compda_init; a
// warm session reuse brings a new step COMPDA). Mirrors tcase.cpp:470-476 and m1pos_case.cpp.
bool s2_release_state_scope(const S2Case& c, const real* compda, size_t ncompda, std::string* why) {
  auto no = [&](const std::string& w) {
    if (why) *why = "s2 release scope (outside the promoted OBSTACLE/DIFFRACTION scope, gpu-implemented): " + w;
    return false;
  };
  const S2Params& p = c.p;
  if (p.mcgrd < 2 || p.mcmvar < 1) return no("invalid MCGRD / MCMVAR");
  const size_t mc_u = static_cast<size_t>(p.mcgrd);
  size_t need = 0u;
  if (!compda || !mul_size_checked(mc_u, static_cast<size_t>(p.mcmvar), &need) || ncompda != need) {
    return no("COMPDA extent differs from MCGRD * MCMVAR");
  }
  auto col = [&](int32_t j) -> const real* {
    return (j >= 0 && j < p.mcmvar) ? compda + static_cast<size_t>(j) * mc_u : nullptr;
  };
  const real* dep2 = col(p.jdp2);
  if (!dep2) return no("JDP2 outside COMPDA");
  if (!all_finite_arr(dep2, mc_u)) return no("non-finite COMPDA(:,JDP2)");
  // slot 1 is SWAN's permanent-dry point: never a task, never wet (swancom1.ftn:3289)
  if (!(dep2[0] <= p.depmin)) return no("DEP2(1) > DEPMIN (slot 1 is not dry)");
  int64_t wet = 0;
  for (size_t k = 1; k < mc_u; ++k) wet += dep2[k] > p.depmin;
  // SWSTPC divides by the wet count: an all-dry grid prints '******' in PRINT (no release deck)
  if (wet == 0) return no("no wet grid point (the accuracy ratio of SWSTPC is undefined)");
  // columns the solve reads: QB with breaking on (PHILIM / FRABRE), and any allocated input field column
  if (p.isurf == 1) {
    const real* qb = col(p.jqb);
    if (!qb) return no("JQB outside COMPDA");
    if (!all_finite_arr(qb, mc_u)) return no("non-finite COMPDA(:,JQB)");
  }
  const struct {
    int32_t j;
    const char* name;
  } fields[] = {{p.jfrc2, "JFRC2"}, {p.jwx2, "JWX2"}, {p.jwy2, "JWY2"}, {p.jwlv2, "JWLV2"}};
  for (const auto& f : fields) {
    if (f.j <= 0) continue;  // not allocated (column 1 is SWAN's alias of every unrequested column, FINDINGS S6)
    const real* a = col(f.j);
    if (!a) return no(std::string(f.name) + " outside COMPDA");
    if (!all_finite_arr(a, mc_u)) return no(std::string("non-finite COMPDA(:,") + f.name + ")");
  }
  return true;
}

bool s2_release_step_scope(const S2PreparedCase& pc, const S2StepInput& in, std::string* why) {
  return s2_release_state_scope(pc.c(), in.compda, in.ncompda, why);
}

bool s2_release_admissible(const S2Case& c, std::string* why) {
  if (!s2_admissible(c, why)) return false;
  return s2_release_scope(c, why);
}

namespace {

bool s2_populate_derived_tables(S2Case* c, std::string* err) {
  g_s2_rebuilds.fetch_add(1u, std::memory_order_relaxed);
  if (!c) {
    if (err) *err = "s2_populate_derived_tables: null case";
    return false;
  }
  S2Params& p = c->p;
  if (p.mxc < 1 || p.myc < 1 || p.mcgrd < 2 || p.mdc < 1 || p.msc < 1) {
    if (err) *err = "s2_populate_derived_tables: invalid dimensions";
    return false;
  }
  size_t nb_u = 0u, ngrid = 0u, spcdir_u = 0u;
  if (!mul_size_checked(static_cast<size_t>(p.mdc), static_cast<size_t>(p.msc), &nb_u) ||
      nb_u > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      !mul_size_checked(static_cast<size_t>(p.mxc), static_cast<size_t>(p.myc), &ngrid) ||
      !mul_size_checked(6u, static_cast<size_t>(p.mdc), &spcdir_u)) {
    if (err) *err = "s2_populate_derived_tables: dimension overflow";
    return false;
  }
  if (c->spcsig.size() != static_cast<size_t>(p.msc) || c->spcdir.size() != spcdir_u) {
    if (err) *err = "s2_populate_derived_tables: SPCSIG/SPCDIR size mismatch";
    return false;
  }
  p.nb = static_cast<int32_t>(nb_u);
  p.pi2 = real(2.0f) * p.pi;
  p.degrad = p.pi / real(180.0f);
  p.lendeg = p.rearth * p.degrad;
  p.cospc = std::cos(p.alpc);
  p.sinpc = std::sin(p.alpc);
  if (p.msc >= 2) {
    p.xis = c->spcsig[1] / c->spcsig[0];
  }

  // Spherical latitude tables (coslat, tanlat on host using exact libm cos/tan -> zero device ::tan!)
  if (p.kspher > 0) {
    if (c->kgrpnt.size() != ngrid || c->ycgrid.size() != ngrid) {
      if (err) *err = "s2_populate_derived_tables: KGRPNT/YCGRID size mismatch for KSPHER";
      return false;
    }
    c->coslat.assign(static_cast<size_t>(p.mcgrd), real(1.0f));
    c->tanlat.assign(static_cast<size_t>(p.mcgrd), real(0.0f));
    for (int32_t iy = 1; iy <= p.myc; ++iy) {
      for (int32_t ix = 1; ix <= p.mxc; ++ix) {
        const int32_t k = s2_kgrpnt(c->kgrpnt.data(), p.mxc, ix, iy);
        if (k >= 1 && k <= p.mcgrd) {
          const real lat_rad = p.degrad * (s2_grid_xy(c->ycgrid.data(), p.mxc, ix, iy) + p.yoffs);
          c->coslat[static_cast<size_t>(k - 1)] = std::cos(lat_rad);
          c->tanlat[static_cast<size_t>(k - 1)] = std::tan(lat_rad);
        }
      }
    }
  } else {
    c->coslat.clear();
    c->tanlat.clear();
  }

  // Populate WindExtConst
  {
    phys::WindExtConst& wc = p.wind_ext;
    wc.iwind = p.iwind;
    wc.iwcap = p.iwcap;
    wc.igen = p.igen;
    wc.pi = p.pi;
    wc.pi2 = p.pi2;
    wc.grav = p.grav;
    wc.ddir = p.ddir;
    wc.xis = p.xis;
    wc.frinth = p.frinth;
    wc.frintf = p.frintf;
    wc.pwtail6 = p.pwtail[5];
    wc.icewind = p.icewind;
    wc.pwind1 = p.pwind[0];
    wc.pwind2 = p.pwind[1];
    wc.pwind3 = p.pwind[2];
    wc.pwind4 = p.pwind[3];
    wc.pwind5 = p.pwind[4];
    wc.pwind6 = p.pwind[5];
    wc.pwind9 = p.pwind[8];
    wc.pwind10 = p.pwind[9];
    wc.pwind11 = p.pwind[10];
    wc.pwind12 = p.pwind[11];
    wc.pwind13 = p.pwind[12];
    wc.pwind14 = p.pwind[13];
    wc.pwind15 = p.pwind[14];
    wc.pwind16 = p.pwind[15];
    wc.pwind17 = p.pwind[16];
    wc.pwind31 = p.pwind[30];
    wc.mutant = phys::kWindMutNone;
  }

  // Populate DragExtConst
  {
    phys::DragExtConst& dc = p.drag_ext;
    dc.iwind = p.iwind;
    dc.idrag = p.idrag;
    dc.pi = p.pi;
    dc.grav = p.grav;
    dc.ddir = p.ddir;
    dc.frintf = p.frintf;
    dc.cdcap = p.cdcap;
    dc.uscap = p.uscap;
    dc.cdfac = p.cdfac;
    dc.pwind12 = p.pwind[11];
    dc.pwind13 = p.pwind[12];
    dc.mutant = phys::kDragMutNone;
  }

  // Sync common spectral scalars into ST6 if attached
  if (p.have_aux_st6) {
    p.st6.pi = p.pi;
    p.st6.grav = p.grav;
    p.st6.ddir = p.ddir;
    p.st6.frintf = p.frintf;
    p.st6.rhoa = p.pwind[15];
    p.st6.rhow = p.pwind[16];
    p.st6.rhoaw = p.pwind[8];
    p.st6.pwind31 = p.pwind[30];
    p.st6.icewind = p.icewind;
  }

  // Populate WcapExtConst (IWCAP=1,2,7) & WcapExt2Const (IWCAP=3,4,5)
  {
    phys::WcapExtConst& w1 = p.wcap_ext;
    w1.iwcap = p.iwcap;
    w1.icur = p.icur;
    w1.iwccur = p.iwccur;
    w1.pi2 = p.pi2;
    w1.grav = p.grav;
    w1.ddir = p.ddir;
    w1.pwcap1 = p.pwcap[0];
    w1.pwcap2 = p.pwcap[1];
    w1.pwcap3 = p.pwcap[2];
    w1.pwcap4 = p.pwcap[3];
    w1.pwcap9 = p.pwcap[8];
    w1.pwcap10 = p.pwcap[9];
    w1.pwcap11 = p.pwcap[10];
    w1.pwcap12 = p.pwcap[11];
    w1.pwcap14 = p.pwcap[13];
    w1.mutant = phys::kWcapMutNone;

    phys::WcapExt2Const& w2 = p.wcap_ext2;
    w2.iwcap = p.iwcap;
    w2.pi = p.pi;
    w2.grav = p.grav;
    w2.pwcap1 = p.pwcap[0];
    w2.pwcap2 = p.pwcap[1];
    w2.pwcap5 = p.pwcap[4];
    w2.pwcap6 = p.pwcap[5];
    w2.pwcap7 = p.pwcap[6];
    w2.pwcap8 = p.pwcap[7];
    w2.pwcap9 = p.pwcap[8];
    w2.pwcap10 = p.pwcap[9];
    w2.pwcap11 = p.pwcap[10];
    w2.mutant = phys::kWcap2MutNone;
  }

  // Populate SurfExtConst (ISURF=1,2,3,4,6) & SurfExt2Const (ISURF=7, IFRSRF=1)
  {
    phys::SurfExtConst& s1 = p.surf_ext;
    s1.isurf = p.isurf;
    s1.idisrf = p.idisrf;
    s1.ifrsrf = p.ifrsrf;
    s1.igen = p.igen;
    s1.pi = p.pi;
    s1.ddir = p.ddir;
    s1.psurf1 = p.psurf[0];
    s1.psurf2 = p.psurf[1];
    s1.psurf4 = p.psurf[3];
    s1.psurf5 = p.psurf[4];
    s1.psurf6 = p.psurf[5];
    s1.psurf7 = p.psurf[6];
    s1.psurf8 = p.psurf[7];
    s1.psurf15 = p.psurf[14];
    s1.mutant = phys::kSurfMutNone;

    phys::SurfExt2Const& s2 = p.surf_ext2;
    s2.isurf = p.isurf;
    s2.idisrf = p.idisrf;
    s2.ifrsrf = p.ifrsrf;
    s2.igen = p.igen;
    s2.pi = p.pi;
    s2.pi2 = p.pi2;
    s2.ddir = p.ddir;
    s2.frintf = p.frintf;
    s2.pwtail1 = p.pwtail[0];
    s2.psurf1 = p.psurf[0];
    s2.psurf2 = p.psurf[1];
    s2.psurf4 = p.psurf[3];
    s2.psurf5 = p.psurf[4];
    s2.psurf15 = p.psurf[14];
    s2.psurf16 = p.psurf[15];
    s2.psurf17 = p.psurf[16];
    s2.psurf18 = p.psurf[17];
    s2.mutant = phys::kWcap2MutNone;
  }

  // Populate SbotExtConst & BiphaseExtConst
  {
    p.sbot_ext.ibot = p.ibot;
    p.sbot_ext.pi = p.pi;
    p.sbot_ext.grav = p.grav;
    p.sbot_ext.pbot6 = p.pbot[5];
    p.sbot_ext.pbot7 = p.pbot[6];
    p.sbot_ext.pbot8 = p.pbot[7];
    p.sbot_ext.pbot9 = p.pbot[8];
    p.sbot_ext.mutant = phys::kSbotExtMutNone;

    p.biph_ext.ibiph = p.ibiph;
    p.biph_ext.pi = p.pi;
    p.biph_ext.pi2 = p.pi2;
    p.biph_ext.grav = p.grav;
    p.biph_ext.ddir = p.ddir;
    p.biph_ext.ptriad4 = p.ptriad[3];
    p.biph_ext.ptriad9 = p.ptriad[8];
    p.biph_ext.mutant = phys::kSbotExtMutNone;
  }

  // Populate DiffracParams
  {
    phys::DiffracParams& df = p.diffrac;
    df.idiffr = p.idiffr;
    df.smpar = p.pdiffr[0];
    df.smnum = p.pdiffr[1];
    df.cgmod = p.pdiffr[2];
    df.optg = p.optg;
    df.kspher = p.kspher;
    df.numobs = p.numobs;
    df.dx = p.dx;
    df.dy = p.dy;
    df.cospc = p.cospc;
    df.sinpc = p.sinpc;
    df.depmin = p.depmin;
    df.grav = p.grav;
    df.degrad = p.degrad;
    df.lendeg = p.lendeg;
    df.yoffs = p.yoffs;
    df.ddir = p.ddir;
    df.frintf = p.frintf;
    df.frinth = p.frinth;
    df.pwtail1 = p.pwtail[0];
  }

  // Sync Mud / Ice / Veg scalars
  if (p.have_aux_mud) p.mud.grav = p.grav;
  if (p.have_aux_ice) p.ice.pi2 = p.pi2;
  p.veg_ilmax = static_cast<int32_t>(c->veg_layers.size());

  // Reset ALL optional derived packs/tables before populating active ones (100% pure & idempotent)
  p.snl2 = Snl2Const{};
  p.dia_ext = phys::DiaExtConst{};
  p.triad = TriadConst{};
  p.spb = phys::SpbConst{};
  p.lta11 = phys::Lta11Const{};
  p.xnl_cfg = phys::xnl::XnlConfig{};
  c->af11.clear();
  c->qtl1.clear();
  c->qtl2.clear();
  c->qtl1_is3.clear();
  c->pair_is1.clear();
  c->pair_is2.clear();
  c->dia4_comps.clear();
  c->dia4_af11_pool.clear();
  c->xnl_db = phys::xnl::XnlDatabase{};
  c->xnl_ring_plan.reset();
  p.qtl2_len = 0;

  // Always copy PTRIAD(1..10) into p.triad.ptriad (so IQUAD Ursell gate PTRIAD(3) works even when ITRIAD=0)
  for (int32_t i = 0; i < 10; ++i) p.triad.ptriad[i] = p.ptriad[i];
  p.triad.pi = p.pi;
  p.triad.grav = p.grav;
  p.triad.ddir = p.ddir;
  p.triad.frintf = p.frintf;
  p.triad.fulcir = p.fulcir;

  // Build DIA tables (IQUAD = 1, 2, 3) and LTA/DCTA tables (ITRIAD = 1, 5) via verbatim FAC4WW/FAC3WW
  const bool need_dia = (p.iquad == 1 || p.iquad == 2 || p.iquad == 3);
  const bool need_lta_dcta = (p.itriad == 1 || p.itriad == 5);
  if (need_dia || need_lta_dcta) {
    if (p.msc < 4 || p.mdc < 2) {
      if (err) *err = "s2_populate_derived_tables: DIA/LTA/DCTA require MSC >= 4 and MDC >= 2";
      return false;
    }
    TInput tin{};
    tin.mdc = p.mdc;
    tin.msc = p.msc;
    tin.iquad = need_dia ? 2 : 0;  // FAC4WW tables identical for IQUAD=1,2,3
    tin.itriad = need_lta_dcta ? p.itriad : 0;
    tin.ibiph = 1;                 // nl_build_tables builds FAC3WW independent of IBIPH
    tin.isurf = p.isurf;
    tin.icur = 0;
    tin.dyndep = 0;
    tin.fulcir = p.fulcir;
    tin.grav = p.grav;
    tin.pi = p.pi;
    tin.ddir = p.ddir;
    tin.frintf = p.frintf;
    tin.depmin = p.depmin;
    tin.spcsig = c->spcsig.data();
    tin.pwtail.assign(p.pwtail, p.pwtail + 8);

    NlTables nlt{};
    nlt.k.mdc = p.mdc;
    nlt.k.msc = p.msc;
    nlt.k.iquad = tin.iquad;
    nlt.k.itriad = tin.itriad;
    nlt.k.ibiph = tin.ibiph;
    nlt.k.grav = p.grav;
    nlt.k.pi = p.pi;
    nlt.k.ddir = p.ddir;
    nlt.k.frintf = p.frintf;
    nlt.k.q.dal1 = p.pquad[0];
    nlt.k.q.pquad2 = p.pquad[1];
    nlt.k.q.snlcs1 = p.pquad[2];
    nlt.k.q.snlcs2 = p.pquad[3];
    nlt.k.q.snlcs3 = p.pquad[4];
    for (int32_t i = 0; i < 10; ++i) nlt.k.t.ptriad[i] = p.ptriad[i];
    for (int32_t i = 0; i < 8; ++i) nlt.k.pwtail[i] = p.pwtail[i];
    nlt.k.t.itriad = tin.itriad;
    const size_t dcta_m4 = (static_cast<size_t>(p.msc) * static_cast<size_t>(p.msc - 1)) / 2u;
    if (dcta_m4 > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      if (err) *err = "s2_populate_derived_tables: DCTA msc4d overflow";
      return false;
    }
    nlt.k.t.msc4d = (p.itriad == 5 && p.tcoll != 0) ? static_cast<int32_t>(dcta_m4) : 0;
    nlt.k.t.pi = p.pi;
    nlt.k.t.grav = p.grav;
    nlt.k.t.ddir = p.ddir;
    nlt.k.t.frintf = p.frintf;
    nlt.k.t.fulcir = p.fulcir;

    std::string nlerr;
    if (!nl_build_tables(tin, &nlt, &nlerr)) {
      if (err) *err = "s2 nl_build_tables: " + nlerr;
      return false;
    }
    p.xis = nlt.xis;
    if (need_dia) {
      p.snl2 = nlt.k.q;
      c->af11 = std::move(nlt.af11);
      // Mirror FAC4WW fields into DiaExtConst (for IQUAD=1 and IQUAD=3)
      phys::DiaExtConst& dq = p.dia_ext;
      dq.idp = nlt.k.q.idp;
      dq.idp1 = nlt.k.q.idp1;
      dq.idm = nlt.k.q.idm;
      dq.idm1 = nlt.k.q.idm1;
      dq.isp = nlt.k.q.isp;
      dq.isp1 = nlt.k.q.isp1;
      dq.ism = nlt.k.q.ism;
      dq.ism1 = nlt.k.q.ism1;
      dq.islow = nlt.k.q.islow;
      dq.ishgh = nlt.k.q.ishgh;
      dq.isclw = nlt.k.q.isclw;
      dq.ischg = nlt.k.q.ischg;
      dq.msc4mi = nlt.k.q.msc4mi;
      dq.msc4ma = nlt.k.q.msc4ma;
      dq.mdc4mi = nlt.k.q.mdc4mi;
      dq.mdc4ma = nlt.k.q.mdc4ma;
      for (int32_t j = 0; j < 8; ++j) {
        dq.awg[j] = nlt.k.q.awg[j];
        dq.swg[j] = nlt.k.q.awg[j] * nlt.k.q.awg[j];
      }
      dq.snlc1 = nlt.k.q.snlc1;
      dq.dal1 = nlt.k.q.dal1;
      dq.dal2 = nlt.k.q.dal2;
      dq.dal3 = nlt.k.q.dal3;
      dq.fachfr = nlt.k.q.fachfr;
      dq.pquad2 = p.pquad[1];
      dq.snlcs1 = nlt.k.q.snlcs1;
      dq.snlcs2 = nlt.k.q.snlcs2;
      dq.snlcs3 = nlt.k.q.snlcs3;
      dq.pi = p.pi;
      dq.mutant = phys::kNlExtMutNone;
      phys::dia_ext_init_derived(dq);
    }
    if (need_lta_dcta) {
      p.triad = nlt.k.t;
      p.qtl2_len = nlt.qtl2_len;
      if (p.qtl2_len > 0 && p.jdp2 >= 0 &&
          c->compda_init.size() >= static_cast<size_t>(p.jdp2 + 1) * static_cast<size_t>(p.mcgrd)) {
        const real* dep2 = c->compda_init.data() + static_cast<int64_t>(p.jdp2) * p.mcgrd;
        c->qtl2.resize(static_cast<size_t>(p.mcgrd) * static_cast<size_t>(p.qtl2_len));
        for (int32_t k = 0; k < p.mcgrd; ++k) {
          nl_qtl2_point(tin, nlt, dep2[k],
                        c->qtl2.data() + static_cast<int64_t>(k) * p.qtl2_len);
        }
      }
      c->qtl1 = std::move(nlt.qtl1);
    }
  }

  // Build SPB / FTIM tables (ITRIAD = 2, 3)
  if (p.itriad == 2 || p.itriad == 3) {
    phys::SpbConst& sc = p.spb;
    sc.itriad = p.itriad;
    sc.itrf = static_cast<int32_t>(p.ptriad[9]);
    if (sc.itrf < 1 || sc.itrf > 4) sc.itrf = 2;
    sc.ptriad1 = p.ptriad[0];
    sc.ptriad4 = p.ptriad[3];
    sc.ptriad5 = p.ptriad[4];
    sc.ptriad6 = p.ptriad[5];
    sc.ptriad7 = p.ptriad[6];
    sc.ptriad8 = p.ptriad[7];
    sc.pi = p.pi;
    sc.pi2 = p.pi2;
    sc.grav = p.grav;
    sc.ddir = p.ddir;
    sc.frintf = p.frintf;
    sc.depmin = p.depmin;
    sc.fulcir = p.fulcir;
    if (sc.ptriad8 >= real(0.0f)) {
      const real pwdth = sc.ptriad8 * p.degrad;
      sc.idw = static_cast<int32_t>(std::lround(pwdth / (real(2.0f) * p.ddir)));
    } else {
      sc.idw = -1;
    }
    sc.mutant = phys::kNlExtMutNone;
    const int32_t npairs = phys::spb_pair_count(p.msc);
    c->qtl1.resize(static_cast<size_t>(npairs));
    c->qtl1_is3.resize(static_cast<size_t>(npairs));
    phys::spb_build_qtri1(sc, p.msc, c->spcsig.data(), c->qtl1.data(), c->qtl1_is3.data());
  }

  // Build LTA11 tables (ITRIAD = 11)
  if (p.itriad == 11) {
    phys::Lta11Const& lc = p.lta11;
    lc.itriad = 11;
    lc.itrf = static_cast<int32_t>(p.ptriad[9]);
    lc.ptriad1 = p.ptriad[0];
    lc.ptriad2 = p.ptriad[1];
    lc.ptriad5 = p.ptriad[4];
    lc.pi = p.pi;
    lc.grav = p.grav;
    lc.ddir = p.ddir;
    lc.depmin = p.depmin;
    lc.fulcir = p.fulcir;
    if (p.ptriad[7] >= real(0.0f)) {
      const real pwdth = p.ptriad[7] * p.degrad;
      lc.idw = static_cast<int32_t>(std::lround(pwdth / (real(2.0f) * p.ddir)));
    } else {
      lc.idw = -1;
    }
    lc.mutant = phys::kSbotExtMutNone;
    phys::lta11_init_indices(lc, p.msc, c->spcsig.data());
  }

  // Build MDIA (IQUAD=4), SWSNL8 (IQUAD=8), or XNL/WRT (IQUAD=51,52,53) tables (Merge #53)
  if (p.iquad == 4) {
    if (p.msc < 4 || p.mdc < 2) {
      if (err) *err = "s2_populate_derived_tables: MDIA4 requires MSC >= 4 and MDC >= 2";
      return false;
    }
    const phys::xnl::Dia4Table dt = phys::xnl::mdia4_build_default(
        c->spcsig.data(), p.msc, p.mdc, p.ddir, p.grav, p.pwtail[0],
        p.pquad[2], p.pquad[3], p.pquad[4], p.pi);
    c->dia4_comps = dt.comps;
    c->dia4_af11_pool = dt.af11_pool;
    p.mdia = static_cast<int32_t>(c->dia4_comps.size());
  } else if (p.iquad == 8) {
    if (p.msc < 4 || p.mdc < 2) {
      if (err) *err = "s2_populate_derived_tables: SWSNL8 requires MSC >= 4 and MDC >= 2";
      return false;
    }
    c->dia4_comps.clear();
    c->dia4_af11_pool.clear();
    c->dia4_comps.push_back(phys::xnl::fac4ww_build_one(
        c->spcsig.data(), p.msc, p.mdc, p.ddir, p.grav, p.pwtail[0],
        p.pquad[0], p.pquad[1], real(0.0f), real(0.0f),
        p.pquad[2], p.pquad[3], p.pquad[4], p.pi, c->dia4_af11_pool));
    p.mdia = 1;
  } else if (p.iquad == 51 || p.iquad == 52 || p.iquad == 53) {
    if (p.msc < 4 || p.mdc < 2) {
      if (err) *err = "s2_populate_derived_tables: XNL requires MSC >= 4 and MDC >= 2";
      return false;
    }
    if (!p.have_xnl_iq_search || p.xnl_iq_search != 0) {
      if (err) *err = "s2_finalize_host_tables: authoritative XNL.IQ_SEARCH missing or != 0 (L0314)";
      return false;
    }
    if (!p.have_xnl_cfg_present || p.xnl_cfg_present != 0) {
      if (err) *err = "s2_finalize_host_tables: authoritative XNL.CFG_EXISTS missing or != 0 (L0314)";
      return false;
    }
    const real rad2deg = real(180.0f) / p.pi;
    const real dird1 = c->spcdir[0] * rad2deg;
    const real dird_last = c->spcdir[static_cast<size_t>(p.mdc - 1)] * rad2deg;
    p.xnl_cfg = phys::xnl::xnl_make_config(p.iquad - 50, 3, p.grav, -p.pwtail[0],
                                           p.depmin, dird1, dird_last, p.pi);
    p.xnl_cfg.iq_search = p.xnl_iq_search;
    if (!phys::xnl::xnl_config_admissible(p.xnl_cfg)) {
      if (err) *err = "s2_finalize_host_tables: XNL config inadmissible (L0314)";
      return false;
    }
    if (p.jdp2 < 0 || p.jdp2 >= p.mcmvar ||
        c->compda_init.size() < static_cast<size_t>(p.jdp2 + 1) * static_cast<size_t>(p.mcgrd)) {
      if (err) *err = "s2_finalize_host_tables: missing DEP2 for XNL init";
      return false;
    }
    const real* const dep2 = c->compda_init.data() + static_cast<int64_t>(p.jdp2) * p.mcgrd;
    uint32_t xev = 0u;
    if (!c->xnl_db.init<false>(p.xnl_cfg, c->spcsig.data(), p.msc, p.mdc, dep2 + 1, p.mcgrd - 1,
                               false, &xev)) {
      if (err) *err = "s2_finalize_host_tables: XnlDatabase::init failed (ev=" + std::to_string(xev) + ")";
      return false;
    }
    if (phys::xnl::xnl_crown_strict_admissible(p.xnl_cfg) && p.msc <= 255 && p.mdc <= 255) {
      auto rplan = std::make_shared<phys::xnl::XnlRingPlanHost>();
      const phys::xnl::XnlPlanStatus pst = rplan->build<false>(
          p.xnl_cfg, c->spcsig.data(), c->spcdir.data(), p.msc, p.mdc, dep2 + 1, p.mcgrd - 1);
      if (pst != phys::xnl::XnlPlanStatus::kOk) {
        if (err) {
          *err = "s2_finalize_host_tables: XnlRingPlanHost::build failed (status=" +
                 std::to_string(static_cast<int32_t>(pst)) + ")";
        }
        return false;
      }
      c->xnl_ring_plan = std::move(rplan);
    }
  }
  if (p.have_vartur) p.turb.vartur = p.vartur;

  // Build SWFBXY table on host when IBRAG=1 and caller provided FB (SWAN 41.51 SwanBraggScat.ftn90:561-765)
  if (p.ibrag == 1 && c->fbdxy.empty() && !c->fb.empty() &&
      p.brag.mkbx >= 2 && p.brag.mkby >= 2 &&
      p.jdp2 >= 0 && p.jdp2 < p.mcmvar &&
      c->compda_init.size() >= static_cast<size_t>(p.jdp2 + 1) * static_cast<size_t>(p.mcgrd)) {
    const size_t stride = static_cast<size_t>(p.mdc) * static_cast<size_t>(p.mdc) * static_cast<size_t>(p.msc);
    c->fbdxy.assign(static_cast<size_t>(p.mcgrd) * stride, real(0.0f));
    const real* const dep2 = c->compda_init.data() + static_cast<size_t>(p.jdp2) * static_cast<size_t>(p.mcgrd);
    const real* const mud2 = (p.imud == 1 && p.varmud != 0 && p.jmudl2 >= 0 && p.jmudl2 < p.mcmvar)
                                 ? (c->compda_init.data() + static_cast<size_t>(p.jmudl2) * static_cast<size_t>(p.mcgrd))
                                 : nullptr;
    std::vector<real> kw(static_cast<size_t>(p.msc), real(0.0f));
    const real* const ecos = c->spcdir.data() + p.mdc;
    const real* const esin = c->spcdir.data() + 2 * p.mdc;
    for (int32_t k1 = 1; k1 <= p.mcgrd; ++k1) {
      const real d = dep2[static_cast<size_t>(k1 - 1)];
      if (!(d > p.depmin)) continue;
      for (int32_t is = 0; is < p.msc; ++is) {
        const phys::DispParams dp = phys::kscip1_point(c->spcsig[static_cast<size_t>(is)], d, p.grav);
        if (p.imud == 1) {
          const real dm = mud2 ? mud2[static_cast<size_t>(k1 - 1)] : p.mud.dm_const;
          kw[static_cast<size_t>(is)] = phys::kscip2_point(p.mud, c->spcsig[static_cast<size_t>(is)], d, dm, dp).disp.k;
        } else {
          kw[static_cast<size_t>(is)] = dp.k;
        }
      }
      s2_swfb_point(p, k1, d, kw.data(), ecos, esin, c->fb.data(),
                    c->fbdxy.data() + static_cast<size_t>(k1 - 1) * stride);
    }
  }

  // Populate SetupConst (LSETUP = 1, 2) and IemConst (LSRFB = 1) (Merge #54)
  {
    phys::setup::SetupConst& sc = p.setup_c;
    sc.mxc = p.mxc;
    sc.myc = p.myc;
    sc.mcgrd = p.mcgrd;
    sc.mdc = p.mdc;
    sc.msc = p.msc;
    sc.depmin = p.depmin;
    sc.grav = p.grav;
    sc.ddir = p.ddir;
    sc.frintf = p.frintf;
    sc.oned = p.oned;
    sc.cospc = p.cospc;
    sc.sinpc = p.sinpc;
    sc.lsetup = p.lsetup;
    sc.psetup2 = p.psetup[1];
    sc.pnums23 = p.pnums[22];
    sc.pnums24 = p.pnums[23];
    sc.pnums25 = p.pnums[24];
  }
  {
    phys::srfb::IemConst& ic = p.iem_c;
    ic.mxc = p.mxc;
    ic.myc = p.myc;
    ic.mcgrd = p.mcgrd;
    ic.mdc = p.mdc;
    ic.msc = p.msc;
    ic.depmin = p.depmin;
    ic.dx = p.dx;
    ic.grav = p.grav;
    ic.pi = p.pi;
    ic.pi2 = p.pi2;
    ic.ddir = p.ddir;
    ic.frintf = p.frintf;
    ic.rho = p.rho;
    ic.gamma = p.psurf[1];
    ic.dfiem = p.srfb_dfiem;
    ic.e_trsh = p.srfb_e_trsh;
    ic.nmax = p.srfb_nmax;
    ic.sflog = p.srfb_sflog;
  }
  return true;
}

bool s2_build_sweep_schedules(S2Case* c, std::string* err) {
  g_s2_rebuilds.fetch_add(1u, std::memory_order_relaxed);
  const S2Params& p = c->p;
  size_t ngrid = 0u;
  if (!mul_size_checked(static_cast<size_t>(p.mxc), static_cast<size_t>(p.myc), &ngrid) ||
      c->kgrpnt.size() != ngrid) {
    if (err) *err = "s2_build_sweep_schedules: KGRPNT size mismatch";
    return false;
  }
  // Build and conflict-prove all 4 sweep DAG level schedules via swg::sched!
  sched::StructGrid sg{};
  sg.mxc = p.mxc;
  sg.myc = p.myc;
  sg.mcgrd = p.mcgrd;
  sg.repeating_x = (p.kreptx > 0);
  sg.oned = (p.oned != 0);
  sg.kgrpnt = c->kgrpnt.data();

  sched::StencilModel sm{};
  sm.upwind_depth = p.propsc;  // 1 BSBT, 2 SORDUP, 3 S&L
  sm.axial_downwind = (p.iqcm > 0 || p.igen == 4);

  for (int32_t sw = 1; sw <= 4; ++sw) {
    const sched::SweepBounds b = sched::serial_sweep_bounds(p.mxc, p.myc, sg.repeating_x, sg.oned, sw);
    const sched::Visitation vis = sched::serial_visitation(sg, b);
    const int32_t ntasks = static_cast<int32_t>(vis.tasks.size());
    const std::vector<sched::Access> trace = sched::structural_accesses(sg, b, vis, sm);
    const std::vector<sched::Conflict> conf = sched::derive_conflicts(trace);

    sched::Dag dag{};
    std::string derr;
    if (!sched::dag_from_conflicts(ntasks, conf, &dag, &derr)) {
      if (err) *err = "s2 dag_from_conflicts sweep " + std::to_string(sw) + ": " + derr;
      return false;
    }
    const sched::DagCheck dchk = sched::check_dag(dag, ntasks, conf);
    if (!dchk.ok) {
      if (err) *err = "s2 check_dag sweep " + std::to_string(sw) + ": " + dchk.first_violation;
      return false;
    }
    const sched::Schedule sch = sched::levels_from_conflicts(ntasks, conf);
    const sched::CheckResult schk = sched::check_schedule(sch, ntasks, conf);
    if (!schk.ok) {
      if (err) *err = "s2 check_schedule sweep " + std::to_string(sw) + ": " + schk.first_violation;
      return false;
    }

    S2SweepSched& dst = c->sched[sw - 1];
    dst.swpdir = sw;
    dst.ksx = b.ksx;
    dst.ksy = b.ksy;
    dst.ix1 = b.ix1;
    dst.ix2 = b.ix2;
    dst.iy1 = b.iy1;
    dst.iy2 = b.iy2;
    dst.iystep = b.iystep;
    dst.level_ptr = sch.level_ptr;
    dst.level_ix.resize(sch.order.size());
    dst.level_iy.resize(sch.order.size());
    for (size_t i = 0; i < sch.order.size(); ++i) {
      const sched::Task& t = vis.tasks[static_cast<size_t>(sch.order[i])];
      dst.level_ix[i] = t.ix;
      dst.level_iy[i] = t.iy;
    }
    dst.max_width = sch.max_width();
    dst.raw_edges = 0;
    dst.war_edges = 0;
    for (const sched::Conflict& cf : conf) {
      if (cf.kind == sched::kRAW) ++dst.raw_edges;
      else if (cf.kind == sched::kWAR) ++dst.war_edges;
    }
  }
  return true;
}

bool s2_populate_qcm(S2Case* c, const phys::qcm::QcmInitIn& qin, const phys::qcm::InGrid& g_depth,
                     const phys::qcm::InGrid& g_ux, const phys::qcm::InGrid& g_uy,
                     const phys::qcm::InGrid& g_wlev, bool copy_ingrid_data, std::string* err) {
  g_s2_rebuilds.fetch_add(1u, std::memory_order_relaxed);
  if (!c) {
    if (err) *err = "s2_populate_qcm: null case";
    return false;
  }
  S2Params& p = c->p;
  if (p.mxc < 1 || p.myc < 1 || p.mcgrd < 2 || p.mdc < 2 || p.msc < 4 || p.mcmvar < 1) {
    if (err) *err = "s2_populate_qcm: invalid grid/spectral dimensions";
    return false;
  }
  const size_t mc_u = static_cast<size_t>(p.mcgrd);
  size_t nb_u = 0u, nac = 0u, ncomp = 0u, spcdir_u = 0u;
  if (!mul_size_checked(static_cast<size_t>(p.mdc), static_cast<size_t>(p.msc), &nb_u) ||
      !mul_size_checked(mc_u, nb_u, &nac) ||
      !mul_size_checked(static_cast<size_t>(p.mcmvar), mc_u, &ncomp) ||
      !mul_size_checked(6u, static_cast<size_t>(p.mdc), &spcdir_u) ||
      c->spcsig.size() != static_cast<size_t>(p.msc) || c->spcdir.size() != spcdir_u ||
      c->ac2_init.size() != nac || c->compda_init.size() != ncomp ||
      p.jdp2 <= 0 || p.jdp2 >= p.mcmvar) {
    if (err) *err = "s2_populate_qcm: case backing arrays invalid";
    return false;
  }
  if (c->nbgrpt <= 0 || (c->bgridp.size() % 6u) != 0u ||
      (c->bgridp.size() / 6u) != static_cast<size_t>(c->nbgrpt)) {
    if (err) *err = "s2_populate_qcm: valid BGRIDP boundary points required";
    return false;
  }
  for (size_t i = 0; i < static_cast<size_t>(c->nbgrpt); ++i) {
    const int32_t ic = c->bgridp[6u * i];
    if (ic < 1 || ic > p.mcgrd) {
      if (err) *err = "s2_populate_qcm: BGRIDP index out of [1, MCGRD]";
      return false;
    }
  }
  if (p.igen == 4 && p.isurf > 0 && (p.mxc < 2 || p.myc < 2)) {
    if (err) *err = "s2_populate_qcm: GEN4 breaking requires MXC >= 2 and MYC >= 2";
    return false;
  }
  constexpr real kMaxQcmCoord = real(1.0e17f);
  if (!std::isfinite(p.xpc) || !std::isfinite(p.ypc) ||
      std::fabs(p.xpc) > kMaxQcmCoord || std::fabs(p.ypc) > kMaxQcmCoord ||
      !all_bounded_arr(c->xcgrid.data(), c->xcgrid.size(), kMaxQcmCoord) ||
      !all_bounded_arr(c->ycgrid.data(), c->ycgrid.size(), kMaxQcmCoord)) {
    if (err) *err = "s2_populate_qcm: grid coordinates (xpc/ypc/xcgrid/ycgrid) non-finite or > 1e17";
    return false;
  }
  if (!all_bounded_arr(c->spcdir.data(), static_cast<size_t>(p.mdc), real(1.0e6f))) {
    if (err) *err = "s2_populate_qcm: SPCDIR angles out of safe range";
    return false;
  }
  if (p.iqcm > 0 && p.icur == 1 &&
      (!std::isfinite(p.cosvc) || !std::isfinite(p.sinvc) ||
       std::fabs(p.cosvc) > real(1.0f) || std::fabs(p.sinvc) > real(1.0f))) {
    if (err) *err = "s2_populate_qcm: cosvc/sinvc magnitude exceeds 1.0";
    return false;
  }
  if (!validate_qcm_init_in_scat(qin, err)) return false;
  if (qin.mkxc > 65536 || qin.mkyc > 65536) {
    if (err) *err = "s2_populate_qcm: mkxc/mkyc exceeds safe limit";
    return false;
  }
  if (copy_ingrid_data) {
    const bool need_dep = (p.iqcm == 1 || (p.igen == 4 && p.isurf > 0));
    const bool need_cur = (p.iqcm > 0 && p.icur == 1);
    const bool need_wlv = (p.iqcm == 1 && p.varwlv != 0);
    if (!validate_ingrid(g_depth, nullptr, need_dep, "g_depth", err)) return false;
    if (!validate_ingrid(g_ux, nullptr, need_cur, "g_ux", err)) return false;
    if (!validate_ingrid(g_uy, nullptr, need_cur, "g_uy", err)) return false;
    if (!validate_ingrid(g_wlev, nullptr, need_wlv, "g_wlev", err)) return false;
  }

  // Verify wet depths & positive boundary depths before invoking swqcinit (avoids NaN -> int UB)
  const real* const dep2 = c->compda_init.data() + static_cast<size_t>(p.jdp2) * mc_u;
  bool any_wet = false;
  for (size_t k = 0; k < mc_u; ++k) {
    if (!std::isfinite(dep2[k])) {
      if (err) *err = "s2_populate_qcm: non-finite DEP2";
      return false;
    }
    if (dep2[k] > p.depmin) any_wet = true;
  }
  if (!any_wet && qin.pscat[4] == real(0.0f) && qin.pscat[5] == real(0.0f)) {
    if (err) *err = "s2_populate_qcm: no wet grid points (DEP2 > DEPMIN)";
    return false;
  }
  for (size_t ib = 0; ib < static_cast<size_t>(c->nbgrpt); ++ib) {
    if (c->bgridp[6u * ib + 1u] != 1) continue;
    const int32_t ic = c->bgridp[6u * ib];
    const real* ac_pt = c->ac2_init.data() + static_cast<size_t>(ic - 1) * nb_u;
    bool any_nz = false;
    for (size_t b = 0; b < nb_u; ++b) {
      if (ac_pt[b] < real(0.0f)) {
        if (err) *err = "s2_populate_qcm: negative boundary AC2";
        return false;
      }
      if (ac_pt[b] > real(0.0f)) any_nz = true;
    }
    if (any_nz && !(dep2[static_cast<size_t>(ic - 1)] > real(0.0f))) {
      if (err) *err = "s2_populate_qcm: non-positive depth at active boundary point";
      return false;
    }
  }

  const real pi2 = real(2.0f) * p.pi;
  const real cospc = std::cos(p.alpc);
  const real sinpc = std::sin(p.alpc);
  phys::qcm::QcmInitIn qin_use = qin;
  qin_use.mdc = p.mdc;
  qin_use.msc = p.msc;
  qin_use.mcgrd = p.mcgrd;
  qin_use.nbgrpt = c->nbgrpt;
  qin_use.bgridp = c->bgridp.data();
  qin_use.ac2 = c->ac2_init.data();
  qin_use.dep2 = dep2;
  qin_use.spcsig = c->spcsig.data();
  qin_use.spcdir = c->spcdir.data();
  qin_use.frintf = p.frintf;
  qin_use.ddir = p.ddir;
  qin_use.grav = p.grav;
  qin_use.depmin = p.depmin;
  qin_use.pi = p.pi;
  qin_use.pi2 = pi2;
  qin_use.fulcir = (p.fulcir != 0);
  qin_use.isurf = p.isurf;
  qin_use.igen = p.igen;
  qin_use.pnums2 = p.pnums[1];

  const phys::qcm::QcmInitOut qo = phys::qcm::swqcinit(qin_use);
  if (qo.sdev_missing || !std::isfinite(qo.sdev) || !(qo.sdev > real(0.0f)) ||
      !std::isfinite(qo.kmean) || qo.mkxc <= 0 || qo.mkyc <= 0 ||
      qo.ncoz < 2 || (qo.ncoz % 2) != 0 || qo.lensav <= 0 || qo.lenwft <= 0) {
    if (err) *err = "s2_populate_qcm: swqcinit failed or produced invalid spectral/FFT sizes";
    return false;
  }
  if (p.isurf > 0 && p.igen == 4 &&
      (qo.mxd <= 1 || qo.myd <= 1 || qo.lensvd <= 0 || qo.lenwfd <= 0)) {
    if (err) *err = "s2_populate_qcm: swqcinit GEN4 breaking produced invalid mxd/myd/lensvd";
    return false;
  }
  if (!all_bounded_arr(qo.kx.data(), qo.kx.size(), kMaxQcmCoord) ||
      !all_bounded_arr(qo.ky.data(), qo.ky.size(), kMaxQcmCoord) ||
      !all_bounded_arr(qo.xpsc.data(), qo.xpsc.size(), kMaxQcmCoord) ||
      !all_bounded_arr(qo.xpd.data(), qo.xpd.size(), kMaxQcmCoord) ||
      !all_bounded_arr(qo.ypd.data(), qo.ypd.size(), kMaxQcmCoord) ||
      !all_bounded_arr(qo.kxd.data(), qo.kxd.size(), kMaxQcmCoord) ||
      !all_bounded_arr(qo.kyd.data(), qo.kyd.size(), kMaxQcmCoord)) {
    if (err) *err = "s2_populate_qcm: swqcinit produced non-finite or > 1e17 coordinate/wavenumber";
    return false;
  }

  std::vector<double> wsave_tmp;
  phys::qcm::fft::Fft2Plan plan_ft_tmp{};
  wsave_tmp.assign(static_cast<size_t>(qo.lensav), 0.0);
  if (phys::qcm::fft::cfft2i(qo.ncoz, qo.ncoz, wsave_tmp.data(), qo.lensav) != 0) {
    if (err) *err = "s2_populate_qcm: cfft2i(ncoz) failed";
    return false;
  }
  plan_ft_tmp = phys::qcm::fft::fft2_plan(qo.ncoz, qo.ncoz, qo.ncoz, qo.lensav, qo.lenwft);
  if (plan_ft_tmp.ier_pre != 0) {
    if (err) *err = "s2_populate_qcm: plan_ft ier_pre != 0";
    return false;
  }

  std::vector<double> wsavd_tmp;
  phys::qcm::fft::Fft2Plan plan_fd_tmp{};
  if (qo.mxd > 0 && qo.myd > 0 && qo.lensvd > 0) {
    wsavd_tmp.assign(static_cast<size_t>(qo.lensvd), 0.0);
    if (phys::qcm::fft::cfft2i(qo.myd, qo.mxd, wsavd_tmp.data(), qo.lensvd) != 0) {
      if (err) *err = "s2_populate_qcm: cfft2i(myd,mxd) failed";
      return false;
    }
    plan_fd_tmp = phys::qcm::fft::fft2_plan(qo.myd, qo.myd, qo.mxd, qo.lensvd, qo.lenwfd);
    if (p.isurf > 0 && p.igen == 4 && plan_fd_tmp.ier_pre != 0) {
      if (err) *err = "s2_populate_qcm: plan_fd ier_pre != 0";
      return false;
    }
  }

  c->qcm_kx = qo.kx;
  c->qcm_ky = qo.ky;
  c->qcm_xpsc = qo.xpsc;
  c->qcm_xpd = qo.xpd;
  c->qcm_ypd = qo.ypd;
  c->qcm_kxd = qo.kxd;
  c->qcm_kyd = qo.kyd;
  c->qcm_wsave = std::move(wsave_tmp);
  c->qcm_wsavd = std::move(wsavd_tmp);

  phys::qcm::QcmConst& qc = c->qcm;
  qc = phys::qcm::QcmConst{};
  qc.mdc = p.mdc;
  qc.msc = p.msc;
  qc.mxc = p.mxc;
  qc.myc = p.myc;
  qc.grav = p.grav;
  qc.depmin = p.depmin;
  qc.frintf = p.frintf;
  qc.ddir = p.ddir;
  qc.pi = p.pi;
  qc.propsl = p.propsc;
  qc.optg = p.optg;
  qc.igen = p.igen;
  qc.iqcm = p.iqcm;
  qc.isurf = p.isurf;
  qc.ifrsrf = p.ifrsrf;
  qc.icur = p.icur;
  qc.testfl = 0;
  qc.mkxc = qo.mkxc;
  qc.mkyc = qo.mkyc;
  qc.ncoz = qo.ncoz;
  qc.mxd = qo.mxd;
  qc.myd = qo.myd;
  qc.kx = c->qcm_kx.data();
  qc.ky = c->qcm_ky.data();
  qc.xpsc = c->qcm_xpsc.data();
  qc.xpd = c->qcm_xpd.empty() ? nullptr : c->qcm_xpd.data();
  qc.ypd = c->qcm_ypd.empty() ? nullptr : c->qcm_ypd.data();
  qc.kxd = c->qcm_kxd.empty() ? nullptr : c->qcm_kxd.data();
  qc.kyd = c->qcm_kyd.empty() ? nullptr : c->qcm_kyd.data();
  qc.spcsig = c->spcsig.data();
  qc.spcdir = c->spcdir.data();
  qc.plan_ft = plan_ft_tmp;
  qc.wsave = c->qcm_wsave.empty() ? nullptr : c->qcm_wsave.data();
  qc.plan_fd = plan_fd_tmp;
  qc.wsavd = c->qcm_wsavd.empty() ? nullptr : c->qcm_wsavd.data();

  auto assign_ingrid = [&](const phys::qcm::InGrid& in, std::vector<real>& store,
                           phys::qcm::InGrid& dst) {
    dst = in;
    if (copy_ingrid_data) {
      if (in.arr && in.mxg > 0 && in.myg > 0) {
        const size_t n = static_cast<size_t>(in.mxg) * static_cast<size_t>(in.myg);
        store.assign(in.arr, in.arr + n);
        dst.arr = store.data();
      } else {
        store.clear();
        dst.arr = nullptr;
      }
    } else {
      dst.arr = nullptr;
    }
  };
  assign_ingrid(g_depth, c->qcm_depth_arr, qc.g_depth);
  assign_ingrid(g_ux, c->qcm_ux_arr, qc.g_ux);
  assign_ingrid(g_uy, c->qcm_uy_arr, qc.g_uy);
  assign_ingrid(g_wlev, c->qcm_wlev_arr, qc.g_wlev);

  qc.wlev = p.wlev;
  qc.varwlv = p.varwlv;
  qc.cosvc = p.cosvc;
  qc.sinvc = p.sinvc;
  qc.pnums18 = p.pnums[17];
  qc.xpc = p.xpc;
  qc.ypc = p.ypc;
  qc.cospc = cospc;
  qc.sinpc = sinpc;
  qc.dx = p.dx;
  qc.dy = p.dy;
  qc.mxcgl = p.mxc;
  qc.mycgl = p.myc;
  qc.kgrpgl = c->kgrpnt.empty() ? nullptr : c->kgrpnt.data();
  qc.psurf1 = p.psurf[0];
  return true;
}

}  // namespace

bool s2_finalize_host_tables(S2Case* c, std::string* err) {
  if (!s2_populate_derived_tables(c, err)) return false;
  if (!s2_build_sweep_schedules(c, err)) return false;
  c->rebind_views();
  return true;
}

bool s2_load_capsule_raw(const EntrySource& src, S2Case* out, std::string* err) {
  if (!out) {
    if (err) *err = "s2_load_capsule_raw: null output";
    return false;
  }
  S2Case c{};
  S2Params& p = c.p;
  S2Reader r{src, err, true};

  r.geti("OPTG", &p.optg);
  if (r.ok && p.optg != 1 && p.optg != 3) {
    if (err) *err = "s2 fail-closed: OPTG not in {1, 3} (structured executor only)";
    return false;
  }
  r.geti("MXC", &p.mxc);
  r.geti("MYC", &p.myc);
  r.geti("MCGRD", &p.mcgrd);
  r.geti("MDC", &p.mdc);
  r.geti("MSC", &p.msc);
  r.geti("MCMVAR", &p.mcmvar);
  r.geti("MICMAX", &p.micmax, false);
  r.geti("PARLL", &p.parll, false);
  if (!r.ok) return false;

  // Control & physics switches
  r.geti("ICOND", &p.icond);
  r.geti("ITERMX", &p.itermx);
  r.geti("NSTATC", &p.nstatc);
  r.geti("NSTATM", &p.nstatm, false);
  r.geti("PROPSC", &p.propsc);
  r.geti("PROPFL", &p.propfl, false);
  r.geti("KSPHER", &p.kspher);
  r.geti("KREPTX", &p.kreptx);
  r.geti("ONED", &p.oned);
  r.geti("FULCIR", &p.fulcir);
  r.geti("ACUPDA", &p.acupda);
  r.geti("BRESCL", &p.brescl);
  r.geti("LADDS", &p.ladds, false);
  r.geti("DYNDEP", &p.dyndep, false);
  p.have_varwi = r.geti("VARWI", &p.varwi, false);
  p.have_varfr = r.geti("VARFR", &p.varfr, false);
  p.have_varwlv = r.geti("VARWLV", &p.varwlv, false);
  p.have_varnpl = r.geti("VARNPL", &p.varnpl, false);
  p.have_varmud = r.geti("VARMUD", &p.varmud, false);
  p.have_vartur = r.geti("VARTUR", &p.vartur, false);
  p.have_varaice = r.geti("VARAICE", &p.varaice, false);
  p.have_varhice = r.geti("VARHICE", &p.varhice, false);
  r.geti("CCURV", &p.ccurv, false);
  r.geti("TCOLL", &p.tcoll, false);
  r.geti("MSC4D", &p.msc4d, false);
  r.geti("NPTST", &p.nptst, false);

  r.geti("IGEN", &p.igen);
  r.geti("IWIND", &p.iwind);
  r.geti("IDRAG", &p.idrag, false);
  r.geti("IWCAP", &p.iwcap);
  r.geti("IWCCUR", &p.iwccur, false);
  r.geti("IQUAD", &p.iquad);
  r.geti("ITRIAD", &p.itriad);
  r.geti("IBIPH", &p.ibiph, false);
  r.geti("ISURF", &p.isurf);
  r.geti("IFRSRF", &p.ifrsrf, false);
  r.geti("IDISRF", &p.idisrf, false);
  r.geti("IBOT", &p.ibot);
  r.geti("ICUR", &p.icur);
  r.geti("IDIFFR", &p.idiffr);
  r.geti("LSETUP", &p.lsetup);
  r.geti("LSRFB", &p.lsrfb, false);
  if (!r.getf("SRFB.DFIEM", &p.srfb_dfiem, false)) r.getf("DFIEM", &p.srfb_dfiem, false);
  if (!r.getf("SRFB.E_TRSH", &p.srfb_e_trsh, false)) r.getf("E_TRSH", &p.srfb_e_trsh, false);
  if (!r.geti("SRFB.NMAX", &p.srfb_nmax, false)) r.geti("NMAX", &p.srfb_nmax, false);
  if (!r.geti("SRFB.SFLOG", &p.srfb_sflog, false)) r.geti("SFLOG", &p.srfb_sflog, false);
  if (!r.geti("SRFB.NTF", &p.srfb_ntf, false)) r.geti("NTF", &p.srfb_ntf, false);
  p.have_xnl_iq_search = r.geti("XNL.IQ_SEARCH", &p.xnl_iq_search, false);
  p.have_xnl_cfg_present = r.geti("XNL.CFG_EXISTS", &p.xnl_cfg_present, false);
  if (!p.have_xnl_cfg_present) {
    p.have_xnl_cfg_present = r.geti("XNL.CFG_FOUND", &p.xnl_cfg_present, false);
  }
  r.geti("NUMOBS", &p.numobs);
  r.geti("IREFR", &p.irefr);
  r.geti("ITFRE", &p.itfre);
  r.geti("IMUD", &p.imud, false);
  r.geti("IVEG", &p.iveg, false);
  r.geti("ITURBV", &p.iturbv, false);
  r.geti("IBRAG", &p.ibrag, false);
  r.geti("IQCM", &p.iqcm, false);
  r.geti("IICE", &p.iice, false);

  // Strict missingness sentinel for WAVAGE
  p.have_wavage = r.getf("WAVAGE", &p.wavage, false);

  // Physical and grid scalars
  r.getf("DEPMIN", &p.depmin);
  r.getf("DX", &p.dx);
  r.getf("DY", &p.dy);
  r.getf("DDIR", &p.ddir);
  r.getf("FRINTF", &p.frintf);
  r.getf("FRINTH", &p.frinth);
  r.getf("GRAV", &p.grav);
  r.getf("RHO", &p.rho, false);
  r.getf("PI", &p.pi);
  r.getf("U10", &p.u10, false);
  r.getf("WDIC", &p.wdic, false);
  r.getf("ALPC", &p.alpc, false);
  r.getf("XPC", &p.xpc, false);
  r.getf("YPC", &p.ypc, false);
  r.getf("XCLEN", &p.xclen, false);
  r.getf("YCLEN", &p.yclen, false);
  r.getf("REARTH", &p.rearth, false);
  r.getf("XOFFS", &p.xoffs, false);
  r.getf("YOFFS", &p.yoffs, false);
  r.getf("CDCAP", &p.cdcap, false);
  r.getf("ICEWIND", &p.icewind, false);
  r.getf("WLEV", &p.wlev, false);
  r.geti("IT", &p.it, false);
  p.have_dt = r.getd("DT", &p.dt, false);
  if (!p.have_dt) {
    float dt_f = 0.0f;
    if (r.getf("DT", &dt_f, false)) {
      p.dt = static_cast<double>(dt_f);
      p.have_dt = true;
    }
  }
  p.have_rdtim = r.getd("RDTIM", &p.rdtim, false);

  // Parameter arrays (exact SWAN 41.51 swmod1.ftn:1782-1803 minimum lengths)
  r.copy_f32_arr("PNUMS", p.pnums, 40, 40, true);
  r.copy_f32_arr("PWIND", p.pwind, 40, 40, true);
  r.copy_f32_arr("PWCAP", p.pwcap, 16, 15, true);
  r.copy_f32_arr("PBOT", p.pbot, 10, 10, true);
  r.copy_f32_arr("PSURF", p.psurf, 20, 20, true);
  r.copy_f32_arr("PTRIAD", p.ptriad, 12, 10, true);
  r.copy_f32_arr("PQUAD", p.pquad, 10, 10, true);
  r.copy_f32_arr("PSETUP", p.psetup, 4, 2, p.lsetup > 0);
  r.copy_f32_arr("PDIFFR", p.pdiffr, 10, 10, p.idiffr > 0);
  r.copy_f32_arr("PWTAIL", p.pwtail, 10, 10, true);

  // COMPDA column indices (0-based)
  p.jdp1 = r.get_col0("JDP1", p.mcmvar, true);
  p.jdp2 = r.get_col0("JDP2", p.mcmvar, true);
  p.jdpsav = r.get_col0("JDPSAV", p.mcmvar, false);
  p.jhs = r.get_col0("JHS", p.mcmvar, true);
  p.jhsibc = r.get_col0("JHSIBC", p.mcmvar, false);
  p.jqb = r.get_col0("JQB", p.mcmvar, true);
  p.jubot = r.get_col0("JUBOT", p.mcmvar, true);
  p.jpbot = r.get_col0("JPBOT", p.mcmvar, true);
  p.jursel = r.get_col0("JURSEL", p.mcmvar, false);
  p.jbiph = r.get_col0("JBIPH", p.mcmvar, false);
  p.jbotlv = r.get_col0("JBOTLV", p.mcmvar, false);
  p.jgamma = r.get_col0("JGAMMA", p.mcmvar, false);
  p.justar = r.get_col0("JUSTAR", p.mcmvar, false);
  p.jzel = r.get_col0("JZEL", p.mcmvar, false);
  p.jtauw = r.get_col0("JTAUW", p.mcmvar, false);
  p.jfrc2 = r.get_col0("JFRC2", p.mcmvar, false);
  p.jwx2 = r.get_col0("JWX2", p.mcmvar, false);
  p.jwy2 = r.get_col0("JWY2", p.mcmvar, false);
  p.jvx1 = r.get_col0("JVX1", p.mcmvar, false);
  p.jvx2 = r.get_col0("JVX2", p.mcmvar, false);
  p.jvy1 = r.get_col0("JVY1", p.mcmvar, false);
  p.jvy2 = r.get_col0("JVY2", p.mcmvar, false);
  p.jwlv2 = r.get_col0("JWLV2", p.mcmvar, false);
  p.jnpla2 = r.get_col0("JNPLA2", p.mcmvar, false);
  p.jturb2 = r.get_col0("JTURB2", p.mcmvar, false);
  p.jmudl1 = r.get_col0("JMUDL1", p.mcmvar, false);
  p.jmudl2 = r.get_col0("JMUDL2", p.mcmvar, false);
  p.jaice2 = r.get_col0("JAICE2", p.mcmvar, false);
  p.jhice2 = r.get_col0("JHICE2", p.mcmvar, false);
  p.jdhs = r.get_col0("JDHS", p.mcmvar, false);
  p.jdtm = r.get_col0("JDTM", p.mcmvar, false);
  p.jsetup = r.get_col0("JSETUP", p.mcmvar, false);

  p.jdiss = r.get_col0("JDISS", p.mcmvar, false);
  p.jleak = r.get_col0("JLEAK", p.mcmvar, false);
  p.jdsxw = r.get_col0("JDSXW", p.mcmvar, false);
  p.jdsxs = r.get_col0("JDSXS", p.mcmvar, false);
  p.jdsxb = r.get_col0("JDSXB", p.mcmvar, false);
  p.jdsxl = r.get_col0("JDSXL", p.mcmvar, false);
  p.jdsxv = r.get_col0("JDSXV", p.mcmvar, false);
  p.jdsxt = r.get_col0("JDSXT", p.mcmvar, false);
  p.jdsxm = r.get_col0("JDSXM", p.mcmvar, false);
  p.jdsxi = r.get_col0("JDSXI", p.mcmvar, false);
  p.jgsxw = r.get_col0("JGSXW", p.mcmvar, false);
  p.jgenr = r.get_col0("JGENR", p.mcmvar, false);
  p.jrsxq = r.get_col0("JRSXQ", p.mcmvar, false);
  p.jrsxt = r.get_col0("JRSXT", p.mcmvar, false);
  p.jrsxb = r.get_col0("JRSXB", p.mcmvar, false);
  p.jrsxc = r.get_col0("JRSXC", p.mcmvar, false);
  p.jreds = r.get_col0("JREDS", p.mcmvar, false);
  p.jtsxg = r.get_col0("JTSXG", p.mcmvar, false);
  p.jtsxt = r.get_col0("JTSXT", p.mcmvar, false);
  p.jtsxs = r.get_col0("JTSXS", p.mcmvar, false);
  p.jtran = r.get_col0("JTRAN", p.mcmvar, false);
  p.jrads = r.get_col0("JRADS", p.mcmvar, false);
  if (!r.ok) return false;

  // Grid & spectral arrays
  const int64_t gshape[2] = {p.mxc, p.myc};
  const int32_t* kgrp = r.arr_i32("KGRPNT", 2, gshape);
  const float* xc = r.arr_f32("XCGRID", 2, gshape);
  const float* yc = r.arr_f32("YCGRID", 2, gshape);
  const int64_t s1[1] = {p.msc};
  const float* sig = r.arr_f32("SPCSIG", 1, s1);
  const int64_t d2[2] = {p.mdc, 6};
  const float* sdir = r.arr_f32("SPCDIR", 2, d2);
  const int64_t sp2[2] = {p.msc, 6};
  const float* spow = r.arr_f32("SIGPOW", 2, sp2);

  const int64_t ac3[3] = {p.mdc, p.msc, p.mcgrd};
  const float* ac2p = r.arr_f32("AC2", 3, ac3);
  const float* ac1p = r.arr_f32("AC1", 3, ac3, nullptr, p.nstatc > 0);
  const int64_t cd2[2] = {p.mcgrd, p.mcmvar};
  const float* comp = r.arr_f32("COMPDA", 2, cd2);
  if (!r.ok) return false;

  const size_t ngrid = static_cast<size_t>(p.mxc) * static_cast<size_t>(p.myc);
  c.kgrpnt.assign(kgrp, kgrp + ngrid);
  c.xcgrid.assign(xc, xc + ngrid);
  c.ycgrid.assign(yc, yc + ngrid);
  c.spcsig.assign(sig, sig + p.msc);
  c.spcdir.assign(sdir, sdir + static_cast<size_t>(6) * static_cast<size_t>(p.mdc));
  c.sigpow.assign(spow, spow + static_cast<size_t>(6) * static_cast<size_t>(p.msc));
  const size_t nac = static_cast<size_t>(p.mcgrd) * static_cast<size_t>(p.mdc) * static_cast<size_t>(p.msc);
  c.ac2_init.assign(ac2p, ac2p + nac);
  if (ac1p) c.ac1_init.assign(ac1p, ac1p + nac);
  const size_t ncomp = static_cast<size_t>(p.mcgrd) * static_cast<size_t>(p.mcmvar);
  c.compda_init.assign(comp, comp + ncomp);

  // Optional CROSS (rank-1 2*MCGRD from swghost.f90:925, or rank-2 {2, MCGRD}) and BGRIDP
  {
    uint64_t ccnt = 0;
    const int32_t* crp = r.arr_i32("CROSS", 1, nullptr, &ccnt, false);
    if (crp && ccnt == static_cast<uint64_t>(2) * static_cast<uint64_t>(p.mcgrd)) {
      c.cross.assign(crp, crp + ccnt);
    } else {
      const int64_t cshape[2] = {2, p.mcgrd};
      const int32_t* crp2 = r.arr_i32("CROSS", 2, cshape, nullptr, false);
      if (crp2) c.cross.assign(crp2, crp2 + static_cast<size_t>(2) * static_cast<size_t>(p.mcgrd));
    }
  }
  {
    r.geti("NBGRPT", &c.nbgrpt, false);
    if (c.nbgrpt > 0) {
      uint64_t bcnt = 0;
      const int32_t* bgp = r.arr_i32("BGRIDP", 1, nullptr, &bcnt, false);
      const uint64_t need = static_cast<uint64_t>(6u) * static_cast<uint64_t>(c.nbgrpt);
      if (bgp && bcnt >= need) {
        c.bgridp.assign(bgp, bgp + need);
      }
    }
  }

  // Native M-S2W2 Stage-2 auxiliary exports (SWAN 41.51 PUT_STAGE2 in host/src/swghost.f90).
  // Strictly optional when absent (so legacy capsules remain fail-closed unless explicitly populated).
  {
    // ST6 (IWIND=8 / IWCAP=8)
    float a1 = 0.0f;
    if ((p.iwind == 8 || p.iwcap == 8) && r.getf("A1SDS", &a1, false)) {
      phys::St6Const st{};
      st.grav = p.grav;
      st.pi = p.pi;
      st.ddir = p.ddir;
      st.frintf = p.frintf;
      st.rhoa = p.pwind[15];
      st.rhow = p.pwind[16];
      st.rhoaw = p.pwind[8];
      st.pwind31 = p.pwind[30];
      st.icewind = p.icewind;
      st.a1sds = a1;
      int32_t upw = 1, vtau = 1, tu10 = 0, rog = 0, zieg = 0, ardh = 1;
      bool st_ok = r.getf("A2SDS", &st.a2sds, false) &&
                   r.getf("P1SDS", &st.p1sds, false) &&
                   r.getf("P2SDS", &st.p2sds, false) &&
                   r.getf("CDSV", &st.cdsv, false) &&
                   r.getf("FESWELL", &st.feswell, false) &&
                   r.getf("RDCOEF", &st.rdcoef, false) &&
                   r.getf("B1Z", &st.b1z, false) &&
                   r.getf("WNDSCL", &st.wndscl, false) &&
                   r.geti("UPWARDS", &upw, false) &&
                   r.geti("VECTOR_TAU", &vtau, false) &&
                   r.geti("TRUE_U10", &tu10, false) &&
                   r.geti("ROGERS", &rog, false) &&
                   r.geti("ZIEGER", &zieg, false) &&
                   r.geti("ARDHUIN", &ardh, false);
      if (st_ok) {
        st.upwards = (upw != 0);
        st.vector_tau = (vtau != 0);
        st.true_u10 = (tu10 != 0);
        st.zieger = (zieg != 0);
        if (rog != 0) st.swell_model = phys::kSt6SwellRogers;
        else if (ardh != 0) st.swell_model = phys::kSt6SwellArdhuin;
        else if (zieg != 0) st.swell_model = phys::kSt6SwellZieger;
        else st.swell_model = phys::kSt6SwellNone;
        p.st6 = st;
        p.have_aux_st6 = true;
      }
    }

    // Sea-ice PICE(1:2) & PSICE(1:8)
    uint64_t pice_cnt = 0;
    const float* picep = r.arr_f32("PICE", 1, nullptr, &pice_cnt, false);
    if (picep && pice_cnt >= 2) {
      p.pice1 = picep[0];
      p.pice2 = picep[1];
    }
    if (p.iice >= 3) {
      uint64_t psic_cnt = 0;
      const float* psicp = r.arr_f32("PSICE", 1, nullptr, &psic_cnt, false);
      if (psicp && psic_cnt >= 8) {
        p.ice.iice = p.iice;
        for (int32_t j = 0; j < 8; ++j) p.ice.psice[j] = psicp[j];
        p.ice.pi2 = real(2.0f) * p.pi;
        p.have_aux_ice = true;
      }
    }

    // Fluid mud PMUD(1:5)
    if (p.imud > 0) {
      uint64_t pmud_cnt = 0;
      const float* pmudp = r.arr_f32("PMUD", 1, nullptr, &pmud_cnt, false);
      if (pmudp && pmud_cnt >= 5) {
        p.mud.imud = p.imud;
        p.mud.dm_const = pmudp[0];
        p.mud.rhom = pmudp[1];
        p.mud.kinvism = pmudp[2];
        p.mud.rhow = pmudp[3];
        p.mud.kinvisw = pmudp[4];
        p.mud.grav = p.grav;
        p.have_aux_mud = true;
      }
    }

    // Turbulent viscosity PTURBV(1:2)
    if (p.iturbv > 0) {
      uint64_t pturb_cnt = 0;
      const float* pturbp = r.arr_f32("PTURBV", 1, nullptr, &pturb_cnt, false);
      if (pturbp && pturb_cnt >= 2) {
        p.turb.pturbv1 = pturbp[0];
        p.turb.pturbv2 = pturbp[1];
        p.turb.vartur = p.vartur;
        p.turb.turb_const = real(0.0f);
        p.have_aux_turb = true;
      }
    }

    // Vegetation ILMAX + VEG.LAYH / VEG.VEGDIL / VEG.VEGDRL / VEG.VEGNSL
    if (p.iveg > 0) {
      int32_t ilmax = 0;
      if (r.geti("ILMAX", &ilmax, false) && ilmax > 0) {
        uint64_t c1 = 0, c2 = 0, c3 = 0, c4 = 0;
        const float* layh = r.arr_f32("VEG.LAYH", 1, nullptr, &c1, false);
        const float* vdil = r.arr_f32("VEG.VEGDIL", 1, nullptr, &c2, false);
        const float* vdrl = r.arr_f32("VEG.VEGDRL", 1, nullptr, &c3, false);
        const float* vnsl = r.arr_f32("VEG.VEGNSL", 1, nullptr, &c4, false);
        if (layh && vdil && vdrl && vnsl &&
            c1 >= static_cast<uint64_t>(ilmax) && c2 >= static_cast<uint64_t>(ilmax) &&
            c3 >= static_cast<uint64_t>(ilmax) && c4 >= static_cast<uint64_t>(ilmax)) {
          c.veg_layers.resize(static_cast<size_t>(ilmax));
          for (int32_t i = 0; i < ilmax; ++i) {
            c.veg_layers[static_cast<size_t>(i)] = phys::VegLayer{layh[i], vdil[i], vnsl[i], vdrl[i]};
          }
          p.veg_ilmax = ilmax;
          p.have_aux_veg = true;
        }
      }
    }

    // Bragg scattering PBRAG + BRAG.MKBX/MKBY/DKBX/DKBY + BRAG.FB / BRAG.FBDXY
    if (p.ibrag >= 1 && p.ibrag <= 4) {
      uint64_t pbr_cnt = 0;
      const float* pbrp = r.arr_f32("PBRAG", 1, nullptr, &pbr_cnt, false);
      if (pbrp && pbr_cnt >= 2) {
        p.brag.ibrag = p.ibrag;
        p.brag.pbrag1 = pbrp[0];
        p.brag.pbrag2 = pbrp[1];
        if (p.ibrag == 4) {
          p.have_aux_brag = true;
        } else {
          int32_t mkbx = 0, mkby = 0;
          float dkbx = 0.0f, dkby = 0.0f;
          if (r.geti("BRAG.MKBX", &mkbx, false) && r.geti("BRAG.MKBY", &mkby, false) &&
              r.getf("BRAG.DKBX", &dkbx, false) && r.getf("BRAG.DKBY", &dkby, false) &&
              mkbx >= 2 && mkby >= 2) {
            p.brag.mkbx = mkbx;
            p.brag.mkby = mkby;
            p.brag.dkbx = dkbx;
            p.brag.dkby = dkby;
            if (p.ibrag == 1) {
              const int64_t fbd_sh[4] = {p.mdc, p.mdc, p.msc, p.mcgrd};
              uint64_t fbd_cnt = 0;
              const float* fbdp = r.arr_f32("BRAG.FBDXY", 4, fbd_sh, &fbd_cnt, false);
              if (fbdp && fbd_cnt == static_cast<uint64_t>(p.mdc) * static_cast<uint64_t>(p.mdc) *
                                         static_cast<uint64_t>(p.msc) * static_cast<uint64_t>(p.mcgrd)) {
                c.fbdxy.assign(fbdp, fbdp + fbd_cnt);
                p.have_aux_brag = true;
              }
            } else {
              const int64_t fb_sh[3] = {mkbx, mkby, p.mcgrd};
              uint64_t fb_cnt = 0;
              const float* fbp = r.arr_f32("BRAG.FB", 3, fb_sh, &fb_cnt, false);
              if (fbp && fb_cnt == static_cast<uint64_t>(mkbx) * static_cast<uint64_t>(mkby) *
                                       static_cast<uint64_t>(p.mcgrd)) {
                c.fb.assign(fbp, fbp + fb_cnt);
                p.have_aux_brag = true;
              }
            }
          }
        }
      }
    }

    // Obstacles OBST.INT(8, NUMOBS) / OBST.REAL(19, NUMOBS) / OBST.CRPTR / OBST.XCRP / OBST.YCRP / TR1D / TR2D
    if (p.numobs > 0) {
      const int64_t oi_sh[2] = {8, p.numobs};
      const int64_t or_sh[2] = {19, p.numobs};
      const int64_t op_sh[1] = {p.numobs + 1};
      const int32_t* o_int = r.arr_i32("OBST.INT", 2, oi_sh, nullptr, false);
      const float* o_real = r.arr_f32("OBST.REAL", 2, or_sh, nullptr, false);
      const int32_t* o_crptr = r.arr_i32("OBST.CRPTR", 1, op_sh, nullptr, false);
      uint64_t nxcrp = 0, nycrp = 0, n1d = 0, n2d = 0;
      const float* o_xcrp = r.arr_f32("OBST.XCRP", 1, nullptr, &nxcrp, false);
      const float* o_ycrp = r.arr_f32("OBST.YCRP", 1, nullptr, &nycrp, false);
      const int32_t* o_t1ptr = r.arr_i32("OBST.TR1D.PTR", 1, op_sh, nullptr, false);
      const float* o_t1 = r.arr_f32("OBST.TR1D", 1, nullptr, &n1d, false);
      const int32_t* o_t2ptr = r.arr_i32("OBST.TR2D.PTR", 1, op_sh, nullptr, false);
      const float* o_t2 = r.arr_f32("OBST.TR2D", 1, nullptr, &n2d, false);
      if (o_int && o_real && o_crptr && o_xcrp && o_ycrp && o_t1ptr && o_t2ptr) {
        std::vector<phys::ObstacleDesc> obs(static_cast<size_t>(p.numobs));
        std::vector<std::vector<real>> xs(static_cast<size_t>(p.numobs));
        std::vector<std::vector<real>> ys(static_cast<size_t>(p.numobs));
        std::vector<std::vector<real>> t1s(static_cast<size_t>(p.numobs));
        std::vector<std::vector<real>> t2s(static_cast<size_t>(p.numobs));
        bool obs_ok = true;
        for (int32_t i = 0; i < p.numobs; ++i) {
          const int32_t* oi = o_int + static_cast<size_t>(i) * 8u;
          const float* orl = o_real + static_cast<size_t>(i) * 19u;
          if (oi[6] != 0) {
            r.fail("NUMOBS obstacle IGTYP != 0 not supported");
            obs_ok = false;
            break;
          }
          phys::ObstacleDesc& d = obs[static_cast<size_t>(i)];
          d.trtype = oi[0];
          d.rftyp1 = oi[1];
          d.rftyp2 = (d.rftyp1 == 1) ? oi[2] : 0;
          d.rftyp3 = (d.rftyp1 == 1) ? oi[3] : 0;
          d.fbtyp1 = oi[4];
          d.fbtyp2 = (d.fbtyp1 == 1) ? oi[5] : 0;
          d.ncrpts = oi[7];
          if (d.trtype == 0) {
            d.trcoef[0] = orl[0];
          } else if (d.trtype == 1 || d.trtype == 2) {
            for (int32_t k = 0; k < 3; ++k) d.trcoef[k] = orl[k];
          }
          if (d.rftyp1 == 1) {
            d.rfcoef[0] = orl[3];
            if (d.rftyp2 == 1) d.rfcoef[1] = orl[4];
            if (d.rftyp3 == 1) {
              for (int32_t k = 2; k < 6; ++k) d.rfcoef[k] = orl[3 + k];
            }
          }
          if (d.fbtyp1 == 1) {
            for (int32_t k = 0; k < 3; ++k) d.fbcoef[k] = orl[9 + k];
          }
          const int32_t c0 = o_crptr[i] - 1;
          const int32_t c1 = o_crptr[i + 1] - 1;
          if (c0 < 0 || c1 < c0 || c1 - c0 != d.ncrpts ||
              static_cast<uint64_t>(c1) > nxcrp || static_cast<uint64_t>(c1) > nycrp) {
            r.fail("malformed OBST.CRPTR/XCRP/YCRP bounds");
            obs_ok = false;
            break;
          }
          xs[static_cast<size_t>(i)].assign(o_xcrp + c0, o_xcrp + c1);
          ys[static_cast<size_t>(i)].assign(o_ycrp + c0, o_ycrp + c1);
          if (d.trtype == 11) {
            const int32_t p0 = o_t1ptr[i] - 1, p1 = o_t1ptr[i + 1] - 1;
            if (!o_t1 || p0 < 0 || p1 - p0 != p.msc || static_cast<uint64_t>(p1) > n1d) {
              r.fail("malformed OBST.TR1D bounds");
              obs_ok = false;
              break;
            }
            t1s[static_cast<size_t>(i)].assign(o_t1 + p0, o_t1 + p1);
          }
          if (d.trtype == 12) {
            const int32_t p0 = o_t2ptr[i] - 1, p1 = o_t2ptr[i + 1] - 1;
            if (!o_t2 || p0 < 0 || p1 - p0 != p.mdc * p.msc || static_cast<uint64_t>(p1) > n2d) {
              r.fail("malformed OBST.TR2D bounds");
              obs_ok = false;
              break;
            }
            t2s[static_cast<size_t>(i)].assign(o_t2 + p0, o_t2 + p1);
          }
        }
        if (!r.ok) return false;
        if (obs_ok) {
          s2_attach_obstacles(&c, obs, xs, ys, t1s, t2s);
        }
      }
    }
  }

  if (!s2_finalize_host_tables(&c, err)) return false;
  *out = std::move(c);
  return true;
}

bool s2_load_capsule_file_raw(const std::string& path, S2Case* out, std::string* err) {
  Capsule cap;
  if (!cap.load(path, err)) return false;
  CapsuleSource src(cap);
  return s2_load_capsule_raw(src, out, err);
}

bool s2_load_capsule(const EntrySource& src, S2Case* out, std::string* err) {
  S2Case c;
  if (!s2_load_capsule_raw(src, &c, err)) return false;
  if (!s2_admissible(c, err)) return false;
  *out = std::move(c);
  return true;
}

bool s2_load_capsule_file(const std::string& path, S2Case* out, std::string* err) {
  Capsule cap;
  if (!cap.load(path, err)) return false;
  CapsuleSource src(cap);
  return s2_load_capsule(src, out, err);
}

bool s2_attach_qcm(S2Case* c, const phys::qcm::QcmInitIn& qin, const phys::qcm::InGrid& g_depth,
                   const phys::qcm::InGrid& g_ux, const phys::qcm::InGrid& g_uy,
                   const phys::qcm::InGrid& g_wlev, std::string* err) {
  if (!c) {
    if (err) *err = "s2_attach_qcm: null case";
    return false;
  }
  const S2Params& p = c->p;
  if (qin.mdc != p.mdc || qin.msc != p.msc || qin.mcgrd != p.mcgrd ||
      qin.nbgrpt != c->nbgrpt || qin.isurf != p.isurf || qin.igen != p.igen ||
      qin.fulcir != (p.fulcir != 0)) {
    if (err) *err = "s2_attach_qcm: QcmInitIn metadata inconsistent with S2Case";
    return false;
  }
  if (!s2_populate_qcm(c, qin, g_depth, g_ux, g_uy, g_wlev, /*copy_ingrid_data=*/true, err)) {
    return false;
  }
  c->qcm_init_in = qin;
  c->qcm_init_in.bgridp = nullptr;
  c->qcm_init_in.ac2 = nullptr;
  c->qcm_init_in.dep2 = nullptr;
  c->qcm_init_in.spcsig = nullptr;
  c->qcm_init_in.spcdir = nullptr;
  c->has_qcm_init_in = true;
  c->p.have_aux_qcm = true;
  return s2_finalize_host_tables(c, err);
}

void s2_attach_obstacles(S2Case* c, std::vector<phys::ObstacleDesc> obsts,
                         std::vector<std::vector<real>> xcrp, std::vector<std::vector<real>> ycrp,
                         std::vector<std::vector<real>> trcf1d,
                         std::vector<std::vector<real>> trcf2d) {
  c->obsts = std::move(obsts);
  c->obst_xcrp = std::move(xcrp);
  c->obst_ycrp = std::move(ycrp);
  c->obst_trcf1d = std::move(trcf1d);
  c->obst_trcf2d = std::move(trcf2d);
  for (size_t i = 0; i < c->obsts.size(); ++i) {
    if (i < c->obst_xcrp.size() && !c->obst_xcrp[i].empty()) {
      c->obsts[i].ncrpts = static_cast<int32_t>(c->obst_xcrp[i].size());
      c->obsts[i].xcrp = c->obst_xcrp[i].data();
    }
    if (i < c->obst_ycrp.size() && !c->obst_ycrp[i].empty()) {
      c->obsts[i].ycrp = c->obst_ycrp[i].data();
    }
    if (i < c->obst_trcf1d.size() && !c->obst_trcf1d[i].empty()) {
      c->obsts[i].trcf1d = c->obst_trcf1d[i].data();
    }
    if (i < c->obst_trcf2d.size() && !c->obst_trcf2d[i].empty()) {
      c->obsts[i].trcf2d = c->obst_trcf2d[i].data();
    }
  }
  c->p.numobs = static_cast<int32_t>(c->obsts.size());
  c->p.diffrac.numobs = c->p.numobs;
  const size_t cross_need = static_cast<size_t>(2u) * static_cast<size_t>(c->p.mcgrd);
  if (c->cross.size() != cross_need && c->p.numobs > 0) {
    c->cross.assign(cross_need, 0);
    phys::swobst_build_cross(c->p.mxc, c->p.myc, c->p.mcgrd, c->kgrpnt.data(), c->xcgrid.data(),
                             c->ycgrid.data(), c->p.numobs, c->obsts.data(), c->cross.data());
  }
  c->p.have_aux_obs = true;
}

bool s2_prepare_surfbeat_ig_case(const S2Case& pass1_case, const S2State& pass1_state,
                                 S2Case* pass2_out, std::string* err) {
  if (!pass2_out) {
    if (err) *err = "s2_prepare_surfbeat_ig_case: null output";
    return false;
  }
  if (!pass1_state.srfb.computed || pass1_state.srfb.ntf <= 0 || pass1_state.srfb.msc_ig <= 0) {
    if (err) *err = "s2_prepare_surfbeat_ig_case: pass1 surfbeat outputs missing or invalid";
    return false;
  }
  S2Case c = pass1_case;
  c.p.icond = 4;  // SWAN swanmain.ftn:775 sets ICOND=4 after first COMPUTE
  c.p.srfb_ntf = pass1_state.srfb.ntf;
  c.p.msc = pass1_state.srfb.msc_ig;
  c.p.nb = c.p.mdc * c.p.msc;
  c.p.frintf = pass1_state.srfb.frintf_ig;
  if (c.p.srfb_sflog != 0) {
    c.p.frinth = pass1_state.srfb.frinth_ig;
    // SWAN 41.51 swanmain.ftn:4111-4114 (SWPREP recomputes PWTAIL(5:8) from updated FRINTH)
    for (int32_t ip = 0; ip <= 3; ++ip) {
      const real pptail = c.p.pwtail[0] - static_cast<real>(ip);
      c.p.pwtail[4 + ip] = real(1.0f) / (pptail * (real(1.0f) + pptail * (c.p.frinth - real(1.0f))));
    }
  }
  c.spcsig = pass1_state.srfb.ig_spcsig;
  c.sigpow = pass1_state.srfb.ig_sigpow;
  c.ac2_init = pass1_state.srfb.ig_ac2;
  c.compda_init = pass1_state.compda;
  c.ebig = pass1_state.srfb.ig_ebig;
  c.nbgrpt = 0;
  c.bgridp.clear();
  if (!s2_finalize_host_tables(&c, err)) return false;
  if (!s2_admissible(c, err)) return false;
  *pass2_out = std::move(c);
  return true;
}

bool s2_read_swan_hotfile(const std::string& path, int32_t mxc, int32_t myc, int32_t mcgrd,
                          int32_t mdc, int32_t msc, std::vector<real>* ac2_out, std::string* err) {
  FortranRecFile rf;
  rf.f = std::fopen(path.c_str(), "rb");
  if (!rf.f) {
    if (err) *err = "cannot open hotfile: " + path;
    return false;
  }
  std::vector<uint8_t> r;
  if (!rf.rec(&r, err)) return false;  // VERTXT
  if (!rf.rec(&r, err)) return false;  // PROJID + PROJNR
  int32_t nstatm = 0;
  if (!rf.i32s(&nstatm, 1, err)) return false;
  if (nstatm == 1) {
    int32_t itmopt = 0;
    if (!rf.i32s(&itmopt, 1, err)) return false;  // ITMOPT (SWAN 41.51 swanpre1.ftn:6901)
  }
  int32_t optg = 0;
  if (!rf.i32s(&optg, 1, err)) return false;
  if (optg == 5) {
    if (err) *err = "hotfile: OPTG=5 unstructured hotfile not supported by structured reader";
    return false;
  }
  int32_t dims[3] = {0, 0, 0};
  if (!rf.i32s(dims, 3, err)) return false;
  if (dims[1] != mxc || dims[2] != myc || dims[0] != mxc * myc) {
    if (err) *err = "hotfile: grid dims mismatch";
    return false;
  }
  for (int32_t k = 0; k < dims[0]; ++k) {
    if (!rf.rec(&r, err) || r.size() != 8) {
      if (err) *err = "hotfile: bad coordinate record";
      return false;
    }
  }
  int32_t hmsc = 0, hmdc = 0;
  if (!rf.i32s(&hmsc, 1, err) || hmsc != msc) {
    if (err) *err = "hotfile: MSC mismatch";
    return false;
  }
  for (int32_t k = 0; k < hmsc; ++k) {
    if (!rf.rec(&r, err) || r.size() != 4) {
      if (err) *err = "hotfile: bad frequency record";
      return false;
    }
  }
  if (!rf.i32s(&hmdc, 1, err) || hmdc != mdc) {
    if (err) *err = "hotfile: MDC mismatch";
    return false;
  }
  for (int32_t k = 0; k < hmdc; ++k) {
    if (!rf.rec(&r, err) || r.size() != 4) {
      if (err) *err = "hotfile: bad direction record";
      return false;
    }
  }
  if (nstatm == 1) {
    if (!rf.rec(&r, err)) return false;  // CHTIME (SWAN 41.51 swanpre1.ftn:6932)
  }
  const int64_t nb = static_cast<int64_t>(mdc) * msc;
  std::vector<real> ac2(static_cast<size_t>(mcgrd) * static_cast<size_t>(nb), real(0.0f));
  for (int32_t ix = 1; ix <= mxc; ++ix) {
    for (int32_t iy = 1; iy <= myc; ++iy) {
      int32_t indx = 0;
      if (!rf.i32s(&indx, 1, err)) return false;
      if (indx < 1 || indx > mcgrd) {
        if (err) *err = "hotfile: INDX out of range";
        return false;
      }
      if (indx != 1) {
        if (!rf.rec(&r, err) || r.size() != static_cast<size_t>(nb) * 4u) {
          if (err) *err = "hotfile: bad AC2 record size";
          return false;
        }
        std::memcpy(ac2.data() + static_cast<int64_t>(indx - 1) * nb, r.data(), r.size());
      }
    }
  }
  if (std::fgetc(rf.f) != EOF) {
    if (err) *err = "hotfile: trailing bytes";
    return false;
  }
  *ac2_out = std::move(ac2);
  return true;
}

// =========================================================================================================
// Prepared-session contract (lane stage2-s2-session-glue, M-S2G, FINDINGS E46)
// =========================================================================================================
namespace {

std::atomic<uint64_t> g_s2_generation{0};

// Required i32 scalar of the hosted auxiliary block.
bool hosted_i32(const EntrySource& src, const std::string& name, int32_t* v, std::string* err) {
  EntryMeta m;
  const void* p = src.find(name, &m);
  uint64_t count = 0, bytes = 0;
  if (!p || !entry_extent(m, &count, &bytes, nullptr) || count != 1 || m.rank != 0 ||
      (m.dtype != SWG_I32 && m.dtype != SWG_LOGICAL)) {
    if (err) *err = "s2 hosted fail-closed: missing integer " + name;
    return false;
  }
  std::memcpy(v, p, 4);
  return true;
}

// Required finite f32 scalar of the hosted auxiliary block.
bool hosted_f32(const EntrySource& src, const std::string& name, real* v, std::string* err) {
  EntryMeta m;
  const void* p = src.find(name, &m);
  uint64_t count = 0, bytes = 0;
  if (!p || !entry_extent(m, &count, &bytes, nullptr) || count != 1 || m.rank != 0 || m.dtype != SWG_F32) {
    if (err) *err = "s2 hosted fail-closed: missing f32 " + name;
    return false;
  }
  float f = 0.0f;
  std::memcpy(&f, p, 4);
  if (!std::isfinite(f)) {
    if (err) *err = "s2 hosted fail-closed: non-finite f32 " + name;
    return false;
  }
  *v = f;
  return true;
}

// Required rank-1 array (count may be 0: SWAN's canonical empty entry for an unallocated array). The data are
// copied (owned); `max_count` bounds the copy BEFORE any allocation.
template <typename T>
bool hosted_arr1(const EntrySource& src, const std::string& name, int32_t dtype, uint64_t max_count,
                 std::vector<T>* out, std::string* err) {
  EntryMeta m;
  m.name.clear();
  const void* p = src.find(name, &m);
  uint64_t count = 0, bytes = 0;
  // a declared zero-length array (PUT_OPT_R1 of an unallocated module array) has no data pointer: presence is
  // the meta the source filled in, not the pointer
  if (!p && m.name != name) {
    if (err) *err = "s2 hosted fail-closed: missing array " + name;
    return false;
  }
  if (!entry_extent(m, &count, &bytes, nullptr) || m.dtype != dtype || m.rank != 1 || bytes != count * sizeof(T) ||
      (count > 0 && !p)) {
    if (err) *err = "s2 hosted fail-closed: malformed array " + name;
    return false;
  }
  if (count > max_count) {
    if (err) *err = "s2 hosted fail-closed: array " + name + " longer than its bound";
    return false;
  }
  out->clear();
  if (count > 0) {
    const T* a = static_cast<const T*>(p);
    out->assign(a, a + count);
  }
  return true;
}

bool all_pos_zero(const std::vector<real>& v) {
  for (const real x : v) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if (u != 0u) return false;
  }
  return true;
}

bool all_finite_vec(const std::vector<real>& v) { return all_finite_arr(v.data(), v.size()); }

}  // namespace

bool s2_load_hosted(const EntrySource& src, S2Stage stage, S2Case* raw, S2HostedAux* aux, std::string* err) {
  if (!raw || !aux) {
    if (err) *err = "s2_load_hosted: null output";
    return false;
  }
  S2Case c{};
  S2HostedAux a{};
  if (!s2_load_capsule_raw(src, &c, err)) return false;
  const S2Params& p = c.p;
  // Dimension products in size_t (s2_load_capsule_raw already proved MDC*MSC*MCGRD and MCGRD*MCMVAR through the
  // AC2/COMPDA entry extents; the bounds below only cap the auxiliary copies).
  size_t nb_u = 0u, nac = 0u;
  if (p.mdc < 1 || p.msc < 1 || p.mcgrd < 1 ||
      !mul_size_checked(static_cast<size_t>(p.mdc), static_cast<size_t>(p.msc), &nb_u) ||
      !mul_size_checked(nb_u, static_cast<size_t>(p.mcgrd), &nac)) {
    if (err) *err = "s2 hosted fail-closed: invalid MDC/MSC/MCGRD";
    return false;
  }
  constexpr uint64_t kMaxAux = uint64_t{1} << 31;  // every SWAN array index is a default INTEGER

  // ---- SwanQCM (IQCM > 0 or IGEN == 4): SVALQI input grids + post-SWQCINIT module state
  a.qcm = (p.iqcm > 0 || p.igen == 4);
  if (a.qcm) {
    std::vector<real> pscat;
    if (!hosted_arr1<real>(src, "PSCAT", SWG_F32, kMaxAux, &pscat, err)) return false;
    if (pscat.size() < 7u || !all_finite_arr(pscat.data(), 7u)) {
      if (err) *err = "s2 hosted fail-closed: PSCAT needs >= 7 finite entries (SwanQCM.ftn90:354-569)";
      return false;
    }
    for (int i = 0; i < 7; ++i) a.pscat[i] = pscat[static_cast<size_t>(i)];
    // SVALQI grids actually read by the QC routines (s2_populate_qcm need_* predicates; SwanQCM.ftn90:845-850,1081)
    const bool need[4] = {p.iqcm == 1 || (p.igen == 4 && p.isurf > 0), p.iqcm > 0 && p.icur == 1,
                          p.iqcm > 0 && p.icur == 1, p.iqcm == 1 && p.varwlv != 0};
    static const char* const kG[4] = {"QCM.G1", "QCM.G2", "QCM.G3", "QCM.G7"};
    for (int i = 0; i < 4; ++i) {
      if (!need[i]) continue;  // never read by SWAN for this configuration: left absent
      const std::string pf = kG[i];
      phys::qcm::InGrid& g = a.g[i];
      if (!hosted_i32(src, pf + ".IGTYPE", &g.igtype, err) || !hosted_i32(src, pf + ".MXG", &g.mxg, err) ||
          !hosted_i32(src, pf + ".MYG", &g.myg, err) || !hosted_f32(src, pf + ".XPG", &g.xpg, err) ||
          !hosted_f32(src, pf + ".YPG", &g.ypg, err) || !hosted_f32(src, pf + ".COSPG", &g.cospg, err) ||
          !hosted_f32(src, pf + ".SINPG", &g.sinpg, err) || !hosted_f32(src, pf + ".DXG", &g.dxg, err) ||
          !hosted_f32(src, pf + ".DYG", &g.dyg, err) || !hosted_f32(src, pf + ".EXCFLD", &g.excfld, err)) {
        return false;
      }
      size_t ng = 0u;
      if (g.mxg < 1 || g.myg < 1 ||
          !mul_size_checked(static_cast<size_t>(g.mxg), static_cast<size_t>(g.myg), &ng) || ng > kMaxAux) {
        if (err) *err = "s2 hosted fail-closed: " + pf + " MXG*MYG invalid";
        return false;
      }
      if (!hosted_arr1<real>(src, pf + ".ARR", SWG_F32, ng, &a.garr[i], err)) return false;
      if (a.garr[i].size() != ng) {
        if (err) *err = "s2 hosted fail-closed: " + pf + ".ARR extent != MXG*MYG";
        return false;
      }
      g.arr = nullptr;  // rebound to the owned copy by s2_prepare_hosted
    }
    if (!hosted_i32(src, "QCM.MKXC", &a.mkxc, err) || !hosted_i32(src, "QCM.MKYC", &a.mkyc, err) ||
        !hosted_i32(src, "QCM.NCOZ", &a.ncoz, err) || !hosted_i32(src, "QCM.LENSAV", &a.lensav, err) ||
        !hosted_i32(src, "QCM.LENWFT", &a.lenwft, err) || !hosted_i32(src, "QCM.MXD", &a.mxd, err) ||
        !hosted_i32(src, "QCM.MYD", &a.myd, err) || !hosted_i32(src, "QCM.LENSVD", &a.lensvd, err) ||
        !hosted_i32(src, "QCM.LENWFD", &a.lenwfd, err)) {
      return false;
    }
    if (!hosted_arr1<real>(src, "QCM.KX", SWG_F32, kMaxAux, &a.kx, err) ||
        !hosted_arr1<real>(src, "QCM.KY", SWG_F32, kMaxAux, &a.ky, err) ||
        !hosted_arr1<real>(src, "QCM.XPSC", SWG_F32, kMaxAux, &a.xpsc, err) ||
        !hosted_arr1<real>(src, "QCM.XPD", SWG_F32, kMaxAux, &a.xpd, err) ||
        !hosted_arr1<real>(src, "QCM.YPD", SWG_F32, kMaxAux, &a.ypd, err) ||
        !hosted_arr1<real>(src, "QCM.KXD", SWG_F32, kMaxAux, &a.kxd, err) ||
        !hosted_arr1<real>(src, "QCM.KYD", SWG_F32, kMaxAux, &a.kyd, err)) {
      return false;
    }
    // SwanQCM disbk0 / disbk1 are module state carried across COMPUTEs (swancom1.ftn:2333). The executor starts every
    // solve from zero bulk dissipation, so a dispatch is accepted only where SWAN's arrays are still all +0.
    std::vector<real> d0, d1;
    if (!hosted_arr1<real>(src, "QCM.DISBK0", SWG_F32, kMaxAux, &d0, err) ||
        !hosted_arr1<real>(src, "QCM.DISBK1", SWG_F32, kMaxAux, &d1, err)) {
      return false;
    }
    if (!all_pos_zero(d0) || !all_pos_zero(d1)) {
      if (err) *err = "s2 hosted fail-closed: SwanQCM disbk0/disbk1 carry a previous COMPUTE's bulk dissipation";
      return false;
    }
  }

  // ---- SwanIEM surf beat (LSRFB): Pass-2 boundary (SOLVE, ntf > 0) or SwanIEMncalc products (SRFBEAT)
  if (stage == S2Stage::Srfbeat) {
    if (p.lsrfb != 1 || p.srfb_ntf <= 0) {
      if (err) *err = "s2 hosted fail-closed: SRFBEAT stage without LSRFB or with SRFB.NTF <= 0";
      return false;
    }
    if (!hosted_i32(src, "SRFB.NF", &a.srfb_nf, err) || !hosted_i32(src, "SRFB.NIF", &a.srfb_nif, err) ||
        !hosted_i32(src, "SRFB.NFF", &a.srfb_nff, err)) {
      return false;
    }
    if (!hosted_arr1<int32_t>(src, "SRFB.ISS", SWG_I32, kMaxAux, &a.srfb_iss, err) ||
        !hosted_arr1<int32_t>(src, "SRFB.IWT", SWG_I32, kMaxAux, &a.srfb_iwt, err) ||
        !hosted_arr1<int32_t>(src, "SRFB.ITT", SWG_I32, kMaxAux, &a.srfb_itt, err) ||
        !hosted_arr1<real>(src, "SRFB.FREQ", SWG_F32, kMaxAux, &a.srfb_freq, err)) {
      return false;
    }
    {
      // E0(MDC, nf) is a rank-2 export
      EntryMeta m;
      const void* ptr = src.find("SRFB.E0", &m);
      uint64_t count = 0, bytes = 0;
      if (!ptr || !entry_extent(m, &count, &bytes, nullptr) || m.dtype != SWG_F32 || m.rank != 2 ||
          m.shape[0] != p.mdc || count > kMaxAux || bytes != count * sizeof(real)) {
        if (err) *err = "s2 hosted fail-closed: SRFBEAT SRFB.E0 must be F32 (MDC, NF)";
        return false;
      }
      const real* e = static_cast<const real*>(ptr);
      a.srfb_e0.assign(e, e + count);
    }
    a.srfb_ntf = p.srfb_ntf;
    a.have_srfb_idx = true;
  } else if (p.lsrfb == 1 && p.srfb_ntf > 0) {
    // Pass 2 (SwanIEMinitig, SwanIEM.ftn90:283-289): Ebig(MDC, MSC, MCGRD) holds the IG boundary spectra
    EntryMeta m;
    const void* ptr = src.find("SRFB.EBIG", &m);
    uint64_t count = 0, bytes = 0;
    if (!ptr || !entry_extent(m, &count, &bytes, nullptr) || m.dtype != SWG_F32 || m.rank != 3 ||
        m.shape[0] != p.mdc || m.shape[1] != p.msc || m.shape[2] != p.mcgrd || count != nac ||
        bytes != count * sizeof(real)) {
      if (err) *err = "s2 hosted fail-closed: Pass-2 SRFB.EBIG must be F32 (MDC, MSC, MCGRD)";
      return false;
    }
    const real* e = static_cast<const real*>(ptr);
    std::vector<real> eb(e, e + nac);
    c.ebig = std::move(eb);
  }

  *raw = std::move(c);
  *aux = std::move(a);
  return true;
}

bool s2_prepare_hosted(S2Case&& raw, const S2HostedAux& aux, S2Stage stage,
                       std::unique_ptr<const S2PreparedCase>* out, std::string* err) {
  if (!out) {
    if (err) *err = "s2_prepare_hosted: null output";
    return false;
  }
  std::unique_ptr<S2Case> c(new S2Case(std::move(raw)));
  c->rebind_views();
  if (stage == S2Stage::Srfbeat) {
    if (c->p.lsrfb != 1 || c->p.srfb_ntf <= 0) {
      if (err) *err = "s2 hosted fail-closed: SRFBEAT stage needs LSRFB=1 and SRFB.NTF > 0";
      return false;
    }
    // The host's SwanIEMncalc already set ntf (SwanIEM.ftn90:586); the solve-state configuration is Pass 1.
    c->p.srfb_ntf = -1;
    c->ebig.clear();
  }
  int32_t mk_in[2] = {-1, -1};
  if (aux.qcm) {
    // SWQCINIT input candidates (SwanQCM.ftn90:520-529): the SCAT command's (mkxc, mkyc) is either (-1, -1) or the
    // user's values, which SWQCINIT then increments by one; the host only exports the post-SWQCINIT values.
    // the user candidate exists only for mkxc, mkyc >= 2 (checked BEFORE the subtraction: INT32_MIN - 1 is UB)
    const int ncand = (aux.mkxc >= 2 && aux.mkyc >= 2) ? 2 : 1;
    int32_t cands[2][2] = {{-1, -1}, {-1, -1}};
    if (ncand == 2) {
      cands[1][0] = aux.mkxc - 1;
      cands[1][1] = aux.mkyc - 1;
    }
    bool matched = false;
    std::string last = "no candidate";
    for (int k = 0; k < ncand && !matched; ++k) {
      S2Case t(*c);
      const S2Params& tp = t.p;
      phys::qcm::QcmInitIn qin{};
      qin.mdc = tp.mdc;
      qin.msc = tp.msc;
      qin.mcgrd = tp.mcgrd;
      qin.nbgrpt = t.nbgrpt;
      qin.frintf = tp.frintf;
      qin.ddir = tp.ddir;
      qin.grav = tp.grav;
      qin.depmin = tp.depmin;
      qin.pi = tp.pi;
      qin.pi2 = tp.pi2;
      qin.bgridp = t.bgridp.empty() ? nullptr : t.bgridp.data();
      qin.ac2 = t.ac2_init.data();
      qin.dep2 = t.compda_init.data() + static_cast<size_t>(tp.jdp2) * static_cast<size_t>(tp.mcgrd);
      qin.spcsig = t.spcsig.data();
      qin.spcdir = t.spcdir.data();
      qin.fulcir = (tp.fulcir != 0);
      for (int j = 0; j < 7; ++j) qin.pscat[j] = aux.pscat[j];
      qin.mkxc = cands[k][0];
      qin.mkyc = cands[k][1];
      qin.isurf = tp.isurf;
      qin.igen = tp.igen;
      qin.pnums2 = tp.pnums[1];
      phys::qcm::InGrid g[4];
      for (int j = 0; j < 4; ++j) {
        g[j] = aux.g[j];
        g[j].arr = aux.garr[j].empty() ? nullptr : aux.garr[j].data();
      }
      std::string e;
      if (!s2_attach_qcm(&t, qin, g[0], g[1], g[2], g[3], &e)) {
        last = e;
        continue;
      }
      // bit-compare every host-exported SwanQCM table with the re-derivation (FINDINGS E43/E46)
      const bool gen4b = (tp.isurf > 0 && tp.igen == 4);
      const bool same =
          t.qcm.mkxc == aux.mkxc && t.qcm.mkyc == aux.mkyc && t.qcm.ncoz == aux.ncoz &&
          t.qcm_wsave.size() == static_cast<size_t>(aux.lensav) &&
          static_cast<int64_t>(aux.lenwft) == int64_t{2} * t.qcm.ncoz * t.qcm.ncoz &&
          (gen4b ? (t.qcm.mxd == aux.mxd && t.qcm.myd == aux.myd &&
                    t.qcm_wsavd.size() == static_cast<size_t>(aux.lensvd) &&
                    static_cast<int64_t>(aux.lenwfd) == int64_t{2} * t.qcm.mxd * t.qcm.myd)
                 : (aux.mxd == 0 && aux.myd == 0 && aux.lensvd == 0 && aux.lenwfd == 0)) &&
          bit_eq_vec_f32(t.qcm_kx, aux.kx) && bit_eq_vec_f32(t.qcm_ky, aux.ky) &&
          bit_eq_vec_f32(t.qcm_xpsc, aux.xpsc) && bit_eq_vec_f32(t.qcm_xpd, aux.xpd) &&
          bit_eq_vec_f32(t.qcm_ypd, aux.ypd) && bit_eq_vec_f32(t.qcm_kxd, aux.kxd) &&
          bit_eq_vec_f32(t.qcm_kyd, aux.kyd);
      if (!same) {
        last = "re-derived SWQCINIT (mkxc_in=" + std::to_string(cands[k][0]) + ", mkyc_in=" +
               std::to_string(cands[k][1]) + ") differs from the host's SwanQCM state";
        continue;
      }
      *c = std::move(t);
      c->rebind_views();
      mk_in[0] = cands[k][0];
      mk_in[1] = cands[k][1];
      matched = true;
    }
    if (!matched) {
      if (err) *err = "s2 hosted fail-closed: QCM " + last;
      return false;
    }
  } else if (stage == S2Stage::Srfbeat && !s2_finalize_host_tables(c.get(), err)) {
    // s2_load_capsule_raw already finalized the raw case; only the SRFBEAT re-configuration (Pass-1 sentinel)
    // needs the derived tables rebuilt (s2_admissible below re-derives and bit-compares them in every case)
    return false;
  }
  if (!all_finite_vec(c->ebig)) {
    if (err) *err = "s2 hosted fail-closed: non-finite Pass-2 EBIG";
    return false;
  }
  if (!s2_admissible(*c, err)) return false;
  std::unique_ptr<S2PreparedCase> pc(new S2PreparedCase());
  pc->c_ = std::move(c);
  pc->stage_ = stage;
  pc->generation_ = g_s2_generation.fetch_add(1u, std::memory_order_relaxed) + 1u;
  pc->qcm_mkxc_in_ = mk_in[0];
  pc->qcm_mkyc_in_ = mk_in[1];
  *out = std::move(pc);
  return true;
}

S2DepthDeps s2_depth_deps(const S2Case& c) {
  const S2Params& p = c.p;
  const bool has_qcm = (p.iqcm > 0 || p.igen == 4);
  const bool brag_fb = (p.ibrag == 1 && !c.fb.empty());
  S2DepthDeps d;
  // identical predicate to s2_admissible's need_ref_compda (Phase 2 re-derivation)
  d.dep2 = (p.itriad == 1 || p.itriad == 5 || p.iquad == 51 || p.iquad == 52 || p.iquad == 53 || brag_fb ||
            has_qcm);
  d.mud2 = brag_fb && p.imud == 1 && p.varmud != 0 && p.jmudl2 >= 0 && p.jmudl2 < p.mcmvar;
  return d;
}

bool s2_step_admissible(const S2PreparedCase& pc, const S2StepInput& in, std::string* err) {
  auto no = [&](const std::string& m) {
    if (err) *err = "s2 step fail-closed: " + m;
    return false;
  };
  const S2Case& c = pc.c();
  const S2Params& p = c.p;
  const size_t mc_u = static_cast<size_t>(p.mcgrd);
  const size_t nac = c.ac2_init.size();
  const size_t ncomp = c.compda_init.size();
  if (in.nac2 != nac || !in.ac2) return no("AC2 extent differs from the prepared generation");
  if (in.ncompda != ncomp || !in.compda) return no("COMPDA extent differs from the prepared generation");
  if (in.it < 1) return no("time step counter IT < 1");
  if (in.modgam != 0 && in.modgam != 1) return no("MODGAM not a Fortran LOGICAL (0 or 1)");
  if (p.nstatc > 0 && (in.nac1 != nac || !in.ac1)) return no("NSTATC=1 AC1 extent mismatch");
  if (!all_finite_arr(in.ac2, nac)) return no("AC2 contains non-finite entry");
  if (p.nstatc > 0 && !all_finite_arr(in.ac1, nac)) return no("AC1 contains non-finite entry");
  if (p.jdp1 < 0 || p.jdp2 < 0 || static_cast<size_t>(p.jdp1) >= static_cast<size_t>(p.mcmvar) ||
      static_cast<size_t>(p.jdp2) >= static_cast<size_t>(p.mcmvar)) {
    return no("DEP1/DEP2 column outside COMPDA");
  }
  if (!all_finite_arr(in.compda + static_cast<size_t>(p.jdp1) * mc_u, mc_u) ||
      !all_finite_arr(in.compda + static_cast<size_t>(p.jdp2) * mc_u, mc_u)) {
    return no("COMPDA DEP1/DEP2 contains non-finite entry");
  }
  const S2DepthDeps d = s2_depth_deps(c);
  if (d.dep2 && !bit_eq_arr_f32(in.compda + static_cast<size_t>(p.jdp2) * mc_u,
                                c.compda_init.data() + static_cast<size_t>(p.jdp2) * mc_u, mc_u)) {
    return no("DEP2 differs from the generation its derived tables were built from");
  }
  if (d.mud2 && !bit_eq_arr_f32(in.compda + static_cast<size_t>(p.jmudl2) * mc_u,
                                c.compda_init.data() + static_cast<size_t>(p.jmudl2) * mc_u, mc_u)) {
    return no("mud layer column differs from the generation its SWFBXY table was built from");
  }
  return true;
}

}  // namespace s2
}  // namespace swg
