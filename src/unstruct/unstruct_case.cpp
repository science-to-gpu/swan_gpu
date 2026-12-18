// Host-side OPTG=5 unstructured case loader, admission gate, geometry & DAG schedule builder,
// and frozen host tables (compiled with -ffp-contract=off).
#include "unstruct/unstruct_case.h"

#include <cmath>
#include <cstdio>
#include <cstring>

#include "abi/swg.h"
#include "phys/swind.h"
#include "point/nl_tables.h"
#include "point/tcase.h"
#include "unstruct/unstruct_geom.h"

namespace swg {
namespace unstruct {
namespace {

struct UnsReader {
  const EntrySource& src;
  std::string* err;
  bool ok = true;

  bool fail(const std::string& m) {
    if (ok && err) *err = "unstruct: " + m;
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

  const float* arr_f32(const char* name, int32_t rank, const int64_t* expect_shape, uint64_t* out_cnt = nullptr) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p || !entry_extent(m, &count, &bytes, nullptr) || m.dtype != SWG_F32 || m.rank != rank) {
      fail(std::string("missing or malformed f32 array ") + name);
      return nullptr;
    }
    for (int32_t r = 0; r < rank; ++r) {
      if (expect_shape && expect_shape[r] >= 0 && m.shape[r] != expect_shape[r]) {
        fail(std::string("unexpected shape on ") + name);
        return nullptr;
      }
    }
    if (out_cnt) *out_cnt = count;
    return static_cast<const float*>(p);
  }

  const int32_t* arr_i32(const char* name, int32_t rank, const int64_t* expect_shape, EntryMeta* meta_out = nullptr) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p || !entry_extent(m, &count, &bytes, nullptr) || m.dtype != SWG_I32 || m.rank != rank) {
      fail(std::string("missing or malformed i32 array ") + name);
      return nullptr;
    }
    for (int32_t r = 0; r < rank; ++r) {
      if (expect_shape && expect_shape[r] >= 0 && m.shape[r] != expect_shape[r]) {
        fail(std::string("unexpected shape on ") + name);
        return nullptr;
      }
    }
    if (meta_out) *meta_out = m;
    return static_cast<const int32_t*>(p);
  }

  int32_t get_col0(const char* name, int32_t mcmvar, bool required = true) {
    int32_t v = 0;
    if (!geti(name, &v, required)) return -1;
    if (v < 1 || v > mcmvar) {
      if (required) fail(std::string("column index ") + name + " out of range");
      return -1;
    }
    return v - 1;
  }
};

// Build nextcell CSR exactly matching SWAN 41.51 SwanGridCell.ftn90:292-354.
void build_nextcell(int32_t nverts, const std::vector<int32_t>& vcell_ptr,
                    const std::vector<int32_t>& vcell, const std::vector<UnstructCellGeom>& cells,
                    std::vector<int32_t>* vnextcell) {
  vnextcell->assign(vcell.size(), -1);
  for (int32_t iv = 0; iv < nverts; ++iv) {
    const int32_t iv1 = iv + 1;
    const int32_t lo = vcell_ptr[static_cast<size_t>(iv)];
    const int32_t hi = vcell_ptr[static_cast<size_t>(iv + 1)];
    for (int32_t j = lo; j < hi; ++j) {
      const int32_t icell = vcell[static_cast<size_t>(j)];
      const UnstructCellGeom& c = cells[static_cast<size_t>(icell)];
      int32_t vp = -1;
      for (int32_t k = 0; k < 3; ++k) {
        if (c.v[k] == iv1) {
          vp = c.v[(k + 2) % 3];  // v(mod(k+1,3)+1) (1-based)
          break;
        }
      }
      int32_t found = -1;
      for (int32_t l = lo; l < hi; ++l) {
        const int32_t jcell = vcell[static_cast<size_t>(l)];
        const UnstructCellGeom& c2 = cells[static_cast<size_t>(jcell)];
        int32_t vn = -1;
        for (int32_t k = 0; k < 3; ++k) {
          if (c2.v[k] == iv1) {
            vn = c2.v[(k + 1) % 3];  // v(mod(k,3)+1) (1-based)
            break;
          }
        }
        if (vn == vp) {
          found = jcell;
          break;
        }
      }
      (*vnextcell)[static_cast<size_t>(j)] = found;
    }
  }
}

UnstructLevelSched flatten_schedule(const sched::unstruct::Schedule& s) {
  UnstructLevelSched ls;
  ls.level_ptr = s.level_ptr;
  ls.level_verts.resize(s.level_tasks.size());
  for (size_t i = 0; i < s.level_tasks.size(); ++i) {
    ls.level_verts[i] = s.tasks[static_cast<size_t>(s.level_tasks[i])];
  }
  ls.max_width = s.max_width;
  ls.raw_edges = s.raw_edges;
  ls.war_edges = s.war_edges;
  return ls;
}

bool check_admissible(const UnstructParams& p, int32_t parll, int32_t numobs, int32_t idiffr,
                      int32_t lsetup, int32_t iveg, int32_t iturbv, int32_t ibrag,
                      int32_t iqcm, int32_t iice, int32_t varaice, int32_t nptst, int32_t oned,
                      std::string* err) {
  auto no = [&](const std::string& why) {
    if (err) *err = "unstruct fail-closed: " + why;
    return false;
  };
  if (parll != 0) return no("PARLL != 0 (MPI not supported; reference is serial SWAN 41.51)");
  if (oned != 0) return no("ONED != 0");
  if (numobs != 0) return no("NUMOBS > 0 (obstacles not admitted)");
  if (idiffr != 0) return no("IDIFFR != 0 (diffraction not admitted)");
  if (lsetup != 0) return no("LSETUP != 0 (wave setup not admitted)");
  if (iveg != 0) return no("IVEG != 0 (vegetation not admitted)");
  if (iturbv != 0) return no("ITURBV != 0 (turbulence not admitted)");
  if (ibrag != 0) return no("IBRAG != 0 (Bragg scattering not admitted)");
  if (iqcm != 0) return no("IQCM != 0 (quasi-coherent mode not admitted)");
  if (iice != 0 || varaice != 0) return no("IICE/VARAICE != 0 (sea-ice not admitted)");
  if (!p.have_wavage) return no("WAVAGE missing from capsule (anti-GSE guard, SwanTranspAc.ftn90:135)");
  if (!std::isfinite(p.wavage) || p.wavage < real(0.0f)) return no("WAVAGE non-finite or negative");
  if (p.wavage > real(0.0f)) return no("WAVAGE > 0 (anti-GSE SwanGSECorr not admitted)");
  if (p.imud != 0) return no("IMUD != 0 (fluid mud not admitted)");
  if (p.icur != 0) return no("ICUR != 0 (ambient currents not admitted in full solve yet)");
  if (p.dyndep != 0) return no("DYNDEP != 0 (dynamic depth not admitted in full solve yet)");
  if (p.ladds != 0) return no("LADDS != 0 (dissipation output budgets not admitted yet)");
  if (nptst != 0) return no("NPTST != 0 (test-point printouts not admitted)");
  if (p.igen == 4) return no("IGEN == 4 (QCSOURCE not admitted)");
  if (p.kspher != 0 && p.kspher != 1) return no("KSPHER not in {0, 1}");
  if (p.isurf != 0 && p.isurf != 1) return no("ISURF not in {0, 1}");
  if (p.isurf == 1 && (p.ifrsrf != 0 || p.idisrf != 0)) return no("ISURF=1 requires IFRSRF=0, IDISRF=0");
  if (p.ibot < 0 || p.ibot > 3) return no("IBOT not in {0, 1, 2, 3}");
  if (p.iwind != 0 && p.iwind != 1 && p.iwind != 2 && p.iwind != 3 && p.iwind != 5)
    return no("IWIND not in {0, 1, 2, 3, 5}");
  if (p.iwind > 0 && p.idrag != 1 && p.idrag != 2) return no("IDRAG not in {1, 2}");
  if (p.iwcap != 0 && p.iwcap != 1 && p.iwcap != 2 && p.iwcap != 7) return no("IWCAP not in {0, 1, 2, 7}");
  if (p.iquad != 0 && p.iquad != 2) return no("IQUAD not in {0, 2}");
  if (p.itriad != 0 && p.itriad != 1 && p.itriad != 5) return no("ITRIAD not in {0, 1, 5}");
  if (p.itriad == 5 && p.tcoll == 0) return no("ITRIAD=5 requires TCOLL=1 (collinear DCTA)");
  if (p.itriad > 0 && p.ibiph != 1) return no("ITRIAD>0 requires IBIPH=1");
  const int32_t p21 = static_cast<int32_t>(p.pnums[20]);
  if (p21 != 0 && p21 != 1) return no("PNUMS(21) not in {0, 1}");
  if (p.nstatc != 0 && p.nstatc != 1) return no("NSTATC not in {0, 1}");
  if (p.nstatc == 1 && !(p.rdtim > 0.0)) return no("NSTATC=1 requires positive RDTIM");
  if (p.mdc < 2 || p.msc < 2 || p.nverts < 3 || p.ncells < 1) return no("mesh/spectral dimensions invalid");
  return true;
}

}  // namespace

bool load_unstruct_case(const EntrySource& src, UnstructCase* out, std::string* err) {
  UnstructCase c;
  UnsReader r{src, err};
  UnstructParams& p = c.p;

  int32_t optg = 0, uns_topo = 0, mcgrd = 0;
  r.geti("OPTG", &optg);
  if (!r.ok) return false;
  if (optg != 5) return r.fail("OPTG != 5 (got " + std::to_string(optg) + ")");
  r.geti("UNS.TOPOLOGY", &uns_topo);
  if (!r.ok || uns_topo != 1) return r.fail("UNS.TOPOLOGY != 1 (unstructured topology not exported)");

  int32_t parll = 0, numobs = 0, idiffr = 0, lsetup = 0, iveg = 0, iturbv = 0, ibrag = 0, iqcm = 0;
  int32_t iice = 0, varaice = 0, nptst = 0, oned = 0;
  r.geti("NVERTS", &p.nverts);
  r.geti("NCELLS", &p.ncells);
  r.geti("MCGRD", &mcgrd);
  r.geti("MDC", &p.mdc);
  r.geti("MSC", &p.msc);
  r.geti("MCMVAR", &p.mcmvar);
  r.geti("UNS.NSWEEP", &p.nsweep);
  r.geti("UNS.ITSWP", &p.itswp);
  r.geti("ITERMX", &p.itermx);
  r.geti("NSTATC", &p.nstatc);
  r.geti("ICOND", &p.icond);
  r.geti("KSPHER", &p.kspher);
  r.geti("IGEN", &p.igen);
  r.geti("IWIND", &p.iwind);
  r.geti("IDRAG", &p.idrag);
  r.geti("IWCAP", &p.iwcap);
  r.geti("IWCCUR", &p.iwccur);
  r.geti("IQUAD", &p.iquad);
  r.geti("ITRIAD", &p.itriad);
  r.geti("IBIPH", &p.ibiph);
  r.geti("ISURF", &p.isurf);
  r.geti("IFRSRF", &p.ifrsrf, false);
  r.geti("IDISRF", &p.idisrf, false);
  r.geti("IBOT", &p.ibot);
  r.geti("ICUR", &p.icur);
  r.geti("IREFR", &p.irefr);
  r.geti("ITFRE", &p.itfre);
  r.geti("IMUD", &p.imud);
  r.geti("FULCIR", &p.fulcir);
  r.geti("ACUPDA", &p.acupda);
  r.geti("BRESCL", &p.brescl);
  r.geti("OFFSRC", &p.offsrc);
  r.geti("LADDS", &p.ladds);
  r.geti("DYNDEP", &p.dyndep);
  r.geti("VARWI", &p.varwi);
  r.geti("VARFR", &p.varfr);
  r.geti("TCOLL", &p.tcoll, false);

  r.geti("PARLL", &parll);
  r.geti("NUMOBS", &numobs);
  r.geti("IDIFFR", &idiffr);
  r.geti("LSETUP", &lsetup);
  r.geti("IVEG", &iveg);
  r.geti("ITURBV", &iturbv);
  r.geti("IBRAG", &ibrag);
  r.geti("IQCM", &iqcm);
  r.geti("IICE", &iice);
  r.geti("VARAICE", &varaice, false);
  r.geti("NPTST", &nptst);
  r.geti("ONED", &oned);

  r.getf("DEPMIN", &p.depmin);
  r.getf("DDIR", &p.ddir);
  r.getf("FRINTF", &p.frintf);
  r.getf("FRINTH", &p.frinth);
  r.getf("GRAV", &p.grav);
  r.getf("RHO", &p.rho);
  r.getf("PI", &p.pi);
  r.getf("REARTH", &p.rearth);
  const bool have_yoffs = r.getf("YOFFS", &p.yoffs, false);
  r.getf("U10", &p.u10);
  r.getf("WDIC", &p.wdic);
  const bool have_cdcap = r.getf("CDCAP", &p.cdcap, false);
  r.getf("ICEWIND", &p.icewind, false);
  p.have_wavage = r.getf("WAVAGE", &p.wavage, false);
  r.getf("UNS.ASORT", &p.asort);
  r.getd("RDTIM", &p.rdtim, false);

  if (!r.ok) return false;
  if (mcgrd != p.nverts) return r.fail("MCGRD != NVERTS");
  // A scalar the solve reads is refused when missing, never defaulted (critic v24 A2.4; m1pos_case.cpp:312, 331):
  // YOFFS shifts the latitude of every vertex on a spherical mesh (COSLAT / TANLAT below), CDCAP caps the WINDP1 drag.
  if (p.kspher > 0 && !have_yoffs) return r.fail("KSPHER > 0 without YOFFS (latitude offset not exported)");
  if (p.iwind > 0 && !have_cdcap) return r.fail("IWIND > 0 without CDCAP (drag cap not exported)");
  // Positive physical scalars (getf already refused non-finite ones; mirrors s2_admissible)
  {
    const struct {
      real v;
      const char* name;
    } pos[] = {{p.depmin, "DEPMIN"}, {p.grav, "GRAV"},     {p.rho, "RHO"}, {p.ddir, "DDIR"},
               {p.frintf, "FRINTF"}, {p.frinth, "FRINTH"}, {p.pi, "PI"},   {p.rearth, "REARTH"}};
    for (const auto& x : pos) {
      if (!(x.v > real(0.0f))) return r.fail(std::string(x.name) + " <= 0");
    }
  }

  // Host-only release-scope scalars (lane v24-unstruct-promo): optional here, refused by unstruct_release_scope when
  // missing. Reading them never changes admission of the validation path.
  {
    UnstructScope& s = c.scope;
    s.have_yoffs = have_yoffs;
    s.have_cdcap = have_cdcap;
    s.parll = parll;
    s.oned = oned;
    s.nptst = nptst;
    s.numobs = numobs;
    s.idiffr = idiffr;
    s.lsetup = lsetup;
    auto opt_i = [&](const char* name, int32_t* v) {
      int32_t t = 0;
      if (r.geti(name, &t, false)) *v = t;
    };
    opt_i("LSRFB", &s.lsrfb);
    opt_i("KREPTX", &s.kreptx);
    opt_i("ITEST", &s.itest);
    opt_i("ITRACE", &s.itrace);
    opt_i("NSTATM", &s.nstatm);
    opt_i("VARWLV", &s.varwlv);
    opt_i("OUTREQ.QB", &s.outreq_qb);
    opt_i("JWLV2", &s.jwlv2);
    opt_i("JFRC2", &s.jfrc2);
    opt_i("JWX2", &s.jwx2);
    opt_i("JWY2", &s.jwy2);
    // ALPC: read without the finite requirement of getf (a non-finite ALPC must reach the scope check, not abort here)
    EntryMeta m;
    const void* pa = src.find("ALPC", &m);
    uint64_t cnt = 0, nb = 0;
    if (pa && entry_extent(m, &cnt, &nb, nullptr) && cnt == 1 && m.dtype == SWG_F32) {
      std::memcpy(&s.alpc, pa, 4);
      s.have_alpc = true;
    }
  }

  p.nb = p.mdc * p.msc;
  p.pi2 = 2.0f * p.pi;
  p.degrad = p.pi / 180.0f;
  p.lendeg = (p.rearth * p.pi) / 180.0f;  // SWAN 41.51 swanpre1.ftn:828
  p.fguess = (p.iwind > 2 && p.nstatc == 0 && p.icond != 4) ? 1 : 0;

  // Parameter arrays
  auto load_p = [&](const char* name, real* dst, int32_t cap, int32_t req_min) {
    uint64_t cnt = 0;
    const float* fp = r.arr_f32(name, 1, nullptr, &cnt);
    if (!fp || static_cast<int32_t>(cnt) < req_min) {
      r.fail(std::string("parameter array ") + name + " too short");
      return;
    }
    const int32_t n = static_cast<int32_t>(cnt) < cap ? static_cast<int32_t>(cnt) : cap;
    for (int32_t i = 0; i < n; ++i) dst[i] = fp[i];
  };
  load_p("PNUMS", p.pnums, 36, 30);
  load_p("PWIND", p.pwind, 40, 31);
  load_p("PWCAP", p.pwcap, 15, 14);
  load_p("PBOT", p.pbot, 10, 5);
  load_p("PSURF", p.psurf, 10, 2);
  load_p("PTRIAD", p.ptriad, 10, 10);
  load_p("PQUAD", p.pquad, 10, 5);
  load_p("PWTAIL", p.pwtail, 8, 8);
  if (!r.ok) return false;
  // Every SWAN parameter must be finite before any float->int cast (PNUMS(21) below and in check_admissible, PTRIAD(10)
  // in nl_admissible, PNUMS(29|32|33|35) in the solve) or table derivation (FAC4WW from PQUAD(1)); a NaN parameter would
  // otherwise slip through ordered comparisons (critic v24 A2, mirrors s2_admissible).
  {
    const struct {
      const real* a;
      int32_t n;
      const char* name;
    } arrs[] = {{p.pnums, 36, "PNUMS"}, {p.pwind, 40, "PWIND"},   {p.pwcap, 15, "PWCAP"}, {p.pbot, 10, "PBOT"},
                {p.psurf, 10, "PSURF"}, {p.ptriad, 10, "PTRIAD"}, {p.pquad, 10, "PQUAD"}, {p.pwtail, 8, "PWTAIL"}};
    for (const auto& x : arrs) {
      for (int32_t i = 0; i < x.n; ++i) {
        if (!std::isfinite(x.a[i]))
          return r.fail(std::string("non-finite SWAN parameter ") + x.name + "(" + std::to_string(i + 1) + ")");
      }
    }
    // float -> int32 casts of PNUMS(21|29|32|33|35) (here, check_admissible, unstruct_geom.h): in-range values only
    for (int32_t k : {20, 28, 31, 32, 34}) {
      if (!(std::fabs(p.pnums[k]) <= real(1.0e7f)))
        return r.fail("PNUMS(" + std::to_string(k + 1) + ") outside the safe integer range");
    }
    // SWAN 41.51 swancom4.ftn:245-252 FAC4WW: LAMBDA = PQUAD(1) must lie in (0, 0.414) for ACOS / ASIN / LOG(1-LAMBDA)
    if (p.iquad > 0 && !(p.pquad[0] > real(0.0f) && p.pquad[0] < real(0.414f)))
      return r.fail("IQUAD > 0 with PQUAD(1) (DIA lambda) outside (0, 0.414)");
    // TCOEF transfer function INT(PTRIAD(10)) (swancom4.ftn:2999) is cast before nl_admissible checks 1..4
    if (p.itriad == 1 && !(p.ptriad[9] >= real(1.0f) && p.ptriad[9] < real(5.0f)))
      return r.fail("ITRIAD = 1 with PTRIAD(10) (TCOEF transfer) outside [1, 5)");
  }

  p.stop_mode = static_cast<int32_t>(p.pnums[20]);
  if (!check_admissible(p, parll, numobs, idiffr, lsetup, iveg, iturbv, ibrag, iqcm, iice, varaice, nptst, oned, err))
    return false;

  // COMPDA column indices (0-based)
  p.jdp1 = r.get_col0("JDP1", p.mcmvar, false);
  p.jdp2 = r.get_col0("JDP2", p.mcmvar, true);
  p.jhs = r.get_col0("JHS", p.mcmvar, true);
  p.jubot = r.get_col0("JUBOT", p.mcmvar, true);
  p.jpbot = r.get_col0("JPBOT", p.mcmvar, true);
  p.jqb = r.get_col0("JQB", p.mcmvar, true);
  p.jursel = r.get_col0("JURSEL", p.mcmvar, true);
  p.jbiph = r.get_col0("JBIPH", p.mcmvar, true);
  p.justar = r.get_col0("JUSTAR", p.mcmvar, true);
  p.jzel = r.get_col0("JZEL", p.mcmvar, false);
  p.jtauw = r.get_col0("JTAUW", p.mcmvar, false);
  p.jdhs = r.get_col0("JDHS", p.mcmvar, true);
  p.jdtm = r.get_col0("JDTM", p.mcmvar, true);
  p.jwx2 = r.get_col0("JWX2", p.mcmvar, false);
  p.jwy2 = r.get_col0("JWY2", p.mcmvar, false);
  p.jvx2 = r.get_col0("JVX2", p.mcmvar, false);
  p.jvy2 = r.get_col0("JVY2", p.mcmvar, false);
  p.jfrc2 = r.get_col0("JFRC2", p.mcmvar, false);
  p.jaice2 = r.get_col0("JAICE2", p.mcmvar, false);
  p.jmudl2 = r.get_col0("JMUDL2", p.mcmvar, false);
  if (!r.ok) return false;
  if (p.varfr != 0 && p.jfrc2 <= 0) return r.fail("VARFR != 0 requires allocated JFRC2 > 1");
  if (p.varwi != 0 && (p.jwx2 <= 0 || p.jwy2 <= 0)) return r.fail("VARWI != 0 requires allocated JWX2/JWY2 > 1");

  // Spectral arrays
  const int64_t sh_sig[1] = {p.msc};
  const int64_t sh_dir[2] = {p.mdc, 6};
  const int64_t sh_spw[2] = {p.msc, 6};
  const float* fp_sig = r.arr_f32("SPCSIG", 1, sh_sig);
  const float* fp_dir = r.arr_f32("SPCDIR", 2, sh_dir);
  const float* fp_spw = r.arr_f32("SIGPOW", 2, sh_spw);
  if (!r.ok) return false;
  // Spectral grid domain (mirrors s2_admissible): SPCSIG finite, > 0, strictly increasing (FAC4WW XIS = SIG(MSC2) /
  // SIG(MSC1) and LOG(XIS)); SPCDIR / SIGPOW finite.
  for (int32_t is = 0; is < p.msc; ++is) {
    if (!std::isfinite(fp_sig[is]) || !(fp_sig[is] > 0.0f)) return r.fail("SPCSIG non-finite or <= 0");
    if (is > 0 && !(fp_sig[is] > fp_sig[is - 1])) return r.fail("SPCSIG not strictly increasing");
  }
  for (int64_t k = 0; k < 6 * static_cast<int64_t>(p.mdc); ++k) {
    if (!std::isfinite(fp_dir[k])) return r.fail("non-finite SPCDIR");
  }
  for (int64_t k = 0; k < 6 * static_cast<int64_t>(p.msc); ++k) {
    if (!std::isfinite(fp_spw[k])) return r.fail("non-finite SIGPOW");
  }

  c.spcsig.assign(fp_sig, fp_sig + p.msc);
  c.spcdir_th.assign(fp_dir, fp_dir + p.mdc);
  c.ecos.assign(fp_dir + p.mdc, fp_dir + 2 * p.mdc);
  c.esin.assign(fp_dir + 2 * p.mdc, fp_dir + 3 * p.mdc);
  c.coscos.assign(fp_dir + 3 * p.mdc, fp_dir + 4 * p.mdc);
  c.sincos.assign(fp_dir + 4 * p.mdc, fp_dir + 5 * p.mdc);
  c.sinsin.assign(fp_dir + 5 * p.mdc, fp_dir + 6 * p.mdc);
  c.sigpow.assign(fp_spw, fp_spw + 6 * p.msc);

  // Unstructured topology arrays
  const int64_t sh_xy[2] = {2, p.nverts};
  const int64_t sh_va[2] = {2, p.nverts};
  const int64_t sh_cv[2] = {3, p.ncells};
  const int64_t sh_vp[1] = {p.nverts + 1};
  const int64_t sh_fl[2] = {p.nverts, p.nsweep};
  const float* fp_xy = r.arr_f32("UNS.VERTXY", 2, sh_xy);
  const int32_t* ip_va = r.arr_i32("UNS.VATTI", 2, sh_va);
  const int32_t* ip_cv = r.arr_i32("UNS.CELLV", 2, sh_cv);
  const int32_t* ip_vp = r.arr_i32("UNS.VCELL.PTR", 1, sh_vp);
  EntryMeta m_vc;
  const int32_t* ip_vc = r.arr_i32("UNS.VCELL", 1, nullptr, &m_vc);
  const int32_t* ip_fl = r.arr_i32("UNS.FLIST", 2, sh_fl);
  if (!r.ok) return false;

  p.nnz = static_cast<int32_t>(m_vc.shape[0]);
  const int64_t sh_sm[2] = {p.nnz, p.nsweep};
  const int64_t sh_sm1[1] = {p.nnz};
  const int32_t* ip_sm = r.arr_i32("UNS.SWPMASK", 2, sh_sm);
  const int32_t* ip_sm1 = r.arr_i32("UNS.SWPMASK1", 1, sh_sm1);
  if (!r.ok) return false;

  c.vert_x.resize(static_cast<size_t>(p.nverts));
  c.vert_y.resize(static_cast<size_t>(p.nverts));
  c.vmarker.resize(static_cast<size_t>(p.nverts));
  c.vbc.resize(static_cast<size_t>(p.nverts));
  for (int32_t i = 0; i < p.nverts; ++i) {
    if (!std::isfinite(fp_xy[2 * i + 0]) || !std::isfinite(fp_xy[2 * i + 1])) return r.fail("non-finite UNS.VERTXY");
    c.vert_x[static_cast<size_t>(i)] = fp_xy[2 * i + 0];
    c.vert_y[static_cast<size_t>(i)] = fp_xy[2 * i + 1];
    c.vmarker[static_cast<size_t>(i)] = ip_va[2 * i + 0];
    c.vbc[static_cast<size_t>(i)] = ip_va[2 * i + 1];
  }

  c.vcell_ptr.resize(static_cast<size_t>(p.nverts + 1));
  for (int32_t i = 0; i <= p.nverts; ++i) c.vcell_ptr[static_cast<size_t>(i)] = ip_vp[i] - 1;  // 0-based
  if (c.vcell_ptr[0] != 0 || c.vcell_ptr[static_cast<size_t>(p.nverts)] != p.nnz)
    return r.fail("malformed UNS.VCELL.PTR");
  c.vcell.resize(static_cast<size_t>(p.nnz));
  for (int32_t i = 0; i < p.nnz; ++i) {
    const int32_t cid = ip_vc[i] - 1;
    if (cid < 0 || cid >= p.ncells) return r.fail("UNS.VCELL out of range");
    c.vcell[static_cast<size_t>(i)] = cid;
  }

  // Recompute cell geometry (SwanGridCell.ftn90:153-226) and nextcell (:292-354)
  c.cells.resize(static_cast<size_t>(p.ncells));
  for (int32_t ic = 0; ic < p.ncells; ++ic) {
    const int32_t v1 = ip_cv[3 * ic + 0];
    const int32_t v2 = ip_cv[3 * ic + 1];
    const int32_t v3 = ip_cv[3 * ic + 2];
    if (v1 < 1 || v1 > p.nverts || v2 < 1 || v2 > p.nverts || v3 < 1 || v3 > p.nverts)
      return r.fail("UNS.CELLV vertex id out of range");
    c.cells[static_cast<size_t>(ic)] = unstruct_cell_geom(v1, v2, v3, c.vert_x.data(), c.vert_y.data(), p.pi);
  }
  build_nextcell(p.nverts, c.vcell_ptr, c.vcell, c.cells, &c.vnextcell);

  // Cross-check our recomputed in_sweep against host-exported UNS.SWPMASK and UNS.SWPMASK1!
  c.swpmask_mismatches = 0;
  for (int32_t s = 1; s <= p.nsweep; ++s) {
    const real sdir = unstruct_sweep_sdir(p.asort, p.pi, p.pi2, s, p.nsweep);
    for (int32_t iv = 0; iv < p.nverts; ++iv) {
      for (int32_t k = c.vcell_ptr[static_cast<size_t>(iv)]; k < c.vcell_ptr[static_cast<size_t>(iv + 1)]; ++k) {
        const UnstructCellGeom& cg = c.cells[static_cast<size_t>(c.vcell[static_cast<size_t>(k)])];
        int32_t kl = -1;
        for (int32_t j = 0; j < 3; ++j) if (cg.v[j] == iv + 1) kl = j;
        if (kl < 0) return r.fail("CSR cell does not contain vertex");
        const int32_t got = unstruct_in_sweep(cg.th1[kl], cg.th2[kl], p.asort, p.pi, p.pi2, s, p.nsweep, sdir) ? 1 : 0;
        const int32_t want = ip_sm[static_cast<size_t>(k) + static_cast<size_t>(s - 1) * static_cast<size_t>(p.nnz)];
        if (got != want) ++c.swpmask_mismatches;
      }
    }
  }
  {
    const real sdir1 = unstruct_sweep_sdir(p.asort, p.pi, p.pi2, 1, 1);
    for (int32_t iv = 0; iv < p.nverts; ++iv) {
      for (int32_t k = c.vcell_ptr[static_cast<size_t>(iv)]; k < c.vcell_ptr[static_cast<size_t>(iv + 1)]; ++k) {
        const UnstructCellGeom& cg = c.cells[static_cast<size_t>(c.vcell[static_cast<size_t>(k)])];
        int32_t kl = -1;
        for (int32_t j = 0; j < 3; ++j) if (cg.v[j] == iv + 1) kl = j;
        const int32_t got = unstruct_in_sweep(cg.th1[kl], cg.th2[kl], p.asort, p.pi, p.pi2, 1, 1, sdir1) ? 1 : 0;
        const int32_t want = ip_sm1[static_cast<size_t>(k)];
        if (got != want) ++c.swpmask_mismatches;
      }
    }
  }
  if (c.swpmask_mismatches != 0)
    return r.fail("recomputed cell th1/th2 disagrees with UNS.SWPMASK (" + std::to_string(c.swpmask_mismatches) + " diffs)");

  // Initial state arrays AC2, AC1, COMPDA
  const int64_t sh_ac2[3] = {p.mdc, p.msc, p.nverts};
  const int64_t sh_cda[2] = {p.nverts, p.mcmvar};
  const float* fp_ac2 = r.arr_f32("AC2", 3, sh_ac2);
  const float* fp_cda = r.arr_f32("COMPDA", 2, sh_cda);
  if (!r.ok) return false;
  c.init_ac2.assign(fp_ac2, fp_ac2 + static_cast<int64_t>(p.nverts) * p.nb);
  c.init_compda.assign(fp_cda, fp_cda + static_cast<int64_t>(p.nverts) * p.mcmvar);
  if (p.nstatc == 1 && p.itermx > 1) {
    const float* fp_ac1 = r.arr_f32("AC1", 3, sh_ac2);
    if (!r.ok) return false;
    c.init_ac1.assign(fp_ac1, fp_ac1 + static_cast<int64_t>(p.nverts) * p.nb);
  }

  // Active vertices mask (SwanCompUnstruc.ftn90:652-659)
  const float* dep2 = c.init_compda.data() + static_cast<int64_t>(p.jdp2) * p.nverts;
  c.active.resize(static_cast<size_t>(p.nverts));
  for (int32_t i = 0; i < p.nverts; ++i) {
    c.active[static_cast<size_t>(i)] = (dep2[i] > p.depmin) ? 1u : 0u;
  }

  // Spherical per-vertex trig tables (exact glibc 2.44 cosf / tanf matching SwanCompUnstruc / SwanPropvelS)
  if (p.kspher > 0) {
    c.coslat.resize(static_cast<size_t>(p.nverts));
    c.tanlat.resize(static_cast<size_t>(p.nverts));
    for (int32_t i = 0; i < p.nverts; ++i) {
      const float arg = p.degrad * (c.vert_y[static_cast<size_t>(i)] + p.yoffs);
      c.coslat[static_cast<size_t>(i)] = std::cos(arg);
      c.tanlat[static_cast<size_t>(i)] = std::tan(arg);
    }
  }

  // Build exact RAW+WAR level schedules via merged #41 sched::unstruct::build_schedule & verify with check_schedule!
  sched::unstruct::Mesh mesh;
  mesh.nverts = p.nverts;
  mesh.ncells = p.ncells;
  mesh.x = c.vert_x;
  mesh.y = c.vert_y;
  mesh.cellv.resize(static_cast<size_t>(3 * p.ncells));
  for (int32_t ic = 0; ic < p.ncells; ++ic) {
    mesh.cellv[static_cast<size_t>(3 * ic + 0)] = c.cells[static_cast<size_t>(ic)].v[0] - 1;
    mesh.cellv[static_cast<size_t>(3 * ic + 1)] = c.cells[static_cast<size_t>(ic)].v[1] - 1;
    mesh.cellv[static_cast<size_t>(3 * ic + 2)] = c.cells[static_cast<size_t>(ic)].v[2] - 1;
  }
  mesh.vcell_ptr = c.vcell_ptr;
  mesh.vcell = c.vcell;
  std::string merr;
  if (!sched::unstruct::finalize_mesh(&mesh, &merr)) return r.fail("finalize_mesh: " + merr);

  c.sweep_scheds.resize(static_cast<size_t>(p.nsweep));
  c.max_level_width = 1;
  for (int32_t s = 0; s < p.nsweep; ++s) {
    sched::unstruct::SweepInput si;
    si.order.resize(static_cast<size_t>(p.nverts));
    for (int32_t i = 0; i < p.nverts; ++i) {
      si.order[static_cast<size_t>(i)] = ip_fl[static_cast<size_t>(i) + static_cast<size_t>(s) * static_cast<size_t>(p.nverts)] - 1;
    }
    si.active = c.active;
    si.cell_in_sweep.resize(static_cast<size_t>(p.nnz));
    for (int32_t k = 0; k < p.nnz; ++k) {
      si.cell_in_sweep[static_cast<size_t>(k)] =
          ip_sm[static_cast<size_t>(k) + static_cast<size_t>(s) * static_cast<size_t>(p.nnz)] ? 1u : 0u;
    }
    sched::unstruct::Schedule sch;
    if (!sched::unstruct::build_schedule(mesh, si, &sch, &merr))
      return r.fail("build_schedule sweep " + std::to_string(s + 1) + ": " + merr);
    const auto chk = sched::unstruct::check_schedule(mesh, si, sch, 2, static_cast<uint32_t>(101 + s));
    if (!chk.ok)
      return r.fail("check_schedule sweep " + std::to_string(s + 1) + ": " + chk.first_violation);
    c.sweep_scheds[static_cast<size_t>(s)] = flatten_schedule(sch);
    if (sch.max_width > c.max_level_width) c.max_level_width = sch.max_width;
  }
  // n=1 full-circle schedule (used when iter >= itswp && fulcir)
  {
    sched::unstruct::SweepInput si;
    si.order.resize(static_cast<size_t>(p.nverts));
    for (int32_t i = 0; i < p.nverts; ++i) si.order[static_cast<size_t>(i)] = ip_fl[static_cast<size_t>(i)] - 1;
    si.active = c.active;
    si.cell_in_sweep.resize(static_cast<size_t>(p.nnz));
    for (int32_t k = 0; k < p.nnz; ++k) si.cell_in_sweep[static_cast<size_t>(k)] = ip_sm1[static_cast<size_t>(k)] ? 1u : 0u;
    sched::unstruct::Schedule sch;
    if (!sched::unstruct::build_schedule(mesh, si, &sch, &merr))
      return r.fail("build_schedule n=1: " + merr);
    const auto chk = sched::unstruct::check_schedule(mesh, si, sch, 2, 777u);
    if (!chk.ok) return r.fail("check_schedule n=1: " + chk.first_violation);
    c.sweep1_sched = flatten_schedule(sch);
    if (sch.max_width > c.max_level_width) c.max_level_width = sch.max_width;
  }

  // Host WINDP1 + WNDPAR frozen tables (when IWIND > 0)
  if (p.iwind > 0) {
    c.wind_pts.resize(static_cast<size_t>(p.nverts));
    const float* wx2 = (p.varwi != 0 && p.jwx2 >= 0) ? (c.init_compda.data() + static_cast<int64_t>(p.jwx2) * p.nverts) : nullptr;
    const float* wy2 = (p.varwi != 0 && p.jwy2 >= 0) ? (c.init_compda.data() + static_cast<int64_t>(p.jwy2) * p.nverts) : nullptr;
    const float const_wx = p.u10 * std::cos(p.wdic);
    const float const_wy = p.u10 * std::sin(p.wdic);
    for (int32_t i = 0; i < p.nverts; ++i) {
      const float awx = wx2 ? wx2[i] : const_wx;
      const float awy = wy2 ? wy2[i] : const_wy;
      UnstructWindPt wp{};
      for (int32_t var = 0; var < 2; ++var) {
        phys::WindP1In wi{};
        wi.iwind = (var == 0) ? 2 : 3;
        wi.idrag = p.idrag;
        wi.mdc = p.mdc;
        wi.awx = awx;
        wi.awy = awy;
        wi.spcdir1 = c.spcdir_th[0];
        wi.spcdirm = c.spcdir_th[static_cast<size_t>(p.mdc - 1)];
        wi.pi = p.pi;
        wi.pi2 = p.pi2;
        wi.ddir = p.ddir;
        wi.grav = p.grav;
        wi.cdcap = p.cdcap;
        wi.pwind12 = p.pwind[11];
        wi.pwind13 = p.pwind[12];
        phys::WindP1Out wo{};
        phys::windp1_host(wi, &wo);
        wp.wind10[var] = wo.wind10;
        wp.thetaw[var] = wo.thetaw;
        wp.ctw[var] = std::cos(wo.thetaw);
        wp.stw[var] = std::sin(wo.thetaw);
        wp.ufric[var] = wo.ufric;
        wp.fpm[var] = wo.fpm;
        wp.idwmin[var] = wo.idwmin;
        wp.idwmax[var] = wo.idwmax;
      }
      phys::wndpar_frozen_host(p.grav, p.pi, dep2[i], wp.wind10[0], &wp.sigpkd, &wp.alpmd);
      c.wind_pts[static_cast<size_t>(i)] = wp;
    }
  }

  // Always copy PTRIAD(1..10) into p.triad.ptriad so SWSNL2 Ursell gate PTRIAD(3)=10. works even when ITRIAD=0!
  for (int32_t i = 0; i < 10; ++i) p.triad.ptriad[i] = p.ptriad[i];

  // Host NL tables (FAC4WW + FAC3WW, reusing src/point/nl_tables.h bit-for-bit!)
  if (p.iquad > 0 || p.itriad > 0) {
    TInput tin{};
    tin.mdc = p.mdc;
    tin.msc = p.msc;
    tin.iquad = p.iquad;
    tin.itriad = p.itriad;
    tin.ibiph = p.ibiph;
    tin.isurf = p.isurf;
    tin.icur = p.icur;
    tin.dyndep = p.dyndep;
    tin.fulcir = p.fulcir;
    tin.grav = p.grav;
    tin.pi = p.pi;
    tin.ddir = p.ddir;
    tin.frintf = p.frintf;
    tin.depmin = p.depmin;
    tin.spcsig = c.spcsig.data();
    tin.pwtail.assign(p.pwtail, p.pwtail + 8);

    NlTables nlt;
    std::string nlerr;
    if (!nl_load_params(src, tin, p.tcoll, &nlt.k, &nlerr)) return r.fail(nlerr);
    if (!nl_admissible(tin, nlt.k, p.tcoll, &nlerr)) return r.fail(nlerr);
    if (!nl_build_tables(tin, &nlt, &nlerr)) return r.fail(nlerr);

    p.xis = nlt.xis;
    p.snl2 = nlt.k.q;
    p.triad = nlt.k.t;
    p.qtl2_len = nlt.qtl2_len;
    if (p.itriad > 0 && p.qtl2_len > 0) {
      c.qtl2.resize(static_cast<size_t>(p.nverts) * static_cast<size_t>(p.qtl2_len));
      for (int32_t iv = 0; iv < p.nverts; ++iv) {
        nl_qtl2_point(tin, nlt, dep2[iv],
                      c.qtl2.data() + static_cast<size_t>(iv) * static_cast<size_t>(p.qtl2_len));
      }
    }
    c.af11 = std::move(nlt.af11);
    c.qtl1 = std::move(nlt.qtl1);
  }

  c.ws = make_unstruct_ws_layout(p);
  *out = std::move(c);
  return true;
}

bool load_unstruct_capsule_file(const std::string& path, UnstructCase* out, std::string* err) {
  Capsule cap;
  if (!cap.load(path, err)) return false;
  CapsuleSource src(cap);
  return load_unstruct_case(src, out, err);
}

// =====================================================================================================================
// Release scope of the hosted OPTG=5 slice (lane v24-unstruct-promo, SWAN_GPU v2.4.0; unstruct_case.h).
// The allowlist is exactly the option space of the pinned serial-oracle OPTG=5 decks (SWAN 41.51 bbd80445, 0 IEEE-754
// bit diffs CPU + CUDA): the official TU Delft Haringvliet mesh f32harin (GEN3 WESTH, DCTA triads, JONSWAP friction,
// Battjes-Janssen breaking, DIA) and its GEN3 KOMEN twin, the three synthetic m4_unstruct_* meshes (pure propagation,
// spherical KOMEN without whitecapping, Cartesian KOMEN full physics), and the v24 spherical / nonstationary decks
// (tests/unstruct/decks/v24_manifest.json). Every other combination keeps its gpu-implemented status.
// =====================================================================================================================
namespace {

bool unstruct_all_finite(const real* a, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i])) return false;
  }
  return true;
}

// Fortran INT(x) == k for a REAL x and k in {0, 1} (truncation toward zero, no float->int cast of an out-of-range
// or non-finite value; NaN compares false and is refused)
bool fortran_int_is(real x, int32_t k) {
  if (k == 0) return x > real(-1.0f) && x < real(1.0f);
  return x >= real(1.0f) && x < real(2.0f);  // k == 1 (the only other value the scope asks for)
}

}  // namespace

bool unstruct_release_scope(const UnstructCase& c, std::string* why) {
  auto no = [&](const std::string& w) {
    if (why) *why = "unstruct release scope (outside the promoted OPTG=5 scope, gpu-implemented): " + w;
    return false;
  };
  const UnstructParams& p = c.p;
  const UnstructScope& s = c.scope;
  auto missing = [](int32_t v) { return v == kUnsScopeMissing; };
  // ---- host / mode scalars (every one must be exported; a missing scalar is refused, never defaulted)
  if (missing(s.parll) || s.parll != 0) return no("PARLL != 0 (MPI; reference is serial SWAN 41.51)");
  if (missing(s.oned) || s.oned != 0) return no("ONED != 0");
  if (missing(s.nptst) || s.nptst != 0) return no("NPTST != 0 (test-point output)");
  if (missing(s.itest) || s.itest < 0 || s.itest > 1) return no("ITEST not in {0, 1} (or not exported)");
  if (missing(s.itrace) || s.itrace != 0) return no("ITRACE != 0 (or not exported)");
  if (missing(s.kreptx) || s.kreptx != 0) return no("KREPTX != 0 (or not exported)");
  if (missing(s.lsrfb) || s.lsrfb != 0) return no("LSRFB != 0 (surf beat, or not exported)");
  if (missing(s.numobs) || s.numobs != 0) return no("NUMOBS != 0 (obstacles on an unstructured mesh)");
  if (missing(s.idiffr) || s.idiffr != 0) return no("IDIFFR != 0 (diffraction on an unstructured mesh)");
  if (missing(s.lsetup) || s.lsetup != 0) return no("LSETUP != 0 (wave set-up)");
  if (missing(s.varwlv) || s.varwlv != 0) return no("VARWLV != 0 (variable water level field, or not exported)");
  if (!s.have_alpc || !(s.alpc == 0.0f)) return no("ALPC != 0 (or not exported)");
  if (!p.have_wavage || !(p.wavage == real(0.0f))) return no("WAVAGE != 0 (anti-GSE SwanGSECorr)");
  // the hosted front end always exports both (swghost.f90 PUT_CASE): a capsule without them is not a release capsule
  if (!s.have_yoffs) return no("YOFFS not exported");
  if (!s.have_cdcap) return no("CDCAP not exported");
  // ---- mode
  if (p.nstatc != 0 && p.nstatc != 1) return no("NSTATC not in {0, 1}");
  if (missing(s.nstatm) || s.nstatm != p.nstatc) return no("NSTATM != NSTATC (or not exported)");
  if (p.kspher != 0 && p.kspher != 1) return no("KSPHER not in {0, 1}");
  // ICOND at solve time (measured on the fixture capsules): 0 on every stationary deck and on the first step of a
  // nonstationary run (SWAN resets ICOND = 1 to 0 after SWINCO, swanmain.ftn:614-625); 4 on every later nonstationary
  // step (swanmain.ftn:775). INIT PAR (2), INIT ZERO (3) and a stationary HOTSTART (4: first guess off,
  // SwanCompUnstruc.ftn90:665) have no release deck; a second stationary COMPUTE aborts pristine SWAN 41.51 on an
  // unstructured mesh (SwanVertlist.f90:222 'nfront' already allocated), so it cannot be fixtured at all.
  if (!(p.icond == 0 || (p.nstatc == 1 && p.icond == 4))) {
    return no("ICOND not 0 (stationary / first step) or 4 with NSTATC = 1 (INIT PAR / INIT ZERO / stationary HOTSTART)");
  }
  if (p.dyndep != 0) return no("DYNDEP != 0 (dynamic depth)");
  if (p.icur != 0) return no("ICUR != 0 (ambient current)");
  if (p.iwccur != 0) return no("IWCCUR != 0");
  if (p.fulcir != 1) return no("FULCIR != 1 (directional sector)");
  // ---- numerics
  if (p.irefr != 1) return no("IREFR != 1 (refraction off)");
  if (p.itfre != 1) return no("ITFRE != 1 (frequency shift off)");
  if (p.brescl != 1) return no("BRESCL != 1 (rescaling off)");
  if (p.acupda != 1) return no("ACUPDA != 1");
  if (p.ladds != 0) return no("LADDS != 0 (dissipation output budgets)");
  if (p.offsrc != 0) return no("OFFSRC != 0 (OFF SOURCES)");
  if (p.pnums[29] != real(0.0f)) return no("PNUMS(30) != 0 (under-relaxation)");
  if (p.pnums[20] != real(1.0f)) return no("PNUMS(21) != 1 (stopping criterion other than SwanConvStopc)");
  if (!fortran_int_is(p.pnums[31], 1)) return no("INT(PNUMS(32)) != 1 (refraction formulation)");
  if (!fortran_int_is(p.pnums[28], 0) || !fortran_int_is(p.pnums[32], 0) || !fortran_int_is(p.pnums[34], 0)) {
    return no("INT(PNUMS(29|33|35)) != 0 (CAS/CAD limiter or frequency-dependent refraction factor)");
  }
  // input fields of the fixtured decks are constant: variable wind / friction fields have no release oracle deck
  if (p.varwi != 0) return no("VARWI != 0 (variable wind field)");
  if (p.varfr != 0) return no("VARFR != 0 (variable bottom friction)");
  // ---- source terms
  if (p.igen != 3) return no("IGEN != 3 (GEN1 / GEN2 / GEN4)");
  // (IWIND, IWCAP) pairs of the fixtured decks (measured on their capsules; SWAN sets IWIND only with a WIND command,
  // swanpre1.ftn:3044): (0,0) m4_unstruct_prop / m4_unstruct_coastal (GEN3 KOMEN + OFF WCAP without WIND); (0,7)
  // v24_uns_swell_westh (default GEN3 WESTH whitecapping, no wind); (3,1) GEN3 KOMEN with wind; (5,7) GEN3 WESTH with
  // wind. IWIND 1/2/4 (GEN1 / GEN2 / JANSSEN) and every other pairing have no release deck.
  {
    const int32_t w = p.iwind, k = p.iwcap;
    const bool pair_ok = (w == 0 && (k == 0 || k == 7)) || (w == 3 && k == 1) || (w == 5 && k == 7);
    if (w != 0 && w != 3 && w != 5) return no("IWIND not in {0, 3, 5} (GEN1 / GEN2 / JANSSEN wind input)");
    if (k != 0 && k != 1 && k != 7) return no("IWCAP not in {0, 1, 7}");
    if (!pair_ok) return no("(IWIND, IWCAP) not in {(0,0), (0,7), (3,1), (5,7)} (unfixtured wind/whitecapping pair)");
  }
  if (p.iwind != 0 && p.idrag != 1) return no("IDRAG != 1 (only the default Wu drag)");
  // SWIND0 linear growth (GEN3 ... AGROW, swancom1.ftn:7418)
  if (!(p.pwind[30] <= real(1.0e-20f))) return no("PWIND(31) > 1e-20 (SWIND0 linear wind growth, AGROW)");
  if (p.iquad != 0 && p.iquad != 2) return no("IQUAD not in {0, 2} (MDIA / XNL / other DIA variants)");
  if (p.iquad == 2 && (p.msc < 4 || !(p.ptriad[2] > real(0.0f)))) return no("IQUAD = 2 with MSC < 4 or PTRIAD(3) <= 0");
  if (p.itriad != 0 && p.itriad != 1 && p.itriad != 5) return no("ITRIAD not in {0, 1, 5}");
  if (p.itriad == 5 && p.tcoll == 0) return no("ITRIAD = 5 without TCOLL (non-collinear DCTA)");
  if (p.itriad != 0 && p.ibiph != 1) return no("IBIPH != 1 with triads on");
  // SWAN 41.51 runs SWBIPM whenever IBIPH = 3 (swancom1.ftn:1681), also with triads off (TRIAD BIPH DEWIT followed by
  // OFF TRIAD / OFF SOURCES), and IBIPH = 2 calls PEREXC: only IBIPH = 0 / 1 are fixtured (critic v23 A2.1)
  if (p.ibiph != 0 && p.ibiph != 1) return no("IBIPH not in {0, 1} (SWBIPM De Wit / Saprykina biphase arms)");
  if (p.isurf != 0 && p.isurf != 1) return no("ISURF not in {0, 1} (only Battjes-Janssen breaking)");
  // oracle quirk Q1 (FINDINGS S10/S15): with ISURF = 0 SWAN skips BRKPAR and FRABRE reads an unassigned KTETA, so QB is
  // undefined; the action limiter PHILIM branches on QB < PNUMS(28) whenever PNUMS(20) < 100 (swancom1.ftn:3791,
  // 7990; SwanCompUnstruc.ftn90 PHILIM call). Without breaking the limiter must be off (OFF QUAD switches it off).
  if (p.isurf == 0 && !(p.pnums[19] >= real(100.0f))) {
    return no("ISURF = 0 with the action limiter on (PNUMS(20) < 100): PHILIM reads the undefined QB (oracle quirk Q1)");
  }
  // ... and any QB output request with ISURF = 0 prints SWAN's undefined QB (s2_session.cpp OUTREQ.QB rule)
  if (missing(s.outreq_qb) || (p.isurf == 0 && s.outreq_qb != 0)) {
    return no("QB output requested with ISURF = 0 (oracle quirk Q1), or OUTREQ.QB not exported");
  }
  if (p.ifrsrf != 0) return no("IFRSRF != 0");
  if (p.idisrf != 0) return no("IDISRF != 0");
  if (p.isurf == 1 && !(p.psurf[1] > real(0.0f))) return no("ISURF = 1 with PSURF(2) <= 0 (breaker index)");
  if (p.ibot < 0 || p.ibot > 3) return no("IBOT not in {0, 1, 2, 3}");
  if (p.imud != 0) return no("IMUD != 0 (mud)");
  return unstruct_release_state_scope(c, c.init_compda.data(), c.init_compda.size(), c.init_ac2.data(),
                                      c.init_ac2.size(), c.init_ac1.data(), c.init_ac1.size(), why);
}

// The state part of the release scope: the COMPDA / AC2 a solve starts from. OPTG=5 has NO permanent-dry slot 1
// (MCGRD == NVERTS, every vertex is a real mesh vertex; gate.cpp skips SLOT1.ZERO for OPTG = 5), so the structured
// DEP2(1) <= DEPMIN rule of s2_release_state_scope does not apply; the wet-vertex count replaces it.
bool unstruct_release_state_scope(const UnstructCase& c, const real* compda, size_t ncompda, const real* ac2,
                                  size_t nac2, const real* ac1, size_t nac1, std::string* why) {
  auto no = [&](const std::string& w) {
    if (why) *why = "unstruct release scope (outside the promoted OPTG=5 scope, gpu-implemented): " + w;
    return false;
  };
  const UnstructParams& p = c.p;
  if (p.nverts < 3 || p.mcmvar < 1 || p.nb < 1) return no("invalid NVERTS / MCMVAR / MDC*MSC");
  const size_t nv = static_cast<size_t>(p.nverts);
  if (!compda || ncompda != nv * static_cast<size_t>(p.mcmvar)) return no("COMPDA extent differs from NVERTS * MCMVAR");
  if (!ac2 || nac2 != nv * static_cast<size_t>(p.nb)) return no("AC2 extent differs from MDC * MSC * NVERTS");
  auto col = [&](int32_t j0) -> const real* {
    return (j0 >= 0 && j0 < p.mcmvar) ? compda + static_cast<size_t>(j0) * nv : nullptr;
  };
  const real* dep2 = col(p.jdp2);
  if (!dep2) return no("JDP2 outside COMPDA");
  if (!unstruct_all_finite(dep2, nv)) return no("non-finite COMPDA(:,JDP2)");
  size_t wet = 0;
  for (size_t k = 0; k < nv; ++k) wet += (dep2[k] > p.depmin) ? 1u : 0u;
  // SwanConvStopc divides by the wet count: an all-dry mesh has an undefined accuracy ratio (no release deck)
  if (wet == 0) return no("no wet vertex (the accuracy ratio of SwanConvStopc is undefined)");
  if (!unstruct_all_finite(ac2, nac2)) return no("non-finite AC2 (initial / boundary action density)");
  // AC1 = action density of the previous time level: SwanTranspX reads it at every wet vertex of a nonstationary step
  // with ITERMX > 1 (SwanTranspAc.ftn90:72,129; unstruct_geom.h unstruct_transp_x), critic v24 A1
  if (p.nstatc == 1 && p.itermx > 1) {
    if (!ac1 || nac1 != nac2) return no("AC1 extent differs from MDC * MSC * NVERTS (NSTATC = 1, ITERMX > 1)");
    if (!unstruct_all_finite(ac1, nac1)) return no("non-finite AC1 (previous time level, NSTATC = 1, ITERMX > 1)");
  }
  if (p.isurf == 1) {
    const real* qb = col(p.jqb);
    if (!qb) return no("JQB outside COMPDA");
    if (!unstruct_all_finite(qb, nv)) return no("non-finite COMPDA(:,JQB)");
  }
  const UnstructScope& s = c.scope;
  const struct {
    int32_t j1;
    const char* name;
  } fields[] = {{s.jfrc2, "JFRC2"}, {s.jwx2, "JWX2"}, {s.jwy2, "JWY2"}, {s.jwlv2, "JWLV2"}};
  for (const auto& f : fields) {
    if (f.j1 == kUnsScopeMissing) return no(std::string(f.name) + " not exported");
    if (f.j1 <= 1) continue;  // not allocated (column 1 is SWAN's alias of every unrequested column, FINDINGS S6)
    const real* a = col(f.j1 - 1);
    if (!a) return no(std::string(f.name) + " outside COMPDA");
    if (!unstruct_all_finite(a, nv)) return no(std::string("non-finite COMPDA(:,") + f.name + ")");
  }
  return true;
}

bool unstruct_release_admissible(const EntrySource& src, UnstructCase* out, std::string* why) {
  UnstructCase c;
  if (!load_unstruct_case(src, &c, why)) return false;
  if (!unstruct_release_scope(c, why)) return false;
  if (out) *out = std::move(c);
  return true;
}

UnstructState make_initial_state(const UnstructCase& c) {
  UnstructState s;
  s.ac2 = c.init_ac2;
  s.compda = c.init_compda;
  return s;
}

bool read_unstruct_hotfile_ac2(const std::string& hot_path, int32_t expect_nverts, int32_t expect_mdc,
                               int32_t expect_msc, std::vector<real>* ac2_out, std::string* err) {
  auto fail = [&](const std::string& m) {
    if (err) *err = "hotfile: " + m;
    return false;
  };
  std::FILE* f = std::fopen(hot_path.c_str(), "rb");
  if (!f) return fail("cannot open " + hot_path);

  auto read_rec = [&](std::vector<uint8_t>* buf) -> bool {
    uint32_t len1 = 0, len2 = 0;
    if (std::fread(&len1, 4, 1, f) != 1) return false;
    buf->resize(len1);
    if (len1 > 0 && std::fread(buf->data(), 1, len1, f) != len1) return false;
    if (std::fread(&len2, 4, 1, f) != 1 || len1 != len2) return false;
    return true;
  };

  std::vector<uint8_t> rec;
  if (!read_rec(&rec)) { std::fclose(f); return fail("missing VERTXT"); }
  if (!read_rec(&rec)) { std::fclose(f); return fail("missing PROJ"); }
  if (!read_rec(&rec) || rec.size() != 4) { std::fclose(f); return fail("missing NSTATM"); }
  int32_t nstatm = 0;
  std::memcpy(&nstatm, rec.data(), 4);
  if (nstatm == 1) {
    if (!read_rec(&rec)) { std::fclose(f); return fail("missing ITMOPT"); }
  }
  if (!read_rec(&rec) || rec.size() != 4) { std::fclose(f); return fail("missing OPTG"); }
  int32_t optg = 0;
  std::memcpy(&optg, rec.data(), 4);
  if (optg != 5) { std::fclose(f); return fail("OPTG != 5 in hotfile"); }
  if (!read_rec(&rec) || rec.size() != 4) { std::fclose(f); return fail("missing nverts"); }
  int32_t nv = 0;
  std::memcpy(&nv, rec.data(), 4);
  if (nv != expect_nverts) { std::fclose(f); return fail("nverts mismatch"); }
  for (int32_t k = 0; k < nv; ++k) {
    if (!read_rec(&rec)) { std::fclose(f); return fail("truncated vertex coords"); }
  }
  if (!read_rec(&rec) || rec.size() != 4) { std::fclose(f); return fail("missing MSC"); }
  int32_t msc = 0;
  std::memcpy(&msc, rec.data(), 4);
  if (msc != expect_msc) { std::fclose(f); return fail("MSC mismatch"); }
  for (int32_t is = 0; is < msc; ++is) {
    if (!read_rec(&rec)) { std::fclose(f); return fail("truncated SPCSIG"); }
  }
  if (!read_rec(&rec) || rec.size() != 4) { std::fclose(f); return fail("missing MDC"); }
  int32_t mdc = 0;
  std::memcpy(&mdc, rec.data(), 4);
  if (mdc != expect_mdc) { std::fclose(f); return fail("MDC mismatch"); }
  for (int32_t id = 0; id < mdc; ++id) {
    if (!read_rec(&rec)) { std::fclose(f); return fail("truncated SPCDIR"); }
  }
  if (nstatm == 1) {
    if (!read_rec(&rec)) { std::fclose(f); return fail("missing CHTIME"); }
  }
  const size_t nb = static_cast<size_t>(mdc) * static_cast<size_t>(msc);
  ac2_out->resize(static_cast<size_t>(nv) * nb);
  for (int32_t k = 0; k < nv; ++k) {
    if (!read_rec(&rec) || rec.size() != nb * sizeof(float)) {
      std::fclose(f);
      return fail("truncated AC2 record at vertex " + std::to_string(k));
    }
    std::memcpy(ac2_out->data() + static_cast<size_t>(k) * nb, rec.data(), nb * sizeof(float));
  }
  std::fclose(f);
  return true;
}

}  // namespace unstruct
}  // namespace swg
