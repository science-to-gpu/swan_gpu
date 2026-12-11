#include "point/tcase.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <string>

#include "abi/swg.h"
#include "point/tpoint.h"
#include "sched/dag.h"

namespace swg {

const void* CapsuleSource::find(const std::string& name, EntryMeta* meta) const {
  const Entry* e = c_.find(name);
  if (!e) return nullptr;
  if (meta) *meta = e->meta;
  return e->data;
}

void CapsuleSource::list_names(std::vector<std::string>* names) const {
  names->reserve(c_.entries().size());
  for (const Entry& e : c_.entries()) names->push_back(e.meta.name);
}

namespace {

struct Reader {
  const EntrySource& src;
  std::string* err;
  bool ok = true;

  bool fail(const std::string& m) {
    if (ok && err) *err = "transport input: " + m;
    ok = false;
    return false;
  }
  // integer or logical scalar
  bool geti(const char* name, int32_t* v, bool required = true) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p || !entry_extent(m, &count, &bytes, nullptr) || count != 1 || (m.dtype != SWG_I32 && m.dtype != SWG_LOGICAL)) {
      if (required) fail(std::string("missing integer ") + name);
      return false;
    }
    std::memcpy(v, p, 4);
    return true;
  }
  bool getf(const char* name, float* v, bool required = true) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p) {
      if (required) fail(std::string("missing real ") + name);
      return false;
    }
    if (!entry_extent(m, &count, &bytes, nullptr) || count != 1 || m.dtype != SWG_F32) {
      fail(std::string("malformed real ") + name);
      return false;
    }
    std::memcpy(v, p, 4);
    if (!std::isfinite(*v)) {
      fail(std::string("non-finite real ") + name);
      return false;
    }
    return true;
  }
  bool getd(const char* name, double* v, bool required = true) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    uint64_t count = 0, bytes = 0;
    if (!p) {
      if (required) fail(std::string("missing double ") + name);
      return false;
    }
    if (!entry_extent(m, &count, &bytes, nullptr) || count != 1 || m.dtype != SWG_F64) {
      fail(std::string("malformed double ") + name);
      return false;
    }
    std::memcpy(v, p, 8);
    if (!std::isfinite(*v)) {
      fail(std::string("non-finite double ") + name);
      return false;
    }
    return true;
  }
  // array of this element kind with exactly this rank, these ordered extents and lower bounds 1
  // (ADR-0002 row 5: an element count alone lets transposed axes pass)
  const void* shaped(const char* name, int32_t dtype, std::initializer_list<int64_t> ext, bool required = true) {
    EntryMeta m;
    const void* p = src.find(name, &m);
    if (!p) {
      if (required) fail(std::string("missing array ") + name);
      return nullptr;
    }
    bool good = m.dtype == dtype && m.rank == static_cast<int32_t>(ext.size()) && m.rank <= kMaxRank;
    std::string want, got;
    int32_t i = 0;
    for (int64_t e : ext) {
      want += (i ? "," : "") + std::to_string(e);
      if (good) good = m.shape[i] == e && m.lbound[i] == 1;
      ++i;
    }
    if (good) return p;
    for (int32_t d = 0; d < m.rank && d < kMaxRank; ++d) got += (d ? "," : "") + std::to_string(m.lbound[d]) + ":" + std::to_string(m.lbound[d] + m.shape[d] - 1);
    fail(std::string("array ") + name + " has kind " + std::to_string(m.dtype) + " rank " + std::to_string(m.rank) + " bounds (" + got + "), expected kind " +
         std::to_string(dtype) + " extents (" + want + ") with lower bounds 1");
    return nullptr;
  }
};

// gfortran MIN(a, x) for reals: x if x < a, else a
inline float fmin_f(float a, float x) { return x < a ? x : a; }

// COMPDA columns the slice reads or owns (one TInput member each, same order as kFixedColMember)
const char* const kFixedCols[] = {"JDP1", "JDP2", "JHS", "JUBOT", "JPBOT", "JQB", "JURSEL", "JBIPH", "JDHS", "JDTM"};
// SWAN 41.51 swancom1.ftn:1496-1521 SWCOMP: columns zeroed for every point at the start of each iteration
const char* const kZeroCols[] = {"JDISS", "JLEAK", "JDSXB", "JDSXS", "JDSXW", "JDSXM", "JDSXV", "JDSXI", "JDSXT", "JDSXL", "JGENR", "JGSXW",
                                 "JREDS", "JRSXQ", "JRSXT", "JRSXB", "JRSXC", "JTRAN", "JTSXG", "JTSXT", "JTSXS", "JRADS", "JQB"};
// declared sizes of SWAN 41.51: PNUMS(MNUMS), MNUMS = 40 (swmod1.ftn:1790); PWTAIL(10) (swmod1.ftn:2139)
constexpr int64_t kMNUMS = 40, kMWTAIL = 10;

int64_t first_nonfinite_f32(const float* a, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    uint32_t u;
    std::memcpy(&u, &a[i], 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return i;
  }
  return -1;
}

int64_t first_nonfinite_f64(const double* a, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    uint64_t u;
    std::memcpy(&u, &a[i], 8);
    if ((u & 0x7ff0000000000000ull) == 0x7ff0000000000000ull) return i;
  }
  return -1;
}

// O(1) check of all scalar and option-vector floats/doubles in TInput (third- & fourth-pass critic E).
// Checks ALL 40 PNUMS entries and ALL 10 PWTAIL entries so no declared option float can carry NaN/Inf.
bool check_scalars_finite(const TInput& in, std::string* err) {
  auto bad = [&](const std::string& m) {
    if (err) *err = m;
    return false;
  };
  if (!std::isfinite(in.depmin)) return bad("non-finite DEPMIN");
  if (!std::isfinite(in.ddir)) return bad("non-finite DDIR");
  if (!std::isfinite(in.frintf)) return bad("non-finite FRINTF");
  if (!std::isfinite(in.grav)) return bad("non-finite GRAV");
  if (!std::isfinite(in.pi)) return bad("non-finite PI");
  if (in.have_rdtim && !std::isfinite(in.rdtim)) return bad("non-finite RDTIM");
  if (in.have_dt && !std::isfinite(in.dt)) return bad("non-finite DT");
  if (in.have_timco && !std::isfinite(in.timco)) return bad("non-finite TIMCO");
  if (in.pnums.size() < static_cast<size_t>(kMNUMS)) return bad("PNUMS shorter than MNUMS");
  if (const int64_t idx = first_nonfinite_f32(in.pnums.data(), static_cast<int64_t>(in.pnums.size())); idx >= 0)
    return bad("non-finite PNUMS(" + std::to_string(idx + 1) + ")");
  if (in.pwtail.size() < static_cast<size_t>(kMWTAIL)) return bad("PWTAIL shorter than 10");
  if (const int64_t idx = first_nonfinite_f32(in.pwtail.data(), static_cast<int64_t>(in.pwtail.size())); idx >= 0)
    return bad("non-finite PWTAIL(" + std::to_string(idx + 1) + ")");
  return true;
}

// Finite check of the borrowed arrays the tables are built from: spectral axes, grid coordinates, COMPDA
// (well under 1 MB on the lane's decks). Called by load_tinput (the tables may be built from a loaded input)
// and again by every transport_admissible on the arrays as they are then.
bool check_table_arrays_finite(const TInput& in, std::string* err) {
  auto bad = [&](const std::string& m) {
    if (err) *err = m;
    return false;
  };
  if (!in.spcsig || first_nonfinite_f32(in.spcsig, in.msc) >= 0) return bad("non-finite SPCSIG");
  if (in.sigpow && first_nonfinite_f32(in.sigpow, static_cast<int64_t>(6) * in.msc) >= 0) return bad("non-finite SIGPOW");
  if (!in.spcdir || first_nonfinite_f32(in.spcdir, static_cast<int64_t>(6) * in.mdc) >= 0) return bad("non-finite SPCDIR");
  const int64_t npt = static_cast<int64_t>(in.mxc) * in.myc;
  if (!in.xcgrid || first_nonfinite_f32(in.xcgrid, npt) >= 0) return bad("non-finite XCGRID");
  if (!in.ycgrid || first_nonfinite_f32(in.ycgrid, npt) >= 0) return bad("non-finite YCGRID");
  if (!in.compda) return bad("missing COMPDA");
  // validate all COMPDA columns except JQB when ISURF = 0 (undefined in the oracle: quirk Q1)
  for (int32_t j = 1; j <= in.mcmvar; ++j) {
    if (j == in.jqb && in.isurf == 0) continue;
    if (first_nonfinite_f32(in.col(j), in.mcgrd) >= 0)
      return bad("non-finite COMPDA(:," + std::to_string(j) + ")");
  }
  return true;
}

// Finite check of the borrowed state AC2 (and AC1 when allocated): the large scan (47.6 MB for nonstationary
// Haringvliet). Only transport_admissible calls it, at EVERY admission and on the current contents — no flag,
// no cache (fifth-pass critic E) — so the hosted load + admit reads the state once.
bool check_state_finite(const TInput& in, std::string* err) {
  auto bad = [&](const std::string& m) {
    if (err) *err = m;
    return false;
  };
  const int64_t nstate = static_cast<int64_t>(in.mcgrd) * in.nbins();
  if (!in.ac2 || first_nonfinite_f32(in.ac2, nstate) >= 0) return bad("non-finite AC2");
  if (in.ac1 && first_nonfinite_f32(in.ac1, nstate) >= 0) return bad("non-finite AC1");
  return true;
}

// Validate every remaining declared FP32/FP64 scalar or array entry in EntrySource (e.g. DX, DY, FRINTH,
// SLOW, SHIG, RHO, U10, WDIC, ALPC, XPC, YPC, XCLEN, YCLEN, DNORTH, REARTH, PWIND, PWCAP, PBOT, PSURF,
// PTRIAD, PQUAD, PSETUP, PDIFFR, etc.); the entries TInput holds or borrows have their own checks above
// (fourth-pass critic E).
bool check_declared_entries_finite(const EntrySource& src, std::string* err) {
  std::vector<std::string> names;
  src.list_names(&names);
  for (const std::string& name : names) {
    if (name == "AC2" || name == "AC1" || name == "COMPDA" || name == "XCGRID" || name == "YCGRID" ||
        name == "SPCSIG" || name == "SPCDIR" || name == "SIGPOW" || name == "PNUMS" || name == "PWTAIL" ||
        name == "DEPMIN" || name == "DDIR" || name == "FRINTF" || name == "GRAV" || name == "PI" ||
        name == "RDTIM" || name == "DT" || name == "TIMCO")
      continue;
    EntryMeta m;
    const void* p = src.find(name, &m);
    if (!p || (m.dtype != SWG_F32 && m.dtype != SWG_F64)) continue;
    uint64_t count = 0, bytes = 0;
    if (!entry_extent(m, &count, &bytes, nullptr)) {
      if (err) *err = "malformed entry " + name;
      return false;
    }
    if (count == 0) continue;
    if (m.dtype == SWG_F32) {
      const int64_t idx = first_nonfinite_f32(static_cast<const float*>(p), static_cast<int64_t>(count));
      if (idx >= 0) {
        if (err) *err = "non-finite " + name + (m.rank > 0 ? "(" + std::to_string(idx + 1) + ")" : std::string());
        return false;
      }
    } else {
      const int64_t idx = first_nonfinite_f64(static_cast<const double*>(p), static_cast<int64_t>(count));
      if (idx >= 0) {
        if (err) *err = "non-finite " + name + (m.rank > 0 ? "(" + std::to_string(idx + 1) + ")" : std::string());
        return false;
      }
    }
  }
  return true;
}

}  // namespace

const std::vector<const char*>& transport_state_map_names() {
  static const std::vector<const char*> names = [] {
    std::vector<const char*> v = {"MDC", "MSC", "MCGRD", "MCMVAR"};
    for (const char* n : kFixedCols) v.push_back(n);
    for (const char* n : kZeroCols)
      if (std::string(n) != "JQB") v.push_back(n);  // JQB is in both lists
    return v;
  }();
  return names;
}

bool load_tinput(const EntrySource& src, TInput* out, std::string* err) {
  TInput in;
  Reader r{src, err};
  r.geti("OPTG", &in.optg);
  r.geti("MXC", &in.mxc);
  r.geti("MYC", &in.myc);
  r.geti("MCGRD", &in.mcgrd);
  r.geti("MDC", &in.mdc);
  r.geti("MSC", &in.msc);
  r.geti("MCMVAR", &in.mcmvar);
  if (!r.ok) return false;
  if (in.optg == 5) return r.fail("unstructured grid");
  if (in.mxc < 1 || in.myc < 1 || in.mcgrd < 1 || in.mdc < 1 || in.msc < 1 || in.mcmvar < 1) return r.fail("bad dimensions");

  struct IntOpt {
    const char* name;
    int32_t* v;
    bool required;
  };
  const IntOpt opts[] = {
      {"ONED", &in.oned, true},     {"KREPTX", &in.kreptx, true}, {"KSPHER", &in.kspher, true}, {"PARLL", &in.parll, true},
      {"NPROC", &in.nproc, true},   {"PROPSC", &in.propsc, true}, {"PROPFL", &in.propfl, false}, {"NSTATC", &in.nstatc, true},
      {"ITERMX", &in.itermx, true}, {"ICOND", &in.icond, true},   {"IGEN", &in.igen, true},     {"IWIND", &in.iwind, true},
      {"IWCAP", &in.iwcap, true},   {"IQUAD", &in.iquad, true},   {"ITRIAD", &in.itriad, true}, {"IBOT", &in.ibot, true},
      {"ISURF", &in.isurf, true},   {"ICUR", &in.icur, true},     {"LSETUP", &in.lsetup, true}, {"IDIFFR", &in.idiffr, true},
      {"NUMOBS", &in.numobs, true}, {"IVEG", &in.iveg, true},     {"IMUD", &in.imud, true},     {"IICE", &in.iice, true},
      {"ITURBV", &in.iturbv, true}, {"IBRAG", &in.ibrag, true},   {"IQCM", &in.iqcm, true},     {"LSRFB", &in.lsrfb, true},
      {"IREFR", &in.irefr, true},   {"ITFRE", &in.itfre, true},   {"DYNDEP", &in.dyndep, true}, {"ACUPDA", &in.acupda, true},
      {"BRESCL", &in.brescl, true}, {"LADDS", &in.ladds, true},   {"FULCIR", &in.fulcir, true}, {"CSETUP", &in.csetup, true},
      {"NPTST", &in.nptst, true},   {"ITEST", &in.itest, true},   {"IT", &in.it, true},         {"MTC", &in.mtc, true},
      {"OUTREQ.QB", &in.out_qb, false},
      {"IBIPH", &in.ibiph, false},  {"ITRACE", &in.itrace, false},
  };
  for (const IntOpt& o : opts) r.geti(o.name, o.v, o.required);
  {
    int32_t* const member[] = {&in.jdp1, &in.jdp2, &in.jhs, &in.jubot, &in.jpbot, &in.jqb, &in.jursel, &in.jbiph, &in.jdhs, &in.jdtm};
    static_assert(sizeof member / sizeof member[0] == sizeof kFixedCols / sizeof kFixedCols[0], "one member per fixed column");
    for (size_t i = 0; i < sizeof member / sizeof member[0]; ++i) r.geti(kFixedCols[i], member[i]);
  }
  r.getf("DEPMIN", &in.depmin);
  r.getf("DDIR", &in.ddir);
  r.getf("FRINTF", &in.frintf);
  r.getf("GRAV", &in.grav);
  r.getf("PI", &in.pi);
  // optional declared F32 scalars from host PUT_CASE (fourth-pass critic E): if present, must be finite
  for (const char* sn : {"DX", "DY", "FRINTH", "SLOW", "SHIG", "RHO", "U10", "WDIC", "ALPC", "XPC", "YPC", "XCLEN", "YCLEN", "DNORTH", "REARTH"}) {
    float tmp = 0.f;
    r.getf(sn, &tmp, false);
  }
  in.have_rdtim = r.getd("RDTIM", &in.rdtim, false);
  in.have_dt = r.getd("DT", &in.dt, false);
  in.have_timco = r.getd("TIMCO", &in.timco, false);
  if (!r.ok) return false;

  for (int32_t j : {in.jdp1, in.jdp2, in.jhs, in.jubot, in.jpbot, in.jqb, in.jursel, in.jbiph, in.jdhs, in.jdtm})
    if (j < 1 || j > in.mcmvar) return r.fail("COMPDA column index outside 1..MCMVAR");
  // SWAN 41.51 swancom1.ftn:1496-1521 SWCOMP: columns zeroed for every point at the start of each iteration
  for (const char* name : kZeroCols) {
    int32_t j = 0;
    if (!r.geti(name, &j)) return false;
    if (j < 1 || j > in.mcmvar) return r.fail(std::string("column ") + name + " outside 1..MCMVAR");
    bool seen = false;
    for (int32_t z : in.zero_cols) seen = seen || z == j;
    if (!seen) in.zero_cols.push_back(j);
  }

  const int64_t npt = static_cast<int64_t>(in.mxc) * in.myc;
  // physical shapes as the host declares them (host/src/swghost.f90 PUT_CASE / PUT_STATE): KGRPNT(MXC,MYC),
  // XCGRID/YCGRID(MXC,MYC), SPCSIG(MSC), SPCDIR(MDC,6), SIGPOW(MSC,6), COMPDA(MCGRD,MCMVAR), AC2/AC1(MDC,MSC,MCGRD)
  in.kgrpnt = static_cast<const int32_t*>(r.shaped("KGRPNT", SWG_I32, {in.mxc, in.myc}));
  in.xcgrid = static_cast<const float*>(r.shaped("XCGRID", SWG_F32, {in.mxc, in.myc}));
  in.ycgrid = static_cast<const float*>(r.shaped("YCGRID", SWG_F32, {in.mxc, in.myc}));
  in.spcsig = static_cast<const float*>(r.shaped("SPCSIG", SWG_F32, {in.msc}));
  in.spcdir = static_cast<const float*>(r.shaped("SPCDIR", SWG_F32, {in.mdc, 6}));
  in.sigpow = static_cast<const float*>(r.shaped("SIGPOW", SWG_F32, {in.msc, 6}, false));
  in.compda = static_cast<const float*>(r.shaped("COMPDA", SWG_F32, {in.mcgrd, in.mcmvar}));
  in.ac2 = static_cast<const float*>(r.shaped("AC2", SWG_F32, {in.mdc, in.msc, in.mcgrd}));
  {
    // AC1 is unallocated-sized (0,0,0) in a stationary run; with NSTATC = 1 it must have the shape of AC2
    EntryMeta m;
    const void* ac1 = src.find("AC1", &m);
    uint64_t n1 = 0, b1 = 0;
    if (ac1 && entry_extent(m, &n1, &b1, nullptr) && n1 != 0)
      in.ac1 = static_cast<const float*>(r.shaped("AC1", SWG_F32, {in.mdc, in.msc, in.mcgrd}));
  }
  if (r.geti("NBGRPT", &in.nbgrpt, false)) {
    if (in.nbgrpt < 0) return r.fail("NBGRPT < 0");
    if (in.nbgrpt == 0) {
      in.have_bgridp = true;
    } else {
      in.bgridp = static_cast<const int32_t*>(r.shaped("BGRIDP", SWG_I32, {static_cast<int64_t>(in.nbgrpt) * 6}, false));
      in.have_bgridp = in.bgridp != nullptr;
    }
  }
  // the option vectors with their declared shapes — kind, rank 1, extent, lower bound 1 (an element count
  // alone would let a reshaped or shifted array pass; second-pass critic, finding E)
  const float* pn = static_cast<const float*>(r.shaped("PNUMS", SWG_F32, {kMNUMS}));
  const float* pw = static_cast<const float*>(r.shaped("PWTAIL", SWG_F32, {kMWTAIL}));
  if (!r.ok) return false;
  in.pnums.assign(pn, pn + kMNUMS);
  in.pwtail.assign(pw, pw + kMWTAIL);
  for (int64_t i = 0; i < npt; ++i)
    if (in.kgrpnt[i] < 1 || in.kgrpnt[i] > in.mcgrd) return r.fail("KGRPNT value outside 1..MCGRD");

  int32_t nsweep = 0;
  r.geti("SWEEP.COUNT", &nsweep);
  if (!r.ok || nsweep != 4) return r.fail("expected 4 structured sweeps");
  const int32_t* f[7];
  const char* names[7] = {"SWEEP.IX1", "SWEEP.IX2", "SWEEP.IY1", "SWEEP.IY2", "SWEEP.KSX", "SWEEP.KSY", "SWEEP.IYSTEP"};
  for (int i = 0; i < 7; ++i) f[i] = static_cast<const int32_t*>(r.shaped(names[i], SWG_I32, {4}));
  if (!r.ok) return false;
  in.grid.mxc = in.mxc;
  in.grid.myc = in.myc;
  in.grid.mcgrd = in.mcgrd;
  in.grid.repeating_x = in.kreptx > 0;
  in.grid.oned = in.oned != 0;
  in.grid.kgrpnt = in.kgrpnt;
  for (int s = 0; s < 4; ++s) {
    sched::SweepBounds b;
    b.ix1 = f[0][s];
    b.ix2 = f[1][s];
    b.iy1 = f[2][s];
    b.iy2 = f[3][s];
    b.ksx = f[4][s];
    b.ksy = f[5][s];
    b.iystep = f[6][s];
    // the host's loop bounds must be the serial ones (independent derivation in src/sched)
    const sched::SweepBounds ref = sched::serial_sweep_bounds(in.mxc, in.myc, in.grid.repeating_x, in.grid.oned, s + 1);
    if (b.ix1 != ref.ix1 || b.ix2 != ref.ix2 || b.iy1 != ref.iy1 || b.iy2 != ref.iy2 || b.ksx != ref.ksx || b.ksy != ref.ksy ||
        b.iystep != ref.iystep)
      return r.fail("sweep bounds differ from the serial derivation");
    in.sweep[s] = b;
  }
  {
    std::string ferr;
    if (!check_scalars_finite(in, &ferr)) return r.fail(ferr);
    if (!check_table_arrays_finite(in, &ferr)) return r.fail(ferr);
    if (!check_declared_entries_finite(src, &ferr)) return r.fail(ferr);
    // AC2/AC1: validated by transport_admissible at admission (tcase.h)
  }
  *out = in;
  return true;
}

bool transport_admissible(const TInput& in, std::string* why) {
  auto no = [&](const std::string& m) {
    if (why) *why = "transport slice: " + m;
    return false;
  };
  {
    std::string ferr;
    // always, on the arrays this input borrows now (fifth-pass critic E: nothing checked earlier counts)
    if (!check_scalars_finite(in, &ferr)) return no(ferr);
    if (!check_table_arrays_finite(in, &ferr)) return no(ferr);
    if (!check_state_finite(in, &ferr)) return no(ferr);
  }
  auto P = [&](int n) { return in.pnums[static_cast<size_t>(n - 1)]; };  // PNUMS(n)
  if (in.optg != 1) return no("grid is not regular (OPTG /= 1)");
  if (in.oned || in.kreptx > 0 || in.kspher > 0) return no("1D, repeating or spherical grid");
  if (in.parll || in.nproc != 1) return no("distributed host");
  if (in.propsc != 1 && in.propsc != 2) return no("propagation scheme is not BSBT or SORDUP");
  if (in.propfl != 0) return no("PROPFL /= 0 (flux-limited direction scheme) or not exported by the host");
  if (in.nstatc != 0 && in.nstatc != 1) return no("NSTATC");
  if (in.nstatc == 1) {
    if (in.propsc != 1) return no("nonstationary run with a scheme other than BSBT");
    if (in.itermx <= 1 || !in.ac1) return no("nonstationary run with ITERMX = 1 (ACOLD = AC2 branch has no fixture)");
    if (!in.have_rdtim) return no("RDTIM not exported by the host");
  } else {
    if (in.icond == 4) return no("stationary solve without the first-guess predictor (ICOND = 4 has no fixture)");
  }
  if (in.igen != 3) return no("IGEN /= 3");
  if (in.iwind || in.iwcap || in.iquad || in.itriad || in.ibot || in.isurf) return no("a source term is active");
  // SWAN 41.51 swancom1.ftn:1681: IF (IBIPH.EQ.3) CALL SWBIPM — independent of ITRIAD. 1 and 2 are read
  // only under ITRIAD > 0 or ISURF = 7 (swancom1.ftn:5899-5925). Not exported = not admitted.
  if (in.ibiph < 0 || in.ibiph == 3) return no("biphase model IBIPH = 3 (SWBIPM runs without triads) or IBIPH not exported by the host");
  if (in.icur || in.lsetup || in.idiffr || in.numobs || in.iveg || in.imud || in.iice || in.iturbv || in.ibrag || in.iqcm || in.lsrfb)
    return no("currents, set-up, diffraction, obstacles or another physics option is active");
  if (in.irefr != 1 || in.itfre != 1) return no("IREFR /= 1 or ITFRE /= 1");
  if (in.dyndep) return no("time-dependent depth (DYNDEP)");
  if (!in.acupda) return no("ACUPDA is off");
  if (!in.brescl) return no("BRESCL is off (path without RESCALE has no fixture)");
  if (in.ladds) return no("LADDS: an output quantity needs ADDDIS");
  if (!in.csetup) return no("CSETUP is false");
  if (in.nptst != 0) return no("test points requested");
  // ocpmix.ftn STRACE: with ITRACE > 0 every solver routine prints its first ITRACE entries and counts
  // them in a saved IENT; the device path enters none of them
  if (in.itrace != 0) return no("subroutine trace is on (ITRACE /= 0) or ITRACE not exported by the host");
  if (in.itest != 1) return no("ITEST /= 1 (only TEST 1,0 is covered by the output-identity fixtures)");
  if (in.ddir <= 0.f || in.frintf <= 0.f || in.grav <= 0.f) return no("non-positive DDIR, FRINTF or GRAV");
  if (!(P(20) >= 100.f)) return no("action limiter is active (PNUMS(20) < 100)");
  if (P(21) != 1.f) return no("stopping criterion is not SWSTPC (PNUMS(21) /= 1)");
  if (P(30) != 0.f) return no("under-relaxation (PNUMS(30) /= 0)");
  // Fortran INT(x) == 1 / INT(x) == 0 without UB from float->int cast on large finite values
  if (!(P(32) >= 1.f && P(32) < 2.f)) return no("refraction formulation PNUMS(32) /= 1");
  if (!(P(29) > -1.f && P(29) < 1.f) || !(P(33) > -1.f && P(33) < 1.f) || !(P(35) > -1.f && P(35) < 1.f))
    return no("a CAS/CAD limiter or frequency-dependent refraction factor is active");
  if (in.out_qb != 0) return no("an output request reads QB with ISURF = 0 (oracle quirk Q1), or the host did not report the requests");
  // the per-iteration zero list must not hit a column the solve reads or owns (JDP*, JHS, JUBOT)
  for (int32_t z : in.zero_cols)
    if (z == in.jdp1 || z == in.jdp2 || z == in.jhs || z == in.jubot || z == in.jursel || z == in.jbiph || z == in.jdhs || z == in.jdtm)
      return no("unexpected COMPDA column aliasing");
  for (int32_t j : {in.jdp1, in.jdp2, in.jhs, in.jubot, in.jursel, in.jbiph, in.jdhs, in.jdtm, in.jqb})
    if (j == 1) return no("a fixed COMPDA column aliases column 1");
  {
    const int32_t fixed[] = {in.jdp1, in.jdp2, in.jhs, in.jubot, in.jursel, in.jbiph, in.jdhs, in.jdtm, in.jqb};
    for (size_t i = 0; i < sizeof fixed / sizeof fixed[0]; ++i)
      for (size_t j = i + 1; j < sizeof fixed / sizeof fixed[0]; ++j)
        if (fixed[i] == fixed[j]) return no("two fixed COMPDA columns share one index");
    for (int32_t j : fixed)
      if (j == in.jpbot) return no("JPBOT aliases a fixed COMPDA column");
  }
  if (in.itermx < 1) return no("ITERMX < 1");
  // slot 1 is the permanent-dry point: never a task, never wet (swancom1.ftn:3289)
  if (in.col(in.jdp2)[0] > in.depmin) return no("slot 1 is not dry");
  {
    int64_t wet = 0;
    const float* dep2 = in.col(in.jdp2);
    for (int32_t k = 1; k < in.mcgrd; ++k) wet += dep2[k] > in.depmin;
    if (wet == 0) return no("no wet grid point (the accuracy ratio of SWSTPC is undefined)");
  }
  // slot 1 (permanent dry point) must hold +0 where the oracle only ever rewrites 0
  {
    const uint32_t* a = reinterpret_cast<const uint32_t*>(in.ac2);
    for (int32_t i = 0; i < in.nbins(); ++i)
      if (a[i] != 0u) return no("AC2 of the permanent-dry slot 1 is not +0");
    uint32_t h;
    std::memcpy(&h, in.col(in.jhs), 4);
    if (h != 0u) return no("COMPDA(1,JHS) is not +0");
  }
  return true;
}

// SWAN 41.51 swanser.ftn:694-725 KSCIP1 (the oracle's operation order; SINH from the host libm, the
// same library the oracle binary uses)
void kscip1(int32_t msc, const float* sig, float d, float grav, float* k, float* cg, int64_t* arms) {
  const float rootdg = std::sqrt(d / grav);
  const float wgd = rootdg * grav;
  for (int32_t is = 0; is < msc; ++is) {
    const float snd = sig[is] * rootdg;
    if (arms) {
      ++arms[snd >= 2.5f ? 0 : (snd < 1.e-6f ? 2 : 1)];
      if (snd == 2.5f || snd == 1.e-6f) ++arms[3];
    }
    if (snd >= 2.5f) {
      k[is] = sig[is] * sig[is] / grav;
      cg[is] = 0.5f * grav / sig[is];
    } else if (snd < 1.e-6f) {
      k[is] = snd / d;
      cg[is] = wgd;
    } else {
      const float snd2 = snd * snd;
      const float p2 = snd2 * snd2;        // SND2**2
      const float p3 = snd2 * snd2 * snd2; // SND2**3
      const float p4 = p2 * p2;            // SND2**4
      const float c = std::sqrt(grav * d / (snd2 + 1.f / (1.f + 0.666f * snd2 + 0.445f * p2 - 0.105f * p3 + 0.272f * p4)));
      k[is] = sig[is] / c;
      const float knd = k[is] * d;
      const float fac1 = 2.f * knd / std::sinh(2.f * knd);
      const float n = 0.5f * (1.f + fac1);
      cg[is] = n * c;
    }
  }
}

void depth_const_init(const TInput& in, TDepthConst* c) {
  const int32_t msc = in.msc;
  const size_t m = static_cast<size_t>(msc > 0 ? msc : 0);
  c->msc = msc;
  c->grav = in.grav;
  c->depmin = in.depmin;
  volatile float kd_clamp_v = 30.f;
  c->kd_clamp = kd_clamp_v;
  c->sinh_clamp = std::sinh(c->kd_clamp);
  c->sig.assign(in.spcsig, in.spcsig + m);
  c->k_deep.resize(m);
  c->cg_deep.resize(m);
  c->cl_deep.resize(m);
  c->ca_deep.resize(m);
  c->cl_dry.resize(m);
  c->ca_dry.resize(m);
  const float grav = in.grav;
  for (size_t is = 0; is < m; ++is) {
    const float sig = in.spcsig[is];
    c->k_deep[is] = sig * sig / grav;      // swanser.ftn:705 (kscip1 deep arm)
    c->cg_deep[is] = 0.5f * grav / sig;    // swanser.ftn:706
    c->cl_deep[is] = sig / c->k_deep[is];  // build_tables CLOC = SPCSIG/KWAVE
    c->ca_deep[is] = c->cg_deep[is] / c->cl_deep[is];
    c->cl_dry[is] = sig / (-1.f);          // build_tables dry branch
    c->ca_dry[is] = 0.f / c->cl_dry[is];
  }
}

// build_tables depth loop for ONE point: KSCIP1 (swanser.ftn:694-725, kscip1() above, deep arm hoisted) fused with
// SINTGRL SINH(MIN(30., KD))**2 (swancom1.ftn:5835) and the SPROSD CLOC, CGO/CLOC divisions (transport_prep.h:70-77).
void depth_row_exact(const TDepthConst& c, float d, float* kw, float* cg, float* s2, float* cl, float* ca, float* sinh_kd,
                     int64_t* arms) {
  const int32_t msc = c.msc;
  const float* sig = c.sig.data();
  if (d <= c.depmin) {
    for (int32_t is = 0; is < msc; ++is) {
      kw[is] = -1.f;
      cg[is] = 0.f;
      s2[is] = 0.f;
      cl[is] = c.cl_dry[static_cast<size_t>(is)];
      ca[is] = c.ca_dry[static_cast<size_t>(is)];
    }
    return;
  }
  const float grav = c.grav;
  const float rootdg = std::sqrt(d / grav);
  const float wgd = rootdg * grav;
  for (int32_t is = 0; is < msc; ++is) {
    const size_t i = static_cast<size_t>(is);
    const float snd = sig[is] * rootdg;
    if (arms) {
      ++arms[snd >= 2.5f ? 0 : (snd < 1.e-6f ? 2 : 1)];
      if (snd == 2.5f || snd == 1.e-6f) ++arms[3];
    }
    float k, g, cloc_is, ca_is;
    if (snd >= 2.5f) {
      k = c.k_deep[i];
      g = c.cg_deep[i];
      cloc_is = c.cl_deep[i];
      ca_is = c.ca_deep[i];
    } else {
      if (snd < 1.e-6f) {
        k = snd / d;
        g = wgd;
      } else {
        const float snd2 = snd * snd;
        const float p2 = snd2 * snd2;        // SND2**2
        const float p3 = snd2 * snd2 * snd2; // SND2**3
        const float p4 = p2 * p2;            // SND2**4
        const float cc = std::sqrt(grav * d / (snd2 + 1.f / (1.f + 0.666f * snd2 + 0.445f * p2 - 0.105f * p3 + 0.272f * p4)));
        k = sig[is] / cc;
        const float knd = k * d;
        const float fac1 = 2.f * knd / std::sinh(2.f * knd);
        const float n = 0.5f * (1.f + fac1);
        g = n * cc;
      }
      cloc_is = sig[is] / k;
      ca_is = g / cloc_is;
    }
    kw[is] = k;
    cg[is] = g;
    const float kd30 = fmin_f(30.f, k * d);
    const float s = (kd30 == c.kd_clamp) ? c.sinh_clamp : std::sinh(kd30);
    s2[is] = s * s;
    cl[is] = cloc_is;
    ca[is] = ca_is;
    if (sinh_kd) sinh_kd[is] = s;
  }
}

namespace {

// Deterministic 64-bit FNV-1a digest for TTaskEpochKey (depth, forcing, param epochs).
inline uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= UINT64_C(1099511628211);
  }
  return h;
}
template <class T>
inline uint64_t fnv1a_val(uint64_t h, const T& v) {
  return fnv1a_bytes(h, &v, sizeof(T));
}

// SWAN 41.51 swancom5.ftn:523-745 SWPSEL for ICUR = 0 (every frequency has the sector of IS = 1).
// Returns IDTOT; *errors counts the conditions under which SWPSEL writes an error line to PRTEST.
int32_t swpsel_sector(const TInput& in, const float* ecos, const float* esin, float cgo11, const float* rdx, const float* rdy,
                      std::vector<uint8_t>& anybin, int32_t* idcmin, int32_t* idcmax, int64_t* errors, int64_t* zeros) {
  const int32_t mdc = in.mdc;
  int32_t idsum = 0, zsum = 0;
  // t_anybin (phys/transport_prep.h) element for element in the same operation order (CAX = CGO11*ECOS,
  // CAXMID = CAX*RDX(1) + CAY*RDY(1), no contraction), written branch-free so the direction loop vectorizes
  // (D-S21-SPEED; every element is evaluated exactly as before, only the loop shape differs).
  const float r0 = rdx[0], r1 = rdx[1], q0 = rdy[0], q1 = rdy[1];
  uint8_t* const ab = anybin.data();
  for (int32_t id = 0; id < mdc; ++id) {
    const float cax = cgo11 * ecos[id];
    const float cay = cgo11 * esin[id];
    const float caxmid = cax * r0 + cay * q0;
    const float caymid = cax * r1 + cay * q1;
    const int32_t a = static_cast<int32_t>(caxmid >= 0.f) & static_cast<int32_t>(caymid >= 0.f);
    ab[id] = static_cast<uint8_t>(a);
    idsum += a;
    // the comparison CAXMID >= 0 .AND. CAYMID >= 0 exactly on its boundary (+0 or -0): no fixture
    zsum += static_cast<int32_t>(caxmid == 0.f) | static_cast<int32_t>(caymid == 0.f);
  }
  *zeros += zsum;
  auto A = [&](int32_t id1) { return anybin[static_cast<size_t>(id1 - 1)] != 0; };  // 1-based
  int32_t sector = 0, idclow = 0, idchgh = 0;
  for (int32_t id = 1; id <= mdc; ++id) {
    bool lowbin = false, hghbin = false;
    if (A(id)) {
      if (id == 1) {
        if (in.fulcir) {
          if (!A(mdc)) lowbin = true;
        } else {
          lowbin = true;
        }
      } else if (!A(id - 1)) {
        lowbin = true;
      }
      if (id == mdc) {
        if (in.fulcir) {
          if (!A(1)) hghbin = true;
        } else {
          hghbin = true;
        }
      } else if (!A(id + 1)) {
        hghbin = true;
      }
    }
    if (lowbin) {
      ++sector;
      idclow = id;
    }
    if (hghbin) {
      ++sector;
      idchgh = id;
    }
  }
  if (sector == 1 || sector == 3) ++*errors;
  // shapes no oracle fixture exercises (they need a degenerate geometry): whole circle in one sweep,
  // more than one arc. Counted with the errors so that the solve is refused, never guessed.
  if (idsum == mdc || sector > 2) ++*errors;
  if (idsum == mdc) {
    if (in.fulcir && sector != 0) ++*errors;
    *idcmin = 1;
    *idcmax = mdc;
    sector = 1;
  } else if (idsum == 0) {
    if (sector != 0) ++*errors;
    *idcmin = 9;
    *idcmax = -9;
    sector = 0;
  } else {
    // A sector across the origin of the directional grid cannot occur on a regular grid: the full circle
    // is anchored at ALPC + DDIR/2 (swanpre1.ftn:1782), so every sweep quadrant is one unwrapped ID range.
    // No fixture can exercise it here -> refused (curvilinear grids, a later slice, will need it).
    if (idclow > idchgh) ++*errors;
    if (idclow > idchgh) idclow -= mdc;
    *idcmin = idclow;
    *idcmax = idchgh;
  }
  if (sector > 2) {
    *idcmin = 1;
    *idcmax = mdc;
  }
  // IDDLOW/IDDTOP over the frequencies (all equal), IDTOT
  if (sector <= 0) return 0;
  int32_t idtot = (*idcmax - *idcmin) + 1;
  if (idtot > mdc) idtot = mdc;  // swancom5.ftn:741 (cannot occur for one sector; kept literally)
  return idtot;
}

// Fast O(V + E) structural conflict derivation strictly equivalent to
// sched::derive_conflicts(sched::structural_accesses(grid, b, vis, {upwind_depth})), without
// per-point std::unordered_map or heap std::vector<int32_t> allocations (B2 closure).
bool fast_structural_conflicts(const sched::StructGrid& g, const sched::SweepBounds& b, const sched::Visitation& vis, int32_t upwind_depth,
                               int32_t np, std::vector<int32_t>& last_writer, std::vector<int32_t>& reader_head, std::vector<int32_t>& reader_tail,
                               std::vector<int32_t>& reader_task, std::vector<int32_t>& reader_next, std::vector<sched::Conflict>* out) {
  const size_t n = vis.tasks.size();
  const size_t sz = static_cast<size_t>(np) + 1;
  last_writer.assign(sz, -1);
  reader_head.assign(sz, -1);
  reader_tail.assign(sz, -1);
  reader_task.clear();
  reader_next.clear();
  reader_task.reserve(n * static_cast<size_t>(2 * upwind_depth));
  reader_next.reserve(n * static_cast<size_t>(2 * upwind_depth));
  out->clear();
  out->reserve(n * static_cast<size_t>(2 * upwind_depth + 1));

  auto on_read = [&](int32_t ti, int32_t ix, int32_t iy, int32_t own_k) -> bool {
    const int32_t k = sched::stencil_point(g, ix, iy);
    if (k <= 1 || k == own_k) return true;
    if (k > np) return false;
    const size_t uk = static_cast<size_t>(k);
    const int32_t lw = last_writer[uk];
    if (lw >= 0 && lw != ti) out->push_back({lw, ti, sched::kRAW, 0, k});
    const int32_t tail = reader_tail[uk];
    if (tail < 0 || reader_task[static_cast<size_t>(tail)] != ti) {
      const int32_t node = static_cast<int32_t>(reader_task.size());
      reader_task.push_back(ti);
      reader_next.push_back(-1);
      if (tail < 0) reader_head[uk] = node;
      else reader_next[static_cast<size_t>(tail)] = node;
      reader_tail[uk] = node;
    }
    return true;
  };

  for (size_t t = 0; t < n; ++t) {
    const sched::Task& task = vis.tasks[t];
    const int32_t ti = static_cast<int32_t>(t);
    for (int32_t d = 1; d <= upwind_depth; ++d) {
      if (!on_read(ti, task.ix + d * b.ksx, task.iy, task.k)) return false;
      if (!on_read(ti, task.ix, task.iy + d * b.ksy, task.k)) return false;
    }
    if (task.k < 0 || task.k > np) return false;
    const size_t uk = static_cast<size_t>(task.k);
    for (int32_t node = reader_head[uk]; node >= 0; node = reader_next[static_cast<size_t>(node)]) {
      const int32_t r = reader_task[static_cast<size_t>(node)];
      if (r != ti) out->push_back({r, ti, sched::kWAR, 0, task.k});
    }
    const int32_t lw = last_writer[uk];
    if (lw >= 0 && lw != ti) out->push_back({lw, ti, sched::kWAW, 0, task.k});
    reader_head[uk] = -1;
    reader_tail[uk] = -1;
    last_writer[uk] = ti;
  }
  return true;
}

// Zero-allocation fast path for sched::check_schedule; delegates to sched::check_schedule on any
// violation so every error string and count stays bit-identical (B2 closure).
sched::CheckResult fast_check_schedule(const sched::Schedule& s, int32_t ntasks, const std::vector<sched::Conflict>& conflicts,
                                       std::vector<uint8_t>& seen) {
  const size_t n = static_cast<size_t>(ntasks < 0 ? 0 : ntasks);
  if (ntasks < 0 || s.level_of.size() != n || s.order.size() != n || s.level_ptr.empty() || s.level_ptr.front() != 0 ||
      s.level_ptr.back() != ntasks) {
    return sched::check_schedule(s, ntasks, conflicts);
  }
  seen.assign(n, 0);
  const int32_t nl = s.nlevels();
  for (int32_t l = 0; l < nl; ++l) {
    const int32_t b = s.level_ptr[static_cast<size_t>(l)];
    const int32_t e = s.level_ptr[static_cast<size_t>(l) + 1];
    if (e < b || b < 0 || e > ntasks) return sched::check_schedule(s, ntasks, conflicts);
    for (int32_t i = b; i < e; ++i) {
      const int32_t t = s.order[static_cast<size_t>(i)];
      if (t < 0 || t >= ntasks || seen[static_cast<size_t>(t)]++ != 0 || s.level_of[static_cast<size_t>(t)] != l)
        return sched::check_schedule(s, ntasks, conflicts);
    }
  }
  for (size_t t = 0; t < n; ++t)
    if (!seen[t]) return sched::check_schedule(s, ntasks, conflicts);
  for (const sched::Conflict& c : conflicts) {
    if (c.kind < sched::kRAW || c.kind > sched::kWAW || c.from < 0 || c.to < 0 || c.from >= ntasks || c.to >= ntasks || c.from >= c.to ||
        s.level_of[static_cast<size_t>(c.from)] >= s.level_of[static_cast<size_t>(c.to)]) {
      return sched::check_schedule(s, ntasks, conflicts);
    }
  }
  sched::CheckResult r;
  r.ok = true;
  r.edges_checked = static_cast<int64_t>(conflicts.size());
  r.violations = 0;
  return r;
}

// O(V + E) CSR conflict DAG builder + zero-allocation verifier strictly equivalent to
// sched::dag_from_conflicts + sched::check_dag (delegates to sched::* on any invalid/violating case).
bool fast_build_and_check_dag(int32_t ntasks, const std::vector<sched::Conflict>& conflicts, sched::Dag* out, sched::DagCheck* check_out,
                              std::vector<int32_t>& raw_ptr, std::vector<int32_t>& raw_to, std::string* err) {
  if (ntasks < 0) return sched::dag_from_conflicts(ntasks, conflicts, out, err);
  const size_t n = static_cast<size_t>(ntasks);
  raw_ptr.assign(n + 1, 0);
  for (const sched::Conflict& c : conflicts) {
    if (c.from < 0 || c.to < 0 || c.from >= ntasks || c.to >= ntasks || c.from >= c.to) {
      if (!sched::dag_from_conflicts(ntasks, conflicts, out, err)) return false;
      *check_out = sched::check_dag(*out, ntasks, conflicts);
      return true;
    }
    ++raw_ptr[static_cast<size_t>(c.from) + 1];
  }
  int64_t total_raw = 0;
  for (size_t t = 0; t < n; ++t) {
    total_raw += raw_ptr[t + 1];
    if (total_raw > kI32Max) return sched::dag_from_conflicts(ntasks, conflicts, out, err);
    raw_ptr[t + 1] = static_cast<int32_t>(total_raw);
  }
  raw_to.resize(static_cast<size_t>(total_raw));
  std::vector<int32_t> fill(raw_ptr.begin(), raw_ptr.end() - 1);
  for (const sched::Conflict& c : conflicts) {
    const size_t f = static_cast<size_t>(c.from);
    raw_to[static_cast<size_t>(fill[f]++)] = c.to;
  }

  sched::Dag d;
  d.ntasks = ntasks;
  d.succ_ptr.resize(n + 1);
  d.succ_ptr[0] = 0;
  d.indeg.assign(n, 0);
  d.succ.clear();
  d.succ.reserve(static_cast<size_t>(total_raw));
  for (size_t t = 0; t < n; ++t) {
    const int32_t b = raw_ptr[t];
    const int32_t e = raw_ptr[t + 1];
    const int32_t deg = e - b;
    if (deg > 1) {
      if (deg <= 16) {
        for (int32_t i = b + 1; i < e; ++i) {
          const int32_t key = raw_to[static_cast<size_t>(i)];
          int32_t j = i - 1;
          while (j >= b && raw_to[static_cast<size_t>(j)] > key) {
            raw_to[static_cast<size_t>(j + 1)] = raw_to[static_cast<size_t>(j)];
            --j;
          }
          raw_to[static_cast<size_t>(j + 1)] = key;
        }
      } else {
        std::sort(raw_to.begin() + b, raw_to.begin() + e);
      }
    }
    int32_t prev = -1;
    for (int32_t i = b; i < e; ++i) {
      const int32_t s = raw_to[static_cast<size_t>(i)];
      if (s != prev) {
        d.succ.push_back(s);
        ++d.indeg[static_cast<size_t>(s)];
        prev = s;
      }
    }
    if (d.succ.size() > static_cast<size_t>(kI32Max)) return sched::dag_from_conflicts(ntasks, conflicts, out, err);
    d.succ_ptr[t + 1] = static_cast<int32_t>(d.succ.size());
  }

  // Verify every invariant of sched::check_dag without per-edge string allocations.
  bool ok = true;
  for (const sched::Conflict& c : conflicts) {
    if (c.kind < sched::kRAW || c.kind > sched::kWAW || c.from < 0 || c.to < 0 || c.from >= ntasks || c.to >= ntasks || c.from >= c.to) {
      ok = false;
      break;
    }
    const int32_t b = d.succ_ptr[static_cast<size_t>(c.from)];
    const int32_t e = d.succ_ptr[static_cast<size_t>(c.from) + 1];
    bool found = false;
    if (e - b <= 16) {
      for (int32_t i = b; i < e; ++i)
        if (d.succ[static_cast<size_t>(i)] == c.to) {
          found = true;
          break;
        }
    } else {
      found = std::binary_search(d.succ.begin() + b, d.succ.begin() + e, c.to);
    }
    if (!found) {
      ok = false;
      break;
    }
  }
  if (!ok) {
    *out = std::move(d);
    *check_out = sched::check_dag(*out, ntasks, conflicts);
    return true;
  }
  sched::DagCheck dc;
  dc.ok = true;
  dc.edges_checked = static_cast<int64_t>(conflicts.size());
  dc.violations = 0;
  *out = std::move(d);
  *check_out = dc;
  return true;
}

}  // namespace

bool build_tables(const TInput& in, const TBuildOptions& opt, TTables* out, std::string* err) {
  TTables t;
  const int32_t msc = in.msc, mdc = in.mdc, np = in.mcgrd;
  t.npoint = np;
  t.msc = msc;
  t.mdc = mdc;
  const float* dep1 = in.col(in.jdp1);
  const float* dep2 = in.col(in.jdp2);

  // SWAN 41.51 swancom5.ftn:4795-4830 SWAPAR on COMPDA(:,JDP2): KWAVE, CGO; and
  // swancom1.ftn:5835 SINTGRL: SINH(MIN(30., KWAVE(:,1)*DEP2))**2
  t.kwave.assign(static_cast<size_t>(np) * static_cast<size_t>(msc), 0.f);
  t.cgo.assign(t.kwave.size(), 0.f);
  t.sinh2.assign(t.kwave.size(), 0.f);
  t.cloc.assign(t.kwave.size(), 0.f);
  t.cgo_div_cloc.assign(t.kwave.size(), 0.f);
  // SINH(MIN(30., KD)) at the clamp is the constant SINH(30.): evaluated ONCE by the same runtime libm call (volatile
  // argument: never constant-folded at compile time) and reused bit for bit wherever MIN returns exactly 30.
  // (depth_row_exact: the original per-point loop with the loop-invariant per-IS values hoisted, D-S21-SPEED)
  TDepthConst dconst;
  depth_const_init(in, &dconst);
  for (int32_t k = 0; k < np; ++k) {
    const size_t o = static_cast<size_t>(k) * static_cast<size_t>(msc);
    depth_row_exact(dconst, dep2[k], &t.kwave[o], &t.cgo[o], &t.sinh2[o], &t.cloc[o], &t.cgo_div_cloc[o], nullptr, t.kscip_arms);
  }
  // SWAN 41.51 swanpre1.ftn:4839-4841: SIGPOW(:,1) = SPCSIG, (:,2) = SPCSIG**2, (:,3) = SPCSIG*SIGPOW(:,2)
  t.sigpow.resize(static_cast<size_t>(3) * static_cast<size_t>(msc));
  for (int32_t is = 0; is < msc; ++is) {
    const size_t m = static_cast<size_t>(msc), i = static_cast<size_t>(is);
    if (in.sigpow) {
      t.sigpow[i] = in.sigpow[i];
      t.sigpow[m + i] = in.sigpow[m + i];
      t.sigpow[2 * m + i] = in.sigpow[2 * m + i];
    } else {
      t.sigpow[i] = in.spcsig[is];
      t.sigpow[m + i] = in.spcsig[is] * in.spcsig[is];
      t.sigpow[2 * m + i] = in.spcsig[is] * t.sigpow[m + i];
    }
  }
  t.ecos.assign(in.spcdir + mdc, in.spcdir + 2 * mdc);      // SPCDIR(:,2)
  t.esin.assign(in.spcdir + 2 * mdc, in.spcdir + 3 * mdc);  // SPCDIR(:,3)
  t.conv_mask.assign(static_cast<size_t>(np), uint8_t(0));
  for (int32_t k = 0; k < np; ++k)
    if (dep2[k] > in.depmin) t.conv_mask[static_cast<size_t>(k)] |= uint8_t(2);
  const int64_t ngrid_pts = static_cast<int64_t>(in.mxc) * static_cast<int64_t>(in.myc);
  for (int64_t i = 0; i < ngrid_pts; ++i) {
    const int32_t k1 = in.kgrpnt[i];
    if (k1 >= 1 && k1 <= np) t.conv_mask[static_cast<size_t>(k1 - 1)] |= uint8_t(1);
  }

  TParams p{};
  p.mdc = mdc;
  p.msc = msc;
  p.nbins = mdc * msc;
  p.npoint = np;
  p.fulcir = in.fulcir;
  p.nstatc = in.nstatc;
  p.rdtim = in.rdtim;
  // SWAN 41.51 swancom5.ftn:3946-3948 STRSD
  p.pnh = 1.f / (2.f * in.ddir);
  p.pn1 = (1.f - in.pnums[5]) * p.pnh;
  p.pn2 = (1.f + in.pnums[5]) * p.pnh;
  p.frintf_x_ddir = in.frintf * in.ddir;  // swancom1.ftn:5802
  p.frintf = in.frintf;
  p.pwtail6 = in.pwtail[5];
  p.pi2 = 2.f * in.pi;                    // swanmain.ftn:1273
  t.params = p;

  auto X = [&](int32_t ix, int32_t iy) { return in.xcgrid[static_cast<int64_t>(iy - 1) * in.mxc + (ix - 1)]; };
  auto Y = [&](int32_t ix, int32_t iy) { return in.ycgrid[static_cast<int64_t>(iy - 1) * in.mxc + (ix - 1)]; };
  std::vector<uint8_t> anybin(static_cast<size_t>(mdc));

  // Compute deterministic epoch keys (ADR-0006 §3: depth / forcing / param epochs)
  const uint64_t depth_ep = tables_depth_epoch(in, opt.mutant_sprosd_dep2);
  const uint64_t param_ep = tables_param_epoch(in);

  std::vector<int32_t> last_writer, reader_head, reader_tail, reader_task, reader_next;
  std::vector<int32_t> raw_ptr, raw_to;
  std::vector<uint8_t> seen_sched;
  const int64_t grid_stride = static_cast<int64_t>(in.mxc) + 2;
  std::vector<int32_t> task_at(static_cast<size_t>(grid_stride) * static_cast<size_t>(in.myc + 2), -1);
  std::vector<int32_t> sx_buf, sy_buf;
  std::vector<TTaskState> serial_state;
  std::vector<sched::Conflict> conf;

  for (int s = 0; s < 4; ++s) {
    t.epoch_key[s] = TTaskEpochKey{depth_ep, UINT64_C(0), param_ep, s};
    const sched::SweepBounds& b = in.sweep[s];
    const sched::Visitation vis = sched::serial_visitation(in.grid, b);
    t.visits[s] = vis.visits;
    t.tasks[s].reserve(vis.tasks.size());
    serial_state.clear();
    serial_state.reserve(vis.tasks.size());
    for (const sched::Task& st : vis.tasks) {
      TTask tk{};
      tk.ix = st.ix;
      tk.iy = st.iy;
      tk.rank = st.rank + 1;
      // SWAN 41.51 swancom1.ftn:3040-3147 SWOMPU: stencil and scheme downgrades (KREPTX = 0, 2D)
      int32_t ixc[8], iyc[8], kc[8];
      for (int i = 0; i < 8; ++i) ixc[i] = iyc[i] = kc[i] = 1;
      ixc[1] = st.ix;
      iyc[1] = st.iy;
      kc[1] = st.k;
      ixc[2] = st.ix + b.ksx;
      iyc[2] = st.iy;
      ixc[3] = st.ix;
      iyc[3] = st.iy + b.ksy;
      ixc[4] = st.ix;
      iyc[4] = st.iy - b.ksy;
      ixc[5] = st.ix - b.ksx;
      iyc[5] = st.iy;
      // Always compute geometric slots 6 and 7 so TTaskGeom retains them even on scheme downgrade (ADR-0006 §3).
      ixc[6] = st.ix + 2 * b.ksx;
      iyc[6] = st.iy;
      ixc[7] = st.ix;
      iyc[7] = st.iy + 2 * b.ksy;
      int32_t propsl = in.propsc;
      const int32_t icmax = (in.propsc != 1) ? 7 : 5;
      for (int ic = 2; ic <= 7; ++ic) {
        bool inside = true;
        if (ixc[ic] < 1 || ixc[ic] > in.mxc) {
          if (ic <= icmax) {
            if (ic <= 3) propsl = 0;
            else if (in.propsc > 1) propsl = 1;
          }
          inside = false;
        }
        if (iyc[ic] < 1 || iyc[ic] > in.myc) {
          if (ic <= icmax) {
            if (ic <= 3) propsl = 0;
            else if (in.propsc > 1) propsl = 1;
          }
          inside = false;
        }
        kc[ic] = inside ? in.grid.kg(ixc[ic], iyc[ic]) : 1;
        if (ic <= icmax && in.propsc > 1) {
          if (dep2[kc[ic] - 1] <= in.depmin) propsl = 1;
          if (in.nstatc > 0 && dep1[kc[ic] - 1] <= in.depmin) propsl = 1;
        }
      }
      // Retain true geometric slots 1..7 unconditionally (effective scheme lives in TTaskState::flags)
      for (int ic = 1; ic <= 7; ++ic) tk.k[ic - 1] = kc[ic];
      tk.idcmin = 9;
      tk.idcmax = -9;
      uint64_t mask_lo = 0, mask_hi = 0;
      if (dep2[st.k - 1] <= in.depmin) {
        tk.flags = kTDry;  // swancom1.ftn:3289
      } else if (kc[2] <= 1 || kc[3] <= 1) {
        tk.flags = kTNoUpwind;  // swancom1.ftn:3299-3300
      } else {
        // SWAN 41.51 swancom5.ftn:170-192 SWGEOM (KREPTX = 0, 2D, KSPHER = 0)
        const float dx1 = X(ixc[1], iyc[1]) - X(ixc[2], iyc[2]);
        const float dy1 = Y(ixc[1], iyc[1]) - Y(ixc[2], iyc[2]);
        const float dx2 = X(ixc[1], iyc[1]) - X(ixc[3], iyc[3]);
        const float dy2 = Y(ixc[1], iyc[1]) - Y(ixc[3], iyc[3]);
        const float det = dy2 * dx1 - dy1 * dx2;
        tk.rdx[0] = dy2 / det;
        tk.rdy[0] = -dx2 / det;
        tk.rdx[1] = -dy1 / det;
        tk.rdy[1] = dx1 / det;
        const float cgo11 = t.cgo[static_cast<size_t>(st.k - 1) * static_cast<size_t>(msc)];
        const int32_t idtot =
            swpsel_sector(in, t.ecos.data(), t.esin.data(), cgo11, tk.rdx, tk.rdy, anybin, &tk.idcmin, &tk.idcmax, &t.swpsel_errors, &t.swpsel_zero);
        if (idtot <= 0) {
          tk.flags |= kTNoBins;
        } else {
          ++t.sectors;
          if (idtot > t.max_sector_dirs_sweep[s]) t.max_sector_dirs_sweep[s] = idtot;
          if (idtot > t.max_sector_dirs) t.max_sector_dirs = idtot;
          for (int32_t id = 0; id < mdc; ++id) {
            if (!anybin[static_cast<size_t>(id)]) continue;
            if (id < 64) mask_lo |= (UINT64_C(1) << id);
            else if (id < 128) mask_hi |= (UINT64_C(1) << (id - 64));
          }
        }
        if (idtot == 1) ++t.sector_single;
        // SWAN 41.51 swancom5.ftn:1422-1426 SPROSD guard on DEP1 of the five-point stencil
        const float* g = opt.mutant_sprosd_dep2 ? dep2 : dep1;
        bool cadzero = false;
        for (int ic = 1; ic <= 5; ++ic) cadzero = cadzero || kc[ic] == 1 || g[kc[ic] - 1] <= in.depmin;
        if (cadzero) tk.flags |= kTCadZero;
        if (propsl == 2) tk.flags |= kTSordup;
      }
      t.tasks[s].push_back(tk);
      serial_state.push_back(task_state_of(tk, mask_lo, mask_hi));
    }
    t.sched[s] = sched::levels_structured(b, vis);
    // Proof obligation of design §4.1: every read sees its serial version. Conflict set = the
    // structural accesses of the scheme (upwind depth 1 BSBT, 2 SORDUP; purely structural -> safe
    // under rewetting!), oriented by serial rank; every edge must go to a strictly higher level.
    {
      const int32_t upwind_depth = in.propsc == 2 ? 2 : 1;
      if (!fast_structural_conflicts(in.grid, b, vis, upwind_depth, np, last_writer, reader_head, reader_tail, reader_task, reader_next, &conf)) {
        sched::StencilModel sm;
        sm.upwind_depth = upwind_depth;
        conf = sched::derive_conflicts(sched::structural_accesses(in.grid, b, vis, sm));
      }
      for (const sched::Conflict& c : conf) {
        if (c.kind == sched::kRAW) ++t.n_raw;
        else if (c.kind == sched::kWAR) ++t.n_war;
        else ++t.n_waw;
      }
      const int32_t ntask = static_cast<int32_t>(t.tasks[s].size());
      auto reads = [&](int32_t i) { return (t.tasks[s][static_cast<size_t>(i)].flags & (kTDry | kTNoUpwind | kTNoBins)) == 0; };
      if (s == 0 && opt.mutant_early_task) {
        // a task of the middle of the sweep that solves, moved to the first level
        std::vector<int32_t> lev = t.sched[s].level_of;
        for (int32_t i = ntask / 2; i < ntask; ++i)
          if (reads(i) && lev[static_cast<size_t>(i)] >= 3) {
            t.mutant_note = "task " + std::to_string(i) + " (rank " + std::to_string(t.tasks[s][static_cast<size_t>(i)].rank) + ") moved from level " +
                            std::to_string(lev[static_cast<size_t>(i)]) + " to level 0";
            lev[static_cast<size_t>(i)] = 0;
            break;
          }
        t.sched[s] = sched::schedule_from_levels(lev);
      }
      if (s == 0 && opt.mutant_drop_edge) {
        // drop one dependency edge whose producer is the unique latest predecessor of the consumer:
        // the generic level rule (1 + max level of the predecessors) then no longer puts the
        // consumer after that producer. Preferred: the consumer ends up strictly earlier
        // (deterministic stale read); otherwise in the producer's level (a race inside the level).
        const std::vector<int32_t>& lev = t.sched[s].level_of;
        std::vector<int32_t> top(static_cast<size_t>(ntask), -1), ntop(static_cast<size_t>(ntask), 0), second(static_cast<size_t>(ntask), -1);
        for (const sched::Conflict& c : conf) {
          const int32_t l = lev[static_cast<size_t>(c.from)];
          const size_t to = static_cast<size_t>(c.to);
          if (l > top[to]) {
            second[to] = top[to];
            top[to] = l;
            ntop[to] = 1;
          } else if (l == top[to]) {
            ++ntop[to];
          } else if (l > second[to]) {
            second[to] = l;
          }
        }
        std::vector<sched::Conflict> mut = conf;
        std::ptrdiff_t pick = -1;
        bool strict = false;
        for (size_t e = 0; e < conf.size() && !strict; ++e) {
          const sched::Conflict& c = conf[e];
          const size_t to = static_cast<size_t>(c.to);
          const int32_t lf = lev[static_cast<size_t>(c.from)];
          if (!reads(c.to) || !reads(c.from) || lf < 1 || lf != top[to] || ntop[to] != 1) continue;
          const bool st = second[to] + 1 < lf;  // new level of the consumer = second + 1
          if (pick < 0 || st) {
            pick = static_cast<std::ptrdiff_t>(e);
            strict = st;
          }
        }
        if (pick >= 0) {
          const sched::Conflict& c = conf[static_cast<size_t>(pick)];
          t.mutant_note = std::string("dropped ") + (c.kind == sched::kRAW ? "RAW" : (c.kind == sched::kWAR ? "WAR" : "WAW")) + " edge task " +
                          std::to_string(c.from) + " -> task " + std::to_string(c.to) + " (point " + std::to_string(c.point) + "): consumer " +
                          (strict ? "moves before its producer" : "shares the level of its producer");
          mut.erase(mut.begin() + pick);
        }
        t.sched[s] = sched::levels_from_conflicts(ntask, mut);
      }
      const sched::CheckResult chk = fast_check_schedule(t.sched[s], ntask, conf, seen_sched);
      t.proof_edges += chk.edges_checked;
      t.proof_violations += chk.violations;
      if (!chk.ok && t.proof_first.empty()) t.proof_first = "sweep " + std::to_string(s + 1) + ": " + chk.first_violation;
    }
    t.level_tasks[s].reserve(t.tasks[s].size());
    t.level_geom[s].reserve(t.tasks[s].size());
    t.level_state[s].reserve(t.tasks[s].size());
    for (int32_t idx : t.sched[s].order) {
      const TTask& tk = t.tasks[s][static_cast<size_t>(idx)];
      t.level_tasks[s].push_back(tk);
      t.level_geom[s].push_back(task_geom_of(tk));
      t.level_state[s].push_back(serial_state[static_cast<size_t>(idx)]);
    }
    // Build unified SweepSchedule + proven conflict DAG in level-contiguous positions (ADR-0006 §§1, 3)
    {
      const size_t un = t.tasks[s].size();
      const int32_t ntask = static_cast<int32_t>(un);
      sched::Dag d;
      sched::DagCheck dc;
      if (!fast_build_and_check_dag(ntask, conf, &d, &dc, raw_ptr, raw_to, err)) return false;
      SweepSchedule& es = t.exec_sched[s];
      es.ntasks = ntask;
      es.level_ptr = t.sched[s].level_ptr;
      es.max_width = t.sched[s].max_width();
      es.dag_proven = dc.ok;
      es.dag_violation = dc.first_violation;
      std::vector<int32_t> pos(un, 0);
      for (size_t i = 0; i < un; ++i) pos[static_cast<size_t>(t.sched[s].order[i])] = static_cast<int32_t>(i);
      es.rank_order = pos;
      es.succ_ptr.assign(un + 1, 0);
      es.succ.resize(d.succ.size());
      es.indeg.assign(un, 0);
      for (size_t i = 0; i < un; ++i) {
        const size_t task = static_cast<size_t>(t.sched[s].order[i]);
        const int64_t next_off = static_cast<int64_t>(es.succ_ptr[i]) + (static_cast<int64_t>(d.succ_ptr[task + 1]) - d.succ_ptr[task]);
        if (next_off > kI32Max) {
          if (err) *err = "transport tables: successor offset exceeds 32-bit CSR limit";
          return false;
        }
        es.succ_ptr[i + 1] = static_cast<int32_t>(next_off);
        es.indeg[i] = d.indeg[task];
      }
      for (size_t i = 0; i < un; ++i) {
        const size_t task = static_cast<size_t>(t.sched[s].order[i]);
        const int32_t sb = es.succ_ptr[i];
        int32_t o = sb;
        for (int32_t e = d.succ_ptr[task]; e < d.succ_ptr[task + 1]; ++e)
          es.succ[static_cast<size_t>(o++)] = pos[static_cast<size_t>(d.succ[static_cast<size_t>(e)])];
        const int32_t deg = o - sb;
        if (deg > 1) {
          if (deg <= 16) {
            for (int32_t j = sb + 1; j < o; ++j) {
              const int32_t key = es.succ[static_cast<size_t>(j)];
              int32_t k = j - 1;
              while (k >= sb && es.succ[static_cast<size_t>(k)] > key) {
                es.succ[static_cast<size_t>(k + 1)] = es.succ[static_cast<size_t>(k)];
                --k;
              }
              es.succ[static_cast<size_t>(k + 1)] = key;
            }
          } else {
            std::sort(es.succ.begin() + sb, es.succ.begin() + o);
          }
        }
      }
      es.roots.clear();
      for (size_t i = 0; i < un; ++i)
        if (es.indeg[i] == 0) es.roots.push_back(static_cast<int32_t>(i));
      // Fixed 2-successor stencil form ONLY where it IS the exact conflict DAG (BSBT); SORDUP uses CSR.
      // Flat grid lookup + direct CSR comparison avoids per-sweep unordered_map and second Dag sort.
      es.succ2.clear();
      if (dc.ok) {
        for (size_t ti = 0; ti < un; ++ti) {
          const sched::Task& vt = vis.tasks[ti];
          task_at[static_cast<size_t>(vt.iy) * static_cast<size_t>(grid_stride) + static_cast<size_t>(vt.ix)] = static_cast<int32_t>(ti);
        }
        sx_buf.assign(un, -1);
        sy_buf.assign(un, -1);
        bool matches_stencil = true;
        for (size_t ti = 0; ti < un; ++ti) {
          const sched::Task& vt = vis.tasks[ti];
          const int32_t dx = vt.ix - b.ksx;
          const int32_t dy = vt.iy - b.ksy;
          int32_t sx = -1, sy = -1;
          if (dx >= 1 && dx <= in.mxc)
            sx = task_at[static_cast<size_t>(vt.iy) * static_cast<size_t>(grid_stride) + static_cast<size_t>(dx)];
          if (b.ksy != 0 && dy >= 1 && dy <= in.myc)
            sy = task_at[static_cast<size_t>(dy) * static_cast<size_t>(grid_stride) + static_cast<size_t>(vt.ix)];
          sx_buf[ti] = sx;
          sy_buf[ti] = sy;
          int32_t expect[2];
          int32_t nd = 0;
          if (sx >= 0) expect[nd++] = sx;
          if (sy >= 0 && sy != sx) expect[nd++] = sy;
          if (nd == 2 && expect[0] > expect[1]) std::swap(expect[0], expect[1]);
          const int32_t db = d.succ_ptr[ti];
          const int32_t de = d.succ_ptr[ti + 1];
          if (de - db != nd) {
            matches_stencil = false;
            break;
          }
          for (int32_t j = 0; j < nd; ++j) {
            if (d.succ[static_cast<size_t>(db + j)] != expect[j]) {
              matches_stencil = false;
              break;
            }
          }
          if (!matches_stencil) break;
        }
        for (size_t ti = 0; ti < un; ++ti) {
          const sched::Task& vt = vis.tasks[ti];
          task_at[static_cast<size_t>(vt.iy) * static_cast<size_t>(grid_stride) + static_cast<size_t>(vt.ix)] = -1;
        }
        if (matches_stencil) {
          es.succ2.assign(2 * un, -1);
          for (size_t i = 0; i < un; ++i) {
            const size_t task = static_cast<size_t>(t.sched[s].order[i]);
            if (sx_buf[task] >= 0) es.succ2[2 * i] = pos[static_cast<size_t>(sx_buf[task])];
            if (sy_buf[task] >= 0) es.succ2[2 * i + 1] = pos[static_cast<size_t>(sy_buf[task])];
          }
        }
      }
    }
    if (t.sched[s].max_width() > t.max_width) t.max_width = t.sched[s].max_width();
    if (t.sched[s].nlevels() > t.max_levels) t.max_levels = t.sched[s].nlevels();
  }
  if (t.swpsel_errors != 0) {
    if (err)
      *err = "transport tables: " + std::to_string(t.swpsel_errors) + " direction sectors are inconsistent or of a shape without a fixture";
    return false;
  }
  // SWAN 41.51 swanser.ftn:694-725 KSCIP1 shallow-water (SND < 1e-6) and exact-threshold (SND == 2.5 / 1e-6)
  // arms are bit-exact against verbatim oracle/build/serial/swanser.o (L0333; witnessed on operational la-tejita 04Z).
  // Keep SWPSEL exact-zero projections and single-direction sectors refused until oracle-fixtured.
  if (t.swpsel_zero != 0 || t.sector_single != 0) {
    if (err)
      *err = "transport tables: an arm without a fixture is reached — SWPSEL projection exactly 0: " +
             std::to_string(t.swpsel_zero) + ", single-direction sector: " + std::to_string(t.sector_single);
    return false;
  }
  if (t.proof_violations != 0 && !opt.allow_unproven) {
    if (err) *err = "transport tables: the level schedule is not proven against the conflict set (" + t.proof_first + ")";
    return false;
  }
  if (!std::isfinite(t.params.pnh) || !std::isfinite(t.params.pn1) || !std::isfinite(t.params.pn2) ||
      !std::isfinite(t.params.frintf_x_ddir) || !std::isfinite(t.params.pi2) || !std::isfinite(1.f / in.frintf) ||
      first_nonfinite_f32(t.kwave.data(), static_cast<int64_t>(t.kwave.size())) >= 0 ||
      first_nonfinite_f32(t.cgo.data(), static_cast<int64_t>(t.cgo.size())) >= 0 ||
      first_nonfinite_f32(t.sinh2.data(), static_cast<int64_t>(t.sinh2.size())) >= 0 ||
      first_nonfinite_f32(t.sigpow.data(), static_cast<int64_t>(t.sigpow.size())) >= 0) {
    if (err) *err = "transport tables: non-finite table or parameter value";
    return false;
  }
  for (int s = 0; s < 4; ++s)
    for (const TTask& tk : t.tasks[s])
      if (!(tk.flags & (kTDry | kTNoUpwind)) &&
          (!std::isfinite(tk.rdx[0]) || !std::isfinite(tk.rdx[1]) || !std::isfinite(tk.rdy[0]) || !std::isfinite(tk.rdy[1]))) {
        if (err) *err = "transport tables: non-finite grid geometry (SWGEOM)";
        return false;
      }
  *out = std::move(t);
  return true;
}

int32_t swpsel_sector_exact(const TInput& in, const float* ecos, const float* esin, float cgo11, const float* rdx, const float* rdy,
                            std::vector<uint8_t>& anybin, int32_t* idcmin, int32_t* idcmax, int64_t* errors, int64_t* zeros) {
  return swpsel_sector(in, ecos, esin, cgo11, rdx, rdy, anybin, idcmin, idcmax, errors, zeros);
}

uint64_t tables_depth_epoch(const TInput& in, bool mutant_sprosd_dep2) {
  const size_t np = static_cast<size_t>(in.mcgrd);
  uint64_t depth_ep = UINT64_C(14695981039346656037);
  depth_ep = fnv1a_val(depth_ep, in.depmin);
  depth_ep = fnv1a_bytes(depth_ep, in.col(in.jdp1), np * sizeof(float));
  depth_ep = fnv1a_bytes(depth_ep, in.col(in.jdp2), np * sizeof(float));
  if (mutant_sprosd_dep2) depth_ep = fnv1a_val(depth_ep, int32_t(1));
  return depth_ep;
}

uint64_t tables_param_epoch(const TInput& in) {
  uint64_t param_ep = UINT64_C(14695981039346656037);
  for (int32_t iv : {in.optg, in.mxc, in.myc, in.mcgrd, in.mdc, in.msc, in.propsc, in.nstatc, in.fulcir})
    param_ep = fnv1a_val(param_ep, iv);
  for (float fv : {in.ddir, in.frintf, in.grav, in.pi}) param_ep = fnv1a_val(param_ep, fv);
  param_ep = fnv1a_bytes(param_ep, in.pnums.data(), in.pnums.size() * sizeof(float));
  param_ep = fnv1a_bytes(param_ep, in.pwtail.data(), in.pwtail.size() * sizeof(float));
  param_ep = fnv1a_bytes(param_ep, in.spcsig, static_cast<size_t>(in.msc) * sizeof(float));
  param_ep = fnv1a_bytes(param_ep, in.spcdir, static_cast<size_t>(6) * static_cast<size_t>(in.mdc) * sizeof(float));
  param_ep = fnv1a_bytes(param_ep, in.kgrpnt, static_cast<size_t>(in.mxc) * static_cast<size_t>(in.myc) * sizeof(int32_t));
  param_ep = fnv1a_bytes(param_ep, in.xcgrid, static_cast<size_t>(in.mxc) * static_cast<size_t>(in.myc) * sizeof(float));
  param_ep = fnv1a_bytes(param_ep, in.ycgrid, static_cast<size_t>(in.mxc) * static_cast<size_t>(in.myc) * sizeof(float));
  return param_ep;
}

int64_t tables_first_nonfinite_f32(const float* a, int64_t n) { return first_nonfinite_f32(a, n); }

}  // namespace swg
