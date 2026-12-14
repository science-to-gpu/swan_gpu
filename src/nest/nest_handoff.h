// Parent → nest boundary handoff (SWAN NESTOUT → BOUNDNEST1 NEST) without ASCII (lane m1b-canairy-serve).
//
//   ParentGrid  the SWAN module variables the NESTOUT output path reads (from the front end's capsule)
//   NestGridSpec  the NGRID command (swanpre2.ftn:789-947)
//   NestPlan    per output location the static geometry (PlanPoint) + the file-equivalent header,
//               built once with SWAN's own float arithmetic; reused for every parent state / depth
//   extract_cpu reference extractor over the single-source point functions (nest_point.h)
//   finalize    raw (status, FACTOR as computed, values) → NestBnd (FACTOR as the nest reads it)
// The CUDA extractor (nest_cuda.h) runs the same point functions on device-resident AC2/DEP2.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "nest/nest_bnd.h"
#include "nest/nest_point.h"

namespace swg {
namespace nest {

// Maximum locations representable in SWAN 41.51 SWSPEC ASCII header FORMAT (I6, T41, A)
// (swanout2.ftn:1917,1928): 1,000,000 overflows I6 to '******'.
constexpr int32_t kMaxAsciiLoc = 999999;

struct ParentGrid {
  int32_t mxc = 0, myc = 0, mcgrd = 0, mdc = 0, msc = 0;
  int32_t mxf = 1, myf = 1, kreptx = 0, optg = 1, oned = 0, kspher = 0, numobs = 0, nstatm = 0;
  int32_t inrhog = 0, bnaut = 1, dec_spec = 4, icur = 0;
  float dx = 0, dy = 0, xpc = 0, ypc = 0, alpc = 0, pi = 0, dnorth = 0, depmin = 0, rho = 0, grav = 0;
  float xoffs = 0, yoffs = 0;                 // XOFFS/YOFFS (READXY swanser.ftn:55-190)
  float ovexcv1 = -1.e10f, ovexcv2 = -1.e10f;  // XP/YP exception values (-999. for spherical, swanpre1.ftn:835)
  float ovexcv4 = -99.0f, ovexcv22 = -99.0f;   // depth / spectrum exception values (swanmain.ftn:1959)
  // Attestation flags: default true for caller-constructed ParentGrid structs; parent_from_capsule[_bytes]
  // sets each flag true ONLY when the capsule explicitly carries the field. build_plan_points fails closed
  // unless all six are attested (either from the capsule or via explicit caller override).
  bool have_inrhog = true, have_dec_spec = true, have_ovexcv = true;
  bool have_xoffs = true, have_yoffs = true, have_bnaut = true;
  std::vector<int32_t> kgrpnt;                 // KGRPNT(MXC,MYC), ix fastest, values in [1, MCGRD]
  std::vector<float> spcsig;                   // SPCSIG(MSC)
  std::vector<float> spcdir1;                  // SPCDIR(MDC,1) (radians)
  std::vector<float> xcgrid, ycgrid;           // XCGRID/YCGRID(MXC,MYC), ix fastest, without XOFFS/YOFFS
  std::string vertxt, projid, projnr;          // CHARACTER contents incl. trailing blanks (hotfile)
  std::string source;                          // provenance text
};

struct NestGridSpec {      // NGRID 'sname' [xpn] [ypn] [alpn] [xlenn] [ylenn] [mxn] [myn]
  double xpn = 0, ypn = 0; // as INDBLE reads them (double)
  float alpn = 0, xlenn = 0, ylenn = 0;
  int32_t mxn = 0, myn = 0;
};

struct NestPlan {
  int32_t mip = 0, mcgrd = 0, mdc = 0, msc = 0;
  ExtractScalars sc{};
  std::vector<PlanPoint> pts;   // [mip]
  std::vector<float> spcsig;    // [msc]
  NestBnd header;               // dims, kinds, coordinates, frequencies, directions, header text (no values)
  std::vector<float> xp, yp, xc, yc;  // diagnostics: problem and computational coordinates
  // static branch census (counts over locations)
  int64_t n_static_exc = 0, n_static_nodata = 0, n_ip_zeroed = 0, n_sp_zeroed = 0, n_sp_divide = 0;
};

// Builds the plan; "" or an error. Refuses (fail closed) what is not validated: OPTG != 1, ONED,
// obstacles, nonstationary output, repeating grids, INRHOG = 1, DEC_SPEC != 4, MDC > 200, and more
// output locations than SWAN's I6 ASCII header may hold (kMaxAsciiLoc = 999,999).
std::string build_plan(const ParentGrid& g, const NestGridSpec& n, NestPlan* out);

// Arbitrary-point 2-D spectral output plan (SWAN POINTS 'sname' + SPECOUT 'sname' SPEC2D ABS|REL,
// swanpre2.ftn:536-600,1873-1976; REFIXY swanser.ftn:188-309; SWSPEC/SWCMSP swanout2.ftn:1719-2418).
//   xy         interleaved (x0, y0, x1, y1, ...) in problem coordinates (double, as REFIXY reads),
//              xy.size() == 2*n with 1 <= n <= kMaxAsciiLoc (999,999), all finite.
//   freq_kind  kAFreq (SPECOUT SPEC2D ABS, SWAN default) or kRFreq (SPECOUT SPEC2D REL).
//              Fails closed on kAFreq with g.icur != 0 (Doppler-shift SWCMSP branch not ported),
//              or when any of have_{inrhog,dec_spec,ovexcv,xoffs,yoffs,bnaut} is false.
std::string build_plan_points(const ParentGrid& g, const std::vector<double>& xy, FreqKind freq_kind, NestPlan* out);

// Parses a SWAN POINTS ... FILE coordinate file strictly matching the one-pair-per-record subset of
// Fortran REFIXY (`READ (NDS, *, END=10, ERR=20) XTMP, YTMP`, swanser.ftn:279):
//   - Blank lines (spaces/tabs/\r only) are skipped (matches Fortran list-directed READ).
//   - Every non-blank line MUST contain exactly two whitespace-separated finite decimal coordinates
//     (allowing Fortran D/d exponents). Lines with 1 or >= 3 tokens (where Fortran REFIXY silently
//     discards trailing values or merges records) and comment lines ('$', '!', '#', which Fortran
//     REFIXY rejects with ERR=20) are refused fail-closed.
//   - Also refuses control/NUL bytes, malformed/non-finite tokens, empty input, or > kMaxAsciiLoc points.
bool parse_points_file(const std::string& text, std::vector<double>* xy, std::string* err);

// Raw extraction result (what the device produces): per location status, FACTOR as WRSPEC computes it,
// values = NINT(ACLOC/EFAC) as REAL in file order [MSC][MDC]. Rows that are not kFactor are all zero.
struct ExtractRaw {
  std::vector<int32_t> status;
  std::vector<float> facout;
  std::vector<float> values;
  int64_t nonfinite = 0;  // locations whose spectrum had a non-finite value (extraction fails)
  // dynamic branch census
  // dynamic branch census by exact reason (host diagnostics; the results come from point_status alone):
  // NODATA from SWIPOL static exception / SWIPOL dry corner / SWIPOL SUMWW <= 0.1 / interpolated DEP <= 0 /
  // SWCMSP-SWOINA static (range, land) / SWOINA dry corner (shadowed by SWIPOL's dry test in practice)
  int64_t n_ip_static = 0, n_ip_dry = 0, n_ip_sumww = 0, n_dep_le0 = 0, n_sp_static = 0, n_sp_dry = 0;
  int64_t n_zero = 0, n_factor = 0, n_negative = 0;
  void clear_census();
  // with_values = false: status/FACTOR only (the CUDA path keeps the values on the device)
  void resize(int32_t mip, int64_t nbin, bool with_values = true);
};

// ac2 = AC2(MDC,MSC,MCGRD), dep2 = COMPDA(:,JDP2) of one case.
void extract_cpu(const NestPlan& p, const float* ac2, const float* dep2, ExtractRaw* raw);
// status/FACTOR only → NestBnd with zero values (device-resident values stay on the device)
std::string finalize_head(const NestPlan& p, const std::vector<int32_t>& status, const std::vector<float>& facout,
                          int64_t nonfinite, NestBnd* out);
// raw → NestBnd; fails on non-finite spectra or inconsistent raw data.
std::string finalize(const NestPlan& p, const ExtractRaw& raw, NestBnd* out);

// --- inputs from SWAN's own files ------------------------------------------------------------------
// Front-end capsule (swangpu SWG_CAPSULE): grid scalars, KGRPNT, SPCSIG, SPCDIR, XCGRID/YCGRID,
// DEP2 = COMPDA(:,JDP2). The bytes variant parses a capsule already read (confined I/O in swg-serve).
std::string parent_from_capsule(const std::string& path, ParentGrid* g, std::vector<float>* dep2);
std::string parent_from_capsule_bytes(std::vector<uint8_t> bytes, const std::string& name, ParentGrid* g,
                                      std::vector<float>* dep2);
// UNFORMATTED hotfile (BACKUP swanpre1.ftn:6896-6945, stationary structured): VERTXT/PROJID/PROJNR,
// OPTG, grid dims, the coordinate records, the frequency and direction axes, KGRPNT and
// AC2(MDC,MSC,MCGRD) (rows with INDX = 1 are not in the file and stay 0). Nothing is discarded: the
// parent loader binds every header record to the capsule (check_hotfile_binding).
struct HotFile {
  std::string vertxt, projid, projnr;
  int32_t nstatm = 0, optg = 0;
  int32_t mxc = 0, myc = 0, msc = 0, mdc = 0;
  std::vector<float> xy;       // [MXC*MYC][2] in file order (DO IX, DO IY): XCGRID+XOFFS, YCGRID+YOFFS (REAL)
  std::vector<float> freq_hz;  // [MSC] SPCSIG(IS)/PI2 (REAL)
  std::vector<float> dir_deg;  // [MDC] SPCDIR(ID,1)*180./PI (REAL)
  std::vector<int32_t> kgrpnt;
  std::vector<float> ac2;  // [mcgrd][mdc*msc]
};
std::string read_hotfile(const std::string& path, int32_t mcgrd, HotFile* out);
std::string read_hotfile_fp(std::FILE* f, const std::string& name, int32_t mcgrd, HotFile* out);  // f stays open
// The hotfile belongs to this capsule and these XOFFS/YOFFS (g.xoffs/g.yoffs set by the caller): OPTG,
// MXC, MYC, MSC, MDC, KGRPNT equal, and every coordinate, frequency and direction record bitwise equal to
// what BACKUP writes from the capsule's arrays with SWAN's own REAL arithmetic:
//   XCGRID(IX,IY)+XOFFS, YCGRID(IX,IY)+YOFFS (swanpre1.ftn:6912; the EXCFLD(8/9) branch :6907-6909 is the
//   curvilinear exception value, OPTG = 1 keeps the default -1.E20, swanmain.ftn:1319: a grid point equal to
//   it fails the check = fail closed), SPCSIG(IS)/PI2 with PI2 = 2.*PI (:6928, swanmain.ftn:1273),
//   SPCDIR(ID,1)*180./PI evaluated left to right (:6932).
// "" when bound, otherwise the first difference.
std::string check_hotfile_binding(const ParentGrid& g, const HotFile& h);

// libgcc __powisf2 (gfortran lowers REAL**INTEGER to it): the exact float SWAN gets for 10.**(-n)
float powisf2(float x, int32_t m);

}  // namespace nest
}  // namespace swg
