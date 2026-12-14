// Parent → nest boundary handoff: plan builder, CPU reference extractor, SWAN file loaders.
// Lane m1b-canairy-serve. Every float expression follows the cited Fortran operation by operation
// (default REAL = float, -ffp-contract=off, SSE: no excess precision).
#include "nest/nest_handoff.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "capsule/capsule.h"

extern "C" void sincosf(float x, float* s, float* c);  // glibc; gfortran -O fuses COS/SIN of one argument

namespace swg {
namespace nest {

float powisf2(float x, int32_t m) {
  // libgcc2.c __powisf2 (GCC 14), the callee of gfortran's REAL**INTEGER (verified: `call __powisf2`)
  uint32_t n = m < 0 ? 0u - static_cast<uint32_t>(m) : static_cast<uint32_t>(m);
  float y = (n % 2u) ? x : 1.0f;
  while (n >>= 1) {
    x = x * x;
    if (n % 2u) y = y * x;
  }
  return m < 0 ? 1.0f / y : y;
}

void ExtractRaw::resize(int32_t mip, int64_t nbin, bool with_values) {
  status.assign(static_cast<size_t>(mip), kNoData);
  facout.assign(static_cast<size_t>(mip), 0.0f);
  values.assign(with_values ? static_cast<size_t>(int64_t(mip) * nbin) : size_t(0), 0.0f);
  clear_census();
}
void ExtractRaw::clear_census() {
  nonfinite = n_ip_static = n_ip_dry = n_ip_sumww = n_dep_le0 = n_sp_static = n_sp_dry = 0;
  n_zero = n_factor = n_negative = 0;
}

namespace {
int32_t fnint(float x) { return static_cast<int32_t>(std::lround(x)); }  // NINT (lroundf)
// Fortran INT(): truncation toward zero
int32_t fint(float x) { return static_cast<int32_t>(x); }
std::string fmt(const char* f, double v) {
  char buf[96];
  std::snprintf(buf, sizeof buf, f, v);
  return buf;
}

// Strict decimal floating-point parser for Fortran list-directed DOUBLE PRECISION tokens
// (REFIXY swanser.ftn:279). Accepts [+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eEdD][+-]?[0-9]+)?;
// rejects hex floats, NaN/Inf, commas, trailing garbage, and overflow/underflow.
bool parse_decimal_f64(const std::string& tok, double* out) {
  if (tok.empty()) return false;
  size_t i = 0;
  const size_t n = tok.size();
  if (tok[i] == '+' || tok[i] == '-') ++i;
  size_t digits = 0;
  while (i < n && std::isdigit(static_cast<unsigned char>(tok[i]))) {
    ++i;
    ++digits;
  }
  if (i < n && tok[i] == '.') {
    ++i;
    while (i < n && std::isdigit(static_cast<unsigned char>(tok[i]))) {
      ++i;
      ++digits;
    }
  }
  if (digits == 0) return false;
  std::string norm = tok;
  if (i < n && (tok[i] == 'e' || tok[i] == 'E' || tok[i] == 'd' || tok[i] == 'D')) {
    norm[i] = 'e';
    ++i;
    if (i < n && (tok[i] == '+' || tok[i] == '-')) ++i;
    size_t edigits = 0;
    while (i < n && std::isdigit(static_cast<unsigned char>(tok[i]))) {
      ++i;
      ++edigits;
    }
    if (edigits == 0) return false;
  }
  if (i != n) return false;
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(norm.c_str(), &end);
  if (errno != 0 || !end || *end != '\0' || !std::isfinite(v)) return false;
  *out = v;
  return true;
}

// Shared plan builder for both NGRID/NESTOUT (PSTYPE='N', RTYPE='SPRC') and POINTS/SPECOUT
// (PSTYPE='P', RTYPE='SPEC' or 'SPRC'). Provenance: SWOEXC swanout1.ftn:1393-1417,
// SWIPOL swanout1.ftn:2989-3036, SWSPEC/SWCMSP swanout2.ftn:1719-2418, SWOINA swanout1.ftn:5051-5124.
std::string build_plan_core(const ParentGrid& g, const std::vector<float>& xp, const std::vector<float>& yp,
                            FreqKind freq_kind, const char* tag, const char* producer, NestPlan* out) {
  const std::string pre = std::string(tag) + ": ";
  if (!out) return pre + "null output";
  if (freq_kind != kRFreq && freq_kind != kAFreq) return pre + "invalid frequency kind";
  // ---- admission (fail closed on everything the oracle tests do not exercise)
  if (g.optg != 1) return pre + "only regular grids (OPTG=1) are supported";
  if (g.oned) return pre + "1-D computations are not supported (SWAN refuses NEST with ONED)";
  if (g.numobs > 0) return pre + "obstacles (CROSS) are not supported";
  if (g.nstatm != 0) return pre + "nonstationary output (TIME blocks) is not supported";
  if (g.kreptx != 0) return pre + "repeating grids (KREPTX) are not supported";
  if (g.inrhog != 0) return pre + "INRHOG=1 (energy densities) is not validated";
  if (g.dec_spec != 4) return pre + "only the default spectral output precision (NDEC=4) is supported";
  if (freq_kind == kAFreq && g.icur != 0)
    return pre + "ABS frequency (OTYPE=-2) with currents (ICUR != 0) is not supported";
  if (g.mxc < 2 || g.myc < 2 || g.mcgrd < 2 || g.mdc < 1 || g.msc < 1) return pre + "bad grid dimensions";
  if (g.msc > kMaxMsc) return pre + "MSC exceeds kMaxMsc";
  if (g.mdc > 200) return pre + "MDC > 200 (format reversion) is not supported";
  if (int64_t(g.mxc) * g.myc != int64_t(g.kgrpnt.size())) return pre + "KGRPNT size";
  if (g.spcsig.size() != static_cast<size_t>(g.msc) || g.spcdir1.size() != static_cast<size_t>(g.mdc))
    return pre + "SPCSIG/SPCDIR size";
  for (int32_t k : g.kgrpnt)
    if (k < 1 || k > g.mcgrd) return pre + "KGRPNT value out of [1, MCGRD]";
  if (!(g.dx > 0.0f) || !(g.dy > 0.0f) || !std::isfinite(g.dx) || !std::isfinite(g.dy) || !std::isfinite(g.pi) ||
      !(g.pi > 0.0f))
    return pre + "bad DX/DY/PI";
  if (!std::isfinite(g.xpc) || !std::isfinite(g.ypc) || !std::isfinite(g.alpc) || !std::isfinite(g.dnorth) ||
      !std::isfinite(g.depmin) || !std::isfinite(g.xoffs) || !std::isfinite(g.yoffs) || !std::isfinite(g.ovexcv1) ||
      !std::isfinite(g.ovexcv2) || !std::isfinite(g.ovexcv4) || !std::isfinite(g.ovexcv22))
    return pre + "non-finite ParentGrid scalar";
  if (xp.empty() || xp.size() != yp.size()) return pre + "no output locations";
  if (xp.size() > static_cast<size_t>(kMaxAsciiLoc))
    return pre + std::to_string(xp.size()) + " output locations (exceeds SWAN I6 ASCII limit " +
           std::to_string(kMaxAsciiLoc) + ")";
  const int32_t mip = static_cast<int32_t>(xp.size());
  if (int64_t(mip) * int64_t(g.msc) * int64_t(g.mdc) > kMaxValues)
    return pre + "n_loc*msc*mdc exceeds kMaxValues";

  NestPlan p;
  p.mip = mip;
  p.mcgrd = g.mcgrd;
  p.mdc = g.mdc;
  p.msc = g.msc;
  p.spcsig = g.spcsig;
  p.sc.depmin = g.depmin;
  p.sc.ovexcv4 = g.ovexcv4;
  p.sc.ofac = 1.0f;  // INRHOG = 0 (swanout2.ftn:1889-1893)
  p.sc.pow10dec = powisf2(10.0f, -g.dec_spec);
  p.sc.pi = g.pi;
  p.sc.mdc = g.mdc;
  p.sc.msc = g.msc;

  // ---- SWOEXC swanout1.ftn:1393-1417 (OPTG = 1), transformation swanmain.ftn:3963-3966
  float sinpc = 0.0f, cospc = 0.0f;
  sincosf(g.alpc, &sinpc, &cospc);
  const float xcp = -(g.xpc * cospc) - g.ypc * sinpc;
  const float ycp = g.xpc * sinpc - g.ypc * cospc;
  std::vector<float> xc(static_cast<size_t>(mip)), yc(static_cast<size_t>(mip));
  for (int32_t ip = 0; ip < mip; ++ip) {
    const size_t u = static_cast<size_t>(ip);
    if (!std::isfinite(xp[u]) || !std::isfinite(yp[u]))
      return pre + "non-finite output coordinate at location " + std::to_string(ip + 1);
    float x = (xcp + xp[u] * cospc + yp[u] * sinpc) / g.dx;
    xc[u] = x - static_cast<float>(g.mxf) + 1.0f;
    float y = (ycp - xp[u] * sinpc + yp[u] * cospc) / g.dy;
    yc[u] = y - static_cast<float>(g.myf) + 1.0f;
    if (!std::isfinite(xc[u]) || !std::isfinite(yc[u]))
      return pre + "non-finite computational coordinate at location " + std::to_string(ip + 1);
  }

  auto kg = [&](int32_t jx, int32_t jy) -> int32_t {  // KGRPNT(JX,JY), 1-based arguments
    return g.kgrpnt[static_cast<size_t>(int64_t(jx - 1) + int64_t(jy - 1) * g.mxc)];
  };
  auto in_range = [&](int32_t jx, int32_t jy) { return jx >= 1 && jx <= g.mxc && jy >= 1 && jy <= g.myc; };

  p.pts.assign(static_cast<size_t>(mip), PlanPoint{});
  const float xc_hi = static_cast<float>(g.mxc) + 1.0f;
  const float yc_hi = static_cast<float>(g.myc) + 1.0f;
  for (int32_t ip = 0; ip < mip; ++ip) {
    PlanPoint& q = p.pts[static_cast<size_t>(ip)];
    std::memset(&q, 0, sizeof q);
    const float XC = xc[static_cast<size_t>(ip)], YC = yc[static_cast<size_t>(ip)];
    // ---- SWIPOL swanout1.ftn:2989-3036 (guard high bound before fint to avoid signed int32 UB)
    if (XC <= -0.5f || YC <= -0.5f || XC > xc_hi || YC > yc_hi) {
      q.ip_static_exc = 1;
    } else {
      bool outsid = false;
      int32_t jx1 = fint(XC + 3.001f) - 2, jx2 = jx1 + 1;
      const float sx2 = XC + 1.0f - static_cast<float>(jx1), sx1 = 1.0f - sx2;
      if (jx1 < 0) outsid = true;
      if (jx1 > g.mxc) outsid = true;
      if (jx1 == g.mxc) jx2 = g.mxc;
      if (jx1 == 0) jx1 = 1;
      int32_t jy1 = fint(YC + 3.001f) - 2, jy2 = jy1 + 1;
      const float sy2 = YC + 1.0f - static_cast<float>(jy1), sy1 = 1.0f - sy2;
      if (jy1 < 0) outsid = true;
      if (jy1 > g.myc) outsid = true;
      if (jy1 == g.myc) jy2 = g.myc;
      if (jy1 == 0) jy1 = 1;
      if (outsid) {
        q.ip_static_exc = 1;
      } else {
        const int32_t jx[4] = {jx1, jx2, jx1, jx2}, jy[4] = {jy1, jy1, jy2, jy2};
        double ww[4] = {static_cast<double>(sx1 * sy1), static_cast<double>(sx2 * sy1), static_cast<double>(sx1 * sy2),
                        static_cast<double>(sx2 * sy2)};
        double sum = 0.0;
        for (int jc = 0; jc < 4; ++jc) {
          if (!in_range(jx[jc], jy[jc])) return pre + "SWIPOL corner outside KGRPNT (location " + std::to_string(ip + 1) + ")";
          const int32_t indx = kg(jx[jc], jy[jc]);
          q.ip_indx[jc] = indx - 1;
          if (ww[jc] < static_cast<double>(0.01f)) {
            ww[jc] = 0.0;
            ++p.n_ip_zeroed;
          } else if (indx <= 1) {
            ww[jc] = 0.0;
            ++p.n_ip_zeroed;
          } else {
            q.ip_chk[jc] = 1;  // DEP2(INDX).LE.DEPMIN → OUTSID (dynamic)
          }
          q.ip_ww[jc] = ww[jc];
          sum = sum + ww[jc];  // SUM(WW(1:4))
        }
        q.ip_sumww = sum;
      }
    }
    // ---- SWCMSP swanout2.ftn:2257-2263 range test (KREPTX = 0)
    bool nodata = false;
    if (XC < -0.01f) nodata = true;
    if (XC > static_cast<float>(g.mxc - 1) + 0.01f) nodata = true;
    if (YC < -0.01f) nodata = true;
    if (YC > static_cast<float>(g.myc - 1) + 0.01f) nodata = true;
    if (!nodata) {
      // ---- SWOINA swanout1.ftn:5051-5124
      int32_t jx1 = fint(XC + 3.0f) - 2, jx2 = jx1 + 1;
      float sx2 = XC + 1.0f - static_cast<float>(jx1), sx1 = 1.0f - sx2;
      if (sx1 < 0.01f || jx1 == 0) {
        sx1 = 0.0f;
        sx2 = 1.0f;
        jx1 = jx1 > 1 ? jx1 : 1;
      }
      if (sx2 < 0.01f || jx1 == g.mxc) {
        sx2 = 0.0f;
        sx1 = 1.0f;
        jx2 = jx2 < g.mxc ? jx2 : g.mxc;
      }
      int32_t jy1 = fint(YC + 3.0f) - 2, jy2 = jy1 + 1;
      float sy2 = YC + 1.0f - static_cast<float>(jy1), sy1 = 1.0f - sy2;
      if (sy1 < 0.01f || jy1 == 0) {
        sy1 = 0.0f;
        sy2 = 1.0f;
        jy1 = jy1 > 1 ? jy1 : 1;
      }
      if (sy2 < 0.01f || jy1 == g.myc) {
        sy2 = 0.0f;
        sy1 = 1.0f;
        jy2 = jy2 < g.myc ? jy2 : g.myc;
      }
      const int32_t jx[4] = {jx1, jx2, jx1, jx2}, jy[4] = {jy1, jy1, jy2, jy2};
      float ww[4] = {sx1 * sy1, sx2 * sy1, sx1 * sy2, sx2 * sy2};
      float sum = 0.0f;
      for (int jc = 0; jc < 4; ++jc) {
        if (!in_range(jx[jc], jy[jc])) return pre + "SWOINA corner outside KGRPNT (location " + std::to_string(ip + 1) + ")";
        const int32_t indx = kg(jx[jc], jy[jc]);
        q.sp_indx[jc] = indx - 1;
        if (ww[jc] < 0.01f) {
          ww[jc] = 0.0f;
          ++p.n_sp_zeroed;
        } else if (indx <= 1) {
          ww[jc] = 0.0f;
          ++p.n_sp_zeroed;
        } else {
          q.sp_chk[jc] = 1;  // DEPXY(INDX).LE.DEPMIN → EXCPT (dynamic)
        }
        q.sp_ww[jc] = ww[jc];
        sum = sum + ww[jc];
      }
      q.sp_sumww = sum;
      if (!(sum > 0.01f)) nodata = true;  // SUMWW.GT.0.01 else EXCPT swanout1.ftn:5103,5121
      else if (sum < 0.999999f) ++p.n_sp_divide;
    }
    q.sp_static_nodata = nodata ? 1 : 0;
    if (q.ip_static_exc) ++p.n_static_exc;
    if (nodata) ++p.n_static_nodata;
  }

  // ---- file-equivalent header (SWSPEC swanout2.ftn:1906-1975), values as a reader gets them
  const float pi2 = 2.0f * g.pi;  // PI2 = 2.*PI swanmain.ftn:1273
  NestBnd& h = p.header;
  h.resize(mip, g.msc, g.mdc);
  h.coord_kind = g.kspher ? kLonLat : kLocations;
  h.freq_kind = freq_kind;  // SPRC -> RFREQ (NESTOUT / SPECOUT REL), SPEC -> AFREQ (SPECOUT ABS)
  h.dir_kind = g.bnaut ? kNDir : kCDir;
  h.quant_kind = kVaDens;
  h.exc_value = g.ovexcv22;
  {
    // E14.4 text → REAL as list-directed READ gives it; fail closed if OVEXCV(22) overflows E14.4
    const std::string t = fortran_e(static_cast<double>(g.ovexcv22), 14, 4);
    if (t.find('*') != std::string::npos) return pre + "OVEXCV(22) is not representable as E14.4";
    h.exc_value = std::strtof(t.c_str(), nullptr);
    if (!std::isfinite(h.exc_value)) return pre + "OVEXCV(22) is not finite";
  }
  h.head_line = std::string("SWAN   1") + std::string(32, ' ') + "Swan standard spectral file, version";
  h.comments = {"$   Data produced by SWAN version " + g.vertxt, "$   Project: " + g.projid + ";  run number: " + g.projnr};
  const char* cf = g.kspher ? "%12.6f" : "%14.4f";
  const size_t cw = g.kspher ? 12u : 14u;
  for (int32_t ip = 0; ip < mip; ++ip) {
    const size_t u = static_cast<size_t>(ip);
    // SWOEXD swanout1.ftn:2853-2862: VOQ(IP,1) = XP + XOFFS unless EQREAL(XP, OVEXCV(1)); written DBLE()
    const float vx = eqreal(xp[u], g.ovexcv1) ? xp[u] : xp[u] + g.xoffs;
    const float vy = eqreal(yp[u], g.ovexcv2) ? yp[u] : yp[u] + g.yoffs;
    if (!std::isfinite(vx) || !std::isfinite(vy))
      return pre + "non-finite output coordinate at location " + std::to_string(ip + 1);
    const std::string sx = fmt(cf, static_cast<double>(vx));
    const std::string sy = fmt(cf, static_cast<double>(vy));
    if (sx.size() != cw || sy.size() != cw)
      return pre + "coordinate at location " + std::to_string(ip + 1) + " exceeds SWAN ASCII field width";
    h.xy[2 * u] = std::strtod(sx.c_str(), nullptr);
    h.xy[2 * u + 1] = std::strtod(sy.c_str(), nullptr);
  }
  for (int32_t is = 0; is < g.msc; ++is)
    h.freq_hz[static_cast<size_t>(is)] =
        std::strtof(fmt("%10.4f", static_cast<double>(g.spcsig[static_cast<size_t>(is)] / pi2)).c_str(), nullptr);
  for (int32_t id = 0; id < g.mdc; ++id) {
    const float d = g.spcdir1[static_cast<size_t>(id)];
    const float deg = g.bnaut ? 180.0f + g.dnorth - d * 180.0f / g.pi : d * 180.0f / g.pi;
    h.dir_deg[static_cast<size_t>(id)] = std::strtof(fmt("%10.4f", static_cast<double>(deg)).c_str(), nullptr);
  }
  h.values.clear();  // the header carries no spectra (finalize adds them; device values stay on the device)
  h.values.shrink_to_fit();
  h.producer = producer;
  h.source = g.source;
  p.xp = xp;
  p.yp = yp;
  p.xc = xc;
  p.yc = yc;
  *out = std::move(p);
  return "";
}
}  // namespace

bool parse_points_file(const std::string& text, std::vector<double>* xy, std::string* err) {
  auto fail = [&](const std::string& msg) {
    if (xy) xy->clear();
    if (err) *err = msg;
    return false;
  };
  if (!xy) return fail("parse_points_file: null output");
  xy->clear();
  if (err) err->clear();
  std::vector<double> vals;
  size_t pos = 0;
  size_t line_no = 0;
  const size_t n = text.size();
  // Strict one-pair-per-record subset of SWAN 41.51 REFIXY (swanser.ftn:279: READ(NDS,*) XTMP, YTMP).
  // Blank lines are skipped (matches Fortran); every non-blank line MUST have exactly 2 finite decimal
  // coordinates (comments '$','!','#' and multi-pair or 1-token lines are refused fail-closed).
  while (pos < n) {
    ++line_no;
    size_t nl = text.find('\n', pos);
    if (nl == std::string::npos) nl = n;
    for (size_t k = pos; k < nl; ++k) {
      const unsigned char c = static_cast<unsigned char>(text[k]);
      if (c == 0 || (c < 0x20 && c != '\t' && c != '\r') || c == 0x7f)
        return fail("points file line " + std::to_string(line_no) + ": control character");
    }
    double pair[2] = {0.0, 0.0};
    int count = 0;
    size_t k = pos;
    while (k < nl) {
      while (k < nl && (text[k] == ' ' || text[k] == '\t' || text[k] == '\r')) ++k;
      if (k >= nl) break;
      const size_t s = k;
      while (k < nl && text[k] != ' ' && text[k] != '\t' && text[k] != '\r') ++k;
      if (count >= 2)
        return fail("points file line " + std::to_string(line_no) +
                    ": expected exactly 2 coordinates per record (SWAN REFIXY discards trailing values)");
      const std::string tok = text.substr(s, k - s);
      if (!parse_decimal_f64(tok, &pair[count]))
        return fail("points file line " + std::to_string(line_no) + ": invalid coordinate '" + tok + "'");
      ++count;
    }
    if (count == 1)
      return fail("points file line " + std::to_string(line_no) + ": expected 2 coordinates on record, got 1");
    if (count == 2) {
      if (vals.size() >= static_cast<size_t>(kMaxAsciiLoc) * 2u)
        return fail("points file exceeds SWAN I6 ASCII limit (" + std::to_string(kMaxAsciiLoc) + ")");
      vals.push_back(pair[0]);
      vals.push_back(pair[1]);
    }
    pos = nl < n ? nl + 1 : n;
  }
  if (vals.empty()) return fail("points file contains no coordinates");
  *xy = std::move(vals);
  return true;
}

std::string build_plan(const ParentGrid& g, const NestGridSpec& n, NestPlan* out) {
  if (n.mxn < 1 || n.myn < 1 || int64_t(n.mxn) + n.myn > 5000000) return "NESTOUT handoff: bad MXN/MYN";
  if (2 * (int64_t(n.mxn) + n.myn) > kMaxAsciiLoc)
    return "NESTOUT handoff: " + std::to_string(2 * (int64_t(n.mxn) + n.myn)) +
           " output locations (exceeds SWAN I6 ASCII limit " + std::to_string(kMaxAsciiLoc) + ")";
  if (!std::isfinite(n.xpn) || !std::isfinite(n.ypn) || !std::isfinite(n.alpn) || !std::isfinite(n.xlenn) ||
      !std::isfinite(n.ylenn))
    return "NESTOUT handoff: NGRID values not finite";
  if (!std::isfinite(g.pi) || !std::isfinite(g.xoffs) || !std::isfinite(g.yoffs))
    return "NESTOUT handoff: bad PI/XOFFS/YOFFS";

  // ---- NGRID output points, SWREPS swanpre2.ftn:902-947 (READXY swanser.ftn:150-187)
  auto readxy = [&](double v, float off) -> float {
    if (!eqreal(off, static_cast<float>(v))) return static_cast<float>(v - static_cast<double>(off));
    return 0.0f;  // OPTG = 1
  };
  const float xpcn = readxy(n.xpn, g.xoffs), ypcn = readxy(n.ypn, g.yoffs);
  const float pi2 = 2.0f * g.pi;  // PI2 = 2.*PI swanmain.ftn:1273
  const float altnp = n.alpn / 360.0f;
  const float ang = pi2 * (altnp - static_cast<float>(fnint(altnp)));
  std::vector<float> xp, yp;
  xp.reserve(2 * static_cast<size_t>(n.mxn + n.myn));
  yp.reserve(xp.capacity());
  float xf = xpcn, yf = ypcn;
  for (int i = 1; i <= 4; ++i) {
    int32_t inte = n.mxn;
    float alon = n.xlenn;
    const float angle = ang + pi2 * (90.0f * static_cast<float>(i - 1)) / 360.0f;
    if (i == 2 || i == 4) {
      inte = n.myn;
      alon = n.ylenn;
    }
    const float xi = xf, yi = yf;
    float sa = 0.0f, ca = 0.0f;
    sincosf(angle, &sa, &ca);
    xf = xi + alon * ca;
    yf = yi + alon * sa;
    for (int32_t kk = 1; kk <= inte; ++kk) {
      xp.push_back(xi + static_cast<float>(kk) * (xf - xi) / static_cast<float>(inte));
      yp.push_back(yi + static_cast<float>(kk) * (yf - yi) / static_cast<float>(inte));
    }
  }
  return build_plan_core(g, xp, yp, kRFreq, "NESTOUT handoff",
                         "swg nest_handoff (SWAN 41.51 SWOUTP/SWSPEC/SWCMSP/SWOINA/WRSPEC)", out);
}

std::string build_plan_points(const ParentGrid& g, const std::vector<double>& xy, FreqKind freq_kind, NestPlan* out) {
  if (!g.have_inrhog) return "SPECOUT handoff: ParentGrid missing INRHOG attestation (regenerate capsule with current swghost)";
  if (!g.have_dec_spec) return "SPECOUT handoff: ParentGrid missing DEC_SPEC attestation (regenerate capsule with current swghost)";
  if (!g.have_ovexcv) return "SPECOUT handoff: ParentGrid missing OVEXCV(1,2,4,22) attestation (regenerate capsule with current swghost)";
  if (!g.have_xoffs || !g.have_yoffs) return "SPECOUT handoff: ParentGrid missing XOFFS/YOFFS attestation";
  if (!g.have_bnaut) return "SPECOUT handoff: ParentGrid missing BNAUT attestation";
  if (xy.empty() || (xy.size() % 2u) != 0u)
    return "SPECOUT handoff: xy must contain an even, non-zero count of coordinates";
  const size_t n = xy.size() / 2u;
  if (n > static_cast<size_t>(kMaxAsciiLoc))
    return "SPECOUT handoff: " + std::to_string(n) + " output locations (exceeds SWAN I6 ASCII limit " +
           std::to_string(kMaxAsciiLoc) + ")";
  if (!std::isfinite(g.xoffs) || !std::isfinite(g.yoffs)) return "SPECOUT handoff: non-finite XOFFS/YOFFS";

  // ---- POINTS output coordinates, SWREPS swanpre2.ftn:536-600 + REFIXY swanser.ftn:279-298
  auto readxy = [&](double v, float off) -> float {
    if (!eqreal(off, static_cast<float>(v))) return static_cast<float>(v - static_cast<double>(off));
    return 0.0f;  // OPTG = 1
  };
  std::vector<float> xp(n), yp(n);
  for (size_t i = 0; i < n; ++i) {
    const double x = xy[2 * i], y = xy[2 * i + 1];
    if (!std::isfinite(x) || !std::isfinite(y))
      return "SPECOUT handoff: non-finite coordinate at location " + std::to_string(i + 1);
    const float xf = readxy(x, g.xoffs);
    const float yf = readxy(y, g.yoffs);
    if (!std::isfinite(xf) || !std::isfinite(yf))
      return "SPECOUT handoff: coordinate overflows float at location " + std::to_string(i + 1);
    xp[i] = xf;
    yp[i] = yf;
  }
  return build_plan_core(g, xp, yp, freq_kind, "SPECOUT handoff",
                         "swg nest_handoff (SWAN 41.51 SWREPS/REFIXY/SWOUTP/SWSPEC/SWCMSP/SWOINA/WRSPEC)", out);
}

void extract_cpu(const NestPlan& p, const float* ac2, const float* dep2, ExtractRaw* raw) {
  const int64_t nbin = int64_t(p.mdc) * p.msc;
  if (raw->status.size() != static_cast<size_t>(p.mip) || raw->values.size() != static_cast<size_t>(int64_t(p.mip) * nbin))
    raw->resize(p.mip, nbin);
  raw->clear_census();
  std::vector<float> ecll(static_cast<size_t>(nbin));
  for (int32_t ip = 0; ip < p.mip; ++ip) {
    const PlanPoint& q = p.pts[static_cast<size_t>(ip)];
    float* row = raw->values.data() + int64_t(ip) * nbin;
    float dep = 0.0f;
    int32_t st = point_status(q, dep2, p.sc, &dep);
    float fo = 0.0f;
    if (st == kNoData) {
      bool ip_dry = false, sp_dry = false;
      for (int jc = 0; jc < 4; ++jc) {
        ip_dry = ip_dry || (q.ip_chk[jc] && dep2[q.ip_indx[jc]] <= p.sc.depmin);
        sp_dry = sp_dry || (q.sp_chk[jc] && dep2[q.sp_indx[jc]] <= p.sc.depmin);
      }
      if (q.ip_static_exc) ++raw->n_ip_static;
      else if (eqreal(dep, p.sc.ovexcv4)) ++(ip_dry ? raw->n_ip_dry : raw->n_ip_sumww);
      else if (dep <= 0.0f) ++raw->n_dep_le0;
      else if (q.sp_static_nodata) ++raw->n_sp_static;
      else if (sp_dry) ++raw->n_sp_dry;
    } else {
      float m = 0.0f;  // EFAC = 0. swanser.ftn:5554
      bool bad = false;
      for (int64_t b = 0; b < nbin; ++b) {
        const float e = bin_energy(q, ac2, nbin, b, p.spcsig[static_cast<size_t>(b / p.mdc)], p.sc.ofac);
        if (!std::isfinite(e)) bad = true;
        ecll[static_cast<size_t>(b)] = e;
        const float t = efac_term(e);
        m = t > m ? t : m;  // EFAC = MAX(EFAC, ...)
      }
      if (bad) {
        ++raw->nonfinite;
        st = kNoData;  // reported as an extraction failure by finalize(); never written out
      } else if (m <= 1.e-10f) {
        st = kZero;
        ++raw->n_zero;
      } else {
        const float efac = efac_scale(m, p.sc);
        fo = factor_out(efac, p.sc);
        for (int64_t b = 0; b < nbin; ++b) {
          const float v = quantize(ecll[static_cast<size_t>(b)], efac);
          if (v < 0.0f) ++raw->n_negative;
          row[value_index(b % p.mdc, b / p.mdc, p.mdc, p.msc)] = v;
        }
        ++raw->n_factor;
      }
    }
    if (st != kFactor) {
#if SWG_NEST_MUTANT == 4
      // MUTANT 4: cross-job state bleed (rows that are not FACTOR keep the previous job's values)
#else
      for (int64_t b = 0; b < nbin; ++b) row[b] = 0.0f;
#endif
    }
    raw->status[static_cast<size_t>(ip)] = st;
    raw->facout[static_cast<size_t>(ip)] = fo;
  }
}

std::string finalize_head(const NestPlan& p, const std::vector<int32_t>& status, const std::vector<float>& facout,
                          int64_t nonfinite, NestBnd* out) {
  if (nonfinite > 0)
    return "NESTOUT handoff: " + std::to_string(nonfinite) + " location(s) with a non-finite spectrum (parent state invalid)";
  if (status.size() != static_cast<size_t>(p.mip) || facout.size() != static_cast<size_t>(p.mip))
    return "NESTOUT handoff: raw result has the wrong size";
  NestBnd b = p.header;
  for (int32_t ip = 0; ip < p.mip; ++ip) {
    const size_t u = static_cast<size_t>(ip);
    const int32_t st = status[u];
    if (st != kFactor && st != kZero && st != kNoData) return "NESTOUT handoff: invalid status from the extractor";
    b.status[u] = st;
    if (st == kFactor) {
      if (!std::isfinite(facout[u]) || !(facout[u] > 0.0f)) return "NESTOUT handoff: invalid FACTOR from the extractor";
      int32_t dg = 0, ex = 0;
      e8_digits(facout[u], &dg, &ex);  // WRITE (NREF, '(E18.8)') EFAC*2*PI**2/180 (swanser.ftn:5571)
      b.fac_digits[u] = dg;
      b.fac_e10[u] = ex;
      b.rfac[u] = e8_value(dg, ex);  // READ (NDSD, *) RFAC (swanmain.ftn:8187)
    } else {
      b.rfac[u] = 0.0f;
      b.fac_digits[u] = 0;
      b.fac_e10[u] = 0;
    }
  }
  *out = std::move(b);
  return "";
}

std::string finalize(const NestPlan& p, const ExtractRaw& raw, NestBnd* out) {
  const int64_t nbin = int64_t(p.mdc) * p.msc;
  if (raw.values.size() != static_cast<size_t>(int64_t(p.mip) * nbin)) return "NESTOUT handoff: raw result has the wrong size";
  NestBnd b;
  std::string e = finalize_head(p, raw.status, raw.facout, raw.nonfinite, &b);
  if (!e.empty()) return e;
  b.values = raw.values;
  const std::string ve = validate(b);
  if (!ve.empty()) return "NESTOUT handoff: result invalid: " + ve;
  *out = std::move(b);
  return "";
}

// ---------------------------------------------------------------- loaders
std::string parent_from_capsule(const std::string& path, ParentGrid* g, std::vector<float>* dep2) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return "capsule " + path + ": cannot open";
  std::vector<uint8_t> bytes;
  uint8_t buf[1 << 16];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) bytes.insert(bytes.end(), buf, buf + n);
  const bool bad = std::ferror(f) != 0;
  std::fclose(f);
  if (bad) return "capsule " + path + ": read error";
  return parent_from_capsule_bytes(std::move(bytes), path, g, dep2);
}

std::string parent_from_capsule_bytes(std::vector<uint8_t> bytes, const std::string& path, ParentGrid* g,
                                      std::vector<float>* dep2) {
  if (!g || !dep2) return "capsule: null output";
  Capsule c;
  std::string err;
  if (!c.parse(std::move(bytes), &err)) return "capsule " + path + ": " + err;
  ParentGrid r;
  r.have_inrhog = false;
  r.have_dec_spec = false;
  r.have_ovexcv = false;
  r.have_xoffs = false;
  r.have_yoffs = false;
  r.have_bnaut = false;
  int32_t jdp2 = 0, mcmvar = 0;
  bool oned = false;
  struct I {
    const char* n;
    int32_t* v;
  };
  for (const I& i : {I{"MXC", &r.mxc}, I{"MYC", &r.myc}, I{"MCGRD", &r.mcgrd}, I{"MDC", &r.mdc}, I{"MSC", &r.msc},
                     I{"MXF", &r.mxf}, I{"MYF", &r.myf}, I{"KREPTX", &r.kreptx}, I{"OPTG", &r.optg},
                     I{"KSPHER", &r.kspher}, I{"NUMOBS", &r.numobs}, I{"NSTATM", &r.nstatm}, I{"ICUR", &r.icur},
                     I{"JDP2", &jdp2}, I{"MCMVAR", &mcmvar}})
    if (!c.get_i32(i.n, i.v)) return std::string("capsule: missing i32 ") + i.n;
  if (!c.get_logical("ONED", &oned)) return "capsule: missing ONED";
  r.oned = oned ? 1 : 0;
  int32_t inrhog_c = 0, dec_spec_c = 4, bnaut_i = 0;
  if (c.get_i32("INRHOG", &inrhog_c)) {
    r.inrhog = inrhog_c;
    r.have_inrhog = true;
  }
  if (c.get_i32("DEC_SPEC", &dec_spec_c)) {
    r.dec_spec = dec_spec_c;
    r.have_dec_spec = true;
  }
  bool bnaut = true;
  if (c.get_logical("BNAUT", &bnaut)) {
    r.bnaut = bnaut ? 1 : 0;
    r.have_bnaut = true;
  } else if (c.get_i32("BNAUT", &bnaut_i)) {
    r.bnaut = bnaut_i ? 1 : 0;
    r.have_bnaut = true;
  }
  struct F {
    const char* n;
    float* v;
  };
  for (const F& f : {F{"DX", &r.dx}, F{"DY", &r.dy}, F{"XPC", &r.xpc}, F{"YPC", &r.ypc}, F{"ALPC", &r.alpc},
                     F{"PI", &r.pi}, F{"DNORTH", &r.dnorth}, F{"DEPMIN", &r.depmin}, F{"RHO", &r.rho},
                     F{"GRAV", &r.grav}})
    if (!c.get_f32(f.n, f.v)) return std::string("capsule: missing f32 ") + f.n;
  float xoffs_c = 0.0f, yoffs_c = 0.0f;
  bool lxoffs = true;
  const bool have_lx = c.get_logical("LXOFFS", &lxoffs);
  if ((!have_lx || lxoffs) && c.get_f32("XOFFS", &xoffs_c)) {
    r.xoffs = xoffs_c;
    r.have_xoffs = true;
  }
  if ((!have_lx || lxoffs) && c.get_f32("YOFFS", &yoffs_c)) {
    r.yoffs = yoffs_c;
    r.have_yoffs = true;
  }
  r.ovexcv1 = r.kspher ? -999.0f : -1.e10f;  // swanpre1.ftn:835-841 / swanmain.ftn:1926-1938
  r.ovexcv2 = r.ovexcv1;
  float ov1 = 0.0f, ov2 = 0.0f, ov4 = 0.0f, ov22 = 0.0f;
  if (c.get_f32("OVEXCV1", &ov1) && c.get_f32("OVEXCV2", &ov2) && c.get_f32("OVEXCV4", &ov4) &&
      c.get_f32("OVEXCV22", &ov22)) {
    r.ovexcv1 = ov1;
    r.ovexcv2 = ov2;
    r.ovexcv4 = ov4;
    r.ovexcv22 = ov22;
    r.have_ovexcv = true;
  }
  uint64_t n = 0;
  const int32_t* kg = c.i32_array("KGRPNT", &n);
  if (!kg || n != static_cast<uint64_t>(int64_t(r.mxc) * r.myc)) return "capsule: KGRPNT missing or wrong size";
  r.kgrpnt.assign(kg, kg + n);
  const float* sig = c.f32_array("SPCSIG", &n);
  if (!sig || n != static_cast<uint64_t>(r.msc)) return "capsule: SPCSIG";
  r.spcsig.assign(sig, sig + n);
  const float* dir = c.f32_array("SPCDIR", &n);
  if (!dir || n != static_cast<uint64_t>(r.mdc) * 6u) return "capsule: SPCDIR";
  r.spcdir1.assign(dir, dir + r.mdc);
  // XCGRID/YCGRID (swghost.f90 PUTRA, OPTG /= 5): bind the hotfile's coordinate records to this grid
  const float* xcg = c.f32_array("XCGRID", &n);
  if (!xcg || n != static_cast<uint64_t>(int64_t(r.mxc) * r.myc)) return "capsule: XCGRID missing or wrong size";
  r.xcgrid.assign(xcg, xcg + n);
  const float* ycg = c.f32_array("YCGRID", &n);
  if (!ycg || n != static_cast<uint64_t>(int64_t(r.mxc) * r.myc)) return "capsule: YCGRID missing or wrong size";
  r.ycgrid.assign(ycg, ycg + n);
  const float* cd = c.f32_array("COMPDA", &n);
  if (!cd || mcmvar < 1 || n != static_cast<uint64_t>(int64_t(r.mcgrd) * mcmvar) || jdp2 < 1 || jdp2 > mcmvar)
    return "capsule: COMPDA/JDP2";
  dep2->assign(cd + int64_t(jdp2 - 1) * r.mcgrd, cd + int64_t(jdp2) * r.mcgrd);
  r.source = "capsule " + path;
  *g = std::move(r);
  return "";
}

namespace {
struct RecFile {
  std::FILE* f = nullptr;
  ~RecFile() {
    if (f) std::fclose(f);
  }
  // one gfortran sequential unformatted record (4-byte markers; subrecords are not expected here)
  bool rec(std::vector<uint8_t>* out, std::string* err) {
    int32_t a = 0, b = 0;
    if (std::fread(&a, 4, 1, f) != 1) {
      *err = "unexpected end of hotfile";
      return false;
    }
    if (a < 0 || a > (1 << 30)) {
      *err = "bad record marker";
      return false;
    }
    out->resize(static_cast<size_t>(a));
    if (a > 0 && std::fread(out->data(), 1, static_cast<size_t>(a), f) != static_cast<size_t>(a)) {
      *err = "truncated record";
      return false;
    }
    if (std::fread(&b, 4, 1, f) != 1 || b != a) {
      *err = "record marker mismatch";
      return false;
    }
    return true;
  }
  bool i32s(int32_t* v, int n, std::string* err) {
    std::vector<uint8_t> r;
    if (!rec(&r, err)) return false;
    if (r.size() != static_cast<size_t>(n) * 4u) {
      *err = "integer record of unexpected length";
      return false;
    }
    std::memcpy(v, r.data(), r.size());
    return true;
  }
};
}  // namespace

std::string read_hotfile(const std::string& path, int32_t mcgrd, HotFile* out) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return "cannot open hotfile " + path;
  const std::string e = read_hotfile_fp(f, path, mcgrd, out);
  std::fclose(f);
  return e;
}

std::string read_hotfile_fp(std::FILE* f, const std::string& /*name*/, int32_t mcgrd, HotFile* out) {
  RecFile rf;
  rf.f = f;
  struct Detach {  // the caller owns the FILE
    RecFile* r;
    ~Detach() { r->f = nullptr; }
  } detach{&rf};
  std::string err;
  std::vector<uint8_t> r;
  HotFile h;
  auto f32 = [&](size_t k) {
    float v;
    std::memcpy(&v, r.data() + 4 * k, 4);
    return v;
  };
  // BACKUP swanpre1.ftn:6898-6935
  if (!rf.rec(&r, &err)) return err;
  h.vertxt.assign(r.begin(), r.end());
  if (!rf.rec(&r, &err)) return err;
  if (r.size() != 20) return "hotfile: PROJID/PROJNR record is not 16+4 characters";
  h.projid.assign(r.begin(), r.begin() + 16);
  h.projnr.assign(r.begin() + 16, r.end());
  int32_t dims[3] = {0, 0, 0};
  if (!rf.i32s(&h.nstatm, 1, &err)) return err;
  if (h.nstatm != 0) return "hotfile: nonstationary hotfiles are not supported";
  if (!rf.i32s(&h.optg, 1, &err)) return err;
  if (h.optg == 5) return "hotfile: unstructured hotfiles are not supported";
  if (!rf.i32s(dims, 3, &err)) return err;
  h.mxc = dims[1];
  h.myc = dims[2];
  if (h.mxc < 1 || h.myc < 1 || int64_t(h.mxc) * h.myc != dims[0] || dims[0] > 100000000) return "hotfile: bad grid dims";
  h.xy.resize(static_cast<size_t>(dims[0]) * 2u);
  for (int32_t k = 0; k < dims[0]; ++k) {  // DO IX / DO IY: XCGRID+XOFFS, YCGRID+YOFFS (REAL)
    if (!rf.rec(&r, &err)) return err;
    if (r.size() != 8) return "hotfile: coordinate record";
    h.xy[2 * static_cast<size_t>(k)] = f32(0);
    h.xy[2 * static_cast<size_t>(k) + 1] = f32(1);
  }
  if (!rf.i32s(&h.msc, 1, &err)) return err;
  if (h.msc < 1 || h.msc > kMaxMsc) return "hotfile: MSC";
  h.freq_hz.resize(static_cast<size_t>(h.msc));
  for (int32_t k = 0; k < h.msc; ++k) {  // SPCSIG(IS)/PI2
    if (!rf.rec(&r, &err) || r.size() != 4) return "hotfile: frequency record";
    h.freq_hz[static_cast<size_t>(k)] = f32(0);
  }
  if (!rf.i32s(&h.mdc, 1, &err)) return err;
  if (h.mdc < 1 || h.mdc > kMaxMdc) return "hotfile: MDC";
  h.dir_deg.resize(static_cast<size_t>(h.mdc));
  for (int32_t k = 0; k < h.mdc; ++k) {  // SPCDIR(ID,1)*180./PI
    if (!rf.rec(&r, &err) || r.size() != 4) return "hotfile: direction record";
    h.dir_deg[static_cast<size_t>(k)] = f32(0);
  }
  const int64_t nbin = int64_t(h.mdc) * h.msc;
  if (mcgrd < 1 || int64_t(mcgrd) * nbin > (int64_t(1) << 33)) return "hotfile: MCGRD";
  h.ac2.assign(static_cast<size_t>(int64_t(mcgrd) * nbin), 0.0f);
  h.kgrpnt.assign(static_cast<size_t>(dims[0]), 0);
  std::vector<uint8_t> seen(static_cast<size_t>(mcgrd), 0);
  for (int32_t ix = 1; ix <= h.mxc; ++ix) {
    for (int32_t iy = 1; iy <= h.myc; ++iy) {  // DO IX / DO IY (swanpre1.ftn:6939-6944)
      int32_t indx = 0;
      if (!rf.i32s(&indx, 1, &err)) return err;
      if (indx < 1 || indx > mcgrd) return "hotfile: INDX out of range";
      h.kgrpnt[static_cast<size_t>(int64_t(ix - 1) + int64_t(iy - 1) * h.mxc)] = indx;
      if (indx != 1) {
        if (!rf.rec(&r, &err)) return err;
        if (r.size() != static_cast<size_t>(nbin) * 4u) return "hotfile: AC2 record length";
        if (seen[static_cast<size_t>(indx - 1)]) return "hotfile: INDX repeated";
        seen[static_cast<size_t>(indx - 1)] = 1;
        std::memcpy(h.ac2.data() + int64_t(indx - 1) * nbin, r.data(), r.size());
      }
    }
  }
  if (std::fgetc(rf.f) != EOF) return "hotfile: trailing data";
  *out = std::move(h);
  return "";
}

namespace {
uint32_t fbits(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return u;
}
std::string fmt9(float v) {
  char b[48];
  std::snprintf(b, sizeof b, "%.9g", static_cast<double>(v));
  return b;
}
}  // namespace

std::string check_hotfile_binding(const ParentGrid& g, const HotFile& h) {
  const std::string pre = "hotfile does not belong to the capsule's grid: ";
  if (h.nstatm != g.nstatm) return pre + "NSTATM differs";
  if (h.optg != g.optg) return pre + "OPTG " + std::to_string(h.optg) + " vs " + std::to_string(g.optg);
  if (h.mxc != g.mxc || h.myc != g.myc)
    return pre + "MXC x MYC " + std::to_string(h.mxc) + "x" + std::to_string(h.myc) + " vs " + std::to_string(g.mxc) + "x" +
           std::to_string(g.myc);
  if (h.msc != g.msc || h.mdc != g.mdc)
    return pre + "MSC/MDC " + std::to_string(h.msc) + "/" + std::to_string(h.mdc) + " vs " + std::to_string(g.msc) + "/" +
           std::to_string(g.mdc);
  if (h.kgrpnt != g.kgrpnt) return pre + "KGRPNT differs";
  const size_t np = static_cast<size_t>(int64_t(g.mxc) * g.myc);
  if (g.xcgrid.size() != np || g.ycgrid.size() != np || h.xy.size() != 2 * np) return pre + "coordinate arrays missing";
  if (g.spcsig.size() != static_cast<size_t>(g.msc) || g.spcdir1.size() != static_cast<size_t>(g.mdc) ||
      h.freq_hz.size() != g.spcsig.size() || h.dir_deg.size() != g.spcdir1.size())
    return pre + "spectral axes missing";
  // swanpre1.ftn:6905-6914 (unformatted): WRITE (NREF) XCGRID(IX,IY)+XOFFS, YCGRID(IX,IY)+YOFFS
  size_t k = 0;
  for (int32_t ix = 1; ix <= g.mxc; ++ix) {
    for (int32_t iy = 1; iy <= g.myc; ++iy, ++k) {
      const size_t c = static_cast<size_t>(int64_t(ix - 1) + int64_t(iy - 1) * g.mxc);
      const float wx = g.xcgrid[c] + g.xoffs;
      const float wy = g.ycgrid[c] + g.yoffs;
      if (fbits(wx) != fbits(h.xy[2 * k]) || fbits(wy) != fbits(h.xy[2 * k + 1]))
        return pre + "coordinate of (IX,IY)=(" + std::to_string(ix) + "," + std::to_string(iy) + ") is (" + fmt9(h.xy[2 * k]) +
               ", " + fmt9(h.xy[2 * k + 1]) + "), the capsule grid + XOFFS/YOFFS gives (" + fmt9(wx) + ", " + fmt9(wy) +
               ") (other grid, or wrong xoffs/yoffs)";
    }
  }
  // :6926-6929 WRITE (NREF) SPCSIG(IS)/PI2, PI2 = 2.*PI (swanmain.ftn:1273)
  const float pi2 = 2.0f * g.pi;
  for (int32_t is = 0; is < g.msc; ++is) {
    const float f = g.spcsig[static_cast<size_t>(is)] / pi2;
    if (fbits(f) != fbits(h.freq_hz[static_cast<size_t>(is)]))
      return pre + "frequency " + std::to_string(is + 1) + " is " + fmt9(h.freq_hz[static_cast<size_t>(is)]) +
             " Hz, the capsule's SPCSIG/PI2 is " + fmt9(f) + " Hz";
  }
  // :6930-6933 WRITE (NREF) SPCDIR(ID,1)*180./PI (left to right: (SPCDIR*180.)/PI)
  for (int32_t id = 0; id < g.mdc; ++id) {
    const float d = g.spcdir1[static_cast<size_t>(id)] * 180.0f / g.pi;
    if (fbits(d) != fbits(h.dir_deg[static_cast<size_t>(id)]))
      return pre + "direction " + std::to_string(id + 1) + " is " + fmt9(h.dir_deg[static_cast<size_t>(id)]) +
             " deg, the capsule's SPCDIR*180./PI is " + fmt9(d) + " deg";
  }
  return "";
}

}  // namespace nest
}  // namespace swg
