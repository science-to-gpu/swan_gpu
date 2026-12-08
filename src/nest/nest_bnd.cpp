// SwgNestBnd: validation, SWAN ASCII spectral file read/write, binary .swnb (lane m1b-canairy-serve).
#include "nest/nest_bnd.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "capsule/crc32.h"
#include "nest/nest_point.h"

namespace swg {
namespace nest {

namespace {

std::string fmt(const char* f, double v) {
  char buf[96];
  std::snprintf(buf, sizeof buf, f, v);
  return buf;
}
std::string fmt_i(const char* f, long long v) {
  char buf[64];
  std::snprintf(buf, sizeof buf, f, v);
  return buf;
}
// FORMAT (A, T41, A) / (I6, T41, A): first item, blanks up to column 40, second item
std::string t41(const std::string& a, const std::string& b) {
  std::string s = a;
  if (s.size() < 40) s.append(40 - s.size(), ' ');
  else s.resize(40);  // T41 tabs back: the second item overwrites from column 41 (never longer here)
  return s + b;
}
std::string i6(long long v) { return fmt_i("%6lld", v); }

bool finite_f(float v) { return std::isfinite(v); }

// whitespace tokenizer over one line
std::vector<std::string> tokens(const std::string& line) {
  std::vector<std::string> t;
  std::istringstream is(line);
  std::string w;
  while (is >> w) t.push_back(w);
  return t;
}
bool parse_f64(const std::string& s, double* v) {
  if (s.empty()) return false;
  errno = 0;
  char* end = nullptr;
  *v = std::strtod(s.c_str(), &end);
  return errno == 0 && end && *end == '\0' && std::isfinite(*v);
}
bool parse_f32(const std::string& s, float* v) {
  if (s.empty()) return false;
  errno = 0;
  char* end = nullptr;
  *v = std::strtof(s.c_str(), &end);
  return errno == 0 && end && *end == '\0' && std::isfinite(*v);
}
bool parse_i64(const std::string& s, long long* v) {
  if (s.empty()) return false;
  errno = 0;
  char* end = nullptr;
  *v = std::strtoll(s.c_str(), &end, 10);
  return errno == 0 && end && *end == '\0';
}
bool starts(const std::string& s, const char* p) { return s.compare(0, std::strlen(p), p) == 0; }
// SWAN's EQCSTR compares case-insensitively on the leading keyword
bool starts_ci(const std::string& s, const char* p) {
  const size_t n = std::strlen(p);
  if (s.size() < n) return false;
  for (size_t i = 0; i < n; ++i)
    if (std::toupper(static_cast<unsigned char>(s[i])) != std::toupper(static_cast<unsigned char>(p[i]))) return false;
  return true;
}

}  // namespace

void NestBnd::resize(int32_t n, int32_t nsc, int32_t ndc) {
  n_loc = n;
  msc = nsc;
  mdc = ndc;
  const size_t un = static_cast<size_t>(n), unb = static_cast<size_t>(int64_t(nsc) * int64_t(ndc));
  xy.assign(2 * un, 0.0);
  freq_hz.assign(static_cast<size_t>(nsc), 0.0f);
  dir_deg.assign(static_cast<size_t>(ndc), 0.0f);
  status.assign(un, kNoData);
  rfac.assign(un, 0.0f);
  fac_digits.assign(un, 0);
  fac_e10.assign(un, 0);
  values.assign(un * unb, 0.0f);
}

std::string fortran_e(double v, int w, int d) {
  // gfortran Ew.d with default rounding: d significant digits, 0.DDDD form, E±XX exponent
  if (!std::isfinite(v)) return std::string(static_cast<size_t>(w), '*');
  std::string out;
  if (v == 0.0) {
    out = "0." + std::string(static_cast<size_t>(d), '0') + "E+00";
    if (std::signbit(v)) out = "-" + out;
  } else {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*e", d - 1, v);  // d.ddd e±xx, correctly rounded
    std::string s(buf);
    const bool neg = s[0] == '-';
    if (neg) s = s.substr(1);
    const size_t epos = s.find('e');
    std::string mant = s.substr(0, epos);
    const int ex = std::atoi(s.c_str() + epos + 1) + 1;
    mant.erase(1, 1);  // drop the decimal point: d digits
    char eb[16];
    if (ex >= -99 && ex <= 99) std::snprintf(eb, sizeof eb, "E%c%02d", ex < 0 ? '-' : '+', ex < 0 ? -ex : ex);
    else std::snprintf(eb, sizeof eb, "%c%03d", ex < 0 ? '-' : '+', ex < 0 ? -ex : ex);
    out = std::string(neg ? "-" : "") + "0." + mant + eb;
  }
  if (static_cast<int>(out.size()) > w) return std::string(static_cast<size_t>(w), '*');
  return std::string(static_cast<size_t>(w) - out.size(), ' ') + out;
}

void e8_digits(float v, int32_t* digits, int32_t* e10) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.7e", static_cast<double>(v));  // D.DDDDDDDe±XX
  std::string s(buf);
  const size_t epos = s.find('e');
  std::string mant = s.substr(0, epos);
  mant.erase(1, 1);
  *digits = static_cast<int32_t>(std::atol(mant.c_str()));
  *e10 = static_cast<int32_t>(std::atoi(s.c_str() + epos + 1) + 1);
}

std::string e8_text(int32_t digits, int32_t e10) {
  char buf[64];
  if (e10 >= -99 && e10 <= 99)
    std::snprintf(buf, sizeof buf, "0.%08dE%c%02d", digits, e10 < 0 ? '-' : '+', e10 < 0 ? -e10 : e10);
  else
    std::snprintf(buf, sizeof buf, "0.%08d%c%03d", digits, e10 < 0 ? '-' : '+', e10 < 0 ? -e10 : e10);
  std::string s(buf);
  return std::string(s.size() < 18 ? 18 - s.size() : 0, ' ') + s;
}

float e8_value(int32_t digits, int32_t e10) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "0.%08dE%d", digits, e10);
  return std::strtof(buf, nullptr);
}

std::string validate(const NestBnd& b) {
  if (b.n_loc < 1 || b.n_loc > kMaxLoc) return "n_loc out of range";
  if (b.msc < 1 || b.msc > kMaxMsc) return "msc out of range";
  if (b.mdc < 1 || b.mdc > kMaxMdc) return "mdc out of range";
  const int64_t nv = int64_t(b.n_loc) * b.nbin();
  if (nv > kMaxValues) return "n_loc*msc*mdc too large";
  if (b.coord_kind != kLocations && b.coord_kind != kLonLat) return "coord_kind invalid";
  if (b.freq_kind != kRFreq && b.freq_kind != kAFreq) return "freq_kind invalid";
  if (b.dir_kind != kNDir && b.dir_kind != kCDir) return "dir_kind invalid";
  if (b.quant_kind != kVaDens && b.quant_kind != kEnDens) return "quant_kind invalid";
  if (!finite_f(b.exc_value)) return "exception value not finite";
  const size_t un = static_cast<size_t>(b.n_loc);
  if (b.xy.size() != 2 * un || b.freq_hz.size() != static_cast<size_t>(b.msc) ||
      b.dir_deg.size() != static_cast<size_t>(b.mdc) || b.status.size() != un || b.rfac.size() != un ||
      b.fac_digits.size() != un || b.fac_e10.size() != un || b.values.size() != static_cast<size_t>(nv))
    return "array sizes do not match n_loc/msc/mdc";
  for (double v : b.xy)
    if (!std::isfinite(v)) return "coordinate not finite";
  for (int32_t i = 0; i < b.msc; ++i) {
    const float f = b.freq_hz[static_cast<size_t>(i)];
    if (!finite_f(f) || f <= 0.0f) return "frequency not finite/positive at " + std::to_string(i + 1);
    if (i > 0 && !(f > b.freq_hz[static_cast<size_t>(i - 1)])) return "frequencies not strictly increasing";
  }
  int dorder = 0;
  for (int32_t i = 0; i < b.mdc; ++i) {
    const float d = b.dir_deg[static_cast<size_t>(i)];
    if (!finite_f(d)) return "direction not finite";
    if (i > 0) {
      const float p = b.dir_deg[static_cast<size_t>(i - 1)];
      const int o = d > p ? 1 : (d < p ? -1 : 0);
      if (o == 0 || (dorder != 0 && o != dorder)) return "directions not strictly monotone";
      dorder = o;
    }
  }
  const int64_t nb = b.nbin();
  for (size_t i = 0; i < un; ++i) {
    const int32_t st = b.status[i];
    const float* v = b.values.data() + static_cast<int64_t>(i) * nb;
    if (st == kFactor) {
      if (!finite_f(b.rfac[i]) || !(b.rfac[i] > 0.0f)) return "location " + std::to_string(i + 1) + ": FACTOR not finite/positive";
      if (b.fac_digits[i] != 0) {
        if (b.fac_digits[i] < 10000000 || b.fac_digits[i] > 99999999 || b.fac_e10[i] < -60 || b.fac_e10[i] > 60)
          return "location " + std::to_string(i + 1) + ": FACTOR digits out of range";
        if (e8_value(b.fac_digits[i], b.fac_e10[i]) != b.rfac[i])
          return "location " + std::to_string(i + 1) + ": FACTOR digits inconsistent with value";
      } else if (b.fac_e10[i] != 0) {
        return "location " + std::to_string(i + 1) + ": FACTOR exponent without digits";
      }
      for (int64_t k = 0; k < nb; ++k)
        if (!finite_f(v[k])) return "location " + std::to_string(i + 1) + ": value not finite";
    } else if (st == kZero || st == kNoData) {
      if (b.rfac[i] != 0.0f || b.fac_digits[i] != 0 || b.fac_e10[i] != 0)
        return "location " + std::to_string(i + 1) + ": ZERO/NODATA with a factor";
      for (int64_t k = 0; k < nb; ++k)
        if (v[k] != 0.0f || std::signbit(v[k])) return "location " + std::to_string(i + 1) + ": ZERO/NODATA with non-zero values";
    } else {
      return "location " + std::to_string(i + 1) + ": invalid status";
    }
  }
  return "";
}

// ---------------------------------------------------------------- ASCII read
std::string read_ascii(const std::string& text, NestBnd* out) {
  NestBnd b;
  std::vector<std::string> lines;
  {
    size_t p = 0;
    while (p < text.size()) {
      size_t q = text.find('\n', p);
      if (q == std::string::npos) q = text.size();
      lines.push_back(text.substr(p, q - p));
      p = q + 1;
    }
  }
  for (const std::string& l : lines)
    if (l.find('\r') != std::string::npos || l.find('\0') != std::string::npos) return "control character in file";
  size_t li = 0;
  auto need = [&](const char* what) -> std::string {
    if (li >= lines.size()) return std::string("unexpected end of file (") + what + ")";
    return "";
  };
  auto err = [&](const std::string& m) { return "line " + std::to_string(li + 1) + ": " + m; };
  std::string e;
  if (!(e = need("heading")).empty()) return e;
  if (!starts_ci(lines[li], "SWAN")) return err("not a SWAN spectral file");
  b.head_line = lines[li++];
  while (li < lines.size() && (starts(lines[li], "$") || starts(lines[li], "!"))) b.comments.push_back(lines[li++]);
  if (!(e = need("locations")).empty()) return e;
  if (starts_ci(lines[li], "TIME")) return err("nonstationary (TIME) spectral files are not supported");
  if (starts_ci(lines[li], "LONLAT")) b.coord_kind = kLonLat;
  else if (starts_ci(lines[li], "LOC")) b.coord_kind = kLocations;
  else return err("expected LOCATIONS or LONLAT");
  ++li;
  auto read_count = [&](long long lo, long long hi, long long* v) -> std::string {
    if (!(e = need("count")).empty()) return e;
    const std::vector<std::string> t = tokens(lines[li]);
    if (t.empty() || !parse_i64(t[0], v) || *v < lo || *v > hi) return err("bad count");
    ++li;
    return "";
  };
  long long nloc = 0, nfre = 0, nang = 0, nq = 0;
  if (!(e = read_count(1, kMaxLoc, &nloc)).empty()) return e;
  std::vector<double> xy;
  for (long long i = 0; i < nloc; ++i) {
    if (!(e = need("coordinates")).empty()) return e;
    const std::vector<std::string> t = tokens(lines[li]);
    double x = 0, y = 0;
    if (t.size() != 2 || !parse_f64(t[0], &x) || !parse_f64(t[1], &y)) return err("bad coordinate line");
    xy.push_back(x);
    xy.push_back(y);
    ++li;
  }
  if (!(e = need("frequencies")).empty()) return e;
  int32_t fk;
  if (starts_ci(lines[li], "RFREQ")) fk = kRFreq;
  else if (starts_ci(lines[li], "AFREQ")) fk = kAFreq;
  else return err("expected RFREQ or AFREQ");
  ++li;
  if (!(e = read_count(1, kMaxMsc, &nfre)).empty()) return e;
  std::vector<float> fr;
  for (long long i = 0; i < nfre; ++i) {
    if (!(e = need("frequency")).empty()) return e;
    const std::vector<std::string> t = tokens(lines[li]);
    float v = 0;
    if (t.size() != 1 || !parse_f32(t[0], &v)) return err("bad frequency");
    fr.push_back(v);
    ++li;
  }
  if (!(e = need("directions")).empty()) return e;
  int32_t dk;
  if (starts_ci(lines[li], "NDIR")) dk = kNDir;
  else if (starts_ci(lines[li], "CDIR")) dk = kCDir;
  else return err("expected NDIR or CDIR (1-D spectral files are not supported)");
  ++li;
  if (!(e = read_count(1, kMaxMdc, &nang)).empty()) return e;
  std::vector<float> dr;
  for (long long i = 0; i < nang; ++i) {
    if (!(e = need("direction")).empty()) return e;
    const std::vector<std::string> t = tokens(lines[li]);
    float v = 0;
    if (t.size() != 1 || !parse_f32(t[0], &v)) return err("bad direction");
    dr.push_back(v);
    ++li;
  }
  if (!(e = need("QUANT")).empty()) return e;
  if (!starts_ci(lines[li], "QUANT")) return err("expected QUANT");
  ++li;
  if (!(e = read_count(1, 1, &nq)).empty()) return e;
  if (!(e = need("quantity")).empty()) return e;
  int32_t qk;
  if (starts_ci(lines[li], "VADENS")) qk = kVaDens;
  else if (starts_ci(lines[li], "ENDENS")) qk = kEnDens;
  else return err("expected VaDens or EnDens");
  ++li;
  if (!(e = need("unit")).empty()) return e;
  ++li;  // unit line (text)
  if (!(e = need("exception value")).empty()) return e;
  float exc = 0;
  {
    const std::vector<std::string> t = tokens(lines[li]);
    if (t.empty() || !parse_f32(t[0], &exc)) return err("bad exception value");
    ++li;
  }
  b.resize(static_cast<int32_t>(nloc), static_cast<int32_t>(nfre), static_cast<int32_t>(nang));
  b.freq_kind = fk;
  b.dir_kind = dk;
  b.quant_kind = qk;
  b.exc_value = exc;
  b.xy = xy;
  b.freq_hz = fr;
  b.dir_deg = dr;
  const int64_t nb = b.nbin();
  for (long long ip = 0; ip < nloc; ++ip) {
    if (!(e = need("spectrum heading")).empty()) return e;
    const std::string& h = lines[li];
    const size_t ui = static_cast<size_t>(ip);
    if (h.compare(0, 6, "NODATA") == 0 && tokens(h).size() == 1) {
      b.status[ui] = kNoData;
      ++li;
    } else if (h.compare(0, 4, "ZERO") == 0 && tokens(h).size() == 1) {
      b.status[ui] = kZero;
      ++li;
    } else if (h.compare(0, 6, "FACTOR") == 0 && tokens(h).size() == 1) {
      ++li;
      if (!(e = need("factor")).empty()) return e;
      const std::vector<std::string> t = tokens(lines[li]);
      float f = 0;
      if (t.size() != 1 || !parse_f32(t[0], &f) || !(f > 0.0f)) return err("bad FACTOR value");
      b.status[ui] = kFactor;
      b.rfac[ui] = f;
      int32_t dg = 0, ex = 0;
      // keep the exact decimal text when it is SWAN's E18.8 form (lossless rewrite)
      e8_digits(f, &dg, &ex);
      if (e8_text(dg, ex) == lines[li] && e8_value(dg, ex) == f) {
        b.fac_digits[ui] = dg;
        b.fac_e10[ui] = ex;
      } else {
        // a FACTOR written with other digits: the value is still what RESPEC reads
        const std::string s = t[0];
        b.fac_digits[ui] = 0;
        b.fac_e10[ui] = 0;
        (void)s;
      }
      ++li;
      // list-directed READ of MSC*MDC values across lines (RESPEC swanmain.ftn:8578-8582)
      float* v = b.values.data() + ip * nb;
      int64_t k = 0;
      while (k < nb) {
        if (!(e = need("spectral values")).empty()) return e;
        for (const std::string& w : tokens(lines[li])) {
          if (k >= nb) return err("too many spectral values");
          float x = 0;
          if (!parse_f32(w, &x)) return err("bad spectral value '" + w + "'");
          v[k++] = x == 0.0f ? 0.0f : x;
        }
        ++li;
      }
    } else {
      return err("expected FACTOR, ZERO or NODATA");
    }
  }
  while (li < lines.size()) {
    if (!tokens(lines[li]).empty()) return err("trailing data after the last location");
    ++li;
  }
  const std::string ve = validate(b);
  if (!ve.empty()) return "invalid content: " + ve;
  *out = std::move(b);
  return "";
}

std::string read_ascii_file(const std::string& path, NestBnd* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return "cannot open " + path;
  std::ostringstream ss;
  ss << f.rdbuf();
  if (!f.good() && !f.eof()) return "read error " + path;
  return read_ascii(ss.str(), out);
}

// ---------------------------------------------------------------- ASCII write
std::string write_ascii(const NestBnd& b, std::string* out) {
  const std::string ve = validate(b);
  if (!ve.empty()) return "invalid content: " + ve;
  std::string s;
  s.reserve(static_cast<size_t>(b.n_loc) * static_cast<size_t>(b.nbin()) * 5 + 65536);
  auto line = [&](const std::string& l) {
    s += l;
    s += '\n';
  };
  // SWSPEC swanout2.ftn:1980-2054
  line(b.head_line.empty() ? t41("SWAN   1", "Swan standard spectral file, version") : b.head_line);
  for (const std::string& c : b.comments) line(c);
  const char* cf = b.coord_kind == kLonLat ? "%12.6f" : "%14.4f";
  line(b.coord_kind == kLonLat ? t41("LONLAT", "locations in spherical coordinates")
                               : t41("LOCATIONS", "locations in x-y-space"));
  line(t41(i6(b.n_loc), "number of locations"));
  for (int32_t i = 0; i < b.n_loc; ++i) {
    const double x = b.xy[2 * static_cast<size_t>(i)], y = b.xy[2 * static_cast<size_t>(i) + 1];
    const std::string sx = fmt(cf, x), sy = fmt(cf, y);
    double rx = 0, ry = 0;
    if (!parse_f64(sx.substr(sx.find_first_not_of(' ')), &rx) || rx != x || !parse_f64(sy.substr(sy.find_first_not_of(' ')), &ry) ||
        ry != y || sx.size() != (b.coord_kind == kLonLat ? 12u : 14u) || sy.size() != sx.size())
      return "coordinate of location " + std::to_string(i + 1) + " is not representable in the SWAN format";
    line(sx + sy);
  }
  line(b.freq_kind == kRFreq ? t41("RFREQ", "relative frequencies in Hz") : t41("AFREQ", "absolute frequencies in Hz"));
  line(t41(i6(b.msc), "number of frequencies"));
  for (float f : b.freq_hz) {
    const std::string t = fmt("%10.4f", static_cast<double>(f));
    float r = 0;
    if (t.size() != 10 || !parse_f32(t.substr(t.find_first_not_of(' ')), &r) || r != f)
      return "frequency " + std::to_string(f) + " is not representable as F10.4";
    line(t);
  }
  line(b.dir_kind == kNDir ? t41("NDIR", "spectral nautical directions in degr")
                           : t41("CDIR", "spectral Cartesian directions in degr"));
  line(t41(i6(b.mdc), "number of directions"));
  for (float d : b.dir_deg) {
    const std::string t = fmt("%10.4f", static_cast<double>(d));
    float r = 0;
    if (t.size() != 10 || !parse_f32(t.substr(t.find_first_not_of(' ')), &r) || r != d)
      return "direction " + std::to_string(d) + " is not representable as F10.4";
    line(t);
  }
  line("QUANT");
  line(t41(i6(1), "number of quantities in table"));
  if (b.quant_kind == kEnDens) {
    line(t41("EnDens", "energy densities in J/m2/Hz/degr"));
    line(t41("J/m2/Hz/degr", "unit"));
  } else {
    line(t41("VaDens", "variance densities in m2/Hz/degr"));
    line(t41("m2/Hz/degr", "unit"));
  }
  {
    const std::string t = fortran_e(static_cast<double>(b.exc_value), 14, 4);
    float r = 0;
    if (!parse_f32(t.substr(t.find_first_not_of(' ')), &r) || r != b.exc_value) return "exception value not representable as E14.4";
    line(t41(t, "exception value"));
  }
  const int64_t nb = b.nbin();
  for (int32_t ip = 0; ip < b.n_loc; ++ip) {
    const size_t ui = static_cast<size_t>(ip);
    if (b.status[ui] == kNoData) {
      line("NODATA");
      continue;
    }
    if (b.status[ui] == kZero) {
      line("ZERO");
      continue;
    }
    if (b.fac_digits[ui] == 0) return "location " + std::to_string(ip + 1) + ": FACTOR has no exact E18.8 text";
    line("FACTOR");
    line(e8_text(b.fac_digits[ui], b.fac_e10[ui]));
    const float* v = b.values.data() + int64_t(ip) * nb;
    // FIX_SPEC = '(200(1X,I4))' swmod2.ftn:214, one WRITE per IS (format reversion after 200 items)
    for (int32_t is = 0; is < b.msc; ++is) {
      std::string row;
      for (int32_t id = 0; id < b.mdc; ++id) {
        const float x = v[int64_t(is) * b.mdc + id];
        if (x != std::floor(x) || x < -999.0f || x > 9999.0f)
          return "location " + std::to_string(ip + 1) + ": value not an I4 integer (lossy ASCII refused)";
        if (id > 0 && id % 200 == 0) {
          line(row);
          row.clear();
        }
        row += fmt_i(" %4lld", static_cast<long long>(x));
      }
      line(row);
    }
  }
  *out = std::move(s);
  return "";
}

// ---------------------------------------------------------------- binary .swnb
namespace {
constexpr char kMagic[8] = {'S', 'W', 'G', 'N', 'E', 'S', 'T', '1'};
constexpr char kEnd[8] = {'S', 'W', 'G', 'N', 'E', 'N', 'D', '1'};
constexpr uint32_t kVersion = 1, kOrderTag = 0x01020304u;

void put_bytes(std::vector<uint8_t>* o, const void* p, size_t n) {
  const uint8_t* c = static_cast<const uint8_t*>(p);
  o->insert(o->end(), c, c + n);
}
template <class T>
void put(std::vector<uint8_t>* o, T v) {
  put_bytes(o, &v, sizeof v);
}
void put_str(std::vector<uint8_t>* o, const std::string& s) {
  put<uint32_t>(o, static_cast<uint32_t>(s.size()));
  put_bytes(o, s.data(), s.size());
}
void pad8(std::vector<uint8_t>* o) {
  while (o->size() % 8) o->push_back(0);
}
struct Reader {
  const uint8_t* p;
  size_t n, off = 0;
  bool take(void* dst, size_t k) {
    if (k > n - off || off > n) return false;
    std::memcpy(dst, p + off, k);
    off += k;
    return true;
  }
  template <class T>
  bool get(T* v) {
    return take(v, sizeof *v);
  }
  bool str(std::string* s, uint32_t maxlen) {
    uint32_t len = 0;
    if (!get(&len) || len > maxlen || len > n - off) return false;
    s->assign(reinterpret_cast<const char*>(p + off), len);
    off += len;
    return true;
  }
  bool pad8() {
    while (off % 8) {
      if (off >= n || p[off] != 0) return false;
      ++off;
    }
    return true;
  }
};
}  // namespace

static_assert(sizeof(float) == 4 && sizeof(double) == 8, "IEEE sizes");

std::string to_binary(const NestBnd& b, std::vector<uint8_t>* out) {
  const std::string ve = validate(b);
  if (!ve.empty()) return "invalid content: " + ve;
  if (b.comments.size() > 1000) return "too many comment lines";
  std::vector<uint8_t> o;
  o.reserve(static_cast<size_t>(b.values.size()) * 4 + 4096 + b.xy.size() * 8);
  put_bytes(&o, kMagic, 8);
  put<uint32_t>(&o, kVersion);
  put<uint32_t>(&o, kOrderTag);
  for (int32_t v : {b.n_loc, b.msc, b.mdc, b.coord_kind, b.freq_kind, b.dir_kind, b.quant_kind, int32_t(0)}) put<int32_t>(&o, v);
  put<float>(&o, b.exc_value);
  put<uint32_t>(&o, static_cast<uint32_t>(b.comments.size()));
  put_str(&o, b.head_line);
  for (const std::string& c : b.comments) put_str(&o, c);
  put_str(&o, b.producer);
  put_str(&o, b.source);
  pad8(&o);
  put_bytes(&o, b.xy.data(), b.xy.size() * 8);
  put_bytes(&o, b.freq_hz.data(), b.freq_hz.size() * 4);
  put_bytes(&o, b.dir_deg.data(), b.dir_deg.size() * 4);
  pad8(&o);
  put_bytes(&o, b.status.data(), b.status.size() * 4);
  put_bytes(&o, b.rfac.data(), b.rfac.size() * 4);
  put_bytes(&o, b.fac_digits.data(), b.fac_digits.size() * 4);
  put_bytes(&o, b.fac_e10.data(), b.fac_e10.size() * 4);
  pad8(&o);
  put_bytes(&o, b.values.data(), b.values.size() * 4);
  pad8(&o);
  const uint32_t crc = crc32_update(0, o.data(), o.size());
  put<uint32_t>(&o, crc);
  put<uint32_t>(&o, 0);
  put_bytes(&o, kEnd, 8);
  *out = std::move(o);
  return "";
}

std::string from_binary(const uint8_t* p, size_t n, NestBnd* out) {
  if (!p || n < 64) return "binary too short";
  if (std::memcmp(p, kMagic, 8) != 0) return "bad magic";
  if (std::memcmp(p + n - 8, kEnd, 8) != 0) return "bad end marker (truncated?)";
  uint32_t crc_stored = 0, zero = 1;
  std::memcpy(&crc_stored, p + n - 16, 4);
  std::memcpy(&zero, p + n - 12, 4);
  if (zero != 0) return "bad trailer";
  if (crc32_update(0, p, n - 16) != crc_stored) return "crc mismatch";
  Reader r{p, n - 16};
  r.off = 8;
  uint32_t ver = 0, tag = 0, ncom = 0;
  int32_t hdr[8];
  NestBnd b;
  if (!r.get(&ver) || ver != kVersion) return "unsupported version";
  if (!r.get(&tag) || tag != kOrderTag) return "byte order mismatch";
  for (int32_t& h : hdr)
    if (!r.get(&h)) return "truncated header";
  if (hdr[7] != 0) return "reserved header field not zero";
  if (hdr[0] < 1 || hdr[0] > kMaxLoc || hdr[1] < 1 || hdr[1] > kMaxMsc || hdr[2] < 1 || hdr[2] > kMaxMdc)
    return "dimensions out of range";
  if (int64_t(hdr[0]) * hdr[1] * hdr[2] > kMaxValues) return "dimensions too large";
  // the payload size must match the declared dimensions before anything is allocated
  b.resize(hdr[0], hdr[1], hdr[2]);
  b.coord_kind = hdr[3];
  b.freq_kind = hdr[4];
  b.dir_kind = hdr[5];
  b.quant_kind = hdr[6];
  if (!r.get(&b.exc_value) || !r.get(&ncom) || ncom > 1000) return "bad header";
  if (!r.str(&b.head_line, 4096)) return "bad head line";
  b.comments.resize(ncom);
  for (std::string& c : b.comments)
    if (!r.str(&c, 4096)) return "bad comment";
  if (!r.str(&b.producer, 4096) || !r.str(&b.source, 65536) || !r.pad8()) return "bad provenance";
  const size_t need = b.xy.size() * 8 + b.freq_hz.size() * 4 + b.dir_deg.size() * 4 + b.status.size() * 16 + b.values.size() * 4;
  if (need > r.n - r.off) return "payload truncated";
  if (!r.take(b.xy.data(), b.xy.size() * 8) || !r.take(b.freq_hz.data(), b.freq_hz.size() * 4) ||
      !r.take(b.dir_deg.data(), b.dir_deg.size() * 4) || !r.pad8() || !r.take(b.status.data(), b.status.size() * 4) ||
      !r.take(b.rfac.data(), b.rfac.size() * 4) || !r.take(b.fac_digits.data(), b.fac_digits.size() * 4) ||
      !r.take(b.fac_e10.data(), b.fac_e10.size() * 4) || !r.pad8() || !r.take(b.values.data(), b.values.size() * 4) ||
      !r.pad8())
    return "payload truncated";
  if (r.off != r.n) return "trailing bytes in payload";
  const std::string ve = validate(b);
  if (!ve.empty()) return "invalid content: " + ve;
  *out = std::move(b);
  return "";
}

std::string compare(const NestBnd& a, const NestBnd& b) {
  if (a.n_loc != b.n_loc || a.msc != b.msc || a.mdc != b.mdc) return "dimensions differ";
  if (a.coord_kind != b.coord_kind || a.freq_kind != b.freq_kind || a.dir_kind != b.dir_kind || a.quant_kind != b.quant_kind)
    return "kinds differ";
  if (std::memcmp(&a.exc_value, &b.exc_value, 4) != 0) return "exception value differs";
  if (a.head_line != b.head_line || a.comments != b.comments) return "header text differs";
  if (a.xy.size() != b.xy.size() || std::memcmp(a.xy.data(), b.xy.data(), a.xy.size() * 8) != 0) return "coordinates differ";
  if (std::memcmp(a.freq_hz.data(), b.freq_hz.data(), a.freq_hz.size() * 4) != 0) return "frequencies differ";
  if (std::memcmp(a.dir_deg.data(), b.dir_deg.data(), a.dir_deg.size() * 4) != 0) return "directions differ";
  const int64_t nb = a.nbin();
  for (size_t i = 0; i < static_cast<size_t>(a.n_loc); ++i) {
    if (a.status[i] != b.status[i]) return "status differs at location " + std::to_string(i + 1);
    if (std::memcmp(&a.rfac[i], &b.rfac[i], 4) != 0 || a.fac_digits[i] != b.fac_digits[i] || a.fac_e10[i] != b.fac_e10[i])
      return "factor differs at location " + std::to_string(i + 1);
    if (std::memcmp(a.values.data() + int64_t(i) * nb, b.values.data() + int64_t(i) * nb, static_cast<size_t>(nb) * 4) != 0)
      return "values differ at location " + std::to_string(i + 1);
  }
  return "";
}

}  // namespace nest
}  // namespace swg
