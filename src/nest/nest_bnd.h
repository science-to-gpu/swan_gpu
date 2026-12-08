// SwgNestBnd — nest boundary spectra in the exact form a SWAN 41.51 nest reads them (lane m1b-canairy-serve).
//
// A SWAN parent writes NESTOUT as an ASCII "Swan standard spectral file" (SWSPEC/WRSPEC,
// swanout2.ftn:1719-2079, swanser.ftn:5448-5579); the nest reads it with BCFILE (swanpre2.ftn:3878-4366)
// and RESPEC/the heading loop (swanmain.ftn:8170-8200, 8361-8793): per location a heading NODATA|ZERO
// (spectrum := 0) or FACTOR + RFAC (REAL, list-directed) and MSC rows of MDC values read as REAL.
//
// NestBnd holds exactly those file-equivalent values (coordinates, frequencies, directions, RFAC, values
// as REAL) so that a binary/VRAM handoff gives a nest bit-for-bit the input the ASCII file would give
// (ADR-0005 / canAIry_waves ABI req (d): pre-transformed arrays, no ASCII parsing).  The ASCII writer
// reproduces SWAN's formatting byte for byte and refuses (fail closed) whenever the values cannot be
// written losslessly.  Only stationary 2-D spectral files are supported; TIME (nonstationary) and 1-D
// files are refused.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace swg {
namespace nest {

enum CoordKind : int32_t { kLocations = 0, kLonLat = 1 };  // 'LOCATIONS' (2F14.4) | 'LONLAT' (2F12.6)
enum FreqKind : int32_t { kRFreq = 0, kAFreq = 1 };
enum DirKind : int32_t { kNDir = 0, kCDir = 1 };           // nautical | Cartesian degrees
enum QuantKind : int32_t { kVaDens = 0, kEnDens = 1 };

// limits enforced by validate() (protocol inputs are untrusted)
constexpr int32_t kMaxLoc = 1000000, kMaxMsc = 1000, kMaxMdc = 3600;
constexpr int64_t kMaxValues = int64_t(1) << 31;

struct NestBnd {
  int32_t n_loc = 0, msc = 0, mdc = 0;
  int32_t coord_kind = kLonLat, freq_kind = kRFreq, dir_kind = kNDir, quant_kind = kVaDens;
  float exc_value = -99.0f;            // OVEXCV(22) as written (E14.4) and read back
  std::string head_line;               // line 1 ('SWAN   1 ... version'), exact
  std::vector<std::string> comments;   // '$' lines after line 1, exact (no newline)
  std::vector<double> xy;              // [n_loc][2] coordinates as in the file
  std::vector<float> freq_hz;          // [msc] as READ (REAL)
  std::vector<float> dir_deg;          // [mdc] as READ (REAL), file order
  std::vector<int32_t> status;         // [n_loc] kFactor | kZero | kNoData (nest_point.h)
  std::vector<float> rfac;             // [n_loc] FACTOR as READ (REAL); 0 unless kFactor
  std::vector<int32_t> fac_digits;     // [n_loc] exact E18.8 text: 0.DDDDDDDD E fac_e10 (0 unless kFactor)
  std::vector<int32_t> fac_e10;        // [n_loc]
  std::vector<float> values;           // [n_loc][msc][mdc] as RESPEC reads them; 0 unless kFactor
  std::string producer, source;        // provenance (binary only; not part of the SWAN file)

  int64_t nbin() const { return int64_t(msc) * int64_t(mdc); }
  // all arrays sized from n_loc/msc/mdc, values zero
  void resize(int32_t n, int32_t nsc, int32_t ndc);
};

// Structural + value validation (fail closed): limits, enum ranges, array sizes, finite numbers,
// positive strictly increasing frequencies, strictly monotone directions, canonical zeros for
// ZERO/NODATA rows, RFAC > 0 and consistent with its digits for FACTOR rows. "" when valid.
std::string validate(const NestBnd& b);

// --- SWAN ASCII spectral file (2-D, stationary) -------------------------------------------------
// read: strict parse; returns "" or an error naming the line.
std::string read_ascii(const std::string& text, NestBnd* out);
std::string read_ascii_file(const std::string& path, NestBnd* out);
// write: byte-exact SWAN formatting; refuses ("" on success) when a value is not representable
// losslessly in SWAN's format (non-integral or out-of-field values, inexact RFAC/frequency text).
std::string write_ascii(const NestBnd& b, std::string* out);

// --- binary .swnb (checksummed, canonical: same content → same bytes) ------------------------------
std::string to_binary(const NestBnd& b, std::vector<uint8_t>* out);
std::string from_binary(const uint8_t* p, size_t n, NestBnd* out);

// equality of everything a nest reads plus header text (bitwise for floats); "" when equal,
// otherwise the first difference
std::string compare(const NestBnd& a, const NestBnd& b);

// --- Fortran edit descriptors used by SWSPEC/WRSPEC (gfortran, default rounding) --------------------
// Ew.d for a REAL value (8 significant digits for E18.8): "0.DDDDDDDDE+XX" right-justified.
std::string fortran_e(double v, int w, int d);
// decimal digits of the E18.8 text of v > 0: v ≈ 0.digits × 10^e10, digits in [10^7, 10^8)
void e8_digits(float v, int32_t* digits, int32_t* e10);
// REAL value a list-directed READ gives for 0.digits E e10 (correctly rounded, strtof)
float e8_value(int32_t digits, int32_t e10);
std::string e8_text(int32_t digits, int32_t e10);  // the 18-character field

}  // namespace nest
}  // namespace swg
