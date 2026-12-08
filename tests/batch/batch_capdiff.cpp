// batch_capdiff: entry-state semantics probe of the inverse-batch engine (lane m2-inverse-engine).
// Compares the dispatch-entry state of two capsules (A = reference, B = probe) row by row, and optionally the AC2
// of B against a SWAN hotfile. Used to establish (and gate) what the engine's init modes must reproduce:
//   cold init      B = variant capsule vs A = base capsule: which AC2 rows / COMPDA columns depend on the bathymetry
//   ICOND = 4      B = INIT HOTSTART capsule vs --hot: rows that differ from the hotfile (boundary re-application)
// Output: one JSON object on stdout. Exit 0 = compared, 2 = usage / load error.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "nest/nest_handoff.h"

namespace {

int32_t geti(const swg::Capsule& c, const char* n) {
  int32_t v = -1;
  c.get_i32(n, &v);
  return v;
}

const float* getf(const swg::Capsule& c, const char* n, uint64_t* count) {
  *count = 0;
  return c.f32_array(n, count);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: batch_capdiff <capA> <capB> [--hot <hotfile>]\n");
    return 2;
  }
  std::string hot;
  for (int i = 3; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--hot") hot = argv[i + 1];
  swg::Capsule a, b;
  std::string err;
  if (!a.load(argv[1], &err) || !b.load(argv[2], &err)) {
    std::fprintf(stderr, "batch_capdiff: %s\n", err.c_str());
    return 2;
  }
  const int32_t mcgrd = geti(a, "MCGRD"), mdc = geti(a, "MDC"), msc = geti(a, "MSC"), mcmvar = geti(a, "MCMVAR");
  if (mcgrd != geti(b, "MCGRD") || mdc != geti(b, "MDC") || msc != geti(b, "MSC") || mcmvar != geti(b, "MCMVAR")) {
    std::fprintf(stderr, "batch_capdiff: dimensions differ\n");
    return 2;
  }
  const int64_t nb = static_cast<int64_t>(mdc) * msc;
  uint64_t na = 0, nbb = 0, ca = 0, cb = 0;
  const float* aa = getf(a, "AC2", &na);
  const float* ab = getf(b, "AC2", &nbb);
  const float* da = getf(a, "COMPDA", &ca);
  const float* db = getf(b, "COMPDA", &cb);
  if (!aa || !ab || !da || !db || na != nbb || ca != cb) {
    std::fprintf(stderr, "batch_capdiff: AC2/COMPDA missing or of different size\n");
    return 2;
  }
  auto row_eq = [&](const float* x, const float* y, int64_t k) { return std::memcmp(x + k * nb, y + k * nb, static_cast<size_t>(nb) * 4) == 0; };
  auto row_zero = [&](const float* x, int64_t k) {
    const uint32_t* u = reinterpret_cast<const uint32_t*>(x + k * nb);
    for (int64_t i = 0; i < nb; ++i)
      if (u[i] != 0u) return false;
    return true;
  };
  std::string j = "{\"mcgrd\":" + std::to_string(mcgrd) + ",\"icond_a\":" + std::to_string(geti(a, "ICOND")) + ",\"icond_b\":" + std::to_string(geti(b, "ICOND"));
  int64_t diff_rows = 0, nonzero_a = 0, nonzero_b = 0;
  std::string first;
  for (int64_t k = 0; k < mcgrd; ++k) {
    if (!row_zero(aa, k)) ++nonzero_a;
    if (!row_zero(ab, k)) ++nonzero_b;
    if (!row_eq(aa, ab, k)) {
      if (diff_rows < 16) first += (diff_rows ? "," : "") + std::to_string(k + 1);
      ++diff_rows;
    }
  }
  j += ",\"ac2\":{\"rows_differ\":" + std::to_string(diff_rows) + ",\"first_k\":[" + first + "],\"nonzero_rows_a\":" + std::to_string(nonzero_a) +
       ",\"nonzero_rows_b\":" + std::to_string(nonzero_b) + "}";
  std::string cols;
  for (int32_t c = 0; c < mcmvar; ++c) {
    int64_t d = 0;
    for (int64_t k = 0; k < mcgrd; ++k) d += std::memcmp(da + c * static_cast<int64_t>(mcgrd) + k, db + c * static_cast<int64_t>(mcgrd) + k, 4) != 0;
    if (d) cols += std::string(cols.empty() ? "" : ",") + "\"" + std::to_string(c + 1) + "\":" + std::to_string(d);
  }
  j += ",\"compda_cols_differ\":{" + cols + "}";
  if (!hot.empty()) {
    swg::nest::HotFile hf;
    const std::string e = swg::nest::read_hotfile(hot, mcgrd, &hf);
    if (!e.empty()) {
      std::fprintf(stderr, "batch_capdiff: %s\n", e.c_str());
      return 2;
    }
    int64_t hd = 0, hd_eq_a = 0, hd_zero = 0;
    std::string hf_first;
    for (int64_t k = 0; k < mcgrd; ++k) {
      if (std::memcmp(hf.ac2.data() + k * nb, ab + k * nb, static_cast<size_t>(nb) * 4) != 0) {
        if (hd < 16) hf_first += (hd ? "," : "") + std::to_string(k + 1);
        ++hd;
        if (row_eq(aa, ab, k)) ++hd_eq_a;
        if (row_zero(ab, k)) ++hd_zero;
      }
    }
    j += ",\"hot\":{\"rows_differ_b\":" + std::to_string(hd) + ",\"first_k\":[" + hf_first + "],\"of_which_equal_a\":" + std::to_string(hd_eq_a) +
         ",\"of_which_zero_b\":" + std::to_string(hd_zero) + "}";
  }
  j += "}";
  std::printf("%s\n", j.c_str());
  return 0;
}
