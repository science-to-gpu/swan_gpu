// Operational P4 batch (lane m2-p4-operational): host-side helpers of swg-serve's batched multi-forcing
// parent → nest chain (ops load_p4 / run_p4, serve.h). Everything here is pure host code with no device or
// file access, so tests/nest/test_p4_batch.cpp proves it on the cpu build.
//
//   capsule_batch_diff  two front-end capsules of one batch differ ONLY in what a distinct forcing may change
//                       (per-case AC2, the COMPDA columns the caller names, U10/WDIC, meta.* provenance); the
//                       batch shares the case-0 tables (KGRPNT, depth, SBOT, triads, ...) bit for bit
//   check_tile          batch B is solved in equal tiles of T resident cases (B % T == 0, 1 <= T <= B)
//   mat5_*              SWAN BLOCK MAT-5 subset (SWRMAT swanout2.ftn: miMATRIX of mxSINGLE_CLASS 2-D matrices,
//                       column-major [MY][MX], exception value OVEXCV → NaN pattern 0x7F800001)
//   roi_qty_*           SWAN keyword / OVSNAM variable name of every SwgRoiQty (tests/roi/mkfixture.py QTY)
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "capsule/capsule.h"

namespace swg {
namespace nest {

constexpr uint32_t kMatNanBits = 0x7F800001u;  // SWRMAT NANVAL (swanout2.ftn:2909, 3027-3032)
constexpr int32_t kP4MaxBatch = 256;           // cases per request (one forecast ensemble), fail closed above

struct CapsuleDiffPolicy {
  std::vector<std::string> free_entries;  // entries that may differ in content (same metadata required)
  std::vector<int32_t> free_compda_cols;  // 1-based COMPDA columns that may differ (all others bitwise equal)
};

// "" when `other` may join a batch whose shared tables were built from `base`; otherwise the first difference.
// Entry sets must be equal (names, order-independent); metadata (class, dtype, rank, shape, lbound, unit,
// sentinel) must be equal for every entry; contents must be equal except free entries, meta.* text and the
// free COMPDA columns (COMPDA must then be a rank-2 F32 [MCGRD][MCMVAR] entry).
std::string capsule_batch_diff(const Capsule& base, const Capsule& other, const CapsuleDiffPolicy& pol);

// "" when batch B can be solved in tiles of T resident cases.
std::string check_tile(int64_t batch, int64_t tile);

struct MatVar {
  std::string name;
  int32_t nrow = 0, ncol = 0;   // [MY][MX] as SWAN writes it (nrow = MY)
  std::vector<uint32_t> bits;   // column-major (row index fastest), raw IEEE-754 bits
};

// Serializes a little-endian MAT-5 file (128-byte header, one miMATRIX element per variable, uncompressed).
// Refuses empty names, names longer than 63 bytes, non-identifier names, duplicates and size mismatches.
std::string mat5_bytes(const std::vector<MatVar>& vars, const std::string& header_text, std::vector<uint8_t>* out);
// Parses what mat5_bytes writes (and SWAN's own BLOCK files): 2-D single matrices only, strict sizes.
std::string mat5_parse(const std::vector<uint8_t>& b, std::vector<MatVar>* out);

// SwgRoiQty ↔ names. Returns false / nullptr for an unknown value.
bool roi_qty_from_keyword(const std::string& kw, int32_t* q);  // "HS", "TM01", "RTP", "TPS", "DIR", ... "URMS"
const char* roi_qty_keyword(int32_t q);
const char* roi_qty_matname(int32_t q);                       // "Hsig", "Tm01", "RTpeak", ...

// ROI rectangle [ix0, ix0+nx) × [iy0, iy0+ny) of an MXC × MYC grid; node index = ix + iy*MXC (roi_capi.h).
struct RoiRect {
  int32_t ix0 = 0, iy0 = 0, nx = 0, ny = 0;
};
std::string roi_rect_check(const RoiRect& r, int32_t mxc, int32_t myc);
void roi_rect_nodes(const RoiRect& r, int32_t mxc, std::vector<int32_t>* nodes);  // iy outer, ix inner
// Extractor values [n_roi][nqty] (node order of roi_rect_nodes) → one MAT variable per quantity, [ny][nx]
// column-major; a value equal to the quantity's OVEXCV becomes 0x7F800001 exactly as SWRMAT writes it.
std::string roi_values_to_mat(const RoiRect& r, const std::vector<int32_t>& qty, const float* ovexcv,
                              const std::vector<float>& values, std::vector<MatVar>* out);

}  // namespace nest
}  // namespace swg
