// V0 unit tests of the operational P4 batch host helpers (lane m2-p4-operational, src/nest/p4_batch.h):
// MAT-5 writer/parser (SWRMAT layout, NaN pattern, refusals), ROI rectangle / quantity names, tiles, and the
// batch capsule identity check that keeps every non-forcing input of a distinct-forcing batch bitwise equal to case 0.
// Host only: runs on the cpu and the cuda build alike (no device, no files).
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "abi/swg.h"
#include "capsule/capsule.h"
#include "nest/p4_batch.h"
#include "roi/roi_capi.h"

using namespace swg::nest;

static int g_fail = 0, g_pass = 0;
#define CHECK(c)                                               \
  do {                                                         \
    if (c) {                                                   \
      ++g_pass;                                                \
    } else {                                                   \
      ++g_fail;                                                \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); \
    }                                                          \
  } while (0)

namespace {

uint32_t fbits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
uint32_t rd32(const std::vector<uint8_t>& b, size_t o) {
  uint32_t v = 0;
  for (size_t i = 0; i < 4; ++i) v |= static_cast<uint32_t>(b[o + i]) << (8 * i);
  return v;
}

// ---- MAT-5 -------------------------------------------------------------------------------------------------------
void test_mat5() {
  MatVar a;
  a.name = "Dir";  // small-element name (<= 4 bytes)
  a.nrow = 2;
  a.ncol = 3;
  a.bits = {1u, 2u, 3u, 4u, 5u, kMatNanBits};
  MatVar b;
  b.name = "RTpeak";  // normal name element (> 4 bytes, padded)
  b.nrow = 1;
  b.ncol = 1;
  b.bits = {fbits(-0.0f)};
  std::vector<uint8_t> bytes;
  CHECK(mat5_bytes({a, b}, "MATLAB 5.0 MAT-file, unit", &bytes).empty());
  CHECK(bytes.size() >= 128 && bytes[126] == 'I' && bytes[127] == 'M' && bytes[124] == 0x00 && bytes[125] == 0x01);
  CHECK(bytes.size() % 8 == 0);
  CHECK(std::memcmp(bytes.data(), "MATLAB 5.0 MAT-file, unit", 25) == 0 && bytes[25] == ' ' && bytes[115] == ' ');
  // first element: miMATRIX, flags (mxSINGLE_CLASS = 7), dims [2 3], small name 'Dir', miSINGLE data column-major
  CHECK(rd32(bytes, 128) == 14u);
  const uint32_t n0 = rd32(bytes, 132);
  CHECK(n0 == 16u + 16u + 8u + 8u + 24u);  // flags + dims + small name + data tag + 6 floats (24, already 8-aligned)
  CHECK(rd32(bytes, 136) == 6u && rd32(bytes, 140) == 8u && rd32(bytes, 144) == 7u && rd32(bytes, 148) == 0u);
  CHECK(rd32(bytes, 152) == 5u && rd32(bytes, 156) == 8u && rd32(bytes, 160) == 2u && rd32(bytes, 164) == 3u);
  CHECK(rd32(bytes, 168) == (1u | (3u << 16)) && bytes[172] == 'D' && bytes[173] == 'i' && bytes[174] == 'r' && bytes[175] == 0);
  CHECK(rd32(bytes, 176) == 7u && rd32(bytes, 180) == 24u && rd32(bytes, 184) == 1u && rd32(bytes, 204) == kMatNanBits);
  std::vector<MatVar> back;
  CHECK(mat5_parse(bytes, &back).empty());
  CHECK(back.size() == 2);
  if (back.size() == 2) {
    CHECK(back[0].name == "Dir" && back[0].nrow == 2 && back[0].ncol == 3 && back[0].bits == a.bits);
    CHECK(back[1].name == "RTpeak" && back[1].nrow == 1 && back[1].ncol == 1 && back[1].bits == b.bits);
  }
  // writer refusals
  std::vector<uint8_t> tmp;
  CHECK(!mat5_bytes({a, a}, "", &tmp).empty());  // duplicate
  MatVar bad = a;
  bad.name = "1x";
  CHECK(!mat5_bytes({bad}, "", &tmp).empty());
  bad.name = "";
  CHECK(!mat5_bytes({bad}, "", &tmp).empty());
  bad = a;
  bad.bits.pop_back();
  CHECK(!mat5_bytes({bad}, "", &tmp).empty());  // size mismatch
  bad = a;
  bad.nrow = 0;
  CHECK(!mat5_bytes({bad}, "", &tmp).empty());
  // parser refusals: bad magic, truncated element, wrong element type, wrong data type
  std::vector<uint8_t> m = bytes;
  m[126] = 'M';
  CHECK(!mat5_parse(m, &back).empty());
  m = bytes;
  m.resize(m.size() - 8);
  CHECK(!mat5_parse(m, &back).empty());
  m = bytes;
  m[128] = 15;  // miCOMPRESSED
  CHECK(!mat5_parse(m, &back).empty());
  m = bytes;
  m[176] = 9;  // miDOUBLE data
  CHECK(!mat5_parse(m, &back).empty());
  m = bytes;
  m[164] = 4;  // dims 2 x 4 vs 6 values
  CHECK(!mat5_parse(m, &back).empty());
  // array-flags tag: SWAN 41.51 SWRMAT writes mInt32 = 5 (swanout2.ftn:2843,2958), MATLAB miUINT32 = 6: both parse
  m = bytes;
  m[136] = 5;
  CHECK(mat5_parse(m, &back).empty() && back.size() == 2 && back[0].bits == a.bits);
  m = bytes;
  m[136] = 7;  // any other tag type
  CHECK(!mat5_parse(m, &back).empty());
  m = bytes;
  m[136] = 5;
  m[144] = 6;  // mxDOUBLE_CLASS with miSINGLE data: wrong class
  CHECK(!mat5_parse(m, &back).empty());
  m = bytes;
  m[136] = 5;
  m[145] = 0x08;  // complex flag (0x800)
  CHECK(!mat5_parse(m, &back).empty());
  // header text longer than 116 bytes is cut (the header stays 128 bytes)
  CHECK(mat5_bytes({b}, std::string(300, 'x'), &tmp).empty() && tmp.size() > 128 && tmp[115] == 'x' && tmp[116] == 0);
}

// ---- ROI rectangle, quantities, MAT conversion ------------------------------------------------------------------------
void test_roi() {
  CHECK(roi_rect_check(RoiRect{0, 0, 5, 4}, 5, 4).empty());
  CHECK(!roi_rect_check(RoiRect{1, 0, 5, 4}, 5, 4).empty());
  CHECK(!roi_rect_check(RoiRect{0, 1, 5, 4}, 5, 4).empty());
  CHECK(!roi_rect_check(RoiRect{-1, 0, 2, 2}, 5, 4).empty());
  CHECK(!roi_rect_check(RoiRect{0, 0, 0, 2}, 5, 4).empty());
  std::vector<int32_t> nodes;
  roi_rect_nodes(RoiRect{1, 2, 3, 2}, 10, &nodes);
  CHECK((nodes == std::vector<int32_t>{21, 22, 23, 31, 32, 33}));

  int32_t n_ok = 0;
  for (int32_t q = 0; q < SWG_ROI_NQTY; ++q) {
    const char* kw = roi_qty_keyword(q);
    const char* mn = roi_qty_matname(q);
    int32_t back = -1;
    if (kw && mn && roi_qty_from_keyword(kw, &back) && back == q) ++n_ok;
  }
  CHECK(n_ok == SWG_ROI_NQTY);
  int32_t q = -1;
  CHECK(!roi_qty_from_keyword("HSIGN", &q) && !roi_qty_from_keyword("hs", &q));
  CHECK(roi_qty_matname(SWG_ROI_NQTY) == nullptr && roi_qty_keyword(-1) == nullptr);
  CHECK(std::string(roi_qty_matname(SWG_ROI_HS)) == "Hsig" && std::string(roi_qty_matname(SWG_ROI_RTP)) == "RTpeak" &&
        std::string(roi_qty_matname(SWG_ROI_DEP)) == "Depth" && std::string(roi_qty_matname(SWG_ROI_PDIR)) == "PkDir");

  // 3 x 2 rectangle, quantities HS and DIR; OVEXCV (-9 / -999) → NaN pattern, everything else bit for bit
  SwgRoiSwanParams p;
  swg_roi_default_params(&p);
  const RoiRect r{0, 0, 3, 2};
  const std::vector<int32_t> qty = {SWG_ROI_HS, SWG_ROI_DIR};
  std::vector<float> vals(6 * 2);
  for (size_t i = 0; i < 6; ++i) {
    vals[2 * i] = 0.5f + static_cast<float>(i);
    vals[2 * i + 1] = 10.0f * static_cast<float>(i);
  }
  vals[2 * 4] = p.ovexcv[SWG_ROI_HS];       // node 4 = (ix 1, iy 1): HS undefined
  vals[2 * 5 + 1] = p.ovexcv[SWG_ROI_DIR];  // node 5 = (ix 2, iy 1): DIR undefined
  vals[2 * 0] = -0.0f;                      // a signed zero is a value, not an exception
  std::vector<MatVar> mv;
  CHECK(roi_values_to_mat(r, qty, p.ovexcv, vals, &mv).empty());
  CHECK(mv.size() == 2);
  if (mv.size() == 2) {
    CHECK(mv[0].name == "Hsig" && mv[0].nrow == 2 && mv[0].ncol == 3);
    CHECK(mv[1].name == "Dir");
    // column-major [ny][nx]: element (iy, ix) at iy + ix*ny; node (ix, iy) = ix + iy*nx
    CHECK(mv[0].bits[0] == fbits(-0.0f));           // (0, 0)
    CHECK(mv[0].bits[1] == fbits(3.5f));            // (iy 1, ix 0) = node 3
    CHECK(mv[0].bits[2] == fbits(1.5f));            // (iy 0, ix 1) = node 1
    CHECK(mv[0].bits[3] == kMatNanBits);            // (iy 1, ix 1) = node 4 → OVEXCV
    CHECK(mv[1].bits[5] == kMatNanBits);            // (iy 1, ix 2) = node 5 → OVEXCV
    CHECK(mv[1].bits[4] == fbits(20.0f));           // (iy 0, ix 2) = node 2
  }
  // SWRMAT (swanout2.ftn:3027-3032): DUMVAL = 0 never maps a value to NANVAL (an exact 0 stays 0)
  {
    float zexc[SWG_ROI_NQTY] = {};
    std::vector<float> zv(6 * 2, 0.0f);
    std::vector<MatVar> zm;
    CHECK(roi_values_to_mat(r, qty, zexc, zv, &zm).empty() && zm.size() == 2 && zm[0].bits[0] == 0u && zm[1].bits[5] == 0u);
  }
  vals.pop_back();
  CHECK(!roi_values_to_mat(r, qty, p.ovexcv, vals, &mv).empty());
}

// ---- tiles ---------------------------------------------------------------------------------------------------------
void test_tile() {
  CHECK(check_tile(12, 12).empty() && check_tile(12, 6).empty() && check_tile(12, 4).empty() && check_tile(12, 1).empty());
  CHECK(!check_tile(12, 5).empty() && !check_tile(12, 0).empty() && !check_tile(12, 13).empty());
  CHECK(!check_tile(0, 1).empty() && !check_tile(kP4MaxBatch + 1, 1).empty() && check_tile(kP4MaxBatch, kP4MaxBatch).empty());
}

// ---- batch capsule identity ---------------------------------------------------------------------------------------
struct Syn {
  int32_t mcgrd = 4;
  float u10 = 7.5f;
  std::vector<float> ac2 = std::vector<float>(2 * 3 * 4, 0.25f);
  std::vector<float> compda = std::vector<float>(4 * 3, 1.0f);  // [MCGRD][MCMVAR] column-major, 3 columns
  std::string producer = "libswg unit";
  bool extra = false;
  int64_t ac2_shape0 = 2;
};

bool make_capsule(const Syn& s, swg::Capsule* out) {
  swg::MemorySink sink;
  swg::CapsuleWriter w(sink);
  std::string err;
  if (!w.begin()) return false;
  swg::EntryMeta m;
  m.name = "MCGRD";
  m.klass = SWG_CASE;
  m.dtype = SWG_I32;
  m.rank = 0;
  if (!w.put(m, &s.mcgrd, &err)) return false;
  m = swg::EntryMeta();
  m.name = "U10";
  m.klass = SWG_STEP;
  m.dtype = SWG_F32;
  m.rank = 0;
  if (!w.put(m, &s.u10, &err)) return false;
  m = swg::EntryMeta();
  m.name = "AC2";
  m.klass = SWG_STATE;
  m.dtype = SWG_F32;
  m.rank = 3;
  m.shape[0] = s.ac2_shape0;
  m.shape[1] = static_cast<int64_t>(s.ac2.size()) / (s.ac2_shape0 * 4);
  m.shape[2] = 4;
  if (!w.put(m, s.ac2.data(), &err)) return false;
  m = swg::EntryMeta();
  m.name = "COMPDA";
  m.klass = SWG_STATE;
  m.dtype = SWG_F32;
  m.rank = 2;
  m.shape[0] = 4;
  m.shape[1] = 3;
  if (!w.put(m, s.compda.data(), &err)) return false;
  if (s.extra) {
    m = swg::EntryMeta();
    m.name = "EXTRA";
    m.klass = SWG_CASE;
    m.dtype = SWG_I32;
    m.rank = 0;
    if (!w.put(m, &s.mcgrd, &err)) return false;
  }
  if (!w.put_text("meta.producer", SWG_META, s.producer, &err)) return false;
  if (!w.finish()) return false;
  return out->parse(sink.bytes, &err);
}

// diff of a fresh capsule built from `s` against c0 under `pol`; "BUILD-FAILED" when the synthetic capsule is invalid
std::string diff_of(const swg::Capsule& c0, const Syn& s, const CapsuleDiffPolicy& pol) {
  swg::Capsule c;
  if (!make_capsule(s, &c)) return "BUILD-FAILED";
  return capsule_batch_diff(c0, c, pol);
}

void test_capsule_diff() {
  CapsuleDiffPolicy pol;
  pol.free_entries = {"AC2", "U10", "WDIC"};
  pol.free_compda_cols = {2};  // e.g. JWX2
  Syn base;
  swg::Capsule c0;
  CHECK(make_capsule(base, &c0));
  CHECK(diff_of(c0, base, pol).empty());
  Syn s = base;
  s.u10 = 9.0f;  // distinct forcing scalar
  s.ac2[3] = 2.0f;  // per-case initial state
  s.compda[4 + 1] = 3.0f;  // column 2 (free)
  s.producer = "libswg other";  // provenance
  CHECK(diff_of(c0, s, pol).empty());
  s = base;
  s.compda[1] = 5.0f;  // column 1 (e.g. depth): shared tables would be wrong → refused
  CHECK(diff_of(c0, s, pol).find("COMPDA column 1") != std::string::npos);
  s = base;
  s.compda[8] = 5.0f;  // column 3
  CHECK(!diff_of(c0, s, pol).empty() && diff_of(c0, s, pol) != "BUILD-FAILED");
  s = base;
  s.mcgrd = 5;  // case data
  CHECK(diff_of(c0, s, pol).find("MCGRD") != std::string::npos);
  s = base;
  s.extra = true;  // entry set differs
  CHECK(!diff_of(c0, s, pol).empty() && diff_of(c0, s, pol) != "BUILD-FAILED");
  s = base;
  s.ac2_shape0 = 3;  // same byte count, other shape: metadata must be equal even for a free entry
  s.ac2.assign(3 * 2 * 4, 0.25f);
  CHECK(!diff_of(c0, s, pol).empty() && diff_of(c0, s, pol) != "BUILD-FAILED");
  // without free columns COMPDA is compared whole
  CapsuleDiffPolicy strict = pol;
  strict.free_compda_cols.clear();
  s = base;
  s.compda[4 + 1] = 3.0f;
  CHECK(!diff_of(c0, s, strict).empty() && diff_of(c0, s, strict) != "BUILD-FAILED");
  // a non-free scalar that differs is refused
  CapsuleDiffPolicy nou = pol;
  nou.free_entries = {"AC2"};
  s = base;
  s.u10 = 1.0f;
  CHECK(diff_of(c0, s, nou).find("U10") != std::string::npos);
}

}  // namespace

int main() {
  test_mat5();
  test_roi();
  test_tile();
  test_capsule_diff();
  std::printf("test_p4_batch: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
