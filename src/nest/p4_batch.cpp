// Operational P4 batch host helpers (lane m2-p4-operational). See p4_batch.h.
#include "nest/p4_batch.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <map>
#include <set>

#include "abi/swg.h"
#include "roi/roi_capi.h"

namespace swg {
namespace nest {

namespace {

std::string meta_diff(const EntryMeta& a, const EntryMeta& b) {
  if (a.unit != b.unit) return "unit";
  if (a.klass != b.klass) return "class";
  if (a.dtype != b.dtype) return "dtype";
  if (a.rank != b.rank) return "rank";
  for (int i = 0; i < kMaxRank; ++i) {
    if (a.shape[i] != b.shape[i]) return "shape";
    if (a.lbound[i] != b.lbound[i]) return "lbound";
  }
  if (a.has_sentinel != b.has_sentinel || a.sentinel != b.sentinel) return "sentinel";
  return "";
}

void put_u32(std::vector<uint8_t>* o, uint32_t v) {
  for (int i = 0; i < 4; ++i) o->push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
void put_i32(std::vector<uint8_t>* o, int32_t v) { put_u32(o, static_cast<uint32_t>(v)); }
void pad8(std::vector<uint8_t>* o) {
  while (o->size() % 8 != 0) o->push_back(0);
}
uint32_t get_u32(const std::vector<uint8_t>& b, size_t o) {
  uint32_t v = 0;
  for (size_t i = 0; i < 4; ++i) v |= static_cast<uint32_t>(b[o + i]) << (8 * i);
  return v;
}
size_t up8(size_t n) { return (n + 7) / 8 * 8; }

bool ident_ok(const std::string& s) {
  if (s.empty() || s.size() > 63 || !std::isalpha(static_cast<unsigned char>(s[0]))) return false;
  for (char c : s)
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) return false;
  return true;
}

struct QtyName {
  int32_t q;
  const char* kw;
  const char* mat;
};
// SwgRoiQty → SWAN output keyword and OVSNAM MAT-5 variable name (tests/roi/mkfixture.py QTY, swanmain.ftn OVSNAM)
constexpr QtyName kQty[SWG_ROI_NQTY] = {
    {SWG_ROI_HS, "HS", "Hsig"},      {SWG_ROI_TM01, "TM01", "Tm01"}, {SWG_ROI_RTP, "RTP", "RTpeak"},
    {SWG_ROI_TPS, "TPS", "TPsmoo"},  {SWG_ROI_DIR, "DIR", "Dir"},    {SWG_ROI_DSPR, "DSPR", "Dspr"},
    {SWG_ROI_QB, "QB", "Qb"},        {SWG_ROI_DISSURF, "DISSURF", "Ssurf"}, {SWG_ROI_UBOT, "UBOT", "Ubot"},
    {SWG_ROI_PDIR, "PDIR", "PkDir"}, {SWG_ROI_DEP, "DEP", "Depth"},  {SWG_ROI_URMS, "URMS", "Urms"}};

}  // namespace

std::string capsule_batch_diff(const Capsule& base, const Capsule& other, const CapsuleDiffPolicy& pol) {
  std::map<std::string, const Entry*> bm;
  for (const Entry& e : base.entries()) bm[e.meta.name] = &e;
  if (bm.size() != base.entries().size()) return "base capsule has duplicate entry names";
  if (other.entries().size() != base.entries().size())
    return "entry count " + std::to_string(other.entries().size()) + " != base " + std::to_string(base.entries().size());
  const std::set<std::string> free_e(pol.free_entries.begin(), pol.free_entries.end());
  std::set<std::string> seen_other;
  for (const Entry& e : other.entries()) {
    if (!seen_other.insert(e.meta.name).second) return "capsule has duplicate entry '" + e.meta.name + "'";
    auto it = bm.find(e.meta.name);
    if (it == bm.end()) return "entry '" + e.meta.name + "' is not in the base capsule";
    const Entry& b = *it->second;
    // provenance text (meta.producer etc.) may differ in content and length between builds
    if (e.meta.name.compare(0, 5, "meta.") == 0 && e.meta.klass == SWG_META && b.meta.klass == SWG_META &&
        e.meta.dtype == SWG_CHAR && b.meta.dtype == SWG_CHAR)
      continue;
    const std::string md = meta_diff(b.meta, e.meta);
    if (!md.empty()) return "entry '" + e.meta.name + "' differs in " + md;
    if (b.bytes != e.bytes || b.count != e.count) return "entry '" + e.meta.name + "' differs in size";
    if (free_e.count(e.meta.name)) continue;
    if (e.bytes == 0) continue;
    if (e.meta.name == "COMPDA" && !pol.free_compda_cols.empty()) {
      if (e.meta.rank != 2 || e.meta.dtype != SWG_F32 || e.meta.shape[0] < 1 || e.meta.shape[1] < 1)
        return "COMPDA is not a rank-2 REAL*4 array";
      const uint64_t rows = static_cast<uint64_t>(e.meta.shape[0]), cols = static_cast<uint64_t>(e.meta.shape[1]);
      if (rows * cols * 4u != e.bytes) return "COMPDA size does not match its shape";
      const std::set<int32_t> fc(pol.free_compda_cols.begin(), pol.free_compda_cols.end());
      for (uint64_t j = 0; j < cols; ++j) {
        if (fc.count(static_cast<int32_t>(j + 1))) continue;
        if (std::memcmp(b.data + j * rows * 4u, e.data + j * rows * 4u, static_cast<size_t>(rows * 4u)) != 0)
          return "COMPDA column " + std::to_string(j + 1) + " differs (only forcing columns may differ in a batch)";
      }
      continue;
    }
    if (std::memcmp(b.data, e.data, static_cast<size_t>(e.bytes)) != 0)
      return "entry '" + e.meta.name + "' differs (only forcing entries may differ in a batch)";
  }
  return "";
}

std::string check_tile(int64_t batch, int64_t tile) {
  if (batch < 1 || batch > kP4MaxBatch) return "batch must be in [1, " + std::to_string(kP4MaxBatch) + "]";
  if (tile < 1 || tile > batch) return "tile must be in [1, batch]";
  if (batch % tile != 0) return "batch " + std::to_string(batch) + " is not a multiple of tile " + std::to_string(tile);
  return "";
}

std::string mat5_bytes(const std::vector<MatVar>& vars, const std::string& header_text, std::vector<uint8_t>* out) {
  std::set<std::string> seen;
  for (const MatVar& v : vars) {
    if (!ident_ok(v.name)) return "bad MAT variable name '" + v.name + "'";
    if (!seen.insert(v.name).second) return "duplicate MAT variable '" + v.name + "'";
    if (v.nrow < 1 || v.ncol < 1) return "MAT variable '" + v.name + "' has an empty shape";
    if (v.bits.size() != static_cast<size_t>(v.nrow) * static_cast<size_t>(v.ncol))
      return "MAT variable '" + v.name + "' size does not match its shape";
    if (v.bits.size() * 4u > 0x7FFFFFF0u) return "MAT variable '" + v.name + "' too large";
  }
  std::vector<uint8_t>& o = *out;
  o.clear();
  std::string h = header_text.substr(0, 116);
  h.resize(116, ' ');
  o.insert(o.end(), h.begin(), h.end());
  o.resize(124, 0);       // subsystem data offset: none
  o.push_back(0x00);      // version 0x0100, little-endian
  o.push_back(0x01);
  o.push_back('I');
  o.push_back('M');
  for (const MatVar& v : vars) {
    std::vector<uint8_t> p;
    put_u32(&p, 6);  // miUINT32 array flags
    put_u32(&p, 8);
    put_u32(&p, 7);  // mxSINGLE_CLASS, no flags
    put_u32(&p, 0);
    put_u32(&p, 5);  // miINT32 dimensions
    put_u32(&p, 8);
    put_i32(&p, v.nrow);
    put_i32(&p, v.ncol);
    const uint32_t nl = static_cast<uint32_t>(v.name.size());
    if (nl <= 4) {  // small data element
      put_u32(&p, 1u | (nl << 16));
      p.insert(p.end(), v.name.begin(), v.name.end());
      pad8(&p);
    } else {
      put_u32(&p, 1);  // miINT8
      put_u32(&p, nl);
      p.insert(p.end(), v.name.begin(), v.name.end());
      pad8(&p);
    }
    put_u32(&p, 7);  // miSINGLE
    put_u32(&p, static_cast<uint32_t>(v.bits.size() * 4u));
    for (uint32_t x : v.bits) put_u32(&p, x);
    pad8(&p);
    put_u32(&o, 14);  // miMATRIX
    put_u32(&o, static_cast<uint32_t>(p.size()));
    o.insert(o.end(), p.begin(), p.end());
  }
  return "";
}

std::string mat5_parse(const std::vector<uint8_t>& b, std::vector<MatVar>* out) {
  out->clear();
  if (b.size() < 128 || b[126] != 'I' || b[127] != 'M') return "not a little-endian MAT-5 file";
  std::set<std::string> seen;
  size_t o = 128;
  while (o < b.size()) {
    if (b.size() - o < 8) return "truncated element tag";
    const uint32_t t = get_u32(b, o), n = get_u32(b, o + 4);
    if (t != 14) return "element type " + std::to_string(t) + " (only uncompressed miMATRIX)";
    if (b.size() - o - 8 < n) return "truncated miMATRIX";
    const size_t end = o + 8 + n;
    size_t p = o + 8;
    struct Sub {
      uint32_t type;
      size_t off, len;
    };
    std::vector<Sub> sub;
    while (p < end) {
      if (end - p < 8) return "truncated sub-element";
      const uint32_t tt = get_u32(b, p);
      if (tt >> 16) {
        const size_t len = tt >> 16;
        if (len > 4) return "bad small element";
        sub.push_back({tt & 0xFFFFu, p + 4, len});
        p += 8;
      } else {
        const size_t len = get_u32(b, p + 4);
        if (end - p - 8 < len) return "sub-element overruns its matrix";
        sub.push_back({tt, p + 8, len});
        p += 8 + up8(len);
      }
    }
    if (p > o + 8 + up8(n)) return "sub-elements overrun the matrix";
    if (sub.size() != 4) return "matrix with " + std::to_string(sub.size()) + " sub-elements (expected 4)";
    // array flags: miUINT32 (6, MATLAB) or miINT32 (5: SWAN 41.51 SWRMAT writes mInt32, swanout2.ftn:2843,2958)
    if ((sub[0].type != 6 && sub[0].type != 5) || sub[0].len != 8) return "bad array flags";
    {
      const uint32_t flags = get_u32(b, sub[0].off);
      if ((flags & 0xFFu) != 7u) return "array class is not mxSINGLE_CLASS";
      if ((flags & 0x800u) != 0u) return "complex matrix";
    }
    if (sub[1].type != 5 || sub[1].len != 8) return "not a 2-D matrix";
    if (sub[2].type != 1) return "bad name element";
    if (sub[3].type != 7) return "not single precision data";
    MatVar v;
    v.nrow = static_cast<int32_t>(get_u32(b, sub[1].off));
    v.ncol = static_cast<int32_t>(get_u32(b, sub[1].off + 4));
    v.name.assign(reinterpret_cast<const char*>(b.data() + sub[2].off), sub[2].len);
    if (v.nrow < 1 || v.ncol < 1) return "empty matrix '" + v.name + "'";
    const size_t cnt = static_cast<size_t>(v.nrow) * static_cast<size_t>(v.ncol);
    if (sub[3].len != cnt * 4u) return "matrix '" + v.name + "' data size does not match its dimensions";
    if (!seen.insert(v.name).second) return "duplicate variable '" + v.name + "'";
    v.bits.resize(cnt);
    for (size_t i = 0; i < cnt; ++i) v.bits[i] = get_u32(b, sub[3].off + 4 * i);
    out->push_back(std::move(v));
    o = o + 8 + up8(n);
  }
  return "";
}

bool roi_qty_from_keyword(const std::string& kw, int32_t* q) {
  for (const QtyName& e : kQty)
    if (kw == e.kw) {
      *q = e.q;
      return true;
    }
  return false;
}
const char* roi_qty_keyword(int32_t q) {
  for (const QtyName& e : kQty)
    if (e.q == q) return e.kw;
  return nullptr;
}
const char* roi_qty_matname(int32_t q) {
  for (const QtyName& e : kQty)
    if (e.q == q) return e.mat;
  return nullptr;
}

std::string roi_rect_check(const RoiRect& r, int32_t mxc, int32_t myc) {
  if (mxc < 1 || myc < 1) return "empty grid";
  if (r.ix0 < 0 || r.iy0 < 0 || r.nx < 1 || r.ny < 1) return "ROI rectangle must have ix0, iy0 >= 0 and nx, ny >= 1";
  if (r.ix0 > mxc - r.nx || r.iy0 > myc - r.ny)
    return "ROI rectangle exceeds the " + std::to_string(mxc) + " x " + std::to_string(myc) + " grid";
  return "";
}

void roi_rect_nodes(const RoiRect& r, int32_t mxc, std::vector<int32_t>* nodes) {
  nodes->clear();
  nodes->reserve(static_cast<size_t>(r.nx) * static_cast<size_t>(r.ny));
  for (int32_t iy = 0; iy < r.ny; ++iy)
    for (int32_t ix = 0; ix < r.nx; ++ix) nodes->push_back((r.ix0 + ix) + (r.iy0 + iy) * mxc);
}

std::string roi_values_to_mat(const RoiRect& r, const std::vector<int32_t>& qty, const float* ovexcv,
                              const std::vector<float>& values, std::vector<MatVar>* out) {
  out->clear();
  const size_t nroi = static_cast<size_t>(r.nx) * static_cast<size_t>(r.ny), nq = qty.size();
  if (nq == 0) return "no quantities";
  if (values.size() != nroi * nq) return "ROI values size does not match the rectangle";
  for (size_t iq = 0; iq < nq; ++iq) {
    const int32_t q = qty[iq];
    const char* nm = roi_qty_matname(q);
    if (!nm) return "unknown ROI quantity " + std::to_string(q);
    MatVar v;
    v.name = nm;
    v.nrow = r.ny;
    v.ncol = r.nx;
    v.bits.resize(nroi);
    const float exc = ovexcv[q];
    for (int32_t ix = 0; ix < r.nx; ++ix)
      for (int32_t iy = 0; iy < r.ny; ++iy) {
        const size_t node = static_cast<size_t>(iy) * static_cast<size_t>(r.nx) + static_cast<size_t>(ix);  // roi_rect_nodes order
        const float x = values[node * nq + iq];
        uint32_t u;
        std::memcpy(&u, &x, 4);
        // SWRMAT (swanout2.ftn:3027-3032): RDATA.NE.DUMVAL or DUMVAL.EQ.0 writes the value, else NANVAL
        if (exc != 0.f && x == exc) u = kMatNanBits;
        v.bits[static_cast<size_t>(ix) * static_cast<size_t>(r.ny) + static_cast<size_t>(iy)] = u;
      }
    out->push_back(std::move(v));
  }
  return "";
}

}  // namespace nest
}  // namespace swg
