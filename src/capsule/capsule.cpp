#include "capsule/capsule.h"

#include <cstring>

#include "abi/swg.h"
#include "capsule/crc32.h"

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "capsule payloads are little-endian; add byte swapping before building on a big-endian host"
#endif

namespace swg {
namespace {

constexpr char kMagic[8] = {'S', 'W', 'G', 'C', 'A', 'P', 'S', '1'};
constexpr char kEndMagic[8] = {'S', 'W', 'G', 'C', 'E', 'N', 'D', '1'};
constexpr uint32_t kRecMagic = 0x43455253u;  // "SREC"
constexpr uint32_t kByteOrderTag = 0x01020304u;
constexpr size_t kMaxName = 63, kMaxUnit = 31;

// explicit little-endian field encoders (the format is defined by these, not by any struct)
void put_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put_u64(std::vector<uint8_t>& b, uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
uint32_t get_u32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
uint64_t get_u64(const uint8_t* p) { return uint64_t(get_u32(p)) | uint64_t(get_u32(p + 4)) << 32; }
size_t pad8(size_t n) { return (8 - n % 8) % 8; }

bool name_ok(const std::string& s, size_t maxlen, bool allow_empty) {
  if (s.empty()) return allow_empty;
  if (s.size() > maxlen) return false;
  for (const char ch : s) {
    const unsigned char c = static_cast<unsigned char>(ch);
    const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                    c == '_' || c == '.' || c == '/' || c == '-' || c == '^' || c == '*';
    if (!ok) return false;
  }
  return true;
}

}  // namespace

size_t dtype_size(int32_t dtype) {
  switch (dtype) {
    case SWG_I32: case SWG_F32: case SWG_LOGICAL: return 4;
    case SWG_F64: case SWG_I64: return 8;
    case SWG_CHAR: return 1;
    default: return 0;
  }
}
const char* dtype_name(int32_t dtype) {
  switch (dtype) {
    case SWG_I32: return "i32"; case SWG_F32: return "f32"; case SWG_F64: return "f64";
    case SWG_LOGICAL: return "logical"; case SWG_CHAR: return "char"; case SWG_I64: return "i64";
    default: return "?";
  }
}
const char* class_name(int32_t klass) {
  switch (klass) {
    case SWG_CASE: return "case"; case SWG_STEP: return "step"; case SWG_STATE: return "state";
    case SWG_META: return "meta"; default: return "?";
  }
}

bool entry_extent(const EntryMeta& m, uint64_t* count, uint64_t* bytes, std::string* err) {
  auto fail = [&](const std::string& why) {
    if (err) *err = "entry '" + m.name + "': " + why;
    return false;
  };
  if (!name_ok(m.name, kMaxName, false)) return fail("invalid name");
  if (!name_ok(m.unit, kMaxUnit, true)) return fail("invalid unit '" + m.unit + "'");
  if (m.klass < SWG_CASE || m.klass > SWG_META) return fail("invalid class");
  const size_t w = dtype_size(m.dtype);
  if (w == 0) return fail("invalid dtype");
  if (m.rank < 0 || m.rank > kMaxRank) return fail("invalid rank");
  if (m.dtype == SWG_CHAR && m.rank != 1) return fail("char entries are rank 1");
  if (m.has_sentinel && m.dtype != SWG_I32 && m.dtype != SWG_I64) return fail("sentinel on a non-integer entry");
  if (!m.has_sentinel && m.sentinel != 0) return fail("sentinel value without the flag");
  uint64_t n = 1;
  for (int i = 0; i < kMaxRank; ++i) {
    if (i >= m.rank) {
      if (m.shape[i] != 1 || m.lbound[i] != 1) return fail("unused dimension is not canonical");
      continue;
    }
    if (m.shape[i] < 0) return fail("negative extent");
    const uint64_t e = static_cast<uint64_t>(m.shape[i]);
    if (e != 0 && n > UINT64_MAX / e) return fail("element count overflows 64 bit");
    n *= e;
  }
  if (n > UINT64_MAX / w) return fail("byte size overflows 64 bit");
  *count = n;
  *bytes = n * w;
  return true;
}

FileSink::FileSink(const std::string& path) : f_(std::fopen(path.c_str(), "wb")) {}
FileSink::~FileSink() { if (f_) std::fclose(f_); }
bool FileSink::write(const void* p, size_t n) { return f_ && (n == 0 || std::fwrite(p, 1, n, f_) == n); }
bool FileSink::close() {
  if (!f_) return false;
  const bool ok = std::fflush(f_) == 0 && std::ferror(f_) == 0;
  const bool closed = std::fclose(f_) == 0;
  f_ = nullptr;
  return ok && closed;
}
bool MemorySink::write(const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  bytes.insert(bytes.end(), b, b + n);
  return true;
}

CapsuleWriter::CapsuleWriter(ByteSink& sink) : sink_(sink) {}

bool CapsuleWriter::begin() {
  if (begun_) return false;
  begun_ = true;
  std::vector<uint8_t> h(kMagic, kMagic + 8);
  put_u32(h, kCapsuleVersion);
  put_u32(h, kByteOrderTag);
  return sink_.write(h.data(), h.size());
}

bool CapsuleWriter::put(const EntryMeta& m, const void* data, std::string* err) {
  if (!begun_ || finished_) { if (err) *err = "capsule writer not open"; return false; }
  uint64_t count = 0, bytes = 0;
  if (!entry_extent(m, &count, &bytes, err)) return false;
  for (const auto& n : names_)
    if (n == m.name) { if (err) *err = "duplicate entry '" + m.name + "'"; return false; }
  if (bytes != 0 && data == nullptr) { if (err) *err = "entry '" + m.name + "': null data"; return false; }
  if (m.dtype == SWG_LOGICAL) {  // canonical logicals only
    for (uint64_t i = 0; i < count; ++i) {
      int32_t v;
      std::memcpy(&v, static_cast<const uint8_t*>(data) + 4 * i, 4);
      if (v != 0 && v != 1) { if (err) *err = "entry '" + m.name + "': non-canonical logical"; return false; }
    }
  }
  std::vector<uint8_t> h;
  h.reserve(160);
  put_u32(h, kRecMagic);
  put_u32(h, static_cast<uint32_t>(m.klass));
  put_u32(h, static_cast<uint32_t>(m.dtype));
  put_u32(h, static_cast<uint32_t>(m.rank));
  for (int i = 0; i < kMaxRank; ++i) put_u64(h, static_cast<uint64_t>(m.shape[i]));
  for (int i = 0; i < kMaxRank; ++i) put_u64(h, static_cast<uint64_t>(m.lbound[i]));
  put_u64(h, count);
  put_u64(h, bytes);
  put_u32(h, m.has_sentinel ? 1u : 0u);
  put_u32(h, static_cast<uint32_t>(m.name.size()));
  put_u32(h, static_cast<uint32_t>(m.unit.size()));
  put_u32(h, 0u);
  put_u64(h, static_cast<uint64_t>(m.sentinel));
  h.insert(h.end(), m.name.begin(), m.name.end());
  h.insert(h.end(), m.unit.begin(), m.unit.end());
  h.insert(h.end(), pad8(m.name.size() + m.unit.size()), 0);
  uint32_t crc = crc32_update(0, h.data(), h.size());
  if (!sink_.write(h.data(), h.size())) { if (err) *err = "write failed"; return false; }
  if (bytes) {
    crc = crc32_update(crc, data, bytes);
    if (!sink_.write(data, bytes)) { if (err) *err = "write failed"; return false; }
  }
  const uint8_t zeros[8] = {0};
  const size_t p = pad8(bytes);
  crc = crc32_update(crc, zeros, p);
  std::vector<uint8_t> t(zeros, zeros + p);
  put_u32(t, crc);
  put_u32(t, 0u);
  if (!sink_.write(t.data(), t.size())) { if (err) *err = "write failed"; return false; }
  crcs_.push_back(crc);
  names_.push_back(m.name);
  return true;
}

bool CapsuleWriter::put_text(const std::string& name, int32_t klass, const std::string& text, std::string* err) {
  EntryMeta m;
  m.name = name;
  m.klass = klass;
  m.dtype = SWG_CHAR;
  m.rank = 1;
  m.shape[0] = static_cast<int64_t>(text.size());
  return put(m, text.data(), err);
}

bool CapsuleWriter::finish() {
  if (!begun_ || finished_) return false;
  finished_ = true;
  std::vector<uint8_t> all;
  for (uint32_t c : crcs_) put_u32(all, c);
  id_ = crc32_update(0, all.data(), all.size());
  std::vector<uint8_t> t(kEndMagic, kEndMagic + 8);
  put_u32(t, static_cast<uint32_t>(crcs_.size()));
  put_u32(t, id_);
  return sink_.write(t.data(), t.size());
}

bool Capsule::load(const std::string& path, std::string* err) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) { if (err) *err = "cannot open " + path; return false; }
  std::vector<uint8_t> bytes;
  // one read into a buffer of the file's size (a capsule is read whole; start-up time matters)
  long size = -1;
  if (std::fseek(f, 0, SEEK_END) == 0) size = std::ftell(f);
  if (size < 0 || std::fseek(f, 0, SEEK_SET) != 0) {
    std::fclose(f);
    if (err) *err = "cannot size " + path;
    return false;
  }
  bytes.resize(static_cast<size_t>(size));
  const size_t got = size > 0 ? std::fread(bytes.data(), 1, bytes.size(), f) : 0;
  const bool rerr = std::ferror(f) != 0 || got != bytes.size();
  std::fclose(f);
  if (rerr) { if (err) *err = "read error on " + path; return false; }
  return parse(std::move(bytes), err);
}

bool Capsule::parse(std::vector<uint8_t> bytes, std::string* err) {
  auto fail = [&](const std::string& why) {
    if (err) *err = why;
    entries_.clear();
    return false;
  };
  file_ = std::move(bytes);
  entries_.clear();
  const uint8_t* p = file_.data();
  const size_t size = file_.size();
  if (size < 16 || std::memcmp(p, kMagic, 8) != 0) return fail("not a capsule (magic)");
  if (get_u32(p + 8) != kCapsuleVersion) return fail("unsupported capsule version " + std::to_string(get_u32(p + 8)));
  if (get_u32(p + 12) != kByteOrderTag) return fail("byte order tag mismatch");
  size_t off = 16;
  std::vector<uint8_t> crcs;
  for (;;) {
    if (size - off >= 16 && std::memcmp(p + off, kEndMagic, 8) == 0) break;
    const size_t kFixed = 120;
    if (size - off < kFixed) return fail("INCOMPLETE capsule: truncated before the trailer");
    const size_t rec0 = off;
    if (get_u32(p + off) != kRecMagic) return fail("record magic mismatch at byte " + std::to_string(off));
    Entry e;
    e.meta.klass = static_cast<int32_t>(get_u32(p + off + 4));
    e.meta.dtype = static_cast<int32_t>(get_u32(p + off + 8));
    e.meta.rank = static_cast<int32_t>(get_u32(p + off + 12));
    for (int i = 0; i < kMaxRank; ++i) e.meta.shape[i] = static_cast<int64_t>(get_u64(p + off + 16 + 8 * i));
    for (int i = 0; i < kMaxRank; ++i) e.meta.lbound[i] = static_cast<int64_t>(get_u64(p + off + 48 + 8 * i));
    const uint64_t count = get_u64(p + off + 80), nbytes = get_u64(p + off + 88);
    const uint32_t flags = get_u32(p + off + 96), name_len = get_u32(p + off + 100);
    const uint32_t unit_len = get_u32(p + off + 104), reserved = get_u32(p + off + 108);
    e.meta.sentinel = static_cast<int64_t>(get_u64(p + off + 112));
    if (flags > 1u || reserved != 0u) return fail("non-canonical record flags at byte " + std::to_string(off));
    e.meta.has_sentinel = flags == 1u;
    if (name_len > kMaxName || unit_len > kMaxUnit) return fail("name/unit length out of range");
    off += kFixed;
    const size_t names = size_t(name_len) + unit_len, npad = pad8(names);
    if (size - off < names + npad) return fail("INCOMPLETE capsule: truncated record header");
    e.meta.name.assign(reinterpret_cast<const char*>(p + off), name_len);
    e.meta.unit.assign(reinterpret_cast<const char*>(p + off + name_len), unit_len);
    for (size_t i = 0; i < npad; ++i)
      if (p[off + names + i] != 0) return fail("non-zero padding in record '" + e.meta.name + "'");
    off += names + npad;
    std::string why;
    if (!entry_extent(e.meta, &e.count, &e.bytes, &why)) return fail(why);
    if (e.count != count || e.bytes != nbytes) return fail("entry '" + e.meta.name + "': count/bytes disagree with shape");
    const size_t ppad = pad8(static_cast<size_t>(nbytes));
    if (nbytes > size - off || size - off - nbytes < ppad + 8) return fail("INCOMPLETE capsule: truncated payload of '" + e.meta.name + "'");
    e.data = p + off;
    off += static_cast<size_t>(nbytes);
    for (size_t i = 0; i < ppad; ++i)
      if (p[off + i] != 0) return fail("non-zero payload padding in '" + e.meta.name + "'");
    off += ppad;
    e.crc = get_u32(p + off);
    if (get_u32(p + off + 4) != 0u) return fail("non-zero reserved field after '" + e.meta.name + "'");
    if (crc32_update(0, p + rec0, off - rec0) != e.crc) return fail("CHECKSUM mismatch in entry '" + e.meta.name + "'");
    off += 8;
    if (e.meta.dtype == SWG_LOGICAL)
      for (uint64_t i = 0; i < e.count; ++i) {
        const uint32_t v = get_u32(e.data + 4 * i);
        if (v > 1u) return fail("non-canonical logical in '" + e.meta.name + "'");
      }
    for (const auto& o : entries_)
      if (o.meta.name == e.meta.name) return fail("duplicate entry '" + e.meta.name + "'");
    put_u32(crcs, e.crc);
    entries_.push_back(std::move(e));
  }
  if (get_u32(p + off + 8) != entries_.size()) return fail("trailer record count mismatch");
  id_ = crc32_update(0, crcs.data(), crcs.size());
  if (get_u32(p + off + 12) != id_) return fail("CHECKSUM mismatch in trailer");
  if (off + 16 != size) return fail("trailing bytes after the trailer");
  return true;
}

const Entry* Capsule::find(const std::string& name) const {
  for (const auto& e : entries_)
    if (e.meta.name == name) return &e;
  return nullptr;
}

bool Capsule::reserialize(std::vector<uint8_t>* out, std::string* err) const {
  MemorySink sink;
  CapsuleWriter w(sink);
  if (!w.begin()) return false;
  for (const auto& e : entries_)
    if (!w.put(e.meta, e.data, err)) return false;
  if (!w.finish()) return false;
  *out = std::move(sink.bytes);
  return true;
}

bool Capsule::get_i32(const std::string& name, int32_t* v) const {
  const Entry* e = find(name);
  if (!e || e->meta.dtype != SWG_I32 || e->count != 1) return false;
  *v = static_cast<int32_t>(get_u32(e->data));
  return true;
}
bool Capsule::get_logical(const std::string& name, bool* v) const {
  const Entry* e = find(name);
  if (!e || e->meta.dtype != SWG_LOGICAL || e->count != 1) return false;
  *v = get_u32(e->data) == 1u;
  return true;
}
bool Capsule::get_f32(const std::string& name, float* v) const {
  const Entry* e = find(name);
  if (!e || e->meta.dtype != SWG_F32 || e->count != 1) return false;
  std::memcpy(v, e->data, 4);
  return true;
}
bool Capsule::get_f64(const std::string& name, double* v) const {
  const Entry* e = find(name);
  if (!e || e->meta.dtype != SWG_F64 || e->count != 1) return false;
  std::memcpy(v, e->data, 8);
  return true;
}
bool Capsule::get_text(const std::string& name, std::string* v) const {
  const Entry* e = find(name);
  if (!e || e->meta.dtype != SWG_CHAR) return false;
  v->assign(reinterpret_cast<const char*>(e->data), static_cast<size_t>(e->count));
  return true;
}
const int32_t* Capsule::i32_array(const std::string& name, uint64_t* count) const {
  const Entry* e = find(name);
  if (!e || e->meta.dtype != SWG_I32) return nullptr;
  if (count) *count = e->count;
  return reinterpret_cast<const int32_t*>(e->data);  // record payloads are 8-byte aligned in file_
}
const float* Capsule::f32_array(const std::string& name, uint64_t* count) const {
  const Entry* e = find(name);
  if (!e || e->meta.dtype != SWG_F32) return nullptr;
  if (count) *count = e->count;
  return reinterpret_cast<const float*>(e->data);
}

}  // namespace swg
