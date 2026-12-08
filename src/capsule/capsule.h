// Capsule: canonical, versioned, checksummed serialization of a dispatch (design §3).
//
// Format v1, every integer little-endian, written field by field (no struct bytes, no pointers):
//   file    := header record* trailer
//   header  := "SWGCAPS1" u32 version(=1) u32 byte_order_tag(=0x01020304)
//   record  := u32 'SREC' u32 class u32 dtype u32 rank i64 shape[4] i64 lbound[4] u64 count
//              u64 payload_bytes u32 flags(bit0 = has sentinel) u32 name_len u32 unit_len u32 0
//              i64 sentinel  name unit pad8  payload pad8  u32 crc32(record bytes so far) u32 0
//   trailer := "SWGCEND1" u32 nrecords u32 crc32(all record crcs, each as u32 LE, in order)
// Canonical: unused shape/lbound entries are 1, pads and reserved fields are 0, names are unique,
// logicals are int32 0|1. A capsule without a valid trailer is INCOMPLETE and never verifies.
// Same content → same bytes (no timestamps inside).
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace swg {

constexpr uint32_t kCapsuleVersion = 1;
constexpr int kMaxRank = 4;

struct EntryMeta {
  std::string name, unit;
  int32_t klass = 0, dtype = 0, rank = 0;
  int64_t shape[kMaxRank] = {1, 1, 1, 1};
  int64_t lbound[kMaxRank] = {1, 1, 1, 1};
  bool has_sentinel = false;
  int64_t sentinel = 0;
};

// element width in bytes, 0 for an unknown dtype
size_t dtype_size(int32_t dtype);
const char* dtype_name(int32_t dtype);
const char* class_name(int32_t klass);
// validates the meta (name charset/length, rank, positive extents) and computes count and bytes with
// overflow checks. Returns false and fills *err on violation.
bool entry_extent(const EntryMeta& m, uint64_t* count, uint64_t* bytes, std::string* err);

class ByteSink {
 public:
  virtual ~ByteSink() = default;
  virtual bool write(const void* p, size_t n) = 0;
};
class FileSink final : public ByteSink {
 public:
  explicit FileSink(const std::string& path);
  ~FileSink() override;
  bool ok() const { return f_ != nullptr; }
  bool write(const void* p, size_t n) override;
  bool close();  // flush + close, false on I/O error
 private:
  std::FILE* f_;
};
class MemorySink final : public ByteSink {
 public:
  bool write(const void* p, size_t n) override;
  std::vector<uint8_t> bytes;
};

class CapsuleWriter {
 public:
  explicit CapsuleWriter(ByteSink& sink);
  bool begin();
  // serializes one entry from caller memory (streamed, not copied)
  bool put(const EntryMeta& m, const void* data, std::string* err);
  bool put_text(const std::string& name, int32_t klass, const std::string& text, std::string* err);
  bool finish();
  uint32_t id() const { return id_; }  // crc over the record crcs; valid after finish()
  uint32_t nrecords() const { return static_cast<uint32_t>(crcs_.size()); }
 private:
  ByteSink& sink_;
  std::vector<uint32_t> crcs_;
  std::vector<std::string> names_;
  uint32_t id_ = 0;
  bool begun_ = false, finished_ = false;
};

struct Entry {
  EntryMeta meta;
  uint64_t count = 0, bytes = 0;
  const uint8_t* data = nullptr;  // points into Capsule::file()
  uint32_t crc = 0;
};

class Capsule {
 public:
  // Reads and fully validates a capsule (magic, version, byte order, every record crc, canonical
  // padding, unique names, trailer). Returns false with *err on any violation.
  bool load(const std::string& path, std::string* err);
  bool parse(std::vector<uint8_t> bytes, std::string* err);
  const std::vector<Entry>& entries() const { return entries_; }
  const Entry* find(const std::string& name) const;
  uint32_t id() const { return id_; }
  const std::vector<uint8_t>& file() const { return file_; }
  // re-serializes the parsed content; equal to file() for every valid capsule (canonical form)
  bool reserialize(std::vector<uint8_t>* out, std::string* err) const;

  // typed access; false if absent, wrong dtype or wrong element count
  bool get_i32(const std::string& name, int32_t* v) const;
  bool get_logical(const std::string& name, bool* v) const;
  bool get_f32(const std::string& name, float* v) const;
  bool get_f64(const std::string& name, double* v) const;
  bool get_text(const std::string& name, std::string* v) const;
  // array view (little-endian host required, checked at build time); nullptr if absent/wrong dtype
  const int32_t* i32_array(const std::string& name, uint64_t* count) const;
  const float* f32_array(const std::string& name, uint64_t* count) const;
 private:
  std::vector<uint8_t> file_;
  std::vector<Entry> entries_;
  uint32_t id_ = 0;
};

}  // namespace swg
