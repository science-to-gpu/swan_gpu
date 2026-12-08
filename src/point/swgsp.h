// Reader for SWGSP v1 savepoint files of the instrumented oracle (format: oracle/tools/swgsp.ftn90).
// Sequential index of the record headers; payloads are read on demand. Refuses bad magic, unknown
// version, a payload size that does not match the shape, a gap in the sequence numbers, a truncated tail.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace swg {

struct SpRecord {
  std::string name;
  int32_t dtype = 0;   // 1 integer, 2 real, 3 logical, 4 character
  int32_t elsize = 0;
  int32_t ndims = 0;   // declared array rank (1..3) in the SWGR header (distinct from task visitation rank)
  int32_t shape[3] = {1, 1, 1};
  int32_t isolve = 0, it = 0, iter = 0, sweep = 0, ix = 0, iy = 0, rank = 0, cls = 0;
  int64_t seq = 0, offset = 0, nbytes = 0;
  int64_t count() const { return static_cast<int64_t>(shape[0]) * shape[1] * shape[2]; }
};

class SpFile {
 public:
  ~SpFile();
  bool open(const std::string& path, std::string* err);
  const std::vector<SpRecord>& records() const { return recs_; }
  // payload of record i as 4-byte words (real, integer, logical) or bytes (character)
  bool read(const SpRecord& r, void* dst, std::string* err) const;
  bool read_f32(const SpRecord& r, std::vector<float>* v, std::string* err) const;
  bool read_i32(const SpRecord& r, std::vector<int32_t>* v, std::string* err) const;
  // first record with this name (and solve), or nullptr
  const SpRecord* first(const std::string& name, int32_t isolve = 0) const;

 private:
  std::FILE* f_ = nullptr;
  std::vector<SpRecord> recs_;
};

}  // namespace swg
