#include "point/swgsp.h"

#include <cstring>

namespace swg {

SpFile::~SpFile() {
  if (f_) std::fclose(f_);
}

bool SpFile::open(const std::string& path, std::string* err) {
  auto fail = [&](const std::string& m) {
    if (err) *err = "swgsp " + path + ": " + m;
    return false;
  };
  f_ = std::fopen(path.c_str(), "rb");
  if (!f_) return fail("cannot open");
  if (std::fseek(f_, 0, SEEK_END) != 0) return fail("seek");
  const int64_t size = std::ftell(f_);
  int64_t pos = 0, seq = 0;
  unsigned char h[112];
  while (pos < size) {
    if (size - pos < 112) return fail("truncated header");
    if (std::fseek(f_, pos, SEEK_SET) != 0 || std::fread(h, 1, 112, f_) != 112) return fail("read error");
    if (std::memcmp(h, "SWGR", 4) != 0) return fail("bad magic at offset " + std::to_string(pos));
    int32_t ver, w[14];
    std::memcpy(&ver, h + 4, 4);
    if (ver != 1) return fail("unknown version");
    SpRecord r;
    r.name.assign(reinterpret_cast<const char*>(h + 8), 32);
    while (!r.name.empty() && r.name.back() == ' ') r.name.pop_back();
    std::memcpy(w, h + 40, 14 * 4);
    r.dtype = w[0];
    r.elsize = w[1];
    r.ndims = w[2];
    r.shape[0] = w[3];
    r.shape[1] = w[4];
    r.shape[2] = w[5];
    r.isolve = w[6];
    r.it = w[7];
    r.iter = w[8];
    r.sweep = w[9];
    r.ix = w[10];
    r.iy = w[11];
    r.rank = w[12];
    r.cls = w[13];
    std::memcpy(&r.seq, h + 96, 8);
    std::memcpy(&r.nbytes, h + 104, 8);
    if (r.dtype < 1 || r.dtype > 4) return fail("unknown dtype");
    if (r.ndims < 1 || r.ndims > 3) return fail("invalid record rank");
    if ((r.ndims < 2 && r.shape[1] != 1) || (r.ndims < 3 && r.shape[2] != 1))
      return fail("record " + r.name + " declared rank " + std::to_string(r.ndims) + " does not match its shape (" +
                  std::to_string(r.shape[0]) + "," + std::to_string(r.shape[1]) + "," + std::to_string(r.shape[2]) + ")");
    // oracle/tools/swgsp.ftn90: non-point records (cls != 2) clear KEY(5:7) = (ix,iy,rank) to 0;
    // point records (cls == 2) carry serial visitation rank >= 1 (fourth-pass critic R)
    if (r.cls < 0 || r.cls > 5) return fail("record " + r.name + " has unknown class " + std::to_string(r.cls));
    if (r.cls != 2 && (r.ix != 0 || r.iy != 0 || r.rank != 0))
      return fail("non-point record " + r.name + " has non-zero point/task-rank key (" + std::to_string(r.ix) + "," +
                  std::to_string(r.iy) + "," + std::to_string(r.rank) + ")");
    if (r.cls == 2 && r.rank < 1)
      return fail("point record " + r.name + " has invalid task rank " + std::to_string(r.rank));
    if (r.seq != ++seq) return fail("gap in the sequence numbers");
    if (r.shape[0] < 0 || r.shape[1] < 0 || r.shape[2] < 0 || r.nbytes != r.count() * r.elsize) return fail("payload size does not match the shape");
    r.offset = pos + 112;
    if (r.offset + r.nbytes > size) return fail("truncated payload");
    pos = r.offset + r.nbytes;
    recs_.push_back(std::move(r));
  }
  return true;
}

bool SpFile::read(const SpRecord& r, void* dst, std::string* err) const {
  if (std::fseek(f_, r.offset, SEEK_SET) != 0 || std::fread(dst, 1, static_cast<size_t>(r.nbytes), f_) != static_cast<size_t>(r.nbytes)) {
    if (err) *err = "swgsp: read error in record " + r.name;
    return false;
  }
  return true;
}

bool SpFile::read_f32(const SpRecord& r, std::vector<float>* v, std::string* err) const {
  if (r.dtype != 2 || r.elsize != 4) {
    if (err) *err = "swgsp: record " + r.name + " is not REAL*4";
    return false;
  }
  v->resize(static_cast<size_t>(r.count()));
  return read(r, v->data(), err);
}

bool SpFile::read_i32(const SpRecord& r, std::vector<int32_t>* v, std::string* err) const {
  if ((r.dtype != 1 && r.dtype != 3) || r.elsize != 4) {
    if (err) *err = "swgsp: record " + r.name + " is not a 4-byte integer/logical";
    return false;
  }
  v->resize(static_cast<size_t>(r.count()));
  return read(r, v->data(), err);
}

const SpRecord* SpFile::first(const std::string& name, int32_t isolve) const {
  for (const SpRecord& r : recs_)
    if (r.name == name && (isolve == 0 || r.isolve == isolve)) return &r;
  return nullptr;
}

}  // namespace swg
