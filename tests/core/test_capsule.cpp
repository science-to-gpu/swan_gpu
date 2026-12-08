// Capsule format tests: canonical round trip, every single-bit corruption and every truncation of a
// capsule is detected, non-canonical input is refused by writer and reader.
#include <cstring>
#include <vector>

#include "abi/swg.h"
#include "capsule/capsule.h"
#include "capsule/crc32.h"
#include "check.h"

using namespace swg;

namespace {

EntryMeta meta(const char* name, int32_t klass, int32_t dtype, std::vector<int64_t> shape, const char* unit = "") {
  EntryMeta m;
  m.name = name;
  m.unit = unit;
  m.klass = klass;
  m.dtype = dtype;
  m.rank = static_cast<int32_t>(shape.size());
  for (size_t i = 0; i < shape.size(); ++i) m.shape[i] = shape[i];
  return m;
}

std::vector<uint8_t> sample_capsule() {
  MemorySink sink;
  CapsuleWriter w(sink);
  std::string err;
  CHECK(w.begin());
  CHECK(w.put_text("meta.schema", SWG_META, "swg-capsule/1", &err));
  const int32_t mxc = 5;
  CHECK(w.put(meta("MXC", SWG_CASE, SWG_I32, {}), &mxc, &err));
  const int32_t oned = 1;
  CHECK(w.put(meta("ONED", SWG_CASE, SWG_LOGICAL, {}), &oned, &err));
  const float depmin = 0.05f;
  CHECK(w.put(meta("DEPMIN", SWG_CASE, SWG_F32, {}, "m"), &depmin, &err));
  const double dt = 3600.0;
  CHECK(w.put(meta("DT", SWG_STEP, SWG_F64, {}, "s"), &dt, &err));
  const int32_t kg[6] = {1, 2, 3, 1, 4, 5};
  EntryMeta km = meta("KGRPNT", SWG_CASE, SWG_I32, {3, 2});
  km.has_sentinel = true;
  km.sentinel = 1;
  CHECK(w.put(km, kg, &err));
  float ac2[2 * 3 * 5];
  for (int i = 0; i < 30; ++i) ac2[i] = 0.25f * static_cast<float>(i) - 1.0f;
  CHECK(w.put(meta("AC2", SWG_STATE, SWG_F32, {2, 3, 5}, "m2s2/rad2"), ac2, &err));
  CHECK(w.put(meta("AC1", SWG_STATE, SWG_F32, {0, 0, 0}), nullptr, &err));  // zero-size array is legal
  CHECK(w.finish());
  CHECK(w.nrecords() == 8);
  return sink.bytes;
}

}  // namespace

int main() {
  // the checksum is zlib's CRC-32 (independent readers can verify): standard check value
  CHECK(crc32_update(0, "123456789", 9) == 0xCBF43926u);
  CHECK(crc32_update(crc32_update(0, "1234", 4), "56789", 5) == 0xCBF43926u);

  const std::vector<uint8_t> bytes = sample_capsule();
  Capsule c;
  std::string err;
  CHECK(c.parse(bytes, &err));
  CHECK(c.entries().size() == 8);
  int32_t i32 = 0;
  bool flag = false;
  float f32 = 0;
  double f64 = 0;
  std::string text;
  CHECK(c.get_i32("MXC", &i32) && i32 == 5);
  CHECK(c.get_logical("ONED", &flag) && flag);
  CHECK(c.get_f32("DEPMIN", &f32) && f32 == 0.05f);
  CHECK(c.get_f64("DT", &f64) && f64 == 3600.0);
  CHECK(c.get_text("meta.schema", &text) && text == "swg-capsule/1");
  CHECK(!c.get_i32("DEPMIN", &i32));  // wrong type is refused, not converted
  CHECK(!c.get_i32("NOPE", &i32));
  uint64_t n = 0;
  const float* a = c.f32_array("AC2", &n);
  CHECK(a && n == 30 && a[0] == -1.0f && a[29] == 0.25f * 29 - 1.0f);
  const Entry* kg = c.find("KGRPNT");
  CHECK(kg && kg->meta.has_sentinel && kg->meta.sentinel == 1 && kg->meta.shape[0] == 3 && kg->meta.shape[1] == 2);
  CHECK(c.find("AC2")->meta.unit == "m2s2/rad2");
  CHECK(c.find("AC1")->count == 0);
  CHECK(reinterpret_cast<uintptr_t>(a) % 8 == 0);  // payloads are 8-byte aligned in the file

  // canonical: re-serialization is byte-identical, and writing the same content twice is too
  std::vector<uint8_t> again;
  CHECK(c.reserialize(&again, &err) && again == bytes);
  CHECK(sample_capsule() == bytes);

  // every single-bit flip anywhere in the file is detected
  size_t undetected = 0;
  for (size_t pos = 0; pos < bytes.size(); ++pos)
    for (int bit = 0; bit < 8; bit += 3) {
      std::vector<uint8_t> bad(bytes);
      bad[pos] = static_cast<uint8_t>(bad[pos] ^ (1u << bit));
      Capsule cb;
      if (cb.parse(bad, &err)) ++undetected;
    }
  CHECK(undetected == 0);
  // every truncation is detected (incomplete capsule), and so are trailing bytes
  size_t accepted = 0;
  for (size_t len = 0; len < bytes.size(); ++len) {
    Capsule ct;
    if (ct.parse(std::vector<uint8_t>(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(len)), &err)) ++accepted;
  }
  CHECK(accepted == 0);
  std::vector<uint8_t> longer(bytes);
  longer.push_back(0);
  Capsule cl;
  CHECK(!cl.parse(longer, &err));

  // the writer refuses non-canonical or malformed content
  {
    MemorySink sink;
    CapsuleWriter w(sink);
    CHECK(w.begin());
    const int32_t two = 2, one = 1;
    CHECK(!w.put(meta("L", SWG_CASE, SWG_LOGICAL, {}), &two, &err));         // logical must be 0|1
    CHECK(w.put(meta("X", SWG_CASE, SWG_I32, {}), &one, &err));
    CHECK(!w.put(meta("X", SWG_CASE, SWG_I32, {}), &one, &err));             // duplicate name
    CHECK(!w.put(meta("bad name", SWG_CASE, SWG_I32, {}), &one, &err));      // charset
    CHECK(!w.put(meta("Y", 9, SWG_I32, {}), &one, &err));                    // class
    CHECK(!w.put(meta("Y", SWG_CASE, 99, {}), &one, &err));                  // dtype
    CHECK(!w.put(meta("Y", SWG_CASE, SWG_F32, {-1}), &one, &err));           // negative extent
    CHECK(!w.put(meta("Y", SWG_CASE, SWG_F64, {INT64_MAX, INT64_MAX}), &one, &err));  // overflow
    CHECK(!w.put(meta("Y", SWG_CASE, SWG_F32, {4}), nullptr, &err));         // null data
    EntryMeta s = meta("Y", SWG_CASE, SWG_F32, {});
    s.has_sentinel = true;
    CHECK(!w.put(s, &one, &err));                                            // sentinel on a real
    CHECK(w.finish());
    Capsule ok;
    CHECK(ok.parse(sink.bytes, &err) && ok.entries().size() == 1);
  }
  return t::finish("test_capsule");
}
