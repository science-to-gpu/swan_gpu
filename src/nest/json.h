// Minimal strict JSON for the swg-serve protocol (lane m1b-canairy-serve): RFC 8259 grammar, UTF-8
// passthrough, depth and size limits, duplicate keys rejected, numbers must be finite.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace swg {
namespace nest {

struct JVal {
  enum Type { kNull, kBool, kNum, kStr, kArr, kObj } t = kNull;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<JVal> a;
  std::vector<std::pair<std::string, JVal>> o;
  const JVal* get(const std::string& k) const;  // object member or nullptr
};

// "" on success; error text otherwise. max_bytes / max_depth bound untrusted input.
std::string parse_json(const std::string& text, JVal* out, size_t max_bytes = 1 << 20, int max_depth = 16);
std::string json_quote(const std::string& s);  // "…" with escapes

}  // namespace nest
}  // namespace swg
