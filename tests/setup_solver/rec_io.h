// Reader of the verbatim reference record stream written by tests/setup_solver/swan_ref_driver.f90 (host only).
// Record: char[48] name | int32 kind (1 real32, 2 int32) | int32 n | n x 4 bytes; terminated by the record 'END'.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace swg_test {

struct Rec {
  int32_t kind = 0;
  std::vector<uint32_t> w;
  std::vector<float> f(const std::string& name) const {
    if (kind != 1) throw std::runtime_error("record kind mismatch (expected real32) for " + name);
    std::vector<float> v(w.size());
    if (!w.empty()) std::memcpy(v.data(), w.data(), w.size() * 4u);
    return v;
  }
  std::vector<int32_t> i(const std::string& name) const {
    if (kind != 2) throw std::runtime_error("record kind mismatch (expected int32) for " + name);
    std::vector<int32_t> v(w.size());
    if (!w.empty()) std::memcpy(v.data(), w.data(), w.size() * 4u);
    return v;
  }
};

// Single-open byte reader: opens path once, reads sequentially to EOF (supports regular files and FIFOs), closes once.
inline void read_file_bytes(const char* path, std::vector<uint8_t>* out) {
  if (!path || !out) throw std::runtime_error("read_file_bytes: null argument");
  out->clear();
  std::FILE* fp = std::fopen(path, "rb");
  if (!fp) throw std::runtime_error(std::string("cannot open ") + path);
  uint8_t buf[65536];
  for (;;) {
    const size_t got = std::fread(buf, 1, sizeof(buf), fp);
    if (got == 0u) break;
    out->insert(out->end(), buf, buf + got);
  }
  const bool f_err = std::ferror(fp) != 0;
  std::fclose(fp);
  if (f_err) throw std::runtime_error(std::string("read error on ") + path);
}

inline std::vector<uint8_t> read_file_bytes(const std::string& path) {
  std::vector<uint8_t> out;
  read_file_bytes(path.c_str(), &out);
  return out;
}

// Self-contained FIPS-180-4 SHA-256 over an in-memory byte buffer (lowercase 64-hex digest, zero external deps).
inline std::string sha256_bytes_hex(const uint8_t* data, size_t len) {
  static const uint32_t kK[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffaU, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
  };
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
  auto compress = [&](const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(blk[4 * i]) << 24) | (static_cast<uint32_t>(blk[4 * i + 1]) << 16) |
             (static_cast<uint32_t>(blk[4 * i + 2]) << 8) | static_cast<uint32_t>(blk[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t s1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = hh + s1 + ch + kK[i] + w[i];
      const uint32_t s0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = s0 + maj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  };

  size_t off = 0u;
  while (off + 64u <= len) {
    compress(data + off);
    off += 64u;
  }
  uint8_t tail[64];
  size_t tlen = len - off;
  if (tlen > 0u) std::memcpy(tail, data + off, tlen);
  tail[tlen++] = 0x80u;
  if (tlen > 56u) {
    while (tlen < 64u) tail[tlen++] = 0u;
    compress(tail);
    tlen = 0u;
  }
  while (tlen < 56u) tail[tlen++] = 0u;
  const uint64_t total_bits = static_cast<uint64_t>(len) * 8ull;
  for (int i = 0; i < 8; ++i) tail[56 + i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
  compress(tail);

  char hex[65];
  for (int i = 0; i < 8; ++i) std::snprintf(hex + 8 * i, 9, "%08x", h[i]);
  hex[64] = '\0';
  return std::string(hex);
}

inline std::string sha256_bytes_hex(const std::vector<uint8_t>& buf) {
  return sha256_bytes_hex(buf.data(), buf.size());
}

inline std::string sha256_file_hex(const std::string& path) {
  const std::vector<uint8_t> buf = read_file_bytes(path);
  return sha256_bytes_hex(buf);
}

class RecFile {
 public:
  // Parses directly from an already-read, SHA-256-verified in-memory byte buffer (zero file I/O / zero TOCTOU).
  static RecFile load_from_bytes(const std::vector<uint8_t>& buf, const std::string& label = "<buffer>") {
    return RecFile(buf.data(), buf.size(), label);
  }
  RecFile(const uint8_t* data, size_t len, const std::string& label = "<buffer>") {
    size_t pos = 0u;
    bool ended = false;
    while (pos + 56u <= len) {
      char nm[48];
      int32_t hdr[2];
      std::memcpy(nm, data + pos, 48u);
      std::memcpy(hdr, data + pos + 48u, 8u);
      pos += 56u;
      std::string name(nm, 48u);
      const size_t e = name.find_last_not_of(' ');
      name = (e == std::string::npos) ? std::string() : name.substr(0, e + 1u);
      if (name.empty() || hdr[1] < 0 || (hdr[0] != 1 && hdr[0] != 2)) {
        throw std::runtime_error("malformed record header in " + label);
      }
      const size_t nwords = static_cast<size_t>(hdr[1]);
      if (nwords > (len - pos) / 4u) {
        throw std::runtime_error("truncated record payload for " + name + " in " + label);
      }
      Rec r;
      r.kind = hdr[0];
      r.w.resize(nwords);
      if (nwords > 0u) {
        std::memcpy(r.w.data(), data + pos, nwords * 4u);
        pos += nwords * 4u;
      }
      if (name == "END") {
        if (hdr[0] != 2 || hdr[1] != 1) {
          throw std::runtime_error("malformed END record in " + label);
        }
        if (pos != len) {
          throw std::runtime_error("trailing bytes after END in " + label);
        }
        ended = true;
        break;
      }
      if (recs_.count(name)) {
        throw std::runtime_error("duplicate record " + name);
      }
      order_.push_back(name);
      recs_[name] = std::move(r);
    }
    if (!ended) throw std::runtime_error("record stream truncated (no END): " + label);
  }
  bool has(const std::string& n) const { return recs_.count(n) != 0; }
  const Rec* find(const std::string& n) const {
    auto it = recs_.find(n);
    return (it == recs_.end()) ? nullptr : &it->second;
  }
  const Rec& at(const std::string& n) const {
    auto it = recs_.find(n);
    if (it == recs_.end()) throw std::runtime_error("missing record " + n);
    return it->second;
  }
  std::vector<float> f(const std::string& n) const { return at(n).f(n); }
  std::vector<int32_t> i(const std::string& n) const { return at(n).i(n); }
  float f1(const std::string& n) const {
    const std::vector<float> v = f(n);
    if (v.size() != 1u) throw std::runtime_error("expected scalar real32 for " + n);
    return v[0];
  }
  int32_t i1(const std::string& n) const {
    const std::vector<int32_t> v = i(n);
    if (v.size() != 1u) throw std::runtime_error("expected scalar int32 for " + n);
    return v[0];
  }
  const std::vector<std::string>& order() const { return order_; }

 private:
  std::map<std::string, Rec> recs_;
  std::vector<std::string> order_;
};

// Bit comparison of two float arrays; returns the number of differing words and prints the first few.
inline size_t bitdiff(const std::string& what, const std::vector<float>& ref, const float* got, size_t n,
                      size_t max_print = 4) {
  size_t nd = 0;
  if (ref.size() != n) {
    std::printf("  [DIFF] %s: size ref=%zu got=%zu\n", what.c_str(), ref.size(), n);
    return n > ref.size() ? n : ref.size();
  }
  for (size_t k = 0; k < n; ++k) {
    uint32_t a, b;
    std::memcpy(&a, &ref[k], 4);
    std::memcpy(&b, &got[k], 4);
    if (a != b) {
      if (nd < max_print)
        std::printf("  [DIFF] %s[%zu]: ref=%.9g (0x%08x) got=%.9g (0x%08x)\n", what.c_str(), k,
                    static_cast<double>(ref[k]), a, static_cast<double>(got[k]), b);
      ++nd;
    }
  }
  return nd;
}

}  // namespace swg_test
