// Minimal strict JSON (lane m1b-canairy-serve). See json.h.
#include "nest/json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace swg {
namespace nest {

const JVal* JVal::get(const std::string& k) const {
  if (t != kObj) return nullptr;
  for (const auto& kv : o)
    if (kv.first == k) return &kv.second;
  return nullptr;
}

namespace {
struct P {
  const std::string& s;
  size_t i = 0;
  int max_depth;
  std::string err;
  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
  }
  bool fail(const std::string& m) {
    if (err.empty()) err = m + " at offset " + std::to_string(i);
    return false;
  }
  bool lit(const char* w) {
    size_t k = 0;
    while (w[k]) {
      if (i + k >= s.size() || s[i + k] != w[k]) return fail("bad literal");
      ++k;
    }
    i += k;
    return true;
  }
  static int hexv(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  }
  void put_utf8(std::string* o, uint32_t cp) {
    if (cp < 0x80) {
      *o += static_cast<char>(cp);
    } else if (cp < 0x800) {
      *o += static_cast<char>(0xC0 | (cp >> 6));
      *o += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      *o += static_cast<char>(0xE0 | (cp >> 12));
      *o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      *o += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
      *o += static_cast<char>(0xF0 | (cp >> 18));
      *o += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
      *o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      *o += static_cast<char>(0x80 | (cp & 0x3F));
    }
  }
  bool str(std::string* o) {
    if (i >= s.size() || s[i] != '"') return fail("expected string");
    ++i;
    while (true) {
      if (i >= s.size()) return fail("unterminated string");
      const unsigned char c = static_cast<unsigned char>(s[i]);
      if (c == '"') {
        ++i;
        return true;
      }
      if (c < 0x20) return fail("control character in string");
      if (c == '\\') {
        if (i + 1 >= s.size()) return fail("bad escape");
        const char e = s[i + 1];
        i += 2;
        switch (e) {
          case '"': *o += '"'; break;
          case '\\': *o += '\\'; break;
          case '/': *o += '/'; break;
          case 'b': *o += '\b'; break;
          case 'f': *o += '\f'; break;
          case 'n': *o += '\n'; break;
          case 'r': *o += '\r'; break;
          case 't': *o += '\t'; break;
          case 'u': {
            if (i + 4 > s.size()) return fail("bad \\u escape");
            uint32_t cp = 0;
            for (int k = 0; k < 4; ++k) {
              const int h = hexv(s[i + static_cast<size_t>(k)]);
              if (h < 0) return fail("bad \\u escape");
              cp = cp * 16u + static_cast<uint32_t>(h);
            }
            i += 4;
            if (cp >= 0xD800 && cp <= 0xDFFF) return fail("surrogate escapes are not accepted");
            put_utf8(o, cp);
            break;
          }
          default: return fail("bad escape");
        }
      } else {
        *o += static_cast<char>(c);
        ++i;
      }
    }
  }
  bool num(double* v) {
    const size_t b = i;
    if (i < s.size() && s[i] == '-') ++i;
    if (i >= s.size()) return fail("bad number");
    if (s[i] == '0') {
      ++i;
    } else if (s[i] >= '1' && s[i] <= '9') {
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    } else {
      return fail("bad number");
    }
    if (i < s.size() && s[i] == '.') {
      ++i;
      if (i >= s.size() || !(s[i] >= '0' && s[i] <= '9')) return fail("bad number");
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      if (i >= s.size() || !(s[i] >= '0' && s[i] <= '9')) return fail("bad number");
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    const std::string t = s.substr(b, i - b);
    *v = std::strtod(t.c_str(), nullptr);
    if (!std::isfinite(*v)) return fail("number out of range");
    return true;
  }
  bool val(JVal* v, int depth) {
    if (depth > max_depth) return fail("nesting too deep");
    ws();
    if (i >= s.size()) return fail("unexpected end");
    const char c = s[i];
    if (c == '{') {
      v->t = JVal::kObj;
      ++i;
      ws();
      if (i < s.size() && s[i] == '}') {
        ++i;
        return true;
      }
      while (true) {
        ws();
        std::string k;
        if (!str(&k)) return false;
        for (const auto& kv : v->o)
          if (kv.first == k) return fail("duplicate key '" + k + "'");
        ws();
        if (i >= s.size() || s[i] != ':') return fail("expected ':'");
        ++i;
        JVal x;
        if (!val(&x, depth + 1)) return false;
        v->o.emplace_back(k, std::move(x));
        ws();
        if (i < s.size() && s[i] == ',') {
          ++i;
          continue;
        }
        if (i < s.size() && s[i] == '}') {
          ++i;
          return true;
        }
        return fail("expected ',' or '}'");
      }
    }
    if (c == '[') {
      v->t = JVal::kArr;
      ++i;
      ws();
      if (i < s.size() && s[i] == ']') {
        ++i;
        return true;
      }
      while (true) {
        JVal x;
        if (!val(&x, depth + 1)) return false;
        v->a.push_back(std::move(x));
        ws();
        if (i < s.size() && s[i] == ',') {
          ++i;
          continue;
        }
        if (i < s.size() && s[i] == ']') {
          ++i;
          return true;
        }
        return fail("expected ',' or ']'");
      }
    }
    if (c == '"') {
      v->t = JVal::kStr;
      return str(&v->s);
    }
    if (c == 't') {
      v->t = JVal::kBool;
      v->b = true;
      return lit("true");
    }
    if (c == 'f') {
      v->t = JVal::kBool;
      v->b = false;
      return lit("false");
    }
    if (c == 'n') {
      v->t = JVal::kNull;
      return lit("null");
    }
    v->t = JVal::kNum;
    return num(&v->n);
  }
};
}  // namespace

std::string parse_json(const std::string& text, JVal* out, size_t max_bytes, int max_depth) {
  if (text.size() > max_bytes) return "request too large";
  P p{text, 0, max_depth, ""};
  JVal v;
  if (!p.val(&v, 0)) return p.err;
  p.ws();
  if (p.i != text.size()) return "trailing characters after JSON value at offset " + std::to_string(p.i);
  *out = std::move(v);
  return "";
}

std::string json_quote(const std::string& s) {
  std::string o = "\"";
  for (char ch : s) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c == '"' || c == '\\') {
      o += '\\';
      o += ch;
    } else if (c < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else {
      o += ch;
    }
  }
  return o + "\"";
}

}  // namespace nest
}  // namespace swg
