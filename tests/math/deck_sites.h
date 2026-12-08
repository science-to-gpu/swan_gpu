// Per-deck recorded call-site coverage for the math tests (lane m1b-math, Astra pass-2 finding 3).
//
// The interposer writes one capture directory per oracle deck (`<dir>/<fn>.bin`, records keyed by the
// call site's offset in swan.exe). A site requirement is bound to ONE deck:
//   --deck=<label>:<dir>                              e.g. --deck=har:/work/interpose/har_args
//   --require-deck-site=<label>:<fn>:0x<off>:<min>    e.g. --require-deck-site=can:powf:0xccfeb:1000
// A requirement is never satisfied by records of another deck (the former `--require-site` summed the
// decks, so Canairy could lose a whole hot site unnoticed). Syntax is strict; a requirement naming an
// undeclared deck or an unknown function, a declared deck without any requirement, `min` = 0 and
// trailing characters are usage errors (exit 2).
#pragma once

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace swg_math_test {

struct Deck {
  std::string label;
  std::string dir;
};

struct DeckSiteReq {
  std::string deck;
  std::string fn;
  uint32_t site_off = 0;
  uint64_t min_count = 0;
};

// deck label -> libm function -> call-site offset -> number of recorded calls
using DeckSiteCounts = std::map<std::string, std::map<std::string, std::map<uint32_t, uint64_t>>>;

inline bool is_recorded_fn(const std::string& fn) {
  return fn == "tanhf" || fn == "expf" || fn == "logf" || fn == "sinf" || fn == "powf";
}

// Whole-string unsigned parse: digits of the base only, at least one, no sign/blank/suffix.
inline bool parse_u64_strict(const std::string& s, unsigned base, uint64_t& out) {
  if (s.empty() || s.size() > 16) return false;
  uint64_t v = 0;
  for (char c : s) {
    unsigned d = 0;
    if (c >= '0' && c <= '9') d = static_cast<unsigned>(c - '0');
    else if (base == 16 && c >= 'a' && c <= 'f') d = static_cast<unsigned>(c - 'a') + 10u;
    else if (base == 16 && c >= 'A' && c <= 'F') d = static_cast<unsigned>(c - 'A') + 10u;
    else return false;
    v = v * base + d;
  }
  out = v;
  return true;
}

inline bool valid_label(const std::string& s) {
  if (s.empty()) return false;
  for (char c : s) {
    if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) return false;
  }
  return true;
}

// "<label>:<dir>"
inline bool parse_deck(const std::string& spec, std::vector<Deck>& decks) {
  const size_t p = spec.find(':');
  if (p == std::string::npos || !valid_label(spec.substr(0, p)) || p + 1 >= spec.size()) {
    std::fprintf(stderr, "Bad --deck spec (want <label>:<dir>): %s\n", spec.c_str());
    return false;
  }
  Deck d{spec.substr(0, p), spec.substr(p + 1)};
  for (const auto& e : decks) {
    if (e.label == d.label) {
      std::fprintf(stderr, "Duplicate --deck label: %s\n", d.label.c_str());
      return false;
    }
  }
  decks.push_back(d);
  return true;
}

// "<label>:<fn>:0x<off>:<min>"
inline bool parse_deck_site_req(const std::string& spec, std::vector<DeckSiteReq>& reqs) {
  std::vector<std::string> parts;
  size_t start = 0;
  for (;;) {
    const size_t p = spec.find(':', start);
    parts.push_back(spec.substr(start, p == std::string::npos ? std::string::npos : p - start));
    if (p == std::string::npos) break;
    start = p + 1;
  }
  DeckSiteReq r;
  uint64_t off = 0;
  if (parts.size() != 4 || !valid_label(parts[0]) || !is_recorded_fn(parts[1]) ||
      parts[2].size() < 3 || parts[2].compare(0, 2, "0x") != 0 ||
      !parse_u64_strict(parts[2].substr(2), 16, off) || off > 0xffffffffull ||
      !parse_u64_strict(parts[3], 10, r.min_count) || r.min_count == 0) {
    std::fprintf(stderr, "Bad --require-deck-site spec (want <deck>:<fn>:0x<off>:<min>=1..): %s\n",
                 spec.c_str());
    return false;
  }
  r.deck = parts[0];
  r.fn = parts[1];
  r.site_off = static_cast<uint32_t>(off);
  for (const auto& e : reqs) {
    if (e.deck == r.deck && e.fn == r.fn && e.site_off == r.site_off) {
      std::fprintf(stderr, "Duplicate --require-deck-site: %s\n", spec.c_str());
      return false;
    }
  }
  reqs.push_back(r);
  return true;
}

// Every requirement names a declared deck; every declared deck has at least one requirement.
inline bool validate_deck_reqs(const std::vector<Deck>& decks, const std::vector<DeckSiteReq>& reqs) {
  bool ok = true;
  for (const auto& r : reqs) {
    bool found = false;
    for (const auto& d : decks) found = found || (d.label == r.deck);
    if (!found) {
      std::fprintf(stderr, "--require-deck-site names undeclared deck '%s'\n", r.deck.c_str());
      ok = false;
    }
  }
  for (const auto& d : decks) {
    bool found = false;
    for (const auto& r : reqs) found = found || (d.label == r.deck);
    if (!found) {
      std::fprintf(stderr, "--deck=%s has no --require-deck-site (per-deck coverage is mandatory)\n",
                   d.label.c_str());
      ok = false;
    }
  }
  return ok;
}

// Prints one `# deck_site_check ...` line per requirement; false if any deck misses a required site.
inline bool check_deck_sites(const std::vector<DeckSiteReq>& reqs, const DeckSiteCounts& counts) {
  bool ok = true;
  for (const auto& r : reqs) {
    uint64_t got = 0;
    const auto it_d = counts.find(r.deck);
    if (it_d != counts.end()) {
      const auto it_f = it_d->second.find(r.fn);
      if (it_f != it_d->second.end()) {
        const auto it_s = it_f->second.find(r.site_off);
        if (it_s != it_f->second.end()) got = it_s->second;
      }
    }
    const bool pass = got >= r.min_count;
    std::printf("# deck_site_check deck=%s fn=%s site=0x%x got=%llu min=%llu %s\n",
                r.deck.c_str(), r.fn.c_str(), r.site_off,
                static_cast<unsigned long long>(got),
                static_cast<unsigned long long>(r.min_count), pass ? "OK" : "FAIL");
    if (!pass) ok = false;
  }
  return ok;
}

}  // namespace swg_math_test
