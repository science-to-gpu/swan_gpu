// Minimal test harness: CHECK records a failure and continues; main returns the failure count.
#pragma once
#include <cstdio>
namespace t {
inline int& failures() { static int n = 0; return n; }
inline int& checks() { static int n = 0; return n; }
inline int finish(const char* name) {
  std::printf("%s: %d checks, %d failures\n", name, checks(), failures());
  return failures() == 0 ? 0 : 1;
}
}  // namespace t
#define CHECK(cond)                                                                 \
  do {                                                                              \
    ++t::checks();                                                                  \
    if (!(cond)) {                                                                  \
      ++t::failures();                                                              \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
    }                                                                               \
  } while (0)
