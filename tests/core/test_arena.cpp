// Arena: one allocation, admission test, nothing after the seal.
#include <cstdlib>
#include <cstring>

#include "check.h"
#include "core/arena.h"

using swg::Arena;

namespace {
int g_allocs = 0, g_frees = 0;
void* alloc_fn(uint64_t bytes, void*) {
  ++g_allocs;
  return std::aligned_alloc(256, (bytes + 255) / 256 * 256);
}
void free_fn(void* p, void*) {
  ++g_frees;
  std::free(p);
}
}  // namespace

int main() {
  {
    Arena a;
    const int r0 = a.reserve("state", 1000);
    const int r1 = a.reserve("slots", 77, 64);
    const int r2 = a.reserve("counters", 32, 8);
    CHECK(r0 == 0 && r1 == 1 && r2 == 2);
    CHECK(a.regions()[1].offset % 64 == 0 && a.regions()[1].offset >= 1000);
    CHECK(a.regions()[2].offset >= a.regions()[1].offset + 77);
    CHECK(a.ptr(r0) == nullptr);  // nothing exists before commit
    std::string why;
    CHECK(!a.admit(a.planned_bytes() - 1, &why) && !why.empty());  // admission refuses over budget
    CHECK(a.admit(a.planned_bytes(), &why));
    CHECK(a.allocations() == 0);
    CHECK(a.commit(alloc_fn, free_fn, nullptr, &why));
    CHECK(g_allocs == 1 && a.allocations() == 1 && a.sealed());
    // regions are disjoint and usable
    std::memset(a.ptr(r0), 1, 1000);
    std::memset(a.ptr(r1), 2, 77);
    std::memset(a.ptr(r2), 3, 32);
    CHECK(static_cast<unsigned char*>(a.ptr(r0))[999] == 1 && static_cast<unsigned char*>(a.ptr(r1))[0] == 2);
    CHECK(a.bytes(r1) == 77);
    // after the seal every request is refused and counted
    CHECK(a.late_requests() == 0);
    CHECK(a.reserve("late", 8) == -1);
    CHECK(!a.commit(alloc_fn, free_fn, nullptr, &why));
    CHECK(a.late_requests() == 2 && g_allocs == 1);
    CHECK(a.table(4096).find("late requests 2") != std::string::npos);
  }
  CHECK(g_frees == 1);  // released exactly once by the destructor
  return t::finish("test_arena");
}
