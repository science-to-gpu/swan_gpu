// Arena: ONE allocation at create, nothing allocated, resized or freed afterwards (design §4.4, R1).
// Usage: reserve() every region → admit() against the budget → commit() (the single allocation, by
// the backend's allocator) → seal. Any request after the seal is refused and counted; the count is
// reported and must be zero ("zero allocations after create").
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace swg {

class Arena {
 public:
  using AllocFn = void* (*)(uint64_t bytes, void* ctx);
  using FreeFn = void (*)(void* p, void* ctx);
  struct Region {
    std::string name;
    uint64_t bytes = 0, offset = 0;
  };

  ~Arena();
  // Plans a region; returns its id, or -1 (and counts a late request) once the arena is sealed.
  int reserve(const std::string& name, uint64_t bytes, uint64_t align = 256);
  uint64_t planned_bytes() const { return total_; }
  // Admission test: the planned total must fit the budget (bytes). Fills *why on refusal.
  bool admit(uint64_t budget_bytes, std::string* why) const;
  // The single allocation. Seals the arena.
  bool commit(AllocFn alloc, FreeFn free_fn, void* ctx, std::string* err);
  void* ptr(int region) const;
  uint64_t bytes(int region) const;
  const std::vector<Region>& regions() const { return regions_; }
  bool sealed() const { return sealed_; }
  uint64_t late_requests() const { return late_; }
  uint64_t allocations() const { return allocations_; }  // 0 before commit, 1 after
  void release();
  // Budget table (one line per region, total, budget) for logs and the timing JSON.
  std::string table(uint64_t budget_bytes) const;

 private:
  std::vector<Region> regions_;
  uint64_t total_ = 0, late_ = 0, allocations_ = 0;
  bool sealed_ = false;
  void* base_ = nullptr;
  FreeFn free_ = nullptr;
  void* ctx_ = nullptr;
};

}  // namespace swg
