#include "core/arena.h"

#include <cstdio>

namespace swg {

Arena::~Arena() { release(); }

int Arena::reserve(const std::string& name, uint64_t bytes, uint64_t align) {
  if (sealed_) {
    ++late_;
    return -1;
  }
  if (align == 0) align = 1;
  const uint64_t offset = (total_ + align - 1) / align * align;
  regions_.push_back({name, bytes, offset});
  total_ = offset + bytes;
  return static_cast<int>(regions_.size()) - 1;
}

bool Arena::admit(uint64_t budget_bytes, std::string* why) const {
  if (total_ <= budget_bytes) return true;
  if (why) *why = "arena needs " + std::to_string(total_) + " B but the budget is " + std::to_string(budget_bytes) + " B";
  return false;
}

bool Arena::commit(AllocFn alloc, FreeFn free_fn, void* ctx, std::string* err) {
  if (sealed_) {
    ++late_;
    if (err) *err = "arena already committed";
    return false;
  }
  base_ = alloc(total_ ? total_ : 1, ctx);
  if (!base_) {
    if (err) *err = "arena allocation of " + std::to_string(total_) + " B failed";
    return false;
  }
  free_ = free_fn;
  ctx_ = ctx;
  allocations_ = 1;
  sealed_ = true;
  return true;
}

void* Arena::ptr(int region) const {
  if (!base_ || region < 0 || region >= static_cast<int>(regions_.size())) return nullptr;
  return static_cast<char*>(base_) + regions_[static_cast<size_t>(region)].offset;
}

uint64_t Arena::bytes(int region) const {
  if (region < 0 || region >= static_cast<int>(regions_.size())) return 0;
  return regions_[static_cast<size_t>(region)].bytes;
}

void Arena::release() {
  if (base_ && free_) free_(base_, ctx_);
  base_ = nullptr;
}

std::string Arena::table(uint64_t budget_bytes) const {
  std::string s;
  char line[160];
  for (const Region& r : regions_) {
    std::snprintf(line, sizeof line, "  %-24s %14llu B  @%llu\n", r.name.c_str(),
                  static_cast<unsigned long long>(r.bytes), static_cast<unsigned long long>(r.offset));
    s += line;
  }
  std::snprintf(line, sizeof line, "  %-24s %14llu B  (budget %llu B, allocations %llu, late requests %llu)\n", "TOTAL",
                static_cast<unsigned long long>(total_), static_cast<unsigned long long>(budget_bytes),
                static_cast<unsigned long long>(allocations_), static_cast<unsigned long long>(late_));
  s += line;
  return s;
}

}  // namespace swg
