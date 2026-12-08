// One-DSO-per-process enforcement for libswg_host.so (strict) vs libswg_host_prod.so (prod) (ADR-0006 §4, K8).
//
// Uses dl_iterate_phdr to inspect every loaded ELF shared object's DT_SONAME and path basename,
// catching direct linking, dlopen(RTLD_LOCAL), transitive DT_NEEDED loads, and renamed copies.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifdef __linux__
#include <elf.h>
#include <link.h>
#endif

namespace swg {

inline bool is_swg_host_dso_name(const char* name) {
  if (!name || !*name) return false;
  const char* slash = std::strrchr(name, '/');
  const char* base = slash ? slash + 1 : name;
  // Exact SONAMEs or versioned/copied variants of libswg_host.so / libswg_host_prod.so
  if (std::strcmp(base, "libswg_host.so") == 0 || std::strcmp(base, "libswg_host_prod.so") == 0) return true;
  if (std::strncmp(base, "libswg_host.so.", 15) == 0 || std::strncmp(base, "libswg_host_prod.so.", 20) == 0) return true;
  return false;
}

inline bool check_single_dso_in_process(std::string* err) {
#ifdef __linux__
  struct Found {
    uintptr_t addr = 0;
    std::string label;
  };
  struct Ctx {
    std::vector<Found> loaded;
  } ctx;

  dl_iterate_phdr(
      [](struct dl_phdr_info* info, size_t, void* data) -> int {
        auto* c = static_cast<Ctx*>(data);
        const char* soname = nullptr;
        const ElfW(Dyn)* dyn = nullptr;
        for (ElfW(Half) i = 0; i < info->dlpi_phnum; ++i) {
          if (info->dlpi_phdr[i].p_type == PT_DYNAMIC) {
            dyn = reinterpret_cast<const ElfW(Dyn)*>(info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);
            break;
          }
        }
        if (dyn) {
          uintptr_t strtab = 0;
          ElfW(Xword) soname_off = 0;
          bool has_soname = false;
          for (const ElfW(Dyn)* d = dyn; d->d_tag != DT_NULL; ++d) {
            if (d->d_tag == DT_STRTAB) strtab = static_cast<uintptr_t>(d->d_un.d_ptr);
            else if (d->d_tag == DT_SONAME) {
              soname_off = static_cast<ElfW(Xword)>(d->d_un.d_val);
              has_soname = true;
            }
          }
          if (has_soname && strtab != 0) {
            // On glibc x86_64 DT_STRTAB is already relocated; on some loaders it is relative to dlpi_addr.
            const uintptr_t base = (strtab < info->dlpi_addr) ? (info->dlpi_addr + strtab) : strtab;
            soname = reinterpret_cast<const char*>(base + static_cast<uintptr_t>(soname_off));
          }
        }
        const bool match_so = is_swg_host_dso_name(soname);
        const bool match_path = is_swg_host_dso_name(info->dlpi_name);
        if (match_so || match_path) {
          const uintptr_t a = static_cast<uintptr_t>(info->dlpi_addr);
          for (const Found& f : c->loaded)
            if (f.addr == a) return 0;
          std::string lbl;
          if (soname && *soname) lbl = std::string("SONAME=") + soname;
          if (info->dlpi_name && *info->dlpi_name) {
            if (!lbl.empty()) lbl += " (";
            lbl += info->dlpi_name;
            if (soname && *soname) lbl += ")";
          }
          c->loaded.push_back(Found{a, lbl});
        }
        return 0;
      },
      &ctx);

  if (ctx.loaded.size() > 1) {
    if (err) {
      std::string msg = "one-DSO-per-process violation (ADR-0006 K8): " + std::to_string(ctx.loaded.size()) +
                        " libswg_host DSOs loaded simultaneously: ";
      for (size_t i = 0; i < ctx.loaded.size(); ++i) {
        if (i) msg += ", ";
        msg += ctx.loaded[i].label;
      }
      *err = msg;
    }
    return false;
  }
#else
  (void)err;
#endif
  return true;
}

}  // namespace swg
