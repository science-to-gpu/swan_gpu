/* K6 Oracle libm / IFUNC / MXCSR runtime pin verifier (ADR-0006 §4, lane m1b-math).
 *
 * Resolves the exact ELF-versioned libm symbols via dlvsym(RTLD_DEFAULT, ...) and verifies, against
 * cmake/oracle_pin.txt:
 *   - glibc version and the initial MXCSR control word,
 *   - the runtime entry offset of every pinned IFUNC target inside libm.so.6,
 *   - that the pinned symbol NAME is an ELF function symbol at exactly that offset of the resolved
 *     DSO. IFUNC variants (`__powf_fma`, ...) are local symbols: they are looked up in `.symtab`,
 *     `.dynsym` and the MiniDebugInfo symbol table (`.gnu_debugdata`, xz; decoded with the system
 *     liblzma through dlopen, no headers needed).
 * Pin syntax is strict: `<key>: <symbol>@0x<hex>` with nothing after the hex digits, every key exactly
 * once. The file is read whole with its byte length: lines end at LF or CRLF, any other control byte
 * (embedded NUL or CR included) rejects the file. Fails closed (exit 1) on any mismatch, on malformed
 * syntax and when the name cannot be verified.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <gnu/libc-version.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
  const char *name;
  const char *ver;
  const char *pin_key;
} SymSpec;

/* The whole pin file, read once with its byte length (fread; never fgets/strcspn, which cut a value at
 * an embedded NUL or CR and silently dropped what followed: Astra pass-3 finding 5). */
enum { PIN_MAX_BYTES = 1 << 16 };
static unsigned char g_pin[PIN_MAX_BYTES + 1];
static size_t g_pin_len;

/* Reads and validates the bytes of the pin file. Lines end at LF (0x0a) only; exactly one CR directly
 * before the LF (or before EOF) belongs to a CRLF terminator. Every other byte < 0x20 (NUL, a CR anywhere
 * else, TAB, ...) and 0x7f is rejected, wherever it stands in the file. Returns 1 if the file is usable. */
static int load_pin_file(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "FAIL: cannot open pin file %s\n", path);
    return 0;
  }
  g_pin_len = 0;
  size_t got;
  while (g_pin_len < sizeof(g_pin) && (got = fread(g_pin + g_pin_len, 1, sizeof(g_pin) - g_pin_len, f)) > 0)
    g_pin_len += got;
  int err = ferror(f);
  fclose(f);
  if (err || g_pin_len > PIN_MAX_BYTES) {
    fprintf(stderr, "FAIL: pin file %s: %s\n", path, err ? "read error" : "larger than 65536 bytes");
    return 0;
  }
  size_t line = 1;
  for (size_t i = 0; i < g_pin_len; ++i) {
    unsigned char c = g_pin[i];
    if (c == '\n') {
      ++line;
    } else if (c == '\r' && (i + 1 == g_pin_len || g_pin[i + 1] == '\n')) {
      /* CR of a CRLF line terminator */
    } else if (c < 0x20 || c == 0x7f) {
      fprintf(stderr, "FAIL: pin file %s: forbidden control byte 0x%02x at line %zu (file offset %zu); "
                      "only LF or CRLF line ends are allowed\n", path, (unsigned)c, line, i);
      return 0;
    }
  }
  return 1;
}

/* Returns the number of `key: value` lines (0 = missing, 1 = ok, >1 = duplicate key, -1 = a value that
 * does not fit `out`). The value is the complete field up to the line end, by byte length. */
static int read_pin_value(const char *key, char *out, size_t out_sz) {
  size_t klen = strlen(key);
  int hits = 0;
  for (size_t pos = 0; pos < g_pin_len;) {
    const unsigned char *line = g_pin + pos;
    const unsigned char *nl = (const unsigned char *)memchr(line, '\n', g_pin_len - pos);
    size_t len = nl ? (size_t)(nl - line) : g_pin_len - pos;
    pos += len + (nl ? 1 : 0);
    if (len > 0 && line[len - 1] == '\r') --len; /* the one CR load_pin_file() allows */
    if (len < klen + 2 || memcmp(line, key, klen) != 0 || line[klen] != ':' || line[klen + 1] != ' ') continue;
    size_t n = len - klen - 2;
    if (n >= out_sz) return -1; /* never truncate a field */
    if (hits == 0) {
      memcpy(out, line + klen + 2, n); /* no NUL inside: load_pin_file() rejected the file otherwise */
      out[n] = '\0';
    }
    ++hits;
  }
  return hits;
}

static const char *pin_hits_error(int hits) {
  return hits == 0 ? "missing" : hits < 0 ? "overlong" : "duplicate";
}

/* Strict hex: "0x" + 1..16 hex digits + end of string. No sign, no blanks, no trailing characters. */
static int parse_hex_strict(const char *s, uint64_t *out) {
  if (s[0] != '0' || s[1] != 'x') return 0;
  const char *p = s + 2;
  uint64_t v = 0;
  int nd = 0;
  for (; *p; ++p, ++nd) {
    int d;
    if (*p >= '0' && *p <= '9') d = *p - '0';
    else if (*p >= 'a' && *p <= 'f') d = *p - 'a' + 10;
    else if (*p >= 'A' && *p <= 'F') d = *p - 'A' + 10;
    else return 0;
    if (nd >= 16) return 0;
    v = (v << 4) | (uint64_t)d;
  }
  if (nd == 0) return 0;
  *out = v;
  return 1;
}

static int valid_symbol_name(const char *s, size_t n) {
  if (n == 0) return 0;
  for (size_t i = 0; i < n; ++i) {
    char c = s[i];
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) return 0;
  }
  return 1;
}

/* ---- ELF symbol lookup by address ---- */

typedef struct {
  int tables;      /* symbol tables scanned */
  int matched;     /* pinned name found at the address */
  char names[256]; /* function symbols found at the address (diagnostic) */
} SymLookup;

static void note_name(SymLookup *lk, const char *nm) {
  size_t have = strlen(lk->names);
  size_t n = strlen(nm);
  if (strstr(lk->names, nm)) return;
  if (have + n + 2 >= sizeof(lk->names)) return;
  if (have) lk->names[have++] = ',';
  memcpy(lk->names + have, nm, n + 1);
}

typedef int (*lzma_sbd_fn)(uint64_t *memlimit, uint32_t flags, const void *allocator,
                           const uint8_t *in, size_t *in_pos, size_t in_size,
                           uint8_t *out, size_t *out_pos, size_t out_size);

/* xz-decode a MiniDebugInfo section with the system liblzma; returns malloc'ed image or NULL. */
static uint8_t *xz_decode(const uint8_t *in, size_t in_size, size_t *out_size) {
  void *h = dlopen("liblzma.so.5", RTLD_NOW | RTLD_LOCAL);
  if (!h) return NULL;
  void *sym = dlsym(h, "lzma_stream_buffer_decode");
  if (!sym) return NULL;
  lzma_sbd_fn decode;
  memcpy(&decode, &sym, sizeof(decode));
  for (size_t cap = in_size * 16 + 4096; cap <= ((size_t)1 << 29); cap *= 2) {
    uint8_t *out = (uint8_t *)malloc(cap);
    if (!out) return NULL;
    uint64_t memlimit = UINT64_MAX;
    size_t in_pos = 0, out_pos = 0;
    int rc = decode(&memlimit, 0x08u /* LZMA_CONCATENATED */, NULL, in, &in_pos, in_size, out, &out_pos, cap);
    if (rc == 0 /* LZMA_OK */ && in_pos == in_size) {
      *out_size = out_pos;
      return out;
    }
    free(out);
    if (rc != 10 /* LZMA_BUF_ERROR: output too small */) return NULL;
  }
  return NULL;
}

/* Scans every SHT_SYMTAB/SHT_DYNSYM of an ELF64 image (and, depth 0 only, its .gnu_debugdata) for
 * FUNC/IFUNC symbols with st_value == vaddr. All offsets are bounds-checked against the image. */
static void elf_lookup(const uint8_t *img, size_t n, uint64_t vaddr, const char *want, int depth,
                       SymLookup *lk) {
  if (n < sizeof(Elf64_Ehdr)) return;
  Elf64_Ehdr eh;
  memcpy(&eh, img, sizeof(eh));
  if (memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 || eh.e_ident[EI_CLASS] != ELFCLASS64 ||
      eh.e_ident[EI_DATA] != ELFDATA2LSB) return;
  if (eh.e_shentsize != sizeof(Elf64_Shdr) || eh.e_shnum == 0) return;
  if (eh.e_shoff > n || (uint64_t)eh.e_shnum * sizeof(Elf64_Shdr) > n - eh.e_shoff) return;
  const uint8_t *sht = img + eh.e_shoff;

  Elf64_Shdr shstr;
  int have_shstr = 0;
  if (eh.e_shstrndx < eh.e_shnum) {
    memcpy(&shstr, sht + (size_t)eh.e_shstrndx * sizeof(Elf64_Shdr), sizeof(shstr));
    have_shstr = shstr.sh_type == SHT_STRTAB && shstr.sh_offset <= n && shstr.sh_size <= n - shstr.sh_offset;
  }

  for (unsigned i = 0; i < eh.e_shnum; ++i) {
    Elf64_Shdr sh;
    memcpy(&sh, sht + (size_t)i * sizeof(Elf64_Shdr), sizeof(sh));
    if (sh.sh_type == SHT_SYMTAB || sh.sh_type == SHT_DYNSYM) {
      if (sh.sh_entsize != sizeof(Elf64_Sym) || sh.sh_link >= eh.e_shnum) continue;
      if (sh.sh_offset > n || sh.sh_size > n - sh.sh_offset) continue;
      Elf64_Shdr st;
      memcpy(&st, sht + (size_t)sh.sh_link * sizeof(Elf64_Shdr), sizeof(st));
      if (st.sh_type != SHT_STRTAB || st.sh_offset > n || st.sh_size > n - st.sh_offset) continue;
      const char *strtab = (const char *)(img + st.sh_offset);
      ++lk->tables;
      size_t nsym = sh.sh_size / sizeof(Elf64_Sym);
      for (size_t k = 0; k < nsym; ++k) {
        Elf64_Sym s;
        memcpy(&s, img + sh.sh_offset + k * sizeof(Elf64_Sym), sizeof(s));
        unsigned type = ELF64_ST_TYPE(s.st_info);
        if (type != STT_FUNC && type != STT_GNU_IFUNC) continue;
        if (s.st_shndx == SHN_UNDEF || s.st_value != vaddr) continue;
        if (s.st_name >= st.sh_size) continue;
        const char *nm = strtab + s.st_name;
        size_t maxlen = st.sh_size - s.st_name;
        size_t len = strnlen(nm, maxlen);
        if (len == maxlen || len == 0 || len >= 128) continue; /* unterminated / empty / absurd */
        note_name(lk, nm);
        if (strcmp(nm, want) == 0) lk->matched = 1;
      }
    } else if (depth == 0 && have_shstr && sh.sh_type == SHT_PROGBITS && sh.sh_name < shstr.sh_size) {
      const char *secname = (const char *)(img + shstr.sh_offset + sh.sh_name);
      size_t maxlen = shstr.sh_size - sh.sh_name;
      if (strnlen(secname, maxlen) == maxlen || strcmp(secname, ".gnu_debugdata") != 0) continue;
      if (sh.sh_offset > n || sh.sh_size > n - sh.sh_offset || sh.sh_size == 0) continue;
      size_t dn = 0;
      uint8_t *dbg = xz_decode(img + sh.sh_offset, sh.sh_size, &dn);
      if (!dbg) {
        fprintf(stderr, "WARN: cannot xz-decode .gnu_debugdata (liblzma.so.5 missing or corrupt section)\n");
        continue;
      }
      elf_lookup(dbg, dn, vaddr, want, 1, lk);
      free(dbg);
    }
  }
}

/* Lowest PT_LOAD vaddr (page-floored): dli_fbase maps this address, so vaddr = offset + this. */
static int elf_load_bias_vaddr(const uint8_t *img, size_t n, uint64_t *min_vaddr) {
  if (n < sizeof(Elf64_Ehdr)) return 0;
  Elf64_Ehdr eh;
  memcpy(&eh, img, sizeof(eh));
  if (memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 || eh.e_ident[EI_CLASS] != ELFCLASS64) return 0;
  if (eh.e_phentsize != sizeof(Elf64_Phdr) || eh.e_phnum == 0) return 0;
  if (eh.e_phoff > n || (uint64_t)eh.e_phnum * sizeof(Elf64_Phdr) > n - eh.e_phoff) return 0;
  int found = 0;
  uint64_t lo = 0;
  for (unsigned i = 0; i < eh.e_phnum; ++i) {
    Elf64_Phdr ph;
    memcpy(&ph, img + eh.e_phoff + (size_t)i * sizeof(Elf64_Phdr), sizeof(ph));
    if (ph.p_type != PT_LOAD) continue;
    uint64_t v = ph.p_vaddr & ~(uint64_t)0xfff;
    if (!found || v < lo) lo = v;
    found = 1;
  }
  *min_vaddr = lo;
  return found;
}

static int lookup_symbol_at(const char *dso, uint64_t offset, const char *want, SymLookup *lk) {
  memset(lk, 0, sizeof(*lk));
  int fd = open(dso, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return 0;
  struct stat sb;
  if (fstat(fd, &sb) != 0 || sb.st_size <= 0) {
    close(fd);
    return 0;
  }
  size_t n = (size_t)sb.st_size;
  void *m = mmap(NULL, n, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (m == MAP_FAILED) return 0;
  uint64_t min_vaddr = 0;
  int ok = elf_load_bias_vaddr((const uint8_t *)m, n, &min_vaddr);
  if (ok) elf_lookup((const uint8_t *)m, n, offset + min_vaddr, want, 0, lk);
  munmap(m, n);
  return ok;
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "Usage: %s <cmake/oracle_pin.txt>\n", argv[0]);
    return 2;
  }
  const char *pin_path = argv[1];
  int ok = 1;
  int hits;
  if (!load_pin_file(pin_path)) return 1;

  char want[128];
  hits = read_pin_value("glibc_version", want, sizeof(want));
  if (hits != 1) {
    fprintf(stderr, "FAIL: %s glibc_version in %s\n", pin_hits_error(hits), pin_path);
    return 1;
  }
  const char *got_glibc = gnu_get_libc_version();
  printf("glibc_version: got=%s pin=%s\n", got_glibc, want);
  if (strcmp(got_glibc, want) != 0) {
    fprintf(stderr, "FAIL: glibc_version mismatch!\n");
    ok = 0;
  }

  uint32_t mxcsr_ctrl = _mm_getcsr() & 0xffc0u;
  hits = read_pin_value("mxcsr_control", want, sizeof(want));
  if (hits != 1) {
    fprintf(stderr, "FAIL: %s mxcsr_control in %s\n", pin_hits_error(hits), pin_path);
    return 1;
  }
  uint64_t want_mx = 0;
  if (!parse_hex_strict(want, &want_mx) || want_mx > 0xffffu) {
    fprintf(stderr, "FAIL: malformed pin mxcsr_control=%s (want 0x<hex>, nothing after it)\n", want);
    ok = 0;
  } else {
    printf("mxcsr_control: got=0x%04x pin=0x%04x\n", mxcsr_ctrl, (unsigned)want_mx);
    if (mxcsr_ctrl != (uint32_t)want_mx) {
      fprintf(stderr, "FAIL: mxcsr_control mismatch!\n");
      ok = 0;
    }
  }

  const SymSpec specs[] = {
    {"expf",  "GLIBC_2.27", "ifunc_expf"},
    {"logf",  "GLIBC_2.27", "ifunc_logf"},
    {"powf",  "GLIBC_2.27", "ifunc_powf"},
    {"sinf",  "GLIBC_2.2.5", "ifunc_sinf"},
    {"tanhf", "GLIBC_2.2.5", "ifunc_tanhf"},
  };

  for (size_t i = 0; i < sizeof(specs) / sizeof(specs[0]); ++i) {
    hits = read_pin_value(specs[i].pin_key, want, sizeof(want));
    if (hits != 1) {
      fprintf(stderr, "FAIL: %s %s in %s\n", pin_hits_error(hits), specs[i].pin_key, pin_path);
      ok = 0;
      continue;
    }
    /* Strict syntax: <symbol>@0x<hex>, exactly one '@', nothing after the hex digits. */
    const char *at = strchr(want, '@');
    uint64_t want_off = 0;
    char want_name[128];
    if (!at || strchr(at + 1, '@') || !valid_symbol_name(want, (size_t)(at - want)) ||
        !parse_hex_strict(at + 1, &want_off)) {
      fprintf(stderr, "FAIL: malformed pin %s=%s (want <symbol>@0x<hex>, nothing after it)\n",
              specs[i].pin_key, want);
      ok = 0;
      continue;
    }
    memcpy(want_name, want, (size_t)(at - want));
    want_name[at - want] = '\0';

    void *fn = dlvsym(RTLD_DEFAULT, specs[i].name, specs[i].ver);
    if (!fn) {
      fprintf(stderr, "FAIL: dlvsym(%s@%s) returned NULL\n", specs[i].name, specs[i].ver);
      ok = 0;
      continue;
    }
    Dl_info info;
    if (!dladdr(fn, &info) || !info.dli_fbase || !info.dli_fname) {
      fprintf(stderr, "FAIL: dladdr(%s) failed\n", specs[i].name);
      ok = 0;
      continue;
    }
    uintptr_t got_off = (uintptr_t)fn - (uintptr_t)info.dli_fbase;
    SymLookup lk;
    int elf_ok = lookup_symbol_at(info.dli_fname, (uint64_t)got_off, want_name, &lk);
    printf("%s (%s@%s): dso=%s offset=0x%lx symbols=%s pin=%s\n",
           specs[i].pin_key, specs[i].name, specs[i].ver, info.dli_fname,
           (unsigned long)got_off, lk.names[0] ? lk.names : "?", want);
    if ((uint64_t)got_off != want_off) {
      fprintf(stderr, "FAIL: %s resolved offset 0x%lx != pinned 0x%lx!\n",
              specs[i].pin_key, (unsigned long)got_off, (unsigned long)want_off);
      ok = 0;
    }
    if (!elf_ok || lk.tables == 0) {
      fprintf(stderr, "FAIL: %s cannot verify symbol name: no readable ELF symbol table in %s\n",
              specs[i].pin_key, info.dli_fname);
      ok = 0;
    } else if (!lk.matched) {
      fprintf(stderr, "FAIL: %s pinned symbol name '%s' is not a function symbol at offset 0x%lx of %s "
                      "(symbols there: %s)!\n",
              specs[i].pin_key, want_name, (unsigned long)got_off, info.dli_fname,
              lk.names[0] ? lk.names : "none");
      ok = 0;
    }
  }

  return ok ? 0 : 1;
}
