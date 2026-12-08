/* LD_PRELOAD return-address interposer for SWAN 41.51 pinned serial oracle (lane m1b-math).
 *
 * Intercepts every math/power symbol imported by oracle/build/serial/swan.exe with matching
 * ELF symbol versions (interpose_libm.map), delegates strictly via dlvsym(RTLD_NEXT, name, ver)
 * (fail-closed: ZERO unversioned fallback), preserves sticky MXCSR flags across all recording
 * code (_mm_getcsr/_mm_setcsr), records per-(symbol, caller_offset) call counts and domain stats,
 * checks every write error (fail-closed), and captures site-stratified + rare-input arguments.
 *
 * Environment variables:
 *   SWG_INTERPOSE_OUT          path to TSV report
 *   SWG_INTERPOSE_ARGS_DIR     optional directory to dump site-stratified binary args
 *   SWG_INTERPOSE_SITE_MAX     max regular records per (symbol, site) (default 16384)
 *   SWG_INTERPOSE_SITE_WARM    initial stride-1 records per site (default 1024)
 *   SWG_INTERPOSE_SITE_STRIDE  stride after warm phase per site (default 512)
 *   SWG_INTERPOSE_RARE_MAX     additional rare-input budget per site (default 4096)
 */
#define _GNU_SOURCE
#include <complex.h>
#include <dlfcn.h>
#include <immintrin.h>
#include <link.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum FnId {
  FN_ACOSF = 0,
  FN_ASINF,
  FN_ATAN2,
  FN_ATAN2F,
  FN_ATANF,
  FN_CABS,
  FN_COS,
  FN_COSF,
  FN_COSHF,
  FN_EXPF,
  FN_LOG10F,
  FN_LOG,
  FN_LOGF,
  FN_LROUND,
  FN_LROUNDF,
  FN_POW,
  FN_POWF,
  FN_SIN,
  FN_SINCOS,
  FN_SINCOSF,
  FN_SINF,
  FN_SINHF,
  FN_TANF,
  FN_TANHF,
  FN_POWISF2,
  FN_POWIDF2,
  FN_GFORTRAN_POW_I4_I4,
  FN_COUNT
};

static const char *const kFnNames[FN_COUNT] = {
  "acosf", "asinf", "atan2", "atan2f", "atanf", "cabs", "cos", "cosf", "coshf",
  "expf", "log10f", "log", "logf", "lround", "lroundf", "pow", "powf", "sin",
  "sincos", "sincosf", "sinf", "sinhf", "tanf", "tanhf",
  "__powisf2", "__powidf2", "_gfortran_pow_i4_i4"
};

static const char *const kFnVers[FN_COUNT] = {
  "GLIBC_2.2.5", "GLIBC_2.2.5", "GLIBC_2.2.5", "GLIBC_2.2.5", "GLIBC_2.2.5",
  "GLIBC_2.2.5", "GLIBC_2.2.5", "GLIBC_2.2.5", "GLIBC_2.2.5",
  "GLIBC_2.27",  "GLIBC_2.2.5", "GLIBC_2.29",  "GLIBC_2.27",
  "GLIBC_2.2.5", "GLIBC_2.2.5", "GLIBC_2.29",  "GLIBC_2.27",
  "GLIBC_2.2.5", "GLIBC_2.2.5", "GLIBC_2.2.5", "GLIBC_2.2.5",
  "GLIBC_2.2.5", "GLIBC_2.2.5", "GLIBC_2.2.5",
  "GCC_4.0.0",   "GCC_4.0.0",   "GFORTRAN_8"
};

typedef struct {
  uintptr_t ret_addr;
  uint32_t fn_id;
  uint32_t used;
  uint64_t count;
  uint64_t n_nan;
  uint64_t n_inf;
  uint64_t n_subnorm;
  uint64_t n_negzero;
  uint64_t cap_seen;
  uint64_t cap_written;
  uint64_t cap_rare_written;
  double min_x;
  double max_x;
  double min_y;
  double max_y;
} SiteEntry;

#define TABLE_CAP 16384u
#define TABLE_MASK (TABLE_CAP - 1u)
static SiteEntry g_table[TABLE_CAP];
static uint64_t g_overflow = 0;
static uint64_t g_write_errors = 0;

static uintptr_t g_exe_base = 0;
static uintptr_t g_exe_end = 0;
static uint32_t g_mxcsr_init = 0;
static uint32_t g_mxcsr_fini = 0;
static int g_mxcsr_changed = 0;
static int g_inited = 0;

/* Site-stratified argument capture records */
typedef struct {
  uint32_t site_off;
  uint32_t a_bits;
  uint32_t b_bits;
  uint32_t r_bits;
} ArgRecF32;

typedef struct {
  uint32_t site_off;
  uint32_t pad;
  uint64_t a_bits;
  uint64_t b_bits;
  uint64_t r_bits;
} ArgRecF64;

static FILE *g_cap_files[FN_COUNT];
static uint64_t g_site_max = 16384;
static uint64_t g_site_warm = 1024;
static uint64_t g_site_stride = 512;
static uint64_t g_rare_max = 4096;
static int g_cap_enabled = 0;

static void *g_real[FN_COUNT];

static void fail_closed(int code, const char *msg, const char *detail) {
  fprintf(stderr, "[interpose_libm] FATAL: %s (%s)\n", msg, detail ? detail : "");
  fflush(stderr);
  _exit(code);
}

static void *resolve_strict(int id) {
  if (!g_real[id]) {
    void *p = dlvsym(RTLD_NEXT, kFnNames[id], kFnVers[id]);
    if (!p) {
      char buf[128];
      snprintf(buf, sizeof(buf), "%s@%s", kFnNames[id], kFnVers[id]);
      fail_closed(99, "dlvsym(RTLD_NEXT) failed (no unversioned fallback allowed)", buf);
    }
    g_real[id] = p;
  }
  return g_real[id];
}

static int phdr_cb(struct dl_phdr_info *info, size_t size, void *data) {
  (void)size;
  (void)data;
  if (info->dlpi_name && info->dlpi_name[0] == '\0') {
    g_exe_base = (uintptr_t)info->dlpi_addr;
    uintptr_t hi = g_exe_base;
    for (int i = 0; i < info->dlpi_phnum; ++i) {
      uintptr_t seg_end = g_exe_base + info->dlpi_phdr[i].p_vaddr + info->dlpi_phdr[i].p_memsz;
      if (seg_end > hi) hi = seg_end;
    }
    g_exe_end = hi;
    return 1;
  }
  return 0;
}

static void init_once(void) {
  if (g_inited) return;
  uint32_t saved = _mm_getcsr();
  g_inited = 1;
  g_mxcsr_init = saved;
  dl_iterate_phdr(phdr_cb, NULL);
  /* Eagerly resolve all libm GLIBC-versioned symbols strictly (fail-closed on mismatch).
   * libgcc_s / libgfortran symbols are resolved strictly on first call (or eagerly if present)
   * so standalone C tests that do not link libgfortran still work without unversioned fallback. */
  for (int i = 0; i < FN_POWISF2; ++i) {
    (void)resolve_strict(i);
  }
  for (int i = FN_POWISF2; i < FN_COUNT; ++i) {
    g_real[i] = dlvsym(RTLD_NEXT, kFnNames[i], kFnVers[i]);
  }

  const char *cap_dir = getenv("SWG_INTERPOSE_ARGS_DIR");
  if (cap_dir && cap_dir[0]) {
    g_cap_enabled = 1;
    const char *m = getenv("SWG_INTERPOSE_SITE_MAX");
    if (m && m[0]) g_site_max = (uint64_t)strtoull(m, NULL, 10);
    const char *w = getenv("SWG_INTERPOSE_SITE_WARM");
    if (w && w[0]) g_site_warm = (uint64_t)strtoull(w, NULL, 10);
    const char *st = getenv("SWG_INTERPOSE_SITE_STRIDE");
    if (st && st[0]) {
      uint64_t v = (uint64_t)strtoull(st, NULL, 10);
      if (v >= 1) g_site_stride = v;
    }
    const char *rm = getenv("SWG_INTERPOSE_RARE_MAX");
    if (rm && rm[0]) g_rare_max = (uint64_t)strtoull(rm, NULL, 10);

    static const int kCapFns[] = {
      FN_POWF, FN_TANHF, FN_EXPF, FN_LOGF, FN_SINF, FN_SINHF, FN_COSHF,
      FN_LOG10F, FN_ATANF, FN_ATAN2F, FN_POW, FN_LOG, FN_POWISF2, FN_POWIDF2
    };
    for (size_t k = 0; k < sizeof(kCapFns) / sizeof(kCapFns[0]); ++k) {
      int id = kCapFns[k];
      char path[1024];
      int n = snprintf(path, sizeof(path), "%s/%s.bin", cap_dir, kFnNames[id]);
      if (n <= 0 || (size_t)n >= sizeof(path)) {
        fail_closed(98, "capture path truncated", kFnNames[id]);
      }
      g_cap_files[id] = fopen(path, "wb");
      if (!g_cap_files[id]) {
        fail_closed(98, "failed to open capture file for writing", path);
      }
    }
  }
  _mm_setcsr(saved);
}

__attribute__((constructor))
static void on_load(void) {
  init_once();
}

__attribute__((destructor))
static void on_unload(void) {
  g_mxcsr_fini = _mm_getcsr();
  if (g_mxcsr_fini != g_mxcsr_init) g_mxcsr_changed = 1;
  for (int i = 0; i < FN_COUNT; ++i) {
    if (g_cap_files[i]) {
      if (fflush(g_cap_files[i]) != 0 || fclose(g_cap_files[i]) != 0) {
        ++g_write_errors;
        fail_closed(98, "failed to flush/close capture file", kFnNames[i]);
      }
      g_cap_files[i] = NULL;
    }
  }
  const char *out_path = getenv("SWG_INTERPOSE_OUT");
  if (!out_path || !out_path[0]) return;
  uint64_t total_calls = 0;
  for (uint32_t i = 0; i < TABLE_CAP; ++i) {
    if (g_table[i].used) total_calls += g_table[i].count;
  }
  if (total_calls == 0) return;
  FILE *f = fopen(out_path, "w");
  if (!f) {
    fail_closed(98, "failed to open TSV output", out_path);
  }
  if (fprintf(f, "# mxcsr_init=0x%08x mxcsr_fini=0x%08x mxcsr_changed=%d exe_base=0x%lx overflow=%llu write_errors=%llu\n",
              g_mxcsr_init, g_mxcsr_fini, g_mxcsr_changed,
              (unsigned long)g_exe_base, (unsigned long long)g_overflow,
              (unsigned long long)g_write_errors) < 0) {
    fail_closed(98, "failed to write TSV header", out_path);
  }
  if (fprintf(f, "func\tversion\texe_offset\tcaller_sym\tcaller_off\tcount\tn_nan\tn_inf\tn_subnorm\tn_negzero\tmin_x\tmax_x\tmin_y\tmax_y\tcap_written\tcap_rare\n") < 0) {
    fail_closed(98, "failed to write TSV column header", out_path);
  }
  for (uint32_t i = 0; i < TABLE_CAP; ++i) {
    if (!g_table[i].used) continue;
    SiteEntry *e = &g_table[i];
    uintptr_t off = 0;
    if (e->ret_addr >= g_exe_base && e->ret_addr < g_exe_end) {
      off = e->ret_addr - g_exe_base;
    }
    Dl_info info;
    const char *sname = "?";
    uintptr_t soff = 0;
    if (dladdr((void *)e->ret_addr, &info)) {
      if (info.dli_sname) {
        sname = info.dli_sname;
        soff = e->ret_addr - (uintptr_t)info.dli_saddr;
      } else if (info.dli_fname) {
        sname = info.dli_fname;
        soff = e->ret_addr - (uintptr_t)info.dli_fbase;
      }
    }
    if (fprintf(f, "%s\t%s\t0x%lx\t%s\t0x%lx\t%llu\t%llu\t%llu\t%llu\t%llu\t%.9g\t%.9g\t%.9g\t%.9g\t%llu\t%llu\n",
                kFnNames[e->fn_id], kFnVers[e->fn_id],
                (unsigned long)off, sname, (unsigned long)soff,
                (unsigned long long)e->count,
                (unsigned long long)e->n_nan, (unsigned long long)e->n_inf,
                (unsigned long long)e->n_subnorm, (unsigned long long)e->n_negzero,
                e->min_x, e->max_x, e->min_y, e->max_y,
                (unsigned long long)e->cap_written,
                (unsigned long long)e->cap_rare_written) < 0) {
      fail_closed(98, "failed to write TSV row", out_path);
    }
  }
  if (fflush(f) != 0 || fclose(f) != 0) {
    fail_closed(98, "failed to flush/close TSV output", out_path);
  }
}

static inline SiteEntry *lookup_site(uint32_t fn_id, uintptr_t ra) {
  uint64_t h = ((uint64_t)ra * 11400714819323198485ULL) ^ ((uint64_t)fn_id * 0x9e3779b97f4a7c15ULL);
  uint32_t idx = (uint32_t)(h >> 50) & TABLE_MASK;
  for (uint32_t probe = 0; probe < TABLE_CAP; ++probe) {
    SiteEntry *e = &g_table[(idx + probe) & TABLE_MASK];
    if (!e->used) {
      e->used = 1;
      e->fn_id = fn_id;
      e->ret_addr = ra;
      e->min_x = INFINITY;
      e->max_x = -INFINITY;
      e->min_y = INFINITY;
      e->max_y = -INFINITY;
      return e;
    }
    if (e->fn_id == fn_id && e->ret_addr == ra) return e;
  }
  ++g_overflow;
  return NULL;
}

static inline int should_capture_site(SiteEntry *e, int is_rare, int *out_as_rare) {
  *out_as_rare = 0;
  if (!e) return 0;
  uint64_t seen = e->cap_seen++;
  if (is_rare && e->cap_rare_written < g_rare_max) {
    *out_as_rare = 1;
    return 1;
  }
  if (e->cap_written < g_site_max) {
    if (seen < g_site_warm || ((seen - g_site_warm) % g_site_stride) == 0) {
      return 1;
    }
  }
  return 0;
}

static inline void write_rec(FILE *fp, const void *rec, size_t sz, uint32_t fn_id) {
  if (fwrite(rec, sz, 1, fp) != 1) {
    ++g_write_errors;
    fail_closed(98, "fwrite failed during argument capture", kFnNames[fn_id]);
  }
}

static inline void record_f32_1(uint32_t fn_id, uintptr_t ra, float x, float r) {
  SiteEntry *e = lookup_site(fn_id, ra);
  int is_rare = 0;
  if (e) {
    ++e->count;
    int c = fpclassify(x);
    if (c == FP_NAN) { ++e->n_nan; is_rare = 1; }
    else if (c == FP_INFINITE) { ++e->n_inf; is_rare = 1; }
    else {
      if (c == FP_SUBNORMAL) { ++e->n_subnorm; is_rare = 1; }
      if (x == 0.0f) {
        if (signbit(x)) ++e->n_negzero;
        is_rare = 1;
      }
      if (fn_id == FN_LOGF && x < 0.0f) is_rare = 1;
      if ((double)x < e->min_x) e->min_x = (double)x;
      if ((double)x > e->max_x) e->max_x = (double)x;
    }
  }
  if (g_cap_enabled && g_cap_files[fn_id]) {
    int as_rare = 0;
    if (should_capture_site(e, is_rare, &as_rare)) {
      ArgRecF32 rec;
      rec.site_off = (ra >= g_exe_base && ra < g_exe_end) ? (uint32_t)(ra - g_exe_base) : 0u;
      memcpy(&rec.a_bits, &x, 4);
      rec.b_bits = 0;
      memcpy(&rec.r_bits, &r, 4);
      write_rec(g_cap_files[fn_id], &rec, sizeof(rec), fn_id);
      if (as_rare) ++e->cap_rare_written;
      else ++e->cap_written;
    }
  }
}

static inline void record_f32_2(uint32_t fn_id, uintptr_t ra, float x, float y, float r) {
  SiteEntry *e = lookup_site(fn_id, ra);
  int is_rare = 0;
  if (e) {
    ++e->count;
    int cx = fpclassify(x), cy = fpclassify(y);
    if (cx == FP_NAN || cy == FP_NAN) { ++e->n_nan; is_rare = 1; }
    else if (cx == FP_INFINITE || cy == FP_INFINITE) { ++e->n_inf; is_rare = 1; }
    else {
      if (cx == FP_SUBNORMAL || cy == FP_SUBNORMAL) { ++e->n_subnorm; is_rare = 1; }
      if ((x == 0.0f && signbit(x)) || (y == 0.0f && signbit(y))) { ++e->n_negzero; is_rare = 1; }
      if (x == 0.0f || y == 0.0f) is_rare = 1;
      if (fn_id == FN_POWF && x < 0.0f) is_rare = 1;
      if ((double)x < e->min_x) e->min_x = (double)x;
      if ((double)x > e->max_x) e->max_x = (double)x;
      if ((double)y < e->min_y) e->min_y = (double)y;
      if ((double)y > e->max_y) e->max_y = (double)y;
    }
  }
  if (g_cap_enabled && g_cap_files[fn_id]) {
    int as_rare = 0;
    if (should_capture_site(e, is_rare, &as_rare)) {
      ArgRecF32 rec;
      rec.site_off = (ra >= g_exe_base && ra < g_exe_end) ? (uint32_t)(ra - g_exe_base) : 0u;
      memcpy(&rec.a_bits, &x, 4);
      memcpy(&rec.b_bits, &y, 4);
      memcpy(&rec.r_bits, &r, 4);
      write_rec(g_cap_files[fn_id], &rec, sizeof(rec), fn_id);
      if (as_rare) ++e->cap_rare_written;
      else ++e->cap_written;
    }
  }
}

static inline void record_f64_1(uint32_t fn_id, uintptr_t ra, double x, double r) {
  SiteEntry *e = lookup_site(fn_id, ra);
  int is_rare = 0;
  if (e) {
    ++e->count;
    int c = fpclassify(x);
    if (c == FP_NAN) { ++e->n_nan; is_rare = 1; }
    else if (c == FP_INFINITE) { ++e->n_inf; is_rare = 1; }
    else {
      if (c == FP_SUBNORMAL) { ++e->n_subnorm; is_rare = 1; }
      if (x == 0.0 && signbit(x)) { ++e->n_negzero; is_rare = 1; }
      if (x < e->min_x) e->min_x = x;
      if (x > e->max_x) e->max_x = x;
    }
  }
  if (g_cap_enabled && g_cap_files[fn_id]) {
    int as_rare = 0;
    if (should_capture_site(e, is_rare, &as_rare)) {
      ArgRecF64 rec;
      rec.site_off = (ra >= g_exe_base && ra < g_exe_end) ? (uint32_t)(ra - g_exe_base) : 0u;
      rec.pad = 0;
      memcpy(&rec.a_bits, &x, 8);
      rec.b_bits = 0;
      memcpy(&rec.r_bits, &r, 8);
      write_rec(g_cap_files[fn_id], &rec, sizeof(rec), fn_id);
      if (as_rare) ++e->cap_rare_written;
      else ++e->cap_written;
    }
  }
}

static inline void record_f64_2(uint32_t fn_id, uintptr_t ra, double x, double y, double r) {
  SiteEntry *e = lookup_site(fn_id, ra);
  int is_rare = 0;
  if (e) {
    ++e->count;
    int cx = fpclassify(x), cy = fpclassify(y);
    if (cx == FP_NAN || cy == FP_NAN) { ++e->n_nan; is_rare = 1; }
    else if (cx == FP_INFINITE || cy == FP_INFINITE) { ++e->n_inf; is_rare = 1; }
    else {
      if (cx == FP_SUBNORMAL || cy == FP_SUBNORMAL) { ++e->n_subnorm; is_rare = 1; }
      if ((x == 0.0 && signbit(x)) || (y == 0.0 && signbit(y))) { ++e->n_negzero; is_rare = 1; }
      if (x < e->min_x) e->min_x = x;
      if (x > e->max_x) e->max_x = x;
      if (y < e->min_y) e->min_y = y;
      if (y > e->max_y) e->max_y = y;
    }
  }
  if (g_cap_enabled && g_cap_files[fn_id]) {
    int as_rare = 0;
    if (should_capture_site(e, is_rare, &as_rare)) {
      ArgRecF64 rec;
      rec.site_off = (ra >= g_exe_base && ra < g_exe_end) ? (uint32_t)(ra - g_exe_base) : 0u;
      rec.pad = 0;
      memcpy(&rec.a_bits, &x, 8);
      memcpy(&rec.b_bits, &y, 8);
      memcpy(&rec.r_bits, &r, 8);
      write_rec(g_cap_files[fn_id], &rec, sizeof(rec), fn_id);
      if (as_rare) ++e->cap_rare_written;
      else ++e->cap_written;
    }
  }
}

#define WRAP_F32_1(NAME, ID) \
  float NAME(float x) { \
    if (!g_inited) init_once(); \
    uintptr_t ra = (uintptr_t)__builtin_return_address(0); \
    float (*fn)(float) = (float (*)(float))resolve_strict(ID); \
    float r = fn(x); \
    uint32_t saved_mxcsr = _mm_getcsr(); \
    record_f32_1(ID, ra, x, r); \
    _mm_setcsr(saved_mxcsr); \
    return r; \
  }

#define WRAP_F32_2(NAME, ID) \
  float NAME(float x, float y) { \
    if (!g_inited) init_once(); \
    uintptr_t ra = (uintptr_t)__builtin_return_address(0); \
    float (*fn)(float, float) = (float (*)(float, float))resolve_strict(ID); \
    float r = fn(x, y); \
    uint32_t saved_mxcsr = _mm_getcsr(); \
    record_f32_2(ID, ra, x, y, r); \
    _mm_setcsr(saved_mxcsr); \
    return r; \
  }

#define WRAP_F64_1(NAME, ID) \
  double NAME(double x) { \
    if (!g_inited) init_once(); \
    uintptr_t ra = (uintptr_t)__builtin_return_address(0); \
    double (*fn)(double) = (double (*)(double))resolve_strict(ID); \
    double r = fn(x); \
    uint32_t saved_mxcsr = _mm_getcsr(); \
    record_f64_1(ID, ra, x, r); \
    _mm_setcsr(saved_mxcsr); \
    return r; \
  }

#define WRAP_F64_2(NAME, ID) \
  double NAME(double x, double y) { \
    if (!g_inited) init_once(); \
    uintptr_t ra = (uintptr_t)__builtin_return_address(0); \
    double (*fn)(double, double) = (double (*)(double, double))resolve_strict(ID); \
    double r = fn(x, y); \
    uint32_t saved_mxcsr = _mm_getcsr(); \
    record_f64_2(ID, ra, x, y, r); \
    _mm_setcsr(saved_mxcsr); \
    return r; \
  }

WRAP_F32_1(acosf, FN_ACOSF)
WRAP_F32_1(asinf, FN_ASINF)
WRAP_F64_2(atan2, FN_ATAN2)
WRAP_F32_2(atan2f, FN_ATAN2F)
WRAP_F32_1(atanf, FN_ATANF)
WRAP_F64_1(cos, FN_COS)
WRAP_F32_1(cosf, FN_COSF)
WRAP_F32_1(coshf, FN_COSHF)
WRAP_F32_1(expf, FN_EXPF)
WRAP_F32_1(log10f, FN_LOG10F)
WRAP_F64_1(log, FN_LOG)
WRAP_F32_1(logf, FN_LOGF)
WRAP_F64_2(pow, FN_POW)
WRAP_F32_2(powf, FN_POWF)
WRAP_F64_1(sin, FN_SIN)
WRAP_F32_1(sinf, FN_SINF)
WRAP_F32_1(sinhf, FN_SINHF)
WRAP_F32_1(tanf, FN_TANF)
WRAP_F32_1(tanhf, FN_TANHF)

double cabs(double complex z) {
  if (!g_inited) init_once();
  uintptr_t ra = (uintptr_t)__builtin_return_address(0);
  double (*fn)(double complex) = (double (*)(double complex))resolve_strict(FN_CABS);
  double r = fn(z);
  uint32_t saved_mxcsr = _mm_getcsr();
  record_f64_2(FN_CABS, ra, creal(z), cimag(z), r);
  _mm_setcsr(saved_mxcsr);
  return r;
}

long lround(double x) {
  if (!g_inited) init_once();
  uintptr_t ra = (uintptr_t)__builtin_return_address(0);
  long (*fn)(double) = (long (*)(double))resolve_strict(FN_LROUND);
  long r = fn(x);
  uint32_t saved_mxcsr = _mm_getcsr();
  record_f64_1(FN_LROUND, ra, x, (double)r);
  _mm_setcsr(saved_mxcsr);
  return r;
}

long lroundf(float x) {
  if (!g_inited) init_once();
  uintptr_t ra = (uintptr_t)__builtin_return_address(0);
  long (*fn)(float) = (long (*)(float))resolve_strict(FN_LROUNDF);
  long r = fn(x);
  uint32_t saved_mxcsr = _mm_getcsr();
  record_f32_1(FN_LROUNDF, ra, x, (float)r);
  _mm_setcsr(saved_mxcsr);
  return r;
}

void sincos(double x, double *s, double *c) {
  if (!g_inited) init_once();
  uintptr_t ra = (uintptr_t)__builtin_return_address(0);
  void (*fn)(double, double *, double *) = (void (*)(double, double *, double *))resolve_strict(FN_SINCOS);
  fn(x, s, c);
  uint32_t saved_mxcsr = _mm_getcsr();
  record_f64_1(FN_SINCOS, ra, x, *s);
  _mm_setcsr(saved_mxcsr);
}

void sincosf(float x, float *s, float *c) {
  if (!g_inited) init_once();
  uintptr_t ra = (uintptr_t)__builtin_return_address(0);
  void (*fn)(float, float *, float *) = (void (*)(float, float *, float *))resolve_strict(FN_SINCOSF);
  fn(x, s, c);
  uint32_t saved_mxcsr = _mm_getcsr();
  record_f32_1(FN_SINCOSF, ra, x, *s);
  _mm_setcsr(saved_mxcsr);
}

float __powisf2(float x, int n) {
  if (!g_inited) init_once();
  uintptr_t ra = (uintptr_t)__builtin_return_address(0);
  float (*fn)(float, int) = (float (*)(float, int))resolve_strict(FN_POWISF2);
  float r = fn(x, n);
  uint32_t saved_mxcsr = _mm_getcsr();
  SiteEntry *e = lookup_site(FN_POWISF2, ra);
  if (e) {
    ++e->count;
    if ((double)x < e->min_x) e->min_x = (double)x;
    if ((double)x > e->max_x) e->max_x = (double)x;
    if ((double)n < e->min_y) e->min_y = (double)n;
    if ((double)n > e->max_y) e->max_y = (double)n;
  }
  if (g_cap_enabled && g_cap_files[FN_POWISF2]) {
    int as_rare = 0;
    if (should_capture_site(e, 0, &as_rare)) {
      ArgRecF32 rec;
      rec.site_off = (ra >= g_exe_base && ra < g_exe_end) ? (uint32_t)(ra - g_exe_base) : 0u;
      memcpy(&rec.a_bits, &x, 4);
      rec.b_bits = (uint32_t)n;
      memcpy(&rec.r_bits, &r, 4);
      write_rec(g_cap_files[FN_POWISF2], &rec, sizeof(rec), FN_POWISF2);
      ++e->cap_written;
    }
  }
  _mm_setcsr(saved_mxcsr);
  return r;
}

double __powidf2(double x, int n) {
  if (!g_inited) init_once();
  uintptr_t ra = (uintptr_t)__builtin_return_address(0);
  double (*fn)(double, int) = (double (*)(double, int))resolve_strict(FN_POWIDF2);
  double r = fn(x, n);
  uint32_t saved_mxcsr = _mm_getcsr();
  SiteEntry *e = lookup_site(FN_POWIDF2, ra);
  if (e) {
    ++e->count;
    if (x < e->min_x) e->min_x = x;
    if (x > e->max_x) e->max_x = x;
    if ((double)n < e->min_y) e->min_y = (double)n;
    if ((double)n > e->max_y) e->max_y = (double)n;
  }
  _mm_setcsr(saved_mxcsr);
  return r;
}

int32_t _gfortran_pow_i4_i4(int32_t x, int32_t n) {
  if (!g_inited) init_once();
  uintptr_t ra = (uintptr_t)__builtin_return_address(0);
  int32_t (*fn)(int32_t, int32_t) = (int32_t (*)(int32_t, int32_t))resolve_strict(FN_GFORTRAN_POW_I4_I4);
  int32_t r = fn(x, n);
  uint32_t saved_mxcsr = _mm_getcsr();
  SiteEntry *e = lookup_site(FN_GFORTRAN_POW_I4_I4, ra);
  if (e) {
    ++e->count;
    if ((double)x < e->min_x) e->min_x = (double)x;
    if ((double)x > e->max_x) e->max_x = (double)x;
    if ((double)n < e->min_y) e->min_y = (double)n;
    if ((double)n > e->max_y) e->max_y = (double)n;
  }
  _mm_setcsr(saved_mxcsr);
  return r;
}
