// swg_audit_rt.c -- access-audit runtime of the SWAN_GPU `audit` oracle variant (design 4.1 enabling rule (a)).
//
// The audit variant is the instrumented oracle (oracle/patches) compiled with `-fsanitize=thread`, but linked
// against THIS file instead of libtsan.  The compiler then calls __tsan_read*/__tsan_write* with the resolved
// address of every memory access that survives optimisation (module data, dummy arguments, aliased slices,
// heap, escaped stack).  Nothing here changes a value the oracle computes: the hooks only read their
// address argument; the proof is that the audit executable reproduces the serial outputs byte for byte
// (tests/oracle/parity/*.audit.json).
//
// Model.  The run is cut into SEGMENTS: every point task (one SWOMPU call / one mesh vertex) is a segment,
// and the code between tasks ("master": pre-/post-sweep operators, loop control) is a segment too.  Per
// 4 bytes of memory a shadow record holds
//     w = id of the segment that last wrote the word   (0 = not written since the solve began = frozen
//         input; -1 = fresh heap word never written)
//     r = id of the task that read the CURRENT version and has the highest schedule level among the
//         readers of this sweep (0 = none)
// so for every access the producer of the version read / overwritten is known, and for every overwrite the
// reader that a level schedule could most easily run too late.  Per segment the accesses are aggregated to
//     (kind, location granule, other segment [, code address]) -> element range, direction mask, count
// kind 0 = READ  of a version produced by <other>            (read-after-write dependency  other -> this)
//      1 = WRITE over a version produced by <other>          (write-after-write            other -> this)
//      2 = WRITE over a version READ by task <other> in this sweep (write-after-read       other -> this)
// and appended to swg_audit.acc.  tools/audit/conflicts.py classifies every row.
//
// Kind 2 is complete for hazards, not for all pairs: of the readers of one version only the one with the
// highest level (anti-diagonal index of the sweep; serial rank on meshes) is kept, which is exactly the
// reader that decides whether "every reader runs before the overwriting task" holds in a level schedule.
//
// What is recorded:
//   registered arrays (AC2, COMPDA, KGRPNT; SWGAUR)  every read and write, granule = point / element
//   static data (.data/.bss: module + SAVE variables)   writes; reads whose producer is another segment
//   heap blocks (work arrays, allocatable module data) writes; reads whose producer is another segment
//   caller stack frames (solver locals passed down)    the same, always with the code address
//   task stack frames                                  only reads of a word the task has not written itself
//                                                      (stale / uninitialised local), keyed by code address;
//                                                      producer field: 1 = left by an earlier segment,
//                                                      0 = never written by traced code since the solve began
// Reads of frozen inputs (producer 0) outside the registered arrays are only counted (summary).
//
// Limits (docs/ORACLE_QUIRKS.md "audit method"): accesses made inside libgfortran/libm are not instrumented
// by the compiler; memcpy/memmove/memset are interposed here and recorded as ranges.  Scalars the optimiser
// keeps in registers produce no access (they are private by construction), so an undefined local that never
// has its address taken is NOT found here.  Shadow granularity is 4 bytes.  The build needs -fno-tree-pta:
// with points-to analysis gfortran proves that locals passed to Fortran procedures do not escape and the
// compiler then leaves the owner routine's own accesses to them without hooks.
//
// Environment: SWG_AUDIT=1 enables; SWG_AUDIT_ITERS=lo:hi iterations recorded (default 1:3; tracking of
// producers always starts at the solve start); SWG_AUDIT_PC=1 adds the code address to every record;
// SWG_AUDIT_DIR output directory (default .).
#define _GNU_SOURCE
#include <link.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

extern void *__libc_malloc(size_t);
extern void *__libc_calloc(size_t, size_t);
extern void *__libc_realloc(void *, size_t);
extern void *__libc_memalign(size_t, size_t);
extern void __libc_free(void *);
extern char __data_start, _end, __executable_start, etext;
extern void *__libc_stack_end;

// SWAN module variables read (never written) by the runtime
extern int __swcomm3_MOD_mdc, __swcomm3_MOD_msc, __swcomm3_MOD_mxc, __swcomm3_MOD_myc, __swcomm3_MOD_mcgrd,
    __swcomm3_MOD_mcmvar, __swcomm2_MOD_optg, __swcomm4_MOD_kreptx, __swcomm4_MOD_propsc, __swcomm3_MOD_oned,
    __swcomm3_MOD_iwind, __swcomm3_MOD_iwcap, __swcomm3_MOD_iquad, __swcomm3_MOD_isurf;
#define JLIST \
    J(jdp1) J(jdp2) J(jdp3) J(jvx1) J(jvx2) J(jvx3) J(jvy1) J(jvy2) J(jvy3) J(jwx2) J(jwx3) J(jwy2) J(jwy3) \
    J(jwlv1) J(jwlv2) J(jwlv3) J(jfrc2) J(jfrc3) J(jubot) J(justar) J(jzel) J(jtauw) J(jcdrag) J(jhs) J(jhsibc) \
    J(jqb) J(jsetup) J(jdpsav) J(jstp) J(jdhs) J(jdtm) J(jursel) J(jbiph) J(jbotlv) J(jgamma) J(jpbot) \
    J(jdiss) J(jleak) J(jdsxb) J(jdsxs) J(jdsxw) J(jdsxm) J(jdsxv) J(jdsxt) J(jdsxl) J(jdsxi) \
    J(jgenr) J(jgsxw) J(jreds) J(jrsxq) J(jrsxt) J(jrsxb) J(jrsxc) J(jtran) J(jtsxg) J(jtsxt) J(jtsxs) J(jrads) \
    J(jastd2) J(jastd3) J(jnpla2) J(jnpla3) J(jturb2) J(jturb3) J(jmudl1) J(jmudl2) J(jmudl3) \
    J(jaice2) J(jaice3) J(jhice2) J(jhice3) J(jhss2) J(jhss3) J(jtss2) J(jtss3) J(jdss2) J(jdss3)
#define J(n) extern int __swcomm3_MOD_##n;
JLIST
#undef J

#define NOINL __attribute__((noinline))
#define HOT __attribute__((hot))

// ------------------------------------------------------------------ state
static int enabled;          // SWG_AUDIT=1
static int track;            // producers are tracked (solve start .. end of last recorded iteration)
static int rec;              // accesses are recorded (iteration in [it_lo, it_hi])
static int want_pc;
static int it_lo = 1, it_hi = 3;
static int32_t seg;          // current segment id (0 before the solve)
static int32_t sweep_seg0;   // first segment of the current sweep
static int32_t cur_level;    // schedule level of the running task
static int32_t *lvl;         // level of every segment (INT32_MIN for master segments)
static size_t caplvl;
static int in_task;
static uintptr_t task_sp;    // stack below this address belongs to the running task
static int cur[8];           // isolve, it, iter, sweep, ix, iy, rank
static FILE *f_acc, *f_seg, *f_heap, *f_reg, *f_meta, *f_iter;
static char outdir[900] = ".";
static uint64_t n_frozen_reads[8], n_self_reads, n_rec_reads, n_rec_writes, n_rec_war, n_flush, n_ent;

// ------------------------------------------------------------------ shadow: one record per 4-byte word
struct sh { int32_t w, r; };
#define CH_BITS 22
#define DIR_SIZE (1ull << (47 - CH_BITS))
static struct sh **dir;
static inline struct sh *shadow(uintptr_t a) {
    uintptr_t c = a >> CH_BITS;
    if (__builtin_expect(c >= DIR_SIZE, 0)) c = DIR_SIZE - 1;
    struct sh *p = dir[c];
    if (__builtin_expect(!p, 0)) {
        p = mmap(0, (size_t)(1u << (CH_BITS - 2)) * sizeof(struct sh), PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) _exit(98);
        dir[c] = p;
    }
    return p + ((a & ((1u << CH_BITS) - 1)) >> 2);
}

// ------------------------------------------------------------------ registered arrays
#define MAXREG 16
struct region { uintptr_t lo, hi; int elsz, gsize, n1, n2, nsub; char name[32]; };
static struct region regs[MAXREG];
static int nreg;

// ------------------------------------------------------------------ heap blocks (sorted by base)
struct block { uintptr_t lo, hi; int64_t id; uintptr_t pc; };
static struct block *blk;
static size_t nblk, capblk;
static int64_t next_blk_id = 1;
static int in_alloc;

static size_t blk_find(uintptr_t a) {           // first block with lo > a
    size_t l = 0, r = nblk;
    while (l < r) { size_t m = (l + r) / 2; if (blk[m].lo <= a) l = m + 1; else r = m; }
    return l;
}
static void blk_add(void *p, size_t n, void *pc, int32_t fresh) {
    if (!p || in_alloc) return;
    in_alloc = 1;
    if (nblk == capblk) {
        size_t nc = capblk ? capblk * 2 : 4096;
        struct block *nb = __libc_malloc(nc * sizeof *nb);
        if (blk) { for (size_t i = 0; i < nblk; i++) nb[i] = blk[i]; __libc_free(blk); }
        blk = nb; capblk = nc;
    }
    uintptr_t a = (uintptr_t)p;
    size_t i = blk_find(a);
    for (size_t j = nblk; j > i; j--) blk[j] = blk[j - 1];
    blk[i].lo = a; blk[i].hi = a + (n ? n : 1); blk[i].id = next_blk_id++; blk[i].pc = (uintptr_t)pc;
    nblk++;
    if (f_heap) fprintf(f_heap, "%lld %#lx %zu %#lx %d\n", (long long)blk[i].id, (unsigned long)a, n,
                        (unsigned long)(uintptr_t)pc, seg);
    if (track && dir) {                         // new block: no version yet (calloc: defined zeros)
        uintptr_t w0 = a & ~(uintptr_t)3, w1 = (a + n + 3) & ~(uintptr_t)3;
        for (uintptr_t w = w0; w < w1; w += 4) { struct sh *s = shadow(w); s->w = fresh; s->r = 0; }
    }
    in_alloc = 0;
}
static void blk_del(void *p) {
    if (!p || in_alloc) return;
    uintptr_t a = (uintptr_t)p;
    size_t i = blk_find(a);
    if (i == 0 || blk[i - 1].lo != a) return;
    for (size_t j = i - 1; j + 1 < nblk; j++) blk[j] = blk[j + 1];
    nblk--;
}
void *malloc(size_t n) { void *p = __libc_malloc(n); blk_add(p, n, __builtin_return_address(0), -1); return p; }
void *calloc(size_t a, size_t b) { void *p = __libc_calloc(a, b); blk_add(p, a * b, __builtin_return_address(0), 0); return p; }
void *realloc(void *q, size_t n) {
    blk_del(q);
    void *p = __libc_realloc(q, n);
    blk_add(p, n, __builtin_return_address(0), -1);
    return p;
}
void *memalign(size_t al, size_t n) { void *p = __libc_memalign(al, n); blk_add(p, n, __builtin_return_address(0), -1); return p; }
void *aligned_alloc(size_t al, size_t n) { void *p = __libc_memalign(al, n); blk_add(p, n, __builtin_return_address(0), -1); return p; }
int posix_memalign(void **out, size_t al, size_t n) {
    void *p = __libc_memalign(al, n);
    if (!p) return 12;
    blk_add(p, n, __builtin_return_address(0), -1);
    *out = p;
    return 0;
}
void free(void *p) { blk_del(p); __libc_free(p); }

// ------------------------------------------------------------------ per-segment aggregation
enum { CLS_REG = 1, CLS_STATIC = 2, CLS_HEAP = 3, CLS_CALLER = 4, CLS_TASKSTACK = 5, CLS_OTHER = 6 };
// mask: for registered arrays whose granule holds a spectrum, the set of DIRECTION indices touched
// (bit = direction-1 if MDC <= 64, else folded to 64 buckets), united over frequencies; 1 for scalars.
struct ent { int32_t seg, prod; uint8_t rw, cls; uint16_t region; int32_t lo, hi; uint32_t count; int64_t gran; int64_t pc; uint64_t mask; };
_Static_assert(sizeof(struct ent) == 48, "entry layout");
#define HBITS 15
#define HSIZE (1u << HBITS)
static struct ent tab[HSIZE];
static uint32_t used[HSIZE], nused;

static NOINL void flush(void) {
    if (!nused) return;
    for (uint32_t i = 0; i < nused; i++) {
        struct ent *e = &tab[used[i]];
        if (f_acc) fwrite(e, sizeof *e, 1, f_acc);
        e->count = 0;
    }
    n_ent += nused;
    nused = 0;
    n_flush++;
}

static inline void put(int rw, int cls, int region, int64_t gran, int32_t off, int32_t prod, int64_t pc, uint64_t mask) {
    uint64_t h = (uint64_t)gran * 0x9E3779B97F4A7C15ull ^ ((uint64_t)(uint32_t)prod << 20) ^ ((uint64_t)pc * 0xC2B2AE3D27D4EB4Full)
                 ^ ((uint64_t)(rw | (cls << 2) | (region << 6)) << 50);
    uint32_t i = (uint32_t)(h >> (64 - HBITS));
    for (;;) {
        struct ent *e = &tab[i];
        if (e->count == 0) {
            if (__builtin_expect(nused >= HSIZE * 3 / 4, 0)) { flush(); e = &tab[i]; }
            e->seg = seg; e->prod = prod; e->rw = (uint8_t)rw; e->cls = (uint8_t)cls; e->region = (uint16_t)region;
            e->lo = e->hi = off; e->count = 1; e->gran = gran; e->pc = pc; e->mask = mask;
            used[nused++] = i;
            return;
        }
        if (e->gran == gran && e->prod == prod && e->rw == rw && e->cls == cls && e->region == region && e->pc == pc) {
            if (off < e->lo) e->lo = off;
            if (off > e->hi) e->hi = off;
            e->count++;
            e->mask |= mask;
            return;
        }
        i = (i + 1) & (HSIZE - 1);
    }
}

// classify one word and record it; rw: 0 read, 1 write over version of `prod`, 2 write over a version read by `prod`
static NOINL void record(uintptr_t w, int rw, int32_t prod, void *pcv) {
    int64_t pc = want_pc ? (int64_t)(uintptr_t)pcv : 0;
    for (int r = 0; r < nreg; r++) {
        if (w >= regs[r].lo && w < regs[r].hi) {
            uintptr_t el = (w - regs[r].lo) / (uintptr_t)regs[r].elsz;
            uint32_t off = (uint32_t)(el % (uintptr_t)regs[r].gsize);
            uint64_t mask = 1;
            if (regs[r].nsub > 0) {
                uint32_t d = off % (uint32_t)regs[r].nsub;
                mask = 1ull << (regs[r].nsub <= 64 ? d : d * 64u / (uint32_t)regs[r].nsub);
            }
            put(rw, CLS_REG, r, (int64_t)(el / (uintptr_t)regs[r].gsize), (int32_t)off, prod, pc, mask);
            if (rw == 0) n_rec_reads++; else if (rw == 1) n_rec_writes++; else n_rec_war++;
            return;
        }
    }
    uintptr_t sp = (uintptr_t)__builtin_frame_address(0);
    int cls;
    if (w >= sp && w < (uintptr_t)__libc_stack_end) {
        cls = (in_task && w < task_sp) ? CLS_TASKSTACK : CLS_CALLER;
    } else if (w >= (uintptr_t)&__data_start && w < (uintptr_t)&_end) {
        cls = CLS_STATIC;
    } else {
        cls = CLS_OTHER;
    }
    if (cls == CLS_TASKSTACK) {
        // task-local frames: only a READ of a word that this task has not written is of interest: the value
        // was left by an earlier segment (stale) or was never written by traced code (prod 0: undefined)
        if (rw) return;
        put(0, cls, 0, (int64_t)(uintptr_t)pcv, 0, prod > 0 ? 1 : 0, 0, 0);
        n_rec_reads++;
        return;
    }
    if (!rw && prod == 0) { n_frozen_reads[cls]++; return; }       // frozen input
    if (rw == 0) n_rec_reads++; else if (rw == 1) n_rec_writes++; else n_rec_war++;
    if (cls == CLS_OTHER) {
        size_t i = blk_find(w);
        if (i > 0 && w < blk[i - 1].hi) {
            put(rw, CLS_HEAP, 0, blk[i - 1].id, (int32_t)((w - blk[i - 1].lo) >> 2), prod, pc, 0);
            return;
        }
    }
    if (cls == CLS_CALLER) pc = (int64_t)(uintptr_t)pcv;           // the only name a stack word has
    put(rw, cls, 0, (int64_t)w, 0, prod, pc, 0);
}

static inline HOT void rd(uintptr_t a, size_t n, void *pc) {
    uintptr_t w0 = a & ~(uintptr_t)3, w1 = a + n;
    for (uintptr_t w = w0; w < w1; w += 4) {
        struct sh *s = shadow(w);
        int32_t p = s->w;
        if (p == seg) { n_self_reads++; continue; }
        if (in_task) {                          // keep the highest-level reader of this version in this sweep
            int32_t r = s->r;
            if (r < sweep_seg0 || lvl[r] < cur_level) s->r = seg;
        }
        if (rec) record(w, 0, p, pc);
    }
}
static inline HOT void wr(uintptr_t a, size_t n, void *pc) {
    uintptr_t w0 = a & ~(uintptr_t)3, w1 = a + n;
    for (uintptr_t w = w0; w < w1; w += 4) {
        struct sh *s = shadow(w);
        int32_t p = s->w, r = s->r;
        s->w = seg;
        if (r) {
            s->r = 0;
            if (rec && in_task && r >= sweep_seg0 && r != seg) record(w, 2, r, pc);
        }
        if (rec && p != seg) record(w, 1, p, pc);
    }
}

// ------------------------------------------------------------------ compiler hooks
#define RD(n) void __tsan_read##n(void *a) { if (track) rd((uintptr_t)a, n, __builtin_return_address(0)); } \
              void __tsan_unaligned_read##n(void *a) { if (track) rd((uintptr_t)a, n, __builtin_return_address(0)); }
#define WR(n) void __tsan_write##n(void *a) { if (track) wr((uintptr_t)a, n, __builtin_return_address(0)); } \
              void __tsan_unaligned_write##n(void *a) { if (track) wr((uintptr_t)a, n, __builtin_return_address(0)); } \
              void __tsan_read_write##n(void *a) { if (track) { rd((uintptr_t)a, n, __builtin_return_address(0)); wr((uintptr_t)a, n, __builtin_return_address(0)); } }
RD(1) RD(2) RD(4) RD(8) RD(16)
WR(1) WR(2) WR(4) WR(8) WR(16)
void __tsan_read_range(void *a, size_t n) { if (track) rd((uintptr_t)a, n, __builtin_return_address(0)); }
void __tsan_write_range(void *a, size_t n) { if (track) wr((uintptr_t)a, n, __builtin_return_address(0)); }
void __tsan_func_entry(void *pc) { (void)pc; }
void __tsan_func_exit(void) {}
void __tsan_init(void) {}
void __tsan_vptr_update(void **a, void *b) { (void)a; (void)b; }
void __tsan_vptr_read(void **a) { (void)a; }

// libc memory routines called by the oracle and by libgfortran: record the ranges, then do the work
void *memcpy(void *d, const void *s, size_t n) {
    if (track) { rd((uintptr_t)s, n, __builtin_return_address(0)); wr((uintptr_t)d, n, __builtin_return_address(0)); }
    void *r = d;
    __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) : : "memory");
    return r;
}
void *memmove(void *d, const void *s, size_t n) {
    if (track) { rd((uintptr_t)s, n, __builtin_return_address(0)); wr((uintptr_t)d, n, __builtin_return_address(0)); }
    unsigned char *dd = d;
    const unsigned char *ss = s;
    if (dd <= ss || dd >= ss + n) {
        void *r = d;
        __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) : : "memory");
        return r;
    }
    for (size_t i = n; i > 0; i--) { dd[i - 1] = ss[i - 1]; __asm__ volatile(""); }
    return d;
}
void *memset(void *d, int c, size_t n) {
    if (track) wr((uintptr_t)d, n, __builtin_return_address(0));
    void *r = d;
    __asm__ volatile("rep stosb" : "+D"(d), "+c"(n) : "a"(c) : "memory");
    return r;
}

// ------------------------------------------------------------------ segments
static void new_seg(int kind, int32_t level) {
    flush();
    seg++;
    if ((size_t)seg >= caplvl) {
        size_t nc = caplvl ? caplvl * 2 : (1u << 20);
        int32_t *nl = __libc_malloc(nc * sizeof *nl);
        if (!nl) _exit(98);
        for (size_t i = 0; i < caplvl; i++) nl[i] = lvl[i];
        if (lvl) __libc_free(lvl);
        lvl = nl; caplvl = nc;
        lvl[0] = INT32_MIN;
    }
    lvl[seg] = level;
    if (f_seg) {
        int32_t row[12] = { seg, kind, cur[0], cur[1], cur[2], cur[3], cur[4], cur[5], cur[6], rec, level, 0 };
        fwrite(row, sizeof row, 1, f_seg);
    }
}

static int phdr_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    *(uintptr_t *)data = info->dlpi_addr;
    return 1;                                   // first entry = the executable
}

static FILE *xopen(const char *name, const char *mode) {
    char p[1024];
    snprintf(p, sizeof p, "%s/%s", outdir, name);
    FILE *f = fopen(p, mode);
    if (!f) { fprintf(stderr, "swg_audit: cannot open %s\n", p); _exit(98); }
    return f;
}

static void init_once(void) {
    static int done;
    if (done) return;
    done = 1;
    const char *e = getenv("SWG_AUDIT");
    enabled = e && e[0] == '1';
    if (!enabled) return;
    if ((e = getenv("SWG_AUDIT_DIR")) && *e) snprintf(outdir, sizeof outdir, "%s", e);
    if ((e = getenv("SWG_AUDIT_ITERS")) && *e) {
        if (sscanf(e, "%d:%d", &it_lo, &it_hi) != 2) { fprintf(stderr, "swg_audit: bad SWG_AUDIT_ITERS\n"); _exit(98); }
    }
    want_pc = (e = getenv("SWG_AUDIT_PC")) && e[0] == '1';
    dir = mmap(0, DIR_SIZE * sizeof *dir, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (dir == MAP_FAILED) _exit(98);
    f_acc = xopen("swg_audit.acc", "wb");
    f_seg = xopen("swg_audit.seg", "wb");
    f_reg = xopen("swg_audit.reg", "w");
    f_meta = xopen("swg_audit.meta", "w");
    f_heap = xopen("swg_audit.heap", "w");
    f_iter = xopen("swg_audit.iters", "w");
    setvbuf(f_acc, 0, _IOFBF, 1 << 22);
    uintptr_t bias = 0;
    dl_iterate_phdr(phdr_cb, &bias);
    fprintf(f_meta, "format 2\nentry_bytes %zu\nseg_row_ints 12\nload_bias %#lx\ndata_start %#lx\ndata_end %#lx\n"
            "text_start %#lx\ntext_end %#lx\nstack_end %#lx\niters %d %d\npc %d\n",
            sizeof(struct ent), (unsigned long)bias, (unsigned long)(uintptr_t)&__data_start,
            (unsigned long)(uintptr_t)&_end, (unsigned long)(uintptr_t)&__executable_start,
            (unsigned long)(uintptr_t)&etext, (unsigned long)(uintptr_t)__libc_stack_end, it_lo, it_hi, want_pc);
    fflush(f_meta);
    for (size_t i = 0; i < nblk; i++)           // blocks allocated before the audit files existed
        fprintf(f_heap, "%lld %#lx %zu %#lx 0\n", (long long)blk[i].id, (unsigned long)blk[i].lo,
                (size_t)(blk[i].hi - blk[i].lo), (unsigned long)blk[i].pc);
}

// ---- entry points called from the SWGSP runtime (Fortran external names) ----
void swgaus_(int *nsolve, int *it) {
    init_once();
    if (!enabled) return;
    for (int i = 0; i < 8; i++) cur[i] = 0;
    cur[0] = *nsolve; cur[1] = *it;
    in_task = 0;
    rec = 0;
    new_seg(0, INT32_MIN);
    sweep_seg0 = seg;
    track = 1;
    fprintf(f_meta, "solve %d it %d optg %d mxc %d myc %d mcgrd %d mdc %d msc %d mcmvar %d kreptx %d oned %d\n",
            *nsolve, *it, __swcomm2_MOD_optg, __swcomm3_MOD_mxc, __swcomm3_MOD_myc, __swcomm3_MOD_mcgrd,
            __swcomm3_MOD_mdc, __swcomm3_MOD_msc, __swcomm3_MOD_mcmvar, __swcomm4_MOD_kreptx, __swcomm3_MOD_oned);
    fflush(f_meta);
    if (*nsolve == 1) {                         // COMPDA column table (SWAN's J-indices)
        FILE *f = xopen("swg_audit.cols", "w");
#define J(n) fprintf(f, "%s %d\n", #n, __swcomm3_MOD_##n);
        JLIST
#undef J
        fclose(f);
    }
}
void swgaur_(const char *name, void *a, int *elsz, int *gsize, int *n1, int *n2, size_t len) {
    if (!enabled) return;
    char nm[32];
    size_t l = len < 31 ? len : 31;
    for (size_t i = 0; i < l; i++) nm[i] = name[i];
    while (l > 0 && nm[l - 1] == ' ') l--;
    nm[l] = 0;
    int r;
    for (r = 0; r < nreg; r++) if (!strcmp(regs[r].name, nm)) break;
    if (r == MAXREG) return;
    if (r == nreg) nreg++;
    strcpy(regs[r].name, nm);
    regs[r].lo = (uintptr_t)a;
    regs[r].hi = regs[r].lo + (uintptr_t)*elsz * (uintptr_t)*gsize * (uintptr_t)*n1 * (uintptr_t)*n2;
    regs[r].elsz = *elsz; regs[r].gsize = *gsize; regs[r].n1 = *n1; regs[r].n2 = *n2;
    regs[r].nsub = (*gsize > 1) ? __swcomm3_MOD_mdc : 0;
    fprintf(f_reg, "%d %s %#lx %d %d %d %d %d %d\n", r, nm, (unsigned long)regs[r].lo, *elsz, *gsize, *n1, *n2,
            regs[r].nsub, cur[0]);
    fflush(f_reg);
    if (!strcmp(nm, "KGRPNT")) {                // grid index map (frozen before the solve): point -> (ix,iy)
        FILE *f = xopen("swg_audit.kgrpnt", "wb");
        fwrite(a, (size_t)*elsz, (size_t)*n1 * (size_t)*n2, f);
        fclose(f);
    }
}
void swgaui_(int *iter) {
    if (!enabled) return;
    cur[2] = *iter; cur[3] = cur[4] = cur[5] = cur[6] = 0;
    if (*iter > it_hi) {                        // audit window is over: stop tracking, run at full speed
        if (track) { flush(); fflush(f_acc); fflush(f_seg); }
        track = 0; rec = 0;
        return;
    }
    rec = (*iter >= it_lo);
    new_seg(0, INT32_MIN);
    sweep_seg0 = seg;
    // option state at the START of the iteration (SWAN switches IWIND/IWCAP/IQUAD after this call in iteration 1;
    // the effective first-guess settings are in the PRINT file and in the savepoint record iter.opt)
    fprintf(f_iter, "%d %d iwind %d iwcap %d iquad %d isurf %d propsc %d\n", cur[0], *iter, __swcomm3_MOD_iwind,
            __swcomm3_MOD_iwcap, __swcomm3_MOD_iquad, __swcomm3_MOD_isurf, __swcomm4_MOD_propsc);
    fflush(f_iter);
}
void swgauw_(int *swpdir) {
    if (!enabled || !track) return;
    cur[3] = *swpdir; cur[4] = cur[5] = cur[6] = 0;
    new_seg(0, INT32_MIN);
    sweep_seg0 = seg;
}
void swgaub_(int *ix, int *iy, int *rank) {
    if (!enabled || !track) return;
    cur[4] = *ix; cur[5] = *iy; cur[6] = *rank;
    // schedule level: anti-diagonal index in sweep direction (structured); serial rank on meshes (iy = 0)
    int32_t level;
    if (*iy == 0) level = *rank;
    else {
        int sx = (cur[3] == 1 || cur[3] == 4) ? 1 : -1, sy = (cur[3] == 1 || cur[3] == 2) ? 1 : -1;
        level = sx * *ix + sy * *iy;
    }
    cur_level = level;
    new_seg(1, level);
    // SP of the solver routine at the call of SWGTKB: this function and SWGTKB keep frame pointers
    // (build_variant.sh), so SWGTKB's canonical frame address is its saved-rbp slot + 16.
    void **fp0 = (void **)__builtin_frame_address(0);
    uintptr_t fp1 = (uintptr_t)fp0[0];
    task_sp = fp1 + 16;
    if (task_sp <= (uintptr_t)fp0 || task_sp > (uintptr_t)fp0 + 16384) {
        fprintf(stderr, "swg_audit: cannot locate the caller frame (frame pointers missing?)\n");
        _exit(98);
    }
    if (*rank == 1 && cur[2] == it_lo && cur[3] <= 1) { fprintf(f_meta, "caller_sp %#lx\n", (unsigned long)task_sp); fflush(f_meta); }
    in_task = 1;
}
void swgaue_(void) {
    if (!enabled || !track) return;
    in_task = 0;
    cur[4] = cur[5] = 0;
    new_seg(0, INT32_MIN);
}
void swgaux_(void) {
    if (!enabled) return;
    if (track) flush();
    track = 0; rec = 0;
    cur[2] = cur[3] = 0;
    fflush(f_acc); fflush(f_seg); fflush(f_heap);
    FILE *f = xopen("swg_audit.summary", "w");
    fprintf(f, "segments %d\nentries %llu\nflushes %llu\nrecorded_reads %llu\nrecorded_writes %llu\nrecorded_war %llu\n"
            "self_reads %llu\nfrozen_reads_static %llu\nfrozen_reads_caller %llu\nfrozen_reads_other %llu\nlive_heap_blocks %zu\n",
            seg, (unsigned long long)n_ent, (unsigned long long)n_flush, (unsigned long long)n_rec_reads,
            (unsigned long long)n_rec_writes, (unsigned long long)n_rec_war, (unsigned long long)n_self_reads,
            (unsigned long long)n_frozen_reads[CLS_STATIC], (unsigned long long)n_frozen_reads[CLS_CALLER],
            (unsigned long long)n_frozen_reads[CLS_OTHER], nblk);
    fclose(f);
}
