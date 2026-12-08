// swgsp_reader.h -- single-header C/C++ reader for SWGSP v1 savepoint files of the SWAN_GPU `inst` oracle.
//
// Format authority: oracle/tools/swgsp.ftn90 (header comment).  Python twin: tools/swgio/swgsp.py.
// A file is a sequence of records: a fixed 112-byte little-endian header followed by the payload
// (Fortran order, first index fastest).  The reader is strict: bad magic, unknown version/dtype, a payload
// size that does not match the shape, a sequence gap or a truncated tail are errors, never skipped.
//
//   swgsp_file f;  swgsp_hdr h;
//   if (swgsp_open(&f, path) != SWGSP_OK) ...
//   while ((rc = swgsp_next(&f, &h)) == SWGSP_OK) {            // header of the next record
//       if (wanted(&h)) swgsp_read(&f, &h, buf, bufsize);      // payload (or it is skipped by swgsp_next)
//   }                                                          // rc == SWGSP_EOF at a clean end
//   swgsp_close(&f);
#ifndef SWGSP_READER_H
#define SWGSP_READER_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { SWGSP_OK = 0, SWGSP_EOF = 1, SWGSP_EIO = -1, SWGSP_EFORMAT = -2, SWGSP_ESIZE = -3 };
enum { SWGSP_INT = 1, SWGSP_REAL = 2, SWGSP_LOGICAL = 3, SWGSP_CHAR = 4 };
enum { SWGSP_CLS_SOLVE = 0, SWGSP_CLS_STATE = 1, SWGSP_CLS_POINT = 2, SWGSP_CLS_VISIT = 3, SWGSP_CLS_LOG = 4,
       SWGSP_CLS_OPTIONS = 5 };

typedef struct swgsp_hdr {
    char    name[33];     // NUL terminated, trailing blanks removed
    int32_t dtype;        // SWGSP_INT | SWGSP_REAL | SWGSP_LOGICAL | SWGSP_CHAR
    int32_t elsize;       // bytes per element: 4 or 8 (1 for characters)
    int32_t rank;         // 1..3
    int32_t n[3];         // extents, unused = 1
    int32_t isolve, it, iter, sweep, ix, iy, task_rank, cls;   // key (task_rank = serial rank in the sweep)
    int64_t seq;          // 1-based record number
    int64_t nbytes;       // payload bytes
} swgsp_hdr;

typedef struct swgsp_file {
    FILE   *fp;
    int64_t next_seq;     // sequence number expected for the next record
    int64_t pending;      // payload bytes of the current record not yet consumed
    int64_t pos, size;    // byte offset of the next unread byte; file size (a skipped payload must lie inside the file)
    int32_t real_bytes, int_bytes, logical_bytes;   // from the file.header record
} swgsp_file;

typedef char swgsp__long_is_64_bit[sizeof(long) >= 8 ? 1 : -1];     // fseek/ftell offsets (LP64 hosts only)

static inline int32_t swgsp__i32(const unsigned char *p) {
    return (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
}
static inline int64_t swgsp__i64(const unsigned char *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return (int64_t)v;
}

// Header of the next record; any unread payload of the previous record is skipped.
static inline int swgsp_next(swgsp_file *f, swgsp_hdr *h) {
    unsigned char b[112];
    if (f->pending > 0) {                                            // skip the unread payload (ISO C only: long is 64 bit)
        if (f->pos + f->pending > f->size) return SWGSP_EFORMAT;     // truncated payload: an error also when skipped
        for (int64_t left = f->pending; left > 0;) {
            long step = left > (1L << 30) ? (1L << 30) : (long)left;
            if (fseek(f->fp, step, SEEK_CUR) != 0) return SWGSP_EIO;
            left -= step;
        }
        f->pos += f->pending;
        f->pending = 0;
    }
    size_t got = fread(b, 1, sizeof b, f->fp);
    if (got == 0 && feof(f->fp)) return SWGSP_EOF;
    if (got != sizeof b) return SWGSP_EFORMAT;                       // truncated header
    f->pos += (int64_t)sizeof b;
    if (memcmp(b, "SWGR", 4) != 0 || swgsp__i32(b + 4) != 1) return SWGSP_EFORMAT;
    memcpy(h->name, b + 8, 32);
    h->name[32] = 0;
    for (int i = 31; i >= 0 && h->name[i] == ' '; --i) h->name[i] = 0;
    h->dtype = swgsp__i32(b + 40);
    h->elsize = swgsp__i32(b + 44);
    h->rank = swgsp__i32(b + 48);
    for (int i = 0; i < 3; ++i) h->n[i] = swgsp__i32(b + 52 + 4 * i);
    h->isolve = swgsp__i32(b + 64);  h->it = swgsp__i32(b + 68);   h->iter = swgsp__i32(b + 72);
    h->sweep = swgsp__i32(b + 76);   h->ix = swgsp__i32(b + 80);   h->iy = swgsp__i32(b + 84);
    h->task_rank = swgsp__i32(b + 88);  h->cls = swgsp__i32(b + 92);
    h->seq = swgsp__i64(b + 96);
    h->nbytes = swgsp__i64(b + 104);
    int okt = (h->dtype == SWGSP_CHAR && h->elsize == 1) ||
              ((h->dtype == SWGSP_INT || h->dtype == SWGSP_REAL || h->dtype == SWGSP_LOGICAL) &&
               (h->elsize == 4 || h->elsize == 8));
    if (!okt || h->rank < 1 || h->rank > 3 || h->n[0] < 0 || h->n[1] < 0 || h->n[2] < 0) return SWGSP_EFORMAT;
    if ((int64_t)h->elsize * h->n[0] * h->n[1] * h->n[2] != h->nbytes) return SWGSP_EFORMAT;
    if (h->seq != f->next_seq) return SWGSP_EFORMAT;                 // gap or reordering
    f->next_seq += 1;
    f->pending = h->nbytes;
    return SWGSP_OK;
}

// Payload of the record whose header was just returned by swgsp_next (whole record, once).
static inline int swgsp_read(swgsp_file *f, const swgsp_hdr *h, void *buf, size_t bufsize) {
    if (f->pending != h->nbytes) return SWGSP_EIO;                   // already consumed
    if ((uint64_t)h->nbytes > bufsize) return SWGSP_ESIZE;
    if (fread(buf, 1, (size_t)h->nbytes, f->fp) != (size_t)h->nbytes) return SWGSP_EFORMAT;   // truncated
    f->pos += h->nbytes;
    f->pending = 0;
    return SWGSP_OK;
}

static inline int swgsp_open(swgsp_file *f, const char *path) {
    swgsp_hdr h;
    int32_t v[4];
    memset(f, 0, sizeof *f);
    f->fp = fopen(path, "rb");
    if (!f->fp) return SWGSP_EIO;
    if (fseek(f->fp, 0L, SEEK_END) != 0) { fclose(f->fp); f->fp = 0; return SWGSP_EIO; }
    f->size = (int64_t)ftell(f->fp);
    if (f->size < 0 || fseek(f->fp, 0L, SEEK_SET) != 0) { fclose(f->fp); f->fp = 0; return SWGSP_EIO; }
    f->next_seq = 1;
    int rc = swgsp_next(f, &h);
    if (rc != SWGSP_OK || strcmp(h.name, "file.header") != 0 || h.nbytes != 16) { fclose(f->fp); f->fp = 0; return SWGSP_EFORMAT; }
    if (swgsp_read(f, &h, v, sizeof v) != SWGSP_OK || v[0] != 1) { fclose(f->fp); f->fp = 0; return SWGSP_EFORMAT; }
    f->real_bytes = v[1];  f->int_bytes = v[2];  f->logical_bytes = v[3];
    return SWGSP_OK;
}

static inline void swgsp_close(swgsp_file *f) {
    if (f->fp) fclose(f->fp);
    f->fp = 0;
}

#ifdef __cplusplus
}
#endif
#endif  // SWGSP_READER_H
