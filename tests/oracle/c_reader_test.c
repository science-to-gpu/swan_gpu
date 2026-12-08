// Reads a SWGSP file with src/io/swgsp_reader.h and prints a census + checksum over every record:
// FNV-1a over (name, key, extents, payload digest), payload digest = sum of w_i * (2 i + 1) mod 2^64 over the
// little-endian 8-byte words w_i (tail zero padded) - position sensitive and vectorisable in numpy.
// `c_reader_test FILE skip` reads only every third payload (the others are skipped by swgsp_next).
// tests/oracle/c_reader_check.py computes the same with the Python reader.
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "swgsp_reader.h"

static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

static uint64_t digest(const unsigned char *b, size_t n) {
    uint64_t s = 0, i = 0;
    for (; n >= 8; n -= 8, b += 8, i++) { uint64_t w; memcpy(&w, b, 8); s += w * (2 * i + 1); }
    if (n) { uint64_t w = 0; memcpy(&w, b, n); s += w * (2 * i + 1); }
    return s;
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) { fprintf(stderr, "usage: c_reader_test file.swgsp [skip]\n"); return 2; }
    int skip = argc == 3;
    swgsp_file f;
    int rc = swgsp_open(&f, argv[1]);
    if (rc != SWGSP_OK) { printf("open_error %d\n", rc); return 1; }
    swgsp_hdr h;
    uint64_t sum = 1469598103934665603ull;
    int64_t nrec = 0, bytes = 0, byclass[8] = {0};
    size_t cap = 1 << 20;
    unsigned char *buf = malloc(cap);
    while ((rc = swgsp_next(&f, &h)) == SWGSP_OK) {
        if ((size_t)h.nbytes > cap) { cap = (size_t)h.nbytes; buf = realloc(buf, cap); }
        if (skip && h.seq % 3 != 0) { nrec++; continue; }
        if (swgsp_read(&f, &h, buf, cap) != SWGSP_OK) { printf("read_error at record %" PRId64 "\n", h.seq); return 1; }
        size_t ln = strlen(h.name);
        sum = fnv(sum, h.name, ln);
        int32_t key[8] = { h.isolve, h.it, h.iter, h.sweep, h.ix, h.iy, h.task_rank, h.cls };
        sum = fnv(sum, key, sizeof key);
        sum = fnv(sum, h.n, sizeof h.n);
        uint64_t dg = digest(buf, (size_t)h.nbytes);
        sum = fnv(sum, &dg, sizeof dg);
        nrec++; bytes += h.nbytes;
        if (h.cls >= 0 && h.cls < 8) byclass[h.cls]++;
    }
    if (rc != SWGSP_EOF) { printf("format_error %d after %" PRId64 " records\n", rc, nrec); return 1; }
    swgsp_close(&f);
    printf("records %" PRId64 "\npayload_bytes %" PRId64 "\nfnv1a %016" PRIx64 "\n", nrec, bytes, sum);
    for (int i = 0; i < 6; i++) printf("class%d %" PRId64 "\n", i, byclass[i]);
    free(buf);
    return 0;
}
