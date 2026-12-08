/* Read-only serial SWAN observer for Haringvliet iteration-2 math replay (lane m1b-math).
 *
 * Linked ONLY into a temporary copy of serial SWAN in $WORK/har_obs_build (never modifies
 * external/ or oracle/), and verified to produce a byte-identical swg_final.hot to the pinned
 * serial oracle before its dumped replay file is accepted.
 * Preserves MXCSR around every C call so SWAN's FP state is 100% untouched.
 */
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "har_replay_fmt.h"

static FILE *g_fp = NULL;
static int g_active = 0;
static int g_header_written = 0;
static HarReplayHeader g_hdr;
static HarVisitRec g_cur;

static uint32_t f2u(float x) {
  uint32_t u = 0;
  memcpy(&u, &x, 4);
  return u;
}

static void open_if_needed(void) {
  if (g_fp) return;
  const char *p = getenv("SWG_OBS_OUT");
  if (!p || !p[0]) return;
  g_fp = fopen(p, "wb");
  if (!g_fp) {
    fprintf(stderr, "[har_observer] FATAL: cannot open %s\n", p);
    exit(97);
  }
  memset(&g_hdr, 0, sizeof(g_hdr));
  g_hdr.magic = SWG_HAR_REPLAY_MAGIC;
  g_hdr.version = SWG_HAR_REPLAY_VER;
  if (fwrite(&g_hdr, sizeof(g_hdr), 1, g_fp) != 1) {
    fprintf(stderr, "[har_observer] FATAL: header reserve write failed\n");
    exit(97);
  }
  g_header_written = 1;
}

void swg_obs_begin_visit_(const int32_t *iter,
                          const int32_t *swpdir,
                          const int32_t *ix,
                          const int32_t *iy,
                          const int32_t *kcgrd,
                          const int32_t *mxc,
                          const int32_t *myc,
                          const int32_t *mcgrd,
                          const int32_t *msc,
                          const float *spcsig,
                          const float *grav,
                          const float *pi,
                          const float *pi2,
                          const float *pwcap1,
                          const float *brkd,
                          const float *snlcs1,
                          const float *snlcs2,
                          const float *snlcs3,
                          const float *ptriad1,
                          const float *ptriad2,
                          const float *ptriad4) {
  uint32_t mx = _mm_getcsr();
  g_active = (*iter == 2);
  if (g_active) {
    open_if_needed();
    if (g_fp) {
      if (g_hdr.n_visits == 0) {
        g_hdr.mxc = (uint32_t)*mxc;
        g_hdr.myc = (uint32_t)*myc;
        g_hdr.mcgrd = (uint32_t)*mcgrd;
        g_hdr.msc = (uint32_t)*msc;
        g_hdr.grav = *grav;
        g_hdr.pi = *pi;
        g_hdr.pi2 = *pi2;
        g_hdr.pwcap1 = *pwcap1;
        g_hdr.brkd = *brkd;
        g_hdr.snlcs1 = *snlcs1;
        g_hdr.snlcs2 = *snlcs2;
        g_hdr.snlcs3 = *snlcs3;
        g_hdr.ptriad1 = *ptriad1;
        g_hdr.ptriad2 = *ptriad2;
        g_hdr.ptriad4 = *ptriad4;
        uint32_t n_sig = g_hdr.msc < SWG_HAR_MSC_MAX ? g_hdr.msc : SWG_HAR_MSC_MAX;
        for (uint32_t i = 0; i < n_sig; ++i) g_hdr.spcsig[i] = spcsig[i];
      }
      memset(&g_cur, 0, sizeof(g_cur));
      g_cur.sweep = *swpdir;
      g_cur.ix = *ix;
      g_cur.iy = *iy;
      g_cur.kcgrd = *kcgrd;
    }
  }
  _mm_setcsr(mx);
}

void swg_obs_sintgrl_sigm_(const float *km_wam, const float *dep, const float *sigm_wam) {
  if (!g_active || !g_fp) return;
  uint32_t mx = _mm_getcsr();
  g_cur.flags |= SWG_HAR_FLAG_SINTGRL_SIGM;
  g_cur.sintgrl_km_wam = *km_wam;
  g_cur.sintgrl_dep = *dep;
  g_cur.ref_sigm_wam = f2u(*sigm_wam);
  _mm_setcsr(mx);
}

void swg_obs_sintgrl_biph_(const float *ursell, const float *biphas) {
  if (!g_active || !g_fp) return;
  uint32_t mx = _mm_getcsr();
  g_cur.flags |= SWG_HAR_FLAG_SINTGRL_BIPH;
  g_cur.sintgrl_ursell = *ursell;
  g_cur.ref_biphas = f2u(*biphas);
  _mm_setcsr(mx);
}

void swg_obs_frabre_(const float *b, const float *qbloc) {
  if (!g_active || !g_fp) return;
  uint32_t mx = _mm_getcsr();
  g_cur.flags |= SWG_HAR_FLAG_FRABRE;
  g_cur.frabre_b = *b;
  g_cur.ref_qbloc = f2u(*qbloc);
  _mm_setcsr(mx);
}

void swg_obs_swcap_(const int32_t *isstop,
                    const float *ufric,
                    const float *sigm_10,
                    const float *km_wam,
                    const float *ef,
                    const float *kwave,
                    const float *cgo,
                    const float *c_k,
                    const float *wcap) {
  if (!g_active || !g_fp) return;
  uint32_t mx = _mm_getcsr();
  g_cur.flags |= SWG_HAR_FLAG_SWCAP;
  g_cur.isstop = *isstop;
  g_cur.ufric = *ufric;
  g_cur.sigm_10 = *sigm_10;
  g_cur.km_wam_wcap = *km_wam;
  int32_t n = *isstop;
  if (n > (int32_t)SWG_HAR_MSC_MAX) n = (int32_t)SWG_HAR_MSC_MAX;
  for (int32_t i = 0; i < n; ++i) {
    g_cur.ef[i] = ef[i];
    g_cur.kwave[i] = kwave[i];
    g_cur.cgo[i] = cgo[i];
    g_cur.c_k[i] = c_k[i];
    g_cur.ref_wcap[i] = f2u(wcap[i]);
  }
  _mm_setcsr(mx);
}

void swg_obs_swsnl2_(const float *snlc1, const float *x, const float *cons) {
  if (!g_active || !g_fp) return;
  uint32_t mx = _mm_getcsr();
  g_cur.flags |= SWG_HAR_FLAG_DIA;
  if (g_hdr.snlc1 == 0.0f) g_hdr.snlc1 = *snlc1;
  g_cur.dia_x = *x;
  g_cur.ref_cons = f2u(*cons);
  _mm_setcsr(mx);
}

void swg_obs_swdcta_(const float *km, const float *biph, const float *ft2, const float *beta) {
  if (!g_active || !g_fp) return;
  uint32_t mx = _mm_getcsr();
  g_cur.flags |= SWG_HAR_FLAG_DCTA;
  g_cur.dcta_km = *km;
  g_cur.dcta_biph = *biph;
  g_cur.dcta_ft2 = *ft2;
  g_cur.ref_beta = f2u(*beta);
  _mm_setcsr(mx);
}

void swg_obs_end_visit_(void) {
  if (!g_active || !g_fp) return;
  uint32_t mx = _mm_getcsr();
  if (fwrite(&g_cur, sizeof(g_cur), 1, g_fp) != 1) {
    fprintf(stderr, "[har_observer] FATAL: visit record write failed\n");
    exit(97);
  }
  ++g_hdr.n_visits;
  g_active = 0;
  _mm_setcsr(mx);
}

__attribute__((destructor))
static void on_obs_exit(void) {
  if (g_fp && g_header_written) {
    if (fseek(g_fp, 0, SEEK_SET) != 0 || fwrite(&g_hdr, sizeof(g_hdr), 1, g_fp) != 1 ||
        fflush(g_fp) != 0 || fclose(g_fp) != 0) {
      fprintf(stderr, "[har_observer] FATAL: failed to finalize replay header\n");
      _exit(97);
    }
    g_fp = NULL;
  }
}
