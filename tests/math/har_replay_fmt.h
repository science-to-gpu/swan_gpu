// Shared binary replay format for real Haringvliet iteration-2 serial observer -> GPU benchmark
// (lane m1b-math, HIGH 5).
#pragma once
#include <stdint.h>

#define SWG_HAR_REPLAY_MAGIC 0x53574748u /* "SWGH" */
#define SWG_HAR_REPLAY_VER   1u
#define SWG_HAR_MSC_MAX      32u

#define SWG_HAR_FLAG_SWCAP        (1u << 0)
#define SWG_HAR_FLAG_SINTGRL_SIGM (1u << 1)
#define SWG_HAR_FLAG_SINTGRL_BIPH (1u << 2)
#define SWG_HAR_FLAG_FRABRE       (1u << 3)
#define SWG_HAR_FLAG_DIA          (1u << 4)
#define SWG_HAR_FLAG_DCTA         (1u << 5)

typedef struct {
  uint32_t magic;
  uint32_t version;
  uint32_t mxc;
  uint32_t myc;
  uint32_t mcgrd;
  uint32_t msc;
  uint32_t n_visits;
  uint32_t pad;
  float grav;
  float pi;
  float pi2;
  float pwcap1;
  float brkd;
  float snlc1;
  float snlcs1;
  float snlcs2;
  float snlcs3;
  float ptriad1;
  float ptriad2;
  float ptriad4;
  float spcsig[SWG_HAR_MSC_MAX];
} HarReplayHeader;

typedef struct {
  int32_t sweep;
  int32_t ix;
  int32_t iy;
  int32_t kcgrd;
  int32_t isstop;
  uint32_t flags;
  float ufric;
  float sigm_10;
  float km_wam_wcap;
  float ef[SWG_HAR_MSC_MAX];
  float kwave[SWG_HAR_MSC_MAX];
  float cgo[SWG_HAR_MSC_MAX];
  float c_k[SWG_HAR_MSC_MAX];
  uint32_t ref_wcap[SWG_HAR_MSC_MAX];
  float sintgrl_km_wam;
  float sintgrl_dep;
  uint32_t ref_sigm_wam;
  float sintgrl_ursell;
  uint32_t ref_biphas;
  float frabre_b;
  uint32_t ref_qbloc;
  float dia_x;
  uint32_t ref_cons;
  float dcta_km;
  float dcta_biph;
  float dcta_ft2;
  uint32_t ref_beta;
} HarVisitRec;
