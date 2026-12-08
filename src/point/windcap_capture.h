// V0 phase capture marshalling of the windcap slice (validation replay only; never in a sweep).
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

#include "point/windcap_exec.h"
#include "point/windcap_model.h"

namespace swg {

// number of reals of one capture buffer
inline int64_t wcap_buffer_reals(int32_t nb) { return static_cast<int64_t>(kWCapArrays) * nb + 3 * kWNumCols; }

// quiet-NaN marker of a capture entry the task did not write
constexpr uint32_t kWCapUnwritten = 0x7FC0DEADu;

inline real** wcap_slot(WCapture* c, int i) {
  real** const p[kWCapArrays] = {&c->cad,     &c->cad_in,  &c->pred_ac2, &c->wind_ra, &c->wind_da, &c->wcap_ra,   &c->wcap_da,  &c->src_ra,
                                 &c->src_da,  &c->gen0,    &c->gen1,     &c->dis1,    &c->alimw,   &c->groww,     &c->act_ra,   &c->act_da,
                                 &c->act_la,  &c->act_ua,  &c->tr01,     &c->tr11,    &c->tr02,    &c->tr12,      &c->spre_ra,  &c->spre_da,
                                 &c->spre_la, &c->spre_ua, &c->solve_ac2, &c->resc_ac2, &c->exit_ac2};
  return p[i];
}
inline std::vector<float>* wcap_host_slot(WCaptureHost* h, int i) {
  std::vector<float>* const p[kWCapArrays] = {&h->cad,     &h->cad_in,  &h->pred_ac2,  &h->wind_ra,  &h->wind_da, &h->wcap_ra, &h->wcap_da, &h->src_ra,
                                              &h->src_da,  &h->gen0,    &h->gen1,      &h->dis1,     &h->alimw,   &h->groww,   &h->act_ra,  &h->act_da,
                                              &h->act_la,  &h->act_ua,  &h->tr01,      &h->tr11,     &h->tr02,    &h->tr12,    &h->spre_ra, &h->spre_da,
                                              &h->spre_la, &h->spre_ua, &h->solve_ac2, &h->resc_ac2, &h->exit_ac2};
  return p[i];
}

// point the arrays of `c` into `base` (wcap_buffer_reals(nb) reals); scalars cleared
inline void wcap_bind(WCapture* c, real* base, int32_t nb) {
  std::memset(c, 0, sizeof(WCapture));
  c->nb = nb;
  for (int i = 0; i < kWCapArrays; ++i) *wcap_slot(c, i) = base + static_cast<int64_t>(i) * nb;
  c->cols_intgrl = base + static_cast<int64_t>(kWCapArrays) * nb;
  c->cols_adddis = c->cols_intgrl + kWNumCols;
  c->cols_exit = c->cols_adddis + kWNumCols;
}

inline void wcap_unpack(const WCapture& c, const real* base, int32_t nb, WCaptureHost* h) {
  h->have_src_wcap = c.have_src_wcap;
  h->wcap_active = c.wcap_active;
  h->have_mw = c.have_mw;
  h->ufric_src = c.ufric_src;
  h->fpm_src = c.fpm_src;
  for (int i = 0; i < 11; ++i) {
    h->mw[i] = c.mw[i];
    h->mwdef[i] = c.mwdef[i];
  }
  for (int i = 0; i < kWCapArrays; ++i) {
    const real* src = base + static_cast<int64_t>(i) * nb;
    wcap_host_slot(h, i)->assign(src, src + nb);
  }
  const real* ci = base + static_cast<int64_t>(kWCapArrays) * nb;
  h->cols_intgrl.assign(ci, ci + kWNumCols);
  h->cols_adddis.assign(ci + kWNumCols, ci + 2 * kWNumCols);
  h->cols_exit.assign(ci + 2 * kWNumCols, ci + 3 * kWNumCols);
}

inline void wcap_fill_unwritten(real* base, int64_t n) {
  for (int64_t i = 0; i < n; ++i) std::memcpy(base + i, &kWCapUnwritten, 4);
}

}  // namespace swg
