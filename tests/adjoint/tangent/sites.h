#pragma once
// Recorded on the second solve only. Checked S0 shape. Physical address
// (((iteration-1)*4+sweep)*npoint+p, direction, frequency bit).
struct R2Visit {
  unsigned active,surf,triad,dia,low,factor,grow[36],up[36],down[36];
};
void bind_r2(R2Visit*);
