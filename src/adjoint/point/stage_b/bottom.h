#pragma once
#include "adjoint/point/stage_a/moments.h"

namespace swg::adj {
// SWAN 41.51 swancom2.ftn:334-386 SBOT. Keep the rounded pre-update
// operands of every executed step. This is not a converged-root derivative.
inline void pull_bottom(const Point<float>& z,const Tables<float>& a,const M1PosParams& mp,
                        int p,double seed,MomentBar& w,TableBars& v,Trace& tr) {
  if(!seed) return;
  float ub=z.ub2>0?std::sqrt(z.ub2):0.f;
  float abr=z.ab2>0?std::sqrt(2.f*z.ab2):.001f,fr=a.friction[p];
  double bu=0,bfr=0;
  if(mp.ibot==2) {
    bu=seed/mp.grav*fr;
    bfr=seed/mp.grav*ub;
  } else {
    float kn=fr==0?.001f:fr,ratio=abr/kn,fw=.3f;
    double b=seed/(math::detail::u32_to_f32(0x3fb504f3u)*mp.grav);
    if(ratio>1.57f) {
      struct Step { float u,n,d; };
      Step tape[50];
      float x=mp.pbot4+phys::m1_log10f(ratio),u=.3f;
      int count=0;
      bool converged=false;
      while(count<50) {
        float n=u+phys::m1_log10f(u)-x,d=1.f+1.f/u;
        tape[count++]={u,n,d};
        float prev=u;
        u=u-n/d;
        if(std::abs(prev-u)<1.e-4f) { converged=true; break; }
      }
      if(!converged) { ++tr.counters[kAdjCntMadsenLimit]; return; }
      fw=1.f/(16.f*(u*u));
      double ba=-b*ub/sq(16.f*(u*u))*16.*2.*u,bx=0;
      while(count) {
        auto [r,n,d]=tape[--count];
        double bn=-ba/d,bd=ba*n/sq(d);
        bx-=bn;
        ba+=bn+bn/(r*std::log(10.))-bd/sq(r);
      }
#ifdef SWG_ADJ_GATE
      if(tr.linear.fault==Linearization::NoNewton) bx=0;
#endif
      double br=bx/(ratio*std::log(10.));
      if(fr!=0) bfr=-br*abr/sq(kn);
      if(z.ab2>0) w.ab2+=sqrt_bar(2.f*z.ab2,br/kn)*2.;
    }
    bu=b*fw;
  }
  if(z.ub2>0) w.ub2+=sqrt_bar(z.ub2,bu);
  if(mp.varfr) v.friction[p]+=bfr;
  else v.cf+=bfr;
}
} // namespace swg::adj
