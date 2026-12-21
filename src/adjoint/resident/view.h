#pragma once
#include "adjoint/point/stage_a/dag.h"
#include "adjoint/point/stage_a/pull.h"
#include "adjoint/roi/node.h"
#include "phys/ssurf.h"
#include "phys/swcap.h"
#include "phys/swind.h"

namespace swg::adj::gpu {
// ADR-0009 §§2,5. Only point scalars, frequency partials and table
// accumulators have a wide representation. All spectral storage is real.
#ifdef SWG_ADJ_NARROW
using Acc = real;
#else
using Acc = adj_acc_t;
#endif
struct Field { real *a,*col; };
struct Epoch { const real *a,*col; };
struct Counts {
  unsigned long long diff,pivot,nonfinite,nondiff,invalid,shifted,clamped,edges,newton;
  unsigned long long dcta_floor,dia_floor,bb_zero,philim,illcond;
  unsigned max_ratio,terminal,peak,raw;
  Acc first_increment,last_increment;
};
struct Graph {
  const TTaskGeom* geom;
  const TTaskState* state;
  const Children* child;
  const int *order,*boundary;
  int sx,sy;
};
struct WindSeed { Acc speed,uf[2],ct,st; };
struct Param {
  WindSeed wind;
  Acc depth,friction,fpm,alpmd,wx,wy,gamma,alpha,cf;
};
struct Bars {
  Field x;
  real *R,*P;
  int* guards;
  Acc *k,*cg,*s2,*facb,*gx,*gy,*lta;
  Param* param;
};
// Counting-sort by owner at epoch creation. Preserve request order within
// a point and the original index for output. No quadratic seed scan.
struct Seed { Node node; real weight,factor; int column,index,roi; };
struct Buffer { void* ptr; bool wide; };
struct IO {
  Buffer view[10]{};
  int nroi=0;
  bool spatial_wind=false,spatial_friction=false;
};
struct Data {
  int steps,npoint,mdc,msc,W,ncols,icond,mxc,myc,idrag;
  bool implicit,bnaut;
  uint32_t zero;
  TParams params;
  M1PosParams first,next;
  Graph graph[4];
  real gamma,alpha,cf,depmin,grav,pi,ddir,frintf,frinth,tail,wind_floor,cdcap;
  const real *sig,*ecos,*esin,*spcdir,*dep,*k,*cg,*s2,*facb,*sigpow6,*af11,*friction,
             *qtl1,*qtl2,*dirdis,*hp,*fp,*f2,*sigpkd,*alpmd;
  const int16_t *pair_is1,*pair_is2;
  const int *grid,*pair_ptr,*pair_order;
  const SbotEntry* sbot;
  const M1PosWPoint* wpt;
  const Wind<real>* wind;
  const Seed* seeds;
  const int* offsets;
  Acc *previous,*increment,*lta_k;
  int group;
  int nseed;
  Convention convention;
  real* output;
  const int* boundary;
  int nbpt;
  real* bc;
  Acc* totals;
  Counts* counts;
  Bars bars;
};
struct Bin {
  real d0s,d1s,d1b,g0,g1,r0q,r1q,r0t,r1t,t01,t11,t02,t12,alim;
  bool grow;
};
struct Frequency {
  real e,l,ca,cx,cy,cap,alim,wind;
  Scale<real> scale;
};
struct Diagnostic { real s0,s1,bot,t01,t11,t02,t12,l,u,wcap,g0,g1,r0t,r1t; };
struct Moment { Acc temp1,temp2,qb,hm,E,sigm01,sm10,km_wam,ub2,ab2; };
struct Partial { real temp1,temp2,bcf,fac,ct,st,uf,km,sm10,E,alpm,fpm,u; };
struct Shift { real shift,d,r; };
#ifdef __CUDACC__
__host__ __device__
#endif
inline int32_t partition_dia_freqs(const Shift* tmp,int W,int nf,int N,
                                   int32_t* live_ids,int32_t* plain_ids) {
  int32_t nl=0,np=0;
  for(int32_t i=0;i<nf;++i) {
    bool live=false;
    const Shift* t=tmp+size_t(i)*size_t(W);
    for(int r=0;r<N;++r) live|=t[r].shift>0.f;
    if(live) live_ids[nl++]=i;
    else plain_ids[np++]=i;
  }
  return nl;
}
struct Step { real u,n,d; };
// Scratch capacity follows the maximum live level width, independent of K.
struct Slot {
  int nd,nf,W,nb;
  real *predicted,*old,*solved,*cad,*work,*tri,*col;
  uint8_t* mask;
  Bin* terms;
  Row<real>* rows;
  Shift* tmp;
  Frequency* f;
  Snl2Prepared dia;
  LtaPrepared lta;
  DctaPrepared dcta;
  phys::SurfScalars surf;
  phys::WMoments mw;
  real energy,etot,emax,fac,ub2,ab2,hm,qb,urs,biph,cfbot,alpm;
  bool capped,crossed;
  int start;
  real facint,etotw,betotw;
  real *bo,*bcad,*bwork,*q0,*q1,*sgn,*bp,*bn,*lim,*bq,*aux,*bk,*bcg;
  int32_t* freq_ids;
  RowBar<real>* br;
  Diagnostic* diag;
  Step* steps;
  Partial* partial;
  Moment moment;
  Acc be;
  unsigned cta_shifted,cta_clamped,cta_max_ratio,cta_philim;
  unsigned cta_dia_floor,cta_dcta_floor,cta_bb_zero,cta_pad;
};
struct QueueSweep {
  const int32_t *indeg0,*roots,*succ_ptr,*succ;
  int32_t ntasks,nroots;
};
struct QueueState {
  int32_t *ctl,*slot,*indeg;
};
struct Launch {
  const Data* cases;
  Slot* slots;
  Epoch pre,post;
  Field dest;
  size_t na,nc;
  int step,begin,width;
  unsigned permutation;
};
} // namespace swg::adj::gpu
