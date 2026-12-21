#pragma once
#include "adjoint/cuda/guards.cuh"
#include "math/math.h"

namespace swg::adj::gpu {
// SWAN 41.51 swancom4.ftn:2999 TCOEF and FAC3WW (point/m1pos_case.cpp:1290).
struct Transfer {
  using M=math::Strict;
  __device__ static real powi3(real x) { return x*(x*x); }
  __device__ static real signed_floor(real x,real lo) {
    return fabsf(x)>lo ? x : real(copysign(lo,x));
  }
  __device__ static void m1_tcoef(int32_t itrf, real grav, real w1, real w2, real w12, real k1, real k2, real k12, real dep, real* r, real* s) {
    *r = 0.f;
    *s = 1.f;
    if (!(w1 != 0.f) || !(k1 != 0.f)) return;
    const real dep_2 = dep * dep;
    const real dep_3 = powi3(dep);
    const real b = 1.f / 15.f;
    const real b2 = 2.f * b;
    const real b3 = b + 1.f / 3.f;
    if (itrf == 1) {
      *r = 0.75f * w1;
      *s = -dep * sqrtf(grav * dep);
    } else if (itrf == 2) {
      const real p = signed_floor(k2 * k12,1.e-20f);
      const real kk = k2 + k12;
      *r = (0.5f + ((w2 * w12) / (grav * dep * p))) * (kk * kk);
      *s = (-2.f / grav) * ((grav * dep * k1) + (b2 * grav * dep_3 * powi3(k1)) - (b3 * dep_2 * k1 * (w1 * w1)));
    } else if (itrf == 3 || itrf == 4) {
      const real klm = k2 + k12;
      const real wlm2 = grav * klm * M::tanhf(klm * dep);
      const real fac1 = fabsf(klm) * dep * (fabsf(klm) / fabsf(k1));
      real fac2 = M::expf(-M::powf(fac1 / 5.5f, 0.4f));
      if (itrf == 3) fac2 = 1.f;
      const real p = signed_floor(w2 * w12,1.e-20f);
      *r = -(0.5f * fac2 * grav / p * (wlm2 * k2 * k12 + w1 * klm * (k2 * w12 + k12 * w2))) - 0.5f * fac2 * wlm2 / grav * (w2 * w12 - w1 * w1);
      *s = (w1 * w1 - wlm2) / (k1 - klm);
    }
  }
};
// SWAN 41.51 swancom4.ftn:2999 TCOEF and FAC3WW. Arguments w1,w2,w12
// are constants. k2 and k12 may share the same interpolation stencil.
__device__ inline void pull_tcoef(int kind,real g,real a,real b,real c,real k,real l,real h,
                       real d,Counts& counts,Acc br,Acc bs,Acc& bk,Acc& bl,Acc& bh,Acc& bd) {
  if(a==0||k==0||(!br&&!bs)) return;
  if(kind==1) {
    bd-=bs*sqrt(g*d)+bs*d*Acc(.5)/sqrt(Acc(g*d))*g;
    return;
  }
  real m=l+h;
  if(kind==2) {
    real z=1.f/15.f,z2=2.f*z,z3=z+1.f/3.f;
    real p=Transfer::signed_floor(l*h,1.e-20f),den=g*d*p;
    real q=.5f+b*c/den;
    Acc bm=br*q*Acc(2.)*m,bt=-br*(m*m)*(b*c)/(Acc(den)*den);
    Acc bp=fabs(l*h)>1.e-20f?bt*(g*d):Acc(0.);
    bl+=bm+bp*h; bh+=bm+bp*l; bd+=bt*p*g;
    Acc v=bs*(-2.f/g);
    auto cube=[](real x){ return x*(x*x); };
    auto slope=[](real x){ return (x*x)+Acc(2.)*x*x; };
    bk+=v*(g*d)+v*(z2*g*cube(d))*slope(k)-v*(a*a)*(z3*(d*d));
    bd+=v*k*g+v*cube(k)*(z2*g)*slope(d)-v*(a*a)*k*z3*Acc(2.)*d;
    return;
  }
  real arg=m*d,t=math::Strict::tanhf(arg),w=g*m*t;
  real am=fabs(m),ak=fabs(k),f=am*d*(am/ak);
  real e=kind==3?1.f:math::Strict::expf(-math::Strict::powf(f/5.5f,.4f));
  real p=Transfer::signed_floor(b*c,1.e-20f),u=l*c+h*b;
  real x=w*l*h+a*m*u,y=b*c-a*a;
  Acc bx=-br*(.5f*e*g/p),be=-br*x/p*g*Acc(.5)-br*y/g*w*Acc(.5);
  Acc bw=bx*h*l-br*y/g*(.5f*e)-bs/(k-m);
  Acc bm=bx*u*a+bw*t*g+bw*(g*m)/sq(cosh(Acc(arg)))*d;
  bd+=bw*(g*m)/sq(cosh(Acc(arg)))*m;
  Acc bv=-bs*(a*a-w)/(Acc(k-m)*(k-m));
  bk+=bv; bm-=bv;
  if(kind==4&&be) {
    if(!(f>0)) { add(counts.nondiff); return; }
    Acc bf=-be*exp(Acc(-math::Strict::powf(f/5.5f,.4f)))*.4f*
              pow(Acc(f/5.5f),Acc(.4f)-Acc(1.))/Acc(5.5);
    bd+=bf*(am/ak)*am;
    bm+=(signbit(m)?-Acc(1.):Acc(1.))*(bf*(am/ak)*d+bf*(am*d)/ak);
    bk-=(signbit(k)?-Acc(1.):Acc(1.))*bf*(am*d)*am/(Acc(ak)*ak);
  }
  bl+=bm+bx*h*w+bx*(a*m)*c;
  bh+=bm+bx*(w*l)+bx*(a*m)*b;
}

__device__ inline void pull_lta_table(const TriadConst& t,const Data& in,real dep,const real* k,
                           const Acc* bars,Acc* bk,Acc& bd,Counts& counts) {
  const int m=in.msc,kind=int(t.ptriad[9]);
  for(int i=0;i<m;++i) for(int j=0;j<2;++j) {
    Acc bar=bars[j*m+i];
    if(!bar) continue;
    auto interp=[&](int n,const real* row) {
      return i+1>-t.ism1[n]?t.wism[n]*row[i+t.ism1[n]]+t.wism1[n]*row[i+t.ism[n]]:0.f;
    };
    auto send=[&](int n,Acc q) {
      if(i+1>-t.ism1[n]) {
        bk[i+t.ism1[n]]+=q*t.wism[n];
        bk[i+t.ism[n]]+=q*t.wism1[n];
      }
    };
    int left=2*j,right=j;
    real a=in.sig[i],b=interp(left,in.sig),c=interp(right,in.sig);
    real l=interp(left,k),h=interp(right,k),r,s;
    Transfer::m1_tcoef(kind,in.grav,a,b,c,k[i],l,h,dep,&r,&s);
    real q=r/s;
    bk[i]-=bar*(q*q)*t.ptriad[0]*a/(Acc(k[i])*k[i]);
    Acc bq=bar*(t.ptriad[0]*(a/k[i]))*Acc(2.)*q,bl=0,bh=0;
    pull_tcoef(kind,in.grav,a,b,c,k[i],l,h,dep,counts,bq/s,-bq*r/(Acc(s)*s),bk[i],bl,bh,bd);
    send(left,bl); send(right,bh);
  }
}
// SWAN 41.51 swancom3.ftn:780-1114 WINDP1.
__device__ inline real drag_value(const Data& in,real u) {
  if(in.idrag==1) return u>7.5f ? (.8f+.065f*u)*.001f : .0012875f;
  real r=u/31.5f;
  return (.55f+2.97f*r+(-1.49f*r)*r)*.001f;
}
__device__ inline void pull_wind(const Data& in,const Wind<real>& w,WindSeed b,Acc& x,Acc& y) {
  if(!(b.speed||b.uf[0]||b.uf[1]||b.ct||b.st)) return;
  real r2=w.x*w.x+w.y*w.y,u=sqrt(r2);
  if(!(u>0)) { add(in.counts->nondiff); return; }
  Acc bu=0;
  for(int j=0;j<2;++j) {
    if(!j&&u<in.wind_floor) continue;
    if(!j) {
      real den=(.8f+.065f*15.f)*.001f,q=((.8f+.065f*u)*.001f)/den;
      bu+=b.speed*sqrt(q)+b.speed*u*Acc(.5)/sqrt(Acc(q))/den*.001f*.065f;
    }
    if(j&&((in.idrag==2&&u>50.7f)||w.uf[1]<=1.e-15f)) continue;
    real cd=drag_value(in,u);
    bool fixed=in.idrag==1&&u<=7.5f;
    Acc dc=0;
    if(!fixed&&cd>=in.cdcap) cd=in.cdcap;
    else if(!fixed) {
      real r=u/31.5f;
      dc=in.idrag==1 ? Acc(.001f)*.065f :
         .001f*(Acc(2.97f)+Acc(-1.49f)*r+(-1.49f*r))/Acc(31.5);
    }
    bu+=b.uf[j]*sqrt(cd)+b.uf[j]*u*Acc(.5)/sqrt(Acc(cd))*dc;
  }
  Acc ba=b.st*cos(Acc(w.angle))-b.ct*sin(Acc(w.angle));
  Acc br=bu*Acc(.5)/sqrt(Acc(r2)),den=Acc(w.x)*w.x+Acc(w.y)*w.y;
  x+=br*Acc(2.)*w.x-ba*w.y/den;
  y+=br*Acc(2.)*w.y+ba*w.x/den;
}
// swanser.ftn:558 KSCIP1. Propagate through the explicit polynomial and
// hyperbolic quotient at rounded operands, including duplicated subexpressions.
__device__ inline Acc pull_kscip1(real d,real s,real g,Acc bk,Acc bc) {
  real root=sqrt(d/g),z=s*root;
  if(z>=2.5f) return 0;
  if(z<1.e-6f)
    return -bk*z/sq(d)+root_bar(d/g,bk/d*s+bc*g)/g;
  real u=z*z,p2=u*u,p3=u*u*u,p4=p2*p2;
  real pol=1.f+0.666f*u+0.445f*p2-0.105f*p3+0.272f*p4;
  real den=u+1.f/pol, q=g*d/den,c=sqrt(q),k=s/c,kd=k*d;
  real sh=sinh(2.f*kd),f=2.f*kd/sh,n=0.5f*(1.f+f);
  Acc bf=Acc(0.5)*bc*c;
  Acc bkd=Acc(2.)*(bf/sh-bf*(2.f*kd)/sq(sh)*cosh(Acc(2.f*kd)));
  bk+=bkd*d;
  Acc bq=root_bar(q,bc*n-bk*s/sq(c)), bu=-bq*(g*d)/sq(den);
  Acc bp=-bu/sq(pol);
  Acc bp2=bp*0.445f-bp*0.105f*u+bp*0.272f*(Acc(2.)*p2);
  bu+=bp*0.666f-bp*0.105f*p2+bp2*(Acc(2.)*u);
  return bkd*k+bq/den*g+root_bar(d/g,bu*(Acc(2.)*z)*s)/g;
}

// One final SPROSD gather, WINDP1, SBOT, SINH2 and KSCIP1 per wet point.
template<bool Monitor> __global__ void finish(const Data* cases,int cells,int step) {
  const auto& t=cases[blockIdx.y];
  auto& v=t.bars;
  if(Monitor&&step>=t.steps) return;
  int cell=int(blockIdx.x*blockDim.x+threadIdx.x);
  if(cell>=cells) return;
  int x=cell%t.mxc,y=cell/t.mxc;
  auto at=[&](int i,int j) {
    return i<0||j<0||i>=t.mxc||j>=t.myc?0:t.grid[i+j*t.mxc]-1;
  };
  real gg=t.grav*t.grav,cf=t.next.ibot==1?t.cf/gg:0.f;
  int p=at(x,y);
  // The K diagnostic pullbacks never mutate the accumulated table bars.
  auto out=v.param[p];
    real d=t.dep[p];
    if(!p||d<=t.depmin) return;
    if(out.fpm||out.alpmd) {
      real u=t.wpt[p].wind10[0],dnd=t.grav*d/(u*u);
      real pk=2.f*t.pi*.13f*t.grav/u;
      real den=math::Strict::tanhf(.833f*math::Strict::powf(fminf(dnd,50.f),.375f));
      out.wind.speed-=out.fpm/den*(2.f*t.pi*.13f*t.grav)/sq(u);
      if(dnd<=50.f) {
        real arg=.833f*math::Strict::powf(dnd,.375f);
        Acc ba=-out.fpm*pk/sq(math::Strict::tanhf(arg))/sq(cosh(Acc(arg)));
        Acc bx=ba*.833f*Acc(.375)*pow(Acc(dnd),-Acc(.625))
                 -out.alpmd*(.013f-.0081f)*exp(Acc(-dnd));
        out.depth+=bx/(u*u)*t.grav;
        out.wind.speed-=bx*(t.grav*d)/sq(u*u)*Acc(2.)*u;
      }
    }
    if(t.next.iwind) {
      pull_wind(t,t.wind[p],out.wind,out.wx,out.wy);
    }
    Acc* bk=v.k+p*t.msc;
    if(Monitor&&v.lta) {
      bk=t.lta_k+p*t.msc;
      for(int i=0;i<t.msc;++i) bk[i]=v.k[p*t.msc+i];
    }
    if(v.lta) pull_lta_table(t.next.triad,t,d,&t.k[p*t.msc],
                            &v.lta[2*p*t.msc],bk,out.depth,*t.counts);
#ifndef SWG_ADJ_TEST_NO_XY
    int l=at(x-1,y),r=at(x+1,y),u=at(x,y-1),w=at(x,y+1);
#endif
    for(int i=0;i<t.msc;++i) {
      int j=p*t.msc+i;
      real s=t.sig[i],k=t.k[j],kd=k*d;
      Acc kb=bk[i];
#ifndef SWG_ADJ_TEST_NO_XY
      Acc cl=v.gx[l*t.msc+i]-v.gx[r*t.msc+i]+v.gy[u*t.msc+i]-v.gy[w*t.msc+i];
      kb-=cl*s/sq(k);
#endif
      // swancom1 SINTGRL SINH2 and swancom2.ftn:517-523 SBOT
      Acc bsh=0;
      if(kd<30.f) {
        real sh=sinh(kd);
        bsh=Acc(2.)*sh*v.s2[j];
        if(t.next.ibot&&t.sbot[j].on) {
          real q=s/sh;
          Acc bf=v.facb[j];
          if(t.next.ibot==1) {
            out.cf+=bf*(q*q)/gg;
            bf*=cf;
          }
          bsh-=Acc(2.)*q*bf*s/sq(sh);
        }
      }
      Acc bkd=bsh==0?0:bsh*cosh(Acc(kd));
      kb+=bkd*d;
      out.depth+=bkd*k+pull_kscip1(d,s,t.grav,kb,v.cg[j]);
    }
    if constexpr(Monitor) {
      t.increment[p]=out.depth-t.previous[p];
      t.previous[p]=out.depth;
    } else v.param[p]=out;
}
__global__ void tail(const Data* cases,int step) {
  const auto& t=cases[blockIdx.y];
  if(step>=t.steps) return;
  Acc sum=0;
  for(int p=1;p<t.npoint;++p) sum+=sq(t.increment[p]);
  if(!isfinite(sum)) add(t.counts->invalid);
  if(step==t.steps-4) t.counts->first_increment=sqrt(sum);
  t.counts->last_increment=sqrt(sum);
}
// The group owner reads in ascending logical case order. No reassociation.
__global__ void combine(const Data* cases,int B,int groups,int n,Acc* depths) {
  int p=int(blockIdx.x*blockDim.x+threadIdx.x);
  if(p>=n) return;
  Acc sum=0;
  for(int j=blockIdx.y;j<B;j+=groups) {
    const auto& a=cases[j];
    auto& t=a.bars.param[p];
    if(!isfinite(t.wx)||!isfinite(t.wy)||!isfinite(t.friction)||!isfinite(t.cf)||
       !isfinite(t.alpha)||!isfinite(t.gamma)||!isfinite(t.depth)) add(a.counts->invalid);
#ifdef SWG_ADJ_TEST_NO_GROUP
    if(groups==1&&j) continue;
#endif
    sum+=t.depth;
  }
  if(!isfinite(sum)) add(cases[blockIdx.y].counts->invalid);
  depths[size_t(blockIdx.y)*n+p]=sum;
}
} // namespace swg::adj::gpu
