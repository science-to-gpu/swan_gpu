#pragma once
#include "adjoint/cuda/guards.cuh"
#include "math/math.h"

namespace swg::adj::gpu {
struct SourceBars {
  real *old,*cg,*k;
  real dep=0,sigm=0,biph=0,km=0,E=0,sm10=0,uf=0,wind10=0,cosdif=0,fpm=0;
};
__device__ inline real slope_root(real x,real b) { return b*.5f/sqrtf(x); }
__device__ inline real pow_slope(real x,real y) { return real(y)*powf(real(x),real(y)-1.f); }
__device__ inline real tanh_slope(real x) { return 1.f/square(coshf(real(x))); }

// swancom4.ftn:4306-4399 DCTA. The inverse incidence is frozen in the
// epoch. Each pair computes its contributions in ascending direction
// order. Each final owner gathers in serial (pair,role) order.
__device__ inline void dcta_bar(Slot& z,const Data& a,int p,int L,int N) {
  BlockLane lane;
  auto& t=a.next.triad;
  int D=z.nd,m=z.nf,M=t.msc4d;
  auto& s=z.dcta;
  auto sig=a.sig,q1=a.qtl1,q2=a.qtl2+p*2*M;
  // Thomas operands are dead here. Reuse the compact row workspace
  // for the two seeds and the frequency-only power and derivative.
  auto row=z.rows;
  auto freq=z.bq,edge=freq+7*M;
  auto k=a.k+p*m,cg=a.cg+p*m;
  real dep=a.dep[p],power=t.ptriad[1];
  lane.for_bins(m,[&](int i) {
    real beta=0,bcg=0;
    for(int r=0;r<N;++r) {
      int j=i*D+dir(L,r,D);
      const auto& rb=z.br[i*z.W+r];
      real bp=a.next.ladds?rb.r+z.diag[j].r0t:rb.r;
      real bn=a.next.ladds?rb.d-z.diag[j].r1t:rb.d;
      real u=s.beta*cg[i],den=fmaxf(1.e-18f,z.old[j]),q=bn/den;
      if(z.old[j]>=1.e-18f) z.bo[j]-=q*((u*s.san[j])/den);
      real bu=bp*s.sap[j]+q*s.san[j];
      beta+=bu*cg[i]; bcg+=bu*s.beta;
      row[i*z.W+r].r=q*u; row[i*z.W+r].d=bp*u;
    }
    row[i*z.W].t=math::Strict::powf(k[i],power);
    row[i*z.W].n=pow_slope(k[i],power);
    z.aux[i]=beta; z.bcg[i]+=bcg;
  });
  lane.barrier();
  lane.for_bins(M,[&](int j) {
    int l=a.pair_is1[j],h=a.pair_is2[j];
    freq[6*M+j]=0;
    if(!(sig[h]-sig[l]>sig[0])) return;
    int r=int(q1[j+M]);
    real w=q1[j],bql=0,bqh=0;
    real sl=sig[l],sh=sig[h],sr=sig[r],sm=sig[r-1],ql=q2[j],qh=q2[j+M];
    auto old=z.old;
    for(int u=0;u<N;++u) {
      int d=dir(L,u,D);
      auto& x=row[l*z.W+u];
      auto& y=row[h*z.W+u];
      real e1=old[l*D+d]*sl,e2=old[h*D+d]*sh;
      real e3=(1.f-w)*(old[(r-1)*D+d]*sm)+w*(old[r*D+d]*sr);
      real b1=(x.r*sh+y.d*sl)*t.frintf;
      real b2=(x.d*sh+y.r*sl)*t.frintf;
      bql+=b1*e1*e3; bqh+=b2*e2*e3;
      edge[(3*j)*z.W+u]=b1*(ql*e3);
      edge[(3*j+1)*z.W+u]=b2*(qh*e3);
      edge[(3*j+2)*z.W+u]=b1*e1*ql+b2*e2*qh;
    }
    if(bql==0.f&&bqh==0.f) {
      for(int slot=0;slot<6;++slot) freq[slot*M+j]=0.f;
      return;
    }
    // FAC3WW, swancom4.ftn:3630-3700. Retain rounded denominators.
    real k3=(1.f-w)*k[r-1]+w*k[r];
    real km=(k[l]+k[h]+k3)/3.f,x=km*dep,u=x*x;
    real den[6]={0,0,0,0,0,11};
#pragma unroll
    for(int i=4;i>=0;--i) den[i]=real(1+2*i)+u/den[i+1];
    real ft=1.f/(x>6?x:den[0]),f2=ft*ft,f4=f2*f2,bf4=0;
    for(int side=0;side<2;++side) {
      int i=side?h:l;
      real kp=row[i*z.W].t,q=side?bqh:bql;
      bf4+=q*kp*cg[i];
      freq[side*M+j]=q*kp*f4;
      freq[(2+side)*M+j]=q*(f4*cg[i])*row[i*z.W].n;
    }
    real bf=bf4*2.f*f2*2.f*ft,bx=0;
    if(x>6) bx=-bf/square(x);
    else {
      real bd=-bf/square(den[0]),bu=0;
#pragma unroll
      for(int i=0;i<5;++i) {
        bu+=bd/den[i+1]; bd=-bd*u/square(den[i+1]);
      }
      bx=2.f*x*bu;
    }
    real bk=bx*dep/3.f;
    freq[2*M+j]+=bk; freq[3*M+j]+=bk;
    freq[4*M+j]=bk*(1.f-w); freq[5*M+j]=bk*w;
    freq[6*M+j]=bx*km;
  });
  lane.barrier();
  lane.for_bins(m*N,[&](int idx) {
    int i=idx/N,r=idx%N,d=dir(L,r,D),bin=i*D+d;
    real old=z.bo[bin];
    for(int u=a.pair_ptr[i];u<a.pair_ptr[i+1];++u) {
      int code=a.pair_order[u],j=code/4,role=code%4;
      real x=edge[(3*j+min(role,2))*z.W+r];
      if(role>=2) x*=role==2?1.f-q1[j]:q1[j];
      old+=x*sig[i];
    }
    z.bo[bin]=old;
  });
  lane.for_bins(m,[&](int i) {
    real bk=0,bc=0;
    for(int u=a.pair_ptr[i];u<a.pair_ptr[i+1];++u) {
      int code=a.pair_order[u],j=code/4,role=code%4;
      bk+=freq[(role+2)*M+j];
      if(role<2) bc+=freq[role*M+j];
    }
    z.bk[i]+=bk; z.bcg[i]+=bc;
    real sum=0;
    for(int j=i;j<M;j+=m) sum+=freq[6*M+j];
    z.aux[m+i]=sum;
  });
  lane.barrier();
  if(lane.leader()) {
    Acc beta=0,bd=0;
    for(int i=0;i<m;++i) { beta+=z.aux[i]; bd+=z.aux[m+i]; }
    real sm=z.mw.sigm01,root=sqrtf(t.grav*dep),km=sm/root;
    real ft=dep*sm,f2=ft*ft,u=t.ptriad[0]/f2,sinb=math::Strict::sinf(-z.biph);
    real exponent=2.f-power;
    Acc bu=beta*math::Strict::powf(km,exponent);
    Acc bkm=beta*(u*sinb)*pow_slope(km,exponent);
    Acc bft=-bu*sinb*t.ptriad[0]/sq(f2)*2*ft;
    a.bars.x.col[kColBIPH*a.npoint+p]-=real(bu*u*cos(Acc(-z.biph)));
    z.moment.sigm01+=bft*dep+bkm/root;
    a.bars.param[p].depth+=bd+bft*sm+root_bar(t.grav*dep,-bkm*sm/sq(root))*t.grav;
  }
  lane.barrier();
}

// swancom2.ftn:2556-2592 WESTH. hp,fp,f2 always route to their table
// inputs, including the frozen-P arm. Reject a live zero BB.
__device__ inline void pull_wcap7(const Slot& z,const Data& a,const M1PosParams& mp,
                       int p,int i,real uf,real seed,SourceBars& v) {
  if(!seed) return;
  int o=p*z.nf+i;
  real k=a.k[o],sig=a.sig[i],cg=a.cg[o],km=z.mw.km_wam,sm=z.mw.sigm_10;
  real kr=k/km,root=sqrtf(z.etot),pm=sqrtf(.00302f),stp=km*root;
  real ck=.00003f*math::Strict::powf(stp/pm,4.f),ef=0;
  for(int d=0;d<z.nd;++d) ef+=z.old[i*z.nd+d]*sig*mp.pi2*mp.ddir;
  real inv=1.f/mp.pi2,cube=k*k*k,b=inv*cg*cube*ef,bb=b/mp.brkd;
  if(!(bb>0)) { add(a.counts->nondiff); return; }
  real q=10.f*(sqrtf(bb)-1.f),fr=.5f*(1.f+math::Strict::tanhf(q));
  real arg=25.76f*(uf*k/sig-.1f);
  real hp=(3.f+math::Strict::tanhf(arg))*.5f,f2=sqrtf(mp.grav*k);
  real fp=math::Strict::powf(f2/sig,hp-1.f);
  if(mp.frozen_p&&a.hp&&!(hp==a.hp[o]&&fp==a.fp[o]&&f2==a.f2[o])) add(a.counts->diff);
  real fac=math::Strict::powf(bb,hp),A=(1.f-fr)*ck,B=A*sm;
  real c=fr*mp.pwcap1,e=c*fac,g=e*fp;
  real bkr=seed*B,bck=seed*kr*sm*(1.f-fr),bfac=seed*f2*fp*c;
  real bfr=seed*f2*fp*fac*mp.pwcap1-seed*kr*sm*ck;
  real bfp=seed*f2*e,bf2=seed*g+bfp*pow_slope(f2/sig,hp-1.f)/sig;
  real bh=bfac*fac*logf(real(bb))+bfp*fp*logf(real(f2/sig));
  real ba=bh*.5f*tanh_slope(arg)*25.76f/sig;
  real bbb=bfac*pow_slope(bb,hp)+slope_root(bb,bfr*.5f*tanh_slope(q)*10.f);
  real bc=bbb/mp.brkd*ef;
  real bst=bck*.00003f*pow_slope(stp/pm,4.f)/pm;
  v.E+=slope_root(z.etot,bst*km); v.uf+=ba*k;
  v.km+=bst*root-bkr*k/square(km); v.sm10+=seed*kr*A;
  v.k[i]+=ba*uf+slope_root(mp.grav*k,bf2)*mp.grav+bkr/km+bc*(inv*cg)*((k*k)+2.f*k*k);
  v.cg[i]+=bc*cube*inv;
  real be=bbb/mp.brkd*(inv*cg*cube);
  for(int d=0;d<z.nd;++d) v.old[i*z.nd+d]+=be*mp.ddir*mp.pi2*sig;
}

// SWAN 41.51 swancom3.ftn:2885-2909 SWIND5 and swancom1.ftn:1619-1642
// PRECOR. Only the selected tuple receives a cotangent.
__device__ inline void pull_swind5(real uf,real k,real sig,real co,int cap,real tmp,real q,int i,SourceBars& v) {
  real a=cap==7?.00552f:.00544f;
  if((tmp*co-(cap==7?.000302f:.00031f))*sig<0) return;
  real bu=q*sig*co*(2.f*.04f*(uf*k/sig)+a)/sig;
  v.uf+=bu*k; v.k[i]+=bu*uf; v.cosdif+=q*sig*tmp;
}

// SWAN 41.51 swancom3.ftn:436-441,466-528.f PRECOR IWIND=2
// uses fixed wind directions and a frozen individual growth predicate.
struct WndBar {
  real alpm=0,alpmd=0,fpm=0,u=0;
  __device__ void alim1d(real al,real k,real cg,real sig,real fp,real b,int i,SourceBars& v) {
    real cube=k*k*k,den=2.f*cube*cg,one=al/den;
    real r=fp/sig;
    bool clipped=2.f<r;
    if(clipped) r=2.f;
    real r2=r*r,arg=-1.25f*(r2*r2);
    real bo=b/sig*math::Strict::expf(arg),bd=-bo*al/square(den);
    alpm+=bo/den;
    v.cg[i]+=bd*(2.f*cube);
    v.k[i]+=bd*cg*2.f*((k*k)+2.f*k*k);
    if(!clipped) fpm+=b/sig*one*expf(real(arg))*(-1.25f)*(2.f*r2)*(2.f*r)/sig;
  }

  __device__ real bin(const M1PosParams& mp,const Slot& z,const Data& a,int p,int d,int i,
             real wind,real co,real br,real bd,real bl,SourceBars& v) {
    int j=i*z.nd+d;
    real sig=a.sig[i],k=a.k[p*z.nf+i],ac=z.old[j],twopi=2.f*mp.pi;
    real facta=mp.pwind1*mp.pi*(mp.pwind9*mp.pwind9)*(mp.pwind11*mp.pwind11)/(mp.grav*mp.grav);
    auto& c=z.terms[j];
    if(c.grow) {
      if(sig>=.7f*a.sigpkd[p]) {
        real wc=wind*co,sqwc=wc*wc;
        if(facta*(sqwc*sqwc)/(sig*twopi)>=0) {
          real b=br/(sig*twopi)*facta*(2.f*sqwc)*(2.f*wc);
          u+=b*co; v.cosdif+=b*wind;
        }
      }
      real inv=k/sig,arg=(wind*inv)*co-mp.pwind3,factb=mp.pwind2*mp.pwind9*sig/twopi;
      if(arg>=0) {
        v.old[j]+=br*(factb*arg*5.f);
        real b=br*ac*5.f*factb*co;
        u+=b*inv; v.k[i]+=b*wind/sig;
        v.cosdif+=br*ac*5.f*factb*(wind*inv);
      }
    } else if(ac>0&&co>=0) {
      real den=mp.pwind4*mp.grav*(twopi*twopi),tau=((sig*sig)*wind*co)/den;
      u+=(bd+br*c.alim)/den*co*(sig*sig);
      v.cosdif+=(bd+br*c.alim)/den*((sig*sig)*wind);
      bl+=br*tau;
    }
    return bl;
  }

  // WINDP2 swancom3.ftn:1300-1333 and WNDPAR ALPM :396-408.f
  __device__ void finish(const M1PosParams& mp,Slot& z,const Data& a,
              int p,const M1PosWPoint& wp,SourceBars& v) {
    real fr=mp.frinth,wind=wp.wind10[0],w2=wind*wind,w4=w2*w2,E=z.etotw;
    real gg=mp.grav*mp.grav,x=gg*E/w4,ed=min(mp.pwind10,x);
    ed=max(ed,1.e-25f);
    real alpha=mp.pwind5*math::Strict::powf(1.f/ed,mp.pwind6abs);
    real be=0;
    if(!(max(alpha,a.alpmd[p])>.155f)) {
      if(a.alpmd[p]>max(.0081f,alpha)) alpmd+=alpm;
      else if(alpha>=.0081f&&x<=mp.pwind10&&x>=1.e-25f) {
        real bx=-alpm*mp.pwind5*pow_slope(1.f/ed,mp.pwind6abs)/square(ed);
        be+=bx/w4*gg;
        u-=bx*(gg*E)/square(w4)*(2.f*w2)*(2.f*wind);
      }
    }
    z.betotw=be;
    if(z.crossed) {
      real sig=a.sig[z.start];
      fpm-=be*z.f[z.start].wind*mp.ddir*(sig*sig)*mp.frintf/(fr-1.f/fr)/sig*.7f;
    }
    v.fpm+=fpm; v.wind10+=u;
  }
};
// SWAN 41.51 swancom3.ftn:1867 SWIND3, swancom2.ftn:2453-2511 SWCAP.
__device__ inline void pull_swind3(const M1PosParams& mp,real uf,real k,real sig,real co,real old,
                        real br,int i,int j,SourceBars& w) {
  real c=.25f*mp.pwind9,u=28.f*uf,x=k/sig,pr=c*((u*x)*co-1.f)*sig;
  if(pr<=0) return;
  w.old[j]+=br*pr;
  real q=br*old*sig*c;
  w.uf+=q*co*x*28.f;
  w.k[i]+=q*co*u/sig;
  w.cosdif+=q*(u*x);
}
__device__ inline void pull_wcap1(const Slot& z,const Data& a,const M1PosParams& mp,
                       int p,int i,real b,SourceBars& w) {
  if(!b) return;
  real k=a.k[p*z.nf+i],km=z.mw.km_wam,sm=z.mw.sigm_10;
  real root=sqrtf(z.etot),pm=sqrtf(mp.pwcap2),arg=(km*root)/pm,n=2.f*mp.pwcap9;
  real term=math::Strict::powf(arg,n),r=k/km;
  real c=mp.pwcap1*((1.f-mp.pwcap10)+mp.pwcap10*math::Strict::powf(r,mp.pwcap11));
  real bt=b*r*sm*c;
  real br=b*(c*term*sm)+b*r*sm*term*mp.pwcap1*mp.pwcap10*pow_slope(r,mp.pwcap11);
  real bs=bt*pow_slope(arg,n)/pm;
  w.sm10+=b*r*(c*term);
  w.k[i]+=br/km;
  w.km+=bs*root-br*k/square(km);
  w.E+=slope_root(z.etot,bs*km);
}
// SWAN 41.51 swancom4.ftn:3937-4105 SWLTA. First reverse the signed
// matrix split and the two upper-frequency stencils. Then undo the two
// positive-arm source products and their distinct directional averages.
__device__ inline void pull_lta(const Slot& z,const Data& a,const Data& b,
                     int p,int L,int N,const real* bp,const real* bn,SourceBars& v,const Bars& tab) {
  auto& t=b.next.triad;
  int D=z.nd,m=z.nf;
  auto sig=a.sig,q=a.qtl2+2*p*m;
  auto bq=tab.lta+2*p*m;
  real sb=math::Strict::sinf(-z.biph);
  real bsin=0;
  auto bar=z.aux;
  for(int r=0;r<N;++r) {
    int ii=L+r,d=dir(L,r,D);
    for(int i=0;i<2*t.lta_rows;++i) bar[i]=0;
    for(int i=0;i<m;++i) {
      int bin=i*D+d;
      auto term=[&](int n) {
        auto sa=(n?z.lta.sa3:z.lta.sa)+bin;
        return 2.f*(t.wisp[n]*sa[t.isp1[n]*D]+t.wisp1[n]*sa[t.isp[n]*D]);
      };
      real h=z.lta.sa[bin]-term(0)+z.lta.sa3[bin]-term(1);
      real cg=a.cg[p*m+i],stri=cg*h,sp=sig[i]*2.f*t.pi,den=z.old[bin]*sp;
      real bs;
      if(stri>0) bs=bp[bin]/sp;
      else {
        bs=-bn[bin]/max(den,1.e-18f);
        if(den>1.e-18f) v.old[bin]+=bn[bin]*stri/square(den)*sp;
      }
      v.cg[i]+=bs*h;
      for(int n=0;n<2;++n) {
        auto dst=bar+n*t.lta_rows+i;
        dst[0]+=bs*cg;
        dst[t.isp1[n]]-=bs*cg*2.f*t.wisp[n];
        dst[t.isp[n]]-=bs*cg*2.f*t.wisp1[n];
      }
    }
    int lo=t.idw==-1?1:ii-t.idw,hi=t.idw==-1?D:ii+t.idw;
    if(!t.fulcir) { lo=max(lo,1); hi=min(hi,D); }
    auto E=[&](int i,bool avg) {
      real u=0;
      if(avg) for(int j=lo;j<=hi;++j) u+=z.old[i*D+phys::w_wrap(j,D)];
      else u=z.old[i*D+d];
      u=u*2.f*t.pi*sig[i];
      return avg&&t.idw?u*t.ddir:u;
    };
    auto send=[&](int i,real be,real bed) {
      v.old[i*D+d]+=be*sig[i]*t.pi*2.f;
      for(int j=lo;j<=hi;++j)
        v.old[i*D+phys::w_wrap(j,D)]+=bed*(t.idw?t.ddir:1.f)*sig[i]*t.pi*2.f;
    };
    for(int i=0;i<m;++i) {
      auto interp=[&](int n,bool avg) {
        return i+1>-t.ism1[n]?t.wism[n]*E(i+t.ism1[n],avg)+t.wism1[n]*E(i+t.ism[n],avg):0.f;
      };
      auto back=[&](int n,real be,real bed) {
        if(i+1>-t.ism1[n]) {
          send(i+t.ism1[n],be*t.wism[n],bed*t.wism[n]);
          send(i+t.ism[n],be*t.wism1[n],bed*t.wism1[n]);
        }
      };
      real e=E(i,false),ed=E(i,true);
      if(z.lta.sa[i*D+d]>0) {
        real u=interp(0,false),ud=interp(0,true);
        real bf=bar[i]*(ud*(u-e)-ed*u),bh=bar[i]*(q[i]*sb);
        bq[i]+=bf*sb; bsin+=bf*q[i];
        send(i,-bh*ud,-bh*u);
        back(0,bh*ud-bh*ed,bh*(u-e));
      }
      if(z.lta.sa3[i*D+d]>0) {
        real u=interp(2,false),ud=interp(2,true),w=interp(1,false),wd=interp(1,true);
        real h=.5f*(u*wd+ud*w)-.5f*(e*wd+ed*w)-.5f*(u*ed+ud*e);
        real by=bar[i+t.lta_rows],bf=by*h,bh=by*(q[m+i]*sb)*.5f;
        bq[m+i]+=bf*sb; bsin+=bf*q[m+i];
        send(i,-bh*wd-bh*ud,-bh*w-bh*u);
        back(1,bh*ud-bh*ed,bh*u-bh*e);
        back(2,bh*wd-bh*ed,bh*w-bh*e);
      }
    }
  }
  v.biph-=bsin*cosf(real(-z.biph));
}

// SWAN 41.51 swancom3.ftn:354-528 PRECOR, :1867 SWIND3, :2885 SWIND5.
// Each frequency reduces directions privately. Only the leader commits
// the common scalars, including any aliased USTAR column.
template<bool Fast=false>
__device__ inline void sources(Slot& z,const Data& a,const M1PosParams& mp,
                               const TTaskGeom& g,int s,int L,int N) {
  BlockLane lane;
  int p=g.k[0]-1,D=z.nd,m=z.nf;
  auto& v=a.bars;
  auto& out=v.param[p];
  auto& bw=out.wind;
  auto& moment=z.moment;
  auto col=[&](int c)->real& {return v.x.col[c*a.npoint+p];};
  real uf=mp.iwind?a.wpt[p].ufric[mp.wvar]:0;
  real wind=mp.iwind?a.wpt[p].wind10[0]:0,dep=a.dep[p];
  lane.for_bins(m,[&](int i) {
      auto& part=z.partial[i];
      SourceBars w{z.bo,z.bcg,z.bk};
      z.bcg[i]=z.bk[i]=0;
      WndBar windbar;
      int o=p*m+i;
      real bc=0,ba=0;
      for(int r=0;r<N;++r) {
        int d=dir(L,r,D),j=i*D+d;
        const auto& row=z.br[i*z.W+r];
        Diagnostic c=(!Fast&&mp.ladds)?z.diag[j]:Diagnostic{};
        if constexpr(!Fast) if(z.lta.active) { z.bp[j]=row.r+c.r0t; z.bn[j]=row.d-c.r1t; }
        bc+=row.d+c.wcap;
        if(!mp.iwind) continue;
        w.cosdif=0;
        real br=row.r+c.g0,bd=row.d-c.g1;
        const auto& wp=a.wpt[p];
        real co=a.ecos[d]*wp.ctw+a.esin[d]*wp.stw;
        bool in=phys::w_in_range(d,wp.idwmin,wp.idwmax,D);
        if constexpr(!Fast) {
          if(mp.iwind==2) {
            real q=windbar.bin(mp,z,a,p,d,i,wind,co,br,bd,z.lim[j],w);
            if(in) {
              real bdd=q*z.f[i].alim;
              if(mp.dirdis_pow) {
                ba+=q*a.dirdis[p*D+d];
                if(bdd&&co==0) add(a.counts->nondiff);
                if(bdd&&co>0) w.cosdif+=bdd*.434917f*.6f*powf(co,.6f-1.f);
              } else {
                ba+=q*(2.f/mp.pi*(co*co));
                w.cosdif+=bdd*(2.f/mp.pi)*2.f*co;
              }
            }
          } else if(in&&mp.iwind==3) {
            pull_swind3(mp,uf,a.k[o],a.sig[i],co,z.old[j],br,i,j,w);
          } else if(in) {
            real tmp=z.f[i].wind;
            w.old[j]+=br*phys::swind5_swineb(tmp,co,a.sig[i],mp.iwcap);
            pull_swind5(uf,a.k[o],a.sig[i],co,mp.iwcap,tmp,br*z.old[j],i,w);
          }
        } else if(in) {
          real tmp=z.f[i].wind;
          w.old[j]+=br*phys::swind5_swineb(tmp,co,a.sig[i],mp.iwcap);
          pull_swind5(uf,a.k[o],a.sig[i],co,mp.iwcap,tmp,br*z.old[j],i,w);
        }
        part.ct+=w.cosdif*a.ecos[d]; part.st+=w.cosdif*a.esin[d];
      }
      if constexpr(!Fast) {
        if(mp.iwind==2)
          windbar.alim1d(z.alpm,a.k[o],a.cg[o],a.sig[i],a.sigpkd[p],ba,i,w);
        else if(mp.iwcap&&phys::swcap7_active(z.etot,z.mw,false)) {
          if(mp.iwcap==7) pull_wcap7(z,a,mp,p,i,uf,bc,w);
          else pull_wcap1(z,a,mp,p,i,bc,w);
        }
      } else if(mp.iwcap&&phys::swcap7_active(z.etot,z.mw,false)) {
        pull_wcap7(z,a,mp,p,i,uf,bc,w);
      }

      part.km=w.km; part.sm10=w.sm10; part.E=w.E; part.uf=w.uf;
      if constexpr(!Fast) { part.alpm=windbar.alpm; part.fpm=windbar.fpm; part.u=windbar.u; }
  });
  lane.barrier();
  if(z.dcta.active) dcta_bar(z,a,p,L,N);
  if(lane.leader()) {
    int us=mp.tgt[kM1TgtUSTAR];
    if(us>=kNumCols) { bw.uf[mp.wvar]+=col(us); col(us)=0; }
    WndBar windbar;
    SourceBars w{z.bo,z.bcg,z.bk};
    Acc km=moment.km_wam,sm10=moment.sm10,energy=moment.E;
    Acc ct=bw.ct,st=bw.st,bu=bw.uf[mp.wvar];
    auto partial=z.partial;
#pragma unroll 4
    for(int i=0;i<m;++i) {
      auto& part=partial[i];
      km+=part.km; sm10+=part.sm10; energy+=part.E;
      ct+=part.ct; st+=part.st; bu+=part.uf;
      if constexpr(!Fast) { windbar.alpm+=part.alpm; windbar.fpm+=part.fpm; windbar.u+=part.u; }
    }
    moment.km_wam=km; moment.sm10=sm10; moment.E=energy;
    bw.ct=ct; bw.st=st; bw.uf[mp.wvar]=bu;
    if constexpr(!Fast) if(mp.iwind==2) {
      windbar.finish(mp,z,a,p,a.wpt[p],w);
      out.fpm+=windbar.fpm; out.alpmd+=windbar.alpmd; bw.speed+=w.wind10;
    }
    if constexpr(!Fast) if(z.lta.active) pull_lta(z,a,a,p,L,N,z.bp,z.bn,w,v);
    out.depth+=w.dep; moment.sigm01+=w.sigm;
    // swancom1.ftn SINTGRL. Later sweeps can read the stored BIPH.
    if(mp.itriad) {
    col(kColBIPH)+=w.biph;
    if(!s || (s==1&&g.ix==1) || (s==2&&g.iy==1) || (s==3&&g.ix==mp.mxc&&g.iy==1)) {
      if(z.urs!=0) {
        float c=mp.triad.ptriad[3],u=z.urs,sm=z.mw.sigm01;
        Acc bu=col(kColURSELL)-col(kColBIPH)*(.5f*mp.triad.pi)*(1/sq(cosh(Acc(c/u))))*c/sq(u);
        float hs=z.etot>1.e-20f?4.f*sqrtf(z.etot):0.f;
        float g0=2.82842708f*(sm*sm),den=g0*(dep*dep);
        Acc bd=-bu*(mp.grav*hs)/sq(den);
        col(kColHS)+=bu/den*mp.grav;
        moment.sigm01+=bd*(dep*dep)*2.82842708f*Acc(2.)*sm;
        out.depth+=bd*g0*Acc(2.)*dep;
      } else if(col(kColBIPH)||col(kColURSELL)) add(a.counts->nondiff);
      col(kColURSELL)=col(kColBIPH)=Acc(0.);
    }
    }
  }
  lane.barrier();
  lane.for_bins(m,[&](int i) {
    v.k[p*m+i]+=z.bk[i]; v.cg[p*m+i]+=z.bcg[i];
    if constexpr(!Fast) if(mp.iwind==2&&i>=z.start) {
      real sig=a.sig[i],s=i==z.start?z.facint*mp.frintf:mp.frintf;
      real ba=z.betotw*(s*(sig*sig)*mp.ddir);
      if(i==m-1) ba+=z.betotw*(mp.pwtail6*(sig*sig)*mp.ddir);
      for(int r=a.wpt[p].idwmin;r<=a.wpt[p].idwmax;++r)
        z.bo[i*D+phys::w_wrap(r,D)]+=ba;
    }
  });
  lane.barrier();
}
} // namespace swg::adj::gpu
