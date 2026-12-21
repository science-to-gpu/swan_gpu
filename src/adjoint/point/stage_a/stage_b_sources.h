#pragma once
#include "adjoint/point/stage_a/moments.h"

// CPU Stage B source-block pullbacks.
namespace swg::adj {
struct SourceBars {
  std::vector<double> old,cg,k;
  double dep=0,sigm=0,biph=0,km=0,E=0,sm10=0,uf=0,wind10=0,cosdif=0,alim=0,fpm=0;
  explicit SourceBars(int D,int m): old(D*m),cg(m),k(m) {}
};
inline double pow_slope(float x,float y) { return double(y)*std::pow(double(x),double(y)-1.); }
inline double tanh_slope(float x) { return 1./sq(std::cosh(double(x))); }

// SWAN 41.51 swancom4.ftn:3630-3700 FAC3WW. Transpose the executed
// continued fraction with its rounded denominators, including K3 interpolation.
inline void pull_qtl(const M1PosTables& b,const Tables<float>& a,int p,const double* bq,SourceBars& v) {
  const auto& t=b.base.triad;
  int m=b.t.msc,M=t.msc4d;
  auto k=&a.k[p*m],cg=&a.cg[p*m];
  float dep=a.dep[p],power=t.ptriad[1];
  for(int j=0;j<M;++j) {
    int l=b.pair_is1[j],h=b.pair_is2[j],r=int(a.qtl1[j+M]);
    if(!r) continue;
    float w=a.qtl1[j],k3=(1.f-w)*k[r-1]+w*k[r];
    float km=(k[l]+k[h]+k3)/3.f,x=km*dep,u=x*x;
    float d[6]={0,0,0,0,0,11};
    for(int z=4;z>=0;--z) d[z]=float(1+2*z)+u/d[z+1];
    float ft=1.f/(x>6?x:d[0]),f2=ft*ft,f4=f2*f2;
    double bf4=0;
    for(int z=0;z<2;++z) {
      int i=z?h:l;
      float kp=ops<float>::powf(k[i],power);
      double q=bq[j+z*M];
      bf4+=q*kp*cg[i]; v.cg[i]+=q*kp*f4;
      v.k[i]+=q*(f4*cg[i])*pow_slope(k[i],power);
    }
    double bf=bf4*2.*f2*2.*ft,bx=0;
    if(x>6) bx=-bf/sq(x);
    else {
      double bd=-bf/sq(d[0]),bu=0;
      for(int z=0;z<5;++z) {
        bu+=bd/d[z+1];
        bd=-bd*u/sq(d[z+1]);
      }
      bx=2.*x*bu;
    }
    v.dep+=bx*km;
    double bk=bx*dep/3.;
    v.k[l]+=bk; v.k[h]+=bk; v.k[r-1]+=bk*(1.f-w); v.k[r]+=bk*w;
  }
}

// swancom4.ftn:4306-4399 DCTA. The two uses of each directed pair
// accumulate to one STRI cotangent before withdrawing E1, E2 and E3.
inline void pull_dcta(const Point<float>& z,const Tables<float>& a,const M1PosTables& b,
                      int p,int L,int N,const double* bp,const double* bn,SourceBars& v) {
  auto& t=b.base.triad;
  int D=z.nd,m=z.nf,M=t.msc4d;
  require(z.dcta.active&&N<=D,"DCTA inactive or wrapped twice");
  auto& s=z.dcta;
  auto sig=a.sig.data(),q1=a.qtl1.data(),q2=a.qtl2.data()+p*2*M;
  std::vector<double> bq(2*M),san(m),sap(m);
  double beta=0;
  for(int r=0;r<N;++r) {
    int d=dir(L,r,D);
    auto E=[&](int i){return z.old[i*D+d]*sig[i];};
    for(int i=0;i<m;++i) {
      int j=i*D+d;
      float cg=a.cg[p*m+i],u=s.beta*cg,den=std::max(1.e-18f,z.old[j]);
      double q=bn[j]/den;
      if(z.old[j]>=1.e-18f) v.old[j]-=bn[j]*(u*s.san[j])/sq(den);
      double bu=bp[j]*s.sap[j]+q*s.san[j];
      beta+=bu*cg; v.cg[i]+=bu*s.beta;
      san[i]=q*u; sap[i]=bp[j]*u;
    }
    for(int j=0;j<M;++j) {
      int l=b.pair_is1[j],h=b.pair_is2[j];
      if(!(sig[h]-sig[l]>sig[0])) continue;
      int k=int(q1[j+M])-1;
      float w=q1[j],e3=(1.f-w)*E(k)+w*E(k+1);
      double b1=(san[l]*sig[h]+sap[h]*sig[l])*t.frintf;
      double b2=(sap[l]*sig[h]+san[h]*sig[l])*t.frintf;
      v.old[l*D+d]+=b1*(q2[j]*e3)*sig[l];
      v.old[h*D+d]+=b2*(q2[M+j]*e3)*sig[h];
      bq[j]+=b1*E(l)*e3; bq[j+M]+=b2*E(h)*e3;
      double be=b1*E(l)*q2[j]+b2*E(h)*q2[j+M];
      v.old[k*D+d]+=be*(1.f-w)*sig[k];
      v.old[(k+1)*D+d]+=be*w*sig[k+1];
    }
  }
  pull_qtl(b,a,p,bq.data(),v);
  float sm=z.mw.sigm01,dep=a.dep[p],root=std::sqrt(t.grav*dep),km=sm/root;
  float ft=dep*sm,f2=ft*ft,u=t.ptriad[0]/f2,sinb=ops<float>::sinf(-z.biph),power=2.f-t.ptriad[1];
  double bu=beta*ops<float>::powf(km,power);
  double bkm=beta*(u*sinb)*pow_slope(km,power);
  double bft=-bu*sinb*t.ptriad[0]/sq(f2)*2.*ft;
  v.biph-=bu*u*std::cos(double(-z.biph));
  v.sigm+=bft*dep+bkm/root;
  v.dep+=bft*sm+sqrt_bar(t.grav*dep,-bkm*sm/sq(root))*t.grav;
}

// swancom2.ftn:2556-2592 WESTH. hp,fp,f2 always route to their table
// inputs, including the frozen-P arm. Reject a live zero BB.
inline void pull_wcap7(const Point<float>& z,const Tables<float>& a,const M1PosParams& mp,
                       int p,int i,float uf,double seed,SourceBars& v) {
  if(!seed) return;
  int o=p*z.nf+i;
  float k=a.k[o],sig=a.sig[i],cg=a.cg[o],km=z.mw.km_wam,sm=z.mw.sigm_10;
  float kr=k/km,root=std::sqrt(z.etot),pm=std::sqrt(.00302f),stp=km*root;
  float ck=.00003f*ops<float>::powf(stp/pm,4.f),ef=0;
  for(int d=0;d<z.nd;++d) ef+=z.old[i*z.nd+d]*sig*mp.pi2*mp.ddir;
  float inv=1.f/mp.pi2,cube=k*k*k,b=inv*cg*cube*ef,bb=b/mp.brkd;
  differentiable(bb>0,"WESTH live singularity");
  float q=10.f*(std::sqrt(bb)-1.f),fr=.5f*(1.f+ops<float>::tanhf(q));
  float arg=25.76f*(uf*k/sig-.1f);
  float hp=(3.f+ops<float>::tanhf(arg))*.5f,f2=std::sqrt(mp.grav*k);
  float fp=ops<float>::powf(f2/sig,hp-1.f);
  if(mp.frozen_p) require(hp==a.hp[o]&&fp==a.fp[o]&&f2==a.f2[o],"frozen P drift");
  float fac=ops<float>::powf(bb,hp),A=(1.f-fr)*ck,B=A*sm;
  float c=fr*mp.pwcap1,e=c*fac,g=e*fp;
  double bkr=seed*B,bck=seed*kr*sm*(1.f-fr),bfac=seed*f2*fp*c;
  double bfr=seed*f2*fp*fac*mp.pwcap1-seed*kr*sm*ck;
  double bfp=seed*f2*e,bf2=seed*g+bfp*pow_slope(f2/sig,hp-1.f)/sig;
  double bh=bfac*std::pow(double(bb),hp)*std::log(double(bb))
           +bfp*std::pow(double(f2/sig),hp-1.f)*std::log(double(f2/sig));
  double ba=bh*.5*tanh_slope(arg)*25.76f/sig;
  double bbb=bfac*pow_slope(bb,hp)+sqrt_bar(bb,bfr*.5*tanh_slope(q)*10.);
  double bc=bbb/mp.brkd*ef;
  double bst=bck*.00003f*pow_slope(stp/pm,4.f)/pm;
  v.E+=sqrt_bar(z.etot,bst*km); v.uf+=ba*k;
  v.km+=bst*root-bkr*k/sq(km); v.sm10+=seed*kr*A;
  v.k[i]+=ba*uf+sqrt_bar(mp.grav*k,bf2)*mp.grav+bkr/km+bc*(inv*cg)*((k*k)+2.*k*k);
  v.cg[i]+=bc*cube*inv;
  double be=bbb/mp.brkd*(inv*cg*cube);
  for(int d=0;d<z.nd;++d) v.old[i*z.nd+d]+=be*mp.ddir*mp.pi2*sig;
}

// SWAN 41.51 swancom3.ftn:2885-2909 SWIND5 and swancom1.ftn:1619-1642
// PRECOR. Only the selected tuple receives a cotangent.
inline void pull_swind5(float uf,float k,float sig,float co,int cap,double q,int i,SourceBars& v) {
  float a=cap==7?.00552f:.00544f;
  float tmp=Sources<float>::swind5_temp3(uf,k,sig,cap);
  if((tmp*co-(cap==7?.000302f:.00031f))*sig<0) return;
  double bu=q*sig*co*(2.*.04f*(uf*k/sig)+a)/sig;
  v.uf+=bu*k; v.k[i]+=bu*uf; v.cosdif+=q*sig*tmp;
}

struct PrecorBar { double pn20=0,pn30=0; };
inline PrecorBar pull_precor(bool precor,int k,PrecorBar current) {
  return precor&&k==1?PrecorBar{}:current;
}
} // namespace swg::adj

namespace swg::adj {
// SWAN 41.51 swancom3.ftn:436-441,466-528. PRECOR IWIND=2
// uses fixed wind directions and a frozen individual growth predicate.
struct WndBar {
  double alpm=0,alpmd=0,fpm=0,u=0;
  void alim1d(float al,float k,float cg,float sig,float fp,double b,int i,SourceBars& v) {
    float cube=k*k*k,den=2.f*cube*cg,one=al/den;
    float r=fp/sig;
    bool clipped=2.f<r;
    if(clipped) r=2.f;
    float r2=r*r,arg=-1.25f*(r2*r2);
    double bo=b/sig*ops<float>::expf(arg),bd=-bo*al/sq(den);
    alpm+=bo/den;
    v.cg[i]+=bd*(2.f*cube);
    v.k[i]+=bd*cg*2.*((k*k)+2.*k*k);
    if(!clipped) fpm+=b/sig*one*std::exp(double(arg))*(-1.25)*(2.*r2)*(2.*r)/sig;
  }

  double bin(const M1PosParams& mp,const Point<float>& z,const Tables<float>& a,int p,int d,int i,
             float wind,float co,double br,double bd,double bl,SourceBars& v) {
    int j=i*z.nd+d;
    float sig=a.sig[i],k=a.k[p*z.nf+i],ac=z.old[j],twopi=2.f*mp.pi;
    float facta=mp.pwind1*mp.pi*(mp.pwind9*mp.pwind9)*(mp.pwind11*mp.pwind11)/(mp.grav*mp.grav);
    auto& c=z.terms[j];
    if(c.grow) {
      if(sig>=.7f*a.sigpkd[p]) {
        float wc=wind*co,sqwc=wc*wc;
        if(facta*(sqwc*sqwc)/(sig*twopi)>=0) {
          double b=br/(sig*twopi)*facta*(2.*sqwc)*(2.*wc);
          u+=b*co; v.cosdif+=b*wind;
        }
      }
      float inv=k/sig,arg=(wind*inv)*co-mp.pwind3,factb=mp.pwind2*mp.pwind9*sig/twopi;
      if(arg>=0) {
        v.old[j]+=br*(factb*arg*5.f);
        double b=br*ac*5.*factb*co;
        u+=b*inv; v.k[i]+=b*wind/sig;
        v.cosdif+=br*ac*5.*factb*(wind*inv);
      }
    } else if(ac>0&&co>=0) {
      float den=mp.pwind4*mp.grav*(twopi*twopi),tau=((sig*sig)*wind*co)/den;
      u+=(bd+br*c.alim)/den*co*(sig*sig);
      v.cosdif+=(bd+br*c.alim)/den*((sig*sig)*wind);
      bl+=br*tau;
    }
    return bl;
  }

  // WINDP2 swancom3.ftn:1300-1333 and WNDPAR ALPM :396-408.
  void finish(const M1PosParams& mp,const Point<float>& z,const Tables<float>& a,
              int p,const M1PosWPoint& wp,SourceBars& v) {
    int D=z.nd,m=z.nf;
    float fp=a.sigpkd[p],fr=mp.frinth,wind=wp.wind10[0],w2=wind*wind,w4=w2*w2;
    auto own=[&](int d,int i){return z.old[i*D+d];};
    float E=Sources<float>::windp2_etotw(own,a.sig.data(),m,D,wp.idwmin,wp.idwmax,fp,
                                          fr,mp.frintf,mp.ddir,mp.pwtail6);
    float gg=mp.grav*mp.grav,x=gg*E/w4,ed=std::min(mp.pwind10,x);
    ed=std::max(ed,1.e-25f);
    float alpha=mp.pwind5*ops<float>::powf(1.f/ed,mp.pwind6abs);
    double be=0;
    if(!(std::max(alpha,a.alpmd[p])>.155f)) {
      if(a.alpmd[p]>std::max(.0081f,alpha)) alpmd+=alpm;
      else if(alpha>=.0081f&&x<=mp.pwind10&&x>=1.e-25f) {
        double bx=-alpm*mp.pwind5*pow_slope(1.f/ed,mp.pwind6abs)/sq(ed);
        be+=bx/w4*gg;
        u-=bx*(gg*E)/sq(w4)*(2.*w2)*(2.*wind);
      }
    }
    int start=m-1;
    float f=0,den=fr-1.f/fr;
    bool hit=false;
    for(int i=0;i<m;++i) if(fr*a.sig[i]>.7f*fp) {
      f=(fr-.7f*fp/a.sig[i])/den; start=i; hit=true; break;
    }
    for(int i=start;i<m;++i) {
      float sig=a.sig[i],at=0;
      float c=i==start?f*mp.frintf*(sig*sig)*mp.ddir:mp.frintf*(sig*sig)*mp.ddir;
      double ba=be*c;
      if(i==m-1) ba+=be*(mp.pwtail6*(sig*sig)*mp.ddir);
      for(int r=wp.idwmin;r<=wp.idwmax;++r) {
        int d=Sources<float>::w_wrap(r,D);
        at+=own(d,i); v.old[i*D+d]+=ba;
      }
      if(hit&&i==start) fpm-=be*at*mp.ddir*(sig*sig)*mp.frintf/den/sig*.7f;
    }
    v.fpm+=fpm; v.wind10+=u;
  }
};
} // namespace swg::adj
