#pragma once
#include "adjoint/point/stage_a/stage_b_sources.h"
#include "adjoint/point/stage_a/pull.h"
#include "adjoint/point/stage_b/komen.h"
#include "adjoint/point/stage_b/lta.h"

namespace swg::adj {
// Source cotangents are accumulated per point before the final table pull.
struct DiagnosticBar { double s0,s1,bot,t01,t11,t02,t12,l,u,wcap,g0,g1,r0t,r1t; };
inline void guard_ursell(double biph,double ursell) {
  differentiable(!biph&&!ursell,"live zero Ursell");
}
struct DepthSources {
  SourceBars w;
  std::vector<double> bp,bn,lim;
  DepthSources(int D,int m):w(D,m),bp(D*m),bn(D*m),lim(D*m) {}
  void unlimit(const Point<float>& z,const M1PosParams& mp,int L,int N,double* bx) {
    if(mp.iwind!=2) return;
    require(!mp.limiter,"combined wind and PHILIM unsupported");
    for(int r=0;r<N;++r) for(int i=0;i<z.nf;++i) {
      int j=i*z.nd+dir(L,r,z.nd);
      auto& c=z.terms[j];
      bool clipped=c.grow?z.solved[j]>c.alim:z.solved[j]<c.alim;
      lim[j]=clipped?bx[j]:0.;
      if(clipped) bx[j]=0.;
    }
  }

  template<class Column>
  void pull(const Point<float>& z,const Tables<float>& a,const M1PosTables& b,const M1PosParams& mp,
            const TTaskGeom& g,int s,int L,int N,const RowBar<double>* rows,
            const DiagnosticBar* diag,Column col,
            TableBars& v,MomentBar& moment,double* old) {
    const auto& t=b.t;
    int p=g.k[0]-1,D=z.nd,m=z.nf;
    const auto& wp=b.forcing.wpt[p];
    auto& bw=v.wind[p];
    // JUSTAR can alias JPBOT. SINTGRL overwrites that column after WINDP1.
    int us=mp.tgt[kM1TgtUSTAR];
    if(us>=kNumCols) { bw.uf[mp.wvar]+=col(us); col(us)=0.; }
    float uf=wp.ufric[mp.wvar],wind=wp.wind10[0],dep=a.dep[p];
    WndBar windbar;
    w.dep=w.sigm=w.biph=w.km=w.E=w.sm10=w.uf=w.wind10=w.cosdif=w.fpm=0;
    for(auto buf:{&w.old,&w.k,&w.cg}) std::fill(buf->begin(),buf->end(),0.);
    for(int i=0;i<m;++i) {
      int o=p*m+i;
      double bc=0,ba=0;
      for(int r=0;r<N;++r) {
        int d=dir(L,r,D),j=i*D+d;
        const auto& row=rows[i*z.W+r];
        bp[j]=row.r+diag[j].r0t; bn[j]=row.d-diag[j].r1t;
        bc+=row.d+diag[j].wcap;
        if(!mp.iwind) continue;
        w.cosdif=0;
        double br=row.r+diag[j].g0,bd=row.d-diag[j].g1;
        float co=t.ecos[d]*wp.ctw+t.esin[d]*wp.stw;
        bool in=Sources<float>::w_in_range(d,wp.idwmin,wp.idwmax,D);
        if(mp.iwind==2) {
          double q=windbar.bin(mp,z,a,p,d,i,wind,co,br,bd,lim[j],w);
          if(in) {
            double bdd=q*z.f[i].alim;
            if(mp.dirdis_pow) {
              ba+=q*b.forcing.dirdis[p*D+d];
              w.cosdif+=direction_slope(co,bdd);
            } else {
              ba+=q*(2.f/mp.pi*(co*co));
              w.cosdif+=bdd*(2.f/mp.pi)*2.*co;
            }
          }
        } else if(in&&mp.iwind==3) {
          pull_swind3(mp,uf,a.k[o],a.sig[i],co,z.old[j],br,i,j,w);
        } else if(in) {
          float tmp=Sources<float>::swind5_temp3(uf,a.k[o],a.sig[i],mp.iwcap);
          w.old[j]+=br*Sources<float>::swind5_swineb(tmp,co,a.sig[i],mp.iwcap);
          pull_swind5(uf,a.k[o],a.sig[i],co,mp.iwcap,br*z.old[j],i,w);
        }
        bw.ct+=w.cosdif*t.ecos[d]; bw.st+=w.cosdif*t.esin[d];
      }
      if(mp.iwind==2)
        windbar.alim1d(z.alpm,a.k[o],a.cg[o],a.sig[i],a.sigpkd[p],ba,i,w);
      else if(mp.iwcap&&Sources<float>::swcap7_active(z.etot,z.mw,false)) {
        if(mp.iwcap==7) pull_wcap7(z,a,mp,p,i,uf,bc,w);
        else pull_wcap1(z,a,mp,p,i,bc,w);
      }
    }
    if(mp.iwind==2) {
      windbar.finish(mp,z,a,p,wp,w);
      // swancom3.ftn:354-391. Both scalars enter only in
      // PRECOR. Accumulate their cotangents for the final table pass.
      v.fpm[p]+=windbar.fpm; v.alpmd[p]+=windbar.alpmd;
    }
    bw.speed+=w.wind10; bw.uf[mp.wvar]+=w.uf;
    if(z.lta.active) pull_lta(z,a,b,p,L,N,bp.data(),bn.data(),w,v);
    if(z.dcta.active) pull_dcta(z,a,b,p,L,N,bp.data(),bn.data(),w);
    for(int i=0;i<m;++i) { v.k[p*m+i]+=w.k[i]; v.cg[p*m+i]+=w.cg[i]; }
    for(int j=0;j<z.nb;++j) old[j]+=w.old[j];
    v.depth[p]+=w.dep; moment.E+=w.E; moment.sigm01+=w.sigm;
    moment.km_wam+=w.km; moment.sm10+=w.sm10;
    // swancom1.ftn SINTGRL. Later sweeps can read the stored BIPH.
    if(!mp.itriad) return;
    col(kColBIPH)+=w.biph;
    if(!s || (s==1&&g.ix==1) || (s==2&&g.iy==1) || (s==3&&g.ix==mp.mxc&&g.iy==1)) {
      if(z.urs!=0) {
        float c=mp.triad.ptriad[3],u=z.urs,sm=z.mw.sigm01;
        double bu=col(kColURSELL)-col(kColBIPH)*(.5f*mp.triad.pi)*tanh_slope(c/u)*c/sq(u);
        float hs=z.etot>1.e-20f?4.f*std::sqrt(z.etot):0.f;
        float g0=2.82842708f*(sm*sm),den=g0*(dep*dep);
        double bd=-bu*(mp.grav*hs)/sq(den);
        col(kColHS)+=bu/den*mp.grav;
        moment.sigm01+=bd*(dep*dep)*2.82842708f*2.*sm;
        v.depth[p]+=bd*g0*2.*dep;
      } else guard_ursell(col(kColBIPH),col(kColURSELL));
      col(kColURSELL)=col(kColBIPH)=0.;
    }
  }
};
} // namespace swg::adj
