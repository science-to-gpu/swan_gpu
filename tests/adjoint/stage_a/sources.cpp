#include "stage_a/dot.h"
#include "adjoint/point/stage_a/stage_b_sources.h"
namespace a=swg::adj;
namespace swg::adj {
struct Test {
  int count=0,live=0;
  double worst=0;
  void add(Dot d,const char* key) {
    if(!d.scale()) return;
    if(d.error()>1.e-10) std::cerr<<key<<"\n";
    d.check(1.e-10);
    worst=std::max(worst,d.error()); ++count; live+=d.live();
  }
  void report(const char* label) const {
    if(count<8||!live) std::cerr<<label<<" count="<<count<<" live="<<live<<"\n";
    require(count>=8&&live>=1,label);
    std::cout<<",\""<<label<<"\":{\"pairs\":"<<count<<",\"live\":"<<live<<",\"max\":"<<worst<<"}";
  }
};

void stages(Fixture& f) {
  auto& b=f.b;
  auto& t=b.t;
  int m=t.msc,D=t.mdc,n=m*D;
  Noise noise{713140};
  Trace tr;
  Direction vec(t.npoint);
  Tables<float> a(f.in,b,vec,0,tr);
  State<float> scratch(b);
  Point<float> z(b);
  Test dcta,wcap,wind,prec,prewind;
  auto& tc=b.base.triad;
  require(b.base.itriad==5&&b.base.iwind==5&&b.base.iwcap==7&&b.precor,"Stage B fixture");
  using M=Sources<tan>;
  std::vector<tan> q1(a.qtl1.begin(),a.qtl1.end()),q2(2*tc.msc4d),sig(a.sig.begin(),a.sig.end()),
    old(n),k(m),cg(m),temp(m),tri(2*n);
  auto ac=[&](int d,int i){return old[i*D+d];};
  SerialLane lane;
  f.run(2,[&](int it,int s,auto& pre,auto& post){
    auto mp=m1pos_iter_params(b,it,0,true);
    for(int j=0;j<int(t.level_geom[s].size())&&it==1&&prewind.count<24*(s+1);++j) {
      auto& g=t.level_geom[s][j]; auto& st=t.level_state[s][j];
      if(st.flags&(kTDry|kTNoUpwind|kTNoBins)) continue;
      adj_point_primal(b,a,mp,s,j,true,pre,post,scratch,z,tr);
      int p=g.k[0]-1;
      auto& wp=b.forcing.wpt[p];
      auto seed=[&](float x){return tan(x,x*noise());};
      for(int q=0;q<n;++q) old[q]=seed(z.old[q]);
      tan fp=seed(a.sigpkd[p]),alpha=seed(a.alpmd[p]),u=seed(wp.wind10[0]);
      tan E=M::windp2_etotw(ac,sig.data(),m,D,wp.idwmin,wp.idwmax,fp,
                            mp.frinth,mp.frintf,mp.ddir,mp.pwtail6);
      int arms=0;
      tan al=M::wndpar_alpm(E,u,mp.grav,mp.pwind5,mp.pwind6abs,mp.pwind10,alpha,&arms);
      require(al.v==z.alpm,"WNDALP anchor");
      WndBar windbar;
      SourceBars bar(D,m);
      Dot dot;
      float facta=mp.pwind1*mp.pi*(mp.pwind9*mp.pwind9)*(mp.pwind11*mp.pwind11)/(mp.grav*mp.grav);
      for(int i=0;i<m;++i) {
        k[i]=seed(a.k[p*m+i]); cg[i]=seed(a.cg[p*m+i]);
        tan alim=M::wndpar_alim1d(al,k[i],cg[i],sig[i],fp);
        require(alim.v==z.f[i].alim,"ALIM anchor");
        double ba=0;
        for(int r=0;r<=st.idcmax-st.idcmin;++r) {
          int d=dir(st.idcmin,r,D),idx=i*D+d;
          float co=t.ecos[d]*wp.ctw+t.esin[d]*wp.stw;
          float dd=M::w_in_range(d,wp.idwmin,wp.idwmax,D)?b.forcing.dirdis[p*D+d]:0.f;
          auto& bin=z.terms[idx];
          tan lim=alim*dd;
          auto w=M::wndpar_bin(bin.grow,old[idx],lim,co,sig[i],fp,u,k[i],facta,
                2.f*mp.pi,mp.pwind2,mp.pwind3,mp.pwind4,mp.pwind9,mp.grav);
          require(w.exp_.v==bin.g0&&-w.imp_.v==bin.g1&&lim.v==bin.alim,"PRECOR bin anchor");
          bool clipped=bin.grow?z.solved[idx]>bin.alim:z.solved[idx]<bin.alim;
          double bl=clipped?lim.d:0.;
          dot.lhs(w.exp_.d,w.exp_.d); dot.lhs(w.imp_.d,w.imp_.d); dot.lhs(lim.d,bl);
          ba+=dd*windbar.bin(mp,z,a,p,d,i,u.v,co,w.exp_.d,w.imp_.d,bl,bar);
        }
        windbar.alim1d(al.v,k[i].v,cg[i].v,sig[i].v,fp.v,ba,i,bar);
      }
      windbar.finish(mp,z,a,p,wp,bar);
      dot.rhs(fp.d,bar.fpm); dot.rhs(alpha.d,windbar.alpmd); dot.rhs(u.d,bar.wind10);
      for(int i=0;i<m;++i) { dot.rhs(k[i].d,bar.k[i]); dot.rhs(cg[i].d,bar.cg[i]); }
      for(int q=0;q<n;++q) dot.rhs(old[q].d,bar.old[q]);
      prewind.add(dot,"PRECOR_WIND");
    }
    for(int j=0;j<int(t.level_geom[s].size())&&it==2&&dcta.count<24*(s+1);++j) {
      auto& g=t.level_geom[s][j]; auto& st=t.level_state[s][j];
      if(st.flags&(kTDry|kTNoUpwind|kTNoBins)) continue;
      adj_point_primal(b,a,mp,s,j,false,pre,post,scratch,z,tr);
      if(!z.dcta.active||z.etot<=1.e-12f||!Sources<float>::swcap7_active(z.etot,z.mw,false)) continue;
      int p=g.k[0]-1,L=st.idcmin,N=st.idcmax-L+1;
      auto& wp=b.forcing.wpt[p];
      auto seed=[&](float x){return tan(x,x*noise());};
      for(int q=0;q<n;++q) old[q]=seed(z.old[q]);
      for(int i=0;i<m;++i) { k[i]=seed(a.k[p*m+i]); cg[i]=seed(a.cg[p*m+i]); }
      tan dep=seed(a.dep[p]),sm=seed(z.mw.sigm01),biph=seed(z.biph),uf=seed(wp.ufric[mp.wvar]);
      auto common=[&](Dot& dot,const SourceBars& bar) {
        for(int q=0;q<n;++q) dot.rhs(old[q].d,bar.old[q]);
        for(int i=0;i<m;++i) { dot.rhs(k[i].d,bar.k[i]); dot.rhs(cg[i].d,bar.cg[i]); }
      };
      M::dcta_regen_qtl2(lane,m,tc.msc4d,tc.ptriad[1],dep,k.data(),cg.data(),q1.data(),
                         b.pair_is1.data(),b.pair_is2.data(),temp.data(),q2.data());
      M::DctaPrepared prep;
      M::dcta_prepare_with_qtl2(lane,tc,D,m,ac,sig.data(),q1.data(),q2.data(),sm,z.urs,biph,dep,
                                L,st.idcmax,tri.data(),&prep);
      SourceBars bar(D,m);
      Dot dot;
      std::vector<double> bp(n),bn(n);
      for(int i=0;i<m;++i) for(int r=0;r<N;++r) {
        int d=dir(L,r,D),idx=i*D+d;
        tan ra,da,r0,r1;
        M::dcta_bin(prep,D,d,i,cg[i],old[idx],ra,da,r0,r1);
        require(r0.v==z.terms[idx].r0t&&r1.v==z.terms[idx].r1t,"DCTA anchor");
        bp[idx]=ra.d; bn[idx]=da.d;
        dot.lhs(ra.d,bp[idx]); dot.lhs(da.d,bn[idx]);
      }
      pull_dcta(z,a,b,p,L,N,bp.data(),bn.data(),bar);
      common(dot,bar); dot.rhs(dep.d,bar.dep); dot.rhs(biph.d,bar.biph); dot.rhs(sm.d,bar.sigm);
      dcta.add(dot,"DCTA");

      SourceBars cap(D,m); Dot dc;
      M::WMoments w{};
      w.km_wam=seed(z.mw.km_wam); w.sigm_10=seed(z.mw.sigm_10);
      tan E=seed(z.etot);
      for(int i=0;i<m;++i) {
        tan r=M::swcap7_wcap(ac,i,D,sig[i],k[i],cg[i],uf,E,w,mp.pi2,mp.ddir,mp.grav,
                             mp.pwcap1,mp.brkd,false,0,0,0);
        require(r.v==z.f[i].cap,"WESTH anchor");
        dc.lhs(r.d,r.d);
        pull_wcap7(z,a,mp,p,i,uf.v,r.d,cap);
      }
      common(dc,cap); dc.rhs(E.d,cap.E); dc.rhs(w.km_wam.d,cap.km);
      dc.rhs(w.sigm_10.d,cap.sm10); dc.rhs(uf.d,cap.uf);
      wcap.add(dc,"WCAP7");
      for(int r=0;r<N;++r) {
        int d=dir(L,r,D);
        if(!M::w_in_range(d,wp.idwmin,wp.idwmax,D)) continue;
        tan co=seed(t.ecos[d]*wp.ctw+t.esin[d]*wp.stw);
        SourceBars bw(D,m); Dot dw;
        for(int i=0;i<m;++i) {
          tan tmp=M::swind5_temp3(uf,k[i],sig[i],mp.iwcap);
          tan q=M::swind5_swineb(tmp,co,sig[i],mp.iwcap);
          require((q*old[i*D+d]).v==z.terms[i*D+d].g0,"SWIND5 anchor");
          dw.lhs(q.d,q.d);
          pull_swind5(uf.v,k[i].v,sig[i].v,co.v,mp.iwcap,q.d,i,bw);
        }
        dw.rhs(co.d,bw.cosdif); dw.rhs(uf.d,bw.uf); common(dw,bw);
        wind.add(dw,"SWIND5");
      }
    }
  });
  for(int j=0;j<16;++j) {
    tan pn20(b.precor_saved.pn20,noise()),pn30(b.precor_saved.pn30,noise());
    Dot dp;
    for(int it:{1,2}) {
      auto mp=m1pos_iter_params(b,it,0,true);
      tan u=it==1?tan(1.e22f):pn20,v=it==1?tan(0):pn30;
      require(u.v==mp.pn20&&v.v==mp.pn30&&mp.iwind==(it==1?2:5)&&mp.iwcap==(it==1?0:7)
              &&mp.iquad==(it==1?0:b.base.iquad),"PRECOR tuple");
      PrecorBar q{noise(),noise()};
      auto r=pull_precor(true,it,q);
      dp.lhs(u.d,q.pn20); dp.lhs(v.d,q.pn30);
      dp.rhs(pn20.d,r.pn20); dp.rhs(pn30.d,r.pn30);
    }
    prec.add(dp,"PRECOR");
  }
  require(tr.valid(),"guard");
  std::cout<<std::setprecision(17)<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"frozen_P\":"<<b.forcing.frozen_p_ok;
  dcta.report("DCTA"); wcap.report("WCAP7"); wind.report("SWIND5"); prec.report("PRECOR"); prewind.report("WINDP2_WNDPAR_WINDP3");
  std::cout<<"}\n";
}
} // namespace swg::adj

int main(int argc,char** argv) try {
  a::require(argc==2,"capsule");
  a::Fixture f(argv[1]);
  a::stages(f);
  return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
