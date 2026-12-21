#include "stage_a/dot.h"
namespace a=swg::adj;
using namespace swg;

namespace swg::adj {
struct Suite {
  int count=0,live=0;
  double worst=0;
  void add(Dot d) {
    d.check(1.e-10);
    if(!d.scale()) return;
    worst=std::max(worst,d.error()); ++count; live+=d.live();
  }
  void report(const char* label) const {
    require(count>=8&&live>=1,label);
    std::cout<<",\""<<label<<"\":{\"pairs\":"<<count<<",\"live\":"<<live<<",\"max\":"<<worst<<"}";
  }
};

void stages() {
  Noise noise{73231};
  Trace tr;
  Suite mat,scale,surf,solpre,kscip;
  double implicit=0,early=0;
  int negative=0;
  for(int n=3;n<=18;++n) {
    std::vector<Row<tan>> x(n);
    std::vector<Row<float>> y(n);
    std::vector<RowBar<double>> b(n);
    Dot dot;
    for(int j=0;j<n;++j) {
      auto r=[&](float v){return tan(v,noise());};
      x[j]={r(float(noise())),r(float(2+noise())),r(-.1f),r(-.2f),{},{},{}};
      y[j]={x[j].r.v,x[j].d.v,x[j].l.v,x[j].u.v,0,0,0};
    }
    auto before=x;
    thomas(x.data(),n,tr); thomas(y.data(),n,tr);
    for(int j=0;j<n;++j) { b[j].x=x[j].x.d; dot.lhs(x[j].x.d,b[j].x); }
    require(!pull_thomas(y.data(),b.data(),n),"regular pivot");
    for(int j=0;j<n;++j) {
      dot.rhs(before[j].r.d,b[j].r); dot.rhs(before[j].d.d,b[j].d);
      dot.rhs(before[j].l.d,b[j].l); dot.rhs(before[j].u.d,b[j].u);
    }
    mat.add(dot);
    auto sx=rescale(x.data(),n,tr);
    auto sy=rescale(y.data(),n,tr);
    negative+=sy.negative&&sy.factor<0;
    dot={};
    for(int j=0;j<n;++j) {
      auto o=scaled(sx,x[j].x);
      b[j].x=o.d; dot.lhs(o.d,b[j].x);
    }
    pull_scale(sy,y.data(),b.data(),n);
    for(int j=0;j<n;++j) dot.rhs(x[j].x.d,b[j].x);
    scale.add(dot);
    // Non-fulcir sector: SOLPRE makes the first direction an identity.
    // The t01 diagnostic survives that replacement as a separate path.
    bool fulcir=false,mask=false;
    tan old(.12f,noise()),rhs(.2f,noise()),t01=-rhs;
    x[0]={rhs,tan(.7f),{},tan(-.2f),{},{},{}};
    if(!fulcir&&!mask) x[0]={old,tan(1),{},{},{},{},{}};
    x[1]={tan(.34f),tan(2),tan(-.3f),{},{},{},{}};
    for(int j=0;j<2;++j) {
      y[j]={x[j].r.v,x[j].d.v,x[j].l.v,x[j].u.v,0,0,0};
      b[j]={}; b[j].x=j?.5:1.;
    }
    thomas(x.data(),2,tr); thomas(y.data(),2,tr);
    dot={}; dot.lhs(x[0].x.d,1.); dot.lhs(x[1].x.d,.5); dot.lhs(t01.d,.125);
    pull_thomas(y.data(),b.data(),2);
    double bo=0,bad=b[0].r-.125;
    double R=publish(b[0],!fulcir&&!mask,.125,bo);
    dot.rhs(old.d,bo); dot.rhs(rhs.d,R);
    early=std::max(early,std::abs((R-bad)*rhs.d)/dot.scale());
    solpre.add(dot);
    tan E(.01f+n*.002f,noise()),hm(1.f,.1*noise());
    int arm;
    tan Q=Sources<tan>::frabre(hm,E,1.f,&arm);
    require(arm==1,"FRABRE partial");
    MomentBar w; w.qb=1;
    pull_frabre(hm.v,E.v,1.f,w);
    dot={}; dot.lhs(Q.d,1); dot.rhs(E.d,w.E); dot.rhs(hm.d,w.hm); surf.add(dot);
    tan b2=8.f*E/(hm*hm);
    double mutant=-(Q.v-1.)*b2.d/sq(b2.v)/(1./Q.v-1./b2.v);
    implicit=std::max(implicit,std::abs(mutant-Q.d)/dot.scale());
    tan dep(.3f*n,noise()),k,c;
    float sig=.3f+n*.1f;
    adj_kscip1(dep,sig,9.81f,k,c,tr);
    dot={}; dot.lhs(k.d,k.d); dot.lhs(c.d,c.d);
    dot.rhs(dep.d,pull_kscip1(dep.v,sig,9.81f,k.d,c.d)); kscip.add(dot);
  }
  require(tr.valid()&&negative&&early>1.e-10&&implicit>1.e-10,"mutant");
  Row<float> x{}; x.d=-0.f;
  RowBar<double> bk{}; bk.x=1;
  thomas(&x,1,tr);
  require(!tr.valid()&&tr.counters[kAdjCntPivotGuard]==1&&pull_thomas(&x,&bk,1)==1&&bk.d==0,
          "pivot guard must invalidate");
  std::cout<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"guard_kill\":1,\"negative_factor\":"<<negative
           <<",\"implicit_mutant\":"<<implicit<<",\"early_publish_mutant\":"<<early;
  mat.report("Thomas"); scale.report("RESCALE"); solpre.report("SOLPRE");
  surf.report("FRABRE"); kscip.report("KSCIP1");
}

void visits(Fixture& f) {
  Noise noise{7133};
  auto& b=f.b;
  auto& t=f.in.t;
  int n=t.mcgrd,m=t.msc,D=t.mdc,nb=t.nbins(),W=b.t.max_sector_dirs;
  Trace tr;
#ifdef SWG_ADJ_GATE
  tr.linear.oracle_audit=true; // isolated point audit
#endif
  Probe probe(f,1);
  Direction vec(n);
  for(auto& d:vec.depth) d=.1*noise();
  vec.gamma=.05; vec.cf=.001; vec.alpha=.025;
  Tables<float> tab(f.in,b,vec,0,tr);
  Tables<tan> td(f.in,b,vec,1,tr);
  Point<tan> tz(b);
  Visit v(b);
  State<float> scratch(b);
  State<tan> x(b),y(b),out(b);
  State<double> bar(b);
  std::vector<double> R(m*W),P(m*W);
  Suite cold,warm,capped;
  int dia=0,emax=0;
  bool anchor_seen=false;
  f.run(2,[&](int k,int s,auto& pre,auto& post){
    auto mp=m1pos_iter_params(b,k,0,true);
    auto& suite=k==1?cold:warm;
    int hits=0;
    for(int j=0;j<int(b.t.level_geom[s].size());++j) {
      // Also exercise the actual cold EMAX branch. Keep these probes
      // independent of the regular visit sample and its random stream.
      bool scan_cap=!mp.iwind&&k==1&&s==0&&capped.count<8;
      bool scan_anchor=k==2&&s==0&&!anchor_seen;
      if(hits>=5&&!scan_cap&&!scan_anchor) break;
      auto& g=b.t.level_geom[s][j]; auto& st=b.t.level_state[s][j];
      int p=g.k[0]-1;
      if(st.flags&(kTDry|kTNoUpwind|kTNoBins)) continue;
      bool sample=hits<5&&!((j+13*s)%31);
      bool anchor=scan_anchor&&p==probe.peak;
      if(!sample&&!scan_cap&&!anchor) continue;
      adj_point_primal(b,tab,mp,s,j,k==1,pre,post,scratch,v.z,tr);
      if(anchor) {
        // Same frozen incoming state and terminal seeds as the G3a probe.
        anchor_seen=true;
        std::cout<<",\"local_vjp\":[";
        int ds=mp.tgt[kM1TgtDSXS];
        for(int q=0;q<3;++q) {
          if(q==2&&ds<0) { std::cout<<",null"; break; }
          auto spectrum=&post.a[p*nb];
          std::fill_n(&bar.a[p*nb],nb,0.);
          for(int c=0;c<mp.ncols_dev;++c) bar.col[c*n+p]=0.;
          if(q==2) bar.col[ds*n+p]=1.;
          else seed_hs(t,spectrum,q==0?2.*roi_hs(t,spectrum):1.,&bar.a[p*nb],tr);
          TableBars table(b.t);
          v.reverse(b,tab,mp,t.sweep[s],s,j,false,post,bar,table,R.data(),P.data(),tr);
          bool sord=st.flags&kTSordup;
          for(int role=0;role<(sord?4:2);++role) {
            int pt=g.k[role<2?role+1:role+3]-1;
            for(int i=0;i<m;++i) for(int r=0;r<=st.idcmax-st.idcmin;++r) {
              int d=dir(st.idcmin,r,D);
              double fixed_bar=0;
              pull_edge(g,sord,role%2,role>=2,tab.cg[pt*m+i],tab.cg[p*m+i],
                        b.t.ecos[d],b.t.esin[d],post.a[pt*nb+i*D+d],R[i*W+r],0.,
                        fixed_bar,table.cg[pt*m+i]);
            }
          }
          finish_tables(f.in,b,table);
          Dot d; d.tables(probe.v,table);
          require(std::isfinite(d.b),"local VJP");
          std::cout<<(q?",":"")<<d.b;
        }
        std::cout<<"]";
      }
      auto check=[&](Suite& suite,Noise& noise) {
        auto load=[&](int q){
          for(int i=0;i<nb;++i) {
            int u=q*nb+i;
            x.a[u]=tan(pre.a[u],noise()*pre.a[u]);
            y.a[u]=tan(post.a[u],noise()*post.a[u]);
          }
        };
        for(int q:g.k) if(q>0) load(q-1);
        for(int i=0;i<mp.ncols_dev;++i) x.col[i*n+p]=tan(pre.col[i*n+p],noise());
        adj_point_primal(b,td,mp,s,j,k==1,x,y,out,tz,tr);
        Dot dot;
        for(int i=p*nb;i<(p+1)*nb;++i) {
          require(out.a[i].v==post.a[i],"local replay");
          bar.a[i]=out.a[i].d; dot.lhs(out.a[i].d,bar.a[i]);
        }
        for(int i=0;i<mp.ncols_dev;++i) {
          int u=i*n+p;
          require(out.col[u].v==post.col[u],"column replay");
          bar.col[u]=out.col[u].d; dot.lhs(out.col[u].d,bar.col[u]);
        }
        TableBars table(b.t);
        std::fill(P.begin(),P.end(),0.);
        v.reverse(b,tab,mp,t.sweep[s],s,j,k==1,post,bar,table,R.data(),P.data(),tr);
        for(int i=p*nb;i<(p+1)*nb;++i) dot.rhs(x.a[i].d,bar.a[i]);
        for(int i=0;i<mp.ncols_dev;++i) dot.rhs(x.col[i*n+p].d,bar.col[i*n+p]);
        bool sord=st.flags&kTSordup;
        for(int role=0;role<(sord?4:2);++role) {
          int q=g.k[role<2?role+1:role+3]-1;
          for(int i=0;i<m;++i) for(int r=0;r<=st.idcmax-st.idcmin;++r) {
            int d=dir(st.idcmin,r,D),idx=i*W+r,u=q*nb+i*D+d;
            double ba=0;
            pull_edge(g,sord,role%2,role>=2,tab.cg[q*m+i],tab.cg[p*m+i],
                      b.t.ecos[d],b.t.esin[d],post.a[u],R[idx],P[idx],ba,table.cg[q*m+i]);
            dot.rhs(y.a[u].d,ba);
          }
        }
        finish_tables(f.in,b,table);
        dot.tables(vec,table);
        if(dot.error()>1.e-12) std::cerr<<std::setprecision(17)<<"k="<<k<<" sweep="<<s<<" task="<<j<<" p="<<p<<" dcta="<<v.z.dcta.active<<" urs="<<v.z.urs<<" wc="<<mp.iwcap<<" p20="<<mp.pn20<<"\n";
        suite.add(dot);
      };
      if(scan_cap&&v.z.capped) {
        ++emax;
        Noise cap_noise{863u+unsigned(j)};
        for(int i=0;i<2;++i) check(capped,cap_noise);
      }
      if(!sample||v.z.etot<=0||(!mp.iwind&&!v.z.dia.active)) continue;
      ++hits; dia+=v.z.dia.active;
      check(suite,noise);
    }
  });
  require(anchor_seen&&tr.valid(),"visit guard");
  cold.report("cold_visit"); warm.report("warm_visit");
  if(!b.base.iwind) capped.report("EMAX");
  std::cout<<",\"DIA_visits\":"<<dia<<",\"capped_visits\":"<<emax<<"}\n";
}
} // namespace swg::adj

int main(int argc,char** argv) try {
  a::require(argc==2,"capsule");
  a::Fixture f(argv[1]);
  std::cout<<std::setprecision(17);
  a::stages();
  a::visits(f);
  return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
