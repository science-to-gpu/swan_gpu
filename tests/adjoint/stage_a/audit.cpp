// Sweep cut test. At every boundary the current tangent dotted with
// the live adjoint plus the static contribution must give the terminal dot.
#include "stage_a/dot.h"
namespace a=swg::adj;
using namespace swg;

int main(int argc,char** argv) try {
  a::require(argc==3,"capsule direction");
  a::Fixture f(argv[1]);
  auto& b=f.b;
  auto& t=f.in.t;
  a::Trace tr;
  a::Probe probe(f,std::stoi(argv[2]));
  a::Tables<float> tab(f.in,b,probe.v,0,tr);
  a::Tables<a::tan> dual(f.in,b,probe.v,1,tr);
  a::SweepBar rev(t,b,tab);
  std::vector<a::Reverse> dags;
  for(int s=0;s<4;++s) dags.emplace_back(b.t,s);
  a::Point<a::tan> z(b);
  auto x=a::start<a::tan>(f);
  a::require(t.mcgrd<3000,"audit tape budget");
  std::vector<a::State<double>> tape;
  std::vector<a::State<float>> primal;
  auto save=[&](){
    tape.emplace_back(b); primal.emplace_back(b);
    auto copy=[&](auto& src,auto& y,auto& v){
      for(size_t j=0;j<src.size();++j){ y[j]=src[j].d; v[j]=src[j].v; }
    };
    copy(x.a,tape.back().a,primal.back().a);
    copy(x.col,tape.back().col,primal.back().col);
  };
  for(int k=1;k<=15;++k) {
    a::reset_columns(t,b,x);
    save();
    for(int s=0;s<4;++s){ a::sweep(f,dual,x,z,k,s,tr); save(); }
  }
  a::State<double> bar(b);
  a::TableBars v(b.t);
  double lhs=0,norm=0;
  for(int p:probe.roi) {
    size_t off=size_t(p)*t.nbins();
    double y=a::roi_hs(t,&x.a[off]).d;
    lhs+=y; norm+=std::abs(y);
    a::seed_hs(t,&primal.back().a[off],1,&bar.a[off],tr);
  }
  a::require(tr.valid(),"guard");
  std::cout<<std::setprecision(17)<<"{\"lhs\":"<<lhs<<",\"norm\":"<<norm<<",\"cuts\":[";
  double previous=lhs,max_visit=0,max_cut=0;
  for(int k=15;k>=1;--k) {
    for(int s=3;s>=0;--s) {
      int id=5*(k-1)+s;
      // Audit the largest observed cut on the registered trough-neighbor basis.
      if(k==4&&s==3) {
        auto check=bar;
        a::TableBars local(b.t);
        auto& dag=dags[s];
        auto mp=m1pos_iter_params(b,k,0,true);
        a::Visit vj(b); a::State<float> scratch(b);
        int m=t.msc,D=t.mdc,nb=t.nbins(),W=b.t.max_sector_dirs;
        std::vector<double> R(m*W),P(m*W);
        auto& pre=primal[id]; auto& post=primal[id+1];
        auto& dx=tape[id]; auto& dy=tape[id+1];
        double high=0,total=0;
        for(int j:dag.serial) {
          auto& st=b.t.level_state[s][j]; auto& g=b.t.level_geom[s][j];
          int p=g.k[0]-1;
          if(st.flags&(kTDry|kTNoUpwind|kTNoBins)) continue;
          a::Dot d;
          for(int q=p*nb;q<(p+1)*nb;++q) d.lhs(dy.a[q],check.a[q]);
          for(int c=0;c<mp.ncols_dev;++c) d.lhs(dy.col[c*t.mcgrd+p],check.col[c*t.mcgrd+p]);
          a::adj_point_primal(b,tab,mp,s,j,false,pre,post,scratch,vj.z,tr);
          vj.reverse(b,tab,mp,t.sweep[s],s,j,false,post,check,local,R.data(),P.data(),tr,true);
          for(int q=p*nb;q<(p+1)*nb;++q) d.rhs(dx.a[q],check.a[q]);
          for(int c=0;c<mp.ncols_dev;++c) d.rhs(dx.col[c*t.mcgrd+p],check.col[c*t.mcgrd+p]);
          bool sord=st.flags&kTSordup;
          for(int role=0;role<(sord?4:2);++role) {
            int q=g.k[role<2?role+1:role+3]-1;
            for(int i=0;i<m;++i) for(int r=0;r<=st.idcmax-st.idcmin;++r) {
              int dir=a::dir(st.idcmin,r,D),idx=i*W+r,u=q*nb+i*D+dir;
              double ba=0;
              a::pull_edge(g,sord,role%2,role>=2,tab.cg[q*m+i],tab.cg[p*m+i],
                       b.t.ecos[dir],b.t.esin[dir],post.a[u],R[idx],P[idx],ba,local.cg[q*m+i]);
              check.a[u]+=ba;
              d.rhs(dy.a[u],ba);
            }
          }
          for(int q:g.k) for(int i=0;i<m;++i) {
            int idx=(q-1)*m+i;
            d.rhs(dual.cg[idx].d,local.cg[idx]); d.rhs(dual.k[idx].d,local.k[idx]);
            d.rhs(dual.facb[idx].d,local.facb[idx]); d.rhs(dual.s2[idx].d,local.s2[idx]);
            local.cg[idx]=local.k[idx]=local.facb[idx]=local.s2[idx]=0;
          }
          d.rhs(dual.dep[p].d,local.depth[p]);
          d.check(1.e-10);
          max_visit=std::max(max_visit,d.error());
          if(std::abs(d.b-d.a)>high) {
            high=std::abs(d.b-d.a);
            std::cerr<<std::setprecision(17)<<j<<" p="<<p<<" delta="<<d.b-d.a<<" scale="<<d.scale()<<" dcta="<<vj.z.dcta.active<<" cap="<<vj.z.capped<<" urs="<<vj.z.urs<<"\n";
          }
          total+=d.b-d.a;
        }
        std::cerr<<"summed "<<total<<"\n";
      }
      rev.run(dags[s],s,k,k==1,primal[id],primal[id+1],bar,v);
      auto tmp=v;
      a::finish_tables(f.in,b,tmp);
      a::Dot d;
      d.tables(probe.v,tmp);
      double table=d.b;
      auto dot=[&](auto& x,auto& y){for(size_t j=0;j<x.size();++j)d.rhs(x[j],y[j]);};
      dot(bar.a,tape[id].a); dot(bar.col,tape[id].col);
      std::cout<<(k==15&&s==3?"":",")<<"["<<k<<","<<s<<","<<d.b<<","<<d.sb<<","<<d.b-previous
               <<","<<table<<"]"<<std::flush;
      max_cut=std::max(max_cut,std::abs(d.b-lhs)/norm);
      previous=d.b;
    }
    a::reset_columns(t,b,bar);
  }
  a::require(norm>0&&std::isfinite(max_cut)&&max_cut<=1.e-8,"sweep cut drift");
  std::cout<<"],\"max_visit\":"<<max_visit<<",\"max_cut\":"<<max_cut<<"}\n";
  return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
