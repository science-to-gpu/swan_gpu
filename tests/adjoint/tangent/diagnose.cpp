// Localize a finite-step departure with the very same fixed-branch replay
// used by G3a. Reads only, no epsilon regularization or clamping.
#include "trajectory.h"
namespace a=swg::adj;
using namespace swg;

int main(int argc,char** argv) try {
  a::require(argc==5,"capsule K direction signed_step");
  a::Fixture f(argv[1]);
  int K=std::stoi(argv[2]),index=std::stoi(argv[3]);
  double h=std::stod(argv[4]);
  a::Probe probe(f,index);
  a::Trace tr;
  a::Tables<a::anc> tab(f.in,f.b,probe.v,h,tr);
  a::Point<a::anc> z(f.b);
  auto x=a::start<a::anc>(f);
  auto& t=f.b.t;
  auto& in=f.in.t;
  std::cout<<std::setprecision(17)<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"h\":"<<h
           <<",\"wind\":"<<in.iwind<<",\"wcap\":"<<in.iwcap<<",\"triad\":"<<in.itriad
           <<",\"sweeps\":[";
  for(int k=1;k<=K;++k) {
    auto mp=m1pos_iter_params(f.b,k,0,true);
    a::reset_columns(in,f.b,x);
    for(int s=0;s<4;++s) {
      double gain=0,shift=0;
      int peak=0,bin=0;
      std::string limiting;
      for(int j=0;j<int(t.level_geom[s].size());++j) {
        auto& g=t.level_geom[s][j];
        auto& st=t.level_state[s][j];
        a::adj_point_primal(f.b,tab,mp,s,j,k==1,x,x,x,z,tr);
        if(st.flags&(kTDry|kTNoUpwind|kTNoBins)) continue;
        auto inspect=[&](const char* site,int b,a::anc q) {
          if(!std::isfinite(q.delta)) {
            std::cout<<"],\"first_invalid\":{\"iteration\":"<<k<<",\"sweep\":"<<s+1
                     <<",\"task\":"<<j<<",\"serial\":"<<g.rank<<",\"p\":"<<g.k[0]-1<<",\"bin\":"<<b
                     <<",\"site\":\""<<site<<"\",\"anchor\":"<<q.v<<"}}\n"<<std::flush;
            throw std::domain_error("anchored domain departure");
          }
        };
        auto ratio=[&](const char* site,int b,a::anc q) {
          inspect(site,b,q);
          if(q.v!=0&&std::abs(q.delta/q.v)>shift) {
            shift=std::abs(q.delta/q.v); limiting=site;
          }
        };
        inspect("SINTGRL",0,z.etot); inspect("SINTGRL_ab2",0,z.ab2);
        inspect("URSELL",0,z.urs); inspect("BIPH",0,z.biph); inspect("FRABRE",0,z.qb);
        for(int i=0;i<t.msc;++i) {
          if(mp.iwcap==7) {
            a::anc ef;
            for(int d=0;d<t.mdc;++d) ef=ef+z.old[i*t.mdc+d]*tab.sig[i]*mp.pi2*mp.ddir;
            ratio("WESTH_EF",i,ef);
          }
          inspect("WCAP",i,z.f[i].cap);
          for(int r=0;r<=st.idcmax-st.idcmin;++r) {
            int b=i*z.W+r;
            auto& row=z.rows[b];
            ratio("Thomas_pivot",b,row.d); inspect("Thomas_rhs",b,row.r);
            inspect("Thomas_solution",b,row.x);
          }
          if(z.f[i].scale.negative) ratio("RESCALE_positive",i,z.f[i].scale.positive);
        }
        for(int q=0;q<z.nb;++q) {
          auto v=x.a[size_t(g.k[0]-1)*z.nb+q];
          inspect("after_limiter",q,v);
          if(std::abs(v.delta/h)>gain) { gain=std::abs(v.delta/h); peak=g.k[0]-1; bin=q; }
        }
      }
      auto y=a::observe(f,probe,x);
      std::cout<<((k==1&&!s)?"":",")<<"{\"k\":"<<k<<",\"s\":"<<s+1<<",\"gain\":"<<gain
               <<",\"peak\":"<<peak<<",\"bin\":"<<bin<<",\"HS\":"<<y.jhs/h
               <<",\"max_relative_operand_shift\":"<<shift<<",\"site\":\""<<limiting<<"\"}"<<std::flush;
    }
  }
  std::cout<<"],\"first_invalid\":null}\n";
  return 0;
} catch(const std::domain_error& e){ std::cerr<<e.what()<<"\n"; return 0; }
  catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
