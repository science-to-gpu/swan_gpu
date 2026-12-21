#include "stage_b/common.h"

int main(int argc,char** argv) try {
  using namespace swg::adj;
  using namespace swg::adj::test;
  require(argc==4,"capsule serial-state compact");
  Fixture f(argv[1]);
  Model m(f.in,f.b);
  auto& t=m.t;
  auto x=m.start<float>(),out=x;
  Trace tr,chain;
  Point<float> slot(m.b);
  Compare cmp;
  int rejects=0,stop_at=0;
  Stop stop(t,m.b,x);
  int K=f.run(0,[&](int k,int s,const X& pre,const X& post) {
    auto mp=swg::m1pos_iter_params(m.b,k,0,true);
    if(!s) project(t,m.b,x);
    out=pre;
    for(int j=0;j<int(m.b.t.level_geom[s].size());++j) {
      adj_point_primal(m.b,m.a,mp,s,j,m.cold(k),pre,post,out,slot,tr);
      ++cmp.visits;
    }
    m.sweep((k-1)*4+s,x,slot,m.a,chain);
    cmp.compare(out.a,post.a,"replay AC2",k,s);
    cmp.compare(out.col,post.col,"replay cols",k,s);
    cmp.compare(x.a,post.a,"free AC2",k,s);
    cmp.compare(x.col,post.col,"free cols",k,s);
    require(!cmp.mismatch&&tr.valid(),"replay mismatch");
    if(k==1&&!s) for(auto* a:{&out.a,&out.col}) {
      float& q=a->at(a->size()/2);
      q=std::nextafter(q,INFINITY);
      Compare neg;
      neg.compare(*a,a==&out.a?post.a:post.col,"intentional tamper",k,s);
      rejects+=neg.mismatch==1;
    }
    if(s==3) {
      bool done=stop.converged(k,x);
      if(done||k==t.itermx) require(!stop_at,"late stop");
      if(done) stop_at=k;
    }
  });
  require((stop_at?stop_at:t.itermx)==K&&K>=2&&same_branches(tr,chain)&&rejects==2,"stop or trace");
  std::ifstream ref(argv[2],std::ios::binary);
  auto oracle=[&](auto& actual,const char* name) {
    std::vector<float> expected(actual.size());
    require(bool(ref.read(reinterpret_cast<char*>(expected.data()),expected.size()*4)),"short oracle");
    Compare d;
    d.compare(actual,expected,name,K,3);
    require(!d.mismatch,name);
  };
  std::vector<float> spectra(x.a.begin()+t.nbins(),x.a.end());
  oracle(spectra,"serial AC2");
  int nodes=0;
  if(std::stoi(argv[3])) {
    for(Q q:{Q::HS,Q::TM01,Q::DIR,Q::DSPR,Q::QB,Q::UBOT,Q::URMS,Q::DISSURF}) {
      if(q==Q::DISSURF&&!m.b.base.ladds) continue;
      std::vector<float> values;
      for(int y=1;y<t.myc-1;++y) for(int i=1;i<t.mxc-1;++i)
        values.push_back(node(m.in,m.b,x,target(m,q,i,y)));
      oracle(values,names[int(q)]);
      nodes+=int(values.size());
    }
  }
  require(ref.peek()==EOF,"trailing oracle bytes");
  std::cout<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"K\":"<<K<<",\"icond\":"<<t.icond
           <<",\"ibot\":"<<t.ibot<<",\"varfr\":"<<m.in.varfr<<",\"iwind\":"<<t.iwind
           <<",\"iwcap\":"<<t.iwcap<<",\"itriad\":"<<t.itriad<<",\"iquad\":"<<t.iquad
           <<",\"newton_events\":"<<tr.branch[Madsen].ones<<",\"frozen_P\":"<<int(!m.a.hp.empty())
           <<",\"triads\":"<<tr.branch[Triad].ones<<",\"tables\":"<<m.a.checked
           <<",\"visits\":"<<cmp.visits<<",\"compared_per_path\":"<<cmp.compared/2
           <<",\"oracle_AC2\":"<<spectra.size()<<",\"oracle_ROI\":"<<nodes
           <<",\"bit_diffs\":"<<cmp.mismatch<<",\"tampers\":"<<rejects<<"}\n";
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
