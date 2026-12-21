// Reuse S1's audited one-visit isolation, live directions and independent
// dual-number tangent. This target is separate from all scored timings.
#include "adjoint/resident/engine.h"
#include "stage_b/common.h"

namespace swg::adj::test {
// Isolate one real visit. Incoming neighbors are taken at their actual
// post-sweep versions. The target still reads its pre-sweep version.
// Restrict the pull graph to this task and expose its upstream leaves.
struct Local {
  const Model& m;
  int p,k,s=0,j;
  X start,end;
  Reverse dag;
  explicit Local(const Model& model,int pt,int iter)
    :m(model),p(pt),k(iter),j(m.dag[s].owner.at(p)),start(m.b),end(m.b),dag(m.dag[s]) {
    require(j>=0,"local owner");
    Direction zero(m.t.mcgrd);
    Trace tr;
    start=m.forward<float>(4*(k-1),zero,0,tr);
    project(m.t,m.b,start);
    Point<float> slot(m.b);
    end=start;
    m.sweep(4*(k-1),end,slot,m.a,tr);
    for(size_t i=0;i<start.a.size();++i) if(int(i/m.t.nbins())!=p) start.a[i]=end.a[i];
    for(size_t i=0;i<start.col.size();++i) if(int(i%m.t.mcgrd)!=p) start.col[i]=end.col[i];
    dag.order=dag.serial={j}; dag.boundary.clear();
    for(int q=1;q<m.t.mcgrd;++q) {
      for(auto& child:dag.children[q].task) if(child!=j) child=-1;
      if(q!=p) dag.boundary.push_back(q);
    }
  }
  template<class T> State<T> run(const Direction& v,double h,Linearization lin) const {
    Trace tr;
    tr.linear=lin;
    auto x=m.start<T>(&v,h);
    for(size_t i=0;i<x.a.size();++i) x.a[i]=seed<T>(start.a[i],perturb(x.a[i]));
    std::copy(start.col.begin(),start.col.end(),x.col.begin());
    Tables<T> a(m.in,m.b,v,h,tr);
    Point<T> slot(m.b);
    auto mp=m1pos_iter_params(m.b,k,0,true);
    adj_point_primal(m.b,a,mp,s,j,m.cold(k),x,x,x,slot,tr);
    require(tr.valid(),"local guard");
    return x;
  }
};

Direction direction(const Model& m,std::string name,int p,int id) {
  Direction v(m.t.mcgrd);
  Noise n{uint32_t(881276+7919*id)};
  double size=(id%2?-1:1)*(1.+.25*n());
  if(name=="depth") {
    v.depth[p]=size;
    if(id) for(auto& d:v.depth) d+=.04*n();
  } else if(name=="wlev") v.wlev=.5*size;
  else if(name=="alpha") v.alpha=.2*size;
  else if(name=="gamma") v.gamma=.1*size;
  else if(name=="cf") {
    if(m.in.varfr) {
      v.friction[p]=m.b.frcoef[p]*size;
      if(id) for(auto& u:v.friction) u+=.001*n();
    } else v.cf=.03*size;
  } else if(name=="wind"||name=="precor") {
    v.wind_x[p]=size; v.wind_y[p]=.4*n();
    if(id) for(int i=1;i<m.t.mcgrd;++i) {
      v.wind_x[i]+=.02*n(); v.wind_y[i]+=.02*n();
    }
  } else if(name=="bc_spec") {
    for(int q:m.boundary) for(int j=0;j<m.t.nbins();++j)
      v.bc_spec.push_back(m.t.ac2[q*m.t.nbins()+j]*(size+.35*n()));
  } else if(name=="initial_ac2") {
    v.initial_ac2.resize(size_t(m.t.mcgrd)*m.t.nbins());
    for(size_t j=m.t.nbins();j<v.initial_ac2.size();++j)
      if(int(j/m.t.nbins())==p||id) v.initial_ac2[j]=m.t.ac2[j]*(size+.35*n());
  } else throw std::invalid_argument(name);
  return v;
}

} // namespace swg::adj::test
int main(int argc,char** argv) try {
  using namespace swg::adj;
  using namespace swg::adj::test;
  require(argc==4&&std::getenv("SWG_GPU_LOCK_HELD"),"capsule mode deck under gpu_run");
  Fixture f(argv[1]);
  Model m(f.in,f.b);
  Linearization lin;
  lin.mode=parse_mode(argv[2]);
  std::string deck=argv[3];
  std::vector<std::pair<std::string,Q>> blocks;
  if(deck=="surf") {
    for(auto fam:{"depth","cf","bc_spec","alpha","gamma"}) blocks.emplace_back(fam,Q::HS);
    for(int q=0;q<10;++q) blocks.emplace_back("wlev",Q(q));
  } else if(deck=="warm") blocks.emplace_back("initial_ac2",Q::HS);
  else if(deck=="westh"||deck=="komen") {
    blocks.emplace_back("precor",Q::HS); blocks.emplace_back("wind",Q::HS);
    blocks.emplace_back("depth",Q::DSPR);
  } else if(deck=="lta") blocks.emplace_back("depth",Q::HS);
  else if(m.t.ibot==2||m.t.ibot==3) blocks.emplace_back("cf",Q::HS);
  else throw std::invalid_argument(deck);
  std::cout<<std::setprecision(17)<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"blocks\":[";
  auto original=m.dag[0];
  for(auto& [family,qty]:blocks) {
    std::cerr<<family<<" "<<names[int(qty)]<<"\n";
    int live=0;
    double worst=0;
    for(int id=0;id<8;++id) {
      auto at=target(m,qty,family=="bc_spec"?1:6,3+((id+1)%3-1));
      int k=family=="precor"||family=="initial_ac2"?1:2;
      Seed u{at,id?std::sin(17.*id):1.};
      auto v=direction(m,family,at.p,id);
      Local one(m,at.p,k);
      auto z=one.run<swg::adj::tan>(v,1.,lin);
      auto derivative=node(m.in,m.b,z,at).dx();
      m.dag[0]=one.dag; m.dag[0].ptr={0,1};
      gpu::Options opt;
      opt.tape=gpu::Tape::Full; opt.K=k; opt.mode=lin.mode;
      Request req{m,{u},k,0,lin};
      auto r=gpu::Engine({req},opt).local(one.start,one.end,4*(k-1));
      m.dag[0]=original;
      require(r.status==SWG_ADJ_OK,"local "+r.reason);
      Dot dot;
      dot.lhs(derivative,u.weight);
      pair(dot,v,r.gradients.at(0));
      dot.check(5.e-5);
      worst=std::max(worst,dot.error());
      live+=dot.live();
    }
    require(live>0,"local inactive");
    if(&family!=&blocks.front().first) std::cout<<",";
    std::cout<<"{\"parameter\":\""<<family<<"\",\"roi\":\""<<names[int(qty)]
             <<"\",\"live\":"<<live<<",\"pairs\":8,\"dot\":"<<worst<<"}";
  }
  std::cout<<"]}\n";
  return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
