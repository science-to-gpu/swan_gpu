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
  Direction pull(Seed u,Linearization lin,bool scatter) const {
    SweepBar rev(m.t,m.b,m.a,lin);
    TableBars t(m.b.t);
    Bar y(m.b);
    pull_node(m.in,m.b,end,u.at,u.weight,y,rev.tr);
    rev.run(dag,s,k,m.cold(k),start,end,y,t,scatter);
    return m.gradient(t,y,lin);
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

struct Row {
  int exponent;
  double error,plus,minus;
  bool valid;
};
void verify(const Model& m,Linearization lin,const std::string& family,Q qty,bool local) {
  std::cerr<<(local?"visit ":"K ")<<family<<" "<<names[int(qty)]<<"\n";
  double scatter=0;
  int live=0;
  std::cout<<"{\"scope\":\""<<(local?"visit":"K")<<"\",\"parameter\":\""<<family
           <<"\",\"roi\":\""<<names[int(qty)]<<"\",\"pairs\":[";
  std::vector<Row> ladder;
  for(int id=0;id<8;++id) {
    int x=local&&family=="bc_spec"?1:6,y=3+((id+1)%3-1);
    auto at=target(m,qty,x,y);
    int iter=family=="precor"||family=="initial_ac2"?1:2;
    Seed u{at,id?std::sin(17.*id):1.};
    auto v=direction(m,family,at.p,id);
    Direction g(0),sc(0);
    std::unique_ptr<Local> one;
    int K=family=="precor"?1:4;
    if(local) {
      one=std::make_unique<Local>(m,at.p,iter);
      g=one->pull(u,lin,false); sc=one->pull(u,lin,true);
    } else {
      Request req{m,{u},K==1?1:0,0,lin};
      auto r=evaluate(req); check(r);
      require(r.report.K==K,"unintended K");
      g=std::move(r.grad);
      req.scatter=true;
      auto alt=evaluate(req); check(alt);
      sc=std::move(alt.grad);
    }
    scatter=std::max(scatter,parity(g,sc));
    auto run=[&](auto scalar,double h) {
      using T=decltype(scalar);
      Trace tr; tr.linear=lin;
      auto z=local?one->run<T>(v,h,lin):m.forward<T>(4*K,v,h,tr);
      for(auto* a:{&z.a,&z.col}) for(auto q:*a) {
        require(std::isfinite(q.v),"primal");
        if(!std::isfinite(q.dx())) return std::numeric_limits<double>::quiet_NaN();
      }
      return u.weight*node(m.in,m.b,z,at).dx();
    };
    Dot d;
    d.lhs(run(tan{},1.),1.); pair(d,v,g);
    d.check(local?1.e-10:1.e-8);
    live+=d.live();
    if(id) std::cout<<",";
    d.print();
    if(id) continue;
    // Freeze operands and predicates. Require two successive signed
    // remainder ratios on BOTH sides, not just a small central residual.
    double bound=local?1.e-6:1.e-4;
    int good=0;
    for(int e=8;e<=30;++e) {
      double h=std::ldexp(1.,-e),p=run(anc{},h),n=run(anc{},-h);
      double fd=(p-n)/(2*h),den=std::max(std::abs(fd),std::abs(d.b));
      Row row{e,den?std::abs(fd-d.b)/den:1.,p-h*d.b,n+h*d.b,
              std::isfinite(p)&&std::isfinite(n)&&std::isfinite(fd)};
      if(!row.valid||!d.b||row.error>bound) good=0;
      else {
        auto ratio=[](double a,double b){return b&&a/b>=3&&a/b<=5;};
        if(good&&ratio(ladder.back().plus,row.plus)&&ratio(ladder.back().minus,row.minus)) ++good;
        else good=1;
      }
      ladder.push_back(row);
      if(good>=3) break;
    }
    if(good<3) {
      std::cerr<<"FD failed "<<d.b;
      for(auto& a:ladder) std::cerr<<" "<<a.exponent<<"="<<a.error<<"/"<<a.plus<<"/"<<a.minus;
      std::cerr<<"\n";
      throw std::runtime_error("Taylor window");
    }
  }
  require(live>0,"no live pair");
  std::cout<<"],\"iteration\":"<<(local?(family=="precor"||family=="initial_ac2"?1:2):(family=="precor"?1:4))<<",\"live\":"<<live<<",\"scatter\":"<<scatter<<",\"anchored\":[";
  for(auto& row:ladder) {
    if(&row!=ladder.data()) std::cout<<",";
    std::cout<<"["<<row.exponent<<",";
    if(row.valid) std::cout<<row.error<<","<<row.plus<<","<<row.minus;
    else std::cout<<"null,null,null";
    std::cout<<"]";
  }
  std::cout<<"]}";
}
} // namespace swg::adj::test

int main(int argc,char** argv) try {
  using namespace swg::adj; using namespace swg::adj::test;
  require(argc==4,"capsule mode deck");
  Fixture f(argv[1]); Model m(f.in,f.b);
  Linearization lin;
  lin.mode=parse_mode(argv[2]);
  std::string deck=argv[3];
#ifdef SWG_ADJ_GATE
  require(deck=="komen"&&lin.mode==Mode::discrete&&lin.status(m.t.iquad,m.t.iwind)==SWG_ADJ_E_UNSTABLE,
          "audit only for refused KOMEN");
  lin.oracle_audit=true;
  const int audit=1;
#else
  const int audit=0;
#endif
  std::cout<<std::setprecision(17)<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"mode\":\""<<argv[2]<<"\",\"audit_only\":"<<audit<<",\"blocks\":[";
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
  bool comma=false;
  for(auto& b:blocks) for(bool local:{true,false}) {
    if(comma) std::cout<<",";
    comma=true;
    verify(m,lin,b.first,b.second,local);
  }
  std::cout<<"]}\n";
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
