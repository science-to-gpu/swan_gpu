#include "stage_b/common.h"
#include "adjoint/resident/engine.h"
#include <numeric>

namespace swg::adj::test {
void witness(Fixture& f) {
  Model m(f.in,f.b);
  auto& t=m.t;
  Request q{m,{},4};
  for(int y:{2,3,4}) q.loss.push_back({target(m,Q::DISSURF,6,y),1./3});
  Direction dir(t.mcgrd);
  dir.initial_ac2.assign(t.ac2,t.ac2+size_t(t.mcgrd)*t.nbins());
  auto r=evaluate(q);
  check(r);
  auto& g=r.grad.initial_ac2;
  double vjp=std::inner_product(g.begin(),g.end(),dir.initial_ac2.begin(),0.);
  auto J=[&](auto zero,double h) {
    Trace tr;
    auto x=m.forward<decltype(zero)>(16,dir,h,tr);
    double sum=0;
    for(auto u:q.loss) sum+=u.weight*node(m.in,m.b,x,u.at).dx();
    require(tr.valid(),"guard");
    return sum;
  };
  auto tangent=J(tan{},1.);
  require(std::abs(tangent-vjp)<=1.e-8*std::abs(vjp)&&vjp!=0,"initial DISSURF dot");
  std::cout<<std::setprecision(17)<<"{\"vjp\":"<<vjp<<",\"tangent\":"<<tangent<<",\"anchored\":[";
  for(int i=12;i<=14;++i) {
    double h=std::ldexp(1.,-i);
    auto fd=(J(anc{},h)-J(anc{},-h))/(2*h);
    require(std::abs(fd-vjp)<=1.e-4*std::abs(vjp),"initial DISSURF anchored");
    std::cout<<(i==12?"":",")<<fd;
  }
  gpu::Counts c{};
  c.diff=1;
  require(gpu::status(c)==SWG_ADJ_E_INTERNAL,"replay counter");
  c={}; c.first_increment=1; c.last_increment=1000001;
  require(gpu::status(c)==SWG_ADJ_E_CERTIFICATE,"tail counter");
  std::cout<<"],\"internal\":-10,\"certificate\":-11}\n";
}
}
int main(int argc,char** argv) try {
  if(argc!=2) return 2;
  swg::adj::Fixture fixture(argv[1]);
  swg::adj::test::witness(fixture);
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n"; return 2;}
