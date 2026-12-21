#include "adjoint/exec_cpu/batch.h"
#include "replay/driver.h"
#include <iostream>

int main(int argc,char** argv) {
  using namespace swg::adj;
  if(argc!=2) return 2;
  Fixture f(argv[1]);
  cpu::Model m(f.in,f.b);
  require(m.t.icond==4&&!m.boundary.empty(),"need hotfile plus BGRIDP");
  cpu::Request req{m,{{{Quantity::HS,m.t.kgrpnt[3*m.t.mxc+6]-1},1.}}};
  auto r=cpu::evaluate(req);
  require(r.status==SWG_ADJ_OK,"reverse");
  auto live=[](const auto& v){return std::any_of(v.begin(),v.end(),[](double x){return x!=0;});};
  require(live(r.grad.bc_spec)&&live(r.grad.initial_ac2),"dead negative control");
  size_t leaked=0;
  for(int p:m.boundary) for(int i=0;i<m.t.nbins();++i)
    leaked+=r.grad.initial_ac2.at(size_t(p)*m.t.nbins()+i)!=0;
  std::cout<<"hotfile aliases "<<leaked<<" bins on "<<m.boundary.size()<<" boundary nodes\n";
  return leaked?1:0;
}
