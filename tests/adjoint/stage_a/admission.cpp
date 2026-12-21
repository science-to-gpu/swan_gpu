#include "adjoint/contract/mode.h"
#include "core/policy.h"
#include <iostream>

using namespace swg::adj;
int main() {
  int denied=0,leaks=0,valid=0;
  auto probe=[&](Linearization request,int quad,int wind,Status expected) {
    std::vector<double> result(1,1.);
    bool reached=false;
    Status s=differentiate(quad,wind,result,[&](auto linear,auto& out){
      reached=true;
      if(linear.mode!=request.mode) throw std::runtime_error("fallback");
      out.push_back(1.);
    },request);
    return s==expected&&reached==(s==SWG_ADJ_OK)&&result.size()==size_t(reached);
  };
  Linearization b,p;
  p.mode=parse_mode("dia_implicit");
  for(int q:{1,3,8,51,52,53}) denied+=probe(p,q,5,SWG_ADJ_E_UNSUPPORTED);
  for(int w:{2,3,5}) {
    denied+=probe(b,2,w,SWG_ADJ_E_UNSTABLE);
    valid+=probe(p,2,w,SWG_ADJ_OK);
    valid+=probe(b,0,w,SWG_ADJ_OK);
    valid+=probe(p,0,w,SWG_ADJ_OK);
#ifdef SWG_ADJ_GATE
    auto broken=b;
    broken.fault=Linearization::Leak;
    leaks+=!probe(broken,2,w,SWG_ADJ_E_UNSTABLE);
#endif
  }
  std::vector<double> result(1,1.);
  try {
    differentiate(2,0,result,[](auto,auto& pending){
      pending.push_back(1.);
      throw std::runtime_error("late guard");
    });
    return 2;
  } catch(const std::runtime_error&) { if(!result.empty()) return 2; }
  std::cout<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"profile\":\""<<swg::ActiveFpProfile::name()
           <<"\",\"refused\":"<<denied<<",\"admitted\":"<<valid<<",\"leak_mutant\":"<<leaks<<"}\n";
  return denied!=9||valid!=9;
}
