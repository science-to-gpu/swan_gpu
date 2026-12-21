// Ordered, per-site eligibility witness. Never supplies FD values.
#include "adjoint/driver/model.h"
#include <iostream>

using namespace swg::adj;
using namespace swg::adj::driver;
int main(int argc,char** argv) try {
  valid(argc==6,"trace capsule ICOND parameter count");
  Config cfg{};
  int k=std::stoi(argv[3]);
  cfg.capsule_path=argv[1];
  cfg.max_iterations=std::stoi(argv[5]);
  cfg.icond=std::stoi(argv[2]);
  cfg.batch_size=cfg.n_groups=1;
  cfg.iwind=cfg.iquad=-1;
  cfg.obs_mask=SWG_ADJ_OBS_HS;
  cfg.param_mask=1u<<k;
  Deck deck(cfg);
  Inputs values;
  auto& v=values.at(k);
  v.resize(std::stoul(argv[4]));
  while(std::cin.read(reinterpret_cast<char*>(v.data()),sizeof(float)*v.size())) {
    Epoch ep(deck,values,0,0);
    ep.finish();
    cpu::Request q{*ep.model,{},deck.plan.max_iterations,1};
    cpu::Result result;
    cpu::ReverseRun run(q,result);
    run.forward();
    valid(run.tr.valid(),"replay guard");
    std::cout<<int(JumpEnd);
    for(auto& site:run.tr.branch) std::cout<<" "<<site.digest();
    std::cout<<std::endl;
  }
  valid(std::cin.gcount()==0,"truncated direction");
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 2; }
