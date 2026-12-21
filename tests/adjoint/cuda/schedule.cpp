#include "adjoint/checkpoint/schedule.h"
#include <iostream>

int main() {
  using namespace swg::adj::gpu;
  constexpr int steps=160,slots=12;
  int cost[2][slots+1][steps+1]{},checks=0;
  // Independent exhaustive recurrence for a split with/without
  // a pre-recorded right spine. No capacity arithmetic here.
  for(int n=1;n<=steps;++n) for(int c=1;c<=slots;++c) {
    for(int saved=0;saved<2;++saved) {
      auto& best=cost[saved][c][n];
      best=n*(n-1)/2;
      if(c>1) for(int i=1;i<n;++i)
        best=std::min(best,cost[0][c][i]+cost[saved][c-1][n-i]+(saved?0:i));
    }
    if(n%4) continue;
    Schedule s(n/4,Tape::Binomial,c);
    if(s.recomputed!=cost[1][c][n]||s.device_slots()>c+2) {
      std::cerr<<n<<" "<<c<<" "<<s.recomputed<<" "<<cost[1][c][n]<<"\n";
      return 2;
    }
    ++checks;
  }
  std::cout<<"{\"checked\":"<<checks<<",\"K15\":"<<Schedule(15,Tape::Binomial,8).recomputed
           <<",\"K18\":"<<Schedule(18,Tape::Binomial,8).recomputed<<"}\n";
}
