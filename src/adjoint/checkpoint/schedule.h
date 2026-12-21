#pragma once
#include "adjoint/sched/binomial.h"
#include <vector>
#include <stdexcept>

namespace swg::adj::gpu {
// ADR-0009 §2.1. Indices count sweeps. State i precedes projection
// when i%4==0. Keep the right spine while executing the native forward.
enum class Tape { Full,Binomial,Pinned };
struct Schedule {
  struct Action { int first,last,from,to; }; // first==last: transpose this sweep at 'from'
  int steps,c;
  Tape kind;
  std::vector<int> save;
  std::vector<Action> actions;
  int recomputed=0;
  Schedule(int K,Tape policy,int slots,bool taped=true):steps(0),c(slots),kind(policy) {
    if(K<=0||K>INT32_MAX/4) throw std::invalid_argument("invalid K");
    steps=4*K;
    save.assign(steps,-1);
    if(kind==Tape::Binomial) {
      if(c<=0) throw std::invalid_argument("missing starts");
      c=std::min(c,steps);
      save[0]=0;
      interval(0,steps,0,taped);
    } else {
      if(kind!=Tape::Full&&kind!=Tape::Pinned) throw std::invalid_argument("invalid checkpoint policy");
      c=steps;
      for(int i=steps-1;i>=0;--i) {
        save[i]=i;
        actions.push_back({i,i,i,-1});
      }
    }
    // Prove the version of every read before any allocation.
    std::vector<int> version(c+1,-1);
    for(int i=0;i<steps;++i) if(save[i]>=0) version.at(save[i])=i;
    int post=steps;
    for(auto op:actions) {
      if(version.at(op.from)!=op.first) throw std::logic_error("checkpoint version");
      if(op.first==op.last) {
        if(--post!=op.first) throw std::logic_error("post endpoint");
      } else {
        version.at(op.to)=op.last;
        recomputed+=op.last-op.first;
      }
    }
    if(post) throw std::logic_error("incomplete reverse");
  }
  int device_slots() const { return kind==Tape::Full?c:kind==Tape::Pinned?2:c+2; }
 private:
  // With the initial trajectory taped, distribute sweeps among the
  // c right-spine segments by marginal recomputation count. At depth r
  // their capacities sum to C(c+r+1,c)-1 (hockey-stick identity).
  // During recomputation only the left subtree pays for one more pass.
  static int split(int n,int slots,bool taped) {
    auto cap=[&](int c,int r){return cpu::capacity(c,r,n);};
    if(taped) {
      if(n<=slots) return 1;
      int r=1;
      while(cpu::capacity(slots,r+1,n+1)<=n) ++r;
      return std::min(cap(slots,r),n-(cpu::capacity(slots-1,r,n+1)-1));
    }
    int r=1;
    while(cap(slots,r)<n) ++r;
    return std::max(r>1?cap(slots,r-2):1,n-cap(slots-1,r));
  }
  void interval(int first,int end,int level,bool taped) {
    int available=c-level;
    while(end-first>1) {
      if(available==1) {
        --end;
        actions.push_back({first,end,level,c});
        actions.push_back({end,end,c,-1});
        continue;
      }
      int mid=first+split(end-first,available,taped);
      if(taped) save[mid]=level+1;
      else actions.push_back({first,mid,level,level+1});
      interval(mid,end,level+1,taped);
      taped=false; end=mid;
    }
    actions.push_back({first,first,level,-1});
  }
};
} // namespace swg::adj::gpu
