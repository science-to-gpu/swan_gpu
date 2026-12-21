#pragma once
#include "adjoint/contract/adj_contract.h"
#include "adjoint/primal/transport.h"

namespace swg::adj {
struct Children { int task[4]={-1,-1,-1,-1}; };
struct Reverse {
  std::vector<Children> children;
  std::vector<int> owner,boundary,serial,order,ptr;
  std::vector<int32_t> rev_succ_ptr,rev_succ,rev_indeg,rev_roots;
  int64_t checked=0;
  Reverse(const TTables& t,int s): children(t.npoint),owner(t.npoint,-1) {
    auto& f=t.sched[s];
    auto& e=t.exec_sched[s];
    int n=e.ntasks;
    require(e.dag_proven && int(f.order.size())==n,"unproven forward schedule");
    std::vector<int> levels(n);
    std::vector<sched::Conflict> edges;
    auto rid=[&](int i){return n-1-f.order[i];};
    rev_indeg.assign(n,0);
    std::vector<int32_t> out_deg(n,0);
    for(int i=0;i<n;++i) {
      int p=t.level_geom[s][i].k[0]-1;
      require(p>0&&owner.at(p)<0,"non-unique owner");
      owner[p]=i;
      levels[rid(i)]=f.nlevels()-1-f.level_of[f.order[i]];
      serial.push_back(e.rank_order[n-1-i]);
      for(int j=e.succ_ptr[i];j<e.succ_ptr[i+1];++j) {
        int v=e.succ[j];
        edges.push_back({rid(v),rid(i),sched::kRAW,0,p+1});
        ++out_deg[v];
        ++rev_indeg[i];
      }
    }
    rev_succ_ptr.assign(n+1,0);
    for(int i=0;i<n;++i) rev_succ_ptr[i+1]=rev_succ_ptr[i]+out_deg[i];
    rev_succ.resize(rev_succ_ptr[n]);
    auto cur=rev_succ_ptr;
    for(int i=0;i<n;++i)
      for(int j=e.succ_ptr[i];j<e.succ_ptr[i+1];++j)
        rev_succ[cur[e.succ[j]]++]=i;
    for(int u=0;u<n;++u) {
      std::sort(rev_succ.begin()+rev_succ_ptr[u],rev_succ.begin()+rev_succ_ptr[u+1]);
      for(int j=rev_succ_ptr[u];j<rev_succ_ptr[u+1];++j)
        require(levels[rid(u)]<levels[rid(rev_succ[j])],"reverse DAG orientation");
      if(rev_indeg[u]==0) rev_roots.push_back(u);
    }
    for(int i=0;i<n;++i) {
      auto flags=t.level_state[s][i].flags;
      if(flags&(kTDry|kTNoUpwind|kTNoBins)) continue;
      auto& g=t.level_geom[s][i];
      for(int j=0;j<((flags&kTSordup)?4:2);++j) {
        int p=g.k[j<2?j+1:j+3]-1;
        if(!p) continue;
        int& child=children.at(p).task[j];
        require(child<0,"duplicate child role");
        child=i;
        if(owner[p]>=0) {
          edges.push_back({rid(i),rid(owner[p]),sched::kRAW,0,p+1});
          require(std::binary_search(rev_succ.begin()+rev_succ_ptr[i],
                                     rev_succ.begin()+rev_succ_ptr[i+1],owner[p]),
                  "reverse child edge missing from transposed forward DAG");
        }
      }
    }
    auto rev=sched::schedule_from_levels(levels);
    auto check=sched::check_schedule(rev,n,edges);
    require(check.ok,check.first_violation);
    checked=check.edges_checked;
    ptr=rev.level_ptr;
    for(int r:rev.order) order.push_back(serial[r]);
    for(int p=1;p<t.npoint;++p) if(owner[p]<0) boundary.push_back(p);
  }
};
} // namespace swg::adj
