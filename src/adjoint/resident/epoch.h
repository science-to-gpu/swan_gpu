#pragma once
#include "adjoint/resident/arena.h"
#include "adjoint/exec_cpu/reverse.h"

namespace swg::adj::gpu {
inline uint32_t projection(const cpu::Model& model) {
  auto& t=model.t;
  int ids[]={t.jhs,t.jubot,t.jpbot,t.jqb,t.jursel,t.jbiph};
  uint32_t mask=model.b.extra_zero<<kNumCols;
  for(int j=0;j<kNumCols;++j)
    if(std::find(t.zero_cols.begin(),t.zero_cols.end(),ids[j])!=t.zero_cols.end()||
       (t.itriad&&(j==kColURSELL||j==kColBIPH))) mask|=1u<<j;
  return mask;
}
inline void epoch(Layout& l,Data& d,const cpu::Model& m) {
  auto& t=m.t;
  auto& b=m.b;
  auto& a=m.a;
  d.npoint=t.mcgrd; d.mdc=t.mdc; d.msc=t.msc; d.W=b.t.max_sector_dirs;
  d.ncols=b.base.ncols_dev; d.icond=t.icond; d.mxc=t.mxc; d.myc=t.myc;
  d.idrag=m.in.idrag; d.bnaut=m.in.bnaut;
  d.zero=projection(m); d.params=b.t.params;
  d.first=m1pos_iter_params(b,1,0,true);
  d.next=m1pos_iter_params(b,2,0,true);
  for(int s=0;s<4;++s) {
    auto& r=m.dag[s];
    d.graph[s]={l.copy(b.t.level_geom[s]),l.copy(b.t.level_state[s]),l.copy(r.children),
                l.copy(r.order),l.copy(r.boundary),t.sweep[s].ksx,t.sweep[s].ksy};
  }
  d.gamma=a.gamma; d.alpha=a.alpha; d.cf=a.cf; d.depmin=t.depmin;
  d.grav=t.grav; d.pi=t.pi; d.ddir=t.ddir; d.frintf=t.frintf; d.frinth=m.in.frinth;
  d.tail=t.pwtail[0]; d.wind_floor=t.iwind?m.in.pwind.at(11):0; d.cdcap=m.in.cdcap;
  d.sig=l.copy(a.sig); d.ecos=l.copy(b.t.ecos); d.esin=l.copy(b.t.esin);
  d.spcdir=l.take(3*size_t(t.mdc),t.spcdir);
  d.dep=l.copy(a.dep); d.k=l.copy(a.k); d.cg=l.copy(a.cg); d.s2=l.copy(a.s2);
  d.facb=l.copy(a.facb); d.sigpow6=l.copy(b.sigpow6); d.af11=l.copy(a.af11);
  d.friction=l.copy(a.friction); d.qtl1=l.copy(a.qtl1); d.qtl2=l.copy(a.qtl2);
  d.dirdis=l.copy(a.dirdis); d.hp=l.copy(a.hp); d.fp=l.copy(a.fp); d.f2=l.copy(a.f2);
  d.sigpkd=l.copy(a.sigpkd); d.alpmd=l.copy(a.alpmd);
  d.pair_is1=l.copy(b.pair_is1); d.pair_is2=l.copy(b.pair_is2);
  // Inverse incidence in the serial pair order. Each frequency owner
  // receives L, H, lower and upper interpolation terms without atomics.
  if(t.itriad==5) {
    std::vector<std::vector<int>> by_freq(t.msc);
    int M=b.base.triad.msc4d;
    for(int j=0;j<M;++j) {
      int low=b.pair_is1.at(j),high=b.pair_is2.at(j);
      if(!(a.sig.at(high)-a.sig.at(low)>a.sig[0])) continue;
      int k=int(a.qtl1.at(j+M))-1;
      by_freq.at(low).push_back(4*j);
      by_freq.at(high).push_back(4*j+1);
      by_freq.at(k).push_back(4*j+2);
      by_freq.at(k+1).push_back(4*j+3);
    }
    std::vector<int> ptr{0},order;
    for(auto& row:by_freq) {
      order.insert(order.end(),row.begin(),row.end());
      ptr.push_back(int(order.size()));
    }
    d.pair_ptr=l.copy(ptr); d.pair_order=l.copy(order);
  }
  d.grid=l.take(size_t(t.mxc)*t.myc,t.kgrpnt);
  d.sbot=l.copy(b.sbot); d.wpt=l.copy(b.forcing.wpt); d.wind=l.copy(a.wind);
  d.boundary=l.copy(m.boundary); d.nbpt=int(m.boundary.size());
}
} // namespace swg::adj::gpu
