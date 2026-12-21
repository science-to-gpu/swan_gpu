#pragma once
#include "core/arena.h"
#include "phys/conv_reduce.h"
#include "phys/m1pos_point.h"
#include "point/m1pos_exec.h"

namespace swg::adj::gpu {
// Queue/CTA only. Use explicit workers and a fixed stored/OTF choice so no
// occupancy, device-free-memory query or executor construction enters plan().
// Mirrors executor_cuda.cuh:615-675 and m1pos_exec_cuda.cu:328-588. The live
// executor is given this exact budget and must report the same byte count.
inline int workers(const TTables& t,int B) {
  return int(std::min<int64_t>(int64_t(B)*t.max_width,2048)); // m1pos_budget_bytes
}
inline bool stored(const M1PosTables& b,int G) {
  return b.base.itriad==5&&uint64_t(G)*b.t.npoint*2*b.base.triad.msc4d*sizeof(real)<=kM1Qtl2StoredSoftCapBytes;
}
inline uint64_t native_bytes(const M1PosTables& b,int batch,int groups,uint64_t& ac2_offset,
                             uint64_t& col_offset,uint64_t& summary_offset) {
  auto& t=b.t;
  uint64_t B=batch,G=groups,n=t.npoint,m=t.msc,d=t.mdc,H=B*n;
  Arena a;
  auto reserve=[&](uint64_t bytes){a.reserve("native",bytes);};
  bool smem=b.mode==kM1ModeFast&&b.base.ws.cad<0&&!t.cloc.empty()&&!t.cgo_div_cloc.empty();
  int64_t slot=b.ws_reals;
  if(smem) {
    auto& p=b.base;
    slot=(p.iquad||b.precor_saved.iquad)?snl2_compact_scratch_reals(p.snl2,t.mdc):0;
    if(p.itriad==1) slot=std::max<int64_t>(slot,m)+2*d*p.triad.lta_rows;
    if(p.itriad==5) slot=std::max<int64_t>(slot,dcta_otf_tmp_reals(t.msc,p.triad.msc4d));
  }
  if(slot) reserve((slot+2*kTSlotGuard)*workers(t,batch)*sizeof(real));
  reserve(2*B*sizeof(int32_t));
  reserve(4*sizeof(unsigned long long)); // kXStatWords
  // Shift both anchors by one alignment unit without changing the total.
#ifdef SWG_ADJ_TEST_SHIFT_ARENA
  const uint64_t shift=G*n*m*4>256?256:0;
#else
  constexpr uint64_t shift=0;
#endif
  reserve(8*sizeof(int32_t)+shift); // kCtlWords
  uint64_t tasks=1;
  for(auto& s:t.exec_sched) tasks=std::max(tasks,B*s.ntasks);
  reserve(tasks*4); reserve(tasks*4);
  for(auto& s:t.exec_sched) {
    reserve((s.indeg.size()+1)*4); reserve((s.roots.size()+1)*4);
    if(!s.succ2.empty()) reserve((s.succ2.size()+2)*4);
    else { reserve(s.succ_ptr.size()*4); reserve((s.succ.size()+1)*4); }
  }
  reserve(H*m*d*4);
  ac2_offset=a.regions().back().offset;
  reserve(H*b.base.ncols_dev*4);
  col_offset=a.regions().back().offset;
  reserve(B*sizeof(M1PosCaseState));
  reserve(H*kConvNumArrays*4);
  reserve(B*sizeof(ConvCaseSummary));
  summary_offset=a.regions().back().offset;
  reserve(G*n);
  reserve(G*n*4);
  reserve(G*n*m*4-shift); // KWAVE
  for(int j=1;j<(smem?5:3);++j) reserve(G*n*m*4);
  reserve((7*m+2*d)*4);
  reserve(G*b.sbot.size()*sizeof(SbotEntry)); reserve(G*b.frcoef.size()*4);
  reserve(b.coslat.size()*4); reserve(b.tanlat.size()*4);
  reserve(b.base.iwind?H*sizeof(M1PosWPoint):0);
  reserve(b.base.iwind?H*d*4:0);
  for(int j=0;j<3;++j) reserve(b.forcing.frozen_p_ok?H*m*4:0);
  reserve(b.af11.size()*4); reserve(b.qtl1.size()*4);
  reserve(b.pair_is1.size()*2); reserve(b.pair_is2.size()*2);
  reserve(G*b.lta_qtl2.size()*4); reserve(H*2*4);
  reserve(4*sizeof(phys::M1PosFastViews));
  for(int s=0;s<4;++s) {
    reserve(G*t.level_geom[s].size()*sizeof(TTaskGeom));
    reserve(G*t.level_state[s].size()*sizeof(TTaskState));
  }
  if(stored(b,groups)) reserve(G*n*2*b.base.triad.msc4d*4);
  return a.planned_bytes();
}
} // namespace swg::adj::gpu
