#pragma once
#include "adjoint/point/stage_a/dag.h"
#include "adjoint/point/stage_a/pull.h"
#include <limits>

namespace swg::adj {
// ADR-0009 Mode B, cold, Cartesian G=B. One co-resident native CUDA
// executor. Its exact layout is supplied by TExecReport, never a budget.
struct Plan {
  struct Region { std::string name; uint64_t offset,bytes; };
  uint64_t forward=0,arena=0;
  std::vector<Region> regions;
  uint64_t total() const { return forward+arena; }
  void add(const std::string& name,uint64_t count,uint64_t size) {
    auto cap=std::numeric_limits<uint64_t>::max()-total();
    require(cap>=255 && count && size && count<=(cap-255)/size,"arena overflow");
    regions.push_back({name,arena,count*size});
    arena+=(count*size+255)&~uint64_t(255);
  }
};

inline Plan swg_adj_plan_bytes(const M1PosTables& b,int B,int K,int c,uint64_t forward) {
  const auto& t=b.t;
  require(B>0 && K>0 && c>=1 && c<=K && forward,"invalid plan");
  require(t.mdc>0 && t.msc>0 && t.npoint>0 && t.max_sector_dirs>0 && b.base.ncols_dev>=kNumCols &&
          t.max_width>0 && b.ws_reals>0,"empty dimensions");
  // Compact indices in this witness are signed 32-bit.
  uint64_t N=uint64_t(t.npoint)*B,m=t.msc,D=t.mdc,W=t.max_sector_dirs;
  require(W<=D && N<=uint64_t(INT32_MAX)/m/D && b.base.ncols_dev<=kM1MaxCols,"compact index overflow");
  uint64_t C=b.base.ncols_dev,slots=uint64_t(t.max_width)*B;
  Plan p; p.forward=forward;
  p.add("binomial_starts",N*(m*D+C),sizeof(real)*c);
  p.add("working_endpoints",N*(m*D+C),sizeof(real)*2);
  p.add("live_state_bar",N*(m*D+C),sizeof(real));
  p.add("R",N*m*W,sizeof(real));
  p.add("P_cold",N*m*W,sizeof(real));
  p.add("table_bars_kw_cg_s2_facb_gx_gy",N*m,6*sizeof(adj_acc_t));
  p.add("depth_wind_and_parameter_bars",N,8*sizeof(adj_acc_t));
  p.add("reverse_children",N,4*sizeof(Children));
  p.add("reverse_order_owner_boundary_ptr",N+4*uint64_t(B),4*4*sizeof(int32_t));
  p.add("ROI_values_and_seeds",N,4*sizeof(real));
  p.add("iteration_log",uint64_t(B)*K,4*(sizeof(Trace)+sizeof(int32_t)));
  // Only max_width tasks per case are simultaneously live. Replay and
  // both source work arrays get independent storage from their cotangents.
  p.add("visit_spectra",slots*m*D,8*sizeof(real));
  p.add("visit_masks",slots*m*D,3*sizeof(uint8_t));
  p.add("visit_frequency_scalars",slots*m,16*sizeof(real));
  p.add("Thomas_rows",slots*m*W,sizeof(Row<real>)+sizeof(RowBar<real>));
  p.add("source_terms_and_bars",slots*m*D,32*sizeof(real));
  p.add("source_work_and_bars",slots,4*uint64_t(b.ws_reals)*sizeof(real));
  p.add("leader_and_reductions",slots,64*sizeof(adj_acc_t));
  p.add("slot_status",slots,sizeof(Trace));
  return p;
}
} // namespace swg::adj
