#include "stage_b/common.h"

int main(int argc,char** argv) try {
  using namespace swg::adj;
  using namespace swg::adj::test;
  require(argc==6,"capsule mode c K output");
  Fixture f(argv[1]);
  Model m(f.in,f.b);
  Linearization lin;
  lin.mode=parse_mode(argv[2]);
  Request req{m,{},std::stoi(argv[4]),std::stoi(argv[3]),lin};
  req.monitor_increments=true;
  if(m.t.mxc==9) {
    for(int q=0;q<10;++q) {
      if(q==int(Q::DISSURF)&&!m.b.base.ladds) continue;
      req.loss.push_back({target(m,Q(q)),.1*(q+1)});
    }
  } else {
    Probe points(f,1);
    for(int p:points.roi) req.loss.push_back({{Q::HS,p},1.});
  }
  std::cerr<<"tape c="<<req.checkpoints<<" K="<<req.K<<" seeds="<<req.loss.size()<<"\n";
  auto r=evaluate(req); check(r);
  auto& rep=r.report;
  auto& tr=rep.trace;
  auto& st=tr.stats;
  require(rep.terminal>0&&rep.peak<=1.e6*rep.terminal&&!st.n_delta_nonfinite,"norm");
  if(req.checkpoints) require(rep.peak_starts<=req.checkpoints&&rep.recomputed,"empty replay");
  std::ofstream out(argv[5],std::ios::binary);
  auto write=[&](auto& x) {
    uint64_t bytes=x.size()*sizeof(x[0]);
    out.write(reinterpret_cast<const char*>(&bytes),sizeof(bytes));
    if(bytes) out.write(reinterpret_cast<const char*>(x.data()),bytes);
  };
  auto& g=r.grad;
  Vector scalars{g.cf,g.wlev,g.alpha,g.gamma};
  write(r.output); write(scalars); write(g.depth); write(g.wind_x); write(g.wind_y);
  write(g.friction); write(g.bc_spec); write(g.initial_ac2);
  out.close(); require(bool(out),"write comparison");
  std::cout<<std::setprecision(17)<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"mode\":\""<<argv[2]
           <<"\",\"K\":"<<rep.K<<",\"c\":"<<req.checkpoints<<",\"peak_starts\":"<<rep.peak_starts
           <<",\"recomputed\":"<<rep.recomputed<<",\"boundary_edges\":"<<rep.boundary_edges
           <<",\"weighted_ratio\":"<<rep.peak/rep.terminal<<",\"shifted\":"<<st.shifted
           <<",\"n_delta_nonfinite\":"<<st.n_delta_nonfinite<<",\"n_delta_clamped\":"<<st.n_delta_clamped
           <<",\"max_delta_ratio\":"<<st.max_ratio<<",\"dia_floor\":"<<st.dia_floor
           <<",\"dcta_floor\":"<<st.dcta_floor<<",\"bb_zero\":"<<st.bb_zero
           <<",\"initial_ac2\":"<<g.initial_ac2.size()<<",\"bc_spec\":"<<g.bc_spec.size()
           <<",\"trace\":";
  trace_json(tr);
  std::cout<<",\"depth_increments\":[";
  for(size_t j=0;j<rep.depth_increments.size();++j) std::cout<<(j?",":"")<<rep.depth_increments[j];
  std::cout<<"]}\n";
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
