#pragma once
#include "adjoint/contract/adj_contract.h"
#include "capsule/capsule.h"
#include "point/m1pos_solve.h"
#include <cstdio>
#include <cstring>

namespace swg::adj {
struct Fixture {
  Capsule cap;
  M1PosInput in;
  M1PosTables b;
  std::string err;
  explicit Fixture(const char* path) {
    require(cap.load(path,&err),err);
    require(load_m1pos_input(CapsuleSource(cap),&in,&err),err);
    admit(in);
    rebuild();
  }
  void rebuild() {
    b = M1PosTables{};
    require(build_m1pos_tables(in,{},&b,&err),err);
  }
  uint64_t budget(int B=1) const {
    const auto& t = b.t;
    return m1pos_budget_bytes(B,1,t.npoint,t.mdc,t.msc,b.base.ncols_dev,b.ws_reals,t.max_width,
      !b.sbot.empty(),false,b.base.iwind!=0,b.forcing.frozen_p_ok,b.base.itriad,b.base.triad.msc4d,
      int(b.af11.size()),false,false,false);
  }
  template<class Visit> int run(int force,Visit&& visit,bool endpoints=true) {
    auto ex=make_m1pos_exec("cpu",b.mode,false,&err);
    require(bool(ex),err);
    TExecSpec spec{};
    spec.tab=&b.t;
    spec.ncase=1;
    spec.spcsig=in.t.spcsig;
    spec.budget_bytes=budget();
    M1PosExecOptions opt{};
    opt.qtl2_mode=M1Qtl2Mode::ForceOtf;
    require(ex->create_m1pos(spec,b,opt,&err),err);
    M1PosSolveConfig cfg;
    cfg.force_iterations=force;
    M1PosSolver solver(in,b,ex.get(),cfg);
    State<float> pre(b),post(b);
    solver.pack_m1cols(in.t.compda,pre.col.data());
    require(ex->upload_state(0,in.t.ac2,nullptr,&err),err);
    require(ex->upload_m1cols(0,pre.col.data(),&err),err);
    require(ex->reset_counters(&err) && solver.begin(&err),err);
    auto download=[&](State<float>& x) {
      require(ex->download_state(0,x.a.data(),nullptr,nullptr,&err),err);
      require(ex->download_m1cols(0,x.col.data(),&err),err);
    };
    while (!solver.all_finished()) {
      require(solver.begin_iteration(&err),err);
      if (endpoints) download(pre);
      for (int s=0;s<4;++s) {
        require(solver.sweep(s,&err),err);
        if (endpoints) {
          download(post);
          visit(solver.iteration(),s,pre,post);
          std::swap(pre,post);
        }
      }
      require(solver.end_iteration(&err),err);
    }
    require(solver.finish(&err) && !solver.case_failed(0),err);
    if (!endpoints) {
      download(post);
      visit(solver.iteration(),3,pre,post);
    }
    return solver.iteration();
  }
};
struct Compare {
  uint64_t compared=0, mismatch=0, visits=0;
  template<class T> void compare(const std::vector<T>& x,const std::vector<float>& y,
                                const char* field,int it,int s) {
    require(x.size()==y.size() && !x.empty(),"missing state");
    compared+=x.size();
    for (size_t j=0;j<x.size();++j) {
      float a=value(x[j]);
      if (!std::isfinite(a) || std::memcmp(&a,&y[j],4)) {
        if (mismatch++<4) std::fprintf(stderr,"%s[%zu] K=%d S=%d %a expected %a\n",field,j,it,s+1,a,y[j]);
      }
    }
  }
};
} // namespace swg::adj
