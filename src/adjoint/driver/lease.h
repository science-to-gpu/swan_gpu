#pragma once
#include "adjoint/driver/tensor.h"
#include <numeric>

namespace swg::adj::driver {
inline SwgAdjStatus cause(const Trace& t) {
  if(t.counters[kAdjCntReplayMismatch]) return SWG_ADJ_E_INTERNAL;
  if(t.stats.n_delta_nonfinite) return SWG_ADJ_E_NONFINITE;
  if(t.counters[kAdjCntPivotGuard]||t.counters[kAdjCntSingularity]) return SWG_ADJ_E_NONDIFF;
  if(t.counters[kAdjCntMadsenLimit]) return SWG_ADJ_E_UNSTABLE;
  return SWG_ADJ_OK;
}
struct Record {
  Receipt& r;
  int* status;
  int* steps;
  int B;
  bool active=false;
  Record(Receipt& receipt,int* cs,int* ck,int count):r(receipt),status(cs),steps(ck),B(count) {}
  void begin(Spans& spans,unsigned cap) {
    valid((status||steps)?cap>=unsigned(B):cap==0,"telemetry capacity");
    spans.host(status,cap,true); spans.host(steps,cap,true);
    active=true;
    if(status) std::fill_n(status,B,INT32_MIN);
    if(steps) std::fill_n(steps,B,0);
  }
  void finish(int rc) {
    if(active&&status) for(int j=0;j<B;++j) if(status[j]==INT32_MIN) status[j]=rc;
  }
  void note(int j,int K,int code) {
    r.k_executed=std::max(r.k_executed,K);
    if(status) status[j]=code;
    if(steps) steps[j]=K;
  }
  void growth(double peak,double terminal,double raw,double tail) {
    if(terminal) {
      r.g4_terminal_zero=0;
      r.g4_action_weighted_ratio=std::max(r.g4_action_weighted_ratio,peak/terminal);
    }
    r.g4_raw_max_cotangent=std::max(r.g4_raw_max_cotangent,raw);
    r.tail_increment_ratio=std::max(r.tail_increment_ratio,tail);
  }
  void census(const Trace& t) {
    r.n_replay_mismatches+=t.counters[kAdjCntReplayMismatch];
    r.n_madsen_limits+=t.counters[kAdjCntMadsenLimit];
    r.n_singularity_guards+=t.counters[kAdjCntSingularity];
    r.n_pivot_guards+=t.counters[kAdjCntPivotGuard];
    r.n_philim_clamps+=t.branch[Limiter].ones;
    r.n_delta_nonfinite+=t.stats.n_delta_nonfinite;
    r.n_delta_clamped+=t.stats.n_delta_clamped;
    r.max_delta_diag_ratio=std::max(r.max_delta_diag_ratio,t.stats.max_ratio);
    r.n_floor_dia+=t.stats.dia_floor; r.n_floor_dcta+=t.stats.dcta_floor; r.n_floor_wcap+=t.stats.bb_zero;
    r.n_dir_dspr_illcond+=t.stats.illcond;
  }
#ifdef SWG_ADJ_CUDA
  void collect(const gpu::Metrics& metrics,int offset) {
    auto number=[](unsigned bits) { real f; std::memcpy(&f,&bits,4); return double(f); };
    SwgAdjStatus failure=SWG_ADJ_OK;
    for(size_t j=0;j<metrics.counts.size();++j) {
      const auto& c=metrics.counts[j];
      auto code=gpu::status(c);
      if(failure==SWG_ADJ_OK) failure=code;
      note(offset+int(j),metrics.stops.at(j),code);
      r.n_replay_mismatches+=c.diff; r.n_pivot_guards+=c.pivot; r.n_madsen_limits+=c.newton;
      r.n_singularity_guards+=c.nondiff; r.n_philim_clamps+=c.philim;
      r.n_delta_nonfinite+=c.nonfinite; r.n_delta_clamped+=c.clamped;
      r.max_delta_diag_ratio=std::max(r.max_delta_diag_ratio,number(c.max_ratio));
      r.n_floor_dia+=c.dia_floor; r.n_floor_dcta+=c.dcta_floor; r.n_floor_wcap+=c.bb_zero;
      r.n_dir_dspr_illcond+=c.illcond;
      growth(number(c.peak),number(c.terminal),number(c.raw),
             c.first_increment?c.last_increment/c.first_increment:0.);
    }
    if(failure!=SWG_ADJ_OK) throw Failure(Status(failure),"CUDA solve or reverse guard");
  }
#endif
};
struct Saved {
  cpu::X end;
  std::vector<cpu::X> starts;
  int K;
};
struct Lease {
  const Deck& d;
  int B,G;
  unsigned params,obs;
  std::vector<int> groups;
  std::vector<std::unique_ptr<Epoch>> epochs;
  std::vector<cpu::Request> requests;
  std::vector<Saved> saved;
#ifdef SWG_ADJ_CUDA
  std::vector<std::unique_ptr<gpu::Engine>> engines;
#endif
  Lease(const Deck& deck,const SwgAdjForwardRequest& r):d(deck),B(r.batch_size),G(r.n_groups),
      params(r.param_mask),obs(r.obs_mask),groups(B) {
    for(int j=0;j<B;++j) {
      int g=r.case_groups?r.case_groups[j]:(G==1?0:j);
      valid(g>=0&&g<G,"case group");
      supported(!deck.cfg.backend||!deck.tile(G)||g==j,"tiled groups must be canonical");
      groups[j]=g;
    }
  }
  void prepare(const Inputs& values) {
    for(int j=0;j<B;++j) epochs.emplace_back(std::make_unique<Epoch>(d,values,j,groups[j]));
#ifdef SWG_ADJ_CUDA
    if(d.cfg.backend&&B>1&&!d.tile(G)) {
      auto& first=*epochs.front();
      M1PosRebindTemplate tpl;
      std::string err;
      supported(m1pos_rebind_template_build(first.in,&first.tables,&tpl,&err),err);
      for(int j=1;j<B;++j) {
        auto& e=*epochs[j];
        M1PosRebindScratch scratch;
        supported(m1pos_fast_rebind(tpl,e.in,{},&e.tables,&scratch,&err),err);
      }
    }
#endif
    for(auto& e:epochs) {
      e->finish();
      auto o=d.options(G);
      cpu::Request req{*e->model,{},o.K,o.tape==gpu::Tape::Binomial?o.starts:0};
      req.linear.mode=o.mode; req.convention=d.convention; req.monitor_increments=true;
      for(int i=0;i<9;++i) if(obs&(1u<<i))
        for(int p:d.roi) req.loss.push_back({{Quantity(i),p},0});
      requests.push_back(std::move(req));
    }
  }
  void forward(const Tensors& out,bool retain,Record& log) {
#ifdef SWG_ADJ_CUDA
    if(d.cfg.backend) {
      int width=d.tile(G)?1:B;
      for(int j=0;j<B;j+=width) {
        std::vector<cpu::Request> tile(requests.begin()+j,requests.begin()+j+width);
        auto o=d.options(width==B?G:1);
        if(width==B) o.group_map=groups.data();
        auto engine=std::make_unique<gpu::Engine>(tile,o);
        auto metrics=engine->forward(out.bindings(d.plan,j,B,G),retain,log.r.stream_handle_observed);
        log.collect(metrics,j);
        if(retain) engines.push_back(std::move(engine));
      }
      return;
    }
#endif
    for(int j=0;j<B;++j) {
      auto& q=requests[j];
      auto& m=q.model;
      cpu::Result result;
      cpu::ReverseRun run(q,result);
      try {
        run.forward();
        for(size_t i=0;i<q.loss.size();++i) {
          auto u=q.loss[i].at;
          auto a=run.post.a.data()+size_t(u.p)*m.t.nbins();
          float y;
          if(u.q==Quantity::HS||u.q==Quantity::HS2) {
            float h=roi_hs(m.t,a);
            y=u.q==Quantity::HS?h:h*h;
          } else y=node(m.in,m.b,run.post,u,q.convention);
          write(*out.v[int(u.q)],size_t(j)*d.roi.size()+i%d.roi.size(),y);
        }
        if(out.v[9]) for(size_t i=0;i<run.post.a.size();++i)
          write(*out.v[9],j*run.post.a.size()+i,run.post.a[i]);
      } catch(const Nondiff&) {
        log.census(run.tr);
        ++log.r.n_singularity_guards;
        log.note(j,result.report.K,SWG_ADJ_E_NONDIFF);
        throw;
      } catch(...) {
        log.census(run.tr);
        if(auto code=cause(run.tr);code!=SWG_ADJ_OK) throw Failure(Status(code),"CPU forward guard");
        throw;
      }
      log.note(j,result.report.K,SWG_ADJ_OK);
      if(retain) saved.push_back({std::move(run.post),std::move(run.starts),result.report.K});
    }
  }
  void backward(const Tensors& cot,const Tensors& grad,Record& log) {
    log.r.g4_terminal_zero=1;
#ifdef SWG_ADJ_CUDA
    if(d.cfg.backend) {
      int j=0;
      for(auto& engine:engines) {
        auto result=engine->backward(cot.bindings(d.plan,j,B,G),grad.bindings(d.plan,j,B,G,true),
                                     log.r.stream_handle_observed);
        log.collect(result,j);
        j+=int(result.stops.size());
      }
      require(j==B,"incomplete device batch");
      return;
    }
#endif
    std::array<cpu::Vector,7> total;
    for(int k=0;k<7;++k) if(grad.v[k]) total[k].resize(grad.v[k]->numel);
    for(int j=0;j<B;++j) {
      auto& q=requests[j];
      auto& m=q.model;
      auto& tape=saved.at(j);
      cpu::Result result;
      auto& rep=result.report;
      rep.K=tape.K;
      cpu::ReverseRun run(q,result);
      // K is known even if the terminal seed or a reverse visit fails.
      if(log.steps) log.steps[j]=tape.K;
      log.r.k_executed=std::max(log.r.k_executed,tape.K);
      run.post=tape.end;
      try {
        if(cot.v[9]) for(size_t i=0;i<run.bar.a.size();++i)
          run.bar.a[i]=read(*cot.v[9],j*run.bar.a.size()+i);
        for(size_t i=0;i<q.loss.size();++i) {
          auto u=q.loss[i].at;
          auto x=cot.v[int(u.q)];
          if(x) pull_node(m.in,m.b,run.post,u,read(*x,size_t(j)*d.roi.size()+i%d.roi.size()),
                          run.bar,rep.trace,q.convention);
        }
        rep.peak=rep.terminal=cpu::norm(run.post,run.bar);
        run.backward(tape.starts);
      } catch(const Nondiff&) {
        log.census(rep.trace);
        if(!rep.trace.counters[kAdjCntSingularity]) ++log.r.n_singularity_guards;
        log.note(j,rep.K,SWG_ADJ_E_NONDIFF);
        throw;
      } catch(...) {
        log.census(rep.trace);
        if(auto code=cause(rep.trace);code!=SWG_ADJ_OK) throw Failure(Status(code),"CPU reverse guard");
        throw;
      }
      log.census(rep.trace);
      auto& c=rep.depth_increments;
      double ratio=c.front()?c.back()/c.front():0;
      log.growth(rep.peak,rep.terminal,rep.raw,ratio);
      ensure(ratio<=1.e6,Status::certificate,"growing tail");
      auto& g=result.grad;
      size_t group=groups[j],n=m.t.mcgrd;
      auto add=[&](int k,size_t index,double v) { if(grad.v[k]) total[k].at(index)+=v; };
      for(size_t p=0;p<n;++p) {
        add(0,group*n+p,g.depth[p]);
        if(d.cfg.varfr) add(2,group*n+p,g.friction[p]);
        size_t row=d.cfg.varwi?n:1,offset=size_t(j)*2*row+(d.cfg.varwi?p:0);
        add(3,offset,g.wind_x[p]); add(3,offset+row,g.wind_y[p]);
      }
      add(1,group,g.wlev);
      if(!d.cfg.varfr) add(2,group,g.cf);
      add(6,group*2,g.alpha); add(6,group*2+1,g.gamma);
      for(size_t i=0;i<g.bc_spec.size();++i) add(4,j*g.bc_spec.size()+i,g.bc_spec[i]);
      for(size_t i=0;i<g.initial_ac2.size();++i) add(5,j*g.initial_ac2.size()+i,g.initial_ac2[i]);
      log.note(j,rep.K,SWG_ADJ_OK);
    }
    for(int k=0;k<7;++k) for(size_t i=0;i<total[k].size();++i) write(*grad.v[k],i,total[k][i]);
  }
};
} // namespace swg::adj::driver
