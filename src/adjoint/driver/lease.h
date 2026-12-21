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
#ifdef SWG_ADJ_CUDA
struct CachedCuda {
  int B=0,G=0;
  unsigned obs=0;
  std::vector<int> groups;
  Inputs ex_inputs,res_inputs;
  bool ex_valid=false,res_valid=false;
  // Destruction order: engine destroyed BEFORE requests/epochs (preserves ex->tab_).
  std::vector<std::shared_ptr<Epoch>> create_epochs;
  std::vector<std::shared_ptr<Epoch>> current_epochs;
  std::vector<cpu::Request> current_requests;
  std::unique_ptr<gpu::Engine> engine;
};
#endif
struct Lease {
  const Deck& d;
  int B,G;
  unsigned params,obs;
  std::vector<int> groups;
  std::vector<std::shared_ptr<Epoch>> epochs;
  std::vector<cpu::Request> requests;
  std::vector<Saved> saved;
  bool recycle_ok=true;
#ifdef SWG_ADJ_CUDA
  std::unique_ptr<CachedCuda> cached;
  std::vector<std::unique_ptr<gpu::Engine>> engines;
  Lease(const Deck& deck,const SwgAdjForwardRequest& r,std::unique_ptr<CachedCuda> reuse=nullptr)
      :d(deck),B(r.batch_size),G(r.n_groups),params(r.param_mask),obs(r.obs_mask),groups(B),
       cached(std::move(reuse)) {
#else
  Lease(const Deck& deck,const SwgAdjForwardRequest& r)
      :d(deck),B(r.batch_size),G(r.n_groups),params(r.param_mask),obs(r.obs_mask),groups(B) {
#endif
    for(int j=0;j<B;++j) {
      int g=r.case_groups?r.case_groups[j]:(G==1?0:j);
      valid(g>=0&&g<G,"case group");
      supported(!deck.cfg.backend||!deck.tile(G)||g==j,"tiled groups must be canonical");
      groups[j]=g;
    }
#ifdef SWG_ADJ_CUDA
    if(cached&&(deck.tile(G)||!deck.cfg.backend||cached->B!=B||cached->G!=G||
                cached->obs!=obs||cached->groups!=groups)) {
      cached.reset();
    }
#endif
  }

  std::vector<cpu::Seed> build_loss() const {
    std::vector<cpu::Seed> loss;
    for(int i=0;i<9;++i) if(obs&(1u<<i))
      for(int p:d.roi) loss.push_back({{Quantity(i),p},0});
    return loss;
  }

  std::vector<std::shared_ptr<Epoch>> build_epochs(const Inputs& values) const {
    std::vector<std::shared_ptr<Epoch>> out(B);
    std::vector<int> rep(G,-1);
    const size_t n=d.in.t.mcgrd,nb=d.in.t.nbins(),nbc=d.base->boundary.size();
    const size_t wind_stride=values[3].empty()?0:(d.cfg.varwi?2*n:2);
    const size_t bc_stride=values[4].empty()?0:(nbc*nb);
    const size_t init_stride=values[5].empty()?0:(n*nb);
    for(int j=0;j<B;++j) {
      int g=groups[j];
      if(rep[g]<0) {
        out[j]=std::make_shared<Epoch>(d,values,j,g);
        rep[g]=j;
      } else {
        int r=rep[g];
        bool wind_diff=wind_stride&&!same_slice(values[3],size_t(j)*wind_stride,size_t(r)*wind_stride,wind_stride);
        bool bc_diff=bc_stride&&!same_slice(values[4],size_t(j)*bc_stride,size_t(r)*bc_stride,bc_stride);
        bool init_diff=init_stride&&!same_slice(values[5],size_t(j)*init_stride,size_t(r)*init_stride,init_stride);
        if(!wind_diff&&!bc_diff&&!init_diff) out[j]=out[r];
        else out[j]=std::make_shared<Epoch>(d,*out[r],values,j,wind_diff);
      }
    }
    // Common-template fallback for untiled G > 1 when group schedule tokens
    // diverge or are zero (e.g. a group fell back from deck.rebind_tpl).
    if(d.cfg.backend&&!d.tile(G)&&G>1) {
      uint64_t tok0=out[0]->tables.sched_token;
      bool aligned=tok0!=0;
      for(int j=1;j<B&&aligned;++j) aligned=(out[j]->tables.sched_token==tok0);
      if(!aligned) {
        M1PosRebindTemplate tpl;
        M1PosRebindScratch scratch;
        std::string err;
        supported(m1pos_rebind_template_build(out[0]->in,&out[0]->tables,&tpl,&err),err);
        for(int g=0;g<G;++g) {
          int r=rep[g];
          if(r<0||r==0) continue;
          supported(m1pos_fast_rebind(tpl,out[r]->in,{},&out[r]->tables,&scratch,&err),err);
        }
        for(int j=0;j<B;++j) {
          int r=rep[groups[j]];
          if(j==r||out[j]==out[r]) continue;
          out[j]->tables=out[r]->tables;
          if(out[j]->in.t.iwind&&!values[3].empty()) {
            auto& in=out[j]->in;
            const float* wx=in.varwi?in.t.col(in.jwx2):nullptr;
            const float* wy=in.varwi?in.t.col(in.jwy2):nullptr;
            supported(build_m1pos_forcing(in,out[j]->tables.t,wx,wy,in.u10,in.wdic,in.varwi!=0,&out[j]->tables.forcing,&err),err);
          }
        }
      }
    }
    return out;
  }

  std::vector<cpu::Request> build_requests(const std::vector<std::shared_ptr<Epoch>>& eps) const {
    auto o=d.options(G);
    auto loss=build_loss();
    std::vector<cpu::Request> out;
    out.reserve(eps.size());
    for(auto& e:eps) {
      e->finish();
      cpu::Request req{*e->model,loss,o.K,o.tape==gpu::Tape::Binomial?o.starts:0};
      req.linear.mode=o.mode; req.convention=d.convention; req.monitor_increments=true;
      out.push_back(std::move(req));
    }
    return out;
  }

  void prepare(const Inputs& values,bool retain=true) {
#ifdef SWG_ADJ_CUDA
    if(d.cfg.backend&&!d.tile(G)) {
      std::vector<std::shared_ptr<Epoch>> built;
      if(cached&&cached->ex_valid) {
        if(same_inputs(values,cached->ex_inputs)) {
          if(retain&&(!cached->engine->has_resident()||!cached->res_valid||!same_inputs(values,cached->res_inputs))) {
            if(cached->current_requests.empty()) cached->current_requests=build_requests(cached->current_epochs);
            if(cached->engine->sync_resident(cached->current_requests)) {
              cached->res_inputs=values; cached->res_valid=true;
            } else {
              built=cached->current_epochs;
              cached.reset();
            }
          }
          if(cached) return;
        } else {
          built=build_epochs(values);
          bool depth_chg=!same_vec(values[0],cached->ex_inputs[0])||!same_vec(values[1],cached->ex_inputs[1])||
                         (!same_vec(values[2],cached->ex_inputs[2])&&(d.in.varfr||d.in.t.ibot==1));
          bool params_cf_chg=!same_vec(values[2],cached->ex_inputs[2])&&!d.in.varfr&&d.in.t.ibot>1;
          bool wind_chg=!same_vec(values[3],cached->ex_inputs[3]);
          bool ac2_chg=!same_vec(values[4],cached->ex_inputs[4])||!same_vec(values[5],cached->ex_inputs[5]);
          bool psurf_chg=!same_vec(values[6],cached->ex_inputs[6]);
          std::vector<const M1PosInput*> ins(B);
          std::vector<const M1PosTables*> tabs(B);
          for(int j=0;j<B;++j) { ins[j]=&built[j]->in; tabs[j]=&built[j]->tables; }
          std::string why;
          bool ok=!psurf_chg&&!params_cf_chg&&
                  cached->engine->try_update_forward(ins,tabs,depth_chg,wind_chg,ac2_chg,&why);
          if(ok) {
            cached->current_epochs=built;
            cached->current_requests.clear();
            cached->ex_inputs=values;
            cached->res_valid=false;
            if(retain) {
              cached->current_requests=build_requests(cached->current_epochs);
              if(cached->engine->sync_resident(cached->current_requests)) {
                cached->res_inputs=values; cached->res_valid=true;
              } else ok=false;
            }
          }
          if(ok) return;
          cached.reset();
        }
      }
      if(built.empty()) built=build_epochs(values);
      auto c=std::make_unique<CachedCuda>();
      c->B=B; c->G=G; c->obs=obs; c->groups=groups;
      c->create_epochs=built;
      c->current_epochs=built;
      c->ex_inputs=values;
      c->ex_valid=true;
      auto o=d.options(G);
      o.group_map=groups.data();
      if(retain) {
        c->current_requests=build_requests(c->current_epochs);
        c->engine=std::make_unique<gpu::Engine>(c->current_requests,o);
        c->res_inputs=values; c->res_valid=true;
      } else {
        std::vector<const M1PosInput*> ins(B);
        std::vector<const M1PosTables*> tabs(B);
        for(int j=0;j<B;++j) { ins[j]=&built[j]->in; tabs[j]=&built[j]->tables; }
        auto loss=build_loss();
        auto& b0=built[0]->tables;
        gpu::Footprint fp;
        if(b0.t.max_width==d.tables.t.max_width&&b0.ws_reals==d.tables.ws_reals&&
           b0.t.max_sector_dirs==d.tables.t.max_sector_dirs&&
           !std::memcmp(&b0.base,&d.tables.base,sizeof(b0.base))) {
          fp=gpu::footprint(*d.base,B,int(loss.size()),o);
        } else {
          built[0]->finish();
          fp=gpu::footprint(*built[0]->model,B,int(loss.size()),o);
        }
        o.lazy_resident=true;
        c->engine=std::make_unique<gpu::Engine>(ins,tabs,loss,d.convention,fp,o);
      }
      cached=std::move(c);
      return;
    }
#endif
    epochs=build_epochs(values);
#ifdef SWG_ADJ_CUDA
    if(d.cfg.backend&&d.tile(G)&&!retain) return;
#endif
    requests=build_requests(epochs);
  }
  void forward(const Tensors& out,bool retain,Record& log) {
#ifdef SWG_ADJ_CUDA
    if(d.cfg.backend) {
      if(!d.tile(G)) {
        try {
          auto metrics=cached->engine->forward(out.bindings(d.plan,0,B,G),retain,log.r.stream_handle_observed);
          log.collect(metrics,0);
        } catch(...) { recycle_ok=false; throw; }
        return;
      }
      if(!retain) {
        auto loss=build_loss();
        auto o=d.options(1);
        o.lazy_resident=true;
        for(int j=0;j<B;++j) {
          std::vector<const M1PosInput*> ins{&epochs[j]->in};
          std::vector<const M1PosTables*> tabs{&epochs[j]->tables};
          auto& bj=epochs[j]->tables;
          gpu::Footprint fp;
          if(bj.t.max_width==d.tables.t.max_width&&bj.ws_reals==d.tables.ws_reals&&
             bj.t.max_sector_dirs==d.tables.t.max_sector_dirs&&
             !std::memcmp(&bj.base,&d.tables.base,sizeof(bj.base))) {
            fp=gpu::footprint(*d.base,1,int(loss.size()),o);
          } else {
            epochs[j]->finish();
            fp=gpu::footprint(*epochs[j]->model,1,int(loss.size()),o);
          }
          auto engine=std::make_unique<gpu::Engine>(ins,tabs,loss,d.convention,fp,o);
          auto metrics=engine->forward(out.bindings(d.plan,j,B,G),false,log.r.stream_handle_observed);
          log.collect(metrics,j);
        }
        return;
      }
      for(int j=0;j<B;++j) {
        std::vector<cpu::Request> tile(requests.begin()+j,requests.begin()+j+1);
        auto o=d.options(1);
        auto engine=std::make_unique<gpu::Engine>(tile,o);
        auto metrics=engine->forward(out.bindings(d.plan,j,B,G),retain,log.r.stream_handle_observed);
        log.collect(metrics,j);
        engines.push_back(std::move(engine));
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
      if(!d.tile(G)) {
        try {
          auto result=cached->engine->backward(cot.bindings(d.plan,0,B,G),grad.bindings(d.plan,0,B,G,true),
                                               log.r.stream_handle_observed);
          log.collect(result,0);
          require(int(result.stops.size())==B,"incomplete device batch");
        } catch(...) { recycle_ok=false; throw; }
        return;
      }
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
