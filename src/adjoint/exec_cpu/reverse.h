#pragma once
#include "adjoint/exec_cpu/trajectory.h"
#include "adjoint/sched/binomial.h"

namespace swg::adj::cpu {
struct Seed { Node at; double weight; };
struct Request {
  const Model& model;
  std::vector<Seed> loss;
  int K=0,checkpoints=0; // 0 = natural stop / full tape
  Linearization linear{};
  Convention convention{};
  bool scatter=false,monitor_increments=false;
};
struct Certificate {
  int passes=0,matvecs=0;
  double defect=0,residual=0;
  uint64_t clamps=0;
  bool converged=false;
};
struct Report {
  Certificate cert;
  Trace trace;
  int K=0,peak_starts=0;
  uint64_t recomputed=0,boundary_edges=0;
  double terminal=0,peak=0,raw=0;
  std::vector<double> depth_increments;
};
struct Result {
  SwgAdjStatus status=SWG_ADJ_E_INVALID;
  std::string reason;
  Report report;
  std::vector<float> output;
  Direction grad{0};
};
inline void terminal(const Request& req,const X& end,Bar& bar,Result& r) {
  auto& m=req.model;
  require(!req.loss.empty(),"empty ROI");
  for(auto& u:req.loss) {
    finite(u.weight);
    auto y=node(m.in,m.b,end,u.at,req.convention);
    finite(y); r.output.push_back(y);
    pull_node(m.in,m.b,end,u.at,u.weight,bar,r.report.trace,req.convention);
  }
  r.report.peak=r.report.terminal=norm(end,bar);
}

struct ReverseRun {
  const Request& req;
  const Model& m;
  Result& result;
  Report& rep;
  SweepBar rev;
  TableBars tables;
  Bar bar;
  Point<float> slot;
  X pre,post;
  Trace tr;
  std::vector<X> starts;
  Vector previous;
  ReverseRun(const Request& q,Result& r)
    :req(q),m(q.model),result(r),rep(r.report),rev(m.t,m.b,m.a,q.linear),
     tables(m.b.t),bar(m.b),slot(m.b),pre(m.b),post(m.b),previous(m.t.mcgrd) {
    rev.tr.census=true;
  }
  void advance(X& x,int i) {
    if(i%4==0) project(m.t,m.b,x);
    m.sweep(i,x,slot,m.a,tr);
  }
  void monitor(const X& x) {
    for(auto* v:{&bar.a,&bar.col}) for(auto a:*v) rep.raw=std::max(rep.raw,std::abs(a));
    rep.peak=std::max(rep.peak,norm(x,bar));
  }
  void reverse(int i,const X& start) {
    int k=i/4+1,s=i%4;
    if(!s) { pre=start; project(m.t,m.b,pre); }
    auto& x=s?start:pre;
    rev.run(m.dag[s],s,k,m.cold(k),x,post,bar,tables,req.scatter);
    monitor(x);
    if(!s) {
      project(m.t,m.b,bar);
      rep.peak=std::max(rep.peak,norm(start,bar));
    }
    if(!s&&req.monitor_increments) {
      // Optional tail diagnostic. Final bars are pulled once.
      auto cut=tables;
      finish_tables(m.in,m.b,cut);
      double d=0;
      for(int p=1;p<m.t.mcgrd;++p) d+=sq(cut.depth[p]-previous[p]);
      previous.swap(cut.depth);
      finite(d); rep.depth_increments.push_back(std::sqrt(d));
    }
    post=start;
  }
  // Right interval first. post is exactly the state at 'end'. Re-use
  // its predecessor as the next post, never storing an entire K tape.
  void interval(int first,int end,int level) {
    int c=req.checkpoints-level;
    const auto& base=starts[level];
    while(end-first>1) {
      if(c==1) {
        pre=base;
        for(int i=first;i<end-1;++i) { advance(pre,i); ++rep.recomputed; }
        // reverse() needs the unprojected start after the pull. Protect
        // the column values when its working buffer aliases that start.
        auto saved=pre.col;
        reverse(--end,pre);
        post.col.swap(saved);
        continue;
      }
      int mid=first+split(end-first,c);
      starts.push_back(base);
      rep.peak_starts=std::max(rep.peak_starts,int(starts.size()));
      for(int j=first;j<mid;++j) { advance(starts.back(),j); ++rep.recomputed; }
#ifdef SWG_ADJ_GATE
      if(req.linear.fault==Linearization::NoCheckpoint&&level==0)
        std::fill(starts.back().a.begin(),starts.back().a.end(),0.f);
#endif
      interval(mid,end,level+1);
      starts.pop_back();
      end=mid;
    }
    reverse(first,base);
  }
  void forward() {
    int c=req.checkpoints;
    require(c>=0,"checkpoint count");
    post=m.start<float>();
    Stop stop(m.t,m.b,post);
    if(c) { starts.reserve(std::min(c,4*m.t.itermx)); starts.push_back(post); rep.peak_starts=1; }
    for(int k=1;k<=m.t.itermx;++k) {
      for(int s=0;s<4;++s) {
        if(!c) starts.push_back(post);
        advance(post,4*(k-1)+s);
      }
      rep.K=k;
      if(req.K?k==req.K:stop.converged(k,post)) break;
    }
  }
  // The lease owns the immutable end and forward starts. Each reverse call
  // owns its bar, table partials and mutable checkpoint stack.
  void backward(const std::vector<X>& saved) {
    monitor(post);
    rev.tr.stats.illcond=rep.trace.stats.illcond;
    try {
      if(req.checkpoints) {
        starts.reserve(std::min(req.checkpoints,4*rep.K));
        if(&saved!=&starts) starts.push_back(saved.at(0));
        interval(0,4*rep.K,0);
      } else for(int i=4*rep.K-1;i>=0;--i) reverse(i,saved.at(i));
    } catch(...) { rep.trace=rev.tr; throw; }
    rep.trace=rev.tr;
    rep.boundary_edges=rev.boundary_edges;
    if(rep.terminal>0&&rep.peak>1.e6*rep.terminal) throw std::overflow_error("state growth");
    result.grad=m.gradient(tables,bar,req.linear);
  }
  void run() {
    forward();
    terminal(req,post,bar,result);
    backward(starts);
  }
};
} // namespace swg::adj::cpu
