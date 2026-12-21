#include "witness.h"
#include "stage_a/dot.h"
#include "adjoint/contract/plan.h"
#include <cuda_runtime.h>
#include <random>
#include <numeric>

namespace swg::adj::witness {
void check(cudaError_t code) {
  if(code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
struct Buffers {
  std::vector<void*> ptrs;
  size_t bytes=0;
  template<class T> T* allocate(size_t n) {
    T* p=nullptr;
    check(cudaMalloc(&p,sizeof(T)*n));
    ptrs.push_back(p); bytes+=sizeof(T)*n;
    return p;
  }
  template<class T> T* copy(const std::vector<T>& x) {
    T* p=allocate<T>(x.size());
    check(cudaMemcpy(p,x.data(),sizeof(T)*x.size(),cudaMemcpyHostToDevice));
    return p;
  }
  ~Buffers(){ for(auto p:ptrs) cudaFree(p); }
};

void audit(Fixture& f,int B) {
  auto& t=f.in.t; auto& b=f.b;
  require(t.msc==32&&t.mdc==36&&(B==1?(t.mxc==99&&t.myc==89):(B==8&&t.mxc==100&&t.myc==100)),
          "allocation shape");
  M1PosRebindTemplate tpl;
  if(B>1) require(m1pos_rebind_template_build(f.in,&b,&tpl,&f.err),f.err);
  TExecSpec spec{};
  spec.tab=&b.t; spec.ncase=B; spec.spcsig=t.spcsig; spec.executor="queue"; spec.mapping="cta";
  spec.budget_bytes=m1pos_budget_bytes(B,B,b.t.npoint,t.mdc,t.msc,b.base.ncols_dev,b.ws_reals,
    b.t.max_width,!b.sbot.empty(),false,b.base.iwind!=0,b.forcing.frozen_p_ok,b.base.itriad,
    b.base.triad.msc4d,int(b.af11.size()),false,false,false);
  M1PosExecOptions opt{}; opt.ndepth=opt.nforcing=B;
  opt.qtl2_mode=M1Qtl2Mode::ForceOtf;
  size_t start,total,before,after,freed;
  check(cudaMemGetInfo(&start,&total));
  auto ex=make_m1pos_exec("cuda",b.mode,false,&f.err);
  require(bool(ex)&&ex->create_m1pos(spec,b,opt,&f.err),f.err);
  check(cudaDeviceSynchronize());
  auto report=ex->report();
  require(report.arena_allocations==1&&report.arena_late_requests==0,"forward arena");
  auto plan=swg_adj_plan_bytes(b,B,18,3,report.arena_bytes);
  check(cudaMemGetInfo(&before,&total));
  require(plan.arena<=before&&plan.total()<=total,"plan rejected");
  void* ptr=nullptr;
  check(cudaMalloc(&ptr,plan.arena));
  check(cudaMemset(ptr,0,plan.arena));
  check(cudaDeviceSynchronize());
  check(cudaMemGetInfo(&after,&total));
  check(cudaFree(ptr));
  check(cudaMemGetInfo(&freed,&total));
  require(after<before&&after<freed&&plan.total()<=(11ull<<30),"allocation audit");
  std::cout<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"shape\":["<<t.mxc<<","<<t.myc<<","<<t.mdc<<","<<t.msc
    <<"],\"B\":"<<B<<",\"G\":"<<ex->ndepth()<<",\"K\":18,\"c\":3,\"W\":"<<b.t.max_sector_dirs
    <<",\"npoint\":"<<b.t.npoint<<",\"C\":"<<b.base.ncols_dev<<",\"arena_bytes\":"<<plan.arena
    <<",\"forward_bytes\":"<<plan.forward<<",\"total_bytes\":"<<plan.total()<<",\"device_bytes\":"<<total
    <<",\"free_start\":"<<start<<",\"free_after_forward\":"<<before<<",\"free_at_peak\":"<<after
    <<",\"free_after_release\":"<<freed<<",\"regions\":[";
  for(auto& r:plan.regions)
    std::cout<<(r.offset?",":"")<<"[\""<<r.name<<"\","<<r.offset<<","<<r.bytes<<"]";
  std::cout<<"]}\n";
}

struct Recorded {
  int shifted=0;
  int caps=0,bsbt=0,sordup=0,positive_bins=0,edges=0;
  int N,m,D,W;
  Reverse dag;
  View u{};
  std::vector<real> old,cad,terminal,predicted;
  std::vector<uint8_t> mask,positive,clamp;
  std::vector<Row<real>> row;
  std::vector<Freq> freq;
  std::vector<double> shift;
  State<float> post;
  explicit Recorded(Fixture& f,Mode mode): N(f.in.t.mcgrd),m(f.in.t.msc),D(f.in.t.mdc),W(f.b.t.max_sector_dirs),
      dag(f.b.t,0),old(N*m*D),cad(old.size()),terminal(old.size()),predicted(old.size()),mask(N*D),
      positive(old.size()),clamp(old.size()),row(N*m*W),freq(N*m),shift(row.size()),post(f.b) {
    auto& b=f.b; auto& t=b.t;
    auto mp=m1pos_iter_params(b,1,0,true);
    Point<float> z(b); State<float> scratch(b);
    Trace tr; Direction d(N);
    tr.linear.mode=mode;
    tr.linear.check(f.in.t.iquad,f.in.t.iwind);
    Tables<float> a(f.in,b,d,0,tr);
    Compare cmp;
    f.run(1,[&](int,int s,auto& pre,auto& end){
      if(s) return;
      post=end; scratch=pre;
      for(int j:dag.order) {
        auto& st=t.level_state[s][j];
        auto& g=t.level_geom[s][j];
        int p=g.k[0]-1;
        adj_point_primal(b,a,mp,s,j,true,pre,end,scratch,z,tr);
        if(st.flags&(kTDry|kTNoUpwind|kTNoBins)) continue;
        if(st.flags&kTSordup) ++sordup;
        else ++bsbt;
        caps+=z.capped;
        std::copy(z.predicted.begin(),z.predicted.end(),predicted.begin()+p*m*D);
        std::copy(z.mask.begin(),z.mask.end(),mask.begin()+p*D);
        std::copy(z.old.begin(),z.old.end(),old.begin()+p*m*D);
        std::copy(z.cad.begin(),z.cad.end(),cad.begin()+p*m*D);
        for(int i=0;i<m;++i) {
          auto& h=z.f[i];
          int o=p*m+i;
          freq[o]={h.scale,h.ca,h.cx,h.cy,mp.pn30>0?mp.pn30*a.sig[i]:0.f,a.sig[i]/a.k[o],z.fac,z.energy,z.emax,b.sigpow6[m+i],
                   prepare_shift(z,a,mp,i,st.idcmin,st.idcmax-st.idcmin+1,tr)};
          shifted+=freq[o].shifted;
          for(int r=0;r<=st.idcmax-st.idcmin;++r) {
            row[o*W+r]=z.rows[i*W+r];
            if(freq[o].shifted) {
              row[o*W+r].t=z.assembled[i*W+r].d;
              shift[o*W+r]=z.tmp[r].shift;
              row[o*W+r].n=real(shift[o*W+r]);
              require(std::isfinite(row[o*W+r].n),"FP32 shift overflow");
            }
            int d0=dir(st.idcmin,r,D),idx=o*D+d0;
            positive[idx]=z.predicted[i*D+d0]>0;
            positive_bins+=positive[idx]&&z.mask[d0];
            clamp[idx]=post.a[idx]!=z.solved[i*D+d0];
          }
        }
      }
      cmp.compare(scratch.a,end.a,"AC2",1,0); cmp.compare(scratch.col,end.col,"cols",1,0);
    });
    require((!tr.linear.implicit()||(shifted&&tr.stats.shifted&&mp.iquad==2))&&!cmp.mismatch&&tr.valid()&&bsbt&&sordup&&positive_bins,"witness coverage");
    auto& bounds=f.in.t.sweep[0];
    u={t.params,W,bounds.ksx,bounds.ksy,t.level_geom[0].data(),t.level_state[0].data(),dag.children.data(),
       t.cgo.data(),post.a.data(),t.ecos.data(),t.esin.data(),old.data(),cad.data(),predicted.data(),mask.data(),
       positive.data(),clamp.data(),row.data(),freq.data(),shift.data()};
    for(int p:dag.boundary) for(int j:dag.children[p].task) edges+=j>=0;
    require(edges>0,"missing unvisited pull");
    Noise random{36468};
    for(size_t j=0;j<terminal.size();++j) terminal[j]=float(random());
  }
  View upload(Buffers& mem,Fixture& f) const {
    auto& t=f.b.t;
    return {u.t,W,u.ksx,u.ksy,mem.copy(t.level_geom[0]),mem.copy(t.level_state[0]),
      mem.copy(dag.children),mem.copy(t.cgo),mem.copy(post.a),mem.copy(t.ecos),mem.copy(t.esin),
      mem.copy(old),mem.copy(cad),mem.copy(predicted),mem.copy(mask),mem.copy(positive),mem.copy(clamp),mem.copy(row),mem.copy(freq),nullptr};
  }
};

struct Metric {
  double aa=0,bb=0,ab=0,dd=0;
  size_t bitdiff=0;
  template<class T> void compare(const T* dev,const std::vector<double>& ref,int pass,std::vector<T>& first) {
    std::vector<T> host(ref.size());
    check(cudaMemcpy(host.data(),dev,host.size()*sizeof(T),cudaMemcpyDeviceToHost));
    if(!pass) first=host;
    for(size_t j=0;j<host.size();++j) {
      double a=ref[j],b=host[j];
      require(std::isfinite(a)&&std::isfinite(b),"nonfinite mixed result");
      aa+=a*a; bb+=b*b; ab+=a*b; dd+=(a-b)*(a-b);
      if(std::memcmp(&host[j],&first[j],sizeof(T))) ++bitdiff;
    }
  }
  double rel() const { return std::sqrt(dd/aa); }
  double dot() const { return std::abs(ab-aa)/aa; }
  double cos() const { return ab/std::sqrt(aa*bb); }
};

void run(Fixture& f,int perms,Mode mode) {
  Recorded rec(f,mode);
  auto& dag=rec.dag;
  int m=rec.m,nm=rec.N*m;
  int nb=nm*rec.D,nr=nm*rec.W;
  std::vector<double> state(rec.terminal.begin(),rec.terminal.end()),R(nr),P(nr),cad(nb),
    gx(nm),gy(nm),cg(nm);
  std::vector<RowBar<double>> row(nr);
  std::vector<int> guards(nm);
  Bars<double> ref={state.data(),R.data(),P.data(),cad.data(),row.data(),gx.data(),gy.data(),cg.data(),guards.data()};
  // Reference traverses the actual compact serial IDs backwards.
  std::vector<double> partial(m);
  for(int j:dag.serial) {
    for(int i=0;i<m;++i) {
      task(rec.u,ref,j,i);
      partial[i]=cap_partial(rec.u,ref,j,i);
    }
    double be=energy_bar(rec.u,j,partial.data());
    for(int i=0;i<m;++i) predictor(rec.u,ref,j,i,be);
  }
  double boundary=0;
  for(int q:dag.boundary) for(int i=0;i<m;++i) {
    cg[q*m+i]+=gather(rec.u,ref,q,i);
    boundary+=std::abs(cg[q*m+i]);
  }
  require(boundary>0&&std::accumulate(guards.begin(),guards.end(),0)==0,"CPU witness guards");
  Buffers mem;
  View u=rec.upload(mem,f);
  Bars<real> v={mem.allocate<real>(nb),mem.allocate<real>(nr),mem.allocate<real>(nr),
    mem.allocate<real>(nb),mem.allocate<RowBar<real>>(nr),mem.allocate<double>(nm),
    mem.allocate<double>(nm),mem.allocate<double>(nm),mem.allocate<int>(nm)};
  int* seq=mem.allocate<int>(dag.order.size()+dag.boundary.size());
  std::vector<real> first_a,first_r,first_p;
  std::vector<double> first_x,first_y,first_cg;
  std::mt19937 gen(9134);
  double maxrel=0,maxdot=0,mincos=1;
  size_t diff=0;
  for(int pass=0;pass<=perms;++pass) {
    auto order=dag.order;
    int L=int(dag.ptr.size())-1;
    if(pass) {
      for(int l=0;l<L;++l) std::shuffle(order.begin()+dag.ptr[l],order.begin()+dag.ptr[l+1],gen);
      require(order!=dag.order,"empty permutation");
    }
    order.insert(order.end(),dag.boundary.begin(),dag.boundary.end());
    check(cudaMemcpy(seq,order.data(),order.size()*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMemcpy(v.state,rec.terminal.data(),nb*sizeof(real),cudaMemcpyHostToDevice));
    for(auto p:{v.R,v.P}) check(cudaMemset(p,0,nr*sizeof(real)));
    check(cudaMemset(v.cad,0,nb*sizeof(real)));
    for(auto p:{v.gx,v.gy,v.cg}) check(cudaMemset(p,0,nm*sizeof(double)));
    check(cudaMemset(v.guards,0,nm*sizeof(int)));
    for(int l=0;l<L;++l) {
      launch(u,v,seq+dag.ptr[l],dag.ptr[l+1]-dag.ptr[l],false);
      check(cudaGetLastError());
    }
    launch(u,v,seq+dag.ptr[L],int(dag.boundary.size()),true);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(guards.data(),v.guards,nm*sizeof(int),cudaMemcpyDeviceToHost));
    require(!std::accumulate(guards.begin(),guards.end(),0),"CUDA guard");
    auto test=[&](auto ptr,const auto& cpu,auto& first,const char* label) {
      Metric h;
      h.compare(ptr,cpu,pass,first);
      if(!pass) std::cerr<<label<<" norm "<<std::sqrt(h.aa)<<" rel "<<h.rel()<<" dot "<<h.dot()<<"\n";
      require(h.aa>0&&h.bb>0,"dead witness field");
      maxrel=std::max(maxrel,h.rel()); maxdot=std::max(maxdot,h.dot());
      mincos=std::min(mincos,h.cos()); diff+=h.bitdiff;
    };
    test(v.state,state,first_a,"AC2"); test(v.R,R,first_r,"R"); test(v.P,P,first_p,"P");
    test(v.gx,gx,first_x,"gx"); test(v.gy,gy,first_y,"gy"); test(v.cg,cg,first_cg,"cg");
  }
  std::cout<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"sweep\":1,\"iteration\":1,\"W\":"<<rec.W
    <<",\"mode\":\""<<(mode==Mode::dia_implicit?"dia_implicit":"discrete")<<"\",\"shifted_blocks\":"<<rec.shifted<<",\"BSBT\":"<<rec.bsbt<<",\"capped\":"<<rec.caps<<",\"SORDUP\":"<<rec.sordup<<",\"boundary_edges\":"<<rec.edges
    <<",\"boundary_cg_l1\":"<<boundary<<",\"positive_predictor\":"<<rec.positive_bins
    <<",\"levels\":"<<dag.ptr.size()-1<<",\"witness_bytes\":"<<mem.bytes
    <<",\"permutations\":"<<perms<<",\"bit_diffs\":"<<diff<<",\"max_relative_L2\":"<<maxrel
    <<",\"max_dot_error\":"<<maxdot<<",\"min_cos\":"<<mincos<<",\"pivot_guards\":0}\n";
  require(!diff&&maxrel<=5.e-5&&maxdot<=5.e-5&&mincos>=.999,"mixed gate");
}
} // namespace swg::adj::witness

int main(int argc,char** argv) try {
  namespace a=swg::adj;
  a::require(argc==4&&std::getenv("SWG_GPU_LOCK_HELD"),"use gpu_run and pass capsule run|plan count");
  a::Fixture f(argv[1]);
  std::cout<<std::setprecision(17);
  std::string mode=argv[2];
  if(mode=="plan") a::witness::audit(f,std::stoi(argv[3]));
  else if(mode=="run"||mode=="dia_implicit")
    a::witness::run(f,std::stoi(argv[3]),mode=="run"?a::Mode::discrete:a::Mode::dia_implicit);
  else a::require(false,"unknown mode");
  return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
