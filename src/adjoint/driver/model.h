#pragma once
#include "abi/swg.h"
#include "adjoint/exec_cpu/batch.h"
#include "adjoint/resident/engine.h"
#include "capsule/capsule.h"
#include "point/coastal_case.h"
#include <memory>

namespace swg::adj::driver {
using Config=SwgAdjConfig;
using Plan=SwgAdjPlan;
using Receipt=SwgAdjReceipt;
inline void valid(bool ok,const char* why) { ensure(ok,Status::invalid,why); }
inline void supported(bool ok,const std::string& why) { ensure(ok,Status::unsupported,why); }
inline void observables(unsigned mask) {
  ensure(!(mask&SWG_ADJ_OBS_ARGMAX_MASK),Status::nondiff,"argmax observable");
  valid(mask&&!(mask&~SWG_ADJ_OBS_ALL_DIFF),"observable mask");
}
inline bool aligned(const void* ptr) { return ptr&&!(uintptr_t(ptr)%alignof(int32_t)); }
inline bool flag(int x) { return x==0||x==1; }
inline void parameters(unsigned mask) {
  valid(mask&&!(mask&~SWG_ADJ_PARAM_ALL),"parameter mask");
}

// Same rank-zero int/logical options and SLOT1.ZERO as swg_create and
// batch_fullphys.cpp:216-259. No SWG_ADMIT or validation hook in this DSO.
struct Options final : OptionSource {
  const Capsule& capsule;
  const TInput& t;
  Options(const Capsule& cap,const TInput& input):capsule(cap),t(input) {}
  bool get_int(const std::string& name,int64_t* out) const override {
    if(name=="SLOT1.ZERO") {
      uint32_t v;
      std::memcpy(&v,t.col(t.jhs),4);
      for(int i=0;i<t.nbins();++i) {
        uint32_t a;
        std::memcpy(&a,t.ac2+i,4);
        v|=a;
      }
      *out=v==0;
      return true;
    }
    auto e=capsule.find(name);
    if(!e||e->meta.rank||e->bytes!=4||(e->meta.dtype!=SWG_I32&&e->meta.dtype!=SWG_LOGICAL)) return false;
    int32_t v;
    std::memcpy(&v,e->data,4);
    *out=v;
    return true;
  }
};

struct Deck {
  Config cfg;
  Plan plan{};
  Capsule capsule;
  M1PosInput in;
  M1PosTables tables;
  M1PosRebindTemplate rebind_tpl;
  bool has_rebind_tpl=false;
  std::unique_ptr<cpu::Model> base;
  Convention convention;
  std::vector<int> roi;
  int bot=0,dp3=0;
  float level=0;
  gpu::Options options(int groups) const {
    gpu::Options o;
    o.K=cfg.k_mode==SWG_ADJ_K_FORCED?plan.max_iterations:0;
    o.groups=groups;
    o.starts=plan.checkpoint_slots;
    o.mode=Mode(cfg.mode);
    o.tape=gpu::Tape(cfg.checkpoint_policy);
    o.roi=plan.n_roi;
    o.device_limit=plan.device_bytes;
    o.pinned_limit=plan.host_pinned_bytes;
    return o;
  }
  // The native executor shares M1PosParams. Tile scalar parameter groups
  // where those parameters can differ. Depth/forcing use true device slots.
  bool tile(int groups) const {
    return groups>1&&((cfg.param_mask&SWG_ADJ_PARAM_PSURF)||
           ((cfg.param_mask&SWG_ADJ_PARAM_CF)&&!cfg.varfr&&in.t.ibot>1)||in.t.itriad==1);
  }
  explicit Deck(const Config& c):cfg(c) {
    valid(flag(c.backend)&&flag(c.k_mode)&&c.mode>=0&&c.mode<=2&&
          c.checkpoint_policy>=0&&c.checkpoint_policy<=2&&c.checkpoint_slots>=0&&
          c.batch_size>=1&&c.n_groups>=1&&c.n_groups<=c.batch_size&&c.device_id>=0&&
          (c.backend||!c.device_id)&&!c.flags&&!c.reserved0&&!c.reserved_u8[0]&&!c.reserved_u8[1]&&
          flag(c.varfr)&&flag(c.varwi)&&c.max_iterations>=c.k_mode&&c.n_bc_points>=0&&c.n_roi>=0&&
          (c.n_bc_points?aligned(c.bc_nodes):!c.bc_nodes)&&(c.n_roi?aligned(c.roi_nodes):!c.roi_nodes),
          "invalid configuration");
    observables(c.obs_mask); parameters(c.param_mask);
    supported(c.mode!=SWG_ADJ_MODE_IFT,"IFT certificate unavailable in v1");
    supported(c.n_groups==1||c.n_groups==c.batch_size,"v1 needs G=1 or G=B");
    supported(c.iquad==-1||c.iquad==0||c.iquad==2,"IQUAD outside stationary tuple");
    supported(c.iwind==-1||c.iwind==0||c.iwind==2||c.iwind==3||c.iwind==5,"unsupported IWIND");
#ifndef SWG_ADJ_CUDA
    supported(!c.backend,"CPU build");
#endif
    supported(c.capsule_path&&*c.capsule_path,"production requires a capsule");
    std::string err;
    ensure(capsule.load(c.capsule_path,&err),Status::invalid,err);
    supported(load_m1pos_input(CapsuleSource(capsule),&in,&err),err);
    auto& t=in.t;
    auto verdict=evaluate_gate(Options(capsule,t),FeatureStatus::GpuValidated);
    supported(verdict.gpu_admitted,verdict.reason);
    supported((c.iquad==-1||c.iquad==t.iquad)&&(c.iwind==-1||c.iwind==t.iwind)&&
              (c.icond==0||c.icond==4)&&c.icond==t.icond&&c.varfr==in.varfr&&c.varwi==in.varwi,
              "capsule option mismatch");
    valid((!c.mxc||c.mxc==t.mxc)&&(!c.myc||c.myc==t.myc)&&(!c.mdc||c.mdc==t.mdc)&&
          (!c.msc||c.msc==t.msc),"capsule grid mismatch");
    supported(!(c.param_mask&SWG_ADJ_PARAM_INITIAL_AC2)||c.icond==4,"initial_ac2 requires ICOND=4");
    supported(!(c.param_mask&SWG_ADJ_PARAM_WIND)||t.iwind,"wind disabled");
    supported(!(c.param_mask&SWG_ADJ_PARAM_CF)||t.ibot,"friction disabled");
    supported(!(c.param_mask&SWG_ADJ_PARAM_PSURF)||t.isurf,"breaking disabled");
    auto admission=Linearization{Mode(c.mode)}.status(t.iquad,t.iwind);
    if(admission!=SWG_ADJ_OK) throw Failure(Status(admission),"DIA with wind requires explicit dia_implicit");
    if(in.alpc!=0.f) {
      // Only the stationary windless coastal intersection. SWAN 41.51
      // swanpre1.ftn:1782 already rotates SPCDIR, and swanout1.ftn:3904
      // uses the geographic angle directly for NAUT. Preserve the actual
      // geometry, direction tables and capsule angle for the ROI. There is
      // no wind frame to rotate (m1pos_case.cpp:313).
      CInput coast;
      supported(std::isfinite(in.alpc)&&in.have_bnaut&&in.bnaut==1&&
                t.iquad==2&&t.ibot==1&&t.isurf==1&&t.ladds&&t.propsc==2&&
                t.icond==0&&!t.kspher&&!t.icur&&!t.itriad&&!t.iwind&&!t.iwcap,
                "rotated grid outside windless NAUT coastal tuple");
      supported(load_cinput(CapsuleSource(capsule),&coast,&err)&&coastal_admissible(coast,&err),err);
      in.alpc=0.f; // M1PosInput wind-only field. Never rewrite the capsule.
    }
    try { admit(in); } catch(const std::runtime_error& e) { throw Failure(Status::unsupported,e.what()); }
    valid(t.itermx>0&&c.max_iterations<=t.itermx&&t.itermx<=INT32_MAX/4,"K outside capsule cap");
    if(c.max_iterations) t.itermx=c.max_iterations;
    int inrhog;
    supported(capsule.get_i32("JBOTLV",&bot)&&bot>1&&bot<=t.mcmvar&&
              capsule.get_i32("JDP3",&dp3)&&dp3>=0&&dp3<=t.mcmvar&&
              capsule.get_f32("WLEV",&level)&&capsule.get_f32("RHO",&convention.rho)&&
              capsule.get_f32("DNORTH",&convention.dnorth)&&capsule.get_f32("ALPC",&convention.alcq)&&
              capsule.get_i32("INRHOG",&inrhog)&&flag(inrhog)&&in.have_bnaut,"missing ROI/depth metadata");
    convention.inrhog=inrhog;
    for(int p=1;p<t.mcgrd;++p)
      supported(t.col(bot)[p]+level==t.col(t.jdp2)[p],"spatial water level");
    supported(build_m1pos_tables(in,{},&tables,&err),err);
    if(!tables.has_sl&&!tables.has_dyndep_itfre&&tables.base.itriad!=1) {
      std::string rerr;
      has_rebind_tpl=m1pos_rebind_template_build(in,&tables,&rebind_tpl,&rerr);
    }
    base=std::make_unique<cpu::Model>(in,tables);
    auto& boundary=base->boundary;
    valid(!c.n_bc_points||(size_t(c.n_bc_points)==boundary.size()&&
          std::equal(boundary.begin(),boundary.end(),c.bc_nodes)),"bc_nodes disagree with BGRIDP");
    supported(!(c.param_mask&SWG_ADJ_PARAM_BC_SPEC)||!boundary.empty(),"no prescribed boundary");
    if(c.n_roi) {
      for(int i=0;i<c.n_roi;++i) {
        int cell=c.roi_nodes[i];
        valid(cell>=0&&cell<int64_t(t.mxc)*t.myc,"ROI grid index");
        int p=t.kgrpnt[cell]-1;
        supported(p>0&&(tables.t.conv_mask.at(p)&2),"dry ROI");
        roi.push_back(p);
      }
    } else for(int p=1;p<t.mcgrd;++p) if(tables.t.conv_mask[p]&2) roi.push_back(p);
    valid(!roi.empty()&&roi.size()<=INT32_MAX/9,"ROI size");
    for(int q=0;q<9;++q) if(c.obs_mask&(1u<<q)) {
      real factor;
      try { node_column(tables,Quantity(q),factor,convention); }
      catch(const std::runtime_error& e) { throw Failure(Status::unsupported,e.what()); }
    }
    cfg.capsule_path=nullptr; cfg.roi_nodes=nullptr; cfg.bc_nodes=nullptr;
    plan.struct_size=sizeof(plan); plan.abi_version=SWG_ADJ_ABI_VERSION;
    plan.mode=c.mode; plan.backend=c.backend; plan.k_mode=c.k_mode;
    plan.batch_size=c.batch_size; plan.n_groups=c.n_groups;
    plan.n_roi=int(roi.size()); plan.n_points=t.mcgrd; plan.n_bc_points=int(boundary.size());
    plan.mdc=t.mdc; plan.msc=t.msc; plan.varfr=c.varfr; plan.varwi=c.varwi;
    plan.max_iterations=t.itermx; plan.checkpoint_policy=c.checkpoint_policy;
    int steps=4*t.itermx;
    plan.checkpoint_slots=c.checkpoint_policy==SWG_ADJ_CKPT_REVOLVE?
      std::min(c.checkpoint_slots?c.checkpoint_slots:8,steps):steps;
    if(c.backend) {
#ifdef SWG_ADJ_CUDA
      bool split=tile(c.n_groups);
      int copies=split?c.batch_size:1;
      int count=__builtin_popcount(c.obs_mask&511)*plan.n_roi;
      auto f=gpu::footprint(*base,split?1:c.batch_size,count,options(split?1:c.n_groups));
      auto total=[&](uint64_t size) {
        ensure(size<=UINT64_MAX/copies,Status::oom,"plan overflow");
        return size*copies;
      };
      plan.device_bytes=total(f.forward+f.resident);
      plan.forward_arena_bytes=total(f.forward);
      plan.host_pinned_bytes=total(f.pinned);
      plan.workspace_bytes=total(f.workspace);
      plan.checkpoint_bytes=total(f.checkpoints+f.pinned);
      plan.bar_bytes=total(f.bars);
#endif
    } else {
      supported(c.checkpoint_policy!=SWG_ADJ_CKPT_HOST_SPILL,"pinned spill requires CUDA");
      uint64_t state=uint64_t(t.mcgrd)*(t.nbins()+tables.base.ncols_dev);
      int saved=c.checkpoint_policy==SWG_ADJ_CKPT_REVOLVE?1:steps;
      plan.checkpoint_bytes=state*sizeof(real)*(saved+1)*c.batch_size;
      plan.bar_bytes=state*sizeof(AdjReal);
    }
    plan.fits_vram=(!c.vram_budget_bytes||plan.device_bytes<=c.vram_budget_bytes)&&
                   (!c.host_budget_bytes||plan.host_pinned_bytes<=c.host_budget_bytes);
  }
};

using Inputs=std::array<std::vector<float>,7>;
inline bool same_vec(const std::vector<float>& a,const std::vector<float>& b) {
  return a.size()==b.size()&&(a.empty()||!std::memcmp(a.data(),b.data(),a.size()*sizeof(float)));
}
inline bool same_inputs(const Inputs& a,const Inputs& b) {
  for(int k=0;k<7;++k) if(!same_vec(a[k],b[k])) return false;
  return true;
}
inline bool same_slice(const std::vector<float>& v,size_t off_a,size_t off_b,size_t count) {
  return !count||!std::memcmp(v.data()+off_a,v.data()+off_b,count*sizeof(float));
}
inline bool group_matches_deck(const Deck& deck,const Inputs& values,int g) {
  auto& t=deck.in.t;
  size_t n=t.mcgrd;
  if(!values[6].empty()) {
    if(std::memcmp(&values[6][2*g],deck.in.psurf.data(),2*sizeof(float))!=0) return false;
  }
  if(!values[1].empty()) {
    if(std::memcmp(&values[1][g],&deck.level,sizeof(float))!=0) return false;
  }
  if(!values[0].empty()) {
    if(n>1&&std::memcmp(&values[0][size_t(g)*n+1],t.col(deck.bot)+1,(n-1)*sizeof(float))!=0) return false;
  }
  if(!values[2].empty()) {
    if(deck.in.varfr) {
      if(n>1&&std::memcmp(&values[2][size_t(g)*n+1],t.col(deck.in.jfrc2)+1,(n-1)*sizeof(float))!=0) return false;
    } else {
      float base_cf=deck.in.pbot.at(t.ibot==1?2:t.ibot==2?1:4);
      if(std::memcmp(&values[2][g],&base_cf,sizeof(float))!=0) return false;
    }
  }
  return true;
}

struct Epoch {
  M1PosInput in;
  std::vector<float> comp,action;
  M1PosTables tables;
  std::shared_ptr<cpu::Model> model;
  Epoch(const Epoch&)=delete;
  Epoch& operator=(const Epoch&)=delete;

  void patch_wind_and_ac2(const Deck& deck,const Inputs& values,int j) {
    auto& t=in.t;
    size_t n=t.mcgrd,nb=t.nbins();
    auto col=[&](int id) {
      valid(id>1&&id<=t.mcmvar,"COMPDA column");
      return comp.data()+size_t(id-1)*n;
    };
    if(!values[3].empty()) {
      // Components are already in the computational frame. An expanded
      // constant WX2/WY2 pair avoids any lossy polar round trip.
      if(!in.varwi) {
        in.jwx2=++t.mcmvar; in.jwy2=++t.mcmvar;
        comp.resize(n*t.mcmvar);
        in.varwi=1;
      }
      for(int d=0;d<2;++d) {
        auto dst=col(d?in.jwy2:in.jwx2);
        size_t row=2*size_t(j)+d;
        if(deck.cfg.varwi) std::copy_n(&values[3][row*n],n,dst);
        else std::fill_n(dst,n,values[3][row]);
      }
    }
    t.compda=comp.data();
    auto& bc=deck.base->boundary;
    if(!values[4].empty()||!values[5].empty()) {
      action.assign(deck.in.t.ac2,deck.in.t.ac2+n*nb);
      if(!values[5].empty()) std::copy_n(&values[5][size_t(j)*n*nb+nb],(n-1)*nb,action.data()+nb);
      for(size_t i=0;i<bc.size();++i) {
        size_t off=size_t(bc[i])*nb;
        auto src=values[4].empty()?deck.in.t.ac2+off:&values[4][(j*bc.size()+i)*nb];
        std::copy_n(src,nb,action.data()+off);
      }
      t.ac2=action.data();
    }
  }

  // SWAN 41.51 swanmain.ftn:5156-5219 SWRBC, :6972-7734 SNEXTI.
  Epoch(const Deck& deck,const Inputs& values,int j,int g):in(deck.in) {
    auto& t=in.t;
    size_t n=t.mcgrd;
    comp.assign(t.compda,t.compda+n*t.mcmvar);
    auto col=[&](int id) {
      valid(id>1&&id<=t.mcmvar,"COMPDA column");
      return comp.data()+size_t(id-1)*n;
    };
    float level=values[1].empty()?deck.level:values[1][g];
    if(!values[0].empty()||!values[1].empty()) for(size_t p=1;p<n;++p) {
      float bot=values[0].empty()?t.col(deck.bot)[p]:values[0][g*n+p];
      float depth=bot+level;
      cpu::finite(depth);
      col(deck.bot)[p]=bot;
      for(int id:{t.jdp1,t.jdp2,deck.dp3}) if(id>1) col(id)[p]=depth;
    }
    if(!values[2].empty()) {
      if(in.varfr) {
        for(int id:{in.jfrc2,in.jfrc3}) std::copy_n(&values[2][g*n+1],n-1,col(id)+1);
      } else in.pbot.at(t.ibot==1?2:t.ibot==2?1:4)=values[2][g];
    }
    if(!values[6].empty()) {
      in.psurf[0]=values[6][2*g]; in.psurf[1]=values[6][2*g+1];
      valid(in.psurf[0]>0&&in.psurf[1]>0,"nonpositive breaking parameters");
    }
    patch_wind_and_ac2(deck,values,j);
    std::string err;
    supported(m1pos_admissible_for_status(in,FeatureStatus::GpuValidated,&err),err);
    const bool params_cf_changed=!values[2].empty()&&!deck.in.varfr&&t.ibot>1;
    const bool psurf_changed=!values[6].empty();
    if(group_matches_deck(deck,values,g)) {
      tables=deck.tables;
      if(t.iwind&&!values[3].empty()) {
        const float* wx=in.varwi?t.col(in.jwx2):nullptr;
        const float* wy=in.varwi?t.col(in.jwy2):nullptr;
        supported(build_m1pos_forcing(in,tables.t,wx,wy,in.u10,in.wdic,in.varwi!=0,&tables.forcing,&err),err);
      }
    } else if(deck.has_rebind_tpl&&!psurf_changed&&!params_cf_changed) {
      M1PosRebindScratch scratch;
      if(!m1pos_fast_rebind(deck.rebind_tpl,in,{},&tables,&scratch,&err))
        supported(build_m1pos_tables(in,{},&tables,&err),err);
    } else {
      supported(build_m1pos_tables(in,{},&tables,&err),err);
    }
    for(auto p:deck.roi) supported(tables.t.conv_mask[p]&2,"ROI became dry");
  }

  // Sibling case in the same depth/parameter group g: reuse proto's tables,
  // only updating per-case wind forcing and/or initial/BC action.
  Epoch(const Deck& deck,const Epoch& proto,const Inputs& values,int j,bool wind_diff):in(proto.in),comp(proto.comp),tables(proto.tables) {
    in.t.compda=comp.data();
    in.t.ac2=deck.in.t.ac2;
    patch_wind_and_ac2(deck,values,j);
    if(wind_diff&&in.t.iwind) {
      std::string err;
      const float* wx=in.varwi?in.t.col(in.jwx2):nullptr;
      const float* wy=in.varwi?in.t.col(in.jwy2):nullptr;
      supported(build_m1pos_forcing(in,tables.t,wx,wy,in.u10,in.wdic,in.varwi!=0,&tables.forcing,&err),err);
    }
  }

  void finish() { if(!model) model=std::make_shared<cpu::Model>(in,tables); }
};
} // namespace swg::adj::driver
