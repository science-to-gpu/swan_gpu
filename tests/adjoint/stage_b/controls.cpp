#include "stage_b/common.h"

namespace swg::adj::test {
void refused(const Result& r,Status expected) {
  require(r.status==expected&&empty(r),"refusal missing or partial gradient: "+r.reason);
}
void controls(const std::string& path) {
  auto cap=[&](std::string deck){return path+"/"+deck+".0001.swgc";};
  Fixture a(cap("surf").c_str()),b(cap("warm").c_str()),c(cap("madsen").c_str()),
          d(cap("ift").c_str()),e(cap("wind").c_str()),f(cap("komen").c_str()),
          h(cap("collins").c_str()),w(cap("westh").c_str());
  Model surf(a.in,a.b),warm(b.in,b.b),mad(c.in,c.b),ok(d.in,d.b),wind(e.in,e.b),kom(f.in,f.b),
        coll(h.in,h.b),west(w.in,w.b);
  auto request=[](const Model& m,Mode mode=Mode::discrete) {
    Request q{m,{{target(m,Q::HS),1.}}};
    q.linear.mode=mode;
    return q;
  };
  auto reject=[](auto fn) {
    auto r=transaction([&](Result& pending) {
      pending.grad=Direction(5); pending.grad.depth[2]=1.; pending.output.push_back(1);
      fn();
    });
    refused(r,SWG_ADJ_E_NONDIFF);
  };
  for(Q q:{Q::RTP,Q::TPS,Q::PDIR}) {
    auto bad=request(surf);
    bad.loss.push_back({target(surf,q),1.});
    refused(evaluate(bad),SWG_ADJ_E_NONDIFF);
    auto mixed=batch({request(surf),bad},1);
    require(mixed.status==SWG_ADJ_E_NONDIFF&&mixed.cases.empty()&&mixed.depth.empty(),"batch leak");
  }
  reject([&]{ direction_slope(0,1.); });
  reject([&]{ guard_ursell(1.,0.); });
  reject([&]{
    WindBar bar; bar.st=1;
    double x=0,y=0;
    pull_wind(wind.in,Wind<float>{},bar,x,y);
  });
  // Actual zero BB at the SW corner of the wide wind spectrum. Exercise
  // both a live row cotangent and the independent nonzero tangent.
  auto singular=request(wind);
  singular.K=2;
  singular.loss.push_back({{Q::AC2,point(wind,0,0),12},1.});
  auto z=evaluate(singular);
  require(z.reason=="WESTH live singularity","unexpected WESTH site: "+z.reason);
  refused(z,SWG_ADJ_E_NONDIFF);
  reject([&]{
    Direction v(wind.t.mcgrd); v.wind_x[point(wind,6,3)]=1.;
    Trace tr; wind.forward<tan>(8,v,1.,tr);
  });
  for(Q q:{Q::DIR,Q::DSPR}) reject([&] {
    Moments<float> m(surf.in,surf.t.ac2);
    m.M=1; m.C=m.S=0;
    m.angular(q,surf.in,{});
  });
  reject([&] {
    Moments<float> m(surf.in,surf.t.ac2);
    m.M=m.C=1; m.S=0;
    m.angular(Q::DSPR,surf.in,{});
  });
  for(int quad:{1,3,8,51,52,53}) for(auto mode:{Mode::discrete,Mode::dia_implicit,Mode::ift}) {
    auto q=request(surf,mode);
    int prev=a.in.t.iquad;
    a.in.t.iquad=quad;
    auto r=evaluate(q);
    a.in.t.iquad=prev;
    refused(r,SWG_ADJ_E_UNSUPPORTED);
  }
  refused(evaluate(request(kom)),SWG_ADJ_E_UNSTABLE);
  refused(evaluate(request(surf,Mode::ift)),SWG_ADJ_E_CERTIFICATE);
  auto fixed=evaluate(request(ok,Mode::ift));
  check(fixed);
  auto& cert=fixed.report.cert;
  require(cert.passes>=3&&cert.converged&&!cert.clamps&&cert.defect<=1.e-6&&cert.residual<=1.e-6&&
          cert.matvecs>=2&&cert.matvecs<=64&&fixed.grad.wlev!=0.,"missing IFT proof");
  // A converged tangent with fixed forcing provides a separate check on
  // the IFT solve, including the direct incoming action term.
  Direction v(ok.t.mcgrd);
  v.wlev=1.;
  for(int p:ok.boundary) for(int j=0;j<ok.t.nbins();++j)
    v.bc_spec.push_back(ok.t.ac2[p*ok.t.nbins()+j]);
  Trace tr;
  auto y=ok.forward<tan>(4*fixed.report.K,v,1.,tr);
  Dot dk; dk.lhs(node(ok.in,ok.b,y,target(ok,Q::HS)).d,1.);
  std::cerr<<"IFT residual "<<cert.residual<<" matvecs "<<cert.matvecs<<" gradient wlev "<<fixed.grad.wlev<<"\n";
  pair(dk,v,fixed.grad); dk.check(1.e-6);
  require(dk.live(),"zero IFT check");
  Certificate breakdown;
  try {
    gmres(Vector{1},[](auto x){ x[0]=0; return x; },breakdown);
    require(false,"singular solve admitted");
  } catch(const NotCertified&) {}
  // Finite but far below the Madsen log-domain solution. Exercise the
  // actual 50-step non-convergence counter without changing any deck.
  Trace hazard;
  Sources<float>::m1_sbot_cfbot(3,.01f,-10.f,1.f,1.f,9.81f,hazard);
  require(hazard.counters[kAdjCntMadsenLimit]==1&&!hazard.valid(),"Madsen hazard");
  int batches=0,comparisons=0;
  size_t oracle_values=0;
  for(Mode mode:{Mode::discrete,Mode::dia_implicit}) {
    for(size_t G:{1,4}) {
      std::vector<Request> q;
      for(auto* model:{&surf,&warm,G==1?&surf:&ok,G==1?&warm:&mad}) {
        int i=int(q.size());
        Request u=request(*model,mode);
        u.loss[0]={target(*model,Q::TM01,5+i%2,2+i%3),.25*(i+1)};
        u.loss.push_back({target(*model,Q::DIR),-.125});
        // Include all physical entry slots in the delivered AC2, then
        // compare these directly with the corresponding serial hotfile.
        for(int p=1;p<model->t.mcgrd;++p) for(int j=0;j<model->t.nbins();++j)
          u.loss.push_back({{Q::AC2,p,j},0.});
        u.checkpoints=i%2?3:8;
        q.push_back(u);
      }
      auto many=batch(q,G);
      require(many.status==SWG_ADJ_OK&&many.cases.size()==4&&many.depth.size()==G,"B4");
      std::vector<Vector> sum(G);
      for(size_t i=0;i<4;++i) {
        auto one=batch({q[i]},1);
        require(one.status==SWG_ADJ_OK&&one.cases.size()==1,"B1");
        same(one.cases[0],many.cases[i]);
        auto* model=&q[i].model;
        auto name=model==&surf?"surf":model==&warm?"warm":model==&ok?"ift":"madsen";
        std::ifstream ref(path+"/"+name+".oracle.bin",std::ios::binary);
        auto& got=many.cases[i].output;
        std::vector<float> spectra(size_t(model->t.mcgrd-1)*model->t.nbins());
        size_t bytes=spectra.size()*sizeof(float);
        require(got.size()==spectra.size()+2&&ref.read(reinterpret_cast<char*>(spectra.data()),bytes)
                &&!std::memcmp(spectra.data(),got.data()+2,bytes),"B4 vs oracle AC2");
        oracle_values+=spectra.size();
        auto& dst=sum[G==1?0:i]; auto& src=one.cases[0].grad.depth;
        if(dst.empty()) dst.resize(src.size());
        for(size_t j=0;j<dst.size();++j) dst[j]+=src[j];
        ++comparisons;
      }
      for(size_t i=0;i<G;++i) require(equal_bits(sum[i],many.depth[i]),"group reduction");
      ++batches;
    }
  }
  require(batch({request(surf),request(ok)},1).status==SWG_ADJ_E_INVALID,"shared depth drift");
  for(auto* model:{&mad,&coll,&west}) same(evaluate(request(*model)),evaluate(request(*model,Mode::dia_implicit)));
  for(const auto& name:{"m1b_surf","m1b_roi_surfspot_a","haringvliet01"}) {
    Fixture fx(cap(name).c_str());
    Model m(fx.in,fx.b);
    Probe probe(fx,1);
    Request q{m,{{{Q::HS,probe.peak},1.}}};
    if(m.t.iwind) refused(evaluate(q),SWG_ADJ_E_UNSTABLE);
    q.linear.mode=Mode::ift;
    refused(evaluate(q),m.t.iwind?SWG_ADJ_E_UNSTABLE:SWG_ADJ_E_CERTIFICATE);
  }
  std::cout<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"batches\":"<<batches<<",\"B1_vs_B4\":"<<comparisons
           <<",\"oracle_AC2\":"<<oracle_values<<",\"batch_bit_diffs\":0,\"groups\":[1,4],\"ift\":{\"K\":"<<fixed.report.K
           <<",\"passes\":"<<cert.passes<<",\"defect\":"<<cert.defect<<",\"clamps\":"<<cert.clamps
           <<",\"matvecs\":"<<cert.matvecs<<",\"residual\":"<<cert.residual<<",\"dot\":"<<dk.error()
           <<"},\"ift_refused\":[\"m1b_surf\",\"m1b_roi_surfspot_a\",\"haringvliet01\"],"
           <<"\"unstable\":[\"komen\",\"m1b_roi_surfspot_a\",\"haringvliet01\"],"
           <<"\"nondiff\":[\"RTP\",\"TPS\",\"PDIR\",\"COSDIF\",\"Ursell\",\"calm\",\"WESTH\",\"DIR:R0\",\"DSPR:R0\",\"DSPR:unit\"],"
           <<"\"unsupported\":[1,3,8,51,52,53],\"madsen_limit\":"<<hazard.counters[kAdjCntMadsenLimit];
#ifdef SWG_ADJ_GATE
  auto mutant=[&](const Model& model,Linearization::Fault fault) {
    auto q=request(model);
    q.linear.fault=fault;
    if(fault==Linearization::NoCheckpoint) q.checkpoints=3;
    if(fault==Linearization::Fallback) q.linear.mode=Mode::ift;
    return evaluate(q);
  };
  auto loop=mutant(mad,Linearization::NoNewton);
  auto bc=mutant(surf,Linearization::NoBoundary);
  auto init=mutant(warm,Linearization::NoInitial);
  auto ck=mutant(surf,Linearization::NoCheckpoint);
  auto fallback=mutant(surf,Linearization::Fallback);
  require(loop.status==SWG_ADJ_OK&&!equal_bits(loop.grad.friction,evaluate(request(mad)).grad.friction),"loop mutant");
  require(bc.status==SWG_ADJ_OK&&!equal_bits(bc.grad.bc_spec,evaluate(request(surf)).grad.bc_spec),"boundary mutant");
  require(init.status==SWG_ADJ_OK&&!equal_bits(init.grad.initial_ac2,evaluate(request(warm)).grad.initial_ac2),"ICOND mutant");
  require(ck.status==SWG_ADJ_E_INVALID&&empty(ck)&&ck.reason=="guard or replay failure","checkpoint mutant");
  require(fallback.status==SWG_ADJ_OK&&!empty(fallback),"silent IFT fallback mutant");
  std::cout<<",\"killed\":[\"Madsen\",\"boundary\",\"initial_ac2\",\"checkpoint\",\"ift_fallback\"]";
#endif
  std::cout<<"}\n";
}
} // namespace swg::adj::test
int main(int argc,char** argv) try {
  swg::adj::require(argc==2,"capsule directory");
  std::cout<<std::setprecision(17);
  swg::adj::test::controls(argv[1]);
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
