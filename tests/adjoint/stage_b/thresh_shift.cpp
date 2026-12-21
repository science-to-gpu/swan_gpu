#include "stage_b/common.h"
#include "adjoint/resident/view.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace swg::adj::test {
namespace {

struct ShiftCase {
  std::string deck;
  std::string dir;
  int K;
  bool check_bias;
  double bias_limit;
  double hs_disc=0, tm01_disc=0;
  double hs_imp=0, tm01_imp=0;
  double hs_vjp=0, tm01_vjp=0;
  double tm01_bias_rel=0;
  double g2_hs=0, g2_tm01=0;
  double g4_hs=0, g4_tm01=0;
  double bypass_pct=0;
  uint64_t shifted_rows=0, blocks_shifted=0, blocks_bypassed=0, nonfinite=0;
};

void test_partition_dia_freqs_a1() {
  // A1: verify typed 32-bit frequency IDs have zero int16_t narrowing/wraparound
  // on both sides of 32768 (all-zero, all-live, and mixed live/zero lists).
  const int W=4,N=3;
  for(int nf:{32767,32768,32769,40000}) {
    std::vector<gpu::Shift> tmp(size_t(nf)*size_t(W),gpu::Shift{0.f,1.f,0.f});
    std::vector<int32_t> live(size_t(nf),-1),plain(size_t(nf),-1);
    // 1. All-zero shifts
    int32_t nl=gpu::partition_dia_freqs(tmp.data(),W,nf,N,live.data(),plain.data());
    require(nl==0,"A1 all-zero expected nl==0");
    require(plain[0]==0&&plain[size_t(nf-1)]==nf-1,"A1 all-zero bounds");
    // 2. All-live shifts
    for(int i=0;i<nf;++i) tmp[size_t(i)*size_t(W)+1].shift=0.25f;
    nl=gpu::partition_dia_freqs(tmp.data(),W,nf,N,live.data(),plain.data());
    require(nl==nf&&live[0]==0&&live[size_t(nf-1)]==nf-1,"A1 all-live bounds");
    // 3. Mixed live/zero around 32767/32768/32769 boundary
    std::fill(tmp.begin(),tmp.end(),gpu::Shift{0.f,1.f,0.f});
    std::vector<uint8_t> expect_live(size_t(nf),0);
    for(int i=0;i<nf;++i) {
      bool is_live=(i%7==0)||(i==32766)||(i==32768)||(i==nf-1);
      if(is_live) {
        tmp[size_t(i)*size_t(W)+(i%N)].shift=0.5f;
        expect_live[size_t(i)]=1;
      }
    }
    std::fill(live.begin(),live.end(),-99);
    std::fill(plain.begin(),plain.end(),-99);
    nl=gpu::partition_dia_freqs(tmp.data(),W,nf,N,live.data(),plain.data());
    int32_t np=nf-nl;
    require(nl>0&&np>0,"A1 mixed non-empty");
    std::vector<uint8_t> seen(size_t(nf),0);
    for(int32_t k=0;k<nl;++k) {
      int32_t id=live[size_t(k)];
      require(id>=0&&id<nf&&expect_live[size_t(id)]==1&&!seen[size_t(id)],"A1 mixed live id");
      if(k>0) require(id>live[size_t(k-1)],"A1 mixed live order");
      seen[size_t(id)]=1;
    }
    for(int32_t k=0;k<np;++k) {
      int32_t id=plain[size_t(k)];
      require(id>=0&&id<nf&&expect_live[size_t(id)]==0&&!seen[size_t(id)],"A1 mixed plain id");
      if(k>0) require(id>plain[size_t(k-1)],"A1 mixed plain order");
      seen[size_t(id)]=1;
    }
    for(int i=0;i<nf;++i) require(seen[size_t(i)]==1,"A1 partition coverage");
  }
}

void test_nonpositive_diag_n1() {
  // N1: verify checked_shift fails closed for diag <= 0 (e.g. diag=-1, +0, -0).
  for(double bad_diag:{-1.0,0.0,-0.0}) {
    Trace tr;
    bool threw=false;
    try { (void)checked_shift(1.25,0.0,bad_diag,tr); }
    catch(const std::exception&) { threw=true; }
    require(threw&&tr.stats.n_delta_nonfinite==1,"N1 nonpositive diagonal must fail closed");
  }
}

Direction make_direction(const Model& m,const std::string& kind) {
  auto& t=m.t;
  Direction v(t.mcgrd);
  if(kind=="uniform") {
    for(int p=1;p<t.mcgrd;++p) v.depth[size_t(p)]=1.0;
    return v;
  }
  const double cx=5.0,cy=3.0,sigma=1.5;
  for(int iy=0;iy<t.myc;++iy) {
    for(int ix=0;ix<t.mxc;++ix) {
      int p=t.kgrpnt[size_t(iy)*size_t(t.mxc)+size_t(ix)]-1;
      if(p<=0) continue;
      double dx=(double(ix)-cx)/sigma,dy=(double(iy)-cy)/sigma;
      v.depth[size_t(p)]=std::exp(-0.5*(dx*dx+dy*dy));
    }
  }
  return v;
}

std::vector<int> compact_roi(const Model& m) {
  std::vector<int> roi;
  for(int iy:{2,3,4}) {
    int p=m.t.kgrpnt[size_t(iy)*size_t(m.t.mxc)+6]-1;
    require(p>0,"compact ROI dry");
    roi.push_back(p);
  }
  return roi;
}

ShiftCase run_case(const Model& m,const std::string& deck,const std::string& dir,int K,
                   bool check_bias,double bias_limit) {
  ShiftCase out{deck,dir,K,check_bias,bias_limit};
  auto roi=compact_roi(m);
  auto v=make_direction(m,dir);

  if(check_bias) {
    Trace tr;
    tr.linear.mode=Mode::discrete;
    tr.linear.oracle_audit=true;
    auto xt=m.forward<tan>(4*K,v,1.0,tr);
    for(int p:roi) {
      out.hs_disc+=perturb(node(m.in,m.b,xt,{Q::HS,p,0},{}));
      out.tm01_disc+=perturb(node(m.in,m.b,xt,{Q::TM01,p,0},{}));
    }
  }

  Trace tr_imp;
  tr_imp.linear.mode=Mode::dia_implicit;
  auto xi=m.forward<tan>(4*K,v,1.0,tr_imp);
  for(int p:roi) {
    out.hs_imp+=perturb(node(m.in,m.b,xi,{Q::HS,p,0},{}));
    out.tm01_imp+=perturb(node(m.in,m.b,xi,{Q::TM01,p,0},{}));
  }
  require(std::isfinite(out.hs_imp)&&std::isfinite(out.tm01_imp),"nonfinite implicit tangent");
  if(check_bias) {
    require(std::abs(out.tm01_disc)>1e-6,"degenerate discrete TM01");
    out.tm01_bias_rel=std::abs(out.tm01_imp-out.tm01_disc)/std::abs(out.tm01_disc);
    require(out.tm01_bias_rel<=bias_limit,
            deck+" "+dir+" K="+std::to_string(K)+" TM01 bias "+std::to_string(out.tm01_bias_rel));
  } else {
    require(out.hs_imp>0&&out.tm01_imp>0,"unstable high-K tangent");
  }

  auto reverse_q=[&](Q q,double jvp,double& vjp_out,double& g2_out,double& g4_out,bool record_stats) {
    Request req{m,{},K,0};
    req.linear.mode=Mode::dia_implicit;
    req.monitor_increments=true;
    for(int p:roi) req.loss.push_back({{q,p,0},1.0});
    auto res=cpu::evaluate(req);
    check(res);
    double vjp=0;
    for(size_t p=1;p<size_t(m.t.mcgrd);++p) vjp+=res.grad.depth[p]*v.depth[p];
    vjp_out=vjp;
    g2_out=std::abs(jvp-vjp)/std::max(1.0,std::abs(jvp));
    const auto& rep=res.report;
    g4_out=(rep.terminal>0.0)?(rep.peak/rep.terminal):0.0;
    require(g2_out<=1e-14,deck+" "+dir+" G2="+std::to_string(g2_out));
    require(g4_out>0.0&&g4_out<=100.0,deck+" "+dir+" G4="+std::to_string(g4_out));
    require(rep.trace.stats.n_delta_nonfinite==0,"delta nonfinite");
    if(record_stats) {
      out.shifted_rows=rep.trace.stats.shifted;
      out.blocks_shifted=rep.trace.stats.blocks;
      out.blocks_bypassed=rep.trace.stats.bypassed;
      out.nonfinite=rep.trace.stats.n_delta_nonfinite;
      uint64_t total=out.blocks_shifted+out.blocks_bypassed;
      out.bypass_pct=total?(100.0*double(out.blocks_bypassed)/double(total)):0.0;
      require(total>0&&out.bypass_pct>=80.0,deck+" "+dir+" bypass_pct="+std::to_string(out.bypass_pct));
    }
  };
  reverse_q(Q::HS,out.hs_imp,out.hs_vjp,out.g2_hs,out.g4_hs,true);
  reverse_q(Q::TM01,out.tm01_imp,out.tm01_vjp,out.g2_tm01,out.g4_tm01,false);
  return out;
}

} // namespace
} // namespace swg::adj::test

int main(int argc,char** argv) try {
  using namespace swg::adj;
  using namespace swg::adj::test;
  require(argc==3,"usage: s1_thresh_shift <komen25.swgc> <westh25.swgc>");
  require(kDiaShiftThresholdRatio==0.5,"expected kDiaShiftThresholdRatio == 0.5");
  test_partition_dia_freqs_a1();
  test_nonpositive_diag_n1();
  Fixture fk(argv[1]),fw(argv[2]);
  Model mk(fk.in,fk.b),mw(fw.in,fw.b);
  std::vector<ShiftCase> rows;
  for(const char* dir:{"gaussian","uniform"}) {
    rows.push_back(run_case(mk,"komen25",dir,10,true,0.0005));
    rows.push_back(run_case(mw,"westh25",dir,15,true,std::string(dir)=="gaussian"?0.0025:0.0030));
    rows.push_back(run_case(mw,"westh25",dir,25,false,0.0));
  }
  std::cout<<std::setprecision(15)
           <<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"r\":"<<kDiaShiftThresholdRatio
           <<",\"a1_nf_max_tested\":40000,\"n1_nonpositive_diag_rejected\":true"
           <<",\"passed\":true,\"cases\":[";
  for(size_t i=0;i<rows.size();++i) {
    auto& r=rows[i];
    if(i) std::cout<<",";
    std::cout<<"{\"deck\":\""<<r.deck<<"\",\"dir\":\""<<r.dir<<"\",\"K\":"<<r.K
             <<",\"tm01_disc\":"<<r.tm01_disc<<",\"tm01_imp\":"<<r.tm01_imp
             <<",\"tm01_bias_rel\":"<<r.tm01_bias_rel
             <<",\"hs_imp\":"<<r.hs_imp<<",\"hs_vjp\":"<<r.hs_vjp<<",\"tm01_vjp\":"<<r.tm01_vjp
             <<",\"g2_hs\":"<<r.g2_hs<<",\"g2_tm01\":"<<r.g2_tm01
             <<",\"g4_hs\":"<<r.g4_hs<<",\"g4_tm01\":"<<r.g4_tm01
             <<",\"shifted_rows\":"<<r.shifted_rows<<",\"blocks_shifted\":"<<r.blocks_shifted
             <<",\"blocks_bypassed\":"<<r.blocks_bypassed<<",\"bypass_pct\":"<<r.bypass_pct
             <<",\"n_delta_nonfinite\":"<<r.nonfinite<<"}";
  }
  std::cout<<"]}\n";
  return 0;
} catch(const std::exception& e) {
  std::cerr<<"ERROR: "<<e.what()<<"\n";
  return 2;
}
