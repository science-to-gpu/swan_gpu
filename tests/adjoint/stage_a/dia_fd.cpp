// Independent finite differences on an actual, positive-shift, pre-RESCALE
// block. The derivative of the DIA *loss* term is positive in the matrix.
#include "stage_a/dot.h"
namespace a=swg::adj;
namespace swg::adj {
void test(Fixture& f) {
  auto& b=f.b;
  Probe p(f,1);
  Trace tr; tr.linear.mode=Mode::dia_implicit;
  Tables<float> tab(f.in,b,p.v,0.,tr);
  Point<float> z(b);
  auto x=start<float>(f);
  for(int s=0;s<4;++s) sweep(f,tab,x,z,1,s,tr);
  reset_columns(f.in.t,b,x);
  auto mp=m1pos_iter_params(b,2,0,true);
  auto& q=mp.snl2;
  size_t count=0,shifted=0;
  double worst=0,block_err=0;
  int both=0;
  for(int task=0;task<int(b.t.level_geom[0].size())&&count<32;++task) {
    auto st=b.t.level_state[0][task];
    int pt=b.t.level_geom[0][task].k[0]-1;
    adj_point_primal(b,tab,mp,0,task,false,x,x,x,z,tr);
    if((st.flags&(kTDry|kTNoBins|kTNoUpwind))||!z.dia.active) continue;
    int L=st.idcmin,N=st.idcmax-L+1;
    for(int i=1;i<z.nf&&count<32;++i) {
      if(!prepare_shift(z,tab,mp,i,L,N,tr)) continue;
      for(int r=0;r<N&&count<32;++r) {
        int j=i*z.nd+dir(L,r,z.nd);
        float v=z.old[j],sig=tab.sig[i];
        double d=local_dia(z,tab,q,i+1,L+r).damping();
        if(!(v>1.e-12f&&std::abs(d)>1.e-10)) continue;
        // Run both signs through the independent anchored SWSNL2 primal
        // (including the AC2 -> UE conversion, both partners held fixed).
        using M=Sources<anc>;
        std::vector<anc> sigs(tab.sig.begin(),tab.sig.end()),af(tab.af11.begin(),tab.af11.end()),tmp(z.work.size());
        auto loss=[&](double h) {
          M::Snl2Prepared s;
          SerialLane lane;
          auto A=[&](int id,int k) {
            int bin=k*z.nd+id;
            return anc(z.old[bin],bin==j?h:0.);
          };
          M::snl2_prepare_compact(lane,q,z.nd,z.nf,A,sigs.data(),af.data(),tab.dep[pt],z.mw.km_wam,L,st.idcmax,tmp.data(),&s);
          require(s.active,"DIA fixture");
          int k=(i+1-s.sa_row0)*s.sa_w+L+r-s.sa_c0;
          // Physical units d(SA)/dUE: divide by the unrounded conversion
          // from this lifted AC2 perturbation to UE. REDC1 uses rounded SIGPI.
          return 2.*(s.sa1[k].delta+s.sa2[k].delta)/(double(sig)*q.jacobi);
        };
        double h=std::ldexp(double(v),-10);
        double fd=(loss(h)-loss(-h))/(2*h);
        require(std::isfinite(fd)&&fd*d>0,"DIA sign");
        worst=std::max(worst,std::abs(fd-d)/std::abs(d));
        shifted+=z.tmp[r].shift>0;
        ++count;
      }
      // The shifted local surrogate perturbs M as well as the applied
      // residual. Re-evaluate the solve at both signs, independently in anc.
      auto solve=[&](auto& y,double h) {
        using T=typename std::decay_t<decltype(y.old)>::value_type;
        Trace guard;
        y.dia.active=true; y.dia.cons=z.dia.cons; y.dia.sa_c0=z.dia.sa_c0;
        std::copy(z.work.begin(),z.work.end(),y.work.begin());
        std::copy(z.mask.begin(),z.mask.end(),y.mask.begin());
        for(int r=0;r<N;++r) {
          int j=i*z.nd+dir(L,r,z.nd),k=i*z.W+r;
          auto& m=z.assembled[k];
          y.terms[j].r1q=z.terms[j].r1q;
          y.old[j]=T(z.old[j],h*z.old[j]);
          y.assembled[k]=y.rows[k]={T(m.r,.9*h*m.r),T(m.d,.3*h*m.d),T(m.l,-.5*h*m.l),T(m.u,.8*h*m.u),{},{},{}};
        }
        thomas(&y.rows[i*z.W],N,guard);
        require(guard.valid(),"primal pivot");
        Tables<T> a;
        a.af11.assign(tab.af11.begin(),tab.af11.end());
        linear_solve(y,a,mp,i,L,N,tr);
        double sum=0;
        for(int r=0;r<N;++r) sum+=perturb(y.rows[i*z.W+r].x);
        return sum;
      };
      if(both<8) {
        Point<tan> t(b); Point<anc> y(b);
        double exact=solve(t,1.);
        if(!exact) continue;
        double prev[2]={},err=0;
        bool ok=true;
        for(int e=11;e<=13;++e) {
          double h=std::ldexp(1.,-e),plus=solve(y,h),minus=solve(y,-h);
          double rem[]={plus-h*exact,minus+h*exact};
          for(int l=0;l<2;++l) {
            double ratio=prev[l]/rem[l];
            if(e>11) ok&=ratio>=3&&ratio<=5;
            prev[l]=rem[l];
          }
          double rel=std::abs((plus-minus)/(2*h)-exact)/std::abs(exact);
          ok&=rel<=1.e-6;
          err=std::max(err,rel);
        }
        require(ok,"shifted anchored FD");
        block_err=std::max(block_err,err);
        ++both;
      }
    }
  }
  require(tr.valid()&&worst<=1.e-6&&count>=8&&shifted&&both,"partial gate");
  int invalid=0;
  for(double val:{double(NAN),double(INFINITY)}) {
    Trace bad;
    try { checked_shift(val,1.,1.,bad); }
    catch(const std::runtime_error&) { invalid+=bad.stats.n_delta_nonfinite==1&&!bad.valid(); }
  }
  Trace bad;
  try { checked_pivot(0.,bad); }
  catch(const std::runtime_error&) { invalid+=!bad.valid(); }
  require(invalid==3,"guard survived");
  std::cout<<std::setprecision(17)<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"samples\":"<<count
    <<",\"positive_shifts\":"<<shifted<<",\"max_error\":"<<worst<<",\"surrogate_blocks\":"<<both
    <<",\"surrogate_error\":"<<block_err<<",\"rejected\":"<<invalid<<"}\n";
}
} // namespace swg::adj
int main(int argc,char** argv) try {
  a::require(argc==2,"capsule");
  a::Fixture f(argv[1]);
  a::test(f);
  return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
