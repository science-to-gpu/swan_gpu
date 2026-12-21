// Fixed-K CPU evidence, no production entry or scale knob. Gate-only raw B
// is used as a mathematical comparator on refused wind tuples.
#include "stage_a/dot.h"
#include "tangent/energy.h"
#include <sstream>

namespace swg::adj {
// A late guard must not publish even a partial result. Nested receipt
// writers use std::cout, so divert the whole transaction until success.
struct Receipt {
  std::ostringstream bytes;
  std::streambuf* out=std::cout.rdbuf(bytes.rdbuf());
  ~Receipt() { std::cout.rdbuf(out); }
  void publish() {
    require(std::cout.good(),"failed to buffer result");
    std::ostream(out)<<bytes.str();
  }
};
void stats(const Trace& tr) {
  auto& n=tr.stats;
  std::cout<<",\"n_delta_nonfinite\":"<<n.n_delta_nonfinite<<",\"n_delta_clamped\":"<<n.n_delta_clamped
    <<",\"max_ratio\":"<<n.max_ratio<<",\"shifted\":"<<n.shifted<<",\"blocks\":"<<n.blocks
    <<",\"bypassed\":"<<n.bypassed<<",\"shift_bits\":"<<n.shift_bits
    <<",\"DCTA\":["<<n.dcta_floor<<","<<n.dcta_live<<","<<n.min_dcta
    <<"],\"DIA\":["<<n.dia_floor<<","<<n.dia_live<<","<<n.min_dia
    <<"],\"WCAP7\":["<<n.bb_zero<<","<<n.bb_live<<","<<n.min_bb
    <<"],\"limiter\":"<<tr.branch[Limiter].ones<<",\"rescale\":"<<tr.branch[NegativeBin].ones
    <<",\"guards\":"<<tr.counters[kAdjCntPivotGuard];
}
void tangent(Fixture& f,int K,int id,Linearization lin) {
  auto& b=f.b; auto& t=f.in.t;
  Trace tr; tr.linear=lin;
  Probe p(f,id); Energy loss(t);
  Tables<tan> table(f.in,b,p.v,1.,tr);
  Point<tan> slot(b);
  auto x=start<tan>(f);
  for(int k=1;k<=K;++k) {
    reset_columns(t,b,x);
    for(int s=0;s<4;++s) sweep(f,table,x,slot,k,s,tr);
  }
  require(tr.valid(),"invalid tangent");
  std::vector<float> primal;
  std::vector<double> dx;
  for(const auto* arr:{&x.a,&x.col}) for(auto q:*arr) {
    require(std::isfinite(q.v)&&std::isfinite(q.d),"nonfinite Jv");
    primal.push_back(q.v); dx.push_back(q.d);
  }
  std::cout<<",\"id\":"<<id<<",\"state\":"<<signature(primal)<<",\"dx\":"<<signature(dx);
  auto legacy=observe(f,p,x);
  std::cout<<",\"legacy\":"; legacy.print();
  std::cout<<",\"jv\":[";
  for(int q=0;q<2;++q) {
    long double sum=0,norm=0;
    for(int pt:p.roi) {
      auto a=&x.a[size_t(pt)*t.nbins()];
      double h=loss.height(t,a);
      for(int j=0;j<t.nbins();++j) {
        double product=a[j].d*loss.weight[j/t.mdc]*(q?16.:8./h);
        sum+=product; norm+=std::abs(product);
      }
    }
    std::cout<<(q?",":"")<<"["<<sum<<","<<norm<<"]";
  }
  std::cout<<"]";
  stats(tr);
}

// Include every sweep endpoint and both sides of the column reset. Check
// raw bars before any multiplication, including zero and tiny action.
struct Growth {
  double denom=0,raw=0,weighted=0,floor_bar=0;
  std::vector<double> norms;
  void sample(const State<float>& x,const State<double>& y) {
    double peak=0;
    auto scan=[&](auto& a,auto& b,bool action) {
      for(size_t j=0;j<a.size();++j) {
        require(std::isfinite(b[j])&&std::isfinite(a[j]),"nonfinite raw state");
        raw=std::max(raw,std::abs(b[j]));
        double u=std::abs(a[j]*b[j]);
        require(std::isfinite(u),"nonfinite weighted state");
        peak=std::max(peak,u);
        if(action&&a[j]<=1.e-18f) floor_bar=std::max(floor_bar,std::abs(b[j]));
      }
    };
    scan(x.a,y.a,true); scan(x.col,y.col,false);
    if(norms.empty()) { denom=peak; require(denom>0,"zero G4 denominator"); }
    weighted=std::max(weighted,peak);
    norms.push_back(peak);
  }
};
void array(const std::vector<double>& v) {
  std::cout<<"[";
  for(size_t i=0;i<v.size();++i) {
    require(std::isfinite(v[i]),"nonfinite vector");
    std::cout<<(i?",":"")<<v[i];
  }
  std::cout<<"]";
}
void reverse(Fixture& f,int K,const std::string& qty,Linearization lin,bool compare) {
  auto& b=f.b; auto& t=f.in.t;
  Trace tr;
  Probe p(f,1); Energy loss(t);
  Tables<float> table(f.in,b,p.v,0.,tr);
  SweepBar rev(t,b,table,lin);
  rev.tr.census=true;
  std::vector<Reverse> dags;
  for(int s=0;s<4;++s) dags.emplace_back(b.t,s);
  std::vector<State<float>> tape;
  tape.reserve(5*K);
  // R1 separately certifies this continuous path against the native solver.
  Point<float> slot(b);
  auto x=start<float>(f);
  for(int k=1;k<=K;++k) {
    reset_columns(t,b,x); tape.push_back(x);
    for(int s=0;s<4;++s) { sweep(f,table,x,slot,k,s,tr); tape.push_back(x); }
  }
  require(tr.valid(),"tape guard");
  TableBars v(b.t);
  State<double> bar(b);
  double terminal=0;
  for(int pt:p.roi) {
    size_t off=size_t(pt)*t.nbins();
    if(qty=="HS"||qty=="HS2") terminal+=loss.seed(t,&x.a[off],qty=="HS2",&bar.a[off]);
    else if(qty=="DS") {
      int ds=b.base.tgt[kM1TgtDSXS];
      require(ds>=kNumCols,"DSXS missing");
      bar.col[ds*t.mcgrd+pt]=1;
    } else {
      require(qty=="legacyHS"||qty=="legacyHS2","quantity");
      float h=roi_hs(t,&x.a[off]);
      seed_hs(t,&x.a[off],qty=="legacyHS"?1.:2.*h,&bar.a[off],tr);
    }
  }
  State<double> serial=bar;
  Growth g; g.sample(x,bar);
  auto primal=x.a;
  primal.insert(primal.end(),x.col.begin(),x.col.end());
  std::cout<<",\"qty\":\""<<qty<<"\",\"terminal\":"<<terminal<<",\"state\":"<<signature(primal)
           <<",\"scatter\":"<<int(compare)<<",\"increments\":[";
  std::vector<double> previous(t.mcgrd);
  double gamma=0,cf=0;
  for(int k=K;k>=1;--k) {
    for(int s=3;s>=0;--s) {
      int j=5*(k-1)+s;
      rev.run(dags[s],s,k,k==1,tape[j],tape[j+1],bar,v);
      g.sample(tape[j],bar);
    }
    reset_columns(t,b,bar);
    if(k>1) g.sample(tape[5*(k-1)-1],bar);
    auto cut=v;
    finish_tables(f.in,b,cut);
    double l2=0,crest=0;
    for(int pt=1;pt<t.mcgrd;++pt) {
      double c=cut.depth[pt]-previous[pt];
      previous[pt]=cut.depth[pt];
      l2+=c*c; crest+=c*p.v.depth[pt];
    }
    std::cout<<(k==K?"":",")<<"["<<k<<","<<std::sqrt(l2)<<","<<crest<<","<<cut.gamma-gamma<<","<<cut.cf-cf<<"]";
    gamma=cut.gamma; cf=cut.cf;
  }
  auto dropped=v;
  finish_tables(f.in,b,v);
  finish_tables(f.in,b,dropped,true);
  require(tr.valid()&&rev.tr.valid()&&rev.boundary_edges&&rev.cold_positive,"reverse coverage");
  std::cout<<"],\"depth_bits\":"<<signature(v.depth)<<",\"weighted\":"<<g.weighted
           <<",\"terminal_norm\":"<<g.denom<<",\"raw\":"<<g.raw
           <<",\"floor_bar\":"<<g.floor_bar<<",\"norms\":";
  array(g.norms);
  std::cout<<",\"bar\":["<<signature(bar.a)<<","<<signature(bar.col)<<"],\"params\":["
           <<v.gamma<<","<<v.cf<<","<<v.alpha<<"],\"depth\":";
  array(v.depth);
  std::cout<<",\"drop_xy\":"; array(dropped.depth);
  std::cout<<",\"dots\":[";
  for(int i=0;i<8;++i) {
    Probe dir(f,i);
    long double sum=0,norm=0;
    auto add=[&](double z){sum+=z; norm+=std::abs(z);};
    for(int q=1;q<t.mcgrd;++q) add(dir.v.depth[q]*v.depth[q]);
    add(dir.v.gamma*v.gamma); add(dir.v.cf*v.cf);
    std::cout<<(i?",":"")<<"["<<sum<<","<<norm<<"]";
  }
  std::cout<<"]";
  if(compare) {
    SweepBar ref(t,b,table,lin);
    TableBars other(b.t);
    for(int k=K;k>=1;--k) {
      for(int s=3;s>=0;--s) {
        int j=5*(k-1)+s;
        ref.run(dags[s],s,k,k==1,tape[j],tape[j+1],serial,other,true);
      }
      reset_columns(t,b,serial);
    }
    finish_tables(f.in,b,other);
    Residual ac,col,dep,params;
    ac.vectors(bar.a,serial.a); col.vectors(bar.col,serial.col);
    dep.vectors(v.depth,other.depth);
    params.pair(v.gamma,other.gamma); params.pair(v.alpha,other.alpha); params.pair(v.cf,other.cf);
    std::cout<<",\"scatter_fields\":["<<ac.rel()<<","<<col.rel()<<","<<dep.rel()<<","<<params.rel()<<"]";
  }
  stats(rev.tr);
}
} // namespace swg::adj

int main(int argc,char** argv) try {
  namespace a=swg::adj;
  a::require(argc==8,"capsule K mode scale op id/qty fault");
  a::Fixture f(argv[1]);
  int K=std::stoi(argv[2]);
  std::string op=argv[5],mode=argv[3];
  a::Linearization lin;
  lin.mode=a::parse_mode(mode);
  lin.scale=std::stod(argv[4]);
  lin.oracle_audit=op=="audit"||op=="raw"||lin.scale==0;
  lin.fault=static_cast<a::Linearization::Fault>(std::stoi(argv[7]));
  lin.check(f.in.t.iquad,f.in.t.iwind);
  a::require(K>0&&K<=18&&!f.in.t.nstatc&&f.in.t.icond!=4,"K or cold");
  a::Receipt result;
  std::cout<<std::setprecision(19)<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"K\":"<<K
    <<",\"mode\":\""<<mode<<"\",\"scale\":"<<lin.scale<<",\"fault\":"<<lin.fault
    <<",\"audit_only\":"<<int(lin.oracle_audit);
  if(op=="jvp"||op=="raw") a::tangent(f,K,std::stoi(argv[6]),lin);
  else {
    a::require(op=="vjp"||op=="audit"||op=="scatter","op");
    a::reverse(f,K,argv[6],lin,op=="scatter");
  }
  std::cout<<"}\n";
  result.publish();
  return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
