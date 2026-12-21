#pragma once
#include "adjoint/primal/tables.h"

namespace swg::adj {
// SWAN 41.51 swancom4.ftn:2999 TCOEF and FAC3WW. Arguments w1,w2,w12
// are constants. k2 and k12 may share the same interpolation stencil.
inline void pull_tcoef(int kind,float g,float a,float b,float c,float k,float l,float h,
                       float d,double br,double bs,double& bk,double& bl,double& bh,double& bd) {
  if(a==0||k==0||(!br&&!bs)) return;
  if(kind==1) {
    bd-=bs*std::sqrt(g*d)+bs*d*.5/std::sqrt(double(g*d))*g;
    return;
  }
  float m=l+h;
  if(kind==2) {
    float z=1.f/15.f,z2=2.f*z,z3=z+1.f/3.f;
    float p=LtaTable<float>::signed_floor(l*h,1.e-20f),den=g*d*p;
    float q=.5f+b*c/den;
    double bm=br*q*2.*m,bt=-br*(m*m)*(b*c)/(double(den)*den);
    double bp=std::abs(l*h)>1.e-20f?bt*(g*d):0.;
    bl+=bm+bp*h; bh+=bm+bp*l; bd+=bt*p*g;
    double v=bs*(-2.f/g);
    auto cube=[](float x){ return x*(x*x); };
    auto slope=[](float x){ return (x*x)+2.*x*x; };
    bk+=v*(g*d)+v*(z2*g*cube(d))*slope(k)-v*(a*a)*(z3*(d*d));
    bd+=v*k*g+v*cube(k)*(z2*g)*slope(d)-v*(a*a)*k*z3*2.*d;
    return;
  }
  float arg=m*d,t=ops<float>::tanhf(arg),w=g*m*t;
  float am=std::abs(m),ak=std::abs(k),f=am*d*(am/ak);
  float e=kind==3?1.f:ops<float>::expf(-ops<float>::powf(f/5.5f,.4f));
  float p=LtaTable<float>::signed_floor(b*c,1.e-20f),u=l*c+h*b;
  float x=w*l*h+a*m*u,y=b*c-a*a;
  double bx=-br*(.5f*e*g/p),be=-br*x/p*g*.5-br*y/g*w*.5;
  double bw=bx*h*l-br*y/g*(.5f*e)-bs/(k-m);
  double bm=bx*u*a+bw*t*g+bw*(g*m)/std::pow(std::cosh(double(arg)),2)*d;
  bd+=bw*(g*m)/std::pow(std::cosh(double(arg)),2)*m;
  double bv=-bs*(a*a-w)/(double(k-m)*(k-m));
  bk+=bv; bm-=bv;
  if(kind==4&&be) {
    differentiable(f>0,"TCOEF fractional power");
    double bf=-be*std::exp(double(-ops<float>::powf(f/5.5f,.4f)))*.4f*
              std::pow(double(f/5.5f),double(.4f)-1.)/5.5;
    bd+=bf*(am/ak)*am;
    bm+=(std::signbit(m)?-1.:1.)*(bf*(am/ak)*d+bf*(am*d)/ak);
    bk-=(std::signbit(k)?-1.:1.)*bf*(am*d)*am/(double(ak)*ak);
  }
  bl+=bm+bx*h*w+bx*(a*m)*c;
  bh+=bm+bx*(w*l)+bx*(a*m)*b;
}

inline void pull_lta_table(const TriadConst& t,const TInput& in,float dep,const float* k,
                           const double* bars,double* bk,double& bd) {
  const int m=in.msc,kind=int(t.ptriad[9]);
  for(int i=0;i<m;++i) for(int j=0;j<2;++j) {
    double bar=bars[j*m+i];
    if(!bar) continue;
    auto interp=[&](int n,const float* row) {
      return i+1>-t.ism1[n]?t.wism[n]*row[i+t.ism1[n]]+t.wism1[n]*row[i+t.ism[n]]:0.f;
    };
    auto send=[&](int n,double q) {
      if(i+1>-t.ism1[n]) {
        bk[i+t.ism1[n]]+=q*t.wism[n];
        bk[i+t.ism[n]]+=q*t.wism1[n];
      }
    };
    int left=2*j,right=j;
    float a=in.spcsig[i],b=interp(left,in.spcsig),c=interp(right,in.spcsig);
    float l=interp(left,k),h=interp(right,k),r,s;
    LtaTable<float>::m1_tcoef(kind,in.grav,a,b,c,k[i],l,h,dep,&r,&s);
    float q=r/s;
    bk[i]-=bar*(q*q)*t.ptriad[0]*a/(double(k[i])*k[i]);
    double bq=bar*(t.ptriad[0]*(a/k[i]))*2.*q,bl=0,bh=0;
    pull_tcoef(kind,in.grav,a,b,c,k[i],l,h,dep,bq/s,-bq*r/(double(s)*s),bk[i],bl,bh,bd);
    send(left,bl); send(right,bh);
  }
}
} // namespace swg::adj
