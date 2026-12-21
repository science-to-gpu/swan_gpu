#pragma once
#include "adjoint/contract/adj_contract.h"
#include "adjoint/primal/sources.h"
#include <cstring>
#include "adjoint/tables/wind.h"

namespace swg::adj {
// SWAN 41.51 swanser.ftn:558 KSCIP1, point/tcase.cpp:491-518.
template<class T>
void adj_kscip1(T d,float sig,float grav,T& k,T& cg,Trace& tr) {
  using M=ops<T>;
  T root=M::sqrt_r(d/grav), z=sig*root;
  if (tr.mark(Dispersion,z>=2.5f)) {
    k=sig*sig/grav;
    cg=0.5f*grav/sig;
  } else if (tr.mark(Dispersion,z<1.e-6f)) {
    k=z/d;
    cg=root*grav;
  } else {
    T u=z*z,p2=u*u,p3=u*u*u,p4=p2*p2;
    T c=M::sqrt_r(grav*d/(u+1.f/(1.f+0.666f*u+0.445f*p2-0.105f*p3+0.272f*p4)));
    k=sig/c;
    T kd=k*d;
    T f=2.f*kd/M::sinh(2.f*kd);
    cg=0.5f*(1.f+f)*c;
  }
}

// SWAN 41.51 swancom4.ftn:2999 TCOEF and FAC3WW (point/m1pos_case.cpp:1290).
template<class T> struct LtaTable {
  using M=ops<T>;
  static T powi3(T x) { return x*(x*x); }
  static T signed_floor(T x,float lo) {
    return M::abs(x)>lo ? x : T(std::copysign(lo,value(x)));
  }
  static void m1_tcoef(int32_t itrf, T grav, T w1, T w2, T w12, T k1, T k2, T k12, T dep, T* r, T* s) {
    *r = 0.f;
    *s = 1.f;
    if (!(w1 != 0.f) || !(k1 != 0.f)) return;
    const T dep_2 = dep * dep;
    const T dep_3 = powi3(dep);
    const T b = 1.f / 15.f;
    const T b2 = 2.f * b;
    const T b3 = b + 1.f / 3.f;
    if (itrf == 1) {
      *r = 0.75f * w1;
      *s = -dep * M::sqrt_r(grav * dep);
    } else if (itrf == 2) {
      const T p = signed_floor(k2 * k12,1.e-20f);
      const T kk = k2 + k12;
      *r = (0.5f + ((w2 * w12) / (grav * dep * p))) * (kk * kk);
      *s = (-2.f / grav) * ((grav * dep * k1) + (b2 * grav * dep_3 * powi3(k1)) - (b3 * dep_2 * k1 * (w1 * w1)));
    } else if (itrf == 3 || itrf == 4) {
      const T klm = k2 + k12;
      const T wlm2 = grav * klm * M::tanhf(klm * dep);
      const T fac1 = M::abs(klm) * dep * (M::abs(klm) / M::abs(k1));
      T fac2 = M::expf(-M::powf(fac1 / 5.5f, 0.4f));
      if (itrf == 3) fac2 = 1.f;
      const T p = signed_floor(w2 * w12,1.e-20f);
      *r = -(0.5f * fac2 * grav / p * (wlm2 * k2 * k12 + w1 * klm * (k2 * w12 + k12 * w2))) - 0.5f * fac2 * wlm2 / grav * (w2 * w12 - w1 * w1);
      *s = (w1 * w1 - wlm2) / (k1 - klm);
    }
  }
  static void row(const TriadConst& tc, const TInput& t, T dep, const T* kw, T* out_p) {
    const float* sig=t.spcsig; int msc=t.msc, itrf=int(tc.ptriad[9]);
    const bool wet=dep>t.depmin;
    auto K = [&](int32_t is) { return kw[static_cast<size_t>(is - 1)]; };
    for (int32_t is = 1; is <= msc; ++is) {
      const T w0 = sig[is - 1], wn0 = K(is), c0 = w0 / wn0;
      T wm = 0.f, wnm = 0.f, wpm = 0.f, wnpm = 0.f, r = 0.f, s = 1.f, rint = 0.f;
      if (is > -tc.ism1[0]) {
        wm = tc.wism[0] * sig[is + tc.ism1[0] - 1] + tc.wism1[0] * sig[is + tc.ism[0] - 1];
        wnm = tc.wism[0] * K(is + tc.ism1[0]) + tc.wism1[0] * K(is + tc.ism[0]);
      }
      if (wet) {
        m1_tcoef(itrf, t.grav, w0, wm, wm, wn0, wnm, wnm, dep, &r, &s);
        rint = r / s;
      }
      out_p[is - 1] = tc.ptriad[0] * c0 * (rint * rint);
      wm = wnm = wpm = wnpm = 0.f;
      rint = 0.f;
      if (is > -tc.ism1[1]) {
        wpm = tc.wism[1] * sig[is + tc.ism1[1] - 1] + tc.wism1[1] * sig[is + tc.ism[1] - 1];
        wnpm = tc.wism[1] * K(is + tc.ism1[1]) + tc.wism1[1] * K(is + tc.ism[1]);
      }
      if (is > -tc.ism1[2]) {
        wm = tc.wism[2] * sig[is + tc.ism1[2] - 1] + tc.wism1[2] * sig[is + tc.ism[2] - 1];
        wnm = tc.wism[2] * K(is + tc.ism1[2]) + tc.wism1[2] * K(is + tc.ism[2]);
      }
      if (wet) {
        m1_tcoef(itrf, t.grav, w0, wm, wpm, wn0, wnm, wnpm, dep, &r, &s);
        rint = r / s;
      }
      out_p[msc + is - 1] = tc.ptriad[0] * c0 * (rint * rint);
    }
  }
};

struct Direction {
  std::vector<double> depth,friction,wind_x,wind_y,bc_spec,initial_ac2;
  double wlev=0;
  double gamma=0, alpha=0, cf=0;
  explicit Direction(int n): depth(n),friction(n),wind_x(n),wind_y(n) {}
};

template<class T> struct Tables {
  Tables()=default; // isolated block replay (only AF11 is read by the shift)
  using M=Sources<T>;
  std::vector<T> dep,k,cg,s2,facb,sig,af11,qtl1,qtl2,sigpkd,alpmd,hp,fp,f2;
  std::vector<Wind<T>> wind;
  std::vector<T> friction,dirdis;
  T gamma,alpha,cf;
  uint64_t checked=0;
  void check(T x,float y,Trace& tr) {
    ++checked;
    float a=value(x);
    tr.counters[kAdjCntReplayMismatch]+= !std::isfinite(a) || std::memcmp(&a,&y,4)!=0;
  }

  Tables(const M1PosInput& in,const M1PosTables& b,const Direction& v,double h,Trace& tr) {
    const auto& t=in.t;
    const auto& mp=b.base;
    const int n=t.mcgrd,m=t.msc;
    const size_t nm=size_t(n)*m;
    dep.resize(n); k.resize(nm,T(-1)); cg.resize(nm); s2.resize(nm); facb.resize(nm);
    sig.assign(t.spcsig,t.spcsig+m); af11.assign(b.af11.begin(),b.af11.end());
    qtl1.assign(b.qtl1.begin(),b.qtl1.end());
    int m4=mp.triad.msc4d;
    if (t.itriad==5) qtl2.resize(size_t(n)*2*m4);
    if (t.itriad==1) qtl2.resize(nm*2);
    sigpkd.resize(n); alpmd.resize(n);
    if (b.forcing.frozen_p_ok) { hp.resize(nm); fp.resize(nm); f2.resize(nm); }
    gamma=seed<T>(mp.psurf2,h*v.gamma); alpha=seed<T>(mp.psurf1,h*v.alpha);
    cf=seed<T>(t.ibot==1?in.pbot[2]:mp.frc_const,h*v.cf);
    friction.resize(n);
    if(t.iwind) { wind.resize(n); dirdis.resize(size_t(n)*t.mdc); }
    std::vector<T> temp(m);
    SerialLane lane;
    for (int p=0;p<n;++p) {
      T d=dep[p]=seed<T>(b.dep2[p],h*(v.depth.at(p)+(p?v.wlev:0.)));
      if (!tr.mark(WetScheme,d>t.depmin)) continue;
      friction[p]=mp.varfr?seed<T>(b.frcoef[p],h*v.friction.at(p)):cf;
      const auto* wp=t.iwind ? &b.forcing.wpt[p] : nullptr;
      if (wp) {
        // SWAN 41.51 swancom3.ftn:354-391 WNDPAR. Both forcing variants are live.
        const auto& w=wind[p]=wind_table<T>(in,*wp,p,h*v.wind_x.at(p),h*v.wind_y.at(p),tr);
        check(w.ct,wp->ctw,tr); check(w.st,wp->stw,tr);
        check(w.uf[0],wp->ufric[0],tr); check(w.uf[1],wp->ufric[1],tr);
        check(w.speed,wp->wind10[0],tr);
        for(int id=0;id<t.mdc;++id) {
          T co=b.t.ecos[id]*w.ct+b.t.esin[id]*w.st;
          int j=p*t.mdc+id;
          dirdis[j]=co<=0.f?T(0):.434917f*M::powf(co,T(.6f));
          check(dirdis[j],b.forcing.dirdis[j],tr);
        }
        T u=w.speed;
        T dnd=t.grav*d/(u*u);
        if (dnd>50.f) dnd=T(50);
        T pk=2.f*t.pi*0.13f*t.grav/u;
        sigpkd[p]=pk/M::tanhf(0.833f*M::powf(dnd,0.375f));
        alpmd[p]=0.0081f+(0.013f-0.0081f)*M::expf(-1.f*dnd);
        check(sigpkd[p],wp->sigpkd,tr); check(alpmd[p],wp->alpmd,tr);
      }
      size_t off=size_t(p)*m;
      for (int i=0;i<m;++i) {
        size_t j=off+i;
        adj_kscip1(d,t.spcsig[i],t.grav,k[j],cg[j],tr);
        // swancom1.ftn SINTGRL and swancom2.ftn:517-523 SBOT
        T kd=k[j]*d;
        T sh=M::sinh(kd<30.f ? kd : T(30));
        s2[j]=sh*sh;
        if (tr.mark(Bottom,t.ibot&&kd<10.f)) {
          T q=sig[i]/sh;
          facb[j]=t.ibot==1 ? (cf/(t.grav*t.grav))*(q*q) : q*q;
        }
        check(k[j],b.t.kwave[j],tr); check(cg[j],b.t.cgo[j],tr);
        check(s2[j],b.t.sinh2[j],tr); if(t.ibot) check(facb[j],b.sbot[j].facb,tr);
        if (b.forcing.frozen_p_ok) {
          T arg=25.76f*(wind[p].uf[1]*k[j]/sig[i]-0.1f);
          hp[j]=(3.f+M::tanhf(arg))*0.5f;
          f2[j]=M::sqrt_r(t.grav*k[j]);
          fp[j]=M::powf(f2[j]/sig[i],hp[j]-1.f);
          check(hp[j],b.forcing.fz_halfp[j],tr); check(f2[j],b.forcing.fz_fac2[j],tr);
          check(fp[j],b.forcing.fz_f2pow[j],tr);
        }
      }
      if (t.itriad==5) M::dcta_regen_qtl2(lane,m,m4,mp.triad.ptriad[1],d,&k[off],&cg[off],
        qtl1.data(),b.pair_is1.data(),b.pair_is2.data(),temp.data(),&qtl2[size_t(p)*2*m4]);
      if (t.itriad==1) {
        LtaTable<T>::row(mp.triad,t,d,&k[off],&qtl2[off*2]);
        for (size_t j=off*2;j<(off+m)*2;++j) check(qtl2[j],b.lta_qtl2[j],tr);
      }
    }
  }
};
} // namespace swg::adj
