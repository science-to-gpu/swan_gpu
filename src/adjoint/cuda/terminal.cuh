#pragma once
#include "adjoint/cuda/guards.cuh"
#include <cfloat>

namespace swg::adj::gpu {
// swanout1.ftn:1716-1749,1822-1848,3433-3465,3613-3650,3874-3966.
// A unique point owner consumes even aliased ROI seeds in request order.
__device__ inline void store(Buffer buf,size_t index,Acc value,Counts& counts) {
  if(!buf.ptr) return;
  if(!isfinite(value)||(!buf.wide&&!isfinite(real(value)))) add(counts.invalid);
  if(buf.wide) static_cast<adj_acc_t*>(buf.ptr)[index]=value;
  else static_cast<real*>(buf.ptr)[index]=real(value);
}
__device__ inline real load(Buffer buf,size_t index,Counts& counts) {
  if(!buf.ptr) return 0;
  real w=buf.wide?real(static_cast<const adj_acc_t*>(buf.ptr)[index]):static_cast<const real*>(buf.ptr)[index];
  if(!isfinite(w)) { add(counts.invalid); return 0; }
  return w;
}
// AC2 is a dense field, never an array of spectral Seed records.
__global__ void spectrum(const Data* cases,Epoch end,size_t na,Buffer buf,bool output) {
  const auto& t=cases[blockIdx.y];
  for(size_t i=threadIdx.x+size_t(blockIdx.x)*blockDim.x;i<na;i+=blockDim.x*gridDim.x) {
    auto offset=blockIdx.y*na+i;
    if(output) store(buf,offset,end.a[offset],*t.counts);
    else t.bars.x.a[i]=load(buf,offset,*t.counts);
  }
}
template<bool Output>
__global__ void terminal(const Data* cases,Epoch end,size_t na,size_t nc,IO io) {
  const auto& t=cases[blockIdx.y];
  int index=int(blockIdx.x*blockDim.x+threadIdx.x);
  if(index>=t.npoint) return;
  int first=index;
  const int D=t.mdc,m=t.msc;
  auto s=t.sig;
  auto a=end.a+size_t(blockIdx.y)*na+size_t(first)*D*m;
  auto y=Output?static_cast<real*>(nullptr):(t.bars.x.a+size_t(first)*D*m);
  for(int j=t.offsets[index];j<t.offsets[index+1];++j) {
    auto u=t.seeds[j];
    auto q=u.node.q;
    auto buf=io.view[int(q)];
    size_t dst=size_t(blockIdx.y)*io.nroi+u.roi;
    if(Output&&!buf.ptr) continue;
    real w=Output?0.f:(io.nroi?load(buf,dst,*t.counts):u.weight);
    if(!Output&&io.nroi&&!w) continue;
    real val=0;
    if(u.column>=0) {
      size_t o=size_t(u.column)*t.npoint+first;
      real factor=q==Quantity::DISSURF&&t.convention.inrhog?t.grav:1.f;
      val=u.factor*end.col[size_t(blockIdx.y)*nc+o]*factor;
      if(!Output) t.bars.x.col[o]+=w*factor*u.factor;
    } else if(q==Quantity::AC2) {
      val=a[u.node.bin]; if(!Output) y[u.node.bin]+=w;
    } else {
      real A=0,E=0,C=0,S=0,M=0,energy=0,th=1.f/(t.tail-1.f);
      auto tail=[&](real p){return 1.f/(p*(1.f+p*(t.frinth-1.f)));};
      real ta=tail(t.tail-1.f),te=tail(t.tail-2.f);
      for(int d=0;d<D;++d) {
        real prev=0,dirsum=0;
        for(int i=0;i<m;++i) {
          real x=a[i*D+d],v=s[i]*x,ss=s[i]*s[i];
          A+=ss*x; E+=(s[i]*ss)*x;
          if(i) {
            real half=.5f*(v+prev)*(s[i]-s[i-1]);
            dirsum+=half; energy+=half*t.ddir;
          }
          prev=v;
        }
        if(m>3) {
          dirsum+=prev*s[m-1]*th;
          energy+=t.ddir*prev*s[m-1]*th;
        }
        dirsum*=t.ddir;
        M+=dirsum; C+=dirsum*t.spcdir[D+d]; S+=dirsum*t.spcdir[2*D+d];
      }
      if(q==Quantity::TM01) {
        A*=t.frintf; E*=t.frintf;
        if(m>3) for(int d=0;d<D;++d) {
          real ah=(s[m-1]*s[m-1])*a[(m-1)*D+d];
          A+=ta*ah; E+=te*(s[m-1]*ah);
        }
        if(!(E>0)) { add(t.counts->nondiff); return; }
        val=(2.f*t.pi)*A/E;
        if constexpr(Output) { store(buf,dst,val,*t.counts); continue; }
        Acc ba=Acc(w)/E*(2.f*t.pi),be=-Acc(w)*(2.f*t.pi*A)/sq(E);
        for(int i=0;i<m;++i) {
          real ss=s[i]*s[i];
          Acc h=ba*t.frintf*ss+be*t.frintf*(s[i]*ss);
          if(m>3&&i==m-1) h+=(ba*ta+be*te*s[i])*ss;
          for(int d=0;d<D;++d) y[i*D+d]+=real(h);
        }
      } else {
        Acc bc=0,bs=0,bm=0;
        if(q==Quantity::HS||q==Quantity::HS2) {
          if(Output&&energy==0) { store(buf,dst,0,*t.counts); continue; }
          if(!(energy>0)) { add(t.counts->nondiff); return; }
          real h=4.f*sqrtf(energy);
          val=q==Quantity::HS?h:h*h;
          if constexpr(Output) { store(buf,dst,val,*t.counts); continue; }
          bm=root_bar(energy,Acc(4)*w*(q==Quantity::HS?1.f:2.f*h));
        } else {
          real r2=C*C+S*S;
          if(!(M>0&&r2>0)) { add(t.counts->nondiff); return; }
          real fraction=sqrtf(r2)/M;
          if(fraction<=sqrtf(FLT_EPSILON)||(q==Quantity::DSPR&&1.f-fraction<=sqrtf(FLT_EPSILON)))
            add(t.counts->illcond);
          Acc bangle=Acc(w)/t.pi*180;
          if(q==Quantity::DIR) {
            auto at=roi::atan2f_cr(S,C);
            if(at.undecided) { add(t.counts->nondiff); return; }
            real deg=(t.bnaut?at.v:t.convention.alcq+at.v)*180.f/t.pi;
            int flags=0;
            val=roi::dir_wrap_degcnv(deg,t.bnaut,t.convention.dnorth,flags);
            if constexpr(Output) { store(buf,dst,val,*t.counts); continue; }
            Acc bphi=(t.bnaut?-bangle:bangle)/(sq(C)+sq(S));
            bc=-bphi*S; bs=bphi*C;
          } else {
            real R=sqrtf(r2),ratio=R/M;
            if(Output&&ratio==1.f) { store(buf,dst,0,*t.counts); continue; }
            if(!(ratio<1.f)) { add(t.counts->nondiff); return; }
            val=sqrtf(2.f-2.f*ratio)*180.f/t.pi;
            if constexpr(Output) { store(buf,dst,val,*t.counts); continue; }
            Acc b=-2*root_bar(2.f-2.f*ratio,bangle),br2=root_bar(r2,b/M);
            bc=br2*2*C; bs=br2*2*S; bm=-b*R/sq(M);
          }
        }
        for(int d=0;d<D;++d) {
          real h=real((bm+bc*t.spcdir[D+d]+bs*t.spcdir[2*D+d])*t.ddir);
          int k=(m-1)*D+d;
          if(m>3) y[k]+=h*th*s[m-1]*s[m-1];
          for(int i=m-1;i>0;--i,k-=D) {
            real b=h*(s[i]-s[i-1])*.5f;
            y[k]+=b*s[i]; y[k-D]+=b*s[i-1];
          }
        }
      }
    }
    if(!isfinite(val)) add(t.counts->invalid);
    if constexpr(Output) store(buf,dst,val,*t.counts);
    else t.output[u.index]=val;
  }
}

// Check raw bars before weighting. Nonnegative IEEE bits admit an integer max.
__global__ void norm(const Data* cases,Epoch x,size_t na,size_t nc,bool last,bool project,int step) {
  const auto& a=cases[blockIdx.y];
  if(!last&&step>=a.steps) return;
  auto& stats=*a.counts;
  unsigned peak=0,raw=0;
  for(size_t j=blockIdx.x*blockDim.x+threadIdx.x;j<na+nc;j+=blockDim.x*gridDim.x) {
    real& b=j<na?a.bars.x.a[j]:a.bars.x.col[j-na];
    real v=j<na?x.a[size_t(blockIdx.y)*na+j]:x.col[size_t(blockIdx.y)*nc+j-na];
    bool clear=project&&j>=na&&((a.zero>>((j-na)/a.npoint))&1u);
    if(!isfinite(b)) add(stats.invalid);
    raw=max(raw,__float_as_uint(fabsf(b)));
    if(clear) b=0;
    real u=fabsf(v*b);
    if(!isfinite(u)) add(stats.invalid);
    peak=max(peak,__float_as_uint(u));
  }
  if(raw) atomicMax(&stats.raw,raw);
  if(peak) {
    atomicMax(&stats.peak,peak);
    if(last) atomicMax(&stats.terminal,peak);
  }
}
} // namespace swg::adj::gpu
