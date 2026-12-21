#pragma once
#include "adjoint/driver/model.h"
#ifdef SWG_ADJ_CUDA
#include "adjoint/resident/arena.h"
#endif

namespace swg::adj::driver {
using View=SwgAdjTensorView;
using Tensor=SwgAdjTaggedTensor;
template<class T> void header(const T* p) {
  valid(p!=nullptr,"missing descriptor");
  ensure(p->struct_size==sizeof(T)&&p->abi_version==SWG_ADJ_ABI_VERSION,Status::abi_mismatch,"ABI header");
}
template<class T> void reset(T& x) {
  x={}; x.struct_size=sizeof(T); x.abi_version=SWG_ADJ_ABI_VERSION;
}
struct Device {
#ifdef SWG_ADJ_CUDA
  int restore=-1;
  explicit Device(const Config& c) {
    if(!c.backend) return;
    int current;
    gpu::check(cudaGetDevice(&current));
    if(current!=c.device_id) { gpu::check(cudaSetDevice(c.device_id)); restore=current; }
  }
  ~Device() { if(restore>=0) cudaSetDevice(restore); }
#else
  explicit Device(const Config&) {}
#endif
};
inline void wait(const Config& c,uintptr_t stream) {
#ifdef SWG_ADJ_CUDA
  if(c.backend) gpu::check(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
#else
  (void)c; (void)stream;
#endif
}
inline size_t bytes(const View& v) { return size_t(v.numel)*(v.dtype?8:4); }
inline void check_view(const Config& c,const View& v) {
  header(&v);
  valid(!v.reserved0&&flag(v.dtype)&&v.ndim>=1&&v.ndim<=4&&v.data_ptr&&
        v.data_ptr%(v.dtype?8:4)==0,"tensor layout");
  size_t count=1;
  for(int j=0;j<v.ndim;++j) {
    valid(v.shape[j]>0&&size_t(v.shape[j])<=INT64_MAX/count,"tensor extent");
    count*=v.shape[j];
  }
  valid(v.numel==int64_t(count)&&count<=(UINTPTR_MAX-v.data_ptr)/(v.dtype?8:4),"tensor span");
  if(!c.backend) {
    valid((v.mem_kind==SWG_ADJ_MEM_HOST||v.mem_kind==SWG_ADJ_MEM_CUDA_HOST)&&!v.device_id,"CPU memory");
    return;
  }
  valid(v.mem_kind==SWG_ADJ_MEM_CUDA&&v.device_id==c.device_id,"CUDA memory");
#ifdef SWG_ADJ_CUDA
  cudaPointerAttributes a{};
  gpu::check(cudaPointerGetAttributes(&a,reinterpret_cast<void*>(v.data_ptr)));
  valid(a.type==cudaMemoryTypeDevice&&a.device==v.device_id,"mismatched CUDA device");
#endif
}
inline void zero(const Config& c,const View& v,uintptr_t stream) {
  check_view(c,v);
  auto ptr=reinterpret_cast<void*>(v.data_ptr);
  if(!c.backend) std::memset(ptr,0,bytes(v));
#ifdef SWG_ADJ_CUDA
  else gpu::check(cudaMemsetAsync(ptr,0,bytes(v),reinterpret_cast<cudaStream_t>(stream)));
#else
  (void)stream;
#endif
}
inline void scrub(const Config& c,const Tensor* dst,unsigned count,uintptr_t stream) noexcept {
  if(!dst||count>16) return;
  for(unsigned j=0;j<count;++j) try {
    header(dst+j);
    zero(c,dst[j].view,stream);
  } catch(...) {} // still try every other valid destination
}
inline double read(const View& v,size_t j) {
  double x=v.dtype?reinterpret_cast<const double*>(v.data_ptr)[j]:reinterpret_cast<const float*>(v.data_ptr)[j];
  cpu::finite(x);
  return x;
}
inline void write(const View& v,size_t j,double x) {
  cpu::finite(x);
  if(v.dtype) reinterpret_cast<double*>(v.data_ptr)[j]=x;
  else {
    cpu::finite(float(x));
    reinterpret_cast<float*>(v.data_ptr)[j]=float(x);
  }
}
struct Spans {
  struct Span { uintptr_t a,b; bool device,writable; };
  std::vector<Span> spans;
  void add(uintptr_t a,size_t n,bool device,bool writable) {
    valid(a&&n<=UINTPTR_MAX-a,"pointer span");
    for(auto s:spans) if(device==s.device&&(writable||s.writable))
      valid(a+n<=s.a||a>=s.b,"overlapping tensors or telemetry");
    spans.push_back({a,a+n,device,writable});
  }
  void host(const int* p,size_t count,bool writable) {
    if(p) {
      valid(aligned(p),"misaligned host array");
      add(uintptr_t(p),count*4,false,writable);
    }
  }
};

struct Tensors {
  const View* v[10]{};
  Tensors(const Deck& d,Spans& spans,const Tensor* entries,unsigned count,unsigned mask,
          bool obs,bool writable,int B,int G) {
    auto& p=d.plan;
    valid(entries&&count&&count<=16,"tensor count");
    for(unsigned j=0;j<count;++j) {
      auto& entry=entries[j];
      header(&entry);
      unsigned bit=entry.tag_bit;
      valid(bit&&!(bit&(bit-1))&&(bit&mask),"unexpected or repeated tag");
      mask^=bit;
      int k=__builtin_ctz(bit);
      auto& x=entry.view;
      check_view(d.cfg,x);
      auto shape=[&](std::initializer_list<int> dims) {
        valid(int(dims.size())==x.ndim&&std::equal(dims.begin(),dims.end(),x.shape),"tensor shape");
      };
      int n=p.n_points;
      if(obs) {
        if(k==9) shape({B,n,p.msc,p.mdc});
        else shape({B,p.n_roi});
      } else switch(k) {
        case 0: shape({G,n}); break;
        case 1: shape({G}); break;
        case 2: if(p.varfr) shape({G,n}); else shape({G}); break;
        case 3: if(p.varwi) shape({B,2,n}); else shape({B,2}); break;
        case 4: shape({B,p.n_bc_points,p.msc,p.mdc}); break;
        case 5: shape({B,n,p.msc,p.mdc}); break;
        case 6: shape({G,2}); break;
        default: throw Failure(Status::invalid,"parameter tag");
      }
      spans.add(x.data_ptr,bytes(x),d.cfg.backend,writable);
      v[k]=&x;
    }
    valid(!mask,"missing tag");
  }
  Inputs download(uintptr_t stream) const {
    Inputs params;
    for(int k=0;k<7;++k) if(v[k]) {
      auto x=*v[k];
      auto& out=params[k];
      out.resize(x.numel);
#ifdef SWG_ADJ_CUDA
      std::vector<double> wide;
      if(x.mem_kind==SWG_ADJ_MEM_CUDA) {
        if(x.dtype) wide.resize(x.numel);
        void* ptr=x.dtype?static_cast<void*>(wide.data()):static_cast<void*>(out.data());
        auto user=reinterpret_cast<cudaStream_t>(stream);
        gpu::check(cudaMemcpyAsync(ptr,reinterpret_cast<void*>(x.data_ptr),bytes(x),cudaMemcpyDeviceToHost,user));
        gpu::check(cudaStreamSynchronize(user));
        x.data_ptr=uintptr_t(ptr);
      }
#else
      (void)stream;
#endif
      for(size_t i=0;i<out.size();++i) {
        out[i]=real(read(x,i)); cpu::finite(out[i]);
        if(k==2||k==4||k==5) valid(out[i]>=0,"negative spectrum or friction");
      }
    }
    return params;
  }
  gpu::IO bindings(const Plan& p,int offset=0,int B=1,int G=1,bool grads=false) const {
    gpu::IO io{};
    io.nroi=p.n_roi; io.spatial_friction=p.varfr; io.spatial_wind=p.varwi;
    for(int i=0;i<10;++i) if(v[i]) {
      bool grouped=grads&&(i==0||i==1||i==2||i==6);
      auto ptr=v[i]->data_ptr+size_t(offset)*(bytes(*v[i])/(grouped?G:B));
      io.view[i]={reinterpret_cast<void*>(ptr),v[i]->dtype!=0};
    }
    return io;
  }
};
} // namespace swg::adj::driver
