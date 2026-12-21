#pragma once
#include "energy.h"
#include "sites.h"
#include <cuda_runtime.h>

namespace swg::adj {
struct Flips {
  uint64_t plus=0,minus=0,first=0,hash=14695981039346656037ull;
  void add(uint64_t id,unsigned a,unsigned b) {
    unsigned bits=a^b;
    while(bits) {
      unsigned bit=__builtin_ctz(bits);
      uint64_t key=1+32*id+bit;
      if(!first) first=key;
      if(b&(1u<<bit)) ++plus;
      else ++minus;
      hash=(hash^((key<<1)|((b>>bit)&1)))*1099511628211ull;
      bits&=bits-1;
    }
  }
  void print(const char* key) const {
    std::cout<<",\""<<key<<"\":["<<plus<<","<<minus<<","<<first<<","<<hash<<"]";
  }
};

// Static branches have no K dependence. Store by physical point, never
// compact event number. CAD packs the > +eps and < -eps bits per frequency.
struct StaticSites {
  std::vector<unsigned> flags,sector,disp,bottom,cad,band;
  explicit StaticSites(const Fixture& f) {
    auto& t=f.in.t; auto& b=f.b; auto& u=b.t;
    int n=t.mcgrd,m=t.msc,D=t.mdc;
    flags.resize(4*n); sector.resize(4*n*D); disp.resize(n*m); bottom.resize(n*m);
    band.resize(n*m); cad.resize(size_t(4)*n*D*2);
    for(int p=1;p<n;++p) if(b.dep2[p]>t.depmin) for(int i=0;i<m;++i) {
      int j=p*m+i;
      float z=t.spcsig[i]*std::sqrt(b.dep2[p]/t.grav);
      disp[j]=(z>=2.5f)+2*(z<1.e-6f);
      bottom[j]=b.sbot[j].on;
      if(t.iwind) {
        float fpm=b.forcing.wpt[p].sigpkd;
        band[j]=(t.spcsig[i]*b.base.frinth>.7f*fpm)+2*(t.spcsig[i]>=.7f*fpm);
      }
    }
    for(int s=0;s<4;++s) for(size_t j=0;j<u.level_geom[s].size();++j) {
      auto& g=u.level_geom[s][j]; auto& st=u.level_state[s][j];
      int p=g.k[0]-1,k=s*n+p;
      flags[k]=1u|(st.flags<<1);
      if(st.flags&(kTDry|kTNoUpwind|kTNoBins)) continue;
      for(int d=0;d<D;++d)
        sector[k*D+d]=phys::t_anybin(u.cgo[p*m],u.ecos[d],u.esin[d],g.rdx,g.rdy)
          +2*phys::t_in_sector(d+1,st.idcmin,st.idcmax,D);
      if(st.flags&kTCadZero) continue;
      for(int i=0;i<m;++i) {
        auto cl=[&](int h){return t.spcsig[i]/u.kwave[(g.k[h]-1)*m+i];};
        float dx=cl(4)-cl(1),dy=cl(3)-cl(2);
        float cx=.5f*g.rdx[0]*dx+.5f*g.rdx[1]*dy,cy=.5f*g.rdy[0]*dx+.5f*g.rdy[1]*dy;
        float ca=u.cgo[p*m+i]/cl(0);
        for(int d=0;d<D;++d) {
          float v=ca*(u.esin[d]*cx-u.ecos[d]*cy);
          cad[(k*D+d)*2]|=unsigned(v>1.e-8f)<<i;
          cad[(k*D+d)*2+1]|=unsigned(v< -1.e-8f)<<i;
        }
      }
    }
  }
  void compare(const StaticSites& other) const {
    auto diff=[](auto& x,auto& y,const char* key) {
      require(x.size()==y.size(),"static sites");
      Flips count;
      for(size_t j=0;j<x.size();++j) if(x[j]!=y[j]) count.add(j,x[j],y[j]);
      count.print(key);
    };
    diff(flags,other.flags,"wet_scheme"); diff(sector,other.sector,"sector");
    diff(disp,other.disp,"KSCIP"); diff(bottom,other.bottom,"SBOT");
    diff(cad,other.cad,"CAD_sign"); diff(band,other.band,"wind_band");
  }
};

struct Observer {
  R2Visit* device=nullptr;
  std::vector<R2Visit> base,now;
  StaticSites stat;
  Observer(const Fixture& f,int K):now(size_t(f.in.t.mcgrd)*4*K),stat(f) {
    require(f.in.t.msc==32&&f.in.t.mdc==36&&f.in.t.ibot==1,"observer tuple");
    require(cudaMalloc(&device,now.size()*sizeof(R2Visit))==cudaSuccess,"site arena");
    bind_r2(device);
  }
  ~Observer() { cudaFree(device); }
  void reset() {
    require(cudaMemset(device,0,now.size()*sizeof(R2Visit))==cudaSuccess&&
            cudaDeviceSynchronize()==cudaSuccess,"zero observer");
  }
  void compare(const Fixture& f,const unsigned long long* cnt) {
    require(cudaMemcpy(now.data(),device,now.size()*sizeof(R2Visit),cudaMemcpyDeviceToHost)==cudaSuccess,"event download");
    if(base.empty()) base=now;
    Flips live,surf,triad,dia,low,factor,grow,up,down,swapped;
    size_t nu=0,nd=0,nq=0,nt=0,ns=0,n=0;
    for(size_t j=0;j<now.size();++j) {
      auto& a=base[j]; auto& b=now[j];
      n+=b.active; nq+=b.dia; nt+=b.triad; ns+=b.surf==4;
      live.add(j,a.active,b.active); surf.add(j,a.surf,b.surf);
      triad.add(j,a.triad,b.triad); dia.add(j,a.dia,b.dia);
      low.add(j,a.low,b.low); factor.add(j,a.factor,b.factor);
      for(int d=0;d<36;++d) {
        size_t id=36*j+d;
        grow.add(id,a.grow[d],b.grow[d]);
        up.add(id,a.up[d],b.up[d]); down.add(id,a.down[d],b.down[d]);
        // Exchange the two physical site labels of each neighboring
        // direction pair. Flip counts and signs remain exactly unchanged.
        if(a.up[d]!=b.up[d]) swapped.add(id^1,a.up[d],b.up[d]);
        nu+=__builtin_popcount(b.up[d]); nd+=__builtin_popcount(b.down[d]);
      }
    }
    require(n>0&&nu==cnt[kM1CntLimitUp]&&nd==cnt[kM1CntLimitDown]&&nq==cnt[kM1CntSnl2Tasks]
            &&nt==cnt[kM1CntTriadActive]&&ns==cnt[kM1CntSurfBbGe1],"observer census mismatch");
    require(swapped.plus==up.plus&&swapped.minus==up.minus&&
            ((swapped.hash!=up.hash)==bool(up.first)),"flip site swap");
    std::cout<<",\"events\":{\"visits\":"<<n<<",\"swap_digest\":"<<swapped.hash;
    live.print("active"); surf.print("SSURF"); triad.print("triad"); dia.print("DIA");
    low.print("PHILIM_low"); factor.print("RESCALE_negative"); grow.print("wind_growth");
    up.print("limit_up"); down.print("limit_down");
    stat.compare(StaticSites(f));
    std::cout<<"}";
  }
};
} // namespace swg::adj
