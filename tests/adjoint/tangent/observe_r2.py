"""Generate a read-only control observer in scratch for a *second* solve.
Never included by the native FD binary. No production source edits.
"""
from pathlib import Path
import sys

out = Path(sys.argv[1])/'phys'
out.mkdir(parents=True, exist_ok=True)
text = Path('src/phys/m1pos_point.h').read_text()


def after(anchor, extra):
    global text
    if text.count(anchor) != 1:
        raise ValueError(anchor)
    if not anchor.startswith('#'):
        extra = '#if defined(__CUDA_ARCH__)\n'+extra+'\n#endif'
    text = text.replace(anchor, anchor+'\n'+extra+'\n')


after('#include "point/m1pos_model.h"', '''
#include <stdexcept>
#include "tangent/sites.h"
__device__ R2Visit* r2_sites;
void bind_r2(R2Visit* ptr) {
  if(cudaMemcpyToSymbol(r2_sites,&ptr,sizeof(ptr))!=cudaSuccess) throw std::runtime_error("bind sites");
}
''')
after('const int32_t srank = ldg_ro(&g.rank);', '''
    R2Visit* events = r2_sites + ((cs.iter-1)*4+v.sweep)*np + kown;
    if(lead) events->active=1;
''')
after('SurfScalars ss = ssurf_scalars(etot, hm, qb, sigm01, mp.kteta, mp.psurf1, mp.pi);',
      '            events->surf=1u<<ss.arm;')
after('if (lead) lane.count_add_u64(cs.counters, (tev & kNlEvTriadUrsOn) ? kM1CntTriadActive : kM1CntTriadSkipped, 1ull);',
      '        if(lead) events->triad=(tev & kNlEvTriadUrsOn)!=0;')
after('if (lead) lane.count_add_u64(cs.counters, kM1CntSnl2Tasks, 1ull);',
      '          if(lead) events->dia=1;')
after('groww = ac2cen <= alimw;', '              if(insec&&groww) atomicOr(&events->grow[id],1u<<is);')
after('transport_solmat_freq(is, mdc, idcmin, idcmax, srank, own, ra, da, la, ua, p4_cnt[0], p4_diag);', '''
          real total=0,pos=0;
          bool neg=false;
          for(int r=idcmin;r<=idcmax;++r) {
            real x=own(t_wrap(r,mdc)-1,is);
            total+=x;
            if(x<0) neg=true;
            else pos+=x;
          }
          if(neg&&total/(pos<real(1.e-15)?real(1.e-15):pos)<0)
            atomicOr(&events->factor,1u<<is);
''')
after('const bool low_on = qb_loc < mp.pn28;', '        if(lead) events->low=low_on;')
for idx, tag in enumerate(('up', 'down')):
    after(f'++lim[{idx}];', '            atomicOr(&events->'+tag+'[id],1u<<is);')
(out/'m1pos_point.h').write_text(text)
