"""Integration through the frozen Python interface, including real batched slots."""
from pathlib import Path
import subprocess
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from live import D, LIB, GPU, AdjointEngine, config, read, require, run, primal, same, get, bind

OBS = 'HS TM01 DIR DSPR QB UBOT URMS DISSURF HS2 AC2'.split()
WARM = 'depth wlev cf psurf bc_spec initial_ac2'.split()
ROI = [y*9+6 for y in (2, 3, 4)]


def inputs(deck, B=1, G=1, **kw):
    names = WARM if deck == 'warm' else ['depth', 'wind']
    obs = [k for k in OBS if k != 'DISSURF' or deck == 'warm']
    cfg, c = config(deck, batch_size=B, n_groups=G, params=names, observables=obs, roi_nodes=ROI, **kw)
    p = primal(c, names, B, G)
    weights = {k: np.full((B, len(ROI)), 2.**(-i)) for i, k in enumerate(obs)}
    weights['AC2'] = np.zeros((B, *c["AC2"].shape), np.float32)
    weights['AC2'][:, c['KGRPNT'][3, 6]-1, 5, 1] = .125
    for v in weights.values():
        for j in range(B):
            v[j] *= (j+1)
    return cfg, c, p, weights


def parity(cpu, cuda):
    out = {}
    same(cpu[0], cuda[0], "strict CPU/CUDA")
    for k, x in cpu[1].items():
        a = x.ravel()
        b = cuda[1][k].ravel()
        norm = np.linalg.norm(a)
        if norm == 0:
            require(not np.any(b), k+" zero VJP")
            continue
        rel = float(np.linalg.norm(a-b)/norm)
        dot = float(abs(a@(a-b))/(norm*norm))
        cos = float((a@b)/(norm*np.linalg.norm(b)))
        out[k] = dict(l2=rel, dot=dot, cos=cos)
        require(rel <= (.003 if k in ('cf','wind') else .002) and dot <= .001 and cos >= .999,
                f"{k} {out[k]}")
    return out


def oracle(deck, y, c):
    a = y['AC2'][0, 1:]
    ref = np.fromfile(D/(deck+'.oracle.bin'), '<f4')
    require(np.isfinite(a).all() and ref[:a.size].tobytes() == a.tobytes(),
            f"{deck} G1 {np.sum(ref[:a.size]!=a.ravel())} mismatches")
    if len(ref) > a.size and 'TM01' in y:
        for i, mat in enumerate(ref[a.size:].reshape(-1, 5, 7)):
            same({OBS[i]: mat[1:4, 5]}, {OBS[i]: y[OBS[i]][0]}, deck+" pristine ROI")
    return int(a.size)


def cases(gpu):
    summary = {}
    for deck in ('warm', 'westh', 'komen'):
        cfg, c, p, w = inputs(deck)
        for tag in (deck, 'off/'+deck) if deck != 'komen' else [deck]:
            if tag != deck:
                modified = primal(read(D/(tag+'.0001.swgc')), p)
                for k in p:
                    if deck == 'warm' or k == 'wind':
                        require(not np.array_equal(modified[k], p[k]), k+" unchanged")
                p = modified
            x = run(None, cfg, p, w)
            y = run(gpu, cfg, p, w)
            n = oracle(tag, y[0], c)
            if 'initial_ac2' in p:
                bc = c['BGRIDP'].reshape(-1, 6)[:, 0]-1
                for grad in (x[1], y[1]):
                    require(not np.any(grad['initial_ac2'][:, bc]) and np.any(grad['initial_ac2']) and
                            np.any(grad['bc_spec']), "hotstart projection")
            summary[tag] = dict(compared=n, vjp=parity(x, y), receipt=vars(y[2]), plan=vars(y[3]))
            print(tag, summary[tag]['vjp'], flush=True)
    for deck in ('m1b_surf','m1b_roi_surfspot_a'):
        cfg,c = config(deck, observables=['HS','AC2'], checkpoint_slots=8)
        p = primal(c, ['depth'])
        w = dict(HS=np.ones((1,1)), AC2=np.zeros((1,*c['AC2'].shape),np.float32))
        y = run(gpu, cfg, p, w)
        summary[deck] = dict(compared=oracle(deck, y[0], c), receipt=vars(y[2]), plan=vars(y[3]))
    return summary


def conventions(gpu):
    deck = "convention/surf"
    params = ["depth","bc_spec"]
    cfg,c = config(deck,observables=OBS,params=params,roi_nodes=ROI)
    angles = {k:c[k] for k in ("ALPC","RHO","DNORTH","BNAUT","INRHOG")}
    require(angles==dict(ALPC=float(np.float32(np.pi/12)),RHO=1030.,DNORTH=101.,BNAUT=1,INRHOG=1),
            "convention fixture")
    p = primal(c,params)
    w = {k:np.zeros((1,3)) for k in OBS}
    w["AC2"] = np.zeros((1,*c["AC2"].shape),np.float32)
    quantities = ["HS","DIR","DSPR","DISSURF"]
    raw = subprocess.check_output([LIB.parent/"adj_mixed",cfg["capsule_path"]],timeout=60)
    mixed = np.frombuffer(raw,"<f4").reshape(len(quantities),*p["bc_spec"].shape)
    rows = {}
    for q,ref in zip(quantities,mixed):
        w[q].fill(1.)
        cpu = run(None,cfg,p,w)
        cuda = run(gpu,cfg,p,w)
        n = oracle(deck,cuda[0],c)
        comparison = parity(cpu,cuda)
        require(set(comparison)==set(params) and np.any(ref),q+" inactive")
        same({"bc_spec":ref.astype(np.float64)},{"bc_spec":cuda[1]["bc_spec"]},q+" mixed VJP")
        rows[q] = dict(fp64=comparison, mixed_bc_bins=ref.size, mixed_bit_diffs=0)
        w[q].fill(0.)
    return dict(convention=angles,compared=n,bit_diffs=0,vjp=rows)


def spill(gpu):
    rows = {}
    for deck in ("madsen","collins","komen","warm"):
        params = dict(madsen=["depth","cf"],collins=["depth","cf"],komen=["depth","wind"],warm=WARM)[deck]
        obs = OBS if deck=="warm" else [q for q in OBS if q!="DISSURF"]
        cfg,c = config(deck,params=params,observables=obs,batch_size=2,n_groups=1,
                       checkpoint_slots=0,max_iterations=4,roi_nodes=ROI)
        p = primal(c,params,2)
        w = {k:np.array([[1.,1.,1.],[2.,2.,2.]])*2.**-i for i,k in enumerate(obs)}
        w["AC2"] = np.zeros((2,*c["AC2"].shape),np.float32)
        cpu = run(None,dict(cfg,checkpoint_policy="full_tape"),p,w,1)
        cuda = run(gpu,dict(cfg,checkpoint_policy="host_spill"),p,w,1)
        plan = cuda[3]
        require(cuda[2].k_executed==4 and plan.batch_size==2 and plan.host_pinned_bytes>0,"spill")
        rows[deck] = dict(K=4,B=2,pinned=plan.host_pinned_bytes,compared=oracle(deck,cuda[0],c),
                          vjp=parity(cpu,cuda))
        print("host_spill",deck,2,4,plan.host_pinned_bytes,flush=True)
    return rows


def batch(gpu, san=False):
    cfg,c,p,w = inputs("warm", 2 if san else 4, max_iterations=1 if san else 2)
    B = cfg["batch_size"]
    p['bc_spec'][1:] *= np.float32(1.05)
    y = run(gpu, cfg, p, w)
    if san:
        print("sanitizer batch complete", B, y[2].k_executed)
        return
    shared = parity(run(None, cfg, p, w), y)
    print("G=1", shared, flush=True)
    for policy, slots in [('full_tape',0),('host_spill',0),('revolve',8)]:
        other = run(gpu, dict(cfg,checkpoint_policy=policy,checkpoint_slots=slots), p, w)
        same(y[0], other[0], policy)
        same(y[1], other[1], policy)
        require(bool(other[3].host_pinned_bytes)==(policy=='host_spill'), "spill accounting")
    sums = {}
    for j in range(B):
        solo = {k: v[j:j+1] if len(v)>1 else v for k,v in p.items()}
        ys, gs, _, _ = run(gpu, dict(cfg,batch_size=1), solo, {k:v[j:j+1] for k,v in w.items()},1)
        same(ys, {k:v[j:j+1] for k,v in y[0].items()}, "batched output")
        for k,v in gs.items():
            if len(p[k]) == 1:
                sums[k] = sums.get(k,0)+v
            else:
                same({k:v},{k:y[1][k][j:j+1]}, "case gradient")
    same(sums,{k:y[1][k] for k in sums},"canonical G=1")
    cfg,c = config('m1b_surf', batch_size=B, n_groups=B, max_iterations=2)
    p = primal(c,['depth'],B,B)
    for j in range(B):
        p['depth'][j,1:] += np.float32(.015625*j)
    w = dict(HS=np.ones((B,1)))
    y = run(gpu,cfg,p,w)
    require(len(np.unique(y[0]['HS']))==B, "depth cases not distinct")
    for j in range(B):
        u = run(gpu,dict(cfg,batch_size=1,n_groups=1),dict(depth=p['depth'][j:j+1]),dict(HS=w['HS'][:1]),1)
        for i in [0,1]:
            same(u[i],{k:v[j:j+1] for k,v in y[i].items()},"distinct G=B")
    return dict(shared=shared, distinct_HS=y[0]['HS'].tolist(), distinct=parity(run(None,cfg,p,w,1),y))


if __name__ == "__main__":
    gpu = GPU()
    try:
        for name in sys.argv[1:]:
            result = batch(gpu, True) if name=="san" else {"cases":cases,"batch":batch,"conventions":conventions,"spill":spill}[name](gpu)
            if result:
                bind(name, result)
    finally:
        gpu.close()
