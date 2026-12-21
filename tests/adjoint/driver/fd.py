"""B4. Native CUDA M1PosSolver vs independent host VJP at the same forced K."""
from pathlib import Path
import subprocess
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live import D, GPU, AdjointEngine, LIB, require, get, bind
from check import inputs

KEYS = 'depth wlev cf wind bc_spec initial_ac2 psurf'.split()
LIMIT = dict(HS=.03, TM01=.04, DIR=.04, DSPR=.05, QB=.05, DISSURF=.05, UBOT=.05, URMS=.05)


def directions(c, p):
    for k,x in p.items():
        v = x.astype(float)
        if k == 'depth':
            v.fill(1)
            v[0,0] = 0
            yield k, v.copy(), 'uniform'
            v[0,c['KGRPNT']-1] = np.arange(9)/8.
        if k == 'wlev':
            v.fill(1)
        if k == 'psurf':
            v[0,0] = 0
        if k == 'initial_ac2':
            v[:,0] = 0
        yield k, v, k
        if k == 'bc_spec':
            a = np.arange(v.shape[-1])*2*np.pi/v.shape[-1]
            peak = np.argmax(v.sum(axis=(0,1,3)))
            s = (np.arange(v.shape[-2])-peak)[:,None]
            for i, shape in enumerate((np.sign(s), np.sin(a), np.cos(a)-1., np.sin(a)**2)):
                yield k, v*shape, 'shape'+str(i)


def ordered(cfg, k, endpoints):
    args = [LIB.parent/'adj_trace',cfg['capsule_path'],str(cfg['icond']),str(KEYS.index(k)),str(endpoints[0].size),str(cfg["max_iterations"])]
    result = subprocess.run(args,input=b''.join(x.tobytes() for x in endpoints),stdout=subprocess.PIPE,
                            check=True,timeout=60)
    traces = np.array([line.split() for line in result.stdout.splitlines()])
    require(len(traces)==len(endpoints), "missing branch trace")
    n = int(traces[0,0])+1
    diffs = traces[1:]!=traces[0]
    return np.any(diffs[:,1:n].reshape(14,-1),axis=1), np.sum(diffs[:,n:].reshape(14,-1),axis=1)


def window(rows):
    # ADR-0009 §5.2. Rank by FD alone, finest triple on exact ties.
    candidates = []
    for j in range(len(rows)-3,-1,-1):
        block = rows[j:j+3]
        if not all(row['eligible'] for row in block):
            continue
        v = [r['fd'] for r in block]
        if min(v)*max(v)>0 and np.ptp(v)<=.05*abs(np.median(v)):
            candidates.append((np.ptp(v)/abs(np.median(v)), -j, sorted(block,key=lambda r:r['fd'])[1]))
    return min(candidates)[2] if candidates else None


def check(gpu,deck,angular=False,gen3=False):
    cfg,c,p,_ = inputs(deck)
    obs = ['HS','TM01','DIR','DSPR','AC2'] if deck=='westh' else list(LIMIT)
    spec = (0, c['KGRPNT'][3,6]-1, -3, 0)
    if deck in ('westh','fetch'):
        cfg['max_iterations'] = 2 if gen3 else 1
        if gen3:
            require(c['IWIND']==5 and c['IQUAD']==0 and c['ITERMX']>=2, "GEN3 WESTH")
            obs = ['HS']
        del p['depth']
    if angular:
        cfg['max_iterations'] = 1
        cfg['roi_nodes'] = [9*y+1 for y in (2,3,4)]
        p = dict(bc_spec=p['bc_spec'])
        obs = ['DSPR','AC2']
        spec = (0, c['KGRPNT'][3,1]-1, 8, 1)
    cfg.update(params=list(p),observables=obs)
    bar = {}
    with AdjointEngine(backend='cpu', **cfg) as host:
        _,lease,_ = host.forward(p)
        with lease:
            for q in obs:
                w = np.ones((1,3),np.float64)/3
                if q=='AC2':
                    w = np.zeros((1,*c['AC2'].shape))
                    w[spec]=1
                bar[q],_ = host.backward(lease,{q:w})
    out = {}
    with AdjointEngine(backend='cuda', **cfg) as engine:
        arrays = gpu.put(p)
        outputs = gpu.put({q:np.empty((1,*c['AC2'].shape) if q=='AC2' else (1,3),np.float32) for q in obs})
        probes = list(directions(c,p))
        if gen3:
            # WindGrowth switches on speed perturbations. Probe both physical
            # components independently as well as the original radial direction.
            probes.extend(('wind', v[None,:], name) for v,name in zip(np.eye(2), ('east','north')))
        for k,v,label in probes:
            if angular:
                label = 'incident_'+label
            if gen3:
                label = 'gen3_'+label
            x = p[k].astype(float)
            hs = 2.**-np.arange(3,17)
            endpoints = [(x+sign*h*v).astype(np.float32) for h in hs for sign in (-1,1)]
            jump,kink = ordered(cfg,k,[p[k]]+endpoints)
            values = []
            for point in endpoints:
                arrays[k].upload(point)
                y,_,r = engine.forward(arrays, outputs=outputs, retain_lease=False, stream=gpu.stream.value)
                require(r.k_executed==cfg['max_iterations'],"K drift")
                point_values = get(y)
                if 'AC2' in point_values:
                    point_values['AC2'] = np.array([point_values['AC2'][spec]])
                values.append(point_values)
            arrays[k].upload(p[k])
            out[label] = {}
            for q in obs:
                rows = []
                for i,h in enumerate(hs):
                    a,b = values[2*i][q],values[2*i+1][q]
                    change = b.astype(float)-a
                    if q=='DIR':
                        change = (change+180.)%360.-180.
                    delta = float(np.mean(change))
                    ulp = np.maximum(abs(np.spacing(a)),abs(np.spacing(b))).astype(float)
                    require(np.isfinite(change).all() and np.isfinite(ulp).all() and (ulp>0).all(), "FD endpoints")
                    cell_ulps = (abs(change)/ulp).ravel().tolist()
                    dx = endpoints[2*i+1].astype(float)-endpoints[2*i]
                    ad = float(np.sum(bar[q][k]*dx)/(2*h))
                    rows.append(dict(h=float(h),fd=float(delta/(2*h)),ad=ad,jump=bool(jump[i]),kinks=int(kink[i]),
                                     cell_ulps=cell_ulps, mean_resolved=bool(abs(delta)>=32*np.mean(ulp)),
                                     eligible=bool(not jump[i] and delta!=0 and abs(delta)>=32*np.mean(ulp)
                                                   and min(cell_ulps)>=32)))
                chosen = window(rows)
                err = abs(chosen['ad']/chosen['fd']-1) if chosen else None
                out[label][q] = dict(window=chosen,rel=err,ladder=rows,param=k,deck=deck,
                                     K=cfg['max_iterations'],roi=cfg['roi_nodes'])
            print(label, {q: a['rel'] for q,a in out[label].items()},flush=True)
    return out


def matrix(results):
    limits = dict(LIMIT, AC2=.03)
    expected = {name:("warm",4,set(LIMIT)) for name in
                "uniform depth wlev cf psurf bc_spec shape0 shape1 shape2 shape3 initial_ac2".split()}
    expected.update({"incident_"+k:("warm",1,{"DSPR","AC2"})
                     for k in ("bc_spec","shape0","shape1","shape2","shape3")})
    expected["wind"] = ("westh",1,{"HS","TM01","DIR","DSPR","AC2"})
    expected.update({"gen3_"+k:("fetch",2,{"HS"}) for k in ("wind","east","north")})
    require(set(results)==set(expected),"FD directions")
    counts = dict(PASS=0,UNSCORED=0,FAIL=0)
    coverage = dict.fromkeys(limits,0)
    pairs = []
    for direction,(deck,k,obs) in expected.items():
        require(set(results[direction])==obs,"FD observable set")
        for q in sorted(obs):
            item = results[direction][q]
            param = ("wind" if direction.startswith("gen3_") else "depth" if direction=="uniform"
                     else direction if direction in KEYS else "bc_spec")
            require((item["deck"],item["K"],item["param"])==(deck,k,param),"FD binding")
            rows = item["ladder"]
            require([v["h"] for v in rows]==[2.**-i for i in range(3,17)],"FD ladder")
            for r in rows:
                cells = r["cell_ulps"]
                require(len(cells)==(1 if q=="AC2" else 3) and np.isfinite(cells).all()
                        and np.isfinite([r["ad"],r["fd"]]).all(),"FD cell evidence")
                require(r["eligible"]==(not r["jump"] and r["mean_resolved"] and r["fd"]!=0
                                        and min(cells)>=32),"per-cell FD resolution")
            mid = window(rows)
            err = abs(mid["ad"]/mid["fd"]-1) if mid else None
            require(mid==item["window"] and err==item["rel"],"FD selection")
            status = "UNSCORED" if mid is None else "PASS" if err<=limits[q] else "FAIL"
            counts[status] += 1
            if status=="PASS":
                coverage[q] += 1
            pairs.append(dict(param=param,observable=q,direction=direction,deck=deck,K=k,status=status,
                              relative_error=err,limit=limits[q],h=mid["h"] if mid else None,
                              min_cell_ulps=min(mid["cell_ulps"]) if mid else None))
    covered = all(n>=(3 if q=="HS" else 2) for q,n in coverage.items()) and all(
        any(p["direction"]==key and p["status"]=="PASS" for p in pairs) for key in KEYS)
    wind = any(p["param"]=="wind" and p["K"]>=2 and p["observable"]=="HS" and p["status"]=="PASS"
               for p in pairs)
    return dict(pairs=pairs,counts=counts,quantities=coverage,covered=covered,gen3_hs=wind,
                passed=covered and wind and not counts["FAIL"])


if __name__ == '__main__':
    gpu = GPU()
    try:
        results = {**check(gpu,'warm'),**check(gpu,'westh'),**check(gpu,'warm',True),**check(gpu,'fetch',gen3=True)}
        bind("B4", results)
        data = matrix(results)
        bind("b4_matrix",data)
        print(data["counts"],data["quantities"])
        require(data["passed"], "G3b FD coverage or error")
    finally:
        gpu.close()
