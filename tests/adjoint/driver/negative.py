"""Release ABI refusal, status attribution and live negative controls."""
from pathlib import Path
import ctypes as C
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from live import ac, D, LIB, GPU, require, config, run, primal, AdjointEngine, get, bind, same
from check import inputs

proof = {}


def denied(label, code, func):
    try:
        func()
    except ac.SwgAdjError as exc:
        require(exc.status==code, f"{label} {exc} {exc.detail}")
        proof[label] = code
        return exc.receipt
    raise AssertionError("accepted "+label)


def direct():
    L = ac.load_library(LIB)
    cfg = ac.SwgAdjConfig()
    require(L.swg_adj_default_config(C.byref(cfg),C.sizeof(cfg))==0,"default config")
    cfg.capsule_path = bytes(D/"surf.0001.swgc")
    p = ac.init_plan_struct()
    for field,items,code in [
        ("obs_mask",[ac.OBS_RTP,ac.OBS_PDIR,ac.OBS_TPS],ac.E_NONDIFF),
        ("mode",[ac.MODE_IFT],ac.E_UNSUPPORTED),
        ("iquad",[1,3,8,51,52,53],ac.E_UNSUPPORTED),
        ("iwind",[2,9],ac.E_UNSUPPORTED),
        ("varwi",[2],ac.E_INVALID), ("varfr",[255],ac.E_INVALID),
        ("struct_size",[C.sizeof(cfg)-1],ac.E_ABI_MISMATCH)]:
        old = getattr(cfg,field)
        for v in items:
            setattr(cfg,field,v)
            h = C.c_void_p()
            name = field+str(v)
            require(L.swg_adj_plan(C.byref(cfg),C.byref(p))==code and
                    L.swg_adj_create(C.byref(cfg),C.byref(h))==code and not h.value, name)
            proof[name] = code
        setattr(cfg,field,old)
    require(L.swg_adj_destroy(None)==ac.E_LEASE,"null engine")
    proof["null_engine"] = ac.E_LEASE
    cfg.capsule_path = bytes(D/"komen.0001.swgc")
    require(L.swg_adj_plan(C.byref(cfg),C.byref(p))==ac.E_UNSTABLE,"silent mode substitution")
    proof["komen"] = ac.E_UNSTABLE


def reenter(gpu):
    cfg,c = config("warm",batch_size=2,n_groups=1,k_mode="natural")
    p = primal(c,["depth"])
    with AdjointEngine(backend="cuda",**cfg) as engine:
        io = dict(stream=gpu.stream.value,case_status=gpu.telemetry(2),case_k=gpu.telemetry(2))
        _,lease,f = engine.forward(gpu.put(p),outputs=gpu.put(dict(HS=np.ones((2,1),np.float32))),**io)
        with lease:
            dst = gpu.put(dict(depth=np.full(p["depth"].shape,8.,np.float64)))
            def vjp(w):
                _,r = engine.backward(lease,gpu.put(dict(HS=w)),grads=dst,**io)
                return get(dst),r
            w = np.ones((2,1))
            ref,_ = vjp(w)
            require(np.any(ref["depth"]), "dead VJP")
            w[1,0] = np.nan
            denied("bad_seed",ac.E_NONFINITE,lambda:vjp(w))
            require(not np.any(get(dst)["depth"]) and list(io["case_status"][:2])==[0,ac.E_NONFINITE] and
                    list(io["case_k"][:2])==[f.k_executed]*2,"failed peer telemetry")
            proof["failed_case_status"] = io["case_status"].tolist()
            proof["failed_case_k"] = io["case_k"].tolist()
            w.fill(0.)
            zero,r = vjp(w)
            require(r.g4_terminal_zero and not np.any(zero["depth"]), "reseed zero")
            w.fill(1.)
            again,_ = vjp(w)
            same(ref,again,"lease after failure")
            proof["reseed"] = True


def trials(gpu):
    cfg,c = config("warm")
    base = dict(cfg,backend="cuda")
    with AdjointEngine(**base) as e:
        ids = np.asarray(e.bc_nodes(),np.int32)
    denied("bc_nodes",ac.E_INVALID,lambda:AdjointEngine(**base,bc_nodes=ids[::-1].copy()))
    denied("device",ac.E_CUDA,lambda:AdjointEngine(**base,device_id=900))
    gpu.rt.cudaGetLastError()
    for policy,field,size in [("revolve","vram_budget_bytes","device_bytes"),
                              ("host_spill","host_budget_bytes","host_pinned_bytes")]:
        setup = dict(base,checkpoint_policy=policy,checkpoint_slots=0)
        plan = AdjointEngine.plan_config(**setup)
        n = getattr(plan,size)
        require(n>0 and plan.forward_arena_bytes>0 and plan.workspace_bytes>0, "plan")
        denied(field,ac.E_OOM,lambda:AdjointEngine(**setup,**{field:n-1}))
        with AdjointEngine(**setup, **{field:n}) as e:
            require(e.plan().fits_vram,field)
    p = primal(c,['depth'])
    w = dict(HS=np.ones((1,1)))
    for backend in [None,gpu]:
        label = 'gpu' if backend else 'cpu'
        p_bad = dict(depth=p['depth'].copy())
        p_bad['depth'][0,2] = np.nan
        denied(label+" nonfinite",ac.E_NONFINITE,lambda:run(backend,cfg,p_bad,w,1))
        z = run(backend,cfg,p,dict(HS=np.zeros((1,1))),1)
        require(z[2].g4_terminal_zero and z[2].g4_action_weighted_ratio==0 and
                not np.any(z[1]['depth']),"zero terminal")
    cfg,c = config("wind",max_iterations=2,observables=["HS","AC2"])
    u = np.zeros((1,*c["AC2"].shape),np.float32)
    u[0,c['KGRPNT'][0,0]-1].flat[12] = 1
    r = denied("singular",ac.E_NONDIFF,lambda:run(gpu,cfg,primal(c,["depth"]),dict(HS=w["HS"],AC2=u),1))
    require(r.n_singularity_guards>0,"singularity census")
    cfg,c,p,w = inputs("warm")
    shifted = dict(cfg,lib_path=LIB.parent/'libadj_shift.so',backend="cuda")
    normal = AdjointEngine.plan_config(**cfg,backend="cuda")
    mutant = AdjointEngine.plan_config(**shifted)
    require(normal.forward_arena_bytes==mutant.forward_arena_bytes>0,"arena total changed")
    proof["shift_arena_bytes"] = normal.forward_arena_bytes
    cfg['lib_path'] = shifted['lib_path']
    r = denied("shift",ac.E_INTERNAL,lambda:run(gpu,cfg,p,w,1))
    require("native AC2/column offset mismatch" in r.detail,"wrong shift rejection")
    proof["shift_reason"] = r.detail
    cfg['lib_path'] = LIB.parent/'libadj_drop.so'
    for backend in [gpu,None]:
        grad = run(backend,cfg,p,w,1)[1]
        bc = c["BGRIDP"].reshape(-1,6)[:,0]-1
        leak = int(np.count_nonzero(grad["initial_ac2"][:,bc]))
        require(leak>0,"missing A1 red control")
        proof["A1_cuda" if backend else "A1_cpu"] = leak
    cfg,c = config("komen", max_iterations=2)
    for name in ['trip','drop']:
        cfg['lib_path'] = LIB.parent/('libadj_'+name+'.so')
        with AdjointEngine(backend='cuda',**cfg) as engine:
            io = dict(stream=gpu.stream.value,case_status=gpu.telemetry(1),case_k=gpu.telemetry(1))
            _,lease,_ = engine.forward(gpu.put(primal(c,['depth'])),outputs=gpu.put(dict(HS=np.ones((1,1),np.float32))),**io)
            with lease:
                grads = gpu.put(dict(depth=np.full((1,engine.n_points),9.)))
                def pull():
                    return engine.backward(lease,gpu.put(dict(HS=np.ones((1,1)))),grads=grads,**io)
                if name=='trip':
                    r = denied("trip",ac.E_NONDIFF,pull)
                    require(r.n_pivot_guards>0 and io['case_status'][0]==ac.E_NONDIFF and
                            io['case_k'][0]==2 and not np.any(get(grads)['depth']),"lost pivot hazard")
                else:
                    _,r = pull()
                    require(r.n_pivot_guards==0,"drop did not suppress pivot")
                proof[name+"_pivots"] = r.n_pivot_guards
    proof["version"] = ac.SWG_ADJ_ABI_VERSION


if __name__ == "__main__":
    gpu = GPU()
    try:
        direct()
        trials(gpu)
        reenter(gpu)
        print(proof)
        bind("negative", proof)
    finally:
        gpu.close()
