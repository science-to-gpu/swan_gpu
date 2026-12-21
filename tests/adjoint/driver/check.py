"""Integration through the frozen Python interface, including real batched slots."""
from pathlib import Path
import subprocess
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from live import ac, D, LIB, GPU, AdjointEngine, config, read, require, run, primal, same, get, bind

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
    if len(ref) > a.size and 'TM01' in y and y['TM01'].shape[1] == 3:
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


def target3(gpu):
    """Qualify VARWI=1 (WESTH/KOMEN) and ITRIAD=1 (LTA) across complete B=1/4, G=1/4 grid (A5)."""
    cases_spec = [
        ("lta", ["depth"], 1, 1, "depth", 5e-3),
        ("lta", ["depth"], 4, 1, None, None),
        ("lta", ["depth"], 4, 4, None, None),
        ("varwi_westh", ["depth", "wind"], 1, 1, "wind", 3e-3),
        ("varwi_westh", ["depth", "wind"], 4, 1, None, None),
        ("varwi_westh", ["depth", "wind"], 4, 4, None, None),
        ("varwi_komen", ["depth", "wind"], 1, 1, "wind", 5e-3),
        ("varwi_komen", ["depth", "wind"], 4, 1, None, None),
        ("varwi_komen", ["depth", "wind"], 4, 4, None, None),
    ]
    rows = {}
    lta_b1_ref = None
    for deck, pnames, B, G, fd_param, fd_h in cases_spec:
        cfg, c = config(deck, batch_size=B, n_groups=G, params=pnames,
                        observables=["HS", "TM01", "AC2"], checkpoint_policy="revolve", checkpoint_slots=3)
        # Explicit active feature-flag assertions (A5): never allow silent feature omission.
        if deck == "lta":
            require(int(c["ITRIAD"]) == 1 and int(c["IQUAD"]) == 0 and int(c["IWIND"]) == 0
                    and int(c["VARWI"]) == 0 and cfg["mode"] == "discrete", f"{deck} flags")
        elif deck == "varwi_westh":
            require(int(c["VARWI"]) == 1 and int(c["IWIND"]) == 5 and int(c["IWCAP"]) == 7
                    and int(c["ITRIAD"]) == 5 and int(c["IQUAD"]) == 0, f"{deck} flags")
        elif deck == "varwi_komen":
            require(int(c["VARWI"]) == 1 and int(c["IWIND"]) == 3 and int(c["IWCAP"]) == 1
                    and int(c["IQUAD"]) == 2 and cfg["mode"] == "dia_implicit", f"{deck} flags")
        wet = c["KGRPNT"].ravel() - 1
        roi = [int(i) for i in np.flatnonzero(wet > 0)]
        cfg["roi_nodes"] = roi
        p = primal(c, pnames, B, G)
        if "wind" in p:
            require(float(np.ptp(p["wind"][0, 0, 1:])) > 0.1 and float(np.ptp(p["wind"][0, 1, 1:])) > 0.1,
                    f"{deck} wind field not spatially varying")
        if B > 1 and "wind" in p:
            for j in range(1, B):
                p["wind"][j] = p["wind"][0] * np.float32(1.0 + 0.04 * j)
        if G > 1 and "depth" in p:
            for g in range(1, G):
                p["depth"][g, 1:] = p["depth"][0, 1:] * np.float32(1.0 + 0.02 * g)
        rng = np.random.default_rng(20261221)
        w = {
            "HS": rng.uniform(0.5, 1.5, size=(B, len(roi))).astype(np.float64),
            "TM01": rng.uniform(0.2, 0.8, size=(B, len(roi))).astype(np.float64),
            "AC2": np.zeros((B, *c["AC2"].shape), np.float32),
        }
        cpu = run(None, cfg, p, w, repeats=1)
        cuda = run(gpu, cfg, p, w, repeats=2)
        case0_oracle = oracle(deck, cuda[0], c)
        same(cpu[0], cuda[0], f"{deck} B={B} G={G} CPU/CUDA")
        batch_parity_bins = int(B * cuda[0]["AC2"][0, 1:].size)
        if deck == "lta" and B == 1 and G == 1:
            lta_b1_ref = (cfg, roi, p, w, cuda[0]["AC2"].copy(), cuda[1]["depth"].copy())
        vjp = {}
        for k in pnames:
            a = cpu[1][k].ravel()
            b = cuda[1][k].ravel()
            na = float(np.linalg.norm(a))
            nb = float(np.linalg.norm(b))
            require(na > 0 and nb > 0 and np.isfinite(b).all(), f"{deck} {k} degenerate")
            rel = float(np.linalg.norm(a - b) / na)
            cos = float(np.dot(a, b) / (na * nb))
            vjp[k] = dict(l2=rel, cos=cos, shape=list(cuda[1][k].shape))
            require(rel <= 2e-7 and cos >= 0.999999, f"{deck} B={B} G={G} {k} {vjp[k]}")
        rec = cuda[2]
        require(rec.status == 0 and rec.n_replay_mismatches == 0 and rec.n_delta_nonfinite == 0
                and rec.g4_action_weighted_ratio <= 1e6, f"{deck} receipt")
        row = dict(deck=deck, B=B, G=G, varwi=bool(c["VARWI"]), itriad=int(c["ITRIAD"]),
                   iwind=int(c["IWIND"]), iwcap=int(c["IWCAP"]), iquad=int(c["IQUAD"]),
                   mode=cfg["mode"], case0_oracle_compared=case0_oracle,
                   batch_cpu_gpu_compared=batch_parity_bins,
                   vjp=vjp, receipt=vars(rec), plan=vars(cuda[3]))
        if fd_h is not None:
            nx, ny = int(c["MXC"]), int(c["MYC"])
            v = np.zeros_like(p[fd_param], dtype=np.float64)
            for iy in range(ny):
                for ix in range(nx):
                    pt = int(c["KGRPNT"][iy, ix]) - 1
                    if pt > 0:
                        if fd_param == "wind":
                            v[0, 0, pt] = 0.5 + 0.5 * (ix / (nx - 1.0))
                            v[0, 1, pt] = 0.3 - 0.6 * (iy / (ny - 1.0))
                        else:
                            v[0, pt] = 0.5 + 0.5 * (ix / (nx - 1.0))
            p_plus = dict(p, **{fd_param: (p[fd_param].astype(np.float64) + fd_h * v).astype(np.float32)})
            p_minus = dict(p, **{fd_param: (p[fd_param].astype(np.float64) - fd_h * v).astype(np.float32)})
            dv = (p_plus[fd_param].astype(np.float64) - p_minus[fd_param].astype(np.float64)) / (2.0 * fd_h)
            ad_gpu = float(np.sum(cuda[1][fd_param] * dv))
            cfg_fd = dict(cfg, observables=["HS", "TM01"])
            io = dict(stream=gpu.stream.value)
            with AdjointEngine(backend="cuda", **cfg_fd) as eng:
                d_out = gpu.put(dict(HS=np.zeros((1, len(roi)), np.float32), TM01=np.zeros((1, len(roi)), np.float32)))
                def eval_cuda(pp):
                    y_d, _, rf = eng.forward(gpu.put(pp), outputs=d_out, retain_lease=False, **io)
                    require(rf.k_executed == cfg_fd["max_iterations"], "FD K drift")
                    yv = get(y_d)
                    return float(np.sum(w["HS"] * yv["HS"].astype(np.float64)) +
                                 np.sum(w["TM01"] * yv["TM01"].astype(np.float64)))
                fd_val = (eval_cuda(p_plus) - eval_cuda(p_minus)) / (2.0 * fd_h)
            rel_fd = float(abs(ad_gpu - fd_val) / max(abs(fd_val), 1e-30))
            require(rel_fd < 0.005, f"{deck} {fd_param} FD rel_err={rel_fd}")
            row[fd_param + "_fd"] = dict(param=fd_param, h=fd_h, ad_gpu=ad_gpu, fd=fd_val, rel_err=rel_fd)
        key = f"{deck}_B{B}_G{G}"
        rows[key] = row
        fd_info = row.get("wind_fd") or row.get("depth_fd") or {}
        print("target3", key, {k: round(v["l2"], 12) for k, v in vjp.items()}, fd_info.get("rel_err"), flush=True)

    # A5 negative control: verify TRIAD LTA genuinely changes BOTH forward AC2 and depth VJP.
    cfg_lta, roi_lta, p_lta, w_lta, ac2_lta, grad_lta = lta_b1_ref
    cfg_off, c_off = config("lta_off", batch_size=1, n_groups=1, params=["depth"],
                            observables=["HS", "TM01", "AC2"], checkpoint_policy="revolve",
                            checkpoint_slots=3, roi_nodes=roi_lta)
    require(int(c_off["ITRIAD"]) == 0, "lta_off must have ITRIAD=0")
    off_cuda = run(gpu, cfg_off, p_lta, w_lta, repeats=1)
    oracle("lta_off", off_cuda[0], c_off)
    ac2_diffs = int(np.count_nonzero(ac2_lta.view("u4") != off_cuda[0]["AC2"].view("u4")))
    grad_rel_diff = float(np.linalg.norm(grad_lta - off_cuda[1]["depth"]) / np.linalg.norm(grad_lta))
    require(ac2_diffs > 0 and grad_rel_diff > 1e-3,
            f"LTA negative control failed: ac2_diffs={ac2_diffs} grad_rel_diff={grad_rel_diff}")
    rows["lta_negative_control"] = dict(itriad_off=int(c_off["ITRIAD"]), ac2_bit_diffs_vs_lta=ac2_diffs,
                                        depth_grad_rel_diff_vs_lta=grad_rel_diff, passed=True)
    print("target3 lta_negative_control", rows["lta_negative_control"], flush=True)
    return rows


def thresh_r(gpu):
    """Verify Target 1A (thresh_r=0.50) CPU/GPU VJP parity <= 1e-6 and matched-K pristine oracle diffs (A4)."""
    rows = {}
    for deck, K, ref_deck in (("komen25", 10, "komen10"), ("komen25", 25, "komen25"),
                              ("westh25", 15, "westh15"), ("westh25", 25, "westh25")):
        cfg, c = config(deck, mode="dia_implicit", max_iterations=K, params=["depth"],
                        observables=["HS", "TM01", "AC2"], checkpoint_policy="revolve", checkpoint_slots=8)
        wet = c["KGRPNT"].ravel() - 1
        roi = [int(y * c["MXC"] + x) for y in range(1, c["MYC"] - 1) for x in range(1, c["MXC"] - 1)
               if wet[y * c["MXC"] + x] > 0]
        cfg["roi_nodes"] = roi
        p = primal(c, ["depth"])
        w = dict(HS=np.ones((1, len(roi)), np.float64), TM01=np.ones((1, len(roi)), np.float64),
                 AC2=np.zeros((1, *c["AC2"].shape), np.float32))
        cpu = run(None, cfg, p, w, repeats=1)
        cuda = run(gpu, cfg, p, w, repeats=2)
        same(cpu[0], cuda[0], f"{deck} K={K} CPU/CUDA")
        oracle_compared = oracle(ref_deck, cuda[0], c)
        cpu_gpu_compared = int(cuda[0]["AC2"][0, 1:].size)
        a = cpu[1]["depth"].ravel()
        b = cuda[1]["depth"].ravel()
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        rel = float(np.linalg.norm(a - b) / na)
        cos = float(np.dot(a, b) / (na * nb))
        rec = cuda[2]
        require(na > 0 and np.isfinite(b).all() and rel <= 1e-6 and cos >= 0.999999,
                f"{deck} K={K} depth parity l2={rel} cos={cos}")
        require(rec.status == 0 and rec.n_replay_mismatches == 0 and rec.n_delta_nonfinite == 0
                and 0 < rec.g4_action_weighted_ratio <= 100.0, f"{deck} K={K} receipt {vars(rec)}")
        key = f"{deck}_K{K}"
        rows[key] = dict(deck=deck, K=K, oracle_deck=ref_deck,
                         oracle_compared=oracle_compared, cpu_gpu_compared=cpu_gpu_compared,
                         depth_l2=rel, depth_cos=cos,
                         g4=rec.g4_action_weighted_ratio, max_delta_ratio=rec.max_delta_diag_ratio)
        print("thresh_r", key, f"oracle={ref_deck}:{oracle_compared}",
              f"l2={rel:.3e}", f"g4={rec.g4_action_weighted_ratio:.3f}", flush=True)
    return rows


def reuse(gpu):
    """Adversarial Target 2A tests: persistent cache reuse, parameter mutation, multi-lease & errors."""
    def fresh(cfg, p, w, retain=True):
        with AdjointEngine(backend="cuda", **cfg) as eng:
            io = dict(stream=gpu.stream.value)
            outs = gpu.put({k: np.zeros(v.shape, np.float32) for k, v in w.items()})
            y, lease, rf = eng.forward(gpu.put(p), outputs=outs, retain_lease=retain, **io)
            yv = get(y)
            if not retain:
                return yv, None, rf
            with lease:
                dst = gpu.put({k: np.full(v.shape, 37.0, np.float64) for k, v in p.items()})
                g, rb = eng.backward(lease, gpu.put(w), grads=dst, release_lease=False, **io)
                return yv, get(g), rb

    def call_on(eng, p, w, retain=True, release=True, obs_keys=None):
        io = dict(stream=gpu.stream.value)
        wk = w if obs_keys is None else {k: w[k] for k in obs_keys}
        outs = gpu.put({k: np.zeros(v.shape, np.float32) for k, v in wk.items()})
        fwd_kw = dict(outputs=outs, retain_lease=retain,
                      batch_size=next(iter(wk.values())).shape[0], **io)
        if obs_keys is not None:
            fwd_kw["observables"] = obs_keys
        y, lease, rf = eng.forward(gpu.put(p), **fwd_kw)
        yv = get(y)
        if not retain:
            return yv, None, None, rf
        if not release:
            return yv, lease, None, rf
        with lease:
            dst = gpu.put({k: np.full(v.shape, 37.0, np.float64) for k, v in p.items()})
            g, rb = eng.backward(lease, gpu.put(wk), grads=dst, release_lease=True, **io)
            return yv, None, get(g), rb

    proof = {}
    # 1. Warm untaped -> taped -> untaped -> taped + individual mutation & reversion across all 6 warm families.
    cfg, c, pA, w = inputs("warm", B=1, G=1, max_iterations=2)
    refA_y, refA_g, _ = fresh(cfg, pA, w, True)
    mutations = {}
    for k in WARM:
        pm = {kk: vv.copy() for kk, vv in pA.items()}
        if k == "depth":
            pm[k][:, 1:] += np.float32(0.0625)
        elif k == "wlev":
            pm[k] += np.float32(0.0625)
        elif k == "cf":
            pm[k] *= np.float32(1.125)
        elif k == "psurf":
            pm[k] = np.array([[1.08, 0.76]], np.float32)
        elif k == "bc_spec":
            pm[k] *= np.float32(1.075)
        elif k == "initial_ac2":
            pm[k][:, 1:] *= np.float32(1.1)
        mutations[k] = (pm, *fresh(cfg, pm, w, True)[:2])
        require(not np.array_equal(mutations[k][1]["HS"], refA_y["HS"]), f"mutation {k} ineffective")

    with AdjointEngine(backend="cuda", **cfg) as eng:
        # Untaped A -> Taped A -> Untaped B -> Taped B -> Untaped A -> Taped A
        y, _, _, _ = call_on(eng, pA, w, retain=False)
        same(y, refA_y, "warm untaped A #1")
        y, _, g, _ = call_on(eng, pA, w, retain=True)
        same(y, refA_y, "warm taped A #1"); same(g, refA_g, "warm grad A #1")
        for k, (pm, my, mg) in mutations.items():
            y, _, _, _ = call_on(eng, pm, w, retain=False)
            same(y, my, f"warm untaped mut {k}")
            y, _, g, _ = call_on(eng, pm, w, retain=True)
            same(y, my, f"warm taped mut {k}"); same(g, mg, f"warm grad mut {k}")
            y, _, _, _ = call_on(eng, pA, w, retain=False)
            same(y, refA_y, f"warm untaped revert {k}")
            y, _, g, _ = call_on(eng, pA, w, retain=True)
            same(y, refA_y, f"warm taped revert {k}"); same(g, refA_g, f"warm grad revert {k}")
        # 2. Concurrent multi-lease isolation: hold lease_A and lease_B simultaneously, backward B then A.
        pm_dep, dep_y, dep_g = mutations["depth"]
        yA, leaseA, _, _ = call_on(eng, pA, w, retain=True, release=False)
        yB, leaseB, _, _ = call_on(eng, pm_dep, w, retain=True, release=False)
        same(yA, refA_y, "multi-lease A fwd"); same(yB, dep_y, "multi-lease B fwd")
        require(eng.live_lease_count == 2, "expected 2 live leases")
        io = dict(stream=gpu.stream.value)
        dstB = gpu.put({k: np.full(v.shape, 91.0, np.float64) for k, v in pm_dep.items()})
        gB, _ = eng.backward(leaseB, gpu.put(w), grads=dstB, release_lease=True, **io)
        same(get(gB), dep_g, "multi-lease B grad")
        dstA = gpu.put({k: np.full(v.shape, 91.0, np.float64) for k, v in pA.items()})
        gA, _ = eng.backward(leaseA, gpu.put(w), grads=dstA, release_lease=True, **io)
        same(get(gA), refA_g, "multi-lease A grad")
        require(eng.live_lease_count == 0, "leases not released")
        # 3. Error-path non-recycling & zero-buffer scrub after warm cache.
        y, _, _, _ = call_on(eng, pA, w, retain=False)
        same(y, refA_y, "pre-error untaped A")
        for label, bad_val, code in (("nan_depth", np.float32(np.nan), ac.E_NONFINITE),
                                     ("dry_roi", np.float32(0.01), ac.E_UNSUPPORTED)):
            p_bad = {kk: vv.copy() for kk, vv in pA.items()}
            p_bad["depth"][:, 1:] = bad_val
            outs = gpu.put({k: np.full(v.shape, 13.0, np.float32) for k, v in w.items()})
            try:
                eng.forward(gpu.put(p_bad), outputs=outs, retain_lease=False, **io)
                raise AssertionError("accepted " + label)
            except ac.SwgAdjError as exc:
                require(exc.status == code, f"{label} got {exc.status}")
            for k, arr in get(outs).items():
                require(not np.any(arr), f"{label} output {k} not scrubbed")
            y, _, _, _ = call_on(eng, pA, w, retain=False)
            same(y, refA_y, f"post-{label} untaped A")
            y, _, g, _ = call_on(eng, pA, w, retain=True)
            same(y, refA_y, f"post-{label} taped A"); same(g, refA_g, f"post-{label} grad A")
    proof["warm_all_6_mutations_multilease_errors"] = True

    # 4. Active sub-batch (B=4 -> B=2 -> B=4) and obs_mask switch (HS -> HS|DISSURF|AC2 -> HS) on same engine.
    cfg4, _, p4, w4 = inputs("warm", B=4, G=1, max_iterations=2)
    p4["bc_spec"][1:] *= np.float32(1.04)
    p2 = {k: (v[:2] if len(v) == 4 else v) for k, v in p4.items()}
    w2 = {k: v[:2] for k, v in w4.items()}
    ref4_full_y, ref4_full_g, _ = fresh(cfg4, p4, w4, True)
    ref4_hs_y, ref4_hs_g, _ = fresh(dict(cfg4, observables=["HS"]), p4, {"HS": w4["HS"]}, True)
    ref2_y, ref2_g, _ = fresh(dict(cfg4, batch_size=2), p2, w2, True)
    with AdjointEngine(backend="cuda", **cfg4) as eng:
        y, _, g, _ = call_on(eng, p4, w4, retain=True, obs_keys=["HS"])
        same(y, ref4_hs_y, "obs HS fwd"); same(g, ref4_hs_g, "obs HS grad")
        y, _, g, _ = call_on(eng, p4, w4, retain=True)
        same(y, ref4_full_y, "obs full fwd"); same(g, ref4_full_g, "obs full grad")
        y, _, g, _ = call_on(eng, p2, w2, retain=True)
        same(y, ref2_y, "sub-batch B=2 fwd"); same(g, ref2_g, "sub-batch B=2 grad")
        y, _, g, _ = call_on(eng, p4, w4, retain=True, obs_keys=["HS"])
        same(y, ref4_hs_y, "return B=4 HS fwd"); same(g, ref4_hs_g, "return B=4 HS grad")
    proof["subbatch_and_obsmask_switch"] = True

    # 5. Spatial friction (varfr=1 on madsen) mutation A -> B -> A.
    cfg_m, cm = config("madsen", params=["depth", "cf"], observables=["HS", "TM01"], max_iterations=2, roi_nodes=ROI)
    pmA = primal(cm, ["depth", "cf"])
    pmB = dict(depth=pmA["depth"].copy(), cf=pmA["cf"] * np.float32(1.2))
    pmB["depth"][:, 1:] += np.float32(0.05)
    wm = dict(HS=np.ones((1, len(ROI))), TM01=np.full((1, len(ROI)), 0.5))
    mA_y, mA_g, _ = fresh(cfg_m, pmA, wm, True)
    mB_y, mB_g, _ = fresh(cfg_m, pmB, wm, True)
    with AdjointEngine(backend="cuda", **cfg_m) as eng:
        for tag, pp, ey, eg in (("A1", pmA, mA_y, mA_g), ("B", pmB, mB_y, mB_g), ("A2", pmA, mA_y, mA_g)):
            y, _, _, _ = call_on(eng, pp, wm, retain=False)
            same(y, ey, f"madsen untaped {tag}")
            y, _, g, _ = call_on(eng, pp, wm, retain=True)
            same(y, ey, f"madsen taped {tag}"); same(g, eg, f"madsen grad {tag}")
    proof["varfr_madsen_reuse"] = True

    # 6. Spatial wind (varwi=1 on varwi_westh B=4 G=1 and B=4 G=4) mutation A -> B -> A + signed zero.
    for G in (1, 4):
        cfg_w, cw = config("varwi_westh", batch_size=4, n_groups=G, params=["depth", "wind"],
                           observables=["HS", "TM01"], max_iterations=2, roi_nodes=ROI)
        pwA = primal(cw, ["depth", "wind"], 4, G)
        pwB = dict(depth=pwA["depth"].copy(), wind=pwA["wind"].copy())
        for j in range(4):
            pwB["wind"][j] *= np.float32(1.0 + 0.05 * (j + 1))
        if G > 1:
            for g in range(G):
                pwB["depth"][g, 1:] += np.float32(0.03 * (g + 1))
        else:
            pwB["depth"][0, 1:] += np.float32(0.04)
        pwZ = dict(depth=pwA["depth"].copy(), wind=pwA["wind"].copy())
        pwZ["wind"][0, 0, 0] = np.float32(-0.0)
        ww = dict(HS=np.ones((4, len(ROI))), TM01=np.full((4, len(ROI)), 0.5))
        wA_y, wA_g, _ = fresh(cfg_w, pwA, ww, True)
        wB_y, wB_g, _ = fresh(cfg_w, pwB, ww, True)
        wZ_y, wZ_g, _ = fresh(cfg_w, pwZ, ww, True)
        with AdjointEngine(backend="cuda", **cfg_w) as eng:
            for tag, pp, ey, eg in (("A1", pwA, wA_y, wA_g), ("B", pwB, wB_y, wB_g),
                                    ("neg0", pwZ, wZ_y, wZ_g), ("A2", pwA, wA_y, wA_g)):
                y, _, _, _ = call_on(eng, pp, ww, retain=False)
                same(y, ey, f"varwi G={G} untaped {tag}")
                y, _, g, _ = call_on(eng, pp, ww, retain=True)
                same(y, ey, f"varwi G={G} taped {tag}"); same(g, eg, f"varwi G={G} grad {tag}")
    proof["varwi_batched_reuse_and_signed_zero"] = True

    # 7. A2 regression: untiled grouped scalar friction (IBOT=1, VARFR=0, B=G=2) on cold surf & warm ICOND=4:
    # cold, changed ([cf0, 1.125*cf0]), both-changed, reverted, and non-canonical case_groups=[1, 0],
    # untaped & taped, verified bit-exact against single-case GPU runs AND CPU/CUDA parity.
    for deck in ("surf", "warm"):
        cfg_cf, c_cf = config(deck, batch_size=2, n_groups=2, params=["depth", "cf"],
                              observables=["HS", "TM01"], max_iterations=2, roi_nodes=ROI)
        require(int(c_cf["IBOT"]) == 1 and int(c_cf["VARFR"]) == 0, f"{deck} IBOT=1 VARFR=0")
        p0 = primal(c_cf, ["depth", "cf"], 2, 2)
        cf0 = float(p0["cf"][0])
        w_cf = dict(HS=np.array([[1.0, 1.0, 1.0], [1.5, 1.5, 1.5]]),
                    TM01=np.array([[0.5, 0.5, 0.5], [0.75, 0.75, 0.75]]))
        seq = [
            ("cold", [cf0, cf0], None),
            ("one_changed", [cf0, cf0 * 1.125], None),
            ("both_changed", [cf0 * 0.9, cf0 * 1.125], None),
            ("reverted", [cf0, cf0], None),
            ("mapped_swapped", [cf0, cf0 * 1.125], np.array([1, 0], np.int32)),
        ]
        # Precompute single-case GPU references for each distinct cf scalar
        singles = {}
        cfg_1 = dict(cfg_cf, batch_size=1, n_groups=1)
        for cf_val in {cf0, cf0 * 1.125, cf0 * 0.9}:
            for ci in (0, 1):
                ps = dict(depth=p0["depth"][:1].copy(), cf=np.array([cf_val], np.float32))
                ws = {k: v[ci:ci+1] for k, v in w_cf.items()}
                singles[(cf_val, ci)] = fresh(cfg_1, ps, ws, True)[:2]
        with AdjointEngine(backend="cuda", **cfg_cf) as eng_gpu, \
             AdjointEngine(backend="cpu", **cfg_cf) as eng_cpu:
            io = dict(stream=gpu.stream.value)
            for tag, cfs, cg in seq:
                pc = dict(depth=p0["depth"].copy(), cf=np.array(cfs, np.float32))
                for retain in (False, True):
                    outs = gpu.put({k: np.zeros(v.shape, np.float32) for k, v in w_cf.items()})
                    fkw = dict(outputs=outs, retain_lease=retain, **io)
                    ckw = dict(outputs={k: np.zeros(v.shape, np.float32) for k, v in w_cf.items()}, retain_lease=retain)
                    if cg is not None:
                        fkw["case_groups"] = cg
                        ckw["case_groups"] = cg
                    yg, lg, _ = eng_gpu.forward(gpu.put(pc), **fkw)
                    yc, lc, _ = eng_cpu.forward(pc, **ckw)
                    ygv = get(yg)
                    same(yc, ygv, f"A2 {deck} {tag} retain={retain} CPU/GPU")
                    grp = [0, 1] if cg is None else cg.tolist()
                    for j in (0, 1):
                        ey, _ = singles[(cfs[grp[j]], j)]
                        same(ey, {k: v[j:j+1] for k, v in ygv.items()}, f"A2 {deck} {tag} case {j} fwd")
                    if retain:
                        with lg:
                            dst = gpu.put({k: np.full(v.shape, 23.0, np.float64) for k, v in pc.items()})
                            gg, _ = eng_gpu.backward(lg, gpu.put(w_cf), grads=dst, release_lease=True, **io)
                            ggv = get(gg)
                        with lc:
                            gc, _ = eng_cpu.backward(lc, w_cf, release_lease=True)
                        for k in ("depth", "cf"):
                            na = float(np.linalg.norm(gc[k].ravel()))
                            rel = float(np.linalg.norm(gc[k].ravel() - ggv[k].ravel()) / na)
                            require(rel <= 1e-6, f"A2 {deck} {tag} {k} parity={rel}")
                        for j in (0, 1):
                            _, eg = singles[(cfs[grp[j]], j)]
                            gidx = grp[j]
                            same(eg, {k: v[gidx:gidx+1] for k, v in ggv.items()}, f"A2 {deck} {tag} case {j} grad")
    proof["a2_grouped_ibot1_scalar_cf"] = True

    # 8. N2 regression: untaped tiled execution (LTA B=2 G=2 and psurf B=2 G=2) skips cpu::Model & matches singles.
    for deck, pnames in (("lta", ["depth"]), ("warm", ["depth", "psurf"])):
        cfg_t, c_t = config(deck, batch_size=2, n_groups=2, params=pnames,
                            observables=["HS", "TM01"], max_iterations=2, roi_nodes=ROI)
        pt = primal(c_t, pnames, 2, 2)
        pt["depth"][1, 1:] += np.float32(0.04)
        if "psurf" in pt:
            pt["psurf"][1] = np.array([1.06, 0.75], np.float32)
        wt = dict(HS=np.ones((2, len(ROI))), TM01=np.full((2, len(ROI)), 0.5))
        with AdjointEngine(backend="cuda", **cfg_t) as eng:
            yu, _, _, _ = call_on(eng, pt, wt, retain=False)
            yt, _, gt, _ = call_on(eng, pt, wt, retain=True)
            same(yu, yt, f"N2 tiled {deck} untaped vs taped")
            for j in (0, 1):
                pj = {k: v[j:j+1] for k, v in pt.items()}
                wj = {k: v[j:j+1] for k, v in wt.items()}
                ey, eg, _ = fresh(dict(cfg_t, batch_size=1, n_groups=1), pj, wj, True)
                same(ey, {k: v[j:j+1] for k, v in yu.items()}, f"N2 tiled {deck} case {j} fwd")
                same(eg, {k: v[j:j+1] for k, v in gt.items()}, f"N2 tiled {deck} case {j} grad")
    proof["n2_untaped_tiled"] = True
    print("reuse PASS", proof, flush=True)
    return proof


if __name__ == "__main__":
    gpu = GPU()
    try:
        actions = {"cases": cases, "batch": batch, "conventions": conventions, "spill": spill,
                   "target3": target3, "thresh_r": thresh_r, "reuse": reuse}
        for name in sys.argv[1:]:
            result = batch(gpu, True) if name == "san" else actions[name](gpu)
            if result:
                bind(name, result)
    finally:
        gpu.close()
