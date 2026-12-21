"""Measure the actual DSO calls and the complete Python calls on the same solves.

Only caller tensor allocation and upload, handle setup, and validation downloads
are outside the sample. Each forward rebuilds the epoch. Backward consumes and
releases the lease. Include swg_adj_wait at both C completion boundaries.
"""
from statistics import median
import time

import numpy as np
from live import AdjointEngine, GPU, config, primal, require


def stats(series):
    return dict(median=float(median(series)), minimum=float(min(series)), maximum=float(max(series)))


def score(samples):
    a = np.asarray(samples)
    require(a.shape==(10,3) and np.isfinite(a).all() and (a>0).all(), "ten timing pairs")
    return dict(samples_ms=samples, untaped_ms=stats(a[:,0]), taped_ms=stats(a[:,1]),
                backward_ms=stats(a[:,2]), taped=stats(a[:,1]/a[:,0]), reverse=stats(a[:,2]/a[:,0]))


class TimedLibrary:
    """Only intercept this handle's calls, without changing the ctypes signatures."""
    def __init__(self, library):
        self.library = library
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.library, name)

    def call(self, fn, *args):
        start = time.perf_counter_ns()
        rc = fn(*args)
        elapsed = time.perf_counter_ns()-start
        self.calls.append((fn.__name__, elapsed))
        return rc

    def swg_adj_forward(self, *args):
        return self.call(self.library.swg_adj_forward,*args)

    def swg_adj_backward(self, *args):
        return self.call(self.library.swg_adj_backward,*args)

    def swg_adj_wait(self, *args):
        return self.call(self.library.swg_adj_wait,*args)

    def measure(self, name, fn, *args, **kwargs):
        self.calls.clear()
        start = time.perf_counter_ns()
        result = fn(*args, **kwargs)
        elapsed = time.perf_counter_ns()-start
        require([k for k,_ in self.calls]==["swg_adj_"+name,"swg_adj_wait"], "unexpected C call sequence")
        return result, sum(v for _,v in self.calls)/1.e6, elapsed/1.e6


def entry(deck, mode, k, batch):
    gpu = GPU()
    try:
        # Match Probe(f,1) and the per-case weights in cuda/runner.cpp.
        cfg,c = config(deck,mode=mode,batch_size=batch,n_groups=1,max_iterations=k,
                       params=["depth"],observables=["HS"],checkpoint_slots=8)
        wet = c["KGRPNT"].ravel()-1
        depth = c["COMPDA"][c["JDP2"]-1]
        roi = np.flatnonzero((wet>0)&(depth[wet]>.26)).tolist()
        require(roi,"empty HS probe")
        cfg["roi_nodes"] = roi
        p = primal(c,["depth"])
        params = gpu.put(p)
        outputs = gpu.put(dict(HS=np.zeros((batch,len(roi)),np.float32)))
        seeds = gpu.put(dict(HS=np.stack([np.full(len(roi),2.**(i%4)) for i in range(batch)])))
        grads = gpu.put(dict(depth=np.zeros(p["depth"].shape,np.float64)))
        io = dict(stream=gpu.stream.value,case_k=gpu.telemetry(batch),case_status=gpu.telemetry(batch))
        startup = time.perf_counter()
        with AdjointEngine(backend="cuda",**cfg) as engine:
            plan = engine.plan()
            handle_ms = 1000*(time.perf_counter()-startup)
            require(plan.device_bytes>0 and plan.checkpoint_slots==8 and plan.batch_size==batch,"plan")
            lib = engine._lib = TimedLibrary(engine._lib)

            def pair(ab):
                def forward(retain):
                    (_,lease,r),ct,py = lib.measure("forward",engine.forward,params,outputs=outputs,
                                                     retain_lease=retain,**io)
                    require(r.k_executed==k and (lease is not None)==retain, "forward")
                    return lease,(ct,py)

                if ab:
                    _,a = forward(False)
                lease,b = forward(True)
                (_,r),ct,py = lib.measure("backward",engine.backward,lease,seeds,grads=grads,
                                          release_lease=True,**io)
                require(not engine.live_lease_count and r.k_executed==k and r.n_replay_mismatches==0
                        and r.n_delta_nonfinite==0 and not r.g4_terminal_zero
                        and 0<r.g4_action_weighted_ratio<=1.e6, "reverse")
                if not ab:
                    _,a = forward(False)
                return [list(row) for row in zip(a,b,(ct,py))],vars(r)

            warmup,receipt = pair(True)
            initial = grads["depth"].get()
            require(np.isfinite(initial).all() and np.any(initial), "inactive VJP")
            samples = [pair(i%2==0)[0] for i in range(10)]
            require(initial.tobytes()==grads["depth"].get().tobytes(),"VJP changed")
            return dict(c_api=score([p[0] for p in samples]),python=score([p[1] for p in samples]),
                        warmup_ms=warmup,handle_ms=handle_ms,receipt=receipt,plan=vars(plan),roi=len(roi))
    finally:
        gpu.close()
