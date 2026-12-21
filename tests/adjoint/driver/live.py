"""Real, stream-ordered CUDA tensors. No framework or mocked storage."""
import ctypes as C
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "python"), str(ROOT)]
from capsule import read
from swg_batch import _adj_capi as ac
from swg_batch.adjoint import AdjointEngine
from swg_batch.dlpack import Buffer, from_dlpack, kDLCUDA
from tests.lib import swg_evidence as E

D = Path(os.environ.get("SWG_ADJ_DATA", Path(os.environ["SWG_DATA"])/"diff-v3-polish"))
LIB = Path(os.environ.get("ADJ_LIB", D/"build/dev/libswg_adjoint.so"))


def bind(name, result):
    import subprocess
    sha = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    E.atomic_dump_json(dict(commit=sha,library=E.sha256_file(LIB),data=result),D/"receipts"/(name+".json"))


def require(ok, why):
    if not ok:
        raise AssertionError(why)


class DeviceArray:
    """Versioned DLPack producer. Retains the allocation through Buffer."""
    def __init__(self, value, gpu):
        host = np.ascontiguousarray(value)
        ptr = C.c_void_p()
        gpu.call("cudaMalloc", C.byref(ptr), C.c_size_t(host.nbytes))
        self.gpu = gpu
        self.buf = Buffer(ptr.value, host.shape, host.dtype, kDLCUDA, owner=gpu,
                          release=lambda: gpu.call("cudaFree", ptr))
        self.host = host
        self.upload(host)

    def upload(self, host):
        require(host.shape == self.buf.shape and host.dtype == self.buf.dtype and host.flags.c_contiguous, "upload")
        self.host = host
        self.gpu.call("cudaMemcpyAsync", C.c_void_p(self.buf.ptr), C.c_void_p(host.ctypes.data),
                      C.c_size_t(host.nbytes), 1, self.gpu.stream)

    def __dlpack_device__(self):
        return self.buf.__dlpack_device__()

    def __dlpack__(self, **kw):
        return self.buf.__dlpack__(**kw)

    def get(self):
        view = from_dlpack(self, stream=self.gpu.stream.value)
        require(view.ptr == self.buf.ptr and view.shape == self.buf.shape, "non-aliasing DLPack roundtrip")
        host = np.empty(view.shape, view.dtype)
        self.gpu.call("cudaMemcpyAsync", C.c_void_p(host.ctypes.data), C.c_void_p(view.ptr),
                      C.c_size_t(host.nbytes), 2, self.gpu.stream)
        self.gpu.call("cudaStreamSynchronize", self.gpu.stream)
        return host


class GPU:
    def __init__(self):
        require(os.environ.get("SWG_GPU_LOCK_HELD") == "1", "GPU lock required")
        self.rt = C.CDLL("libcudart.so")
        self.stream = C.c_void_p()
        self.pinned = []
        self.call("cudaStreamCreateWithFlags", C.byref(self.stream), 1)

    def call(self, name, *args):
        rc = getattr(self.rt, name)(*args)
        if rc:
            raise RuntimeError(f"{name} returned {rc}")

    def telemetry(self, n):
        ptr = C.c_void_p()
        self.call("cudaHostAlloc", C.byref(ptr), C.c_size_t(n*4), 0)
        self.pinned.append(ptr)
        a = np.ctypeslib.as_array((C.c_int32*n).from_address(ptr.value))
        a.fill(-77)
        return a

    def close(self):
        self.call("cudaStreamDestroy", self.stream)
        for ptr in self.pinned:
            self.call("cudaFreeHost", ptr)

    def put(self, arrays):
        return {key: DeviceArray(v, self) for key, v in arrays.items()}


def config(deck, **changes):
    path = D/(deck+".0001.swgc")
    c = read(path)
    roi = [int(c["MXC"])*(int(c["MYC"])//2)+int(c["MXC"])*2//3]
    cfg = dict(lib_path=LIB, capsule_path=path, roi_nodes=roi, icond=c['ICOND'],
               mode="dia_implicit" if c["IWIND"] and c["IQUAD"] else "discrete",
               varwi=bool(c['VARWI']), varfr=bool(c['VARFR']), checkpoint_policy="revolve",
               checkpoint_slots=3, k_mode="forced", max_iterations=c["ITERMX"])
    cfg.update(changes)
    return cfg, c


def primal(c, names, B=1, G=1):
    col = c["COMPDA"]
    bc = list(dict.fromkeys(c["BGRIDP"].reshape(-1, 6)[:, 0]-1))
    u, a = np.float32(c["U10"]), float(c["WDIC"])
    import math
    all_values = dict(depth=col[c["JBOTLV"]-1], wlev=np.float32(c["WLEV"]),
                      cf=col[c["JFRC2"]-1] if c["VARFR"] else c["PBOT"][{1: 2, 2: 1, 3: 4}[c["IBOT"]]],
                      psurf=c["PSURF"][:2], bc_spec=c["AC2"][bc], initial_ac2=c["AC2"],
                      wind=col[[c["JWX2"]-1, c["JWY2"]-1]] if c["VARWI"] else
                      u*np.array([math.cos(a), math.sin(a)], np.float32))
    return {k: np.stack([all_values[k]]*(B if k in ("wind", "bc_spec", "initial_ac2") else G)) for k in names}


def get(arrays):
    return {k: x.get() for k, x in arrays.items()}


def same(a, b, label):
    require(a.keys() == b.keys(), label)
    for k in a:
        require(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and
                np.isfinite(a[k]).all() and a[k].tobytes() == b[k].tobytes(), f"{label} {k}")


def run(gpu, cfg, p, weights, repeats=2):
    cuda = gpu is not None
    with AdjointEngine(backend="cuda" if cuda else "cpu", **cfg) as engine:
        plan = engine.plan()
        B = plan.batch_size
        extra = {}
        if cuda:
            extra.update(case_k=gpu.telemetry(B+1), case_status=gpu.telemetry(B+1), stream=gpu.stream.value)
        else:
            extra.update(case_k=np.full(B+1, -77, np.int32), case_status=np.full(B+1, -77, np.int32))
        outs = {k: np.zeros(x.shape, np.float32) for k, x in weights.items()}
        y, lease, r = engine.forward(gpu.put(p) if cuda else p, outputs=gpu.put(outs) if cuda else outs, **extra)
        with lease:
            result = get(y) if cuda else y
            for i in range(repeats):
                dst = {k: np.full(x.shape, 57., np.float64) for k, x in p.items()}
                grad, b = engine.backward(lease, gpu.put(weights) if cuda else weights,
                                          grads=gpu.put(dst) if cuda else dst, **extra)
                actual = get(grad) if cuda else grad
                if i:
                    same(ref, actual, "repeat")
                else:
                    ref = actual
            require(extra["case_status"][-1] == extra["case_k"][-1] == -77, "telemetry overflow")
        return result, ref, b, plan


if __name__ == "__main__":
    gpu = GPU()
    try:
        for deck in sys.argv[1:]:
            cfg, c = config(deck, observables=["HS", "AC2"])
            p = primal(c, ["depth"])
            w = dict(HS=np.ones((1, 1)), AC2=np.zeros((1, *c["AC2"].shape), np.float32))
            y, g, b, plan = run(gpu, cfg, p, w)
            oracle = np.fromfile(D/(deck+".oracle.bin"), "<f4", count=y["AC2"][0, 1:].size)
            require(oracle.tobytes() == y["AC2"][0, 1:].tobytes(), deck+" G1")
            print(deck, y["HS"], b, plan, flush=True)
    finally:
        gpu.close()
