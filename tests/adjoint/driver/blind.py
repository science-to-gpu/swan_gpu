"""Run the pinned G5 protocol with the live CUDA solver. Separate process for unsealing."""
from pathlib import Path
import shutil
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live import AdjointEngine, ROOT, D, LIB, GPU, DeviceArray, E, read, require

sys.path[:0] = [str(D/"protocol/tests/adjoint/g5_lite"), str(ROOT/"tests/batch"), str(ROOT/"tools/swgio")]
import run_inversion as inv
C = inv.C
SOURCE = D/"g5-seal"
C.BUILD = D/"build/cpu"
C.HOST_BIN = C.BUILD/"host/swangpu"
C.EVAL_BIN = C.BUILD/"g5_eval"
C.ROOT = ROOT
C.DATA = WORK = D/"g5"
METAS = {}


class Client:
    """One epoch per wave state, retaining each capsule's own SPPARM and JHSIBC."""
    def __init__(self, mode, K, threads, roi, obs, paths, wd, cpu_pin=None):
        self.gpu = GPU()
        self.io = dict(stream=self.gpu.stream.value)
        self.roi = roi
        self.obs = obs.reshape(len(paths), -1)
        self.handles = []
        self.weights = C.energy_weights(METAS[paths[0]])
        c = read(Path(paths[0]))
        self.x = DeviceArray(np.zeros((1, *c['AC2'].shape), np.float32), self.gpu)
        self.seed = DeviceArray(np.zeros_like(self.x.host), self.gpu)
        self.grad = DeviceArray(np.zeros((1, c['AC2'].shape[0]), np.float64), self.gpu)
        self.dep = DeviceArray(np.zeros_like(self.grad.host, np.float32), self.gpu)
        for path in paths:
            self.handles.append(AdjointEngine(
                backend="cuda", mode=mode, capsule_path=path, lib_path=LIB, k_mode="forced",
                max_iterations=K, params=["depth"], observables=["AC2"],
                checkpoint_policy="full_tape",
                roi_nodes=[int(np.flatnonzero(c['KGRPNT']==roi[0]+1)[0])]))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for engine in self.handles:
            engine.close()
        self.gpu.close()

    def evaluate(self, dep, reverse):
        self.dep.upload(np.asarray(dep, np.float32)[None, :])
        g = np.zeros_like(dep, np.float64)
        ratio = shift = ss = 0.
        guards = nonfinite = 0
        for engine, target in zip(self.handles, self.obs):
            _, lease, _ = engine.forward(dict(depth=self.dep), outputs=dict(AC2=self.x),
                                         retain_lease=reverse, **self.io)
            # Pinned G5 energy.h quadrature in FP64 on the actual strict GPU spectrum.
            x = self.x.get()[0, self.roi]
            require(np.isfinite(x).all() and (x >= 0).all(), "invalid action")
            h = 4*np.sqrt(np.sum(x.sum(axis=2, dtype=np.float64)*self.weights, axis=1))
            require((h > 0).all(), "zero energy")
            residual = h-target
            ss += float(residual@residual)
            if reverse:
                with lease:
                    fac = (residual/self.obs.size)*(8/h)
                    s = self.seed.host
                    s[0, self.roi] = (fac[:, None]*self.weights)[:, :, None]
                    self.seed.upload(s)
                    _, receipt = engine.backward(lease, dict(AC2=self.seed), grads=dict(depth=self.grad), **self.io)
                    g += self.grad.get()[0]
                    ratio = max(ratio, receipt.g4_action_weighted_ratio)
                    shift = max(shift, receipt.max_delta_diag_ratio)
                    nonfinite += receipt.n_delta_nonfinite
                    guards += receipt.n_pivot_guards + receipt.n_singularity_guards + receipt.n_madsen_limits
        return dict(loss=.5*ss/self.obs.size, hs_rmse=float(np.sqrt(ss/self.obs.size)),
                    g4_ratio=ratio, max_shift_ratio=shift, guards=guards, n_delta_nonfinite=nonfinite), g

    def fwd(self, dep):
        return self.evaluate(dep, False)[0]

    def val_grad(self, dep, check_ops_replay=False):
        return self.evaluate(dep, True)


def fit(deck, start_name):
    # A single start fits within the shared GPU lock window, including the FD baseline.
    blind, proj, sha, raw = inv.validate_and_load_blind_inputs(
        WORK/"blind_inputs.json", WORK/"receipts/sealed_targets.sha256", WORK/"receipts/blind_projection.sha256")
    cfg = blind['decks'][deck]
    prob = inv.BlindProblem(deck, cfg)
    z = cfg['starts'][start_name]['z']
    now = time.perf_counter()
    args = dict(cpu_pin=None, n_threads=1, work_root=WORK)
    row = dict(commit=C.git_head_clean()[0], library=E.sha256_file(LIB), blind=raw,
               projection=sha, deck=deck, start=start_name)
    if start_name == C.START_NAMES[0]:
        row["negative_control"] = inv.run_wrong_sign_control(prob, z, **args)
        require(row["negative_control"]["passed"], "wrong-sign control")
    a = row["adjoint"] = inv.run_adjoint_lbfgs(prob,z,start_name,**args)
    row["fd_baseline"] = inv.run_fd_baseline(prob,z,start_name,a["fwd_evals"],a["wall_s"],**args)
    row["wall_s"] = time.perf_counter()-now
    E.atomic_dump_json(row, WORK/f"{deck}.{start_name}.json")


def assemble():
    blind, proj, sha, raw = inv.validate_and_load_blind_inputs(
        WORK/"blind_inputs.json", WORK/"receipts/sealed_targets.sha256", WORK/"receipts/blind_projection.sha256")
    commit, dirty = C.git_head_clean()
    require(not dirty, "dirty checkout")
    total = 0.
    decks = {}
    bindings = {}
    for d in C.DECKS:
        entry = decks[d] = dict(adjoint={},fd_baseline={})
        bindings[d] = {k:proj["decks"][d][k] for k in (
            "mode","k_forced_opt","meta_sha256","fit_capsules_sha256","starts")}
        for st in C.START_NAMES:
            row = E.load_strict(WORK/f"{d}.{st}.json")
            require((row["commit"], row["library"], row["blind"], row["projection"],row["deck"],row["start"])
                    == (commit,E.sha256_file(LIB),raw,sha,d,st), "mixed blind evidence")
            for key in ["adjoint","fd_baseline"]:
                entry[key][st] = row[key]
            if st == C.START_NAMES[0]:
                entry["negative_control"] = row["negative_control"]
            total += row["wall_s"]
    E.atomic_dump_json(dict(schema="swg.g5_lite.finalists.v1",sealed_targets_sha256=blind["sealed_targets_sha256"],
                            blind_inputs_sha256=raw,blind_projection_sha256=sha,oracle_sha256=blind["oracle_sha256"],
                            inputs_binding=bindings,decks=decks,total_inversion_wall_s=total),WORK/"finalists.json")
    E.atomic_dump_json(dict(library=E.sha256_file(LIB),elapsed_s=total,
                            finalists=E.sha256_file(WORK/"finalists.json")), WORK/"gpu.json")


def main(action):
    if action == "seal":
        import seal_targets
        C.DATA = SOURCE
        seal_targets.seal_all()
    elif action == "cold":
        assemble()
        import verify_cold
        require((WORK/"finalists.json").is_file(), "missing blind run")
        shutil.copyfile(SOURCE/"receipts/sealed_targets.json", WORK/"receipts/sealed_targets.json")
        verify_cold.verify_all()
    else:
        (WORK/"receipts").mkdir(exist_ok=True, parents=True)
        for name in ("blind_inputs.json", "receipts/blind_projection.sha256", "receipts/sealed_targets.sha256"):
            shutil.copyfile(SOURCE/name, WORK/name)
        blind = E.load_strict(WORK/"blind_inputs.json")
        for d, e in blind["decks"].items():
            METAS[e["fit_capsules"]["fit_0"]] = E.load_strict(e["meta_path"])
            if action == "probe":
                p = inv.BlindProblem(d, e)
                t = time.perf_counter()
                with Client(p.mode, p.k_iters, 1, p.obs_pts, p.obs_flat, p.fit_caps, WORK) as cli:
                    print(d, cli.val_grad(p.dep_base)[0], time.perf_counter()-t, flush=True)
        if action == "fit":
            require(not (WORK/"receipts/sealed_targets.json").exists(), "sealed material in blind work area")
            C.G5EvalClient = Client
            fit(*sys.argv[2:])


if __name__ == "__main__":
    main(sys.argv[1])
