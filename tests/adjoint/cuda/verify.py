"""S2 detached gate. Run CPU preparation first. GPU stages require gpu_run."""
from pathlib import Path
import hashlib
import math
import os
import re
import statistics
import subprocess as sp
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"tests/adjoint/stage_b"))
import fixtures as fx
from swg_evidence import (load_strict, loads_strict, dumps_strict, canonical_json_bytes,
                          exact_equal, sha256_file, is_exact_int)

D = Path(os.environ["SWG_DATA"])/"diff-s2-cuda"
R, LOG, B = D/"receipts", D/"logs", D/"build/release"
fx.LANE, fx.HOST = D/"s1", D/"build/cpuref/host/swangpu"
import gate as s1
SMALL = ("surf", "warm", "westh", "komen", "lta", "collins", "madsen", "collins_const", "madsen_const")
REAL = fx.REAL[:3]
DECKS = SMALL + REAL
MUTANTS = {
    "NO_W_GUARD": ("surf", 1, "guard", "unflagged nonfinite w"),
    "NO_OLD": ("komen", 1, "score", "mixed gradient"),
    "NO_XY": ("surf", 1, "score", "mixed gradient"),
    "NO_BOUNDARY": ("surf", 1, "score", "mixed gradient|inactive gradient|no boundary pull"),
    "BAD_SLOT": ("surf", 1, "score", "invalid replay"),
    "NO_GROUP": ("surf", 4, "score", "group 1 bit diff"),
}
PIN = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
HEAD = sp.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
RESULTS = R/HEAD
RESULTS.mkdir(exist_ok=True, parents=True)
READ_ONLY = False


def check(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, obj):
    tmp = path.with_suffix(".pending")
    tmp.write_text(dumps_strict(obj, indent=2))
    tmp.replace(path)


def mode(deck):
    return "dia_implicit" if deck in ("komen", *REAL[1:]) else "discrete"


def digest(obj):
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def clean():
    check(sp.run(["git", "symbolic-ref", "-q", "HEAD"], cwd=ROOT).returncode == 1, "detach first")
    check(s1.clean_commit() == HEAD and fx.PIN == PIN, "source or oracle drift")


def provenance(deck):
    return s1.check_fixture(deck, HEAD)


def run(label, deck, target, args, *, tool="", failure="", timing=False):
    """Bind the full command, inputs, executable, diagnostics and measured output."""
    path = RESULTS/(label+".json")
    log = LOG/(HEAD[:12]+"."+label)
    exe = B/target
    binding = dict(sha=HEAD, binary=sha256_file(exe), label=label, target=target,
                   args=list(map(str, args)), sanitizer=tool, expected_error=failure)
    if deck:
        binding["input"] = digest(provenance(deck))
        if deck in DECKS and target != "s2_ref":
            binding["reference"] = sha256_file(fx.LANE/(deck+".ref"))
    if path.exists():
        record = load_strict(path)
        seal = record.pop("seal")
        check(exact_equal(binding, record["binding"]) and digest(record) == seal and
              record["log"] == sha256_file(log), "stale or changed "+label)
        if target == "s2_ref":
            check(sha256_file(args[-1]) == record["payload"], "reference payload")
        return record["result"]
    check(not READ_ONLY, "missing "+label)
    cmd = [str(exe), *binding["args"]]
    if tool:
        report = LOG/(HEAD[:12]+"."+label+".report")
        report.unlink(missing_ok=True)
        cmd = ["compute-sanitizer", "--tool", tool, "--error-exitcode", "88",
               "--log-file", str(report), *cmd]
    if target not in ("s2_schedule", "s2_ref"):
        check(os.getenv("SWG_GPU_LOCK_HELD") == "1", "gpu_run required")
    print("start", label, flush=True)
    env = dict(os.environ, SWG_BACKEND="cpu" if target == "s2_ref" else "cuda")
    if timing:
        check(os.sched_getaffinity(0) == {int(x) for x in os.environ["SWG_CPUS_TIMING"].split(",")},
              "wrong timing affinity")
    with log.open("wb") as err:
        proc = sp.run(cmd, stdout=sp.PIPE, stderr=err, timeout=1600, env=env)
        if tool:
            err.write(report.read_bytes())
    stderr = log.read_text()
    if failure:
        check(proc.returncode == 2 and re.search(failure, stderr), label+" escaped or unrelated failure "+stderr[-500:])
        result = dict(exit=proc.returncode, rejection=re.search(failure, stderr).group())
    else:
        check(proc.returncode == 0, label+" "+stderr[-600:])
        result = loads_strict(proc.stdout.decode())
        if target != "s2_schedule":
            check(result["build"] == HEAD[:12], label+" stale build")
        if tool:
            pattern = ("ERROR SUMMARY: 0 errors" if tool == "memcheck"
                       else "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)")
            check(pattern in stderr, label+" sanitizer")
            result["sanitizer"] = pattern
    record = dict(binding=binding, result=result, log=sha256_file(log))
    if target == "s2_ref":
        record["payload"] = sha256_file(args[-1])
    record["seal"] = digest(record)
    write(path, record)
    print("done", label, flush=True)
    return result


def refs():
    schedule = run("schedule", None, "s2_schedule", [])
    check(schedule == {"checked": 480, "K15": 68, "K18": 92}, "schedule")
    out = {}
    for d in DECKS:
        ref = run("ref."+d, d, "s2_ref", [s1.capsule(d), mode(d), 0, 0, fx.LANE/(d+".ref")])
        check(ref["K"] == provenance(d)["K"] and ref["mode"] == mode(d) and
              ref["n_delta_nonfinite"] == 0 and ref["weighted_ratio"] <= 1e6, d+" CPU")
        out[d] = {k: ref[k] for k in ("K", "mode", "shifted", "boundary_edges", "weighted_ratio")}
    return dict(schedule=schedule, cpu=out)


def visit(label, d, tape="full", *, k=None, b=1, g=1, reps=0, perms=0, action="score",
          target="s2_cuda", tool="", failure="", linear=None):
    k = k or provenance(d)["K"]
    linear = linear or mode(d)
    args = [fx.LANE/d, linear, k, b, g, tape, reps, perms, action]
    result = run(label, d, target, args, tool=tool, failure=failure, timing=action == "speed")
    if failure:
        return result
    if action in ("unstable", "singular", "guard", "argmax"):
        field, value = {"guard": ("device_guard", 1), "argmax": ("argmax_refused", 3)}.get(
            action, ("refusal", action))
        check(result[field] == value, label+" refusal")
        return result
    x = result
    check((x["B"], x["G"], x["K"], x["mode"], x["tape"]) == (b, g, k, linear, str(tape)) and
          x["reps"] == reps and x["perms"] == perms and len(x["samples"]) == reps+perms, label+" coverage")
    check(all(is_exact_int(x[j]) and x[j] == 0 for j in
              ("loop_alloc_free", "late", "n_delta_nonfinite", "replay_diffs")) and
          0 < x["arena"] <= x["plan"] and 0 < x["weighted"] <= 1e6 and x["edges"] > 0, label+" safety")
    if b == 4:
        check(x["singles"] == 4, label+" single-case coverage")
    if tape == "spill":
        check(x["pinned"] > 0 and x["spill_bytes"] == 2*x["pinned"], label+" pinned path")
    if not action.startswith("short"):
        check(x["compared"] > 0, label+" oracle")
        if linear == "dia_implicit":
            check(x["shifted"] > 0 and x["max_ratio"] > 0, label+" inactive shift")
        if action != "speed":
            # Family-specific L2 thresholds are enforced in the runner.
            check(x["families"] >= b and 0 <= x["dot"] <= .001 and x["cos"] >= .999
                  and 0 <= x["l2"] <= .003, label+" mixed")
    return x


def correctness(d):
    out = {}
    if d in SMALL:
        local = run("local."+d, d, "s2_local", [s1.capsule(d), mode(d), d])
        check(local["blocks"] and all(z["pairs"] == 8 and z["live"] and 0 <= z["dot"] <= 5e-5
                                      for z in local["blocks"]), d+" local")
        out["local"] = local
    # Compare each case directly to its immutable full-tape result.
    for k in (None, 1, 2):
        prefix = d+".K"+str(k or "stop")
        out[prefix] = visit(prefix, d, k=k, action="short" if k else "score",
                            reps=0 if k else 20, perms=0 if k else 20)
        for t in (3, 8, "spill"):
            label = prefix+"."+str(t)
            out[label] = visit(label, d, t, k=k, action="short_compare" if k else "compare")
    if d in SMALL:
        out["natural"] = visit(d+".natural", d, 8, action="natural")
    if d in REAL or d in ("surf", "warm", "komen", "collins", "madsen"):
        for g in (1, 4):
            label = d+".B4.G"+str(g)
            out[label] = visit(label, d, 8, b=4, g=g, reps=20 if d in SMALL else 0,
                               perms=20 if d in SMALL else 0)
    return out


def controls():
    out = {}
    for d in REAL[1:]+("komen",):
        out[d] = visit("unstable."+d, d, linear="discrete", action="unstable")
    out["singular"] = visit("singular", "wind", k=2, action="singular")
    out["argmax"] = visit("argmax", "surf", action="argmax")
    out["guard"] = visit("guard", "surf", action="guard", target="s2_test")
    for name, (d, b, action, error) in MUTANTS.items():
        out[name] = visit("red."+name, d, 3, b=b, action=action, failure=error, target="s2_"+name)
    return out


def sanitize():
    out = {}
    for d in ("surf", "komen"):
        for tool in ("memcheck", "racecheck"):
            label = tool+"."+d
            out[label] = visit(label, d, 3, tool=tool, action="compare")
    return out


def device():
    """Record an idle sample after acquiring the machine-wide lock."""
    check(os.getenv("SWG_GPU_LOCK_HELD") == "1", "lock required")
    query = "name,uuid,compute_cap,memory.total,memory.used,utilization.gpu,temperature.gpu"
    for _ in range(30):
        row = sp.check_output(["nvidia-smi", "--query-gpu="+query, "--format=csv,noheader,nounits"],
                              text=True, timeout=10).strip()
        record = dict(zip(query.split(","), row.split(", ")))
        if int(record["utilization.gpu"]) == 0:
            check(record["compute_cap"].replace(".", "") == os.environ["SWG_CUDA_ARCH"], "device arch")
            record["apps"] = sp.check_output(["nvidia-smi", "--query-compute-apps=process_name,used_memory",
                                              "--format=csv,noheader"], text=True, timeout=10).strip()
            record["boot"] = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            return record
        time.sleep(1)
    raise RuntimeError("no idle sample")


def speed(d, b):
    label = "G6."+d+".B"+str(b)
    path = RESULTS/(label+".device.json")
    if not READ_ONLY:
        gpu = device()
        if path.exists():
            old = load_strict(path)
            check(old["uuid"] == gpu["uuid"] and old["boot"] == gpu["boot"], "device/session drift")
        else:
            write(path, gpu)
    rows = {"cuda": [], "narrow": []}
    runs = []
    # ABBA, five pairs per block plus a discarded warm-up per executable.
    for i, variant in enumerate(("cuda", "narrow", "cuda")):
        # Keep the two contiguous FP32 blocks in one invocation.
        x = visit(label+"."+str(i), d, 8, b=b, reps=10 if i==1 else 5, action="speed", target="s2_"+variant)
        rows[variant].extend(x["samples"])
        runs.append(x)
    samples = rows["cuda"]
    check(all(len(row) == 3 and all(math.isfinite(x) and x > 0 for x in row)
              for v in rows.values() for row in v), label+" samples")

    def ratios(values):
        return dict(median=statistics.median(values), minimum=min(values), maximum=max(values))

    fwd = ratios([t/u for u, t, _ in samples])
    back = ratios([r/u for u, _, r in samples])
    wide = ratios([x[2]/y[2] for x, y in zip(samples, rows["narrow"])])
    verdict = fwd["median"] <= 1.2 and back["median"] <= 8 and wide["median"] <= 1.25
    out = dict(deck=d, batch=b, gpu=load_strict(path), pairs=len(samples), runs=runs,
               taped_ratio=fwd, backward_ratio=back, mixed_vs_fp32=wide, passed=verdict,
               stretch=back["median"] <= 4.5)
    print(label, fwd["median"], back["median"], wide["median"], verdict, flush=True)
    return out


def identity():
    a, b = [load_strict(R/("seeded_"+x+".json")) for x in ("before", "after")]
    check(a["commit"] == "7eb5cfc2ef14edf15298de91affe94daf84bede4" and
          b["commit"] == "6eb53c845298166031ac026a6e43cca525c902f7", "accessor commits")
    check(a["nvcc"] == b["nvcc"] and a["arch"] == b["arch"] == os.environ["SWG_CUDA_ARCH"], "toolchain")
    check(not sp.check_output(["git", "diff", b["commit"], HEAD, "--", "src/point"]), "forward source changed")
    for lib, n in {"libswgcore.a": 7, "libswg_host.so": 7, "val/libswg_host.so": 10, "libswg_batch.so": 2}.items():
        left, right = a["libs"][lib], b["libs"][lib]
        check(len(left["cubins"]) == n and left["cubins"] == right["cubins"]
              and left["dump_sha256"] == right["dump_sha256"], lib+" cubin mismatch")
        if lib.endswith(".so"):
            check(left["soname"] == right["soname"] and left["exports"] == right["exports"]
                  and left["exports"], lib+" exports")
            if not lib.startswith("val/"):
                check(left["raw_nm_sha256"] == right["raw_nm_sha256"], lib+" raw nm")
    original, edited = [load_strict(R/(x+".native.json")) for x in ("before", "after")]
    check((original["commit"], edited["commit"]) == (a["commit"], b["commit"]) and
          original["hot"] == edited["hot"] == {d: provenance(d)["hot"][0] for d in REAL}, "native G1")
    return dict(before=a, after=b, native_hot=edited["hot"], extracted=26,
                validation_seed="per-TU -frandom-seed only for three validation targets",
                validation_nm="address-independent comparison of exported names, versions and types")


def spill_report():
    out = {}
    for name in ("cuda", "test", "narrow", *MUTANTS):
        target = "s2_"+name
        log = (LOG/(HEAD+"."+target+".ptxas")).read_text()
        rows = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
        entries = [line for line in log.splitlines() if "Compiling entry function" in line and "3adj3gpu" in line]
        check(len(entries) >= 8 and len(rows) >= len(entries) and
              all(a == b == "0" for a, b in rows), "spills "+target)
        out[target] = dict(entries=entries, stores=0, loads=0, sha256=digest(log))
    return out


def summary():
    global READ_ONLY
    READ_ONLY = True
    s1_report = load_strict(s1.SUMMARY)
    check(s1_report["commit"] == HEAD and s1_report["status"] == "PASS", "CPU regression")
    cases = {d: correctness(d) for d in DECKS}
    full = [v for u in cases.values() for v in u.values() if "families" in v and v["families"]]
    blocks = [z for d in SMALL for z in cases[d]["local"]["blocks"]]
    check({x["roi"] for x in blocks} == set(s1.QTY), "ROI coverage")
    timings = [speed(d, b) for d in REAL for b in (1, 8)]
    green = all(t["passed"] for t in timings)
    files = sorted(RESULTS.glob("*.json"))
    flags = (B/"build.ninja").read_text()
    check(all(k in flags for k in (HEAD[:12], "--fmad=false", "-ffp-contract=off", "-warn-spills"))
          and "+dirty" not in flags, "flags")
    data = dict(schema="swg-s2-cuda-1", commit=HEAD, status="PASS" if green else "FAIL",
                measurement="M", build="cuda strict Release", arch=os.environ["SWG_CUDA_ARCH"],
                oracle_sha256=PIN, oracle_sha=PIN[:8], haringvliet01="experimental",
                provenance={d: provenance(d) for d in (*DECKS, "wind")}, forward=identity(),
                s1=dict(status=s1_report["status"], sha256=sha256_file(s1.SUMMARY)),
                reference=refs(), controls=controls(), sanitizers=sanitize(), ptxas=spill_report(),
                G1=dict(bit_diffs=0, replay_diffs=0, compared=sum(x["compared"] for x in full)),
                G2_mixed=dict(local=max(z["dot"] for z in blocks), trajectory=max(x["dot"] for x in full),
                              l2=max(x["l2"] for x in full), cosine=min(x["cos"] for x in full),
                              repeats=20, permutations=20, bit_diffs=0),
                G4=dict(bit_diffs=0, weighted=max(x["weighted"] for x in full), n_delta_nonfinite=0,
                        policies=["full", 3, 8, "spill"], cases=cases),
                G6=timings, records={p.name: sha256_file(p) for p in files})
    clean()
    write(R/"s2_cuda_summary.json", data)
    check(green, "G6 threshold")


def main():
    clean()
    command, *args = sys.argv[1:]
    if command == "s1":
        (fx.LANE/"logs").mkdir(parents=True, exist_ok=True)
        s1.R.mkdir(exist_ok=True)
        sys.argv[1:] = args
        s1.main()
    elif command == "refs":
        refs()
    elif command == "cases":
        for d in args or DECKS:
            check(d in DECKS, d)
            correctness(d)
    elif command == "controls":
        controls()
    elif command == "sanitize":
        sanitize()
    elif command == "speed":
        check(args[0] in REAL and args[1] in ("1", "8"), "deck B")
        speed(args[0], int(args[1]))
    elif command == "summary":
        summary()
    else:
        raise ValueError(command)


if __name__ == "__main__":
    main()
