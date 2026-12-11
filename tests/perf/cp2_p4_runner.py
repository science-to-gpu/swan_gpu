#!/usr/bin/env python3
"""Built-in RTX 5090 Checkpoint-2 Stage P4 (lane m2-cp2-p4-wire): full-physics (M1-POS) inverse throughput and bitwise
parity of the Tenerife profiles FIX-WD-5 (B = 64) and TNF-MART-5 (B = 100) on the merged validation engine
FullPhysEngine (tests/batch/batch_fp_tool, src/batch/batch_fullphys.{h,cpp}), against pinned serial SWAN 41.51.

  cp2_p4_runner.py stage <kit_dir> --swangpu <host/swangpu> [--replay <swg-replay>] [--profiles FIX-WD-5,TNF-MART-5]
      CPU only (scripts/cp2_stage_kit.sh): for every profile two decks of tests/batch/gate_m2fp.py (the merged
      m2-inverse-fullphys oracle decks, bit-identical generator): base (fix_v0 / mart_v0) and variant b (fix_v2 drying /
      mart_v1 rewetting). Each runs (1) the pinned serial oracle (oracle/build/serial/swan.exe == the manifest pin; hotfile
      + PRINT + BLOCK .mat) and (2) the hosted front end (SWG_BACKEND=cpu SWG_FALLBACK=none SWG_CAPSULE=..., the gate's
      capsule recipe) -> dispatch-entry capsule, swg-replay --verify. Kept: inverse_profiles/<profile>/{capsule.swgc,
      capsule_b.swgc, serial_ref.json}; hotfile / .mat / PRINT / run directories are deleted after their digests.
  cp2_p4_runner.py run --profile <p> --batch <B> --kit <kit_dir> --tool <batch_fp_tool[_val]> --json <out> --work <dir>
                       [--tool-kind release|val] [--release-tool <batch_fp_tool>] [--host-ram-cap <bytes>] [--executor levels]
      GPU (scripts/cp2_sm120.sh stage_P4, inside the machine GPU lock).
      --tool-kind val (lane m2-cp2-sm120-fixes, E40): the tool is the validation build batch_fp_tool_val (gate mutant arms
               compiled in, the plan always selects mutant 0; create must report mutants_compiled true) run under
               SWG_ADMIT=implemented (required in the environment) because sm_120 is not a validated arch (E37, R2).
               release (default): the release batch_fp_tool (mutants_compiled false).
      --release-tool T: release-negative probe, one `create` of the base capsule by the release tool T (same environment,
               SWG_ADMIT ignored by release objects) must be REFUSED ("refused: ..." / rc 3); an admission FAILS the run.
      Host-RAM probe: one `create <capsule> cuda <executor> 2 1` reports the engine's exact host_bytes_per_slot and
               host_bytes_fixed (FullPhysEngine, Merge #37: 1 host AC2 per slot); W = (cap - fixed) / per_slot slots per wave.
               A tool without those fields falls back to the old 3 x AC2 estimate (host_bytes_source estimate_3ac2).
      Then one batch_fp_tool process, plan:
        meminfo + vramwatch (device-wide free VRAM sampled every manifest period: peak used = total - min free)
        create <capsule> cuda <executor> W 2 (group 0 = staged base, group 1 = update_bathymetry(capsule_b BOTLEV) passed as
               a CUDA device pointer, timed)
        B distinct variants (group x boundary scale; factor 1.0 = the deck's own boundary), solved in host-RAM waves of
               W slots (the engine keeps host AC2 snapshots per slot) with solve_tiled(vram_cap = headroom x free VRAM)
        anchors: variant 0 (base, 1.0) and variant B/2 (b, 1.0): AC2 (dump, rows 1..MCGRD-1 = hotfile rows) + 11 ROI fields
               (+ defined masks) + wet mask + iteration count + accuracy log == staged pinned-serial digests
        warm continuation: update group 1 -> base BOTLEV (device pointer), INIT WARM of its last-wave slots, tiled solve
        cold finalists: (1) a warm-started slot re-solved COLD alone == the batched cold result of the same case
               (group 0, same factor); (2) a warm-started slot reset to the base boundary, solved COLD == variant 0 (and so
               == serial base)
      -> strict JSON (finite only) with pass, parity, variants_ok, cold_finalist_identical, timings, tiles, VRAM.

Every JSON read / write goes through tests/perf/cp2_score.py (strict: no NaN / Infinity / 1e309 / duplicate keys;
atomic tmp + fsync + rename). The run step never needs numpy; the stage step imports tests/batch/gate_m2fp.py (numpy).
"""
import hashlib
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import cp2_score as S  # noqa: E402  (strict JSON, manifest, sha256)

REF_SCHEMA = "swg-cp2-p4-ref/1"
RESULT_SCHEMA = "swg-cp2-p4-result/1"
SOURCE = "cp2_p4_runner"
# QNAMES order of tests/batch/gate_m2.py / SwgRoiQty (src/roi/roi_capi.h) and the extractor's OVEXCV per quantity
QNAMES = ["Hsig", "Tm01", "RTpeak", "TPsmoo", "Dir", "Dspr", "Qb", "Ssurf", "Ubot", "PkDir", "Depth", "Urms"]
OVEXCV_F = [-9.0, -9.0, -9.0, -9.0, -999.0, -9.0, -1.0, -9.0, -10.0, -999.0, -99.0, -9.0]
SENTINEL = 0x7F800001   # SWRMAT NANVAL in SWAN's BLOCK .mat (swanout2.ftn:2909, 3027-3032)


def die(msg):
    print("[cp2-p4] FAIL: " + msg, file=sys.stderr, flush=True)
    sys.exit(1)


def p4cfg(m):
    return S.stage_of(m, "P4")["builtin"]


def f32bits(x):
    import struct
    return struct.unpack("<I", struct.pack("<f", x))[0]


OVEXCV = [f32bits(x) for x in OVEXCV_F]


# ---------------------------------------------------------------------------------------------------- canonical digests
def field_digest(vals_le_u32, defined_u8):
    """one ROI field: little-endian u32 values (SWAN's undefined value mapped to the extractor's OVEXCV) + defined mask
    (1 byte per node). Equal digests <=> the gate's roi_words rule: undefined <-> OVEXCV, defined <-> identical bits that
    are not OVEXCV (tests/batch/gate_m2fp.py)."""
    h = hashlib.sha256(b"swg-cp2-p4-field/1\0")
    h.update(vals_le_u32)
    h.update(defined_u8)
    return h.hexdigest()


def roi_digest(field_digests):
    """ordered {name: digest} -> one digest of the whole ROI"""
    return hashlib.sha256(";".join("%s=%s" % kv for kv in field_digests).encode()).hexdigest()


def gpu_roi_digests(path, nodes, fields):
    """batch_fp_tool `roi` file [nodes][12] f32 + <path>.wet u8 -> ({field: digest}, roi digest, wet digest, nwet)"""
    import array
    with open(path, "rb") as f:
        raw = f.read()
    with open(path + ".wet", "rb") as f:
        wet = f.read()
    if len(raw) != nodes * 12 * 4 or len(wet) != nodes:
        raise ValueError("roi file sizes %d / %d for %d nodes" % (len(raw), len(wet), nodes))
    a = array.array("I")
    a.frombytes(raw)
    if sys.byteorder != "little":
        a.byteswap()
    out = []
    for nm in fields:
        q = QNAMES.index(nm)
        col = a[q::12]
        ov = OVEXCV[q]
        defined = bytes(0 if v == ov else 1 for v in col)
        c = array.array("I", col)
        if sys.byteorder != "little":
            c.byteswap()
        out.append((nm, field_digest(c.tobytes(), defined)))
    wet01 = bytes(1 if b else 0 for b in wet)
    return dict(out), roi_digest(out), hashlib.sha256(wet01).hexdigest(), sum(wet01)


def gpu_ac2_digest(path, nbins):
    """batch_fp_tool `dump` file [MCGRD][nbins] f32 -> sha256 of rows 1..MCGRD-1 (row 0 = SWAN's dummy point k = 1; the
    hotfile holds exactly the other rows when KGRPNT has no land point, checked at staging), words"""
    st = os.path.getsize(path)
    row = nbins * 4
    if st % row or st // row < 2:
        raise ValueError("dump size %d not a multiple of %d" % (st, row))
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(row)
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest(), (st - row) // 4


def f2(x):
    return "%.2f" % x if type(x) in (int, float) else "BAD:%r" % (x,)


# ---------------------------------------------------------------------------------------------------- stage (CPU, dev-host)
def stage_profile_job(args):
    """one (profile, which) job: serial oracle run + capsule of one deck -> part record (json) in the work dir"""
    kit, prof, which, swangpu, replay = args
    m, _ = S.load_manifest()
    cfg = p4cfg(m)["profiles"][prof]
    case = cfg["base_case"] if which == "base" else cfg["variant_b_case"]
    sys.path.insert(0, os.path.join(ROOT, "tests", "batch"))
    import numpy as np
    import gate_m2fp as G  # the merged oracle deck generator (bit-identical decks)
    pin = m["host"]["serial_pin_exe_sha256"]
    exe = os.path.join(ROOT, "oracle", "build", "serial", "swan.exe")
    if S.sha256_file(exe) != pin:
        die("serial oracle %s is not the pinned build %s" % (exe, pin))
    work = os.path.join(kit, ".p4work")
    od = os.path.join(work, "o_%s_%s" % (prof, which))
    cd = os.path.join(work, "c_%s_%s" % (prof, which))
    for d in (od, cd):
        if os.path.exists(d):
            die("%s exists (interrupted staging?)" % d)
        G.stage(d, case, work)   # fresh directory: deck INPUT + bottom file (no hot start)
    deck_sha, bot_sha = S.sha256_file(os.path.join(od, "INPUT")), S.sha256_file(os.path.join(od, "bot.dat"))
    for f in ("INPUT", "bot.dat"):
        if S.sha256_file(os.path.join(cd, f)) != S.sha256_file(os.path.join(od, f)):
            die("%s: capsule deck differs from the oracle deck (%s)" % (case, f))
    # (1) pinned serial SWAN 41.51
    rc, wall = G.run_exe(exe, od, {}, int(cfg["serial_timeout_s"]))
    if rc != 0 or not os.path.exists(os.path.join(od, "norm_end")):
        die("serial %s rc=%d" % (case, rc))
    pr = G.caseman.parse_print(os.path.join(od, "PRINT"))
    if pr["severe_errors"]:
        die("serial %s: severe errors" % case)
    hot, mat = os.path.join(od, "out.hot"), os.path.join(od, "out.mat")
    h = G.read_hotfile(hot)
    hv, kidx = G.hot_rows(hot)
    mdc, msc = int(h["ac2"].shape[0]), int(h["ac2"].shape[1])
    npts = int(hv.shape[0])
    mcgrd = npts + 1
    if not np.array_equal(kidx, np.arange(1, mcgrd)):
        die("%s: KGRPNT has land points (rows of the hotfile != 1..MCGRD-1): the dump-row digest does not apply" % case)
    ac2 = np.ascontiguousarray(hv, dtype="<u4")
    ac2_sha = hashlib.sha256(ac2.tobytes()).hexdigest()
    mm = G.load_mat5(mat)
    mxc, myc = int(h["mxc"]), int(h["myc"])
    nodes = mxc * myc
    fields = [nm for nm in QNAMES if nm in mm]
    if fields != cfg["roi_fields"]:
        die("%s: BLOCK .mat fields %s != manifest roi_fields %s" % (case, fields, cfg["roi_fields"]))
    fd = []
    for nm in fields:
        q = QNAMES.index(nm)
        e = np.ascontiguousarray(mm[nm].reshape(-1), dtype="<u4")
        if e.size != nodes:
            die("%s: .mat %s has %d values, %d nodes" % (case, nm, e.size, nodes))
        undef = e == SENTINEL
        vals = np.where(undef, np.uint32(OVEXCV[q]), e).astype("<u4")
        fd.append((nm, field_digest(vals.tobytes(), (~undef).astype("u1").tobytes())))
    wet = (mm["Hsig"].reshape(-1) != SENTINEL).astype("u1")
    ref = dict(case=case, deck_sha256=deck_sha, bot_sha256=bot_sha, iterations=int(pr["iterations"]),
               accuracy=[f2(a) for a, _ in pr["accuracy_log"]], hot_sha256=S.sha256_file(hot), mat_sha256=S.sha256_file(mat),
               ac2_sha256=ac2_sha, ac2_words=int(ac2.size), roi_field_sha256=dict(fd), roi_sha256=roi_digest(fd),
               wet_sha256=hashlib.sha256(wet.tobytes()).hexdigest(), nwet=int(wet.sum()), nodes=nodes,
               serial_wall_s=round(wall, 3), mxc=mxc, myc=myc, mcgrd=mcgrd, mdc=mdc, msc=msc)
    del hv, ac2, h
    # (2) dispatch-entry capsule of the SAME deck from the hosted front end (the gate's recipe: cpu backend, no fallback)
    pre = os.path.join(work, "cap_%s_%s" % (prof, which))
    rc2, wall2 = G.run_exe(os.path.abspath(swangpu), cd, dict(SWG_BACKEND="cpu", SWG_CAPSULE=pre, SWG_CAPSULE_MAX="1",
                                                              SWG_FALLBACK="none"), int(cfg["capsule_timeout_s"]))
    cap = pre + ".0001.swgc"
    if not os.path.exists(cap):
        die("capsule %s rc=%d (no capsule)" % (case, rc2))
    if replay:
        v = subprocess.run([replay, "--verify", cap], capture_output=True, text=True)
        if v.returncode != 0:
            die("swg-replay --verify %s: rc %d %s" % (cap, v.returncode, (v.stdout + v.stderr)[-400:]))
        ref["capsule_verified"] = "swg-replay --verify rc 0"
    ref.update(capsule_sha256=S.sha256_file(cap), capsule_bytes=os.path.getsize(cap), capsule_front_end_rc=rc2,
               capsule_wall_s=round(wall2, 3))
    for d in (od, cd):   # exact paths built above: files at depth 1, then the directory
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        os.rmdir(d)
    S.write_atomic(os.path.join(work, "part_%s_%s.json" % (prof, which)), ref)
    return 0


def cmd_stage(a):
    kit = a[0]
    swangpu = S._arg(a, "--swangpu")
    replay = S._arg(a, "--replay")
    profs = (S._arg(a, "--profiles") or "FIX-WD-5,TNF-MART-5").split(",")
    m, _ = S.load_manifest()
    cfg = p4cfg(m)
    for p in profs:
        if p not in cfg["profiles"]:
            die("unknown profile %s" % p)
    if not swangpu or not os.access(swangpu, os.X_OK):
        die("--swangpu <host/swangpu> required (hosted front end for the capsules)")
    work = os.path.join(kit, ".p4work")
    if os.path.exists(work):
        die("%s exists (interrupted staging): inspect and remove it by exact path" % work)
    os.makedirs(work)
    cpus = [c for c in os.environ.get("SWG_CPUS", "0").split(",") if c]
    jobs = [(p, w) for p in profs for w in ("base", "b")]
    jobs.sort(key=lambda j: 0 if j[0] == "TNF-MART-5" else 1)   # longest first
    t0 = time.time()
    procs, todo = [], list(jobs)
    while todo or procs:
        while todo and len(procs) < len(cpus):
            p, w = todo.pop(0)
            used = {c for _, c, _ in procs}
            cpu = next(c for c in cpus if c not in used)
            cmd = ["nice", "-n", "19", "taskset", "-c", cpu, sys.executable, "-I", os.path.abspath(__file__), "_job", kit, p, w,
                   swangpu] + ([replay] if replay else [])
            procs.append((subprocess.Popen(cmd), cpu, (p, w)))
        q, cpu, job = procs.pop(0)
        if q.wait() != 0:
            for r, _, _ in procs:
                r.wait()
            die("staging job %s failed" % (job,))
    for p in profs:
        parts = {w: S.load_strict(os.path.join(work, "part_%s_%s.json" % (p, w))) for w in ("base", "b")}
        pd = os.path.join(kit, "inverse_profiles", p)
        os.makedirs(pd)
        os.rename(os.path.join(work, "cap_%s_base.0001.swgc" % p), os.path.join(pd, "capsule.swgc"))
        os.rename(os.path.join(work, "cap_%s_b.0001.swgc" % p), os.path.join(pd, "capsule_b.swgc"))
        geo = ("mxc", "myc", "mcgrd", "mdc", "msc", "nodes")
        if any(parts["base"][k] != parts["b"][k] for k in geo):
            die("%s: base and variant b grids differ" % p)
        pc = cfg["profiles"][p]
        ref = {"schema": REF_SCHEMA, "profile": p, "physics": "M1-POS", "bnaut": pc["bnaut"],
               "generator": "tests/batch/gate_m2fp.py stage() (merged m2-inverse-fullphys decks)",
               "serial_exe_sha256": m["host"]["serial_pin_exe_sha256"],
               "input_sha256": parts["base"]["capsule_sha256"], "capsule_b_sha256": parts["b"]["capsule_sha256"],
               "roi_fields": pc["roi_fields"], "roi_fields_unverified": pc["roi_fields_unverified"],
               "ac2_rows": "1..MCGRD-1 of the batch_fp_tool dump (= hotfile rows; no land point)",
               "base": parts["base"], "variant_b": parts["b"]}
        for k in geo:
            ref[k] = parts["base"][k]
        ref["nbins"] = ref["mdc"] * ref["msc"]
        S.write_atomic(os.path.join(pd, "serial_ref.json"), ref)
        ok, why = S.p4_profile_check(kit, p, m)
        if not ok:
            die("%s staged but invalid: %s" % (p, why))
        print("[cp2-p4] staged %s: capsule %d B, capsule_b %d B, serial it %d / %d, ac2 %s.., roi %s.." % (
            p, parts["base"]["capsule_bytes"], parts["b"]["capsule_bytes"], parts["base"]["iterations"],
            parts["b"]["iterations"], ref["base"]["ac2_sha256"][:12], ref["base"]["roi_sha256"][:12]), flush=True)
    for p in profs:
        for w in ("base", "b"):
            os.remove(os.path.join(work, "part_%s_%s.json" % (p, w)))
    left = os.listdir(work)
    if left:
        die("%s not empty after staging: %s" % (work, left))
    os.rmdir(work)
    print("[cp2-p4] inverse_profiles staged in %.1f s" % (time.time() - t0), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------- run (GPU)
def factors(n, lo, hi):
    """n distinct boundary scale factors: [1.0] (the deck's own boundary) + n-1 values spread over [lo, hi], none
    equal to 1.0 in float32 (bndscale parses a float)"""
    out = [1.0]
    for j in range(1, n):
        f = round(lo + (hi - lo) * j / n, 6)
        while f32bits(f) == f32bits(1.0) or any(f32bits(f) == f32bits(x) for x in out):
            f = round(f + 0.000123, 6)
        out.append(f)
    return out


def mem_available():
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) * 1024
    except OSError:
        pass
    return 0


def build_plan(work, capsule, capsule_b, B, W, vram_cap, cfg, executor):
    """-> (plan lines, variants [(group, factor)], waves [[(slot, variant)]], meta)"""
    half = (B + 1) // 2
    nb = (half, B - half)                                    # variants per group: group 0 = base, group 1 = b
    fac = factors(max(nb), cfg["bndscale_lo"], cfg["bndscale_hi"])
    variants = [(0, fac[j]) for j in range(nb[0])] + [(1, fac[j]) for j in range(nb[1])]
    Wh = W // 2
    sg = ",".join(str(0 if s < Wh else 1) for s in range(W))
    L = ["meminfo", "vramwatch start %d" % cfg["vramwatch_period_us"],
         "create %s cuda %s %d 2 0.0 0 %s" % (capsule, executor, W, sg),
         "clock", "update 1 %s 0.0 dev" % capsule_b, "clock"]
    # balanced waves: n = the fewest waves that hold every group's variants in W / 2 slots; each group's variants are cut
    # into n chunks whose sizes differ by at most one (the last wave keeps >= 2 group-1 slots for the warm round)
    n = max(-(-nb[0] // Wh), -(-nb[1] // Wh))
    start = (0, nb[0])
    waves = [[] for _ in range(n)]
    for g in (0, 1):
        q, r = divmod(nb[g], n)
        v = start[g]
        for w in range(n):
            for k in range(q + (1 if w < r else 0)):
                waves[w].append((g * Wh + k, v))
                v += 1
    dumps = {}
    for wi, wv in enumerate(waves):
        for s, v in wv:
            f = variants[v][1]
            L.append("bndscale %d %r" % (s, f) if f != 1.0 else "boundary %d none" % s)
        L += ["init %d cold" % s for s, _ in wv]
        L += ["clock", "solvet %s %d" % (",".join(str(s) for s, _ in wv), vram_cap), "clock"]
        L += ["sha %d %d" % (s, cfg["bnaut"]) for s, _ in wv]
        for s, v in wv:
            if v in (0, nb[0]):   # serial anchors: variant 0 (base, 1.0) and the first variant of group 1 (b, 1.0)
                dp = os.path.join(work, "anchor_v%d.ac2" % v)
                rp = os.path.join(work, "anchor_v%d.roi" % v)
                dumps[v] = (dp, rp)
                L += ["dump %d %s" % (s, dp), "clock", "roi %d %s %d 0" % (s, rp, cfg["bnaut"]), "clock"]
    # warm continuation of the last wave's group-1 slots after a device-pointer bathymetry update to the base BOTLEV
    last = waves[-1]
    g1 = [(s, v) for s, v in last if variants[v][0] == 1]
    if len(g1) < 2:
        raise ValueError("the last wave holds %d group-1 slots (need 2 for the warm round + finalists)" % len(g1))
    L += ["clock", "update 1 %s 0.0 dev" % capsule, "clock"]
    L += ["init %d warm" % s for s, _ in g1]
    L += ["clock", "solvet %s %d" % (",".join(str(s) for s, _ in g1), vram_cap), "clock"]
    L += ["sha %d %d" % (s, cfg["bnaut"]) for s, _ in g1]
    # finalist 1: a warm-started slot with a scaled boundary, re-solved COLD alone (same case as group 0 / same factor)
    f1 = next((sv for sv in g1 if variants[sv[1]][1] != 1.0), None)
    if f1 is None:
        raise ValueError("no warm-started slot with a scaled boundary")
    f2_ = next(sv for sv in g1 if sv != f1)
    L += ["init %d cold" % f1[0], "clock", "solve %d" % f1[0], "clock", "sha %d %d" % (f1[0], cfg["bnaut"])]
    # finalist 2: another warm-started slot returned to the deck's own boundary, solved COLD == variant 0 (serial base)
    L += ["boundary %d none" % f2_[0], "init %d cold" % f2_[0], "solve %d" % f2_[0], "sha %d %d" % (f2_[0], cfg["bnaut"])]
    L += ["vramwatch stop", "meminfo"]
    meta = dict(nb=nb, factors=fac, f1=f1, f2=f2_, g1_last=g1, dumps=dumps)
    return L, variants, waves, meta


def cmd_run(a):
    t_start = time.time()
    prof, jp, work, kit, tool = (S._arg(a, k) for k in ("--profile", "--json", "--work", "--kit", "--tool"))
    kind, rel_tool = S._arg(a, "--tool-kind", "release"), S._arg(a, "--release-tool")
    if kind not in ("release", "val"):
        die("--tool-kind release|val")
    try:
        B = int(S._arg(a, "--batch"))
    except (TypeError, ValueError):
        die("--batch <int> required")
    if not all((prof, jp, work, kit, tool)):
        die("run --profile P --batch B --kit KIT --tool batch_fp_tool --json OUT --work DIR")
    if os.path.lexists(jp):
        os.remove(jp)   # never leave a previous attempt's result behind
    m, msha = S.load_manifest()
    cfg = p4cfg(m)
    res = {"schema": RESULT_SCHEMA, "source": SOURCE, "profile": prof, "batch": B, "pass": False, "fails": [],
           "manifest_sha256": msha, "physics": "M1-POS", "fp_profile": "strict", "backend": "cuda", "tool_kind": kind,
           "swg_admit": os.environ.get("SWG_ADMIT")}
    fails = res["fails"]

    def finish():
        res["pass"] = not fails
        res["wall_s"] = round(time.time() - t_start, 3)
        S.write_atomic(jp, res)
        print("[cp2-p4] %s B=%d pass=%s %s" % (prof, B, res["pass"], "; ".join(fails)[:600]), flush=True)
        return 0 if res["pass"] else 1

    if prof not in cfg["profiles"]:
        fails.append("unknown profile")
        return finish()
    pc = dict(cfg["profiles"][prof], vramwatch_period_us=cfg["vramwatch_period_us"], bndscale_lo=cfg["bndscale_lo"],
              bndscale_hi=cfg["bndscale_hi"])
    ok, why = S.p4_profile_check(kit, prof, m)
    if not ok:
        fails.append("kit profile invalid: " + why)
        return finish()
    pd = os.path.join(kit, "inverse_profiles", prof)
    ref = S.load_strict(os.path.join(pd, "serial_ref.json"))
    res.update(input_sha256=S.sha256_file(os.path.join(pd, "capsule.swgc")),
               capsule_b_sha256=S.sha256_file(os.path.join(pd, "capsule_b.swgc")),
               serial_ref_sha256=S.sha256_file(os.path.join(pd, "serial_ref.json")),
               serial_exe_sha256=ref["serial_exe_sha256"], tool_sha256=S.sha256_file(tool), tool_path=os.path.abspath(tool),
               roi_fields=ref["roi_fields"], roi_fields_unverified=ref["roi_fields_unverified"])
    if B < 4:
        fails.append("batch %d < 4" % B)
        return finish()
    # VRAM: free device memory now (the budget source), tile cap = headroom x free
    if os.path.exists(work):
        die("--work %s exists" % work)
    os.makedirs(work)
    q = run_tool(tool, work, ["meminfo"], "probe")
    mi = q[0][0] if q[0] else {}
    if q[1] != 0 or not isinstance(mi, dict) or mi.get("ok") is not True or not S.is_int(mi.get("free_bytes")) or mi["free_bytes"] <= 0:
        fails.append("meminfo probe failed: rc %r %r" % (q[1], mi))
        cleanup(work)
        return finish()
    if not S.is_int(mi.get("total_bytes")) or mi["total_bytes"] < mi["free_bytes"]:   # r1 A1: total >= free > 0, exact ints
        fails.append("meminfo probe total_bytes %r < free_bytes %r (or not an integer)" % (mi.get("total_bytes"), mi["free_bytes"]))
        cleanup(work)
        return finish()
    free0, total = mi["free_bytes"], mi["total_bytes"]
    vram_cap = int(free0 * cfg["vram_headroom"])
    executor = S._arg(a, "--executor", "levels")
    if kind == "val" and os.environ.get("SWG_ADMIT") != "implemented":
        fails.append("--tool-kind val needs SWG_ADMIT=implemented in the environment (got %r)" % os.environ.get("SWG_ADMIT"))
    probe_create = "create %s cuda %s 2 1 0.0 0" % (os.path.join(pd, "capsule.swgc"), executor)
    # release negative (E37 / R2): the release tool must refuse this deck on an unvalidated arch, SWG_ADMIT notwithstanding
    if rel_tool:
        nq = run_tool(rel_tool, work, [probe_create], "release_negative")
        nr = nq[0][0] if nq[0] else {}
        nr = nr if isinstance(nr, dict) else {}
        refused = (nq[1] == 3 and nr.get("op") == "create" and nr.get("ok") is False and isinstance(nr.get("err"), str)
                   and nr["err"].startswith("refused"))
        res["release_negative"] = {"refused": refused, "rc": nq[1], "ok": nr.get("ok"), "err": str(nr.get("err"))[:300],
                                   "tool_sha256": S.sha256_file(rel_tool), "tool_path": os.path.abspath(rel_tool)}
        if nr.get("ok") is True:
            fails.append("release batch_fp_tool ADMITTED the deck on an unvalidated arch (rc %r): R2 / E37 cap broken" % nq[1])
        elif not refused:
            fails.append("release-negative probe inconclusive: rc %r record %r (need rc 3, ok false, err 'refused: ...')" % (nq[1], nr))
    # host RAM per slot: the engine's own exact numbers from a probe create (Merge #37: 1 host AC2 per slot + boundary rows
    # + 4 x MCGRD device columns; fixed = 1 AC2); a tool without them -> the pre-#37 estimate (seed + last + staged = 3 AC2)
    hq = run_tool(tool, work, [probe_create], "hostbytes")
    hr = hq[0][0] if hq[0] else {}
    hr = hr if isinstance(hr, dict) else {}
    if (hq[1] == 0 and hr.get("ok") is True and S.is_int(hr.get("host_bytes_per_slot")) and hr["host_bytes_per_slot"] > 0
            and S.is_int(hr.get("host_bytes_fixed")) and hr["host_bytes_fixed"] >= 0):
        per_slot, fixed, hsrc = hr["host_bytes_per_slot"], hr["host_bytes_fixed"], "tool"
    else:
        per_slot, fixed, hsrc = 3 * ref["mcgrd"] * ref["nbins"] * 4, 0, "estimate_3ac2"
        res["host_bytes_probe"] = {"rc": hq[1], "record": {k: hr.get(k) for k in ("ok", "err", "host_bytes_per_slot", "host_bytes_fixed")}}
    hcap = S._arg(a, "--host-ram-cap")
    host_cap = int(hcap) if hcap else min(cfg["host_ram_cap_default_bytes"], int(mem_available() * cfg["host_ram_fraction"]))
    W = min(B, max(0, host_cap - fixed) // per_slot)
    W -= W % 2
    res.update(free_vram_bytes=free0, total_vram_bytes=total, vram_cap_bytes=vram_cap, vram_headroom=cfg["vram_headroom"],
               host_ram_cap_bytes=host_cap, host_bytes_per_slot_est=per_slot, host_bytes_fixed=fixed, host_bytes_source=hsrc,
               wave_capacity=W, groups=2, executor=executor)
    if fails:
        cleanup(work)
        return finish()
    if W < 4:
        fails.append("host RAM cap %d B holds %d slots of %d B + %d B fixed (need >= 4)" % (host_cap, W, per_slot, fixed))
        cleanup(work)
        return finish()
    try:
        L, variants, waves, meta = build_plan(work, os.path.join(pd, "capsule.swgc"), os.path.join(pd, "capsule_b.swgc"), B, W,
                                              vram_cap, pc, res["executor"])
    except ValueError as e:
        fails.append("plan: %s" % e)
        cleanup(work)
        return finish()
    res["waves"] = len(waves)
    recs, rc, lines_ok = run_tool(tool, work, L, "plan")
    res["tool_rc"] = rc
    res["tool_peak_rss_bytes"] = RSS.get("plan")
    if rc != 0:
        fails.append("batch_fp_tool rc %d" % rc)
    if not lines_ok:
        fails.append("batch_fp_tool output is not one strict JSON object per plan line")
    try:
        evaluate(res, fails, recs, L, variants, waves, meta, ref, B, vram_cap)
    except (KeyError, TypeError, ValueError, IndexError, OSError) as e:   # malformed tool output: a FAIL with its reason
        fails.append("evaluation: %r" % (e,))
    cleanup(work)
    return finish()


RSS = {}


def run_tool(tool, work, lines, tag):
    """-> (records, rc, one-record-per-executable-line)"""
    pp = os.path.join(work, tag + ".plan")
    with open(pp, "w") as f:
        f.write("\n".join(lines) + "\n")
    op = os.path.join(work, tag + ".jsonl")
    with open(op, "w") as out, open(os.path.join(work, tag + ".err"), "w") as err:
        p = subprocess.Popen([tool, pp], stdout=out, stderr=err)
        _, status, ru = os.wait4(p.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        p.returncode = rc
    RSS[tag] = ru.ru_maxrss * 1024   # Linux: KiB
    recs, ok = [], True
    with open(op) as f:
        text = f.read()
    for ln in text.splitlines():
        try:
            r = S.loads_strict(ln)
        except ValueError:
            ok = False
            continue
        if not isinstance(r, dict) or not isinstance(r.get("op"), str):
            ok = False
            continue
        recs.append(r)
    ok = ok and len(recs) == len([x for x in lines if x and not x.startswith("#")])
    return recs, rc, ok


def cleanup(work):
    """the run's own scratch (plan, tool output, anchor dumps): exact files at depth 1, then the directory"""
    if not os.path.isdir(work):
        return
    for f in os.listdir(work):
        p = os.path.join(work, f)
        if os.path.isfile(p) and not os.path.islink(p):
            os.remove(p)
    os.rmdir(work)


def _receipts(r, fails, what):
    """the per-slot receipts of one solve record: a list of objects (anything else is a FAIL, never skipped)"""
    x = r.get("receipts")
    if not isinstance(x, list) or not all(isinstance(y, dict) for y in x):
        fails.append("%s solve receipts %r are not a list of objects" % (what, type(x).__name__))
        return []
    return x


def evaluate(res, fails, recs, L, variants, waves, meta, ref, B, vram_cap):
    """r1 A1: every receipt value that a PASS rests on is checked for exact type AND range (a JSON bool is never an int,
    a missing / null / zero value never passes by being skipped or summed as 0)."""
    I = S.is_int
    if len(recs) != len(L):
        fails.append("%d records for %d plan lines" % (len(recs), len(L)))
        return
    for ln, r in zip(L, recs):
        want = {"solvet": "solve"}.get(ln.split()[0], ln.split()[0])
        if r.get("op") != want:
            fails.append("record op %r for plan line %r" % (r.get("op"), ln))
            return
        if r.get("ok", True) is not True:
            fails.append("%s failed: %s" % (ln[:100], str(r.get("err"))[:200]))
    clocks, solves, updates = [], [], []
    vw_start = vw_stop = None
    for ln, r in zip(L, recs):
        op = ln.split()[0]
        if op == "clock":
            if not S.is_num(r.get("t")):
                fails.append("clock record %r" % (r,))
                return
            clocks.append(r["t"])
        elif op == "vramwatch":
            if ln.split()[1] == "start":
                vw_start = r
            else:
                vw_stop = r
        elif op == "update":
            updates.append(r)
        elif op in ("solve", "solvet"):
            solves.append((ln, r))
        elif op == "create":
            res["create"] = {k: r.get(k) for k in ("mode", "mcgrd", "nbins", "itermx", "mutants_compiled", "host_bytes_per_slot",
                                                   "host_bytes_fixed")}
            want_mut = res.get("tool_kind") == "val"   # the validation build carries the gate mutant arms (plan: mutant 0)
            if r.get("mutants_compiled") is not want_mut:
                fails.append("batch_fp_tool reports mutants_compiled %r (tool kind %r needs %r)" % (
                    r.get("mutants_compiled"), res.get("tool_kind"), want_mut))
            if ln.split()[7] != "0":
                fails.append("plan create selects mutant %r (must be 0)" % ln.split()[7])
            if res.get("host_bytes_source") == "tool" and (r.get("host_bytes_per_slot") != res.get("host_bytes_per_slot_est")
                                                           or r.get("host_bytes_fixed") != res.get("host_bytes_fixed")):
                fails.append("create host_bytes_per_slot/fixed %r/%r != probe %r/%r" % (
                    r.get("host_bytes_per_slot"), r.get("host_bytes_fixed"), res.get("host_bytes_per_slot_est"), res.get("host_bytes_fixed")))
            if not (I(r.get("mcgrd")) and I(r.get("nbins"))) or r["mcgrd"] != ref["mcgrd"] or r["nbins"] != ref["nbins"]:
                fails.append("create mcgrd/nbins %r/%r != staged %d/%d" % (r.get("mcgrd"), r.get("nbins"), ref["mcgrd"], ref["nbins"]))
    # ---- per-variant cold results (one sha per slot per wave, in plan order)
    nw = len(waves)
    sha_seq = [(ln, r) for ln, r in zip(L, recs) if ln.startswith("sha ")]
    k = 0
    var_sha = {}
    for wv in waves:
        for s, v in wv:
            ln, r = sha_seq[k]
            k += 1
            if int(ln.split()[1]) != s:
                fails.append("sha order")
                return
            var_sha[v] = r
    warm_sha = sha_seq[k:k + len(meta["g1_last"])]
    k += len(meta["g1_last"])
    fin1, fin2 = sha_seq[k], sha_seq[k + 1]
    # ---- solves: nw cold tiled waves, 1 warm tiled, 2 cold finalists
    if len(solves) != nw + 3:
        fails.append("%d solve records for %d cold waves + 1 warm + 2 cold finalists" % (len(solves), nw))
        return
    cold = [r for ln, r in solves[:nw]]
    warm = solves[nw][1]
    fsol = [r for ln, r in solves[nw + 1:]]
    for what, r in [("cold", x) for x in cold] + [("warm", warm)] + [("finalist", x) for x in fsol]:
        if not (S.is_num(r.get("seconds")) and r["seconds"] > 0):
            fails.append("%s solve seconds %r (need a finite number > 0)" % (what, r.get("seconds")))
    rcp = {id(r): _receipts(r, fails, what) for what, r in [("cold", x) for x in cold] + [("warm", warm)] + [("finalist", x) for x in fsol]}
    tiles, tile_sizes, arena_max, tile_budget_max, its_cold = 0, [], 0, 0, []
    for r in cold + [warm]:
        if (r.get("tiled") is not True or not I(r.get("tiles")) or r["tiles"] < 1 or not I(r.get("vram_cap")) or r["vram_cap"] != vram_cap
                or not isinstance(r.get("tile_size", []), list)):
            fails.append("tiled solve record %r" % {k_: r.get(k_) for k_ in ("tiled", "tiles", "vram_cap")})
            continue
        tiles += r["tiles"]
        tile_sizes += r.get("tile_size", [])
        if not I(r.get("max_tile_budget")) or r["max_tile_budget"] > vram_cap:
            fails.append("tile budget %r > VRAM cap %d" % (r.get("max_tile_budget"), vram_cap))
        else:
            tile_budget_max = max(tile_budget_max, r["max_tile_budget"])
    for r in cold + [warm] + fsol:
        for x in rcp[id(r)]:
            if not (I(x.get("status")) and x["status"] in (0, 1)):
                fails.append("slot %r status %r (%s)" % (x.get("slot"), x.get("status"), x.get("why")))
            if not (I(x.get("arena_bytes")) and I(x.get("budget_bytes")) and 0 < x["arena_bytes"] <= x["budget_bytes"]):
                fails.append("slot %r arena %r > budget %r" % (x.get("slot"), x.get("arena_bytes"), x.get("budget_bytes")))
            else:
                arena_max = max(arena_max, x["arena_bytes"])
    rc_by_var = {}
    for wv, r in zip(waves, cold):
        rs = {x.get("slot"): x for x in rcp[id(r)]}
        for s, v in wv:
            rc_by_var[v] = rs.get(s, {})
    its_warm = []
    for what, rs_, its in (("cold", [x for r in cold for x in rcp[id(r)]], its_cold), ("warm", rcp[id(warm)], its_warm),
                           ("cold finalist", [x for r in fsol for x in rcp[id(r)]], None)):
        if not rs_:
            fails.append("no %s receipts" % what)
        for x in rs_:
            if not (I(x.get("iterations")) and x["iterations"] >= 1):
                fails.append("%s receipt slot %r iterations %r (need an integer >= 1)" % (what, x.get("slot"), x.get("iterations")))
            elif its is not None:
                its.append(x["iterations"])
    for x in [x for r in cold for x in rcp[id(r)]]:
        if not (I(x.get("icond")) and x["icond"] == 0):
            fails.append("cold receipt slot %r with ICOND %r (need 0)" % (x.get("slot"), x.get("icond")))
    if any(not (I(x.get("icond")) and x["icond"] == 4) for x in rcp[id(warm)]) or not rcp[id(warm)]:
        fails.append("warm receipts are not ICOND 4 (INIT HOTSTART)")
    num = lambda v: v if S.is_num(v) else 0.0
    cold_s = sum(num(r.get("seconds")) for r in cold)
    warm_s = num(warm.get("seconds"))
    res.update(tiles=tiles, tile_sizes=tile_sizes, max_tile_budget_bytes=tile_budget_max, arena_bytes_max=arena_max,
               cold_s=round(cold_s, 3), warm_s=round(warm_s, 3),
               case_it_ms=round(1000.0 * cold_s / max(1, sum(its_cold)), 3),
               warm_case_it_ms=round(1000.0 * warm_s / max(1, sum(its_warm)), 3),
               iterations_cold={"min": min(its_cold), "max": max(its_cold), "sum": sum(its_cold)} if its_cold else None,
               iterations_warm={"min": min(its_warm), "max": max(its_warm), "sum": sum(its_warm)} if its_warm else None,
               case_its=sum(its_cold))
    if any(b < a for a, b in zip(clocks, clocks[1:])):
        fails.append("clock records not monotonic")
    # timings bracketed by `clock` (plan order: create, update, per wave [solve, anchors: roi], warm update, warm solve, fin1)
    c = clocks
    res["update_s"] = round(c[1] - c[0], 3)
    res["update2_s"] = None
    ci = 2
    roi_t = []
    for wv in waves:
        ci += 2   # solve
        for s, v in wv:
            if v in meta["dumps"]:
                roi_t.append(c[ci + 1] - c[ci])
                ci += 2
    res["update2_s"] = round(c[ci + 1] - c[ci], 3)
    ci += 4       # warm update + warm solve
    res["cold_finalist_s"] = round(c[ci + 1] - c[ci], 3)
    res["roi_s"] = round(max(roi_t), 3) if roi_t else None
    # ---- VRAM
    if not (isinstance(vw_stop, dict) and vw_stop.get("ok") is True and I(vw_stop.get("peak_used_bytes")) and vw_stop["peak_used_bytes"] > 0
            and I(vw_stop.get("min_free_bytes")) and vw_stop["min_free_bytes"] >= 0 and I(vw_stop.get("samples")) and vw_stop["samples"] >= 1):
        fails.append("vramwatch %r" % (vw_stop,))
    else:
        res.update(peak_vram_bytes=vw_stop["peak_used_bytes"], vram_min_free_bytes=vw_stop["min_free_bytes"],
                   vram_samples=vw_stop["samples"], vram_watch_period_us=vw_start.get("period_us") if isinstance(vw_start, dict) else None,
                   peak_vram_delta_bytes=res["free_vram_bytes"] - vw_stop["min_free_bytes"])
    # ---- distinct variants
    acs = [var_sha.get(v, {}).get("ac2_sha256") for v in range(B)]
    distinct = {a for a in acs if S.is_hex64(a)}
    res["distinct_ac2"] = len(distinct)
    ok_var = 0
    for v in range(B):
        r, x = var_sha.get(v, {}), rc_by_var.get(v, {})
        if (r.get("ok") is True and S.is_hex64(r.get("ac2_sha256")) and acs.count(r["ac2_sha256"]) == 1 and
                I(x.get("status")) and x["status"] in (0, 1)):
            ok_var += 1
    res["variants_ok"] = ok_var
    if ok_var != B:
        fails.append("variants_ok %d != batch %d (distinct AC2 %d)" % (ok_var, B, len(distinct)))
    # ---- serial parity of the two anchors
    nb0 = meta["nb"][0]
    compared, mism, words, detail = 0, 0, 0, {}
    for v, key in ((0, "base"), (nb0, "variant_b")):
        rf = ref[key]
        dp, rp = meta["dumps"][v]
        d = {}
        x = rc_by_var.get(v, {})
        try:
            a2, nw_ = gpu_ac2_digest(dp, ref["nbins"])
            fdig, rdig, wdig, nwet = gpu_roi_digests(rp, ref["nodes"], ref["roi_fields"])
        except (OSError, ValueError) as e:
            fails.append("anchor %s outputs: %s" % (key, e))
            mism += 1
            continue
        checks = [("ac2", a2 == rf["ac2_sha256"] and nw_ == rf["ac2_words"])]
        checks += [("roi:" + nm, fdig[nm] == rf["roi_field_sha256"][nm]) for nm in ref["roi_fields"]]
        checks += [("wet", wdig == rf["wet_sha256"] and nwet == rf["nwet"]),
                   ("iterations", x.get("iterations") == rf["iterations"] and I(x.get("iterations"))),
                   ("accuracy", [f2(y) for y in x.get("accur", [None])[1:]] == rf["accuracy"])]
        bad = [n for n, okc in checks if not okc]
        compared += len(checks)
        mism += len(bad)
        words += nw_ + ref["nodes"] * len(ref["roi_fields"]) + ref["nodes"]
        d.update(case=rf["case"], compared=len(checks), mismatches=len(bad), failed=bad, iterations=x.get("iterations"),
                 serial_iterations=rf["iterations"], roi_digest_equal=rdig == rf["roi_sha256"], ac2_words=nw_, nwet=nwet)
        detail[key] = d
        if bad:
            fails.append("serial parity %s (%s): %s" % (key, rf["case"], bad))
    res["parity"] = {"unit": "sha256 digest / exact count", "compared": compared, "mismatches": mism, "words_covered": words,
                     "anchors": detail}
    # ---- warm round + cold finalists
    res["warm_ac2_distinct_from_cold"] = all(r.get("ac2_sha256") != var_sha.get(v, {}).get("ac2_sha256")
                                             for (ln, r), (s, v) in zip(warm_sha, meta["g1_last"]))
    f1s, f1v = meta["f1"]
    j = f1v - nb0                                   # same factor index in group 0 (base bathymetry after the update)
    want1 = var_sha.get(j, {})
    got1, got2 = fin1[1], fin2[1]
    h3 = lambda d: all(S.is_hex64(d.get(k)) for k in ("ac2_sha256", "roi_sha256", "wet_sha256"))   # r1 A1: all three digests
    id1 = (got1.get("ok") is True and want1.get("ok") is True and h3(got1) and h3(want1) and
           got1["ac2_sha256"] == want1.get("ac2_sha256") and got1.get("roi_sha256") == want1.get("roi_sha256") and
           got1.get("wet_sha256") == want1.get("wet_sha256"))
    want2 = var_sha.get(0, {})
    id2 = (got2.get("ok") is True and want2.get("ok") is True and h3(got2) and h3(want2) and got2["ac2_sha256"] == want2.get("ac2_sha256") and
           got2.get("roi_sha256") == want2.get("roi_sha256") and got2.get("wet_sha256") == want2.get("wet_sha256"))
    fs = [x for r in fsol for x in rcp[id(r)]]
    res["finalists"] = [
        {"slot": f1s, "warm_variant": f1v, "factor": variants[f1v][1], "equals_variant": j, "identical": id1,
         "iterations": fs[0].get("iterations") if fs else None, "icond": fs[0].get("icond") if fs else None},
        {"slot": meta["f2"][0], "warm_variant": meta["f2"][1], "factor": 1.0, "equals_variant": 0, "identical": id2,
         "equals_serial": "base (via variant 0)", "iterations": fs[1].get("iterations") if len(fs) > 1 else None,
         "icond": fs[1].get("icond") if len(fs) > 1 else None}]
    if any(not (I(x.get("icond")) and x["icond"] == 0) for x in fs) or len(fs) != 2:
        fails.append("cold finalists not ICOND 0")
    res["cold_finalist_identical"] = bool(id1 and id2)
    if not res["cold_finalist_identical"]:
        fails.append("cold finalist not bitwise identical (f1 %s, f2 %s)" % (id1, id2))
    if len(updates) != 2 or any(u.get("device") is not True or u.get("ok") is not True for u in updates):
        fails.append("bathymetry updates %r" % [(u.get("device"), u.get("ok")) for u in updates])


def main(argv):
    if not argv:
        sys.exit(__doc__)
    cmd, a = argv[0], argv[1:]
    if cmd == "stage":
        return cmd_stage(a)
    if cmd == "_job":
        return stage_profile_job((a[0], a[1], a[2], a[3], a[4] if len(a) > 4 else None))
    if cmd == "run":
        return cmd_run(a)
    if cmd == "check":   # check <kit> <profile>: staged profile valid (strict ref, capsule hashes, pin)
        m, _ = S.load_manifest()
        ok, why = S.p4_profile_check(a[0], a[1], m)
        print("[cp2-p4] %s %s: %s" % (a[1], "ok" if ok else "INVALID", why))
        return 0 if ok else 1
    sys.exit(__doc__)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except S.StrictJSONError as e:
        print("[cp2-p4] strict JSON violation: %s" % e, file=sys.stderr)
        sys.exit(1)
