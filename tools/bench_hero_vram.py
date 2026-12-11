#!/usr/bin/env python3
"""Peak VRAM-saturated batch parallelism benchmark [M] (lane v2-release-prep, owner L0378).

Measures how SWAN_GPU throughput scales when one GPU solves B independent copies of a real SWAN deck at once,
B = 1, a calibration B, the VRAM-saturated B (default 88 % of the card), then 2, 4, 8, ... below it (S6: the point the
receipt needs runs first), against the pristine serial SWAN 41.51 oracle.

Evidence chain (every link is checked, nothing is assumed):
  1. serial   pristine serial SWAN 41.51 (`oracle/build/serial/swan.exe`, sha256 == cmake/oracle_pin.txt exe_sha256 or an
              explicit --allow-attested-oracle sha) runs the deck pinned to ONE timing core: wall_s = the CPU reference.
  2. inst     the instrumented oracle writes the all-sweep savepoint; every bit-preserving output is byte-identical
              to the serial run (inst reproduces serial).
  3. capsule  the validation host (`val/host/swangpu`, SWG_BACKEND=cpu) writes the solver capsule of the deck.
  4. lockstep `m1pos_lockstep --backend cuda` compares the GPU state with the serial savepoint after EVERY sweep:
              sweep_ac2_diffs == final_ac2_diffs == final_compda_diffs == 0  ->  reference final-AC2 CRC-32.
  5. batch    `m1pos_bench --batch B` (release strict kernels) solves B copies; every copy must report the reference
              iteration count and the reference final-AC2 CRC-32 (B/B matches, 0 mismatches).
VRAM is sampled from nvidia-smi (process rows of the bench binary + whole-card used) every 50 ms while each batch runs.

Speedups are labelled exactly: `speedup_vs_serial` = serial process wall (1 core) / (GPU solve wall / B), i.e. GPU
solve-only throughput per case vs the complete serial run; the B=1 row is the single-run solve-only number.

Clean immutable snapshot (AGENTS.md section 3): the tool refuses a dirty checkout; git HEAD, git_dirty and its own sha256 are
recorded at import, at start and at the end and must be identical, else the receipt cannot pass.  The whole GPU phase
(GPU inventory, idle-card check, idle VRAM, lockstep, every batch and every VRAM sample) runs in ONE child process that
holds the machine-wide GPU lock for its whole life (--gpu-run: the tool re-executes itself under scripts/gpu_run.sh), so
nothing GPU-side is measured while waiting for the lock or while another job holds the card.

Usage (GPU phase must hold the lock: pass --gpu-run, or wrap the whole call in scripts/gpu_run.sh):
  tools/bench_hero_vram.py --root . --build BUILD/cuda --work $SWG_DATA/<lane>/hero --case haringvliet01 \
      --out $SWG_DATA/<lane>/hero_vram_sm61.json [--gpu-run scripts/gpu_run.sh --label <lane>] [--vram-target 0.88]
  tools/bench_hero_vram.py --prestage-only ...   CPU part only (steps 1-3), restartable; writes <work>/prestage.json
  tools/bench_hero_vram.py --selftest            CPU-only negative probes of every judge
Exit: 0 PASS, 1 FAIL, 2 usage / environment refusal.
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
THIS = os.path.abspath(__file__)
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from tests.lib.swg_evidence import EvidenceError as StrictError, atomic_dump_json, is_exact_int, is_exact_num, loads_strict  # noqa: E402

SCHEMA = "swg-hero-vram/1"
SP_ENV = {"SWG_SP_FILE": "sp.swgsp", "SWG_SP_SWEEPSTATE": "all", "SWG_SP_ITERSTATE": "all", "SWG_SP_VISIT": "all",
          "SWG_SP_PT_ITERS": "none"}
PARITY_SKIP = {"run.json", "console.log", "swaninit", "norm_end", "Errfile", "INPUT", "PRINT", "sp.swgsp", "stderr.txt"}
MIB = 1024 * 1024
INT32_MAX = 2147483647   # m1pos_bench --batch is a signed 32-bit int (Sol audit S6)
# desktop/compositor clients that hold a context on a workstation card (E20); anything else on the card = not idle
DESKTOP_APPS = ("gjs", "gnome-shell", "Xwayland", "Xorg", "ptyxis", "kwin_wayland", "plasmashell", "mutter")
# Chromium/Electron Wayland GPU compositors register a Vulkan/compute context on NVIDIA 595+ with full argv;
# tolerated ONLY with explicit --type=gpu-process (never bare binary name) and recorded in desktop_compute_apps
DESKTOP_GPU_PROC_APPS = ("chrome", "chromium", "chromium-browser", "signal-desktop", "claude-desktop", "electron")
# A6 (Pass-1 Sol): capacity = ONLY a typed device OOM or an explicit arena budget / free-VRAM admission refusal, reported by
# m1pos_bench through its clean `return 2` path. Generic "allocation failed" text (cudaErrorInvalidValue, ...), a CUDA fault
# (illegal address, launch failure), a signal (rc < 0 or >= 128: SIGSEGV / SIGABRT / timeout's 124/137) or a malformed /
# partial bench JSON are FATAL: never scored as a capacity limit.
CAPACITY_RE = re.compile(r"^(?:create_m1pos|exec create|upload|solve) failed: (?:arena needs \d+ B but the budget is \d+ B"
                         r"|arena allocation of \d+ B failed: cudaErrorMemoryAllocation\b.*"
                         r"|.*\bcudaErrorMemoryAllocation\b.*)$", re.M)
NEED_BUDGET_RE = re.compile(r"arena needs (\d+) B but the budget is (\d+) B")
CUDA_ERR_RE = re.compile(r"\bcuda(?:Error\w+)|\bCUDA_ERROR_\w+")
FATAL_TEXT_RE = re.compile(r"Segmentation fault|Aborted|core dumped|terminate called|AddressSanitizer|illegal (?:memory )?access"
                           r"|unspecified launch failure", re.I)


def is_capacity_failure(rc, d, out, json_present=False):
    """S7 / A6: a batch that did not fit. True ONLY for a clean exit 2 (type-exact int, no signal), no bench JSON at all
    (a present-but-unparseable JSON is a FATAL malformed result), a capacity line of m1pos_bench (arena budget / free-VRAM
    admission refusal or typed cudaErrorMemoryAllocation) and no other CUDA error / fault / crash text in the output."""
    if type(rc) is not int or rc != 2 or d is not None or json_present:
        return False
    out = out or ""
    if not CAPACITY_RE.search(out) or FATAL_TEXT_RE.search(out):
        return False
    return all(e == "cudaErrorMemoryAllocation" for e in CUDA_ERR_RE.findall(out))


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


TOOL_SHA256_AT_IMPORT = sha256(THIS)   # the code that is actually running (compared at start and at the end)


def rm_tree_exact(path):
    """delete one run directory by exact path (never a glob, never outside the work dir)"""
    if path and os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)


def kv_file(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#") or ":" not in ln:
                continue
            k, v = ln.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def load_strict_file(path):
    try:
        with open(path, encoding="utf-8") as f:
            return loads_strict(f.read()), None
    except (OSError, ValueError, StrictError) as ex:
        return None, f"{type(ex).__name__}: {ex}"


def run(cmd, env=None, timeout=3600, cwd=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, env=e, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=timeout, text=True, errors="replace")
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as ex:
        return 124, (ex.stdout or "") if isinstance(ex.stdout, str) else ""


# ---------------------------------------------------------------- GPU inventory and VRAM sampling
def smi(query, kind="gpu"):
    flag = "--query-gpu" if kind == "gpu" else "--query-compute-apps"
    rc, o = run(["nvidia-smi", f"{flag}={query}", "--format=csv,noheader,nounits"], timeout=30)
    if rc != 0:
        return None
    lines = [ln for ln in o.splitlines() if ln.strip()]
    if kind == "apps" and query == "pid,process_name,used_memory":
        return [parse_apps_csv_line(ln) for ln in lines]
    return [[c.strip() for c in ln.split(",")] for ln in lines]


def parse_apps_csv_line(ln):
    """R5 P3-2: loss-free parse of one nvidia-smi 'pid, process_name, used_memory' line. pid (first) and used_memory
    (last) never hold a comma; process_name may hold commas and spaces (full argv on driver 595+) and is kept verbatim
    except the single CSV delimiter space after the first comma. A line without two commas returns a short row that
    judge_idle refuses (len != 3)."""
    left, sep1, rest = ln.partition(",")
    if not sep1:
        return [ln.strip()]
    mid, sep2, right = rest.rpartition(",")
    if not sep2:
        return [left.strip(), rest.strip()]
    return [left.strip(), mid[1:] if mid.startswith(" ") else mid, right.strip()]


def gpu_info():
    """card inventory; called ONLY inside the held GPU lock (gpu_phase_locked)"""
    rows = smi("name,memory.total,memory.used,driver_version,compute_cap,uuid")
    if not rows:
        return None
    r = rows[0]
    cc = r[4].replace(".", "")
    return {"name": r[0], "total_mib": int(r[1]), "used_mib_idle": int(r[2]), "driver": r[3], "arch": f"sm_{cc}",
            "compute_cap": r[4]}


_ARG_BOUNDARY = re.compile(r"\s+-")          # first whitespace-then-dash token starts the argument list
_DIGITS = re.compile(r"[0-9]+")
_HOME = re.compile(r"/home/[^/\s]+")
# R3 A1: system install prefixes a Chromium/Electron desktop GPU child may run from (never /tmp, /home, a build dir)
DESKTOP_GPU_PROC_PREFIXES = ("/opt/", "/usr/bin/", "/usr/lib/", "/usr/libexec/", "/snap/", "/app/")
DESKTOP_SYS_PREFIXES = DESKTOP_GPU_PROC_PREFIXES   # R5 P3-1: system prefixes for every path-bearing desktop executable
DESKTOP_DISPLAY_FLAGS = ("--ozone-platform=wayland", "--ozone-platform=x11")
DESKTOP_RENDER_NODE_PREFIX = "--render-node-override="
DESKTOP_RENDER_NODE_RE = re.compile(r"--render-node-override=/dev/dri/renderD[0-9]+")
# R4 P2-1: automation / test-harness flags that make a GPU child non-interactive (refused anywhere in argv)
DESKTOP_AUTOMATION_EXACT = ("--enable-automation", "--headless", "--remote-debugging-pipe", "--test-type")
DESKTOP_AUTOMATION_PREFIXES = ("--headless=", "--remote-debugging-port", "--webdriver", "--test-type=")


def split_exe_args(raw):
    """nvidia-smi process_name -> (exe_part, args). Driver 595+ reports the full argv; the executable part ends at the first
    whitespace followed by '-'. exe_part may still hold whitespace (a path with spaces, or positional arguments)."""
    s = str(raw or "").strip()
    m = _ARG_BOUNDARY.search(s)
    return (s[:m.start()], s[m.start():].split()) if m else (s, [])


def sanitize_path(s):
    """never leak a local user name into a receipt"""
    return _HOME.sub("/home/<user>", str(s))


def proc_exe_name(raw):
    """display basename of the executable: the unambiguous single-token executable part, else its first token"""
    exe_part, _ = split_exe_args(raw)
    toks = exe_part.split()
    if not toks:
        return ""
    return os.path.basename(exe_part) if len(toks) == 1 else os.path.basename(toks[0])


def classify_desktop(raw):
    """R3 A1 (fail closed): (is_desktop, exe, wayland_gpu_process).
    DESKTOP_APPS: ONLY a bare single-token compositor/shell executable (no argv at all), by bare name or a system path.
    DESKTOP_GPU_PROC_APPS: ONLY an unambiguous system-installed Chromium/Electron GPU child: exe without whitespace under a
    system prefix with a normalized path (no '.'/'..'), '--type=gpu-process', an explicit ozone wayland/x11 flag (a
    render-node flag never suffices alone and must match /dev/dri/renderD<N>), and NO headless/automation/remote-debugging/
    test-type/webdriver flag anywhere (R4 P2-1)."""
    s = str(raw or "").strip()
    exe_part, args = split_exe_args(s)
    exe = sanitize_path(exe_part)
    if not exe_part or any(c.isspace() for c in exe_part):
        return False, exe, False
    # R5 P3-1: ANY path-bearing executable must be lexically normalized AND under a system prefix BEFORE its basename
    # is looked up in an allowlist ('/opt/../../tmp/gjs', '/tmp/gjs', './gjs', '/usr//bin/gjs' are refused)
    if "/" in exe_part and (os.path.normpath(exe_part) != exe_part or not exe_part.startswith(DESKTOP_SYS_PREFIXES)):
        return False, exe, False
    base = os.path.basename(exe_part)
    system = exe_part.startswith(DESKTOP_SYS_PREFIXES)
    if base in DESKTOP_APPS:   # bare name or normalized system path, single token, no argv at all
        return (not args and s == exe_part), exe, False
    if base not in DESKTOP_GPU_PROC_APPS or not system:
        return False, exe, False
    if os.path.normpath(exe_part) != exe_part:   # R4 P2-1: '/opt/../../tmp/chrome', '/opt/./x', '//' are refused
        return False, exe, False
    if "--type=gpu-process" not in args:
        return False, exe, False
    if any(a in DESKTOP_AUTOMATION_EXACT or a.startswith(DESKTOP_AUTOMATION_PREFIXES) for a in args):
        return False, exe, False
    low = s.lower()
    if any(k in low for k in ("headless", "remote-debugging", "enable-automation", "webdriver", "--test-type")):
        return False, exe, False
    # R4 P2-1: an explicit ozone wayland/x11 flag is REQUIRED; a render-node flag never suffices alone and, when
    # present, every occurrence must be a real DRM render node path
    if not any(a in DESKTOP_DISPLAY_FLAGS for a in args):
        return False, exe, False
    if any(a.startswith(DESKTOP_RENDER_NODE_PREFIX) and not DESKTOP_RENDER_NODE_RE.fullmatch(a) for a in args):
        return False, exe, False
    return True, exe, "--ozone-platform=wayland" in args


def is_desktop_compute_app(raw, name=None):
    return classify_desktop(raw)[0]


def judge_idle(apps, own_pid=None):
    """the card is idle when no compute process other than verified desktop/compositor clients (E20) holds it.
    apps: rows [pid, process_name, used_memory] from nvidia-smi --query-compute-apps. Fail closed (R3 A1): a row with
    != 3 columns, a non-integer pid or memory ('N/A', '[Not Supported]'), or an unverified identity is foreign."""
    foreign, desktop = [], []
    for row in apps or []:
        if not isinstance(row, (list, tuple)) or len(row) != 3 or not all(isinstance(c, str) for c in row):
            foreign.append({"row": [sanitize_path(c) for c in row] if isinstance(row, (list, tuple)) else repr(row)})
            continue
        pid, raw, mem = row
        if own_pid is not None and pid == str(own_pid):
            continue
        ok, exe, wl = classify_desktop(raw)
        ent = {"pid": pid, "name": proc_exe_name(raw), "exe": exe, "wayland_gpu_process": wl,
               "used_mib": int(mem) if _DIGITS.fullmatch(mem) else sanitize_path(mem)}
        if not (_DIGITS.fullmatch(pid) and _DIGITS.fullmatch(mem)):
            ok = False
        (desktop if ok else foreign).append(ent)
    return not foreign, foreign, desktop


def wait_idle(wait_s, log):
    """inside the lock: wait up to wait_s for every foreign compute process to leave the card; returns the evidence"""
    t0 = time.time()
    while True:
        apps = smi("pid,process_name,used_memory", kind="apps")
        ok, foreign, desktop = judge_idle(apps if apps is not None else [["?", "nvidia-smi-failed", "?"]])
        if ok or time.time() - t0 >= wait_s:
            used = smi("memory.used")
            return {"idle": ok, "foreign_compute_apps": foreign, "desktop_compute_apps": desktop,
                    "used_mib_idle": int(used[0][0]) if used else None, "waited_s": round(time.time() - t0, 1),
                    "utc": utc()}
        log(f"GPU not idle under the lock (foreign {foreign}); waiting")
        time.sleep(5)


def read_ppid_map(proc="/proc"):
    """{pid: ppid} of every live process, from /proc/<pid>/status 'PPid:' (processes that exit mid-scan are skipped)"""
    m = {}
    try:
        names = os.listdir(proc)
    except OSError:
        return m
    for n in names:
        if not n.isdigit():
            continue
        try:
            with open(os.path.join(proc, n, "status"), encoding="utf-8", errors="replace") as f:
                for ln in f:
                    if ln.startswith("PPid:"):
                        pp = ln.split(":", 1)[1].strip()
                        if pp.isdigit():
                            m[int(n)] = int(pp)
                        break
        except OSError:
            continue
    return m


def descendant_pids(root_pid, ppid_map=None):
    """R5 P3-2: {root_pid} | every descendant of root_pid (ppid_map None: read /proc now)"""
    if type(root_pid) is not int or root_pid <= 0:
        return set()
    if ppid_map is None:
        ppid_map = read_ppid_map()
    kids = {}
    for p, pp in ppid_map.items():
        kids.setdefault(pp, []).append(p)
    out, stack = {root_pid}, [root_pid]
    while stack:
        for c in kids.get(stack.pop(), ()):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def proc_starttime(pid, proc="/proc"):
    """R7: /proc/<pid>/stat field 22 (starttime, clock ticks since boot) or None: (pid, starttime) names ONE process, so a
    captured PID is never signalled after the kernel reused it for an unrelated process"""
    try:
        with open(os.path.join(proc, str(pid), "stat"), encoding="utf-8", errors="replace") as f:
            st = f.read()
        fl = st[st.rindex(")") + 2:].split()
    except (OSError, ValueError):
        return None
    return int(fl[19]) if len(fl) > 19 and fl[19].isdigit() else None


def session_or_pgrp_pids(target_id, min_starttime=0, proc="/proc"):
    """R8 (Neon Pass-5 #2): {(pid, starttime)} of every process whose pgrp (stat field 5) or session (field 6) is
    target_id and that started at/after min_starttime (field 22); finds a same-group descendant that was forked and
    reparented to init between two descendant scans. Never returns this process."""
    out = set()
    try:
        names = os.listdir(proc)
    except OSError:
        return out
    me = os.getpid()
    for n in names:
        if not n.isdigit() or int(n) == me:
            continue
        try:
            with open(os.path.join(proc, n, "stat"), encoding="utf-8", errors="replace") as f:
                st = f.read()
            fl = st[st.rindex(")") + 2:].split()
            pgrp, sess, start = int(fl[2]), int(fl[3]), int(fl[19])
        except (OSError, ValueError, IndexError):
            continue
        if (pgrp == target_id or sess == target_id) and start >= min_starttime:
            out.add((int(n), start))
    return out


def same_process_alive(pid, starttime):
    """R7: pid is alive (not a zombie) AND is still the process captured with this starttime"""
    return (type(pid) is int and pid > 0 and pid != os.getpid() and starttime is not None
            and pid_alive(pid) and proc_starttime(pid) == starttime)


def kill_captured(seen, reap=2.0):
    """R7 (Sol Pass-5 timeout probe): SIGKILL every captured (pid, starttime) that is still that same live process (a
    grandchild reparented to init after the inner `timeout` killed its parent is no longer a descendant of the run, but
    it was captured while it was) and wait <= reap s -> (killed, survivors)"""
    targets = {q: st for q, st in (seen or {}).items() if same_process_alive(q, st)}
    for q in sorted(targets):
        try:
            os.kill(q, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    t_end = time.time() + reap
    while time.time() < t_end and any(same_process_alive(q, st) for q, st in targets.items()):
        time.sleep(0.01)
    return set(targets), {q for q, st in targets.items() if same_process_alive(q, st)}


def sum_vram_for_pids(rows, allowed_pids):
    """R5 P3-2: sum used_memory of nvidia-smi 'pid,used_memory' rows whose integer pid is in allowed_pids. Rows are
    pure integers: no process name is ever consulted, so no name, comma or path can spoof the attribution."""
    s = 0
    for row in rows or []:
        if (isinstance(row, (list, tuple)) and len(row) == 2 and all(isinstance(c, str) for c in row)
                and row[0].isdigit() and row[1].isdigit() and int(row[0]) in allowed_pids):
            s += int(row[1])
    return s


class VramSampler:
    """polls nvidia-smi every `period` s: peak card memory.used and peak VRAM summed over the compute-app rows whose pid
    is the launched process or one of its descendants (R5 P3-2: PID-tree attribution, never a process name)"""

    def __init__(self, root_pid=None, period=0.05, poll=None, pids=None, scan_period=0.05):
        self.root_pid, self.period, self.scan_period = root_pid, period, scan_period
        self._poll = poll or (lambda: (smi("memory.used"), smi("pid,used_memory", kind="apps") or []))
        self._pids = pids or (lambda: descendant_pids(self.root_pid))
        self._seen_pids = set()
        self._seen_start = {}   # R7: pid -> /proc starttime at first sight (None: could not be read)
        self._lock = threading.Lock()
        self._ts = threading.Thread(target=self._scan_loop, daemon=True)
        self.peak_card = 0
        self.peak_proc = 0
        self.samples = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._started = False

    def attach(self, pid):
        with self._lock:
            self.root_pid = pid
            self._seen_pids = set()
            self._seen_start = {}
        if pid is not None:
            self._note({pid})
        return self

    def _note(self, pids):
        """R7: add PIDs to the monotonic seen set, stamping each with its starttime the first time it is seen"""
        with self._lock:
            for q in pids:
                if q not in self._seen_pids:
                    self._seen_pids.add(q)
                    self._seen_start[q] = proc_starttime(q)

    def seen_pids(self):
        """R7: copy of {pid: starttime} of every process ever seen in the launched tree during this run"""
        with self._lock:
            return dict(self._seen_start)

    def _scan_loop(self):
        """R7: tree scan independent of the (slow) nvidia-smi poll, so a short-lived parent's children are captured
        before an inner `timeout` kills the parent and they are reparented out of the tree"""
        while not self._stop.is_set():
            if self.root_pid is not None:
                self._note(self._pids())
            self._stop.wait(self.scan_period)

    def poll_once(self):
        """one sample: card memory.used and the VRAM of the launched process tree. R6 P4-2: the tree is scanned BEFORE
        and AFTER the nvidia-smi query into a monotonic seen-PID set, so a tree member that exits between the query and
        the post-scan keeps its (valid) app row; a foreign PID is never a member of the launched tree, so never seen."""
        if self.root_pid is not None:
            self._note(self._pids())
        g, a = self._poll()
        if self.root_pid is not None:
            self._note(self._pids())
        if g and len(g[0]) == 1 and _DIGITS.fullmatch(g[0][0]):
            self.peak_card = max(self.peak_card, int(g[0][0]))
        with self._lock:
            seen = set(self._seen_pids)
        self.peak_proc = max(self.peak_proc, sum_vram_for_pids(a, seen))
        self.samples += 1

    def _loop(self):
        while not self._stop.is_set():
            self.poll_once()
            self._stop.wait(self.period)

    def start(self):
        if not self._started:
            self._started = True
            self._ts.start()
            self._t.start()
        return self

    def stop(self):
        self._stop.set()
        if self._started:
            self._ts.join(timeout=10)
            self._t.join(timeout=10)

    def __enter__(self):
        return self.start()

    def __exit__(self, *a):
        self.stop()


# ---------------------------------------------------------------- judges (pure functions, selftested)
def judge_lockstep(d, want_iters):
    """reference link 4: the CUDA lockstep run equals the serial savepoint after every sweep"""
    why = []
    if not isinstance(d, dict):
        return False, ["no lockstep json"]
    if d.get("ok") is not True:
        why.append("ok is not True")
    for k in ("sweep_ac2_diffs", "final_ac2_diffs", "final_compda_diffs", "iter_conv_diffs"):
        if not (is_exact_int(d.get(k)) and d.get(k) == 0):
            why.append(f"{k}={d.get(k)!r}")
    if not (is_exact_int(want_iters) and want_iters > 0):
        return False, why + [f"serial iteration count unknown ({want_iters!r})"]
    if not (is_exact_int(d.get("iterations")) and d.get("iterations") == want_iters):
        why.append(f"iterations {d.get('iterations')!r} != serial {want_iters!r}")
    if not (is_exact_int(d.get("sweeps_checked")) and d.get("sweeps_checked") == 4 * want_iters):
        why.append(f"sweeps_checked {d.get('sweeps_checked')!r} != 4*{want_iters}")
    crc = d.get("final_ac2_crc32")
    if not (isinstance(crc, str) and re.fullmatch(r"[0-9a-f]{8}", crc)):
        why.append("final_ac2_crc32")
    return not why, why


def judge_bench(d, batch, ref_crc, ref_iters):
    """batch link 5: B copies, every copy has the reference iteration count and final-AC2 CRC-32; finite timings"""
    why = []
    if not isinstance(d, dict):
        return False, ["no bench json"], 0
    if d.get("ok") is not True:
        why.append("ok is not True")
    if not (is_exact_int(d.get("batch")) and d["batch"] == batch):
        why.append(f"batch {d.get('batch')!r} != {batch}")
    if d.get("fp_profile") != "strict":
        why.append(f"fp_profile {d.get('fp_profile')!r} != strict")
    if d.get("backend") != "cuda":
        why.append(f"backend {d.get('backend')!r}")
    crcs, its = d.get("case_ac2_crc32"), d.get("case_iters")
    match = 0
    if not (isinstance(crcs, list) and len(crcs) == batch):
        why.append("case_ac2_crc32 length")
    else:
        match = sum(1 for c in crcs if c == ref_crc)
        if match != batch:
            why.append(f"crc matches {match}/{batch}")
    if not (isinstance(its, list) and len(its) == batch and all(is_exact_int(i) and i == ref_iters for i in its)):
        why.append(f"case_iters != {ref_iters}")
    for k in ("median_s", "min_s", "max_s"):
        v = d.get(k)
        if not (isinstance(v, (int, float)) and type(v) is not bool and v > 0):
            why.append(f"{k}={v!r}")
    rs = d.get("runs_s")
    if not (isinstance(rs, list) and rs and all(isinstance(x, (int, float)) and type(x) is not bool and x > 0 for x in rs)):
        why.append("runs_s")
    return not why, why, match


def saturated_fit(points, total_mib, target, bmax_cap):
    """largest B that the linear VRAM model through the two largest measured points admits under target * total"""
    pts = sorted(points, key=lambda p: p["batch"])
    if len(pts) < 2 or pts[-1]["batch"] == pts[-2]["batch"]:
        return None
    a, b = pts[-2], pts[-1]
    slope = (b["vram_peak_mib"] - a["vram_peak_mib"]) / float(b["batch"] - a["batch"])
    if slope <= 0:
        slope = max(1.0, b["vram_peak_mib"] / float(b["batch"]))
    return min(int(b["batch"] + (target * total_mib - b["vram_peak_mib"]) // slope), bmax_cap)


def order_fixed(batches):
    """S6: an explicit list runs smallest first, then its LARGEST (the saturated point), then the rest ascending"""
    u = sorted(set(batches))
    return u if len(u) <= 2 else [u[0], u[-1]] + u[1:-1]


class HeroPlanner:
    """S6 (Review #5): the VRAM-saturated point is the one the receipt cannot pass without (saturated_vram_pct >= min), so it
    runs RIGHT AFTER B=1 and one calibration B (the two points of the linear VRAM model), never last where a slot deadline
    drops it first. Then the doubling fill points 2, 4, 8, ... below it run in ascending order. A capacity refusal (S7) at
    the saturated B retries lower -- scaled by budget/need when the refusal names both, else by 0.92 -- up to cap_probes
    times; a refused fill point ends the fill. An explicit --batches list runs in order_fixed order; its refusals are
    recorded and the sweep goes on. The receipt always lists the points sorted by batch."""

    def __init__(self, total_mib, target, bmax, calib=8, cap_probes=3, fixed=None):
        self.total, self.target, self.bmax, self.calib, self.cap_probes = total_mib, target, bmax, calib, cap_probes
        self.fixed = order_fixed(fixed) if fixed is not None else None
        self.tried, self.state, self.sat_try, self.probes = [], "b1", None, 0

    def _ret(self, b):
        self.tried.append(b)
        return b

    def next(self, ok_points):
        if self.fixed is not None:
            rest = [b for b in self.fixed if b not in self.tried]
            return self._ret(rest[0]) if rest else None
        done = {p["batch"] for p in ok_points}
        if self.state == "b1":
            self.state = "calib"
            return self._ret(1)
        if self.state == "calib":
            self.state = "sat"
            c = min(self.calib, self.bmax)
            if c > 1 and 1 in done:
                return self._ret(c)
        if self.state == "sat":
            if self.sat_try is None:
                fit = saturated_fit(ok_points, self.total, self.target, self.bmax)
                if fit is not None and fit > max(done or {0}):
                    self.sat_try = fit
                    return self._ret(fit)
            self.state = "fill"
        if self.state == "fill":
            top = max(done) if done else 0
            v = 2
            while v < top:
                if v not in self.tried:
                    return self._ret(v)
                v *= 2
        return None

    def refused(self, b, msg):
        """a capacity refusal at b (S7): the next saturated attempt, or the end of the fill"""
        if self.fixed is not None:
            return
        if self.state == "sat" and b == self.sat_try:
            self.probes += 1
            m = NEED_BUDGET_RE.search(msg or "")
            nb = int(b * int(m.group(2)) // int(m.group(1))) if m and int(m.group(1)) > 0 else int(b * 0.92)
            nb = min(nb, b - 1)
            if self.probes <= self.cap_probes and nb > max([x for x in self.tried if x < b] or [0]):
                self.sat_try = nb
                self.tried.append(nb)
                self._pending = nb
                return
            self.state = "fill"
        elif self.state == "fill":
            self.state = "end"

    def take_pending(self):
        nb, self._pending = getattr(self, "_pending", None), None
        return nb


def summarize(points, serial_wall, total_mib):
    best = max(points, key=lambda p: p["cases_per_s"])
    sat = max(points, key=lambda p: p["batch"])
    b1 = next((p for p in points if p["batch"] == 1), None)
    return {
        "batches": [p["batch"] for p in points],
        "b1_speedup_vs_serial": b1["speedup_vs_serial"] if b1 else None,
        "peak_throughput_batch": best["batch"],
        "peak_cases_per_s": best["cases_per_s"],
        "peak_speedup_vs_serial": best["speedup_vs_serial"],
        "saturated_batch": sat["batch"],
        "saturated_vram_peak_mib": sat["vram_peak_mib"],
        "saturated_vram_pct_total": sat["vram_pct_total"],
        "saturated_speedup_vs_serial": sat["speedup_vs_serial"],
        "batch_gain_vs_b1": (best["cases_per_s"] / b1["cases_per_s"]) if b1 else None,
        "total_cases_solved_timed": sum(p["batch"] * len(p["runs_s"]) for p in points),
        "crc_mismatches_total": sum(p["batch"] - p["crc_match"] for p in points),
        "serial_wall_s": serial_wall,
        "gpu_total_mib": total_mib,
    }


def cpu_list(spec):
    """'4,5,10-11' -> [4, 5, 10, 11]; ValueError on anything else"""
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if re.fullmatch(r"\d+", part):
            out.append(int(part))
        elif re.fullmatch(r"\d+-\d+", part):
            lo, hi = (int(x) for x in part.split("-"))
            if hi < lo:
                raise ValueError(f"bad cpu range {part!r}")
            out.extend(range(lo, hi + 1))
        else:
            raise ValueError(f"bad cpu list {spec!r}")
    return out


def default_timing_cpu(cpus, timing_env):
    """N2: the serial timing core is the first SWG_CPUS_TIMING core INSIDE the lane's SWG_CPUS, else the first SWG_CPUS core"""
    allowed = cpu_list(cpus)
    for c in (cpu_list(timing_env) if timing_env else []):
        if c in allowed:
            return str(c)
    return str(allowed[0])


def required_exes(root, build, ref_receipt):
    """N2: the inst oracle is needed only when this host writes its own savepoint (no --ref-receipt)"""
    ex = {"serial": os.path.join(root, "oracle", "build", "serial", "swan.exe"), "host": os.path.join(build, "val", "host", "swangpu")}
    if not ref_receipt:
        ex["inst"] = os.path.join(root, "oracle", "build", "inst", "swan.exe")
    return ex


# ---------------------------------------------------------------- CPU pre-stage (serial, inst, capsule)
def prestage_ident(a, exes, ser_sha):
    """the cache identity of the CPU prestage (A5: includes the --ref-receipt path AND bytes)"""
    inst_exe, host, case = exes.get("inst"), exes["host"], a.case
    return {"case": case, "serial_sha256": ser_sha, "inst_sha256": sha256(inst_exe) if inst_exe else None, "host_sha256": sha256(host),
            "deck_sha256": sha256(os.path.join(a.root, "tests", "cases", case, "case.json")),
            "tool_sha256": TOOL_SHA256_AT_IMPORT, "git_head": git_head(a.root), "timing_cpu": a.timing_cpu,
            # A5 (Pass-1 Sol): the reference receipt is part of the cache identity (path + bytes)
            "ref_receipt": os.path.realpath(a.ref_receipt) if a.ref_receipt else None,
            "ref_receipt_sha256": sha256(a.ref_receipt) if a.ref_receipt and os.path.isfile(a.ref_receipt) else None}


def prestage(a, log):
    work, case = a.work, a.case
    os.makedirs(work, exist_ok=True)
    pj = os.path.join(work, "prestage.json")
    old, _ = load_strict_file(pj)
    pin = kv_file(os.path.join(a.root, "cmake", "oracle_pin.txt"))
    exes = required_exes(a.root, a.build, a.ref_receipt)
    ser_exe, inst_exe, host = exes["serial"], exes.get("inst"), exes["host"]
    for p in exes.values():
        if not os.access(p, os.X_OK):
            log(f"missing executable {p}")
            return None
    ser_sha = sha256(ser_exe)
    ok_sha = ser_sha == pin.get("exe_sha256") or (a.allow_attested_oracle and ser_sha == a.allow_attested_oracle)
    if not ok_sha:
        log(f"serial sha256 {ser_sha} is neither the pin {pin.get('exe_sha256')} nor --allow-attested-oracle")
        return None
    capf = os.path.join(work, f"{case}.0001.swgc")
    ident = prestage_ident(a, exes, ser_sha)
    if a.ref_receipt and ident["ref_receipt_sha256"] is None:
        log(f"reference receipt {a.ref_receipt} is not a readable file")
        return None
    if (isinstance(old, dict) and old.get("ident") == ident and os.path.exists(capf) and sha256(capf) == old.get("capsule_sha256")
            and (a.ref_receipt or (os.path.isfile(old.get("savepoint") or "") and os.path.getsize(old["savepoint"]) == old.get("savepoint_bytes")))):
        if a.ref_receipt:
            # A5: a cache hit is never a shortcut past the reference judgement: the CURRENT receipt is re-judged against the
            # cached CPU evidence (serial bytes + capsule) exactly as on a fresh prestage
            inh, why_i = inherit_reference(a.ref_receipt, old, case)
            if inh is None:
                log(f"reference receipt {a.ref_receipt} cannot be inherited on this tree (cached prestage): {why_i}")
                return None
        log("prestage: resumed (identity unchanged)")
        return old
    ser_dir, inst_dir, cap_run = (os.path.join(work, n) for n in ("serial_run", "inst_run", "cap_run"))
    for d in (ser_dir, inst_dir, cap_run):
        rm_tree_exact(d)
    tcpu = a.timing_cpu
    env_t = {"SWG_CPUS": tcpu, "SWG_TIMEOUT": "1800"}
    load_before = os.getloadavg()
    rc_s, o_s = run([os.path.join(a.root, "scripts", "run_case.sh"), case, "serial", ser_dir], env=env_t, timeout=1900)
    load_after = os.getloadavg()
    rj, _ = load_strict_file(os.path.join(ser_dir, "run.json"))
    wall = rj.get("wall_s") if isinstance(rj, dict) else None
    if rc_s != 0 or not is_exact_num(wall) or wall <= 0:
        log(f"serial run failed rc={rc_s}: {o_s[-400:]}")
        return None
    iters = None
    try:
        with open(os.path.join(ser_dir, "PRINT"), encoding="latin-1") as f:
            its = [int(m.group(1)) for m in re.finditer(r"iteration\s+(\d+);\s+sweep", f.read())]
        iters = max(its) if its else None
    except OSError:
        pass
    names = sorted(n for n in os.listdir(ser_dir) if n not in PARITY_SKIP and os.path.isfile(os.path.join(ser_dir, n)))
    serial_files = {n: sha256(os.path.join(ser_dir, n)) for n in names}
    sp = None
    if not a.ref_receipt:
        rc_i, o_i = run([os.path.join(a.root, "scripts", "run_case.sh"), case, "inst", inst_dir],
                        env=dict(SP_ENV, SWG_CPUS=a.cpus), timeout=1900)
        sp = os.path.join(inst_dir, "sp.swgsp")
        if rc_i != 0 or not os.path.exists(sp):
            log(f"inst run failed rc={rc_i}: {o_i[-400:]}")
            return None
        diffs = [n for n in names if not os.path.exists(os.path.join(inst_dir, n))
                 or sha256(os.path.join(ser_dir, n)) != sha256(os.path.join(inst_dir, n))]
        if not names or diffs:
            log(f"inst does not reproduce serial: checked={len(names)} diffs={diffs}")
            return None
    if os.path.lexists(capf):
        os.remove(capf)
    prefix = capf[: -len(".0001.swgc")]
    rc_c, o_c = run([os.path.join(a.root, "tests", "m1a", "run_host.sh"), host, case, cap_run],
                    env={"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu", "SWG_CAPSULE": prefix, "SWG_CAPSULE_MAX": "1",
                         "SWG_CPUS": a.cpus}, timeout=1900)
    rm_tree_exact(cap_run)
    if rc_c != 0 or not os.path.exists(capf):
        log(f"capsule generation failed rc={rc_c}: {o_c[-400:]}")
        return None
    rm_tree_exact(ser_dir)
    rec = {"ident": ident, "utc": utc(), "serial_wall_s": float(wall), "serial_iterations": iters,
           "serial_timing_cpu": tcpu,
           "serial_loadavg_1m_before_after": [round(load_before[0], 2), round(load_after[0], 2)], "serial_outputs_sha256": serial_files, "inst_reproduces_serial": sp is not None,
           "inst_files_checked": len(names) if sp else 0, "capsule": capf, "capsule_sha256": sha256(capf),
           "capsule_bytes": os.path.getsize(capf), "savepoint": sp, "savepoint_bytes": os.path.getsize(sp) if sp else 0,
           "savepoint_sha256": None, "pinned_serial": ser_sha == pin.get("exe_sha256")}
    if a.ref_receipt:
        # the inheritance is decided by CPU-only evidence (serial bytes + capsule): judge it HERE, so a stale reference
        # receipt fails prestage instead of the GPU slot (dev-host rehearsal, lane sm120-slot-harden: the 8f293aa sm_61 kit
        # receipt's capsule differs from post-#66 trees and was only refused inside the slot)
        inh, why_i = inherit_reference(a.ref_receipt, rec, case)
        if inh is None:
            log(f"reference receipt {a.ref_receipt} cannot be inherited on this tree: {why_i} (re-seal it at this ref, or use "
                "--hero-savepoint)")
            return None
    atomic_dump_json(rec, pj)
    log(f"prestage: serial {wall:.3f} s ({iters} iterations), capsule {rec['capsule_bytes']:,d} B, savepoint {rec['savepoint_bytes']:,d} B"
        + (" (none: reference inherited from --ref-receipt)" if sp is None else ""))
    return rec


# ---------------------------------------------------------------- GPU phase (one child process holding the GPU lock)
def gpu_cmd(a, cmd):
    """every GPU invocation runs INSIDE the already held lock (gpu_phase_locked): a per-call lock would release the card
    between batches and let VRAM/timing be sampled while another job holds it"""
    return ["timeout", "--kill-after=5", str(a.run_timeout)] + cmd


def phase_timeout(a, now=None):
    """wall budget of the locked GPU child: --phase-timeout, capped by the slot --deadline (+60 s for the receipt)"""
    t = int(a.phase_timeout)
    if a.deadline:
        t = min(t, int(a.deadline - (now if now is not None else time.time())) + 60)
    return t


def gpu_phase(a, pre, log):
    """--gpu-run: re-execute this tool ONCE under scripts/gpu_run.sh (machine-wide lock held for the whole GPU phase);
    otherwise the caller must already hold the lock (SWG_GPU_LOCK_HELD=1, set by scripts/gpu_run.sh)"""
    if not a.gpu_run:
        if os.environ.get("SWG_GPU_LOCK_HELD") != "1":
            log("GPU phase refused: not inside scripts/gpu_run.sh (SWG_GPU_LOCK_HELD!=1) and no --gpu-run")
            return None
        return gpu_phase_locked(a, pre, log)
    tmo = phase_timeout(a)
    if tmo < 60:
        log(f"GPU phase refused: {tmo} s left before the deadline")
        return None
    argf = os.path.join(a.work, "gpu_phase_args.json")
    outf = os.path.join(a.work, "gpu_phase.json")
    for f in (argf, outf):
        if os.path.lexists(f):
            os.remove(f)
    args = {k: v for k, v in vars(a).items() if k not in ("gpu_run",)}
    args["expect_tool_sha256"] = TOOL_SHA256_AT_IMPORT
    args["expect_prestage_sha256"] = sha256(os.path.join(a.work, "prestage.json"))
    args["inner_out"] = outf
    atomic_dump_json(args, argf)
    cmd = ["setsid", "-w", a.gpu_run, "--label", a.label, "--timeout", str(tmo), "--wait", str(a.lock_wait), "--",
           sys.executable, "-I", THIS, "--gpu-inner", argf]
    log(f"GPU phase: one locked child (timeout {tmo} s, lock wait <= {a.lock_wait} s)")
    rc, o = run(cmd, timeout=tmo + a.lock_wait + 120)
    sys.stdout.write(o if o.endswith("\n") or not o else o + "\n")
    g, err = load_strict_file(outf)
    if rc != 0 or not isinstance(g, dict):
        log(f"locked GPU child failed rc={rc} err={err}")
        return None
    os.remove(argf)
    os.remove(outf)
    return g


def gpu_inner(argf):
    """child entry: runs under scripts/gpu_run.sh, re-checks that it is the same code and the same prestage"""
    def log(m):
        print(f"[hero-vram {time.strftime('%H:%M:%S', time.gmtime())}Z locked] {m}", flush=True)
    d, err = load_strict_file(argf)
    if not isinstance(d, dict):
        log(f"unreadable args {err}")
        return 2
    a = argparse.Namespace(**d)
    a.chain = [tuple(x) for x in a.chain]
    a.gpu_run = None
    if TOOL_SHA256_AT_IMPORT != a.expect_tool_sha256:
        log("tool changed between the parent and the locked child: refused")
        return 2
    pj = os.path.join(a.work, "prestage.json")
    pre, err = load_strict_file(pj)
    if not isinstance(pre, dict) or sha256(pj) != a.expect_prestage_sha256:
        log(f"prestage.json changed or unreadable ({err}): refused")
        return 2
    g = gpu_phase_locked(a, pre, log)
    if g is None:
        return 2
    g["inner_identity"] = {"tool_sha256": TOOL_SHA256_AT_IMPORT, "git_head": git_head(a.root), "pid": os.getpid(),
                           "lock_held": os.environ.get("SWG_GPU_LOCK_HELD") == "1"}
    atomic_dump_json(g, a.inner_out)
    return 0


def gpu_phase_locked(a, pre, log):
    if os.environ.get("SWG_GPU_LOCK_HELD") != "1":
        log("refused: the GPU lock is not held (SWG_GPU_LOCK_HELD!=1)")
        return None
    info = gpu_info()
    if not info:
        log("nvidia-smi unavailable")
        return None
    idle = wait_idle(a.idle_wait, log)
    info["used_mib_idle"] = idle["used_mib_idle"]
    info["idle_check"] = idle
    info["lock_held"] = True
    if not idle["idle"]:
        log(f"GPU not idle under the lock after {idle['waited_s']} s: {idle['foreign_compute_apps']}")
        return {"gpu": info, "lockstep": {"ok": False, "why": ["gpu not idle under the lock"]}, "points": [], "ok": False}
    log(f"GPU {info['name']} {info['arch']} idle under the lock: {idle['used_mib_idle']} MiB used "
        f"(desktop clients {[x['name'] for x in idle['desktop_compute_apps']]})")
    lck = os.path.join(a.build, "m1pos_lockstep")
    bench = os.path.join(a.build, "m1pos_bench")
    for p in (lck, bench):
        if not os.access(p, os.X_OK):
            log(f"missing executable {p}")
            return None
    capf, sp = pre["capsule"], pre["savepoint"]
    jdir = os.path.join(a.work, "json")
    os.makedirs(jdir, exist_ok=True)
    if a.ref_receipt:
        lock_ev, why = inherit_reference(a.ref_receipt, pre, a.case)
        if lock_ev is None:
            log(f"reference receipt refused: {why}")
            return {"gpu": info, "lockstep": {"ok": False, "why": why}, "points": [], "ok": False}
        ref_crc = lock_ev["final_ac2_crc32"]
        log(f"reference inherited from {lock_ev['from_receipt_sha256'][:12]} ({lock_ev['from_arch']}): crc {ref_crc}, serial outputs "
            f"byte-identical on this host ({lock_ev['serial_files_identical']} files), capsule identical")
        return bench_sweep(a, info, pre, lock_ev, ref_crc, capf, jdir, bench, log)
    # link 4: lockstep vs serial savepoint (every sweep)
    lj = os.path.join(jdir, "lockstep_cuda.json")
    if os.path.lexists(lj):
        os.remove(lj)
    want_iters = pre.get("serial_iterations")
    rc, o = run(gpu_cmd(a, [lck, capf, sp, "--backend", "cuda", "--executor", "queue", "--mapping", "cta", "--json", lj]),
                timeout=a.run_timeout + 60)
    ld, err = load_strict_file(lj)
    ok_l, why_l = judge_lockstep(ld, want_iters)
    if rc != 0 or not ok_l:
        log(f"lockstep FAIL rc={rc} why={why_l} err={err} tail={o[-300:]}")
        return {"gpu": info, "lockstep": {"ok": False, "why": why_l, "rc": rc}, "points": [], "ok": False}
    ref_crc = ld["final_ac2_crc32"]
    lock_ev = {"ok": True, "mode": "savepoint", "rc": rc, "executor": "queue", "mapping": "cta", "iterations": ld["iterations"],
               "sweeps_checked": ld["sweeps_checked"], "sweep_ac2_diffs": 0, "final_ac2_diffs": 0, "final_compda_diffs": 0,
               "iter_conv_diffs": 0, "final_ac2_crc32": ref_crc, "final_compda_crc32": ld.get("final_compda_crc32")}
    log(f"lockstep: {ld['sweeps_checked']} sweeps, 0 diffs vs serial savepoint, ref final AC2 crc {ref_crc}")
    if not a.keep_savepoint and os.path.exists(sp):
        os.remove(sp)
        rm_tree_exact(os.path.dirname(sp))
    return bench_sweep(a, info, pre, lock_ev, ref_crc, capf, jdir, bench, log)


def inherit_reference(path, pre, case):
    """reference link 4 by inheritance (no 2.2 GB savepoint on a constrained host): a PASSING receipt of the same case whose
    lockstep matched the serial savepoint, whose serial outputs are byte-identical to THIS host's serial run (cross-host
    oracle identity, E16/E35) and whose capsule is byte-identical to this host's capsule"""
    rec, err = load_strict_file(path)
    if rec is None:
        return None, [f"unreadable: {err}"]
    why = []
    if rec.get("schema") != SCHEMA or rec.get("pass") is not True:
        why.append("receipt schema/pass")
    if rec.get("case") != case:
        why.append("case differs")
    lk = rec.get("lockstep") or {}
    ok_l, wl = judge_lockstep(dict(lk, iter_conv_diffs=0), lk.get("iterations"))
    if lk.get("mode", "savepoint") != "savepoint" or not ok_l:
        why.append(f"receipt lockstep is not a direct savepoint proof ({wl})")
    so = (rec.get("serial") or {}).get("outputs_sha256")
    if not (isinstance(so, dict) and so and so == pre["serial_outputs_sha256"]):
        why.append("serial outputs on this host are not byte-identical to the receipt's")
    if (rec.get("capsule") or {}).get("sha256") != pre["capsule_sha256"]:
        why.append("capsule differs from the receipt's")
    if why:
        return None, why
    with open(path, "rb") as f:
        rs = hashlib.sha256(f.read()).hexdigest()
    return {"ok": True, "mode": "inherited", "from_receipt_sha256": rs, "from_arch": (rec.get("gpu") or {}).get("arch"),
            "iterations": lk["iterations"], "sweeps_checked": lk["sweeps_checked"], "sweep_ac2_diffs": 0, "final_ac2_diffs": 0,
            "final_compda_diffs": 0, "iter_conv_diffs": 0, "final_ac2_crc32": lk["final_ac2_crc32"],
            "final_compda_crc32": lk.get("final_compda_crc32"), "serial_files_identical": len(so)}, []


def pid_alive(pid):
    """True while pid exists and is not a zombie (/proc/<pid>/stat state 'Z' = exited, only awaiting its reaper)"""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
            st = f.read()
        return st[st.rindex(")") + 2:][:1] not in ("Z", "X", "")
    except (OSError, ValueError):
        return False


def _signal_tree(p, pids, sig):
    """sig to the process group of p (its own session) and to every captured PID (also one that called setsid)"""
    try:
        os.killpg(p.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass
    for q in sorted(pids):
        if q != os.getpid():
            try:
                os.kill(q, sig)
            except (ProcessLookupError, PermissionError):
                pass


def terminate_tree(p, grace=0.5, reap=5.0, seen=None, p_start=None):
    """R6 P4-1: bounded teardown of a timed-out run. TERM the process group, wait <= grace s, then KILL the group and every
    PID ever seen in the tree; drain stdout with a deadline (close + bounded wait on fallback); returns (output, survivors)
    where survivors are the captured PIDs still alive after a bounded reap wait (must be empty). R7: `seen` ({pid: starttime}
    from VramSampler.seen_pids()) adds every process captured during the run, also one already reparented out of the tree;
    a PID is only signalled while it is still the same process (starttime match)."""
    tracked = {}

    def track(pids):
        for q, st in pids.items():
            if q != os.getpid() and q not in tracked and st is not None:
                tracked[q] = st
    if p_start is None:
        p_start = proc_starttime(p.pid) or 0
    track({q: proc_starttime(q) for q in descendant_pids(p.pid)})
    track(seen or {})
    track(dict(session_or_pgrp_pids(p.pid, p_start)))   # R8: same pgrp/session, also reparented to init

    def live():
        return {q for q, st in tracked.items() if same_process_alive(q, st)}
    _signal_tree(p, live(), signal.SIGTERM)
    track(dict(session_or_pgrp_pids(p.pid, p_start)))   # R8: before p.wait() reaps p
    try:
        p.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    track({q: proc_starttime(q) for q in descendant_pids(p.pid)})
    late = session_or_pgrp_pids(p.pid, p_start)
    track(dict(late))
    if p.poll() is None or live() - {p.pid} or late:
        _signal_tree(p, live(), signal.SIGKILL)
    o = ""
    try:
        o, _ = p.communicate(timeout=reap)
    except (subprocess.TimeoutExpired, ValueError, OSError):
        try:
            if p.stdout:
                p.stdout.close()
        except OSError:
            pass
        try:
            p.wait(timeout=reap)
        except subprocess.TimeoutExpired:
            pass
    t_end = time.time() + reap
    while time.time() < t_end and live():
        time.sleep(0.01)
    return o or "", live()


def run_sampled(cmd, timeout, sampler=None):
    """R5 P3-2 / R6 P4-1: start cmd in its own session, bind the VRAM sampler to its PID tree, wait; on timeout tear down
    the whole tree with a bounded TERM -> KILL escalation and verify it is gone -> (rc, out, wall, vs)"""
    vs = sampler or VramSampler()
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", start_new_session=True)
    p_start = proc_starttime(p.pid) or 0
    try:
        vs.attach(p.pid).start()
        try:
            o, _ = p.communicate(timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            o, surv = terminate_tree(p, seen=vs.seen_pids(), p_start=p_start)
            rc = 124
            if surv:
                o += f"\nbench_hero_vram: {len(surv)} process(es) of the timed-out tree survived SIGKILL: {sorted(surv)}"
                rc = 125
    finally:
        vs.stop()
        if p.poll() is None:
            terminate_tree(p, grace=0.0, seen=vs.seen_pids(), p_start=p_start)
    # R7 (Sol Pass-5 normal_return / escaped_pipe): whatever the exit path (rc 0, the inner timeout's 124, outer timeout),
    # no process captured in this run may outlive it -- a grandchild that closed stdout or was reparented to init is
    # invisible to descendant_pids(p.pid) and would keep its GPU context (and VRAM) into the next batch
    # R9 (Neon Pass-6 #2): a same-group grandchild that closed its pipes before the inner timeout is not in the
    # sampler's seen set on a normal return -- merge the session / process group of p as well
    seen = dict(session_or_pgrp_pids(p.pid, p_start))
    seen.update(vs.seen_pids())
    killed, surv2 = kill_captured(seen)
    if killed:
        o = (o or "") + f"\nbench_hero_vram: killed {len(killed)} leftover process(es) of the run: {sorted(killed)}"
    if surv2:
        o += f"\nbench_hero_vram: {len(surv2)} leftover process(es) survived SIGKILL: {sorted(surv2)}"
        rc = 125
    return rc, o or "", time.time() - t0, vs


def bench_attempt(bench, capf, ex_, mp_, b, a, bj):
    """one real m1pos_bench run under the held lock with VRAM sampling -> (rc, output, json|None, wall, vram dict)"""
    if os.path.lexists(bj):
        os.remove(bj)
    bench = os.path.abspath(bench)
    cmd = [bench, capf, "--backend", "cuda", "--executor", ex_, "--mapping", mp_, "--batch", str(b),
           "--warmup", str(a.warmup), "--runs", str(a.runs), "--json", bj]
    idle = smi("memory.used")
    rc, o, wall, vs = run_sampled(gpu_cmd(a, cmd), getattr(a, "outer_timeout", None) or a.run_timeout + 60)
    d, _err = load_strict_file(bj)
    return rc, o, d, wall, {"peak_proc": vs.peak_proc, "peak_card": vs.peak_card, "samples": vs.samples,
                            "idle": int(idle[0][0]) if idle else None}


def bench_sweep(a, info, pre, lock_ev, ref_crc, capf, jdir, bench, log, attempt=None):
    attempt = attempt or (lambda ex_, mp_, b, bj: bench_attempt(bench, capf, ex_, mp_, b, a, bj))
    points = []
    capacity = []   # batches that did not fit (admission refusal or device OOM, any exit code): a capacity limit, not a result
    fixed = [int(x) for x in a.batches.split(",")] if a.batches else None
    planner = HeroPlanner(info["total_mib"], a.vram_target, a.bmax, calib=getattr(a, "calib_batch", 8),
                          cap_probes=a.cap_probes, fixed=fixed)
    serial_wall = pre["serial_wall_s"]
    deadline_stop = None
    run_order = []
    nxt = None
    while True:
        okp = [p for p in points if p.get("ok")]
        b = nxt if nxt is not None else planner.next(okp)
        nxt = None
        if b is None:
            break
        if a.deadline and okp:
            lp = max(okp, key=lambda p: p["batch"])
            est = lp["median_s"] * (b / lp["batch"]) * (a.warmup + a.runs) * 1.25 + 20.0
            if time.time() + est > a.deadline:
                log(f"B={b}: skipped, estimated {est:.0f} s exceeds the slot deadline ({a.deadline - time.time():.0f} s left)")
                deadline_stop = b
                break
        run_order.append(b)
        bj = os.path.join(jdir, f"bench_b{b}.json")
        cap_msg = None
        for ci, (ex_, mp_) in enumerate(a.chain):
            rc, o, d, wall, vr = attempt(ex_, mp_, b, bj)
            if is_capacity_failure(rc, d, o, json_present=os.path.lexists(bj)):
                m = CAPACITY_RE.search(o)
                nxt_chain = a.chain[ci + 1] if ci + 1 < len(a.chain) else None
                capacity.append({"batch": b, "executor": ex_, "mapping": mp_, "rc": rc, "message": m.group(0)[:200],
                                 "fallback": "%s/%s" % nxt_chain if nxt_chain else None})
                if nxt_chain:
                    log(f"B={b}: {ex_}/{mp_} did not fit (rc={rc}: {m.group(0)[:100]}); trying {nxt_chain[0]}/{nxt_chain[1]}")
                    continue
                cap_msg = (NEED_BUDGET_RE.search(o) or m).group(0)
            break
        if cap_msg is not None:
            log(f"B={b}: capacity limit (rc={rc}): {cap_msg[:160]}")
            planner.refused(b, cap_msg)
            nxt = planner.take_pending()
            continue
        ok_b, why_b, match = judge_bench(d, b, ref_crc, lock_ev["iterations"])
        if rc != 0 or not ok_b:
            log(f"B={b}: FAIL rc={rc} why={why_b} tail={(o or '')[-300:]}")
            points.append({"batch": b, "ok": False, "rc": rc, "why": why_b, "crc_match": match, "runs_s": [],
                           "vram_peak_mib": vr.get("peak_proc", 0), "cases_per_s": 0.0, "speedup_vs_serial": 0.0,
                           "vram_pct_total": 0.0})
            break
        med = float(d["median_s"])
        per_case = med / b
        # R6 P4-2: gate scoring uses ONLY PID-attributed VRAM; no attributed sample scores 0 MiB (fails the VRAM gate).
        # Whole-card memory is diagnostic evidence only (vram_peak_card_mib / vram_card_pct_total), never a fallback.
        vpk = vr["peak_proc"] if is_exact_int(vr.get("peak_proc")) and vr["peak_proc"] > 0 else 0
        pt = {"batch": b, "ok": True, "rc": 0, "executor": ex_, "mapping": mp_, "median_s": med, "min_s": float(d["min_s"]), "max_s": float(d["max_s"]),
              "runs_s": [float(x) for x in d["runs_s"]], "per_case_s": per_case, "cases_per_s": b / med,
              "speedup_vs_serial": serial_wall / per_case, "crc_match": match, "crc_mismatches": b - match,
              "iterations_per_case": lock_ev["iterations"], "arena_bytes": d.get("arena_bytes"),
              "arena_mib": (d.get("arena_bytes") or 0) / MIB, "vram_peak_mib": vpk, "vram_peak_card_mib": vr["peak_card"],
              "vram_idle_mib": vr["idle"], "vram_pct_total": 100.0 * vpk / info["total_mib"],
              "vram_card_pct_total": 100.0 * vr["peak_card"] / info["total_mib"], "vram_samples": vr["samples"],
              "workers": d.get("workers"), "blocks": d.get("blocks"), "smem_bytes": d.get("smem_bytes"),
              "ns_per_pt_sweep": d.get("ns_per_pt_sweep"), "process_wall_s": wall, "run_index": len(run_order) - 1}
        points.append(pt)
        log(f"B={b:4d}: {med:8.3f} s  {pt['cases_per_s']:8.2f} cases/s  x{pt['speedup_vs_serial']:7.1f} vs serial  "
            f"VRAM {vpk:6d} MiB ({pt['vram_pct_total']:.1f}%)  crc {match}/{b}  [{ex_}/{mp_}]")
    points.sort(key=lambda p: p["batch"])   # receipts / tables list the points by batch; run_order keeps the execution order
    return {"gpu": info, "lockstep": lock_ev, "points": points, "capacity_refusals": capacity, "deadline_stop_batch": deadline_stop,
            "run_order": run_order, "ok": bool(points) and all(p["ok"] for p in points)}


def git_head(root):
    rc, head = run(["git", "-C", root, "rev-parse", "HEAD"], timeout=30)
    return head.strip() if rc == 0 and re.fullmatch(r"[0-9a-f]{40}", head.strip()) else None


def tool_identity(a):
    """the code identity of this run: git HEAD + dirty flag of --root, this tool's sha256 NOW (vs at import) + binaries"""
    rc2, dirty = run(["git", "-C", a.root, "status", "--porcelain", "--untracked-files=no"], timeout=30)

    def opt_sha(p):
        return sha256(p) if os.path.isfile(p) else None
    return {"git_head": git_head(a.root), "git_dirty": bool(dirty.strip()) if rc2 == 0 else None,
            "tool_sha256": sha256(THIS), "tool_sha256_at_import": TOOL_SHA256_AT_IMPORT,
            "tool_in_root": os.path.realpath(THIS) == os.path.realpath(os.path.join(a.root, "tools", "bench_hero_vram.py")),
            "m1pos_bench_sha256": opt_sha(os.path.join(a.build, "m1pos_bench")),
            "m1pos_lockstep_sha256": opt_sha(os.path.join(a.build, "m1pos_lockstep")),
            "utc": utc()}


def judge_identity(start, end=None, inner=None):
    """clean immutable snapshot: a clean checkout (git_dirty is False), this tool file is the committed one (inside --root)
    and is the code that runs (sha now == sha at import), and nothing changed between start, the locked GPU child and
    the end"""
    why = []
    for nm, d in (("start", start), ("end", end)):
        if d is None:
            continue
        if not isinstance(d, dict):
            why.append(f"{nm}: no identity")
            continue
        if d.get("git_dirty") is not False:
            why.append(f"{nm}: git_dirty={d.get('git_dirty')!r}")
        if not (isinstance(d.get("git_head"), str) and re.fullmatch(r"[0-9a-f]{40}", d["git_head"])):
            why.append(f"{nm}: git_head")
        if d.get("tool_in_root") is not True:
            why.append(f"{nm}: tool not inside --root")
        if not (isinstance(d.get("tool_sha256"), str) and d.get("tool_sha256") == d.get("tool_sha256_at_import")):
            why.append(f"{nm}: tool_sha256 changed since import")
    if isinstance(start, dict) and isinstance(end, dict):
        for k in ("git_head", "tool_sha256", "tool_sha256_at_import", "m1pos_bench_sha256", "m1pos_lockstep_sha256"):
            if start.get(k) != end.get(k):
                why.append(f"{k} differs start/end")
    if inner is not None and isinstance(start, dict):
        if not (isinstance(inner, dict) and inner.get("tool_sha256") == start.get("tool_sha256")
                and inner.get("git_head") == start.get("git_head") and inner.get("lock_held") is True):
            why.append("locked GPU child identity differs / lock not held")
    return not why, why


# ---------------------------------------------------------------- selftest
def selftest():
    res = []

    def probe(name, ok):
        res.append((name, bool(ok)))

    good_l = {"ok": True, "sweep_ac2_diffs": 0, "final_ac2_diffs": 0, "final_compda_diffs": 0, "iter_conv_diffs": 0,
              "iterations": 18, "sweeps_checked": 72, "final_ac2_crc32": "deadbeef"}
    probe("lockstep.good", judge_lockstep(good_l, 18)[0])
    probe("lockstep.diff_refused", not judge_lockstep(dict(good_l, sweep_ac2_diffs=1), 18)[0])
    probe("lockstep.bool_as_int_refused", not judge_lockstep(dict(good_l, final_ac2_diffs=False), 18)[0])
    probe("lockstep.iters_mismatch_refused", not judge_lockstep(dict(good_l, iterations=17, sweeps_checked=68), 18)[0])
    probe("lockstep.no_serial_iters_refused", not judge_lockstep(good_l, None)[0])
    probe("lockstep.bad_crc_refused", not judge_lockstep(dict(good_l, final_ac2_crc32="DEADBEEF"), 18)[0])
    gb = {"ok": True, "batch": 4, "fp_profile": "strict", "backend": "cuda", "case_ac2_crc32": ["deadbeef"] * 4,
          "case_iters": [18] * 4, "median_s": 1.0, "min_s": 0.9, "max_s": 1.1, "runs_s": [1.0, 0.9, 1.1]}
    probe("bench.good", judge_bench(gb, 4, "deadbeef", 18)[0])
    probe("bench.one_crc_mismatch_refused", not judge_bench(dict(gb, case_ac2_crc32=["deadbeef"] * 3 + ["00000000"]), 4, "deadbeef", 18)[0])
    probe("bench.short_list_refused", not judge_bench(dict(gb, case_ac2_crc32=["deadbeef"] * 3), 4, "deadbeef", 18)[0])
    probe("bench.prod_refused", not judge_bench(dict(gb, fp_profile="prod"), 4, "deadbeef", 18)[0])
    probe("bench.cpu_refused", not judge_bench(dict(gb, backend="cpu"), 4, "deadbeef", 18)[0])
    probe("bench.iters_refused", not judge_bench(dict(gb, case_iters=[18, 18, 18, 17]), 4, "deadbeef", 18)[0])
    probe("bench.zero_time_refused", not judge_bench(dict(gb, median_s=0.0), 4, "deadbeef", 18)[0])
    probe("bench.bool_time_refused", not judge_bench(dict(gb, min_s=True), 4, "deadbeef", 18)[0])
    probe("bench.batch_mismatch_refused", not judge_bench(gb, 8, "deadbeef", 18)[0])
    for txt, nm in (('{"a":1,"a":2}', "dup_keys"), ('{"a":NaN}', "nan"), ('{"a":1e309}', "inf")):
        try:
            loads_strict(txt)
            probe(f"strict_json.{nm}_refused", False)
        except (ValueError, StrictError):
            probe(f"strict_json.{nm}_refused", True)
    # S6 planner: 100 MiB/case + 300 MiB fixed on an 11264 MiB card, target 0.88: 1, calibration 8, then the saturated B,
    # then the doubling fill points below it, ascending
    want_max = int((0.88 * 11264 - 300) // 100)
    pl, pts, seq = HeroPlanner(11264, 0.88, 4096), [], []
    for _ in range(40):
        b = pl.next(pts)
        if b is None:
            break
        seq.append(b)
        pts.append({"batch": b, "vram_peak_mib": 300 + 100 * b})
    probe("s6.saturated_runs_right_after_b1_and_calibration", seq[:3] == [1, 8, want_max] and 300 + 100 * want_max <= 0.88 * 11264)
    probe("s6.fill_points_after_saturated_ascending", seq[3:] == [2, 4, 16, 32, 64] and len(seq) == len(set(seq)))
    pl, pts, seq2 = HeroPlanner(11264, 0.88, 50), [], []
    while len(seq2) < 40:
        b = pl.next(pts)
        if b is None:
            break
        seq2.append(b)
        pts.append({"batch": b, "vram_peak_mib": 300 + 100 * b})
    probe("s6.planner_respects_bmax", seq2[:3] == [1, 8, 50] and max(seq2) == 50)
    probe("s6.fixed_list_largest_second", order_fixed([1, 8, 128]) == [1, 128, 8] and order_fixed([128, 1, 8, 32, 8]) == [1, 128, 8, 32]
          and order_fixed([4]) == [4])
    # S6 + S7 through bench_sweep itself (fake device: VRAM 300 + 100 B MiB; graph/hybrid admission refuses B > 60 with rc 2,
    # queue/cta fails with a LATE device OOM (rc 1) above B = 85): the saturated point runs third, an OOM with any exit code
    # is a capacity limit (retried lower, never a FAIL), the receipt lists the points sorted by batch
    def fake_attempt(ex_, mp_, b, bj, calls=[]):
        calls.append((ex_, b))
        if ex_ == "graph" and b > 60:
            return 2, f"create_m1pos failed: arena needs {b * 100} B but the budget is {60 * 100} B", None, 0.1, {}
        if b > 85:
            return 2, "create_m1pos failed: arena allocation of 99 B failed: cudaErrorMemoryAllocation (out of memory)", None, 0.1, {}
        d = {"ok": True, "batch": b, "fp_profile": "strict", "backend": "cuda", "case_ac2_crc32": ["deadbeef"] * b,
             "case_iters": [18] * b, "median_s": 0.1 * b, "min_s": 0.1 * b, "max_s": 0.1 * b, "runs_s": [0.1 * b]}
        return 0, "", d, 0.1 * b, {"peak_proc": 300 + 100 * b, "peak_card": 300 + 100 * b, "samples": 3, "idle": 0}
    na = argparse.Namespace(batches=None, vram_target=0.88, bmax=4096, cap_probes=3, deadline=0.0, warmup=1, runs=2,
                            chain=[("graph", "hybrid"), ("queue", "cta")], calib_batch=8)
    g = bench_sweep(na, {"total_mib": 11264}, {"serial_wall_s": 20.0}, {"iterations": 18}, "deadbeef", "c", "/nonexistent",
                    "bench", lambda m: None, attempt=fake_attempt)
    ro, bs = g["run_order"], [p["batch"] for p in g["points"]]
    probe("s6.sweep_saturated_attempt_third", ro[:3] == [1, 8, want_max])
    probe("s7.typed_oom_rc2_is_capacity_not_fail", g["ok"] is True and all(p["ok"] for p in g["points"])
          and any(c["rc"] == 2 and c["fallback"] is None and "MemoryAllocation" in c["message"] for c in g["capacity_refusals"]))
    probe("s7.saturated_retried_lower_until_it_fits", max(bs) <= 85 and max(bs) > 60 and
          [p["executor"] for p in g["points"] if p["batch"] == max(bs)] == ["queue"])
    probe("s6.receipt_points_sorted_by_batch", bs == sorted(bs) and bs[0] == 1 and ro != sorted(ro))
    na2 = argparse.Namespace(**dict(vars(na), batches="1,8,128"))
    g2 = bench_sweep(na2, {"total_mib": 11264}, {"serial_wall_s": 20.0}, {"iterations": 18}, "deadbeef", "c", "/nonexistent",
                     "bench", lambda m: None, attempt=fake_attempt)
    probe("s6.fixed_list_runs_largest_second_and_survives_capacity", g2["run_order"] == [1, 128, 8] and
          [p["batch"] for p in g2["points"]] == [1, 8] and g2["ok"] is True and g2["capacity_refusals"])
    # A6 (Pass-1 Sol): only a clean rc 2 with a typed OOM / budget refusal is capacity; every fault stays FATAL
    cap_ok = {
        "budget_refusal": (2, None, "create_m1pos failed: arena needs 6592090880 B but the budget is 6447174656 B", False),
        "free_vram_refusal": (2, None, "create_m1pos failed: arena needs 9 B but the budget is 8 B\n", False),
        "typed_oom": (2, None, "create_m1pos failed: arena allocation of 235672192 B failed: cudaErrorMemoryAllocation (out of memory)",
                      False)}
    cap_fatal = {
        "invalid_value": (2, None, "create_m1pos failed: arena allocation of 235672192 B failed: cudaErrorInvalidValue (invalid argument)",
                          False),
        "untyped_alloc_failure": (2, None, "create_m1pos failed: arena allocation of 235672192 B failed", False),
        "illegal_address": (2, None, "solve failed: cudaErrorIllegalAddress (an illegal memory access was encountered)", False),
        "oom_plus_illegal_address": (2, None, "solve failed: cudaErrorMemoryAllocation\nsolve failed: cudaErrorIllegalAddress", False),
        "sigsegv_neg": (-11, None, "create_m1pos failed: arena allocation of 9 B failed: cudaErrorMemoryAllocation", False),
        "sigsegv_timeout_wrapped": (139, None, "create_m1pos failed: arena needs 9 B but the budget is 8 B", False),
        "sigabrt": (134, None, "create_m1pos failed: arena allocation of 9 B failed: cudaErrorMemoryAllocation", False),
        "segv_text_rc2": (2, None, "create_m1pos failed: arena needs 9 B but the budget is 8 B\nSegmentation fault", False),
        "rc1": (1, None, "create_m1pos failed: arena allocation of 9 B failed: cudaErrorMemoryAllocation", False),
        "timeout_124": (124, None, "create_m1pos failed: arena needs 9 B but the budget is 8 B", False),
        "rc_bool": (True, None, "create_m1pos failed: arena needs 9 B but the budget is 8 B", False),
        "malformed_json_present": (2, None, "create_m1pos failed: arena needs 9 B but the budget is 8 B", True),
        "json_parsed": (2, {"ok": True}, "create_m1pos failed: arena needs 9 B but the budget is 8 B", False),
        "generic_out_of_memory_text": (2, None, "out of memory", False),
        "cuda_driver_oom_text": (2, None, "CUDA_ERROR_OUT_OF_MEMORY", False),
        "nonfinite": (2, None, "solve failed: nonfinite AC2", False)}
    for k, (rc_, d_, o_, js_) in cap_ok.items():
        probe(f"a6.capacity.{k}", is_capacity_failure(rc_, d_, o_, json_present=js_) is True)
    for k, (rc_, d_, o_, js_) in cap_fatal.items():
        probe(f"a6.fatal.{k}", is_capacity_failure(rc_, d_, o_, json_present=js_) is False)
    # A6 through bench_sweep: an InvalidValue allocation failure, a SIGSEGV and a malformed JSON at the saturated B are FATAL
    for k, ret in (("invalid_value", (2, "create_m1pos failed: arena allocation of 9 B failed: cudaErrorInvalidValue", None)),
                   ("sigsegv", (-11, "create_m1pos failed: arena allocation of 9 B failed: cudaErrorMemoryAllocation", None)),
                   ("illegal_access", (2, "solve failed: cudaErrorIllegalAddress (an illegal memory access was encountered)", None))):
        def fa(ex_, mp_, b, bj, ret=ret):
            if b > 60:
                return ret[0], ret[1], ret[2], 0.1, {"peak_proc": 0, "peak_card": 0, "samples": 0, "idle": 0}
            return fake_attempt(ex_, mp_, b, bj)
        gk = bench_sweep(na, {"total_mib": 11264}, {"serial_wall_s": 20.0}, {"iterations": 18}, "deadbeef", "c", "/nonexistent",
                         "bench", lambda m: None, attempt=fa)
        probe(f"a6.sweep_{k}_is_fatal_not_capacity", gk["ok"] is False and not gk["capacity_refusals"])
    with tempfile.TemporaryDirectory(prefix="swg_hero_a6_") as tdj:
        def fm(ex_, mp_, b, bj):
            if b > 60:
                with open(bj, "w") as f:
                    f.write('{"ok": true, "batch": ')   # truncated JSON written by a crashing bench
                return 2, "create_m1pos failed: arena needs 9 B but the budget is 8 B", None, 0.1, {"peak_proc": 0, "peak_card": 0,
                                                                                                    "samples": 0, "idle": 0}
            return fake_attempt(ex_, mp_, b, bj)
        gm = bench_sweep(na, {"total_mib": 11264}, {"serial_wall_s": 20.0}, {"iterations": 18}, "deadbeef", "c", tdj,
                         "bench", lambda m: None, attempt=fm)
        probe("a6.sweep_malformed_json_is_fatal_not_capacity", gm["ok"] is False and not gm["capacity_refusals"])
    s = summarize([{"batch": 1, "cases_per_s": 2.0, "speedup_vs_serial": 30.0, "vram_peak_mib": 400, "vram_pct_total": 3.5,
                    "runs_s": [0.5] * 3, "crc_match": 1},
                   {"batch": 64, "cases_per_s": 20.0, "speedup_vs_serial": 300.0, "vram_peak_mib": 9000, "vram_pct_total": 80.0,
                    "runs_s": [3.2] * 3, "crc_match": 64}], 15.0, 11264)
    probe("summary.peak_and_gain", s["peak_throughput_batch"] == 64 and abs(s["batch_gain_vs_b1"] - 10.0) < 1e-12 and
          s["crc_mismatches_total"] == 0 and s["total_cases_solved_timed"] == 195)
    with tempfile.TemporaryDirectory(prefix="swg_hero_selftest_") as td:
        rcpt = {"schema": SCHEMA, "pass": True, "case": "haringvliet01", "gpu": {"arch": "sm_61"},
                "lockstep": dict(good_l, mode="savepoint"), "serial": {"outputs_sha256": {"swg_final.hot": "1" * 64}},
                "capsule": {"sha256": "2" * 64}}
        pre = {"serial_outputs_sha256": {"swg_final.hot": "1" * 64}, "capsule_sha256": "2" * 64}
        rp = os.path.join(td, "r.json")

        def inh(r, pr=pre, case="haringvliet01"):
            with open(rp, "w", encoding="utf-8") as f:
                json.dump(r, f)
            return inherit_reference(rp, pr, case)[0]
        probe("inherit.good", (inh(rcpt) or {}).get("final_ac2_crc32") == "deadbeef")
        probe("inherit.serial_bytes_differ_refused", inh(rcpt, dict(pre, serial_outputs_sha256={"swg_final.hot": "3" * 64})) is None)
        probe("inherit.capsule_differs_refused", inh(rcpt, dict(pre, capsule_sha256="4" * 64)) is None)
        probe("inherit.failed_receipt_refused", inh(dict(rcpt, **{"pass": False})) is None)
        probe("inherit.chained_inheritance_refused", inh(dict(rcpt, lockstep=dict(good_l, mode="inherited"))) is None)
        probe("inherit.other_case_refused", inh(rcpt, case="refrac") is None)
    # A1: clean immutable snapshot identity (start / end / locked child)
    idg = {"git_head": "a" * 40, "git_dirty": False, "tool_sha256": "1" * 64, "tool_sha256_at_import": "1" * 64, "tool_in_root": True,
           "m1pos_bench_sha256": "2" * 64, "m1pos_lockstep_sha256": "3" * 64}
    inner = {"tool_sha256": "1" * 64, "git_head": "a" * 40, "lock_held": True}
    probe("identity.clean_good", judge_identity(idg, dict(idg), inner)[0])
    probe("identity.dirty_refused", not judge_identity(dict(idg, git_dirty=True))[0])
    probe("identity.dirty_unknown_refused", not judge_identity(dict(idg, git_dirty=None))[0])
    probe("identity.dirty_at_end_refused", not judge_identity(idg, dict(idg, git_dirty=True))[0])
    probe("identity.tool_edited_after_import_refused", not judge_identity(dict(idg, tool_sha256="9" * 64))[0])
    probe("identity.tool_outside_root_refused", not judge_identity(dict(idg, tool_in_root=False))[0])
    probe("identity.head_moved_refused", not judge_identity(idg, dict(idg, git_head="b" * 40))[0])
    probe("identity.tool_changed_start_end_refused",
          not judge_identity(idg, dict(idg, tool_sha256="9" * 64, tool_sha256_at_import="9" * 64))[0])
    probe("identity.bench_binary_changed_refused", not judge_identity(idg, dict(idg, m1pos_bench_sha256="8" * 64))[0])
    probe("identity.no_head_refused", not judge_identity(dict(idg, git_head=None))[0])
    probe("identity.locked_child_other_code_refused", not judge_identity(idg, dict(idg), dict(inner, tool_sha256="7" * 64))[0])
    probe("identity.locked_child_without_lock_refused", not judge_identity(idg, dict(idg), dict(inner, lock_held=False))[0])
    # A1: GPU idle under the lock (desktop compositor tolerated, E20; any other compute process refused)
    probe("idle.desktop_only_ok", judge_idle([["11", "/usr/bin/gjs", "136"], ["12", "ptyxis", "20"]])[0])
    probe("idle.empty_ok", judge_idle([])[0])
    probe("idle.foreign_refused", not judge_idle([["11", "/usr/bin/gjs", "136"], ["99", "/x/m1pos_bench", "1100"]])[0])
    # R3 A1: verbatim .39 pre-run rows (pre_run_nvidia_smi_220354Z.txt, user path sanitized) -> desktop GPU children
    v39 = [
        ['9602', '/opt/Signal/signal-desktop --type=gpu-process --gpu-recent-crash-count=0 --ozone-platform=wayland --render-node-override=/dev/dri/renderD128 --enable-crash-reporter=47264743-0c54-4076-ad73-d93c6a058236?no_channel --user-data-dir=/home/u/.config/Signal --gpu-preferences=YAAAAAAAAAAgAQAEAAAAAAAAAAAAAGAASAAAAAAAAAABAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAMAAAAAAAAAAwAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAMAAAAAQAAAAAAAAAAAAAACAAAAAAAAAAIAAAAAAAAAA== --shared-files --field-trial-handle=3?i?10209769716781767198?17931577151913641901?262144 --enable-features=GlobalShortcutsPortalPreferredTrigger?PdfUseShowSaveFilePicker --disable-features=DropInputEventsWhilePaintHolding?HardwareMediaKeyHandling?LocalNetworkAccessChecks?ScreenAIOCREnabled?SpareRendererForSitePerProcess?TraceSiteInstanceGetProcessCreation --variations-seed-version --pseudonymization-salt-handle=7?i?9979112460247938666?9355585777857172961?4 --trace-process-track-uuid=3190708988185955192', '146'],
        ['2189130', '/opt/google/chrome/chrome --type=gpu-process --gpu-recent-crash-count=0 --ozone-platform=wayland --render-node-override=/dev/dri/renderD128 --crashpad-handler-pid=2189073 --enable-crash-reporter=? --change-stack-guard-on-fork=enable --gpu-preferences=YAAAAAAAAACgAACBAAAAAAAAAAAAAGAASAAAAAAAAAABAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAMAAAAAAAAAAwAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAMAAAAAQAAAAAAAAAAAAAACAAAAAAAAAAIAAAAAAAAAA== --shared-files --metrics-shmem-handle=4?i?6267643779640128381?16822666736912822942?262144 --field-trial-handle=3?i?6266631906381440202?6346086632712906343?262144 --variations-seed-version=20261204-170053.232000-production --pseudonymization-salt-handle=7?i?15768786472885355456?1130005469908718941?4 --trace-process-track-uuid=3190708988185955192', '344'],
        ['2216887', '/usr/lib/claude-desktop/claude-desktop --type=gpu-process --gpu-recent-crash-count=0 --ozone-platform=wayland --render-node-override=/dev/dri/renderD128 --crashpad-handler-pid=2216831 --enable-crash-reporter=6ee187a9-cd64-41f6-bab2-66340ebf2865?no_channel --user-data-dir=/home/u/.config/Claude --gpu-preferences=YAAAAAAAAAAgAQAEAAAAAAAAAAAAAGAASAAAAAAAAAABAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAMAAAAAAAAAAwAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAMAAAAAQAAAAAAAAAAAAAACAAAAAAAAAAIAAAAAAAAAA== --shared-files --field-trial-handle=3?i?8561860509556701046?17599975809232255609?262144 --enable-features=DocumentPolicyIncludeJSCallStacksInCrashReports?GlobalShortcutsPortal?GlobalShortcutsPortalPreferredTrigger?IsolatesPriorityUseProcessPriority?PdfUseShowSaveFilePicker --disable-features=BackForwardCache?DocumentIsolationPolicy?DocumentPictureInPictureAPI?DropInputEventsWhilePaintHolding?FileSystemAccessLocal?LocalNetworkAccessChecks?ScreenAIOCREnabled?SharedWorkerExtendedLifetime?SpareRendererForSitePerProcess?TraceSiteInstanceGetProcessCreation --variations-seed-version --pseudonymization-salt-handle=7?i?9292526631651188918?14817980816974839037?4 --trace-process-track-uuid=3190708988185955192 --disable-logging', '480'],
    ]
    ok39, f39, d39 = judge_idle(v39)
    probe("idle.v39_verbatim_desktop_ok", ok39 and not f39 and len(d39) == 3
          and all(e["wayland_gpu_process"] is True and "/home/u/" not in json.dumps(e) for e in d39)
          and [e["exe"] for e in d39] == ["/opt/Signal/signal-desktop", "/opt/google/chrome/chrome",
                                          "/usr/lib/claude-desktop/claude-desktop"])
    probe("idle.receipt_never_leaks_home",
          "/home/u/" not in json.dumps(judge_idle([["99", "/home/u/b/m1pos_bench --batch 8", "5"]])))
    W = " --type=gpu-process --ozone-platform=wayland --render-node-override=/dev/dri/renderD128"
    probe("idle.chrome_headless_refused", not judge_idle([["21", "/opt/google/chrome/chrome --headless" + W, "344"]])[0])
    probe("idle.chrome_headless_new_refused",
          not judge_idle([["21", "/opt/google/chrome/chrome --headless=new --type=gpu-process --ozone-platform=wayland", "344"]])[0])
    probe("idle.chrome_remote_debugging_refused",
          not judge_idle([["21", "/opt/google/chrome/chrome --remote-debugging-port=9222" + W, "344"]])[0]
          and not judge_idle([["21", "/opt/google/chrome/chrome --remote-debugging-pipe" + W, "344"]])[0])
    probe("idle.chrome_no_display_flag_refused", not judge_idle([["21", "/opt/google/chrome/chrome --type=gpu-process", "344"]])[0])
    probe("idle.chrome_x11_ok", judge_idle([["21", "/opt/google/chrome/chrome --type=gpu-process --ozone-platform=x11", "344"]])[0])
    probe("idle.chrome_nonsystem_prefix_refused",
          not judge_idle([["21", "/tmp/chrome --type=gpu-process --ozone-platform=wayland", "344"]])[0]
          and not judge_idle([["21", "/home/u/chrome --type=gpu-process --ozone-platform=wayland", "344"]])[0])
    probe("idle.chrome_space_in_exe_refused",
          not judge_idle([["21", "/opt/my dir/chrome --type=gpu-process --ozone-platform=wayland", "344"]])[0])
    probe("idle.chrome_without_gpu_process_refused",
          not judge_idle([["21", "/opt/google/chrome/chrome --type=renderer --ozone-platform=wayland", "344"]])[0])
    probe("idle.gjs_script_refused", not judge_idle([["11", "/usr/bin/gjs /tmp/script.js", "136"]])[0])
    probe("idle.gjs_argv_refused", not judge_idle([["11", "gjs -c print(1)", "136"]])[0]
          and not judge_idle([["11", "/usr/bin/gjs -m /tmp/compute.js", "136"]])[0])
    probe("idle.gjs_nonsystem_path_refused", not judge_idle([["11", "/tmp/gjs", "136"]])[0])
    probe("idle.extra_column_refused", not judge_idle([["11", "/usr/bin/gjs", "136", "extra"]])[0])
    probe("idle.non_integer_memory_refused", not judge_idle([["11", "/usr/bin/gjs", "N/A"]])[0]
          and not judge_idle([["11", "/usr/bin/gjs", "[Not Supported]"]])[0] and not judge_idle([["11", "/usr/bin/gjs", "-1"]])[0])
    probe("idle.non_integer_pid_refused", not judge_idle([["x", "/usr/bin/gjs", "136"]])[0])
    probe("idle.whitespace_path_foreign",
          not judge_idle([["99", "/tmp/my dir/m1pos_bench --batch 8", "500"]])[0])
    probe("idle.chromium_without_gpu_process_flag_refused",
          not judge_idle([["21", "/opt/google/chrome/chrome --headless", "344"]])[0])
    probe("idle.foreign_argv_with_slashes_refused",
          (not judge_idle([["99", "/tmp/b/m1pos_bench /tmp/x/cap.swgc --json /tmp/o.json", "900"]])[0]
           and proc_exe_name("/tmp/b/m1pos_bench /tmp/x/cap.swgc --json /tmp/o.json") == "m1pos_bench"))
    # R4 P2-1: Sol Pass-2 refusal fixtures
    probe("idle.r4_enable_automation_refused",
          not judge_idle([["21", "/opt/google/chrome/chrome --enable-automation --type=gpu-process --ozone-platform=wayland", "344"]])[0])
    probe("idle.r4_render_node_alone_invalid_refused",
          not judge_idle([["21", "/opt/google/chrome/chrome --type=gpu-process --render-node-override=/dev/dri/renderDinvalid", "344"]])[0])
    probe("idle.r4_render_node_alone_valid_refused",
          not judge_idle([["21", "/opt/google/chrome/chrome --type=gpu-process --render-node-override=/dev/dri/renderD128", "344"]])[0])
    probe("idle.r4_wayland_plus_invalid_render_node_refused",
          not judge_idle([["21", "/opt/google/chrome/chrome --type=gpu-process --ozone-platform=wayland "
                                 "--render-node-override=/dev/dri/renderDinvalid", "344"]])[0])
    probe("idle.r4_dotdot_traversal_refused",
          not judge_idle([["21", "/opt/../../tmp/chrome --type=gpu-process --ozone-platform=wayland", "344"]])[0]
          and not judge_idle([["21", "/opt/./google/chrome/chrome --type=gpu-process --ozone-platform=wayland", "344"]])[0]
          and not judge_idle([["21", "/opt//google/chrome/chrome --type=gpu-process --ozone-platform=wayland", "344"]])[0])
    probe("idle.r4_test_type_webdriver_refused",
          not judge_idle([["21", "/opt/google/chrome/chrome --test-type" + W, "344"]])[0]
          and not judge_idle([["21", "/opt/google/chrome/chrome --test-type=browser" + W, "344"]])[0]
          and not judge_idle([["21", "/opt/google/chrome/chrome --webdriver-port=1" + W, "344"]])[0]
          and not judge_idle([["21", "/opt/google/chrome/chrome --remote-debugging-port" + W, "344"]])[0])
    probe("idle.r4_v39_verbatim_still_ok", judge_idle(v39)[0])
    # R5 P3-1: path-bearing compositor names are normalized and prefix-checked BEFORE the DESKTOP_APPS lookup
    probe("idle.r5_compositor_traversal_refused", not judge_idle([["21", "/opt/../../tmp/gjs", "344"]])[0])
    probe("idle.r5_compositor_tmp_refused", not judge_idle([["21", "/tmp/gjs", "344"]])[0])
    probe("idle.r5_compositor_other_unnormalized_refused",
          not judge_idle([["21", "/usr/bin/../../tmp/gjs", "344"]])[0] and not judge_idle([["21", "/usr//bin/gjs", "344"]])[0]
          and not judge_idle([["21", "/usr/bin/./gjs", "344"]])[0] and not judge_idle([["21", "./gjs", "344"]])[0]
          and not judge_idle([["21", "../usr/bin/gjs", "344"]])[0])
    probe("idle.r5_compositor_system_path_ok", judge_idle([["21", "/usr/bin/gjs", "136"]])[0])
    probe("idle.r5_compositor_bare_name_ok", judge_idle([["12", "ptyxis", "20"]])[0]
          and judge_idle([["12", "gnome-shell", "20"]])[0] and not judge_idle([["12", "ptyxis --x", "20"]])[0])
    probe("idle.r5_v39_verbatim_still_ok", judge_idle(v39)[0] and len(judge_idle(v39)[2]) == 3)
    # R5 P3-2: loss-free CSV parsing of process_name (commas and spaces kept verbatim)
    raw = "42, /tmp/build, local/m1pos_bench --flag a, b, 1000"
    probe("smi.r5_csv_process_name_verbatim",
          parse_apps_csv_line(raw) == ["42", "/tmp/build, local/m1pos_bench --flag a, b", "1000"]
          and parse_apps_csv_line("11, /usr/bin/gjs, 136") == ["11", "/usr/bin/gjs", "136"]
          and parse_apps_csv_line("12, my  app , 20") == ["12", "my  app ", "20"])
    probe("smi.r5_csv_parsed_row_refused_by_idle", not judge_idle([parse_apps_csv_line(raw)])[0])
    probe("smi.r5_csv_malformed_lines_refused",
          not judge_idle([parse_apps_csv_line("42 /usr/bin/gjs 136")])[0]
          and not judge_idle([parse_apps_csv_line("42, /usr/bin/gjs")])[0])
    # R5 P3-2: PID-tree attribution (rows are pure integers; names never consulted)
    pmap = {400: 1, 500: 400, 501: 500, 999: 1, 1000: 999}
    probe("sampler.r5_descendant_pids", descendant_pids(400, pmap) == {400, 500, 501}
          and descendant_pids(999, pmap) == {999, 1000} and descendant_pids(None, pmap) == set()
          and descendant_pids(True, pmap) == set())
    probe("sampler.r5_sum_vram_for_pids",
          sum_vram_for_pids([["500", "1000"], ["999", "8000"]], {400, 500, 501}) == 1000
          and sum_vram_for_pids([["500", "N/A"], ["500"], "junk", ["500", "-5"], ["500", "1", "2"]], {500}) == 0)

    def one_poll(rows, root=400):
        vs = VramSampler(root_pid=root, poll=lambda: ([["9500"]], rows), pids=lambda: descendant_pids(root, pmap))
        vs.poll_once()
        return vs.peak_proc, vs.peak_card
    probe("sampler.r5_unrelated_pid_never_counted",
          one_poll([["500", "1000"], ["999", "8000"]]) == (1000, 9500))
    vs0 = VramSampler(poll=lambda: ([["9500"]], [["500", "1000"]]))
    vs0.poll_once()
    probe("sampler.r5_no_root_counts_nothing", vs0.peak_proc == 0 and vs0.peak_card == 9500)
    with tempfile.TemporaryDirectory(prefix="swg_hero_r5_") as td:
        marker = os.path.join(td, "child.pid")
        p = subprocess.Popen(["sh", "-c", f'sleep 2 & echo $! > "{marker}"; wait'], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            t0 = time.time()
            while not (os.path.exists(marker) and open(marker).read().strip()) and time.time() - t0 < 5:
                time.sleep(0.02)
            kid = int(open(marker).read().strip())
            live = descendant_pids(p.pid)
            probe("sampler.r5_live_subprocess_tree", p.pid in live and kid in live and os.getpid() not in live)
        finally:
            p.kill()
            p.wait()
        rc, out, wall, vs = run_sampled(["sh", "-c", "sleep 0.1; echo ok"], 10,
                                        VramSampler(poll=lambda: ([["100"]], []), period=0.01))
        probe("sampler.r5_run_sampled_live", rc == 0 and out.strip() == "ok" and vs.samples >= 1 and vs.root_pid > 0)
        rc2, _o2, _w2, _v2 = run_sampled(["sh", "-c", "sleep 5"], 0.2, VramSampler(poll=lambda: ([], []), period=0.01))
        probe("sampler.r5_run_sampled_timeout_killed", rc2 == 124)
        # R6 P4-1 (Sol Pass-4 #1, fail-first): a TERM-ignoring workload (plus a setsid grandchild) that keeps stdout open,
        # inner timeout 0.15 s, outer 0.4 s, run through bench_attempt itself (stubbed nvidia-smi): rc 124 in < 1.5 s and
        # every workload PID gone. Before R6 the runner blocked in an unbounded communicate() until the fixture killed it.
        wl, pidf = os.path.join(td, "m1pos_bench_ignore_term"), os.path.join(td, "wl.pids")
        with open(wl, "w") as f:
            f.write(f"#!{sys.executable} -I\n"
                    "import os, signal, sys, time\n"
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    "k = os.fork()\n"
                    "if k == 0:\n"
                    "    os.setsid()\n"
                    "    time.sleep(30)\n"
                    "    os._exit(0)\n"
                    "with open(sys.argv[1] + '.tmp', 'w') as f:\n"
                    "    f.write('%d %d' % (os.getpid(), k))\n"
                    "os.rename(sys.argv[1] + '.tmp', sys.argv[1])\n"
                    "print('started', flush=True)\n"
                    "time.sleep(30)\n")
        os.chmod(wl, 0o755)
        smi_saved = globals()["smi"]
        globals()["smi"] = lambda query, kind="gpu": [] if kind == "apps" else [["100"]]
        try:
            ta = argparse.Namespace(run_timeout=0.15, outer_timeout=0.4, warmup=0, runs=1)
            t0 = time.time()
            rc4, o4, _d4, _w4, vr4 = bench_attempt(wl, pidf, "queue", "cta", 1, ta, os.path.join(td, "wl.json"))
            dt4 = time.time() - t0
        finally:
            globals()["smi"] = smi_saved
        wpids = [int(x) for x in open(pidf).read().split()] if os.path.exists(pidf) else []

        def gone(pid, wait=0.5):
            t_end = time.time() + wait
            while True:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    return True
                if not pid_alive(pid) or time.time() > t_end:
                    return not pid_alive(pid)
                time.sleep(0.01)
        probe("timeout.r6_term_ignoring_tree_bounded", rc4 == 124 and dt4 < 1.5 and "started" in o4 and len(wpids) == 2)
        probe("timeout.r6_workload_and_setsid_grandchild_dead", len(wpids) == 2 and all(gone(q) for q in wpids))
        try:
            os.kill(wpids[0], 0)
            probe("timeout.r6_workload_pid_lookup_error", False)
        except ProcessLookupError:
            probe("timeout.r6_workload_pid_lookup_error", True)
        except (IndexError, PermissionError):
            probe("timeout.r6_workload_pid_lookup_error", False)
        for q in wpids:   # never leave a fixture process behind, whatever the verdict
            try:
                os.kill(q, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        # R7 (Sol Pass-5 4-mode timeout probe, fail-first): inner timeout 0.15 s, outer 0.4 s, through bench_attempt.
        #   control       workload ignores TERM, setsid grandchild ignores TERM, both keep stdout open
        #   same_group    workload dies on TERM, same-pgid grandchild ignores TERM + keeps stdout (reparented to init)
        #   escaped_pipe  workload dies on TERM, setsid grandchild ignores TERM + keeps stdout (reparented, own session)
        #   normal_return workload dies on TERM, setsid grandchild ignores TERM + closes stdout/stderr -> inner rc 124
        # Each must end with workload AND grandchild dead, rc 124, in < 2.0 s. Before R7 the reparented grandchild was
        # invisible to descendant_pids(p.pid) (escaped_pipe) or never looked for on a normal return (normal_return).
        wl4 = os.path.join(td, "m1pos_bench_r7_modes")
        with open(wl4, "w") as f:
            f.write(f"#!{sys.executable} -I\n"
                    "import os, signal, sys, time\n"
                    "mode = os.path.basename(sys.argv[1]).split('.')[0]\n"
                    "if mode == 'control':\n"
                    "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    "if mode in ('late_group', 'late_group_closed_pipe'):\n"
                    "    time.sleep(0.125)\n"
                    "k = os.fork()\n"
                    "if k == 0:\n"
                    "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    "    if mode not in ('same_group', 'late_group', 'late_group_closed_pipe'):\n"
                    "        os.setsid()\n"
                    "    if mode in ('normal_return', 'late_group_closed_pipe'):\n"
                    "        dn = os.open(os.devnull, os.O_WRONLY)\n"
                    "        os.dup2(dn, 1)\n"
                    "        os.dup2(dn, 2)\n"
                    "    time.sleep(30)\n"
                    "    os._exit(0)\n"
                    "with open(sys.argv[1] + '.tmp', 'w') as f:\n"
                    "    f.write('%d %d' % (os.getpid(), k))\n"
                    "os.rename(sys.argv[1] + '.tmp', sys.argv[1])\n"
                    "print('started', flush=True)\n"
                    "time.sleep(30)\n")
        os.chmod(wl4, 0o755)
        #   late_group    (R8, Neon Pass-5 #2) as same_group, but the grandchild is forked 0.125 s in (after the scans)
        #   late_group_closed_pipe (R9, Neon Pass-6 #2) late same-group grandchild closes stdout/stderr -> normal rc 124 return
        for mode in ("control", "same_group", "escaped_pipe", "normal_return", "late_group", "late_group_closed_pipe"):
            pf = os.path.join(td, mode + ".pids")
            globals()["smi"] = lambda query, kind="gpu": [] if kind == "apps" else [["100"]]
            try:
                ta = argparse.Namespace(run_timeout=0.15, outer_timeout=0.4, warmup=0, runs=1)
                t0 = time.time()
                rc5, o5, _d5, _w5, _v5 = bench_attempt(wl4, pf, "queue", "cta", 1, ta, os.path.join(td, mode + ".json"))
                dt5 = time.time() - t0
            finally:
                globals()["smi"] = smi_saved
            mp = [int(x) for x in open(pf).read().split()] if os.path.exists(pf) else []
            parent_alive = len(mp) != 2 or not gone(mp[0])
            child_alive = len(mp) != 2 or not gone(mp[1])
            probe(f"timeout.r7_{mode}_tree_dead_bounded", len(mp) == 2 and not parent_alive and not child_alive
                  and rc5 == 124 and dt5 < 2.0 and "started" in o5)
            for q in mp:   # never leave a fixture process behind, whatever the verdict
                try:
                    os.kill(q, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        # R7: a captured PID whose starttime no longer matches (PID reuse) is never signalled
        sl = subprocess.Popen(["sleep", "30"])
        try:
            k7, s7 = kill_captured({sl.pid: (proc_starttime(sl.pid) or 0) + 1}, reap=0.1)
            probe("timeout.r7_pid_reuse_never_killed", k7 == set() and s7 == set() and sl.poll() is None)
            k8, s8 = kill_captured({sl.pid: proc_starttime(sl.pid), os.getpid(): proc_starttime(os.getpid())}, reap=2.0)
            sl.wait(timeout=5)
            probe("timeout.r7_captured_killed_self_excluded", k8 == {sl.pid} and s8 == set() and sl.returncode == -9)
        finally:
            if sl.poll() is None:
                sl.kill()
                sl.wait()
    # R6 P4-2 (Sol Pass-4 #2): 1,000 MiB owned (pid 500) + 8,000 MiB foreign (pid 999) on a 12,000 MiB card; the owned
    # PID exits between the nvidia-smi query and the post-scan. The pre-scan keeps it -> 1,000 MiB (8.33 %, FAIL < 70 %).
    polled = []

    def poll6():
        polled.append(1)   # the owned PID 500 exits right after nvidia-smi listed it: every later scan misses it
        return [["9000"]], [["500", "1000"], ["999", "8000"]]
    vs6 = VramSampler(root_pid=400, poll=poll6, pids=lambda: {400} if polled else {400, 500})
    vs6.poll_once()
    probe("sampler.r6_prescan_keeps_exiting_owned_pid", vs6.peak_proc == 1000 and vs6.peak_card == 9000)
    vs7 = VramSampler(root_pid=400, poll=lambda: ([["9000"]], [["500", "1000"], ["999", "8000"]]), pids=lambda: {400})
    vs7.poll_once()
    probe("sampler.r6_foreign_pid_never_seen", vs7.peak_proc == 0 and 999 not in vs7._seen_pids)
    vs8 = VramSampler(root_pid=400, poll=lambda: ([["9000"]], [["500", "1000"]]), pids=lambda: {400, 500})
    vs8.attach(401)
    probe("sampler.r6_attach_resets_seen", vs8._seen_pids == {401})

    def p42_sweep(peak_proc, peak_card=9000):
        def fa(ex_, mp_, b, bj):
            d = {"ok": True, "batch": b, "fp_profile": "strict", "backend": "cuda", "case_ac2_crc32": ["deadbeef"] * b,
                 "case_iters": [18] * b, "median_s": 0.1 * b, "min_s": 0.1 * b, "max_s": 0.1 * b, "runs_s": [0.1 * b]}
            return 0, "", d, 0.1, {"peak_proc": peak_proc, "peak_card": peak_card, "samples": 3, "idle": 0}
        ns = argparse.Namespace(batches="64", vram_target=0.88, bmax=4096, cap_probes=3, deadline=0.0, warmup=1, runs=1,
                                chain=[("queue", "cta")], calib_batch=8)
        gg = bench_sweep(ns, {"total_mib": 12000}, {"serial_wall_s": 20.0}, {"iterations": 18}, "deadbeef", "c", "/nonexistent",
                         "bench", lambda m: None, attempt=fa)
        sm = summarize(gg["points"], 20.0, 12000)
        return gg["points"][0], sm
    pt1, sm1 = p42_sweep(vs6.peak_proc)
    probe("vram.r6_owned_exit_scores_1000_fails_gate", pt1["vram_peak_mib"] == 1000 and abs(sm1["saturated_vram_pct_total"] - 100 / 12) < 1e-9
          and not sm1["saturated_vram_pct_total"] >= 70.0 and pt1["vram_peak_card_mib"] == 9000)
    pt0, sm0 = p42_sweep(0)
    probe("vram.r6_unattributed_scores_0_never_card", pt0["vram_peak_mib"] == 0 and sm0["saturated_vram_peak_mib"] == 0
          and sm0["saturated_vram_pct_total"] == 0.0 and not sm0["saturated_vram_pct_total"] >= 70.0
          and pt0["vram_peak_card_mib"] == 9000 and abs(pt0["vram_card_pct_total"] - 75.0) < 1e-9)
    ptb, _smb = p42_sweep(True)
    probe("vram.r6_bool_peak_proc_scores_0", ptb["vram_peak_mib"] == 0)
    probe("idle.malformed_row_refused", not judge_idle([["99"]])[0])
    probe("idle.smi_failure_refused", not judge_idle([["?", "nvidia-smi-failed", "?"]])[0])
    old_env = os.environ.pop("SWG_GPU_LOCK_HELD", None)
    try:
        na = argparse.Namespace(gpu_run=None)
        probe("lock.gpu_phase_without_lock_refused", gpu_phase(na, {}, lambda m: None) is None)
        probe("lock.locked_phase_without_lock_refused", gpu_phase_locked(na, {}, lambda m: None) is None)
    finally:
        if old_env is not None:
            os.environ["SWG_GPU_LOCK_HELD"] = old_env
    probe("lock.per_call_wrapper_gone", gpu_cmd(argparse.Namespace(run_timeout=7), ["x"]) == ["timeout", "--kill-after=5", "7", "x"])
    probe("lock.phase_timeout_capped_by_deadline",
          phase_timeout(argparse.Namespace(phase_timeout=5400, deadline=1000.0), now=700.0) == 360 and
          phase_timeout(argparse.Namespace(phase_timeout=5400, deadline=0.0)) == 5400)
    # N2: timing core inside the lane's CPU set; inst oracle not needed with --ref-receipt
    probe("n2.cpu_list", cpu_list("4-5,10,11") == [4, 5, 10, 11])
    probe("n2.timing_outside_set_falls_back", default_timing_cpu("4,5,10,11", "1,2") == "4")
    probe("n2.timing_inside_set_kept", default_timing_cpu("4,5,10,11", "5,11") == "5")
    probe("n2.timing_no_env", default_timing_cpu("6-9", "") == "6")
    probe("n2.ref_receipt_needs_no_inst", "inst" not in required_exes("/r", "/b", "/k/hero.json") and
          "inst" in required_exes("/r", "/b", None))
    probe("capacity.arena_budget_detected", CAPACITY_RE.search("create_m1pos failed: arena needs 6592090880 B but the budget is 6447174656 B") is not None)
    probe("capacity.crc_failure_not_capacity", CAPACITY_RE.search("solve failed: nonfinite AC2") is None)
    # A5 (Pass-1 Sol): a CACHED prestage (identity incl. the receipt) with a stale --ref-receipt must fail the real
    # --prestage-only CLI (rc 1); the same cache with a valid receipt resumes (rc 0). Fake root: no serial run happens.
    with tempfile.TemporaryDirectory(prefix="swg_hero_a5_") as td:
        root, build, work = (os.path.join(td, n) for n in ("root", "build", "work"))
        ser, host = os.path.join(root, "oracle", "build", "serial", "swan.exe"), os.path.join(build, "val", "host", "swangpu")
        for pth, body in ((ser, "#!/bin/sh\nexit 9\n"), (host, "#!/bin/sh\nexit 9\n"),
                          (os.path.join(root, "tests", "cases", "haringvliet01", "case.json"), "{}\n"),
                          (os.path.join(work, "haringvliet01.0001.swgc"), "capsule-bytes\n")):
            os.makedirs(os.path.dirname(pth), exist_ok=True)
            with open(pth, "w") as f:
                f.write(body)
        os.chmod(ser, 0o755)
        os.chmod(host, 0o755)
        os.makedirs(os.path.join(root, "cmake"))
        with open(os.path.join(root, "cmake", "oracle_pin.txt"), "w") as f:
            f.write(f"exe_sha256: {sha256(ser)}\n")
        capf = os.path.join(work, "haringvliet01.0001.swgc")
        so = {"swan.out": "a" * 64}
        rcpt = {"schema": SCHEMA, "pass": True, "case": "haringvliet01", "gpu": {"arch": "61"},
                "lockstep": {"mode": "savepoint", "ok": True, "sweep_ac2_diffs": 0, "final_ac2_diffs": 0, "final_compda_diffs": 0,
                             "iter_conv_diffs": 0, "iterations": 18, "sweeps_checked": 72, "final_ac2_crc32": "d1817753"},
                "serial": {"outputs_sha256": so}, "capsule": {"sha256": sha256(capf)}}
        good_r, stale_r = os.path.join(td, "good.json"), os.path.join(td, "stale_8f293aa.json")
        atomic_dump_json(rcpt, good_r)
        atomic_dump_json(dict(rcpt, capsule={"sha256": "b" * 64}), stale_r)   # the 8f293aa kit: capsule differs at this ref

        def cached_cli(receipt):
            ns = argparse.Namespace(root=os.path.abspath(root), build=os.path.abspath(build), case="haringvliet01",
                                    timing_cpu="0", ref_receipt=receipt)
            ex = required_exes(ns.root, ns.build, receipt)
            atomic_dump_json({"ident": prestage_ident(ns, ex, sha256(ser)), "capsule_sha256": sha256(capf), "serial_wall_s": 20.0,
                              "serial_outputs_sha256": so, "savepoint": None, "savepoint_bytes": 0}, os.path.join(work, "prestage.json"))
            r = subprocess.run([sys.executable, "-I", THIS, "--root", root, "--build", build, "--work", work, "--case", "haringvliet01",
                                "--prestage-only", "--allow-dirty", "--cpus", "0", "--timing-cpu", "0", "--ref-receipt", receipt],
                               capture_output=True, text=True, timeout=120)
            return r.returncode, r.stdout + r.stderr
        rc_s, o_s = cached_cli(stale_r)
        probe("a5.cache_hit_stale_ref_receipt_rc1", rc_s == 1 and "cached prestage" in o_s)
        rc_g, o_g = cached_cli(good_r)
        probe("a5.cache_hit_valid_ref_receipt_resumes_rc0", rc_g == 0 and "resumed" in o_g)
        ns = argparse.Namespace(root=root, build=build, case="haringvliet01", timing_cpu="0", ref_receipt=good_r)
        ex = required_exes(root, build, good_r)
        i_good = prestage_ident(ns, ex, "x")
        i_stale = prestage_ident(argparse.Namespace(**dict(vars(ns), ref_receipt=stale_r)), ex, "x")
        probe("a5.receipt_in_cache_key", i_good != i_stale and i_good["ref_receipt_sha256"] == sha256(good_r))
    bad = [n for n, ok in res if not ok]
    print(json.dumps({"selftest": "PASS" if not bad else "FAIL", "probes": len(res), "failed": bad}))
    return 0 if not bad else 1


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--build", help="CUDA build dir holding m1pos_bench, m1pos_lockstep, val/host/swangpu")
    ap.add_argument("--work", help="scratch dir (serial/inst runs, capsule, savepoint, json)")
    ap.add_argument("--case", default="haringvliet01")
    ap.add_argument("--out", help="receipt JSON (atomic)")
    ap.add_argument("--prestage-only", action="store_true", help="CPU steps 1-3 only (no GPU)")
    ap.add_argument("--gpu-run", help="scripts/gpu_run.sh: wrap every GPU invocation in the machine-wide lock")
    ap.add_argument("--label", default="hero-vram")
    ap.add_argument("--batches", help="explicit comma list, run smallest, LARGEST, then the rest ascending (default: B=1, the "
                                      "--calib-batch, the VRAM-saturated B, then the doubling points below it; S6)")
    ap.add_argument("--calib-batch", type=int, default=8, help="second point of the VRAM model before the saturated B (S6)")
    ap.add_argument("--vram-target", type=float, default=0.88, help="fraction of total VRAM for the saturated point")
    ap.add_argument("--bmax", type=int, default=4096)
    ap.add_argument("--cap-probes", type=int, default=3, help="bisection probes below an admission (capacity) refusal")
    ap.add_argument("--executor", default="auto",
                    help="executor for every B, or auto = try graph/hybrid (fastest on small grids) and fall back to "
                         "queue/cta ONLY when graph/hybrid is refused at admission (arena > its budget); recorded per point")
    ap.add_argument("--mapping", default="hybrid", help="mapping when --executor is not auto")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--run-timeout", type=int, default=1200)
    ap.add_argument("--lock-wait", type=int, default=3600)
    ap.add_argument("--timing-cpu", help="serial timing core (default: first SWG_CPUS_TIMING core inside --cpus, else the "
                                         "first --cpus core); must lie inside --cpus")
    ap.add_argument("--cpus", default=os.environ.get("SWG_CPUS", "1,2,7,8"))
    ap.add_argument("--phase-timeout", type=int, default=5400, help="wall budget of the one locked GPU child (capped by --deadline)")
    ap.add_argument("--idle-wait", type=int, default=120, help="inside the lock: wait this long for foreign compute processes to leave")
    ap.add_argument("--allow-dirty", action="store_true", help="development only: run on a dirty checkout; the receipt can never pass")
    ap.add_argument("--gpu-inner", metavar="ARGS_JSON", help=argparse.SUPPRESS)
    ap.add_argument("--allow-attested-oracle", help="sha256 of a reviewed cross-host serial build (E35); else the pin")
    ap.add_argument("--keep-savepoint", action="store_true")
    ap.add_argument("--ref-receipt", help="inherit the serial-verified reference CRC from a passing receipt of the same case "
                                          "(requires byte-identical serial outputs + capsule here; no savepoint is written)")
    ap.add_argument("--deadline", type=float, default=0.0, help="epoch seconds: never start a batch predicted to end later")
    ap.add_argument("--min-vram-pct", type=float, default=70.0, help="gate: saturated point must reach this percentage of VRAM")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.gpu_inner:
        return gpu_inner(a.gpu_inner)
    if not (a.build and a.work and (a.out or a.prestage_only)):
        ap.error("--build, --work and --out (or --prestage-only) are required")
    if a.batches is not None:
        if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", a.batches) or any(int(x) > INT32_MAX for x in a.batches.split(",")):
            ap.error(f"--batches must be a comma list of positive ints <= {INT32_MAX} (m1pos_bench parses int32)")
    if not (1 <= a.bmax <= INT32_MAX):
        ap.error(f"--bmax must be 1..{INT32_MAX}")
    if not (0.1 <= a.vram_target <= 0.95):
        ap.error("--vram-target must be in [0.1, 0.95]")
    a.root, a.build, a.work = (os.path.abspath(x) for x in (a.root, a.build, a.work))
    try:
        cpus = cpu_list(a.cpus)
        if a.timing_cpu is None:
            a.timing_cpu = default_timing_cpu(a.cpus, os.environ.get("SWG_CPUS_TIMING", ""))
        if not (re.fullmatch(r"\d+", str(a.timing_cpu)) and int(a.timing_cpu) in cpus):
            ap.error(f"--timing-cpu {a.timing_cpu} is not inside --cpus {a.cpus}")
    except ValueError as ex:
        ap.error(str(ex))
    a.chain = [("graph", "hybrid"), ("queue", "cta")] if a.executor == "auto" else [(a.executor, a.mapping)]
    if a.gpu_run:
        a.gpu_run = os.path.abspath(a.gpu_run)
    t_start = time.time()

    def log(m):
        print(f"[hero-vram {time.strftime('%H:%M:%S', time.gmtime())}Z] {m}", flush=True)

    ident0 = tool_identity(a)
    ok_id, why_id = judge_identity(ident0)
    if not ok_id and not a.allow_dirty:
        log(f"refused: not a clean immutable snapshot ({why_id}); run from a detached worktree at a commit")
        return 2
    pre = prestage(a, log)
    if pre is None:
        return 1
    if a.prestage_only:
        return 0
    if os.path.lexists(a.out):
        os.remove(a.out)
    g = gpu_phase(a, pre, log)
    if g is None:
        return 2
    pts = [p for p in g["points"] if p.get("ok")]
    summ = summarize(pts, pre["serial_wall_s"], g["gpu"]["total_mib"]) if pts else None
    ident1 = tool_identity(a)
    ok_snap, why_snap = judge_identity(ident0, ident1, g.get("inner_identity") if a.gpu_run else None)
    gate = {
        "clean_immutable_snapshot": ok_snap,
        "gpu_idle_under_lock": (g["gpu"].get("lock_held") is True and (g["gpu"].get("idle_check") or {}).get("idle") is True),
        "lockstep_zero_diffs_vs_serial": g["lockstep"].get("ok") is True,
        "all_batches_crc_equal_reference": g["ok"],
        "saturated_vram_pct_ge_min": bool(summ and summ["saturated_vram_pct_total"] >= a.min_vram_pct),
        "min_vram_pct": a.min_vram_pct,
    }
    if why_snap:
        log(f"snapshot identity FAIL: {why_snap}")
    passed = all(v is True for k, v in gate.items() if k != "min_vram_pct")
    pin = kv_file(os.path.join(a.root, "cmake", "oracle_pin.txt"))
    rec = {
        "schema": SCHEMA, "pass": passed, "utc": utc(), "label_tags": "[M] measured",
        "what": ("B independent copies of one real SWAN deck solved concurrently by the strict release M1-POS CUDA "
                 "kernels; every copy's final AC2 CRC-32 equals the CUDA lockstep state that matched the pristine "
                 "serial SWAN 41.51 savepoint after every sweep (0 diffs)."),
        "speedup_definition": "serial process wall on 1 core / (GPU solve-only median wall / B)",
        "case": a.case, "gpu": g["gpu"], "executor": a.executor, "mapping": a.mapping, "warmup": a.warmup, "runs": a.runs,
        "vram_target": a.vram_target,
        "serial": {"exe_sha256": pre["ident"]["serial_sha256"], "pinned": pre["pinned_serial"],
                   "pin_exe_sha256": pin.get("exe_sha256"), "tarball_sha256": pin.get("tarball_sha256"),
                   "wall_s": pre["serial_wall_s"], "iterations": pre["serial_iterations"], "timing_cpu": pre["serial_timing_cpu"],
                   "outputs_sha256": pre["serial_outputs_sha256"], "inst_reproduces_serial": pre["inst_reproduces_serial"]},
        "capsule": {"sha256": pre["capsule_sha256"], "bytes": pre["capsule_bytes"]},
        "lockstep": g["lockstep"], "points": g["points"], "capacity_refusals": g.get("capacity_refusals", []),
        "deadline_stop_batch": g.get("deadline_stop_batch"), "run_order": g.get("run_order"),
        "summary": summ, "gate": gate, "serial_loadavg_1m_before_after": pre.get("serial_loadavg_1m_before_after"),
        "identity": ident0, "identity_end": ident1, "identity_locked_child": g.get("inner_identity"),
        "identity_problems": why_snap, "wall_s": time.time() - t_start,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    atomic_dump_json(rec, a.out)
    log(f"receipt {a.out}: pass={passed} gate={gate}")
    if summ:
        log(f"peak: B={summ['peak_throughput_batch']} x{summ['peak_speedup_vs_serial']:.1f} vs serial; saturated "
            f"B={summ['saturated_batch']} VRAM {summ['saturated_vram_pct_total']:.1f}%")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
