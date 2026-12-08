#!/usr/bin/env python3
"""Host settings for the Python tools of the oracle lane: the values of scripts/host.sh, never a literal path.

    hostcfg.get("SWG_DATA")        value from the environment, else from `source scripts/host.sh`
    hostcfg.data("m0-oracle", …)   path below $SWG_DATA
    hostcfg.expand(path)           "$SWG_DATA/…" (the form the case manifests use) -> absolute path
    hostcfg.portable(path)         absolute path below $SWG_DATA -> "$SWG_DATA/…"

The shell scripts source scripts/host.sh themselves and export its values; a tool started by hand gets them from
one `bash -c 'source host.sh'` call (cached).  host.sh is the only place that names a machine.
"""
import os
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VARS = ("SWG_DATA", "SWG_WT", "SWG_ENV", "SWG_CPUS", "SWG_CPUS_TIMING", "SWG_ROOT_MAIN")
PREFIX = "$SWG_DATA/"
_cache = {}


def _load():
    if _cache:
        return
    script = "source \"$1\" >/dev/null 2>&1; " + "; ".join(f'printf "%s\\n" "${v}"' for v in VARS)
    p = subprocess.run(["bash", "-c", script, "hostcfg", os.path.join(ROOT, "scripts", "host.sh")],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    vals = p.stdout.split("\n")
    if p.returncode != 0 or len(vals) < len(VARS):
        raise SystemExit("[hostcfg] cannot read scripts/host.sh")
    _cache.update(zip(VARS, vals))


def get(var):
    if var not in VARS:
        raise KeyError(var)
    v = os.environ.get(var)
    if not v:
        _load()
        v = _cache[var]
    if not v:
        raise SystemExit(f"[hostcfg] {var} is empty (scripts/host.sh)")
    return v


def data(*parts):
    return os.path.join(get("SWG_DATA"), *parts)


def expand(path):
    """Manifest path -> absolute path.  Only the documented prefix is expanded (no general variable expansion)."""
    if path.startswith(PREFIX):
        return os.path.join(get("SWG_DATA"), path[len(PREFIX):])
    if "$" in path:
        raise SystemExit(f"[hostcfg] unsupported variable in path: {path}")
    return path


def portable(path):
    base = os.path.join(os.path.abspath(get("SWG_DATA")), "")
    p = os.path.abspath(path)
    return PREFIX + p[len(base):] if p.startswith(base) else path


def host_info():
    """The machine a run or proof was made on (recorded as data; never used to configure anything)."""
    import platform
    cpu = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"node": platform.node(), "cpu": cpu, "libc": " ".join(platform.libc_ver()), "kernel": platform.release()}


if __name__ == "__main__":
    import sys
    for v in sys.argv[1:] or VARS:
        print(f"{v}={get(v)}")
