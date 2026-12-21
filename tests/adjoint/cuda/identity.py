"""Attest strict native CUDA images, including every validation-host cubin."""
from pathlib import Path
import hashlib
import os
import subprocess as sp
import sys
import tempfile
import json

root = Path(os.environ["SWG_DATA"]) / "diff-s2-cuda"
build = Path(sys.argv[1]).resolve()
arch = os.environ["SWG_CUDA_ARCH"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inspect(path):
    lib = build / path
    record = {}
    if lib.suffix == ".so":
        tags = sp.check_output(["readelf", "-d", lib]).decode().splitlines()
        soname, = [v.split("[")[1].split("]")[0] for v in tags if "(SONAME)" in v]
        # Addresses of unrelated host routines may move. Compare the entire
        # exported type/name/version set, retaining the raw nm digest too.
        nm = sp.check_output(["nm", "-D", "--defined-only", lib])
        symbols = sorted(" ".join(v.split()[1:]) for v in nm.decode().splitlines())
        if not symbols:
            raise ValueError("empty exports")
        record.update(soname=soname, exports=symbols, raw_nm_sha256=sha(nm))
    with tempfile.TemporaryDirectory(dir=root) as work:
        sp.run(["cuobjdump", "--extract-elf", "all", lib], cwd=work,
               check=True, stdout=sp.DEVNULL)
        cubins = {f.name: sha(f.read_bytes()) for f in sorted(Path(work).glob("*.cubin"))}
        if not cubins or any("sm_"+arch not in f for f in cubins):
            raise ValueError(f"{lib} missing or non-native images")
        h = hashlib.sha256()
        with sp.Popen(["cuobjdump", "--dump-elf", lib], cwd=work, stdout=sp.PIPE) as proc:
            for buf in iter(lambda: proc.stdout.read(1 << 20), b""):
                h.update(buf)
            if proc.wait():
                raise ValueError("dump failed")
        record.update(cubins=cubins, dump_sha256=h.hexdigest())
    return record


def manifest():
    flags = (build/"build.ninja").read_text()
    commit = sp.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if any(s not in flags for s in ("--fmad=false", "-ffp-contract=off", "sm_"+arch, commit[:12])) or "+dirty" in flags:
        raise ValueError("build fingerprint")
    return dict(commit=commit, arch=arch, nvcc=sp.check_output(["nvcc", "--version"], text=True),
                libs={lib: inspect(lib) for lib in ("libswgcore.a", "libswg_host.so", "val/libswg_host.so", "libswg_batch.so")},
                swangpu_val=sha((build/"val/host/swangpu").read_bytes()))


if __name__ == "__main__":
    proof = manifest()
    (root/"receipts"/(sys.argv[2]+".json")).write_text(json.dumps(proof, indent=2)+"\n")
    for name, lib in proof["libs"].items():
        print(name, len(lib["cubins"]), lib["dump_sha256"])
