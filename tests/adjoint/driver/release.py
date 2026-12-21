"""Clean-source, strict evidence checks for production v1. All commands are bounded by gate_adjoint.sh."""
from pathlib import Path
import math
import os
import re
import statistics
import subprocess as sp
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from live import ac, D, LIB, require, ROOT, E
B = LIB.parent
R = D/"receipts"
PIN = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
TIMING_PIN = "013bcd2ff6790cac4a2f1ed8a685b636341ba6b9cb18a9721e255c67a873f440"
DECKS = dict(m1b_surf="discrete",m1b_roi_surfspot_a="dia_implicit")


def out(*cmd,timeout=60):
    return sp.check_output(cmd,text=True,timeout=timeout).strip()


HEAD = out("git","rev-parse","HEAD")


def clean(timing=False):
    require(not out("git","status","--porcelain") and not out("git","branch","--show-current"),"dirty or attached")
    digest = E.sha256_file(Path(os.environ["SWG_ROOT_MAIN"])/"oracle/build/serial/swan.exe")
    require(digest in (PIN, TIMING_PIN),"oracle pin")
    return digest


def save(name,data):
    E.atomic_dump_json(dict(commit=HEAD,library=E.sha256_file(LIB),data=data),R/(name+".json"))


BASE = os.environ.get("SWG_ADJ_BASE", "fd44a3ef386e4041dc5893a854be8ce4d09209e6")


def images():
    require(HEAD.startswith(BASE),"expected baseline HEAD")
    sys.path.insert(0,str(ROOT/"tests/adjoint/cuda"))
    import identity
    identity.root = D
    identity.build = B
    require(HEAD[:12] in (B/'build.ninja').read_text(),"baseline configuration")
    libs = {k:identity.inspect(k) for k in ("libswgcore.a","libswg_host.so","libswg_batch.so")}
    E.atomic_dump_json(dict(commit=HEAD,nvcc=out("nvcc","--version"),arch=os.environ["SWG_CUDA_ARCH"],
                            source=str(Path.cwd()),build=str(B),libs=libs),R/"baseline.json")


def inspect():
    sys.path.insert(0,str(ROOT/"tests/adjoint/cuda"))
    import identity
    identity.root = D
    identity.build = B
    flags = (B/"build.ninja").read_text()
    require(HEAD[:12] in flags and '+dirty' not in flags and '--fmad=false' in flags,"build fingerprint")
    dynamic = out("readelf","-d",LIB)
    require(not re.search(r"\((?:RPATH|RUNPATH)\)|\[.*?/",dynamic), "nonrelocatable adjoint")
    current = identity.inspect(LIB.name)
    symbols = sorted("T "+k for k in ac._SIGS)
    require(current["exports"]==symbols and len(symbols)==13 and current["soname"]=="libswg_adjoint.so.1","exports")
    ptx = out("cuobjdump","--dump-ptx",LIB)
    require(not re.search(r"Fatbin ptx code|\.version\s+[0-9]|\.target\s+sm_",ptx),"PTX")
    ref = E.load_strict(R/"baseline.json")
    require(ref['source']==str(ROOT) and ref['build']==str(B), "identity path drift")
    require(ref["commit"].startswith(BASE) and ref["nvcc"].strip()==out("nvcc","--version")
            and ref["arch"]==os.environ["SWG_CUDA_ARCH"],"baseline reference")
    libs = {}
    for name in ("libswgcore.a","libswg_host.so","libswg_batch.so"):
        lib = identity.inspect(name)
        for k in ("exports","cubins","soname"):
            require(lib.get(k)==ref["libs"][name].get(k),f"forward drift {name} {k}")
        libs[name] = lib
    log = (D/"logs"/(HEAD+".ptxas")).read_text()
    jobs = re.findall(r"Compiling entry function .*for 'sm_"+ref["arch"]+"'",log)
    spills = re.findall(r"(\d+) bytes spill (?:loads|stores)",log)
    require(len(jobs)>=10 and len(spills)>=2*len(jobs) and not any(map(int,spills)), "missing ptxas or spills")
    save("images",dict(dynamic=dynamic,rpath=[],soname=current['soname'],symbols=symbols,ptx=0,spills=0,kernels=len(jobs),
                       cubins=current["cubins"],forward=libs,reference=ref["commit"]))


def anchors():
    totals = []
    for deck,mode in [("warm","discrete"),("surf","discrete"),("westh","discrete"),("komen","dia_implicit")]:
        result = E.loads_strict(out(D/"build/cpu/s1_derivatives",D/(deck+".0001.swgc"),mode,deck,timeout=700))
        require(result['build']==HEAD[:12] and result['mode']==mode and result['blocks'],"stale derivative")
        for b in result["blocks"]:
            local = b["scope"]=="visit"
            dots = b["pairs"]
            require(len(dots)>=8 and b["live"] and b["scatter"]<=1.e-12,"live block")
            for a,v,s,err in dots:
                require(s>0 and err==abs(a-v)/s and err<=(1.e-10 if local else 1.e-8),"dot")
            win = b["anchored"][-3:]
            require(len(win)==3 and all(8<=r[0]<=24 and r[1]<=(1.e-6 if local else 1.e-4) for r in win),"anchored")
            for a,b1 in zip(win,win[1:]):
                require(all(3<=a[i]/b1[i]<=5 for i in [2,3]),"Taylor decay")
        totals.append(result)
    require(sum(len(x['blocks']) for x in totals)==44,"coverage")
    save("anchors",totals)


def thresh_shift():
    from verify_v31 import validate_thresh_shift
    result = E.loads_strict(out(D/"build/cpu/s1_thresh_shift",
                                D/"komen25.0001.swgc", D/"westh25.0001.swgc", timeout=300))
    # A3: shared L0731 independent recomputation (also invoked by summary.py); never trust 'passed'.
    validate_thresh_shift(result, HEAD)
    save("thresh_shift", result)


def native(deck,mode,k,variant,n,perms,action,batch=1):
    x = E.loads_strict(out(B/("s2_"+variant),D/deck,mode,str(k),str(batch),"1","8",str(n),str(perms),action,timeout=800))
    require(x['build']==HEAD[:12] and x['K']==k and x['perms']==perms and len(x['samples'])==n+perms,"binding")
    require((x["B"],x["G"],x["mode"],x["tape"])==(batch,1,mode,"8"), "native tuple")
    require(x['plan']==x['arena']>0 and x['loop_alloc_free']==x['late']==x['replay_diffs']==0,"memory/replay")
    require(x['weighted']<=1.e6 and x["n_delta_nonfinite"]==0 and x["edges"]>0,"G4")
    require(all(len(s)==3 and all(t>0 and math.isfinite(t) for t in s) for s in x["samples"]),"timings")
    return x


def permutations():
    save('permutation',[native(d,m,4,'cuda',20,20,'short') for d,m in
                        [('warm','discrete'),('komen','dia_implicit')]])


TIMING = dict(DECKS,haringvliet01="dia_implicit")


def idle():
    require(os.sched_getaffinity(0)==set(E.parse_cpu_list(os.environ["SWG_CPUS_TIMING"])),"CPU pinning")
    query = "name,uuid,compute_cap,memory.total,memory.used,utilization.gpu,temperature.gpu"
    for _ in range(30):
        gpu = dict(zip(query.split(","),out("nvidia-smi","--query-gpu="+query,"--format=csv,noheader,nounits").split(", ")))
        if int(gpu["utilization.gpu"])==0:
            break
        time.sleep(1)
    require(gpu["compute_cap"].replace(".","")==os.environ["SWG_CUDA_ARCH"] and int(gpu["utilization.gpu"])==0,"idle GPU")
    gpu['apps'] = out("nvidia-smi","--query-compute-apps=process_name,used_memory","--format=csv,noheader")
    gpu['boot'] = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    return gpu


def speed():
    from timing import entry, score, stats
    d,b = sys.argv[2:]
    mode = TIMING[d]
    batch = int(b)
    require(batch in (1,8),"batch")
    k = 18 if d=="haringvliet01" else 15
    device = idle()
    # Host suspend is included in BOOTTIME only.
    def sleep_time():
        return time.clock_gettime(time.CLOCK_BOOTTIME)-time.monotonic()
    start = sleep_time()
    runs = []
    for v,n in [('cuda',5),('narrow',10),('cuda',5)]:
        runs.append(native(d,mode,k,v,n,0,"speed",batch))
        print(d,b,v,n,"complete",flush=True)
    a = runs[0]['samples']+runs[2]['samples']
    narrow = runs[1]['samples']
    result = entry(d,mode,k,batch)
    require(abs(sleep_time()-start)<.1,"suspend during benchmark")
    image = E.load_strict(R/"images.json")
    require(image['commit']==HEAD and image['library']==E.sha256_file(LIB)
            and image['data']['spills']==0,"G6 build")
    result.update(deck=d,mode=mode,B=batch,G=1,K=k,c=8,pairs=10,device=device,
                  oracle=clean(True),preset="cuda strict",cpus=sorted(os.sched_getaffinity(0)),
                  s2_cuda=score(a), mixed=stats([x[2]/y[2] for x,y in zip(a,narrow)]),runs=runs,
                  spills=0,loop_alloc_free=runs[0]['loop_alloc_free'],
                  capsule=E.sha256_file(D/(d+".0001.swgc")),reference=E.sha256_file(D/(d+".oracle.bin")))
    result["passed"] = passed(result)
    save(f"speed_{d}_{b}",result)
    for name in ("s2_cuda","c_api","python"):
        print(d,b,name,result[name]["taped"]["median"],result[name]["reverse"]["median"],flush=True)


def passed(row):
    rev_cap = 6.5 if row["deck"]=="haringvliet01" else 5.0
    s2_u = row["s2_cuda"]["untaped_ms"]["median"]
    untaped_ok = all(row[key]["untaped_ms"]["median"] <= 1.05 * s2_u for key in ("c_api", "python"))
    return bool(row["mixed"]["median"]<=1.25 and untaped_ok and all(
        row[key]["taped"]["median"]<=1.2 and row[key]["reverse"]["median"]<=rev_cap
        for key in ("s2_cuda","c_api","python")))


def collect():
    from timing import score, stats
    rows = []
    sources = {}
    arch = os.environ["SWG_CUDA_ARCH"]
    for deck,mode in TIMING.items():
        for b in (1,8):
            path = R/f"speed_{deck}_{b}.json"
            record = E.load_strict(path)
            sources[path.name] = E.sha256_file(path)
            require(record["commit"]==HEAD and record["library"]==E.sha256_file(LIB),"stale timing")
            row = record["data"]
            dev = row["device"]
            k = 18 if deck=="haringvliet01" else 15
            require((row["deck"],row["B"],row["K"],row["c"],row["mode"],row["pairs"])==
                    (deck,b,k,8,mode,10) and int(dev["utilization.gpu"])==0 and
                    dev["compute_cap"].replace(".","")==arch and row["oracle"]==clean(True),"G6 entry")
            require(row["capsule"]==E.sha256_file(D/(deck+".0001.swgc")) and
                    row["reference"]==E.sha256_file(D/(deck+".oracle.bin")), "G6 inputs")
            for key in ("s2_cuda","c_api","python"):
                require(E.exact_equal(row[key],score(row[key]["samples_ms"])),key+" median")
            x,y,z = row["runs"]
            require([r["reps"] for r in (x,y,z)]==[5,10,5] and all(
                r["build"]==HEAD[:12] and r["B"]==b and r["K"]==k and r["tape"]=="8"
                and r["plan"]==r["arena"]>0 and r["loop_alloc_free"]==r["late"]==r["replay_diffs"]==0
                and r["compared"]>0 for r in (x,y,z)), "G6 arena")
            ab = x["samples"]+z["samples"]
            require(ab==row["s2_cuda"]["samples_ms"] and E.exact_equal(row["mixed"],stats(
                [i[2]/j[2] for i,j in zip(ab,y["samples"])])), "G6 pair binding")
            require(row["passed"]==passed(row),"G6 verdict")
            rows.append(row)
    require(len({(r["device"]["boot"],r["device"]["uuid"]) for r in rows})==1,"mixed sessions")
    save("g6_capi_sm"+arch,dict(arch=arch,rows=rows,sources=sources,passed=all(map(passed,rows)),
         protocol="AB/BA untaped versus taped+backward. Mixed/narrow engine blocks 5/10/5. "
                  "C calls including wait nested in Python, preallocated caller tensors, release in backward."))


if __name__=="__main__":
    action = sys.argv[1]
    clean(action in ("speed","collect","images","baseline"))
    if action not in ("anchors","thresh_shift","collect"):
        require(os.environ.get("SWG_GPU_LOCK_HELD")=="1","GPU lock required")
    dict(baseline=images,images=inspect,anchors=anchors,thresh_shift=thresh_shift,
         permutations=permutations,speed=speed,collect=collect)[action]()
