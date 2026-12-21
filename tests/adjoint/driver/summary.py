"""Bind the individual production receipts and refuse incomplete evidence."""
from pathlib import Path
import os
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_v31 import validate_reuse, validate_target3, validate_thresh_r, validate_thresh_shift


def verify_v31_receipts(t3, tr, ts, ru, proof, head):
    """Strictly validate all v3.1.0 receipts; shared by summary.py and mutant rejection tests."""
    validate_target3(t3, proof)
    validate_thresh_r(tr, proof)
    validate_thresh_shift(ts, head)
    validate_reuse(ru)


def main():
    from live import D, LIB, E, require, ac
    from release import HEAD, R, PIN, TIMING_PIN, DECKS, TIMING, BASE, clean, collect
    from fd import KEYS, matrix
    from recheck import rescore

    ORACLE = clean()
    dest = R/"v3_polish_summary.json"
    dest.unlink(missing_ok=True)
    library = E.sha256_file(LIB)
    digests = {}

    def load(name,bound=True):
        path = R/(name+".json")
        result = E.load_strict(path)
        digests[name] = E.sha256_file(path)
        if bound:
            require(result['commit']==HEAD and result['library']==library,name+" stale receipt")
            return result['data']
        return result

    def log(name):
        path = D/"logs"/(HEAD+"."+name)
        digests[name+".log"] = E.sha256_file(path)
        text = path.read_text()
        if name not in ("pre","verifier"):
            require("ACQUIRED" in text and "released (rc=0)" in text, name+" lock/status")
        return text

    proof = load('fixtures',False)
    for tag in ('warm','westh','komen','lta','lta_off','varwi_westh','varwi_komen','komen10','komen25','westh15','westh25',
                'wind','surf','off/warm','off/westh','convention/surf','fetch','madsen','collins',*TIMING):
        f = proof[tag]
        require(f['build']==HEAD[:12] and f['oracle'] in (PIN, TIMING_PIN) and f['hot'][0]==f['hot'][1] and
                E.sha256_file(D/(tag+'.0001.swgc'))==f['capsule'] and
                E.sha256_file(D/(tag+'.oracle.bin'))==f['reference'],tag+' attestation')
    a1 = proof["overwrite"]
    require(a1["prescribed"]==0<a1["interior"], "hot perturbation")
    require(proof["fetch"]["K"]==2 and [(r["iter"],r["iwind"],r["iwcap"]) for r in
            proof["fetch"]["precor"]["attest"]]==[(1,2,0),(2,5,7)], "PRECOR to GEN3")
    baseline = load("baseline",False)
    images = load("images")
    require(images["reference"]==baseline["commit"]==BASE and images["rpath"]==[] and
            E.sha256_file(D/"lib/libswg_adjoint.so.1")==library, "library binding")
    for name,ref in baseline["libs"].items():
        require(images["forward"][name]["cubins"]==ref["cubins"] and ref["cubins"],name+" identity")
    require(images['spills']==images['ptx']==0 and images['symbols']==sorted("T "+k for k in ac._SIGS)
            and images["soname"]=="libswg_adjoint.so.1","binary")
    negative = load("negative")
    require(negative["shift"]==ac.E_INTERNAL and negative["shift_arena_bytes"]>0
            and "native AC2/column offset mismatch" in negative["shift_reason"], "shift control")
    diag = load("diagnostic",False)
    require(negative["trip_pivots"]>0==negative["drop_pivots"] and negative["A1_cpu"]>0 and
            negative["A1_cuda"]>0 and negative["reseed"] and negative["failed_case_status"]==[0,ac.E_NONFINITE]
            and negative["failed_case_k"]==[4,4],"controls")
    statuses = {v for v in negative.values() if E.is_exact_int(v)}|{diag['internal'],diag['certificate']}
    require(set(range(-11,0))<=statuses,"status coverage")
    cases = load('cases')
    require(set(cases)=={'warm','westh','komen','off/warm','off/westh',*DECKS},"decks")
    families = set()
    for tag,v in cases.items():
        r = v["receipt"]
        require(v['compared']>0 and r['status']==0 and r['n_replay_mismatches']==0 and
                r['g4_action_weighted_ratio']<=1.e6 and r['k_executed']==proof[tag]['K'],"case")
        families.update(v.get('vjp',{}))
    require(set(KEYS)==families,"case families")
    batch = load('batch')
    require(len({v[0] for v in batch["distinct_HS"]})==4,"G=B")
    t3 = load('target3')
    tr = load('thresh_r')
    ts = load('thresh_shift')
    ru = load('reuse')
    verify_v31_receipts(t3, tr, ts, ru, proof, HEAD)
    perms = load('permutation')
    require(len(perms)==2 and all(r['perms']==r['reps']==20 and r['replay_diffs']==0 for r in perms),"permutation")
    anchors = [b for record in load("anchors") for b in record['blocks']]
    require(len(anchors)==44 and all(b["live"] and len(b['pairs'])>=8 for b in anchors),"derivatives")
    bridge = load("pybridge",False)
    require(bridge["git_commit"]==HEAD and not bridge['git_dirty'] and bridge["tests_passed"]==bridge["ubsan_tests_run"]==130 and
            bridge["mutants_count"]==len(bridge["mutants_compiled_and_killed"])==12 and
            bridge["ubsan_pass"] and bridge["verdict"]=="PASS" and bridge["pyc_count"]==0,"pybridge")
    convention = load("conventions")
    require(convention["compared"]>0 and convention["bit_diffs"]==0 and
            set(convention["vjp"])=={"HS","DIR","DSPR","DISSURF"} and
            all(row["mixed_bc_bins"]>0 and row["mixed_bit_diffs"]==0 and set(row["fp64"])=={"depth","bc_spec"}
                for row in convention["vjp"].values()), "mixed convention VJPs")
    spill = load("spill")
    require(set(spill)=={"madsen","collins","komen","warm"} and all(
        r["compared"]>0 and r["pinned"]>0 and (r["B"],r["K"])==(2,4) for r in spill.values()), "host spill")
    san = {}
    for tool in ("memcheck","initcheck","racecheck"):
        for prefix in ("","spill-"):
            name = prefix+tool
            text = log(name)
            expected = ("RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)" if tool=="racecheck"
                        else "ERROR SUMMARY: 0 errors")
            require(text.count("SUMMARY:")==1 and expected in text and "========= Warning" not in text, name)
            if prefix:
                for d,v in spill.items():
                    require(f"host_spill {d} 2 4 {v['pinned']}" in text,name+" "+d)
            else:
                require("sanitizer batch complete 2 1" in text,name)
            san[name] = dict(errors=0,warnings=0,hazards=0,sha256=digests[name+".log"])
    for key in ("checks","images","negative","permutations","B4","diagnostic","boundary"):
        log(key)
    for deck in TIMING:
        for b in (1,8):
            log(f"timing-{deck}-{b}")
    collect()
    performance = load("g6_capi_sm"+os.environ["SWG_CUDA_ARCH"])
    tests = log("verifier")
    require(re.search(r"Ran 34 tests in ",tests) and tests.strip().endswith("OK"),"verifier controls")
    g5 = load("g5_recheck")
    require(E.exact_equal(g5,rescore()) and sum(r["iterations"] for r in g5["decks"].values())==84,"S3 recheck")
    pre = log("pre").strip().splitlines()[-1]
    require(pre.startswith("pre_critic PASS "),"pre-critic")
    fd = load("b4_matrix")
    require(E.exact_equal(fd,matrix(load("B4"))),"FD matrix binding")
    status = "PASS" if fd["passed"] and performance["passed"] else "FAIL"
    summary = dict(schema="swg.adjoint.v3_polish.v1",commit=HEAD,dirty=False,oracle_sha256=ORACLE,oracle_prefix=ORACLE[:8],
                   library_sha256=library,abi=1,exports=images["symbols"],soname=images['soname'],spills=images["spills"],
                   rpath=images["rpath"],ptx=images["ptx"],mutants=bridge["mutants_count"],verifier_tests=34,sanitizers=san,pybridge=bridge['tests_passed'],ubsan=bridge['ubsan_tests_run'],
                   pre_critic=pre,A1=a1,controls=negative,diagnostic=diag,B4=fd,status=status,
                   G1=dict(bit_diffs=0,spectral_bins=sum(r['compared'] for r in cases.values()),
                           off_capsule=['warm','westh'],forward_reference=images['reference']),
                   G2=dict(convention=convention,host_spill=spill,cases=cases,batch=batch,permutations=perms,
                           repeated_backward_diffs=0,target3=t3,thresh_r=tr,thresh_shift=ts,reuse=ru),
                   G3a=dict(blocks=len(anchors),pairs=sum(len(b['pairs']) for b in anchors)),
                   G3b="PASS" if fd["passed"] else "FAIL",G4=dict(max_ratio=max(r['receipt']['g4_action_weighted_ratio'] for r in cases.values())),
                   G5=g5,
                   G6=performance,receipts_sha256=digests)
    print(status,E.atomic_dump_json(summary,dest))
    require(status=="PASS",f"B4={fd['counts']} G6={performance['passed']}")


if __name__ == "__main__":
    main()
