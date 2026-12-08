#!/usr/bin/env bash
# Regression gate of lane hotfix-xytst (dev-record; ADR-0004 §5, review K9, FINDINGS S17).
#
# SWAN 41.51 allocates XYTST only inside its TEST command (swanpre1.ftn:581-615). The host glue used
# SIZE(XYTST) unconditionally (host/src/swghost.f90), so every deck without TEST stopped in SWGPRE with
# "SWAN_GPU dispatch failed (status -1):" and a blank reason. This test runs, with the pinned serial
# oracle and with the hosted `swangpu` of this checkout:
#   refrac             official deck, "TEST 1,0"         (XYTST allocated with extent 0)
#   refrac_testpoints  same deck, TEST with two POINTS   (XYTST allocated with extent 4 = 2 indices x 2 points,
#                      registered values 13 51 4 8 = the deck's IJ 12 50 3 7 plus one, RETSTP swanpre2.ftn:6226-6227)
#   refrac_notest      same deck, the TEST line removed  (XYTST unallocated; fast)
#   canairy_parent     operational deck without TEST     (XYTST unallocated; the case that was blocked)
# and requires for each: normal end, every output byte-identical to the serial oracle (PRINT by the
# ' SWG: ' rule of tests/core/gate_m0_core.py), a capsule that verifies with both readers, a clean
# host read-back, and XYTST as an i32 rank-1 capsule entry of the expected extent, lower bound 1 and
# exactly the expected values (the host read-back only compares with what the same producer registered).
# MUTANT (built here from a shadow copy of host/src): the ALLOCATED(XYTST) guard removed must stop the
# no-TEST deck again (no norm_end, status exactly -1), and the failure reason in PRINT must be the field,
# its shape and the core's own error text "null data for 'XYTST'" (never blank, never the glue's
# placeholder "no error text from libswg").
#
# Usage: tests/core/test_xytst_unalloc.sh [--out DIR]      (DIR below $SWG_DATA; default $SWG_DATA/hotfix-xytst)
# Writes DIR/gate.json; run directories are deleted case by case. CPU only (no GPU command). Exit 0 = PASS.
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/scripts/host.sh"
OUT="$SWG_DATA/hotfix-xytst"
[[ "${1:-}" == --out ]] && OUT="$2"
OUT="$(readlink -m "$OUT")"
case "$OUT" in "$(readlink -m "$SWG_DATA")"/*) ;; *) echo "[xytst] --out must be below $SWG_DATA" >&2; exit 2 ;; esac
WORK="$OUT/xytst_work"
rm -rf -- "$OUT/xytst_work"
mkdir -p "$WORK"

# ----------------------------------------------------------------------------------------------
# checker (python of the toolchain, standard library + the compare rule of the m0-core gate)
read -r -d '' PYCHK <<'PY' || true
import datetime, hashlib, json, os, re, struct, subprocess, sys
mode, a = sys.argv[1], dict(zip(sys.argv[2::2], sys.argv[3::2]))
root, work = a["--root"], a["--work"]
sys.path.insert(0, os.path.join(root, "tests", "core"))
import gate_m0_core as G   # compare_run_dirs (PRINT rule), read_record
RESULTS = os.path.join(work, "results.jsonl")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def out_of(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    return p.returncode, p.stdout

def ended(d):
    return os.path.exists(os.path.join(d, "norm_end")) and int(open(d + ".rc").read()) == 0

def fatal_lines(d):
    """the SWAN_GPU error lines of PRINT / Errfile (what the user sees when the dispatch fails)"""
    got = []
    for f in ("PRINT", "Errfile"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            got += [f + ": " + l.rstrip() for l in open(p, encoding="latin-1") if "SWAN_GPU" in l]
    return got

def capsule_entry(path, want):
    """header of one capsule record (format v1, layout as in tests/core/capsule_check.py)"""
    data, off = open(path, "rb").read(), 16
    while data[off:off + 8] != b"SWGCEND1" and len(data) - off >= 120:
        magic, klass, dtype, rank = struct.unpack_from("<IIII", data, off)
        shape = struct.unpack_from("<4q", data, off + 16)
        lbound = struct.unpack_from("<4q", data, off + 48)
        count, nbytes, flags, name_len, unit_len = struct.unpack_from("<QQIII", data, off + 80)
        name = data[off + 120:off + 120 + name_len].decode("ascii")
        if name == want:
            p0 = off + 120 + name_len + unit_len + (8 - (name_len + unit_len) % 8) % 8
            return {"klass": klass, "dtype": dtype, "rank": rank, "shape": list(shape[:rank]), "lbound": list(lbound[:rank]), "count": count, "bytes": nbytes, "has_sentinel": flags,
                    "values": list(struct.unpack_from("<%di" % count, data, p0)) if dtype == 1 and count <= 16 else None}
        off += 120 + name_len + unit_len + (8 - (name_len + unit_len) % 8) % 8 + nbytes + (8 - nbytes % 8) % 8 + 8
    return None

def check():
    name, has_test, extent = a["--name"], a["--has-test"] == "1", int(a["--xytst"])
    values = [int(v) for v in a["--xytst-values"].split(",") if v]
    ref, hosted, mut = (os.path.join(work, k + "_" + name) for k in ("serial", "hosted", "mutant"))
    c, ev = {}, {}
    deck = open(os.path.join(hosted, "INPUT"), encoding="latin-1").read()
    ev["deck_sha256"] = sha256(os.path.join(hosted, "INPUT"))
    c["deck.test_command_present_as_declared"] = bool(re.search(r"(?im)^\s*TEST", deck)) == has_test
    c["deck.same_for_serial_and_hosted"] = ev["deck_sha256"] == sha256(os.path.join(ref, "INPUT"))
    c["serial.normal_end"] = ended(ref)
    c["hosted.normal_end"] = ended(hosted)
    ev["hosted_exit"] = int(open(hosted + ".rc").read())
    ev["hosted_swan_gpu_messages"] = fatal_lines(hosted)
    for k in ("hosted.byte_identical_to_serial_oracle", "hosted.fortran_fallback_recorded", "capsule.verifies_and_readback_clean", "capsule.xytst_entry_canonical",
              "capsule.xytst_lbound_1_and_values_exact"):
        c[k] = False
    if c["serial.normal_end"] and c["hosted.normal_end"]:
        cmp_ = G.compare_run_dirs(ref, hosted)
        ev["compare"] = cmp_
        c["hosted.byte_identical_to_serial_oracle"] = bool(cmp_["identical"])
        recs = G.read_record(hosted)
        ev["dispatches"], ev["backend"] = len(recs), sorted({r["backend"] for r in recs})
        ev["reason"] = recs[0]["reason"] if recs else None
        # L0243: strict 22/691 gpu-validated promotion admits refrac/refrac_notest/canairy_parent on CUDA
        # (with snapshot_elided=true), while refrac_testpoints (NPTST > 0, tcase.cpp:440) stays on Fortran fallback.
        is_fallback = has_test and extent > 0
        c["hosted.fortran_fallback_recorded"] = len(recs) >= 1 and (
            (ev["backend"] == ["fortran"] and all(r["synced_from_host"] for r in recs)) if is_fallback
            else (ev["backend"] == ["cuda"] and all(r.get("snapshot_elided") for r in recs)))
        cap = os.path.join(work, "caps_" + name + ".0001.swgc")
        if recs and os.path.exists(cap):
            rc, o = out_of([a["--replay"], "--verify", cap])
            m = re.search(r"VERIFY OK .* id (\w+) records (\d+) .*canonical yes state_crc (\w+)", o)
            rcp, op = out_of([sys.executable, "-I", os.path.join(root, "tests", "core", "capsule_check.py"), cap])
            py = json.loads(op) if rcp == 0 else {"valid": False, "error": op[-300:]}
            r0 = recs[0]
            ev["capsule"] = {"verify": o.strip()[:300], "python_valid": py.get("valid"), "id": py.get("id"), "records": py.get("records"), "bytes": py.get("bytes"),
                             "state_crc": py.get("state_crc"), "host_readback_entries": r0["capsule_readback_entries"],
                             "host_readback_mismatches": r0["capsule_readback_mismatches"], "host_capsule_id": r0["capsule_id"], "host_state_crc": r0["state_crc_pre"]}
            c["capsule.verifies_and_readback_clean"] = bool(
                rc == 0 and m and py.get("valid") and m.group(1) == py["id"] == r0["capsule_id"]
                and int(m.group(2)) == py["records"] == r0["capsule_readback_entries"] + py["by_class"]["meta"]
                and r0["capsule_readback_entries"] > 100 and r0["capsule_readback_mismatches"] == 0
                and m.group(3) == py["state_crc"] == r0["state_crc_pre"])
            e = capsule_entry(cap, "XYTST")
            ev["capsule"]["XYTST"] = e
            # class 1 = case, dtype 1 = i32 (src/abi/swg.h); extent as SWAN allocates it (swanpre1.ftn:603-613),
            # the empty entry for a deck without TEST
            c["capsule.xytst_entry_canonical"] = bool(e and e["klass"] == 1 and e["dtype"] == 1 and e["rank"] == 1 and e["has_sentinel"] == 0
                                                      and e["shape"] == [extent] and e["count"] == extent and e["bytes"] == 4 * extent)
            # the payload itself: Fortran lower bound 1 and the registered test-point indices, value for value
            # (a producer that registers other values of the right extent passes every check above)
            c["capsule.xytst_lbound_1_and_values_exact"] = bool(e and len(values) == extent and e["lbound"] == [1] and e["values"] == values)
    res = {"deck": name, "has_test": has_test, "xytst_extent_expected": extent, "xytst_values_expected": values, "checks": c, "evidence": ev}
    if name == "refrac_notest":
        note, lines = a["--mutant-note"], fatal_lines(mut) if os.path.isdir(mut) else []
        status, reason = None, ""
        for l in lines:
            m = re.search(r"SWAN_GPU dispatch failed \(status (-?\d+)\):(.*)$", l)
            if m:
                status, reason = int(m.group(1)), m.group(2).strip()
        no_end = os.path.isdir(mut) and not os.path.exists(os.path.join(mut, "norm_end"))
        # SWG_ERR_ARG = -1 (src/abi/swg.h): the core rejects the null data pointer of the unallocated array
        killed = bool(no_end and status == -1)
        # "field 'XYTST' shape (n): <text of swg_last_error()>" with the core's own text (src/abi/abi.cpp:352), whole
        # line: the glue's placeholder "no error text from libswg" (LASTERR returned nothing) is not accepted
        named = bool(killed and re.fullmatch(r"field 'XYTST' shape \(-?\d+\): null data for 'XYTST'", reason))
        res["mutants"] = {"guard_removed.no_test_deck_stops_again": {"killed": killed, "evidence": {"build": note, "norm_end_absent": bool(no_end), "status": status, "messages": lines}},
                          "guard_removed.reason_names_field_shape_and_core_error": {"killed": named, "evidence": {"reason": reason}}}
    with open(RESULTS, "a") as f:
        f.write(json.dumps(res) + "\n")
    bad = [k for k, v in c.items() if not v] + ["mutant " + k for k, v in res.get("mutants", {}).items() if not v["killed"]]
    print("[xytst] %-15s %s%s" % (name, "ok" if not bad else "FAIL: " + ", ".join(bad),
                                   "" if not bad else "  " + " | ".join(ev["hosted_swan_gpu_messages"][:2])), flush=True)

def finish():
    res = [json.loads(l) for l in open(RESULTS)] if os.path.exists(RESULTS) else []
    pin = G.read_pin(os.path.join(root, "cmake", "oracle_pin.txt"))
    serial_sha = sha256(a["--serial"])
    checks = {"oracle.serial_is_pinned_reference": serial_sha == pin["exe_sha256"]}
    mutants = {}
    for r in res:
        checks.update({r["deck"] + "." + k: v for k, v in r["checks"].items()})
        mutants.update(r.get("mutants", {}))
    decks = [r["deck"] for r in res]
    checks["decks.all_four_ran"] = decks == ["refrac", "refrac_testpoints", "refrac_notest", "canairy_parent"]
    _, commit = out_of(["git", "-C", root, "rev-parse", "HEAD"])
    _, dirty = out_of(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"])
    ok = all(checks.values()) and len(mutants) == 2 and all(m["killed"] for m in mutants.values())
    gate = {"lane": "hotfix-xytst", "gate": "tests/core/test_xytst_unalloc.sh", "pass": ok, "commit": commit.strip(), "dirty": bool(dirty.strip()),
            "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "checks_passed": sum(checks.values()), "checks_total": len(checks),
            "mutants_killed": sum(m["killed"] for m in mutants.values()), "mutants_total": len(mutants),
            "failed": [k for k, v in checks.items() if not v] + ["mutant " + k for k, m in mutants.items() if not m["killed"]],
            "oracle": {"exe_sha256": serial_sha, "pin": pin["exe_sha256"]}, "swangpu_sha256": sha256(a["--swangpu"]),
            "cpus": os.environ.get("SWG_CPUS"), "checks": checks, "mutants": mutants, "decks": res}
    path = os.path.join(a["--out"], "gate.json")
    with open(path, "w") as f:
        json.dump(gate, f, indent=1)
        f.write("\n")
    print("[xytst] %s  checks %d/%d  mutants %d/%d  commit %s%s -> %s" % ("PASS" if ok else "FAIL", gate["checks_passed"], gate["checks_total"],
          gate["mutants_killed"], gate["mutants_total"], gate["commit"][:12], " (DIRTY)" if gate["dirty"] else "", path), flush=True)
    for k in gate["failed"]:
        print("[xytst]   failed: " + k)
    return 0 if ok else 1

sys.exit(check() if mode == "check" else finish())
PY

# --- executables of THIS checkout: pinned serial oracle + hosted swangpu (incremental build = fresh)
SERIAL="$ROOT/oracle/build/serial/swan.exe"
[[ -x "$SERIAL" ]] || "$ROOT/scripts/build_oracle.sh" serial > "$WORK/build_oracle.log" 2>&1
"$ROOT/scripts/build.sh" cuda > "$WORK/build_host.log" 2>&1 || { tail -30 "$WORK/build_host.log" >&2; exit 1; }
SWANGPU="$ROOT/build/cuda/host/swangpu"
[[ -x "$SERIAL" && -x "$SWANGPU" ]] || { echo "[xytst] missing serial oracle or swangpu" >&2; exit 1; }

# --- MUTANT build: shadow root (links to the checkout, own copy of host/src) with the guard removed
GUARD='IF (ALLOCATED(XYTST)) THEN'
M="$WORK/mroot"
mkdir -p "$M/host/src" "$WORK/build/mutant"
ln -s "$ROOT/scripts" "$M/scripts"; ln -s "$ROOT/external" "$M/external"; ln -s "$ROOT/oracle" "$M/oracle"
ln -s "$ROOT/host/patches" "$M/host/patches"
cp "$ROOT"/host/src/*.f90 "$M/host/src/"
MUTANT=""; MUTANT_NOTE="guard line '$GUARD' not found exactly once in host/src/swghost.f90"
if [[ "$(grep -cF "$GUARD" "$M/host/src/swghost.f90")" == 1 ]]; then
  sed -i "s/$GUARD/IF (.TRUE.) THEN/" "$M/host/src/swghost.f90"
  if "$ROOT/host/build_host.sh" "$M" "$WORK/build/mutant/host" "$ROOT/build/cuda/libswg_host.so" > "$WORK/build_mutant.log" 2>&1; then
    MUTANT="$WORK/build/mutant/host/swangpu"; MUTANT_NOTE="built with the guard replaced by IF (.TRUE.) THEN"
  else
    MUTANT_NOTE="mutant host build failed: $(tail -3 "$WORK/build_mutant.log" | tr '\n' ' ')"
  fi
fi

# --- one run: stage (sha256-verified inputs) → optional deck edit → execute pinned to the lane's CPUs
run() {  # run <exe> <case> <asis|testpoints|notest> <dir> [ENV=VALUE ...]; SWAN's exit status goes to <dir>.rc
  local exe="$1" case="$2" variant="$3" dir="$4"; shift 4
  python3 -I "$ROOT/oracle/tools/caseman.py" stage "$case" "$dir"
  if [[ "$variant" != asis ]]; then
    [[ "$(grep -ciE '^[[:space:]]*TEST' "$dir/INPUT")" == 1 ]] || { echo "[xytst] $case: expected exactly one TEST line" >&2; exit 1; }
    if [[ "$variant" == notest ]]; then sed -i -E '/^[[:space:]]*[Tt][Ee][Ss][Tt]/d' "$dir/INPUT"
    else sed -i -E 's/^[[:space:]]*[Tt][Ee][Ss][Tt].*$/TEST 1,0 POINTS IJ 12 50 3 7/' "$dir/INPUT"; fi
  fi
  local rc=0
  ( cd "$dir" && env "$@" nice -n 19 taskset -c "$SWG_CPUS" timeout "${SWG_CASE_TIMEOUT:-900}" "$exe" > stdout.txt 2> stderr.txt ) || rc=$?
  echo "$rc" > "$dir.rc"
}

# case : deck variant : deck has TEST : expected extent of XYTST : expected values of XYTST
# (testpoints: "POINTS IJ 12 50 3 7" is stored as index + 1, RETSTP swanpre2.ftn:6226-6227 -> 13 51 4 8)
for spec in refrac:asis:1:0: refrac:testpoints:1:4:13,51,4,8 refrac:notest:0:0: canairy_parent:asis:0:0:; do
  IFS=: read -r case variant has_test extent values <<< "$spec"
  name="$case"; [[ "$variant" != asis ]] && name="${case}_$variant"
  run "$SERIAL"  "$case" "$variant" "$WORK/serial_$name"
  run "$SWANGPU" "$case" "$variant" "$WORK/hosted_$name" SWG_CAPSULE="$WORK/caps_$name" SWG_STATE_CRC=1
  if [[ "$name" == refrac_notest && -n "$MUTANT" ]]; then
    run "$MUTANT" "$case" "$variant" "$WORK/mutant_$name"
  fi
  python3 -I -c "$PYCHK" check --root "$ROOT" --work "$WORK" --name "$name" --has-test "$has_test" --xytst "$extent" --xytst-values "$values" \
    --replay "$ROOT/build/cuda/swg-replay" --mutant-note "$MUTANT_NOTE"
  # generate → check → delete, case by case (exact paths)
  rm -rf -- "$WORK/serial_$name" "$WORK/hosted_$name" "$WORK/mutant_$name"
  rm -f -- "$WORK/caps_$name.0001.swgc" "$WORK/serial_$name.rc" "$WORK/hosted_$name.rc" "$WORK/mutant_$name.rc"
done

rc=0
python3 -I -c "$PYCHK" finish --root "$ROOT" --work "$WORK" --out "$OUT" --serial "$SERIAL" --swangpu "$SWANGPU" || rc=$?
rm -rf -- "$OUT/xytst_work"
exit $rc
