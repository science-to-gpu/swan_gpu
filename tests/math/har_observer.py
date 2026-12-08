#!/usr/bin/env python3
"""Build a temporary read-only observer copy of serial SWAN in $WORK, run haringvliet01,
prove byte-for-byte swg_final.hot identity against the pinned serial oracle, and emit
a compact Haringvliet iteration-2 binary replay file for bench_math_cuda_{strict,prod}.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def insert_after(lines, anchor, insertion, start_idx=0):
    for i in range(start_idx, len(lines)):
        if anchor in lines[i]:
            return lines[: i + 1] + [insertion] + lines[i + 1 :], i + 1
    raise RuntimeError(f"Anchor not found: {anchor!r} (from line {start_idx})")


def insert_before(lines, anchor, insertion, start_idx=0):
    for i in range(start_idx, len(lines)):
        if anchor in lines[i]:
            return lines[:i] + [insertion] + lines[i:], i + 1
    raise RuntimeError(f"Anchor not found: {anchor!r} (from line {start_idx})")


def find_line(lines, needle):
    for i, l in enumerate(lines):
        if needle in l:
            return i
    raise RuntimeError(f"Line not found: {needle!r}")


def patch_serial_copy(build_dir, math_test_dir):
    shutil.copy2(os.path.join(math_test_dir, "har_observer.c"), build_dir)
    shutil.copy2(os.path.join(math_test_dir, "har_replay_fmt.h"), build_dir)

    # 1. swancom1.f: SWOMPU begin/end visit + SINTGRL dynamic tanhf hooks
    p1 = os.path.join(build_dir, "swancom1.f")
    l1 = open(p1).readlines()
    idx_swompu = find_line(l1, "SUBROUTINE SWOMPU")
    l1, _ = insert_after(
        l1,
        "IF ( IDTOT.GT.0 ) THEN",
        "        CALL SWG_OBS_BEGIN_VISIT(ITER,SWPDIR,IXCGRD(1),IYCGRD(1),\n"
        "     &    KCGRD(1),MXC,MYC,MCGRD,MSC,SPCSIG,GRAV,PI,PI2,PWCAP(1),\n"
        "     &    PWCAP(12),PQUAD(3),PQUAD(4),PQUAD(5),PTRIAD(1),PTRIAD(2),\n"
        "     &    PTRIAD(4))\n",
        start_idx=idx_swompu,
    )
    l1, _ = insert_before(
        l1,
        " 700    CONTINUE",
        "        CALL SWG_OBS_END_VISIT()\n",
        start_idx=idx_swompu,
    )
    idx_sint = find_line(l1, "SUBROUTINE SINTGRL")
    l1, _ = insert_after(
        l1,
        "SIGM_WAM = SQRT(GRAV*KM_WAM*TANH(KM_WAM*DEP2(KCGRD(1))))",
        "          CALL SWG_OBS_SINTGRL_SIGM(KM_WAM,DEP2(KCGRD(1)),SIGM_WAM)\n",
        start_idx=idx_sint,
    )
    l1, _ = insert_after(
        l1,
        "(TANH(PTRIAD(4)/URSELL(KCGRD(1)))-1.)",
        "              CALL SWG_OBS_SINTGRL_BIPH(URSELL(KCGRD(1)),\n"
        "     &          BIPHAS(KCGRD(1)))\n",
        start_idx=idx_sint,
    )
    open(p1, "w").writelines(l1)

    # 2. swancom2.f: FRABRE + SWCAP (IWCAP=7) hooks
    p2 = os.path.join(build_dir, "swancom2.f")
    l2 = open(p2).readlines()
    idx_fr = find_line(l2, "SUBROUTINE FRABRE")
    l2, _ = insert_before(
        l2,
        "!     End of subroutine FRABRE",
        "      CALL SWG_OBS_FRABRE(B,QBLOC)\n",
        start_idx=idx_fr,
    )
    idx_wcap = find_line(l2, "SUBROUTINE SWCAP ")
    idx_wcap7 = find_line(l2[idx_wcap:], "WCAP(IS) = FBR * PWCAP(1)") + idx_wcap
    l2, _ = insert_after(
        l2,
        "        END DO",
        "        CALL SWG_OBS_SWCAP(ISSTOP,UFRIC,SIGM_10,KM_WAM,EF,\n"
        "     &    KWAVE(1,1),CGO(1,1),C_K,WCAP)\n",
        start_idx=idx_wcap7,
    )
    open(p2, "w").writelines(l2)

    # 3. swancom4.f: SWSNL2 (DIA) + SWDCTA hooks
    p4 = os.path.join(build_dir, "swancom4.f")
    l4 = open(p4).readlines()
    idx_nl2 = find_line(l4, "SUBROUTINE SWSNL2")
    l4, _ = insert_after(
        l4,
        "CONS   = SNLC1 * ( 1. + SNLCS1/X * (1.-SNLCS2*X) * EXP(X2))",
        "      CALL SWG_OBS_SWSNL2(SNLC1,X,CONS)\n",
        start_idx=idx_nl2,
    )
    idx_dcta = find_line(l4, "SUBROUTINE SWDCTA")
    l4, _ = insert_after(
        l4,
        "BETA = PTRIAD(1) / FT2 * SINBPH * KM**(2.-P)",
        "        CALL SWG_OBS_SWDCTA(KM,BIPH,FT2,BETA)\n",
        start_idx=idx_dcta,
    )
    open(p4, "w").writelines(l4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--serial-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-hot-sha", required=True)
    args = ap.parse_args()

    bdir = os.path.join(args.work, "har_obs_build")
    rdir = os.path.join(args.work, "har_obs_run")
    shutil.rmtree(bdir, ignore_errors=True)
    shutil.rmtree(rdir, ignore_errors=True)
    shutil.copytree(args.serial_dir, bdir)

    math_test_dir = os.path.join(args.root, "tests", "math")
    patch_serial_copy(bdir, math_test_dir)

    # Compile ONLY har_observer.c and the 3 hooked Fortran units with exact -O flags, then link.
    fflags = ["-O", "-w", "-fno-second-underscore", "-fallow-argument-mismatch"]
    subprocess.run(["gcc", "-O2", "-c", "har_observer.c", "-o", "har_observer.o"], cwd=bdir, check=True)
    for unit in ("swancom1", "swancom2", "swancom4"):
        subprocess.run(["gfortran", *fflags, "-c", f"{unit}.f", "-o", f"{unit}.o"], cwd=bdir, check=True)

    # Extract SWAN_OBJS from Makefile by letting make print or linking all .o except swanhcat.o
    objs = sorted(f for f in os.listdir(bdir) if f.endswith(".o") and f != "swanhcat.o")
    subprocess.run(["gfortran", *fflags, *objs, "-o", "swan_obs.exe"], cwd=bdir, check=True)

    # Stage & run haringvliet01
    subprocess.run(
        [sys.executable, os.path.join(args.root, "oracle", "tools", "caseman.py"), "stage", "haringvliet01", rdir],
        check=True,
    )
    env = dict(os.environ)
    env["SWG_OBS_OUT"] = os.path.abspath(args.out)
    with open(os.path.join(rdir, "console.log"), "w") as logf:
        subprocess.run([os.path.join(bdir, "swan_obs.exe")], cwd=rdir, env=env, stdout=logf, stderr=subprocess.STDOUT, timeout=180, check=True)

    got_sha = sha256_file(os.path.join(rdir, "swg_final.hot"))
    if got_sha != args.ref_hot_sha:
        sys.stderr.write(f"FATAL: observer hotfile mismatch! got={got_sha} ref={args.ref_hot_sha}\n")
        sys.exit(1)

    shutil.rmtree(bdir, ignore_errors=True)
    shutil.rmtree(rdir, ignore_errors=True)
    sz = os.path.getsize(args.out)
    print(f"[har_observer] BIT-IDENTICAL hotfile ({got_sha}), wrote {args.out} ({sz} bytes)")


if __name__ == "__main__":
    main()
