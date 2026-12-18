#!/usr/bin/env python3
"""Promotion judge of the strict gpu-validated feature rows (lane m1b-admit-promote, repaired by lane m2-promote-judge-fix
for main @ b4513cd + lane stage2-s2-session-glue + lane v22-xnl-release: 37 strict gpu-validated + 71 gpu-implemented rows, 50 admission probes, exact named CTest inventory,
post-#28 promoted rows (friction.ibot=2/3, friction.varfr=1, LaddsFixture DISSURF tuples) with adjacent negatives,
identity-bound resume records and branch witnesses of the main hotfixes 14293d2 / ec73f8b).

Run by scripts/gate_m1b_admit_promote.sh from a clean detached checkout (cuda + cpu builds). Each step writes its checks
atomically to <work>/checks.<step>.jsonl (strict JSON records name / ok / ev; a retry REPLACES the file) and a
<step>.done bound to the sha AND the identity key of its phase (ident.json) only when every check passed.
Expectations are PRE-REGISTERED below from a source reading of main @ b4513cd (features.yaml, src/abi/gate.cpp,
tests/m1pos/m1pos_admit.cpp, the CMake add_test calls), never from observed output, and every count is an equality.
Steps (--step NAME):
  admit_unit     build/cuda/m1pos_admit (strict), m1pos_admit_prod (prod), m1pos_admit_unval_arch (strict build, gate
                 compiled with SWG_VALIDATED_CUDA_ARCHS_OK=0), build/cpu-asan/m1pos_admit: rc 0, the exact ordered
                 manifests of the 20 unfixtured arms (ADMIT_ARMS), the 18 Sol #4 ladds_arms (LADDS_ARMS), the 50 gate
                 probes (PROBES: 12 gate_shape / 6 gate_refuse / 32 gate_impl with their reasons), the C ABI refusal of the
                 synthetic spec, and the final record (failures 0, validated_archs_ok, validated_cap per profile).
  features       tests/m1a/check_features.py on the checkout: rows == kRows, 37 gpu-validated + 71 gpu-implemented (strict),
                 108 gpu-implemented (prod and strict_unvalidated_arch), validated_scope strict, validated_cuda_archs ["61", "120"].
  ptx            cuobjdump -lptx of every shipped release artifact (libswg_host.so, libswg_host_prod.so, swg-serve,
                 swg-serve_prod): rc 0, stdout and stderr split, 0 lines '^PTX file' on stdout.
  prod_host      the RELEASE prod host: host/build_host.sh --lib swg_host_prod -> <work>/build/prod/host/swangpu (DT_NEEDED
                 libswg_host_prod.so).
  hotfix_unit    14293d2 / ec73f8b unit witnesses: build/cuda/m1pos_unit (strict) and m1pos_unit_prod (prod): rc 0,
                 failures 0, the 10e / 10f checks compiled into the binary (tests/m1pos/test_admit_promote_hotfix.py).
  hotfix_m1a_admit  ec73f8b table witnesses on a real release dispatch capsule (m1a_refrac): build/cuda/m1a_admit on cpu
                 and on cuda: KSCIP1 shallow arm and exact threshold built, SWPSEL projection 0 and single-direction
                 sector refused, every check passing.
  deck_<name>    per deck (DECKS): pristine serial SWAN 41.51 (pinned or attested) once, then the RELEASE strict host
                 build/cuda/host/swangpu WITHOUT SWG_ADMIT on the GPU (scripts/gpu_run.sh), optionally the release prod
                 host with SWG_ADMIT=implemented (must refuse) and the release strict host of the cpu build (backend cpu):
                 every output file byte-identical to serial (tests/core/gate_m0_core.py compare rule incl. the PRINT rule;
                 every deck writes an UNFORMATTED hotfile, the LADDS=1 decks binary MAT ADDDIS quantities), the run record
                 witnesses backend / admission / binary / fp_profile / every gate row status, and the dispatch-entry capsule
                 is judged by m1pos_admit --capsule (strict and prod): term set, LADDS, KSPHER, M1-POS verdict, row gate.
                 Suite decks with a pinned reference also check that the serial run reproduces every reference output
                 hash (serial.reproduces_reference: the runtime proof of an attested cross-host oracle). Admitted M1-POS
                 decks report the device EMAX counters (emax_clamp must be 0; emax_negzero / emax_rescale recorded);
                 KSCIP1 tie decks (witness "kscip_tie") re-derive the SND == 2.5 tie from the capsule (float32 exact).
  serve          release swg-serve (strict; no SWG_ADMIT and with it) admits haringvliet01 / canairy_parent / canairy_nest
                 at gpu-validated and solves haringvliet01 on cuda; release swg-serve_prod refuses all three even with
                 SWG_ADMIT=implemented; swg-serve_val admits at gpu-validated without the opt-in, gpu-implemented with it.
Identity (resume and score): `--ident PHASE` writes <work>/ident.json with up to three keys: key_src (git_head, git_dirty,
cuda_arch, validated_cuda_archs, build profiles = CMakePresets.json + CMakeLists.txt digests, toolchain version digests,
GPU name / driver), key_oracle (key_src + serial executable sha256 + oracle pin / attestation digest) and key_bin
(key_oracle + sha256 of every judged binary / DSO). Every steps.jsonl record, <step>.step_ok and <step>.done carries the
key of its phase; a record of another arch, profile, toolchain, binary, oracle or commit is never resumed or scored.
Other modes (every one fails closed with a non-zero exit):
  --score         gate verdict: strict steps.jsonl + <step>.step_ok binding (sha + phase key), per-step check files, EXACT
                  census of check names; writes <out>/gate.json atomically (allow_nan=False). The caller deletes a stale
                  gate.json first.
  --verify-gate   strict re-read of gate.json: sha == --sha, dirty is False, pass is True, every check ok is True, the
                  identity equals --ident-file (ident.json) and its git_dirty is False.
  --step-ok-valid NAME --key K   resume predicate (== the scorer's): steps.jsonl last record rc == 0 (int) with sha and
                  key K + <NAME>.step_ok binds the same.
  --ident PHASE   compute the live identity up to PHASE (key_src / key_oracle / key_bin), write ident.json, print the digest.
  --score --live-ident [--oracle-attest F]   the scorer recomputes the live identity and compares it with ident.json.
  --selftest      CPU-only negative probes of every judge and of the scorer (stale gate.json, bool-as-int, duplicate
                  keys, NaN / 1e309, prod leak, wrong backend, omission, wrong refusal reason, unfixtured-arm admission,
                  PTX counting, check_features tampering, stale resume records of another arch / profile / sha / binary,
                  oracle attestation tampering, capsule / KSCIP1 tie witness).
Usage: test_admit_promote.py --root R --work W --serial S --sha SHA --key KEY --step <name>
"""
import argparse
import contextlib
import copy
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

LANE = "m1b-admit-promote"
PRESET = "cuda"
ENV_SCRUB = ("SWG_ADMIT", "SWG_BACKEND", "SWG_FALLBACK", "SWG_CAPSULE", "SWG_CAPSULE_MAX", "SWG_M1POS_EXECUTOR",
             "SWG_M1POS_MAPPING", "SWG_M1POS_COUNTERS_FAULT", "SWG_TEST_SEAM", "SWG_M1A_MUTANT", "SWG_M1A_ORDER",
             "SWG_M1A_FAIL_ITER", "SWG_BRIDGE_AUDIT", "SWG_STATE_CRC", "SWG_RUN_RECORD")
FULL = "SBOT+SURF+WIND+QUAD+DCTA"     # Cartesian registered set (ds_har / ds_fix / ds_mart / surfspot)
SPH = "SBOT+SURF+WIND+DCTA"           # spherical BSBT registered set (ds_nest; canairy decks at LADDS=0)


def _edit(insert_before_compute=(), replace=(), drop=(), deck=None, files=()):
    """deck variant: optional alternative deck of the case directory (deck = (file name, sha256), staged as INPUT) plus
    extra case-directory files [(name, sha256)], then drop / replace / insert-before-COMPUTE edits on INPUT"""
    return {"insert": list(insert_before_compute), "replace": list(replace), "drop": list(drop), "deck": deck,
            "files": list(files)}


# lane m2-promote-judge-fix: tracked alternative decks of tests/cases/m3_ladds_dissurf (variants_ref.json deck_sha256)
LADDS_COL = ("INPUT_collins_varfr.swn", "0fb66dce72946bbf9a0c6289d27fdaf8e2d3499382a910826a67b63c30c9b2ad")
LADDS_MAD = ("INPUT_madsen_varfr.swn", "f4a94f7de5d900269347a1c989df01d6abe7461801dcd4e0a3c7ff7dbd60d980")
LADDS_COL_FRC = ("m3_ladds_col.frc", "ae015b2ef8984b7d0816f5dcf5624e05c5337c324fe28fd6e915906b9598fc86")
LADDS_MAD_FRC = ("m3_ladds_mad.frc", "d376262723d5707e1d66a7c1bb05c1f3acdb6245ea3c7a8511929621a0068a10")


# name -> spec. src: ("case", case) | ("m2fp", gate_m2fp case) | ("variant", base case, edit).
# expect: "cuda" = admitted by the strict release host and solved on the device; "fortran" = refused (reason substring).
# rows: row-gate verdict at the release level in a strict build; m1pos: m1pos_admissible verdict of the capsule
# (None = not judged); terms / ladds / kspher: capsule values that must hold; prod / cpu: extra release-host runs.
DECKS = {
    "refrac": dict(src=("case", "refrac"), expect="cuda", rows="admit", m1pos="refuse", m1reason="use transport slice",
                   prod=True, cpu=True),
    "m1a_nonstat2": dict(src=("case", "m1a_nonstat2"), expect="cuda", rows="admit", m1pos="refuse", m1reason="nonstationary",
                         cpu=True),
    "m1b_sbot": dict(src=("case", "m1b_sbot"), expect="cuda", rows="admit", m1pos="admit", terms="SBOT", ladds=1),
    "m1b_surf": dict(src=("case", "m1b_surf"), expect="cuda", rows="admit", m1pos="admit", terms="SBOT+SURF+QUAD", ladds=1,
                     prod=True, cpu=True),
    "m1b_wind_cap": dict(src=("case", "m1b_wind_cap"), expect="cuda", rows="admit", m1pos="admit", terms="WIND", ladds=1),
    "m1b_wcap_calm": dict(src=("case", "m1b_wcap_calm"), expect="cuda", rows="admit", m1pos="admit", terms="WIND"),
    "m1b_nl_triad_lta": dict(src=("case", "m1b_nl_triad_lta"), expect="cuda", rows="admit", m1pos="admit",
                             terms="SURF+QUAD+LTA", ladds=1),
    "m1b_nl_triad": dict(src=("case", "m1b_nl_triad"), expect="cuda", rows="admit", m1pos="admit", terms="SURF+QUAD+DCTA",
                         ladds=1, kspher=0, cpu=True),
    "m1b_roi_surfspot_a": dict(src=("case", "m1b_roi_surfspot_a"), expect="cuda", rows="admit", m1pos="admit", terms=FULL,
                               ladds=1, kspher=0, prod=True, cpu=True),
    "m1b_roi_surfspot_b": dict(src=("case", "m1b_roi_surfspot_b"), expect="cuda", rows="admit", m1pos="admit", terms=FULL,
                               ladds=1, kspher=0),
    "m1b_spherical_bsbt": dict(src=("variant", "m1b_spherical", _edit(["PROP BSBT"])), expect="cuda", rows="admit",
                               m1pos="admit", terms="none", ladds=0, kspher=1),
    "haringvliet01": dict(src=("case", "haringvliet01"), expect="cuda", rows="admit", m1pos="admit", terms=FULL, kspher=0,
                          prod=True, cpu=True),
    "ds_har": dict(src=("m2fp", "har_ds0"), expect="cuda", rows="admit", m1pos="admit", terms=FULL, ladds=1, kspher=0),
    "ds_fix": dict(src=("m2fp", "fix_ds0"), expect="cuda", rows="admit", m1pos="admit", terms=FULL, ladds=1, kspher=0),
    "ds_mart": dict(src=("m2fp", "mart_ds0"), expect="cuda", rows="admit", m1pos="admit", terms=FULL, ladds=1, kspher=0,
                    timeout=2400),
    "canairy_parent": dict(src=("case", "canairy_parent"), expect="cuda", rows="admit", m1pos="admit", terms=SPH, kspher=1,
                           prod=True),
    "canairy_nest": dict(src=("case", "canairy_nest"), expect="cuda", rows="admit", m1pos="admit", terms=SPH, kspher=1,
                         prod=True),
    "ds_nest": dict(src=("m2fp", "nest_ds0"), expect="cuda", rows="admit", m1pos="admit", terms=SPH, ladds=1, kspher=1,
                    prod=True, timeout=2400),
    # ---- refused by the strict release host (Fortran path), byte-identical to serial
    "shoal02": dict(src=("case", "shoal02"), expect="fortran", rows="refuse", reason="propagation.irefr=0 is gpu-implemented"),
    "slancur": dict(src=("case", "slancur"), expect="fortran", rows="refuse", reason="current.icur=1 is gpu-implemented"),
    "m1b_sbot_obstacle": dict(src=("variant", "m1b_sbot", _edit(["OBSTACLE TRANSM 0.5 LINE 2000. 1000. 2000. 2000."])),
                              expect="fortran", rows="admit", reason="LADDS != 0"),
    "m1b_sbot_setup": dict(src=("variant", "m1b_sbot", _edit(["SETUP"])), expect="fortran", rows="refuse",
                           reason="setup.lsetup=1 is gpu-implemented"),
    "m1b_spherical": dict(src=("case", "m1b_spherical"), expect="cuda", rows="admit", m1pos="admit",
                          terms="none", ladds=0, kspher=1),
    "m1b_spherical_quad": dict(src=("variant", "m1b_spherical", _edit(["PROP BSBT", "BREAKING", "SET MAXERR 3"], drop=["OFF QUAD"])),
                               expect="cuda", rows="admit", m1pos="admit", terms="SURF+QUAD", ladds=0, kspher=1),
    "m1b_spherical_ladds": dict(src=("variant", "m1b_spherical",
                                     _edit(["PROP BSBT", "BLOCK 'COMPGRID' NOHEAD 'sph_ladds.mat' LAYOUT 3 XP YP DISBOT"])),
                                expect="fortran", rows="admit", m1pos="refuse", m1reason="LADDS=1",
                                reason="LADDS=1 (ADDDIS output) composed with none on a spherical grid", ladds=1, kspher=1),
    "m1b_roi_surfspot_a_alfa": dict(src=("variant", "m1b_roi_surfspot_a", _edit(replace=[("STAT 15", "STAT 15 0.01")])),
                                    expect="fortran", rows="admit", m1pos="refuse", m1reason="PNUMS(30)",
                                    reason="PNUMS(30) /= 0 under-relaxation", terms=FULL, ladds=1),
    # ---- lane m2-promote-judge-fix: rows promoted after #28 (friction.ibot=2/3 + friction.varfr=1, L0302; LaddsFixture
    #      m3_ladds_dissurf DISSURF tuples, L0316) — positive decks on the strict release host ...
    "m3_ibot2_collins_varfr": dict(src=("case", "m3_ibot2_collins_varfr"), expect="cuda", rows="admit", m1pos="admit",
                                   terms="SBOT", ladds=1, kspher=0, cpu=True, ref=True),
    "m3_ibot3_madsen_varfr": dict(src=("case", "m3_ibot3_madsen_varfr"), expect="cuda", rows="admit", m1pos="admit",
                                  terms="SBOT", ladds=1, kspher=0, prod=True, ref=True),
    "m3_ibot2_sph_varfr": dict(src=("case", "m3_ibot2_sph_varfr"), expect="cuda", rows="admit", m1pos="admit", terms="SBOT",
                               ladds=1, kspher=1, ref=True),
    "m3_ibot3_sph_varfr": dict(src=("case", "m3_ibot3_sph_varfr"), expect="cuda", rows="admit", m1pos="admit", terms="SBOT",
                               ladds=1, kspher=1, prod=True, ref=True),
    "m3_ladds_dissurf": dict(src=("case", "m3_ladds_dissurf"), expect="cuda", rows="admit", m1pos="admit", terms=SPH,
                             ladds=1, kspher=0, prod=True, cpu=True, ref=True),
    "m3_ladds_dissurf_collins": dict(src=("variant", "m3_ladds_dissurf", _edit(deck=LADDS_COL, files=[LADDS_COL_FRC])),
                                     expect="cuda", rows="admit", m1pos="admit", terms=SPH, ladds=1, kspher=0, cpu=True),
    "m3_ladds_dissurf_madsen": dict(src=("variant", "m3_ladds_dissurf", _edit(deck=LADDS_MAD, files=[LADDS_MAD_FRC])),
                                    expect="cuda", rows="admit", m1pos="admit", terms=SPH, ladds=1, kspher=0, prod=True),
    #      ... and their adjacent unfixtured compositions (rows admit, M1-POS refuses: Fortran path, byte-identical)
    "m3_ladds_dissurf_sordup": dict(src=("variant", "m3_ladds_dissurf", _edit(drop=["PROP BSBT"])), expect="fortran",
                                    rows="admit", m1pos="refuse", m1reason="LADDS=1", terms=SPH, ladds=1, kspher=0,
                                    reason="LADDS=1 (ADDDIS output) composed with SBOT+SURF+WIND+WCAP+DCTA (PROPSC=2, IBOT=1, VARFR=0)"),
    "m3_ladds_dissurf_collins_notriad": dict(src=("variant", "m3_ladds_dissurf", _edit(drop=["TRIADS"], deck=LADDS_COL,
                                                                                        files=[LADDS_COL_FRC])),
                                             expect="fortran", rows="admit", m1pos="refuse", m1reason="LADDS=1",
                                             terms="SBOT+SURF+WIND", ladds=1, kspher=0,
                                             reason="LADDS=1 (ADDDIS output) composed with SBOT+SURF+WIND+WCAP (PROPSC=1, IBOT=2, VARFR=1)"),
    "m3_ibot2_collins_varfr_surf": dict(src=("variant", "m3_ibot2_collins_varfr", _edit(drop=["OFF BREA"])), expect="fortran",
                                        rows="admit", m1pos="refuse", m1reason="LADDS=1", terms="SBOT+SURF", ladds=1, kspher=0,
                                        reason="LADDS=1 (ADDDIS output) composed with SBOT+SURF (PROPSC=2, IBOT=2, VARFR=1)"),
    "m3_ibot3_sph_varfr_sordup": dict(src=("variant", "m3_ibot3_sph_varfr", _edit(drop=["PROP BSBT"])), expect="fortran",
                                      rows="admit", m1pos="refuse", m1reason="LADDS=1", terms="SBOT", ladds=1, kspher=1,
                                      reason="LADDS=1 (ADDDIS output) composed with SBOT on a spherical grid (PROPSC=2, IBOT=3, VARFR=1)"),
    # ---- ec73f8b (KSCIP1, swanser.ftn:694-725): a real deck whose bottom puts a float32 depth with SND == 2.5 exactly
    #      on wet points (tie re-derived from the dispatch capsule), admitted on cuda by the strict release host:
    #      transport slice (refrac, constant depth) and M1-POS SBOT (m1b_sbot, one interior bottom node)
    "refrac_kscip_tie": dict(src=("kscip", "refrac", dict(bottom="a11refr.bot", indices=[2, 3], d_target=25.0, d_min=20.0,
                                                          d_max=26.0)),
                             expect="cuda", rows="admit", m1pos="refuse", m1reason="use transport slice", cpu=True,
                             witness="kscip_tie"),
    # ---- 14293d2 (SINTGRL -0.0f, swancom1.ftn:5819): real Tenerife child decks (canairy_real_pkg, custody SHA256SUMS
    #      pinned below; $SWG_DATA/cases/canairy_real) on which the strict release host counts emax_negzero > 0 on
    #      sm_61 (lane search [M]: martianez h09 = 2, las_americas h06 = 2 of 24 child hours); AC2 (hotfile) + MAT
    #      byte-identical to pinned serial, emax_clamp == 0 (every true negative / NaN stays fail-closed)
    "tnf_martianez_h09": dict(src=("pkg", "2_p4_nesting_12x/children_martianez_5m/h09_20260419T115338Z"), expect="cuda",
                              rows="admit", m1pos="admit", terms=SPH, ladds=1, kspher=0, negzero_min=1, cpu=True, timeout=1800),
    "tnf_las_americas_h06": dict(src=("pkg", "2_p4_nesting_12x/children_las_americas_5m/h06_20251230T115340Z"),
                                 expect="cuda", rows="admit", m1pos="admit", terms=SPH, ladds=1, kspher=0, negzero_min=1,
                                 timeout=1800),
    "m1b_sbot_kscip_tie": dict(src=("kscip", "m1b_sbot", dict(bottom="m1b_sbot.bot", indices=[15 * 41 + 20], d_target=None,
                                                              d_min=0.5, d_max=1.5)),
                               expect="cuda", rows="admit", m1pos="admit", terms="SBOT", ladds=1, kspher=0, cpu=True,
                               witness="kscip_tie"),
}
# suite decks whose serial run must reproduce every pinned reference output hash (case.json reference.outputs)
for _d, _sp in DECKS.items():
    if _sp["src"][0] == "case":
        _sp["ref"] = True
SERVE_DECKS = ("haringvliet01", "canairy_parent", "canairy_nest")
# custody of the real Tenerife package (canairy_real_pkg/SHA256SUMS, 813 entries): pinned digest of the manifest itself
PKG_DIR = ("cases", "canairy_real", "canairy_real_pkg")
PKG_SUMS_SHA256 = "949fbdd671c2d4414270a90898609e866c7bc6d1c5a48ca75078fe9db81dd25a"

# ---- pre-registered admission manifests (source reading of tests/m1pos/m1pos_admit.cpp @ b4513cd, in print order)
# §3.4 unfixtured arms (refuse_why, "arm" records): label -> reason substring
ADMIT_ARMS = (
    ("PNUMS(30) under-relaxation", "PNUMS(30)"),
    ("spherical x IQUAD=51", "IQUAD=51/52/53"),
    ("spherical x PROPSC=3 (S&L)", "S&L"),
    ("spherical x NSTATC=1", "nonstationary / DYNDEP"),
    ("spherical x DYNDEP=1", "nonstationary / DYNDEP"),
    ("XNL IQUAD=51 x NSTATC=1", "IQUAD=51/52/53"),
    ("XNL IQUAD=51 x ICOND=4", "IQUAD=51/52/53"),
    ("composed LADDS=1 SBOT+SURF+WIND+QUAD+LTA (unlisted)", "LADDS=1"), ("hosted spherical LADDS=1", "LADDS=1"),
    ("ITRIAD=5 without exported MSC4D", "MSC4D"), ("unexported NBSPEC (older capsule)", "NBSPEC"), ("NBSPEC < 0", "NBSPEC"),
    ("BNAUT outside {0,1}", "BNAUT"),
    ("spherical LADDS=1 SBOT-only with IBOT=1 (unfixtured)", "LADDS=1"),
    ("A1(a) Cartesian m3_ladds_dissurf with fixed-friction Collins (IBOT=2, VARFR=0, PROPSC=1)", "LADDS=1"),
    ("A1(a2) Cartesian m3_ladds_dissurf with fixed-friction Madsen (IBOT=3, VARFR=0, PROPSC=1)", "LADDS=1"),
    ("A1(b) Cartesian m3_ladds_dissurf with SORDUP (IBOT=1, VARFR=0, PROPSC=2)", "LADDS=1"),
    ("A1(b2) Cartesian m3_ladds_dissurf Collins+VARFR with SORDUP (IBOT=2, VARFR=1, PROPSC=2)", "LADDS=1"),
    ("A1(c) spherical ds_nest with Collins VARFR=1 (IBOT=2)", "LADDS=1"),
    ("A1(c2) spherical ds_nest with Madsen VARFR=0 (IBOT=3)", "LADDS=1"),
    ("A1(c3) Cartesian ds_har SORDUP with Collins VARFR=1 (IBOT=2)", "LADDS=1"),
    ("A1(d) spherical SBOT-only IBOT=2 with constant friction (VARFR=0)", "LADDS=1"),
    ("A1(d2) spherical SBOT-only IBOT=3 with constant friction (VARFR=0)", "LADDS=1"),
    ("A1(d3) Cartesian SBOT-only IBOT=2 with constant friction (VARFR=0)", "LADDS=1"),
)
# Sol #4 neighbours of the registered LADDS=1 compositions ("ladds_arm" records)
LADDS_ARMS = (
    ("Cartesian LADDS=1 QUAD+DCTA (no fixture)", "LADDS=1"), ("Cartesian LADDS=1 SURF+WIND+QUAD+DCTA (no SBOT)", "LADDS=1"),
    ("Cartesian LADDS=1 SBOT+SURF+QUAD+DCTA (no WIND)", "LADDS=1"),
    ("Cartesian LADDS=1 SBOT+SURF+WIND (no triads, no QUAD)", "LADDS=1"), ("Cartesian LADDS=1 SURF+WIND+QUAD+LTA", "LADDS=1"),
    ("spherical LADDS=1 SBOT+SURF+WIND+QUAD+DCTA (IQUAD=2)", "LADDS=1"),
    ("spherical LADDS=1 SBOT+SURF+WIND+DCTA with SORDUP", "LADDS=1"), ("spherical LADDS=1 SBOT+SURF+WIND+LTA", "LADDS=1"),
    ("spherical LADDS=1 SBOT+SURF+WIND (no triads)", "LADDS=1"), ("spherical LADDS=1 SURF+WIND+DCTA (no SBOT)", "LADDS=1"),
    ("spherical LADDS=1 SURF+QUAD+DCTA (nl_triad set, IQUAD=2)", "LADDS=1"),
    ("Cartesian LADDS=1 registered set with PNUMS(30)=0.05", "PNUMS(30)"),
    ("spherical LADDS=1 registered set with PNUMS(30)=0.05", "PNUMS(30)"),
    ("Cartesian LADDS=1 registered set without exported MSC4D", "MSC4D"),
    ("spherical LADDS=1 registered set without exported MSC4D", "MSC4D"),
    ("spherical LADDS=1 registered set without exported NBSPEC", "NBSPEC"),
    ("Cartesian LADDS=1 nl_triad set with NBSPEC < 0", "NBSPEC"), ("spherical LADDS=1 registered set with BNAUT=2", "BNAUT"),
)
# feature-gate probes (gate_shape / gate_refuse / gate_impl records): (kind, label, reason substring or None)
# v2.4.0 (lane v24-flip-code): 3 newly promoted values moved from gate_impl to gate_shape
# (OPTG=5 unstructured, IWCAP=1 Komen, IWIND=3 Komen); exact print order of tests/m1pos/m1pos_admit.cpp
PROBES = tuple(
    [("gate_shape", x, None) for x in (
        "refrac / transport SORDUP stationary", "transport BSBT nonstationary (m1a_nonstat2)", "transport BSBT nonstationary step 2 (m1a_nonstat2 ICOND=4)", "coastal SBOT+SURF+QUAD (m1b_surf)", "haringvliet01 (SBOT+SURF+WIND+QUAD+DCTA)", "canairy parent/nest (spherical BSBT SBOT+SURF+WIND+DCTA)", "m1b_nl_triad_lta (SURF+QUAD+LTA)",)]
    + [("gate_refuse", a, b) for a, b in (
        ("KSPHER=2", "grid.spherical=2 is cpu-only"),
        ("missing NSTATC", "mode.nstatc=-1 is cpu-only"),
        ("missing OPTG", "normalized state has no OPTG"),
        ("distributed host (PARLL=1)", "distributed host"),
        ("distributed host (NPROC=2)", "distributed host"),
        ("slot 1 not +0", "permanent-dry slot 1"),
    )]
    + [("gate_shape", x, None) for x in (
        "IBOT=2 Collins (promoted strict sm_61)", "IBOT=3 Madsen (promoted strict sm_61)", "IBOT=2 + VARFR (promoted strict sm_61)", "IBOT=3 + VARFR (m3_ibot3_sph_varfr shape, promoted strict sm_61)", "VARFR alone (IBOT=1 + VARFR=1 row gate, promoted strict sm_61)",
        "S&L (PROPSC=3)", "Hotstart stationary (ICOND=4, NSTATC=0)", "Dynamic depth (DYNDEP=1)", "Dynamic depth + ITFRE=1 (DYNDEP=1, ITFRE=1)", "obstacles (NUMOBS=1)", "diffraction (IDIFFR=1)",
        "unstructured grid (OPTG=5)", "Komen whitecapping (IWCAP=1)", "wind IWIND=3",)]
    + [("gate_impl", a, b) for a, b in (
        ("curvilinear grid", "grid.type=curvilinear is gpu-implemented"),
        ("1-D grid", "grid.oned=1 is gpu-implemented"),
        ("repeating x", "grid.repeating_x=1 is gpu-implemented"),
        ("currents (ICUR=1)", "current.icur=1 is gpu-implemented"),
        ("set-up (LSETUP=1)", "setup.lsetup=1 is gpu-implemented"),
        ("vegetation (IVEG=1)", "vegetation.iveg=1 is gpu-implemented"),
        ("mud (IMUD=1)", "mud.imud=1 is gpu-implemented"),
        ("ice (IICE=1)", "ice.iice=1 is gpu-implemented"),
        ("turbulence (ITURBV=1)", "turbulence.iturbv=1 is gpu-implemented"),
        ("Bragg (IBRAG=1)", "bragg.ibrag=1 is gpu-implemented"),
        ("QC modelling (IQCM=1)", "qcm.iqcm=1 is gpu-implemented"),
        ("surf beat (LSRFB=1)", "surfbeat.lsrfb=1 is gpu-implemented"),
        ("IQUAD=1", "quadruplets.iquad=1 is gpu-implemented"),
        ("ITRIAD=2", "triads.itriad=2 is gpu-implemented"),
        ("ISURF=2", "breaking.isurf=2 is gpu-implemented"),
        ("IBOT=4", "friction.ibot=4 is gpu-implemented"),
        ("OFF REF (IREFR=0)", "propagation.irefr=0 is gpu-implemented"),
        ("GEN1 (IGEN=1)", "generation.igen=1 is gpu-implemented"),
        ("alternative wind drag (IDRAG=2 with IWIND=5)", "wind.idrag=2 is gpu-implemented"),
        ("alternative biphase (IBIPH=2 with ITRIAD=5)", "triads.ibiph=2 is gpu-implemented"),
        ("freq-dependent breaking (IFRSRF=1)", "breaking.ifrsrf=1 is gpu-implemented"),
        ("directional breaking (IDISRF=1)", "breaking.idisrf=1 is gpu-implemented"),
        ("OFF RESCALE (BRESCL=0)", "limiter.brescl=0 is gpu-implemented"),
    )])
GATE_PROBES = len(PROBES)          # 50 (m1pos_admit.cpp: check(gate_probes == 50))
assert (len(ADMIT_ARMS), len(LADDS_ARMS), GATE_PROBES) == (24, 18, 50)
assert [k for k, _, _ in PROBES].count("gate_shape") == 21 and [k for k, _, _ in PROBES].count("gate_refuse") == 6
assert [k for k, _, _ in PROBES].count("gate_impl") == 23
# admission binaries: (check key, build, binary, final fp_profile, validated_archs_ok, validated_cap, capped)
ADMIT_BINS = (("strict", "cuda", "m1pos_admit", "strict", True, "gpu-validated", False),
              ("prod", "cuda", "m1pos_admit_prod", "prod", True, "gpu-implemented", True),
              ("unval_arch", "cuda", "m1pos_admit_unval_arch", "strict", False, "gpu-implemented", True),
              ("asan", "cpu-asan", "m1pos_admit", "strict", True, "gpu-validated", False))


# --------------------------------------------------------------------------------------------- strict JSON / files
# lane m2-evlib-migrate (D-EVLIB-MIG): strict JSON / KV, type-exact ints, sha256, the CTest summary and the cuobjdump PTX
# census come from the ONE shared standard-library validator tests/lib/swg_evidence.py.
_CHECKOUT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _CHECKOUT not in sys.path:
    sys.path.insert(0, _CHECKOUT)
from tests.lib import swg_evidence as E  # noqa: E402
from tests.m1pos import test_admit_promote_hotfix as H  # noqa: E402

loads_strict = E.loads_strict   # duplicate member / NaN / Infinity / 1e309 / NUL / bad UTF-8 -> StrictJSONError (a ValueError)
is_int = E.is_exact_int         # bool is not an int here
sha256 = E.sha256_file


def dumps(o):
    """One compact JSON record (JSONL line / .done): sorted keys, allow_nan=False."""
    return json.dumps(o, allow_nan=False, sort_keys=True)


def write_atomic(path, text):
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def kv_file(path):
    """strict `key: value` file (oracle_pin.txt) via E.load_kv_strict: '#'/blank lines skipped; duplicate / empty /
    whitespace keys, a line without ':', leading whitespace, NUL / control bytes and bad UTF-8 -> StrictKVError (ValueError)"""
    return E.load_kv_strict(path)


def checks_path(work, step):
    return os.path.join(work, f"checks.{step}.jsonl")


def read_checks(work, step):
    out = []
    with open(checks_path(work, step)) as f:
        for ln in f:
            if not ln.strip():
                continue
            d = loads_strict(ln)
            if not (isinstance(d, dict) and set(d) == {"name", "ok", "ev"} and isinstance(d["name"], str)
                    and type(d["ok"]) is bool):
                raise ValueError(f"malformed check record in {checks_path(work, step)}")
            out.append(d)
    return out


def done_valid(work, step, sha, key):
    """<step>.done: strict object, step / sha / key (identity key of the step's phase) equal, ok True, check names equal
    to the step's check file and every check ok"""
    try:
        with open(os.path.join(work, f"{step}.done")) as f:
            d = loads_strict(f.read())
        if not (isinstance(d, dict) and set(d) == {"step", "sha", "key", "ok", "checks"} and d["step"] == step
                and d["sha"] == sha and E.is_hex64(key) and d["key"] == key and d["ok"] is True
                and isinstance(d["checks"], list) and d["checks"]):
            return False
        cs = read_checks(work, step)
        return [c["name"] for c in cs] == d["checks"] and all(c["ok"] is True for c in cs)
    except (OSError, ValueError):
        return False


def read_steps(work, sha):
    """steps.jsonl: every record a strict object {step, sha, key, rc, seconds} of THIS sha (a record of another commit
    is a malformed file, never silently skipped); the last record of a step wins"""
    steps = {}
    with open(os.path.join(work, "steps.jsonl")) as f:
        for ln in f:
            if not ln.strip():
                continue
            d = loads_strict(ln)
            if not (isinstance(d, dict) and set(d) <= {"step", "sha", "key", "rc", "seconds"} and isinstance(d.get("step"), str)
                    and d.get("sha") == sha and E.is_hex64(d.get("key")) and is_int(d.get("rc"))):
                raise ValueError(f"malformed steps.jsonl record {ln.strip()[:200]}")
            steps[d["step"]] = d
    return steps


def step_ok_valid(work, step, sha, steps, key):
    """resume / score predicate: the LAST steps.jsonl record of the step has rc 0, this sha and this phase key, and
    <step>.step_ok binds the same (step, sha, key, rc 0); a record of another arch / profile / toolchain / binary /
    oracle / commit carries another key and is never resumed"""
    rec = steps.get(step)
    if not (E.is_hex64(key) and isinstance(rec, dict) and is_int(rec.get("rc")) and rec["rc"] == 0 and rec.get("sha") == sha
            and rec.get("key") == key):
        return False
    try:
        with open(os.path.join(work, f"{step}.step_ok")) as f:
            d = loads_strict(f.read())
    except (OSError, ValueError):
        return False
    return (isinstance(d, dict) and set(d) == {"step", "sha", "key", "rc"} and d["step"] == step and d["sha"] == sha
            and d["key"] == key and is_int(d["rc"]) and d["rc"] == 0)


# --------------------------------------------------------------------------------------------- identity
PHASES = ("key_src", "key_oracle", "key_bin")
SRC_STEPS = ("selftest", "oracle_serial")
TOOLS = (("nvcc", ["nvcc", "--version"]), ("cxx", [os.environ.get("CXX") or "g++", "--version"]),
         ("cudahostcxx", [os.environ.get("CUDAHOSTCXX") or "g++", "--version"]), ("fc", [os.environ.get("FC") or "gfortran", "--version"]),
         ("cmake", ["cmake", "--version"]), ("ninja", ["ninja", "--version"]), ("python", [sys.executable, "--version"]))
BIN_DIRS = (("build", "cuda"), ("build", "cpu"), ("build", "cpu-asan"))
ATTEST_KEYS = {"kind", "version", "exe_sha256", "pinned_exe_sha256", "tarball_sha256", "flags", "compiler", "patches_sha256",
               "host", "outputs_identical", "review", "decision"}


def step_phase(step):
    """the identity phase a step record is bound to: the oracle build and the selftest need only the source; the builds
    need the oracle objects (qcm_cpu links SwanQCM.o) and the attested / pinned oracle; everything that judges a
    binary is bound to the digest of every judged binary / DSO"""
    if step in SRC_STEPS:
        return "key_src"
    if step in BUILD_STEPS or step == "ap_prod_host":
        return "key_oracle"
    return "key_bin"


def _digest(o):
    return hashlib.sha256(dumps(o).encode()).hexdigest()


def _run_text(cmd, cwd=None):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=120,
                           cwd=cwd, env=dict(os.environ, LC_ALL="C"))
        return p.returncode, p.stdout
    except (OSError, subprocess.TimeoutExpired) as ex:
        return 127, f"{type(ex).__name__}"


def _sha_or_none(path):
    try:
        return sha256(path) if os.path.isfile(path) and not os.path.islink(path) else None
    except OSError:
        return None


def oracle_status(root, serial, attest):
    """(ok, mode, ev): pinned = the serial executable's sha256 equals cmake/oracle_pin.txt exe_sha256 and no attestation
    is given; attested (E35: a reviewed cross-host build of the same tarball / flags / patches, never a repin) = a strict
    attestation object with exactly ATTEST_KEYS whose exe_sha256 equals the executable and differs from the pin, whose
    pinned_exe_sha256 / tarball_sha256 / flags equal the pin, outputs_identical is True, a non-empty review and a ledger
    DECISION id; the runtime proof of an attested oracle is serial.reproduces_reference on every suite deck"""
    ev = {"mode": None, "serial_sha256": None, "pin": None, "attestation_sha256": None, "why": []}
    try:
        pin = kv_file(os.path.join(root, "cmake", "oracle_pin.txt"))
    except (OSError, ValueError) as ex:
        ev["why"].append(f"pin {type(ex).__name__}: {ex}")
        return False, None, ev
    ssha = _sha_or_none(serial)
    ev.update(serial_sha256=ssha, pin=pin.get("exe_sha256"))
    if ssha is None:
        ev["why"].append("no serial executable")
    if attest is None:
        ev["mode"] = "pinned"
        if ssha != pin.get("exe_sha256"):
            ev["why"].append("serial sha256 != pin")
        return not ev["why"], "pinned", ev
    ev["mode"] = "attested"
    try:
        with open(attest, "rb") as f:
            raw = f.read()
        ev["attestation_sha256"] = hashlib.sha256(raw).hexdigest()
        a = loads_strict(raw.decode("utf-8"))
    except (OSError, ValueError) as ex:
        ev["why"].append(f"attestation {type(ex).__name__}: {ex}")
        return False, "attested", ev
    if not (isinstance(a, dict) and set(a) == ATTEST_KEYS):
        ev["why"].append("attestation keys")
        return False, "attested", ev
    w = ev["why"]
    if a["kind"] != "swan_gpu_oracle_attestation" or not (is_int(a["version"]) and a["version"] == 1):
        w.append("kind/version")
    if not E.is_real_digest(a["exe_sha256"]) or a["exe_sha256"] != ssha:
        w.append("exe_sha256 != serial executable")
    if a["exe_sha256"] == pin.get("exe_sha256"):
        w.append("exe_sha256 == pin (a pinned executable needs no attestation)")
    if a["pinned_exe_sha256"] != pin.get("exe_sha256"):
        w.append("pinned_exe_sha256 != pin")
    if a["tarball_sha256"] != pin.get("tarball_sha256"):
        w.append("tarball_sha256 != pin")
    if a["flags"] != pin.get("flags"):
        w.append("flags != pin")
    if not E.is_real_digest(a["patches_sha256"]):
        w.append("patches_sha256")
    for k in ("compiler", "host", "review"):
        if not E.is_nonempty_str(a[k]):
            w.append(k)
    if a["outputs_identical"] is not True:
        w.append("outputs_identical")
    if not (type(a["decision"]) is str and re.fullmatch(r"L\d{4}", a["decision"])):
        w.append("decision")
    return not w, "attested", ev


def compute_ident(root, work, serial, attest, upto="key_bin"):
    """the identity of the judged state, phase by phase (each phase digest chains the previous one)"""
    out = {}
    rc, head = _run_text(["git", "-C", root, "rev-parse", "HEAD"])
    rc2, por = _run_text(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"])
    try:
        cml = open(os.path.join(root, "CMakeLists.txt"), errors="replace").read()
    except OSError:
        cml = ""
    m = re.findall(r'(?m)^set\(SWG_VALIDATED_CUDA_ARCHS "([^"]*)"', cml)
    tools = {}
    for n, cmd in TOOLS:
        trc, txt = _run_text(cmd)
        tools[n] = {"rc": trc, "first": (txt.strip().splitlines() or [""])[0][:200] if trc == 0 else None,
                    "sha256": hashlib.sha256(txt.encode()).hexdigest() if trc == 0 else None}
    grc, gpu = _run_text(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    src = {"phase": "key_src", "git_head": head.strip() if rc == 0 else None,
           "git_dirty": (por.strip() != "") if rc2 == 0 else None,
           "cuda_arch": os.environ.get("SWG_CUDA_ARCH"), "validated_cuda_archs": m[0].split(";") if len(m) == 1 else None,
           "build_profiles": {f: _sha_or_none(os.path.join(root, f)) for f in ("CMakePresets.json", "CMakeLists.txt",
                                                                               "cmake/oracle_pin.txt")},
           "toolchain": tools, "gpu": gpu.strip() if grc == 0 else None}
    out["key_src"] = {"fields": src, "digest": _digest(src)}
    if upto == "key_src":
        return out
    ook, mode, oev = oracle_status(root, serial, attest)
    ora = {"phase": "key_oracle", "key_src": out["key_src"]["digest"], "serial_sha256": oev["serial_sha256"],
           "oracle_mode": mode, "oracle_ok": ook, "pin_exe_sha256": oev["pin"], "attestation_sha256": oev["attestation_sha256"]}
    out["key_oracle"] = {"fields": ora, "digest": _digest(ora)}
    if upto == "key_oracle":
        return out
    bins = {}
    for d in BIN_DIRS:
        base = os.path.join(root, *d)
        for dp, dns, fns in os.walk(base):
            dns[:] = sorted(x for x in dns if x != "CMakeFiles")
            for fn in sorted(fns):
                fp = os.path.join(dp, fn)
                if os.path.islink(fp) or not os.path.isfile(fp):
                    continue
                if fn.endswith(".so") or (os.access(fp, os.X_OK) and not fn.endswith((".sh", ".py"))):
                    bins[os.path.relpath(fp, root)] = _sha_or_none(fp)
    bins["work:build/prod/host/swangpu"] = _sha_or_none(os.path.join(work, "build", "prod", "host", "swangpu"))
    b = {"phase": "key_bin", "key_oracle": out["key_oracle"]["digest"], "binaries": bins}
    out["key_bin"] = {"fields": b, "digest": _digest(b)}
    return out


def ident_consistent(idt, upto="key_bin"):
    """ident.json structure: phases up to `upto`, each {fields, digest} with digest == sha256(dumps(fields)) and the
    chain (key_oracle.key_src / key_bin.key_oracle) intact"""
    want = PHASES[:PHASES.index(upto) + 1]
    if not (isinstance(idt, dict) and tuple(k for k in PHASES if k in idt) == want and set(idt) == set(want)):
        return False
    for i, ph in enumerate(want):
        e = idt[ph]
        if not (isinstance(e, dict) and set(e) == {"fields", "digest"} and isinstance(e["fields"], dict)
                and e["fields"].get("phase") == ph and E.is_hex64(e["digest"]) and e["digest"] == _digest(e["fields"])):
            return False
        if i and e["fields"].get(PHASES[i - 1]) != idt[PHASES[i - 1]]["digest"]:
            return False
    return True


def ident_write(root, work, serial, attest, phase):
    """--ident PHASE: compute the identity up to PHASE from the live state, REPLACE ident.json atomically (later phases
    are recomputed when their turn comes; a record bound to an older digest no longer matches) and return the digest"""
    new = compute_ident(root, work, serial, attest, phase)
    E.atomic_dump_json(new, os.path.join(work, "ident.json"), indent=1)
    return new[phase]["digest"]


def read_ident(path):
    with open(path) as f:
        return loads_strict(f.read())


def sh(cmd, env=None, timeout=3600, cwd=None, split=False, inp=None):
    e = dict(os.environ)
    for k in ENV_SCRUB:
        e.pop(k, None)
    e["LC_ALL"] = "C"
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, input=inp, stdout=subprocess.PIPE, stderr=subprocess.PIPE if split else subprocess.STDOUT,
                           text=True, errors="replace", env=e, timeout=timeout, cwd=cwd)
        return (p.returncode, p.stdout, p.stderr) if split else (p.returncode, p.stdout)
    except subprocess.TimeoutExpired:
        return (124, "", "timeout") if split else (124, "timeout")


def tail(s, n=400):
    return s[-n:] if s else ""


# --------------------------------------------------------------------------------------------- judges (pure functions)
def dispatches(recs):
    return [r for r in recs if isinstance(r, dict) and r.get("type") == "dispatch"]


def judge_strict_admitted(recs, backend):
    """release strict host, admitted deck: every dispatch on `backend`, admitted at gpu-validated, release binary, strict
    profile, no error, every reachable gate row gpu-validated (>= 12 rows), no test hook; the run header says strict."""
    hdr = [r for r in recs if isinstance(r, dict) and r.get("type") == "run"]
    ds = dispatches(recs)
    why = []
    if not (len(hdr) == 1 and hdr[0].get("fp_profile") == "strict"):
        why.append("run header")
    if not ds:
        why.append("no dispatch")
    for r in ds:
        rows = r.get("gate_rows")
        if r.get("backend") != backend:
            why.append(f"backend {r.get('backend')!r}")
        if r.get("gpu_admitted") is not True:
            why.append(f"gpu_admitted {r.get('gpu_admitted')!r}")
        if r.get("admission") != "gpu-validated" or r.get("binary") != "release" or r.get("fp_profile") != "strict":
            why.append(f"admission/binary/profile {r.get('admission')!r}/{r.get('binary')!r}/{r.get('fp_profile')!r}")
        if r.get("error") is not None or r.get("test_hooks") != []:
            why.append(f"error/hooks {r.get('error')!r}/{r.get('test_hooks')!r}")
        if not (isinstance(rows, list) and len(rows) >= 12 and all(isinstance(g, dict) and g.get("status") == "gpu-validated"
                                                                   for g in rows)):
            why.append("gate rows not all gpu-validated")
    return not why, sorted(set(why))


def judge_refused(recs, reason, profile="strict"):
    """release host, refused deck: exactly one run header of `profile`; every dispatch on the Fortran path, not admitted,
    release binary of `profile`, no error, no test hook (the prod release runs with SWG_ADMIT=implemented in its env),
    >= 12 reachable gate rows, every one an object; reason substring."""
    hdr = [r for r in recs if isinstance(r, dict) and r.get("type") == "run"]
    ds = dispatches(recs)
    why = [] if ds else ["no dispatch"]
    if not (len(hdr) == 1 and hdr[0].get("fp_profile") == profile):
        why.append("run header")
    for r in ds:
        rows = r.get("gate_rows")
        if r.get("error") is not None or r.get("test_hooks") != []:
            why.append(f"error/hooks {r.get('error')!r}/{r.get('test_hooks')!r}")
        if not (isinstance(rows, list) and len(rows) >= 12 and all(isinstance(g, dict) for g in rows)):
            why.append("gate rows not a list of >= 12 objects")
        if r.get("backend") != "fortran" or r.get("gpu_admitted") is not False:
            why.append(f"backend/admitted {r.get('backend')!r}/{r.get('gpu_admitted')!r}")
        if r.get("binary") != "release" or r.get("fp_profile") != profile or r.get("admission") != "gpu-validated":
            why.append(f"binary/profile/admission {r.get('binary')!r}/{r.get('fp_profile')!r}/{r.get('admission')!r}")
        if not (isinstance(r.get("reason"), str) and reason in r["reason"]):
            why.append(f"reason {r.get('reason')!r}")
    return not why, sorted(set(why))


def judge_prod_refused(recs, rows_admissible):
    """release prod host (SWG_ADMIT=implemented in the environment, ignored): Fortran path, no row gpu-validated; a deck
    whose rows a strict build admits must be refused by the capped gpu-implemented rows themselves."""
    ok, why = judge_refused(recs, "reachable feature rows are not gpu-validated", "prod")
    why = list(why)
    for r in dispatches(recs):
        rows = r.get("gate_rows")
        if not (isinstance(rows, list) and len(rows) >= 12 and all(isinstance(g, dict) for g in rows)):
            why.append("gate rows not a list of >= 12 objects")
            rows = []
        st = [g.get("status") for g in rows]
        if "gpu-validated" in st or not st:
            why.append("a gpu-validated row in prod (cap leak)")
        if rows_admissible and not (all(s == "gpu-implemented" for s in st) and "is gpu-implemented)" in str(r.get("reason"))):
            why.append("prod refusal is not the capped row gate")
    return ok and not why, sorted(set(why))


def judge_capsule(rec, spec, profile):
    """m1pos_admit --capsule line of a deck: profile, M1-POS verdict + reason, term set / LADDS / KSPHER, row gate per
    profile (strict release level = spec rows; prod release level never admits; validation level = spec rows)."""
    why = []
    if not isinstance(rec, dict):
        return False, ["no capsule record"]
    if rec.get("fp_profile") != profile or rec.get("ok") is not True or rec.get("loaded") is not True:
        why.append(f"profile/ok/loaded {rec.get('fp_profile')!r}/{rec.get('ok')!r}/{rec.get('loaded')!r}")
    want = spec.get("m1pos")
    if want is not None and rec.get("admitted") is not (want == "admit"):
        why.append(f"m1pos admitted {rec.get('admitted')!r}")
    if spec.get("m1reason") and spec["m1reason"] not in str(rec.get("reason")):
        why.append(f"m1pos reason {rec.get('reason')!r}")
    if spec.get("terms") is not None and rec.get("terms") != spec["terms"]:
        why.append(f"terms {rec.get('terms')!r}")
    for k in ("ladds", "kspher"):
        if k in spec and not (is_int(rec.get(k)) and rec[k] == spec[k]):
            why.append(f"{k} {rec.get(k)!r}")
    gr, gv = rec.get("gate_release"), rec.get("gate_validation")
    if not (isinstance(gr, dict) and isinstance(gv, dict)):
        why.append("gate verdicts missing")
    else:
        rows_admit = spec["rows"] == "admit"
        if gv.get("admitted") is not rows_admit:
            why.append(f"validation-level row gate {gv.get('admitted')!r}")
        if profile == "strict" and gr.get("admitted") is not rows_admit:
            why.append(f"strict release-level row gate {gr.get('admitted')!r}")
        if profile == "prod" and (gr.get("admitted") is not False or not (is_int(gr.get("validated")) and gr["validated"] == 0)):
            why.append(f"prod release-level row gate {gr!r}")
    return not why, why


def parse_admit_unit(out):
    """every '{' line must be one strict JSON object (no duplicate key, no non-finite number) of a known kind;
    anything else is a parse error that fails the judge (never skipped). Probes keep their print order."""
    arms, ladds, probes, final, abi, errs = [], [], [], None, [], []
    for i, ln in enumerate(out.splitlines(), 1):
        if not ln.startswith("{"):
            continue
        try:
            d = loads_strict(ln)
        except ValueError as ex:
            errs.append(f"line {i}: {ex}")
            continue
        if not isinstance(d, dict):
            errs.append(f"line {i}: not an object")
            continue
        kinds = [k for k in ("arm", "ladds_arm", "gate_shape", "gate_refuse", "gate_impl", "abi_release") if k in d]
        if len(kinds) > 1:
            errs.append(f"line {i}: ambiguous record {kinds}")
        elif kinds == ["arm"]:
            arms.append(d)
        elif kinds == ["ladds_arm"]:
            ladds.append(d)
        elif kinds and kinds[0].startswith("gate_"):
            probes.append(d)
        elif kinds == ["abi_release"]:
            abi.append(d)
        elif "failures" in d:
            if final is not None:
                errs.append(f"line {i}: second final record")
            final = d
        else:
            errs.append(f"line {i}: unknown record")
    return arms, ladds, probes, final, abi, errs


def _verdict_ok(v):
    return (isinstance(v, dict) and type(v.get("admitted")) is bool and all(is_int(v.get(k)) for k in ("rows", "validated",
            "implemented", "other")) and isinstance(v.get("reason"), str) and v["rows"] == v["validated"] + v["implemented"] + v["other"])


def judge_admit_unit(rc, out, profile, archs_ok=True, cap=None, capped=None):
    """m1pos_admit output of one build: exact ordered manifests of the arms (ADMIT_ARMS), ladds arms (LADDS_ARMS) and
    gate probes (PROBES) with their reasons, one ABI refusal, and the final record. `profile` is the build's FP profile,
    `capped` whether the build caps gpu-validated rows (prod, or a CUDA arch outside SWG_VALIDATED_CUDA_ARCHS)."""
    if cap is None:
        cap = "gpu-implemented" if profile == "prod" else "gpu-validated"
    if capped is None:
        capped = profile == "prod"
    arms, ladds, probes, final, abi, errs = parse_admit_unit(out)
    why = [f"parse {e}" for e in errs]
    if rc != 0:
        why.append(f"rc {rc}")
    if not (isinstance(final, dict) and final.get("ok") is True and final.get("fp_profile") == profile
            and is_int(final.get("failures")) and final["failures"] == 0
            and is_int(final.get("ladds_arms")) and final["ladds_arms"] == len(LADDS_ARMS)
            and is_int(final.get("gate_probes")) and final["gate_probes"] == GATE_PROBES
            and final.get("validated_archs_ok") is archs_ok and final.get("validated_cap") == cap):
        why.append(f"final {final!r}")
    for kind, got, want in (("arm", arms, ADMIT_ARMS), ("ladds_arm", ladds, LADDS_ARMS)):
        labels = [a.get(kind) for a in got]
        if labels != [w[0] for w in want]:
            why.append(f"{kind} manifest: got {len(labels)} {labels[:3]}... want {len(want)}")
            continue
        for a, (lab, rsn) in zip(got, want):
            if a.get("refused") is not True or not (isinstance(a.get("reason"), str) and rsn in a["reason"]):
                why.append(f"{kind} {lab!r} refused/reason {a.get('refused')!r}/{a.get('reason')!r}")
    got_p = [(next((k for k in ("gate_shape", "gate_refuse", "gate_impl") if k in p), None),
              p.get("gate_shape", p.get("gate_refuse", p.get("gate_impl")))) for p in probes]
    if got_p != [(k, lab) for k, lab, _ in PROBES]:
        why.append(f"probe manifest: got {len(got_p)} probes, want {GATE_PROBES} in the pre-registered order")
    else:
        for p, (kind, lab, rsn) in zip(probes, PROBES):
            rel, val = p.get("release"), p.get("validation")
            if not (_verdict_ok(rel) and _verdict_ok(val)):
                why.append(f"{kind} {lab!r}: malformed verdicts")
                continue
            if kind == "gate_shape":
                # every reachable row has the build's cap; strict release admits, a capped release refuses
                ok = (rel["admitted"] is (not capped) and val["admitted"] is True and rel["rows"] >= 12 and rel["other"] == 0
                      and ((capped and rel["validated"] == 0 and rel["implemented"] == rel["rows"])
                           or (not capped and rel["implemented"] == 0 and rel["validated"] == rel["rows"])))
            elif kind == "gate_refuse":
                ok = (rel["admitted"] is False and val["admitted"] is False and rsn in val["reason"]
                      and (capped or rsn in rel["reason"]))
            else:  # gate_impl: gpu-implemented at the release level in every build, admitted at the validation level
                ok = (rel["admitted"] is False and val["admitted"] is True and rel["implemented"] >= 1 and rel["other"] == 0
                      and (capped or rsn in rel["reason"]) and (not capped or rel["validated"] == 0))
            if not ok:
                why.append(f"{kind} {lab!r}: release {rel!r} validation {val!r}"[:400])
    if not (len(abi) == 1 and abi[0].get("abi_release") is True and abi[0].get("admitted") is False):
        why.append(f"abi release {abi!r}")
    return not why, why


def count_ptx(rc, stdout, stderr=""):
    """cuobjdump -lptx (stdout and stderr split) through E.parse_cuobjdump_lptx: rc must be exactly int 0, no fatal / error
    diagnostic, every stdout line a 'PTX file k:' / 'ELF file k:' entry or a 'cuobjdump info' note (never counted, e.g.
    'cuobjdump info : No PTX file found'), PTX indices 1..n.  Returns (ok, count): ok only for zero PTX; (False, None) when
    the output is refused."""
    try:
        n = E.parse_cuobjdump_lptx(rc, stdout, stderr)
    except E.EvidenceError:
        return False, None
    return n == 0, n


_ELF_LINE = re.compile(r"ELF file\s+(\d+): \S*\.(sm_\d+[a-z]?)\.cubin")


def cubin_archs_ok(rc, stdout, stderr, arch):
    """cuobjdump -lelf: rc exactly int 0, nothing on stderr but 'cuobjdump info' notes, every stdout line an
    'ELF file k: <name>.sm_<a>.cubin' entry (indices 1..n, n >= 1) or a 'cuobjdump info' note, and every cubin exactly
    sm_<arch> with arch a decimal string.  Returns (ok, n_cubins or None, sorted distinct archs or None)."""
    if type(rc) is not int or rc != 0 or not isinstance(arch, str) or not re.fullmatch(r"\d+", arch):
        return False, None, None
    if any(ln.strip() and not ln.strip().startswith("cuobjdump info") for ln in (stderr or "").splitlines()):
        return False, None, None
    idx, archs = [], []
    for ln in (stdout or "").splitlines():
        s_ = ln.strip()
        if not s_ or s_.startswith("cuobjdump info"):
            continue
        m = _ELF_LINE.fullmatch(s_)
        if not m:
            return False, None, None
        idx.append(int(m.group(1)))
        archs.append(m.group(2))
    ok = bool(idx) and idx == list(range(1, len(idx) + 1)) and set(archs) == {f"sm_{arch}"}
    return ok, len(idx), sorted(set(archs))


# --------------------------------------------------------------------------------------------- step context
class T:
    def __init__(self, a):
        self.root, self.work, self.serial = os.path.realpath(a.root), os.path.realpath(a.work), a.serial
        self.cpus = os.environ.get("SWG_CPUS", "")
        self.step, self.sha = a.step, a.sha
        self.checks = []
        self.kscip_plan = {}
        self.key = getattr(a, "key", None)
        self.label = getattr(a, "label", None) or LANE
        os.makedirs(self.work, exist_ok=True)

    def p(self, *x):
        return os.path.join(self.root, *x)

    def w(self, *x):
        return os.path.join(self.work, *x)

    def pin(self):
        return (["taskset", "-c", self.cpus] if self.cpus else []) + ["nice", "-n", "19"]

    def gpu(self, timeout):
        return [self.p("scripts", "gpu_run.sh"), "--label", self.label, "--timeout", str(int(timeout) + 120), "--wait", "7200", "--"]

    def check(self, name, ok, ev):
        self.checks.append({"name": f"{self.step}.{name}", "ok": ok is True, "ev": ev})
        print(("PASS " if ok is True else "FAIL ") + f"{self.step}.{name}", flush=True)

    def rm(self, path):
        real = os.path.realpath(path)
        if not real.startswith(self.work + os.sep) or os.path.islink(path):
            raise RuntimeError(f"refusing to delete {path} (outside {self.work} or a symlink)")
        if os.path.isdir(real):
            shutil.rmtree(real)
        elif os.path.lexists(real):
            os.remove(real)

    def finish(self):
        names = [c["name"] for c in self.checks]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            self.checks.append({"name": f"{self.step}.unique_check_names", "ok": False, "ev": {"duplicates": dup}})
            names.append(f"{self.step}.unique_check_names")
        done = self.w(f"{self.step}.done")
        if os.path.lexists(done):
            os.remove(done)
        write_atomic(checks_path(self.work, self.step), "".join(dumps(c) + "\n" for c in self.checks))
        ok = bool(self.checks) and all(c["ok"] is True for c in self.checks)
        if ok and E.is_hex64(self.key):   # no key -> never a .done (an unbound record cannot be resumed or scored)
            write_atomic(done, dumps({"step": self.step, "sha": self.sha, "key": self.key, "ok": True, "checks": names}) + "\n")
        return ok


# --------------------------------------------------------------------------------------------- decks
def stage(t, name, spec, rd):
    """fresh run directory with INPUT + inputs; every deck has an UNFORMATTED hotfile (full-precision AC2). Returns the
    deck identity: sha256 of INPUT (variant / kscip decks: plus every edited or added input file)."""
    if os.path.lexists(rd):
        t.rm(rd)
    kind = spec["src"][0]
    extra = []
    if kind in ("case", "variant", "kscip"):
        case = spec["src"][1]
        rc, o = sh([sys.executable, "-I", t.p("oracle", "tools", "caseman.py"), "stage", case, rd], timeout=600)
        if rc != 0:
            raise RuntimeError(f"caseman stage {case}: {tail(o)}")
        if kind == "variant":
            ed = spec["src"][2]
            ip = os.path.join(rd, "INPUT")
            for fn, want in ([ed["deck"]] if ed.get("deck") else []) + list(ed.get("files") or []):
                src_f = t.p("tests", "cases", case, fn)
                if sha256(src_f) != want:
                    raise RuntimeError(f"{name}: {fn} sha256 {sha256(src_f)} != pinned {want}")
                shutil.copyfile(src_f, ip if ed.get("deck") and fn == ed["deck"][0] else os.path.join(rd, fn))
                extra.append(f"{fn}:{want}")
            lines = open(ip, encoding="latin-1").read().split("\n")
            for d in ed["drop"]:
                hit = [i for i, ln in enumerate(lines) if ln.strip().upper() == d.upper()]
                if len(hit) != 1:
                    raise RuntimeError(f"{name}: drop '{d}' matched {len(hit)} lines")
                del lines[hit[0]]
            txt = "\n".join(lines)
            for a, b in ed["replace"]:
                if txt.count(a) != 1:
                    raise RuntimeError(f"{name}: replace '{a}' matched {txt.count(a)} times")
                txt = txt.replace(a, b)
            lines = txt.split("\n")
            comp = [i for i, ln in enumerate(lines) if re.match(r"^\s*COMPUTE\b", ln, re.I)]
            if len(comp) != 1:
                raise RuntimeError(f"{name}: {len(comp)} COMPUTE lines")
            lines[comp[0]:comp[0]] = ed["insert"]
            with open(ip, "w", encoding="latin-1") as f:
                f.write("\n".join(lines))
        elif kind == "kscip":
            plan = t.kscip_plan.get(name)
            if not plan:
                raise RuntimeError(f"{name}: no KSCIP1 tie plan")
            bot = os.path.join(rd, spec["src"][2]["bottom"])
            H.set_bottom_values(bot, plan["indices"], plan["depth_text"])
            extra.append(f"{spec['src'][2]['bottom']}:{sha256(bot)}")
    elif kind == "pkg":
        extra.append(stage_pkg(rd, spec["src"][1]))
    else:
        sys.path.insert(0, t.p("tests", "batch"))
        import gate_m2fp as M  # noqa: E402  (deck builders of the m2-inverse-fullphys DISSURF fixtures, read-only)
        M.stage(rd, spec["src"][1], t.work)
    deck = open(os.path.join(rd, "INPUT"), encoding="latin-1").read()
    if not re.search(r"(?im)^\s*HOTFILE\b.*\bUNFORMATTED\b", deck):
        raise RuntimeError(f"{name}: deck has no UNFORMATTED hotfile")
    dk = sha256(os.path.join(rd, "INPUT"))
    return dk if not extra else dk + "+" + "+".join(extra)


def stage_pkg(rd, rel):
    """copy one real Tenerife deck directory of canairy_real_pkg after its custody check: the package SHA256SUMS has the
    pinned digest, every file of the directory is listed there with the same sha256 (no unlisted file, no missing
    file); the deck gets the bit-preserving UNFORMATTED hotfile after COMPUTE (no effect on the solve)."""
    root = os.path.join(os.environ.get("SWG_DATA", ""), *PKG_DIR)
    sums = os.path.join(root, "SHA256SUMS")
    if not os.environ.get("SWG_DATA") or sha256(sums) != PKG_SUMS_SHA256:
        raise RuntimeError(f"canairy_real_pkg custody: SHA256SUMS missing or not {PKG_SUMS_SHA256[:12]}")
    listed = {}
    for ln in open(sums, encoding="ascii").read().splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  (\S+)", ln)
        if not m or m.group(2) in listed:
            raise RuntimeError(f"canairy_real_pkg custody: malformed / duplicate line {ln[:80]!r}")
        listed[m.group(2)] = m.group(1)
    src = os.path.join(root, rel)
    names = sorted(os.listdir(src))
    want = sorted(k[len(rel) + 1:] for k in listed if k.startswith(rel + "/") and "/" not in k[len(rel) + 1:])
    if names != want or "INPUT" not in names:
        raise RuntimeError(f"{rel}: files {names} != SHA256SUMS entries {want}")
    os.makedirs(rd)
    for n in names:
        shutil.copyfile(os.path.join(src, n), os.path.join(rd, n))
        if sha256(os.path.join(rd, n)) != listed[rel + "/" + n]:
            raise RuntimeError(f"{rel}/{n}: sha256 differs from SHA256SUMS")
    ip = os.path.join(rd, "INPUT")
    lines = open(ip, encoding="latin-1").read().split("\n")
    comp = [i for i, ln in enumerate(lines) if re.match(r"^\s*COMPUTE\b", ln, re.I)]
    if len(comp) != 1 or any(re.match(r"^\s*HOTFILE\b", ln, re.I) for ln in lines):
        raise RuntimeError(f"{rel}: {len(comp)} COMPUTE lines or an existing HOTFILE")
    lines[comp[0] + 1:comp[0] + 1] = ["HOTFILE 'swg_final.hot' UNFORMATTED"]
    with open(ip, "w", encoding="latin-1") as f:
        f.write("\n".join(lines))
    return "pkg:" + listed[rel + "/INPUT"]


def kscip_plan(t, name, spec):
    """ec73f8b tie plan: a probe dispatch capsule of the unmodified base deck (strict release host of the cpu build,
    backend cpu) gives SPCSIG / GRAV; the tie depth D (binary32, SND == 2.5 exactly for one IS, '%.9g' round-trip) goes
    to the bottom values `indices` (all values, or one interior node whose original depth sets the target)"""
    base = spec["src"][1]
    cfg = spec["src"][2]
    pd, capp = t.w(f"kprobe_{name}"), t.w(f"kprobecap_{name}")
    capf = capp + ".0001.swgc"
    for pth in (pd, capf):
        if os.path.lexists(pth):
            t.rm(pth)
    stage(t, name, dict(src=("case", base)), pd)
    bot = os.path.join(pd, cfg["bottom"])
    ntok = len(H.NUM.findall(open(bot, encoding="latin-1").read()))
    idx = list(range(ntok)) if cfg["indices"] == "all" else list(cfg["indices"])
    if cfg["d_target"] is None:
        v = H.bottom_value(bot, idx[0])
        tgt, lo, hi = v, v * cfg["d_min"], v * cfg["d_max"]
    else:
        tgt, lo, hi = cfg["d_target"], cfg["d_min"], cfg["d_max"]
    rc, end, o = run_in(t, t.p("build", "cpu", "host", "swangpu"), pd, {"SWG_CAPSULE": capp, "SWG_CAPSULE_MAX": "1"},
                        deck_timeout(t, base, dict(src=("case", base))))
    plan = None
    try:
        plan = H.plan_from_capsule(capf, tgt, lo, hi) if os.path.exists(capf) else None
    except (OSError, ValueError) as ex:
        o += f" plan error {ex}"
    if plan:
        plan["indices"] = idx
        t.kscip_plan[name] = plan
    t.check("kscip.plan", rc == 0 and end and plan is not None and tgt > 0,
            {"rc": rc, "target": tgt, "range": [lo, hi], "values": ntok, "plan": dict(plan, indices=len(idx)) if plan else None,
             "tail": o if not plan else ""})
    t.rm(pd)
    if os.path.lexists(capf):
        t.rm(capf)


def serial_reference(t, case, rd):
    """the serial run reproduces every pinned reference output of the suite case (case.json reference.outputs)"""
    try:
        with open(t.p("tests", "cases", case, "case.json")) as f:
            ref = (loads_strict(f.read()).get("reference") or {}).get("outputs")
    except (OSError, ValueError) as ex:
        return False, {"error": str(ex)}
    if not (isinstance(ref, dict) and ref):
        return False, {"error": "no reference outputs"}
    got = {k: (sha256(os.path.join(rd, k)) if os.path.isfile(os.path.join(rd, k)) else None) for k in sorted(ref)}
    diff = sorted(k for k in ref if got[k] != ref[k])
    return not diff, {"files": len(ref), "different": diff}


def run_in(t, exe, rd, env, timeout, gpu=False):
    """run `exe` in the staged directory (pinned, nice, timeout); returns (rc, normal_end)"""
    inner = t.pin() + ["timeout", str(int(timeout)), exe]
    cmd = ["bash", "-c", 'cd "$1" && shift && ulimit -c 0 && exec "$@" > console.log 2> stderr.txt', "_", rd] + inner
    if gpu:
        cmd = t.gpu(timeout) + cmd
    rc, o = sh(cmd, env=env, timeout=int(timeout) + 7500)
    return rc, os.path.exists(os.path.join(rd, "norm_end")), tail(o)


def compare(t, ref, test):
    sys.path.insert(0, t.p("tests", "core"))
    import gate_m0_core as G  # noqa: E402
    return G.compare_run_dirs(ref, test)


def records(rd):
    p = os.path.join(rd, "swg_run.jsonl")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [loads_strict(ln) for ln in f if ln.strip()]


def capsule_line(t, exe, capf, expect):
    rc, o = sh([exe, "--capsule", capf, "--expect", expect], timeout=600)
    rec = None
    for ln in o.splitlines():
        if ln.startswith("{"):
            try:
                rec = loads_strict(ln)
            except ValueError as ex:
                rec = {"parse_error": str(ex)}
    return rc, rec, tail(o) if rec is None else ""


def deck_timeout(t, name, spec):
    if "timeout" in spec:
        return spec["timeout"]
    if spec["src"][0] in ("case", "variant"):
        rc, o = sh([sys.executable, "-I", t.p("oracle", "tools", "caseman.py"), "get", spec["src"][1], "timeout_s"], timeout=60)
        if rc == 0 and o.strip().isdigit():
            return int(o.strip())
    return 1800


def m1pos_counted(spec):
    """admitted M1-POS decks: the dispatch record carries the device counters object (EMAX guards, 14293d2)"""
    return spec["expect"] == "cuda" and spec.get("m1pos") == "admit"


def expected_deck_checks(name, spec):
    e = []
    if spec["src"][0] == "kscip":
        e += ["kscip.plan"]
    e += ["serial.normal_end"]
    if spec.get("ref"):
        e += ["serial.reproduces_reference"]
    e += ["strict_cuda.normal_end", "strict_cuda.record", "strict_cuda.byte_identical_to_serial"]
    if m1pos_counted(spec):
        e += ["strict_cuda.emax_counters"]
    if spec.get("m1pos") is not None or spec.get("terms") is not None:
        e += ["capsule.strict", "capsule.prod"]
    if spec.get("witness") == "kscip_tie":
        e += ["witness.kscip_tie"]
    if spec.get("prod"):
        e += ["prod_release.normal_end", "prod_release.record", "prod_release.byte_identical_to_serial"]
    if spec.get("cpu"):
        e += ["strict_cpu.normal_end", "strict_cpu.record", "strict_cpu.byte_identical_to_serial"]
        if m1pos_counted(spec):
            e += ["strict_cpu.emax_counters"]
    return [f"deck_{name}.{x}" for x in e]


def step_deck(t, name):
    spec = DECKS[name]
    tmo = deck_timeout(t, name, spec)
    ser = t.w(f"serial_{name}")
    capp = t.w(f"cap_{name}")
    capf = capp + ".0001.swgc"
    for pth in (capf,):
        if os.path.lexists(pth):
            t.rm(pth)
    if spec["src"][0] == "kscip":
        kscip_plan(t, name, spec)
    dk = stage(t, name, spec, ser)
    src, s_end, s_o = run_in(t, os.path.realpath(t.serial), ser, {}, tmo)
    t.check("serial.normal_end", src == 0 and s_end, {"rc": src, "deck_sha256": dk, "serial_sha256": sha256(t.serial),
                                                      "tail": s_o if not s_end else ""})
    if spec.get("ref"):
        rok, rev = serial_reference(t, spec["src"][1], ser) if (src == 0 and s_end) else (False, {"error": "no serial run"})
        t.check("serial.reproduces_reference", rok, rev)

    def hosted(tag, exe, env, gpu, judge):
        rd = t.w(f"{tag}_{name}")
        dk2 = stage(t, name, spec, rd)
        rc, end, o = run_in(t, exe, rd, env, tmo, gpu=gpu)
        t.check(f"{tag}.normal_end", rc == 0 and end and dk2 == dk, {"rc": rc, "deck_same": dk2 == dk,
                                                                      "exe_sha256": sha256(exe) if os.path.isfile(exe) else None,
                                                                      "tail": o if not end else ""})
        try:
            recs = records(rd)
        except ValueError as ex:
            recs = [{"parse_error": str(ex)}]
        jok, jwhy = judge(recs)
        ds = dispatches(recs)
        t.check(f"{tag}.record", jok, {"why": jwhy, "dispatches": len(ds), "backends": sorted({str(r.get("backend")) for r in ds}),
                                      "reason": ds[0].get("reason") if ds else None,
                                      "row_status": sorted({str(g.get("status")) for r in ds for g in (r.get("gate_rows") or [])})})
        if m1pos_counted(spec) and tag in ("strict_cuda", "strict_cpu"):
            cok, cwhy, tot = H.judge_counters(recs, spec.get("negzero_min"))
            t.check(f"{tag}.emax_counters", cok, {"why": cwhy, "totals": tot})
        cmp_ = compare(t, ser, rd) if (src == 0 and s_end and rc == 0 and end) else {"identical": False}
        t.check(f"{tag}.byte_identical_to_serial", cmp_.get("identical") is True,
                {k: cmp_.get(k) for k in ("files", "missing", "extra", "different", "identical", "solves")})
        return rd

    want = spec["expect"]
    strict_judge = (lambda r: judge_strict_admitted(r, "cuda")) if want == "cuda" else (lambda r: judge_refused(r, spec["reason"]))
    env = {"SWG_CAPSULE": capp, "SWG_CAPSULE_MAX": "1"}
    if want == "cuda":
        env["SWG_FALLBACK"] = "none"  # a device failure must end the run, never fall back silently
    rd = hosted("strict_cuda", t.p("build", PRESET, "host", "swangpu"), env, True, strict_judge)
    t.rm(rd)
    if spec.get("m1pos") is not None or spec.get("terms") is not None:
        expect = spec.get("m1pos") or "refuse"
        for prof, exe in (("strict", t.p("build", PRESET, "m1pos_admit")), ("prod", t.p("build", PRESET, "m1pos_admit_prod"))):
            if os.path.exists(capf):
                arc, rec, o = capsule_line(t, exe, capf, expect)
                ok, why = judge_capsule(rec, spec, prof)
                ok = ok and arc == 0
            else:
                arc, rec, o, ok, why = None, None, "", False, ["capsule missing"]
            t.check(f"capsule.{prof}", ok, {"rc": arc, "rec": rec, "why": why, "tail": o})
    if spec.get("witness") == "kscip_tie":
        # ec73f8b: the admitted dispatch really reaches KSCIP1's SND == 2.5 tie (re-derived from the capsule, float32 exact)
        try:
            w = H.kscip_witness(capf) if os.path.exists(capf) else {"error": "capsule missing"}
        except (OSError, ValueError) as ex:
            w = {"error": str(ex)}
        t.check("witness.kscip_tie", is_int(w.get("tie_bins")) and w["tie_bins"] > 0 and w.get("tie_points", 0) > 0
                and w.get("wet_points", 0) > 0, w)
    if os.path.lexists(capf):
        t.rm(capf)
    if spec.get("prod"):
        rd = hosted("prod_release", t.w("build", "prod", "host", "swangpu"), {"SWG_ADMIT": "implemented"}, True,
                    lambda r: judge_prod_refused(r, spec["rows"] == "admit"))
        t.rm(rd)
    if spec.get("cpu"):
        cj = (lambda r: judge_strict_admitted(r, "cpu")) if want == "cuda" else (lambda r: judge_refused(r, spec["reason"]))
        rd = hosted("strict_cpu", t.p("build", "cpu", "host", "swangpu"),
                    {"SWG_FALLBACK": "none"} if want == "cuda" else {}, False, cj)
        t.rm(rd)
    t.rm(ser)


# --------------------------------------------------------------------------------------------- other steps
def step_admit_unit(t):
    for k, build, exe, prof, archs_ok, cap, capped in ADMIT_BINS:
        rc, o = sh([t.p("build", build, exe)], env={"SWG_RUN_RECORD": "off"}, timeout=600)
        ok, why = judge_admit_unit(rc, o, prof, archs_ok, cap, capped)
        if k == "unval_arch":  # the CTest pass line of §6e: every one of the 46 promoted rows reached, capped
            line = "arch_scope: validated_cuda_archs_ok=0 fp_profile=strict cap=gpu-implemented rows_reached=46"
            if o.splitlines().count(line) != 1:
                ok, why = False, why + ["arch_scope line"]
        elif o.count("rows_reached=46\n") != 1:
            ok, why = False, why + ["rows_reached=46 line"]
        t.check(f"{k}.all_arms_probes_pass", ok, {"why": why, "tail": tail(o, 1500) if not ok else ""})


# pre-registered row census of v2.4.0 (lane v24-flip-code: 46 strict gpu-validated + 62 gpu-implemented = 108 rows;
# prod and a CUDA arch outside SWG_VALIDATED_CUDA_ARCHS cap all 108 at gpu-implemented; the validated arch list is ["61", "120"]
# (v2.0.0 sm_120 promotion, lane sm120-v2-promote: CMakeLists.txt + features.yaml + this constant flipped together)
FEATURES_STATUS_WANT = {"gpu-validated": 46, "gpu-implemented": 62}
FEATURES_EFF_WANT = {"strict": {"gpu-validated": 46, "gpu-implemented": 62}, "prod": {"gpu-implemented": 108},
                     "strict_unvalidated_arch": {"gpu-implemented": 108}}
FEATURES_ARCHS_WANT = ["61", "120"]   # S1: a promotion commit sets this AND CMakeLists.txt AND features.yaml (selftest: archs_want_is_configured)
UNVALIDATED_PROBE_ARCH = "90"  # an arch outside every validated list: the must-fail / extra-arch mutant of the selftest (S1)


def cmake_validated_archs(cml_text):
    """the SWG_VALIDATED_CUDA_ARCHS default list of a CMakeLists.txt text (exactly one line), else None"""
    m = re.findall(r'(?m)^set\(SWG_VALIDATED_CUDA_ARCHS "([^"]*)"', cml_text)
    return m[0].split(";") if len(m) == 1 else None


def yaml_arch_text(archs):
    """features.yaml validated_scope.arch spelling of an arch list (sm_61 / [sm_61, sm_120])"""
    return "sm_" + archs[0] if len(archs) == 1 else "[" + ", ".join("sm_" + a for a in archs) + "]"


def features_counts_ok(d, archs_want=None):
    """check_features.py counts: exactly 37 gpu-validated + 71 gpu-implemented (strict) / 108 gpu-implemented (prod) / 108
    gpu-implemented on a CUDA arch outside SWG_VALIDATED_CUDA_ARCHS (strict_unvalidated_arch, M1_PROMOTE_DECISION §6e),
    108 yaml rows == 108 code rows, every count a real int (37.0 or a bool is rejected), exactly these three profiles (a
    missing or extra key fails), the validated arch list exactly FEATURES_ARCHS_WANT and the CMake arch cap actually checked."""
    def ints(m):
        return isinstance(m, dict) and all(is_int(v) for v in m.values())
    eff = d.get("effective_status_counts")
    return (ints(d.get("status_counts")) and d["status_counts"] == FEATURES_STATUS_WANT and isinstance(eff, dict)
            and set(eff) == set(FEATURES_EFF_WANT) and all(ints(v) for v in eff.values())
            and eff == FEATURES_EFF_WANT and d.get("cmake_checked") is True
            and is_int(d.get("yaml_rows")) and is_int(d.get("code_rows")) and d["yaml_rows"] == d["code_rows"] == 108
            and d.get("validated_cuda_archs") == (FEATURES_ARCHS_WANT if archs_want is None else archs_want))


def step_features(t):
    rc, o = sh([sys.executable, "-I", t.p("tests", "m1a", "check_features.py"), t.root], timeout=120)
    try:
        d = loads_strict(o.strip().splitlines()[-1])
    except (ValueError, IndexError) as ex:
        d = {"parse_error": str(ex)}
    if not isinstance(d, dict):
        d = {"parse_error": "not an object"}
    ok = (rc == 0 and d.get("ok") is True and features_counts_ok(d)
          and d.get("scope_errors") == [] and (d.get("validated_scope") or {}).get("fp_profile") == "strict")
    t.check("rows_scope_cap_46_62_strict", ok, d)
    rc2, o2 = sh([sys.executable, "-I", t.p("tests", "m1a", "check_features.py"), "--selftest"], timeout=600)
    try:
        d2 = loads_strict(o2.strip().splitlines()[-1])
    except (ValueError, IndexError) as ex:
        d2 = {"parse_error": str(ex)}
    t.check("multi_arch_selftest", rc2 == 0 and isinstance(d2, dict) and d2.get("selftest") is True
            and is_int(d2.get("probes")) and d2["probes"] == 20, d2)


def step_hotfix_unit(t):
    """14293d2 / ec73f8b unit witnesses (10e SINTGRL -0.0f, 10f KSCIP1) in the strict and the prod unit binary"""
    for k, exe, prof in (("strict", t.p("build", PRESET, "m1pos_unit"), "strict"),
                         ("prod", t.p("build", PRESET, "m1pos_unit_prod"), "prod")):
        rc, o = sh(t.gpu(1800) + ["timeout", "1800", exe], env={"SWG_RUN_RECORD": "off"}, timeout=1800 + 7400)
        try:
            with open(exe, "rb") as f:
                blob = f.read()
        except OSError:
            blob = b""
        ok, why = H.judge_m1pos_unit(rc, o, prof, blob)
        t.check(f"m1pos_unit_{k}.10e_10f", ok, {"why": why, "rc": rc, "exe_sha256": sha256(exe) if blob else None,
                                               "tail": tail(o, 800) if not ok else ""})


def step_hotfix_m1a_admit(t):
    """ec73f8b table witnesses on a real release dispatch capsule of m1a_refrac (strict release host, cuda)"""
    capp, rd = t.w("m1a_cap", "m1a_refrac"), t.w("m1a_cap_run")
    capf = capp + ".0001.swgc"
    for pth in (t.w("m1a_cap"), rd):
        if os.path.lexists(pth):
            t.rm(pth)
    os.makedirs(t.w("m1a_cap"))
    spec = dict(src=("case", "m1a_refrac"))
    stage(t, "m1a_refrac", spec, rd)
    rc, end, o = run_in(t, t.p("build", PRESET, "host", "swangpu"), rd,
                        {"SWG_CAPSULE": capp, "SWG_CAPSULE_MAX": "1", "SWG_FALLBACK": "none"}, deck_timeout(t, "m1a_refrac", spec),
                        gpu=True)
    t.check("capsule", rc == 0 and end and os.path.exists(capf), {"rc": rc, "tail": o if not end else ""})
    t.rm(rd)
    for be in ("cpu", "cuda"):
        js = t.w(f"m1a_admit_{be}.json")
        if os.path.lexists(js):
            t.rm(js)
        cmd = [t.p("build", PRESET, "m1a_admit"), capf, "--backend", be, "--json", js]
        arc, ao = sh(t.gpu(900) + cmd if be == "cuda" else t.pin() + cmd, env={"SWG_RUN_RECORD": "off"}, timeout=8500)
        try:
            with open(js) as f:
                doc = loads_strict(f.read())
        except (OSError, ValueError) as ex:
            doc = {"error": str(ex)}
        ok, why = H.judge_m1a_admit(arc, doc, be) if os.path.exists(capf) else (False, ["no capsule"])
        t.check(f"m1a_admit_{be}.kscip_covered_swpsel_sector_refused", ok,
                {"why": why, "rc": arc, "checks": sorted((doc.get("checks") or {}).keys()) if isinstance(doc, dict) else None,
                 "tail": tail(ao, 600) if not ok else ""})
        if os.path.lexists(js):
            t.rm(js)
    t.rm(t.w("m1a_cap"))


def step_ptx(t):
    b = t.p("build", PRESET)
    arch = os.environ.get("SWG_CUDA_ARCH")
    for k, f in (("libswg_host", os.path.join(b, "libswg_host.so")), ("libswg_host_prod", os.path.join(b, "libswg_host_prod.so")),
                 ("swg_serve", os.path.join(b, "swg-serve")), ("swg_serve_prod", os.path.join(b, "swg-serve_prod"))):
        if not os.path.exists(f):
            t.check(f"{k}.zero_ptx", False, {"missing": f})
            continue
        rc, out, err = sh(["cuobjdump", "-lptx", f], timeout=300, split=True)
        ok, n = count_ptx(rc, out, err)
        rcs, outs, errs = sh(["cuobjdump", "-lelf", f], timeout=300, split=True)
        # a DSO without any device code would pass vacuously: the CUDA artifacts must carry cubins, and every cubin must be
        # exactly sm_<SWG_CUDA_ARCH> (Pass-1 A1: a stale sm_61 build must never pass a gate that claims another arch)
        aok, cubins, archs = cubin_archs_ok(rcs, outs, errs, arch)
        t.check(f"{k}.zero_ptx", ok and aok,
                {"rc": rc, "ptx": n, "stderr": tail(err, 200), "elf_rc": rcs, "cubins": cubins, "cubin_archs": archs,
                 "want_arch": arch})


def step_prod_host(t):
    out = t.w("build", "prod", "host")  # host/build_host.sh only builds into */build/*/host
    if os.path.lexists(out):
        t.rm(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    lib = t.p("build", PRESET, "libswg_host_prod.so")
    rc, o = sh(t.pin() + [t.p("host", "build_host.sh"), "--lib", "swg_host_prod", t.root, out, lib], timeout=2400)
    exe = os.path.join(out, "swangpu")
    rc2, ro = sh(["readelf", "-d", exe], timeout=60)
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[(libswg[^\]]*)\]", ro)
    rc3, lo = sh(["ldd", exe], timeout=60)
    m = re.search(r"libswg_host_prod\.so => (\S+)", lo)
    t.check("release_prod_host_links_libswg_host_prod", rc == 0 and os.path.exists(exe) and needed == ["libswg_host_prod.so"]
            and bool(m) and os.path.realpath(m.group(1)) == os.path.realpath(lib),
            {"rc": rc, "needed": needed, "ldd": m.group(1) if m else None, "tail": tail(o) if rc else ""})


def serve_session(t, exe, reqs, env, backend, gpu):
    inp = "".join(json.dumps(r) + "\n" for r in reqs)
    cmd = t.pin() + [exe, "--backend", backend, "--allow-root", t.w("serve_caps")]
    if gpu:
        # the GPU lock wrapper does not forward stdin: requests and responses go through run-scoped files
        req, resp = t.w("serve_req.jsonl"), t.w("serve_resp.jsonl")
        for pth in (req, resp):
            if os.path.lexists(pth):
                t.rm(pth)
        with open(req, "w") as f:
            f.write(inp)
        cmd = t.gpu(1800) + ["bash", "-c", 'r="$1"; o="$2"; shift 2; exec "$@" < "$r" > "$o"', "_", req, resp] + cmd
        rc, _, err = sh(cmd, env=env, timeout=9000, split=True)
        out = open(resp, errors="replace").read() if os.path.exists(resp) else ""
        t.rm(req)
        if os.path.lexists(resp):
            t.rm(resp)
    else:
        rc, out, err = sh(cmd, env=env, timeout=9000, split=True, inp=inp)
    rs = []
    for ln in out.splitlines():
        if ln.strip():
            try:
                rs.append(loads_strict(ln))
            except ValueError as ex:
                rs.append({"ok": None, "parse_error": str(ex)})
    return rc, rs, tail(err)


def step_serve(t):
    cd = t.w("serve_caps")
    if os.path.lexists(cd):   # Pass-1 A1: capsules of an interrupted earlier run (older binaries) are never reused
        t.rm(cd)
    os.makedirs(cd)
    caps = {}
    for c in SERVE_DECKS:  # dispatch-entry capsules of the release strict host (regenerated every run of this step)
        capp = os.path.join(cd, c)
        capf = capp + ".0001.swgc"
        rd = t.w(f"servecap_{c}")
        if os.path.lexists(rd):
            t.rm(rd)
        stage(t, c, DECKS[c], rd)
        rc, end, o = run_in(t, t.p("build", PRESET, "host", "swangpu"), rd,
                            {"SWG_CAPSULE": capp, "SWG_CAPSULE_MAX": "1", "SWG_FALLBACK": "none"}, deck_timeout(t, c, DECKS[c]), gpu=True)
        t.rm(rd)
        caps[c] = capf
    have = all(os.path.exists(v) for v in caps.values())
    loads = [{"op": "load_m1pos", "name": "h", "capsule": caps["haringvliet01"]},
             {"op": "load_m1pos", "name": "cp", "capsule": caps["canairy_parent"], "as_parent": True},
             {"op": "load_m1pos", "name": "cn", "capsule": caps["canairy_nest"], "as_parent": False}]
    b = t.p("build", PRESET)
    # release strict: admitted at gpu-validated without the opt-in (and SWG_ADMIT is ignored), haringvliet01 solved on cuda
    for tag, env in (("no_env", {}), ("env_admit_ignored", {"SWG_ADMIT": "implemented"})):
        reqs = [{"op": "hello"}] + loads + [{"op": "solve_m1pos", "name": "h"}, {"op": "shutdown"}]
        rc, rs, err = serve_session(t, os.path.join(b, "swg-serve"), reqs, env, "cuda", True)
        full = have and rc == 0 and len(rs) == len(reqs)
        ok = (full and rs[0].get("ok") is True and rs[0].get("backend") == "cuda"
              and all(r.get("ok") is True and r.get("admission") == "gpu-validated" for r in rs[1:4]) and rs[4].get("ok") is True)
        t.check(f"release_strict_{tag}.admits_gpu_validated_and_solves", ok,
                {"rc": rc, "n": len(rs), "hello": rs[0] if rs else None, "loads": [{k: r.get(k) for k in ("ok", "admission", "error")}
                                                                                   for r in rs[1:4]],
                 "solve": {k: rs[4].get(k) for k in ("ok", "error", "iterations", "accur")} if len(rs) > 4 else None, "stderr": err})
    # release prod: refused even with SWG_ADMIT=implemented (rows capped at gpu-implemented)
    reqs = loads + [{"op": "shutdown"}]
    rc, rs, err = serve_session(t, os.path.join(b, "swg-serve_prod"), reqs, {"SWG_ADMIT": "implemented"}, "cuda", True)
    ok = (have and rc == 0 and len(rs) == len(reqs) and all(r.get("ok") is False and "feature gate refused" in str(r.get("error"))
                                                            and "not gpu-validated" in str(r.get("error")) for r in rs[:3]))
    t.check("release_prod_refuses_all_3_with_env_admit", ok, {"rc": rc, "errors": [r.get("error") for r in rs[:3]], "stderr": err})
    # validation strict server: production rule without the opt-in (now gpu-validated), lane level with it
    for tag, env, lvl in (("no_opt_in", {}, "gpu-validated"), ("opt_in", {"SWG_ADMIT": "implemented"}, "gpu-implemented")):
        rc, rs, err = serve_session(t, os.path.join(b, "swg-serve_val"), loads + [{"op": "shutdown"}], env, "cpu", False)
        ok = have and rc == 0 and len(rs) == 4 and all(r.get("ok") is True and r.get("admission") == lvl for r in rs[:3])
        t.check(f"validation_strict_{tag}.admission_{lvl}", ok,
                {"rc": rc, "loads": [{k: r.get(k) for k in ("ok", "admission", "error")} for r in rs[:3]], "stderr": err})
    t.rm(cd)


STEP_FNS = {"admit_unit": step_admit_unit, "features": step_features, "ptx": step_ptx, "prod_host": step_prod_host,
            "hotfix_unit": step_hotfix_unit, "hotfix_m1a_admit": step_hotfix_m1a_admit, "serve": step_serve}

# --------------------------------------------------------------------------------------------- verdict
BUILD_STEPS = ["build_cuda", "build_cpu", "build_asan"]
AP_STEPS = (["prod_host", "features", "admit_unit", "hotfix_unit", "hotfix_m1a_admit", "ptx"] + ["deck_" + d for d in DECKS]
            + ["serve"])
# gate order: selftest, oracle_serial (key_src) -> builds, prod host (key_oracle) -> everything else (key_bin)
EXPECTED_STEPS = (["selftest", "oracle_serial"] + BUILD_STEPS + ["ap_prod_host", "ctest_cuda", "ctest_cpu", "audit_release"]
                  + ["ap_" + s for s in AP_STEPS if s != "prod_host"])


def expected_ap():
    e = ["prod_host.release_prod_host_links_libswg_host_prod"]
    e += ["features.rows_scope_cap_46_62_strict", "features.multi_arch_selftest"]
    e += [f"admit_unit.{k[0]}.all_arms_probes_pass" for k in ADMIT_BINS]
    e += [f"hotfix_unit.m1pos_unit_{k}.10e_10f" for k in ("strict", "prod")]
    e += ["hotfix_m1a_admit.capsule"] + [f"hotfix_m1a_admit.m1a_admit_{b}.kscip_covered_swpsel_sector_refused"
                                         for b in ("cpu", "cuda")]
    e += [f"ptx.{k}.zero_ptx" for k in ("libswg_host", "libswg_host_prod", "swg_serve", "swg_serve_prod")]
    for d, spec in DECKS.items():
        e += expected_deck_checks(d, spec)
    e += ["serve.release_strict_no_env.admits_gpu_validated_and_solves",
          "serve.release_strict_env_admit_ignored.admits_gpu_validated_and_solves",
          "serve.release_prod_refuses_all_3_with_env_admit",
          "serve.validation_strict_no_opt_in.admission_gpu-validated",
          "serve.validation_strict_opt_in.admission_gpu-implemented"]
    return e


def expected_gate_checks():
    """the exact gate.json check census (GATE_CENSUS names): shared by score, verify_gate and --selftest"""
    e = ["step." + s for s in EXPECTED_STEPS]
    e += [s + ".zero_warnings" for s in BUILD_STEPS]
    e += [s + ".all_pass_inventory" for s in ("ctest_cuda", "ctest_cpu")]
    e += ["audit_release.ok_zero_ptx_spills_mutants", "oracle.serial_pinned_or_attested"]
    e += ["identity.ident_json_consistent", "identity.clean_head_bound", "identity.live_state_matches"]
    e += ["ap." + n for n in expected_ap()]
    e += ["census.ap_exact", "checkout.clean_detached"]
    return e


CTEST_SUMMARY = re.compile(r"(?m)^(\d+)% tests passed(?:, (\d+) tests failed)? out of (\d+)\s*$")
CTEST_RESULT = re.compile(r"(?m)^\s*(\d+)/(\d+) Test\s+#(\d+): (\S+) \.*\s+(\S.*?)\s+[0-9.]+ sec\s*$")
# the exact ctest inventory of main @ b4513cd (lane m2-promote-judge-fix; source reading of every add_test in CMakeLists.txt,
# cmake/*.cmake, src/*/*.cmake and tests/*/CMakeLists.txt): CPU 40, CUDA 41 (+ m1pos_speed_a1, SWG_CUDA only) incl.
# stage21_batch_unit (#60); lane stage2-s2-session-glue (#61) adds s2_session and s2_session_release -> CPU 42, CUDA 43;
# lane stage21-fast-rebind (#66) adds stage21_fast_rebind_unit -> CPU 43, CUDA 44. qcm_cpu
# needs the serial oracle objects (oracle/build/serial/SwanQCM.o): the gate builds the oracle BEFORE configuring.
# EXACT: every name run and passed, no other name, total == len(inventory) (a lost or an unregistered test both fail;
# a new test is a pre-registered judge change, never a silent lower bound).
CTEST_REQUIRED_COMMON = ("abi", "arena", "batch_unit", "capsule", "exec_dag", "exec_guard", "exec_queue_model",
                         "exec_queue_threads", "exec_queue_threads_tsan", "exec_queue_threads_weak_orders_race",
                         "m1pos_admit", "m1pos_admit_prod", "m1pos_admit_unval_arch", "m1pos_materialize_nodiscard",
                         "m1pos_speed_test", "m1pos_speed_test_prod", "m1pos_unit", "m1pos_unit_prod", "math_cpu",
                         "nest_unit", "p4_batch_unit", "probe", "qcm_cpu", "qcm_math", "roi_unit", "s2_exec_smoke",
                         "s2_session", "s2_session_release", "sched", "stage21_batch_unit", "stage21_fast_rebind_unit",
                         "test_inverse_fast", "test_inverse_fast_archcap", "test_inverse_fast_prodcap",
                         "test_inverse_fast_prodcap_val", "test_inverse_fast_val", "tmpl_meta",
                         "tsession_release_no_env_swgcore", "tsession_release_no_env_swgcore_prod", "unstruct_busy",
                         "unstruct_dag", "unstruct_exec_smoke", "unstruct_session", "unstruct_session_release",
                         "xnl_2ring_cpu", "xnl_cpu_self", "xnl_hoist_unit",
                         "xnl_hoist_unit_prod", "xnl_hoist_unit_val")
CTEST_REQUIRED = {"ctest_cpu": CTEST_REQUIRED_COMMON, "ctest_cuda": CTEST_REQUIRED_COMMON + ("m1pos_speed_a1",)}
CTEST_MIN = {"ctest_cpu": 49, "ctest_cuda": 50}
assert all(len(v) == CTEST_MIN[k] == len(set(v)) for k, v in CTEST_REQUIRED.items())


def ctest_summary(txt, step):
    """E.parse_ctest_summary (exactly one anchored summary line, 100 %, 0 failed, no failure / not-run / skipped marker,
    one 'Passed' result line per test k/total) plus no 'Failed' word anywhere and the EXACT name inventory: total ==
    CTEST_MIN[step], unique names, the set of names == CTEST_REQUIRED[step], every one passed."""
    if step not in CTEST_REQUIRED:
        return False, {"error": f"unknown ctest step {step!r}"}
    lines = [m.group(0).strip() for m in CTEST_SUMMARY.finditer(txt)]
    summ = {"summary": lines[0] if len(lines) == 1 else lines}
    try:
        total = E.parse_ctest_summary(txt, required_min=CTEST_MIN[step], require_test_lines=True)["total"]
    except E.EvidenceError as ex:
        summ["error"] = str(ex)[:200]
        return False, summ
    if re.search(r"\bFailed\b", txt):
        return False, summ
    res = CTEST_RESULT.findall(txt)
    names = [r[3] for r in res]
    bad = [r[3] for r in res if r[4] != "Passed" or int(r[1]) != total]
    missing = [n for n in CTEST_REQUIRED[step] if n not in names]
    extra = sorted(n for n in set(names) if n not in CTEST_REQUIRED[step])
    dups = sorted({n for n in names if names.count(n) > 1})
    summ.update({"total": total, "results": len(res), "missing": missing, "extra": extra, "not_passed": bad,
                 "duplicates": dups})
    ok = (is_int(total) and total == CTEST_MIN[step] and len(res) == total and not bad and not missing and not extra
          and not dups)
    return ok, summ


def score(root, work, out, sha, dirty, serial, attest=None, live=None, quiet=False):
    """gate verdict.  live: a callable returning the live identity (compute_ident of the judged checkout / work / serial /
    attestation); every step record must carry the digest of its phase from ident.json and ident.json must equal the
    live state (a binary rebuilt, a different arch / toolchain / oracle after a record was written -> RED)"""
    checks = {}

    def add(name, ok, ev):
        checks[name] = {"ok": ok is True, "ev": ev}

    try:
        steps, serr = read_steps(work, sha), None
    except (OSError, ValueError) as ex:
        steps, serr = {}, f"{type(ex).__name__}: {ex}"
    try:
        idt, ierr = read_ident(os.path.join(work, "ident.json")), None
    except (OSError, ValueError) as ex:
        idt, ierr = None, f"{type(ex).__name__}: {ex}"
    icons = ierr is None and ident_consistent(idt)
    add("identity.ident_json_consistent", icons, {"error": ierr})
    keys = {ph: idt[ph]["digest"] for ph in PHASES} if icons else {}
    src = idt["key_src"]["fields"] if icons else {}
    add("identity.clean_head_bound", icons and src.get("git_head") == sha and src.get("git_dirty") is False
        and idt["key_oracle"]["fields"].get("oracle_ok") is True,
        {"git_head": src.get("git_head"), "git_dirty": src.get("git_dirty"), "cuda_arch": src.get("cuda_arch"),
         "validated_cuda_archs": src.get("validated_cuda_archs")})
    lv, lerr = None, None
    if live is not None:
        try:
            lv = live()
        except Exception as ex:  # noqa: BLE001 - a failing recompute is a RED check, never a crash of the scorer
            lerr = f"{type(ex).__name__}: {ex}"
    diff = [ph for ph in PHASES if not (icons and isinstance(lv, dict) and ph in lv and lv[ph] == idt[ph])]
    add("identity.live_state_matches", live is not None and lerr is None and not diff,
        {"error": lerr, "differs": diff, "live": {ph: lv[ph]["digest"] for ph in PHASES if isinstance(lv, dict) and ph in lv}})
    for s in EXPECTED_STEPS:
        key = keys.get(step_phase(s))
        ok = serr is None and key is not None and step_ok_valid(work, s, sha, steps, key)
        ev = {"record": steps.get(s), "phase": step_phase(s), "step_ok_bound": ok, "steps_error": serr}
        if s.startswith("ap_"):
            ev["done_valid"] = key is not None and done_valid(work, s[3:], sha, key)
            ok = ok and ev["done_valid"]
        add("step." + s, ok, ev)
    for s in BUILD_STEPS:
        p = os.path.join(work, s + ".log")
        txt = open(p, errors="replace").read() if os.path.exists(p) else ""
        warn = [ln for ln in txt.splitlines() if re.search(r"\bwarning\b", ln, re.I) and "deprecated-gpu-targets" not in ln
                and "offline compilation for architectures prior" not in ln]
        add(s + ".zero_warnings", os.path.exists(p) and bool(txt) and not warn, {"warnings": warn[:10]})
    for s in ("ctest_cuda", "ctest_cpu"):
        p = os.path.join(work, s + ".log")
        ok, summ = ctest_summary(open(p, errors="replace").read() if os.path.exists(p) else "", s)
        add(s + ".all_pass_inventory", ok, summ)
    try:
        with open(os.path.join(work, "audit_release.json")) as f:
            ad = loads_strict(f.read())
        if not isinstance(ad, dict):
            raise ValueError("not an object")
    except (OSError, ValueError) as ex:
        ad = {"error": str(ex)}
    add("audit_release.ok_zero_ptx_spills_mutants", ad.get("ok") is True and ad.get("failures") == [], {"failures": ad.get("failures"), "error": ad.get("error")})
    ook, omode, oev = oracle_status(root, serial, attest)
    add("oracle.serial_pinned_or_attested", ook, oev)
    apc, dups, foreign, errs = {}, [], [], {}
    for st in AP_STEPS:
        if not os.path.exists(checks_path(work, st)):
            continue
        try:
            recs = read_checks(work, st)
        except (OSError, ValueError) as ex:
            errs[st] = str(ex)
            continue
        for d in recs:
            if not d["name"].startswith(st + "."):
                foreign.append(d["name"])
            if d["name"] in apc:
                dups.append(d["name"])
            apc[d["name"]] = d
    for n, d in apc.items():
        add("ap." + n, d["ok"], d["ev"])
    want = expected_ap()
    missing = [n for n in want if n not in apc]
    extra = [n for n in apc if n not in want]
    add("census.ap_exact", not missing and not extra and not dups and not foreign and not errs,
        {"missing": missing, "extra": extra, "duplicates": dups, "foreign": foreign, "errors": errs, "expected": len(want)})
    add("checkout.clean_detached", str(dirty) == "0", {"dirty_lines": str(dirty)})
    census_gate = sorted(checks) == sorted(expected_gate_checks())
    ok = census_gate and all(c["ok"] is True for c in checks.values())
    g = {"lane": LANE, "sha": sha, "dirty": str(dirty) != "0", "pass": ok, "oracle_mode": omode,
         "identity": {ph: keys.get(ph) for ph in PHASES}, "identity_fields": idt if icons else None,
         "checks_total": len(checks),
         "checks_passed": sum(c["ok"] is True for c in checks.values()),
         "failed": sorted(n for n, c in checks.items() if c["ok"] is not True), "checks": checks}
    E.atomic_dump_json(g, os.path.join(out, "gate.json"), indent=1)   # serialised (allow_nan=False) before anything is written
    if not quiet:
        print(f"[{LANE}] gate pass={ok} {g['checks_passed']}/{g['checks_total']} failed={g['failed']}")
    return g


def verify_gate(path, sha, ident=None):
    """strict re-read of gate.json; with ident (ident.json path) the gate's identity must equal it exactly and the
    identity must be a clean checkout of sha"""
    try:
        with open(path) as f:
            d = loads_strict(f.read())
    except (OSError, ValueError) as ex:
        return False, f"{type(ex).__name__}: {ex}"
    if not isinstance(d, dict):
        return False, "not an object"
    if d.get("lane") != LANE:
        return False, f"lane {d.get('lane')!r} != {LANE}"
    if d.get("sha") != sha:
        return False, f"sha {d.get('sha')!r} != {sha}"
    if d.get("dirty") is not False:
        return False, f"dirty {d.get('dirty')!r}"
    if d.get("pass") is not True:
        return False, f"pass {d.get('pass')!r}"
    if d.get("oracle_mode") not in ("pinned", "attested"):
        return False, f"oracle_mode {d.get('oracle_mode')!r}"
    idg, idf = d.get("identity"), d.get("identity_fields")
    if not (isinstance(idg, dict) and set(idg) == set(PHASES) and all(E.is_hex64(idg[p]) for p in PHASES)
            and ident_consistent(idf) and all(idf[p]["digest"] == idg[p] for p in PHASES)
            and idf["key_src"]["fields"].get("git_head") == sha and idf["key_src"]["fields"].get("git_dirty") is False):
        return False, "identity"
    # Pass-1 A2: the oracle verdict inside the identity is binding even without --ident-file
    kof = idf["key_oracle"]["fields"]
    if kof.get("oracle_ok") is not True or kof.get("oracle_mode") != d.get("oracle_mode"):
        return False, f"identity oracle ok={kof.get('oracle_ok')!r} mode={kof.get('oracle_mode')!r} != {d.get('oracle_mode')!r}"
    if ident is not None:
        try:
            if read_ident(ident) != idf:
                return False, "identity != ident.json"
        except (OSError, ValueError) as ex:
            return False, f"ident {type(ex).__name__}: {ex}"
    cs = d.get("checks")
    n = d.get("checks_total")
    if not (isinstance(cs, dict) and cs and all(isinstance(c, dict) and c.get("ok") is True for c in cs.values())
            and is_int(n) and is_int(d.get("checks_passed")) and d["checks_passed"] == n == len(cs) and d.get("failed") == []):
        return False, "check census"
    want = expected_gate_checks()
    if len(want) != len(set(want)) or set(cs) != set(want):
        return False, f"gate census: missing {sorted(set(want) - set(cs))[:5]} extra {sorted(set(cs) - set(want))[:5]}"
    return True, "ok"


# --------------------------------------------------------------------------------------------- selftest helpers
GATE_CENSUS = 458   # pre-registered: 56 steps + 3 warnings + 2 ctest + audit + oracle + 3 identity + 390 ap + 2


def synth_admit_recs(kind):
    """a synthetic m1pos_admit output of one build kind ("strict" / "prod" / "unval_arch") from the manifests"""
    capped, prof = kind != "strict", ("prod" if kind == "prod" else "strict")

    def v(adm, rows, val, impl, oth, rsn):
        return {"admitted": adm, "rows": rows, "validated": val, "implemented": impl, "other": oth, "reason": rsn}
    recs = [{"arm": lab, "refused": True, "reason": f"m1pos: {rsn} (synthetic)"} for lab, rsn in ADMIT_ARMS]
    recs += [{"ladds_arm": lab, "refused": True, "reason": f"m1pos: {rsn} (synthetic)"} for lab, rsn in LADDS_ARMS]
    for k, lab, rsn in PROBES:
        if k == "gate_shape":
            rel = v(not capped, 12, 0 if capped else 12, 12 if capped else 0, 0, "all 12 reachable feature rows")
            val = v(True, 12, 0 if capped else 12, 12 if capped else 0, 0, "all 12 reachable feature rows")
        elif k == "gate_refuse":
            rr = f"1 of 13 reachable feature rows are not gpu-validated (first: {rsn})"
            rel = v(False, 13, 0 if capped else 12, 12 if capped else 0, 1, rr)
            val = v(False, 13, 0 if capped else 12, 12 if capped else 0, 1, rr)
        else:
            rr = f"1 of 12 reachable feature rows are not gpu-validated (first: {rsn})"
            rel = v(False, 12, 0 if capped else 11, 12 if capped else 1, 0, rr)
            val = v(True, 12, 0 if capped else 11, 12 if capped else 1, 0, "admitted at the validation level")
        recs.append({k: lab, "release": rel, "validation": val})
    recs.append({"abi_release": True, "admitted": False, "reason": "transport input"})
    recs.append({"ok": True, "fp_profile": prof, "failures": 0, "ladds_arms": len(LADDS_ARMS), "gate_probes": GATE_PROBES,
                 "validated_archs_ok": kind != "unval_arch", "validated_cap": "gpu-implemented" if capped else "gpu-validated"})
    return recs


def ser(recs):
    return "".join(dumps(r) + "\n" for r in recs)


def synth_ident(sha, git_dirty=False, cuda_arch="61", profiles="strict", binary=None, serial=None, attest=None, oracle_ok=True,
                oracle_mode=None):
    """a self-consistent synthetic ident.json (selftest): every argument changes a different phase digest"""
    h = lambda x: hashlib.sha256(x.encode()).hexdigest()   # noqa: E731
    src = {"phase": "key_src", "git_head": sha, "git_dirty": git_dirty, "cuda_arch": cuda_arch, "validated_cuda_archs": list(FEATURES_ARCHS_WANT),
           "build_profiles": {"CMakePresets.json": h("presets " + profiles), "CMakeLists.txt": h("cml"), "cmake/oracle_pin.txt": h("pin")},
           "toolchain": {"nvcc": {"rc": 0, "first": "nvcc 12.9", "sha256": h("nvcc")}}, "gpu": "synthetic, 580"}
    out = {"key_src": {"fields": src, "digest": _digest(src)}}
    ora = {"phase": "key_oracle", "key_src": out["key_src"]["digest"], "serial_sha256": serial or "f" * 64,
           "oracle_mode": oracle_mode or ("attested" if attest else "pinned"), "oracle_ok": oracle_ok, "pin_exe_sha256": "f" * 64,
           "attestation_sha256": attest}
    out["key_oracle"] = {"fields": ora, "digest": _digest(ora)}
    b = {"phase": "key_bin", "key_oracle": out["key_oracle"]["digest"],
         "binaries": {"build/cuda/host/swangpu": binary or "a" * 64, "work:build/prod/host/swangpu": "b" * 64}}
    out["key_bin"] = {"fields": b, "digest": _digest(b)}
    return out


# --------------------------------------------------------------------------------------------- selftest
def selftest():
    """CPU-only negative probes; every probe has a positive control so it cannot pass vacuously."""
    here = os.path.dirname(os.path.realpath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    gate_sh = os.path.join(root, "scripts", "gate_m1b_admit_promote.sh")
    sha = "a" * 40
    res = []

    def probe(name, ok, ev=None):
        res.append((name, ok is True))
        print(("PASS " if ok is True else "FAIL ") + "selftest." + name + ("" if ok is True else f" {ev}"), flush=True)

    def wr(p, txt):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(txt)

    with tempfile.TemporaryDirectory(prefix="ap_selftest_") as tmp:
        # 1. stale PASS gate.json + corrupt steps.jsonl through the gate's own --verdict-only: no gate.json survives
        out, work = os.path.join(tmp, "s1", "out"), os.path.join(tmp, "s1", "work")
        wr(os.path.join(out, "gate.json"), dumps({"pass": True, "stale": True, "sha": sha, "dirty": False}) + "\n")
        wr(os.path.join(work, "steps.jsonl"), '{"step":"build_cuda","sha":"' + sha + '","rc":0}\n{corrupt\n')
        rc, o = sh(["bash", gate_sh, "--verdict-only", root, work, out, sha, "0", os.path.join(tmp, "noserial"), "-"], timeout=300)
        gj = os.path.join(out, "gate.json")
        try:
            gd = loads_strict(open(gj).read()) if os.path.exists(gj) else None
        except ValueError:
            gd = {"pass": "unparseable"}
        # the stale PASS never survives; a fresh FAIL verdict (corrupt steps.jsonl -> every step RED) may stay for diagnosis
        probe("stale_gate_json_removed_and_corrupt_steps_fail", rc != 0 and (gd is None or (isinstance(gd, dict) and gd.get("pass") is False
              and "stale" not in gd and gd["checks"]["step.selftest"]["ok"] is False)), {"rc": rc, "out": tail(o)})
        # 2. verify_gate: strict types (bool-as-int, int-as-bool, str), duplicate keys, NaN / 1e309, foreign sha
        census = expected_gate_checks()
        allc = {n: {"ok": True} for n in census}
        idt = synth_ident(sha)
        good = {"lane": LANE, "sha": sha, "dirty": False, "pass": True, "oracle_mode": "pinned",
                "identity": {ph: idt[ph]["digest"] for ph in PHASES}, "identity_fields": idt, "checks": allc,
                "checks_total": len(census), "checks_passed": len(census), "failed": []}
        idirty = synth_ident(sha, git_dirty=True)
        iother = synth_ident("b" * 40)
        ibroken = copy.deepcopy(idt)
        ibroken["key_bin"]["fields"]["binaries"]["build/cuda/host/swangpu"] = "c" * 64   # digest no longer matches fields
        one = {"x": {"ok": True}}
        vg = os.path.join(tmp, "vg.json")

        def with_ident(i, **kw):   # a gate.json carrying identity i, digests rehashed (self-consistent, only the content lies)
            return dumps(dict(good, identity={ph: i[ph]["digest"] for ph in PHASES}, identity_fields=i, **kw))
        iatt = synth_ident(sha, attest="e" * 64)
        bad = {"no_sha": dumps({"pass": True}), "foreign_sha": dumps(dict(good, sha="b" * 40)),
               "dirty_true": dumps(dict(good, dirty=True)), "dirty_int0": dumps(dict(good, dirty=0)),
               "pass_int1": dumps(dict(good, **{"pass": 1})), "pass_str": dumps(dict(good, **{"pass": "true"})),
               "check_ok_int1": dumps(dict(good, checks=dict(allc, **{census[0]: {"ok": 1}}))),
               "checks_total_bool": dumps(dict(good, checks=one, checks_total=True, checks_passed=True)),
               "checks_total_float": dumps(dict(good, checks_total=float(len(census)), checks_passed=float(len(census)))),
               "forged_1check_wrong_lane": dumps(dict(good, lane="wrong-lane", checks=one, checks_total=1, checks_passed=1)),
               "forged_1check_right_lane": dumps(dict(good, checks=one, checks_total=1, checks_passed=1)),
               "no_lane": dumps({k: v for k, v in good.items() if k != "lane"}),
               "census_missing_one": dumps(dict(good, checks={n: c for n, c in allc.items() if n != census[-1]},
                                                checks_total=len(census) - 1, checks_passed=len(census) - 1)),
               "census_extra_one": dumps(dict(good, checks=dict(allc, **{"ap.bogus.extra": {"ok": True}}),
                                              checks_total=len(census) + 1, checks_passed=len(census) + 1)),
               "dup_key": dumps(good)[:-1] + ', "pass": true}', "nan": dumps(good)[:-1] + ', "y": NaN}',
               "inf": dumps(good)[:-1] + ', "y": 1e309}', "failed_check": dumps(dict(good, checks=dict(allc, **{census[0]: {"ok": False}}))),
               "oracle_mode_missing": dumps({k: v for k, v in good.items() if k != "oracle_mode"}),
               "oracle_mode_bogus": dumps(dict(good, oracle_mode="local-repin")),
               "identity_missing": dumps({k: v for k, v in good.items() if k != "identity"}),
               "identity_digest_swapped": dumps(dict(good, identity=dict(good["identity"], key_bin=good["identity"]["key_src"]))),
               "identity_fields_dirty": dumps(dict(good, identity={ph: idirty[ph]["digest"] for ph in PHASES}, identity_fields=idirty)),
               "identity_fields_other_head": dumps(dict(good, identity={ph: iother[ph]["digest"] for ph in PHASES}, identity_fields=iother)),
               "identity_fields_inconsistent": dumps(dict(good, identity_fields=ibroken)),
               "identity_fields_two_phases": dumps(dict(good, identity_fields={k: idt[k] for k in PHASES[:2]})),
               # Pass-1 A2: the oracle verdict inside the identity binds without --ident-file
               "identity_oracle_ok_false": with_ident(synth_ident(sha, oracle_ok=False)),
               "identity_oracle_ok_int1": with_ident(synth_ident(sha, oracle_ok=1)),
               "identity_oracle_ok_missing": with_ident(synth_ident(sha, oracle_ok=None)),
               "identity_oracle_mode_attested_gate_pinned": with_ident(iatt),
               "identity_oracle_mode_pinned_gate_attested": dumps(dict(good, oracle_mode="attested")),
               "identity_oracle_mode_bogus": with_ident(synth_ident(sha, oracle_mode="local-repin"), oracle_mode="local-repin")}
        acc = []
        for k, txt in bad.items():
            wr(vg, txt)
            if verify_gate(vg, sha)[0]:
                acc.append(k)
        wr(vg, with_ident(iatt, oracle_mode="attested"))   # positive control: an attested identity under an attested gate
        att_ok = verify_gate(vg, sha)[0]
        if att_ok is not True:
            acc.append("control_attested_rejected")
        wr(vg, dumps(good))
        identf = os.path.join(tmp, "ident_vg.json")
        wr(identf, dumps(synth_ident(sha, cuda_arch="120")))
        other_ident = verify_gate(vg, sha, identf)[0]
        wr(identf, dumps(idt))
        probe("verify_gate_rejects_all_tampering", not acc and verify_gate(vg, sha)[0] is True and verify_gate(vg, sha, identf)[0] is True
              and other_ident is False and len(census) == GATE_CENSUS and len(set(census)) == GATE_CENSUS,
              {"accepted": acc, "census": len(census), "other_ident_accepted": other_ident})
        # 3. steps.jsonl records: rc bool / str / float / dup key / foreign sha rejected; step_ok beside rc 124 not ok
        acc = []
        K = idt["key_bin"]["digest"]
        for k, ln in {"rc_bool": '{"step":"x","sha":"%s","key":"%s","rc":false}' % (sha, K),
                      "rc_str": '{"step":"x","sha":"%s","key":"%s","rc":"0"}' % (sha, K),
                      "rc_float": '{"step":"x","sha":"%s","key":"%s","rc":0.0}' % (sha, K),
                      "foreign": '{"step":"x","sha":"%s","key":"%s","rc":0}' % ("b" * 40, K),
                      "dup": '{"step":"x","sha":"%s","key":"%s","rc":1,"rc":0}' % (sha, K), "list": "[1]",
                      "no_key": '{"step":"x","sha":"%s","rc":0}' % sha, "key_short": '{"step":"x","sha":"%s","key":"abc","rc":0}' % sha,
                      "key_upper": '{"step":"x","sha":"%s","key":"%s","rc":0}' % (sha, K.upper()),
                      "extra_member": '{"step":"x","sha":"%s","key":"%s","rc":0,"forced":true}' % (sha, K)}.items():
            wr(os.path.join(tmp, "s3", "steps.jsonl"), ln + "\n")
            try:
                read_steps(os.path.join(tmp, "s3"), sha)
                acc.append(k)
            except ValueError:
                pass
        w3 = os.path.join(tmp, "s3b")
        K120 = synth_ident(sha, cuda_arch="120")["key_bin"]["digest"]           # another arch
        KPRD = synth_ident(sha, profiles="prod")["key_bin"]["digest"]           # another build profile
        KBIN = synth_ident(sha, binary="d" * 64)["key_bin"]["digest"]           # a rebuilt / different binary
        KORA = synth_ident(sha, serial="e" * 64)["key_oracle"]["digest"]        # another oracle
        wr(os.path.join(w3, "steps.jsonl"), "".join(dumps(r) + "\n" for r in (
            {"step": "a", "sha": sha, "key": K, "rc": 0}, {"step": "a", "sha": sha, "key": K, "rc": 124},
            {"step": "b", "sha": sha, "key": K, "rc": 0}, {"step": "c", "sha": sha, "key": K120, "rc": 0},
            {"step": "d", "sha": sha, "key": K, "rc": 0})))
        for s_, k_ in (("a", K), ("b", K), ("c", K120), ("d", KPRD)):
            wr(os.path.join(w3, f"{s_}.step_ok"), dumps({"step": s_, "sha": sha, "key": k_, "rc": 0}))
        st = read_steps(w3, sha)
        stale = {"last_rc_124": step_ok_valid(w3, "a", sha, st, K), "record_other_arch": step_ok_valid(w3, "c", sha, st, K),
                 "step_ok_other_profile": step_ok_valid(w3, "d", sha, st, K), "other_binary_key": step_ok_valid(w3, "b", sha, st, KBIN),
                 "other_oracle_key": step_ok_valid(w3, "b", sha, st, KORA), "other_sha": step_ok_valid(w3, "b", "b" * 40, st, K),
                 "no_key": step_ok_valid(w3, "b", sha, st, None)}
        try:
            read_steps(w3, "b" * 40)
            stale["steps_of_other_sha_read"] = True
        except ValueError:
            pass
        probe("steps_strict_and_step_ok_bound_to_last_rc_and_key", not acc and not any(stale.values())
              and step_ok_valid(w3, "b", sha, st, K) is True and step_ok_valid(w3, "c", sha, st, K120) is True
              and len({K, K120, KPRD, KBIN, KORA}) == 5, {"accepted": acc, "stale_accepted": [k_ for k_, v in stale.items() if v]})
        # 4. check records / .done: ok as int 1, extra key, foreign sha, dup key rejected; control accepted
        w4 = os.path.join(tmp, "s4")
        ns = argparse.Namespace(root=root, work=w4, serial="", step="features", sha=sha, key=K)
        t4 = T(ns)
        t4.check("rows_scope_cap_46_62_strict", True, {})
        ctrl = t4.finish() and done_valid(w4, "features", sha, K) and not done_valid(w4, "features", sha, K120)
        good_c, good_d = open(checks_path(w4, "features")).read(), open(os.path.join(w4, "features.done")).read()
        acc = []
        for k, (ctxt, dtxt) in {"ok_int": (good_c.replace('"ok": true', '"ok": 1'), good_d),
                                "extra_key": (good_c.replace('"ok": true', '"ok": true, "x": 1'), good_d),
                                "done_foreign": (good_c, good_d.replace(sha, "b" * 40)),
                                "done_ok_int": (good_c, good_d.replace('"ok": true', '"ok": 1')),
                                "done_dup": (good_c, good_d.rstrip()[:-1] + ', "ok": true}'),
                                "done_other_key": (good_c, good_d.replace(K, K120)),
                                "done_no_key": (good_c, dumps({k: v for k, v in loads_strict(good_d).items() if k != "key"})),
                                "done_check_renamed": (good_c, good_d.replace("rows_scope_cap_46_62_strict", "rows_scope_cap_22_strict"))}.items():
            wr(checks_path(w4, "features"), ctxt)
            wr(os.path.join(w4, "features.done"), dtxt)
            if done_valid(w4, "features", sha, K):
                acc.append(k)
        t4n = T(argparse.Namespace(root=root, work=os.path.join(tmp, "s4n"), serial="", step="features", sha=sha, key=None))
        t4n.check("rows_scope_cap_46_62_strict", True, {})
        t4n.finish()
        nokey = os.path.exists(os.path.join(tmp, "s4n", "features.done"))
        probe("check_records_and_done_strict_and_keyed", ctrl is True and not acc and not nokey,
              {"accepted": acc, "done_without_key": nokey})
        # 5. prod leak / strict admission judges on synthetic run records
        row = lambda s: {"id": "grid.type", "value": "regular", "status": s}  # noqa: E731
        hdr = {"type": "run", "fp_profile": "strict"}
        adm = {"type": "dispatch", "backend": "cuda", "gpu_admitted": True, "admission": "gpu-validated", "binary": "release",
               "fp_profile": "strict", "error": None, "test_hooks": [], "gate_rows": [row("gpu-validated")] * 12, "reason": "all"}
        leaks = {"backend_fortran": dict(adm, backend="fortran"), "admitted_int1": dict(adm, gpu_admitted=1),
                 "admission_impl": dict(adm, admission="gpu-implemented"), "validation_binary": dict(adm, binary="validation"),
                 "prod_profile": dict(adm, fp_profile="prod"), "row_impl": dict(adm, gate_rows=[row("gpu-validated")] * 11 + [row("gpu-implemented")]),
                 "few_rows": dict(adm, gate_rows=[row("gpu-validated")] * 3), "hook": dict(adm, test_hooks=["seam-x"]),
                 "error": dict(adm, error="x")}
        acc = [k for k, d in leaks.items() if judge_strict_admitted([hdr, d], "cuda")[0]]
        probe("strict_admitted_judge", judge_strict_admitted([hdr, adm], "cuda")[0] is True and not acc
              and not judge_strict_admitted([hdr], "cuda")[0], {"accepted": acc})
        phdr = {"type": "run", "fp_profile": "prod"}
        pref = {"type": "dispatch", "backend": "fortran", "gpu_admitted": False, "admission": "gpu-validated", "binary": "release",
                "fp_profile": "prod", "gate_rows": [row("gpu-implemented")] * 12, "error": None, "test_hooks": [],
                "reason": "12 of 12 reachable feature rows are not gpu-validated (first: grid.type=regular is gpu-implemented)"}
        pleaks = {"prod_cuda": dict(pref, backend="cuda", gpu_admitted=True), "prod_row_validated": dict(pref, gate_rows=[row("gpu-validated")] * 12),
                  "prod_admitted_int0": dict(pref, gpu_admitted=0), "prod_strict_profile": dict(pref, fp_profile="strict"),
                  "prod_slice_reason": dict(pref, reason="m1pos: x"), "prod_no_rows": dict(pref, gate_rows=[]),
                  "prod_hooks": dict(pref, test_hooks=["admit=implemented"]), "prod_error": dict(pref, error="x"),
                  "prod_hooks_missing": {k: v for k, v in pref.items() if k != "test_hooks"},
                  "prod_garbage_row": dict(pref, gate_rows=[row("gpu-implemented")] * 12 + ["garbage"]),
                  "prod_garbage_row_short": dict(pref, gate_rows=[row("gpu-implemented"), "garbage"]),
                  "prod_one_row": dict(pref, gate_rows=[row("gpu-implemented")]),
                  "prod_rows_not_list": dict(pref, gate_rows={"status": "gpu-implemented"})}
        acc = [k for k, d in pleaks.items() if judge_prod_refused([phdr, d], True)[0]]
        hacc = [k for k, rs in {"no_run_header": [pref], "strict_run_header": [hdr, pref], "two_run_headers": [phdr, phdr, pref],
                                "header_profile_missing": [{"type": "run"}, pref]}.items() if judge_prod_refused(rs, True)[0]]
        probe("prod_leak_judge", judge_prod_refused([phdr, pref], True)[0] is True and not acc and not hacc
              and not judge_prod_refused([phdr], True)[0], {"accepted": acc, "header_accepted": hacc})
        ref = {"type": "dispatch", "backend": "fortran", "gpu_admitted": False, "admission": "gpu-validated", "binary": "release",
               "fp_profile": "strict", "error": None, "test_hooks": [], "gate_rows": [row("cpu-only")] + [row("gpu-validated")] * 11,
               "reason": "1 of 12 reachable feature rows are not gpu-validated (first: grid.type=unstructured is cpu-only)"}
        rwhy = "grid.type=unstructured is cpu-only"
        racc = [k for k, d in {"admitted": dict(ref, backend="cuda", gpu_admitted=True), "other_reason": dict(ref, reason="x"),
                               "admitted_int0": dict(ref, gpu_admitted=0), "hooks": dict(ref, test_hooks=["admit=implemented"]),
                               "error": dict(ref, error="x"), "garbage_row": dict(ref, gate_rows=[row("cpu-only"), "garbage"]),
                               "one_row": dict(ref, gate_rows=[row("cpu-only")]), "no_rows": {k: v for k, v in ref.items() if k != "gate_rows"},
                               "prod_profile": dict(ref, fp_profile="prod")}.items()
                if judge_refused([hdr, d], rwhy)[0]]
        rhacc = [k for k, rs in {"no_run_header": [ref], "prod_run_header": [phdr, ref], "two_run_headers": [hdr, hdr, ref]}.items()
                 if judge_refused(rs, rwhy)[0]]
        probe("refused_judge", judge_refused([hdr, ref], rwhy)[0] is True and not racc and not rhacc
              and judge_refused([phdr, dict(ref, fp_profile="prod")], rwhy, "prod")[0] is True,
              {"accepted": racc, "header_accepted": rhacc})
        # 6. m1pos_admit output judge: exact ordered manifests (20 arms, 18 ladds arms, 50 probes), refusal reasons,
        #    prod / unvalidated-arch caps, strict types, parse errors (synthetic outputs built from the manifests)
        sg = synth_admit_recs("strict")
        pg = synth_admit_recs("prod")
        ug = synth_admit_recs("unval_arch")
        jd = {"strict": lambda txt: judge_admit_unit(0, txt, "strict", True, "gpu-validated", False)[0],
              "prod": lambda txt: judge_admit_unit(0, txt, "prod", True, "gpu-implemented", True)[0],
              "unval_arch": lambda txt: judge_admit_unit(0, txt, "strict", False, "gpu-implemented", True)[0]}
        ctrl = {k: jd[k](ser(r)) for k, r in (("strict", sg), ("prod", pg), ("unval_arch", ug))}

        def mut(recs, i, **kw):          # copy with record i updated (kw value None deletes the member)
            r = copy.deepcopy(recs)
            for k_, v in kw.items():
                if v is None:
                    r[i].pop(k_, None)
                else:
                    r[i][k_] = v
            return r

        def sub(recs, i, side, **kw):    # copy with probe record i release / validation verdict updated
            r = copy.deepcopy(recs)
            r[i][side] = dict(r[i][side], **kw)
            return r
        ia = lambda lab: next(i for i, r in enumerate(sg) if r.get("arm") == lab)                       # noqa: E731
        il = lambda n: next(i for i, r in enumerate(sg) if "ladds_arm" in r) + n                          # noqa: E731
        ip = lambda kind, n=0: [i for i, r in enumerate(sg) if kind in r][n]                              # noqa: E731
        ifin = next(i for i, r in enumerate(sg) if "failures" in r)
        iabi = next(i for i, r in enumerate(sg) if "abi_release" in r)
        drop = lambda recs, i: recs[:i] + recs[i + 1:]                                                    # noqa: E731
        swap = lambda recs, i, j: [recs[j] if k_ == i else recs[i] if k_ == j else x for k_, x in enumerate(recs)]  # noqa: E731
        bad_s = {"arm_admitted": mut(sg, ia(ADMIT_ARMS[3][0]), refused=False),
                 "arm_refused_int": mut(sg, ia(ADMIT_ARMS[0][0]), refused=1),
                 "arm_wrong_reason": mut(sg, ia(ADMIT_ARMS[12][0]), reason="unfixtured"),
                 "arm_missing_a1": drop(sg, ia(ADMIT_ARMS[-1][0])), "arm_reordered": swap(sg, ia(ADMIT_ARMS[0][0]), ia(ADMIT_ARMS[1][0])),
                 "arm_relabelled": mut(sg, ia(ADMIT_ARMS[10][0]), arm="A1(a) renamed"),
                 "ladds_admitted": mut(sg, il(7), refused=False), "ladds_missing": drop(sg, il(17)),
                 "refuse_admitted": sub(sg, ip("gate_refuse", 0), "release", admitted=True),
                 "refuse_wrong_reason": sub(sg, ip("gate_refuse", 4), "validation", reason="something else"),
                 "refuse_release_wrong_reason": sub(sg, ip("gate_refuse", 4), "release", reason="something else"),
                 "impl_release_admitted": sub(sg, ip("gate_impl", 2), "release", admitted=True),
                 "impl_validation_refused": sub(sg, ip("gate_impl", 0), "validation", admitted=False),
                 "impl_reason": sub(sg, ip("gate_impl", 6), "release", reason="x"),
                 "impl_missing": drop(sg, ip("gate_impl", 6)), "probe_extra": sg[:ifin] + [sg[ip("gate_impl", 6)]] + sg[ifin:],
                 "promoted_shape_refused": sub(sg, ip("gate_shape", 11), "release", admitted=False),
                 "strict_shape_refused": sub(sg, ip("gate_shape", 2), "release", admitted=False),
                 "strict_implemented_false": sub(sg, ip("gate_shape", 0), "release", implemented=False),
                 "strict_rows_bool": sub(sg, ip("gate_shape", 0), "release", rows=True, validated=True, implemented=False),
                 "strict_rows_float": sub(sg, ip("gate_shape", 0), "release", rows=12.0, validated=12.0),
                 "strict_rows_11": sub(sg, ip("gate_shape", 0), "release", rows=11, validated=11),
                 "strict_validated_short": sub(sg, ip("gate_shape", 0), "release", validated=11, other=1),
                 "strict_release_not_object": mut(sg, ip("gate_shape", 0), release=[]),
                 "final_failures_bool": mut(sg, ifin, failures=False), "final_failures_1": mut(sg, ifin, failures=1),
                 "final_archs_ok_false": mut(sg, ifin, validated_archs_ok=False),
                 "final_cap_implemented": mut(sg, ifin, validated_cap="gpu-implemented"),
                 "final_probes_float": mut(sg, ifin, gate_probes=50.0), "final_probes_34": mut(sg, ifin, gate_probes=34),
                 "final_ladds_float": mut(sg, ifin, ladds_arms=18.0), "final_ladds_bool": mut(sg, ifin, ladds_arms=True),
                 "abi_admitted": mut(sg, iabi, admitted=True), "abi_missing": drop(sg, iabi),
                 "ambiguous": mut(sg, ia(ADMIT_ARMS[0][0]), gate_shape="x")}
        txt_s = {k: ser(v) for k, v in bad_s.items()}
        good_s = ser(sg)
        txt_s.update({"dup_key_line": '{"ok":false,"ok":true}\n' + good_s,
                      "nonfinite_line": '{"arm": "x", "refused": true, "v": 1e309}\n' + good_s,
                      "nan_line": '{"arm": "x", "refused": NaN}\n' + good_s, "malformed_line": "{corrupt\n" + good_s,
                      "trailing_garbage_line": good_s + '{"arm": "a0", "refused": true} x\n',
                      "unknown_record": '{"what": 1}\n' + good_s,
                      "second_final": good_s + dumps(dict(sg[ifin], failures=1)) + "\n"})
        acc = [k for k, txt in txt_s.items() if jd["strict"](txt)]
        unchanged = [k for k, txt in txt_s.items() if txt == good_s]
        pi = lambda kind, n=0: [i for i, r in enumerate(pg) if kind in r][n]                              # noqa: E731
        bad_p = {"prod_shape_admitted_validated": sub(pg, pi("gate_shape", 1), "release", admitted=True, validated=12, implemented=0),
                 "prod_impl_validated_rows": sub(pg, pi("gate_impl", 0), "release", validated=11, implemented=1),
                 "prod_validated_false": sub(pg, pi("gate_shape", 0), "release", validated=False),
                 "prod_implemented_short": sub(pg, pi("gate_shape", 0), "release", implemented=11, other=1),
                 "prod_rows_float": sub(pg, pi("gate_shape", 0), "release", rows=12.0, implemented=12.0)}
        acc += [k for k, r in bad_p.items() if jd["prod"](ser(r))]
        cross = {"strict_output_as_prod": jd["prod"](good_s), "prod_output_as_strict": jd["strict"](ser(pg)),
                 "unval_output_as_strict": jd["strict"](ser(ug)), "strict_output_as_unval": jd["unval_arch"](good_s),
                 "unval_output_judged_archs_ok": judge_admit_unit(0, ser(ug), "strict", True, "gpu-implemented", True)[0],
                 "rc1": judge_admit_unit(1, good_s, "strict")[0]}
        probe("admit_unit_judge_exact_manifests", all(v is True for v in ctrl.values()) and not acc and not unchanged
              and not any(cross.values()) and judge_admit_unit(0, "cuda note: no json here\n" + good_s, "strict")[0] is True,
              {"control": ctrl, "accepted": acc, "unchanged": unchanged, "cross": [k for k, v in cross.items() if v]})
        # 7. capsule judge
        spec = DECKS["ds_nest"]
        cr = {"fp_profile": "prod", "ok": True, "loaded": True, "admitted": True, "reason": "", "terms": SPH, "ladds": 1, "kspher": 1,
              "gate_release": {"admitted": False, "validated": 0}, "gate_validation": {"admitted": True}}
        cbad = {"terms": dict(cr, terms=FULL), "ladds_bool": dict(cr, ladds=True), "m1_refused": dict(cr, admitted=False),
                "prod_rel_admitted": dict(cr, gate_release={"admitted": True, "validated": 0}),
                "prod_validated_rows": dict(cr, gate_release={"admitted": False, "validated": 3}),
                "val_refused": dict(cr, gate_validation={"admitted": False}), "ok_int": dict(cr, ok=1), "profile": dict(cr, fp_profile="strict")}
        acc = [k for k, d in cbad.items() if judge_capsule(d, spec, "prod")[0]]
        probe("capsule_judge", judge_capsule(cr, spec, "prod")[0] is True and not acc, {"accepted": acc})
        # 8. PTX counting: stdout only, rc checked
        cases = {"zero": (0, "", True, 0), "one": (0, "PTX file    1: x.sm_61.ptx\n", False, 1),
                 "two": (0, "ELF file    1: a.sm_61.cubin\nPTX file    1: a\nPTX file    2: b\n", False, 2),
                 "malformed_line": (0, "ELF file 1\n", False, None), "fatal_on_stderr": (0, "", False, None),
                 "rc1": (1, "", False, None),
                 "rc255": (255, "", False, None), "info_on_stdout_not_line_start": (0, "cuobjdump info : No PTX file found\n", True, 0)}
        bad = [k for k, (rc_, so, ok_, n_) in cases.items()
               if count_ptx(rc_, so, "cuobjdump fatal : bad file\n" if k == "fatal_on_stderr" else "") != (ok_, n_)]
        probe("ptx_counter_stdout_rc", not bad, {"bad": bad})
        # 8b. Pass-1 A1: every cubin must be exactly sm_<SWG_CUDA_ARCH> (a stale sm_61 build never passes an sm_120 gate)
        e61 = "ELF file    1: libswg_host.1.sm_61.cubin\nELF file    2: libswg_host.2.sm_61.cubin\n"
        e120 = e61.replace("sm_61", "sm_120")
        acases = {"61_as_61": (0, e61, "", "61", True), "120_as_120": (0, e120, "", "120", True),
                  "61_as_120": (0, e61, "", "120", False), "120_as_61": (0, e120, "", "61", False),
                  "mixed": (0, e61 + "ELF file    3: libswg_host.3.sm_120.cubin\n", "", "61", False),
                  "sm_610_prefix": (0, e61.replace("sm_61.", "sm_610."), "", "61", False),
                  "no_cubin": (0, "", "", "61", False),
                  "host_only_info": (0, "cuobjdump info    : File 'x' does not contain device code\n", "", "61", False),
                  "index_gap": (0, e61.replace("file    2", "file    3"), "", "61", False),
                  "rc1": (1, e61, "", "61", False), "rc_bool": (False, e61, "", "61", False),
                  "fatal_stderr": (0, e61, "cuobjdump fatal : bad file\n", "61", False),
                  "junk_line": (0, e61 + "garbage\n", "", "61", False),
                  "arch_unset": (0, e61, "", None, False), "arch_sm_prefix": (0, e61, "", "sm_61", False)}
        bad = [k for k, (rc_, so, se, ar, ok_) in acases.items() if cubin_archs_ok(rc_, so, se, ar)[0] is not ok_]
        # and through step_ptx itself: a fake cuobjdump serving sm_61 cubins, SWG_CUDA_ARCH=120 -> every artifact RED
        fb, fbuild = os.path.join(tmp, "fakebin"), os.path.join(tmp, "s8b", "build", PRESET)
        wr(os.path.join(fb, "cuobjdump"), "#!/bin/sh\n[ \"$1\" = -lelf ] && printf '%s' \"$FAKE_ELF\"\nexit 0\n")
        os.chmod(os.path.join(fb, "cuobjdump"), 0o755)
        for f_ in ("libswg_host.so", "libswg_host_prod.so", "swg-serve", "swg-serve_prod"):
            wr(os.path.join(fbuild, f_), "x")
        envsave = {k_: os.environ.get(k_) for k_ in ("PATH", "SWG_CUDA_ARCH", "FAKE_ELF")}
        live = {}
        try:
            os.environ["PATH"] = fb + os.pathsep + (envsave["PATH"] or "")
            os.environ["FAKE_ELF"] = e61
            for ar in ("61", "120"):
                os.environ["SWG_CUDA_ARCH"] = ar
                tp = T(argparse.Namespace(root=os.path.join(tmp, "s8b"), work=os.path.join(tmp, "s8b", "work"), serial="-",
                                          step="ptx", sha=sha))
                with contextlib.redirect_stdout(io.StringIO()):   # the inner check lines are expected RED for 120
                    step_ptx(tp)
                live[ar] = [c["ok"] for c in tp.checks]
        finally:
            for k_, v_ in envsave.items():
                if v_ is None:
                    os.environ.pop(k_, None)
                else:
                    os.environ[k_] = v_
        probe("ptx_cubin_arch_exact", not bad and live.get("61") == [True] * 4 and live.get("120") == [False] * 4,
              {"bad": bad, "step_ptx": live})
        # 8c. Pass-1 A1: step_serve never reuses a capsule of an interrupted earlier run (stubs: no GPU, no host binary)
        ws = os.path.join(tmp, "s8c", "work")
        stale = os.path.join(ws, "serve_caps", SERVE_DECKS[0] + ".0001.swgc")
        wr(stale, "STALE")
        seen, saved = [], {k_: globals()[k_] for k_ in ("stage", "run_in", "serve_session")}

        def fake_run_in(t_, exe, rd, env, timeout, gpu=False):
            capf_ = env["SWG_CAPSULE"] + ".0001.swgc"
            stale_seen = os.path.exists(stale) and open(stale).read() == "STALE"
            seen.append((os.path.basename(capf_), stale_seen, os.path.exists(capf_)))
            with open(capf_, "w") as fh:
                fh.write("FRESH")
            return 0, None, ""
        try:
            globals().update(stage=lambda t_, c_, spec_, rd_: os.makedirs(rd_), run_in=fake_run_in,
                             serve_session=lambda *a_, **k_: (1, [], ""))
            ts = T(argparse.Namespace(root=os.path.join(tmp, "s8c"), work=ws, serial="-", step="serve", sha=sha))
            with contextlib.redirect_stdout(io.StringIO()):
                step_serve(ts)
        finally:
            globals().update(saved)
        probe("serve_caps_cleared_at_entry", [s_[0] for s_ in seen] == [c_ + ".0001.swgc" for c_ in SERVE_DECKS]
              and not any(s_[1] or s_[2] for s_ in seen) and not os.path.lexists(os.path.join(ws, "serve_caps")), {"seen": seen})
        # 8d. Pass-1 A1: the gate rebuilds every non-resumed build step from an empty directory (exact paths in $WT)
        gtxt = open(gate_sh).read()
        need = ["step oracle_serial \"$KEY_SRC\" bash -c \"rm -rf -- '$WT/oracle/build/serial' && ",
                "step build_cuda \"$KEY_ORACLE\" bash -c \"rm -rf -- '$WT/build/cuda' && cmake --preset cuda ",
                "step build_cpu \"$KEY_ORACLE\" bash -c \"rm -rf -- '$WT/build/cpu' && cmake --preset cpu ",
                "step build_asan \"$KEY_ORACLE\" bash -c \"rm -rf -- '$WT/build/cpu-asan' && cmake --preset cpu-asan "]
        probe("gate_build_steps_start_empty", all(gtxt.count(n_) == 1 for n_ in need) and "[[ -x oracle/build/serial" not in gtxt,
              {"missing": [n_ for n_ in need if gtxt.count(n_) != 1]})
        # 9. check_features tampering on a copy of this checkout's two files
        cfp = os.path.join(root, "tests", "m1a", "check_features.py")
        ygood, cgood = open(os.path.join(root, "features.yaml")).read(), open(os.path.join(root, "src", "abi", "gate.cpp")).read()
        mgood = open(os.path.join(root, "CMakeLists.txt")).read()
        cfg_archs = cmake_validated_archs(mgood) or ["?"]
        yarch = "  arch: %s\n" % yaml_arch_text(cfg_archs)
        mca = 'set(SWG_VALIDATED_CUDA_ARCHS "%s" CACHE STRING ' % ";".join(cfg_archs)
        # S1: the scorer's pinned list, CMakeLists.txt and features.yaml name the same configured arch list (a promotion
        # commit that flips only some of them is RED here, in the selftest step, before any build)
        def archs_consistent(want, y, m):
            ca_ = cmake_validated_archs(m)
            return (ca_ is not None and ca_ == want and y.count("  arch: %s\n" % yaml_arch_text(ca_)) == 1
                    and UNVALIDATED_PROBE_ARCH not in ca_)
        mis = [k for k, (w_, y_, m_) in {"want_differs": (FEATURES_ARCHS_WANT + [UNVALIDATED_PROBE_ARCH], ygood, mgood),
                                        "yaml_differs": (FEATURES_ARCHS_WANT, ygood.replace(yarch, "  arch: sm_%s\n" % UNVALIDATED_PROBE_ARCH), mgood),
                                        "cmake_differs": (FEATURES_ARCHS_WANT, ygood, mgood.replace(mca, 'set(SWG_VALIDATED_CUDA_ARCHS "%s" CACHE STRING ' % UNVALIDATED_PROBE_ARCH))}.items()
               if archs_consistent(w_, y_, m_)]
        probe("archs_want_is_configured", archs_consistent(FEATURES_ARCHS_WANT, ygood, mgood) and not mis,
              {"cmake": cfg_archs, "want": FEATURES_ARCHS_WANT, "yaml_line": yarch.strip(), "accepted_mismatch": mis})
        tampers = {"prod_cap_inverted": (ygood, cgood.replace("kValidatedCap = FeatureStatus::GpuImplemented;  // prod",
                                                              "kValidatedCap = FeatureStatus::GpuValidated;  // prod")),
                   "row_status_bypass": (ygood, cgood.replace("return r.status == FeatureStatus::GpuValidated ? kValidatedCap : r.status;",
                                                              "return r.status;")),
                   "second_prod_conditional": (ygood, cgood.replace("namespace {\n", "namespace {\n#ifdef SWG_FP_PROFILE_PROD\n#endif\n", 1)),
                   "yaml_row_flipped": (ygood.replace("value: PROPSC=2, status: gpu-validated", "value: PROPSC=2, status: gpu-implemented"), cgood),
                   "scope_removed": (ygood.replace("validated_scope:\n  fp_profile: strict\n", "validated_scopeX:\n  fp_profile: strict\n"), cgood),
                   "scope_prod": (ygood.replace("  fp_profile: strict\n", "  fp_profile: prod\n"), cgood),
                   "scope_dup_key": (ygood.replace("  fp_profile: strict\n", "  fp_profile: strict\n  fp_profile: strict\n"), cgood),
                   "krows_macro_row": (ygood, cgood.replace('    {"grid.type", "regular", FeatureStatus::GpuValidated},\n',
                                                            '    {"grid.type", "regular", FeatureStatus::GpuValidated},\n'
                                                            '    {FOO, BAR, FeatureStatus::GpuValidated},\n', 1)),
                   "krows_two_rows_one_line": (ygood, cgood.replace('    {"grid.oned", "0", FeatureStatus::GpuValidated},\n',
                                                                    '    {"grid.oned", "0", FeatureStatus::GpuValidated}, {"x", "y", FeatureStatus::CpuOnly},\n', 1)),
                   "krows_unknown_status": (ygood, cgood.replace('{"grid.oned", "0", FeatureStatus::GpuValidated}',
                                                                 '{"grid.oned", "0", FeatureStatus::Bogus}', 1)),
                   "scope_arch_removed": (ygood.replace(yarch, ""), cgood),
                   "scope_arch_empty": (ygood.replace(yarch, "  arch:\n"), cgood)}
        # S1: the cmake/yaml arch mutants are derived from the CONFIGURED list (+ an unvalidated arch), never a fixed
        # ["61", "120"] that a promotion commit would turn into a forever-red selftest
        ux = UNVALIDATED_PROBE_ARCH
        ctampers = {"cmake_default_unvalidated": (ygood, mgood.replace(mca, 'set(SWG_VALIDATED_CUDA_ARCHS "%s" CACHE STRING ' % ux)),
                    "cmake_extra_arch_yaml_base": (ygood, mgood.replace(mca, 'set(SWG_VALIDATED_CUDA_ARCHS "%s" CACHE STRING ' % ";".join(cfg_archs + [ux]))),
                    "yaml_extra_arch_cmake_base": (ygood.replace(yarch, "  arch: %s\n" % yaml_arch_text(cfg_archs + [ux])), mgood)}

        def cf(y, c, m=None):
            d = os.path.join(tmp, "cf")
            if os.path.isdir(d):
                shutil.rmtree(d)
            wr(os.path.join(d, "features.yaml"), y)
            wr(os.path.join(d, "src", "abi", "gate.cpp"), c)
            if m is not None:
                wr(os.path.join(d, "CMakeLists.txt"), m)
            return sh([sys.executable, "-I", cfp, d], timeout=60)[0]
        unchanged = [k for k, (y, c) in tampers.items() if y == ygood and c == cgood]
        unchanged += [k for k, (y, m) in ctampers.items() if y == ygood and m == mgood]
        acc = [k for k, (y, c) in tampers.items() if cf(y, c) == 0]
        acc += [k for k, (y, m) in ctampers.items() if cf(y, cgood, m) == 0]
        probe("check_features_tampering", cf(ygood, cgood) == 0 and cf(ygood, cgood, mgood) == 0 and not acc and not unchanged,
              {"accepted": acc, "unchanged": unchanged})
        # 10. scorer: census (a missing deck check and an extra check both fail), identity (ident.json consistent, clean
        #     head, live state == ident.json, every step record bound to the key of its phase)
        w10, o10 = os.path.join(tmp, "s10", "work"), os.path.join(tmp, "s10", "out")
        os.makedirs(o10)
        wr(os.path.join(w10, "ident.json"), dumps(idt))
        wr(os.path.join(w10, "steps.jsonl"), dumps({"step": "selftest", "sha": sha, "key": idt["key_src"]["digest"], "rc": 0}) + "\n")
        wr(os.path.join(w10, "selftest.step_ok"), dumps({"step": "selftest", "sha": sha, "key": idt["key_src"]["digest"], "rc": 0}))
        t10 = T(argparse.Namespace(root=root, work=w10, serial="", step="features", sha=sha, key=K))
        t10.check("rows_scope_cap_46_62_strict", True, {})
        t10.check("bogus_extra", True, {})
        t10.finish()
        nos = os.path.join(tmp, "noserial")
        g = score(root, w10, o10, sha, "0", nos, live=lambda: idt, quiet=True)
        cen = g["checks"]["census.ap_exact"]["ev"]
        probe("census_exact_missing_and_extra_fail", g["pass"] is False and "features.bogus_extra" in cen["extra"]
              and "deck_refrac.strict_cuda.record" in cen["missing"] and "deck_tnf_martianez_h09.strict_cuda.emax_counters" in cen["missing"]
              and g["checks"]["census.ap_exact"]["ok"] is False, cen["extra"])
        gc = g["checks"]
        ident_ok = (gc["identity.ident_json_consistent"]["ok"] is True and gc["identity.clean_head_bound"]["ok"] is True
                    and gc["identity.live_state_matches"]["ok"] is True and gc["step.selftest"]["ok"] is True
                    and gc["step.oracle_serial"]["ok"] is False and g["identity"]["key_bin"] == K)
        ibad = {}
        ibad["live_other_arch"] = score(root, w10, o10, sha, "0", nos, live=lambda: synth_ident(sha, cuda_arch="120"),
                                        quiet=True)["checks"]["identity.live_state_matches"]["ok"]
        ibad["live_rebuilt_binary"] = score(root, w10, o10, sha, "0", nos, live=lambda: synth_ident(sha, binary="d" * 64),
                                            quiet=True)["checks"]["identity.live_state_matches"]["ok"]
        ibad["no_live"] = score(root, w10, o10, sha, "0", nos, quiet=True)["checks"]["identity.live_state_matches"]["ok"]
        ibad["live_raises"] = score(root, w10, o10, sha, "0", nos, live=lambda: 1 / 0, quiet=True)["checks"]["identity.live_state_matches"]["ok"]
        wr(os.path.join(w10, "ident.json"), dumps(synth_ident(sha, git_dirty=True)))
        ibad["ident_dirty"] = score(root, w10, o10, sha, "0", nos, live=lambda: synth_ident(sha, git_dirty=True),
                                    quiet=True)["checks"]["identity.clean_head_bound"]["ok"]
        wr(os.path.join(w10, "ident.json"), dumps(synth_ident("b" * 40)))
        ibad["ident_other_head"] = score(root, w10, o10, sha, "0", nos, live=lambda: synth_ident("b" * 40),
                                         quiet=True)["checks"]["identity.clean_head_bound"]["ok"]
        wr(os.path.join(w10, "ident.json"), dumps(ibroken))
        ibad["ident_inconsistent"] = score(root, w10, o10, sha, "0", nos, live=lambda: ibroken,
                                           quiet=True)["checks"]["identity.ident_json_consistent"]["ok"]
        wr(os.path.join(w10, "ident.json"), dumps(synth_ident(sha, profiles="prod")))   # records of the strict build, ident of prod
        g2 = score(root, w10, o10, sha, "0", nos, live=lambda: synth_ident(sha, profiles="prod"), quiet=True)
        ibad["stale_step_record_other_profile"] = g2["checks"]["step.selftest"]["ok"]
        wr(os.path.join(w10, "ident.json"), dumps(idt))
        probe("scorer_identity_bound", ident_ok and not any(ibad.values()),
              {"control": ident_ok, "accepted": [k for k, v in ibad.items() if v]})
        def cs_log(names, total=None, status="Passed", summary=None):
            n = len(names) if total is None else total
            body = "".join(f"{i + 1:>2}/{n} Test {'#' + str(i + 1):>3}: {nm} {'.' * max(3, 40 - len(nm))}   {status}    0.01 sec\n"
                           for i, nm in enumerate(names))
            summ = f"100% tests passed out of {n}" if summary is None else summary
            return f"Test project /x\n{body}\n{summ}\n\nTotal Test time (real) =   1.00 sec\n"
        cpu_n, cuda_n = list(CTEST_REQUIRED["ctest_cpu"]), list(CTEST_REQUIRED["ctest_cuda"])
        nc, nu = len(cpu_n), len(cuda_n)
        cs_good = {"cpu_49": ("ctest_cpu", cs_log(cpu_n)), "cuda_50": ("ctest_cuda", cs_log(cuda_n)),
                   "cpu_shuffled": ("ctest_cpu", cs_log(cpu_n[::-1])),
                   "cuda_zero_failed_form": ("ctest_cuda", cs_log(cuda_n, summary=f"100% tests passed, 0 tests failed out of {nu}"))}
        cs_rej = {"old_20": ("ctest_cpu", cs_log(cpu_n[:20])), "stale_26": ("ctest_cpu", cs_log(cpu_n[:26])),
                  "stale_27": ("ctest_cuda", cs_log(cuda_n[:27])),
                  "stale_47": ("ctest_cpu", cs_log(cpu_n[:47])),
                  "cpu_grown_unregistered": ("ctest_cpu", cs_log(cpu_n + ["new_test"])),
                  "cuda_grown_unregistered": ("ctest_cuda", cs_log(cuda_n + ["new_test"])),
                  "renamed": ("ctest_cpu", cs_log(cpu_n[:-1] + [cpu_n[-1] + "_x"])),
                  "cuda_log_as_cpu_ok_but_cpu_as_cuda": ("ctest_cuda", cs_log(cpu_n)),
                  "missing_speed_a1": ("ctest_cuda", cs_log([n for n in cuda_n if n != "m1pos_speed_a1"] + ["other"])),
                  "missing_unval_arch": ("ctest_cpu", cs_log([n for n in cpu_n if n != "m1pos_admit_unval_arch"] + ["x"])),
                  "missing_nodiscard": ("ctest_cuda", cs_log([n for n in cuda_n if n != "m1pos_materialize_nodiscard"] + ["x"])),
                  "missing_tsession_prod": ("ctest_cpu", cs_log([n for n in cpu_n if n != "tsession_release_no_env_swgcore_prod"] + ["x"])),
                  "missing_tsession": ("ctest_cuda", cs_log([n for n in cuda_n if n != "tsession_release_no_env_swgcore"] + ["x"])),
                  "missing_s2_session": ("ctest_cuda", cs_log([n for n in cuda_n if n != "s2_session"] + ["x"])),
                  "missing_s2_session_release": ("ctest_cpu", cs_log([n for n in cpu_n if n != "s2_session_release"] + ["x"])),
                  "missing_unstruct_session": ("ctest_cuda", cs_log([n for n in cuda_n if n != "unstruct_session"] + ["x"])),
                  "missing_unstruct_session_release": ("ctest_cpu", cs_log([n for n in cpu_n if n != "unstruct_session_release"] + ["x"])),
                  "duplicate_name": ("ctest_cpu", cs_log(cpu_n[:-1] + [cpu_n[0]])),
                  "summary_only": ("ctest_cpu", f"100% tests passed out of {nc}\n"),
                  "fewer_results_than_total": ("ctest_cpu", cs_log(cpu_n, total=nc + 1, summary=f"100% tests passed out of {nc + 1}")),
                  "fail": ("ctest_cpu", cs_log(cpu_n, summary=f"97% tests passed, 1 tests failed out of {nc}")),
                  "none": ("ctest_cpu", ""),
                  "failed_marker": ("ctest_cpu", cs_log(cpu_n) + "The following tests FAILED:\n  1 - bad\n"),
                  "failed_word": ("ctest_cpu", cs_log(cpu_n, status="***Failed")),
                  "not_run": ("ctest_cpu", cs_log(cpu_n, status="***Not Run")),
                  "two_summaries": ("ctest_cpu", cs_log(cpu_n) + f"100% tests passed out of {nc}\n"),
                  "unanchored": ("ctest_cpu", cs_log(cpu_n, summary=f"junk 100% tests passed out of {nc}")),
                  "pct_99": ("ctest_cpu", cs_log(cpu_n, summary=f"99% tests passed, 0 tests failed out of {nc}")),
                  "unknown_step": ("ctest_hip", cs_log(cuda_n))}
        cs_bad = [k for k, (st, txt) in cs_rej.items() if ctest_summary(txt, st)[0] is not False]
        cs_nok = [k for k, (st, txt) in cs_good.items() if ctest_summary(txt, st)[0] is not True]
        probe("ctest_inventory_exact_names", not cs_bad and not cs_nok and (nc, nu) == (49, 50),
              {"accepted": cs_bad, "rejected_good": cs_nok})
        # 11. audit_release.json: ok true AND failures == [] (A3)
        aacc = []
        for k, txt in {"failures_nonempty": dumps({"ok": True, "failures": ["fake"]}), "failures_missing": dumps({"ok": True}),
                       "failures_str": dumps({"ok": True, "failures": ""}), "ok_int": dumps({"ok": 1, "failures": []}),
                       "ok_false": dumps({"ok": False, "failures": []})}.items():
            wr(os.path.join(w10, "audit_release.json"), txt)
            if score(root, w10, o10, sha, "0", nos, live=lambda: idt, quiet=True)["checks"]["audit_release.ok_zero_ptx_spills_mutants"]["ok"]:
                aacc.append(k)
        wr(os.path.join(w10, "audit_release.json"), dumps({"ok": True, "failures": []}))
        actrl = score(root, w10, o10, sha, "0", nos, live=lambda: idt, quiet=True)["checks"]["audit_release.ok_zero_ptx_spills_mutants"]["ok"]
        probe("audit_release_ok_and_no_failures", actrl is True and not aacc, {"accepted": aacc})
        # 12. kv_file: empty key, duplicate key, missing separator rejected; control parsed
        kacc = []
        for k, txt in {"empty_key": "exe_sha256: abc\n: val\n", "dup": "a: 1\na: 2\n", "no_sep": "a 1\n", "ctrl": "a: 1\x01\n"}.items():
            wr(os.path.join(tmp, "kv.txt"), txt)
            try:
                kv_file(os.path.join(tmp, "kv.txt"))
                kacc.append(k)
            except ValueError:
                pass
        wr(os.path.join(tmp, "kv.txt"), "# c\nexe_sha256: abc\n")
        probe("kv_file_strict", not kacc and kv_file(os.path.join(tmp, "kv.txt")) == {"exe_sha256": "abc"}, {"accepted": kacc})
        # 13. step_features: 46 + 62 rows, three exact profiles incl. strict_unvalidated_arch, real ints, 108 == 108 rows,
        #     validated arch list exactly FEATURES_ARCHS_WANT (the configured list), cmake_checked is True
        fgood = {"status_counts": {"gpu-validated": 46, "gpu-implemented": 62}, "cmake_checked": True, "yaml_rows": 108,
                 "code_rows": 108, "validated_cuda_archs": list(FEATURES_ARCHS_WANT),
                 "effective_status_counts": {"strict": {"gpu-validated": 46, "gpu-implemented": 62}, "prod": {"gpu-implemented": 108},
                                             "strict_unvalidated_arch": {"gpu-implemented": 108}}}

        def eff(**kw):
            e = dict(fgood["effective_status_counts"])
            for k, v in kw.items():
                if v is None:
                    e.pop(k)
                else:
                    e[k] = v
            return dict(fgood, effective_status_counts=e)
        facc = [k for k, d in {"float": dict(fgood, status_counts={"gpu-validated": 46.0, "gpu-implemented": 62}),
                               "stale_22": dict(fgood, status_counts={"gpu-validated": 22}),
                               "stale_37": dict(fgood, status_counts={"gpu-validated": 37, "gpu-implemented": 71}),
                               "stale_43": dict(fgood, status_counts={"gpu-validated": 43, "gpu-implemented": 65}),
                               "eff_stale_22": eff(strict={"gpu-validated": 22}, prod={"gpu-implemented": 22},
                                                   strict_unvalidated_arch={"gpu-implemented": 22}),
                               "eff_float": eff(strict={"gpu-validated": 46.0, "gpu-implemented": 62}),
                               "eff_prod_float": eff(prod={"gpu-implemented": 108.0}),
                               "eff_prod_leak": eff(prod={"gpu-validated": 46, "gpu-implemented": 62}),
                               "bool": dict(fgood, status_counts={"gpu-validated": True, "gpu-implemented": 62}),
                               "45": dict(fgood, status_counts={"gpu-validated": 45, "gpu-implemented": 63}),
                               "eff_missing": {k: v for k, v in fgood.items() if k != "effective_status_counts"},
                               "unval_arch_missing": eff(strict_unvalidated_arch=None),
                               "unval_arch_validated": eff(strict_unvalidated_arch={"gpu-validated": 46, "gpu-implemented": 62}),
                               "unval_arch_107": eff(strict_unvalidated_arch={"gpu-implemented": 107}),
                               "unval_arch_float": eff(strict_unvalidated_arch={"gpu-implemented": 108.0}),
                               "unval_arch_bool": eff(strict_unvalidated_arch={"gpu-implemented": True}),
                               "unval_arch_extra_status": eff(strict_unvalidated_arch={"gpu-implemented": 108, "cpu-only": 0}),
                               "unval_arch_list": eff(strict_unvalidated_arch=[108]),
                               "extra_profile": eff(hip={"gpu-implemented": 108}),
                               "prod_missing": eff(prod=None),
                               "rows_differ": dict(fgood, yaml_rows=109), "rows_float": dict(fgood, yaml_rows=108.0, code_rows=108.0),
                               "rows_missing": {k: v for k, v in fgood.items() if k != "code_rows"},
                               "archs_plus_unvalidated": dict(fgood, validated_cuda_archs=FEATURES_ARCHS_WANT + [UNVALIDATED_PROBE_ARCH]),
                               "archs_unvalidated_only": dict(fgood, validated_cuda_archs=[UNVALIDATED_PROBE_ARCH]),
                               "archs_str": dict(fgood, validated_cuda_archs=";".join(FEATURES_ARCHS_WANT)),
                               "archs_reversed_or_short": dict(fgood, validated_cuda_archs=(FEATURES_ARCHS_WANT[::-1] if len(FEATURES_ARCHS_WANT) > 1
                                                                                            else FEATURES_ARCHS_WANT + FEATURES_ARCHS_WANT)),
                               "archs_missing": {k: v for k, v in fgood.items() if k != "validated_cuda_archs"},
                               "cmake_checked_false": dict(fgood, cmake_checked=False),
                               "cmake_checked_int": dict(fgood, cmake_checked=1),
                               "cmake_checked_str": dict(fgood, cmake_checked="true"),
                               "cmake_checked_missing": {k: v for k, v in fgood.items() if k != "cmake_checked"}}.items()
                if features_counts_ok(d)]
        probe("features_counts_strict_int", features_counts_ok(fgood) is True and not facc, {"accepted": facc})
        # 13b. S1 (Review #5): a simulated sm_120 promotion tree (features.yaml arch, CMakeLists.txt default and the scorer
        #      pin all flipped to the configured list + "120") is GREEN through the real check_features.py (rows, scope, cap,
        #      cmake == yaml), its parameterised --selftest (20 probes), the identity parser and features_counts_ok; while
        #      a half-flipped tree (cmake only) stays RED and this checkout itself is unchanged.
        promo = cfg_archs if "120" in cfg_archs else cfg_archs + ["120"]
        pdir = os.path.join(tmp, "promo")
        yp = ygood.replace(yarch, "  arch: %s\n" % yaml_arch_text(promo))
        mp = mgood.replace(mca, 'set(SWG_VALIDATED_CUDA_ARCHS "%s" CACHE STRING ' % ";".join(promo))
        for rel, txt in (("features.yaml", yp), (os.path.join("src", "abi", "gate.cpp"), cgood), ("CMakeLists.txt", mp)):
            wr(os.path.join(pdir, rel), txt)
        prc, pout = sh([sys.executable, "-I", cfp, pdir], timeout=120)
        try:
            pd = loads_strict(pout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            pd = {}
        src_rc, src_out = sh([sys.executable, "-I", cfp, "--selftest", pdir], timeout=600)
        try:
            ps = loads_strict(src_out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            ps = {}
        # half-flipped: features.yaml keeps the configured list, CMakeLists.txt holds the OTHER state (promoted <-> unpromoted)
        other = [a_ for a_ in cfg_archs if a_ != "120"] if "120" in cfg_archs else promo
        mh = mgood.replace(mca, 'set(SWG_VALIDATED_CUDA_ARCHS "%s" CACHE STRING ' % ";".join(other or ["61"]))
        hdir = os.path.join(tmp, "promo_half")
        for rel, txt in (("features.yaml", ygood), (os.path.join("src", "abi", "gate.cpp"), cgood), ("CMakeLists.txt", mh)):
            wr(os.path.join(hdir, rel), txt)
        hrc = sh([sys.executable, "-I", cfp, hdir], timeout=120)[0]
        hsrc = sh([sys.executable, "-I", cfp, "--selftest", hdir], timeout=120)[0]
        pok = (prc == 0 and isinstance(pd, dict) and pd.get("ok") is True and pd.get("validated_cuda_archs") == promo
               and features_counts_ok(pd, archs_want=promo) is True and features_counts_ok(pd) is (promo == FEATURES_ARCHS_WANT)
               and src_rc == 0 and isinstance(ps, dict) and ps.get("selftest") is True and ps.get("probes") == 20
               and ps.get("configured_archs") == promo and cmake_validated_archs(mp) == promo
               and mh != mgood and hrc != 0 and hsrc != 0 and len(promo) >= 2 and "120" in promo)
        probe("s1_simulated_sm120_promotion_green", pok,
              {"promo": promo, "check_rc": prc, "archs": pd.get("validated_cuda_archs") if isinstance(pd, dict) else None,
               "selftest_rc": src_rc, "selftest": ps if not pok else None, "half_flipped_rc": [hrc, hsrc]})
        # 14. oracle: pinned (sha == pin, no attestation) or a strict reviewed cross-host attestation (E35), never a repin
        ro = os.path.join(tmp, "oroot")
        pin_txt = open(os.path.join(root, "cmake", "oracle_pin.txt")).read()
        wr(os.path.join(ro, "cmake", "oracle_pin.txt"), pin_txt)
        pin = kv_file(os.path.join(ro, "cmake", "oracle_pin.txt"))
        exe = os.path.join(tmp, "serial_exe")
        wr(exe, "a cross-host serial build (synthetic)\n")
        xs = sha256(exe)
        att = {"kind": "swan_gpu_oracle_attestation", "version": 1, "exe_sha256": xs, "pinned_exe_sha256": pin["exe_sha256"],
               "tarball_sha256": pin["tarball_sha256"], "flags": pin["flags"], "compiler": "GNU Fortran 14.3.0",
               "patches_sha256": "7" * 64, "host": "other-host", "outputs_identical": True,
               "review": "independent cross-family review (synthetic)", "decision": "L0999"}
        af = os.path.join(tmp, "attest.json")
        wr(af, dumps(att))
        o_ctrl = oracle_status(ro, exe, af)[0] is True and oracle_status(ro, exe, None)[0] is False
        abad = {"exe_mismatch": dict(att, exe_sha256="1" * 64), "exe_is_pin": dict(att, exe_sha256=pin["exe_sha256"]),
                "repinned_pin": dict(att, pinned_exe_sha256=xs), "tarball": dict(att, tarball_sha256="2" * 64),
                "flags": dict(att, flags="-O3"), "outputs_not_identical": dict(att, outputs_identical=False),
                "outputs_int1": dict(att, outputs_identical=1), "no_review": dict(att, review=" "),
                "decision_free_text": dict(att, decision="trust me"), "version_bool": dict(att, version=True),
                "version_2": dict(att, version=2), "kind": dict(att, kind="x"), "patches_zero": dict(att, patches_sha256="0" * 64),
                "extra_key": dict(att, repin=True), "missing_key": {k: v for k, v in att.items() if k != "host"},
                "host_int": dict(att, host=5)}
        oacc = []
        for k, d in abad.items():
            wr(af, dumps(d))
            if oracle_status(ro, exe, af)[0]:
                oacc.append(k)
        for k, txt in {"dup_key": dumps(att)[:-1] + ', "version": 1}', "nan": dumps(att)[:-1] + ', "x": NaN}'}.items():
            wr(af, txt)
            if oracle_status(ro, exe, af)[0]:
                oacc.append(k)
        wr(os.path.join(ro, "cmake", "oracle_pin.txt"), pin_txt.replace(pin["exe_sha256"], xs))   # a local repin of the pin file
        repin_pinned = oracle_status(ro, exe, None)[0]          # passes the pinned mode by construction ...
        wr(af, dumps(att))
        repin_attested = oracle_status(ro, exe, af)[0]          # ... but the attestation no longer matches the pin
        probe("oracle_attestation_strict", o_ctrl and not oacc and repin_pinned is True and repin_attested is False
              and synth_ident(sha)["key_oracle"]["digest"] != synth_ident(sha, attest="9" * 64)["key_oracle"]["digest"],
              {"control": o_ctrl, "accepted": oacc})
        # 15. ident.json consistency: digest == fields, phase chain, exact phase set
        ib = {"digest_mismatch": ibroken, "missing_phase": {k: idt[k] for k in PHASES[:2]},
              "chain_broken": dict(idt, key_bin={"fields": dict(idt["key_bin"]["fields"], key_oracle="0" * 64),
                                                 "digest": _digest(dict(idt["key_bin"]["fields"], key_oracle="0" * 64))}),
              "phase_label_swapped": dict(idt, key_src={"fields": dict(idt["key_src"]["fields"], phase="key_bin"),
                                                         "digest": _digest(dict(idt["key_src"]["fields"], phase="key_bin"))}),
              "extra_phase": dict(idt, key_x=idt["key_src"]), "not_object": [idt]}
        iacc = [k for k, d in ib.items() if ident_consistent(d)]
        probe("ident_consistency", ident_consistent(idt) is True and not iacc, {"accepted": iacc})
        # 16. hotfix judges: m1pos_unit 10e/10f, m1a_admit KSCIP1 / SWPSEL / sector, EMAX counters (m1pos + coastal)
        blob = b"".join(H.M1POS_UNIT_STRINGS)
        uo = '{"b8_arena":"cpu","B":1}\n{"ok":true,"fp_profile":"strict","failures":0,"qtl2_diffs":0}\n'
        ubad = {"rc1": (1, uo, "strict", blob), "failures_1": (0, uo.replace('"failures":0', '"failures":1'), "strict", blob),
                "failures_bool": (0, uo.replace('"failures":0', '"failures":false'), "strict", blob),
                "profile": (0, uo, "prod", blob), "fail_line": (0, "FAIL: 10e EMAX -0.0f counted\n" + uo, "strict", blob),
                "no_final": (0, '{"b8_arena":"cpu"}\n', "strict", blob), "two_finals": (0, uo + uo, "strict", blob),
                "final_not_last": (0, uo + '{"b8_arena":"cpu"}\n', "strict", blob),
                "10e_check_deleted": (0, uo, "strict", blob.replace(H.M1POS_UNIT_STRINGS[0], b"")),
                "10f_check_deleted": (0, uo, "strict", blob.replace(H.M1POS_UNIT_STRINGS[5], b""))}
        uacc = [k for k, a_ in ubad.items() if H.judge_m1pos_unit(*a_)[0]]
        mwhy = dict(zip(H.M1A_ADMIT_REQUIRED, ("kscip_shallow=2", "kscip_tie=2", "refused: an arm without a fixture is reached",
                                              "refused: an arm without a fixture is reached")))
        mchk = {n: {"pass": True, "why": mwhy[n]} for n in H.M1A_ADMIT_REQUIRED}
        mdoc = {"ok": True, "backend": "cuda", "checks": dict(mchk, **{"other.check": {"pass": True, "why": ""}})}
        m_ctrl = H.judge_m1a_admit(0, mdoc, "cuda")
        mbad = {"backend": (0, mdoc, "cpu"), "rc": (1, mdoc, "cuda"), "ok_false": (0, dict(mdoc, ok=False), "cuda"),
                "missing_kscip": (0, dict(mdoc, checks={k: v for k, v in mdoc["checks"].items() if k != H.M1A_ADMIT_REQUIRED[1]}), "cuda"),
                "kscip_failed": (0, dict(mdoc, checks=dict(mdoc["checks"], **{H.M1A_ADMIT_REQUIRED[0]: {"pass": False, "why": "kscip_shallow=2"}})), "cuda"),
                "kscip_tie_zero": (0, dict(mdoc, checks=dict(mdoc["checks"], **{H.M1A_ADMIT_REQUIRED[1]: {"pass": True, "why": "kscip_tie=0"}})), "cuda"),
                "swpsel_admitted": (0, dict(mdoc, checks=dict(mdoc["checks"], **{H.M1A_ADMIT_REQUIRED[2]: {"pass": True, "why": "TABLES BUILT"}})), "cuda"),
                "other_check_failed": (0, dict(mdoc, checks=dict(mdoc["checks"], **{"other.check": {"pass": False, "why": ""}})), "cuda"),
                "pass_int1": (0, dict(mdoc, checks=dict(mdoc["checks"], **{H.M1A_ADMIT_REQUIRED[3]: {"pass": 1, "why": "refused: an arm without a fixture is reached"}})), "cuda")}
        macc = [k for k, a_ in mbad.items() if H.judge_m1a_admit(*a_)[0]]
        disp = lambda sl, c: {"type": "dispatch", "solve": {"slice": sl, "counters": c} if sl == "m1pos" else      # noqa: E731
                              {"slice": sl, "coastal": {"counters": c}}}
        cm = {"emax_negzero": 2, "emax_clamp": 0, "emax_rescale": 1267}
        cc = {"emax_clamp": 0, "emax_rescale": 4}
        c_ctrl = (H.judge_counters([disp("m1pos", cm)], 1)[0] is True and H.judge_counters([disp("coastal", cc)])[0] is True
                  and H.judge_counters([disp("m1pos", cm), disp("coastal", cc)], 2)[2]["emax_negzero"] == 2)
        cbad2 = {"clamp": ([disp("m1pos", dict(cm, emax_clamp=1))], None), "negzero_short": ([disp("m1pos", dict(cm, emax_negzero=0))], 1),
                 "coastal_negzero_needed": ([disp("coastal", cc)], 1), "coastal_clamp": ([disp("coastal", dict(cc, emax_clamp=3))], None),
                 "bool_counter": ([disp("m1pos", dict(cm, emax_clamp=False))], None), "float_counter": ([disp("m1pos", dict(cm, emax_negzero=2.0))], 1),
                 "negative": ([disp("m1pos", dict(cm, emax_rescale=-1))], None), "transport_slice": ([{"type": "dispatch", "solve": {"slice": "transport"}}], None),
                 "no_dispatch": ([{"type": "run"}], None), "counters_list": ([disp("m1pos", [0, 0])], None),
                 "missing_negzero": ([disp("m1pos", {"emax_clamp": 0, "emax_rescale": 1})], None)}
        cacc = [k for k, (r_, m_) in cbad2.items() if H.judge_counters(r_, m_)[0]]
        probe("hotfix_judges", H.judge_m1pos_unit(0, uo, "strict", blob)[0] is True and not uacc and m_ctrl[0] is True
              and not macc and c_ctrl and not cacc,
              {"unit_accepted": uacc, "m1a_control": m_ctrl, "m1a_accepted": macc, "counters_accepted": cacc})
        # 17. capsule reader + KSCIP1 tie witness on a synthetic capsule (strict format, crc, extents) and float32 math
        cap = os.path.join(tmp, "k.swgc")
        H.write_capsule_selftest(cap)
        wit = H.kscip_witness(cap)
        kbad = H.capsule_tamper_selftest(cap, os.path.join(tmp, "k_bad.swgc"))
        probe("capsule_reader_and_kscip_witness", isinstance(wit, dict) and wit.get("tie_points") == 1 and wit.get("tie_bins") == 1
              and not kbad and H.kscip_arms_selftest() is True, {"witness": wit, "accepted": kbad})
    nf = sum(1 for _, ok in res if not ok)
    print(json.dumps({"selftest": nf == 0, "probes": len(res), "failed": nf}))
    return nf


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--work")
    ap.add_argument("--out")
    ap.add_argument("--serial", default="")
    ap.add_argument("--sha")
    ap.add_argument("--key")
    ap.add_argument("--label", default=LANE)
    ap.add_argument("--dirty")
    ap.add_argument("--step")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--verify-gate")
    ap.add_argument("--step-ok-valid")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ident", choices=PHASES)
    ap.add_argument("--ident-file")
    ap.add_argument("--oracle-attest")
    ap.add_argument("--live-ident", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return 1 if selftest() else 0
    if a.verify_gate:
        ok, why = verify_gate(a.verify_gate, a.sha, a.ident_file)
        print(f"[{LANE}] verify-gate: {why}")
        return 0 if ok else 1
    if a.ident:
        root, work = os.path.realpath(a.root), os.path.realpath(a.work)
        os.makedirs(work, exist_ok=True)
        print(ident_write(root, work, a.serial, a.oracle_attest, a.ident))
        return 0
    if a.step_ok_valid:
        try:
            st = read_steps(a.work, a.sha)
        except (OSError, ValueError):
            return 1
        return 0 if step_ok_valid(a.work, a.step_ok_valid, a.sha, st, a.key) else 1
    if a.score:
        root, work = os.path.realpath(a.root), os.path.realpath(a.work)
        live = (lambda: compute_ident(root, work, a.serial, a.oracle_attest)) if a.live_ident else None
        score(root, work, os.path.realpath(a.out), a.sha, a.dirty, a.serial, attest=a.oracle_attest, live=live)
        return 0  # the verdict is gate.json, re-verified by --verify-gate
    t = T(a)
    if a.step.startswith("deck_") and a.step[5:] in DECKS:
        try:
            step_deck(t, a.step[5:])
        except Exception as ex:  # a crash fails the step (its checks are incomplete -> census) and is recorded
            t.check("crash", False, {"error": f"{type(ex).__name__}: {ex}"})
    elif a.step in STEP_FNS:
        try:
            STEP_FNS[a.step](t)
        except Exception as ex:
            t.check("crash", False, {"error": f"{type(ex).__name__}: {ex}"})
    else:
        print(f"unknown step {a.step}", file=sys.stderr)
        return 2
    return 0 if t.finish() else 1


if __name__ == "__main__":
    sys.exit(main())
