#!/usr/bin/env python3
"""Insert the SWGSP savepoint calls into a COPY of the pristine SWAN 41.51 source tree.

usage: instrument.py <tree> [--mutant] [--mutant-src]
       instrument.py <tree> --canary q2|q3        (pristine + poisoning canary, lane m1b-fixtures)

Source of truth for oracle/patches/0002-savepoints.patch (oracle/tools/mkpatch.sh diffs the result
against the pristine tree).  Every insertion is anchored on (file, pristine line number, expected text);
a mismatch aborts, so the script cannot silently instrument a different source.  Only CALL statements
(and IF guards around savepoint calls) are added; no SWAN statement is changed, moved or removed.
--mutant additionally inserts one deliberately perturbing "savepoint" (parity-gate mutant, never shipped
in oracle/patches); --mutant-src perturbs one SOURCE sub-term (bottom friction, lane m1b-fixtures).
"""
import os, re, sys

F1 = "swancom1.ftn"
FU = "SwanCompUnstruc.ftn90"

def pt(name, arr, n1, n2, n3, kind="R", ind=6):
    return " " * ind + f"CALL SWGSP{kind}('{name}',{arr},{n1},{n2},{n3})"

def scal(phase, names, kind="R", ind=6):
    return [pt(f"pt.{phase}.{n}", n, 1, 1, 1, kind, ind) for n in names]

SWMATR = lambda ph, ind=8: [pt(f"pt.{ph}.SWMATR", "SWMATR", "MDC", "MSC", "MSWMATR", "R", ind)]
PTX = lambda ph, ind=8: [" " * ind + f"CALL SWGPTX('pt.{ph}',AC2,COMPDA,MCGRD)"]

# (file, line, expected substring of that pristine line, 'before'|'after', [lines])
EDITS = [
    # ---------------- SWCOMP: solve / iteration / sweep / task markers, state, log ----------------
    (F1, 1487, "DO 450 ITER = 1, ITERMX", "before",
     ["      CALL SWGSLV(IT,KGRPNT,SPCSIG,SPCDIR,XCGRID,YCGRID,AC2,COMPDA)"]),
    (F1, 1698, "!WFR        DO 410 SWPDIR = 1, 4", "before", ["        CALL SWGITB(ITER)"]),
    (F1, 1949, "!WFR            DO 400 JDUM = JS+JWFRS, JE+JWFRE, INCJ", "before",
     ["            CALL SWGSWB(SWPDIR)"]),
    (F1, 2000, "CALL SWOMPU (SWPDIR,KSX", "before", ["                CALL SWGTKB(IX,IY)"]),
    (F1, 2033, "     &                                                                 )", "after",
     ["                CALL SWGPTX('pt.exit',AC2,COMPDA,MCGRD)",
      "                CALL SWGTKE"]),
    (F1, 2069, " 400        CONTINUE", "after", ["            CALL SWGSWE(AC2,COMPDA,MCGRD)"]),
    (F1, 2347, "IF (MODGAM .AND. ACCUR.GE.PNUMS(37)) MODGAM = .FALSE.", "before",
     [f"        CALL SWGITH('iter.{n}',{n},MCGRD)" for n in
      ("HSAC0", "HSAC1", "HSAC2", "SACC0", "SACC1", "SACC2", "HSDIFC", "TMDIFC")]
     + ["        CALL SWGITE(AC2,COMPDA,MCGRD,ACCUR,INOCNV)"]),
    (F1, 2356, " 470  CONTINUE", "after", ["      CALL SWGEND"]),
    # ---------------- SWOMPU: point-phase records (design 4.3 phase boundaries) ----------------
    (F1, 3253, "      IPTST  = 0", "before", ["      CALL SWGENT(AC2,AC1,COMPDA,MCGRD)"]),
    (F1, 3384, "        CALL SPROSD (SPCSIG", "before",
     [pt("pt.psel.KWAVE", "KWAVE", "MSC", "MICMAX", 1), pt("pt.psel.CGO", "CGO", "MSC", "MICMAX", 1),
      pt("pt.psel.DMW", "DMW", "MSC", "MICMAX", 1),
      pt("pt.psel.CAX", "CAX", "MDC", "MSC", "MICMAX"), pt("pt.psel.CAY", "CAY", "MDC", "MSC", "MICMAX"),
      # SWGEOM defines RDX(1:2), RDY(1:2) only; the rest of the MICMAX-long locals is stack garbage
      pt("pt.psel.RDX", "RDX", 2, 1, 1), pt("pt.psel.RDY", "RDY", 2, 1, 1),
      pt("pt.psel.IDCMIN", "IDCMIN", "MSC", 1, 1, "I"), pt("pt.psel.IDCMAX", "IDCMAX", "MSC", 1, 1, "I"),
      pt("pt.psel.ISCMIN", "ISCMIN", "MDC", 1, 1, "I"), pt("pt.psel.ISCMAX", "ISCMAX", "MDC", 1, 1, "I"),
      pt("pt.psel.ANYBIN", "LSWMAT(1,1,JABIN)", "MDC", "MSC", 1, "L")]
     + scal("psel", ("IDTOT", "ISTOT", "IDDLOW", "IDDTOP", "ISSTOP"), "I")),
    (F1, 3409, "      IF ( IDTOT.GT.0 ) THEN", "before",
     [pt("pt.prosd.CAS", "CAS", "MDC", "MSC", "MICMAX"), pt("pt.prosd.CAD", "CAD", "MDC", "MSC", "MICMAX")]),
    (F1, 3438, "        IF (ITRIAD.EQ.1 .OR. ITRIAD.EQ.11) THEN", "before",
     ["        IF (IWIND.GE.1) THEN"]
     + scal("wind", ("WIND10", "THETAW"), "R", 10) + scal("wind", ("IDWMIN", "IDWMAX"), "I", 10)
     + [pt("pt.wind.ANYWND", "ANYWND", "MDC", 1, 1, "L", 10), "        ENDIF"]
     + scal("wind", ("UFRIC", "FPM"), "R", 8)),
    (F1, 3471, "           LPREDT=.FALSE.", "before", PTX("pred", 11)),
    (F1, 3491, "        COMPDA(KCGRD(1),JHS) = HS", "after",
     # KTETA is assigned by SINTGRL only when ISURF > 0 (swancom1.ftn:5944-5949): never dump it undefined
     PTX("intgrl") + scal("intgrl", ("AC2TOT", "ETOT", "ABRBOT", "HS", "QBLOC", "HM", "KMESPC", "SMEBRK"), "R", 8)
     + ["        IF (ISURF.GT.0) CALL SWGSPR('pt.intgrl.KTETA',KTETA,1,1,1)"]),
    (F1, 3540, "        ENDIF", "before",
     [pt("pt.obst.OBREDF", "OBREDF", "MDC", "MSC", 2, "R", 10),
      pt("pt.obst.REFLSO", "REFLSO", "MDC", "MSC", 1, "R", 10)]),
    (F1, 3614, "        CALL ACTION (IDCMIN", "before",
     SWMATR("source") + PTX("source")
     + [pt("pt.source.ALIMW", "ALIMW", "MDC", "MSC", 1, "R", 8),
        pt("pt.source.GROWW", "GROWW", "MDC", "MSC", 1, "L", 8)]),
    (F1, 3636, "        IF (.NOT.ACUPDA) THEN", "before",
     SWMATR("action") + [pt("pt.action.LSWMAT", "LSWMAT", "MDC", "MSC", "MLSWMAT", "L", 8)]),
    (F1, 3656, "        IF ( IREFR.EQ.0 .AND. ITFRE.EQ.0 ) THEN", "before", SWMATR("solpre") + PTX("solpre")),
    (F1, 3737, "        IF ( TESTFL .AND. ITEST .GE. 90 ) THEN", "before", PTX("solve")),
    (F1, 3754, "        IF (BRESCL) CALL RESCALE(AC2, ISSTOP, IDCMIN, IDCMAX, NRSCAL)", "after", PTX("rescale")),
    (F1, 3791, "        IF (PNUMS(20).LT.100.) THEN", "before", PTX("adddis")),
    (F1, 3815, "        IF ( IWIND .EQ. 1 .OR. IWIND .EQ. 2 )", "before", PTX("limiter")),
    # ---------------- convergence numerator / denominator ----------------
    (F1, 4887, "      ACCUR  = REAL(IACCUR) * 100. / REAL(NINDX)", "after",
     ["      CALL SWGCNV(2,REAL(IACCUR),REAL(NINDX),ACCUR)"]),
    (F1, 9930, "      ACCUR  = CEILING(REAL(IACCUR) * 10000. / REAL(WETGRD))/100.", "after",
     ["      CALL SWGCNV(1,REAL(IACCUR),REAL(WETGRD),ACCUR)"]),
    # ---------------- unstructured solver ----------------
    (FU, 673, "    iterloop: do iter = 1, ITERMX", "before",
     ["    call SWGSLU ( it, spcsig, spcdir, ac2, compda )"]),
    (FU, 837, "       sweeploop: do swpdir = 1, n", "before", ["       call SWGITB ( iter )"]),
    (FU, 837, "       sweeploop: do swpdir = 1, n", "after", ["          call SWGSWB ( swpdir )"]),
    (FU, 850, "!GRAPH                ivert = flist(kvert,swpdir)", "after",
     ["                call SWGTKB ( ivert, 0 )"]),
    (FU, 1343, "             enddo vertloop", "before", ["                call SWGTKE"]),
    (FU, 1346, "          enddo frontloop", "after", ["          call SWGSWE ( ac2, compda, nverts )"]),
    (FU, 1515, "          if ( accur >= PNUMS(4) ) exit iterloop", "before",
     ["          call SWGITE ( ac2, compda, nverts, accur, inocnv )"]),
    (FU, 1544, "          if ( acnrms(1) < stopcr ) exit iterloop", "before",
     ["          call SWGITE ( ac2, compda, nverts, acnrms(1), inocnv )"]),
    (FU, 1548, "    enddo iterloop", "after", ["    call SWGEND"]),
    ("SwanConvStopc.ftn90", 267, "    if ( nwetp > 0. ) accur = ceiling(npacc*10000./nwetp)/100.", "after",
     ["    call SWGCNV ( 3, npacc, nwetp, accur )"]),
    ("SwanConvAccur.ftn90", 236, "    if ( nwetp > 0. ) accur = ceiling(npacc*10000./nwetp)/100.", "after",
     ["    call SWGCNV ( 4, npacc, nwetp, accur )"]),
]

# ---------------- opt-in sub-source savepoints (lane m1b-fixtures; SWG_SP_SRCPHASE=1, default OFF) ----------------
# Every call below returns after one test unless SWG_SP_SRCPHASE=1 AND the task is selected (oracle/tools/swgsp.ftn90
# SWGSRC/SWGSRR/SWGMWC/SWGSTP).  With SWG_SP_SRCPHASE unset/0 a savepoint file is byte-identical to one of the
# pre-m1b-fixtures patches (proof: scripts/gate_m1b_fixtures.sh).  Records inside SOURCE are CUMULATIVE snapshots of the
# matrix diagonal IMATDA = SWMATR(:,:,JMATD) and right-hand side IMATRA = SWMATR(:,:,JMATR) after one source-term
# stage, in SOURCE's own order: sbot (7336) -> surf (7399) -> wind (7410-7501) -> wcap (7507-7542) -> triad (7548)
# -> snl2 (7595, any IQUAD, behind the Ursell gate) -> [Bragg, obstacles] -> pt.source.SWMATR (3614).
# Scalars are recorded only on the branch that assigns them (no undefined values).
SRCPH = lambda n, a, d=(1, 1, 1), ind=8: " " * ind + f"CALL SWGSRR('{n}',{a},{d[0]},{d[1]},{d[2]})"
EDITS += [
    # SWCOMP before SACCUR/SWSTPC: the convergence routine's INPUT arrays (iter.HSAC* at 2347 are its outputs)
    (F1, 2270, "        IF (PNUMS(21).EQ.0.) THEN", "before",
     [f"        CALL SWGSTP('iter.stpc.in.{n}',{n},MCGRD)" for n in
      ("HSAC0", "HSAC1", "HSAC2", "SACC0", "SACC1", "SACC2", "HSDIFC", "TMDIFC")]),
    # SWOMPU: CAD before DSPHER (pt.prosd.CAD at 3409 is DSPHER's output) -- Q3 canary input, all directions
    (F1, 3402, "         CALL DSPHER (CAD                ,CAX            ,", "before",
     [SRCPH("pt.dspher.CADIN", "CAD", ("MDC", "MSC", 1), 9)]),
    # SOURCE: bottom friction SBOT (swancom1.ftn:7336-7345)
    (F1, 7346, "!TIMG      CALL SWTSTO(130)", "before",
     ["      IF (IBOT.GE.1) THEN", "        CALL SWGSRC('sbot',IMATRA,IMATDA)",
      SRCPH("pt.src.sbot.ABRBOT", "ABRBOT"), SRCPH("pt.src.sbot.UBOT", "UBOT(KCGRD(1))"), "      ENDIF"]),
    # SOURCE: surf breaking SSURF (7399-7408); QBLOC/HM/KTETA/SMEBRK are SSURF's inputs, DISBK its bulk output
    (F1, 7409, "!TIMG      CALL SWTSTO(131)", "before",
     ["      IF (ISURF.GE.1) THEN", "        CALL SWGSRC('surf',IMATRA,IMATDA)"]
     + [SRCPH(f"pt.src.surf.{n}", n) for n in ("QBLOC", "HM", "ETOT", "KTETA", "SMEBRK", "DISBK")]
     + ["      ENDIF"]),
    # SOURCE: wind input (SWIND0 + WNDPAR / SWIND3/4/5 / DBYB, 7410-7501); UFRIC after the stage (SWIND4 rewrites it)
    (F1, 7502, "!TIMG      CALL SWTSTO(132)", "before",
     ["      IF (IWIND.GE.1) THEN", "        CALL SWGSRC('wind',IMATRA,IMATDA)",
      SRCPH("pt.src.wind.UFRIC", "UFRIC"), SRCPH("pt.src.wind.FPM", "FPM"), "      ENDIF"]),
    # SOURCE: whitecapping SWCAP/SWCAP8 (+ SSWELL for IWCAP=8), 7507-7542; M_WCAP module moments as SWCAP saw them, ONLY
    # those whose SINTGRL definition holds for this task (ETOT > 0 / EDRKTOT > 0, swancom1.ftn:5785-5886) + their
    # applicability flags pt.src.wcap.MWCAPDEF (swgsp.ftn90 SWGMWC; never serialises unassigned module storage)
    (F1, 7543, "!TIMG      CALL SWTSTO(133)", "before",
     ["      IF (IWCAP.GE.1) THEN", "        CALL SWGSRC('wcap',IMATRA,IMATDA)",
      "        CALL SWGMWC('pt.src.wcap.MWCAP',ETOT)", "      ENDIF"]),
    # SOURCE: triads SWLTA / SWFTIM / SWDCTA / SWDNCTA (7548-7588); QTL2 = this point's QTRI2 slice
    (F1, 7589, "!TIMG      CALL SWTSTO(134)", "before",
     ["      IF (ITRIAD.GT.0) THEN", "        CALL SWGSRC('triad',IMATRA,IMATDA)",
      SRCPH("pt.src.triad.URSELL", "URSELL(KCGRD(1))"), SRCPH("pt.src.triad.BIPHAS", "BIPHAS(KCGRD(1))"),
      "        IF (ITRIAD.EQ.1.OR.ITRIAD.EQ.11.OR.ITRIAD.EQ.5)",
      "     &    CALL SWGSRR('pt.src.triad.QTL2',QTL2,MSC4D,2,1)", "      ENDIF"]),
    # SOURCE: quadruplets (7593-7778, behind IF (URSELL < PTRIAD(3))): one record for any IQUAD >= 1
    (F1, 7779, "!TIMG      CALL SWTSTO(135)", "before",
     ["      IF (IQUAD.GE.1) THEN", "        CALL SWGSRC('snl2',IMATRA,IMATDA)",
      SRCPH("pt.src.snl2.URSELL", "URSELL(KCGRD(1))"), "      ENDIF"]),
]

# Parity-gate mutant: a "savepoint" that writes the right-hand side back through a scaled temporary.
# Mathematically the identity, numerically not (x*3/3 /= x for many x) -> the parity proof must FAIL.
MUTANT = [
    (F1, 3636, "        IF (.NOT.ACUPDA) THEN", "before",
     ["        SWMATR(:,:,JMATR) = (SWMATR(:,:,JMATR)*3.)/3."]),
]

# Sub-source parity mutant (lane m1b-fixtures, --mutant-src): perturbs ONE source sub-term, the bottom-friction
# diagonal, right after SBOT (x*3/3 /= x for many x).  The parity proof on any IBOT >= 1 deck must FAIL.
MUTANT_SRC = [
    (F1, 7346, "!TIMG      CALL SWTSTO(130)", "before",
     ["      IF (IBOT.GE.1) IMATDA = (IMATDA*3.)/3."]),
]

# Poisoning canaries for oracle quirks Q2 / Q3 (decision L0021: the port's task-local treatment is conditional on them).
# Applied to a PRISTINE copy (no savepoints): `instrument.py <tree> --canary q2|q3`; oracle/tools/mkpatch.sh writes
# oracle/tools/canary/q{2,3}-*-poison.patch, oracle/tools/build_variant.sh builds q2poison / q3poison with serial flags.
# A canary PASSES on a deck when every output file (incl. the unformatted hotfile) is byte-identical to `serial`.
#   q2: in SINTGRL, on a zero-energy task (ETOT <= 0) the M_WCAP moments that are NOT reset at entry and NOT recomputed
#       (ACTOT EDRKTOT EKTOT ETOT1 ETOT2 ETOT4 SIGM_WAM, swancom1.ftn:5740-5830) are overwritten with a signalling NaN
#       before `AC2TOT = ACTOT` (6024): any consumer of a stale moment of another task turns NaN.
#   q3: right after SPROSD (3384-3393) every CAS/CAD element SPROSD did not write for this task -- directions outside
#       IDDLOW-1..IDDTOP+1 (wrapped, swancom5.ftn:1582-1583) of slice 1 (CAS only when ITFRE /= 0, CAD only when IREFR /= 0,
#       1632-1645), and all of slices 2..MICMAX -- is overwritten with a signalling NaN, BEFORE DSPHER accumulates into them.
NAN = "TRANSFER(2141192192,1.)"     # 0x7FA00000: signalling NaN (quiet bit clear)
CANARY = {
    "q2": [
        (F1, 6024, "      AC2TOT = ACTOT", "before", ["      IF (ETOT.LE.0.) CALL SWGQ2P"]),
        (F1, 12123, "      END", "after", [
            "!", "!     SWAN_GPU canary q2: poison stale M_WCAP moments",
            "      SUBROUTINE SWGQ2P",
            "      USE M_WCAP, ONLY: ACTOT, EDRKTOT, EKTOT, ETOT1, ETOT2, ETOT4,",
            "     &                  SIGM_WAM",
            "      IMPLICIT NONE", "      REAL PNAN", f"      PNAN = {NAN}",
            "      ACTOT = PNAN", "      EDRKTOT = PNAN", "      EKTOT = PNAN", "      ETOT1 = PNAN",
            "      ETOT2 = PNAN", "      ETOT4 = PNAN", "      SIGM_WAM = PNAN", "      RETURN", "      END"]),
    ],
    "q3": [
        (F1, 3394, "!TIMG      CALL SWTSTO(113)", "before", ["        CALL SWGQ3P(CAS,CAD,IDDLOW,IDDTOP)"]),
        (F1, 12123, "      END", "after", [
            "!", "!     SWAN_GPU canary q3: poison CAS/CAD outside SPROSD writes",
            "      SUBROUTINE SWGQ3P (CAS, CAD, IDDLOW, IDDTOP)",
            "      USE SWCOMM3", "      USE SWCOMM4", "      IMPLICIT NONE",
            "      INTEGER IDDLOW, IDDTOP, ID, IDDUM, IS, IC",
            "      REAL CAS(MDC,MSC,MICMAX), CAD(MDC,MSC,MICMAX), PNAN",
            "      LOGICAL KEEP(MDC)", f"      PNAN = {NAN}", "      KEEP = .FALSE.",
            "      DO IDDUM = IDDLOW-1, IDDTOP+1",
            "        ID = MOD ( IDDUM - 1 + MDC , MDC ) + 1", "        KEEP(ID) = .TRUE.", "      ENDDO",
            "      DO IS = 1, MSC", "        DO ID = 1, MDC", "          IF (.NOT.KEEP(ID)) THEN",
            "            IF (ITFRE.NE.0) CAS(ID,IS,1) = PNAN",
            "            IF (IREFR.NE.0) CAD(ID,IS,1) = PNAN",
            "          ENDIF", "        ENDDO", "      ENDDO",
            "      DO IC = 2, MICMAX", "        CAS(:,:,IC) = PNAN", "        CAD(:,:,IC) = PNAN", "      ENDDO",
            "      RETURN", "      END"]),
    ],
}

MAKEFILE = ("SwanCompdata.$(EXTO) \\", ["swgsp.$(EXTO) \\", "swgaud.$(EXTO) \\"])


def apply(tree, edits):
    byfile = {}
    for e in edits:
        byfile.setdefault(e[0], []).append(e)
    for fn, es in byfile.items():
        p = os.path.join(tree, fn)
        lines = open(p, encoding="latin-1").read().split("\n")
        # group by pristine line; apply from the bottom so pristine line numbers stay valid
        grp = {}
        for (_, ln, expect, where, new) in es:
            g = grp.setdefault(ln, {"expect": expect, "before": [], "after": []})
            if g["expect"] != expect:
                sys.exit(f"instrument: conflicting anchors at {fn}:{ln}")
            g[where] += new
        for ln in sorted(grp, reverse=True):
            g = grp[ln]
            cur = lines[ln - 1]
            if g["expect"] not in cur:
                sys.exit(f"instrument: anchor mismatch {fn}:{ln}\n  expected: {g['expect']!r}\n  found:    {cur!r}")
            for l in g["before"] + g["after"]:
                if fn.endswith(".ftn") and len(l) > 72:
                    sys.exit(f"instrument: fixed-form line longer than 72 columns: {l!r}")
            lines[ln:ln] = g["after"]
            lines[ln - 1:ln - 1] = g["before"]
        open(p, "w", encoding="latin-1").write("\n".join(lines))


def main():
    tree = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    if "--canary" in sys.argv:        # pristine + poisoning canary only (no savepoint runtime, no Makefile change)
        apply(tree, CANARY[sys.argv[sys.argv.index("--canary") + 1]])
        return
    apply(tree, EDITS + (MUTANT if "--mutant" in sys.argv else [])
          + (MUTANT_SRC if "--mutant-src" in sys.argv else []))
    mk = os.path.join(tree, "Makefile")
    s = open(mk).read()
    anchor, add = MAKEFILE
    if s.count(anchor) != 1:
        sys.exit("instrument: Makefile anchor not unique")
    s = s.replace(anchor, anchor + "\n" + "\n".join(add))
    open(mk, "w").write(s)
    for f in ("swgsp.ftn90", "swgaud.ftn90"):
        open(os.path.join(tree, f), "w").write(open(os.path.join(here, f)).read())


if __name__ == "__main__":
    main()
