"""Oracle values that are UNDEFINED in pristine SWAN 41.51 (docs/ORACLE_QUIRKS.md).

An undefined oracle value is not a reference: comparisons and determinism checks must not use it, and
must say so.  `undefined_mask(file, record)` returns a boolean array (True = undefined element) with the
shape of `record.data()`, or None when the whole record is defined.  Every rule names its quirk id and is
conditional on the option state recorded in the savepoint file itself; nothing is masked by default.

Q1  ISURF = 0 (surf breaking off): SINTGRL (swancom1.ftn:5999-6013) still calls FRABRE, which divides by
    SQRT(KTETA) (swancom2.ftn:1596-1598) although KTETA is only assigned by BRKPAR under ISURF > 0.
    The fraction of breakers QB -- COMPDA(:,JQB) and the local QBLOC -- is therefore computed from an
    uninitialised stack word and differs between two runs of the same executable.

`quirk_mask(file, record)` additionally masks values that are DEFINED AND REPRODUCIBLE in the serial oracle but
carry no meaning: they are left over from another point task and depend on the serial visiting order.  They
are identical between two serial runs (so the parity/determinism proof keeps them: it uses `undefined_mask`),
but a port that does not replicate dead storage is not wrong there (compare tools use `quirk_mask`).

Q2  SINTGRL with ETOT <= 0 skips the whitecapping-moment block but still executes AC2TOT = ACTOT
    (swancom1.ftn:6024): the M_WCAP module variable ACTOT then holds the value of the last task that had
    energy.  AC2TOT is not used afterwards in SWOMPU.  Masked: pt.intgrl.AC2TOT when pt.intgrl.ETOT <= 0.
Q3  SPROSD writes CAS/CAD only for the directions IDDLOW-1 .. IDDTOP+1 of the sweep (swancom5.ftn:1585-1642);
    the other directions keep what an earlier task left, and with spherical coordinates DSPHER
    (swancom5.ftn:1915-1922) subtracts its correction from ALL directions, so the dead elements accumulate
    over the tasks in serial order.  The slices 2..MICMAX are never written.  Masked: pt.prosd.CAS / .CAD
    outside the sector of the task and all slices >= 2.
"""
import numpy as np

QUIRKS = {"Q1": "QB / QBLOC undefined when ISURF = 0 (FRABRE divides by SQRT of unassigned KTETA)",
          "Q2": "AC2TOT is a stale M_WCAP moment of an earlier task when ETOT <= 0 (dead value, serial-order dependent)",
          "Q3": "CAS / CAD outside the sweep sector are leftovers of earlier tasks (DSPHER accumulates them; dead storage)"}
UNDEFINED = ("Q1",)                 # differs between two runs of the same executable
ORDER_ACCIDENTAL = ("Q2", "Q3")     # reproducible in serial order, meaningless, never consumed


def _isurf(f, rec):
    it = rec.iter if rec.iter > 0 else 1
    try:
        return f.options(it, isolve=rec.isolve)["ISURF"]
    except Exception:
        return None


def undefined_mask(f, rec):
    """(mask, quirk_id) for a record of SwgspFile f; (None, None) if nothing in it is undefined."""
    name = rec.name
    if name.endswith("COMPDA") or name == "pt.intgrl.QBLOC":
        if _isurf(f, rec) == 0:
            if name == "pt.intgrl.QBLOC":
                return np.ones(rec.shape, bool), "Q1"
            jqb = f.compda_cols(rec.isolve)["JQB"]
            m = np.zeros(rec.shape, bool)
            if name in ("sweep.COMPDA", "iter.COMPDA"):      # (points, columns)
                m[:, jqb - 1] = True
            else:                                            # point records: (columns[, stencil point])
                m[jqb - 1, ...] = True
            return m, "Q1"
    return None, None


def _task_scalar(f, rec, name):
    r = f.find(name, isolve=rec.isolve, iter=rec.iter, sweep=rec.sweep, ix=rec.ix, iy=rec.iy)
    return np.ravel(np.asarray(r[0].data()))[0] if r else None


def quirk_mask(f, rec):
    """(mask, quirk_id): undefined values (Q1) and order-accidental dead values (Q2, Q3); (None, None) if none."""
    m, q = undefined_mask(f, rec)
    if m is not None:
        return m, q
    if rec.name == "pt.intgrl.AC2TOT":
        etot = _task_scalar(f, rec, "pt.intgrl.ETOT")
        if etot is not None and not etot > 0.0:
            return np.ones(rec.shape, bool), "Q2"
    if rec.name in ("pt.prosd.CAS", "pt.prosd.CAD") and len(rec.shape) == 3:
        lo, hi = _task_scalar(f, rec, "pt.psel.IDDLOW"), _task_scalar(f, rec, "pt.psel.IDDTOP")
        if lo is None or hi is None:
            return None, None
        mdc = rec.shape[0]
        live = np.zeros(mdc, bool)
        live[[(d - 1 + mdc) % mdc for d in range(int(lo) - 1, int(hi) + 2)]] = True
        m = np.ones(rec.shape, bool)
        m[live, :, 0] = False
        return (m, "Q3") if m.any() else (None, None)
    return None, None
