#!/usr/bin/env python3
"""Evidence mutants of an SWGSP savepoint file (gate of lane m1a-transport, critic reviews 2026-12-05):
the readers must reject a record set that is not exact, a header whose ordered extents are wrong and a
non-finite word — even when every count is right and both sides of a comparison would be bit-equal.

  sp_mutate.py <src.swgsp> <dst.swgsp> <mode>

Sequence numbers are rewritten so that the file itself stays well-formed. Exactly one thing is changed.

Lockstep (V2) modes — the point records (class 2) are not copied (the lockstep does not read them):
  drop-visit      the first 'visit' record is left out
  dup-visit       the first 'visit' record is written twice
  extra-visit     a copy of the last 'visit' record is appended with iteration + 1
  drop-iterstate  the last 'iter.COMPDA' record is left out
  nan-ac2         one word of the last 'sweep.AC2' record becomes a quiet NaN
  swap-axes       the header of the first 'sweep.AC2' record declares (MSC,MDC,MCGRD): extents 1 and 2
                  exchanged, payload and element count unchanged
  rank-ac2        the header of the first 'sweep.AC2' record declares rank 1 instead of 3 (extents and
                  payload unchanged)
  rank-ntask      the header of the first 'sweep.ntask' record declares rank 2 instead of 1 (trailing
                  extents are 1, payload unchanged)
  key-ac2         the header of the first 'sweep.AC2' record sets the point/task-rank key word (+88)
                  from 0 to 1 (declared rank, extents and payload unchanged)

Point replay (V0) modes — the point records are kept, the full-state records 'sweep.AC2' / 'iter.AC2'
(not read by the replay) are not copied; "solved group" = a group with 'pt.limiter.AC2', "no-bin group" =
a group with 'pt.prosd.CAD' and without 'pt.intgrl.AC2' (the task leaves its spectrum untouched):
  pt-nan          first no-bin group: the same word of the target spectrum in 'pt.entry.AC2' and in
                  'pt.exit.AC2' becomes a quiet NaN (entry and exit stay bit-equal)
  pt-nan-hs       first solved group: 'pt.intgrl.HS' becomes a quiet NaN
  pt-inf-alimw    first solved group: word 0 of 'pt.source.ALIMW' becomes -Inf
  pt-nan-dmw      first solved group: word 0 of 'pt.psel.DMW' becomes a quiet NaN
  pt-nan-cas      first solved group: word 0 of 'pt.prosd.CAS' becomes a quiet NaN
  pt-nan-swmatr   first solved group: last word of 'pt.source.SWMATR' (unused slice) becomes a quiet NaN
  pt-nan-slot1    first permanent-dry slot-1 group (KCGRD(1)==1): word 0 of 'pt.entry.AC2' becomes a quiet NaN
  pt-drop-iter2   iteration 2's 'iter.opt' and all iteration-2 point groups are left out while iteration 2's
                  visit, log, convergence and state records remain
  pt-drop-field   first solved group: 'pt.limiter.AC2' is left out
  pt-cut-group    first solved group: everything from 'pt.wind.UFRIC' on is left out (no exit records)
  pt-dup-group    the first group is written twice
  pt-drop-group   the second group is left out
  pt-stray        a copy of the first group's 'pt.exit.AC2' is written after the group (outside any group)
  pt-swap-axes    first solved group: the header of 'pt.exit.AC2' declares (MSC,MDC): extents exchanged,
                  payload and element count unchanged
  pt-rank         first solved group: the header of 'pt.exit.AC2' declares rank 1 instead of 2 (extents
                  and payload unchanged)
  pt-rank-slot1   first slot-1 group: the header of 'pt.entry.AC2' declares rank 2 instead of 3 (trailing
                  extent is 1, payload unchanged)
"""
import struct, sys

V2 = ("drop-visit", "dup-visit", "extra-visit", "drop-iterstate", "nan-ac2", "swap-axes", "rank-ac2", "rank-ntask", "key-ac2")
V0 = ("pt-nan", "pt-nan-hs", "pt-inf-alimw", "pt-nan-dmw", "pt-nan-cas", "pt-nan-swmatr", "pt-nan-slot1", "pt-drop-iter2",
      "pt-drop-field", "pt-cut-group", "pt-dup-group", "pt-drop-group", "pt-stray", "pt-swap-axes", "pt-rank", "pt-rank-slot1")
QNAN = 0x7FC00000
NINF = 0xFF800000


def swap_extents(h):
    h = bytearray(h)
    n1, n2 = struct.unpack_from("<2i", h, 40 + 4 * 3)
    assert n1 != n2, "extents are equal: the mutant would be the original"
    struct.pack_into("<2i", h, 40 + 4 * 3, n2, n1)
    return bytes(h)


def set_rank(rnk):
    def fn(h):
        h = bytearray(h)
        cur = struct.unpack_from("<i", h, 40 + 4 * 2)[0]
        assert cur != rnk, "rank is already %d: mutant would be the original" % rnk
        struct.pack_into("<i", h, 40 + 4 * 2, rnk)
        return bytes(h)
    return fn


def set_task_rank(trnk):
    def fn(h):
        h = bytearray(h)
        cur = struct.unpack_from("<i", h, 40 + 4 * 12)[0]
        assert cur != trnk, "task rank key (+88) is already %d: mutant would be the original" % trnk
        struct.pack_into("<i", h, 40 + 4 * 12, trnk)
        return bytes(h)
    return fn


def main():
    if len(sys.argv) != 4 or sys.argv[3] not in V2 + V0:
        sys.stderr.write(__doc__)
        return 2
    src, dst, how = sys.argv[1:]
    # pass 1: index
    recs = []
    with open(src, "rb") as f:
        pos = 0
        while True:
            h = f.read(112)
            if not h:
                break
            name = h[8:40].rstrip(b" ").decode()
            w = struct.unpack_from("<14i", h, 40)
            size = struct.unpack_from("<q", h, 104)[0]
            k1 = None
            if name == "pt.entry.stencil":
                st_head = f.read(20)
                k1 = struct.unpack_from("<i", st_head, 16)[0]
                f.seek(size - 20, 1)
            else:
                f.seek(size, 1)
            recs.append((pos, name, w[13], size, w[8], k1))
            pos += 112 + size
    if how in V2:
        keep = [r for r in recs if r[2] != 2]
    else:
        keep = [r for r in recs if r[1] not in ("sweep.AC2", "iter.AC2")]
    names = [r[1] for r in keep]
    # plan: per kept record a list of (header function, payload function) to write; default one unchanged copy
    same = (lambda h: h, lambda p: p)
    plan = {}
    after = {}   # record index -> extra records written after it: (source index, header function)

    def word_bits(k, bits):
        def fn(p):
            p = bytearray(p)
            struct.pack_into("<I", p, 4 * k, bits)
            return bytes(p)
        return fn

    def nan_word(k):
        return word_bits(k, QNAN)

    if how in V2:
        visits = [i for i, n in enumerate(names) if n == "visit"]
        if how == "drop-visit":
            plan[visits[0]] = []
        elif how == "dup-visit":
            plan[visits[0]] = [same, same]
        elif how == "extra-visit":
            def it_plus_1(h):
                h = bytearray(h)
                struct.pack_into("<i", h, 40 + 4 * 8, struct.unpack_from("<i", h, 40 + 4 * 8)[0] + 1)   # iteration + 1
                return bytes(h)
            after[len(keep) - 1] = [(visits[-1], it_plus_1)]
        elif how == "drop-iterstate":
            plan[[i for i, n in enumerate(names) if n == "iter.COMPDA"][-1]] = []
        elif how == "nan-ac2":
            i = [i for i, n in enumerate(names) if n == "sweep.AC2"][-1]
            plan[i] = [(same[0], nan_word(keep[i][3] // 8))]
        elif how == "swap-axes":
            plan[names.index("sweep.AC2")] = [(swap_extents, same[1])]
        elif how == "rank-ac2":
            plan[names.index("sweep.AC2")] = [(set_rank(1), same[1])]
        elif how == "rank-ntask":
            plan[names.index("sweep.ntask")] = [(set_rank(2), same[1])]
        elif how == "key-ac2":
            plan[names.index("sweep.AC2")] = [(set_task_rank(1), same[1])]
    else:
        # groups: [index of pt.entry.stencil .. index of pt.exit.COMPDA]
        groups, start = [], None
        for i, r in enumerate(keep):
            if r[2] != 2:
                continue
            if r[1] == "pt.entry.stencil":
                start = i
            if r[1] == "pt.exit.COMPDA":
                groups.append((start, i))
        gn = lambda g: names[g[0]:g[1] + 1]
        at = lambda g, n: g[0] + gn(g).index(n)
        if how == "pt-nan":
            nobin = next(g for g in groups if "pt.prosd.CAD" in gn(g) and "pt.intgrl.AC2" not in gn(g))
            k = keep[at(nobin, "pt.exit.AC2")][3] // 8          # a word of the target point's spectrum (stencil point 1)
            plan[at(nobin, "pt.entry.AC2")] = [(same[0], nan_word(k))]
            plan[at(nobin, "pt.exit.AC2")] = [(same[0], nan_word(k))]
        elif how == "pt-nan-hs":
            solved = next(g for g in groups if "pt.limiter.AC2" in gn(g))
            plan[at(solved, "pt.intgrl.HS")] = [(same[0], nan_word(0))]
        elif how == "pt-inf-alimw":
            solved = next(g for g in groups if "pt.limiter.AC2" in gn(g))
            plan[at(solved, "pt.source.ALIMW")] = [(same[0], word_bits(0, NINF))]
        elif how == "pt-nan-dmw":
            solved = next(g for g in groups if "pt.limiter.AC2" in gn(g))
            plan[at(solved, "pt.psel.DMW")] = [(same[0], nan_word(0))]
        elif how == "pt-nan-cas":
            solved = next(g for g in groups if "pt.limiter.AC2" in gn(g))
            plan[at(solved, "pt.prosd.CAS")] = [(same[0], nan_word(0))]
        elif how == "pt-nan-swmatr":
            solved = next(g for g in groups if "pt.limiter.AC2" in gn(g))
            idx_sw = at(solved, "pt.source.SWMATR")
            plan[idx_sw] = [(same[0], nan_word(keep[idx_sw][3] // 4 - 1))]
        elif how == "pt-nan-slot1":
            slot1 = next(g for g in groups if keep[g[0]][5] == 1)
            plan[at(slot1, "pt.entry.AC2")] = [(same[0], nan_word(0))]
        elif how == "pt-drop-iter2":
            for i, r in enumerate(keep):
                if r[4] == 2 and (r[1] == "iter.opt" or r[2] == 2):
                    plan[i] = []
        elif how == "pt-drop-field":
            solved = next(g for g in groups if "pt.limiter.AC2" in gn(g))
            plan[at(solved, "pt.limiter.AC2")] = []
        elif how == "pt-cut-group":
            solved = next(g for g in groups if "pt.limiter.AC2" in gn(g))
            for i in range(at(solved, "pt.wind.UFRIC"), solved[1] + 1):
                plan[i] = []
        elif how == "pt-dup-group":
            after[groups[0][1]] = [(i, same[0]) for i in range(groups[0][0], groups[0][1] + 1)]
        elif how == "pt-drop-group":
            for i in range(groups[1][0], groups[1][1] + 1):
                plan[i] = []
        elif how == "pt-stray":
            after[groups[0][1]] = [(at(groups[0], "pt.exit.AC2"), same[0])]
        elif how == "pt-swap-axes":
            solved = next(g for g in groups if "pt.limiter.AC2" in gn(g))
            plan[at(solved, "pt.exit.AC2")] = [(swap_extents, same[1])]
        elif how == "pt-rank":
            solved = next(g for g in groups if "pt.limiter.AC2" in gn(g))
            plan[at(solved, "pt.exit.AC2")] = [(set_rank(1), same[1])]
        elif how == "pt-rank-slot1":
            slot1 = next(g for g in groups if keep[g[0]][5] == 1)
            plan[at(slot1, "pt.entry.AC2")] = [(set_rank(2), same[1])]
    n = 0
    with open(src, "rb") as f, open(dst, "wb") as o:
        def get(i):
            f.seek(keep[i][0])
            return f.read(112), f.read(keep[i][3])

        def put(h, payload):
            nonlocal n
            n += 1
            h = bytearray(h)
            struct.pack_into("<q", h, 96, n)
            o.write(h)
            o.write(payload)
        for i in range(len(keep)):
            h, payload = get(i)
            for fh, fp in plan.get(i, [same]):
                put(fh(h), fp(payload))
            for j, fh in after.get(i, []):
                hj, pj = get(j)
                put(fh(hj), pj)
    assert plan or after
    print("sp_mutate %s: %d records written" % (how, n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
