"""Check CPU full-tape transpose against all independent scalarized JVPs."""
from pathlib import Path
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tangent'))
from anchored import ROOT, DECKS, QTY, read, require, write, load_strict


def check(deck, qty):
    f = load_strict(ROOT/'receipts'/f'{deck}.{qty}.depth.json')
    require(f['qty'] == qty and len(f['reverse_norm']) == f['K'] == DECKS[deck]
            and not f['zero_hs'] and len(f['directions']) == 14, 'depth metadata')
    rows = []
    for i, (b, sb) in enumerate(f['directions']):
        t = read(deck, i, 'tan')
        a = t['loss'][3+QTY.index(qty)]
        s = max(abs(a), sb)
        require(all(math.isfinite(x) for x in (a, b, s)), 'nonfinite')
        rows.append(dict(direction=i, a=a, b=b, scale=s, error=abs(a-b)/s if s else abs(a-b),
                         live=bool(s and abs(a) >= .1*s)))
    worst = max(r['error'] for r in rows)
    live = sum(r['live'] for r in rows)
    good = worst <= 1.e-8 and live and sum(r['scale'] > 0 for r in rows) >= 8
    return dict(status='PASS' if good else 'FAIL', max_error=worst, noncancelled=live, dots=rows,
                reverse_norm=f['reverse_norm'], build=f['build'])


if __name__ == '__main__':
    for deck in sys.argv[1:] or DECKS:
        results = {}
        for q in QTY:
            if q == 'DISSURF' and deck == 'haringvliet01':
                continue
            path = ROOT/'receipts'/f'{deck}.{q}.depth.json'
            if not path.exists():
                print(deck, q, 'pending')
                continue
            r = results[q] = check(deck, q)
            print(deck, q, r['status'], r['max_error'], r['noncancelled'])
        if results:
            write(f'{deck}.depth_check.json', results)
