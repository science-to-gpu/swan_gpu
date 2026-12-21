"""G3a anchored central differences. Store every step and both one-sided remainders."""
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'lib'))
from swg_evidence import load_strict

ROOT = Path(os.environ['SWG_DATA']) / 'diff-s0-derisk'
DECKS = {'m1b_surf': 15, 'm1b_roi_surfspot_a': 15, 'haringvliet01': 18}
QTY = ('HS2', 'HS', 'DISSURF')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write(name, data):
    path = ROOT/'receipts'/name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)


def read(deck, idx, tag):
    y = load_strict(ROOT/'probes'/f'{deck}.{idx}.{tag}.json')
    r = load_strict(ROOT/'receipts'/f'{deck}.r1.json')
    k = DECKS[deck]
    require(y['K'] == k == len(y['growth']) and y['direction'] == idx, tag)
    require(y['trace'] == r['trace'] and not any(y['trace']['counters'][:4]), 'control drift')
    return y


def err(a, b):
    return abs(a-b)/max(abs(a), abs(b)) if a or b else 0.


def anchored(deck, exponents=range(8, 25), direction=1):
    t = read(deck, direction, 'tan')
    result = dict(build=t['build'], growth=t['growth'], K=t['K'], direction=direction)
    pairs = [(e, read(deck, direction, f'p{e}'), read(deck, direction, f'm{e}')) for e in exponents]
    ok = all(math.isfinite(x) and x <= 1.e6 for x in t['growth'])
    for scope, bound in (('local', 1.e-6), ('loss', 1.e-4)):
        result[scope] = {}
        for j, name in enumerate(QTY):
            exact = t[scope][3+j]
            if not exact and not t[scope][j]:
                result[scope][name] = dict(status='UNKNOWN', reason='zero signal')
                continue
            rows = []
            for e, yp, ym in pairs:
                h = 2.**-e
                require(yp['h'] == h and ym['h'] == -h, 'step')
                row = dict(exponent=e, valid=False)
                rows.append(row)
                if yp[scope] is None or ym[scope] is None or (scope == 'loss' and None in yp['growth']+ym['growth']):
                    continue
                require(t[scope][:3] == yp[scope][:3] == ym[scope][:3], 'anchor')
                p, m = yp[scope][3+j], ym[scope][3+j]
                fd = (p-m)/(2*h)
                rem = [abs(p-h*exact), abs(m+h*exact)]
                row.update(fd=fd, error=err(fd, exact), remainders=rem, valid=True,
                           signed_remainders=[p-h*exact,m+h*exact])
            wins = []
            for i in range(len(rows)-2):
                block = rows[i:i+3]
                if not all(q['valid'] and q['error'] <= bound for q in block):
                    continue
                if all(max(l['remainders']) > max(r['remainders']) and r['exponent'] == l['exponent']+1
                       for l, r in zip(block, block[1:])):
                    wins.append((max(q['error'] for q in block), block[0]['exponent']))
            ok &= bool(wins) and bool(exact)
            result[scope][name] = dict(tangent=exact, rows=rows, best=list(min(wins)) if wins else None,
                                       status='PASS' if wins and exact else 'FAIL')
        ok &= result[scope]['HS']['status'] == 'PASS'
    result['status'] = 'PASS' if ok else 'FAIL'
    return result


if __name__ == '__main__':
    probe = '--partial' in sys.argv
    for deck in DECKS:
        data = anchored(deck, range(12, 17) if probe else range(8, 25))
        print(deck, data['status'], *({key: r.get('best') for key, r in data[s].items()}
                                     for s in ('local', 'loss')))
        if not probe:
            write(f'{deck}.r3.json', data)
