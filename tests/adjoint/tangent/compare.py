"""ADR-0009 G3b. Only an observed jump can veto by counters alone.
Surviving numerical windows require a replay of all ordered controls."""
import hashlib
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchored import ROOT, DECKS, QTY, err, read, require, write
from swg_evidence import loads_jsonl_strict, load_strict, loads_strict

TRUTH = ROOT.parent/'diff-phase0-census/receipts/phase0_p1_p2.json'
NAMES = ('dir0_uniform_wlev', 'dir1_gauss_crest', 'dir2_gauss_trough',
         'dir3_gauss_offshore', 'gamma', 'cfjon')
JUMPS = ('wet_scheme', 'sector', 'KSCIP', 'SBOT', 'CAD_sign', 'SSURF_guard',
         'SSURF_bb_ge1', 'RESCALE_factor_negative', 'PHILIM_qb_low', 'triad',
         'DIA', 'Madsen', 'pivot', 'wind_band', 'wind_growth')
HISTORY = ('stop', 'dry', 'no_upwind', 'no_bins', 'pivot', 'surf_ge1', 'surf_none',
           'triad', 'DIA', 'limit_up', 'limit_down', 'neg_bins', 'EMAX', 'floor', 'wind_clamp')
SUPPLEMENT = (0, 1, 2, 3, *range(6, 14))
PIN = 'bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(deck, idx, vector, h=None):
    """Reuse only results keyed by binary, capsule, exact vector and signed step."""
    folder = ROOT/'trace'
    folder.mkdir(exist_ok=True)
    require(not (ROOT.parent/'PAUSE').exists(), 'pause')
    exe = ROOT/'build/score'/('s0_probe' if h is None else 's0_forward_fd')
    cap = ROOT/f'{deck}.0001.swgc'
    args = [str(exe), str(cap), str(DECKS[deck]), str(idx)]
    args.extend(['tan'] if h is None else [repr(h), '-', 'single'])
    payload = '' if vector is None else '\n'.join(map(repr, vector))
    key = hashlib.sha256((digest(exe)+digest(cap)+repr(args)+payload).encode()).hexdigest()
    path = folder/f'{deck}.{idx}.{key}.json'
    if path.exists():
        return load_strict(path)
    with tempfile.NamedTemporaryFile('w', dir=folder) as v:
        if payload:
            v.write(payload)
            v.flush()
            args.append(v.name)
        data = subprocess.check_output(args, timeout=600, text=True)
    y = loads_strict(data)
    require(y['K'] == DECKS[deck] and y['loss'] and not any(y['trace']['counters'][:4]), path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(data)
    tmp.replace(path)
    return y


def order_check(deck, i, v, t, step):
    if 'ordered' in step:
        return
    step['ordered'] = []
    for sign, side in ((1, 'plus'), (-1, 'minus')):
        r = execute(deck, i, v, sign*step['h'])
        for q, d in step['loss'].items():
            require(err(r['loss'][QTY.index(q)], d[side]) < 1.e-12, (deck, i, side, q, 'forward drift'))
        a, b = t['trace']['controls'], r['trace']['controls']
        require(len(a) == len(b) and t['trace']['kink_start'] == len(JUMPS)+1, 'trace schema')
        flips = [key for key, x, y in zip(JUMPS, a, b) if x != y]
        step['flags'] = sorted(set(step['flags']+flips))
        step['ordered'].append(dict(sign=sign, flips=flips, controls=b))


def evaluate(deck, i, t, v, steps, phase0=False):
    """Preserve every overlapping triple. Do not select by tangent agreement."""
    windows = {}
    for q in steps[0]['loss']:
        j = QTY.index(q)
        stats = []
        for pos in range(len(steps)-2):
            rows = steps[pos:pos+3]
            slopes = [r['loss'][q]['slope'] for r in rows]
            variation = max(err(a, b) for a, b in combinations(slopes, 2))
            plateau = variation <= .05 and all(r['loss'][q]['resolved'] for r in rows)
            # Counters can reject a triple. Equality requires the full ordered replay.
            if plateau and not any(r['flags'] for r in rows):
                for r in rows:
                    order_check(deck, i, v, t, r)
                    if r['flags']:
                        break
            eligible = plateau and not any(r['flags'] for r in rows)
            nominal = t['loss'][3+j]
            pred = [nominal]*3
            if eligible and 0 < i < 4:
                for k, r in enumerate(rows):
                    if 'realized' not in r:
                        if phase0:
                            delta = r['delta']
                        else:
                            base = r['bot']
                            delta = [rn32(x+r['h']*d)-rn32(x-r['h']*d) for x, d in zip(base, v)]
                        norm = [x/r['span'] for x in delta]
                        r['realized'] = execute(deck, i, norm)['loss'][3:]
                    pred[k] = r['realized'][j]
            rel = [err(a, b) for a, b in zip(slopes, pred)]
            limit = .05 if q == 'DISSURF' else .03
            stats.append(dict(start=pos, plateau=plateau, eligible=eligible, variation=variation,
                              slopes=slopes, nominal=nominal, predicted=pred, errors=rel,
                              passed=eligible and max(rel) <= limit))
        windows[q] = stats
    for r in steps:
        r.pop('delta', None)
        r.pop('bot', None)
    return dict(loss=t['loss'], growth=t['growth'], steps=steps, windows=windows)


def rn32(x):
    import struct
    return struct.unpack('<f', struct.pack('<f', x))[0]


def p2(deck, source):
    d = source['decks'][deck]
    require(d['K_stop'] == DECKS[deck], 'truth K')
    result = {}
    for i, key in enumerate(NAMES):
        a = d['directions'][key]
        v = a['v'] if 0 < i < 4 else None
        if v:
            require(len(v) == len(d['BOTLEV']) and v[a['peak']] == 1, 'vector')
        else:
            require(a['v'] == [1], 'scalar direction')
        t = execute(deck, i, v) if v else read(deck, i, 'tan')
        require(t['trace'] == load_strict(ROOT/'receipts'/f'{deck}.r1.json')['trace'], 'trace')
        if v:
            require(t['peak'] == a['peak'], 'peak')
        for q, y in enumerate((sum(x*x for x in d['HS']), sum(d['HS']),
                               sum(d['DISSURF']) if d['DISSURF'] else None)):
            if y is not None:
                require(err(t['loss'][q], y) < 1.e-12, (deck, key, 'center drift'))
        steps = []
        for row in a['steps']:
            fixed = row['fixed']
            require(fixed['plus']['K'] == fixed['minus']['K'] == DECKS[deck], 'step K')
            require(row['denominator'] == row['delta_theta'][a['peak']] > 0, 'denominator')
            step = dict(h=row['h'], span=row['denominator'], delta=row['delta_theta'],
                        flags=list(fixed['jump_flags']), loss=fixed['loss'], deltas=fixed['counter_deltas'])
            steps.append(step)
        require(len(steps) == 6, 'P2 steps')
        r = evaluate(deck, i, t, v, steps, True)
        for q, wins in r['windows'].items():
            require([w['start'] for w in wins if w['plateau']] == a['fixed'][q]['plateau_starts'], 'P2 parity')
        r.update(phase0=a['fixed'], index=i)
        result[key] = r
        print(deck, key, r['loss'][3:], 'P2 windows', a['fixed']['HS2']['plateau_starts'],
              'eligible', [w['start'] for w in r['windows']['HS2'] if w['eligible']], flush=True)
    return result


def native_steps(deck, i, base, pair, bot):
    require(len(pair) == 28 and base['h'] == 0, 'incomplete scan')
    steps = []
    for j in range(14):
        p, m = pair[j*2:j*2+2]
        flags, kinks = set(), {}
        for y in (p, m):
            require(y['K'] == len(y['history']) == DECKS[deck] and y['backend'] == 'cuda'
                    and y['dir'] == i and y['build'] == base['build'], 'endpoint provenance')
            require(y['h'] == (1 if y is p else -1)*2.**(-j-3), 'step order')
            for n in (0, 2, 3):
                if y['tables']['controls'][n] != base['tables']['controls'][n]:
                    flags.add(JUMPS[n])
            for n, label in enumerate(HISTORY):
                if n == 0:
                    if y['history'][-1][n] != base['history'][-1][n]:
                        flags.add(label)
                elif n < 9:
                    if any(a[n] != b[n] for a, b in zip(y['history'], base['history'])):
                        flags.add(label)
                else:
                    kinks.setdefault(label, []).append(y['history'][-1][n]-base['history'][-1][n])
        span = p['theta']-m['theta']
        require(span > 0, 'unrealized perturbation')
        loss = {}
        for n, key in enumerate(QTY):
            d = p['loss'][n]-m['loss'][n]
            noise = p['ulp'][n]+m['ulp'][n]
            if noise:
                loss[key] = dict(plus=p['loss'][n], minus=m['loss'][n], slope=d/span,
                                 signal=abs(d)/(32*noise), resolved=abs(d)>=32*noise)
        steps.append(dict(h=p['h'], span=span, flags=sorted(flags), kinks=kinks, loss=loss, bot=bot))
    return steps


def supplemental(deck, source):
    d = source['decks'][deck]
    fd = ROOT/'fd'

    def load(i):
        return loads_jsonl_strict((fd/f'{deck}.{i}.jsonl').read_text())
    base, = load('center')
    result = {}
    for i in SUPPLEMENT:
        t = read(deck, i, 'tan')
        require(t['loss'][:3] == base['loss'][:3], (deck, i, 'center drift'))
        v = None
        if 0 < i < 4:
            # S0 uses the libm exponential of this grid, Phase 0 uses NumPy.
            import math
            cx, cy = d['directions'][NAMES[i]]['center_xy']
            v = [0.]*len(d['BOTLEV'])
            for k in d['roi_nodes']:
                x, y = (k % d['MXC']-cx)/4., (k//d['MXC']-cy)/5.
                v[d['KGRPNT'][k]] = math.exp(-.5*(x*x+y*y))
        steps = native_steps(deck, i, base, load(i), d['BOTLEV'])
        result[str(i)] = evaluate(deck, i, t, v, steps)
        print(deck, i, {q: [w['start'] for w in wins if w['eligible']]
                        for q, wins in result[str(i)]['windows'].items()}, flush=True)
    return result


def tally(directions, qty):
    used = {k: [w for w in d['windows'].get(qty, []) if w['eligible']] for k, d in directions.items()}
    return dict(eligible=[k for k, w in used.items() if w],
                passed=[k for k, w in used.items() if w and all(x['passed'] for x in w)])


if __name__ == '__main__':
    source = load_strict(TRUTH)
    require(source['schema'] == 'swg-phase0-1' and source['oracle_sha256'] == PIN
            and source['fp_profile'] == 'strict', 'P2 provenance')
    phase = sys.argv[1]
    require(phase in ('p2', 'supplemental'), phase)
    for name in sys.argv[2:] or DECKS:
        directions = p2(name, source) if phase == 'p2' else supplemental(name, source)
        write(f'{name}.{phase}.json', dict(source=digest(TRUTH), directions=directions,
              counts={q: tally(directions, q) for q in QTY}))
