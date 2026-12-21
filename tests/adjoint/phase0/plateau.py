"""ADR-0009 Phase 0. Numerical stability is distinct from G3b trace eligibility."""
from itertools import combinations
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from baseline import DECKS, require, sha
from census import observe, read_roi
from probes import CENTERS, DIRECTIONS, STEPS, batch_check

JUMP = ('dry_zeroed', 'no_upwind', 'no_bins', 'pivot_guard', 'surf_bb_ge1', 'surf_none',
        'strsd_low_out', 'strsd_up_out', 'triad_active', 'triad_skipped', 'snl2_tasks', 'snl2_skipped')
KINK = ('limit_up', 'limit_down', 'neg_bins', 'rescaled_rows', 'emax_rescale',
        'snl2_floor', 'pred_clamp', 'windp3_clamp')
MODES = ('fixed', 'natural')


def observables(y, extra):
    """FP64 loss and absolute seed-weighted FP32 output ULP budget for one side."""
    require(np.isfinite(y).all() and (y[:, 0] >= 0).all() and len(y), 'invalid HS')
    hs, ds = y.astype('f8').T
    uh, ud = np.spacing(abs(y)).astype('f8').T
    result = {'HS2': (float(np.sum(hs*hs)), float(np.sum(2*abs(hs)*uh)))}
    if extra:
        require((ds != -9).all(), 'missing DISSURF')
        result.update(HS=(float(hs.sum()), float(uh.sum())), DISSURF=(float(ds.sum()), float(ud.sum())))
    return result


def difference(plus, minus, span):
    lp, up = plus
    lm, um = minus
    d = lp - lm
    noise = up + um
    require(span > 0 and noise > 0, 'zero denominator or ULP budget')
    return dict(plus=lp, minus=lm, d=d, slope=d/span, ULP_sum=noise,
                signal=abs(d)/(32*noise), resolved=abs(d) > 32*noise)


def summarize(rows, qty):
    triples = []
    for i in range(len(rows)-2):
        chunk = rows[i:i+3]
        slopes = [r['loss'][qty]['slope'] for r in chunk]
        variation = max(abs(x-y)/max(abs(x), abs(y)) if x or y else 0.
                        for x, y in combinations(slopes, 2))
        resolved = all(r['loss'][qty]['resolved'] for r in chunk)
        plateau = resolved and variation <= .05
        triples.append(dict(start=i, variation=variation, resolved=resolved, plateau=plateau,
                            no_observed_jump=not any(r['jump_flags'] for r in chunk)))
    require(len(triples) == 4, 'need all six scales')
    stable = [t['start'] for t in triples if t['plateau']]
    clean = [t['start'] for t in triples if t['plateau'] and t['no_observed_jump']]
    fail = all(t['resolved'] and t['variation'] > .10 for t in triples)
    return dict(windows=triples, plateau_starts=stable, no_jump_starts=clean,
                verdict='PASS' if stable else 'FAIL' if fail else 'INCONCLUSIVE',
                counter_screen='PASS' if clean else 'FAIL' if fail else 'INCONCLUSIVE')


def totals(series):
    return {key: sum(r['counters'][key] for r in series) for key in series[0]['counters']}


def compare_branches(center, plus, minus, flips):
    flags = set()
    for side in (plus, minus):
        if len(side) != len(center):
            flags.add('K')
        if side[-1]['stop'] != center[-1]['stop']:
            flags.add('stop')
        for q, val in center[0]['tables'].items():
            if side[0]['tables'][q] != val:
                flags.add(q)
        for c, s in zip(center, side):
            for key in JUMP:
                if c['counters'][key] != s['counters'][key]:
                    flags.add(key)
    if any(flips):
        flags.add('wet_mask')
    # Preserve both center-relative changes even when the two sides agree.
    base, a, b = map(totals, (center, plus, minus))
    deltas = {}
    for key in base:
        if a[key] == b[key] == base[key]:
            continue
        category = 'jump' if key in JUMP else 'kink' if key in KINK else 'other'
        deltas.setdefault(category, {})[key] = [a[key]-b[key], a[key]-base[key], b[key]-base[key]]
    return sorted(flags), deltas


def endpoint(run, wet_flips):
    return dict(K=len(run), stop=run[-1]['stop'], accuracy=run[-1]['accur'], ac2_crc=run[-1]['ac2_crc'],
                wet_flips=wet_flips, tables=run[0]['tables'])


def direction(directory, deck, p1, index):
    with TemporaryDirectory(dir=directory) as tmp:
        return evaluate(Path(tmp), directory, deck, p1, index)


def evaluate(tmp, directory, deck, p1, index):
    cap = directory / 'cuda/start.0001.swgc'
    key, x, v, peak = deck.vector(index)
    base_wet, _ = read_roi(directory, 'natural')
    require(base_wet[deck.roi].all(), 'dry base ROI')
    steps = [h * (.1 if index == 5 else 1.) for h in STEPS]
    variants, plans, pairs = {}, {}, []
    for i, h in enumerate(steps):
        pair = []
        for sign, label in ((1, 'p'), (-1, 'm')):
            tag = f'{label}{i}'
            y = (x + (sign*h)*v).astype('<f4')
            require(sign*(float(y[peak])-x[peak]) > 0, 'unrealized perturbation')
            path = tmp / (tag+'.swgc')
            variants[tag] = deck.write(path, index, y)
            pair.append((tag, y.astype('f8'), sha(path)))
            for mode in MODES:
                plans[tag+'_'+mode] = (path.name, p1['K_stop'] if mode == 'fixed' else 0, 0)
        pairs.append(pair)
    runs = observe(tmp, plans)
    checks = batch_check(tmp, cap, deck, variants, index == 0, runs) if index < 4 else {}
    result = dict(parameter=key, v=v.tolist(), peak=peak, theta=float(x[peak]),
                  center_xy=list(CENTERS[deck.name][index-1]) if 0 < index < 4 else None, steps=[])
    for h, ((p, yp, hp), (m, ym, hm)) in zip(steps, pairs):
        delta = yp-ym
        span = float(delta[peak])
        row = dict(h=h, plus=float(yp[peak]), minus=float(ym[peak]), denominator=span,
                   delta_theta=delta.tolist(), capsule_sha256=[hp, hm],
                   rebuilds=[checks[p], checks[m]] if checks else [])
        for mode in MODES:
            tags = [s+'_'+mode for s in (p, m)]
            plus, minus = [runs[tag] for tag in tags]
            flips, losses = [], []
            for tag in tags:
                wet, values = read_roi(tmp, tag)
                require(wet.shape == base_wet.shape and wet[deck.roi].all(), (tag, 'dry ROI'))
                flips.append(int(np.count_nonzero(wet != base_wet)))
                losses.append(observables(values[deck.roi], deck.name == DECKS[1]))
                if mode == 'natural':
                    fixed = tag.replace('natural', 'fixed')
                    if len(runs[tag]) == len(runs[fixed]):
                        require(runs[tag] == runs[fixed] and sha(tmp/(tag+'.roi')) == sha(tmp/(fixed+'.roi')),
                                (tag, 'same K diverged'))
            flags, deltas = compare_branches(p1['natural'], plus, minus, flips)
            row[mode] = dict(plus=endpoint(plus, flips[0]), minus=endpoint(minus, flips[1]),
                             jump_flags=flags, counter_deltas=deltas,
                             loss={q: difference(losses[0][q], losses[1][q], span) for q in losses[0]})
        result['steps'].append(row)
    for mode in MODES:
        rows = [r[mode] for r in result['steps']]
        result[mode] = {q: summarize(rows, q) for q in rows[0]['loss']}
    result['verdict'] = result['fixed']['HS2']['verdict']
    return result


def score(directions, mode, screen='verdict'):
    values = [directions[key][mode]['HS2'][screen] for key in DIRECTIONS[:4]]
    n = values.count('PASS')
    return dict(count=n, verdict='PASS' if n >= 2 else 'FAIL' if values.count('FAIL') == 4 else 'INCONCLUSIVE')
