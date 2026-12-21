"""Contraction and branch census of strict cold solves, including forced prefixes."""
import numpy as np

from baseline import BUILD, E, SENTINEL, execute, load_mat5, read_hotfile, require


def observe(directory, plans):
    plan = directory / 'prefix.plan'
    plan.write_text(''.join(f'{cap} {tag} {force} {snapshot}\n'
                            for tag, (cap, force, snapshot) in plans.items()))
    rows = E.loads_jsonl_strict(execute(directory, [BUILD / 'phase0_prefix', plan], True))
    runs = {tag: [] for tag in plans}
    for r in rows:
        series = runs[r.pop('tag')]
        require(E.exact_equal(r['k'], len(series) + 1) and r['counters']['solved'] > 0, r)
        series.append(r)
    for tag, series in runs.items():
        _, force, snap = plans[tag]
        require(series and (not force or len(series) == force), tag)
        require('ac2_crc' in series[(snap or len(series)) - 1], tag)
    return runs


def read_roi(directory, tag):
    wet = np.fromfile(directory / (tag + '.wet'), 'u1')
    values = np.fromfile(directory / (tag + '.roi'), '<f4').reshape(wet.size, 2)
    require(np.isin(wet, [0, 1]).all() and np.isfinite(values).all(), tag)
    return wet.astype(bool), values


def compare_snapshot(directory, tag, ref, mat):
    # HOTFILE writes ix outer, iy inner. Its KGRPNT values are one-based.
    k = ref['index'].ravel()
    indices = k[k > 1] - 1
    truth = ref['ac2'].view('<u4').reshape(-1, indices.size, order='F').T
    got = np.fromfile(directory / (tag + '.ac2'), '<u4').reshape(-1, truth.shape[1])
    require(np.array_equal(np.sort(indices), np.arange(1, len(got))), 'compressed index coverage')
    require(np.array_equal(truth, got[indices]), (tag, 'AC2', np.count_nonzero(truth != got[indices])))
    wet, values = read_roi(directory, tag)
    require(np.array_equal(wet, mat['Hsig'].ravel() != SENTINEL), (tag, 'wet'))
    counts = dict(AC2=truth.size, wet=wet.size)
    for i, qty in enumerate(('Hsig', 'Ssurf')):
        if qty in mat:
            a = mat[qty].ravel()
            valid = a != SENTINEL
            b = values[:, i].view('<u4')
            require(np.array_equal(a[valid], b[valid]) and (values[~valid, i] == -9).all(), (tag, qty))
            counts[qty] = int(valid.sum())
    return dict(words=counts, bit_diffs=0, verdict='PASS')


def ratio(a, b):
    return a / b if b else None


def contraction(work, name, g1):
    d = work / name
    k = g1['K_stop']
    cap = d / 'cuda/start.0001.swgc'
    final = max(60, 2 * k)
    records = observe(d, {'natural': (cap, 0, 0), 'prefix': (cap, final, k)})
    a, b = records['natural'], records['prefix']
    require(len(a) == k and [round(r['accur'], 2) for r in a[1:]] == [x[0] for x in g1['accuracy']], name)
    require(all(all(r[key] == b[i][key] for key in r) for i, r in enumerate(a)), 'prefix diverged')
    h = read_hotfile(d / 'serial/swg_final.hot')
    m = load_mat5(str(next((d / 'serial').glob('*.mat'))))
    anchors = {tag: compare_snapshot(d, tag, h, m) for tag in records}
    for i, r in enumerate(b):
        for qty in ('HS', 'AC2'):
            v = r[qty]
            prev = b[i - 1][qty] if i else {}
            v['rho'] = ratio(v['delta'], prev.get('delta'))
            v['relative_ratio'] = ratio(v['relative'], prev.get('relative'))
        c = r['counters']
        r['PHILIM'] = c['limit_up'] + c['limit_down']
        r['defect_max'] = max(r[q]['relative'] for q in ('HS', 'AC2'))
    screens = {}
    for cutoff in (1e-3, 1e-6, 0.):
        hits = [r['defect_max'] <= cutoff for r in b]
        screens[str(cutoff)] = dict(first=next((i+1 for i, ok in enumerate(hits) if ok), None),
                                    three_pass_ends=[i for i in range(3, final+1) if all(hits[i-3:i])],
                                    last_three=all(hits[-3:]))
    reasons = []
    if not a[-1]['stop']:
        reasons.append('iteration cap')
    if any(r['PHILIM'] for r in b[k-3:k]):
        reasons.append('PHILIM')
    if any(r['counters']['windp3_clamp'] for r in b[k-3:k]):
        reasons.append('WINDP3')
    if any(r['defect_max'] > 1e-6 for r in b[k-3:k]):
        reasons.append('defect screen >1e-6')
    return dict(anchors=anchors, K_stop=k, natural=a, prefixes=b, screens=screens,
                PHILIM_at_stop=b[k-1]['PHILIM'], mode_A='FAIL' if reasons else 'INCONCLUSIVE',
                blockers=reasons, exact_fixed_point='not certified by HS/AC2 alone')
