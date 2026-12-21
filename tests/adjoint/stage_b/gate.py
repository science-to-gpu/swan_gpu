"""S1 CPU-only, clean-tree gate. Every receipt binds the executable and capsule bytes."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
import math
import os
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixtures as fx
from swg_evidence import (load_strict, loads_strict, dumps_strict, is_exact_int, is_exact_num,
                          exact_equal, canonical_json_bytes)

D, B = fx.LANE, fx.HOST.parents[1]
R = D/'receipts'
SUMMARY = R/'s1_cpu_summary.json'
DECKS = fx.SMALL + fx.REAL
MODES = ('discrete', 'dia_implicit')
QTY = ('HS', 'HS2', 'TM01', 'DIR', 'DSPR', 'QB', 'DISSURF', 'UBOT', 'URMS', 'AC2')
DIFF = ('surf', 'warm', 'westh', 'komen', 'lta', 'collins', 'madsen', 'collins_const', 'madsen_const')
TAPE = [('haringvliet01', MODES[1]), ('m1b_roi_surfspot_a', MODES[1]),
        ('m1b_surf', MODES[0]), ('m1b_surf', MODES[1]), ('warm', MODES[0]), ('warm', MODES[1])]
EXES = ('s1_replay', 's1_derivatives', 's1_tape', 's1_audit', 's1_mutants', 's1_controls', 'host/swangpu')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def clean_commit():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=fx.ROOT, text=True).strip()
    require(not git('status', '--porcelain'), 'commit before building/scoring')
    require(not any(p for root in (fx.ROOT, D) for p in root.rglob('*.pyc')), 'bytecode')
    require(fx.sha(fx.REF) == fx.PIN, 'serial oracle drift')
    return git('rev-parse', 'HEAD')


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(dumps_strict(data, indent=2))
    tmp.replace(path)


def evidence(deck):
    return R/(deck+'.oracle.json')


def capsule(deck):
    return D/(deck+'.0001.swgc')


def state(deck):
    return D/(deck+'.oracle.bin')


def oracle(deck):
    path = evidence(deck)
    path.unlink(missing_ok=True)
    data = fx.generate(deck)
    write(path, data)
    print('oracle', deck, data['K'], flush=True)


def check_fixture(deck, head):
    r = load_strict(evidence(deck))
    inputs = {k: fx.hashlib.sha256(v).hexdigest() for k, v in fx.inputs(deck).items()}
    require(r['deck'] == deck and r['build'] == head[:12] and r['host'] == fx.sha(fx.HOST)
            and r['oracle'] == fx.PIN and r['inputs'] == inputs
            and len(r['hot']) == 2 and r['hot'][0] == r['hot'][1]
            and r['capsule'] == fx.sha(capsule(deck)) and r['reference'] == fx.sha(state(deck))
            and is_exact_int(r['K']) and r['K'] >= 2, deck+' provenance')
    return r


def derivatives(deck, mode):
    return f'{deck}.{mode}.dots'


def tape(deck, mode, k, c):
    return f'{deck}.{mode}.k{k}.c{c}'


def jobs():
    # Longest first. Jobs are independent and only use a single CPU each.
    for k in (0, 2, 1):
        for d, mode in TAPE:
            for c in (3, 8, 0):
                name = tape(d, mode, k, c)
                yield name, 's1_tape', [capsule(d), mode, str(c), str(k), D/(name+'.bin')]
        if k == 0:
            for d in reversed(DECKS):
                yield d+'.replay', 's1_replay', [capsule(d), state(d), str(int(d in fx.SMALL))]
            for d in DIFF:
                for mode in MODES:
                    audit = d == 'komen' and mode == 'discrete'
                    yield derivatives(d, mode), 's1_audit' if audit else 's1_derivatives', [capsule(d), mode, d]
            for exe in ('s1_controls', 's1_mutants'):
                yield exe, exe, [D]


def check_builds():
    commands = load_strict(B/'compile_commands.json')
    for exe in EXES[:-1]:
        matches = [row['command'] for row in commands if '/'+exe+'.dir/' in row['command']]
        require(len(matches) == 1, exe+' compile command')
        cmd = matches[0]
        require('-ffp-contract=off' in cmd and '-fno-fast-math' in cmd and '-ffast-math' not in cmd
                and ('-DSWG_ADJ_GATE' in cmd) == (exe in ('s1_audit', 's1_mutants')), exe+' flags')
    require('SWG_CUDA:BOOL=OFF' in (B/'CMakeCache.txt').read_text(), 'CUDA build')
    return {p: fx.sha(B/p) for p in EXES}


def binding(context, name, result):
    # Bind even numerically identical prefixes to their own case and executable.
    return sha256(canonical_json_bytes([context, name, result])).hexdigest()


def run_job(job, context):
    name, exe, args = job
    path = R/(name+'.json')
    path.unlink(missing_ok=True)
    if exe == 's1_tape':
        args[-1].unlink(missing_ok=True)
    log = D/'logs'/(name+'.stderr')
    with log.open('wb') as err:
        proc = subprocess.run([B/exe, *args], timeout=1800, stdout=subprocess.PIPE, stderr=err)
    require(not proc.returncode, name+' failed '+log.read_text()[-1500:])
    result = loads_strict(proc.stdout.decode())
    if exe == 's1_tape':
        require(args[-1].stat().st_size > 100, 'empty gradient')
        result['payload_sha256'] = fx.sha(args[-1])
    result['job_sha256'] = binding(context, name, result)
    write(path, result)
    print('completed', name, flush=True)


def replay(deck, data, ref):
    r = data[deck+'.replay']
    require(r['K'] == ref['K'] and r['tables'] > 0 and r['visits'] > 0 and
            r['compared_per_path'] > 0 and r['oracle_AC2'] > 0 and r['tampers'] == 2
            and r['bit_diffs'] == 0, deck+' replay')
    if deck in fx.SMALL:
        require(r['oracle_ROI'] == (280 if deck in ('surf', 'warm') else 245), deck+' ROI')
    if deck in ('warm', 'surf'):
        require(r['icond'] == (4 if deck == 'warm' else 0), 'predictor')
    if deck in ('wind', 'westh', 'komen'):
        switch = ref['precor']['attest']
        iw, cap = (3, 1) if deck == 'komen' else (5, 7)
        require(ref['precor']['enabled'] is True and switch[0]['iwind'] == 2 and
                switch[1]['iwind'] == iw == r['iwind'] and switch[1]['iwcap'] == cap == r['iwcap']
                and ref['counters']['wndpar'] > 0 and ref['counters']['wcap_active'] > 0
                and r['itriad'] == 5 and r['triads'] > 0, deck+' PRECOR/triad')
        if cap == 7:
            require(r['frozen_P'] == 1, 'frozen P')
        else:
            require(ref['counters']['swind3'] > 0 and ref['counters']['wcap_komen'] > 0, 'KOMEN')
    if deck == 'lta':
        require(r['itriad'] == 1 and r['triads'] > 0, 'LTA')
    if deck.startswith(('collins', 'madsen')):
        require(r['ibot'] == (2 if deck.startswith('collins') else 3) and
                r['varfr'] == int(not deck.endswith('_const')), deck+' friction')
        if r['ibot'] == 3:
            require(r['newton_events'] and ref['counters']['sbot_newton'] > 0, deck+' Newton')
    return r


def blocks(deck):
    if deck == 'surf':
        return [(p, 'HS') for p in ('depth', 'cf', 'bc_spec', 'alpha', 'gamma')] + [('wlev', q) for q in QTY]
    if deck in ('westh', 'komen'):
        return [('precor', 'HS'), ('wind', 'HS'), ('depth', 'DSPR')]
    return [({'warm': 'initial_ac2', 'lta': 'depth'}.get(deck, 'cf'), 'HS')]


def score_dots(data):
    scores = []
    for d in DIFF:
        for mode in MODES:
            job = data[derivatives(d, mode)]
            audit = d == 'komen' and mode == 'discrete'
            require(job['mode'] == mode and exact_equal(job['audit_only'], int(audit)), 'mode drift')
            actual = [(b['parameter'], b['roi'], b['scope']) for b in job['blocks']]
            expect = [(p, q, s) for p, q in blocks(d) for s in ('visit', 'K')]
            require(actual == expect, 'coverage '+d)
            for b in job['blocks']:
                scope, p, q = b['scope'], b['parameter'], b['roi']
                local = scope == 'visit'
                it = 1 if p == 'precor' or (local and p == 'initial_ac2') else 2 if local else 4
                require(b['iteration'] == it, 'wrong prefix')
                tol = 1.e-10 if local else 1.e-8
                pairs = b['pairs']
                live = 0
                for a, v, s, e in pairs:
                    require(s > 0 and e == abs(a-v)/s and 0 <= e <= tol, 'dot '+str(b))
                    live += int(abs(a) >= .1*s)
                require(len(pairs) >= 8 and live == b['live'] and live and 0 <= b['scatter'] <= 1.e-12,
                        'liveness or scatter '+str(b))
                rows = b['anchored']
                bound = 1.e-6 if local else 1.e-4
                require(3 <= len(rows) <= 23 and [r[0] for r in rows] == list(range(8, 8+len(rows))),
                        'dyadic ladder')
                win = rows[-3:]
                for exponent, err, plus, minus in win:
                    require(0 <= err <= bound and plus and minus, 'FD '+str(b))
                    h = 2.**-exponent
                    exact = pairs[0][1]
                    fd = exact + (plus-minus)/(2*h)
                    require(exact and abs(exact-fd) <= bound*max(abs(fd), abs(exact)), 'FD reconstruction')
                for left, right in zip(win, win[1:]):
                    require(all(3 <= left[i]/right[i] <= 5 for i in (2, 3)), 'signed Taylor decay')
                scores.append(dict(deck=d, mode=mode, audit_only=audit, parameter=p, roi=q, scope=scope,
                                   iteration=it, pairs=len(pairs), live=live, dot=max(r[3] for r in pairs),
                                   scatter=b['scatter'], fd=max(r[1] for r in win), exponents=[r[0] for r in win],
                                   invalid=[r[0] for r in rows if r[1] is None],
                                   high_curvature_warning=win[-1][0] > 24))
    maxima = {}
    for scope in ('visit', 'K'):
        items = [b for b in scores if b['scope'] == scope]
        maxima[scope] = {key: max(b[key] for b in items) for key in ('dot', 'scatter', 'fd')}
    return dict(blocks=len(scores), pairs=sum(b['pairs'] for b in scores), maxima=maxima, coverage=scores)


def score_tape(data, refs):
    cases = []
    for d, mode in TAPE:
        for k in (1, 2, 0):
            K = k or refs[d]['K']
            base = data[tape(d, mode, k, 0)]
            proof = []
            for c in (0, 3, 8):
                r = data[tape(d, mode, k, c)]
                require(r['mode'] == mode and r['K'] == K and r['c'] == c and
                        r['n_delta_nonfinite'] == 0 and 1 <= r['weighted_ratio'] <= 1.e6 and
                        r['boundary_edges'] > 0 and r['bc_spec'] > 0 and
                        (r['initial_ac2'] > 0) == (d == 'warm') and len(r['depth_increments']) == K
                        and not any(r['trace']['counters'][:4]), 'tape '+d)
                require(0 < r['peak_starts'] <= c and r['recomputed'] > 0 if c else
                        r['peak_starts'] == r['recomputed'] == 0, 'binomial schedule')
                if mode == 'dia_implicit' and K > 1:
                    require(r['shifted'] > 0, 'inactive DIA')
                for key in ('payload_sha256', 'trace', 'weighted_ratio', 'depth_increments', 'shifted'):
                    require(exact_equal(r[key], base[key]), 'checkpoint drift '+d+' '+key)
                proof.append([c, r['peak_starts'], r['recomputed']])
            cases.append(dict(deck=d, mode=mode, K=K, bit_diffs=0, weighted_ratio=base['weighted_ratio'],
                              n_delta_nonfinite=base['n_delta_nonfinite'], payload_sha256=base['payload_sha256'],
                              checkpoints=proof))
    return cases


def controls(data):
    r, mutants = data['s1_controls'], data['s1_mutants'].copy()
    require(mutants.pop('killed') == ['Madsen', 'boundary', 'initial_ac2', 'checkpoint', 'ift_fallback']
            and exact_equal(r, mutants), 'mutant suite')
    require(r['B1_vs_B4'] == 16 and r['batch_bit_diffs'] == 0 and r['oracle_AC2'] == 16*63*768
            and r['batches'] == 4 and r['groups'] == [1, 4], 'batch')
    cert = r['ift']
    require(cert['K'] == 7 and cert['passes'] >= 3 and cert['defect'] <= 1.e-6 and cert['clamps'] == 0
            and 1 < cert['matvecs'] <= 64 and cert['residual'] <= 1.e-6 and cert['dot'] <= 1.e-6, 'IFT')
    require(r['ift_refused'] == list(fx.REAL[:3]) and r['unstable'] == ['komen', *fx.REAL[1:3]]
            and r['madsen_limit'] == 1 and r['unsupported'] == [1, 3, 8, 51, 52, 53]
            and r['nondiff'] == ['RTP', 'TPS', 'PDIR', 'COSDIF', 'Ursell', 'calm', 'WESTH',
                                 'DIR:R0', 'DSPR:R0', 'DSPR:unit'], 'refusals')
    return data['s1_mutants']


def numeric(obj):
    if type(obj) is dict:
        for v in obj.values():
            numeric(v)
    elif type(obj) is list:
        for v in obj:
            numeric(v)
    elif obj is not None and type(obj) is not str:
        require(is_exact_num(obj) and math.isfinite(obj), 'invalid number')


def main():
    require(sys.argv[1:] in ([], ['--resume']), 'use --resume for a bound partial run')
    SUMMARY.unlink(missing_ok=True)
    head = clean_commit()
    builds = check_builds()
    key = dict(commit=head, executables=builds, oracle=fx.PIN)
    resume = bool(sys.argv[1:])
    marker = R/'run_key.json'
    if resume:
        require(exact_equal(load_strict(marker), key), 'different build')
    else:
        for name, _, _ in jobs():
            (R/(name+'.json')).unlink(missing_ok=True)
        for d in DECKS:
            evidence(d).unlink(missing_ok=True)
        write(marker, key)
    with ThreadPoolExecutor(max_workers=min(4, len(os.sched_getaffinity(0)))) as pool:
        # The hot start depends on the cold serial run.
        if not evidence('surf').exists():
            oracle('surf')
        list(pool.map(oracle, [d for d in (*reversed(fx.REAL[:3]), *fx.REAL[3:], *fx.SMALL[1:])
                               if not evidence(d).exists()]))
        refs = {d: check_fixture(d, head) for d in DECKS}
        context = sha256(canonical_json_bytes([key, refs])).hexdigest()
        todo = []
        for job in jobs():
            name, exe, args = job
            path = R/(name+'.json')
            if path.exists() and exe == 's1_tape':
                if not args[-1].exists() or load_strict(path)['payload_sha256'] != fx.sha(args[-1]):
                    path.unlink()
            if not path.exists():
                todo.append(job)
        list(pool.map(partial(run_job, context=context), todo))
    data = {}
    paths = [evidence(d) for d in DECKS] + [marker]
    for name, exe, args in jobs():
        path = R/(name+'.json')
        paths.append(path)
        doc = data[name] = load_strict(path)
        seal = doc.pop('job_sha256')
        require(seal == binding(context, name, doc), name+' changed or stale receipt')
        numeric(doc)
        require(doc['build'] == head[:12], name+' stale binary')
        if exe == 's1_tape':
            require(fx.sha(args[-1]) == doc['payload_sha256'], name+' corrupt comparison')
            deck, mode, prefix, _ = name.split('.')
            baseline = D/(tape(deck, mode, int(prefix[1:]), 0)+'.bin')
            require(baseline.read_bytes() == args[-1].read_bytes(), name+' bit difference')
    g1 = {d: replay(d, data, refs[d]) for d in DECKS}
    dots = score_dots(data)
    cases = score_tape(data, refs)
    negative = controls(data)
    require(head == clean_commit() and builds == check_builds() and
            all(exact_equal(refs[d], check_fixture(d, head)) for d in DECKS), 'build drift')
    summary = dict(schema='swg-s1-cpu-1', commit=head, oracle_sha256=fx.PIN, oracle_sha=fx.PIN[:8],
                   profile='strict', gpu=0, status='PASS', builds=builds,
                   gates={k: 'PASS' for k in ('G1', 'G2', 'G3a', 'G4')},
                   G1=dict(decks=g1, bit_diffs=sum(r['bit_diffs'] for r in g1.values()),
                           compared_per_path=sum(r['compared_per_path'] for r in g1.values()),
                           serial_AC2=sum(r['oracle_AC2'] for r in g1.values())+negative['oracle_AC2'],
                           serial_ROI=sum(r['oracle_ROI'] for r in g1.values())),
                   G2_G3a=dots, G4=dict(tape=cases, controls=negative,
                                        peak=max(r['weighted_ratio'] for r in cases)),
                   sha256={p.name: fx.sha(p) for p in paths})
    write(SUMMARY, summary)
    for name, exe, args in jobs():
        if exe == 's1_tape':
            args[-1].unlink()
    print('PASS', head, SUMMARY, fx.sha(SUMMARY), flush=True)


if __name__ == '__main__':
    main()
