"""ADR-0009 §5.2. Run with cpu [workers], then score the frozen R2 endpoints."""
import copy
import hashlib
import statistics
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_r2 import (locked, load_strict, loads_jsonl_strict, PROOF, R, B, K, SPOT, H, SURF, OFF,
                    LANE, digest, need, directions, capsule, BUILD, OBS, MODE, LOCK, geometry, save, encode)
import run_r2
from anchored import err
sys.path.insert(0, str(HERE.parent/'replay'))
from r2_fixture import REF, PIN

OUT = R/'r2b'
CPU = OUT/'proof'
DEST = LANE/'receipts/s0_r2b_summary.json'
BASE = '634bb66f72fd24ece4d0526838215146ee360d3c'
R2_SHA = '5f7f976474625cead2607f1fbb4f37813c009ddb198c1a22e1eedefa7e10e9f5'
ADR = '12c42e7440157e42b461cafa0619e98f424fd40e'
AMENDED = '47d3ef63b0a12bee83b71511f73529f6e352a18a0f5fd2a490bd8945a0d07c69'
DECISION = 'GO-FULL (PROVISIONAL — pending prospective blind G5-lite confirmation per ADR-0009 §5.2)'
LEGACY = '59f2c513c18da6595a9996c49a106a8053b5194865a91c89ece0faecc99deff7'
FROZEN = '1907f4370899e3edb5aa7a67d4ddc9e0d626185bffb861028c9451560182ad87'
FRESH = range(1, 13)
SHIFTS = (1, .5, 2)
E = range(3, 17)
P = 'dia_implicit'
D = 'discrete'


def status(good):
    return 'PASS' if good else 'FAIL'


def read(name, d=None, *, frozen=False):
    root, commit = (PROOF, BASE) if frozen else (CPU, BUILD)
    r = load_strict(root/((d+'.' if d else '')+name+'.json'))
    need(r['build'] in (commit, commit[:12]), name)
    if 'K' in r and d:
        need(type(r['K']) is int and r['K'] == K[d], name)
    return r


def arm(d, name, mode=P, scale=1, fault=0, audit=False):
    x = read(name, d)
    need(x['mode'] == mode and x['scale'] == scale and x['fault'] == fault and
         x['audit_only'] == int(audit) and x['guards'] == x['n_delta_nonfinite'] == 0, (d, name))
    if 'depth' in x:
        need(len(x['depth']) == len(x['drop_xy']) == len(geometry(capsule(d))[3]), name)
    return x


def replay(d):
    src = (PROOF if d == OFF else LANE/'receipts')/(d+'.oracle.json')
    ref = load_strict(src)
    r = read('r1', d)
    need(ref['deck'] == d and ref['oracle'] == PIN and ref['capsule'] == digest(capsule(d))
         and len(ref['hot']) == (3 if d == OFF else 2) and len(set(ref['hot'])) == 1, 'oracle')
    if d == OFF:
        need(ref['host'] == digest(B/'strict/host/swangpu') and ref['inputs']['INPUT'] == digest(R/'INPUT.off')
             and ref['full_input'] == digest(R/'INPUT.full'), 'OFF fixture')
    need(r['sweeps'] == 4*K[d] and r['compared_per_path'] > 0 and r['tables_checked'] > 0
         and r['tampers_rejected'] == 2 and r['replay_mismatch'] == 0 and
         not any(r['trace']['counters'][:4]) and bool(r['trace']['controls'][10][1]) == (d != OFF), d)
    return dict(oracle=ref, **r)


def anchored(d):
    tan = read('tan', d)
    local = read('local', d)['local_vjp']
    probes = []
    for e in range(8, 31):
        pair = [read(f'{s}{e}', d) for s in 'pm']
        for sign, u in zip((1, -1), pair):
            need(u['h'] == sign*2.**-e and u['direction'] == tan['direction'] == 1 and
                 u['trace'] == tan['trace'] == read('r1', d)['trace'], 'anc control drift')
        probes.append((e, *pair))
    results = {}
    for j, q in enumerate(('legacyHS2', 'legacyHS', 'DS')):
        if q == 'DS' and d not in (SURF, SPOT):
            continue
        vjp = arm(d, q, D, audit=True)
        need(vjp['qty'] == q, q)
        for scope, bound in [('local', 1.e-6), ('loss', 1.e-4)]:
            jv = tan[scope][3+j]
            v = local[j] if scope == 'local' else vjp['dots'][1][0]
            rows = []
            for e, yp, ym in probes:
                row = dict(e=e, valid=False)
                rows.append(row)
                if yp[scope] is None or ym[scope] is None or (scope == 'loss' and None in yp['growth']+ym['growth']):
                    row['reason'] = 'anchored domain/nonfinite'
                    continue
                need(yp[scope][:3] == ym[scope][:3] == tan[scope][:3], 'anchor drift')
                p, m, h = yp[scope][3+j], ym[scope][3+j], 2.**-e
                fd = (p-m)/(2*h)
                rem = [p-h*jv, m+h*jv, p-h*v, m+h*v]
                row.update(valid=True, fd=fd, error=max(err(fd, jv), err(fd, v)), signed=rem)
                if len(rows) > 1 and rows[-2]['valid']:
                    row['ratios'] = [x/y if y else None for x, y in zip(rows[-2]['signed'], rem)]
            wins = []
            for i in range(len(rows)-2):
                block = rows[i:i+3]
                if (jv and v and all(x['valid'] and x['error'] <= bound for x in block) and
                        all(y is not None and 3 <= y <= 5 for x in block[1:] for y in x['ratios'])):
                    wins.append([i+8, max(x['error'] for x in block)])
            results[scope+'.'+q] = dict(status=status(wins), tangent=jv, vjp=v, steps=rows, windows=wins,
                                        high_curvature_warning=bool(wins and wins[0][0]+2 > 24))
    save(OUT/(d+'.anc.json'), results)
    return dict(status=status(all(v['windows'] for v in results.values())),
                tests={q: dict(first=r['windows'][:1], best=min(r['windows'], key=lambda x:x[1], default=None),
                               invalid=[x['e'] for x in r['steps'] if not x['valid']],
                               high_curvature_warning=r['high_curvature_warning']) for q, r in results.items()})


def fnv(blob):
    h = 14695981039346656037
    for b in blob:
        h = ((h ^ b) * 1099511628211) & ((1 << 64)-1)
    return h


def endpoints(d):
    raw = {}
    center = None
    for group in ('0', '4', '8', 'grad'):
        n = 2 if group == 'grad' else 4
        pair = [loads_jsonl_strict((PROOF/f'{d}.{group}.{name}.jsonl').read_text())
                for name in ('native', 'observed')]
        need(len(pair[0]) == len(pair[1]) == 1+28*n, 'missing endpoint')
        for k, (a, b) in enumerate(zip(*pair)):
            events = b.pop('events')
            need(a == b and a['build'] == BASE[:12] and a['backend'] == 'cuda' and a['K'] == K[d] and
                 a['active'][-1] == 0 and events['visits'] > 0 and
                 (events['swap_digest'] != events['limit_up'][3]) == bool(sum(events['limit_up'][:2])), (d, k))
            need(all(v > 0 and math.isfinite(v) for v in a['loss']+a['radius']), 'loss')
            if not k:
                if center is None:
                    center = a
                need(a == center and a['h'] == 0 and not any(sum(v[:2]) for v in events.values()
                                                             if type(v) is list), 'unstable center')
                continue
            idx, step = divmod(k-1, 28)
            i = idx+1+(12 if group == 'grad' else int(group))
            e, sign = 3+step//2, (-1 if step % 2 else 1)
            need(a['index'] == idx+1 and a['h'] == sign*2.**-e, 'step')
            raw[i, e, sign] = dict(**a, events=events, repeat=[abs(x-y) for x, y in zip(a['loss'], b['loss'])])
    if d == SURF:
        need(any(x['events']['swap_digest'] != x['events']['limit_up'][3] for x in raw.values()),
             'no real flip-site mutant')
    return center, raw


def eligible(raw, i, j):
    # This function gets no gradients or dot products.
    steps = []
    for e in E:
        p, m = raw[i,e,1], raw[i,e,-1]
        delta = p['loss'][j]-m['loss'][j]
        radius = p['radius'][j]+m['radius'][j]
        discrepancy = max(p['repeat'][j], m['repeat'][j])
        resolved = abs(delta)>0 and abs(delta)>=32*max(discrepancy, radius)
        flips = sum(sum(x['events'][key][:2]) for x in (p, m) for key in ('limit_up', 'limit_down'))
        steps.append(dict(e=e, fd=delta/(2*p['h']), resolved=resolved, uncertainty=radius,
                          delta=delta, repeat=discrepancy, philim_flips=flips))
    windows = {}
    for t in range(len(steps)-2):
        block = steps[t:t+3]
        lo, med, hi = sorted(x['fd'] for x in block)
        if all(x['resolved'] for x in block) and lo*hi>0 and (hi-lo)/abs(med)<=.05:
            windows[t+3] = (hi-lo)/abs(med)
    best = min(windows, key=lambda e: (windows[e], -e), default=None)
    return dict(steps=steps, windows=list(windows), range_over_median=windows, selected=best)


def predictions(d, protocol, raw, center):
    depth = geometry(capsule(d))[3]
    vectors = directions(d, protocol, False)+directions(d, protocol, True)
    # G13's FP64 generating vector is frozen. Reconstruct it from the pinned
    # parent VJP and require the new G13 to round to the same RN32 endpoints.
    original = []
    for q in OBS:
        prior = read(q, d, frozen=True)
        wet = [x if j and depth[j]>.26 else 0. for j,x in enumerate(prior['depth'])]
        norm = math.hypot(*wet)
        original.append([x/norm for x in wet])
    need([hashlib.sha256(encode(v)).hexdigest() for v in original] ==
         read('normalized', d, frozen=True)['vectors'], 'normalized directions')
    grad = {}
    for q in OBS:
        grad[q] = [arm(d, q if scale == 1 else f'{q}_{scale}', MODE[d], scale)
                   for scale in (SHIFTS if MODE[d] == P else (1,))]
        for r in grad[q]:
            need(r['qty'] == q and r['state'] == center['state'] and r['terminal'] == center['loss'][OBS.index(q)],
                 'native center vs CPU')
    def realized(v, i, e):
        sides = []
        h = 2.**-e
        for sign in (1, -1):
            blob = struct.pack(f'<{len(v)}f', *(x+sign*h*y for x, y in zip(depth, v)))
            need(fnv(blob) == raw[i,e,sign]['theta'], 'RN32 depth')
            sides.append(struct.unpack(f'<{len(v)}f', blob))
        return [(x-y)/(2*h) for x, y in zip(*sides)]
    for i, v in enumerate(vectors, 1):
        source = v if i<=12 else original[i-13]
        need({raw[i,e,s]['vector'] for e in E for s in (1,-1)} == {fnv(encode(source))}, 'wrong native vector')
        for e in E:
            dv = realized(v, i, e)
            if i>12:
                need(dv == realized(source, i, e), 'G13 RN32 drift')
            dots = {q: [math.fsum(a*b for a, b in zip(g['depth'], dv)) for g in grad[q]] for q in OBS}
            drop = math.fsum(a*b for a,b in zip(grad['HS'][0]['drop_xy'],dv))
            yield i, e, dots, drop


def evaluate(d, q, rows, mutant=None):
    """Use exactly the same selected triples and aggregate gates for negative controls."""
    limit = .03 if MODE[d] == D else .05
    failed, misses, kink, hits, scale_bad = [], [], [], [], []
    macro = dict(tested=0, central_errors=0, two_sided=0, unresolved=0)
    peaks, medians = [], []
    signs = 0
    smooth = projected = 0.
    for i, r in rows.items():
        fresh = i in FRESH
        start = r['selected']
        local = r['steps'][start-3:start] if start else []
        for x in r['steps']:
            v, fd = x['predicted'][0], x['fd']
            if mutant == 'drop_xy':
                v = x['drop_xy']
            elif mutant:
                v *= mutant
            x['rel'] = abs(v-fd)/abs(fd) if fd else None
            x['sign_ok'] = v*fd > 0
            if x['e'] in (3,4):
                x['two_sided'] = v*(x['plus']-x['center'])>0 and v*(x['center']-x['minus'])>0
                if fresh:
                    macro['tested'] += 1
                    macro['central_errors'] += int(not x['sign_ok'])
                    macro['two_sided'] += int(x['two_sided'])
                    macro['unresolved'] += int(not x['resolved'])
            # Count each macro / selected step once. G13 is outside coverage.
            if x['e'] in (3,4) or x in local:
                signs += int(not x['sign_ok'])
                if MODE[d] == P:
                    ceiling = .01 if fresh or q=='HS2' else .02
                    vals = x['predicted']
                    if min(vals)*max(vals)<=0 or x['spread'] is None or x['spread']>ceiling:
                        scale_bad.append([i,x['e']])
                    if fresh:
                        smooth = max(smooth, x['spread'] or 0.)
                    else:
                        projected = max(projected, x['spread'] or 0.)
        if not local:
            band = [x for x in r['steps'] if x['resolved']]
            if d == H and band and any(x['philim_flips'] for x in band):
                lo, hi = min(x['fd'] for x in band), max(x['fd'] for x in band)
                r['band'] = [lo, hi]
                r['inside'] = all(lo <= x['predicted'][0] <= hi and x['sign_ok'] for x in band)
                r['status'] = 'kink_band' if r['inside'] else 'outside_band'
                if fresh:
                    (kink if r['inside'] else misses).append(i)
            else:
                r['status'] = 'no_plateau'
            continue
        errors = sorted(x['rel'] for x in local)
        r.update(max_local=errors[-1], median_local=errors[1],
                 status=status(errors[-1]<=limit and all(x['sign_ok'] for x in local)))
        if fresh:
            hits.append(i)
            peaks.append(errors[-1])
            medians.append(errors[1])
            if r['status']!='PASS':
                failed.append(i)
    passed = len(hits)-len(failed)
    coverage = len(hits)>=6 and min(hits)<=6<max(hits)
    median = statistics.median(peaks) if hits else None
    if d == OFF:
        local_ok = len(hits)>=11 and passed>=10 and median<=limit
    elif d == SPOT:
        local_ok = len(hits)==12 and passed>=10 and max(peaks)<=.10
    else:
        local_ok = not failed
    g13 = rows[13]
    ok = not signs and coverage and local_ok and g13['status']=='PASS'
    return dict(scorable=hits, failures=failed, local_passes=passed, max_local=max(peaks,default=None),
                median_over_directions=median, triple_medians_passing=sum(m<=limit for m in medians),
                kink_band=kink, outside_band=misses, macro=macro, signs=signs, gradient13=g13,
                status=('experimental' if not signs else 'FAIL') if d==H else status(ok),
                scale_spread=smooth, gradient13_spread=projected, scale_failures=scale_bad)


def score_fd(d, protocol):
    center, raw = endpoints(d)
    selected = {q:{i:eligible(raw, i if i<=12 else 13+j, j) for i in range(1,14)}
                for j,q in enumerate(OBS)}
    pred = {(i,e):(g,drop) for i,e,g,drop in predictions(d, protocol, raw, center)}
    out = {}
    for j,q in enumerate(OBS):
        rows = selected[q]
        for i,r in rows.items():
            idx = i if i<=12 else 13+j
            for x in r['steps']:
                e = x['e']
                g, drop = pred[idx,e]
                vals = g[q]
                x.update(predicted=vals, spread=(max(vals)-min(vals))/abs(vals[0]) if vals[0] else None,
                         minus=raw[idx,e,-1]['loss'][j], center=center['loss'][j], plus=raw[idx,e,1]['loss'][j])
                if d==SURF and q=='HS':
                    x['drop_xy'] = drop
        out[q] = evaluate(d,q,rows)
        controls = {}
        if d in (SURF, SPOT):
            for fault in ([1.15] if d==SPOT else [1.05]+(['drop_xy'] if q=='HS' else [])):
                red = evaluate(d,q,copy.deepcopy(rows),fault)
                controls[str(fault)] = {k:red[k] for k in ('status','failures','max_local','signs')}
        out[q]['mutants'] = controls
    path = OUT/(d+'.fd.json')
    save(path,selected)
    common = set(out['HS']['scorable']) & set(out['HS2']['scorable'])
    good = len(common)>=6 and min(common)<=6<max(common) and all(x['status']=='PASS' for x in out.values())
    state = status(good) if d!=H else ('experimental' if all(not x['signs'] for x in out.values()) else 'FAIL')
    return dict(K=K[d], mode=MODE[d], status=state, both=sorted(common), observables=out,
                swap_digest_mismatches=sum(x['events']['swap_digest']!=x['events']['limit_up'][3] for x in raw.values()),
                experimental=d==H, center=center, all_windows=str(path.relative_to(R)), g13_rn32_equal=True)


def growth(d):
    result = {}
    for q in OBS:
        r = arm(d, q, MODE[d])
        need(r['qty'] == q and r['terminal_norm'] == r['norms'][0]>0 and len(r['norms']) == 5*K[d]
             and r['weighted'] == max(r['norms']) and r['raw'] > 0 and
             [v[0] for v in r['increments']] == list(range(K[d],0,-1)), 'G4 endpoints')
        ratio = r['weighted']/r['terminal_norm']
        # First three primal passes are the most distant reverse terms.
        tail = sum(x[1] for x in r['increments'][-3:])/math.hypot(*r['depth'])
        result[q] = dict(status=status(ratio<=1.e6), ratio=ratio, oldest_three_relative_l2_sum=tail,
                         **{key:r[key] for key in ('mode','K','raw','weighted','terminal_norm','norms','floor_bar',
                             'increments','DCTA','DIA','WCAP7','n_delta_nonfinite','n_delta_clamped','max_ratio',
                             'shifted','blocks','bypassed','limiter','rescale')})
    return result


def same(x, y, keys):
    return all(x[k] == y[k] for k in keys)


def dot(a, b):
    s = max(a[1], b[1])
    need(s>0 and math.isfinite(s), 'dead dot')
    return [a[0], b[0], s, abs(a[0]-b[0])/s]


def implicit(d, fd):
    z = arm(d, 'Zj', scale=0, audit=True)
    raw = arm(d, 'Bj', D, audit=True)
    zb = arm(d, 'Zbar', scale=0, audit=True)
    b = arm(d, 'Bbar' if d in (SPOT,H) else 'HS', D, audit=d in (SPOT,H))
    tk, bk = ('state','dx','jv','legacy'), ('state','bar','params','depth','depth_bits','terminal')
    zr = same(z, raw, tk) and same(zb, b, bk)
    p = arm(d, 'Pj1')
    result = dict(K=K[d], mode=P, scale_zero_bits=0 if zr else 'mismatch')
    ok = zr
    if d == OFF:
        bits = same(p,raw,tk) and not p['shifted'] and all(same(arm(d,'P'+q), arm(d,q,D), bk) for q in OBS)
        result['off_bits'] = 0 if bits else 'mismatch'
        return dict(status=status(ok and bits), **result)
    for j,q in enumerate(OBS):
        v = arm(d, 'P'+q if d == SURF else q)
        need(v['qty']==q and v['scatter'] and min(v['limiter'],v['rescale'],v['shifted'],v['blocks'])>0, 'live P')
        pairs = []
        for i in range(8):
            t = arm(d, 'Pj'+str(i))
            need(t['id']==i and same(v,t,('state','shifted','shift_bits','n_delta_clamped','blocks',
                                         'bypassed','max_ratio','limiter','rescale')), 'P operands')
            pairs.append(dot(t['jv'][j], v['dots'][i]))
        live = sum(abs(a)>=.1*s for a,_,s,_ in pairs)
        worst = max(x[-1] for x in pairs)
        scatter = max(v['scatter_fields'])
        ok &= bool(live and worst<=1.e-14 and scatter<=1.e-12)
        result[q] = dict(pairs=pairs, live=live, maximum=worst, scatter=scatter)
        if d == SURF:
            anchor = arm(d, q, D)
            rel = abs(v['dots'][1][0]-anchor['dots'][1][0])/abs(anchor['dots'][1][0])
            result[q]['crest_relative'] = rel
            result[q]['depth_relative_l2'] = math.dist(v['depth'],anchor['depth'])/math.hypot(*anchor['depth'])
            ok &= rel<=1.e-5
        else:
            report = fd['observables'][q]
            result[q]['max_scale_spread'] = report['scale_spread']
            result[q]['scale_failures'] = report['scale_failures']
            result[q]['gradient13_spread'] = report['gradient13_spread']
            result[q]['scale_status'] = 'experimental' if d==H else status(not report['scale_failures'])
            if d!=H:
                ok &= not report['scale_failures']
    if d in (SPOT,H):
        crest = [arm(d, f'crest_{s}', scale=s) if s!=1 else p for s in (.25,.5,1,2)]
        need(all(c['state']==p['state'] and c['id']==1 for c in crest), 'scale probes')
        vals = [c['legacy'][3] for c in crest]
        spread = (max(vals)-min(vals))/abs(vals[2])
        result.update(crest_HS2=vals, crest_HS=[c['legacy'][4] for c in crest], crest_spread=spread)
        ok &= spread<=.01 and min(vals)*max(vals)>0
    return dict(status=status(ok), **result)


def mutants(fd):
    drops = fd[SURF]['observables']['HS']['mutants']['drop_xy']
    p = arm(SPOT, 'HS')
    dual = arm(SPOT, 'Pj1')
    rhs = arm(SPOT, 'no_rhs', fault=1)
    old = arm(SPOT, 'no_old', fault=2)
    xp = arm(SPOT, 'shift_xp', fault=3)
    residual = {'no_rhs':dot(rhs['jv'][0],p['dots'][1])[-1], 'no_old':dot(dual['jv'][0],old['dots'][1])[-1],
                'shifted_xp':dot(dual['jv'][0],xp['dots'][1])[-1]}
    denied = [read('deny_'+op,d) for d in (SPOT,H) for op in ('jvp','vjp')]
    profiles = [read(x) for x in ('r2_admit','r2_prod_admit','r2_leak')]
    scaled = {d:{q:fd[d]['observables'][q]['mutants'][factor] for q in OBS}
              for d,factor in ((SURF,'1.05'),(SPOT,'1.15'))}
    killed = {'x1.05':all(x['status']=='FAIL' for x in scaled[SURF].values()),
              'x1.15':all(x['status']=='FAIL' for x in scaled[SPOT].values()),
              'drop_xy':drops['status']=='FAIL' and bool(drops['failures']),
              'swap_sites':fd[SURF]['swap_digest_mismatches']>0,
              'flip_D':read('flip',SPOT)['refusal']=='negative DIA shift' and read('flip',SPOT)['gradient_bytes']==0,
              **{name:value>1.e-14 for name,value in residual.items()}}
    killed['disabled_certificate'] = (
          all(x['refusal']=='SWG_ADJ_E_UNSTABLE' and x['gradient_bytes']==0 for x in denied)
          and [x['profile'] for x in profiles]==['strict','prod','strict'] and
          [x['leak_mutant'] for x in profiles]==[0,0,3] and all(x['refused']==x['admitted']==9 for x in profiles))
    return dict(status=status(len(killed)==9 and all(killed.values())), killed=killed,
                dropped_gx_gy=drops, scaled=scaled, swap_equal_count='rejected by ordered digest',
                admission=profiles, wind_refusals=denied, g2_residuals=residual, flip=read('flip',SPOT))


def stage_a():
    pairs = [read('pair'+str(i), SURF) for i in range(8)]
    need(all(r['pair']==i and r['edges_checked']>0 and r['boundary_edges']>0 and r['positive_predictor_uses']>0
             and not r['mismatch'] and r['scatter_rel_inf']<=1.e-12 for i,r in enumerate(pairs)), 'pull')
    maxima = {}
    for name in ('sweep','iteration','full'):
        dots = [r[name] for r in pairs]
        maxima[name] = max(v[-1] for v in dots)
        need(maxima[name]<=1.e-8 and all(s>0 and abs(x-y)/s==e for x,y,s,e in dots)
             and any(abs(x)>=.1*s for x,y,s,_ in dots), name)
    local = {d:read('local',d) for d in K}
    sources = {d:read('sources',d) for d in (SPOT,H)}
    for d, r in local.items():
        need(r['guard_kill']==1 and r['negative_factor'] and r['implicit_mutant']>1.e-10
             and r['early_publish_mutant']>1.e-10, 'local mutants')
        for k in ('Thomas','RESCALE','SOLPRE','FRABRE','KSCIP1','cold_visit','warm_visit','EMAX'):
            if k!='EMAX' or d==SURF:
                need(r[k]['pairs']>=8 and r[k]['live'] and r[k]['max']<=1.e-10, k)
    names = ('DCTA','WCAP7','SWIND5','PRECOR','WINDP2_WNDPAR_WINDP3')
    for s in sources.values():
        need(all(s[k]['max']<=1.e-10 and s[k]['pairs']>=8 and s[k]['live'] for k in names), 'stage B')
    return dict(status='PASS', maxima=maxima, pairs=pairs, local=local, sources=sources,
                stage_B='5/5', scatter=max(r['scatter_rel_inf'] for r in pairs))


def cuda():
    r = read('witness', frozen=True)
    log = (R/'logs/ptxas').read_text()
    arch = 'sm_'+os.environ['SWG_CUDA_ARCH']
    need(log.count('0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads')==2
         and log.count("for '"+arch+"'")==2, 'spills')
    for tool,needle in (('memcheck','ERROR SUMMARY: 0 errors'),
                        ('racecheck','RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)')):
        m = read(tool, frozen=True)
        need(m['mode']==P and m['max_relative_L2']==r['max_relative_L2'] and
             m['bit_diffs']==m['pivot_guards']==0 and needle in (R/'logs'/(tool+'.san')).read_text(),tool)
    need(r['mode']==P and r['shifted_blocks']>0 and r['permutations']==20 and
         r['bit_diffs']==r['pivot_guards']==0 and min(r[k] for k in
            ('BSBT','SORDUP','boundary_edges','boundary_cg_l1','positive_predictor'))>0 and
         r['max_relative_L2']<=5.e-5 and r['max_dot_error']<=5.e-5 and r['min_cos']>=.999,'R5-P')
    plans = {}
    for d,n,shape in ((H,1,[99,89,36,32]),('sizing',8,[100,100,36,32])):
        v = read(d+'.plan', frozen=True)
        need(v['shape']==shape and v['B']==v['G']==n and v['K']==18 and v['c']==3
             and v['total_bytes']==v['forward_bytes']+v['arena_bytes']<=11<<30
             and v['free_at_peak']<v['free_after_forward'] and v['free_at_peak']<v['free_after_release'], d)
        plans[d] = v
    return (dict(status='PASS',scope='recorded transport subgraph, frozen sources and limiter coefficients',
                 spills=0,memcheck=0,racecheck=0,**r),dict(status='PASS',plans=plans))


def frozen_inputs():
    path = DEST.with_name('s0_r2_summary.json')
    need(digest(path)==R2_SHA, 'R2 receipt')
    old = load_strict(path)
    need(old['commit']==BASE and old['direction_sha256']==LOCK and old['adr_sha256']==FROZEN, 'parent')
    for name,h in old['artifacts'].items():
        need(digest(R/name)==h, name)
    for name,h in old['builds'].items():
        if name.startswith('gpu/') or name=='strict/host/swangpu':
            need(digest(B/name)==h, name)
    need(sum(name.endswith('.jsonl') for name in old['artifacts'])==32, 'FD inventory')
    return old


def main():
    DEST.unlink(missing_ok=True)
    CPU.mkdir(parents=True, exist_ok=True)
    run_r2.PROOF = CPU
    protocol = locked()
    need(digest(DEST.with_name('s0_derisk_summary.json')) == LEGACY and digest(REF)==PIN, 'pins')
    adr = subprocess.check_output(['git','show',protocol['adr']+':docs/adr/ADR-0009-differentiable-swan.md'])
    need(hashlib.sha256(adr).hexdigest()==FROZEN, 'amendment')
    need(not subprocess.check_output(['git','diff','--name-only','main','--','src/phys','src/point','src/batch',
                                      'host','features.yaml','VERSION','CMakeLists.txt']), 'outside lane')
    amended = subprocess.check_output(['git','show',ADR+':docs/adr/ADR-0009-differentiable-swan.md'])
    need(hashlib.sha256(amended).hexdigest()==AMENDED, '§5.2')
    old = frozen_inputs()
    if sys.argv[1:]:
        need(len(sys.argv)==3 and sys.argv[1]=='cpu' and 1<=int(sys.argv[2])<=len(os.sched_getaffinity(0)), 'cpu N')
        run_r2.measure_cpu(int(sys.argv[2]))
        return
    jobs = run_r2.cpu_jobs()
    for name,_,_ in jobs:
        read(name)
    pre = (OUT/'pre_critic').read_text().splitlines()[-1]
    need(pre.startswith('pre_critic PASS '),'pre-critic')
    result = dict(schema='swg-s0-r2b-1', commit=BUILD, oracle_sha256=PIN, legacy_sha256=LEGACY,
                  r2_sha256=R2_SHA, frozen_build=BASE, cpu_jobs=len(jobs), gpu_runs=0,
                  frozen_evidence='R2 native/observed FD, normalized vector sources, R5-P, R6, oracle fixtures',
                  adr_commit=ADR, original_adr_sha256=FROZEN, prospective_G5_lite='pending on both surf decks',
                  selector='minimum FD range/abs(median), finest tie. Macro signs at e=3,4. G13 separate.',
                  evidence='[M]', architecture='sm_'+os.environ['SWG_CUDA_ARCH'], pre_critic=pre,
                  profile='strict', direction_sha256=LOCK, directions=protocol, adr_sha256=AMENDED,
                  semantics='B executed finite-K. P frozen DIA defect correction, finite-K projection bias possible.',
                  g4_increments=['reverse k','depth L2','crest','gamma','cf'],
                  g4_census=['floor/zero','live','min_positive_live'],
                  control_schema='Per sign vs center [added,removed,first_address,ordered_digest]. See ordered.h.',
                  scorer=digest(Path(__file__)))
    result['R1'] = {d:replay(d) for d in K}
    result['R4'] = stage_a()
    result['R5-P'],result['R6'] = cuda()
    result['G4'] = {d:growth(d) for d in K}
    result['R3_discrete'] = {d:anchored(d) for d in K}
    result['unit'] = read('unit',SPOT)
    need(result['unit']['max_error']<=1.e-6 and result['unit']['surrogate_error']<=1.e-6 and
         result['unit']['positive_shifts'] and result['unit']['rejected']==3, 'point FD')
    result['R2'] = fd = {d:score_fd(d,protocol) for d in K}
    result['R3_implicit'] = {d:implicit(d,fd[d]) for d in K}
    result['mutants'] = mutants(fd)
    for d in K:
        print(d, 'R2', fd[d]['status'], 'HS/HS2', [(len(v['scorable']),v['max_local'],v['macro'])
              for v in fd[d]['observables'].values()], 'R3',result['R3_discrete'][d]['status'],
              result['R3_implicit'][d]['status'], 'G4', max(x['ratio'] for x in result['G4'][d].values()))
    required = [SURF, OFF, SPOT]
    green = (all(x['status']=='PASS' for v in result['G4'].values() for x in v.values())
             and all(x['status']=='PASS' for x in result['R3_discrete'].values())
             and result['mutants']['status']=='PASS')
    stable = all(fd[d]['status']=='PASS' for d in required[:2])
    full = all(x['status']=='PASS' for x in result['R3_implicit'].values()) and fd[SPOT]['status']=='PASS'
    covered = fd[H]['experimental'] and fd[H]['status']=='experimental'
    macros = [x['macro'] for deck in fd.values() for x in deck['observables'].values()]
    result['macro'] = {key:sum(m[key] for m in macros) for key in macros[0]}
    need(result['macro']['tested']==192, 'macro coverage')
    result['status'] = status(green and stable and full and covered)
    result['decision'] = (DECISION if result['status']=='PASS'
                          else 'GO-STAGED candidate' if green and stable and not full else 'NO-GO')
    result['builds'] = {str(p.relative_to(B)):digest(p) for p in
        [B/'strict'/n for n in ('s0_replay','s0_reverse','s0_sources','r2_cpu','r2_probe','r2_local','r2_dia_fd',
                                'r2_admit','r2_prod_admit','r2_leak','libswgcore.a','host/swangpu')]+
        [B/'gpu'/n for n in ('r2_native','r2_observed','s0_witness','libswgcore.a')]}
    paths = [CPU/(name+'.json') for name,_,_ in jobs]+[OUT/'pre_critic']
    paths += [OUT/(d+suffix) for d in K for suffix in ('.fd.json','.anc.json')]
    result['artifacts'] = {**old['artifacts'], **{str(p.relative_to(R)):digest(p) for p in sorted(paths)}}
    need(frozen_inputs()==old, 'input drift')
    save(DEST,result)
    print(result['status'],result['decision'],digest(DEST))
    need(result['status']=='PASS', 'S0-R2b')


if __name__ == '__main__':
    main()
