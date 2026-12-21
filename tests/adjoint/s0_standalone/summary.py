"""Bind S0 artifacts to their exact input, control and build records.
Run after the native, Phase 0, anchored, CPU VJP and CUDA witness gates."""
from collections import Counter
import math
import os
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent/'tangent'))
sys.path.insert(0, str(HERE.parent/'stage_a'))
from compare import TRUTH, PIN, SUPPLEMENT, digest, tally, p2, supplemental
from anchored import ROOT, DECKS, QTY, anchored, err, require, write, load_strict
from verify import check as verify_depth
from swg_evidence import loads_jsonl_strict

E = ROOT/'receipts'
B = ROOT/'build'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=PROJECT, text=True).strip()


def status(ok):
    return 'PASS' if ok else 'FAIL'


def replay():
    results = {}
    for d, k in DECKS.items():
        native = load_strict(E/f'{d}.oracle.json')
        r = load_strict(E/f'{d}.r1.json')
        hot = native['hot']
        ok = (native['oracle'] == PIN and native['deck'] == d and len(hot) == 2 and hot[0] == hot[1]
              and native['capsule'] == digest(ROOT/f'{d}.0001.swgc') and r['K'] == k
              and r['prefixes'] == [1, 2, k] and r['sweeps'] == 4*k and r['replay_mismatch'] == 0
              and r['compared_per_path'] > 0 and r['visits'] > 0 and r['tables_checked'] > 0
              and r['ncols'] >= 6 and r['W'] > 0 and not any(r['trace']['counters'][:4])
              and r['tampers_rejected'] == 2)
        results[d] = dict(status=status(ok), oracle=native, **r)
    return dict(status=status(all(r['status']=='PASS' for r in results.values())),
                decks=results, paths=['two-endpoint','continuous'])


def fp32():
    src = load_strict(TRUTH)
    require(src['oracle_sha256'] == PIN and src['fp_profile'] == 'strict', 'Phase 0')
    h = digest(TRUTH)
    out = {}
    for deck in DECKS:
        ref, aux = [load_strict(E/f'{deck}.{mode}.json') for mode in ('p2', 'supplemental')]
        require(ref['source'] == aux['source'] == h and len(ref['directions']) == 6 and
                set(aux['directions']) == set(map(str, SUPPLEMENT)), 'incomplete or stale FD')
        # Replay the scoring decisions from raw endpoints and the exact Phase 0 vector.
        with redirect_stdout(StringIO()):
            for record, fn in ((ref,p2),(aux,supplemental)):
                raw=fn(deck,src)
                require(record['directions']==raw and
                        record['counts']=={q:tally(raw,q) for q in QTY},'FD rescore drift')
        angles = aux['directions']
        cnt = {q:tally(angles, q) for q in QTY}
        stats = {q:dict(numerical=sum(any(w['plateau'] for w in d['windows'].get(q, []))
                                    for d in angles.values()), **cnt[q]) for q in QTY}
        veto = {}
        for ds, expected in ((ref['directions'], 6), (angles, 14)):
            veto[str(expected)] = dict(Counter(flag for r in ds.values()
                                               for step in r['steps'] for flag in step['flags']))
            for a in ds.values():
                require(len(a['steps']) == expected and len(a['growth']) == DECKS[deck], 'FD shape')
                for q, wins in a['windows'].items():
                    require(len(wins) == expected-2, 'missing triples')
                    for j, w in enumerate(wins):
                        if not w['eligible']:
                            continue
                        require(w['plateau'] and all(not row['flags'] and len(row['ordered']) == 2
                                for row in a['steps'][j:j+3]), 'untraced window')
                        require(w['passed'] == (max(w['errors']) <= (.05 if q=='DISSURF' else .03)),
                                'threshold drift')
        classes = {'uniform' if i=='0' else 'gaussian' if int(i)<4 else 'point' for i in cnt['HS']['passed']}
        hs = len(cnt['HS']['passed'])>=3 and len(classes)>=2 and cnt['HS']['passed']==cnt['HS']['eligible']
        ds = len(cnt['DISSURF']['passed'])>=2 and cnt['DISSURF']['passed']==cnt['DISSURF']['eligible']
        growth = {i:r['growth'] for i, r in angles.items()}
        peak = max(max(row) for row in growth.values())
        out[deck] = dict(phase0=src['decks'][deck]['P2']['fixed'], phase0_agreement=ref['counts'],
                         jump_veto_counts_by_scan_length=veto,
                         full_grid=stats, HS=status(hs), DISSURF=status(ds) if src['decks'][deck]['DISSURF']
                         or deck=='m1b_surf' else 'UNKNOWN', peak_tangent=peak, tangent_growth=growth,
                         status=status(hs and (ds or deck=='haringvliet01') and peak<=1.e6))
    short=[name for name,r in out.items() if len(r['full_grid']['HS']['eligible'])<3]
    return dict(status=status(all(r['status']=='PASS' for r in out.values())), decks=out,
                insufficient_HS_directions=short, coverage='INCOMPLETE' if short else 'REVIEW_COUNTS',
                phase0_sha256=h, phase0_commit=src['commit'], numerical_P2=src['numerical_P2'],
                phase0_counter_screen=src['counter_screen'], oracle_sha256=src['oracle_sha256'],
                protocol='Fixed K. P2 uses its own six steps. Native 12 directions at 2^-3..2^-16. '
                         'Jump veto and ordered control comparison, 32 ULP and 5% plateau. '
                         'HS and HS2 scored separately. A direction requires all eligible triples to agree.',
                source=str(TRUTH))


def anchor():
    out = {}
    for deck in DECKS:
        r = anchored(deck)
        require(load_strict(E/f'{deck}.r3.json') == r, 'stale anchored receipt')
        prefix='' if deck=='m1b_surf' else deck+'.'
        local=load_strict(E/f'{prefix}local.json')
        def compact(scope):
            result = {}
            for q, entry in r[scope].items():
                rows = entry.get('rows', [])
                if rows:
                    vjp=local['local_vjp'][QTY.index(q)] if scope=='local' else (
                        load_strict(E/f'{deck}.{q}.depth.json')['directions'][1][0])
                    limit=1.e-6 if scope=='local' else 1.e-4
                    wins=[]
                    for j in range(len(rows)-2):
                        block=rows[j:j+3]
                        if not all(row['valid'] for row in block):
                            continue
                        errors=[err(row['fd'],vjp) for row in block]
                        remainders=[max(abs(x+s*2.**-row['exponent']*(entry['tangent']-vjp))
                                        for x,s in zip(row['signed_remainders'],(1,-1))) for row in block]
                        if max(errors)<=limit and remainders[0]>remainders[1]>remainders[2]:
                            wins.append([max(errors),block[0]['exponent']])
                    direct=dict(value=vjp, best=min(wins) if wins else None, status=status(bool(vjp and wins)),
                                tangent_error=err(vjp,entry['tangent']))
                else:
                    direct=None
                result[q] = dict(status=entry['status'], best_error_and_first_exponent=entry.get('best'),
                                 hand_vjp=direct,
                                 invalid_exponents=[x['exponent'] for x in rows if not x['valid']],
                                 smallest_step=rows[-1] if rows else None, tangent=entry.get('tangent'))
            return result
        out[deck] = dict(status=r['status'], local=compact('local'), full=compact('loss'))
        for subset in ('local','full'):
            if any(row['hand_vjp'] and row['hand_vjp']['status']=='FAIL' for row in out[deck][subset].values()):
                out[deck]['status']='FAIL'
    diagnostic = {}
    for step in (16, 24):
        diag=load_strict(E/f'diagnose{step}.json')
        diagnostic[str(step)]=dict(first_invalid=diag['first_invalid'],last_finite=diag['sweeps'][-1])
    small = anchored('haringvliet01', range(28,31))
    diagnostic['outside_registered_range'] = small['loss']
    diagnostic['sparse_probe'] = anchored('haringvliet01', direction=6)['loss']
    return dict(status=status(all(r['status']=='PASS' for r in out.values())), decks=out,
                exponents=[8,24], primary='crest Gaussian', diagnostic_only=diagnostic)


def reverse():
    local=load_strict(E/'local.json')
    pairs=[load_strict(E/f'pair{i}.json') for i in range(8)]
    def verified(r):
        return r['pairs']>=8 and r['live']>0 and r['max']<=1.e-10
    check=('Thomas','RESCALE','SOLPRE','FRABRE','KSCIP1','cold_visit','warm_visit','EMAX')
    ok=all(verified(local[q]) for q in check)
    ok &= (local['guard_kill']==1 and local['negative_factor']>0 and local['implicit_mutant']>1.e-10
           and local['early_publish_mutant']>1.e-10 and pairs[1]['drop_xy'][3]>1.e-8)
    for i,r in enumerate(pairs):
        ok &= (r['pair']==i and r['K']==15 and r['edges_checked']>0 and r['boundary_edges']>0
               and r['positive_predictor_uses']>0 and r['mismatch']==0 and r['scatter_rel_inf']<=1.e-12)
    maxima={}
    for q in ('sweep','iteration','full'):
        dots=[r[q] for r in pairs]
        maxima[q]=max(row[3] for row in dots)
        ok &= all(s>0 and e==abs(x-y)/s and e<=1.e-8 for x,y,s,e in dots)
        ok &= any(abs(x)>=.1*s for x,y,s,e in dots)
    stages=('DCTA','WCAP7','SWIND5','PRECOR','WINDP2_WNDPAR_WINDP3')
    sources={name:load_strict(E/f'{name}.sources.json') for name in list(DECKS)[1:]}
    passes=sum(all(verified(r[q]) for r in sources.values()) for q in stages)
    extra={name:load_strict(E/f'{name}.depth_check.json') for name in DECKS}
    for deck,checks in extra.items():
        require(checks=={q:verify_depth(deck,q) for q in QTY
                          if q!='DISSURF' or deck!='haringvliet01'},'stale depth VJP')
    visits={name:load_strict(E/f'{name}.local.json') for name in list(DECKS)[1:]}
    audit=load_strict(E/'audit.json')
    require(len(audit['cuts'])==60 and audit['max_visit']<=1.e-10 and audit['max_cut']<=1.e-8, 'audit')
    peak=max(max(r['reverse_norm']) for deck in extra.values() for r in deck.values())
    return dict(status=status(ok), scope='Stage A',local=local, pairs=pairs, maxima=maxima,
                scatter_max=max(r['scatter_rel_inf'] for r in pairs), stage_B_blocks=sources,
                stage_B_passed=passes,stage_B_tested=len(stages),extra_depth_VJP=extra,
                largest_raw_state_cotangent=peak,extra_visits=visits,surfspot_sweep_cuts=audit,
                norm_detail='Raw reverse infinity norm, no rescaling. See R2 for normalized tangent growth.')


def witness():
    r=load_strict(E/'m1b_surf.run.json')
    log=(ROOT/'logs/ptxas').read_text()
    clean=log.count('0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads')==2
    require(log.count("for 'sm_"+os.environ['SWG_CUDA_ARCH']+"'")==2, 'ptxas architecture')
    san={}
    for tool,needle in (('memcheck','ERROR SUMMARY: 0 errors'),
                        ('racecheck','RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)')):
        m=load_strict(E/f'{tool}.json')
        require(m['build']==r['build'] and m['max_relative_L2']==r['max_relative_L2'] and
                m['bit_diffs']==m['pivot_guards']==0 and needle in (ROOT/'logs'/tool).read_text(),tool)
        san[tool]=0
    ok=(r['bit_diffs']==r['pivot_guards']==0 and r['permutations']==20 and clean and
        r['max_relative_L2']<=5.e-5 and r['max_dot_error']<=5.e-5 and r['min_cos']>=.999
        and min(r[k] for k in ('BSBT','SORDUP','boundary_edges','boundary_cg_l1','positive_predictor'))>0)
    return dict(status=status(ok), scope='recorded transport subgraph, frozen source and limiter coefficients',
                stack_and_spill_bytes=0 if clean else None, sanitizer_errors=san, **r)


def allocation():
    out={}
    for name,n,shape in (('haringvliet01',1,[99,89,36,32]),('sizing',8,[100,100,36,32])):
        r=load_strict(E/f'{name}.plan.json')
        size=0
        for key,off,count in r['regions']:
            require(off==size and count>0, key)
            size+=(count+255)&~255
        ok=(r['shape']==shape and r['B']==r['G']==n and r['K']==18 and r['c']==3 and
            size==r['arena_bytes'] and r['forward_bytes']>0 and
            size+r['forward_bytes']==r['total_bytes']<=min(11<<30,r['device_bytes']) and
            r['free_after_forward']>=size and r['free_at_peak']<min(r['free_after_forward'],r['free_after_release']))
        out[name]=dict(status=status(ok),**r)
    return dict(status=status(all(d['status']=='PASS' for d in out.values())),plans=out)


def main():
    require(not git('status','--porcelain'), 'commit before scoring')
    require(not git('diff','--name-only','main','--','src/phys','src/point','src/batch','host',
                    'features.yaml','VERSION','CMakeLists.txt'), 'scope drift')
    commit=git('rev-parse','HEAD')
    result={'schema':'swg-s0-derisk-1','commit':commit,'oracle_sha256':PIN,'oracle_sha':'bbd80445',
            'oracle_variant':'serial','evidence':'[M]','architecture':'sm_'+os.environ['SWG_CUDA_ARCH'],
            'flags':['Release','-O3','-ffp-contract=off','-fno-fast-math','--fmad=false',
                     '-Xptxas=-v,-warn-spills,-warn-lmem-usage,-Werror'],
            'native_fd_build':loads_jsonl_strict((ROOT/'fd/m1b_surf.center.jsonl').read_text())[0]['build'],
            'builds':{},'sha256':{},
            'production_delta':{'launches':0,'storage_bytes':0,'transfer_bytes':0},
            'scope':'Cold stationary Cartesian S0 evidence only. No timing or production admission claim.'}
    for path in ('strict/s0_replay','strict/s0_probe','score/s0_probe','score/s0_forward_fd',
                 'score/s0_reverse','score/s0_sources','score/s0_depth','gpu/s0_forward_fd','gpu/s0_witness',
                 'score/s0_local','score/s0_audit','score/s0_diagnose',
                 'gpu/witness.o','gpu/libswgcore.a','score/libswgcore.a','strict/libswgcore.a'):
        result['builds'][path]=digest(B/path)
    if result['native_fd_build'].endswith('+dirty'):
        evidence=load_strict(E/'fd_reproduction.json')
        require(evidence['native_build']==result['native_fd_build'] and
                evidence['reproduction']==evidence['original']==result['builds']['gpu/s0_forward_fd'] and
                evidence['static_lib']==result['builds']['gpu/libswgcore.a'], 'unbound native FD build')
        result['native_fd_reproduction']=evidence
    for path in sorted([*E.glob('*.json'),*(ROOT/'fd').glob('*.jsonl'),*(ROOT/'probes').glob('*.json'),
                        *(ROOT/'trace').glob('*.json'),*(ROOT.glob('*.swgc')),
                        *(ROOT/'logs'/x for x in ('memcheck','racecheck','ptxas'))]):
        if path.name!='s0_derisk_summary.json':
            result['sha256'][str(path.relative_to(ROOT))]=digest(path)
    for n,fun in enumerate((replay,fp32,anchor,reverse,witness,allocation),1):
        try:
            r=fun()
        except (ValueError, KeyError, TypeError, OSError, IndexError, ArithmeticError) as e:
            r=dict(status='UNKNOWN',reason=str(e))
        result[f'R{n}']=r
        print(f'R{n}',r['status'],r.get('reason',''))
    states=[result[f'R{n}']['status'] for n in range(1,7)]
    if states==['PASS']*6:
        decision='GO-STAGED'
    elif result['R2'].get('numerical_P2')=='FAIL' and result['R3']['status']=='PASS':
        decision='PIVOT'
    else:
        decision='NO-GO'
    result['recommendation']=decision
    result['evidence_build_commits']={
        short:git('rev-parse',short+'^{commit}') for short in sorted(set(
            [result['native_fd_build'].split('+')[0]]+
            [load_strict(p)['build'] for p in (E/'local.json',E/'pair1.json',E/'haringvliet01.sources.json',
             E/'haringvliet01.HS.depth.json',E/'m1b_surf.run.json',E/'m1b_surf.r1.json',
             ROOT/'probes/m1b_surf.1.tan.json')]))}
    result['blockers']={}
    if result['R2']['status']=='FAIL':
        result['blockers']['R2']='Insufficient jump-clean coverage' if result['R2']['insufficient_HS_directions'] else 'G3b gate failed'
    if result['R3']['status']=='FAIL':
        result['blockers']['R3']={'missed_registered_grid':[d for d,r in result['R3']['decks'].items()
                                                          if r['status']=='FAIL'],
                                  'interpretation':'No qualifying consecutive triple. Smaller steps are diagnostic only.'}
    result['missing_evidence']=[f'R{i}' for i,x in enumerate(states,1) if x=='UNKNOWN']
    result['promotion']=False
    write('s0_derisk_summary.json',result)
    require(load_strict(E/'s0_derisk_summary.json')==result,'strict round trip')
    print(commit,decision)
    if 'UNKNOWN' in states:
        sys.exit(2)


if __name__ == '__main__':
    main()
