"""Private real-forward falsifier. Run after sourcing scripts/host.sh via run.sh."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import BUILD, DATA, DECKS, E, HERE, PIN, ROOT, SERIAL, baseline, require, sha
from census import contraction, read_roi
from plateau import JUMP, KINK, MODES, direction, score
from probes import DIRECTIONS, Deck

OUT = DATA / 'receipts/phase0_p1_p2.json'
PARTS = DATA / 'progress'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def identity():
    require(not git('status', '--porcelain'), 'commit the runner before collecting evidence')
    require(not git('diff', '--name-only', 'main', '--', 'src/', 'host/', 'features.yaml', 'VERSION'), 'scope')
    require(sha(SERIAL) == PIN, 'wrong serial executable')
    head = git('rev-parse', 'HEAD')
    arch = os.environ['SWG_CUDA_ARCH']
    commands = E.load_strict(BUILD / 'compile_commands.json')
    cmd, = [c['command'] for c in commands if 'swgcore.dir/src/point/m1pos_exec_cuda.cu.o' in c['command']]
    require(all(x in cmd for x in ('--fmad=false', '-ffp-contract=off', f'code=[sm_{arch}]', head[:12]))
            and 'SWG_FP_PROFILE_PROD' not in cmd and '--use_fast_math' not in cmd, cmd)
    binaries = ['libswgcore.a', 'libswg_host.so', 'host/swangpu', 'batch_fp_tool', 'm1pos_lockstep', 'phase0_prefix']
    return dict(commit=head, oracle_sha256=PIN, oracle_variant='serial', arch='sm_'+arch, fp_profile='strict',
                build_type='Release', executor='queue:cta', binaries={p: sha(BUILD/p) for p in binaries},
                compile_commands_sha256=sha(BUILD/'compile_commands.json'),
                runner={p.name: sha(p) for p in HERE.iterdir() if p.suffix in ('.py', '.cpp', '.sh')})


def digest(obj):
    return hashlib.sha256(E.canonical_json_bytes(obj)).hexdigest()


def checkpoint(directory, deck, p1, index, key):
    # Directions are the restart unit. Rerun G1 and P1 before any reuse.
    path = PARTS / f'{deck.name}.{index}.json'
    if path.exists():
        r = E.load_strict(path)
        if r['key'] == key and r['digest'] == digest(r['result']):
            return r['result']
    result = direction(directory, deck, p1, index)
    E.atomic_dump_json(dict(key=key, result=result, digest=digest(result)), path, indent=None)
    return result


def collect(work, source):
    g1 = baseline(work)
    subprocess.run(['bash', 'scripts/agent/disk_check.sh'], cwd=ROOT, check=True)
    decks = {}
    for name in DECKS:
        d = work/name
        p1 = contraction(work, name, g1[name])
        deck = Deck(d/'cuda/start.0001.swgc', name)
        _, y = read_roi(d, 'natural')
        roi = deck.roi
        decks[name] = dict(G1=g1[name], P1=p1, K_stop=p1['K_stop'], MXC=deck.nx, MYC=deck.ny,
                           KGRPNT=deck.idx.tolist(), BOTLEV=deck.bot.tolist(), WLEV=deck.wlev.item(),
                           roi_nodes=roi.tolist(), HS=y[roi, 0].tolist(),
                           DISSURF=y[roi, 1].tolist() if name == DECKS[1] else None)
        print(name, 'P1', p1['PHILIM_at_stop'], p1['screens'], flush=True)
    subprocess.run(['bash', 'scripts/agent/disk_check.sh'], cwd=ROOT, check=True)
    for name, result in decks.items():
        d = work/name
        deck = Deck(d/'cuda/start.0001.swgc', name)
        data = {}
        for i, label in enumerate(DIRECTIONS):
            key = digest([source, name, label, g1[name]['capsule_sha256'], result['P1']])
            data[label] = checkpoint(d, deck, result['P1'], i, key)
            print(name, label, [(mode, data[label][mode]['HS2']['plateau_starts'],
                                 data[label][mode]['HS2']['no_jump_starts']) for mode in MODES], flush=True)
        result['directions'] = data
        result['P2'] = {mode: dict(numerical=score(data, mode), counter_screen=score(data, mode, 'counter_screen'))
                        for mode in MODES}
        result['verdict'] = result['P2']['fixed']['numerical']['verdict']
    return decks


def aggregate(decks, screen):
    states = [decks[n]['P2']['fixed'][screen]['verdict'] for n in DECKS]
    if states[:2] == ['FAIL', 'FAIL']:
        return 'FAIL'
    return 'PASS' if states == ['PASS']*3 else 'INCONCLUSIVE'


def main():
    require(not OUT.exists(), f'refusing to overwrite {OUT}')
    source = identity()
    OUT.parent.mkdir(exist_ok=True)
    PARTS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DATA, prefix='cases-') as td:
        decks = collect(Path(td), source)
    require(source == identity(), 'source changed during run')
    receipt = dict(**source, schema='swg-phase0-1', decks=decks, evidence='[M] strict CUDA cold forward',
                   numerical_P2=aggregate(decks, 'numerical'), counter_screen=aggregate(decks, 'counter_screen'),
                   conventions=dict(
                       nodes='zero-based x+y*MXC. KGRPNT[node] is k-1 (0 permanent dry). ROI baseline DEP>0.26 m.',
                       vectors='BOTLEV, v, delta_theta use compressed k-1 order including slot 0. Scalar v=[1].',
                       derivative='theta+/-=RN32(theta +/- h*v). denominator=FP64(plus)-FP64(minus) at unit peak. '
                                  'For exact secants apply J to delta_theta/denominator.',
                       loss='FP64 ROI sum. HS2=sum(HS**2), HS=sum(HS), DISSURF=sum(Ssurf), INRHOG=0.',
                       signal='abs(d)/(32*sum_sides sum_nodes abs(dloss/dY)*ulp32(Y))',
                       scoring='Overlapping triples numbered from zero in decreasing h. Max pairwise relative '
                               'difference normalized by max magnitude <=0.05, signal>1 throughout. Two of four '
                               'HS2 depth directions for deck PASS. Scalars excluded. FAIL requires all resolved '
                               'triples >0.10. Overall FAIL requires both surf decks to fail.',
                       scope='Numerical P2 is the falsifier only. counter_screen additionally vetoes observed jumps. '
                             'No G3b certification from counters. Missing ordered traces, CAD signs, RESCALE factor '
                             'sign and PHILIM qb threshold. Equal counts can conceal flips.',
                       jumps=list(JUMP)+['K', 'stop', 'wet_mask', 'kscip_deep', 'kscip_mid', 'kscip_shallow', 'sbot_on'],
                       kinks=list(KINK), counter_deltas='sparse cumulative [plus-minus, plus-center, minus-center]. '
                             'jump_flags also check per-iteration counts against center.',
                       P1='L2 on AC2 and wet HS. Relative=delta/current norm. rho=delta/previous delta. '
                          'Iteration 1 starts at cold entry. 3-pass screens use max of the two relative defects.'))
    # Publish only after a strict round trip. Hard-link installation is atomic and refuses overwrite.
    tmp = PARTS / 'complete.json'
    checksum = E.atomic_dump_json(receipt, tmp, indent=None)
    require(E.exact_equal(receipt, E.load_strict(tmp)), 'strict evidence round trip')
    subprocess.run([sys.executable, "-I", "-B", HERE/"selftest.py", tmp], check=True)
    tmp.chmod(0o444)
    os.link(tmp, OUT)
    tmp.unlink()
    for name in DECKS:
        for i in range(len(DIRECTIONS)):
            (PARTS / f'{name}.{i}.json').unlink()
    PARTS.rmdir()
    print(OUT, checksum, receipt['numerical_P2'], receipt['counter_screen'])


if __name__ == '__main__':
    main()
