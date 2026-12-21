"""Resumable S0-R2 measurements. Run via r2.sh on a clean HEAD."""
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]/'lib'))
from swg_evidence import load_strict, loads_jsonl_strict
from lock_r2 import K, SURF, SPOT, OFF, H, LANE, R, freeze, digest, geometry, need, vector, encode

B = LANE/'build'
PROOF = R/'proof'
BUILD = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
LOCK = '9462cd8b97a66dcfb902304a2241fcecfc280c6791d2fc6a864d842f1a86cb4e'
GPU = Path(os.environ['SWG_ROOT_MAIN'])/'scripts/gpu_run.sh'
OBS = ('HS', 'HS2')
MODE = {SURF: 'discrete', OFF: 'discrete', SPOT: 'dia_implicit', H: 'dia_implicit'}


def capsule(d):
    return (R if d == OFF else LANE)/(d+'.0001.swgc')


def locked():
    path = R/'directions.json'
    need(path.read_bytes() == freeze() and digest(path) == LOCK, 'direction lock')
    need(not subprocess.check_output(['git', 'status', '--porcelain']), 'dirty')
    return load_strict(path)


def gpu(cmd):
    return ['setsid', '-w', GPU, '--label', 'diff-s0-derisk', '--', 'nice', '-n', '19',
            'taskset', '-c', os.environ['SWG_CPUS'], 'timeout', '1600', *cmd]


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')
    tmp.replace(path)


def execute(name, cmd, device=False, multi=False, reject=''):
    need(not (LANE.parent/'PAUSE').exists(), 'pause')
    path = PROOF/(name+('.jsonl' if multi else '.json'))
    log = R/'logs'/name
    if path.exists():
        records = loads_jsonl_strict(path.read_text()) if multi else [load_strict(path)]
        if records and all(x['build'] in (BUILD, BUILD[:12]) for x in records):
            return
    path.unlink(missing_ok=True)
    tmp = path.with_suffix('.tmp')
    print('start', name, flush=True)
    with tmp.open('wb') as out, log.open('wb') as err:
        rc = subprocess.run(gpu(cmd) if device else ['timeout', '900', *cmd],
                            stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=8900).returncode
    if reject:
        need(rc == 2 and reject in log.read_text() and not tmp.stat().st_size, name)
        tmp.unlink()
        save(path, dict(build=BUILD, refusal=reject, gradient_bytes=0))
    else:
        need(rc == 0, (name, log.read_text()[-500:]))
        records = loads_jsonl_strict(tmp.read_text()) if multi else [load_strict(tmp)]
        need(records and all(x['build'] in (BUILD, BUILD[:12]) for x in records), name)
        tmp.replace(path)
    print('done', name, flush=True)


def cpu_jobs():
    jobs = []
    def add(d, tag, binary, *args, **kw):
        jobs.append((d+'.'+tag, [B/'strict'/binary, capsule(d), *map(str, args)], kw))

    def arm(d, tag, q, scale=1, mode='dia_implicit', op='vjp', fault=0, **kw):
        add(d, tag, 'r2_cpu', K[d], mode, scale, op, q, fault, **kw)

    for d in K:
        add(d, 'r1', 's0_replay')
        add(d, 'local', 'r2_local')
    for d in (SPOT, H):
        add(d, 'sources', 's0_sources')
        for action in ('vjp', 'jvp'):
            arm(d, 'deny_'+action, 'HS' if action == 'vjp' else 1, mode='discrete',
                op=action, reject='SWG_ADJ_E_UNSTABLE')
    for name in ('r2_admit', 'r2_prod_admit', 'r2_leak'):
        jobs.append((name, [B/'strict'/name], {}))
    add(SPOT, 'unit', 'r2_dia_fd')
    for q in OBS:
        for d in K:
            arm(d, q, q, mode=MODE[d], op='scatter' if d != OFF else 'vjp')
            if d in (SURF, OFF):
                arm(d, 'P'+q, q, op='scatter')
    for i in range(8):
        for d in (H, SPOT, SURF):
            arm(d, 'Pj'+str(i), i, op='jvp')
        add(SURF, 'pair'+str(i), 's0_reverse', i)
        if i == 1:
            for d in K:
                arm(d, 'Bj', 1, mode='discrete', op='raw')
                arm(d, 'Zj', 1, scale=0, op='jvp')
                arm(d, 'Zbar', 'HS', scale=0)
                if d == OFF:
                    arm(d, 'Pj1', 1, op='jvp')
                if d in (SPOT, H):
                    arm(d, 'Bbar', 'HS', mode='discrete', op='audit')
    for d in (SPOT, H):
        for scale in (.5, 2):
            for q in OBS:
                arm(d, f'{q}_{scale}', q, scale)
        for scale in (.25, .5, 2):
            arm(d, f'crest_{scale}', 1, scale, op='jvp')
    arm(SPOT, 'no_rhs', 1, op='jvp', fault=1)
    arm(SPOT, 'no_old', 'HS', fault=2)
    arm(SPOT, 'shift_xp', 'HS', fault=3)
    # A sign error is rejected at construction, before any solve.
    arm(SPOT, 'flip', 1, op='jvp', fault=4, reject='negative DIA shift')
    for d in K:
        for q in ('legacyHS', 'legacyHS2', 'DS'):
            if q != 'DS' or d in (SURF, SPOT):
                arm(d, q, q, mode='discrete', op='audit')
        add(d, 'tan', 'r2_probe', K[d], 1, 'tan')
    # Interleave the full ladder, including both signs of every invalid step.
    for e in range(30, 7, -1):
        for d in (H, SPOT, OFF, SURF):
            for sign in ('p', 'm'):
                add(d, sign+str(e), 'r2_probe', K[d], 1, ('-' if sign == 'm' else '')+f'0x1p-{e}')
    return jobs


def measure_cpu(workers):
    # Full reverse H tape ~2.4 GiB. Keep total resident estimate below 6 GiB.
    pending = cpu_jobs()
    active = {}
    errors = []
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        while pending or active:
            for job in pending.copy():
                if len(active) >= workers:
                    break
                name, cmd, kw = job
                large = cmd[0].name in ('r2_cpu', 's0_reverse') and 'jvp' not in cmd and 'raw' not in cmd
                weight = (2700 if name.startswith(H+'.') else 1350) if large else 630
                if sum(active.values())+weight <= 5950:
                    pending.remove(job)
                    active[pool.submit(execute, name, cmd, **kw)] = weight
            for future in concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED).done:
                del active[future]
                if future.exception():
                    errors.append(str(future.exception()))
                    print('FAIL', errors[-1], flush=True)
            need(not (LANE.parent/'PAUSE').exists(), 'pause')
    need(not errors, errors)


def directions(d, protocol, grad):
    nx, ny, grid, depth, wind, quad = geometry(capsule(d))
    need(quad == (0 if d == OFF else 2) and bool(wind) == (d != SURF), 'fixture controls')
    lock = protocol['decks'][d]
    need(lock['depth'] == hashlib.sha256(encode(depth)).hexdigest(), 'depth')
    if not grad:
        return [vector(depth, grid, nx, ny, row['center'], row['index'] <= 6) for row in lock['directions']]
    result = []
    for q in OBS:
        r = load_strict(PROOF/f'{d}.{q}.json')
        need(r['mode'] == MODE[d] and r['build'] == BUILD[:12] and r['K'] == K[d] and
             not r['audit_only'] and not r['fault'] and r['scale'] == 1, 'normalized VJP')
        vec = [x if j and depth[j] > .26 else 0. for j, x in enumerate(r['depth'])]
        norm = math.hypot(*vec)
        need(norm > 0 and math.isfinite(norm), 'zero gradient')
        result.append([x/norm for x in vec])
    return result


def fd(grad):
    protocol = locked()
    for d in K:
        with tempfile.TemporaryDirectory(dir=R) as work:
            paths = []
            for i, v in enumerate(directions(d, protocol, grad)):
                path = Path(work)/str(i)
                path.write_bytes(encode(v))
                paths.append(path)
                if not grad:
                    need(digest(path) == protocol['decks'][d]['directions'][i]['sha256'], d)
            if grad:
                save(PROOF/f'{d}.normalized.json', dict(build=BUILD, vectors=list(map(digest, paths))))
            for start in range(0, len(paths), 4):
                group = 'grad' if grad else str(start)
                for target in ('native', 'observed'):
                    name = f'{d}.{group}.{target}'
                    execute(name, [B/'gpu'/('r2_'+target), capsule(d), str(K[d]), *paths[start:start+4]],
                            device=True, multi=True)


def witness():
    exe = B/'gpu/s0_witness'
    for tool in ('memcheck', 'racecheck'):
        execute(tool, ['compute-sanitizer', '--tool', tool, '--error-exitcode', '83',
                       '--log-file', R/'logs'/(tool+'.san'), exe, capsule(SURF), 'dia_implicit', '1'], device=True)
    execute('witness', [exe, capsule(SURF), 'dia_implicit', '20'], device=True)
    for d, n in [(H, 1), ('sizing', 8)]:
        execute(d+'.plan', [exe, capsule(d), 'plan', str(n)], device=True)


if __name__ == '__main__':
    locked()
    cmd = sys.argv[1]
    if cmd == 'cpu':
        measure_cpu(int(sys.argv[2]))
    elif cmd in ('fresh', 'grad'):
        fd(cmd == 'grad')
    elif cmd == 'witness':
        witness()
    else:
        raise ValueError(cmd)
