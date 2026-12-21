"""Private ADR-0009 Phase 0. Run via run.sh with the lane's CPU set exported."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests/batch'), str(ROOT / 'tools/swgio')]
from gate_m2 import SENTINEL, caseman, load_mat5
from hotfile import read_hotfile
from tests.lib import swg_evidence as E

LANE = 'diff-phase0-census'
DATA = Path(os.environ['SWG_DATA']) / LANE
BUILD = DATA / 'build'
SERIAL = Path(os.environ['SWG_ROOT_MAIN']) / 'oracle/build/serial/swan.exe'
PIN = 'bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f'
DECKS = ('m1b_surf', 'm1b_roi_surfspot_a', 'haringvliet01')
sha = E.sha256_file


def require(ok, message):
    if not ok:
        raise ValueError(message)


def execute(directory, argv, gpu=False, **settings):
    env = {k: v for k, v in os.environ.items() if not k.startswith('SWG_') or k in
           ('SWG_ROOT_MAIN', 'SWG_DATA', 'SWG_ENV', 'SWG_CPUS', 'SWG_CPUS_TIMING',
            'SWG_CUDA_ARCH', 'SWG_GPU_LOCK_CMD', 'SWG_GPU_LOCK_FILE')}
    env.update(SWG_RUN_RECORD=str(directory / 'record.jsonl'), **settings)
    prefix = ['setsid', '-w', ROOT / 'scripts/gpu_run.sh', '--label', LANE, '--'] if gpu else []
    p = subprocess.run([*prefix, 'timeout', '300', *argv], cwd=directory, env=env,
                       stdin=subprocess.DEVNULL, capture_output=True)
    require(p.returncode == 0, (argv, p.returncode, p.stdout[-1800:], p.stderr[-1800:]))
    return p.stdout.decode('utf8', errors='replace')



def run_deck(work, name, gpu):
    src = ROOT / 'tests/cases' / name
    meta = E.load_strict(src / 'case.json')
    directory = work / name / ('cuda' if gpu else 'serial')
    directory.mkdir(parents=True)
    for target, path, digest in [('INPUT', src / 'INPUT.swn', meta['deck_sha256']),
                                 *((f['name'], ROOT / f['src'], f['sha256']) for f in meta['inputs'])]:
        require(sha(path) == digest, path)
        shutil.copyfile(path, directory / target)
    if gpu:
        execute(directory, [BUILD / 'host/swangpu'], True, SWG_BACKEND='cuda', SWG_FALLBACK='none',
                SWG_CAPSULE=str(directory / 'start'), SWG_CAPSULE_MAX='1')
    else:
        require(sha(SERIAL) == PIN, 'serial oracle pin')
        execute(directory, [SERIAL])
    require((directory / 'norm_end').is_file(), directory)
    return meta


def compare(work, name, meta):
    ref, gpu = (work / name / sub for sub in ('serial', 'cuda'))
    records = E.loads_jsonl_strict((gpu / "record.jsonl").read_text())
    dispatch, = [r for r in records if r["type"] == "dispatch"]
    run, = [r for r in records if r["type"] == "run"]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    require(run["libswg"] == head[:12] and run["fp_profile"] == "strict", run)
    require(dispatch['gpu_admitted'] is True and E.exact_equal(dispatch['advance_status'], 0)
            and dispatch['backend'] == 'cuda' and dispatch['binary'] == 'release'
            and dispatch['fp_profile'] == 'strict' and dispatch['admission'] == 'gpu-validated', dispatch)
    outputs = {}
    for filename, pin in meta['reference']['outputs'].items():
        a, b = ref / filename, gpu / filename
        digest = sha(a)
        require(a.stat().st_size and digest == pin and digest == sha(b), (name, filename, pin, digest, sha(b)))
        outputs[filename] = dict(sha256=digest, bytes=a.stat().st_size, bit_diffs=0)
    h = read_hotfile(ref / 'swg_final.hot')
    mat = load_mat5(str(next(ref.glob('*.mat'))))
    require(h['ac2'].size and np.isfinite(h['ac2']).all() and 'Hsig' in mat, name)
    for field in mat.values():
        require(field.size and np.isfinite(field[field != SENTINEL].view('<f4')).all(), name)
    log = caseman.parse_print(ref / 'PRINT')
    require(log['iterations'] == meta['iterations'] and not log['severe_errors'], name)
    return dict(verdict='PASS', outputs=outputs, bit_diffs=0, run=run, dispatch=dispatch, ac2_words=h['ac2'].size,
                mat_variables=sorted(mat), accuracy=log['accuracy_log'], K_stop=log['iterations'],
                capsule_sha256=sha(gpu / 'start.0001.swgc'), deck_sha256=meta['deck_sha256'],
                inputs=meta['inputs'])


def baseline(work):
    results = {}
    for name in DECKS:
        run_deck(work, name, False)
        meta = run_deck(work, name, True)
        results[name] = compare(work, name, meta)
        print(name, 'G1 PASS', results[name]['K_stop'], flush=True)
    return results
