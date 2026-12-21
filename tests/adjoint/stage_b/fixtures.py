"""Generate real SWAN inputs and attest the native pre-solve capsules against serial hotfiles."""
import numpy as np
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tests/lib'))
from swg_evidence import load_strict, loads_jsonl_strict
sys.path.insert(0, str(ROOT / 'tests/roi'))
from mkfixture import load_mat5, read_hotfile

LANE = Path(os.environ['SWG_DATA']) / 'diff-s1-cpu'
REF = Path(os.environ['SWG_ROOT_MAIN']) / 'oracle/build/serial/swan.exe'
HOST = LANE / 'build/strict/host/swangpu'
PIN = 'bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f'
TIMING_PIN = '013bcd2ff6790cac4a2f1ed8a685b636341ba6b9cb18a9721e255c67a873f440'
PINS = (PIN, TIMING_PIN)
REAL = ('m1b_surf', 'm1b_roi_surfspot_a', 'haringvliet01', 'm3_ibot2_collins_varfr',
        'm3_ibot3_madsen_varfr', 'm3_komen_cart_fullphys', 'm1b_nl_triad_lta')
SMALL = ('surf', 'warm', 'wind', 'westh', 'komen', 'lta', 'collins', 'madsen', 'collins_const', 'madsen_const', 'ift')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact(name):
    """Plane beach with west boundary, explicit prescribed roughness and nonlinear breaking."""
    wind = name in ('wind', 'westh', 'komen')
    fr = name in ('collins', 'madsen')
    linear = name == 'ift'
    lines = ["PROJ 'adjoint' 'S1'", 'SET MAXERR 3', 'CGRID 0. 0. 0. 640. 480. 8 6 CIRCLE 24 0.05 1.0 31',
             'INPGRID BOTTOM 0. 0. 0. 8 6 80. 80.', "READINP BOTTOM 1. 'dep' 3 0 FREE"]
    # Separate positive-spectrum WINDP1/2/3 case. The wider wind deck
    # retains its zero-BB singular corner as a negative control.
    if name == 'westh':
        lines[2] = 'CGRID 0. 0. 0. 640. 480. 8 6 CIRCLE 24 0.09 1.0 31'
    def grid(fn):
        return ''.join(' '.join(str(fn(x, y)) for x in range(9)) + '\n' for y in range(7)).encode()
    files = {'dep': grid(lambda x, y: 8.0 - .3*x + .15*y if linear else round(4.2 - .38*x + .04*y, 3))}
    if fr:
        lines += ['INPGRID FRICTION 0. 0. 0. 8 6 80. 80.', "READINP FRICTION 1. 'fr' 3 0 FREE"]
        files['fr'] = grid(lambda x, y: (.006 if name == 'madsen' else .015) + .0002*(x+y))
    if wind:
        lines += ['WIND 9. 23.']
    lines += ['BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES',
              'BOUNDSPEC SIDE W CCW CONSTANT PAR ' + ('0.2' if linear else '1.4') + ' 9. 12. 22.']
    if name == 'warm':
        lines += ["INIT HOTSTART SINGLE 'seed.hot' UNFORMATTED"]
        files['seed.hot'] = (LANE/'surf.hot').read_bytes()
    lines += ['GEN3 KOMEN DRAG WU' if name == 'komen' else 'GEN3 WESTH' if wind else 'OFF WCAP',
              'BREAKING CONSTANT 1.0 0.73',
              {'collins': 'FRICTION COLLINS 0.015', 'madsen': 'FRICTION MADSEN 0.005'}.get(
                  name.removesuffix("_const"), 'FRICTION JONSWAP CONSTANT 0.038')]
    if name not in ('surf', 'warm', 'komen'):
        lines += ['OFF QUAD']
    if name == 'lta':
        lines += ['TRIAD LTA']
    if wind:
        lines += ['TRIAD DCTA']
    lines += ['NUM STOPC 1.e-10 1.e-10 1.e-10 100. 1.e-10 1.e-10 STAT 40 0. 100.' if linear else
              'NUM STOPC 0.005 0.01 0.005 101. STAT 4',
              "BLOCK 'COMPGRID' NOHEAD 'out.mat' LAYOUT 3 HS TM01 DIR DSPR QB UBOT URMS" +
              (' DISSURF' if name in ('surf', 'warm') else ''),
              'COMPUTE', "HOTFILE 'swg_final.hot' UNFORMATTED", 'STOP']
    files['INPUT'] = ('\n'.join(lines)+'\n').encode()
    return files


def inputs(name):
    if name in SMALL:
        return compact(name)
    case = ROOT / 'tests/cases' / name
    meta = load_strict(case/'case.json')
    files = [('INPUT', case/meta['deck'], meta['deck_sha256'])]
    files += [(i['name'], ROOT/i['src'], i['sha256']) for i in meta['inputs']]
    for _, path, digest in files:
        if sha(path) != digest:
            raise ValueError(f'input drift {path}')
    return {key: path.read_bytes() for key, path, _ in files}


def generate(name):
    if sha(REF) not in PINS:
        raise ValueError('oracle drift')
    files = inputs(name)
    cap = LANE/(name+'.0001.swgc')
    cap.unlink(missing_ok=True)
    outputs = []
    record = LANE/'logs'/(name+'.dispatch.jsonl')
    record.unlink(missing_ok=True)
    ref = LANE/(name+'.oracle.bin')
    ref.unlink(missing_ok=True)
    for exe in (REF, HOST):
        with tempfile.TemporaryDirectory(dir=LANE) as work:
            for dest, data in files.items():
                (Path(work)/dest).write_bytes(data)
            env = dict(os.environ, SWG_RUN_RECORD=str(record), SWG_BACKEND='cpu', SWG_FALLBACK='none',
                       SWG_CAPSULE=str(LANE/name), SWG_CAPSULE_MAX='1')
            log = LANE/'logs'/(name+'.'+exe.name)
            with log.open('wb') as stdout:
                run = subprocess.run([exe], cwd=work, timeout=300, env=env,
                                     stdout=stdout, stderr=subprocess.STDOUT)
            hot = Path(work)/'swg_final.hot'
            shutil.copyfile(Path(work)/'PRINT', LANE/'logs'/(name+'.'+exe.name+'.PRINT'))
            if run.returncode or not (Path(work)/'norm_end').exists() or not hot.exists() or hot.stat().st_size < 4096:
                if (Path(work)/'PRINT').exists():
                    shutil.copyfile(Path(work)/'PRINT', LANE/'logs'/(name+'.PRINT'))
                raise ValueError(f'{name} failed, see {log}')
            if name == 'surf' and exe == REF:
                shutil.copyfile(hot, LANE/'surf.hot')
            if exe == REF:
                h = read_hotfile(hot)
                ids = [int(k) for k in h['index'].ravel() if k != 1]
                if not ids or sorted(ids) != list(range(2, len(ids)+2)) or h['real'] != '<f4':
                    raise ValueError('incomplete oracle state')
                a = h['ac2'].reshape(h['mdc']*h['msc'], -1, order='F').T[np.argsort(ids)]
                if not np.all(np.isfinite(a)):
                    raise ValueError('nonfinite serial output')
                with ref.open('wb') as stream:
                    a.tofile(stream)
                    if name in SMALL:
                        mat = load_mat5(Path(work)/'out.mat')
                        for qty in ('Hsig', 'Tm01', 'Dir', 'Dspr', 'Qb', 'Ubot', 'Urms', 'Ssurf'):
                            if qty == 'Ssurf' and name not in ('surf', 'warm'):
                                continue
                            mat[qty][1:-1, 1:-1].tofile(stream)
            outputs.append(sha(hot))
    if outputs[0] != outputs[1]:
        raise ValueError(f'{name} hotfile mismatch {outputs}')
    header, run = loads_jsonl_strict(record.read_text())
    if (header['fp_profile'] != 'strict' or run['backend'] != 'cpu' or run['fallback'] != 'none'
            or run['advance_status'] or run['solve']['slice'] not in ('m1pos','coastal') or run['capsule_readback_mismatches']):
        raise ValueError('unattested solve')
    return dict(deck=name, build=header['libswg'], K=run['solve']['iterations'],
                counters=run['solve']['counters'], slice=run['solve']['slice'], precor=run['solve'].get('precor'), reference=sha(ref), inputs={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                hot=outputs, capsule=sha(cap), oracle=sha(REF), host=sha(HOST))


if __name__ == '__main__':
    for deck in sys.argv[1:] or SMALL + REAL:
        dest = LANE/'receipts'/(deck+'.oracle.json')
        dest.unlink(missing_ok=True)
        proof = generate(deck)
        dest.write_text(json.dumps(proof, indent=2)+'\n')
        print(deck, proof['hot'][0], flush=True)
