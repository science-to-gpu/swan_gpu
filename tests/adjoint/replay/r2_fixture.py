"""Pristine serial vs hosted SWAN on the matched, fixed-K OFF QUAD control."""
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import REF, ROOT, LANE, HOST, sha, load_strict

BASE = 'm1b_roi_surfspot_a'
NAME = BASE + '_off'
R = LANE/'r2'
PIN = 'bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f'


def inputs():
    case = ROOT/'tests/cases'/BASE
    meta = load_strict(case/'case.json')
    path = case/meta['deck']
    if sha(path) != meta['deck_sha256'] or sha(REF) != PIN:
        raise ValueError('oracle or deck drift')
    text = path.read_text()
    original = 'NUM STOPC 0.005 0.01 0.005 99.5 STAT 15'
    if text.count(original) != 1:
        raise ValueError('unexpected stop')
    text = text.replace(original, 'OFF QUAD\n'+original.replace('99.5', '101.'))
    # m1pos_case.cpp:538-553 refuses the unfixtured LADDS x OFF QUAD
    # composition. Prove removal of *outputs only* by serial hotfile identity.
    (R/'INPUT.full').write_text(text)
    text = text.replace(' DISSURF UBOT DISBOT DISWCAP GENWIND REDQUAD REDTRIAD', ' UBOT')
    text = text.replace(' DISSURF UBOT', ' UBOT')
    (R/'INPUT.off').write_text(text)
    files = {'INPUT': R/'INPUT.off'}
    for item in meta['inputs']:
        path = ROOT/item['src']
        if sha(path) != item['sha256']:
            raise ValueError(path)
        files[item['name']] = path
    return files


def generate():
    files = inputs()
    cap = R/(NAME+'.0001.swgc')
    cap.unlink(missing_ok=True)
    outputs = []
    for exe in [REF, REF, HOST]:
        with tempfile.TemporaryDirectory(dir=R) as work:
            for name, path in files.items():
                shutil.copyfile(R/'INPUT.full' if name == 'INPUT' and not outputs else path, Path(work)/name)
            env = dict(os.environ, SWG_BACKEND='cpu', SWG_FALLBACK='none',
                       SWG_CAPSULE=str(R/NAME), SWG_CAPSULE_MAX='1')
            with (R/'logs'/exe.name).open('wb') as log:
                subprocess.run([exe], cwd=work, env=env, timeout=300, check=True,
                               stdout=log, stderr=subprocess.STDOUT)
            hot = Path(work)/'swg_final.hot'
            if hot.stat().st_size < 4096:
                raise ValueError('missing unformatted state')
            outputs.append(sha(hot))
    if len(set(outputs)) != 1:
        raise ValueError(outputs)
    return dict(oracle=sha(REF), host=sha(HOST), deck=NAME, hot=outputs, full_input=sha(R/'INPUT.full'),
                inputs={k: sha(v) for k, v in files.items()}, capsule=sha(cap))


if __name__ == '__main__':
    dest = R/'proof'/(NAME+'.oracle.json')
    dest.unlink(missing_ok=True)
    result = generate()
    dest.write_text(json.dumps(result, indent=2)+'\n')
    print(result)
