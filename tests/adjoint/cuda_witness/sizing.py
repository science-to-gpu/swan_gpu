"""R6 allocation input only. Same bathymetry/physics, independent 100 by 100 mesh."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

lane = Path(os.environ['SWG_DATA'])/'diff-s0-derisk'
case = Path(__file__).resolve().parents[2]/'cases/m1b_surf'
inp = (case/'INPUT.swn').read_text()
assert inp.count('60 30 CIRCLE 36') == 1
with tempfile.TemporaryDirectory(dir=lane) as work:
    # Only the computational grid changes. Leave the input grid unchanged.
    (Path(work)/'INPUT').write_text(inp.replace('60 30 CIRCLE 36', '99 99 CIRCLE 36')
                                    .replace('STAT 15', 'STAT 18'))
    shutil.copyfile(case/'m1b_surf.bot', Path(work)/'m1b_surf.bot')
    env = dict(os.environ, SWG_BACKEND='cpu', SWG_FALLBACK='none',
               SWG_CAPSULE=str(lane/'sizing'), SWG_CAPSULE_MAX='1')
    subprocess.run([lane/'build/strict/host/swangpu'], cwd=work, env=env, timeout=360, check=True)
