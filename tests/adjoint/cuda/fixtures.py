"""Reuse S1 serial fixtures unchanged. Scope all artifacts to this lane."""
from pathlib import Path
import sys
import os
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'stage_b'))
import fixtures as fx

fx.LANE = Path(os.environ["SWG_DATA"])/"diff-s2-cuda"
fx.HOST = Path(sys.argv[1]).resolve()
for name in sys.argv[2:] or fx.SMALL + fx.REAL:
    rec = fx.generate(name)
    (fx.LANE/"receipts"/(name+".oracle.json")).write_text(json.dumps(rec, indent=2)+"\n")
    print(name, rec["K"], rec["hot"][0], flush=True)
