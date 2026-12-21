"""Re-score the reviewed S3 finalists. No refit or new forward/cold claims.

The original capsules and binaries were retired. Bind the *exact* reviewed
summary before using its cold observations and already CPU-verified FD logs.
This entry cannot certify new inputs. Those require verify_cold.verify_all().
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from live import D, E, ROOT, bind, require
from release import PIN
sys.path.insert(0, str(ROOT/"tests/adjoint/g5_lite"))
from test_verifier_mutants import _cold_from_summary
import verify_cold as verifier

REVIEWED = "69bbe7c67eefa7403a777fe02d64acf69571756dd6edd7734abc65bb2fc95a46"


def rescore():
    base = D.parent/"diff-s3-driver/g5"
    path = base/"receipts/g5_lite_summary.json"
    require(E.sha256_file(path)==REVIEWED, "unreviewed G5 summary")
    cold = E.load_strict(path)
    require(cold["oracle_sha256"]==PIN and cold["git_clean"] and cold["G5_LITE_VERDICT"]=="PASS"
            and cold["legacy_reviewed_tuple_replay"] is False, "S3 provenance")
    for key in ("finalists", "blind_inputs", "sealed_targets"):
        p = (base/"receipts" if key=="sealed_targets" else base)/(key+".json")
        require(E.sha256_file(p)==cold[key+"_sha256"], key+" binding")
    sealed = E.load_strict(base/"receipts/sealed_targets.json")
    finalists = E.load_strict(base/"finalists.json")
    rows = {}
    for deck in verifier.C.DECKS:
        s, f = sealed["decks"][deck], finalists["decks"][deck]
        require(E.sha256_file(s["meta_path"])==s["meta_sha256"], "G5 metadata")
        meta = E.load_strict(s["meta_path"])
        loss = {}
        for fd in f["fd_baseline"].values():
            for e in fd["eval_log"]:
                pair = e["data_loss"], e["hs_rmse_m"]
                require(loss.setdefault(tuple(e["z"]), pair)==pair, "inconsistent recorded loss")
        previous = cold["decks"][deck]
        result, passed, _ = verifier.validate_and_score_deck(
            deck, s, f, meta, _cold_from_summary(previous), verbose=False,
            lam=sealed["tikhonov_lambda"], is_legacy_tuple=False,
            eval_loss_fn=lambda name, z: loss[tuple(z)])
        require(passed and result["adjoint_starts_passed"]==previous["adjoint_starts_passed"]=="3/3"
                and result["deck_verdict"]=="PASS", deck+" re-score")
        rows[deck] = dict(starts=result["adjoint_starts_passed"], evaluated_vectors=len(loss),
                          iterations=sum(len(x["trajectory"])-1 for x in f["adjoint"].values()))
    return dict(reviewed_summary=REVIEWED, finalists=cold["finalists_sha256"], source_commit=cold["git_head"],
                scope="recorded S3 losses and cold observations, current nonlegacy verifier", decks=rows)


if __name__=="__main__":
    data = rescore()
    print(data)
    bind("g5_recheck", data)
