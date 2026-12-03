"""R6X runner (offline, zero spend). Protocol: docs/protocols/R6X-cross-device-dtype.md.

  python3 experiments/r6x/run_r6x.py select   --arm ARM --model-dir D --model-hashes H --corpus C --code-commit SHA --out-dir P
  python3 experiments/r6x/run_r6x.py transfer --arm ARM --model-dir D --model-hashes H --corpus C --code-commit SHA --out-dir P
  python3 experiments/r6x/run_r6x.py aggregate --out-dir P --results results/r6x
P is the owner-only private root (raw scores stay there). Only `aggregate` writes inside the repo.
"""
import argparse
import json
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r6x  # noqa: E402
from r6x import r6, v50  # noqa: E402
from r6 import pythia_plan  # noqa: E402


def _w(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.chmod(path, 0o600)


def _backend(args, corpus):
    import qwen3x_backend
    a = r6x.ARMS[args.arm]
    return qwen3x_backend.make_backend_class()(args.model_dir, dict(corpus["split_items"]),
                                               r6.FROZEN6["target_layers"], a["device"], a["dtype"])


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=("select", "transfer", "aggregate"))
    a.add_argument("--arm", choices=sorted(r6x.ARMS))
    for n in ("model_dir", "model_hashes", "corpus", "code_commit", "results"):
        a.add_argument("--" + n.replace("_", "-"))
    a.add_argument("--out-dir", required=True)
    args = a.parse_args(argv)
    if args.cmd == "aggregate":
        import aggregate
        return aggregate.main(args.out_dir, args.results)
    pythia_plan.verify_model_dir(args.model_dir, json.load(open(args.model_hashes)))
    corpus = json.load(open(args.corpus))
    cd = v50.digest(corpus["manifest"])
    if cd != r6x.FROZEN6X["corpus_digest"]:
        raise v50.V50Error("corpus manifest differs from the frozen digest")
    cfg = {"seed": r6x.FROZEN6X["seed"], "target_layers": list(r6.FROZEN6["target_layers"]),
           "model_id": r6.FROZEN6["model"], "corpus_digest": cd, "code_commit": args.code_commit}
    t0, wall0 = time.time(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log = lambda *x: print("%s %.0fs" % (args.arm, time.time() - t0), *x, flush=True)  # noqa: E731
    be = _backend(args, corpus)
    meta = {"arm": args.arm, **r6x.ARMS[args.arm], "started_utc": wall0, "code_commit": args.code_commit}
    import torch
    import transformers
    meta.update(torch=torch.__version__, transformers=transformers.__version__)
    if args.cmd == "select":
        try:
            out, scores = r6x.select_phase(be, cfg, log=log)
        except r6x.NumericallyInvalid as e:
            out, scores = {"outcome": "NumericallyInvalid", "error": str(e)}, None
        if scores is not None:
            _w(os.path.join(args.out_dir, "scores_%s.json" % args.arm), {str(k): v for k, v in scores.items()})
        out.update(meta, duration_s=round(time.time() - t0, 1))
        _w(os.path.join(args.out_dir, "select_%s.json" % args.arm), out)
    else:
        own = json.load(open(os.path.join(args.out_dir, "select_%s.json" % args.arm)))
        sets = {k: json.load(open(os.path.join(args.out_dir, "select_%s.json" % k))).get("swap_units") for k in r6x.ARMS}
        sets = {k: v for k, v in sets.items() if v}
        sets[r6x.REF] = r6x.FROZEN6X["r6_swap_units"]
        out = r6x.transfer_phase(be, cfg, own, sets, log=log)
        out.update(meta, duration_s=round(time.time() - t0, 1))
        _w(os.path.join(args.out_dir, "transfer_%s.json" % args.arm), out)
    del be
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log("done")


if __name__ == "__main__":
    main()
