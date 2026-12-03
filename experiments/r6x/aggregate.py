"""R6X aggregate: per-arm selection digests, pairwise selection metrics, the cross-device T0 transfer table,
classification, spend rows and a SHA-256 manifest. Reads the private root; writes aggregates only."""
import hashlib
import json
import os
import socket
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r6x  # noqa: E402


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def build(priv):
    sel = {a: _load(os.path.join(priv, "select_%s.json" % a)) for a in r6x.ARMS}
    tr = {a: _load(os.path.join(priv, "transfer_%s.json" % a)) or {"outcome": "NotRun", "rows": {}} for a in r6x.ARMS}
    sc = {}
    for a in r6x.ARMS:
        s = _load(os.path.join(priv, "scores_%s.json" % a))
        sc[a] = {int(k): v for k, v in s.items()} if s else None
    ref = {"candidates_digest": r6x.FROZEN6X["r6_candidates_digest"], "swap_units": r6x.FROZEN6X["r6_swap_units"]}
    names = sorted(r6x.ARMS) + [r6x.REF]
    get = lambda n: ref if n == r6x.REF else sel[n]  # noqa: E731
    pairs = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if get(a) and get(b) and get(a).get("candidates_digest") and get(b).get("candidates_digest"):
                pairs["%s|%s" % (a, b)] = r6x.selection_metrics(get(a), get(b), sc.get(a), sc.get(b))
    per_arm = {a: {k: sel[a].get(k) for k in ("candidates_digest", "swap_units", "swap_lock_digest",
                                                "selection_repeat_jaccard", "repeat_score_max_absdiff", "score_sub_batch", "boundary_gap",
                                                "null_gate", "rank_budget", "stages", "duration_s", "torch",
                                                "transformers", "device", "dtype", "outcome")}
               for a in r6x.ARMS if sel[a]}
    for a in per_arm:
        per_arm[a]["null_gate"] = {k: v for k, v in (per_arm[a]["null_gate"] or {}).items() if k != "known_bad_draws"}
        per_arm[a]["swap_equals_r6"] = per_arm[a]["swap_units"] == r6x.FROZEN6X["r6_swap_units"]
        per_arm[a]["candidates_equal_r6"] = per_arm[a]["candidates_digest"] == r6x.FROZEN6X["r6_candidates_digest"]
    transfer = {b: {k: tr[b].get(k) for k in ("outcome", "null_gate_status", "t0_budget", "controls_digest", "rows",
                                               "stages", "duration_s")} for b in r6x.ARMS}
    cls = r6x.classify({a: sel[a] or {} for a in r6x.ARMS}, tr)
    return {"protocol": "docs/protocols/R6X-cross-device-dtype.md", "frozen6x_digest": r6x.FROZEN6X_DIGEST,
            "frozen6x": r6x.FROZEN6X, "ceiling": "LocalDevelopmentUnreviewed",
            "hardware_substitution": "x86 CPU fp32 vs T4 fp16 vs T4 fp32 replaces the planned H100 bf16/fp32 arms; "
                                     "bf16 unit-selection characterization is out of scope (T4 has no native bf16).",
            "per_arm": per_arm, "pairwise_selection": pairs, "transfer": transfer, "classification": cls}, sel, tr


def table_md(res):
    rows = ["| selected on (A) \\ measured on (B) | " + " | ".join(sorted(r6x.ARMS)) + " |",
            "|---|" + "---|" * len(r6x.ARMS)]
    for a in sorted(r6x.ARMS) + [r6x.REF]:
        cells = []
        for b in sorted(r6x.ARMS):
            t = res["transfer"][b]
            r = (t.get("rows") or {}).get(a)
            if t.get("outcome") != "Completed" or r is None:
                cells.append(t.get("outcome") or "NotRun")
                continue
            s = r["selected"]
            cells.append("%.3f (s %.3f / p %.3f) %s, ctl max %.3f/%.3f, p=%.4f, ret %.2f" % (
                s["all"], s["sing"], s["plur"], "SUPPORTED" if r["supported"] else "NOT SUPPORTED",
                r["ctl_max"]["sing"], r["ctl_max"]["plur"], r["p_all"], r["retention_vs_own"] or float("nan")))
        rows.append("| %s | %s |" % (a, " | ".join(cells)))
    return "\n".join(rows)


def main(priv, results):
    res, sel, tr = build(priv)
    os.makedirs(results, exist_ok=True)
    out = os.path.join(results, "R6X-result.json")
    json.dump(res, open(out, "w"), indent=1, sort_keys=True)
    open(os.path.join(results, "R6X-transfer-table.md"), "w").write(
        "# R6X cross-device T0 transfer table (mean margin drop on assess; LocalDevelopmentUnreviewed)\n\n"
        + table_md(res) + "\n\nCell: T0 all (sing / plur), support verdict vs B's 1000 matched controls (control max "
        "sing/plur), one-sided rank p (all), retention vs B's own swap set.\n")
    spend = []
    for a in sorted(r6x.ARMS):
        for kind, d in (("select", sel[a]), ("transfer", tr[a])):
            p = os.path.join(priv, "%s_%s.json" % (kind, a))
            if d and os.path.exists(p):
                spend.append({"timestamp": d.get("started_utc"), "agent_id": "W1-P5B", "provider": "devin-t4",
                              "node_id": socket.gethostname(), "gpu": "T4" if r6x.ARMS[a]["device"] == "cuda" else "none (x86 CPU)",
                              "condition": a, "phase": kind, "duration_s": d.get("duration_s"), "usd": 0,
                              "artifact_sha256": sha(p)})
    files = sorted(os.path.join(results, f) for f in os.listdir(results) if f not in ("manifest.json", "manifest.json.sig"))
    man = {"protocol": res["protocol"], "frozen6x_digest": res["frozen6x_digest"], "spend": spend,
           "spend_total_usd": 0, "artifacts": {os.path.relpath(f, os.path.join(results, "..", "..")): sha(f) for f in files},
           "private_raw_sha256": {os.path.basename(p): sha(p) for p in sorted(
               os.path.join(priv, f) for f in os.listdir(priv) if f.endswith(".json") and f.split("_")[0] in
               ("select", "transfer", "scores"))}}
    json.dump(man, open(os.path.join(results, "manifest.json"), "w"), indent=1, sort_keys=True)
    print(table_md(res))
    print(json.dumps(res["classification"], indent=1))
    return res
