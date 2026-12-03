"""R6X: R6 unit selection and T0 transfer across device/dtype arms. Protocol: docs/protocols/R6X-cross-device-dtype.md.

Pure Python over the R6 backend contract; the model work lives in qwen3x_backend.py. Two phases per arm:
`select_phase` (fit scores x2, lock, V51 null gate on tune, rank on tune) and, once every arm's swap set is known,
`transfer_phase` (B's matched controls, T0 of every arm's swap set on B). `aggregate` builds the published table.
"""
import math
import os
import sys
import time

sys.dont_write_bytecode = True  # imports/ must stay byte-identical (no __pycache__)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "r6"))
import r6  # noqa: E402
from r6 import v50, v51, v60  # noqa: E402

ARMS = {
    "cpu32": {"device": "cpu", "dtype": "float32"},
    "t4_16": {"device": "cuda", "dtype": "float16"},
    "t4_32": {"device": "cuda", "dtype": "float32"},
}
REF = "r6_ref"
FROZEN6X = {
    "r6_frozen6_digest": r6.FROZEN6_DIGEST, "arms": ARMS, "seed": 71, "ctl_seed_offset": 1, "ctl_draws": 1000,
    "budget_s": 4.5 * 3600, "subset_sizes": [800, 400, 200, 100, 50], "hard_cap_s": 8 * 3600,
    "null_gate": {"z_null": 4.0, "z_signal": 10.0, "min_effect": 0.5, "draws": 20},
    "min_effect": 0.1, "alpha": 0.05, "max_rows": 12, "cpu_threads": 6,
    "r6_candidates_digest": "b4e00aa17ed8b3dd4057fc0fa3060a70260d3cc9d9e3f91c3cee736922d0b0c4",
    "r6_swap_units": [2059, 8916, 9981, 13460, 14990, 16740, 17391, 17424],
    "corpus_digest": "59c514f0c5a89a1cf046f94a64e4abbe1254158bf3e992f37fbcf5e754a33221",
}
FROZEN6X_DIGEST = v50.digest(FROZEN6X)
OUTCOMES = ("SelectionStable", "SelectionVariesEffectTransfers", "SelectionVariesEffectDoesNotTransfer")


class NumericallyInvalid(Exception):
    pass


def check():
    if v50.digest(FROZEN6X) != FROZEN6X_DIGEST or v50.digest(r6.FROZEN6) != r6.FROZEN6_DIGEST:
        raise v50.V50Error("R6X/R6 frozen values changed")
    v50.check_frozen()


def ordered(ids):
    return sorted(ids, key=lambda i: (v50.digest(i), i))


def budget_n(per_pass_s, n_passes, n_full, budget=None, sizes=None):
    """Data-blind subset rule (protocol section 5): largest N whose projected stage time fits the budget."""
    budget = FROZEN6X["budget_s"] if budget is None else budget
    sizes = FROZEN6X["subset_sizes"] if sizes is None else sizes
    for n in sizes:
        n = min(n, n_full)
        if per_pass_s * n / n_full * n_passes <= budget:
            return n
    return None


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(a, b):
    if len(a) != len(b) or len(a) < 2:
        return None
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def select_phase(backend, cfg, timer=time.monotonic, log=None):
    check()
    say = log or (lambda *a: None)
    sp, layer_of = backend.split(), backend.layers()
    out = {"frozen6x_digest": FROZEN6X_DIGEST, "ceiling": v50.CEILING, "stages": {}}
    t = timer()
    scores = backend.scores(sp["fit"])
    if not all(math.isfinite(v) for v in scores.values()):
        raise NumericallyInvalid("non-finite fit score")
    k_total = r6.FROZEN6["k_per_layer"] * len(cfg["target_layers"])
    cand = v50.select_per_layer(scores, layer_of, cfg["target_layers"], k_total)
    again = backend.scores(sp["fit"])
    out["selection_repeat_jaccard"] = r6.jaccard(cand, v50.select_per_layer(again, layer_of, cfg["target_layers"], k_total))
    out["repeat_score_max_absdiff"] = max(abs(scores[u] - again[u]) for u in scores)
    dirs = {u: (1 if scores[u] >= 0 else -1) for u in cand}
    lock = v50.make_lock(cand, dirs, {k: sp[k] for k in ("fit", "tune", "assess")}, cfg["model_id"],
                         cfg["corpus_digest"], cfg["code_commit"])
    backend.mark_locked(lock)
    out.update(candidates=cand, candidates_digest=v50.digest(cand), lock=lock,
               boundary_gap={str(l): _gap(scores, layer_of, l, r6.FROZEN6["k_per_layer"]) for l in cfg["target_layers"]})
    out["score_sub_batch"] = getattr(backend, "score_sub_batch", 128)
    out["stages"]["select"] = round(timer() - t, 1)
    say("candidates", out["candidates_digest"][:12])

    t = timer()
    tune = sp["tune"]
    ng = FROZEN6X["null_gate"]
    eff = backend.effect(cand, tune, "margin")
    kb = [backend.known_bad_effect(sd, cand, tune) for sd in range(ng["draws"])]
    s = backend.flip_scale(cand, tune)
    fails = v51.null_gate(kb, eff, s, ng["z_null"], ng["z_signal"], ng["min_effect"])
    out["null_gate"] = {"status": "InstrumentValid" if not fails else "InstrumentNotValid", "fails": fails,
                        "selected_effect": eff, "known_bad_draws": kb, "flip_scale": s,
                        "signal_over_noise": eff / s if s else None}
    out["stages"]["null_gate"] = round(timer() - t, 1)
    say("null gate", out["null_gate"]["status"])

    t = timer()
    per_pass = backend.time_pass(tune)
    n = budget_n(per_pass, len(cand) + 1, len(tune))
    out["rank_budget"] = {"per_pass_s_full_split": round(per_pass, 2), "n_used": n, "n_full": len(tune)}
    if n is None:
        out["rank_outcome"] = "NotCompleted"
        return out, scores
    rdocs = sorted(ordered(tune)[:n])
    single = {u: backend.effect([u], rdocs, "margin") for u in cand}
    swap = sorted(sorted(cand, key=lambda u: (-single[u], u))[:r6.FROZEN6["swap_size"]])
    out.update(swap_units=swap, tune_single={str(u): single[u] for u in cand},
               swap_lock_digest=v50.digest({"lock": lock, "swap": swap, "tune_single": {str(u): single[u] for u in swap}}))
    out["stages"]["rank"] = round(timer() - t, 1)
    say("swap", swap)
    return out, scores


def _gap(scores, layer_of, layer, k):
    vals = sorted((abs(v) for u, v in scores.items() if layer_of[u] == layer), reverse=True)
    return {"rank_k": vals[k - 1], "rank_k1": vals[k], "gap": vals[k - 1] - vals[k]}


def transfer_phase(backend, cfg, own, sets, timer=time.monotonic, log=None):
    """own: this arm's select_phase output; sets: {arm_name: swap units} incl. this arm and r6_ref."""
    check()
    say = log or (lambda *a: None)
    sp, layer_of = backend.split(), backend.layers()
    backend.mark_locked(own["lock"])
    out = {"frozen6x_digest": FROZEN6X_DIGEST, "null_gate_status": own["null_gate"]["status"], "rows": {}, "stages": {}}
    if own["null_gate"]["status"] != "InstrumentValid":
        out["outcome"] = "InstrumentNotValid"
        return out
    t = timer()
    mag = backend.magnitude()
    swap = own["swap_units"]
    cset = set(own["candidates"])
    pool = {u: ([c for c in v if c not in cset] or v) for u, v in v50.matched_pool(mag, swap, layer_of).items()}
    ctl = v50.draw_controls(pool, swap, FROZEN6X["ctl_draws"], cfg["seed"] + FROZEN6X["ctl_seed_offset"])
    ctl = ctl[:FROZEN6X["ctl_draws"]]
    distinct = sorted({tuple(sorted(v)) for v in sets.values()})
    allu = sorted({u for s in distinct for u in s} | {u for c in ctl for u in c})
    fs = backend.unit_stats(allu, sp["fit"])
    means = {u: (fs[u]["act_sing"], fs[u]["act_plur"]) for u in allu}
    out["controls_digest"] = v50.digest(ctl)
    out["stages"]["prep"] = round(timer() - t, 1)

    t = timer()
    assess = sp["assess"]
    per_pass = backend.time_pass(assess)
    n = budget_n(per_pass, len(ctl) + len(distinct), len(assess))
    out["t0_budget"] = {"per_pass_s_full_split": round(per_pass, 2), "n_used": n, "n_full": len(assess)}
    if n is None:
        out["outcome"] = "NotCompleted"
        return out
    docs = sorted(ordered(assess)[:n])
    sel = {s: backend.swap_effect(list(s), docs, means) for s in distinct}
    cs = []
    for i, c in enumerate(ctl):
        cs.append(backend.swap_effect(c, docs, means))
        if i % 100 == 99:
            say("controls", i + 1)
        if timer() - t > FROZEN6X["hard_cap_s"]:
            out["outcome"] = "NotCompleted"
            return out
    own_t0 = sel[tuple(sorted(swap))]["all"]
    for name, units in sorted(sets.items()):
        r, cmax = v60._summ(sel[tuple(sorted(units))], cs)
        r["supported"] = v60._supported(r["selected"], cmax, FROZEN6X["min_effect"])
        r["bonferroni_sig"] = r["p_all"] <= FROZEN6X["alpha"] / FROZEN6X["max_rows"]
        r["retention_vs_own"] = r["selected"]["all"] / own_t0 if own_t0 else None
        r["units"] = sorted(units)
        out["rows"][name] = r
    out["stages"]["T0"] = round(timer() - t, 1)
    out["outcome"] = "Completed"
    return out


def selection_metrics(a, b, scores_a=None, scores_b=None):
    """a, b: select_phase outputs (an r6_ref stub has candidates_digest and swap_units only)."""
    m = {"swap_jaccard": r6.jaccard(a["swap_units"], b["swap_units"]) if a.get("swap_units") and b.get("swap_units") else None,
         "candidates_digest_equal": a["candidates_digest"] == b["candidates_digest"]}
    if a.get("candidates") and b.get("candidates"):
        m["candidate_jaccard"] = r6.jaccard(a["candidates"], b["candidates"])
        inter = sorted(set(a["candidates"]) & set(b["candidates"]))
        if a.get("tune_single") and b.get("tune_single"):
            m["tune_single_spearman_on_intersection"] = spearman([a["tune_single"][str(u)] for u in inter],
                                                                 [b["tune_single"][str(u)] for u in inter])
        if scores_a and scores_b:
            keys = sorted(scores_a)
            m["fit_score_spearman_all"] = spearman([scores_a[u] for u in keys], [scores_b[u] for u in keys])
            union = sorted(set(a["candidates"]) | set(b["candidates"]))
            m["fit_score_spearman_union"] = spearman([scores_a[u] for u in union], [scores_b[u] for u in union])
            diffs = sorted(abs(abs(scores_a[u]) - abs(scores_b[u])) for u in union)
            m["median_absscore_diff_union"] = diffs[len(diffs) // 2]
            m["fit_score_max_absdiff"] = max(abs(scores_a[u] - scores_b[u]) for u in keys)
    return m


def classify(selects, transfers):
    """selects: {arm: select_phase out} for the three local arms; transfers: {arm: transfer_phase out}."""
    arms = sorted(ARMS)
    cands = {a: selects[a].get("candidates_digest") for a in arms}
    swaps = {a: tuple(selects[a].get("swap_units") or ()) for a in arms}
    stable = len(set(cands.values())) == 1 and len(set(swaps.values())) == 1 and all(swaps.values())
    sub = []
    if cands["cpu32"] != cands["t4_32"] or swaps["cpu32"] != swaps["t4_32"]:
        sub.append("device")
    if cands["t4_16"] != cands["t4_32"] or swaps["t4_16"] != swaps["t4_32"]:
        sub.append("dtype")
    per_target = {b: transfers[b].get("outcome") for b in arms}
    failing = [(a, b) for b in arms if per_target[b] == "Completed" for a, r in transfers[b]["rows"].items()
               if not r["supported"]]
    if stable:
        label = "SelectionStable"
    elif failing:
        label = "SelectionVariesEffectDoesNotTransfer"
    elif all(v == "Completed" for v in per_target.values()):
        label = "SelectionVariesEffectTransfers"
    else:
        label = "SelectionVariesTransferIncomplete"
    return {"label": label, "instability_attribution": sub, "unsupported_rows": failing, "per_target": per_target}
