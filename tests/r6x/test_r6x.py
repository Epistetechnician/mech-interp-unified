import os
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "experiments", "r6x"))
sys.path.insert(0, os.path.join(ROOT, "tests", "r6"))
import r6x  # noqa: E402
import test_r6  # noqa: E402


class FakeX(test_r6.Fake):
    def __init__(self, shift=0, **kw):
        super().__init__(**kw)
        self.shift = shift
        self.flip_calls = 0

    def scores(self, fit):
        sc = super().scores(fit)
        return {u: (v + (0.001 * self.shift if u == 5 else 0.0)) for u, v in sc.items()}

    def time_pass(self, ids):
        return 1.0

    def split(self):
        return {"fit": ["f"], "tune": ["t%d" % i for i in range(10)], "assess": ["a%d" % i for i in range(4)]}

    def known_bad_effect(self, s, units, docs):
        return 0.001 * ((s % 3) - 1)


CFG = dict(test_r6.CFG)


class Frozen(unittest.TestCase):
    def test_digest_and_arms(self):
        r6x.check()
        self.assertEqual(sorted(r6x.ARMS), ["cpu32", "t4_16", "t4_32"])
        self.assertEqual(r6x.FROZEN6X["ctl_draws"], 1000)
        self.assertEqual(r6x.FROZEN6X["r6_frozen6_digest"], r6x.r6.FROZEN6_DIGEST)

    def test_budget_rule(self):
        self.assertEqual(r6x.budget_n(1.0, 97, 800), 800)
        self.assertEqual(r6x.budget_n(400.0, 97, 800), 200)
        self.assertEqual(r6x.budget_n(400.0, 1004, 800), 50 if 400 * 50 / 800 * 1004 <= 4.5 * 3600 else None)
        self.assertIsNone(r6x.budget_n(1e6, 1004, 800))

    def test_spearman(self):
        self.assertAlmostEqual(r6x.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(r6x.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(r6x.spearman([1, 1, 2], [1, 1, 2]), 1.0)


class Pipeline(unittest.TestCase):
    def _arm(self, be):
        s, sc = r6x.select_phase(be, CFG)
        return s, sc

    def test_select_and_transfer(self):
        be = FakeX(kb=0.0)
        s, sc = self._arm(be)
        self.assertEqual(s["selection_repeat_jaccard"], 1.0)
        self.assertEqual(s["null_gate"]["status"], "InstrumentValid")
        self.assertEqual(set(s["swap_units"]), be.swap_set)
        sets = {"cpu32": s["swap_units"], "t4_32": s["swap_units"], "r6_ref": [10, 20, 30, 210, 220, 230, 410, 420]}
        t = r6x.transfer_phase(be, CFG, s, sets)
        self.assertEqual(t["outcome"], "Completed")
        self.assertTrue(t["rows"]["cpu32"]["supported"])
        self.assertFalse(t["rows"]["r6_ref"]["supported"])
        self.assertAlmostEqual(t["rows"]["cpu32"]["retention_vs_own"], 1.0)

    def test_gate_fail_blocks_transfer(self):
        be = FakeX()
        s, _ = self._arm(be)
        s["null_gate"]["status"] = "InstrumentNotValid"
        self.assertEqual(r6x.transfer_phase(be, CFG, s, {"x": s["swap_units"]})["outcome"], "InstrumentNotValid")

    def test_nonfinite_aborts(self):
        be = FakeX()
        be._sc[7] = float("nan")
        with self.assertRaises(r6x.NumericallyInvalid):
            r6x.select_phase(be, CFG)

    def test_metrics_and_classify(self):
        a, sa = self._arm(FakeX())
        b, sb = self._arm(FakeX())
        m = r6x.selection_metrics(a, b, sa, sb)
        self.assertEqual(m["candidate_jaccard"], 1.0)
        self.assertAlmostEqual(m["fit_score_spearman_all"], 1.0)
        sel = {k: a for k in r6x.ARMS}
        tr = {k: {"outcome": "Completed", "rows": {"x": {"supported": True}}} for k in r6x.ARMS}
        self.assertEqual(r6x.classify(sel, tr)["label"], "SelectionStable")
        c = dict(a, candidates_digest="z")
        sel["t4_16"] = c
        self.assertEqual(r6x.classify(sel, tr)["label"], "SelectionVariesEffectTransfers")
        self.assertEqual(r6x.classify(sel, tr)["instability_attribution"], ["dtype"])
        tr["cpu32"]["rows"]["x"]["supported"] = False
        self.assertEqual(r6x.classify(sel, tr)["label"], "SelectionVariesEffectDoesNotTransfer")

    def test_aggregate_writes_only_aggregates(self):
        import json
        import aggregate
        be = FakeX(kb=0.0)
        s, sc = self._arm(be)
        with tempfile.TemporaryDirectory() as priv, tempfile.TemporaryDirectory() as res:
            for a in r6x.ARMS:
                json.dump(dict(s, started_utc="t", duration_s=1.0), open(os.path.join(priv, "select_%s.json" % a), "w"))
                json.dump({str(k): v for k, v in sc.items()}, open(os.path.join(priv, "scores_%s.json" % a), "w"))
                sets = {k: s["swap_units"] for k in r6x.ARMS}
                sets["r6_ref"] = r6x.FROZEN6X["r6_swap_units"]
                t = r6x.transfer_phase(be, CFG, s, {k: v for k, v in sets.items() if k != "r6_ref"})
                json.dump(dict(t, started_utc="t", duration_s=1.0), open(os.path.join(priv, "transfer_%s.json" % a), "w"))
            out = aggregate.main(priv, res)
            self.assertEqual(out["classification"]["label"], "SelectionStable")
            man = json.load(open(os.path.join(res, "manifest.json")))
            self.assertEqual(len(man["spend"]), 6)
            self.assertTrue(all(r["usd"] == 0 and len(r["artifact_sha256"]) == 64 for r in man["spend"]))
            self.assertNotIn("scores", json.dumps(out["per_arm"]))


if __name__ == "__main__":
    unittest.main()
