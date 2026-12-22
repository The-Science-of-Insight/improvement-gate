"""Tests for accept_gate.py: it reproduces all four rounds of the case study exactly when its functions replace
those in investigate.py, and it refuses bad input. Run: python3 -B test_accept_gate.py"""
from conftest import load_study
import csv
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import improvement_gate as ag  # noqa: E402
iv = load_study()  # noqa: E402

RESULTS = json.load(open(os.path.join(HERE, "results.json")))["results"]
PATCHED = ("t_sf", "task_diffs", "pair_diffs", "paired_t_p", "signflip_p", "welch_p", "decide", "wilson")


def strip(d):
    return {k: v for k, v in d.items() if k != "seconds"}


def run_with_tool(rid):
    """Run one round of investigate.py at full scale with the tool's functions swapped in."""
    saved = {n: getattr(iv, n) for n in PATCHED}
    try:
        for n in PATCHED:
            setattr(iv, n, getattr(ag, n))
        iv.SCALE = 1.0
        out = iv.ROUNDS[rid](np.random.default_rng([iv.SEED, int(rid[1])]))
    finally:
        for n, f in saved.items():
            setattr(iv, n, f)
    return iv._clean(out)


class Reproduces(unittest.TestCase):
    def test_R1(self):
        self.assertEqual(strip(run_with_tool("R1")), strip(RESULTS["R1"]))

    def test_R2(self):
        self.assertEqual(strip(run_with_tool("R2")), strip(RESULTS["R2"]))

    def test_R3(self):
        self.assertEqual(strip(run_with_tool("R3")), strip(RESULTS["R3"]))

    def test_R4(self):
        self.assertEqual(strip(run_with_tool("R4")), strip(RESULTS["R4"]))

    def test_key_numbers(self):
        self.assertEqual(RESULTS["R1"]["null"]["r1_k1"]["keep_if_better"], 0.45)
        self.assertEqual(RESULTS["R4"]["selection"]["T50_gain0"]["screen_confirm"], 0.0485)


class Statistics(unittest.TestCase):
    def test_t_tail(self):
        self.assertAlmostEqual(ag.t_sf(2.0, 10), 0.036694, places=5)
        self.assertAlmostEqual(ag.t_sf(-1.0, 5) + ag.t_sf(1.0, 5), 1.0, places=12)

    def test_signflip_exact(self):
        p = ag.signflip_p(np.array([1.0, 1.0, 1.0, 1.0, 1.0]), 100, np.random.default_rng(0))
        self.assertAlmostEqual(p, 1 / 32)

    def test_same_as_investigation(self):
        rng = np.random.default_rng(5)
        for _ in range(20):
            d = rng.normal(0.1, 1, 40)
            self.assertEqual(ag.paired_t_p(d), iv.paired_t_p(d))
            self.assertEqual(ag.signflip_p(d, 300, np.random.default_rng(1)), iv.signflip_p(d, 300, np.random.default_rng(1)))


class Gate(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        p = rng.uniform(0.2, 0.8, 300)
        self.inc = (rng.random((300, 2)) < p[:, None]).astype(float)
        self.cand = (rng.random((300, 2)) < np.minimum(p + 0.15, 1)[:, None]).astype(float)

    def test_clear_gain_kept(self):
        r = ag.gate(self.inc, self.cand)
        self.assertTrue(r.accept)
        self.assertLess(r.p, 0.05)
        self.assertIn("KEEP", r.summary())

    def test_identical_not_kept(self):
        r = ag.gate(self.inc, self.inc.copy())
        self.assertFalse(r.accept)
        self.assertEqual(r.differing_tasks, 0)

    def test_bonferroni(self):
        r = ag.gate(self.inc, self.cand, k=4)
        self.assertAlmostEqual(r.alpha_used, 0.0125)

    def test_few_differing_tasks_warns(self):
        inc = np.zeros((20, 1))
        cand = np.zeros((20, 1))
        cand[:4] = 1
        r = ag.gate(inc, cand, test="signflip")
        self.assertFalse(r.accept)
        self.assertTrue(any("only 4 tasks differ" in w for w in r.warnings))

    def test_few_differing_tasks_t_does_not_keep(self):
        inc = np.zeros((50, 1))
        cand = np.zeros((50, 1))
        cand[:3] = 1
        self.assertLess(ag.paired_t_p(ag.task_diffs(inc, cand)), 0.05)
        r = ag.gate(inc, cand, test="t")
        self.assertFalse(r.accept)
        self.assertTrue(any("only 3 tasks differ" in w and "t p-value" in w for w in r.warnings))
        self.assertFalse(any("cannot reach" in w for w in r.warnings))

    def test_zero_spread_t_falls_back_to_signflip(self):
        inc = np.zeros((10, 1))
        cand = np.ones((10, 1))
        self.assertEqual(ag.paired_t_p(ag.task_diffs(inc, cand)), 1.0)
        r = ag.gate(inc, cand, test="t")
        self.assertAlmostEqual(r.p, 2.0 ** -10)
        self.assertTrue(r.accept)
        self.assertTrue(any("exact sign-flip p-value" in w for w in r.warnings))
        r = ag.gate(cand, inc, test="t")
        self.assertEqual(r.p, 1.0)
        self.assertFalse(r.accept)
        r = ag.gate(np.zeros((4, 1)), np.ones((4, 1)), test="t")
        self.assertFalse(r.accept)
        self.assertTrue(any("only 4 tasks differ" in w for w in r.warnings))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            ag.gate(self.inc, self.cand[:-1])
        bad = self.cand.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            ag.gate(self.inc, bad)
        with self.assertRaises(ValueError):
            ag.gate(self.inc, self.cand, k=0)
        with self.assertRaises(ValueError):
            ag.gate(self.inc, self.cand, k=True)
        with self.assertRaises(ValueError):
            ag.gate(self.inc, self.cand, alpha=0.7)
        with self.assertRaises(ValueError):
            ag.gate(self.inc, self.cand, test="z")
        with self.assertRaises(ValueError):
            ag.gate([[1.0]], [[0.0]])
        with self.assertRaises(ValueError):
            ag.decide("best_guess", self.inc, self.cand)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "runs.csv")
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["task", "arm", "run", "score"])
                for t in range(300):
                    for j in range(2):
                        w.writerow([f"t{t}", "incumbent", j, self.inc[t, j]])
                        w.writerow([f"t{t}", "candidate", j, self.cand[t, j]])
            inc, cand = ag.read_csv(path)
            np.testing.assert_array_equal(inc, self.inc)
            self.assertEqual(ag.main([path]), 0)
            dup = os.path.join(td, "dup.csv")
            with open(path) as f, open(dup, "w") as g:
                g.write(f.read() + "t0,incumbent,0,1\n")
            with self.assertRaises(ValueError):
                ag.read_csv(dup)
            self.assertEqual(ag.main([dup]), 2)
            with open(path, "a") as f:
                f.write("t0,other,0,1\n")
            with self.assertRaises(ValueError):
                ag.read_csv(path)
            self.assertEqual(ag.main([path]), 2)
            self.assertEqual(ag.main([os.path.join(td, "missing.csv")]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=1)
