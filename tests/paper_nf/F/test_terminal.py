"""Regression checks that run even without the private evidence tree."""

import unittest
from pathlib import Path

from scripts.paper_nf.F.common import ADAPTIVE, grid, index, key_for, read_csv
from scripts.paper_nf.F.statistics_check import aggregate, comparisons, reference_checks

PACKET = Path(__file__).resolve().parents[3] / "docs/results" / ADAPTIVE


class TerminalResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = {}
        for r in read_csv(PACKET / "data/episodes.csv"):
            cls.episodes[key_for(r)] = dict(success=int(r["success"] == "True"),
                                            correct_lift=int(bool(r["target_lift_i"])))
        resets = PACKET / "data/reset_differences.csv"
        cls.effects, cls.cases, cls.lifts = comparisons(cls.episodes, resets)

    def test_all_seeds_and_denominators(self):
        self.assertEqual(set(self.episodes), set(grid()))
        totals = index(read_csv(PACKET / "data/summary.csv"),
                       lambda r: (r["queue"], r["mode"], r["seed"]), "released totals")
        self.assertEqual(len(totals), 96)
        for row in aggregate(self.episodes):
            ref = totals[row["queue"], row["mode"], row["seed"]]
            for name in ("success_num", "success_den", "scenes", "success_rate"):
                self.assertAlmostEqual(row[name], float(ref[name]))

    def test_nf_direct(self):
        reference_checks(self.effects, self.lifts)
        self.assertEqual(len(self.cases), 60)
        t1 = next(r for r in self.lifts if r["queue"] == "T1" and r["seed"] == "all")
        self.assertEqual([t1[k] for k in ("both_lift", "both_finish", "only_NF_finish",
                                         "only_D_finish", "neither_finish")], [6, 3, 3, 0, 0])
        for r in self.effects:
            if r["contrast"] == "NF-D" and r["queue"] == "T2" and r["seed"] == "all":
                self.assertAlmostEqual(r["ci95_low_pp"], -600/45)
                self.assertAlmostEqual(r["ci95_high_pp"], 1000/45)
            if r["queue"] == "U1" and r["subset"] == "strict":
                self.assertEqual(r["pairs"], 0)
                self.assertIsNone(r["delta_pp"])

    def test_existing_pair_intervals(self):
        def identity(row):
            return row["queue"], row["contrast"], row["subset"], row["seed"]

        effects = index(self.effects, identity, "recomputed contrasts")
        checked = 0
        for filename, primary in (("comparison/effects.csv", False), ("data/paired.csv", True)):
            for row in read_csv(PACKET / filename):
                if primary:
                    if row["contrast"] != "Full-DPX" or row["metric"] != "success":
                        continue
                elif row["design"] != "available_pair" or identity(row) not in effects:
                    continue
                result = effects[identity(row)]
                for name in ("pairs", "wins", "ties", "losses"):
                    self.assertEqual(result[name], int(row[name]))
                for name, alt in (("delta_pp", "delta_pp"), ("ci95_low_pp", "low_pp"),
                                  ("ci95_high_pp", "high_pp")):
                    value = row[name if primary else alt]
                    if value:
                        self.assertAlmostEqual(result[name], float(value))
                    else:
                        self.assertIsNone(result[name])
                checked += 1
        self.assertEqual(checked, 88)
