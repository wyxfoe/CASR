"""Synthetic negative controls for the CPU verifier. No private evidence required."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.paper_nf.F.common import (ACT, DP, TAC, UNI, Key, digest, grid, index,
                                       key_for, keys_equal, parse_json, read_csv,
                                       read_json, verdict, write_csv)
from scripts.paper_nf.F.external import ready_books
from scripts.paper_nf.F.internal import events_by_book, sample_keys
from scripts.paper_nf.F.native import check_trace, first_stable, rotations, tac_states
from scripts.paper_nf.F.statistics_check import aggregate, interval, lift_counts
from scripts.paper_nf.F.verify import admit, check_episode, compare_tables


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fake(key, ok):
    return dict(key._asdict(), success=ok, checkpoint_sha256=sha(str(key.model)),
                receipt_sha256=sha("r" + str(key)), trajectory_sha256=sha("t" + str(key)),
                reset_sha256=sha("i" + str(key)))


class TemporaryFiles(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.root = Path(temp.name)
        self.addCleanup(temp.cleanup)


class Files(TemporaryFiles):
    def test_duplicate_fields_and_bad_width(self):
        for bad in ("a,a\n1,2\n", "a,b\n1\n", "a,b\n1,2,3\n"):
            path = self.root / "bad.csv"
            path.write_text(bad)
            with self.assertRaises(ValueError):
                read_csv(path)
        for bad in ('{"a":1,"a":1}', '{"a":{"b":2,"b":4}}', '{"a":NaN}'):
            with self.assertRaises(ValueError):
                parse_json(bad)
        with self.assertRaises(ValueError):
            index([1, 1], str, "synthetic")
        keys_equal(iter([1, 2]), iter([2, 1]), "single-use")

    def test_seal_scope_and_replacement(self):
        allowed = {"a", "b"}
        for name in allowed:
            (self.root / "media" / name).mkdir(parents=True)
        marker = self.root / "media/a/READY"
        marker.write_text("{}")
        self.assertEqual(ready_books(self.root, allowed, False), {"a": digest(marker)})
        with self.assertRaisesRegex(ValueError, "missing"):
            ready_books(self.root, allowed, True)
        base = self.root / "ready.csv"
        write_csv(base, [dict(book="a", ready_sha256=digest(marker))])
        (self.root / "media/b/READY").write_text("{}")
        self.assertEqual(set(ready_books(self.root, allowed, False, base)), {"a"})
        self.assertEqual(set(ready_books(self.root, allowed, True, base)), allowed)
        old = digest(marker)
        marker.write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read_json(marker, old)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            ready_books(self.root, allowed, True, base)
        with self.assertRaisesRegex(ValueError, "unauthorized"):
            ready_books(self.root, {"b"}, False)


class Tables(TemporaryFiles):
    def setUp(self):
        super().setUp()
        self.audit = {key: fake(key, int(key.scene) % 2) for key in grid()}
        self.ready = set()
        for key in grid(external=True):
            if key.task == TAC and key.mode == ACT:
                if key.queue == "T2" or key.seed != "0":
                    self.ready.add(key.book)
            elif key.task != UNI or key.seed != "0":
                continue
            self.audit[key] = fake(key, 1)
        self.main = aggregate(self.audit)
        self.per = list(self.audit.values())

    def compare(self, episodes=None, main=None):
        for name, rows in (("main_results", main if main is not None else self.main),
                           ("per_episode", episodes if episodes is not None else self.per)):
            path = self.root / (name + ".csv")
            path.unlink(missing_ok=True)
            write_csv(path, rows)
        return compare_tables(self.root, self.audit, self.main, {})

    def test_complete_grid_and_denominators(self):
        admit(self.audit, self.ready, True)
        result = self.compare(self.per[::-1], self.main[::-1])
        self.assertEqual((result["episodes"], result["groups"]), (730, 108))
        for r in self.main:
            if r["queue"] == "U1" and r["mode"] in (ACT, DP):
                self.assertIn(r["seed"], ("all", "0"))
                self.assertEqual(r["success_den"], 5)
            if r["queue"] == "T2" and r["seed"] == "all":
                self.assertEqual((r["scenes"], r["success_den"]), (15, 45))

    def test_missing_duplicate_extra_or_fabricated_weight(self):
        phantom = fake(Key("T1", TAC, DP, "0", "9000"), 0)
        for rows in (self.per[1:], self.per + [self.per[0]], self.per + [phantom],
                     [dict(self.per[0], mode="Query")] + self.per[1:]):
            with self.assertRaises(ValueError):
                self.compare(episodes=rows)
        with self.assertRaises(ValueError):
            self.compare(main=self.main[1:])
        with self.assertRaises(ValueError):
            self.compare(main=self.main + [self.main[-1]])

    def test_equal_totals_do_not_hide_swaps(self):
        first, second = self.per[:2]
        changed = [dict(first, success=second["success"]), dict(second, success=first["success"])]
        with self.assertRaisesRegex(ValueError, "success"):
            self.compare(episodes=changed + self.per[2:])

    def test_wrong_weight_invalid_success_and_offline(self):
        ref = self.per[0]
        key = key_for(ref)
        row = {k: str(v) for k, v in ref.items()}
        for field, bad in (("checkpoint_sha256", sha("other")), ("receipt_sha256", ""),
                           ("status", "missing_weight"), ("source", "offline"),
                           ("kind", "replay"), ("retry", "1"), ("attempt", "2"),
                           ("official_valid", "0"), ("success", "True")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_episode(dict(row, **{field: bad}), key, ref)

    def test_bad_aggregate(self):
        for field, bad in (("scenes", 45), ("success_num", 99), ("success_den", 0),
                           ("success_rate", "nan"), ("success_rate", "20"), ("success_rate", 0.1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.compare(main=[dict(self.main[0], **{field: bad})] + self.main[1:])

    def test_attempt_reused_trace_or_incomplete_coverage(self):
        with self.assertRaises(ValueError):
            admit(self.audit, set(), True)
        self.per[0]["trajectory_sha256"] = self.per[1]["trajectory_sha256"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            admit(self.audit, self.ready, True)
        event = dict(event="grant", queue="T01", index=0)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            events_by_book([event, event], {"T_000"})


class PhysicsAndStatistics(unittest.TestCase):
    def test_only_official_full_results(self):
        verdict(True, 170, "shared task success monitor", TAC)
        verdict(False, 552, "policy time limit", TAC)
        verdict(False, 300, "step_limit", UNI)
        for args in ((False, 299, "step_limit", UNI), (1, 12, "success", UNI),
                     (False, 552, "interrupted", TAC), (True, 1, "preview", TAC)):
            with self.assertRaises(ValueError):
                verdict(*args)

    def test_command_prefix_and_first_hit(self):
        plans = np.arange(128).reshape(1, 16, 8)
        flags = np.array([False, False, True])
        trace = dict(predicted=plans, success=flags, physical=np.arange(3)*2,
                     target=plans[0, 1:3])
        check_trace(trace, 2, True, UNI, 1)
        with self.assertRaises(ValueError):
            check_trace(trace, 2, True, UNI, 0)
        flags[1] = True
        with self.assertRaises(ValueError):
            check_trace(trace, 2, True, UNI, 1)

    def test_tac_release_and_stability(self):
        data = dict(objects=np.zeros((12, 3, 13)), destination=np.zeros((12, 13)),
                    ee=np.zeros((12, 7)), gel_force_w=np.zeros((12, 5, 2, 3, 3)),
                    case_force_w=np.zeros((12, 5, 2, 3, 3)))
        data["objects"][:, :, 3] = 1
        data["objects"][:, (0, 2), 0] = 0.2
        goals = [dict(target_released=True, success=i == 10) for i in range(11)]
        self.assertIsNone(tac_states(data, goals))
        data["gel_force_w"][4, -1, 0, 1, 2] = 1
        with self.assertRaisesRegex(ValueError, "release"):
            tac_states(data, goals)
        goals[3]["target_released"] = False
        with self.assertRaisesRegex(ValueError, "stability"):
            tac_states(data, goals)

    def test_drift_and_rotation(self):
        q = np.tile([1., 0., 0., 0.], (12, 1))
        q[1::2] *= -1
        r = rotations(q)
        positions = np.zeros((12, 3))
        self.assertEqual(first_stable(np.ones(12, bool), positions, r), 10)
        positions[5, 0] = 6
        self.assertIsNone(first_stable(np.ones(12, bool), positions, r))

    def test_scene_bootstrap_and_no_strict_pairs(self):
        self.assertEqual(interval([]), (None, None, None))
        # An unequal toy design distinguishes equal scene weighting from pooling.
        self.assertEqual(interval([("a", 1, 0), ("a", 1, 0), ("b", 0, 1)]), (0., -100., 100.))

    def test_sampling_is_order_invariant(self):
        data = {k: fake(k, int(k.scene) % 2) for k in grid()}
        self.assertEqual(len(sample_keys(data)), 18)
        self.assertEqual(sample_keys(data), sample_keys(dict(reversed(data.items()))))

    def test_conditional_lift_denominators(self):
        rows = [dict(NF_lift=1, D_lift=1, NF=n, D=d) for n in range(2) for d in range(2)]
        rows.append(dict(NF_lift=1, D_lift=0, NF=1, D=0))
        result = lift_counts(rows)
        self.assertEqual(result["both_lift"], 4)
        self.assertEqual(result["only_NF_finish"], 1)
        self.assertEqual(result["NF_finish_if_only"], 1)
        rows[-1]["D"] = 1
        with self.assertRaises(ValueError):
            lift_counts(rows)


if __name__ == "__main__":
    unittest.main()
