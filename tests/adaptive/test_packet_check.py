"""Small synthetic examples requiring neither experimental data nor project code."""
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import adaptive_packet_check as pc


class PacketChecks(unittest.TestCase):
    def test_duplicate_and_malformed_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for text in ("k,k\nx,x\n", "k\nx\nx\n", "k,v\nx\n", "k\nx,y\n"):
                (root / "test.csv").write_text(text)
                with self.assertRaises(ValueError):
                    pc.table(root, "test", "k")
            (root / "protocol.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "frozen"):
                pc.read(root, "protocol.json")

    def test_partial_only_allows_missing(self):
        pc.check_keys({"a"}, {"a", "b"}, "receipts", True)
        for keys, partial in (({"a"}, False), ({"x"}, True), ({"a", "x"}, False)):
            with self.assertRaises(ValueError):
                pc.check_keys(keys, {"a", "b"}, "receipts", partial)

    def test_original_failure_retained(self):
        row = dict(planned="2", valid="1", unfinished="1", invalid="0", partial="1", missing="0",
                   executed_evidence="1", completion_receipts="1", control_receipts="1",
                   native_success="0", native_failure="1")
        def verify(**change):
            with patch.object(pc, "table", return_value={("rollout", "T2"): dict(row, **change)}):
                pc.verify_coverage(None, {}, {i: {"queue": "T2"} for i in range(2)}, {}, {0: {"success": "False"}})
        verify()
        for change in (dict(native_failure="0"), dict(native_success="1"), dict(valid="2"), dict(missing="1")):
            with self.assertRaises(ValueError):
                verify(**change)

    def test_official_success_without_proxy_lift(self):
        scene = dict(target_slot=0, permutation="102", duplicate_of=[])
        e = dict(_at="test", reason="shared task success monitor", mode="V", first_probe="unknown",
                 first_probe_target="-1", selection="none", selection_target="", target_lift_i="",
                 target_slot="0", permutation="102", duplicate_of="[]", selection_request_t="", first_touch_tick="5",
                 selection_timing="no_clear_selection", no_clear_selection="1", correct_lift="0", placement_den="0",
                 placement="", correct_lift_without_success="0", continuous="1", discontinuities="0",
                 first_fusion_read_t="", selection_after_read="", target_given_read="", early_target="", probes="1")
        for event in pc.EVENTS:
            e.update({event+"_"+k: str(int(k == "unknown")) for k in ("num", "den", "unknown", "ineligible")})
        pc.verify_tac(e, scene, True, 200)
        for change in (dict(placement="0"), dict(rejection_den="1"), dict(correct_lift_without_success="1")):
            with self.assertRaises(ValueError):
                pc.verify_tac(dict(e, **change), scene, True, 200)

    def test_first_reach_and_final_success_differ(self):
        e = dict(_at="test", scene="8804", reason="success", choice="plain", goal="green",
                 first_pad="orange", first_correct="False", wrong_then_success="True", strict_second="True",
                 strict_all="False", joint="False", rewrite8_mrad="20", jump8_mrad="25", block2_mae_mrad="1",
                 max_rewrite_mrad="20", max_jump_mrad="51", peak_step_mae_mrad="3", all_mae_mrad="0.5")
        pc.verify_uni(e, True, 200)
        for change in (dict(first_correct="True"), dict(choice="rough"), dict(joint="True")):
            with self.assertRaises(ValueError):
                pc.verify_uni(dict(e, **change), True, 200)

    def test_unknown_ineligible_and_empty(self):
        row = dict(x_den="2", x_num="1", x_rate="0.5", x_unknown="1", x_ineligible="1")
        self.assertEqual(pc.rate(row, "x", [{"x": v} for v in ["", "-1", "0", "1"]]), .5)
        empty = dict(x_den="0", x_num="0", x_rate="", x_unknown="0", x_ineligible="0")
        self.assertIsNone(pc.rate(empty, "x", []))
        for bad in ("0", "nan", "inf"):
            with self.assertRaises(ValueError):
                pc.rate(dict(empty, x_rate=bad), "x", [])

    def test_uneven_scene_sizes_and_interval(self):
        cells = {(9100, 0): [1, 0], (9100, 1): [1, 0], (9101, 1): [0, 1]}
        out = pc.paired_stats(cells, ("Full", "DPX"))
        self.assertEqual((out["wins"], out["ties"], out["losses"]), (2, 0, 1))
        self.assertEqual((out["cluster_wins"], out["cluster_losses"]), (1, 1))
        self.assertAlmostEqual(out["pooled_delta_pp"], 100/3)
        self.assertEqual(out["delta_pp"], 0)
        self.assertEqual((out["ci95_low_pp"], out["ci95_high_pp"]), (-100, 100))

    def test_interaction_and_empty_subset(self):
        arms = ("Full", "IS", "SD", "SS")
        out = pc.paired_stats({(9100, 0): [1, 0, 0, 1], (9100, 1): [0, 1, 0, 0]}, arms)
        self.assertEqual((out["delta_pp"], out["wins"], out["losses"]), (50, 1, 1))
        self.assertIsNone(out["ci95_low_pp"])
        empty = pc.paired_stats({}, arms)
        self.assertEqual((empty["pairs"], empty["ties"], empty["clusters"]), (0, 0, 0))
        self.assertIsNone(empty["delta_pp"])

    def test_exact_pose_differences(self):
        key = "U1", "8801", "0"
        block = {key: {arm: {"requests": "3"} for arm in ("D", "Full")}}
        row = dict(joints_arm_mrad="0", joints_finger_mm="0", item_mm="0", item_quat="0", orange_mm="0",
                   orange_quat="0", green_mm="0", green_quat="1e-16", matches_reset="False", matched_plans="3")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "reset_differences.csv").touch()
            for flag in ("False", "True"):
                data = {(*key, "D", "Full"): dict(row, matches_reset=flag)}
                with patch.object(pc, "table", return_value=data):
                    if flag == "False":
                        self.assertEqual(pc.verify_resets(root, block), set())
                    else:
                        with self.assertRaisesRegex(ValueError, "matches_reset"):
                            pc.verify_resets(root, block)

    def test_weighted_elements_and_paired_demos(self):
        models, demos, summary, paired = {}, {}, {}, {}
        def strings(**values):
            return {k: str(v) for k, v in values.items()}

        for arm, errors in (("Full", (0, 2)), ("D", (1, 1))):
            key = ("draw", arm, "0")
            for i, (n, x) in enumerate(zip((1, 3), errors)):
                demos[(*key, str(i))] = strings(windows=n, episode=i, draws=4, joint_n=448*n,
                    gripper_n=64*n, joint_sse_rad2=448*n*(x/1000)**2, gripper_sse=64*n*(x/10)**2,
                    joint_rmse_mrad=x, gripper_rmse=x/10)
            mse = 3 if arm == "Full" else 1
            models[key] = strings(demos=2, val=4, joint_n=1792, gripper_n=256, joint_sse_rad2=1792*mse/1e6,
                                  gripper_sse=256*mse/100, joint_rmse_mrad=math.sqrt(mse), gripper_rmse=math.sqrt(mse)/10)
            report = dict(models[key], seed_windows="4", seeds="1")
            for metric, scale in (("joint_rmse_mrad", 1), ("gripper_rmse", .1)):
                report.update({metric+"_equal_demo_mean": str(scale), metric+"_demo_p50": str(scale),
                               metric+"_demo_p95": str(scale * (1.9 if arm == "Full" else 1))})
                paired["draw", "Full-D", metric] = strings(seeds=[0], demos=2, improved_demos=1, tied_demos=0,
                    worse_demos=1, delta=(math.sqrt(3)-1)*scale, ci95_low=-scale, ci95_high=scale)
            summary[key] = summary["draw", arm, "all"] = report

        def verify():
            with patch.object(pc, "table", side_effect=[demos, summary.copy(), paired.copy()]):
                return pc.verify_fr3(None, models)

        self.assertEqual(verify(), 4)
        for row, field, bad in ((demos["draw", "D", "0", "1"], "gripper_n", "48"),
                                (summary["draw", "Full", "all"], "joint_rmse_mrad", "1"),
                                (paired["draw", "Full-D", "gripper_rmse"], "ci95_low", "0")):
            with patch.dict(row, {field: bad}), self.assertRaisesRegex(ValueError, field):
                verify()

    def test_deployment_uses_training_parent_and_rollout_config(self):
        key = ("U1", "8800", "0", "D")
        parent = ("univtac_grasp_classify", "D", "0")
        plan = {key: dict(task=parent[0], train_hash="model", config_hash="rollout")}
        models = {parent: dict(config_hash="model", deployment_receipt="True", checkpoint_sha256="a"*64)}
        e = dict(_at="test", task=parent[0], scene="8800", steps="8", frames="9", requests="1",
                 revision="b"*40, config_hash="rollout", checkpoint_sha256="a"*64, deployment_receipt="True",
                 receipt_sha256="c"*64, score_sha256="d"*64, success="False", reason="early_stop", choice="rough",
                 goal="orange", first_pad="none", first_correct="False", wrong_then_success="False",
                 strict_second="", strict_all="", joint="")
        pc.verify_episodes({key: e}, plan, models, {}, True)
        for change in (dict(checkpoint_sha256="f"*64), dict(config_hash="model"), dict(deployment_receipt="False")):
            with self.assertRaises(ValueError):
                pc.verify_episodes({key: dict(e, **change)}, plan, models, {}, True)

    def test_only_official_t2_full_dpx_is_primary(self):
        plan = {("T2", "9100", seed, arm) for seed in pc.SEEDS for arm in ("Full", "DPX")}
        data = {}
        blank = dict(pairs="0", excluded_reset="0", clusters="0", wins="0", ties="0", losses="0",
                     cluster_wins="0", cluster_losses="0", cluster_ties="0", delta_pp="", pooled_delta_pp="",
                     ci95_low_pp="", ci95_high_pp="", seed_sd_pp="", seed_range_pp="", DPX_num="0", Full_num="0")
        for metric in ("success", "continuous", "correct_lift", "correct_lift_without_success"):
            for subset in ("all", "strict"):
                for seed in ("0", "1", "2", "all"):
                    n = "3" if seed == "all" else "1"
                    data["T2", "Full-DPX", metric, subset, seed] = dict(
                        blank, primary=str(metric == "success"), planned=n, unmatched_or_ineligible=n,
                        seeds="0" if n == "3" else "", seed_deltas_pp="[null,null,null]" if n == "3" else "")

        def verify():
            with patch.object(pc, "table", return_value=data.copy()):
                return pc.verify_paired(None, {}, plan, {"secondary": []}, set())

        self.assertEqual(verify()[0], 32)
        for metric, change in (("success", dict(primary="False")), ("correct_lift", dict(primary="True")),
                               ("success", dict(delta_pp="0")), ("success", dict(ci95_low_pp="0"))):
            with patch.dict(data["T2", "Full-DPX", metric, "all", "all"], change), self.assertRaises(ValueError):
                verify()
