"""Policy-independent source checks plus opt-in read-only development evidence tests."""
import ast
import os
from pathlib import Path

import pytest

from scripts.diagnostics.hybrid_audit.code import records


def test_matrix_and_task_contracts():
    paths = set()
    for task in records.MAIN + records.EXTRA:
        for arm in records.ARMS:
            for seed in range(3):
                p = records.folder(task, arm, seed)
                cfg = records.expected_config(task, arm, seed)
                assert p not in paths
                paths.add(p)
                assert cfg["site"] == "block1"
                assert (cfg["midpoint"], cfg["draws"], cfg["horizon"]) == (10, 4, 16)
                if task in records.TM_TASKS:
                    assert ("caps01" if seed == 0 else "caps12") in p.parts
                    assert cfg["condition_dim"] == 36 and cfg["action_offset"] == 0
                    assert "tactile_ae" not in cfg and "train_view" not in cfg
                elif task in records.FR_TASKS:
                    assert "dit02" in p.parts and cfg["target"] == "absolute command +1 to +16"
                else:
                    assert cfg["objective"] == "factorial" and cfg["steps"] == 2500
    assert len(paths) == 84


def test_scope_disallows_trainers_interventions_and_updates():
    forbidden = {"backward", "step", "train", "train_one", "zero_grad", "AdamW", "autocast",
                 "path_readout", "conditioning", "load_bank", "load_task", "predict", "evaluate",
                 "swaps", "cuda", "load_group", "pair_origins", "set_device", "setattr", "patch"}
    for f in Path(records.__file__).parent.glob("*.py"):
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                symbol = ast.unparse(node.func).split(".")[-1]
                assert symbol not in forbidden, (f, node.lineno)
                if symbol == "bind":
                    assert len(node.args) == 4 and not node.keywords
                    assert ast.literal_eval(node.args[1]) == "block1"


def check_optimizer(text):
    tree = ast.parse(text)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    opt, = [node for node in calls if ast.unparse(node.func) == "torch.optim.AdamW"]
    assert len(opt.args) == 1 and ast.unparse(opt.args[0]) == "model.parameters()"
    options = {kw.arg: kw.value for kw in opt.keywords}
    assert ast.literal_eval(options["weight_decay"]) == .01 and ast.literal_eval(options["fused"])
    zero, = [node for node in calls if ast.unparse(node.func) == "opt.zero_grad"]
    assert ast.literal_eval(next(kw.value for kw in zero.keywords if kw.arg == "set_to_none"))
    assert any(ast.unparse(call.func) == "torch.nn.utils.clip_grad_norm_"
               and ast.literal_eval(call.args[1]) == 1. for call in calls)


@pytest.mark.parametrize("trainer", ["train_fr3_subtasks", "train_casr_crossed", "train_sim_codes"])
def test_all_parameters_in_one_adamw_group(trainer):
    check_optimizer((records.ROOT / "scripts" / (trainer + ".py")).read_text())


local = pytest.mark.skipif(os.environ.get("A1_REAL_EVIDENCE") != "1"
                           or os.environ.get("CUDA_VISIBLE_DEVICES") != "",
                           reason="requires the pinned private archives and CPU-only environment")


@local
def test_actual_tacmind_optimizer():
    check_optimizer(records.git_bytes(records.REV["tm"], "scripts/train_tacmind.py"))


@pytest.fixture(scope="module")
def first_episode():
    return records.fr_data("draw")


@local
@pytest.mark.parametrize("arm,idle", [("vision", 788993), ("query", 1), ("parallel", 0), ("hybrid", 0)])
def test_original_native_forward_and_gradients(first_episode, arm, idle):
    from scripts.diagnostics.hybrid_audit.code import native

    weights, norm, archive, info = records.checkpoint(first_episode, arm, 0)
    model = native.strict_model(weights, info)
    inputs = native.inputs(first_episode, norm)
    result = native.field_test(model, weights, first_episode, inputs)
    grads = result["grads"]
    assert grads["unused_numel"] == idle
    assert (grads["query_z_l2"] is not None) == (arm in ("query", "hybrid"))
    assert (grads["direct_z_l2"] is not None) == (arm in ("parallel", "hybrid"))
    assert result["errors"]["exact_sdpa"]
    assert archive.shape == (4, 8, 16, 8)
    native.verify_state(model, weights)
