from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.eval_interventions import (cams, phase_donors, predict, prepare_windows, rest_frames,
                                        select_inputs, summarize_interventions, tact)
from scripts.eval_policy import donor_windows, evaluate_windows, prediction_hash, synthetic_policy


def test_frame_transforms_and_reference_template():
    t = torch.arange(32.).view(1, 1, 32, 1, 1).expand(1, 2, -1, 4, 4)
    video = t.unsqueeze(3).expand(-1, -1, -1, 3, -1, -1)
    assert torch.equal(tact(t, "shift")[:, :, 4:], t[:, :, :-4])
    assert torch.equal(tact(t, "repeat_last"), torch.full_like(t, 31))
    assert torch.equal(tact(t, "early"), torch.full_like(t, 1.5))
    ref = torch.arange(8.).reshape(1, 2, 1, 1, 2, 2)
    rest = rest_frames(ref, t)
    assert rest.shape == t.shape
    assert torch.equal(rest[:, :, :1, ::2, ::2], ref.squeeze(3))
    reversed_video = cams(video, "reverse_early")
    assert torch.equal(reversed_video[:, :, :24], video[:, :, :24].flip(2))
    assert torch.equal(reversed_video[:, :, 24:], video[:, :, 24:])
    shuffled = cams(video, "shuffle", 3)
    assert torch.equal(shuffled, cams(video, "shuffle", 3))
    assert torch.equal(shuffled.sort(2).values, video)


def test_preparation_visits_each_window_and_only_replaces_requested_modality():
    keys = [("a", 31), ("a", 71), ("b", 39), ("b", 111)]
    calls = []

    def sample(i, *, load_cams):
        assert load_cams
        calls.append(i)
        return {"tactile": torch.full((2, 32, 4, 4), float(i)),
                "cams": torch.full((2, 32, 3, 2, 2), float(i)),
                "proprio": torch.ones(15), "action": torch.zeros(16, 8), "action_now": torch.zeros(8)}

    dataset = SimpleNamespace(samples=keys, sample=sample)
    tokenizer = SimpleNamespace(encode_tactile=lambda t: t, rest=torch.ones(1, 2, 1, 1, 2, 2))
    video = SimpleNamespace(project=lambda m: m, encode_pooled=lambda x: x)
    rows = prepare_windows(dataset, {"a": [0, 1], "b": [2, 3]}, tokenizer, video,
                           0, ["phase_proxy", "rest", "donor"], ["donor"], "cpu")
    assert list(rows) == keys and calls == list(range(4))
    donors = {"phase_proxy": phase_donors(rows, keys), "donor": donor_windows(rows, 0)}
    assert donors["phase_proxy"][keys[1]] == keys[3]
    for w in keys:
        z, m = select_inputs(rows, w, "real", donors)
        for tag in ("tactile:donor", "tactile:phase_proxy", "video:donor"):
            other_z, other_m = select_inputs(rows, w, tag, donors)
            assert (other_z is z) == tag.startswith("video")
            assert (other_m is m) == tag.startswith("tactile")
    with pytest.raises(ValueError):
        phase_donors(keys[:2], keys)


@pytest.mark.parametrize("fusion", ["vision", "query"])
def test_donor_outputs_match_original_evaluation(fusion):
    policy, dataset = synthetic_policy()
    policy.model.casr.fusion = fusion
    groups = {"ep000": [0, 2], "ep001": [9]}
    device = torch.device("cpu")
    original = evaluate_windows(policy, dataset, groups, 2, device, None, 0,
                                lambda batch: (batch["tokens"], batch["memory"]))
    rows = {}
    for idx in (0, 2, 9):
        sample = dataset.sample(idx)
        rows[dataset.samples[idx]] = {
            "tokens": {"real": sample["tokens"][None]}, "memory": {"real": sample["memory"][None]},
            "proprio": sample["proprio"], "target": sample["action"], "anchor": sample["action_now"]}
    tags = ["real", "tactile:donor", "video:donor"]
    pred, diagnostics = predict(policy, rows, tags, {"donor": donor_windows(rows, 0)}, 0, device, None)
    report, arrays = summarize_interventions(rows, pred, diagnostics, 0)
    assert diagnostics["real"]["prediction_sha256"] == prediction_hash(original)
    assert report["windows"] == 3 and arrays["pred"].shape == (3, 3, 16, 8)
    for m in ("tactile", "video"):
        tag = m + ":donor"
        np.testing.assert_array_equal(pred[tag], np.stack([r[m].numpy() for r in original.values()]))
        tv = np.stack([r[m + "_read_change"].numpy() for r in original.values()]).mean((0, 2))
        np.testing.assert_allclose(diagnostics[tag]["all_solver_tv"], tv, atol=1e-7)
    assert (diagnostics["tactile:donor"]["action_shift"] == 0) == (fusion == "vision")
