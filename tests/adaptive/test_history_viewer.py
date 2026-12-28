"""Check timestamp and identity filters without importing the simulator."""
from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def viewer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"scripts"))
    return import_module("adaptive_history_viewer")


def sample():
    obs = dict(queue="T1", mode="Full", seed="1", scene="9003", t="52",
               selection_request="False", current="0", hidden_both="True", history_supplies_position="True",
               at_or_after_read="True", visible_past="[21,29]", displacement_mm="[0.01,0.02]",
               past=str(list(range(21,53,2))))
    ep = dict(selection_request_t="152", mode="Full", steps="552", success="False", video_sha256="v")
    clip = dict(video_sha256="v", decoded_frames="553", fps="20")
    return obs, ep, clip


def test_history_pair_excludes_selection_and_unavailable(viewer):
    obs, ep, clip = sample()
    r = viewer.entry(obs,ep,clip)
    assert r["visible"] == [21,29] and r["read"] is True and not r["ok"]
    assert viewer.entry(dict(obs,selection_request="True"),ep,clip) is None
    assert viewer.entry(dict(obs,history_supplies_position=""),ep,clip) is None


@pytest.mark.parametrize("changed",[
    (0,{"visible_past":"[21,52]"}), (0,{"displacement_mm":"[0.1]"}), (0,{"current":"1"}),
    (0,{"t":"152"}), (0,{"displacement_mm":"[0.1,NaN]"}), (1,{"mode":"NH"}),
    (2,{"decoded_frames":"552"}), (2,{"fps":"60"}), (2,{"video_sha256":"other"}),
])
def test_history_must_use_real_past_and_exact_movie(viewer, changed):
    args = sample()
    args[changed[0]].update(changed[1])
    with pytest.raises(ValueError,match="mismatch"):
        viewer.entry(*args)


def test_left_pad_is_collapsed_and_unknown_is_distinct(viewer):
    obs, ep, clip = sample()
    obs.update(t="4",past="[0,1,3]",visible_past="[0,1]",at_or_after_read="")
    assert viewer.entry(obs,ep,clip)["read"] is None
