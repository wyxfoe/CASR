"""Synthetic immutable package, lease transcript and dispatch fixtures."""
import hashlib
import io
import json
import tarfile

import pytest

from scripts.casr_st.inventory.acceptance import endpoints, native
from scripts.casr_st.inventory.acceptance.common import (NEW, RUN, SEEDS, digest, encoded, sha, token,
                                                       train_hash, variant)

H = "c"*64
G = "d"*40


def test_package_checks_both_the_manifest_and_the_git_source(tmp_path, monkeypatch):
    folder = tmp_path / "packages" / endpoints.TRAIN
    folder.mkdir(parents=True)
    archive = folder.with_suffix(".tar")
    body = b"print(1)\n"
    with tarfile.open(archive, "w") as f:
        item = tarfile.TarInfo("scripts/check.py")
        item.size = len(body)
        f.addfile(item, io.BytesIO(body))
    archive_sha = sha(archive.read_bytes())
    marker = folder / "archive.sha256"
    marker.write_text(f"{archive_sha}  {archive.name}\n")
    listing = folder / "source.sha256"
    listing.write_text(f"{sha(marker.read_bytes())}  ./archive.sha256\n{sha(body)}  ./scripts/check.py\n")
    monkeypatch.setattr(endpoints, "PACKAGE", sha(listing.read_bytes()))
    oid = hashlib.sha1(b"blob 9\0"+body).hexdigest()

    def git_tree(argv, **kwargs):
        assert argv[:2] == ["git", "ls-tree"] and endpoints.TRAIN in argv
        assert kwargs["env"]["GIT_NO_LAZY_FETCH"] == "1"
        return f"100644 blob {oid}\tscripts/check.py\0".encode()

    monkeypatch.setattr(endpoints.subprocess, "check_output", git_tree)
    value, files = endpoints.package(tmp_path)
    assert value == archive_sha and files == [dict(path="scripts/check.py", git_blob=oid, sha256=sha(body))]
    oid = G
    with pytest.raises(ValueError, match="content drift"):
        endpoints.package(tmp_path)
    archive.write_bytes(archive.read_bytes()+b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        endpoints.package(tmp_path)


def test_lease_uses_separate_start_and_log_clocks(tmp_path):
    directory = tmp_path / "leases/accept0"
    directory.mkdir(parents=True)
    started, logged, stopped = [f"2026-12-30T03:03:0{i}+08:00" for i in (0, 1, 4)]
    data = dict(identity=f"{endpoints.TRAIN} {endpoints.PACKAGE} cpu", started=started, finished=stopped,
                heartbeat=int(endpoints.datetime.fromisoformat(logged).timestamp()), command="python -u -m example",
                pid=1, lease_pid=2, exitcode=0)
    for k, value in data.items():
        (directory / k).write_text(str(value)+"\n")
    logfile = tmp_path / "logs/accept0.log"
    logfile.parent.mkdir()
    text = f"source.sha256: OK\nSTART accept0 {logged}\nACCEPTED 0 {{}}\nEXIT accept0 0 {stopped}\n"
    logfile.write_text(text)
    checked = endpoints.lease(tmp_path, "accept0")
    assert checked["began"] == checked["start"]+1
    for old, new in (("OK", "FAILED"), ("EXIT accept0 0", "EXIT accept0 1"), ("03:03:01", "03:03:05")):
        logfile.write_text(text.replace(old, new))
        with pytest.raises(ValueError):
            endpoints.lease(tmp_path, "accept0")


def test_native_final_and_dispatch_bind_identical_shaped_siblings(tmp_path, monkeypatch):
    root = tmp_path / RUN
    m, s, scene = "NF_SHORT", 2, 9101
    model = dict(mode=m, seed=s, checkpoint_sha256=H, git=G, inference_git=G, config_hash=train_hash(m, s),
                 parent_mode="NF", protocol_sha256=H, cache_sha256=H, split_sha256=H)
    job = dict(config_hash=digest([model["config_hash"], scene]), order="98", queue="T2")
    reg = {"episodes": {(m, s, scene): job}}
    actual = dict(task="recog07", mode=m, seed=s, scene=scene, checkpoint_sha256=H, revision=G)
    spec = dict(**variant(m), train_hash=model["config_hash"], protocol_sha256=H, cache_sha256=H,
                split_sha256=H, train_revision=G)
    signed = dict(**spec, run_id=RUN, config_hash=job["config_hash"])
    details = dict(success=True, steps=120, reason=native.SUCCESS)
    sources = dict.fromkeys(["adaptive_tac_rollout", "adaptive_tac_archive", "eval_tacmind",
                             "casr_st/rollout/consumer.py", "casr_st/rollout/archive.py"], H)
    receipt = dict(**details, **signed, dispatched=dict(signed, order=98, attempt=1),
                   sha256={"results.json": H}, renderer_revision=G, code_sha256=sources)
    final = dict(**details, job=dict(**actual, **signed, order=98, attempt=1, train_seed=s, scene_seed=scene,
                 out=str(root/"rollout/recog07/NF_SHORT_s2/9101"), group="T2"), receipt=H, native=H)
    path = root / "control/finals" / (token(m, s, scene)+".json")
    path.parent.mkdir(parents=True)
    path.write_bytes(encoded(final))
    dispatch = root / "control/registry/dispatch.json"
    dispatch.parent.mkdir()
    table = {f"{arm}_s{k}": {} for arm in NEW for k in SEEDS}
    table["NF_SHORT_s2"] = dict(**spec, checkpoint_sha256=H, revision=G)
    dispatch.write_bytes(encoded(table))
    monkeypatch.setattr(native, "source_hash", lambda rev, path: H)

    def verify():
        return native.provenance(root, model, scene, reg, receipt, actual, H)

    assert verify()[1]["visual_sampling"] == "short"
    for k, value in (("checkpoint_sha256", "a"*64), ("scene_seed", 9100), ("order", 1), ("attempt", 2),
                     ("parent_mode", "V"), ("mode", "NF_SPAVG"), ("train_hash", H)):
        path.write_bytes(encoded(dict(final, job=dict(final["job"], **{k: value}))))
        with pytest.raises(ValueError):
            verify()
    path.write_bytes(encoded(final))
    table["NF_SHORT_s2"]["spatial_rule"] = "avg"
    dispatch.write_bytes(encoded(table))
    with pytest.raises(ValueError):
        verify()


@pytest.mark.parametrize("reason,terminated,truncated,steps", [
    (native.SUCCESS, False, False, 211), (native.TIMEOUT, False, True, 552),
    (native.LIMIT, False, False, 552), (native.TERMINATED, True, False, 150)])
def test_original_terminal_types_and_reasons(monkeypatch, reason, terminated, truncated, steps):
    contract = {"fixture": 1}
    monkeypatch.setattr(native, "CONTRACT", sha(json.dumps(contract).encode()))
    ok = reason == native.SUCCESS
    model = dict(mode="V_SPAVG", seed=2, checkpoint_sha256=H, inference_git=G)
    ep = dict(seed=9001, status="completed", success=ok, terminated=terminated, truncated=truncated,
              goal_status={"success": ok}, reason=reason, steps=steps,
              perturbation=dict(enabled=False, kinds=[], object_scale=1.))
    report = dict(suite="tac_recog", task_id=7, backend="gsmini", model="V_SPAVG", train_seed=2,
                  checkpoint_sha256=H, revision=G, seeds=[9001], seed_start=9001, status="completed",
                  max_steps=552, success_timing="first_satisfied_control_step", score_type="nominal",
                  score_complete=True, development_only=True, scene_reset="fresh_per_seed", replan_every_steps=4,
                  control_hz=20., replan_hz=5., episodes_completed=1, episodes_requested=1,
                  success_contract=contract, successes=int(ok), success_rate=float(ok), episodes=[ep])
    assert native.terminal(report, model, 9001) == ep
    for wrong in (dict(ep, success=int(ok)), dict(ep, reason="unknown"), dict(ep, steps=553),
                  dict(ep, goal_status={"success": not ok}), dict(ep, seed=9002)):
        with pytest.raises(ValueError):
            native.terminal(dict(report, episodes=[wrong]), model, 9001)
