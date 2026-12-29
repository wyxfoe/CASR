"""Small signed numeric fixtures. No simulator, policy or control directory."""
import csv
from hashlib import sha256
import io
import json

import numpy as np
import pytest

import adaptive_nf_clocks as nf
from adaptive_audit.core import MODES


def save(path, data):
    if path.suffix == ".npz":
        stream = io.BytesIO()
        np.savez_compressed(stream, **data)
        blob = stream.getvalue()
    else:
        blob = json.dumps(data).encode()
    path.write_bytes(blob)
    return sha256(blob).hexdigest()


def audit_csv(root, records):
    audit = root/"audit"
    audit.mkdir(exist_ok=True)
    fields = dict.fromkeys(k for row in records for k in row)
    with (audit/"episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    return audit


def episode(root, queue="T1", *, n=17, touch=True, pad=4, edit=None, seed=2, scene=None):
    """Build only files covered by the lightweight clock contract."""
    tac = queue != "U1"
    task, stride, hz = (nf.TM, 4, 20) if tac else (nf.UNI, 8, 60)
    if scene is None:
        scene = {"T1": 9001, "T2": 9114, "U1": 8801}[queue]
    rel = root/"rollout"/task/f"NF_s{seed}"/str(scene)
    media = root/"media"/task/f"NF_s{seed}"/str(scene)
    rel.mkdir(parents=True)
    media.mkdir(parents=True)
    key = dict(task=task, mode="NF", seed=seed, scene=scene, checkpoint_sha256="b"*64, revision="a"*40)
    verdict = dict(**key, success=False, steps=n, reason="private note that must not be exported")
    ticks = list(range(0, n, stride))
    g = np.empty((len(ticks), 20, 16, 3), np.float32)
    g[:] = [-1, .25, .75]
    g[0, :, :8, 1] = .75
    z = dict(time=np.arange(n+1)/hz)
    files = {"trajectory.npz": z}
    done = dict(verdict)
    row = dict(**verdict, queue=queue, requests=len(ticks), deployment_receipt=True, score_source="media")
    vi, ti, digests = [], [], []
    state = np.zeros(9 if tac else 8, np.float32)
    for t in ticks:
        ti.append([max(0, j) for j in range(t-31, t+1)])
        vi.append(ti[-1][::2]+[t])
        digests.append(dict(state=nf.array_sha(state), rgb="d"*64, touch="e"*64,
                            length=nf.array_sha(np.int64(min(31, t)))))
    if tac:
        done.update(group=queue, archive_complete=True, official_valid=True, gate_order=list(nf.GATES),
                    requests=len(ticks))
        gel = np.zeros((n+1, 5, 2, 3, 3), np.float32)
        z.update(gel_force_w=gel, joints=np.tile(state, (n+1, 1)))
        files["plans.npz"] = dict(t=np.array(ticks), gates=g)
        files["requests.json"] = [
            dict(**key, t=t, time_s=t*.05, executed=min(4, n-t), length=min(31, t), current_indices=[t]*4,
                 uses_touch=True, rgb_indices=vi[i], history_source_indices=vi[i][:-1], touch_indices=ti[i],
                 input_sha256=digests[i], gates_sha256=nf.array_sha(g[i]))
            for i, t in enumerate(ticks)]
        events = []
        onset, read = None, None
        if touch:
            # Load confirms at a control boundary. The next pad frame must also arrive.
            onset, confirm = 5*pad-4, 5*pad
            gel[pad, :, 0, 1, 0] = 1.
            read = 4*((pad+4)//4)
            events.append(dict(first_touch_tick=onset, last_tick=confirm, confirm_tick=confirm, touch_side="left",
                               cap="cap_horizontal", ambiguous=False, image_status="matched", touch_frame=pad,
                               touch_confirm_frame=pad+1, read_request_t=read, read_rgb_indices=json.dumps(vi[read//4])))
        contact = dict(first_read_request_t=read, first_fusion_read_t=read, first_touch_tick=onset)
        row.update(contact, first_read_rgb_indices=json.dumps(vi[read//4]) if read is not None else "")
        score = dict(episode=dict(**verdict, **contact, group=queue), events=events, official_valid=True,
                     checks=dict(verified_input_packets=len(ticks), unique_frames=dict(agentview=n+1, wristview=n+1)))
    else:
        done.update(replans=len(ticks))
        row.update(controller_local=True)
        physical = 238+2*np.arange(n+1)
        cam = np.tile(np.arange(n+1)[:, None], (1, 2))
        z.update(physical=physical, render_physical=physical.copy(), camera_frame=cam, camera_timestamp=cam/hz,
                 t=np.array(ticks), gates=g, state=np.tile(state, (len(ticks), 1)),
                 input_sha256=np.array([list(x.values()) for x in digests], dtype="S64"),
                 length=np.minimum(ticks, 31), rgb_idx=np.array(vi), touch_idx=np.array(ti))
        files["claimed.json"] = dict(session=dict(gate_order=list(nf.GATES), prefix=8, clock_hz=60,
                                                input_sha256_order=list(digests[0])))
        files["result.json"] = dict(contact_initialization="official pre_move", scene=scene, policy="NF",
                                    train_seed=seed, clock_hz=60, physical_hz=120)
        press = np.ones((n+1, 2))
        if not touch:
            press[0, 0] = 0
        files["controller.npz"] = dict(physics=physical.copy(), press_mm=press)
        score = dict(**verdict, png_frames_per_stream=n+1, head_unique_png=n+1, wrist_unique_png=n+1)
    if edit:
        edit(row, done, score, files)
    hashes = {name: save(rel/name, data) for name, data in files.items()}
    done["sha256" if tac else "hashes"] = hashes
    row["trajectory_sha256"] = hashes["trajectory.npz"]
    row["receipt_sha256"] = save(rel/"completed.json", done)
    score["receipt_sha256" if tac else "completed_sha256"] = row["receipt_sha256"]
    if not tac:
        score["trajectory_sha256"] = row["trajectory_sha256"]
    row["score_sha256"] = save(media/"score.json", score)
    return row, rel, media


def export(root, records):
    audit = audit_csv(root, records)
    summary = nf.run(root, audit, root/"out")
    table = (root/"out/nf_clocks.csv").read_bytes()
    report = (root/"out/summary.json").read_bytes()
    assert json.loads(report) == summary
    assert summary["episodes_sha256"] == sha256((audit/"episodes.csv").read_bytes()).hexdigest()
    assert summary["nf_clocks_sha256"] == sha256(table).hexdigest()
    for needle in (str(root), "private note", "e"*64, "b"*64, "press_mm", "gel_force_w"):
        assert needle.encode() not in table+report
    return list(csv.DictReader(io.StringIO(table.decode()))), summary


def test_joint_clocks_full_and_partial_history(tmp_path):
    records = [episode(tmp_path, q, n=35)[0] for q in ("U1", "T2", "T1")]
    data, report = export(tmp_path, records)
    assert report["episodes"] == 3 and report["rows"] == len(data) == 9
    assert {q: s["episodes"] for q, s in report["queues"].items()} == dict(T1=1, T2=1, U1=1)
    for q, stride, past in (("T1", 4, [0]*14+[1, 3]), ("T2", 4, [0]*14+[1, 3]),
                            ("U1", 8, [0]*12+[1, 3, 5, 7])):
        first, history, contact = [r for r in data if r["queue"] == q]
        assert [r["clock"] for r in (first, history, contact)] == list(nf.CLOCKS)
        assert first["t"] == first["length"] == first["valid_history"] == first["touch_can_affect"] == "0"
        assert first["past_indices"] == "[]" and first["past_distinct"] == first["unmasked_tokens"] == "0"
        assert first["gf_raw"] == "-1" and first["gq_mean"] == "0.5" and first["gh_mean"] == "0.75"
        assert first["positive_gate_pairs"] == "320" and first["first_path_t"] == first["first_gated_t"] == str(stride)
        assert first["source_frames_unique"] == "1" and first["first_touch_change_t"] == ""
        assert history["t"] == history["length"] == str(stride)
        assert json.loads(history["past_indices"]) == past
        assert int(history["past_distinct"]) == len(set(past))
        assert history["slot0_distinct"] == "1" and history["slot1_distinct"] == history["past_distinct"]
        assert int(history["past_unpadded"]) == stride//2 and int(history["touch_distinct"]) == stride+1
        assert history["valid_history"] == history["touch_can_affect"] == "1"
        assert history["unmasked_slots"] == "2" and history["unmasked_tokens"] == "64"
        assert contact["first_contact_path_t"] == "8" and contact["first_contact_path_status"] == "open"
        if q == "U1":
            assert first["first_contact_in_window"] == "1" and first["first_contact_can_affect"] == "0"
            assert history["first_contact_can_affect"] == "1" and contact["t"] == "0"
        else:
            assert contact["t"] == "8" and contact["first_force_tick100"] == "16"
            assert history["first_contact_can_affect"] == "0" and contact["pad_confirm_frame"] == "5"
        stats = report["queues"][q]
        assert stats["requests"] == (35+stride-1)//stride and stats["masked_requests"] == 1
        assert stats["first_contact_path_t"] == {"8": 1}


@pytest.mark.parametrize("queue", ["T1", "U1"])
def test_missing_clock_is_not_imputed(tmp_path, queue):
    row, _, _ = episode(tmp_path, queue, n=1, touch=False)
    (first, history, contact), summary = export(tmp_path, [row])
    assert first["first_path_t"] == history["t"] == contact["t"] == ""
    assert history["status"] == "no_history_request" and contact["status"] != "observed"
    assert not contact["valid_history"] and not contact["first_contact_can_affect"]
    assert summary["queues"][queue]["first_contact_path_t"] == {"unknown": 1}
    assert summary["queues"]["T2"]["episodes"] == 0


def test_missing_pressure_does_not_cancel_image_or_history(tmp_path):
    row, rel, _ = episode(tmp_path, "U1")
    row["controller_local"] = False
    (rel/"controller.npz").unlink()
    (first, history, contact), _ = export(tmp_path, [row])
    assert first["touch_distinct"] == "1" and contact["status"] == "no_local_pressure_record"
    assert history["touch_can_affect"] == "1" and history["first_contact_can_affect"] == ""


def test_no_file_discovery_or_unsigned_rows(tmp_path):
    row, _, _ = episode(tmp_path)
    # No directories exist for these two keys. An unrelated completed episode is also absent from the audit.
    episode(tmp_path, "T2")
    data, summary = export(tmp_path, [dict(row, mode="V", scene=9002),
                                      dict(row, scene=9003, deployment_receipt=False), row])
    assert summary["nf_candidates"] == 2 and summary["episodes"] == 1
    assert len(data) == 3 and all(r["scene"] == "9001" for r in data)
    assert summary["queues"]["T1"]["excluded"][0]["scene"] == 9003
    assert summary["queues"]["T2"]["episodes"] == 0
    with pytest.raises(ValueError, match="already exists"):
        nf.run(tmp_path, tmp_path/"audit", tmp_path/"out")


def test_no_nf_episodes(tmp_path):
    row, _, _ = episode(tmp_path)
    data, report = export(tmp_path, [dict(row, mode="Full")])
    assert not data and report["episodes"] == report["nf_candidates"] == 0


@pytest.mark.parametrize("change", [{}, {"scene": "9999"}, {"task": "../other"}, {"queue": "U1"},
                                    {"seed": "-1"}, {"score_source": "../other"}, {"receipt_sha256": "bad"}])
def test_reject_bad_whitelist_before_access(tmp_path, change, monkeypatch):
    row, _, _ = episode(tmp_path)
    audit = audit_csv(tmp_path, [dict(row, **change)] if change else [row, row])
    monkeypatch.setattr(nf, "Evidence", lambda path: pytest.fail("read before whitelist validation"))
    with pytest.raises(ValueError):
        nf.run(tmp_path, audit, tmp_path/"out")
    assert not (tmp_path/"out").exists()


@pytest.mark.parametrize("file", ["completed.json", "score.json", "plans.npz", "trajectory.npz",
                                  "requests.json", "controller.npz", "claimed.json", "result.json"])
def test_verify_every_consumed_digest(tmp_path, file):
    row, rel, media = episode(tmp_path, "U1" if file in {"controller.npz", "claimed.json", "result.json"} else "T2")
    path = (media if file == "score.json" else rel)/file
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(ValueError, match="checksum"):
        export(tmp_path, [row])
    assert not (tmp_path/"out").exists()


@pytest.mark.parametrize("case", ["direct", "nan", "off_grid", "history", "packet", "read", "read_indices", "gel",
                                  "identity", "camera", "controller", "touch_idx", "gate_order", "audit_hash"])
def test_reject_inconsistent_signed_records(tmp_path, case):
    def edit(row, done, score, files):
        z = files["trajectory.npz"]
        if case == "direct":
            z["gates"][0, 0, 0, 0] = 0
        elif case == "nan":
            z["gates"][-1, -1, -1, 2] = np.nan
        elif case == "off_grid":
            z["t"][1] = 7
        elif case == "history":
            files["requests.json"][1]["rgb_indices"][-2] = 4
        elif case == "packet":
            files["requests.json"][0]["gates_sha256"] = "f"*64
        elif case == "read_indices":
            row["first_read_rgb_indices"] = "[0]"
        elif case == "read":
            score["events"][0]["read_request_t"] = 4
        elif case == "gel":
            z["gel_force_w"][4, 0] = 0
        elif case == "identity":
            done["mode"] = "V"
        elif case == "camera":
            z["camera_timestamp"][4] = z["camera_timestamp"][3]
        elif case == "controller":
            files["controller.npz"]["physics"][0] += 1
        elif case == "touch_idx":
            z["touch_idx"][0, 0] = 1
        elif case == "gate_order":
            files["claimed.json"]["session"]["gate_order"] = ["gq", "gh", "gf"]
    queue = "T2" if case in ("history", "packet", "read", "read_indices", "gel", "identity") else "U1"
    row, _, _ = episode(tmp_path, queue, edit=edit)
    if case == "audit_hash":
        row["trajectory_sha256"] = "f"*64
    with pytest.raises(ValueError):
        export(tmp_path, [row])
    assert not (tmp_path/"out").exists()


def test_unknown_touch_after_valid_history(tmp_path):
    def edit(row, done, score, files):
        score["events"][0].update(read_request_t=None, image_status="no_new_matched_pair")
        row["first_read_rgb_indices"] = ""
        for r in (row, score["episode"]):
            r.update(first_read_request_t=None, first_fusion_read_t=None)
    row, _, _ = episode(tmp_path, edit=edit)
    (first, history, contact), _ = export(tmp_path, [row])
    assert contact["first_force_tick100"] == "16" and contact["status"] == "no_confirmed_pad_request"
    assert first["first_contact_path_t"] == history["first_contact_can_affect"] == ""


def test_zero_gate_does_not_turn_evidence_into_effect(tmp_path):
    def edit(row, done, score, files):
        files["trajectory.npz"]["gates"][1, ..., 1] = 0.
    row, _, _ = episode(tmp_path, "U1", edit=edit)
    (_, history, _), summary = export(tmp_path, [row])
    assert history["valid_history"] == "1" and history["touch_can_affect"] == "0"
    assert history["first_path_t"] == "8" and history["first_gated_t"] == history["first_contact_path_t"] == "16"
    assert summary["queues"]["U1"]["touch_can_affect_requests"] == 1


def test_full_history_contact_and_earlier_packet_change(tmp_path):
    def edit(row, done, score, files):
        files["requests.json"][8]["input_sha256"]["touch"] = "f"*64
        score["checks"]["unique_frames"]["wristview"] -= 1
    row, rel, media = episode(tmp_path, "T2", n=37, pad=32, edit=edit)
    (media/"score.json").rename(rel/"score.json")
    row["score_source"] = "rollout"
    (_, history, touch), summary = export(tmp_path, [row])
    assert history["first_touch_change_t"] == "32" and history["first_touch_t"] == "36"
    assert touch["t"] == "36" and touch["request_i"] == "9" and touch["length"] == "31"
    assert json.loads(touch["past_indices"]) == list(range(5, 36, 2))
    assert touch["past_distinct"] == touch["past_unpadded"] == "16"
    assert touch["slot0_distinct"] == touch["slot1_distinct"] == "8"
    assert touch["source_frames_unique"] == "0" and touch["first_contact_can_affect"] == "1"
    assert summary["queues"]["T2"]["first_contact_path_t"] == {"36": 1}


def test_initial_touch_can_expire_before_nonzero_gates(tmp_path):
    def edit(row, done, score, files):
        files["trajectory.npz"]["gates"][1:4, ..., 2] = 0.
        del score["head_unique_png"]
    row, _, _ = episode(tmp_path, "U1", n=33, edit=edit)
    (first, history, contact), _ = export(tmp_path, [row])
    assert first["first_gated_t"] == "32" and first["first_contact_path_t"] == ""
    assert first["first_contact_path_status"] == "expired"
    assert contact["source_frames_unique"] == "" and contact["first_contact_can_affect"] == "0"
    assert history["first_contact_in_window"] == "1" and history["touch_can_affect"] == "0"


def test_empty_audit_with_only_stable_columns(tmp_path):
    audit = tmp_path/"audit"
    audit.mkdir()
    (audit/"episodes.csv").write_text("queue,task,mode,seed,scene,success,steps,reason,checkpoint_sha256,receipt_sha256\n")
    report = nf.run(tmp_path, audit, tmp_path/"out")
    assert report["episodes"] == report["rows"] == 0
    assert all(s["requests"] == 0 for s in report["queues"].values())


def test_protect_input_and_indirect_records(tmp_path):
    row, rel, _ = episode(tmp_path)
    audit = audit_csv(tmp_path, [row])
    for folder in (audit, tmp_path/"media", rel):
        with pytest.raises(ValueError, match="overlaps"):
            nf.run(tmp_path, audit, folder/"out")
    path = rel/"plans.npz"
    path.rename(tmp_path/"elsewhere")
    path.symlink_to(tmp_path/"elsewhere")
    with pytest.raises(ValueError, match="indirect"):
        nf.run(tmp_path, audit, tmp_path/"out")
    assert not (tmp_path/"out").exists()


def test_complete_development_grid_reads_only_nf(tmp_path):
    records = []
    for queue, scenes in nf.SCENES.items():
        task = nf.UNI if queue == "U1" else nf.TM
        for seed in nf.SEEDS:
            for scene in scenes:
                row, _, _ = episode(tmp_path, queue, scene=scene, seed=seed)
                # Other modes have no backing files and deliberately share the placeholder digests.
                records.extend(dict(row, mode=mode) for mode in MODES[task])
    data, report = export(tmp_path, records[::-1])
    assert len(records) == 660 and report["episodes"] == 75 and len(data) == 225
    assert {q: s["episodes"] for q, s in report["queues"].items()} == dict(T1=15, T2=45, U1=15)
    assert all(row["mode"] == "NF" for row in data)


@pytest.mark.parametrize("column", ["receipt_sha256", "score_sha256", "revision", "checkpoint_sha256"])
def test_reject_reused_digest_or_changed_model(tmp_path, column, monkeypatch):
    first = episode(tmp_path, "T1")[0]
    second = episode(tmp_path, "T2")[0]
    second[column] = first[column] if column.startswith(("receipt", "score")) else "c"*len(first[column])
    monkeypatch.setattr(nf, "Evidence", lambda path: pytest.fail("invalid whitelist opened"))
    with pytest.raises(ValueError):
        export(tmp_path, [first, second])
