"""Verify the 660 frozen keys, then sample original trajectories without looking at rankings."""

import hashlib
from collections import Counter

from .common import (ADAPTIVE, TAC, UNI, Key, check, episode, grid, index,
                     key_for, keys_equal, read_csv, read_json, require)
from .native import tac_result, tac_trajectory, uni_trajectory


def sample_keys(rows):
    """One minimum SHA-256 of the joint key per (queue, outcome, training seed)."""
    strata = {}
    for key, row in rows.items():
        group = key.queue, row["success"], key.seed
        rank = hashlib.sha256(",".join(key).encode("ascii")).digest()
        if group not in strata or rank < strata[group][0]:
            strata[group] = rank, key
    return sorted(key for _, key in strata.values())


def events_by_book(ledger, books):
    events = {}
    for event in ("grant", "issued", "native_complete", "archived"):
        def name(row):
            if event == "archived":
                return row["name"]
            return f"{row['queue'][0]}_{row['index']:03d}"

        events[event] = index((r for r in ledger if r["event"] == event), name, event)
        keys_equal(events[event], books, event)
    return events


def terminal(control, sums, events, book, key, model, row, proof, ledger, archive, scenes):
    grant_name, receipt_name = f"grants/{book}_1.json", f"receipts/{book}.json"
    media_name = f"media/{book}.json"
    grant = read_json(control / grant_name, sums[grant_name])
    end = read_json(control / receipt_name, sums[receipt_name])
    media = read_json(control / media_name, sums[media_name])
    common = dict(**key.identity, checkpoint_sha256=model["checkpoint_sha256"],
                  revision=model["inference_version"])
    check(grant, key, **common, attempt=1, run_id=ADAPTIVE, config_hash=row["config_hash"])
    check(end, key, **common, out=grant["out"])
    for event in ("grant", "issued", "native_complete"):
        check(events[event][book], book, run_id=ADAPTIVE, job=grant)
    check(events["grant"][book], book, sha256=sums[grant_name])
    check(events["native_complete"][book], book, receipt_sha256=sums[receipt_name],
          success=end["success"], steps=end["steps"])
    check(events["archived"][book], book, **media)
    check(media, book, name=book, logical_path=key.path, archive_sha256=proof["archive_sha256"],
          receipt_sha256=proof["receipt_sha256"], score_sha256=proof["score_sha256"])
    check(media["video"], book, sha256=proof["video_sha256"], codec_name="h264",
          nb_read_frames=str(end["steps"]+1))
    values = dict(success=str(end["success"]), steps=str(end["steps"]), reason=end["reason"],
                  checkpoint_sha256=model["checkpoint_sha256"], revision=model["inference_version"])
    check(proof, key, **values, noise="0", protocol=ADAPTIVE, source="reuse")
    # The frozen U1 episode field is empty. Its split is bound through the training receipt.
    fields = ("score_sha256", "receipt_sha256", "trajectory_sha256", "video_sha256")
    check(row, key, **values, split_sha256=model["split_sha256"] if key.task == TAC else "",
          score_source="media", deployment_receipt="True", **{f: proof[f] for f in fields})
    check(archive, key, key=book, group=key.queue, task=key.task, mode=key.mode, seed=key.seed,
          scene=key.scene, native="rollout/" + key.path, termination=end["reason"],
          **{name: proof[name] for name in ("success", "steps", "checkpoint_sha256",
             "receipt_sha256", "score_sha256", "archive_sha256", "video_sha256")})
    check(ledger, key, book=book, status="valid", grants="1", completed="True", executed="True",
          official_success=proof["success"], control_success=proof["success"],
          control_received="True", control_steps=proof["steps"], control_reason=end["reason"],
          config_hash=row["config_hash"],
          grant_sha256=sums[grant_name], control_sha256=sums[receipt_name])
    lift = None
    if key.task == TAC:
        check(end, key, ok=True, consumed=True, official_valid=True, archive_complete=True,
              group=key.queue, scene_seed=int(key.scene), train_seed=int(key.seed), gaps=[],
              layout=scenes[int(key.scene)], split_sha256=model["split_sha256"],
              requests=(end["steps"]+3)//4, frames=end["steps"]+1)
        check(end["geometry"], key, matches=True)
        check(end["dispatched"], key, run_id=ADAPTIVE, config_hash=row["config_hash"], attempt=1)
        lift = int(bool(row["target_lift_i"]))
        check(row, key, correct_lift=str(lift), placement_den=str(lift),
              correct_lift_without_success=str(lift * (not end["success"])))
        require(lift or not end["success"], "success without lift")
        hashes = end["sha256"]
    else:
        check(end, key, completed_sha256=proof["receipt_sha256"], choice=row["choice"],
              goal=row["goal"], replans=(end["steps"]+7)//8)
        hashes = end["hashes"]
    require(hashes["trajectory.npz"] == proof["trajectory_sha256"]
            and hashes["reset.json"] == proof["reset_sha256"], f"{key} reset or trajectory")
    return episode(key, ADAPTIVE, proof, end["success"], end["steps"], end["reason"], lift)


def spot_check(run, key, row, ref):
    root = run / "rollout" / key.path
    end = read_json(root / "completed.json", row["receipt_sha256"])
    score = read_json(run / "media" / key.path / "score.json", row["score_sha256"])
    values = dict(**key.identity, checkpoint_sha256=row["checkpoint_sha256"],
                  success=bool(row["success"]), steps=row["steps"], reason=row["reason"])
    check(end, key, **values)
    if key.task == UNI:
        hashes = end["hashes"]
        check(read_json(root / "official.json", hashes["official.json"]), key, **values)
        check(score, key, **values, completed_sha256=row["receipt_sha256"])
        uni_trajectory(root, key, hashes, row["checkpoint_sha256"], end["success"],
                       end["steps"], end["reason"])
        return hashes["official.json"]
    hashes = end["sha256"]
    raw = read_json(root / "results.json", hashes["results.json"])
    native = tac_result(raw, key, row["checkpoint_sha256"], [int(key.scene)])
    check(native, key, success=end["success"], steps=end["steps"], reason=end["reason"])
    lift = tac_trajectory(root, key, hashes, native, raw["success_contract"])
    check(score, key, official_valid=True, receipt_sha256=row["receipt_sha256"])
    check(score["episode"], key, **values, correct_lift=row["correct_lift"], target_lift_i=lift)
    require(ref["target_lift_i"] == ("" if lift is None else str(lift)), f"{key} lift time")
    return hashes["results.json"]


def internal(run, packet, locked, models, sums, ledger):
    control = run / "control/live_final"
    data = packet / "data"
    proof = index(read_csv(locked / "internal_proof.csv"), lambda r: key_for(r, "policy"), "proof")
    rows = index(read_csv(data / "episodes.csv"), key_for, "episodes")
    jobs = index((r for r in read_csv(data / "ledger.csv") if r["kind"] == "rollout"),
                 key_for, "public ledger")
    planned = index(read_csv(data / "rollout_plan.csv"),
                    lambda r: Key(r["queue"], r["task"], r["mode"], r["train_seed"], r["scene_id"]),
                    "rollout plan")
    archives = index(read_csv(data / "archive_index.csv"), lambda r: r["key"], "archive")
    for table in (proof, rows, planned, jobs):
        keys_equal(table, grid(), "internal episode keys")
    books = index(proof.values(), lambda r: r["book"], "proof book")
    keys_equal(archives, books, "archive keys")
    for folder in ("grants", "receipts", "media"):
        suffix = "_1.json" if folder == "grants" else ".json"
        keys_equal((p.name for p in (control / folder).iterdir()),
                   (book + suffix for book in books), folder)
    events = events_by_book(ledger, books)
    scenes = index(read_json(data / "scenes.json")["scenes"], lambda r: r["scene"], "scene")
    audited = {}
    for key, ref in rows.items():
        model = models[key.model]
        book = proof[key]["book"]
        check(planned[key], key, run_id=ADAPTIVE, attempt="1", config_hash=ref["config_hash"],
              train_hash=model["config_hash"])
        audited[key] = terminal(control, sums, events, book, key, model, ref, proof[key],
                                jobs[key], archives[book], scenes)
    require(Counter(k.queue for k, r in audited.items() if r["success"]) ==
            {"T1": 47, "T2": 153, "U1": 43}, "internal success counts")
    for r in read_csv(packet / "after/object_lifts.csv"):
        key = Key(r["queue"], TAC, r["mode"], r["seed"], r["scene"])
        check(rows[key], key, target_lift_i=r["cap_horizontal"], score_sha256=r["score_sha256"])
    samples = [dict(audited[k], native_sha256=spot_check(run, k, audited[k], rows[k]))
               for k in sample_keys(audited)]
    require(len(samples) == 18, "sampling strata")
    return audited, samples
