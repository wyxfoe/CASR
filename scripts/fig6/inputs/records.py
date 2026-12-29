"""Bind the Fig. 6 selection to independent timeline, training and terminal records."""
from __future__ import annotations

import csv
import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.adaptive_plan import authorize, encoded, read, require, sha
from scripts.paper_nf.E.evidence import PACKAGE, REVISION, RUN, verify_list
from scripts.paper_nf.E.prepare import LIVE, PUBLIC

ROOT = Path(__file__).resolve().parents[3]
ADAPTIVE = ROOT / "docs/results" / RUN
PAPER = ROOT / "docs/results/paper_nf_20261229_210100"
TIMES = (48, 52, 56)
VIEWS = {"agentview": "agent", "wristview": "wrist", "gsmini_left": "left", "gsmini_right": "right"}
SHAPES = {name: (448, 448, 3) if name.endswith("view") else (240, 320, 3) for name in VIEWS}
RAW = {"raw/" + name + ".rgb": name for name in VIEWS}
FROZEN = {
    "trajectories.csv": "16545ef6bc2d0c810ddd62c73b848d516b3de56b927606d97331dfd6234412aa",
    "requests.csv": "aec9a35a53cbc6c1b7cb5594cfa4740e790cf540b9e08bfaaba8633b823199cb",
    "weights.csv": "a313a42b8e108c85ece46b401b82a23920f4f721509b943c9df4d5e08cf5f117",
    "replay_jobs.csv": "a88c970f0431af6a1c34d0676840ccb7d954bcba115a667b3c93b3d80ead8bed",
}
PUBLISHED = {
    "tables/per_episode.csv": "7d482c92eda1c7a325d14b3a37c7df036df279686f124c152d3ddabbb886f02e",
    "tables/checkpoint_manifest.csv": "224b821d1a0e28dc8c633e5335a5006a32b3438cc6eb5190a2024f061029cb6b",
    "timeline/history/history_requests.csv.gz": "ddb7d54b38b367cb30799f6fbea7840c82fc740dd90c2dadc6985e2b1f8bfb86",
    "timeline/inputs/views.csv.gz": "be691a4c559daa523f427e3c188880c3393212ce51196c225c575c09e9954951",
    "timeline/increment/no_choice_views.csv.gz": "f1eb6389483982394858ddcf62bb1e058e6c305abc9ab9ba7522fe7b6778413a",
}
ACQUISITION = "b144742ecb8ded30718e2156298496971e9f5ee0"


def checked(path, digest):
    require(path.is_file() and not path.is_symlink() and sha(path) == digest, "file identity " + path.name)


def dump(path, data):
    with path.open("xb") as f:
        f.write(encoded(data))


def rows(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def unique(items, key):
    result = {}
    for item in items:
        index = key(item)
        require(index not in result, f"duplicate identity {index}")
        result[index] = item
    return result


def matches(row, **fields):
    for k, v in fields.items():
        require(row[k] == v and type(row[k]) is type(v), "inconsistent " + k)


def identity(row):
    return row["mode"], int(row["seed"])


def episode_key(row):
    return (*identity(row), int(row["scene"]))


def verify_clocks(track, request, audit, record):
    """Exact causal support. Historical display frame 27 occurs once among the 16 inputs."""
    t = int(request["request_t"])
    hist = list(range(t-31, t, 2))
    require(t in TIMES and 27 in hist[:8], "outside Fig. 6")
    matches(request, **{k: track[k] for k in ("archive_key", "source_mode", "train_seed", "scene", "noise_id")},
            early_indices="|".join(map(str, hist[:8])), late_indices="|".join(map(str, hist[8:])),
            mask="1", length="31", executed="4", current_agent="0", current_wrist="0",
            position="history_only", reference_t="27")
    matches(audit, key=track["archive_key"], queue=track["queue"], scene=track["scene"],
            mode=track["source_mode"], seed=track["train_seed"], t=str(t),
            history_source_indices="|".join(map(str, hist)), uses_touch=str(int(track["source_mode"] == "NF")),
            **{k: request[k] for k in ("mask", "length", "executed", "current_agent",
                                      "current_wrist", "position", "visible_past")})
    require({25, 27, 29} <= set(map(int, audit["visible_past"].split("|"))), "reference visibility")
    matches(record, t=t, time_s=t*.05, mode=track["source_mode"], seed=int(track["train_seed"]),
            train_seed=int(track["train_seed"]), scene=int(track["scene"]), scene_seed=int(track["scene"]),
            length=31, executed=4, uses_touch=track["source_mode"] == "NF",
            rgb_indices=[*hist, t], current_indices=[t]*4, history_source_indices=hist,
            touch_indices=list(range(t-31, t+1)))


def frame_clocks(frames, trace):
    require(len(frames) == trace["steps"]+1, "frame index length")
    for i, row in enumerate(frames):
        matches(row, scene_seed=trace["scene"], t=i, time_s=i*.05,
                sim_step=trace["first_counter"]+i, request_t=i//4*4 if i < trace["steps"] else None)
        require(set(row["sha256"]) == set(VIEWS)
                and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in row["sha256"].values()),
                "incomplete four-stream frame index")


def check_contact(track, z, records, score):
    """Force is independently measured at 100 Hz. Read time also needs the signed pad evidence."""
    from adaptive_audit.stages import read_time

    event = score["events"][0]
    load = (z["gel_force_w"][1:] != 0).any(axis=(2, 4)).reshape(-1, 3)
    sustained = np.lib.stride_tricks.sliding_window_view(load, 5, axis=0).all(axis=-1)
    onset = int(np.flatnonzero(sustained.any(1))[0]) + 1
    require(240 < onset <= 250 and onset == int(track["first_touch_tick"])
            and np.flatnonzero(sustained[onset-1]).tolist() == [2], "first sustained contact")
    matches(event, cap="cap_crosshatch", first_touch_tick=onset, confirm_tick=onset+4,
            ambiguous=False, read_request_t=52)
    require(read_time(event, z, records) == 52 and event["touch_confirm_frame"] <= 52,
            "read clock or paired tactile confirmation")
    matches(score["episode"], first_probe=track["first_probe"], first_probe_target=0, first_touch_tick=onset,
            first_read_request_t=52, first_fusion_read_t=52 if track["source_mode"] == "NF" else None)
    return {k: event[k] for k in ("cap", "first_touch_tick", "confirm_tick", "touch_frame",
                                  "touch_confirm_frame", "touch_side", "read_request_t")}


@dataclass
class Episode:
    meta: dict
    folder: Path
    members: dict
    frames: list
    trace: dict
    z: dict
    plans: dict
    records: dict
    views: dict
    contact: dict
    score: Path
    media: Path

    @property
    def key(self):
        return self.meta["key"]


class Selection:
    def __init__(self, reference, run):
        self.run = run
        self.live = run / "control/live_final"
        for path, value in FROZEN.items():
            checked(reference / path, value)
        for path, value in PUBLISHED.items():
            checked(PAPER / path, value)
        checked(ADAPTIVE / "SHA256SUMS", PUBLIC)
        checked(self.live / "SHA256SUMS", LIVE)
        data = ADAPTIVE / "data"
        verify_list(ADAPTIVE, "SHA256SUMS", ["checks/snapshot.json", "data/sources.json",
                    "data/episodes.csv", "data/archive_index.csv", "data/models.csv", "data/deployment.csv",
                    "data/frozen.json", "data/scenes.json"])
        checked(self.live / "snapshot.json", sha(ADAPTIVE / "checks/snapshot.json"))
        checked(run / "control/frozen.json", sha(data / "frozen.json"))
        sources = read(data / "sources.json")
        require(sources["deploy"] == dict(revision=REVISION, package_sha256=PACKAGE)
                and sources["sim2"]["revision"] == ACQUISITION, "incorrect deployment or recorder revision")
        self.tracks = unique(rows(reference / "trajectories.csv"), lambda r: r["archive_key"])
        keys = set(self.tracks)
        self.requests = unique(rows(reference / "requests.csv"), lambda r: (r["archive_key"], int(r["request_t"])))
        self.audit = unique((r for r in rows(PAPER / "timeline/history/history_requests.csv.gz")
                             if r["key"] in keys and int(r["t"]) in TIMES), lambda r: (r["key"], int(r["t"])))
        require(len(keys) == 13 and self.requests.keys() == self.audit.keys()
                == {(k, t) for k in keys for t in TIMES}, "frozen request multiplicity")
        views = (r for name in PUBLISHED if name.endswith("views.csv.gz")
                 for r in rows(PAPER / name) if r["key"] in keys)
        self.views = unique(views, lambda r: (r["key"], int(r["frame"])))
        self.archive = unique((r for r in rows(data / "archive_index.csv") if r["key"] in keys), lambda r: r["key"])
        self.public = unique((r for r in rows(PAPER / "tables/per_episode.csv") if r["book"] in keys),
                             lambda r: r["book"])
        self.episodes = unique((r for r in rows(data / "episodes.csv") if r["task"] == "recog07"), episode_key)
        self.models = unique((r for r in rows(data / "models.csv") if r["task"] == "recog07"), identity)
        self.deploy = unique((r for r in rows(data / "deployment.csv") if r["task"] == "recog07"), identity)
        self.weights = unique(rows(reference / "weights.csv"), identity)
        self._check_training()

    def _check_training(self):
        """Receipt identity only. Model byte checks are separate from this CPU-only pass."""
        bank = self.run / "cache/recog07/complete.json"
        checkpoints = unique((r for r in rows(PAPER / "tables/checkpoint_manifest.csv")
                              if r["task"] == "recog07" and r["version"] == "adaptive_v1"), identity)
        for index, w in self.weights.items():
            mode, seed = index
            matches(checkpoints[index], **w)
            model, deploy = self.models[index], self.deploy[index]
            checked(bank, model["cache_sha256"])
            matches(read(bank), sensor_sha256=w["sensor_sha256"])
            matches(model, updates="8000", config_hash=w["config_hash"], split_sha256=w["split_sha256"],
                    receipt_sha256=w["training_receipt_sha256"], checkpoint_sha256=w["checkpoint_sha256"])
            matches(deploy, status="valid", revision=REVISION)
            folder = self.run / f"train/recog07/{mode}_s{seed}"
            checked(folder / "completed.json", model["receipt_sha256"])
            done = read(folder / "completed.json")
            checked(folder / "manifest.json", done["sha256"]["manifest.json"])
            matches(done, task="recog07", mode=mode, seed=seed, steps=8000, optimizer_steps=8000,
                    config_hash=w["config_hash"], split_sha256=w["split_sha256"], cache_sha256=model["cache_sha256"],
                    stats_sha256=json.loads(checkpoints[index]["norm"]))
            require(done["sha256"]["model.pt"] == w["checkpoint_sha256"]
                    and authorize(self.run, "recog07", mode, seed)["config_hash"] == w["config_hash"],
                    "training identity")
            path = self.run / f"control/deploy_recog07_{mode}_s{seed}.json"
            checked(path, deploy["sha256"])
            matches(read(path), valid=True, task="recog07", mode=mode, seed=seed, revision=REVISION,
                    bank_sha256=model["cache_sha256"], checkpoint_sha256=w["checkpoint_sha256"])

    def episode(self, key):
        from adaptive_tac_archive import GATES, check_plans, official
        from recog07_freeze_report_trace import arrays, noise_hash, trace_checks
        from recog07_freeze_rollout_archive import check_commands

        tr = self.tracks[key]
        mode, seed, scene = tr["source_mode"], int(tr["train_seed"]), int(tr["scene"])
        idx, pub = self.archive[key], self.public[key]
        ep, model = self.episodes[mode, seed, scene], self.models[mode, seed]
        checkpoint = model["checkpoint_sha256"]
        base = f"recog07/{mode}_s{seed}/{scene}"
        signed = authorize(self.run, "recog07", mode, seed, scene)
        common = dict(task="recog07", scene=str(scene), mode=mode, seed=str(seed),
                      receipt_sha256=tr["receipt_sha256"], checkpoint_sha256=checkpoint)
        matches(idx, **common, group=tr["queue"], native="rollout/"+base, archive="evidence/"+base+".tar.zst",
                score="media/"+base+"/score.json")
        for row in (pub, ep):
            matches(row, **common, queue=tr["queue"], trajectory_sha256=tr["trajectory_sha256"],
                    config_hash=signed["config_hash"], revision=REVISION, score_sha256=idx["score_sha256"],
                    **{k: tr[k] for k in ("first_probe", "first_probe_target", "first_touch_tick",
                                          "first_read_request_t", "target_slot")})
        matches(pub, noise_id="0", protocol_id=RUN, scene_seed=str(scene))
        matches(tr, source_checkpoint_sha256=checkpoint, revision=REVISION, noise_id="0")
        matches(ep, deployment_receipt="True", split_sha256=model["split_sha256"])
        paths = [f"receipts/{key}.json", f"media/{key}.json", f"grants/{key}_1.json"]
        verify_list(self.live, "SHA256SUMS", paths)
        rec, media, grant = (read(self.live / name) for name in paths)
        folder = self.run / idx["native"]
        checked(folder / "completed.json", idx["receipt_sha256"])
        c = read(folder / "completed.json")
        require(rec["ok"] and c == {k: v for k, v in rec.items() if k not in ("out", "ok")},
                "terminal receipt disagrees with live ledger")
        matches(media, name=key, logical_path=base, archive=idx["archive"], archive_sha256=idx["archive_sha256"],
                receipt_sha256=idx["receipt_sha256"], score_sha256=idx["score_sha256"], storage=idx["store"],
                bytes=int(idx["bytes"]), member_count=int(idx["member_count"]), source_bytes=int(idx["source_bytes"]))
        source = dict(task="recog07", mode=mode, seed=seed, scene=scene, revision=REVISION,
                      checkpoint_sha256=checkpoint)
        matches(grant, **source, attempt=1, run_id=RUN, config_hash=signed["config_hash"], out=rec["out"])
        matches(c, **source, group=tr["queue"], scene_seed=scene, train_seed=seed,
                gate_order=list(GATES), official_valid=True, archive_complete=True, gaps=[], consumed=True,
                split_sha256=model["split_sha256"], steps=int(ep["steps"]), frames=int(idx["frames"]),
                scenes_sha256=sha(ADAPTIVE / "data/scenes.json"))
        matches(c["dispatched"], run_id=RUN, attempt=1, config_hash=signed["config_hash"])
        for name, digest in c["code_sha256"].items():
            require(name.isidentifier(), "invalid source name")
            checked(ROOT / "scripts" / f"{name}.py", digest)
        members = dict(c["sha256"], **{"completed.json": idx["receipt_sha256"]})
        require(len(members) == int(idx["member_count"]) and RAW.keys() <= members.keys()
                and members["trajectory.npz"] == tr["trajectory_sha256"], "incomplete signed member list")
        for name in members.keys() - RAW.keys():
            require(Path(name).name == name, "invalid filename")
            checked(folder / name, members[name])
        scorefile = self.run / idx["score"]
        checked(scorefile, idx["score_sha256"])
        score = read(scorefile)
        matches(score, receipt_sha256=idx["receipt_sha256"], native_sha256=members["results.json"],
                official_valid=True)
        row = official(read(folder / "results.json"), c)
        matches(row, steps=c["steps"], success=c["success"], reason=c["reason"])
        require(str(row["success"]) == ep["success"] == idx["success"], "verdict disagreement")
        trace = read(folder / "trace.json")
        matches(trace, **source, object_names=["cap_smooth", "cap_horizontal", "cap_crosshatch"],
                dt=.05, physics_dt=.01, decimation=5, quaternion="wxyz", steps=c["steps"])
        task = trace["contract"]["task_definition"]
        require(task["obj_of_interest"] == ["cap_horizontal"]
                and [g["ref_obj"] for g in task["goals"] if g["relationship"] == "in"] == ["cap_horizontal"]
                and [Path(x).name for x in trace["filters"]] == trace["object_names"]
                and trace["layout"]["target_slot"] == int(tr["target_slot"]), "goal or filter order")
        frames = read(folder / "frames.json")
        frame_clocks(frames, trace)
        z = arrays(folder / "trajectory.npz", c["steps"])
        trace_checks(z, trace, read(folder / "goals.json"))
        check_commands(folder, z, trace, row)
        records = check_plans(folder, c, z, c["steps"])
        with np.load(folder / "plans.npz", allow_pickle=False) as src:
            plans = {k: src[k] for k in ("target", "noise", "gates")}
        for t in TIMES:
            verify_clocks(tr, self.requests[key, t], self.audit[key, t], records[t])
            require(noise_hash(scene, t) == records[t]["noise_sha256"], "noise key changed")
            g = plans["gates"][t//4]
            unavailable = 1 if mode == "NF" else 2
            require((g[..., :unavailable] == -1).all() and (g[..., unavailable:] >= 0).all()
                    and (g[..., unavailable:] <= 1).all(), "invalid source gate mask")
        contact = check_contact(tr, z, records, score)
        views = {t: {v: int(r[v]) for v in ("agent", "wrist")}
                 for (k, t), r in self.views.items() if k == key}
        require(27 in views and 1 in views[27].values(), "missing frame 27 visibility evidence")
        meta = dict(source, key=key, queue=c["group"], run=RUN, steps=c["steps"], archive=idx["archive"],
                    archive_sha256=idx["archive_sha256"], archive_bytes=media["bytes"],
                    source_bytes=media["source_bytes"], receipt_sha256=idx["receipt_sha256"],
                    score_sha256=idx["score_sha256"], trajectory_sha256=tr["trajectory_sha256"],
                    train_receipt_sha256=model["receipt_sha256"], train_config_hash=model["config_hash"],
                    deploy_sha256=self.deploy[mode, seed]["sha256"], config_hash=ep["config_hash"],
                    cache_sha256=model["cache_sha256"], recorder_revision=ACQUISITION,
                    live_receipt_sha256=sha(self.live / paths[0]), live_grant_sha256=sha(self.live / paths[2]))
        return Episode(meta, folder, members, frames, trace, z, plans, records, views, contact,
                       scorefile, self.live / paths[1])
