"""Reconstruct authorization identities from the immutable registration, never issue a key."""
from itertools import product

import numpy as np

from scripts.paper_nf.F.common import read_csv

from ..archive import array_sha
from ..identity import BASE, CURRENT, NEW, PAST, TASK, TOUCH, digest, require
from .common import (ANALYSIS, BOOT_SEED, DRAWS, PROMPT, SCENE, SEEDS, SHORT_REPLAY, TABLE,
                     SEAL, TABLE_SEAL, checksum, hex_id, match, present, read, train_hash, variant)

INVENTORY = "774bda5e837e8137b0049e7477977c63a1c8baa1e0e62179551afef3c33455e8"
APPENDIX = {
    "expected_models.csv": "a3d25c6d9d49f905530d98f93344f213be636c773d6a8499764d52bd50252dcf",
    "expected_episodes.csv": "d21ffe24fc59fa377c9b1cee2280103ebfbd49ef3c773dbd291fe42bc9155980",
    "reuse_plan.csv": "c5c7544fe3c8cc5c5fabfc464ffb8714c92320c721cd9e467b7f5fab1d4c8ea1",
}
FILES = {"protocol.json", "parents.json", "scenes.json", "train_plan.csv", "rollout_plan.csv", "inventory.csv"}


def plans(control, p, current):
    """The two config hashes cover different things. The episode also binds its scene."""
    modes = CURRENT if current else NEW
    fits, episodes = {}, {}
    for name, out in (("train_plan.csv", fits), ("rollout_plan.csv", episodes)):
        for i, row in enumerate(read_csv(control / name)):
            m, seed = row["mode"], int(row["train_seed"])
            if current and m not in CURRENT:
                continue
            require(m in modes and seed in SEEDS, "unregistered model")
            match(row, run_id=p["run_id"], task=TASK, attempt="1", train_seed=str(seed))
            if out is fits:
                key = (m, seed)
                match(row, scene_id="", steps="8000", batch="128", queue="T1+T2")
                match(row, config_hash=train_hash(m, seed))
            else:
                scene = int(row["scene_id"])
                key = m, seed, scene
                parent_hash = fits[m, seed]["config_hash"]
                match(row, order=str(i), train_hash=parent_hash, queue="T1" if scene < 9100 else "T2",
                      scene_id=str(scene), config_hash=digest([parent_hash, scene]))
                if not current:
                    # Invert the cyclic permutation independently of the issuing code.
                    j = SCENE.index(scene)
                    pos = (tuple(modes).index(m) - j - seed) % len(modes)
                    require(i == (3*j + (seed-j) % 3)*len(modes) + pos, "wrong assignment order")
            require(key not in out, "duplicate plan key")
            out[key] = row
    require(fits.keys() == set(product(modes, SEEDS))
            and episodes.keys() == set(product(modes, SEEDS, SCENE)), "incomplete grid")
    return fits, episodes


def short_bank(run, old, p, summary):
    folder, source = run / "short/cache" / TASK, old / "cache" / TASK
    plan = read(folder / "plan.json", p["short_plan_sha256"])
    index = read(folder / "complete.json", p["banks"]["short"])
    parent = read(source / "complete.json", summary["split"]["index_sha256"])
    bank = summary["bank"]
    for record in (plan, index):
        match(record, task=TASK, visual_sampling="short", format="casr-st-short-v1", ntrain=20933,
              nval=2318, split_sha256=p["split_sha256"], sensor_sha256=p["sensor_sha256"])
    match(plan, consumers=["V_SHORT", "NF_SHORT"], long_bank_sha256=p["banks"]["long"],
          long_plan_sha256=p["cache_plan_sha256"], train_stats_sha256=bank["cache_stats_sha256"],
          past_offsets=PAST["short"], current_offsets=[0]*4, touch_offsets=TOUCH,
          hz=20, action_offset=0, horizon=16, state_dim=9, no_vq=True,
          cameras=bank["cameras"], fingers=bank["fingers"], jepa=bank["jepa"], ae=bank["ae"],
          replay_episode=1201007, replay_ticks=[0, 4, 52], rebuild_from_continuous_rgb=["past", "replay.npz"])
    meta = index["metadata"]
    match(index, replay_sha256=SHORT_REPLAY, plan_sha256=p["short_plan_sha256"], revision=plan["revision"])
    match(meta, input=p["banks"]["long"], train_stats_sha256=bank["cache_stats_sha256"],
          jepa=bank["jepa"], ae=bank["ae"], camera_indices=[x["rgb_indices"] for x in plan["rows"]])
    checksum(folder / "replay.npz", SHORT_REPLAY)
    if present(folder / "sensor.pt"):
        checksum(folder / "sensor.pt", p["sensor_sha256"])
    require(len(plan["rows"]) == len(meta["evidence"]) == len(index["shards"]) == 90, "short coverage")
    for i, row in enumerate(plan["rows"]):
        file = f"evidence/part{i:03d}.json"
        legacy = read(source / file)
        proof = read(folder / file, meta["evidence"][i])
        prior, shard = parent["shards"][i], index["shards"][i]
        require(shard == dict(prior, sha256=hex_id(proof["sha256"])) and shard != prior, "copied Long shard")
        match(proof, input=row, long_sha256=prior["sha256"])
        t = np.arange(legacy["n"], dtype=np.int64)
        ix = np.maximum(0, t[:, None] + np.arange(-16, 1))
        match(row, long_rgb_indices=legacy["rgb_indices"], rgb_indices=array_sha(ix),
              length=array_sha(np.minimum(t, 31)), **{k: legacy[k] for k in
              ("episode", "n", "ordinal", "split", "source_sha256", "rgb", "pads", "ids",
               "target", "touch_indices", "state")})
        match(proof["common"], **{k: row[k] for k in ("ids", "length", "target", "state")})
        for k in ("current", "touch", "instant"):
            hex_id(proof["common"][k])
        hex_id(proof["past"])
        if row["episode"] == 1201007:
            match(proof, replay_sha256=SHORT_REPLAY)
        if present(folder / prior["file"]):
            checksum(folder / prior["file"], shard["sha256"])


def registration(run, old, summary, current=False):
    c = run / "control"
    frozen = read(c / "frozen.json", TABLE_SEAL if current else SEAL)
    require(set(frozen) == FILES, "unrecognized plan manifest")
    for name, h in frozen.items():
        checksum(c / name, h)
    p = read(c / "protocol.json")
    source, split = summary["adaptive_plan"], summary["split"]
    require(digest(p) == frozen["protocol.json"] and frozen["scenes.json"] == source["scenes.json"],
            "changed scene or protocol encoding")
    match(p, task=TASK, native_task="recog/07", base=BASE, run_id=TABLE if current else run.name,
          cache_sha256=split["index_sha256"], cache_plan_sha256=split["cache_plan_sha256"],
          sensor_sha256=split["sensor_sha256"], split_sha256=split["split_sha256"],
          parent_protocol_sha256=source["protocol.json"], registry_sha256=source["scenes.json"],
          parent_sha256=frozen["parents.json"], inventory_sha256=frozen["inventory.csv"],
          official=dict(physics_hz=100, control_hz=20, prefix=[0, 4], max_steps=552, nominal=True))
    hex_id(p["training_revision"], 40)
    hex_id(p["source_manifest"])
    if not current:
        match(p, arms={m: variant(m) for m in NEW}, scenes=list(SCENE), updates_limit=120000,
              terminal_limit=300, past_offsets=PAST, prompt_sha256=PROMPT, analysis_sha256=ANALYSIS,
              short_replay_sha256=SHORT_REPLAY, inventory_sha256=INVENTORY, appendix=APPENDIX,
              pairing=dict(clusters="scene", n_bootstrap=DRAWS, seed=BOOT_SEED, quantiles=[.025, .975]))
        banks = p["banks"]
        require(set(banks) == {"long", "short"} and banks["long"] == split["index_sha256"]
                and banks["long"] != hex_id(banks["short"]), "mixed bank")
        parent = read(old / "control/protocol.json", source["protocol.json"])
        fields = ("architecture steps batch lr optimizer weight_decay warmup clip cosine_floor precision "
                  "checkpoint seeds randomness probes past_offsets present_offsets touch_offsets "
                  "model_init midpoint_steps horizon").split()
        match(p, params={k: parent[k] for k in fields})
        short_bank(run, old, p, summary)
    parents = read(c / "parents.json")
    fits, episodes = plans(c, p, current)
    return dict(protocol=p, parents=parents, fits=fits, episodes=episodes, frozen_sha256=checksum(c / "frozen.json"))
