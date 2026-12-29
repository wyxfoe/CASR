"""Bind the frozen input inventory to both previous releases and training receipts."""

from .common import (ACT, ADAPTIVE, DP, TAC, UNI, VT, check, checked_sums, digest, grid,
                     index, key_for, keys_equal, parse_json, read_csv, read_json, require,
                     unique_fields)

# Only these terminal packets belong to this audit. The plan itself pins the three M CSVs.
PLAN = "165e2bea8ccd35e0f19d4cf57d4004ac758cd8c5a4abb8da7b9e5ae9713c8a38"
RELEASE = "8133c5839913ea72c7b93d7fb17df68a816496ba06b3aa7baac86c381188275b"
CONTROL = "f2f7b43eb03b94b23d7be3548b18569bbae12633636f72e653072c3a334ad85a"
VT_TABLES = {
    "uni_training.csv": "209af54cf536de56e7401ebe4dfa3d7734436073d2f294e0d35ef3869a83afa8",
    "uni_evidence.csv": "16388fdbdfa6a109afa8f38f34091f78f83dc9210381cf988c46a0a1ea70857b",
    "uni_scenes.csv": "bd5ec747b1ce6849d7910738cc32b2dab688556858da8c8c2e0c3421c9a0d509",
}


def frozen_inputs(results, locked, control):
    plan = read_json(locked / "frozen_plan.json", PLAN)
    for name, sha in plan["inventory"].items():
        digest(locked / name, sha)
    packet = results / ADAPTIVE
    checked_sums(packet, RELEASE, ["checks/snapshot.json", "after/object_lifts.csv",
                                   "data/models.csv", "data/episodes.csv", "data/ledger.csv",
                                   "data/reset_differences.csv", "data/rollout_plan.csv",
                                   "data/archive_index.csv", "data/scenes.json"])
    for name, sha in VT_TABLES.items():
        digest(results / VT / name, sha)
    digest(packet / "data/scenes.json", plan["scenes_sha256"])
    snap = plan["snapshot"]
    require(snap == read_json(packet / "checks/snapshot.json")
            == read_json(control / "snapshot.json"), "not the final snapshot")
    sums = checked_sums(control, CONTROL, ("snapshot.json", "ledger.jsonl"))
    digest(control / "ledger.jsonl", snap["sha256"])
    ledger = [parse_json(line) for line in (control / "ledger.jsonl").read_bytes().splitlines()]
    require(len(ledger) == snap["events"], "incomplete control ledger")
    return plan, sums, ledger


def model_key(row):
    return row["task"], row["mode"], row["seed"]


def external_weight(runs, model, vt_train):
    task, mode, seed = model_key(model)
    root = runs / model["source"]
    done = read_json(root / "completed.json", model["training_receipt_sha256"])
    files = done["sha256"]
    manifest = read_json(root / "manifest.json", files["manifest.json"])
    check(manifest, model_key(model), seed=int(seed), params=int(model["params"]),
          git=model["git"], config_sha256=model["config_hash"])
    weight = model["checkpoint_sha256"]
    require(files["model.safetensors"] == weight, "external training weight mismatch")
    digest(root / "model.safetensors", weight)
    if task == TAC:
        check(manifest, "ACT", task="recog/07", adapter=model["inference_version"],
              split_sha256=model["split_sha256"])
        check(manifest["config"], "ACT", policy_type="act_tactile", seed=int(seed),
              chunk_size=16, n_action_steps=4, action_offset=0, temporal_ensemble_coeff=None,
              steps=8000, batch_size=128, action_space="joint")
        require(files["normalization.npz"] == model["norm"], "ACT normalization mismatch")
        digest(root / "normalization.npz", model["norm"])
    else:
        arm = "act" if mode == ACT else "diffusion"
        check(vt_train[mode], mode, path=model["source"], weights_sha256=weight,
              completed_sha256=model["training_receipt_sha256"], cohort="VT", seed="0",
              manifest_sha256=files["manifest.json"], policy=arm, git=model["git"])
        check(manifest, mode, task="grasp_classify", policy=arm, lerobot=model["inference_version"])
        check(manifest["config"], mode, arm=arm, seed=0, horizon=16, prefix=8, steps=8000,
              batch=128, prefix_start=int(mode == DP), n_obs_steps=1+int(mode == DP),
              keys=["observation.images." + name for name in ("front", "wrist", "left", "right")])
        digest(root / "config.json", files["config.json"])
    return files


def weights(runs, results, locked, ledger):
    models = index(read_csv(locked / "checkpoint_manifest.csv"), model_key, "manifest")
    unique_fields(models.values(), ["checkpoint_sha256", "training_receipt_sha256"])
    public = index(read_csv(results / ADAPTIVE / "data/models.csv"), model_key, "models")
    persisted = index((e for e in ledger if e["event"] == "persistent_model"),
                      lambda e: e["name"], "persistent model")
    external = {(TAC, ACT, str(i)) for i in range(3)} | {(UNI, ACT, "0"), (UNI, DP, "0")}
    keys_equal(models, set(public) | external, "training keys")
    require(len(public) == len(persisted) == 90, "training count")
    vt_train = index(read_csv(results / VT / "uni_training.csv"), lambda r: r["method"], "VT")
    external_files = {}
    for key, row in models.items():
        task, mode, seed = key
        check(row, key, steps="8000", batch="128")
        if key in external:
            external_files[key] = external_weight(runs, row, vt_train)
            continue
        ref = public[key]
        check(row, key, version="adaptive_v1", config_hash=ref["config_hash"], git=ref["git"],
              split_sha256=ref["split_sha256"], checkpoint_sha256=ref["checkpoint_sha256"],
              training_receipt_sha256=ref["receipt_sha256"], params=ref["params"])
        check(persisted[f"{task}_{mode}_s{seed}"], key, model=ref["checkpoint_sha256"],
              receipt=ref["receipt_sha256"], resume=ref["optimizer_sha256"])
        path = runs / ADAPTIVE / ref["storage_prefix"] / "completed.json"
        done = read_json(path, ref["receipt_sha256"])
        check(done, key, task=task, mode=mode, seed=int(seed), steps=8000, optimizer_steps=8000,
              stats_sha256=parse_json(row["norm"]), config_hash=ref["config_hash"],
              git=ref["git"], split_sha256=ref["split_sha256"], params=int(ref["params"]))
        require(done["sha256"]["model.pt"] == ref["checkpoint_sha256"], f"{key} weight digest")
    return models, external_files


def external_plan(locked, plan, models):
    inventory = index(read_csv(locked / "external_inventory.csv"),
                      lambda r: key_for(r, "policy"), "external inventory")
    keys_equal(inventory, grid(external=True), "external keys")
    allowed = index(plan["allowed"], lambda r: r["book"], "allowed")
    prior, missing, new = {}, {}, {}
    for key, row in inventory.items():
        check(row, key, book=key.book)
        if key.model not in models:
            check(row, key, source="missing_weight", checkpoint_sha256="", success="",
                  protocol="not_run", receipt_sha256="")
            missing[key] = row
            continue
        weight = models[key.model]["checkpoint_sha256"]
        check(row, key, checkpoint_sha256=weight, noise=models[key.model]["noise"])
        if key.queue == "U1" or (key.queue == "T1" and key.seed == "0"):
            check(row, key, source="reuse")
            prior[key] = row
        else:
            check(row, key, source="confirmed_missing", success="", receipt_sha256="")
            check(allowed[key.book], key, task=TAC, mode="act_tactile", group=key.queue,
                  seed=int(key.seed), scene=int(key.scene), checkpoint_sha256=weight)
            new[key.book] = key
    keys_equal(allowed, new, "allowed ACT books")
    require((len(prior), len(missing), len(new)) == (15, 80, 55), "external budget")
    return prior, missing, new
