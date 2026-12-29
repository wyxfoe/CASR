"""Check the deployment validator with isolated, metadata-only fixtures."""
import pytest

from .reference import PARENTS


@pytest.mark.parametrize(("row", "other"), [
    ("V_CUR", "V"), ("NF_CUR", "NF"), ("NF_SHARED", "NF_POST"), ("NF_POST", "NF_SHARED"),
])
def test_equal_shape_checkpoint_identity_is_mandatory(tmp_path, row, other):
    from adaptive_plan import digest, encoded, sha
    from adaptive_train import HASH_FILES
    from scripts.table3 import gates
    from scripts.table3.spec import config

    # The factory test establishes identical named tensor layouts. Keep this
    # fixture small and check the identity gate before loading any tensors.
    parent = PARENTS[row]
    count = 23_203_977 if parent == "V" else 24_124_170
    task = "recog07"
    control = tmp_path / "control"
    folder = tmp_path / "train" / task / f"{row}_s0"
    control.mkdir()
    folder.mkdir(parents=True)
    protocol = dict(training_revision="a" * 40, source_manifest=digest("source"),
                    split_sha256=digest("split"), sensor_sha256=digest("sensor"))
    ref = dict(init_tensors={"casr.out.weight": digest("init")}, stats_sha256=digest("stats"),
               streams={k: digest(k) for k in ("order", "noise", "tau")})
    (control / "parents.json").write_bytes(encoded({f"{parent}_s0": ref}))
    (control / "protocol.json").write_bytes(encoded(protocol))
    sources = {k: sha(gates.ROOT / k) for k in HASH_FILES}
    sources.update(gates.extra_sources())
    plan = dict(config_hash=digest(row))
    payload = dict(task=task, mode=row, ablation_id=row, parent_mode=parent, seed=0,
                   readout=config(row), git=protocol["training_revision"], cache_sha256=gates.CACHE,
                   sensor_sha256=protocol["sensor_sha256"], config_hash=plan["config_hash"],
                   protocol_sha256=sha(control / "protocol.json"), source_sha256=sources)
    shared = dict(payload, source_manifest=protocol["source_manifest"],
                  split_sha256=protocol["split_sha256"])
    meta = dict(shared, init_tensors=ref["init_tensors"], init_sha256=digest(ref["init_tensors"]),
                stats_sha256=ref["stats_sha256"])
    manifest = folder / "manifest.json"
    manifest.write_bytes(encoded(meta))
    receipt = dict(shared, sha256={"manifest.json": sha(manifest)}, streams=ref["streams"],
                   activity={"8000": dict(connected=count, n_active=count)})
    args = tmp_path, row, 0, plan
    gates.check_payload(*args, receipt, payload)

    # Change one field at a time while preserving receipt and configuration hashes.
    wrong_readout = config(row)
    if row == "NF_SHARED":
        wrong_readout["tactile"] = "per_position"
    elif row == "NF_POST":
        wrong_readout["injection"] = "in_query"
    else:
        wrong_readout["read_second"] = "strict_past"
    for change in (dict(mode=other), dict(ablation_id=other), dict(readout=wrong_readout),
                   dict(parent_mode="NF" if parent == "V" else "V"),
                   dict(source_sha256={}), dict(protocol_sha256=digest("other"))):
        with pytest.raises(ValueError):
            gates.check_payload(*args, receipt, {**payload, **change})
    with pytest.raises(ValueError):
        gates.check_payload(*args, dict(receipt, ablation_id=other), payload)
    for stream in ("order", "noise", "tau"):
        changed = {**receipt["streams"], stream: digest("wrong")}
        with pytest.raises(ValueError):
            gates.check_payload(*args, dict(receipt, streams=changed), payload)
    manifest.write_bytes(encoded(dict(meta, ablation_id=other)))
    with pytest.raises(ValueError):
        gates.check_payload(*args, dict(receipt, sha256={"manifest.json": sha(manifest)}), payload)
