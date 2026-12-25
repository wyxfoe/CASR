"""Validation pairing must survive neither altered features nor receipt substitution."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from s3_train_alignment import COMMON, check_transfer, paired_hashes, sha


def test_exact_features_including_dtype_and_shape():
    pair = {k: np.arange(4, dtype=np.float16) for k in COMMON}
    assert set(paired_hashes(pair, pair)) == set(COMMON)
    for field in COMMON:
        altered = pair[field].copy()
        altered[-1] += 1
        with pytest.raises(ValueError, match=field):
            paired_hashes(pair, dict(pair, **{field: altered}))
    for wrong in (pair["tact"].reshape(2, 2), pair["tact"].astype(np.float32)):
        with pytest.raises(ValueError, match="tact"):
            paired_hashes(pair, dict(pair, tact=wrong))
    pair["vis"][0] = np.nan
    with pytest.raises(ValueError, match="vis"):
        paired_hashes(pair, pair)


def test_val_file_must_be_bound_to_the_model_transfer(tmp_path):
    parent = tmp_path / "eval/query/01"
    slot = tmp_path / "orchestrator/jobs/s3_query/01"
    slot.mkdir(parents=True)
    (parent / "inputs").mkdir(parents=True)
    job = dict(job_id="s3_query", source_sha="a"*40)
    packet = "s3_query_val_83_008.npz"
    proof = dict(validation={packet: "b"*64}, archive="c"*64)
    (parent / "job.json").write_text(json.dumps(job))
    meta = parent / "inputs/inputs.json"
    meta.write_text(json.dumps(proof))
    info = dict(job=job["job_id"], run=tmp_path.name, revision=job["source_sha"],
                attempt="01", candidate="01", archive=proof["archive"],
                spec_sha256=sha(parent / "job.json"))
    manifest = slot / "model.sha256"
    line = f'{"b"*64}  ./inputs/{packet}\n'
    for entry in (line, "", line + line, line.replace("008", "016"), line.replace("b", "d")):
        manifest.write_text(f"{sha(meta)}  ./inputs/inputs.json\n" + entry)
        receipt = dict(side="model", exit_code=0, manifest=sha(manifest))
        (parent / "eval_transfer.json").write_text(json.dumps(dict(job=info, receipts=[receipt])))
        if entry == line:
            assert check_transfer(tmp_path, parent, job, proof) == sha(manifest)
        else:
            with pytest.raises(ValueError, match="unbound"):
                check_transfer(tmp_path, parent, job, proof)
