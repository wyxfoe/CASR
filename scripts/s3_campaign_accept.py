"""Read-only pre-deployment check. Verify actual final weights before acquiring Isaac."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch

from campaign_shared import digest
from campaign_shared_plan import read, sha
from s3_campaign_contract import OLD_RUN, JOBS, require
from s3_campaign_launch import verified_model, stage_dir
from s3_eval_protocol import code_hashes, peer_id
from s3_train_load import load_s3
from uni_eval_worker import check_checkpoint


def accept(root, evidence, task):
    job = verified_model(root, task)
    code = code_hashes(job)
    archive = read(root/"orchestrator/eval_pin.json")["archive"]
    peer_id(job,archive,code,"01")
    ref = evidence/"runs"/OLD_RUN/"b"
    folder = root/"train"/job["mode"]/"01/train"
    model, norm = load_s3(ref/"unidev01", folder, job, torch.device("cpu"))
    check_checkpoint(folder,job)
    progress = [json.loads(s) for s in (folder/"progress.jsonl").read_text().splitlines()]
    log = (stage_dir(root, "train", task)/"train/meta/train.log").read_text()
    require(all(json.dumps(r) in log for r in progress) and progress[-1]["step"] == 8000,
            "training stdout disagrees with manifest")
    base = ref/"s3/train"
    old = torch.load(base/"policy.pt",map_location="cpu",weights_only=True)
    require(all(torch.equal(v,old["norm"][k]) for k,v in norm.items()), "Vision scaling changed")
    with np.load(base/"validation_inputs.npz") as first, np.load(folder/"validation_inputs.npz") as new:
        for field in ("ids","raw","eps","x"):
            np.testing.assert_array_equal(new[field], first[field])
    require(sha(folder/"policy.pt") in log and model["casr"].fusion==job["mode"],
            "mode or logged terminal weights mismatch")
    return dict(job=job,params=sum(p.numel() for p in model.parameters()),
                factory_mode=model["casr"].fusion, implementation=digest(code),
                step=progress[-1]["step"], last500=progress[-1]["loss"],
                val_inputs="identical", normalization="identical",
                receipt_sha256=sha(folder/"train_verified.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--job",choices=JOBS,required=True)
    a = p.parse_args()
    print(json.dumps(accept(a.run,a.evidence,a.job),indent=2))
