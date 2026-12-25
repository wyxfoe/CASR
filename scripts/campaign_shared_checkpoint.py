"""Recheck or publish exactly one verified Vision training receipt, without running training."""
from __future__ import annotations

import argparse
from pathlib import Path

from campaign_shared import ORDER
from campaign_shared_plan import read, sha, validate_plan, write
from campaign_shared_ledger import require


def receipt(root, schema):
    tag=schema.lower()
    folder=root/"b"/tag
    original=root/"orchestrator"/f"verify_{tag}.json"
    report=read(original)
    pre=read(root/"b/checks"/f"pre_{schema}.json")
    train=folder/"train"
    metadata=read(train/"manifest.json")
    transfer=read(folder/"train_transfer.json")
    peer,=transfer["receipts"]
    job=transfer["job"]
    plan=validate_plan(root)
    planned,=[r for r in plan["train"] if r["schema"]==schema]
    check=report["receipt"]
    require(report["campaign_sha256"]==planned["config_sha256"]==metadata["campaign_sha256"] and
            report["config_sha256"]==metadata["config_sha256"] and report["params"]==metadata["params"]
            and (report["train"],report["val"])==(515,65) and check["steps"]==8000 and
            check["order"]==ORDER and check["schema"]==schema and
            pre["initial_sha256"]==metadata["initial_sha256"] and
            job["job"]=="train_b_"+tag and check["git"]==job["revision"]==metadata["git"]==peer["rev"]
            and check["exit_code"]==peer["exit_code"]==0 and peer["pid"]==metadata["pid"],
            "incomplete training identity")
    require(check["completed_sha256"]==sha(train/"completed.json") and
            check["log_sha256"]==sha(Path(transfer["slot"])/"train/meta/train.log") and
            all(sha(train/k)==v for k,v in check["sha256"].items()) and
            check["checkpoint_sha256"]==check["sha256"]["policy.pt"],"changed training result")
    return dict(**check,verify=sha(original),folder=str(train),actual_config=metadata["config_sha256"],
                params=metadata["params"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--schema",choices=("S2","S3"),required=True)
    p.add_argument("--publish",action="store_true",help="Only for an explicitly authorized, fresh training receipt.")
    a=p.parse_args()
    root=a.root.resolve()
    rec=receipt(root,a.schema)
    path=root/"b"/a.schema.lower()/"train_verified.json"
    if a.publish:
        write(path,rec)
    require(read(path)==rec,"receipt differs from deployed authorization")
    print(a.schema,rec["steps"],rec["checkpoint_sha256"])
