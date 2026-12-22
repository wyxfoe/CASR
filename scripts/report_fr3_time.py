"""FR3 matched time-slot ablation on the unchanged subtask training and validation folds."""
import argparse
import json
from pathlib import Path

import numpy as np

from action_diagnostics import save_json
from fr3_subtasks import ROOT,TASKS,read_index,sha
from openvitac_fm import digest,scores
from report_fr3_subtasks import errors,paired,validate_record
from train_fr3_subtasks import DRAWS,SEEDS,STEPS,cases,protocol

VIEWS = ("full","time_mean")
MODES = ("query","parallel")


def check(root,folder,idx,task,mode,view,seed,ref,ledger):
    path = folder/view/f"{mode}_s{seed}"
    read = lambda k:json.loads((path/k).read_text())
    m = read("manifest.json")
    files = read("completed.json")["sha256"]
    expected = {"manifest.json","policy.pt","eval_val.json","metrics_dim.json","val.npz","progress.jsonl"}
    if set(files)!=expected or any(sha(path/k)!=h for k,h in files.items()):
        raise ValueError("modified run")
    plan = protocol(root,idx,task,mode,seed,STEPS,m["git"],sha(folder/"validation.npz"))
    plan["config"]["video_features"] = view
    plan["config_sha256"] = digest(plan["config"])
    driver = "scripts/train_fr3_space.py" if mode=="vision" or view=="space_mean" else "scripts/train_fr3_time.py"
    plan["source_sha256"][driver] = sha(ROOT/driver)
    if any(m[k]!=v for k,v in plan.items()) or m["params"]!=23149577:
        raise ValueError(f"mismatched protocol {path}")
    log = [json.loads(x) for x in (path/"progress.jsonl").read_text().splitlines()]
    if log[-1]["step"]!=STEPS or not np.isfinite([x["loss"] for x in log]).all():
        raise ValueError("incomplete training")
    records = read("eval_val.json")
    ledger[str(path.relative_to(root))] = dict(revision=m["git"],source=files["manifest.json"],
                                              weights=files["policy.pt"],predictions=files["val.npz"])
    data = {}
    with np.load(path/"val.npz") as z:
        np.testing.assert_array_equal(ref["ids"],z["ids"])
        for key in cases(mode):
            x = z[key]
            if x.shape!=(DRAWS,*ref["target"].shape):
                raise ValueError("missing draws")
            measures = scores(x,ref["target"])
            np.testing.assert_allclose(records[key]["per_dim"],measures["per_dim"],rtol=1e-9,atol=1e-11)
            data[key] = errors(x,ref["target"])
    return data


def report(root,name,idx,task,ledger):
    folder = root/"models"/name/task
    ref = validate_record(folder,task,idx)
    episodes = ref["ids"][:,0]
    result = {}
    arms = {}
    for mode in MODES:
        for view in VIEWS:
            rows = [check(root,folder,idx,task,mode,view,seed,ref,ledger) for seed in SEEDS]
            for case in cases(mode):
                arms[mode,view,case] = np.stack([d[case] for d in rows])
    for i,unit in enumerate(("joint_mrad","gripper")):
        contrasts,summary = {},{}
        for mode in MODES:
            native = {}
            for view in VIEWS:
                key = f"{mode}/{view}"
                value = native[view] = arms[mode,view,"native"][:,:,i]
                summary[key] = dict(rmse=float(np.sqrt(value.mean())),
                                    seeds=np.sqrt(value.mean(1)).tolist())
                for case in cases(mode)[1:]:
                    contrasts[f"{key}/{case} minus native"] = paired(arms[mode,view,case][:,:,i],
                                                                     value,episodes)
            contrasts[mode+" time_mean minus full"] = paired(native["time_mean"],native["full"],episodes)
        for view in VIEWS:
            contrasts[view+" query minus parallel"] = paired(arms["query",view,"native"][:,:,i],
                                                             arms["parallel",view,"native"][:,:,i],episodes)
        result[unit] = dict(models=summary,mse_contrasts=contrasts)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--name",default="time01")
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    ledger = {}
    index = read_index(a.root)
    data = {t:report(a.root,a.name,index,t,ledger) for t in TASKS}
    save_json(a.out,dict(tasks=data,provenance=ledger,weighting="pooled validation windows",
              resampling="2000 crossed episode and training-seed resamples, 4 common inference draws",
              intervention="Average two contextual tokens per camera and patch before policy projection. "
              "Duplicate back to retain 64 addresses. Frozen temporal context remains."))
    print("VERIFIED",len(ledger))


if __name__=="__main__":
    main()
