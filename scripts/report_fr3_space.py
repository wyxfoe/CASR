"""Cross-check the 36 spatial controls against immutable matched H20 reference fits."""
import argparse
from pathlib import Path
import numpy as np

from action_diagnostics import save_json
from fr3_subtasks import TASKS,read_index
from report_fr3_time import check
from report_fr3_subtasks import errors,paired,validate_record
from train_fr3_subtasks import SEEDS,cases


def summarize(root,index,task,ledger):
    old = root/"models/time01"/task
    new = root/"models/space01"/task
    ref = validate_record(old,task,index)
    other = validate_record(new,task,index)
    if set(ref)!=set(other):
        raise ValueError("different reference schema")
    for key in ref:
        np.testing.assert_array_equal(other[key],ref[key])
    episodes = ref["ids"][:,0]
    arms = {}
    for key in ("ridge","hold","hold_state"):
        x = errors(ref[key],ref["target"])
        arms[key] = np.broadcast_to(x,(len(SEEDS),*x.shape))
    for view,modes in (("full",("vision","query","parallel")),("space_mean",("query","parallel"))):
        for mode in modes:
            folder = old if view=="full" and mode!="vision" else new
            rows = [check(root,folder,index,task,mode,view,s,ref,ledger) for s in SEEDS]
            for case in cases(mode):
                key = mode+("/space" if view=="space_mean" else "")
                arms[key+("/"+case if case!="native" else "")] = np.stack([r[case] for r in rows])
    result = {}
    for i,unit in enumerate(("joint_mrad","gripper")):
        x = {k:v[:,:,i] for k,v in arms.items()}
        contrasts = [("vision","query"),("parallel","query"),("ridge","query"),("vision","parallel"),
                     ("parallel/space","query/space"),("vision/video","vision")]
        for mode,route in (("query","query"),("parallel","direct")):
            contrasts.append((mode+"/space",mode))
            for label in (mode,mode+"/space"):
                contrasts.extend((label+"/"+q,label) for q in ("video",route))
        result[unit] = dict(models={k:dict(rmse=float(np.sqrt(v.mean())),
                           seeds=np.sqrt(v.mean(1)).tolist()) for k,v in x.items()},
                           mse_contrasts={a+" minus "+b:paired(x[a],x[b],episodes) for a,b in contrasts})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    index = read_index(a.root)
    ledger = {}
    data = {task:summarize(a.root,index,task,ledger) for task in TASKS}
    if len(ledger)!=60 or a.out.exists():
        raise ValueError("incomplete or existing output")
    save_json(a.out,dict(tasks=data,provenance=ledger,fits=dict(new=36,reused=24),
              intervention="Per camera and time slot, tile the mean of 16 contextual patches.",
              resampling="2000 crossed episode and training seed draws, 4 common inference draws.",
              contrast="First minus second in MSE. Gain is RMSE reduction from first to second in percent."))
    print("VERIFIED",len(ledger))


if __name__=="__main__":
    main()
