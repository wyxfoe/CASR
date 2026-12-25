"""Kinematics of the original 16 teaching sequences, two native expert replays and 30 policies."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from fm_boundary_audit import (h5py, TASK, U, js, checksum, validate, protocol, table,
    save_json, physical_condition, univtac, replay_reference, FM)
from univtac_data import SEEDS


def motion(a):
    q=np.asarray(a,dtype="d")
    v=np.diff(q[:,:7],axis=0)*1e3
    x=q[:,7]*1e6
    return dict(step_max_mrad=abs(v).max(),acc_max_mrad=abs(np.diff(v,axis=0)).max(),
                step_mean_mrad=abs(v).mean(),finger_lo_um=x.min(),finger_hi_um=x.max(),
                finger_span_um=np.ptp(x),finger_step_max_um=abs(np.diff(x)).max())


def ref(root,dest):
    ref=js(root/"training_reference/training.json")[TASK]
    records=[]
    meta=protocol(U)
    for key in meta["train"]:
        row=meta["files"][key]
        p=U/"data"/row["file"]
        validate(checksum(p)==row["sha256"],"data hash")
        with h5py.File(p) as f:
            q=f["embodiment/joint"][:]
            depth=np.stack([f[f"tactile/{k}_tactile/press_depth"][:].max((1,2)) for k in ("left","right")],axis=1)
            records.append(dict(source="expert_training",id=key,steps=len(q),**motion(q),
                     span8_um=float(np.max(np.abs(q[8:,7]-q[:-8,7]))*1e6),
                     min_bilateral_indent_mm=float(depth.min()),first_bilateral_indent_mm=float(depth[0].min()),
                     signed_finger0_delta_um=float((q[1,7]-q[0,7])*1e6),
                     max_finger_asymmetry_um=abs(q[:,8]-q[:,7]).max()*1e6))
    rep=replay_reference()
    for k in (13,83):
        p=Path(next(r["source"] for r in rep if r["seed"]==k))
        xy=js(p)
        obs=np.stack([r["real_qpos"] for r in xy])
        y=np.stack([r["applied_action"] for r in xy])
        # Replay JSON has no reset pose. An eight-sample lag is first observed after action index 8.
        raw=physical_condition(obs,False)
        norm=(raw-np.array(ref["cm"],"f"))/np.array(ref["cs"],"f")
        records.append(dict(source="expert_replay_post",id=k,steps=len(obs),**motion(obs),
                            projected_finger_lag8_first_abs_z=abs(norm[8,31]),
                            projected_max_finger_lag_z=abs(norm[8:,15::8]).max(),
                            signed_finger0_delta_um=(obs[1,7]-obs[0,7])*1e6,
                            gripper_tracking_mae_um=abs(obs[:,7]-y[:,7]).mean()*1e6,
                            max_finger_asymmetry_um=abs(obs[:,8]-obs[:,7]).max()*1e6))
    for k in SEEDS:
        for m in (*FM,"act","diffusion"):
            folder=U/"output"/("control02" if m in FM else "rgb01")/f"{k}_{m}"
            tr=univtac(folder,"nominal")
            y,q=tr.plans[0].astype(float),tr.q.astype(float)
            mic=lambda v:float(v*1e6)
            lower=np.array(ref["y_min"][:7])
            upper=np.array(ref["y_max"][:7])
            exceed=np.maximum(0,np.maximum(y[:,:7]-upper,lower-y[:,:7]))
            records.append(dict(source=m,id=k,steps=len(y),**motion(y),
                    signed_finger0_delta_um=mic(y[0,7]-q[0,7]),
                    f0_observed_change_um=mic(q[1,7]-q[0,7]),f0_tracking_um=mic(q[1,7]-y[0,7]),
                    first8_finger_cmd_step_max_um=mic(abs(np.diff(y[:8,7])).max()),
                    first8_finger_measured_step_max_um=mic(abs(np.diff(q[:9,7])).max()),
                    first8_finger2_measured_step_max_um=mic(abs(np.diff(q[:9,8])).max()),
                    first8_gripper_tracking_mae_um=mic(abs(q[1:9,7]-y[:8,7]).mean()),
                    first8_gripper2_tracking_mae_um=mic(abs(q[1:9,8]-y[:8,7]).mean()),
                    train_coordinate_excess_mrad=exceed.max()*1000,first8_item_dz_mm=(tr.item[8,2]-tr.item[0,2])*1000))
    dest.mkdir(parents=True,exist_ok=False)
    table(dest/"reference_checks.csv",records)
    save_json(dest/"manifest.json",dict(source=checksum(__file__),data=checksum(root/"training_reference/training.json"),
              csv=checksum(dest/"reference_checks.csv"),
              domain="expert_training full measured; expert_replay_post all post states; policies first aligned plan only"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    ref(a.root,a.out)
