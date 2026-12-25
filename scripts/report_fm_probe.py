"""Verify paired inputs, decode saved FM trajectories and tabulate noise-only comparisons."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np

from fm_vision_probe import SEEDS, METHODS, DRAW_COUNT, THRESHOLD, FINGER, read, sha, check, save


def table(path, rows):
    with path.open("x", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load(path):
    with np.load(path) as z:
        return dict(z)


def compare(d):
    """Metrics of a physical trajectory difference, already aligned. Finger is in m."""
    arm=np.abs(d[...,:7]).astype(float)*1000
    return dict(first_max_mrad=arm[0].max(),first_mae_mrad=arm[0].mean(),
                first_axis=int(arm[0].argmax()+1),full_max_mrad=arm.max(),full_mae_mrad=arm.mean(),
                finger_first_um=d[0,7]*1e6,finger_max_um=abs(d[:,7]).max()*1e6)


def names(prefix,d):
    return {prefix+'_'+k:v for k,v in compare(d).items()}


def probe(src,dest):
    proof=read(src/"complete.json")
    for k,h in proof["files"].items():
        check(sha(src/k)==h,"probe file was modified")
    check(proof["threshold"]==THRESHOLD and proof["draws"]==DRAW_COUNT,"probe configuration mismatch")
    rows,steps,replays,noise=[],[],[],[]
    for seed in SEEDS:
        s0,s=[load(src/f"{seed}_{k}_state.npz") for k in (0,8)]
        def plan(t,draw,method):
            return load(src/f"{seed}_{t}_{draw}_{method}.npz")
        originals=[plan(0,j,"native") for j in range(DRAW_COUNT)]
        old=originals[0]["physical"][8:].astype(float)
        for t,obs in ((0,s0),(8,s)):
            baseline=plan(t,0,"native")
            y=baseline["physical"]
            diff=y.astype(float)-obs["logged"]
            check(np.allclose([abs(diff[:,:7]).max()*1e3,abs(diff[:,7]).max()*1e6],
                              proof["records"][f"{seed}_{t}"]["reproduction_max"]),"replay receipt")
            if proof["lossless"]:
                np.testing.assert_array_equal(obs["logged"],y)
            replays.append(dict(scene=seed,t=t,exact=proof["lossless"],**compare(diff)))
            np.testing.assert_array_equal(obs["x"],baseline["x"])
            np.testing.assert_array_equal(baseline["eps"][0],baseline["call_inputs"][0])
            np.testing.assert_array_equal(baseline["output_z"][0],baseline["ends"][-1])
            np.testing.assert_allclose(baseline["call_times"],np.arange(20)*.05,atol=1e-7)
        base=plan(8,0,"native")
        check(not np.array_equal(originals[0]["eps"],base["eps"]),"noise reused by worker")
        finger=np.array(FINGER)
        for method in METHODS:
            ys=[]
            for j in range(DRAW_COUNT+1):
                ref=plan(8,j,"native")
                test=plan(8,j,method)
                np.testing.assert_array_equal(test["eps"],ref["eps"])
                if j==DRAW_COUNT:
                    np.testing.assert_array_equal(test["eps"],originals[0]["eps"])
                changed=finger[np.abs(s["x"][0,finger])>THRESHOLD]
                expect=s["x"].copy()
                if method=="finger_cap":
                    expect[:,changed]=expect[:,changed].clip(-THRESHOLD,THRESHOLD)
                elif method=="physical_zero":
                    expect[:,changed]=-s["cm"][changed]/s["cs"][changed]
                np.testing.assert_array_equal(expect,test["x"])
                raw=test["output_z"]*s["ys"]+s["ym"]
                np.testing.assert_array_equal(test["output"],raw)
                raw[:,:,7]*=.04
                np.testing.assert_array_equal(test["physical"],raw[0])
                y=raw[0].astype(float)
                ys.append(y)
                original=originals[j if j<DRAW_COUNT else 0]["physical"].astype(float)
                rows.append(dict(scene=seed,method=method,draw=j,eps_stream=j if j<DRAW_COUNT else 0,
                           eps_t=8 if j<DRAW_COUNT else 0,changed_axes=int((test["x"]!=s["x"]).sum()),
                           **{f"input_z{k}":float(test["x"][0,k]) for k in FINGER},
                           **names("effect",y-ref["physical"]),**names("vs_old8",y[:8]-old),
                           **names("vs_logged_old8",y[:8]-s0["logged"][8:]),
                           **names("vs_draw_old8",y[:8]-original[8:]),
                           **names("vs_q8",y[:1]-s["state"][-1]),
                           **names("vs_sent7",y[:1]-s0["logged"][7])))
                if j==0:
                    for k in range(10):
                        a=2*k
                        dz=test["ends"][k].astype(float)-base["ends"][k]
                        d=dz*s["ys"]
                        d[:,7]*=.04
                        steps.append(dict(scene=seed,method=method,interval=k,from_tau=float(base["call_times"][a]),
                            at_mid=float(base["call_times"][a+1]),
                            start_delta_zmax=abs(test["call_inputs"][a]-base["call_inputs"][a]).max(),
                            velocity_delta_zmax=abs(test["call_velocities"][a]-base["call_velocities"][a]).max(),
                            mid_velocity_delta_zmax=abs(test["call_velocities"][a+1]-base["call_velocities"][a+1]).max(),
                            end_arm_delta_zmax=abs(dz[:,:7]).max(),**names("end_effect",d)))
            y=np.stack(ys[:-1])
            z=np.stack([r["physical"] for r in originals]).astype(float)
            for t,a in ((0,z),(8,y)):
                if t==0 and method!="native":
                    continue
                std=a.std(0,ddof=1)
                noise.append(dict(scene=seed,t=t,method=method,n=DRAW_COUNT,
                        first_noise_std_max_mrad=std[0,:7].max()*1e3,
                        first_noise_std_rms_mrad=np.sqrt(np.mean(std[0,:7]**2))*1e3,
                        full_noise_std_max_mrad=std[:,:7].max()*1e3,
                        full_noise_std_rms_mrad=np.sqrt(np.mean(std[:,:7]**2))*1e3,
                        first_peak_to_peak_mrad=np.ptp(a[:,0,:7],axis=0).max()*1e3,
                        full_finger_std_max_um=std[:,7].max()*1e6))
    dest.mkdir(exist_ok=False,parents=True)
    for f,records in (("draws",rows),("integration",steps),("replays",replays),("noise",noise)):
        table(dest/(f+".csv"),records)
    save(dest/"manifest.json",dict(script=sha(__file__),probe=sha(src/"complete.json"),
        source=str(src),lossless=proof["lossless"],checkpoint=proof["checkpoint"],device=proof["device"],
        definitions={"vs_old8":"draw 0 plan 1 at matching times t=8..15",
                     "vs_draw_old8":"same stream, different t for each block. draw 8 repeats draw 0 first-plan eps",
                     "effect":"minus native paired by seed, observation and noise",
                     "integration":"end_effect uses physical scales on differences, not decoded commands mid-flow"},
        files={x.name:sha(x) for x in dest.glob("*.csv")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    probe(a.source,a.out)
