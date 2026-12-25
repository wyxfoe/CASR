"""Keep command starts, observed states and unexecuted overlap on separate clocks."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ovtm_audit_io import FM, SORT, check, first, identity, spans
from ovtm_audit_reference import condition


def norm(v):
    return np.linalg.norm(v, axis=-1)


def rotation(wxyz):
    return Rotation.from_quat(np.roll(wxyz, -1, axis=-1))


def panda(q, base):
    """Panda modified DH to joint 7. No inverse model or physics rollout."""
    p = base[:, :3].astype(float)
    rot = rotation(base[:, 3:7])
    a = [0, 0, 0, .0825, -.0825, 0, .088]
    d = [.333, 0, .316, 0, .384, 0, 0]
    alpha = [0, -1, 1, 1, -1, 1, 1]
    for i in range(7):
        rot = rot * Rotation.from_rotvec([alpha[i]*np.pi/2, 0, 0])
        p += rot.apply([a[i], 0, d[i]])
        rot = rot * Rotation.from_euler("z", q[:, i])
    return p, rot


def tcp(z):
    """Anchor fixed tool offset once at reset, test against every subsequent state."""
    base = z["robot_base"]
    ee = z["ee"]
    p, rot = panda(z["joints"], base)
    offset = rot[0].inv().apply(ee[0, :3]-p[0])
    fixed_rot = rot[0].inv()*rotation(ee[0, 3:7])
    err = norm(p+rot.apply(offset)-ee[:, :3])*1e6
    rot_error = (rotation(ee[:, 3:7]).inv()*rot*fixed_rot).magnitude()
    check(err.max() < 10 and rot_error.max() < 1e-5, "inconsistent Panda FK")
    def projected(q):
        pc, rc = panda(q, base[:-1])
        return (pc+rc.apply(offset))*1000, rc*fixed_rot
    raw, raw_rot = projected(z["raw_targets"][:, :7])
    sent, sent_rot = projected(z["arm_processed"])
    return dict(raw=raw, raw_rot=raw_rot, sent=sent, sent_rot=sent_rot, actual=ee[:, :3]*1000,
                fk_um=err.max(), fk_urad=rot_error.max()*1e6)


def outside(x, ref, prefix):
    return (x < ref[prefix+"_min"]) | (x > ref[prefix+"_max"])


def overlap(blocks, prefix, n):
    """Physical joint max |new-old| at each executable boundary, mrad."""
    diff = np.full(n, np.nan)
    if blocks is not None and blocks.shape[1] > prefix:
        check(len(blocks) == (n+prefix-1)//prefix, "plan count")
        diff[prefix::prefix] = abs(blocks[1:, 0, :7]-blocks[:-1, prefix, :7]).max(1)*1000
    return diff


def signals(r, z, ref, channels):
    """Compare each channel against its own signed range, at request times only."""
    ov = r["task"] in SORT
    stride, hz = (8, 60) if ov else (4, 20)
    if ov:
        off = int(r["policy"] == "diffusion")
        plans = z["blocks"][:, off:]
        cmd = z["requested"]
        raw = plans[:, :stride].reshape(-1, 8)[:len(cmd)]
        ix = np.minimum(np.arange(len(cmd)+1)*2, len(z["actual"]))
        q = z["observed"][ix]
        sent = cmd
    else:
        plans = z.get("predicted_chunks")
        q, raw = z["joints"], z["raw_targets"]
        cmd = z["applied_targets"]
        sent = np.column_stack([z["arm_processed"], z["finger_processed"]])
    n = len(cmd)
    t = np.arange(n)
    req = t[::stride]
    c = condition(q[:-1], ov)[req]
    zz = abs((c-ref["cm"])/ref["cs"])
    beyond = outside(c, ref, "c")
    action = outside(raw, ref, "y")
    finger = np.arange(c.shape[1]) % q.shape[1] >= 7
    lag = np.arange(c.shape[1]) >= q.shape[1]
    fg, arm = lag & finger, lag & ~finger
    role = "FM" if r["policy"] in FM else "projection"
    for name, x, bad, times, peaks in (("c", c, beyond, req, zz),
                                       ("y", raw, action, t, abs((raw-ref["ym"])/ref["ys"]))):
        for j in range(x.shape[1]):
            mask = bad[:, j]
            channels.append(dict(**identity(r), success=r["success"], role=role, kind=name,
                                 index=j, first_t=int(times[mask][0]) if mask.any() else None,
                                 count=mask.sum(), samples=len(x), low=x[:, j].min(), high=x[:, j].max(),
                                 peak_z=peaks[:, j].max()))
    def first_t(mask):
        i = first(mask)
        return None if i is None else int(req[i])
    rw = overlap(plans, stride, n)
    jump = np.r_[np.nan, abs(np.diff(cmd[:, :7], axis=0)).max(1)*1000]
    arm_error = abs(q[1:, :7]-sent[:, :7]).mean(1)*1000
    finger_error = abs(q[1:, 7:]-sent[:, 7:]).mean(1)*1000
    fz = zz[:, fg].max(1)
    stats = dict(condition_role=role, first_finger_oor_t=first_t(beyond[:, fg].any(1)),
                 first_finger_gt5_t=first_t(fz > 5), finger_z_max=fz.max(),
                 first_arm_oor_t=first_t(beyond[:, arm].any(1)),
                 first_current_oor_t=first_t(beyond[:, ~lag].any(1)),
                 first_raw_grip_oor_t=first(action[:, 7]), first_raw_arm_oor_t=first(action[:, :7].any(1)),
                 rewrite_gt50_t=first(rw > 50), jump_gt50_t=first(jump > 50),
                 rewrite_peak_mrad=np.nanmax(rw) if np.isfinite(rw).any() else None,
                 arm_post_mae_mrad=arm_error.mean(), arm_post_peak_mae_mrad=arm_error.max(),
                 finger_post_mae_mm=finger_error.mean(),
                 arm_processed_max_mrad=abs(sent[:, :7]-cmd[:, :7]).max()*1000,
                 arm_post_over_demo_t=first(abs(q[1:, :7]-sent[:, :7]).max(1) > ref["max_label_vs_next_state_rad"]))
    # Per-request arrays are sparse in t, no interpolation of conditions or model output.
    timeline = dict(rewrite=rw, jump=jump, post=arm_error, finger_post=finger_error)
    for key, values in (("finger_z", fz), ("arm_z", zz[:, arm].max(1)),
                        ("finger_oor", beyond[:, fg].any(1)), ("arm_oor", beyond[:, arm].any(1))):
        timeline[key] = np.full(n, np.nan)
        timeline[key][req] = values
    return stats, timeline


def pose_window(eligible, xyz_mm, attitude, position_mm, angle_rad, ticks=10):
    """TacMind resets the pose anchor on a miss or excess drift from that anchor."""
    passed = np.zeros(len(eligible), bool)
    for start, stop in spans(eligible):
        anchor = start
        for i in range(start+1, stop):
            if (norm(xyz_mm[i]-xyz_mm[anchor]) > position_mm or
                    (attitude[anchor].inv()*attitude[i]).magnitude() > angle_rad):
                anchor = i
            passed[i] = i-anchor >= ticks
    return passed
