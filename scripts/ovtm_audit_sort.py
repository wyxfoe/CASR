"""C1. Native classification gates and handling in the recorded world frame."""
from __future__ import annotations

import numpy as np

from ovtm_audit_io import OV_SEEDS, SORT, at, check, first, identity, ov_arrays, spans
from ovtm_audit_signals import norm, panda, signals


def sec(i):
    return at(i, 120)


def footprint(xyz, goal):
    return (abs(xyz[:, :2]-goal[:2]) < .04).all(1)


def gates(d, m):
    """Rebuild official success independently, including its first physics tick."""
    xyz = d["xyz"]
    goal, other = np.asarray(m["goal"]), np.asarray(m["other_goal"])
    upright = 1-2*(d["quat"][:, :2]**2).sum(1)
    gate = goal[2]+.0075+.055+.118181646+.050-.010
    tests = dict(footprint=footprint(xyz, goal), height=abs(xyz[:, 2]-(goal[2]+.0075)) < .010,
                 upright=upright > .965, open=d["state"][:, 7] >= .039-.01-1e-12)
    ready = np.logical_and.reduce(list(tests.values()))
    success = first(ready & (d["ee"][:, 2] >= gate))
    check(success == (m["n"] if m["success"] else None), (m["arm"], m["seed"], success))
    return tests, ready, gate, upright, footprint(xyz, other)


def handling(d, up, loss, offset, cmd):
    """Compare same-row EE and a one-tick sensor alignment as a sensitivity check."""
    t = d["tick"]
    ee, xyz = d["ee"].astype(float)*1000, d["xyz"].astype(float)*1000
    rel = xyz-ee
    alt = xyz-ee[d["pad_step"]]
    ref = slice(max(up-12, 0), up)
    measured = d["state"][:, 7]*1000
    base = np.median(cmd[ref])
    drift = norm(rel-rel[up])
    dz = rel[:, 2]-rel[up, 2]
    after = t >= up
    info = dict(hold_command_mm=base, hold_observed_mm=np.median(measured[ref]))
    for delta, name in ((.25, "025"), (.5, "050"), (1., "100")):
        i = first((t[:-1] >= up) & (cmd >= base+delta), 6)
        info[f"open_{name}_s"] = sec(i)
        if delta == .5:
            info["plan_for_open_s"] = sec((i//16)*16) if i is not None and offset is not None else None
            info["observed_open_s"] = sec(first(after & (measured >= np.median(measured[ref])+.5), 6))
    for cutoff in (2, 3, 5):
        info[f"drift_{cutoff}_s"] = sec(first(after & (drift >= cutoff), 6))
    info["drift_3_pad_clock_s"] = sec(first(after & (norm(alt-alt[up]) >= 3), 6))
    info["down_3_s"] = sec(first(after & (dz <= -3), 6))
    if loss is not None:
        i = loss-1
        info.update(last_cmd_mm=cmd[i], measured_at_loss_mm=measured[loss],
                    loss_dz_mm=dz[loss], loss_drift_mm=drift[loss], z_at_loss_mm=xyz[loss, 2],
                    vz_at_loss_mm_s=(xyz[loss, 2]-xyz[i, 2])*120, ee_z_at_loss_mm=ee[loss, 2],
                    ee_vz_at_loss_mm_s=(ee[loss, 2]-ee[i, 2])*120,
                    loss_xy_to_goal_mm=norm(xyz[loss, :2]-np.asarray(d["goal_xy_mm"])),
                    contact_reappears_s=sec(first((t > loss) & (d["contact_vertices"] > 0).any(1), 6)))
    return info, drift, dz


def flange(q):
    """World XYZ only. The 107 mm flange offset is checked against every logged EE sample."""
    base = np.zeros((len(q), 7))
    base[:, 3] = 1
    p, rot = panda(q, base)
    return p+rot.apply([0, 0, .107])


def direction_and_height(d, ready, gate, up, side):
    error = norm(flange(d["state"])-d["ee"])*1e6
    check(error.max() < 2, "OpenViTac flange position")
    sent = flange(d["sent"])
    above = (sent[:, 2] >= gate) & ready[:-1] & ready[1:]
    y = side*(sent[:, 1]-d["xyz"][0, 1])*1000
    info = dict(fk_um=error.max(), cmd_above_gate_s=sec(first(above)),
                cmd_above_gate_total_s=above.sum()/120,
                cmd_above_gate_longest_s=max((j-i for i, j in spans(above)), default=0)/120,
                cmd_ready_margin_mm=(sent[ready[1:], 2].max()-gate)*1000 if ready[1:].any() else None,
                cmd_away_s=sec(first((d["tick"][:-1] >= up) & (y < -10), 6)) if up is not None else None)
    return info, sent


def episode(r, a, d, m):
    tests, ready, gate, upright, wrong = gates(d, m)
    xyz, ee, ticks = d["xyz"], d["ee"], d["tick"]
    touch = d["contact_vertices"] > 0
    both = touch.all(1)
    moving = both & (xyz[:, 2] >= .020)
    grasp, up = first(both, 6), first(moving, 6)
    post_grasp = ticks > (grasp if grasp is not None else len(ticks))
    first_clear = first(post_grasp & ~touch.any(1), 6)
    after = ticks > (up if up is not None else len(ticks))
    bilateral = first(after & ~both, 6)
    empty = after & ~touch.any(1)
    loss = first(empty, 6)
    right_at, wrong_at = first(moving & tests["footprint"], 6), first(moving & wrong, 6)
    choice = min((i for i in (right_at, wrong_at) if i is not None), default=None)
    retained = choice is not None and choice >= up and (bilateral is None or bilateral >= choice)
    slip = loss is not None and not (tests["footprint"][loss] or wrong[loss])
    place = first(ready)
    spans_ok = spans(ready)
    leave = spans_ok[0][1] if spans_ok and spans_ok[0][1] < len(ready) else None
    def failed(i):
        return "+".join(k for k, v in tests.items() if not v[i])
    side = np.sign(m["goal"][1]-xyz[0, 1])
    signed_y = side*(xyz[:, 1]-xyz[0, 1])*1000
    away = first(moving & (signed_y < -10), 6)
    toward = first(moving & (signed_y > 10), 6)
    offset = None if not a else int(r["policy"] == "diffusion")
    cmd = d["sent"][:, 7]*1000
    if a:
        raw = a["blocks"][:, offset:offset+8, 7].reshape(-1)[:len(a["requested"])]
        raw_mm = np.repeat(raw*40, 2)[:len(cmd)]
        req = np.repeat(a["requested"][:, 7]*1000, 2)[:len(cmd)]
    else:
        raw_mm, req = np.full_like(cmd, np.nan), np.full_like(cmd, np.nan)
    if m["success"]:
        stage, event = "success", m["n"]
    elif up is None:
        stage, event = ("no_sustained_lift" if grasp is not None else "no_sustained_bilateral_contact"), first_clear
    elif slip:
        stage, event = "lost_contact_outside_plate", loss
    elif choice is None:
        stage, event = "no_transfer_to_plate", bilateral
    elif choice == wrong_at:
        stage, event = "wrong_plate_first", away if away is not None else choice
    elif place is not None and not ready[-1]:
        stage, event = "placement_not_maintained", leave
    elif place is not None:
        stage, event = "retract_gate", m["n"]
    else:
        stage, event = "placement_or_release", loss
    check(r.get("previous_stage", stage) == stage, (identity(r), stage))
    check(m["target_plate"] == ("blue_plate" if m["label"] in ("light", "soft") else "yellow_plate"),
          m["label"])
    info = dict(stage=stage, event_s=sec(event), grasp_s=sec(grasp), lift_s=sec(up),
                retained=retained, first_side_correct_s=sec(toward), first_side_wrong_s=sec(away),
                first_plate_s=sec(choice), first_plate_correct=choice is not None and choice == right_at,
                first_plate_wrong=choice is not None and choice == wrong_at,
                first_one_off_s=sec(bilateral), both_off_s=sec(loss), clear_after_grasp_s=sec(first_clear),
                first_both_empty_s=sec(first(empty)), both_off_3ticks_s=sec(first(empty, 3)),
                both_off_12ticks_s=sec(first(empty, 12)),
                ready_break_contact=bool(touch[leave].any()) if leave is not None else None,
                wrong_footprint_final=wrong[-1],
                placed_at_end=ready[-1], ready_s=sec(place), ready_total_s=ready.sum()/120,
                first_ready_end_s=sec(leave), first_ready_break=failed(leave) if leave is not None else None,
                final_unmet_before_retract=failed(-1), final_upright=upright[-1],
                gate_mm=gate*1000, min_retract_shortfall_mm=(gate-ee[ready, 2].max())*1000 if ready.any() else None,
                max_z_both_mm=xyz[both, 2].max()*1000 if both.any() else None,
                standby_y_mm=d["other_xyz"][0, 1]*1000,
                stale_n=d["stale"].any(1).sum(), invalid_n=(~d["pad_valid"].all(1)).sum(),
                fallback_n=(~d["object_sensor"]).sum(), lag_one_ticks=((ticks-d["pad_step"]) == 1).sum(),
                counter_only_n=((d["contact_count"] > 0) & ~touch).any(1).sum())
    arm_info, projected = direction_and_height(d, ready, gate, up, side)
    info.update(arm_info)
    drift = dz = np.full(len(ticks), np.nan)
    if up is not None:
        extra, drift, dz = handling(dict(d, goal_xy_mm=np.array(m["goal"][:2])*1000), up, loss, offset, cmd)
        info.update(extra)
        if a and extra["open_050_s"] is not None:
            k, j = divmod(round(extra["open_050_s"]*60), 8)
            info["open_new_mm"] = a["blocks"][k, offset+j, 7]*40
            if k and offset+j+8 < a["blocks"].shape[1]:
                info["open_old_mm"] = a["blocks"][k-1, offset+j+8, 7]*40
        if stage == "lost_contact_outside_plate":
            # Earlier than loss is not necessarily diagnostic: success controls can open too.
            info["candidate_open_before_loss"] = extra["open_050_s"] is not None and extra["open_050_s"] < sec(loss)
        if loss is not None:
            lo = max(0, loss-120)
            info["max_decode_window_mm"] = abs(cmd[lo:loss]-raw_mm[lo:loss]).max() if a else None
            info["pre_loss_clip_n"] = int(((raw_mm[lo:loss] < 0) | (raw_mm[lo:loss] > 39)).sum()) if a else None
            info["post_mae_window_mm"] = abs(cmd[lo:loss]-d["state"][lo+1:loss+1, 7]*1000).mean()
            info["arm_mae_window_mrad"] = abs(d["sent"][lo:loss, :7]-d["state"][lo+1:loss+1, :7]).mean()*1000
            info["min_contact_prior_50ms"] = d["contact_vertices"][loss-6:loss].min()
    def velocity(x):
        return np.r_[np.nan, np.diff(x.astype(float))*120000]
    curves = dict(tick=ticks, time=ticks/120, cmd_tick=np.r_[ticks[:-1], np.nan],
                  raw_mm=np.r_[raw_mm, np.nan], requested_mm=np.r_[req, np.nan], sent_mm=np.r_[cmd, np.nan],
                  observed_mm=d["state"][:, 7]*1000, left=d["contact_vertices"][:, 0],
                  right=d["contact_vertices"][:, 1], stale=d["stale"].any(1), valid=d["pad_valid"].all(1),
                  object_sensor=d["object_sensor"], pad_step=d["pad_step"], relative_mm=drift,
                  relative_dz_mm=dz, z_mm=xyz[:, 2]*1000, ee_z_mm=ee[:, 2]*1000,
                  vz_mm_s=velocity(xyz[:, 2]), ee_vz_mm_s=velocity(ee[:, 2]),
                  speed_mm_s=np.r_[np.nan, norm(np.diff(xyz, axis=0))*120000],
                  ee_speed_mm_s=np.r_[np.nan, norm(np.diff(ee, axis=0))*120000],
                  cmd_ee_z_mm=np.r_[projected[:, 2]*1000, np.nan], cmd_ee_y_mm=np.r_[projected[:, 1]*1000, np.nan],
                  x_mm=xyz[:, 0]*1000, signed_y_mm=signed_y, upright=upright, ready=ready)
    return info, curves


def analyze(root, ledger, refs, channels):
    records, traces, resets = [], {}, {}
    for r in ledger:
        if r["task"] not in SORT:
            continue
        a, d, m = ov_arrays(root, r, verify=False)
        t, p, s = r["task"], r["policy"], r["scene"]
        info, series = episode(r, a, d, m)
        init = np.r_[d["state"][0], d["ee"][0], d["xyz"][0], d["other_xyz"][0],
                     d["quat"][0], m["goal"], m["other_goal"]]
        ref = resets.setdefault((t, s), init)
        info.update(reset_arm_max_mrad=abs(init[:7]-ref[:7]).max()*1000,
                    reset_finger_um=abs(init[7]-ref[7])*1e6,
                    reset_positions_max_mm=abs(init[8:17]-ref[8:17]).max()*1e3,
                    reset_quat_max=abs(init[17:21]-ref[17:21]).max())
        check(np.array_equal(init[21:], ref[21:]), (t, s, "goals"))
        if a:
            stats, _ = signals(r, a, refs[t], channels)
            info.update(stats)
        records.append({**r, **info})
        traces[t, p, s] = series
    # Select all comparison windows by Query's time, independent of the comparator's outcome.
    windows = []
    for s in OV_SEEDS:
        anchor = next(r for r in records if (r["task"], r["policy"], r["scene"]) == (SORT[0], "query", s))
        center = round(anchor["both_off_s"]*120)
        for r in records:
            if r["scene"] != s or (r["task"] == SORT[1] and r["policy"] != "query"):
                continue
            ts = traces[r["task"], r["policy"], s]
            for i in range(center-120, center+61):
                windows.append(dict(**identity(r), query_loss_relative_s=(i-center)/120,
                                    **{k: v[i] for k, v in ts.items()}))
            r["open_before_query_loss"] = r.get("open_050_s") is not None and r["open_050_s"] < center/120
            anchor_up = anchor["lift_s"]
            if r["lift_s"] is not None:
                aligned = round((r["lift_s"]-anchor_up)*120)+center
                r["q_lift_aligned_mm"] = ts["observed_mm"][aligned]
                r["cmd_lift_aligned_mm"] = ts["sent_mm"][aligned-1]
                r["both_lift_aligned"] = min(ts["left"][aligned], ts["right"][aligned]) > 0
            r["q_at_query_loss_mm"] = ts["observed_mm"][center]
            r["cmd_before_query_loss_mm"] = ts["sent_mm"][center-1]
            r["z_at_query_loss_mm"] = ts["z_mm"][center]
    return records, traces, windows
