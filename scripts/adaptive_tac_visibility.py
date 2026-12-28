"""Post-hoc position evidence at the actual Recog 07 replan times.

Resolve the horizontal cap from the measured, filtered object order. Only the
archived camera pixels can establish visibility. This does not classify cap
texture, claim useful visual memory, or establish causal use by a policy.
"""
from __future__ import annotations

import numpy as np

from recog07_freeze_rollout_io import raw_arrays
from tacmind_rollout import CAMERAS, require
from timeline_recog_geometry import geometry
from timeline_recog_pixels import binocular, classify_frame


def opportunities(requests, selection, measure, target_xyz, read_t):
    """Separate requests strictly before the selected prefix from its own observation."""
    if selection is None:
        return dict(status="no_clear_selection", before_selection=None, at_selection=None)
    require(selection in requests, "missing selection request")
    rows = []
    for t, request in sorted(requests.items()):
        if t > selection:
            break
        history = sorted({i for i in request["history_source_indices"] if i < t})
        current = measure(t)
        hidden = current == 0
        # A covered current view cannot be evidence of a missing cue. At t=0
        # all padding is current, and NH has no earlier visual data at any t.
        observed = {i: measure(i) for i in history} if hidden else {}
        recover = [i for i, value in observed.items() if value == 1]
        unresolved = [i for i, value in observed.items() if value == -1]
        available = None
        if hidden and history:
            if recover:
                available = True
            elif not unresolved:
                available = False
        distances = [float(np.linalg.norm(target_xyz[t]-target_xyz[i])*1000) for i in recover]
        rows.append(dict(t=t, current=current, hidden_both=hidden, past=history, visible_past=recover,
                         displacement_mm=distances, unknown_past=unresolved, history_supplies_position=available,
                         at_or_after_read=None if read_t is None else t >= read_t))
    before = rows[:-1]
    positive = [r["t"] for r in before if r["history_supplies_position"] is True]
    unknown = [r["t"] for r in before if r["current"] == -1 or
               (r["hidden_both"] and r["past"] and r["history_supplies_position"] is None)]
    summary = dict(requests=len(before), with_past=sum(bool(r["past"]) for r in before),
                   hidden=sum(r["hidden_both"] for r in before),
                   eligible=sum(r["history_supplies_position"] is not None for r in before),
                   supported_t=positive, uncertain_t=unknown, rows=before)
    return dict(status="measured", before_selection=summary, at_selection=rows[-1])


def visibility(folder, tr, z, requests, metrics):
    selection = metrics["selection_request_t"]
    if selection is None:
        return dict(status="no_clear_selection", before_selection=None, at_selection=None)
    n = tr["steps"]
    views = raw_arrays(folder, n+1)
    data = dict(base=z["robot_base"][:n], ee=z["ee"][:n], objects=z["objects"][:n],
                destination=z["destination"][:n], q=z["joints"][:n], raw=z["raw_targets"],
                sent=z["arm_processed"], agentview_initial=views["agentview"][0])
    info = dict(n_frames=n, split="dev", has_rgb=True, cameras=tr["contract"]["cameras"])
    fk = geometry(info, data)
    slot = int(np.flatnonzero(fk["by_slot"] == 1)[0])
    require(slot == tr["layout"]["target_slot"], "settled cap slot does not match the generator")
    cue = f"position_s{slot}"
    evidence = {}

    def measure(i):
        if i not in evidence:
            images = {k: views[k][i] for k in CAMERAS}
            pixels = classify_frame(fk, i, images, ())
            record = {}
            for k in CAMERAS:
                status, native, policy, reason = pixels[k][cue][:4]
                record[k] = dict(visible=status, native=native, policy=policy, reason=reason)
            record["either"] = binocular(*(record[k]["visible"] for k in CAMERAS))
            evidence[i] = record
        return evidence[i]["either"]

    summary = opportunities(requests, selection, measure, data["objects"][:, 1, :3].astype(float),
                            metrics["first_fusion_read_t"])
    summary.update(target_slot=slot, fk_um=fk["fk_um"], registration_valid=fk["reg_valid"],
                   reprojection_mm=fk.get("reproj_max_mm"), evidence=evidence,
                   cue="horizontal cap position, not texture classification or policy use",
                   convention="1 visible, 0 absent in both resolutions, -1 uncertain")
    return summary
