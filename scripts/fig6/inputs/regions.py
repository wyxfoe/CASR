"""Blind cap labels from measured geometry and source pixels. No attention inputs."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.adaptive_plan import require
from .pixels import CAMERAS, WINDOW, image
from .records import TIMES, VIEWS, dump

REFERENCE = 27
CAPS = {"target": "cap_horizontal", "distractor": "cap_crosshatch"}


def grid(center):
    """Continuous edge coordinates. The first model pixel center is (0.5, 0.5)."""
    if center is None or not all(0 <= v < 256 for v in center):
        return None
    x, y = center
    return [int(y // 64), int(x // 64)]


def component(rgb, box):
    """Return the unrounded center and outline of the selected component at model resolution."""
    from timeline_recog_geometry import cyan

    _, labels, stats, centers = cv2.connectedComponentsWithStats(cyan(rgb))
    (i,) = np.flatnonzero((stats == box[:5]).all(1))
    center = centers[i]
    require(tuple(round(float(x), 2) for x in center) == tuple(box[-2:]), "cap identity mismatch")
    mask = (labels == i).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    require(len(contours) == 1, "unexpected component topology")
    return (center + .5).tolist(), (contours[0][:, 0] + .5).tolist(), mask


def geometry(obs, folder):
    """Compute source-calibrated world poses and cross-check the upstream camera projection."""
    from ovtm_audit_signals import panda, rotation
    from timeline_recog_geometry import fixed_camera, geometry as native_geometry

    ep = obs.episode
    z, n = ep.z, ep.meta["steps"]
    cameras = ep.trace["contract"]["cameras"]
    rgb0 = obs.native.get("agentview", {}).get(0)
    names = dict(base="robot_base", ee="ee", objects="objects", destination="destination",
                 q="joints", raw="raw_targets", sent="arm_processed")
    data = {k: z[key][:n] for k, key in names.items()}
    fk = native_geometry(dict(n_frames=n, split="dev", cameras=cameras, has_rgb=rgb0 is not None),
                         dict(data, agentview_initial=rgb0))
    require(rgb0 is None or fk["reg_valid"], "initial image registration")
    slots = ep.trace["layout"]["slots"]
    require(sorted(slots) == [0, 1, 2] and fk["by_slot"][slots].tolist() == [0, 1, 2],
            "measured slots differ from recorded cap identity")

    # Camera convention is OpenGL, with -Z forward and +Y up. Store camera-to-world axes.
    ticks = np.asarray(list(WINDOW))
    p, rot = panda(z["joints"][ticks], z["robot_base"][ticks])
    hand = rot * Rotation.from_euler("z", -np.pi/4)
    c = cameras["wristview"]
    xyz = p + rot.apply([0, 0, .107]) + hand.apply(c["position"])
    wrist = hand * rotation(np.array(c["rotation"]))
    root, fixed, focal = fixed_camera(dict(cameras=cameras), z["robot_base"][0])
    origin = np.stack([np.broadcast_to(root, xyz.shape), xyz], axis=1)
    axes = np.stack([np.broadcast_to(fixed.as_matrix(), (len(ticks), 3, 3)), wrist.as_matrix()], axis=1)
    focals = np.array([focal, 448*c["focal_length"]/c["horizontal_aperture"]])
    points = fk["centers"][ticks]/1000
    rays = np.einsum("tvij,tvki->tvkj", axes, points[:, None] - origin[:, :, None])
    projected = 224 + rays[..., :2] * [1, -1] * focals[None, :, None, None] / -rays[..., 2:]
    native = np.stack([fk[name][ticks, :3, :2] + .5 for name in CAMERAS], axis=1)
    np.testing.assert_allclose(projected, native, rtol=0, atol=1e-9)
    np.savez_compressed(folder / "geometry.npz", t=ticks, slots_by_object=np.asarray(slots),
                        origin_m=origin, camera_to_world=axes, focal_px=focals, centers_world_m=points,
                        centers_native_xy=projected, centers_model_xy=projected*256/448,
                        joints=z["joints"][ticks], ee=z["ee"][ticks])
    movement = {}
    for t in TIMES:
        j, i = t-WINDOW.start, 48-WINDOW.start
        movement[f"t{t:03d}"] = dict(
            max_arm_change_rad=float(abs(z["joints"][48, :7]-z["joints"][t, :7]).max()),
            finger_changes_mm=((z["joints"][t, 7:]-z["joints"][48, 7:])*1000).tolist(),
            wrist_translation_mm=float(np.linalg.norm(xyz[j]-xyz[i])*1000),
            wrist_rotation_deg=float(np.degrees((wrist[i].inv()*wrist[j]).magnitude())),
            target_motion_mm=float(np.linalg.norm(points[i, slots[1]]-points[j, slots[1]])*1000))
    transform = dict(
        frame_axes="t, camera, slot, xy. camera order agentview then wristview. xy in pixel-edge units",
        geometry_axes=dict(t="40 control steps 17..56", slots_by_object="smooth, horizontal, crosshatch",
                           origin_m="t,camera,xyz", camera_to_world="t,camera,row,column",
                           centers_world_m="t,slot,xyz", centers_native_xy="t,camera,slot,xy",
                           centers_model_xy="t,camera,slot,xy", focal_px="camera", joints="t,joint",
                           ee="t,xyz+wxyz"),
        cameras=cameras, measured_slots_by_object=slots, fk_error_um=fk["fk_um"],
        registration="verified_initial_native" if rgb0 is not None else "measured_pose_and_model_pixels",
        reprojection_mm=fk.get("reproj_max_mm"), cap_center_offset_m=[0., 0., .012],
        nominal_cap_diameter_m=.043, origin="top left edge", first_pixel_center_xy=[.5, .5],
        camera=dict(order=list(CAMERAS), source_wh=[448, 448], model_wh=[256, 256], crop_xywh=[0, 0, 448, 448],
                    xy_scale=[256/448, 256/448], operation="RGB uint8, cv2.INTER_AREA, no flip"),
        touch=dict(order=["gsmini_left", "gsmini_right"], source_wh=[320, 240], model_wh=[16, 28],
                   crop_xywh=[0, 0, 320, 240], xy_scale=[16/320, 28/240],
                   operation="RGB uint8 to cv2.COLOR_RGB2GRAY then cv2.INTER_AREA, no flip"),
        movement_from_t048=movement)
    dump(folder / "transforms.json", transform)
    return fk, movement


def stability(frames, role, times):
    """Reject when the projected path or a measured center leaves the reference cell."""
    ref = frames[f"t{REFERENCE:03d}"][role]
    data = [frames[f"t{i:03d}"][role] for i in times]
    drift = max(float(np.linalg.norm(np.subtract(x["projected_xy"], ref["projected_xy"]))) for x in data)
    available = [x for x in data if x["visible"]]
    consistent = ref["visible"] is True and all(grid(x["projected_xy"]) == ref["grid_rc"] for x in data)
    consistent = consistent and all(x["grid_rc"] == ref["grid_rc"] for x in available)
    return dict(stable=consistent, visible_positions=len(available), max_projection_drift_px=drift,
                all_frames_present=all(x["policy_vote"] is not None for x in data))


def comparison(agent):
    windows = {}
    ref = agent["t027"]
    for t in TIMES:
        support = list(range(t-31, t-15, 2))
        tests = {role: stability(agent, role, support) for role in CAPS}
        if any(ref[k]["visible"] is not True for k in CAPS):
            reason = "reference_unresolved"
        elif ref["target"]["grid_rc"] == ref["distractor"]["grid_rc"]:
            reason = "same_cell"
        elif not all(v["stable"] and v["all_frames_present"] for v in tests.values()):
            reason = "unstable_or_incomplete_window"
        else:
            reason = "distinct_stable_cells"
        windows[f"t{t:03d}"] = dict(**tests, support=support, reason=reason,
                                    valid_for_comparison=reason == "distinct_stable_cells")
    return windows


def annotate(obs, folder):
    """The measured object index, camera and slot come from the archived official task."""
    from timeline_recog_pixels import inspect, dual_scale

    ep = obs.episode
    fk, motion = geometry(obs, folder)
    slot = {role: ep.trace["layout"]["slots"][ep.trace["object_names"].index(name)] for role, name in CAPS.items()}
    labels = {}
    for j, name in enumerate(CAMERAS):
        camera = VIEWS[name]
        frames = labels[camera] = {}
        for i in WINDOW:
            key = f"t{i:03d}"
            frame = frames[key] = {}
            projection = fk[name][i]
            raw = obs.native.get(name, {}).get(i)
            rgb = obs.frames["rgb"].get(i)
            measured = inspect(rgb[j], projection) if rgb is not None else {}
            native = dual_scale(raw, projection) if raw is not None else {}
            for role, cap in CAPS.items():
                loc = projection[slot[role]]
                cue = "position_s" + str(slot[role])
                vote, reason, box = measured.get(cue, (None, "missing_pixels", None))
                archived = ep.views.get(i, {}).get(camera) if role == "target" else None
                consensus, raw_vote = None, None
                if native:
                    consensus, raw_vote, small_vote = native[cue][:3]
                    require(small_vote == vote, "source resize changed detector output")
                    if archived is not None:
                        require(archived == consensus, "native two-resolution visibility differs")
                if i == REFERENCE and role == "target" and rgb is not None:
                    require(vote == archived, "reference visibility differs from the signed annotation")
                accepted = vote if consensus is None else consensus
                if archived is not None and accepted != archived:
                    accepted = -1
                item = frame[role] = dict(
                    cap=cap, slot=int(slot[role]), visible=bool(accepted) if accepted in (0, 1) else None,
                    reason=reason if accepted == vote else "unresolved_at_both_scales",
                    native_vote=raw_vote, policy_vote=vote, archived_vote=archived,
                    projected_xy=((loc[:2]+.5)*256/448).tolist(), expected_diameter_px=float(loc[2]*256/448),
                    depth_m=float(loc[3]), center_xy=None, grid_rc=None, bbox_xywh=None, polygon_xy=None, mask=None)
                if item["visible"]:
                    center, polygon, mask = component(rgb[j], box)
                    relative = f"masks/{camera}/{key}_{role}.png"
                    image(folder / relative, mask)
                    item.update(center_xy=center, grid_rc=grid(center), bbox_xywh=list(box[:4]),
                                polygon_xy=polygon, mask=relative, area_px=int(np.count_nonzero(mask)))
        for role in CAPS:
            frames["t027"][role]["stable"] = all(
                stability(frames, role, list(range(t-31, t-15, 2)))["stable"] for t in TIMES)
    criterion = comparison(labels["agent"])
    valid = all(x["valid_for_comparison"] for x in criterion.values())
    reasons = sorted({x["reason"] for x in criterion.values()})
    roi = dict(archive_key=ep.key, reference_t=REFERENCE, grid_shape=[4, 4], coordinate_space="256x256 pixel edges",
               grid_order="row,column, zero-based", method="calibrated projection and measured cyan component",
               support="Eight sampled positions per slot. Grid assignment uses the visible component centroid.",
               motion=motion, valid_for_comparison=valid, reason="|".join(reasons), windows=criterion, **labels)
    dump(folder / "roi.json", roi)
    return roi
