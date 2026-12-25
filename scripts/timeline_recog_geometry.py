"""Geometric registration for pixel measurements. Projections alone cannot vote visible."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ovtm_audit_signals import panda, rotation
from timeline_recog_inputs import CAMERAS, check

# Reset contract defines a common XY translation plus a permutation of the three caps.
# The HDF5 slot enumeration differs from the image slot enumeration.
RESET = np.array([[.05, -.05, .42], [.17, -.05, .42], [.11, .08, .42]])
SEARCH_TO_SLOT = (0, 2, 1)
TCP_OFFSET = np.array([-.00059807, .00027374, .22518199])  # joint 7, inferred at nominal reset


def cyan(rgb):
    return cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (87, 32, 35), (107, 200, 255))


def fixed_camera(info, base):
    c = info["cameras"]["agentview"]
    check(c["convention"] == "opengl" and c["resolution"] == [448, 448], "camera")
    rb = rotation(base[3:7])
    origin = base[:3]+rb.apply(c["position"])
    return origin, rb*rotation(np.array(c["rotation"])), 448*c["focal_length"]/c["horizontal_aperture"]


def register(rgb0, camera):
    """Ray/plane estimate from native cap masks exclusively. Do not use slot category labels."""
    origin, rot, f = camera
    _, _, stats, centers = cv2.connectedComponentsWithStats(cyan(rgb0))
    keep = (stats[:, 1] > 260) & (stats[:, 4] > 350)
    pts = centers[keep]
    if len(pts) != 3:
        return None, None
    side = np.argmax(pts[:, 0])
    left = sorted(set(range(3))-{side}, key=lambda k: pts[k, 1])
    pixels = pts[left+[side]]
    rays = rot.apply(np.column_stack([(pixels-223.5)/[f, -f], -np.ones(3)]))
    xyz = origin+rays*((.432-origin[2])/rays[:, 2:3])
    estimates = xyz[:, :2]-RESET[:, :2]
    shift = np.median(estimates, axis=0)
    err = np.linalg.norm(estimates-shift, axis=1).max()*1000
    if err > 8 or np.any(shift < [-.026, -.019]) or np.any(shift > [.007, .026]):
        return None, float(err)
    return RESET+np.r_[shift, 0], float(err)


def projection(origin, rot, f, locations, diameter):
    vectors = locations-origin
    rays = np.einsum("...ji,...kj->...ki", rot.as_matrix(), vectors)
    depth = -rays[..., 2]
    xy = 223.5+rays[..., :2]/np.maximum(depth[..., None], 1e-6)*[f, -f]
    size = f*diameter/np.maximum(depth, 1e-6)
    return np.concatenate([xy, size[..., None], depth[..., None]], axis=-1)


def geometry(info, z):
    n = info["n_frames"]
    dev = info["split"] == "dev"
    base = z["base"] if dev else np.tile(info["base"], (n, 1))
    p, r = panda(z["q"], base)
    tcp = p+r.apply(TCP_OFFSET)
    fk_um = None
    if dev:
        fk_um = float(np.linalg.norm(tcp-z["ee"][:, :3], axis=1).max()*1e6)
        check(fk_um < 10, ("TCP calibration", fk_um))
        tcp = z["ee"][:, :3]
    fk = dict(actual=tcp*1000, fk_um=fk_um)
    for name in ("raw", "sent"):
        pc, rc = panda(z[name][:, :7], base[:n])
        fk[name] = (pc+rc.apply(TCP_OFFSET))*1000
    fixed = fixed_camera(info, base[0])
    estimate, err = (register(z["agentview_initial"], fixed) if info["has_rgb"] else (None, None))
    fk["reg_error_mm"] = err
    fk["reg_valid"] = int(estimate is not None)
    if dev:
        orig = z["objects"][0, :, :3]
        order = np.argmin(np.linalg.norm(orig[None]-RESET[:, None], axis=-1), axis=1)
        check(sorted(order) == [0, 1, 2], "slot permutation")
        fk["by_slot"] = order
        if estimate is not None:
            fk["reproj_max_mm"] = float(np.linalg.norm(estimate-orig[order], axis=1).max()*1000)
        poses = z["objects"][:, order]
        centers = poses[:, :, :3]+rotation(poses[:, :, 3:7].reshape(-1, 4)).apply(
            [0, 0, .012]).reshape(len(tcp), 3, 3)
        roots = poses[:, :, :3]
        bowl = z["destination"][:, :3]+[0, 0, .014]
    elif estimate is not None:
        roots = np.broadcast_to(estimate, (n, 3, 3))
        centers = roots+[0, 0, .012]
        bowl = np.broadcast_to(estimate[0]+[-.01, -.19, .014], (n, 3))
    else:
        return fk
    fk.update(roots=roots*1000, centers=centers*1000)
    xyz = np.concatenate([centers[:n], bowl[:n, None]], axis=1)
    diam = np.array([.043, .043, .043, .065])
    fk[CAMERAS[0]] = projection(*fixed, xyz, diam)
    c = info["cameras"]["wristview"]
    check(c["convention"] == "opengl" and c["resolution"] == [448, 448], "wrist")
    hand = r[:n]*Rotation.from_euler("z", -np.pi/4)
    origin = p[:n]+r[:n].apply([0, 0, .107])+hand.apply(c["position"])
    wrist = hand*rotation(np.array(c["rotation"]))
    fk[CAMERAS[1]] = projection(origin[:, None], wrist, 448*c["focal_length"]/c["horizontal_aperture"],
                               xyz, diam)
    return fk


def contact_slot(fk, z, event, j):
    frame = (event["first_touch_tick"]+4)//5
    if "by_slot" in fk:
        return int(np.flatnonzero(fk["by_slot"] == j)[0]), "measured_pose_filter", None
    if "roots" not in fk:
        return None, "registration_unknown", None
    distance = np.linalg.norm(fk["actual"][frame, :2]-fk["roots"][frame, :, :2], axis=-1)
    idx, runner = np.argsort(distance)[:2]
    discrepancy = float(distance[idx])
    if discrepancy > 30 or distance[runner]-distance[idx] < 50:
        return None, "spatial_ambiguity", discrepancy
    slot = int(z["slot"][frame])
    if slot not in range(3) or SEARCH_TO_SLOT[slot] != idx:
        return None, "teacher_slot_disagreement", discrepancy
    return int(idx), "image_registration_fk_and_slot", discrepancy
