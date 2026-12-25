"""Same-cue per-camera evidence from actual pixels, with native and policy resolution checks."""
from __future__ import annotations

import cv2
import numpy as np

from timeline_recog_geometry import cyan
from timeline_recog_inputs import CAMERAS, check

POSITION = tuple(f"position_s{j}" for j in range(3))
SURFACE = tuple(f"surface_s{j}" for j in range(3))
CUES = POSITION+("layout",)+SURFACE+("bowl",)


def conjunction(values):
    return 0 if 0 in values else (-1 if -1 in values else 1)


def binocular(a, b):
    return 1 if 1 in (a, b) else (0 if a == b == 0 else -1)


def consensus(raw, scaled):
    return raw if raw == scaled else -1


def policy_rgb(image):
    return cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)


def components(mask):
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    keep = stats[1:, 4] >= 4
    return stats[1:][keep], centers[1:][keep]


def position(mask, stats, centers, geom, minimum):
    """Find one actually present cyan component in a projected search neighborhood."""
    x, y, d, depth = geom
    h, w = mask.shape
    if depth <= 0:
        return 0, "behind_camera", None
    if x+d < 0 or y+d < 0 or x-d >= w or y-d >= h:
        return 0, "outside_field", None
    if d < minimum or d > max(w, h):
        return -1, "unresolved_scale", None
    left, top = max(0, int(x-.85*d)), max(0, int(y-.85*d))
    right, bottom = min(w, int(x+.85*d)+1), min(h, int(y+.85*d)+1)
    count = cv2.countNonZero(mask[top:bottom, left:right]) if right > left and bottom > top else 0
    if count <= .05*d*d:
        return 0, "no_local_color_support", None
    nearby = np.flatnonzero(((centers[:, 0]-x)**2+(centers[:, 1]-y)**2 <= (.45*d)**2)
                            & (stats[:, 4] >= .05*d*d))
    if len(nearby) != 1:
        return -1, "partial_or_ambiguous_component", None
    xx, yy, width, height, area = map(int, stats[nearby[0]])
    cx, cy = centers[nearby[0]]
    box = (xx, yy, width, height, area, round(float(cx), 2), round(float(cy), 2))
    if xx == 0 or yy == 0 or xx+width == w or yy+height == h:
        return -1, "component_cut_at_border", box
    if (area < .35*d*d or min(width, height) < max(.60*d, minimum)
            or not (0 <= x < w and 0 <= y < h)):
        return -1, "insufficient_component", box
    return 1, "measured_cap", box


def rib_support(gray, mask, box, state):
    """Conservative evidence of repeated ridge detail, insufficient for a 3-way class label."""
    if state != 1:
        return state, "no_cap" if state == 0 else "uncertain_cap", None
    x, y, w, h, _, _, _ = box
    k = 2 if gray.shape[0] == 448 else 1
    width = 9 if k == 2 else 5
    a = x+w//2-width//2
    roi = gray[y:y+h, a:a+width].astype(np.int16)
    valid = mask[y:y+h, a:a+width] != 0
    above = roi[k:-k]-roi[:-2*k]
    below = roi[k:-k]-roi[2*k:]
    peaks = (above >= 5) & (below >= 5) & valid[k:-k] & valid[:-2*k] & valid[2*k:]
    # Each supporting column has two distinct interior maxima. The central band
    # suppresses isolated edge responses. Require overlapping peaks across columns.
    eligible = peaks.sum(1) > width//2
    lines = np.flatnonzero(eligible)
    for line in lines:
        for other in lines[lines >= line+2*k]:
            support = int((peaks[line] & peaks[other]).sum())
            if support > width//2:
                return 1, "parallel_ridge_detail_only", support
    return -1, "surface_not_discriminated", int(eligible.sum())


def bowl(mask, stats, centers, geom, minimum):
    """Secondary bowl position. Check the white rim/body component, separate from gripper."""
    x, y, d, depth = geom
    h, w = mask.shape
    if depth <= 0 or x+d < 0 or y+d < 0 or x-d >= w or y-d >= h:
        return 0, "outside_field", None
    distance = np.linalg.norm(centers-[x, y], axis=1)
    idx = np.flatnonzero((distance <= .36*d) & (stats[:, 4] >= .18*d*d)
                         & (stats[:, 2:4].min(1) >= max(.48*d, minimum))
                         & (stats[:, 2:4].max(1) <= 1.5*d))
    if len(idx) == 1:
        a, b, dw, dh, area = map(int, stats[idx[0]])
        if a > 0 and b > 0 and a+dw < w and b+dh < h:
            return 1, "white_bowl_body", (a, b, dw, dh, area, *centers[idx[0]])
    if 0 <= x < w and 0 <= y < h:
        support = mask[max(0, int(y-.55*d)):int(y+.55*d)+1, max(0, int(x-.55*d)):int(x+.55*d)+1]
        if cv2.countNonZero(support) <= .05*d*d:
            return 0, "no_bowl_support", None
    return -1, "partial_or_ambiguous_bowl", None


def inspect(rgb, geometry, displaced=()):
    """No policy identifier, surface label, success or future frame is an input."""
    n = len(rgb)
    check(rgb.shape == (n, n, 3) and n in (256, 448) and rgb.dtype == np.uint8, "RGB format")
    if geometry is None:
        return {cue: (-1, "registration_failed", None) for cue in CUES}
    scaled = geometry.copy()
    scaled[:, :2] = (scaled[:, :2]+.5)*(n/448)-.5
    scaled[:, 2] *= n/448
    minimum = 8 if n == 256 else 14
    capmask = cyan(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    comps = components(capmask)
    result = {}
    for j, key in enumerate(POSITION):
        result[key] = (position(capmask, *comps, scaled[j], minimum) if j not in displaced
                       else (-1, "unverified_displacement", None))
    for j, key in enumerate(POSITION):
        state, reason, box = result[key]
        if state == 1 and any(result[k][2] == box for k in POSITION if k != key):
            result[key] = (-1, "shared_component", box)
    for j, key in enumerate(POSITION):
        state, _, box = result[key]
        result[SURFACE[j]] = rib_support(gray, capmask, box, state)
    layout = conjunction([result[k][0] for k in POSITION])
    result["layout"] = (layout, "all_three_in_one_view" if layout == 1 else "incomplete_layout", None)
    white = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (0, 0, 115), (179, 30, 255))
    result["bowl"] = bowl(white, *components(white), scaled[3], minimum)
    return result


def dual_scale(rgb, projection, displaced=()):
    if rgb is None:
        return {k: (-1, -1, -1, "no_rgb_archive", None, None) for k in CUES}
    raw = inspect(rgb, projection, displaced)
    small = inspect(policy_rgb(rgb), projection, displaced)
    result = {}
    for cue in CUES:
        a, reason, box = raw[cue]
        b, reason_small, box_small = small[cue]
        reason = reason if reason == reason_small else reason+"|"+reason_small
        if a != b:
            reason = "scale_disagreement|"+reason
        result[cue] = (consensus(a, b), a, b, reason, box, box_small)
    return result


def load_clip(out, e):
    if not e["blind_id"]:
        return None
    with np.load(out/"blind"/(e["blind_id"]+".npz"), allow_pickle=False) as z:
        np.testing.assert_array_equal(z["frame"], np.arange(e["start"], e["stop"]))
        return {k: z[k] for k in CAMERAS}


def classify_frame(fk, frame, images, displaced):
    return {view: dual_scale(images.get(view), fk[view][frame] if view in fk else None, displaced)
            for view in CAMERAS}
