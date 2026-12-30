"""Distinguish physical agreement, nominal scene IDs, rendering devices and first pixels."""
from __future__ import annotations

from itertools import combinations
import json

import numpy as np

from .physical import MODALITIES, array_hash
from .records import POSE, digest, indexed, read, require


def load_resets(path, modes, rows):
    """Read either private poses or de-identified pairwise coordinate differences."""
    if not path:
        return {}
    values = indexed(read(path), modes)
    for k, r in values.items():
        require(r["receipt_sha256"] == rows[k]["receipt_sha256"], f"Wrong reset record {k}")
        require(all(digest(r[f+"_sha256"]) for f in (*MODALITIES, "layout")), "Missing first frame or layout")
        if "pair_offsets" in r:
            r["pair_offsets"] = json.loads(r["pair_offsets"])
            require(set(r["pair_offsets"]) == set(modes), "Missing reset differences")
            for other, diff in r["pair_offsets"].items():
                a = np.asarray(diff, dtype=float)
                require(a.shape == (len(DIFFERENCES),) and np.isfinite(a).all() and np.all(a >= 0),
                        f"Invalid numeric reset differences for {k}")
                same = all(rows[k][f] == rows[other, k[1], k[2]][f] for f in POSE)
                require(same == bool(not a.any()), f"Inconsistent pose digest for {k}")
            continue
        for name in POSE:
            base = name.removesuffix("_sha256")
            a = np.asarray(json.loads(r[base]), dtype="<f8")
            shape = (9,) if base.endswith("joints") else (3, 7) if base.endswith("objects") else (1, 7)
            require(a.shape == shape and np.isfinite(a).all() and array_hash(a) == rows[k][name],
                    f"Wrong pose {k}/{base}")
            r[base] = a
    return values


def public_reset_inputs(private, modes):
    """Publish only componentwise maximum differences and first-frame hashes."""
    for (_, seed, scene), r in private.items():
        offsets = {m: list(deviations(r, private[m, seed, scene])) for m in modes}
        header = ("mode", "scene", "seed", "receipt_sha256", "first_counter", "layout_sha256")
        yield dict(**{key: r[key] for key in (*header, *(m+"_sha256" for m in MODALITIES))},
                   pair_offsets=json.dumps(offsets, sort_keys=True, separators=(",", ":")))


def agreement(rows, key):
    return int(len({r[key] for r in rows}) == 1)


def deviations(left, right):
    """Maximum absolute component difference, with quaternion signs aligned."""
    if "pair_offsets" in left:
        offsets = left["pair_offsets"][right["mode"]]
        require(offsets == right["pair_offsets"][left["mode"]], "Asymmetric reset differences")
        yield from offsets
        return
    for state in ("reset", "initial"):
        k = state + "_joints"
        diff = abs(left[k] - right[k]) * 1000
        yield float(diff[:7].max())
        yield float(diff[7:].max())
        for field in ("objects", "destination"):
            a = left[state+"_"+field]
            b = right[state+"_"+field]
            yield float(1000 * abs(a[:, :3] - b[:, :3]).max())
            opposite = (a[:, 3:]*b[:, 3:]).sum(axis=1) < 0
            aligned = np.where(opposite[:, None], -b[:, 3:], b[:, 3:])
            yield float(abs(a[:, 3:] - aligned).max())


DIFFERENCES = tuple(when + "_" + field for when in ("reset", "initial") for field in
                    ("arm_mrad", "finger_mm", "object_mm", "object_quat", "bowl_mm", "bowl_quat"))
CHECKS = ("nominal_equal", "counter_equal", *(s+"_equal" for s in MODALITIES))


def compare_reset(rows, poses):
    devices = [r["renderer"] for r in rows]
    same = all(agreement(rows, field) for field in POSE)
    result = dict(renderers="|".join(devices),
                  cross_device=None if "unknown" in devices else int(len(set(devices)) > 1),
                  strict=int(same), noise_equal=agreement(rows, "first_noise_sha256"),
                  first_rgb_packet_equal=agreement(rows, "first_rgb_sha256"))
    if not poses:
        return dict(**result, **dict.fromkeys((*CHECKS, *DIFFERENCES)))
    fields = ("layout_sha256", "first_counter", *(s+"_sha256" for s in MODALITIES))
    detail = {key: agreement(poses, field) for key, field in zip(CHECKS, fields)}
    worst = np.max([tuple(deviations(a, b)) for a, b in combinations(poses, 2)], axis=0)
    require(bool(same) == bool(not worst.any()), "Pose hash disagrees with numeric comparison")
    require(detail["nominal_equal"] and detail["counter_equal"], "Unmatched nominal scene or reset counter")
    return dict(**result, **detail, **dict(zip(DIFFERENCES, map(float, worst))))


def summary(records):
    first = records[0]
    n = len(records)
    result = dict(contrast=first["contrast"], arms=first["arms"], n=n,
                  device_combinations=";".join(sorted({r["renderers"] for r in records})))
    for key in ("cross_device", "strict", "noise_equal", "first_rgb_packet_equal", *CHECKS):
        valid = [r[key] for r in records if r[key] is not None]
        result[key] = sum(valid) if len(valid) == n else None
    for key in DIFFERENCES:
        result["max_" + key] = max((r[key] for r in records if r[key] is not None), default=None)
    return result
