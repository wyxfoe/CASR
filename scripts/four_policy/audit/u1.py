"""Check each archived U1 VT request against its original PNGs and normalization records."""

import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .common import (MODES, NA, NF, ROOT, U, VT, digest, dp_noise, expect, index, read, require,
                     save_json, write)
from .native import array_sha
from .packets import PNG, checked, load
from .review import snapshot
from .source import prior_path, relative

VIEWS = ("front", "wrist", "left", "right")


def images(archive, t):
    import cv2
    views = []
    for i, name in enumerate(PNG):
        raw = archive.read(f"{t:04d}/{name}.png")
        require(raw.startswith(b"\x89PNG\r\n\x1a\n"), "lossless observation expected")
        image = cv2.imdecode(np.frombuffer(raw, dtype="u1"), cv2.IMREAD_UNCHANGED)
        shape = (270, 480, 3) if i < 2 else (240, 320, 3)
        require(image is not None and image.shape == shape and image.dtype == np.uint8, "U1 stream dimensions")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        views.append(cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA))
    return np.stack(views)


def normalize(values, stats):
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    require(np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all(), "invalid U1 statistics")
    return (values.astype(np.float32)-mean)/(std+np.float32(1e-8))


def encoder(packet, state, rgb, stats):
    require(np.array_equal(packet["raw"], state) and np.array_equal(packet["images"], rgb),
            "wrong state or VT frame")
    scaled = state.copy()
    scaled[:, 7] /= .04
    expected = normalize(scaled, stats["observation.state"])
    require(np.allclose(expected, packet["normalized_state"], atol=1e-6, rtol=1e-6),
            "state normalization or first finger units")
    lut = packet["lut"]
    require(lut.shape == (len(rgb), 4, 3, 256) and lut.dtype == np.float32, "encoder table shape")
    pixels = np.moveaxis(rgb, -1, 2)
    # Index the archived response by the exact observed uint8 levels in each channel.
    observed = np.empty_like(pixels, dtype=np.float32)
    for j, view, channel in np.ndindex(pixels.shape[:3]):
        observed[j, view, channel] = lut[j, view, channel][pixels[j, view, channel]]
    require(array_sha(observed) == packet["normalized_sha"].tobytes().hex()
            and np.array_equal(observed[:, 2:], packet["normalized_touch"]), "archived encoder input hash")
    for i, view in enumerate(VIEWS):
        predicted = normalize(pixels[:, i].astype(np.float32)/255, stats["observation.images."+view])
        require(np.allclose(predicted, observed[:, i], atol=1e-6, rtol=1e-6), f"U1 normalization {view}")
    return array_sha(observed)


def requests(path, k, row, stats):
    _, method, _, scene = k
    dp = method == "diffusion"
    report = load(path/"result.json", row["native_sha256"])
    expect(report, checkpoint=row["checkpoint_sha256"], scene=scene, train_seed=k[2], policy=method+"_tactile")
    require(report["files"]["trajectory.npz"] == row["trajectory_sha256"], "trajectory replaced")
    checked(path/"trajectory.npz", row["trajectory_sha256"])
    checked(path/"rgb.zip", report["files"]["rgb.zip"])
    packets = load(path/"requests.json", report["files"]["requests.json"])
    ticks = list(range(0, report["steps"], 8))
    require(len(ticks) == len(packets) == int(row["requests_checked"]), "request coverage")
    with ZipFile(path/"rgb.zip") as archive, np.load(path/"trajectory.npz", allow_pickle=False) as data:
        for i, t in enumerate(ticks):
            ix = [max(t-1, 0), t] if dp else [t]
            sensors = np.stack([images(archive, j) for j in ix])
            file = f"{t:04d}.npz"
            packet = path/"requests"/file
            checked(packet, packets[file])
            with np.load(packet, allow_pickle=False) as p:
                require(p["key"].tolist() == [int(dp), scene, t]
                        and p["weight"].tobytes().hex() == row["checkpoint_sha256"]
                        and int(p["rng"]) == dp_noise(U, scene, t), "request identity or draw")
                encoded = encoder(p, data["q"][ix, :8], sensors, stats)
                durations = [float(p[f]) for f in ("compute_ms", "worker_ms")]
                require(0 < durations[0] <= durations[1] < float("inf")
                        and durations == [data[f][i] for f in ("compute_ms", "worker_ms")],
                        "invalid worker clock")
                response = p["block"]
                response[:, 7] *= .04
                used = min(report["steps"]-t, 8)
                require(np.array_equal(response, data["predicted"][i])
                        and np.array_equal(response[int(dp):int(dp)+used], data["target"][t:t+used]),
                        "wrong U1 applied block")
                yield dict(task=U, method=row["method"], train_seed=k[2], scene_id=scene, queue="U1",
                           book=row["book"], t=t, rgb_indices="|".join(map(str, ix)),
                           touch_indices="|".join(map(str, ix)), executed=used, prefix_start=int(dp),
                           noise_seed=int(p["rng"]) if dp else NA, request_sha256=packets[file],
                           normalized_input_sha256=encoded, checkpoint_sha256=row["checkpoint_sha256"],
                           normalization_checked=1, clock_checked=1, issued_commands_checked=1)


def extract(runs, run, archive, root):
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    _, checks, _ = snapshot(archive)
    s0 = index((r for r in read(root/NF/"external/checkpoint_manifest.csv")
                if r["cohort"] == "VT" and r["task"] in (U, "univtac_grasp_classify")),
               lambda r: MODES[r["method"]])
    results = []
    for k in sorted(checks):
        task, method, seed, _ = k
        if task != U or method not in {"act", "diffusion"}:
            continue
        row = checks[k]
        require(row["terminal_recomputed"] == "1", "unverified U1 receipt")
        if seed:
            path = run/"rollout"/relative(k)
            folder = run/"train"/relative(k).parent
            stamp = row["manifest_sha256"]
        else:
            path = prior_path(runs, k)
            folder = runs/VT/"uni/models"/U/f"{method}_s0"
            stamp = s0[method]["manifest_sha256"]
        meta = load(folder/"manifest.json", stamp)
        expect(meta, seed=seed, task=U, policy=method)
        stats = meta["config"]["stats"]
        if seed:
            receipt = load(path/"completed.json", row["receipt_sha256"])
            worker = load(path/"worker.json", receipt["sha256"]["worker.json"])
            expect(worker, stats=stats, checkpoint_sha256=row["checkpoint_sha256"])
        results.extend(requests(path, k, row, stats))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--results", type=Path, default=ROOT)
    args = p.parse_args()
    require(not args.out.exists(), "choose a fresh output directory")
    rows = extract(args.runs, args.run, args.archive, args.results)
    args.out.mkdir(parents=True)
    write(args.out/"u1_requests.csv", rows)
    summary = dict(episodes=len({r["book"] for r in rows}), verified_requests=len(rows),
                   commands=sum(r["executed"] for r in rows), requests_by_model=dict(Counter(
                       f'{r["method"]}_s{r["train_seed"]}' for r in rows)),
                   sha256=digest(args.out/"u1_requests.csv"))
    save_json(args.out/"u1_requests.json", summary)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
