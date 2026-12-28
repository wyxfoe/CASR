"""Create a small, portable index for the private UniVTAC videos and model inputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from report_vt_baselines_common import POLICIES, record, require, sha, verify, write_csv


def index(sim: Path, videos: Path):
    audit, sealed = record(videos / "audit.json"), record(sim / "complete.json")
    cases = {f"{i}_{arm}_tactile" for i in range(8800, 8805) for arm in POLICIES}
    require(cases == set(audit["episodes"]) == set(sealed["results"]), "Incomplete scenes")
    paths, packets, trials = {}, [], []
    for case in sorted(cases):
        folder, e = sim / case, audit["episodes"][case]
        r = sealed["results"][case]
        require(e["official_recomputed"] and e["result"] == r == record(folder / "result.json")
                and e["result_sha256"] == sha(folder / "result.json"), f"unsealed {case}")
        verify(folder, r["files"])
        verify(folder, {"controller.npz": e["controller"]["file"]})
        requests = record(folder / "requests.json")
        verify(folder / "requests", requests)
        require(len(requests) == e["inference_receipts"] == r["replans"], f"receipts {case}")
        for t in range(0, r["steps"], 8):
            name = f"{t:04d}.npz"
            with np.load(folder / "requests" / name, allow_pickle=False) as z:
                shape = (1 if r["prefix_start"] == 0 else 2, 2, 3, 256, 256)
                require(z["normalized_touch"].shape == shape and z["block"].shape == (16, 8), name)
                require(np.min(z["features_var"]) > 0, f"missing stream {case}/{name}")
                packets.append(dict(case=case, step=t, observation_frames=shape[0], rng=int(z["rng"]),
                                    left_feature_var_min=float(z["features_var"][:, 2].min()),
                                    right_feature_var_min=float(z["features_var"][:, 3].min()),
                                    compute_ms=float(z["compute_ms"]), rtt_ms=float(z["worker_ms"]),
                                    request_sha256=requests[name], images_sha256=z["images_sha"].tobytes().hex(),
                                    input_sha256=z["normalized_sha"].tobytes().hex()))
        n = e["frames_per_stream"]
        require(n == r["steps"] + 1, "missing end frame")
        trials.append(dict(case=case, frames_per_sensor=n, png_count=4*n, plans=len(requests),
                           **{name.replace(".", "_") + "_sha256": value for name, value in r["files"].items()},
                           controller_npz_sha256=e["controller"]["file"], result_json_sha256=e["result_sha256"],
                           weights_sha256=r["checkpoint"]))
        for stream in ("head", "wrist", "combined"):
            paths[f"{case}/{stream}.mp4"] = n
        pair = str(r["scene"]) + "_comparison.mp4"
        paths[pair] = max(n, paths.get(pair, 0))

    require(set(paths) == set(audit["videos"]), "video set")
    movies = []
    for path, count in sorted(paths.items()):
        v = audit["videos"][path]
        require(v["codec_name"] == "h264" and v["avg_frame_rate"] == "60/1"
                and int(v["nb_frames"]) == v["decoded"] == count and not v["black"]
                and abs(float(v["duration"]) - count/60) < 1e-4
                and sha(videos / path) == v["sha256"], f"bad video {path}")
        movies.append(dict(file=path, **{k: v[k] for k in (
            "codec_name", "width", "height", "decoded", "avg_frame_rate", "duration",
            "pix_fmt", "flat_count", "longest_near_still_s", "sha256")}))
    return {"video_files": movies, "uni_packets": packets, "uni_evidence": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    rows = index(a.sim, a.videos)
    a.out.mkdir(parents=True, exist_ok=False)
    for name, data in rows.items():
        write_csv(a.out / (name + ".csv"), data)
        print(name, len(data))


if __name__ == "__main__":
    main()
