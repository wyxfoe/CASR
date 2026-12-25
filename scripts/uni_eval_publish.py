"""Collect hash-checked small tables and figures, and index the H.264 files without copying them."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from campaign_shared import HISTORY
from fm_boundary_audit import save_json, table
from fm_vision_probe import read
from tacmind_rollout import checksum, require
from uni_eval_compare import records
from univtac_data import MODES, SEEDS

TABLES = {"analysis": ("episodes", "jobs", "ninth", "pairs", "routes", "summary", "validation"),
          "ranges": ("episodes", "requests", "training"), "gates": ("gates", "events_8801"),
          "figures": ("grip_8800",)}
FIGURES = ("scene_8801", "hybrid_contact", "range_alarms", "query_geometry", "parallel_turn")


def video(root, path, v, policy, scene, frames, fps):
    require(checksum(root/path) == v["sha256"] and v["codec_name"] == "h264" and v["pix_fmt"] == "yuv420p"
            and v["avg_frame_rate"] == f"{fps}/1" and int(v["nb_frames"]) == v["decoded"] == frames
            and not v["black"] and not v["flat_count"], "video or clock mismatch " + str(path))
    return dict(policy=policy, scene=scene, fps=fps, frames=frames, path=str(path),
                **{k: v[k] for k in ("width", "height", "codec_name", "pix_fmt", "duration", "sha256")})


def collect(root, out):
    checksums, media, manifests = {}, [], {}
    for key, name in (("analysis", "compare"), ("history", "history"), ("sync", "sync"),
                      ("gates", "gates"), ("ranges", "ranges"), ("figures", "plot")):
        folder = root / key
        manifest = read(folder / "manifest.json")
        require(checksum(Path(__file__).with_name("uni_eval_"+name+".py")) == manifest["script"],
                "different analysis revision " + key)
        for f, sha in manifest.get("files", {}).items():
            require(checksum(folder/f) == sha, "modified analysis " + f)
        checksums[key] = checksum(folder / "manifest.json")
        manifests[key] = manifest
    require(manifests["analysis"]["history"] == checksums["history"], "different historical data")
    rows = records(root / "analysis/episodes.csv")
    episodes = {(r["policy"], r["scene"]): r for r in rows if r["schema"] == "S1"}
    require(len(rows) == 45 and len(episodes) == 20, "episode count")
    for mode in HISTORY:
        folder = Path(mode) / "verified"
        receipt = read(root / folder / "manifest.json")
        job, = [v for v in manifests["analysis"]["jobs"] if v["job_id"] == "a_"+mode]
        require(checksum(root/folder/"manifest.json") == job["verified"]
                and all(checksum(Path(__file__).with_name(k)) == v for k, v in receipt["scripts"].items())
                and all(checksum(root/folder/k) == v for k, v in receipt["files"].items()),
                "different verified data or verifier")
        checksums[str(folder)] = job["verified"]
        for v in receipt["videos"]:
            s = v["scene"]
            ep = episodes[mode, s]
            require(v["job"] == receipt["job"] and v["result"] == ep["result_sha256"], "wrong video")
            media.append(video(root, folder / v["path"], v["video"], mode, s, ep["steps"]+1, 60))
    for s in SEEDS:
        v = read(root / "sync" / f"s1_{s}.json")
        require(v["scene"] == s and list(v["sources"]) == list(MODES)
                and all(v["sources"][m]["result"] == episodes[m, s]["result_sha256"] for m in MODES),
                "wrong four-policy sources")
        n = max(episodes[m, s]["steps"] for m in MODES)+1
        for fps in ((60, 15) if s == 8801 else (60,)):
            f = f's1_{s}{"_quarter" if fps == 15 else ""}.mp4'
            require(manifests["sync"]["videos"][f] == v["videos"][f], "different sync receipt")
            media.append(video(root, Path("sync")/f, v["videos"][f], "four_S1", s, n, fps))
    require(len(media) == len({(v["policy"], v["scene"], v["fps"]) for v in media}) == 21,
            "media coverage")
    out.mkdir(parents=True, exist_ok=False)
    for sub in ("data", "figures"):
        (out/sub).mkdir()
    table(out / "data/media.csv", media)
    for key, names in TABLES.items():
        for name in names:
            dst = ("range_"+name if key == "ranges" else name)+".csv"
            require(name+".csv" in manifests[key]["files"], "unsealed table")
            shutil.copyfile(root / key / (name+".csv"), out / "data" / dst)
    for name in FIGURES:
        require(name+".png" in manifests["figures"]["files"], "unsealed plot")
        shutil.copyfile(root / "figures" / (name+".png"), out / "figures" / (name+".png"))
    save_json(out / "index.json", dict(script=checksum(__file__), source_manifests=checksums,
              files={str(p.relative_to(out)): checksum(p) for p in sorted(out.rglob("*")) if p.is_file()}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    collect(**vars(p.parse_args()))
