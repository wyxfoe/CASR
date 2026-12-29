"""Recover the fixed Fig. 6 source files, authenticated packets and blind annotations on CPU."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import tarfile
import tempfile
import zipfile

import cv2
import numpy as np

from scripts.adaptive_plan import read, require, sha
from .pixels import Observations, PADS, WINDOW, publish_model_frames, publish_originals
from .records import FROZEN, PUBLISHED, TIMES, VIEWS, Selection, checked, dump
from .regions import annotate


def files(folder):
    require(folder.is_dir() and not folder.is_symlink(), "expected a private directory")
    result = {}
    for path in sorted(folder.rglob("*")):
        require(not path.is_symlink() and (path.is_file() or path.is_dir()), "unexpected file type")
        if path.is_file() and path not in (folder / "READY", folder / "manifest.json"):
            result[path.relative_to(folder).as_posix()] = sha(path)
    return result


def seal(folder, data):
    dump(folder / "manifest.json", dict(data, files=files(folder)))
    with (folder / "READY").open("x") as f:
        f.write(sha(folder / "manifest.json") + "\n")


def sealed(folder):
    marker = folder / "READY"
    require(marker.is_file() and not marker.is_symlink(), "invalid READY marker")
    checked(folder / "manifest.json", marker.read_text().strip())
    data = read(folder / "manifest.json")
    require(files(folder) == data["files"], "changed observation delivery")
    return data


def table(path, data):
    rows = iter(data)
    first = next(rows)
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def pad_check(obs, folder):
    """Independently confirm the archived event using only the available tactile images."""
    ep = obs.episode
    event = ep.contact
    if not set(WINDOW) <= obs.frames["touch"].keys():
        return dict(event, evidence="signed_event_and_force", recomputed_image_pair=False)
    # The scoring code uses the median of frames 0..11. Check that the same recording's
    # 17..28 have identical native fingerprints before computing it from those pixels.
    for view in PADS:
        require(all(ep.frames[t]["sha256"][view] == ep.frames[t+17]["sha256"][view] for t in range(12)),
                "first 12 tactile references differ")
    touch = np.stack([obs.frames["touch"][i] for i in WINDOW])
    rest = np.median(touch[:12], axis=0)
    diff = abs(touch-rest)
    mae = diff.mean(axis=(2, 3))
    count = (diff >= 5).sum(axis=(2, 3))
    on = (mae >= 1) & (count >= 24)
    np.savez_compressed(folder / "touch_event.npz", t=np.asarray(list(WINDOW)), rest=rest,
                        abs_difference=diff, mean_abs_difference=mae, count_ge5=count, active=on)
    side = ("left", "right").index(event["touch_side"])
    i = event["touch_frame"]-WINDOW.start
    require(on[i:i+2, side].all() and not on[i-1, side], "uncorroborated tactile onset")
    return dict(event, evidence="signed_event_force_and_images", recomputed_image_pair=True)


def recover(selection, key, options):
    originals = options.out / "01_originals" / key
    inputs = options.out / "02_inputs" / key
    if inputs.exists():
        data = sealed(inputs)
        require(data["key"] == key and data["receipt_sha256"] == selection.tracks[key]["receipt_sha256"]
                and sealed(originals)["key"] == key
                and data["original_manifest_sha256"] == sha(originals / "manifest.json"), "wrong resume key")
        return
    ep = selection.episode(key)
    obs = Observations(ep).collect(options.paper, options.vault, options.natural, options.sparse)
    with tempfile.TemporaryDirectory(dir=options.out, prefix=".stage-") as temp:
        raw, model = Path(temp) / "originals", Path(temp) / "inputs"
        raw.mkdir()
        model.mkdir()
        publish_originals(obs, raw)
        counts = {view: sum(t in obs.native.get(view, {}) for t in WINDOW) for view in VIEWS}
        seal(raw, dict(ep.meta, full_native_archive=bool(obs.archive), native_window_counts=counts,
                       member_sha256=ep.members, results_portability="absolute file values shortened to file names"))
        packets = [obs.publish_packet(model, t) for t in TIMES]
        publish_model_frames(obs, model)
        event = pad_check(obs, model)
        roi = annotate(obs, model)
        seal(model, dict(ep.meta, contact=event, roi_reason=roi["reason"], source_assets=obs.asset_hashes,
                         original_manifest_sha256=sha(raw / "manifest.json"),
                         self_ready=[r["request_t"] for r in packets if r["self_ready"]],
                         cross_ready=[r["request_t"] for r in packets if r["cross_ready"]]))
        if originals.exists():
            require(sealed(originals) == read(raw / "manifest.json"), "unexpected existing originals")
        else:
            raw.rename(originals)
        model.rename(inputs)


def summarize(paths, out):
    episodes, frames, packets, gaps, refs = [], [], [], [], []
    for k in paths:
        raw, inp = (out / part / k for part in ("01_originals", "02_inputs"))
        original, data = read(raw / "manifest.json"), read(inp / "manifest.json")
        roi = read(inp / "roi.json")
        meta = dict(archive_key=k, scene=data["scene"], train_seed=data["seed"], source_mode=data["mode"])
        episodes.append(dict(meta, **data["contact"], full_native_archive=original["full_native_archive"],
                             self_packets=len(data["self_ready"]), paired_inputs=len(data["cross_ready"]),
                             agent_t027=roi["agent"]["t027"]["target"]["policy_vote"],
                             wrist_t027=roi["wrist"]["t027"]["target"]["policy_vote"],
                             valid_for_comparison=roi["valid_for_comparison"], reason=roi["reason"],
                             roi_sha256=sha(inp / "roi.json"), **original["native_window_counts"]))
        if not original["full_native_archive"]:
            gaps.append(dict(meta, t="", scope="archive", reason="sealed four-stream archive not present",
                             recovery=data["archive"], archive_sha256=data["archive_sha256"]))
        clocks = read(raw / "frames.json")
        for t in WINDOW:
            for name, view in VIEWS.items():
                suffix = f"frames/{view}/t{t:03d}.png"
                frames.append(dict(meta, t=t, time_s=t/20, view=view,
                                   native_pixel_sha256=clocks[t]["sha256"][name],
                                   native_png_sha256=original["files"].get(suffix),
                                   model_png_sha256=data["files"].get(suffix)))
        for t in TIMES:
            r = read(inp / f"t{t:03d}.json")
            packets.append(dict(meta, t=t, self_ready=r["self_ready"], cross_ready=r["cross_ready"],
                                input_source=r["input_source"], touch_source=r["touch_source"],
                                packet_sha256=r["packet_sha256"], **{x+"_sha256": r[x+"_sha256"] for x in
                                ("touch", "noise", "prediction", "gates")},
                                **{"recorded_"+x+"_sha256": h for x, h in r["input_sha256"].items()}))
            for modality, missing in r["missing_indices"].items():
                if missing:
                    gaps.append(dict(meta, t=t, scope=modality, reason="missing " + "|".join(map(str, missing)),
                                     recovery=data["archive"], archive_sha256=data["archive_sha256"]))
            for name in ("target", "distractor"):
                ref, win = roi["agent"]["t027"][name], roi["windows"][f"t{t:03d}"]
                x, y = ref["center_xy"] or (None, None)
                row, col = ref["grid_rc"] or (None, None)
                refs.append(dict(meta, t=t, reference_t=27, role=name, cap=ref["cap"], visible=ref["visible"],
                                 x=x, y=y, row=row, col=col, **win[name], reason=win["reason"],
                                 valid_for_comparison=win["valid_for_comparison"]))
    with tempfile.TemporaryDirectory(dir=out, prefix=".summary-") as temp:
        dest = Path(temp) / "inputs"
        dest.mkdir()
        for name, rows in (("episodes", episodes), ("frames", frames), ("packets", packets),
                           ("missing", gaps), ("reference_cells", refs)):
            if rows:
                table(dest / (name+".csv"), rows)
        seal(dest, dict(reference=FROZEN, published=PUBLISHED, count=len(episodes),
                        full_archives=sum(r["full_native_archive"] for r in episodes),
                        paired_inputs=sum(r["cross_ready"] for r in packets),
                        self_inputs=sum(r["self_ready"] for r in packets),
                        native_png=sum(bool(r["native_png_sha256"]) for r in frames),
                        model_png=sum(bool(r["model_png_sha256"]) for r in frames),
                        annotation_sha256={r["archive_key"]: r["roi_sha256"] for r in episodes}))
        output = out / "06_data/inputs"
        if output.exists():
            require(sealed(output) == read(dest / "manifest.json"), "stale input summary")
        else:
            dest.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("reference", "adaptive", "paper", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    for name in ("vault", "natural", "sparse"):
        parser.add_argument("--"+name, type=Path)
    args = parser.parse_args()
    require(os.getenv("CUDA_VISIBLE_DEVICES") == "", "hide CUDA devices for CPU recovery")
    os.umask(0o077)
    cv2.setNumThreads(1)
    for path in (args.adaptive, args.paper, args.reference, args.natural, args.sparse, args.vault):
        if path:
            require(not args.out.resolve().is_relative_to(path.resolve()), "isolate private outputs")
    for name in ("01_originals", "02_inputs", "06_data"):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    selection = Selection(args.reference, args.adaptive)
    failed = {}
    for key in sorted(selection.tracks, key=lambda k: (k not in ("T_353", "T_285", "T_359"), k != "T_353", k)):
        try:
            recover(selection, key, args)
        except (OSError, EOFError, ValueError, AssertionError, KeyError, IndexError, RuntimeError,
                tarfile.TarError, zipfile.BadZipFile, cv2.error) as exc:
            failed[key] = f"{type(exc).__name__}: {exc}"
            print(key, "blocked", failed[key], flush=True)
        else:
            print(key, "ready", flush=True)
    if failed:
        raise SystemExit("failed keys, resume with the same command after repair: " + ", ".join(failed))
    summarize(selection.tracks, args.out)
    print("observation records and blind labels sealed", flush=True)


if __name__ == "__main__":
    main()
