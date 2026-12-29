"""Assemble a portable drawing bundle from signed source receipts and replay outputs."""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _thread in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread] = "1"
sys.dont_write_bytecode = True

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

if __package__:
    from . import protocol as p
else:
    import protocol as p

ROOT = Path(__file__).resolve().parent
DEPLOYMENT = "5dd196eb02bfe2a350563ba02daa27f597ebdcae"
PACKAGE = "d6f254104c84c627b86c030aa0ef6170233af0b7e0b51f07500778a44f2aeb89"
SENSORS = dict(zip(p.VIEWS, ("agentview", "wristview", "gsmini_left", "gsmini_right"), strict=True))
PROGRAM = ("__init__.py", "protocol.py", "tables.py", "graphics.py", "layers.py", "plates.py",
           "redraw.py", "webbook.py", "config.json", "requirements.txt", "DESIGN.md", "README.md")


def signed(folder, name):
    file = folder / name
    p.require(file.is_file() and p.sha(file) == (folder / "READY").read_text().strip(),
              "Invalid READY in " + folder.name)
    return p.read(file)


def checked(folder, manifest, name):
    f = folder / name
    p.require(f.is_file() and not f.is_symlink() and manifest["files"].get(name) == p.sha(f),
              "Missing or changed " + folder.name + "/" + name)
    return f


def npz(path):
    with np.load(path, allow_pickle=False) as z:
        p.require(len(z.files) == len(set(z.files)), "Duplicate array names")
        return dict(z)


def projection(parent, job, packet):
    """Do not accept a loose array, a mismatched plan, or a preview as a complete key."""
    name = job["job_id"]
    paths = (parent / name, parent / "partial" / name)
    for folder, is_full in zip(paths, (True, False), strict=True):
        if not (folder / "READY").is_file():
            continue
        record = signed(folder, "metadata.json")
        mode = job["replay_mode"]
        npos = 16 if is_full else 4
        p.require(all(str(record.get(k)) == v for k, v in job.items())
                  and record["verified"] is True and record["self_verified"] is True
                  and record["complete"] is is_full and record["n_positions"] == npos
                  and record["revision"] == DEPLOYMENT and record["package_sha256"] == PACKAGE
                  and record["origin"] in ("cache", "forward") and record["response"]["exact"] is True,
                  "Invalid attention identity " + name)
        common = {k: p.fingerprint(packet[k]) for k in ("state", "length", "noise", "rgb") if k in packet}
        p.require(len(common) == 4 and record["common_sha256"] == common,
                  "Common input does not match " + name)
        p.require(record["camera_order"] == list(p.CAMERAS) and record["finger_order"] == ["left", "right"]
                  and record["historical_axes"] == ["camera", "slot", "row", "column"]
                  and record["weight_axes"] == ["velocity_call", "head", "action_position", "token"]
                  and record["velocity_calls"] == 20 and record["gates_positions"] == 16
                  and record["unit"] == "probability", "Replay axes changed " + name)
        if mode == "NF":
            p.require("touch" in packet and record["touch_sha256"] == p.fingerprint(packet["touch"]),
                      "Missing or mismatched tactile input " + name)
        else:
            p.require(record["touch_sha256"] is None, "Unexpected tactile input for V")
        arrays = npz(checked(folder, record, "weights.npz"))
        reduced = p.reduce_weights(arrays, mode, npos)
        if job["role"] == "self":
            for key, idx in (("g_h", 2), ("g_q", 1)):
                if key in reduced:
                    p.require(np.array_equal(reduced[key], packet["gates"][..., idx]),
                              "Gate differs from receipt " + name)
        fields = ("job_id", "archive_key", "request_t", "source_mode", "train_seed", "scene",
                  "replay_mode", "role", "verified", "self_verified", "complete", "n_positions",
                  "common_sha256", "replay_checkpoint_sha256", "origin")
        meta = {k: record[k] for k in fields}
        meta.update(file="03_attention/" + ("" if is_full else "partial/") + name + "/weights.npz",
                    weight_sha256=record["files"]["weights.npz"], manifest_sha256=p.sha(folder / "metadata.json"))
        return meta, reduced
    return None, None


def source_receipts(originals, tr):
    p.require(p.sha(originals / "completed.json") == tr["receipt_sha256"], "Source receipt changed")
    info = p.read(originals / "completed.json")
    p.require(info["revision"] == DEPLOYMENT and info["mode"] == tr["source_mode"]
              and str(info["scene"]) == tr["scene"] and str(info["train_seed"]) == tr["train_seed"]
              and info["checkpoint_sha256"] == tr["source_checkpoint_sha256"]
              and info["sha256"]["trajectory.npz"] == tr["trajectory_sha256"], "Unmatched source")
    for file in ("frames.json", "requests.json", "plans.npz"):
        p.require(info["sha256"][file] == p.sha(originals / file), "Source member changed " + file)
    requests = p.read(originals / "requests.json")
    frames = p.read(originals / "frames.json")
    replies = npz(originals / "plans.npz")
    p.require(len(requests) == len({r["t"] for r in requests}) == len(replies["t"])
              and [r["t"] for r in requests] == replies["t"].tolist(), "Request/plan clocks")
    return frames, {r["t"]: (i, r) for i, r in enumerate(requests)}, replies


def request(folder, manifest, tr, t, clock, replies):
    packet = npz(checked(folder, manifest, f"t{t:03}.npz"))
    idx, rec = clock[t]
    p.require(rec["mode"] == tr["source_mode"] and rec["checkpoint_sha256"] == tr["source_checkpoint_sha256"]
              and rec["t"] == t and rec["length"] == 31 and rec["executed"] == 4
              and rec["history_source_indices"] == p.history(t) and rec["current_indices"] == [t] * 4
              and rec["revision"] == DEPLOYMENT and str(rec["scene"]) == tr["scene"]
              and str(rec["train_seed"]) == tr["train_seed"], "Changed request or clock")
    for key, tag in (("noise", "noise"), ("target", "prediction"), ("gates", "gates")):
        value = packet[key]
        p.require(p.fingerprint(value) == rec[tag + "_sha256"] and value.dtype == np.float32
                  and np.array_equal(value, replies[key][idx]), "Reply differs " + key)
    for key, shape, dtype in (("state", (9,), np.float32), ("length", (), np.int64),
                              ("rgb", (17, 2, 256, 256, 3), np.uint8),
                              ("touch", (32, 2, 28, 16), np.uint8)):
        if key not in packet and key in ("rgb", "touch"):
            continue
        arr = packet[key]
        p.require(arr.dtype == dtype and arr.shape == shape and np.isfinite(arr).all(), "Packet " + key)
        # Every recorder hashes the observation before the V transport drops touch.
        p.require(rec["input_sha256"][key] == p.fingerprint(arr), "Input hash differs " + key)
    p.require(packet["gates"].shape == (20, 16, 3) and packet["length"] == 31, "Gate layout or length")
    for i, enabled in enumerate((False, tr["source_mode"] == "NF", True)):
        g = packet["gates"][:, :, i]
        p.require(np.all((g >= 0) & (g <= 1) if enabled else g == -1), "Gate sentinel or range")
    return packet


def copy_frame(inputs, originals, dest, manifest, frames, packets, tr, view, t):
    """Prefer original pixels. Label any use of archived model-resolution input explicitly."""
    k = tr["archive_key"]
    key = f"frames/{view}/t{t:03}.png"
    native = originals / key
    reduced = inputs / key
    if native.is_file():
        rec = frames[t]
        p.require(rec["t"] == t and str(rec["scene_seed"]) == tr["scene"], "Bad frame clock")
        file = native
        quality = "native"
        shape = (448, 448, 3) if view in p.CAMERAS else (240, 320, 3)
        with Image.open(file) as picture:
            pix = np.asarray(picture)
            p.require(picture.format == "PNG" and pix.dtype == np.uint8 and pix.shape == shape
                      and p.fingerprint(pix) == rec["sha256"][SENSORS[view]], "Native pixels changed")
        source = f"01_originals/{k}/{key}"
    elif reduced.is_file():
        file = checked(inputs, manifest, key)
        quality = "model"
        with Image.open(file) as picture:
            pix = np.asarray(picture)
            p.require(picture.format == "PNG" and pix.dtype == np.uint8, "Input pixel format")
            matches = []
            for tm, packet in packets.items():
                if view in p.CAMERAS and "rgb" in packet:
                    indices = p.history(tm) + [tm]
                    if t in indices:
                        matches.append(packet["rgb"][indices.index(t), p.CAMERAS.index(view)])
                elif view in ("left", "right") and "touch" in packet and tm == t:
                    matches.append(packet["touch"][-1, ("left", "right").index(view)])
            p.require(matches and all(np.array_equal(pix, a) for a in matches), "Input pixels changed")
        source = f"02_inputs/{k}/{key}"
    else:
        return None
    out = dest / k / key
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(file, out)
    return dict(quality=quality, source=source, path=f"{k}/{key}", sha256=p.sha(out),
                width=pix.shape[1], height=pix.shape[0])


def extract(reference, originals, inputs, attention, data):
    tracks, jobs = p.references(reference)
    meta = {"version": 1, "tracks": tracks, "images": {}, "requests": {}, "roi": {}}
    candidates = list(p.TIMES) + [25, 27, 29, 31, 41, 43, 45, 47]
    for tr in tracks:
        k = tr["archive_key"]
        folder = inputs / k
        (data / k).mkdir(parents=True)
        manifest = signed(folder, "manifest.json")
        frames, clock, replies = source_receipts(originals / k, tr)
        roi_path = folder / "roi.json"
        if roi_path.is_file():
            roi = p.read(checked(folder, manifest, "roi.json"))
            p.require(roi["archive_key"] == k and roi["reference_t"] == 27, "Unmatched annotation")
            for camera in p.CAMERAS:
                for frame in roi[camera].values():
                    for obj in frame.values():
                        obj.pop("mask", None)  # Masks stay in the full source archive.
            meta["roi"][k] = roi
        else:
            meta["roi"][k] = {}
        packets = {}
        meta["requests"][k] = {}
        for t in p.TIMES:
            packet = request(folder, manifest, tr, t, clock, replies)
            packets[t] = packet
            blocks = {}
            arrays = {"gates": packet["gates"], "state": packet["state"]}
            if "rgb" in packet:
                arrays["current_rgb"] = packet["rgb"][-1]
            for mode in p.MODES:
                block, values = projection(attention, jobs[k, t, mode], packet)
                if block:
                    blocks[mode] = block
                    arrays.update({mode + "_" + name: a for name, a in values.items()})
            status = p.pair_status(blocks.get("V"), blocks.get("NF"))
            file = f"{k}/t{t:03}.npz"
            np.savez_compressed(data / file, **arrays)
            meta["requests"][k][str(t)] = dict(blocks=blocks, status=status, file=file,
                                              packet_sha256=manifest["files"][f"t{t:03}.npz"])
        meta["images"][k] = {}
        for view in p.VIEWS:
            for t in candidates if view in p.CAMERAS else p.TIMES:
                item = copy_frame(folder, originals / k, data, manifest, frames, packets, tr, view, t)
                if item:
                    meta["images"][k][f"{view}_{t}"] = item
    meta["files"] = {f.relative_to(data).as_posix(): p.sha(f) for f in sorted(data.rglob("*")) if f.is_file()}
    p.save(data / "index.json", meta)
    (data / "READY").write_text(p.sha(data / "index.json") + "\n")
    return meta


def install_fonts(dest, font_dir=None, license_path=None):
    dest.mkdir()
    if font_dir is None:
        match = subprocess.check_output(["fc-match", "Lato:style=Regular", "-f", "%{file}"], text=True)
        font_dir = Path(match).parent
    for style in ("Regular", "Bold"):
        name = f"Lato-{style}.ttf"
        shutil.copyfile(font_dir / name, dest / name)
    license_path = license_path or Path("/usr/share/doc/fonts-lato/copyright")
    text = license_path.read_text(encoding="utf-8").split("Files: debian/")[0]
    p.require("OFL" in text and "PERMISSION" in text, "Expected the Lato license")
    (dest / "OFL.txt").write_text("\n".join(line.rstrip() for line in text.splitlines()).strip() + "\n",
                                  encoding="utf-8")


def build(args):
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    out = root / "07_rebuild"
    p.require(not out.exists(), "Choose a new package root for assembly")
    with tempfile.TemporaryDirectory(dir=root, prefix=".drawing-") as tmp:
        work = Path(tmp)
        for name in PROGRAM:
            shutil.copyfile(ROOT / name, work / name)
        install_fonts(work / "fonts", args.font_dir, args.font_license)
        extract(args.reference or root / "00_index" / "reference", args.originals or root / "01_originals",
                args.inputs or root / "02_inputs", args.attention or root / "03_attention", work / "data")
        work.rename(out)
    if not args.prepare_only:
        subprocess.run([sys.executable, "-B", str(out / "redraw.py"), "--output", str(root)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for name in ("reference", "originals", "inputs", "attention", "font-dir", "font-license"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
