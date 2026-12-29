"""CPU extraction from sealed Adaptive archives. Never calls a model or simulator."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import cv2
import numpy as np

from scripts.adaptive_plan import read, require, sha
from scripts.paper_nf.E.evidence import INPUTS, OUTPUTS, fingerprint, verify
from .schedule import inputs, options, packets, publish, selected, selection

CAMERAS = ("agentview", "wristview")
PADS = ("gsmini_left", "gsmini_right")
RAW = {f"raw/{k}.rgb": (448, 448, 3) if k in CAMERAS else (240, 320, 3) for k in CAMERAS + PADS}
LIGHT = {"completed.json", "frames.json", "requests.json", "trajectory.npz", "plans.npz", "results.json"}


def _read_member(stream, name, size, frames, needed, pixels):
    """Hash the complete original stream. Keep only selected frames in RAM."""
    digest = sha256()
    if name in RAW:
        shape = RAW[name]
        nbytes = int(np.prod(shape))
        require(size == frames * nbytes, "wrong raw byte count " + name)
        images = pixels[Path(name).stem] = {}
        for i in range(frames):
            data = stream.read(nbytes)
            require(len(data) == nbytes, "short frame " + name)
            digest.update(data)
            if i in needed:
                images[i] = np.frombuffer(data, dtype=np.uint8).reshape(shape)
    else:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _archive(path, folder, meta, needed):
    """Stream zstd without unpacking any raw camera files onto disk."""
    require(not path.is_symlink() and sha(path) == meta["archive_sha256"], "wrong archive")
    hashes, pixels = {}, {}
    with subprocess.Popen(["zstd", "-qdc", "--", str(path)], stdout=subprocess.PIPE) as proc:
        with tarfile.open(mode="r|", fileobj=proc.stdout, bufsize=1 << 20) as tar:
            for member in tar:
                if member.isdir():
                    continue
                name = member.name.removeprefix("./")
                require(member.isfile() and name not in hashes and ".." not in Path(name).parts
                        and not Path(name).is_absolute(), "invalid archive member")
                with tar.extractfile(member) as f:
                    if name in LIGHT:
                        data = f.read()
                        (folder / name).write_bytes(data)
                        hashes[name] = sha256(data).hexdigest()
                    else:
                        hashes[name] = _read_member(f, name, member.size, meta["steps"] + 1, needed, pixels)
        while proc.stdout.read(1 << 20):
            pass
    require(proc.returncode == 0, "incomplete zstd archive")
    return hashes, pixels


def _unpacked(folder, meta, needed):
    hashes, pixels = {}, {}
    require((folder.parent / "READY").is_file(), "unsealed rawscene")
    for path in folder.rglob("*"):
        require(not path.is_symlink(), "linked member")
        if path.is_file():
            name = path.relative_to(folder).as_posix()
            with path.open("rb") as f:
                hashes[name] = _read_member(f, name, path.stat().st_size, meta["steps"] + 1, needed, pixels)
    return hashes, pixels


def _observation(index, images, joints, scene, i):
    raw = {name: images[name][i] for name in CAMERAS + PADS}
    row = index[i]
    require(row["t"] == i and row["scene_seed"] == scene and
            row["sha256"] == {k: fingerprint(x) for k, x in raw.items()}, "frame identity")
    # Same uint8 operations as tacmind_rollout.preprocess, without a torch dependency.
    rgb = np.stack([cv2.resize(raw[k], (256, 256), interpolation=cv2.INTER_AREA) for k in CAMERAS])
    pads = np.stack([cv2.resize(cv2.cvtColor(raw[k], cv2.COLOR_RGB2GRAY),
                                (16, 28), interpolation=cv2.INTER_AREA) for k in PADS])
    return joints[i].astype(np.float32, copy=True), rgb, pads


def _decode(packed, mode, hashes):
    import adaptive_client as wire

    # The recorder hashes all four fields. V never sends or reads touch.
    verify(packed, INPUTS, hashes)
    header, arrays, _ = wire.encode_packet(packed, mode, set())
    packet, _ = wire.decode_packet(header, arrays, mode, {})
    spec = inputs(mode)
    require(set(packet) == set(spec), "wrong transmitted modalities")
    verify(packet, spec, {k: hashes[k] for k in spec})
    return packet


def _prepare(folder, hashes, pixels, meta, rows, dest):
    import adaptive_client as wire
    import adaptive_sensors as sensors
    from adaptive_tac_archive import check_plans, official

    require(hashes.pop("completed.json") == meta["receipt_sha256"], "changed receipt")
    c = read(folder / "completed.json")
    require(c["sha256"] == hashes and hashes["trajectory.npz"] == meta["trajectory_sha256"]
            and all(c[k] == meta[k] for k in ("mode", "task", "seed", "scene", "revision",
                                              "steps", "checkpoint_sha256"))
            and c["group"] == meta["queue"] and c["dispatched"]["run_id"] == meta["run"]
            and c["dispatched"]["config_hash"] == meta["config_hash"]
            and c["consumed"] and c["archive_complete"] and c["official_valid"] and not c["gaps"]
            and c["gate_order"] == ["gf", "gq", "gh"], "changed source or terminal")
    for module in (wire, sensors):
        require(sha(module.__file__) == c["code_sha256"][module.__name__],
                "use the original " + module.__name__ + " via --deployment-root")
    result = official(read(folder / "results.json"), c)
    require(result["steps"] == c["steps"] and result["success"] is c["success"], "terminal mismatch")
    index = read(folder / "frames.json")
    require(len(index) == c["frames"] == c["steps"] + 1, "wrong frame count")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as z:
        records = check_plans(folder, c, z, c["steps"])
        joints = z["joints"]
    with np.load(folder / "plans.npz", allow_pickle=False) as z:
        plans = {k: z[k] for k in OUTPUTS}
    requests = []
    payload = dict(meta, kind="natural_packets", requests=requests,
                   reused_ticks=[int(r["t"]) for r in rows if r["source"] == "reuse_example"])
    with publish(dest, payload) as work:
        for row in selected(rows):
            t = int(row["t"])
            r = records[t]
            require(r["executed"] == int(row["executed"]) and r["history_source_indices"]
                    == list(map(int, row["history_source_indices"].split("|"))), "wrong request")
            hist = [_observation(index, pixels, joints, c["scene"], i) for i in range(max(0, t-31), t+1)]
            packet = _decode(sensors.pack_history(hist), c["mode"], r["input_sha256"])
            reply = {k: v[t // 4] for k, v in plans.items()}
            outputs = dict(noise=r["noise_sha256"], gates=r["gates_sha256"], target=r["prediction_sha256"])
            verify(reply, OUTPUTS, outputs)
            np.savez_compressed(work / f"t{t:03d}.npz", **packet, **reply)
            requests.append(dict(t=t, events=row["events"], executed=r["executed"],
                                 history=r["history_source_indices"], touch=r["touch_indices"],
                                 inputs={k: r["input_sha256"][k] for k in packet}, outputs=outputs))


def prepare(args, meta, rows):
    dest = args.out / meta["key"]
    if dest.exists():
        for _ in packets(dest, meta, rows):
            pass
        return "verified"
    needed = {i for row in selected(rows) for i in range(max(0, int(row["t"])-31), int(row["t"])+1)}
    if args.raw_root:
        folder = args.raw_root / f"{meta['mode']}_s{meta['seed']}" / str(meta["scene"]) / "rawscene"
        hashes, images = _unpacked(folder, meta, needed)
        _prepare(folder, hashes, images, meta, rows, dest)
    else:
        path = args.archive_root / rows[0]["archive"]
        with tempfile.TemporaryDirectory(dir=args.out, prefix=".read-") as tmp:
            folder = Path(tmp)
            hashes, images = _archive(path, folder, meta, needed)
            _prepare(folder, hashes, images, meta, rows, dest)
    return "prepared"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--archive-root", type=Path, help="parent of evidence/recog07/")
    src.add_argument("--raw-root", type=Path, help="parent of NF_s1/9106/rawscene etc.")
    parser.add_argument("--deployment-root", type=Path, help="frozen source directory containing scripts/")
    args = parser.parse_args()
    if args.deployment_root:
        sys.path[:0] = [str(args.deployment_root / "scripts"), str(args.deployment_root)]
    cv2.setNumThreads(1)
    groups = selection(args)
    require(not args.out.resolve().is_relative_to((args.raw_root or args.archive_root).resolve()),
            "use an output outside the original data root")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    for meta, rows in groups:
        status = prepare(args, meta, rows)
        print(status, meta["key"], meta["mode"], len(selected(rows)), flush=True)
    print("episodes", len(groups), "new requests", sum(len(selected(r)) for _, r in groups), flush=True)


if __name__ == "__main__":
    main()
