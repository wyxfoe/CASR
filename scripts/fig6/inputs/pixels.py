"""Recover real pixels by identity, including overlapping windows from the same recording."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import tarfile

import cv2
import numpy as np

from scripts.adaptive_plan import read, require, sha
from scripts.paper_nf.E.evidence import INPUTS, OUTPUTS, fingerprint, verified, verify
from .records import RAW, SHAPES, TIMES, VIEWS, checked, dump, matches, unique

CAMERAS = ("agentview", "wristview")
PADS = ("gsmini_left", "gsmini_right")
WINDOW = range(17, 57)


def image(path, x):
    """Save an exact RGB or monochrome PNG and check the decoded bytes."""
    require(x.dtype == np.uint8 and x.ndim in (2, 3), "expected raw bytes")
    pixels = cv2.cvtColor(x, cv2.COLOR_RGB2BGR) if x.ndim == 3 else x
    path.parent.mkdir(exist_ok=True, parents=True)
    ok, payload = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    require(ok and np.array_equal(pixels, cv2.imdecode(payload, cv2.IMREAD_UNCHANGED)), "PNG identity")
    with path.open("xb") as f:
        f.write(payload)


def read_archive(path, episode):
    """No general tar extraction. Read every member and verify every native frame."""
    checked(path, episode.meta["archive_sha256"])
    require(path.stat().st_size == episode.meta["archive_bytes"], "archive byte count")
    pixels, digests, size = {}, {}, 0
    with subprocess.Popen(["zstd", "-qdc", "--", str(path)], stdout=subprocess.PIPE) as decoder:
        with tarfile.open(fileobj=decoder.stdout, mode="r|", bufsize=1 << 20) as tar:
            for member in tar:
                if member.isdir():
                    continue
                name = member.name.removeprefix("./")
                require(member.isfile() and name in episode.members and name not in digests,
                        "invalid or duplicate archive member")
                size += member.size
                digest = sha256()
                with tar.extractfile(member) as stream:
                    if name in RAW:
                        view = RAW[name]
                        shape = SHAPES[view]
                        step = int(np.prod(shape))
                        require(member.size == step*len(episode.frames), "raw stream size")
                        series = pixels[view] = {}
                        for row in episode.frames:
                            data = stream.read(step)
                            digest.update(data)
                            require(len(data) == step and sha256(data).hexdigest() == row["sha256"][view],
                                    "native pixels differ from frame receipt")
                            if row["t"] in WINDOW or row["t"] == 0:
                                series[row["t"]] = np.frombuffer(data, dtype=np.uint8).reshape(shape)
                    else:
                        for block in iter(lambda: stream.read(1 << 20), b""):
                            digest.update(block)
                digests[name] = digest.hexdigest()
        while decoder.stdout.read(1 << 20):
            pass
    require(decoder.returncode == 0 and digests == episode.members
            and size == episode.meta["source_bytes"], "invalid compressed stream or member set")
    return pixels


def read_sparse(path, episode):
    """Sparse observations remain native only when the corresponding frame hashes match."""
    record = unique(read(path.parent / "manifest.json"), lambda row: row["key"])[episode.key]
    matches(record, key=episode.key, source=episode.meta["archive_sha256"])
    checked(path, record["sha256"])
    result = {}
    with np.load(path, allow_pickle=False) as z:
        indices = z["indices"]
        require(indices.dtype == np.int64 and indices.shape == (record["frames"],)
                and np.all(np.diff(indices) > 0) and 0 <= indices[0] <= indices[-1] < len(episode.frames),
                "bad sparse indices")
        for name in CAMERAS:
            data = z[name]
            require(data.dtype == np.uint8 and data.shape == (len(indices), *SHAPES[name]), "bad sparse RGB")
            result[name] = {}
            for i, rgb in zip(indices.tolist(), data, strict=True):
                if i == 0 or i in WINDOW:
                    require(fingerprint(rgb) == episode.frames[i]["sha256"][name], "sparse frame hash")
                    result[name][i] = rgb.copy()
    return result


def reply_hashes(record):
    return dict(noise=record["noise_sha256"], target=record["prediction_sha256"], gates=record["gates_sha256"])


def wire_hashes(record):
    return {k: v for k, v in record["input_sha256"].items() if k != "touch" or record["mode"] == "NF"}


def decode(packed, mode):
    """Replay *only* the native array codec. V never receives tactile data."""
    import adaptive_client as wire

    require(mode in ("V", "NF") and ("touch" in packed or mode == "V"), "missing tactile evidence")
    header, arrays, _ = wire.encode_packet(packed, mode, set())
    packet, _ = wire.decode_packet(header, arrays, mode, {})
    expected = set(INPUTS) if mode == "NF" else set(INPUTS) - {"touch"}
    require(set(packet) == expected and all(np.array_equal(packet[k], packed[k]) for k in expected),
            "native wire codec changed the packet")
    return packet


def checked_cache(folder, episode, historical=False):
    if historical:
        meta = verified(folder, "NF packets")
    else:
        checked(folder / "manifest.json", (folder / "READY").read_text().strip())
        meta = read(folder / "manifest.json")
        matches(meta, kind="natural_packets", trajectory_sha256=episode.meta["trajectory_sha256"])
    fields = ("key", "mode", "task", "seed", "scene", "revision", "run", "receipt_sha256",
              "checkpoint_sha256", "archive_sha256", "deploy_sha256", "train_receipt_sha256",
              "cache_sha256", "config_hash", "steps")
    matches(meta, **{k: episode.meta[k] for k in fields})
    return meta


def cached_frames(folder, meta, episode, tick):
    """Only return in-range source observations. Never reuse a different plan's output."""
    (row,) = (r for r in meta["requests"] if r["t"] == tick)
    record = episode.records[tick]
    expected = wire_hashes(record)
    matches(row, history=record["history_source_indices"], touch=record["touch_indices"], inputs=expected,
            outputs=reply_hashes(record), executed=record["executed"])
    path = folder / f"t{tick:03d}.npz"
    checked(path, meta["files"][path.name])
    with np.load(path, allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), "duplicate field in cached packet")
        values = {k: z[k] for k in expected}
        verify(values, {k: INPUTS[k] for k in expected}, expected)
        if tick in TIMES:
            verify(z, OUTPUTS, row["outputs"])
    return {k: {i: value.copy() for i, value in zip(record[k + "_indices"], values[k], strict=True)
                if i in WINDOW} for k in ("rgb", "touch") if k in values}


class Observations:
    def __init__(self, episode):
        self.episode = episode
        self.native = {}
        self.frames = {"rgb": {}, "touch": {}}
        self.sources = {"rgb": {}, "touch": {}}
        self.asset_hashes = {}
        self.cache = {}
        self.archive = None

    def put(self, kind, t, x, source):
        require(t in WINDOW and kind in self.frames, "outside the permitted observation interval")
        if t in self.frames[kind]:
            require(np.array_equal(x, self.frames[kind][t]), f"conflicting {kind} frame {t}")
        else:
            self.frames[kind][t] = x
            self.sources[kind][t] = source

    def load_native(self, vault, paper, sparse):
        from recog07_freeze_rollout_io import observation
        from tacmind_rollout import preprocess

        ep = self.episode
        archive = Path(ep.meta["archive"])
        candidate = paper / "M/requests" / archive.parent.name / archive.stem.split(".")[0] / archive.name
        primary = vault / archive if vault else None
        if primary and primary.is_file():
            self.archive = primary
        elif candidate.is_file():
            require((candidate.parent / "READY").is_file(), "unsealed raw archive directory")
            self.archive = candidate
        if self.archive:
            self.native = read_archive(self.archive, ep)
            self.asset_hashes["native_archive"] = ep.meta["archive_sha256"]
            for t in WINDOW:
                raw = {k: v[t].copy() for k, v in self.native.items()}
                state, rgb, touch = preprocess(observation(ep.z["joints"][t], raw))
                require(np.array_equal(state, ep.z["joints"][t]), "proprioception changed")
                self.put("rgb", t, rgb, "native_archive")
                self.put("touch", t, touch, "native_archive")
        elif sparse and (sparse / (ep.key + ".npz")).is_file():
            path = sparse / (ep.key + ".npz")
            self.native = read_sparse(path, ep)
            self.asset_hashes["sparse_native"] = sha(path)
            for t in WINDOW:
                if all(t in self.native[name] for name in CAMERAS):
                    rgb = np.stack([cv2.resize(self.native[name][t], (256, 256), interpolation=cv2.INTER_AREA)
                                    for name in CAMERAS])
                    self.put("rgb", t, rgb, "sparse_native")

    def add_cache(self, folder, *, historical=False):
        ep = self.episode
        meta = checked_cache(folder, ep, historical)
        rows = sorted(row["t"] for row in meta["requests"])
        for t in rows:
            # A later saved packet may contain rows 53..56. Only those already-recorded
            # source frames can fill a hole. The destination request hash must still match.
            needed = any(i in WINDOW and i not in self.frames[kind]
                         for kind in ("rgb", "touch") if kind == "rgb" or ep.meta["mode"] == "NF"
                         for i in ep.records[t][kind + "_indices"])
            if t not in TIMES and (historical or not needed):
                continue
            source = ("prior_E" if historical else "natural") + f"_t{t:03d}"
            path = folder / f"t{t:03d}.npz"
            values = cached_frames(folder, meta, ep, t)
            for kind, series in values.items():
                for i, x in series.items():
                    self.put(kind, i, x, source)
            self.asset_hashes[source] = meta["files"][path.name]
            self.asset_hashes[source + "_manifest"] = sha(folder / "manifest.json")
            if t in TIMES:
                self.cache[t] = path

    def collect(self, paper, vault=None, natural=None, sparse=None):
        self.load_native(vault, paper, sparse)
        if self.episode.key in {"T_353", "T_285"}:
            folder = paper / "E/probe/packets" / str(self.episode.meta["scene"])
            if folder.exists():
                self.add_cache(folder, historical=True)
        if natural and (natural / self.episode.key).is_dir():
            self.add_cache(natural / self.episode.key)
        return self

    def assemble(self, t):
        """No gap filling. Authenticate the *destination* packet against its original receipt."""
        require(t in TIMES, "request not frozen")
        ep, r = self.episode, self.episode.records[t]
        packed = {"state": ep.z["joints"][t], "length": np.asarray(r["length"], dtype=np.int64)}
        missing = {}
        for kind in ("rgb", "touch"):
            ticks = r[kind + "_indices"]
            require(ticks == (list(range(t-31, t, 2))+[t] if kind == "rgb" else list(range(t-31, t+1))),
                    "noncausal or reordered inputs")
            missing[kind] = [i for i in ticks if i not in self.frames[kind]]
            if not missing[kind]:
                packed[kind] = np.stack([self.frames[kind][i] for i in ticks])
        if self.archive:
            from adaptive_sensors import pack_history

            ref = pack_history([(ep.z["joints"][i], self.frames["rgb"][i], self.frames["touch"][i])
                                for i in r["touch_indices"]])
            require(all(np.array_equal(packed[k], ref[k]) for k in INPUTS), "native pack_history mismatch")
        require(set(r["input_sha256"]) == set(INPUTS), "missing original pre-wire hash")
        verify(packed, {k: INPUTS[k] for k in packed}, {k: r["input_sha256"][k] for k in packed})
        out = {k: v[t//4] for k, v in ep.plans.items()}
        verify(out, OUTPUTS, reply_hashes(r))
        ready = "rgb" in packed and (r["mode"] == "V" or "touch" in packed)
        paired = ready and "touch" in packed
        if ready:
            packet = decode(packed, r["mode"])
            verify(packet, {k: INPUTS[k] for k in packet}, wire_hashes(r))
        if paired:
            other = decode(packed, "V" if r["mode"] == "NF" else "NF")
            for k in ("state", "length", "rgb"):
                require(fingerprint(packet[k]) == fingerprint(other[k]), "unequal common packet field")
        return packed | out, ready, paired, missing

    def publish_packet(self, folder, t):
        ep, r = self.episode, self.episode.records[t]
        values, ready, paired, missing = self.assemble(t)
        path = folder / f"t{t:03d}.npz"
        if t in self.cache and (ep.meta["mode"] == "NF" or "touch" not in values):
            shutil.copyfile(self.cache[t], path)
        else:
            np.savez_compressed(path, **values)
        with np.load(path, allow_pickle=False) as stored:
            require(len(stored.files) == len(values) and set(stored.files) == set(values) and all(
                stored[k].dtype == v.dtype and stored[k].shape == v.shape and fingerprint(stored[k]) == fingerprint(v)
                for k, v in values.items()), "packet export differs")
        origins = {k: [self.sources[k].get(i) for i in r[k + "_indices"]] for k in self.frames}

        def source(kind):
            if missing[kind]:
                return None
            return "|".join(sorted(set(origins[kind])))

        common = {k: fingerprint(values[k]) for k in ("state", "length", "rgb", "noise") if k in values}
        info = dict(archive_key=ep.key, request_t=t, scene=r["scene"], source_mode=r["mode"], train_seed=r["seed"],
                    checkpoint_sha256=r["checkpoint_sha256"], revision=r["revision"], receipt_sha256=ep.meta["receipt_sha256"],
                    config_hash=ep.meta["config_hash"], noise_id=0, length=r["length"], mask=int(r["length"] > 0),
                    executed=r["executed"], rgb_indices=r["rgb_indices"], touch_indices=r["touch_indices"],
                    input_sha256=r["input_sha256"], wire_input_sha256=wire_hashes(r),
                    common_sha256=common, touch_sha256=fingerprint(values["touch"]) if "touch" in values else None,
                    prediction_sha256=r["prediction_sha256"], gates_sha256=r["gates_sha256"],
                    noise_sha256=r["noise_sha256"], packet_sha256=sha(path), self_ready=ready, cross_ready=paired,
                    input_source=source("rgb"), touch_source=source("touch"), per_frame_source=origins,
                    missing_indices=missing, history_mask_source="length > 0", gate_order=["gf", "gq", "gh"])
        dump(path.with_suffix(".json"), info)
        return info


def portable_results(data):
    """Keep machine-specific location strings only in the sealed, private compressed original."""
    if isinstance(data, dict):
        return {k: portable_results(v) for k, v in data.items()}
    if isinstance(data, list):
        return [portable_results(v) for v in data]
    if isinstance(data, str) and data.startswith("/"):
        return Path(data).name
    return data


def publish_originals(obs, folder):
    ep = obs.episode
    includes = ep.members.keys() - RAW.keys() - {"results.json"}
    for name in sorted(includes):
        shutil.copyfile(ep.folder / name, folder / name)
        checked(folder / name, ep.members[name])
    dump(folder / "results.relative.json", portable_results(read(ep.folder / "results.json")))
    shutil.copyfile(ep.score, folder / "score.json")
    shutil.copyfile(ep.media, folder / "media_receipt.json")
    if obs.archive:
        shutil.copyfile(obs.archive, folder / "original.tar.zst")
        checked(folder / "original.tar.zst", ep.meta["archive_sha256"])
    if obs.native:
        arrays = {}
        for name, frames in obs.native.items():
            times = sorted(set(frames) & set(WINDOW))
            arrays[name+"_t"] = np.asarray(times, dtype=np.int64)
            arrays[name] = np.stack([frames[i] for i in times])
            for i in times:
                image(folder / "frames" / VIEWS[name] / f"t{i:03d}.png", frames[i])
        np.savez_compressed(folder / "native_window.npz", **arrays)


def publish_model_frames(obs, folder):
    for kind, series in obs.frames.items():
        for i, pair in series.items():
            for key, pixels in zip(CAMERAS if kind == "rgb" else PADS, pair, strict=True):
                image(folder / "frames" / VIEWS[key] / f"t{i:03d}.png", pixels)
