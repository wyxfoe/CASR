"""Frozen identities, native byte hashes and fail-closed publication helpers."""
from __future__ import annotations

from contextlib import contextmanager
import csv
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np

from scripts.adaptive_plan import encoded, read, require, sha

TASK = "recog07"
RUN = "adaptive_20261229_013742"
REVISION = "5dd196eb02bfe2a350563ba02daa27f597ebdcae"
PACKAGE = "d6f254104c84c627b86c030aa0ef6170233af0b7e0b51f07500778a44f2aeb89"
EVIDENCE = "c9a37c55810116ac5284dec0be8b436d319578cc"
FROZEN_PLAN = "f79fa8d1dfc78e10999d785479e8be73c1bfd719d7f015baa71f44c6d8c41bdc"
PUBLIC = "8133c5839913ea72c7b93d7fb17df68a816496ba06b3aa7baac86c381188275b"
LIVE = "f2f7b43eb03b94b23d7be3548b18569bbae12633636f72e653072c3a334ad85a"
BANK = "9d56c76fe47561df98f6d7191a0d6ad7599e9efa4bbef39c75dc72d3fe34a5bc"
TICKS = (48, 52, 56)
PINNED = {
    "replay_jobs": "a88c970f0431af6a1c34d0676840ccb7d954bcba115a667b3c93b3d80ead8bed",
    "requests": "aec9a35a53cbc6c1b7cb5594cfa4740e790cf540b9e08bfaaba8633b823199cb",
    "trajectories": "16545ef6bc2d0c810ddd62c73b848d516b3de56b927606d97331dfd6234412aa",
    "weights": "a313a42b8e108c85ece46b401b82a23920f4f721509b943c9df4d5e08cf5f117",
}
OUTPUTS = {"noise": (16, 8), "target": (16, 8), "gates": (20, 16, 3)}
INPUTS = dict(rgb=(np.uint8, (17, 2, 256, 256, 3)), touch=(np.uint8, (32, 2, 28, 16)),
              state=(np.float32, (9,)), length=(np.int64, ()))
ENVIRONMENT = dict(device="NVIDIA H200", torch="2.7.0+cu126", precision="high",
                   package_sha256=PACKAGE)


def cpu_only():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "explicitly hide CUDA for CPU processing")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows, *, columns=None):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]) if columns is None else columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def match(rows, **expected):
    row, = (row for row in rows if all(row[k] == str(v) for k, v in expected.items()))
    return row


def frozen(reference):
    tables = {}
    for name, digest in PINNED.items():
        path = reference / (name + ".csv")
        require(sha(path) == digest, "changed frozen Fig. 6 reference " + name)
        tables[name] = csv_rows(path)
    return tables


def identity(job):
    """Only canonical job records from frozen() are used to plan work."""
    row = dict(job)
    for name in ("scene", "train_seed", "noise_id", "request_t"):
        row[name] = int(row[name])
    key, t, mode, seed = (row[k] for k in ("archive_key", "request_t", "replay_mode", "train_seed"))
    require(t in TICKS and seed in range(3) and mode in ("V", "NF") and row["noise_id"] == 0 and
            row["source_mode"] in ("V", "NF") and row["job_id"] == f"{key}_t{t}_{mode}_s{seed}" and
            row["role"] == ("self" if mode == row["source_mode"] else "cross"), "job identity")
    return row


def sha_list(path, expected):
    require(sha(path) == expected, "wrong checksum manifest " + path.name)
    entries = {}
    for line in path.read_text().splitlines():
        value, name = line.split("  ", 1)
        name = name.removeprefix("./")
        require(name not in entries and not Path(name).is_absolute() and ".." not in Path(name).parts,
                "duplicate or unsafe checksum path")
        entries[name] = value
    return entries


def verify_code(source, backbone=None):
    """Three external backbone files may reside in the original sibling checkout."""
    entries = sha_list(source / "source.sha256", PACKAGE)
    for name, digest in entries.items():
        file = source / name
        if backbone and name.startswith("roboverse_learn/") and not file.exists():
            file = backbone / name
        require(sha(file) == digest, "deployment source mismatch " + name)
    return entries


def sealed(folder, name="manifest.json"):
    path = folder / name
    require((folder / "READY").read_text().strip() == sha(path), "manifest changed " + folder.name)
    data = read(path)
    for file, digest in data["files"].items():
        require(Path(file).name == file and file not in ("", ".", "..") and
                sha(folder / file) == digest, "content hash " + file)
    return data


@contextmanager
def publish(folder, metadata, name="metadata.json"):
    """Stage a single bundle on the same filesystem. Never replace a completed bundle."""
    require(not folder.exists() and not folder.is_symlink(), "output already exists " + folder.name)
    folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix="." + folder.name + "-") as tmp:
        work = Path(tmp)
        yield work
        files = {f.name: sha(f) for f in sorted(work.iterdir()) if f.is_file()}
        require(files and name not in files and "READY" not in files, "unsealed or empty outputs")
        (work / name).write_bytes(encoded(dict(metadata, files=files)))
        (work / "READY").write_text(sha(work / name) + "\n")
        work.rename(folder)


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        require(len(archive.files) == len(set(archive.files)), "duplicate array")
        return dict(archive)


def check_array(value, dtype, shape, name):
    require(value.dtype == dtype and value.shape == shape and np.isfinite(value).all(),
            "shape, dtype or finiteness: " + name)


def validate_reply(reply, mode):
    for name, shape in OUTPUTS.items():
        check_array(reply[name], np.float32, shape, name)
    for i, available in enumerate((False, mode == "NF", True)):
        gate = reply["gates"][:, :, i]
        require(np.all((0 <= gate) & (gate <= 1) if available else gate == -1),
                "gate activity/order or range")


def output_hashes(record):
    return dict(noise=record["noise_sha256"], target=record["prediction_sha256"],
                gates=record["gates_sha256"])


def packet_for(mode, packed, hashes):
    """Rebuild only the fields consumed by that mode. No padding or modality substitution."""
    require(mode in ("V", "NF"), "unexpected replay mode")
    data = {}
    for name, (dtype, shape) in INPUTS.items():
        if mode == "V" and name == "touch":
            continue
        require(name in packed and name in hashes, "missing authentic " + name)
        check_array(packed[name], dtype, shape, name)
        require(fingerprint(packed[name]) == hashes[name], "different source " + name)
        data[name] = packed[name]
    require(int(data["length"]) == 31, "incorrect history length")
    return data


def compare(reply, original, job):
    validate_reply(reply, job["replay_mode"])
    validate_reply(original, job["source_mode"])
    names = OUTPUTS if job["role"] == "self" else ("noise",)
    error = {name: float(np.abs(reply[name].astype(float) - original[name]).max()) for name in names}
    exact = all(fingerprint(reply[name]) == fingerprint(original[name]) for name in names)
    return dict(exact=exact, max_abs=error, reference="archived" if job["role"] == "self" else "noise_only")


def checked_output(folder, job, *, complete=True):
    data = sealed(folder, "metadata.json")
    require({p.name for p in folder.iterdir()} == {"READY", "metadata.json"} | set(data["files"])
            and data["trace_file"] == ("raw.npz" if complete else "trace.npz"), "changed output folder")
    require(all(data[k] == v for k, v in job.items()) and data["verified"] is True
            and data["self_verified"] is True and data["complete"] is complete
            and data["n_positions"] == (16 if complete else 4)
            and all(k in data["files"] for k in
                    ("raw.npz" if complete else "trace.npz", "weights.npz", "means.npz", "checks.csv"))
            and data["response"]["exact"] is True and data["revision"] == REVISION
            and data["package_sha256"] == PACKAGE and data["origin"] in ("cache", "forward"),
            "unverified replay bundle " + job["job_id"])
    return data
