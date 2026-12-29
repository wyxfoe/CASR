"""Integrity checks shared by the Recog 07 NF archive reader and single-request probe."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from scripts.adaptive_plan import encoded, read, require, sha

RUN = "adaptive_20261229_013742"
REVISION = "5dd196eb02bfe2a350563ba02daa27f597ebdcae"
PACKAGE = "d6f254104c84c627b86c030aa0ef6170233af0b7e0b51f07500778a44f2aeb89"
SELECTION = "27493b462f2a8814f9e01e2b7a661c9c246d3916342604a1d554469e326e8dc6"
TICKS = {9106: (52, 72, 120, 152), 9104: (52, 64)}
INPUTS = dict(state=(np.float32, (9,)), length=(np.int64, ()),
              rgb=(np.uint8, (17, 2, 256, 256, 3)), touch=(np.uint8, (32, 2, 28, 16)))
OUTPUTS = dict(noise=(np.float32, (16, 8)), target=(np.float32, (16, 8)),
               gates=(np.float32, (20, 16, 3)))
BRANCHES = {"current": 32, "touch": 16, "history": 64}


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def verify(arrays, spec, hashes):
    """Bind array types and shapes separately from the recorder's byte hashes."""
    require(set(hashes) == set(spec), "incomplete fingerprints")
    for name, (dtype, shape) in spec.items():
        x = arrays[name]
        require(x.dtype == dtype and x.shape == shape and np.isfinite(x).all()
                and fingerprint(x) == hashes[name], f"{name} differs from recorded request")


def validate_ticks(scene, ticks):
    require(scene in TICKS and all(type(t) is int for t in ticks) and tuple(ticks) == TICKS[scene],
            "requests do not match the six frozen T2 NF seed 1 keys")


def verify_list(root, checksum, paths=None):
    """Verify selected terminal records, or every file of the deployed source package."""
    lines = (root / checksum).read_text().splitlines()
    entries = {name.removeprefix("./"): value for value, name in (s.split("  ", 1) for s in lines)}
    require(len(lines) == len(entries), "duplicate checksum path")
    for name in entries if paths is None else paths:
        require(sha(root / name) == entries[name], "changed evidence: " + name)


def seal(folder, data):
    """Publish the completion marker only after all written files have been hashed."""
    files = {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()}
    with (folder / "manifest.json").open("xb") as f:
        f.write(encoded(dict(data, files=files)))
    digest = sha(folder / "manifest.json")
    with (folder / "READY").open("x") as f:
        f.write(digest + "\n")
    print(data["kind"], digest, flush=True)


def verified(folder: Path, kind: str):
    require((folder / "READY").is_file(), "missing completion marker")
    digest = sha(folder / "manifest.json")
    require((folder / "READY").read_text().strip() == digest, "changed manifest")
    meta = read(folder / "manifest.json")
    require(meta["kind"] == kind and meta["run"] == RUN and meta["revision"] == REVISION
            and meta["task"] == "recog07" and meta["mode"] == "NF"
            and meta["seed"] == 1 and meta["selection_sha256"] == SELECTION
            and 0 < meta["steps"] <= 552, "wrong task, revision or development key")
    validate_ticks(meta["scene"], [r["t"] for r in meta["requests"]])
    for name, value in meta["files"].items():
        require(Path(name).name == name and sha(folder / name) == value, "changed " + name)
    return meta


def packets(folder, meta):
    """Re-check all selected inputs and archived replies before allocating a GPU."""
    result = []
    for record in meta["requests"]:
        name = f't{record["t"]:03}.npz'
        require(name in meta["files"], "unsigned packet")
        with np.load(folder / name, allow_pickle=False) as z:
            arrays = dict(z)
        verify(arrays, INPUTS, record["inputs"])
        verify(arrays, OUTPUTS, record["outputs"])
        require(arrays["length"] == min(31, record["t"]), "invalid history length")
        result.append(({k: arrays[k] for k in INPUTS}, {k: arrays[k] for k in OUTPUTS}))
    return result
