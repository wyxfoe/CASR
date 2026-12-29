"""Immutable training package, source snapshot and CPU-side fit chain verification."""
import ast
from datetime import datetime
import hashlib
from itertools import product
import os
from pathlib import Path
import shlex
import subprocess
import tarfile

from .. import archive, sealed
from ..identity import ADAPTIVE, NEW, PARAMS, PATHWAYS, TASK, digest, require, sha
from .common import (FIT_PIN, REGISTRIES, ROOT, RUN, SEEDS, checksum, encoded, hex_id, keyed, match, parse_json,
                     present, read, source_hash, suffix, variant)
from .fit import INPUTS, fit
from .protocol import registration
from .release import csv_bytes
from .validate import MODEL_FIELDS, model

DISPATCH = "d539d5830ce216108a2b730d4c90e4b960da76514dc49cacabf9bed88ae92c4b"
PACKAGE = "ad24c658f73f628c74b8d9dc796c0318f577f4eb6bf4436a6742afc178144f52"
TRAIN = REGISTRIES[RUN]["training_revision"]
GRID = tuple(product(NEW, SEEDS))


def lines(path):
    require(present(path), f"missing {path.name}")
    return path.read_text(encoding="utf8").splitlines()


def package(control):
    """Verify the exact archive as shipped AND every member against the committed object."""
    root = control / "packages" / TRAIN
    listing = root / "source.sha256"
    checksum(listing, PACKAGE)
    entries = {}
    for line in lines(listing):
        expected, name = line.split("  ./")
        require(name not in entries, "duplicate package member")
        entries[name] = hex_id(expected)
    checksum(root / "archive.sha256", entries.pop("archive.sha256"))
    item, = lines(root / "archive.sha256")
    expected, filename = item.split("  ")
    require(filename == TRAIN+".tar", "source archive identity")
    path = root.parent / filename
    checksum(path, expected)
    tree = subprocess.check_output(["git", "ls-tree", "-r", "-z", TRAIN, "--", "scripts", "tacloop"],
                                   cwd=ROOT, env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0"))
    blobs = {}
    for raw in tree.rstrip(b"\0").decode().split("\0"):
        fields, name = raw.split("\t", 1)
        _, kind, oid = fields.split()
        require(kind == "blob", "unexpected source tree entry")
        blobs[name] = hex_id(oid, 40)
    require(blobs.keys() == entries.keys(), "source manifest and Git tree differ")
    verified = {}
    with tarfile.open(path, "r:") as stream:
        for f in stream:
            if f.isdir():
                continue
            require(f.isfile() and f.name in entries and f.name not in verified, "unexpected source file")
            with stream.extractfile(f) as handle:
                payload = handle.read()
            git_id = hashlib.sha1(b"blob "+str(len(payload)).encode()+b"\0"+payload).hexdigest()
            require(git_id == blobs[f.name] and sha(payload) == entries[f.name], "source content drift")
            verified[f.name] = dict(path=f.name, git_blob=git_id, sha256=entries[f.name])
    require(verified.keys() == entries.keys(), "missing packaged source")
    return expected, [verified[name] for name in sorted(verified)]


def lease(snapshot, tag):
    folder = snapshot / "leases" / tag
    def one(name):
        item, = lines(folder / name)
        return item.strip()

    revision, package_hash, device = one("identity").split()
    require((revision, package_hash) == (TRAIN, PACKAGE) and one("exitcode") == "0", "lease result")
    if tag.startswith("accept"):
        require(device == "cpu", "unexpected acceptance device")
    else:
        require(device.startswith("GPU-") and lines(folder / "gpu")[1].startswith(device+", NVIDIA H200,"),
                "lease accelerator identity")
    start, end = one("started"), one("finished")
    a, b = (datetime.fromisoformat(t).timestamp() for t in (start, end))
    require(a <= b and a-1 <= int(one("heartbeat")) <= b+1, "lease timestamps")
    path = snapshot / "logs" / (tag+".log")
    entries = lines(path)
    marker, name, timestamp = entries[1].split()
    began = datetime.fromisoformat(timestamp).timestamp()
    require(entries[0] == "source.sha256: OK" and marker == "START" and name == tag and a <= began <= b
            and entries[-1] == f"EXIT {tag} 0 {end}", "unverified execution transcript")
    command = shlex.split(one("command"))
    files = ("identity", "started", "finished", "exitcode", "pid", "lease_pid", "command", "heartbeat")
    return dict(start=a, began=began, end=b, pid=int(one("pid")), device=device, log=entries[2:-1], command=command,
                log_sha256=checksum(path), lease_sha256=digest({k: checksum(folder / k) for k in files}))


def claims(root, snapshot, reg, row, expansion, accepted, deployed, gate):
    mode, seed = row["mode"], row["seed"]
    name = f"{mode}_s{seed}"
    tag = f"fit_{name}_01"
    ticket = lease(snapshot, tag)
    require(ticket["command"] == ["python", "-u", "-m", "scripts.casr_st.controller.fit", mode, str(seed)],
            "fit command")
    path = snapshot / "claims" / ("train_"+name)
    states = ("claimed", "running", "completed")
    require({k.name for k in path.iterdir()} == {k+".json" for k in states}, "ambiguous claim")
    records = [read(path / (state+".json")) for state in states]
    for state, record in zip(states, records):
        match(record, key=reg["fits"][mode, seed], lease=tag, gpu=ticket["device"], git=TRAIN, package=PACKAGE,
              controller=source_hash(TRAIN, "scripts/casr_st/controller/fit.py"), issuer="master",
              pid=ticket["pid"], state=state, host=records[0]["host"])
    first, running, done = records
    require(ticket["began"] <= first["time"] <= running["time"] <= done["time"] < ticket["end"]+1
            and gate["end"] <= ticket["start"] and done["time"] < min(accepted["start"], deployed["start"])+1
            and (not seed or expansion["end"] <= ticket["start"]), "fit release order")
    run = running["command"][4]
    require(Path(run).is_absolute() and Path(run).name == RUN and ".." not in Path(run).parts
            and running["training_pid"] > 0, "wrong train root")
    match(running, command=["python", "-u", "scripts/adaptive_train.py", "--run", run, "--task", TASK,
                            "--mode", mode, "--seed", str(seed)])
    match(done, checkpoint=row["checkpoint_sha256"], receipt=row["receipt_sha256"])
    folder = root / "train" / suffix(mode, seed)
    receipt = read(folder / "completed.json", row["receipt_sha256"])
    match(receipt, gpu=ticket["device"])
    log = ticket["log"]
    require(log[0] == f"TRAIN {TASK} {mode} {seed} 20933 {row['init_sha256']}"
            and log[-1] == f"VERIFIED {TASK} {mode} {seed} {row['receipt_sha256']}"
            and log[1:-1] == lines(folder / "train.jsonl"), "different training transcript")
    steps = [parse_json(line)["step"] for line in log[1:-1]]
    require(steps == [1, *range(250, 8001, 250)], "unexpected training restart or missing step")
    return dict(claim_sha256=digest(records), lease_sha256=ticket["lease_sha256"],
                fit_log_sha256=ticket["log_sha256"], logged_steps=len(steps)), ticket, run


def signed_groups(snapshot, rows):
    pre = read(snapshot / "preflight_recog07.json")
    synthetic = read(snapshot / "synthetic_gpu.json")
    gate = lease(snapshot, "gate01")
    expected = []
    for obj in (synthetic, pre):
        match(obj, task=TASK)
        require(set(obj["modes"]) == set(NEW), "preflight model set")
        for m, spec in NEW.items():
            n = PARAMS[spec.parent_mode]
            match(obj["modes"][m], n_total=n, n_trainable=n, routes=PATHWAYS[spec.parent_mode].split())
            match(obj["modes"][m]["stage2"], n_active=n, connected=n, no_signal=[])
            expected.append(f"{TASK} {m} {n} {n}")
    require(gate["log"] == [*expected, "Matched all fifteen initial states, original train normalization and active paths."],
            "preflight transcript")
    match(pre, initial={f"{m}_s{s}": rows[m, s]["init_sha256"] for m, s in GRID})
    accept, deploy = {}, {}
    for s in SEEDS:
        accept[s], deploy[s] = lease(snapshot, "accept"+str(s)), lease(snapshot, "deploy"+str(s))
        item, = accept[s]["log"]
        prefix = f"ACCEPTED {s} "
        require(item.startswith(prefix) and ast.literal_eval(item[len(prefix):]) ==
                {m: rows[m, s]["receipt_sha256"] for m in NEW}, "different acceptance transcript")
        require(len(deploy[s]["log"]) == len(NEW), "deployment transcript length")
        for m, line in zip(NEW, deploy[s]["log"]):
            proof = read(snapshot / f"deploy_{TASK}_{m}_s{s}.json", rows[m, s]["deploy_receipt_sha256"])
            require(line.startswith("PREFLIGHT ") and encoded(parse_json(line[len("PREFLIGHT "):])) == encoded(proof),
                    "different deployment transcript")
            require(encoded(read(snapshot / f"leases/deploy{s}/{m}.json")) == encoded(proof), "different lease proof")
    return gate, accept, deploy


def evidence(root, reg, rows):
    """Audit without following any paths embedded in remote logs or reading live process state."""
    control = root / "control"
    snapshot = control / "verify_h200"
    signature, sources = package(control)
    checksum(snapshot / "frozen.json", reg["frozen_sha256"])
    for name, expected in read(snapshot / "frozen.json").items():
        checksum(snapshot / name, expected)
    for name in ("preflight_recog07.json", "expand_recog07.json", "accepted_s1.json", "accepted_s2.json"):
        checksum(snapshot / name, checksum(control / name))
    dispatch = read(control / "registry/dispatch.json", DISPATCH)
    authorized = {f"{m}_s{s}" for m, s in GRID}
    require(set(dispatch) == authorized and set(rows) == set(GRID), "incomplete fit or dispatch matrix")
    require({p.name for p in (snapshot / "claims").glob("train_*")} == {"train_"+n for n in authorized}
            and {p.name for p in (snapshot / "leases").glob("fit_*")} == {"fit_"+n+"_01" for n in authorized},
            "unplanned fit or lease")
    for key in ("config_hash", "receipt_sha256", "manifest_sha256", "checkpoint_sha256",
                "deploy_receipt_sha256", "resume_sha256"):
        keyed(rows.values(), (key,))
    for key in ("validation_ids_sha256", "validation_target_sha256", "source_sha256", "preflight_sha256"):
        require(len({r[key] for r in rows.values()}) == 1, "inconsistent "+key)
    gate, accept, deploy = signed_groups(snapshot, rows)
    proofs, replays, members = [], [], []
    run_dirs = set()
    windows = []
    for m, s in GRID:
        row = rows[m, s]
        name = f"{m}_s{s}"
        match(dispatch[name], **variant(m), train_hash=row["config_hash"], train_revision=TRAIN, revision=TRAIN,
              **{k: row[k] for k in ("cache_sha256", "checkpoint_sha256", "protocol_sha256", "split_sha256")})
        chain, lease_record, run = claims(root, snapshot, reg, row, accept[0], accept[s], deploy[s], gate)
        run_dirs.add(run)
        windows.append(lease_record)
        id_fields = dict(task=TASK, mode=m, seed=s)
        folder = root / "train" / suffix(m, s)
        receipt = read(folder / "completed.json", row["receipt_sha256"])
        require(len(receipt["source_sha256"]) == 21, "incomplete training source map")
        for file in INPUTS:
            local = present(folder / file)
            require(local or file == "resume.pt", "missing mandatory training artifact")
            members.append(dict(**id_fields, filename=file, sha256=receipt["sha256"][file],
                                verification="local_bytes" if local else "accepted_resume_receipt"))
        replay = read(control / f"deploy_{TASK}_{name}.json", row["deploy_receipt_sha256"])
        mix = replay["mixed"]
        for record in replay["rows"]:
            replays.append(dict(**id_fields, **{k: record[k] for k in ("episode", "t", "arm_max_mrad", "grip_max",
                "exact_singleton", "valid")}, noise_sha256=record["noise"], target_sha256=record["target"]))
        compared = [mix[k] for k in ("raw_vs_stored", "raw_vs_validation", "stored_vs_validation")]
        proofs.append(dict(**id_fields, **chain, acceptance_log_sha256=accept[s]["log_sha256"],
                           deployment_log_sha256=deploy[s]["log_sha256"], dispatch_entry_sha256=digest(dispatch[name]),
                           parent_receipt_sha256=reg["parents"][f"{row['parent_mode']}_s{s}"]["completed_sha256"],
                           activity_params=receipt["activity"]["8000"]["n_active"], source_files=len(receipt["source_sha256"]),
                           optimizer_steps=receipt["optimizer_steps"], mixed_calls=mix["calls"],
                           fields="|".join(mix["fields"]), mixed_noise_sha256=mix["noise_sha256"],
                           mixed_arm_max_mrad=1000*max(p["arm_max_rad"] for p in compared),
                           mixed_grip_max=max(p["grip_max"] for p in compared)))
    require(len(run_dirs) == 1, "different run roots in claims")
    run, = run_dirs
    command = ["python", "-u", "-m", "scripts.casr_st.gates", run]
    require(gate["command"] == command, "gate command")
    for s in SEEDS:
        require(accept[s]["command"] == command+["--accept", str(s)] and
                deploy[s]["command"] == ["python", "-u", "scripts/adaptive_infer.py", "--run", run, "--task", TASK,
                                         "--check", *NEW, "--seed", str(s)], "acceptance or deployment command")
    for i, first in enumerate(windows):
        for other in windows[:i]:
            if first["device"] == other["device"]:
                require(min(first["end"], other["end"]) <= max(first["start"], other["start"]),
                        "overlapping training leases")
    models = [rows[k] for k in GRID]
    require(digest(models) == FIT_PIN, "endpoint digest mismatch")
    report = dict(run_id=RUN, task=TASK, status="verified_fits_only", registry=REGISTRIES[RUN],
                  source_manifest_sha256=PACKAGE, source_archive_sha256=signature, source_files=len(sources),
                  dispatch_sha256=DISPATCH, models_sha256=digest(models), preflight_log_sha256=gate["log_sha256"],
                  synthetic_sha256=checksum(snapshot/"synthetic_gpu.json"), fit_count=len(models),
                  checkpoints=len(models), planned_scenes=len(reg["episodes"]),
                  optimizer_steps=sum(r["steps"] for r in models), windows=sum(r["windows"] for r in models),
                  replays=len(replays), mixed_replays=len(proofs), logged_steps=sum(r["logged_steps"] for r in proofs),
                  local_files=sum(f["verification"] == "local_bytes" for f in members),
                  resume_receipts=sum(f["verification"] == "accepted_resume_receipt" for f in members),
                  arm_max_mrad=max(r["arm_max_mrad"] for r in models), grip_max=max(r["grip_max"] for r in models),
                  mixed_arm_max_mrad=max(r["mixed_arm_max_mrad"] for r in proofs),
                  mixed_grip_max=max(r["mixed_grip_max"] for r in proofs))
    return dict(report=report, models=models, endpoint_proof=proofs, deploy_replay=replays,
                file_index=members, source_index=sources)


def audit_fits(root, old):
    require(root.name == RUN and old.name == ADAPTIVE, "wrong run identity")
    expected = {f"{m}_s{s}" for m, s in GRID}
    require({p.name for p in (root / "train" / TASK).iterdir() if p.is_dir()} == expected,
            "unexpected training directory")
    prior, _, summary = sealed.build()
    summary["bank"] = archive.check_bank(old, summary["split"])
    for ref in prior.values():
        archive.verify_model(old, ref, summary["versions"])
    reg = registration(root, old, summary)
    rows = {}
    for m, s in GRID:
        ref = prior[NEW[m].parent_mode, str(s)]
        row = fit(root, old, m, s, reg, ref)
        model(row, prior, REGISTRIES)
        rows[m, s] = row
    return evidence(root, reg, rows)


def render_fits(audit):
    outputs = {"audit.json": encoded(audit["report"])}
    for key in ("models", "endpoint_proof", "deploy_replay", "file_index", "source_index"):
        outputs[key+".csv"] = csv_bytes(audit[key], MODEL_FIELDS if key == "models" else None)
    outputs["SHA256SUMS"] = "".join(f"{sha(b)}  {k}\n" for k, b in sorted(outputs.items())).encode()
    return outputs
