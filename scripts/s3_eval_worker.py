"""Single sealed S3 model. Only the campaign supervisor connects FDs 3 and 4."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from casr_stdio import Channel
from fm_vision_probe import dump, host, read, save
from openvitac_transfer import receive, send
from s3_campaign_contract import CACHE, verify_receipt
from s3_eval_protocol import attempt_id, begin_scene, code_hashes, deployed_job, peer_id
from tacmind_features import calibrate, encoders, jepa_sha
from tacmind_rollout import checksum, require
from train_openvitac_native import TOK
from train_univtac import fingerprints
from uni_eval_protocol import accept, binary, end_id, match, packet_name
from uni_eval_worker import check_checkpoint, check_model, preflight, reference_norm, request
from univtac_data import EXEC, REV, SEEDS, TASK, protocol


def load(root, folder, job, device):
    verify_receipt(folder, job)
    from s3_train_load import load_s3

    files = check_checkpoint(folder, job)
    cache = root / "cache" / TASK
    meta = read(cache / "complete.json")
    require(checksum(cache / "complete.json") == CACHE and meta["spec"] == protocol(root)
            and meta["official"] == REV and meta["source"] == fingerprints()
            and meta["tok"] == checksum(TOK) and meta["jepa"] == jepa_sha()
            and checksum(cache / "sensor.npz") == meta["files"]["sensor.npz"], "cache or encoder mismatch")
    model, norm = load_s3(root, folder, job, device)
    check_model(model, norm, job)
    require(sum(v.numel() for v in model.parameters()) == 23137289, "unexpected S3 parameter count")
    for k, v in reference_norm(cache, meta, "S3").items():
        np.testing.assert_array_equal(host(norm[k]), v)
    vm, ae = encoders(TOK, device)
    with np.load(cache / "sensor.npz") as f:
        calibrate(ae, f["rest"], f["scale"])
    return model, norm, vm, ae, folder, files, meta


def check_paths(a, mode):
    # Route.record() has inspected the true call sites. Also bind its evidence to
    # the job, since model.fusion is a mutable Python attribute.
    for field, active in (("query_delta_l2", mode == "query"), ("direct_l2", mode == "parallel"),
                          ("casr_l2", True), ("query_sum_error", False)):
        v = a[field]
        require(v.shape == (20,) and np.isfinite(v).all() and (v > 0 if active else v == 0).all(),
                "incorrect S3 route " + field)
    np.testing.assert_array_equal(a["x"], a["x_native"])
    np.testing.assert_array_equal(a["effective"], a["condition"][:, :8])


def serve(ch, job, bundle, out, meta, peer):
    model, norm, vm, ae = bundle[:4]
    send(ch, **peer, checks=np.asarray(meta["preflight"]))
    for scene in SEEDS:
        check_model(model, norm, job)
        begin_scene(ch, peer, job, scene, model=True)
        key = f'{scene}_{job["mode"]}'
        receipts = {}
        while True:
            header = receive(ch)
            if "end" in header:
                match(header, end_id(job, scene, len(receipts)))
                break
            t = len(receipts) * EXEC
            packet = accept(header, receive(ch), job, scene, t)
            # The original worker owns preprocessing, draw 0, Route, integration and decoding.
            a = request(model, norm, vm, ae, job, scene, t, packet)
            check_paths(a, job["mode"])
            path = out / packet_name(job, scene, t)
            dump(path, **a, **header)
            receipts[path.name] = dict(sha256=checksum(path), weights=job["checkpoint_sha256"])
            send(ch, **header)
            send(ch, target=a["physical"])
        path = out / f'{job["job_id"]}_{key}.json'
        save(path, dict(job=job, scene=scene, attempt=meta["attempt"], receipts=receipts))
        meta["episodes"][key] = checksum(path)
        meta["receipts"].update(receipts)
        send(ch, **header, receipt=binary(meta["episodes"][key]))
        print("SEALED", job["job_id"], key, len(receipts), flush=True)
    require(not receive(ch), "expected end of stream")
    count = len(meta["receipts"])
    save(out / "inputs.json", meta)
    sha = checksum(out / "inputs.json")
    send(ch, **peer, calls=count, packet_sha=binary(sha))
    print("WORKER_COMPLETE", count, sha, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "job", "out", "candidate"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--archive", required=True)
    args = parser.parse_args()
    job = deployed_job(args.job)
    attempt = attempt_id(args.out)
    code = code_hashes(job)
    peer = peer_id(job, args.archive, code, attempt)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    require(torch.cuda.device_count() == 1, "expected one assigned device")
    bundle = load(args.root, args.candidate, job, torch.device("cuda:0"))
    model, norm, _, _, folder, files, record = bundle
    checks, validation = preflight(args.root, job, bundle, args.out)
    for name in validation:
        with np.load(args.out / name) as a:
            check_paths(a, job["mode"])
    meta = dict(job=job, attempt=attempt, archive=args.archive, implementation=code, source="lossless",
                device=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                precision=torch.get_float32_matmul_precision(), argv=sys.argv, preflight=checks,
                validation=validation, cache=CACHE, completed=checksum(folder / "completed.json"),
                train_verified=checksum(folder / "train_verified.json"), weights=files,
                norm={k: host(v).tolist() for k, v in norm.items()}, cache_revision=record["git"],
                params=sum(v.numel() for v in model.parameters()), fusion=model["casr"].fusion,
                cond_dim=model["net"].cond_embed.in_features, receipts={}, episodes={})
    save(args.out / "preflight.json", meta)
    serve(Channel(timeout=2400), job, bundle, args.out, meta, peer)


if __name__ == "__main__":
    main()
