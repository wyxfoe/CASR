"""Recog 07 S3 Worker. Only native observations, immutable model identity and paired noise."""
from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import sys

import numpy as np
import torch

import recog07_freeze_common as common
from recog07_freeze_common import MODES, OFFSETS, PROJECT, SCENES, TASK, WINDOWS, require
from recog07_freeze_dispatch import result_dir, valid_hash
from recog07_freeze_rollout_io import (MAX_STEPS, TICKS, VAL, atomic_file, hashes, now, observation,
                                      pixel_row, publish, sha_array, validation_rows)
from tacmind_features import calibrate, encoders, jepa_sha, tactile_tokens
from tacmind_rollout import checksum, preprocess, read
from train_tacmind import noise

CODE = Path(__file__).resolve().parents[1]
TOLERANCE = {"visual": .05, "touch": .005}


def validate_packet(window, state, rgb, touch):
    require(window in WINDOWS and state.dtype == np.float32 and state.shape == (9,)
            and np.isfinite(state).all() and rgb.dtype == touch.dtype == np.uint8
            and rgb.shape == (len(OFFSETS[window]), 2, 256, 256, 3)
            and touch.shape == (32, 2, 28, 16), "non-native or wrong-window packet")


def packets_from_rows(rows, window):
    q, _, images = rows
    history = deque(maxlen=32)
    packets = {}
    for t in range(TICKS[-1] + 1):
        history.append(preprocess(observation(q[t], pixel_row(images, t))))
        if t in TICKS:
            packets[t] = common.pack_history(history, window)
    return packets


def validation_packets(root, window):
    return packets_from_rows(validation_rows(root), window)


def packet_hashes(packet):
    return {k: sha_array(v) for k, v in packet.items()}


def check_network(model, norm, mode):
    net, casr = model["net"], model["casr"]
    require(mode in MODES and not model.training and len(net.transformer_blocks) == 4
            and net.cond_embed.in_features == 9 and casr.fusion == mode
            and casr.uses_tactile_query == (mode == "query")
            and casr.uses_tactile_residual == (mode == "parallel"), "model or fusion drift")
    require(set(norm) == {"cm", "cs", "ym", "ys"}, "unexpected normalization")
    for k, x in norm.items():
        require(x.dtype == torch.float32 and x.shape == ((9,) if k.startswith("c") else (8,))
                and torch.isfinite(x).all() and (not k.endswith("s") or (x > 0).all()),
                f"invalid normalization {k}")


def latent_stats(x):
    """Use the output of the actual continuous encoder, before padding or position codes."""
    require(x.ndim == 3 and x.shape[0] % 2 == 0 and x.shape[1:] == (64, 8),
            "unexpected tactile latent layout")
    values = x.detach().float().cpu().numpy().reshape(-1, 2, 64, 8)
    rows = []
    for pair in values:
        require(np.isfinite(pair).all(), "nonfinite tactile content")
        rows.append([dict(mean=float(s.mean()), variance=float(s.var()), nonzero=int(np.count_nonzero(s)),
                          max_abs=float(np.max(np.abs(s))), sha256=sha_array(s)) for s in pair])
    return rows


class Worker:
    """One loaded model per process, with no cross-request features or action state."""
    def __init__(self, root, run):
        import recog07_freeze_train_data as data

        self.root, self.run = Path(root).resolve(), Path(run).resolve()
        require(self.run.name == PROJECT and self.run.parent == self.root, "wrong project root")
        self.key = None
        self.device = torch.device("cuda:0")
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision("high")
        require(torch.cuda.device_count() == 1, "expose exactly one leased inference GPU")
        spec = data.legacy(self.root, data.catalog(self.root)[1])
        tok = CODE / "runs/tactile_ae_v3.pt"
        require(checksum(tok) == spec["ae"] and jepa_sha() == spec["jepa"], "wrong encoder weights")
        self.sensor = dict(ae=spec["ae"], jepa=spec["jepa"], sensor=spec["files"]["sensor.npz"])
        self.vm, self.ae = encoders(tok, self.device)
        require(self.ae.no_vq and not self.ae.training and not self.vm.training, "not frozen AE/JEPA")
        with np.load(self.root / "cache_v1" / TASK / "sensor.npz", allow_pickle=False) as a:
            calibrate(self.ae, a["rest"], a["scale"])

    def load(self, window, mode, *, policy_sha256):
        from recog07_freeze_train import load_policy
        from recog07_freeze_train_cache import manifests

        require(self.key is None and window in WINDOWS and mode in MODES and valid_hash(policy_sha256),
                "one validated policy per worker")
        folder = result_dir(self.run, window, mode)
        receipt = read(folder / "completed.json")
        require((receipt["window"], receipt["mode"], receipt["train_seed"], receipt["scene_seed"])
                == (window, mode, 0, None) and receipt["git"] == os.environ["CASR_GIT_REVISION"]
                and receipt["policy_sha256"] == receipt["sha256"]["policy.pt"] == policy_sha256
                and checksum(folder / "policy.pt") == policy_sha256, "unapproved policy")
        spec, _, _ = manifests(self.run / "train/features", window)
        require(all(spec[k] == v for k, v in self.sensor.items()) and spec["no_vq"] is True
                and spec["condition_dim"] == 9 and spec["offsets"][window] == list(OFFSETS[window]),
                "wrong calibration, encoder or window")
        model, norm, plan = load_policy(folder, window, mode, self.device, policy_sha256=policy_sha256)
        check_network(model, norm, mode)
        self.net, self.norm, self.plan = model, norm, plan
        self.key = window, mode, 0, policy_sha256

    @torch.inference_mode()
    def encode_batch(self, window, packets):
        require(packets and (self.key is None or self.key[0] == window), "window mismatch")
        for p in packets:
            validate_packet(window, **p)
        n = len(packets)
        state = common.condition(np.stack([p["state"] for p in packets]))
        q = torch.as_tensor(state, device=self.device)
        rgb = torch.as_tensor(np.concatenate([p["rgb"] for p in packets]), device=self.device)
        pads = torch.as_tensor(np.concatenate([p["touch"] for p in packets]), device=self.device)
        v = common.visual_tokens(self.vm, rgb.permute(0, 1, 4, 2, 3),
                                 np.arange(len(rgb)).reshape(n, -1), window)
        latent = []
        handle = self.ae.vq.encoder.register_forward_hook(lambda module, args, out: latent.append(out))
        try:
            z = tactile_tokens(self.ae, pads, np.arange(len(pads)).reshape(n, 32))
        finally:
            handle.remove()
        require(len(latent) == 1 and v.shape == (n, 64, 1024) and z.shape == (n, 16, 512)
                and v.dtype == z.dtype == torch.float16 and torch.isfinite(v).all()
                and torch.isfinite(z).all(), "frozen feature contract")
        content = latent[0].transpose(1, 2).reshape(n, 16, 64)
        require(torch.equal(content.half(), z[:, :, :64]), "finger or temporal content mismatch")
        self.last_stats = latent_stats(latent[0])
        return q, v, z

    def encode(self, window, *, state, rgb, touch):
        return self.encode_batch(window, [dict(state=state, rgb=rgb, touch=touch)])

    @torch.inference_mode()
    def predict(self, seed, t, **packet):
        from recog07_freeze_train import predict_native

        require(self.key is not None and type(seed) is int and type(t) is int and
                ((seed == VAL and t in TICKS) or
                 (seed in SCENES and 0 <= t < MAX_STEPS and t % 4 == 0)), "invalid request index")
        window, mode, _, _ = self.key
        q, video, touch = self.encode(window, **packet)
        eps = noise(0, TASK, seed, t).unsqueeze(0)
        self.noise_sha256 = sha_array(eps[0].numpy())
        calls = []

        def observe(module, args):
            require(module.fusion == mode and module.uses_tactile_query == (mode == "query")
                    and module.uses_tactile_residual == (mode == "parallel")
                    and args[1].shape == (1, 16, 512) and args[2].shape == (1, 64, 512),
                    "wrong CASR readout")
            calls.append(1)

        handle = self.net["casr"].register_forward_pre_hook(observe)
        try:
            action = predict_native(self.net, self.norm, q, video, touch, eps.to(self.device))
        finally:
            handle.remove()
        require(len(calls) == 20 and action.shape == (1, 16, 8)
                and action.dtype == torch.float32 and torch.isfinite(action).all(), "bad FM result")
        return action[0].cpu().numpy()


def error(x, reference):
    require(x.shape == reference.shape and np.isfinite(x).all() and np.isfinite(reference).all(),
            "invalid comparison")
    diff = x.astype("d") - reference
    norm = np.linalg.norm(reference.astype("d"))
    require(norm > 0, "empty reference features")
    return dict(max_abs=float(np.abs(diff).max()), rel_l2=float(np.linalg.norm(diff) / norm))


def tensor_arrays(features):
    return [x.detach().cpu().numpy() for x in features]


def preflight(worker, out, report):
    from recog07_freeze_train_data import read_observation

    rows = validation_rows(worker.root)
    report["windows"] = {}
    for window in WINDOWS:
        packets = packets_from_rows(rows, window)
        reference = [read_observation(worker.root, window, VAL, t) for t in TICKS]
        records = report["windows"][window] = []
        for t, p in zip(TICKS, reference):
            require(packet_hashes(packets[t]) == packet_hashes(p), "training/worker input differs")
            records.append(dict(t=t, input_sha256=packet_hashes(p),
                                rgb_indices=common.frames(t, window), touch_indices=common.history(t)))
        batch = tensor_arrays(worker.encode_batch(window, reference))
        singles = []
        for i, (t, record) in enumerate(zip(TICKS, records)):
            actual = tensor_arrays(worker.encode(window, **packets[t]))
            record["tactile_stats"] = worker.last_stats[0]
            independently_packed = tensor_arrays(worker.encode(window, **reference[i]))
            for x, y in zip(actual, independently_packed):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(actual[0][0], batch[0][i])
            record["exact"] = True
            for j, key in enumerate(("visual", "touch"), 1):
                record[key] = error(actual[j][0], batch[j][i])
                require(record[key]["rel_l2"] <= TOLERANCE[key], f"{key} batch disagreement")
            require(all(p["variance"] > 0 and p["nonzero"] > 0 for p in record["tactile_stats"]),
                    "empty tactile encoder content")
            singles.append(actual)
        with atomic_file(out / f"{window}.npz") as f:
            np.savez(f, ticks=TICKS, **{k: np.concatenate(x) for k, x in
                                        zip(("q", "video", "touch"), zip(*singles))})
    report["tolerance"] = TOLERANCE


def action_error(actual, ref):
    require(actual.shape == ref.shape == (16, 8) and np.isfinite(actual).all()
            and np.isfinite(ref).all(), "invalid action comparison")
    difference = np.abs(actual.astype("d") - ref)
    arm = float(difference[:, :7].max())
    grip = float(difference[:, 7].max())
    return dict(arm_rad=arm, gripper=grip, prefix_arm_rad=float(difference[:4, :7].max()),
                prefix_gripper=float(difference[:4, 7].max()), passed=arm <= .005 and grip <= .05)


@torch.inference_mode()
def deployment_check(worker, report):
    from openvitac_fm import sample
    from recog07_freeze_train_cache import load_sample, read_observation
    from train_tacmind import readout

    window, mode, _, policy_sha = worker.key
    folder = result_dir(worker.run, window, mode)
    receipt = read(folder / "completed.json")
    require(checksum(folder / "val.npz") == receipt["sha256"]["val.npz"], "changed validation output")
    with np.load(folder / "val.npz", allow_pickle=False) as val:
        require(set(val.files) == {"native", "ids", "target"}, "only native validation accepted")
        ids, target, pred = val["ids"], val["target"], val["native"]
    require(pred.shape == (4, 2318, 16, 8) and ids.shape == (2318, 2)
            and target.shape == pred.shape[1:], "wrong native validation dimensions")
    report.update(policy_sha256=policy_sha, train_receipt_sha256=checksum(folder / "completed.json"),
                  validation_sha256=receipt["sha256"]["val.npz"], rows=[])
    rows = validation_rows(worker.root)
    packets = packets_from_rows(rows, window)
    for t in TICKS:
        (i,) = np.flatnonzero((ids == [VAL, t]).all(1))
        s = load_sample(worker.run / "train/features", window, VAL, t)
        p = read_observation(worker.root, window, VAL, t)
        require(packet_hashes(p) == packet_hashes(packets[t]), "validation input mismatch")
        np.testing.assert_array_equal(target[i], rows[1][t:t+16])
        np.testing.assert_array_equal(s["y"], target[i])
        np.testing.assert_array_equal(s["q"], p["state"])
        q, v, z = worker.encode(window, **p)
        stats = dict(t=t, rgb_indices=common.frames(t, window), touch_indices=common.history(t),
                     input_sha256=packet_hashes(p), visual=error(v[0].cpu().numpy(), s["video"]),
                     touch=error(z[0].cpu().numpy(), s["touch"]))
        report["rows"].append(stats)
        # Re-derive the same singleton through the native, unmodified block-one FM sampler.
        c = common.normalize(q, worker.norm)
        eps = noise(0, TASK, VAL, t).unsqueeze(0).to(worker.device)
        latent = sample(readout(worker.net, z.float(), v), c, eps, 10)
        raw = common.denormalize(latent, worker.norm)[0].cpu().numpy()
        actual = worker.predict(VAL, t, **packets[t])
        stats.update(noise_sha256=worker.noise_sha256, condition_sha256=sha_array(c.cpu().numpy()),
                     prediction_sha256=sha_array(actual), tactile_stats=worker.last_stats[0],
                     singleton=action_error(actual, raw), validation=action_error(actual, pred[0, i]),
                     exact=bool(np.array_equal(actual, raw)))
        print("DEPLOY_CHECK", window, mode, t, stats["exact"], stats["validation"], flush=True)
    require(all(row["exact"] and row["validation"]["passed"]
                and all(row[k]["rel_l2"] <= limit for k, limit in TOLERANCE.items())
                for row in report["rows"]), "native/worker discrepancy outside frozen limits")


def check_path(run, window, mode, policy_sha256):
    require(window in WINDOWS and mode in MODES and valid_hash(policy_sha256), "bad model identity")
    return run / "rollout/deploy" / window / mode / "s0" / policy_sha256


def source_hashes():
    sources = [Path(__file__).resolve(), Path(common.__file__).resolve()]
    for name in ("tacmind_features", "tacmind_rollout", "train_tacmind", "openvitac_fm",
                 "recog07_freeze_train_data", "recog07_freeze_rollout_io"):
        sources.append(Path(sys.modules[name].__file__).resolve())
    require(all(p.parent == CODE / "scripts" for p in sources), "mixed deployment sources")
    return {p.name: checksum(p) for p in sources}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    operations = parser.add_subparsers(dest="op", required=True)
    pre = operations.add_parser("preflight", allow_abbrev=False)
    pre.add_argument("--out", required=True, type=Path)
    check = operations.add_parser("check", allow_abbrev=False)
    check.add_argument("--window", required=True, choices=WINDOWS)
    check.add_argument("--mode", required=True, choices=MODES)
    check.add_argument("--policy-sha256", required=True)
    for command in (pre, check):
        command.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    git = os.environ["CASR_GIT_REVISION"]
    require(run.name == PROJECT and valid_hash(git, 40), "invalid execution root or revision")
    out = (args.out if args.op == "preflight" else
           check_path(run, args.window, args.mode, args.policy_sha256))
    out.mkdir(parents=True, exist_ok=False)
    report = dict(task=TASK, git=git, episode=VAL, ticks=TICKS, started=now(), python=sys.executable,
                  torch=str(torch.__version__), resets=0, code=str(CODE))
    try:
        worker = Worker(run.parent, run)
        report.update(sensor=worker.sensor, source_sha256=source_hashes(), gpu=torch.cuda.get_device_name(0))
        if args.op == "preflight":
            preflight(worker, out, report)
        else:
            report.update(window=args.window, mode=args.mode, train_seed=0, policy_sha256=args.policy_sha256)
            worker.load(args.window, args.mode, policy_sha256=args.policy_sha256)
            deployment_check(worker, report)
        report.update(passed=True, finished=now(), sha256=hashes(out))
    except BaseException as exc:
        report.update(passed=False, error=f"{type(exc).__name__}: {exc}", finished=now(), sha256=hashes(out))
        publish(out / "failed.json", report)
        raise
    publish(out / "completed.json", report)
    print("WORKER_OK", out, checksum(out / "completed.json"), flush=True)


if __name__ == "__main__":
    main()
