"""One sealed FM checkpoint and one ordered set of development scenes on inherited FDs 3/4."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
from pathlib import Path
import sys
import time

import numpy as np
import torch

from campaign_shared import FINGER, ORDER, read_job, select_condition, standardize
from casr_stdio import Channel
from eval_univtac import policy_block, policy_input
from fm_vision_probe import THRESHOLD, dump, host, integrate, read, save
from openvitac_fm import condition, statistics
from openvitac_native_worker import valid_history
from openvitac_policy import sim_state
from openvitac_readout import build_readout
from openvitac_transfer import receive, send
from tacmind_features import calibrate, encoders, frames, history, jepa_sha, tactile_tokens, visual_tokens
from tacmind_rollout import checksum, require
from train_openvitac_native import TOK, native_windows
from train_tacmind import noise, readout
from train_univtac import fingerprints, policy_spec
from uni_eval_protocol import accept, binary, end_id, identity, implementation, match, packet_name
from univtac_data import TASK, H, EXEC, SEEDS, MODES, REV, aligned, episode, protocol


def check_checkpoint(folder, job):
    stamp = read(folder / "completed.json")
    files = stamp["sha256"]
    require(stamp["order"] == ORDER and files["policy.pt"] == job["checkpoint_sha256"]
            and {"policy.pt", "val.npz", "manifest.json", "progress.jsonl",
                 "eval_val.json", "metrics_dim.json"} <= files.keys(), "model receipt mismatch")
    for k, v in files.items():
        require(Path(k).name == k and checksum(folder / k) == v, "changed model file " + k)
    return files


def original(root, folder, job, device):
    mode = job["mode"]
    require(job["schema"] == "S1" and mode in MODES[1:], "unexpected historical model")
    ck = torch.load(folder / "policy.pt", map_location="cpu", weights_only=True)
    spec = policy_spec(root / "cache" / TASK, TASK, mode, 0)
    manifest = read(folder / "manifest.json")
    require(ck["spec"] == spec and all(manifest[k] == v for k, v in spec.items())
            and manifest["train"] == 515 and manifest["val"] == 65, "changed training contract")
    model = build_readout(mode, 32, device)
    model.load_state_dict(ck["state"], strict=True)
    return model.eval(), {k: v.to(device) for k, v in ck["norm"].items()}


def reference_norm(cache, meta, schema):
    """Derive the deployment normalizer only from the 16 sealed training entries."""
    cs, ys = [], []
    for name in meta["spec"]["train"]:
        p = cache / (name + ".npz")
        require(checksum(p) == meta["files"][p.name], "training cache mismatch")
        with np.load(p) as f:
            cs.append(f["cond"])
            ys.append(f["target"])
    raw = np.concatenate(cs)
    require(raw.shape == (515, 32) and len(cs) == 16, "bad training split")
    return statistics(select_condition(raw, schema), np.concatenate(ys))


def check_model(model, norm, job):
    mode = job["mode"]
    m, net = model["casr"], model["net"]
    require(not model.training and not m.training and not net.training and m.fusion == mode
            and m.uses_tactile_query == (mode in ("query", "hybrid"))
            and m.uses_tactile_residual == (mode in ("parallel", "hybrid"))
            and net.cond_embed.in_features == job["cond_dim"] and len(net.transformer_blocks) == 4,
            "wrong fusion, input width or backbone")
    for k, n in (("cm", job["cond_dim"]), ("cs", job["cond_dim"]), ("ym", 8), ("ys", 8)):
        a = norm[k]
        require(a.shape == (n,) and a.dtype == torch.float32 and torch.isfinite(a).all()
                and (k not in ("cs", "ys") or (a > 0).all()), "bad normalizer " + k)


def load(root, job, candidate, device):
    cache = root / "cache" / TASK
    meta = read(cache / "complete.json")
    require(meta["spec"] == protocol(root) and meta["official"] == REV and meta["source"] == fingerprints()
            and meta["tok"] == checksum(TOK) and meta["jepa"] == jepa_sha()
            and checksum(cache / "sensor.npz") == meta["files"]["sensor.npz"], "changed encoders or data")
    require((candidate is None) == (job["schema"] == "S1"), "wrong candidate argument")
    folder = candidate or root / "policy" / TASK / (job["mode"] + "_s0")
    files = check_checkpoint(folder, job)
    vm, ae = encoders(TOK, device)
    with np.load(cache / "sensor.npz") as f:
        calibrate(ae, f["rest"], f["scale"])
    if job["schema"] == "S1":
        model, norm = original(root, folder, job, device)
    else:
        from uni_state_load import load_candidate
        model, norm = load_candidate(root, folder, job["schema"], job["checkpoint_sha256"], device)
    check_model(model, norm, job)
    for k, v in reference_norm(cache, meta, job["schema"]).items():
        np.testing.assert_array_equal(host(norm[k]), v)
    return model, norm, vm, ae, folder, files, meta


class Route:
    """Read-only hooks. Identify both uses of the actual tactile readout by their call sites."""
    def __init__(self, model, x):
        self.model, self.x = model, x
        self.stack = ExitStack()
        self.calls, self.rows = [], []
        self.stage = None

    def __enter__(self):
        m, net = self.model["casr"], self.model["net"]

        def observe(layer, fn):
            self.stack.callback(layer.register_forward_hook(fn).remove)

        def start(_, args, out):
            require(args[0] is self.x, "different global condition")
            self.calls.append("condition")

        def block(_, args, out):
            self.calls.append("block1")
            self.block1 = out

        def hidden(_, args, out):
            require(args[0] is self.block1, "readout not at block1")
            self.hn = out
            self.q = self.r = None
            self.stage = "query"

        def drop(_, args, out):
            if self.stage == "query":
                self.q = out
            elif self.stage == "residual":
                self.r = out

        def query(_, args, out):
            self.before = args[0]
            self.stage = "residual"

        def ff(_, args, out):
            self.stage = "ff"

        def end(_, args, out):
            self.calls.append("casr")
            require((self.q is not None) == m.uses_tactile_query
                    and (self.r is not None) == m.uses_tactile_residual, "wrong tactile route")
            if self.q is not None and self.r is not None:
                require(self.q is self.r, "inconsistent tactile evidence")
            expected = self.hn if self.q is None else self.hn + self.q
            self.rows.append(torch.stack([(self.before - self.hn).norm(),
                             (self.r * m.tac_gate).norm() if self.r is not None else out.new_zeros(()),
                             out.norm(), (expected - self.before).abs().max()]))

        def finish(_, args, out):
            self.calls.append("velocity")

        observe(net.cond_embed, start)
        observe(net.transformer_blocks[0], block)
        observe(m.norm_h, hidden)
        observe(m.drop, drop)
        observe(m.norm_q, query)
        observe(m.norm_out, ff)
        observe(m, end)
        observe(net, finish)
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def record(self):
        require(self.calls == ["condition", "block1", "casr", "velocity"] * 20, "wrong FM call path")
        rows = host(torch.stack(self.rows))
        m = self.model["casr"]
        require(np.isfinite(rows).all() and (rows[:, 3] == 0).all() and (rows[:, 2] > 0).all()
                and ((rows[:, 0] > 0) == m.uses_tactile_query).all()
                and ((rows[:, 1] > 0) == m.uses_tactile_residual).all(), "inactive or invalid route")
        return dict(query_delta_l2=rows[:, 0], direct_l2=rows[:, 1], casr_l2=rows[:, 2],
                    query_sum_error=rows[:, 3], tac_gate=host(m.tac_gate))


def conditions(raw, norm, schema, native=False):
    selected = select_condition(raw, schema)
    x0 = (selected - norm["cm"]) / norm["cs"]
    x = standardize(raw, norm, "S0" if native and schema == "S1" else schema)
    effective = selected.clone()
    if schema == "S1" and not native:
        idx = list(FINGER)
        effective[:, idx] = torch.where(x0[:, idx].abs() > THRESHOLD, 0., selected[:, idx])
    require(torch.equal(x, (effective - norm["cm"]) / norm["cs"]), "changed condition mapping")
    return x0, x, effective


@torch.inference_mode()
def request(model, norm, vm, ae, job, scene, t, packet, native=False):
    valid_history(**packet)
    dev = norm["cm"].device
    start = time.perf_counter()
    c = condition(np.stack([sim_state(q) for q in packet["state"]]))
    raw = torch.as_tensor(c[None], device=dev)
    x0, x, effective = conditions(raw, norm, job["schema"], native)
    if t == 0 or job["schema"] != "S1":
        require(torch.equal(x0, x), "unexpected state intervention")
    images = torch.as_tensor(packet["rgb"], device=dev).permute(0, 1, 4, 2, 3)
    vis = visual_tokens(vm, images, np.arange(4)[None])
    tact = tactile_tokens(ae, torch.as_tensor(packet["touch"], device=dev), np.arange(32)[None])
    flow = readout(model, tact.float(), vis)
    eps = noise(0, TASK, scene, t).to(dev)[None]
    with Route(model, x) as route:
        result = integrate(flow, x, eps, norm, track=t <= 16)
    ms = 1000 * (time.perf_counter() - start)
    full, prefix = policy_block({"target": result["physical"]}, job["mode"])
    np.testing.assert_array_equal(prefix, full[:EXEC])
    return dict(**packet, condition=host(raw), effective=host(effective), x=host(x), x_native=host(x0),
                vis=host(vis), tact=host(tact), eps=host(eps), prefix=prefix, compute_ms=ms,
                **route.record(), **result)


def validation_packet(q, rgb, pad, mode, t):
    window = deque(tuple(z[i] for z in (q, rgb, pad)) for i in history(t))
    idx, packet = policy_input(window, mode)
    require(MODES[idx] == mode, "wrong mode")
    np.testing.assert_array_equal(packet["state"], q[history(t, 9)])
    np.testing.assert_array_equal(packet["rgb"], rgb[frames(t)])
    np.testing.assert_array_equal(packet["touch"], pad[history(t)])
    return packet


def preflight(root, job, bundle, out):
    model, norm, vm, ae, folder, _, meta = bundle
    key = meta["spec"]["val"][0]
    val = meta["spec"]["files"][key]
    q, rgb, pad = episode(root, val)
    c, y = native_windows(*aligned(q))
    p = root / "cache" / TASK / (key + ".npz")
    require(checksum(p) == meta["files"][p.name], "validation cache mismatch")
    errors, files = [], {}
    with np.load(p) as cache, np.load(folder / "val.npz") as z:
        np.testing.assert_array_equal(cache["cond"], c)
        np.testing.assert_array_equal(cache["target"], y)
        for t in (0, 8, 16):
            ix, = np.flatnonzero((z["ids"] == [val["seed"], t]).all(1))
            np.testing.assert_array_equal(z["target"][ix], y[t])
            np.testing.assert_allclose(y[t, :, 7] * .04, q[t+1:t+1+H, 7], atol=1e-8)
            packet = validation_packet(q, rgb, pad, job["mode"], t)
            a = request(model, norm, vm, ae, job, val["seed"], t, packet, native=True)
            np.testing.assert_array_equal(a["condition"][0], c[t])
            ref = z["native"][0, ix]
            pred = a["output"][0]
            np.testing.assert_allclose(pred, ref, rtol=.01, atol=.005)
            error = abs(pred - ref)
            errors.append([float(error[:, :7].max()), float(error[:, 7].max() * .04)])
            f = out / f'{job["job_id"]}_val_{val["seed"]}_{t:03d}.npz'
            dump(f, **a, label=y[t], reference=ref)
            files[f.name] = checksum(f)
    print("CHECK", job["job_id"], val["seed"], errors, flush=True)
    return errors, files


def serve(ch, job, bundle, out, meta, peer):
    model, norm, vm, ae = bundle[:4]
    send(ch, **peer, checks=np.asarray(meta["preflight"]))
    for scene in SEEDS:
        k = f'{scene}_{job["mode"]}'
        receipts = {}
        while True:
            header = receive(ch)
            if "end" in header:
                match(header, end_id(job, scene, len(receipts)))
                break
            t = len(receipts) * EXEC
            packet = accept(header, receive(ch), job, scene, t)
            a = request(model, norm, vm, ae, job, scene, t, packet)
            f = out / packet_name(job, scene, t)
            dump(f, **a, **header)
            receipts[f.name] = dict(sha256=checksum(f), weights=job["checkpoint_sha256"])
            send(ch, **header)
            send(ch, target=a["physical"])
        p = out / f'{job["job_id"]}_{k}.json'
        save(p, dict(job=job, scene=scene, receipts=receipts))
        meta["episodes"][k] = checksum(p)
        meta["receipts"].update(receipts)
        send(ch, **header, receipt=binary(meta["episodes"][k]))
        print("SEALED", job["job_id"], k, len(receipts), flush=True)
    require(not receive(ch), "expected end of stream")
    count = len(meta["receipts"])
    save(out / "inputs.json", meta)
    sha = checksum(out / "inputs.json")
    send(ch, **peer, calls=count, packet_sha=binary(sha))
    print("WORKER_COMPLETE", count, sha, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "job", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    job = read_job(args.job)
    code = implementation(job)
    peer = identity(job, args.archive, code)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda:0")
    require(torch.cuda.device_count() == 1, "expected one assigned device")
    bundle = load(args.root, job, args.candidate, dev)
    model, norm, _, _, folder, files, record = bundle
    checks, val_files = preflight(args.root, job, bundle, args.out)
    meta = dict(job=job, archive=args.archive, implementation=code, source="lossless",
                device=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                precision=torch.get_float32_matmul_precision(), argv=sys.argv, preflight=checks,
                validation=val_files, cache=checksum(args.root / "cache" / TASK / "complete.json"),
                completed=checksum(folder / "completed.json"), weights=files,
                norm={k: host(v).tolist() for k, v in norm.items()}, cache_revision=record["git"],
                params=sum(v.numel() for v in model.parameters()), fusion=model["casr"].fusion,
                cond_dim=model["net"].cond_embed.in_features, receipts={}, episodes={})
    save(args.out / "preflight.json", meta)
    serve(Channel(timeout=2400), job, bundle, args.out, meta, peer)


if __name__ == "__main__":
    main()
