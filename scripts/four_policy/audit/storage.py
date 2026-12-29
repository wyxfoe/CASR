"""Stream one private JSON line per registered FR3 file set on the storage host.

Standalone, standard library only. Use Python -B. No torch, unpickling, model or
dataset imports. All file names are fixed and relative to --root.
"""

import argparse
import hashlib
import json
import math
import pickletools
import struct
import zipfile
from pathlib import Path


def check(value, label):
    if not value:
        raise ValueError(label)


def fingerprint(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for buf in iter(lambda: src.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def flat(x):
    if isinstance(x, list):
        for v in x:
            yield from flat(v)
    else:
        yield x


def vt_buffers(weight, stats, dp):
    """Read only the JSON header and embedded normalization buffers as floats."""
    with weight.open("rb") as src:
        offset = struct.unpack("<Q", src.read(8))[0]
        check(0 < offset <= 16 << 20, "safetensors_header")
        header = json.loads(src.read(offset))
        start = src.tell()
        if dp:
            check("diffusion.rgb_encoder.backbone.0.weight" in header
                  and any(k.startswith("diffusion.unet.") for k in header), "shared_encoder")
        else:
            for name in ("rgb", "left", "right"):
                check(f"model.backbone.{name}.conv1.weight" in header, "ACT_encoder")
        buffers = {}
        for source, values in stats.items():
            prefix = ["normalize_inputs"] if source != "action" else ["normalize_targets", "unnormalize_outputs"]
            for component in ("mean", "std"):
                values_1d = list(flat(values[component]))
                check(len(values_1d) == (3 if ".images." in source else 8)
                      and all(math.isfinite(x) and (x > 0 or component == "mean") for x in values_1d),
                      "normalization_bounds")
                for group in prefix:
                    name = f"{group}.buffer_{source.replace('.', '_')}.{component}"
                    spec = header[name]
                    left, right = spec["data_offsets"]
                    check(spec["dtype"] == "F32" and math.prod(spec["shape"]) == len(values_1d)
                          and 0 <= left < right and right - left == 4 * len(values_1d), "buffer_size")
                    src.seek(start + left)
                    raw = src.read(right - left)
                    check(raw == struct.pack(f"<{len(values_1d)}f", *values_1d), "buffer_value")
                    buffers[name] = hashlib.sha256(raw).hexdigest()
        check(len(buffers) == 14, "normalization_keys")
        return fingerprint(buffers)


def vision_buffers(weight, meta):
    """Inspect zip members via pickle opcode *tokens*, never executing the pickle."""
    with zipfile.ZipFile(weight) as archive:
        pkl, = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        check(archive.getinfo(pkl).file_size < 2 << 20, "metadata_size")
        tokens = [arg for op, arg, _ in pickletools.genops(archive.read(pkl)) if op.name == "BINUNICODE"]
        check(tokens[:4] == ["task", meta["task"], "mode", "V"]
              and tokens[tokens.index("config_hash")+1] == meta["config_hash"]
              and "adaptive_v1" in tokens and "casr.attn_hist.q.weight" in tokens
              and not any(s.startswith(("casr.attn_f.", "casr.attn_q.")) for s in tokens), "vision_identity")
        hashes = {}
        for name in ("cm", "cs", "ym", "ys"):
            token = tokens[tokens.index(name, tokens.index("norm")) + 1]
            check(token.isdigit(), "storage_reference")
            part = pkl[:-len("data.pkl")] + "data/" + token
            check(archive.getinfo(part).file_size == 32, "normalization_size")
            data = archive.read(part)
            check(all(math.isfinite(v) and (v > 0 or name.endswith("m"))
                      for v in struct.unpack("<8f", data)), "normalization_bounds")
            hashes[name] = hashlib.sha256(data).hexdigest()
        check(hashes == meta["stats_sha256"], "vision_stats")
        return fingerprint(hashes)


def vt_config(folder, meta, method, seed):
    cfg = json.loads((folder / "config.json").read_text())
    spec, data = meta["config"], meta["data"]
    dp = method == "diffusion"
    keys = ["observation.images." + k for k in ("front", "wrist", "left", "right")]
    sensors = ["cam_front", "cam_high", "tactile_left", "tactile_right"]
    offsets = list(range(1, 17))
    check(meta["policy"] == spec["arm"] == cfg["type"] == method
          and meta["task"] == spec["task"] == data["task"] and spec["seed"] == seed
          and meta["config_sha256"] == fingerprint(spec) and meta["data_sha256"] == fingerprint(data),
          "VT_identity")
    check(spec["keys"] == keys and data["sensors"] == sensors
          and data["image_order"] == dict(zip(keys, sensors))
          and list(cfg["input_features"]) == ["observation.state", *keys]
          and cfg["input_features"]["observation.state"]["shape"] == [8]
          and all(cfg["input_features"][k]["shape"] == [3, 256, 256] for k in keys)
          and cfg["output_features"]["action"]["shape"] == [8]
          and cfg["normalization_mapping"] == dict(STATE="MEAN_STD", VISUAL="MEAN_STD", ACTION="MEAN_STD"),
          "sensors")
    check(spec["label_offsets"] == data["label"] == offsets and spec["horizon"] == 16
          and spec["validation_count"] == 16 and spec["prefix_start"] == 0 and spec["prefix"] is None
          and spec["units"] == "dit02 absolute action" and spec["state_dim"] == 8
          and spec["steps"] == 8000 and spec["batch"] == 128
          and spec["n_obs_steps"] == cfg["n_obs_steps"] == 1 + dp
          and spec["draw_count"] == (4 if dp else 1)
          and data["label_stats"].startswith("training windows only")
          and data["state_stats"].startswith("training decisions only"), "clock_and_stats")
    if dp:
        check(cfg["horizon"] == 16 and cfg["noise_scheduler_type"] == "DDIM"
              and cfg["num_train_timesteps"] == 100 and cfg["num_inference_steps"] == 20
              and cfg["clip_sample"] is False and cfg["use_separate_rgb_encoder_per_camera"] is False
              and spec["ema"] == "min(.9999,1-step**(-.75))", "DP_protocol")
    else:
        check(cfg["chunk_size"] == 16 and spec["sampling"] == "zero latent" and spec["ema"] is None,
              "ACT_protocol")
    return vt_buffers(folder / "model.safetensors", spec["stats"], dp)


def inspect(root, task, method, seed):
    vision = method == "V"
    batch = "adaptive_20261229_013742/train" if vision else "vt_baselines_20261228_173154/fr3/models"
    folder = root / batch / task / f"{method}_s{seed}"
    weight = "model.pt" if vision else "model.safetensors"
    config = "manifest.json" if vision else "config.json"
    log = "train.jsonl" if vision else "progress.jsonl"
    predictions = "predictions.npz" if vision else "val.npz"
    files = ["completed.json", "manifest.json", weight, "eval_val.json", predictions, log, "order.npy"]
    if not vision:
        files += ["config.json", "preflight.json", "trained.json"]
    record = dict(task=task, method=method, seed=seed, directory=str(folder), weight=weight,
                  config=config, sha256={}, missing=[], errors=[])
    for name in files:
        path = folder / name
        if not path.resolve().is_relative_to(root) or not path.is_file():
            record["missing"].append(name)
            continue
        try:
            record["sha256"][name] = file_hash(path)
        except OSError:
            record["errors"].append("unreadable_" + name)
    if record["missing"] or record["errors"]:
        return record
    try:
        meta, final, score = (json.loads((folder / name).read_text())
                              for name in ("manifest.json", "completed.json", "eval_val.json"))
        for name in files[1:]:
            if final["sha256"][name] != record["sha256"][name]:
                record["errors"].append("digest_" + name)
        check(final["steps"] == 8000 and meta["seed"] == seed and meta["task"] == task
              and json.loads((folder / log).read_text().splitlines()[-1])["step"] == 8000, "training")
        if vision:
            check(meta["mode"] == final["mode"] == method and final["seed"] == seed
                  and meta["architecture"] == "adaptive_v1" and meta["observation"] == "native"
                  and meta["draws"] == 4 and meta["midpoint"] == 10 and meta["cond_dim"] == 8
                  and meta["horizon"] == 16 and meta["steps"] == final["optimizer_steps"] == 8000
                  and meta["batch"] == 128 and meta["stats_sha256"] == final["stats_sha256"]
                  and meta["config_hash"] == final["config_hash"] and meta["split_sha256"] == final["split_sha256"],
                  "adaptive_config")
            norm = vision_buffers(folder / weight, meta)
            split, order, cfg = meta["split_sha256"], final["streams"]["order"], meta["config_hash"]
        else:
            norm = vt_config(folder, meta, method, seed)
            split, order, cfg = meta["data"]["split_sha256"], meta["order_sha256"], meta["config_sha256"]
            check(final["order_sha256"] == order and score["task"] == task and score["policy"] == method
                  and score["seed"] == seed, "validation_identity")
        summary = {k: score[k] for k in ("joint_rmse_mrad", "gripper_rmse", "draws", "windows",
                                         "joint_sse_rad2", "joint_count", "gripper_sse", "gripper_count")
                   if k in score}
        record.update(normalization_sha256=norm, split_sha256=split, config_sha256=cfg,
                      order_digest=order, git=meta["git"], train=meta["train"], val=meta["val"], metrics=summary)
    except (KeyError, ValueError, IndexError, TypeError, OSError, struct.error, zipfile.BadZipFile) as error:
        # Never relay arbitrary archive or exception contents from a private host.
        record["errors"].append(str(error) if type(error) is ValueError and str(error).isidentifier()
                                else type(error).__name__)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    for subtask in ("cap", "draw", "dispense", "gauze"):
        for arm in ("act", "diffusion", "V"):
            for s in range(3):
                print(json.dumps(inspect(args.root.resolve(strict=True), subtask, arm, s),
                                 sort_keys=True, allow_nan=False), flush=True)
