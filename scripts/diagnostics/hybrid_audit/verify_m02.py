"""Trace M02's original native input against its later stored full features. No swaps."""
from __future__ import annotations
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from archive import MODES, OV, checksum, load, require, save, sha, table
from run_probe import build_readout, provenance, read_inputs, sample, strict_checkpoint
from casr_crossed_data import STEPS, encode_video
from eval_casr_challenge import Frozen, load_challenge
from history import historic_paired
from sim_touch_codes import make_model, token_positions
from tacloop.video_memory import VideoMemory
from train_casr_crossed import conditioning, eval_noise


def difference(x, y):
    require(x.shape == y.shape, "different feature shapes")
    delta = x.astype("d")-y
    return dict(elements=int(x.size), maximum=float(abs(delta).max()), unequal=int((delta != 0).sum()),
                relative=float(np.linalg.norm(delta)/np.linalg.norm(y.astype("d"))))


@torch.inference_mode()
def replay(model, norm, c, video, touch):
    """Only the original native branch from eval_casr_challenge.py."""
    cond = (torch.as_tensor(c, device="cuda")-norm["cm"])/norm["cs"]
    data = dict(cond=cond.repeat_interleave(STEPS, dim=0), video=video,
                touch=touch.repeat_interleave(STEPS, dim=0))
    idx = torch.arange(len(c), device="cuda")*STEPS
    noise = eval_noise(len(c)*STEPS, torch.device("cuda"), 0)[::STEPS]
    state, v = conditioning(model, "block1", data, idx, "native")
    return (sample(v, state, noise, 10)*norm["ys"]+norm["ym"]).cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--dest", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--uuid", required=True)
    a = p.parse_args()
    require(torch.cuda.device_count() == 1 and a.uuid.removeprefix("GPU-") ==
            str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-"), "locked GPU only")
    torch.set_float32_matmul_precision("high")
    base = a.weights/OV
    d = base/"challenge_1222b"
    ledger = load(d/"memory_cache/complete.json")
    original = base/"weight_v1/models/factorial/cache"
    checksum(original/"complete.json", ledger["original"])
    checksum(original/"features.npz", load(original/"complete.json")["features"])
    data, models = read_inputs(a.out/"shared/m02", "cuda")
    with np.load(original/"features.npz") as rec:
        frozen = SimpleNamespace(device=torch.device("cuda"), pos=token_positions("cuda"),
                                 rest=torch.as_tensor(rec["rest"], device="cuda"), scale=float(rec["scale"]))
    clips, c, y, pads, visible, checks = load_challenge(d/"expert")
    require(checks == ledger["extra"] and visible == ledger["visible"], "unmatched episode hashes")
    np.testing.assert_array_equal(c, data["cond"].cpu().numpy())
    np.testing.assert_array_equal(y, data["y"].cpu().numpy())
    memory = VideoMemory(t_slots=2).cuda().eval()
    video = torch.cat([encode_video(memory, group, "cuda") for group in np.array_split(clips, len(clips)//2)])
    checks = {"video": difference(video.repeat_interleave(2, 0).cpu().numpy(), data["video"].cpu().numpy())}
    del memory
    rows = []
    pred_dir = d/"offline01"
    meta = load(pred_dir/"complete.json")
    for seed in range(3):
        f = base.parent/"vq_multitask_v1/encoders/shared"/f"s{seed}/ae.pt"
        checksum(f, ledger["encoders"][str(seed)])
        ck = torch.load(f, map_location="cpu", weights_only=True)
        frozen.ae = make_model(frozen.device)
        for k, m in frozen.ae.items():
            m.load_state_dict(ck[k], strict=True)
        frozen.ae.eval().requires_grad_(False)
        z = Frozen.touch(frozen, pads)
        with np.load(a.out/"shared/m02/features.npz") as features:
            checks[f"touch_s{seed}"] = difference(z.cpu().numpy(), features[f"touch_s{seed}"])
        for mode in MODES:
            key = f"{mode}_s{seed}"
            model = build_readout(mode, 32, "cuda")
            provenance(models[key]["manifest"])
            strict_checkpoint(model, models[key], a.weights, data)
            path = pred_dir/(key+".npz")
            checksum(path, meta["arrays"][key])
            with np.load(path) as log:
                target = log["native"][0]
            result = replay(model, data, c, video, z)
            diff = np.abs(target.astype("d")-result)
            before = historic_paired(target[None], y)
            after = historic_paired(result[None], y)
            rows.append(dict(mode=mode, seed=seed, draw=0, decisions=len(y),
                             max_arm_mrad=float(diff[:, :, :7].max()*1000), max_grip=float(diff[:, :, 7].max()),
                             changed_pairs=int((before != after).sum()), pairs=before.size))
            del model
    save(a.dest/"sensor_checks.json", dict(sha256=sha(__file__), uuid=a.uuid, inputs=checks))
    table(a.dest/"native.csv", rows)
    print(checks, "Max arm deviation", max(r["max_arm_mrad"] for r in rows))


if __name__ == "__main__":
    main()
