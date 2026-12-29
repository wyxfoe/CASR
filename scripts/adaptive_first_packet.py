"""Check t=0 packet equality separately from physical reset and matched noise.

The portable check consumes only digests and sealed reset/episode records.
Optionally reconstruct the four locally retained first packets from raw images.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from adaptive_audit.core import Evidence, TM, UNI, SCENES, SEEDS, MODES, array_sha, check, is_hash, matches, local, sha
from adaptive_live import bit, rows, table
from adaptive_publication import md

INPUTS = ["state", "rgb", "touch", "length"]
HASHES = ("state", "rgb", "touch", "noise", "predicted")
KEY = ("queue", "scene", "seed", "mode")
DISPLAY = ("NF-V", "NF-Full", "Full-DPX", "Full-D", "Full-V", "D-V")
NAMES = dict(zip(HASHES, ("本体", "双视角", "双指", "噪声", "动作块")))


def identity(r):
    task = TM if r["queue"] in ("T1", "T2") else UNI
    check(r["task"] == task and r["queue"] in SCENES and r["mode"] in MODES[task]
          and r["scene"] in map(str, SCENES[r["queue"]]) and r["seed"] in map(str, SEEDS), "unknown trial")
    return tuple(r[f] for f in KEY)


def extract(root, r):
    _, scene, seed, mode = identity(r)
    tac = r["task"] == TM
    ev = Evidence(root / "rollout" / r["task"] / f"{mode}_s{seed}" / scene)
    done = ev.seal("sha256" if tac else "hashes")
    check(ev.checked["completed.json"] == r["receipt_sha256"], "receipt checksum")
    label = dict(task=r["task"], mode=mode, seed=int(seed), scene=int(scene),
                 checkpoint_sha256=r["checkpoint_sha256"], revision=r["revision"])
    matches(done, dict(**label, steps=int(r["steps"]), success=bool(bit(r["success"]))), "receipt")
    z = ev.arrays("trajectory.npz")
    check(ev.checked["trajectory.npz"] == r["trajectory_sha256"], "trajectory checksum")
    if tac:
        first = ev.json("requests.json")[0]
        p = ev.arrays("plans.npz")
        noise, prediction = p["noise"][0], p["target"][0]
        check(np.array_equal(z["predicted_chunks"][0], prediction), "first prediction")
        matches(first, dict(**label, t=0, current_indices=[0]*4, length=0, uses_touch=mode!="V",
                            rgb_indices=[0]*17, touch_indices=[0]*32, prediction_sha256=array_sha(prediction),
                            noise_sha256=array_sha(noise)), "first request")
        inputs = first["input_sha256"]
        state = z["joints"][0]
    else:
        session = ev.json("claimed.json")["session"]
        matches(session, dict(input_sha256_order=INPUTS, prefix=8, clock_hz=60), "U1 session")
        check(z["t"][0] == z["length"][0] == 0 and not z["rgb_idx"][0].any()
              and not z["touch_idx"][0].any(), "pre-move request clock")
        inputs = dict(zip(INPUTS, (h.decode() for h in z["input_sha256"][0]), strict=True))
        state, noise, prediction = z["state"][0], z["noise"][0], z["predicted"][0]
    matches(inputs, dict(length=array_sha(np.int64(0)), state=array_sha(state)), "first inputs")
    check(noise.shape == prediction.shape == (16, 8) and np.isfinite([noise, prediction]).all(),
          "invalid planning block")
    return {k:r[k] for k in KEY + ("receipt_sha256", "checkpoint_sha256")} | dict(
        state=inputs["state"], rgb=inputs["rgb"], touch=inputs["touch"],
        noise=array_sha(noise), predicted=array_sha(prediction))


def compare(episodes, packets, resets):
    by_key = {identity(r):r for r in episodes}
    check(len(by_key) == len(episodes) == len(packets), "packet count")
    seen = {}
    for record in packets:
        k = tuple(record[f] for f in KEY)
        check(k in by_key and k not in seen and all(is_hash(record.get(f)) for f in HASHES), "bad first input")
        for field in ("receipt_sha256", "checkpoint_sha256"):
            check(record[field] == by_key[k][field] and is_hash(record[field]), field)
        seen[k] = record
    details = []
    used = set()
    for item in resets:
        base = tuple(item[f] for f in KEY[:-1])
        left, right = sorted((item["a"], item["b"]))
        check(left != right and (base, left, right) not in used, "repeated pair")
        used.add((base, left, right))
        x, y = (seen[(*base,m)] for m in (left, right))
        check(x["noise"] == y["noise"] and int(item["matched_plans"]) > 0, "unmatched initial noise")
        check(x["checkpoint_sha256"] != y["checkpoint_sha256"], "duplicate policy")
        details.append(dict(zip(KEY[:-1], base), a=left, b=right, physical=bit(item["matches_reset"]),
                            **{k:int(x[k] == y[k]) for k in HASHES}))
    counts = defaultdict(int)
    for key in seen:
        counts[key[:3]] += 1
    check(len(details) == sum(n*(n-1)//2 for n in counts.values()), "missing reset pairs")
    return details


def summarize(details):
    summary = []
    for q in ("T2","T1","U1"):
        for contrast in DISPLAY:
            pair = set(contrast.split("-"))
            group = [r for r in details if r["queue"] == q and {r["a"], r["b"]} == pair]
            if group:
                summary.append(dict(queue=q, contrast=contrast, n=len(group),
                                    **{k:sum(r[k] for r in group) for k in ("physical",*HASHES)}))
    return summary


def pixels(root, packets):
    """Measure byte differences only on the preassigned first two trials per platform."""
    import zipfile
    import cv2

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    selected = {tuple(r[k] for k in KEY):r for r in packets}
    result = []
    for q, task, scene in (("T1", TM, "9000"), ("U1", UNI, "8801")):
        sensors = []
        for m in ("Full", "D"):
            record = selected[q, scene, "0", m]
            folder = root / "rollout" / task / (m+"_s0") / scene
            ev = Evidence(folder)
            ev.seal("sha256" if task == TM else "hashes")
            check(ev.checked["completed.json"] == record["receipt_sha256"], "pilot receipt")
            if task == TM:
                raw = []
                digests = ev.json("frames.json")[0]["sha256"]
                for i, name in enumerate(("agentview","wristview","gsmini_left","gsmini_right")):
                    path = local(folder/"raw"/(name+".rgb"))
                    dims = (448,448,3) if i < 2 else (240,320,3)
                    frame = np.memmap(path, dtype=np.uint8, mode="r", shape=dims)
                    check(array_sha(frame) == digests[name], "unverified RGB frame")
                    raw.append(frame)
            else:
                path = local(folder/"rgb.zip")
                check(sha(path) == ev.declared["rgb.zip"], "unverified PNG archive")
                with zipfile.ZipFile(path) as archive:
                    raw = [cv2.cvtColor(cv2.imdecode(np.frombuffer(archive.read(f"0000/{k}.png"), "u1"),
                                                     cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                           for k in ("head","wrist","left_tactile","right_tactile")]
            views = np.stack([cv2.resize(x, (256,256), interpolation=cv2.INTER_AREA) for x in raw[:2]])
            pads = np.stack([cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (16,28),
                                        interpolation=cv2.INTER_AREA) for x in raw[2:]])
            check(array_sha(np.repeat(views[None], 17, axis=0)) == record["rgb"] and
                  array_sha(np.repeat(pads[None], 32, axis=0)) == record["touch"], "first packet reconstruction")
            sensors.append([*views, *pads])
        for label, x, y in zip(("external","wrist","left","right"), *sensors, strict=True):
            d = np.abs(x.astype(np.int16)-y)
            result.append(dict(queue=q, scene=scene, seed=0, a="Full", b="D", input=label,
                               values=d.size, unequal=np.count_nonzero(d), mae=d.mean(),
                               p95_abs=np.percentile(d,95), max_abs=d.max()))
    return result


def run(data, out, root=None, source=None, pixel_export=None):
    episodes = rows(data/"episodes.csv")
    packets = ([extract(root.resolve(strict=True), r) for r in episodes] if root else rows(source))
    details = compare(episodes, packets, rows(data/"reset_differences.csv"))
    counts = summarize(details)
    if pixel_export is not None:
        check(root is not None, "raw pixels require the run directory")
        table(pixel_export, pixels(root.resolve(strict=True), packets))
    out.mkdir(parents=True, exist_ok=False)
    table(out/"inputs.csv", packets)
    table(out/"pairs.csv", details)
    table(out/"summary.csv", counts)
    audit = md(["组别","策略","对数","严格复位",*NAMES.values()], [list(r.values()) for r in counts])
    (out/"README.md").write_text(
        "# 初态与首次请求的逐项匹配\n\n"
        "表中每格是同一场景、同一训练种子内匹配的对数。严格复位沿用冻结的物理状态判据。"
        "其余列比较控制步 0 的数组摘要，要求逐字节相同。不同摘要只能说明输入有差异，无法判断差异幅度。"
        "双指列是客户端筛选前的触觉包，不能由此认为 V 读取了触觉。动作块为整段 16 步预测。\n\n"
        +audit+"\n\n即便物理状态相同，也应单独检查相机观测。"
        "首个请求没有有效视觉历史，NF 的触觉路径关闭。NF 与 V 使用不同的训练权重，首块动作差异不能归因为触觉。"
        "本表只补充输入审查，不改变样本资格、主比较或官方评分。"
        "\n\n[逐场摘要](inputs.csv) · [全部跨模式配对](pairs.csv) · [所列对照的匹配数](summary.csv)\n",
        encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pilot-csv", type=Path, help="local first-packet pixel differences for Full/D")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path)
    mode.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    run(args.data, args.out, args.run, args.inputs, args.pilot_csv)
