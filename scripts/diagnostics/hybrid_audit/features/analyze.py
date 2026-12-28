r"""Read B's NumPy columns and the master's windows.csv on CPU.

Full audit for the master directory, one entry per task, mode and training seed

    python analyze.py --root AUDIT --label primary --out NEW_REPORT

A single task and training seed

    python analyze.py --windows windows.csv --task draw --seed 0 \
        --run hybrid hybrid_s0.npz --run parallel parallel_s0.npz --out report

The input NPZ contains each probe key over [tau,window] or [window,tau],
optionally flattened in that order, with a trailing axis of 16 for curves.
The row order within each tau is that of windows.csv. A common key prefix
can be passed with --prefix. The dictionary API accepts NumPy arrays too.

Summaries keep original runs, training seeds, splits and flow times separate.
For each available contrast, subtract matched windows *before* averaging.
The C-matched validation rows are a subset of full validation. Phase labels
are supplied offline by the caller. No phase is inferred from attention.
All windows use draw 0. Values describe the standardized velocity objective
and internal activations. They do not measure closed-loop success or causality.
"""

import argparse
import csv
import hashlib
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np


PRIMARY = ("draw", "dispense", "recog07")
PRIMARY_PROBE_SHA256 = "ff688718aceba59c0b84b2982fc0d6bae24590c60d804d5ac590c4e842bf7255"
TAU = (0., .25, .5, .75, 1.)
ROUTES = {"vision": (0, 0), "parallel": (0, 1), "query": (1, 0), "hybrid": (1, 1)}
CONTRASTS = (("hybrid", "parallel"), ("hybrid", "query"), ("query", "vision"),
             ("parallel", "vision"))
FEATURES = {
    "h": "原生注入位置的动作隐状态 H",
    "hn": "动作归一化 norm_h(H)",
    "t": "触觉注意力读出 T，Vision 计算后丢弃，导出缺失",
    "q_pre": "norm_q 的输入，Query 和 Hybrid 为 hn+T，其他为 hn",
    "q": "norm_q(q_pre)，视频查询投影前",
    "q_vid": "q_vid(q)，视频注意力实际使用的查询",
    "rv": "视频注意力读出 R_v",
    "gate_t": "直接残差 gate×T，仅 Parallel 和 Hybrid",
    "y": "norm_out 前的 Y，直接残差启用时为 R_v+gate×T，其他为 R_v",
    "yn": "归一化 norm_out(Y)",
    "ff": "前馈输出 FF(yn)",
    "y_ff": "投影前的 Y+FF",
    "evidence": "CASR 输出证据 out(Y+FF)",
    "injected": "下一层实际收到的 H+evidence",
}
DIRECT = {
    "fm_mse": "归一化速度预测与 x1−noise 的逐窗均方误差，覆盖 16×8",
    "fm_joint_mse": "速度目标前七轴的均方误差，覆盖 16×7",
    "fm_grip_mse": "速度目标第八轴夹爪的均方误差，覆盖 16×1",
    "flow_tau": "直线流匹配时间 τ，0 为噪声端，1 为目标端",
    "read_after_block1": "实际读出位置，1 为第一块后，0 为输入投影后",
    "uses_tactile_query": "当前模式是否将触觉读出加入查询，1 启用，0 关闭",
    "uses_tactile_residual": "当前模式是否将触觉读出加入直接残差，1 启用，0 关闭",
    "gate": "当前权重中的有符号标量 tac_gate，仅直接通路启用时报告",
}
ATTENTION = {
    "entropy": "地址分布的 Shannon 熵，单位 nat",
    "entropy_norm": "熵除以 log(地址数)",
    "eff_tokens": "有效地址数 exp(熵)，先逐头逐动作位取指数",
    "top1": "概率最大地址的质量",
    "top4": "概率最大的四个地址质量之和",
    "hhi": "集中度，各地址概率平方和",
    "slot_tv": "各动作位与同头 16 位均值分布的总变差距离",
    "adj_tv": "15 对相邻动作位分布的平均总变差距离",
    "first_last_tv": "首末动作位分布的总变差距离",
    "slot_js": "同头 16 个动作位分布的广义 Jensen-Shannon 散度，单位 nat",
    "head_js": "同动作位 8 个头分布的广义 Jensen-Shannon 散度，单位 nat",
    "cam0_mass": "相机索引 0 的总质量",
    "time0_mass": "较早视频时间槽的总质量",
    "cam0_time0_mass": "相机索引 0 的较早视频时间槽总质量",
    "cam_entropy": "相机边缘分布熵，单位 nat",
    "time_entropy": "历史时间槽边缘分布熵，单位 nat",
    "cam_slot_tv": "相机边缘分布的动作位总变差，参照同头 16 位均值",
    "time_slot_tv": "时间边缘分布的动作位总变差，参照同头 16 位均值",
    "space_cond_entropy": "给定相机与时间槽的条件空间熵，按联合质量加权，单位 nat",
    "space_cond_eff": "exp(条件空间熵)，范围 1 至 16",
    "cam_space_slot_tv": "相机与空间联合分布的动作位总变差，已边缘化时间",
    "space_tv_across_time": "同相机两时间槽的条件空间分布总变差，两相机等权，零质量时缺失",
    "finger0_mass": "手指索引 0 的总质量",
    "time_center": "触觉潜在时间槽索引 0 至 7 的概率加权均值",
}


def describe(key, horizon):
    """Return one definition for every exported field. Shape disambiguates H."""
    if horizon:
        if not key.endswith("_h"):
            raise ValueError(f"unexpected horizon column {key}")
        key = key[:-2]
    if key == "fm_mse" and horizon:
        return "各动作位的归一化速度均方误差，每位八通道"
    if key in DIRECT:
        return DIRECT[key]
    for prefix, label in (("vid_", "视频 64 个地址"), ("tac_", "触觉 16 个地址，Vision 缺失")):
        if key.startswith(prefix):
            return label + "，" + ATTENTION[key[len(prefix):]]
    for suffix, label in (("_l2", "L2 范数"), ("_rms", "均方根"),
                          ("_slot_rel", "减去本窗动作位均值后的 L2 范数除以原范数")):
        if key.endswith(suffix):
            return FEATURES[key[:-len(suffix)]] + "，" + label
    for a in FEATURES:
        for b in FEATURES:
            if key == f"{a}_over_{b}":
                return f"||{a}||₂ / ||{b}||₂，同维 RMS 比值相同"
            if key == f"cos_{a}_{b}":
                return f"{a} 与 {b} 的余弦相似度"
            if key == f"{a}_share_{b}":
                return f"有符号投影份额 ⟨{a},{b}⟩ / ||{b}||₂²，可负或大于 1"
    raise ValueError(f"unknown B feature column {key!r}")


def read_windows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or [int(r["row"]) for r in rows] != list(range(len(rows))):
        raise ValueError("windows.csv must contain consecutive native row ids")
    if any(r["split"] not in ("val", "train") or r["gradient"] not in ("0", "1")
           or not r["phase"] or r["phase"] == "ALL" or not r["episode"] for r in rows):
        raise ValueError("invalid split, phase or selection metadata")
    if len({(r["episode"], int(r["t"])) for r in rows}) != len(rows):
        raise ValueError("duplicate episode and decision time")
    if {r["episode"] for r in rows if r["split"] == "val"}.intersection(
            r["episode"] for r in rows if r["split"] == "train"):
        raise ValueError("episode overlaps train and validation")
    return {k: np.asarray([r[k] for r in rows]) for k in ("split", "episode", "phase", "gradient")}


def _check_close(name, first, second):
    if not np.allclose(first, second, rtol=3e-5, atol=2e-6, equal_nan=True):
        raise ValueError(f"inconsistent {name}")


def canonical(columns, n, mode):
    """Validate a complete draw-0 run, returning [5,N] and [5,N,16] views."""
    flow = np.asarray(columns["flow_tau"])
    grid = np.broadcast_to(np.asarray(TAU)[:, None], (len(TAU), n))
    if flow.shape in (grid.shape, (grid.size,)) and np.array_equal(flow.ravel(), grid.ravel()):
        tau_first = True
    elif flow.shape in (grid.T.shape, (grid.size,)) and np.array_equal(flow.ravel(), grid.T.ravel()):
        tau_first = False
    else:
        raise ValueError("missing or misordered tau grid")
    result = {}
    for name, data in columns.items():
        value = np.asarray(data)
        horizon = value.shape == (*flow.shape, 16)
        if (not horizon and value.shape != flow.shape) or value.dtype.kind != "f" or np.isinf(value).any():
            raise ValueError(f"invalid feature {name}")
        describe(name, horizon)
        shape = (grid.shape if tau_first else grid.T.shape) + ((16,) if horizon else ())
        value = value.reshape(shape)
        result[name] = value if tau_first else value.swapaxes(0, 1)
    if len(result) != 159 or sum(v.ndim == 3 for v in result.values()) != 43:
        raise ValueError("expected the complete B feature schema")
    query, direct = ROUTES[mode]
    for key, flag in (("uses_tactile_query", query), ("uses_tactile_residual", direct)):
        if not (result[key] == flag).all():
            raise ValueError("fusion does not agree with route flags")
    site = np.unique(result["read_after_block1"])
    if len(site) != 1 or site[0] not in (0, 1):
        raise ValueError("inconsistent read position")
    if direct:
        gate = result["gate"]
        if not np.isfinite(gate).all() or np.unique(gate).size != 1:
            raise ValueError("invalid scalar gate")
        _check_close("gated scale", result["gate_t_rms"], np.abs(gate) * result["t_rms"]
                     if gate.flat[0] else np.full_like(gate, np.nan))
    for key, v in result.items():
        unused = ((not direct and (key == "gate" or "gate_t" in key))
                  or (not query and key in ("q_over_t", "cos_q_t", "t_over_q_pre",
                                             "cos_t_q_pre", "t_share_q_pre"))
                  or (mode == "vision" and (key.startswith(("tac_", "t_", "cos_t_")))))
        if unused and not np.isnan(v).all():
            raise ValueError(f"unexpected inactive metric {key}")
        if key.startswith("fm_") and (not np.isfinite(v).all() or (v < 0).any()):
            raise ValueError(f"invalid {key}")
    _check_close("fm_mse_h", result["fm_mse_h"].mean(-1), result["fm_mse"])
    _check_close("joint/grip MSE", (7*result["fm_joint_mse"] + result["fm_grip_mse"])/8,
                 result["fm_mse"])
    for p, count in (("vid", 64), ("tac", 16)):
        if p == "tac" and mode == "vision":
            continue
        eff = result[p + "_eff_tokens_h"]
        if not (np.isfinite(eff) & (eff >= 1 - 1e-5) & (eff <= count + 1e-4)).all():
            raise ValueError(f"invalid {p} effective token count")
        _check_close(p + " entropy", result[p + "_entropy_h"].mean(-1), result[p + "_entropy"])
    return result


def _mean(x):
    valid = np.isfinite(x)
    count = valid.sum(0)
    total = np.where(valid, x, 0).sum(0, dtype=np.float64)
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count != 0), count


def aggregate(values, episode):
    """Preserve missing support per metric and equal weight per contributing episode."""
    labels, inverse, sizes = np.unique(episode, return_inverse=True, return_counts=True)
    by_episode = np.stack([_mean(values[inverse == i])[0] for i in range(len(labels))])
    window_mean, nw = _mean(values)
    episode_mean, ne = _mean(by_episode)
    return (window_mean, episode_mean, nw, ne), labels, sizes, by_episode


def _groups(meta):
    for split, subset in (("val", "all"), ("val", "C_matched"), ("train", "sample")):
        selected = meta["split"] == split
        if subset == "C_matched":
            selected &= meta["gradient"] == "1"
        if not selected.any():
            continue
        for phase in ["ALL", *np.unique(meta["phase"][selected])]:
            mask = selected if phase == "ALL" else selected & (meta["phase"] == phase)
            for i, tau in enumerate(TAU):
                yield split, subset, phase, tau, i, mask


def _cell(x):
    return "" if np.isnan(x) else float(x)


def _pack(raw):
    ref = next(iter(raw.values()))
    if any(cols.keys() != ref.keys() or not np.array_equal(
            cols["read_after_block1"], ref["read_after_block1"]) for cols in raw.values()):
        raise ValueError("cannot pair different schema or injection sites")
    flags = {"read_after_block1", "flow_tau", "uses_tactile_query", "uses_tactile_residual"}
    scalars = sorted(k for k, v in ref.items() if v.ndim == 2 and k not in flags)
    curves = sorted(k for k, v in ref.items() if v.ndim == 3)
    data = {mode: np.concatenate([*(cols[k][..., None] for k in scalars),
                                  *(cols[k] for k in curves)], axis=-1)
            for mode, cols in raw.items()}
    comparisons = [(mode, None) for mode in data]
    comparisons.extend((a, b) for a, b in CONTRASTS if a in data and b in data)
    return scalars, curves, data, comparisons


def _write_fields(out, ref):
    with (out / "fields.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("key", "shape", "meaning"))
        for key in sorted(ref):
            horizon = ref[key].ndim == 3
            writer.writerow((key, "[B,16]" if horizon else "[B]", describe(key, horizon)))


def summarize(windows, runs, task, seed, out):
    """Report one task and seed. `runs` maps fusion to complete native columns."""
    meta = read_windows(windows)
    raw = {mode: canonical(cols, len(meta["episode"]), mode) for mode, cols in runs.items()}
    if not raw or not task or seed not in (0, 1, 2):
        raise ValueError("provide task, seed 0/1/2 and at least one run")
    ref = next(iter(raw.values()))
    scalars, curves, data, comparisons = _pack(raw)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    _write_fields(out, ref)
    group_keys = ("group_id", "task", "seed", "read_after_block1", "mode", "minus",
                  "split", "subset", "phase", "tau", "windows", "episodes")
    stats = ("window_mean", "episode_mean", "valid_windows", "valid_episodes")
    h_data = {key: [] for key in stats}
    group_id = 0
    with ((out / "groups.csv").open("x", newline="", encoding="utf-8") as groups,
          (out / "summary.csv").open("x", newline="", encoding="utf-8") as summary,
          (out / "episodes.csv").open("x", newline="", encoding="utf-8") as episodes):
        group_rows, rows, ep_rows = (csv.writer(f) for f in (groups, summary, episodes))
        group_rows.writerow(group_keys)
        rows.writerow((*group_keys, "metric", *stats))
        ep_rows.writerow(("group_id", "episode", "windows", *scalars))
        for a, b in comparisons:
            for split, subset, phase, tau, i, selected in _groups(meta):
                values = data[a][i, selected]
                if b:
                    values = values - data[b][i, selected]
                parts, labels, sizes, means = aggregate(values, meta["episode"][selected])
                group = (group_id, task, seed, int(ref["read_after_block1"].flat[0]), a, b,
                         split, subset, phase, tau, len(values), len(labels))
                group_rows.writerow(group)
                for j, name in enumerate(scalars):
                    rows.writerow((*group, name, _cell(parts[0][j]), _cell(parts[1][j]),
                                   int(parts[2][j]), int(parts[3][j])))
                for label, size, mean in zip(labels, sizes, means):
                    ep_rows.writerow((group_id, label, size, *map(_cell, mean[:len(scalars)])))
                for key, value in zip(stats, parts):
                    h_data[key].append(value[len(scalars):].reshape(len(curves), 16))
                group_id += 1
    with (out / "horizons.npz").open("xb") as stream:
        np.savez_compressed(stream, group_id=np.arange(group_id), metrics=curves,
                            **{k: np.stack(v) for k, v in h_data.items()})
    return group_id


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_run(path, mode, args):
    """Support the master's run_probe.py NPZ and reject mismatched row or receipt identities."""
    receipt = path.with_suffix(".json")
    info = None
    if receipt.exists():
        info = json.loads(receipt.read_text(encoding="utf-8"))
        expected = dict(task=args.task, key=f"{mode}_s{args.seed}", role="features",
                        precision="highest", smoke=False, tau=list(TAU), sha256=_digest(path))
        if "probe" in info:
            # Primary receipts belong to the archived 32/36-D probe revision.
            expected["probe"] = (PRIMARY_PROBE_SHA256 if args.task in PRIMARY
                                 else _digest(Path(__file__).with_name("probe.py")))
        if any(info.get(k) != v for k, v in expected.items()):
            raise ValueError(f"mismatched native receipt {receipt}")
        ready = args.windows.with_name("ready.json")
        if ready.exists():
            meta = json.loads(ready.read_text(encoding="utf-8"))
            if (info["ready"] != _digest(ready) or meta["task"] != args.task
                    or meta["files"]["windows.csv"] != _digest(args.windows)):
                raise ValueError("windows.csv and run receipt do not refer to the same inputs")
    with np.load(path, allow_pickle=False) as src:
        if getattr(args, "native", False):
            if not {"rows", "tau", "replay"}.issubset(src.files):
                raise ValueError(f"incomplete run {path}")
            replay = src["replay"]
            if (replay.ndim != 3 or replay.shape[1:] != (16, 8) or not np.isfinite(replay).all()
                    or (args.task in PRIMARY and len(replay) != 16)):
                raise ValueError(f"invalid native replay {path}")
            if src["flow_tau"].shape != (len(TAU), len(src["rows"])):
                raise ValueError("native B run is not tau-major")
        if "rows" in src or "tau" in src:
            if not {"rows", "tau"}.issubset(src.files) or not np.array_equal(src["tau"], TAU):
                raise ValueError("unexpected run tau grid")
            n = src[args.prefix + "flow_tau"].size // len(TAU)
            if not np.array_equal(src["rows"], np.arange(n)):
                raise ValueError("expected all native B rows in original order")
            if info is not None and info["n"] != n:
                raise ValueError("receipt row count differs")
        return {k[len(args.prefix):]: src[k] for k in src.files
                if k.startswith(args.prefix) and k not in {"tau", "rows", "replay"}}


def verify_identities(cols, mode):
    """Reconstruct the geometry in float64 from the saved FP32 summaries only."""
    errors = {}

    def compare(check, left, right, scale):
        valid = np.isfinite(left) & np.isfinite(right) & np.isfinite(scale) & (scale > 0)
        if not valid.any():
            return
        discrepancy = np.max(np.abs(left[valid] - right[valid]) / scale[valid])
        if discrepancy > 3e-5:
            raise ValueError(f"failed {check}, relative discrepancy {discrepancy}")
        errors[check] = max(errors.get(check, 0.), float(discrepancy))

    norms = {}
    for name in FEATURES:
        l2 = cols[name + "_l2"].astype("d")
        rms = cols[name + "_rms"].astype("d")
        position = cols[name + "_rms_h"].astype("d")
        if not np.array_equal(np.isnan(l2), np.isnan(rms)):
            raise ValueError(f"{name} L2 and RMS support differ")
        compare("rms_from_l2", rms, l2 / np.sqrt(16*512), rms)
        compare("rms_from_h", rms, np.sqrt(np.mean(position**2, axis=-1)), rms)
        norms[name] = l2
    query, direct = ROUTES[mode]
    sums = [("ff", "y", "y_ff"), ("evidence", "h", "injected")]
    if query:
        sums.append(("t", "hn", "q_pre"))
    else:
        _check_close("inactive query", norms["q_pre"], norms["hn"])
    if direct:
        sums.append(("gate_t", "rv", "y"))
        a, b = (cols[k].astype("d") for k in ("gate_t_share_y", "rv_share_y"))
        compare("signed_shares", a+b, np.ones_like(a), 1 + np.abs(a) + np.abs(b))
    else:
        _check_close("inactive residual", norms["rv"], norms["y"])
    for a, b, total in sums:
        x, y, z = (norms[k] for k in (a, b, total))
        cosine = cols[f"cos_{a}_{b}"].astype("d")
        # Scale by sum of lengths squared to remain stable under cancellation.
        compare(total + "_sum", z**2, x**2 + y**2 + 2*x*y*cosine, (x+y)**2)
        share = cols[f"{a}_share_{total}"].astype("d")
        compare(total + "_projection", share*z**2, x*x + x*y*cosine, (x+y)**2)
    for p, count in (("vid", 64), ("tac", 16)):
        if p == "tac" and mode == "vision":
            continue
        entropy = cols[p + "_entropy"]
        top = cols[p + "_top1"]
        hhi = cols[p + "_hhi"]
        effective = cols[p + "_eff_tokens"]
        if not ((hhi >= 1/count - 2e-6) & (hhi <= top + 2e-6)
                & (top <= cols[p + "_top4"] + 2e-6) & (cols[p + "_top4"] <= 1 + 2e-6)
                & (entropy >= -np.log(hhi) - 1e-5)
                & (np.exp(entropy) <= effective + 2e-4)).all():
            raise ValueError(f"inconsistent {p} attention concentration")
        for metric in ("entropy", "eff_tokens", "top1", "slot_tv"):
            _check_close(f"{p} {metric}", cols[f"{p}_{metric}"], cols[f"{p}_{metric}_h"].mean(-1))
    return errors


def _panel_rows(meta, data, comparisons):
    """Pair before reduction. The pooled row gives each window one vote."""
    for a, b in comparisons:
        values = data[a] if b is None else data[a] - data[b]
        pooled = _mean(values)[0]
        for split, subset, phase, tau, i, mask in _groups(meta):
            key = (a, b, split, subset, phase)
            episode = meta["episode"][mask]
            if i == 0:
                yield (*key, "ALL"), aggregate(pooled[mask], episode)
            yield (*key, tau), aggregate(values[i, mask], episode)


def review(root, label, tasks, out):
    """CPU-only audit. Read exactly 4 modes × 3 seeds per requested task.

    overview.csv contains scalar means for the original modes and the available
    matched differences. Each task/seed NPZ has [group, scalar] and
    [group, curve, 16] means and finite counts. group_id is local to that NPZ.
    ALL in tau denotes a within-window mean over the five fixed times. No pooled
    group is an additional observation or independent repeat.
    """
    root, out = Path(root), Path(out)
    jobs = [(task, seed, root / "shared" / task / "windows.csv",
             {mode: root / "B_features" / label / task / f"{mode}_s{seed}.npz" for mode in ROUTES})
            for task in tasks for seed in range(3)]
    if not jobs or len(set(tasks)) != len(tasks):
        raise ValueError("supply distinct tasks")
    for _, _, windows, files in jobs:
        for path in (windows, *files.values()):
            if not path.is_file():
                raise FileNotFoundError(path)
    out.mkdir(parents=True, exist_ok=False)
    checks, schema = [], None
    stats = ("window_mean", "episode_mean", "valid_windows", "valid_episodes")
    with (out / "overview.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        for task, seed, windows, files in jobs:
            meta = read_windows(windows)
            n = len(meta["episode"])
            args = SimpleNamespace(task=task, seed=seed, windows=windows, prefix="", native=True)
            raw = {}
            for mode, path in files.items():
                cols = canonical(read_run(path, mode, args), n, mode)
                signature = {k: v.ndim for k, v in cols.items()}
                if schema is None:
                    _write_fields(out, cols)
                    schema = signature
                if signature != schema:
                    raise ValueError(f"feature schema changed for {path}")
                errors = verify_identities(cols, mode)
                checks.append(dict(task=task, mode=mode, seed=seed, windows=n, file=path.name,
                                   sha256=_digest(path), receipt=path.with_suffix(".json").is_file(),
                                   val=int((meta["split"] == "val").sum()),
                                   train=int((meta["split"] == "train").sum()),
                                   val_C=int(((meta["split"] == "val") & (meta["gradient"] == "1")).sum()),
                                   missing_columns=sum(np.isnan(v).all().item() for v in cols.values()),
                                   max_relative_error=errors))
                raw[mode] = cols
            scalars, curves, data, comparisons = _pack(raw)
            site = int(raw["vision"]["read_after_block1"].flat[0])
            del raw, cols
            if stream.tell() == 0:
                writer.writerow(("task", "seed", "read_after_block1", "group_id", "mode", "minus",
                                 "split", "subset", "phase", "tau", "windows", "episodes", "average",
                                 *scalars))
            packed = {key: [] for key in stats}
            for idx, (key, (parts, episodes, sizes, _)) in enumerate(_panel_rows(meta, data, comparisons)):
                for name, array in zip(stats, parts):
                    packed[name].append(array)
                for name, array in zip(stats[:2], parts[:2]):
                    writer.writerow((task, seed, site, idx, *key, sizes.sum(), len(episodes), name,
                                     *map(_cell, array[:len(scalars)])))
            arrays = {}
            for name, values in packed.items():
                array = np.stack(values)
                arrays[name] = array[:, :len(scalars)]
                arrays[name + "_h"] = array[:, len(scalars):].reshape(len(array), len(curves), 16)
            with (out / f"{task}_s{seed}.npz").open("xb") as stream_npz:
                np.savez_compressed(stream_npz, scalars=scalars, curves=curves, **arrays)
            del data
    with (out / "checks.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(tau=TAU, jobs=checks), stream, allow_nan=False, indent=2)
    return len(checks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="audit root containing B_features and shared")
    parser.add_argument("--label", default="primary")
    parser.add_argument("--tasks", nargs="+", default=PRIMARY)
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--run", nargs=2, action="append", metavar=("MODE", "NPZ"))
    parser.add_argument("--prefix", default="", help="common B column prefix in the NPZ")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    args = parser.parse_args(argv)
    if args.root is not None:
        if args.windows or args.task or args.seed is not None or args.run or args.prefix:
            parser.error("--root accepts --label, --tasks and --out")
        jobs = review(args.root, args.label, args.tasks, args.out)
        print(f"{jobs} runs checked and summarized in {args.out}")
        return
    if not (args.windows and args.task and args.run and args.seed is not None):
        parser.error("single-seed analysis needs --windows, --task, --seed and --run")
    runs = {}
    for mode, path in args.run:
        if mode not in ROUTES or mode in runs:
            parser.error(f"unknown or duplicate mode {mode!r}")
        runs[mode] = read_run(Path(path), mode, args)
    groups = summarize(args.windows, runs, args.task, args.seed, args.out)
    print(f"{groups} groups written to {args.out}")


if __name__ == "__main__":
    main()
