"""Rebuild the S3 comparison from immutable local files with no training or simulation."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import sys

import numpy as np

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from campaign_shared_plan import read, sha
from s3_campaign_contract import MODES, require
from s3_train_verify import audit_mode, verified_data


def table(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_comparison(reports):
    """Never shrink the denominator, accept repeats, or combine unpaired evidence."""
    summaries = [r["summary"] for r in reports]
    require(tuple(s["mode"] for s in summaries) == MODES and
            len({r["weights_sha256"] for r in summaries}) == 3, "incomplete or duplicate models")
    for name in ("schema", "variant", "cond_dim", "params", "seed", "step", "batch",
                 "train_windows", "val_windows", "draws", "cache_sha256", "initial_sha256",
                 "order_sha256"):
        require(len({r[name] for r in summaries}) == 1, "mismatched " + name)
    require(summaries[1]["git_sha"] == summaries[2]["git_sha"]
            and summaries[1]["run_id"] == summaries[2]["run_id"], "mixed training runs")
    first, second = (r["transfer"] for r in reports[1:])
    if first["gpu"] == second["gpu"]:
        def stamp(time):
            return datetime.fromisoformat(time.replace("Z", "+00:00"))
        require(stamp(first["end"]) <= stamp(second["start"]) or
                stamp(second["end"]) <= stamp(first["start"]), "overlapping training on one GPU")
    for report in reports:
        require([r["step"] for r in report["curve"]] == list(range(500, 8001, 500)),
                "incomplete loss curve")
    return summaries


def reject_swaps(run, root, summaries):
    """Try both actual opposite-mode folders with the requested job and an updated hash."""
    from s3_campaign_contract import job_spec
    from s3_train_load import load_s3
    checks = []
    evaluation = read(run / "orchestrator/eval_pin.json")
    for candidate, other in ((summaries[1], summaries[2]), (summaries[2], summaries[1])):
        mode = candidate["mode"]
        folder = run / "train" / other["mode"] / "01/train"
        # Neither matching shapes nor a SHA matching the wrong file is sufficient.
        for sha_row in (candidate, other):
            job = job_spec(run.name, candidate["job_id"], evaluation["git"],
                           sha_row["weights_sha256"], candidate["git_sha"])
            try:
                load_s3(root, folder, job, "cpu")
            except ValueError as exc:
                require(str(exc) == "S3 train receipt mismatch", "unrelated rejection")
                checks.append(dict(request=mode, folder=other["mode"], hash_from=sha_row["mode"],
                                   reason=str(exc)))
            else:
                raise ValueError("accepted another job's checkpoint")
    return checks


def validation_points(folder, report):
    require(sha(folder / "val.npz") == report["files"]["val.npz"], "changed validation file")
    with np.load(folder / "val.npz", allow_pickle=False) as z:
        err2 = (z["native"].astype("d") - z["target"][None])**2
    arm = 1e3 * np.sqrt(err2[:, :, :, :7].mean((0, 1, 3)))
    finger = 4e4 * np.sqrt(err2[:, :, :, 7].mean((0, 1)))
    summary = report["summary"]
    for length, label in ((1, "t1"), (8, "first8"), (16, "chunk")):
        for x, field in ((arm, f"arm_{label}_mrad"), (finger, f"finger_{label}_um")):
            np.testing.assert_allclose(np.sqrt((x[:length]**2).mean()), summary[field], rtol=1e-12)
    return [dict(mode=summary["mode"], horizon=k+1, arm_mrad=v, finger_um=finger[k])
            for k, v in enumerate(arm)]


def figures(out, reports, validation):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, PercentFormatter

    styles = {
        "vision": ("Vision", "#475569", "o", 5.7, "-"),
        "parallel": ("Parallel", "#116CA4", "s", 4.2, "--"),
        "query": ("CASR Query", "#C05017", "^", 3.9, "-"),
    }

    def line(ax, x, y, mode):
        label, color, marker, size, ls = styles[mode]
        ax.plot(x, y, label=label, color=color, marker=marker, markersize=size, markeredgewidth=1.1,
                markerfacecolor="white" if mode != "query" else color, lw=1.65, linestyle=ls)

    def canvas(title):
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
        fig.subplots_adjust(left=.075, right=.98, bottom=.17, top=.755, wspace=.22)
        fig.text(.04, .918, title, weight="bold", size=15, color="#172C43")
        for ax in axes:
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(direction="out", length=3, pad=5)
            ax.grid(axis="y", linestyle=":", color="#B5C2CD", linewidth=.8)
            ax.set_axisbelow(True)
        return fig, axes

    def save(fig, ax, name):
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.983, .983),
                   ncol=3, frameon=False, handlelength=2.3, fontsize=10, columnspacing=1.4)
        fig.savefig(out / name, dpi=300, facecolor="white")
        plt.close(fig)

    with plt.rc_context({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
                         "font.size": 10, "axes.titleweight": "bold", "axes.unicode_minus": False,
                         "axes.edgecolor": "#8695A4", "axes.labelcolor": "#27394B",
                         "xtick.color": "#445363", "ytick.color": "#445363"}):
        # The three raw curves nearly coincide. Show the signed deviation on a separate axis.
        fig, (left, right) = canvas("S3 训练损失  ·  每 500 步均值")
        x = np.arange(500, 8001, 500)
        vision = np.array([r["loss"] for r in reports[0]["curve"]])
        require((vision > 0).all(), "undefined relative training loss")
        for report in reports:
            mode = report["summary"]["mode"]
            y = np.array([r["loss"] for r in report["curve"]])
            line(left, x, y, mode)
            if mode == "vision":
                right.axhline(0, lw=1.2, color=styles[mode][1])
            else:
                line(right, x, (y / vision - 1) * 100, mode)
        left.set_yscale("log")
        left.yaxis.set_major_locator(FixedLocator([.005, .01, .02, .05, .1, .2, .4]))
        left.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        left.yaxis.set_minor_locator(NullLocator())
        left.set_ylim(bottom=.0045)
        left.set_title("流匹配均方误差（对数刻度）", loc="left", pad=11, fontsize=11)
        right.set_title("相对 Vision 同期损失的变化", loc="left", pad=11, fontsize=11)
        right.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        right.set_yticks([-4, -3, -2, -1, 0])
        for ax in (left, right):
            ax.set_xticks([500, 2000, 4000, 6000, 8000])
            ax.set_xlabel("训练步数", labelpad=7)
            ax.set_xlim(300, 8200)
        save(fig, left, "training_curves.png")

        fig, (left, right) = canvas("S3 终步验证  ·  各预测步误差")
        for mode in MODES:
            data = [r for r in validation if r["mode"] == mode]
            x = [r["horizon"] for r in data]
            line(left, x, [r["arm_mrad"] for r in data], mode)
            line(right, x, [r["finger_um"] for r in data], mode)
        left.set_title("七关节 RMSE（mrad）", loc="left", pad=11, fontsize=11)
        right.set_title("首指单侧位置 RMSE（µm）", loc="left", pad=11, fontsize=11)
        for ax in (left, right):
            ax.set_xlim(.5, 16.5)
            ax.set_xticks([1, 4, 8, 12, 16])
            ax.axvspan(.5, 8.5, color="#EDF4F8", zorder=-1)
            ax.set_xlabel("预测步（浅蓝色为执行前缀）", labelpad=7)
        save(fig, left, "validation_curves.png")


def notes(run, reports, validation):
    vision, parallel, query = [r["summary"] for r in reports]
    labels = ("Vision（历史）", "Parallel", "CASR Query")
    rows, sources = [], []
    for label, report in zip(labels, reports, strict=True):
        row = report["summary"]
        rows.append(f'| {label} | {row["seconds"]:.2f} | {row["final_500_loss"]:.6f} | '
                    f'{row["arm_t1_mrad"]:.3f} | {row["arm_first8_mrad"]:.3f} | '
                    f'{row["arm_chunk_mrad"]:.3f} | {row["finger_t1_um"]:.3f} | '
                    f'{row["finger_first8_um"]:.3f} | {row["finger_chunk_um"]:.3f} |')
        sources.append(f'| {label} | `{row["job_id"]}` | `{row["weights_sha256"]}` |')
    arm_curve = np.asarray([r["arm_mrad"] for r in validation]).reshape(3, 16)
    finger_curve = np.asarray([r["finger_um"] for r in validation]).reshape(3, 16)
    lower_arm = int((arm_curve[2] < arm_curve[1]).sum())
    higher_finger = int((finger_curve[2] > finger_curve[1]).sum())
    delta_qp = parallel["arm_chunk_mrad"] - query["arm_chunk_mrad"]
    finger_qp = query["finger_chunk_um"] - parallel["finger_chunk_um"]
    replay = [w for r in reports for w in r["cpu_replay"]]
    arm = max(w["arm_max_mrad"] for w in replay)
    finger = max(w["finger_max_um"] for w in replay)
    return f"""# S3 训练与终步验证

UniVTAC clean51 / grasp_classify，seed 0。历史 Vision、Parallel、CASR Query 共用 65 个验证窗和每窗 4 个固定高斯起点。两份新权重的身份、训练日志、实际触觉通路和验证导出均通过独立核验。

**相较 Vision，两种触觉策略的末 500 步训练损失更低，验证误差更高。** Query 的整块七关节 RMSE 比 Parallel 低 {delta_qp:.3f} mrad，首指 RMSE 高 {finger_qp:.3f} µm。Vision 的这两项误差均最低。只有 2 条验证轨迹、1 个训练种子，无法据此判断真实闭环的选向或任务成功，也未按误差挑选中间权重。

| 模式 | 训练秒 | 末 500 步损失 | 关节首步 | 关节前 8 步 | 关节整块 | 首指首步 | 首指前 8 步 | 首指整块 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

[训练与验证明细](training.csv)中关节单位为 mrad，首指为 µm。按窗口、起点、所选步和相应通道平均平方误差，再开根号。前 8 步合并第 1–8 步，整块合并 16 步。首指按单侧位置乘 0.04 m 还原。训练秒从构造模型起算，含终步导出，缓存检查、传输和额外路由复核另计。

![三组每 500 步的训练损失与同期差值](training_curves.png)

[每 500 步的记录](training_progress.csv)来自各自的 `progress.jsonl`，与原始 stdout 逐行比对。右图为每种触觉策略的同期损失除以 Vision 同期损失后减 1。左图的三条曲线大部分重合。两组新训练只使用第 8,000 步参数。

![终步逐预测步的七关节和首指验证误差](validation_curves.png)

[逐预测步误差](validation_by_step.csv)分别计算 16 个未来时刻的 RMSE。浅蓝色为每个动作块计划执行的第 1–8 步。在 16 个预测步中，Query 有 {lower_arm} 步关节误差低于 Parallel，{higher_finger} 步首指误差高于 Parallel。监督目标是示范的未来实测关节与首指位置，未在此计算物理跟踪误差。

## 输入、训练与核验

- 按既有划分从 18 个原始 HDF5 文件独立还原 580 个当前状态及其未来 16 步标签，并核对 19 份特征缓存。训练集含 16 条示范和 515 个窗口，其中 plain 11 条 353 窗、rough 5 条 162 窗。按原始窗口采样，未作类别重平衡。
- 输入在标准化前选原始列 0–7，保留七关节及当前首指单侧位置。首指只除以 0.04 m 一次。训练集拟合的 `cm/cs/ym/ys` 与历史 Vision 逐元素一致，三组验证导出的标准化输入和起点噪声一致。
- 两项训练分别重置 seed 0，调用原 `build_readout(mode, 8, device)`。两组的 102 个初始参数张量分别逐一匹配历史清单，模型各含 23,137,289 个参数。沿用冻结编码器、四层 FM-DiT 和第一层后的读出。未用 Vision 终步权重初始化。
- batch 128，BF16 自动混合精度，fused AdamW，峰值学习率 0.0002，预热 250 步、余弦衰减至峰值的 5%，权重衰减 0.01，梯度范数上限 1。窗口、训练噪声、流时间使用生成器 1000、2000、3000。三组 1,024,000 个采样索引的顺序摘要均为 `{vision['order_sha256']}`。
- [独立 CPU 回放](validation_replay.csv)使用验证轨迹 83 的 t=0、8、16 和第 0 份噪声，核对原始观测、首指单位、标签、标准化、10 个中点区间、20 次速度调用、完整输出及前 8 步动作映射。记录实际查询调制与直连残差。Vision 两路均关，Parallel 仅直连，Query 仅调制查询。九个验证块均通过原容差 `rtol=.01, atol=.005`，与训练批量导出相比最大偏差为 {arm:.4f} mrad 和 {finger:.4f} µm。这些回放独立于开发初态的 480 个预测块，在线原图重编码与每次请求由闭环侧另验。
- 将 Parallel 和 Query 的实际权重目录交叉交给加载器，分别传入预期权重摘要或交叉目录的真实摘要，4 次均在训练身份校验处拒收。仅做 CPU 软件校验，未执行错配模型。
- [核验明细](training_checks.json)保留样本、统计、噪声、验证误差、进程和文件摘要。训练作业的实际命令与本地、训练端回执见对应批次 `orchestrator/jobs/train_<job_id>/01/`，包含训练进程 `train/meta/train.log`、进程退出和原始传输清单。

## 权重与复算

| 模式 | 作业 | policy.pt SHA-256 |
|---|---|---|
{chr(10).join(sources)}

本轮训练提交 `{parallel['git_sha']}`，历史训练提交 `{vision['git_sha']}`。权重分别位于 `runs/{run.name}/train/<mode>/01/train/` 与 `runs/{vision['run_id']}/b/s3/train/`。缓存清单 SHA-256 为 `{vision['cache_sha256']}`。

在包含冻结入口和复算脚本的仓库根执行以下 CPU 命令。输出目录须为新路径，示例在训练产物下的临时目录中重建全部结果。

```bash
export CASR_EVIDENCE_REPO=/home/sia/Workspace/IROS2027/tacloop
RUN="$CASR_EVIDENCE_REPO/runs/{run.name}"
export PATH="/home/sia/miniforge3/envs/lfpilot/bin:$PATH"
export PYTHONPATH="$PWD/scripts:$PWD:$RUN/orchestrator/deps:$CASR_EVIDENCE_REPO/runs/fm_boundary_20261225/checks_av/deps"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$(mktemp -d "$RUN/train/tmp/replay.XXXXXXXX")"
export MPLCONFIGDIR="$TMPDIR/mpl"
python scripts/s3_train_report.py --run "$RUN" --out "$TMPDIR/analysis"
```

单组核验可用 `python scripts/s3_train_verify.py --run "$RUN" --mode query`，其余模式为 `parallel` 和 `vision`。复算只读已经回传的训练证据和原数据。
"""


def build(evidence, run, out):
    require(not out.exists(), "output directory must be new")
    data = verified_data(evidence)
    reports = [audit_mode(evidence, run, mode, data) for mode in MODES]
    summaries = check_comparison(reports)
    rejected = reject_swaps(run, data[0], summaries)
    progress, validation, replay = [], [], []
    for mode, report in zip(MODES, reports, strict=True):
        folder = (evidence / "runs" / report["summary"]["run_id"] / "b/s3/train"
                  if mode == "vision" else run / "train" / mode / "01/train")
        validation.extend(validation_points(folder, report))
        for item in report["curve"]:
            progress.append(dict(mode=mode, **item))
        for w in report["cpu_replay"]:
            replay.append({k: w[k] for k in ("mode", "seed", "t", "calls", "prefix", "arm_max_mrad",
                                            "finger_max_um", "x_sha256", "eps_sha256")} |
                          dict(query_calls=int(np.count_nonzero(w["query_delta_l2"])),
                               direct_calls=int(np.count_nonzero(w["direct_l2"]))))
    out.mkdir(parents=True, exist_ok=False)
    table(out / "training.csv", summaries)
    table(out / "training_progress.csv", progress)
    table(out / "validation_by_step.csv", validation)
    table(out / "validation_replay.csv", replay)
    figures(out, reports, validation)
    (out / "TRAINING.md").write_text(notes(run, reports, validation))
    checks = dict(run_id=run.name, data=data[3], models=reports, rejected_swaps=rejected,
                  artifacts={p.name: sha(p) for p in sorted(out.iterdir())})
    with (out / "training_checks.json").open("x") as f:
        json.dump(checks, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--evidence", type=Path, default=os.environ.get("CASR_EVIDENCE_REPO"),
                   required="CASR_EVIDENCE_REPO" not in os.environ)
    args = p.parse_args()
    for s in build(args.evidence, args.run, args.out):
        print(s["mode"], s["weights_sha256"], s["arm_chunk_mrad"], s["finger_chunk_um"])


if __name__ == "__main__":
    main()
