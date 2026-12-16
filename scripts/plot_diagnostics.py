"""Plot verified policy diagnostics or the complete validation state-history controls."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

NAVY, BLUE, SKY = "#1B3D6E", "#3877AD", "#A8C8E8"
TEAL, ORANGE, DARK = "#07786E", "#BD4B26", "#182E46"
NATIVE = ["A.fixed", "B.refresh", "C.fixed", "D.refresh"]
ARM_LABELS = ["A\nvision / fixed", "B\nvision / refresh", "C\nquery / fixed", "D\nquery / refresh"]


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=13, color=DARK, weight="bold", pad=34)
    ax.set_ylabel(ylabel, fontsize=10, labelpad=6)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#DDE5EC", linestyle="--", linewidth=0.7)
    for side, spine in ax.spines.items():
        if side in ("top", "right"):
            spine.set_visible(False)
        else:
            spine.set_color("#718094")
            spine.set_linewidth(0.8)
    ax.tick_params(length=0, pad=5)


def legend(ax, n):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), frameon=False, ncol=n,
              columnspacing=1.2, borderaxespad=0, handlelength=1.65, handletextpad=0.45, fontsize=9)


def paired_bars(ax, data):
    x = np.arange(4)
    top = max(max(v) for v in data.values())
    for i, (label, vals) in enumerate(data.items()):
        bars = ax.bar(x + (i - 0.5) * 0.34, vals, width=0.34,
                      color=(SKY, NAVY)[i], hatch=("", "//")[i],
                      edgecolor="white", linewidth=0.8, zorder=2, label=label)
        for bar, value in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.014 * top,
                    f"{value:.3f}", ha="center", va="bottom", fontsize=8.8, color=DARK)
    ax.set_xticks(x, ARM_LABELS, fontsize=9)
    ax.set_ylim(0, top * 1.19)
    ax.set_xlim(-0.55, 3.55)


def joint_rmse(pred, target):
    return np.sqrt(np.square(pred[..., :7] - target[..., :7]).mean(axis=(0, 1, 3)))


def configure_fonts():
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Noto Sans CJK JP", "Droid Sans Fallback"],
                         "axes.unicode_minus": False, "font.size": 10, "hatch.color": "white",
                         "hatch.linewidth": 1.2, "text.color": DARK, "axes.labelcolor": DARK,
                         "xtick.color": DARK, "ytick.color": DARK, "pdf.fonttype": 42})


def draw_history(root, out):
    """Show the training-only lag diagnostic next to the complete validation controls."""
    folder = root / "val_all_numeric"
    report = json.loads((folder / "state_history.json").read_text())
    reference = json.loads((folder / "baseline.json").read_text())
    lag = report["lag"]
    with np.load(folder / "baseline.npz", allow_pickle=False) as base, \
            np.load(folder / "state_history.npz", allow_pickle=False) as hist:
        for k in ("episode", "t", "true", "anchor"):
            np.testing.assert_array_equal(base[k], hist[k])
        if report["windows_sha256"] != reference["windows_sha256"] or len(hist["t"]) != report["windows"]:
            raise ValueError("History and baseline window identities differ")
        curves = {}
        for name, data, source, key in (("指令 hold", base, reference, "hold"),
                                        ("实测 hold", base, reference, "hold_state"),
                                        ("单帧 Ridge", base, reference, "ridge_state_matched"),
                                        ("两帧 Ridge", hist, report, "matched")):
            squared = (data[key] - base["true"]) ** 2
            curves[name] = {}
            for group, sl in (("joints", slice(0, 7)), ("gripper", slice(7, 8))):
                rmse = np.sqrt(squared[..., sl].mean((0, 2)))
                for h in (1, 8, 16):
                    np.testing.assert_allclose(rmse[h - 1], source["methods"][key][str(h)][group]["rmse"])
                curves[name][group] = rmse
    configure_fonts()
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.0))
    fig.subplots_adjust(left=0.065, right=0.977, top=0.675, bottom=0.225, wspace=0.30)
    fig.text(0.029, 0.916, "CASR   本体历史对关节和夹爪的预测价值", fontsize=18, weight="bold")
    fig.text(0.030, 0.852, f"训练集 {lag['episodes']} 条轨迹  /  {lag['windows']:,} 个决策点"
             f"     ·     完整验证集 {report['episodes']} 条轨迹  /  {report['windows']:,} 个决策点"
             "     ·     两种 Ridge 均匹配原始训练曝光量", fontsize=10.2, color="#52667A")
    ax = axes[0]
    style(ax, "(a)  实测量最接近几帧前的指令", "训练轨迹数")
    x = np.array(lag["lags_frames"])
    for i, (group, label, color) in enumerate((("joints", "关节", NAVY), ("gripper", "夹爪", "#B47721"))):
        counts = np.array(lag[group]["best_per_episode_counts"])
        if counts.sum() != lag["episodes"]:
            raise ValueError("Lag counts differ from training episode count")
        bars = ax.bar(x + (i - .5) * .40, counts, width=.40, label=label, color=color,
                      edgecolor="white", linewidth=.4, hatch=("", "//")[i])
        for bar, count in zip(bars, counts):
            if count:
                ax.text(bar.get_x() + .20, count + 2, str(count), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(0, 17, 2))
    ax.set_xlim(-.7, 16.65)
    ax.set_ylim(0, 125)
    ax.set_xlabel("向前回看帧数（0 为同帧）", labelpad=6)
    legend(ax, 2)
    for ax, group, title, ylabel, bound in (
        (axes[1], "joints", "(b)  验证集关节预测", "关节 RMSE（原始单位）", .082),
        (axes[2], "gripper", "(c)  验证集夹爪预测", "夹爪开度 RMSE", .16),
    ):
        style(ax, title, ylabel)
        for (label, data), color, ls, marker in zip(curves.items(), [TEAL, "#747787", BLUE, ORANGE],
                                                     ["-", "--", ":", "-"], ["o", "s", "^", "D"]):
            ax.plot(np.arange(1, 17), data[group], color=color, ls=ls, label=label, marker=marker,
                    markevery=[0, 7, 15], linewidth=1.95, markersize=4)
        ax.set_xticks([1, 4, 8, 12, 16], ["t+1", "t+4", "t+8", "t+12", "t+16"])
        ax.set_xlim(.55, 16.45)
        ax.set_ylim(0, bound)
        ax.set_xlabel("预测时距", labelpad=6)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), frameon=False, ncol=4,
                  columnspacing=.82, borderaxespad=0, handlelength=1.3, handletextpad=.3, fontsize=8)
    fig.text(.03, .068, "图 (a) 在每条轨迹内按 RMSE 最小选择历史指令，仅描述时间关系。"
             "图 (b) (c) 保留原始目标时刻，单帧输入为当前实测值，两帧另加相对 8 帧前的实测变化量。",
             fontsize=9.3, color="#52667A")
    fig.text(.03, .025, "两帧探针可见的本体历史多于原策略。指令 hold 直接使用当前动作目标。"
             "两类通道的误差按各自原始单位计算。", fontsize=9.3, color="#52667A")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        fig.savefig(f, format="png", dpi=300, facecolor="white")
    plt.close(fig)


def draw(root, out):
    report = json.loads((root / "sampling_summary.json").read_text())
    methods = report["methods"]
    with np.load(root / "baseline.npz", allow_pickle=False) as f:
        base = dict(f)
    curves = []
    for key, label, color, marker, ls in (
        ("hold", "hold", TEAL, "o", "-"), ("hold_state", "hold-state", "#747787", "s", "--"),
        ("ridge_state_matched", "Ridge 8D", "#9A6517", "^", ":"),
        ("A.fixed", "A", BLUE, "D", "-"), ("C.fixed", "C", ORANGE, "o", "-")
    ):
        if key in base:
            pred = base[key][None]
        else:
            arm, mode = key.split(".")
            with np.load(root / arm / (mode + ".npz"), allow_pickle=False) as data:
                for field in ("episode", "t", "true", "anchor"):
                    np.testing.assert_array_equal(data[field], base[field])
                pred = data["pred"]
        curves.append((label, joint_rmse(pred, base["true"]), color, marker, ls))
    configure_fonts()
    fig, grid = plt.subplots(2, 2, figsize=(13.1, 8.8))
    fig.subplots_adjust(left=0.074, right=0.97, top=0.80, bottom=0.14, wspace=0.22, hspace=0.70)
    fig.text(0.037, 0.946, "CASR   动作误差与视频读取方式", fontsize=19, weight="bold")
    fig.text(0.038, 0.907, "验证集 22 条轨迹  /  128 个相同窗口  /  每窗 8 个配对高斯起点"
             "  /  1 个训练种子  /  1,500 步  /  K = 4  /  nfe = 10", color="#52667A", fontsize=10.5)
    ax = grid[0, 0]
    style(ax, "(a)   关节误差随预测时距的变化", "关节 RMSE（原始单位，对数轴）")
    for label, curve, color, marker, ls in curves:
        ax.plot(np.arange(1, 17), curve, label=label, color=color, linestyle=ls,
                marker=marker, markevery=[0, 7, 15], markersize=4, linewidth=1.9)
    ax.set_yscale("log")
    ax.set_ylim(0.0026, 0.18)
    ax.set_yticks([0.003, 0.01, 0.03, 0.1], ["0.003", "0.010", "0.030", "0.100"])
    ax.minorticks_off()
    ax.set_xlim(0.55, 16.45)
    ax.set_xticks([1, 4, 8, 12, 16], ["t+1", "t+4", "t+8", "t+12", "t+16"])
    legend(ax, 5)

    ax = grid[0, 1]
    style(ax, "(b)   同一权重下切换推理读取方式", "t+1 全通道 MSE")
    paired_bars(ax, {"推理 " + mode: [methods[a + "." + mode]["mean_draw"]["1"]["all"]["mse"]
                                      for a in "ABCD"] for mode in ("fixed", "refresh")})
    legend(ax, 2)

    ax = grid[1, 0]
    style(ax, "(c)   整段偏移与段内形状的误差构成", "关节 MSE 占比（16 步）")
    bottom = np.zeros(4)
    for name, key, color, hatch in (
        ("均值偏移", "mean_offset", NAVY, ""), ("采样偏移", "sampling_offset", BLUE, "//"),
        ("均值形状", "mean_within", ORANGE, ""), ("采样形状", "sampling_within", "#EC9958", "//")
    ):
        values = np.array([methods[m]["components"]["joints"][key + "_fraction"] for m in NATIVE])
        ax.bar(np.arange(4), values, width=0.61, color=color, edgecolor="white", linewidth=0.7,
               hatch=hatch, label=name, bottom=bottom)
        for i, v in enumerate(values):
            if v >= 0.095:
                ax.text(i, bottom[i] + v / 2, f"{v:.1%}", va="center", ha="center",
                        fontsize=9, weight="bold", color="white" if not hatch else DARK,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.1) if hatch else None)
        bottom += values
    np.testing.assert_allclose(bottom, 1, atol=1e-10)
    ax.set_xticks(np.arange(4), ARM_LABELS, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.55, 3.55)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    legend(ax, 4)

    ax = grid[1, 1]
    style(ax, "(d)   多次采样取均值后的剩余误差", "关节 RMSE（16 步）")
    paired_bars(ax, {label: [methods[m][view]["chunk"]["joints"]["rmse"] for m in NATIVE]
                     for label, view in (("单次采样", "mean_draw"), ("8 次均值", "ensemble"))})
    hold = report["baseline_components"]["hold"]["joints"]["total_mse"] ** 0.5
    ax.axhline(hold, label=f"hold  {hold:.4f}", color=TEAL, linewidth=1.8, linestyle="--", zorder=4)
    legend(ax, 3)
    fig.text(0.038, 0.052, "横轴臂名下方为训练配置。单次采样先平均 8 次平方误差再开根号，"
             "8 次均值先平均动作再计分。Ridge 仅使用匹配曝光量的 8 维实测状态。", fontsize=9.5, color="#52667A")
    fig.text(0.038, 0.024, "hold 保持当前指令，hold-state 保持当前实测值。图 (c) 按时间和采样两轴正交分解，"
             "每根柱合计 100%。离线误差无法证明闭环收益。", fontsize=9.5, color="#52667A")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        fig.savefig(f, format="png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--history", action="store_true", help="plot lag and full-validation comparisons")
    args = parser.parse_args()
    (draw_history if args.history else draw)(args.root, args.out)
