"""Render the human-readable development tables directly from the frozen CSVs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper_nf.B.common import MODES, NA, SCENES, SEEDS, check, index, read
from .ledger import ACT, DP


def table(header, body):
    def row(values):
        check(len(values) == len(header), "column count")
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([row(header), row(["---"]+["---:"]*(len(header)-1)), *map(row, body)])


def ratio(episode):
    if not episode or int(episode["success_den"]) == 0:
        return NA
    return episode["success_num"]+"/"+episode["success_den"]


def stage(row):
    known = row["num"]+"/"+row["den"] if int(row["den"]) else NA
    return known if row["unknown"] == "0" else known + " (" + row["unknown"] + " 未知)"


def score(row):
    runs = [row["success_s"+s] for s in SEEDS]
    observed = [r for r in runs if r != NA]
    check(observed and set(observed) <= {"1", "0"} and len(observed) == int(row["success_den"])
          and observed.count("1") == int(row["success_num"]), "wrong seed pattern")
    return "".join(x if x != NA else "·" for x in runs)


def main_section(rows):
    data = index(rows, "queue", "mode", "seed")
    order = {"T1": (*MODES, ACT), "T2": (*MODES, ACT), "U1": (*MODES[:4], ACT, DP)}
    check({k[:2] for k in data} == {(q, m) for q in order for m in order[q]}, "model coverage")
    for q, modes in order.items():
        for mode in modes:
            r = data[q, mode, "all"]
            expected = (1 if q == "U1" and mode in (ACT, DP) else 3)*len(SCENES[q])
            check(int(r["success_den"]) == expected, "incomplete training seeds or scenes")
            seeds = [data.get((q, mode, s)) for s in SEEDS]
            for metric in ("success_num", "success_den"):
                check(sum(int(x[metric]) for x in seeds if x) == int(r[metric]), (q, mode))
            yield [q+" · "+mode, *(ratio(x) for x in seeds), ratio(r),
                   f"{100*float(r['success_rate']):.1f}%", r["scenes"]]


def pair_section(rows):
    data = index(rows, "queue", "contrast", "metric", "subset", "seed")
    for q in SCENES:
        contrasts = ["NF-V", "NF-D", "NF-Full", "Full-D", "NF-"+ACT]
        contrasts += ["NF-"+DP] if q == "U1" else ["Full-DPX"]
        for comp in contrasts:
            r, strict = (data[q, comp, "success", scope, "all"] for scope in ("all", "strict"))
            check(r["strict"] == strict["pairs"], "strict denominator")
            n = sum(int(r[k]) for k in ("wins", "ties", "losses"))
            check(int(r["pairs"]) == n and int(r["left_num"])-int(r["right_num"]) ==
                  int(r["wins"])-int(r["losses"]), "paired outcomes")
            raw = "/".join(r[k] for k in ("wins", "ties", "losses"))
            lo, hi = (float(r[k]) for k in ("ci95_low_pp", "ci95_high_pp"))
            yield [q+" · "+comp, n, r["clusters"], raw, f"{float(r['delta_pp']):+.1f}",
                   f"[{lo:.1f}, {hi:.1f}]", r["strict"]]


def fr3(rows):
    data = index([r for r in rows if r["cohort"] in ("F1", "vt") and r["seed"] == "all"],
                 "cohort", "mode", "subtask")
    for batch, modes in (("F1", ("V", "D", "Full", "IS")), ("vt", (ACT, DP))):
        for method in modes:
            cells = []
            for task in ("cap", "draw", "dispense", "gauze"):
                r = data[batch, method, task]
                check(r["hardware"] == "H200" and r["model_version"] and r["seeds"] == "3" and
                      r["split"] == "val" and r["aggregation"] == "micro_sse", "FR3 version")
                cells.append(f"{float(r['joint_rmse_mrad']):.3f} / {float(r['gripper_rmse']):.4f}")
            yield [batch+" · "+method, *cells]
    check(not any(k[1] == "NF" for k in data), "user NF rows require an independent import review")
    yield ["NF（用户数据）", *(["待导入"]*4)]


def render(root):
    receipt = json.loads((root/"manifest.json").read_text())
    check(receipt.get("status") == "terminal", "requires complete terminal tables")

    def load(name):
        return read(root/(name+".csv"))
    items = [
        "# 开发集数据表",
        "本页由公开 CSV 生成。只在同一队列内对照。T1 为 5 个初态，T2 为同域另 15 个，"
        "U1 为 5 个预抓持场景。训练种子用 s0–s2 表示。N/A 表示没有对应权重、没有合格分母或未记录。",
        "## 官方完整成功",
        table(["队列 · 策略", "s0", "s1", "s2", "总成功/有效", "成功率", "场景"],
              main_section(load("main_results"))),
        "Recog 07 缺少三个训练种子的 DP-Tactile，U1 两个外部方法均只有 s0。"
        "DPX 为原内部对照。纯视觉外部策略见 [RGB 单表](tables/rgb_summary.csv)。"
        "完整分母和区间见 [主表](tables/main_results.csv)。",
        "## 官方成功率的配对差",
        "左减右。胜平负按共同训练种子与场景计。先对每个场景的种子差求均值，再按场景有放回抽样"
        " 10,000 次，报告分位区间。单位为百分点。仅 T2 Full−DPX 全量为原预设主比较。"
        "五场区间只作描述。严格列是实测复位匹配的对数，不表示像素相同。U1 只按场景号比较。",
        table(["队列 · 对比", "同键", "场景", "胜/平/负", "差值", "95% 区间", "严格"],
              pair_section(load("paired_effects"))),
        "全量、严格子集、各训练种子及其他消融见 [配对明细](tables/paired_effects.csv)。",
        "## NF 与 D 的提起和终局",
    ]
    names = dict(both="均提对", left_only="仅 NF 提对", right_only="仅 D 提对", neither="均未提对")
    lifts = [r for r in load("paired_lifts") if r["contrast"] == "NF-D" and r["seed"] == "all"]
    check(len(lifts) == 8, "lift groups")
    items.append(table(["队列 · 提起", "对数", "均成功", "仅 NF", "仅 D", "均失败"],
                       ([r["queue"]+" · "+names[r["lift"]], r["cell_n"], r["both_success"],
                         r["left_only_success"], r["right_only_success"], r["neither_success"]] for r in lifts)))
    items.extend(["[逐场正确提起仍失败](tables/lift_without_success.csv) · [配对交叉表](tables/paired_lifts.csv)",
                  "## Recog 07 的操作阶段",
                  "无选择、提起及连续性按回合计。首选正确以已有明确选择为分母。放弃按合格错触事件计，"
                  "再探查以正确放弃为分母。后选正确以放弃后确实再选择的合格回合计。完成以提对为分母。"
                  "分母不一致，不能从条件比率单独归因。跟踪列为每场七轴跟踪 MAE 的中位数，单位 mrad。"])
    metrics = index(load("stage_metrics"), "queue", "mode", "seed", "stratum", "metric")
    rows = []
    for q in ("T1", "T2"):
        for m in ("V", "D", "NF", "Full", ACT):
            group = q, m, "all", "all"
            counts = [stage(metrics[group+(k,)]) for k in ("no_clear_selection", "selection_target", "rejection",
                      "reexploration", "later_correct", "correct_lift", "placement", "continuous")]
            mae = float(metrics[group+("arm_mae_mrad_median",)]["value"])
            rows.append([q+" · "+m, *counts, f"{mae:.3f}"])
    items += [table(["队列 · 策略", "无选择", "首选正确", "放弃", "再探查", "后选正确",
                    "提对", "提对后完成", "连续", "跟踪"], rows),
              "[首触、可读时刻、动作与遗漏统计](tables/stage_metrics.csv) · [跳变位置](tables/recog_tracking.csv)",
              "## UniVTAC 预抓持",
              "rough 和 plain 列为官方成功。平衡首达是两类首次到达正确区域的比例等权平均。"
              "末列为逐场全程跟踪 MAE 中位数，单位 mrad。下表与同种子表的 s0 属于同一批回合。"]
    for heading, values in (("所有可用种子", [r for r in load("compact_results") if r["queue"] == "U1"]),
                            ("共同种子 s0", load("single_seed_reference"))):
        rows = []
        for r in values:
            success = r["successes"] if "successes" in r else ratio(r)
            rows.append([r["mode"], success, r["rough"] if "rough" in r else r["rough_success"],
                         r["plain"] if "plain" in r else r["plain_success"],
                         f"{float(r['balanced_first_correct']):.1%}",
                         r["continuous"] if "continuous" in r else stage(metrics["U1", r["mode"], "0", "all", "strict_all"]),
                         f"{float(r['all_mae_mrad_median']):.3f}"])
        check(len(rows) == 6, "U1 rows")
        items += ["### "+heading, table(["策略", "官方", "rough", "plain", "平衡首达", "连续", "跟踪"], rows)]
    items += ["## FR3 验证集",
              "每格为七轴关节 RMSE（mrad）与夹爪开度 RMSE（归一化比例）。"
              "H200 上 F1 和外部 VT 分批保留各自协议。旧 Query、时间槽对照单列在 [版本索引](tables/historical_index.csv)。",
              table(["批次 · 策略", "Cap", "Draw", "Dispense", "Gauze"], fr3(load("fr3_results"))),
              "[逐种子与分母](tables/fr3_results.csv) · [逐轴](tables/fr3_axes.csv) · [配对差](tables/fr3_effects.csv)",
              "## 逐场景成败",
              "每格按 s0、s1、s2 排序。1 成功，0 失败，· 无该权重。U1 的类别沿用原场景，"
              "T1、T2 的数字是环境目标槽位 ID。所有模式详见 [场景表](tables/scene_results.csv)。"]
    data = index(load("scene_results"), "queue", "mode", "scene")
    for q, scenes in SCENES.items():
        methods = ["V", "D", "NF", "Full", ACT]+([DP] if q == "U1" else [])
        rows = []
        for sc in scenes:
            r = data[q, "NF", str(sc)]
            rows.append([sc, r["choice" if q == "U1" else "target_slot"],
                         *(score(data[q, m, str(sc)]) for m in methods)])
        items += ["### "+q, table(["场景", "类别" if q == "U1" else "槽位", *methods], rows)]
    return "\n\n".join(items)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    body = render(args.tables)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(body)
