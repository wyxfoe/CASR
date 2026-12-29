"""Read completed Adaptive audit exports. Add the post-hoc four-mode comparisons.

No checkpoint, dispatch client, simulator or sensor preprocessor is imported.
Units are the frozen scenes. Unpaired observations stay in the coverage table.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from adaptive_publication import md, fmt

FOUR = ("V", "D", "NF", "Full")
GROUPS = ("T2", "T1", "U1")
EFFECTS = (("NF", "V"), ("Full", "D"), ("D", "V"), ("Full", "NF"))
PAIR = (("NF", "V"), ("NF", "Full"), ("D", "V"), ("Full", "D"))
INTERACTION = "(Full-D)-(NF-V)"
STATUS = {"left": "仅 NF 成功", "right": "仅对照成功", "both": "同成功", "neither": "同失败",
          "all": "全体"}
METRICS = {"early": "首触前已发出选择请求", "unclear": "未明确选择", "reject": "放弃错误对象",
           "reexplore": "转向未探过对象", "choose_again": "放弃后首次明确选择", "choose_target": "其中选对",
           "lift": "正确提起", "place": "提起后完成", "lost": "正确提起未完成", "success": "官方成功"}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def bit(s):
    check(s in ("True", "False", "0", "1"), "unknown binary value")
    return int(s in ("True", "1"))


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def table(path, values):
    if not values:
        raise ValueError("empty export "+path.name)
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for v in values for k in v)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def paired_stat(values):
    # Each value is (scene, difference). Group the seed repeats *first*.
    blocks = defaultdict(list)
    for scene, d in values:
        blocks[scene].append(d)
    units = [100 * sum(ds)/len(ds) for _, ds in sorted(blocks.items())]
    ds = [d for _, d in values]
    low = high = None
    if len(units) >= 2:
        rng = np.random.default_rng(20261229)
        draws = rng.choice(units, (10000, len(units))).mean(axis=1)
        low, high = np.percentile(draws, (2.5, 97.5)).tolist()
    return dict(pairs=len(ds), scenes=len(units), wins=sum(d > 0 for d in ds),
                ties=sum(d == 0 for d in ds), losses=sum(d < 0 for d in ds),
                delta_pp=float(np.mean(units)) if units else None,
                pooled_pp=100*sum(ds)/len(ds) if ds else None, low_pp=low, high_pp=high)


def effects(s):
    a = {f"{left}-{right}": s[left]-s[right] for left, right in EFFECTS}
    a[INTERACTION] = a["Full-D"]-a["NF-V"]
    check(a[INTERACTION] == a["Full-NF"]-a["D-V"], "interaction mismatch")
    return a


def registry(plan, episodes, resets):
    keys = {}
    for r in plan:
        q, scene, seed, m = r["queue"], int(r["scene_id"]), int(r["train_seed"]), r["mode"]
        k = q, scene, seed, m
        check(k not in keys and q in GROUPS and seed in (0, 1, 2), "invalid plan")
        keys[k] = r["config_hash"]
    arms = defaultdict(dict)
    for q, scene, seed, m in keys:
        arms[q, scene, seed]
    for r in episodes:
        q, scene, seed, m = r["queue"], int(r["scene"]), int(r["seed"]), r["mode"]
        block = arms[q, scene, seed]
        check(keys.get((q, scene, seed, m)) == r["config_hash"] and m not in block, "invalid audited key")
        bit(r["success"])
        block[m] = r
    matches = {}
    for r in resets:
        k = r["queue"], int(r["scene"]), int(r["seed"]), *sorted((r["a"], r["b"]))
        check(k not in matches and int(r["matched_plans"]) > 0, "missing common noise")
        matches[k] = bool(bit(r["matches_reset"]))
    for key, block in arms.items():
        for m in FOUR:
            check((*key, m) in keys, "incomplete four-way plan")
        for a, b in combinations(sorted(block), 2):
            check((*key, a, b) in matches, "missing reset evidence")
    return arms, matches


def quartet(arms, matches):
    coverage, pairs, stats = [], [], []

    def strict(k, modes):
        return all(matches[(*k, a, b)] for a, b in combinations(sorted(modes), 2))

    for k, block in sorted(arms.items()):
        q, scene, seed = k
        tag = dict(queue=q, scene=scene, seed=seed)
        vals = {m: bit(block[m]["success"]) for m in FOUR if m in block}
        complete = len(vals) == 4
        coverage.append(dict(**tag, missing=" ".join(m for m in FOUR if m not in block),
                             common=complete, strict=strict(k, FOUR) if complete else None,
                             **{m: vals.get(m) for m in FOUR}, **(effects(vals) if complete else {})))
        for a, b in PAIR:
            if a in block and b in block:
                pairs.append(dict(**tag, contrast=a+"-"+b, strict=strict(k, (a, b)),
                                  left=vals[a], right=vals[b], diff=vals[a]-vals[b]))
    for q in GROUPS:
        for design in ("quartet", "available_pair"):
            controls = (*[a+"-"+b for a, b in EFFECTS], INTERACTION) if design == "quartet" else (
                a+"-"+b for a, b in PAIR)
            for contrast in controls:
                ready = ([r for r in coverage if r["queue"] == q and r["common"]] if design == "quartet"
                         else [r for r in pairs if r["queue"] == q and r["contrast"] == contrast])
                for subset in ("all", "strict"):
                    for seed in ("all", 0, 1, 2):
                        selected = [r for r in ready if (subset == "all" or r["strict"])
                                    and (seed == "all" or r["seed"] == seed)]
                        tag = dict(queue=q, design=design, contrast=contrast, subset=subset, seed=seed)
                        value = contrast if design == "quartet" else "diff"
                        counts = {}
                        if contrast != INTERACTION:
                            left, right = contrast.split("-") if design == "quartet" else ("left", "right")
                            counts = dict(left_num=sum(r[left] for r in selected), right_num=sum(r[right] for r in selected))
                        stats.append(dict(**tag, **counts, **paired_stat([(r["scene"], r[value]) for r in selected])))
    return coverage, pairs, stats


def classify(r):
    # (numerator, eligible observations, unknown observations, ineligible)
    def binary(value, eligible=True):
        if not eligible:
            return (0, 0, 0, 1)
        if value is None:
            return (0, 0, 1, 0)
        return int(value), 1, 0, 0

    def event(key):
        a, b, u, x = (int(r[f"{key}_{s}"]) for s in ("num", "den", "unknown", "ineligible"))
        check(0 <= a <= b and min(u, x) >= 0, "event counts")
        return a, b, u, x

    success, lift = bit(r["success"]), bit(r["correct_lift"])
    has_choice = bool(r["selection_request_t"])
    check(has_choice != bool(bit(r["no_clear_selection"])), "selection status")
    clock = r["first_touch_tick"]
    before = bool(has_choice and 5*int(r["selection_request_t"]) < int(clock)) if clock else None
    confirmed = r["first_rejection_confirm_i"]
    after = bool(confirmed and has_choice and int(r["selection_request_t"]) >= int(confirmed))
    correct = None if r["selection_target"] not in ("0", "1") else int(r["selection_target"])
    return dict(early=binary(before), unclear=binary(not has_choice), reject=event("rejection"),
                reexplore=event("reexploration"), choose_again=binary(after, bool(confirmed)),
                choose_target=binary(correct, after), lift=binary(lift), place=binary(success, bool(lift)),
                lost=binary(lift and not success), success=binary(success))


def phase(arms, pairs):
    cases, groups, steps = [], [], []
    for q in ("T2", "T1"):
        for other in ("Full", "V"):
            name = "NF-"+other
            cohort = [r for r in pairs if r["queue"] == q and r["contrast"] == name]
            for row in cohort:
                block = arms[q, row["scene"], row["seed"]]
                l, r = block["NF"], block[other]
                lift = bit(l["correct_lift"]), bit(r["correct_lift"])
                verdict = ("neither", "right", "left", "both")
                outcome = verdict[2*row["left"]+row["right"]]
                selected = {}
                for key, e in (("nf", l), ("other", r)):
                    selected.update({key+"_"+k: e[k] for k in (
                        "selection_timing", "first_touch_tick", "first_read_request_t", "first_rejection_confirm_i",
                        "selection_request_t", "selection", "correct_lift", "target_lift_i", "steps")})
                cases.append(dict(**row, direction=outcome, lift=verdict[2*lift[0]+lift[1]], **selected))
            for subset in ("all", "strict"):
                focus = [r for r in cases if r["queue"] == q and r["contrast"] == name
                         and (subset == "all" or r["strict"])]
                for outcome in STATUS:
                    base = dict(queue=q, contrast=name, subset=subset, direction=outcome)
                    chosen = [r for r in focus if outcome == "all" or r["direction"] == outcome]
                    groups.append(dict(**base, n=len(chosen),
                                       **{k: sum(r["lift"] == k for r in chosen)
                                          for k in ("left", "right", "both", "neither")}))
                    for m in ("NF", other):
                        data = [classify(arms[q, r["scene"], r["seed"]][m]) for r in chosen]
                        for metric in METRICS:
                            a, b, u, x = (sum(d[metric][j] for d in data) for j in range(4))
                            steps.append(dict(**base, mode=m, n=len(chosen), metric=metric,
                                              num=a, den=b, unknown=u, ineligible=x))
    return cases, groups, steps


def render(coverage, stats, groups, steps, n):
    out = ["# NF 与直接反馈的同键复核", ("本表是中途快照，不能视作最终结果。" if n < 660 else
           "本表覆盖冻结批次全部开发回合。")+
           "观察到早期结果后增加的描述性复核，不更换唯一主比较 T2 的 Full − DPX。"
           "四组均有结果才纳入同键对照。两两配对另保留所有有效键。"]
    for q in GROUPS:
        rows_ = [r for r in coverage if r["queue"] == q]
        ready = [r for r in rows_ if r["common"]]
        nstrict = sum(r["strict"] for r in ready)
        out.extend([f"## {q}　四组齐备 {len(ready)}/{len(rows_)} 组，严格配对 {nstrict} 组",
                    "按场景内种子取均值，再对场景等权。重采样单位是场景，共 10,000 次。"
                    "胜平负按种子与场景逐键计。交互项只给符号计数。"
                    "四项差与交互的逐种子估计及严格子集见 [effects.csv](effects.csv)。"])
        lines = []
        for r in stats:
            if r["queue"] != q or r["seed"] != "all" or r["subset"] != "all":
                continue
            cnt = r["pairs"]
            sides = (f'{r["left_num"]}/{cnt}，{r["right_num"]}/{cnt}'
                     if cnt and "left_num" in r else "—")
            signs = f'{r["wins"]}/{r["ties"]}/{r["losses"]}' if cnt else "N/A"
            lines.append(["四组" if r["design"] == "quartet" else "两两", r["contrast"],
                          r["scenes"], sides, signs, fmt(r["delta_pp"], 1, True),
                          f'[{fmt(r["low_pp"],1)}, {fmt(r["high_pp"],1)}]' if r["low_pp"] is not None else "N/A"])
        out.append(md(["条件","比较","场景","左、右完成数","正/平/负","差值 pp","95% 场景区间"],lines))
    out.extend(["[四组覆盖](coverage.csv)逐键保留缺失模式。配对复核要求噪声协议相同。严格子集另要求同种子各组实测初态满足原判据。"
                "不齐时总成功数之差与场景等权估计可能不同。交互项同时按 (Full−D)−(NF−V) 和 (Full−NF)−(D−V) 求值。"
                "单独训练时参数量与优化路径不同，差值不能证明触觉干扰或梯度竞争。",
                "## Recog 07 配对中的提起和完成", "按两两有效键划分。行中“仅”描述官方成功归属，列中“仅”描述正确提起归属。"])
    out.append(md(["组","比较","官方结果","配对","仅 NF 提起","仅对照提起","都提对","均未提对"],
                  [[r["queue"],r["contrast"], STATUS[r["direction"]],r["n"],r["left"],r["right"],
                    r["both"],r["neither"]] for r in groups if r["subset"] == "all"]))
    out.extend(["[同键记录](discordance.csv)可按方向定位原始录像。[阶段计数](stages.csv)保留全体和每类分歧的合格、未知、不适用数。",
                "下表的每格为分子/合格分母，括号内为未知数。首触前按发出选择请求的时刻比较。"
                "没有明确选择且记录到接触，记为未在首触前选择。未确认接触则时序未知。"
                "错触放弃和转向未探过对象按合格事件计，另列在首次确认放弃时或之后发出首次明确选择的回合及其中选对的回合。"
                "两种分母不可相加。条件放置只统计正确提起的回合。"])
    for q in ("T2","T1"):
        for other in ("Full", "V"):
            name = "NF-"+other
            cells = {(r["direction"],r["mode"],r["metric"]):
                     (f'{r["num"]}/{r["den"]}' if r["den"] else "N/A")+f' ({r["unknown"]})'
                     for r in steps if r["queue"] == q and r["contrast"] == name and r["subset"] == "all"}
            cols = [(g,m) for g in ("all","left","right") for m in ("NF",other)]
            out.extend([f"### {q}　{name}", md(["阶段"]+[STATUS[g]+" · "+m for g,m in cols],
                [[label]+[cells[g,m,k] for g,m in cols] for k,label in METRICS.items()])])
    return "\n\n".join(out)+"\n"


def field_guide(data, records):
    from adaptive_publication import fraction, pct, wtl, indexed, T_MODES, U_MODES, TM, UNI

    summaries = rows(data/"summary.csv")
    s = indexed(summaries, "queue mode seed")
    paired = rows(data/"paired.csv")
    p = indexed(paired, "queue contrast metric subset seed")
    validity = rows(data/"reset_differences.csv")
    fr = indexed(rows(data/"fr3_summary.csv"), "task mode seed")
    clocks = indexed([r for r in rows(data/"timing_steady.csv") if r["phase"]=="local_plan"], "task mode")
    parts = ["# 原计划的完整成败、种子、配对和同机性能",
             f"复核了 {len(records)}/660 场开发闭环。" +
             ("当前为未完成快照。各行只计算已有效的结果。" if len(records)<660 else "冻结清单已齐。")+
             "每一场只贡献一个官方终局。右侧的种子列是总体的拆分。"]
    seeds = ("0","1","2")
    for q in GROUPS:
        subset = [r for r in validity if r["queue"] == q]
        n = sum(bit(r["matches_reset"]) for r in subset)
        parts.extend([f"## {q}　全量与配对",
                      f"跨模式实测复位严格相同 {n}/{len(subset)} 对。一个场景包含多个训练种子，每个种子还可形成多个模式对。"])
        panel = []
        for m in (U_MODES if q=="U1" else T_MODES):
            r = s[q,m,"all"]
            panel.append([m, fraction(r,"success", True), *[fraction(s[q,m,a]) for a in seeds],r["scenes"]])
        parts.append(md(["策略","官方成功","种子 0","种子 1","种子 2","场景"],panel))
        grid = []
        for r in paired:
            if (r["queue"],r["metric"],r["subset"],r["seed"]) != (q,"success","all","all"):
                continue
            contrast = r["contrast"]
            strict = p[q,contrast,"success","strict","all"]
            values = [p[q,contrast,"success","all",a] for a in seeds]
            ci = ("["+fmt(r["ci95_low_pp"],1)+", "+fmt(r["ci95_high_pp"],1)+"]"
                  if r["ci95_low_pp"] else "N/A")
            grid.append([contrast, r["pairs"],r["clusters"], wtl(r),fmt(r["delta_pp"],1,True),ci,
                         " / ".join(fmt(x["delta_pp"],1,True) for x in values),
                         f'{strict["pairs"]} · '+fmt(strict["delta_pp"],1,True)])
        parts.append(md(["差值","键","场景","胜/平/负","差 pp","95% 场景区间","种子 0 / 1 / 2 差 pp","严格键 · 差 pp"],grid))
        parts.append("各模式可用数不同，差值只在同场同种子的可用配对中计算。先在场景内取种子均值，再对不同初态等权。"
                     "严格键另核对实测初态，无合格键时不计算差值。交互行的胜平负是差值为正、零、负的次数。")
        if q=="U1":
            grid=[]
            for m in U_MODES:
                r=s[q,m,"all"]
                grid.append([m,fraction(r,"rough_success"),fraction(r,"plain_success"),pct(r["balanced_first_correct"]),
                             fraction(r,"strict_all"),fmt(r["rewrite8_mrad_median"],3),fmt(r["all_mae_mrad_median"],3)])
            parts.append(md(["策略","粗糙成功","光滑成功","平衡首达","全程连续","第 2 块改写","跟踪 MAE"],grid))
            parts.append("后两列为 mrad 中位数。平衡首达将两类首次到达正确率等权。连续性不代替官方操作成功。")
    parts.extend(["## F1　逐任务和训练种子", "七轴为未来 16 步的 RMSE，单位 mrad。夹爪按原生归一化开度，1 表示打开。"
                  "每格按种子 0、1、2 列出。合并值先累加平方误差与样本数再开方。NF 未评估。"])
    grid=[]
    for t in ("cap","draw","dispense","gauze"):
        for m in ("V","D","IS","Full"):
            r=fr[t,m,"all"]
            grid.append([t.title(),m," / ".join(fmt(fr[t,m,a]["joint_rmse_mrad"],3) for a in seeds),
                         fmt(r["joint_rmse_mrad"],3)," / ".join(fmt(fr[t,m,a]["gripper_rmse"],5) for a in seeds),
                         fmt(r["gripper_rmse"],5),r["demos"]])
    parts.append(md(["任务","策略","七轴 0 / 1 / 2","七轴合并","夹爪 0 / 1 / 2","夹爪合并","示范"],grid))
    parts.extend(["## 本地完整规划",
                 "独占 NVIDIA H200，batch 1，20 次预热、100 次同步测量。视觉编码 BF16 autocast，"
                 "冻结特征 FP16 存取，策略 FP32 且无 autocast。显存为 PyTorch 分配峰值，含常驻权重。"
                 "每次测量含传感编码和 20 次速度评估，不含仿真渲染及网络传输。"])
    grid=[]
    for task in (TM, UNI):
        for m in ("V","D","IS","Full","DPX","NF"):
            key = task,m
            if key not in clocks:
                continue
            r=clocks[key]
            check(r["device"]=="NVIDIA H200" and int(r["n"])==100 and int(r["warmup"])==20,
                  "timing cohort mismatch")
            grid.append(["Recog 07" if task==TM else "UniVTAC",m,f'{int(r["params"]):,}',
                         fmt(r["p50"],2),fmt(r["p95"],2),fmt(int(r["peak_allocated_bytes"])/2**30,3),
                         f'{r["over_deadline"]}/{r["n"]}'])
    parts.append(md(["任务","策略","策略参数","P50 ms","P95 ms","峰值 GiB","超预算"],grid))
    parts.append("Recog 07 的 NF 没有同条件计时。UniVTAC 未训练 IS、DPX。两平台前缀时长为 200 和 133.33 ms。"
                 "线上跨机请求等待时暂停仿真，不能用本地时延推断部署实时性。")
    return "\n\n".join(parts)+"\n"


def generate(data, out, plan):
    records = rows(data/"episodes.csv")
    arms, matches = registry(rows(plan), records, rows(data/"reset_differences.csv"))
    c, pairs, stats = quartet(arms, matches)
    cases, groups, steps = phase(arms, pairs)
    out.mkdir(parents=True, exist_ok=False)
    for k, v in (("coverage", c), ("pairs", pairs), ("effects", stats), ("discordance",cases),
                 ("breakdown",groups), ("stages",steps)):
        table(out/(k+".csv"),v)
    (out/"README.md").write_text(render(c, stats, groups, steps, len(records)), encoding="utf8")
    (out/"measured.md").write_text(field_guide(data, records), encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--plan",type=Path)
    a = ap.parse_args()
    generate(a.data, a.out, a.plan or a.data/"rollout_plan.csv")
