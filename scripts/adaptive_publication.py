"""Turn the signed Adaptive packet into the Chinese results and recording index.

Uses only the Python standard library and the portable packet. Full drafts
require complete evidence. --preview is explicitly marked at all entry points.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import median


TM = "recog07"
UNI = "univtac_grasp_classify"
T_MODES = "V D SS SD IS Full NF NH DPX POS".split()
U_MODES = "V D Full NF".split()
TASKS = "cap draw dispense gauze".split()
F_MODES = "V D IS Full".split()
TITLES = dict(T1="已知场景回归", T2="新增开发初态", U1="UniVTAC 表面分类")
NA = "N/A"


def pct(x):
    return f"{100*float(x):.1f}%" if x not in ("", None) else NA


def fmt(x, n=2, signed=False):
    if x is None or x == "":
        return NA
    y = float(x)
    if abs(y) < .5*10**(-n):
        y = 0.
    return f"{y:+.{n}f}" if signed else f"{y:.{n}f}"


def fraction(r, metric="success", with_pct=False):
    n, d = r[metric+"_num"], r[metric+"_den"]
    if not d or int(d) == 0:
        return NA
    if not 0 <= int(n) <= int(d):
        raise ValueError("invalid denominator")
    return f"{n}/{d}" + (" (" + pct(int(n)/int(d)) + ")" if with_pct else "")


def ci(r, unit="_pp", digits=1):
    l, h = r["ci95_low"+unit], r["ci95_high"+unit]
    return f"[{fmt(l,digits)}, {fmt(h,digits)}]" if l and h else NA


def wtl(r):
    return "/".join(r[k] for k in ("wins", "ties", "losses")) if int(r["pairs"]) else NA


def md(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|:---|" + "---:|" * (len(headers)-1)]
    for row in rows:
        items = list(row)
        if len(headers) != len(items):
            raise ValueError(f"column count {headers!r}, {items!r}")
        lines.append("| " + " | ".join(str(x).replace("|", "\\|") for x in items) + " |")
    return "\n".join(lines)


def tex_table(caption, label, header, rows, notes):
    def tr(cells):
        if len(cells) != len(header):
            raise ValueError("column count")
        return " & ".join(str(x).replace("%", r"\%") for x in cells) + r" \\"
    return "\n".join([
        r"\begin{table*}[t]", r"\centering\small", r"\caption{"+caption+"}", r"\label{tab:adaptive-"+label+"}",
        r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l"+"r"*(len(header)-1)+"}",
        r"\toprule", tr(header), r"\midrule", *(tr(row) for row in rows),
        r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
        r"\begin{minipage}{0.96\textwidth}\footnotesize "+notes+r"\end{minipage}", r"\end{table*}", ""])


def indexed(records, fields):
    keys = fields.split()
    result = {tuple(r[k] for k in keys):r for r in records}
    if len(result) != len(records):
        raise ValueError("duplicate records "+fields)
    return result


class Packet:
    def __init__(self, folder, preview=False):
        self.path = Path(folder)
        self.meta = json.loads((self.path/"packet.json").read_bytes())
        if not self.meta["sealed"] and not preview:
            raise ValueError("unsealed input")
        self.draft = not self.meta["sealed"]
        self.files = self.meta["files"]
        for name, spec in self.files.items():
            p = self.path/name
            if Path(name).name != name or p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest() != spec["sha256"]:
                raise ValueError("tampered packet "+name)
        self.r = indexed(self.rows("summary"), "queue mode seed")
        self.p = indexed(self.rows("paired"), "queue contrast metric subset seed")
        self.f = indexed(self.rows("fr3_summary"), "task mode seed")
        self.t = indexed(self.rows("timing_steady"), "task mode phase")
        self.l = indexed(self.rows("online_latency"), "queue mode seed clock")
        self.e = indexed(self.rows("episodes"), "queue mode seed scene")

    def raw(self, name):
        name = name if name in self.files else name+".gz"
        data = (self.path / name).read_bytes()
        if name.endswith(".gz"):
            data = gzip.decompress(data)
        if hashlib.sha256(data).hexdigest() != self.files[name]["original_sha256"]:
            raise ValueError("uncompressed hash "+name)
        return data

    def rows(self, table):
        return list(csv.DictReader(io.StringIO(self.raw(table+".csv").decode("utf8"))))

    def stats(self, group, m, seed="all"):
        return self.r[group, m, str(seed)]

    def pair(self, group, c, subset="all", metric="success", seed="all"):
        return self.p[group, c, metric, subset, str(seed)]

    def contrasts(self, group):
        return [c for g,c,y,u,s in self.p if (g,y,u,s)==(group,"success","all","all")]

    def paired_rows(self, group, contrasts=None):
        for c in contrasts or self.contrasts(group):
            all_ = self.pair(group,c)
            strict = self.pair(group,c,"strict")
            yield [c, all_["pairs"], all_["clusters"], wtl(all_), fmt(all_["delta_pp"],1,True),
                   ci(all_), strict["pairs"], fmt(strict["delta_pp"],1,True), ci(strict)]

    def scores(self, group):
        for m in U_MODES if group=="U1" else T_MODES:
            r = self.stats(group, m)
            yield [m, fraction(r,with_pct=True), *(fraction(self.stats(group,m,s)) for s in range(3))]

    def scenes(self, group):
        start, end = dict(T1=(9000,9005),T2=(9100,9115),U1=(8800,8805))[group]
        for i in range(start,end):
            cells = [i]
            for m in U_MODES if group=="U1" else T_MODES:
                seeds = [self.e.get((group,m,str(s),str(i))) for s in range(3)]
                cells.append("".join(("✓" if a["success"]=="True" else "×") if a else "·" for a in seeds))
            yield cells

    def timing(self):
        cold = indexed(self.rows("timing_cold"),"task mode")
        for (t,m),row in cold.items():
            a = self.t[t,m,"local_plan"]
            def value(phase):
                r = self.t.get((t,m,phase))
                return fmt(r["p50"],2)+"/"+fmt(r["p95"],2) if r else NA
            yield [("Recog" if t==TM else "Uni")+" "+m, fmt(float(row["params"])/1e6,3),
                   *[value(k) for k in ("current","past","touch","velocity20","local_plan")],
                   a["over_deadline"]+"/"+a["n"], fmt(int(a["peak_allocated_bytes"])/2**20,1),
                   fmt(row["cold_start_ms"],1)]

    def utable(self):
        for m in U_MODES:
            r = self.stats("U1",m)
            yield [m, fraction(r,with_pct=True), fraction(r,"rough_success"), fraction(r,"plain_success"),
                   pct(r["balanced_first_correct"]), fraction(r,"strict_second"), fraction(r,"strict_all"),
                   fmt(r["rewrite8_mrad_median"]),fmt(r["jump8_mrad_median"]),
                   fmt(r["block2_mae_mrad_median"],3),fmt(r["all_mae_mrad_median"],3)]

    def fr3(self, metric):
        return [[m, *(fmt(self.f[t,m,"all"][metric], 3 if metric.startswith("joint") else 5)
                       for t in TASKS)] for m in F_MODES]

    def online(self):
        for group in ("T2","T1","U1"):
            for mode in U_MODES if group=="U1" else T_MODES:
                a = self.l.get((group,mode,"all","roundtrip_ms"))
                if not a:
                    continue
                def clock(k):
                    v = self.l.get((group,mode,"all",k))
                    return fmt(v["p50"],1)+"/"+fmt(v["p95"],1) if v and int(v["n"]) else NA
                yield [group+" "+mode, a["n"], *(clock(k) for k in ("pack_ms","compute_ms","client_ms","roundtrip_ms")),
                       a["over_deadline"]+"/"+a["n"],fmt(a["maximum"],1)]


def packet_link(p, name):
    actual = name if name in p.files else name+".gz"
    if actual not in p.files:
        raise ValueError("missing linked evidence "+name)
    return f"[{actual}](data/{actual})"


def failure_counts(rows):
    """Partition observed official failures using existing native monitor fields.

    First occurrence is over the whole trace. Do not infer contact loss, a
    misaligned grasp, or a cause from failure to meet one of the conditions.
    """
    bins = [0, 0, 0, 0]
    remaining = []
    for row in rows:
        if row["success"] == "True":
            continue
        if row["success"] != "False" or row["stable_i"] != "":
            raise ValueError("unknown or contradictory terminal outcome")
        lift, geometry, free = (int(row[k]) if row[k] != "" else None
                                for k in ("target_lift_i", "geometry_i", "released_i"))
        end = int(row["steps"])
        if (any(i is not None and not 0 <= i <= end for i in (lift, geometry, free))
                or (free is not None and (geometry is None or free < geometry))
                or int(row["correct_lift"]) != int(lift is not None)):
            raise ValueError("inconsistent placement fields")
        if lift is None:
            bins[0] += 1
        else:
            remaining.append((end-lift)/20.)
            bins[1 if geometry is None else 2 if free is None else 3] += 1
    return [sum(bins), *bins, fmt(median(remaining)) if remaining else NA]


def insights(p):
    table = p.rows("visibility")
    out = []
    for group in ("T2","T1"):
        for mode in T_MODES:
            r = p.stats(group, mode)
            visible = [item for item in table if (item["queue"],item["mode"],item["selection_request"])
                       == (group,mode,"False")]
            recovered = [v for v in visible if v["history_supplies_position"]=="True"]
            if len(visible) != int(r["history_before_n"]) or len(recovered) != int(r["history_positive"]):
                raise ValueError("visibility count mismatch")
            out.append([group+" "+mode, r["visibility_measured"], r["visibility_insufficient"],
                        r["visibility_no_selection"], len(visible), sum(v["hidden_both"]=="True" for v in visible),
                        r["history_eligible"], len(recovered), r["history_unknown"],
                        len({(v["seed"],v["scene"]) for v in recovered}),
                        sum(v["at_or_after_read"]=="True" for v in recovered), fraction(r,"history_at_selection")])
    return out


def gate_tables(p):
    """Separate action-issuing requests, physical events, and failed-only follow-up."""
    events = {"tactile_readable": "触觉首次可读", "first_clear_choice": "发出首次选择",
              "withdrawal_confirmed": "确认首次放弃", "reexploration_motion": "发出首次转向（含回访）",
              "target_root_lift": "正确提起", "placement_geometry": "入碗几何", "first_arrival": "首次到垫"}
    labels = {"gf": "反馈", "gq": "查询", "gh": "历史"}
    by_key = {}
    for c in p.rows("contacts"):
        if not c["next_motion_request_t"]:
            continue
        k = tuple(c[x] for x in ("queue", "mode", "seed", "scene"))
        if k not in by_key or int(c["event"]) < int(by_key[k]["event"]):
            by_key[k] = c
    visits = []
    for queue in ("T2", "T1"):
        turned = [k for k in by_key if k[0] == queue]
        for k in turned:
            row = by_key[k]
            if (row["rejection"] != "1" or row["reexploration"] not in ("0","1")
                    or row["next_motion_request_t"] != p.e[k]["first_next_motion_request_t"]):
                raise ValueError("first redirection clock mismatch")
        visits.append([queue, len(turned), sum(by_key[k]["reexploration"]=="1" for k in turned),
                       sum(by_key[k]["reexploration"]=="0" for k in turned)])
    axes = []
    for r in p.rows("online_gate_axes"):
        if r["mode"] == "Full":
            axes.append([r["queue"], labels[r["gate"]], r["with_variance"]+"/"+r["episodes"],
                         *[fmt(r["episode_median_"+v], 3) for v in ("p05","p50","p95")],
                         *[pct(r["episode_mean_"+v+"_share"]) for v in ("request_t","tau","action","interaction")]])
    records = []
    for r in p.rows("event_gate_summary"):
        if r["mode"] != "Full":
            continue
        counts = [int(r[x]) for x in ("missing_event","no_prior","no_follow","paired")]
        if sum(counts) != int(r["episodes"]):
            raise ValueError("gate denominator mismatch")
        records.append([r["queue"], labels[r["gate"]], events[r["event"]], *counts,
                        fmt(r["median_delta"],4,True), fmt(r["median_abs_delta"],4)])
    return [
        "## Full 在闭环请求中的门值",
        "先按回合计算有效门值的分位数，再跨回合取中位数。方差份额在有变化的回合上等权平均。"
        "剩余项包括各轴交互。物理控制时刻、积分流时间和未来动作位置是三个不同维度。",
        md(["组别","门","有变化/总数","P05","P50","P95","请求时刻","流时间","动作位置","剩余"], axes),
        "### 事件与前一规划请求的差值",
        "每个回合每种事件至多一次。对选择和转向使用发出动作的请求，其他事件使用不早于标记的首个规划时刻。"
        "每个请求先平均 20 次速度调用和 16 个动作位置。差值取当前请求减前一个请求，末两列仅汇总有效配对。"
        "U1 首次正确到垫即终止，首达后的配对全部来自先到错误垫的失败回合。",
        md(["组别","门","事件","无事件或未知","缺前项","缺当项","配对","差值中位数","绝对差中位数"], records),
        "下表按回合复核全部策略的首次转向事件。在正确放弃错误瓶盖后，转向另一瓶盖可能是回访。"
        "门值表按转向时刻取样，前文的再探查指标只把此前未探过的下一瓶盖计为正确再探查。",
        md(["组别","有转向记录","此前未探过","回访"], visits),
        "各策略原始分母和请求级差值见 "+packet_link(p,"event_gate_summary.csv")+" 与 "
        +packet_link(p,"event_gate_pairs.csv")+"。门值与阶段共变不能单独证明行为收益。"]


def split_lifts(keys, counts):
    """Split official outcome differences by paired lift evidence, never re-score a trial."""
    # Four lift states by three official outcomes (left win, tie, right win).
    grid = [[0, 0, 0] for _ in range(4)]
    for left, right in keys:
        for trial in (left, right):
            if trial["success"] not in ("True","False") or trial["correct_lift"] not in ("1","0"):
                raise ValueError("unobserved lift or task outcome")
        lift = 2*int(left["correct_lift"]) + int(right["correct_lift"])
        outcome = (left["success"]=="True") - (right["success"]=="True")
        grid[lift][1-outcome] += 1
    values = tuple(sum(column) for column in zip(*grid))
    if values != tuple(int(counts[k]) for k in ("wins","ties","losses")) or sum(values)!=int(counts["pairs"]):
        raise ValueError("lift partition differs from official pairs")
    # A success with no lift evidence, if present, must not count as a successful lift.
    return [int(counts["pairs"]), sum(grid[2]), sum(grid[1]), sum(grid[3]), sum(grid[0]),
            grid[2][0], grid[1][2], grid[3][0], grid[3][2],
            grid[1][0]+grid[0][0], grid[2][2]+grid[0][2]]


def lift_contrasts(p, group):
    for c in p.contrasts(group):
        if c.startswith("("):
            continue
        left, right = c.split("-")
        matched = [(row, p.e[group,right,seed,scene])
                   for (q,mode,seed,scene),row in p.e.items()
                   if q==group and mode==left and (group,right,seed,scene) in p.e]
        yield [c, *split_lifts(matched, p.pair(group,c))]


def render_results(p):
    lines = ["# 开发实验完整数字附表",
             "按场景内相同训练种子配对，再对独立初态等权。置信区间使用场景级 10,000 次配对重采样，"
             "随机种子 20261229。三次训练复用同一批场景。T1 和 U1 各只有 5 个场景。"
             "单场的三次运行没有提供三个独立环境。N/A 表示无合格分母或数据不足。",
             "**唯一预先指定的主要机制比较**是 T2 官方成功率 Full − DPX。"
             "胜、平、负按场景与训练种子计。差值与区间单位为百分点。严格子集要求复位关节、"
             "物体及目标位姿逐项相同，四元数先对齐符号。严格子集可能改变可比较场景的构成。"
             "交互项按 (Full − IS) − (SD − SS) 逐键计算，胜负指该量的正负。"]
    for q in ("T2","T1","U1"):
        lines.extend([
            f"## {q} · {TITLES[q]}",
            md(["策略","官方成功","seed 0","seed 1","seed 2"],p.scores(q)),
            md(["对比","配对数","簇数","胜/平/负","差值","95% 区间","严格对数","严格差值","严格区间"],p.paired_rows(q)),
            "每格从左到右为训练种子 0、1、2。✓ 表示成功，× 表示未成功，· 表示未核验。",
            md(["场景",*(U_MODES if q=="U1" else T_MODES)],p.scenes(q))])
        if q=="U1":
            lines.extend([
                "### 表面分类与控制",
                "平衡首达为粗糙、光滑两类首次到达正确比例的算术平均。粗糙与光滑列为官方成功次数。"
                "后二者不能代替首达。二次重规划与全程沿用各自的联合连续性门槛。"
                "误差单位为 mrad，汇总先按回合再取中位数。改写对齐两次规划的同一物理时刻，跳变比较相邻下发目标。",
                md(["策略","成功","粗糙","光滑","平衡首达","二次达标","全程达标","改写","跳变","第二块 MAE","全程 MAE"],p.utable()),
                md(["策略","粗糙首达","光滑首达","总体首达","成功且连续"],
                   ([m, *(fraction(p.stats(q,m),k) for k in ("rough_first_correct","plain_first_correct",
                                                              "first_correct","joint"))] for m in U_MODES))])
            continue
        group = [(m, p.stats(q,m)) for m in T_MODES]
        lines.extend([
            "### 首次选择、提起与放置",
            "首探与首次明确选择分别按合格回合计。条件放置只对正确提起者计算，"
            "另列全回合的正确提起但未完成比例。机械臂跟踪 MAE 为七关节回合均值的中位数，单位 mrad。",
            md(["策略","首探正确","首选正确","无明确选择","正确提起","条件放置","提起未成","连续达标","MAE"],
               ([m, *(fraction(r,k) for k in ("first_probe_target","selection_target","no_clear_selection",
                     "correct_lift","placement","correct_lift_without_success","continuous")),
                 fmt(r["arm_mae_mrad_median"])] for m,r in group)),
            "### 两边的正确提起与官方胜负",
            "每对按两边是否提对目标划入四类。后六列按胜方提起证据拆分同一批官方胜负。"
            "单提胜表示只有胜方提对，双提胜表示双方都提对但只有一方完成。"
            "无提胜表示胜方未记录到正确提起。每侧三列之和应等于该侧完整任务的单独胜出数。"
            "这项事后核对保留全部成败，不能将进入某一阶段后的比较解释为因果效应。",
            md(["对照","配对","仅左提","仅右提","均提","均未提","左单提胜","右单提胜",
                "左双提胜","右双提胜","左无提胜","右无提胜"],lift_contrasts(p,q)),
            "### 未成功的回合停在哪一步",
            "每行按官方失败回合计，四列互斥。未记录到正确提起的回合单列。"
            "其余按全程最远达到的官方条件分类，依次看目标入碗几何、满足几何时达到释放判据、持续稳定。"
            "这些状态不能单独确定夹持或放置失败的原因。最后一列仅在提起后未成功的回合上统计，"
            "给出首个正确提起状态到终止的仿真时间中位数，单位为秒。",
            md(["策略","失败数","未正确提起","提起但未达几何","达到几何未达释放","已达释放未稳定","提起至终止"],
               ([m, *failure_counts(v for (g, mode, _, _),v in p.e.items() if g == q and mode == m)]
                for m in T_MODES)),
            "### 试探后的动作",
            "放弃、再探查、重复触碰与转向均按对应合格事件计，同一回合可贡献多个事件。"
            "统计分母、未满足前提与无法判断的数量见 [summary.csv](data/summary.csv)。",
            md(["策略","接触事件","正确放弃","再探查","重复触碰","可读后转向","目标槽 0 成功","槽 1","槽 2"],
               ([m,r["contacts"],*(fraction(r,k) for k in
                    ("rejection","reexploration","repeated","new_motion_after_read",
                     "slot0_success","slot1_success","slot2_success"))] for m,r in group)),
            "### 首次明确选择对应的规划请求",
            "以发出动作块的时刻计。执行途中发生接触不能影响已经生成的动作。可读表示本次请求已包含匹配的接触观测，"
            "不等于触觉改变了选择。",
            md(["策略","接触前","接触未可读","已可读","已可读中正确","纯视觉接触后","未证实接触","可读时刻未知","无选择"],
               ([m,r["issued_before_first_touch_n"],r["issued_before_readable_touch_n"],r["issued_with_readable_touch_n"],
                 fraction(r,"target_given_read"),r["vision_only_after_touch_n"],r["no_confirmed_contact_n"],
                 r["unknown_tactile_arrival_n"],r["no_clear_selection_n"]] for m,r in group))])
    lines.extend([
        "## 双视角可见性与可用历史",
        "前三列为回合数。其后只统计明确选择前、投影配准通过的请求。合格要求当前双视角均不可见、"
        "有实际过去帧且能判定历史。恢复指实际历史曾出现目标位置。命中回合按场景和训练种子去重。"
        "可读后为触觉已可读的恢复请求数。选择当次单列。"
        "未知包括当前不可判或过去无法判定。NH 不含过去帧。位置不等于纹理身份，机会也不等于因果使用。",
        md(["组别","可测","不足","无选择","请求","双不可见","合格","恢复","未知","命中回合","可读后","选择当次"], insights(p)),
        *gate_tables(p),
        "## F1 · FR3 原始指令预测",
        "每个有效窗口全部 16 个未来位置、四份固定噪声、三个训练种子。按元素合并平方误差再开方。"
        "主指标为七轴 RMSE（mrad），第二表为原生开度比例 RMSE。仅用验证分段。",
        md(["策略",*(t.title() for t in TASKS)],p.fr3("joint_rmse_mrad")),
        md(["策略",*(t.title() for t in TASKS)],p.fr3("gripper_rmse")),
        "点估计为 Full − D，负数有利于 Full。第一组区间固定三次训练、按完整示范配对重采样。"
        "第二组同时重采样训练种子，观察小样本敏感性。二者均不以重叠窗口作为独立观测。"])
    crossed = indexed(p.rows("fr3_crossed_intervals"),"task contrast metric")
    raw = indexed(p.rows("fr3_paired"),"task contrast metric")
    measures=[]
    for t in TASKS:
        key = (t,"Full-D","joint_rmse_mrad")
        a,b = raw[key], crossed[key]
        measures.append([t.title(),a["demos"],fmt(a["delta"],3,True),ci(a,"",3),ci(b,"",3),
                         *(fmt(b[f"seed{s}"],3,True) for s in range(3))])
    lines.append(md(["段","示范","差值","示范区间","示范与种子区间","seed 0","seed 1","seed 2"],measures))
    lines.extend([
        "## 规划开销",
        "单张独占 H200、batch 1、FP32 策略。各预热 20 次后同步计时 100 次，表中耗时为 P50/P95（ms）。"
        "当前图、过去图、双指与 20 次速度计算分别计时，计时区域可能重叠。整次为本地规划实测，"
        "不含仿真或跨机。显存为稳态分配峰值。预算为 Recog 200 ms、Uni 133.33 ms。",
        md(["任务","策略 M 参数","当前","过去","触觉","速度 ×20","整次","超预算","MiB","冷启 ms"],p.timing()),
        "### 运行中记录的请求",
        "每个逻辑请求计一次，按实测请求合并，P50/P95（ms）。工作端只计推理，客户端已包含往返开销，"
        "端到端含打包。分项不可相加。无独立排队与序列化时钟，无法拆分归因。各分项缺数见 "
        +packet_link(p,"online_latency.csv")+"。仿真等待动作时暂停物理时间。",
        md(["组别","总往返数","打包","工作端","客户端","端到端","超预算","最大 ms"],p.online())])
    return "\n\n".join(lines)+"\n"


def render_paper(p):
    t = []
    for m in T_MODES:
        a = p.stats("T2",m)
        t.append([m,fraction(a,with_pct=True),fraction(a,"selection_target"),fraction(a,"correct_lift"),
                  fraction(a,"placement"),fraction(a,"correct_lift_without_success"),fraction(p.stats("T1",m))])
    cols = ["Policy", "T2 success", "Select", "Lift", "Place $|$ lift", "Lift, no success", "T1 success"]
    cap = "Recog 07 development outcomes for all ten independently trained policies."
    notes = ("T2 uses 15 new development scenes, T1 uses five previously inspected scenes. "
             "Three training seeds share each scene. Select denotes correct first explicit choices among "
             "evaluable choices. Lift and lift without final success use all episodes. Placement is conditional "
             "on a correct lift. Only complete simulator success is the primary endpoint.")
    tables = [r"% Requires \usepackage{booktabs}. Each float spans both columns in a two-column article.",
              tex_table(cap, "recog", cols, t, notes)]
    labels = {"(Full-IS)-(SD-SS)":r"Interaction"}
    panel = []
    for r in p.paired_rows("T2"):
        label = labels.get(r[0],r[0].replace("-",r"$-$"))
        panel.append([label,r[3],r[4],r[5],r[6],r[7],r[8]])
    tables.append(tex_table("Paired differences in T2 task success, in percentage points.", "pairs",
        ["Contrast","W/T/L",r"$\Delta$","95% CI",r"Matched $n$",r"$\Delta_{\rm match}$","Matched CI"],
        panel,
        r"The sole prespecified primary contrast is Full$-$DPX. W/T/L counts paired outcomes within scene and "
        r"training seed. Differences average within scene before equal weighting of scenes. Intervals use "
        r"10,000 paired scene bootstrap draws. Matched columns retain equal recorded reset poses only. "
        r"The interaction is (Full$-$IS)$-$(SD$-$SS). Secondary contrasts are descriptive."))
    tables.append(tex_table("Grasp Classify development outcomes on UniVTAC.", "uni",
        ["Policy","Success","Rough","Plain","BFA","Continuous","Rewrite","Jump","MAE"],
        [r[:5]+[r[i] for i in (6,7,8,10)] for r in p.utable()],
        "Five scenes and three training seeds. Rough and Plain give class-specific official success. "
        "BFA averages the two class-wise rates of correct first arrival. Continuity uses the full trajectory. "
        "The last three columns give median second-plan rewrite, command jump and full tracking MAE in mrad."))
    metrics = [p.fr3(k) for k in ("joint_rmse_mrad","gripper_rmse")]
    tables.append(tex_table("Offline prediction on the FR3 validation demonstrations.", "fr3",
        ["Policy", "Signal", *(task.title() for task in TASKS)],
        [[r[0],name,*r[1:]] for name,block in zip(("Arm","Gripper"),metrics) for r in block],
        "Arm denotes seven-joint RMSE in mrad. Gripper denotes RMSE in the native opening fraction. "
        "We pool squared errors across all sixteen expert command targets, valid windows, four noise draws "
        "and three training seeds before taking the square root. Each task has a separate policy."))
    tables.append(tex_table("Local planning latency on one dedicated H200.", "timing",
        ["Policy","M params","Current","Past","Touch","20 calls","Plan","Late"],
        [r[:8] for r in p.timing()],
        "Entries are P50/P95 in ms over 100 synchronized batch-one requests after 20 warm-ups. "
        "The independently measured components need not sum to the plan time. Late counts requests above "
        "the native execution window (200 ms for Recog 07 and 133.33 ms for UniVTAC). This excludes RPC latency."))
    return "\n".join(tables).replace(r"95\\% CI",r"95% CI")


def render_english(p):
    if p.draft:
        return "# Partial data\n\nThe primary comparison is pending.\n"
    primary = p.pair("T2","Full-DPX")
    strict = p.pair("T2","Full-DPX","strict")
    def scores(g,m):
        return fraction(p.stats(g,m),with_pct=True)
    def paired(c):
        a = p.pair("T2",c)
        return fmt(a["delta_pp"],1,True) + " pp (95% CI " + ci(a) + ")"
    ft = p.stats("T2","Full")
    dt = p.stats("T2","DPX")
    tr = p.t[TM,"Full","local_plan"]
    ur = p.t[UNI,"Full","local_plan"]
    arm = [p.f[t,"Full","all"]["joint_rmse_mrad"] for t in TASKS]
    sentences = [
        "# Development results",
        f"In TacMind Recog 07, Full succeeded in {scores('T2','Full')} trials across 15 new development scenes "
        f"and three training seeds. The corresponding results were {scores('T2','D')} for direct feedback "
        f"and {scores('T2','V')} for vision alone. DPX uses the same projection budget as Full and injects "
        f"the extra tactile readout as a residual. It achieved {scores('T2','DPX')}. The prespecified "
        f"Full minus DPX difference was {paired('Full-DPX')}, with {primary['wins']} wins, {primary['ties']} "
        f"ties and {primary['losses']} losses for Full. We paired training seeds within scene and resampled "
        f"scenes 10,000 times. Exactly matched initial states contributed {strict['pairs']} of {primary['pairs']} "
        f"pairs. The five previously inspected scenes are reported separately.",
        f"Full lifted the target in {fraction(ft,'correct_lift')} trials and completed placement in "
        f"{fraction(ft,'placement')} eligible trials. DPX achieved {fraction(dt,'correct_lift')} and "
        f"{fraction(dt,'placement')}, respectively. A correct lift without final success occurred in "
        f"{fraction(ft,'correct_lift_without_success')} trials for Full and "
        f"{fraction(dt,'correct_lift_without_success')} for DPX. The set of successful lifts depends on the policy.",
        f"The secondary Full minus NH contrast was {paired('Full-NH')}. NH encodes repeated current images "
        f"in place of earlier visual inputs while retaining tactile history. With independent readouts, the "
        f"dynamic minus static gate contrast was {paired('Full-IS')}. With dynamic gates, the independent "
        f"minus shared readout contrast was {paired('Full-SD')}. The corresponding interaction was "
        f"{paired('(Full-IS)-(SD-SS)')}. These exploratory contrasts do not establish how individual "
        f"decisions used contact information.",
        f"On five UniVTAC Grasp Classify scenes, success was {scores('U1','Full')} for Full, {scores('U1','D')} "
        f"for D, {scores('U1','V')} for V and {scores('U1','NF')} for NF. "
        f"Across FR3 Cap, Draw, Dispense and Gauze validation demonstrations, Full obtained offline joint RMSEs "
        f"of {', '.join(fmt(x,3) for x in arm)} mrad, respectively. No physical robot trials were conducted.",
        f"On a single H200, the local batch-one P95 planning latencies of Full were {fmt(tr['p95'])} ms on "
        f"Recog 07 and {fmt(ur['p95'])} ms on UniVTAC. The simulator paused during remote inference. "
        "Local timing alone does not establish real-time operation over the network."
    ]
    return "\n\n".join(sentences)+"\n"


def render_video_index(p):
    plan={int(r["order"]):r for r in p.rows("media_videos")}
    items = json.loads(p.raw("media_comparisons.json"))
    cases = {"win":"Full 胜","loss":"Full 负","both_success":"同成功","both_failure":"同失败","fixed":"固定"}
    lines = ["# 录像与归档索引",
        "录像保存在授权存储。路径均相对于 §runs/"+p.meta["run"]+"/§。"
        "离线浏览器位于 §analysis/seal_1/videos/gallery.html§，可筛选单场、同步对比及结果。"
        "§analysis/seal_1/videos/history.html§ 可并排核对当前画面与真实输入的历史帧。"
        "单场相对路径和解码记录见 "+packet_link(p,"media_videos.csv")+"。"
        "逐场原始档案、无损字节摘要和评分见 [archive_index.csv](data/archive_index.csv)。",
        "同步视频按仿真时钟对齐，提前结束的画面停留于末帧。T1 每场分两页，U1 覆盖 8800–8804。"
        "代表案例取冻结序列中每类最早出现的配对，T2 比 Full 和 DPX，U1 比 Full 和 D。"
        "初态按实测记录判断。下表文件相对于 §analysis/seal_1/videos/§。"]
    values=[]
    for it in items:
        modes = ", ".join(plan[k]["mode"] for k in it.get("orders",[]))
        name = it.get("video")
        media = "§"+name+"§" if name else ("无此类配对" if it["status"]=="absent" else "未完成")
        values.append([it["queue"],cases[it["kind"]],it.get("scene",NA),it.get("seed",NA),modes or NA,media])
    lines += [md(["组别","选择","场景","种子","模式","文件"],values),
              "初态对照与视频哈希分别见 "+packet_link(p,"media_selection.json")
              +" 和 "+packet_link(p,"media_comparisons.json")+"。"]
    if not p.draft:
        lines.append("另有一段[事后选取的五策略回看](HISTORY.md)，保存在 "
                     "§analysis/history_1316/T2_9106_s1_history.mp4§。"
                     "该片复用上表范围内的单场录像，不纳入预定代表配对的选择或成功率计数。")
    return ("\n\n".join(lines)+"\n").replace("§",chr(96))


def write(folder, files):
    folder.mkdir(parents=True, exist_ok=False)
    for name,contents in files.items():
        with (folder/name).open("x",encoding="utf8") as out:
            out.write(contents.rstrip()+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--preview",action="store_true")
    opt=parser.parse_args()
    p=Packet(opt.data,opt.preview)
    # The live addendum limits this run to research results. Keep previous exports untouched.
    files={"RESULTS.md":render_results(p), "video_index.md":render_video_index(p)}
    if p.draft:
        files={name:"> **未封存的开发快照**\n\n"+body
               for name,body in files.items()}
    write(opt.out,files)


if __name__=="__main__":
    main()
