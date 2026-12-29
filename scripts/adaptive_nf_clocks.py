"""Reconcile NF request, history and contact clocks from a completed audit export.

Only episodes.csv selects episodes. The receipt pins each numeric archive and
the score pins the pad annotation. No inference, rendering or sensor changes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re

import numpy as np

from adaptive_audit.core import (
    Evidence, OBJECTS, SCENES, SEEDS, TM, UNI, array_sha, check, is_hash, local, matches, parse,
)
from adaptive_audit.stages import read_time

CLOCKS = ("first_request", "first_history", "first_touch")
GATES = ["gf", "gq", "gh"]
COLUMNS = (
    "queue task mode seed scene clock status request_i t time_s length past_indices "
    "past_unpadded past_distinct slot0_distinct slot1_distinct source_frames_unique "
    "valid_history unmasked_slots unmasked_tokens touch_distinct first_touch_change_t first_touch_t "
    "first_path_t first_gated_t first_contact_path_t first_contact_path_status touch_can_affect "
    "first_contact_in_window first_contact_can_affect gf_raw gq_mean gh_mean positive_gate_pairs "
    "touch_evidence first_force_tick100 matched_force_tick100 confirm_tick100 pad_side pad_frame pad_confirm_frame"
).split()
METHOD = [
    "以已审计的 episodes.csv 为清单，限有部署签收、评分、回执、轨迹和权重摘要的 NF 回合。"
    "核验所读文件摘要、身份、时序、状态和长度摘要。图像与触觉包依据已签收评分和包摘要，未重解码图像或调用模型。"
    "未签收或缺少摘要见 excluded。摘要不符中止导出。",
    "每个 NF 回合固定三行。first_request 是首请求，first_history 是首个有效历史请求，"
    "first_touch 是首个经确认的接触信号可读请求。重合时保留各行，分母按回合计。"
    "request_i 为请求序号，t 为控制步，均从 0 开始。time_s 按 T 20 Hz、U 60 Hz 换算。",
    "length 是已有历史控制行数，上限 31。past_indices 为每相机实际送入历史编码器的行号。"
    "past_unpadded 只计未越界的名义位置，past_distinct 包含左补来源，按严格早于当前的不同行号去重。"
    "每相机两组各 8 个输入位置，补帧可跨组重复。length=0 时跳过历史编码，length>0 时每路两槽同时开放。"
    "unmasked_slots 按每路计，unmasked_tokens 合计两路。"
    "source_frames_unique 表示评分中两相机各自全段源帧摘要均不同（T 原始帧，U 的 PNG CRC）。不能推断缩放后像素不同。",
    "T 的 100 Hz 力连续 5 次确认，胶垫两帧确认来自已签收的评分。核对同侧载荷和触觉索引后，"
    "取两种确认都到达后的首个请求。U 核对 pre_move 后首包和同刻双侧正压入记录。压入深度只作旁证。",
    "首包已有触觉图像。touch_distinct 是包内不同时刻数。first_touch_change_t 仅表示触觉包首次与首包摘要不同。"
    "first_touch_t 是首个接触确认可读时刻。first_path_t 按 length>0 确定。first_gated_t 还要求有同时为正的门对。"
    "first_contact_path_t 要求确认帧仍在触觉窗口且门路径可通。未知或无相应请求留空，见 status 和 touch_evidence。"
    "first_contact_path_status 描述整回合（可通、接触未知、无历史请求、确认帧已离窗或窗口内无正门对）。",
    "每次请求记录 20×16 个位置。gf_raw=-1 为缺项，gq_mean、gh_mean 是掩码前均值。"
    "positive_gate_pairs 是 gq、gh 同时为正的位置数。touch_can_affect 要求历史有效且至少一对为正。"
    "first_contact_can_affect 还要求首个确认接触在本次可读窗口内。无历史时 NF 没有触觉旁路。"
    "有路径不能证明读出变化或任务收益。掩码及路径由 length 和计算图推定，未记录逐次反事实。",
]


def whitelist(blob):
    """Validate every NF key before opening any episode. Never use a path from a record."""
    reader = csv.DictReader(io.StringIO(blob.decode("utf-8-sig")))
    fields = reader.fieldnames or []
    required = {"mode", "task", "queue", "scene", "seed"}
    check(required.issubset(fields) and len(fields) == len(set(fields)), "invalid episodes.csv header")
    seen, parents, eligible, excluded = set(), {}, [], []
    for row in reader:
        if row["mode"] != "NF":
            continue
        check(None not in row and None not in row.values(), "malformed NF row")
        q, task = row["queue"], row["task"]
        seed, scene = int(row["seed"]), int(row["scene"])
        check(row["scene"] == str(scene) and row["seed"] == str(seed) and
              q in SCENES and scene in SCENES[q] and seed in SEEDS and
              task == (UNI if q == "U1" else TM), "not an NF development key")
        key = (task, seed, scene)
        check(key not in seen, "duplicate NF episode")
        seen.add(key)
        hashes = [row.get(k) for k in ("receipt_sha256", "score_sha256", "trajectory_sha256", "checkpoint_sha256")]
        if row.get("deployment_receipt") != "True" or not all(hashes):
            excluded.append(dict(queue=q, seed=seed, scene=scene, reason="incomplete_receipts"))
            continue
        check(all(map(is_hash, hashes)) and row.get("score_source") in ("media", "rollout"),
              "invalid audit digest or score source")
        parent = (row["checkpoint_sha256"], row["revision"])
        check(re.fullmatch("[0-9a-f]{40}", row["revision"]) and
              parents.setdefault((task, seed), parent) == parent, "inconsistent NF model identity")
        eligible.append(dict(row, scene=scene, seed=seed))
    for k in ("receipt_sha256", "score_sha256"):
        check(len({r[k] for r in eligible}) == len(eligible), "reused NF receipt or score")
    eligible.sort(key=lambda r: (r["queue"], r["scene"], r["seed"]))
    return eligible, excluded


def tac_contact(row, score, z, requests):
    """Recheck force onset, pad confirmation and issuing request independently of the policy."""
    gel = z["gel_force_w"]
    check(gel.shape == (int(row["steps"])+1, 5, 2, 3, 3) and np.isfinite(gel).all(), "bad force trace")
    load = (gel[1:] != 0).any(axis=(2, 4)).reshape(-1, 3)
    sustained = np.lib.stride_tricks.sliding_window_view(load, 5, axis=0).all(axis=-1)
    starts = np.flatnonzero(sustained.any(axis=1))
    onset = int(starts[0])+1 if len(starts) else None
    candidates = []
    for event in score["events"]:
        a, b = event["first_touch_tick"], event["last_tick"]
        cap = event["cap"]
        check(cap in OBJECTS[:3] and 1 <= a <= b-4 and b <= len(load) and
              sustained[a-1, OBJECTS.index(cap)] and event["confirm_tick"] == a+4, "force confirmation")
        t = read_time(event, z, requests)
        if t is not None:
            check(event["touch_confirm_frame"] in requests[t]["touch_indices"], "missing confirmation frame")
            candidates.append(event)
    first = min(candidates, key=lambda e: e["read_request_t"], default={})
    tick = first.get("read_request_t")
    expected = dict(first_touch_tick=onset, first_read_request_t=tick, first_fusion_read_t=tick)
    matches(score["episode"], expected, "contact score")
    for k, v in expected.items():
        check(row[k] == ("" if v is None else str(v)), "contact clock differs from audit")
    for record in (score["episode"], row):
        if "first_read_rgb_indices" in record:
            raw = record["first_read_rgb_indices"]
            check((json.loads(raw) if raw else None) == (requests[tick]["rgb_indices"] if tick is not None else None),
                  "first read indices differ")
    detail = dict(first_force_tick100=onset)
    if tick is None:
        detail["touch_evidence"] = "no_confirmed_force" if onset is None else "no_confirmed_pad_request"
        return None, (), detail
    detail.update(touch_evidence="matched_force_and_pad", matched_force_tick100=first["first_touch_tick"],
                  confirm_tick100=first["confirm_tick"], pad_side=first["touch_side"],
                  pad_frame=first["touch_frame"], pad_confirm_frame=first["touch_confirm_frame"])
    return tick, (first["touch_frame"], first["touch_confirm_frame"]), detail


def uni_contact(row, ev, z):
    """The reset packet is observed after pre_move. Never infer contact from padding alone."""
    result = ev.json("result.json")
    matches(result, dict(contact_initialization="official pre_move", scene=row["scene"], policy="NF",
                         train_seed=row["seed"], clock_hz=60, physical_hz=120), "pre_move")
    if row.get("controller_local") != "True":
        return None, (), dict(touch_evidence="no_local_pressure_record")
    controller = ev.arrays("controller.npz")
    check(np.array_equal(controller["physics"], z["physical"]), "controller clock differs")
    press = controller["press_mm"]
    check(press.shape == (len(z["physical"]), 2), "pressure shape")
    if not (np.isfinite(press[0]).all() and (press[0] > 0).all()):
        return None, (), dict(touch_evidence="reset_contact_unconfirmed")
    return 0, (0,), dict(touch_evidence="pre_move_bilateral")


def packets(row, ev, identity, done, score, z, ticks):
    """Check all sampled rows and gate arrays, including the masked first request."""
    n, count = done["steps"], len(ticks)
    tac = row["task"] == TM
    if tac:
        matches(done, dict(group=row["queue"], official_valid=True, archive_complete=True,
                           requests=count, gate_order=GATES), "Recog receipt")
        matches(score, dict(official_valid=True), "Recog score")
        matches(score["episode"], dict(group=row["queue"]), "Recog group")
        check(z["joints"].shape == (n+1, 9) and z["joints"].dtype == np.float32 and
              np.isfinite(z["joints"]).all(), "Recog state")
        matches(score["checks"], dict(verified_input_packets=count), "packet count")
        p, records = ev.arrays("plans.npz"), ev.json("requests.json")
        check(len(records) == count, "request count")
    else:
        matches(done, dict(replans=count), "U1 receipt")
        matches(score, dict(trajectory_sha256=row["trajectory_sha256"], png_frames_per_stream=n+1), "U1 score")
        session = ev.json("claimed.json")["session"]
        matches(session, dict(gate_order=GATES, input_sha256_order=["state", "rgb", "touch", "length"],
                              prefix=8, clock_hz=60), "U1 session")
        check(z["physical"].shape == (n+1,) and np.all(np.diff(z["physical"]) == 2) and
              np.array_equal(z["physical"], z["render_physical"]), "U1 render clock")
        for k in ("camera_frame", "camera_timestamp"):
            check(z[k].shape == (n+1, 2) and np.isfinite(z[k]).all() and
                  np.all(np.diff(z[k], axis=0) > 0), "U1 camera clock")
        check(z["state"].shape == (count, 8) and z["state"].dtype == np.float32 and
              np.isfinite(z["state"]).all(), "U1 state")
        check(all(z[k].dtype.kind in "iu" for k in ("length", "rgb_idx", "touch_idx")), "U1 index type")
        check(z["input_sha256"].shape == (count, 4) and z["length"].shape == (count,) and
              z["rgb_idx"].shape == (count, 17) and z["touch_idx"].shape == (count, 32), "U1 request shape")
        p = z
    g = p["gates"]
    check(p["t"].dtype.kind in "iu" and np.array_equal(p["t"], ticks) and
          g.shape == (count, 20, 16, 3) and g.dtype == np.float32, "request or gate grid")
    check(np.all(g[..., 0] == -1) and np.all((0 <= g[..., 1:]) & (g[..., 1:] <= 1)), "invalid NF gates")
    requests, touch_hashes = {}, {}
    for i, t in enumerate(ticks):
        touch = [max(0, u) for u in range(t-31, t+1)]
        rgb, length = touch[::2]+[t], min(t, 31)
        if tac:
            r = records[i]
            matches(r, dict(**identity, t=t, time_s=t*.05, executed=min(4, n-t), current_indices=[t]*4,
                            history_source_indices=rgb[:-1], uses_touch=True, gates_sha256=array_sha(g[i])),
                    "Recog request")
            hashes, state = r["input_sha256"], z["joints"][t]
        else:
            r = dict(length=z["length"][i].item(), rgb_indices=z["rgb_idx"][i].tolist(),
                     touch_indices=z["touch_idx"][i].tolist())
            hashes = dict(zip(session["input_sha256_order"], (h.decode() for h in z["input_sha256"][i])))
            state = z["state"][i]
        matches(r, dict(length=length, rgb_indices=rgb, touch_indices=touch), "history alignment")
        check(hashes["state"] == array_sha(state) and hashes["length"] == array_sha(np.int64(length))
              and is_hash(hashes["rgb"]) and is_hash(hashes["touch"]), "input digest")
        requests[t] = r
        touch_hashes[t] = hashes["touch"]
    change = next((t for t in ticks if touch_hashes[t] != touch_hashes[0]), None)
    return requests, g, change


def unique_sources(score, tac, n):
    """Do not infer pixel uniqueness from timestamps, padding or camera counters."""
    if tac:
        totals = score["checks"].get("unique_frames", {})
        counts = [totals.get(k) for k in ("agentview", "wristview")]
    else:
        counts = [score.get(k) for k in ("head_unique_png", "wrist_unique_png")]
    check(all(x is None or (type(x) is int and 1 <= x <= n+1) for x in counts), "source frame count")
    return None if None in counts else int(counts == [n+1, n+1])


def clocks(run, row):
    tac = row["task"] == TM
    hz, stride = (20, 4) if tac else (60, 8)
    n = int(row["steps"])
    check(0 < n <= (552 if tac else 300), "invalid episode duration")
    ticks = list(range(0, n, stride))
    check(int(row["requests"]) == len(ticks), "audit request count")
    rel = Path(row["task"])/f"NF_s{row['seed']}"/str(row["scene"])
    ev = Evidence(run/"rollout"/rel)
    done = ev.seal("sha256" if tac else "hashes")
    check(ev.checked["completed.json"] == row["receipt_sha256"], "receipt checksum mismatch")
    blob = local(run/row["score_source"]/rel/"score.json").read_bytes()
    check(sha256(blob).hexdigest() == row["score_sha256"], "score checksum mismatch")
    score = parse(blob)
    check(score["receipt_sha256" if tac else "completed_sha256"] == row["receipt_sha256"],
          "score references different receipt")
    identity = {k: row[k] for k in ("task", "mode", "seed", "scene", "checkpoint_sha256", "revision")}
    check(row["success"] in ("True", "False"), "missing verdict")
    verdict = dict(**identity, steps=n, success=row["success"] == "True", reason=row["reason"])
    matches(done, verdict, "completed.json")
    matches(score["episode"] if tac else score, verdict, "score.json")
    z = ev.arrays("trajectory.npz")
    check(ev.checked["trajectory.npz"] == row["trajectory_sha256"], "trajectory checksum mismatch")
    check(z["time"].shape == (n+1,) and np.allclose(z["time"], np.arange(n+1)/hz, rtol=0, atol=1e-9),
          "control clock")
    requests, g, change = packets(row, ev, identity, done, score, z, ticks)
    contact, frames, detail = (tac_contact(row, score, z, requests) if tac else uni_contact(row, ev, z))

    # Raw gq and gh are recorded even if the entire historical residual is zero.
    positive = np.count_nonzero((g[..., 1] > 0) & (g[..., 2] > 0), axis=(1, 2))
    valid = [t for t in ticks if requests[t]["length"] > 0]
    first_history = valid[0] if valid else None
    can = {t: requests[t]["length"] > 0 and int(positive[i]) > 0 for i, t in enumerate(ticks)}
    present = {t: contact is not None and t >= contact and set(frames).issubset(r["touch_indices"])
               for t, r in requests.items()}
    joint = next((t for t in ticks if can[t] and present[t]), None)
    if contact is None:
        reason = "unknown_contact"
    elif first_history is None:
        reason = "no_history_request"
    elif joint is not None:
        reason = "open"
    elif not present[ticks[-1]]:
        reason = "expired"
    else:
        reason = "no_positive_pair_in_window"
    base = {k: row[k] for k in ("queue", "task", "mode", "seed", "scene")}
    base.update(detail, source_frames_unique=unique_sources(score, tac, n), first_touch_change_t=change,
                first_contact_path_status=reason,
                first_touch_t=contact, first_path_t=first_history, first_contact_path_t=joint,
                first_gated_t=next((t for t in ticks if can[t]), None))
    output = []
    for clock, t in zip(CLOCKS, (ticks[0], first_history, contact)):
        if t is None:
            status = "no_history_request" if clock == "first_history" else detail["touch_evidence"]
            output.append(dict(**base, clock=clock, status=status))
            continue
        r, i = requests[t], t//stride
        valid_history = r["length"] > 0
        past = r["rgb_indices"][:-1] if valid_history else []
        output.append(dict(**base, clock=clock, status="observed", request_i=i, t=t, time_s=round(t/hz, 9),
                           length=r["length"], past_indices=json.dumps(past, separators=(",", ":")),
                           past_unpadded=sum(a <= r["length"] for a in range(1, 32, 2)),
                           past_distinct=len(set(past)), slot0_distinct=len(set(past[:8])),
                           slot1_distinct=len(set(past[8:])), valid_history=int(valid_history),
                           unmasked_slots=2*int(valid_history), unmasked_tokens=64*int(valid_history),
                           touch_distinct=len(set(r["touch_indices"])),
                           touch_can_affect=int(can[t]),
                           first_contact_in_window=int(present[t]) if contact is not None else None,
                           first_contact_can_affect=(None if can[t] and contact is None else int(can[t] and present[t])),
                           gf_raw=int(g[i, 0, 0, 0]), gq_mean=round(float(g[i, ..., 1].mean(dtype=float)), 8),
                           gh_mean=round(float(g[i, ..., 2].mean(dtype=float)), 8), positive_gate_pairs=int(positive[i])))
    return output, Counter(requests=len(ticks), masked_requests=len(ticks)-len(valid),
                           path_open_requests=len(valid), touch_can_affect_requests=sum(can.values()))


def summarize(rows, counts, excluded):
    first = [r for r in rows if r["clock"] == "first_request"]

    def distribution(items, key):
        return dict(Counter("unknown" if r.get(key) is None else str(r[key]) for r in items))

    result = dict(episodes=len(first), excluded=excluded, requests=counts["requests"],
                  masked_requests=counts["masked_requests"], path_open_requests=counts["path_open_requests"],
                  touch_can_affect_requests=counts["touch_can_affect_requests"],
                  source_frames_unique=distribution(first, "source_frames_unique"),
                  first_touch_change_t=distribution(first, "first_touch_change_t"),
                  first_path_t=distribution(first, "first_path_t"),
                  first_gated_t=distribution(first, "first_gated_t"),
                  first_contact_path_t=distribution(first, "first_contact_path_t"),
                  first_contact_path_status=distribution(first, "first_contact_path_status"),
                  touch_evidence=distribution(first, "touch_evidence"))
    for clock in CLOCKS:
        subset = [r for r in rows if r["clock"] == clock]
        result[clock] = {k: distribution(subset, k) for k in (
            "status", "t", "length", "past_distinct", "valid_history", "touch_can_affect",
            "first_contact_can_affect", "positive_gate_pairs")}
    return result


def run(run, audit, out):
    run, audit, out = Path(run).resolve(strict=True), Path(audit).resolve(strict=True), Path(out).absolute()
    check(not out.exists() and not out.is_symlink(), "output directory already exists")
    check(not any(out.resolve().is_relative_to(p) for p in (audit, run/"rollout", run/"media")),
          "output overlaps input evidence")
    blob = local(audit/"episodes.csv").read_bytes()
    eligible, excluded = whitelist(blob)
    records = []
    totals = {q: Counter() for q in SCENES}
    for row in eligible:
        data, counts = clocks(run, row)
        records.extend(data)
        totals[row["queue"]].update(counts)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    table = buf.getvalue().encode()
    queues = {q: summarize([r for r in records if r["queue"] == q], totals[q],
                           [r for r in excluded if r["queue"] == q]) for q in totals}
    report = dict(schema="adaptive_nf_clocks_v1", episodes_sha256=sha256(blob).hexdigest(),
                  nf_clocks_sha256=sha256(table).hexdigest(), nf_candidates=len(eligible)+len(excluded),
                  episodes=len(eligible), rows=len(records), queues=queues, method_zh=METHOD)
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
    out.mkdir(parents=True, exist_ok=False)
    (out/"nf_clocks.csv").write_bytes(table)
    (out/"summary.json").write_text(text+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    summary = run(args.run, args.audit, args.out)
    print(json.dumps({q: group["episodes"] for q, group in summary["queues"].items()}))
