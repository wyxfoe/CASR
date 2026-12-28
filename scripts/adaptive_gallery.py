"""Build a file:// gallery from one adaptive_videos.py development snapshot.

python scripts/adaptive_gallery.py --videos R/analysis/videos_FINAL --out R/analysis/videos_FINAL/gallery.html
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from urllib.parse import quote


MODES = {
    "V": "Vision", "D": "Direct", "SS": "Shared Static", "SD": "Shared Dynamic",
    "IS": "Independent Static", "Full": "Independent Dynamic", "NF": "No Direct Feedback",
    "NH": "Current Frames Only", "DPX": "Direct Plus", "POS": "Position Gates",
}
OUTCOMES = {"win": "胜", "both_success": "同成", "both_failure": "同败", "loss": "负"}


def relative(path, out):
    return quote(Path(os.path.relpath(path, out.parent)).as_posix())


def source(base, record, out):
    """Only link local, already published clips. A pending CSV path may now exist."""
    name = record.get("video")
    if not name or record["status"] not in ("verified", "rendered"):
        return None
    path = base / name
    if (Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name or ":" in name
            or path.suffix.lower() != ".mp4" or path.resolve() != path or not path.is_file()):
        return None
    return relative(path, out)


def snapshot(videos, out, run=None):
    videos, out = Path(videos).resolve(), Path(out).resolve()

    def read(name):
        return json.loads((videos / name).read_text(encoding="utf-8"))

    summary = read("summary.json")
    selection = read("selection.json")
    states = read("initial_states.json") if (videos / "initial_states.json").is_file() else {}
    # The CSV is relative to R. Comparison filenames are relative to the snapshot.
    if run is None:
        run = next((d for d in videos.parents if d.name == summary["run_id"]), None)
        if run is None:
            run = videos.parent.parent if videos.parent.name == "analysis" else videos.parent
    else:
        run = Path(run).resolve(strict=True)
        if run.name != summary["run_id"]:
            raise ValueError("wrong campaign root")
    rows = {}
    with (videos / "videos.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            order = int(row["order"])
            if order in rows:
                raise ValueError(f"duplicate order {order}")
            fields = ("queue", "mode", "status", "missing", "error", "reason", "steps",
                      "choice", "goal", "fps", "decoded_frames", "duration_s")
            rows[order] = dict(
                {k: row.get(k) for k in fields if row.get(k)}, order=order,
                scene=int(row["scene"]), seed=int(row["seed"]),
                success={"True": True, "False": False, "": None}[row["success"]],
                src=source(run, row, out), state=states.get(str(order)),
            )

    jobs = []
    for job in read("comparisons.json"):
        q, kind = job["queue"], job["kind"]
        items = [rows[i] for i in job.get("orders", [])]
        if any((r["queue"], r["scene"], r["seed"]) != (q, job["scene"], job["seed"])
               for r in items) or [r["mode"] for r in items] != job["modes"]:
            raise ValueError(f"comparison and CSV disagree for {q} {kind}")
        if kind != "fixed":
            # A null first index and index 0 are different. Never search for a playable substitute.
            group = selection[q]
            index = group["first"][kind]
            pair = group["pairs"][index] if index is not None else None
            if pair is None:
                if items or job.get("video"):
                    raise ValueError(f"unselected comparison for {q} {kind}")
            else:
                if (pair["outcome"] != kind or pair["orders"] != job["orders"]
                        or pair["scene"] != job["scene"] or pair["seed"] != job["seed"]
                        or pair["strict_pair"] != job["strict_pair"]):
                    raise ValueError(f"selection mismatch for {q} {kind}")
                job["delta"] = {key: pair[key] for key in ("reset", "initial") if key in pair}
        job["src"] = source(videos, job, out)
        job.pop("video", None)
        jobs.append(job)

    if summary.get("complete"):
        if (not rows or len(rows) != summary["verified"]
                or any(not r["src"] for r in rows.values())
                or any(j["status"] == "rendered" and not j["src"] for j in jobs)):
            raise ValueError("unresolved verified video in completed snapshot")
    groups = {q: {k: g[k] for k in ("modes", "paired", "planned", "counts", "strict_counts")}
              for q, g in selection.items()}
    links = {name: relative(videos / name, out) for name in
             ("videos.csv", "comparisons.json", "selection.json", "initial_states.json")
             if (videos / name).is_file()}
    return dict(run=summary["run_id"], names=MODES, outcomes=OUTCOMES, groups=groups,
                singles=[rows[i] for i in sorted(rows)], jobs=jobs, links=links)


def build(videos, out, run=None):
    out = Path(out)
    if out.suffix.lower() not in (".html", ".htm"):
        raise ValueError("expected an HTML output path")
    data = snapshot(videos, out, run)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # Keep free-form receipt text inside the inert JSON script, even for </script>.
    page = PAGE.replace("__SNAPSHOT__", payload.replace("<", r"\u003c"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as file:
        file.write(page)


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>CASR Adaptive · 开发录像</title>
<style>
:root{--ink:#162c36;--muted:#596d75;--line:#dce4e5;--accent:#006b61;--wash:#e5f5f0;--bad:#a34128}
*{box-sizing:border-box}
body{margin:auto;max-width:1640px;padding:0 clamp(14px,3vw,48px);background:#f4f7f7;color:var(--ink);
  font:14px/1.55 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p{margin:0}
h1{font-size:24px;letter-spacing:.02em}h2{font-size:20px}h3{font-size:15px}
small,.muted,footer{font-size:13px;color:var(--muted)}
button,select{font:inherit;color:inherit;cursor:pointer}
button{border:0;background:transparent;padding:0;text-align:left}
a,.link{color:var(--accent);font-weight:600;text-decoration:none}
a:hover,.link:hover{text-decoration:underline}
:focus-visible{outline:3px solid #12a392;outline-offset:-3px}
header,.line,footer,.facts,nav,summary{display:flex;align-items:center;gap:10px}
.line,footer,header{justify-content:space-between}
header{padding:22px 0}
.brand{color:var(--accent);font-weight:750;font-size:12px;letter-spacing:.16em}
#groups{display:grid;grid-template-columns:repeat(3,1fr)}
.group{border-left:1px solid #cbd9d9;padding:0 clamp(12px,2.4vw,36px)}
.group:last-child{padding-right:0}
.group b{font-size:15px}
.group small{display:block;margin-top:3px}
main{display:grid;grid-template-columns:minmax(0,1fr) clamp(360px,29vw,425px);gap:20px;align-items:start}
.panel{background:white;border:1px solid var(--line);border-radius:14px;overflow:hidden}
#head,#detail{padding:16px 20px}
#head .line{flex-wrap:wrap}
#subtitle{margin-top:3px}
#screen{background:#0b141e;color:#d5dfe5;text-align:center}
video{width:100%;max-height:56vh;vertical-align:middle}
video:fullscreen{max-height:none}
[hidden],.facts:has(#save[hidden]){display:none}
#notice{padding:clamp(42px,10vw,140px) 14px;overflow-wrap:anywhere}
.facts{flex-wrap:wrap;padding:10px 20px;background:#f7f9f9;border-bottom:1px solid var(--line);font-size:13px}
#save{margin-left:auto;white-space:nowrap}
#note{margin-bottom:10px;overflow-wrap:anywhere}
#note:empty{display:none}
#members{margin-top:8px}
details{border-top:1px solid var(--line)}
summary{cursor:pointer;list-style:none;padding:10px 0;gap:12px}
summary::-webkit-details-marker{display:none}
summary:after{content:"＋";font-weight:600;color:var(--muted)}
details[open] summary:after{content:"−"}
summary b{min-width:42px}
summary small{margin-left:auto}
.badge{display:inline-block;padding:2px 9px;border-radius:6px;font-size:13px;line-height:1.6;
  font-weight:600;background:#edf1f2;color:#50636d;white-space:nowrap}
.pass{background:var(--wash);color:var(--accent)}
.fail{background:#fcece5;color:var(--bad)}
.warn{color:#895200;background:#fff3d8}
.state{background:#f5f8f8;border-radius:8px;padding:12px 14px;margin-bottom:12px;overflow-wrap:anywhere}
.state p{margin-top:6px;font-size:13px}
.state button{white-space:nowrap}
.state strong{display:inline-block;margin-top:10px}
aside{position:sticky;top:14px;display:flex;flex-direction:column;max-height:calc(100vh - 115px);min-height:450px}
nav{gap:0;border-bottom:1px solid var(--line)}
nav button{flex:1;text-align:center;padding:15px 0 12px;border-bottom:3px solid transparent;font-weight:650}
nav button[aria-pressed=true]{color:var(--accent);border-color:var(--accent)}
form{padding:14px 16px 10px;border-bottom:1px solid var(--line)}
.filters{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.filters label{min-width:0}
select{display:block;width:100%;height:35px;border:1px solid #cfdadc;border-radius:7px;background:#fff;padding:0 6px}
form .line{margin-top:12px;font-size:13px}
input{accent-color:var(--accent);vertical-align:middle}
#list{overflow-y:auto;overscroll-behavior:contain;scrollbar-width:thin}
#list h3{position:sticky;top:0;background:#f1f5f5;padding:8px 16px;color:#435d64;font-size:13px}
.entry{display:block;width:100%;padding:11px 16px;border-bottom:1px solid #edf0f1}
#list.pairs .entry{padding-block:5px}
.entry small{display:block;margin-top:3px;overflow-wrap:anywhere}
.entry:hover,nav button:hover{background:#f6faf9}
.entry[aria-current=true]{background:var(--wash);box-shadow:inset 4px 0 var(--accent)}
.entry[aria-current=true] b{color:var(--accent)}
.empty{padding:24px 16px;text-align:center;color:var(--muted)}
footer{padding:18px 0 22px;flex-wrap:wrap;overflow-wrap:anywhere}
#links{display:flex;gap:14px;flex-wrap:wrap}
@media(max-width:930px){
  main{grid-template-columns:minmax(0,1fr);gap:14px}
  header{display:block;padding:14px 0}
  h1{display:inline;font-size:19px;margin-left:10px}
  #groups{margin-top:12px}
  .group{padding:0 8px}.group:first-child{border:0;padding:0}
  .group b{font-size:13px}.group small{font-size:12px}
  aside{position:static;max-height:65vh;min-height:380px}
  #head,#detail{padding:12px}
  h2{font-size:17px}.facts{padding:8px 12px}
  summary{gap:6px;font-size:13px}summary small{font-size:12px}
}
@media(max-width:540px){
  .group b{font-size:12px}
  .group span{display:block}
  summary small{visibility:hidden;width:0;white-space:nowrap}
  summary{padding:7px 0}
  #members{max-height:228px;overflow:auto}
  .brand{letter-spacing:.09em}
}
</style>
</head>
<body>
<header>
  <div><span class="brand">CASR ADAPTIVE</span><h1>开发录像</h1></div>
  <div id="groups" aria-label="各组单回合核验进度"></div>
</header>
<main>
  <section class="panel" aria-label="录像和初态">
    <div id="head" aria-live="polite">
      <div class="line"><h2 id="title"></h2><span id="mark" class="badge"></span></div>
      <p id="subtitle" class="muted"></p>
    </div>
    <div id="screen">
      <video id="player" controls playsinline preload="auto" aria-label="开发录像播放器"></video>
      <p id="notice" role="status" hidden></p>
    </div>
    <div class="facts"><span id="format"></span><a id="save" download hidden>保存 MP4</a></div>
    <div id="detail">
      <div id="note"></div>
      <div class="line"><h3>模式与初态</h3><small id="expand">展开查看实测值</small></div>
      <div id="members"></div>
    </div>
  </section>
  <aside class="panel" aria-label="录像目录">
    <nav aria-label="录像类型">
      <button data-tab="fixed">固定场景</button>
      <button data-tab="pair">成对首例</button>
      <button data-tab="single">单回合</button>
    </nav>
    <form id="filters">
      <div class="filters">
        <label>场景<select id="scene"></select></label>
        <label>训练种子<select id="seed"></select></label>
        <label>模式<select id="mode"></select></label>
        <label>结果<select id="result"></select></label>
      </div>
      <div class="line">
        <label><input id="available" type="checkbox"> 仅有录像</label>
        <span id="count" class="muted" aria-live="polite"></span>
        <button class="link" type="reset">重置筛选</button>
      </div>
    </form>
    <div id="list"></div>
  </aside>
</main>
<footer><span id="run"></span><div id="links"></div></footer>
<noscript>请启用浏览器的本地 JavaScript 来浏览录像。</noscript>
<script type="application/json" id="snapshot">__SNAPSHOT__</script>
<script>
"use strict";

const $ = id => document.getElementById(id);
const data = JSON.parse($("snapshot").textContent);
const {names, outcomes, groups, singles, jobs} = data;
const queues = {T1:"固定已知", T2:"新开发", U1:"固定已知"};
const byOrder = new Map(singles.map(r => [r.order, r]));
const player = $("player");
const tabs = document.querySelectorAll("nav button");
const last = {};
let tab, entries, current;

function add(parent, tag, text, cls="") {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  el.className = cls;
  parent.append(el);
  return el;
}

const fullName = m => `${m} · ${names[m]}`;
const task = q => q === "U1" ? "UniVTAC Grasp Classify" : "TacMind Recog 07";
const label = q => `${q} · ${queues[q]}`;
const members = r => r.orders ? r.orders.map(i => byOrder.get(i)) : r.mode ? [r] : [];
const isPair = r => !!outcomes[r.kind];
const modes = r => isPair(r) ? groups[r.queue].modes : r.modes || [r.mode];
const page = r => r.pages > 1 ? ` · 第 ${r.page}/${r.pages} 页` : "";
const scene = r => r.scene == null ? "未选定场景" : `场景 ${r.scene} · 种子 ${r.seed}`;
const strict = r => r.strict_pair == null ? "初态待核" : r.strict_pair ? "严格初态相同" : "初态不同";
const result = r => r.success == null ? "待核" : r.success ? "成功" : "失败";
const tone = r => r.success == null ? "" : r.success ? "pass" : "fail";

function status(r) {
  if (r.status === "invalid") return "核验未通过";
  if (r.status === "absent") return "无此类";
  if (r.status === "ready") return "仅索引";
  if (r.status === "pending") return "待补";
  if (!r.src) return "文件缺失";
  if (r.mode) return result(r);
  if (r.provisional) return "暂定";
  return r.missing_modes?.length ? "部分模式" : "可播放";
}

function listEntry(r) {
  const b = add($("list"), "button", null, "entry");
  const row = add(b, "span", null, "line");
  let title = scene(r), hint = modes(r).join(" / ") || "暂无已核验模式";
  if (isPair(r)) {
    const group = groups[r.queue];
    title = `Full ${outcomes[r.kind]} · ${group.counts[r.kind]} 对`;
    hint = r.scene == null ? `严格配对 ${group.strict_counts[r.kind]} 对` :
      `${scene(r)} · ${strict(r)}${r.provisional && !r.src ? " · 暂定" : ""}`;
  } else if (r.mode) {
    hint = fullName(r.mode) + (!r.src && r.success != null ? ` · 回执${result(r)}` : "");
  }
  add(row, "b", title + page(r));
  const comparisonTone = r.provisional || r.missing_modes?.length ? "warn" : "pass";
  const color = !r.src ? "" : r.mode ? tone(r) : comparisonTone;
  add(row, "span", status(r), "badge " + color);
  add(b, "small", hint);
  b.onclick = () => {
    select(r, b);
    if (matchMedia("(max-width:930px)").matches) $("head").scrollIntoView();
  };
  return b;
}

function showState(parent, row) {
  const info = add(parent, "div", null, "state");
  const line = add(info, "div", null, "line");
  add(line, "span", `计划序号 ${row.order} · ${row.reason || "回执待补"}`);
  if (current.kind) {
    add(line, "button", "查看单回合", "link").onclick = () => {
      openTab("single", row);
      $("head").scrollIntoView({block:"nearest"});
    };
  }
  if (!row.state?.initial) add(info, "p", "初态缺失");
  if (row.missing) add(info, "p", `缺失项 · ${row.missing}`);
  if (row.error) add(info, "p", `核验记录 · ${row.error}`);
  for (const [key, title] of [["initial","首次控制前"], ["reset","复位时"]]) {
    const state = row.state?.[key];
    if (!state) continue;
    add(info, "strong", title);
    const values = (name, xs, scale, digits) => {
      if (xs) add(info, "p", `${name}　${xs.map(x => (x * scale).toFixed(digits)).join("  /  ")}`);
    };
    const q = state.joints || state.q;
    values("关节 1–7（rad）", q?.slice(0,7), 1, 6);
    values("双指（mm）", q?.slice(7), 1000, 4);
    const xyz = (name, v) => values(`${name} XYZ（mm）`, v?.slice(0,3), 1000, 3);
    xyz("末端", state.ee);
    state.objects?.forEach((v,i) => xyz(`物体 ${i+1}`, v));
    for (const [name, field] of [["目标","destination"],["物体","item"],["橙垫","orange"],["绿垫","green"]])
      xyz(name, state[field]);
  }
}

function showPair(r) {
  const note = $("note");
  const group = groups[r.queue];
  const k = r.kind;
  const text = [`${group.modes.join(" 对 ")} · 已配对 ${group.paired}/${group.planned}`,
                `${outcomes[k]} ${group.counts[k]} 对，其中严格配对 ${group.strict_counts[k]} 对`];
  if (r.scene != null) text.push(`首例${strict(r)}`);
  add(note, "p", text.join("　·　"));
  if (r.provisional) add(note, "p", "首例暂定，更早的配对仍缺回执。");
  const d = r.delta?.initial;
  if (d?.arm_max_mrad != null)
    add(note, "p", `首次控制前，关节最大差 ${d.arm_max_mrad.toFixed(4)} mrad，物体坐标最大差 ${d.item_xyz_max_mm.toFixed(4)} mm。`);
  if (d?.objects_xyz_max_abs_m != null)
    add(note, "p", `物体坐标最大差（mm）　复位时 ${(1000*r.delta.reset.objects_xyz_max_abs_m).toFixed(5)}　首次控制前 ${(1000*d.objects_xyz_max_abs_m).toFixed(5)}`);
  add(note, "small", "按同场景、同训练种子配对。首例沿用冻结计划顺序，缺片保留原选择。");
}

function select(r, button) {
  $("list").querySelector("[aria-current]")?.removeAttribute("aria-current");
  button?.setAttribute("aria-current", "true");
  if (r === current) return;
  current = last[tab] = r;
  player.pause();
  player.hidden = !r?.src;
  $("notice").hidden = !!r?.src;
  $("save").hidden = !r?.src;
  $("members").replaceChildren();
  $("note").replaceChildren();
  $("format").textContent = "";
  $("mark").hidden = !r;
  $("expand").hidden = !r || !members(r).length;
  if (r?.src) {
    player.src = r.src;
    $("save").href = r.src;
    const hold = r.kind ? "　HOLD 表示末帧停留" : "";
    $("format").textContent = `${r.decoded_frames} 帧　${r.fps} fps　${Number(r.duration_s).toFixed(2)} 秒${hold}`;
  } else {
    player.removeAttribute("src");
    player.load();
    $("save").removeAttribute("href");
    $("notice").textContent = r ? status(r) : "没有符合筛选条件的记录";
  }
  if (!r) {
    $("title").textContent = "暂无选择";
    $("subtitle").textContent = "请调整或重置筛选条件。";
    return;
  }
  $("title").textContent = `${r.queue}　${scene(r)}`;
  $("mark").textContent = isPair(r) ? `Full ${outcomes[r.kind]}` :
    r.mode ? fullName(r.mode) : `固定对照${page(r)}`;
  const items = members(r);
  const u = items.find(x => x.choice);
  $("subtitle").textContent = `${task(r.queue)} · ${queues[r.queue]}` +
    (u ? ` · ${u.choice} → ${u.goal}` : "");
  if (isPair(r)) showPair(r);
  if (r.error) add($("note"), "p", `核验记录 · ${r.error}`);
  if (r.missing_modes?.length)
    add($("note"), "p", `缺失模式　${r.missing_modes.map(fullName).join("、")}`);
  for (const item of items) {
    const details = add($("members"), "details");
    const summary = add(details, "summary");
    add(summary, "b", item.mode);
    add(summary, "span", names[item.mode]);
    add(summary, "small", item.steps ? `${item.steps} 步` : "步数待补");
    const receipt = item.status !== "verified" && item.success != null ? "回执" : "";
    add(summary, "span", receipt + result(item), "badge " + tone(item));
    showState(details, item);
  }
  if (!items.length) add($("members"), "p", `${modes(r).map(fullName).join("　")}　暂无初态记录`, "muted");
}

player.onerror = () => {
  if (!player.error || !player.hasAttribute("src")) return;
  player.hidden = true;
  $("notice").hidden = false;
  $("notice").textContent = "无法播放。请检查相对路径及浏览器的 H.264 支持。";
};

function matches(r) {
  const mode = $("mode").value, value = $("result").value;
  if ($("available").checked && !r.src) return false;
  for (const key of ["seed","scene"]) {
    if ($(key).value && String(r[key]) !== $(key).value) return false;
  }
  if (mode && !modes(r).includes(mode) && !r.missing_modes?.includes(mode)) return false;
  if (value === "missing") return (!r.src && r.status !== "absent") || !!r.missing_modes?.length;
  if (value === "invalid") return r.status === "invalid";
  if (value === "absent") return r.status === "absent";
  if (tab === "pair") return !value || r.kind === value;
  return !value || members(r).some(x =>
    (!mode || mode === x.mode) && x.success === (value === "pass"));
}

function refresh() {
  const list = $("list");
  list.replaceChildren();
  const filtered = entries.filter(matches);
  $("count").textContent = `${filtered.length} / ${entries.length} 项`;
  const next = filtered.includes(last[tab]) ? last[tab] : filtered.find(r => r.src) || filtered[0] || null;
  let active;
  for (const q of Object.keys(queues)) {
    const records = filtered.filter(r => r.queue === q);
    if (!records.length) continue;
    const suffix = tab === "pair" ? groups[q].modes.join(" 对 ") : task(q);
    add(list, "h3", `${label(q)}　${suffix}`);
    for (const r of records) {
      const b = listEntry(r);
      if (r === next) active = b;
    }
  }
  if (!filtered.length) add(list, "p", "无匹配记录", "empty");
  select(next, active);
  list.scrollTop = 0;
  if (active && active.offsetTop + active.offsetHeight > list.offsetTop + list.clientHeight)
    list.scrollTop = active.offsetTop - list.offsetTop - 38;
}

function options(id, all, values) {
  $(id).replaceChildren(new Option(all, ""));
  for (const [key, text] of values) $(id).add(new Option(text, key));
}

function openTab(name, episode) {
  tab = name;
  $("list").classList.toggle("pairs", tab === "pair");
  for (const b of tabs) b.setAttribute("aria-pressed", b.dataset.tab === tab);
  entries = tab === "single" ? singles : jobs.filter(r => isPair(r) === (tab === "pair"));
  if (tab === "pair") {
    const kinds = Object.keys(outcomes);
    entries.sort((a,b) => kinds.indexOf(a.kind) - kinds.indexOf(b.kind));
  }
  const unique = key => [...new Set(entries.map(r => r[key]).filter(v => v != null))];
  options("scene", "全部场景", unique("scene").map(s => [s, `${entries.find(r => r.scene === s).queue} · ${s}`]));
  options("seed", "全部种子", unique("seed").sort().map(s => [s,s]));
  const results = tab === "pair" ? {...outcomes, absent:"无此类"} : {pass:"成功", fail:"失败"};
  options("result", "全部结果", Object.entries({...results, missing:"缺失或待补", invalid:"核验未通过"}));
  $("mode").value = "";
  $("available").checked = false;
  if (episode) {
    $("scene").value = episode.scene;
    $("seed").value = episode.seed;
    last.single = episode;
  }
  refresh();
}

for (const [q, name] of Object.entries(queues)) {
  const rows = singles.filter(r => r.queue === q);
  const verified = rows.filter(r => r.status === "verified").length;
  const col = add($("groups"), "div", null, "group");
  add(col, "b", `${q} · ${name}`);
  const text = add(col, "small", q === "U1" ? "UniVTAC " : "Recog 07 ");
  add(text, "span", `已核验 ${verified}/${rows.length}`);
}
$("run").textContent = `开发场景 · ${data.run}`;
for (const [name, href] of Object.entries(data.links)) add($("links"), "a", name).href = href;
options("mode", "全部模式", Object.keys(names).map(m => [m, fullName(m)]));
$("filters").onchange = refresh;
$("filters").onreset = () => queueMicrotask(refresh);
for (const b of tabs) b.onclick = () => openTab(b.dataset.tab);
openTab("fixed");
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--videos", type=Path, required=True, help="adaptive_videos.py 输出目录")
    parser.add_argument("--run", type=Path, help="原始运行目录，单场视频相对此目录定位")
    parser.add_argument("--out", type=Path, required=True, help="新建的离线 HTML 文件")
    args = parser.parse_args()
    build(args.videos, args.out, args.run)
    print(args.out)


if __name__ == "__main__":
    main()
