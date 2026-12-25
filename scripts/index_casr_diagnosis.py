"""Publish a local manifest of scored runs and repeat recordings without merging their outcomes."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from casr_movie import read, write, sha, require

BASE=Path("runs/isaac_visual_diagnosis")
MAIN=Path("runs/casr_main_experiments")


def write_rows(path,rows):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def index(summary,dest):
    files=[MAIN/"tacmind_insertion/insertion_diagnostics.json",
           MAIN/"tacmind_recog_eight/recog_diagnostics.json"]
    checked=read(summary/"media_checks.json")
    videos={row["path"]:row for row in checked["records"] if BASE in Path(row["path"]).parents}
    for path,v in videos.items():
        require(sha(path)==v["sha256"] and int(v["nb_frames"])==v["decoded"],"changed video")
    evidence=[e for fp in files for e in read(fp)["evidence"]]
    archive=read(summary/"failure_analysis.json")
    scores=[x for x in archive["episodes"] if x["benchmark"]=="TacMind"]
    selected={(e["task"],e["scene_seed"],e["policy"]):e for e in scores}
    require(len(selected)==len(scores)==140,"incomplete score sample")
    rows=[]
    records=[]
    for e in evidence:
        s=e["sample"]
        task,scene,mode=s["task"],s["scene_seed"],s["policy"]
        folder=BASE/task.replace("/","_")/f"seed_{scene}"/mode
        m=read(folder/"metrics.json")
        src=Path(m["source"])
        trace=read(src/"trace.json")
        require(sha(src/"trace.json")==m["trace_sha256"]==s["trace"] and
                sha(folder/"trajectory.npz")==m["trajectory_sha256"] and
                all(sha(src/k)==v for k,v in trace["files"].items()),"changed sensor recording")
        original=selected.get((task,scene,mode))
        if mode=="expert":
            kind="expert"
        else:
            require(original is not None,"unmatched trial")
            kind="scored" if s["run"] in Path(original["source"]).parts else "diagnostic_repeat"
        identical=e["comparison"]["bitwise_states"]
        fields=e["comparison"]["different_fields"]
        require(not fields or fields==["external_camera"],"unreviewed change")
        if scene==9000:
            require(identical and not fields and all(str(folder/(k+".mp4")) in videos
                    for k in ("overview","agentview","external","tactile","wristview","contact_quarter")),
                    "missing primary view or unmatched reset")
        vlist=[p for p in videos if Path(p).parent==folder]
        item=dict(**s,record_type=kind,bitwise_reset=identical,different_fields=" ".join(fields),
                  official_score_source=original["source"] if original else None,
                  metrics=str(folder/"metrics.json"),trajectory=str(folder/"trajectory.npz"))
        rows.append(item)
        records.append(dict(**item,recordings=vlist,checkpoint=m["checkpoint"],rng=m["inference_rng"],
                            reset_comparison=e["comparison"],trace_folder=str(src),
                            source_hashes=trace["files"],trajectory_sha256=m["trajectory_sha256"],
                            metrics_sha256=sha(folder/"metrics.json"),first_clip=e["first_clip"],
                            peak_clipped_or_raw=e["peak_gripper"],severe=e["first_over_1_1"]))
    counts=Counter(x["record_type"] for x in rows)
    require(counts=={"expert":2,"diagnostic_repeat":12,"scored":90},"wrong repeat attribution")
    notable=[x for x in archive["clipping"] if x["task"]=="precision/04" and x["scene_seed"]==9001
             and x["policy"]=="parallel"]
    peak,=notable
    require(abs(peak["peak"]["raw"]-7.320710659)<1e-6,"wrong clipped run")
    unique=[row for row in videos.values() if min(row.get("gsmini_left_unique_crc",2),
                                                 row.get("gsmini_right_unique_crc",2))==1]
    dest.mkdir(parents=True,exist_ok=True)
    write_rows(dest/"failure_analysis.csv",rows)
    write(dest/"experiment_manifest.json",dict(stage="development",clock_hz=20,training_seed=0,prefix=4,
          task_source_revision="c32136505ccd13ff919e7bb9623d27617e1466b2",
          source_reports={str(fp):sha(fp) for fp in [*files,summary/"failure_analysis.json",summary/"media_checks.json"]},
          recorded_roles=counts,scored_episodes=len(scores),legacy_without_state=len(scores)-counts["scored"],
          trials=records,legacy_anomaly=peak,media=videos,still_pad_streams=unique))
    with (dest/"README.md").open("x") as f:
        f.write(HELP.format(videos=len(videos),frames=sum(r["decoded"] for r in videos.values()),
                            still=len(unique),digest=sha(dest/"experiment_manifest.json")))
    print("Diagnostics",counts,len(videos),"videos",len(unique),"single-CRC pad movies")


HELP="""# TacMind 开发闭环录像与逐步证据

优先看 [静态插入七路](precision_04/seed_9000/comparison.mp4)、
[静态专家与 Query](precision_04/seed_9000/expert_vs_query.mp4)、
[移动插座七路](dynamic_00/seed_9000/comparison.mp4)、
[移动专家与 Query](dynamic_00/seed_9000/expert_vs_query.mp4)、
[遮挡瓶盖八策略](recog_03/seed_9000/comparison_eight.mp4) 和
[开放瓶盖八策略](recog_07/seed_9000/comparison_eight.mp4)。
播放时钟 20 Hz，提前结束后保持最后状态。目录名 first3 与旧版 comparison 的子集保留作溯源。

## 分母和时间

- [逐项诊断](failure_analysis.csv) 有 104 条状态记录。两条为官方在线专家，12 条为单独插入诊断复现，
  90 条为原始计分回合（识别 80、插入 π0.5 10）。原有其余 50 条插入计分回合仅保留结果和被裁剪的动作。
  [正常闭环总表](../casr_main_experiments/reports/main_results.csv) 的 TacMind 分母是 140。
  [逐次计分结果](../casr_main_experiments/reports/failure_analysis.csv) 中空值表示无法核验。
- 各任务场景 9000 以第一条控制指令前的状态为零点。检查过 reset 与策略起点的实测关节、
  速度、末端、物体与容器位姿和任务契约。场景 9000 的记录逐项一致。静态 9001、9003 的
  π0.5 与补录 Parallel 物理初态一致，额外诊断相机配置不同。相机不进策略。
- 每个主录像目录含外部、腕部、额外侧视、双指拼图和组合视频。contact_quarter 是局部 0.25 倍速，
  mesh_approach_quarter 以几何靠近为参考。时间与帧号在 metrics.json 内可查。其余多数场景仅有轨迹。
  manifest 中的 runs 路径相对仓库根目录。轨迹和指标文件保持原样。

## 关键证据

- 静态 Vision 与 Query 的诊断复现从 0.55、0.70 秒起偏离专家，定义为连续五个边界插头位置差至少 10 mm。
  都在 3.20 秒首次达到网格间隙不超过 0.2 mm，当时径向误差为 13.94、12.07 mm，官方容差为 2 mm。
  大幅夹爪越界（绝对值大于 1.1）分别从 10.80 和 13.20 秒出现。原始记录缺少可用的插头与插座接触对回调，
  几何接近不能证明接触力。
- 历史静态 Parallel 9001 首次越界为 0.10 秒的 −1.002990。10.20 秒首次超过绝对值 1.1，
  13.85 秒第 278 条动作达到 +7.320711，实际裁为 +1。该次没有同步物体位姿。
  补录提前结束，不能把补录时刻与历史峰值拼接。完整原始和下发向量见 manifest 的 legacy_anomaly。
- 动态 Query 9000 在 1.65 秒开始偏离专家。3.25 秒出现相对夹具移动且持续失去接触的滑落实测代理，
  最小网格间隙约 40.32 mm。初始已经夹持，不能把这一段解释为桌面抓取失败。
- 插入主阶段 B 为接近错误，C 为夹持丢失，D 为搬运滑落代理，E 为对齐不足，F 为几何靠近后未纠偏，
  G 为接近但未成功，H 为运动停滞。没有初态异常证据时不填 A。held_to_end 只看末帧是否至少一侧仍有接触。
  释放后该值为假，不能单独当滑落。识别任务按原始接触、抬起对象和官方放置判据分阶段。

## 视频核验

{videos} 个 H.264 文件共 {frames} 帧。已对照 ffprobe、完整解码、黑帧、相邻帧和 SHA-256。
有 {still} 个双指视频至少一侧原始帧 CRC 始终不变，保留这些录像。识别 03 场景 9000 的 ACT、
ACT Tactile 和 DP 双指无有效持续接触，识别 07 同场景 Hybrid 只有右侧图像变化。
[本地结果清单](experiment_manifest.json) 的 SHA-256 为 `{digest}`。
"""


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary",type=Path,default=MAIN/"reports")
    p.add_argument("--out",type=Path,default=BASE)
    args=p.parse_args()
    index(args.summary,args.out)
