# 开发闭环复核命令

所有命令从仓库根执行。入口使用 Python 环境 `lfpilot`。封存数据与 GPU 权重无需提交。
原始训练、仿真脚本只供定位，本次收口只读已回传的评测记录。
历史任务没有完整保存每条 shell 命令。下方区分实际运行记录、配置来源和可重建命令。

## 快速核验

仓库副本可直接核对小文件。在持有本次 runs 的工作区，可再查完整索引及原始回执。

```bash
(cd docs/results/casr_development && sha256sum -c SHA256SUMS)
sha256sum --quiet -c runs/casr_main_experiments/reports/delivery.sha256
python scripts/package_casr_development.py --verify
```

最后一条检查任务、场景、种子、模型与分母，核对回传的原始成功记录、官方预设回执、媒体哈希和小文件。
源数据与模型初次核验使用 `scripts/audit_main_artifacts.py`，结果在
`runs/casr_main_experiments/reports/artifacts_final.json`。复核模型原件需保留同目录
`pi05_remote.sha256` 的远端校验记录。截止本轮，正式测试内容没有参与选择或计分。

## 实际运行的收口步骤

等价路径使用当前环境的 python，输出目录名保持原样。文件按独占创建，仅在对应输出尚不存在时执行。
不要直接在已封存目录重新运行。已有材料直接用上面的只读核验。

```bash
set -eu; export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
python scripts/report_univtac_tracking.py --runs control02 rgb01
python scripts/report_univtac.py --runs control02 rgb01
python scripts/compile_casr_results.py --out runs/casr_main_experiments/reports --inventory runs/casr_main_experiments/reports/artifacts_final.json --univtac runs/casr_main_experiments/univtac_grasp_classify/control02.json runs/casr_main_experiments/univtac_grasp_classify/rgb01.json
python scripts/plot_casr_development.py --figures nominal --out runs/casr_main_experiments/reports/figures
python scripts/audit_casr_media.py --out runs/casr_main_experiments/reports --decode
python scripts/index_casr_diagnosis.py
python scripts/check_forward.py
python -m pytest -q tests/
python scripts/report_tacmind_generalization.py --out runs/casr_main_experiments/tacmind_generalization
python scripts/plot_casr_development.py --figures generalization --out runs/casr_main_experiments/reports/figures
python scripts/package_casr_development.py
```

接触时间图用 `scripts/plot_casr_development.py --figures contact`，从场景 9004 原始观测复算。
`scripts/compile_casr_results.py` 同时核验旧版 TacMind 分组、OpenViTac 七策略及两批 UniVTAC。
旧的 `verified_196` 仅供追溯。为独立复算选空目录，按如下方式保留封存版。

```bash
set -eu
export PYTHONPATH="$PWD"
out="$(mktemp -d runs/casr_recheck.XXXXXXXX)"
python scripts/audit_main_artifacts.py --out "$out/models.json"
python scripts/report_univtac_tracking.py --runs control02 rgb01 --out "$out/tracking"
python scripts/report_univtac.py --runs control02 rgb01 --out "$out/uni"
python scripts/compile_casr_results.py --out "$out/normal" --inventory "$out/models.json" \
    --univtac "$out/uni/control02.json" "$out/uni/rgb01.json"
python scripts/report_tacmind_generalization.py --out "$out/official"
for k in main_results failure_analysis deployment_efficiency; do
    cmp "$out/normal/$k.csv" "runs/casr_main_experiments/reports/$k.csv"
done
cmp "$out/official/episodes.csv" runs/casr_main_experiments/tacmind_generalization/episodes.csv
```

## 训练与仿真入口

各任务的训练修订、验证及权重摘要见 [训练清单](model_inventory.csv)。各模型的 `path`
包含本机回执。按模型读取 `manifest.json`、`completed.json` 和实存的 `progress.jsonl`。
[常规来源](nominal_sources.csv) 指向原始闭环回执，区别于生成汇总时的 Git 版本。
各任务均保留原生预处理。训练 8,000 步，π0.5 批量为 32，其他为 128。
迭代步数一致不表示预训练或计算预算相同。

|任务|入口与训练组|仿真与归档|
|---|---|---|
|OpenViTac| `stage_native_train.sh` 的 stage01，`stage_openvitac_pi.sh` 的 ovpi01，`stage_rgb_baselines.sh` 的 rgbnative01 | `run_openvitac_native.py` 按 fm、pi、rgb 三组运行。两项均在 `runs/openvitac_20261215/native01/control01`。60 Hz，前缀 8，原始监督为专家指令，保留 120 Hz 记录。Hardness 的 IPC 恢复保留单独日志。|
|TacMind| `stage_tacmind.sh` 的 pilot01、caps01，`stage_tacmind_act.sh` 的 act01，`stage_tacmind_pi.sh` 的 pi01dev，视觉基线 rgb01 | `stage_tacmind_sim.sh`、`stage_pi_control.sh`，20 Hz，前缀 4。`runs/bench_dev_20261221/l20` 保存分组结果。追溯到 `docs/results/tacmind_pilot` 中 d05、act_development、pi05_development、recog_fm、recog_act、recog_pi、recog_rgb_act 和 recog_rgb_diffusion。|
|UniVTAC| `stage_univtac_train.sh` 的 unidev01，`stage_rgb_baselines.sh` 的 rgbnative01 | `stage_univtac_sim.sh` 的 replay02、control02 和 rgb01。官方 clean51，测量状态下一帧标签，60 Hz，前缀 8。`runs/univtac_20261223/output` 保存逐回合文件，推理日志在同级 logs。|

### 官方场景的来源

TacMind [官方代码版本](https://github.com/Tacmind-Bench/TacMind/tree/c32136505ccd13ff919e7bb9623d27617e1466b2)
的 `catalog_robustness_looks()` 提供全部 12 个预设。前三组为 lighting_warm、camera_left、
scale_085。后九组的实际批次为 `nominal07b`，用 `scripts/run_tacmind_catalog.sh`
顺序调用原生入口，参数为 `--tasks recog/07 --modes vision parallel query hybrid --look <preset>`。
本地 `runs/bench_dev_20261221/logs/nominal07b/{log,exit_code}` 记录执行顺序、源归档和退出 0。
`l20_checks` 目录有逐组传输校验单与日志。前三个预设未单独保存远端启动状态文件。
scale_085 转发端中断，远端已完成且最终回执和 20 个结果均可核验。该组缺少远程源包旁证，
故清单不补写退出码。12 份源归档的仿真入口和核心策略工作进程逐文件一致。

UniVTAC 使用 [isaac51 修订](https://github.com/univtac/UniVTAC/tree/d541e5568227ca3b66104d294f63c80acad7c52c)
和 [匹配的公开数据](https://huggingface.co/datasets/byml/UniVTAC/tree/e1aee7b0c95543b535e0146b2de3ee1bc6ddaabd/isaac51)。
control02 复用 control01 经哈希核对的 6 条，终止核验保留了 rgb01 的启动器异常。
官方示范回放 13 和 83 与策略所在的 8800–8804 不同。
