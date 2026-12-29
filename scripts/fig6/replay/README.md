# Fig. 6 原始记录核验与逐键恢复

本目录只处理已经冻结的 Recog 07 离线请求。证据修订为 `c9a37c55810116ac5284dec0be8b436d319578cc`，部署修订为 `5dd196eb02bfe2a350563ba02daa27f597ebdcae`。四张参考表均按原始文件 SHA-256 锁定。核验只读，重跑使用新目录。私有原图、张量、现场路径、授权、日志和模型均留在受控存储。

## 本次覆盖范围

- 13 条来源轨迹共 39 个计划。归档中的噪声、预测和门均通过原始字节摘要核对。CPU 使用部署的键控随机数生成规则复核 39 份噪声，无模型计算。
- V、NF 各三个种子的历史 H200 文件摘要、训练和部署回执均匹配。实物文件复核计数为 0/6，当前工作站没有这六个 model.pt。触觉编码器和视觉骨干文件已按原摘要核验。仅从受控副本读取四组归一化统计，每一组都与六个原始回执中对应的张量摘要一致。
- T_353 与 T_285 在 t=52 的 NF_s1 使用历史 E 全量投影。原采集脚本在发布前按字节验证输出。噪声和动作从对应原包读出，原始 `projections.npz` 另存。复算所有头和位置，并与历史逐头表逐个比较。24 份自然读出只留有位置 0–3 的查询及读出，另存于 `03_attention/partial`。这 24 份只用于带标记的单策略预览。
- 可形成 33 份原策略输入，其中 21 份同时具备双策略所需模态。V 来源的 18 个请求缺真实触觉，其中六个 t=56 还缺当前双路 RGB。没有借用其他轨迹，没有补零。
- 本次 2/78 键有全量缓存，0/39 对完整，未运行恢复 worker。没有新增模型调用、失败重试、训练或闭环。H200 访问受限，后述设备执行分支只完成了 CPU 侧的接口和拒绝条件测试。

## 仅用 CPU 复核交付目录

在非 L20 机器的仓库根目录执行。下列 Bash 命令使用 Python 3.10 和 NumPy 1.26。ROOT 是完整私有源包解压后的根目录，JOURNAL 是独立的受控工作目录。查看状态时 JOURNAL 可以还不存在。此命令不会向任何设备或调度器发请求。

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/scripts:$PWD"
REF="$ROOT/00_index/reference"
INPUTS="$ROOT/02_inputs"
LEDGER="$ROOT/06_data/replay_status"
ARGS=(--root "$ROOT" --inputs "$INPUTS" --reference "$REF" --ledger "$LEDGER" --journal "$JOURNAL")
python -m scripts.fig6.replay.recover "${ARGS[@]}"
python -m pytest -q -p no:cacheprovider tests/fig6/replay
```

`jobs.csv` 含全体 78 键，`missing.csv` 含 76 个未完成键，`resume.csv` 含输入足够的 52 个候选键。31 键需补原模型，19 键依赖原模型先通过，另 2 键必须核对历史 probe6 原卡。每行包括原始请求、输入文件摘要与缺失原因。不要直接把候选表当作运行许可。`archived_gates.csv.gz` 保留全部 39 份归档门值，未采集的实测 τ 留空。

## 重新从受控原始记录构建

使用空白私有 OUT。AD、PAPER、ST 分别是原 adaptive、paper_nf 和 st44_45 任务的受控根目录。BACKBONE 指向原部署所引用的三份骨干源码所在的检出目录。SENSOR 为通过组件摘要验证的 sensor.pt，NORMFILE 为同一训练划分且有 completed.json 的统计副本，JEPA 为原快照目录。仅此步骤需要本地 PyTorch 以只读方式提取校准并核对键控噪声。INPUTS 由 inputs 模块封存。

```bash
python -m scripts.fig6.replay.audit --run "$AD" --paper "$PAPER" --results docs/results \
  --reference "$REF" --backbone "$BACKBONE" --sensor "$SENSOR" --normfile "$NORMFILE" \
  --jepa "$JEPA" --out "$OUT"
python -m scripts.fig6.replay.cache --paper "$PAPER" --compact "$ST" --reference "$REF" --out "$OUT"
python -m scripts.fig6.replay.queue --root "$OUT" --inputs "$INPUTS" --reference "$REF" \
  --out "$OUT/06_data/replay_status"
```

每组数据用 READY 指向同目录 metadata.json 摘要，元数据内再单列文件摘要。原生输入使用 manifest.json。完整预测位置数为 16，历史投影重算得到 [20,8,16,64] 的 hist 权重。cur 和 NF 的 q 最后一轴分别是 32 和 16。各记忆独立做 FP64 softmax，历史按全部 64 个键归一化。每次都校验真实 τ、掩码、门、查询输入和残差。WV 逐元素误差要求 ≤ 5e−5 + 5e−5 × abs(原读出)。表格默认提供全部调用与头的前四位置均值、首次调用和全 16 位置均值。前缀键保留历史原件 trace.npz 和 attention.npz，不推算缺失位置。

## 受控恢复入口

仅供有调度权限的负责人在重新开放的独占 H200 节点上使用。需要保留只读原始交付包，在独立工作副本上恢复。补齐原始输入时先重新验证每个输入并生成新的台账，再按新摘要分配作业。禁止在 L20 节点操作。不得抢占 Table 3、时空消融或其他任务。恢复入口不申请资源，不支持设备自动选择或降级。

1. 先在已有调度系统核实任务与独占分配，保留原部署环境和原生 `worker/bin/python`。以本站真实分配信息生成私有 GRANT JSON。必需字段为 purpose（fig6）、allocation_id、hostname、device（NVIDIA H200）、uuid（完整物理卡）、exclusive（true）、expires_epoch（UTC 秒）、ledger_sha256（当前台账 metadata.json 文件摘要）和 jobs（允许执行的 job_id 数组）。此文件仅描述已经取得的调度分配。原 E 两个 t=52 交叉键还要求可读的历史 probe6 租约 identity 与成功退出记录，UUID 不可核实时从 jobs 排除。
2. 在该节点保持启动进程 CUDA 隐藏，指定 AD 为受控原部署根目录。执行 `python -m scripts.fig6.replay.recover "${ARGS[@]}" --run "$AD" --grant "$GRANT" --execute`。启动器先复查台账、逐件重算待用模型及原部署文件 SHA-256，拒绝旧结果和缺输入请求。检查节点型号、既有 campaign_locks 全局非阻塞锁、唯一指定的 H200 UUID、现有计算进程及显存。只向子进程开放这张卡，子进程退出后释放本次文件锁，保留其他任务使用的锁文件。
3. 同一时刻仅一个 worker，按种子、轨迹、时刻分组，batch 1。原生 `Worker.plan` 每键调用一次。只读 hook 记录 Q/K/V、读出与时间，不改返回值和采样过程。原策略先按字节复核噪声、输出和门，再允许同一张卡上的交叉键。交叉键只比公共输入与噪声。完成后由隐藏 CUDA 的父进程重验并写入 03_attention，交叉预测另见 02_inputs/cross。
4. 检查 JOURNAL 下 batches 和 jobs 的逐次 start.json、invoked.json、result.json 与原件。invoked 表示进入调用前已经落盘，异常中断时结合原始输出判断是否完成。已有完整 raw.npz 的中断可以先执行 `python -m scripts.fig6.replay.recover "${ARGS[@]}" --import-completed` 在 CPU 恢复。仅排除基础设施故障后可在新分配的 retry 字典按失败 job_id 填入修复原因。拒绝重复成功项、已保存待审查的原件和未通过数值验证的键。
5. 在 CPU 再次执行 queue 并指定新的输出目录。复核实际覆盖、逐键误差和同卡凭据后，再做独立统计与绘图。按站点要求归还本轮的调度分配。

离线原始张量保存在私有目录。便携重绘只读取交付数组与图层，使用源包 07_rebuild 的入口即可。
