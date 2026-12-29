# Recog 07 的原生闭环接口

仅用于主控签发的 Section 4.4 / 4.5 开发键。基准为 `c9a37c55810116ac5284dec0be8b436d319578cc`。
队列、原生调用、离线计分和恢复参考 `f399359c50f80740d50ddb9182efcbcf73b55d68`
及后续 `beea91bb48098c0b12cb13e911f2acb5d4e1e93a` 的 `scripts/table3/rollout/`。
运行时只用本批源码。

## 主控与推理端

主控持有逻辑键和设备租约。在独立源码包根目录将 `scripts` 和仓库根加入
`PYTHONPATH`。主控的渲染入口为 `scripts/casr_st/rollout/sim.sh recog07 SOCKET QUEUE`。
专属套接字与 `queue_*` 均直接位于 `CASR_RUN`。单一生产者原子发布
`ready.json`，消费者独占领取为 `active.json`，原子发布 `done.json`。
主控签收后才能派下一项。空闲时 `STOP` 退出。故障保留 `active.json` 交主控核对，
消费者不重新签发。已完成的官方失败与超时同样返回 `ok=true`。

渲染脚本继承 `adaptive_lease.sh` 的 `CASR_BASE, CASR_RUN, CASR_LEASE, CASR_GPU_UUID,
CASR_GIT_REVISION, CASR_PACKAGE_SHA256` 和 UUID 可见性掩码。当前单卡入口要求物理
索引 0 与获租 UUID 相同，沿用共享 Isaac 锁。Kit 初始化后再次核对本进程实际 UUID，
未匹配时在领取第一项之前退出。

| 签发字段 | 校验 |
| --- | --- |
| `run_id, task, mode, seed, scene, attempt, out` | 本批 `st44_45_YYYYMMDD_HHMMSS`，`recog07`，下表五个 ID，整数种子 0–2，9000–9004 或 9100–9114，正整数尝试号，未占用的绝对路径 |
| `ablation_id, parent_mode, visual_sampling, spatial_rule` | `ablation_id == mode`，其余三项取 `scripts.casr_st.spec` 的 `PARENT, SAMPLING, SPATIAL` |
| `config_hash, train_hash` | 分别是闭环配置和训练配置。由 `adaptive_plan.authorize(run, task, mode, seed, scene)` 取冻结行。省略 `train_hash` 时从该行填入 |
| `checkpoint_sha256, cache_sha256, protocol_sha256, split_sha256` | 终点权重、对应窗口的 bank 完成清单、本批协议、官方划分 |
| `revision, train_revision` | 推理源码与训练源码的完整 Git SHA。渲染端另记 `renderer_revision` |
| 可选 `order, scenes_sha256, train_seed, scene_id, scene_seed, group` | 记录派发顺序，别名和场景目录必须一致 |

| mode | parent_mode | visual_sampling | spatial_rule | 实发双指 | 有效门 |
| --- | --- | --- | --- | --- | --- |
| V_SPAVG | V | long | avg | 否 | gh |
| D_SPAVG | D | long | avg | 是 | gf, gh |
| NF_SPAVG | NF | long | avg | 是 | gq, gh |
| V_SHORT | V | short | intact | 否 | gh |
| NF_SHORT | NF | short | intact | 是 | gq, gh |

每场重新打开 `adaptive_client.Client`，以 `reset(task, mode, seed, scene)` 选择模型。
`mode` 始终是变体 ID。握手校验 `task, mode, seed, scene, checkpoint_sha256, revision`、
四个变体字段与 `bank_sha256 == cache_sha256`。变体字段可在顶层或 `input_spec` 中提供，
同时提供时两者须一致。双方清空上场传输字典。
`plan(t, packet)` 返回原 `target[16,8], gates[20,16,3], noise[16,8], latency_ms`。
门依次为 `gf, gq, gh`，未启用的位置为 −1。零历史时保留真实门值，掩码作用于历史增量。

## 观测与原始证据

原生 `Runner` 每步记录同场连续观测，最多保留 32 步。每四步在发送端调用
`adaptive_sensors.pack_history(history, visual_sampling=...)`。Long 取帧龄 31,29,…,1，
Short 取 16,15,…,1，末项另附当前。两种窗口均按段首左填充，双指取帧龄 31 至 0，
`length=min(t,31)`，历史仅在长度大于零时有效。归档核对
`adaptive_tac_archive.indices(t, mode)`，逐次保留完整观测与实际送入传输编码器的指纹。
真值、目标和分数只进入记录器。原生 `evaluate_one` 负责 100 Hz 物理、20 Hz 控制、
16 步预测、前四步执行、552 步上限和官方终局。

设 `KEY=recog07/<mode>_s<seed>/<scene>`。原件位于 `$CASR_RUN/rollout/$KEY`，
含复位、四路无损图像、请求和计划、逐步状态、指令、接触、时钟、目标与 `results.json`。
`completed.json` 或 `failed.json` 分开记录 `official_valid, archive_complete, success, gaps`。
有效终局后即使证据不全也禁止补跑。恢复结果单列，缺失提起判定记为 null。

## CPU 核验

在授权的本批输出内运行，原始回合目录只读。下列参数由主控提供。

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/scripts:$PWD"
python -m casr_st.rollout.score --out "$CASR_RUN/rollout/$KEY" \
    --media "$CASR_RUN/media/$KEY" --archive "$CASR_RUN/evidence/$KEY.tar.zst"
python -m casr_st.rollout.score --out "$CASR_RUN/rollout/$KEY" --recover
```

不带派生输出参数时只校验并向标准输出打印 JSON。媒体目录原子发布
`score.json` 与 `video.mp4`，续作时重算并重新解码。无损 tar.zst 逐成员回读核验，
传输与异地回读由主控执行。`--recover` 可搭配单独的 `--score`，不会创建正式回执。

## 离线回归

在整合主控 `spec`、`adaptive_*` 接口和共享 `features` 后，在相同 CPU 环境执行
`python -m pytest -q tests/casr_st/rollout`。测试仅用本地 Unix 套接字和离线动作回复。
可选设置 `CASR_ST_REPLAY_SCENE` 为已核验的旧 NF 回合绝对目录，须包含完整四路
`raw/*.rgb`。此时从原图重建第 0–52 步观测，验证五种模式的实发与解码字节，
并对照旧 Long 请求指纹。该检查不加载模型，不生成新实验终局。
