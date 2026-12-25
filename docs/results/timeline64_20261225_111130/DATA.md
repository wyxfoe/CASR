# 数据表与证据边界

[返回主报告](README.md) · [复算](REPRODUCE.md) · [完整索引和 SHA-256](SHA256SUMS)

## 如何追到一条结论

以 `recog/07/1203001/e01` 为例。先在 [events.csv](events.csv) 看持续力、触觉图像、可读请求、可调整时限和预先指定的盖。再按同一个 `event_id` 在 [windows.csv](windows.csv) 查 `indices`、`cue_frames`、`recovered_frames` 和 `early / late`。在 [visibility.csv](visibility.csv) 按 `part=main`、同一盖与相机复查包含该帧的半开区间。最后在 [curves.csv](figures/curves.csv) 对齐两侧触觉变化。没有在缺图帧填入其他录像。

### 输入、事件和时钟

| 文件 | 范围及注意事项 |
|---|---|
| [protocol.json](protocol.json)、[configs.json](configs.json) | 版本、来源指纹、分割白名单、采样偏移、任务与设备范围。以原始证据根为相对路径。`gpu` 表示是否在 Recog 计时。 |
| [inventory.csv](inventory.csv) | 306 条来源，键为 `task,episode`。Recog 110 条含名义开发的 20 条，FR3 196 条含 7 条原排除。FR3 的 `parquet_footer_sha256` 仅覆盖文件尾元数据，`numeric_sha256` 是段内数值包，两者均不能代替完整原片哈希。 |
| [events.csv](events.csv) | 755 行。Recog 219 次同盖持续力事件。FR3 526 次变化、3 个无确认占位、7 个无段占位。`primary=1` 每条一行，可能为占位，须联合 `primary_status` 或 `qualified` 及主表的 `verdict` 使用。平台特有字段在另一平台留空。 |
| [recog/requests.csv](recog/requests.csv)、[recog/sensor_paths.csv](recog/sensor_paths.csv) | 专家 5,260 / 582 个训练 / 验证网格，开发 2,316 个请求。`t` 为观测索引，`commit_source_t` 是承诺动作所在前缀起点，`last_adjustable_t` 含上界，`strict_previous_t` 为上一个请求。图像阈值、现成形变、同侧关联、力事件和已启用的触觉通路分列。 |
| [recog/probe_actions.csv](recog/probe_actions.csv)、[recog/contact_order.csv](recog/contact_order.csv) | 前者按对象和探查区间限制动作阶段，后者只作事后接触顺序描述。`later_sustained_probe_at_l16_cue` 为第一次再碰到该位置距主探查隔几次，未出现写 `unobserved`，无历史新增时留空。`first_lift_s` 等是整场首次，不能强配给某次接触。 |
| [clock/dev_clock.csv](clock/dev_clock.csv)、[clock/dev_index.csv](clock/dev_index.csv) | 五个场景为分组单位。`first_tick` 为 100 Hz 首次持续力起点，`confirm_tick` 晚四刻度。`t` 为 20 Hz 可取帧。开发中两者相对 reset。专家 `first_touch_s` 以首行力记录末端为零，`t_source_s` 是原时钟，应先扣 `source_frame0_s`。 |
| [fr3/timestamps.csv.gz](fr3/timestamps.csv.gz)、[fr3/observability.csv](fr3/observability.csv) | 保留原始时间文本。`source_timestamp` 是记录时钟，`onset_s / confirm_s / t_s` 与其同基准，另有相对撤出时间。`strict_t` 为更严格的三张 JPEG 条件可对齐的网格，未验证该时刻仍可调整。`audit_t` 仅供查看，无权替代缺失的 `t`。 |
| [fr3/continuous_summary.json](fr3/continuous_summary.json)、[fr3/phase_exceptions.csv](fr3/phase_exceptions.csv) | B 组独立连续帧结果，尚未合并主控复核。当前票以最终 [coverage_summary.csv](coverage_summary.csv) 为准。`ep055_005` 少一条可评，`ep117_001` 原工作区与图像不合，原字段均保留。 |

每个轨迹内的时间区间默认左闭右开。FR3 合法窗口按全轨绝对帧号取样，不能以段首重置网格。Recog 中首触确认与图像变形确认分别记录。双侧接触使用同盖同时持续的五个采样，双侧缺失 1 条，不补时间。20 Hz 图像没有独立曝光时钟，不能把当前控制帧的对齐误差外推为传感延迟。

### 视觉标签与独立审查

- [可见区间](visibility.csv)共 11,050 行，主表可无损展开到 Recog 199,728 条、FR3 62,368 条逐帧标签。`start ≤ frame < stop`，`first_source_s` 和 `last_source_s` 分别指起点与最后一帧的原记录时间。`part=initial` 为 Recog 第零帧，`later` 为主片段后的额外合法读取。Recog 以 `event_id` 区分探查对象，FR3 的同一帧按 `episode,frame,view,cue` 复用，不依赖事件号。未审查时刻不可从区间外推。
- `1` 为可辨，`0` 为有画面且可确认未见，`?` 为未定。两视角取正证据并集，双负才能确认缺失。`team_*` 保存原判，另一对字段保存复核后标签。Recog 的 `raw_visible`、`policy_only`、`visible` 为原图、策略尺寸、二者一致才采信的结果，FR3 的 `visible` 为 256 复核结果。Recog 的 `surface_sK` 仅检验局部棱纹支持，不能推断类别。详见 [逐对象区间](recog/cue_bounds.csv)、[纹理检查](recog/surface_train.csv) 与 [FR3 画面校验](fr3/pixel_checks.csv)。
- A/B 先审连续画面。主控按事件键哈希在分割和任务区域内抽取，隐藏策略、配置和结果。各取 t−31、t−13、t 的双相机原图及 256 输入。首批 Recog 9/80 训练、3/10 验证、3/3 有效开发，FR3 首批 21 条含 13/120 可评训练、6/20 可评验证和 2 条冲突。追加覆盖 5 个 FR3 争议或缺失窗口，其中 2 条可评。未基于策略输赢抽图。
- [独立审查表](adjudication.csv)的 41 个事件共 852 个视角、尺度、帧和线索判断。Recog 496 一致、44 未定，FR3 首批 240、12，追加 43、17。无明确正负相反，73 个至少一方不确定，全部保留未知。分辨率间同一线索的记录相关。这是独立 Agent 复核，非独立人类标注或准确率评估。

### 主表怎样计数

[主事件逐窗表](windows.csv)共 2,056 行，即 Recog 110×8 与 FR3 196×6。空字段表示该阶段不适用或记录不足。首事件汇总与全部后续探查用 [all_summaries.csv](all_summaries.csv) 区分，完整行在 [all_events_windows.csv.gz](all_events_windows.csv.gz)。

| 字段 | 含义 |
|---|---|
| `stage, verdict, common, all_common` | 先核对可读性、调整机会和任务相关性，再确定相同事件可共同判读的面板。四个共用配置逐组配对，额外步长按全配置共同集合。[all_stride_common.csv](all_stride_common.csv) 给出完全相同分母的补充比较。 |
| `outcome, new, current, miss` | 至少一项指定线索两路当前确定缺失且历史有证据，记一次 `new`。全都当下具备记 `current`。可判但历史未补回记 `miss`。`unknown` 不并入三项。 |
| `strict, any_alternative, raw_outcome` | 限于早于持续接触或变化起点的历史、只需任意备选的保守口径、原始尺度口径。FR3 的 `strict` 只对应段内局部变化前。 |
| `current_views, sampled, prior, recent, after_cues` | 按 `analyzed_cues` 的顺序。双视角顺序为外部和腕部，或正面和高位。竖线分隔多个位置。历史不含当前帧，`recent` 限在原生跨度内，`after_cues` 含接触以来的当前帧。 |
| `gained, lost, both, neither` | 与任务原生配置比较历史独有票。`neither` 可以包括当前就可见，不能等同于视觉失败。`post2` 按实际不同帧计数。`lost_recent`、`lost_after_cue` 与 `lost_post2` 分别核查近期位置、触后位置、至少两帧的损失。 |
| `early, late, cue_frames, group_hits, prior_groups, post_groups` | 前后两半的实际索引、每条线索的命中帧和分组。E 早、L 晚、EL 两者都有、短横线表示无命中。`coincidence` 对照补回且早于接触的帧与触后帧。`groups` 适用于所有相关位置。`both` 表示有同组也有跨组组合。 |
| `level, primary` | 主票为 `level=primary, primary=1`。`layout / surface / alignment` 只对可进入视觉核对的事件描述。`primary=0` 包含后续或其他原事件，需结合 `common`。 |

### 原始计时

[job 对应进程](processes.csv)以顺序代号隐去物理主机和 PID。[每次请求](latency_raw.csv) 和 [每次分段](latency_stages.csv) 用 `run_id,config,round,attempt,sequence` 去重。配对需同轮、同遍、同键、同噪声。第 0 轮只做验证。冷启动与每次热身见 [warmup.csv](warmup.csv)。[resource_ledger.csv](resource_ledger.csv) 是每轮每种计时口径的独立峰值，32 行。原始采样见 [telemetry.csv](telemetry.csv)。[paired_worker.csv](paired_worker.csv) 的差为比较档减参考档。分位数用线性插值，毫秒值保留原始精度。

不确定的接触物理真值、没有录像的开发线索、模型是否保留视觉内容以及正常闭环效果，都不能由成功率代理、其他机位录像或计时推定。
