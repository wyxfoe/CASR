# 四策略独立复核

本包只读历史开发记录和已经封存的回执。所有导出都要求新目录。脚本不加载策略，不调用仿真、训练、派发或硬件接口。仿真权重文件的实测 SHA256 由主控出具，本包将它们和逐场记录、训练清单、终步回执对账。

## 从脱敏材料复算

在检出目录中运行。下文的 `PY` 是 Python 解释器，`INPUT` 指向独立复核的脱敏输入目录，`F` 指向主控发布的结果目录，`OUT` 是本地复算根。保留原来三个研究包在 `docs/results` 中的相对结构，或者通过 `--results` 指定其共同父目录。纯制表需要 NumPy，无需访问运行目录或远端。

```bash
export PYTHONPATH="$PWD/scripts:$PWD" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for pass in a b; do
  "$PY" -m four_policy.audit --archive "$INPUT" \
    --storage-index "$F/fr3_storage.csv" --checkpoints "$F/checkpoint_manifest.csv" \
    --coverage "$F/coverage_after.csv" --require-complete --out "$OUT/$pass"
done
"$PY" -m four_policy.audit.release --tables "$OUT/a" --against "$OUT/b" \
  --archive "$INPUT" --storage-index "$F/fr3_storage.csv"
```

- `INPUT` 中保留 `native_checks.csv`、`new_episodes.csv`、`sim_reset_pairs.csv`、`archive_gaps.csv`、`archive_summary.json` 和 `archive_SHA256SUMS`。后者校验前五个文件。只需发布脱敏索引与小表。
- `--master-native <native_check.csv>` 可另行比较主控对实际已观测键的独立核验。主控的 `--coverage` 需列全 300 个键。终局以 task、method、train_seed、scene_id 唯一定位，并校验 queue 和旧账本 book。共同证据逐键一致后才接受汇总。
- 部分结果可省略 `--require-complete` 和尚未完成的主控清单。仅有新增终局表时，使用 `--new <new_episodes.csv>` 代替 `--archive`，也支持 JSON 和 JSONL。这种轻量复算不包含完整的实测初态差和独立失败诊断。两种输入都从历史 220 场出发，禁止重复加入旧终局。
- `--require-complete` 核对 300 场、24 个仿真训练键、主控权重清单、新增归档及 36 份 FR3 存储证据。归档异常和官方成功分列。未结束的组合按缺项报告。一个键的有效失败、超时和环境提前终止均进入分母。缺证据写 N/A。
- `audit_SHA256SUMS` 只覆盖本包导出的表及摘要。`release` 比较两个目录的校验文件及每个文件的字节摘要，复核主表和种子分母，另用十进制按种子 SSE 与元素数重算 FR3，检查四份英文 booktabs 表的结构、列数及行序。排版需 LaTeX 与 booktabs。

## 从原件独立提取

限在持有原件的授权本机运行。需要 NumPy、SciPy、ffprobe，读取压缩的 Recog 图像时还需要 zstd。下文 `R` 是历史 runs 根，`X` 为当批根，`D` 为隔离输出根。

```bash
"$PY" -m four_policy.audit.archive --runs "$R" --run "$X" \
  --decode-history --require-complete --out "$D/final_input"
```

可先省略 `--run` 和 `--require-complete`，单独生成历史包。后续将 `--decode-history` 替换为 `--prior-movies <历史包>/native_checks.csv`，逐个重新计算历史录像摘要并检查已有帧数。仅预览时可用 `--quick-streams` 跳过大体积 Recog 像素流，完整验收不接受此模式。

- 仅读取白名单的 `rollout/<task>/<act|diffusion>_sN/<scene>`、对应 `train/<task>/<method>_sN` 和 `media/<book>`。同名历史媒体备份不会重复计分。程序读取 `READY` 校验四个媒体文件，并独立逐帧解码。U1 合成视频有 n+1 帧、60 Hz，原生视频有 n 帧、10 Hz。Recog 合成视频有 n+1 帧、20 Hz。新录像索引相对 X，历史录像索引相对 R。
- U1 对齐预抓持后的关节、末端、物体和两垫位姿，逐步核对目标垫局部位置及姿态门限、原生终局与控制器回读。核对每个 VT 请求的双指和双视角图像摘要、本体、权重标识、动作块和首指米制转换。ACT-VT 取 [0,8)，DP-VT 取 [1,9)。历史 T1 ACT-VT s0 的 9000 有损，9001 至 9004 缺原图及录像，全部保留。
- Recog 由稳定前实测坐标恢复物体排列和目标槽，核对稳定后的初态。逐步复查目标独占、释放和连续 0.5 秒稳定条件，验证实际执行前缀、限幅、控制器映射和夹爪指令。ACT-VT 取 [0,4)，DP-VT 取 [1,5)。新增 DP-VT 逐通道流式核对 `raw/*.rgb` 或 `packed/<book>.tar.zst` 中四路完整图像、各帧和双帧请求的摘要，全程不落盘解压。
- DP 的每个请求按 `0/{native_task}/{scene}/{t}/rgb_dev` 取 SHA256 前四字节的小端无符号值。原生任务名为 `grasp_classify` 和 `recog/07`。`noise_sha256` 是所有请求按时序拼接的小端 uint32 序列摘要。ACT-VT 的随机字段只核对历史报文格式，实际零潜变量，噪声列 N/A。
- 逐场 `terminal_recomputed` 表示原始轨迹、时钟与官方终局通过独立核对。只有有效终局、缺少完整归档的键保留并报告缺口。缺少 READY 的键也保留成绩。原件冲突时按 book 报错，核对版本后重新读取，不按结果选择记录。

### U1 逐请求核查

额外的只读入口使用 CPU 版 OpenCV 从原始 PNG 恢复实际请求的双视角和左右指画面，按原生缩放、颜色与顺序对比图像字节。按归档查找表恢复归一化编码器输入，核对两路触觉、状态、首指单位、请求时钟和最终下发的指令。只输出请求时刻、索引、噪声、摘要和核验标记。

```bash
"$PY" -m four_policy.audit.u1 --runs "$R" --run "$X" --archive "$D/final_input" --out "$D/u1_online"
```

## 表格口径

`sim_main` 按 U1、T1、T2 分列。T1 和 T2 在同一任务、方法和种子下共享权重。`sim_paired` 顺序为 CASR 减 Vision、ACT-VT、DP-VT，仅用相同训练种子和场景。胜平负按回合对统计。每场景先平均该场景共同种子的差值，然后在各组内用 NumPy 默认生成器、种子 20261230，有放回抽样 10,000 次，取 2.5% 和 97.5% 线性分位。差值单位为百分点。覆盖不齐时 `delta_pp` 是回合对平均，`scene_mean_delta_pp` 是场景等权平均，区间对应后者。五场组仅作描述。

`sim_reset_pairs.csv` 按同种子同场景报告 CASR 与对照的实测关节及目标位姿差。`sim_reset_summary.csv` 中的相同初态要求关节、末端、物体和目标区域的记录值完全相同。U1 在预抓持后比较，Recog 在稳定后比较。场景编号相同并不保证实测初态相同。

`sim_stages` 的 U1 分母是各材质已知回合。Recog 正确提起需目标抬高至少 15 mm、距离末端不超过 60 mm 且有接触，连续三个控制时刻满足。提起率分母为可判定回合，提起后完成率分母为正确提起回合。缺辅助信息只影响相应条件分母。`sim_failures.csv` 单列失败诊断。

## FR3 私有交接

`fr3` 按原 dit02 训练和验证记录复核 Cap、Draw、Dispense、Gauze，分别有 4057、2890、1735、1321 个有效验证窗口。每窗为完整的 16 步专家绝对指令 A[t+1:t+17]。七轴关节按 1000 × sqrt(总 SSE / 总元素数) 得到 mrad，夹爪单独按开度比例计算。CASR 沿用 `user_completed_pending_import`，不生成或补填数据。

`storage.py` 是独立标准库只读入口，按固定清单串行读取 36 组存储文件。已有封存的私有 JSONL 时直接复用。它只读元数据、文件摘要及归一化缓冲，不反序列化策略。Vision 外部冻结编码器没有单独重新校验。

```bash
"$PY" -m four_policy.audit.handoff --storage "$D/storage01.jsonl" \
  --private-out "$D/fr3_handoff.csv" --out "$D/fr3_public"
```

仅 `fr3_public/fr3_storage.csv` 和 `fr3_public/fr3_handoff_public.csv` 属于脱敏数据。私有 JSONL 和权限为 0600 的 `fr3_handoff.csv` 不进入公开包。授权本机可给 `release` 另加 `--private-handoff "$D/fr3_handoff.csv"`，逐个比对私有字段、权限、共享列和路径隔离。
