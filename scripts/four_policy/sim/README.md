# 两项 VT 仿真与离线核验

主控独占部署、租约、签发和复核。运行端只消费一个指定队列，启动后等待 `SIM_READY`。没有试跑、自动重试或补场模式。首个正式签发的场次也计入结果。

| 任务 | 方法和训练种子 | 场景 | 输入边界 | 执行区间 | 控制 / 物理频率 |
|---|---|---|---|---|---|
| `grasp_classify` | `act` 1、2 | U1 8800–8804 | `[t]` | `[0,8)` | 60 / 120 Hz |
| `grasp_classify` | `diffusion` 1、2 | U1 8800–8804 | `[max(0,t-1),t]` | `[1,9)` | 60 / 120 Hz |
| `recog07` | `diffusion` 0、1、2 | T1 9000–9004，T2 9100–9114 | `[max(0,t-1),t]` | `[1,5)` | 20 / 100 Hz |

## 部署接口

以下命令仅供主控在已获租约的主机执行。渲染端的 `CASR_BASE` 是含 `sim51`、`isaac-sim-5.1.0`、`campaign_locks` 的项目根。U1 还需 `uni51`，Recog 还需 `cuda_core12`、`TacMind`（含原生 policy 包、IsaacLab、资产）和 `hdf5/recog/07` 的清单与训练集。渲染进程按任务分时，Isaac 主机锁默认使用 fd 7，主设备锁由主控持有。

```bash
export CASR_BASE="$BASE" CASR_RUN="$RUN" CASR_GPU_UUID="$UUID" CASR_GIT_REVISION="$REV"
bash "$CODE/scripts/four_policy/sim/run.sh" "$TASK" --queue "$Q"
```

- 默认在同一张已分配的卡上启动独立 worker。解释器和模块路径默认是 `$RUN/runtime/pi01/env/bin/python` 与 `$RUN/runtime/pi01/lerobot-src`。可通过 `CASR_WORKER`、`CASR_WORKER_PATH` 或 `--worker`、`--worker-path` 指定。worker 清除 Kit 的动态链接与 Python 搜索路径，只接受显式的 `CASR_WORKER_LD_LIBRARY_PATH`。U1 原缓存可用 `CASR_UNI_CACHE="$RUN/cache/u1/cache"` 或 `--cache "$CACHE"` 指定。
- 主控透传时设置 `CASR_SIM_PEER="$RUN/tmp/$SESSION.sock"`，必须为该运行根内已监听的 UNIX socket。渲染端只连接此端点，连接失败即停。模型端可调用 `four_policy.sim.peer.serve(args, sock)`，参数包括 `root`、`task` 及 U1 的 `cache`。它只需要原训练环境和同版脚本，使用已连接的 socket。也可在主控提供连接 fd 时执行下面的命令。

```bash
"$WORKER" -u -m four_policy.sim.peer --root "$RUN" --task "$TASK" --fd "$FD" --cache "$CACHE"
```

- 模型端读取 `$RUN/train/<task>/<method>_s<seed>/completed.json` 及其全部列名文件。U1 用 B 的原缓存和验证记录 83 的 t=0、1、8，Recog 用 A 的 `probe.npz`、`worker_check.json` 和验证记录 1201007 的 t=0、4。在原容差下预检通过后方可进入复位。透传时渲染端无需模型、训练环境或 U1 缓存。
- `ready.json` 由主控原子发布，至少含 `task, method, seed, scene, checkpoint_sha256, out`。若附带 `queue, revision, manifest_sha256, completed_sha256`，均须吻合。`out` 为 `$RUN/rollout/<task>/<method>_s<seed>/<scene>` 的绝对路径。领取后为 `active.json`。正常落盘后写 `done.json` 并移除 active，主控验收后移走 done。异常保留 active 及已产生的证据，停止消费。`STOP` 在场间生效。主控负责跨会话唯一性及 T1/T2 同权重约束。
- 每个请求一次原生前向。DP 的种子是字符串 `0/{native_task}/{scene}/{t}/rgb_dev` 的 SHA256 前四字节小端整数。原生任务名为 `grasp_classify` 和 `recog/07`。ACT 使用零潜变量。噪声序列与训练种子分开保存。

## 原件和判据

完整保留回合目录。`completed.json` 含唯一键、训练和环境种子、版本、签发文件摘要、模型摘要、终局、步数、边界数、请求数和逐文件 SHA256。`worker.json` 记录权重绑定和预检。发生中断时检查 `failed.json`、`terminal.json` 及原生报告。队列 `ok`、`archive_complete` 和策略 `success` 独立。有效失败和超时均计入，原件不覆盖。

**U1** 保留 `claimed.json`、`reset.json`、`result.json`、`native/`、`trajectory.npz`、`controller.{json,npz}`、`rgb.zip`、`request_clock.json`、`requests.json` 及 `requests/*.npz`。原生 `take_action` 更新成功标记。原版 `snapshot` 和 `Observer` 在预抓持后及每步末尾各读取一次，包含末帧。首指按 0.04 m 归一化，完整预测仅在协议返回时还原为米。控制器按双指展开对照。固定版本的 `grasp_classify` 继承始终返回 False 的早停函数，审计仍保留具有匹配失败证据的 `early_stop`。步数上限为 300。官方 `native/video/<scene>_{success|failed}.mp4` 仅含动作后的 n 帧，以 10 fps 播放。派生视频包含复位边界，共 n+1 帧，以 60 fps 播放。

**Recog** 保留 `reset_entered.json`、`reset.json`、`trace.json`、`results.json`、`goals.json`、`events.jsonl`、`trajectory.npz`、`plans.npz`、`requests.json`、`frames.json`、四路 `raw/*.rgb` 和原生限幅文件（如有）。使用官方联合成功监视器的首次通过结果，保留环境终止、策略超时和 552 步上限。自动复位前捕获末状态和图像。两路相机及两路 GSmini 均取原始 RGB，灰度仅用于历史阶段分析。相较历史 ACT，每步保留上一帧及当前帧，控制端仅从完整 16 槽预测截一次 1–4 槽。限幅、七轴映射与连续夹爪由原生桥完成。

正确提起沿用历史 `adaptive_tac_score.stages`。横纹目标根部相对稳定后首帧升高至少 15 mm、距末端至多 60 mm，且该控制间隔任一物理子步有目标凝胶或外壳接触，连续满足三个控制边界才计入。提起后完成的分母为正确提起场次。几何、释放、稳定三项复算偏差保存在 `official_recheck_disagreements`，有差异应独立复核，保留官方判定。

## CPU 命令

在源码根使用装有 NumPy、SciPy、OpenCV、Pillow 的 Python，媒体核验需要 FFmpeg、ffprobe 和 DejaVu Sans。压缩原件复验另需 zstd。以下路径均由主控提供。

```bash
export PYTHONPATH="$PWD/scripts:$PWD" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$PY" -m four_policy.sim.contract --s0-sim "$S0_SIM"
"$PY" -m four_policy.sim.audit --episode "$EP" --checkpoint-sha256 "$SHA"
"$PY" -m four_policy.sim.audit --episode "$EP" --checkpoint-sha256 "$SHA" --out "$NEW_MEDIA"
"$PY" -m four_policy.sim.audit --episode "$EP" --verify "$NEW_MEDIA"
"$PY" -m four_policy.sim.audit --episode "$LOCAL_RECOG" --packed "$PACKED" --verify "$NEW_MEDIA"
```

`--out` 必须是原件和已封签媒体之外的新目录。核对时钟和像素、生成并逐帧解码视频后发布 `video.mp4`、`video.json`、`score.json`、`summary.json`，最后写 `READY` 摘要表。用同一版审计执行 `--verify`。跨版本复算应保留旧媒体与 READY，在新目录导出。只读核验不修改原件。`--packed` 仅适用于四路原图已单独保存为 tar.zst 的 Recog 本地副本，临时目录每场需要约 879 MiB 可用空间。原生回执哈希须与还原后的四路数据逐一匹配。

`summary.json` 可供独立复核使用，含 `receipt_sha256, reset_sha256, native_sha256, trajectory_sha256, score_sha256, video_sha256, decoded_frames, noise_seed0, prefix_start, prefix_length` 等。由主控按实际归档位置补充相对视频路径。部署代码与 A 的适配器合并后可用以下独立命令验证合成输入的原生接口，仅读官方 Python 源码。

```bash
"$PY" tests/four_policy/sim/check_recog_bridge.py --root "$BASE"
```
