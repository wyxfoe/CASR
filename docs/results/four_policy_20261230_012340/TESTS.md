# 四策略核验记录

CPU 发布环境为 Python 3.10.22，代码提交 `e9a46727ac2f11072c0edfa9bf95de36b11db3d4`。保留 `scripts`、仓库根和既有 latent-A2A 目录于 PYTHONPATH，关闭 CUDA 可见性。完整命令见 [复算说明](REPRODUCE.md)。本地记录为批次下的 `control/logs/finalsuite01.log` 与同名退出码文件，退出码 0。

| 检查 | 结果 |
|---|---|
| `python scripts/check_forward.py` | 7/7 |
| `python -m pytest -q tests/four_policy/ -rs` | 173 通过，7.88 s |
| `pytest -q tests/ -rs` | 1,298 通过，10 跳过，15 项子测试通过，62.20 s |

跳过项为历史 Hybrid 专用 CPU 私有归档 5 项、历史 S3 归档 5 项。当前批次的专项测试没有跳过。两个测试层次有重叠，不能相加。

## 执行中发现和纠正的问题

- 首次全库收集遇到四组同名测试模块冲突。为新增文件加唯一文件名前缀，未改旧用例，随后全库收集通过。
- 首次主控核对历史终局时，旧版 T1 的 ACT-VT、种子 0、场景 9000 报终止文字不一致。原生限时文字为 `policy time limit`，旧索引为 `time_out`。只在该批次与旧索引比对时映射别名，仍核对种子、步数、原生布尔值、权重和轨迹。修正后历史 220/220 场可核对。未重跑仿真。
- 七个新增训练键各含四路图像的输入方差、特征方差和梯度记录，详见 [通路证据](stream_checks.csv)。两路触觉进入计算图不能单独证明触觉提高任务成功率。训练、重载、帧数和采样器证据见 [训练核验](training_checks.csv)。
