# 录像与归档索引

录像保存在授权存储。路径均相对于 `runs/adaptive_20261229_013742/`。离线浏览器位于 `analysis/seal_1/videos/gallery.html`，可筛选单场、同步对比及结果。`analysis/seal_1/videos/history.html` 可并排核对当前画面与真实输入的历史帧。单场相对路径和解码记录见 [media_videos.csv.gz](data/media_videos.csv.gz)。逐场原始档案、无损字节摘要和评分见 [archive_index.csv](data/archive_index.csv)。

同步视频按仿真时钟对齐，提前结束的画面停留于末帧。T1 每场分两页，U1 覆盖 8800–8804。代表案例取冻结序列中每类最早出现的配对，T2 比 Full 和 DPX，U1 比 Full 和 D。初态按实测记录判断。下表文件相对于 `analysis/seal_1/videos/`。

| 组别 | 选择 | 场景 | 种子 | 模式 | 文件 |
|:---|---:|---:|---:|---:|---:|
| T1 | 固定 | 9000 | 0 | Full, DPX, D, V, NF, NH | `T1_9000_s0_fixed_p1.mp4` |
| T1 | 固定 | 9000 | 0 | Full, DPX, IS, POS, SS, SD | `T1_9000_s0_fixed_p2.mp4` |
| T1 | 固定 | 9001 | 0 | Full, DPX, D, V, NF, NH | `T1_9001_s0_fixed_p1.mp4` |
| T1 | 固定 | 9001 | 0 | Full, DPX, IS, POS, SS, SD | `T1_9001_s0_fixed_p2.mp4` |
| T1 | 固定 | 9002 | 0 | Full, DPX, D, V, NF, NH | `T1_9002_s0_fixed_p1.mp4` |
| T1 | 固定 | 9002 | 0 | Full, DPX, IS, POS, SS, SD | `T1_9002_s0_fixed_p2.mp4` |
| T1 | 固定 | 9003 | 0 | Full, DPX, D, V, NF, NH | `T1_9003_s0_fixed_p1.mp4` |
| T1 | 固定 | 9003 | 0 | Full, DPX, IS, POS, SS, SD | `T1_9003_s0_fixed_p2.mp4` |
| T1 | 固定 | 9004 | 0 | Full, DPX, D, V, NF, NH | `T1_9004_s0_fixed_p1.mp4` |
| T1 | 固定 | 9004 | 0 | Full, DPX, IS, POS, SS, SD | `T1_9004_s0_fixed_p2.mp4` |
| U1 | 固定 | 8800 | 0 | Full, D, V, NF | `U1_8800_s0_fixed_p1.mp4` |
| U1 | 固定 | 8801 | 0 | Full, D, V, NF | `U1_8801_s0_fixed_p1.mp4` |
| U1 | 固定 | 8802 | 0 | Full, D, V, NF | `U1_8802_s0_fixed_p1.mp4` |
| U1 | 固定 | 8803 | 0 | Full, D, V, NF | `U1_8803_s0_fixed_p1.mp4` |
| U1 | 固定 | 8804 | 0 | Full, D, V, NF | `U1_8804_s0_fixed_p1.mp4` |
| T2 | Full 胜 | 9101 | 2 | Full, DPX | `T2_9101_s2_win_p1.mp4` |
| T2 | 同成功 | 9103 | 2 | Full, DPX | `T2_9103_s2_both_success_p1.mp4` |
| T2 | 同失败 | 9100 | 2 | Full, DPX | `T2_9100_s2_both_failure_p1.mp4` |
| T2 | Full 负 | 9101 | 0 | Full, DPX | `T2_9101_s0_loss_p1.mp4` |
| U1 | Full 胜 | 8800 | 2 | Full, D | `U1_8800_s2_win_p1.mp4` |
| U1 | 同成功 | 8801 | 1 | Full, D | `U1_8801_s1_both_success_p1.mp4` |
| U1 | 同失败 | 8800 | 1 | Full, D | `U1_8800_s1_both_failure_p1.mp4` |
| U1 | Full 负 | 8801 | 0 | Full, D | `U1_8801_s0_loss_p1.mp4` |

初态对照与视频哈希分别见 [media_selection.json](data/media_selection.json) 和 [media_comparisons.json](data/media_comparisons.json)。

另有一段[事后选取的五策略回看](HISTORY.md)，保存在 `analysis/history_1316/T2_9106_s1_history.mp4`。该片复用上表范围内的单场录像，不纳入预定代表配对的选择或成功率计数。
