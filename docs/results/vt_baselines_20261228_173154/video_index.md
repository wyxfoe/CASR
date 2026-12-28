# UniVTAC Grasp Classify 视频与原始证据

本机根目录为 `/home/sia/Workspace/IROS2027/tacloop/runs/vt_baselines_20261228_173154`，下文记为 `$R`。视频仅保存在私有归档。五条同步视频全部从官方预抓持完成后的第一个决策状态开始，以 60 帧每秒播放，每个状态占一帧。左列是 ACT-Tactile，右列是 DP-Tactile。结束较早的一侧保留终态及其仿真时间。场景的表面和目标标签仅用于后期标注。

| 文件，相对 `$R/uni/videos/` | 表面与目标 | ACT 成功步 | DP 成功步 | 总帧数 | 回看重点 |
|---|---|---:|---:|---:|---|
| `8800_comparison.mp4` | 粗糙，橙 | 31 | 39 | 40 | DP 第 8 条指令的方向未定，首次到达橙色区 |
| `8801_comparison.mp4` | 粗糙，橙 | 40 | 38 | 41 | 0.133 s 处 ACT 重规划，后续完成任务 |
| `8802_comparison.mp4` | 光滑，绿 | 26 | 30 | 31 | 两者首次到达绿色区 |
| `8803_comparison.mp4` | 粗糙，橙 | 30 | 35 | 36 | 两者首次到达橙色区 |
| `8804_comparison.mp4` | 光滑，绿 | 30 | 33 | 34 | 两者首次到达绿色区 |

独立回合目录名为 `<scene>_act_tactile` 或 `<scene>_diffusion_tactile`，下文记为 `<case>`。

- `$R/uni/videos/<case>/{head,wrist,combined}.mp4` 分别是头部视角、腕部视角和包含两路触觉的四画面。全部 35 个 H.264 文件逐帧解码成功。[文件索引](video_files.csv) 含分辨率、时长、解码帧数、近静止时长和 SHA-256。每场另有 `<scene>_preview.jpg` 对应 0、8、24 步及终态。
- `$R/uni/sim/<case>/rgb.zip` 含四个传感器从第 0 步到终态的 1,368 张无损 PNG 中属于该回合的图像。每步记录的 `trajectory.npz` 包含物体和两个垫的位姿、机械臂、实际动作、完整预测块、耗时和官方成功标志。另存 `reset.json`、`controller.npz` 和 `result.json`。[回合证据哈希](uni_evidence.csv) 可用于逐文件核验。
- `$R/uni/sim/<case>/requests/<step>.npz` 保存实际输入、本体、四路图像、编码器入口归一化映射、双指张量、模型身份和完整输出。[45 次调用](uni_packets.csv) 的输入哈希、左右指特征方差、随机种子和延迟可与[逐场结果](uni_scenes.csv)配对。已逐次确认实际输入和同期原图一致，两个传感器的特征方差均大于零。
- `$R/uni/logs` 保留模型端、仿真端及部署自检的日志和退出码。场景会话号为 `1798452696277520379`。仿真步长由物理时钟决定，播放速度不受网络和渲染等待影响。详细复算见[归档指南](REPRODUCE.md)。
