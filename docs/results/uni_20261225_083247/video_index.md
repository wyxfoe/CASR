# UniVTAC 本地录像

录像保存在主工作区，Git 只含索引和复算工具。共享工作区可直接打开 [离线播放器](../../../runs/uni_20261225_083247/artifacts/UniVTAC_gallery/index.html)，或复制 [完整压缩包](../../../runs/uni_20261225_083247/artifacts/UniVTAC_gallery.zip)，解压后打开 `index.html`。压缩包内所有文件使用相对路径。

- [8801 七路同步](../../../runs/uni_20261225_083247/artifacts/media/overview/scene8801.mp4) 与 [前 72 步的四分之一速回放](../../../runs/uni_20261225_083247/artifacts/media/overview/scene8801_first72_quarter_speed.mp4) 适合先看。上排依次为 S1 Vision、Parallel、Query、Hybrid。下排为同期 S0、S2、S3 和说明。
- [8801 四策略](../../../runs/uni_20261225_083247/a/sync/s1_8801.mp4)、[全程慢放](../../../runs/uni_20261225_083247/a/sync/s1_8801_quarter.mp4) 和 [五组 Vision](../../../runs/uni_20261225_083247/b/movie/vision_8801.mp4) 显示各自的运动时序。五组 Vision 包含两次原版参考。
- [全部文件与哈希](data/movies.csv) 中 `local_video` 以 `runs/uni_20261225_083247/` 为根。[本地逐条打开](../../../runs/uni_20261225_083247/artifacts/UniVTAC_gallery/video_index.md)。GitHub 网页无法直接访问本地目录。
- 七路视频中的红点表示该指令的改写、实跳或执行后跟踪出现越界。看到执行后状态才显示，编号仍归于指令 t。单项几何条件达标，不保证同一姿态满足全部官方条件。可查[逐时刻原数值](../../../runs/uni_20261225_083247/artifacts/media/overview/scene8801.csv)。

## 先看 8801

| 录像 | 时间点 | 观察要点 |
|---|---|---|
| [S1 Vision](../../../runs/uni_20261225_083247/artifacts/media/references/videos/fm_single01_8801_vision.mp4) | t=24，0.40 s | 首次告警，随后短暂进入水平范围，高度不够 |
| [S1 Parallel](../../../runs/uni_20261225_083247/a/parallel/verified/videos/a_parallel_8801_parallel.mp4) | t=23–40，0.38–0.67 s | 保持水平对齐并继续下降，成功 |
| [S1 Query](../../../runs/uni_20261225_083247/a/query/verified/videos/a_query_8801_query.mp4) | t=32–40，0.53–0.67 s | 先回退，后告警。另看 t=238–242，先后满足水平与高度条件 |
| [S1 Hybrid](../../../runs/uni_20261225_083247/a/hybrid/verified/videos/a_hybrid_8801_hybrid.mp4) | t=23–40，0.38–0.67 s | 与 Parallel 同一步成功 |
| [S0 Vision 同期原版](../../../runs/uni_20261225_083247/artifacts/media/references/videos/fm_native01_8801_vision.mp4) | t=8，0.13 s | 第九条指令即发生大跳 |
| [S2 Vision](../../../runs/uni_20261225_083247/b/s2/verified/videos/b_s2_8801_vision.mp4) | t=31、40 | 先达到错垫的几何条件，后告警 |
| [S3 Vision](../../../runs/uni_20261225_083247/b/s3/verified/videos/b_s3_8801_vision.mp4) | t=32 至 300 | 错垫上方停留，动作保持连续 |

全部 55 份单回合与 9 份对比均为 H.264 / yuv420p。共解码 13,854 帧，未发现黑帧或整条静止。正常速度 60 fps，同帧慢放 15 fps。每段都从预抓持后的第一帧开始，保留失败尾段，提前终止的策略只在同步视频保持终帧。旧原生文件有 10 fps 标记，复盘用保存的观测帧按控制时钟重新封装。新批次 25 条对应 3,927 个控制步、3,952 帧，其他为原始记录和派生对比，没有重复计分。
