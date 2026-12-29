# T1 原 ACT-Tactile s0 五场

仅含 devrecog07acta 的官方终局。per_episode.csv 按回合计，probe_events.csv 按探查计。summary.csv 中 rejection、reexploration、repeated 按符合条件的事件计分。空值依相应证据列区分无适用事件与缺失，未补值。

first_touch_tick 从 1 开始计 100 Hz 物理步。状态、动作、规划索引从 0 开始计 20 Hz 边界。按预测块与实发前四步逐值核验规划时钟。原记录没有请求包哈希。仅 9000 留有原始双指 PNG，双相机为 JPEG。其余四场的 no_tactile_archive 表示影像未保存。first_read_request_t 使用既有阶段评分器，same_pad_active_at_request 另核对 ACT 当前帧。这些指标不能证明模型利用了触觉。位姿摘要只用于追踪来源。
