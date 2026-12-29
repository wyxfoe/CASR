# 4.4 / 4.5 独立验收

本入口只读已保存的本地材料。使用 lfpilot 的 CPU 环境。仓库根目录、批次根目录和全新输出子目录分别记作 REPO、Z 和 OUT。

~~~bash
conda activate lfpilot
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GIT_NO_LAZY_FETCH=1 GIT_OPTIONAL_LOCKS=0
export PYTHONPATH="$REPO"
CHECK=scripts.casr_st.inventory.acceptance
~~~

## 训练专项

~~~bash
python -B -m "$CHECK" --run "$Z" --fits-only --out "$OUT"
(cd "$OUT" && sha256sum -c SHA256SUMS)
~~~

输入为冻结计划、短窗缓存凭据、同级原 Adaptive 批次、训练终点、本地源包、调度表和主控同步的 verify_h200 快照。可显式传入 --old 指定原批次。检查每个模型的签发、租约、训练日志、权重、原生归一化、父模型和随机流、验证窗口与误差、工程签收和部署门。源包每个成员与固定 Git 对象逐一核对。仅在本地读取的文件标为 local_bytes。未同步的恢复状态按 accepted_resume_receipt 标记，保留原始 SHA-256。检查远端验收程序的固定版本、完成记录和回执，不在本地声称重新读过恢复状态。只比较已记录的部署回放，不调用推理服务。

训练专项输出 models.csv、endpoint_proof.csv、file_index.csv、deploy_replay.csv、source_index.csv、audit.json 和 SHA256SUMS。此次批次固定的模型证据摘要按模式、种子顺序对完整的 15 条记录做规范 JSON 哈希，区别于 CSV 文件字节哈希。重建时可加 --compare 指向先前的专项输出。

## 原始终局和独立复算

~~~bash
python -B -m "$CHECK" --run "$Z" --out "$OUT" --require-complete
~~~

主统计表无需参与计算。可加 --tables 指向已有六张 CSV 的目录，逐键对照模型、回合、分种子、阶段、配对和提起分层。可加 --current 指向已封存的 Table 3 批次。仅当两种 Current 共 6 个模型和 120 个回合全部核准时才会合并。不提供或签收不全时列作 pending_table3。可选项不影响本轮 15 个模型与 300 场的完整性。

--require-complete 在存在本轮缺项时写出逐键 exceptions.csv 并返回 2。原生终局已核准时，缺评分或媒体仍保留成功和提起判定。对内在证据冲突直接报错。未签收原生记录单列，不用默认输赢填入主配对。严格子集比较 reset 和 initial 的关节、物体、碗位姿，四元数整体反号等价。首帧差异另计。所有配对共享按场景生成的 10,000 次抽样，种子固定 20261229。四臂交互只用共同键。

逐帧解码 H.264 视频并检查时间戳。保留的原图会逐帧校验，存在完整传感器对时重建请求输入。原图移存后，通过帧摘要、已核验评分、归档清单和镜像签收确认来源。归档索引中 local_verified 表示已读取本地压缩包并逐成员验哈希，mirrored 与 legacy_vault 仅表示对应的既有归档凭据通过。原件不在本地时，触觉图像匹配依赖已签收的传感记录，并独立检查力信号和请求对齐。

## 空目录重建

在同一代码版本和已提交的历史公开数据上，使用上一次原始验收导出的 evidence.json 和单独保存的 SHA-256。未传 --evidence-sha256 时检查相邻 SHA256SUMS 中的唯一条目。--compare 要求原验收输出的各个文件与新输出逐字节相同。

~~~bash
cd "$EMPTY"
python -B -m "$CHECK" --evidence "$OUT/evidence.json" --evidence-sha256 "$PIN" \
    --compare "$OUT" --out rebuilt --require-complete
(cd rebuilt && sha256sum -c SHA256SUMS)
~~~

公开重建只复算脱敏的逐项证据、覆盖和表格。视频解码、原始训练文件和归档读取属于原始验收。所有输出目录必须为空或尚未创建。脚本不会启动训练、仿真、远程访问或派发。
