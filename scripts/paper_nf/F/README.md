# NF 终局独立验算

本入口仅用 Python 3.10 标准库和 NumPy，从原始回执复核开发闭环。不加载模型、不访问服务、不调用训练器、仿真器或主表生成器。独立结果只供交叉检查。

## 命令

在含本提交的仓库根目录执行。先把 `RUNS` 指向已授权的历史归档根目录，`PAPER` 指向本轮运行目录，`TABLES` 指向最终两张 CSV 所在的冻结目录。把 `OUT` 设为新的输出目录。两个模式均拒绝覆盖。脚本会在所有检查通过后写出校验清单，最后写 `READY`。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s tests/paper_nf/F -v

# 复现 F 的固定部分快照
python -B -m scripts.paper_nf.F.verify --partial --runs "$RUNS" --results docs/results \
  --locked "$PAPER/M/locked" --external "$PAPER/M/external" \
  --baseline "$PAPER/F/audit/ready.csv" --out "$OUT"

# 待全部交付后，另设全新的 OUT 目录做严格复核
python -B -m scripts.paper_nf.F.verify --strict --runs "$RUNS" --results docs/results \
  --locked "$PAPER/M/locked" --external "$PAPER/M/external" \
  --baseline "$PAPER/F/audit/ready.csv" --tables "$TABLES" --out "$OUT"
(cd "$OUT" && sha256sum -c READY && sha256sum -c SHA256SUMS)
```

部分模式省略 `--baseline` 时取启动时可见的已封集合。指定后只复核该索引锁定的场次，可另传同一截点的 `--tables`。严格模式始终要求全部 55 个许可键，指定的历史索引仍会校验，不能缩小分母。原始文件只读。失败时退出非零，不签发完成标记。未获授权的主机、未封目录及已被覆盖且无存证的历史无法据此核验。

## 验收口径

- 冻结计划与公开终局的摘要由 `frozen.py` 固定。查验 90 个内部模型的训练完成回执、末步摘要和持久化账本。内部模型本体未重新读取。外部 5 份权重逐文件流式计算 SHA-256，核对配置、训练种子和原生动作前缀。
- 660 场逐一对齐计划、签发、受理、完成、控制回执、媒体回执、归档与公开逐场表。控制回执与原生完成文件分别核验。U1 逐场划分字段为空，划分取训练回执。按队列、成功标志、训练种子分 18 层，对英文逗号连接的 `queue,task,mode,seed,scene` 取 ASCII 字节的 SHA-256，每层选择摘要最小的一场复核原始状态。抽样不外推为全面重判。
- 历史 Recog 07 ACT 的 5 场按同一官方结果中的五个环境种子逐一核对，保留 `time_out` 对应的官方超时。历史 U1 两策略共 10 场逐一核对姿态、首次成功与真实指令。ACT 从位置 0 执行 8 步，DP 从位置 1 执行 8 步。两个策略都只有训练种子 0。
- 新增只接受 `media/<book>/READY` 及匹配的原生 ACT 证据。核对视频字节摘要和既有帧数回执、传感索引、触觉与相机输入指纹、每次预测块、4 步执行前缀和实际轨迹。未重新解码视频或读取原始图像。Recog 07 按水平盖、两个排除盖、释放与连续 0.5 秒稳定窗复核，提起须有负载、根部上抬至少 15 mm、距末端至多 60 mm 且连续 3 个状态。U1 按初始目标垫的局部坐标和朝向复核。重算和官方终局不合即报错。
- 内部 660、历史外部 15、新增 ACT 55 合计应有 730 个唯一回合。缺权重的 80 个键仅在 `excluded.csv` 列出。未封场次仅在部分模式列为待定。同键、重复终局回执或轨迹、未知场次、错误权重、非原生终局、计数不合都会拒收。跨组总量仅核账。
- `per_episode.csv` 必须含上述五列联合键及 `success`，取值严格为 0 或 1。按原名使用 V、D、NF、Full、ACT-Tactile 和 DP-Tactile 等。若含权重、回执、轨迹、复位、评分摘要或步数，则同源逐项核对。权重列识别 `checkpoint_sha256`、`weights_sha256`、`weight_sha256`。仅有最小列时核对冻结证据中的权重与逐场成功，无法验证候选表未给出的字段。若同目录含 `checkpoint_manifest.csv`，按任务、模式、种子核对 95 份权重摘要。
- `main_results.csv` 必须含 `queue,task,mode,seed,scenes,success_num,success_den,success_rate`。按各训练种子及 `all` 分列，完整时 108 行。场景数去重，成功率用 0 到 1 的比例，绝对误差不超过 0.0000005，计数精确相等。
- 配对结果独立输出供对照，自动比表范围为上述两张 CSV 和存在时的权重清单。先在场景内平均同训练种子的成功差，再按场景等权重采样 10,000 次，NumPy 种子 20261229，取 2.5% 和 97.5% 分位。严格子集依据冻结复位表，U1 对数为零，差和区间为空。目标提起后的条件计数仅供描述。

## 交接文件

| 文件 | 复核用处 |
|---|---|
| `audit.json` | 范围、计划及账本摘要、数量、候选表比对范围和文件摘要 |
| `episodes.csv`、`main.csv` | 独立逐场证据和逐种子汇总 |
| `internal_sample.csv`、`ready.csv` | 18 场抽样与已封新增场次的存证 |
| `weights.csv`、`excluded.csv` | 权重核验方式、回合数与未进分母的键 |
| `contrasts.csv` | NF−D、NF−V、NF−Full、Full−D 和原主比较 Full−DPX 的胜平负、百分点差与区间 |
| `nf_direct_keys.csv`、`nf_direct_lifts.csv` | T1、T2 同键提起和成功明细，双方、仅一方、均未提对的条件计数 |

`nf_direct_lifts.csv` 中的 `both_finish`、`only_NF_finish`、`only_D_finish`、`neither_finish` 限双方都提对的回合。`NF_finish_if_only` 和 `D_finish_if_only` 分别以仅 NF 或仅 D 提对为条件。
