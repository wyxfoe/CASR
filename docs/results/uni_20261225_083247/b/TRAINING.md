# Vision FM 的两种本体输入与权重核验

两次训练均正常结束。S2 保留机械臂历史，S3 只保留当前状态。两者都保留当前首指位置，推理直接标准化。S2 在两条验证轨迹上的关节与首指误差较小。这个结果只反映离线预测，完整放置与执行连续性须分别查看开发闭环。

## 样本与模型

- 原始数据来自 UniVTAC Isaac 5.1 的 `clean51/grasp_classify`。只读 `unidev01` 的旧特征缓存，清单 SHA-256 为 `9673cbbbafabc269c9bbc09970ce4e2b022d7e5b54ee551c13653206f07c99fc`。旧缓存的源码指纹与当前依赖逐项一致。按原划分逐个核对 16 条训练、2 条验证 HDF5 和 19 份缓存文件。515 个训练窗和 65 个验证窗的原始条件、未来实测目标均与缓存逐元素相同。
- 当前帧为七关节及首指单侧位置除以 0.04 m。原始条件依次拼接当前状态和相对 1、4、8 帧前的差，历史不足时重复首帧。S2 先删零基列 15、23、31，S3 先取 0–7。用训练集以 float64 拟合总体均值及标准差，分母下限 1e−5，存为 float32。两份权重的 `cm/cs` 与原版保留列逐元素一致，`ym/ys` 与原版完全一致。[逐列统计](data/normalization.csv)
- 原模型工厂 `build_readout("vision", dim, device)` 构造四层 FM-DiT。沿用第一层条件块后的视频读出，Vision 关闭触觉到动作的路径。仍保留双指 32 帧预处理与 64 个视频 token。策略只改 `net.cond_embed` 的输入宽度，每删一列减少 512 个权重。S1 与 S0 复用同一旧权重，未再训练或新增离线抽样。
- 只使用 seed 0，终步 8,000，batch 128。保留 BF16 自动混合精度、融合 AdamW、峰值学习率 0.0002、预热 250 步、余弦衰减至峰值的 5%、权重衰减 0.01、梯度范数上限 1。窗口、噪声和流时间生成器各自播种 1000、2000、3000。三次训练的 1,024,000 个抽样索引顺序 SHA-256 均为 `9bea9bed4bcd1526bf3c736377a5d40ebf546b751edf6ca5285201d0ec781acf`。
- S2、S3 各 102 个初始参数张量哈希均与本机同工厂同种子重建结果一致。宽度变化影响随机数消耗，三种宽度两两比较均有 41 个张量不同，含条件投影、其他线性层和 CASR 的部分参数。S0 的初始化为本机重建，历史运行没有初始参数清单。[逐张量对照](data/initialization.csv)

## 终步验证

| 权重 | 参数 | 训练记录秒 | 首步臂 | 前八步臂 | 整块臂 | 前八步首指 | 整块首指 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 原版 | 23,149,577 | 127.28 | 7.673 | 8.219 | 8.904 | 11.005 | 10.931 |
| S2 | 23,148,041 | 113.09 | 7.188 | 7.591 | 8.179 | 7.474 | 7.626 |
| S3 | 23,137,289 | 104.89 | 7.527 | 8.460 | 9.468 | 12.466 | 12.442 |

[可复算数据](data/offline.csv)中关节单位为 mrad，首指为 µm。65 个验证窗，每窗 4 个固定高斯起点，先平均平方误差再开根号。训练记录秒取自各自的 `completed.json`，从参数初始化起算，包含终步验证与导出，未含缓存预检和传输。旧训练与本轮环境负载可能不同。

首条验证轨迹 83 的 t=0、8、16 已逐一核验左填充、头部和腕部图像、双指顺序、状态、下一帧标签、流噪声和选列后的输入。首指目标还原到米后最大标签误差 0.000466 µm。两份新权重的 65 窗归一化输入和 4 组噪声与训练导出逐值一致。独立 CPU 回放使用原缓存编码特征、对应终步权重、起点 0，10 个中点区间实测每窗 20 次网络调用，执行前缀为索引 0–7。三种权重共 9 窗均通过原容差 `rtol=.01, atol=.005`，比较反标准化的七关节及首指比例。按 S0、S2、S3 顺序，整块最大绝对偏差为手臂 0.116、0.177、0.110 mrad，首指 0.209、0.224、0.240 µm。[逐窗结果](data/validation_replay.csv)与模型机在线原图编码检查分开记录。

## 模型机在线验证

主控在两项评估前分别用原图、原触觉和同一验证场景 83 的 t=0、8、16 核对终步导出。[6 份逐窗记录](data/online_validation.csv)各有 20 次网络调用。S2 的七关节最大偏差 0.283 mrad、首指最大偏差 0.256 µm，S3 为 0.169 mrad、0.359 µm。均通过原入口的数值容差。两组的 query 与 direct 输出改变量均为 0，符合 Vision 路径。

本轮评估部署修订为 `8fe2f8d8359d016cd6be61db0428f32fd19ba21c`，归档 SHA-256 为 `9664c1bf4a8469f296e8fba851475d5f6cb26ecb953f637f7e7d562f6f59fc5f`。主控使用 A 的校验脚本，S2 回执的校验修订为 `8523471583062d60f652e2663894f5526eb9ebb8`，S3 为 `0985a23fe77e0bbaa9781fc3110131a3002175cf`。实际运行版本、校验版本与分析提交分别记录。每个任务均为 attempt 01，模型服务和仿真器的退出码均为 0。

| 配置 | 模型 PID | 仿真 PID | 指令数 | 请求数 | 网络调用 | 逐回合 elapsed_s 之和 |
|---|---:|---:|---:|---:|---:|---:|
| S2 | 3756357 | 3700566 | 865 | 110 | 2,200 | 298.59 s |
| S3 | 3757157 | 3711555 | 964 | 122 | 2,440 | 253.55 s |

B 在本地逐包核验权重、配置、场景、t 和文件哈希，按实测关节重建 9 帧历史、物理量和原始 32 维条件，复核选列、训练统计量、标准化输入、预测物理目标及八步前缀。232 个请求全部通过，输入改写数为零。重算官方成功事件、两种恢复起点、绿垫位姿、相对末端漂移、时延及逐回合指标，逐条比对 A 的回执。每回合保留一个预抓持后初态，S2、S3 分别有 870、969 个状态。所有重规划边界的 `sent−new` 为 0，逐条控制器接收、仿真缓存和采用目标与预测前缀一致。双指均取第八维目标。

## 回执及复核

B 接口提交 `827ecdbde13f19e803fd369f50c5860733199a30`，两次实际训练集成修订 `eeff3582de02394719c878aa3460431dfb739905`。主控在两张 H200 上各启动一次，均为 attempt 01。退出码均为 0，逐个比对 stdout 与每 500 步进度、7 份产物哈希、配置和严格权重加载、四组验证预测以及两份 JSON 指标。独立复核通过后各申请 8800–8804 五条开发回合。

| 作业 | PID | policy.pt SHA-256 |
|---|---:|---|
| train_b_s2 | 3754119 | `879dfa38f007298b2a225315e0c2b032270fdb3ac7029a8b891cc81993639036` |
| train_b_s3 | 3754164 | `51e4f60d40f0317d18b12b5e289c6a5e363b892f255c63e7eec1744d70142ea7` |

本地批次在 `/home/sia/Workspace/IROS2027/tacloop/runs/uni_20261225_083247`。`b/request.json` 保留两条训练命令及原始预检。每个 `b/{s2,s3}/` 中的 `eval_request.json` 指向 B 的独立回执，`train_verified.json` 为主控复核。训练入口由主控执行，以下只做离线复算。先在实际代码快照根设置环境，需预先具备只读的原缓存、训练及验证数据、V-JEPA 和 AE 权重。

```bash
set -eu
repo=/home/sia/Workspace/IROS2027/tacloop
batch="$repo/runs/uni_20261225_083247"
b="$batch/b"
py=/home/sia/miniforge3/envs/lfpilot/bin/python
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=2
export TMPDIR="$b" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$repo/runs/fm_boundary_20261225/checks_av/deps:$PWD"
work=$(mktemp -d "$b/recheck.XXXXXXXX")
export MPLCONFIGDIR="$work/mpl"
for s in s2 s3; do
    meta="$batch/orchestrator/jobs/train_b_$s/01/train/meta"
    "$py" scripts/uni_state_verify.py --root "$b/unidev01" --schema "${s^^}" \
        --tok "$repo/runs/tactile_ae_v3.pt" --folder "$b/$s/train" \
        --log "$meta/train.log" --exit-code "$meta/exit_code" \
        --revision eeff3582de02394719c878aa3460431dfb739905 > "$work/$s.json"
done
"$py" scripts/uni_state_validation.py --root "$b/unidev01" --batch "$b" --out "$work/validation"
"$py" -m pytest -q -p no:cacheprovider tests/test_uni_state_*.py tests/test_campaign_shared.py tests/test_fm_boundary.py
"$py" scripts/check_forward.py
```

`b/unidev01` 通过只读使用的符号链接组合原 `univtac_20261223/data` 与 `univtac_20261223/unidev01/{cache,policy,logs}`。训练机器的 `unidev01` 已直接包含这四项目录。严格加载要求保留打包时的 `campaign_shared.py`、`uni_state_load.py`、`uni_state_train.py` 和原依赖指纹。
