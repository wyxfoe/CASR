# Table 3 测试与放行记录

公共代码与专项测试集成版本为 `382f848684e64a2f4e81ea9e09541e5896f2d8b0`。CPU 测试环境为 Python 3.10.22、pytest 9.1.1、PyTorch 2.7.0+cu128。使用项目 scripts、仓库根、PyAV 和既有 latent-A2A 依赖，CUDA 不可见。

| 检查 | 结果 | 私有 control/logs 文件 |
|---|---|---|
| 开训前默认前向 | 7/7 | fw02.log |
| 开训前全库 | 1,219 通过，10 跳过，15 项子测试通过 | full04.log |
| 首轮闭环放行专项 | 134 通过，1 跳过 | pilot_ready.log |
| 集成后默认前向 | 7/7 | integrated_01.log |
| 集成后专项 | 148 通过，1 跳过 | integrated_01.log |
| 集成后全库 | 1,273 通过，11 跳过，15 项子测试通过 | integrated_01.log |
| 加载项目私有 TeX Live 后的排版与统计模块 | 6 通过，包括前次跳过的单栏排版检查 | physical_tex01.log |
| 加载私有排版依赖后重新检查整个 Table 3 专项 | 149 通过，0 跳过 | integrated_tex02.log |

各次运行有重叠，不相加。默认全库的 11 项跳过包括需要 pdflatex 的一项和依赖原私有归档的十项。排版检查另以带 booktabs 的 pdfTeX 完成。历史 Hybrid 的五项和旧 UniVTAC S3 的五项不能按当前版本验收通过计数。实际表格发布另以 234、240、252 pt 三种单栏宽度检查。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python scripts/check_forward.py
python -m pytest -q tests/table3_*/ -rs
pytest -q tests/ -rs
python -m pytest -q tests/table3_audit/test_statistics.py -rs
```

## 失败与修正

1. 首次全库有五个失败。新增模式让旧三参数工厂调用收到多余关键字。提交 `a360f86` 恢复默认调用签名。另四项涉及旧 S3 私有证据与工作树内依赖路径，补齐依赖后复查仍因历史文件哈希固定而不能使用当前工厂源码核验。保留 `full01.log`、`full03.log` 与原校验，见 [Adaptive 测试说明](../adaptive_20261229_013742/TESTS.md)。本次统计没有用到这些旧 S3 数据。
2. 第二次收集发现和先前 NF 批次的同名测试模块冲突。仅为新增套件隔离命名空间，未改旧用例。记录在 `full02.log`。
3. 主控和独立审计分别校验了初态的四元数符号、提起持续时间、无效超时、双指输入、动作前缀、按场景的噪声、交互方向及整组抽样。中间量与梯度检查在测试副本上完成。正式训练保持初始参数不变。新四组的 12 份重载端点均经 t=0、4、52 真实帧和混合有效历史检查，单例最大差为七轴 0.930 mrad、夹爪 0.001771，混合批最大差为七轴 1.022 mrad、夹爪 0.001994，低于部署门限 5 mrad 和 0.05。
4. 本地归档进程 `collect_ty01b` 在顺序号 16 完成后退出，退出码 143，未写出 Python 异常。核实前 17 项签收和两份镜像后，原锁已释放，从顺序号 17 起以 `collect_ty01c` 续传。仿真与推理进程未重启，未重新签发前 17 项。归档进程的退出不记作策略终局。

## 终局与独立对照

- 签发器、渲染器、推理服务和续传程序全部正常退出。原生记录复核 18 个模型、360 份任务终局、36,770 次规划。每个新增终局均为首次签发。新回合 100,788 帧，全部 360 个视频共 147,194 帧。归档复读独立核验新增 240 个包，每个包 16 个成员。
- 主控从原始控制、力和姿态记录重建，第二条实现独立读取视频、评分和轨迹。24 行总体与逐种子统计、80 行直接配对与交互结果一致，包括区间、分母和场景抽样哈希。严格子集与完整配对相同。私有日志见 `control/logs/primary_360.log`、`master_verify_360.log` 和 `D/verify240.log`。
- 最终英文表在 234、240 和 252 pt 下均无列宽溢出和缺字。所有数值取自未四舍五入的逐场结果，百分比保留一位小数。
