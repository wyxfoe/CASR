# Isaac Sim 5.1 的进程级 Vulkan 兼容层

面向 NVIDIA Linux 595.112.07、GeForce RTX 5090（10de:2b85）、Kit 107.3.3 的本地兼容措施。仅在控制器已持有独占租约的目标 Kit 子进程使用。原生 Vulkan ICD、Isaac Sim、Isaac Lab 与 PhysX 继续使用现有版本。没有系统安装步骤。此组合未经 NVIDIA 认证。

## 离线构建

准备 [Khronos Vulkan-Headers v1.4.341 官方源归档](https://codeload.github.com/KhronosGroup/Vulkan-Headers/tar.gz/refs/tags/v1.4.341)，设 `HEADERS_TGZ` 指向该文件，`KIT51_RELEASE` 指向不存在的私有输出目录。脚本核对归档的 SHA-256，所需工具为 Bash、GNU tar、GNU coreutils、支持 C++17 的 g++ 和已有的 libcrypto.so.3。构建时先运行 CPU 测试，临时头文件退出时回收。

```bash
bash scripts/casr_st/rollout/kit51/build.sh "$HEADERS_TGZ" "$KIT51_RELEASE"
(cd "$KIT51_RELEASE" && sha256sum -c files.sha256)
```

保留生成目录中的 `kit51.so`、`env.sh`、`files.sha256` 和 `data/vulkan/implicit_layer.d/casr_kit51.json`。清单使用相对路径。绑定部署包时，控制器应另存发行哈希，避免同时信任被替换的文件和清单。

## 接入

由主控提供真实的单卡租约、三把非阻塞锁、其他 GPU 进程检查、私有缓存及原始 SDK 环境。启动器须已导出 `CASR_GPU_UUID` 和相同的 `CUDA_VISIBLE_DEVICES`，`VK_ICD_FILENAMES` 指向系统现有的 `nvidia_icd.json`。在同一 Bash 子进程中完成 SDK 环境设置后、启动 Python 前执行以下一行。

```bash
source "$KIT51_RELEASE/env.sh" || exit 1
```

环境脚本核对物理卡 0、UUID 掩码、ICD 路径与发行文件哈希。Vulkan 层再把实际 Vulkan 设备 UUID 和租约逐字节比较。它不管理锁或启动任务。同一进程只能启用一份兼容层。关闭方式是让该子进程退出，下次启动不载入该环境脚本。

冷启动日志应有 `KIT51_VK native=10de:2b85`，以及 `KIT51_VK SPIRV`、`bytes=8096->8100 access=Volatile count=1 VkResult=0`。还应核实原生 NVIDIA GPU、实际渲染模式、非静态双摄 RGB、插件和退出码。仅出现启动标志不能证明已出图。Lab 的 headless.rendering 体验默认关闭 Replicator Orchestrator，独立自检可在 Kit 同步更新后直接读取挂载的 RGB annotator。

## 改动和限制

* 仅当原生 maxMemoryAllocationSize 为 UINT64_MAX 时，把 Maintenance3 与 Vulkan 1.1 的同一查询字段限制为 0xffe00000（4 GiB 减 2 MiB）。解决 SceneDB 初始化时的异常上限。保留原生堆大小、其他属性和分配接口。依赖超大单块分配的场景需另行核实。
* 驱动编译单个计算模块时会触发 SIGILL。仅当长度及完整 SHA-256 命中时，在该模块字偏移 882 的一条 OpLoad 后增加 Volatile 访存限定，更新该指令长度，核对输出哈希后交给对应驱动。其余模块原样转发。输入 SHA-256 为 `3ecda9622fdc16862c7bec673bc14d716a925a313d7fdf4707080860c9e16c2c`，输出为 `7974f4c715866ba43f80644008dafbcb33f1822e40839e99b66d8c1556b455af`。两者均通过 Vulkan 1.3 的 SPIR-V 校验。移除新增限定并恢复长度后，字节与输入完全一致。仓库不含 shader 数据。
* 该限定影响编译器的访存优化。没有替换其他着色器、算术、材质、相机、光照或物理参数。轻量自检仅证明原生渲染可用，跨驱动逐像素一致性与正式任务等价性仍需独立评估。

上限异常可对照 [Isaac Sim 问题 568](https://github.com/isaac-sim/IsaacSim/issues/568) 及 [Vulkan Maintenance3 定义](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceMaintenance3Properties.html)。访存限定遵循 [SPIR-V 规范](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html)。具体触发指令由本机独立自检定位。
