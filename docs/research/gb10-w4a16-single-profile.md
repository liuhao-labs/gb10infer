# GB10 上 Qwen3.5-9B 单并发的 GPU 用量与解码瓶颈

2026-12-03。自研引擎 `8b64cfb`，模型 revision `c2022362`，固定四步 MTP。目标模型的 32 层 MLP、草稿投影和草稿词表前缀使用 W4A16，目标模型的 GDN、注意力投影和全词表输出头使用 BF16。日常回归题单的前 8 条 ShareGPT 请求逐条进入已预热的原生 HTTP 服务，贪心解码，每题固定输出 256 token。共 1,036 个输入 token、2,048 个输出 token，客户端墙钟 34.223 s，**59.84 输出 t/s**，逐题为 51.89–78.50 t/s。这个数包含 prefill、解码和 HTTP 返回。上次相同 HTTP 口径为 61.28 t/s，两次各一轮。[冻结题单](../../benchmarks/engine/workloads/sharegpt_1000.json) · [此前 HTTP 对照](gb10-tensorfold-sharegpt.md) · [本次逐题与硬件汇总](results/qwen35-w4a16-c1-profile-gb10.json)

## 生产服务的 GPU 读数

| 数据来源与窗口 | 指标 | 实测 |
| --- | --- | ---: |
| 8 题 HTTP，每 0.5 s 采样，去掉首尾各 1 s | `nvidia-smi` GPU 利用率 | 平均 94.25%，范围 87–95% |
| 同一批 65 个板级样本 | SM 时钟、功耗、温度 | 平均 2,481 MHz、41.9 W、68.0 °C |
| 流式重放第 1、2、7 题，稳态解码 | GR Active | 98.62% |
| 同一解码窗口 | SMs Active | 93.78% |
| 同一解码窗口 | SM Issue | 4.71% |
| 同一解码窗口 | Tensor Active | 3.66% |

Nsight Systems 以 1 kHz 读取 `gb20b` 计数器。每题从第一个可见文本块之后 100 ms 取至最后一个文本块之前 100 ms，合并 11,505 个样本。三条流式输出的正文哈希均与普通 HTTP 回放对应题目相同。在大部分采样周期，SM 上有活跃 warp，张量管线和指令发射的活跃度却很低。板级样本均未触发软、硬件温控降频标记。GB10 使用统一内存，`nvidia-smi` 的进程读数为自研服务 24,363 MiB（23.79 GiB）、驻留的 vLLM 57,323 MiB。它们反映进程占用量，读写速率另由算子实验估算。[Nsight Systems 指标定义](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics)

## 四步 MTP 的时间花在哪里

同一颗 GPU 上以相同引擎配置采 CUDA 节点时间线。每道题先生成至少 64 个 token，再记录连续 12 轮，8 题共 96 轮。每轮验证一个目标输入和四个草稿位置。以下 CUDA event 区间包括该阶段在流上的等待，四次草稿前向与四次选词分别合并。

| 每轮验证的阶段 | 平均时间 | 占每轮墙钟 |
| --- | ---: | ---: |
| 目标模型的 32 层主干 | 32.84 ms | 67.4% |
| 目标全词表 BF16 输出头 | 8.86 ms | 18.2% |
| 四次草稿前向 | 2.76 ms | 5.7% |
| 四次草稿选词 | 1.70 ms | 3.5% |
| 其余步骤与阶段间间隔 | 2.56 ms | 5.2% |
| **整轮** | **48.71 ms** | **100%** |

按 GPU kernel 的起止时间，BF16 CUTLASS GEMM 和 W4A16 Marlin 分别占稳态解码墙钟的 **57.24% 和 32.62%**，合计 **89.85%**（未舍入值相加）。时间线上有 kernel、拷贝或 memset 的区间合计 93.67%，空隙占 6.33%。主线程 CPU 时间达到 46.90 ms/轮，同步和拷贝 API 的墙钟里有 **98.99%** 与 GPU 工作重叠。只改写 CPU 调度语言能触及的空隙有限，6.33% 还包含设备侧和插桩的间隔。生产服务普通 HTTP 回放共 708 轮纯解码验证，接受 1,332 / 2,807 个被验证的草稿 token（47.45%），每轮交付 **2.88 个输出 token**。[按 NVTX 计算 GPU 活跃时间的方法](../../benchmarks/engine/analyze_cpu_trace.py) · [原始时间线、计数和采样脚本](results/qwen35-w4a16-c1-profile-gb10.tar.gz)

### 主干里的两组投影

按 Nsight 的 CUDA launch correlation ID 将 kernel 关联回 `target_forward`。96 轮均核对了每层的投影次序、内核名和网格尺寸，每轮恰好 64 次 BF16 投影、64 次 Marlin 投影。[主干调用顺序](../../src/gb10infer/model.py)

| 目标主干投影 | 每轮 kernel 时间 |
| --- | ---: |
| 24 层 Gated DeltaNet 的 BF16 输入 / 输出投影 | 10.78 / 3.97 ms |
| 8 层全注意力的 BF16 输入 / 输出投影 | 3.04 / 1.25 ms |
| 32 层 W4A16 MLP 的 gate/up / down 投影 | 8.13 / 4.02 ms |

GDN 与全注意力的 BF16 输入输出投影每轮合计 **19.04 ms**，占整轮 **39.1%**。按权重形状计算，这一组每轮涉及 4.173 GB 权重，除以对应 kernel 时间得到 219.2 GB/s 的逻辑权重读取率。相比之下，GDN 的递归 kernel `_delta` 占整轮墙钟 1.17%。若继续扩展 W4A16，优先做 24 层 GDN 的输入投影消融，可以直接检验最大的主干投影组。对照应同时核对固定前缀的目标 top-1、草稿接受率和相同 8 题的端到端 t/s。

### 单个全词表输出头的带宽证据

用真实 `lm_head.weight` 单测引擎的 `project`，输入 5 行、隐藏维 4,096、词表 248,320。矩阵本身为 2,034,237,440 字节，15 次不采硬件计数器的 CUDA event 中位数 **8.660 ms**，折合 **234.9 GB/s** 的逻辑权重读取率，约为 GB10 标称 273 GB/s 的 86%。Nsight Compute 单独采同一个 GEMM，耗时 8.755 ms，L2 读缺失为 63,630,677 个 32 字节 sector，即 **2.036 GB**，Tensor 管线活跃度 2.99%。一次投影的 L2 缺失流量接近整块权重大小，这个算子主要受读权重限制。整段解码的 DRAM 总流量缺少直接硬件读数。[GB10 官方带宽](https://www.nvidia.com/en-us/products/workstations/dgx-spark/) · [Nsight Compute 的 L2 sector 定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

## 实际 Codex 长请求

暂停客户端之前另采了 **37.52 s** 在线计数器。76 次快照中 75 次有一条自研服务连接，1 次没有连接，vLLM 请求与 token 计数全程不变。自研累计处理 **80,821 个 prefill token、171 个输出 token**。75 个半秒区间中，69 个只有 prefill 计数增长，合计 34.52 s。另有 4 个区间两种计数都有增长，2 个仅有输出。对只增长 prefill 的区间两端各去掉采集开销与 50 ms 余量，和另一条约 30 s 的硬件采样取交集后，19,314 个样本的 SMs Active 为 91.57%，Tensor Active 为 **34.07%**。这些 prefill 区间的板级功耗均值为 86.7 W，69 个端点中有 34 个报告软件温控降频。

本机 Codex 适配器每次渲染完整的消息历史，原生引擎为新请求重新分配状态。长会话在这段观测中大部分时间用于处理输入。若优化此场景，优先量化连续请求的公共前缀长度，并测试跨请求复用分页 KV 和对应边界的 GDN 递归、卷积状态对首 token 延迟的影响。现场只采了累计计数，尚无法从中推算缓存命中率。[适配器](../../integrations/codex/provider.py) · [引擎请求与调度](../../src/gb10infer/engine.py) · [状态缓存实现](../../src/gb10infer/cache.py)

## 采集边界与复算

普通 HTTP 计时和硬件采样都使用已运行的生产服务，最大上下文 262,144，实际仅一个请求在途。采 kernel 的独立进程保留相同上下文、8 个槽、256-token prefill 块和 CUDA Graph，物理 KV 池从生产的 21,845 页缩到 512 页（8,192 token），覆盖本次最长的 403 输入加 256 输出。两个扩展的 SM121 SASS 哈希相同。8 条插桩回放的输出长度和 token 哈希全都匹配各自的预热结果。Nsight 对 CUDA 13.3 驱动使用了 13.1 跟踪库，提示部分 CUDA/NVTX 事件可能缺失。已交叉核对 16 个题目阶段窗口、96 轮目标验证及 12,288 个主干投影 kernel。速度取自单独的无插桩 HTTP 运行。

现场回放的 69.68 s 隔离窗口中，两个模型服务持续运行，原生计数与测量请求逐项相符，vLLM 指标无变化。控制脚本向本次客户端发送了 SIGCONT。交互式 Bash 在收到作业暂停通知时取回了终端前台，原终端可用 `fg %1` 返回该会话。原始包保留生产服务两个窗口的逐请求结果、在线数值采样、打点脚本、CUDA 节点与输出头的 Nsight 报告。可在仓库根目录仅用 CPU 复算摘要。

```bash
repo_dir=$(pwd)
sample_dir=$(mktemp -d)
tar -xzf "$repo_dir/docs/research/results/qwen35-w4a16-c1-profile-gb10.tar.gz" -C "$sample_dir"
(
  cd "$sample_dir" || exit 1
  python3 -B summarize.py
  cmp summary.json "$repo_dir/docs/research/results/qwen35-w4a16-c1-profile-gb10.json"
)
```

如需核验逐个投影的归属，在同一解包目录使用采集版本的 Nsight Systems 导出 `short-decode.nsys-rep`，运行 `projection_groups.py`。完整硬件采样可从包内 `short-hw-counters.csv.gz`、`live-gpu-counters.csv.gz` 按 UTC 纳秒重新选窗，输出头可用 Nsight Compute 打开 `head5.ncu-rep`。[机器可读汇总](results/qwen35-w4a16-c1-profile-gb10.json) · [原始包](results/qwen35-w4a16-c1-profile-gb10.tar.gz)
