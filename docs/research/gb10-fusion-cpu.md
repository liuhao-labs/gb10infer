# GB10 上的跨步融合、MTP 词表与主机时间

在一颗 GB10 上运行独立引擎的 Qwen3.5-9B BF16 文本模型。权重 revision 为 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。以下吞吐均为生成 token/s，8 路取合计。计时从提交预分词请求到收完输出并同步设备。模型加载、编译和预热在计时窗口外。旧引擎指本轮改动前的 gb10infer，本轮复测原生 vLLM，并沿用上一轮冻结请求与软件环境。[权重配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json) · [上一轮基线](gb10-native-engine.md)

## 融合位置与数值边界

**Gated DeltaNet 的跨轮状态更新。** 24 个 GDN 层合计每槽保存 48 MiB FP32 递归矩阵。旧验证器在 CPU 决定接受长度后，用独立 kernel 读写这批矩阵，后续前向又要读一遍。启用 `--defer-gdn` 后，调度器只记下各槽已接受的长度。下一次这个槽被目标模型调度时，卷积 kernel 回放已接受的卷积窗口，递归 kernel 在寄存器里回放对应的衰减、K 和 delta，然后直接计算新的 token。每槽两套轨迹交替读写，防止其他 CTA 还在读旧轨迹时被覆盖。MTP 自己的 KV 前向可以在中间运行。取消、完成和槽复用都允许丢弃待提交状态。深度 2 每槽新增约 3.38 MiB 轨迹。[内核](../../src/gb10infer/ops.py) · [页池与槽元数据](../../src/gb10infer/cache.py) · [状态差分测试](../../tests/test_hybrid.py)

**MTP 草稿的输出投影。** 单次完整 LM head 拥有 248,320 × 4,096 个 BF16 权重，约 2.03 GB。打开 `--draft-vocab-prefix 32768` 后，每个草稿都对前 32,768 行做常规 GEMM。对余下词表，目标模型最近一个实际发出 token 的全词表 logits 每 256 个词选一个代表，各请求得到 842 个尾部候选。Triton 将按 token ID 取权重行与 4,096 维 FP32 点积融合，不落地 gathered 权重矩阵。按 BF16 分数在连续前缀与动态尾部之间选草稿，同分取较小 token ID。一个验证步的候选可供后续多步 MTP 复用，请求退出时同步缩减对应的候选行。每一步真正发给用户的 token 仍由完整目标 LM head 校验或选出。词表裁剪会改变提议、接受率及后续 batch 形状，BF16 的跨形状舍入需要实际逐 token 核验。[MTP 调度](../../src/gb10infer/engine.py) · [模型与投影](../../src/gb10infer/model.py) · [融合打分](../../src/gb10infer/ops.py)

社区已有动态草稿词表的 SpecVocab 研究，TensorRT Edge-LLM 也提供缩减词表的工作流。这里直接复用现有 Qwen MTP 权重和目标 logits，前缀长度 32,768 是本次实验选值，未训练额外模型。调度及短 decode Graph 的参照为 nano-vLLM，GDN 递归可对照 FLA 的融合实现。[SpecVocab](https://aclanthology.org/2026.findings-acl.2000/) · [NVIDIA 词表缩减](https://nvidia.github.io/TensorRT-Edge-LLM/0.11.1/user_guide/features/reduce-vocab.html) · [nano-vLLM model runner](https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py) · [FLA gated delta rule](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/fused_recurrent.py)

## 冻结请求吞吐

同一模型、MTP 深度 2、贪心、CUDA Graph、最大上下文 1,024、8 个槽、预算 512、chunk 256。每请求生成 32 token。每格预热后在独立配置进程内连续运行 5 轮，取墙钟中位数。全部轮次的输出逐 token 等于此前冻结的 gb10infer 输出。测试时原有 vLLM 服务驻留，GPU 频率未锁，测试进程依次运行。[计时与 token 校验](../../benchmarks/engine/bench_cpu.py)

| 负载 | 旧引擎 | 只融合 GDN 提交 | GDN + 草稿缩词表 | 两项相对旧引擎 |
| --- | ---: | ---: | ---: | ---: |
| 混合提示，1 路 | 19.47 | 19.41 | 21.68 | +11.35% |
| 混合提示，8 路 | 140.79 | 141.89 | 156.33 | +11.04% |
| 数字续写，1 路 | 29.43 | 29.34 | 34.21 | +16.22% |
| 数字续写，8 路 | 186.67 | 188.78 | 215.85 | +15.63% |

GDN 单项的效果随并发变化，8 路两组分别提高约 0.8% 和 1.1%，单路略低。数字续写两种草稿的接受率均为 100%。混合 8 路的草稿接受率从 725/990（73.2%）降为 685/1,060（64.6%），五轮总目标步数也从 90 增至 95。每次草稿投影的节省仍覆盖了额外验证成本。[逐轮数据与计数](results/qwen35-fusion-cpu-gb10.json)

**单独测草稿词表。** 关闭延迟 GDN 提交，在同一进程共享模型权重和短步 Graph，分别使用完整和缩减的草稿头。每组先预热两种模式，再交替先后次序跑 6 对，每次检验与该配置的预热输出完全一致。下表的最后一行使用另选的 8 条提示，包含日语、法语、中文成语、物理、分数、SQL 和 Rust，每条输出 64 token。[成对基准与提示原文](../../benchmarks/engine/bench_draft_vocab.py)

| 负载 | 完整草稿 tok/s | 缩词表草稿 tok/s | 变化 | 两种模式输出一致的请求 |
| --- | ---: | ---: | ---: | ---: |
| 混合 1 路 | 19.45 | 21.72 | +11.66% | 1/1 |
| 混合 8 路 | 139.84 | 153.72 | +9.93% | 8/8 |
| 数字 1 路 | 29.36 | 34.11 | +16.18% | 1/1 |
| 数字 8 路 | 185.70 | 211.37 | +13.82% | 8/8 |
| 新提示 8 路 | 150.65 | 159.93 | +6.16% | 7/8，511/512 个位置一致 |

新提示中的成语对话直到第 64 个 token 才出现分歧，完整草稿路径生成 ID 101650，缩词表路径生成 96825。这组草稿接受率从 281/432（65.0%）降至 261/471（55.4%）。缩词表在 CLI 和 Python API 中均为显式选项。[全部输入、逐轮计数和输出 ID](results/qwen35-fusion-cpu-gb10.json)

对第 64 个 token 的单独重放复现了两种输出。两条路径前 63 个 token 相同，完整草稿路径的目标 head 当时有 1 行，ID 101650 与 96825 的 BF16 logits 分别为 18.375 和 18.250。缩词表路径的目标 head 当时有 3 行，两个 ID 在**完整目标词表**上均为 18.375，贪心规则选择较小的 96825。把各自的同一行 hidden 单独送入目标投影，两个分数各自保持原值。进入 head 前，两条路径的 4,096 维目标 hidden 已有 3,515 个 BF16 元素不同，最大绝对差 0.1875。关闭 MTP 的自由生成在此之前已走到不同前缀，这个位置的 logits 不能当成同一前缀的裁判。[生成行、并列 ID 和逐项分数](results/qwen35-fusion-cpu-gb10.json)

**输出头微基准。** 读取官方 LM head，用固定随机 BF16 hidden 和全词表目标分数，分别捕获“两次完整草稿投影及 argmax”和“一次候选选择 + 两次缩减投影及 top-1”两张图。后者包括尾部权重读取、点积与最终 token 选择。交替测 10 轮，每轮 CUDA event 计时 6 次 replay。1 路由 17.47 ms 降至 2.40 ms，8 路由 17.60 ms 降至 2.83 ms。这段时间只覆盖两次草稿输出头。上面的整引擎表还计入主干、MTP 层、目标全词表投影、内存管理和调度。[算子基准](../../benchmarks/kernels/bench_draft_head.py)

## 最终版本与原生 vLLM 复测

通过标准 `bench_native.py` 再分别启动两个独立进程，复测本轮最终源码与未打算子补丁的 vLLM V1 `0.24.0+092c4842.nv26.7.59534043`。镜像为 NVIDIA 26.07 的本地 xgrammar 更新版。原生 vLLM 使用完整 MTP 草稿头，gb10infer 使用两项新优化，均为 Graph、MTP-2。与冻结的自研旧版执行 RSI 检查时，要求每请求 token ID 完全相等、5 轮可重复且吞吐至少提高 5%，四项全部通过。该门槛使用最初冻结的旧版测量，上面的单项消融表使用本轮复测的旧版。[标准基准](../../benchmarks/engine/bench_native.py) · [RSI 比较器](../../benchmarks/engine/compare_runs.py) · [实测与首个差分](results/qwen35-fusion-cpu-gb10.json)

| 负载 | 冻结自研旧版 tok/s | 本轮自研 tok/s | 本轮 vLLM tok/s | 自研相对冻结旧版 | 自研与 vLLM 的输出 |
| --- | ---: | ---: | ---: | ---: | --- |
| 混合 1 路 | 19.47 | 21.80 | 17.98 | +11.94% | 第 1 条请求在第 23 个 token 分歧 |
| 混合 8 路 | 140.31 | 156.95 | 135.11 | +11.86% | 7/8 条一致，第 1 条在第 23 个 token 分歧 |
| 数字 1 路 | 29.50 | 34.30 | 26.63 | +16.26% | 全部一致，相对 vLLM 提高 28.80% |
| 数字 8 路 | 185.76 | 216.59 | 175.94 | +16.60% | 全部一致，相对 vLLM 提高 23.11% |

GB10 上的 10 项测试通过。新增覆盖包括两槽交错验证、部分提交、跳过某槽、取消后复用、词表尾段截断与同分处理、不同停止条件，以及 MTP 深度 1–4 与目标单步解码的数字续写对照。自研新旧版本使用相同的原有 CUDA/PTX 归一化扩展。本轮新增的 GPU kernel 使用 Triton。通过 CLI 同时开启两项融合及读回休眠，真实权重对算术提示返回了 `3`。[状态与算子测试](../../tests/test_hybrid.py) · [真实权重与 HTTP 集成测试](../../tests/test_engine.py)

## CPU 时间与 GPU 空档

未插桩基准对同一次生成分别读取墙钟、当前线程 CPU 时钟和进程 CPU 时钟。另起进程用 Nsight Systems 2025.3.2，预热相同形状后采一次完整生成，在 NVTX 请求区间内裁剪本进程的 kernel、memcpy 和 memset，并取 GPU 活动的时间并集。CUDA Graph 展开到 node。表中 CPU 和 GPU 来自两趟测量。调度线程为 `Engine.generate` 调用线程，进程时间还包含工作线程。GPU 活动率描述时间覆盖，不测 SM 占用率。[计时程序](../../benchmarks/engine/bench_cpu.py) · [区间并集与交集](../../benchmarks/engine/analyze_cpu_trace.py) · [Nsight Systems 数据口径](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)

| 旧引擎，Graph + MTP-2 | 墙钟 ms | 线程 CPU ms | 进程 CPU ms | Trace GPU 活动 | Trace GPU 空档 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 混合 1 路 | 1,643.2 | 1,642.8 | 1,644.3 | 99.33% | 11.13 |
| 混合 8 路 | 1,818.3 | 1,817.8 | 1,819.6 | 99.32% | 12.45 |
| 数字 1 路 | 1,087.2 | 1,086.9 | 1,088.0 | 99.37% | 6.90 |
| 数字 8 路 | 1,371.4 | 1,371.2 | 1,372.4 | 99.31% | 9.42 |

8 路混合 trace 的 1,821.4 ms 中，调度线程有 1,780.8 ms 处于 CUDA 同步或 memcpy API 内，其中 1,774.2 ms 与 GPU 实际活动重叠。18 次 `_schedule` 合计约 0.095 ms，51 次批元数据构造合计 4.03 ms。NVTX 层级互相嵌套，例如 `tolist` 和 LM head 均在推进或草稿阶段内。假定提交相同 GPU 工作、GPU 活动持续时间固定，即使消除这些 Graph 负载的全部空档，墙钟吞吐的理想提升空间也只有约 0.64%–0.69%。实际可归因于换语言的份额还要扣掉 GPU 节点间隙等因素。混合 8 路五轮逐次计算墙钟减线程 CPU，其中位数为 0.51 ms。[Trace 分解与 API 次数](results/qwen35-fusion-cpu-gb10.json)

启用两项融合后，四组 GPU 活动覆盖 **99.14%–99.22%**。混合 8 路中，GPU 空档为 13.87 / 1,630.84 ms，19 次调度共 0.107 ms。相同 GPU 工作下，即使消除全部空档，这条 trace 的吞吐上限也只提高 0.86%。原 trace 的 16 次独立 `_commit_delta` 和 16 次 `_commit_conv` 已在新 trace 中消失，接受前缀的计算已计入后续 GDN kernel。[原 Graph 采样](results/traces/qwen35-parent-graph.nsys-rep) · [新 Graph 采样](results/traces/qwen35-fused-graph.nsys-rep)

关闭 Graph 后另采一轮节点时间线，四组 GPU 活动覆盖 99.31%–99.46%。混合 8 路的 Python `forward` 包含的主机调用从 34.3 ms 增至 80.2 ms，大部分提交与先前排队的 GPU 计算重叠。这个测试针对离线预分词生成。HTTP/SSE、分词、并发超过 8 的请求处理和长 prompt 的主机占比需在相应负载上计时。[两组 trace 的原始区间统计](results/qwen35-fusion-cpu-gb10.json)

## 更换主机语言与等待策略

从一次真实目标验证前向捕获相同的 CUDA Graph，每请求验证 3 个位置。Python 循环调用 `graph.replay()`，C++ 循环对同一个 `cudaGraphExec_t` 和 stream 调用 `cudaGraphLaunch`。每轮连续提交 6 次后同步，交替先后顺序，共 7 轮。每轮核对 hidden 逐元素相等。CPU 提交时间在同步前截断，墙钟计入最后一次同步。该控制实验只替换图提交循环。[C++ 与 Python 对照源码](../../benchmarks/engine/bench_graph_replay.py)

| 请求数 | Python 提交 CPU µs/次 | C++ 提交 CPU µs/次 | Python 完成 ms/次 | C++ 完成 ms/次 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.61 | 2.07 | 61.298 | 61.400 |
| 8 | 207.90 | 205.18 | 68.078 | 68.063 |

CPU 核心占用可以直接从 Python 改善。对旧代码在首次初始化 CUDA 前设置 `CU_CTX_SCHED_BLOCKING_SYNC`，混合 8 路的线程 CPU 从 1,817.8 ms 降至 140.6 ms，吞吐从 140.79 降至 126.21。独立引擎另外实现了 `--sleep-on-readback`，用 pinned 内存异步上传元数据，将目标与草稿 token ID 异步拷回可复用的 host 缓冲区，并在对应 CUDA event 上阻塞。其余 CUDA API 保持原等待策略。下表比较完全相同的 GDN + 草稿缩词表配置，每例在两种模式均逐 token 通过冻结输出。[缓存上传](../../src/gb10infer/cache.py) · [token 读回](../../src/gb10infer/engine.py) · [CUDA 事件语义](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html)

| 负载 | 普通等待线程 CPU ms | 读回休眠线程 CPU ms | 普通等待 tok/s | 读回休眠 tok/s |
| --- | ---: | ---: | ---: | ---: |
| 混合 1 路 | 1,475.3 | 52.1 | 21.68 | 20.74 |
| 混合 8 路 | 1,637.2 | 72.0 | 156.33 | 151.08 |
| 数字 1 路 | 935.2 | 29.2 | 34.21 | 33.02 |
| 数字 8 路 | 1,185.7 | 43.4 | 215.85 | 211.35 |

8 路混合的一次休眠模式生成共 1,694.4 ms，进程 CPU 合计 82.2 ms。逐轮计算主线程离开 CPU 的时间，其中位数为 1,623.6 ms。就本次短请求，调整等待策略比移植调度器更直接地节约 CPU。C++ 对照只覆盖同一张图的提交。Go 和 Rust 整引擎的速度尚未实测。

## 复现

从 README 的 GPU 容器命令沿用模型、扩展和挂载，使用同一冻结数据。CPU 基准的 `--trace` 单独跑一轮，`--eager` 切换短步执行模式。下面的命令在兼容的容器内运行，`nsys` 可从宿主挂载。输出目录需可写。[构建与镜像说明](../../README.md)

~~~bash
common=(--model "$SNAP" --extension "$EXT")
python benchmarks/engine/bench_cpu.py "${common[@]}" --output /work/base.json
python benchmarks/engine/bench_cpu.py "${common[@]}" --defer-gdn --draft-vocab-prefix 32768 --output /work/fused.json
python benchmarks/engine/bench_cpu.py "${common[@]}" --defer-gdn --draft-vocab-prefix 32768 --sleep-on-readback --output /work/sleep.json
python benchmarks/engine/bench_cpu.py "${common[@]}" --blocking-sync --output /work/block.json
python benchmarks/engine/bench_draft_vocab.py "${common[@]}" --output /work/paired.json
python benchmarks/engine/bench_draft_vocab.py "${common[@]}" --explain /work/paired.json --output /work/divergence.json
python benchmarks/kernels/bench_draft_head.py --model "$SNAP" --output /work/head.json
python benchmarks/engine/bench_graph_replay.py "${common[@]}" --output /work/replay.json
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o /work/graph \
  python benchmarks/engine/bench_cpu.py "${common[@]}" --trace --output /work/phases.json
nsys export --type sqlite --output /work/graph.sqlite /work/graph.nsys-rep
python benchmarks/engine/analyze_cpu_trace.py /work/graph.sqlite --output /work/timeline.json
~~~
