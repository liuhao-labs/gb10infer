# 用 Nsight 定位 GB10 上的 Qwen3.5-9B 投影瓶颈

测试沿用单 GB10、官方 Qwen3.5-9B BF16 checkpoint（`c202236235762e1c871ad0ccb60c8ee5ba337b9a`）、上一轮的独立引擎与相同冻结请求。比较基线已开启 CUDA Graph、MTP-2、延迟 GDN 提交和 32,768 词的草稿前缀。本文中的 FP8 是加载原权重后进行的转换，默认配置为 BF16。原 vLLM 服务一直驻留，各实验进程串行使用 GPU，频率未锁定。[上轮基线](gb10-fusion-cpu.md) · [权重配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json)

## 时间花在什么地方

对上一轮 Nsight Systems 的节点级 trace 重新导出 SQLite。在每个完整生成区间内，匹配 demangled 名称中的 cuBLAS/CUTLASS GEMM，计算这些 GPU 区间的并集。混合提示 1 路和 8 路的矩阵乘分别占墙钟 **97.46%** 和 **93.84%**，数字续写为 **97.12%** 和 **91.16%**。混合 8 路的 1,630.84 ms 中有 1,530.30 ms 在执行矩阵乘。[时间线](results/traces/qwen35-fused-graph.nsys-rep) · [区间分析代码](../../benchmarks/engine/analyze_cpu_trace.py)

在 Nsight Compute 2025.3.1 中，单独采样官方第 0 层 MLP gate/up 的 `[3,4096] × [4096,24576]`。BF16 权重本身有 201.33 MB，FP8 权重为 100.66 MB。每个 L2 sector 为 32 字节。下表的 L2 读缺失字节由 `lts__t_sectors_op_read_lookup_miss.sum × 32` 得到，包含该 kernel 的全部读缺失。GB20B 此次采样提供 L2 sector 计数，DRAM 总读字节未直接测得。采样保留原有时钟与缓存设置，profiling 的多 pass 耗时与普通吞吐分开报告。[Nsight Compute 指标定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) · [原始 NCU 报告](results/traces/qwen35-gate-up-gb10.ncu-rep)

| 同一投影 | GEMM 时间 | L2 读缺失 | 对应字节 | SM throughput 占峰值 |
| --- | ---: | ---: | ---: | ---: |
| BF16 Tensor Core | 0.931 ms | 6,294,689 sectors | 201.43 MB | 8.46% |
| E4M3 Tensor Core，行缩放 | 0.512 ms | 3,148,751 sectors | 100.76 MB | 20.15% |

两种精度读缺失字节分别接近各自的整块权重大小。BF16 的逻辑权重读取速度约 216 GB/s，DGX Spark 的标称内存带宽是 273 GB/s。这里将缩小热路径权重流量作为优化方向。另用 CUDA events 测完整投影（含 FP8 激活量化），3 行 gate/up 从 0.893 降至 0.470 ms，24 行从 0.963 降至 0.491 ms，3 行 down 从 0.453 降至 0.244 ms。微基准轮换两种计时顺序，输入权重在各轮间复用。[官方硬件规格](https://www.nvidia.com/en-us/products/workstations/dgx-spark/) · [算子基准](../../benchmarks/kernels/bench_fp8_linear.py)

启用目标层 FP8 后重新采集同负载。四组的 GPU 活动覆盖 97.83%–98.14%，矩阵乘仍占墙钟 84.62%–94.37%。混合 8 路的 GPU 时间线上有 `_row_fp8` 3.54 ms 和 `_swiglu_fp8` 2.67 ms，完整请求窗口为 997.66 ms。新 trace 的 token 与各自 FP8 正式运行核对，吞吐表使用单独的未插桩测量。[FP8 新时间线](results/traces/qwen35-fp8-linear-gb10.nsys-rep)

## 专属执行路径

- **FP8 草稿**（`--fp8 draft`）在加载时将 MTP 层四组投影、融合前的 FC 以及对齐的连续草稿词表前缀转换为 E4M3，每个权重输出行保留一个 FP32 scale。该实现依赖本次 PyTorch 2.13.0a0 镜像在 SM 12.1 上提供的行缩放 `torch._scaled_mm`。激活每 token 动态取绝对最大值，融合量化后执行行缩放 GEMM，输出 BF16。尾部词表候选继续使用原 BF16 权重。未对齐到 16 行的草稿前缀走原投影。目标模型全程沿用 BF16 参数。社区也使用 per-channel 权重与 per-token 激活缩放。[实现](../../src/gb10infer/model.py) · [vLLM FP8 支持](https://docs.vllm.ai/en/stable/features/quantization/fp8/)
- **FP8 目标层与草稿**（`--fp8 linear`）还转换目标的 32 层 QKV/GDN 输入、attention/GDN 输出、gate/up 和 down 投影。目标 embedding、248,320 词的最终 LM head、KV 和卷积缓存继续使用 BF16，GDN 递归状态使用 FP32。按本模型固定矩阵形状、深度 2 和前缀 32,768 计算，长期保存的投影权重与 scale 合计比 BF16 少 6.54 GiB，已扣除额外保留的量化前缀副本。这个数为参数字节差，不含 KV、临时张量、Graph 池或加载峰值。量化改变目标 logits 和贪心输出。[权重载入与执行](../../src/gb10infer/model.py)
- **SwiGLU 与 FP8 激活量化**在 16–512 行的 down 投影之前合为一个 Triton kernel。保留中间 BF16 舍入，在寄存器中完成 SiLU、乘法、求行最大值与 E4M3 编码。较小批次保留两个 kernel。有零行、小幅值及输出字节与 scale 的差分测试。[融合算子](../../src/gb10infer/ops.py) · [GPU 测试](../../tests/test_hybrid.py)
- **自适应 MTP**（`--mtp-depth 4 --adaptive-mtp`）可单独用于 BF16。初始使用深度 2，当前可继续生成的请求平均至少验证过两个候选且合计接受率达到 90% 时，下一批尝试配置上限。否则回到深度 2。新增了 5 个输入位置的分页验证与 Graph 路径，用来同时验证一个真实 token 和四个候选。判定只用运行时的验证结果，未读取 prompt 文本或预期输出。90% 是这次选择的启发式阈值。在延迟 GDN 提交模式下，深度上限由 2 提高到 4，额外的双缓冲候选轨迹约占 4.51 MiB/请求。基于接受反馈调节 lookahead 亦见 Transformers 的动态推测解码工作。[调度](../../src/gb10infer/engine.py) · [动态 lookahead](https://huggingface.co/blog/dynamic_speculation_lookahead)

## 最终源码的整引擎吞吐

同一 GPU、镜像、模型和预分词请求。上下文上限 1,024，批预算 512，prefill chunk 256，贪心、CUDA Graph、延迟 GDN 提交，草稿前缀 32,768。混合与数字续写每请求生成 32 token，多语言每请求 64 token。每组先预热，再记录 5 轮墙钟吞吐的中位数，8 路取合计。下表对照自研 BF16 优化版。同卡原生 vLLM 的对照列在下一节。[请求、计时与原始输出](results/qwen35-projection-profile-gb10.json)

| 负载 | BF16 深度 2 | BF16 自适应 | 只量化草稿，深度 2 | 目标层与草稿 FP8，深度 2 | 目标层与草稿 FP8，自适应 | 两个目标 FP8 模式各自完全匹配 BF16 的请求 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 混合 1 路 | 21.77 | 21.38 | 21.34 | 38.23 | 39.99 | 0/1，0/1 |
| 混合 8 路 | 155.81 | 155.86 | 160.88 | 257.23 | 256.60 | 3/8，3/8 |
| 数字 1 路 | 34.17 | 42.98 | 35.21 | 56.77 | 71.94 | 1/1，1/1 |
| 数字 8 路 | 214.57 | 261.84 | 221.31 | 353.51 | 430.58 | 8/8，8/8 |
| 多语言 8 路 | 162.48 | 162.40 | 163.37 | 274.08 | 274.35 | 2/8，2/8 |

只量化草稿在这五组未出现自由生成分歧。所有配置的正式轮次都能重复各自的输出。通过 RSI 的全局 5% 门槛需要每组都逐 token 匹配且吞吐至少提高 5%，各模式的逐组判定保存在原始数据中。默认配置继续使用 BF16。[比较器](../../benchmarks/engine/compare_runs.py)

## 相对原生 vLLM 的吞吐提升

在同一台 GB10 上补测了原生 vLLM V1 `0.24.0+092c4842.nv26.7.59534043` 的 BF16 固定 MTP-2 和固定 MTP-4。沿用上表自研最终版本的测量，三个负载的输入 ID、输出长度和批量都与 vLLM 对齐。混合与数字每请求 32 个输出，多语言每请求 64 个输出。每组预热后测五轮，分子和分母均按各自的墙钟中位数计算吞吐。下表每格为相对**同负载 vLLM BF16 固定 MTP-2**的百分比，公式为 `100 × (自研输出 tok/s ÷ vLLM 输出 tok/s − 1)`。[vLLM 全部轮次、输出与逐项差分](results/qwen35-projection-vllm-gb10.json) · [自研原始运行](results/qwen35-projection-profile-gb10.json)

| 配置 | 混合 1 路 | 混合 8 路 | 数字 1 路 | 数字 8 路 | 多语言 8 路 |
| --- | ---: | ---: | ---: | ---: | ---: |
| vLLM BF16 固定两步，基线 tok/s | 17.92 | 133.77 | 26.54 | 174.82 | 144.92 |
| BF16 固定两步 | +21.52% | +16.47% | +28.75% | +22.74% | +12.12% |
| 仅草稿 FP8，固定两步 | +19.08% | +20.27% | +32.68% | +26.59% | +12.73% |
| BF16 自适应两到四步 | +19.33% | +16.51% | +61.94% | +49.77% | +12.06% |
| BF16 固定四步 | +23.97% | +7.60% | +78.03% | +61.99% | -0.02% |
| 目标层与草稿 FP8，固定两步 | +113.34% | +92.29% | +113.92% | +102.21% | +89.12% |
| 目标层与草稿 FP8，自适应两到四步 | +123.17% | +91.82% | +171.06% | +146.29% | +89.31% |
| 目标层与草稿 FP8，固定四步 | +82.71% | +77.32% | +195.04% | +164.14% | +79.37% |

百分比描述端到端吞吐，也包含草稿词表、自研模型实现及接受率的影响。FP8 行的分母继续使用 BF16 vLLM。混合与多语言生成存在跨引擎 token 分歧，完整逐 token 匹配的请求数如下。

| 自研配置对 vLLM BF16 固定两步 | 混合 1 路 | 混合 8 路 | 数字 1 路 | 数字 8 路 | 多语言 8 路 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 固定两步 | 0/1 | 7/8 | 1/1 | 8/8 | 5/8 |
| 仅草稿 FP8，固定两步 | 0/1 | 7/8 | 1/1 | 8/8 | 5/8 |
| BF16 自适应两到四步 | 0/1 | 7/8 | 1/1 | 8/8 | 5/8 |
| BF16 固定四步 | 1/1 | 8/8 | 1/1 | 8/8 | 6/8 |
| 目标层与草稿 FP8，固定两步 | 1/1 | 4/8 | 1/1 | 8/8 | 3/8 |
| 目标层与草稿 FP8，自适应两到四步 | 1/1 | 4/8 | 1/1 | 8/8 | 3/8 |
| 目标层与草稿 FP8，固定四步 | 0/1 | 3/8 | 1/1 | 8/8 | 2/8 |

四步的同深度对照使用第二次独立运行的 vLLM BF16 固定 MTP-4。括号内为与这个四步基线逐 token 完全匹配的请求数。

| 配置 | 混合 1 路 | 混合 8 路 | 数字 1 路 | 数字 8 路 | 多语言 8 路 |
| --- | ---: | ---: | ---: | ---: | ---: |
| vLLM BF16 固定四步，基线 tok/s | 14.80 | 102.03 | 30.95 | 198.98 | 127.76 |
| BF16 固定四步 | +50.10%（1/1） | +41.07%（7/8） | +52.65%（1/1） | +42.33%（8/8） | +13.42%（7/8） |
| 目标层与草稿 FP8，固定四步 | +121.22%（0/1） | +132.47%（4/8） | +152.99%（1/1） | +132.08%（8/8） | +103.47%（2/8） |

复测前已记录的 vLLM 固定两步 8 路混合与数字基线分别为 135.11 和 175.94 tok/s。用这两个旧分母计算，最终自研 BF16 固定两步分别提高 15.32% 和 21.96%。本次混合和数字的 vLLM 固定两步输出与上次全部一致。原服务驻留，GPU 频率未锁定。[旧基线](results/qwen35-fusion-cpu-gb10.json)

复现 vLLM 分母时，在上述同一镜像内沿用模型挂载、CUDA 缓存和离线设置。

~~~bash
for depth in 2 4; do
  python benchmarks/engine/bench_native.py --engine vllm --model "$SNAP" --max-model-len 1024 --mtp "$depth" \
    --rounds 5 --counting-control --held-out --output "/work/vllm-$depth.json"
done
~~~

## 保留目标 BF16 的接受率实验

BF16 自适应深度在数字续写上，单路由 34.17 提到 **42.98 tok/s（+25.8%）**，8 路由 214.57 提到 **261.84 tok/s（+22.0%）**。每轮目标前向步数分别由 12 降到 9、由 13 降到 10。混合 8 路和多语言 8 路没有触发第三、第四个提议，两组吞吐分别为 155.86 和 162.40 tok/s。混合单路尝试了 6 个额外提议，目标仍走 19 步，吞吐由 21.77 降至 21.38。上述五组与固定 BF16 深度 2 的输出逐 token 匹配。这些数据支持按接受率选择深度，具体负载决定收益。[逐步计数、全部生成 ID](results/qwen35-projection-profile-gb10.json)

固定深度 4 的原路径作为额外消融，五种负载依表中顺序为 22.21、143.94、47.25、283.20、144.90 tok/s。自适应配置同时启用了 5 位置的目标短验证，而旧固定深度 4 使用原有 attention 分发，这两列反映完整实现的差异。固定四步在数字 8 路有 9 个目标步，接受率 98.5%，与 BF16 深度 2 的全部 token 匹配。混合与多语言 8 路的接受率分别降到 44.0% 和 34.5%，分别有 1 条和 2 条请求出现分歧。

固定深度 4 与目标层 FP8 一起使用时，同顺序为 32.74、237.20、78.30、461.78、259.94 tok/s。单独保留了这组输出的逐请求差分。

## 固定计算量验证

固定 1 或 8 个槽、每槽 3 个验证输入，在各自模型上捕获相同形状的目标前向图，反复提交且不根据输出选择下一批。关闭分词、草稿提议和目标词表投影，保留 32 个 decoder 层、状态处理和最终归一化。每轮提交 6 次后同步，各做 7 轮，取 Python 提交路径的每次完成时间中位数。1 路从 **61.53 降至 32.77 ms（1.88×）**，8 路从 **68.58 降至 35.77 ms（1.92×）**。这组测量消除了接受率与生成内容对调用次数的影响。[固定工作量基准](../../benchmarks/engine/bench_graph_replay.py)

单独测 SwiGLU 到 FP8，24 行从 3.58 降至 2.90 µs，256 行从 50.16 降至 10.54 µs。相同热输入上的 scale 和 E4M3 输出逐字节匹配。在线性层已经量化的基础上，8 路混合提示的两次独立整引擎测量为融合前 257.07、融合后 257.23 tok/s，大幅提升来自改变投影精度。[算子数据与整引擎消融](results/qwen35-projection-profile-gb10.json)

## 数值核验

两类对照回答不同的问题。整引擎使用相同 prompts 各自自由生成，逐请求记录首个分歧和所有生成 ID。teacher forcing 固定 30 条 token 序列（包括六条额外的德语、阿拉伯语、代码及中英文提示），每条等距抽取最多 16 个位置。以 11-token 分块推进同一 target 与右移配对的 MTP 层，在相同 469 个前缀上取完整词表 logits。比较 top-1、逐个 BF16 元素、KL、cosine 及下一个观测 token 的平均负对数似然。这里衡量模型数值保真度，未进行问答正确率或代码通过率评测。[逐位置基准](../../benchmarks/engine/bench_projection_quality.py)

| 配置 | 目标 top-1 相同 | 全词表 logits 逐位相同的行 | 草稿 top-1 相同 | 平均 KL(BF16 ∥ 候选) | 下一个 token 的平均 NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 469/469 | 469/469 | 469/469 | 0 | 1.4100 |
| 只量化草稿 | 469/469 | 469/469 | 431/469 | 0 | 1.4100 |
| 量化目标层与草稿 | 459/469 | 0/469 | 427/469 | 0.00497 | 1.4209 |

目标层 FP8 的 cosine 中位数为 0.99871，最低为 0.87232。最低点出现在数字续写的一处前缀，两个目标模型该位置的 top-1 相同。自由生成时一次 token 分歧便会改变后续输入，因此 teacher-forced 的 459/469 不能换算为整条回答的匹配率。[逐位置结果](results/qwen35-projection-profile-gb10.json)

同一官方 checkpoint 的 Transformers BF16 logits 另有 40 个独立参考位置。FP8 目标层匹配其中 39 个 top-1，最低 cosine 为 0.99233。此前 BF16 引擎在这套参考上为 40/40。这两个集合使用不同的前缀与位置。[官方实现对照程序](../../benchmarks/engine/check_reference.py) · [逐位置数据](results/qwen35-projection-profile-gb10.json)

## 复现

从项目 README 复用兼容容器、模型挂载和编译好的 CUDA 扩展。以下为容器内命令，项目根目录为当前目录，`$SNAP` 和 `$EXT` 分别指向模型快照及扩展。运行 Nsight Compute 需要在允许访问 GPU 性能计数器的环境内启动。[构建与运行](../../README.md)

~~~bash
common=(--model "$SNAP" --extension "$EXT")
bench=(benchmarks/engine/bench_native.py "${common[@]}" --max-model-len 1024 --engine native --draft-vocab-prefix 32768
       --defer-gdn --counting-control --held-out --rounds 5)
for mode in off draft linear; do
  python "${bench[@]}" --mtp 2 --fp8 "$mode" --output "/work/$mode.json"
done
python "${bench[@]}" --mtp 4 --adaptive-mtp --output /work/adaptive.json
python "${bench[@]}" --mtp 4 --output /work/fixed4.json
python "${bench[@]}" --mtp 4 --fp8 linear --output /work/linear-fixed4.json
python "${bench[@]}" --mtp 4 --adaptive-mtp --fp8 linear --output /work/combined.json
python benchmarks/engine/compare_runs.py /work/off.json /work/linear.json
for mode in off draft linear; do
  python benchmarks/engine/bench_projection_quality.py "${common[@]}" --fp8 "$mode" \
    --workload /work/off.json --reference /work/teacher.pt --output "/work/quality-$mode.json"
done
python benchmarks/kernels/bench_fp8_linear.py --model "$SNAP" --output /work/gemm.json
python benchmarks/kernels/bench_fp8_linear.py --model "$SNAP" --swiglu --output /work/swiglu.json
for mode in off linear; do
  python benchmarks/engine/bench_graph_replay.py "${common[@]}" --fp8 "$mode" --defer-gdn --output "/work/replay-$mode.json"
done
ncu --profile-from-start off --clock-control none --cache-control none \
  --metrics gpu__time_duration.sum,lts__t_sectors_op_read_lookup_miss.sum,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed \
  -o /work/projection python benchmarks/kernels/bench_fp8_linear.py --model "$SNAP" --profile
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o /work/linear \
  python benchmarks/engine/bench_cpu.py "${common[@]}" --defer-gdn --draft-vocab-prefix 32768 \
    --fp8 linear --workload /work/linear.json --trace --output /work/ranges.json
nsys export --type sqlite --output /work/linear.sqlite /work/linear.nsys-rep
python benchmarks/engine/analyze_cpu_trace.py /work/linear.sqlite --output /work/timeline.json
~~~
