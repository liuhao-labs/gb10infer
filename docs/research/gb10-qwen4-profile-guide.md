# 在 GB10 上定位 Qwen4 推理瓶颈

2026-12-04 实测，Qwen4-35B-A3B W4A16-FP8PLE，自研引擎 `033c180`，固定四步 MTP。Nsight Systems 2025.3.2 负责整卡采样和应用时间线，Nsight Compute 2025.3.1 负责单个 kernel 的硬件计数，CUDA event 负责给模型阶段计时。下列数字均来自已加入 PLE 预取和 QSA 布局优化的版本。[上一次优化](gb10-qwen4-ple-qsa.md) · [本次可复算数据](results/qwen4-bottlenecks-gb10.json) · [原始报告和脚本](results/qwen4-bottlenecks-gb10.tar.gz)

## 第一步，在客户端定义问题

固定八条 ShareGPT 原始 token 输入，共 1,124 token，每题贪心生成 256 token，忽略 EOS。C1 依次提交，C8 同时提交。以下在线成绩未开启 profiler。模型与文件缓存均沿用已运行服务的状态。

| 线上流式 HTTP | 单并发 | 8 并发 |
| --- | ---: | ---: |
| 总输出 token / 客户端墙钟 | 58.30 t/s | 178.52 t/s |
| 首段可见文本时间，中位数 | 80 ms | 762 ms |
| 每条请求完成时间，中位数 | 4.45 s | 11.19 s |

C8 提高的是整卡吞吐，每位用户等待整条回答的时间在这批请求上有所增加。两档各测一轮。另一次 1 kHz 硬件采样只统计首个和末个非空文本块之间的解码，裁掉首尾各 100 ms。C1 合并八个窗口共 33,261 个样本，C8 取八条流共同活跃的交集，共 6,950 个样本。其他两个驻留模型的工作量计数在这些窗口内稳定。

| 板级计数器 | 单并发 | 8 并发 |
| --- | ---: | ---: |
| GR Active | 96.68% | 94.77% |
| SMs Active | 82.67% | 86.08% |
| SM Issue | 4.28% | 8.15% |
| Tensor Active | 2.94% | 5.52% |

GR Active 描述引擎在多少周期内有活动。SM Issue 衡量指令发射率，Tensor Active 衡量张量管线的活跃周期。此例里 GPU 长时间有工作，同时张量管线的活跃比例很低。要区分权重读取、路由分散和 CPU 提交间隙，还要继续往下测。[NVIDIA GPU Metrics 定义](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics)

## 第二步，把每轮验证拆开

完整模型按线上配置加载，最多 8 槽、2,978 个 KV 页、47,648 上下文，chunk 为 256、调度预算为 512。每条请求先生成至少 64 token，再测连续 12 轮。C1 覆盖八个题，C8 覆盖同一组八题。正反顺序各跑一次，每种打点方式分别得到 C1 的 192 轮和 C8 的 24 轮。相同输入的无打点及 CUDA event 回放输出指纹一致。

| 每轮均值 | 单并发 | 8 并发 |
| --- | ---: | ---: |
| 墙钟，未插入 CUDA event | 40.04 ms | 83.10 ms |
| 墙钟，插入阶段 CUDA event | 40.38 ms | 83.11 ms |
| 目标主干前向，含 PLE | 29.46 ms | 70.00 ms |
| 目标词表头，含最终四路混合 | 4.31 ms | 4.70 ms |
| 四次草稿前向合计 | 3.47 ms | 4.68 ms |
| 四次草稿选词合计 | 2.69 ms | 3.07 ms |
| 主干内的 PLE 查表墙钟 | 0.33 ms | 1.24 ms |
| 每轮实际输出，整批合计 | 2.51 token | 18.33 token |

先看占比，目标主干约占打点墙钟的 73% 和 84%。PLE 已包含在目标主干内，这些解码窗口中查表线程的主缺页均为零。再看分母，C1 接受 290/768 个已验证的草稿 token，C8 接受 248/768。以 C8 为例，`18.33 / 0.08310 ≈ 221 t/s` 是稳态解码吞吐，客户端还要计入 prefill 和并发下降的尾段。

CUDA 调用异步提交。用 CUDA event 在当前流中包住阶段，在窗口结束时统一同步，再读 event 耗时。这样保留了正常提交节奏。单独用 Python 墙钟包一次矩阵乘，未在边界同步时常会读到提交耗时。[可执行阶段探针](../../benchmarks/engine/profile_qwen4.py) · [Nsight 的采集区间](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#focused-profiling)

## 第三步，看真正占用 GPU 的 kernel

保持正常 CUDA Graph 策略，对 C1 的首题和 C8 的整批分别采 12 轮。下表百分比的分母是该窗口所有 GPU kernel 的累计时长。纯设备时间跨越目标和草稿阶段。GDN 行只计状态递归、卷积和门控归一化，其稠密投影计入 BF16 行。

| GPU kernel 家族 | C1 ms/轮 | C1 占比 | C8 ms/轮 | C8 占比 |
| --- | ---: | ---: | ---: | ---: |
| BF16 稠密 GEMM | **26.21** | **68.5%** | 29.22 | 36.2% |
| INT4 路由专家 Marlin GEMM | 7.48 | 19.6% | **37.12** | **46.0%** |
| GDN 递归等 | 0.92 | 2.4% | 4.88 | 6.0% |
| 分页注意力等 | 0.32 | 0.8% | 4.36 | 5.4% |
| 其余 kernel | 3.32 | 8.7% | 5.10 | 6.3% |

这张图从每个 trace 选取完整轮次中耗时最接近中位数的一轮，两幅图共用毫秒横轴。上行是主机端 NVTX 调用作用域，下行是设备执行的 kernel。C1 里目标前向很快提交完 CUDA Graph，GPU 还会继续执行；上行空白处也可能正在等待 CUDA。C8 下行的橙色段明显变宽。

![C1 和 C8 的实际 CPU 调用与 GPU kernel 时间线](results/qwen4-decode-timeline-gb10.png)

**再定位到代码。** 在单独的两轮诊断中开启 eager，给每类投影加 NVTX，用 CUPTI correlation ID 把 GPU kernel 对回发起调用的位置。C1 / C8 各匹配了 995 / 1,016 个识别出的 GEMM kernel。C1 全部 30 个目标 GDN 输入投影每轮合计 6.96 ms，目标全词表投影 4.38 ms，目标 GDN 输出投影 2.45 ms。C8 的目标路由专家两次 GEMM 每轮合计 36.22 ms。对两轮的 40 个目标层计数，每层实际访问不同专家数平均由 C1 的 **21.35** 增至 C8 的 **117.49**。这些模块细分值来自 eager 诊断，上表来自正常图策略。

**核查 CPU。** 外部 `perf stat` 采线上进程时，C1、C8 分别消耗约 0.93、0.88 个 CPU 核。在图模式 trace 中，C1 同步、等待和 memcpy 类 CUDA API 覆盖 442.73 ms，其中 436.27 ms 与 GPU 工作重叠，C8 对应为 824.82 和 806.44 ms。估算改写调度器的收益，应检查 GPU 真正空闲且 CPU 正在提交关键工作的区间。把全部同步耗时都算成可消除的 Python 开销，会把收益高估很多。

## 第四步，用硬件计数检验原因

用实际 checkpoint 单测五行和四十行投影。GDN 和 MoE 的输入来自第一层，对八条真实提示及既有的 32-token 续写做 teacher forcing，取续写的最后五个位置；输出头使用相同形状和真实头权重。普通耗时是 15 次 CUDA Graph 计时的中位数，每次之前访问 128 MiB 缓冲区以减少连续复用同一权重带来的缓存偏差。另用 Nsight Compute 只重放 GEMM，记录 L2 读缺失。专家的普通计时还包括路由对齐、激活和求和。

| 独立算子 | 逻辑权重及 scale | 普通耗时 | NCU 实测 L2 读缺失 | L2 读缺失字节 / GEMM 时间 |
| --- | ---: | ---: | ---: | ---: |
| C1 BF16 全词表头 | 1,017.12 MB | 4.39 ms | 1,018.18 MB | 233.9 GB/s |
| C1 GDN 输入投影 | 50.59 MB | 0.29 ms | 50.69 MB | 198.7 GB/s |
| C1 路由专家，33 个不同专家 | 58.39 MB | 0.33 ms | 58.63 MB | 217.7 GB/s |
| C8 BF16 全词表头 | 1,017.12 MB | 4.67 ms | 1,018.23 MB | 218.6 GB/s |
| C8 路由专家，135 个不同专家 | 238.88 MB | 1.08 ms | 239.89 MB | 228.2 GB/s |

可以手算第一行。词表头有 `248320 × 2048 × 2 = 1,017,118,720` 字节。NCU 记录 `31,818,081` 个 L2 读缺失 sector，每个 32 字节，对应 1,018,178,592 字节；NCU 内核耗时 4.353 ms。读缺失流量接近整块权重，张量管线活跃度仅 2.98%，支持这个小批量投影主要受权重读取限制。GB10 的标称统一内存带宽为 273 GB/s。这里测到了该 kernel 的 L2 读缺失，整段应用的 DRAM 带宽利用率仍需独立计数。[NCU 指标与 sector 定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) · [GB10 规格](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)

微基准还需要检查输入代表性。最初取八条提示末尾的同五个聊天模板 token，C8 第一层只选到 44 个不同专家，得到 0.42 ms。换成真实续写位置是 135 个专家、1.08 ms。矩阵形状完全一样，实际权重访问量差了三倍。[算子探针](../../benchmarks/kernels/profile_qwen4_decode.py) · [原始路由与 NCU 报告](results/qwen4-bottlenecks-gb10.tar.gz)

## 长请求要单独看 prefill

4,111-token 长题分 17 块，首次回放之后的两次普通首 token 平均为 **4.19 秒**。另一轮插入 CUDA event 后共 4.20 秒，前 2,048 个 token 花 0.96 秒，后 2,063 个花 3.24 秒。后半段 QSA 注意力调用合计 **2.23 秒**，占后半段约 69%；其中 `_indexed_context` 占 **2.00 秒**。这一行已经包含在 2.23 秒内。此处计到引擎产生第一个 token，使用一条长题。

在相同的八查询行、每行 2,051 个候选位置上，再用独立的合成分页输入拆分 `_indexed_context`。一次 K/V 读取和布局转换写出 67.21 MB FP32 操作数，耗时 **0.422 ms**；QK 和缩放 0.194 ms，掩码和 softmax 0.017 ms，PV 和输出转换 0.161 ms。该分拆的 BF16 输出逐位匹配正式算子。针对长请求，可以先验证减少这两个 FP32 临时矩阵往返的方案，并复查已有的长前缀 top-1 和完整贪心输出。[QSA 实现](../../src/gb10infer/qwen4_ops.py) · [此前融合候选的精度对照](gb10-qwen4-ple-qsa.md)

## 自己动手读这次 trace

在仓库根目录解包。前两份是正常图策略下的 C1、C8，后两份是为归因而采集的 eager C1、C8。读取已有报告不需要加载模型。

~~~bash
out=$(mktemp -d)
tar -xzf docs/research/results/qwen4-bottlenecks-gb10.tar.gz -C "$out"
python3 "$out/reduce.py" > "$out/recomputed.json"
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum "$out/decode.2.nsys-rep"
~~~

1. 在 `cuda_gpu_kern_sum` 中按总耗时找第一项。C8 会看到 Marlin。再看 `cuda_api_sum`，遇到耗时很长的同步调用，转到时间线检查 GPU 同期在做什么。
2. 在有桌面的主机打开 `nsys-ui "$out/decode.2.nsys-rep"`，展开进程的 NVTX 和 CUDA HW/Kernel 两行，放大 `generation/c8-trace` 中相邻两个 `target_forward` 开始点之间的区间。鼠标选中的范围就是一轮验证。打开 `decode.4.nsys-rep` 可进一步看到 `routed/target` 和 `linear/target/gdn.input` 等提交标签。
3. 用下面的命令导出原始 sector 和时间。已有汇总把 C8 的两个专家 GEMM 单独相加。对照权重大小，判断每轮读取的数据是否足以解释观察到的耗时。
4. 在改代码前写一个可验证的预测。例如单并发词表阶段约 4.31 ms，如果能把这一阶段减半，接受率和其他阶段不变，整轮大约从 40.38 降到 38.23 ms，理想吞吐涨约 **5.6%**。之后重跑同八题，记录有效输出 token、MTP 接受率和输出校验，再对比 t/s。

~~~bash
ncu --import "$out/operators.ncu-rep" --page raw --csv --print-units base > "$out/hardware.csv"
python3 -c 'import csv,sys; print([(r["ID"], r["gpu__time_duration.sum"], r["lts__t_sectors_op_read_lookup_miss.sum"]) for r in csv.DictReader(open(sys.argv[1])) if r["ID"]])' "$out/hardware.csv"
~~~

**重采数据。** 以下第一条调用现有 18240 服务。第二条运行占用约 26 GiB 的完整模型副本，使用有足够统一内存的独占窗口。第三条只加载实际算子所需权重。启动器复用本机模型、缓存和镜像；采集报告写入指定输出目录。硬件计数所需的容器权限只在 NCU 模式下启用。

~~~bash
PYTHONPATH="$PWD/benchmarks/engine" python3 "$out/http_probe.py" --output "$out/online.json" --order 1 8
python3 "$out/launch.py" trace --out "$out/full-capture"
python3 "$out/launch.py" ncu --out "$out/kernel-capture"
~~~

本次采集完成后，原用户服务已恢复到 18240，并用默认流式客户端验证回复。GPU 邻居的请求计数在独占窗口前后一致。[汇总 JSON](results/qwen4-bottlenecks-gb10.json) · [原始 Nsight 文件、逐轮结果及复算代码](results/qwen4-bottlenecks-gb10.tar.gz)
