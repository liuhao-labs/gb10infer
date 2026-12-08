# GB10 上真实请求的单并发解码

在 12 月 1 日的对照里，固定 BF16、MTP-2，自研相对原生 vLLM 的优势从短混合提示到公开 64 题，单并发由 **+21.52% 变为 +23.59%**，8 并发由 **+16.47% 变为 +11.54%**。数字续写的高 MTP 接受率会放大加深草稿的收益。公开题也有明显的任务差异，8 条中文指令单独运行时，自研与 vLLM 的草稿接受率分别为 51.2% 和 67.7%，自研吞吐低 7.14%。[固定配置的短提示对照](gb10-projection-profile.md) · [原 64 题分任务结果](gb10-public64-results.md)

## 8 并发能否继续扩展

12 月 2 日在同一颗 GB10 上用原 BF16 MTP-2 引擎重放全部 64 题。固定 16 个引擎槽、12 GiB KV、每步 512 token、prefill 块 256、贪心解码、自然 EOS 和相同请求顺序。只改客户端的在途请求数，按 **8、16、16、8** 的顺序运行。吞吐是每个并发档两轮生成 token 总数除以总墙钟，延迟是逐请求中位数。

| 实际并发 | 两轮各自的输出 tok/s | 合并输出 tok/s | 请求/s | TTFT ms | TPOT ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 181.15 / 181.39 | 181.27 | 0.484 | 107.0 | 39.71 |
| 16 | 272.54 / 274.98 | 273.76 | 0.741 | 144.8 | 45.81 |

从 8 增到 16，合计输出吞吐增加 **51.02%**，每个请求等待下一个 token 的时间增加约 6.1 ms。各档两轮的输出都逐 token 可复现。不同并发会改变批形状，跨档有 31/64 条输出逐 token 相同，8 和 16 并发每轮分别生成 23,970 和 23,634 个 token。请求/s 同样提高。机器上原有的服务保持驻留，GPU 频率由系统调节。

## 单并发等在哪一步

原 64 题单并发回放中，各请求首 token 等待相加为 10.36 秒，总墙钟为 768.90 秒，首 token 交付只占 **1.35%**。这轮选择持续解码作为优化对象。用 Nsight Systems 2025.3.2 展开 CUDA Graph 到节点，在八类题中各取第二波的一题，逐条预热后各截取 6 个解码步，另记录同一波 8 题的并发解码。采样窗口里的在途数始终为对应档位。基准吞吐独立测量，模型使用同一份官方 BF16 权重。[公开请求采样程序](../../benchmarks/engine/profile_public.py) · [CUDA 时间区间统计](../../benchmarks/engine/analyze_cpu_trace.py) · [Nsight Systems 采样说明](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

| 解码窗口 | GPU 活动占墙钟 | 矩阵乘占墙钟 | 平均每步目标主干 | 完整目标输出头 | 草稿前向合计 | 草稿输出头合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单并发，8 题共 48 步 | 95.12% | 93.33% | 63.60 ms | 8.71 ms | 4.41 ms | 2.38 ms |
| 单并发，中文指令已输出 513 token 后的 16 步 | 99.02% | 96.97% | 62.73 ms | 8.75 ms | 4.42 ms | 2.43 ms |
| 8 并发，同一批 6 步 | 94.79% | 83.34% | 77.73 ms | 9.35 ms | 5.45 ms | 2.79 ms |

GPU 活动取本进程 kernel、复制与 memset 的区间并集，矩阵乘取时间线中识别出的 cuBLAS/CUTLASS GEMM 区间并集。其余列来自包围各次执行的 CUDA events。长回复窗口让 `alignbench/652` 真实生成到 513 个输出 token 后才开启采样，前缀生成时间在该区间之外。三组插桩后的 token 均与各自的预热重放核对。8 并发时 GPU 已有大部分时间在运行 kernel，增大批量仍可提高吞吐。[早期窗口原始 trace](results/traces/qwen35-public-decode-gb10.nsys-rep) · [长回复原始 trace](results/traces/qwen35-public-late-decode-gb10.nsys-rep)

用 Nsight Compute 2025.3.1 单独复查第 0 层 gate/up BF16 投影。权重为 checkpoint 的真实 `[24576,4096]` 矩阵，输入为合成 BF16 激活。每请求提交一个真实 token 加两个 MTP 提议时，1、8、16 个请求分别对应 3、24、48 行。

| 投影输入行数 | kernel 时间 ms | L2 读缺失 MB | SM throughput 占峰值 |
| ---: | ---: | ---: | ---: |
| 3 | 0.935 | 201.35 | 8.40% |
| 24 | 0.970 | 201.99 | 5.31% |
| 48 | 0.986 | 202.06 | 26.33% |

三组的 L2 读缺失都接近一份 201.33 MB 的权重。行数扩大 16 倍，这个投影的耗时只增加约 5.5%。计数取 `lts__t_sectors_op_read_lookup_miss.sum × 32`，SM 比例属于该形状选中的 GEMM kernel。GB10 在此处暴露的是 L2 计数，以上数据没有直接测整卡 DRAM 流量。[投影基准](../../benchmarks/kernels/bench_fp8_linear.py) · [Nsight Compute 指标说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

## 一次目标前向多验证几个 token

单并发每步花在目标主干和目标输出头的时间合计约 72 ms。新增的 `--suffix-draft-tokens 6` 保留两步神经 MTP，用请求历史补充提议。当只有一条活跃请求时，取以神经草稿结尾的 4 个 token，在本请求最近 4,096 个已知 prompt 和输出 token 中反向寻找同一片段。匹配时取此前真实出现过的后续 token，最多再取 6 个，无需多跑草稿层。目标模型一次用完整词表验证至多 9 个位置。遇到首个拒绝或停止条件即截断，GDN 和 KV 只提交实际消费的前缀。额外提议仍消耗验证计算和状态缓存。按 24 层的卷积与 FP32 递归轨迹计算，延迟 GDN 提交打开时，6 个额外位置为每个预留槽增加 13.54 MiB 双缓冲空间。引擎默认关闭这个选项。[引擎与候选构造](../../src/gb10infer/engine.py) · [GDN 和 KV 缓存](../../src/gb10infer/cache.py) · [vLLM 社区的 suffix decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/suffix/)

在新旧引擎同日各一次的单并发完整回放里，加历史提议使输出吞吐从 **31.34 提至 35.67 tok/s（+13.82%）**。生成 token 从 23,853 变为 23,771，目标前向步数从 9,793 降至 8,488。每个目标步摊到的实际输出从 2.44 增至 2.80 个 token，每步均摊的端到端墙钟从 77.72 增至 78.51 ms。历史提议 7,838 个，目标接受了 3,562 个。逐请求 TTFT 中位数都为 93 ms，TPOT 中位数从 31.60 降至 30.99 ms。

| 每类 8 题，按该类串行总耗时计算 | 原 BF16 MTP-2 tok/s | 加历史提议 tok/s | 变化 | 接受的历史 token |
| --- | ---: | ---: | ---: | ---: |
| MT-Bench 首轮 | 30.27 | 31.14 | +2.89% | 79 |
| 翻译 | 30.87 | 30.85 | −0.06% | 0 |
| 新闻摘要 | 27.91 | 29.10 | +4.24% | 91 |
| 开放问答 | 27.91 | 28.12 | +0.75% | 14 |
| 数学应用题 | 35.96 | 38.74 | +7.74% | 238 |
| 带材料问答 | 30.35 | 32.02 | +5.49% | 136 |
| HumanEval 代码补全 | 37.17 | 59.57 | +60.27% | 2,819 |
| 中文指令 | 26.13 | 26.68 | +2.13% | 185 |

**除 HumanEval 外的 56 题合并为 29.34 → 30.34 tok/s，只提升 3.43%。** 公开题原协议按 EOS 或 1,024 个输出 token 停止，8 道代码题中，两种配置各有 7 道跑到上限。回放计时覆盖完整续写，此前 HumanEval 的单元测试只取第一段函数补全。两种配置在 36/64 题上逐 token 一致，这些相同的 11,030 个输出 token 用时从 316.59 降至 251.94 秒。这个子集含 7 道代码题。[公开题计时入口](../../benchmarks/engine/bench_public.py) · [原评分程序](../../benchmarks/engine/score_public.py)

## 同日单并发基线与自适应 MTP

同一颗 GB10、同一 BF16 checkpoint `c202236235762e1c871ad0ccb60c8ee5ba337b9a`、相同的 64 份预分词输入、12 GiB KV 池和自然 EOS。各配置用独立进程串行跑一遍完整回放，保留所有输出和逐请求计时。单并发每次只提交一条，完成后补下一条。原生 vLLM V1 版本为 `0.24.0+092c4842.nv26.7.59534043`，开启原生两步 MTP 与 CUDA Graph。模型加载、分词和 HTTP 均在该计时范围之外。

| BF16 配置 | 原协议 64 题 tok/s | 除 HumanEval 外 56 题 tok/s | TTFT 中位数 ms | TPOT 中位数 ms | 64 题相对 vLLM 两步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| vLLM 原生两步 | 25.11 | 23.71 | 215.9 | 40.50 | 基线 |
| 原自研两步 | 31.34 | 29.34 | 93.2 | 31.60 | +24.80% |
| 自研两步，加历史提议 | 35.67 | 30.34 | 93.2 | 30.99 | +42.04% |
| 原自研自适应两到四步 | 35.74 | 31.90 | 93.0 | **28.91** | +42.31% |
| 自研自适应两到四步，加历史提议 | **37.64** | **32.10** | 93.7 | **28.91** | +49.88% |

两种自适应配置都使用引擎已有的策略。上一轮验证量充足且接受率达到 90% 时，最多做四步神经 MTP。组合模式再允许补六个历史提议。神经草稿预算高于表中 vLLM 的固定两步。相对原自研两步，组合在 64 题上快 **20.10%**，在余下 56 题上快 **9.41%**，其中数学题快 25.41%，中文指令快 5.96%，翻译快 2.12%。相对于已经打开历史提议的两步模式，单独再开自适应使 56 题吞吐提高 5.78%。组合共生成 23,812 个 token，执行 7,702 次目标步。与原自研逐 token 一致 34/64，与同日 vLLM 一致 27/64。

**以已有的自适应配置为基线，本轮新增历史提议的净变化为完整 64 题 +5.32%，去掉 HumanEval 后 +0.62%。** 原自适应版本来自修改前的 Git 快照，与组合的输出逐 token 匹配 35/64。在其余 56 题里，原本只打开自适应已经比固定两步快 8.74%。两种自适应配置的逐请求 TPOT 中位数四舍五入后同为 28.91 ms。完整回放每档各一轮，0.62% 应视作这次测量的小差异。

## 在函数写完时停止

用相同 8 道 HumanEval、相同权重和同一个热引擎，交替运行无历史提议和加 6 个历史提议的配置，各测两次。每次收到一组 token 就解码并检测 BigCode HumanEval 的停止字符串，遇到新顶层定义、注释等边界立即取消请求。耗时包含实时检测和最后一步已发生的投机计算。可见 token 数由实际交付的函数正文重新分词得到。计时后将函数与上游测试拼接，在独立 CPU 容器执行。[BigCode 的停止条件](https://github.com/bigcode-project/bigcode-evaluation-harness/blob/5f42b34d6e53db91abd7555a0dc8ef30a75bd7ef/bigcode_eval/tasks/humaneval.py#L52) · [实时候选检测与计时](../../benchmarks/engine/bench_code_stops.py)

| 单并发 BF16 | 8 个函数各轮合计用时 s | 每轮可见 token | 可见 tok/s | 单测通过 |
| --- | ---: | ---: | ---: | ---: |
| 原两步 MTP | 16.875 / 16.876 | 556 | 32.95 | 6/8 |
| 两步 MTP 加历史提议 | 16.590 / 16.586 | 556 | 33.52 | 6/8 |
| 既有自适应两到四步 | 14.092 / 14.093 | 566 | **40.16** | 6/8 |
| 自适应两到四步加历史提议 | 14.298 / 14.303 | 566 | 39.58 | 6/8 |

固定两步的两种配置交付的八份正文完全一致，5 题停在顶层注释、2 题停在新定义、1 题停在顶层 `if`。这时每轮只接受 14 个历史 token，增益降到 **1.73%**。旧协议下的 60.27% 主要描述生成函数之后长尾内容的速度。自适应两种配置之间的八份正文也完全相同，打开历史提议使可见吞吐**下降 1.46%**。跨深度比较，原两步与自适应加历史交付的正文有 7/8 份相同。

## 八道未参与原回放的公开题

从相同上游版本排除 public64 中的全部 ID 和题面哈希，在 8 类任务中各按固定哈希顺序选 1 题。每题自然 EOS、最多 192 个输出 token。在同一个引擎中完整预热两种路径，再交替 A/B、B/A 共四对。每种配置每轮都生成 1,261 个 token，各自的重复输出完全一致。两种路径之间有 6/8 条逐 token 相同。四对的吞吐增幅为 **7.30%、7.37%、7.30%、7.32%**，合并为 29.73 → 31.90 tok/s。这组仍采用自然 EOS 或输出预算作为停止条件。[选题与配对程序](../../benchmarks/engine/bench_suffix_holdout.py)

## 调试首个输出分歧

对一条 RAG 和一条中文指令重放相同的已交付前缀，截取真正发出首个分歧 token 的完整目标 logits。两处当步都是 3 行校验。RAG 第 47 个位置（从零计）的两个分数，旧路径为 22.75 和 22.625，新路径同为 22.625。中文指令第 70 个位置，旧路径也是 22.75 和 22.625，新路径同为 22.75。两种路径各自发出的都是当次目标 argmax。两组 hidden 的余弦相似度分别为 0.999965、0.999897，差异已经出现在输出头之前。其余首分歧位置逐题保存在结果中。这组实测未达到逐 token 完全相同的 RSI 验收门槛。[截取实际验证行的调试程序](../../benchmarks/engine/check_public_verifier.py)

在原协议的单并发回放后单独评分。上表五种配置的数学题均为 8/8，代码单测依次为 5/8、6/8、6/8、6/8、6/8，新闻 ROUGE-L F1 依次为 0.160、0.156、0.163、0.165、0.167。每项只有 8 个例子。原自研两步与前一日相同配置的 64 份回复逐 token 相同，吞吐相差 1.03%。

完整 GPU 与集成测试 16 项通过。Compute Sanitizer 的设备内存检查覆盖 9 位置 GDN 验证的全接受及部分提交，以及跨页因果注意力，两个用例通过，设备内存错误为 0。初次打开全部 API 报告时，Python CUDA 绑定探测主机驱动 API 13.0 以上的符号会返回 `CUDA_ERROR_INVALID_VALUE`，GPU 端 cuBLAS 参考在插桩下也无法初始化。最终以 CPU 计算独立的注意力参考，在 CUDA 13.3 工具中关闭 API 报错收集，检查自研 GPU kernel 的设备访存。两份原始 API 诊断与最终 memcheck 日志都已保存。[状态与注意力测试](../../tests/test_hybrid.py) · [引擎回归测试](../../tests/test_engine.py)

引擎基线是 `deccdac`，历史提议实现是 `2b4c18f`。汇总中保存了引擎及测试的 Git 版本、源码哈希、模型版本和容器 ID。压缩包中包含逐请求 token 与计时、配对消融、三个形状的 NCU 报告和 CSV，以及评分与排错日志。[机器可读汇总](results/qwen35-public-single-gb10.json) · [原始数据归档](results/qwen35-public-single-raw-gb10.tar.gz)

## 复现

使用 README 的模型与 CUDA 扩展环境。以下命令在仓库根执行，`$SNAP` 指模型快照，`$EXT` 指构建的扩展，`$TASKS` 指公开 64 题 JSONL。`$ORIGINALS` 存放三份经过清单 SHA-256 校验的上游文件。在单进程 vLLM V1 环境下设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0`。历史基线的引擎源码可用 `git archive` 从 `deccdac` 导出，再通过 `PYTHONPATH` 与本轮 benchmark 配合。模型加载、JIT 和 warmup 时间在吞吐计时之外。[运行环境](../../README.md) · [题库清单](../../benchmarks/engine/workloads/public_tasks_64.json)

~~~bash
pub=(--model "$SNAP" --tasks "$TASKS" --kv-cache-gib 12)
bf2=(--engine native --extension "$EXT" --mtp 2 --defer-gdn --draft-vocab-prefix 32768)
bench=benchmarks/engine/bench_public.py
python3 "$bench" "${pub[@]}" "${bf2[@]}" --max-seqs 16 --sweeps 8 16 16 8 --output capacity.json
python3 "$bench" "${pub[@]}" "${bf2[@]}" --sweeps 1 --output base.json
python3 "$bench" "${pub[@]}" "${bf2[@]}" --sweeps 1 --suffix-draft-tokens 6 --output suffix.json
python3 "$bench" "${pub[@]}" --engine vllm --mtp 2 --sweeps 1 --output vllm.json
python3 "$bench" "${pub[@]}" --engine native --extension "$EXT" --mtp 4 --adaptive-mtp \
  --defer-gdn --draft-vocab-prefix 32768 --suffix-draft-tokens 6 --sweeps 1 --output adaptive.json
python3 "$bench" "${pub[@]}" --engine native --extension "$EXT" --mtp 4 --adaptive-mtp \
  --defer-gdn --draft-vocab-prefix 32768 --sweeps 1 --output adaptive-base.json
python3 benchmarks/engine/compare_public_runs.py base.json suffix.json --output comparison.json
~~~

Nsight Systems 需开启 CUDA Graph 节点跟踪。要复现长回复窗口，给同一采样程序加 `--late-task alignbench/652 --after-output 512 --steps 16`。投影计数器的三档输入依次取 3、24、48 行。

~~~bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o public-decode \
  python3 benchmarks/engine/profile_public.py "${pub[@]}" "${bf2[@]}" --output ranges.json
nsys export --type sqlite --output public.sqlite public-decode.nsys-rep
python3 benchmarks/engine/analyze_cpu_trace.py public.sqlite --output timeline.json
ncu --profile-from-start off --clock-control none --cache-control none \
  --metrics gpu__time_duration.sum,lts__t_sectors_op_read_lookup_miss.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed \
  -o gate3 python3 benchmarks/kernels/bench_fp8_linear.py --model "$SNAP" --profile --profile-rows 3
~~~

`bench_suffix_holdout.py` 的 `--source-dir "$ORIGINALS" --pairs 4 --max-output 192` 可复现独立八题的配对测试。对 HumanEval 函数边界实验，向 `bench_code_stops.py` 传入 `prepare_public_tasks.py --with-references` 生成的 `--tasks`、相同的引擎参数和 `--suffix-draft-tokens 6 --pairs 2 --output stops.json --code-cases programs.json`。导出的程序在独立 CPU 容器使用 `check_public_code.py` 执行测试。[配对基准](../../benchmarks/engine/bench_suffix_holdout.py) · [函数边界基准](../../benchmarks/engine/bench_code_stops.py) · [离线代码评分](../../benchmarks/engine/check_public_code.py)
