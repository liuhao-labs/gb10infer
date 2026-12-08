# 单卡 GB10 上的 Qwen 推理引擎优化复盘

实验记录覆盖 2026 年 12 月 1 日至 7 日。硬件为单颗 NVIDIA GB10，引擎为本仓库的 `gb10infer`。

## 面试时怎么讲

> 我们为单颗 GB10 写了一个 Qwen 文本推理引擎，自己控制请求调度、缓存和多 token 预测（MTP）的验证过程。9B 的时间线显示，CPU 在等 GPU，而一次完整的 BF16 草稿输出投影要读约 2 GB 权重。我们让草稿只给候选词打分，让目标模型继续用完整词表验证。到了 Qwen3.5-35B，又把残差归一化和共享专家门控分别融合，并用同样开四步 MTP 的 vLLM 对测。换到 Qwen4 后，我们在 CPU 线程上测到了嵌入表随机读取造成的缺页等待。按本批请求提前取页，常驻服务的八并发吞吐从 90.59 提到 179.73 t/s。

## 我们怎样测一次优化

1. **先从用户端计时。** 两个 35B 模型的日常实验用同一组 8 道 ShareGPT 首轮提问，分别按各自的聊天模板分词。比较同一模型时，两端收到相同的输入 token，每题贪心输出 256 token。C1 逐题提交，C8 同时提交八题。端到端输出 t/s 用全部输出 token 除以整批 HTTP 墙钟时间，包含排队、提示词预填充（prefill）、解码和流式返回。首 token 延迟另记。9B 早期的自然 EOS 回放在对应实验中注明。[冻结题单](../../benchmarks/engine/workloads/sharegpt_1000.json) · [HTTP 回放客户端](../../benchmarks/engine/bench_tensorfold.py)
2. **沿慢请求找到具体操作。** 先用 Nsight Systems 看 CPU 提交、等待与 GPU 执行是否重叠，再用 CUDA event 拆开目标前向、目标输出头、草稿前向和选词。一轮验证既要看花了多少毫秒，也要看实际交付了几个 token。怀疑权重读取受限时，用相同权重和验证行数做微基准，再用 Nsight Compute 查 L2 读缺失。测 MoE 时还要回放真实专家 ID，路由到的专家数会直接改变读多少权重。[阶段探针](../../benchmarks/engine/profile_qwen4.py) · [硬件计数与实际路由](gb10-qwen4-profile-guide.md)
3. **把速度和输出一起验。** Qwen3.5-35B 的融合实验在同一引擎上逐项开启改动，按正序、反序测父版和候选，再与独立启动的 vLLM 比较。固定前缀检查两端在相同上下文下会选哪个词，整条回放检查早期差异会不会沿续写扩散，数学题另按最终答案评分。长上下文用单独冻结的长输入题回放。[35B 精度核验](gb10-moe35-gptq.md#输出核验与重复回放) · [长输入题单](../../benchmarks/engine/workloads/sharegpt_long.json)

## 12 月 1 日，从算子融合做到 Qwen3.5-9B 独立引擎

最初在 vLLM 里替换 CUDA 算子，随后实现独立的 `step()`。每步先安排在途请求解码，再用剩余 token 预算处理新请求的 prefill 块。全注意力按页保存 KV，Gated DeltaNet（GDN）按请求保存卷积和递归状态。以四步 MTP 为例，单请求最多提出 4 个草稿 token，目标模型一次前向计算上一个输出和草稿共 5 个位置。遇到第一个分歧就交付目标模型选出的 token，后续草稿作废，缓存只提交已消费前缀对应的状态。矩阵乘和分页注意力继续复用 PyTorch、FlashInfer，自研代码能决定每轮算哪些行、写回哪些状态。[调度与验证](../../src/gb10infer/engine.py) · [缓存](../../src/gb10infer/cache.py) · [独立引擎实验](gb10-native-engine.md)

| 问题 | 做了什么，测到了什么 | 证据 |
| --- | --- | --- |
| 手写 CUDA 和内联 PTX 值多少？ | 在 512 行 RMSNorm 上，重复用同一组缓冲，手写对 FlashInfer 的速度比是 1.20×，轮换 128 MiB 缓冲后是 1.02×。MTP 归一化与拼接的 PTX 版和 CUDA intrinsic 版生成相同的 SASS。早期单进程 vLLM eager 的 8 路成对实验中，只融合 MTP 输入增益 0.21%，加上主干残差归一化为 3.26%。曾因手写规约改变贪心输出而保留 ATen 的均值规约顺序。 | [缓存对照](gb10-qwen35-inference.md) · [实现与 SASS、整引擎配对测量](gb10-mtp-fusion.md) |
| 拿到调度和缓存布局后，能多融合什么？ | 一个 Triton 内核读取打包好的 Q/K/V 投影，完成 Q/K 归一化、部分维度的旋转位置编码（RoPE），把 K/V 直接写到对应物理页。8 个 token 复用同一投影缓冲时，这段从 9.29 降到 1.63 µs。这是单算子计时。 | [融合代码](../../src/gb10infer/ops.py) · [算子形状、输出核验与计时](gb10-native-engine.md#新增融合的收益与验证) |
| 长 prompt 进来，其他请求会怎样？ | 独立引擎对全注意力使用分页 KV，对 Gated DeltaNet（GDN）维护每请求的递归状态。关闭 MTP，在四条解码请求中途插入一条 8,192-token 输入。将 prefill 块从 8,192 减到 256，在途请求最长停顿从 2.372 s 降至 0.124 s，新长请求首 token 从 2.372 s 增至 3.898 s。 | [注入实验与调度参数](gb10-native-engine.md) |
| 调度器值得用 C++ 重写吗？ | 冻结的 8 路短混合请求里，18 次 Python 调度共 0.095 ms。用 Python 和 C++ 分别提交同一张验证图，含同步的单次完成时间为 68.078 和 68.063 ms。这个对照只改了图提交循环，Go、Rust 和整套服务的重写收益仍未测量。 | [CPU、GPU 时间线及同图实验](gb10-fusion-cpu.md) |
| 专属 MTP 的收益来自哪一步？ | 目标验证保留全部 248,320 个词。草稿只对前 32,768 个词和每请求 842 个尾部候选打分。把上一轮已接受的 GDN 轨迹留到下一次目标前向提交。在同一组 8 路短混合提示上，基线、只融合 GDN、再加缩词表依次为 140.79、141.89、156.33 tok/s。草稿接受率从 73.2% 降至 64.6%，每步省下的投影时间仍足以覆盖额外验证。 | [逐轮数据与单项消融](gb10-fusion-cpu.md) · [前后两份 trace](results/traces/) |
| 再提速时牺牲了什么？ | 混合 8 路的 GPU 矩阵乘覆盖生成墙钟的 93.84%。Nsight Compute 测第 0 层 gate/up 投影，BF16 改为 FP8 后，L2 读缺失从 201.43 MB 降至 100.76 MB。目标与草稿投影都量化时，公开题 8 路为 290.47 tok/s。在固定的 469 个前缀上，目标 top-1 与 BF16 匹配 459 个。 | [投影采样与精度核验](gb10-projection-profile.md) · [原始 NCU 报告](results/traces/qwen35-gate-up-gb10.ncu-rep) |

**公开题的比较口径。** 基线是原生 vLLM V1 `0.24.0+092c4842.nv26.7.59534043`。两端使用相同的 BF16 权重、预分词输入和 12 GiB KV 池，开启 CUDA Graph。8 类任务共 64 题，两轮离线回放保持最多 8 个请求在途，完成一条就补一条。遇到 EOS 即停，单题最多输出 1,024 token。机器上另有服务驻留，GPU 频率未锁。[选题和冻结请求](gb10-public-workloads.md)

两端固定两步 MTP 时，自研为 182.93 t/s，vLLM 为 164.00 t/s，提升 11.54%，首 token 延迟中位数从 228 降到 106 ms。关闭 MTP 后两端分别为 87.55、89.88 t/s。两步首轮有 31/64 条输出与 vLLM 逐 token 一致。数学两端各答对 8/8，HumanEval 各通过 6/8。单独成批测中文指令时，自研慢 7.14%。数字续写只作高接受率控制组。[逐项结果与复现命令](gb10-public64-results.md)

## 12 月 2 日，用真实请求选择 9B 的 MTP 深度

真实题目的单并发解码窗口里，矩阵乘占墙钟 93.33%，每步目标主干和全词表输出头合计约 72 ms。实现 `2b4c18f` 在两步 MTP 后用本请求的历史继续提议，完整公开题上将目标步数从 9,793 降至 8,488。排除 HumanEval 后，其余 56 题的吞吐由 29.34 提到 30.34 tok/s。再启用已有的两到四步自适应 MTP，这 56 题达到 32.10 tok/s，比原两步快 9.41%。补测修改前的自适应版本已有 31.90 tok/s，因而历史提议在这条已有路径上的净变化只有 +0.62%。旧 HumanEval 协议允许函数结束后一直续写，代码组看似快了 60.27%。改用实时函数边界后，两种配置交付相同的 8 份正文，增益为 1.73%。同轮将 8 并发增到 16，系统吞吐继续提高 51.02%。[单并发复盘与原始记录](gb10-public-single.md)

同日，提交 `1ba1e59` 将日常单并发回归固定为 8 条 ShareGPT 首轮请求。两步对照归档在 `ef58f0a`，两边均用 BF16、固定两步 MTP 时，自研的输出吞吐比 vLLM 高 25.30%。只在自研切换到自适应两到四步后，相对自研两步再提高 7.88%。固定四步对照归档在 `745bb45`，自研与 vLLM 分别达到 34.66、23.78 tok/s，同深度相差 45.71%。在自研中把四个草稿的目标验证也切换到自适应配置使用的分页路径，固定四步为 34.46 tok/s，比自适应的 32.63 高 5.62%，首 token 中位数增加 7.31 ms。每档各测一轮，1,000 条留作最终评估。[各配置计时与逐请求输出](../../README.md#验证与-rsi-迭代)

提交 `cfb4270` 将 BF16 固定四步、32,768 词草稿前缀和延迟 GDN 提交设为自研默认配置，vLLM 对照也固定四步。自研省略 MTP 相关参数重放这 8 条 ShareGPT 请求，生成 6,499 个 token，8/8 条与显式四步的自研基线逐 token 完全相同。复跑吞吐为 34.58 输出 tok/s，原基线为 34.66。[自研显式四步基线](results/qwen35-sharegpt-quick8-native-mtp4-gb10.json) · [自研默认四步复跑原始记录](results/qwen35-sharegpt-quick8-native-mtp4-default-gb10.json) · [vLLM 四步基线](results/qwen35-sharegpt-quick8-vllm-mtp4-gb10.json)

长输入测试 `b2b00a8` 从同一 ShareGPT 版本按实际分词长度冻结了 5 条完整请求。两边固定四步，各测两轮，包含 prefill 的输出吞吐自研比 vLLM 高 45.03%。考虑到自然 EOS 时回答长度可能不同，回放还计时到相同的第 64 个 token，五档均缩短 30.20%–32.77%。60,012-token 输入上两边均输出 1,024 token，整条由 99.14 秒降至 67.35 秒。[长请求计时与原始输出](gb10-sharegpt-long.md)

## 12 月 2 日，量化 9B 每轮重复读取的权重

量化原型 `3bb3da3` 在固定四步 MTP 下只压缩目标的 32 层 MLP，用同样 8 条 ShareGPT 请求同时入队。W4A16 把权重压到 4 bit，激活保持 BF16。自研总输出从 175.59 提至 269.26 t/s（+53.34%），动态 W4A4 达到 240.71 t/s。40 行验证的 gate/up 上 W4A16 更快，256 行 prefill 时 W4A4 更快。W4A16 的固定前缀目标 top-1 匹配 441/469，实际任务质量还需独立评估。[原型、社区内核和精度记录](gb10-nvfp4-mlp.md)

补测 `33f6a18` 将相同 NVFP4 权重导出给 vLLM 原生 ModelOpt 加载器，并用 32 条独立请求校准 W4A4 的全局激活尺度。在相同四步 MTP 的 8 并发基准上，vLLM W4A16 为 165.47 t/s（Marlin），W4A4 为 177.46 t/s（FlashInfer CUTLASS）。自研的同精度、同尺度对照分别高 62.72% 和 35.61%。[加载核验、原始记录与命令](gb10-nvfp4-mlp.md#vllm-的同精度对照)

W4A16 与 W4A4 checkpoint 实际使用相同的 36 个权重文件，校准 scales 也包含在每层 NVFP4 文件里。固定 12 GiB KV 的 8 并发回放中，vLLM 两种格式的 peak reserved 分别为 23.285、23.273 GiB，自研为 23.603、23.740 GiB。本轮量化范围只覆盖 MLP，因此全模型文件体积从 BF16 的 17.98 GiB 降至两种格式相同的 11.51 GiB。[allocator 计数与权重文件核验](results/qwen35-nvfp4-memory-c8-gb10.tar.gz)

后续量化优化采用 W4A16，从主干 32 层 MLP 使用 NVFP4 权重、BF16 激活的配置（`--mlp-nvfp4 w4a16`）继续迭代。8 并发的量化基线沿用上述固定四步 MTP 的 ShareGPT 实测。[配置与测速口径](gb10-nvfp4-mlp.md)

`f16b2d2` 在 Nsight 定位到四次草稿前向与选词合计占每个目标步 14.57 ms 后，把草稿的 FC、attention 与 MLP 投影和连续词表前缀也改为 W4A16，目标全词表验证保留 BF16 输出头。草稿阶段降至 5.41 ms。在同一批 8 条 ShareGPT 自然结束请求上，父版本 `c038cbe` 同机复测为 272.12 t/s，新版为 308.38 t/s（+13.33%）。固定每题 256 个输出 token 时，8 并发提高 13.99%，单并发提高 17.38%。469 个相同前缀位置的目标 logits 逐位一致，长回复跨版本有 0/8 条全文逐 token 相同，草稿接受率下降 1.38 个百分点。草稿量化通过 `--mtp-w4a16` 显式启用。[Nsight、逐请求结果和复现命令](gb10-nvfp4-mlp.md#四步-mtp-草稿的-w4a16-优化)

同机跑 TensorFold 社区配方的 8 条冻结 ShareGPT 回放，按 256 个新 token 比较时，树式 DFlash 在单并发、8 并发分别为 132.66、393.35 t/s。恢复自然结束后，默认 MTP 的两轮合计 347.32 t/s，树式 DFlash 为 320.86 t/s。同一输入、量化目标和停止条件下，四种投机配置在每题都复现了 TensorFold 自身的普通解码输出。[固定配方、口径和逐请求核验](gb10-tensorfold-sharegpt.md)

## 12 月 3 日的 W4A16 单并发定位

在版本 `8b64cfb` 的预热服务上，8 条 ShareGPT 各输出 256 token，单并发为 **59.84 t/s**。流式稳态解码的 SMs Active 达到 93.78%，Tensor Active 只有 3.66%。按 96 轮目标验证的时间线，矩阵乘占墙钟 89.85%。每轮 48.71 ms 中，仍用 BF16 的 GDN 和注意力输入输出投影占 19.04 ms，全词表输出头另占 8.86 ms。输出头单算子的 L2 读缺失约 2.036 GB，与其 2.034 GB 权重相当。另采到的在线 Codex 长请求主要在做 prefill，37.52 s 内处理了 80,821 个输入 token。两类负载分别适合验证投影减流量和跨请求前缀复用的收益。[分阶段诊断、原始 trace 与复算步骤](gb10-w4a16-single-profile.md)

实现 `fcc500e` 将 24 层目标 GDN 的输入投影做成可选 W4A16。四步 MTP 的 5 行验证中，这组投影从 10.27 降到 3.11 ms，目标主干前向从 32.89 降到 25.50 ms/轮。成对回放 8 条 ShareGPT、每题 256 个输出 token，单并发 **61.32 → 72.94 t/s（+18.95%）**，8 并发 **331.70 → 374.39 t/s（+12.87%）**。代价是目标输出会变化，512 行投影也更慢。469 个固定位置的目标 top-1 与 BF16 匹配数由 441 变为 445，8 道有标准答案的数学题两版均答对 8 道。新启动的流式聊天服务采用该选项。[分形状计时、精度与原始数据](gb10-gdn-input-w4a16.md)

在 `31b882c` 上继续做 W4A16 范围消融。新增量化 40 个主干投影、保留 BF16 目标输出头，单并发从 72.67 提到 88.49 t/s，8 并发从 359.97 提到 449.36 t/s。连同输出头都量化时，两档为 108.15、498.62 t/s，8 条请求同时做大量 prefill 时的输入吞吐只提高 2.02%，与 BF16 匹配的目标 top-1 由 445/469 降到 430/469。这是扩大量化范围的实验配置。词嵌入另做了同数值对照，直接查压缩表或先展开到 BF16 再查，单并发仅相差 0.29%，单表可少占 1.46 GB。[吞吐、精度、词嵌入对照和 Nsight 热点](gb10-quant-scope.md)

## 12 月 3 日接入 35B-A3B 四比特 MoE

从 `4889d8b` 的 9B 引擎出发，`7a4f18b` 接入官方 `Qwen3.5-35B-A3B-GPTQ-Int4`。调度器沿用分块 prefill 和固定四步 MTP，主干的 40 层各有 256 个路由专家，每个 token 选 8 个，另算一个 BF16 共享专家。加载时把 GPTQ INT4 权重重排为 Marlin 使用的布局，前向复用 vLLM 的专家矩阵乘内核。开发中发现，同样的专家 ID 和概率，专家内 token 行序仍会影响输出。固定行序后，相同前缀的两次自研回放从 1,008/1,036 个位置 top-1 一致提高到 1,036/1,036。针对 2 个 KV 头的 379-token 请求另修复了 FlashInfer 工作区溢出。[专家权重与行序实现](../../src/gb10infer/moe.py) · [单层核验](../../tests/test_moe35.py)

第一处融合把 2,048 维残差加法和 RMSNorm 放进一次 Triton 调用。第二处将共享专家门控的 sigmoid、乘法以及与路由专家结果相加合并为一次启动，保留中间两次 BF16 舍入。下表是同一批短题的端到端输出吞吐。前三行在同一个自研引擎上逐项开启改动，末两行分别检查草稿验证的收益和完整引擎相对 vLLM 的表现。[残差归一化代码](../../src/gb10infer/ops.py) · [专家门控代码](../../src/gb10infer/moe.py) · [原始计时](results/qwen35-35b-a3b-gptq-gb10.tar.gz)

| 同一 GPTQ-Int4 检查点 | C1 输出 t/s | C8 合计输出 t/s |
| --- | ---: | ---: |
| 自研四步 MTP，关闭这两项融合 | 82.14 | 240.97 |
| 开启残差归一化融合 | 86.60 | 242.65 |
| 再开启共享专家门控融合 | **87.09** | **251.51** |
| 自研保留两项融合，关闭 MTP | 43.07 | 181.13 |
| vLLM 原生四步 MTP | 57.53 | 226.31 |

两项融合合计给自研增加 **6.02% / 4.37%**（C1 / C8）。最终整套引擎相对 vLLM 的优势是 **51.37% / 11.13%**。C8 的未融合配置两轮为 221.93 和 263.58 t/s，融合后为 254.98 和 248.13 t/s，动态准入与专家分组会影响小样本计时。vLLM 最初用 1 GiB 混合缓存时八路中常有请求排队，加到 5 GiB 后两轮峰值都有 8 条同时执行、零抢占，表中采用后者。自研 KV 池约 1 GiB。相同前缀上自研与 vLLM 的目标 top-1 匹配 1,001/1,036，自研另做的 8 道数学题答对 8 道。[吞吐与精度](gb10-moe35-gptq.md) · [逐项汇总](results/qwen35-35b-a3b-gptq-gb10.json)

在 12 轮稳态验证中，C1 每层平均访问 23.1 个不同专家，稠密矩阵乘占验证轮墙钟的 56.8%。C8 每层平均访问 119.8 个不同专家，INT4 路由专家矩阵乘占墙钟的 40.9%。实际访问的专家数解释了为什么同一份模型在两档并发上有不同热点。[35B 分阶段剖析与路由采样](gb10-moe35-gptq.md#稳态瓶颈)

12 月 4 日在同一实现上补测显存和 vLLM 普通解码。自研主干与 MTP 的常驻权重合计 21.60 GiB，含约 1 GiB KV 的四步 MTP 生成进程在单并发和八并发分别采到 24.01 和 24.03 GiB。vLLM 关闭 MTP、使用 5 GiB KV 池时，两档吞吐为 38.08 和 196.09 t/s，均采到 26.05 GiB。[显存口径与同日四步对照](gb10-moe35-gptq.md#显存占用与-vllm-普通解码)

## 12 月 4 日切换至 Qwen4-35B-A3B

实现 `b5ac44f` 接入 Qwen4 的四路残差、稀疏注意力、原生 MTP 和映射到文件的 FP8 n-gram 表。主干和草稿的路由专家直接运行分组大小 32 的 INT4 权重。按照新分词器重放 8 条 ShareGPT，自研 C1/C8 为 **44.04/103.59 t/s**，相同四步深度的 vLLM 为 **40.33/166.59 t/s**。自研八并发时推理进程采样峰值 25.70 GiB。以相同输入前缀核对，两端目标 top-1 重合 983/1,124，自研在另外 8 道数学题答对 8 道。这些数字来自相同的量化检查点。[量化范围、同机对照与原始记录](gb10-qwen4-w4a16.md)

## 12 月 4 日优化 Qwen4 的查表与长上下文

**先排查 CUDA Graph。** 扩大图覆盖并融合四路残差后，一个 C8 窗口中回退到 eager 的目标前向从 78 次降到 21 次，但同一查表路径上 C8 从 105.12 降到 101.98 t/s。这项改动被撤回。我们给 CPU 查表线程加了墙钟计时和缺页计数，定位到按文件映射读取的 19.07 GiB n-gram 嵌入表（PLE）。[图覆盖消融与缺页计数](gb10-qwen4-ple-qsa.md#未采用的候选)

**短请求按批预取嵌入表文件页。** 每个 token 只需读 16 行，每行 128 字节，但离散的行可能分属不同的 OS 页。实现 `033c180` 用本批 token 的哈希先算出页号，包含跨页行的第二页，去重后逐页发出 `MADV_WILLNEED`，再按原顺序取数。控制文件冷页、先生成至少 80 token 再测 12 轮时，C8 每轮主缺页由 292.6 次降到 0.5 次，查表耗时从 **102.12 降到 3.18 ms**。这些短请求走稠密注意力。另在保留自然文件缓存的常驻服务复测，两轮合并的 C1 从 **45.16 到 56.97 t/s（+26.2%）**，C8 从 **90.59 到 179.73 t/s（+98.4%）**，两处百分比的分母都是同机旧服务。历史四步 vLLM 的 40.33 / 166.59 t/s 来自前一轮 8,192 上下文对照，这次常驻服务的上下文为 47,648。[预取实现](../../src/gb10infer/qwen4.py) · [缺页、端口实测与历史对照](results/qwen4-ple-qsa-gb10.json)

**长请求减少稀疏注意力的数据搬运。** 历史超过 2,048 token 后，Qwen 稀疏注意力（QSA）需要按查询选历史块。我们用一个 Triton 内核按物理页收集 K/V，直接写成后续 FP32 批量矩阵乘所需布局，去掉单独的转换和转置。曾试过更快的分段 softmax，在长题固定前缀上只复现了父版 1,784/2,126 个 top-1，因此弃用。正式实现还保留单行查询的交错步长，以复现 cuBLAS 的归约顺序。4,111-token 长题紧接着复跑时，首 token 从 **7.09 s 降到 4.21 s**，含 prefill 的输出吞吐从 **7.43 到 11.42 t/s**。长题跨阈值后的 2,126 个固定位置与父版 top-1 全部一致，64 个续写 token 也一致。[QSA 实现](../../src/gb10infer/qwen4_ops.py) · [单层计时与长题回放](gb10-qwen4-ple-qsa.md#长请求与精度)

## 优化后，GPU 时间花在哪里

对 `033c180` 重采 Nsight，C1 的 BF16 稠密矩阵乘每轮 26.21 ms，占该窗口 GPU kernel 累计时间的 68.5%，其中单测全词表头的 L2 读缺失为 1,018.18 MB，接近 1,017.12 MB 的逻辑权重。C8 的 INT4 路由专家矩阵乘每轮 37.12 ms，占 GPU kernel 累计时间的 46.0%。4,111-token 长题另有一条热点，后 2,063 个输入 token 的 prefill 共 3.24 秒，其中 QSA 注意力调用耗时 2.23 秒。这三种场景各有可复算的采样窗口。[CPU/GPU 时间线与 NCU 计数](gb10-qwen4-profile-guide.md) · [原始报告](results/qwen4-bottlenecks-gb10.tar.gz)

![Qwen4 一轮验证的实测时间线。上下两幅图分别是 C1 和 C8，横轴均为毫秒。](results/qwen4-decode-timeline-gb10.png)

## 12 月 5 日，自动优化工作流给出了什么结果

前面的上线版本来自逐项剖析与消融。随后才接入 RSI 工作流，让 Codex 在独立 Git 目录里改引擎，监督程序在同一张卡上启动 vLLM 与候选，记录 token IDs、端到端吞吐和 MTP 验证计数。日常用 8 题开发，留下独立的 992 题做最终验收。首轮 Qwen4 候选 `f2abfd5` 从项目提交 `45e0394` 开始，把 MTP 草稿从 32,768 词前缀加尾部候选改为全词表。[编码与评测入口](../../tools/rsi.py) · [被测候选源码与逐请求输出](results/qwen4-rsi-gb10.tar.gz)

同一检查点、8,192 上下文、四步 MTP、每题输出 256 token，每档各测三次。候选与当轮 vLLM 的 **C1 为 41.78 对 40.79 t/s（+2.42%），C8 为 135.22 对 155.42 t/s（−13.00%）**。C1 两端的单轮区间有重叠。48 次计时请求中，47 次的完整输出序列不匹配，按预先登记的规则淘汰候选。vLLM 自己在全部 16 个“题目 × 并发”组合中也出现了三次输出不完全相同的情况。下一次实验预先登记重复输出的共同前缀检查，整条输出仍留存以供质量评估。上述 992 题尚无最终成绩。[首轮裁决和基线重复性](results/qwen4-rsi-gb10.json) · [评测与验收规则](inference-engine-rsi.md)

## 12 月 5 日，加速四步 MTP 的草稿选词

在 `a0562bb` 上，每次选草稿都要给词表前 32,768 行做 BF16 投影。一轮验证要选四次草稿。新版本 `11aaf4b` 在加载时为这部分权重生成 NVFP4 副本，用 Marlin 算出近似分数，保留分数最高的 16 个词。再加上词表尾部原有的 842 个候选，一起用原始 BF16 权重重算分数。目标模型用全部 248,320 个词验证每个草稿。默认聊天命令已开启 `--mtp-w4a16`。直接运行引擎时可省略这个参数，复现原来的草稿选词。[Qwen4 草稿与验证头](../../src/gb10infer/qwen4.py) · [候选重排](../../src/gb10infer/ops.py)

在同一个已加载模型的进程里交替切换两种选词方式，用 8 条 ShareGPT 请求做三轮流式回放。每题固定生成 256 token，greedy，合计 1,124 个输入 token。吞吐以全部输出 token 除以各轮端到端总墙钟，首 token 延迟为各次请求的中位数。两套配置均使用 47,648 上下文、256-token prefill 分块和 512-token 调度预算。逐轮记录另外两个驻留服务的活动计数。

| 并发 | 旧版输出 t/s | 新版输出 t/s | 吞吐变化 | 首 token 延迟，旧版 → 新版 |
| --- | ---: | ---: | ---: | ---: |
| 单并发 | 58.06 | 59.75 | +2.91% | 80.20 → 78.92 ms |
| 八并发合计 | 182.98 | 194.18 | +6.12% | 280.40 → 273.57 ms |

单并发三轮中，新版为 59.65–59.82 t/s，旧版为 58.03–58.08 t/s。八并发动态入批的逐轮结果有重叠，新版为 184.46–201.66 t/s，旧版为 172.75–188.77 t/s。把八条请求固定为同批进入引擎，再交替测两轮，吞吐从 **186.27 提到 189.75 t/s（+1.87%）**。换用另外 8 道公开题，涵盖对话、翻译、摘要、问答、数学、检索、代码和中文，每题生成 128 token。三轮合计 C1 从 54.04 到 54.06 t/s（+0.03%），C8 从 149.45 到 152.65 t/s（+2.14%）。这组题的 C8 首 token 延迟从 389.51 升到 492.46 ms，C1 从 86.37 升到 87.48 ms。独立的 992 条 ShareGPT 仍留作最终验收。[逐轮计时、题目 ID 与接受数](results/qwen4-mtp-shortlist-gb10.json)

CUDA Events 记录了生成至少 64 个 token 后的连续 24 轮解码。每轮四次草稿选词合计耗时，C1 从 **2.82 降到 1.47 ms**，C8 从 **3.15 降到 1.90 ms**。同一窗口两版的接受数相同，C1 均为 40/96，C8 均为 249/768。新版目标主干每轮仍需 28.95/73.27 ms（C1/C8），全词表验证头另需 4.37/4.74 ms。也试过把目标模型部分稠密投影压成 INT8，扩大量化范围后单轮筛选跑到 69.86/196.98 t/s，但只有 316/328 个固定续写位置复现原版 top-1，于是保留 BF16 目标投影。[算子样本、试验配置与分阶段计时](results/qwen4-mtp-shortlist-gb10.tar.gz)

逐 token 核对时，新旧版在固定的 1,124 个输入位置和 328 个续写位置上给出相同的目标 top-1。单并发 HTTP 三轮 24/24 条完整输出一致。固定八条同时入批的两轮回放，每轮 8/8 条的 256 个输出 token 也完全一致。开放 HTTP 动态入批后，新旧版三对回放分别是 1/8、0/8、0/8 条完整序列相同。旧版自身三轮两两比较也均为 0/8，vLLM 的两轮同样为 0/8。动态回放用于测服务吞吐，逐 token 的受控结论来自固定批次。这是手动启用的聊天优化，本轮结果未达到 RSI 自动晋级所要求的逐题匹配和各档最慢轮超出旧版最快轮 3% 的条件。[RSI 自动验收规则](inference-engine-rsi.md) · [本轮原始输出](results/qwen4-mtp-shortlist-gb10.tar.gz)

重新启动默认聊天服务后，直接对 `127.0.0.1:18240` 和同卡单独运行的 vLLM 各做两轮相同的 ShareGPT 测量。双方用了相同的检查点、上下文上限、分块预算和四步 MTP。vLLM 版本为 `0.1.dev26393+gf247de72b`，开启原生 MTP 的索引共享，KV 分配 5 GiB，自研使用 2,978 个分页缓存块。两者依各自的调度器运行。聊天服务的 C1/C8 分别为 **56.62/196.62 t/s**，vLLM 为 **41.58/170.46 t/s**，自研分别领先 **36.19%/15.35%**。[服务启动参数、原始回放与复算脚本](results/qwen4-mtp-shortlist-gb10.tar.gz)

### 当前权重精度和四步 MTP 的带宽上限

在 `11aaf4b` 上重放这 8 条 ShareGPT，两档均输入 1,124 个 token、输出 2,048 个 token。C1 逐条处理，C8 同时提交并让已完成的请求自然退出。一次正常运行记录每轮耗时，另一次在 CUDA Graph 内记录每层实际选中的专家以及草稿头重排的词表行。两次的逐题输出哈希、逐轮提交和接受计数完全一致。用各轮实际访问的矩阵大小估算权重读取量，再按 GB10 的标称统一内存带宽 **273 GB/s** 计算。GB 和 GB/s 均为十进制。[NVIDIA GB10 规格](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) · [权重大小、轮数与吞吐汇总](results/qwen4-bandwidth-bound-gb10.json)

| 8 题完整回放 | 引擎内实测输出 t/s | 每轮权重读取估算 | 每轮实际输出 | 算子各读一次的带宽上限 | 假设同轮重复权重全部命中缓存 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 | 58.22 | 6.915 GB | 2.357 token | **93.04 t/s** | **99.72 t/s** |
| C8 合计 | 185.91 | 12.912 GB | 15.170 token | **320.75 t/s** | **338.69 t/s** |

以完整 C8 为例，135 轮输出 2,048 个 token。平均每轮从目标稠密矩阵和词表头读 4.604 GB，从 40 层的路由专家读 7.280 GB，其余 1.028 GB 来自草稿前向和选词。每个路由专家的 `gate/up/down` 共 3,145,728 个权重，INT4 加每 32 个权重一个 BF16 scale 合计 1,769,472 字节。批内每层选中同一专家的多行合并计一次。每轮只花权重传输时间时，计算式为 `(2048 / 135) × 273 / 12.912 ≈ 320.75 t/s`。C1 的目标稠密矩阵约占完整回放权重流量的 66.5%，C8 的目标路由专家约占 56.4%。[逐轮路由、权重清单与复算脚本](results/qwen4-bandwidth-bound-gb10.tar.gz)

上表采用两种缓存假设。第一种让每次算子调用从内存读取一份所需权重。最后一列让同一轮的四次草稿计算共享所有重复权重，并在每轮边界额外预留最多 24 MiB 的 L2 命中量。两种估算只计主要矩阵的读取，将 KV、GDN 状态、激活、PLE 查表、计算和调度耗时均取零。两档均保留题目实际的 MTP 接受结果。先生成至少 64 个 token 再取连续 24 轮，C1 汇总 8 题得到 192 轮，C8 取全部请求同时活跃的 24 轮。在这段稳态窗口，每次算子读取一次的上限分别为 **95.31 和 361.40 t/s**，对应实测为 60.56 和 212.41 t/s。完整 HTTP 服务的 56.62/196.62 t/s 使用动态到达方式，在前一节单独测量。[完整与稳态分项](results/qwen4-bandwidth-bound-gb10.json)

### 同一负载的计算上限

用上一节相同的 8 道题、四步 MTP 和固定入批方式再次运行 `11aaf4b`。在目标前向、全词表投影、每次草稿前向和重排入口记录矩阵行数与注意力可见的历史长度。C1/C8 的 869/135 轮都与带宽回放的计数相同，每条 256-token 输出的哈希也相同。表中单位为每秒最终输出的 token，C8 为八条请求合计。[本轮计数、公式和逐档结果](results/qwen4-compute-bound-gb10.json)

| 8 题完整回放 | 主要算术量 / 输出 token | 最高报告频率下的纯计算上限 | 用本机矩阵乘实测速度折算 | 前节权重带宽上限 | 引擎内实测 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 | 18.10 GFLOP | **7,596 t/s** | 6,133 t/s | 93.04 t/s | 58.22 t/s |
| C8 合计 | 18.58 GFLOP | **7,404 t/s** | 5,977 t/s | 320.75 t/s | 185.91 t/s |

**芯片算术速率。** GB10 的公开 1 PFLOP 指带结构化稀疏的 FP4。本次 W4A16 用 BF16 激活，路由专家在 Marlin 内解包权重。我们在本机运行寄存器内的稠密 BF16 矩阵乘，使用 FP32 累加。Nsight Compute 的 `sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg.peak_sustained` 给出每 SM 每周期 1,024 FLOP，单个 kernel 的硬件计数与指令推导的 154,618,822,656 FLOP 相等。48 个 SM 乘以 `nvidia-smi` 报告的最高 3.003 GHz，得到 **147.60 TFLOP/s** 的频率外推值。独立运行九组 CUDA Events 计时，繁忙时 SM 频率中位数为 2.496 GHz，矩阵乘中位数为 **118.82 TFLOP/s**，最快一组为 **120.24 TFLOP/s**。普通 FP32 FMA 按 6,144 个 CUDA 核、每核每周期 2 FLOP 换算，分别使用 3.003 GHz 和 2.496 GHz。[NVIDIA GB10 规格](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) · [微基准源码、硬件计数与时钟记录](results/qwen4-compute-bound-gb10.tar.gz)

**模型算术量。** 对形状为 `[M,K] × [K,N]` 的投影计 `2MNK` FLOP。每个路由专家有三个 `2048 × 512` 大小的矩阵，主干每行在 40 层各选 8 个专家。即使两行使用了同一个专家，两组不同输入都要做乘加。C1 跑完 2,048 个输出 token，共计算 5,373 个目标输入行、4,257 个目标词表头行，以及 5,679 个草稿前向行。C8 分别是 5,550、4,434 和 5,784 行。计入四路残差分别经过草稿隐藏投影的工作量，以及引擎在部分单行投影显式复制一行的开销后，单是线性矩阵乘就占 **17.65/18.10 GFLOP 每个最终输出 token**。两个并发档的草稿接受结果会影响这个分母。[目标、草稿前向与验证](../../src/gb10infer/qwen4.py) · [单行投影实现](../../src/gb10infer/model.py)

此外还计算了合法因果位置上的 QK 和 PV 点积、30 层 GDN 状态的衰减与更新、已接受状态的重放和草稿候选的 FP32 打分。按当前阶段串行相加，C1 每个输出 token 约有 17.662 GFLOP 按矩阵管线计，另外 0.442 GFLOP 按普通 FP32 管线计。C8 对应为 18.121 和 0.454 GFLOP。以 C1 为例，理想计算时间为 `17.662 / 147.603 + 0.442 / 36.901 ≈ 0.132 ms/token`。FlashInfer 注意力路径的 QK/PV 取乐观的矩阵管线速率，短查询 Triton 路径按 FP32 算。两种折算都假设零访存和调度成本，省略内核 tile 对齐空算、反量化指令、softmax、归一化及其他逐元素开销。在各并发档都已生成至少 64 个 token 的稳态窗口，最高频率下的纯计算上限分别为 9,220 和 8,888 t/s。[完整与稳态分项](results/qwen4-compute-bound-gb10.json)

单并发五行验证的 BF16 全词表头需要 `2 × 5 × 2048 × 248320 = 5.086 GFLOP`。以本机 118.82 TFLOP/s 折算，乘加只需 0.043 ms。若这次从统一内存读一遍 1.017 GB 权重，即使跑满 273 GB/s 也需要 3.73 ms。早先同形状的独立算子实测为 4.39 ms。整批线性矩阵乘对权重读取量的算术强度为 C1 **6.01 FLOP/byte**、C8 **21.27 FLOP/byte**，用 118.82 TFLOP/s 和 273 GB/s 算出的交点约为 435 FLOP/byte。[原始词表头计时与 L2 计数](gb10-qwen4-profile-guide.md#第四步用硬件计数检验原因) · [NVIDIA Roofline 方法](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts)

### 用硬件计数检验带宽判断，再优化验证轮

在部署的四步 MTP 草稿重排版上重采。八条 ShareGPT 与前两节相同，C1 取第一条，C8 让八条同时入批。先让每条生成至少 64 个 token，再采连续八个验证轮。Nsight Systems 记录 CUDA Graph 中的 kernel。Nsight Compute 使用 app-range 在同一窗口重放三次，读取从系统内存填入 GPU L2 的 sector 以及 L2 读命中计数。三次回放的 C1/C8 都分别提交了 24/148 个输出 token。下表的时间来自 Systems，百分比分母是窗口内 kernel 的累计时间。[Nsight Compute 的 range replay](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#range-replay) · [本机原始计数与调优记录](results/qwen4-profile-fusion-gb10.tar.gz)

| 四步验证的稳态基线 | C1 | C8 |
| --- | ---: | ---: |
| 系统内存填入 GPU L2，GB/轮 | 6.91 | 14.59 |
| L2 读请求按 sector 计的命中率 | 16.64% | 41.14% |
| BF16 稠密矩阵乘，ms/轮 | 23.91（65.5%） | 26.98（34.4%） |
| 主干与草稿的 INT4 路由专家矩阵乘，ms/轮 | 7.30（20.0%） | 37.09（47.3%） |
| GDN 递归、卷积与门控归一化，ms/轮 | 0.89 | 4.88 |
| 分页注意力相关 kernel，ms/轮 | 0.29 | 3.60 |

流量用 `lts__d_sectors_fill_sysmem.sum × 32 / 8` 复算，读命中率用 `1 − lts__t_sectors_op_read_lookup_miss.sum / lts__t_sectors_op_read.sum` 复算。计数的范围是 GPU 端的 L2，整机 LPDDR5X 控制器还承担 CPU 访问、写回等流量。另采两轮 eager NVTX 定位调用点，C1 的目标 GDN 输入投影和全词表头分别需要 6.87/4.45 ms，C8 仅目标路由专家就要 37.38 ms。C8 每层每轮平均选 117.49 个不同专家，对应 8.32 GB 的专家权重和 scale，以 273 GB/s 各读取一次需 30.46 ms。[硬件计数、分母与逐模块时间](results/qwen4-profile-fusion-gb10.json)

第一版候选 `5a12297` 修改了三处。Qwen4 的四路残差将缩放、SiLU 和注入门控合并，残差乘加保留中间 BF16 舍入。分页注意力按每个查询的真实位置跳过因果范围外的 64-token KV 分块，归并阶段同时屏蔽未写入的分块。另一处是 GDN，四步 MTP 验证时 C1 的状态矩阵每块处理 32 个值通道，C8 处理 4 个。真实权重上的 cuBLASLt 算法筛选和 CUDA 无损内存压缩也做了消融。压缩让全零 GDN 矩阵的五行乘法从 0.292 降到 0.055 ms，真实 BF16 词表头反而从 4.48 升到 4.63 ms。[算子、实测时间与数值比较](results/qwen4-profile-fusion-gb10.tar.gz) · [CUDA 硬件内存压缩](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html)

在构造的八并发注意力样本里，每条验证五行，八条的起始位置在 67 到 510 之间。跳过空分块后，该算子从 593 降到 191 µs，与旧版逐元素一致。GDN 单层冷缓存算例的 C1/C8 从 47.1/232.6 降到 35.8/201.7 µs，输出、FP32 状态和供下轮重放的记录均相同。还有更快的 GDN 配置会改变 FP32 记录，四路残差继续与下一次 RMSNorm 融合也需要额外控制舍入。这些算例用于筛选候选，是否采用由整模回放决定。[Qwen4 四路残差与注意力](../../src/gb10infer/qwen4_ops.py) · [GDN 与分页计算](../../src/gb10infer/ops.py)

固定检查点、上下文、四步 MTP、实际输入 token IDs 和服务配置，在同一常驻进程里交替切换旧版与第一版候选。两版各自持有 CUDA Graph 缓存。五轮动态 ShareGPT 回放的 C1/C8 分别提升 1.95%/7.45%，额外题组三轮的变化为 +1.81%/−2.49%。第一版在额外题组的 C8 首 token 延迟也从 397.03 升至 464.76 ms。[第一版完整 A/B 记录](results/qwen4-profile-fusion-gb10.json)

把八条请求同时提交给引擎，输入、完整输出和调度顺序都固定。三次 ShareGPT 计时合计由 **186.23 提到 195.67 t/s（+5.06%）**。另八类题两次计时由 174.27 提到 183.77 t/s（+5.45%）。在 HTTP 主评测里，请求的入批顺序和生成轨迹会变化，旧版各次回放用了 117–153 个目标步骤，新版为 121–128 个。动态吞吐包含这部分差异，跨题组的八并发服务收益还有波动。固定形状校验中，全部 1,124 个输入位置、320 个五行强制续写位置的目标 top-1 均相同，C1/C8 主评测各 8 条完整的 256-token 输出也相同。独立的 992 题保留作最终验收。[逐轮首 token、输出 ID 与固定批次对照](results/qwen4-profile-fusion-gb10.tar.gz)

对第一版候选再采 Nsight Systems，C8 的分页注意力从 3.60 降至 2.14 ms/轮，但 GDN 相关 kernel 从 4.88 升至 5.75 ms/轮。用同一进程单独隔离 GDN 分块，固定八条请求和输出，各跑三轮。旧版为 191.05 t/s，四通道候选为 196.91 t/s，保留融合与 KV 跳过、将八并发恢复为通用 16 通道后为 **199.51 t/s**。同样的三组在额外题组为 181.90、191.40、189.39 t/s。最终代码仅在单请求五行验证时选择 32 通道。该次消融保存了三种配置各次的 token IDs、吞吐和稳态时间。[分块消融和最终服务数据](results/qwen4-profile-fusion-gb10.json)

最终版本 `dba1ad7` 的 C1 与第一版执行同一路径。C8 在新的常驻进程中使用临时端口，重新对父版与最终版本交错回放。初版消融的数据不混入最终 C8 比较。吞吐为全部输出 token 除以总墙钟，TTFT 为全部请求的首 token 延迟中位数。

| 动态流式 HTTP | 父版 t/s | 最终版 t/s | 吞吐变化 | TTFT，父版 → 最终版 |
| --- | ---: | ---: | ---: | ---: |
| ShareGPT 8 题 × 256，C1，五轮 | 59.29 | 60.45 | +1.95% | 78.73 → 77.83 ms |
| ShareGPT 8 题 × 256，C8，五轮 | 192.75 | 204.49 | +6.09% | 287.83 → 417.58 ms |
| 另八类公开题 × 128，C1，三轮 | 55.76 | 56.77 | +1.81% | 84.97 → 83.44 ms |
| 另八类公开题 × 128，C8，三轮 | 164.59 | 167.84 | +1.98% | 484.39 → 509.96 ms |

最终动态 C8 主评测中，旧版用了 124–153 个目标步骤，最终版用了 116–129 个。固定同一批八条、每条 256 个输出 token 时，三次计时的吞吐提升 **4.43%**，每条输出都相同。额外八题的固定 C8 提升 **4.12%**。动态 C8 的 TTFT 在两套题上均有回退。以完整输出吞吐为目标，本轮保留了四路残差融合、跳过空 KV 分块以及单并发的 GDN 分块。[逐请求 TTFT、各轮计数与固定批次输出](results/qwen4-profile-fusion-gb10.tar.gz)

最终 C8 的同一 8 轮时间线里，分页注意力从 3.60 降到 **2.10 ms/轮**，GDN 从 4.88 到 **4.81 ms/轮**，路由专家仍需 **37.16 ms/轮**。GPU kernel 的平均调用数从 2,482 降到 2,037，kernel 累计时间从 78.39 降到 75.59 ms/轮。C1 的平均调用数从 2,538 降到 2,100。原始 Systems 报告可在 GUI 中逐项展开，归档中的 `range-counters.csv` 可复算基线填入 L2 的流量。[最终时间线与 CPU 复算脚本](results/qwen4-profile-fusion-gb10.tar.gz)

默认聊天入口 `127.0.0.1:18240` 已用 `dba1ad7` 重启并验证。两轮生产入口回放 C1 分别为 59.78 和 60.86 t/s，合计 **60.32 t/s**。C8 分别为 204.50 和 207.14 t/s，合计 **205.81 t/s**。动态 C8 五对 A/B 回放均为 0/8 条完整输出相同，旧版自身五轮两两比较也只有 0 或 1 条相同，因此逐 token 结论取自固定批次。初版在三个本机检查点上通过 35 项测试，最终分块调整后又通过 26 项 Qwen4、混合算子和 MoE 测试。[在线服务参数、逐请求结果与质量检查](results/qwen4-profile-fusion-gb10.json)

## 12 月 7 日，切换 Qwen4 路由专家到 W4A4

主干直接加载 ModelOpt 校准的 NVFP4，MTP 专家从检查点的 BF16 权重转换。真实权重的单行 FP4 Tensor Core 专用核在冷缓存下将一次专家计算从 171.0 µs 缩短到 148.4 µs，多行选择分组 GEMM。固定四步 MTP 后，8 道 ShareGPT 的自研 C1/C8 由 W4A16 的 60.45/204.36 降到 W4A4 的 53.15/186.58 t/s，同权重 vLLM 为 39.88/147.07 t/s。两种自研方案在 8 道数学题均为 8/8，固定续写的首选 token 匹配 290/320 个位置。[实现、对照条件与输出分歧](gb10-qwen4-nvfp4.md)

Nsight Systems 的目标验证图显示，40 层路由专家合计由 7.64 增到 9.83 ms（单并发），由 35.75 增到 40.40 ms（满 8 路）。固定隐藏状态和专家编号，NCU 测得第 0 层五行验证时，两个后端 GEMM 的 L2 读缺失都在 61 MiB 左右。FP4 的 Tensor 管线更活跃，处理这些权重仍多花 56 µs。在线 C8 的两轮还多走了 20 个调度步，固定八题入批重跑时这个步数差改变了方向。[逐项计时、草稿消融与两种入批方式的对照](gb10-qwen4-nvfp4.md#nvfp4-为何回退)

### 12 月 7 日，小批量 NVFP4 专家验证

实现 `8093670` 融合了专家排序、按路由打包激活以及末端加权归约，并把两次 NVFP4 分组 GEMM 的输出通道放在 M 维，token 放在较窄的 N 维。保持同一份量化权重和四步 MTP 后，40 层专家每次验证的 kernel 从 600 个降至 320 个。交替在线 A/B 的 C1 从 56.41 提到 59.09 t/s，C8 从 193.07 提到 198.37 t/s。固定八题同时入批、逐 token 匹配时，三次 C8 从 197.77 提到 205.72 t/s。另测的 8 行 PTX 专家核和额外的非满批 CUDA Graph 均没有进入发布版。[候选筛选、冷启动现象和完整回放](gb10-qwen4-nvfp4-verify.md)

同版引擎重新加载两份检查点后，W4A16 的 C1/C8 为 61.51/203.34 t/s，NVFP4 为 57.41/190.95 t/s。用真实首层权重固定 40 行输入，151 个专家的自然路由下 W4A16 完整算子更快。只改为集中到 8 个专家，24 次交替试验中均为 NVFP4 更快。单并发 NVFP4 每批多走 25 步，八并发四轮合计多走 36 步。原始记录包括在两个后端同一进程中采集的 Nsight Compute 报告。[专家权重字节、路由密度与每轮有效输出](gb10-qwen4-nvfp4-verify.md#同版引擎的-w4a16-对照)

### 12 月 7 日，逐段计时验证单并发和八并发热点

在同版引擎上从流式请求拆到单轮解码。W4A4 无阶段打点时，一轮 C1 / 满 C8 验证耗时 **37.98 / 80.52 ms**。CUDA event 测得主模型前向 **29.10 / 68.83 ms**，全词表头 **4.39 / 4.70 ms**，接下去四步 MTP 合计 **4.65 / 7.08 ms**。另用 Nsight Systems 跟踪实际重放的目标图，单并发的最大项为 GDN 含投影 **10.07 ms**，八并发是路由专家 **38.10 ms**。4,111-token 的单条请求在第 2,048 个 token 前后，完整 256-token 块的平均耗时从 **147.71 增至 401.50 ms**。默认端口恢复后测得首 token 中位数 79.35 / 338.84 ms，输出吞吐 54.86 / 181.82 t/s。[逐阶段对照、八路混合入批和原始 trace](gb10-qwen4-stage-times.md)

### 12 月 7 日，在两台 GB10 上拆分路由专家

将每层 256 个 NVFP4 专家按编号平分，两机完成本地专家计算后通过 RoCE 归约 FP32 部分和。对第 0、19、39 层重放相同的真实路由，结果与单机逐元素一致。两端设备对齐后，三个八并发样本的算子耗时分别降低 40.0%、31.6%、27.5%。由两端主机独立提交时，第 0 层单并发从 357 增至 669 µs，八并发从 1,394 降至 873 µs。实验覆盖专家算子与跨机归约，整模输出吞吐仍待双机验证。[双机布局、原始计时和复现命令](gb10-qwen4-expert-parallel.md)

随后在相同两机上给 W4A16 Marlin 接入 128 专家分片，两种格式交替回放相同的三层真实路由，倒序复测。设备就绪后，八并发六组对照中 NVFP4 双机专家耗时比 W4A16 双机多 0.5%–6.0%。单并发第 0 层两次排序相反。双机 NVFP4 相对**单机** W4A16 的八并发专家耗时则少 24.7%–32.4%。[双机同硬件对照与数值校验](gb10-qwen4-expert-parallel.md#w4a16-与-nvfp4-共用两台-gb10)

### 12 月 7 日，恢复 W4A16 并测双机整模

从 `d8fa2c4` 的三层专家微基准接入整模。rank 0 调度，40 个目标层分别在两台上运行 128 个本地专家并归约 FP32 结果，四步 MTP 草稿由 rank 0 完成。8 道固定 ShareGPT 的单并发 / 八并发合计，单机为 **61.18 / 196.06 t/s**，双机专家并行为 **59.10 / 219.54 t/s**。另将同一批请求分给两个完整副本，总并发保持 1 或 8，得到 **61.45 / 261.80 t/s**。单机端口恢复为 W4A16。专家并行用显式开关启用，单并发与单机逐 token 完全相同的回答为 0/8，固定前缀的下一 token 相同为 124/128，两种配置的八道数学题均答对。双副本的单并发回答则与单机 8/8 完全一致。[整模吞吐、原始输出及复现命令](gb10-qwen4-w4a16-serving.md)

## 看代码差异，复算主结果

在仓库根目录运行以下命令，可用 CPU 复算 Qwen3.5-35B 双融合、Qwen4 预取、MTP 草稿选词、带宽与计算上限，以及本轮 kernel 调优的结果。

~~~bash
replay_dir=$(mktemp -d)
mkdir "$replay_dir/moe35" "$replay_dir/qwen4" "$replay_dir/mtp"
tar -xzf docs/research/results/qwen35-35b-a3b-gptq-gb10.tar.gz -C "$replay_dir/moe35"
(cd "$replay_dir/moe35" && python3 -B results.py)
jq '.native_fused_vs_vllm_pct' "$replay_dir/moe35/summary.json"

tar -xzf docs/research/results/qwen4-ple-qsa-gb10.tar.gz -C "$replay_dir/qwen4"
python3 -B "$replay_dir/qwen4/aggregate.py" |
  jq '.deployment_comparison | map_values({parent_tps, optimized_tps, pct})'

tar -xzf docs/research/results/qwen4-mtp-shortlist-gb10.tar.gz -C "$replay_dir/mtp"
python3 -B "$replay_dir/mtp/aggregate.py" |
  jq '{paired_gain_pct: .sharegpt.gain_pct, deployed_vs_vllm_pct, fixed_c8_256, quality}'

mkdir "$replay_dir/bandwidth"
tar -xzf docs/research/results/qwen4-bandwidth-bound-gb10.tar.gz -C "$replay_dir/bandwidth"
python3 -B "$replay_dir/bandwidth/summarize.py" |
  jq '.concurrency | map_values(.full | {measured_engine_tps, weight_stream_tps, optimistic_cache_bound_tps})'

mkdir "$replay_dir/compute"
tar -xzf docs/research/results/qwen4-compute-bound-gb10.tar.gz -C "$replay_dir/compute"
python3 -B "$replay_dir/compute/compute.py" --bandwidth-archive docs/research/results/qwen4-bandwidth-bound-gb10.tar.gz |
  jq '.concurrency | map_values(.full | {major_gflops_per_output, max_clock_major_compute_tps, previous_weight_only_tps})'

mkdir "$replay_dir/profile-fusion"
tar -xzf docs/research/results/qwen4-profile-fusion-gb10.tar.gz -C "$replay_dir/profile-fusion"
python3 -B "$replay_dir/profile-fusion/result.py" |
  jq '{sharegpt: .sharegpt.gain_pct, additional: .additional.gain_pct, fixed_c8, hardware: .profiling.ncu}'
~~~

首批实验在 2026-12-01 运行，本地 Git 从 2026-12-02 开始归档。下列前两个标签保存了实验目录中留存的 `src/gb10infer/`。这些标签的提交时间是归档时间。更细的迭代可以从消融表、原始计时和当时记录的源码 SHA-256 追查。

| Git 标签 | 可以查到什么 |
| --- | --- |
| `archive/native-engine` | 原始独立引擎的 7 个 Python 文件与 [native 实验清单](results/qwen35-native-gb10.json) 一致，4 个扩展源文件与 [MTP 融合清单](results/qwen35-mtp-fusion-gb10.json) 一致。 |
| `archive/gdn-mtp` | 跨轮 GDN 和草稿词表优化后的 11 个引擎文件，逐文件匹配 [CPU 与融合实验的源码清单](results/qwen35-fusion-cpu-gb10.json)。 |
| `snapshot/public64` | 建库时的完整项目，含投影优化、公开题基准、测试、原始 trace 和逐请求输出。[64 题汇总与归档校验值](results/qwen35-public64-gb10.json) |

在仓库根目录运行下面的命令可以看两轮之间的实际代码改动，也可以只用 CPU 从保存的 token 和墙钟重算 vLLM 对照。

~~~bash
git diff --stat archive/native-engine archive/gdn-mtp -- src/gb10infer
git diff archive/native-engine archive/gdn-mtp -- src/gb10infer/engine.py

out=$(mktemp -d)
tar -xzf docs/research/results/qwen35-public64-raw-gb10.tar.gz -C "$out" \
  final-vllm-bf2.json final-native-bf2.json
python3 benchmarks/engine/compare_public_runs.py \
  "$out/final-vllm-bf2.json" "$out/final-native-bf2.json" --output "$out/comparison.json"
jq '."mixed-c8" | {throughput_pct, exact_requests_first_run, requests_first_run}' "$out/comparison.json"
~~~

固定四步的两份自研记录也可以直接复算。比较器会先核对输入 token 哈希和运行配置，再按请求比较输出 token。

~~~bash
results=docs/research/results
comparison=$(mktemp)
python3 benchmarks/engine/compare_public_runs.py \
  "$results/qwen35-sharegpt-quick8-native-mtp4-gb10.json" \
  "$results/qwen35-sharegpt-quick8-native-mtp4-default-gb10.json" --output "$comparison"
jq '."mixed-c1" | {throughput_pct, exact_requests_first_run, requests_first_run}' "$comparison"
~~~

后续每轮在这份复盘记录基线与候选的 Git SHA、瓶颈证据、具体改动、同负载前后数据、输出校验和保留或撤回的理由，并链接原始结果与复现命令。
