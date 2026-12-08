# GB10 上的 Qwen3.5-9B 推理框架调研

2026-12-01。目标是在单颗 NVIDIA GB10 上自研推理框架，支持连续批处理、分块预填充（chunked prefill）和原生多 token 预测（MTP），用可复现的基准指导吞吐优化。本文按递归自优化（Recursive Self-Improvement，RSI）理解用户提到的 RSI。独立引擎已用官方 BF16 文本权重运行并完成 vLLM 对照。[独立引擎实测](gb10-native-engine.md)

## 1. 社区已经在 GB10 上测到了什么

| 一手记录 | 模型、条件与结果 | 对本项目的意义 |
| --- | --- | --- |
| 原版 9B 的 MTP 开关 | 2026-03-02，同一测试者在 GB10 上使用 vLLM 镜像和 llama-benchy。`tg128`、并发 1 时，开 MTP 为 **9.68 ± 0.24 tok/s**，关 MTP 为 **12.19 ± 0.14 tok/s**。镜像作者在跟帖中说明模型为 BF16。 | 这轮实测中 MTP 使解码变慢。两张表缺少镜像 digest、草稿深度和接受率，适合用来定义待复现实验。[开启记录][forum-on] · [关闭记录][forum-off] · [精度说明][forum-dtype] |
| llama.cpp 的原始数据 | 从公开的 DGX Spark CSV 筛选 Track B、9B、llama.cpp `f1f793ad0`、成功轮次，逐组各 5 次取中位数。输入 64、生成 512 时，Q4_K_M 为 **36.78 生成 tok/s**，Q8_0 为 **24.29**。Q4_K_M 的 4,096 token 冷 prefill 为 **2,490.22 输入 tok/s**。 | 有逐轮数据、版本、精度和长度，可以复核统计量。生成速率和预填充速率采用各自的计时区间。[原始 CSV][spark-csv] · [运行方法][spark-bench] |
| veloGB10 专用引擎 | Rust/CUDA 实现，支持 Qwen3.5-9B、分块预填充和原生 MTP。作者的初步结果为单节点、NVFP4 full 配方、贪心、MTP auto、0–8K 上下文的**单流解码 71–83 tok/s**。 | 可研究同芯片上的调度、草稿开销和状态管理。该表同时改变了权重格式和引擎，无法从中分离 MTP 的独立收益。[源码与测试条件][velo] |

本机只读核对得到 `NVIDIA GB10`、计算能力 **12.1**、`aarch64`、驱动 **580.159.03**、宿主 CUDA 编译器 **13.0.88**。`/proc/meminfo` 报告 `MemTotal=127600748 kB`，`nvidia-smi` 的独立显存总量字段为 `N/A`。NVIDIA 标称内存带宽为 **273 GB/s**。第 7 节给出了本机算子测量，后续实验已在 vLLM 上测量官方 BF16 权重、MTP 深度 2 的整模型生成吞吐。NVIDIA 分别提供了在 Spark 上启动 vLLM 和 SGLang 的路径。[本机融合与生成实测](gb10-mtp-fusion.md) · [硬件规格][spark] · [计算能力][cuda-cc] · [vLLM 单机部署][nv-vllm] · [SGLang 单机部署][nv-sglang]

### 12 月 2 日补查：Qwen3.5-9B 的单卡社区对照

TensorFold 有两套能在单颗 DGX Spark 上运行的 CUDA 配方。两者从官方 9B 权重转换为每 64 个权重一组的 4-bit affine 格式（`q9-q4`）。本项目使用 NVFP4 主干 MLP 和 W4A16 草稿，目标词表投影仍为 BF16。下列社区结果取作者公开的脚本、原始数据或测试表。本机对照取固定四步 MTP 的 8 条 ShareGPT 回放。[TensorFold 权重转换](https://github.com/jayleaton/qwen35-9b-tensorfold/blob/ae741d6bd2593dd4a03869f81391da3201d73471/docs/CONVERT.md) · [本机逐项对照](gb10-nvfp4-mlp.md#四步-mtp-草稿的-w4a16-优化)

| 单颗 GB10 | 单请求输出 t/s | 多请求总输出 t/s | 题目与计时 |
| --- | ---: | ---: | --- |
| TensorFold，外置 DFlash v1 草稿、树验证 | 散文 **114.97**，代码 **151.44** | 4 并发树验证首轮 **190.33**，作者另报暖机后 **308.6**；链式验证原始记录 **286.15** | 散文题询问统一内存带宽，代码题要求实现带 TTL 的线程安全 LRU 缓存。42–43 个输入 token，贪心强制生成 256 个，客户端计整次 HTTP 请求。四路为同一散文题的四个变体。[原始 JSON](https://github.com/thefullctx/qwen35-9b-tensorfold-dflash-dgx-spark/tree/65a4a06a69e6407676cf2ee3af1c86b4f29fb066/benchmarks/results) · [脚本](https://github.com/thefullctx/qwen35-9b-tensorfold-dflash-dgx-spark/blob/65a4a06a69e6407676cf2ee3af1c86b4f29fb066/benchmarks/bench_dflash.py) · [暖机说明](https://github.com/thefullctx/qwen35-9b-tensorfold-dflash-dgx-spark/blob/65a4a06a69e6407676cf2ee3af1c86b4f29fb066/README.md#dgx-spark-gb10-benchmarks-plain-vs-mtp-vs-dflash-v1) |
| TensorFold，原生 MTP 加复制已有文本片段作为草稿 | **77** 含 prefill，**78.2** 仅解码 | **8 并发 349–359**，首轮 358 | 原配方的 52-token 短输入，每题固定输出 256，整批计时含 prefill。8 并发、4,057-token 输入时，作者同表记录整批 **100 t/s**。[CUDA 对照表](https://github.com/jayleaton/qwen35-9b-tensorfold/blob/ae741d6bd2593dd4a03869f81391da3201d73471/docs/CUDA.md#mtp-drafting) |
| NVIDIA TensorRT Edge-LLM 0.10.0，MTP | **79.3** | **8 并发 334.5** | VLM，主模型和草稿 NVFP4，视觉编码器 FP16，单列解码阶段。同一运行时表中纯文本 LLM、INT4 AWQ、常规解码为 **38.3 / 235.9**。[NVIDIA 官方 GB10 表](https://nvidia.github.io/TensorRT-Edge-LLM/0.12.0/user_guide/performance/performance-benchmarks.html#v0-10-0-dgx-spark-gb10) |
| aqwenator，FP8 | — | **8 个 agent 209**，16 个 295 | 40 条真实软件开发 agent 会话，平均上下文约 20K，按记录的输出长度回放，有轮间思考时间。对应的 8-agent vLLM FP8 + MTP 为 132 t/s。[原始报告](https://github.com/McPatate/aqwenator/blob/5492dade590746a4d246dab1ad5b6998083d3855/docs/results.md#qwenqwen35-9b-on-dgx-spark) · [方法](https://github.com/McPatate/aqwenator/blob/5492dade590746a4d246dab1ad5b6998083d3855/docs/benchmarks.md) |

DFlash 分支为同一份量化目标和同一题目公开了四份结果。散文题从普通解码 47.51、MTP 77.40、DFlash 单链 101.13 提到树验证 114.97 t/s；代码题依次为 47.44、88.81、124.82、151.44 t/s。该脚本对解码后的回复正文计算截断 SHA-256，本次逐文件核对，原始记录的正文哈希在四种模式中相同。这个检查覆盖三条单请求和四条并发回复。六层 DFlash 按 16 个位置一块提议，Qwen 目标模型负责验证。[四组原始输出](https://github.com/thefullctx/qwen35-9b-tensorfold-dflash-dgx-spark/tree/65a4a06a69e6407676cf2ee3af1c86b4f29fb066/benchmarks/results) · [DFlash 模型卡与 SGLang 入口](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash)

服务端实现还可以参考集成在 SGLang 上的研究原型 Twig。它针对 Qwen3.5 的 Gated DeltaNet 并行校验草稿树，以小规模状态更新量表示节点，最后只提交被接受的路径。作者的图 9 有单颗 GB10、原生 MTP、未量化 Qwen3.5-9B 在 MBPP 上的解码对照。DFlash 模型卡中另一个常被引用的 SGLang 数字 834.3 t/s 来自单颗 **B200** 的单请求 MT-Bench。[Twig 论文图 9](https://arxiv.org/html/2608.01651v2#S5.F9) · [SGLang 的 DFlash 测量条件](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash#benchmark-results)

复跑同一批 8 条 ShareGPT 后，固定每题输出 256 个 token，TensorFold DFlash 树式配置在本机单并发为 **132.66 t/s**，8 并发为 **393.35 t/s**。自然结束、每题最多 1,024 个新 token 时，TensorFold 默认 MTP 的 8 并发总吞吐为 **347.32 t/s**。各投机配置在每条请求上都复现了 TensorFold 关闭草稿时的 token ID。[本机完整对照与原始记录](gb10-tensorfold-sharegpt.md)

## 2. 模型结构决定了缓存和内核

官方 checkpoint 为 `Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a`，架构是 `Qwen3_5ForConditionalGeneration`。文本主干是 dense 模型，隐藏维 4096、MLP 中间维 12288、词表 248320、配置上下文上限 262144。32 层按「3 层 Gated DeltaNet（GDN）+ 1 层全注意力」重复 8 次。官方索引还列出了 `mtp.fc.weight` 和 `mtp.layers.0.*` 等实际权重。MTP 有 **1 个参数层**，vLLM 源码按步骤复用它，因此实验中的草稿深度可以大于 1。该版模型卡的 vLLM 示例设 `num_speculative_tokens=2`，SGLang 的 NEXTN 示例设 3 步、top-k 1、`num-draft-tokens=4`。跨框架比较时记录实际提出和提交的 token 数。[模型配置][cfg] · [权重索引][weights] · [模型卡][card] · [vLLM MTP 前向][v-mtp]

| 状态 | 9B 的实际形状 | 单请求容量推导 |
| --- | --- | --- |
| 8 层全注意力的 K/V | 16 个 Q 头，4 个 KV 头，头维 256 | BF16 KV 每 token 占 `8 × 2 × 4 × 256 × 2 = 32768` 字节。32,768 token 对应 **1 GiB**。 |
| 24 层 GDN 的递归矩阵 | 16 个 K 头，32 个 V 头，K/V 头维均为 128。配置指定递归状态为 FP32。 | 一份当前状态为 `24 × 32 × 128 × 128 × 4 = 48 MiB`。每份额外完整快照也要付出这笔空间。 |
| GDN 卷积历史、草稿和工作区 | 因果卷积核宽 4。切块时需保留历史，投机验证时还需处理草稿 KV 和临时状态。 | 分别计入页对齐、卷积窗口、草稿、验证工作区和 CUDA Graph。上面两项仅估算目标文本主干的对应状态。[配置][cfg] · [Transformers 状态形状与参考实现][hf-model] |

长上下文首先增加全注意力 KV，高并发短请求也会累积 GDN 状态。若在 32 路并发下为每个请求额外存两个完整递归快照，仅此一项就增加 **3 GiB**。因此分配器需要同时跟踪 token 页、请求状态槽和验证临时空间。可以先写快照版验证，再以其为正确性参照，测试只重算已接受前缀能否更省时省内存。SGLang 源码中可看到两种处理路径和对应的一致性测试。[vLLM 混合缓存设计][v-cache] · [SGLang 验证后提交状态][s-commit] · [GDN 验证测试][s-lossless]

## 3. 社区怎样拆框架，哪些功能值得自研

| 项目 | 查看过的实现 | 可借鉴的设计 |
| --- | --- | --- |
| nano-vLLM | `nanovllm/engine/` 中有 sequence、scheduler、block manager 和 model runner，另设 `models/`、`layers/`。该版本的调度器有 prefill 任务便提前返回，分块与 decode 分开执行。 | 适合参考单卡引擎的最小边界。把长 prompt 切成多步和在同一步混排 decode 是两种独立能力。[目录][nano] · [调度源码][nano-sched] |
| vLLM V1 / Sarathi-Serve | vLLM 用每请求已计算的 token 数和每步预算推进请求。文档描述的策略优先服务 decode，再用剩余预算放入 prefill。Sarathi-Serve 给出了混排分块对在线延迟和吞吐的动机与实验。 | 为每个请求维护进度，显式保存每轮实际分配的 decode、prefill 和 verify token 数。调优时同时看新请求 TTFT 与在途请求的流式间隔。[调度源码][v-sched] · [调优文档][v-opt] · [OSDI 论文][sarathi] |
| SGLang | 模型适配、GDN 后端、混合状态池和投机解码各有独立代码。GDN 分发有 decode、extend、target verify 路径。验证结束后按请求的接受位置更新卷积和递归状态。 | 在模型执行接口中直接表示这三种形状。让状态管理器负责提交，便于测量 verify 的独立成本。[模型适配][s-mtp] · [GDN 后端][s-gdn] · [状态提交][s-commit] |
| veloGB10 | 为同芯片实现原生 MTP。一个可定位的实验是缩减草稿输出词表、保留目标模型全词表验证。作者在英文、一次一请求的 9B 测试中报告中位解码 **+20.2%**，并记载了非拉丁文字负载的适用限制。 | 这是可供 RSI 验证的草稿 LM head 优化假设。先测 LM head 时间占比，再用独立的中文、英文和代码提示词检验接受率与端到端收益。[实验设置][velo-vocab] |

**建议的功能边界与验收条件**

| 子系统 | 第一版负责什么 | 怎样验收 |
| --- | --- | --- |
| 接口与请求生命周期 | Python 批量生成、OpenAI 兼容 completion/chat 流、tokenizer 与 chat template、贪心与采样、停止条件、取消、背压和计数 | 同一组输入 token 从两个入口产生一致的贪心结果。到 EOS、长度上限或取消后均回收状态。 |
| 模型与执行器 | 读取 safetensors，分别装载文本主干与原生 MTP，执行 GDN、带输出门控的全注意力、位置编码、MLP 和输出头。先提供透明的 PyTorch 路径，再逐项替换 GB10 热点。 | 固定输入逐步与 Transformers 对齐，记录 logits 误差、首个偏离位置，单批与混合批共用模型语义。[文本实现][hf-model] · [vLLM 模型实现][v-model] |
| 连续批处理与混合缓存 | 等待/运行队列、逐步准入和退场、token 预算、KV 分页、GDN 请求槽、分块恢复、内存不足时排队或抢占重算 | 中途加入短请求、取消长请求、释放后换槽、抢占恢复都与独占执行对齐。前缀复用只能命中 KV 与 GDN 检查点共同覆盖的位置。[混合缓存][v-cache] |
| 解码加速与观测 | target-only、固定深度原生 MTP、接受/拒绝提交、GPU 阶段计时、排队时间、状态占用和接受率。随后评估 CUDA Graph、动态草稿深度和量化。 | 对同一 checkpoint 做开关对照。暴露实际执行后端、实际草稿深度和回退次数，使性能变化可归因。 |
| 完整模型输入 | 在文本基线之外接入官方图像/视频预处理、视觉编码器、视觉 token 注入和多模态位置编码 | 与官方实现比较相同媒体输入的 token 排列、特征和生成结果，单列视觉编码耗时、图文 TTFT 与内存。[官方模型卡][card] · [参考实现][hf-model] |

**分块的状态约定。** 每个请求分别记录模型已消费的位置和已输出的 token 数。中间 prompt 块只推进状态，末块才产生首个输出。下一块携带绝对位置、KV 页表、卷积历史和递归状态。调度器每轮给正在 decode 的请求保留预算，再吸收部分长 prompt。单请求 chunk 上限、全批 token 预算和 GDN 算子内部的 tile 大小分别记录，逐项改变。覆盖恰好落在边界、前后差一个 token、末块只有一个 token 三种情况。[vLLM 分块策略][v-opt] · [GDN 参考算子][hf-model] · [SGLang 混排测试][s-mixed]

**MTP 的提交约定。** MTP 层结合 token embedding 和前一步隐藏状态生成草稿链，目标模型对候选位置做因果验证。贪心模式接受与目标 argmax 一致的最长前缀。采样模式要实现保持目标分布的接受/拒绝与修正采样，并明确 temperature、top-p 等处理后的概率。持久 KV、卷积历史与递归状态都应停在目标实际消费的最后一个位置。刚返回给用户、尚待喂给模型的补发 token 单独记账。强制构造首个拒绝、中间拒绝、全部接受、命中 EOS，以及同一批每条请求接受长度不同的情况，再比对后续多个 decode 步。[MTP 前向][v-mtp] · [SGLang 接受位置与状态提交][s-commit] · [投机采样算法原文][spec-paper]

## 4. Benchmark 如何设计

### 测量层级与指标

| 入口 | 社区做法 | 建议记录 |
| --- | --- | --- |
| 在线 HTTP / SSE | vLLM 的 `bench serve` 和独立 `vllm-bench` 可控并发、发包速率和 SLO。SGLang 的 `bench_serving` 使用运行中的服务。 | 客户端墙钟下的成功请求/s、已交付输出 tok/s、TTFT、TPOT、流式事件间隔、端到端延迟、失败率、SLO goodput。在同负载下展示 p50/p95，尾部样本充分时展示 p99。[vLLM 指标口径][v-bench] · [独立客户端][client] |
| 离线引擎 | SGLang `bench_offline_throughput` 经过调度器，省去 HTTP。vLLM `bench throughput` 也区分输入输出总量和输出吞吐。 | 一批固定请求从提交到完成的总时间、输出 tok/s、实际 prefill token 数、每步批大小、排队和内存峰值。[SGLang 入口比较][s-bench] · [vLLM 离线实现][v-offline] |
| 固定模型批 | SGLang `bench_one_batch` 直接调用 ModelRunner，将 prefill、decode 分开计时。 | 固定 batch 和上下文后比较 prefill、单步 decode、draft、target verify 的耗时，标记是否包含 CPU 提交、CUDA Graph 或内存分配。[SGLang 开发指南][s-bench] |
| 单算子 | FlashInfer-Bench 将数学定义与参考实现、具体 workload、候选 solution、执行 trace 分开。计时器预热后取中位数，可使用 CUPTI 或回退至 CUDA Event。 | 保存实际 shape、dtype、布局、输入状态、数值误差、分位耗时（µs）、计时后端和基线实现。内存型算子可按明确字节口径报告有效 GB/s。[数据规范][fi-def] · [工作负载][fi-work] · [计时源码][fi-time] |

在线主指标定义为 **成功请求交付的输出 token 总数 ÷ 同一测量窗口的墙钟秒数**。另报每请求速度、逻辑输入 tok/s 和实际计算的 prefill tok/s。TTFT 从客户端发出请求算到第一个带输出 token 的事件，过滤空 role 块和 keepalive。TPOT 对至少产生 2 个 token 的请求按 `(端到端时延 − TTFT)/(输出 token 数 − 1)` 计算。MTP 可能一次 SSE 发送多个 token，应同时保存事件时间和 token 数。Goodput 用满足预先约定的 TTFT、TPOT 等 SLO 的成功请求数除以窗口时长。尚无业务 SLO 时先画吞吐与延迟曲线。[vLLM 对投机解码流式计时的定义][v-bench] · [goodput 定义][client]

### 单卡首轮工作负载

以下为拟议参数，P 表示模板处理后的输入 token 数，D 表示生成长度或生成上限，C 表示最大在途请求数。先跑少量代表点，再沿出现性能拐点的方向加密。

| 要回答的问题 | 建议负载与对照 | 看什么 |
| --- | --- | --- |
| 基线随负载怎样变化 | 短对话 P=256/D=128，长生成 P=512/D=512，长输入 P=8192 或 32768/D=1。先 C=1、4、8，再按内存与饱和情况扩到 16、32。 | 分开画单流 decode、总输出吞吐和冷 prefill 曲线。D=1 专门观察 prefill 与首 token。 |
| 分块能否改善在途用户体验 | 先让 4 条请求进入稳定 decode，再注入 1 条 8192 token 的 prompt。比较整段与每请求 chunk 上限 256、512、1024、2048。该对照固定一个能容纳整段 prompt 加在途 decode 的全批预算，再单独扫全批预算。 | 在途请求最大停顿和 p95/p99 流式间隔、新请求 TTFT、总吞吐。上游只开放全批预算时，记录实际切块与混排情况。 |
| MTP 在哪里偿付草稿成本 | 对同一权重、实际输入和采样参数比较草稿深度 0、1、2、3。用中文对话、英文、代码和推理提示，C=1 与 C=8 起步，D 上限 256 或 512。SPEED-Bench 提供按任务/熵分层的补充负载。 | 分位置接受率、每轮实际提交输出数、draft/verify/状态提交耗时、TPOT 和并发总输出 tok/s。真实提示保留 EOS，记录实际输出长度。[NVIDIA SPEED-Bench][speed] |
| 混合流量下能承载多少请求 | 固定一份到达轨迹，例如 80% 短输入与 20% 长输入。先闭环找饱和吞吐，再以同一基线容量的 50%、80%、95%、110% 做开环重放。保留原始计划到达时间。 | 各长度组的排队、TTFT、goodput、超时和积压。另在同一轨迹上做 chunk 开/关 × MTP 开/关的四格消融。 |
| 共享前缀是否真正节省计算 | 独立的冷缓存测试与有意重复系统提示词的多轮测试。增加一个前缀落在 GDN 检查点之间的样例。 | 命中 token 数、实际跳过的 prefill、状态恢复时间和正确性。记录预热、清缓存和种子，避免上一轮请求污染冷测。[vLLM 缓存对 benchmark 的影响][v-bench] |

MTP 每轮记录每个草稿位置的「提出数、接受数」，同时报总体接受率、每轮接受的草稿数与最终交付 token 数。验证补发的 token 可以计入输出吞吐，未交付的草稿单独计数。在相同活跃批和上下文下，用多轮实际交付的 token 总数除以 draft、verify 和提交的总墙钟时间，与普通 decode 的对应比值比较，就能找到各并发下值得尝试的草稿深度。固定长度合成负载适合扫描容量，真实文本适合检验接受率。若同时测试思考模式，固定模板和 `enable_thinking`，记录 reasoning token 是否包含在吞吐与 TTFT 中。[模型卡][card] · [vLLM 计时定义][v-bench]

### 算子先测什么

| 算子族 | 从模型和请求取哪些形状 | 差分验证重点 |
| --- | --- | --- |
| GDN 与 causal conv1d | 用 9B 的 K/V 头数 16/32、头维 128、核宽 4。分别测 prefill、单 token recurrent decode、多个候选位置的 target verify。覆盖 B=1/4/16，块边界前后各一个 token，以及不同接受长度。 | 同时比较输出、卷积窗口与最终递归矩阵，加入非零初态。FlashInfer 竞赛的 GDN 样例是 4/8 头、B200，可借其评测结构，形状和硬件换成本项目实际值。[竞赛评测][fi-contest] · [9B 配置][cfg] |
| 全注意力与分页 KV | Q/KV 头 16/4、头维 256。区分单步 decode、ragged prefill、多位置 verify，扫历史长度 512/4096/32768、页尾和批内不等长。 | 验证位置编码、因果 mask、分页索引和输出门控。在相同缓存布局下计时。[9B 参考实现][hf-model] |
| GEMM、归一化与 LM head | 取模型真实的投影和 MLP 维度，按实际活跃 token 行数分别测小批 decode、长 prefill、MTP 输出投影。 | 记录权重格式、累加 dtype、是否融合与 workspace。一次前向 trace 里总耗时占比较高的算子先进入 RSI。 |

每个算子先和独立参考实现比较，再预热 JIT/autotune，使用同步正确的 GPU 事件或 CUPTI 多轮计时。需要原位修改状态的算子，每次回到相同初态，将状态重置时间单列。固定冷/热 L2、eager/graph、分配是否计时，同设备串行测候选。发布中位数、离散程度和错误样例。算子 trace 应保留真实 shape 频次，以估计局部收益对整次请求的贡献。[FlashInfer 计时实现][fi-time] · [trace 结构][fi-trace]

### 怎样让结果可以重跑

一次正式运行保存模型与 tokenizer revision、镜像 digest、框架和评测器 commit、驱动/CUDA/后端、权重/KV/GDN dtype、模板、采样、种子、请求清单、计划到达时间、调度预算及缓存命中。逐请求 JSONL 保存实际 P/D、事件时间、错误和停止原因，汇总表同时保存样本数、完整墙钟窗口及稳态窗口。统一内存平台分别记录系统可用内存低点和框架分配峰值，避免把可能重叠的计数相加。

本机比较建议用 Transformers 作数值参考，用至少一个跑通的 vLLM 或 SGLang 版本作性能基线。双方使用同一批输入、相同结果语义，记录自动选择的后端。先暖机，再交替运行基线与候选（A/B、B/A），正式代表点建议至少 5 对独立轮次，报告逐对比值、中位数与波动。p99 应附请求/间隔样本量，小样本只作冒烟观察。定长吞吐、自然 EOS 输出、量化精度和不同缓存策略各自保留对照组。[独立压测客户端][client] · [Spark 逐轮数据][spark-csv] · [Apple 的配对评测任务][apple-task]

首个定长测点可以复用社区客户端。以下是待执行的示例，假定已预热的本机服务在 8000 端口以官方模型名提供 completions，并支持 `ignore_eos`。服务端分别配置 target-only 与 MTP，客户端固定同一版本、tokenizer、种子和命令，每轮从相同的前缀缓存状态开始。正式评估 MTP 接受率时再换真实提示词。[vLLM 压测入口与参数][v-bench]

~~~bash
vllm bench serve \
  --backend openai --base-url http://127.0.0.1:8000 --endpoint /v1/completions \
  --model Qwen/Qwen3.5-9B --dataset-name random \
  --random-input-len 256 --random-output-len 128 --random-range-ratio 0.0 --num-prompts 64 \
  --max-concurrency 4 --request-rate inf --temperature 0 --ignore-eos \
  --seed 42 --save-result --save-detailed
~~~

## 5. 项目目录建议

下面是后续实现的拟议目录。nano-vLLM 的引擎边界、SGLang 的 runtime 与 benchmark 分工，以及 FlashInfer 的定义/负载/结果划分，可直接对应到这些目录。[nano-vLLM 文件树][nano] · [SGLang 代码结构][s-tree] · [FlashInfer-Bench][fi]

~~~text
src/gb10infer/
  api/                Python generate、HTTP、SSE、取消与指标导出
  engine/             请求生命周期、连续批处理、token 预算、模型执行器
  models/qwen35/      文本与视觉配置、权重映射、模型前向、原生 MTP 层
  cache/              KV 页表、GDN 状态槽、检查点、验证提交与回收
  decoding/           采样、草稿提议、目标验证、停止条件
  ops/                算子接口与参考实现
  backends/gb10/      经过 SM 12.1 验证的实现、后端选择、CUDA Graph
benchmarks/
  workloads/          固定请求、到达轨迹、算子 shape 与输入生成规则
  serving/            HTTP 客户端、流式事件、吞吐与 SLO 统计
  engine/             离线吞吐与固定模型批的阶段计时
  kernels/            逐算子正确性和计时入口
tests/                模型差分、状态机、chunk/MTP 组合、服务协议
rsi/                  候选变更、运行配置、配对结果与晋级记录
~~~

自研部分承担请求进度、调度、状态提交和执行后端选择。初版可调用 PyTorch/cuBLAS，以及在同一台 GB10 上通过形状、精度和计时检查的 Triton/FlashInfer 算子。保留相同算子接口的参考实现，便于更换单个内核并度量整条链路的变化。

## 6. RSI 如何围绕真实吞吐迭代

Apple 的 RSI-Inference Bench 有一项几乎同题的实验，在 8×H100 上优化 SGLang 的 Qwen3.5-397B MTP。其验证器独立启动基线与候选，用相同工作负载验证正确性，再按多个并发点的输出吞吐比打分。RSInfer 探索另一件事，把长驻权重、缓存池与可替换的调度/算子逻辑分开，缩短一次实验的重启时间。前者适合建立本项目的评测流程，后者可以在重启成本成为瓶颈时采用。[Apple 任务说明][apple-task] · [实际评分负载][apple-load] · [RSInfer 设计][rsinfer]

1. **定位。** 在混合服务负载上抓一次时间线，区分 CPU 排队、目标前向、草稿、verify、状态复制与流式输出。在实验中写出假设，例如「C=8、k=2 时 GDN 快照写回占据了多少步耗时」。
2. **产生候选。** 围绕一个假设修改调度策略、算子、草稿深度或后端。保存 patch/commit、父基线、实际配置、开发集与测量结果。先用开发集迭代。
3. **验证。** 逐算子对输出和状态做差分，再测固定提示的贪心生成、分块恢复和强制拒绝。浮点近似记录误差与 argmax 间距。在支持随机采样时，用可枚举的小词表与重复采样检验目标分布。最后用固定外部评测器在保留负载上重跑。
4. **决定是否采用。** 主目标是指定服务负载的输出 tok/s。存在业务 SLO 时优先比较 goodput，同时看各负载的 TTFT、TPOT、错误率和内存。超出配对波动且满足约定精度与延迟的候选，成为下一轮基线。只在 microbench 赢的变更保留实验记录，用端到端时间线解释差异。

实施时先在这台 GB10 上建立官方 BF16 的数值参考和服务基线，留下固定的请求轨迹与原始结果。然后实现能逐 token 对齐的单请求文本执行器，接入连续批处理、混合缓存与 chunked prefill，再接原生 MTP 的验证和状态提交。每个阶段重放相同轨迹，得到该项功能独立带来的吞吐和延迟变化。

## 7. 本机已有 CUDA 算子的复用实测

查阅「infinitensor学习」聊天与对应源码后，选了两个候选。旧 RMSNorm 的 FP32 `32×8192` 同轮记录为手写 3.104 µs、同布局 CUB 版 3.315 µs。旧 Attention 的 FP16、D=128、2048 token 因果 prefill 在 8/2 个 Q/KV 头时，手写 117.33 µs、vLLM FA2 151.54 µs。换为 32/8 头，相应数字为 514.84 和 497.37 µs。后两组由原始样本重算。下面两项实验直接使用 9B 的几何形状。[原始聊天](codex://threads/01a12660-875d-7a71-9c73-2e566daecd69?hostId=remote-ssh-discovered%3Anode0-public) · [规约原始日志]($HOME/ai_infra/projects/rmsnorm-one-barrier/sources/evidence/benchmark-20261025.log) · [Attention 框架对照与输入说明]($HOME/ai_infra/projects/cuda-framework-bench/README.md)

### 普通 RMSNorm

直接包含原头文件中的 `block_sum_one_barrier` 和 CUB 对照函数，重写输入输出部分。输入、原始权重和输出为 BF16，按 16 字节打包读写，FP32 累加，在 FP32 中乘 `1 + weight.float()` 后才舍入，`eps=1e-6`。两份 CUDA 实现同为每行 256 线程和相同的访存、打包与输出逻辑。用官方 checkpoint 第 0 层的真实 input layernorm 权重、合成激活和独立 FP64 参考做差分。各形状在普通执行和 Graph 重放上均通过校验，误差不超过舍入参考值相邻的一个 BF16 表示值。额外检查了零输入、极小值、幅度放大和权重为 −1、0 的情况。[原规约]($HOME/ai_infra/projects/rmsnorm-one-barrier/sources/code/rmsnorm_float4.cuh:32) · [BF16 适配器](../../benchmarks/kernels/qwen35_rmsnorm_reuse.cu) · [官方普通与门控 RMSNorm][hf-model]

GB10，单位 µs/次。每种形状跑 5 个独立进程，表内取 5 个进程中位数的中位数。每进程 9 轮，以不同顺序交替执行各实现，每轮 5 次 CUDA Event 采样，每次重放含 32 次算子的 CUDA Graph。FlashInfer 对照为融合的 `gemma_rmsnorm`。PyTorch 对照为实现相同公式的 eager 表达式，预先计算了权重偏移。四种实现测的都是独立归一化，不含 residual add。

| 活跃 token 行数 × 宽度 | 输入输出缓冲 | 手写一次同步 | 同布局 CUB | FlashInfer Gemma | PyTorch eager |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 × 4096 | 重用一组 | 1.298 | 1.372 | 1.355 | 8.650 |
| 8 × 4096 | 重用一组 | 1.417 | 1.484 | 1.739 | 11.172 |
| 32 × 4096 | 重用一组 | 1.737 | 1.803 | 1.743 | 15.036 |
| 512 × 4096 | 重用一组 | 6.603 | 6.606 | 7.899 | 195.026 |
| 512 × 4096 | 轮换 16 组 | 35.371 | 35.692 | 36.062 | 196.194 |

512 行的轮换实验为每个融合实现轮流读写合计 **128 MiB** 的独立输入和输出，本机查询到 L2 为 **24 MiB**。手写与 FlashInfer 的成对速度比中位数从重用一组时的 **1.20×** 收窄为 **1.02×**，个别进程中手写也更慢。期间原有 vLLM 服务在运行，各测试进程启动前 GPU 利用率采样为 0%–95%，频率未锁定。小差距适合在目标负载上复核。原始结果保留每轮时间、误差、源码与动态库哈希、驱动及镜像版本。[原始测量](results/qwen35-kernel-reuse-gb10.json) · [计时与逐元素校验](../../benchmarks/kernels/probe_qwen35_reuse.py)

首个接入点可选宽度 4096 的独立普通 RMSNorm。MTP 的 `pre_fc_norm_hidden` 与 `pre_fc_norm_embedding` 都调用这种归一化，可以用实际 draft 步评估两者的合计耗时。若加载器已预加权重偏移，使用有效权重时要跳过第二次加一。主干使用 residual 融合的路径应与同样融合范围的后端比较。Q/K 的 norm 宽度为 256，GDN 的 norm 宽度为 128，还要按模型顺序施加 SiLU 门控，各自需要独立实现和测点。[vLLM MTP 调用点](https://github.com/vllm-project/vllm/blob/b11d81e1eb9dfbba23b3a0a8a5e4473b5e4e6677/vllm/model_executor/models/qwen3_5_mtp.py#L125-L152) · [模型参考实现][hf-model]

### 全注意力、分块与 MTP

原库的设备指针、当前 stream、外部 workspace 接口，以及分块后合并最大值、归一化分母与加权和的代码均可参考。它已有 GQA 头映射和 D=256 的部分行级/SIMT 分支。实测过的 Tensor Core 主路径限 D=32/64/128，现有公开入口只分 FP16/FP32。接口接收连续定长 KV，无法表达每条序列的页表、尾页长度和历史位置。[算子入口]($HOME/ai_infra/infinitensor/homework/cuda/cuda-local/benchmarks/attention/attention_bridge.cu) · [设备分发与 workspace]($HOME/ai_infra/infinitensor/homework/cuda/参考/flash-attention/impl/flash-attention.cuh:227)

用原设备库跑了一个可手算的续块。取 16/4 个 Q/KV 头、D=256，两条历史加两条新 token，Q/K 全零，第 0 至 3 个位置的 V 分别为 0、1、2、3。两个新 Q 应分别看见前三个和前四个 V，期望输出 **[1, 1.5]**。旧库 FP16 的 `causal=true` 输出 **[0, 0.5]**，全部头与列均符合从位置 0 起算的左上掩码。分块续算以及多 token MTP verify 都需要逐请求的绝对位置。建议为这 8 层全注意力先使用已验证的 BF16 分页后端，保留此例作为移植回归，再评估 BF16/D=256、真实非连续页表与不同接受长度。24 层 GDN 的递归更新和状态提交需单独实现。[旧掩码代码]($HOME/ai_infra/infinitensor/homework/cuda/参考/flash-attention/impl/flash-attention.cuh:55) · [实测输出](results/qwen35-kernel-reuse-gb10.json)

### 复现

在项目根目录用宿主 CUDA 编译两份共享库。下例沿用本机的源码和模型缓存，输出放到临时目录。

~~~bash
ops_root=$HOME/ai_infra
model_store=$HOME/models/qwen3.5-9b-bf16/hf-cache/hub/models--Qwen--Qwen3.5-9B
qwen_rev=c202236235762e1c871ad0ccb60c8ee5ba337b9a
bench_dir=$(mktemp -d)
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_121 --shared -Xcompiler=-fPIC \
  -I"$ops_root/projects/rmsnorm-one-barrier/sources/code" benchmarks/kernels/qwen35_rmsnorm_reuse.cu \
  -o "$bench_dir/libqwen35_norm.so"
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -lineinfo -arch=sm_121 --shared -Xcompiler=-fPIC \
  "$ops_root/infinitensor/homework/cuda/cuda-local/benchmarks/attention/attention_bridge.cu" \
  -o "$bench_dir/libattention.so"
for order in 1 2 3 4 5; do
  docker run --rm --network none --gpus all -e OMP_NUM_THREADS=1 \
    -v "$PWD/benchmarks/kernels:/probe:ro" -v "$bench_dir:/out" -v "$model_store:/checkpoint:ro" \
    --entrypoint python3 nvcr.io/nvidia/vllm:26.07-py3 /probe/probe_qwen35_reuse.py \
    --model "/checkpoint/snapshots/$qwen_rev" --norm-lib /out/libqwen35_norm.so \
    --attention-lib /out/libattention.so --order-seed "$order" --output "/out/run-$order.json"
done
~~~

[forum-on]: https://forums.developer.nvidia.com/t/qwen-3-5-slm-on-dgx-gb10/362202/1
[forum-off]: https://forums.developer.nvidia.com/t/qwen-3-5-slm-on-dgx-gb10/362202/3
[forum-dtype]: https://forums.developer.nvidia.com/t/qwen-3-5-slm-on-dgx-gb10/362202/5
[spark-csv]: https://github.com/BAEM1N/llm-bench/blob/fa1f98e10d9186a9fdd84a86acc88f291fc289ea/results/consolidated/dgx-spark.csv
[spark-bench]: https://github.com/BAEM1N/llm-bench/blob/fa1f98e10d9186a9fdd84a86acc88f291fc289ea/README.md
[velo]: https://github.com/sf-stav/veloGB10/blob/05530eb4743cffdbee72f78cd6b3d911d3ce3993/README.md#benchmarks
[velo-vocab]: https://github.com/sf-stav/veloGB10/blob/05530eb4743cffdbee72f78cd6b3d911d3ce3993/README.md#L636-L666
[spark]: https://www.nvidia.com/en-us/products/workstations/dgx-spark/
[cuda-cc]: https://developer.nvidia.com/cuda/gpus
[nv-vllm]: https://github.com/NVIDIA/dgx-spark-playbooks/blob/30883150541743d580c9c347700c6ac99fc396d2/nvidia/playbook-vllm/README.md
[nv-sglang]: https://github.com/NVIDIA/dgx-spark-playbooks/blob/30883150541743d580c9c347700c6ac99fc396d2/nvidia/playbook-sglang/README.md
[cfg]: https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json
[weights]: https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/model.safetensors.index.json
[card]: https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/README.md
[hf-model]: https://github.com/huggingface/transformers/blob/6e8080971c92aad57e61a62c4e684f7d7d3ab27f/src/transformers/models/qwen3_5/modeling_qwen3_5.py
[v-model]: https://github.com/vllm-project/vllm/blob/b11d81e1eb9dfbba23b3a0a8a5e4473b5e4e6677/vllm/model_executor/models/qwen3_5.py
[v-mtp]: https://github.com/vllm-project/vllm/blob/b11d81e1eb9dfbba23b3a0a8a5e4473b5e4e6677/vllm/model_executor/models/qwen3_5_mtp.py#L137-L165
[v-cache]: https://github.com/vllm-project/vllm/blob/b11d81e1eb9dfbba23b3a0a8a5e4473b5e4e6677/docs/design/hybrid_kv_cache_manager.md
[v-sched]: https://github.com/vllm-project/vllm/blob/b11d81e1eb9dfbba23b3a0a8a5e4473b5e4e6677/vllm/v1/core/sched/scheduler.py#L736-L770
[v-opt]: https://github.com/vllm-project/vllm/blob/b11d81e1eb9dfbba23b3a0a8a5e4473b5e4e6677/docs/configuration/optimization.md#chunked-prefill
[s-commit]: https://github.com/sgl-project/sglang/blob/26a0aba2daacf29d195a0ab552bca037e68ce770/python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py#L1841-L2027
[s-lossless]: https://github.com/sgl-project/sglang/blob/26a0aba2daacf29d195a0ab552bca037e68ce770/test/registered/attention/unittests/gdn/test_gdn_lossless_verify.py
[s-gdn]: https://github.com/sgl-project/sglang/blob/26a0aba2daacf29d195a0ab552bca037e68ce770/python/sglang/srt/layers/attention/linear/gdn_backend.py
[s-mtp]: https://github.com/sgl-project/sglang/blob/26a0aba2daacf29d195a0ab552bca037e68ce770/python/sglang/srt/models/qwen3_5_mtp.py
[s-mixed]: https://github.com/sgl-project/sglang/blob/26a0aba2daacf29d195a0ab552bca037e68ce770/test/registered/scheduler/test_mixed_chunked_prefill.py
[s-tree]: https://github.com/sgl-project/sglang/blob/26a0aba2daacf29d195a0ab552bca037e68ce770/python/sglang/README.md
[nano]: https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm
[nano-sched]: https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py
[sarathi]: https://www.usenix.org/conference/osdi24/presentation/agrawal
[spec-paper]: https://proceedings.mlr.press/v202/leviathan23a.html
[v-bench]: https://github.com/vllm-project/vllm/blob/b11d81e1eb9dfbba23b3a0a8a5e4473b5e4e6677/docs/benchmarking/cli.md
[client]: https://github.com/vllm-project/vllm-bench/blob/f3131823f167aa1e6f31a48be1ae15a18667a534/README.md
[s-bench]: https://github.com/sgl-project/sglang/blob/26a0aba2daacf29d195a0ab552bca037e68ce770/docs/docs/developer_guide/benchmark_and_profiling.mdx
[v-offline]: https://github.com/vllm-project/vllm/blob/b11d81e1eb9dfbba23b3a0a8a5e4473b5e4e6677/vllm/benchmarks/throughput.py
[fi]: https://github.com/flashinfer-ai/flashinfer-bench/tree/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee
[fi-def]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/docs/flashinfer-trace/definition.mdx
[fi-work]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/docs/flashinfer-trace/workload.mdx
[fi-time]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/flashinfer_bench/bench/timing.py
[fi-trace]: https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/docs/flashinfer-trace/trace.mdx
[fi-contest]: https://github.com/flashinfer-ai/flashinfer-bench-starter-kit/blob/75ccd05cafceb0fd1f86be4cd0f2117249463c66/EVALUATION.md
[speed]: https://huggingface.co/datasets/nvidia/SPEED-Bench
[apple-task]: https://github.com/apple-aiml-research/ml-rsi-inference-bench/blob/1a38072fbe284234c874356b86c9df666a5a79a3/tasks/optimize_qwen3_5_397b_a17b_fp8_8xh100_mtp_sglang_open/instruction.md
[apple-load]: https://github.com/apple-aiml-research/ml-rsi-inference-bench/blob/1a38072fbe284234c874356b86c9df666a5a79a3/tasks/optimize_qwen3_5_397b_a17b_fp8_8xh100_mtp_sglang_open/tests/workloads.json
[rsinfer]: https://github.com/open-agent-infra/RSInfer/blob/fd37e72101adf871a2f284c20a73c6be84e196ba/README.md
