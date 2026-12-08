# GitHub 上可借用的推理优化 skill 与 RSI 工作流

这里的 RSI 指让编码 agent 持续提出改动，用固定评测验证，再根据结果选择下一次实验。2026-12-04 核对了优化 skill 和实验台账，12-05 补查了可运行的引擎开发工作流。外部性能数字均来自上游，源码链接固定到核对的提交。

## 让 agent 开发专属推理引擎的现成项目

**VibeSys（论文中的 VibeServe）**支持从空仓库生成引擎，也支持从已有代码开始。外层依据 Git 历史与 profiler 选择一个可检验的假设，内层实现并试验，由独立审查者检查候选。上游已有单张 AMD MI210 的 Qwen3.5-9B 任务，其中精度检查、快速压测和 profiler 都有独立入口。移植到 gb10infer 时，可按这个任务格式接入本机 GB10 启动命令、固定四步 MTP、C1/C8 和留出集评分。[项目与架构](https://github.com/uw-syfi/vibesys/blob/adce8163ea758eabf5726fe299832b6f9fc5a1d2/README.md#architecture) · [Qwen3.5-9B 任务清单](https://github.com/uw-syfi/vibesys/blob/adce8163ea758eabf5726fe299832b6f9fc5a1d2/examples/model-serving/qwen3.5-9b-mi210/.vibesys/tasks/default/vibesys.input.toml)

作者在一张 NVIDIA L4 上为 Olmo-Hybrid-7B 编写了能跨请求复用 attention KV 和 DeltaNet 状态的引擎。主实验中 20 个请求共享 32k-token 前缀，吞吐为该场景 vLLM 对照的 3.45 倍。另一次实验使用四张 AMD MI300A 服务 Qwen3.5-397B-A17B，运行 105 小时后，满足延迟约束的峰值吞吐为 2,242 t/s，对照为调优的 SGLang 的 961 t/s。作者也记录了 SGLang 在低并发时更快。[VibeServe 论文 §4.2](https://arxiv.org/html/2605.06068v3) · [Qwen 多轮对话实验](https://syfi.cs.washington.edu/blog/2026-10-08-qwen35-mi300a/)

上面 2.33 倍的对照只给了 SGLang 较短的调优时间。论文附录把两边的预算都设为 105 小时，使用相同的 agent、技能库和负载。给 SGLang 的预算包含移植时间，最终专属引擎与 SGLang 的峰值有效吞吐为 2,242 和 1,637 t/s，相差 37%。另一组同预算实验更接近我们的模型规模。在四张 MI250 上用 BF16 跑 Qwen3.6-35B-A3B，回放编程 agent 的请求，从首次测量起约 25 小时后，专属引擎达到 1,375 t/s，agent 调优的 SGLang 达到 815 t/s。专属引擎将解码每层的数十个 kernel 合并为约十个，双请求一次解码从 27 ms 降至 11.5 ms。[35B 对测与融合](https://arxiv.org/html/2605.06068v3#A2.SS0.SSS0.Px5) · [397B 等时对照](https://arxiv.org/html/2605.06068v3#A2.SS0.SSS0.Px6)

在常规 Llama-3.1-8B / H100 服务上，完整流程约第 30 轮追平 vLLM 吞吐，60 轮共耗时 25 小时。四档请求速率下吞吐和逐 token 延迟均接近 vLLM，首 token 延迟相差在 5% 以内。另一组实验固定同一编码模型和前 15 轮预算，完整流程的最佳已验收吞吐为 7,374 t/s，移除推理技能库后为 1,156 t/s，移除长期搜索记忆后为 5,698 t/s。[常规负载结果](https://arxiv.org/html/2605.06068v3#S4.SS2.SSS0.Px1) · [同轮数工作流消融](https://arxiv.org/html/2605.06068v3#A2.T9)

在 node0 核对了官方 `cli-v0.3.0` Linux ARM64 发布件的 SHA-256，并在无网络、无 GPU 的临时容器中运行 `vibesys-cli --help`，退出码为 0，列出了 `submit check` 和 `submit measure`。这次本机验证覆盖 CLI 启动。上游支持矩阵将当前 Codex 插件的完整 `optimize` 循环标为尚待端到端验证。单卡 GB10、Qwen4-35B-A3B W4A16、四步 MTP 的吞吐需要在自己的负载下测量。[ARM64 发布件](https://github.com/uw-syfi/vibesys/releases/tag/cli-v0.3.0) · [插件与适配状态](https://github.com/uw-syfi/vibesys/blob/adce8163ea758eabf5726fe299832b6f9fc5a1d2/skills/README.md#install)

**RSInfer** 已实现可热更新的推理引擎。权重与 KV 池可驻留 GPU，agent 修改调度或算子后，由框架计算哪些模块需要重载、哪些 CUDA Graph 需要重新捕获。作者在单张 SM100 上对 Qwen3.8-27B 做了 11 轮、约 75 次在线更新，代码或配置更新耗时 1.0–2.2 秒。这项指标衡量每次实验的切换时间。正式验收另起干净实例。[项目与实测](https://github.com/open-agent-infra/RSInfer/blob/f4227d713cebedd4a58822e07836e9708210d9ca/README_zh.md) · [热更新示例](https://github.com/open-agent-infra/RSInfer/blob/f4227d713cebedd4a58822e07836e9708210d9ca/doc/quickstart.md)

**AIBuildAI LLM-Inference Agent** 集中搜索 EAGLE 草稿头、训练方法和验证树。作者在单张 A100 80 GB 上对 Qwen2.5-14B-Instruct 运行了 36 小时，MT-Bench 单请求达到 104.9 t/s，对照为开启 n-gram 投机解码的 vLLM 59.0 t/s。两端使用的草稿方法不同。该工程适合研究独立草稿模型，对现有 Qwen4 原生四步 MTP 的收益需另测。[实现与运行方法](https://github.com/aibuildai-inc/aibuildai-llm-inference-agent/blob/43cb78dc7ee98ea83f46b3bee12d2875d0a9dc9b/README.md) · [原始结果及对照条件](https://github.com/aibuildai-inc/aibuildai-llm-inference-agent/blob/43cb78dc7ee98ea83f46b3bee12d2875d0a9dc9b/RESULTS.md)

## 推理引擎的性能诊断

- **NVIDIA TensorRT-LLM** 的 `perf-optimization` 会先按热点、模型和硬件查案例库。每个案例写出适用条件、实现、精度风险、验证和回退方式。仓库还有可执行的 Python 工作流 `perf-optimize`，可选用 Codex 后端。它对上一个已接受版本测基线，由 evaluator 根据实测收益、噪声和功能检查给出通过、返工或拒绝，最后另做一次独立复测。上游用 `trtllm-serve`，工作流文档还引用了公开快照中没有同名目录的 `internal-perf-nsight-system-analysis`。对 gb10infer 可复用它的实验设计，测量部分接我们自己的 Nsight 和 HTTP 脚本。[优化 skill](https://github.com/NVIDIA/TensorRT-LLM/blob/7d001b90a5629c239b2035a603bb7917584fa219/.claude/skills/perf-optimization/SKILL.md) · [案例库](https://github.com/NVIDIA/TensorRT-LLM/blob/7d001b90a5629c239b2035a603bb7917584fa219/.claude/skills/perf-optimization-casebook/SKILL.md) · [工作流及验收条件](https://github.com/NVIDIA/TensorRT-LLM/blob/7d001b90a5629c239b2035a603bb7917584fa219/agent-flow/agent_flow/workflows/perf_optimize/README.md)
- **vLLM** 有三个贴近本项目的入口。算子 skill 讲怎样排除编译、分配和缓存假象，怎样用 CUPTI、CUDA Graph、PTX/SASS 验证解释。模型 skill 用 `vllm bench forward` 构造指定形状，可覆盖 decode、chunked prefill 和投机验证。它的默认配置使用 dummy 权重，草稿执行按全部接受建模。比较真实专家分布和 MTP 接受率时，应使用实际生成的路由和 HTTP 服务记录。官方独立 skill 仓库还提供 `vllm-bench-serve`，支持 ShareGPT、并发控制、首 token 延迟及逐请求结果。[算子 skill](https://github.com/vllm-project/vllm/blob/a2c4b2d01b49066cce21b1230392107a1b93a938/.agents/skills/kernel-microbenchmark/SKILL.md) · [模型前向 skill](https://github.com/vllm-project/vllm/blob/a2c4b2d01b49066cce21b1230392107a1b93a938/.agents/skills/model-microbenchmark/SKILL.md) · [在线服务 skill](https://github.com/vllm-project/vllm-skills/blob/c99623410c1531148ff9b39fe1dcb27efbf4bf23/plugins/vllm-skills/skills/vllm-bench-serve/SKILL.md)
- **两个轻量入口。** sybil-solutions 的 `inference-optimisation` 用已有 HTTP 服务做“对照、候选、再对照”，记 C1、并发吞吐、TTFT 和长上下文验证；自带脚本从流式 usage 读取 token 数。UW VibeSys 的 `serving-systems` 则适合写专属引擎前查资料，有 chunked prefill、KV、投机解码和按平台整理的性能分析参考。[通用服务调优 skill](https://github.com/sybil-solutions/inference-optimisation-skill/blob/fda968e7fc1996aa23c67139c755fe541c9d4be0/skills/inference-optimisation/SKILL.md) · [VibeSys 引擎开发 skill](https://github.com/uw-syfi/vibesys/blob/adce8163ea758eabf5726fe299832b6f9fc5a1d2/skills/domains/serving-systems/SKILL.md)

## 有逐次实验记录的 RSI 工作流

| 项目 | 实际做法 | 在我们这里的用途 |
| --- | --- | --- |
| 42si 的 Qwen3.8-Flash-Next autoresearch | 在单颗 GB10 上跑 Qwen 和 TensorFold，固定评测脚本的哈希。每轮记录社区资料、父提交、候选和判定。Spark 台账有 369 行实验，含基线的 12 行 keep、343 行 discard、14 行 crash。 | 借用固定评测、保留失败记录、独立复跑的设计。它的主指标 C1 decode t/s 从首 token 计到末 token，我们以 HTTP 总输出除墙钟计速。该项目的模型与量化也不同。[实验规程](https://github.com/42si/qwen38-flash-next-autoresearch/blob/12dfefc7eb236a933424134982017811911e631f/program.md) · [计时实现](https://github.com/42si/qwen38-flash-next-autoresearch/blob/12dfefc7eb236a933424134982017811911e631f/bench/measure.py) · [原始台账](https://github.com/42si/qwen38-flash-next-autoresearch/blob/12dfefc7eb236a933424134982017811911e631f/spark/results.tsv) |
| ToprakG 的 Pareto Infer | 可在隔离 worktree 中修改引擎源码。其 SGLang Triton decode 路径先回放实际形状、步长和 KV 索引，之后测整机服务、核对输出并复测候选。 | 借用两级验收。在上游 Gemma 4、RTX PRO 6000 的一个实验里，某个 batch-32 形状快了 6.5%，服务吞吐却从 313.9 降至 309.9 t/s，候选被淘汰。gb10infer 需要接自己的引擎入口和工作负载。[工作流与适配范围](https://github.com/ToprakG/pareto-infer/blob/428157052b2f1fa30de22d2e1fd87ef4a6168c65/README.md) · [逐轮与逐形状原始数据](https://github.com/ToprakG/pareto-infer/blob/428157052b2f1fa30de22d2e1fd87ef4a6168c65/benchmarks/gemma-4-31b/results.json) |

42si 还有两个值得保留的细节。Spark 的第 3 次实验把 MTP 草稿词表限制到 32,768，作者记录 C1 decode 下降 4.08%，于是回退。这个结果只适用于该次 Qwen3.8、TensorFold、NVFP4 组合。另外，规程写的改善门槛是 3% 和两倍基线标准差中取大者，固定提交的运行脚本实际用 3% 判断，再做独立重启复测。借鉴门槛时应核对真正执行判定的代码。[第 3 次实验](https://github.com/42si/qwen38-flash-next-autoresearch/blob/12dfefc7eb236a933424134982017811911e631f/spark/results.tsv#L5) · [脚本判定](https://github.com/42si/qwen38-flash-next-autoresearch/blob/12dfefc7eb236a933424134982017811911e631f/bench/run_trial.sh#L389)

### 42si 在单颗 GB10 上的实际收益

按同一软件栈上的基线 trial 0 和最后保留的 trial 137 复算，模型为 Qwen3.8-Flash-Next，使用 TensorFold 和 NVFP4 检查点。以下均为上游记录。[基线行](https://github.com/42si/qwen38-flash-next-autoresearch/blob/12dfefc7eb236a933424134982017811911e631f/spark/results.tsv#L2) · [trial 137](https://github.com/42si/qwen38-flash-next-autoresearch/blob/12dfefc7eb236a933424134982017811911e631f/spark/results.tsv#L139)

| 指标 | 基线 | 最终保留 | 变化 |
| --- | ---: | ---: | ---: |
| C1 解码，输出 t/s | 77.93 | 139.10 | +78.5% |
| C4 端到端总输出 t/s | 143.62 | 187.10 | +30.3% |
| C8 端到端总输出 t/s | 195.35 | 252.52 | +29.3% |
| C16 端到端总输出 t/s | 233.35 | 296.73 | +27.2% |
| C1 代码题首 token，ms | 179 | 144 | −19.6% |
| 长文有效 prefill，输入 t/s | 1,804.24 | 1,447.57 | −19.8% |
| 记录的峰值内存，GiB | 91.32 | 93.25 | +1.93 GiB |

计时脚本对并发数 `n` 使用 `code_prompts[:n]`。C1 使用同一道 Python 题，关闭 thinking，每次生成 400 token，重复三次取中位数，计时从首个输出到末个输出。C8 使用前八题，按总输出除整批墙钟。第一项保留改动是在新版软件栈恢复此前的 affine4 草稿输出头和贪心 MTP 链，C1 提高 17.6%。trial 137 之后的 231 次尝试全部被淘汰或运行失败。[题目选择与计时](https://github.com/42si/qwen38-flash-next-autoresearch/blob/12dfefc7eb236a933424134982017811911e631f/bench/measure.py#L229) · [实验台账](https://github.com/42si/qwen38-flash-next-autoresearch/blob/12dfefc7eb236a933424134982017811911e631f/spark/results.tsv)

trial 137 的 16 条贪心回复文本哈希和父版一致。作者另在开启 thinking 的配置下测了一次完整 GPQA Diamond，得 185/198，基线 trial 0 缺少同条件的全量分数。台账中 trial 50 还出现过 245.86 t/s 的 C1 读数，该行哈希未匹配，状态为 `discard`。[GPQA 的配置和基线说明](https://github.com/42si/qwen38-flash-next-autoresearch/blob/12dfefc7eb236a933424134982017811911e631f/README.md#L42-L69) · [已淘汰的 trial 50](https://github.com/42si/qwen38-flash-next-autoresearch/blob/12dfefc7eb236a933424134982017811911e631f/spark/results.tsv#L52)

### NVIDIA 的工作流测到多少收益

TensorRT-LLM 的 PR #18670 作者报告了 `perf-optimize` 对 DeepSeek-V4-Pro 在 GB300 上的两次独立优化。预填充和生成分别运行、分别计分。该 PR 截至 2026-12-04 仍处于 open 状态。[硬件验证与 QA 复测](https://github.com/NVIDIA/TensorRT-LLM/pull/18670)

| 优化目标 | 基线 | 最终 QA 复测均值 | 提升 | 轮数及采纳次数 |
| --- | ---: | ---: | ---: | --- |
| 预填充每秒处理请求数 | 8.5131 req/s | 8.5838 req/s，3 次复测 | +0.83% | 3 轮，9 次尝试采纳 1 次 |
| 生成阶段每用户输出速度 | 103.43 t/s | 113.635 t/s，2 次复测 | +9.87% | 5 轮，14 次尝试采纳 3 次 |

两项基线各测一次。搜索过程中记账的提升为 +1.37% 和 +10.45%，上表采用最终复测。两阶段分母不同，整个服务的端到端提升需另测。另一个 Gemma-4 31B NVFP4 实验运行约六小时，第 3 轮报告中途收益 +5.67%，随后因为分析报告缺失而中断。[DeepSeek 结果](https://github.com/NVIDIA/TensorRT-LLM/pull/18670) · [Gemma 中断记录](https://github.com/NVIDIA/TensorRT-LLM/pull/19629)

与 42si 同为 Qwen3.8-Flash-Next 的专用引擎优化也有实测。已合并的 PR #20937 报告，在一颗 GB300、输入 8,192 / 输出 1,024 token、NVFP4 的条件下，普通单 token 解码的单并发对照为 349 → 451 t/s，三步 MTP 为 425 → 857 t/s。MTP 性能扫描固定为每步 3.3 个 token，且对照包含后来拆出或被主线替代的运行时改动。文中另有未固定接受率的 870 t/s 单点，其对应的本地 perf-sanity 在写入数据后随服务退出而结束，pytest 的最终判定未记录。该 PR 给出了整套引擎改动的效果，缺少能单独归因于 `perf-optimize` 的对照。[Qwen3.8 实现与测量条件](https://github.com/NVIDIA/TensorRT-LLM/pull/20937)

回到单颗 GB10，NVIDIA 的 Qwen3.8-Flash-Next FP4-Local 部署配方使用 vLLM、四步 MTP、FP8 KV，在 10 个顺序执行的 SPEED-Bench 编码请求上测得 **37.77 t/s**。指标为 AIPerf 的 active decode throughput，按活跃时间加权。这个部署点只给出了绝对速度。本次在工作流文档与公开 PR 中未找到单颗 GB10、Qwen4-35B-A3B W4A16 的工作流前后对照。[官方性能 YAML](https://github.com/NVIDIA/local-ai-inference-recipes/blob/bb515086841e7a81e7d51925561338e7dee35023/models/qwen/qwen3.8-flash-next/dgx-spark/linux/vllm/fp4-local/performance.yaml#L44-L74) · [官方启动参数](https://github.com/NVIDIA/local-ai-inference-recipes/blob/bb515086841e7a81e7d51925561338e7dee35023/models/qwen/qwen3.8-flash-next/dgx-spark/linux/vllm/fp4-local/recipe.yaml#L110-L126)

## 应用到 gb10infer

沿用 W4A16、固定四步 MTP。每轮先写下一个可验证的假设、对应的上游提交和本机 trace。单并发可先看 5 个验证位置的 BF16 投影；8 并发涉及 40 个位置，MoE 实验回放真实路由。确认输出一致后，用固定八条 ShareGPT、每题 256 个输出 token，在父版与候选上交替测 C1/C8 端到端 t/s，记录 TTFT、MTP 接受率和波动。涉及 QSA 的改动另跑 4,111-token 长题与固定前缀精度。1,000 条留给最终验收。台账同时保存保留、回退和失败尝试的原因。[当前瓶颈与采样方法](gb10-qwen4-profile-guide.md) · [当前精度与回放口径](gb10-qwen4-ple-qsa.md)

查同模型的实现时，可直接阅读 `blaesus/qwengb10` 在单颗 GB10 上运行 Qwen4-35B-A3B 的 CUDA QSA 和 PLE 读取代码。其单卡记录使用 BF16 或块 FP8，列出的主要 MTP 加速成绩用两步。它很适合查同硬件实现，W4A16 四步 MTP 的收益仍要用本项目的输入和权重复测。[权重与测试条件](https://github.com/blaesus/qwengb10/blob/c36763a05e2b9f71cd26b7f1c4b53925f07289e3/README.md) · [QSA CUDA 实现](https://github.com/blaesus/qwengb10/blob/c36763a05e2b9f71cd26b7f1c4b53925f07289e3/engine/kernels/qsa_attn.cu) · [PLE 读取实现](https://github.com/blaesus/qwengb10/blob/c36763a05e2b9f71cd26b7f1c4b53925f07289e3/engine/ple/ple_store.cpp)
