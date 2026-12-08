# 让编码 agent 开发推理引擎

给定一份本地 Hugging Face 快照、GPU、推理镜像、真实请求和墙钟预算，监督程序会启动 vLLM 做对照，调用编码 agent 写候选引擎，运行代码，再把计时、逐请求一致性和 profiler 热点送入下一轮。每轮保留独立 Git 提交、原始输出和裁决，可以从失败版本复盘。[监督程序](../../tools/rsi.py) · [agent 开发协议](../../benchmarks/rsi/agent.md)

## 启动实验

以下命令在本机仓库根目录执行。主机使用 Python 3.11+、Git、Bubblewrap、可用的编码 CLI、Docker、NVIDIA 容器运行时和本地模型快照。这里使用 node0 或 node2 的 Mihomo 端口。只有编码 CLI 的外部网络请求需要代理，GPU 服务和评分器通过独立网络命名空间中的回环地址通信。

```bash
campaign="$HOME/.cache/gb10infer/rsi-runs/smol-development"
model="$HOME/.cache/gb10infer/rsi-models/SmolLM2-135M-Instruct/12fd25f77366fa6b3b4b768ec3050bf629380bac"
./tools/rsi.py init "$campaign" --model "$model" \
  --image local/vllm-qwen35:26.07-xgrammar-0.2.4 --dtype bfloat16 \
  --quick 8 --holdout 64 --tokens 256 --concurrencies 1,8 --repeats 3 \
  --vllm-args '["--kv-cache-memory-bytes","2147483648","--gpu-memory-utilization","0.15"]'
env HTTPS_PROXY=http://127.0.0.1:17890 HTTP_PROXY=http://127.0.0.1:17890 NO_PROXY=localhost,127.0.0.1 \
  ./tools/rsi.py run "$campaign" --minutes 120
./tools/rsi.py status "$campaign"
```

`--minutes` 是本次调用的时间预算，包含编辑、加载、推理与复测。`--rounds 2` 可以把试运行限制为两轮，之后再运行同一条 `run` 即可续跑。`propose` 可以预先生成一个候选，`baseline` 可以单独测对照。`--agent-command` 接收参数列表的 JSON，监督程序通过 stdin 传入任务，在候选的 Git 工作目录收取改动。默认使用本机配置的 `codex exec`。可以用 `profile "$campaign" --round 3` 重采已完成版本的 C1 解码热点。

`init` 默认取已缓存的 ShareGPT 首轮请求，用当前模型的聊天模板重新分词，跳过重复和超出上下文的整题。通过 `--tasks /path/to/tasks.jsonl` 可换成每行带 `prompt` 的 UTF-8 JSON，或提供已冻结的 `ids`。开发集占用前 `--quick` 道合格题，后续 `--holdout` 道独立题只用于最终评估。仓库现有 1,000 条可做 8 条开发加 992 条独立复测。默认上下文取模型配置，每条生成长度单独由 `--tokens` 指定。[原始题目准备脚本](../../benchmarks/engine/prepare_sharegpt.py)

## Agent 能改什么

默认从空仓库开始。已有模型可以用 `--seed /path/to/git-repo`，从其 HEAD 复制一份独立的代码。候选可以用 Python、Triton、CUDA 或 C++ 实现前向、分页 KV、分块 prefill、连续批处理和验证解码，也可以用可执行的 `serve` 接管整个 HTTP 服务。是否完成某项专门功能，需要相应负载或功能测试。例如当前吞吐实验不会单独验证长短请求混跑时的抢占行为。

| 候选入口 | 运行方式 |
| --- | --- |
| `engine.py` 导出 `build(model_path, options)` | 返回批量 token 生成器，复用内置流式 HTTP 适配器。也可返回完整的 `add_request / step / cancel` 调度引擎。 |
| 仓库根目录可执行的 `serve` | 自选运行时，实现同一 HTTP 协议，能优化调度、流式输出和 CPU 路径。 |

Python 入口可使用 Transformers 加载权重，每轮 agent 要自己实现引擎逻辑。协议要求按约定精度计算，禁止委托整个生成过程给现成引擎或缓存题目答案。监督程序从参考镜像导出当前模型的 Transformers、vLLM 实现和有关算子源码，agent 可在只读的 `$RSI_REFERENCE_SOURCE` 中核对当前版本的实现。每轮改动保留在可审阅的 Git 提交中。有限输入上的 token 一致性无法单独证明实现内部的数值精度或全部模型能力。

已有 Qwen4 项目可以用下面的初始化选项。8,192 上下文、四步 MTP 以及 vLLM 的 PLE 磁盘映射设置沿用项目已有的同卡对照。两端读取同一个 W4A16 / FP8 PLE 检查点，`--dtype bfloat16` 指激活精度。此处是新实验的配置，SmolLM2 的试运行数据只覆盖 SmolLM2。[已有 Qwen4 对照](gb10-qwen4-w4a16.md)

```bash
q4="$HOME/.cache/gb10infer/rsi-runs/qwen4-repeat-prefix"
q4_model="$HOME/models/qwen4-35b-a3b-w4a16-fp8ple/ee8dacf40c7a45f43a4ede1843499e99cbfb09b1"
./tools/rsi.py init "$q4" --model "$q4_model" --seed "$PWD" \
  --image local/vllm-qwen4:dec04-arm64 --candidate-image local/vllm-qwen35:26.07-xgrammar-0.2.4 \
  --dtype bfloat16 --mtp-depth 4 --context 8192 --startup-seconds 1800 \
  --quick 8 --holdout 992 --tokens 256 --concurrencies 1,8 --repeats 3 \
  --quality-check benchmarks/rsi/grade_repeat_prefix.py \
  --vllm-spec-extra '{"index_share_for_mtp_iteration":true}' \
  --vllm-args '["--trust-remote-code","--language-model-only","--engram-config.disk_offload","true","--enable-chunked-prefill","--long-prefill-token-threshold","256","--max-num-batched-tokens","512","--gpu-memory-utilization","0.23","--kv-cache-memory-bytes","5368709120"]'
```

在本机继续已初始化的 Qwen4 实验可直接运行以下命令。这个入口在 GPU 实验期间释放本机的 Qwen4 聊天进程，结束或中断时恢复此前在线的服务，并核对端口上的模型 ID。[本机启动入口](../../tools/qwen4_rsi.py)

```bash
env HTTPS_PROXY=http://127.0.0.1:17890 HTTP_PROXY=http://127.0.0.1:17890 NO_PROXY=localhost,127.0.0.1 \
  ./tools/qwen4_rsi.py --minutes 120
```

## 如何决定保留哪一版

1. 监督程序固定镜像 ID、GPU UUID 和驱动、模型文件 SHA-256、两个数据划分、评测代码和参数。试验进程轮流使用同一张卡。开发的人为负载、环境温度和同机其他任务仍可能影响结果。
2. 两端接收相同的输入 token、并发上限、输出长度和贪心设置。每个档位预热，随后交替测 C1/C8。吞吐以生成 token 总数除以整批墙钟秒数，包含排队、prefill、decode 和流式传输。TTFT 从发出请求算到首个输出 token。每条请求保存 token IDs、首 token 延迟及完整延迟。启用 MTP 时还要求测试期间的验证计数递增。[HTTP 评分器](../../benchmarks/rsi/http_eval.py)
3. 首个逐题、逐档、逐次输出都匹配的候选成为当前最佳。后续候选须通过相同的输出检查，且每个并发档最慢一次都快过已保留版本该档最快一次，默认再留 3% 裕量。这个门槛衡量观测到的重复波动。若 BF16 内核舍入导致近似并列的 token 改变，记录标明首个分歧位置，语义质量仍须另评。首次可运行但未通过的 Python 版本也可采集热点。[独立解码 profiler](../../benchmarks/rsi/probe.py)
4. 候选在开发集的所有目标档位都跨过 vLLM 门槛后，自动进行 vLLM、候选、vLLM 三次独立启动的留出集确认。也可执行 `verify "$campaign" --minutes 240` 提前评估当前最佳。该操作将留出集绑定在这个提交上。两次基线都有稳定输出、候选均通过输出与速度门槛时，才会出现 `confirmed: true`。时间不足可继续同一提交的验证。

默认逐 token 一致适合复现同一贪心模型。评估量化方案或不同数值后端时，可以在创建新实验时用 `--quality-check /path/to/grader.py` 登记任务评分规程，例如固定数学题的最终答案和最低正确率。输入 JSONL 可用可选字段 `score_data` 携带参考答案，该字段传给评分器。脚本同样冻结 SHA-256，在独立的离线 CPU 容器中通过 stdin 接收 `model_path`、当前划分的 `rows`，以及两端的 `candidate` 和 `reference` 波次结果。输出 JSON 形如 `{"passed":true,"metrics":{"correct":64,"total":64}}`。计时和逐 token 分歧持续记录，质量门槛由预先登记的脚本判定。下面的 SmolLM2 与首次 Qwen4 试跑均使用默认的整条序列一致规则。后续 Qwen4 新实验采用预登记的重复输出前缀检查，同题同档的多次 vLLM 输出在首次分歧前完全一致的部分，候选每次都必须重现。每档超过半数题要有非空前缀，总稳定长度至少与题数相同。这个检查只涵盖可重复的前缀，后续 token 和语义质量需看完整审计或任务评分。[前缀评分器](../../benchmarks/rsi/grade_repeat_prefix.py)

取数时看 `reference/quick.json`、`rounds/NNNN/quick.json`、`decision.json`、`profile.json` 和 `holdout-comparison.json`。每轮目录还保留 agent 输入、模型服务日志和源码提交。评分容器只收到这一阶段的请求，开发 agent 看到汇总与失败诊断。外部 HTTP 运行时可运行原生语言或专属调度器，内置 Torch 解码 profiler 适用于 Python 入口。正式上报结果时同时给出模型、精度、输入输出长度、重复次数与并发。

多档对照和独立验收参考 NVIDIA TensorRT-LLM，客户端并发控制参考 vLLM 的服务压测。这里额外核对流式返回的每个输出 token，并把实际执行的代码快照交给下一轮。[NVIDIA 工作流](https://github.com/NVIDIA/TensorRT-LLM/blob/7d001b90a5629c239b2035a603bb7917584fa219/agent-flow/agent_flow/workflows/perf_optimize/README.md) · [vLLM 压测说明](https://docs.vllm.ai/en/latest/benchmarking/cli/)

## 从空仓库开发 SmolLM2 的实测

2026-12-05 在 node2 的单颗 GB10 上，从空 Git 仓库交给编码 agent 开发 SmolLM2-135M-Instruct。vLLM 和各候选在同一颗卡上依次运行，同一 BF16 权重、8,192 上下文、贪心、关闭前缀复用。为走通编辑与回退，这次把输出长度明确缩短至每题 16 token。8 道 ShareGPT 的输入长度为 39 至 426 token，C1、C8 各跑两次，共 32 条计时请求。模型没有 MTP 头。[冻结的模型版本](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)

| 实现 | C1 输出 t/s | C8 合计输出 t/s | 与 vLLM 整条 token 序列相同的请求 |
| --- | ---: | ---: | ---: |
| vLLM `0.24.0+092c4842.dev` | 410.33 | 2,107.10 | 同题同档两次重复一致 |
| 第 3 轮，首个能完整评测的后端 | 151.96 | 370.15 | 21/32 |
| 第 4 轮 | 131.08 | 321.12 | 20/32 |
| 第 5 轮，含 Triton residual/RMSNorm 融合 | 178.48 | 393.00 | 28/32 |
| 第 6 轮 | 103.46 | 196.64 | 27/32 |

第 1 轮编码服务返回 503。指定可用编码模型后，第 2 轮成功写出后端，加载时访问当前 Transformers 配置中已迁移的 `rope_theta` 字段失败。第 3 轮根据运行堆栈改为读取检查点配置，首次跑完两档真实请求。第 5 轮 C1 和 C8 均为本次所有候选的最高值，相对 vLLM 分别为 −56.50% 和 −81.35%。4 次输出序列仍有分歧，整轮没有产生通过验收的版本，保留的 8 条独立题未启用。[逐轮裁决与测量](results/smollm2-rsi-gb10.json)

在同一条 47-token 输入上，独立 profiler 排除 prefill 后采了 15 个 decode token。第 3 轮和第 5 轮的 `cudaLaunchKernel` 调用数分别为 18,195 和 13,605，CPU self time 分别为 50.75 和 36.25 ms。第 6 轮继续降至 12,255 次，但该轮端到端吞吐回落，CPU 端的 `cudaMemcpyAsync` 在这次 trace 中耗时 42.76 ms。仓库归档包含实际被测源码、Git bundle、每请求输出、复测时延、容器命令与 profiler 数值，可分别核对。此次开发试跑期间完善了诊断和驱动程序，新建实验会连同监督程序和参考实现一起冻结。[原始数据与代码归档](results/smollm2-rsi-gb10.tar.gz)

## 现有 Qwen4 引擎的首次接入

2026-12-05 在本机 node0 用相同的 8 道 ShareGPT 各生成 256 token，单并发和八并发各跑 3 次，共计 48 条请求。双方使用同一个 W4A16 / FP8 PLE 模型和四步 MTP。Agent 从已有 gb10infer 提交 `45e0394` 开始，提供的候选 `f2abfd5` 把 MTP 草稿头改为全词表。线上配置的草稿词表前缀为 32,768。这组数据衡量 agent 候选。首次调用的 13 分钟预算在候选计时期间耗尽，续跑使用同一候选提交和已完成的 vLLM 基线，重新完整测量候选。[候选入口和原始逐请求数据](results/qwen4-rsi-gb10.tar.gz)

| 同卡配置 | C1 输出 t/s | C8 合计输出 t/s | C1 TTFT 中位数 | C8 TTFT 中位数 |
| --- | ---: | ---: | ---: | ---: |
| vLLM `gf247de72b`，四步 MTP | 40.79 | 155.42 | 138 ms | 536 ms |
| agent 候选，四步 MTP | 41.78 | 135.22 | 102 ms | 886 ms |
| 候选吞吐相对 vLLM | +2.42% | −13.00% | | |

C1 逐次吞吐范围为候选 39.66–42.95 t/s、vLLM 40.32–41.56 t/s。C8 的 vLLM 三次为 161.57、135.64、174.20 t/s。计时期间候选验证了 20,198 个草稿 token，vLLM 参考端计数增加 20,260。按首轮预先登记的逐 token 规则，48 条候选序列中只有 1 条和对应的参考输出完全一致，裁决拒绝。vLLM 自身在全部 16 个题目与并发组合中，三次重复都出现了完整序列分歧。完整序列一致率不能直接解释成答题准确率。[逐轮吞吐、TTFT 和一致性](results/qwen4-rsi-gb10.json)

另外用三次参考输出的共同前缀做了事后分析。C1 的 8 道题中有 7 道存在共同前缀，前缀共 207 token。C8 有 6 道，共 146 token。按每题三次重复计数，候选 C1 有 9 条在该前缀中分歧，C8 有 2 条。这个分析保留首轮裁决，并为下一次实验提供验证目标。本机另已初始化 `qwen4-repeat-prefix`，从上述候选 Git 提交开始，在任何新一轮评测前冻结该前缀评分器，日常使用 8 道，最终只对选中的提交复测 992 道。运行上面的 `qwen4_rsi.py` 命令即可启动。
