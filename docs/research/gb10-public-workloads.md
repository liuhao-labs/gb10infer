# Qwen3.5-9B 引擎测速用哪些公开题

vLLM 和 SGLang 都用 ShareGPT 式对话压服务。要判断 MTP 是否提高吞吐，还要覆盖草稿难以预测的输出，例如开放写作、代码和跨语言回答。此前的数字续写可保留为高接受率对照，通用吞吐结论应以公开任务和真实服务负载为依据。[vLLM v0.24.0 基准指南](https://docs.vllm.ai/en/v0.24.0/benchmarking/cli/) · [SGLang 服务压测](https://github.com/sgl-project/sglang/blob/2cbc6d00535a7fa725ccdb672473de23f09c2079/docs/docs/developer_guide/bench_serving.mdx)

## 社区实际使用的负载

| 想回答的问题 | 公开做法 | 在本项目中的用途 |
| --- | --- | --- |
| 正常聊天服务能扛多少并发？ | vLLM 的 ShareGPT 采样器取第一条用户输入和对应回复，默认用后者的 token 数设置期望输出长度。SGLang 的服务压测也默认读 ShareGPT 对话对。 | 从同一批真实用户提示分别打两个服务，记录输入长度、实际输出长度、输出 tok/s、TTFT 和 TPOT。参考回复只用于统计长度。多轮会话另设回放。[vLLM 采样源码](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/benchmarks/datasets/datasets.py#L1340-L1413) · [SGLang 文档](https://github.com/sgl-project/sglang/blob/2cbc6d00535a7fa725ccdb672473de23f09c2079/docs/docs/developer_guide/bench_serving.mdx) |
| 哪种任务能从 MTP 获益？ | Spec-Bench 有 480 条记录，每类 80 条，覆盖 MT-Bench 多轮对话、德译英、新闻摘要、开放问答、数学应用题和带检索材料的问答。EAGLE 官方也给出了在 MT-Bench 上测加速比的用法。 | 对每一类在相同输入上比较 MTP 关、固定两步、自适应。记录草稿接受率、每次目标前向实际交付的 token 数，以及整请求耗时。[Spec-Bench 原题](https://github.com/hemingkx/Spec-Bench/blob/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl) · [EAGLE 官方评测](https://github.com/SafeAILab/EAGLE#evaluation) |
| 输出可预测性和上下文长度变化时，收益是否还在？ | NVIDIA SPEED-Bench 的 Qualitative 集有 11 类、每类 80 条。Throughput 集提供固定输入长度和三种输出熵分组。SGLang 已支持用 Throughput 集压测。 | Qualitative 用于比较不同内容下的接受率。Throughput 用于控制输入长度后测速度。实查固定版本原始 Qualitative Parquet，880 条中有 494 条至少一个 turn 含待回源的占位文本。正式使用须用上游准备脚本还原，并核对剩余占位数。[NVIDIA 数据卡](https://huggingface.co/datasets/nvidia/SPEED-Bench/blob/fa4e669bee2a4393c56aa8ed05a7c667897f9590/README.md) · [NVIDIA 准备工具](https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/specdec_bench) |
| 8B 左右的模型有没有标准化服务任务？ | MLPerf Inference 5.1 的 Llama 3.1-8B 做 CNN/DailyMail 新闻摘要，官方统计平均输入 778、输出 73 token，还设 ROUGE 质量约束。 | 用同一篇新闻测首 token、摘要生成速度和摘要质量。Qwen 的 token 长度要重新计算，并按本机实际执行的条件报告。[MLCommons 原文](https://mlcommons.org/2025/09/small-llm-inference-5-1/) |
| 长文 prefill 会把在途请求卡多久？ | LongBench v1 提供中文 MultiFieldQA-zh 长文问答、DuReader 多文档问答，两项各有 200 题，还有中文会议摘要 VCSUM。 | 保留原文和查询，按 Qwen 实际输入 token 分桶。在短对话解码时插入长请求，对照 chunk 256 与整段 prefill，量新请求 TTFT 和在途请求最长输出间隔。[LongBench 任务表](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/task.md) |

## 具体题目与题号

下表是原题任务的中文转述。运行时使用上游原文。原始数据中的参考答案、测试代码和证据标注按各数据集的原用途保留在评估侧。RAG 题的检索材料是题面的一部分。

| 来源与题号 | 原题要求做的事 |
| --- | --- |
| MT-Bench 82 | 给主管写短邮件，为季度财报的数据分析、呈现方式和结论征求反馈。第二轮请模型评价自己刚写的邮件。[FastChat 原题](https://github.com/lm-sys/FastChat/blob/587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data/mt_bench/question.jsonl#L2) |
| MT-Bench 121 | 用 Python 统计一个目录下所有文本文件中出现最多的五个词。第二轮追问能否并行化。[FastChat 原题](https://github.com/lm-sys/FastChat/blob/587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data/mt_bench/question.jsonl#L41) |
| HumanEval/0 | 按给定函数签名和说明补全 Python 函数，判断浮点数列表中是否有两个元素之间的距离小于指定阈值。需要核验质量时，再用官方测试算 pass@1。[HumanEval 原题与评估器](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf) |
| Spec-Bench 402 | 根据 Hallie 在周二、周四的练舞时长以及周六与周二的倍数关系，算出每周总时长。[数学题原文](https://github.com/hemingkx/Spec-Bench/blob/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl#L322) |
| Spec-Bench 481 | 阅读题目提供的森林相关材料，归纳森林对人类有哪些用途。保留全部材料才能测到真实的预填充成本。[RAG 原题](https://github.com/hemingkx/Spec-Bench/blob/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl#L401) |
| AlignBench 428 | 根据客户来信，以客服身份写一封简洁、专业的中文回复邮件。AlignBench v1.1 的公开文件共 683 题，覆盖 8 个中文能力类别。[中文原题](https://github.com/THUDM/AlignBench/blob/650591371822a1e04446af656ba3792ea3d5c2bb/data/data_v1.1_release.jsonl#L486) |

## 本项目可立即取用的 64 条请求

从 Spec-Bench 的六类各取 8 题，另外选 8 道 HumanEval 函数补全、8 道 AlignBench 中文指令。MT-Bench 的 8 道分属八个原始类别，本清单只取首轮。中文也按八个原始类别各取一道。部分题号固定为上表的示例，其余按清单中的固定种子和 ID 哈希选择。选题未使用模型回答或草稿接受率。这 64 题适合快速回归，每类 8 个样本不足以估计服务 p95。[题号、源版本、哈希和逐题长度](../../benchmarks/engine/workloads/public_tasks_64.json)

| 类别（各 8 题） | Qwen 输入 token 最短 / 中位 / 最长 |
| --- | ---: |
| MT-Bench 首轮 | 33 / 46 / 172 |
| 德译英 | 33 / 48 / 78 |
| 新闻摘要 | 365 / 688.5 / 1,307 |
| 开放问答 | 22 / 23.5 / 30 |
| 数学应用题 | 42 / 66 / 119 |
| 检索材料问答 | 630 / 676 / 835 |
| 代码补全 | 57 / 111 / 304 |
| 中文指令 | 16 / 48 / 438 |

用项目现有 Qwen3.5-9B 快照分词。聊天使用原始首轮、关闭 thinking 并添加 generation prompt，HumanEval 使用原始代码补全前缀。没有截断。沿用旧基准的 1,024 上下文上限，即便只预留 256 个输出 token，也会有 3 条放不下。对这批首轮请求，上限 2,048 可以容纳全部输入并预留 512 个输出 token。

以下命令在项目根导出原题 JSONL。脚本只用 Python 标准库，校验三个上游文件和各题正文的 SHA-256。每行包含题号、任务、chat 或 completion 格式、原始 prompt 和对应的 Qwen 输入长度。也可以用 `--source-dir` 读取已经下载的原始文件。公开题已在同一颗 GB10 上用 vLLM 和自研引擎完整回放。[64 道公开题实测及上下文设置](gb10-public64-results.md) · [导出程序](../../benchmarks/engine/prepare_public_tasks.py)

~~~bash
python3 benchmarks/engine/prepare_public_tasks.py --proxy http://127.0.0.1:17890 --output /tmp/gb10-public-tasks.jsonl
~~~

**建议的报告口径。** 比较自研和 vLLM 时，冻结同一批实际输入 token ID、精度、chat 模板和采样参数。任务表按自然 EOS 结束，给出实际输出数和达到上限的比例，分开报 C=1、C=8 的输出 tok/s、TTFT、TPOT、MTP 接受率与目标前向步数。用足量 ShareGPT 请求单独跑服务延迟分位数，固定并发或到达率并注明。另测 chunked prefill 时按实际长度分桶。若为隔离算子成本另行固定输出长度，在结果表中单列。FP8 对照同时看任务质量，例如代码单测、数学答案命中和摘要 ROUGE。
