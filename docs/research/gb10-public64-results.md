# 64 道公开题上的 GB10 推理速度与上下文

同一颗 GB10 上运行 Qwen3.5-9B，原生 vLLM V1 版本为 `0.24.0+092c4842.nv26.7.59534043`。64 道题覆盖 8 类任务，每类 8 题。两侧收到同一批预先分词的 ID，输入长 16–1,307 token。聊天采用关闭 thinking 的 Qwen 模板，HumanEval 保留原始代码补全前缀。全部题都进入主表。贪心生成，遇到对话结束或文本结束 ID 即停，每题最多生成 1,024 token。[原题与选择方法](gb10-public-workloads.md) · [实际逐请求输出与计时（tar.gz）](results/qwen35-public64-raw-gb10.tar.gz)

## 1,024 是从哪里来的

旧的 `bench_native.py` 将两个引擎的 `max_model_len` 都写成 1,024，用于给小负载的对照固定资源参数。混合提示、数字和多语言旧夹具中，最长的“输入＋请求输出”分别是 68、103、102。该设置覆盖那些旧请求。旧 vLLM 日志使用 3 GiB KV 池，当时没有证据要求上下文必须限制到 1,024。新通用吞吐入口默认按模型和缓存适配，历史参数仍可显式指定。对本轮原题，最长的摘要单是输入就有 1,307 token。若硬设 1,024 上下文，预留 256 个输出 token 时有 3 题超出，预留 512 时有 15 题超出。[旧版测量参数](results/qwen35-projection-profile-gb10.json) · [新配置入口](../../benchmarks/engine/bench_config.py)

这里有三个独立的参数。

- **引擎上下文容量。** vLLM v0.24.0 省略 `--max-model-len` 时从模型配置推导，显式 `auto` 或 `-1` 时检查并适配可用 KV 缓存。本轮将两侧 KV 池预算都设为 12 GiB。vLLM 使用 auto，gb10infer 按每 token 的 KV 字节数和模型上限分配共用页池，两侧实际声明的上下文容量均为 **262,144**。该容量是单序列准入上限，起跑并不需要把每条请求补到这个长度。[vLLM 参数文档](https://docs.vllm.ai/en/v0.24.0/configuration/engine_args/) · [Qwen 配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json)
- **负载采样长度。** 同版 vLLM 的 ShareGPT 加载器调用 `is_valid_sequence`，默认跳过输入超过 1,024 或输入加期望输出超过 2,048 的样本。随机数据生成器的输入长度也可单独设置。公开题基准直接提交已校验的 token ID，不使用 ShareGPT 的筛选器。[采样条件](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/benchmarks/datasets/datasets.py#L339-L360) · [ShareGPT 调用](https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/benchmarks/datasets/datasets.py#L1385-L1404)
- **每次请求的输出预算。** 正式 64 题使用 1,024 的 `max_new_tokens`，最长请求的输入加输出预算为 **2,331**。同一内容另有 512 输出预算的先导测量，其长度和输出均不混入下表。缓存容量与请求实际消耗分别记录。文本 EOS 为 248044，聊天结束 ID 为 248046，已修正自研引擎从 tokenizer 配置同时识别聊天结束标记。[公开题基准](../../benchmarks/engine/bench_public.py) · [结束条件](../../src/gb10infer/model.py)

## 64 题闭环回放

离线 `add_request/step` 接口，最多八个在途请求，每完成一条就补下一条。各配置独立进程、串行使用 GPU。两轮 C=8 按总生成 ID 数除以总墙钟秒数计算吞吐，含终止 ID。表中请求/s 另按完成数计算。首 token 延迟（TTFT）从引擎提交到非空 token 事件，TPOT 为每请求首末事件间耗时除以后续 token 数，取逐请求中位数，无 HTTP 或分词时间。两侧打开 CUDA Graph，chunk 256，每步目标 token 预算 512，关闭跨请求前缀复用。自研原先只采用文本配置的 EOS，在聊天自然结束时可能继续生成，现已纳入 tokenizer 的 EOS。两个引擎的正式逐题记录都保留实际返回的终止 ID，同时计算含 EOS 的生成速率和扣掉终止 ID 的速率。只统计由这些请求实际生成的 token，文本解码和评分在计时之后进行。原有服务驻留，GPU 频率未锁定。每个配置先预热，并保留每轮和逐题记录。[运行数据及首个 token 分歧](results/qwen35-public64-gb10.json)

| 模式 | C=8 输出 tok/s | 对 vLLM BF16 两步 | 请求/s | TTFT 中位数 ms | TPOT 中位数 ms | 逐 token 完全匹配 vLLM 两步 | 到输出上限（首轮/64） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM BF16 两步 | 164.00 | +0.00% | 0.437 | 228 | 43.81 | 64/64 | 8 |
| gb10infer BF16 两步 | 182.93 | +11.54% | 0.488 | 106 | 39.44 | 31/64 | 8 |
| gb10infer BF16 自适应两到四步 | 192.35 | +17.29% | 0.511 | 105 | 37.18 | 31/64 | 9 |
| gb10infer 目标层及草稿 FP8，两步 | 290.47 | +77.12% | 0.767 | 66 | 23.71 | 8/64 | 8 |
| vLLM BF16 自回归 | 89.88 | -45.19% | 0.242 | 165 | 75.74 | 31/64 | 8 |
| gb10infer BF16 自回归 | 87.55 | -46.61% | 0.239 | 99 | 76.91 | 28/64 | 8 |

同一引擎内将 BF16 自回归切到 MTP-2，vLLM 的 8 路生成吞吐提高 82.46%，gb10infer 提高 108.93%。自研两步模式包含已实现的草稿词表缩减和延迟 GDN 提交，vLLM 使用原生完整草稿头。FP8 模式也改变目标模型投影。不同输出长度会影响 tok/s 与请求/s，两项指标各自列出。

C=1 将同样的 64 题逐条提交，各测一遍。vLLM 与自研 BF16 两步分别为 25.10 和 31.02 tok/s（+23.59%），逐 token 完全一致 27/64。

### 分任务的 BF16 固定两步对照

每组独立运行八条同类请求，各测一轮。较短请求结束后排空批次，无后续补入。表中的单组吞吐因此与上表的连续补位吞吐口径不同。

| 类别 | vLLM tok/s | gb10infer tok/s | 变化 | vLLM / 自研 TTFT 中位数 ms | 全序列匹配 / 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MT-Bench 首轮 | 80.45 | 95.77 | +19.05% | 168 / 173 | 2 |
| 德译英 | 107.39 | 128.96 | +20.09% | 163 / 146 | 8 |
| 新闻摘要 | 96.04 | 110.95 | +15.52% | 1314 / 1489 | 0 |
| 开放问答 | 56.25 | 69.62 | +23.77% | 134 / 116 | 1 |
| 数学应用题 | 156.22 | 185.34 | +18.64% | 184 / 158 | 4 |
| 带材料问答 | 69.95 | 85.47 | +22.20% | 1149 / 1552 | 4 |
| HumanEval 代码补全 | 192.68 | 201.82 | +4.74% | 344 / 317 | 4 |
| 中文指令 | 97.05 | 90.11 | -7.14% | 186 / 163 | 1 |

### 答案质量抽查

同一组首轮 C=8 输出在计时后单独解码。数学按回复最后的数值对照上游 `####` 答案。新闻用不做词干化的小写英文数字词计算逐题 ROUGE-L F1，再做宏平均。HumanEval 对每题一份贪心续写，在新的顶层定义等常用补全边界截断，然后在隔离的 CPU 子进程跑上游单元测试。每项各 8 题，样本量只适合本批回归。[评分程序](../../benchmarks/engine/score_public.py) · [代码单测执行](../../benchmarks/engine/check_public_code.py)

| 模式 | 数学答对 / 8 | 新闻 ROUGE-L F1 | 代码通过 / 8 |
| --- | ---: | ---: | ---: |
| vLLM BF16 两步 | 8 | 0.159 | 6 |
| gb10infer BF16 两步 | 8 | 0.163 | 6 |
| gb10infer BF16 自适应两到四步 | 8 | 0.162 | 6 |
| gb10infer 目标层及草稿 FP8，两步 | 8 | 0.161 | 6 |
| vLLM BF16 自回归 | 8 | 0.167 | 6 |
| gb10infer BF16 自回归 | 8 | 0.166 | 5 |

## 额外的真实中文长文读入

从 LongBench MultiFieldQA-zh 的 200 份完整材料选取按 Qwen 分词最接近 4,096、8,192 的题以及该集最长题。使用官方模板、同一 tokenizer 和两侧 BF16 MTP-2，不截断。每题先预热后各测两次，单路、最多输出 64 个 token。这组确实执行了长输入，262,144 只记录为配置容量。[LongBench 数据版本](https://huggingface.co/datasets/THUDM/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672) · [题面模板](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/config/dataset2prompt.json) · [回放程序](../../benchmarks/engine/bench_long_public.py)

| 实际输入 token | vLLM TTFT 中位数 s | 自研 TTFT 中位数 s | vLLM / 自研生成 token 数（首轮） |
| ---: | ---: | ---: | ---: |
| 4,133 | 2.265 | 1.830 | 7 / 7 |
| 8,083 | 4.332 | 3.550 | 21 / 21 |
| 9,206 | 5.014 | 4.018 | 10 / 10 |

## 复现主表

沿用 README 中的容器、缓存与模型挂载。示例中的 `$SNAP` 指本机模型快照，`$EXT` 是构建好的自研 CUDA 扩展。先在可联网的主机导出原文，输入 JSONL 可挂载到离线 GPU 容器。历史短负载可用 `bench_native.py --max-model-len 1024` 复现当时的上下文参数。[环境说明](../../README.md)

~~~bash
python3 benchmarks/engine/prepare_public_tasks.py --proxy http://127.0.0.1:17890 --with-references --output /work/public64.jsonl
common=(--model "$SNAP" --tasks /work/public64.jsonl --kv-cache-gib 12 --max-output 1024)
python3 benchmarks/engine/bench_public.py "${common[@]}" --engine vllm --mtp 2 --sweeps 8 1 8 --by-workload --output /work/vllm.json
python3 benchmarks/engine/bench_public.py "${common[@]}" --engine native --extension "$EXT" --mtp 2 --draft-vocab-prefix 32768 --defer-gdn --sweeps 8 1 8 --by-workload --output /work/native.json
python3 benchmarks/engine/compare_public_runs.py /work/vllm.json /work/native.json --output /work/comparison.json
python3 benchmarks/engine/score_public.py --model "$SNAP" --tasks /work/public64.jsonl --output /work/quality.json --code-cases /work/code-cases.json /work/vllm.json /work/native.json
~~~

其中 `--code-cases` 导出候选代码与上游单测。代码通过数来自另一只无网络、非 root、只读文件系统、限时和限资源的 CPU 容器，实际执行 `python3 benchmarks/engine/check_public_code.py /work/code-cases.json --output /work/test-results.json`。生成引擎的计时区间完全在评分之前。
