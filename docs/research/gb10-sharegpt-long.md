# GB10 上的 ShareGPT 长请求

日常 8 条 ShareGPT 请求的输入为 22–403 token。长输入实验从同一上游版本的完整语料中选取 5 条真实首轮提问，按 Qwen3.5-9B 聊天模板分词。按对话 ID 排序并按首轮原文去重后，共有 39,622 个符合条件的提示。分别选择最接近 4,096、8,192、16,384、32,768 和 65,536 token 的完整输入，最后一档实测为该集合最长的 60,012 token。题单固定了对话 ID、原文哈希、分词哈希和实际长度。[长输入题单](../../benchmarks/engine/workloads/sharegpt_long.json)

两端使用同一颗 GB10、同一 BF16 权重、固定四步 MTP、贪心解码、12 GiB KV 预算和分块 prefill。调度预算为 512 token，prefill 块为 256 token。模型上下文配置为 262,144 token。自研使用 32,768 词草稿前缀和延迟 GDN 提交，vLLM 使用原生 MTP。两端分别在独立进程中串行运行，单并发，按输入从短到长回放。每条先用完整输入预热一次，最多输出 16 token，然后将五题按同样顺序计时两轮，每题自然 EOS 或到 1,024 个新 token 即停。模型载入和分词在计时窗口之外。[测速入口](../../benchmarks/engine/bench_public.py) · [两端引擎配置](../../benchmarks/engine/bench_config.py)

## 五个输入长度的结果

速度统一用 t/s（token/秒），每格依次为 vLLM 与自研引擎。每档合并两轮的 token 数与对应耗时。端到端输出速度用实际生成量除以整条请求用时，包含 prefill。解码速度用首 token 之后的生成量除以从首 token 到末 token 的时间。有效输入速度用输入 token 数除以首 token 等待时间（TTFT），包含调度和首 token 生成。[vLLM 原始回放](results/qwen35-sharegpt-long-vllm-mtp4-gb10.json) · [自研原始回放](results/qwen35-sharegpt-long-native-mtp4-gb10.json)

| 输入 token | 有效输入 t/s | 解码 t/s | 端到端输出 t/s | 端到端提升 |
| ---: | ---: | ---: | ---: | ---: |
| 4,100 | 1,492 / 2,209 | 23.51 / 30.66 | 21.45 / 28.23 | +31.63% |
| 8,243 | 1,487 / 2,261 | 22.25 / 33.31 | 18.89 / 27.93 | +47.86% |
| 17,027 | 1,497 / 2,226 | 21.27 / 29.21 | 9.54 / 13.68 | +43.40% |
| 31,539 | 1,454 / 2,128 | 20.28 / 30.87 | 14.20 / 21.35 | +50.38% |
| 60,012 | 1,372 / 1,967 | 18.47 / 27.77 | 10.33 / 15.21 | +47.21% |

### 请求延迟

下表时间取同一请求两轮的中位数。TPOT 是首 token 到末 token 的时间除以后续输出 token 数。五题都生成了至少 64 个 token，可以比较从提交请求到交付相同数量输出的用时。

| 输入 token | 输出 token | TTFT（秒） | TPOT（毫秒） | 到第 64 个 token（秒） | 整条请求（秒） |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,100 | 662 / 650 | 2.75 / 1.86 | 42.53 / 32.61 | 6.00 / 4.13 | 30.86 / 23.02 |
| 8,243 | 688 / 625 | 5.54 / 3.65 | 44.95 / 30.02 | 8.32 / 5.59 | 36.42 / 22.38 |
| 17,027 | 196 / 196 | 11.37 / 7.65 | 47.02 / 34.23 | 14.52 / 10.00 | 20.54 / 14.32 |
| 31,539 | 1,024 / 1,024 | 21.68 / 14.82 | 49.30 / 32.39 | 24.72 / 16.98 | 72.12 / 47.96 |
| 60,012 | 1,024 / 1,024 | 43.75 / 30.51 | 54.14 / 36.01 | 46.58 / 32.52 | 99.14 / 67.35 |

两轮合计 vLLM 用 518.48 秒生成 7,188 个 token，自研用 350.05 秒生成 7,038 个 token。包含读入长提示的端到端输出吞吐由 13.86 升至 20.11 t/s，提升 45.03%。按相同交付长度比较，每题到第 64 个 token 的用时降低 30.20%–32.77%。最长的两题均生成到 1,024 token 上限，整条请求分别节省 33.50% 和 32.07% 的时间。

每个长度对应一道不同的题。两引擎各自的两轮输出均逐 token 一致，跨引擎有 1/5 题整段一致，即 17,027-token 的论文摘要。这次只测服务时间和输出长度。vLLM 在数据落盘后的 Python 退出清理阶段记录了一条 `UnicodeDecodeError`，容器退出码为 0。两份原始回放均已核验每轮的请求顺序、输入 token 哈希、输出计数和终止条件。

## 短输入生成长回答

另从既有的日常 8 题中取出两端都实际生成满 1,024 个新 token 的请求，输入分别为 27 和 92 token。这两条请求在 vLLM 的用时分别为 39.82 和 45.06 秒，自研分别为 25.59 和 30.64 秒。合计交付同样的 2,048 个 token，按两条请求时长之和计算，自研为 36.42 输出 t/s，vLLM 为 24.13，提升 50.97%。每条各测一轮。[原始 vLLM 回放](results/qwen35-sharegpt-quick8-vllm-mtp4-gb10.json) · [原始自研回放](results/qwen35-sharegpt-quick8-native-mtp4-default-gb10.json)

## 复现

沿用项目 README 中的 `work`、`run`、`rev` 和 `image`。`--source` 指向本地缓存的锁定版本原文，也可通过准备程序的 `--proxy` 参数下载。长输入 JSONL 单独导出。[容器与权重挂载](../../README.md#在本机运行)

~~~bash
source_file="${XDG_CACHE_HOME:-$HOME/.cache}/gb10infer/sharegpt-v1/ShareGPT_V3_unfiltered_cleaned_split.json"
python3 benchmarks/engine/prepare_sharegpt.py --long-inputs --source "$source_file" \
  --output "$work/long-inputs.jsonl"
long_bench=(/project/benchmarks/engine/bench_public.py --model "/weights/snapshots/$rev"
            --tasks /work/long-inputs.jsonl --num-prompts 5 --sweeps 1 1 --mtp 4 --max-output 1024)
"${run[@]}" --network none -e VLLM_NO_USAGE_STATS=1 -e VLLM_ENABLE_V1_MULTIPROCESSING=0 \
  --entrypoint python3 "$image" "${long_bench[@]}" --engine vllm --output /work/long-vllm.json
"${run[@]}" --network none --entrypoint python3 "$image" "${long_bench[@]}" \
  --engine native --extension /work/ops/gb10_mtp.so --output /work/long-native.json
python3 benchmarks/engine/compare_public_runs.py "$work/long-vllm.json" "$work/long-native.json" \
  --output "$work/long-comparison.json"
~~~
