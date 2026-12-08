# 量化 Qwen3.5-9B 的 GDN 输入投影后的 GB10 单并发性能

在基线 `8a38b81` 上，目标主干的 24 个 Gated DeltaNet 输入投影每个验证步合计耗时 10.78 ms。每层一次矩阵乘输出 12,352 列，按 QKV、z、b、a 排列。实现 `fcc500e` 的 `--gdn-input-w4a16` 在加载时将这 24 块权重打包一次，沿用引擎现有的 Marlin NVFP4 算子与 BF16 激活。生成、分块 prefill 和 CUDA Graph 都执行同一组打包权重。GDN 的输出投影和目标 LM head 在两种实测配置中均为 BF16。[上轮 Nsight 定位](gb10-w4a16-single-profile.md) · [模型加载与执行](../../src/gb10infer/model.py) · [vLLM 的 W4A16 后端](https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/modelopt.md)

## 端到端结果

| 工作负载 | 原有 W4A16 | 增加 GDN 输入 W4A16 | 吞吐变化 |
| --- | ---: | ---: | ---: |
| 8 条 ShareGPT 顺序请求，输出 t/s | 61.32 | **72.94** | **+18.95%** |
| 同 8 条同时提交，总输出 t/s | 331.70 | **374.39** | **+12.87%** |
| 单条 4,100-token 输入，每次生成 1 token，输入 t/s | 2,704.7 | 2,773.4 | +2.54% |

单并发两轮基线分别是 61.26、61.38 t/s，新版是 72.82、73.06 t/s。单并发 MTP 接受率由 47.45% 变为 47.08%，平均每轮交付 2.88 与 2.87 token。4,100-token 单输出请求每版测四次，平均整请求时间分别为 1.516、1.478 s。

2026-12-03，同一颗 GB10，同一模型 revision `c2022362`，主干 MLP、原生四步 MTP 的草稿和草稿词表前缀都使用原有 W4A16。两端都启动本仓库的 HTTP 服务，使用相同的 8 个槽、512 页物理 KV（8,192 token）、262,144 的模型上下文、256-token 的 prefill 块和 512-token 的调度预算。预热后按基线、候选、候选、基线的顺序回放。表中前两行每题固定输出 256 token，每档每个版本共 4,096 个输出 token，吞吐为总输出除以总墙钟。第三行是总输入除以单输出请求的总墙钟，包含 HTTP 和首 token 投影。GPU 频率由系统调节。[冻结题单](../../benchmarks/engine/workloads/sharegpt_1000.json) · [4,100-token 题来源](../../benchmarks/engine/workloads/sharegpt_long.json)

最初的一次基线在进程生命周期中观察到另有 4,580 个输入、212 个输出 token，整次排除。正式计时前后逐窗口核对原生服务与 vLLM 的累计计数、在途连接与等待请求，结束后再读取一次，重叠窗口重测。归档保存被排除的观测、正式两端逐请求响应哈希、计数器快照以及回放脚本。[原始记录](results/qwen35-gdn-input-w4a16-gb10.tar.gz)

## 投影和固定前缀核验

| 24 层 GDN 输入投影的 CUDA Graph，单次遍历全部权重 | BF16 | W4A16 |
| --- | ---: | ---: |
| 5 行 | 10.27 ms | 3.11 ms |
| 40 行 | 11.49 ms | 3.42 ms |
| 256 行 | 13.36 ms | 12.51 ms |
| 512 行 | 15.42 ms | 23.58 ms |

5 行对应单请求四步 MTP 验证，用 24 块真实权重连续计算，耗时缩短 69.7%。512 行批量 prefill 的投影耗时增加 53.0%，单并发的默认 prefill 块最多 256 行。两种形状的行为解释了单并发解码与长输入首 token 收益不同。小 KV 池的实测引擎加载完成、清空 allocator 空闲块后，PyTorch 已分配 CUDA 内存从 11.24 降至 9.61 GiB，减少 **1.62 GiB**。

另在每道题已生成至少 64 个 token 以后，计 12 轮目标验证，8 题共 96 轮。CUDA event 计得目标前向从 **32.89 降到 25.50 ms/轮**，整轮墙钟从 47.08 降至 39.68 ms。全词表头在两次测量中分别是 8.41、8.46 ms。带打点和预热回放的输出 token 哈希在各自配置内逐题相同。

在 30 条相同序列的 469 个固定前缀位置上，原有配置与 BF16 参考的目标 top-1 匹配 441/469，新版匹配 445/469。平均 KL 从 0.03376 到 0.02806，下一 token 的平均 NLL 从 1.43149 到 1.42324。两种量化配置彼此的目标 top-1 相同 436/469，8 题单并发首轮的完整输出正文哈希有 0/8 相同。另在仓库冻结的 8 道 Spec-Bench 数学应用题上，单并发贪心生成至 EOS 或 1,024 token，按上游答案的最后数值评分，基线 8/8，新版 8/8。这些数只覆盖上述前缀和题目。[数学题来源](../../benchmarks/engine/workloads/public_tasks_64.json) · [数字提取规则](../../benchmarks/engine/score_public.py)

29 项回归测试在 GB10 上通过。新增用例检查只有目标 GDN 输入被选中量化，并对真实权重的 QKV、z、b、a 首尾行独立解包，核对数值及 GDN 内核读取的行步长。[数值与布局测试](../../tests/test_nvfp4.py)

流式聊天服务的新启动配置启用了 GDN 输入 W4A16，独立 Codex 客户端也复用这个服务。常驻进程继续使用启动时的权重。通用 Python API 与引擎命令行保留显式量化开关。

## 复现

在已配置本仓库的 GB10 容器中，`gb10infer generate`、`gb10infer serve` 均接受 `--gdn-input-w4a16`，Python 对应参数为 `Engine(..., gdn_input_w4a16=True)`。下面使用同一份 BF16 safetensors 和预编译扩展启动本次量化配置。为量化分配的权重只存在于运行时。

```bash
python3 -m gb10infer serve --model "$SNAP" --extension "$EXT" \
  --max-model-len 262144 --max-seqs 8 --cache-pages 21845 \
  --chunk-size 256 --token-budget 512 --mtp-depth 4 --defer-gdn \
  --draft-vocab-prefix 32768 --mlp-nvfp4 w4a16 --mtp-w4a16 \
  --gdn-input-w4a16 --host 127.0.0.1 --port 8000
```

复现基线时去掉 `--gdn-input-w4a16`。日常回放与固定前缀校验也可使用相同开关。核对已归档数据只需在解压目录运行 `python3 -B analyze.py`，输出的 `summary.json` 可与仓库的 JSON 逐字节比较。[基准客户端](../../benchmarks/engine/bench_public.py) · [固定前缀对照](../../benchmarks/engine/bench_projection_quality.py) · [结果汇总](results/qwen35-gdn-input-w4a16-gb10.json)
