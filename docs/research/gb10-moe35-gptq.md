# Qwen3.5-35B-A3B 在 GB10 上的 GPTQ-Int4 推理

本轮使用 Qwen 官方发布的 `Qwen3.5-35B-A3B-GPTQ-Int4`，revision `3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b`。从模型仓库下载 14 个 safetensors 分片并逐一核对 LFS SHA-256。权重范围依据实际 tensor 名称、类型和打包方式核验。9B 实验使用的 NVFP4 与这次的对称 GPTQ INT4 采用不同编码。[官方模型卡](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-GPTQ-Int4) · [固定的量化配置](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-GPTQ-Int4/blob/3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b/config.json)

## 量化与执行范围

| 部位 | 实现 |
| --- | --- |
| 40 层目标模型的路由专家 | 每层 256 个专家，每个 token 选 8 个。三个专家矩阵共 32,212,254,720 个参数，使用对称 INT4，分组大小 128。加载时将 GPTQ 权重重排到 Marlin 布局，将分组 scale 从 FP16 转为 BF16，前向使用 BF16 激活。 |
| 路由与共享专家 | router 以 BF16 做线性投影，FP32 softmax 后取前 8 名并重新归一化，按模型的 BF16 边界舍入概率。共享专家处理每个 token，经独立 sigmoid 门控再与路由专家结果相加。 |
| 注意力与缓存 | 30 层 Gated DeltaNet 和 10 层全注意力，16 个查询头、2 个 KV 头。全注意力使用分页 BF16 KV，每个请求另存 GDN 递归和卷积状态。沿用分块 prefill、连续批处理和投机拒绝后的状态提交。 |
| 输出头和草稿 | embedding、目标输出头和原生 MTP 专家采用 checkpoint 中的 BF16 权重。固定四步 MTP 默认使用 32,768 词的草稿前缀与稀疏尾部候选，目标按全部 248,320 词验证。 |

模型前向和调度在 gb10infer 中执行，主干专家 GEMM 使用镜像中的 vLLM Marlin，MTP 专家使用其 BF16 grouped MoE 内核。自研加载器验证每个专家的打包形状、固定零点和分组索引。9B 的 CUDA 扩展处理 4,096 列，35B 的 2,048 列路径使用 Triton 实现残差加法与 RMSNorm。另一处融合将共享专家门控的 sigmoid、乘法与路由专家加法放进一次启动，显式保留两次 BF16 舍入。[自研前向](../../src/gb10infer/model.py) · [专家实现](../../src/gb10infer/moe.py) · [Transformers 的 Qwen3.5 MoE](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py) · [vLLM Marlin 接口](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py)

## 单层专家核验

第 6 层使用真实专家权重。5 行 BF16 输入、每行 8 个专家，独立解包 INT4 后用 FP32 逐专家计算作为参考。Marlin 输出的相对 L2 误差为 0.00586，最小行余弦相似度为 0.999982。这项检查衡量执行内核对同一组量化权重的误差。[独立解包和共享专家测试](../../tests/test_moe35.py)

固定 5 行和 40 次路由，在 CUDA Graph 中重复访问同一层。全部指向相同 8 个专家时中位数为 0.026 ms，分布到 38 个专家时为 0.279 ms。40 行输入下，两种分布分别为 0.087 和 1.341 ms。这里较小的专家集合可以反复命中缓存。下文的真实解码会依次访问 40 层权重。

## 同机端到端测量

单颗 NVIDIA GB10，驱动 580.159.03，vLLM 镜像版本 `0.24.0+092c4842.nv26.7.59534043`。两边回放同一批冻结 ShareGPT token ID，8 题输入共 1,036 token，单题 22–403 token。每题贪心输出 256 token，忽略 EOS。t/s 为总输出 token 数除以本机 HTTP 墙钟，包含 prefill、调度、解码、文本返回。常驻服务在计时窗口前后和延迟复查时均无新请求。各项计时均在预热后进行。[冻结题单](../../benchmarks/engine/workloads/sharegpt_1000.json)

| 配置 | 单并发输出 t/s | 八并发总输出 t/s | 单并发每轮解码交付 token |
| --- | ---: | ---: | ---: |
| 自研，未融合的残差归一化和共享专家门控，四步 MTP | 82.14 | 240.97 | 3.09 |
| 自研，只融合残差归一化，四步 MTP | 86.60 | 242.65 | 3.11 |
| 自研，两项融合，四步 MTP | 87.09 | 251.51 | 3.11 |
| 自研，两项融合，关闭 MTP | 43.07 | 181.13 | 1.00 |
| vLLM，原生四步 MTP，5 GiB KV 池 | 57.53 | 226.31 | — |

自研两项融合相对 vLLM，单并发 +51.37%，八并发 +11.13%。两边同一量化 checkpoint、BF16 激活与 KV、8 个请求槽、8,192 上下文、512-token 调度预算、256-token prefill 块。自研草稿从 32,768 个连续词和验证器提供的尾部候选中选词，vLLM 使用其原生 MTP 草稿策略，两边的目标验证都覆盖全部 248,320 词。vLLM 的 C1/C8 两轮分别提议 5,004/5,172 个 token，接受 2,853/2,813 个。[vLLM 的 Qwen3.5 MTP 实现](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py)

两个引擎的混合缓存分配策略不同。自研的 2,978 个 KV 页约 1 GiB，在八路稳态验证时逐轮检查了 8 条均处于 active。vLLM 的日志显示，为兼容递归状态，attention 页对齐到 1,088 token。先给 vLLM 1 GiB 时测得 55.90/99.49 t/s，服务日志多次出现仅 2 条正在执行、其余等待。上表给 vLLM 5 GiB，两次八并发回放的运行请求峰值为 8 和 8，累计抢占计数均为 0。归档保留两种预算的逐请求数据。

三种自研四步配置以正序、反序各测一次，切换时清空 CUDA Graph 并重新预热。相对同一自研引擎的未融合基线，最终 C1/C8 为 +6.02%/+4.37%。未融合 C8 两次分别为 221.93 和 263.58 t/s，最终版为 254.98 和 248.13 t/s。不同 HTTP 准入批次会影响专家分组与草稿接受，C8 的融合增益仍需更大题集确认。关闭草稿另测一轮，四步 MTP 相对这轮 C1/C8 为 +102.18%/+38.86%。

另取一条完整 4,100-token ShareGPT 长请求，单并发、17 个 prefill 块、64 个输出 token。两轮平均首 token 1.754 s，含 prefill 的输出为 24.31 t/s。这一档测的是自研引擎内的请求墙钟。

临时 vLLM 服务退出时，PyTorch 清理日志出现 UTF-8 解码异常（stock-server.log）。逐请求记录、四轮计时和固定前缀对照均已在停止服务前写入并通过复算。

## 输出核验与重复回放

最初使用 Marlin 默认的专家内 token 排列。同一输入、相同路由权重和专家 ID，重复前向第一次观测到张量差异的位置在路由专家输出。默认排列下，相同前缀的两轮目标 top-1 仅 1,008/1,036 一致，256-token C1 重复回放有 0/8 条正文哈希相同。固定每个专家内的 token 顺序后，正式路径为 1,036/1,036，256-token C1 两次共有 8/8 条相同。该变化把参与同一 GEMM 分块的行固定下来。上游也记录了 Marlin 的类似现象。[vLLM 问题记录](https://github.com/vllm-project/vllm/issues/52525)

固定八条请求同时入队，预热与正式采样的整段 token 哈希 8/8 一致。独立经 HTTP 发起八路并发、运行至 256 token 时，两轮正文哈希一致的为 0/8 条。专家内排序保证给定批次的顺序，动态准入仍可能改变批次形状。

- 相同量化 checkpoint、相同输入前缀，自研与 vLLM 目标 top-1 匹配 1,001/1,036（96.62%）。两个独立 vLLM 进程在 1 和 5 GiB 设置下互相比对，匹配 1,007/1,036。
- 自研单并发开启和关闭四步 MTP，前 32 个输出 token 完整相同的有 4/8 条。自研四步与 vLLM 四步相同的有 3/8 条。浮点归约、批次形状和草稿接受路径会影响后续续写。
- 在同一自研目标上，仅融合归一化与两项都融合的固定前缀 top-1 匹配 1,036/1,036，未融合版本匹配 1,006/1,036。8 道带标准答案的 Spec-Bench 数学题，自研四步生成至 EOS 或 1,024 token，最后数值正确 8/8。量化相对原始全 BF16 模型的质量损失仍待独立评测。

35B 的 379-token 请求曾触发 FlashInfer FA2 的 split-KV 临时空间溢出。35B 现用 128 MiB 工作区，对该类分配失败使用无 split 的计划复算。回归使用 1 MiB 工作区运行 256+123 token 并核对两头 KV 的输出，也验证了专家内排序的热点、补齐和大批次路径。9B 与 35B 的全套 35 个测试均通过。[缓存计划](../../src/gb10infer/cache.py) · [分块和 KV 测试](../../tests/test_hybrid.py) · [专家测试](../../tests/test_moe35.py)

## 稳态瓶颈

Nsight Systems 在每条请求生成至少 64 个 token 后捕获 12 轮目标验证，C1 取冻结首题，C8 取全部 8 题。CUDA event 阶段时间含流上等待。另一次采样在 40 个目标层各记录 8 轮实际路由。下表的 GPU 活跃占比是设备 kernel、memcpy 和 memset 时间的并集除以窗口墙钟。

| 并发 | 目标主干 ms/轮 | 目标词表头 ms/轮 | 四次草稿前向 ms/轮 | 草稿选词 ms/轮 | 每层访问不同专家均值 | GPU 活跃占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 26.33 | 4.27 | 3.62 | 2.53 | 23.1 | 86.2% |
| C8 | 62.51 | 4.65 | 10.32 | 2.90 | 119.8 | 92.7% |

| 设备 kernel 分类 | C1 ms/轮 | C8 ms/轮 |
| --- | ---: | ---: |
| 稠密 GEMM/GEMV | 21.704 | 23.942 |
| INT4 路由专家 GEMM | 6.946 | 33.677 |
| BF16 MTP 专家 GEMM | 1.262 | 7.186 |
| 专家对齐 | 0.152 | 0.171 |
| 固定专家内行顺序 | 0.045 | 0.072 |
| 残差加法与 RMSNorm | 0.159 | 0.242 |
| 共享专家门控合并 | 0.037 | 0.049 |

C1 的稠密矩阵乘占验证轮墙钟 56.8%，全词表目标头单独耗时 4.27 ms。下一轮先拆测 GDN 输入投影和目标头的读流量及 W4A16 误差。CPU 线程每轮在 CUDA 同步或拷贝 API 中耗时 32.22 ms，其中 31.82 ms 与设备活动重叠。

C8 首要开销是路由专家的两次 INT4 GEMM，占墙钟 40.9%。每轮每层 320 个路由项平均分散到 119.8 个专家。适合用真实路由的分布复测小矩阵分块和权重读取，保留确定性排序作对照。当前采集没有 DRAM 带宽或 Tensor Core 利用率计数，GPU 活跃比例衡量的是时间覆盖。

独立 CUDA Graph 微基准的 5 行输入上，残差归一化 14.91 → 1.57 微秒，共享门控合并 3.58 → 1.02 微秒。合并内核显式保留 BF16 中间结果并禁用乘加收缩。Nsight Systems 2025.3.2 在本机 CUDA 13.3 驱动上使用其 13.1 追踪库，报告部分 CUDA/NVTX 事件可能缺失，统一内存追踪不可用。原始诊断、两个窗口及 12 轮计数均随报告归档。

## 显存占用与 vLLM 普通解码

12 月 4 日在同一台 GB10 上分别启动三个计算进程。自研四步 MTP 的模型权重按 GPU storage 去重合计 **21.60 GiB**，包含主干和 MTP，其中主干路由专家的 INT4 权重及 scale 合计 15.47 GiB。每个 token 在每层选 8 个专家，但该层全部 256 个专家的权重都常驻。GB10 的 CPU 与 GPU 共用系统内存。[NVIDIA DGX Spark 内存规格](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)

模型加载完、首次捕获 CUDA Graph 前，自研的 PyTorch 已分配 23.33 GiB。这里包含 1.00 GiB 的分页 KV、0.59 GiB 的 GDN 状态与投机回滚记录，以及算子工作区等。下表是在 HTTP 回放期间用 `nvidia-smi --query-compute-apps` 测到的计算进程 GPU 内存，包含驱动和分配器保留空间。按容器 cgroup 筛选 PID，约每半秒采样一次，表中为各档采样最大值。峰值另受上下文、槽数、KV 预算和预热形状影响。

| 引擎 | KV 预算 | 单并发进程显存 | 八并发进程显存 |
| --- | ---: | ---: | ---: |
| 自研，四步 MTP | 1.00 GiB | 24.01 GiB | 24.03 GiB |
| vLLM，普通解码 | 5.00 GiB | 26.05 GiB | 26.05 GiB |
| vLLM，四步 MTP | 5.00 GiB | 27.79 GiB | 27.79 GiB |

自研另从 PyTorch 读取了窗口内的精确 allocator 峰值。C1/C8 的 allocated 分别为 23.41/23.44 GiB，reserved 分别为 23.66/23.68 GiB。各并发档使用相同启动预算，8 条请求共享模型权重和池。

vLLM 普通解码在日志中的 resolved speculative config 为 `None`，同一组 8 条 ShareGPT、每题 256 个输出，两轮合计为 **38.08/196.09 t/s**（C1/C8）。同日四步 MTP 复测为 **57.17/222.19 t/s**，分别提高 50.15% 和 13.31%。两种配置在两轮 C8 均实测到 8 条同时运行，累计抢占计数为 0。vLLM 记录的模型加载内存分别为 20.21 GiB 和 21.79 GiB，额外配置 5 GiB KV。上表的进程数值直接来自外部采样。

本次 vLLM 四步日志把 CUDA Graph 捕获前后的内存差值记录为 -0.12 GiB。表中使用独立的计算进程采样值。

普通解码进程在数据保存并停止服务后，PyTorch 的退出日志出现 UTF-8 解码异常。四轮请求、服务计数和外部显存采样都已完整记录。

解包后执行 `python3 -B summarize_memory.py` 可重算吞吐和显存，`README-memory.md` 给出了 GPU 回放命令。[追加汇总](results/qwen35-35b-a3b-gb10-memory.json) · [显存采样、原始日志和脚本](results/qwen35-35b-a3b-gb10-memory.tar.gz)

## 复现

实现提交 `7a4f18b`。14 个权重分片含视觉与 MTP，共 22.74 GiB。自研引擎加载和权重重排 84.9 s，CUDA Graph 捕获前 PyTorch 当前已分配 23.33 GiB，含 GDN 状态和 1023.7 MiB 的 KV 池。另一次从下列 Docker 命令启动至 `/v1/models` 就绪为 88.1 s，首条中文 SSE 请求从发出到流结束共 10.2 s，返回 20 个非空片段并正常结束。模型配置的最大上下文为 262,144，单请求占满时四步配置需要约 5.5 GiB 的 BF16 KV，GDN 状态和工作区另计。此次实际长请求测到 4,100 输入 token。

从仓库根目录运行下列命令，使用已经下载的 GPTQ 快照。服务监听 `127.0.0.1:18236`。[镜像准备](../../README.md#在本机运行) · [固定权重版本](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-GPTQ-Int4/tree/3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b)

~~~bash
rev=3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b
docker run --rm --gpus all --shm-size=1g --network host -w /project \
  -e PYTHONPATH=/project/src -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=2 \
  -e XDG_CACHE_HOME=/work/.cache -e TRITON_CACHE_DIR=/work/triton -e FLASHINFER_WORKSPACE_BASE=/work \
  -v "$PWD:/project:ro" -v "$HOME/models/qwen3.5-35b-a3b-gptq-int4:/weights:ro" \
  -v gb10infer-moe35-cache:/work --entrypoint python3 local/vllm-qwen35:26.07-xgrammar-0.2.4 \
  -m gb10infer serve --model "/weights/$rev" --host 127.0.0.1 --port 18236 \
  --max-model-len 8192 --cache-pages 2978 --max-seqs 8 --chunk-size 256 --token-budget 512 --mtp-depth 4
~~~

另开一个终端发送流式聊天请求。

~~~bash
curl --noproxy '*' -fsSN http://127.0.0.1:18236/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-35B-A3B-GPTQ-Int4","messages":[{"role":"user","content":"用一句中文解释为什么二分查找要求数组有序。"}],"temperature":0,"max_tokens":96,"stream":true}'
~~~

保存的逐请求记录足以在 CPU 上复算汇总。在仓库根目录运行以下命令。`experiment.py`、`stock.py` 和启动脚本保留了本机 GPU 回放参数，`moe35.nsys-rep` 可在 Nsight Systems 打开。[汇总 JSON](results/qwen35-35b-a3b-gptq-gb10.json) · [原始记录与脚本](results/qwen35-35b-a3b-gptq-gb10.tar.gz)

~~~bash
repo=$PWD
work=$(mktemp -d)
tar -xzf "$repo/docs/research/results/qwen35-35b-a3b-gptq-gb10.tar.gz" -C "$work"
(cd "$work" && python3 -B results.py)
cmp "$work/summary.json" "$repo/docs/research/results/qwen35-35b-a3b-gptq-gb10.json"
~~~
