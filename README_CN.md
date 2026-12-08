# gb10infer

[English](README.md) | **中文**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![vLLM 上游 PR](https://img.shields.io/badge/vLLM_PR-%2372813-green.svg)](https://github.com/vllm-project/vllm/pull/72813)

`gb10infer` 是专为 **NVIDIA DGX Spark（GB10，SM121，128 GB LPDDR5X 统一内存，273 GB/s）** 编写的高性能原生文本推理引擎，完整支持单机与**双机 200 Gb/s ConnectX-7 RoCEv2** 集群部署。

引擎内置连续批处理、分块 Prefill、分页 KV/GDN 状态缓存、原生四步多 token 预测（MTP-4）、OpenAI 兼容流式 HTTP 服务，以及面向 UMA 架构自研的**零拷贝双路 RDMA CUDA 扩展**，重点针对以下两个模型深度优化：
- **Qwen4-35B-A3B（`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`）**：40 层混合 MoE（30 层 GDN + 10 层 QSA 稀疏注意力、256 选 8 INT4 路由专家、20.48 GiB FP8 n-gram PLE、HyperConnection、原生 4-Step MTP）
- **Qwen3.5-9B（`Qwen/Qwen3.5-9B`）**：32 层稠密混合 GDN + 全注意力，支持 W4A16 量化与原生 4-Step MTP

> **上游 vLLM 贡献**：我们已将本项目中通用的零拷贝多路 UMA RDMA 集合通信层（`UmaRdmaCommunicator`）抽取并提交给 vLLM 上游（[**vllm-project/vllm#72813**](https://github.com/vllm-project/vllm/pull/72813)），仅替换集合通信后端即可让双机 GB10 上的 vLLM 端到端吞吐提升 **+15.3%（`TP=2`）至 +26.3%（`TP=2 + EP`）**、TTFT 降低 **18%–27%**。

---

## 核心评测：与 vLLM 全面对比

### 1. Qwen4-35B-A3B-W4A16-FP8PLE（单机 / 双机 NVIDIA DGX Spark GB10）

**统一测试口径**：冻结的 8 条 ShareGPT 首轮提问（共 1,124 input tokens），贪心解码（`temperature=0`），每题固定输出 256 tokens（忽略 EOS），全程启用 4-Step MTP，47,648 上下文上限，512 token budget。吞吐按客户端总输出 token / 整批墙钟时间计算（含 prefill 与 HTTP 开销）。双机通过双路直连 200G ConnectX-7 RoCEv2 互联（实测双路双向 `425+ Gb/s` 满血对称）。

| 引擎与配置 | 节点数 | 量化格式对比 | C1 输出 (t/s) | C1 TTFT (ms) | C8 总输出 均值 / 峰值 (t/s) | C8 TTFT (ms) | 4.1K 长文 TTFT (ms) | 单卡显存 (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **vLLM 单机基线** (`dec04-arm64`) | 1× GB10 | W4A16-FP8PLE（基线） | 41.58 | 138.5 | 170.46 | 360.3 | — | — |
| **vLLM 双机 TP=2** (`mp`, 双路 NCCL) | 2× GB10 | W4A16-FP8PLE（基线） | 63.08 | 113.1 | 248.57 / 253.87 | 287.5 | 1,228.2 | 19,568 |
| **vLLM 双机 TP=2 + EP** (`mp`, 双路 NCCL) | 2× GB10 | W4A16-FP8PLE（基线） | 61.77 | 101.8 | 253.25 / 254.64 | 296.1 | 1,198.7 | 19,584 |
| **`gb10infer` 单机基线** | 1× GB10 | W4A16-FP8PLE（完全同精度） | 61.18 | 77.0 | 196.06 | 279.0 | 5,166.5 | 26,404 |
| **`gb10infer` 双机 V4.4 (`chunk=256`)** | 2× GB10 | W4A16-FP8PLE（完全同精度 `off`） | **104.49**（峰值 **104.83**） | **48.3** | **340.99 / 353.77** | **180.2** | 1,297.1 | **15,221** |
| **`gb10infer` 双机 V4.4 (`chunk=512`, 默认)** | 2× GB10 | W4A16-FP8PLE（完全同精度 `off`） | **104.06**（峰值 **105.83**） | **49.2** | **336.89 / 361.43** | **186.3** | **971.4** | **15,221** |
| `gb10infer` 双机 + GDN W4A16 (`gdn`) | 2× GB10 | + GDN QKV+z NVFP4A16 | **107.49** | **46.5** | **349.40 / 363.17** | **173.3** | 3,150.6 | **14,308** |
| `gb10infer` 双机 + 全线性 W4A16 (`all`) | 2× GB10 | + 非 MoE 线性层 NVFP4A16 | **130.38** | **44.7** | **359.93 / 376.97** | **183.0** | 2,811.4 | **13,439** |

**在严格保持量化格式完全不变（`off`，与 vLLM 100% 同精度）的前提下，`gb10infer` V4.4 全面领先双机 vLLM：**
- **C1 单并发吞吐**：**104.1–105.8 t/s** vs 双机 vLLM `61.8–63.1 t/s`（**+65% 至 +71%**，约为单机 vLLM 的 **2.5×**）；跨波次确定性 **8/8**（双机 vLLM 为 `0/8`），SpecBench Math **8/8 全对**，固定前缀 128 位 Teacher 一致率 **122–123/128**。
- **C1 首字延迟（TTFT）**：**48.3–49.2 ms** vs 双机 vLLM `101.8–113.1 ms`（**快 2.1×–2.3×**）。
- **C8 八并发总吞吐**：均值 **336.9–341.0 t/s** / 峰值 **361.4 t/s** vs 双机 vLLM `248.6–254.6 t/s`（**+33% 至 +43%**）。
- **4,111-tok 长上下文 Prefill TTFT**：**971.4 ms** vs 双机 vLLM `1,198.7–1,228.2 ms`（**快 23%–26%**）。
- **单卡显存占用**：**15.2 GiB / 节点** vs 双机 vLLM `19.6–20.1 GiB / 节点`（每节点节省约 **4.5 GiB**）。

完整双机优化记录与消融数据详见：[`docs/research/gb10-qwen4-dual-node-tp2.md`](docs/research/gb10-qwen4-dual-node-tp2.md)。

---

### 2. 零拷贝双路 RDMA vs NCCL 集合通信微基准（双机 GB10，CUDA Graph）

GB10 为统一内存（UMA）集成 GPU，不支持 GPUDirect RDMA（`GDR=0`），跨机 NCCL 被迫走主机中转拷贝。`gb10infer` 直接使用 `cudaHostAllocMapped` + `ibv_reg_mr(..., IBV_ACCESS_RELAXED_ORDERING)` 实现 GPU 核函数与 NIC 零拷贝直连，配合双路 × 每路 2 QP 条带化：

| 通信载荷（CUDA Graph） | 单路 NCCL | 双路 NCCL | **`gb10infer` 零拷贝双路 RDMA** | 较单路 NCCL 加速 | 较双路 NCCL 加速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 BF16 (20 KiB) | 48.66 µs | 40.55 µs | **8.82 µs** | **5.52×** | **4.60×** |
| C1 FP32 (40 KiB) | 63.79 µs | 57.12 µs | **11.12 µs** | **5.74×** | **5.14×** |
| C8 BF16 (160 KiB) | 151.79 µs | 62.80 µs | **17.98 µs**（Hugepage: **17.01 µs**） | **8.44×–8.92×** | **3.49×–3.69×** |
| C8 FP32 (320 KiB) | 363.32 µs | 109.32 µs | **27.60 µs**（Hugepage: **26.42 µs**） | **13.16×–13.75×** | **3.96×–4.14×** |
| Prefill BF16 (1 MiB) | ~800+ µs | 431.29 µs | **64.73 µs**（单向 129.6 Gb/s） | **>12×** | **6.66×** |

---

### 3. Qwen3.5-9B（单机 GB10，原生 4-Step MTP）

| 配置与量化范围 | 并发 | `gb10infer` 输出 (t/s) | vLLM 输出 (t/s) | 提升 | 测量记录 |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.5-9B，BF16 | 1 | 34.66 | 23.78 | **+45.71%** | [JSON](docs/research/results/qwen35-sharegpt-quick8-native-mtp4-gb10.json) |
| Qwen3.5-9B，目标 MLP W4A16 | 8 | 269.26 | 165.47 | **+62.72%** | [实验记录](docs/research/gb10-nvfp4-mlp.md) |
| Qwen3.5-9B，全 W4A16（含 GDN 输入投影） | 1 / 8 | **72.94** / **374.39** | — | — | [实验记录](docs/research/gb10-gdn-input-w4a16.md) |

---

## 核心系统与算子优化亮点

1. **自研零拷贝双路 RDMA CUDA 扩展（`src/gb10infer/backends/gb10/rdma_allreduce.cu`）**
   - 基于 `cudaHostAllocMapped` + `IBV_ACCESS_RELAXED_ORDERING` 彻底绕过主机中转拷贝，双路 4 通道条带化 + 4-slot 环形槽 + Cortex-X925 独立轮询线程（空闲自动 `nanosleep(50 µs)`），GPU 端通过 `st.release.sys` / `ld.acquire.sys` / `ld.global.cv` 原生兼容 CUDA Graph。
   - 自带 **1.86 µs** 二进制 RDMA 控制面（替代 ~500 µs TCPStore/JSON）。
   - 深度算子融合：`all_reduce_bf16_hc_combine_norm` 与 `all_reduce_moe_topk8_hc_combine_norm` 将 top-8 FP32 归约 + `shared * sigmoid(gate)` + RDMA AllReduce + `HyperConnection.combine` + 下一层 `branch_norm_split` 融合，每步消除 79 次 `branch_norm_split` 与 41 次 `.sum()` 启动；另含 `fused_router_topk8_sgate` 与 1-CTA 无锁确定性 `fast_align_experts`。
2. **混合 TP=2 MoE 切分（`TPInt4Experts`）替代纯路由 EP**
   - 将 256 个路由专家沿中间维 `512 → 256/rank` 均匀切分，实现绝对负载均衡；在 C1/C8 实测全面优于连续与交错 EP=2（C1 **1.39×–1.62×**，C8 **1.64×–1.72×**，见 `benchmarks/kernels/bench_moe_strategies.py`）。
   - 同步完成 30 层 GDN、10 层 QSA（KV Cache 减半）、40 层 Shared Expert、80 处 HyperConnection 及词表并行 LM Head（贪心仅交换 8 B/行 `(max_val, max_idx)`）切分。
3. **QSA `>2048` 融合 Triton 分页注意力（`src/gb10infer/qwen4_ops.py`）**
   - 消除原 `_indexed_context` 每 chunk 10.7 GB FP32 KV DRAM staging，以零 staging BF16 Tensor Core + FP32 在线 Softmax 分页 kernel（`_qsa_paged_attn_kernel`）加增量分组 Key 缓存将 10 层 attention core 耗时从 `175.48 ms` 压至 **`3.76 ms`（46.7×）**，4.1K 长文 TTFT 从 `3,591 ms` 降至 **`971 ms`**。
4. **FLA Tensor Core 分块 GDN Prefill（`src/gb10infer/ops.py`）**
   - 纯预填充路径接入 `chunk_gated_delta_rule`（对齐 `[H, V, K]` 状态布局，支持单序列零拷贝与 `cu_seqlens` varlen），默认 `chunk_size=512`。
5. **Rank-1 独占 20.48 GiB FP8 PLE 全量页缓存预热 + 单向 RDMA 推送（`src/gb10infer/qwen4.py`）**
   - Rank-1 后台 4 线程顺序 `os.readv` 将 11 个 PLE 分片 100% 预热进 Linux 可回收 page cache，消除 NVMe 随机缺页抖动；C++ `ple_gather_u8` 直接采集后仅单向推送 10 KiB（C1）/ 80 KiB（C8）至 Rank-0，并融合为单核 `ple_dequant_fp8_bf16`。
6. **GPU 全展开 4-Step MTP CUDA Graph 与分阶段显存池（`src/gb10infer/engine.py`, `src/gb10infer/model.py`）**
   - 将 4 次草稿提议 + 3 次中间草稿层合并为单条 RDMA 控制消息 + 单个 CUDA Graph + 单次 GPU→CPU 回读（覆盖 `1..8` 并发），并按阶段隔离 4 个 CUDA Graph 显存池，将单卡显存从单机 `26.4 GiB` 压降至 **`15.2 GiB`**。
7. **GB10 量化选型实证：为何 Weight-Only W4A16 显著优于原生 NVFP4 W4A4**
   - 详见 [`docs/research/gb10-qwen4-nvfp4-verify.md`](docs/research/gb10-qwen4-nvfp4-verify.md)：在带宽受限（273 GB/s）的 GB10 上，INT4 W4A16 与 NVFP4 W4A4 权重体积完全相同（均为 **`0.5625 B/权重`**），而 256 选 8 在 C1–C8 每专家仅分到 `1.1–2.1` 行，32 行对齐的 CUTLASS FP4 Tensor Core 利用率仅 3.5%–6.6% 且 4-bit 激活噪声拉低 MTP 接受率；反之将非专家 BF16 线性层压缩为 `NVFP4A16` 可真实减重 **3.5×**，将 C1 推至 **130.4 t/s**。

---

## 快速开始

### 环境准备
- 1 或 2 台 **NVIDIA DGX Spark（GB10，SM121）**，Linux ARM64 + Docker + NVIDIA Container Toolkit
- 双机部署需 200 Gb/s ConnectX-7 RoCEv2/InfiniBand 互联（`libibverbs`、`/dev/infiniband`）
- 构建基础运行镜像：

```bash
docker build --network=host -t local/vllm-qwen35:26.07-xgrammar-0.2.4 - <<'DOCKERFILE'
FROM nvcr.io/nvidia/vllm:26.07-py3@sha256:95c498a475142c20c989c65e5d223348c09fed83ba17ddf44f117610c0bd3268
RUN python -m pip install --no-cache-dir --no-deps xgrammar==0.2.4
DOCKERFILE
```

### 1. 下载权重快照

```bash
fetch_snapshot() {
  local model_id="$1" revision="$2" target_dir="$3"
  mkdir -p "$target_dir"
  docker run --rm --network host --user "$(id -u):$(id -g)" \
    -e HF_HOME=/tmp/hf -v "$target_dir:/snapshot" \
    --entrypoint hf local/vllm-qwen35:26.07-xgrammar-0.2.4 \
    download "$model_id" --revision "$revision" --local-dir /snapshot
}

# Qwen4-35B-A3B（W4A16-FP8PLE，约 42.6 GiB）
fetch_snapshot Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE \
  ee8dacf40c7a45f43a4ede1843499e99cbfb09b1 \
  "$HOME/models/qwen4-35b-a3b-w4a16-fp8ple/ee8dacf40c7a45f43a4ede1843499e99cbfb09b1"

# Qwen3.5-9B（BF16 源权重，加载时自动量化为 W4A16，约 18.0 GiB）
fetch_snapshot Qwen/Qwen3.5-9B \
  c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  "$HOME/models/qwen3.5-9b-bf16/hf-cache/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
```

### 2. 单机启动与流式对话

```bash
./tools/stream_chat.py --engine qwen4 --max-tokens 96 "用一句话解释 KV 缓存。"
./tools/stream_chat.py --engine native --max-tokens 96 "用一句话解释 KV 缓存。"
```

OpenAI 兼容 HTTP 接口（`GET /v1/models`、`GET /health`、`GET /metrics`、`POST /v1/chat/completions`、`POST /v1/completions`）：

```bash
curl --noproxy '*' -fsSN http://127.0.0.1:18247/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE","messages":[{"role":"user","content":"用一句话解释 KV 缓存。"}],"temperature":0,"max_tokens":64,"stream":true}'
```

### 3. 双机 200G RoCEv2 启动（Qwen4-35B-A3B，C1 104+ t/s）

先在**两台节点**分别编译零拷贝 RDMA 扩展：

```bash
docker run --rm --gpus all \
  -v "$PWD:/project:ro" \
  -v "$HOME/.cache/gb10infer/rdma:/rdma" \
  --entrypoint python3 local/vllm-qwen35:26.07-xgrammar-0.2.4 \
  /project/tools/build_rdma.py /rdma
```

随后分别启动 Rank 0 与 Rank 1（将 `MASTER_ADDR` 与 HCA 名称替换为你集群的实际 RoCEv2 IP 和 `ibstat` 设备名）：

```bash
# 节点 0（Rank 0，默认监听 127.0.0.1:18247）
MASTER_ADDR=10.0.1.2 ./tools/run_qwen4_tp2.sh rank0

# 节点 1（Rank 1）
MASTER_ADDR=10.0.1.2 ./tools/run_qwen4_tp2.sh rank1

# 可选：开启 GDN QKV+z W4A16（`gdn`，~107.5 t/s）或全非专家线性层 W4A16（`all`，~130.4 t/s）
GB10_QWEN4_LINEAR_W4A16=gdn MASTER_ADDR=10.0.1.2 ./tools/run_qwen4_tp2.sh rank0
GB10_QWEN4_LINEAR_W4A16=all MASTER_ADDR=10.0.1.2 ./tools/run_qwen4_tp2.sh rank0

# 停止本机服务
./tools/run_qwen4_tp2.sh stop
```

### 4. 运行单元测试

```bash
pytest -v tests/test_expert_parallel.py tests/test_qwen4.py tests/test_engine.py tests/test_nvfp4.py
```

---

## 研究与优化文档索引
- [双节点 GB10 Qwen4-35B-A3B 混合并行优化与 vLLM 完整对比（V4.4）](docs/research/gb10-qwen4-dual-node-tp2.md)
- [GB10 上 256 选 8 MoE 为何 W4A16 显著快于 NVFP4 W4A4](docs/research/gb10-qwen4-nvfp4-verify.md)
- [FP8 PLE 页预取与 QSA 稀疏注意力优化](docs/research/gb10-qwen4-ple-qsa.md)
- [Qwen4 解码逐阶段拆解与 Profiling 指南](docs/research/gb10-qwen4-stage-times.md)
- [Qwen3.5-9B 完整优化历程与 Nsight 分析](docs/research/gb10-optimization-history.md)

---

## 致谢与协议

- 调度与执行分层参考了 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)。
- 复用并参考了 [vLLM](https://github.com/vllm-project/vllm)（Marlin INT4/FP4 专家算子）、[FlashInfer](https://github.com/flashinfer-ai/flashinfer)、[Triton](https://github.com/triton-lang/triton) 与 [Flash Linear Attention (FLA)](https://github.com/fla-org/flash-linear-attention)。
- 本项目采用 [Apache License 2.0](LICENSE) 开源协议。
