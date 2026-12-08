# gb10infer

**English** | [中文](README_CN.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Upstream vLLM PR](https://img.shields.io/badge/vLLM_PR-%2372813-green.svg)](https://github.com/vllm-project/vllm/pull/72813)

`gb10infer` is a native, high-performance LLM inference engine built specifically for **NVIDIA DGX Spark (GB10, SM121, 128 GB LPDDR5X UMA, 273 GB/s)** — supporting both single-node and dual-node 200 Gb/s ConnectX-7 RoCEv2 clusters.

It provides end-to-end optimized serving with continuous batching, chunked prefill, paged KV cache, native 4-step Multi-Token Prediction (MTP), OpenAI-compatible streaming HTTP API, and a custom **zero-copy multi-rail RDMA CUDA backend** for:
- **Qwen4-35B-A3B (`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`)**: 40-layer hybrid MoE (30 GDN + 10 QSA sparse attention, 256-choose-8 INT4 experts, 20.48 GiB FP8 n-gram PLE, HyperConnection, 4-step MTP)
- **Qwen3.5-9B (`Qwen/Qwen3.5-9B`)**: 32-layer dense hybrid GDN + full attention with native 4-step MTP and W4A16 quantization

> **Upstream vLLM Contribution**: We extracted the general-purpose zero-copy multi-rail UMA RDMA collective layer (`UmaRdmaCommunicator`) and submitted it upstream to vLLM in [**vllm-project/vllm#72813**](https://github.com/vllm-project/vllm/pull/72813), boosting dual-GB10 vLLM serving throughput by **+15.3% (`TP=2`) to +26.3% (`TP=2 + EP`)** and cutting TTFT by **18%–27%**.

---

## Benchmarks: `gb10infer` vs. vLLM

### 1. Qwen4-35B-A3B-W4A16-FP8PLE (Single- & Dual-Node NVIDIA DGX Spark GB10)

**Benchmark setup** (identical frozen workload across all rows): 8 ShareGPT prompts (1,124 input tokens total), greedy decoding (`temperature=0`), fixed 256 output tokens per prompt (`ignore_eos`), 4-step MTP enabled, 47,648 max context, 512 token budget. Throughput = total output tokens / end-to-end client wall-clock time (including prefill and HTTP overhead). Dual-node runs use two GB10 nodes linked via dual-rail 200G RoCEv2 (`425+ Gb/s` bidirectional aggregate).

| Engine & Configuration | Nodes | Quantization vs. Baseline | C1 Output (tok/s) | C1 TTFT (ms) | C8 Output Mean / Peak (tok/s) | C8 TTFT (ms) | 4.1K-tok Prefill TTFT (ms) | VRAM / Node (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **vLLM** (`dec04-arm64`, single-node) | 1× GB10 | W4A16-FP8PLE (baseline) | 41.58 | 138.5 | 170.46 | 360.3 | — | — |
| **vLLM** (`TP=2`, `mp`, dual-rail NCCL) | 2× GB10 | W4A16-FP8PLE (baseline) | 63.08 | 113.1 | 248.57 / 253.87 | 287.5 | 1,228.2 | 19,568 |
| **vLLM** (`TP=2 + EP`, `mp`, dual-rail NCCL) | 2× GB10 | W4A16-FP8PLE (baseline) | 61.77 | 101.8 | 253.25 / 254.64 | 296.1 | 1,198.7 | 19,584 |
| **`gb10infer` Single-Node** | 1× GB10 | W4A16-FP8PLE (identical) | 61.18 | 77.0 | 196.06 | 279.0 | 5,166.5 | 26,404 |
| **`gb10infer` Dual-Node V4.4 (`chunk=256`)** | 2× GB10 | W4A16-FP8PLE (identical, `off`) | **104.49** (peak **104.83**) | **48.3** | **340.99 / 353.77** | **180.2** | 1,297.1 | **15,221** |
| **`gb10infer` Dual-Node V4.4 (`chunk=512`, default)** | 2× GB10 | W4A16-FP8PLE (identical, `off`) | **104.06** (peak **105.83**) | **49.2** | **336.89 / 361.43** | **186.3** | **971.4** | **15,221** |
| `gb10infer` Dual-Node + GDN W4A16 (`gdn`) | 2× GB10 | + GDN QKV+z NVFP4A16 | **107.49** | **46.5** | **349.40 / 363.17** | **173.3** | 3,150.6 | **14,308** |
| `gb10infer` Dual-Node + All-Linear W4A16 (`all`) | 2× GB10 | + Non-MoE linear NVFP4A16 | **130.38** | **44.7** | **359.93 / 376.97** | **183.0** | 2,811.4 | **13,439** |

**Highlights at identical quantization (`off`, zero quantization loss vs. vLLM):**
- **C1 throughput**: **104.1–105.8 tok/s** vs. dual-node vLLM `61.8–63.1 tok/s` (**+65% to +71% faster**; **2.5×** single-node vLLM) with **8/8 cross-wave determinism** (vs. `0/8` on dual-node vLLM) and **8/8 SpecBench Math** accuracy (122–123/128 fixed-prefix Teacher agreement).
- **C1 TTFT**: **48.3–49.2 ms** vs. dual-node vLLM `101.8–113.1 ms` (**2.1×–2.3× lower latency**).
- **C8 throughput**: **336.9–341.0 tok/s mean / 361.4 tok/s peak** vs. dual-node vLLM `248.6–254.6 tok/s` (**+33% to +43% faster**).
- **4.1K-token long-context prefill TTFT**: **971.4 ms** vs. dual-node vLLM `1,198.7–1,228.2 ms` (**1.23×–1.26× faster**).
- **Memory footprint**: **15.2 GiB / node** vs. dual-node vLLM `19.6–20.1 GiB / node` (**~4.5 GiB saved per node**).

Full dual-node engineering writeup and ablation tables: [`docs/research/gb10-qwen4-dual-node-tp2.md`](docs/research/gb10-qwen4-dual-node-tp2.md).

---

### 2. Zero-Copy Dual-Rail RDMA vs. NCCL Microbenchmark (2× GB10, CUDA Graph)

Because GB10 is a unified-memory (UMA) GPU without GPUDirect RDMA (`GDR=0`), NCCL falls back to host staging copies across nodes. `gb10infer` allocates pinned GPU-mapped buffers via `cudaHostAllocMapped` and registers them directly with `libibverbs` (`IBV_ACCESS_RELAXED_ORDERING`) over dual-rail 200G RoCEv2 (2 QPs/rail = 4 channels):

| Payload (CUDA Graph) | Single-Rail NCCL | Dual-Rail NCCL | **`gb10infer` Zero-Copy Dual-Rail RDMA** | Speedup vs. Single-Rail NCCL | Speedup vs. Dual-Rail NCCL |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 BF16 (20 KiB) | 48.66 µs | 40.55 µs | **8.82 µs** | **5.52×** | **4.60×** |
| C1 FP32 (40 KiB) | 63.79 µs | 57.12 µs | **11.12 µs** | **5.74×** | **5.14×** |
| C8 BF16 (160 KiB) | 151.79 µs | 62.80 µs | **17.98 µs** (hugepage: **17.01 µs**) | **8.44×–8.92×** | **3.49×–3.69×** |
| C8 FP32 (320 KiB) | 363.32 µs | 109.32 µs | **27.60 µs** (hugepage: **26.42 µs**) | **13.16×–13.75×** | **3.96×–4.14×** |
| Prefill BF16 (1 MiB) | ~800+ µs | 431.29 µs | **64.73 µs** (129.6 Gb/s uni) | **>12×** | **6.66×** |

---

### 3. Qwen3.5-9B (Single-Node GB10, 4-Step MTP)

| Benchmark | Concurrency | `gb10infer` Output (tok/s) | vLLM Output (tok/s) | Speedup | Report |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.5-9B, BF16 | 1 | 34.66 | 23.78 | **+45.71%** | [JSON](docs/research/results/qwen35-sharegpt-quick8-native-mtp4-gb10.json) |
| Qwen3.5-9B, Target MLP W4A16 | 8 | 269.26 | 165.47 | **+62.72%** | [Report](docs/research/gb10-nvfp4-mlp.md) |
| Qwen3.5-9B, Full W4A16 (+GDN input) | 1 / 8 | **72.94** / **374.39** | — | — | [Report](docs/research/gb10-gdn-input-w4a16.md) |

---

## Key Architectural & System Optimizations

1. **Zero-Copy Multi-Rail RDMA CUDA Extension (`src/gb10infer/backends/gb10/rdma_allreduce.cu`)**
   - `cudaHostAllocMapped` + `ibv_reg_mr(..., IBV_ACCESS_RELAXED_ORDERING)` eliminates NCCL host staging copies on UMA GPUs.
   - 2 rails × 2 QPs/rail striping, 4-slot ring buffer, dedicated Cortex-X925 polling proxy thread (auto-backs off to `nanosleep(50 µs)` when idle), GPU `st.release.sys` / `ld.acquire.sys` / `ld.global.cv` natively capturable in CUDA Graphs.
   - Dedicated binary RDMA control plane (**1.86 µs** one-way latency vs. ~500 µs TCPStore/JSON).
   - Deeply fused RDMA epilogues: `all_reduce_bf16_hc_combine_norm`, `all_reduce_moe_topk8_hc_combine_norm` (fuses top-8 FP32 reduction + `shared * sigmoid(gate)` + RDMA AllReduce + `HyperConnection.combine` + next-layer `branch_norm_split`, eliminating 79 norm/split launches and 41 `.sum()` calls per step), plus `fused_router_topk8_sgate` and 1-CTA lock-free `fast_align_experts`.
2. **Hybrid TP=2 MoE Sharding (`TPInt4Experts`) over Pure Routed EP**
   - Shards all 256 routed experts along the intermediate dimension (`512 -> 256/rank`) for zero load imbalance, outperforming contiguous/interleaved EP=2 by **1.39×–1.62× (C1)** and **1.64×–1.72× (C8)** on real frozen routes (`benchmarks/kernels/bench_moe_strategies.py`).
   - Full-model TP=2 sharding across 30 GDN layers, 10 QSA attention layers (halving KV cache), 40 shared experts, 80 HyperConnection projections, and vocab-parallel LM Head (exchanging only 8 B/row `(max_val, max_idx)` for greedy decoding).
3. **QSA `>2048` Fused Triton Paged Attention (`src/gb10infer/qwen4_ops.py`)**
   - Replaces 10.7 GB FP32 KV DRAM staging per prefill chunk with a zero-staging BF16 Tensor Core + FP32 online-softmax paged Triton kernel (`_qsa_paged_attn_kernel`) plus incremental grouped-key caching, accelerating 10-layer attention core by **46.7×** (`175.48 ms -> 3.76 ms`) and cutting 4.1K-tok prefill TTFT from `3,591 ms` to **`971 ms`**.
4. **FLA Tensor Core Chunked GDN Prefill (`src/gb10infer/ops.py`)**
   - Integrates `chunk_gated_delta_rule` (single-sequence zero-copy and varlen `cu_seqlens`) with `[H, V, K]` state layout alignment and `chunk_size=512`.
5. **Rank-1 Prewarmed 20.48 GiB FP8 PLE Page Cache + One-Way RDMA Push (`src/gb10infer/qwen4.py`)**
   - Prewarms all 11 FP8 PLE shards (`100%` resident in reclaimable Linux page cache on Rank 1 via 4-thread sequential `os.readv`), gathers rows in C++ (`ple_gather_u8`), pushes only 10 KiB (C1) / 80 KiB (C8) to Rank 0 over RDMA, and fuses dequantization in `ple_dequant_fp8_bf16`.
6. **Fully Unrolled 4-Step MTP Draft CUDA Graph & Phase-Isolated Memory Pools (`src/gb10infer/engine.py`, `src/gb10infer/model.py`)**
   - Collapses 4 draft proposals + 3 intermediate draft layers into a single RDMA control message, single CUDA Graph replay, and single GPU→CPU readback for `1..8` concurrent sequences.
   - Separates CUDA Graph pools (`_target_pool`, `_draft_pool`, `_greedy_pool`, `_draft_tail_pool`) to cut per-node VRAM from `26.4 GiB` (single-node) to `15.2 GiB`.
7. **Why Weight-Only W4A16 Beats Native NVFP4 W4A4 on GB10**
   - Detailed Nsight Compute analysis ([`docs/research/gb10-qwen4-nvfp4-verify.md`](docs/research/gb10-qwen4-nvfp4-verify.md)): on bandwidth-bound GB10 (`273 GB/s`), both INT4 W4A16 (group-32, BF16 scale) and NVFP4 W4A4 (group-16, FP8 scale) weigh the exact same **`0.5625 B/weight`**, while sparse 256-choose-8 routing at C1–C8 yields only `1.1–2.1 rows/expert` (causing 32-row CUTLASS FP4 tiles to run at 3.5%–6.6% utilization and 4-bit activation noise to reduce MTP acceptance rate). Conversely, quantizing non-MoE BF16 linear projections to Weight-Only `NVFP4A16` genuinely shrinks weights by **3.5×**, pushing C1 up to **130.4 tok/s**.

---

## Quickstart

### Prerequisites
- 1 or 2× **NVIDIA DGX Spark (GB10, SM121)** running Linux ARM64 with Docker + NVIDIA Container Toolkit
- For dual-node deployment: 200 Gb/s ConnectX-7 RoCEv2/InfiniBand interconnect (`libibverbs`, `/dev/infiniband`)
- Base Docker image:

```bash
docker build --network=host -t local/vllm-qwen35:26.07-xgrammar-0.2.4 - <<'DOCKERFILE'
FROM nvcr.io/nvidia/vllm:26.07-py3@sha256:95c498a475142c20c989c65e5d223348c09fed83ba17ddf44f117610c0bd3268
RUN python -m pip install --no-cache-dir --no-deps xgrammar==0.2.4
DOCKERFILE
```

### 1. Download Weights

```bash
fetch_snapshot() {
  local model_id="$1" revision="$2" target_dir="$3"
  mkdir -p "$target_dir"
  docker run --rm --network host --user "$(id -u):$(id -g)" \
    -e HF_HOME=/tmp/hf -v "$target_dir:/snapshot" \
    --entrypoint hf local/vllm-qwen35:26.07-xgrammar-0.2.4 \
    download "$model_id" --revision "$revision" --local-dir /snapshot
}

# Qwen4-35B-A3B (W4A16-FP8PLE, ~42.6 GiB)
fetch_snapshot Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE \
  ee8dacf40c7a45f43a4ede1843499e99cbfb09b1 \
  "$HOME/models/qwen4-35b-a3b-w4a16-fp8ple/ee8dacf40c7a45f43a4ede1843499e99cbfb09b1"

# Qwen3.5-9B (BF16 source quantized to W4A16 on load, ~18.0 GiB)
fetch_snapshot Qwen/Qwen3.5-9B \
  c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  "$HOME/models/qwen3.5-9b-bf16/hf-cache/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a"
```

### 2. Single-Node Serving & Streaming Chat

```bash
./tools/stream_chat.py --engine qwen4 --max-tokens 96 "Explain KV cache in one sentence."
./tools/stream_chat.py --engine native --max-tokens 96 "Explain KV cache in one sentence."
```

OpenAI-compatible HTTP endpoints (`GET /v1/models`, `GET /health`, `GET /metrics`, `POST /v1/chat/completions`, `POST /v1/completions`):

```bash
curl --noproxy '*' -fsSN http://127.0.0.1:18247/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE","messages":[{"role":"user","content":"Explain KV cache in one sentence."}],"temperature":0,"max_tokens":64,"stream":true}'
```

### 3. Dual-Node 200G RoCEv2 Serving (Qwen4-35B-A3B, 104+ tok/s C1)

First, build the zero-copy RDMA CUDA extension on **both** nodes:

```bash
docker run --rm --gpus all \
  -v "$PWD:/project:ro" \
  -v "$HOME/.cache/gb10infer/rdma:/rdma" \
  --entrypoint python3 local/vllm-qwen35:26.07-xgrammar-0.2.4 \
  /project/tools/build_rdma.py /rdma
```

Then start Rank 0 (Node 0) and Rank 1 (Node 1) — replace `MASTER_ADDR` and HCA names with your cluster's RoCEv2 IP and `ibstat` devices:

```bash
# Node 0 (Rank 0, serves HTTP on 127.0.0.1:18247)
MASTER_ADDR=10.0.1.2 ./tools/run_qwen4_tp2.sh rank0

# Node 1 (Rank 1)
MASTER_ADDR=10.0.1.2 ./tools/run_qwen4_tp2.sh rank1

# Optional: enable W4A16 on GDN QKV+z (`gdn`, ~107.5 t/s) or all non-MoE linears (`all`, ~130.4 t/s)
GB10_QWEN4_LINEAR_W4A16=gdn MASTER_ADDR=10.0.1.2 ./tools/run_qwen4_tp2.sh rank0
GB10_QWEN4_LINEAR_W4A16=all MASTER_ADDR=10.0.1.2 ./tools/run_qwen4_tp2.sh rank0

# Stop local rank
./tools/run_qwen4_tp2.sh stop
```

### 4. Running Tests

```bash
pytest -v tests/test_expert_parallel.py tests/test_qwen4.py tests/test_engine.py tests/test_nvfp4.py
```

---

## Repository Structure

```text
src/gb10infer/
├── engine.py / cache.py / server.py / protocol.py  # Continuous batching, paged KV/GDN cache, OpenAI HTTP server
├── qwen4.py / qwen4_ops.py / moe.py                # Qwen4-35B-A3B MoE, QSA paged Triton attn, PLE prewarming
├── expert_parallel.py                              # Dual-node hybrid TP=2 / EP + zero-copy RDMA integration
├── model.py / ops.py / nvfp4*.py                   # Qwen3.5-9B, FLA chunk GDN, NVFP4A16 weight packing
└── backends/gb10/
    ├── rdma_allreduce.cu                           # Zero-copy multi-rail RDMA + fused HC/MoE/router/PLE CUDA ops
    ├── nvfp4_verify.cu / mtp_norm_concat.cu / ...  # Custom SM121 verification & fusion kernels
tools/
├── build_rdma.py / run_qwen4_tp2.sh                # RDMA extension builder & 2-node launcher
└── stream_chat.py / build_mtp.py                   # CLI chat client & MTP kernel builder
benchmarks/                                         # Engine serving & microbenchmarks (RDMA vs NCCL, MoE TP vs EP)
tests/                                              # Unit & integration test suites
docs/research/                                      # Engineering notes, profiling analyses, and JSON/PNG results
```

### Selected Engineering Notes
- [Dual-Node GB10 Qwen4-35B-A3B Optimization & vLLM Comparison (V4.4)](docs/research/gb10-qwen4-dual-node-tp2.md)
- [Why W4A16 Outperforms NVFP4 W4A4 on GB10 for 256-Choose-8 MoE](docs/research/gb10-qwen4-nvfp4-verify.md)
- [FP8 PLE Prefetching & QSA Sparse Attention](docs/research/gb10-qwen4-ple-qsa.md)
- [Qwen4 Decode Stage Breakdown & Profiling Guide](docs/research/gb10-qwen4-stage-times.md)
- [Qwen3.5-9B GDN Input W4A16 & Optimization History](docs/research/gb10-optimization-history.md)

---

## Acknowledgments & License

- Scheduler and execution layering inspired by [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm).
- Reuses and builds alongside [vLLM](https://github.com/vllm-project/vllm) (Marlin INT4/FP4 kernels), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [Triton](https://github.com/triton-lang/triton), and [Flash Linear Attention (FLA)](https://github.com/fla-org/flash-linear-attention).
- Licensed under the [Apache License 2.0](LICENSE).
