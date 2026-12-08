# 双节点 GB10 (Node 0 + Node 1) Qwen4-35B-A3B 专家/张量混合并行优化记录

日期：2026-12-07（2026-12-08 更新 V4.4 零精度损失系统与算子深度优化）  
模型：`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`（快照 `ee8dacf40c7a45f43a4ede1843499e99cbfb09b1`）  
节点：两台 NVIDIA DGX Spark（GB10, SM121, 128 GB UMA）：`node0`（Rank 0） + `node1`（Rank 1），通过双路 200G ConnectX-7 RoCEv2 直连。

---

## 1. 集群拓扑与物理链路诊断

`node0` 与 `node1` 通过双路直连 200G ConnectX-7 RoCEv2（`gid_index=3`，IPv4 RoCEv2，PCIe Gen5 x4，零重传/零丢包）互联：

| 通道 | `node0` (`gb10-node0`, Rank 0) | `node1` (`gb10-node1`, Rank 1) |
|---|---|---|
| Rail 0 | `enp1s0f0np0` (`10.0.1.2`) / `rocep1s0f0:1` | `enp1s0f1np1` (`10.0.1.1`) / `rocep1s0f1:1` |
| Rail 1 | `enP2p1s0f0np0` (`10.0.2.2`) / `roceP2p1s0f0:1` | `enP2p1s0f1np1` (`10.0.2.1`) / `roceP2p1s0f1:1` |

### 关键硬件根因与修复：非对称 RoCE 带宽已彻底解决
初始实测发现 `node0 → node1` 单路 **109.15 Gb/s**，而 `node1 → node0` 仅 **13.21 Gb/s**（双路 26.4 Gb/s）。进一步通过本机 RDMA 回环与 PCIe 配置空间对比 100% 锁定根因只在 `node1` 单机内部：
- `node0` 本机回环：`106.27–106.61 Gb/s`（正常）；`node1` 本机回环：`11.45–12.63 Gb/s`（从 256 B 消息即撞墙）。
- `node1` 内核日志证实：10 月 18 日空口启动时 `mtk_pcie_hotplug` 卸载了 CX7，11 月 5 日在线热插拔 DAC 线缆（`cx7-pcie-hotplug MTKP0001:00: Cable plugin`）触发双 Root Port（`0000:00:00.0` / `0002:00:00.0`）`AER: Multiple Uncorrectable (Fatal) error`，锁死 `SDES+` / `FatalErr+` 并丢失 `LTR+`（且寄存器受 GB10 固件写保护）。
- **修复结果**：带线仅重启 **`node1`** 后，两个 Root Port 恢复 `SDES- / FatalErr- / LTR+`，`node1` 本机回环跃升至 **106.13–106.34 Gb/s**（**9.3×**），`node1 ↔ node0` 单 Rail 双向 `ib_write_bw` 实测 **212.85 Gb/s**（双路双向 **425+ Gb/s** 满血对称）。

---

## 2. 社区优化调研与落地架构

结合 DGX Spark (GB10, SM121, 128 GB UMA, 273 GB/s LPDDR5X) 社区实践（NCCL 双 Rail 绑定、UMA 零拷贝 RDMA、Cortex-X925 核心绑定、小 batch TP 替代 EP、融合集合通信 epilogue），我们构建了新一代分布式推理架构：

1. **自研零拷贝双 Rail RDMA CUDA 扩展 (`gb10_rdma.so`)**
   - 文件：`src/gb10infer/backends/gb10/rdma_allreduce.cu`、`tools/build_rdma.py`
   - 在 GB10 统一内存上直接使用 `cudaHostAllocMapped` + `ibv_reg_mr(..., IBV_ACCESS_RELAXED_ORDERING)`，彻底绕过 NCCL 在无 GPUDirect RDMA（`GDR 0`）下的 host 中转拷贝。
   - 双 Rail × 每 Rail 2 QP（4 通道条带化）+ 4-slot 乒乓环形槽位 + 独立 Cortex-X925（core 19）低延迟轮询代理线程（空闲 ~5 ms 后自动 50 µs 休眠）。
   - GPU 端使用 `st.release.sys` / `ld.acquire.sys` + `nanosleep.u32 64` + `ld.global.cv`，**原生兼容 CUDA Graph 捕获与重放**。
   - 独立二进制 RDMA 控制面（`ctrl_send`/`ctrl_recv`），单向控制延迟 **1.86 µs**（替代 ~500 µs 的 TCPStore + JSON）。
   - 融合集合通信 kernel：`all_reduce_bf16_hc_combine`、`all_reduce_moe_hc_combine`、`all_reduce_bf16_prepare_mix`、`exchange_peer`、单向 `send_to_peer`/`recv_from_peer`，以及 C++ `ple_gather_u8` 和 1-warp `fused_router_topk8`。

2. **实测 CUDA Graph 集合通信延迟（`node0` ↔ `node1`，修复对称 200G 后）**

| 场景 / 载荷 | 原单 Rail NCCL | 双 Rail NCCL (修复后) | 修复前零拷贝 RDMA | **修复后零拷贝双 Rail RDMA** | 较单 Rail NCCL 加速 |
|---|---:|---:|---:|---:|---:|
| C1 BF16 (20 KiB) | 48.66 µs | 40.55 µs | 11.17 µs | **8.82 µs** | **5.52×** |
| C1 FP32 (40 KiB) | 63.79 µs | 57.12 µs | 16.05 µs | **11.12 µs** | **5.74×** |
| C8 BF16 (160 KiB) | 151.79 µs | 62.80 µs | 51.00 µs | **17.98 µs** (Huge: **17.01 µs**) | **8.44×–8.92×** |
| C8 FP32 (320 KiB) | 363.32 µs | 109.32 µs | 102.48 µs | **27.60 µs** (Huge: **26.42 µs**) | **13.16×–13.75×** |
| Prefill BF16 (1 MiB) | ~800+ µs | 431.29 µs | ~350 µs | **64.73 µs** (129.6 Gb/s uni) | **6.66× vs 双 Rail NCCL** |

3. **混合 TP=2 并行替代纯路由专家 EP**
   - 实测真实冻结路由（`fixed-w4a16.pt` 第 0/19/39 层）：256 个路由专家沿中间维 `512 → 256/rank` 切分（`TPInt4Experts`）实现**零负载不均衡**，在 C1/C8 全部 6 个测试点均显著优于连续 EP=2 和交错 EP=2（C1 1.39–1.62×，C8 1.64–1.72×）。
   - 全模型同步 TP=2 切分：30 层 GDN（8 K-heads / 16 V-heads，投影与状态减半）、10 层 Attention & >2048 QSA（8 Q-heads / 1 KV-head，KV cache 减半）、40 层 Shared Expert（与 MoE AllReduce + `HyperConnection.combine` 融合）、80 处 `HyperConnection.down`（与 `all_reduce_bf16_prepare_mix` 融合）、词表并行 Target LM Head（每卡 124,160 词，贪心仅交换 8 B/行 `(max_val, max_idx)`）、以及并行 4-Step MTP Draft。

4. **全链路系统级优化**
   - **Rank-1 独占 PLE + C++ Gather + 单向 RDMA 推送（`node1 → node0`）**：`node0` 因已有 57 GiB + 24 GiB 常驻服务，仅剩 ~16 GiB 页缓存空间，本地 mmap 读取 20 GiB FP8 PLE 文件会触发 400–1,800 ms NVMe 抖动。将 PLE 完整迁至 96 GiB 空闲内存的 `node1`，C++ 直接 gather 后单向推送 10 KiB（C1）/ 80 KiB（C8），彻底消除卡顿。
   - **GPU 全展开 4-Step MTP Draft CUDA Graph + 词表并行 LM Head CUDA Graph**：在满足剩余长度与上下文边界的 99%+ 解码步中，将 4 次草稿提议 + 3 次中间草稿层合并为 **单条 RDMA 控制消息 + 单个捕获 CUDA Graph + 单次 GPU→CPU 回读**，消除每步 3 次控制面往返与 ~60 次 eager kernel 启动。
   - **分阶段共享 CUDA Graph 内存池**：按 `_target_pool` / `_draft_pool` / `_greedy_pool` / `_draft_tail_pool` 四个独立池复用显存，在零输出冲突前提下将单卡显存压至 **14.8 GiB**（较单机 26.4 GiB 降低 44%）。
   - **确定性路由对齐**：保留 `align_experts`（`_sort_expert_tokens`）与原始 Marlin M-tile 分块策略，C1 跨波次 8/8 完全比特一致。
   - **可选线性层 NVFP4A16 加速（`GB10_QWEN4_LINEAR_W4A16`）**：默认 `off`（严格基线精度）；可选 `gdn`（仅量化 30 层 GDN QKV+z，保留 b/a 门控 BF16）或 `all`（量化 GDN/Attn/HC/Shared 线性投影，保留 Router、b/a 门控、HC 4 行注入门控、PLE、Embedding、LM Head 为 BF16）。

5. **V4.4 零精度损失系统与算子深度优化（严格保持基线量化格式 `off` 不变）**
   - **QSA `>2048` 融合 Triton Paged Attention + 增量分组 Key 缓存 (`qwen4_ops.py`)**：
     - 原 `_indexed_context` 在 `>2048` 预填充时每块需向显存 staging 10.7 GB FP32 KV（占 chunk 耗时 69.6%）。替换为融合 Triton `_qsa_paged_attn_kernel`（`BLOCK_S=32, num_stages=3`，BF16 Tensor Core QK/PV + FP32 在线 Softmax，零 DRAM staging，10 层 attention core 从 `175.48 ms` 压降至 **`3.76 ms`**，加速 **46.7×**）。
     - 新增 `cache.index_group_keys` 增量缓存，每块仅对新增分组执行池化与 RoPE，避免重复计算历史分组。
   - **FLA Tensor Core 分块 GDN Prefill (`ops.py`)**：
     - 在纯预填充路径（`not batch.has_trials` 且 `n >= 64`）接入 `chunk_gated_delta_rule`（修正 `[H, V, K]` 状态布局，支持单序列零拷贝与多序列 `cu_seqlens` varlen），30 层 256-tok GDN 耗时从 `11.01 ms` 降至 `~6.8 ms`（state 均误差 `0.000029`）。
     - 默认 `CHUNK_SIZE=512` 对齐 `token_budget=512` 与双机 vLLM 的 `max_num_batched_tokens=512`，将 4,111-tok 长文预填充块数减半（MoE 权重读取次数减半），TTFT 进一步压入 **1 秒内（971.4 ms）**。
   - **Rank-1 20.48 GiB PLE 全量后台页缓存预热 + 单核反量化 (`qwen4.py`, `rdma_allreduce.cu`)**：
     - 定位到 Linux `madvise(MADV_WILLNEED)` 对 160 MiB shard 仅预读少量页（实测仅 16.6% 常驻）导致 C8 每步发生 ~530 次 QD=1 NVMe 缺页（15–70 ms/step）。改为 Rank-1 模型加载完成后后台 4 线程顺序 `os.readv` 将 11 个 PLE 文件全量预热进 Linux 可回收 page cache（实测 **100.00% 常驻**，同时 `node1` `MemAvailable` 仍保持 81 GiB），并保留冷态去重 `madvise` 与连续 3 次超时自愈回退；新增单核 `ple_dequant_fp8_bf16` 替代 3 个 PyTorch 逐元素算子。
   - **深度 CUDA / RDMA 算子融合 (`rdma_allreduce.cu`, `moe.py`, `qwen4.py`)**：
     - `all_reduce_bf16_hc_combine_norm` 与 `all_reduce_moe_topk8_hc_combine_norm`：将 top-8 FP32 归约 + `shared*sigmoid(gate)` + RDMA AllReduce + `HC.combine` + 下一层 `branch_norm_split` 融为单套原语（每步消除 79 次 `branch_norm_split` 与 41 次 `.sum()`）；attention reduce 直接从 GPU L2 读取 `local_x`（非缓存 sysmem 读流量减半）；grid 路径采用 GPU device-atomic 计数融合 `copy+signal`（消除每步 160 次 `k_signal_only` 启动）。
     - 将 `draft_mix.norm` 融合进 `draft_layers[0]` MoE RDMA combine；打包 `[264, 2048]` 的 `router+shared_gate` 权重与 `fused_router_topk8_sgate`；小批（`n_pairs <= 64`）采用 1-CTA 无锁确定性 `fast_align_experts`（加速 1.70×）；TP=2 专属 GDN `_delta` tile 调优（C1 `vt=16/w=4`，C8 `vt=32/w=8`）；`len(x) >= 16` 开启 `GB10_MOE_DUAL_STREAM=1` 双流重叠共享专家与路由专家计算。
   - **消除步间气泡 (`model.py`, `cache.py`, `engine.py`)**：
     - 固定桶对齐的 `draft_pad` CUDA Graph（配合永久 scratch KV 页）消除变长 `draft_init` 的波中 capture；`Batch.make_draft_steps` 单次合并上传 3 步草稿元数据；`propose_unrolled_parallel` 扩展覆盖 `1..8` 并发；连续索引零拷贝切片与预分配 pinned `host_ids` 回读缓冲。

---

## 3. 端到端评测结果对比（含单机 / 双机 vLLM 基线）

统一采用仓库冻结基准：8 条 ShareGPT prompt（1,124 input tokens），贪心解码每条 256 output tokens，忽略 EOS，4-step MTP，47,648 context，512 token budget，256 chunk size，C1 测 2 measured waves、C8 测 2–4 measured waves（吞吐 = 总输出 token / 整批墙钟时间，含 prefill）。
双机 vLLM 使用与单机基线完全相同的官方镜像 `local/vllm-qwen4:dec04-arm64`（`v0.1.dev26393+gf247de72b`）、`--distributed-executor-backend mp` 双节点无 Ray 模式、以及修复后的满血双路 200G RoCEv2（已验证双 Rail `rocep1s0f0` / `roceP2p1s0f0` 均有 RDMA 流量）。

| 配置 | 节点 | C1 吞吐 (t/s) | C1 TTFT (ms) | C8 吞吐 均值 / 峰值 (t/s) | C8 TTFT (ms) | 4111-tok 长文 TTFT (ms) | 128位 Teacher 一致率 | SpecBench Math | `node0` 显存 (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **vLLM 单机基线** (`dec04-arm64`) | `node0` | 41.58 | 138.5 | 170.46 | 360.3 | — | — | — | — |
| **vLLM 双机 TP=2** (`mp`, 双路 200G) | `node0+node1` | 63.08 (+51.7% vs 单机 vLLM) | 113.1 | 248.57 / 253.87 (+45.8%) | 287.5 | 1,228.2 | — (C1 0/8 确定性) | — | 19,568 (`node1`: 20,088) |
| **vLLM 双机 TP=2 + EP** (`mp`, 双路 200G) | `node0+node1` | 61.77 (+48.6% vs 单机 vLLM) | 101.8 | 253.25 / 254.64 (+48.6%) | 296.1 | **1,198.7** | — (C1 0/8 确定性) | — | 19,584 (`node1`: 20,104) |
| `gb10infer` 单机基线 W4A16 (`single`) | `node0` | 61.18 | 77.0 | 196.06 | 279.0 | 5,166.5 | 128/128 (基准) | 8/8 | 26,404 |
| `gb10infer` 旧版纯路由 EP (`ep`) | `node0+node2` | 59.10 | 74.0 | 219.54 | 260.0 | 4,699.3 | 124/128 (96.9%) | 8/8 | ~16,400 |
| `gb10infer` 双副本数据并行 (`dp`) | `node0+node2` | 61.45 | 80.0 | 261.80 | 254.0 | — | 128/128 | 8/8 | 26,404 |
| **`gb10infer` V3 严格基线精度 (`off`, `chunk=256`)** | `node0+node1` | 103.35 | 48.0 | 329.10 / 348.36 | 188.9 | 3,591.2 | 123/128 (96.1%) | 8/8 | 14,785 |
| **`gb10infer` V4.4 严格基线精度 (`off`, `chunk=256`)** | `node0+node1` | **104.49** (峰值 **104.83**) | **48.3** | **340.99 / 353.77** (**+34.6% / +38.9% vs 双机 vLLM EP**) | **180.2** | **1,297.1** (**2.77× vs V3**) | **123/128** (96.1%) | **8/8** | **15,221** (`node1`: 15,285) |
| **`gb10infer` V4.4 严格基线精度 (`off`, `chunk=512`, 默认)** | `node0+node1` | **104.06** (峰值 **105.83**, **+67.8% vs 双机 vLLM**) | **49.2** | **336.89 / 361.43** (**+33.0% / +41.9% vs 双机 vLLM EP**) | **186.3** | **971.4** (**3.70× vs V3 / 1.23× vs 双机 vLLM!**) | **122/128** (95.3%) | **8/8** | **15,221** (`node1`: 15,285) |
| **`gb10infer` V3 + GDN W4A16 (`gdn`)** | `node0+node1` | **107.49** (+70.4% vs 双机 vLLM / 2.59× 单机 vLLM) | **46.5** | **349.40 / 363.17** (+38.0% / +43.4% vs 双机 vLLM EP) | **173.3** | 3,150.6 | **122/128** (95.3%) | **8/8** | **14,308** |
| **`gb10infer` V3 + 全线性 W4A16 (`all`)** | `node0+node1` | **130.38** (+106.7% / 2.07× vs 双机 vLLM / 3.14× 单机 vLLM) | **44.7** | **359.93 / 376.97** (+42.1% / +48.9% vs 双机 vLLM EP) | **183.0** | 2,811.4 | 119/128 (93.0%) | **8/8** | **13,439** |

> 关键对比结论：
> 1. **在严格保持量化格式完全不变（`off`）的前提下，`gb10infer` V4.4 已在全部指标上全面反超双机 vLLM**：
>    - **C1 解码吞吐**：**104.1–105.8 t/s** vs 双机 vLLM `61.8–63.1 t/s`（**+65% 至 +71%**），C1 TTFT **48.3–49.2 ms** vs `101.8–113.1 ms`（**2.1×–2.3× 更快**），C1 跨波次确定性 **8/8** vs `0/8`。
>    - **C8 并发吞吐**：**336.9–341.0 t/s** 均值 / **361.4 t/s** 峰值 vs 双机 vLLM `248.6–253.3 t/s`（**+33% 至 +43%**），C8 TTFT 降至 **180.2–186.3 ms**（比双机 vLLM 低 ~105 ms）。
>    - **4,111-tok 长上下文 TTFT**：在同为 `chunk=256` 下从 V3 的 `3,591.2 ms` 压降至 **`1,297.1 ms`**（**2.77×**）；对齐 vLLM 的 `chunk=512`（`max_num_batched_tokens=512`）后进一步压入 1 秒内达到 **`971.4 ms`**（**3.70× vs V3，比双机 vLLM 的 `1,198.7–1,228.2 ms` 快 23%–26%**），彻底补齐了 V3 唯一落后于 vLLM 的长文预填充短板。
>    - **单卡显存**：`node0` **15,221 MiB** / `node1` **15,285 MiB**，比双机 vLLM（19,568–20,104 MiB）低约 **4.5 GiB/卡**。
> 2. **为什么双机 vLLM 仍大幅落后于 `gb10infer`**：启动日志证实 vLLM 在多节点 GB10（SM121、无 NVLink）上自动禁用 `SymmMemCommunicator`、`FlashInfer AllReduce` 与 `CustomAllReduce`，全部回退到 `PYNCCL`（每次 AllReduce 40.6–109.3 µs，而自研零拷贝双 Rail RDMA 仅 8.8–27.6 µs），且未做 Rank-1 独占全量预热 PLE 与 GPU 全展开 4-Step MTP Draft CUDA Graph。
> 3. **质量注记**：V4.4 严格基线精度（`off`）128-pos Teacher 一致率 **123/128 (96.1%)**（`chunk=256`）/ **122/128 (95.3%)**（`chunk=512`），SpecBench Math 8 题全部得到正确最终答案（第 `417` 题输出 `"Tom will catch up with Bob in 5 hours."` 后附带验算 `75 miles`，语义结果 8/8 全对），C1 均实现跨波次 **8/8 100% 确定性复现**。

---

## 4. 量化格式选型决策记录

### 4.1 当前采用格式：全程激活保留 BF16 的 Weight-Only 混合精度
计算主力为 **BF16 矩阵乘 + FP32 累加**（非 FP16），所有激活值均不量化到 4-bit，各模块精度分配如下：
- **256 个路由专家 MoE（主模型 40 层 + MTP 1 层）**：**INT4 W4A16**（group-32，BF16 scale，Marlin 寄存器反量化到 BF16 计算）。
- **20 GiB PLE N-gram Embedding**：**FP8 E4M3**（Rank 1 独占页缓存，每 token 仅随机读 2 KiB，零瓶颈）。
- **MTP Draft Head（前 32,768 高频词表）**：**NVFP4A16**（`--mtp-w4a16`，仅加速草稿预测，不改变目标模型验证结果）。
- **非专家线性层（GDN、Shared Expert、Attention、HyperConnection、Target LM Head）**：
  - 默认 `off`：全 **BF16**（与双机 vLLM 100% 同精度公平对标）；
  - 可选 `gdn` / `all`：加载时在线将 GDN QKV+z 或全部大线性投影压为 **NVFP4A16**（权重 FP4 E2M1 + E4M3 scale，激活仍为 BF16，走 FP4-Marlin）。
- **数值敏感小权重（Router、GDN `b/a` 门控、HC 4 行注入门控、Shared Expert Gate、Norm）**：始终保持 **BF16 / FP32**。

### 4.2 为什么坚持 Weight-Only 混合精度，不切原生 NVFP4 W4A4？
在 **GB10（273 GB/s LPDDR5X，极度带宽受限、算力严重过剩）+ C1–C8 解码 + 4-Step MTP** 场景下，不采用整模型 NVFP4 W4A4 基于以下实测物理依据（详见同仓库单机实测 `docs/research/gb10-qwen4-nvfp4-verify.md`）：
1. **MoE 专家权重并未变小，省不出显存带宽**：
   - `INT4 W4A16`：`0.5 B`（4-bit 权重）+ `2 B / 32`（BF16 scale）= **`0.5625 B / 权重`**；
   - `NVFP4 W4A4`：`0.5 B`（4-bit 权重）+ `1 B / 16`（FP8 E4M3 scale）= **`0.5625 B / 权重`**（另含全局 scale）。
   - Nsight Compute 实测第 0 层真实路由专家 L2 读缺失总量：C1 为 **60.96 vs 61.72 MiB**，C8 为 **255.88 vs 258.59 MiB**；激活向量仅 4 KiB/token，不足单专家权重（1,728 KiB）的 1/430，压缩激活几乎不省搬运时间。
2. **小并发路由极度稀疏，FP4 Tensor Core 分块严重空转 + 动态量化开销**：
   - 256 选 8 在 C1（5 行 MTP 验证）仅平均分到 **1.11 行/专家**，C8（40 行）仅 **2.12 行/专家**；
   - CUTLASS FP4 分块需 32 行对齐（有效行利用率仅 **3.5%–6.6%**，而 Marlin W4A16 仅需 8 行对齐），叠加每层两次动态激活量化与重排，实际有效读带宽更低（213.6 → 192.1 GB/s），完整专家算子更慢（C1 345.1 → 364.6 µs；C8 1,200.1 → 1,232.4 µs）。
3. **4-bit 激活噪声拉低 MTP 接受率**：
   - 同版引擎同卡实测，4-Step MTP 接受率从 **34.84% 降至 33.05%**（C8 从 **34.58% 降至 32.56%**），总解码轮数增加 ~3%–7%，端到端吞吐反降 **6.1%–6.7%**（C1 61.51 → 57.41 t/s；C8 203.34 → 190.95 t/s）。
4. **反观非专家线性层压成 `NVFP4A16` 反而大幅提速**：
   - 非专家层从 **BF16（2.0 B/权重）→ NVFP4A16（0.5625 B/权重）** 权重真实缩小 **3.5×**，且激活保持 BF16 不引入额外量化开销，因此双机实测 C1 从 103.35 跃升至 130.38 t/s（+26.2%），C8 从 329.1 升至 359.9 t/s（+9.4%）。
5. **不选 W3A16/W2A16 与适用边界**：
   - Qwen4 256 选 8 细粒度专家对 3-bit 以下量化较敏感，易掉质量与 MTP 命中率；
   - 仅在 **高并发大 batch（C32–C64+，单专家分到 ≥16–32 token）或超长 Prefill（算力受限）** 场景下，`NVFP4 W4A4` 的算力优势才开始超过带宽与打包开销。

### 4.3 后续若做离线校准的演进方向
若未来需要制作一份兼顾极限吞吐（125–130 t/s）与高 Teacher 一致率（96%+）的离线量化权重，推荐保持同一 **Weight-Only（A16）** 路线：
- MoE 路由专家 + Shared Expert + GDN QKV+z：**离线校准版 `NVFP4A16`**（group-16，AWQ/GPTQ 校准，走 FP4-Marlin）；
- Attention QKV/O + HyperConnection + Target LM Head：**`FP8 W8A16`**（带宽减半、近乎零损）；
- Router / `b/a` 门控 / HC inject / Norm：**BF16 / FP32**；PLE：**FP8**。

---

## 5. 构建与一键启动方式

### 编译零拷贝 RDMA 扩展（需在 `node0` 和 `node1` 各执行一次）
```bash
docker run --rm --gpus all \
  -v $HOME/gb10infer:/project:ro \
  -v $HOME/.cache/gb10infer/rdma:/rdma \
  --entrypoint python3 local/vllm-qwen35:26.07-xgrammar-0.2.4 \
  /project/tools/build_rdma.py /rdma
```

### 启动双机服务
```bash
# 在 node0（Rank 0，默认监听 127.0.0.1:18247，严格基线精度 off）
./tools/run_qwen4_tp2.sh rank0

# 在 node1（Rank 1）
./tools/run_qwen4_tp2.sh rank1

# 可选：启用 GDN W4A16 或 全线性层 W4A16（两端需保持一致）
GB10_QWEN4_LINEAR_W4A16=gdn ./tools/run_qwen4_tp2.sh rank0
GB10_QWEN4_LINEAR_W4A16=all ./tools/run_qwen4_tp2.sh rank0

# 停止服务
./tools/run_qwen4_tp2.sh stop
```

---

## 6. 单元测试覆盖
在 `node1` 使用真实 Qwen4 权重（`GB10_TEST_QWEN4`）与 `gb10_rdma.so` 执行核心测试套件（**24/24 全部通过**，耗时 7.3s）：
- `tests/test_expert_parallel.py`（9/9 通过）：二进制控制面编解码、legacy 缓存同步、TP=2 二进制与全展开草稿回放、`fused_router_topk8` 与 `fused_router_topk8_sgate` 零误差验证、1-CTA `fast_align_experts` 逐位一致验证、`ple_gather_u8` 与 `ple_dequant_fp8_bf16` 逐位一致验证、`_qsa_paged_attn` vs `_indexed_context` 等价验证、多序列 varlen FLA `chunk_gated_delta_rule` vs `_delta` 等价验证、`TPInt4Experts` vs 单卡 `CompressedInt4Experts` 数值等价验证。
- `tests/test_qwen4.py`（15/15 通过）：PLE N-gram 历史与页预取、真实打包 INT4 专家、HC 混合注入、膨胀卷积、4 步 GDN 状态回放、跨预算 QSA 稀疏注意力与短注意力分块测试全部通过。
