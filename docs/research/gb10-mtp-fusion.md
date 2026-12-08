# GB10 上的 Qwen3.5-9B 残差归一化与 MTP 算子融合

2026-12-01，单颗 NVIDIA GB10。第一处优化位于 32 层文本主干的输入与 post-attention 归一化，第二处位于 MTP 草稿层。Qwen3.5-9B 对 MTP 的 embedding 和上一层 hidden state 分别执行宽度 4096 的 RMSNorm，然后按 embedding 在前、hidden 在后的顺序拼为 8192 维。NVIDIA vLLM 26.07 的模型实现在这里分别调用两个归一化和一次拼接。上游另有同数学语义的单 kernel Triton 实现。[模型前向](https://github.com/vllm-project/vllm/blob/b11d81e1eb9dfbba23b3a0a8a5e4473b5e4e6677/vllm/model_executor/models/qwen3_5_mtp.py#L137-L156) · [上游 Triton 对照](https://github.com/vllm-project/vllm/blob/b11d81e1eb9dfbba23b3a0a8a5e4473b5e4e6677/vllm/kernels/triton/fused_pre_fc_norms.py)

## 主干残差与权重偏移

Qwen3.5 的普通 RMSNorm 在 FP32 中乘 `1 + raw_weight`。本机 vLLM 26.07 的 GemmaRMSNorm 在 forward 计算这个 FP32 权重，其 `vllm_c` 残差归一化后端要求权重与激活同 dtype。BF16 激活配 FP32 有效权重会落到其原生表达式。这里可以直接读取原始 BF16 权重，在寄存器里完成偏移。[归一化语义](https://github.com/vllm-project/vllm/blob/b11d81e1eb9dfbba23b3a0a8a5e4473b5e4e6677/vllm/ir/ops/layernorm.py) · [后端 dtype 条件]($HOME/vllm/vllm/kernels/vllm_c.py:47)

`torch.ops.gb10infer.residual_rmsnorm(x, residual, raw_weight)` 返回归一化输出与下一层残差，两者均为 BF16，调用方输入可继续使用。第一个 CUDA kernel 计算 FP32 的 `(x + residual)²`。随后复用 ATen 原始的逐行 FP32 mean。最后一个 CUDA kernel 根据均值归一化、乘有效权重，并写出归一化与残差。归一化始终使用尚未舍入的 FP32 加法结果。最初的单 kernel 版把求均值改为手写树形规约，虽然通过一个 BF16 间距的单算子误差检查，却在 8 路真实生成中改变了贪心 token。最终实现保留原规约顺序，并对基线 FP32 公式检查两份输出逐元素相同。[残差实现](../../src/gb10infer/backends/gb10/residual_rmsnorm.cu) · [主干集成](../../integrations/vllm/qwen35-residual-nv26.07.patch)

## MTP 的归一化与拼接

融合 kernel 把每个 token 的两条输入分配给两个独立的线程块。每块 256 线程，每线程缓存 16 个 BF16 值，以 FP32 累加平方和。各 warp 用一次块同步交换部分和，然后算 `x × rsqrt(mean(x²) + 1e-6) × (1 + raw_weight)`，最后舍入到 BF16，直接写到输出行的对应半边。由此省去两个中间张量的写入与回读，每个 token 共 **32 KiB 逻辑读写**，缓存命中会改变实际 DRAM 流量。FC 仍走原来的 GEMM。[CUDA 与内联 PTX](../../src/gb10infer/backends/gb10/mtp_norm_concat.cu)

内联 PTX 明确指定 128 位加载、存储和成对 BF16 舍入。另编译了只用 CUDA 向量类型与转换 intrinsic 的同一算法。CUDA 13.3.73 对 MTP 两版生成的 200 条 SASS 指令机器码逐字节相同，其中有 4 条 `LDG.E.128`、2 条 `STG.E.128`、8 条 `F2FP.BF16.F32.PACK_AB` 和 1 条块屏障。这些是 kernel 指令体中的静态计数。[共享 PTX 实现](../../src/gb10infer/backends/gb10/bf16_norm.cuh) · [NVIDIA 内联 PTX 说明](https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html)

PyTorch 入口是 `torch.ops.gb10infer.mtp_norm_concat(embeds, hidden, embed_weight, hidden_weight)`。输入在同一张卡上，激活为 BF16 `[N,4096]`，两组权重都是原始 BF16 `[4096]`。实现使用调用方当前设备与 stream，返回 `[N,8192]`，支持空批、对齐的带行跨度视图及 CUDA Graph。步幅或地址无法用于向量访问时会建立连续对齐副本。Meta 实现让 `torch.compile` 可以追踪动态行数。[PyTorch 绑定](../../src/gb10infer/backends/gb10/mtp_binding.cpp) · [vLLM 集成补丁](../../integrations/vllm/qwen35-mtp-nv26.07.patch)

## 算子与真实投影实测

取官方 BF16 checkpoint `c202236235762e1c871ad0ccb60c8ee5ba337b9a` 中的两份 MTP 归一化权重与 `mtp.fc.weight`，激活使用固定种子的合成输入。独立 FP64 参考先各自归一化，再舍入到 BF16 后拼接。所有测点的融合输出都在参考的一个相邻 BF16 表示值内。额外覆盖了未对齐切片、非连续激活/权重、零输入、极小值、空批、错误形状与 dtype、动态形状编译。投影对照对同一份真实 FC 权重使用相同 GEMM。[正确性与计时程序](../../benchmarks/kernels/bench_mtp_fusion.py)

下表单位为 µs/次，取 5 个独立进程的中位数。每进程 7 轮随机化后端顺序，每轮 5 个 CUDA Event 样本。准备阶段每图 32 次调用，含 FC 每图 4 次。表中的三步基线用两个 FlashInfer `gemma_rmsnorm` 与一次 `torch.cat`。Triton 使用上游固定提交的 `fused_pre_fc_norms`。原有 vLLM 服务同时驻留，GPU 频率未锁定。

| 活跃 token | 输入/输出缓冲 | 三步基线 | 上游融合 Triton | 融合 CUDA | 融合 CUDA + PTX |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 重用一组 | 3.53 | 1.74 | 1.40 | 1.40 |
| 8 | 重用一组 | 4.39 | 1.99 | 1.48 | 1.49 |
| 32 | 重用一组 | 4.79 | 2.25 | 1.99 | 2.00 |
| 512 | 重用一组 | 117.09 | 52.71 | 54.02 | 54.10 |
| 512 | 轮换八组 | 116.84 | 75.40 | 73.78 | 72.94 |

8 token 时，加入后续 `8192 → 4096` 的真实投影，三步基线加 FC 为 **296.02 µs**，融合 PTX 加 FC 为 **292.40 µs**。该 BF16 权重矩阵占 64 MiB。512 token 的轮换测试读写合计 128 MiB 的输入和输出，超过本机 24 MiB L2。两个 CUDA 版本有相同的机器指令，表中的时间波动没有给出 PTX 的独立加速证据。

主干残差归一化单独计时，原始权重取自第 0 层 post-attention norm。8 行时，同语义的 PyTorch eager 表达式为 **16.98 µs**，保留 ATen mean 的实现为 **5.58 µs**。32 行分别为 **21.98 / 9.08 µs**，512 行轮换八组缓冲区分别为 **351.48 / 134.73 µs**。调用均计算归一化和残差两份输出。实际 vLLM 的整体收益通过下文的生成对照衡量。

## 整模型生成

基线是 NVIDIA 镜像 `nvcr.io/nvidia/vllm:26.07-py3` 中的 vLLM V1。整模型测试镜像 `local/vllm-qwen35:26.07-xgrammar-0.2.4` 由它构建，使用 xgrammar 0.2.4。实查 vLLM 安装包版本为 `0.24.0+092c4842.nv26.7.59534043`，引擎日志显示 `0.24.0+092c4842.dev`。两侧使用同一镜像、同一份官方 Qwen3.5-9B BF16 权重与同一已加载的模型。基线关闭本项目的融合开关，执行 vLLM 原有实现。开启融合后，调度、缓存、模型执行和 MTP 验证仍由 vLLM 负责。此表衡量两处算子对 vLLM 的增益，独立自研引擎与 vLLM 的横向比较尚待完成。[镜像构建文件]($HOME/qwen35-vllm-deployment/Dockerfile) · [融合开关与路径检查](../../benchmarks/engine/bench_mtp_generation.py)

单台 GB10，离线 `LLM.generate`，单进程 eager、原生 MTP 深度 2，关闭前缀缓存与思考模式。每请求贪心生成 64 个 token，输入为 22–36 个 token 的中文、英文、代码与数学提示。在同一已加载的模型中对两条路径各用相同的 batch 和输出长度预热，交替执行 A/B、B/A，共 6 对。客户端墙钟覆盖 prefill、draft、verify、调度与输出。1 路与 8 路分别表示一次提交的请求数，8 路列给出聚合输出 tok/s。独立运行的原有服务仍驻留在该设备。

| 启用的优化 | 请求数 | vLLM 原有算子中位数 tok/s | vLLM 接入自研算子中位数 tok/s | 逐对吞吐比的中位增幅 |
| --- | ---: | ---: | ---: | ---: |
| 仅 MTP 输入 | 1 | 16.91 | 16.92 | +0.15% |
| 仅 MTP 输入 | 8 | 139.32 | 139.78 | +0.21% |
| 主干残差归一化与 MTP 输入 | 1 | 16.76 | 17.27 | **+2.82%** |
| 主干残差归一化与 MTP 输入 | 8 | 137.82 | 142.70 | **+3.26%** |

两处均启用的 6 对测试中，1 路吞吐提升范围为 2.68%–3.55%，8 路为 3.15%–3.91%。输出按请求逐 token 核对，四组均通过。8 路每次交付 512 个 token，基线接受 310/404 个草稿，开启两处融合时接受 310/402 个。计时前用单独的 8 路探针确认了 260 次残差算子调用和 8 次 MTP 融合算子调用，计时时移除探针。吞吐是两个开关的总体效果，包含草稿路径和接受行为的变化。[生成 benchmark](../../benchmarks/engine/bench_mtp_generation.py) · [逐轮原始数据与 SASS 指纹](results/qwen35-mtp-fusion-gb10.json)

另外运行了独立 EngineCore 工作进程模式。8 路重复生成时，关闭与开启融合的运行分别出现了 5 和 4 个「请求与首轮基线 token 序列不同」的记录，因此这组数据仅用于诊断，未计入固定输出表。单进程两处均启用的最终运行在结果写盘后以 0 退出，PyTorch 的 `torch.library` 析构回调打印了 `UnicodeDecodeError`；早先未挂载扩展的启动探针也出现过该退出日志。对最终 CUDA kernel 的独立 Compute Sanitizer memcheck、synccheck 均为 0 errors。在线 HTTP、随机采样和长上下文的收益仍待测量。

## 复现与接入

在项目根目录执行。扩展依赖运行时 PyTorch 的 C++ ABI，下面用测试所用的镜像编译。临时目录保存编译缓存和输出。

~~~bash
work=$(mktemp -d)
model_store=$HOME/models/qwen3.5-9b-bf16/hf-cache/hub/models--Qwen--Qwen3.5-9B
rev=c202236235762e1c871ad0ccb60c8ee5ba337b9a
image=nvcr.io/nvidia/vllm:26.07-py3
docker run --rm --network none --gpus all -e MAX_JOBS=2 -v "$PWD:/project:ro" -v "$work:/work" \
  --entrypoint python3 "$image" /project/tools/build_mtp.py /work/extension
docker run --rm --network none -v "$PWD:/project:ro" -v "$work:/work" \
  --entrypoint /usr/local/cuda/bin/nvcc "$image" -std=c++17 -O3 -lineinfo -arch=sm_121 \
  --shared -Xcompiler=-fPIC -DGB10_PLAIN_CUDA /project/src/gb10infer/backends/gb10/mtp_norm_concat.cu \
  -o /work/plain.so
~~~

将上方引用的上游 Triton 文件保存为 `$work/fused_pre_fc_norms.py`，测试版本 SHA-256 为 `6adcac46e83aeb9d64daee39ae1989c81abbced991dc9400e9894e9320e1daa4`。给基准传入以下参数。

~~~bash
for seed in 1 2 3 4 5; do
  docker run --rm --network none --gpus all -e OMP_NUM_THREADS=1 \
    -e TRITON_CACHE_DIR=/work/triton -e TORCHINDUCTOR_CACHE_DIR=/work/inductor \
    -v "$PWD:/project:ro" -v "$work:/work" -v "$model_store:/model:ro" --entrypoint python3 "$image" \
    /project/benchmarks/kernels/bench_mtp_fusion.py --model "/model/snapshots/$rev" \
    --library /work/extension/gb10_mtp.so --plain-library /work/plain.so \
    --upstream-triton /work/fused_pre_fc_norms.py --seed "$seed" --output "/work/micro-$seed.json"
done
~~~

在 vLLM 26.07 中使用时，可把两个补丁应用到源码，或只在实验容器里挂载修改后的文件。`GB10_MTP_LIBRARY` 与 `GB10_RESIDUAL_LIBRARY` 可独立开启，均指向同一共享库。补丁仅在相应的 BF16 配置、未量化且计算能力 12.1 时选择融合路径。测试镜像由本机 vLLM 26.07 镜像更新 xgrammar 而来。下例重放整模型测试。该 benchmark 固定为单卡 eager。参数 `--fusion mtp`、`residual`、`both` 可选择对应对照。

~~~bash
engine_image=local/vllm-qwen35:26.07-xgrammar-0.2.4
modules=vllm/model_executor/models
installed=/usr/local/lib/python3.12/dist-packages/$modules
mkdir -p "$work/source/$modules"
for name in qwen3_5.py qwen3_5_mtp.py; do
  docker run --rm --network none --entrypoint cat "$engine_image" "$installed/$name" > "$work/source/$modules/$name"
done
git -C "$work/source" apply "$PWD/integrations/vllm/qwen35-mtp-nv26.07.patch"
git -C "$work/source" apply "$PWD/integrations/vllm/qwen35-residual-nv26.07.patch"
docker run --rm --network none --gpus all --shm-size=1g -e OMP_NUM_THREADS=2 \
  -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_ENABLE_V1_MULTIPROCESSING=0 \
  -e PYTHONPATH=/project/benchmarks/engine \
  -e GB10_MTP_LIBRARY=/work/extension/gb10_mtp.so -e GB10_RESIDUAL_LIBRARY=/work/extension/gb10_mtp.so \
  -e XDG_CACHE_HOME=/work/engine-cache \
  -e TRITON_CACHE_DIR=/work/triton -e TORCHINDUCTOR_CACHE_DIR=/work/inductor \
  -v "$work:/work" -v "$work/source/$modules/qwen3_5_mtp.py:$installed/qwen3_5_mtp.py:ro" \
  -v "$work/source/$modules/qwen3_5.py:$installed/qwen3_5.py:ro" -v "$PWD:/project:ro" \
  -v "$model_store:/model:ro" --entrypoint python3 "$engine_image" \
  /project/benchmarks/engine/bench_mtp_generation.py --model "/model/snapshots/$rev" --fusion both --output /work/engine.json
~~~
