# Qwen3.5-9B 主干 MLP 的 4-bit 量化与 8 并发

同一颗 GB10、同一份 Qwen3.5-9B 权重，固定四步 MTP。使用日常 8 条 ShareGPT 首轮请求，输入为 22–403 token。八条同时提交，按自然 EOS 或 1,024 个新 token 停止，完成后在途数逐渐下降。每个配置在独立进程中预热八条，再完整回放两轮。总输出 t/s 用两轮实际生成 token 总数除以两轮总墙钟，含 prefill。单请求解码 t/s 是各请求从首 token 到末 token 的生成速度中位数。机器上有另一个模型服务驻留，GPU 时钟未锁。[题单](../../benchmarks/engine/workloads/sharegpt_1000.json) · [测速程序](../../benchmarks/engine/bench_public.py) · [原始计时、输出和质量记录](results/qwen35-sharegpt-c8-mlp-nvfp4-gb10.tar.gz)

| 配置 | 总输出 t/s | 单请求解码 t/s | 首 token 中位数 ms | 草稿接受率 | 每轮输出 token | 平均每轮秒数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM BF16 | 131.45 | 21.57 | 238.66 | 52.85% | 6,058 | 46.09 |
| vLLM MLP W4A16 | 165.47 | 29.24 | 377.56 | 50.71% | 5,996 | 36.24 |
| vLLM MLP W4A4（校准全局激活尺度） | 177.46 | 29.23 | 244.32 | 51.54% | 6,163 | 34.73 |
| 自研 BF16 | 175.59 | 27.62 | 172.37 | 47.95% | 6,385 | 36.36 |
| 自研 MLP W4A16 | **269.26** | **44.22** | 185.14 | 50.69% | 6,209 | 23.06 |
| 自研 MLP W4A4（校准全局激活尺度） | 240.65 | 43.30 | **133.23** | 49.27% | 5,665 | 23.54 |
| 自研 MLP W4A4（动态全局激活尺度） | 240.71 | 41.48 | 144.62 | 48.52% | 5,866 | 24.37 |

| 执行后端 | W4A16 峰值 CUDA allocated | W4A16 peak reserved | W4A4 峰值 CUDA allocated | W4A4 peak reserved | 同精度预留差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| vLLM | 23.021 GiB | 23.285 GiB | 23.021 GiB | 23.273 GiB | −0.012 GiB |
| 自研 | 23.341 GiB | 23.603 GiB | 23.341 GiB | 23.740 GiB | +0.137 GiB |

这次按每个 8 并发测速 worker 分别清零 allocator 峰值，再计时回放并读取当前值、峰值 allocated 和 peak reserved。四格来自独立进程各两轮，四组均固定 12 GiB KV。allocated 和 reserved 由 PyTorch CUDA allocator 统计，不包含其他进程显存。另有常驻模型服务，共享 GB10；CUDA driver 的可用内存读数会随该服务、异步回收和 WDDM 统一内存波动，本次不把它当作模型显存占用。跨引擎比较 CUDA 上下文、库内部工作区等部分也有区别。[逐轮 allocator 计数和可复核原始运行](results/qwen35-nvfp4-memory-c8-gb10.tar.gz)

## 权重文件大小

W4A16 和 W4A4 checkpoint 的 36 个 safetensors 分片是同一组硬链接，每种约 **11.51 GiB**，不是两份精度不同、体积不同的权重文件。文件内容包括未量化的 attention、GDN、embedding、LM head 和 MTP 层，也包括 32 层 NVFP4 MLP、分块 scale 与校准 scale。整份源 BF16 checkpoint 的 safetensors 是 **17.98 GiB**。此原型只量化 MLP，文件实际少约 **6.47 GiB**。32 层 MLP 权重与量化 scale 自身从 BF16 的 9.00 GiB 降到约 2.53 GiB。两种模式可共享磁盘文件并用不同 config 描述，运行时选用不同的权重处理和 GEMM 路径。

vLLM W4A16 和 W4A4 相对 vLLM BF16 的总吞吐分别提高 **25.88%** 和 **35.00%**。W4A4 比 W4A16 的总吞吐高 7.24%，两者的单请求解码速度中位数均约 29.2 t/s。请求长度和结束顺序影响整批完成时间。两端使用相同量化方案时，自研 W4A16 比 vLLM W4A16 高 **62.72%**，校准尺度的自研 W4A4 比 vLLM W4A4 高 **35.61%**，BF16 高 **33.58%**。

自研 W4A16、校准尺度 W4A4 和动态尺度 W4A4 相对自研 BF16 的吞吐分别提高 53.34%、37.05% 和 37.09%。原先的 104.84% 使用自研 W4A16 和 vLLM BF16，同时改变了引擎与精度。七种配置各自重复回放时，各自的八份输出均逐 token 一致。两端同精度跨引擎比较，W4A16 和校准尺度 W4A4 各有 0/8 条整段输出完全相同。旧 vLLM BF16 回放在结果落盘后的 Python 退出清理阶段记录了一条 UnicodeDecodeError，容器退出码为 0。

## vLLM 的同精度对照

使用镜像自带的 vLLM V1 `0.24.0+092c4842.nv26.7.59534043` 和原生 ModelOpt 混合精度加载器。两份 checkpoint 共享全部 safetensors 文件，由配置决定 W4A16 或 W4A4。每层 gate 和 up 使用拼接后的同一全局权重尺度，down 单独计算。运行时检查了目标模型的 64 个打包投影和草稿层的两个 BF16 MLP 投影。vLLM W4A16 的 64 个投影都选中 Marlin，W4A4 的 64 个都自动选中 FlashInfer CUTLASS。[权重导出](../../benchmarks/engine/export_vllm_mlp_nvfp4.py) · [引擎内实际加载检查](../../benchmarks/engine/vllm_mlp_audit.py) · [两端原始回放与校准文件](results/qwen35-vllm-c8-mlp-nvfp4-gb10.tar.gz)

vLLM W4A4 从 checkpoint 读取逐投影的全局激活尺度，每次前向仍动态计算块尺度。校准使用固定 ShareGPT 题单的第 9–40 条，BF16 目标模型同时记录 prefill 和生成最多 16 个新 token 时的 MLP 输入峰值。测速使用第 1–8 条。自研 W4A4 额外用同一组 64 个全局尺度回放，使量化方案对齐。另从源权重重新计算后逐字节核验了 64 个打包矩阵及块尺度，剩余 679 个 checkpoint 张量也和源文件逐字节一致。[校准程序](../../benchmarks/engine/calibrate_mlp_nvfp4.py)

## 权重范围和内核

实验从官方 BF16 权重加载，只转换目标模型 32 层中打包的 gate/up 和 down。两条路径用同一种 NVFP4 格式，每 16 个权重共用一个 E4M3 scale，每张打包矩阵另有一个 FP32 scale。按 4,831,838,208 个 MLP 权重计算，BF16 占 9.00 GiB，4-bit 数值和块 scale 的逻辑大小是 2.53 GiB，另有全局 scale 和后端工作区。实际转换发生在 BF16 模型载入后，加载峰值需另测。MTP 层、GDN、注意力投影、embedding、LM head 和 KV 缓存沿用基线精度，GDN 的递归状态为 FP32。[权重转换](../../src/gb10infer/nvfp4.py) · [NVIDIA NVFP4 格式](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)

W4A16 用 Marlin 读取打包权重，激活为 BF16。W4A4 在每次投影前动态求激活张量最大绝对值、量化 16 元素块，再用 CUTLASS 做 NVFP4 GEMM，两条路径均输出 BF16。使用镜像内 vLLM 的量化与 GEMM 算子，调度、模型执行及目标验证走自研引擎。本轮采用直接按最大值缩放的实验配方。[vLLM Marlin W4A16](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/nvfp4/marlin.py) · [vLLM CUTLASS NVFP4](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/nvfp4/cutlass.py)

用第 0 层真实权重和固定随机 BF16 激活，预热后交替重放 CUDA Graph，计入激活处理。下表是 gate/up 的算子速度比，分母为同形状 BF16。8 个请求的四步验证最多有 40 行，256 行对应一个完整的 prefill 块。40 行时 W4A16 在 gate/up 和 down 上分别达到 BF16 的 3.49 和 4.71 倍。256 行时 W4A4 的 gate/up 达到 BF16 的 2.80 倍。这给出了后续按形状对照内核的理由。下表每个形状反复读取同一张矩阵，整模型的权重访问和输出速度见上表。[算子基准](../../benchmarks/kernels/bench_nvfp4_mlp.py)

| gate/up 行数 | FP8 / BF16 | W4A16 / BF16 | W4A4 / BF16 |
| ---: | ---: | ---: | ---: |
| 1 | 1.91× | 3.60× | 3.23× |
| 5 | 1.91× | 3.60× | 3.20× |
| 8 | 1.88× | 3.54× | 3.11× |
| 40 | 1.86× | 3.49× | 3.01× |
| 256 | 1.94× | 1.00× | 2.80× |

## 相同前缀上的数值保真度

沿用已有 30 条序列、469 个固定位置的 BF16 参考。在相同前缀上计算完整词表的目标 logits 与第一个 MTP 提议。该测试按固定分块执行前向，独立于 8 并发吞吐回放。自研 W4A16 的目标 top-1 与 BF16 匹配 441/469，自研动态全局尺度的 W4A4 匹配 447/469。校准全局尺度的这轮对照只测速度。回答质量还需要用有标准答案的独立任务评估。[逐位置比较程序](../../benchmarks/engine/bench_projection_quality.py) · [既有 BF16 参考与 FP8 结果](gb10-projection-profile.md)

| 配置 | 目标 top-1 匹配 | 草稿 top-1 匹配 | 平均 KL(BF16 ∥ 候选) | 平均下一 token NLL |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 469/469 | 469/469 | 0 | 1.4100 |
| 主干 MLP W4A16 | 441/469 | 417/469 | 0.03376 | 1.4315 |
| 主干 MLP W4A4 | 447/469 | 408/469 | 0.03874 | 1.4358 |

## 四步 MTP 草稿的 W4A16 优化

在主干 MLP 已用 W4A16 的前提下，同一批 ShareGPT 请求的 Nsight Systems 稳态窗口覆盖 10 次目标验证，每次开始时有 8 条活跃请求。原实现在这个窗口执行了 40 次 BF16 草稿前向和 40 次草稿选词，两者的 CUDA event 合计为每个目标步 14.57 ms。整个窗口每步平均 68.75 ms，GPU 活动覆盖墙钟的 94.98%。吞吐另在关闭 profiler 时测量。

| Nsight 解码窗口，每个目标步的平均耗时 ms | 原 BF16 草稿 | W4A16 草稿 |
| --- | ---: | ---: |
| 目标主干前向 / 全词表投影 | 42.53 / 9.49 | 41.87 / 9.53 |
| 四次草稿前向 / 四次草稿选词 | 8.86 / 5.71 | 2.96 / 2.45 |
| 整步墙钟 | 68.75 | 57.75 |

两次采样都提议并校验了 320 个草稿 token，两组分别接受 166、156 个。草稿前向加选词降至每个目标步 5.41 ms。[两份 Nsight 时间线、CUDA event 和逐请求原始记录](results/qwen35-sharegpt-w4a16-mtp-gb10.tar.gz)

`--mtp-w4a16` 用 Marlin 执行草稿 FC、QKV、attention 输出、MLP gate/up 和 down，并为 32,768 个连续草稿词另建 W4A16 权重。按实际矩阵形状，这六块权重每次草稿调用的逻辑大小从 BF16 的 720 MiB 降至约 202.5 MiB（含分块 scale）。实际显存流量取决于缓存命中。842 个尾部候选继续读取 BF16 权重，目标验证仍对完整 248,320 词做 BF16 输出投影。[MTP 模型与词表路径](../../src/gb10infer/model.py) · [vLLM Marlin FP4 实现](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py)

同机重测 `c038cbe`，以 8 条原始请求同时入队、自然 EOS 或 1,024 个新 token 停止。下表两端均固定四步 MTP，主干 32 层 MLP 均为 W4A16，各跑两轮。吞吐取总输出除以总墙钟，含 prefill，延迟取 16 个逐请求样本的中位数。

| 8 并发指标 | 原 BF16 草稿 | W4A16 草稿 |
| --- | ---: | ---: |
| 两轮各自的总输出 t/s | 271.47 / 272.76 | 306.90 / 309.87 |
| 合并总输出 t/s | 272.12 | **308.38（+13.33%）** |
| 请求/s | 0.351 | 0.383（+9.26%） |
| 每轮输出 token / 墙钟 s | 6,209 / 22.82 | 6,440 / 20.88 |
| 首 token 中位数 ms | 184.21 | 192.70 |
| 单请求解码中位数 t/s | 44.66 | 48.85 |
| 草稿接受率 | 50.69% | 49.31% |

原版每轮用 353 次目标步，新版用 368 次。两版各自的两轮均逐 token 复现。跨版本 8 条长回复全部出现分歧，每条的第一个不同 token 落在第 92–334 个生成位置。草稿接受路径影响后续验证的批形状，这个实现使用的低精度投影与 attention 会随形状和分块产生舍入差异。

原生 vLLM 也固定四步，加载同一份主干 MLP W4A16 导出权重，MTP 使用原生 BF16 草稿。从原编译缓存加载主干与草稿的 AOT 产物后，两轮为 164.72、165.10 t/s，合并 **164.90 t/s**，每轮 5,996 个 token，8/8 条逐 token 复现此前 165.47 t/s 那次的输出。自研 W4A16 草稿版比这次 vLLM 快 **87.00%**，其中包括两种引擎及草稿实现的差异。另在独立缓存中编译的 vLLM 为 159.65 t/s，每轮 5,891 个 token。两种缓存配置各自的两轮均重复一致。两次 vLLM 进程都在完整结果落盘后由 PyTorch 的退出清理记录了 `UnicodeDecodeError`，容器退出码均为 0。[原始计时、加载核验与退出日志](results/qwen35-sharegpt-w4a16-mtp-gb10.tar.gz)

为控制回答长度，两种配置按与自然结束测试相反的顺序重放相同 8 题，把每题输出固定到 256 个 token。每轮两端都实际生成 2,048 个 token，8 并发各测两轮，单并发各测一轮。

| 固定输出，含 prefill | 原 BF16 草稿 t/s | W4A16 草稿 t/s | 吞吐变化 | 256 个输出 token 均相同的请求 |
| --- | ---: | ---: | ---: | ---: |
| 8 并发 | 297.08 | **338.65** | **+13.99%** | 6/8 |
| 单并发 | 52.34 | **61.43** | **+17.38%** | 4/8 |

另用 30 条固定序列，在相同前缀、相同分块的 469 个位置上，按顺序散列整个 248,320 词的 BF16 目标 logits。两种草稿配置的 SHA-256 同为 `ed1a262a04b64d1eb1f5f248e5b4aca99d3d690da28bd23d5da9f2c4ebfa23f5`。与未量化模型比较，两种配置的目标 top-1 都匹配 441/469，平均 KL 均为 0.03376。第一个 MTP 草稿与未量化参考的 top-1 匹配数从 417/469 降至 397/469。本轮衡量概率分布与生成行为，实际答题正确率仍待有标准答案的题集评估。

GB10 上的 18 项回归测试均通过，覆盖部分接受后的状态提交、请求交错与取消、流式输出和草稿词表。新增测试检查了未对齐的 131 词量化前缀、切换前缀长度和从稀疏尾部选词。[草稿前缀回归测试](../../tests/test_nvfp4.py)

复跑草稿优化时，在下方的 W4A16 基准参数上增加 `--mtp-w4a16`。固定输出对照使用 `--max-output 256 --sweeps 8 1 8`。核对固定前缀时，基线与候选均对同一份 BF16 参考执行 `bench_projection_quality.py --mlp-nvfp4 w4a16 --mtp 4`，候选再加 `--mtp-w4a16`，比较两份 JSON 的 `target_logits_sha256`。两份 Nsight 采样均用如下命令，候选在末尾增加相同的草稿选项并使用独立输出路径。

~~~bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o /work/mtp-parent \
  python3 benchmarks/engine/profile_public.py --model "$SNAP" --extension "$EXT" --tasks "$TASKS" \
  --engine native --mtp 4 --defer-gdn --draft-vocab-prefix 32768 --mlp-nvfp4 w4a16 \
  --max-seqs 8 --kv-cache-gib 12 --steps 10 --output /work/mtp-parent.json
nsys export --type sqlite --output /work/mtp-parent.sqlite /work/mtp-parent.nsys-rep
python3 benchmarks/engine/analyze_cpu_trace.py /work/mtp-parent.sqlite --output /work/mtp-parent-timeline.json
~~~

## 复现

使用 README 的容器与权重挂载，以下命令在配置好的环境中运行。`$SNAP` 是模型快照目录，`$EXT` 是 CUDA 扩展，`$TASKS` 是准备好的日常 ShareGPT JSONL。vLLM 基线使用镜像内单进程引擎并设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0`。算子数值测试按 E2M1 编码独立解包，覆盖普通输入、零激活和零权重块。[部署参数](../../README.md#在本机运行) · [数值测试](../../tests/test_nvfp4.py)

~~~bash
bench=(benchmarks/engine/bench_public.py --tasks "$TASKS" --num-prompts 8
       --sweeps 8 8 --max-output 1024 --mtp 4 --max-seqs 8 --kv-cache-gib 12)
VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1 python3 "${bench[@]}" --model "$SNAP" --engine vllm --output /work/vllm.json
python3 "${bench[@]}" --model "$SNAP" --engine native --extension "$EXT" --output /work/native.json
for mode in w4a16 w4a4; do
  python3 "${bench[@]}" --model "$SNAP" --engine native --extension "$EXT" --mlp-nvfp4 "$mode" --output "/work/$mode.json"
done
python3 benchmarks/kernels/bench_nvfp4_mlp.py --model "$SNAP" --output /work/operators.json

archive=docs/research/results/qwen35-sharegpt-c8-mlp-nvfp4-gb10.tar.gz
tar -xzf "$archive" -C /work quality-workload.json
quality=(benchmarks/engine/bench_projection_quality.py --model "$SNAP" --extension "$EXT"
         --workload /work/quality-workload.json --reference /work/teacher.pt)
python3 "${quality[@]}" --fp8 off --output /work/quality-bf16.json
for mode in w4a16 w4a4; do
  python3 "${quality[@]}" --mlp-nvfp4 "$mode" --output "/work/quality-$mode.json"
done
~~~

vLLM 的量化对照使用同一份官方 BF16 源模型。下例在新的可写工作目录中校准并导出，两种配置的权重分片通过硬链接共享。也可从本轮归档提取 `calibration.json` 直接用于导出和自研复跑。

~~~bash
python3 benchmarks/engine/calibrate_mlp_nvfp4.py --model "$SNAP" --tasks "$TASKS" \
  --extension "$EXT" --output /work/calibration.json
python3 benchmarks/engine/export_vllm_mlp_nvfp4.py --model "$SNAP" \
  --calibration /work/calibration.json --output /work/checkpoints
revision=$(basename "$SNAP")
for mode in w4a16 w4a4; do
  VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1 python3 "${bench[@]}" \
    --engine vllm --model "/work/checkpoints/$mode/$revision" --output "/work/vllm-$mode.json"
done
python3 "${bench[@]}" --model "$SNAP" --engine native --extension "$EXT" --mlp-nvfp4 w4a4 \
  --mlp-input-scales /work/calibration.json --output /work/native-w4a4-calibrated.json
~~~
