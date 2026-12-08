# 两台 GB10 上的 Qwen4 专家并行

2026-12-07，在 gb10-node0 和 gb10-node2 上实测 Qwen4-35B-A3B 的第 0、19、39 层路由专家。两台机器各保存每层 128 个专家，都接收同一批隐藏状态和全局 top-8 路由。各自在本地量化激活，执行 gate/up 和 down 两次 NVFP4 分组矩阵乘，按原路由概率加权，再用 NCCL all-reduce 对两个 FP32 部分和求和，最后舍入到 BF16。给为每条请求计算同一份注意力、GDN 和路由的双机引擎接入此方案时，每个目标层只需这一次跨机归约。按不同请求拆分注意力计算的方案还需要分发 token。[分片实现](../../src/gb10infer/nvfp4_moe.py) · [vLLM 专家并行布局与通信后端](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)

随后在相同两台上实测了 W4A16 整模的单机、双机专家并行和双副本。八并发总吞吐分别为 196.06、219.54 和 261.80 t/s。[整模单并发、八并发及输出校验](gb10-qwen4-w4a16-serving.md)

## 按相同输入比较

权重来自 ProCreations NVFP4 快照 `2cc86abf4629bb72640a0c65f4575c8dd05a0609`。输入、路由概率和专家编号来自此前冻结的 W4A16 四步 MTP 验证轮，两种执行方式回放同一份记录。C1 为 5 行，C8 为 40 行，每行选择 8 个专家。单机对照在 gb10-node0 使用当前完整 256 专家算子，双机按编号 0–127、128–255 分片。三个 C8 样本的两机分配次数依次为 151/169、150/170、166/154。第 19 层的 C1 为 28/12。[原始输入](results/qwen4-quant-gap-gb10.tar.gz) · [八路路由和单机基线](gb10-qwen4-nvfp4-verify.md)

每个形状和配置交叉计时 32 次。两机各在计时前写 128 MiB 缓冲以驱逐缓存。CUDA Graph 内的一个就绪信号先对齐两端，再用 CUDA event 计时，以每次两端的较长耗时取中位数。单机和双机均经过这一步，表内双机耗时包括结果归约及 BF16 转换。

| 目标层 | 单并发单机 → 双机，µs | 耗时降低 | 八并发单机 → 双机，µs | 耗时降低 |
|---|---:|---:|---:|---:|
| 0 | 363.6 → 278.7 | 23.4% | 1,457.5 → 874.2 | 40.0% |
| 19 | 198.9 → 190.7 | 4.1% | 903.4 → 617.7 | 31.6% |
| 39 | 284.2 → 225.5 | 20.7% | 1,096.1 → 794.9 | 27.5% |

重新启动两个实验进程并重测第 0 层，C1 为 359.7 → 274.1 µs，C8 为 1,464.9 → 893.0 µs。每个真实样本及三个构造路由都逐元素核对了 BF16 输出。构造路由包括一侧收到全部分配、另一侧收到全部分配，以及同时命中两侧边界专家。两台实测的输出均与单机一致。[每端逐次计时与数值检查](results/qwen4-ep2-gb10.json)

## 跨机同步

C1 的 FP32 部分和为 40 KiB，C8 为 320 KiB。设备就绪时，独立 all-reduce 在以上各轮的中位数为 38–48 µs、179–203 µs。两台通过一条 200 Gbit/s 的 RoCE 链路通信，NCCL 2.30.7 报告 `NET/IB` 和 `GDR 0`。NVIDIA 的 Spark 移植指南说明了这款统一内存系统的主机缓冲区 RDMA 路径。[NVIDIA DGX Spark 的 RDMA 内存语义](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/latest/porting/cuda.html#gpudirect-rdma)

另一组第 0 层实验由两端 Python 进程各自在主机屏障后提交图，CUDA event 从各自图的起点开始计时。先进入归约的一侧需要等待另一个进程。相同输入下，C1 从单机 357.4 µs 增到双机 669.3 µs，C8 从 1,393.5 µs 降到 873.4 µs。此测量包含设备等待对端入图的时间。完整服务的重复解码需要把多个层与通信排入同一张图，进一步测量实际等待、MTP 接受率、每轮有效输出和端到端 t/s。当前验证范围为三个目标层的路由专家，线上聊天入口仍使用单机。[已有整轮 Nsight 计时](gb10-qwen4-stage-times.md)

## W4A16 与 NVFP4 共用两台 GB10

在相同两台机器、相同进程中交替回放两种格式。W4A16 使用 `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` 快照 `ee8dacf40c7a45f43a4ede1843499e99cbfb09b1` 的真实权重。每个 Marlin 分片只加载本地 128 个专家，按全局到本地的编号映射，在两次矩阵乘之前滤掉远端分配。两种格式都按原概率计算本地贡献，跨机归约同样大小的 FP32 部分和，输出 BF16。每个形状、每种配置交替计时 32 次，以两端中较慢端的时间取中位数。重新启动实验进程，按相反层序复测一遍。每层每种并发各用一组固定的 W4A16 自然路由。GPU 使用自动时钟。[Marlin 分片](../../src/gb10infer/moe.py) · [基准代码](../../benchmarks/kernels/bench_qwen4_ep.py)

下表每格依次为 **W4A16 / NVFP4**，单位 µs。两端设备已就绪，计时包含本层路由专家和结果通信。

| 目标层 | 单并发，第一遍 | 单并发，复测 | 八并发，第一遍 | 八并发，复测 |
|---|---:|---:|---:|---:|
| 0 | 279.5 / 281.6 | 278.5 / 275.7 | 842.7 / 876.6 | 820.0 / 831.7 |
| 19 | 185.3 / 187.6 | 227.0 / 231.0 | 623.6 / 626.9 | 676.1 / 700.1 |
| 39 | 219.4 / 221.4 | 266.8 / 275.9 | 810.5 / 853.6 | 806.8 / 855.2 |

以双机 W4A16 耗时为分母，八并发的六组对照中，双机 NVFP4 多用 **0.5%–6.0%**。单并发第 0 层的两遍排序相反，第 19 和 39 层两遍均为 W4A16 较快。若以**单机** W4A16 为对照，双机 NVFP4 的八并发专家耗时减少 **24.7%–32.4%**。单并发第 19 层的复测为单机 W4A16 227.2 µs、双机 NVFP4 231.0 µs。[全部每轮计时、配对统计与时钟](results/qwen4-ep2-formats-gb10.json)

第 0 层另测两端主机独立提交。单并发时，单机 W4A16 为 348.0、348.4 µs，双机 W4A16 为 751.5、748.6 µs，双机 NVFP4 为 722.4、665.8 µs。八并发时双机 W4A16 为 1,186.8、1,042.1 µs，双机 NVFP4 为 1,152.2、1,035.2 µs。这个区间包含先到 GPU 等待另一个主机提交的时间。整模连续提交 40 层时的等待需要在引擎里测量。[双机主机提交计时](results/qwen4-ep2-formats-gb10.json)

在实际和构造路由上，双机 W4A16 与一台 GPU 顺序执行两个相同分片逐元素相等。与单机完整 256 专家的 Marlin 比较，六组真实路由的整体相对 L2 误差为 `1.30e-6` 至 `1.76e-4`。Marlin 会根据参与计算的 tile 数安排 split-K，改变部分和的累加顺序。NVFP4 的实测输出与其自身的完整专家算子逐元素相等。另用独立解包的真实 INT4 权重作 FP32 参考，W4A16 整层专家组和两分片的顺序求和各通过一次既有数值测试，专家排序与填充测试也通过。[数值检查](results/qwen4-ep2-formats-gb10.json) · [FP32 参考实现](../../tests/test_qwen4.py)

同版引擎的单机流式 HTTP 八题对照中，W4A16 的单并发和八并发总吞吐为 **61.51 / 203.34 t/s**，NVFP4 为 **57.41 / 190.95 t/s**。按 NVFP4 实际输出 token/轮保持不变计算，要追平单机 W4A16，整轮平均墙钟还需分别减少约 **2.66 / 4.91 ms**。NVFP4 的双机端到端吞吐和分片后的四步 MTP 草稿接受率仍待实测。[单机调度步数、接受率和吞吐](gb10-qwen4-nvfp4-verify.md#同版引擎的-w4a16-对照)

## 复现

在两台使用相同代码、GB10 镜像和可互通 NCCL 接口的机器上执行下列命令。设置 `EP_NODE_RANK` 为 0 或 1，`EP_MASTER_ADDR` 为第一台机器的直连地址，`QWEN4_NVFP4` 为本机检查点路径。原实验以子网对应的 `NCCL_SOCKET_IFNAME` 和 `NCCL_IB_HCA` 指定一条链路，`CUDA_DEVICE_MAX_CONNECTIONS=1`。单个提取的真实层 safetensors 也可作为权重参数，实验中第二台只收到了属于它的半层权重。[基准入口](../../benchmarks/kernels/bench_qwen4_ep.py)

~~~bash
ep_fixture_dir=$(mktemp -d)
tar -xOzf docs/research/results/qwen4-quant-gap-gb10.tar.gz fixed-w4a16.pt > "$ep_fixture_dir/fixed.pt"
export PYTHONPATH="$PWD/src" CUDA_DEVICE_MAX_CONNECTIONS=1
torchrun --nnodes=2 --nproc-per-node=1 --node-rank="$EP_NODE_RANK" \
  --master-addr="$EP_MASTER_ADDR" --master-port=29620 benchmarks/kernels/bench_qwen4_ep.py \
  --weights "$QWEN4_NVFP4" --fixture "$ep_fixture_dir/fixed.pt" --layer 0 \
  --timing device --samples 32 --output "$ep_fixture_dir/layer0.json"
~~~

将 `--layer` 换为 19 或 39 可回放相应层，`--timing host` 测两端分别提交时的耗时。GPU 回归通过 5 项专家测试。另对 1、5、40、64 行的真实权重验证输入测了专用 CUTLASS 和镜像分组后端，16 个组合在分片求和后均与对应单机分组结果逐元素一致。[路由、空分片和既有算子回归](../../tests/test_nvfp4_moe.py)

两种格式交替计时时，在上述命令中增加 `--compare-w4a16 "$QWEN4_W4A16"`。权重参数支持完整检查点目录或当前层的 safetensors。rank 0 加载完整层用于单机基线和两个分片的顺序校验，rank 1 只需全局编号 128–255 的专家权重。结果中的 `ep2` 和 `w4a16_ep2` 分别记录 NVFP4 和 W4A16 的双机时间。
