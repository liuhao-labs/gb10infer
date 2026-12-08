# Qwen4 W4A16 在一台和两台 GB10 上的整模吞吐

2026-12-07，在 gb10-node0 和 gb10-node2 上运行自研引擎和同一份 `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` 权重，快照为 `ee8dacf40c7a45f43a4ede1843499e99cbfb09b1`。单机运行完整模型。双机专家并行（EP）让两台共同处理每条请求。双副本让每台运行完整模型，客户端把每条请求交给其中一台。默认聊天服务已切回单机 W4A16、固定四步 MTP，监听 `127.0.0.1:18240`。[服务入口](../../tools/stream_chat.py) · [数值汇总](results/qwen4-w4a16-serving-gb10.json) · [原始结果与脚本](results/qwen4-w4a16-serving-gb10.tar.gz)

## 相同总并发下的端到端结果

| 布局 | 单并发输出 t/s | 相对单机 | 八并发总输出 t/s | 相对单机 | 首 token 中位数，单 / 八并发 |
|---|---:|---:|---:|---:|---:|
| 单机 | 61.18 | 基线 | 196.06 | 基线 | 77 / 279 ms |
| 双机专家并行 | 59.10 | −3.40% | 219.54 | +11.98% | 74 / 260 ms |
| 双机双副本 | 61.45 | +0.44% | 261.80 | +33.53% | 80 / 254 ms |

固定回放 8 条 ShareGPT，输入共 1,124 token，单题 33–414 token。每题贪心生成 256 token，忽略 EOS。每轮 2,048 个输出 token，计时从客户端提交首个请求到八条 SSE 流全部完成，包含 prefill、排队、decode 和网络传输。表中 t/s 为所有计时轮的总输出除以这些轮的总墙钟，首 token 取各请求第一条含 token ID 的 SSE 帧。各布局使用 CUDA Graph、47,648 上下文、2,978 个 KV 页、每步 512 token 预算和 256-token prefill 分块。[题目清单](../../benchmarks/engine/workloads/sharegpt_1000.json) · [逐请求 token、墙钟和引擎计数](results/qwen4-w4a16-serving-gb10.tar.gz)

每种布局预热后计时。单机在 EP 前后各重新加载一次，合计 4 轮单并发、8 轮八并发。双机两种布局各测 2 轮单并发、4 轮八并发。双副本八并发时每台接 4 条请求，交替交换题目归属。单并发时两台轮流接题，同一时间只有一个请求在运行。第二个副本的 HTTP 经 SSH 转发到同一个计时客户端。八并发逐轮吞吐范围为单机 178.93–207.10、专家并行 215.52–225.55、双副本 249.94–285.69 t/s。单机两次重启各有一轮低于 181 t/s，均计入结果。[逐轮结果](results/qwen4-w4a16-serving-gb10.json)

## 专家并行在哪一段获益

40 个目标层各有 256 个路由专家，两台各保存 128 个。两端独立执行注意力、GDN、PLE、共享专家和路由。每层将路由专家的 FP32 部分和进行一次 NCCL all-reduce，转换到 BF16，再进入下一层。四步 MTP 草稿和全词表选词在 rank 0 上执行。rank 0 每个目标步发送一次调度命令，包含输入 ID、位置、槽位生命周期、已接受长度以及本轮能否捕获 CUDA Graph。两台之间使用一条 200 Gbit/s RoCE 链路。[双机调度与归约](../../src/gb10infer/expert_parallel.py) · [专家分片和单层通信实测](gb10-qwen4-expert-parallel.md)

| 每 8 题的调度指标 | 单机 C1 | 专家并行 C1 | 单机 C8 | 专家并行 C8 |
|---|---:|---:|---:|---:|
| 平均目标步数 | 869.0 | 870.0 | 124.25 | 127.0 |
| 草稿接受率 | 34.84% | 34.63% | 34.18% | 34.17% |
| 总客户端墙钟 / 总目标步数 | 38.52 ms | 39.83 ms | 84.07 ms | 73.45 ms |

八并发的草稿接受率相差 0.01 个百分点。双机 EP 每一目标步分摊的端到端时间少 10.62 ms，单并发则多 1.31 ms。这个均值含首段 prefill、四步草稿和收尾。结合固定路由的单层计时，八并发时更多专家可在两端同时工作，单并发时每层归约与等待占比更大。每一步实际节省的通信、GEMM 和主机时间仍需用整模双机时间线分解。双副本把并行放在请求之间，两个服务分别做本地批处理，每个目标层都能在本机完成。[单层实测](gb10-qwen4-expert-parallel.md) · [步数及接受率](results/qwen4-w4a16-serving-gb10.json)

预热与回放后，`nvidia-smi` 对服务进程的单次记账为单机 26,402 MiB，EP 为 rank 0 的 18,435 MiB、rank 1 的 16,633 MiB。GB10 使用统一内存，上述读数仅覆盖驱动计给该进程的用量，PLE 文件映射、系统页缓存和运行峰值需另计。

## 输出校验

- 单机的四轮单并发输出逐 token 一致，也与此前归档的单机 W4A16 输出 8/8 完全一致。双副本的两轮单并发也与单机 8/8 完全一致。
- EP 的两轮单并发内部可重复。与单机比较，8 条回答在 256 token 内都出现分歧，首次分歧前共同前缀分别长 7、34、1、96、3、33、18、31 token。两种配置使用同一检查点。三层微基准已经观察到 Marlin 改变分片和累加次序时有微小数值差；整模实验没有逐次归因到某一层。[Marlin 分片数值对照](gb10-qwen4-expert-parallel.md#w4a16-与-nvfp4-共用两台-gb10)
- 沿单机生成的每条回答，在位置 0、16、…、240 截取精确相同的前缀，分别重新 prefill，再预测一个 token。单机和 EP 的 argmax 在 **124/128** 个位置相同。与原单机增量解码比较，单机重新 prefill 为 122/128，EP 为 123/128。八道独立的 Spec-Bench 数学题允许自然终止，两种配置的最终数值均为 **8/8**。这组题只检验这八个答案，更大样本的质量差异仍待评估。[逐位置与逐题记录](results/qwen4-w4a16-serving-gb10.tar.gz)
- 一条 4,111-token 真实输入在单机与 EP 均经历 16 个未完成 prefill 的分块，最后返回完全一致的 16 个 token。中断另一条流后，两种配置都确认取消，复用槽位的结果各自匹配同配置基准。第二台 GB10 运行了 15 项检查，覆盖真实 INT4 权重及新加的槽位、提交长度和图捕获同步测试。另有 6 项聊天客户端测试通过。[缓存命令回归](../../tests/test_expert_parallel.py) · [原始校验记录](results/qwen4-w4a16-serving-gb10.tar.gz)

## 复现

单机运行 `./tools/stream_chat.py` 可连接默认服务。双机 EP 在两台机器的同版 GB10 镜像中从项目根目录执行以下命令。两台各有一份完整的 W4A16 快照。设 `EP_NODE_RANK` 为 0 或 1，`EP_MASTER_ADDR` 为 rank 0 的直连地址，`EP_IFACE` 和 `EP_HCA` 为本机直连网口、RDMA 端口，`QWEN4_W4A16` 为容器内快照路径。镜像须可访问主机网络和 RDMA 设备。两端使用同一个 master 端口。

~~~bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
export NCCL_SOCKET_IFNAME="=$EP_IFACE" NCCL_IB_HCA="=$EP_HCA"
torchrun --nnodes=2 --nproc-per-node=1 --node-rank="$EP_NODE_RANK" \
  --master-addr="$EP_MASTER_ADDR" --master-port=29647 -m gb10infer serve \
  --expert-parallel --model "$QWEN4_W4A16" --host 127.0.0.1 --port 18247 \
  --mtp-depth 4 --mtp-w4a16 --max-model-len 47648 --cache-pages 2978 \
  --max-seqs 8 --token-budget 512 --chunk-size 256
~~~

双副本在每台各启动一个普通服务，各自执行 `python3 -m gb10infer serve` 并使用相同的模型与调度参数。第一次测量时两机各自设定的连接接口为 `enp1s0f1np1 / rocep1s0f1:1` 和 `enp1s0f0np0 / rocep1s0f0:1`。实验镜像和包版本见记录。[环境与配置](results/qwen4-w4a16-serving-gb10.json)

以下命令在仓库根目录执行。第一组用 CPU 从逐请求记录复算上表。第二组回放已启动的单机服务。测专家并行时将 URL 改成 rank 0 的 HTTP 端口。测双副本时另加 `--replica-url` 指定第二台服务的可达地址。每条命令轮流将并发设为 1 和 8。

~~~bash
replay_dir=$(mktemp -d)
tar -xzf docs/research/results/qwen4-w4a16-serving-gb10.tar.gz -C "$replay_dir"
python3 "$replay_dir/summarize.py" > "$replay_dir/recomputed.json"
cmp "$replay_dir/recomputed.json" docs/research/results/qwen4-w4a16-serving-gb10.json

for c in 1 8; do
  python3 "$replay_dir/replay_http.py" --url http://127.0.0.1:18240 \
    --concurrency "$c" --waves 4 --output "$replay_dir/new-c$c.json"
done
~~~
