# TensorFold 在 GB10 上回放 Qwen3.5-9B 的 8 条 ShareGPT 请求

2026-12-02。在同一颗 NVIDIA GB10 上，用冻结题单的前 8 条首轮请求比较 TensorFold 和 gb10infer。两边接收完全相同的输入 token ID，长度依次为 28、41、22、27、379、92、403、44。预热后通过本机 `/v1/completions` 发起贪心生成，关闭思考和跨请求前缀缓存。本轮 HTTP 的 t/s 是整批实际输出 token 数除以客户端墙钟时间，包含 prefill、调度、解码和返回结果。机器上原有的模型服务保持驻留，GPU 时钟由系统调节。[题单](../../benchmarks/engine/workloads/sharegpt_1000.json) · [回放客户端](../../benchmarks/engine/bench_tensorfold.py)

## 吞吐

固定长度档每题输出 256 个 token，每轮共 2,048 个，实际执行顺序为 8 并发、单并发、8 并发。自然结束档使用相同 8 题，遇 EOS 或达到每题 1,024 个新 token 时停止，8 题同时入队，连续测两轮。单并发依次跑完 8 题。两轮结果按总 token 数和总墙钟合并。

| 引擎与草稿路径 | 单并发，256 token | 8 并发，256 token | 8 并发，自然结束 |
| --- | ---: | ---: | ---: |
| TensorFold，关闭草稿 | 46.38 | 289.78 | 233.92 |
| TensorFold，MTP 默认深度 3 + 复制草稿 | 83.07 | 361.51 | **347.32** |
| TensorFold，MTP 深度 4 + 复制草稿 | 80.77 | 335.89 | 335.32 |
| TensorFold，DFlash v1 链式验证 + 复制草稿 | 111.92 | 356.70 | 274.96 |
| TensorFold，DFlash v1 开启树验证 + 复制草稿 | **132.66** | **393.35** | 320.86 |
| gb10infer，W4A16 固定四步 MTP（本轮 HTTP） | 61.28 | 329.88 | 307.77 |
| gb10infer，W4A16 固定四步 MTP（此前离线回放） | 61.43 | 338.65 | 308.38 |

按同一 HTTP 口径，固定长度时树式 DFlash 的单并发吞吐为自研的 **2.16 倍（+116.47%）**，8 并发高 **19.24%**。自然结束时，默认 MTP 的 8 并发吞吐最高，比自研高 **12.85%**。此档 TensorFold 每轮输出 5,907 token，自研 HTTP 两轮输出 6,533 和 6,308 token。

相对此前的自研离线基线，固定 256 token 时，DFlash 树式配置单并发吞吐为 2.16 倍，8 并发高 16.15%。自然结束时，TensorFold 默认 MTP 两轮为 348.92、345.72 t/s，合计比自研离线基线高 12.63%。TensorFold 和自研离线每轮的实际输出量分别为 5,907 和 6,440 个 token。这个对照使用同一批输入，固定长度档同时控制了输出总量。[自研离线计时与输出](results/qwen35-sharegpt-w4a16-mtp-gb10.tar.gz)

树式 DFlash 的自然结束结果波动较大。两轮生成的 token 完全一致，速度分别为 **352.93、294.13 t/s**。8 条请求各自记录的投机轮数加总从 1,872 增至 2,855，接受的草稿 token 从 4,038 降至 3,052。[逐轮墙钟及草稿计数](results/qwen35-sharegpt-tensorfold-gb10.tar.gz)

TensorFold 测量所在的 22:19–22:34 窗口内，常驻 vLLM 的服务日志没有吞吐活动记录。首次测自研 HTTP 时日志显示另有请求在运行，8 并发定长两轮分别为 328.65 和 110.98 t/s。表中的自研 HTTP 值来自随后完整重测的五个批次，每批开始、结束和结束两秒后三次读取常驻服务的 Prometheus 指标，均满足运行与等待请求为零，输入、输出及完成请求累计数相同。两边的启动、权重转换和预热均在计时窗口外。原始包中 `native-http.json` 记录首次回放，`native-http-control.json` 记录表中使用的批次及计数器快照。[原始计时与后台计数](results/qwen35-sharegpt-tensorfold-gb10.tar.gz)

### 单并发逐题

每条请求固定输出 256 个 token。表中 t/s 使用该请求的 HTTP 往返耗时，上一张表的单并发总吞吐使用全部 8 题的总墙钟。

| ShareGPT 题目 | 输入 token | 自研四步 | TensorFold 默认 MTP | TensorFold DFlash 树 |
| --- | ---: | ---: | ---: | ---: |
| 建筑总包与分包的关系 | 28 | 60.97 | 82.38 | 130.76 |
| 编写区间素数函数 | 41 | 80.34 | 94.59 | 266.15 |
| “alienation” 属于哪个列表 | 22 | 63.10 | 84.27 | 124.38 |
| 用 Python 演示彩票假说 | 27 | 67.79 | 86.63 | 137.55 |
| 医学病例题 | 379 | 57.40 | 88.14 | 129.16 |
| 印度法语境下的共同所有权 | 92 | 64.17 | 85.09 | 134.66 |
| 管理学材料摘要 | 403 | 51.95 | 70.23 | 107.25 |
| 校园冰淇淋店选择 | 44 | 54.43 | 81.11 | 115.90 |

## 配置与输出校验

两套引擎均从官方 `Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a` 出发，上下文容量为 262,144。TensorFold 的 `q9-q4` 使用按 64 个权重分组的 4-bit affine 量化，覆盖线性投影、embedding 和输出头，KV 为 FP8。gb10infer 使用 W4A16 主干 MLP 和四步 W4A16 MTP，目标输出头和 KV 为 BF16。跨引擎的速度差同时包含量化范围、执行内核和调度策略的影响。[权重转换配方](https://github.com/jayleaton/qwen35-9b-tensorfold/blob/ae741d6bd2593dd4a03869f81391da3201d73471/docs/CONVERT.md) · [自研 W4A16 配置](gb10-nvfp4-mlp.md#四步-mtp-草稿的-w4a16-优化)

TensorFold 的五档都运行同一个 1.2.9 CUDA 可执行文件。MTP 使用原 checkpoint 的草稿层，默认神经草稿深度上限为 3，四步档显式设置 `TF_MTP_DRAFTS=4`。DFlash 使用六层、块长 16 的外置 v1 草稿模型，分别启用和关闭树验证。所有投机配置均允许复用已有文本作为草稿。关闭草稿用同一份 `q9-q4` 权重、同一 MTP 服务的请求级 `draft=false`。客户端逐条检查返回的采样模式、prompt 长度、输出长度、停止原因、缓存命中数以及服务器给出的 token ID 哈希，所有计时请求的缓存命中均为零。[DFlash 配方和补丁](https://github.com/thefullctx/qwen35-9b-tensorfold-dflash-dgx-spark/tree/65a4a06a69e6407676cf2ee3af1c86b4f29fb066) · [DFlash 草稿模型](https://huggingface.co/z-lab/Qwen3.5-9B-DFlash)

在三个负载档和各自的每轮回放中，TensorFold 的四种投机配置都与关闭草稿的量化目标 **8/8 条逐 token 一致**。自然结束时每轮均生成 5,907 个 token，6 条到 EOS，2 条到达长度上限。与此前自研量化模型的离线逐 token 记录相比，三个档位均有 0/8 条整段完全相同。自研 HTTP 服务返回正文与 token 数，按正文哈希核对两轮，定长 8 并发有 3/8 条完全相同，自然结束有 0/8 条完全相同。本次检验草稿与其目标的一致性，答题正确率需用有标准答案的任务衡量。[逐请求原始数据](results/qwen35-sharegpt-tensorfold-gb10.tar.gz)

## 复现

CUDA 配方仓库固定在 `65a4a06a69e6407676cf2ee3af1c86b4f29fb066`。使用 Zig 0.17.0 与 CUDA 13.0.88，CUDA 后端是 TensorFold `038e4a278` 加 `0001–0033` 补丁，补丁后 Git tree 为 `3fed7b4bd8082d3a62ef597c9a9323a45801ecab`。用配方的 Metal 转换脚本（tree `8676a04d431b1e3f2bf732b15378df3f3ff7eec1`）在 CPU 上导出 4-bit 目标，再用 `scripts/mtp-head.sh` 导出 MTP 权重。本机可复用的构建位于 `$HOME/experiments/tensorfold-sharegpt-20261202/repo`。测试为纯文本请求，构建参数为 `XGRAMMAR=none`。[构建与转换步骤](https://github.com/thefullctx/qwen35-9b-tensorfold-dflash-dgx-spark/blob/65a4a06a69e6407676cf2ee3af1c86b4f29fb066/README.md#dgx-spark-quick-start-dflash-v1)

在配方的构建目录运行服务。普通 MTP 与四步 MTP 都以 `q9-q4` 作 drafter，四步档在启动前另设 `TF_MTP_DRAFTS=4`。DFlash 档把 `--drafter` 指向本地 `Qwen3.5-9B-DFlash`，链式档再设置 `TF_NO_TREES=1`。每次切换服务端设置后重启该测试服务。各档都给请求保留 8 个槽，沿用配方的 256 行一页与 36 GiB 内存预留。

~~~bash
export TENSORFOLD_MEMORY_RESERVE_GIB=36 TF_QWEN_KV_PAGES=256 TF_MTP_FIXED_HOLD=1
engine-cuda/zig-out/native/bin/tensorfold-native serve q9-q4 \
    --name q9 --host 127.0.0.1 --port 18091 --parallel 8 --context 262144 \
    --kv-cache fp8 --max-tokens 1024 --no-thinking --decode-share 0.5 \
    --prompt-cache-gib 0 --spill-gib 0 --learn-daily-gib 0 --no-update-check --drafter q9-q4
~~~

在本项目根目录取出相同 token ID，运行与服务设置对应的一档。可用的模式为 `plain`、`mtp`、`mtp4`、`dflash-tree`、`dflash-chain` 和 `native-w4a16`。自研 HTTP 对照通过 `python3 -m gb10infer serve` 运行，模型与 CUDA 扩展见项目 README，参数为 `--max-model-len 262144 --max-seqs 8 --cache-pages 21845 --chunk-size 256 --token-budget 512 --mtp-depth 4 --defer-gdn --draft-vocab-prefix 32768 --mlp-nvfp4 w4a16 --mtp-w4a16 --host 127.0.0.1 --port 18091`。

~~~bash
bench_dir=$(mktemp -d)
tar -xzf docs/research/results/qwen35-sharegpt-tensorfold-gb10.tar.gz -C "$bench_dir" input.json
python3 benchmarks/engine/bench_tensorfold.py --mode mtp \
    --inputs "$bench_dir/input.json" --output "$bench_dir/mtp.json"
~~~
