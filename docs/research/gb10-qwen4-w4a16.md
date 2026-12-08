# GB10 上的 Qwen4-35B-A3B W4A16

Qwen4-35B-A3B 有 35B 主干参数，每个 token 激活约 3B。模型还有约 20B 的 n-gram 嵌入参数和 2B 的 MTP 参数。本机使用 `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` 的 `ee8dacf40c7a45f43a4ede1843499e99cbfb09b1` 快照。该社区发布从官方 BF16 权重按组量化主干和 MTP 的全部路由专家，每组 32 个权重用一个 BF16 scale，激活使用 BF16。FP8 E4M3 的 n-gram 表和一个全局 scale 来自 Qwen 官方 FP8 发布，其余学习权重使用 BF16，部分 GDN 系数和词表索引使用各自原始类型。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [量化卡与转换方法](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE/tree/ee8dacf40c7a45f43a4ede1843499e99cbfb09b1)

## 模型执行

- 主干有 30 个 Gated DeltaNet 层和 10 个稀疏注意力层。注意力和 MoE 各自从四路残差中按学习到的权重混合输入，再把输出注入各路。MTP 的条件输入是目标主干最后混合前的完整 8,192 维状态，草稿与目标各有自己的最终混合层，两者共享词嵌入和输出头。[自研前向](../../src/gb10infer/qwen4.py) · [Transformers 前向](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) · [vLLM MTP](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/mtp.py)
- 第 2 层使用相邻 token 的二元、三元组合，在 16 个独立哈希空间查表。自研从映射的 safetensors 读取命中的 128 字节行，送入 GPU 后使用 checkpoint 的 scale 还原。膨胀卷积读当前及此前第 3、6、9 个位置，按请求的绝对位置覆盖被拒绝的草稿，槽位复用时重置有效前缀。[PLE 和投机状态](../../src/gb10infer/qwen4.py)
- QSA 以 4 个 token 为一组，按查询对组键评分，选最多 512 个完整历史组，并附加当前未满组的因果尾部。若请求的整个输入和输出预算不超过 2,048，所有因果历史都在预算内，直接走分页注意力。更长请求从第一块 prefill 开始保存索引键。[稀疏注意力与四路残差](../../src/gb10infer/qwen4_ops.py)
- 每层有 256 个路由专家，每 token 选 8 个并计算一个共享专家。加载器将输出维靠前的 compressed-tensors INT4 打包字重排成 Marlin 所需布局，全程保留压缩权重。GPU 测试用第 0 层的真实 checkpoint 独立解包并逐专家执行 FP32 矩阵乘，再核对 Marlin 结果。[专家实现](../../src/gb10infer/moe.py) · [模型测试](../../tests/test_qwen4.py)
- Qwen4 的官方聊天编码器直接返回 token ID。用户输入内形似控制符的文字按普通文本编码，流式回复在 UTF-8 字符完整时发送。日常 ShareGPT 复用相同的八条原文并重新分词。[官方分词实现](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/tokenization_qwen4.py) · [分词器适配](../../src/gb10infer/tokenization.py)

## GB10 实测

下表记录初版。后续版本 `033c180` 优化了 PLE 文件预取与 QSA 数据布局，当前常驻服务的 C1/C8 为 56.97 / 179.73 t/s。[后续配对实验与部署数据](gb10-qwen4-ple-qsa.md)

实现 `b5ac44f`，单颗 GB10，固定 4 步 MTP。冻结的 8 条 ShareGPT 共 1,124 个 Qwen4 输入 token，单条 33–414。每题贪心输出 256 token，忽略 EOS，每档预热后跑两轮。初次自研回放与对照镜像导入时间重叠，表中使用镜像完全导入且 vLLM 已退出后的独立自研复测。t/s 是总输出 token 除以 HTTP 客户端墙钟，计入 prefill、调度、生成和响应。另以 vLLM 关闭 MTP 作普通解码基线。三个配置使用相同权重及原始 token ID，8 槽、8,192 上下文、512-token 调度预算、256-token prefill 块。

| 引擎 | 单并发输出 t/s | 八并发总输出 t/s | 单并发进程显存峰值 | 八并发进程显存峰值 |
| --- | ---: | ---: | ---: | ---: |
| gb10infer，四步 MTP | 44.04 | 103.59 | 25.70 GiB | 25.70 GiB |
| vLLM，四步 MTP | 40.33 | 166.59 | 29.84 GiB | 29.84 GiB |
| vLLM，普通解码 | 34.29 | 168.04 | 29.03 GiB | 29.03 GiB |

自研相对 vLLM 的输出吞吐在 C1/C8 分别变化 +9.19% 和 -37.82%。自研使用 32,768 词的草稿前缀及验证器选出的尾部候选，目标头全词表验证。自研 C1 两轮分别为 38.77、50.96 t/s，C8 为 97.51、110.49 t/s。vLLM 使用原生 MTP，实际计数为每次草稿 4 个 token。vLLM 两轮 C8 的运行请求峰值均为 8，抢占计数为 0。自研采用约 1.00 GiB 的 BF16 KV 池，另为索引键分配 0.12 GiB。vLLM 使用 5 GiB 混合缓存预算。常驻服务的请求计数在各个计时窗口内保持一致。

34 个权重分片共 42.58 GiB。自研加载与重排用时 73.6 秒，捕获 CUDA Graph 前 PyTorch 已分配 24.58 GiB。表中的进程数值来自按容器 PID 筛选的 nvidia-smi 采样。完整 n-gram 表在文件上映射 19.07 GiB，Linux smaps 的 PLE 文件页面 RSS 从模型载入时的 0.0 MiB 到短题和长题结束后的 2298.5 MiB。GPU 进程内存与文件映射 RSS 分别计量。10 个 token 跨 99 个 PLE 分片，按标量哈希、直接寻址读文件的参考值逐一核对了 20,480 个输出元素。

相同输入前缀上，自研目标和 vLLM 的 top-1 重合 983/1,124（87.46%）。自研开关 MTP 的前 32 个 token 有 4/8 条完全相同。vLLM 的四步与普通解码两次目标回放互相匹配 1,003/1,124。8 道带标准答案的数学题，按最后数值计分为 8/8。此处使用同一组量化权重，量化相对全 BF16 模型的质量差异仍待评估。

另外 3 条输入用独立的 PyTorch 稠密因果注意力、逐 token DeltaNet 递归、四路残差及 PLE 卷积重算，复用已单测的 INT4 专家算子和查表。自研目标 top-1 匹配 165/180 个位置，最小行 logits 余弦相似度为 0.67612。对 vLLM 普通解码另取前五候选，在可核对的 1,116 个位置中，自研首选进入 vLLM 前五的有 1,087 个。在 103-token 样本上逐层强制两套公式使用同一输入，40 层注意力或 GDN 核心的最大相对 L2 差为 0.0040，MoE 块为 0.0023。让两条前向各自延续计算，第 40 层残差的相对 L2 差达到 0.228。

另测一条完整的 4,111-token ShareGPT 长请求，跨过 QSA 的 2,048-token 预算。分块 prefill 后首 token 为 8.304 秒，含 prefill 的输出为 6.31 t/s，共生成 64 个 token。此档仅测一条长题。

三种原生模型的回归运行共 43 项通过。另经默认流式客户端确认 `/v1/models` 返回本次固定的量化版本，重复连接复用端口 18240 的用户服务。[逐项汇总](results/qwen4-35b-a3b-w4a16-gb10.json) · [逐请求数据、采样和复算脚本](results/qwen4-35b-a3b-w4a16-gb10.tar.gz)

## 本机运行

模型快照目录为 `~/models/qwen4-35b-a3b-w4a16-fp8ple/ee8dacf40c7a45f43a4ede1843499e99cbfb09b1`。在使用相同代理的机器上可用 Hugging Face CLI 下载固定版本。

~~~bash
rev=ee8dacf40c7a45f43a4ede1843499e99cbfb09b1
HTTPS_PROXY=http://127.0.0.1:17890 hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE \
  --revision "$rev" --local-dir "$HOME/models/qwen4-35b-a3b-w4a16-fp8ple/$rev"
~~~

~~~bash
./tools/stream_chat.py "用几句话解释什么是分块 prefill。"
./tools/stream_chat.py --engine qwen4 --stop
~~~

流式服务预留 2,978 个 16-token KV 页，最多 8 个活动请求。单请求的输入加输出预算最高为 47,648 token。`--max-tokens` 控制一次回复的预算。重新打开客户端会复用用户服务。模型的官方架构上限是 1,048,576，实际可用上下文取决于页池和运行参数。[启动入口](../../tools/stream_chat.py)
