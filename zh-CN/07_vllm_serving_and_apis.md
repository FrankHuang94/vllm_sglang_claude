# vLLM 服务基础设施：API、前端、路由与生产部署

> **说明：** 本文是英文版 `07_vllm_serving_and_apis.md` 的参考译文，内容以英文版为准。
>
> **范围：** 本文覆盖客户端与引擎核心之间的一切：处理 HTTP 的进程、它提供的 API、请求如何变成 token 以及 token 如何变成响应、该测量什么、如何在副本之间路由，以及如何部署和保护服务器。
>
> **核对版本：** vLLM 0.36.0 源码与文档。最后修订于 2026-12-29。

---

## 1. 服务器的构成

`vllm serve <model>` 会启动若干进程：

```
客户端 ──HTTP/gRPC──► API 服务器进程                      FastAPI + asyncio
                        模板、分词、媒体处理、
                        反分词、流式输出、指标
                             │  ZeroMQ
                        引擎核心进程                       调度器、KV 缓存
                             │  共享内存
                        worker 进程                        每 GPU 一个
```

API 服务器从不接触 GPU，引擎核心从不接触 HTTP。这种分离是与第一代 vLLM 在架构上的主要区别：当时 `AsyncLLMEngine` 在一个 Python 进程中运行一切，一次很长的分词就可能推迟所有用户的下一个 token。这个名字作为别名保留下来，今天它背后的类是 `vllm/v1/engine/async_llm.py` 中的 `AsyncLLM`，一个通过套接字与引擎核心通信的客户端。

默认每个数据并行 rank 对应一个 API 服务器。当前端的 CPU 工作成为瓶颈时，例如每秒数千个请求或图像流量很大，可用 `--api-server-count` 增加数量。同一仓库中还在开发用 **Rust** 编写的替代前端，针对聊天渲染、分词和解析等最热的路径，部分模型已经依赖其中的一些组件。

### 1.1 需要多大的前端？

在一个现代 CPU 核上，每个请求的粗略预算：

| 工作 | 成本 |
|---|---|
| 解析、校验、渲染模板 | 0.3–1 ms |
| 对 10,000 个 token 分词 | 5–10 ms |
| 预处理一张 100 万像素的图像 | 10–40 ms |
| 反分词并发送一个流式事件 | 20–50 µs |

每秒 50 个请求、每个 10,000 token 提示词、流式输出 300 个 token 时，分词约占 0.4 个核，流式输出 `50 · 300 · 35 µs ≈ 0.5` 个核，一个进程就能应付。每秒 500 个请求时约需十个。如果每个请求再加一张图像，每秒 500 个请求时仅预处理就需要五到二十个核。`--stream-interval` 让每个事件发送多个 token，可直接降低流式成本。

前端饱和很容易被忽视，因为 GPU 看起来健康，只是利用率不高。请把 API 服务器进程的 CPU 占用与每进程 100% 一个核相比较。

---

## 2. API

### 2.1 概览

| API | 端点 | 说明 |
|---|---|---|
| OpenAI Chat、Completions | `/v1/chat/completions`、`/v1/completions` | 常用接口 |
| OpenAI Responses | `/v1/responses` | 有状态对话、内置工具、推理条目 |
| Anthropic Messages | `/v1/messages`、`/v1/messages/count_tokens` | 让为 Claude 编写的智能体使用 vLLM 服务器 |
| 嵌入、打分 | `/v1/embeddings`、`/v2/embed`、`/score`、`/rerank`、`/classify`、`/pooling` | 用于池化模型（第 14 篇） |
| 语音 | `/v1/audio/transcriptions`、`/v1/audio/translations`、`/v1/realtime` | 用于语音模型 |
| token 进、token 出 | `/inference/v1/generate` | 跳过模板和分词；用于路由器和 RL |
| gRPC | 单独的服务器 | 服务之间开销更低 |
| 运维 | `/health`、`/health_generate`、`/metrics`、`/version`、`/load`、`/v1/models` | §9、§10 |

具体有哪些与模型相关的端点，取决于模型的任务类型。

### 2.2 兼容不等于相同

为 OpenAI 编写的客户端只需更改 base URL 即可工作。需要记住的差异有：

- 额外参数直接放在请求体中，使用 OpenAI 客户端时放在 `extra_body` 中：`top_k`、`min_p`、`repetition_penalty`、`cache_salt`、`priority`、`structured_outputs` 等。
- 默认采样值来自模型的 `generation_config.json`，除非服务器以 `--generation-config vllm` 启动。因此同一请求在两个模型上的行为可能不同。
- Anthropic 端点拒绝 `max_tokens = 0`（Anthropic 的服务用它来预热提示词缓存）。请改用 `max_tokens = 1`。
- 推理文本在 `reasoning` 字段中返回。它过去叫 `reasoning_content`，读取旧名称的客户端会得到空值，而且没有报错。

### 2.3 认证

`--api-key` 为 `/v1` 端点启用一个共享的 bearer token。它是便利功能，而不是安全体系：只有一个密钥，没有用户和配额，而且若干运维端点不受其保护。任何可从外部访问的服务器前面都应放置网关（§12）。

---

## 3. 请求的一生

1. **HTTP。** FastAPI 解析并校验 JSON。如果超过队列上限，服务器在此返回 503（第 04 篇 §16）。
2. **渲染。** 聊天模板把消息、工具和选项变成一个字符串，或直接变成 token。
3. **媒体。** 图像、音频和视频在线程池中下载、解码和预处理，结果按内容哈希缓存。
4. **分词。** 快速分词器会释放解释器锁，因此可以并行处理多个请求。
5. **提交。** `AsyncLLM` 客户端选择一个数据并行 rank，通过 ZeroMQ 发送请求。`n > 1` 时发送 `n` 个请求。
6. **生成。** 引擎核心调度它，并在每步之后成批发回新的 token ID。
7. **处理输出。** **输出处理器**增量反分词，检查停止字符串，组装对数概率，更新指标，并把文本放入该请求自己的队列。
8. **流式输出。** 异步生成器读取队列，运行推理解析器和工具解析器，发出服务器推送事件（SSE）。

第 7 步有两个细节在大规模时很重要。引擎核心每步发送一条包含**所有**请求输出的消息，而不是每个请求一条。输出处理器把大批分片处理，让事件循环有机会在其间运行，否则含 1,000 个请求的步会让新连接阻塞许多毫秒。

如果客户端很慢，其队列不会无限增长：尚未发送的 token 会合并成一个更大的片段。

---

## 4. 聊天模板

模型是用一种精确的格式在对话上训练的。模板是分词器配置中的一段 Jinja 程序，用来重现这种格式。模板错误不会报错，模型只是变差。

- 使用模型自带的模板。没有理由就不要用 `--chat-template` 覆盖。
- 推理模型通过 `chat_template_kwargs` 接受开关，例如 `{"enable_thinking": false}`，名称因模型而异。
- 模板决定后续轮次是否保留之前的**推理内容**。如果去掉，第 `k+1` 轮的提示词就不是第 `k` 轮生成 token 的延续，前缀缓存只能匹配到该处为止。
- 有些模板插入当前日期，一天变一次并无大碍。在系统提示词中插入具体时刻的模板或客户端则会摧毁全部前缀缓存。

### 4.1 编写易于缓存的提示词

智能体的每个提示词有 90% 以上重复上一个，前缀缓存决定成本（第 03 篇 §21）。规则很简单：**稳定的在前，变化的在后，绝不修改过去。**

1. 系统指令，对所有用户相同，放在最开头。
2. 工具定义，始终按相同顺序序列化。
3. 多个请求共享的长文档。
4. 对话，只追加。
5. 一切易变内容，如时间、当前文件或状态行，放在**最后**一条消息中。

常见的违规有：每次请求都总结旧轮次，这会改写提示词中部；逐个删除旧的工具结果，效果相同；从键顺序会变的字典生成 JSON。如果必须缩短历史，请少做几次、每次大幅缩短，这样只付出一次缓存未命中，而不是每轮一次。

可以在响应中直接验证。启用 `--enable-prompt-tokens-details` 后，usage 块会报告有多少提示词 token 来自缓存。

包括 DeepSeek-V4 和 gpt-oss 在内的一些新模型不带 Jinja 模板，而使用自定义编码器。vLLM 包含对应的渲染器并会自动选择。

---

## 5. 工具调用与推理

模型以自己的文本格式发出工具调用，由**解析器**转换为 API 承诺的结构化形式。

```
vllm serve Qwen/Qwen4-35B-A3B \
    --enable-auto-tool-choice --tool-call-parser <name> --reasoning-parser qwen4
```

- `tool_choice: "auto"` 由模型决定。解析器从自由文本中提取调用，可能出现格式错误的调用。
- `"required"` 或指定函数名会用语法**约束**生成，因此 JSON 在构造上就是合法的。
- **推理解析器**把思考部分与回答分开。它不仅关系到输出字段是否正确，也关系到结构化输出：语法必须在推理结束后才开始生效。
- **思考预算**可以限制推理长度，达到时采样器会强制输出思考结束 token。

流式解析器是处理部分文本的状态机，常有不易察觉的 bug。如果工具调用只在流式时出错，请先与非流式请求对比。每个新模型版本都应使用真实的工具 schema 测试，因为同一系列的不同版本之间格式也会变化。

---

## 6. 结构化输出

```json
{"structured_outputs": {"json": { "type": "object", "properties": { … } }}}
```

或使用 OpenAI 的形式，即带 JSON schema 的 `response_format`。其他选择有 `regex`、`choice`、`grammar`（EBNF），以及只约束响应中标记部分的 `structural_tag`。

后端在服务器启动时选定（`--structured-outputs-config`）。默认的 `auto` 使用 XGrammar，遇到其不支持的特性时转用 llguidance。不能再逐请求选择后端。无效或不受支持的 schema 在生成开始之前就以状态码 400 拒绝。

语法保证的是**形式**而不是意义。请在提示词中也描述所需字段，因为被迫使用意料之外格式的模型给出的内容会更差。`max_tokens` 也要足够大：被截断的 JSON 即使有语法约束也是无效的。第 08 篇解释这些语法如何工作。

---

## 7. 采样参数

| 参数 | 说明 |
|---|---|
| `temperature`、`top_p`、`top_k`、`min_p` | 默认值来自模型的生成配置 |
| `max_tokens`、`min_tokens` | 达到 `min_tokens` 之前抑制序列结束 |
| `stop`、`stop_token_ids`、`ignore_eos` | 字符串在前端检查，ID 在引擎中检查 |
| `presence_penalty`、`frequency_penalty`、`repetition_penalty` | 最后一项是乘法式的，不属于 OpenAI API |
| `n` | 变成 `n` 个请求，通过前缀缓存共享提示词 |
| `seed` | 抽样可复现；不同批之间的数值噪声仍可能改变结果 |
| `logprobs`、`prompt_logprobs` | 默认取自**原始** logits，即在温度和惩罚之前（`--logprobs-mode`） |
| `priority` | 仅在 `--scheduling-policy priority` 时有效；数值低的先运行 |
| `cache_salt` | 在租户之间隔离前缀缓存 |

与旧版本相比已移除：`best_of`；作为采样参数的束搜索，现在是单独的函数；以及逐请求的自定义 logits 处理器。自定义处理器现在在服务器启动时注册，并作用于整个批。

**关于可复现性。** 用户常期望同样的 `seed` 和 `temperature: 0` 每次都给出相同文本。vLLM 保证随机抽样可复现，但 logits 本身会随批中有哪些请求而略有变化，因为内核对不同形状以不同顺序相加。当两个 token 的可能性几乎相等时，这就足以改变胜者以及其后的一切。调试时请一次只运行一个请求。需要精确重复的应用，可使用 vLLM 文档中的批不变模式，并接受它更慢。

---

## 8. 离线推理

`LLM` 类运行同样的引擎，但不启动服务器：

```python
from vllm import LLM, SamplingParams
llm = LLM("Qwen/Qwen3-8B")
outputs = llm.generate(prompts, SamplingParams(max_tokens=256))
```

请在一次调用中传入**全部**提示词，引擎会对它们做连续批处理。每次调用只传一个提示词的循环以批大小 1 运行，可能慢五十倍。默认值针对吞吐调优，token 预算比服务器更大。

`vllm run-batch` 处理 OpenAI 批格式的文件。对一台机器放不下的数据集，Ray Data 等工具可运行许多引擎，并处理重试和检查点。

---

## 9. 指标

`/metrics` 提供 Prometheus 指标，最有用的有：

| 类别 | 指标 |
|---|---|
| 延迟 | `vllm:time_to_first_token_seconds`、`vllm:inter_token_latency_seconds`、`vllm:e2e_request_latency_seconds` |
| 阶段 | `vllm:request_queue_time_seconds`、`vllm:request_prefill_time_seconds`、`vllm:request_decode_time_seconds` |
| 负载 | `vllm:num_requests_running`、`vllm:num_requests_waiting`、`vllm:num_requests_waiting_by_reason` |
| 内存 | `vllm:kv_cache_usage_perc`、`vllm:num_preemptions` |
| 缓存 | `vllm:prefix_cache_queries`、`vllm:prefix_cache_hits`、`vllm:external_prefix_cache_*`、`vllm:mm_cache_*` |
| 数量 | `vllm:prompt_tokens`、`vllm:generation_tokens`、`vllm:prompt_tokens_by_source` |
| 投机 | `vllm:spec_decode_num_accepted_tokens` 及相关计数器 |
| 过载 | `vllm:admission_rejections` |

计数器在 Prometheus 中带有后缀 `_total`。为旧版本制作的仪表盘需要修改：`vllm:gpu_cache_usage_perc` 现为 `vllm:kv_cache_usage_perc`，`vllm:time_per_output_token_seconds` 已由 `vllm:inter_token_latency_seconds` 取代，换出请求的指标已不存在。

**最小仪表盘**有五个面板：TTFT 的 P50 和 P99、token 间延迟的 P50 和 P99、运行与等待的请求数、KV 使用率与抢占次数，以及分为提示词和生成两部分的 token 吞吐。仓库中有 Grafana 仪表盘示例。

对单个请求，`--otlp-traces-endpoint` 可导出 OpenTelemetry span。

---

## 10. 健康检查、启动与关闭

| 端点 | 回答的问题 | 用作 |
|---|---|---|
| `/health` | 进程还活着吗？ | 存活探针 |
| `/health_generate` | 每个 rank **此刻**都能运行模型吗？ | 就绪探针 |

这一区别很重要。处于睡眠状态或集合通信挂起的服务器仍能通过 `/health`。`/health_generate` 则返回 503 和原因（`engine_dead`、`sleeping`、`probe_timeout`、`probe_failed`）。如果存活探针过于严格，Kubernetes 会重启只是繁忙的服务器，丢失所有在途请求。

**启动**大模型需要数分钟：加载、编译、捕获图。请使用时限宽松的**启动探针**，以免存活探针干扰。

**关闭。** 收到 SIGTERM 后，服务器停止接受请求，并可在 `--shutdown-timeout` 秒内排空在途请求。时限至少应为正常情况下最长的响应时间，并把 Kubernetes 的 `terminationGracePeriodSeconds` 设得更大。请先把 pod 从负载均衡器中移除。完整做法见第 19 篇。

---

## 11. 副本之间的路由

### 11.1 为什么轮询不够

LLM 请求的成本可相差千倍，各副本缓存的内容也不同，而轮询两者都忽略。在八个副本上处理多轮流量时，它把前缀复用降到可达水平的大约一半（第 05 篇 §8.1）。

### 11.2 策略

| 策略 | 思想 | 弱点 |
|---|---|---|
| 最小负载 | 运行和等待的请求或 token 最少 | 忽略缓存 |
| 会话亲和 | 对会话或用户 ID 做哈希 | 负载不均；不能在用户间共享系统提示词 |
| 前缀哈希 | 对提示词开头部分做哈希 | 一个热门前缀可能压垮某个副本 |
| 近似前缀树 | 路由器记住把什么发到了哪里 | 看不到淘汰 |
| 精确前缀感知 | 副本发布 KV 事件，路由器知道真实的缓存内容 | 组件更多 |

好的路由器会结合两项：扣除缓存命中后的预期预填充工作量，以及当前负载。即使某副本缓存最好，只要队列足够长也应落选。

### 11.3 打分示例

新请求有 20,000 个提示词 token。各副本在解码之外每秒能预填充 25,000 个 token。

| 副本 | 已缓存 token | 队列中等待的 token | 预计首 token 时间 |
|---|---|---|---|
| A | 19,000 | 60,000 | (1,000 + 60,000) / 25,000 = 2.4 s |
| B | 8,000 | 5,000 | (12,000 + 5,000) / 25,000 = 0.7 s |
| C | 0 | 0 | 20,000 / 25,000 = 0.8 s |

纯前缀策略把请求发给 A，对该用户是最坏的选择。纯负载策略选 C，把一切重新计算。按估计则选 B。但对**系统**最便宜的是 A，它只计算 1,000 个 token，而 B 要计算 12,000 个。如果所有副本都很忙，避免计算比避免等待更有价值。因此实用的打分会对计算的 token 加一项惩罚，其权重随总负载增大。这就是路由器开放权重参数的原因，也是应当用录制的流量来调整它们的原因。

### 11.4 软件

- **vLLM Production Stack**：Helm chart、带会话和前缀策略的路由器、LMCache 集成、仪表盘。在 Kubernetes 上起步最简单。
- **llm-d**：基于 Kubernetes Gateway API 的 CNCF 沙箱项目；精确前缀路由、PD 分离、宽 EP。1.0 版于 2026 年发布。
- **NVIDIA Dynamo**：使用全局基数树的路由、可调整预填充与解码池大小的规划器，支持 vLLM、SGLang 和 TensorRT-LLM。
- **AIBrix、KServe、Ray Serve LLM**：其他支持 vLLM 的平台。

只有一到三个副本并使用粘性会话时，普通代理就够了。

---

## 12. 网关与安全

vLLM 服务器假定能访问它的人都可信。以下功能应放在网关中：用户认证、按租户限速（按 token 而不只是按请求）、配额与计费、请求日志与脱敏、`max_tokens` 上限，以及时间限制。

vLLM 一侧需要检查：

- **内部流量没有加密或认证。** 节点间的集合通信、KV 传输和 ZeroMQ 必须运行在隔离网络上。
- **媒体 URL** 使用户能让你的服务器去抓取内容。请设置 `--allowed-media-domains`，关闭重定向（`VLLM_MEDIA_URL_ALLOW_REDIRECTS=0`），并保留默认的大小限制。否则，一个提示词就能探测内部服务或耗尽内存。
- **`--trust-remote-code`** 会执行模型仓库中的 Python 代码。请固定修订版本，并优先使用原生支持的模型。
- **开发端点**（`VLLM_SERVER_DEV_MODE=1`）、动态 LoRA 加载和性能剖析绝不能让用户访问。
- **共享缓存**会通过时间差泄漏信息。如果提示词是机密的，请为每个租户使用 `cache_salt`。
- **定期升级。** 大约每两周发布一个版本，其中包含安全修复。媒体解码和反序列化是最常见的漏洞来源。

---

## 13. 多 LoRA 服务

一个服务器可以承载同一基础模型的多个适配器：

```
vllm serve <base> --enable-lora --max-loras 8 --max-lora-rank 32 \
    --lora-modules sql=/adapters/sql support=/adapters/support
```

请求通过 `model` 字段选择适配器。GPU 槽之外的适配器在主机内存中等待。可以通过 API 在运行时加载，或使用按名称从存储获取适配器的解析插件。把该 API 暴露给用户有安全风险。细节与经济性见第 18 篇。

---

## 14. 部署方案

### 14.1 Docker

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
    -v /models:/models -v /cache/vllm:/root/.cache/vllm \
    vllm/vllm-openai:v0.36.0 /models/my-model --max-num-queued-tokens 80000
```

共享内存通道需要 `--ipc=host` 或较大的 `--shm-size`。第二个卷保留编译后的代码。请固定版本标签，`latest` 每两周就会变化。

### 14.2 Kubernetes

- 每个副本一个 pod。跨节点的模型使用 LeaderWorkerSet。
- 申请**整数个** CPU 核：至少两个，再加每 GPU 一个；多模态流量需要更多。
- 在 `/dev/shm` 挂载 `medium: Memory` 的 `emptyDir`。
- 把副本分散到不同节点和可用区，避免一次故障同时带走所有副本。
- 把权重放在节点本地磁盘或高速共享缓存上。每次启动都从互联网下载不仅慢，而且总有一天会失败。
- 启动、就绪和存活探针按 §10 设置。
- 按队列长度或等待的 token 数扩缩容，而不是按 GPU 利用率：只要有流量，它就接近 100%（第 19 篇）。

### 14.3 重要参数

| 参数 | 起始值 |
|---|---|
| `--max-model-len` | 应用所需的长度，而不是模型的最大值 |
| `--max-num-batched-tokens` | 追求吞吐用默认值；追求低延迟用 1,024–2,048 |
| `--max-num-queued-tokens` | 目标 TTFT × 实测预填充吞吐 |
| `--kv-cache-dtype fp8` | 内存受限时使用，先做质量测试 |
| `--tensor-parallel-size` | 装得下且够快的最小值 |
| `--served-model-name` | 稳定的名称，更换模型路径时客户端无需改动 |
| `--generation-config vllm` | 需要中性的采样默认值时使用 |

### 14.4 用文件配置

`vllm serve --config serve.yaml` 从 YAML 读取同样的选项。请把该文件与镜像标签、模型修订版本一起纳入版本控制，因为这三者共同定义一个部署。命令行参数优先于文件。升级时，先在发布说明中查看被移除的选项，在测试环境中以生产设置启动新版本，在固定负载下比较延迟，然后再接入真实流量。每两周一个版本，并不意味着必须每两周升级一次。许多团队每三四个版本跟进一次，期间只引入安全修复。

---

## 15. 逐步看一次流式响应

客户端发送聊天请求，历史为 1,200 个 token，其中 1,088 个在缓存中。

| 时间 | 事件 |
|---|---|
| 0 ms | 请求到达，通过接纳检查 |
| 1 ms | 模板渲染完成，1,200 个 token |
| 3 ms | 请求到达引擎核心，计算哈希 |
| 9 ms | 下一轮调度接纳它：1,088 个已缓存，112 个待计算 |
| 9–31 ms | 等待在途的步，然后与 150 个解码一起运行 |
| 33 ms | 第一个 token 到达前端并解码，发出第一个事件 |
| 51、69、… ms | 每步一个事件，间隔约 18 ms |
| +4.2 s | 模型发出序列结束；最后一个事件带 `finish_reason: "stop"`，然后是 `[DONE]` |

33 ms 中计算不到一半，其余是等待正在运行的步以及传递消息。这很典型：缓存生效之后，首 token 时间由零碎的固定延迟主导，只有更短的步或第二个副本才能减少它们。

有些 token 不产生事件。在 UTF-8 字符中间结束的 token 会被暂存，可能是停止字符串或工具调用开头的文本也是如此。客户端不能假设每个事件对应一个 token。

---

## 16. 故障排查

| 症状 | 检查 |
|---|---|
| 从第一个 token 起就是胡言乱语 | 聊天模板错误；把基础模型当聊天模型使用 |
| 起初正常，后来重复 | 采样默认值；`generation_config.json` 缺少序列结束 token |
| 流式内容一次性到达 | 代理缓冲了响应（nginx 设置 `proxy_buffering off`） |
| 客户端离开后仍在生成 | 代理没有转发断开事件 |
| TTFT 高，GPU 负载低 | CPU 限额；某个 API 服务器饱和；媒体下载慢 |
| `reasoning` 为空 | 缺少 `--reasoning-parser`，或客户端读取旧字段名 |
| 工具调用以纯文本出现 | 缺少 `--enable-auto-tool-choice` 或解析器不对 |
| 负载下返回 503 | 队列上限在起作用；扩容或有意识地调高 |
| schema 返回 400 | 使用了不受支持的 JSON schema 特性；请简化 |

**部署期间客户端看到错误。** 旧副本在负载均衡器察觉之前就停止接受请求了。副本报告“未就绪”后，应继续服务几秒（第 19 篇）。


---

## 17. 要点

1. **三类进程，三类工作。** 前端处理文本和媒体，引擎核心做决策，worker 处理张量。
2. **前端也是性能的一部分。** 缓存生效后，决定 TTFT 的是模板、分词、媒体和解析器。
3. **兼容性很广，但默认值来自模型。** 请阅读其生成配置。
4. **使用正确的探针。** `/health` 用于存活，`/health_generate` 用于就绪。
5. **有多个副本时，路由是最大的杠杆。** 把缓存与负载结合起来。
6. **vLLM 是引擎，不是网关。** 认证、配额和隔离应放在它前面。

---

## 18. 参考来源

- `vllm/entrypoints/`：`cli/`（命令）、`openai/`、`anthropic/`、`llm.py`（离线 API）；Rust 前端在 `rust/`。
- `vllm/v1/engine/`：`async_llm.py`、`core_client.py`、`core.py`、`output_processor.py`、`detokenizer.py`、`admission_control.py`。
- `vllm/tool_parsers/`、`vllm/reasoning/`、`vllm/v1/structured_output/`、`vllm/v1/metrics/`。
- 文档：`docs/serving/online_serving/`、`docs/features/tool_calling.md`、`docs/features/structured_outputs.md`、`docs/usage/security.md`、`docs/deployment/`。
- 本资料库：调度与接纳见第 04 篇，语法见第 08 篇，多模态见第 14 篇，LoRA 见第 18 篇，运维见第 19 篇。
