# vLLM 与 SGLang 技术知识库（简体中文参考译本）

> **说明：** 本目录是英文资料库的简体中文译文，**仅供参考**，内容以上级目录中的英文版为准。各篇文件名与英文版相同，章节编号一一对应，因此“第 03 篇 §8”在两种语言中指同一位置。
>
> **印刷版：** [`vllm_sglang_zh-CN.pdf`](vllm_sglang_zh-CN.pdf)（A4 双面排版，约 300 页，含封面、目录、页眉页码和书签）。修改译文后可用 `print/build.py` 重新生成（速览加 `--overview`）。
>
> **高管速览：** [`vllm_sglang_executive_overview_zh-CN.pdf`](vllm_sglang_executive_overview_zh-CN.pdf)（约 50 页）用图和关键数字概括全库，适合快速掌握，每个主题都注明全书的章节和页码。
>
> **知识截止：** 2026 年 12 月 29 日，核对版本为 vLLM 0.36.0 与 SGLang 1.0.1。

这是一套面向推理工程师的技术参考资料，讲述两个领先的开源 LLM 推理引擎 vLLM 和 SGLang，从 GPU 内核一直讲到一个 token 的成本：注意力的数学、KV 缓存管理、调度器、分布式执行、内核、基准测试、投机解码、长上下文、硬件、运维和经济性。

---

## 如何阅读

**先讲机制，再讲设置。** 各篇先解释原理、推导代价，然后才列出选项。多数篇目含有使用真实模型和硬件数字的计算，你可以代入自己的情形重算。

**数字的来源各不相同**，文中都会注明：

| 来源 | 标注方式 |
|---|---|
| 厂商规格、源码、文档、论文 | 注明名称、arXiv 编号或文件路径 |
| 计算 | 给出公式和输入 |
| 模拟 | 明确说明，模拟器源码见第 11 篇 §5 |
| 虚构场景 | 标明“（仅作说明）” |

本资料库**不含**我们自己在 GPU 集群上的实测数据。基准结果取决于模型、版本和流量，因此正文给出的是测量方法（第 11 篇），而不是排名。

---

## 阅读路线

| 目标 | 路线 |
|---|---|
| **初识 vLLM** | [01](01_overview_and_landscape.md) → [02](02_transformer_inference_fundamentals.md) → [03](03_paged_attention_and_vllm_memory.md) → [04](04_vllm_scheduler.md) → [07](07_vllm_serving_and_apis.md) |
| **深入系统** | [03](03_paged_attention_and_vllm_memory.md) → [04](04_vllm_scheduler.md) → [05](05_vllm_distributed_inference.md) → [08](08_sglang_radix_attention.md) → [09](09_sglang_architecture_and_internals.md) → [10](10_attention_kernels_and_hardware.md) |
| **专注 SGLang** | [08](08_sglang_radix_attention.md) → [09](09_sglang_architecture_and_internals.md) → [10](10_attention_kernels_and_hardware.md) → [11](11_performance_benchmarking_and_tuning.md) |
| **性能调优** | [10](10_attention_kernels_and_hardware.md) → [11](11_performance_benchmarking_and_tuning.md) → [12](12_speculative_decoding.md) → [13](13_long_context_and_memory_optimization.md) |
| **生产部署** | [07](07_vllm_serving_and_apis.md) → [11](11_performance_benchmarking_and_tuning.md) → [16](16_hardware_backends_and_deployment.md) → [17](17_model_serving_frameworks_comparison.md) → [19](19_production_operations_and_reliability.md) |
| **只有一个晚上** | [01](01_overview_and_landscape.md)，再读第 03、04、08、11、15 篇末尾的“要点” |

---

## 目录

⭐ 为核心篇目，对主题作完整深入的论述。

**基础**

- **[01 — 概览与全景](01_overview_and_landscape.md)。** 推理为何是独立的系统问题：屋顶线模型、预填充与解码的对立特性、作为中心资源的 KV 缓存；两个引擎的历史、服务引擎的结构、研究时间线。
- **[02 — Transformer 推理基础](02_transformer_inference_fundamentals.md) ⭐。** 从服务角度看模型：各种注意力、混合专家、旋转位置编码、KV 布局与量化、采样、权重量化，附成本公式和真实模型的 KV 对比。

**vLLM**

- **[03 — PagedAttention 与内存](03_paged_attention_and_vllm_memory.md) ⭐。** 块表、V1 KV 缓存管理器、分配与淘汰、前缀缓存、混合管理器、抢占、卸载与连接器，附完整的内存预算。
- **[04 — 调度器](04_vllm_scheduler.md) ⭐。** 统一 token 模型、逐步解读 `schedule()`、分块预填充、token 预算、异步调度、抢占、接纳控制与优先级。
- **[05 — 分布式推理](05_vllm_distributed_inference.md) ⭐。** 张量、流水线、数据、专家与上下文并行及其通信代价，宽专家并行，弹性，拓扑选择。
- **[06 — 模型执行与量化](06_vllm_model_support_and_quantization.md)。** Model Runner V2、编译与 CUDA 图、量化格式与内核、KV 精度、权重加载。
- **[07 — 服务与 API](07_vllm_serving_and_apis.md)。** 进程、OpenAI 兼容 API、聊天模板、工具调用、结构化输出、指标、路由、安全。

**SGLang**

- **[08 — RadixAttention](08_sglang_radix_attention.md) ⭐。** 基数树的代码、匹配、插入与淘汰，缓存感知调度，会话，统一缓存，HiCache，以及从正则表达式到 XGrammar 的结构化生成。
- **[09 — 运行时架构](09_sglang_architecture_and_internals.md) ⭐。** 复制式调度器、重叠调度、接纳与撤回、模型执行器、CUDA 图、DP 注意力、PD 分离、强化学习、步时间预算。

**内核与性能**

- **[10 — 注意力内核与硬件](10_attention_kernels_and_hardware.md) ⭐。** 内存层次、FlashAttention 1 至 4、解码内核、FlashInfer 与 TRTLLM-gen、MLA 与稀疏注意力内核、FP8/FP4、AMD GPU、数值特性与性能分析。
- **[11 — 基准测试与调优](11_performance_benchmarking_and_tuning.md) ⭐。** 指标、有效吞吐、服务器的四参数模型、可运行的完整模拟器、负载曲线与悬崖、三个案例、容量规划与每 token 成本。
- **[12 — 投机解码](12_speculative_decoding.md)。** 输出为何不变、接受率的数学、EAGLE、MTP、n-gram 与块扩散草稿器、负载下的行为。
- **[13 — 长上下文与内存](13_long_context_and_memory_optimization.md)。** 长上下文的真实代价、上下文并行、KV 量化、卸载、稀疏与线性注意力、质量评测。

**特殊负载与研究**

- **[14 — 多模态与嵌入推理](14_multimodal_and_embedding_inference.md)。** 图像、视频、音频的代价，编码器缓存与分离，输入安全，嵌入与重排。
- **[15 — 高级技术与研究](15_advanced_features_and_research.md) ⭐。** PD 分离何时划算的模拟与比例公式、以 KV 为中心的架构、潜在注意力推导、条件记忆、前缀之外的复用、调度研究、推理模型、智能体、RL。

**硬件、生态与运维**

- **[16 — 硬件](16_hardware_backends_and_deployment.md)。** 参数表的读法、NVIDIA 至 Rubin 各代、机架、AMD、TPU、Trainium、SRAM 系统、单位资源价格、采购前的测试流程。
- **[17 — 框架比较](17_model_serving_frameworks_comparison.md)。** vLLM、SGLang、TensorRT-LLM、TGI、本地引擎与编排器，附选项对照表。
- **[18 — LoRA 与微调模型](18_lora_and_finetuned_model_serving.md)。** 适配器的大小与数学、混合批内核、槽位与命中率、路由、兼容性、经济性。
- **[19 — 生产运维](19_production_operations_and_reliability.md)。** 探针、快速启动、排空、自动扩缩模拟、过载、服务等级、金丝雀、硬件故障、操作手册、检查清单。
- **[20 — 经济性与生态](20_business_market_and_ecosystem.md)。** token 的成本结构、价格趋势、智能体的经济性、API 还是自营、两个引擎背后的组织、推理工程师的工作。

---

## 核心概念索引

| 概念 | 主要论述 | 另见 |
|---|---|---|
| **PagedAttention** | 第 03 篇 §2–§3 | 第 10 篇 §10（内核） |
| **KV 缓存** | 第 01 篇 §4、第 02 篇 §6、第 03 篇 | 第 13 篇 §5、第 15 篇 §8 |
| **前缀缓存（基于哈希）** | 第 03 篇 §8–§10、§13 | 第 04 篇 §20、第 11 篇 §11 |
| **RadixAttention** | 第 08 篇 §2–§8 | 第 08 篇 §34（树还是哈希表） |
| **混合缓存与统一缓存** | 第 03 篇 §12、第 08 篇 §15–§17 | 第 02 篇 §12 |
| **KV 卸载、HiCache** | 第 03 篇 §17、第 08 篇 §18–§20 | 第 13 篇 |
| **连续批处理** | 第 04 篇 §3、§5 | 第 09 篇 §9 |
| **分块预填充、token 预算** | 第 04 篇 §10–§11 | 第 11 篇 §9 |
| **接纳、抢占、撤回** | 第 04 篇 §14、§16；第 09 篇 §10–§11 | 第 11 篇 §10 |
| **重叠与异步调度** | 第 04 篇 §13、第 09 篇 §7 | |
| **张量并行** | 第 05 篇 §3–§5 | 第 09 篇 §22 |
| **专家并行、MoE** | 第 05 篇 §9–§14、第 02 篇 §4 和 §21 | 第 10 篇 §17、第 15 篇 §21 |
| **上下文并行** | 第 05 篇 §6 | 第 13 篇 |
| **DP 注意力** | 第 09 篇 §23 | 第 05 篇 §16 |
| **PD 分离** | 第 15 篇 §1–§9 和 §20 | 第 04 篇 §25、第 03 篇 §18、第 09 篇 §25 |
| **FlashAttention** | 第 10 篇 §4–§8 | 第 02 篇 §3 |
| **MLA** | 第 02 篇 §2.4、第 15 篇 §10 | 第 10 篇 §12 |
| **稀疏、线性、压缩注意力** | 第 02 篇 §12、第 15 篇 §11 | 第 10 篇 §13–§14 |
| **量化** | 第 02 篇 §11、第 06 篇 §5–§7 | 第 10 篇 §16 |
| **CUDA 图** | 第 09 篇 §17–§18 | 第 06 篇 §4 |
| **投机解码** | 第 12 篇 | 第 02 篇 §9、第 04 篇 §19 |
| **结构化输出** | 第 08 篇 §24–§30 | 第 07 篇 §6 |
| **有效吞吐、负载曲线** | 第 11 篇 §3、§6–§7 | 第 01 篇 §11 |
| **容量与成本** | 第 11 篇 §29–§30、第 20 篇 | 第 16 篇 §12–§14 |
| **LoRA** | 第 18 篇 | 第 04 篇 §22 |
| **智能体、推理模型、RL** | 第 15 篇 §16–§18 | 第 09 篇 §27、第 08 篇 §14 |

---

## 术语对照

| 英文 | 本译本用语 | 说明 |
|---|---|---|
| token | token | 保留原文 |
| KV cache | KV 缓存 | 所有先前 token 的键和值 |
| prefill / decode | 预填充 / 解码 | 处理提示词 / 逐个生成 token |
| continuous batching | 连续批处理 | 每步重新决定批的组成 |
| chunked prefill | 分块预填充 | 把长提示词分到多个步 |
| token budget | token 预算 | 每步处理的 token 上限 |
| prefix caching | 前缀缓存 | 复用相同开头的 KV |
| block / page | 块 / 页 | KV 缓存的分配单位（vLLM / SGLang） |
| eviction | 淘汰 | 从缓存中移除 |
| preemption / retraction | 抢占 / 撤回 | 内存满时让运行中的请求退出（vLLM / SGLang 用语） |
| admission | 接纳 | 决定请求能否开始运行 |
| overlap scheduling | 重叠调度 | CPU 在 GPU 计算时准备下一步 |
| disaggregation | （PD）分离 | 预填充与解码在不同服务器上进行 |
| goodput | 有效吞吐 | 满足全部延迟目标的每秒请求数 |
| throughput / latency | 吞吐 / 延迟 | |
| TTFT | 首 token 延迟 | 从请求到第一个 token |
| TPOT / ITL | 每 token 时间 / token 间延迟 | |
| roofline | 屋顶线 | 速度受算力或内存带宽限制的模型 |
| tensor / pipeline / data / expert parallelism | 张量 / 流水线 / 数据 / 专家并行 | TP / PP / DP / EP |
| context parallelism | 上下文并行 | 按上下文位置切分缓存或计算 |
| speculative decoding | 投机解码 | 草稿模型提议，目标模型验证 |
| draft model / drafter | 草稿模型 / 草稿器 | |
| acceptance rate | 接受率 | |
| latent attention（MLA） | 潜在注意力 | 缓存压缩后的表示 |
| sparse attention | 稀疏注意力 | 只读取选出的 token |
| mixture of experts | 混合专家 | MoE |
| structured output / grammar | 结构化输出 / 语法 | 以 JSON schema 等约束输出 |
| kernel | 内核 | 在 GPU 上运行的程序 |
| warp / thread block | warp / 线程块 | |
| offloading | 卸载 | 把 KV 或权重移到主机内存或存储 |
| adapter | 适配器 | LoRA 权重 |
| slot | 槽位 | |
| drain | 排空 | 停止接收并完成现有请求 |
| rollout / canary | 发布 / 金丝雀 | |
| agent | 智能体 | |
