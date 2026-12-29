# vLLM 模型执行：Model Runner、量化、权重加载与模型支持

> **说明：** 本文是英文版 `06_vllm_model_support_and_quantization.md` 的参考译文，内容以英文版为准。
>
> **范围：** 本文跟随一个调度决策进入 GPU worker：批如何组装、前向计算如何编译和融合、量化权重如何执行、checkpoint 如何加载，以及如何支持新的模型架构。
>
> **核对版本：** vLLM 0.36.0 源码与文档。最后修订于 2026-12-29。

---

## 1. 从决策到 token

调度器（第 04 篇）产生从请求到 token 数的映射。把它变成 token 要经过以下层次：

```
EngineCore.step()
  └─ Scheduler.schedule()                       → SchedulerOutput
  └─ Executor.execute_model(output)             广播给所有 worker
       └─ Worker（每 GPU 一个进程）
            └─ Model Runner V2
                 1. 更新持久状态                 新请求、新块 ID
                 2. 构建输入批                   token、位置、块表
                 3. 前向计算                     编译后的模型、CUDA 图
                 4. 采样                         logits → token ID，在 GPU 上
                 5. 把结果复制到 CPU             异步
  └─ Scheduler.update_from_output()
```

runner 位于 `vllm/v1/worker/gpu/model_runner.py`，称为 **Model Runner V2**（MRV2）。它取代了 V1 最初版本自带的 runner，后者已被移除。它的设计解释了 vLLM 当前性能的很大一部分，所以从这里讲起。

---

## 2. Model Runner V2

### 2.1 持久状态与输入分离

相邻的步几乎完全相同：同样的请求，各多一个 token。每步都用 Python 重建所有张量是浪费。因此第一版 V1 runner 保留一个持久批，并把它**直接**用作模型输入。这迫使状态按批的顺序排列：每当请求加入或离开，就必须移动各行，而且为安全起见还要为每个请求的状态另存一份副本。

MRV2 把两者分开：

- **状态表**大多位于 GPU 上，行数固定（默认 1,024），请求从接纳到完成始终占用**同一行**。
- **输入张量**每步由小型 GPU 内核从表中收集，顺序由注意力后端决定。

被抢占的请求交出自己的行，恢复时当作新请求处理。没有重新排序，也没有备份副本。

### 2.2 把 GPU 当作队列

MRV2 以异步调度（第 04 篇 §13）为前提。CPU 只把工作**排入** CUDA 流，从不等待某个值。这条规则有实际的影响：

- **token ID 留在 GPU 上。** 第 N+1 步的输入在设备内存中从第 N 步的输出收集。
- **位置和长度在 GPU 上计算**，只要它们取决于有多少投机 token 被接受，而 CPU 此时还不知道。
- **没有共享缓冲区。** 如果 CPU 在 GPU 仍在复制时覆盖了固定（pinned）缓冲区，输入会悄无声息地损坏。旧 runner 用屏障保护这类区域。MRV2 则复制到临时的固定缓冲区，从而不存在任何共享。

### 2.3 只发送差异

对块表这样的大表，每步完整复制代价很高。`StagedWriteTensor` 在 CPU 上收集变化，打包进一个连续缓冲区，复制一次，再用一个内核应用。某一步中三个请求各得到一个新块，只需传输几十个字节。

### 2.4 采样器

采样也在 GPU 上运行，不需要往返。顺序是：logit 偏置、惩罚和禁用词；温度；min-p、top-k 和 top-p；最后用 **Gumbel-max** 方法 `argmax(logits + noise)` 抽样。噪声来自以请求种子和位置为键的计数器式生成器，因此带种子的请求无论在哪个批中运行都得到相同的抽样结果。对数概率只为所请求的前若干项计算，从不为每一行实体化整个词表上的归一化分布。

---

## 3. 输入批

前向计算接收两个模型输入和一组元数据。

| 张量 | 形状 | 内容 |
|---|---|---|
| `input_ids` | `[tokens]` | 本步所有请求的所有 token，首尾相接 |
| `positions` | `[tokens]` | 每个 token 的绝对位置 |

元数据按注意力后端和 KV 缓存组各有一组，描述这种不规则结构：哪些 token 属于哪个请求，每个请求缓存中有多少 token，块表的各行，以及**槽映射**，即每个 token 的新 K 和 V 必须写入的物理位置。

原则上没有批维度，也没有填充。使用 CUDA 图时，token 数向上取整到下一个捕获的大小，多出的行写入空块。

元数据放在**前向上下文**中，这是一个由注意力层读取的线程局部对象，而不是逐层传过模型的每个函数。因此模型代码能贴近公开的参考实现：它对 Q、K、V 调用注意力，对分页一无所知。

---

## 4. 编译与 CUDA 图

### 4.1 优化级别

| 级别 | 作用 | 用途 |
|---|---|---|
| `-O0` | 不编译，不用图 | 开发、调试 |
| `-O1` | `torch.compile`、快速融合、分段 CUDA 图 | 快速启动 |
| `-O2`（默认） | 更多融合，完整图与分段图 | 生产 |
| `-O3` | 目前与 `-O2` 相同 | 预留 |

单独的选项优先于级别。

### 4.2 vLLM 中的 `torch.compile`

vLLM 用 TorchDynamo 把模型捕获为 token 数为符号的图，在注意力操作处切开，再编译各段。收益有两项。一是 Inductor 的通用内核融合。更有价值的是**自定义 pass**：识别特定的操作序列，替换为手写的融合内核，而无需改动模型代码。

编译产物缓存在 `VLLM_CACHE_ROOT` 中，以模型、配置和版本为键。请在重启之间保留该目录；部署许多实例时，先启动一个把它填好。

### 4.3 值得了解的融合

| 融合 | 消除了什么 | 报告的效果 |
|---|---|---|
| all-reduce + RMSNorm（+ 残差加法） | 每层 2 次 all-reduce 处各省去一次内核启动和两次内存往返 | TP 小批时端到端 5–20% |
| RMSNorm + 量化 | 一次仅用于转换到 FP8 的遍历 | 1–4% |
| SiLU + 乘法 + 量化 | 同上，在 FFN 中 | 1–4% |
| 注意力 + 输出量化 | 同上，在注意力之后 | 3–7%；需要完整图；默认关闭 |
| Q/K norm + RoPE | 两个小内核 | 2–3%；默认关闭 |

token 数少时效果最大，因为那时启动开销占主导。

### 4.4 图模式

CUDA 图记录一次前向中的各次内核启动，并用一次调用重放。vLLM 在启动时为一组大小捕获图。`FULL` 图覆盖包括注意力在内的整个前向，要求形状一致，解码满足这一点。`PIECEWISE` 图覆盖注意力操作之间的所有内容，注意力则正常运行，因此也适用于混合批。默认的 `FULL_AND_PIECEWISE` 能用前者时用前者，否则用后者。很大的预填充步不使用图，因为那时启动开销无关紧要。第 09 篇解释其机制。

---

## 5. 量化：全景

### 5.1 两个问题

每种方案由两个数描述：权重如何存储（`W`），激活以什么形式进入乘法（`A`）。

| 方案 | 权重 | 激活 | 优势 | 硬件 |
|---|---|---|---|---|
| FP8 | FP8 | FP8 | 算力和带宽为 BF16 的 2 倍；几乎无损 | Hopper、Ada、Blackwell 及更新 |
| W4A16 | INT4 或 FP4 | BF16 | 权重小 4 倍；算力不变 | 任意 |
| W4A8 | INT4 | INT8 或 FP8 | 权重小且计算更快 | Hopper 及更新 |
| W4A4（NVFP4、MXFP4） | FP4 | FP4 | 算力和带宽 4 倍 | Blackwell、Rubin、较新的 AMD |
| W8A8 INT8 | INT8 | INT8 | 面向没有 FP8 的 GPU | Ampere、CPU |

### 5.2 checkpoint 的来源

vLLM 从 checkpoint 的配置中读取方案，预量化模型不需要参数。

- **由实验室发布。** 它越来越多地就是参考版本本身：DeepSeek 为 FP8 或 FP4 与 FP8 混合，gpt-oss 为 MXFP4，Kimi K2.5 及以后为 INT4 或 MXFP4。
- **LLM Compressor**，vLLM 组织下的项目，写出 `compressed-tensors` 格式，覆盖表中所有方案。
- **NVIDIA ModelOpt**，用于 FP8 和 NVFP4。
- 旧工具产出的 **AWQ 和 GPTQ** checkpoint 仍可加载。**AMD Quark** 和 **Intel Neural Compressor** 在各自平台受支持。**TorchAO** 支持已弃用，**GGUF** 需要 `vllm-gguf-plugin`。
- **在线量化：** `--quantization fp8` 在加载时转换 BF16 checkpoint，使用动态激活缩放，无需校准。这是测试 FP8 的最快方式。

### 5.3 混合精度是常态

模型很少被统一量化。LM 头、嵌入、路由器，常常还有注意力，保持较高精度，而节省来自 FFN 或专家权重。checkpoint 按层名列出例外。如果量化模型效果不佳，先把该列表与参考模型的比较。

---

## 6. 量化：内核

同一个 checkpoint 可以由不同内核执行，选择结果可在启动日志中看到。

| 内核族 | 方案 | 说明 |
|---|---|---|
| **Marlin** | W4A16、以 BF16 计算的 FP8 权重 | 加载时重新打包权重；成熟；始终使用 16 位激活 |
| **Humming** | 多数组合，包括 W4A8 和 FP4 | 针对所需类型即时生成 |
| **CUTLASS** | FP8、NVFP4 | NVIDIA 模板；稠密与分组 |
| **DeepGEMM** | 块缩放 FP8、FP4 MoE | 出自 DeepSeek；用于专家 |
| **TRTLLM-gen、FlashInfer** | FP8、NVFP4、MXFP4 | 出自 NVIDIA；Blackwell 及更新 |
| **Triton** | BF16、FP8 | 可移植的后备 |
| **AITER、Composable Kernel** | FP8、MXFP4 | AMD |

`--linear-backend` 和 `--moe-backend` 可覆盖自动选择。

### 6.1 静默回退

如果你的 GPU 上没有内核能运行所要求的**激活**格式，vLLM 默认回退到仅权重量化的内核。NVFP4 W4A4 的 checkpoint 在 H100 上按 W4A16 运行。输出是正确的，往往还略微更准，但没有计算加速。日志中会有类似这样的一行：

```
MarlinExperts runs QuantKey(...) activations as unquantized.
Set VLLM_STRICT_QUANT_SCHEME=1 to forbid this fallback.
```

做性能测试时请设置该变量，以免比较的两种方案其实暗中运行了同一个内核。

### 6.2 可以期待多大加速

有两个上限，各对应一个阶段。

- **小批解码**受读取权重限制。从 BF16 到 FP8 使这部分减半，FP4 再减半。步的其余部分（KV 读取、通信、启动）不会缩小。
- **预填充和大批**受算力限制。FP8 在 Hopper 上使速率翻倍，FP4 在 Blackwell 上再翻倍。W4A16 在这里没有改变，解包还可能损失几个百分点。

以四块 H100 上的 LLaMA-3 70B、200 个各 2K token 的请求为例，使用第 04 篇 §11 的数字：权重读取在 BF16 下每步 10.4 ms，FP8 下 5.2 ms；KV 读取 9.6 ms；固定成本 3 ms。解码步从 23 ms 降到 18 ms，提升 28% 而不是 100%。再加上 FP8 KV 缓存，降到 13 ms，总提升 77%。**先测量整步，找出最大的一项，再选择格式。**

### 6.3 内存算术

各格式与其名义位数不同，因为缩放因子和零点也占空间：

| 格式 | 每权重位数（含缩放因子） | 70B 稠密 | 671B MoE（仅量化专家） |
|---|---|---|---|
| BF16 | 16 | 140 GB | 1,342 GB |
| FP8，逐通道缩放 | 8.0 | 70 GB | ≈ 680 GB |
| INT4，128 一组，FP16 缩放 | 4.1 | 36 GB | ≈ 350 GB |
| NVFP4，16 一块，FP8 缩放 | 4.5 | 39 GB | ≈ 385 GB |
| MXFP4，32 一块，8 位指数 | 4.25 | 37 GB | ≈ 365 GB |

真实 checkpoint 的总量略高，因为嵌入、LM 头、路由器和归一化保持 16 位。对 70B 模型约多 4 GB。对词表很大的小模型，这些例外的影响大得多：256K 词表、`d_model = 1,152` 的 1B 模型，仅嵌入表就有 0.6 GB，所以把其余部分“4 位”量化，模型缩小的倍数远不到四倍。

释放的内存归 KV 缓存使用。把四块 H100 上的 70B 模型从 FP8 换成 INT4，每 GPU 释放 8.5 GB，可多容纳约 100,000 个 token。相比之下，在同一部署上把 KV 缓存量化为 FP8 可增加 700,000 个 token（第 03 篇 §15）。对高并发的稠密模型，往往应该先从缓存精度入手。

### 6.4 质量检查

对多数模型，FP8 接近无损。INT4 和 FP4 权重在通用基准上损失很小，在最难的推理和编程任务上损失较大。请在**自己的**任务上测试，样本量要足以分辨一两个百分点的差异；查看长输出，因为小误差在那里有时间累积；并测试工具调用和结构化输出，那里错一个 token 就全盘皆输。

---

## 7. KV 缓存精度

KV 缓存有自己的数据类型 `--kv-cache-dtype`，与权重无关：

- `auto`：模型的激活类型，通常为 BF16。部分 DSA 模型默认 FP8。
- `fp8`（= `fp8_e4m3`）和 `fp8_e5m2`：大小减半。如果 checkpoint 经过校准，则使用其中的缩放因子（逐张量或逐头），否则默认 1.0。
- `nvfp4_swa_fp8` 及其变体：全注意力层用 FP4，滑动窗口层用 FP8。

可以用 `--kv-cache-dtype-skip-layers` 按索引或类型排除敏感层。

使用 FP8 缓存时，较老的内核在注意力之前把值转换回 BF16，因此只节省内存和带宽。较新的 FlashAttention 内核直接以 FP8 做乘法。使用哪条路径取决于后端，日志中会显示。

---

## 8. MoE 的执行

### 8.1 模块化流水线

MoE 层由若干阶段组成：路由、可选地把 token 发往其他 GPU、运行专家、送回结果并合并。vLLM 用可互换的部件构建它。**prepare/finalize** 对象处理通信（第 05 篇 §12），**experts** 对象运行分组 GEMM。runner 根据硬件、量化和并行布局选择兼容的一对。在一个 GPU 内核中完成全部工作的**巨型内核**（megakernel）则同时取代两者。

### 8.2 分组 GEMM

token 以任意顺序到达，每个对应 `k` 个专家。内核按专家对 token–专家对排序，把每组填充到块大小，再在一次启动中处理所有组，每个线程块负责某个专家的一个分块。输入格式有两种：**连续**（各组紧密打包，大小不一，适合预填充），以及**批式**或**掩码式**（每个专家固定区域、部分为空，适合 CUDA 图和解码）。

### 8.3 卸载专家

如果专家放不下，部分可以留在主机内存。**专家替换**（expert substitution）用 GPU 上的相似专家暂时代替缺失的专家；SGLang 则有**分页专家**（paged experts）。这些方法以质量或速度换容量，面向小型机器。

---

## 9. MLA 与稀疏注意力

对 DeepSeek 类模型，注意力模块在潜在向量上工作。vLLM 把 `W_UK` 吸收进 query 投影，把 `W_UV` 吸收进输出路径（第 02 篇 §2.4），缓存为每个 token 保存 512 个潜在值和 32 个旋转值。

预填充和解码使用不同的内核。query token 有数千个时，先把 K 和 V 展开一次再运行普通注意力更快。只有一个 query token 时，在潜在空间做注意力读取的数据少得多。`FLASHINFER_MLA` 和 `FLASHMLA` 等后端实现后者，由外层封装逐步选择。

带 DSA 的模型在注意力之前增加了**索引器**、索引器自己的小缓存以及一次 top-k 选择，对应的后端名称中带有 `SPARSE`。**IndexCache** 让若干层共享一次选择。数学部分见第 15 篇，内核见第 10 篇。

---

## 10. runner 中的投机解码

草稿器由 runner 持有：独立的模型、MTP 层、EAGLE 头或 n-gram 表。每个目标步之后，它为下一步提出 token，与下一个真实 token 一起验证。一切都留在 GPU 上，形状允许时，草稿步也会捕获进 CUDA 图。

配置是一个 JSON 对象：

```
vllm serve <model> --speculative-config '{"method": "eagle3", "model": "<draft>", "num_speculative_tokens": 3}'
```

过去的独立参数（`--speculative-model`、`--num-speculative-tokens`）已经取消。各种方法及其适用场景见第 12 篇。

---

## 11. 加载权重

### 11.1 常规路径

1. 读取 `config.json`，找到模型类。
2. 创建参数为空的模型，并按本 rank 的 TP、PP、EP 位置分片。
3. 遍历 checkpoint 中的张量。每一层的加载器复制自己的切片，融合 Q、K、V，堆叠专家，跳过属于别处的部分。
4. 让各量化方法对权重做后处理，例如为 Marlin 重新打包。

### 11.2 加载格式

| `--load-format` | 用途 |
|---|---|
| `auto`、`safetensors` | 默认 |
| `runai_streamer` | 从对象存储或高速磁盘并行流式加载 |
| `fastsafetensors`、`instanttensor` | 从 NVMe 或 RDMA 存储直接加载到 GPU 内存 |
| `sharded_state` | 每 rank 一个预分片文件 |
| `tensorizer` | 用 CoreWeave 的 Tensorizer 序列化 |
| `modelexpress`、`model_share`、`ipc_cache` | 来自对端、共享缓存或本机的其他进程 |
| `dummy` | 随机权重，用于性能测试 |

`dummy` 的价值常被低估。有了它，不必下载 1 TB 数据，就能测试 1T 模型的布局、内存占用和速度。

### 11.3 睡眠模式与权重更新

在强化学习以及多个模型共享 GPU 的场景中，运行中的引擎可以释放内存而不退出。**睡眠级别 1** 把权重移到主机内存并丢弃 KV 缓存。**级别 2** 两者都丢弃，用于反正会收到新权重的情形。唤醒只需几秒而不是几分钟，因为编译结果和 CUDA 图都还在。权重传输接口可通过 NCCL、RDMA 或共享内存从训练器接收新权重。

---

## 12. 模型支持

### 12.1 注册表

`config.json` 给出架构名，例如 `Qwen3MoeForCausalLM`。注册表把它映射到 `vllm/model_executor/models/` 中的类，较新的大模型则映射到 `vllm/models/` 中的包。已注册的架构超过 200 种：稠密与 MoE 解码器、混合与循环模型、视觉语言、音频和全模态模型、嵌入与重排序模型、OCR 模型，以及最早的一批块扩散语言模型。

### 12.2 Transformers 后端

没有原生实现时，vLLM 可以运行 Hugging Face Transformers 中的模型代码，并把其中的注意力和线性层换成自己的。文档称，对兼容的模型，性能应与专门实现相当。用 `--model-impl transformers` 可强制使用。新架构发布当天，往往就是靠它提供服务。带有特殊缓存或自定义内核的模型仍需要原生版本。

### 12.3 原生模型要实现什么

模型类用 vLLM 的并行构件定义各层，提供接收 token ID 或嵌入以及位置的 `forward()`，以及加载权重的方法。它通过接口声明能力：`SupportsLoRA`、`SupportsMultiModal`、`SupportsPP` 等。前向函数中没有缓存处理，也没有通信代码，它们都在各层内部。

### 12.4 插件

模型、硬件平台、KV 连接器和加载格式都可以通过 Python 入口点从仓库外部注册。硬件厂商用这种方式支持 TPU、Gaudi、昇腾、Spyre 等，企业则用它支持私有模型。插件依赖 vLLM 的内部接口，而这些接口并未冻结，因此请固定版本。

---

## 13. 多模态模型

图像、视频和音频输入在 API 服务器进程中预处理，经共享内存送到引擎。worker 为调度器选中的项目运行编码器，缓存嵌入，并插入占位位置。使用 `--mm-encoder-tp-mode data` 时，编码器在 TP 组上以数据并行方式运行，而不是被切分；文档称在 TP=8 时约快 10%，对某些编码器更多，因为编码器很小，all-reduce 对其不利。第 14 篇介绍这一领域。

---

## 14. 模型层中的 LoRA

并行层被包装，为每个 token 加上其适配器的 `B(Ax)`。适配器位于固定的 GPU 槽中（`--max-loras`），由索引张量把每个 token 映射到对应的槽，因此一个批可以混用多个适配器。第 18 篇解释其内核与成本。

---

## 15. 选择配置

| 情形 | 建议 |
|---|---|
| 首次接触新模型 | 默认设置；若实验室提供低精度 checkpoint 则直接使用 |
| H100/H200，稠密模型 | FP8 权重；内存受限时加 FP8 KV 缓存 |
| B200/B300，MoE 模型 | NVFP4 或 MXFP4 专家，配 FP8 注意力 |
| A100 或更早 | W4A16（AWQ 或 GPTQ 类），以预填充为主的工作用 INT8 W8A8 |
| 怀疑质量下降 | 以 BF16 为参考，然后逐一改变权重、激活和 KV 数据类型 |
| 启动太慢 | 持久化编译缓存；更快的加载格式；开发时用 `-O1` |
| 测试某种布局的性能 | `--load-format dummy`、`VLLM_STRICT_QUANT_SCHEME=1` |

---

## 16. 常见陷阱

- **轻信方案名称。** “4 位”模型在你的 GPU 上可能以 BF16 激活运行。请看日志中的内核名称。
- **逐 token 比较输出。** 内核、批大小或 TP 度的任何变化都会改变舍入。应比较评测集上的得分。
- **对已量化的模型再量化。** 对原生 FP4 的 checkpoint 使用 `--quantization fp8`，要么报错，要么有损。
- **忘了 KV 缓存。** 只量化权重，往往只是把瓶颈转移到 KV 读取。
- **缺少校准过的 KV 缩放因子。** 默认缩放因子的 FP8 KV 适用于许多模型，但不是全部，尤其要测试长上下文。
- **过期的编译缓存。** 它以版本和配置为键，所以很少见；但如果修改本地代码后行为无法解释，请清空 `VLLM_CACHE_ROOT`。
- **旧参数。** `--rope-scaling` 变为 `--hf-overrides`；`--speculative-model` 变为 `--speculative-config`；`VLLM_ATTENTION_BACKEND` 变为 `--attention-backend`。

**轻信下载内容。** 请在部署文件中记录 checkpoint 的修订哈希。仓库会变化，被悄悄更新的模板或量化配置很难追查。


---

## 17. 一次前向计算的走查

LLaMA-3 70B FP8、TP=4、200 个请求、使用完整 CUDA 图的一个解码步：

1. worker 从共享内存读取 200 个 token 数和 3 个新块 ID，并暂存 3 次写入。
2. GPU 内核应用写入，从上一步的采样结果收集 `input_ids`，计算位置和槽映射，收集 200 行块表。token 数填充到下一个捕获大小，例如 208。
3. 一次调用重放整张图：80 层，每层包括融合的 all-reduce 与归一化、FP8 GEMM、分页注意力，以及与量化融合的激活。数百个内核在没有 CPU 参与的情况下运行。
4. LM 头在每个 rank 上为 200 行计算四分之一词表的 logits。各 rank 交换行，使每个 rank 为 50 个请求采样，再共享 200 个 token ID。
5. ID 留在 GPU 上供下一步使用。向 CPU 的复制启动，而下一步早已排入队列。

CPU 只触碰了几百个字节，其余一切都由 GPU 根据已有状态决定。这就是本文的主线：把状态留在设备上，只发送差异，其余交给编译好的图。

---

## 18. 参考来源

- `vllm/v1/worker/gpu/`：`model_runner.py`、`input_batch.py`、`block_table.py`、`states.py`、`buffer_utils.py`、`sample/`、`cudagraph_utils.py`。
- `vllm/model_executor/layers/`：`linear.py`、`fused_moe/`、`quantization/`、`attention/`。
- `vllm/model_executor/models/registry.py`、`vllm/model_executor/model_loader/`、`vllm/compilation/`。
- vLLM 文档：`docs/design/model_runner_v2.md`、`fusions.md`、`optimization_levels.md`、`cuda_graphs.md`、`moe_kernel_features.md`；`docs/features/quantization/`；`docs/models/supported_models.md`。
- 本资料库：量化理论见第 02 篇，通信见第 05 篇，内核见第 10 篇，投机见第 12 篇。
