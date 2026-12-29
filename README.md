# vLLM & SGLang Technical Knowledge Database

A technical reference on the two leading open-source LLM inference engines, vLLM and SGLang, written for the engineers who run, tune, and extend them. It covers the path from GPU kernels to the cost of a token: attention mathematics, KV cache management, schedulers, distributed execution, kernels, benchmarking, speculative decoding, long contexts, hardware, operations, and economics.

- **20 files, about 156,000 words.** Nine primary files (⭐) treat their subject in full depth, with at least 12,000 words each.
- **State of knowledge:** 29 December 2026, checked against vLLM 0.36.0 and SGLang 1.0.1. Each file names its own reference versions in its header.
- **中文版：** a Simplified Chinese translation for reference is in [`zh-CN/`](zh-CN/README.md), and a print edition is [`zh-CN/vllm_sglang_zh-CN.pdf`](zh-CN/vllm_sglang_zh-CN.pdf). To learn the subject quickly, start with the 50-page Chinese executive overview: [`zh-CN/vllm_sglang_executive_overview_zh-CN.pdf`](zh-CN/vllm_sglang_executive_overview_zh-CN.pdf). The English files are authoritative.

---

## What to Expect

**Mechanisms before settings.** Files explain why something works, derive its cost, and only then list the options. Most files contain calculations with real model and hardware figures that you can repeat for your own case.

**Numbers have different origins,** and the text says which:

| Origin | How it is marked |
|---|---|
| Vendor specifications, source code, documentation, papers | Named, with arXiv IDs or file paths |
| Calculations | Formula and inputs shown |
| Simulations | Stated. The simulator is printed in File 11 §5 |
| Invented scenarios | Labelled "(illustrative)" |

**What this database does not contain:** measurements on our own GPU cluster. Benchmarks depend on model, version, and traffic, so the text gives methods for measuring (File 11) instead of rankings.

---

## Reading Paths

| Goal | Path |
|---|---|
| **New to vLLM** | [01](01_overview_and_landscape.md) → [02](02_transformer_inference_fundamentals.md) → [03](03_paged_attention_and_vllm_memory.md) → [04](04_vllm_scheduler.md) → [07](07_vllm_serving_and_apis.md) |
| **Deep systems** | [03](03_paged_attention_and_vllm_memory.md) → [04](04_vllm_scheduler.md) → [05](05_vllm_distributed_inference.md) → [08](08_sglang_radix_attention.md) → [09](09_sglang_architecture_and_internals.md) → [10](10_attention_kernels_and_hardware.md) |
| **SGLang focus** | [08](08_sglang_radix_attention.md) → [09](09_sglang_architecture_and_internals.md) → [10](10_attention_kernels_and_hardware.md) → [11](11_performance_benchmarking_and_tuning.md) |
| **Performance tuning** | [10](10_attention_kernels_and_hardware.md) → [11](11_performance_benchmarking_and_tuning.md) → [12](12_speculative_decoding.md) → [13](13_long_context_and_memory_optimization.md) |
| **Production deployment** | [07](07_vllm_serving_and_apis.md) → [11](11_performance_benchmarking_and_tuning.md) → [16](16_hardware_backends_and_deployment.md) → [17](17_model_serving_frameworks_comparison.md) → [19](19_production_operations_and_reliability.md) |
| **One evening** | [01](01_overview_and_landscape.md), then the Key Takeaways at the end of Files 03, 04, 08, 11, and 15 |

---

## Table of Contents

### Foundations

**[01 — Overview and Landscape](01_overview_and_landscape.md).** Why inference is a systems problem of its own: the roofline model, the opposite characters of prefill and decoding, and the KV cache as the central resource. The history of both engines, the anatomy of a serving engine, and a timeline of the research.

**[02 — Transformer Inference Fundamentals](02_transformer_inference_fundamentals.md) ⭐.** The model from the perspective of serving: MHA, MQA, GQA, MLA, sliding windows, sparse, linear, and compressed attention, mixture of experts, rotary embeddings, KV layout and quantization, sampling, and weight quantization, with cost formulas and a comparison of the KV of real models.

### vLLM

**[03 — PagedAttention and Memory](03_paged_attention_and_vllm_memory.md) ⭐.** From fragmentation to paging: block tables, the V1 KV cache manager, allocation and eviction, hash-based prefix caching with salts, the hybrid manager for windowed and recurrent layers, preemption by recomputation, offloading, and KV connectors. With a complete memory budget.

**[04 — The Scheduler](04_vllm_scheduler.md) ⭐.** The unified token model of V1, `schedule()` step by step, chunked prefill, the token budget, asynchronous scheduling, preemption, admission control, priorities, and the interaction with speculation, LoRA, multimodal inputs, pipeline parallelism, and disaggregation.

**[05 — Distributed Inference](05_vllm_distributed_inference.md) ⭐.** Tensor, pipeline, data, expert, and context parallelism and what each costs in communication. Wide expert parallelism with dual batch overlap and load balancing, DeepSeek's published deployment, elasticity, and the choice of a topology.

**[06 — Model Execution and Quantization](06_vllm_model_support_and_quantization.md).** Model Runner V2, compilation and CUDA graphs, quantization formats and kernels, KV precision, MoE and MLA execution, weight loading, and how models are supported.

**[07 — Serving and APIs](07_vllm_serving_and_apis.md).** Processes, the OpenAI-compatible API, chat templates, tool calling and reasoning parsers, structured output, metrics, routing between replicas, and security.

### SGLang

**[08 — RadixAttention](08_sglang_radix_attention.md) ⭐.** The radix tree in code, matching, insertion, and eviction, cache-aware scheduling, sessions, the unified cache for hybrid models, HiCache with three storage levels, and structured generation from regular expressions to XGrammar's pushdown automata.

**[09 — Runtime Architecture](09_sglang_architecture_and_internals.md) ⭐.** Replicated schedulers, the overlap scheduler and its future map, admission and retraction, the model runner, CUDA graphs for decoding and prefill, DP attention, disaggregation, reinforcement learning, a step-time budget, and tuning recipes.

### Kernels and Performance

**[10 — Attention Kernels and Hardware](10_attention_kernels_and_hardware.md) ⭐.** How a GPU executes attention: the memory hierarchy, FlashAttention 1 to 4, decode kernels, paged caches, FlashInfer and TRTLLM-gen, kernels for MLA, sparse, and recurrent attention, FP8 and FP4 matrix products, Mega MoE, AMD GPUs, numerics, and profiling.

**[11 — Benchmarking and Tuning](11_performance_benchmarking_and_tuning.md) ⭐.** Metrics, goodput, a four-parameter model of a server, and a complete simulator that you can run. Load curves and the cliff, burstiness, budgets and limits, benchmark tools and protocols, three case studies, capacity planning, and cost per token.

**[12 — Speculative Decoding](12_speculative_decoding.md).** Why the output does not change, the mathematics of acceptance, EAGLE, MTP, n-gram and block-diffusion drafters, trees, behaviour under load, adaptive control, and configuration in both engines.

**[13 — Long Context and Memory](13_long_context_and_memory_optimization.md).** What long contexts really cost, context parallelism, KV quantization, offloading, HiSparse, sparse and linear attention, extension of position encodings, and evaluation of long-context quality.

### Special Workloads and Research

**[14 — Multimodal and Embedding Inference](14_multimodal_and_embedding_inference.md).** The cost of images, video, and audio, encoder caches and encoder disaggregation, security of media inputs, and the serving of embedding and reranking models.

**[15 — Advanced Techniques and Research](15_advanced_features_and_research.md) ⭐.** Prefill-decode disaggregation with a simulation of when it pays and a formula for the ratio, KV-centric architectures, the derivation of latent attention, sparse attention, conditional memory, KV reuse beyond prefixes, scheduling research, reasoning, agents, RL, and how to read systems papers.

### Hardware, Ecosystem, and Operation

**[16 — Hardware](16_hardware_backends_and_deployment.md).** Reading data sheets, NVIDIA generations up to Rubin, racks, AMD, TPU, Trainium, SRAM-based systems, local machines, a comparison by calculation, prices per resource, and a test procedure before buying.

**[17 — Framework Comparison](17_model_serving_frameworks_comparison.md).** vLLM, SGLang, TensorRT-LLM, TGI (in maintenance mode), local engines, and orchestrators. With a table for translating options between vLLM and SGLang.

**[18 — LoRA and Fine-Tuned Models](18_lora_and_finetuned_model_serving.md).** Size and mathematics of adapters, kernels for mixed batches, slots and hit rates, routing, compatibility, and economics.

**[19 — Production Operations](19_production_operations_and_reliability.md).** Probes, quick starts, draining, autoscaling with a simulation, overload, retries, service levels, observability, canaries, hardware failures, a runbook, and a checklist.

**[20 — Economics and Ecosystem](20_business_market_and_ecosystem.md).** The cost structure of tokens, price trends, economics of agents, API or own operation, provider models, the organizations behind both engines, and the work of an inference engineer.

---

## Key Concepts Index

| Concept | Main treatment | Also |
|---|---|---|
| **PagedAttention** | File 03 §2–§3 | File 10 §10 (kernel) |
| **KV cache** | File 01 §4, File 02 §6, File 03 | File 13 §5 (precision), File 15 §8 (KV-centric systems) |
| **Prefix caching (hash-based)** | File 03 §8–§10, §13 | File 04 §20, File 11 §11 |
| **RadixAttention** | File 08 §2–§8 | File 08 §34 (tree or hash table) |
| **Hybrid and unified caches** | File 03 §12, File 08 §15–§17 | File 02 §12 |
| **KV offloading, HiCache** | File 03 §17, File 08 §18–§20 | File 13 |
| **Continuous batching** | File 04 §3, §5 | File 09 §9 |
| **Chunked prefill, token budget** | File 04 §10–§11 | File 11 §9 |
| **Admission, preemption, retraction** | File 04 §14, §16; File 09 §10–§11 | File 11 §10 |
| **Overlap and asynchronous scheduling** | File 04 §13, File 09 §7 | |
| **Tensor parallelism** | File 05 §3–§5 | File 09 §22 |
| **Expert parallelism, MoE** | File 05 §9–§14, File 02 §4 and §21 | File 10 §17, File 15 §21 |
| **Context parallelism** | File 05 §6 | File 13 |
| **DP attention** | File 09 §23 | File 05 §16 |
| **Disaggregation** | File 15 §1–§9 and §20 | File 04 §25, File 03 §18, File 09 §25 |
| **FlashAttention** | File 10 §4–§8 | File 02 §3 |
| **FlashInfer, decode kernels** | File 10 §9–§11 | File 09 §15 |
| **MLA** | File 02 §2.4, File 15 §10 | File 10 §12 |
| **Sparse, linear, compressed attention** | File 02 §12, File 15 §11 | File 10 §13–§14 |
| **Engram, conditional memory** | File 02 §27 | File 15 §12 |
| **Quantization** | File 02 §11, File 06 §5–§7 | File 10 §16 |
| **CUDA graphs** | File 09 §17–§18 | File 06 §4 |
| **Speculative decoding** | File 12 | File 02 §9, File 04 §19 |
| **Structured output** | File 08 §24–§30 | File 07 §6 |
| **Goodput, load curves** | File 11 §3, §6–§7 | File 01 §11 |
| **Capacity and cost** | File 11 §29–§30, File 20 | File 16 §12–§14 |
| **LoRA** | File 18 | File 04 §22 |
| **Agents, reasoning, RL** | File 15 §16–§18 | File 09 §27, File 08 §14 |

---

## Glossary

| Term | Meaning |
|---|---|
| **APC** | Automatic prefix caching in vLLM |
| **Batch-invariant** | Kernels whose results do not depend on the composition of the batch |
| **CTA, SM** | Thread block, and the GPU unit on which it runs |
| **CUDA graph** | A recorded sequence of kernel launches that is replayed at once |
| **DBO** | Dual batch overlap: two half batches alternate computation and communication |
| **DCP, PCP** | Decode and prefill context parallelism |
| **DP attention** | Attention with a separate KV cache per GPU, combined with shared expert layers |
| **DSA** | DeepSeek Sparse Attention, which selects a fixed number of tokens |
| **EAGLE, MTP** | Drafters that use the hidden states of the target model |
| **Engram** | A lookup table of knowledge, addressed by recent tokens |
| **EP, EPLB** | Expert parallelism and its load balancer |
| **FP8, FP4** | 8-bit (E4M3) and 4-bit (E2M1) floating-point formats. NVFP4 and MXFP4 add scales per block |
| **GDN, KDA** | Gated DeltaNet and Kimi Delta Attention, linear attention with a state of fixed size |
| **Goodput** | Requests per second that meet all latency targets |
| **GQA, MQA, MHA** | Attention with grouped, one, or one per head KV heads |
| **HBM, SRAM** | Memory beside the chip, and memory on it |
| **HiCache** | SGLang's hierarchy of GPU, host, and storage cache |
| **HiSparse** | Host-resident KV of which only the selected part moves to the GPU |
| **ITL, TPOT** | Time between tokens, and its mean over a request |
| **KV cache** | Stored keys and values of all earlier tokens |
| **LoRA** | Low-rank adapter on a shared base model |
| **LPU, LPX** | Groq's SRAM-based processor, and NVIDIA's rack built from it |
| **MLA** | Multi-head latent attention with a compressed cache |
| **MoE** | Mixture of experts |
| **NIXL, Mooncake** | Libraries for transferring KV between servers |
| **NVL72** | A rack with 72 GPUs in one NVLink domain |
| **PD disaggregation** | Prefill and decoding on separate servers |
| **Preemption, retraction** | Taking a running request out when memory is full (vLLM's and SGLang's term) |
| **RadixAttention** | SGLang's prefix cache in the form of a radix tree |
| **RDMA** | Direct memory access across the network |
| **Roofline** | Model in which speed is limited by compute or by memory bandwidth |
| **RoPE** | Rotary position embedding |
| **SLO** | Service level objective |
| **TP, PP, DP** | Tensor, pipeline, and data parallelism |
| **TTFT** | Time to first token |
| **XGrammar** | Library for constrained decoding with grammars |

---

## Five Recurring Ideas

1. **Bytes and operations.** Decoding is usually limited by the bytes that a step reads, and prefill by operations. Every optimization reduces one of them, or lets more users share it.
2. **The KV cache is the central object.** It determines how many users fit, what can be reused, and what has to be moved.
3. **Two phases, one compromise.** Prefill and decoding disturb each other. Budgets, chunking, and disaggregation are answers of increasing effort.
4. **Hide waiting behind work.** Overlapping CPU work, communication, and transfers with computation is the pattern behind half of the engines' progress.
5. **Calculate first.** A rough calculation shows what is possible, and the distance between calculation and measurement shows where to look.

---

## Maintenance

`progress.log` records the state of each file and the main corrections of the last revision. If you find an error, check the versions in the header of the file first. Both engines change weekly, and options that are correct today can be gone in three months.
