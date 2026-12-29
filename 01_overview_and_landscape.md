# LLM Inference Engineering — Overview, Problem Space, and Ecosystem

> **Audience:** AI inference engineers who need to reason about LLM serving systems at the level of kernels, schedulers, memory managers, and distributed-systems architecture. This file establishes the problem space and vocabulary that the rest of the database builds on.
>
> **Checked against:** vLLM 0.36.0 (2026-12-25) and SGLang 1.0.1 (2026-12-19). Last revised 2026-12-29.

---

## 1. Why LLM Inference Is a Distinct Systems Problem

Training and inference of large language models look superficially similar — both run transformer forward passes on GPUs — but they are *fundamentally different systems problems*, and conflating them leads to bad engineering decisions.

Training is a **throughput-bound, compute-bound, statically-shaped** workload. You control the batch size, the sequence length is fixed (or padded to a fixed bucket), every sample runs forward *and* backward, and you optimize a single metric: tokens processed per second per dollar. The arithmetic intensity is high because every parameter is touched by a large batch of tokens, so the matrix multiplies are big enough to saturate the tensor cores. Memory is dominated by optimizer states, gradients, and activations for backprop.

Inference, specifically **autoregressive decoding**, breaks almost every one of those assumptions:

1. **It is memory-bandwidth bound, not compute bound, for most realistic batch sizes.** During decoding the model generates one token at a time. Each decode step reads the *entire model weight matrix* from HBM to multiply against a single token's hidden vector (a matrix–vector product, GEMV). The FLOPs are tiny relative to the bytes moved. The GPU's tensor cores sit mostly idle while the memory subsystem is the bottleneck. This single fact drives the entire design of vLLM and SGLang.

2. **The KV cache memory footprint dominates and grows with every generated token.** Unlike training, where activations are transient, inference must *retain* the key and value projections of every previous token so that future tokens can attend to them. This cache grows linearly with sequence length and must persist for the entire lifetime of a request. For long contexts it dwarfs the model weights.

3. **Requests are variable-length and arrive asynchronously.** Users send prompts of wildly different lengths, request different numbers of output tokens, and arrive at unpredictable times. A static batch — the bread and butter of training — wastes enormous amounts of GPU time waiting for the longest sequence in the batch to finish. This creates a genuine *scheduling* problem, closer to an operating system's process scheduler than to a training loop.

4. **You must satisfy two competing SLOs simultaneously.** Inference serving has to hit *latency* targets (a user waiting on a chat response cares about Time To First Token and inter-token latency) *and* *throughput* targets (the operator cares about tokens/second/GPU because that determines cost). These objectives pull in opposite directions: bigger batches improve throughput but worsen per-request latency. Every scheduler decision is a point on this Pareto frontier.

These four properties — memory-bandwidth boundedness, KV-cache-dominated memory, variable-length asynchronous requests, and dual latency/throughput SLOs — are why "just run `model.generate()` in a loop" is catastrophically inefficient in production, and why dedicated inference engines exist.

---

## 2. The Roofline Model for LLM Inference

The roofline model is the single most useful mental tool for an inference engineer. It plots achievable performance (FLOP/s) against **arithmetic intensity** (FLOPs performed per byte moved from memory). A kernel is either *memory-bound* (left of the ridge point, limited by bandwidth) or *compute-bound* (right of the ridge point, limited by peak FLOP/s).

### 2.1 Arithmetic intensity of a single decode step

Consider generating one token with a dense model of `P` parameters in a format using `b` bytes per parameter (BF16 → `b = 2`). To compute the logits for that one token, the model performs roughly `2P` FLOPs (one multiply and one add per parameter — the factor of 2). To do so it must read all `P` parameters from HBM, costing `P·b` bytes.

```
Arithmetic intensity (decode, batch=1)
  ≈ FLOPs / bytes
  = 2P / (P · b)
  = 2 / b
  = 2 / 2  =  1 FLOP/byte    (for BF16)
```

**One FLOP per byte.** That is extraordinarily low. For comparison, an A100's ridge point (where it transitions from memory-bound to compute-bound) is much higher (see below). Therefore a batch-1 decode step is deep in the memory-bound regime: the GPU spends its time waiting on HBM, and the achievable performance is `bandwidth × arithmetic_intensity`, *not* peak FLOP/s.

### 2.2 The ridge point and the break-even batch size

The way out of the memory-bound regime is **batching**. If you process `B` tokens through the same weights in one step, you still read the weights once (`P·b` bytes) but now do `2·B·P` FLOPs. Arithmetic intensity scales with `B`:

```
Arithmetic intensity (decode, batch=B) ≈ 2B / b  ≈ B   (BF16)
```

You become compute-bound once arithmetic intensity exceeds the hardware ridge point, defined as `peak_FLOP/s ÷ peak_bandwidth`:

```
A100 SXM (BF16):  312 TFLOP/s ÷ 2.0 TB/s  ≈ 156 FLOP/byte
```

So you need roughly **156 tokens "in flight" per step** before an A100 becomes compute-bound on the matrix multiplies. Below that batch size you are leaving FLOPs on the table — the tensor cores are underutilized and adding more concurrent requests is essentially *free* in compute terms (it costs only KV cache memory). This is the quantitative justification for continuous batching: pack as many decode tokens into each step as memory allows, because throughput scales nearly linearly with batch size until you approach the ridge point.

For an H100 the numbers shift:

```
H100 SXM5 (BF16):  989 TFLOP/s ÷ 3.35 TB/s  ≈ 295 FLOP/byte
H100 SXM5 (FP8):  1979 TFLOP/s ÷ 3.35 TB/s  ≈ 590 FLOP/byte
```

The ridge point is expressed in FLOP/byte, but what you schedule is tokens. Dividing the ridge by the per-token intensity `2/b` gives the number of tokens per step at which a dense model's weight multiplies stop being bandwidth-bound:

| Accelerator (dense FLOP/s, no sparsity) | Weight format | Peak | Memory bandwidth | Ridge (FLOP/byte) | Break-even tokens/step |
|---|---|---|---|---|---|
| A100 SXM 80 GB | BF16 | 0.312 PF | 2.0 TB/s | 156 | 156 |
| H100 SXM | BF16 | 0.989 PF | 3.35 TB/s | 295 | 295 |
| H100 SXM | FP8 | 1.98 PF | 3.35 TB/s | 590 | 295 |
| H200 SXM | FP8 | 1.98 PF | 4.8 TB/s | 412 | 206 |
| B200 | FP8 | ≈4.5 PF | ≈8 TB/s | ≈562 | ≈281 |
| MI355X | FP8 | ≈5 PF | 8 TB/s | ≈630 | ≈315 |
| Rubin | NVFP4 | 35 PF | 19.2 TB/s | ≈1,820 | ≈456 |

Two readings of this table matter. First, halving the bytes per weight halves the bytes read *and* (on hardware with native support) doubles peak FLOP/s, so the break-even token count barely moves when you change precision. Second, each hardware generation has added compute faster than bandwidth, so the batch needed to use the chip fully keeps growing. Memory capacity and bandwidth, not raw FLOP/s, remain the binding constraints for decode.

Mixture-of-Experts models push the break-even point much further out. A token uses only `k` of `E` experts, so an expert's weights are amortized over `B·k/E` tokens rather than `B`. For DeepSeek-V3 (`k=8`, `E=256`) that factor is 32: a batch that would saturate a dense model leaves each expert with a handful of tokens. This is why large MoE models are served with wide expert parallelism and very large global batches (File 05).

### 2.3 Why this matters for every design decision

Almost every optimization in vLLM and SGLang can be understood as (a) increasing the achievable batch size at fixed memory (PagedAttention, prefix caching, quantized KV cache), (b) reducing bytes moved per token (GQA, MLA, quantization, sparse attention), or (c) changing *when and where* work runs so that each phase uses the hardware efficiently (chunked prefill, disaggregation, speculative decoding, which turns idle decode FLOPs into verified tokens). Keep the roofline in mind and the rest of this database becomes a catalog of moves on a single chessboard.

---

## 3. The Prefill–Decode Duality

A single LLM request has two phases with opposite performance characteristics.

**Prefill (prompt processing):** All input tokens are processed in parallel in a single forward pass. Because there are many tokens, the per-layer operations are matrix–matrix multiplies (GEMM) with high arithmetic intensity. Prefill is **compute-bound**: it saturates the tensor cores and its latency scales with prompt length. Prefill produces the KV cache for the prompt and the first output token.

**Decode (autoregressive generation):** Output tokens are generated one at a time. Each step processes a single new token per sequence, so the per-layer operations are matrix–vector multiplies (GEMV) with arithmetic intensity ≈ 1. Decode is **memory-bandwidth-bound**: it is limited by the rate at which weights and KV cache can be streamed from HBM, and its latency per token is roughly constant regardless of how many tokens have already been generated (modulo the growing KV cache read).

This duality is the source of most scheduling innovation in the field:

- **Head-of-line blocking:** If a long prefill and several decodes share one batch step, the prefill's heavy compute delays the decodes, spiking inter-token latency for everyone. **Chunked prefill** (File 04) breaks prefill into bounded pieces so decodes can interleave.
- **Interference and hardware mismatch:** Prefill wants FLOP/s; decode wants HBM bandwidth and capacity, and each perturbs the other's latency when they share a GPU. **Prefill–decode disaggregation** (Files 04, 15) runs them on separate, separately-tuned pools. Hardware vendors now build for this split: NVIDIA pairs Vera Rubin NVL72 racks with SRAM-based Groq 3 LPX racks for decode, and Google split its eighth-generation TPU into training (8t) and inference (8i) parts (File 16).
- **Batching asymmetry:** Decode benefits enormously from batching (it's memory-bound, so amortizing the weight read across many sequences is pure win); prefill is already compute-bound so batching it has diminishing returns past the ridge point.

---

## 4. KV Cache: The Central Resource

If you remember one formula from this database, make it the KV cache size formula.

```
KV_cache_bytes_per_token = 2 · num_layers · num_kv_heads · head_dim · bytes_per_element
```

The leading `2` is for **K and V** (you cache both the key and value projections). `num_kv_heads` (not `num_query_heads`) is what matters because of Grouped-Query Attention (File 02) — modern models share K/V across query heads to shrink exactly this number.

### 4.1 Worked example: LLaMA-3 70B

LLaMA-3 70B has `num_layers = 80`, `num_kv_heads = 8` (GQA), `head_dim = 128`, BF16 (`bytes = 2`):

```
per_token = 2 · 80 · 8 · 128 · 2  =  327,680 bytes  ≈  320 KB / token
```

At a 100K-token context, a *single request* needs:

```
100,000 · 320 KB  =  32 GB  just for its KV cache
```

That is nearly half of an 80 GB A100/H100 consumed by one long-context request's cache. This is why long context (File 13) is a memory problem first and a compute problem second, and why KV cache reduction techniques (GQA, MLA, quantization, eviction) are among the highest-leverage optimizations available.

### 4.2 Worked example: LLaMA-3 8B

LLaMA-3 8B has `num_layers = 32`, `num_kv_heads = 8`, `head_dim = 128`, BF16:

```
per_token = 2 · 32 · 8 · 128 · 2  =  131,072 bytes  =  128 KB / token
```

At a 4,096-token context: `4096 · 128 KB = 512 MB` per request. After ~16 GB of model weights, an 80 GB GPU has ~64 GB for KV cache → roughly `64 GB / 512 MB ≈ 128` concurrent requests at full context (more in practice, because most requests don't fill the whole context window). The KV cache, not the weights, determines concurrency.

### 4.3 Decode bandwidth cost of the KV cache

Beyond storage, the KV cache must be *read* every decode step (the new query attends to all cached keys/values). For LLaMA-3 70B serving one request at 1,000 tokens of context:

```
KV bytes read per step = 2 · num_kv_heads · head_dim · bytes · context_len · num_layers
                       = 2 · 8 · 128 · 2 · 1000 · 80
                       ≈ 327 MB

At A100 2 TB/s:  327 MB / 2 TB/s  ≈ 164 µs  per decode step  (KV reads alone)
```

This is *on top of* reading the weights, and unlike the weights it is not shared: every sequence in the batch reads its own cache. As context grows, KV reads come to dominate decode latency. That pressure explains the current generation of sparse-attention models. DeepSeek Sparse Attention (DSA), introduced with DeepSeek-V3.2 and used by later DeepSeek and GLM-5 models, selects a bounded top-k set of cached positions per query so that the expensive part of the read stops growing with context (Files 13, 15).

---

## 5. vLLM: Origin and Significance

**vLLM** originated at UC Berkeley's Sky Computing Lab in 2023, led by Woosuk Kwon and Zhuohan Li with Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. Its foundational contribution is **PagedAttention**, published at SOSP 2023 as *"Efficient Memory Management for Large Language Model Serving with PagedAttention"* (arXiv 2309.06180). The idea is borrowed from operating-system virtual memory: the KV cache need not be contiguous. It can be split into fixed-size *blocks* mapped through a per-sequence *block table*, which removes external fragmentation and confines internal fragmentation to the last block. The paper measured that earlier systems used only 20.4–38.2% of their KV memory for actual token state. File 03 covers this in detail.

vLLM was open-sourced in June 2023 and became the most widely deployed open-source serving engine. Three later events shaped the current project:

- **The V1 rewrite.** Through 2025 the original engine ("V0") was replaced by an architecture built around an isolated `EngineCore` process, a single token-budget scheduler, and a hybrid KV cache manager. V0 is gone. In 2026 the GPU worker was rewritten too, as "Model Runner V2", with asynchronous scheduling as the normal mode of operation. Any article that mentions `BlockSpaceManager`, `--swap-space`, or `--num-scheduler-steps` describes software that no longer exists.
- **Foundation governance.** vLLM became a hosted project of the **PyTorch Foundation** (part of the Linux Foundation) on 7 May 2025. It is Apache-2.0 licensed, and its README counts more than 2,000 contributors.
- **Commercialization.** Core maintainers founded **Inferact**, announced on 22 January 2026 with a $150 million seed round. The open-source project remains under the foundation.

Releases now arrive about every two weeks. The design priorities are broad model and hardware support (200+ architectures; NVIDIA, AMD, and Intel GPUs, CPUs, and plugins for TPU, Gaudi, Ascend, and others), production robustness, and fast integration of new techniques.

---

---

## 6. SGLang: Origin and Significance

**SGLang** ("Structured Generation Language") came out of UC Berkeley, Stanford, and LMSYS in late 2023, led by Lianmin Zheng, Liangsheng Yin, Ying Sheng, and collaborators. The system paper is *"SGLang: Efficient Execution of Structured Language Model Programs"* (arXiv 2312.07104, NeurIPS 2024). Its signature innovation is **RadixAttention** (File 08): automatic KV reuse across requests through a radix tree keyed on token sequences, with cache-aware scheduling on top. The paper also introduced a frontend language (`gen`, `select`, `fork`, `join`) for multi-call LLM programs. The language still ships, but almost all production use today goes through the OpenAI-compatible server, and the runtime (SRT) is what the project is known for.

SGLang tends to ship systems work for the newest large models early: the zero-overhead (overlap) scheduler in late 2024, large-scale expert parallelism for DeepSeek in May 2025, hierarchical KV caching (HiCache), and unified memory for hybrid-attention models. Version **1.0.0** shipped on 1 December 2026. The 1.0 README describes an engine for language, vision-language, *and* diffusion models, "optimized for agentic workloads, large-scale serving, and RL rollouts".

The project is hosted by **LMSYS**, a non-profit, under Apache 2.0. Its commercial counterpart is **RadixArk**, founded by Ying Sheng and Banghua Zhu, which announced a $100 million seed round in May 2026.

---

---

## 7. The Broader Inference Ecosystem

vLLM and SGLang dominate open-source GPU serving, but they live in a crowded ecosystem (File 17 compares the server-class engines in depth).

- **TensorRT-LLM (NVIDIA):** Now fully open source on GitHub. The original ahead-of-time compilation flow is gone: release 1.3 (November 2026) removed the TensorRT backend, and `trtllm-build` with it, leaving a PyTorch-native engine. It is often first with kernels for new NVIDIA hardware, and many of those kernels reach vLLM and SGLang through FlashInfer.
- **TGI (Hugging Face):** Historically important, but in **maintenance mode** since December 2025. Hugging Face's own documentation points new deployments to vLLM and SGLang.
- **llama.cpp and Ollama:** The reference stack for local and edge inference, with GGUF quantization and CPU, Metal, CUDA, and Vulkan backends. llama.cpp's server does support continuous batching, but neither targets high-concurrency multi-tenant serving.
- **MLC-LLM:** TVM-based compilation to CUDA, ROCm, Metal, Vulkan, and WebGPU. The same group's **XGrammar** is the default structured-output engine in both vLLM and SGLang.
- **LMDeploy (Shanghai AI Lab), DeepSpeed-MII (Microsoft), Xinference, OpenLLM:** Smaller communities or packaging layers. MII's development pace has been low since 2024.
- **Shared kernel libraries:** FlashInfer, FlashAttention, DeepGEMM, DeepEP, FlashMLA, and AMD's AITER supply the fast paths that several engines share.

A second layer has matured *above* the engines. **NVIDIA Dynamo**, **llm-d** (a CNCF sandbox project since March 2026), **AIBrix**, the vLLM **production-stack**, and SGLang's own **sgl-router** handle cluster-level concerns: cache-aware routing, prefill/decode pool management, KV transfer, and autoscaling. NVIDIA's older **Triton Inference Server** is a general model server, unrelated to OpenAI's **Triton** kernel language, which this database mentions far more often.

A useful taxonomy: **server-class engines** (vLLM, SGLang, TensorRT-LLM, LMDeploy), **portability stacks** (MLC-LLM), **local runtimes** (llama.cpp, Ollama, MLX), and **cluster orchestration** (Dynamo, llm-d, AIBrix). This database focuses on the first category.

---

---

## 8. Market Context: Why Inference Efficiency Is the Whole Game

- **Inference dominates lifetime compute cost for a successful model.** A model is trained once and served continuously. Commonly quoted industry estimates put inference at 80–90% of lifetime compute for production models; treat that as an order-of-magnitude figure, since operators rarely publish the split. The implication holds regardless: a 20% throughput gain in the engine is close to a 20% cut in the largest cost line.
- **Agentic workloads changed the shape of demand.** A coding agent issues dozens to hundreds of calls that share a long, growing prefix. Prefix-cache hit rate, not raw prefill speed, now drives cost for that traffic, and API price lists show it. DeepSeek's December 2026 list price for V4.1-Flash is $0.30 per million uncached input tokens at peak but $0.006 for cached ones, a 50× difference.
- **Prices fall, but not because GPUs got cheap.** Rental indices in December 2026 put an H100 at roughly $2.7–3.2 per hour, H200 at about $5, B200 at about $8.5, and B300 above $10. Cost per token keeps dropping mainly because of better software, sparser models, lower precision, and more throughput per GPU.
- **The provider market** builds on these engines. Together AI, Fireworks AI, Baseten, Modal, and many others serve open-weight models on vLLM, SGLang, or derived stacks. Groq and Cerebras compete with specialized hardware; NVIDIA licensed Groq's technology in December 2025 and now sells it as Groq 3 LPX.
- **For anyone building on open-weight models, the engine is the cost structure.** File 20 works through the economics.

---

---

## 9. How This Database Is Organized

The remaining files drill into each layer of the stack:

- **Foundations:** File 02 (transformer internals for inference — attention variants, MoE, positional encoding, KV layout, sampling, quantization fundamentals).
- **vLLM internals:** File 03 (PagedAttention & memory), File 04 (scheduler & continuous batching), File 05 (distributed inference — TP/PP/EP/SP), File 06 (model execution & quantization), File 07 (serving & APIs).
- **SGLang internals:** File 08 (RadixAttention & XGrammar), File 09 (runtime architecture).
- **Kernels & hardware:** File 10 (FlashAttention, CUDA, hardware backends), File 16 (NVIDIA/AMD/Intel/edge hardware).
- **Performance:** File 11 (benchmarking & tuning), File 12 (speculative decoding), File 13 (long context), File 15 (disaggregation, MoE optimization, research frontiers).
- **Applications & ops:** File 14 (multimodal & embeddings), File 17 (framework comparison), File 18 (LoRA serving), File 19 (production operations), File 20 (business & ecosystem).

Read the roofline section (§2) and the KV cache section (§4) of this file until they are second nature. Everything else is an elaboration of the tension they describe: a memory-bandwidth-bound, KV-cache-hungry, variable-length workload that must be scheduled to satisfy latency and throughput at once.

---

## 10. A Brief Timeline of LLM Inference Systems Research

- **2017–2019.** The Transformer (Vaswani et al. 2017) establishes the architecture. Shazeer's Multi-Query Attention (2019) is the first widely cited paper to treat the KV cache read as the decode bottleneck.
- **2022.** **Orca** (Yu et al., OSDI 2022) introduces *iteration-level scheduling* and *selective batching*, the seed of continuous batching. **FlashAttention** (Dao et al.) makes attention IO-aware and stops materializing the `O(n²)` score matrix.
- **2023.** **PagedAttention** (SOSP 2023) brings virtual-memory ideas to the KV cache and reports 2–4× higher throughput than contemporary systems at equal latency. The same year sees GQA, speculative decoding (Leviathan et al.), GPTQ/AWQ/SmoothQuant, and FlashAttention-2.
- **2024.** SGLang's **RadixAttention**, chunked prefill (Sarathi-Serve), and prefill–decode disaggregation (DistServe, Splitwise, Mooncake) attack prefix reuse and phase interference. **XGrammar** makes constrained decoding nearly free. DeepSeek-V2 introduces MLA and DeepSeek-V3 ships MTP and FP8 weights. FlashAttention-3 exploits Hopper.
- **2025.** DeepSeek publishes its serving stack (FlashMLA, DeepEP, DeepGEMM, EPLB) and reports running expert parallelism across 32 prefill GPUs and 144 decode GPUs. vLLM completes the V1 migration, SGLang reproduces large-scale EP, and reasoning models make decode-heavy traffic normal. DeepSeek-V3.2 introduces sparse attention (DSA). Hybrid models (Qwen3-Next, Kimi Linear, Nemotron-H) mix linear and full attention and break the assumption that every layer has the same kind of cache.
- **2026.** Asynchronous scheduling becomes the default in both engines. KV caches span GPU, host, and shared storage as a matter of course. Block-parallel drafters such as DFlash join EAGLE-3 and MTP for speculative decoding. FP4 formats (NVFP4, MXFP4) move from weights into the KV cache. Models add conditional memory (Engram tables) that engines must place and prefetch. Vera Rubin, MI455X, and TPU 8i reach the market, and both engine teams found companies.

The throughline: each advance (a) reduces bytes moved, (b) increases the achievable batch at fixed memory, or (c) reorganizes *when* and *where* work happens so the hardware stays in its efficient regime. The roofline (§2) frames all three.

---

---

## 11. The Throughput–Latency Pareto Frontier

The defining operational tension deserves its own treatment because every tuning decision (File 11) lives on this frontier.

Consider sweeping the batch size on a fixed deployment:

- **At small batch** (few concurrent requests): each request enjoys low **TPOT** (Time Per Output Token) because the decode step is short and the memory bandwidth is shared among few sequences. But **throughput** (tokens/sec/GPU) is poor — you are deep in the memory-bound regime, weights are re-read for almost no work, and most of the GPU's FLOP capacity is wasted.
- **As batch grows:** throughput rises nearly linearly (the fixed weight-read cost is amortized across more sequences) while TPOT rises slowly at first — adding sequences is "free" in compute until you approach the ridge point. This is the sweet spot the scheduler chases.
- **At large batch** (approaching KV-memory or ridge-point limits): throughput saturates (you become compute-bound, or you run out of KV cache and start preempting), and TPOT degrades sharply as each sequence now competes for bandwidth and compute. **TTFT** (Time To First Token) also suffers because new requests queue behind a saturated batch.

The operator does not actually want to maximize throughput *or* minimize latency in isolation — they want to maximize **goodput**: the request rate served *while meeting latency SLOs* (e.g. P95 TTFT < 2 s and P99 TPOT < 100 ms). Goodput is the business-relevant metric because latency violations mean failed requests regardless of raw token throughput. Much of the sophistication in vLLM's and SGLang's schedulers (Files 04, 09) — chunked prefill, priority policies, preemption choices, disaggregation — exists to push the goodput frontier outward: to serve more requests per GPU without breaching the latency budget. File 11 makes this quantitative with latency-under-load curves and the tuning knobs that shift them.

A useful intuition: training optimization is a *scalar* problem (maximize tokens/sec); inference optimization is a *constrained, multi-objective* problem (maximize goodput subject to latency SLOs under a stochastic, variable-length request stream). That difference is why inference serving is a genuine systems discipline and not merely "training, but forward-only."

---

## 12. The Anatomy of a Serving Engine

Every serious inference engine has the layers below, under different names. The rest of the database is organized around them.

1. **API / frontend.** Accepts requests (OpenAI-compatible and Anthropic-compatible HTTP, gRPC, or an offline API), applies chat templates, tokenizes, preprocesses images and audio, and streams output. File 07 (vLLM), Files 08–09 (SGLang).
2. **Scheduler.** Decides each iteration which requests run and how many tokens each receives, admits new requests, and preempts under memory pressure. Files 04 and 09.
3. **KV cache manager.** Allocates and frees blocks or pages, finds reusable prefixes, handles several cache types in one model (full, sliding-window, recurrent state), and moves data to host memory or remote storage. Files 03 and 08.
4. **Model executor / runner.** Turns the scheduler's decision into packed GPU tensors, runs the forward pass, samples, and returns token IDs. In both engines it now overlaps with the scheduler: the CPU plans step N+1 while the GPU runs step N. Files 06 and 09.
5. **Kernels.** Attention (FlashAttention, FlashInfer/TRTLLM-gen, FlashMLA, Triton), quantized GEMMs, grouped GEMMs for MoE, sampling, CUDA graphs. File 10.
6. **Distributed runtime.** Tensor, pipeline, expert, data, and context parallelism, and the collectives under them. File 05.
7. **Cluster and operations.** Routing, disaggregation, autoscaling, metrics, rollout, LoRA and multi-model serving. Files 07, 15, 18, 19.

The two engines differ most in layers 2–3. SGLang organizes its cache as an explicit radix tree and schedules prefill and decode as distinct batches by default. vLLM organizes its cache as a hash table of blocks and has no prefill or decode phase in the scheduler at all, only tokens still to be computed. In layers 4–6 they have converged, often on the same kernels.

---

## 13. How to Read This Database

This is a reference, not a tutorial, but it rewards a deliberate path. A reader new to serving should start with this file (especially §§2 and 4), then File 02 for the architecture-as-cost-model lens, then File 03 (PagedAttention) and File 04 (the scheduler) to see how the two central resources — KV memory and GPU time — are managed. From there, the SGLang pair (Files 08–09), the kernels-and-hardware file (10), and the performance file (11) form the systems core. The remaining files are deep dives that can be read in any order as needs arise: distributed inference (05), quantization and model support (06), serving APIs (07), speculative decoding (12), long context (13), multimodal (14), research frontiers (15), hardware (16), framework comparison (17), LoRA (18), operations (19), and business/ecosystem (20). The README provides curated reading paths for specific goals.

Throughout, the same small set of cost models recurs — the roofline, the KV-cache formula, the prefill/decode duality, the throughput–latency frontier. They are introduced here precisely because they are the load-bearing intuitions. An engineer who can apply them fluently will find that the engines' design choices, far from arbitrary, are nearly forced by the physics of memory bandwidth and the economics of GPU time.
