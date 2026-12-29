# vLLM Model Execution — Model Runner, Quantization, Weight Loading, and Model Support

> **Scope:** This file follows a scheduling decision into the GPU worker: how a batch is assembled, how the forward pass is compiled and fused, how quantized weights are executed, how checkpoints are loaded, and how new model architectures are supported.
>
> **Checked against:** vLLM 0.36.0 source and documentation. Last revised 2026-12-29.

---

## 1. From Decision to Tokens

The scheduler (File 04) produces a map from requests to token counts. Turning it into tokens passes through these layers:

```
EngineCore.step()
  └─ Scheduler.schedule()                       → SchedulerOutput
  └─ Executor.execute_model(output)             broadcast to all workers
       └─ Worker (one process per GPU)
            └─ Model Runner V2
                 1. update persistent state      new requests, new block IDs
                 2. build the input batch        tokens, positions, block tables
                 3. forward pass                 compiled model, CUDA graph
                 4. sample                       logits → token IDs, on the GPU
                 5. copy results to the CPU      asynchronously
  └─ Scheduler.update_from_output()
```

The runner is `vllm/v1/worker/gpu/model_runner.py`, known as **Model Runner V2** (MRV2). It replaced the runner that shipped with the first V1 releases, which has been removed. Its design explains much of vLLM's current performance, so we start there.

---

## 2. Model Runner V2

### 2.1 Persistent state, separate from inputs

Consecutive steps are nearly identical: the same requests, one more token each. Rebuilding every tensor in Python each step is a waste. The first V1 runner therefore kept a persistent batch and used it *directly* as model input. That forced state into batch order. Whenever a request joined or left, rows had to be moved, and a second copy of every request's state was needed for safety.

MRV2 separates the two:

- **State tables** live mostly on the GPU. Each has a fixed number of rows (1,024 by default), and a request keeps the *same row* from admission to completion.
- **Input tensors** are gathered from the tables every step, in whatever order the attention backend wants, by small GPU kernels.

A preempted request gives up its row, and when it returns it is treated as new. There is no reordering and no backup copy.

### 2.2 The GPU is a queue

MRV2 assumes asynchronous scheduling (File 04 §13). The CPU only *enqueues* work on a CUDA stream and never waits for a value. That rule has practical consequences:

- **Token IDs stay on the GPU.** The input of step N+1 is gathered from the output of step N in device memory.
- **Positions and lengths are computed on the GPU** where they depend on how many speculative tokens were accepted, which the CPU does not know yet.
- **No shared buffers.** If the CPU overwrites a pinned buffer while the GPU is still copying from it, inputs are corrupted silently. The old runner guarded such regions with a barrier. MRV2 copies into a temporary pinned buffer instead, so that nothing is ever shared.

### 2.3 Sending differences

For large tables such as block tables, a full copy per step would be expensive. `StagedWriteTensor` collects the changes on the CPU, packs them into one contiguous buffer, copies it once, and applies them with one kernel. A step in which three requests received a new block transfers a few dozen bytes.

### 2.4 The sampler

Sampling also runs on the GPU without a round trip. The order is: logit bias, penalties, and bad words; temperature; min-p, top-k, and top-p; then the draw by the **Gumbel-max** method, `argmax(logits + noise)`. The noise comes from a counter-based generator keyed by the request's seed and position, so a seeded request gives the same draw whatever batch it runs in. Log-probabilities are computed only for the top entries that were requested, without ever materializing a normalized distribution over the full vocabulary for every row.

---

## 3. The Input Batch

The forward pass receives two model inputs and one bundle of metadata.

| Tensor | Shape | Content |
|---|---|---|
| `input_ids` | `[tokens]` | All tokens of all requests in the step, concatenated |
| `positions` | `[tokens]` | Absolute position of each token |

The metadata, one bundle per attention backend and KV cache group, describes the ragged structure: which tokens belong to which request, how many tokens each has in its cache, the block table rows, and the **slot mapping**, the physical position where each token's new K and V must be written.

There is no batch dimension and no padding in principle. When a CUDA graph is used, the token count is rounded up to the next captured size, and the extra rows write to the null block.

The metadata is placed in a **forward context**, a thread-local object that attention layers read, rather than being passed through every function of the model. Model code thus stays close to the published reference implementation: it calls attention on Q, K, and V and knows nothing about paging.

---

## 4. Compilation and CUDA Graphs

### 4.1 Optimization levels

| Level | What it does | Use |
|---|---|---|
| `-O0` | No compilation, no graphs | Development, debugging |
| `-O1` | `torch.compile`, quick fusions, piecewise CUDA graphs | Fast startup |
| `-O2` (default) | More fusions, full and piecewise graphs | Production |
| `-O3` | Currently the same as `-O2` | Reserved |

Individual options override the level.

### 4.2 `torch.compile` in vLLM

vLLM captures the model with TorchDynamo into a graph whose token count is symbolic, splits it at attention operations, and compiles the pieces. Two things are gained. General kernel fusion by Inductor is one. The more valuable one is **custom passes**, which recognize sequences of operations and replace them with hand-written fused kernels, without any change in the model code.

Compiled artifacts are cached in `VLLM_CACHE_ROOT`, keyed by model, configuration, and versions. Keep that directory across restarts, and start one instance first to fill it when you deploy many.

### 4.3 Fusions worth knowing

| Fusion | What disappears | Reported effect |
|---|---|---|
| All-reduce + RMSNorm (+ residual add) | A kernel launch and two memory round trips at each of the 2 all-reduces per layer | 5–20% end to end at small batches with TP |
| RMSNorm + quantization | A pass that only converts to FP8 | 1–4% |
| SiLU + multiply + quantization | The same, in the FFN | 1–4% |
| Attention + output quantization | The same, after attention | 3–7%; needs the full graph; off by default |
| Q/K norm + RoPE | Two small kernels | 2–3%; off by default |

The effects are largest at small token counts, where launch overhead dominates.

### 4.4 Graph modes

A CUDA graph records the kernel launches of a forward pass and replays them with one call. vLLM captures graphs for a set of sizes at startup. `FULL` graphs cover the entire forward pass, including attention, and need uniform shapes, which decode has. `PIECEWISE` graphs cover everything between attention operations, which run normally, so they also work for mixed batches. The default, `FULL_AND_PIECEWISE`, uses the first when it can and otherwise the second. Very large prefill steps run without graphs, since launch overhead does not matter there. File 09 explains the mechanism.

---

## 5. Quantization: the Landscape

### 5.1 Two questions

Every scheme is described by two numbers: how weights are stored (`W`) and how activations enter the multiplication (`A`).

| Scheme | Weights | Activations | Strength | Hardware |
|---|---|---|---|---|
| FP8 | FP8 | FP8 | 2× compute and bandwidth against BF16; nearly lossless | Hopper, Ada, Blackwell and newer |
| W4A16 | INT4 or FP4 | BF16 | 4× smaller weights; compute unchanged | Any |
| W4A8 | INT4 | INT8 or FP8 | Small weights and faster compute | Hopper and newer |
| W4A4 (NVFP4, MXFP4) | FP4 | FP4 | 4× compute and bandwidth | Blackwell, Rubin, recent AMD |
| W8A8 INT8 | INT8 | INT8 | For GPUs without FP8 | Ampere, CPUs |

### 5.2 Where checkpoints come from

vLLM reads the scheme from the checkpoint's configuration. No flag is needed for a pre-quantized model.

- **Published by the lab.** Increasingly the reference itself: DeepSeek in FP8 or mixed FP4 and FP8, gpt-oss in MXFP4, Kimi K2.5 and later in INT4 or MXFP4.
- **LLM Compressor**, a project under the vLLM organization, writes the `compressed-tensors` format and covers all schemes in the table.
- **NVIDIA ModelOpt**, for FP8 and NVFP4.
- **AWQ and GPTQ** checkpoints from older tools still load. **AMD Quark** and **Intel Neural Compressor** are supported for their platforms. **TorchAO** support is deprecated, and **GGUF** needs the `vllm-gguf-plugin`.
- **Online quantization:** `--quantization fp8` converts a BF16 checkpoint while loading, with dynamic activation scales and no calibration. It is the quickest way to test FP8.

### 5.3 Mixed precision is normal

A model is rarely quantized uniformly. The LM head, embeddings, routers, and often attention stay at higher precision, while FFN or expert weights carry the savings. The checkpoint lists the exceptions by layer name. If a quantized model gives poor results, compare that list with the reference model's first.

---

## 6. Quantization: the Kernels

The same checkpoint can be executed by different kernels, and the choice is visible in the startup log.

| Kernel family | Schemes | Notes |
|---|---|---|
| **Marlin** | W4A16, FP8 weights with BF16 compute | Repacks weights at load time; mature; always uses 16-bit activations |
| **Humming** | Most combinations, including W4A8 and FP4 | Generated just in time for the requested types |
| **CUTLASS** | FP8, NVFP4 | NVIDIA templates; dense and grouped |
| **DeepGEMM** | FP8 block-scaled, FP4 MoE | From DeepSeek; experts |
| **TRTLLM-gen, FlashInfer** | FP8, NVFP4, MXFP4 | From NVIDIA; Blackwell and newer |
| **Triton** | BF16, FP8 | Portable fallback |
| **AITER, Composable Kernel** | FP8, MXFP4 | AMD |

`--linear-backend` and `--moe-backend` override the automatic selection.

### 6.1 Silent fallbacks

If no kernel on your GPU can run the requested *activation* format, vLLM by default falls back to a weight-only kernel. An NVFP4 W4A4 checkpoint on an H100 runs as W4A16. The output is correct, often even slightly more accurate, but the compute speedup is missing. The log contains a line such as:

```
MarlinExperts runs QuantKey(...) activations as unquantized.
Set VLLM_STRICT_QUANT_SCHEME=1 to forbid this fallback.
```

Set the variable in performance tests, so that you never compare two schemes that secretly ran the same kernel.

### 6.2 What speedup to expect

Two ceilings apply, one for each phase.

- **Decode at small batches** is limited by reading weights. Going from BF16 to FP8 halves that part, and FP4 halves it again. The rest of the step (KV reads, communication, launches) does not shrink.
- **Prefill and large batches** are limited by compute. FP8 doubles the rate on Hopper. FP4 doubles it again on Blackwell. W4A16 changes nothing here and can cost a few percent for unpacking.

A worked case with LLaMA-3 70B on four H100s, 200 requests with 2K tokens each, using the numbers of File 04 §11: weights take 10.4 ms per step in BF16 and 5.2 ms in FP8, KV reads take 9.6 ms, and fixed costs 3 ms. The decode step falls from 23 to 18 ms, a gain of 28% rather than 100%. Add an FP8 KV cache, and it falls to 13 ms, a total gain of 77%. *Measure the whole step and find the largest term before you choose a format.*

### 6.3 Memory arithmetic

Formats differ from their nominal bit count, because scales and zero points take space too:

| Format | Bits per weight, including scales | 70B dense | 671B MoE (experts only quantized) |
|---|---|---|---|
| BF16 | 16 | 140 GB | 1,342 GB |
| FP8, per-channel scales | 8.0 | 70 GB | ≈ 680 GB |
| INT4, groups of 128, FP16 scale | 4.1 | 36 GB | ≈ 350 GB |
| NVFP4, blocks of 16, FP8 scale | 4.5 | 39 GB | ≈ 385 GB |
| MXFP4, blocks of 32, 8-bit exponent | 4.25 | 37 GB | ≈ 365 GB |

In real checkpoints the total is a little higher, because embeddings, the LM head, routers, and norms stay in 16 bits. For the 70B model those add about 4 GB. For small models with large vocabularies the exceptions matter much more: a 1B model with 256K tokens and `d_model = 1,152` has 0.6 GB in its embedding table alone, so "4-bit" quantization of the rest shrinks the model by far less than a factor of four.

The memory freed goes to the KV cache. Moving the 70B model on four H100s from FP8 to INT4 frees 8.5 GB per GPU, which holds about 100,000 more tokens. Compare this with quantizing the KV cache to FP8, which adds 700,000 tokens for the same deployment (File 03 §15). For dense models at high concurrency, cache precision is often the better place to start.

### 6.4 Quality checks

FP8 is close to lossless for most models. INT4 and FP4 weights cost a little on general benchmarks and more on the hardest reasoning and coding tasks. Test on *your* task with enough samples to see a difference of one or two percent, look at long outputs, where small errors have time to accumulate, and test tool calls and structured output, where one wrong token breaks everything.

---

## 7. KV Cache Precision

The KV cache has its own dtype, `--kv-cache-dtype`, independent of the weights:

- `auto`: the model's activation type, normally BF16. Some DSA models default to FP8.
- `fp8` (= `fp8_e4m3`) and `fp8_e5m2`: half the size. Scales come from the checkpoint if it was calibrated, per tensor or per head, and otherwise default to 1.0.
- `nvfp4_swa_fp8` and variants: full-attention layers in FP4, sliding-window layers in FP8.

Sensitive layers can be excluded with `--kv-cache-dtype-skip-layers`, by index or by type.

With an FP8 cache, older kernels converted values back to BF16 before attention, so that only memory and bandwidth were saved. Recent FlashAttention kernels multiply in FP8 as well. Which path is used depends on the backend, as shown in the log.

---

## 8. MoE Execution

### 8.1 A modular pipeline

An MoE layer consists of stages: route, optionally send tokens to other GPUs, run experts, send results back, and combine. vLLM builds it from interchangeable parts. A **prepare/finalize** object handles communication (File 05 §12), and an **experts** object runs the grouped GEMM. The runner selects a compatible pair for the hardware, quantization, and parallel layout. *Megakernels* that do everything in one GPU kernel replace both.

### 8.2 The grouped GEMM

Tokens arrive in arbitrary order, each with `k` experts. The kernel sorts token-expert pairs by expert, pads each group to a block size, and processes all groups in one launch, where every thread block works on one tile of one expert. Two input formats exist: *contiguous* (all groups packed, sizes vary, good for prefill) and *batched* or *masked* (a fixed area per expert, partly empty, which suits CUDA graphs and decode).

### 8.3 Offloading experts

If experts do not fit, some can stay in host memory. *Expert substitution* replaces a missing expert temporarily with a similar one that is on the GPU, and SGLang has *paged experts*. These methods trade quality or speed for capacity and are meant for small machines.

---

## 9. MLA and Sparse Attention

For DeepSeek-style models, the attention module works on latents. vLLM absorbs `W_UK` into the query projection and `W_UV` into the output path (File 02 §2.4), and the cache stores the 512 latent values and 32 rotary ones per token.

Prefill and decode use different kernels. With thousands of query tokens, it is faster to expand K and V once and run ordinary attention. With one query token, attention in latent space reads far less. Backends such as `FLASHINFER_MLA` and `FLASHMLA` implement the latter, and a wrapper chooses per step.

Models with DSA add an *indexer*, its own small cache, and a top-k selection ahead of attention. The corresponding backends have `SPARSE` in their names. **IndexCache** lets several layers share one selection. File 15 covers the mathematics, and File 10 the kernels.

---

## 10. Speculative Decoding in the Runner

The runner owns the drafter: a separate model, MTP layers, an EAGLE head, or an n-gram table. After each target step it proposes tokens for the next, and those are verified together with the next real token. Everything stays on the GPU, and where shapes allow, the draft steps are captured in a CUDA graph.

Configuration is one JSON object:

```
vllm serve <model> --speculative-config '{"method": "eagle3", "model": "<draft>", "num_speculative_tokens": 3}'
```

The older separate flags (`--speculative-model`, `--num-speculative-tokens`) are gone. File 12 has the methods and guidance on when they help.

---

## 11. Loading Weights

### 11.1 The normal path

1. Read `config.json`, and find the model class.
2. Create the model with empty parameters, sharded for this rank's TP, PP, and EP position.
3. Iterate over the checkpoint's tensors. Each layer's loader copies its slice, fuses Q, K, and V, stacks experts, and skips what belongs elsewhere.
4. Let each quantization method post-process its weights, for example by repacking for Marlin.

### 11.2 Load formats

| `--load-format` | Use |
|---|---|
| `auto`, `safetensors` | Default |
| `runai_streamer` | Parallel streaming from object storage or fast disks |
| `fastsafetensors`, `instanttensor` | Direct loading to GPU memory from NVMe or RDMA storage |
| `sharded_state` | One pre-sharded file per rank |
| `tensorizer` | Serialized with CoreWeave's Tensorizer |
| `modelexpress`, `model_share`, `ipc_cache` | From a peer, a shared cache, or another process on the host |
| `dummy` | Random weights, for performance tests |

`dummy` is underrated. It allows you to test a layout, memory use, and speed of a 1T model without downloading a terabyte.

### 11.3 Sleep mode and weight updates

For reinforcement learning and for sharing GPUs between models, a running engine can release memory without exiting. **Sleep level 1** moves the weights to host memory and drops the KV cache. **Level 2** drops both, when new weights will be sent anyway. Waking up takes seconds rather than minutes, since compilation results and CUDA graphs survive. A weight-transfer interface accepts new weights from a trainer over NCCL, RDMA, or shared memory.

---

## 12. Model Support

### 12.1 The registry

`config.json` names an architecture, for example `Qwen3MoeForCausalLM`. A registry maps it to a class in `vllm/model_executor/models/` or, for newer large models, a package in `vllm/models/`. More than 200 architectures are registered: dense and MoE decoders, hybrid and recurrent models, vision-language, audio, and omni models, embedding and reranking models, OCR models, and first block-diffusion language models.

### 12.2 The Transformers backend

If no native implementation exists, vLLM can run the model code from Hugging Face Transformers and replace its attention and linear layers with its own. The documentation states that performance should match a dedicated implementation for compatible models. Use `--model-impl transformers` to force it. This is often the way to serve a new architecture on the day of its release. Models with unusual caches or custom kernels still need a native version.

### 12.3 What a native model implements

A model class defines its layers with vLLM's parallel building blocks, a `forward()` that takes token IDs or embeddings and positions, and a method to load weights. It declares capabilities through interfaces: `SupportsLoRA`, `SupportsMultiModal`, `SupportsPP`, and others. The forward function contains no cache handling and no communication code. Those live in the layers.

### 12.4 Plugins

Models, hardware platforms, KV connectors, and load formats can be registered from outside the repository through Python entry points. Hardware vendors use this for TPUs, Gaudi, Ascend, Spyre, and others, and companies use it for private models. A plugin follows vLLM's internal interfaces, which are not frozen, so pin versions.

---

## 13. Multimodal Models

Image, video, and audio inputs are preprocessed in the API server process and sent to the engine through shared memory. The worker runs the encoder for the items selected by the scheduler, caches the embeddings, and inserts them at the placeholder positions. With `--mm-encoder-tp-mode data` the encoder runs data-parallel over the TP group instead of being split, which the documentation reports as about 10% faster at TP=8 and more for some encoders, since encoders are small and all-reduces hurt them. File 14 covers this area.

---

## 14. LoRA in the Model Layer

Parallel layers are wrapped so that they add `B(Ax)` for each token's adapter. Adapters sit in fixed GPU slots (`--max-loras`), and an index tensor maps each token to its slot, so one batch can mix adapters. File 18 explains the kernels and their cost.

---

## 15. Choosing a Configuration

| Situation | Suggestion |
|---|---|
| New model, first contact | Defaults; the lab's own low-precision checkpoint if there is one |
| H100/H200, dense model | FP8 weights; add an FP8 KV cache if memory is the limit |
| B200/B300, MoE model | NVFP4 or MXFP4 experts with FP8 attention |
| A100 or older | W4A16 (AWQ- or GPTQ-style), or INT8 W8A8 for prefill-heavy work |
| Quality regression suspected | BF16 as the reference; then change weights, activations, and KV dtype one by one |
| Startup too slow | Persist the compile cache; faster load format; `-O1` while developing |
| Performance test of a layout | `--load-format dummy`, `VLLM_STRICT_QUANT_SCHEME=1` |

---

## 16. Pitfalls

- **Trusting the scheme name.** A "4-bit" model may run with BF16 activations on your GPU. Read the kernel names in the log.
- **Comparing outputs token by token.** Any change of kernel, batch size, or TP degree changes rounding. Compare scores on an evaluation set.
- **Quantizing an already quantized model.** Applying `--quantization fp8` to a native FP4 checkpoint is an error or a loss.
- **Forgetting the KV cache.** Weight quantization alone often moves the bottleneck to KV reads.
- **Calibrated KV scales missing.** FP8 KV with default scales works for many models but not for all. Test long contexts in particular.
- **A stale compile cache.** It is keyed by version and configuration, so this is rare, but if behavior is inexplicable after local code changes, clear `VLLM_CACHE_ROOT`.
- **Old flags.** `--rope-scaling` became `--hf-overrides`; `--speculative-model` became `--speculative-config`; `VLLM_ATTENTION_BACKEND` became `--attention-backend`.

**Trusting a download.** Record the checkpoint's revision hash in your deployment files. Repositories change, and a silently updated template or quantization config is hard to trace.


---

## 17. A Worked Forward Pass

One decode step on LLaMA-3 70B FP8, TP=4, with 200 requests, using a full CUDA graph:

1. The worker reads 200 token counts and 3 new block IDs from shared memory, and stages 3 writes.
2. GPU kernels apply the writes, gather `input_ids` from the previous step's samples, compute positions and slot mappings, and gather 200 block-table rows. The token count is padded to the next captured size, for example 208.
3. One call replays the graph: 80 layers, each with fused all-reduce and normalization, FP8 GEMMs, paged attention, and an activation fused with quantization. A few hundred kernels run without any CPU involvement.
4. The LM head computes the logits of 200 rows on each rank's quarter of the vocabulary. The ranks exchange rows, so that each samples 50 requests, and then share the 200 token IDs.
5. The IDs stay on the GPU for the next step. A copy starts toward the CPU, and the next step has already been queued.

The CPU touched a few hundred bytes. Everything else was decided by the GPU from state that it already had. That is the common thread of this file: keep state on the device, send differences, and let compiled graphs do the rest.

---

## 18. Source Pointers

- `vllm/v1/worker/gpu/`: `model_runner.py`, `input_batch.py`, `block_table.py`, `states.py`, `buffer_utils.py`, `sample/`, `cudagraph_utils.py`.
- `vllm/model_executor/layers/`: `linear.py`, `fused_moe/`, `quantization/`, `attention/`.
- `vllm/model_executor/models/registry.py`, `vllm/model_executor/model_loader/`, `vllm/compilation/`.
- vLLM documentation: `docs/design/model_runner_v2.md`, `fusions.md`, `optimization_levels.md`, `cuda_graphs.md`, `moe_kernel_features.md`; `docs/features/quantization/`; `docs/models/supported_models.md`.
- In this database: File 02 for quantization theory, File 05 for communication, File 10 for kernels, File 12 for speculation.
