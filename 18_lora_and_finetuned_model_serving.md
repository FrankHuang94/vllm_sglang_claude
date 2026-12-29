# Serving Fine-Tuned Models: LoRA, Multi-Adapter Batching, and Adapter Fleets

> **Audience & scope:** Engineers who have to serve many variants of a base model, for customers, tasks, or experiments. This file explains the mathematics and size of LoRA adapters, the kernels that mix adapters in one batch, memory and scheduling, configuration in vLLM and SGLang, interaction with other features, economics, and operation.
>
> **Checked against:** vLLM 0.36.0 and SGLang 1.0.1 source and documentation. The calculations use Llama-3.1-8B and Llama-3.3-70B. Last revised 2026-12-29.

---

## 1. The Idea

Fine-tuning changes the weights `W` of a model by `ΔW`. LoRA (arXiv 2106.09685) restricts the change to a matrix of low rank:

```
W' = W + (α / r) · B · A         A: r × d_in      B: d_out × r
```

Only `A` and `B` are trained, `W` remains frozen. In inference there are two ways:

```
merged:      y = W' · x                              one matrix, no extra cost
separate:    y = W · x + (α/r) · B · (A · x)         base plus two thin matrices
```

The second way is the interesting one. The large part `W · x` is *equal for all adapters*. A server can therefore keep one copy of the base model and compute requests of many adapters in the same batch.

**Variants** differ in details. rsLoRA scales with `α/√r`. DoRA (arXiv 2402.09353) additionally trains a magnitude per column, which engines often do not support without merging. QLoRA (arXiv 2305.14314) trains on a base with 4-bit weights. For inference, what comes out of it is an ordinary adapter.

---

## 2. How Large Is an Adapter?

Each adapted matrix with `d_in` inputs and `d_out` outputs adds `r · (d_in + d_out)` parameters.

*Llama-3.1-8B* (4,096 hidden, 14,336 in the MLP, 1,024 for keys and values, 32 layers), all seven matrices per layer:

```
attention:   q: 8,192   k: 5,120   v: 5,120   o: 8,192     = 26,624
MLP:         3 · (4,096 + 14,336)                          = 55,296
per layer and rank:                                          81,920
r = 16:      81,920 · 16 · 32 layers = 42 million parameters = 84 MB in BF16
```

| Rank | 8B model | Share of the parameters | 70B model | Share |
|---|---|---|---|---|
| 8 | 42 MB | 0.26% | 207 MB | 0.15% |
| 16 | 84 MB | 0.52% | 414 MB | 0.29% |
| 64 | 336 MB | 2.1% | 1.7 GB | 1.2% |

With attention matrices only, the size is a third. But that saves at the wrong end: a careful study by Thinking Machines (*LoRA Without Regret*, 2025) found that adapters on the *MLP* matter most, that LoRA equals full fine-tuning for data sets of moderate size, and that small ranks are sufficient for RL.

(The often quoted figure of 64 MB for rank 16 of an 8B model neglects the non-square matrices.)

---

## 3. Three Ways to Serve Variants

| | Merge and serve separately | Many adapters on one base | Fully fine-tuned models |
|---|---|---|---|
| GPU memory per variant | A whole model | 0.2–2% | A whole model |
| Cost per token | As base | Base plus a surcharge | As base |
| Batching across variants | No | **Yes** | No |
| All fast paths usable | Yes | Not all (§10) | Yes |
| New variant | Start a server | Load in milliseconds to seconds | Start a server |
| Sensible for | Few variants with high load each | Many variants with little load each | Changes that LoRA cannot express |

**Where is the limit?** Compare *utilization*. If a variant on its own can fill at least one replica, merge it, and serve it as an ordinary model without surcharge. Below that, sharing wins, usually by a wide margin.

A hybrid strategy is common in fleets: the two or three largest customers get merged replicas, and all others share.

---

## 4. Many Adapters in One Batch

### 4.1 The problem

A batch contains 100 requests with 20 different adapters. The base multiplication takes one call. The adapters would require 20 pairs of small multiplications, each with a few rows. Launching a kernel costs several microseconds, regardless of how little it computes. For 32 layers with 7 matrices, this would be `32 · 7 · 20 · 2 = 8,960` launches per step, or about 45 ms at 5 µs. *The base step would take 15.*

### 4.2 The solution

**Punica** (arXiv 2310.18547) and **S-LoRA** (arXiv 2311.03285) compute all adapters in *one* kernel. The adapters lie in a common tensor with fixed slots:

```
A_stack: [slots, r_max, d_in]        B_stack: [slots, d_out, r_max]
```

The step's tokens are sorted by adapter. A small table contains, for each adapter in the batch, the number of its tokens and where they begin. One kernel launch processes everything. Each workgroup reads from the table which adapter it is responsible for, loads its tokens and its matrix slice, multiplies, and writes the results back to the original positions:

```
shrink kernel:   h[token] = scale · A_stack[slot] · x[token]        d_in → r
expand kernel:   y[token] += B_stack[slot] · h[token]               r → d_out
```

In vLLM, these are the Triton kernels in `vllm/lora/ops/triton_ops/`, `lora_shrink_op.py` and `lora_expand_op.py`. SGLang uses similar Triton kernels, or *CSGMV* (chunked segmented matrix-vector multiplication), which cuts long groups into chunks of equal size for better balance. Per matrix, two additional launches remain, regardless of the number of adapters.

Punica reported 12 times higher throughput than systems that switch between models, at 2 ms of additional latency per token. S-LoRA served thousands of adapters from one GPU.

### 4.3 Slot rank

All slots have the same size `r_max`, set at start-up. An adapter with rank 8 in a slot for rank 64 wastes seven eighths of the slot, and the kernel may compute with zeros. *Choose `r_max` as small as your largest adapter.* A single customer with rank 256 raises the memory of all slots by a factor of 16 compared to 16. In this case, a second pool of replicas is better.

---

## 5. What It Costs

**Arithmetic: almost nothing.** For rank 16, 0.5% more operations.

**Memory traffic: little.** In a decode step with FP8 weights for 8B, 100 requests at 1,500 tokens, and 20 adapters of rank 16:

```
base weights:   8.0 GB
KV:             9.8 GB
adapters:       20 · 84 MB = 1.7 GB      +9%
```

**Kernel launches: noticeable for small models.** Two more kernels per matrix, plus index operations. For an 8B model with small batches, the step may become 20 to 40% longer, and for a 70B model with large batches 5 to 10%. (Orders of magnitude; measure your own.)

**Lost optimizations: often the largest item.** Fused kernels cannot be used if an adapter intervenes between the fused operations. Some fast MoE backends do not support LoRA at all (§10). And enabling LoRA costs something *even if no request uses an adapter*. If only a few customers use adapters, separate replicas with and without LoRA support.

---

## 6. The Adapter Hierarchy

Adapters are cached like KV blocks:

```
GPU slots        8–64 adapters       used in the current batch
   ↕ 2–10 ms
host memory      hundreds            ready to be loaded
   ↕ 0.1–2 s
local disk       thousands
   ↕ seconds
object storage   all
```

An adapter of rank 16 for the 70B model has 414 MB, divided among four GPUs: 2 ms over PCIe 5.0. At rank 64, 8 ms. From the network at 1 GB/s: 0.4 to 1.7 s, plus parsing and conversion.

**How many slots?** Popularity is usually very uneven. For a Zipf distribution, in which the *k*-th adapter is used in proportion to `1/k`, a simulation with LRU eviction gives:

| Slots | Hit rate with 100 adapters | With 1,000 adapters |
|---|---|---|
| 8 | 34% | 18% |
| 16 | 51% | 28% |
| 32 | 69% | 39% |
| 64 | 88% | 50% |
| 128 | 100% | 62% |

There is a second lower limit: the number of *different* adapters in a batch. With 100 running requests drawn from 100 adapters, there are 41 different ones on average, and with 1,000 adapters 63. With fewer slots, requests wait although the batch has room.

**Memory for slots** is taken from the KV pool. 32 slots of rank 16 for 8B are 2.7 GB, for which 40,000 tokens of KV in FP8 would fit. That is the exchange rate to consider.

---

## 7. Scheduling

A request can start only if its adapter has a slot. The scheduler thus manages two scarce resources at once, KV and slots.

**vLLM** goes through the queue and skips requests whose adapter would exceed `max_loras` in the batch. They stay at the front. The next request with an adapter that is already active is admitted (File 04). This keeps the batch full and can delay rare adapters as long as popular ones never pause.

**SGLang** behaves similarly and offers a remedy: with `--lora-drain-wait-threshold`, the scheduler stops admitting requests for a running adapter as soon as another one has waited longer than the threshold. The slot becomes free after the last request of the running adapter has finished.

**Loading during operation.** If loading blocks the scheduler, each miss delays *all* requests by some milliseconds. SGLang's `--enable-lora-overlap-loading` loads in parallel to computation. The documentation points out a disadvantage: adapters become ready one after another, so prefills that could have run together run separately. Four adapters with 2 ms loading and 20 ms prefill take 28 ms in the simple way, and more than 80 ms in the overlapped way in the worst case. Overlapping is worthwhile when loading takes long compared to prefill.

**Pin important adapters,** so that they are never evicted: in SGLang with `"pinned": true` in `--lora-paths`.

---

## 8. Prefix Caching

Adapters change keys and values. The KV of a system prompt computed with adapter A is wrong for adapter B. Both engines therefore include the adapter in the key: vLLM as part of the block hash, and SGLang as a separate branch in the tree.

**Consequence:** 200 customers with the same system prompt of 2,000 tokens need 200 copies, 66 GB in the 70B example in FP8. The hit rate for rarely used adapters is poor, and so is TTFT.

What helps:

- Adapters replace long instructions. A fine-tuned model often needs a prompt of 100 instead of 2,000 tokens. *This is one of the best arguments for fine-tuning at all.*
- Route each adapter to few replicas (§13).
- A host cache for KV.

If an adapter changes *only MLP matrices of the last layers*, the KV of the earlier layers would be equal. No engine exploits this at present.

---

## 9. Configuration

### 9.1 vLLM

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --enable-lora --max-loras 16 --max-lora-rank 16 --max-cpu-loras 200 \
  --lora-modules sql=/adapters/sql support=/adapters/support
```

| Option | Default | Meaning |
|---|---|---|
| `--max-loras` | **1** | Different adapters in one batch. *Almost always too small* |
| `--max-lora-rank` | 16 | Slot size: 1, 8, 16, 32, 64, 128, 256, 320, or 512 |
| `--max-cpu-loras` | as `--max-loras` | Adapters in host memory |
| `--fully-sharded-loras` | off | Divide both matrices among TP ranks. Pays with high rank or high TP |
| `--enable-tower-connector-lora` | off | Adapters for vision encoders, experimental |

With the default of `--max-loras 1`, requests with different adapters run one after another, and the whole purpose is defeated. This is the most frequent configuration error.

A request selects its adapter through the `model` field: `"model": "sql"`. `/v1/models` lists all of them.

### 9.2 SGLang

```bash
sglang serve --model-path meta-llama/Llama-3.1-8B-Instruct \
  --enable-lora --max-device-loras 16 --max-host-loras 200 \
  --max-lora-rank 16 --lora-target-modules all \
  --lora-paths sql=/adapters/sql support=/adapters/support
```

Requests write `"model": "meta-llama/Llama-3.1-8B-Instruct:sql"`, or `lora_path` in the native API. The default is 8 slots. The base model without an adapter occupies one of them. The older names `--max-loras-per-batch` and `--max-loaded-loras` are deprecated.

### 9.3 Loading at run time

| | vLLM | SGLang |
|---|---|---|
| Endpoint | `/v1/load_lora_adapter`, `/v1/unload_lora_adapter` | `/load_lora_adapter`, `/unload_lora_adapter` |
| Permission | `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` | `--admin-api-key` |
| Loading on demand | Resolver plugins for directories, Hugging Face Hub, or your own storage | Through the application |

Specify rank and target modules at start-up when loading at run time. The engine cannot enlarge slots later.

With a *resolver*, vLLM reacts to an unknown model name by fetching the adapter from storage. This is the most convenient solution for thousands of adapters. vLLM's documentation warns against dynamic loading outside of trusted environments: whoever can determine the path can make the server load any file.

---

## 10. Combinations

| With | State |
|---|---|
| Tensor parallelism | Works. By default, one of the two matrices is sharded and the other replicated |
| Pipeline parallelism | Works. In SGLang, micro-batches share the slots |
| Prefix caching, chunked prefill | Works |
| Quantized base (FP8, INT4) | Works. The adapter runs in BF16 beside it |
| Speculative decoding | Limited. The drafter does not use the adapter, so acceptance falls. vLLM's compatibility table still marks the combination as unsupported, although the code handles parts of it. Test it |
| MoE models | Works with certain backends. The fastest, such as Mega MoE, are excluded |
| Dual batch overlap | Not with LoRA in vLLM |
| DP attention | Works in SGLang with the Triton backend |
| Multimodal | Language part yes, encoder experimental |
| Embedding and classification | Works, including adapted classification heads |
| RL weight updates | Adapters can be exchanged instead of the whole model (§14) |

**MoE.** Adapters on experts exist in two layouts, one per expert ("2D") and stacked ("3D"). With `--enable-mixed-moe-lora-format`, vLLM accepts both, but relies on your declaration. A wrong one can produce wrong output *without an error*. A rank-16 adapter on all 256 experts of a layer is also large: it multiplies the usual size by the number of experts. Many training setups therefore adapt only attention and shared parts, or use one common adapter for all experts.

**MLA.** The up-projections for keys and values are absorbed into other operations (File 15 §10). Adapters on these matrices need special treatment, which both engines have implemented for the common models.

---

## 11. Quantized Base Models

Three precisions can differ: base weights, adapter, and the precision in which the adapter was *trained*.

An adapter compensates for errors of the base with which it was trained. If trained on BF16 and served on INT4, it meets a slightly different model. In most cases, the loss is small, and sometimes it is noticeable. The best order:

1. Train on the same quantized base that will be served.
2. If this is impossible, evaluate the combination and not only the parts.
3. When merging: merge in BF16, *then* quantize, then evaluate. Merging into already quantized weights rounds small changes away. An adapter's change is often smaller than a quantization step.

The computational surcharge of an adapter is relatively higher on a quantized base, because the base has become faster.

---

## 12. Economics

*(Illustrative.)* A software company offers its product to 300 customers. Each has an adapter of rank 16 for a model of the 8B class. All customers together send 60 requests per second at peak, 1,000 prompt tokens and 200 output tokens each, distributed very unevenly.

| Approach | GPUs | Cost per month at $3 per hour |
|---|---|---|
| One GPU per customer | 300 | $657,000 |
| Merged models with start on demand | about 60, with waiting times of a minute | $131,000 |
| Multi-LoRA on shared H100 | 4 | $8,800 |
| Multi-LoRA for 295, merged replicas for the 5 largest | 7 | $15,300 |

The sharing factor is 75. The fourth row is worthwhile if the large customers demand isolation or need features that LoRA excludes.

**Pricing.** The surcharge for tokens of an adapter is small. The fixed costs per adapter (storage, evaluation, support) dominate for rare users. A monthly base fee per adapter reflects this better than a higher token price.

**And do you need the adapter at all?** Before fine-tuning, exhaust prompts, examples, and retrieval. Fine-tuning binds you to a base model: with every change of base, all 300 adapters must be trained and evaluated again. This is by far the largest hidden cost.

---

## 13. Many Replicas

With one replica, all adapters are there. With twenty, the question is *which adapter runs where*.

**Every adapter everywhere:** each replica sees the full variety, slots are exchanged constantly, and hit rates of KV are poor.

**Consistent hashing** assigns each adapter to 2 or 3 replicas. Each replica then sees only a tenth of the adapters, and its slots suffice. A simulation with the 1,000 adapters of §6 and 20 replicas:

| Routing | Hit rate, 32 slots | 64 slots | Load of the busiest replica against the mean |
|---|---|---|---|
| Random | 39% | 50% | 1.0 |
| 2 fixed replicas per adapter | 82% | **94%** | **1.4** |
| 3 fixed replicas | 73% | 87% | 1.0 |
| 2 replicas, the 10 most popular everywhere | 73% | 90% | 1.0 |

With two replicas per adapter, the hit rate is best and the load is unbalanced: the most popular adapter receives 13% of the traffic, and two of twenty replicas can only take 10%. **Popular adapters therefore need more replicas.** The last row solves this with a simple rule. In practice, the router should extend the set of replicas automatically when queues grow.

Tools: *AIBrix* and *llm-d* know which replica has loaded which adapter, and *Dynamo* supports routing by adapter. A few lines in a gateway are enough at the beginning, with a hash over the `model` field instead of the prompt.

---

## 14. Adapters in Training Loops

RL with LoRA has a practical advantage: after each step, only the adapter has to be transferred, 84 MB instead of 16 GB for the 8B model. The engine loads it as a *new version* under a new name, while running requests continue with the old one. Prefix caching stays correct, since the adapter is part of the key.

A second use is *experimentation*: twenty variants of a fine-tuning run as adapters in one server, evaluated at the same time on the same questions, on one GPU instead of twenty.

---

## 15. Operation

**Versions.** Names such as `customer42@v7` and never overwriting. If you load a new file under an old name, half of the replicas serve the old version for some time, and the KV cache may contain values from before. Load the new version, switch the alias in the gateway, and unload the old one after its last request.

**Validation before activation.** For each adapter: file format Safetensors only, base model and target modules match, rank within the limit, no NaN, ten test prompts with plausible output, and a small evaluation. An adapter with NaN values can affect only its own requests, but its customers notice immediately.

**Security.** Adapters are foreign data when customers upload them. Do not accept pickle files. Do not allow paths determined by users. Keep the adapter name bound to the authenticated customer in the gateway, since *otherwise anybody can use another customer's model by its name*.

**Metrics.** Per adapter: requests, queue time, TTFT, errors. Per server: active and waiting adapters, loads per minute. A rising number of loads per minute is the first sign of too few slots.

**Fairness.** Limits per customer at the gateway. Otherwise, a batch job of one customer occupies all places (File 07 §12).

**Load tests.** Use the real distribution of adapters, including the long tail. A test with a single adapter shows neither slot misses nor lost prefix hits nor small groups in the kernels. A useful series: base model only with LoRA switched off; base model only with LoRA switched on (shows the fixed surcharge); one adapter; the real mixture with all adapters preloaded; the real mixture from a cold start. The differences between neighbouring steps show the cost of each effect separately.

---

## 16. Other Methods

- **Prompt tuning and prefix tuning** learn vectors that are placed before the prompt. Serving is possible through prompt embeddings. LoRA has displaced them.
- **Adapters with additional layers** require model changes, and engines do not support them generally.
- **Full fine-tuning of small models** is the obvious alternative: an 8B model trained by distillation from a large one, served as an ordinary model. If the load is sufficient, it is the simplest solution.
- **Steering vectors** add a direction to the hidden states. They work through plugins or hooks.

---

## 17. Pitfalls

**All answers sound like the base model.** The adapter was not selected: a wrong `model` name, or the wrapper did not find the target modules. Compare log-probabilities with and without the adapter for one prompt. They must differ.

**Quality is lower than in training.** A different chat template, a missing scaling factor (rsLoRA), a quantized base, or modules that the engine ignores, such as embeddings and the output head. vLLM skips them unless `--enable-lora-embedding-modules` or a list of target modules is given.

**Throughput collapses with many customers.** Count the slots. Then the ranks.

**Memory runs out at start-up.** `slots × rank` is too large. 64 slots of rank 64 for the 70B model take 106 GB.

**First request of a customer is slow.** Disk or network. Preload the most popular adapters.

**A rare customer waits for minutes.** Starvation (§7). Set a drain threshold, or distribute differently.

---

## 18. Frequently Asked Questions

**Can a request use two adapters at once?** Not in the normal API of either engine. Merge both beforehand, by adding the products `B·A`, and evaluate.

**How many adapters can one server handle?** Thousands registered, tens to a few hundred active at the same time. Slots and variety in the batch are the limits.

**Is an adapter slower than a merged model?** Yes, by the surcharge from §5. In return, it shares its GPU with others.

**Do adapters work across versions of a base model?** Technically often, if the shapes are equal. In quality usually not. Train again.

**Which rank should I use?** 8 to 32 for style, format, and classification. 64 and more to learn extensive knowledge, where retrieval is often better. Raising the rank "to be on the safe side" costs all slots.

**Do adapters influence speculative decoding with MTP layers?** MTP layers are part of the base model and see hidden states that the adapter has changed. For small changes, acceptance falls a little, and for a new language or domain a lot. Watch the acceptance rate per adapter (File 12 §11).

**Do LoRA models need special evaluation?** The same as every new model, plus a check that general abilities have not suffered.

**Can I serve LoRA with the drafter of the base model?** Technically often, with lower acceptance. For customers with high load, fine-tune the drafter as well.

---

## 19. Key Takeaways

1. **One base, many adapters:** 0.2 to 2% additional memory per variant instead of 100%.
2. **Two kernel launches per matrix for all adapters together** make mixed batches possible.
3. **Raise `--max-loras`.** The default in vLLM is 1.
4. **Slots cost KV memory,** and their size follows from the largest rank.
5. **Adapters divide the prefix cache.** Shorten prompts, and route by adapter.
6. **Merge the largest variants,** and share the rest.
7. **Versions, validation, and access control** are more work than the engine configuration.
8. **Each change of the base model invalidates all adapters.** Calculate this in before the first fine-tuning.

---

## 20. Source Pointers

- LoRA (2106.09685), QLoRA (2305.14314), DoRA (2402.09353), rsLoRA (2312.03732), Punica (2310.18547), S-LoRA (2311.03285); *LoRA Without Regret*, Thinking Machines Lab, 2025.
- vLLM: `docs/features/lora.md`, `vllm/config/lora.py`, `vllm/lora/`. SGLang: documentation page *LoRA Serving*, `python/sglang/srt/lora/`.
- **In this database:** File 04 (scheduler), File 06 (quantization), File 07 §12 (gateway), File 10 (kernels), File 11 (benchmarks with many adapters), File 14 (multimodal), File 15 §10 (MLA).
