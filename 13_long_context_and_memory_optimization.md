# Long-Context Inference: Memory, Attention, and Placement

> **Audience & scope:** What changes when prompts and conversations grow from thousands to hundreds of thousands of tokens: the costs, the model architectures and engine features that reduce them, how to check that a model really uses its context, and how to configure a server for such traffic.
>
> **Checked against:** vLLM 0.36.0 (`docs/design/hisparse.md`, `docs/features/`), SGLang 1.0.1 (documentation on HiSparse, DCP, prefill CP, quantized KV), and the cited papers. Last revised 2026-12-29.

---

## 1. Three Costs

A context of `n` tokens costs three different things, and each grows differently.

**Memory: linear.** Every token leaves its KV behind. A 70B model with 8 KV heads needs 328 KB per token in BF16. At 128K tokens, a *single* request occupies 43 GB.

**Decoding time: linear per token.** Every new token reads the entire cache. In the example, 43 GB on four H100 take about 4 ms per step, *for this request alone*. Nobody else in the batch shares this cost.

**Prefill time: quadratic in part.** Each prompt token attends to all earlier ones.

```
linear part (weights):     2 · P · n                 P = parameters
attention part:            2 · n² · hidden · layers
```

For the 70B model, both are equal at about 107,000 tokens. The table assumes four H100 at 60% efficiency:

| Prompt | Weights part | Attention part | Total |
|---|---|---|---|
| 8K | 0.2 s | 0.04 s | 0.3 s |
| 32K | 1.0 s | 0.6 s | 1.6 s |
| 128K | 3.9 s | 9.5 s | 13 s |
| 1M | 31 s | 607 s | over 10 min |

Up to 32K tokens, long prompts are merely large. Beyond 100K, dense attention becomes the main cost, and a million tokens are out of reach for it. *This is why the models of 2026 with a million tokens of context no longer use dense attention in all layers.*

---

## 2. How Models Reduce the Cost

The largest savings come from architecture, and you choose them when you choose the model. File 02 §2 and §12 explain the mechanisms.

| Model type | KV per token | At 128K | At 1M | Prefill growth |
|---|---|---|---|---|
| Dense, 70B, 8 KV heads, BF16 | 328 KB | 43 GB | 344 GB | quadratic |
| The same with FP8 KV | 164 KB | 21 GB | 172 GB | quadratic |
| MLA (DeepSeek-V3), BF16 | 70 KB | 9.2 GB | 74 GB | quadratic |
| MLA, FP8 cache | 40 KB | 5.2 GB | 42 GB | quadratic |
| MLA + sparse attention (DSA) | 40 KB + 8 KB index | 6.3 GB | 50 GB | nearly linear |
| Hybrid (Qwen3-Next: 3 of 4 layers linear) | 25 KB + 75 MB fixed | 3.3 GB | 26 GB | quadratic in a quarter of the layers |
| Compressed attention (DeepSeek-V4 type) | about 10% of V3.2, per the authors | | | nearly linear |

A factor of 13 lies between the first row and the hybrid model. No engine option comes close to this. If long contexts are your main workload, *compare models by this table before you compare engines.*

**Sliding windows** (gpt-oss, Gemma) belong here too. In layers with a window of 4,096 tokens, memory and time stop growing at that length.

---

## 3. Enabling a Context Length

**Native lengths.** Set `--max-model-len` to what you need, and not automatically to the model's maximum. A value of 1M permits a single request to occupy the server for minutes. If you do need it, protect the other users (§8).

**Extending a model.** Models with RoPE can be stretched beyond their training length by rescaling the rotation frequencies: position interpolation (arXiv 2306.15595), YaRN (arXiv 2309.00071), LongRoPE (arXiv 2402.13753). Some checkpoints prescribe it. For others, you can set it in vLLM:

```bash
vllm serve Qwen/Qwen3-0.6B --max-model-len 131072 --hf-overrides \
 '{"rope_parameters": {"rope_type": "yarn", "factor": 4.0,
   "original_max_position_embeddings": 32768, "rope_theta": 1000000}}'
```

(The earlier flag `--rope-scaling` has been removed.) SGLang takes the settings from the model configuration, which can be overridden with `--json-model-override-args`.

Two warnings. An extension applies to *all* requests, and with some methods quality for short inputs suffers slightly. And an engine accepts wrong parameters without complaint. The model then works for short texts and becomes confused beyond the original length.

---

## 4. Does the Model Really Use Its Context?

A model that *accepts* a million tokens does not necessarily *understand* them.

**The simplest test** hides one sentence in a long text and asks for it ("needle in a haystack"). Nearly every current model passes, because literal search is easy. A pass proves little, and a *failure* is a reliable sign of a configuration error.

**Better tests** require more: RULER (arXiv 2404.06654) with several needles, variables to be traced, and aggregation. NoLiMa (arXiv 2502.05167) asks questions that share no words with the passage. There, performance falls clearly long before the stated maximum. *Lost in the Middle* (arXiv 2307.03172) described that information in the center is used less than that at the beginning and end.

**How to read the results.** Suppose a model scores 92% at 8K, 90% at 32K, 81% at 64K, and 58% at 128K, and the values at 128K are worst for facts in the first third. This is a normal pattern of a model beyond its comfortable range, and no engine setting repairs it. If instead the score is 90% up to 32K and 5% beyond, the configuration is broken. If it falls only with FP8 KV and not with BF16, scales are the problem. *The shape of the decline tells you the cause.*

**For your service:** build 50 questions from your own documents, with answers at different depths. Run them at 8K, 32K, 128K, and the maximum. The length at which the score falls is your *practical* limit, and you may save much money by not going beyond it. Repeat the test for every change in KV precision, RoPE parameters, or attention options.

---

## 5. Making KV Smaller

### 5.1 FP8

`--kv-cache-dtype fp8` (vLLM) or `fp8_e4m3` (SGLang) halves memory and reading time. For most models, the loss of quality is hardly measurable. Scales matter: without calibration, vLLM uses a scale of 1, and values outside the range are cut off. Checkpoints with calibrated scales are safer. Sensitive layers can be excluded:

```bash
vllm serve $MODEL --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window
```

### 5.2 Four bits and below

**NVFP4** caches exist in both engines for Blackwell. SGLang calls them experimental and states savings of up to 3.56 times. In vLLM, `nvfp4_swa_fp8` stores full-attention layers in 4 bits and the more sensitive window layers in FP8.

**Lower still:** KIVI (arXiv 2402.02750) used 2 bits with different granularity for keys and values. TurboQuant (arXiv 2504.19874) quantizes after a random rotation. vLLM contains backends of this kind, among them a 3-bit cache for AMD GPUs (File 10 §15).

**A check of the arithmetic.** For the dense 70B model on four H100, with 208 GB for KV:

| Format | KV per token | Requests with 128K |
|---|---|---|
| BF16 | 328 KB | 4 |
| FP8 | 164 KB | 9 |
| NVFP4 (4.5 bits) | 92 KB | 17 |
| 3 bits and overhead | 65 KB | 24 |

**The risk grows with length.** Errors in keys disturb the ranking of tokens, and with more tokens, more candidates compete. A format that passes at 8K may fail at 128K. Always test at the length you use.

---

## 6. Moving KV Elsewhere

### 6.1 Between turns

Conversations that nobody is continuing do not need GPU memory. Host memory and storage hold them until the next turn. This is ordinary KV offloading (File 03 §17, File 08 §18), and long contexts profit most from it: recomputing 100,000 tokens takes seconds, and loading them from the host a few hundred milliseconds or less.

### 6.2 During decoding: HiSparse

With *dense* attention, offloading during decoding is hopeless. Each step needs the entire cache, and PCIe is fifty times slower than HBM.

Sparse attention changes this. A step reads only the best 2,048 positions, and these overlap strongly from step to step. **HiSparse**, available in both engines, keeps the *complete* cache in host memory and a small buffer, for example 4,096 tokens, on the GPU:

```
1. The indexer (on the GPU) selects the 2,048 positions.
2. Positions already in the buffer: use them.
3. Missing ones: fetch from host memory, evict the least recently used.
4. Compute attention on the buffer.
5. Copy the new token's KV to the host in the background.
```

*Savings.* For a request of 128K tokens with 40 KB each, the GPU holds a buffer of 164 MB instead of 5.2 GB, plus about 1 GB of index keys. Several times as many requests fit. Results do not change, because the selection is the model's own.

*Conditions.* It works for models with DSA-type attention: DeepSeek-V3.2 and V4, GLM-5, MiniMax-M3, and others. It is made for decode servers in disaggregated setups. The prefill server can write the KV directly into the host memory of the decode server. In vLLM, it is marked experimental: `--attention-config.hisparse_config.auto_total_host_mem_gib 64`. In SGLang, the option is `--enable-hisparse`.

*What limits it* is the miss rate. If 5% of 2,048 positions change per step, 100 tokens of 656 bytes in 61 layers are 4 MB per request and step. For 100 requests with 25 steps per second, that is 10 GB/s over PCIe, which is acceptable. At a miss rate of 40%, it would not be.

---

## 7. Spreading One Request Over GPUs

If a model's cache is *replicated* across a tensor-parallel group, as with MLA, or if a single request is too slow, the *sequence* can be divided.

**Decode context parallelism** (DCP; `--decode-context-parallel-size` in vLLM, `--dcp-size` in SGLang) gives rank `r` every `c`-th block of positions. Each computes attention over its part, and the partial results are merged exactly by the online-softmax formula (File 10 §9.3). Capacity and reading speed grow by the factor `c`, at the price of a small exchange per layer. For DeepSeek-V3 with TP=8, DCP=8 turns eight copies of the cache into one, distributed.

**Prefill context parallelism** (PCP) distributes the *queries* of a prompt. Because of the causal mask, late tokens have more work than early ones. A zigzag division gives each rank one early and one late piece. Eight GPUs then reduce the TTFT of one long prompt by almost eight times, whereas tensor parallelism alone would leave the indexer or a shared latent cache duplicated.

*DCP in numbers.* DeepSeek-V3 on 8 H200 in FP8, with 324 GB left for the cache on all GPUs together, or 40 GB on each. With plain TP, each GPU stores the *same* 40 GB: at 40 KB per token, one million different tokens. With DCP=8, the pool holds eight million. Ten users with 100,000 tokens each become eighty. Reading also gets eight times faster per request. The additional exchange, two numbers per query head and the partial outputs, is small for decoding, because each request has only one query token.

**Pipeline parallelism** is the third way to accelerate long prompts, and it needs the least bandwidth (File 09 §24).

Earlier methods such as Ring Attention (arXiv 2310.01889) and Ulysses had the same aim in training. File 05 §6 and §26 compare them.

---

## 8. Scheduling Long Prompts

One prompt of 128K tokens takes 13 seconds of an entire 70B server. How it is scheduled decides whether others notice.

**Chunking** is indispensable. With 2,048 tokens per step, the prompt needs 64 steps, and later chunks take longer than earlier ones, because their attention covers a longer prefix: 60 ms at the beginning and 350 ms at the end in the example. A fixed token budget therefore does *not* mean a fixed step time for long contexts. Choose the budget for the longest prefix, or use dynamic chunk sizes.

**Fairness.** By default, the first request in the queue takes the whole prefill budget. In vLLM, `--long-prefill-token-threshold` together with the limits for partial prefills allows short prompts to overtake long ones (File 04 §10). In SGLang, `shortest-prefill-first` or `uniboost` serve this purpose (File 08 §11).

**Separation.** With regular long traffic, a dedicated pool is better than any policy: requests above 32K tokens go to servers with other options, other hardware, or disaggregated prefill. The router can decide by length.

**Admission.** A request that needs 20 GB of KV should not be admitted if the pool has 21 GB free and forty others are growing. vLLM reserves the full input length by default for this reason (File 04 §7).

---

## 9. Decoding With Long Contexts

**Dense models.** TPOT rises with context. At 128K tokens in FP8, one request adds about 2 ms per step on four H100, and ten such requests add 20. Split-K (File 10 §9.3) ensures that a few long requests use the whole GPU.

**Sparse models.** The selected tokens cost a constant 82 MB per step in the DeepSeek case. But the *indexer* still reads one small key per cached token and layer: 7.8 KB per token in total, 1 GB per step at 128K, and 8 GB at one million. At this length, the index is a hundred times more expensive than attention itself.

Two remedies exist. Sharing the selection between neighbouring layers (**IndexCache**, arXiv 2603.12201, in vLLM through `--hf-overrides '{"use_index_cache": true, "index_topk_freq": 4}'`) reduces the work by the same factor. And newer architectures index compressed groups of tokens.

### 9.1 Long outputs

Reasoning models reverse the picture: short prompts and 10,000 to 50,000 generated tokens. Three things are different.

- **KV grows while the request is running.** At admission, nobody knows how far. A pool that is 60% full may be exhausted ten minutes later, when all requests have grown. SGLang's adaptive estimate reacts to this (File 09 §10), and vLLM relies on preemption, which is costly here: 30,000 generated tokens must be processed again as a prompt.
- **There is no quadratic prefill.** Attention over the growing context is paid step by step. In total, a dense model reads `n²/2` tokens' worth of KV. For 30,000 tokens at 164 KB, this is 74 TB, or 5.5 seconds of the entire bandwidth of four H100, for one answer.
- **Thinking is usually discarded.** Many chat templates remove the reasoning from the history before the next turn. The cached KV after the last prompt is then useless, and the next turn starts from the end of that prompt. Caches should keep prompts rather than thoughts, and both engines insert or hash prompts in a way that makes this possible.

A limit on the number of thinking tokens is the most effective control. Many APIs offer it as an effort level or a token budget.

### 9.2 Other architectures

**Hybrid models.** Recurrent layers have constant cost. The few layers with full attention dominate from some ten thousand tokens on.

**Speculative decoding** is especially valuable here. Several tokens share one pass over a large cache (File 12).

---

## 10. Reuse Is the Best Optimization

For long contexts, prefix caching is not an extra but the foundation.

*Agents:* a coding session with 40 turns grows to 150,000 tokens. Without caching, the server computes the sum of all prompts, about 3 million tokens. With it, 150,000. Prefill costs fall by a factor of twenty, and because of the quadratic part, the saved time is even larger.

*One session as a timeline,* on the dense 70B server with FP8 KV:

| Turn | Context | Without cache | KV on the GPU | KV loaded from the host |
|---|---|---|---|---|
| 1 | 12,000 | 0.43 s | 0.43 s | – |
| 10 | 48,000 | 2.7 s | 0.28 s | 0.32 s |
| 25 | 95,000 | 7.8 s | 0.46 s | 0.54 s |
| 40 | 150,000 | 16.9 s | 0.68 s | 0.80 s |

Each turn adds about 3,500 tokens. The last column assumes 50 GB/s per GPU. Loading 150,000 tokens, 6.1 GB per GPU, takes 0.12 seconds, and computing them 17. *At this length, even slow storage is faster than computing.* A network store with 10 GB/s per GPU would need 0.6 seconds. The break-even moves with the context: for short prompts, remote storage hardly pays (File 08 §20), and for long ones, it always does.

*Documents:* 100 questions about a contract of 80,000 tokens require one prefill of the contract and 100 short ones, provided that the document comes *before* the question and the requests reach the same server or share a storage level.

**Three habits destroy the benefit:** a changing element near the beginning (File 07 §4), rewriting or summarizing the history at every turn, and routing without regard for the prefix.

**Compaction with care.** Agent frameworks shorten the history when it approaches the limit. This invalidates the cache from the changed position on. Doing it *rarely and thoroughly*, for example once at 150,000 tokens down to 30,000, is much cheaper than removing a little at each turn.

---

## 11. Dropping Tokens

A large body of research removes KV entries that seem unimportant. You should know the ideas, and why engines hesitate.

**StreamingLLM** (arXiv 2309.17453) discovered that models place much attention on the first few tokens, regardless of their content. These "attention sinks" stabilize the softmax. Keeping four initial tokens and a window of recent ones allows endless generation with constant memory. Everything between is forgotten.

**H2O** (arXiv 2306.14048) keeps tokens with high accumulated attention. **SnapKV** (arXiv 2404.14469) selects, at the end of prefill, those positions that the last part of the prompt attends to.

They are *approximations*. What was removed may be needed later, by the next question for instance. They conflict with prefix caching, since the remaining cache depends on the request. And per-request selection does not fit the block structure. For these reasons, neither vLLM nor SGLang offers them as standard features for arbitrary models. (An option such as `--sliding-window`, mentioned in some guides, does not exist.)

The *idea* has prevailed in another form: models trained with sparse attention choose for each token anew, forget nothing, and need no approximation. Where you do want to forget, let the *application* do it, for example by summarizing. It knows what is important.

---

## 12. A Worked Budget

A service for contract analysis: 40 simultaneous requests, 100,000 tokens of input, 1,500 of output. Which system?

**Option A: dense 70B, FP8 weights and KV, 8 H100 (TP=8).**
KV: `40 · 101,500 · 164 KB = 665 GB`. Available: `8 · 73.6 − 70 − 24 = 495 GB`. It does not fit. Either 29 simultaneous requests, or two servers.

**Option B: MLA MoE of the DeepSeek-V3.2 class, FP8, 8 H200, DCP=8.**
KV: `40 · 101,500 · 48 KB = 195 GB`. Available: `8 · 129.7 − 690 − 24 = 324 GB`. It fits. Decoding reads `40 · (82 MB + 0.8 GB)` per step, 35 GB on `8 · 4.8 TB/s`: about 1 ms. Without DCP, each GPU would have to hold the 195 GB itself, which is impossible.

**Option C: hybrid 80B MoE (Qwen3-Next class), FP8 weights, BF16 KV, 2 H200.**
KV: `40 · (101,500 · 25 KB + 2 · 75 MB) = 107 GB`. Available: `2 · 129.7 − 80 − 6 = 173 GB`. It fits on two GPUs, with room for prefix caching.

**Prefill decides the rest.** Forty requests with 100,000 tokens and, say, 60 seconds each arrive at a rate of 0.67 per second: 67,000 tokens per second to compute. Option A achieves about 24,000 at this length on 8 GPUs, B and C substantially more, because their attention cost grows slowly. If each contract is asked five questions on average, caching reduces the requirement to 13,000 tokens per second, and even option A comes within reach.

The order of the questions is the lesson: *memory, then prefill rate, then reuse.* TPOT was never the problem.

---

## 13. Configuration Checklist

1. Choose a model whose architecture suits long contexts (§2).
2. Verify quality at your length, with your documents (§4).
3. Set `--max-model-len` to the length you support, and reject longer inputs with a clear message.
4. Use FP8 KV, and test it at full length.
5. For MLA models, use DCP or attention DP.
6. Enable a host tier (`--enable-hicache` or a connector) for conversations and documents.
7. Keep chunks small enough that the *last* chunk of the longest prompt does not disturb others.
8. Route by prefix, and by length if both types are frequent.
9. Raise client and gateway timeouts, and send keep-alive comments. Some proxies cut connections after 60 seconds without data.
10. Monitor TTFT per length class, not on average (File 11 §15).

---

## 14. Pitfalls

**Out of memory although the KV fits.** Activations, logits for prompt log-probabilities, or FlashInfer workspaces grow with the chunk and context length. Reduce the chunk size.

**Correct at 30K tokens, nonsense at 40K.** The RoPE configuration is missing or wrong. The boundary at the training length (here 32K) reveals it.

**A single long request makes everybody slow.** Late chunks (§8), or a TPOT that increases because of its KV (§9). Separate the traffic.

**Low hit rate in spite of repeated documents.** They appear in a different order or behind changing content (File 08 §32).

**Preemption of long requests** is expensive: 100,000 tokens must be computed again. Watch `vllm:num_preemptions`, keep a reserve, and enable an offloading tier with storage on preemption.

**Tokenization takes noticeable time.** One million tokens of text are 4 to 5 MB. Tokenizing them takes about a second on one core and blocks a worker. Use several API processes.

---

## 15. Frequently Asked Questions

**Long context or retrieval?** Both. Retrieval selects, and a longer context makes selection less critical. Cost favours retrieval by a factor equal to the ratio of lengths, unless the long context is reused. Ten good passages of 500 tokens cost 1% of a 500,000-token prompt.

**Does an unused context length cost anything?** Little. Memory is allocated per block as needed. But the setting affects some buffers, chunk limits, and the worst case that you must be prepared for.

**Why are long requests more expensive per token at some providers?** Because of the quadratic part and the memory they occupy while others wait.

**Will hardware solve the problem?** HBM4 GPUs with 288 GB or more and about 20 TB/s ease the linear costs by a factor of three to six compared with H100. The quadratic part requires architecture.

**Can I combine HiSparse, DCP, speculative decoding, and offloading?** Not all combinations are supported, and the tables in the documentation change with each release. Begin with the feature that addresses your largest cost.

---

## 16. Key Takeaways

1. **Memory and decoding grow linearly, dense prefill quadratically.** The crossover lies near 100K tokens.
2. **Architecture beats configuration.** MLA, sparse, compressed, and hybrid attention save factors of 5 to 13.
3. **Test at the length you use.** Accepting tokens is not understanding them.
4. **FP8 KV is the first setting to change.** Below that, test carefully.
5. **Sparse attention makes host memory usable during decoding.**
6. **DCP and PCP divide a sequence** when copies or a single slow request are the problem.
7. **Reuse is worth more than every other measure.** Order prompts, route by prefix, and compact rarely.
8. **Keep long and short traffic apart.**

---

## 17. Source Pointers

- **Extension and evaluation:** arXiv 2306.15595, 2309.00071 (YaRN), 2402.13753 (LongRoPE), 2404.06654 (RULER), 2502.05167 (NoLiMa), 2307.03172.
- **Compression and eviction:** arXiv 2402.02750 (KIVI), 2504.19874 (TurboQuant), 2309.17453 (StreamingLLM), 2306.14048 (H2O), 2404.14469 (SnapKV), 2603.12201 (IndexCache).
- **vLLM:** `docs/design/hisparse.md`, `docs/features/context_extension.md`, `docs/features/index_cache.md`, `docs/features/quantization/quantized_kvcache.md`.
- **SGLang:** documentation on HiSparse, quantized KV cache, DCP, prefill CP, and HiCache.
- **In this database:** File 02 §12 (architectures), File 03 §15 to §17 (budget, preemption, offloading), File 05 §6 (context parallelism), File 08 §18 to §20 (HiCache), File 10 §13 to §15 (kernels), File 15 (disaggregation).
