# vLLM Distributed Inference — Tensor, Pipeline, Data, Expert, and Context Parallelism

> **Audience & scope:** This is a PRIMARY reference file. It explains how vLLM spreads one model over many GPUs: the parallelism axes, what each communicates and what that costs, how they combine for dense and MoE models, and how to choose a layout.
>
> **Checked against:** vLLM 0.36.0 source and documentation (`vllm/distributed/`, `docs/serving/`, `docs/design/dbo.md`). Last revised 2026-12-29.

---

## Table of Contents

- 1. Why and When to Distribute
- 2. The Axes at a Glance
- 3. Tensor Parallelism
- 4. Collectives and What They Cost
- 5. The Cost of Tensor Parallelism, Worked
- 6. Context Parallelism
- 7. Pipeline Parallelism
- 8. Data Parallelism
- 9. MoE Layers: Two Ways to Split
- 10. Expert Parallelism in Detail
- 11. How DeepSeek Served DeepSeek-V3
- 12. All-to-All Backends
- 13. Dual Batch Overlap
- 14. Expert Load Balancing
- 15. Elasticity and Failure
- 16. TP + DCP or DP + EP for MLA Models?
- 17. Processes and Control Flow
- 18. Launching Across Nodes
- 19. The Interconnect Hierarchy
- 20. Vocabulary Parallelism and Sampling
- 21. Loading Weights
- 22. Quantization and Parallelism
- 23. CUDA Graphs and Collectives
- 24. Choosing a Topology
- 25. Disaggregated and Heterogeneous Layouts
- 26. Sequence Parallelism: Background
- 27. Troubleshooting
- 28. vLLM and SGLang Compared
- 29. Configuration Reference
- 30. Frequently Asked Questions
- 31. Key Takeaways
- 32. Source Pointers

---

## 1. Why and When to Distribute

There are three reasons to use more than one GPU, and they call for different techniques.

**Capacity.** The weights, plus enough KV cache to be useful, do not fit. LLaMA-3 70B in BF16 needs 140 GB. DeepSeek-V3 in FP8 needs about 685 GB. Something must be split.

**Latency.** The model fits, but a decode step is too slow, because reading its weights takes too long. Splitting the weights over `p` GPUs lets `p` memory systems read in parallel.

**Throughput.** One replica cannot serve all requests. The simplest answer is a second replica, which involves no communication at all.

The guiding rule follows directly: **use the least communication that meets the need.** If the model fits on one GPU and is fast enough, run independent copies. Split a model only for capacity or latency, and then over the fastest links available.

Distribution always costs something. Time spent on communication is time not spent on compute, all participants wait for the slowest, and a failure in one GPU takes down the whole group.

---

## 2. The Axes at a Glance

| Axis | Option | What is split | Communication | Where it belongs |
|---|---|---|---|---|
| Tensor (TP) | `--tensor-parallel-size` | Every weight matrix; KV by head | 2 all-reduces per layer, small and frequent | Inside one NVLink domain |
| Pipeline (PP) | `--pipeline-parallel-size` | Layers | One transfer per stage boundary | Across nodes; uneven GPU counts |
| Data (DP) | `--data-parallel-size` | Requests | None (dense); lockstep (MoE) | Anywhere |
| Expert (EP) | `--enable-expert-parallel` | Experts of MoE layers | 2 all-to-alls per MoE layer, large | NVLink domain or fast RDMA |
| Decode context (DCP) | `--decode-context-parallel-size` | KV cache by token | 1 extra reduction in attention | Inside the TP group |
| Prefill context (PCP) | `--prefill-context-parallel-size` | Prompt tokens | Gather of K and V per layer | Early stage, few models |

Two facts prevent much confusion. First, EP is not a *size* you choose. It is a switch, and its group is always `TP × DP`. Second, DCP does not add GPUs. It changes how the existing TP group stores its KV cache.

The number of GPUs is `TP × PP × DP`, times PCP where it is used.

---

## 3. Tensor Parallelism

Tensor parallelism (Megatron-LM, Shoeybi et al. 2019, arXiv 1909.08053) splits individual weight matrices, so that every GPU computes a part of every layer.

### 3.1 Two ways to split a linear layer

**Column-parallel** splits `W` by output features. Each GPU has the full input and produces a slice of the output. No communication is needed.

**Row-parallel** splits `W` by input features. Each GPU has a slice of the input and produces a *partial sum* of the full output. The parts must be added across GPUs, which is an all-reduce.

### 3.2 Applied to a transformer block

```
attention:  QKV projection   column-parallel → each GPU owns some heads
            attention        local; heads never interact
            output proj.     row-parallel    → all-reduce #1

FFN:        gate, up proj.   column-parallel → each GPU owns a slice of d_ff
            SiLU, multiply   local; element-wise
            down proj.       row-parallel    → all-reduce #2
```

The arrangement is not arbitrary. Communication is needed only where an operation mixes the split dimension. Attention does not mix heads, and an element-wise activation does not mix features, so both can stay local. Column-then-row places the only mixing step at the very end of each sublayer, where the data is smallest (`d_model` rather than `4 · d_model`). The same reasoning works for new layer types: find the operations that leave the split dimension alone, keep them local, and reduce where partial sums must meet.

**Shapes, for LLaMA-3 70B at TP=8.** (`d_model = 8192`, 64 query heads, 8 KV heads, head dimension 128, `d_ff = 28,672`, `n` tokens in the step.)

| Tensor | Full shape | On each rank |
|---|---|---|
| Input to the layer | `n × 8192` | `n × 8192` (replicated) |
| Q | `n × 64 × 128` | `n × 8 × 128` |
| K, V | `n × 8 × 128` | `n × 1 × 128` |
| Attention output | `n × 64 × 128` | `n × 8 × 128` |
| After the output projection | `n × 8192` | `n × 8192` partial sums, then all-reduced |
| Gate and up projections | `n × 28,672` | `n × 3,584` |
| After the down projection | `n × 8192` | `n × 8192` partial sums, then all-reduced |
| KV cache per token, all layers | 320 KB | 40 KB |

Every matrix multiplication has one side eight times smaller, and only the two `n × 8192` results travel.

### 3.3 Head constraints

The TP degree must divide the number of query heads. If it exceeds the number of KV heads, vLLM replicates KV heads across ranks, which duplicates both their computation and their cache. LLaMA-3 70B, with 64 query heads and 8 KV heads, runs without duplication up to TP=8. Qwen3-235B has 4 KV heads, so TP=8 stores everything twice. An MLA model has effectively one, so *any* TP duplicates the whole cache. §6 deals with this.

### 3.4 What stays replicated

The input and output of every sublayer, the residual stream, is present in full on every rank. For decoding this is trivial. For a prefill step of 16K tokens at `d_model = 8192` it is 256 MB per rank. That is acceptable, but it is one reason TP alone does not solve extremely long prompts.

### 3.5 Implementation

One worker process runs per GPU. Model code uses `ColumnParallelLinear`, `RowParallelLinear`, `QKVParallelLinear`, and `VocabParallelEmbedding`, which hold only their shard and insert the all-reduce. The scheduler knows nothing about TP. It issues one decision, all ranks execute it, and block IDs mean the same tokens everywhere (File 03 §19).

---

## 4. Collectives and What They Cost

### 4.1 The operations

| Collective | Result | Used by |
|---|---|---|
| All-reduce | Everyone has the sum | TP |
| All-gather | Everyone has all shards | Logits, DP metadata, the simplest EP backend |
| Reduce-scatter | Everyone has one shard of the sum | The simplest EP backend |
| All-to-all | Everyone sends a different piece to everyone | EP |
| Send/receive | Point to point | PP, KV transfer |

### 4.2 A cost model

```
time ≈ α · steps + bytes moved per GPU / bandwidth
```

`α` is the fixed cost of one communication round: launching a kernel, synchronizing, and the latency of the link. On NVLink with a direct kernel it is one to a few microseconds, and over InfiniBand it is several times more.

A **ring** all-reduce over `p` GPUs takes `2(p − 1)` rounds and moves `2(p − 1)/p · size` bytes per GPU. That is optimal in bandwidth and poor in latency. **Tree** algorithms need about `2 · log₂(p)` rounds and move more data. Libraries choose by message size.

Here is the ring in detail, for four GPUs and a tensor cut into chunks A, B, C, D. Each GPU starts with its own version of all four.

```
Reduce-scatter, 3 rounds: each round, every GPU sends one chunk to its right neighbor,
                          which adds it to its own copy.
  afterwards:             GPU0 has the full sum of B, GPU1 of C, GPU2 of D, GPU3 of A
All-gather, 3 rounds:     the finished chunks travel around the ring once more.
  afterwards:             every GPU has the full sums of A, B, C, D
```

In every round all links are busy with different data, which is why bandwidth use is optimal. But the last GPU cannot finish before six rounds have passed. For a 16 KB tensor, each round transfers 4 KB in 10 nanoseconds and spends a hundred times longer on synchronization.

With NVSwitch, every GPU can reach every other at full speed, and a third method is best for small messages. Each GPU reads the shards of all peers directly and adds them, so there are only two rounds: reduce-scatter and all-gather, each done by everyone at once.

### 4.3 Which library

NCCL handles general cases and everything between nodes (RCCL on AMD). For small tensors within a node, vLLM uses its **custom all-reduce** kernels, which map peer GPU memory and read it directly without NCCL's overhead. It turns itself off where direct peer access is unavailable. `--disable-custom-all-reduce` forces NCCL and is the first thing to try if a multi-GPU server hangs or crashes at startup.

---

## 5. The Cost of Tensor Parallelism, Worked

### 5.1 Decode

LLaMA-3 70B: 80 layers, two all-reduces each, 160 per step. With `n` tokens in the step, each moves `n · 8192 · 2` bytes. On H100, NVLink provides 450 GB/s per direction. Take TP=8 and `α` = 3 µs in total:

```
n = 1:     16 KB   → 3 µs + 0.06 µs   ≈ 3 µs    × 160 ≈ 0.5 ms per step
n = 256:   4.2 MB  → 3 µs + 16 µs     ≈ 19 µs   × 160 ≈ 3.1 ms per step
n = 2,048: 34 MB   → 3 µs + 130 µs    ≈ 133 µs  × 160 ≈ 21 ms per step
```

For one token the cost is pure latency. By 256 tokens bandwidth dominates. In a prefill-heavy step, communication takes a noticeable part of the total, which *dual batch overlap* can hide (§13).

### 5.2 Without NVLink

Over PCIe, bandwidth is about 50 GB/s and `α` is higher. The middle case becomes `10 + 147 ≈ 157 µs` per all-reduce and 25 ms per step, more than the computation. This is why the vLLM documentation recommends pipeline parallelism for GPUs without NVLink, such as the L40S.

### 5.3 How far does latency scale?

A single request on an otherwise idle server shows the limits most clearly. The weight read shrinks with `p`; the fixed 3 ms does not.

| TP | Weight read | All-reduce | Fixed | Step time | Speedup |
|---|---|---|---|---|---|
| 1 (hypothetical) | 20.9 ms | 0 | 3 ms | 23.9 ms | 1.0× |
| 2 | 10.4 ms | 0.3 ms | 3 ms | 13.7 ms | 1.7× |
| 4 | 5.2 ms | 0.4 ms | 3 ms | 8.6 ms | 2.8× |
| 8 | 2.6 ms | 0.5 ms | 3 ms | 6.1 ms | 3.9× |

Eight GPUs give less than a fourfold speedup, and communication is not the main reason. Kernel launches, sampling, and synchronization take the same time however small the matrices are. This is Amdahl's law, and it explains why so much engineering effort goes into CUDA graphs, fused kernels, and asynchronous scheduling. Reducing the fixed part from 3 ms to 1.5 ms would raise the TP=8 speedup from 3.9× to 4.9×, more than any improvement of the network could.

### 5.4 TP=8 or two replicas at TP=4?

The same eight H100s, FP8 weights, and 2,000 live tokens per request, using the step model of File 04 §11:

| | TP=8, one replica | TP=4, two replicas |
|---|---|---|
| Weight read per step | 2.6 ms | 5.2 ms |
| **200 requests in total** | | |
| KV read | 4.8 ms | 4.8 ms |
| All-reduce | 2.5 ms | 1.3 ms |
| Step time (3 ms fixed) | ≈ 13 ms | ≈ 14 ms |
| Tokens per second, all GPUs | ≈ 15,500 | ≈ 14,000 |
| **1,000 requests in total** | | |
| KV read | 24 ms | 24 ms |
| All-reduce | 11 ms | 5 ms |
| Step time | ≈ 40 ms | ≈ 37 ms |
| Tokens per second, all GPUs | ≈ 25,000 | ≈ 27,000 |
| KV capacity, all GPUs | ≈ 1.65M tokens in one pool | ≈ 1.4M tokens in two pools |

Neither option is better in general. TP=8 wins at low load, because the weight read matters most there. It also stores the weights once instead of twice, and it has one large prefix cache. Two replicas win at high load, because all-reduce volume grows with the batch, and they survive the loss of one. The often-repeated advice "smaller TP is better for throughput" is right when you run near saturation and wrong otherwise. Measure at *your* load.

---

## 6. Context Parallelism

### 6.1 The duplicated cache

TP splits the KV cache by head. Once every rank has one KV head, more ranks only add copies. For an MLA model at TP=8, all eight GPUs hold the same latent cache, and seven eighths of the KV memory is wasted.

### 6.2 Decode context parallelism

DCP splits the cache along the *token* dimension inside the TP group:

```
vllm serve deepseek-ai/DeepSeek-R1 -tp 8 -dcp 8
```

Each token's KV is stored on exactly one of the eight ranks. In attention:

1. **Share the queries.** Under TP, each rank normally has only its own query heads. With DCP, the tokens those heads must attend to are spread over all ranks, so every rank needs the queries of *all* heads in the group. They are gathered, or the query projection is simply computed in full on every rank.
2. **Attend locally.** Each rank computes attention of all those heads over the tokens it stores, and gets a partial output together with its softmax statistics.
3. **Combine.** Each rank collects the partial results for its own heads and merges them with the same online-softmax arithmetic that FlashAttention uses between tiles (File 02 §3.2).

The merge in numbers, for one head and two ranks. Rank 0 stores tokens with scores 2.0 and 1.0, and rank 1 stores tokens with scores 3.0 and 0.5:

```
rank 0:  l0 = log(e^2.0 + e^1.0) = 2.313     o0 = weighted average of its two V vectors
rank 1:  l1 = log(e^3.0 + e^0.5) = 3.079     o1 = weighted average of its two V vectors
weights: w0 = e^2.313 / (e^2.313 + e^3.079) = 0.317,   w1 = 0.683
output:  0.317 · o0 + 0.683 · o1             identical to attention over all four tokens
```

The result is mathematically exact. Each rank sends one output vector and one number per query and head. The size of the exchange depends on the number of *query* tokens and not on context length, a good trade in decoding, where queries are few and context is long.

**What it costs.** For DeepSeek-V3 with 128 query tokens, the queries are about 19 MB per layer (128 heads of 576 values in BF16) and the outputs about 17 MB (128 heads of 512 values). Moved over NVLink 4 at 450 GB/s, that is roughly 80 µs per layer or 5 ms per step. This is not negligible in a 20 ms step. In return, the same GPUs hold eight times as many tokens. If the pool was the bottleneck, throughput rises far more than step time. If it was not, DCP only makes things slower.

### 6.3 Interleaving

Which rank gets which token? If each took a contiguous range, a growing sequence would put all new tokens on the last rank, and memory and work would become unbalanced. vLLM **interleaves** instead: tokens are dealt out in small groups in round-robin order, so future tokens are distributed automatically. The idea is described in the Helix Parallelism paper (arXiv 2507.07120), and the vLLM documentation credits Chao Hong of Moonshot AI for proposing it. The interleave size is configurable, and disaggregated setups must use the same value on both sides or convert during transfer.

### 6.4 Choosing the size

DCP is limited to the duplication factor, `TP / KV heads`. The recommended procedure is to raise TP until latency is satisfactory, then raise DCP to remove duplication.

| Model | KV heads | Layout | Copies without DCP | With DCP |
|---|---|---|---|---|
| DeepSeek-R1 | 1 (MLA) | TP=8, DCP=8 | 8 | 1 |
| Kimi-K2 | 1 (MLA) | TP=16, DCP=16 | 16 | 1 |
| Kimi-K2 | 1 (MLA) | TP=16, DCP=8 | 16 | 2, with DCP traffic inside one node |
| Qwen3-235B | 4 | TP=8, DCP=2 | 2 | 1 |

The third row is a useful compromise. Keeping two copies wastes half the cache but keeps the extra communication on NVLink.

### 6.5 Prefill context parallelism

PCP splits a long *prompt* over GPUs, to shorten its time to first token. Each GPU computes Q, K, and V for its part of the prompt, all K and V are gathered, and each GPU computes attention for its own queries against everything. When even the gathered K and V are too large, they can be passed around a ring in pieces. A rough estimate shows the potential and the limit. A 100,000-token prompt on one rank of a DeepSeek-class model needs about `2 · 37e9 · 100,000 = 7.4 × 10¹⁵` FLOPs, 6 seconds at 1.2 PFLOP/s effective. With PCP=4 the computation takes 1.5 seconds. Gathering the MLA cache, 1,152 bytes per token and layer, moves only 115 MB per layer, a quarter of a millisecond over NVLink. For models with a compact cache, PCP scales almost linearly. For a GQA model with 4 KB per token and layer, the exchange is larger but still small beside the computation. The hard part is not bandwidth. Chunked prefill, prefix caching, and speculative decoding all assume that one rank sees every token in order.

In vLLM 0.36 this is still under development. The documented configuration is DeepSeek-V4.1-Flash on ROCm, in eager mode, without prefix caching or speculative decoding. SGLang offers prefill CP for more models.

---

## 7. Pipeline Parallelism

### 7.1 Mechanics

PP assigns consecutive layers to stages. Stage 0 embeds the tokens and runs the first group of layers, and the last stage runs the final norm and the LM head. Between stages, the hidden states of the step are sent once: `n · d_model · 2` bytes, or 4.2 MB for 256 tokens. Compared with 160 all-reduces per step this is almost nothing, and it tolerates slow links.

Each stage holds the weights *and the KV cache* of its layers only.

### 7.2 What PP does not do

It does not make a single request faster. Each token still passes through all layers in sequence, plus the transfers. With one batch, only one stage works at a time. PP becomes efficient when at least `P` batches are in flight, so it needs load (File 04 §26).

### 7.3 Uneven stages

Layers need not be divided equally. LLaMA-3 70B on three GPUs becomes 27, 27, and 26 layers, and the last stage also carries the LM head. By default vLLM balances the counts, and the environment variable `VLLM_PP_LAYER_PARTITION` sets them by hand. This is useful when one GPU has less memory, or when an embedding table or a vision encoder occupies the first stage.

The slowest stage sets the pace of the whole pipeline, and the stage with the least free memory sets the KV capacity. A pipeline of 28, 26, and 26 layers has 8% more work in its first stage than in the others, and it loses that 8% everywhere.

### 7.4 When to use it

- The model needs more GPUs than one NVLink domain has: TP within the node, PP across nodes.
- GPUs without NVLink.
- GPU counts that do not divide the head count. `PP = 3` works where `TP = 3` does not, because layers can be divided unevenly.

```
vllm serve <model> --tensor-parallel-size 8 --pipeline-parallel-size 2   # 16 GPUs, 2 nodes
```

For large MoE models, data plus expert parallelism has largely replaced PP. SGLang's recipes still use deep pipelines for long-context *prefill* pools, where throughput matters more than latency and prompts keep every stage busy.

---

## 8. Data Parallelism

For a dense model, data parallelism is replication. Each rank has its own engine core, scheduler, and KV pool. One command starts them all behind a single endpoint:

```
vllm serve <model> --data-parallel-size 4 --tensor-parallel-size 2     # 8 GPUs
```

### 8.1 Three ways to balance load

| Mode | Who chooses the rank | Endpoints | Good for |
|---|---|---|---|
| **Internal** (default) | vLLM's API servers, from each rank's running and waiting counts | One | One node, or simple multi-node setups |
| **Hybrid** (`--data-parallel-hybrid-lb`) | An external balancer picks the node; each node's API servers pick a local rank | One per node | Medium to large deployments |
| **External** (`--data-parallel-rank`) | Your router, for every rank | One per rank | Large deployments with cache-aware routing |

Internal balancing knows queue lengths and not cache contents. With conversational traffic, that scatters a session's turns over the ranks and lowers the hit rate. If prefix reuse matters, use the hybrid or external mode with a prefix-aware router (File 07).

For dense models, separate vLLM instances behind a router are equivalent to external DP and simpler to operate. The `--data-parallel-*` options are needed only when ranks must cooperate, as in MoE models.

**What the wrong mode costs.** Take 8 ranks and conversations with 20 turns, each turn resending an average of 10,000 tokens of history. Under perfect affinity, every turn after the first finds its history. If turns are spread at random, the next turn lands on the rank that served the previous one with probability 1/8, and otherwise finds at best an older prefix. Averaged over the conversation, the expected share of history tokens found is only about 54%, compared with nearly all of them. If new user input is 5% of the prompt, uncached prefill work grows from about 5% to about 49% of prompt tokens, roughly tenfold. No kernel optimization can compensate for that.

### 8.2 Scaling the front end

By default there is one API server process per DP rank. At high request rates, tokenization and HTTP handling can saturate them before the GPUs are busy. `--api-server-count` sets the number explicitly.

### 8.3 Limits are per rank or per server

`--max-num-seqs` applies to each rank. The queue limits `--max-num-queued-reqs` and `--max-num-queued-tokens` apply to the *whole server*. With DP=4 and `--max-num-seqs 256`, a queue limit of 256 would keep three quarters of the capacity idle.

---

### 8.4 The price of splitting the pool

Several small replicas behave worse than one large one with the same total capacity, for a statistical reason. Random arrivals produce short bursts. In one large pool, a burst is absorbed by slack elsewhere in the same pool. With separate ranks, one can be full while its neighbor is idle, unless the balancer reacts instantly.

The effect is easy to see with memory. Suppose demand per rank fluctuates by 20% around its mean, independently. Eight separate ranks must each keep 40% headroom to be safe at two standard deviations. A single pool serving the combined demand fluctuates by only `20% / √8 ≈ 7%` and needs 14%. The same hardware serves about a quarter more traffic when it is pooled.

Good balancing recovers most of this loss for *new* requests, because they can go to the emptiest rank. It cannot help requests already running, whose growth stays where it started, and prefix affinity works against it. This is a point in favor of wider TP, or of TP with DCP for MLA models (§16), that throughput measurements on uniform synthetic load do not reveal. Benchmark with bursty, realistic arrivals (File 11).

---

## 9. MoE Layers: Two Ways to Split

An MoE layer with 256 experts can be distributed in two ways.

**Tensor-parallel experts**, vLLM's default without `--enable-expert-parallel`. Every GPU holds a slice of *every* expert. All GPUs process all tokens and add their partial results. The communication is an all-reduce whose size does not depend on how many experts a token uses. It is simple and perfectly balanced. It does not scale, because every GPU must see every token.

**Expert-parallel**, with the flag. Every GPU holds *complete* experts, a few each. Tokens travel to the GPUs that hold their experts, and the results travel back.

```
TP experts:  GPU 0 [¼ of e0, ¼ of e1, … ¼ of e255]     all tokens visit all GPUs
EP experts:  GPU 0 [e0 … e63]  GPU 1 [e64 … e127] …    each token visits ≤ 8 GPUs
```

| | TP experts | EP |
|---|---|---|
| Tokens each GPU computes | All tokens in the group's batch | Only those routed to it |
| Communication per token | `d_model`, reduced over the group | `k · d_model` out and back |
| Load balance | Perfect | Depends on routing |
| Efficient size | One node | Tens to hundreds of GPUs |

**Where the volumes cross.** Let each of `g` GPUs hold `n` tokens. With tensor-parallel experts under data-parallel attention, every GPU first gathers all `g · n` tokens and then takes part in reducing all `g · n` outputs. With EP, a GPU sends its `n` tokens to `k` experts and receives `k` results. In BF16 with FP8 dispatch, per GPU and layer:

```
TP experts:  ≈ 2 · g · n · d · 2 bytes      = 4g  · n·d     (gather + reduce)
EP:          ≤ n · k · d · (1 + 2) bytes    = 24  · n·d     for k = 8
```

| GPUs in the group | TP experts | EP (upper bound) |
|---|---|---|
| 4 | 16 | 24 |
| 8 | 32 | 24 |
| 16 | 64 | 24 |
| 72 | 288 | 24 |

(in units of `n · d_model` bytes.) At eight GPUs the two are close. EP pulls ahead as the group grows, because the traffic per token stays bounded by `k`, while each additional GPU adds memory bandwidth for the experts.

---

## 10. Expert Parallelism in Detail

### 10.1 The layer, step by step

```
1. gate       router logits → top-k expert IDs and weights           local
2. dispatch   send each token's hidden state to its experts' GPUs    all-to-all
3. compute    grouped GEMM over the tokens received, per expert      local
4. combine    send results back; weighted sum                        all-to-all
   shared expert (if any) runs on the original GPU, overlapped with 2–4
```

### 10.2 Why it goes with data-parallel attention

If every rank runs attention for its *own* requests with its own KV cache, then attention needs no communication, the MLA cache is not duplicated, and a rank's batch is small enough to be fast. Only the MoE layers mix. In vLLM:

```
vllm serve deepseek-ai/DeepSeek-V3-0324 \
    --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel
```

Attention weights are copied to all eight GPUs. For DeepSeek-V3 they are a small part of the total, about 10 GB per GPU. The experts are split eight ways.

With `TP=2, DP=4`, attention is tensor-parallel in pairs, and the experts are still spread over all eight. This is useful when attention weights or one rank's KV need more than one GPU.

### 10.3 Volume, worked

One rank with `n = 128` decode tokens, `d_model = 7168`, `k = 8`, FP8 dispatch and BF16 combine, moves at most 22 MB per layer. For the 58 MoE layers of DeepSeek-V3:

| Link | Bandwidth per GPU | Per layer | Per step |
|---|---|---|---|
| InfiniBand 400 Gb/s | 50 GB/s | 440 µs | 26 ms |
| NVLink on H100/H200 | 450 GB/s | 49 µs | 2.8 ms |
| NVLink on B200, GB200/GB300 NVL72 | 900 GB/s | 24 µs | 1.4 ms |

On a small group, some experts are local and the volume is lower. On one 8-GPU node, an eighth of the tokens stay at home.

This table explains the attraction of rack-scale NVLink. On a 72-GPU rack, EP72 communicates at the same speed as EP8 inside a server. Over InfiniBand the same layout spends most of a step on the network.

### 10.4 Why wider is faster

The network makes wide EP expensive. The reason to pay for it is the *weight read*. An expert of DeepSeek-V3 has `3 · 7168 · 2048 ≈ 44` million parameters, 44 MB in FP8. In every step, a GPU must read each of its experts that received at least one token, which in practice means all of them:

| Layout | Experts per GPU and layer | Bytes read per step (58 layers) | Time at 4.8 TB/s |
|---|---|---|---|
| EP8 | 32 | 82 GB | 17 ms |
| EP32 | 8 (9 with redundancy) | 20 GB | 4.3 ms |
| EP72 | 4 | 10 GB | 2.1 ms |
| EP144 | 2 | 5 GB | 1.1 ms |

At EP8, reading experts alone takes 17 ms per step no matter how few tokens are processed, so an ITL below 20 ms is out of reach. At EP144 the read nearly vanishes.

The second effect is batch size per expert. With `N` tokens in the whole group, an expert receives `N · 8 / 256 = N / 32` tokens on average:

| Group | Tokens per rank | N | Tokens per expert |
|---|---|---|---|
| EP8 | 64 | 512 | 16 |
| EP72 | 64 | 4,608 | 144 |
| EP144 | 64 | 9,216 | 288 |

Around 200 to 300 tokens are needed to use the compute of an H200 fully (File 01 §2.2). At EP8, the expert GEMMs run at a small fraction of peak. Only a wide group collects enough tokens. Wide EP is therefore not mainly about fitting the model into memory. It turns a sparse model, which wastes bandwidth on a small group, into an efficient one.

### 10.5 Lockstep

All ranks take part in every all-to-all, so all must run the same number of layers at the same time. Idle ranks run dummy batches, and batches are padded to a common size when graphs require it. The DP coordinator tracks global activity. The scheduling consequences, including prefill hold, are in File 04 §27.

---

## 11. How DeepSeek Served DeepSeek-V3

In early 2025, DeepSeek published an overview of its inference system for V3 and R1 on H800 nodes with 8 GPUs each. It remains the best-documented large EP deployment.

| | Prefill unit | Decode unit |
|---|---|---|
| Nodes, GPUs | 4 nodes, 32 GPUs | 18 nodes, 144 GPUs |
| Layout | EP32, DP32 | EP144, DP144 |
| Routed experts per GPU | 9 | 2 |
| Redundant experts | 32 | 32 |

They reported an average of about 73.7K input tokens per second per prefill node, including cache hits, and 14.8K output tokens per second per decode node. 56% of input tokens were cache hits.

What can be learned from it:

- **Prefill and decode want different widths.** Prefill has thousands of tokens per GPU, so nine experts per GPU still get large batches. Decode has few, and spreading the experts very thin turns weight reads into parallel ones.
- **The minimum decode unit is large.** 144 GPUs are one failure domain and one scaling unit. Smaller operators rarely want that.
- **Redundant experts are standard**, not an afterthought (§14).
- **Overlap hides the network** (§13).

(File 02 noted that "EP128" and "DualPipe", found in many summaries, are wrong for inference. DualPipe is a training pipeline schedule.)

Open-source engines reproduced this class of result during 2025, and since then hardware has changed the calculation. On NVL72 racks, one rack holds a complete deployment within a single NVLink domain, with narrower EP and no InfiniBand in the MoE path.

---

## 12. All-to-All Backends

`--all2all-backend` selects the implementation:

| Backend | Use |
|---|---|
| `auto` (default) | Picks `flashinfer_nvlink_one_sided` on supported Blackwell and Rubin NVLink topologies with supported formats, and `allgather_reducescatter` otherwise |
| `allgather_reducescatter` | Works everywhere. Every rank receives *all* tokens and picks what it needs, so volume grows with the group |
| `deepep_high_throughput` | DeepEP for prefill: compact layout, dynamic shapes, no CUDA graphs |
| `deepep_low_latency` | DeepEP for decode: fixed layout, compatible with CUDA graphs, uses RDMA from the GPU |
| `flashinfer_nvlink_one_sided`, `…_two_sided` | Direct writes over NVLink, including across the nodes of an NVL72 rack |
| `mooncake_ep` | Mooncake's low-latency kernels with elastic buffers |
| `mori` | AMD's implementation |

Two practical points. First, the default fallback, `allgather_reducescatter`, is correct but slow for wide EP. If you run EP across nodes with InfiniBand and have not installed DeepEP, you are probably using it. Check the startup log. Second, DeepEP's two modes suit different phases, and one instance can use only one. This is another reason why large MoE deployments separate prefill and decode.

A newer class of kernels merges steps 2 to 4 of the MoE layer into **one** GPU kernel: tokens are computed while others are still arriving, and results are sent as soon as they are ready. They are called MegaMoE or fused MoE-EP kernels and are selected through `--moe-backend`. The framework then sees no separate all-to-all at all (File 10).

---

## 13. Dual Batch Overlap

### 13.1 The idea

While a rank waits for the network, its compute units are idle. If there are *two* half-batches, one can compute while the other communicates:

```
Compute:  | attention A | experts B | attention B | experts A | …
Network:  | dispatch B  | dispatch A| combine B   | combine A | …
```

If communication takes no longer than the computation beside it, it disappears from the step time.

### 13.2 In vLLM

`--enable-dbo` splits the batch and runs the model in **two threads**, each with its own half ("microbatch"). At each communication point the running thread launches its transfer on a separate CUDA stream and yields, and the other continues. Only one thread is ever active. The threads are a way to write two interleaved executions of the same model code without turning it into a state machine. In a captured CUDA graph the interleaving is recorded, and replay needs no threads.

Requirements and settings:

- For MoE: DP > 1, `--enable-expert-parallel`, and a DeepEP backend. The schedule is `dispatch-combine-overlap`.
- For TP on a single DP rank without EP: the same machinery overlaps **all-reduces** (`all-reduce-overlap`). It helps prefill-heavy steps, where §5.1 showed large all-reduce times.
- `--dbo-decode-token-threshold` and `--dbo-prefill-token-threshold` set the minimum batch size. Below it, splitting costs more than it saves.
- All ranks must agree on whether to split a step, since the all-to-alls have to match.
- It cannot be combined with LoRA, pipeline parallelism, or hybrid-attention models.

### 13.3 Timing, worked

One MoE layer with 128 tokens per rank. Computation (attention, gate, experts) takes 270 µs in one piece and about 300 µs when split into halves.

| | InfiniBand, 50 GB/s | NVLink 5, 900 GB/s |
|---|---|---|
| Communication | 440 µs | 24 µs |
| Without overlap | 270 + 440 = 710 µs | 270 + 24 = 294 µs |
| With overlap | max(300, 440) ≈ 440 µs | max(300, 24) = 300 µs |
| Change | **38% faster** | 2% slower |

Over InfiniBand, overlap hides all of the computation behind the network. Over NVLink there is nothing to hide, and splitting costs a little. Between these extremes the token thresholds decide step by step.

### 13.4 What to expect

The benefit is largest when communication and computation take similar times, which means EP over InfiniBand. On fast NVLink there is less to hide. Two halves also mean smaller GEMMs and twice the launches. SGLang has the same feature under the name *two-batch overlap*, and a *single-batch* variant that overlaps the shared expert and other work within one batch.

---

## 14. Expert Load Balancing

### 14.1 The problem

Experts are not equally popular, and popularity depends on the traffic: code activates different experts than poetry does. In a synchronized layer, everyone waits for the GPU with the most tokens. If one GPU receives twice the average, the expert computation takes twice as long.

```
balancedness = mean tokens per GPU / max tokens per GPU        1.0 is perfect
```

### 14.2 Redundant experts

EPLB, published by DeepSeek, keeps extra copies of hot experts and assigns experts to GPUs so that expected loads are equal. With 256 experts, 32 redundant slots, and 144 GPUs, each GPU holds 288 / 144 = 2. Tokens for a replicated expert are split among its copies.

### 14.3 In vLLM

`--enable-eplb` turns it on, and `--eplb-config` controls it:

| Setting | Default | Meaning |
|---|---|---|
| `window_size` | 1,000 | Steps over which load is recorded |
| `step_interval` | 3,000 | Steps between rearrangements |
| `num_redundant_experts` | Smallest valid number | Extra slots; each costs memory for one expert per MoE layer |
| `use_async` | true | Compute the plan and move weights in the background |
| `log_balancedness` | false | Useful for diagnosis, at some communication cost |

Rearranging means moving gigabytes of expert weights between GPUs while serving. The asynchronous mode copies layer by layer into spare buffers and switches over between steps, so users see little or nothing.

### 14.4 How much imbalance to expect

Two effects add up.

**Chance.** Even with equally popular experts, tokens fall unevenly. If a GPU expects `μ` token-expert assignments, the spread is about `√μ`, and the busiest of `G` GPUs has roughly `μ + √(2 ln G) · √μ`. For 64 tokens per rank and `k = 8`, `μ = 512`. At `G = 144` the busiest GPU has about 583, so balancedness is at best 0.88. Larger batches reduce this effect, and nothing else does.

**Popularity.** Suppose one expert attracts three times the average. At EP8 it is one of 32 on its GPU, whose load rises by 6%. At EP144 it is one of two, and the load doubles. Balancedness falls to about 0.5, and half of all expert compute in the cluster is wasted. With two extra copies of this expert, each copy handles an average share, and the effect disappears.

### 14.5 When it matters

At EP8, each GPU holds 32 experts and random variation averages out. At EP144 with two experts per GPU, imbalance is severe. As a rule, enable EPLB when a GPU holds fewer than about ten experts, or when `log_balancedness` shows values below 0.8.

---

## 15. Elasticity and Failure

### 15.1 Failure domains

If any GPU in a TP, PP, or EP group fails, the group's collectives never complete. vLLM's executor watches its worker processes and shuts the engine down when one dies, and requests in flight are lost. Recovery means a restart: loading weights, compiling, and warming up, which takes minutes for large models.

Therefore the size of the group is also a reliability decision. Suppose a GPU fails on average once in 50,000 hours. A group of 8 fails about once in nine months. A group of 144 fails about every two weeks. Large EP deployments must plan for failure as a normal event.

Restart time matters as much as failure rate. With a ten-minute restart, the group of 144 loses `10 min / 14 days ≈ 0.05%` of its time to failures, which sounds harmless. But each event takes the *entire* capacity away at once. Eighteen independent 8-GPU groups fail more often in total, about every two weeks as well, and lose 1/18 of the capacity each time. The averages are equal, and the experience of users is very different. If you run one large group, plan spare capacity elsewhere for those ten minutes.

### 15.2 Elastic expert parallelism

With `--enable-elastic-ep`, a running deployment can change its number of DP ranks through an API call (`/scale_elastic_ep`) without a full restart. New ranks load weights, join the communication groups, and receive experts through EPLB, and departing ranks hand theirs over. The options reserve capacity in advance (`--elastic-ep-max-dp-size`), and the feature requires EPLB and the Ray backend. SGLang has a comparable feature with several transport backends, including Mooncake and NIXL.

Elasticity was designed for scaling with load. Surviving an *unexpected* loss is harder, because the lost rank's experts must still exist somewhere. Redundant copies, a host-memory backup, or fast reloading provide them.

### 15.3 Practical advice

- Prefer several medium-sized groups to one huge one unless measurements show a clear benefit.
- Have the router retry failed requests on another replica. Generation can resume from the text already received, at the price of a prefill.
- Speed up restarts: keep weights on local disks, load from a peer that is still running, and persist compiled kernels (File 19).

---

## 16. TP + DCP or DP + EP for MLA Models?

Both remove duplicated cache. Here is the comparison that File 03 §15.1 promised, for one 8-GPU H200 node serving a DeepSeek-V3-class model.

| | TP=8 + DCP=8 | DP=8 + EP |
|---|---|---|
| KV capacity | ≈ 5.5M tokens, one pool | ≈ 5.5M tokens, eight pools of 0.68M |
| Longest single request | The whole pool | One rank's pool |
| Prefix cache | Shared by all requests | Separate; needs routing by prefix |
| A lone request | Fast: eight GPUs share the attention and expert work | Slower: one GPU does all of its attention, seven run dummy steps |
| High concurrency | Attention communication grows with the batch | Attention is local; scales well |
| One long prefill | Everyone shares the work | One rank works, the others wait in lockstep |
| Beyond one node | DCP traffic crosses the network | Natural |

**Rule of thumb:** latency-sensitive service at low to moderate concurrency, or very long contexts: TP + DCP. Maximum throughput at high concurrency, or more than one node: DP + EP. In between, use hybrids such as `TP=2, DP=4`, or measure both. Switching requires only a restart.

---

## 17. Processes and Control Flow

A vLLM server is a set of processes:

```
API server(s)        HTTP, tokenization, multimodal preprocessing, detokenization
   │  ZMQ
Engine core(s)       scheduler and KV cache manager; one per DP rank
   │  shared-memory queue (same node)
GPU workers          one per GPU; TP × PP per engine core
DP coordinator       only if DP > 1: load statistics, wake/pause of MoE ranks
```

| Layout | API servers | Engine cores | Workers | Coordinator | Total |
|---|---|---|---|---|---|
| TP=4 | 1 | 1 | 4 | – | 6 |
| TP=2, DP=4 | 4 | 4 | 8 | 1 | 17 |
| TP=1, DP=8, EP | 8 | 8 | 8 | 1 | 25 |

**One step of a DP=8 EP deployment, in order:**

1. Each of the eight engine cores calls its own scheduler. Rank 3 has nothing to run and prepares a dummy step.
2. Each engine core writes its decision to its worker's shared-memory queue.
3. The eight workers exchange a few integers over a CPU-side all-reduce: how many tokens do I have, can I use a CUDA graph, may the batch be split? They now agree on a padded batch size and an execution mode.
4. Every worker runs the model. In each MoE layer all eight meet twice, in dispatch and combine.
5. Each worker samples for its own requests. Nothing about tokens is shared between DP ranks.
6. Results return to each engine core, which updates its own requests, and then to the API server that owns the client connections.
7. Every few dozen steps, the ranks check whether *all* are idle. If so, the coordinator lets the group pause until the next request arrives anywhere.

With asynchronous scheduling, steps 1 and 2 for the next iteration happen while step 4 is running. The agreement in step 3 can only be overlapped, not avoided, which is why it is kept to a few integers on the CPU.

Each engine core and each worker keeps one CPU core busy. Allow at least as many *physical* cores as processes, and more for multimodal preprocessing. CPU starvation is among the most common reasons for poor GPU utilization in containers with a tight CPU limit.

The engine core sends each step's `SchedulerOutput` to all workers through a **shared-memory ring buffer**: written once, read by every worker, with no copies through sockets. Workers cache request state, so the message contains only changes (File 04 §31). Only one worker, the last PP stage's first rank, returns sampled tokens.

---

## 18. Launching Across Nodes

**Multiprocessing backend.** Run `vllm serve` on every node. The first owns the endpoint, and the others run with `--headless`:

```
# node 0
vllm serve $MODEL --data-parallel-size 16 --data-parallel-size-local 8 \
    --data-parallel-address 10.0.0.1 --data-parallel-rpc-port 13345 --enable-expert-parallel
# node 1
vllm serve $MODEL --headless --data-parallel-size 16 --data-parallel-size-local 8 \
    --data-parallel-start-rank 8 \
    --data-parallel-address 10.0.0.1 --data-parallel-rpc-port 13345 --enable-expert-parallel
```

This suits Kubernetes, where a LeaderWorkerSet or a similar controller starts one pod per node.

**Ray backend** (`--distributed-executor-backend ray`, or `--data-parallel-backend ray`). One command on one node starts everything on an existing Ray cluster. It is convenient for interactive use, for clusters that already run Ray, and for elastic EP.

**A checklist before the first multi-node start:**

1. All nodes can ping each other on the *data* network, and `VLLM_HOST_IP` or the `--data-parallel-address` uses it.
2. `ibstat` shows active links at full speed on every node.
3. A small all-reduce test over all GPUs gives the expected bandwidth. Do this with the same container as the server.
4. `NCCL_DEBUG=INFO` shows `NET/IB` and GPUDirect RDMA rather than `NET/Socket`.
5. The model is present at the same path on every node, with identical checksums.
6. `/dev/shm` is large enough, and memory locking is unlimited (`ulimit -l unlimited`), which RDMA needs.
7. The server starts with `--load-format dummy`, which tests everything except the weights within a minute or two.

Most failed first attempts are caught by items 3 and 4.

In both cases every node needs the *same* container image, the same model path, and matching environment variables. Many "distributed bugs" are version differences between nodes.

---

## 19. The Interconnect Hierarchy

| Link | Bandwidth per GPU (one direction) | Latency | Carries |
|---|---|---|---|
| HBM (for comparison) | 3–19 TB/s | ~0.5 µs | Everything local |
| NVLink 4 (H100, H200) | 450 GB/s | ~1–2 µs | TP, DCP, EP in a node |
| NVLink 5 (B200, B300, NVL72) | 900 GB/s | ~1–2 µs | The same, across a rack on NVL72 |
| NVLink 6 (Rubin) | 1.5 TB/s | ~1–2 µs | The same |
| PCIe 5.0 ×16 | ~50–60 GB/s in practice | ~1–3 µs | Offloading, KV staging |
| InfiniBand or RoCE, 400–800 Gb/s | 50–100 GB/s | ~2–5 µs plus software | PP, EP, KV transfer |

Each step down costs roughly a factor of ten in bandwidth, so each kind of traffic should stay as high in the table as possible:

1. TP and DCP never leave the NVLink domain.
2. EP stays inside if the domain is large enough. Otherwise use overlap and compression.
3. PP and KV transfer can cross nodes.
4. Plain replicas need nothing.

NVL72-class systems changed the first two rules by making the domain nine times larger. vLLM treats a rack as several hosts, whose GPUs can map each other's memory ("multi-node NVLink", MNNVL). This needs the IMEX service on the hosts, and without it the software falls back to slower paths without failing. On AMD's Helios racks, UALink over Ethernet plays the corresponding role.

---

## 20. Vocabulary Parallelism and Sampling

The embedding table and LM head are split by vocabulary: with 128K tokens and TP=8, each rank has 16K rows.

**Embedding.** The rank that owns a token looks it up, the others contribute zeros, and an all-reduce combines them.

**Logits.** Each rank computes scores for its slice of the vocabulary. Sampling needs the whole distribution. The simple approach is to gather all logits on every rank: 128K values in 4 bytes, 512 KB per token, 128 MB for 256 requests. Every rank then does the *same* sampling work, to be sure that all agree on the result.

Model Runner V2 can divide the work differently: it shards the **batch**. With an all-to-all, rank `i` receives the *complete* logits of its share of the requests and samples only those, and then the ranks exchange the resulting token IDs. The volume per rank drops by the TP degree, and so does the sampling work. All ranks compute the same assignment from data that they already share, so no coordination is needed.

Only positions that need a token are processed: one per decoding request, and none for a prefill chunk that is not the last. For small models with large vocabularies this part of the step is worth watching, since it does not shrink with more layers.

---

## 21. Loading Weights

A 1.6-trillion-parameter checkpoint in mixed FP4 and FP8 is close to a terabyte. How it reaches the GPUs determines startup time.

- **Each rank reads only what it needs.** Safetensors files are memory-mapped, and column- or row-parallel layers copy just their slice. EP ranks skip experts they do not host.
- **The storage path is the bottleneck.** At 5 GB/s from network storage, 700 GB take over two minutes, *per node*. Local NVMe arrays reach 20 GB/s and more.
- **Faster paths.** Streaming loaders fetch from object storage with many parallel connections. Peer loading copies weights over RDMA from a running replica, usually the fastest option when one exists. `--load-format` selects the loader.
- **Pre-sharded checkpoints** store one file per rank and avoid repeated reads, but tie the files to one layout.

**A startup budget** for a 700 GB model on an 8-GPU node:

| Phase | Network storage, 5 GB/s | Local NVMe, 20 GB/s | From a peer, 100 GB/s |
|---|---|---|---|
| Read weights | 140 s | 35 s | 7 s |
| Repack, copy to GPUs | 20 s | 20 s | 10 s |
| Compile kernels, `torch.compile` | 60–180 s cold, ~10 s cached | same | same |
| Capture CUDA graphs, warm up | 30–60 s | same | same |
| **Total with warm caches** | **≈ 3.5 min** | **≈ 1.8 min** | **≈ 1.2 min** |

After weights, compilation is the largest item, and it is the easiest to remove. Persist `VLLM_CACHE_ROOT` on a volume that survives restarts (File 19).

While loading, vLLM also applies quantization formats, fuses separately stored projections (Q, K, V into one matrix), and repacks experts for the chosen kernels. A few kernels keep weights in a special layout that temporarily needs extra memory.

---

## 22. Quantization and Parallelism

Quantization multiplies the effect of parallelism, but details matter when tensors are split.

- **Per-tensor scales** are copied to every rank. **Per-channel** scales are split like the outputs for column-parallel layers and replicated for row-parallel ones.
- **Block formats** (AWQ and GPTQ groups, NVFP4's 16-element blocks, MXFP4's 32) must not be cut inside a block. This restricts which TP degrees work with some checkpoints.
- **Dynamic activation scales** for row-parallel layers would have to be computed over the full input, which no rank has. The usual solution is a scale per rank for its own slice, or static scales.
- **Dispatching in FP8** halves EP traffic, because the activations are quantized *before* they travel. This needs a model whose experts expect block-scaled FP8 inputs, as DeepSeek's do.

**An example of a block constraint.** An NVFP4 expert has a hidden size of 2,048, quantized in blocks of 16 along the input dimension. Under TP=8 each slice has 256 inputs, 16 whole blocks, which works. A hypothetical layer with 1,000 inputs could not be split four ways, since 250 is not a multiple of 16. The loader reports such cases as errors about shapes that are not divisible. The remedy is a different TP degree or EP, which never cuts an expert.

A smaller model can also change the best layout. If FP4 lets a model fit on four GPUs instead of eight, two replicas at TP=4 become possible, with less communication and better availability.

---

## 23. CUDA Graphs and Collectives

A captured graph replays a whole forward pass without CPU involvement (File 09). In a parallel group this adds conditions:

- **Collectives must be capturable.** Custom all-reduce kernels and recent NCCL versions are. DeepEP's high-throughput mode is not, and the low-latency mode is.
- **All ranks must replay the same graph** at the same time. In MoE deployments, ranks have different batch sizes, so they agree on the largest, and all pad to the matching capture size. One rank with 100 requests makes seven ranks with 10 run at 104.
- **If one rank cannot use a graph**, for example because it has a prefill step, all must run without one.

The padding cost is a hidden price of imbalance between DP ranks. An even distribution of requests improves not only the slowest rank but also the padding on all others.

---

## 24. Choosing a Topology

### 24.1 A decision procedure

1. **Compute memory.** Weights + overhead + the KV you need (File 03 §15). The result is the minimum number of GPUs per replica.
2. **Does it fit on one GPU, fast enough?** Run independent replicas. Done.
3. **Dense model within one NVLink domain?** Use the smallest TP that satisfies memory and latency, and replicate.
4. **Dense model beyond one domain?** TP inside, PP across.
5. **MoE within one domain?** Compare TP (+ DCP) with DP + EP, as in §16.
6. **MoE beyond one domain?** DP + EP, with a proper all-to-all backend, overlap, and EPLB. Consider separating prefill and decode.
7. **Tight ITL targets with long prompts?** Separate prefill and decode, and choose a layout for each.

### 24.2 Example: 70B dense, chat, two 8×H100 nodes

FP8 weights are 70 GB, so TP=2 fits with about 40 GB per GPU for KV. Latency: the weight read takes 10 ms at TP=2, 5 ms at TP=4, 2.6 ms at TP=8. With an ITL target of 30 ms, TP=4 leaves enough room for KV reads and prefill chunks. **Result:** four replicas at TP=4 behind a prefix-aware router. TP=8 would be faster at night and worse at peak.

### 24.3 Example: DeepSeek-V4-Pro class, 1.6T parameters, 49B active

FP4 experts with FP8 attention take roughly 900 GB. Options:

- **One 8×B300 node** (2.3 TB of HBM): TP=8, or DP=8 with EP, leaves over 1 TB for KV. A complete replica in a server, and the simplest choice.
- **One NVL72 rack** (20 TB): a disaggregated deployment, for example several EP8 prefill groups and one or two wide decode groups, all in one NVLink domain.
- **8×H100 nodes** (640 GB each): two nodes at least, with the MoE exchange over InfiniBand. It works, but §10.3 shows what it costs.

Fewer, larger, better-connected GPUs win for sparse models even at a much higher price per GPU, because communication and duplicated weights eat the savings.

### 24.4 Example: a hybrid model of 2.4T parameters

Qwen3.8 has 92 layers, of which 69 are linear-attention layers with a fixed state and 23 are full-attention layers with 4 KV heads. In FP8 the weights need about 2.4 TB, more than any single 8-GPU server.

- *Memory per token* is only about 92 KB, so long contexts are cheap. But each request occupies recurrent-state slots, and that pool may be the limit (File 02 §12).
- *TP and KV heads:* with 4 KV heads, TP=8 duplicates the KV of the full-attention layers. Because KV is small here, duplication hurts less than usual.
- *Layout:* 16 B300 GPUs (4.6 TB) in two nodes at least, or part of an NVL72 rack. On two nodes the choice is TP=8 with PP=2, which keeps heavy traffic inside each node, or EP over 16 GPUs with overlap. In a rack, EP16 within the NVLink domain is the obvious answer.

The recipes in the vLLM and SGLang documentation list tested layouts for such models. Start from one of them, because kernel support for hybrid attention varies by layout.

### 24.5 Example: 8 cards without NVLink

A 32B dense model in FP8 on L40S cards (48 GB): weights 32 GB. It does not leave enough KV memory on one card. TP=2 over PCIe adds about 5 to 10 ms per step at moderate batch sizes, while PP=2 adds one transfer. **Result:** four replicas at PP=2 for throughput, or TP=2 if single-request latency is more important than total output. Measure both, because PCIe topology varies between servers.

---

## 25. Disaggregated and Heterogeneous Layouts

Separate prefill and decode pools do not have to look alike.

| | Prefill pool | Decode pool |
|---|---|---|
| Bottleneck | Compute | Memory bandwidth and capacity |
| Dense model | Low TP, many instances | Higher TP for latency |
| MoE | Narrow EP, many tokens per expert | Wide EP |
| Token budget | Large | Small |
| CUDA graphs | Little benefit | Essential |
| Speculation | None | Yes |

**A rack-scale example.** An operator has one GB300 NVL72 rack for a 1.6T-parameter MoE model and agent traffic. A request has 40,000 prompt tokens of which 90% are cached, so 4,000 are computed, and 600 output tokens. The following rates are assumptions for illustration; measure your own. An EP8 prefill group computes 60,000 uncached tokens per second. A decode group produces 1,250 tokens per second and GPU within the ITL target.

| Split | Prefill limit (requests/s) | Decode limit (requests/s) | Rack serves |
|---|---|---|---|
| 3 prefill groups (24 GPUs), 48 decode | 45 | 100 | 45 |
| 5 prefill groups (40 GPUs), 32 decode | 75 | 67 | **67** |
| 6 prefill groups (48 GPUs), 24 decode | 90 | 50 | 50 |

The best split serves 50% more than the first guess. If the hit rate rises from 90% to 95%, prefill work halves, and the first split becomes the best, at up to 90 requests per second. The right layout depends on the *cache*, so prefill capacity and cache capacity should be planned together.

**Different TP sizes** on each side require re-slicing KV by head during transfer. Connectors support this for common layouts, and the physical cache layout determines the efficiency (File 03 §3.3).

**Different GPU types** are possible in principle: compute-rich GPUs for prefill, bandwidth-rich ones for decode. Constraints are KV dtype and layout, which must match or be converted, and numerics, because two chips do not produce bit-identical K and V. Vendors now build such pairs on purpose, most visibly NVIDIA's combination of Rubin GPUs with Groq-derived LPX racks. Mixed pools of ordinary GPUs remain a specialist undertaking.

**Encoders** can form a third pool for multimodal traffic (File 14).

---

## 26. Sequence Parallelism: Background

The research literature offers several schemes for very long sequences. Knowing them helps in reading papers, even though only some ideas reached the engines.

- **Ulysses** (arXiv 2309.14509): split tokens over GPUs, and before attention use an all-to-all to switch from "all heads for some tokens" to "some heads for all tokens". Afterwards switch back. The volume is moderate and independent of the number of GPUs, but parallelism is limited by the number of heads.
- **Ring Attention** (arXiv 2310.01889): split tokens, keep queries in place, and pass K and V blocks around a ring while computing. No GPU ever holds the full K and V. Bandwidth use is high, but transfers overlap with computation.
- **Helix Parallelism** (arXiv 2507.07120): during decoding, split KV over GPUs by token, and use a *different* number of GPUs for attention than for the FFN. DCP implements its central idea.

A comparison for one layer, with `n` tokens over `p` GPUs, shows how differently they use the network:

| Scheme | Bytes per GPU and layer | Peak K and V memory per GPU | Limit |
|---|---|---|---|
| Gather all K, V (PCP) | `(p−1)/p · n · kv_bytes` | All `n` tokens | Memory |
| Ulysses | about `2 · (n/p) · d_model · 2` for Q, K, V, and output combined, times a small factor | `n` tokens for `1/p` of the heads | `p` ≤ number of heads |
| Ring | `(p−1)/p · n · kv_bytes`, in `p−1` stages | Two blocks of `n/p` tokens | Every stage must keep pace |
| DCP (decode) | Proportional to *query* tokens | `n/p` tokens | Needs few query tokens |

The first and third rows move the same amount of data. Ring Attention trades one large transfer for many small ones that overlap with computation, and in return never needs memory for the whole context. Since KV per token has shrunk by an order of magnitude with MLA and compressed attention, the memory argument for a ring has weakened, and the simple gather has become the practical choice for prefill.

The distinction that matters: Ulysses and Ring Attention were made for *training and prefill*, where there are many query tokens. Decode has few queries and a long history, and needs a different design. vLLM has no `--sequence-parallel-size` option. Documents that mention one, including an earlier edition of this file, are wrong. The supported features are PCP and DCP (§6).

---

## 27. Troubleshooting

| Symptom | Likely cause | First step |
|---|---|---|
| Hang at startup, all GPUs at 100% or 0% | A collective is waiting for a rank | `NCCL_DEBUG=INFO`; try `--disable-custom-all-reduce`; check that all ranks started |
| Hang only across nodes | Wrong network interface | Set `NCCL_SOCKET_IFNAME` and `VLLM_HOST_IP`; test with a small all-reduce script |
| Works, but far too slow | Fallback to PCIe or TCP | `nvidia-smi topo -m`; look for `NET/Socket` or missing `P2P` in NCCL logs |
| "Bus error" or shared-memory error in a container | `/dev/shm` too small | `--ipc=host` or a larger `--shm-size` |
| Low GPU utilization on all ranks | CPU limit | Compare cores with the process table in §17 |
| Out of memory on some ranks only | Uneven layers, or another process | Compare `nvidia-smi` per GPU; vLLM uses the minimum KV size over all ranks |
| MoE throughput falls as DP grows | `allgather_reducescatter` fallback, imbalance | Read the backend in the log; enable `log_balancedness` |
| Occasional slow steps on every rank | One rank is prefilling | `--enable-prefill-hold`, or separate prefill |
| Different outputs with a different TP | Floating-point reduction order | Expected in small amounts; verify quality with an evaluation, not by comparing text |

When debugging, reduce the problem: one node, then `--enforce-eager`, then a small model of the same architecture, then dummy weights (`--load-format dummy`). If the small case works, add one factor at a time.

---

**A worked diagnosis (illustrative numbers).** A team moves a MoE model from one 8-GPU node to two and expects twice the throughput. It gets 1.1×. They proceed as follows.

1. *Is it the network path?* `NCCL_DEBUG=INFO` shows `NET/IB` with GPUDirect. The path is fine.
2. *Which backend?* The startup log says `allgather_reducescatter`. On one node, `auto` had chosen a one-sided NVLink backend, and across two HGX nodes it falls back. Every rank now receives all tokens of 16 ranks over InfiniBand.
3. *Fix:* install DeepEP and select `deepep_low_latency`. Throughput rises to 1.5×.
4. *What remains?* A profile shows the compute stream waiting in dispatch and combine. They enable `--enable-dbo` with a decode threshold of 32 tokens and reach 1.7×.
5. *And the tail?* ITL has spikes on all ranks at once, whenever a long prompt arrives. `--enable-prefill-hold` halves their number. The rest would need a separate prefill pool.

None of these steps involved the model or the scheduler. In distributed serving, the first question is always which path the bytes really take.

---

## 28. vLLM and SGLang Compared

| Topic | vLLM 0.36 | SGLang 1.0 |
|---|---|---|
| EP switch | `--enable-expert-parallel` with TP and DP sizes | `--ep-size`, `--attn-dp-size` |
| Attention DP | One engine core per rank | One scheduler per DP rank inside the TP group |
| Overlap | Dual batch overlap, all-reduce overlap | Two-batch and single-batch overlap |
| Context parallelism | DCP widely supported, PCP early | DCP and prefill CP |
| Balancing | EPLB, synchronous or asynchronous | EPLB, with several algorithms |
| Elastic EP | Yes, with Ray | Yes, with several transports |
| Router | Separate projects, or external | `sgl-router` belongs to the project |

SGLang was first with a public reproduction of DeepSeek-scale EP, and its recipes for specific large models are detailed. vLLM's design keeps parallelism separate from the scheduler, which makes combinations more uniform. Many kernels underneath are the same.

---

## 29. Configuration Reference

| Option | Notes |
|---|---|
| `--tensor-parallel-size`, `-tp` | Must divide the query heads |
| `--pipeline-parallel-size`, `-pp` | Layers may be divided unevenly |
| `--data-parallel-size`, `-dp` | Global number of ranks |
| `--data-parallel-size-local`, `--data-parallel-start-rank`, `--data-parallel-address`, `--headless` | Multi-node DP |
| `--data-parallel-hybrid-lb`, `--data-parallel-rank` | Load-balancing modes |
| `--api-server-count` | Front-end processes |
| `--enable-expert-parallel` | EP over all `TP × DP` GPUs |
| `--all2all-backend`, `--moe-backend` | EP communication and expert kernels |
| `--enable-dbo`, `--dbo-schedule`, `--dbo-*-token-threshold` | Overlap |
| `--enable-eplb`, `--eplb-config` | Expert balancing |
| `--enable-elastic-ep`, `--elastic-ep-max-dp-size` | Elasticity |
| `--decode-context-parallel-size`, `-dcp` | At most `TP / KV heads` |
| `--prefill-context-parallel-size` | Limited support |
| `--distributed-executor-backend` | `mp`, `ray`, `uni`, or a class |
| `--disable-custom-all-reduce` | Force NCCL |

---

## 30. Frequently Asked Questions

**Can I use TP=3 or TP=6?** Only if the query-head count is divisible, which is rare. Use PP for odd numbers of GPUs.

**Does TP reduce time to first token?** Yes, in proportion to compute, minus all-reduce time. For a single long prompt, TP is the main tool until PCP matures.

**Is DP on one dense model better than several `vllm serve` processes?** Functionally they are the same. One DP server has one endpoint and one configuration. Separate processes restart independently, and a router can treat them individually. In production, separate processes are usually preferable.

**Why do idle GPUs show activity in my MoE deployment?** Dummy steps. As long as any rank has work, all must participate.

**How many redundant experts should I use?** Start with the minimum that vLLM computes. Increase it if balancedness stays low and memory allows. Each redundant slot costs one expert's weights *in every MoE layer*, about 2.5 GB for DeepSeek-V3 in FP8, on the GPU that holds it.

**Can prefix caches be shared between DP ranks?** Not in GPU memory. A connector with a shared store, or host-memory offloading that all ranks can read, provides indirect sharing.

**Do I need identical GPUs in a group?** Yes, in practice. The group runs at the pace of the slowest member, and the KV pool is sized by the one with the least memory. Mixing generations within a group wastes the better ones. Use different generations for different *replicas* and give the router their relative capacities.

**How much network does EP need compared with KV transfer?** Very different kinds. EP sends megabytes per layer, thousands of times per second, and latency matters. KV transfer sends gigabytes per request, occasionally, and only bandwidth matters. If both share a network card, KV bursts can delay EP messages. Large deployments give them separate cards or traffic classes.

**Does batch size per rank or in total determine efficiency?** For attention and dense layers, per rank. For experts, the total over the EP group divided by the number of experts. A wide EP group can run its experts efficiently even when each rank holds only a few dozen requests, and this is what makes low ITL and high throughput possible together.

**What is the smallest sensible EP deployment?** One 8-GPU node. Below that, tensor-parallel experts are simpler and about as fast.

**Should attention be TP=1 in EP deployments?** Usually, for MLA models. For GQA models with large attention weights, or when the KV of one rank is too small for the longest requests, TP=2 or 4 inside each DP rank is reasonable.

**What does a tensor-parallel group do when one GPU is slightly slower?** It runs at the speed of the slowest. Thermal throttling of one GPU slows the whole group. Monitor clocks per GPU, not only averages.

**How do I verify that NVLink is really used?** `nvidia-smi topo -m` shows the connection between each pair of GPUs, and `nvidia-smi nvlink --status` the state of each link. Then measure: an all-reduce of 1 GB between two GPUs should come close to the link's bandwidth. If the result is 20 to 50 GB/s, traffic runs over PCIe, often because a container lacks shared memory or a virtualization layer hides the links. This check takes five minutes and belongs into the acceptance test of every new node, together with a bandwidth test of each network card. A single slow link among 72 GPUs slows down every step of the whole deployment, and nothing in the engine's own metrics points to it directly.


---

## 31. Key Takeaways

1. **Communicate as little as possible, on the fastest link possible.** Everything else follows.
2. **TP is for latency and capacity inside an NVLink domain.** Its cost is latency-bound at small batches and bandwidth-bound at large ones.
3. **TP beyond the number of KV heads duplicates cache.** DCP removes the duplication without additional GPUs.
4. **DP is free for dense models and synchronized for MoE.** That difference drives scheduling, routing, padding, and failure handling.
5. **EP with data-parallel attention is the standard layout for large MoE models**, and the interconnect decides how wide it can be.
6. **Rack-scale NVLink changed the economics** by letting wide EP run without InfiniBand in the critical path.
7. **Group size is a reliability decision** as well as a performance decision.
8. **There is no universally best layout.** Load, context length, and latency targets change the answer, and switching costs only a restart. Estimate with the formulas in this file, then measure two or three candidates with your own traffic.

---

## 32. Source Pointers

- **vLLM documentation:** `docs/serving/parallelism_scaling.md`, `data_parallel_deployment.md`, `expert_parallel_deployment.md`, `context_parallel_deployment.md`; `docs/design/dbo.md`, `arch_overview.md`.
- **vLLM code:** `vllm/distributed/parallel_state.py` (groups), `device_communicators/` (custom all-reduce, all-to-all, shared-memory broadcast), `eplb/`, `elastic_ep/`; `vllm/model_executor/layers/linear.py`; `vllm/v1/executor/`; `vllm/v1/worker/ubatching.py`.
- **Papers:** Megatron-LM (arXiv 1909.08053), GPipe (arXiv 1811.06965), DeepSpeed-Ulysses (arXiv 2309.14509), Ring Attention (arXiv 2310.01889), Helix Parallelism (arXiv 2507.07120), DeepSeek-V3 technical report (arXiv 2412.19437).
- **DeepSeek's open-infra releases:** DeepEP, EPLB, and the DeepSeek-V3/R1 Inference System Overview (2025).
- **In this database:** File 03 for memory, File 04 §§26–27 for scheduling under PP and DP, File 10 for kernels, File 15 for disaggregation, File 16 for hardware.
