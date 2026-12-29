# Advanced Inference: Disaggregation, Latent Attention, KV Reuse, and the Research Frontier

> **Audience & scope:** A PRIMARY reference on the techniques that go beyond a single well-tuned server: separating prefill from decoding and when that pays, KV-centric architectures, the mathematics of latent and sparse attention, reuse of KV beyond prefixes, scheduling research, serving of reasoning models, agents, and RL, and how to judge new ideas.
>
> **Checked against:** vLLM 0.36.0, SGLang 1.0.1, and the abstracts of all cited papers. Performance figures from papers are quoted as published and refer to the baselines of their time. Tables marked as simulated come from an extension of the simulator in File 11. Last revised 2026-12-29.

---

## Table of Contents

- 1. Why Separate Prefill and Decoding?
- 2. A Request's Path
- 3. Moving the KV
- 4. When Does It Pay?
- 5. The Right Ratio
- 6. Different Hardware for Each Phase
- 7. Systems
- 8. KV-Centric Architecture
- 9. Reliability
- 10. Latent Attention in Detail
- 11. Sparse and Compressed Attention
- 12. Memory as Part of the Model
- 13. Reusing KV Beyond Prefixes
- 14. Compressing KV for Transport and Storage
- 15. Scheduling Research
- 16. Reasoning at Scale
- 17. Agents
- 18. Reinforcement Learning
- 19. Other Ways to Generate
- 20. Setting Up Disaggregation
- 21. Serving the Largest Models
- 22. Combining the Techniques
- 23. The Path of a Growing Service
- 24. What Did Not Prevail
- 25. How to Read a Systems Paper
- 26. Open Problems
- 27. For Model Designers
- 28. A Worked Frontier Deployment
- 29. Technique Overview
- 30. Troubleshooting Disaggregation
- 31. Frequently Asked Questions
- 32. Key Takeaways
- 33. Source Pointers

---

## 1. Why Separate Prefill and Decoding?

File 01 introduced the two phases. Prefill is limited by computation, decoding by memory. When both run on the same GPUs, they disturb each other in two directions:

- **Prefill delays decoding.** Each step that contains prompt tokens takes longer, and every stream in the batch feels it. In the example of File 11, a pure decode step takes 15 ms and a step with 2,048 prompt tokens 66 ms.
- **Decoding delays prefill.** Prompt tokens must share the budget and wait for a place in the steps.

Chunking (File 04 §10) makes the compromise adjustable and does not remove it. A small budget protects the streams and costs capacity, and a large one does the opposite (File 11 §9).

**Prefill-decode disaggregation** gives each phase its own servers. A *prefill server* computes the prompt and sends the KV to a *decode server*, which generates the tokens. Each side can have its own batch policy, parallel layout, and even hardware.

What it cannot do is reduce the work. All tokens still have to be computed, and a transfer is added. vLLM's documentation states in bold letters that disaggregated prefill does *not* improve throughput. The papers report large gains nevertheless. Both are right, because they measure different things, as §4 will show.

---

## 2. A Request's Path

```
            1. request
client ───► router ──────────────────────────────┐
               │ 2. to a prefill server          │ 2. to a decode server
               ▼                                 ▼
        ┌─────────────┐   4. KV blocks    ┌─────────────┐
        │   Prefill   │ ════════════════► │   Decode    │
        │ 3. compute  │   (RDMA, NVLink)  │ 5. generate │──► 6. stream to client
        └─────────────┘                   └─────────────┘
```

1. The router chooses a pair. For the prefill side, it looks for the best prefix hit and the shortest queue, and for the decode side, for free KV memory and batch space.
2. Both servers learn about the request. They exchange the addresses of the memory blocks.
3. The prefill server computes the uncached part of the prompt and samples the first token.
4. The KV is transferred, after each chunk or layer, or at the end.
5. The decode server adds the request to its running batch.
6. Tokens flow to the client. The first token may come from either side.

**A timeline** for one request of the chat example, with 2,000 uncached tokens, 4 GPUs per server, and 400 Gb/s per GPU:

| Time | Prefill server | Decode server |
|---|---|---|
| 0 ms | Request arrives, waits for the running batch | Request arrives. Blocks for 2,000 tokens reserved, addresses sent |
| 25 ms | Computation begins | |
| 40 ms | First layers' KV written | Data begin to arrive |
| 87 ms | Last layer, first token sampled | |
| 88 ms | Rest of the KV sent | Last blocks arrive |
| 89 ms | Blocks released after confirmation | Request marked as ready |
| 89–105 ms | | Waits for the current decode step to end |
| 121 ms | | First decode step finished: *second* token |

The transfer, 1.6 ms in total, is invisible. The hand-over costs one waiting period of about half a decode step. That is the entire overhead in a healthy system.

The *first token's* latency includes both queues, the computation, and the part of the transfer that is not overlapped. The *second* token can be delayed noticeably if the decode server is full. Measure it separately. Some dashboards show an excellent TTFT, while users look at a single word for two seconds.

---

## 3. Moving the KV

### 3.1 How much, how fast?

| Model | KV per token | 2,000 tokens | 100,000 tokens |
|---|---|---|---|
| 70B dense, FP8 | 164 KB | 0.33 GB | 16 GB |
| MLA (DeepSeek-V3), FP8 | 40 KB | 80 MB | 4.0 GB |
| Hybrid 80B (Qwen3-Next), BF16 | 25 KB + 75 MB | 125 MB | 2.6 GB |

| Link, per GPU | Rate | 70B on 4 GPUs, 2,000 tokens | 100,000 tokens |
|---|---|---|---|
| 200 Gb/s network card | 25 GB/s | 3.3 ms | 164 ms |
| 400 Gb/s | 50 GB/s | 1.6 ms | 82 ms |
| 800 Gb/s | 100 GB/s | 0.8 ms | 41 ms |
| NVLink within a rack | 900 GB/s | 0.1 ms | 5 ms |
| TCP over ordinary Ethernet | about 2 GB/s | 41 ms | 2.0 s |

Compare this with computing: 2,000 tokens take 50 ms, and 100,000 about 8 seconds. With RDMA, the transfer takes 1 to 7% of the prefill time. *Bandwidth is rarely the problem. Without RDMA, it is.*

### 3.2 Overlapping

The KV of layer 1 is final when layer 1 has been computed, long before the last layer. **Layer-wise** transfer sends it immediately. **Chunk-wise** transfer sends the KV of each finished chunk. In both cases, most of the data have arrived when the prompt is finished, and only the last piece adds latency.

The price is a longer occupation of memory on the decode side: blocks must be reserved before the data arrive. File 09 §25 calculated what this costs for long prompts, and described the policies that avoid it.

### 3.3 Push or pull

With *pull*, the decode server fetches the data when it has space. With *push*, the prefill server writes them. Pull is simpler and robust, since the receiver controls its memory. Push starts earlier. Libraries such as NIXL, the Mooncake Transfer Engine, and MoRI hide the differences between RDMA, NVLink, and TCP. vLLM offers several connectors (File 03 §17 and §18), and SGLang selects with `--disaggregation-transfer-backend`.

### 3.4 What must match

Both sides need the same model revision, KV dtype, page size, and tokenizer. The TP degree may differ if the connector can re-slice by heads. Hash seeds must agree if blocks are to be shared. A mismatch in KV scales produces *plausible nonsense* and no error. Verify every new deployment with a comparison of outputs against a single server.

---

## 4. When Does It Pay?

### 4.1 An experiment

The simulator of File 11 was extended to a cluster: eight servers, each with four H100 and a 70B model. They either work as eight *unified* replicas, or are divided into prefill and decode servers. Routing is ideal, and KV transfer runs at 50 GB/s per GPU.

*Chat: 2,000 prompt tokens, 300 output tokens.*

| Requests/s | Layout | TTFT P95 | TPOT P50 | TPOT P95 | Longest gap P95 |
|---|---|---|---|---|---|
| 60 | 8 unified | 0.33 s | 22 ms | 28 ms | 65 ms |
| 60 | 5 P + 3 D | 0.25 s | 16 ms | 16 ms | 33 ms |
| 80 | 8 unified | 0.45 s | 31 ms | 39 ms | 65 ms |
| 80 | 5 P + 3 D | 0.46 s | 18 ms | 18 ms | 36 ms |
| 90 | 8 unified | 0.54 s | 38 ms | 50 ms | 66 ms |
| 90 | 5 P + 3 D | 0.81 s | 19 ms | 19 ms | 38 ms |
| 100 | either | both leave the SLO | | | |

The maximum rate is nearly the same, about 90 to 100 requests per second. *The work is the same, as vLLM's documentation says.* But TPOT at equal load is halved, and its spread disappears.

### 4.2 It depends on the promise

Best goodput over all tested rates and layouts:

| Workload | TTFT 2 s, TPOT 50 ms | | TTFT 2 s, TPOT 25 ms | |
|---|---|---|---|---|
| | Unified | Disaggregated | Unified | Disaggregated |
| Chat (2,000 / 300) | 85 | 90 (+5%) | 49 | 90 (**+83%**) |
| RAG (6,000 / 200) | 27 | 36 (**+36%**) | 16 | 36 (**+127%**) |
| Reasoning (1,000 / 3,000) | 31 | 32 (+4%) | 24 | 26 (+10%) |

**With a relaxed TPOT, disaggregation brings little for chat and reasoning.** Interference exists and does no harm.

**With a strict TPOT, it nearly doubles the goodput** of prefill-heavy workloads. A unified server must run with a small batch, so that its mixed steps stay short. A decode server has no such steps.

**For long outputs, it hardly matters.** Prefill is only a few percent of the work and disturbs nobody.

**Could a smaller token budget achieve the same?** Partly. With a budget of 512 tokens, the unified cluster reaches the strict target for 51 instead of 49 requests per second, and TTFT P95 rises to 1.2 s. The longest pause falls from 65 to 26 ms, which is better than any other layout. But the *average* step remains slow, because prefill work is only distributed and not removed. Chunking repairs pauses, and disaggregation repairs TPOT.

This resolves the contradiction between the papers and the documentation. DistServe reports up to 7.4 times more requests *within latency constraints*. Total throughput is another quantity. Since then, chunked prefill has made the unified baseline much stronger, so do not expect the published factors today.

### 4.3 Further reasons

The simulation leaves out some effects that favour separation:

- **MoE models with wide expert parallelism.** All ranks run in lockstep, and *one* prefill anywhere delays every stream (File 09 §23). For them, disaggregation is close to mandatory.
- **Different layouts.** Prefill likes narrow EP and large batches, and decoding likes wide EP (File 05 §11).
- **Different hardware** (§6).
- **Operational clarity.** TTFT problems are solved in one pool and TPOT problems in the other.

And some that speak against it:

- Two pools fluctuate independently, and each needs its own reserve. In small installations, this eats up the gain.
- More components, more failure modes, more difficult debugging.
- Prefix caches live on the prefill side, and generated tokens on the decode side. Conversations need both (§8).

**Small clusters suffer from granularity.** With only two servers, 1 P + 1 D collapses at 22 requests per second, because one prefill server can compute at most 20. Two unified servers still deliver 20 good answers per second at this load. The ideal ratio of 2 to 1 simply cannot be built from two machines.

**A rule of thumb.** Below about eight servers for one model, tune chunked prefill first. Consider disaggregation if you have strict TPOT targets with long prompts, or a large MoE model, or dozens of servers.

---

## 5. The Right Ratio

### 5.1 A formula

A wrong ratio is worse than no disaggregation. In the chat example at 80 to 90 requests per second:

| Layout | Goodput | What happens |
|---|---|---|
| 4 P + 4 D | 13 of 80 | Prefill overloaded, queue grows |
| **5 P + 3 D** | **90 of 90** | |
| 6 P + 2 D | 38 of 90 | Decode servers full, second token late |
| 8 unified | 85 of 90 | |

The cost calculation of File 11 §7 predicts the ratio. Per request:

```
prefill work:  P · b                                        chat:  2,000 · 0.025          = 50 ms
decode work:   D · (P + D/2) · a  +  D · fixed / batch      chat:  10.5 + 14              = 25 ms

share of prefill servers = 50 / 75 = 67%   →   5.3 of 8
```

For RAG: `150 / (150 + 20 + 9) = 84%`, or 6.7 of 8. The simulation found 6 to 7. For reasoning: `25 / (25 + 122 + 141) = 9%`, 0.7 of 8, and one prefill server was best. *The formula hits the optimum in all three cases.*

### 5.2 It moves

The prefix cache changes the ratio more than anything else. With a hit rate of 60%, chat needs `20 / (20 + 25) = 45%` prefill servers instead of 67%. The simulation at 130 requests per second confirms it:

| Layout at a hit rate of 60% | TPOT P50 | Goodput |
|---|---|---|
| 3 P + 5 D | 17 ms | 131 of 131 |
| 4 P + 4 D | 19 ms | 131 of 131 |
| 5 P + 3 D, the former optimum | 45 ms, P95 over 260 ms | **71** of 131 |
| 8 unified | 25 ms | 131 of 131 |

Note the irony. Somebody improves the hit rate, the best thing one can do, and the service becomes *worse*, because more requests now reach the decode servers. Whoever disaggregates must treat the ratio as a variable. A new customer with uncached prompts shifts it back. Mornings differ from evenings.

Large operators therefore make the assignment **dynamic**. Servers can change roles within minutes if both roles use the same options. In Kubernetes, tools such as llm-d and Dynamo's planner scale the two pools separately, by queue length for prefill and by KV usage for decoding.

**A simple controller** needs only two signals and a pause:

```python
every 60 s:
    q = uncached tokens waiting per prefill server · b      # seconds of work
    u = 95th percentile of batch size / batch limit on decode servers
    if q > 1.0 s and u < 0.7:   move one decode server to prefill
    if u > 0.9 and q < 0.2 s:   move one prefill server to decode
    if q > 1.0 s and u > 0.9:   add servers, or reject at the entrance
    after a change: wait 5 minutes
```

A server that changes roles must first finish its work. A decode server stops accepting and needs about one request duration to drain, seconds for chat and minutes for reasoning. Migration (§15.3) would shorten this. The dead zone between the thresholds and the pause prevent servers from moving back and forth.

### 5.3 Hybrid forms

Between the extremes lie useful compromises:

- **Conditional disaggregation.** Short uncached remainders, for example below 512 tokens, are computed by the decode server itself. The transfer and a queue are saved, and the disturbance is small. For agents with high hit rates, *most* requests are of this kind.
- **Overflow.** If prefill servers are overloaded, decode servers help out with small chunks.
- **Partial aggregation.** TaiChi (arXiv 2508.01989) mixes servers of both types with different chunk sizes and assigns requests by their remaining latency reserve. The authors report up to 77% more goodput than pure forms when both targets are balanced.

---

## 6. Different Hardware for Each Phase

The phases need different resources, so why not buy different chips?

**The argument.** Prefill uses arithmetic and hardly any memory bandwidth. A GPU with cheap memory would do. Decoding uses bandwidth and hardly any arithmetic. Splitwise (arXiv 2311.18677) studied this with the generations of its time: 1.4 times higher throughput at 20% lower cost, or 2.35 times more throughput at equal cost and power.

**The practice.** Three things make it difficult. The chips must have compatible KV formats, and slight numerical differences are unavoidable. The ratio is fixed by the purchase, while the workload changes. And GPUs of several generations are often available anyway, while special ones must be ordered.

*A calculation with rental prices* (File 20). In the RAG example, prefill needs 150 ms and decoding 29 ms per request on H100 servers at $12 per hour. Suppose older GPUs with half of the compute and 70% of the bandwidth cost 40%, $4.80:

| Layout | Cost per request, relative |
|---|---|
| Everything on H100 | 100% |
| Prefill on H100, decoding on the older GPUs | `0.84 + 0.16 · 0.4 / 0.7 = 93%` |
| Prefill on the older GPUs, decoding on H100 | `0.84 · 0.4 / 0.5 + 0.16 = 83%` |
| Everything on the older GPUs | `0.84 · 0.8 + 0.16 · 0.57 = 76%` |

In this case, the *old GPUs for everything* are cheapest, if they meet the latency targets and are available. Claims that mixed hardware reduces costs "by a factor of two to three" do not survive such a calculation in general. Use your own prices and your own workload.

**Purpose-built pairs** exist since 2026. NVIDIA combines Rubin GPUs with *Groq 3 LPX* racks, whose processors keep all data in on-chip SRAM. They take over parts of decoding for services that sell very high speed per user. AWS has announced a similar SRAM-based system. The aim there is not low cost but a region of latency that GPUs cannot reach (File 16).

---

## 7. Systems

| System | Origin | Contribution |
|---|---|---|
| **Splitwise** (2311.18677) | Microsoft, 2023 | Phase splitting, mixed hardware and power limits |
| **DistServe** (2401.09670) | Peking University, UC San Diego, 2024 | Goodput as the objective, placement by simulation |
| **Mooncake** (2407.00079) | Moonshot AI, 2024 | A distributed KV store at the center, early rejection. In production for Kimi |
| **Dynamo** | NVIDIA, 2025 | Router with a global index of cached blocks, planner, NIXL. Works with vLLM, SGLang, TensorRT-LLM |
| **llm-d** | Red Hat, Google, IBM, and others, 2025. CNCF project | The same tasks with Kubernetes means, primarily for vLLM |
| **AIBrix**, **RBG**, **Production Stack** | ByteDance, SGLang community, vLLM community | Deployment and routing in Kubernetes |

**How do Dynamo and llm-d differ?** They solve the same problem from two directions. Dynamo comes from the *engine*: a framework with its own router, a radix tree over the blocks of the entire cluster, a KV block manager for the memory tiers, and a planner that adjusts the number of servers to latency targets. It is mostly written in Rust and works with or without Kubernetes. llm-d comes from the *platform*: it extends the Kubernetes gateway by a scheduler for inference requests and relies on standard components for scaling, rollout, and monitoring. Teams with a strong Kubernetes practice find llm-d natural, and teams that want an integrated system from one source prefer Dynamo. Both use NIXL for transfers and speak to vLLM and SGLang. Neither removes the need to understand ratios, hit rates, and targets.

**Mooncake** deserves a closer look, because its view has prevailed. It regards the *KV cache* as the central object, and prefill and decode servers as its users. The unused host memory and SSDs of all GPU servers form one pool. The scheduler, called *Conductor*, decides for each request where the largest part of the prefix lies, whether copying it is quicker than computing, and which servers can meet the latency targets. If none can, the request is rejected *before* prefill, since computing a prompt that will never be decoded is pure waste. The paper reports 75% more requests under real workloads.

---

## 8. KV-Centric Architecture

### 8.1 Who has which part?

In a disaggregated conversation, the prompt's KV originates on the prefill server, and that of the answer on the decode server. For the next turn, the prefill server needs *both*. There are three solutions:

1. **Recompute the answer** as part of the next prompt. Simple. A 300-token answer costs little, and a long one a lot.
2. **Write to shared storage.** Both sides write their blocks to a common store, and any prefill server can load them.
3. **Send it back.** The decode server returns the new KV to the prefill server.

If the decode server also keeps a cache, the transfer to it can be limited to new blocks. In a session with 50,000 tokens of history and 1,000 new ones, this reduces 8 GB to 160 MB in the dense example.

### 8.2 Compute or load?

A block can come from three sources, and the best choice changes from request to request:

```
time(local hit)   ≈ 0
time(load)        = bytes / bandwidth + waiting for the link
time(compute)     = tokens · b + waiting for the GPU
```

A router that knows all three can minimize the sum, for example by sending a request to a server with a *smaller* hit and a shorter queue and copying the missing part. Preble (arXiv 2407.00023) and Mooncake study such rules, and Dynamo and llm-d implement variants with adjustable weights.

*Example.* A prompt of 32,000 tokens arrives. Server A holds 30,000 of them, and its queue is 1.8 s long. Server B holds nothing and is free in 0.05 s.

| Choice | Wait | Copy | Compute | Sum |
|---|---|---|---|---|
| Server A, local hit | 1.80 s | – | 0.05 s | 1.85 s |
| Server B, compute everything | 0.05 s | – | 0.80 s | 0.85 s |
| Server B, copy the KV from A | 0.05 s | 0.02 s | 0.05 s | **0.12 s** |

Pure affinity is the worst choice here, and pure load balancing is mediocre. The third way requires a network and a transfer engine, and it also creates a second copy that relieves A in the future. It uses the network of A but not its GPU.

### 8.3 Hot blocks

System prompts of popular applications are needed everywhere. Replicate them. Mooncake does so automatically: each time a request is computed at a place other than that of its best hit, a copy arises there. After some time, the number of copies corresponds to demand.

---

## 9. Reliability

Every connection between servers can fail. Prepare for these cases:

| Failure | Without precautions | Remedy |
|---|---|---|
| Decode server dies during generation | Requests lost | Router repeats them on another server, with the tokens generated so far as part of the prompt |
| Prefill server dies after computing | Decode server waits forever | Timeouts, then prefill elsewhere |
| Decode server never fetches the KV | Blocks leak on the prefill side | Leases that expire |
| Network errors | Garbage or hangs | Checksums, retries, fallback to recomputation |
| Version mismatch during a rollout | Plausible nonsense | Pair only servers with equal version labels |
| One pool overloaded | The whole service fails | Rejection at the entrance, conditional disaggregation |

vLLM's `kv_load_failure_policy` chooses between error and recomputation (File 03 §18). Recomputation protects users and hides problems, so count these events and alert on them.

*What a failure costs.* A decode server with 200 running requests fails. Each has produced 150 of 300 tokens on average. If the router keeps a copy of the generated tokens, it can send all 200 requests to prefill servers again with prompt and partial answer. With a prefix hit for the prompts, this means `200 · 150 = 30,000` tokens or 0.75 s of one server, and users see a pause of about two seconds. Without such a copy, all 200 streams break off, and clients repeat them from the beginning, at the full cost of prefill *and* 30,000 decode tokens. The router's memory for this protection is negligible: a few megabytes.

**Test it.** Kill a decode server at full load, and watch how many requests fail and how long the tail stays elevated. The first attempt usually reveals a missing timeout.

---

## 10. Latent Attention in Detail

File 02 §2.4 introduced multi-head latent attention (MLA) from DeepSeek-V2 (arXiv 2405.04434). This section derives why it works, why it needs a special treatment of positions, and what engines do with it.

### 10.1 The projection

For each token with hidden state `h` (7,168 values in DeepSeek-V3), standard attention would compute keys and values for 128 heads with 128 dimensions each: `2 · 16,384 = 32,768` numbers to cache. MLA first compresses:

```
c = W_DKV · h                      512 values            (down-projection)
k_i = W_UK,i · c                   128 values for head i (up-projection)
v_i = W_UV,i · c                   128 values for head i
```

Only `c` is cached. Keys and values are linear functions of it and can be restored at any time. With the addition from §10.3, 576 instead of 32,768 values are stored, a factor of **57**. Compared with grouped-query attention with 8 KV heads of 128, which stores 2,048 values, the factor is 3.6.

The queries are compressed similarly, through 1,536 values. This saves parameters and has no influence on the cache.

### 10.2 Absorption

Restoring all keys and values for each decode step would destroy the advantage: 100,000 tokens would have to be expanded each time. But the score is a chain of matrix products, and brackets can be moved:

```
score = q_iᵀ · k_i = q_iᵀ · (W_UK,i · c) = (W_UK,iᵀ · q_i)ᵀ · c = q̃_iᵀ · c
```

One multiplies the *query* with the up-projection, once per step and head, and then compares it directly with the cached latent vectors. The same trick works for values. First add up the latent vectors with the attention weights, then expand the *result* once:

```
output_i = Σ_j α_ij · v_i(j) = W_UV,i · ( Σ_j α_ij · c_j )
```

The entire attention takes place in the compressed space. The cached vectors serve all 128 heads at once, as in multi-query attention.

### 10.3 The position problem

Rotary embeddings multiply queries and keys by a matrix that depends on the *position*. In between stands `W_UK`:

```
score = (R_m · q)ᵀ · (R_n · W_UK · c)
```

`R_n` cannot be moved past `W_UK`, because it differs from token to token. Absorption would fail. MLA's solution is to **divide** each head. Of 192 query dimensions, 128 work without any position and are compared with the latent content. The other 64 carry the rotation and are compared with a small separate key that all heads share. The scores are added:

```
score = q̃_Cᵀ · c  +  (R_m q_R)ᵀ · (R_n k_R)
cache per token: c (512) and k_R (64)
```

### 10.4 The cost in computation

Absorption saves memory traffic and costs arithmetic. Per head and cached token:

```
with expanded keys and values:   2 · 192 + 2 · 128   =   640 operations
in the latent space:             2 · 576 + 2 · 512   = 2,176 operations
```

3.4 times as many. This explains the observations of File 10 §9: MLA decoding is no longer limited by memory but nearly balanced. It also explains the different treatment in prefill. There, computation is the limit, and expanding is worthwhile as long as no long cached prefix has to be expanded too.

**The whole layer in numbers** (DeepSeek-V3: hidden size 7,168, 128 heads):

| Matrix | Shape | Parameters |
|---|---|---|
| Query down, up | 7,168 → 1,536 → 128 · 192 | 11.0 M + 37.7 M |
| Latent down | 7,168 → 576 | 4.1 M |
| Key up, value up | 512 → 16,384, twice | 8.4 M + 8.4 M |
| Output | 16,384 → 7,168 | 117.4 M |
| **Sum** | | **187 M** |
| Standard attention with 128 heads | | 470 M |

MLA thus also saves 60% of the parameters of the attention layer. In a decode step, these weights must be read as well: 187 MB per layer in FP8.

**When do KV reads dominate?** A batch of 100 requests with 10,000 tokens each reads `100 · 10,000 · 656 bytes = 656 MB` of cache per layer, three and a half times the weights. With GQA and 8 heads in FP8, it would be 2 GB.

### 10.5 Consequences for systems

- **Tensor parallelism cannot split the cache.** All heads need all of `c`. With TP=8, there are eight copies. DP attention and decode context parallelism repair this (File 05 §16).
- **Transfers are small,** which makes disaggregation easy (§3).
- **Quantization is delicate** for the 64 positional values. FP8 formats leave them in BF16.
- **The design spreads.** Kimi, GLM, Mistral Large 3, and others use it. New models usually combine it with sparse selection.

---

## 11. Sparse and Compressed Attention

The next step concerns the *number* of cached tokens that are read.

**Native Sparse Attention** (NSA, arXiv 2502.11089) showed in 2025 that sparse attention trained from the beginning loses no quality. It combines three branches: compressed summaries of blocks, a selection of the best blocks, and a sliding window. Its design follows hardware: selection works on blocks, because GPUs read contiguous memory efficiently.

**DeepSeek Sparse Attention** (V3.2) selects single tokens on the basis of MLA, 2,048 per query, by means of a cheap index (File 10 §13).

**Compressed attention** in DeepSeek-V4 stores the distant past in reduced resolution. Groups of 4 and 128 tokens are summarized. The authors state about 27% of the operations and 10% of the KV memory of V3.2 at one million tokens.

**Sharing between layers.** Cross-layer attention (CLA, arXiv 2405.12981) lets neighbouring layers use the same keys and values, which halves the cache again. The idea has reached production in other forms, such as latents that later layers take over from earlier ones, and top-k indices shared by several layers.

**The costs side by side,** per layer and new token, in BF16, with the dimensions of the respective models:

| Context | GQA (64 heads, 8 KV heads) | MLA (128 heads) | MLA + DSA |
|---|---|---|---|
| 4K | 17 MB, 0.13 GFLOP | 5 MB, 1.1 GFLOP | 3 MB, 0.6 GFLOP |
| 32K | 134 MB, 1.1 | 38 MB, 9.1 | 7 MB, 1.1 |
| 128K | 537 MB, 4.3 | 151 MB, 37 | 19 MB, 2.7 |
| 1M | 4.3 GB, 34 | 1.2 GB, 292 | 137 MB, 18 |

MLA trades memory traffic for arithmetic, and sparse selection reduces both. At one million tokens, DSA reads 31 times less than GQA. Most of its remainder is the index, which grows with the context like everything before it, only much more slowly. *Sparse selection flattens the curve and does not make it horizontal.* Compressed attention attacks this remainder.

**What engines have to do.** Each of these changes breaks an assumption. One entry per token and layer, equal page sizes, block hashes for all layers at the same position: none of this holds universally any more. The answers were the hybrid cache manager in vLLM and the unified tree in SGLang (File 03 §12, File 08 §15). *The history of inference engines since 2024 is largely the history of adapting to new attention types.*

---

## 12. Memory as Part of the Model

Mixture-of-experts models made computation sparse. **Conditional memory** (Engram, arXiv 2601.07372) does the same with knowledge. The last few tokens are hashed, and the hash selects rows from a very large table. The vectors found are added to the hidden state. The lookup costs a memory access and no matrix multiplication. According to the paper, a model with such a memory surpasses an MoE model of equal parameters and equal operations.

For inference, this is a new kind of load (File 02 §27):

- The tables are huge, 200 GB in DeepSeek-V4.1-Flash, and accessed at random, a few rows per token.
- They need not reside in GPU memory. Host memory or a neighbour GPU's memory suffices if the rows are fetched ahead of time.
- The key consists of *known tokens*. With speculative decoding, the rows of all draft tokens can be requested in advance.

*The bandwidth is modest.* Suppose each token selects 16 rows of 4 KB in each of two layers: 128 KB. At 10,000 output tokens per second, this is 1.3 GB/s, and at 40,000 prefill tokens per second 5 GB/s, a tenth of a PCIe 5.0 connection. The *latency* is the challenge. A random access to host memory from the GPU takes one to two microseconds, and thousands must be in flight at once. Fetching rows for the next chunk while the current one is computed hides it completely.

Both engines support it. Whether tables of terabytes on SSD are the next step is an open question. The access pattern would permit it, since the addresses are known early.

---

## 13. Reusing KV Beyond Prefixes

### 13.1 The problem

The KV of a token depends on *everything before it*. In RAG, the same document appears behind different predecessors, and its cached KV is not valid there. File 08 §33 showed how much reuse is lost.

### 13.2 Approximate methods

- **CacheBlend** (arXiv 2405.16444) concatenates the KV of independently computed documents and *recomputes a small part* of the tokens, those whose KV would change most. The authors report 2.2 to 3.3 times lower TTFT and 2.8 to 5 times more throughput than full recomputation, without loss of quality in their tests.
- **EPIC** (arXiv 2410.15332) follows the same direction with a cheaper choice of the tokens to be recomputed.
- **KVLink** (arXiv 2502.16002) trains the *model* for it. Documents are always encoded independently, and special link tokens connect them.

*An estimate for our 70B server.* Instructions of 800 tokens, three documents of 2,000, a question of 100. The documents are known but appear in a new order:

| Method | Tokens computed | Time |
|---|---|---|
| No cache | 6,900 | 173 ms |
| Prefix cache, only the instructions match | 6,100 | 153 ms |
| Blending with 15% recomputation | 1,000 | 25 ms, plus 6 ms for loading |
| Stable order of documents, two of three match | 2,100 | 53 ms |

The approximate method is fastest. But the last line is *exact*, costs nothing, and has already brought most of the gain.

### 13.3 An assessment

The first two change the result. Questions that require connecting several documents suffer most, because exactly the interaction between documents is missing. LMCache offers implementations. Neither engine enables anything of this kind by default.

Before you use them, exhaust the exact alternatives: a stable order of documents, frequent documents first, fewer documents, and a host cache.

### 13.4 Semantic caching

A different idea with a similar name: if a new *question* resembles an old one, return the old *answer*. It saves everything, and it can be badly wrong. "How do I cancel my order?" and "How do I cancel my account?" have similar vectors. Use it only in narrow domains, with high thresholds, and never across users with different data.

---

## 14. Compressing KV for Transport and Storage

A cache in remote storage is limited by bandwidth (File 08 §20). Compression specially made for transport helps.

**CacheGen** (arXiv 2310.07240) uses the fact that neighbouring tokens have similar KV. It stores differences, quantizes layers differently according to their sensitivity, and applies entropy coding. The paper reports sizes smaller by a factor of 3.5 to 4.3 and correspondingly quicker loading, with little influence on answers.

*Does it pay?* Loading 100,000 tokens of the dense model over a slow connection of 2 GB/s per GPU takes 2 s. At a quarter of the size, 0.5 s plus decompression. Over 50 GB/s, it is 82 against 21 ms, and decompression may cost more than is saved. Compression is a tool for *slow* links and expensive storage.

Quantized caches (File 13 §5) profit without further effort, since what is small in memory is small in transport.

---

## 15. Scheduling Research

### 15.1 Shortest first, without knowing what is short

First come, first served is fair and not optimal. Average waiting time is minimal if the shortest job runs first, but output lengths are unknown.

- **FastServe** (arXiv 2305.05920) does not predict. Each request begins with high priority and loses it as it runs longer, and it is preempted for new ones. Short jobs finish quickly by themselves.
- **Learning to rank** (arXiv 2408.15792) observes that not the length but only the *order* must be predicted. A small model sorts the queue. The paper reports 2.8 times lower latency in a chat service.
- **Prediction in practice** is difficult for reasoning models, whose lengths vary by a factor of 100 for similar prompts.

**What is gained depends on the bottleneck.** If memory is plentiful, all requests run anyway, and order has no influence. Such methods help under overload and when tasks of very different sizes compete.

*An experiment with the simulator* (File 11): at 11 requests per second with mixed lengths, admission by the shortest prompt lowers TTFT P95 from 1.1 to 0.7 seconds. Goodput does not change at all, since TPOT is the binding target there. At 5 requests per second, nothing changes, because nobody waits. The gain exists only in a narrow band of load. Published improvements usually refer to this band.

### 15.2 Fairness

With one customer sending a thousand requests and another sending one, first come, first served favours the former. The **Virtual Token Counter** (arXiv 2401.00588) keeps account of the tokens served per customer and always admits the one with the lowest balance. The authors prove a bound on the difference. For most services, limits per key at the gateway and priorities are sufficient (File 07 §12).

### 15.3 Moving running requests

**Llumnix** (arXiv 2406.03243) migrates requests between servers during operation, as an operating system moves processes between cores. While the request continues to run, its KV is copied, and only the last remainder is transferred during a short pause. Uses: balancing, freeing a server for a large request, and draining before maintenance. The paper reports tail latencies better by an order of magnitude and up to 36% lower costs. The mechanics are the same as for disaggregation, so engines have most of the parts. Migration as a routine function of the open-source engines is still under development.

*How long is the pause?* A request with 20,000 tokens of 164 KB, 3.3 GB, is copied at 200 GB/s for four GPUs in 16 ms. Meanwhile, it generates one more token. The second round copies this single token. Then the request changes sides, and the interruption is hardly longer than one decode step. Without the first round, the pause would be 16 ms plus the hand-over. For a dense model with 200,000 tokens, it would be 160 ms, and the staged copy really pays.

### 15.4 What has already arrived

Continuous batching (Orca, OSDI 2022), chunked prefill (Sarathi-Serve, arXiv 2403.02310), paged memory, prefix caching, overlap scheduling, disaggregation: each was a paper two or three years before it became a default. *Today's papers are a fairly good guide to the options of the year after next.*

---

## 16. Reasoning at Scale

### 16.1 Sequential thinking

A reasoning model writes thousands of tokens before it answers. File 11 §27 and File 13 §9 described the load. Three levers control it:

**Budgets.** *Budget forcing* (arXiv 2501.19393) ends thinking at a limit by inserting the end-of-thinking token, or extends it by suppressing that token and adding "Wait". In APIs, this appears as effort levels.

**Faster tokens.** Speculative decoding is especially effective, because users see nothing until thinking ends.

**Early stopping.** Many chains reach the answer early and continue checking. Research tries to detect this from the model's confidence.

### 16.2 Parallel thinking

Instead of one long chain, generate several and choose:

```
best-of-N:           N independent answers → a verifier or reward model selects
self-consistency:    N answers → majority
tree search:         expand partial solutions, evaluate, continue the best
```

*Large Language Monkeys* (arXiv 2407.21787) showed how far repetition carries when answers can be verified. On SWE-bench Lite, the share of solved tasks rose from 16% with one attempt to 56% with 250.

**The costs in the engine.** The prompt is shared, and the outputs are not. For `N = 16`, a prompt of 5,000 tokens, and outputs of 4,000 in the dense FP8 model:

```
prompt KV      5,000 · 164 KB             = 0.8 GB     once
outputs        16 · 4,000 · 164 KB        = 10.5 GB
decoding       16 times the tokens, in one batch
```

One question occupies as much memory as 16 users. Latency is little higher than for one chain, because the batch absorbs the additional rows. It is the *slowest* of the 16 that determines the end. Stop the others as soon as a verified answer exists, or when the majority can no longer change.

**A small calculation** shows when verification pays. Suppose one attempt solves a problem with probability 0.5. Eight independent attempts contain at least one correct answer with probability `1 − 0.5⁸ = 99.6%`. With a perfect verifier, such as a test suite, that is also the success rate. With a verifier that is right in 80% of cases, much of the gain is lost, because wrong answers pass as well. And if the attempts are *not* independent, since the model misunderstands the problem in the same way every time, repetition does not help at all. Measure how much the attempts differ before you pay for sixteen of them.

### 16.3 A cost comparison

| Strategy | Output tokens | Latency at 15 ms | Suitable if |
|---|---|---|---|
| One chain of 4,000 | 4,000 | 60 s | Standard |
| One chain of 16,000 | 16,000 | 240 s | The problem needs depth |
| 16 chains of 4,000 | 64,000 | about 75 s | Answers can be verified |
| The same with early stopping | about 25,000 | about 45 s | The same |

*Parallel thinking buys time with money, and sequential thinking buys quality with time.*

---

## 17. Agents

### 17.1 A new kind of load

An agent alternates between generating and waiting for tools:

```
think 2 s → tool 0.5 s → think 3 s → tests 90 s → think 1 s → search 2 s → …
```

For the engine, each step is a new request with a long prefix that is nearly completely known. Three questions arise.

**Keep, move, or discard the KV during the pause?** InferCept (arXiv 2402.01869) found that recomputation after interruptions took 37 to 40% of the entire computing time in the systems of its time. It chooses the cheapest option for each interruption, based on its expected length. **Continuum** (arXiv 2511.02230) gives the KV of a paused agent a *time to live* that depends on the tool: a file search returns in a second, and a test run does not. In today's engines, the practical tools are session-aware eviction and host caches (File 08 §14 and §18).

*A worked decision.* A session holds 60,000 tokens, 9.8 GB on four GPUs. Recomputing costs 4 s of the server, loading from the host 50 ms. If memory is scarce and the pause lasts 0.5 s, keep it. For 90 s, move it to the host. Discarding is never right here as long as host memory is free.

**Which request first?** The user waits for the *program* and not for a single call. A call that ends a program of 40 steps deserves priority over one that begins a new one. **Autellix** (arXiv 2502.13965) schedules by the service a program has already received and reports 4 to 15 times higher program throughput at equal latency. The engines provide priorities, and the framework must set them.

**Which tool comes next?** While the model is still writing the arguments, the tool can be warmed up. Some systems start *read-only* tools speculatively.

**Branches and sub-agents.** Many agents start several workers in parallel, each with the same context and a different task. For the cache, this is a tree with a long trunk (File 08 §32). Start the first worker, wait for its first token, and then start the others. Otherwise all of them compute the same trunk at the same time. SGLang's in-batch detection and vLLM's admission window soften this problem, but the client can avoid it completely.

### 17.2 Advice for today

1. Route sessions to the same replica, with a host cache behind it.
2. Never change the beginning of the prompt. Add tool results at the end.
3. Give tools definite names and stable descriptions in stable order.
4. Raise priority with the number of completed steps.
5. Limit the number of steps and tokens per task, because loops happen.
6. Measure the *time per task* and the tokens per task, not only TTFT.

---

## 18. Reinforcement Learning

RL turned inference into a part of training. In many projects, generation takes more GPU time than the training step itself. Its load is peculiar:

- **Throughput counts, but the end counts more.** A batch is complete when its *last* sample is finished. At the end of each round, GPUs are nearly empty. Remedies are asynchronous training, more prompts than needed, and speculative decoding that becomes longer as the batch shrinks (File 12 §8).
- **Many samples per prompt.** Prefix caching works perfectly.
- **Weights change every few minutes,** and caches and graphs must survive it or be renewed quickly (File 09 §27).
- **Exactness.** The trainer computes gradients on the basis of the engine's probabilities. Differences between both implementations have the effect of a different policy. Batch-invariant kernels remove a part of them.
- **Routing replay for MoE.** Rounding can send a token to a different expert in training than in generation. The engine therefore records the chosen experts and passes them to the trainer.

*An example of the end effect.* 1,024 samples with a median of 2,000 tokens and a maximum of 16,000. After 2,000 steps, half are finished. After 7,800 steps, 95%. The remaining 51 samples need another 8,200 steps, half of the total time. On average, only 17% of the slots are in use. Ending the round at 95% and continuing the rest in the next one doubles this value. Asynchronous training, which refills every free slot at once, comes close to 100%.

---

## 19. Other Ways to Generate

**Diffusion language models** (for example LLaDA, arXiv 2502.09992) begin with a block of masks and fill in many positions per step, in any order. They need fewer steps than tokens. Block-wise variants combine this with a KV cache for finished blocks. Both engines support some of them. Quality still trails the best autoregressive models of equal size. As *drafters* for speculative decoding, they are already standard (File 12 §4.5).

*What changes for the scheduler?* A block of 32 positions needs, for example, 8 refinement steps, each a forward pass over all 32. Tokens per step rise from 1 to 4 on average, and the computation per step by a factor of 32. This resembles speculative decoding with a fixed, poor acceptance rate, and the same reasoning applies: attractive as long as memory is the bottleneck, and expensive at high load. Requests can only join or leave at block boundaries. Users receive text in pieces of 32 tokens.

**Hierarchical and byte-level models** replace the tokenizer. For engines, this means many more and much smaller steps.

**Continuous batching for other modalities.** Speech and image generation is increasingly organized by *multi-stage* engines, in which an autoregressive model, a diffusion model, and a decoder work one behind another, each with its own batching.

---

## 20. Setting Up Disaggregation

### 20.1 vLLM

Two servers and a proxy, here with NIXL:

```bash
# prefill
vllm serve $MODEL --port 8100 --kv-transfer-config \
  '{"kv_connector": "NixlConnector", "kv_role": "kv_producer",
    "kv_load_failure_policy": "recompute", "enable_kv_checksum": true}'

# decode
vllm serve $MODEL --port 8200 --kv-transfer-config \
  '{"kv_connector": "NixlConnector", "kv_role": "kv_consumer",
    "kv_load_failure_policy": "recompute", "enable_kv_checksum": true}'
```

The repository contains a small proxy for tests. In production, llm-d, Dynamo, or the vLLM Production Stack take over routing. Both instances need `UCX` settings that fit the network, and servers on different nodes must reach each other's side-channel port.

### 20.2 SGLang

```bash
sglang serve --model-path $MODEL --disaggregation-mode prefill \
  --port 30000 --disaggregation-ib-device mlx5_0

sglang serve --model-path $MODEL --disaggregation-mode decode \
  --port 30001 --disaggregation-ib-device mlx5_0

sgl-router --model-id $MODEL --no-tokenizer --port 8000 \
  --worker-urls http://prefill:30000 http://decode:30001
```

The router recognizes the role of each server by itself.

### 20.3 Settings for the two roles

| | Prefill server | Decode server |
|---|---|---|
| Token budget or chunk size | Large, 16,000 or more | Small. Only for recomputation |
| Batch limit | Low | From the TPOT target (File 11 §10) |
| CUDA graphs | Little benefit | Up to the largest batch |
| Speculative decoding | Only prepares the draft's KV | Yes |
| Prefix cache and host tier | Large | For conversations, moderately |
| Expert parallelism | Narrow | Wide |
| Scale by | Queue length, uncached tokens | KV usage, TPOT |

### 20.4 Commissioning

1. Run *one* pair, and compare its output with that of a unified server for 100 prompts at temperature zero.
2. Measure the transfer rate. If it is far below the network's capability, traffic runs over TCP or the wrong card. This is by far the most frequent problem.
3. Load test with the calculated ratio, then with one server more on each side.
4. Kill each component once.
5. Shift 5% of the traffic, and compare TTFT, TPOT, *and the time to the second token.*

### 20.5 A migration story

*(Constructed from typical experiences.)* A team runs twelve unified servers with a 70B model for document analysis: 6,000 prompt tokens, 200 output tokens, 36 requests per second. TPOT P95 is 70 ms, and customers complain about halting text.

*Week 1.* The formula gives 84% for prefill: 10 P + 2 D. The first test with one pair delivers correct output and a transfer rate of 1.1 GB/s. The container lacks access to the RDMA device. After the correction, it is 170 GB/s for four cards.

*Week 2.* Load test with 10 + 2. TPOT P95 falls to 22 ms. TTFT rises from 0.9 to 1.4 s, though. The router distributes requests to prefill servers by turns, whereas before, it had considered prefixes. After switching to cache-aware routing on the prefill side, TTFT is 0.7 s.

*Week 3.* A decode server is stopped during a test. 180 requests fail, although the router should have repeated them: it had only been configured to repeat requests *before* the first token. The setting is changed, and the test is passed.

*Week 4.* Real traffic. On Monday morning, a customer uploads 40,000 short questions with long answers. Decode servers fill up, and TPOT rises to 90 ms. The answer is a third decode server, taken from prefill by a script on demand.

*Result after two months:* TPOT P95 of 21 ms, 40% more requests on the same hardware at the new, stricter target, one more on-call document, and two new alerts. The team would do it again. For its second service, a chat with short prompts and only three servers, it decided against it.

### 20.6 A short questionnaire

Count the statements that apply:

- [ ] Prompts have more than 1,500 *uncached* tokens on average.
- [ ] The TPOT target is below 30 ms.
- [ ] The model is an MoE with expert parallelism across more than 8 GPUs.
- [ ] More than eight servers run the same model.
- [ ] RDMA or NVLink connects the servers.
- [ ] Somebody has time to operate two pools.

With four or more, try it. With two or fewer, invest the time in caching and routing.

---

## 21. Serving the Largest Models

### 21.1 The memory question

A model with 1.6 trillion parameters in mixed FP8 and FP4 needs about 900 GB for weights. The options:

| System | Memory | Remaining for KV |
|---|---|---|
| 8 × H200 | 1.13 TB | about 130 GB, impractical |
| 8 × B300 | 2.3 TB | 1.2 TB |
| 16 × H200, two nodes | 2.26 TB | 1.1 TB, with network traffic between the nodes |
| One NVL72 rack (GB300) | 20 TB | 17 TB, or several copies of the model |

Models have grown with the hardware, and the *rack* has replaced the server as the unit of deployment.

### 21.2 Why width matters

On 8 GPUs, each holds one eighth of the experts. A decode step touches almost every expert, so each GPU must read nearly all of its weights, about 100 GB in the worst case, in every step. That takes 13 ms at 8 TB/s, however small the batch. On 72 GPUs, each holds 1/72, and reading takes 1.4 ms. At the same time, 9 times as many users share the experts, so that each expert receives enough tokens for efficient matrix products.

This is the economic core of wide expert parallelism: **the weight-reading time is divided by the number of GPUs, and the utilization of each expert is multiplied by it** (File 05 §10.4). The price is an all-to-all communication in every layer, which must be fast enough. NVLink across the entire rack provides that. Between racks, InfiniBand limits the width at which it still pays.

### 21.3 What else is needed

Load balancing with redundant experts, because the busiest GPU sets the pace (File 05 §14). Overlap of communication and computation (File 05 §13, File 10 §17). Disaggregation because of lockstep (§4.3). Tolerance of failures, because with 72 GPUs, a fault every few weeks is normal (File 05 §15). Each of these was research in 2024 and is an option in both engines today.

### 21.4 The small counterpart

What if you want to try such a model and have only one server? *Paged experts* keep the frequently used experts on the GPU and the rest in host memory (File 09 §26). Aggressive quantization and CPU offloading exist as well. Expect a few to a few dozen tokens per second in total. For most purposes, a smaller model or an API is the better choice.

---

## 22. Combining the Techniques

Methods influence each other. The table shows where care is necessary:

| Combination | Relationship |
|---|---|
| Disaggregation + prefix caching | Strong together, but the ratio shifts (§5.2), and answers must find their way back (§8.1) |
| Disaggregation + speculative decoding | The draft's cache must be transferred or rebuilt |
| Speculative decoding + quantized KV | Fine. Acceptance falls slightly |
| Speculative decoding + hybrid models | State cannot be rolled back. Snapshots are needed |
| Prefix caching + hybrid models | Only at checkpoints (File 08 §16) |
| Wide EP + mixed prefill | Bad. Lockstep |
| LoRA + almost everything | Check the matrix. Many fast paths exclude it (File 18) |
| Pipeline parallelism + speculation, DP | Restricted |
| Host offloading + disaggregation | Good. The host is the natural place of exchange |
| Deterministic mode + fastest kernels | Mutually exclusive |

**A practical rule:** introduce one technique at a time, and in the order of its expected benefit. Two at once double the possible causes of an error and quadruple the time needed to find it.

---

## 23. The Path of a Growing Service

How do the pieces fit together over time? A chat service with a model of the 70B class, later with an MoE model:

**Stage 1: one server, 5 requests per second.** Unified, FP8, prefix caching, limits for queue and batch. No other feature. Concentrate on prompts and quality.

**Stage 2: four servers.** A prefix-aware router. MTP or EAGLE-3 if a draft is available. A host cache if sessions have pauses. Monitoring and regression tests.

**Stage 3: twenty servers.** Traffic is divided into pools by type (chat, documents, batch). The first disaggregated pool is the one with long prompts and strict TPOT. Shared KV storage. Autoscaling by queue.

**Stage 4: a large MoE model on racks.** Disaggregation as standard, wide EP, EPLB, dynamic ratios, replication of hot blocks, migration for maintenance.

**Stage 5: several regions.** Routing by region, load, and cache. Batch work follows the night around the globe.

Most services never leave stage 2, and this is no failure. *Complexity must be earned by scale.* A team that starts with stage 4 spends its time on operations instead of its product.

---

## 24. What Did Not Prevail

It is instructive to look at ideas that seemed promising and are not in today's engines, or no longer:

- **Swapping KV to the CPU on preemption** (original vLLM). Recomputation proved simpler and often quicker. Later, the idea returned in a better form, as an asynchronous cache tier.
- **Beam search** as a core function. Users of chat models do not need it, and it complicated scheduling and memory. It is now implemented outside of the scheduler.
- **Jump-forward decoding** (File 08 §25). Overtaken by overlap scheduling and speculation.
- **Eviction of single KV entries** for arbitrary models (File 13 §11). Replaced by models with trained sparsity.
- **Several steps per scheduler call** (`--num-scheduler-steps` in old vLLM). Asynchronous scheduling achieved the same without the drawbacks.
- **Medusa heads.** Superseded by EAGLE and MTP.
- **Dropping MoE tokens when an expert is overloaded.** Common in training papers, and unacceptable for inference, since it changes results.

What do they have in common? They added *special cases*. What prevailed were *generalizations*: a uniform token budget, a uniform block, a uniform tree. This is a useful criterion for judging new proposals.

---

## 25. How to Read a Systems Paper

A paper announces "up to 7× higher throughput". Ask these questions:

1. **What is the baseline?** FastServe's 31× refers to a vLLM version of early 2023, without chunked prefill, without prefix caching, and with first come, first served. A comparison with today's version would turn out differently. This is no reproach. Papers age, and engines absorb their ideas.
2. **Which metric?** Throughput, goodput, or mean latency? Under which targets? Goodput ratios can be made arbitrarily large by choosing a target that the baseline just misses. The table in §4.2 contains 5% and 127% for the *same* technique.
3. **Which workload?** Lengths, arrival process, hit rate. ShareGPT in 2023 or agents in 2026?
4. **Which bottleneck does the idea remove, and do I have it?** This is the most important question. An improvement of prefill does not help a reasoning service.
5. **What does it cost?** Memory, complexity, quality, incompatibility with other features.
6. **Is there code,** and does it run on a current engine?
7. **What is the typical gain?** Look for medians and unfavourable cases in the figures. "Up to" stands for the most favourable one.

**An exercise.** Take a claim that interests you, and compute an upper bound with the formula of File 11 §7. If your prefill share is 20%, an idea that makes prefill infinitely fast brings at most 25% more throughput.

---

## 26. Open Problems

**Scheduling with uncertain length.** For reasoning models, nobody knows whether a request will need 500 or 50,000 tokens. Admission, placement, and pricing all suffer from it.

**A global view of KV.** A cluster holds petabytes of cached KV on GPUs, hosts, and SSDs. Which blocks deserve which place? When is a copy worthwhile? Present rules are heuristics.

**Interfaces between agents and engines.** The framework knows that a tool takes two minutes, that a branch will be discarded, that a sub-agent is unimportant. The engine learns nothing of this. Session IDs and priorities are first steps, and a common standard is missing.

**Heterogeneous state.** Models mix growing caches, windows, recurrent states, compressed summaries, and lookup tables. Each needs its own rules for transfer, eviction, and rollback. The abstractions are still in motion.

**Quality measurement for lossy methods.** Perplexity is insensitive, and long evaluations are expensive. We lack quick tests that show reliably whether a compressed cache harms an agent in its fiftieth step.

**Energy.** Power limits the growth of data centers more than chips do. Few schedulers take it into account.

**Verification.** How can one be sure that a provider runs the promised model in the promised precision? Statistical tests on log-probabilities are a beginning.

**Automatic configuration.** Engines have hundreds of options. The defaults have become better, and still a good configuration for a new model requires experience. Tools that find it by simulation exist (File 09 §33), and their predictions are improving.

---

## 27. For Model Designers

The efficiency of a deployment is largely determined before the first training step. A list from the perspective of serving:

1. **Few bytes of KV per token.** GQA with few heads, MLA, sharing.
2. **Bounded reading.** Windows, sparse selection, or recurrent layers in most of the layers.
3. **Divisibility.** Numbers of heads, KV heads, and hidden sizes that can be divided by 2, 4, 8, and 16.
4. **Head dimensions with fast kernels:** 128 or 64, and for MLA the known sizes. Unusual values fall back to generic code (File 10 §27).
5. **Trained for low precision.** FP8 or FP4 weights and activations from the start avoid later losses. Calibrated scales for KV belong in the checkpoint.
6. **A drafter included.** MTP layers or a block drafter, trained together with the model, are worth a factor of two in latency.
7. **Equal experts.** Balance the load in training. Extremely popular experts make replication necessary.
8. **One tokenizer and one stable chat template,** in which history is only extended. A template that rewrites earlier turns destroys the prefix cache of every user.
9. **Support in the engines on the day of release.** It requires weeks of cooperation beforehand.

The best recent models show that their authors know this list. DeepSeek published its hardware considerations in a separate paper (arXiv 2505.09343), which is worth reading for engineers on both sides.

---

## 28. A Worked Frontier Deployment

*(Illustrative figures.)* A company operates a coding agent with a sparse MoE model of 700B parameters, 40B active, MLA with DSA. The peak is 400 requests per second. Each has 60,000 prompt tokens with a hit rate of 94% and 500 output tokens. Targets: TTFT P95 of 3 s, TPOT P95 of 20 ms.

**Prefill.** `400 · 60,000 · 6% = 1.44 million` uncached tokens per second. A group of 16 B300 achieves perhaps 250,000. That makes 5.8 groups, 8 with reserve: 128 GPUs.

**Decoding.** 200,000 output tokens per second, and each request lasts `500 · 18 ms = 9 s`: 3,600 requests at the same time with `60,250 · 48 KB = 2.9 GB` of KV each, 10.4 TB in total. An NVL72 rack with 20 TB offers about 17 TB after weights, enough for one rack's worth of KV. The rate: with speculation, 2.5 tokens per step, 3,600 requests need steps of 45 ms, or 50 requests per GPU. One rack would be sufficient. Two are chosen for availability.

**KV exchange.** `400 · 3,600 new tokens · 48 KB = 69 GB/s` from prefill to decode servers, if they keep the history. Without a cache on the decode side, `400 · 60,000 · 48 KB = 1.15 TB/s`. The first is easy for 144 network cards. The second would load them noticeably. So the decode side keeps sessions.

**Storage.** 30,000 active sessions with 60,000 tokens and 48 KB: 86 TB. This is more than the GPUs hold and fits into the host memory and SSDs of 34 servers.

**What-if.** If the hit rate falls from 94% to 88%, uncached tokens double, and prefill needs 16 instead of 8 groups: *six percentage points cost 128 GPUs, several million dollars per year.* The most valuable component of this system is neither a kernel nor a scheduler. It is the discipline of never changing the beginning of a prompt.

---

## 29. Technique Overview

| Technique | Typical gain | Maturity | Exact? |
|---|---|---|---|
| Prefix caching, cache-aware routing | 1.5–4× | Default | Yes |
| FP8 weights, FP8 KV | 1.5–2× | Default for many models | Nearly |
| FP4 weights | 1.3–2× over FP8 | Mature on Blackwell | Must be tested |
| Speculative decoding | 1.5–3× in TPOT | Mature | Yes |
| Overlap scheduling | 1.1–1.8× | Default | Yes |
| Host and storage cache | up to 2× with sessions | Mature | Yes |
| Disaggregation | 1.0–2.3× goodput | Mature at large scale | Yes |
| Wide EP | 2–4× for large MoE | Mature at large scale | Yes |
| DP attention, DCP | Capacity × 2–8 for MLA | Mature | Yes |
| HiSparse | Capacity × several | Experimental | Yes |
| Request migration | Better tails | Early | Yes |
| Middle-segment KV reuse | 2–3× in TTFT for RAG | Experimental | No |
| FP4 KV and lower | Capacity × 1.8–2.5 | Experimental | No |
| Lossy speculation | 1.2–1.5× | Experimental | No |
| Semantic answer cache | Depends | Application level | No |

The gains are orders of magnitude from this database's examples and the cited sources. They do *not* multiply. Each technique removes a bottleneck, and the next one benefits less from what remains.

**How to use the table.** Take your cost calculation from File 11 §7. Mark, for each technique, which of the terms it reduces: prefill, KV reading, weight reading, or waiting. Techniques that address your largest term come first, and those that address a term below 15% can be ignored for now. After each step, the calculation has to be repeated, because another term has become the largest. In this way, a list of fifteen possible projects becomes a sequence of three or four sensible ones.

---

## 30. Troubleshooting Disaggregation

**TTFT is good, and the second token comes late.** The decode side is full, or the transfer is slow. Look at the queues on the decode servers. SGLang logs prealloc and transfer queues separately.

**Transfer far below the link speed.** TCP instead of RDMA, wrong network card, or missing GPU-direct support. Test with the tools of the transfer library, without the engine.

**Memory on prefill servers fills up although the queue is empty.** Blocks wait for being fetched. The decode side is overloaded or has lost requests. Check lease timeouts.

**Output is good on short prompts and bad on long ones.** A chunk is transferred before it is complete, or the page sizes differ. Switch on checksums. Compare with a unified server.

**Hit rate has fallen since the change.** Answers no longer return to the prefill side (§8.1), or the router distributes prefill requests without looking at prefixes.

**Goodput is lower than before.** The ratio is wrong (§5), or the traffic never needed disaggregation. Go back to unified servers with an equal number of GPUs, and measure. This is a legitimate result.

---

## 31. Frequently Asked Questions

**Is disaggregation the future for everybody?** For large MoE models and large fleets, it is the present. For small deployments, chunked prefill remains the better compromise.

**Can prefill and decode share one GPU without interference?** Several systems divide a GPU's units between both phases. The gain lies between chunking and full separation. Memory bandwidth is still shared.

**Can I disaggregate with only two GPUs?** Technically, yes, and it is a good way to learn. Economically, no (§4.3).

**Must both pools run the same engine?** In practice, yes. KV layouts differ between vLLM and SGLang, and even between backends of one engine. Common formats are being discussed and are not yet available.

**Where should the first token be sampled?** On the prefill server, so that the user sees something as early as possible. The decode server can recompute it if necessary. Grammars and penalties must then be available on both sides.

**What happens to streaming if the decode server is slow to start?** The first token appears, and then a pause follows. If this occurs regularly, users perceive it as a defect. Some operators hold back the first token until the decode server is ready, and report the longer, more honest TTFT.

**Does MLA make GQA obsolete?** No. GQA is simpler, needs fewer operations in attention, and has excellent kernels. MLA pays for large models and long contexts.

**Is disaggregation compatible with pipeline parallelism?** Yes, and on the prefill side it is an attractive combination: chunks of long prompts flow through the pipeline, and each stage sends the KV of its own layers directly to the decode server. Decode servers usually stay without PP, since it does not reduce latency per token (File 05 §7).

**How long does it take for a paper's idea to arrive in vLLM or SGLang?** Often three to twelve months for popular ideas, and sometimes days if the authors contribute code themselves.

**Does disaggregation help batch jobs?** No. Nobody waits for individual tokens there, so interference costs nothing, and the transfer is an additional effort. Use unified servers with a large token budget.

**Should I implement a paper myself?** Only if the bottleneck analysis shows a large effect for you, and if you can maintain the code across engine releases every few weeks. Otherwise, wait or contribute it upstream.

**Which single development will change serving most?** Nobody knows. Three candidates: models whose cost per token does not depend on the context, agent interfaces that inform the scheduler, and racks with very fast on-chip memory for decoding.

---

## 32. Key Takeaways

1. **Disaggregation does not reduce work. It removes interference.** Its value depends on how strict your TPOT target is and how long your prompts are.
2. **The ratio follows from two costs,** `P · b` and `D · (KV + share of weights)`, and it moves with the hit rate.
3. **KV is the central object of large systems.** Compute, load, or copy: compare times.
4. **MLA stores 576 values instead of 32,768,** because linear maps can be moved from the cache to the query. Positions need a separate path.
5. **Exact reuse first.** Approximate reuse only after measurement.
6. **Agents wait for programs, not calls.** Keep their KV through pauses, and prioritize progress.
7. **Wide expert parallelism divides the reading time and multiplies utilization.**
8. **Generalizations prevail over special cases.**
9. **Ask of every promise: which bottleneck, which baseline, which workload?**

---

## 33. Source Pointers

- **Disaggregation:** Splitwise (2311.18677), DistServe (2401.09670), Mooncake (2407.00079), TaiChi (2508.01989); vLLM `docs/features/disagg_prefill.md` and connector guides; SGLang documentation on PD disaggregation; llm-d and Dynamo documentation.
- **Attention:** DeepSeek-V2 (2405.04434), DeepSeek-V3 (2412.19437), hardware reflections (2505.09343), NSA (2502.11089), CLA (2405.12981), Engram (2601.07372).
- **KV reuse and compression:** CacheBlend (2405.16444), EPIC (2410.15332), KVLink (2502.16002), CacheGen (2310.07240), LMCache (2510.09665), Preble (2407.00023).
- **Scheduling:** Orca (OSDI 2022), Sarathi-Serve (2403.02310), FastServe (2305.05920), learning to rank (2408.15792), fairness (2401.00588), Llumnix (2406.03243).
- **Reasoning and agents:** s1 (2501.19393), Large Language Monkeys (2407.21787), InferCept (2402.01869), Autellix (2502.13965), Continuum (2511.02230); diffusion language models (2502.09992).
- **In this database:** File 02 (architectures), File 03 §17 and §18 (connectors), File 05 (parallelism), File 08 (cache tiers), File 09 §25 to §27 (runtime), File 11 (simulator), File 12 (speculation), File 13 (long contexts), File 16 (hardware), File 20 (economics).
