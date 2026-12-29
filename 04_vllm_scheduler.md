# vLLM Scheduler — Continuous Batching, Preemption, and Scheduling Algorithms

> **Audience & scope:** This is a PRIMARY reference file. It explains how vLLM decides, hundreds of times per second, which requests run and how many tokens each receives; why the algorithm has the shape it does; and how to tune it.
>
> **Checked against:** vLLM 0.36.0 source (`vllm/v1/core/sched/`, `vllm/config/scheduler.py`). Last revised 2026-12-29. The V0 scheduler, with its waiting/running/swapped queues and separate prefill and decode phases, was removed in 2025. §4 maps the old concepts to the new ones.

---

## Table of Contents

- 1. Why Scheduling Is the Hard Part
- 2. Static Batching and Its Failure
- 3. Continuous Batching
- 4. From the V0 Scheduler to V1
- 5. The Unified Token Model
- 6. `schedule()`, Part One: Running Requests
- 7. `schedule()`, Part Two: Waiting Requests
- 8. After the Decision
- 9. A Worked Trace
- 10. Chunked Prefill
- 11. Choosing the Token Budget
- 12. Decode First or Prefill First
- 13. Asynchronous Scheduling
- 14. Preemption
- 15. Priorities and Fairness
- 16. Admission Control and Overload
- 17. The Queueing View
- 18. What TTFT and ITL Are Made Of
- 19. Speculative Decoding in the Scheduler
- 20. Prefix Caching in the Scheduler
- 21. Structured Outputs in the Scheduler
- 22. LoRA in the Scheduler
- 23. Multimodal Inputs in the Scheduler
- 24. Requests That Wait for KV
- 25. Prefill–Decode Disaggregation
- 26. Pipeline Parallelism in the Scheduler
- 27. Data Parallelism and MoE
- 28. Scheduling Hybrid Models
- 29. Parallel Sampling and Beam Search
- 30. Aborts and Stops
- 31. What a Step Looks Like on the Wire
- 32. Observability
- 33. Tuning Guide
- 34. Common Pitfalls
- 35. Comparison With SGLang's Scheduler
- 36. Research Lineage
- 37. Configuration Reference
- 38. An End-to-End Example: Tuning a Chat Service
- 39. Frequently Asked Questions
- 40. Key Takeaways
- 41. Source Pointers

---

## 1. Why Scheduling Is the Hard Part

An inference engine has two scarce resources, GPU time and KV memory, and a stream of requests that arrive at random, need unknown amounts of both, and are judged by several latency targets at once. The scheduler divides the resources. It runs before every forward pass and answers three questions:

1. **Which requests take part in the next step?**
2. **How many tokens does each one get?** One for a decode, up to thousands for a prompt.
3. **Who gives way when memory runs out?**

What makes this difficult is that every choice has side effects. Admitting a prompt helps its time to first token and delays everyone else's next token. Batching more requests raises throughput and uses memory that running requests will need later. And the output length, the most useful piece of information for any scheduler, is unknown until the request ends.

The scheduler is also on the clock. On a small model a decode step takes 5–10 ms, so a scheduler that needs 5 ms has halved the hardware's value. Much of the last two years of engineering went not into better decisions but into making decisions without the GPU having to wait for them (§13).

---

## 2. Static Batching and Its Failure

The simplest policy collects `N` requests, pads them to equal length, runs prefill, and decodes until *all* of them are finished. Two costs follow.

**Finished sequences keep their seats.** If one request in a batch of 32 generates 1,000 tokens and the other 31 average 100, then after step 100 or so the GPU works almost entirely for one user. The useful fraction of decode slots is:

```
efficiency = Σ output_len_i / (N · max output_len)
           = (1,000 + 31 · 100) / (32 · 1,000) ≈ 13%
```

**New requests wait for the whole batch.** A request that arrives one step after the batch started waits for the longest sequence in it, plus its own prefill.

Real traffic makes both worse, because output lengths have a heavy tail: the maximum of a batch grows with batch size while the mean does not. Static batching remains reasonable only for offline jobs with fixed, equal lengths, such as scoring or embedding.

---

## 3. Continuous Batching

### 3.1 Iteration-level scheduling

**Orca** (Yu et al., OSDI 2022) made the decision that all modern engines share: schedule at the granularity of one *iteration*, not one request. After each forward pass, finished sequences leave, and waiting ones may take their place. A sequence never holds a slot after its last token, and a new request waits for at most one step rather than one batch.

### 3.2 The obstacle: requests of different shapes

A batch is a tensor, and a tensor wants equal shapes. A request in prefill has 700 tokens to process, one in decode has 1, and their histories have different lengths. Orca's answer was *selective batching*: run the shape-independent operations (linear layers, which see only a list of tokens) as one batch and attention separately per request.

Current engines flatten everything. All tokens of all requests go into **one packed sequence**, with side arrays that say which token belongs to which request, at which position, and in which KV slot. Linear layers do not care, and attention kernels understand the ragged layout (File 02 §20). Padding disappears, and prefill and decode can share a step.

### 3.3 What it buys

Orca reported up to 36.9× the throughput of NVIDIA Triton with FasterTransformer at equal latency for a GPT-3 175B model, an extreme case with a weak baseline. Gains over static batching on realistic traffic are typically several-fold, and they multiply with PagedAttention's (File 03), because a scheduler that can admit requests at any step is only useful if the memory manager can find room for them.

### 3.4 The price: interference

Continuous batching creates the central problem of the field. When a new request joins, its prefill shares the step with other requests' decodes. A step with 32 decode tokens might take 15 ms. Add a 4,000-token prompt and it takes 300 ms, and 32 users see their text freeze. Everything from §10 to §12 and the whole of prefill–decode disaggregation (§25) is a response to this.

---

## 4. From the V0 Scheduler to V1

| V0 concept | Today |
|---|---|
| Separate prefill and decode scheduling passes; a step was one or the other unless chunked prefill was enabled | One algorithm. A step is a map from request to token count |
| `waiting`, `running`, `swapped` queues | `waiting` and `running`, plus small side queues for requests blocked on KV loads |
| `SequenceGroup` as the scheduling unit | `Request`, one per output sequence |
| `--enable-chunked-prefill` as an opt-in | On by default |
| `--num-scheduler-steps` (multi-step scheduling) | Removed; asynchronous scheduling replaced it (§13) |
| `--preemption-mode swap\|recompute` | Always recompute |
| `--scheduler-delay-factor` | Removed |
| Scheduler and GPU worker in one Python process | Scheduler inside an isolated `EngineCore` process |
| Batch metadata rebuilt and broadcast every step | Incremental updates to state cached in the workers |

The most important change is the first. In V0, prefill and decode were different code paths with different budgets, and every new feature had to be written for both. V1 found a formulation in which the distinction is unnecessary.

---

## 5. The Unified Token Model

A comment at the top of `schedule()` states the whole idea:

> There's no "decoding phase" nor "prefill phase" in the scheduler. Each request just has the `num_computed_tokens` and `num_tokens_with_spec`. […] At each step, the scheduler tries to assign tokens to the requests so that each request's `num_computed_tokens` can catch up its `num_tokens_with_spec`.

In symbols, for each request:

```
num_tokens_with_spec = prompt tokens + output tokens + speculative draft tokens
remaining            = num_tokens_with_spec − num_computed_tokens
```

The scheduler hands out up to `max_num_batched_tokens` per step among requests with `remaining > 0`. Look at what this covers:

| Situation | `num_computed_tokens` | `remaining` | What happens |
|---|---|---|---|
| New 3,000-token prompt | 0 | 3,000 | Prefill |
| Same, with 2,000 budget left | 0 → 2,000 | then 1,000 | Chunked prefill, with no special case |
| 2,560 tokens found in the prefix cache | 2,560 | 440 | Partial prefill |
| Ordinary decode | n | 1 | One token |
| Decode with 4 draft tokens | n | 5 | Verification of speculation |
| Resumed after preemption with 500 output tokens | 0 | 3,500 | Prefill of prompt plus output |

A request is "decoding" simply when it is one token behind. The decision a step produces is, at heart, a dictionary: `{request_id: num_tokens}`. Everything else in `SchedulerOutput` (§31) is bookkeeping that lets the workers carry it out.

---

## 6. `schedule()`, Part One: Running Requests

The method starts with a token budget, normally `max_num_batched_tokens`, and walks the `running` list in order. For each request:

**1. Skip requests that need nothing.** With asynchronous scheduling, steps already in flight may be enough to reach `max_tokens`. Scheduling another would compute a token nobody wants.

**2. Compute the token count.**

```
n = num_tokens_with_spec + num_output_placeholders − num_computed_tokens
n = min(n, long_prefill_token_threshold)      if that option is set
n = min(n, remaining token budget)
n = min(n, max_model_len − num_computed_tokens − 1)
```

`num_output_placeholders` counts tokens that are being generated right now by steps still on the GPU (§13).

**3. Plan encoder work**, for multimodal requests whose next tokens include an image (§23). This can reduce `n`.

**4. If `n` is zero, `continue` to the next request.** The code uses `continue`, not `break`, on purpose. A request that cannot progress, for instance because the encoder budget is spent, does not block those behind it. The result is not strictly first-come, first-served, and the comment in the source says so.

**5. Allocate KV blocks.** `allocate_slots()` returns the new blocks or `None`. On `None` the scheduler preempts a victim and tries again, until the allocation succeeds or the request itself was the victim (§14).

**6. Commit.** Record the token count, subtract it from the budget, and attach draft tokens if there are any.

Because running requests are visited first, and most of them need one token, decodes are served before any new prompt gets a share. That single ordering decision gives vLLM its character: it protects inter-token latency, and prefill uses what is left.

---

## 7. `schedule()`, Part Two: Waiting Requests

New requests are considered only if **nothing was preempted in this step**. If memory was so tight that a request had to be evicted, admitting another would be self-defeating.

For each candidate, in queue order, while there is token budget and a free running slot:

**1. Check whether it is blocked.** A request may be waiting for a grammar to compile, for a remote KV transfer, or for the next chunk of a streaming input. Blocked requests are set aside and returned to the queue afterwards.

**2. Check the LoRA limit.** If the batch already uses `max_loras` different adapters and this request needs another, skip it (§22).

**3. Look up the prefix cache**, local first and then through the KV connector. Hits set `num_computed_tokens` above zero before any work is done.

**4. Choose the token count.** `remaining`, capped by the budget and by `long_prefill_token_threshold`. If chunked prefill is disabled and the prompt does not fit in the budget, stop.

**5. Allocate.** With `scheduler_reserve_full_isl`, the check is whether the *entire* sequence would fit, not just the first chunk (File 03 §6.3). If allocation fails, stop: unlike the running loop, admission does not preempt anyone.

**6. Move the request to `running`**, or, if its KV is being loaded asynchronously, to a holding queue until the data arrives.

The asymmetry is intentional. A running request may push out another running request, because its own progress was promised at admission. A waiting request may not push out anybody.

---

## 8. After the Decision

### 8.1 Advance immediately

Right after building the output, `_update_after_schedule()` adds the scheduled tokens to each request's `num_computed_tokens`, before the GPU has computed them. This looks premature, but it is what allows the next call to `schedule()` to run without waiting. For a prefill chunk the count is certain. For speculative tokens it may be too high, and it is corrected later.

### 8.2 Process the result

When the model output returns, `update_from_output()` goes through the requests of that step and:

- appends the sampled tokens and checks stop conditions (end-of-sequence, stop token IDs, `max_tokens`, model length);
- for speculative decoding, compares accepted with proposed tokens and *subtracts* the rejected ones from `num_computed_tokens`;
- advances the grammar state of structured-output requests;
- frees the blocks of finished requests;
- builds the outputs that go to the front end.

Stop *strings* are handled elsewhere, because the engine core deals only with token IDs. The front-end process detokenizes, notices a stop string, and sends an abort back to the core.

### 8.3 The loop around the scheduler

The scheduler runs inside the **engine core**, a separate process whose main thread does nothing but this:

```
while running:
    drain the input queue           new requests, aborts, control messages
    output = scheduler.schedule()
    executor.execute_model(output)  returns immediately; workers run it
    result = oldest finished step   blocks only if the pipeline is full
    outputs = scheduler.update_from_output(result)
    put outputs on the output queue
```

Two helper threads handle the sockets. One receives messages, deserializes them, and prepares requests: it computes the block hashes of the prompt and starts grammar compilation. The other serializes outputs and sends them. Both spend most of their time in system calls or native code that releases Python's global interpreter lock, so they overlap with the main thread.

Everything else that costs CPU time lives in *other processes*: HTTP handling, tokenization, image preprocessing, and detokenization. This separation was the main point of the V1 redesign. In V0, a user who sent a 200,000-token prompt could delay everyone's next token, because tokenizing it held the same interpreter lock that the scheduler needed.

The loop is also why CPU choice matters. It is single-threaded, so clock speed counts more than core count, and a noisy neighbor on the same core shows up directly as GPU idle time. Give each engine core its own physical core, on the same NUMA node as its GPUs.

### 8.4 Request states

```
WAITING ──────────► RUNNING ─────────► FINISHED_STOPPED / _LENGTH_CAPPED / _ABORTED
   ▲                   │
   └── PREEMPTED ◄─────┘

side states of WAITING:  waiting for a grammar, for remote KV, for streaming input
```

There is no state for "prefilling" or "decoding". If you need to know, compare the counters.

---

## 9. A Worked Trace

**Setup:** `max_num_batched_tokens = 2,048`, plenty of memory, no speculation. At time zero, requests A and B are decoding. C arrives with a 5,000-token prompt, of which 1,024 tokens are cached. D arrives just after with 300 tokens.

| Step | A | B | C | D | Total | Notes |
|---|---|---|---|---|---|---|
| 1 | 1 | 1 | 2,046 | – | 2,048 | C hits 1,024 cached tokens, 3,976 remain, and it takes the rest of the budget |
| 2 | 1 | 1 | 1,930 | 116 | 2,048 | C finishes prefill (2,046 + 1,930 = 3,976) and D gets what is left |
| 3 | 1 | 1 | 1 | 184 | 187 | C decodes. D finishes prefill |
| 4 | 1 | 1 | 1 | 1 | 4 | Everybody decodes |

Several properties of the algorithm are visible here.

- **A and B never miss a step.** Their inter-token latency rises during steps 1 and 2, because a 2,048-token step takes longer than a 4-token step, but it is bounded by the budget and not by the length of C's prompt.
- **C's prompt was split without anyone deciding to split it.** The budget ran out, and that was all.
- **The first token of C comes from step 2**, the step that computes its last prompt token.
- **D waited behind C** for one step although it was tiny. That is first-come, first-served at work. Setting `long_prefill_token_threshold = 1,024` would have given C 1,024 tokens per step and let D finish in step 1, at the cost of delaying C by two steps.
- **Step 4 uses 0.2% of the budget.** With only four requests, the GPU is deep in the bandwidth-bound region. The scheduler cannot help with that. More traffic would.

---

## 10. Chunked Prefill

### 10.1 The Sarathi insight

Before chunking, a scheduler had two bad options when a prompt arrived. *Prefill first* (Orca, early vLLM) stalls all decodes for the length of the prompt. *Decode first* makes the prompt wait until the batch drains. **Sarathi-Serve** (Agrawal et al., OSDI 2024, arXiv 2403.02310) pointed out that the choice is false. Decode steps leave the GPU's compute nearly idle, so a limited number of prompt tokens can ride along at little cost. Split the prompt into chunks that fit into that slack and nobody stalls.

The paper calls this *stall-free batching*. It reports serving capacity 2.6× that of the vLLM of the time for Mistral-7B on one A100 and up to 3.7× for Yi-34B on two, under tail-latency targets.

### 10.2 Three policies compared

Take the deployment of §11.2, with 200 running requests and one arriving prompt of 8,000 uncached tokens. A decode-only step takes 18 ms, and prompt tokens cost 29 µs each.

| Policy | Time until the prompt's first token | Longest gap seen by the 200 others |
|---|---|---|
| Prefill first, whole prompt in one step | 235 ms | 253 ms |
| Decode first, prompt waits for the batch to shrink | Unbounded | 18 ms |
| Chunked, budget 2,048 (1,848 for the prompt) | 5 steps × 63 ms = 315 ms | 63 ms |
| Chunked, budget 1,024 (824 for the prompt) | 10 steps × 33 ms = 330 ms | 33 ms |

Chunking makes the newcomer wait about a third longer and cuts everyone else's worst gap by a factor of four to eight. Notice also how little the last two rows differ in total time. As long as chunks are big enough to be compute-bound, smaller ones cost little. The penalty appears when the budget drops below the crossover point: a budget of 400 would leave 200 tokens for the prompt, and prefill would take 40 steps of about 18 ms, or 720 ms.

### 10.3 What a chunk costs

Splitting a prompt of `n` tokens into chunks of size `c` has two overheads.

- **Repeated KV reads.** Chunk `i` attends to all `i − 1` earlier chunks, so their K and V are read again. The total extra read is about `n²/(2c)` token-positions. For moderate `n` this is small compared with the FFN work. At 100K tokens and above it is noticeable.
- **Fixed cost per step.** Every step has launch, synchronization, and collective-communication overhead. Very small chunks pay it many times.

Total attention *compute* does not change: each token still attends to all previous tokens exactly once.

### 10.4 Where V1 puts the knob

There is no "chunk size" option. The chunk is whatever budget remains after decodes, so **`max_num_batched_tokens` is the knob**, and it bounds the length of every step. That is a better control than a fixed chunk size: when 500 requests are decoding, chunks shrink automatically, and when none are, a prompt gets the whole step.

Chunking is disabled for encoder–decoder models, which need the whole input at once, and for pooling models that need all hidden states together.

---

## 11. Choosing the Token Budget

### 11.1 A model of step time

A useful approximation of the time of one step is:

```
T(step) ≈ T_fixed + max( T_bandwidth, T_compute )

T_fixed      launch, collectives, sampling                 (1–5 ms)
T_bandwidth  weight bytes / BW + KV bytes read / BW
T_compute    2 · P_active · tokens / effective FLOP/s
```

While `T_compute` is smaller, additional tokens are almost free. Past the crossover, step time grows linearly with tokens.

### 11.2 A worked budget

**LLaMA-3 70B in FP8 on four H100s (TP=4).** Weights per GPU are 17.5 GB, bandwidth 3.35 TB/s, FP8 peak 1,979 TFLOP/s of which perhaps 60% is reachable.

```
T_bandwidth (weights)  = 17.5 GB / 3.35 TB/s                    ≈ 5.2 ms
KV reads, 200 requests × 2K tokens × 80 KB = 32 GB / 3.35 TB/s  ≈ 9.6 ms
compute per token      = 2 · 70e9 / (4 · 1,979e12 · 0.6)         ≈ 29 µs
```

| Tokens in the step | T_compute | Step time (with 3 ms fixed) |
|---|---|---|
| 200 (decode only) | 6 ms | ≈ 18 ms |
| 1,024 | 30 ms | ≈ 33 ms |
| 2,048 | 60 ms | ≈ 63 ms |
| 8,192 | 240 ms | ≈ 243 ms |

If the inter-token latency target is 50 ms at the 99th percentile, the budget must be about 1,600 tokens. At 8,192, vLLM's default for an API server on H100-class GPUs, any step carrying a full prefill chunk violates that target. If the target is 250 ms, or if only throughput matters, 8,192 or more is right.

### 11.3 The default values

| GPU memory | Offline `LLM` | API server | `max_num_seqs` |
|---|---|---|---|
| ≥ 160 GB (B200, B300, MI300X…) | 16,384 | 16,384 | 1,024 |
| 70–160 GB except A100 (H100, H200) | 16,384 | 8,192 | 1,024 |
| Others, including A100 and DGX Spark | 8,192 | 2,048 | 256 |

These favor throughput. They are starting points rather than recommendations for interactive use, and the first tuning step for a latency-sensitive service is usually to lower `max_num_batched_tokens`.

### 11.4 A related setting

`long_prefill_token_threshold` limits a *single* request's share of a step while leaving the total alone. It helps when a few very long prompts would otherwise take every step's budget from many short ones. With `long_prefill_token_threshold_adaptive`, the cap never falls below a fair share of the budget. The limit is ignored when the long request is alone, since there is nobody to protect.

---

## 12. Decode First or Prefill First

vLLM serves decodes first. The alternative, prefill first, is what SGLang does by default, and the choice is a real trade.

| | Decode first (vLLM) | Prefill first (SGLang default) |
|---|---|---|
| Inter-token latency | Smooth; bounded by the budget | Interrupted by prefill batches |
| Time to first token under load | New prompts get leftover budget | New prompts run immediately |
| Batch composition | Mixed | Homogeneous; each batch can use a phase-specific kernel |
| Filling an empty server | Gradual | Fast; running batch grows quickly |

With many running requests and a small budget, decode-first can starve prefill. If 1,000 requests are decoding under a budget of 2,048, only 1,048 tokens per step are left for prompts. This is stable as long as arrivals need less than that, and otherwise the queue grows without limit.

Two options move vLLM along this axis. `prefill_schedule_interval = N` admits prefill only every `N`-th step, which leaves the steps in between fast and uniform. `max_num_active_seqs` caps how many requests may run at once without shrinking the buffers and CUDA graphs that `max_num_seqs` sizes.

SGLang, for its part, can mix chunks into decode batches with `--enable-mixed-chunk`, and has delay options that hold prefills back. With enough tuning each engine can imitate the other. The defaults differ because the projects started from different workloads.

---

## 13. Asynchronous Scheduling

### 13.1 The gap

In a simple loop the CPU and GPU take turns:

```
CPU:  [schedule 1][      idle      ][process 1][schedule 2][      idle      ]
GPU:              [    step 1      ]                       [    step 2      ]
```

Between steps the GPU waits while the CPU copies out tokens, checks stop conditions, updates grammars, schedules, and prepares inputs. If that takes 4 ms and the step takes 12 ms, a quarter of the hardware is idle. The faster the GPU, the worse the ratio.

V0's answer was *multi-step scheduling*: schedule once, run eight steps. It cut overhead, but new requests waited up to eight steps, tokens arrived in bursts, and most features were incompatible. It is gone.

### 13.2 The solution

Asynchronous scheduling, on by default, plans step N+1 **while step N is running**:

```
CPU:  [schedule 1][schedule 2][process 1][schedule 3][process 2] …
GPU:              [    step 1      ][    step 2      ][    step 3 …
```

The obvious objection is that step 2 needs the token that step 1 has not produced yet. The answer is that the *scheduler* does not. It needs to know only that there will be one. So:

1. After scheduling step N, `AsyncScheduler` adds a **placeholder** to each request that will produce a token (`num_output_placeholders += 1`).
2. The next `schedule()` counts placeholders as tokens, allocates their KV slots, and emits a step whose input token is "whatever the last step sampled".
3. On the GPU, the sampled IDs stay in device memory, and the next step's input is gathered from there. The value never makes a round trip through the CPU before it is used.
4. A copy travels to the CPU in the background for streaming and stop checks.

The placeholder idea was demonstrated first by SGLang's overlap scheduler (File 09).

### 13.3 A step-by-step timeline

Follow one request with a finished prompt of 100 tokens through three steps. `C` is `num_computed_tokens`, `T` the number of known tokens, and `H` the number of placeholders.

| Moment | Event | C | T | H |
|---|---|---|---|---|
| t0 | Step 1 scheduled: the last prompt chunk | 100 | 100 | 1 |
| t1 | Step 2 scheduled. `remaining = T + H − C = 1`, input token unknown | 101 | 100 | 2 |
| t2 | Step 1 finishes on the GPU. Token 101 is in device memory, and step 2 starts at once | 101 | 100 | 2 |
| t3 | Token 101 reaches the CPU, is checked, and is sent to the user | 101 | 101 | 1 |
| t4 | Step 3 scheduled | 102 | 101 | 2 |
| t5 | Token 102 arrives, and it is end-of-sequence | 102 | 102 | 1 |
| t6 | Request finished. Step 3's row is still running, and its result will be dropped | – | – | – |

Between t2 and t3 the GPU is already working on step 2. In the synchronous design it would have waited from t2 until the end of the scheduling for step 2. The table also shows why the scheduler must be careful with `C`: at t4 it says 102 although only 101 tokens have really been computed.

### 13.4 What it costs

- **One wasted step per finished request.** End-of-sequence is discovered after the following step has been scheduled. That row's result is thrown away. With outputs of several hundred tokens, the waste is well below 1%. When a request will stop because of `max_tokens`, the scheduler knows in advance and does not schedule the extra step.
- **Features that need the token value on the CPU** must be adapted. A grammar needs the sampled token to compute the next mask. In that case the engine delays the mask computation until the token arrives, while the forward pass itself proceeds (§21).
- **Harder reasoning about state.** The counts are optimistic. Code that frees memory must ask what the GPU has finished, not what has been scheduled.

### 13.5 Depth

`async_scheduling_depth` (default 2) is the number of steps in flight. Two is enough when the CPU's work fits within one GPU step. A deeper queue helps when a round trip takes longer than a step, for example in multi-node decoding with small batches. It is not free, since each extra level adds one more step of wasted work at each stop.

---

## 14. Preemption

File 03 §16 described the mechanism: free the blocks, reset the count of computed tokens to zero, put the request at the front of the waiting queue. This section covers the policy.

**Choosing the victim.** Under FCFS it is `running[-1]`, the most recently admitted request. It has usually made the least progress, so the least work is lost, and older requests keep their promise. Under priority scheduling it is the request with the worst `(priority, arrival_time)`.

**Undoing decisions in the same step.** With priorities, the victim may already have been scheduled earlier in this very step. The scheduler then takes its tokens back into the budget, returns its encoder budget, removes it from the output, and continues. This is one of the few places where a step's decisions are revised.

**Late results.** With asynchronous scheduling, a preempted request can still have output arriving from the previous step. Those tokens are valid and are delivered, but they must not advance the counters that have just been reset. They are tracked separately as *stale* output.

**Self-preemption.** If the request that needs a block is itself the lowest-ranked, it preempts itself. Under FCFS the loop ends there. Under priority scheduling it goes on, because the requests behind it in the list may rank higher and now have room.

**A priority example.** Memory is full. Requests P (priority 5), Q (priority 5, newer), and R (priority 1) are running, in that list order. P needs a block.

- The worst `(priority, arrival)` is Q, so Q is preempted although it comes after P in the list and may not have been visited yet. P gets its block.
- In the next step R needs a block. The worst is now P. P has *already been scheduled in this step*, because it comes first in the list. The scheduler withdraws P's token, returns it to the budget, frees P's blocks, and gives R what it needs.
- If a request S with priority 0 is waiting, it still gets nothing in either step. Waiting requests never cause preemption, whatever their priority. S is admitted as soon as blocks are free, ahead of P and Q.

The last point surprises people who expect strict priorities. If urgent requests must start immediately, keep headroom for them with `watermark`, or give them their own replica.

**Resuming.** Preempted requests go to the head of the queue, and their blocks may still be in the prefix cache, so a quick resumption costs little. But a request is not admitted in a step in which something was preempted, which prevents a loop where one victim's return evicts the next.

The best preemption is one that does not happen. §16 is about admitting less; §33 lists the remedies.

---

## 15. Priorities and Fairness

### 15.1 The two built-in policies

`--scheduling-policy fcfs` is the default: arrival order, no starvation, and no awareness of size or importance. `--scheduling-policy priority` orders by the request's `priority` field, where **lower values run earlier**, with arrival time as the tie-break. It also changes victim selection, so a high-priority request that needs memory takes it from a low-priority one.

Priority has no aging. If high-priority traffic alone fills the server, low-priority requests wait forever. Either reserve capacity outside vLLM or have the gateway raise the priority of requests that have waited long.

### 15.2 Why not shortest job first?

Serving short jobs first minimizes mean latency in theory. The size of an LLM request is its output length, which is unknown. Research has tried predicting it: with a small model (FastServe, arXiv 2305.05920, instead demotes requests as they consume service time), or by learning only the *relative order* of lengths, which is easier than the values (arXiv 2408.15792). None is built into vLLM. Two practical approximations are available: route by *prompt* length to different pools, and give known-short request types, such as classification or title generation, a better priority.

### 15.3 Fairness between tenants

FCFS is fair per request, not per user. One tenant sending 1,000 requests gets 1,000 places in the queue. The *Virtual Token Counter* (Sheng et al., arXiv 2401.00588) defines fairness in tokens served, weighted by cost, and picks the least-served tenant next. vLLM leaves this to the layer above. Rate limits in the gateway, per-tenant queues that release requests at a controlled pace, and priorities derived from recent usage all work, and they have one advantage: the gateway sees all replicas, while a scheduler sees only its own.

### 15.4 Custom schedulers

`--scheduler-cls` accepts a class path. Subclassing `Scheduler` or `AsyncScheduler` is possible, but the interface is internal and changes between releases. Prefer the supported options and the gateway unless you are prepared to maintain a fork.

---

## 16. Admission Control and Overload

### 16.1 Unlimited queues are a trap

By default, vLLM accepts every request. If arrivals exceed capacity for a while, the queue grows, every request in it waits longer than its client is willing to, and the server spends its time on answers that nobody is waiting for. When clients time out and retry, load rises further. Throughput looks excellent and goodput is zero.

### 16.2 Two limits

- **`--max-num-queued-reqs`** caps requests in flight, waiting plus running. A coarse safety valve. A reasonable size is `data_parallel_size × max_num_seqs` plus the queue you are willing to hold.
- **`--max-num-queued-tokens`** caps the prompt tokens of requests that have not produced a first token. This is the better control for latency, because it translates directly:

```
limit = target TTFT × prefill throughput
```

If the deployment prefills 40,000 tokens per second and the target is 2 seconds, set 80,000. A request that would push the backlog above the limit is refused at once with **HTTP 503**, and a load balancer can try another replica.

Both are enforced in the API server process, before the request costs the engine anything, and they cover all data-parallel ranks behind that server. The token count is conservative: a long prompt counts in full until its first token appears, and cache hits are not subtracted because the API server does not know about them.

### 16.3 What overload looks like

Suppose a replica can prefill 30,000 tokens per second beside its decodes, and for ten minutes it receives 36,000. The surplus of 6,000 tokens per second accumulates:

| Time | Backlog (tokens) | Wait for a new request | Requests that still meet a 2 s target |
|---|---|---|---|
| 0:10 | 60,000 | 2 s | most |
| 1:00 | 360,000 | 12 s | none |
| 10:00 | 3.6 million | 120 s | none |
| After the spike, at 24,000 tokens/s | shrinks by 6,000/s | | none for 10 more minutes |

A 20% overload for ten minutes causes twenty minutes of total failure. With `--max-num-queued-tokens 60000`, the replica turns away one request in six during the spike, serves the others within 2 seconds, and recovers the moment the spike ends. The number of requests *computed* is the same in both cases. The number that were *useful* differs by almost everything.

### 16.4 Shedding is a feature

A fast 503 is more useful than a slow answer. It keeps latency stable for accepted requests, signals the autoscaler, and lets a router do its job. Export `vllm:admission_rejections` and alert on it, but do not treat a small nonzero rate during spikes as a failure.

---

## 17. The Queueing View

A few results from queueing theory predict most of what operators see.

**Little's law.** The average number of requests in the system equals arrival rate times average time in the system: `L = λ · W`. If requests arrive at 10 per second and take 20 seconds, 200 are present. If KV memory holds 150, the queue must grow. No scheduling policy can change that. Only shorter requests, faster steps, or more memory can.

**Utilization and waiting.** For a single server with random arrivals, waiting time grows like `ρ/(1 − ρ)`, where `ρ` is load relative to capacity. At 70% load the factor is 2.3, at 90% it is 9, at 95% it is 19. This is the cliff at the right end of every latency–throughput curve (File 11).

**Variability.** Waiting also grows with the variance of service times. LLM service times are extremely variable, since a 20-token answer and a 20,000-token reasoning trace differ by a factor of 1,000. Separating traffic classes into different pools reduces the variance *within* each pool, and this is often more effective than any clever policy inside one.

**An LLM engine is not a simple queue.** Its service rate depends on how many requests are being served. Up to the saturation batch, admitting more raises the total rate, and beyond it only spreads the same rate over more users. This has a practical consequence: throughput is flat past saturation while latency keeps rising, so running *at* saturation gives nothing over running slightly below it.

---

## 18. What TTFT and ITL Are Made Of

```
TTFT = network + tokenization and preprocessing
     + queue wait                      vllm:request_queue_time_seconds
     + prefill steps                   vllm:request_prefill_time_seconds
     + first sampling, detokenization, return path

ITL  = duration of the step that produced the token
     + steps in which the request was not scheduled
     + streaming delay (batched by --stream-interval)
```

**TTFT under light load** is prefill time, so work on cache hits and compute. **Under heavy load** it is queue wait, so work on capacity and admission. The two have opposite remedies, and the split between the queue and prefill metrics tells you which regime you are in.

**ITL** equals step time in the normal case. Three things disturb it:

1. *Prefill in the same step.* The budget controls this.
2. *Preemption.* The request disappears for many steps, and one gap of seconds shows up in the 99th percentile.
3. *Jitter on the CPU side:* garbage collection, tokenization of a huge prompt on a shared core, or slow clients.

**A TTFT budget, itemized.** For a request with 2,500 prompt tokens, 1,800 of them cached, on the busy replica of §38:

| Component | Typical | At the 99th percentile |
|---|---|---|
| Network, TLS, gateway | 15 ms | 60 ms |
| Template, tokenization, hashing | 4 ms | 15 ms |
| Queue wait | 40 ms | 700 ms |
| Prefill of 700 tokens (one step with decodes, sometimes two) | 55 ms | 110 ms |
| Asynchronous pipeline: result returns after the next step was launched | 5 ms | 20 ms |
| Detokenization and return path | 5 ms | 30 ms |
| **Total** | **≈ 125 ms** | **≈ 935 ms** |

The typical request spends its time on computation, while the unlucky one spends it in the queue. Optimizing kernels improves the first column and hardly touches the second, and the second is what a latency target usually refers to.

Average time per output token (TPOT) hides all three. A request with 499 tokens at 15 ms and one gap of 3 seconds has a mean of 21 ms and a terrible user experience. Look at the distribution of `vllm:inter_token_latency_seconds`, not only the mean.

---

## 19. Speculative Decoding in the Scheduler

Speculation needs almost nothing special, because draft tokens are just more tokens to catch up on. A decoding request with 4 drafts has `remaining = 5`. The scheduler allocates 5 slots, the forward pass verifies them, and `update_from_output()` rolls back what was rejected.

What does need care:

**Budget.** Every decoding request now consumes `K + 1` tokens. With 400 requests and `K = 4`, decodes alone take 2,000 tokens. Under a budget of 2,048, prefill starves. Raise the budget when you enable speculation. `max_num_scheduled_tokens` can be set lower than `max_num_batched_tokens` to leave room for tokens that the drafter appends inside the worker.

**The value of K depends on load.** At small batch sizes the GPU has spare compute and verification is nearly free. At large ones, every rejected token displaces useful work. vLLM lets the scheduler choose `K` from the current batch size, using a table in the speculative configuration (`num_speculative_tokens_per_batch_size`), going down to zero when the batch is large.

**Skipping useless drafts.** If no request in the step can use a draft, because all are in the middle of a prompt or will hit `max_tokens`, the scheduler sets `skip_drafts` and the drafter does not run.

**With asynchronous scheduling,** the scheduler does not know how many drafts were accepted when it plans the next step. It assumes full acceptance for memory, uses placeholders for the draft tokens, and the worker corrects positions on the GPU. File 12 goes deeper.

---

## 20. Prefix Caching in the Scheduler

A cache hit reduces a request's `remaining` and therefore its claim on the budget. More hits mean more requests admitted per step, at no extra cost.

By default, admission order ignores the cache. That can be wasteful. Suppose the cache is nearly full, and a cold 20,000-token request is first in line while five requests behind it would hit blocks that are still resident. Admitting the cold one first may evict exactly those blocks.

**Cache-aware admission** (`cache_aware_admission_window = N`) looks at the first `N` waiting requests and admits those with resident prefixes first. It is off by default and bounded in three ways: only requests inside the window move, blocked or partially computed ones keep their place, and the feature is active only when KV usage exceeds `cache_aware_admission_threshold` (default 0.5), since with a half-empty cache there is no eviction to avoid. It costs one lookup per request in the window per step.

**An example with numbers.** The pool has 1,000 blocks: 900 are held by running requests, and the 100 free ones all contain the cached history of a conversation K. The queue holds a cold request with 80 blocks, then K's next turn, which would hit all 100 blocks and needs 5 new ones.

- *Arrival order:* the cold request takes 80 of the 100 free blocks and destroys K's history from its tail. K then matches 20 blocks and must compute 85, which do not fit until something finishes. Work done: 165 blocks.
- *Cache-aware order:* K is admitted first. Its 100 blocks are touched and leave the free queue, and its 5 new blocks must come from the next request to finish. The cold request waits a little longer. Work done: 85 blocks.

The second order does about half the prefill work for the same two requests. The cold request pays for it with some extra delay, bounded by the window size.

This is a cautious form of the longest-prefix-match policy that SGLang offers (File 08). The caution has a reason: an unbounded version can starve cold requests.

Across replicas, the *router* makes the cache-aware decision, and it matters far more than local ordering. Sending a request to the replica that holds its prefix saves the entire prefill (File 07).

---

## 21. Structured Outputs in the Scheduler

A request with a JSON schema or grammar needs a compiled grammar before it can sample. Compilation takes from under a millisecond to seconds for very large schemas. It runs in a thread pool, and the request waits in a blocked state without delaying the others.

Once running, each step needs a mask of allowed tokens per constrained request. The mask for step N+1 depends on the token sampled in step N, which clashes with asynchronous scheduling. vLLM resolves this by splitting *execution* from *sampling*. The forward pass of step N+1 starts immediately, as it needs only the token on the GPU. Meanwhile the CPU receives the token of step N, advances the grammar, computes the mask, and sends it in time for the sampler at the end of the step. If the CPU finishes before the GPU reaches sampling, nothing is lost. For large models that is the normal case. For small, fast models with complicated grammars the mask can become the bottleneck.

With speculative decoding, each draft position needs its own mask, and drafts that violate the grammar are cut before verification.

---

## 22. LoRA in the Scheduler

GPU memory holds at most `max_loras` adapters at once, and one batch can use only those. The scheduler collects the adapters of all running requests, and when the set is full, a waiting request with a different adapter is **skipped**, not blocked: requests behind it that use loaded adapters go ahead.

This keeps the batch full, but it can delay a rare adapter for as long as popular ones stay busy. If you serve many adapters with a skewed distribution, watch per-adapter queue times. The remedies are a higher `max_loras`, which costs memory, or routing so that each replica serves a subset (File 18).

---

## 23. Multimodal Inputs in the Scheduler

Images, video, and audio pass through an encoder whose output embeddings replace placeholder tokens in the prompt. The scheduler tracks two more resources for them:

- an **encoder compute budget** per step, so that a request with 20 images does not stall the batch;
- an **encoder cache** that holds embeddings from when they are computed until the prefill has consumed them, and longer if other requests use the same image.

When a prefill chunk reaches a placeholder range, the encoder must have run. If the budget or the cache has no room, the scheduler shortens the chunk so that it ends just before the image, and the request goes on in a later step. Text and image requests thus interleave in small pieces. `--disable-chunked-mm-input` forbids splitting *inside* one image, for models whose attention over image tokens is bidirectional.

Encoders can also run on separate GPUs, with embeddings transferred to the language model. The scheduler then treats a missing embedding like a pending KV load (File 14).

---

## 24. Requests That Wait for KV

With a KV connector, a waiting request may find part of its prompt in host memory or on another machine. Two modes exist. In a **synchronous** load, the request joins the step and the worker loads the data before using it, which is good for small, fast loads. In an **asynchronous** load, the scheduler allocates blocks, starts the transfer, and parks the request. The batch goes on without it.

How the two modes compare can be estimated. Loading 10,000 tokens at 80 KB per token per GPU is 800 MB, or 16 ms at 50 GB/s from host memory. Done synchronously, all 200 decoding users wait an additional 16 ms once, which is hardly noticeable. The same load from a remote store at 5 GB/s takes 160 ms, a visible freeze, and must be asynchronous. An asynchronous load costs the request at least one extra scheduling round, so for tiny loads the synchronous path has better latency.

Parked requests hold blocks but compute nothing, and that creates its own tuning questions:

- `max_num_inflight_kv_loads` lets transfers begin even when all running slots are taken, so data is ready when a slot opens, and caps how many may be parked.
- `max_async_kv_loads_per_step` limits how many start per step. Each start allocates blocks for a whole prompt on the scheduler thread, and in data-parallel MoE serving every rank waits for the slowest.
- Requests that already hold blocks are always resumed before new ones are admitted. Otherwise their memory would sit idle.

`vllm:num_requests_waiting_by_reason` separates requests waiting for *capacity* from those *deferred* by such conditions. A long "deferred" queue points to the network or the store, not to a shortage of GPUs.

---

## 25. Prefill–Decode Disaggregation

### 25.1 The idea

Chunked prefill reduces interference and does not remove it. Disaggregation does, by running prefill and decode on different instances. A prefill instance computes the prompt's KV and transfers it. A decode instance generates. Each pool can be tuned alone: large budget and few sequences on one side, small batches of uniform decode steps on the other.

The foundational papers are **Splitwise** (arXiv 2311.18677), **DistServe** (arXiv 2401.09670), which frames the goal as goodput under separate TTFT and TPOT targets, and **Mooncake** (arXiv 2407.00079), the production system behind Kimi. File 15 covers them, and the transfer machinery is in File 03 §18.

### 25.2 What it does and does not do

vLLM's documentation is blunt: *disaggregated prefill does not improve throughput*. The total work is the same, plus a transfer. What it provides is control of tail inter-token latency, and independent tuning of the two latency targets. At a **fixed latency target**, that can mean more requests per GPU, which is what the papers measure. If your latency targets are loose, you gain nothing but complexity.

### 25.3 The pool ratio, worked

Let requests arrive at rate `λ` with `P` uncached prompt tokens and `D` output tokens. A prefill instance processes `R_p` tokens per second within the TTFT target. A decode instance produces `R_d` tokens per second within the ITL target.

```
prefill instances = λ · P / R_p
decode instances  = λ · D / R_d
ratio             = (P / R_p) : (D / R_d)
```

With `R_p = 30,000` and `R_d = 5,000`:

| Workload | P (uncached) | D | Prefill : decode |
|---|---|---|---|
| Chat | 1,000 | 300 | 0.033 : 0.060 ≈ 1 : 2 |
| Summarization | 12,000 | 300 | 0.40 : 0.06 ≈ 7 : 1 |
| Reasoning | 1,000 | 8,000 | 0.033 : 1.6 ≈ 1 : 48 |
| Agent, 95% cached | 2,000 of 40,000 | 400 | 0.067 : 0.08 ≈ 1 : 1 |

The ratio depends strongly on the workload and shifts during the day. A fixed split that is right at noon wastes GPUs at midnight, and for that reason orchestrators such as Dynamo and llm-d adjust pool sizes continuously.

---

## 26. Pipeline Parallelism in the Scheduler

With `P` pipeline stages, a single batch keeps only one stage busy. The engine therefore keeps `P` different batches in flight, and the scheduler must build each from requests that are *not* already in the pipeline. A request that is one token behind and currently travelling through stage 2 cannot be scheduled again until its token emerges.

In V1 this falls out of the counters: after scheduling, `num_computed_tokens` has caught up, `remaining` is zero, and the request is skipped. With asynchronous scheduling, where placeholders would make it eligible again, an explicit rule spaces decodes of the same request `pp_size` steps apart.

**A small example.** Take two stages of 10 ms each and 100 decoding requests.

```
All 100 in one batch:  stage 0 |AAAA|    |AAAA|    |     step every 20 ms
                       stage 1 |    |AAAA|    |AAAA|     100 tokens per 20 ms, stages idle half the time

Two batches of 50:     stage 0 |A |B |A |B |             each batch every ~20 ms at the old speed,
                       stage 1 |  |A |B |A |             less if a batch of 50 runs faster
```

In the bandwidth-bound region, a batch of 50 takes almost as long as one of 100, say 9 ms. Two batches in flight then deliver 100 tokens every 18 ms instead of every 20, and each user sees *better* latency than before, not worse. The real gain appears when memory allows more requests: 100 per batch, 200 in total, gives twice the throughput at the same latency. Pipeline parallelism pays off only if there are enough requests to fill all stages.

Two details affect performance. Requests should be spread evenly over the `P` batches, or stages idle. And a large prompt should be cut into `P` pieces of similar size so that every stage has prefill work at the same time. `pp_microbatch_min_tokens` (default 4,096) governs this: chunks are sized at the prefill backlog divided by `P`, but not smaller than this value.

---

## 27. Data Parallelism and MoE

For dense models, data-parallel ranks are independent, each with its own scheduler. For MoE models with expert parallelism they are **not**: every rank takes part in the all-to-all exchange of every MoE layer, so all ranks must execute the same number of forward passes at the same time.

**Dummy steps.** If any rank has work, all must run. A rank without requests executes a dummy forward pass, so that the collectives complete. The DP coordinator process tracks whether the group is active.

**The slowest rank sets the pace.** If one rank runs a 2,000-token prefill while seven decode, all eight take the time of the prefill step. With random arrivals, *some* rank is usually prefilling, so *all* ranks are usually slow. The more ranks, the worse.

A quick calculation shows the size of the effect. If each rank independently has prefill work in 10% of its steps, the chance that at least one of `R` ranks does is `1 − 0.9^R`:

| Ranks | Steps slowed by some rank's prefill |
|---|---|
| 1 | 10% |
| 8 | 57% |
| 16 | 81% |
| 72 | 99.9% |

On a 72-GPU rack, a prefill rate that would be harmless on one GPU makes every step a slow one. Without coordination, wide expert parallelism and mixed prefill and decode do not go together. This is the strongest argument for disaggregating large MoE deployments, where the decode pool never sees a prefill at all.

**Prefill hold** (`--enable-prefill-hold`) attacks this directly. Ranks agree, through a small CPU all-reduce per step, to hold back prefills for a moment and release them together. One slow step then serves eight prompts instead of eight slow steps serving one each. `prefill_hold_ttft_weight` sets the balance: higher values favor the waiting prompts, lower ones the running decodes. `prefill_hold_max_wait` is a hard limit, 1 second by default.

Load balancing between ranks matters for the same reason. Eight ranks with equal token counts finish together. File 05 covers routing across ranks.

---

## 28. Scheduling Hybrid Models

Models with recurrent layers constrain where a prefill chunk may *end*. A reusable state checkpoint can be saved only at certain positions, so when prefix caching is active, the scheduler aligns chunk ends to block boundaries of the recurrent group. If the remaining budget is smaller than one aligned chunk, the request gets nothing in this step, which is one of the reasons for `n = 0` in §6.

Sliding-window models use less memory per request as they grow, so the admission check for the "full sequence" counts only what the window retains.

For compressed-attention models such as DeepSeek-V4, partial compression groups are additional state. A prefix hit may require *replaying* the last window of tokens to rebuild it, so a hit that is not longer than the replay window is ignored, because it would save nothing.

These rules are applied automatically. They are worth knowing when a trace shows chunks of odd sizes, or a cache hit shorter than you expected.

---

## 29. Parallel Sampling and Beam Search

The scheduler sees neither. A request with `n = 4` arrives as four requests that share a prompt. The first computes it and the others hit the prefix cache (File 03 §11). If only one slot is free, they may run at different times, and the front end waits for all of them before it completes a non-streaming response.

Beam search is a client of the engine: each step of the search submits one-token requests and waits for the results. It is limited by round trips, not by the GPU, so expect low throughput.

Consequently there is no group-level preemption. Each of the four samples can be preempted alone.

---

## 30. Aborts and Stops

**Aborts** come from three sources: a client that disconnects, a stop string found by the front end, and an explicit API call. The abort travels to the engine core as a message, the scheduler removes the request from whichever queue holds it, and its blocks are freed. If a connector is still sending those blocks, they are freed when it reports completion.

**A step in flight cannot be recalled.** The aborted request's row is computed and its output ignored.

**Disconnect detection matters more than it seems.** If a proxy in front of vLLM buffers responses and does not pass on the client's disconnect, the engine will generate thousands of tokens for nobody. Test this path: start a long generation, close the client, and check that `vllm:num_requests_running` falls.

**Timeouts** are not built into the scheduler. Enforce them in the gateway, and make sure that a gateway timeout results in a closed connection upstream.

---

## 31. What a Step Looks Like on the Wire

`SchedulerOutput` goes from the engine core to the workers every step. Its design goal is to be *small*, because it is serialized and broadcast to every GPU process.

| Field | Content |
|---|---|
| `scheduled_new_reqs` | Full data for requests that the workers have not seen: prompt tokens, sampling parameters, block IDs |
| `scheduled_cached_reqs` | For known requests, only the differences: mostly new block IDs |
| `num_scheduled_tokens` | The decision itself, `{request_id: n}` |
| `scheduled_spec_decode_tokens` | Draft tokens to verify |
| `scheduled_encoder_inputs` | Which images or clips to encode |
| `finished_req_ids`, `preempted_req_ids` | Whose cached state to drop |
| `kv_cache_block_copies` | Copy-on-write copies to perform first |
| `new_block_ids_to_zero` | Blocks to clear |
| `num_spec_tokens_to_schedule`, `skip_drafts` | Instructions for the drafter |
| `kv_connector_metadata` | Transfers to start |

A decode step for 500 requests carries 500 small integers and the few block IDs that were newly assigned. Token values are absent: the workers have them already, on the GPU.

---

## 32. Observability

| Question | Metric |
|---|---|
| Is there a queue, and why? | `vllm:num_requests_waiting`, `…_waiting_by_reason` |
| How full is the batch? | `vllm:num_requests_running`, `vllm:iteration_tokens_total` |
| Is memory the limit? | `vllm:kv_cache_usage_perc`, `vllm:num_preemptions` |
| Where does TTFT go? | `vllm:request_queue_time_seconds` against `vllm:request_prefill_time_seconds` |
| Is ITL steady? | `vllm:inter_token_latency_seconds` (histogram) |
| How much work did the cache save? | `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries` |
| Is load being shed? | `vllm:admission_rejections` |

`vllm:iteration_tokens_total` deserves more attention than it gets. Its distribution shows two humps: decode-only steps at the left, and steps with prefill chunks near the budget at the right. If the right hump dominates, the server is prefill-bound. If it is missing while requests wait, something other than the token budget is limiting admission.

For individual requests, enable tracing or per-request metrics (File 07). For step-level analysis, `--enable-logging-iteration-details` logs the composition of each step.

---

## 33. Tuning Guide

Start from a clear target and change one thing at a time.

**The goal is low inter-token latency (interactive chat, voice).**
1. Lower `--max-num-batched-tokens` until the 99th percentile of ITL meets the target (§11.2 gives a first estimate).
2. Lower `--max-num-seqs` if decode-only steps are already too slow.
3. Consider speculative decoding, since small batches leave compute unused.
4. If long prompts still cause spikes, consider disaggregation.

**The goal is throughput (batch jobs, synthetic data).**
1. Raise `--max-num-batched-tokens` to 16K or more.
2. Raise `--max-num-seqs` until KV usage is near 100% with rare preemptions.
3. Set `--stream-interval` to 10 or higher, or do not stream at all.
4. Sort or group prompts by shared prefix before submitting.

**The goal is low time to first token under load.**
1. Look at queue time first. If it dominates, add capacity or shed load (§16).
2. Improve the hit rate: routing, prompt layout, offloading.
3. Protect short prompts with `--long-prefill-token-threshold`.

**A finite batch of offline work.** One more effect appears here. When the last requests have been admitted, the running batch shrinks as they finish, and the GPU spends the end of the job on a few long outputs at small batch size. If 1% of 10,000 prompts produce 20× longer outputs, that tail can take as long as the bulk. Submit prompts with long expected outputs *first*, or split the job so that another one fills the space behind it.

**The workload has long outputs (reasoning).**
1. Memory is the constraint. Use FP8 KV and FP8 or FP4 weights.
2. Limit `--max-num-seqs` so that `max_num_seqs × typical final length` stays within about 90% of capacity.
3. Set a small `--watermark`, for example 0.02, if requests are preempted soon after admission.

---

## 34. Common Pitfalls

| Symptom | Likely cause | What to do |
|---|---|---|
| Requests wait, KV usage is low | `max_num_seqs` reached, the LoRA limit, or a full recurrent-state pool | Check `waiting_by_reason`, then raise the limit that binds |
| Text freezes for hundreds of milliseconds | Prefill chunks as large as the budget | Lower `max_num_batched_tokens` |
| Text freezes for seconds | Preemption | Free or save memory (File 03 §16) |
| ITL is good, TTFT grows without bound | Arrivals exceed the prefill budget left by decodes | Add replicas, or raise the budget and accept higher ITL |
| Throughput fell after enabling speculation | Large batch, so verification displaces work | Set K by batch size |
| One replica is slow, others idle | Router ignores load, or affinity is too strong | Combine prefix affinity with load |
| All DP ranks slow whenever one gets a long prompt | MoE lockstep | `--enable-prefill-hold` |
| Startup fails with an unknown argument | A V0-era flag | Remove `--num-scheduler-steps`, `--swap-space`, `--preemption-mode`, `--scheduler-delay-factor` |

---

## 35. Comparison With SGLang's Scheduler

| Aspect | vLLM 0.36 | SGLang 1.0 |
|---|---|---|
| Formulation | Tokens to catch up on; no phases | Explicit prefill and decode batches |
| Default order | Decode first, prefill fills the budget | Prefill first when a new batch can be formed |
| Mixing phases | Always | `--enable-mixed-chunk` |
| Step limit | `max_num_batched_tokens` | `--chunked-prefill-size`, `--max-prefill-tokens` |
| Overcommitment | Admit if the current sequence fits; preempt when wrong | Reserve a predicted share of future output (`new_token_ratio`, `--schedule-conservativeness`); retract when wrong |
| Queue policies | `fcfs`, `priority`, cache-aware window | `fcfs`, `lpm`, `priority`, `uniboost`, and others |
| CPU–GPU overlap | Asynchronous scheduling, configurable depth | Overlap scheduler |

The difference in overcommitment deserves a comment. vLLM asks "does this request fit *now*?" and relies on cheap recovery. SGLang asks "will it still fit after everyone has generated a typical amount?" and adapts its estimate: the ratio starts at 0.7, decays while things go well, and jumps up after a retraction. SGLang's approach admits more carefully when outputs are long. vLLM's needs no estimate. On steady traffic they converge to similar batch sizes.

In practice, the choice between engines should not rest on scheduler design. Both keep the GPU busy on a well-tuned deployment, and published differences between them are often smaller than the effect of one wrong setting in either. What the comparison is good for is translation. If you know that a workload runs well on one engine, the table tells you which settings to reach for on the other: a `--schedule-conservativeness` above 1 corresponds roughly to a lower `--max-num-active-seqs` or a nonzero `--watermark`, and a small `--chunked-prefill-size` with mixed chunks corresponds to a small `--max-num-batched-tokens`.

---

## 36. Research Lineage

- **Orca** (OSDI 2022): iteration-level scheduling and selective batching. The foundation.
- **PagedAttention / vLLM** (SOSP 2023, arXiv 2309.06180): on-demand memory, which makes aggressive admission possible, and preemption, which makes it safe.
- **Sarathi** (arXiv 2308.16369) and **Sarathi-Serve** (OSDI 2024, arXiv 2403.02310): chunked prefill, decode-first batches with a token budget. V1's scheduler is a direct descendant.
- **DeepSpeed-FastGen** (arXiv 2401.08671): "Dynamic SplitFuse", an independent formulation of the same idea that fixes the total tokens per forward pass. It is often confused with the Sarathi papers.
- **FastServe** (arXiv 2305.05920): preemptive multi-level feedback queues at token granularity.
- **Virtual Token Counter** (arXiv 2401.00588): token-level fairness between clients.
- **Splitwise** (arXiv 2311.18677), **DistServe** (arXiv 2401.09670), **Mooncake** (arXiv 2407.00079): phase disaggregation.
- **Learning to rank** (arXiv 2408.15792): approximate shortest-job-first by predicting relative output length.

Engine work absorbed the first three completely and exposes the disaggregation line as a deployment option. Length prediction and token-level fairness remain mostly outside the engines, because they depend on knowledge that a gateway has and a scheduler does not.

---

## 37. Configuration Reference

| Option | Default | Notes |
|---|---|---|
| `--max-num-batched-tokens` | By hardware (§11.3) | Tokens per step. The main latency–throughput control |
| `--max-num-scheduled-tokens` | Same as above | Lower it to leave room for drafts |
| `--max-num-seqs` | By hardware | Sizes buffers and CUDA graphs, and caps running requests |
| `--max-num-active-seqs` | `max_num_seqs` | Caps running requests only |
| `--long-prefill-token-threshold` | 0 (off) | Per-request limit per step |
| `--max-num-queued-reqs`, `--max-num-queued-tokens` | None | Overload protection, HTTP 503 |
| `--scheduling-policy` | `fcfs` | Or `priority` |
| `--scheduler-reserve-full-isl` | on | Admit only if the whole sequence fits |
| `--watermark` | 0.0 | Free-block margin at admission |
| `--cache-aware-admission-window` | 0 (off) | Prefer resident prefixes |
| `--prefill-schedule-interval` | 1 | Admit prefill every N steps |
| `--enable-prefill-hold` | off | Synchronize prefills across MoE DP ranks |
| `--pp-microbatch-min-tokens` | 4,096 | Pipeline parallelism |
| `--async-scheduling` | on where supported | Overlap CPU and GPU |
| `--async-scheduling-depth` | 2 | Steps in flight |
| `--stream-interval` | 1 | Tokens per streamed update |

---

## 38. An End-to-End Example: Tuning a Chat Service

**Workload:** 25 requests per second, average prompt 2,500 tokens of which 1,800 are a shared system prompt and history, average output 350 tokens. **Targets:** 99th percentile TTFT below 1.5 s and ITL below 60 ms. **Hardware:** replicas of LLaMA-3 70B FP8 on four H100s, as in §11.2.

**Step 1: demand.** Decode: `25 · 350 = 8,750` tokens per second. Uncached prefill, with a realistic 65% hit rate: `25 · 2,500 · 0.35 ≈ 21,900` tokens per second.

**Step 2: the budget.** From §11.2, an ITL of 60 ms allows about 1,900 tokens per step with 200 running requests. Choose 1,792, leaving some margin.

**Step 3: capacity of one replica.** Suppose 200 requests are running. Each step produces 200 output tokens and has room for 1,592 prefill tokens. A full step takes about 55 ms, so there are 18 steps per second: 3,600 output tokens and 28,900 prefill tokens per second at most.

**Step 4: replicas.** Decode needs `8,750 / 3,600 = 2.4` replicas and prefill `21,900 / 28,900 = 0.8`. Decode binds, so three replicas would run at 81% load. By §17, waiting at that load is several times the service time of a step but still short. Four replicas give 61% and survive the loss of one.

**Step 5: check memory.** Little's law gives the number of requests in the system. At 55 ms per token, a request takes `350 · 0.055 ≈ 19 s`, plus prefill. So `25 · 20 = 500` requests are present, 125 per replica with four. At an average of 2,700 live tokens they need 337,000 tokens, half of the 708,000 available (File 03 §15). Memory is no constraint, and the free half works as prefix cache.

**Step 6: protect the target.** One replica prefills 28,900 tokens per second at most. For a TTFT of 1.5 s, set `--max-num-queued-tokens` to about 40,000 per replica.

**Step 7: measure.** The plan rests on two guesses, the 65% hit rate and 60% compute efficiency. Replay recorded traffic, read `prompt_tokens_by_source` and the ITL histogram, correct the guesses, and repeat steps 2 to 6. If the hit rate turns out to be 85%, the cheapest improvement was in the router rather than the scheduler.

---

## 39. Frequently Asked Questions

**Why does a single request on an idle server not use the whole GPU?** During decode it is one token per step, and the time goes into reading weights. The scheduler has nothing to batch it with. Speculative decoding is the only tool that helps a lone request.

**Should `max_num_seqs` be as high as possible?** It sizes per-request buffers and determines which CUDA graphs are captured, so very high values cost memory and startup time. It also sets how far the engine may overcommit. A value of 1.2 to 1.5 times the concurrency that you actually observe is usually comfortable. Use `max_num_active_seqs` to experiment with lower limits without recapturing graphs.

**Why did my output change after I changed `max_num_batched_tokens`?** The budget changes how prompts are cut into chunks and which requests share a batch. That changes tensor shapes, and floating-point reductions over different shapes round differently. At temperature zero a tie between two nearly equal logits can then go the other way, after which the texts diverge. This is normal numerical behavior rather than a scheduling bug. If you need bitwise reproducibility, for example in RL training, vLLM documents a *batch-invariance* mode that uses deterministic kernels at some cost in speed.

**Is the order of the running list the order of arrival?** Under FCFS, roughly. A preempted request returns to the end of the list when it is readmitted, so it becomes the first candidate for the next preemption. Under sustained pressure the same request can be evicted repeatedly. `vllm:request_num_preemptions` shows whether this happens.

**Do two requests with the same prompt compute it twice if they arrive in the same step?** Usually not. The first registers its blocks during scheduling, and the second finds them (File 03 §8.5). Only the last partial block is computed twice.

**Can I give one request more tokens per step than another?** Not directly. All requests are subject to the same threshold. Use priorities for order, or separate deployments for truly different service classes.

**Why is measured prefill throughput lower than the budget times the step rate?** Decodes use part of the budget, the final chunk of each prompt is usually small, alignment rules shorten chunks on hybrid models, and steps without waiting prompts carry no prefill. Look at `vllm:iteration_tokens_total` to see how full steps really are.

**Does the scheduler know about other replicas?** No. It sees its own requests and its own cache. Any decision that needs a wider view, such as where a conversation should go or whether to scale, belongs to the router or orchestrator.

**When is it worth writing a custom scheduler?** Almost never for performance, since the default is within a few percent of what a per-step policy can achieve. It can be worth it for policy, for example strict tenant isolation inside one replica. Even then, try to express the policy through priorities assigned by the gateway first, because that survives upgrades.

**How do I test a scheduler setting without production traffic?** Record arrival times, prompt lengths, output lengths, and prefix hashes for a day, without any content. Replay them against a test server at the original speed and at 1.5 times the speed. Compare the tail latencies and not the averages. Most scheduler settings change nothing at low load, and their value shows only near saturation, so a test at half load will wrongly suggest that all of them are equal.


---

## 40. Key Takeaways

1. **There are no phases, only tokens to catch up on.** One counter comparison covers prefill, chunking, caching, decoding, speculation, and resumption.
2. **Running first, waiting second.** Decodes are protected, and prompts use the remaining budget.
3. **`max_num_batched_tokens` bounds the duration of a step** and with it the inter-token latency. It is the most important setting.
4. **Admission is optimistic and recovery is cheap.** When recovery becomes frequent, admit less.
5. **The scheduler runs ahead of the GPU.** Placeholders make it possible, and one discarded step per request is the price.
6. **Bound your queue.** A fast 503 protects goodput. An unlimited queue destroys it.
7. **Some problems are not the scheduler's.** Fairness between tenants, cache-aware placement, and pool sizing belong in the router and the orchestrator, which can see all replicas.

---

## 41. Source Pointers

- `vllm/v1/core/sched/scheduler.py`: `schedule()`, `_preempt_request()`, `_update_after_schedule()`, `update_from_output()`.
- `vllm/v1/core/sched/async_scheduler.py`: placeholders. It is short and worth reading in full.
- `vllm/v1/core/sched/output.py`: the message to the workers.
- `vllm/v1/core/sched/request_queue.py`: FCFS and priority queues. `dp_prefill_hold.py`: coordinated prefill.
- `vllm/config/scheduler.py`: every option, with careful docstrings.
- `vllm/v1/engine/core.py`: the loop that calls the scheduler. `admission_control.py`: queue limits.
- `docs/configuration/optimization.md` in the vLLM repository: official tuning advice.
- In this database: File 03 for memory, File 05 for parallelism, File 11 for measurement, File 12 for speculation, File 15 for disaggregation.
