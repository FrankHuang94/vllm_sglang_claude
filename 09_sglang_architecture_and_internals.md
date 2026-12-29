# SGLang Runtime Architecture: Components, Communication, and Execution

> **Audience & scope:** A PRIMARY reference on how SGLang turns a request into tokens: its processes and messages, the scheduler loop and its overlapped variant, batch formation and admission, the model runner, CUDA graphs, attention backends, parallel execution, and the features built on this base. The cache itself is covered in File 08.
>
> **Checked against:** SGLang 1.0.1 source (`python/sglang/srt/`, abbreviated `srt/` below) and its documentation. Last revised 2026-12-29.

---

## Table of Contents

- 1. The Design in One Page
- 2. Processes
- 3. Messages
- 4. The Front: HTTP, Rust, and gRPC
- 5. The Scheduler Loop
- 6. What the CPU Does Between Two Steps
- 7. The Overlap Scheduler
- 8. Requests and Batches
- 9. Choosing the Next Batch
- 10. Admission: How Many Requests Fit?
- 11. Retraction
- 12. A Request's Timeline
- 13. The Model Runner
- 14. Memory Accounting
- 15. Attention Backends
- 16. Other Kernels
- 17. CUDA Graphs for Decoding
- 18. CUDA Graphs for Prefill
- 19. Sampling
- 20. Streaming Back
- 21. Loading Weights
- 22. Tensor Parallelism in the Runtime
- 23. Data Parallelism: Two Kinds
- 24. Pipeline Parallelism
- 25. Disaggregation
- 26. Mixture-of-Experts Execution
- 27. Reinforcement Learning and Weight Updates
- 28. Speculative Decoding in the Runtime
- 29. Long Contexts
- 30. Beyond Text
- 31. A Step-Time Budget
- 32. Reading the Log
- 33. Benchmarks and Profiling
- 34. When Things Go Wrong
- 35. Two Tuning Recipes
- 36. SGLang and vLLM Compared
- 37. Configuration Reference
- 38. Frequently Asked Questions
- 39. Finding Your Way in the Code
- 40. Key Takeaways
- 41. Source Pointers

---

## 1. The Design in One Page

SGLang's runtime is called **SRT**. Its design follows from one observation: at tens of thousands of tokens per second, *Python on the critical path is the enemy*. A GPU step takes 5 to 50 ms. If the CPU spends 5 ms between steps, up to half of the machine is wasted. The answers are:

1. **Split the CPU work over processes.** Tokenization, scheduling, and detokenization run in parallel and communicate by messages.
2. **Overlap the rest with the GPU.** The scheduler prepares step N+1 while the GPU executes step N.
3. **Make launching cheap.** A CUDA graph replaces hundreds of kernel launches with one.
4. **Keep the state on the GPU.** Token IDs, sequence lengths, and KV indices live in GPU tensors that kernels update, so the CPU need not send them again.

```
             HTTP / gRPC / Python
                     │
          ┌──────────▼───────────┐
          │  TokenizerManager    │  templates, tokenization, media, streaming
          └──────────┬───────────┘
                     │ ZMQ
          ┌──────────▼───────────┐        one per GPU:
          │  Scheduler (rank 0)  │◄─────► Scheduler (rank 1..N−1)
          │   └ TpWorker         │  requests broadcast to all ranks
          │      └ ModelRunner   │
          └──────────┬───────────┘
                     │ ZMQ (token IDs)
          ┌──────────▼───────────┐
          │  DetokenizerManager  │  token IDs → text
          └──────────┬───────────┘
                     └──────► back to the TokenizerManager
```

---

## 2. Processes

| Process | Count | Work |
|---|---|---|
| Main, with HTTP server and `TokenizerManager` | 1 (`--tokenizer-worker-num` for more) | Parse, apply chat template, tokenize, load media, stream results |
| `Scheduler` | One per GPU | Scheduling, cache, *and* the model |
| `DetokenizerManager` | 1 (`--detokenizer-worker-num`) | Incremental detokenization, stop strings |
| Dispatcher | 1 with data parallelism | Distribute requests over DP ranks |

A server with `--tp-size 8` runs ten processes: one main, eight schedulers, one detokenizer.

**The scheduler and the model share a process.** This is the main structural difference from vLLM, where an engine core process sends commands to worker processes (File 03 §2). In SGLang, *every* GPU has a full scheduler with its own radix tree, queues, and memory pool. All ranks receive the same requests and make the same decisions, so nothing has to be sent to them except the requests themselves.

| | SGLang: replicated schedulers | vLLM: central engine core |
|---|---|---|
| Communication per step | New requests only | A plan for every step |
| Distance from decision to GPU | A function call | An inter-process message |
| Requirement | Strict determinism on all ranks | None |
| CPU work | Repeated on each rank | Done once |

The repeated work costs little: a CPU core per GPU is available anyway. The determinism requirement is real, and File 08 §21 shows what happens when it is violated.

---

## 3. Messages

Processes communicate over **ZeroMQ** sockets of the push-pull kind, on Unix domain sockets inside a machine and TCP between machines. Messages are typed structures, defined in `srt/managers/io_struct.py`: tokenized requests, batches of token IDs, batches of strings, and control messages such as "flush the cache", "load this adapter", or "update weights".

The path of one request:

```
TokenizedGenerateReqInput   main → scheduler rank 0
BatchTokenIDOutput          scheduler rank 0 → detokenizer      (every step, all requests)
BatchStrOutput              detokenizer → main
```

**Batching the messages matters.** A step with 1,000 running requests creates 1,000 new tokens. They travel as *one* message with arrays and not as 1,000 messages. `--stream-interval k` sends results only every `k` tokens per request, which reduces the work of the detokenizer and the HTTP layer by the same factor. With `k = 1` (the default) every token is streamed at once. For batch jobs, 8 or more is sensible.

**From rank 0 to the others.** Only rank 0 of a TP group reads the socket. It broadcasts new requests to the other ranks at the start of each loop iteration. With large media inputs, the pixel tensors go through shared memory, so that they are not serialized several times.

**Earlier descriptions of SGLang**, including an older edition of this file, claimed that batches travel from a scheduler process to separate model executor processes through shared memory. This has never been the structure of the runtime. The batch is handed over by a Python call in the same process.

---

## 4. The Front: HTTP, Rust, and gRPC

`sglang serve` (or `python -m sglang.launch_server`) starts the server. It offers its own API at `/generate`, OpenAI's Chat Completions, Completions, Responses, and Embeddings, Anthropic's Messages, and more. The default port is 30000, and the default host is 127.0.0.1, so a server is not reachable from outside until you decide otherwise.

At high request rates the Python front becomes the bottleneck. A chat request costs 1 to 5 ms of CPU time for parsing, templating, tokenizing, and streaming. At 500 requests per second, that exceeds one core. There are three remedies:

- **More tokenizer workers** (`--tokenizer-worker-num 8`): several processes share the port. Each remembers its requests, and results are routed back to the right one.
- **The Rust server** (`SGLANG_RUST_SERVER=1`): the front written in Rust, without the global interpreter lock, embedded in the scheduler process. It exchanges typed messages with the Python scheduler through a ring buffer. It also offers native gRPC (`--grpc-port`).
- **Tokenize elsewhere.** With `--skip-tokenizer-init`, the server accepts token IDs and returns token IDs. RL systems and some gateways use this.

Without any server, `sglang.Engine` provides the same runtime as a Python object for offline use.

---

## 5. The Scheduler Loop

### 5.1 The plain version

`Scheduler.event_loop_normal()`, reduced to its core:

```python
while True:
    recv_reqs = self.recv_requests()              # rank 0 reads, then broadcasts
    self.process_input_requests(recv_reqs)        # new requests → waiting queue
    batch = self.get_next_batch_to_run(...)       # decide
    if batch:
        result = self.run_batch(batch)            # forward + sample
        self.process_batch_result(batch, result)  # append tokens, finish, stream
    else:
        self.on_idle()                            # self-check, reset statistics
    self.last_batch = batch
```

Everything the runtime does is a refinement of these lines. The loop is single-threaded, which removes a large class of bugs. Work that would block it, such as compiling grammars or reading storage, goes to background threads and is polled.

### 5.2 Variants

`dispatch_event_loop` selects the loop at startup: normal, overlap, one for pipeline parallelism, and versions for prefill and decode servers in disaggregation. They share the functions above and differ in their order and in which queues they maintain.

---

## 6. What the CPU Does Between Two Steps

Measured on a server with 500 running requests, in the plain loop:

| Work | Typical time |
|---|---|
| Receive and broadcast requests | 0.1–0.3 ms |
| Update requests with the new tokens, check stop conditions | 0.5–1.5 ms |
| Build the next batch (indices, positions, sampling parameters) | 0.3–1 ms |
| Match and insert in the radix tree (when prefilling) | 0.2–2 ms |
| Launch the forward pass | 0.3 ms with a CUDA graph, 5–20 ms without |
| Send results | 0.1–0.5 ms |

Three of these items grow with the batch: updating requests, building tensors, and sending results. At 2,000 requests, they alone take 5 to 10 ms in Python. Moving loops into vectorized tensor operations, keeping state on the GPU, and porting hot parts to Rust have been continuous work since 2024, and each release notes some of it.

Added up, that is 2 to 5 ms with graphs. If the GPU step takes 10 ms, the GPU is idle for 20 to 30% of the time. The figures depend on CPU and version. The structure does not: *CPU time grows with the number of requests, and GPU time per step barely does* (File 01). The faster the GPU, the worse the ratio. This is why the overlap scheduler was written.

---

## 7. The Overlap Scheduler

### 7.1 The obstacle

To overlap, the CPU must launch step N+1 before step N has finished. But the input of step N+1 is the token that step N samples. Two facts resolve this:

- The *GPU* needs the token value. The *CPU*, for launching, does not.
- The CPU needs to know only that there *will be* a token, and where it will be stored.

### 7.2 The future map

SGLang keeps a buffer on the GPU with one entry per request slot, called the **future map**. The sampler of step N writes its tokens into it. The first operation of step N+1 reads them from there:

```python
# launch step N
logits  = forward(batch_N)
tokens  = sample(logits)
future_map.output_tokens_buf[batch_N.req_pool_indices] = tokens

# launch step N+1, before the CPU has seen `tokens`
input_ids = future_map.output_tokens_buf[batch_N1.req_pool_indices]
logits    = forward(...)
```

Follow two requests in slots 3 and 17 through three steps:

| Launch | GPU reads from the map | GPU writes to the map | What the CPU knows at launch |
|---|---|---|---|
| Prefill of both | nothing; prompts come from the host | slot 3: "The", slot 17: "Yes" | Lengths 10 and 3 |
| Decode 1 | "The", "Yes" | slot 3: " answer", slot 17: "." | One more token each, values unknown |
| Decode 2 | " answer", "." | slot 3: " is", slot 17: *end* | Now it learns "The" and "Yes" |
| Decode 3 | " is", *end* | slot 3: " 42", slot 17: junk | Learns " answer" and "." |
| Decode 4 | " 42" | slot 3: … | Learns " is" and *end*. Slot 17 finishes, its junk token is dropped |

The CPU is always behind by one step, and it does not matter, because nothing it decides in the meantime needs the values.

Both launches only append work to a CUDA stream and return at once. The GPU executes them in order, so the value is there when it is needed. In parallel, the tokens are copied to host memory on a separate **copy stream**. When the copy is complete, an event signals this, and the CPU can process the results of step N while the GPU is already at step N+1.

Sequence lengths and, with speculative decoding, the draft inputs and hidden states are relayed in the same way.

### 7.3 The timeline

```
Plain:     CPU │prep 1│            │proc 1, prep 2│            │proc 2 …
           GPU        │███ step 1 ███│   idle       │███ step 2 ███│

Overlap:   CPU │prep 1│prep 2│proc 1│ prep 3 │proc 2│ prep 4 │proc 3 …
           GPU        │███ step 1 ███│███ step 2 ███│███ step 3 ███│
```

The step time falls from `CPU + GPU` to `max(CPU, GPU)`. With 4 ms of CPU and 10 ms of GPU time, throughput rises by 40%. With 4 ms and 50 ms, it rises by 8%. **The gain is largest for small models, large batches, and fast GPUs.** Some typical cases:

| Case | CPU | GPU | Plain | Overlap | Gain |
|---|---|---|---|---|---|
| 8B on B200, 500 requests | 4 ms | 5 ms | 9 ms | 5 ms | 80% |
| 8B on H100, 200 requests | 2 ms | 9 ms | 11 ms | 9 ms | 22% |
| 70B on 4 H100, 256 requests | 3 ms | 30 ms | 33 ms | 30 ms | 10% |
| Large MoE on 72 GPUs, 4,000 requests | 5 ms per rank | 40 ms | 45 ms | 40 ms | 12% |

If the CPU needs *longer* than the GPU, overlap hides only part of it, and the CPU sets the pace. Then the remedies of §4 and a faster processor help, or fewer requests per scheduler through data parallelism.

### 7.4 The loop

```python
while True:
    self.process_input_requests(self.recv_requests())
    early = self.should_process_last_batch_early(self.last_batch)
    if early:
        self.pop_and_process()                     # results of step N first
    batch = self.get_next_batch_to_run(...)
    if batch:
        result = self.run_batch(batch)             # launches, does not wait
        self.inflight_steps.push(batch.copy(), result)
    if self.last_batch and not early:
        self.pop_and_process()                     # waits for the copy of step N
    self.last_batch = batch
```

Results arrive one step late. This has consequences:

**One wasted token.** The CPU learns that a request ended with an end-of-sequence token only after the next step has been launched. That step computes one token too many for it, which is discarded. The cost is about `1/L` for `L` output tokens: 0.5% for 200 tokens, 10% for 10 tokens. Ending by `max_tokens` is predictable, so no waste occurs there.

**Memory is held one step longer.** A finished request's slots cannot be released while a launched step may still write to them.

**Batches must be copied.** The scheduler changes the running batch while the results of an older version are pending. `batch.copy()` keeps a snapshot of the parts that are needed.

### 7.5 When it steps back

`should_process_last_batch_early` forces the old order when the next step truly depends on the values of the last one:

- a grammar must advance by the actual token before the next mask can be computed (in many cases only the *sampling* is delayed, File 08 §28);
- a custom logits processor needs the output history on the CPU;
- the environment variable `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL` asks for results of a prefill to be processed at once, which sends out the first token a little earlier.

`--disable-overlap-schedule` switches the mechanism off, which is useful when looking for a bug.

vLLM's asynchronous scheduling rests on the same idea (File 04 §13). There the placeholders live in the engine core, and the workers fill in the values.

---

## 8. Requests and Batches

Three classes carry the state.

**`Req`** is one request in the scheduler: input IDs, output IDs, sampling parameters, the matched prefix (`prefix_indices`, `last_node`), its slot in `req_to_token`, its grammar, and its finish reason.

**`ScheduleBatch`** is a set of requests that run together, plus tensors with one row per request: slot numbers, sequence lengths, sampling parameters. It knows how to change itself: `prepare_for_extend`, `prepare_for_decode`, `filter_batch` (drop finished requests), `merge_batch` (add newly prefilled ones), `retract_decode`.

**`ForwardBatch`** is what the model sees: GPU tensors only.

| Field | Shape | Meaning |
|---|---|---|
| `input_ids` | `[T]` | All tokens of the step, concatenated |
| `positions` | `[T]` | Their positions, for RoPE |
| `req_pool_indices` | `[B]` | Row of each request in `req_to_token` |
| `seq_lens` | `[B]` | Total length of each sequence |
| `out_cache_loc` | `[T]` | KV slot into which each token's K and V are written |
| `extend_seq_lens`, `extend_prefix_lens` | `[B]` | For prefill: new and cached lengths |

Here `T` is the number of tokens in the step and `B` the number of requests. In a decode step, `T = B`. There is no padding, because the attention kernels understand sequences of different lengths.

**An example.** Two requests are prefilled. A has 10 tokens, of which 4 are cached. B has 3, none cached.

```
input_ids           = [a4 a5 a6 a7 a8 a9  b0 b1 b2]
positions           = [ 4  5  6  7  8  9   0  1  2]
req_pool_indices    = [17, 3]
seq_lens            = [10, 3]
extend_seq_lens     = [ 6, 3]
extend_prefix_lens  = [ 4, 0]
out_cache_loc       = [804 805 806 960 961 962  120 121 122]
```

The attention kernel reads row 17 of `req_to_token` to find all 10 slots of A, including the four that belong to the cached prefix.

---

## 9. Choosing the Next Batch

`get_next_batch_to_run` implements a simple rule: **prefill first**.

```
1. Merge: requests that finished their prefill in the last step join the running batch.
2. Drop finished requests.
3. Try to build a prefill batch from the waiting queue.
4. If there is one, run it. Otherwise run one decode step for the running batch.
```

A step is therefore *either* prefill *or* decode, unlike in vLLM, which mixes both in each step (File 04 §4).

**Why prefill first?** Waiting requests see their first token as soon as possible, and the decode batch grows quickly, which is good for throughput. **The price:** all running requests pause while a prefill step runs. A burst of prompts produces several prefill steps in a row and a visible gap in every stream.

The following settings limit the gap:

| Setting | Effect |
|---|---|
| `--chunked-prefill-size` | Splits long prompts, so that one prefill step stays short |
| `--max-prefill-tokens` (default 16,384) | Upper limit for one prefill batch |
| `--prefill-max-requests` | Limit by number of requests |
| `--prefill-decode-interval` | At least this many decode steps between two prefills |
| `--enable-mixed-chunk` | Adds the running requests to the prefill batch, as vLLM does |

**A worked comparison.** 100 running requests, a decode step of 15 ms, and a 32,000-token prompt arriving. Prefill runs at 40,000 tokens per second.

| Configuration | Gap seen by running requests | TTFT of the new request |
|---|---|---|
| No chunking | 800 ms once | 0.8 s |
| Chunks of 8,192 | 4 prefill steps in succession: 800 ms in total | 0.8 s |
| Chunks of 8,192, `--prefill-decode-interval 4` | 4 gaps of 205 ms, with 4 tokens between them | 1.0 s |
| Chunks of 2,048, mixed | 16 steps of about 65 ms | 1.1 s |

**A burst.** 20 prompts of 4,000 tokens arrive within 100 ms. With the default limit of 16,384 tokens per prefill batch, they are processed in five batches of 400 ms. For two seconds, no running request receives a token. The *average* inter-token latency over a minute hardly changes, and only the P99 and the users notice. This is the pattern behind most reports of "SGLang stutters under load", and one line of configuration removes it.

In the table, the second row is instructive. *Chunking alone does not help running requests if the next chunk always comes first.* It limits memory use per step. To protect the streams, chunks must alternate with decoding, or be mixed with it. If inter-token latency has a strict target, use the interval, mixing, or disaggregation (§25).

---

## 10. Admission: How Many Requests Fit?

### 10.1 The question

A request needs memory for its prompt now and for its output later. The output length is unknown. Reserve the maximum (`max_new_tokens`), and most memory stays unused, since typical answers are much shorter. Reserve nothing, and memory runs out during decoding.

### 10.2 SGLang's estimate

The `PrefillAdder` walks through the waiting queue and admits requests while a **memory budget** lasts:

```
budget = free slots + evictable cached tokens
       − Σ over running requests of  ratio · remaining_max_new_tokens
```

A *new* request is charged its uncached prompt and its full remaining maximum, clipped at 4,096. A *running* request is charged only a fraction, `new_token_ratio`. This number is the interesting part:

- It starts at `0.7 · conservativeness`.
- It falls linearly over 600 decode steps to 14% of its starting value, that is, to about 0.1.
- After a retraction (§11), it is raised to the value that current experience suggests.
- When the server becomes idle, it returns to the start.

So the scheduler begins cautiously and becomes bolder as long as nothing goes wrong. It is a control loop with one variable. `--schedule-conservativeness` shifts its range: 0.3 for traffic with `max_tokens` far above real output lengths, 1.3 if retractions are frequent.

### 10.3 An example

A pool of 200,000 slots. 100 requests are running with 1,000 tokens each and 2,000 of their maximum left. The ratio has fallen to 0.2. Nothing is evictable.

```
free slots                     200,000 − 100,000      = 100,000
reserved for running requests  100 · 2,000 · 0.2      =  40,000
budget                                                =  60,000
cost of a new request          1,500 prompt + 2,048 max = 3,548
admitted                       60,000 / 3,548         =  16 requests
```

With a fixed ratio of 1.0, the reservation would be 200,000, and *no* request would be admitted, although half of the memory is free.

**The ratio over time.** Suppose requests allow 4,096 output tokens and really produce 400 on average. A perfect ratio would be about 0.1. The scheduler starts at 0.7 and admits too few requests: at first the pool is only a third full. After 600 decode steps, about 15 seconds, the ratio is 0.1, and the pool fills up. This is why the first half minute of a benchmark looks poor, and why short benchmarks underestimate SGLang. With honest `max_tokens` values from the clients, the effect disappears.

The opposite case is dangerous. Requests allow 1,000 tokens and nearly all of them use 950. A ratio of 0.1 admits far too many, all of them grow, and the pool overflows after a while. Retractions follow, and the ratio is corrected upwards. The controller oscillates if traffic alternates between the two types. A fixed, higher conservativeness is better in that case.

### 10.4 Other limits

A batch also ends when `--max-prefill-tokens`, the chunk size, `--max-running-requests`, or a component pool such as recurrent states is exhausted. The last request that does not fit completely is **chunked**: its first part is computed now. Only one request per scheduler can be in this state.

`--max-queued-requests` limits the waiting queue. Requests beyond it are refused immediately, which is better for clients than a timeout (File 04 §16).

---

## 11. Retraction

When the running batch cannot get a slot for every next token, even after evicting cached prefixes, some requests must give way. SGLang calls this **retraction**.

1. Order the running requests by the number of tokens they have generated. Those with the *fewest* outputs are taken first, and among equals the one with the longest prompt.
2. Remove one, put its tokens into the radix tree, and return it to the waiting queue.
3. Repeat until the rest can continue for a number of steps.
4. Raise `new_token_ratio`, so that admission becomes more careful.

The choice protects progress: a request that has produced 3,000 tokens is worth more than one that has produced 5. vLLM takes the most recently *admitted* request instead (File 04 §14), which leads to a similar choice in most cases.

Since the retracted tokens go into the tree, the request may find most of its KV again when it returns, provided memory pressure did not evict it. If a single request does not fit even alone, it is aborted with an error, and the server continues.

The log shows it: `KV cache pool is full. Retract requests. #retracted_reqs: 1, #new_token_ratio: 0.12 -> 0.31`. A few per hour do no harm. A steady stream means that work is being done twice.

**The cost of one retraction.** A request with 8,000 prompt tokens and 500 outputs is retracted. If its KV survives in the tree, it only waits. If it is evicted, 8,500 tokens must be prefilled again: 0.2 s of the entire machine at 40,000 tokens per second, during which 250 other requests could have received about 10 tokens each. Its own user sees a pause of a few seconds in the middle of a sentence. One such event per second would consume a fifth of the server.

---

## 12. A Request's Timeline

A prompt of 3,000 tokens, of which 2,048 are cached, 300 output tokens, on a server with 200 running requests:

| Time | Event |
|---|---|
| 0.0 ms | HTTP request arrives |
| 1.5 ms | Template applied, tokenized, sent to rank 0 |
| 4 ms | The scheduler receives it at its next iteration and broadcasts it |
| 4.2 ms | Prefix match: 2,048 tokens. Node locked |
| 4.5 ms | Admitted: 952 tokens to compute. Slots allocated, batch launched |
| 14 ms | The GPU finishes the current decode step and begins the prefill |
| 40 ms | Prefill finished, first token sampled |
| 42 ms | Token on the CPU, prompt inserted in the tree, token sent to the detokenizer |
| 43 ms | First chunk sent to the client |
| 43 ms – 5 s | One token per decode step, about every 16 ms |
| 5 s | End-of-sequence token seen, one step late. Output inserted, node unlocked |

Queueing is absent here because the server has free memory. In overloaded servers it dominates everything else, and no optimization in this file changes that.

---

## 13. The Model Runner

`TpWorker` is a thin layer around **`ModelRunner`** (`srt/model_executor/model_runner.py`), which owns everything on one GPU. Its initialization order explains most startup messages:

```
1. distributed setup          process groups for TP, DP, EP, PP
2. model configuration        architecture, quantization, attention backend
3. load weights               §21
4. size the memory            §14
5. create pools               KV, states, req_to_token
6. attention backend          kernels, workspaces
7. warm up and capture        CUDA graphs, §17–18
```

For each batch, `forward()` chooses one of the **runners**: the decode graph runner, the prefill graph runner, or the eager runner for shapes that were not captured. All of them end in the model's `forward(input_ids, positions, forward_batch)`.

A model in SGLang is an ordinary PyTorch module built from the runtime's layers: `VocabParallelEmbedding`, `QKVParallelLinear`, `RowParallelLinear`, `RadixAttention`, `ParallelLMHead`. The class `RadixAttention` contains no radix tree. It is only the interface through which layers call the attention backend. Over 100 model families are implemented in `srt/models/`, and others run through a wrapper around Hugging Face Transformers.

**Adding a model.** For an architecture that resembles existing ones, the work is limited:

1. Copy the closest relative in `srt/models/`, for example `llama.py`.
2. Replace layers where the new model differs. Use the runtime's parallel layers and not `nn.Linear`, or TP and quantization will not work.
3. Give each attention layer its `layer_id`. The KV pool is indexed by it, and duplicate IDs make two layers overwrite each other.
4. Write `load_weights`: a mapping from checkpoint names to parameters, including fused ones (`q_proj`, `k_proj`, `v_proj` into one `qkv_proj`).
5. Export the class in `EntryClass`. The registry matches it with `architectures` in `config.json`.
6. Compare logits with the Hugging Face implementation, with one GPU and then with two, for prompts longer than one chunk. Differences that appear only from the second chunk on point to positions, and differences only with TP point to a wrong split.

Models outside the repository can be registered through the variable `SGLANG_EXTERNAL_MODEL_PACKAGE`.

**Two models in one process.** With speculative decoding, target and draft share the process but may need different kernels, quantization, or expert layouts. Since 2026, such choices are resolved once per model *role* and looked up through a scoped context, and no longer through global flags.

---

## 14. Memory Accounting

### 14.1 The parts

```
GPU memory = weights + KV pool + (state pool) + CUDA graphs + activations + reserve
             └──────── mem_fraction_static ──────┘
```

`--mem-fraction-static` covers **weights and pools together**. The rest is for graphs, temporary tensors, communication buffers, and sampling. This differs from vLLM's `--gpu-memory-utilization`, which describes the total use of the process.

If the option is not set, SGLang derives a value from the GPU size, the chunk size, the number of graph shapes, and the parallel layout.

### 14.2 An example

A 70B model in FP8 on 4 H100 (80 GB each, 79 GB usable):

```
weights per GPU             70 GB / 4                       = 17.5 GB
fraction 0.88               0.88 · 79                       = 69.5 GB
KV pool per GPU             69.5 − 17.5                     = 52.0 GB
KV per token and GPU        80 layers · 2 · 2 heads · 128 · 1 byte (FP8) = 41 KB
slots                       52.0 GB / 41 KB                 ≈ 1.27 million tokens
left for everything else    79 − 69.5                       =  9.5 GB
```

The startup log ends with a line that includes `max_total_num_tokens`, `chunked_prefill_size`, `max_running_requests`, `context_len`, and `available_gpu_mem`. The last value tells you whether to change the fraction: with more than 8 GB free, raise it, and with less than 5 GB, expect trouble under load.

### 14.3 When memory runs out

- *At startup:* lower the fraction or the largest graph batch size.
- *During prefill of long prompts:* lower `--chunked-prefill-size`, since activations grow with the number of tokens per step.
- *During decoding:* lower `--max-running-requests` or the largest graph batch.
- *Retraction, no crash:* this concerns the pool, not the GPU (§11).

Unlike a full KV pool, a real out-of-memory error from CUDA ends the process. Keep a reserve.

---

## 15. Attention Backends

### 15.1 The interface

The model calls the attention backend with Q, K, V, and the `ForwardBatch`. The backend does three things:

1. write the new K and V into the slots `out_cache_loc`;
2. arrange how the kernel finds all K and V of each sequence: as a page table, as index pointers, or by copying into a contiguous buffer;
3. call the kernel, one for prefill (`forward_extend`) and one for decode (`forward_decode`).

### 15.2 The choices

**Standard attention (MHA, GQA)**

| Backend | Notes |
|---|---|
| `trtllm_mha` | Default on Blackwell. NVIDIA's precompiled kernels, distributed with FlashInfer. Pages of 16 to 128 |
| `fa3` | Default on Hopper in most cases. FlashAttention-3 |
| `flashinfer` | Broad support, default on older GPUs |
| `fa4` | FlashAttention-4, written in CuTe DSL, compiled at run time |
| `triton` | Portable: AMD, Intel, and NVIDIA. The reference for new features |
| `torch_native`, `flex_attention` | PyTorch, for debugging |
| `aiter`, `wave` | AMD |
| `ascend`, `intel_amx`, `intel_xpu` | Other hardware |

**MLA**

| Backend | Pages | Notes |
|---|---|---|
| `flashinfer` | 1 | Hopper and Blackwell |
| `flashmla` | 64 | DeepSeek's kernel |
| `trtllm_mla` | 32, 64 | Blackwell |
| `cutedsl_mla` | 32, 64 | Blackwell |
| `triton`, `fa3`, `fa4` | 1 | |

`--attention-backend` sets one for everything, and `--prefill-attention-backend` and `--decode-attention-backend` allow different ones. Mixed choices can pay off, since a kernel that is good at long prompts need not be the best for one token per sequence.

If you specify nothing, SGLang selects by hardware and model and resolves conflicts, for example with FP8 KV, speculative trees, or determinism. **Start with the default, and measure before you change it.** The kernels themselves are the subject of File 10.

### 15.3 What a page table costs and saves

A detail explains why page size and backend are linked (File 08 §9). A kernel that works on arbitrary slots reads an index for each token: for 200 requests with 10,000 tokens each, that is 2 million indices or 8 MB per layer. This is little compared with the 4 GB of KV that the layer reads. The larger cost is the irregular access: K vectors of neighbouring tokens may lie anywhere, so hardware prefetching and wide loads are of no use. With pages of 64 tokens, the kernel reads one index per page and then 64 consecutive vectors at full speed. The precompiled Blackwell kernels rely on this and refuse other layouts.

When the pool's page size differs from what the kernel wants, some backends copy the KV of a batch into a contiguous buffer first. This works for short contexts and is ruinous for long ones, since it doubles the memory traffic of the largest item in §31.

---

## 16. Other Kernels

The attention kernel gets the attention, but a step contains more:

- **Linear layers:** PyTorch, Marlin, or CUTLASS kernels depending on quantization.
- **MoE:** fused kernels that route, sort, and compute all experts in one operation, and that quantize activations on the way. On recent hardware, dispatch, computation, and combination across GPUs are merged into *MegaMoE*-type kernels (File 10).
- **Recurrent layers:** Gated DeltaNet, Mamba, KDA.
- **Normalization and RoPE:** small, but executed hundreds of times per step.
- **Sampling.**

Since version 1.0, these live in a separate package, `sglang/kernels/`, with groups of ahead-of-time and just-in-time compiled kernels, a registry, and a selector. The just-in-time path compiles small CUDA C++ kernels at first use and caches them, which spares the project a binary for every combination of CUDA and PyTorch.

A practical effect: the first start after an update can take minutes longer. Keep the compile cache on persistent storage.

---

## 17. CUDA Graphs for Decoding

### 17.1 The problem

A decode step of an 80-layer model launches 1,000 or more kernels. Each launch costs the CPU 5 to 10 microseconds in PyTorch, including Python, dispatch, and argument handling. That is 5 to 15 ms per step, during which a fast GPU waits for work.

### 17.2 Record and replay

A **CUDA graph** records the sequence of kernels with all their arguments, and replays it with one call:

```python
# at startup, once per batch size
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, pool=shared_pool):
    output = model.forward(buf.input_ids[:bs], buf.positions[:bs], …)

# at every step
buf.input_ids[:bs].copy_(input_ids)        # same addresses, new contents
…
graph.replay()                              # about 0.1–0.3 ms
```

A graph stores *addresses* and *sizes*, not values. It follows that:

- **Inputs must be copied into fixed buffers.** With the overlap scheduler, this copy comes from the future map and also runs on the GPU.
- **Shapes are fixed.** A separate graph is needed for each batch size.
- **Control flow is frozen.** `if` statements in Python run once, during recording.
- **Memory must stay where it is.** Freeing or moving a tensor that a graph uses leads to silent corruption. Features such as sleep mode (§27) have to preserve the virtual addresses.

### 17.3 Which batch sizes?

Recording all sizes from 1 to 512 would take too long and too much memory. SGLang records

```
1, 2, 4, 8, 12,  16, 24, 32, … 256  (steps of 8),  272, 288, … 496  (steps of 16),  512, 544, …  (steps of 32)
```

up to `--cuda-graph-max-bs-decode`. A batch of 137 requests is padded to 144. The padding rows point to a dummy slot, and their results are ignored. The waste is at most a few percent, except for very small batches. Speculative decoding uses a denser list, because each row carries several tokens.

Graphs are recorded from the largest to the smallest. All share one memory pool, so the largest determines the size of the temporary memory, and the smaller ones reuse it. In total this takes 1 to 3 GB, plus some tens of megabytes of driver memory per graph.

*How many graphs?* Up to a batch of 256, the list has 36 entries, up to 512 it has 52, and up to 1,024 it has 68. At half a second to one second each, recording takes 20 to 60 seconds. If a server never runs more than 200 requests, a limit of 200 saves startup time and memory. If it regularly runs 600 with a limit of 256, every step above the limit runs without a graph, and that costs far more. *Set the limit equal to the largest batch you intend to run, and keep `--max-running-requests` in line with it.*

### 17.4 Is a graph running?

The log line for decoding contains `cuda graph: True`. If it says `False` in normal operation, the batch exceeds the largest recorded size, or a feature prevents graphs. Expect 30 to 100% longer steps for small models in this case.

---

## 18. CUDA Graphs for Prefill

Prefill varies in two dimensions, batch size and token count, and some of its operations depend on the data. A single full graph does not work well. For large prefills this hardly matters, since the GPU is busy for tens of milliseconds and the launch cost disappears. With cached prefixes, however, prefills are often *short*: 200 new tokens after 20,000 cached ones. Then launching costs more than computing.

SGLang uses **breakable CUDA graphs** here. The recording is cut into segments at functions that cannot be recorded, usually the attention call with its variable metadata:

```
segment 1 │ attention, layer 0 (eager) │ segment 2 │ attention, layer 1 (eager) │ …
```

Each segment replays as a graph, and the marked functions run normally in between. The shapes of the segments depend only on the number of tokens, which is padded to one of a list of sizes. Breakable graphs are the default for prefill on CUDA.

`--cuda-graph-backend-decode` and `--cuda-graph-backend-prefill` accept `full`, `breakable`, or `disabled`. With `--debug-cuda-graph`, everything runs through the capture code but eagerly. This tells you whether a bug is in the graph or in the model.

**Restoring graphs.** Recording takes from 20 seconds to a few minutes. With `--cuda-graph-persistence save`, the graphs and their memory layout are written to disk, and later starts load them. The technique (Foundry) hooks the driver so that all allocations receive the same addresses again. It is young. Test it before relying on it for autoscaling.

---

## 19. Sampling

The final hidden states of the last positions go through the LM head and produce logits of shape `[B, vocab]`. For each request, the sampler applies in order: logit bias and penalties, grammar masks, temperature, and the top-k, top-p, and min-p filters, and then draws. All parameters are tensors with one value per request, so a batch may mix greedy requests with creative ones.

If *all* requests are greedy, the sampler takes the argmax and skips the rest. A single request with `top_p = 0.9` forces the sorting path for the whole batch, which costs about a millisecond for large batches and vocabularies.

**All ranks must agree.** Under TP, every rank computes the same logits, up to rounding in rare cases. If rank 0 samples "yes" and rank 1 "no", the sequences diverge, and all following output is garbage. Ranks therefore use the same random seeds. When grammars are involved, or on request (`SGLANG_SYNC_TOKEN_IDS_ACROSS_TP`), the sampled tokens are also broadcast.

Penalties need the output history. It is kept as a GPU tensor of counts and updated by each step, so that overlapping remains possible.

---

## 20. Streaming Back

After a step, the scheduler sends the new token IDs of all requests in one message to the detokenizer. Two difficulties arise there:

**Characters across tokens.** A Chinese character or an emoji may consist of several tokens. Decoding a single token yields an invalid fragment. The detokenizer keeps two offsets per request, decodes a small window before and after the new token, and outputs the difference, but only if it does not end in an incomplete character.

**Stop strings.** `"\nObservation:"` may be spread over several tokens. Text that could be the beginning of a stop string is held back until this is decided. The *scheduler* also checks stop strings on the last few tokens, since it is the one that must end the request.

At 1,000 streams with 60 tokens per second each, the detokenizer handles 60,000 tokens per second, close to the limit of one Python process. `--detokenizer-worker-num`, a larger `--stream-interval`, and the Rust server are the remedies. The symptom is typical: GPU metrics are fine, but clients see tokens in clumps.

---

## 21. Loading Weights

A 700 GB checkpoint read from network storage at 2 GB/s takes six minutes, and a server that takes six minutes to start cannot follow the load. `--load-format` offers alternatives:

| Method | Idea | Typical use |
|---|---|---|
| `auto` | Read safetensors, each rank its own part | Default. Set multiple threads for fast disks |
| Object storage (`s3://`, `gs://`) | Stream directly, without a local copy | Cloud deployments |
| `remote_instance` (**R-Fork**) | Copy weights from the GPUs of a *running* server over NCCL or RDMA | Scaling out |
| Weight cache daemon | A separate process keeps the weights in GPU memory while the server restarts | Upgrades and crashes |
| Checkpoint engine | Several processes and nodes load in parallel and broadcast | Large multi-node servers, RL |
| `dummy` | Random weights | Performance tests without a download |

R-Fork is the most interesting for elastic services. A 100 GB share per GPU moves over a 400 Gb/s link in about two seconds. Afterwards, the other parts of startup dominate: process start and imports (10 to 30 s), kernel compilation, and graph capture (§18). The log and the metric `sglang:startup_time_seconds` show how the time is distributed. Measure before optimizing, because on many systems the weights are not the largest part.

---

## 22. Tensor Parallelism in the Runtime

Each GPU runs a scheduler process, and layers are split as in File 05 §3. Per step, the communication is:

- broadcast of new requests, on the CPU, only if there are any;
- one all-reduce after attention and one after the MLP in each layer;
- an all-gather of logits for sampling.

Small all-reduces dominate decoding. With 1,000 requests and a hidden size of 8,192 in BF16, each carries 16 MB. At 100 requests it is 1.6 MB, and the fixed latency of 10 to 20 microseconds is what counts, twice per layer and 160 times per step for 80 layers: 2 to 3 ms.

NCCL calls are part of the CUDA graph, so all ranks must record and replay the same graphs in the same order. If one rank fell back to eager mode, the others would wait forever. This is another reason why decisions have to be deterministic.

---

## 23. Data Parallelism: Two Kinds

### 23.1 Replicas

`--dp-size 4` starts four complete copies of the model behind one address. A dispatcher distributes requests by `round_robin`, `total_requests`, or `total_tokens` (`--load-balance-method`). It does not look at prefixes. For real deployments, start separate servers and put `sgl-router` in front, which provides cache-aware routing, health checks, retries, and independent restarts (File 08 §22).

### 23.2 DP attention

MLA models have a problem with TP. Their latent KV cache cannot be split by heads, so each of 8 ranks holds the *same* cache. **DP attention** (`--attn-dp-size 8`, formerly `--enable-dp-attention`) gives each rank its own requests for the attention part, while the experts of the MoE layers remain distributed over all GPUs:

```
rank 0:  requests A  → attention (local) ─┐                    ┌→ back to rank 0
rank 1:  requests B  → attention (local) ─┼→ experts, all ranks ┼→ back to rank 1
  …                                       │   (all-to-all)      │
rank 7:  requests H  → attention (local) ─┘                    └→ back to rank 7
```

The cache holds eight times as many distinct tokens, and attention needs no all-reduce.

### 23.3 The price: lockstep

Since the expert layers communicate across all ranks, *every rank must take part in every step*. This has three consequences:

- A rank without requests runs an **idle batch** with dummy data.
- Ranks must agree before each step on what they do. A small all-gather exchanges token counts and forward modes (`prepare_mlp_sync_batch`).
- **If one rank prefills, all wait.** 7 ranks that would decode in 20 ms are held for a prefill of 200 ms. With 8 ranks, it is likely that at any moment one of them has a prompt to process.

How likely is that? Suppose each rank spends 10% of its time on prefill. The probability that *no* rank is prefilling is `0.9^8 = 43%`. In 57% of all steps, at least one rank holds the others up. With 72 ranks, it is `0.9^72 = 0.05%`: the decode ranks are practically *always* waiting for someone. A server designed for 20 ms per token then delivers a token every 100 ms or more.

Remedies are to let ranks prefill *together*: the **prefill delayer** (`--enable-prefill-delayer`) holds back prefills for up to 30 passes until several ranks have some. A decode batch can also be converted into a prefill-type batch, so that all ranks run the same graph. The thorough solution is disaggregation, where decode servers never see a prefill. This is the main reason why all large MoE deployments disaggregate.

---

## 24. Pipeline Parallelism

With `--pp-size`, each stage holds a part of the layers, and each has its own scheduler. The event loop for PP manages several **micro-batches**: while stage 1 computes batch A, stage 0 already computes batch B. Communication between stages is asynchronous. A stage posts its send, continues with other CPU work, and waits only when it must.

The main application today is *long prompts*. The chunks of one prompt travel through the pipeline one behind the other. With 4 stages and 32 chunks, `32 + 3 = 35` chunk times are needed instead of `32 · 4 = 128` on one stage's hardware. That is an efficiency of 91%, with only one transfer of hidden states per boundary and chunk, which also works between nodes with moderate links.

One complication: later chunks take longer than earlier ones, since they attend to a longer prefix. Stages then wait for each other. **Dynamic chunking** (`--enable-dynamic-chunking`) fits a quadratic model of the run time and makes later chunks smaller, so that all take about the same time. `--pp-async-batch-depth` adds batches in flight to hide the CPU work.

To see the size of the effect, suppose a chunk of 8,192 tokens takes 200 ms at the start of a prompt and 1.5 ms more for every 1,000 tokens of prefix. At a prefix of 200,000 tokens, the same chunk takes 500 ms. Stage 0 then works on a slow chunk while stage 3 has long finished a fast one and waits. Reducing the late chunks to about 3,300 tokens brings all of them back to 200 ms, and the stages stay in step.

---

## 25. Disaggregation

`--disaggregation-mode prefill` and `decode` start specialized servers. Their scheduler loops work with additional queues:

```
Prefill server:   bootstrap queue → waiting queue → (run) → inflight queue → done
                  exchange addresses                          KV transfer running

Decode server:    prealloc queue → transfer queue → waiting queue → running batch
                  reserve slots     wait for the KV
```

1. The router sends the request to a prefill and a decode server, with a shared *room number*.
2. The two find each other through a bootstrap server and exchange the memory addresses of the decode server's KV slots.
3. The prefill server computes, chunk by chunk, and writes the KV directly into the remote GPU's memory by RDMA.
4. When the last chunk and the first token have arrived, the decode server puts the request into its running batch.

**What the reservation costs.** A prompt of 64,000 tokens waits 1 s in the prefill queue, is computed in 2 s, and then decodes for 10 s. With `early`, its slots on the decode server are occupied for 13 s, of which 3 s, or 23%, are unused or only partly filled. For prompts of 200,000 tokens with short answers, more than half can be wasted. With `prefill_complete`, the waste disappears, and the transfer takes place afterwards: at 70 KB per token and 40 GB/s, 64,000 tokens need 110 ms. That is the added time to first token.

**When does the decode server reserve memory?** By default at the beginning (`early`), so that transfer and computation overlap. For long prompts, the slots then stay empty for seconds. `--disaggregation-decode-allocation-policy prefill_start` or `prefill_complete` reserve later. This makes better use of decode memory at the cost of a little time to first token.

The transfer engines are Mooncake (default), NIXL, MORI on AMD, and Ascend. File 15 discusses the systems question: when disaggregation pays, and how many servers of each kind to use.

---

## 26. Mixture-of-Experts Execution

Two flags control how MoE layers run.

**Communication** (`--moe-a2a-backend`): `none` uses all-reduce or all-gather and suits a single node. `deepep`, `mooncake`, `nixl`, `flashinfer_nvlink_one_sided`, and `mori` move each token only to the GPUs that need it. Several of them have a *normal* mode for throughput and a *low-latency* mode with fixed shapes that works with CUDA graphs. With EP across servers, use the first for prefill and the second for decoding.

**Computation** (`--moe-runner-backend`): `auto` selects between Triton, CUTLASS, DeepGEMM, TRTLLM-gen, and others by hardware and quantization.

**Two-batch overlap** (`--enable-two-batch-overlap`). While tokens travel between GPUs, the GPU has nothing to do. TBO splits the batch into halves and interleaves them: one half computes while the other communicates.

```
Without:  │ compute AB │ send AB │ compute AB │ send AB │
With:     A: │ compute │ send    │ compute │ send    │
          B:           │ compute │ send    │ compute │ send │
```

If computing and sending take 10 ms each per layer group, the sequence for `n` groups shrinks from `20n` to about `10n + 5` milliseconds when each half needs 5 ms for either. In practice, halves are less efficient than the whole, and gains of 20 to 35% in prefill throughput are realistic. For prefill it nearly hides the communication, and it also halves the temporary memory. For decoding it helps only with large batches. *Single*-batch overlap instead runs shared experts or other independent work during the communication. vLLM's counterpart is DBO (File 05 §13).

**Expert load balancing** (EPLB). Some experts are far more popular than others. SGLang records how often each is used, places additional copies of popular experts, and can recompute the placement during operation.

**Elastic EP.** With 72 or more GPUs in one server, failures are routine. Elastic backends allow the remaining ranks to continue after the loss of one, with its experts served by copies elsewhere.

**Paged Experts.** For the opposite situation, a large model on few GPUs, only `K` of the `E` experts per layer stay in GPU memory. The rest are copied from host memory when a step needs them. Unlike older offloading schemes, all computation stays on the GPU, and results do not change. It is a tool for limited hardware and not for high throughput.

---

## 27. Reinforcement Learning and Weight Updates

During RL training, the engine generates samples, the trainer updates the weights, and the engine must load the new version, perhaps every minute. SGLang is widely used for this (verl, slime, Miles, AReaL), and the runtime has special functions for it.

**Sleep and wake.** If trainer and engine share GPUs, the engine must give memory back. `/release_memory_occupation` frees the KV cache, the weights, or both, and `/resume_memory_occupation` takes the memory again. With `--enable-memory-saver`, physical memory is released while *virtual addresses* stay reserved, so CUDA graphs remain valid.

**Updating weights.** From disk (simple and robust), from GPU tensors in the same machine through shared handles (fastest when co-located), or through a distributed process group or RDMA from the trainer. For a 70B model in BF16 on 8 GPUs, a disk path takes tens of seconds and the direct paths one to a few seconds.

**After an update:** the KV cache is flushed, because old KV does not fit new weights (File 08 §38). Running requests can be aborted, paused and continued, or finished first. The response reports a *weight version*, so that the trainer knows which policy produced a sample.

**Pausing.** In synchronous RL, all samples must finish before the update, and the longest answers hold up everyone. With a pause endpoint, the engine stops in the middle of generation, takes the new weights, and continues. Each token then belongs to a known weight version, and the trainer corrects for the mixture. This *asynchronous* style raises the utilization of the GPUs considerably, at the price of a more complicated algorithm.

**A co-located cycle by numbers.** Eight GPUs with 80 GB each, a 32B model. During generation, weights (8 GB per GPU in BF16) and KV (60 GB) are resident. `/release_memory_occupation` returns 68 GB to the trainer in less than a second. After the training step, the new weights are copied from the trainer's tensors on the same GPUs in about a second, and `/resume_memory_occupation` maps the KV pool again. Without the memory saver, the CUDA graphs would have to be recorded anew in every cycle, which takes longer than all other steps together.

**Determinism.** RL compares log-probabilities computed by the engine with those of the trainer. Differences act as noise or even as a systematic error. `--enable-deterministic-inference` uses *batch-invariant* kernels, whose results do not depend on what else is in the batch. This costs throughput. `--rl-on-policy-target` goes further and matches the numerics of a particular trainer.

---

## 28. Speculative Decoding in the Runtime

File 12 covers the methods. Here is how they fit into the loop.

The drafting and verification of one round form **one step** for the scheduler. The worker for speculative decoding wraps the target's `TpWorker` and, for each step:

1. runs the draft model `k` times (or once, for block drafters);
2. runs the target model on the `k + 1` tokens of each request;
3. compares, accepts a prefix, and samples one more token;
4. returns between 1 and `k + 1` tokens per request.

All three parts have their own CUDA graphs.

**With overlap.** The *number* of accepted tokens is now unknown when the next step is launched. The scheduler does not know sequence lengths. "Spec V2" solves this by relaying lengths through the future map like tokens: the GPU computes the new lengths, and the next step reads them there. On the CPU, slots are reserved for the *maximum* of `k + 1` tokens and corrected later.

An example with `k = 4`. A request has 1,000 verified tokens. Round N drafts four and accepts two, plus one new token: the true length becomes 1,003. When round N+1 is launched, the CPU knows only that the length is between 1,001 and 1,005. It reserves slots up to position 1,010. The GPU knows 1,003 and writes the KV of round N+1 to positions 1,003 to 1,007, over the entries of the two rejected drafts. The results arrive, and the CPU releases what was reserved in excess. Without the relay, each round would have to wait for the CPU, and the overlap scheduler would have to be switched off for speculative decoding, as it was in early versions.

**Adaptive steps.** For EAGLE with a single candidate per step, the engine can change `k` during operation according to the observed acceptance length. At high load, shorter drafts win, because every rejected token costs capacity that other requests need.

---

## 29. Long Contexts

The runtime has several mechanisms for prompts of hundreds of thousands of tokens:

- **Decode context parallelism** (`--dcp-size`) distributes the KV of one sequence over several GPUs by position. Each computes attention over its part, and the results are combined (File 05 §6).
- **Prefill context parallelism** splits the prompt over GPUs during prefill.
- **HiSparse** keeps the full KV on the host and a working set on the GPU, for models with sparse attention that read only a few thousand positions per step (File 13).
- **Quantized KV cache:** FP8 in general, FP4 on some backends.

They have in common that the scheduler must *know* about them, since they change what a slot means and how many tokens fit. This is why such features take months to be combined with all others, and why the documentation contains compatibility tables.

---

## 30. Beyond Text

**Vision-language models.** The main process loads and resizes images, and the scheduler process runs the vision encoder, whose output replaces the embeddings of placeholder tokens. Encoder outputs are cached by content hash. With *encoder disaggregation*, separate servers do the encoding (File 14).

**Embedding and reward models** run through the same scheduler with only a prefill step (`--is-embedding`).

**Diffusion models** for images and video have their own engine in `sglang/multimodal_gen/`, with a different structure: a fixed number of denoising steps over a fixed-size latent, no KV growth, and other parallelization methods.

**Diffusion language models** produce a block of tokens over several refinement steps. The scheduler treats blocks as units, which explains the `dllm` branches in the code.

---

## 31. A Step-Time Budget

It is worth computing where the time goes for one configuration. Take a 70B model in FP8 on 4 H100, 256 running requests, 4,000 tokens each, with FP8 KV.

```
Weights read per GPU        17.5 GB / 3.35 TB/s                      = 5.2 ms
KV read per GPU             256 · 4,000 · 41 KB = 42 GB / 3.35 TB/s  = 12.5 ms
Matrix computation          256 tokens · 2 · 70e9 ops / 4 GPUs / 1,979 TFLOPS
                            = 4.5 ms  (runs in parallel with reading the weights)
All-reduce                  160 · ~25 µs                             = 4 ms
Sampling, embedding, norm                                            ≈ 1 ms
Ideal sum                                                            ≈ 23 ms
At a realistic 75% of peak                                           ≈ 30 ms
```

- *Throughput:* `256 / 30 ms = 8,500` tokens per second for the machine, and 33 per second per user.
- *CPU:* 256 requests need about 2 to 3 ms, well below 30. The overlap scheduler hides it completely. Without overlap, the step would take 33 ms.
- *Launch:* without CUDA graphs, 80 layers with about 15 kernels each cost another 6 to 10 ms, partly hidden behind the GPU.

What would help? KV reading is the largest item, so shorter contexts, FP4 KV, or a model with fewer KV heads. More GPUs reduce the first three items and not the all-reduce. A faster CPU changes nothing. The same exercise for an 8B model on one B200 gives a GPU step of 4 ms, and there the CPU is what matters. **Do this calculation before you tune.** It tells you which half of this file is relevant for you.

---

## 32. Reading the Log

Two lines carry most of the information:

```
Prefill batch. #new-seq: 5, #new-token: 8192, #cached-token: 20480, token usage: 0.61, #running-req: 212, #queue-req: 3
Decode batch. #running-req: 217, #token: 742310, token usage: 0.63, cuda graph: True, gen throughput (token/s): 7241.5, #queue-req: 0
```

| Observation | Meaning | Reaction |
|---|---|---|
| `token usage` > 0.95 and a queue | Memory limits the server | FP8 KV, higher static fraction, more GPUs |
| `token usage` < 0.8 *and* a queue | Admission is too careful, or another limit applies | Lower conservativeness; check `max_running_requests` and the state pool |
| Queue always 0 in a benchmark | The client is too slow | Raise concurrency |
| `cuda graph: False` | Batch outside the recorded sizes | Raise `--cuda-graph-max-bs-decode` |
| Many prefill lines between decode lines | Prefill pushes decoding aside | §9 |
| `#cached-token: 0` with chat traffic | Cache not effective | File 08 §37 |
| `Retract requests` | Admission too bold | Higher conservativeness |
| Throughput falls while `#running-req` is constant | Contexts are growing | Expected: more KV per step |

**An example of reading.** A user reports low throughput. The log says:

```
Decode batch. #running-req: 64, #token: 210400, token usage: 0.31, cuda graph: True, gen throughput (token/s): 2310.2, #queue-req: 187
```

The queue is long, so there is demand. Token usage is low, so memory is not the limit. Exactly 64 requests are running, a suspiciously round number. The cause is `--max-running-requests 64`, copied from an old guide. After removing it, 210 requests run at a token usage of 0.94, and throughput rises to 6,100 tokens per second, while the time per token grows from 28 to 34 ms. The numbers are illustrative, but the pattern is one of the most common in practice. *A queue together with low token usage always means that some limit other than memory is in force.* Candidates are the running limit, the state pool of hybrid models, the ratio of §10, and grammar compilation.

With `--enable-metrics`, the same values appear as Prometheus metrics (`sglang:token_usage`, `sglang:gen_throughput`, `sglang:num_queue_reqs`, latency histograms). `--log-requests` with a level writes per-request data. Tracing with OpenTelemetry shows the stages of single requests across servers, which is most useful with disaggregation.

---

## 33. Benchmarks and Profiling

Three tools measure at three levels:

| Command | Includes | Use |
|---|---|---|
| `python -m sglang.benchmark.server_traffic` | Everything | Realistic results: TTFT, TPOT, throughput |
| `python -m sglang.benchmark.server_batch` | HTTP and scheduler, one batch | Quick comparisons |
| `python -m sglang.benchmark.model_batch` | Only the model runner | Kernels, without scheduling |

If the first is much worse than the third, the time is lost in scheduling, batching, or the client.

**A trace of a running server.** Set `SGLANG_TORCH_PROFILER_DIR` and call `/start_profile` and `/stop_profile`, or use `--profile` in the benchmark. The endpoints require the admin key. The result opens in Perfetto. Look first for *gaps* in the GPU row. Regular gaps between steps point to CPU limits. Gaps within a step mean waiting for communication or eager launches. No gaps at all mean that the GPU is busy, and then kernels decide.

**Without a GPU.** The SGLang Simulator runs the real scheduler and cache with a latency model in place of the forward pass. It answers questions such as "what would a different policy do to our recorded traffic?" within minutes and without expensive hardware. Its predictions are only as good as the latency model, so use it for comparisons and not for absolute numbers.

---

## 34. When Things Go Wrong

**The server hangs.** The GPUs are at 100% or 0%, and nothing comes out. Under parallelism the usual cause is that ranks disagree. After `--watchdog-timeout` (300 s) the process ends itself, so that the orchestrator can restart it. Set `--soft-watchdog-timeout` lower to get stack traces of all processes first. In production, 60 to 120 seconds is a sensible hard limit for models whose steps never take longer than a few seconds.

**Garbage output.** Check in this order: chat template, quantization settings, a different attention backend, `--cuda-graph-backend-decode disabled`, `--disable-overlap-schedule`, `--disable-radix-cache`. The switch that fixes it names the guilty component. Garbage that begins only under load suggests memory corruption or stale KV.

**Crashes.** With `--crash-dump-folder`, the server writes recent and running requests to a file when it dies. A script replays them against a new server, which turns "it crashes once a day" into something reproducible. The file contains user data, so protect it accordingly.

**Slow start.** §21.

**Everything is fine but slow.** §31 and §32.

SGLang checks itself in idle moments: free slots plus tree slots must equal the size of the pool. If they do not, a slot has leaked, and the server reports it. This check has found many bugs, and an error message from it is worth an issue report.

---

## 35. Two Tuning Recipes

### 35.1 Offline throughput

Goal: process a million prompts as cheaply as possible.

```bash
sglang serve --model-path $MODEL \
  --tp-size 4 --mem-fraction-static 0.92 \
  --schedule-conservativeness 0.3 \
  --schedule-policy lpm --stream-interval 32 \
  --cuda-graph-max-bs-decode 1024
```

- Keep 100 to 2,000 requests in the queue. An empty queue means idle capacity, and a very long one only costs scheduling time.
- Aim for a token usage above 0.9.
- Prefer several small servers to one with a high TP size, as long as each has room for enough KV.
- Sort the input by shared prefix before sending it. This is more effective than any scheduling policy.

### 35.2 Interactive service

Goal: a P99 inter-token latency of 50 ms and a P95 TTFT of 1 s.

```bash
sglang serve --model-path $MODEL \
  --tp-size 4 --chunked-prefill-size 2048 --enable-mixed-chunk \
  --max-running-requests 200 --max-queued-requests 100 \
  --enable-metrics
```

- Compute from §31 the batch at which a step stays under the limit, and set it as `--max-running-requests`.
- Limit the queue, and let the router send excess requests elsewhere.
- Test with *bursty* arrivals (File 11).
- If prefill still disturbs decoding, disaggregate.

In both cases, change one option at a time, and note the result.

---

## 36. SGLang and vLLM Compared

| | SGLang 1.0 | vLLM 0.36 |
|---|---|---|
| Scheduler | One per GPU, replicated | One per engine, plans sent to workers |
| Step composition | Prefill first, separate batches; mixing optional | Prefill and decode mixed by token budget |
| Overlap | Future map on the GPU | Placeholders, output handled asynchronously |
| Admission | Estimate of future output, learned ratio | Waits for real demand, optional watermark; preemption as the safety valve |
| When memory is full | Retract the request with the least output | Preempt the most recent or lowest priority |
| Prefix cache | Radix tree | Chained block hashes |
| Storage hierarchy | HiCache, integrated | Connectors, pluggable |
| Prefill graphs | Breakable | Piecewise through `torch.compile` |
| Compiler | Hand-written fused kernels, compile optional | `torch.compile` with fusion passes by default |
| Extension | Change the code; hooks in some places | Plugin interfaces, stable APIs |
| Code style | Large files, direct control flow | More layers and abstractions |

In performance, the two have been close for years. Which one is ahead depends on the model, the hardware, and the month (File 17). The table suggests where to look for *differences in behaviour*: SGLang gives new requests a quicker start and disturbs running ones more, and vLLM does the opposite. Both can be configured to behave like the other.

---

## 37. Configuration Reference

| Option | Default | Purpose |
|---|---|---|
| `--tp-size`, `--dp-size`, `--pp-size`, `--ep-size` | 1 | Parallelism |
| `--attn-dp-size` | 1 | DP attention |
| `--mem-fraction-static` | derived | Weights plus pools |
| `--max-running-requests` | derived | Upper limit for the batch |
| `--max-queued-requests` | none | Reject instead of queueing |
| `--chunked-prefill-size` | derived | Tokens per chunk; -1 disables |
| `--max-prefill-tokens` | 16,384 | Tokens per prefill batch |
| `--prefill-decode-interval` | off | Decode steps between prefills |
| `--enable-mixed-chunk` | off | Prefill and decode in one step |
| `--schedule-policy` | `fcfs` | File 08 §11 |
| `--schedule-conservativeness` | 1.0 | §10 |
| `--attention-backend` | automatic | §15; separate options for prefill and decode |
| `--cuda-graph-max-bs-decode` | derived | Largest recorded batch |
| `--cuda-graph-backend-decode`, `-prefill` | `full`, `breakable` | §17, §18 |
| `--disable-overlap-schedule` | off | For debugging |
| `--stream-interval` | 1 | Tokens per message |
| `--tokenizer-worker-num`, `--detokenizer-worker-num` | 1 | CPU capacity |
| `--load-format` | `auto` | §21 |
| `--watchdog-timeout` | 300 | §34 |
| `--sleep-on-idle` | off | Saves CPU time on quiet servers |

`sglang serve --help` prints all of them, several hundred. If you find yourself setting more than ten, ask of each one what would happen without it.

---

## 38. Frequently Asked Questions

**Why does an idle server use 100% of a CPU core?** The scheduler loop polls, which gives the lowest latency. Use `--sleep-on-idle` if this bothers you, for example on shared development machines.

**How many CPU cores do I need?** One fast core per GPU for the schedulers, plus tokenizers, detokenizer, and threads for grammars and storage. Eight per GPU are comfortable. Clock speed matters more than the number of cores. In Kubernetes, avoid CPU limits that cause throttling, which looks like random latency spikes.

**Why is the first request after startup slow?** Some kernels are compiled at first use. The built-in warm-up covers most cases, and you should send requests of typical shape before the instance receives traffic.

**Can I change options at runtime?** A few, through the admin API: logging, adapters, storage backends, weights. Everything that changes memory or graphs requires a restart.

**Do I need `torch.compile`?** Usually not. The important fusions are written by hand. It can help small models and unusual architectures.

**Can two servers share one GPU?** Yes, if the sum of their memory fits: give each a suitable `--mem-fraction-static`. They then compete for the GPU without coordination, and latency becomes unpredictable. For many small models, one server with LoRA adapters is usually better (File 18).

**Does SGLang support CPUs?** Small models run on recent Xeon processors with AMX. This is useful for tests and edge cases, and far from GPU performance.

**Is the Rust server ready?** It covers the main APIs, and large users run it. Compare features you depend on, such as parsers and media types, before you switch.

**Why is my token usage high although nobody is using the server?** Sessions, or a leak (§34).

**Why do SGLang's own benchmark numbers differ from mine?** Published figures usually come from a warm server, a synthetic length distribution, a high fixed concurrency, `ignore_eos`, and carefully chosen flags. Your traffic has bursts, mixed lengths, and cold prefixes. A difference by a factor of two is normal and does not indicate an error. First reproduce the published setting on your hardware. If that succeeds, change one condition at a time towards your own workload, and you will see which one costs how much. This gives you a list of possible improvements in order of importance, and it is more useful than any single number. File 11 describes the method in detail.

---

## 39. Finding Your Way in the Code

Reading order for a first visit, about 2,000 lines in all if you follow only the main path:

1. `srt/entrypoints/engine.py`: which processes start, and with what.
2. `srt/managers/scheduler.py`: `event_loop_normal`, then `get_next_batch_to_run`, `run_batch`, and `process_batch_result`. The file has nearly 9,000 lines. Ignore every branch that begins with a feature you do not use.
3. `srt/managers/schedule_batch.py`: `prepare_for_extend` and `prepare_for_decode`.
4. `srt/managers/scheduler_components/prefill_admission.py`: the `PrefillAdder`.
5. `srt/mem_cache/radix_cache.py`: the basic tree.
6. `srt/model_executor/model_runner.py`: `forward` and `sample`.
7. `srt/models/llama.py`: a complete model in under a thousand lines.
8. `event_loop_overlap` and `srt/managers/overlap_utils.py`.

**Where features live:** `srt/speculative/`, `srt/disaggregation/`, `srt/eplb/`, `srt/lora/`, `srt/constrained/`, `srt/multimodal/`, `srt/arg_groups/` (every option with its default and validation, often better documented than the website).

**A useful experiment:** start a server with a small model, a tiny pool (`--max-total-tokens 4096`), and `--log-level debug`, and send ten requests with a common prefix. Within a minute you see admission, cache hits, eviction, and retraction in the log.

---

## 40. Key Takeaways

1. **One scheduler per GPU, next to the model.** Decisions are function calls, and determinism replaces communication.
2. **Overlap needs only an address, not a value.** The future map lets the CPU launch a step whose input does not exist yet.
3. **The cost of overlap is one step of delay:** a wasted token per finished request, and exceptions for grammars.
4. **Prefill comes first by default.** This is good for TTFT and throughput, and bad for steady streams unless you limit it.
5. **Admission is a bet on output length,** adjusted by experience. Retraction is the correction.
6. **CUDA graphs remove launch cost** at the price of fixed shapes and fixed addresses.
7. **DP attention multiplies the cache and couples the ranks.** Disaggregation resolves the coupling.
8. **Compute the step time first.** Whether your problem is CPU, bandwidth, or communication follows from four divisions.

---

## 41. Source Pointers

- **Code:** see §39. Kernels in `sglang/kernels/`, benchmarks in `sglang/benchmark/`, Rust server in `rust/`, router in `sgl-router/`.
- **Documentation:** docs.sglang.io, in particular the pages on hyperparameter tuning, attention backends, breakable CUDA graphs, DP and DPA, PD disaggregation, expert parallelism, pipeline parallelism, SGLang for RL, and benchmarking.
- **Papers and posts:** SGLang (arXiv 2312.07104); the LMSYS blog on the overlap scheduler (v0.4), on large-scale DeepSeek serving with disaggregation and EP, and on chunked pipelines.
- **In this database:** File 04 for vLLM's scheduler, File 05 for parallelism, File 08 for the cache, File 10 for kernels, File 11 for benchmarking, File 12 for speculation, File 15 for disaggregation, File 18 for LoRA.
