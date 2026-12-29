# PagedAttention — Algorithm, Implementation, and Memory Management

> **Audience & scope:** This is a PRIMARY reference file. It explains the problem PagedAttention solved, the algorithm, and the KV cache manager that vLLM runs today: its data structures, allocation path, prefix cache, support for hybrid models, pool sizing, preemption, and tiers beyond GPU memory.
>
> **Checked against:** vLLM 0.36.0 source (`vllm/v1/core/`, `vllm/v1/kv_offload/`, `vllm/config/cache.py`). Last revised 2026-12-29. Earlier editions of this file described the V0 block manager, which has been removed from vLLM; §4 maps the old names to the new ones.

---

## Table of Contents

- 1. The Memory Fragmentation Problem Before PagedAttention
- 2. The PagedAttention Algorithm
- 3. From the Block Table to the Kernel
- 4. From the V0 Block Manager to the V1 KV Cache Manager
- 5. Core Data Structures
- 6. The Allocation Path
- 7. Freeing and Eviction Order
- 8. Prefix Caching
- 9. A Worked Prefix-Cache Trace
- 10. Hits Inside a Block
- 11. Parallel Sampling and Beam Search Without Forking
- 12. The Hybrid KV Cache Manager
- 13. Prefix Hits Across Several Cache Types
- 14. Sizing the Pool
- 15. A Fully Worked Memory Budget
- 16. Preemption by Recomputation
- 17. Beyond GPU Memory: Offloading and KV Connectors
- 18. KV Transfer Between Instances
- 19. Interaction With Parallelism
- 20. Interaction With Speculation and Asynchronous Scheduling
- 21. Modelling the Benefit of Prefix Caching
- 22. Choosing the Block Size
- 23. Observability and Debugging
- 24. The Virtual-Memory Analogy, Completed
- 25. How vLLM and SGLang Differ
- 26. Configuration Reference
- 27. A Checklist for Capacity Problems
- 28. Correctness Edge Cases
- 29. Key Takeaways
- 30. Source Pointers

---

## 1. The Memory Fragmentation Problem Before PagedAttention

Before vLLM, serving systems such as early Hugging Face `generate`, FasterTransformer, and the first TGI allocated the KV cache as **one contiguous tensor per request**, sized for the longest sequence the request might reach.

### 1.1 Static contiguous allocation and its waste

When a request arrives, the system does not know how many tokens it will generate. To be safe it reserves room for `max_seq_len` tokens:

```
reserved_bytes_per_request = max_seq_len · KV_bytes_per_token
```

For LLaMA-3 70B (`320 KB/token`) with `max_seq_len = 2048`, that is 640 MB per request the moment it arrives, whether it generates 10 tokens or 2,000. The PagedAttention paper separates the waste into three kinds:

- **Reserved slots.** Space for tokens that *will* be generated but have not been yet. It is used eventually, but until then no other request can borrow it.
- **Internal fragmentation.** Space reserved for tokens that will *never* be generated because the request stopped early. This is only known when the request ends.
- **External fragmentation.** Holes between buffers of different sizes. A new request that needs 640 MB of contiguous memory can be refused while 2 GB is free in pieces.

The paper profiled the systems of the time and found that only **20.4% to 38.2%** of KV cache memory held actual token state. KV memory determines how many requests can be batched, and batch size determines decode throughput (File 02 §15.2), so a system wasting 70% of its KV memory serves about a third of the requests it could.

### 1.2 Why growing a contiguous buffer does not help

The obvious patch is to start small and grow. It fails on GPUs for three reasons. Growing means allocating a larger buffer and *copying* gigabytes of cache, repeatedly. Variable-size buffers make external fragmentation worse. And contiguous buffers cannot **share**: two requests with the same system prompt each keep a private copy, because a buffer cannot have a shared front and a private tail.

All three problems have one root cause, the **contiguity requirement**. PagedAttention removes it.

---

## 2. The PagedAttention Algorithm

### 2.1 The core insight

PagedAttention (Kwon et al., SOSP 2023, arXiv 2309.06180) borrows virtual memory from operating systems. An OS gives each process a contiguous *virtual* address space backed by scattered *physical* pages and a page table. PagedAttention does the same for the KV cache:

- A sequence's cache is *logically* a contiguous run of tokens and *physically* a set of fixed-size **blocks** anywhere in GPU memory.
- A per-sequence **block table** maps logical block indices to physical block numbers.
- Blocks are allocated on demand as the sequence grows, and one physical block can appear in several block tables, protected by a **reference count**.

Fixed-size blocks remove external fragmentation, since any free block fits any need. On-demand allocation removes reserved-slot waste. Internal fragmentation shrinks to the unused tail of each sequence's last block. The indirection makes sharing possible.

### 2.2 Block structure

A block holds the K and V of `B` consecutive tokens. The paper's prototype and vLLM V0 used `B = 16`. **vLLM now defaults to `B = 64`** (`CacheConfig.DEFAULT_BLOCK_SIZE`), and an attention backend can ask for a different size if its kernels need one. The block's size in bytes, over all layers, is:

```
block_bytes = B · (2 · num_layers · num_kv_heads · head_dim · bytes_per_element)
            = B · KV_bytes_per_token
```

| Model | KV per token | Block at B=16 | Block at B=64 |
|---|---|---|---|
| LLaMA-3 8B, BF16 | 128 KB | 2 MB | 8 MB |
| LLaMA-3 70B, BF16 | 320 KB | 5 MB | 20 MB |
| LLaMA-3 70B, BF16, per GPU at TP=4 | 80 KB | 1.25 MB | 5 MB |
| DeepSeek-V3 (MLA), BF16 | 69 KB | 1.1 MB | 4.3 MB |

### 2.3 Address translation

Token `t` of a sequence lives at:

```
logical block  = ⌊t / B⌋
offset         = t mod B
physical block = block_table[⌊t / B⌋]
physical slot  = physical block · B + offset
```

The kernel needs only this lookup. When a sequence fills its last block, the manager takes any free block and appends its number to the table. Nothing moves and nothing is copied.

### 2.4 One request, start to finish

A 100-token prompt with `B = 64`:

1. **Prefill** needs `⌈100/64⌉ = 2` blocks. The manager hands out blocks 107 and 43, so the block table is `[107, 43]`. Tokens 0–63 go to block 107 and tokens 64–99 to block 43, which has 28 free slots.
2. **Decode** fills those 28 slots one per step. No allocation happens.
3. The next token needs logical block 2. The manager hands out block 200, and the table becomes `[107, 43, 200]`.
4. **Completion** drops the reference count of all three blocks. Blocks nobody else uses return to the free queue.

The only waste at any time is the unfilled part of the last block.

### 2.5 What the paper measured

On ShareGPT and Alpaca traces with OPT and LLaMA models, the paper reports **2–4× higher throughput than FasterTransformer and Orca at the same latency**. On ShareGPT with OPT-13B, vLLM kept 2.2× more requests in flight than an oracle version of Orca that knew output lengths in advance, and 4.3× more than Orca reserving for the maximum. Sharing saved additional memory: 6–10% for parallel sampling and 38–55% for beam search on Alpaca.

The indirection was not free. The paper measured 20–26% higher latency for the *attention operator* compared with FasterTransformer's contiguous kernel. The loss was irrelevant next to the gain from larger batches, and later kernels removed most of it (§3).

---

## 3. From the Block Table to the Kernel

The algorithm needs an attention kernel that reads K and V through a block table. That kernel has gone through three generations, and the differences explain several configuration options.

### 3.1 The original kernel

vLLM's first kernel, derived from FasterTransformer, took a query tensor, two flat pools (`key_cache`, `value_cache`), the block tables, and the context lengths. For each sequence and head it walked the logical blocks:

```
for logical_block in range(⌈context_len / B⌉):
    p = block_table[seq][logical_block]            # address translation
    load K from key_cache[p]                       # vectorized 128-bit loads
    scores = q · K / sqrt(d)                       # B partial scores
    update running max, denominator, and output    # online softmax (File 02 §3.2)
```

To coalesce loads it stored keys as `[num_blocks, num_kv_heads, head_dim/x, block_size, x]`, with `x` chosen so that the innermost dimension filled a 128-bit vector (`x = 8` for BF16). For long contexts and small batches it split the context across thread blocks and combined partial results in a second reduction pass.

### 3.2 Why it was replaced

The first kernel handled decode only; prefill used a separate contiguous path and then copied K and V into blocks. That stopped working once batches mixed prefill chunks, decode tokens, and cached prefixes. A chunk of prompt must attend to earlier chunks that already live in blocks, so *every* kernel must be able to read paged memory.

Current backends take one packed query tensor for the whole batch plus a block table, and make no distinction between phases. A row with one query token is a decode; a row with 700 is a prefill chunk. FlashAttention gained a `block_table` argument in its variable-length interface, and FlashInfer was designed around paged KV from the start.

### 3.3 Physical layouts today

vLLM separates the *logical* shape of the cache from its *physical* order. Logically a cache is always `[L, B, H, N, content]`: layer, block, KV head, token within the block, and the K and V values. A `KVCacheLayout` names the stride permutation actually used in memory:

| Layout | Physical order | Property |
|---|---|---|
| `LBNHC` | layer, block, token, head, content | Each token's heads are adjacent; natural for FlashAttention |
| `LBHNC` | layer, block, head, token, content | Each head's tokens are adjacent; suits head-wise kernels such as TRTLLM-gen |
| `BLHNC`, `BLNHC` | block outermost | A block's data for *all* layers is one contiguous range |
| `BHLNC` | block, head, layer | A head's data across layers is contiguous, useful when transfers re-shard across TP sizes |

The layout matters outside the kernel. If the block index is outermost, copying one block to host memory or a remote node is a single large DMA. If the layer is outermost, the same copy needs one transfer per layer. The engine core resolves one layout before allocating memory, based on what the attention backend and any KV connector prefer, and every worker adopts it.

### 3.4 The cost of indirection, now

Block-table lookups happen once per block per head, and a 64-token block of K and V for one head at 128 dimensions is 32 KB, much larger than any DRAM burst. Reads inside a block coalesce fully. The remaining costs are partial last blocks and the block table itself: at 128K tokens, a sequence needs 2,048 entries at `B = 64` instead of 8,192 at `B = 16`. This is one reason the default grew. File 10 covers kernel selection.

---

### 3.5 Getting the block table to the GPU

Rebuilding every block table each step would be wasteful, since a decode step changes almost nothing. In Model Runner V2 the block tables live **on the GPU**, in a fixed array with one row per active request (`vllm/v1/worker/gpu/block_table.py`). The life of an update is:

1. The scheduler sends only *new* block IDs, keyed by request. Most requests in most steps send none.
2. The worker records them in a host-side copy and collects the changed ranges ("staged writes").
3. One fused copy moves all changed ranges to the GPU, where a small Triton kernel scatters them into place.
4. Another kernel gathers the rows of the requests in this step, in batch order, into the table the attention backend reads. A third computes the **slot mapping**, which gives the physical slot for each token's new K and V.

This is why append-only block tables (§8.6) matter. An append is a small, self-contained message. If the scheduler could rewrite earlier entries, every worker would need a way to reconcile, and a step already in flight could read a table that no longer matches its inputs.

A request's row index stays fixed from admission to completion even though its position in the batch changes every step. State such as block tables, sampling parameters, and token history can then stay in place on the GPU.

---

## 4. From the V0 Block Manager to the V1 KV Cache Manager

Most articles, and earlier versions of this file, describe classes that no longer exist. The original engine was removed during 2025. This table translates.

| V0 concept | Today |
|---|---|
| `BlockSpaceManager` (v1, v2) | `KVCacheManager` in `vllm/v1/core/kv_cache_manager.py` |
| `BlockAllocator`, `NaiveBlockAllocator`, `PrefixCachingBlockAllocator` | One `BlockPool` in `block_pool.py` |
| `PhysicalTokenBlock` | `KVCacheBlock` in `kv_cache_utils.py` |
| `SequenceGroup` holding several sequences | One `Request` per output sequence |
| `can_allocate` then `allocate`; `can_append_slots` then `append_slots` | A single `allocate_slots()` that returns blocks or `None` |
| `fork()` and copy-on-write for `n > 1` | Prefix-cache sharing (§11) |
| Swap to CPU as a preemption mode, `--swap-space`, `--preemption-mode` | Removed. Preemption always recomputes (§16); offloading is a separate feature (§17) |
| `SWAPPED` state, `vllm:num_requests_swapped` | Removed |
| `vllm:gpu_cache_usage_perc` | `vllm:kv_cache_usage_perc` |
| Block size 16 | Block size 64 by default |

Three design changes stand behind the renames.

**One allocation call.** The scheduler no longer asks "can I?" before "do it". `allocate_slots()` computes what the request needs, checks the pool, and either commits or returns `None` with nothing changed. `None` is the signal to preempt something.

**Prefix caching is the default, not a mode.** V0 had two allocators because hashing cost too much to leave on. The V1 path was designed so that caching costs almost nothing when nothing hits, so there is one pool, and `enable_prefix_caching` defaults to `True`.

**Several cache types per model.** V0 assumed one block table per sequence. V1 has one per *KV cache group* (§12), which is what lets it serve sliding-window, recurrent, and compressed-attention models.

---

## 5. Core Data Structures

### 5.1 `KVCacheBlock`

Every block is represented on the CPU by a small object. Simplified:

```python
class KVCacheBlock:
    block_id: int                      # index into the GPU tensor; never changes
    ref_cnt: int = 0                   # number of requests using the block
    block_hash: ... | None = None      # set when the block enters the prefix cache
    prev_free_block: "KVCacheBlock | None"   # links of the free queue
    next_free_block: "KVCacheBlock | None"
    is_null: bool = False              # placeholder that has no real storage
```

All block objects are created once at startup and reused forever. Python object creation is slow, and a server allocates millions of blocks over its life.

### 5.2 `BlockPool`

The pool owns four things:

1. `blocks`: the list of all `KVCacheBlock` objects, indexed by `block_id`.
2. `free_block_queue`: an **intrusive doubly linked list** threaded through the blocks themselves. A block can be removed from the middle in `O(1)`, which a `collections.deque` cannot do. The operation is essential: when a request hits a cached block that is currently free, that block must be pulled out from wherever it sits in the queue.
3. `cached_block_hash_to_block`: a map from *(block hash, group ID)* to the block or blocks holding that content.
4. `null_block`: a shared placeholder. When a sliding-window layer no longer needs early blocks, their entries in the block table point to it, so that logical indices do not shift.

### 5.3 A free block is not an empty block

A block with `ref_cnt == 0` sits in the free queue, but if it has a hash its contents are intact and it is still in the cache map. It is simultaneously *available for allocation* and *available for reuse*. The cache therefore has no separate budget to tune. All memory not used by running requests acts as prefix cache, and the cache shrinks automatically as running requests need more.

This has a consequence for monitoring. `vllm:kv_cache_usage_perc` counts blocks in use by requests, not cached free blocks. A server at 30% usage may have a completely full prefix cache.

### 5.4 The hierarchy above the pool

```
Scheduler
  └─ KVCacheManager                  request-level API: lookup, allocate, free
       └─ KVCacheCoordinator         combines the groups of a hybrid model
            ├─ SingleTypeKVCacheManager (group 0)   e.g. FullAttentionManager
            ├─ SingleTypeKVCacheManager (group 1)   e.g. SlidingWindowManager
            └─ ...
                 └─ BlockPool        shared physical blocks
```

The coordinator comes in three forms: `UnitaryKVCacheCoordinator` for models with one cache type, `HybridKVCacheCoordinator` for several, and a version without prefix caching. The single-type managers encode the rules of one attention type: which blocks a request needs, which it can drop, and what counts as a cache hit. Version 0.36 includes managers for full attention, sliding windows, chunked local attention (Llama 4), Mamba-style states, cross-attention, and the host and device tiers of HiSparse.

---

## 6. The Allocation Path

### 6.1 A new request

When the scheduler considers a waiting request, two calls happen.

**`get_computed_blocks(request)`** looks for a cached prefix and returns the blocks and the number of tokens they cover. It changes nothing: no reference counts, no queue positions. If the scheduler then decides not to admit the request, there is nothing to undo.

**`allocate_slots(request, num_new_tokens, ...)`** does the real work. The source describes the request's tokens as five consecutive regions:

```
| comp | new_comp | ext_comp | new | lookahead |
  comp       already computed in earlier steps
  new_comp   found in the local prefix cache just now
  ext_comp   found by a KV connector in host memory or a remote store
  new        to be computed this step
  lookahead  extra slots for speculative draft tokens
```

The regions `ext_comp`, `new`, and `lookahead` need new blocks. The procedure is:

1. **Release what the request no longer needs.** For a sliding-window group, blocks that fell out of the window are freed first, because they may satisfy the request's own demand.
2. **Count the blocks required** over all groups, and compare with the free count minus any reservation (§6.3). If there are not enough, return `None`.
3. **Touch the hit blocks.** Increment each reference count, and remove from the free queue any block that was free. This must come before step 4, or the allocation could evict the very blocks it just matched.
4. **Pop new blocks** from the head of the free queue. If a popped block still carries a hash, remove the hash from the cache map. That is the eviction, and it is the only place where it happens.
5. **Register full blocks.** Any block that will be full after this step enters the prefix cache now, before the forward pass has run (§8.5).

### 6.2 A running request

A decode step calls the same function with `num_new_tokens = 1`. Usually the last block has room, no blocks are needed, and the call returns an empty list. One step in 64 needs a new block. When the pool is empty the call returns `None`, and the scheduler preempts (§16).

### 6.3 Admission guards

Two mechanisms stop the engine from admitting more than it can finish.

- **`scheduler_reserve_full_isl`** (default on). With chunked prefill, a 100K-token prompt might need only 2K tokens of memory for its first chunk. If admission checked only that chunk, several long prompts could start together and then block each other halfway. With this option, the request is admitted only if its *entire* current sequence would fit.
- **`watermark`** (default 0). A fraction of blocks to keep free when admitting waiting or preempted requests while others are running. It leaves room for running requests to grow. Raise it slightly if you see requests admitted and then preempted soon afterwards.

A related parameter, `reserved_blocks`, protects requests in the middle of prefill from asynchronous KV loads that would otherwise take their blocks.

### 6.4 Cost

Lookup is `O(prompt blocks)` hash-map probes, stopping at the first miss. Allocation is `O(new blocks)`. Freeing is `O(blocks of the request)`. Nothing depends on the total number of requests or on pool size, which is why this Python code can keep up with a scheduler that runs hundreds of steps per second.

---

## 7. Freeing and Eviction Order

### 7.1 Two kinds of free block

When a reference count reaches zero, `free_blocks()` decides *where* in the queue the block goes:

- **Blocks without a hash** (partial tails, or anything when caching is off) go to the **front**. Their contents are worthless, so they should be reused first. Reusing recently freed blocks also has better locality.
- **Blocks with a hash** go to the **back**. Allocation pops from the front, so cached blocks are evicted in least-recently-used order.

### 7.2 Tail blocks first

A request's blocks are freed in **reverse** order, last block first. All of them are appended at the same moment, so without this rule the first block of the prompt would be the first evicted. That would be the worst choice twice over: early blocks are the ones other requests are most likely to share, and evicting block 0 makes blocks 1, 2, 3… unreachable, because lookup walks from the start and stops at the first miss. Freeing in reverse means a prefix is always eaten from its tail.

### 7.3 What LRU does not know

The policy sees only recency. It does not know that one block belongs to a system prompt used by every request and another to a one-off document. In practice the hot block is touched so often that it is rarely free at all. The weak spot is *periodic* reuse: a multi-turn conversation whose user thinks for five minutes while other traffic flushes the pool. Offloading (§17) is the usual answer in vLLM. SGLang offers alternative eviction policies for the same problem (File 08).

### 7.4 Other ways out

`reset_prefix_cache()` empties the cache map without touching running requests' blocks. It exists for reinforcement learning, where updated weights make every cached value wrong, and for benchmarking. It succeeds only when no blocks are in use, unless the caller also asks to reset running requests.

---

## 8. Prefix Caching

### 8.1 The hash chain

A block's K and V depend on its own tokens *and on every token before them*. Two identical 64-token blocks at different points in different prompts hold different values. The cache key must therefore cover the full prefix, and hashing the entire prefix for every block would cost `O(n²)`. vLLM chains the hashes:

```
hash(block_i) = H( hash(block_{i−1}),  tokens of block_i,  extra_keys )
```

Each block's hash commits to everything before it, at `O(n)` total cost. The first block uses a fixed root value as its parent.

### 8.2 Extra keys

Tokens alone do not always determine K and V. `extra_keys` adds whatever else does:

- the **LoRA adapter** identity, because adapters change the projections;
- **multimodal content hashes**, because every image is represented by the same placeholder token IDs;
- **prompt embeddings**, when the caller supplies embeddings instead of tokens;
- the **`cache_salt`**, explained next.

### 8.3 Security: salts and hash functions

A shared cache is a timing side channel. If tenant B sends a guess at tenant A's prompt and gets a suspiciously fast first token, B has learned something. A request can carry a `cache_salt`, which enters the hash of its first block and through the chain every later one. Only requests with the same salt share cache entries. Use one salt per tenant or trust group; note that this also stops tenants from sharing a common system prompt.

The hash function matters for the same reason. An early version used Python's built-in `hash`, for which collisions can be constructed deliberately. The default since v0.11 is **SHA-256**. The options for `--prefix-caching-hash-algo` are:

| Value | Serialization | Use |
|---|---|---|
| `sha256` (default) | pickle | One vLLM version on one Python version |
| `sha256_cbor` | canonical CBOR | Hashes reproducible across versions and languages, needed when external routers or stores compute the same keys |
| `xxhash` | pickle | Faster, not collision-resistant against an attacker; single-tenant only |
| `xxhash_cbor` | canonical CBOR | Reproducible and fast, same caveat |

### 8.4 The last token is always recomputed

If an entire prompt is cached, the engine still has to run one token through the model, because the first output token is sampled from *logits*, and the cache stores K and V, not logits. The maximum hit length is therefore `num_tokens − 1`, rounded down to a boundary where a hit can land. For a 640-token prompt that is fully cached with `B = 64`, the longest block-aligned hit is 576 tokens, and 64 tokens are recomputed.

### 8.5 Caching before computing

Full blocks are registered in step 5 of allocation, before the GPU has written them. This is deliberate. If 50 requests with the same 4,000-token system prompt arrive together, the first is scheduled and registers its blocks, and the second, scheduled moments later in the *same step*, already hits them. It is safe when both run in the same batch, because each layer writes the K and V of the whole batch before attention reads them. Where a cache type cannot guarantee that ordering, the coordinator reports an *unmaterialized* hit and the second request waits one step.

Only verified tokens are registered. With speculative decoding, the count is capped at the request's real length, so draft tokens that may be rejected never enter the cache.

### 8.6 Duplicate blocks are allowed

Suppose request 2 generates the same tokens as request 1 and fills its own block with content that is already cached. V0 noticed this, freed the new block, and rewrote request 2's block table. V1 makes block tables **append-only**: once a block ID has been sent to the workers it does not change. The cache map then holds two blocks under one hash, and the duplicate disappears when request 2 finishes. A little memory is wasted, and in exchange the scheduler never has to correct state it has already sent, which is what makes incremental updates and asynchronous scheduling simple.

### 8.7 When requests skip the cache

A request that asks for `prompt_logprobs` needs logits at every prompt position, so it cannot skip computing them; such requests do not read the cache. Pooling requests that need every hidden state behave the same way. Any request can opt out with `skip_reading_prefix_cache`.

---

## 9. A Worked Prefix-Cache Trace

The example uses `B = 4` and a pool of 10 blocks, numbered 0–9, all free at the start.

**Step 1. Request 0 arrives with 15 prompt tokens.** No hits. It needs `⌈15/4⌉ = 4` blocks: 0, 1, 2, 3. Blocks 0–2 are full and cached. Block 3 holds 3 tokens and is not.

```
R0 table: [0*, 1*, 2*, 3]        * = in the prefix cache
free:     4 5 6 7 8 9
```

**Step 2. Request 0 decodes.** One token fills block 3, which is now cached. The next token needs a new block, 4.

```
R0 table: [0*, 1*, 2*, 3*, 4]
free:     5 6 7 8 9
```

**Step 3. Request 1 arrives with 14 tokens; the first 10 match request 0.** Blocks 0 and 1 (8 tokens) match. The third block matches in only 2 of its 4 tokens, so its hash differs and lookup stops. The hit is 8 tokens. Request 1 touches blocks 0 and 1 and allocates 5 and 6 for the other 6 tokens.

```
ref_cnt: block 0 = 2, block 1 = 2
R1 table: [0*, 1*, 5*, 6]
free:     7 8 9
```

**Step 4. Request 0 finishes.** Its blocks are freed in reverse order. Block 4 is a partial block with no hash and goes to the *front*. Blocks 3 and 2 are cached and go to the *back*. Blocks 1 and 0 drop to one reference and stay.

```
free: 4 7 8 9 3* 2*
```

**Step 5. Request 1 finishes.** Block 6 is partial and goes to the front. Block 5 goes to the back, followed by 1 and 0.

```
free: 6 4 7 8 9 3* 2* 5* 1* 0*
```

Every block is free, yet six cached blocks remain usable. Block 0, the most shareable, is last in line for eviction.

**Step 6. Request 2 arrives with 29 tokens; the first 12 match request 0.** Lookup finds blocks 0, 1, and 2. It needs `⌈29/4⌉ = 8` blocks in total, so 5 new ones. Touching happens first and removes 0, 1, and 2 from the queue, leaving `6 4 7 8 9 3* 5*`. The five new blocks are 6, 4, 7, 8, 9. No cached block is evicted.

If touching came after allocation, or if partial blocks were appended to the back, step 6 would have evicted useful content. The ordering rules of §7 are small, but they are what keep the hit rate up near full memory.

---

## 10. Hits Inside a Block

A 64-token block is a coarse unit for matching. If two prompts share 100 tokens, block-aligned matching reuses 64 and recomputes 36. For full-attention models that is a minor loss. For hybrid models it is serious, because aligning page sizes can force blocks of 1,024 tokens or more (§12.4).

vLLM therefore separates two sizes that used to be one:

- **`block_size`**: how much memory is allocated at a time.
- **`prefix_match_unit`** (called `hash_block_size` in the code): how often a prefix hash is computed, and therefore where a hit may end. Every group's block size must be a multiple of it.

With a match unit of 32 and a block size of 1,024, a hit can end at any multiple of 32. The pool then holds *partial entries*: a hash that identifies the first `k` tokens of a block, pointing to the existing block.

A partial hit raises a problem that full-block sharing never has. The new request wants to continue writing at slot `k` of a block whose remaining slots belong to another request. This is where **copy-on-write** survives in today's vLLM: the manager allocates a fresh block, schedules a GPU copy of the shared one, and gives the copy to the new request. The copies are collected during scheduling, sent with the step's metadata, and performed on the GPU before the forward pass. If the block has exactly one owner and nobody else can reach it, it can be written in place.

---

## 11. Parallel Sampling and Beam Search Without Forking

### 11.1 The original design

In the paper, a request with `n = 4` was one sequence group. After prefill it *forked*: four block tables pointed to the same prompt blocks with reference count 4. The first time a sequence had to write into the shared last block, copy-on-write gave it a private copy. For a 2,000-token prompt with `B = 16`, four samples shared 125 blocks and copied at most three.

### 11.2 What happens now

V1 has no sequence groups. The front end expands `n = 4` into **four independent requests** with different seeds, and a `ParentRequest` object reassembles the outputs (`vllm/v1/engine/parallel_sampling.py`). The sharing comes from the prefix cache:

```
request 0: prefill 2,000 tokens, registers 31 full blocks (B = 64)
request 1: hits 31 blocks (1,984 tokens), computes the last 16
request 2: same
request 3: same
```

Compared with forking, the unshared part is up to one block per sample, computed again instead of copied. In return the engine core lost an entire concept: no groups, no fork, no per-group preemption rules. If prefix caching is disabled, `n > 1` really does compute the prompt `n` times.

### 11.3 Beam search

Beam search moved out of the engine core for the same reason. The `beam_search()` API on `LLM` and the server's `use_beam_search` option run a loop above the engine. At each step every live beam becomes a one-token request with logprobs, the loop ranks the candidates, and the next step's requests share almost everything through the prefix cache. It works, but every token pays full request overhead, so expect it to be much slower than sampling.

---

## 12. The Hybrid KV Cache Manager

### 12.1 The problem

gpt-oss, Gemma, Llama 4, Qwen3.5, and most of the newer models in File 02 §12 do not treat all layers alike. A sliding-window layer needs only the last `w` tokens. A recurrent layer needs one fixed-size state. Allocating every layer as if it were full attention would be correct but wasteful. Gemma 3 27B has 52 sliding-window layers and 10 full ones: at 32K tokens with a 1K window, 84% of the layers would hold 32× more cache than they need.

### 12.2 KV cache groups

The manager divides layers into **KV cache groups** under two rules:

1. All layers in a group have the same attention type, so they need the same blocks at the same times and can share block IDs.
2. All groups have the same **page size** in bytes, so one physical pool can serve every group.

The page size of a group is `layers_in_group × block_size × KV_bytes_per_token_per_layer`. Take a model with 20 sliding-window and 10 full-attention layers of equal width. The groups are:

```
Group 0: full.0 … full.9
Group 1: sw.0  … sw.9
Group 2: sw.10 … sw.19
```

Each has 10 layers and the same page size. With `B = 16`, a window of 32, and a 112-token request, group 0 needs 7 blocks and the two window groups need 2 each: 11 blocks. Treating every layer as full attention would need 21.

### 12.3 Awkward ratios

Gemma 3 27B's 52:10 split has no neat grouping. The heuristic uses the smallest layer count of any type, here 10, as the group size: one full group, five window groups of 10, and a last group with 2 real layers and 8 of padding. That is 7 groups. The padding wastes some memory, about 11% of the window groups' allocation.

### 12.4 Unequal layer sizes

Mamba-style layers break the equal-width assumption, since a state is much bigger than one token's K and V. The manager raises the attention layers' block size until a block is at least as large as a state, then pads the state up to the page size. This can push the attention block size to several hundred tokens, and it is the reason sub-block matching (§10) exists.

SGLang approaches the same problem from the other side, with one byte arena and variable-size regions for each cache type (File 08). Both designs answer the question of how to share memory between things of different shapes. vLLM forces the shapes to match and accepts padding; SGLang keeps the shapes and accepts compaction.

### 12.5 Dropping blocks that leave the window

vLLM does not use a ring buffer for sliding windows, because overwriting slots in place would destroy cached prefixes. Each token gets a block as usual, and when a block falls entirely outside the window, `remove_skipped_blocks()` frees it and puts the null block in its place. The freed block still has its hash and joins the free queue, so it can serve a later prefix hit until it is evicted.

One subtlety comes from asynchronous scheduling. The scheduler's count of computed tokens runs ahead of the GPU, and speculative tokens may be rolled back. Blocks are therefore released based on tokens whose results have been *processed*, not merely scheduled.

---

## 13. Prefix Hits Across Several Cache Types

### 13.1 Each type has its own rule

- **Full attention** needs *every* block of the prefix. Search left to right and stop at the first miss. The property is downward-closed: if a hit of length 10 is valid, so is any shorter one.
- **Sliding window** needs only the blocks covering the last `w − 1` tokens before the hit point. Search *right to left* for the longest position whose window is fully cached. It is **not** downward-closed: a hit of length 14 can be valid while length 10 is not, because the blocks needed for 10 were evicted.
- **Recurrent state** needs a saved state at exactly the hit position.

### 13.2 Combining them

A request's hit length must satisfy all groups at once. `HybridKVCacheCoordinator` finds it with a fixed-point iteration:

```
length = longest length worth considering
repeat:
    for each attention type:
        length = longest valid hit for this type that is ≤ length
until no type reduced it
```

The length only decreases and is bounded by zero, so the loop terminates. Full attention goes first, because it usually gives the tightest bound cheaply. For the common case of full attention plus one other type, a single pass suffices.

### 13.3 A worked example

Take the 20-window, 10-full model of §12.2 with `B = 16` and a window of 32, so a window hit needs the last two blocks before the hit point. A new prompt has 10 full blocks, numbered 0–9. The cache currently holds:

```
Full group:    0 1 2 3 4 5 6 7 . .      blocks 8 and 9 were evicted
Window group:  . . . 3 4 . 6 . . 9      older window blocks reused by other requests
```

1. The full group searches left to right and stops at block 8. Candidate: 8 blocks.
2. The window group searches right to left from 8. A hit at 8 needs blocks 6 and 7, and 7 is missing. A hit at 7 needs 5 and 6, and 5 is missing. A hit at 6 needs 4 and 5: no. A hit at 5 needs 3 and 4: both present. Candidate: 5 blocks.
3. The full group accepts 5, because any shorter prefix is valid.

The result is 5 blocks, or 80 tokens, even though the full group had 128 tokens ready. The three extra blocks of full-attention cache are useless without window blocks to match. This is the typical failure on hybrid models: the *scarcest* component sets the hit rate, and looking only at the full-attention hit rate hides it.

### 13.4 Which checkpoints to keep

Sliding-window and recurrent groups raise a retention question that full attention does not. Keeping a hit point alive at *every* block boundary costs a window's worth of blocks, or a whole state, per boundary. The option `prefix_cache_retention_interval` controls the policy:

- `0` (default): keep only *semantic* checkpoints: the end of the latest prompt, where the next turn of a conversation will resume, and **shared-prefix junctions**, positions where two requests were observed to diverge.
- `None`: keep checkpoints densely at every boundary.
- A positive interval: additionally keep one every so many tokens (sliding-window groups only).

The junction rule is worth understanding. Suppose a 3,000-token system prompt is followed by different user messages. The first request leaves no checkpoint at position 3,000, because nothing marks it as special. When the second request arrives, the full-attention group matches 3,000 tokens but the recurrent group has no state there. The manager reports this *uncached common prefix*, and when the second request's prefill passes that point it saves a state. The third request gets the full hit. So on hybrid models, expect a new shared prefix to take **two** requests to warm up rather than one.

---

## 14. Sizing the Pool

### 14.1 Where GPU memory goes

```
GPU memory = weights
           + KV cache pool
           + CUDA graph and compiled-kernel workspaces
           + peak temporary activations
           + CUDA context, NCCL buffers, other processes
```

Everything except the pool must be known before the pool can be sized. The traditional method ran a dummy forward pass, measured the peak, and gave the pool `gpu_memory_utilization × total − everything measured`. The estimate had to be conservative, because CUDA graphs were captured *after* the pool was allocated and their size could only be guessed.

### 14.2 The extensible KV cache

On CUDA and ROCm, vLLM now reverses the order. It reserves *virtual* address space for a large cache, backs a small part with physical memory, captures CUDA graphs and warms up against those addresses, and then **measures** how much memory is really free. Only then does it extend the physical backing to fill the remainder. The addresses captured in the graphs stay valid because the virtual range never moves.

The effect on configuration surprises people who learned the old rules:

- `gpu_memory_utilization` defaults to **1.0** when the extensible cache is active, and lowering it simply gives up cache. The old advice to set 0.90 "for safety" no longer applies.
- On other platforms, or when vLLM falls back to estimation, the default is **0.92**. Fallback happens with `--no-enable-extensible-kv-cache`, `--kv-cache-memory-bytes`, `--num-gpu-blocks-override`, and some KV connectors.

Lower the value deliberately when something vLLM cannot see will need memory: another process on the GPU that allocates later, unified-memory devices such as DGX Spark where the CPU shares the pool, weight-transfer buffers in RL training, or a connector that allocates its own device buffers.

### 14.3 Skipping the measurement

At startup vLLM logs the exact `--kv-cache-memory-bytes` value that reproduces the current allocation. Passing it on the next start skips profiling and speeds up restarts, at the cost of a fixed size that will not adapt if you change the model, batch limits, or graph sizes.

### 14.4 Reading the startup log

```
GPU KV cache size: 643,232 tokens
Maximum concurrency for 40,960 tokens per request: 15.70x
```

The first line is the number that matters. The second divides it by the maximum model length, a worst case that real traffic seldom reaches. Divide the first number by your *average* live tokens per request to estimate real concurrency.

---

## 15. A Fully Worked Memory Budget

**Deployment:** LLaMA-3 70B, FP8 weights, BF16 KV cache, four H100 80 GB GPUs with TP=4. All figures are per GPU.

```
Total memory                                      80.0 GB
Weights:   70e9 params × 1 byte / 4              −17.5 GB
CUDA context, NCCL, compiled kernels              −1.5 GB
CUDA graphs and peak activations (measured)       −3.0 GB
                                                  -------
Available for the KV pool                         58.0 GB
```

Tensor parallelism gives each GPU 2 of the 8 KV heads:

```
KV per token per GPU = 2 · 80 layers · 2 heads · 128 · 2 bytes = 81,920 bytes
block                = 64 tokens · 81,920                      = 5.24 MB
number of blocks     = 58.0 GB / 5.24 MB                       ≈ 11,060
token capacity       = 11,060 · 64                             ≈ 708,000 tokens
```

The capacity in tokens is the same on every GPU, because each holds its slice of *every* token. It is not multiplied by four.

| Average live tokens per request | Concurrent requests (BF16 KV) | With FP8 KV |
|---|---|---|
| 1,000 | ~708 | ~1,416 |
| 4,000 | ~177 | ~354 |
| 32,000 | ~22 | ~44 |
| 128,000 | ~5 | ~11 |

### 15.1 The same exercise for an MLA model

**Deployment:** DeepSeek-V3-class model, 671B parameters in FP8, eight H200 141 GB GPUs, BF16 KV.

```
Weights per GPU:   ~685 GB / 8                    ≈ 86 GB
Overheads (context, graphs, activations)          ≈  7 GB
Available for KV per GPU                          ≈ 48 GB
KV per token (MLA, 61 layers × 576 × 2 bytes)     = 70,272 bytes
```

How many tokens fit depends entirely on the parallel layout, because MLA cannot split its latent by head:

| Layout | What each GPU stores | Tokens for the whole node |
|---|---|---|
| TP=8 | The same cache, eight copies | 48 GB / 70 KB ≈ 0.68M |
| TP=8 with DCP=8 | One eighth of every request's tokens | ≈ 5.5M |
| DP=8 with expert parallelism | The full cache of its own requests | ≈ 5.5M, in eight separate pools |

The model, hardware, and weights are identical, and capacity differs by eight. No amount of tuning at the block level can compensate for choosing the first row by accident. File 05 compares the second and third.

### 15.2 Sanity checks against other designs

**Compare static allocation.** Reserving `max_model_len = 8,192` tokens for each request would allow 86 requests, however short they were. If real requests averaged 1,000 live tokens, utilization would be 12%. With paging, average waste is half a block, 32 tokens per request, so utilization is about 97% at 1,000 tokens and above 99% at 4,000.

**Compare block sizes.** With `B = 16` the waste would be 8 tokens per request instead of 32. At 700 concurrent requests that difference is about 17,000 tokens, 2.4% of the pool. That is the price of the larger default, paid mainly by workloads of very short requests.

---

## 16. Preemption by Recomputation

### 16.1 When it happens

A paging system overcommits: it admits requests based on current size, not final size. Sometimes the running requests grow until no block is free and one of them needs another. The scheduler then picks a victim (the most recently admitted request under FCFS, or the lowest-priority one under priority scheduling), and:

1. frees all of its blocks;
2. sets its status to `PREEMPTED` and `num_computed_tokens` to 0;
3. discards any speculative tokens and marks results still in flight as stale;
4. puts it at the **front** of the waiting queue.

Its generated text is not lost. When it is scheduled again, prompt and generated tokens are processed together as one longer prompt.

### 16.2 Why swapping was removed

V0 offered a second mode: copy the victim's blocks to host memory and bring them back later. It was removed for four reasons.

- **Recomputation became cheap.** The victim's full blocks go into the free queue with their hashes. If it resumes soon, most are still cached, and the "recomputation" is a prefix-cache hit plus a short tail.
- **Prefill is efficient.** Recomputing 4,000 tokens is a compute-bound batch that takes tens to hundreds of milliseconds on modern GPUs and can be mixed into decode steps by chunking.
- **Swapping stalled the engine.** V0's transfers were synchronous with the step.
- **It complicated everything else.** A third request state interacted badly with prefix caching, chunked prefill, and tensor parallelism.

The useful half of swapping, keeping cold KV in cheaper memory, came back in a better form as asynchronous offloading.

### 16.3 A comparison worth doing once

For LLaMA-3 70B at TP=4, a victim with 4,000 tokens holds `4,000 · 80 KB = 320 MB` per GPU. Restoring it from host memory over PCIe 5.0 at a realistic 50 GB/s takes about 6 ms. Recomputing it takes about `2 · 70e9 · 4,000 = 5.6 × 10¹⁴` FLOPs, roughly 100 ms on four H100s at FP8. Loading is more than ten times faster *when the data is in host memory*. That is the case for offloading, and it grows with context length because attention adds a quadratic term to recomputation.

### 16.4 A worked preemption

Return to the budget of §15: about 11,060 blocks per GPU. Suppose 200 requests were admitted at 2,000 tokens each. That took `200 · 32 = 6,400` blocks, 58% of the pool. All of them are reasoning requests that keep generating.

```
tokens per request    blocks per request    total      pool
2,000                 32                    6,400       58%
3,000                 47                    9,400       85%
3,500                 55                   11,000       99%
3,520 + a few         56                   11,200      full
```

Near 3,500 tokens the pool runs dry within a few steps of when it looked merely busy. Every request needs its next block at about the same time, because they started together. The scheduler preempts the newest request and gains 55 blocks, which covers the next blocks of 55 others. At that point it preempts again. Over the following 64 steps it evicts about four requests, then again four in the next 64, and so on. Meanwhile the evicted requests wait at the head of the queue, but their cached blocks are being consumed by the ones that stayed, so their recomputation is a real prefill, not a cache hit.

Two lessons follow. Correlated growth, not average usage, causes preemption storms, so a batch of identical long-output jobs is the worst case. And the cure is to admit fewer requests: 150 of them would have reached 4,700 tokens each without a single preemption and would have finished sooner in total.

### 16.5 Reducing preemption

Occasional preemption is normal and means memory is well used. If `vllm:num_preemptions` rises steadily, each one costs tail latency. In order of preference: give the pool more memory (FP8 KV cache, FP8 or FP4 weights, a higher `gpu_memory_utilization` if you lowered it), reduce `--max-num-seqs`, set a small `watermark`, or add GPUs. Lowering `max_num_batched_tokens` slows admission but does not change how much each request eventually needs.

---

## 17. Beyond GPU Memory: Offloading and KV Connectors

### 17.1 The connector interface

vLLM reaches everything outside its own pool through a **KV connector**, configured with `--kv-transfer-config`. A connector has two halves. On the scheduler side, `get_num_new_matched_tokens()` answers "how many more tokens of this prompt can you supply beyond the local hit?" and later hooks learn about allocations and finished requests. On the worker side, methods start loads, wait for them, and save blocks, either per layer or per step.

The same interface serves three purposes: spilling to host memory or disk, sharing a cache between instances, and moving KV from prefill to decode workers. Connectors in 0.36 include `OffloadingConnector`, LMCache, NIXL, Mooncake, MoRI-IO (AMD), and FlexKV, and `MultiConnector` combines several.

### 17.2 Native offloading

`OffloadingConnector` extends the prefix cache to host memory and beyond:

```bash
vllm serve <model> --kv-transfer-config '{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {"cpu_bytes_to_use": 200000000000}
}'
```

- **What is stored.** Completed blocks are copied to pinned host memory as they are produced, or only when a request is preempted, depending on `store_trigger`.
- **How.** Asynchronous DMA on separate streams. The scheduler continues with other requests, and a request waiting for a load is parked in its own queue.
- **Eviction.** Each tier has its own policy, `lru` or `arc`. ARC adapts between recency and frequency and resists one-off scans better.
- **Tiers.** `TieringOffloadingSpec` places file, object-store, or peer-to-peer tiers behind the CPU tier, which remains the staging area. `FSOffloadingSpec` uses GPUDirect Storage to move blocks between GPU memory and files directly.
- **Limits per request.** `max_load_tokens` in `kv_transfer_params` caps how much a request may load.

### 17.3 When loading beats recomputing

Compare the time to load `n` tokens with the time to prefill them:

```
load time      = n · KV_bytes_per_token_per_GPU / link bandwidth
recompute time ≈ n / prefill throughput
load is better when   prefill throughput < link bandwidth / KV_bytes_per_token_per_GPU
```

For LLaMA-3 70B at TP=4 (80 KB per token per GPU) and 50 GB/s, the threshold is 625,000 tokens per second, far above what four H100s can prefill. Loading wins easily. For a small model on a fast GPU, say 128 KB per token over the same link and 400,000 tokens per second of throughput, the two are about equal, and the added complexity buys nothing. A slow network store at 5 GB/s moves the threshold down by ten. Compute this ratio for your own hardware before you deploy a remote tier.

### 17.4 Sizing a host tier

A concrete example for the coding-agent traffic of §21. Assume 500 active sessions with an average history of 60,000 tokens, on the 70B deployment above, where the GPU pool holds 708,000 tokens.

```
All sessions together:   500 · 60,000 = 30M tokens
GPU pool:                0.7M tokens                → 2.4% of the sessions' history
Host tier needed:        30M · 320 KB (all ranks)   ≈ 9.6 TB
```

A server with 1 TB of host memory for KV holds about 3.1M tokens, 10% of the total. That is enough only if a small part of the sessions is active at any moment. If 40 sessions are "hot" at a time, they need 2.4M tokens and fit. If all 500 take turns evenly, almost everything misses, and the honest answer is a shared storage tier, FP8 KV (which halves every number here), or a model with a smaller cache. For the MLA model of §15.1 the same 30M tokens need 2.1 TB.

Do this calculation with *your* session count before buying memory. The useful quantity is the working set, meaning the tokens belonging to sessions that will send another request before their blocks would be evicted.

### 17.5 What offloading does not do

It does not let a *running* request exceed GPU memory: during decode a full-attention model needs all of its KV on the GPU. The exception is sparse attention. With **HiSparse** (experimental), models using DeepSeek Sparse Attention keep most of their KV in host memory and hold only the positions the indexer selects on the GPU (File 13).

---

## 18. KV Transfer Between Instances

In a disaggregated deployment (File 15), the memory manager on each side has extra duties.

**On the prefill side**, blocks must outlive the request. When prefill finishes, the blocks cannot be freed until the decode side has read them. The connector takes over responsibility for freeing, and a **lease** or timeout protects against a decode worker that never comes. Otherwise a crashed peer would leak blocks until the pool was empty.

**On the decode side**, blocks must exist before their contents do. The scheduler allocates them with `delay_cache_blocks=True`: they belong to the request but are not registered in the prefix cache until the transfer completes, since another request must not hit a block that is still empty. The request waits in a separate queue and joins the running set when the data arrives.

**When a transfer fails**, `kv_load_failure_policy` decides between `fail`, which returns an error, and `recompute`, which computes the missing tokens locally. Recomputing hides the fault from users, but it puts prefill work on a decode worker, so a failing network shows up as decode latency spikes. Optional checksums detect corrupted blocks.

**Different shapes on each side** are common: prefill with TP=4 and decode with TP=8, for example. A block then has to be re-sliced by KV head in transit, which is where the physical layout (§3.3) decides whether a transfer is one large read or thousands of small ones.

---

## 19. Interaction With Parallelism

**Tensor parallelism.** Each rank stores a slice of every block along the head dimension. The scheduler keeps *one* set of block tables; block 107 means the same tokens on every rank. There is one memory manager per engine, not per GPU, and the pool size is the minimum over all ranks.

**Pipeline parallelism.** Each stage stores blocks for its own layers only. Block IDs are again shared. If stages have different numbers of layers, the per-block size differs, and the block count is set by the tightest stage.

**Data parallelism.** Each DP rank has its own engine core, scheduler, and pool. Prefix caches are not shared between ranks, so the router should send related requests to the same rank (File 05).

**Decode context parallelism (DCP).** If the TP degree exceeds the number of KV heads, ranks hold *identical* copies. MLA is the extreme case, with one shared latent: at TP=8, eight copies. DCP shards the cache along the **token** dimension across those ranks instead. Token `t` is stored on one rank, chosen by interleaving, and each rank attends over its share before the partial results are combined. To the memory manager this looks like a larger block: one block ID covers `block_size × dcp_size` tokens. With `--tensor-parallel-size 8 --decode-context-parallel-size 8`, a DeepSeek-style model gains up to 8× cache capacity, in exchange for one more communication step in attention.

---

## 20. Interaction With Speculation and Asynchronous Scheduling

**Lookahead slots.** A draft model that keeps its own KV cache may write `k` tokens past the verified end of a sequence. `num_lookahead_tokens` reserves slots for them. If a draft is rejected, nothing is freed: the slots are simply overwritten in the next step. The KV written for rejected tokens is garbage, but no attention query ever reads past the sequence's verified length.

**Rollback for recurrent state.** The same trick fails for Mamba-style layers, because a rejected token has already changed the state. The engine keeps copies or replays accepted tokens from the last good state.

**Tokens in flight.** With asynchronous scheduling, the CPU allocates memory for step N+1 while step N is still on the GPU. Three rules keep that safe:

1. Slots for the next token are allocated before the current token's value is known. Memory depends on *how many* tokens there are, not on which ones.
2. A block freed by a finished request may still be read by the step in flight. GPU work executes in submission order, so a later step that overwrites the block cannot overtake the earlier one that reads it.
3. Window-based freeing uses the processed count, as §12.5 explained.

A request that ends unexpectedly, for example at an end-of-sequence token, will have been scheduled for one step too many. Its extra output is discarded, at the cost of one wasted row in one batch.

---

## 21. Modelling the Benefit of Prefix Caching

### 21.1 A simple model

Let a fraction `h` of all prompt tokens be served from cache. Prefill work falls by the factor `1 − h`. If prefill takes a share `f` of GPU time without caching, throughput improves by:

```
speedup = 1 / (1 − f · h)
```

| Workload | f | h | Speedup |
|---|---|---|---|
| Short chat, unique prompts | 0.2 | 0.1 | 1.02× |
| Chat with a 2K system prompt | 0.4 | 0.8 | 1.5× |
| RAG over a small document set | 0.7 | 0.6 | 1.7× |
| Coding agent, long shared history | 0.9 | 0.95 | 6.9× |

The last row explains why agent traffic changed how engines are built. At `h = 0.95`, a cache miss is no longer a small penalty. It is twenty times the normal prefill cost of a turn.

### 21.2 Estimating h for a conversation

Turn `i` of a conversation resends everything so far. If each turn adds `a` tokens, turn `i` has about `i · a` prompt tokens and ideally recomputes only the last `a`. Over `T` turns:

```
total prompt tokens  ≈ a · T(T+1)/2
tokens recomputed    ≈ a · T
ideal hit rate       ≈ 1 − 2/(T+1)
```

Ten turns give 82%, forty give 95%. The measured rate falls short of the ideal because of eviction between turns, routing to a different replica, and prompts that change near the start.

### 21.3 How much cache is enough

What matters is how long a block survives after its last use. If the pool turns over in 30 seconds and users take 60 seconds between turns, the hit rate collapses no matter how much sharing exists in principle. The metric `vllm:kv_block_idle_before_evict_seconds` measures this directly, and `vllm:kv_block_reuse_gap_seconds` shows how long reused blocks waited. You can also estimate the eviction age from first principles. Free blocks are consumed at the rate at which new blocks are allocated, so:

```
eviction age ≈ free blocks / block allocation rate
allocation rate ≈ (uncached prompt tokens/s + output tokens/s) / B
```

Take the 70B deployment of §15 with half its 11,060 blocks free, 12,000 uncached prompt tokens per second, and 4,000 output tokens per second. Allocation runs at `16,000 / 64 = 250` blocks per second, and the eviction age is `5,530 / 250 ≈ 22` seconds. A chat user who reads the answer for 40 seconds before replying will miss almost every time, and an agent that runs a tool for 3 seconds will almost always hit. The same server, with the same code and the same total sharing, gives a poor hit rate for one workload and an excellent one for the other.

The formula has a feedback loop in it. A higher hit rate lowers uncached prompt tokens, which lowers the allocation rate, which raises the eviction age, which raises the hit rate. It works in the other direction too: a traffic spike or a badly configured router can push a server from a high-hit state into a low-hit one, and it may stay there after the spike has passed. Compare the reuse gap with the eviction age. If the two are close, more cache, meaning an offload tier, will raise the hit rate. If it is far below, more cache will not help.

---

## 22. Choosing the Block Size

You will rarely need to set `--block-size`. When you do:

| Consideration | Favors small blocks | Favors large blocks |
|---|---|---|
| Waste in the last block (average `B/2` tokens per request) | ✔ | |
| Granularity of prefix hits (unless `prefix_match_unit` is set) | ✔ | |
| Block-table length and hashing work | | ✔ |
| Kernel efficiency, coalesced reads | | ✔ |
| Size of each DMA in offloading and transfer | | ✔ |
| Backend requirements | | some kernels support only 16, 32, 64, or 128 |

Some backends accept only certain sizes, and the startup log says when vLLM changes the value to suit one. In a disaggregated or offloaded setup, both sides and the external store must agree on block size *and* hash settings, or every lookup misses without an error message.

---

## 23. Observability and Debugging

### 23.1 Metrics

| Metric | Meaning | Watch for |
|---|---|---|
| `vllm:kv_cache_usage_perc` | Share of blocks held by requests | Sustained > 0.95 with waiting requests |
| `vllm:num_preemptions` | Cumulative preemptions | A steady rise |
| `vllm:prefix_cache_queries`, `vllm:prefix_cache_hits` | Counters in **tokens** | Hit rate is the ratio of their rates |
| `vllm:external_prefix_cache_queries`, `…_hits` | The same for connectors | Low hits with a large external store |
| `vllm:prompt_tokens_by_source` | Prompt tokens computed, hit locally, or loaded externally | The true breakdown of prefill work |
| `vllm:kv_block_lifetime_seconds`, `…_idle_before_evict_seconds`, `…_reuse_gap_seconds` | Sampled block histories | See §21.3 |
| `vllm:num_requests_waiting_by_reason` | Why requests wait | Capacity versus deferred for another reason |

### 23.2 Symptoms and causes

**Hit rate near zero although prompts look identical.** Something differs early in the token stream: a timestamp or request ID in the system prompt, tool definitions serialized in random order, a chat template that inserts the date, or different `cache_salt` values. Tokenize two prompts and find the first difference.

**Hit rate drops after adding replicas.** The load balancer spreads each conversation over all replicas. Use prefix-aware or session-affine routing (File 07).

**A long prompt never starts although memory is free.** With `scheduler_reserve_full_isl`, the whole prompt must fit. Check whether prompt length times KV per token exceeds the free pool.

**Hit rate is good, but time to first token is not.** Look at queue time first. Caching speeds up prefill, not waiting.

**Out-of-memory error during serving.** The KV pool cannot cause this, since it is allocated up front. Suspect another process, a multimodal encoder with unusually large inputs, or a LoRA load. Lower `gpu_memory_utilization` for the first and cap input sizes for the second.

**Different output with and without caching.** Small numerical differences are expected, because a cached prefix was computed in a batch of a different shape and floating-point reductions are not associative. A large quality difference is a bug.

### 23.3 KV events

With KV events enabled, the block pool publishes a message whenever a block is stored or removed. Routers such as Dynamo and llm-d subscribe to these to maintain a global view of which replica holds which prefix. The stream is advisory: a router acting on slightly stale data loses a cache hit, never correctness.

---

## 24. The Virtual-Memory Analogy, Completed

| Operating system | vLLM | Where the analogy breaks |
|---|---|---|
| Page (4 KB) | Block (64 tokens, megabytes) | Blocks are written once, then only read |
| Page table | Block table | Append-only; built by software and passed to the kernel each step |
| TLB | None needed | One lookup covers a whole block |
| Physical frame allocator | `BlockPool` | One size, no buddy system |
| Shared pages | Prefix-cache hits | Found by *content* (hash), not by explicit mapping |
| Copy-on-write | Partial-block hits (§10) | Rare; full blocks are immutable and never copied |
| Swap | Offloading connectors | Asynchronous, content-addressed, may be shared between machines |
| Killing a process on OOM | Preemption by recompute | The victim resumes with no loss |
| Page cache fills free RAM | Prefix cache fills free blocks | Same idea, same benefit |

The best match today may not be virtual memory at all but the **page cache** combined with a content-addressed store. Blocks are immutable once full, identified by a hash of their content and history, held in whatever memory is free, and dropped when something more urgent needs the space.

---

## 25. How vLLM and SGLang Differ

| Aspect | vLLM | SGLang |
|---|---|---|
| Index of cached content | Hash map from chained block hashes to blocks | Radix tree over token sequences |
| Unit | 64-token block, with an optional finer match unit | Page; size depends on the backend, from 1 to 128 tokens |
| Longest-prefix search | One probe per block | Walk down the tree |
| Eviction | LRU by free-queue order | Leaf-first, with selectable policies |
| Hybrid models | Groups with equal page size, padding | Unified tree with components; optional byte arena with compaction |
| When memory runs out | Preempt and recompute | Retract and recompute, plus a predictive reserve |
| External tiers | Connector interface | HiCache (host as L2, storage as L3) and connectors |

The hash map is simpler, easy to share with external systems, and has no structure to maintain. The tree knows *relationships* between prefixes, which helps when ordering requests by shared prefix, evicting whole branches, or protecting sessions. On common workloads the hit rates are close. File 08 covers the SGLang side.

---

## 26. Configuration Reference

| Option | Default | Effect |
|---|---|---|
| `--gpu-memory-utilization` | 1.0 with the extensible cache, else 0.92 | Upper bound on vLLM's share of the GPU |
| `--kv-cache-memory-bytes` | measured | Fixed pool size; skips profiling |
| `--enable-extensible-kv-cache` | on for CUDA and ROCm | Size the pool after warmup |
| `--block-size` | 64, or the backend's preference | Tokens per block |
| `--enable-prefix-caching` | on | Reuse of cached blocks |
| `--prefix-caching-hash-algo` | `sha256` | See §8.3 |
| `--prefix-match-unit` | derived | Granularity of hits |
| `--kv-cache-dtype` | `auto` | `fp8`, `fp8_e5m2`, `nvfp4_swa_fp8`, … |
| `--max-num-seqs` | 128 to 1,024 by hardware and entry point | Cap on concurrent requests |
| `--max-model-len` | from the model | Longest sequence |
| `--kv-transfer-config` | none | Connectors: offloading, sharing, disaggregation |
| `--num-gpu-blocks-override` | none | Testing only |

Removed options that still appear in old guides: `--swap-space`, `--preemption-mode`, `--use-v2-block-manager`, `--cpu-offload-gb` as a KV setting. A server started with a removed flag refuses to start, which is the quickest way to find a stale configuration.

---

## 27. A Checklist for Capacity Problems

When a deployment runs out of KV memory, work through these in order. Each is cheaper than the next.

1. **Confirm the diagnosis.** `kv_cache_usage_perc` near 1 *and* requests waiting *for capacity*. High usage alone is good.
2. **Check that nothing is stealing memory.** Did someone set `--gpu-memory-utilization 0.8` years ago? Is a second process on the GPU?
3. **Quantize the cache.** FP8 doubles capacity for a small, testable quality risk.
4. **Quantize the weights.** From BF16 to FP8, or FP8 to FP4 on Blackwell, frees gigabytes per GPU.
5. **Remove duplicated KV.** If TP exceeds the KV head count, enable decode context parallelism, or switch to data-parallel attention for MLA models.
6. **Add an offload tier.** It raises hit rates and softens preemption, but does not raise the number of *running* requests.
7. **Limit what enters.** Lower `--max-num-seqs`, cap `max_tokens`, or use queue limits so that overload produces fast rejections instead of thrashing (File 04).
8. **Add GPUs**, by more replicas if the model fits comfortably, or a wider TP or EP layout if weights take most of the memory.

**A drill for the on-call engineer.** Once per quarter, fill a test server until preemptions begin, and practise the checklist above on it. People who have seen the metrics of a full cache in calm conditions recognize them at three in the morning. Note the values at which latency began to suffer. They are the best basis for alert thresholds, and better than any general recommendation, because they contain your model, your lengths, and your hardware.


---

## 28. Correctness Edge Cases

A memory manager can be fast and still return wrong tokens. These are the cases that have caused real bugs in serving engines, and how the current design handles each.

**Stale contents in reused blocks.** A block taken from the free queue still holds another request's K and V. Attention never reads past a sequence's length, so for ordinary kernels this is harmless. It is not harmless for kernels that load whole blocks and mask afterwards, because a NaN left by the previous owner survives multiplication by a zero weight. vLLM records newly allocated blocks for zeroing where a cache type needs it, and skips blocks that an asynchronous load is about to fill.

**Weights changed under the cache.** After an RL weight update or a LoRA reload under the same name, cached K and V are wrong but their hashes still match. The engine must reset the prefix cache as part of the update. If you build your own update path, this is the step people forget.

**Identical tokens, different images.** Every image becomes the same run of placeholder tokens. Without the content hash in `extra_keys`, a second image would receive the first image's cache, and the model would confidently describe the wrong picture.

**A hash collision.** With SHA-256 the probability is negligible. With a fast non-cryptographic hash an attacker who can choose prompts might construct one, and the result would be one user's context leaking into another's answer.

**Position mismatch.** Cached K vectors already contain their rotary position. Reusing them is valid only at the same absolute positions, which prefix matching guarantees because the hash chain starts at position 0. Proposals to reuse KV for a *middle* segment, such as a document that appears at different offsets, need extra machinery to correct positions and lost cross-attention, and neither engine does it by default (File 15).

**Preempted twice.** A request that is preempted, resumed, and preempted again must not count its own generated tokens as new output. The scheduler tracks how many output tokens the client has already received, separately from what must be recomputed.

**Freeing while a transfer is reading.** If a request is aborted while a connector is sending its blocks, freeing them at once would let another request overwrite data in flight. Ownership passes to the connector until it reports completion.

---

## 29. Key Takeaways

1. **The algorithm has not changed; the implementation has.** Fixed-size blocks, a block table, and reference counts are exactly as in the 2023 paper. Nearly every class, flag, and default around them is different.
2. **Free memory is cache.** There is no separate cache budget. A block stays reusable until the moment it is needed.
3. **Order is policy.** Touch before allocate, free in reverse, partial blocks to the front. These three rules produce most of the hit rate.
4. **Immutability buys simplicity.** Full blocks are never modified and block tables only grow, which is what makes sharing, incremental updates, and asynchronous scheduling safe.
5. **One manager, many cache types.** Groups with a common page size let a single pool serve windowed, recurrent, and full-attention layers.
6. **Preemption recomputes.** Prefix caching makes that cheap, and offloading makes it cheaper.
7. **Count tokens, not gigabytes.** The number in the startup log, divided by average live tokens per request, is your real concurrency limit.

---

## 30. Source Pointers

- **Paper:** Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023, arXiv 2309.06180.
- **Design documents** in the vLLM repository: `docs/design/prefix_caching.md`, `hybrid_kv_cache_manager.md`, `paged_attention.md`, `nixl_kv_cache_lease.md`; `docs/features/kv_offloading_usage.md`; `docs/configuration/optimization.md`.
- **Code to read first:** `vllm/v1/core/block_pool.py` (`get_new_blocks`, `touch`, `free_blocks`), then `kv_cache_manager.py` (`get_computed_blocks`, `allocate_slots`), then `kv_cache_coordinator.py` (`find_longest_cache_hit`).
- **Related work:** *Marconi: Prefix Caching for the Era of Hybrid LLMs* (arXiv 2411.19379), the source of the shared-prefix junction idea; LMCache and Mooncake for shared stores.
- **Elsewhere in this database:** File 04 for the scheduler that calls this code, File 08 for RadixAttention, File 13 for long context and HiSparse, File 15 for disaggregation.
