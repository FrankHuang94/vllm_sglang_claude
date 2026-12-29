# SGLang RadixAttention — Algorithm, Data Structures, and Implementation

> **Audience & scope:** This is a PRIMARY reference file. It covers SGLang's prefix cache from the original radix tree to the unified tree, hierarchical cache, and shared memory arena of version 1.0; the scheduling that builds on it; structured output with XGrammar; and the frontend language that motivated the design.
>
> **Checked against:** SGLang 1.0.1 source (`python/sglang/srt/mem_cache/`, `managers/schedule_policies/`, `constrained/`, `sglang/lang/`). Last revised 2026-12-29.

---

## Table of Contents

- 1. The Multi-Call Problem
- 2. Radix Trees
- 3. The Tree in Code
- 4. Matching a Prefix
- 5. Inserting
- 6. Locking and Eviction
- 7. A Request's Life With the Cache
- 8. A Worked Trace
- 9. Pages
- 10. Namespaces: LoRA, Images, and Salts
- 11. Cache-Aware Scheduling
- 12. Starvation and Its Remedies
- 13. Eviction Policies
- 14. Sessions
- 15. The Unified Radix Cache
- 16. Prefix Caching for Recurrent Layers
- 17. Unified Memory: One Arena for Everything
- 18. HiCache: Three Levels
- 19. HiCache: Prefetching and Writing
- 20. When HiCache Pays Off
- 21. Parallelism
- 22. The Router
- 23. With Disaggregation and Speculation
- 24. Structured Output: the Problem
- 25. From Regular Expressions to Pushdown Automata
- 26. XGrammar
- 27. A Worked Example
- 28. Grammars in the Runtime
- 29. Backends Compared
- 30. Practical Advice for Schemas
- 31. The Frontend Language
- 32. Program Patterns and Their Sharing
- 33. Two Worked Estimates
- 34. Radix Tree or Hash Table?
- 35. Overhead
- 36. Observability
- 37. Tuning
- 38. Pitfalls and Correctness
- 39. Configuration Reference
- 40. Frequently Asked Questions
- 41. Results and History
- 42. Key Takeaways
- 43. Source Pointers

---

## 1. The Multi-Call Problem

A chat message is one request. An *application* is many. An agent calls the model, runs a tool, and calls it again with everything so far plus the result. A retrieval pipeline puts the same instructions in front of different documents. An evaluation sends the same few-shot examples ten thousand times. A tree search explores twenty continuations of one state.

Between these calls, most tokens repeat. The SGLang paper (Zheng et al., arXiv 2312.07104, NeurIPS 2024) made this its starting point. A serving engine that treats requests as independent throws away the KV cache of every finished request and computes it again a moment later.

The arithmetic is simple. Take 1,000 requests with a shared 2,048-token system prompt and 50 individual tokens each:

```
without reuse:  1,000 · 2,098          = 2,098,000 prompt tokens computed
with reuse:     2,048 + 1,000 · 50     =    52,048 prompt tokens computed    (40× fewer)
```

Manual solutions existed: some engines let users register a prefix or keep a session open. They require the application to know what will be shared, and they fail for the interesting patterns, such as branches, partial overlaps, and sharing between users who do not know about each other. RadixAttention finds sharing automatically, for any pattern, with no hints.

---

## 2. Radix Trees

### 2.1 From trie to radix tree

A **trie** stores sequences by their prefixes: one edge per token, and sequences that begin alike share a path. For token sequences of length 100,000 this would mean 100,000 nodes. A **radix tree** merges chains without branches into single edges that carry a *run* of tokens. The number of nodes then depends on how many times sequences diverge, not on how long they are.

```
Sequences:  S+A+x,  S+A+y,  S+B          (S, A, B, x, y are runs of tokens)

            root
             │ S
             ●
          A ╱ ╲ B
           ●   ●
        x ╱ ╲ y
         ●   ●
```

### 2.2 Why it fits a KV cache

The KV entries of a token depend on that token and all tokens before it. A path from the root determines exactly such a history. So each edge can own the KV entries for its run of tokens, and any two requests whose histories agree up to some point can use the same entries up to that point. The tree is not merely an index of the cache. Its structure is the *sharing structure* of the workload, and this makes it useful for more than lookup:

- **Scheduling:** requests that sit deeper in the tree need less work.
- **Eviction:** leaves can be dropped without breaking anything else.
- **Protection:** locking a node protects its whole history.

A hash table of blocks (vLLM's design, File 03) answers only the first question a cache must answer: "is this prefix present?"

---

## 3. The Tree in Code

### 3.1 The node

The basic implementation is `RadixCache` in `srt/mem_cache/radix_cache.py`. A node holds:

```python
class TreeNode:
    children: dict              # first page of the child's key → child node
    parent: TreeNode
    key: RadixKey               # the run of token IDs on the edge from the parent
    value: Tensor | None        # KV slot indices, one per token
    lock_ref: int               # number of active requests using this node
    last_access_time: float
    hit_count: int
    priority: int
    hash_value: list[str]       # per-page hashes, for external storage and events
```

`value` is a tensor of *indices* into the KV pool. The tree lives entirely in CPU memory and never touches KV data. Copying, splitting, and freeing work on small integer arrays.

### 3.2 The pools underneath

Two tables connect requests to GPU memory:

- **`req_to_token`**, a table on the GPU with one row per running request: position → KV slot index. It plays the role of a block table, with one entry per token.
- **The token-to-KV pool**, the actual K and V tensors, and an **allocator** that hands out free slots in units of pages.

When a request starts with a cached prefix, the indices found in the tree are written into the first part of its row. New tokens get new slots after that. The attention kernel reads the row and cannot tell the difference.

### 3.3 Ownership

At any moment, a KV slot belongs to exactly one of three parties: the free list, a running request, or the tree. Every correctness question about the cache comes down to moving slots between them without losing any or freeing any twice:

```
allocate:   free list → request          (new tokens)
insert:     request   → tree             (tokens become shareable)
evict:      tree      → free list        (memory needed)
release:    request   → free list        (duplicates, partial pages)
```

---

## 4. Matching a Prefix

`match_prefix(key)` finds the longest cached prefix:

1. Truncate the key to a multiple of the page size (§9).
2. From the root, use the first page of the remaining key to look up a child. No child: stop.
3. Compare the child's edge with the remaining key. If the whole edge matches, append its value, continue from the child with the rest of the key, and go to step 2.
4. If only a part matches, **split** the child at that point: a new node takes the common part, and the old node keeps the rest as its child. Append the common part and stop.
5. Set the access time of every node on the path to now.

The result is the matched length, the slot indices, and the last node.

**Cost.** Comparing tokens costs `O(matched length)`, on arrays that fit into cache lines, and there is one dictionary lookup per node. A 100,000-token match takes tens of microseconds for the comparison. Much more expensive is what Python does around it, and for this reason SGLang now has a tree core written in Rust as an alternative.

**The arrays, concretely.** A node holds the key `[11, 42, 7, 99, 5, 23]` and the value `[804, 805, 806, 960, 961, 962]`: the KV of token 11 sits in slot 804 of the pool, and so on. The jump from 806 to 960 shows that slots need not be contiguous. A new request begins with `[11, 42, 7, 13]`. The comparison finds three equal tokens, and the node is split:

```
new parent:  key [11, 42, 7]     value [804, 805, 806]
old node:    key [99, 5, 23]     value [960, 961, 962]     child of the new parent
```

The request receives `[804, 805, 806]`, and these three numbers are written into the first three entries of its row in `req_to_token`. The K and V tensors, megabytes per page, were never touched. This is why sharing is so cheap: it is a transaction on small integer arrays, and the GPU learns about it only through the row it reads anyway.

**A read that writes.** Matching may split a node. No data moves, because two slices of one index array take the place of the original. The split pays for itself: the point where one request diverged from the stored path is likely to be a point where others will diverge too, such as the end of a system prompt.

---

## 5. Inserting

When a request finishes, and also at checkpoints during its life (§7), its tokens and slots are inserted:

1. Walk down as in matching.
2. For the part of the key that is already in the tree, the request may hold its **own copy** of the same KV. This happens when two identical prompts were computed at the same time. The tree keeps the existing slots, and the request's duplicates are freed.
3. For the rest, create a new leaf that takes over the request's slots.

Step 2 is a real difference from vLLM, where duplicate blocks live side by side until the request ends. In SGLang the tree has one node per content, and duplicates vanish at insertion.

The prompt and the output are inserted with a split between them, so that an answer nobody continues can be evicted while its prompt stays.

---

## 6. Locking and Eviction

### 6.1 Locks

A running request reads the KV of its prefix in every step, so those nodes must not disappear. `inc_lock_ref(node)` adds one to the lock count of the node *and all its ancestors*, and `dec_lock_ref` undoes it. The tree keeps two totals up to date: the number of tokens that are locked ("protected") and the number that could be evicted. The scheduler treats evictable tokens as available memory.

### 6.2 Eviction

When the allocator needs `n` slots that are not free:

1. Collect the **evictable leaves**: nodes without children that no request has locked.
2. Order them by the policy's score, by default the time of last access.
3. Remove the lowest, return its slots to the free list, and, if its parent has become an unlocked leaf, add the parent to the candidates.
4. Repeat until at least `n` tokens are free.

Working from the leaves preserves the invariant that every cached node is reachable from the root. An inner node is always at least as recently used as its most recent child, because every access to a child passes through it. So LRU order over leaves is LRU order over the whole tree, and a popular system prompt is the last thing to go.

### 6.3 The cost of evicting

The set of evictable leaves is maintained incrementally, whenever a lock count or the number of children changes. An eviction call turns the set into a heap in `O(L)` for `L` leaves and pops victims at `O(log L)` each. With 20,000 cached conversations this takes a few milliseconds per call in Python, which would be too slow at every step. Two things prevent that. The scheduler asks for memory in batches, for all requests being admitted, and not one page at a time. And freed runs are long: evicting one leaf typically returns hundreds of slots.

Slots themselves are freed by appending an index array to the free list. There is no zeroing and no GPU work, because old contents are harmless until someone reads them.

### 6.4 Why eviction is not a failure

The tree fills all free memory and then evicts continuously. That is the normal state of a busy server. The metric to watch is not whether eviction happens but whether evicted content is requested again.

---

## 7. A Request's Life With the Cache

```
arrive      tokenize; enter the waiting queue
match       longest prefix → m tokens; lock the last node
admit       allocate slots for the other prompt tokens (evict if necessary)
prefill     compute from position m; write new KV into new slots
checkpoint  insert the prompt into the tree; move the lock to the new node
decode      one new slot per token
finish      insert prompt + output; unlock; free duplicates and partial pages
```

**Early insertion.** The prompt becomes shareable as soon as its prefill has been processed, not when the request ends. With long prompts split into chunks, each finished chunk can be inserted. A second request with the same document can then reuse the first half while the second half is being computed.

**At least one token is computed.** As in vLLM, a full match is cut by at least one token, because sampling needs logits. With pages of 64 tokens, the last full or partial page is recomputed.

**In-batch duplicates.** If ten requests with the same new prefix wait together, computing it ten times would be wasteful. SGLang groups waiting requests by the beginning of their uncached part. One of each group is admitted at once, and the others are *temporarily deprioritized*, so that they run in a later batch and hit the cache that the first has filled. The check applies to requests with a short existing match, where it matters most.

---

## 8. A Worked Trace

Page size 1, memory for 14 tokens. Capital letters are tokens.

**1. Request 1: prompt `ABCD`, output `EF`.** No match. Four slots for the prompt, two for the output. After it finishes, the tree contains one path, split between prompt and output:

```
root ── ABCD ── EF                      cached 6, free 8
```

**2. Request 2: prompt `ABCDXY`, output `Z`.** The match covers `ABCD`, whose node gets locked. `XY` is computed.

```
root ── ABCD ─┬─ EF
              └─ XYZ                    cached 9, free 5
```

**3. Request 3: prompt `ABQR`.** The match ends inside `ABCD`, which splits:

```
root ── AB ─┬─ CD ─┬─ EF
            │      └─ XYZ
            └─ QR                       cached 11, free 3
```

No KV moved. `AB` and `CD` are two slices of the old index array.

**4. Request 4: prompt `MNOPS`, 5 tokens.** No match, and only 3 slots are free. Evictable leaves, oldest first: `EF`, `XYZ`, `QR`. Evicting `EF` gives 5 free slots, which is enough.

```
root ─┬─ AB ─┬─ CD ── XYZ
      │      └─ QR
      └─ MNOPS                          cached 14, free 0
```

`EF` went first because it had not been used since step 1. `ABCD`, equally old, survived: requests 2 and 3 refreshed it, and it is not a leaf. This is the behavior one would design by hand for shared prompts, and it follows from two rules, *leaves only* and *least recently used*.

---

## 9. Pages

### 9.1 From tokens to pages

The original RadixAttention matched single tokens. That is still possible (`--page-size 1`), but most deployments use larger pages. The reason is the kernels. TRTLLM-gen kernels on Blackwell need pages of 16 to 128 tokens, FlashMLA needs exactly 64, and FlashInfer's MLA kernel needs 1. If the user does not set a page size, SGLang chooses one that fits the attention backend.

With pages, everything in the tree is aligned: keys are cut to whole pages, nodes split only at page boundaries, and the dictionary of children is keyed by a page of tokens rather than a single one.

### 9.2 What it costs

A prefix shorter than a page cannot be cached at all. A 32-token prompt with 64-token pages never hits. A longer prefix loses half a page on average, 32 tokens. For a 2,000-token system prompt, that is under 2%. For classification with 100-token prompts it can be a third of the work, and a smaller page or a different attention backend may be worth testing.

### 9.3 The difference from vLLM has narrowed

"RadixAttention matches tokens and vLLM matches blocks" used to be the standard comparison. Today both typically use 64-token units on the same kernels. The real difference is the *structure* above the pages.

---

## 10. Namespaces: LoRA, Images, and Salts

Identical tokens do not guarantee identical KV. The tree key therefore has two parts, token IDs and an optional `extra_key`, and entries with different extra keys never share nodes:

- **LoRA:** each adapter has its own subtree.
- **Salts:** `cache_salt` or `extra_key` in a request isolates tenants, for the same security reason as in vLLM (File 03 §8.3).
- **Images and audio:** the placeholder tokens for each media item are replaced, in the key only, by values derived from a hash of its content. Two conversations about the same picture share it, and different pictures with equal token counts do not collide. No special code is needed in the tree.

A related subtlety concerns **EAGLE-style draft models**. The draft's KV entry at position `i` depends on the *next* token's embedding as well as on the current one. If the tree matched single tokens, a draft entry could be reused with the wrong successor. In this mode the key consists of token *pairs*, and a match of `n` pairs covers `n` tokens safely.

---

## 11. Cache-Aware Scheduling

### 11.1 Order changes the hit rate

Suppose memory holds one long prefix at a time, and the queue contains requests for prefixes A and B in the order A B A B A B. Served in that order, every request evicts the other's prefix and none hits. Served as A A A B B B, four of six hit. The cache is the same, and only the order differs.

### 11.2 The theorem

The paper proves an offline result: for a batch of requests that is known in advance, visiting the radix tree of their prompts in **depth-first order** achieves the optimal hit rate, provided the cache is at least as large as the longest request. The intuition: depth-first traversal finishes everything below a node before leaving it, so each edge is computed exactly once. It also shows that **longest-shared-prefix-first** order is equivalent to a depth-first order.

Online, new requests arrive all the time and the guarantee is lost, but the heuristic remains good.

### 11.3 An example with limited memory

Six requests, each with 100 new tokens. Prefix P has 1,000 tokens. P1 and P2 extend it by 500 tokens each, and Q is an unrelated prefix of 1,000 tokens. Memory holds 2,200 tokens, and requests run one at a time.

Arrival order: `P·P1`, `Q`, `P·P2`, `Q`, `P·P1`, `P·P2`.

| Order | Tokens computed |
|---|---|
| Arrival order | 1,600 + 1,100 + 600 + 1,100 + 600 + 600 = 5,600 |
| Depth-first: `P·P1`, `P·P1`, `P·P2`, `P·P2`, `Q`, `Q` | 1,600 + 100 + 600 + 100 + 1,100 + 100 = 3,600 |
| Without any cache | 4 · 1,600 + 2 · 1,100 = 8,600 |

In arrival order, `Q` and the two branches keep pushing each other out, so `Q`, `P1`, and `P2` are each computed twice. `P` itself survives throughout, because it is an inner node that every request below it refreshes. Depth-first order computes each edge of the tree exactly once. With memory for 5,000 tokens, both orders would compute 3,600. **Order matters when memory is scarce and prefixes compete, and only then.** On a server whose pool holds all active prefixes, `lpm` costs fairness and brings nothing.

### 11.4 The policies

`--schedule-policy` offers:

| Policy | Order | Use |
|---|---|---|
| `fcfs` (default) | Arrival | General; fair |
| `lpm` | Longest cached prefix first | Batch work with heavy sharing |
| `dfs-weight` | Depth-first, heaviest subtree first | The same, with attention to groups |
| `shortest-prefill-first` | Fewest *uncached* tokens first, with aging | Low mean TTFT for mixed prompts |
| `uniboost` | Arrival plus a bounded boost for small requests | Good tail latency without starvation |
| `hrrn` | Highest ratio of waiting time to work | Compromise |
| `lof`, `random`, `routing-key` | Longest output first, random, by a key | Special cases |

A frequent misunderstanding: the default is **not** `lpm`. The early design used cache-aware order by default, and many articles still say so. First come, first served was found to be the better general choice, because with memory large enough for the active prefixes, order matters little, while unfairness is always visible.

### 11.5 Bounded cost

`lpm` needs a match for every waiting request, and it needs it again whenever the tree changes. With thousands of requests this would take longer than the GPU step. Therefore, when more than 128 requests wait, SGLang samples: it examines the first 64 at intervals and commits to a batch chosen from them. Older versions fell back to `fcfs` completely at this point.

---

## 12. Starvation and Its Remedies

Any policy that prefers cache hits can starve a request that has none. As long as new requests for popular prefixes arrive, the cold one waits.

- **Aging** (`shortest-prefill-first`): waiting lowers a request's effective size, measured in tokens processed since it arrived, and an age cap moves very old requests to the front.
- **Bounded boost** (`uniboost`): a small request may overtake only those that arrived within a limited time before it. The parameter `--uniboost-gamma` sets the limit, and it can adapt itself to the observed tail latency.
- **Priorities** (`--enable-priority-scheduling`): the client decides. A high-priority request can also preempt running requests of much lower priority, controlled by a threshold.

If the 99th percentile of TTFT matters to you, start with `fcfs` or `uniboost`. `lpm` is a tool for throughput.

---

## 13. Eviction Policies

`--radix-eviction-policy` selects the score used in §6.2:

| Policy | Evicts first | Good for |
|---|---|---|
| `lru` (default) | The least recently used leaf | Most workloads |
| `lfu` | The least often hit | A few prompts far more popular than the rest |
| `slru` | Anything not yet hit twice, then LRU | Protection against floods of one-off prompts |
| `priority` | Content inserted by low-priority requests | Together with priority scheduling |
| `tlru` | Conversation tails beyond what a TTFT target needs | Tail latency of multi-turn traffic |
| `state_cost` | Recurrent-state checkpoints that are cheap to rebuild | Hybrid models |
| `joint_lru` | Full-attention and window KV in one common order | Hybrid models with unified memory |

**The idea behind `tlru`** (arXiv 2510.15152) is worth knowing. LRU maximizes the hit rate, and users notice only slow responses. If the next turn of a conversation can miss its target only when more than ξ tokens are uncached, then keeping *all* of its history is more than necessary. Tail-optimized LRU keeps enough of each conversation to stay below ξ, and gives up the rest first. The hit rate may fall a little while the 95th percentile of TTFT improves.

An example: the TTFT target allows 8,000 uncached tokens, and a typical turn adds 1,000. A conversation with 30,000 tokens of history then stays within the target if 23,000 of them are cached. T-LRU marks the last 7,000 as "safe to evict". With 100 idle conversations this frees 700,000 tokens. Plain LRU would obtain the same memory by erasing the 23 oldest conversations completely, and when one of their users returns, the next turn computes 31,000 tokens and misses the target by a factor of four. T-LRU distributes the loss: everyone's next turn is a little slower, and nobody's is terrible. The two parameters, `threshold` and `next_prompt_estimate`, must come from your own measurements.

---

## 14. Sessions

An agent that runs a tool for two minutes looks, to LRU, exactly like an abandoned conversation. With `--enable-session-radix-cache`, requests can carry a `session_id`. The tree remembers which nodes belong to which open session and evicts unreferenced nodes first. This is *soft* protection: under enough pressure, session content is evicted as well.

The application must close sessions (`POST /close_session`), including on error paths. Otherwise abandoned sessions accumulate protected content, and the policy gradually turns back into plain LRU with extra bookkeeping.

---

## 15. The Unified Radix Cache

### 15.1 One tree, several kinds of content

Sliding-window layers need only recent tokens. Recurrent layers need one state per position of interest. SGLang first handled each combination with a specialized tree class. They have been merged into the **UnifiedRadixCache**, now the default for most configurations.

There is one tree of *keys*. Each node carries separate data for each **component**:

```
node "…tokens 512–1023…"
   ├─ Full:   512 KV slots
   ├─ SWA:    KV slots, or a tombstone (already released)
   └─ Mamba:  a state slot, or nothing
```

Every component defines its own rules through a small interface: when a node counts as a match for it, what to lock, what to evict, and what to do when a node splits. The tree knows only keys and calls the components.

### 15.2 Matching with components

A node is a valid stopping point only if *all* components agree. Full attention needs KV on the entire path. The window component needs KV for the last `w` tokens before the point. The recurrent component needs a state exactly there. The walk goes down as far as the full-attention KV reaches and remembers the deepest node that satisfied everyone.

### 15.3 Eviction with cascades

Each component has its own memory and its own pressure. If only the state pool is full, only states are evicted, and the KV stays. The rule for dependencies: removing the *more fundamental* data removes what depends on it. Without full KV, a node is useless to the other components. A leaf loses everything, an inner node may lose its state while keeping its KV.

### 15.4 "The tree decides, the cache executes"

The tree core produces a list of actions, such as "free these slots" and "copy this state", and a controller performs them on the pools. That separation is what allows a second tree core in Rust, and it lets the tree be tested without a GPU.

---

## 16. Prefix Caching for Recurrent Layers

### 16.1 The checkpoint problem

KV for tokens 0–999 can serve a request that shares only tokens 0–399: use 400 entries, ignore the rest. A recurrent state after token 999 cannot be reduced to the state after token 399. It is one summary of everything. Reuse is possible only at positions where a state was *saved*.

A state is large. Take Qwen3-Next-80B: 48 layers, of which 36 are Gated DeltaNet layers with 32 heads and a 128 × 128 matrix per head, usually kept in FP32:

```
state per layer    = 32 · 128 · 128 · 4 bytes      = 2.1 MB
state per request  = 36 layers                     ≈ 75 MB
KV per token       = 12 full layers · 2 · 2 KV heads · 256 · 2 bytes = 24.6 KB
one state          ≈ the KV of 3,000 tokens
```

Saving a state at every 64-token page would cost fifty times as much memory as the KV itself. And a *running* request needs several slots at once: its working state, buffers for the overlap scheduler, and a checkpoint in progress. With the default strategy, that makes five.

### 16.2 Where to save

`--hybrid-cache-checkpoints-level` controls this:

- **Level 2 (default):** at branch points, at the end of the prompt, and at the end of the finished request.
- **Level 3:** additionally after every prefill chunk and at intervals during decoding.

The defaults are chosen for conversations. The next turn continues either from the end of the last answer or, if the template removes the reasoning, from the end of the last prompt. Both positions have a checkpoint.

A new shared prefix has no checkpoint at first. When a second request diverges from the first one there, the tree sees a branch point, and a state is saved while the second request passes it. From the third request on, the prefix is reusable, just as with vLLM (File 03 §13.4).

### 16.3 The residency cliff

How memory is divided between states and KV can matter more than how much there is. The SGLang documentation gives a measurement: an agent trace with 48 sessions on GLM-5.3-Flash, with the *same total memory* divided in three ways.

| State slots | KV tokens | Hit rate | Output throughput |
|---|---|---|---|
| 429 | 5.89M | 6% | 1.0× |
| 300 | 7.48M | 22% | 1.2× |
| 192 (lazy buffers) | 8.81M | 89% | 4.8× |

In the first row, sessions do not quite fit into the KV pool, and LRU evicts each one shortly before it returns. That is the classic failure of LRU for cyclic access: a pool slightly too small performs almost as badly as none. Once all sessions fit, the hit rate jumps. The lesson applies beyond hybrid models. *Hit rate as a function of memory is not a smooth curve but has a cliff, and it pays to know on which side you are.*

### 16.4 Copy on write

A request that starts from a cached state will modify it. The state is therefore copied into a private slot first. KV needs no such copy, since old entries are never changed.

---

## 17. Unified Memory: One Arena for Everything

### 17.1 The sizing problem

A hybrid model needs a KV pool and a state pool. How large should each be? With long prompts, KV runs out first. With many short requests, state slots do. Any fixed split (`--mamba-full-memory-ratio`) is wrong for some traffic, and one pool sits idle while the other blocks admission.

### 17.2 The design

With `--enable-unified-memory`, all kinds share one byte buffer, the **arena**:

```
low addresses                                                     high addresses
| state slots → grows up |   window KV (floats)   | ← full KV grows down |
```

- **Bands.** Each kind occupies a contiguous band. The two at the ends grow toward the middle, and bands in between can be relocated.
- **Virtual IDs.** Requests and the tree store virtual page numbers. A table per band maps them to physical pages. A page can move without anyone rewriting request rows, just as an operating system moves physical memory below a page table.
- **Lazy compaction.** Freed pages leave holes, which are reused in place. Only when a band must grow and has no room are pages moved, by GPU copies that are ordered after every step that might still read them.
- **Concrete questions.** Free space is no longer one number. The scheduler asks "can the arena serve *this* demand of so many KV pages and so many state slots, given the best possible rearrangement?"

### 17.3 An example

An arena of 60 GB, states of 75 MB, KV of 24.6 KB per token.

- *Morning, short chats:* 300 requests with 2,000 tokens each and two slots per request need 600 states (45 GB) and 0.6 million tokens (15 GB). It fits exactly.
- *Afternoon, documents:* 20 requests with 100,000 tokens each need 40 states (3 GB) and 2 million tokens (49 GB). It fits.

With separate pools, a split of 45 to 15 GB serves the morning and holds only six of the afternoon's documents. A split of 5 to 55 serves the afternoon and only 33 of the morning's 300 chats. The arena serves both. During the change, state slots are freed, the band shrinks after compaction, and KV grows into the space, without a restart and without anyone choosing a ratio.

### 17.4 When to use it

It is made for hybrid models with changing traffic. For models with full attention only, there is nothing to share, and SGLang refuses the option at startup. Some features are not supported together with it yet, so check the documentation's compatibility table.

vLLM solves the same problem by forcing all kinds into pages of equal size (File 03 §12). The arena wastes less memory and needs more machinery.

---

## 18. HiCache: Three Levels

### 18.1 The hierarchy

GPU memory holds minutes of history. **HiCache** (`--enable-hicache`) adds two levels, named after CPU caches:

| Level | Medium | Shared? | Typical size |
|---|---|---|---|
| L1 | GPU memory | One instance | 50–500 GB |
| L2 | Host memory | One instance | 0.5–2 TB per node |
| L3 | A storage backend | All instances that point to it | 10 TB and more |

L2 belongs to a single instance, even if two run on the same host. Only L3 is shared.

### 18.2 One tree over two levels

The tree is extended rather than duplicated. A node records where its data is: on the GPU, on the host, or both. When the GPU copy is evicted and a host copy exists, the node stays in the tree. Matching returns two lengths, the part on the GPU and the part on the host behind it.

L3 is *not* mirrored in the tree, since other instances change it all the time. It is queried by page hash when needed.

### 18.3 Loading

For a host hit, KV is loaded to the GPU **layer by layer while prefill is running**. While layer `N` computes, layer `N + 1` is being copied. Since computing the new tokens of a layer usually takes longer than copying the cached ones, the load is hidden almost entirely.

---

## 19. HiCache: Prefetching and Writing

### 19.1 Prefetch from L3

When a request enters the queue, its uncached part is looked up in L3. If at least 256 tokens are found (the default threshold), a background thread copies them into host memory while the request waits. When the scheduler wants to admit it, what happens to an unfinished prefetch depends on the policy:

- `best_effort`: stop and use what has arrived. Lowest latency.
- `wait_complete`: wait for all of it. Highest hit rate.
- `timeout`: wait up to a limit that grows with the size, by default 1 second plus 0.25 seconds per 1,024 tokens. Recommended for production, with values adapted to your storage.

All tensor-parallel ranks must act on the *same* number of tokens, so they agree on the minimum through an all-reduce.

A timeline shows how the pieces fit. A request with 40,000 prompt tokens arrives. 5,000 are on the GPU, 10,000 on the host, and L3 has 20,000 more. Storage delivers 1 GB/s of useful KV per rank, 12,500 tokens per second at 80 KB per token.

| Time | What happens |
|---|---|
| 0 ms | Match: 5,000 tokens in L1, 10,000 in L2. The rest is looked up in L3: 20,000 found, prefetch starts |
| 0–300 ms | The request waits in the queue anyway. 3,750 tokens arrive |
| 300 ms | The scheduler could admit it. `best_effort` stops here: 18,750 cached, 21,250 to compute, 620 ms of prefill |
| 1,600 ms | `wait_complete` has everything: 35,000 cached, 5,000 to compute, 145 ms |

`best_effort` delivers the first token after 0.9 s, and `wait_complete` after 1.75 s. But the second uses a quarter of the GPU time. If the server is busy, those 475 ms of saved computation benefit everyone else. The `timeout` policy lets you choose a point in between. This example also shows what makes L3 attractive: *bandwidth*. At 10 GB/s per rank the prefetch would finish within 160 ms, and there would be nothing to decide.

### 19.2 Writing

| Policy | Copies to the next level | Trade |
|---|---|---|
| `write_through` | Immediately | Best hit rate, most traffic |
| `write_through_selective` | After a node has been hit more than a set number of times | Filters one-off content |
| `write_back` | Only on eviction | Least traffic; slower eviction |

For MLA models every rank holds the same latent cache, so only one writes.

### 19.3 Backends

Mooncake, 3FS, NIXL (which reaches file systems, GPUDirect Storage, and object stores), AIBrix KVCache, a simple file backend, and others. LMCache can replace HiCache as a whole. Custom backends implement a small abstract class.

---

## 20. When HiCache Pays Off

**Step 1: is there anything to gain?** Compare the hit rate you have with the one you could have. For conversations, the ideal is about `1 − 2/(T + 1)` for `T` turns (File 03 §21). If you measure 60% where 92% is possible, eviction or routing is costing you.

**Step 2: is loading faster than computing?** Per token, loading takes `KV bytes per rank / bandwidth`, and prefill takes `1 / throughput`:

| Model and layout | Load from host, 50 GB/s | Load from L3, 10 GB/s per GPU | Prefill |
|---|---|---|---|
| 70B dense, TP=4, 80 KB per token | 1.6 µs | 8 µs | 29 µs |
| 8B dense on one GPU, 128 KB per token | 2.6 µs | 13 µs | ~13 µs (H100), ~6 µs (B200) |
| MLA MoE, TP=8, 70 KB per token | 1.4 µs | 7 µs | ~15 µs |

Host memory wins everywhere. Remote storage wins for large models. For the 8B model it breaks even on an H100 and *loses* on a B200, where computing is cheaper than fetching.

**Step 3: how large?** The host level should be several times larger than the GPU pool. If it is smaller, it mostly holds copies of what the GPU has anyway, and the server warns about this. Size it from the working set, as in File 03 §17.4.

**A worked case.** 200 concurrent coding sessions with 50,000 tokens on average, on the 70B deployment. The working set is 10 million tokens, and the GPU pool holds 0.7 million. With L1 only, a session is almost always evicted before its next turn, and a turn costs a 50,000-token prefill, 1.5 seconds of the whole machine. With 1.6 TB of host memory for KV, holding 5 million tokens, about half the turns hit L2, and their cost falls to 80 ms of mostly hidden transfer. Prefill load is cut in half. With an L3 for the rest, nearly every turn hits.

---

## 21. Parallelism

**Tensor parallelism.** All ranks hold the same tree and make the same decisions independently. They receive the same requests in the same order and run the same deterministic code, so no synchronization is needed for matching and eviction. Anything non-deterministic, above all wall-clock time, must be handled with care. This is why aging is measured in processed tokens and why asynchronous transfers need an all-reduce before their result is used.

What happens when ranks disagree? Suppose rank 0 matched 640 tokens and rank 1 matched 704, because an eviction happened in a different order. Rank 0 now runs 64 more prompt tokens than rank 1 in the same step. The first all-reduce adds tensors of different shapes, or worse, equal shapes with different meaning. The result is a hang or garbage. For this reason every input to a decision must be identical on all ranks: requests are broadcast by rank 0, ties are broken by request ID and not by memory address, and time is measured by rank 0 or not at all. If you write a custom eviction or scheduling policy, this rule is the one to remember.

**Data parallelism.** Each DP rank has its own scheduler, pool, and tree. The dispatcher or router decides which one gets a request.

**DP attention** (`--attn-dp-size`). Within one TP group, each attention rank has its own tree. For MLA models this multiplies capacity, since the caches are no longer copies (File 05 §16). It also splits the prefix cache, which makes routing by prefix important even *within* one server.

---

## 22. The Router

`sgl-router`, written in Rust, places requests on servers or DP ranks. Its policies include random, round-robin, power-of-two-choices, consistent hashing, and **cache-aware**.

The cache-aware policy keeps an approximation of every worker's tree. In simple setups the router builds it from the requests it has sent, and with KV events enabled on the servers, it learns about actual insertions and evictions. A request goes to the worker with the longest match, unless that worker is overloaded.

`--affinity-mode balanced` defines "overloaded" in useful units: a worker's load is its uncached tokens waiting *plus the tokens this request would add there*. A worker with a complete match adds almost nothing, so it can be considerably busier than others and still win. If the measured hit rate falls after enabling balancing, the threshold is too tight.

**Balanced affinity by example.** Worker A holds 30,000 of a request's 32,000 tokens and has 24,000 uncached tokens waiting. Worker B holds nothing and has 2,000 waiting. A's score is `24,000 + 2,000 = 26,000`, and B's is `2,000 + 32,000 = 34,000`. A still wins, although its queue is twelve times longer. Only when A has more than 32,000 tokens waiting does B become the better choice. Measuring load by the *number of requests*, as ordinary balancers do, would have moved the request long before, and B would have computed 30,000 tokens for no reason.

**What a router is worth.** The hit rates that make RadixAttention worthwhile, 50% to 99% on the paper's benchmarks, assume that a request reaches the worker holding its prefix. With several workers and random routing, much of that is lost (File 05 §8.1). At eight or more replicas, the router's policy usually has more influence on cost than anything inside the engine.

---

## 23. With Disaggregation and Speculation

**Prefill–decode disaggregation.** The prefill worker's tree works as described. The decode worker receives KV that it did not compute. By default it has no tree, and the prefill side sends everything. With `--disaggregation-decode-enable-radix-cache`, the decode worker keeps finished conversations, and for the next turn only the *new* part has to be transferred. The prefill worker still needs the complete history, in its own tree or HiCache, to compute that part. Decode workers can also write generated tokens to L3, where the prefill side finds them for the next turn. Without this, every answer must be recomputed as a prompt.

**Speculative decoding.** Draft tokens occupy slots after the verified end of the sequence and are never inserted into the tree. If the draft model has its own KV cache, it uses the same slot indices, so one tree serves both models. EAGLE-type drafts need the token-pair keys of §10.

---

## 24. Structured Output: the Problem

Programs that consume model output need it to have a form: valid JSON, one of five labels, a well-formed function call. Asking politely in the prompt works most of the time, and "most of the time" is a poor contract for software.

**Constrained decoding** enforces the form during generation. Before each token is sampled, every token that would make the output invalid is masked: its logit is set to minus infinity. The model chooses freely among the rest.

The difficulty is scale and mismatch. Vocabularies have 100,000 to 250,000 entries, and the grammar talks about *characters* while the model produces *tokens*, which are arbitrary byte strings. A token such as `"},{"` crosses four grammar elements at once. A naive check of each token against the grammar at every step takes tens of milliseconds, longer than the model's own step.

---

## 25. From Regular Expressions to Pushdown Automata

### 25.1 Finite-state machines

A regular expression corresponds to a finite-state machine (FSM). Willard and Louf (arXiv 2307.09702), whose method is the basis of Outlines, observed that for each FSM state one can precompute which tokens are allowed: start in the state, feed the token's characters, and see whether the machine survives. At run time, constraining is a table lookup.

Its limits are two. Precomputation for a large schema can take seconds to minutes. And an FSM has no memory, so it cannot match nested brackets of arbitrary depth. Recursive JSON is out of reach.

### 25.2 Jumping ahead

SGLang's paper added a clever trick. In many states only *one* continuation is possible. After `{"na`, a schema with a single field `name` forces `me": "`. A **compressed FSM** merges such chains, and the engine appends the forced characters at once without asking the model. The paper measured a clear gain in throughput for JSON decoding.

Jump-forward decoding lost its importance later. It requires re-tokenization, since the model would have split the characters differently from the way they were appended, and it conflicts with asynchronous scheduling, where the next step is already running when the forced text is discovered. Speculative decoding gives a similar effect: drafts of forced text are nearly always accepted. The code of version 1.0 no longer contains a general jump-forward path.

### 25.3 Context-free grammars

JSON, programming languages, and tool-call formats are context-free. They need a **pushdown automaton** (PDA): an FSM plus a stack that remembers which structures are open. The set of allowed tokens then depends on the whole stack, and there are infinitely many stacks. The table of §25.1 cannot be computed. XGrammar found the way around this.

---

## 26. XGrammar

**XGrammar** (Dong et al., arXiv 2411.15100) comes from the MLC-AI community around CMU. It is a separate project, used by SGLang, vLLM, TensorRT-LLM, and others, and it is the default grammar backend in SGLang.

### 26.1 The key observation

For most tokens, the stack does not matter. Suppose the automaton is inside a JSON string. The token `hello` is allowed whatever encloses the string. The token `\n` is forbidden whatever encloses it. Only a token like `"}` depends on the context, since after the string closes, `}` is legal inside an object and illegal inside an array.

So for each *position in the grammar* (the top of the stack), tokens fall into three classes:

1. **always accepted**, by looking only at the current rule;
2. **always rejected**, in the same way;
3. **context-dependent**: the token completes the current rule and continues in whatever encloses it.

Classes 1 and 2 are computed once, at compile time. Class 3 is checked at run time against the real stack. For Llama-3.1 and a JSON grammar, the paper counts **1,134 context-dependent tokens out of 128,000**, less than 1%.

### 26.2 Making it small and fast

- **Adaptive storage.** For each position, only the smallest of three representations is stored: the accepted tokens, the rejected ones, or a bitmap. For the example above, memory falls from 160 MB to 0.46 MB.
- **Context expansion.** At compile time, XGrammar works out what *can* follow a rule in any of its parents. A token whose remainder fits none of these is rejected in advance, which shrinks class 3 further.
- **A persistent stack.** Ambiguous grammars need several parallel stacks, and checking a token means trying and undoing. Stacks are stored as a tree with shared parents, so that branching and rolling back only move a pointer. Rollback is also what speculative decoding needs, when a draft is rejected.
- **Parallel compilation**, and caching of compiled grammars and sub-grammars.

The paper reports up to 100× lower latency per token than earlier solutions for context-free grammars, and end-to-end serving with close to no overhead.

### 26.3 The stack at work

Take the output `[{"a":1` so far. The grammar's stack is *array → object → value → integer*. Consider three candidate tokens:

- `23`: digits continue an integer in any context. Class 1, taken from the precomputed mask.
- `abc`: letters never continue an integer, and nothing that can follow an integer starts with a letter. Class 2, rejected in advance.
- `}]`: the token ends the integer, so the check moves up the stack. The integer's parent is a value inside an object, where `}` is legal. This closes the object. Its parent is an array, where `]` is legal. The token is accepted. Had the output been `{"a":1`, the same token would have been rejected at the second character, since nothing would be left that `]` could close.

Only the third kind needs the stack, and the check stops at the first illegal byte. With around a hundred such tokens left after context expansion, the check takes microseconds. The precomputed mask supplies the other 127,900 answers.

### 26.4 The steps

```
JSON schema / regex / EBNF / structural tag
   → grammar in a normal form
   → byte-level pushdown automaton
   → token masks for every automaton position          (compile time, once per schema)
   → matcher with stack                               (one per request)
   → each step: look up mask, check ~1% of tokens, emit a bitmask
```

---

## 27. A Worked Example

Schema: `{"ok": boolean, "n": integer}`, both required, compact form. The vocabulary contains, among others, `{"`, `ok`, `":`, `true`, `false`, `,"`, `n`, `1`, `42`, `}`, and `true,"`.

| Output so far | Position in the grammar | Allowed tokens (selection) |
|---|---|---|
| *(empty)* | start of object | `{`, `{"` |
| `{"` | first key | `ok`, `o` |
| `{"ok` | end of key | `"`, `":` |
| `{"ok":` | boolean value | `true`, `false`, `t`, `f`, `true,"` |
| `{"ok":true` | after the first value | `,`, `,"` |
| `{"ok":true,"n":` | integer | `1`, `42`, `-`, … |
| `{"ok":true,"n":42` | inside the integer | digits, `}` |
| `{"ok":true,"n":42}` | done | end-of-sequence only |

Three things to notice. In rows 2 and 3, the model has no real choice, and the answer costs a full model step anyway. The token `true,"` in row 4 crosses three grammar elements, and it is allowed because the automaton works on bytes and knows what follows. In row 7, both "more digits" and "close" are legal. The grammar guarantees that the number is an integer, and only the model decides whether it is the *right* integer.

---

## 28. Grammars in the Runtime

**Compilation is asynchronous.** A request with a new schema enters a grammar queue, where a thread pool compiles it. Other requests continue. The compiled result is cached by schema, so the cost is paid once. Common schemas take a few milliseconds, very large ones hundreds.

**Mask computation overlaps with the GPU.** While the GPU runs the forward pass, the CPU advances each matcher with the last token and fills a bitmask per request. The masks are copied to the GPU and applied in one operation to the whole batch, in which every request may have a different grammar or none.

A bitmask for 128,000 tokens has 16 KB. For 200 requests that is 3.2 MB per step, copied over PCIe in about 60 microseconds, so the transfer is not a problem. Filling the masks is: at 20 to 50 microseconds each on one core, 200 masks take 4 to 10 ms. Both XGrammar and the engines therefore use several threads for a batch.

**Interaction with the overlap scheduler.** The mask for step N+1 needs the token of step N. SGLang launches the forward pass first and delays only the *sampling* until the masks are ready. On large models this is invisible. On a small model with a step of 5 ms and a batch with 200 constrained requests, mask computation can dominate. The number of constrained requests per batch, not the vocabulary, is then what costs time.

**Reasoning models** first think in free text. The grammar must stay inactive until the end-of-thinking token. A wrapper around the grammar backend handles this when a reasoning parser is configured. If it is missing, the schema is applied to the thinking phase, and the model is forced to begin its thoughts with `{`.

**Tool calls** use *structural tags*: free text until a trigger such as `<tool_call>` appears, then a schema for the arguments, then free text again. With several tools, the function name selects the schema.

**Speculative decoding.** Each draft position needs its own mask. The matcher advances along the draft, produces a mask per position, and rolls back to the accepted point.

---

## 29. Backends Compared

| | XGrammar | llguidance | Outlines |
|---|---|---|---|
| Method | PDA with precomputed masks | Lexer plus Earley parser, masks on the fly | FSM with precomputed masks |
| Startup per schema | Milliseconds to hundreds of ms | Almost none | Seconds for large schemas |
| Cost per mask | Very low | Low, around 50 µs on average according to its authors | Very low |
| Recursion | Yes | Yes | No |
| Good for | Repeated schemas, high throughput | Many different schemas, each used once | Regular expressions |

Select with `--grammar-backend`. The default is `xgrammar`. If your users bring their own schemas with every request, measure *compile* time in your tests and not only decoding speed, since the ranking may change.

---

## 30. Practical Advice for Schemas

- **Put reasoning before the answer.** Fields are generated in schema order. `{"answer": …, "explanation": …}` forces the model to answer before it has thought. Reverse the order, or let a reasoning model think first.
- **Describe the format in the prompt too.** The mask removes invalid tokens and does not tell the model what you want. Forced into an unexpected form, a model gives low-probability answers. A study titled *Let Me Speak Freely?* (arXiv 2408.02442) found that strict formats can reduce reasoning performance.
- **Limit what can run away.** Unbounded strings and arrays let a confused model continue to `max_tokens`, and the result is truncated and invalid JSON. Use `maxLength` and `maxItems` where they are supported.
- **Check for truncation.** `finish_reason: "length"` means that the output is incomplete, whatever the grammar promised.
- **Keep schemas stable.** A timestamp or a random key order in the schema makes every request compile a new grammar.
- **Prefer enumerations to patterns** for small sets of values.

---

## 31. The Frontend Language

### 31.1 The idea

SGLang's name refers to a language embedded in Python for programs that call a model several times:

```python
import sglang as sgl

@sgl.function
def review(s, essay):
    s += sgl.system("You are a careful editor.")
    s += sgl.user("Essay:\n" + essay)
    forks = s.fork(3)
    for f, topic in zip(forks, ["clarity", "evidence", "originality"]):
        f += sgl.user(f"Judge the {topic} in one paragraph.")
        f += sgl.assistant(sgl.gen("judgment", max_tokens=200))
    s += sgl.user("Combine these judgments:\n" +
                  "\n".join(f["judgment"] for f in forks))
    s += sgl.assistant(sgl.gen("summary") + "\nGrade: " +
                       sgl.select("grade", choices=["A", "B", "C", "D"]))
```

| Primitive | Meaning |
|---|---|
| `gen(name, …)` | Generate text, optionally with `regex`, `json_schema`, or `choices` |
| `select(name, choices)` | Choose the most probable option by comparing likelihoods |
| `fork(n)` | Create `n` parallel copies of the state |
| `system`, `user`, `assistant` | Chat roles |
| `image`, `video` | Media inputs |

### 31.2 How it runs

An interpreter treats the prompt state as a stream. `gen` submits a request and returns at once, and the Python code blocks only when it *reads* a result. Forks therefore run in parallel without any async code. The runtime receives the three judgments together, finds the shared essay in the radix tree, and computes it once.

`select` does not generate freely and then compare strings. It computes the probability of each choice given the prefix, reusing the KV of the prefix for all of them.

### 31.3 Where it stands today

The language still ships in `sglang/lang/` and works with local servers and with several commercial APIs. Its role has changed. Most applications now use the OpenAI-compatible API through agent frameworks, and the *runtime* took over what the language used to provide: it finds shared prefixes without being told, and batches whatever arrives. The original insight survived the interface. Programs are trees of calls, and an engine should exploit that.

---

## 32. Program Patterns and Their Sharing

| Pattern | Tree shape | Shared part | Typical hit rate |
|---|---|---|---|
| Few-shot evaluation | One trunk, thousands of leaves | Examples | 80–99% |
| Multi-turn chat | Long chains from a common root | System prompt, own history | 60–90% |
| Coding agent | Very long chains with short steps | Everything but the last step | 90–98% |
| Tree of thought | A real tree, branching at each level | All ancestors | 60–90% |
| Self-consistency (`n` samples) | One node, `n` leaves | The whole prompt | `(n−1)/n` of prompt tokens |
| RAG, instructions first | Trunk, then documents | Instructions; frequent first documents | 10–60% |
| RAG, documents in random order | Bush at depth one | Instructions only | 5–20% |

The last two rows contain the most practical lesson. Prefix caching rewards *order*. Retrieval that returns the same five documents in a different order each time gives five different prefixes. Sorting documents by a stable key instead of by score, or putting frequently retrieved ones first, can multiply the hit rate. Test whether answer quality suffers, since some models pay more attention to certain positions.

---

## 33. Two Worked Estimates

### 33.1 Tree of thought

A search with branching factor 3 and depth 4 over a 3,000-token problem statement. Each thought has 150 tokens. The number of model calls is `3 + 9 + 27 + 81 = 120`.

```
Prompt tokens sent:     Σ over levels d of 3^d · (3,000 + (d−1)·150)
                        = 3·3,000 + 9·3,150 + 27·3,300 + 81·3,450  = 406,000
Computed with caching:  3,000 + short instructions per call        ≈   7,000
Output tokens:          120 · 150                                  =  18,000
```

Without caching, the job would be 96% prefill. With it, prefill nearly vanishes, and the time is determined by decoding, which runs in batches of up to 81. The thoughts themselves are in the cache as output of the parent calls and need not be computed again.

### 33.2 RAG

10,000 questions per day over 500 documents of 2,000 tokens. Each prompt has 800 tokens of instructions and 3 documents. Popularity is skewed: the top 20 documents appear in half of all first positions.

- *Instructions only:* `800 / 6,800 = 12%` hit rate.
- *First document popular (50% of cases):* adds `0.5 · 2,000 / 6,800 = 15%`.
- *Second document also matches:* requires the same first *and* second, perhaps 10% of cases, 3%.

Total: about 30%, which reduces prefill by the same amount. The documents themselves are repeated far more often than this. The cache cannot use the repetition, because KV at position 5,000 is not valid at position 800. Methods that reuse KV of documents in the middle of a prompt exist in research, and they give up exactness (File 15).

---

## 34. Radix Tree or Hash Table?

| Question | Radix tree (SGLang) | Block hashes (vLLM) |
|---|---|---|
| Longest prefix | One walk | One probe per block |
| Memory for metadata | Per divergence | Per block |
| Duplicate content | Removed at insertion | Tolerated until the request ends |
| Order requests by shared prefix | Natural | Needs extra lookups |
| Evict or protect a whole branch | Natural | Not expressible |
| Hybrid models | Components on nodes | Separate groups, intersected |
| Share with external systems | Needs page hashes as well | The same key everywhere |
| Concurrency and code | Structure to maintain, splits, locks | A dictionary and a list |

**The same event in both designs.** A server holds 5,000 conversations with a common 2,048-token system prompt and 6,000 tokens of history each. Memory pressure requires 20,000 tokens.

- *vLLM:* the free queue is ordered by the time blocks were released, with tail blocks of each request first. The engine pops 313 blocks from the front. They come from the longest-idle conversations: three of them lose everything except the shared blocks, whose reference count or recent use keeps them at the back.
- *SGLang:* the leaves are the last turns of all idle conversations. The oldest leaf goes, then its parent, which is the turn before, if that is now the oldest leaf, and so on. After about 20,000 tokens, again three or four of the oldest conversations have disappeared, and the system prompt is untouched, because it is an inner node with thousands of children.

The outcome is nearly identical. The difference appears when you want something *else*. "Evict the answer but keep the prompt", "protect everything that belongs to session 42", or "drop the subtree of a retired adapter" are single operations on a tree. On a hash table, each needs a search or additional bookkeeping.

SGLang computes chained page hashes for L3 and events, and vLLM adds features such as cache-aware admission windows. The two designs borrow from each other. For the hit rate of ordinary chat traffic, the data structure hardly matters. Memory size, page size, routing, and eviction order do.

---

## 35. Overhead

- **Per request:** one match, one or two insertions, and lock changes, together a few hundred microseconds for typical lengths in Python and less in the Rust core. In the paper's measurements, managing the tree took **less than 0.3%** of total time, which is why caching is on by default.
- **Per step:** nothing for running requests.
- **Memory:** a node costs roughly a kilobyte including Python overhead, plus 8 bytes per token for indices. A tree with 100,000 nodes and 10 million tokens needs under 200 MB of host memory.
- **When it hurts:** very high request rates with short prompts and no sharing. If your traffic has no common prefixes at all, `--disable-radix-cache` saves a little CPU time. It also saves the state-checkpoint slots on hybrid models, which can matter more.

---

## 36. Observability

| Signal | Meaning |
|---|---|
| `sglang:cache_hit_rate` | Share of prompt tokens found in the cache |
| `sglang:token_usage` | Share of the KV pool in use by running requests |
| `sglang:full_token_usage`, `sglang:window_token_usage`, state usage | The same per component on hybrid models |
| `sglang:num_running_reqs`, `sglang:num_queue_reqs` | Load |
| `sglang:uncached_prompt_tokens_histogram` | How much each request really computes |
| `sglang:storage_prefetch_hit_tokens_total`, `sglang:hicache_backup_tokens_total` | L3 benefit and write traffic |
| `cached_tokens` in the response | Hit for one request (with `--enable-cache-report`) |
| Log line `Prefill batch … #new-token, #cached-token` | Hit per batch |

Enable the endpoint with `--enable-metrics`. The hit rate of one worker says little if the router is bad, so compare workers with each other and with the ideal value from §20.

---

## 37. Tuning

1. **Measure first.** What is the hit rate, and what could it be?
2. **Fix the prompts.** Stable content first (File 07 §4.1). This costs nothing and often gives the largest gain.
3. **Fix the routing.** Several workers need `cache_aware` or sessions.
4. **Give the pool memory.** Raise `--mem-fraction-static` until about 5 to 8 GB remain free after startup, and use an FP8 KV cache.
5. **Add HiCache** if the working set exceeds GPU memory and §20 says that loading pays.
6. **Then consider policies.** `lpm` for batch jobs with heavy sharing, `uniboost` for mixed prompt sizes, session caching for agents with long tool calls, `tlru` for strict tail targets.
7. **For hybrid models,** watch both pools, and consider unified memory.

---

### 37.1 A tuning session (illustrative)

A team serves a coding agent on two 8-GPU servers with a 70B model, two workers per server. The P95 of TTFT is 6 seconds, and the target is 2.

1. *Measure.* `cache_hit_rate` is 0.41. Sessions have 25 turns on average, so about 0.92 is possible.
2. *Prompts.* Two consecutive prompts of one session are compared token by token. They differ at position 212: the system prompt contains the current time to the second. After moving it to the last message, the hit rate is 0.58.
3. *Routing.* The load balancer is round-robin over four workers. With `sgl-router` and `cache_aware`, the hit rate rises to 0.79, and P95 falls to 2.9 s.
4. *Memory.* `available_gpu_mem` in the startup log shows 14 GB unused. `--mem-fraction-static` goes from 0.82 to 0.90, and the KV cache to FP8. The pool more than doubles. Hit rate 0.86, P95 2.2 s.
5. *Pauses.* The remaining misses are sessions that waited more than three minutes, usually for a test run. HiCache with `--hicache-ratio 4` keeps them on the host. Hit rate 0.91, P95 1.4 s.

Prefill work fell from 59% of all prompt tokens to 9%, a factor of more than six, without a new GPU. The first step cost one line in the application. The order of the steps is typical: *prompt, routing, memory, tiers, policies.*

---

## 38. Pitfalls and Correctness

**Weights changed, cache kept.** After a weight update, all cached KV is stale. Call `/flush_cache`, or use the update API, which does it for you. Flushing works only when nothing is running.

**Hit rate drops to zero after an upgrade.** The chat template or tokenizer changed, so the same conversation produces different tokens. For L3, the same happens after changing page size, KV dtype, or TP layout, since these are part of the key.

**Answers differ slightly with caching on.** The shape of a prefill batch affects rounding. This is normal in small amounts. SGLang has a deterministic mode with batch-invariant kernels for cases that require exact equality.

**Memory seems to leak.** `token_usage` excludes evictable cache. If it stays high with no running requests, look for sessions left open or streaming inputs that never finish.

**Partial pages.** The tokens after the last full page of a prompt are recomputed for every follow-up. With 128-token pages and very short turns, this is a visible share of the work.

**One tenant floods the cache.** A batch job with 100,000 unrelated documents pushes out everyone's conversations. LRU cannot tell the difference. Give the job its own worker, run it with low priority under the `priority` eviction policy, or use `slru`, which protects content that has been hit before.

**Cancelled requests.** When a client disconnects during prefill, the finished chunks remain valid and can go into the tree. When it disconnects during decoding, the generated tokens can as well. A user who presses "stop" and rephrases the question therefore still benefits from the cache.

**Retraction.** If memory runs out during decoding, SGLang withdraws requests (its word for preemption) and puts them back into the queue. Their KV stays in the tree as long as it can, so a quick return is cheap. Frequent retraction means that admission is too optimistic: raise `--schedule-conservativeness`.

---

## 39. Configuration Reference

| Option | Default | Notes |
|---|---|---|
| `--page-size` | Chosen for the backend | Larger for some kernels and for storage |
| `--schedule-policy` | `fcfs` | §11.3 |
| `--schedule-conservativeness` | 1.0 | Higher means fewer retractions |
| `--radix-eviction-policy` | `lru` | §13; parameters through `--radix-eviction-policy-config` |
| `--disable-radix-cache` | off | |
| `--radix-cache-backend` | automatic | Python or Rust tree |
| `--enable-session-radix-cache` | off | With `session_id` in requests |
| `--hybrid-cache-checkpoints-level` | 2 | Hybrid models |
| `--mamba-full-memory-ratio` | by model | State pool against KV pool |
| `--enable-unified-memory` | off | One arena, hybrid models only |
| `--enable-hicache` | off | L2 |
| `--hicache-ratio`, `--hicache-size` | automatic | Host size; `size` is in GB *per rank* |
| `--hicache-write-policy` | see §19.2 | |
| `--hicache-storage-backend` | none | L3 |
| `--hicache-storage-prefetch-policy` | see §19.1 | `timeout` for production |
| `--grammar-backend` | `xgrammar` | |

---

## 40. Frequently Asked Questions

**Do I have to use the frontend language to benefit from RadixAttention?** No. Every request to any API goes through the tree.

**Does it help with a single user?** Yes, across turns and across retries.

**Can two different models share a cache?** No. KV is specific to weights, dtype, and layout.

**Is a longer common prefix always better?** For cost, yes. For quality, a bloated system prompt still costs decode time, since every step reads its KV.

**What happens with `n = 8`?** Eight requests, one prompt computation, and seven hits, with the last page computed for each.

**Why is my second request slower than expected although it hit?** Look at queue time, and at the size of the uncached remainder, which includes a partial page.

**Can I pin a system prompt?** Not permanently. If it is used regularly, LRU keeps it. Otherwise give its requests a high priority with the `priority` eviction policy, keep a session open, or send a small request from time to time.

**How do I benchmark without the cache distorting the result?** Decide first what you want to know. For raw prefill speed, use random prompts, or start with `--disable-radix-cache`. For realistic performance, replay real traffic and keep the cache on, but call `/flush_cache` between runs, so that the second run does not profit from the first. A benchmark that sends the same synthetic prompts twice measures nothing but the cache, and reports a time to first token that no user will ever see.

**Which is better for agents, SGLang or vLLM?** Both cache well. SGLang has more policies for sessions and tail latency and an integrated storage hierarchy. vLLM has a wider choice of connectors and a simpler core. Test with recorded agent traffic, *including the pauses between turns*, because those decide which content survives.

**Does a cache hit change the answer?** Mathematically no, since the KV of the prefix is the same. In practice, tiny rounding differences are possible, because the remaining tokens are computed in a batch of a different shape (File 10 §24). If answers differ in *meaning* between hit and miss, something is wrong: a missing salt or adapter key, a stale cache after a weight update, or damaged data in external storage. Disable the levels one after the other to find the culprit.


---

## 41. Results and History

The paper evaluates agent, reasoning, few-shot, and retrieval workloads and reports **up to 6.4× higher throughput** and up to 3.7× lower latency than the systems of the time. Hit rates ranged from 50% to 99%, and cache-aware scheduling reached on average 96% of the optimal hit rate. In production at Chatbot Arena, a single worker per model saw hit rates of 52.4% for LLaVA-Next-34B and 74.1% for Vicuna-33B, and time to first token fell by a factor of 1.7 on average.

Keep the conditions in mind when you quote these numbers. The baselines had no automatic prefix caching at all. Today every serious engine has it, and a current vLLM would close most of that gap on the same workloads. What remains unique to the paper is the idea that sharing should be automatic, and it has won everywhere, including in the price lists of commercial APIs.

Milestones since then: XGrammar integration and the overlap scheduler (late 2024), HiCache (2025), tree variants for sliding-window and recurrent models (2025), the unified tree, session caching, and unified memory (2026), and version 1.0 (1 December 2026).

---

## 42. Key Takeaways

1. **The tree is the workload.** Its shape shows what is shared, and that knowledge serves lookup, order, eviction, and routing.
2. **Leaves only, least recently used.** Two simple rules keep shared prefixes alive.
3. **Slots have one owner.** Free list, request, or tree. Everything else is moving them correctly.
4. **The default order is first come, first served.** Cache-aware order is a throughput tool with a fairness cost.
5. **Hybrid models change the rules.** Reuse needs checkpoints, and the scarcest component decides.
6. **HiCache extends the same tree** to host memory and storage. Compute the break-even before you deploy it.
7. **Constrained decoding is cheap** because almost all tokens can be classified in advance. Compiling the schema and designing it well are what remain.
8. **With many replicas, the router decides the hit rate.** Choose and tune it with the same care as the engine.

---

## 43. Source Pointers

- **Papers:** SGLang (arXiv 2312.07104), XGrammar (arXiv 2411.15100), Outlines' method (arXiv 2307.09702), T-LRU (arXiv 2510.15152), Marconi for hybrid models (arXiv 2411.19379).
- **Tree and pools:** `srt/mem_cache/radix_cache.py`, `unified_radix_cache.py`, `unified_cache/`, `evict_policy.py`, `allocator/`, `kv/` (unified memory); start with `mem_cache/README.md`.
- **HiCache:** `srt/managers/cache_controller.py`, `srt/mem_cache/hicache_storage.py`, `storage/`.
- **Scheduling:** `srt/managers/schedule_policies/`.
- **Grammars:** `srt/constrained/`. **Language:** `sglang/lang/`. **Router:** `sgl-router/`.
- **Documentation:** docs.sglang.io, pages on radix eviction policies, session cache, hybrid checkpoints, unified memory, HiCache design, structured outputs.
- **In this database:** File 03 for vLLM's cache, File 09 for the runtime around this one, File 13 for long context, File 15 for disaggregation.
