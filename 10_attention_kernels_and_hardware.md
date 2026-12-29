# Attention Kernels, GPU Optimization, and Hardware Backends

> **Audience & scope:** A PRIMARY reference on the lowest software layer: what the kernels of an inference engine compute, which hardware resource limits each of them, how the best implementations work, and how vLLM and SGLang choose between them. Covers attention (dense, MLA, sparse, recurrent), matrix multiplication (dense, quantized, MoE), communication and sampling kernels, programming models, AMD, numerics, and profiling.
>
> **Checked against:** vLLM 0.36.0 and SGLang 1.0.1 source, the FlashAttention papers 1 to 4, the FlashInfer paper, the FlashMLA and DeepGEMM repositories, NVIDIA's Hopper architecture description, and AMD's ROCm specification tables. Last revised 2026-12-29.

---

## Table of Contents

- 1. How a GPU Executes a Kernel
- 2. The Memory Hierarchy
- 3. Rooflines Inside the Chip
- 4. The I/O Problem of Attention
- 5. FlashAttention
- 6. FlashAttention-2: Better Division of Labour
- 7. FlashAttention-3: Asynchrony on Hopper
- 8. FlashAttention-4: When Matrix Units Are No Longer the Limit
- 9. Decoding Is a Different Problem
- 10. Finding the Keys: Paged Caches and Ragged Batches
- 11. FlashInfer
- 12. Kernels for Multi-Head Latent Attention
- 13. Kernels for Sparse Attention
- 14. Kernels for Recurrent Layers
- 15. Reading a Compressed KV Cache
- 16. Matrix Multiplication for Linear Layers
- 17. Mixture-of-Experts Kernels
- 18. Fusing the Small Operations
- 19. Communication Kernels
- 20. Sampling Kernels
- 21. How Kernels Are Written
- 22. Tuning and Compile Caches
- 23. AMD GPUs
- 24. Numerics and Determinism
- 25. How the Engines Choose
- 26. One Layer, Kernel by Kernel
- 27. Profiling
- 28. Measuring Kernels Correctly
- 29. Choosing Hardware With Kernels in Mind
- 30. Common Problems
- 31. Frequently Asked Questions
- 32. Key Takeaways
- 33. Source Pointers

---

## 1. How a GPU Executes a Kernel

A **kernel** is a function that runs on the GPU in many parallel instances. The vocabulary, from small to large:

| Term | Meaning | Size |
|---|---|---|
| Thread | One instruction stream with private registers | up to 255 registers of 32 bits |
| Warp | 32 threads that execute together | |
| Warp group | 4 warps, the unit for matrix instructions on Hopper and later | 128 threads |
| Thread block (CTA) | Threads that share fast on-chip memory | 1 to 1,024 threads |
| Cluster | Several thread blocks on neighbouring processors | 2 or more blocks |
| Grid | All thread blocks of a launch | thousands |

Thread blocks run on **streaming multiprocessors** (SMs). An H100 has 132 of them, and a B200 has 148. Each contains tensor cores for matrix multiplication, ordinary arithmetic units, a register file, and shared memory.

The programmer decides three things: how to divide the problem into thread blocks, how to divide each block's part into tiles, and in which order to load, compute, and store. *Nearly all performance differences between kernels for the same mathematical operation come from these three decisions.*

---

## 2. The Memory Hierarchy

| Level | A100 | H100 | B200 | Shared by |
|---|---|---|---|---|
| Registers | 256 KB per SM | 256 KB per SM | 256 KB per SM | one thread each |
| Tensor memory | none | none | 256 KB per SM | thread block |
| Shared memory (SMEM) | up to 164 KB per SM | up to 228 KB per SM | similar to H100 | thread block |
| L2 cache | 40 MB | 50 MB | – | whole GPU |
| Device memory (HBM) | 80 GB, 2.0 TB/s | 80 GB, 3.35 TB/s | 180–192 GB, 8 TB/s | whole GPU |

Two ratios explain most kernel designs.

**HBM against SMEM.** Each SM reads 128 bytes per clock cycle from its shared memory. For the 132 SMs of an H100 at 1.83 GHz, this gives 31 TB/s, nine times the HBM bandwidth. Data that is needed more than once should be kept on the chip.

**SMEM against tensor cores.** The matrix units of an H100 perform 4,096 BF16 operations per clock and SM. Fed by 128 bytes, or 64 BF16 numbers, per clock, each number loaded from SMEM must be used in 64 operations. Tiles must therefore be large enough that every element is reused often.

---

## 3. Rooflines Inside the Chip

File 01 introduced the roofline with two limits, arithmetic and HBM. Inside a kernel there are more. A useful method, taken from the FlashAttention-4 paper (arXiv 2603.05451), is to count *cycles per resource* for one tile.

An attention tile with `M` queries, `N` keys, and head dimension `d` needs

```
matrix work:    two products, QKᵀ and PV          4·M·N·d operations
exponentials:   one per score                       M·N operations
SMEM reads:     operands of both products           about 3·M·N·d / 64 bytes, for tiles of 128
```

For `M = N = d = 128`:

| Resource | H100 per clock and SM | Cycles | B200 per clock and SM | Cycles |
|---|---|---|---|---|
| Tensor cores (BF16) | 4,096 operations | 2,048 | 8,192 operations | 1,024 |
| Exponential unit | 16 operations | 1,024 | 16 operations | 1,024 |
| SMEM reads | 128 bytes | more than 768, since smaller tiles reload operands | 128 bytes | 768 |

On Hopper, the matrix units are clearly the slowest. If everything else overlaps with them, the kernel runs at full speed. On Blackwell, matrix units became twice as fast, while exponentials and SMEM did not. *Computing the softmax now takes as long as the matrix multiplication.* This **asymmetric scaling** is the central fact of kernel design in 2025 and 2026. It appears again with FP8 and FP4, where matrix units become two and four times faster still.

With low precision, the picture becomes extreme. For the same tile on a B200:

| | BF16 | FP8 | FP4 |
|---|---|---|---|
| Tensor cores | 1,024 cycles | 512 | 256 |
| Exponentials | 1,024 | 1,024 | 1,024 |
| SMEM reads | 768 | 384 | 192 |

In FP4, attention would spend 75% of the time waiting for the softmax if nothing were done. This is why FP4 is used for linear layers, which have no exponentials, and attention stays at BF16 or FP8 in most systems. Emulating exponentials on other units (§8) changes the balance, but not by a factor of four.

NVIDIA reacted: B300 and GB300 double the throughput of the exponential unit.

---

## 4. The I/O Problem of Attention

The formula `softmax(QKᵀ/√d)·V` suggests three steps: compute a score matrix `S` of size `n × n`, normalize it to `P`, and multiply by `V`. If the steps are separate kernels, `S` and `P` are written to HBM and read again.

For `n = 8,192` and one head with `d = 128` in FP16:

```
Q, K, V, output:   4 · 8,192 · 128 · 2 bytes    =   8 MB
S and P:           2 · 8,192² · 2 bytes         = 268 MB, each written and read
```

97% of the traffic concerns intermediate results that nobody needs. This is the inefficiency that FlashAttention removed. At `n = 131,072`, `S` alone would need 34 GB per head, so the naive method is not merely slow but impossible.

**A second kind of waste.** Even without `S` and `P`, separate kernels for score, mask, softmax, dropout, and product would each be launched, scheduled, and synchronized. For one decode token with a context of 1,000, the useful work lasts a few microseconds, comparable to the launch itself. Fusing the steps into one kernel is therefore worthwhile at both ends: for long sequences because of traffic, and for short ones because of overhead.

---

## 5. FlashAttention

### 5.1 Tiling

FlashAttention (Dao et al., arXiv 2205.14135) computes the output for one tile of queries completely before moving on. It holds the query tile in SMEM, streams the key and value tiles past it, and never writes a score to HBM.

### 5.2 Online softmax

The softmax needs the maximum and the sum of a whole row, but only a part of the row is visible at a time. The solution is to keep running statistics and to correct earlier results:

```
for each key/value tile:
    s      = q · Kᵀ_tile / √d
    m_new  = max(m, max(s))
    c      = exp(m − m_new)                 # correction for a new maximum
    l      = c·l + Σ exp(s − m_new)
    o      = c·o + exp(s − m_new) · V_tile
    m      = m_new
output = o / l
```

**By hand.** One query, four keys with scores `[1, 3, 2, 5]`, tiles of two.

*Tile 1,* scores `[1, 3]`: `m = 3`, exponentials `[0.135, 1]`, `l = 1.135`, `o = 0.135·v₁ + v₂`.

*Tile 2,* scores `[2, 5]`: `m_new = 5`, `c = e⁻² = 0.135`, exponentials `[0.050, 1]`.

```
l = 0.135·1.135 + 1.050           = 1.203
o = 0.135·(0.135·v₁ + v₂) + 0.050·v₃ + v₄
```

*Result:* weights `[0.015, 0.113, 0.041, 0.831]`, which is exactly `softmax([1, 3, 2, 5])`. The method is not an approximation, although rounding differs slightly from the naive order.

### 5.3 The I/O bound

With an on-chip memory of `M` elements, the paper proves

```
standard attention:   Θ(n·d + n²)      accesses to HBM
FlashAttention:       Θ(n²·d² / M)
```

and that no exact algorithm can do better for all values of `M`. For `d = 128` and `M = 100,000`, `d²/M = 0.16`: about six times fewer accesses than `n²`. The paper measured up to nine times fewer.

A correction of a common mistake, which also appeared in an earlier version of this file: the bound contains `d²`, not `d`, and it does *not* make attention linear in `n`. Traffic is still quadratic with a small constant, because each query tile must see all keys once. What is linear is the *memory requirement*, and that is what made long contexts possible.

---

## 6. FlashAttention-2: Better Division of Labour

The first version reached only 25 to 40% of the theoretical speed of an A100. FlashAttention-2 (arXiv 2307.08691) reached 50 to 73% through reorganization alone:

- **Fewer slow operations.** The correction of `o` requires ordinary arithmetic, which is 16 times slower than tensor cores on an A100. The division by `l` happens only once at the end.
- **Parallelism over queries.** Each thread block handles its own query tiles. Earlier, there was one block per head, which left most of the GPU idle for long sequences with few heads.
- **Better distribution within a block.** Warps split the queries and not the keys. They then need not combine partial results through SMEM.
- **Skipping.** In causal attention, tiles above the diagonal contribute nothing and are not computed, which saves almost half.

---

## 7. FlashAttention-3: Asynchrony on Hopper

Hopper added hardware that can work *in the background*:

- The **Tensor Memory Accelerator** (TMA) copies a multidimensional tile from HBM to SMEM after a single instruction.
- **Warp-group matrix instructions** (WGMMA) start a matrix product and return immediately.

FlashAttention-3 uses both.

**Warp specialization.** One warp group only issues copies (the *producer*). The others only compute (the *consumers*). They exchange "buffer full" and "buffer empty" signals. Neither waits for the other as long as a filled buffer is available.

*Why this helps, in numbers.* Suppose loading a key/value tile takes 900 cycles with latency, and computing on it takes 1,000. One after the other, that is 1,900 cycles per tile, and the tensor cores are busy for at most 53% of the time. With two buffers and a producer that works ahead, the slower of the two determines the pace: 1,000 cycles, and close to 100%. The same argument, at other scales, stands behind the overlap scheduler (File 09 §7) and dual-batch overlap (File 05 §13).

**Pipelining within the consumers.** With two consumer groups, one computes a softmax while the other's matrix product is running. Then they swap. The slow exponential unit works behind the matrix units instead of after them.

**FP8 with incoherent processing.** FP8 has few bits, and outliers ruin the precision. Q and K are multiplied by the same random orthogonal matrix, which spreads outliers over all dimensions and leaves `QKᵀ` unchanged. According to the authors, the error is 2.6 times smaller.

The results on an H100: 1.5 to 2 times the speed of FlashAttention-2, up to **740 TFLOPS** in FP16 (75% of the peak), and close to 1.2 PFLOPS with FP8.

---

## 8. FlashAttention-4: When Matrix Units Are No Longer the Limit

On Blackwell, §3 predicted that exponentials and SMEM traffic limit the speed. FlashAttention-4 (arXiv 2603.05451) responds in four ways.

**1. Larger tiles in tensor memory.** Blackwell's matrix instructions write to a new on-chip memory of 256 KB per SM and not to registers. An accumulator tile measures 128 × 128 and no longer 64 × 128. Two thread blocks on neighbouring SMs can cooperate on one product, so that each needs to load only half of an operand.

**2. Exponentials by polynomial.** `2^x` is split into `2^⌊x⌋`, which only changes the exponent bits, and `2^(x−⌊x⌋)`, which a polynomial of degree 3 approximates using ordinary multiply-add units. The result agrees with the hardware instruction to within one BF16 step for 99% of inputs. Because registers are scarce, only 10 to 25% of the values take this path. The two units share the work.

**3. Conditional rescaling.** The correction factor `c` matters only if the maximum rises noticeably. In most tiles it does not, and the rescaling step is skipped.

**4. A separate correction group.** Rescaling happens in its own warp group, outside the critical path.

The kernel reaches up to **1,613 TFLOPS** in BF16 on a B200, 71% of the peak, and is 1.1 to 1.3 times faster than NVIDIA's cuDNN 9.13. (Newer cuDNN versions have adopted similar techniques.) Compiled from Python through CuTe DSL, a kernel builds in 2.5 seconds instead of 55.

**The sequence of the four versions tells one story:** first HBM was the bottleneck, then the division of work, then waiting, and then the *non-matrix* units. Each time, hardware removed one limit and exposed the next.

---

## 9. Decoding Is a Different Problem

Everything so far concerned many queries at once: training and prefill. In decoding, each sequence has *one* query token and thousands of keys.

### 9.1 Which resource limits?

Take one KV head of dimension `d`, shared by `g` query heads, with `q` query tokens per step. For each cached token, the kernel reads K and V once and uses them `g·q` times:

```
bytes read:       2·d·(bytes per element)
operations:       4·d·g·q
intensity:        2·g·q / (bytes per element)      FLOP/byte
```

| Case | `g·q` | BF16 KV | FP8 KV |
|---|---|---|---|
| Multi-head attention, 1 token | 1 | 1 | 2 |
| GQA with 8 query heads per KV head | 8 | 8 | 16 |
| The same with 4 speculative tokens | 40 | 40 | 80 |
| MLA, 128 query heads on one latent | — | about 240 | about 420 |

The ridge of an H100 lies at 295 FLOP per byte in BF16, and that of a B200 at about 280. Three conclusions follow:

- **For GQA models, decode attention is limited by HBM bandwidth,** by a factor of 10 or more. Clever arithmetic does not help. Reading fewer bytes does.
- **For MLA models, it is balanced, or even limited by computation.** The cache is so small that the 128 query heads keep the matrix units busy. This is why MLA kernels are optimized like prefill kernels, and why FP8 *computation* would help them, not only FP8 storage.
- **Speculation raises the intensity** for free, because several query tokens share one pass over the cache.

For the MLA row: per cached token, 128 heads compute products with 576 key and 512 value elements, that is `128 · 2 · (576 + 512) = 278,528` operations, and read `576 · 2 = 1,152` bytes in BF16.

### 9.2 Reading K once for all query heads

The table assumes that the `g` query heads of a GQA group share one load of K and V. This is not automatic. A kernel that treats each query head as an independent problem reads the same K vectors `g` times. If the copies are close in time, the L2 cache catches some of them. If not, the traffic grows by the factor `g`, and GQA loses its main benefit.

Good decode kernels therefore assign *all query heads of a group to the same thread block*. K and V are loaded into SMEM once, and the query tile has `g · q` rows. With `g = 8` and one token, that is a tile of 8 rows, still small for matrix instructions built for 64 or 128. Utilization of the tensor cores is low, and it does not matter, since HBM is the limit.

This also explains a detail of tensor parallelism. A model with 8 KV heads on 8 GPUs has one group per GPU. On 16 GPUs, each KV head is duplicated on two GPUs, and each has only half of the query heads. The bytes per GPU stay the same as with 8. *Beyond the number of KV heads, more GPUs do not accelerate decode attention* (File 05 §5), unless the context is divided too.

### 9.3 Split-K

A second difference: there may not be enough work items. With 4 sequences and 8 KV heads per GPU, dividing by sequence and head gives 32 thread blocks for 132 SMs. Three quarters of the GPU would be idle.

The solution is to split the *keys* too. Several blocks process parts of the same context, and a second phase merges their partial results with the online-softmax formula. With `(oᵢ, lᵢ, mᵢ)` from each part:

```
m = max mᵢ       l = Σ e^(mᵢ−m)·lᵢ       o = Σ e^(mᵢ−m)·oᵢ / l
```

For 32 items and contexts of 50,000 tokens, dividing into 8 parts gives 256 blocks and nearly fills the GPU twice. The merge step costs little.

**A check with numbers.** Take the example of §5.2 and give each tile to a different block. Block A returns `m = 3`, `l = 1.135`, `o = 0.135·v₁ + v₂`. Block B returns `m = 5`, `l = 1.050`, `o = 0.050·v₃ + v₄`. Merging: `m = 5`, `l = e⁻²·1.135 + 1.050 = 1.203`, the same as before. The order in which the parts are finished has no influence on the mathematical result, only on rounding.

**How many parts?** Too few leave SMs idle, too many increase the merge work and the overhead per block. Engines or the FlashInfer planner compute it from the number of sequences, their lengths, and the SM count. With hundreds of sequences, splitting is unnecessary for short contexts and still useful for *balancing*: one sequence of 100,000 tokens among many of 1,000 would otherwise keep one block busy long after all others have finished.

The same formula combines results *between* GPUs in decode context parallelism (File 05 §6).

---

## 10. Finding the Keys: Paged Caches and Ragged Batches

FlashAttention was written for training, where K and V are contiguous tensors. In an inference engine, they lie in scattered blocks (File 03), and every sequence has a different length. The kernel needs three additional inputs.

**A block table.** For each sequence, the list of its physical blocks. Before loading a tile, the producer looks up its address. If a tile corresponds exactly to a block, one lookup per tile suffices, and the cost is negligible. Therefore engines choose block sizes that match kernel tiles, 64 tokens in most cases today.

**Lengths.** Sequences are concatenated without padding, and an array of offsets marks the boundaries. For queries of lengths 1, 1, 512, and 1, it reads `[0, 1, 2, 514, 515]`. One kernel call can process prefill chunks and decode tokens together.

**A layout.** Whether a block stores `[tokens, heads, dim]` or `[heads, tokens, dim]` determines how well tile loads match memory order. Kernels differ in their preferences, and the engine must store the cache accordingly.

**A historical note.** The original vLLM of 2023 contained its own CUDA kernel for this, with a special vector layout. It is described in many articles, and an earlier edition of this file described it as current. The file `attention_kernels.cu` has since been deleted. All backends now read the paged cache directly.

### 10.1 A decode kernel in pseudocode

Putting the pieces together, a paged GQA decode kernel with split-K looks like this:

```
thread block (seq, kv_head, part):
    producer warp:
        for block in blocks of this part:
            p = block_table[seq][block]                  # physical block
            async copy K[p, kv_head, :, :] → SMEM buffer
            async copy V[p, kv_head, :, :] → SMEM buffer
            signal "full"

    consumer warps:
        load Q[seq, heads of this group, :]              # g rows
        for block in blocks of this part:
            wait "full"
            S = Q · Kᵀ_buffer                            # g × 64 scores
            mask positions beyond the length of the sequence
            online softmax update with S and V_buffer
            signal "empty"
        write (o, l, m) of this part

second phase:
    merge the parts of each (seq, head)
```

Two buffers are usually enough: one is filled while the other is read. If the producer is always late, the kernel is limited by HBM, which is the expected state for GQA decoding.

### 10.2 Prefill with a cached prefix

A prefill chunk is a mixture. Its queries see the cached prefix completely and the new tokens causally. For a chunk of 2,048 tokens after a prefix of 30,000, the score matrix measures 2,048 × 32,048, and only a small triangle at the right end is masked.

This changes the character of the kernel. The intensity is `2 · g · 2,048 / 2`, thousands of operations per byte, so it is limited by computation although it reads the whole prefix. The *work* grows with the prefix: the last chunk of a 128,000-token prompt costs many times more attention than the first. This is the quadratic part of long prompts, and it explains why chunk times rise (File 09 §24).

### 10.3 Other shapes of attention

- **Speculative verification** has `k + 1` queries per sequence. With tree-shaped drafts, a token sees only its ancestors, and the kernel receives a small mask for the last tokens.
- **Sliding windows** restrict the range of blocks. Nothing else changes, but the block table contains gaps where old blocks have been freed.
- **Bidirectional attention** appears within images in some multimodal models, in embedding models, and in vision encoders. Many fast decode backends support only causal masks. vLLM therefore combines backends: Triton for steps with image prefixes, and FlashInfer or FlashAttention for all others.
- **Cross attention** in speech models reads a cache of fixed length that is never extended.

---

## 11. FlashInfer

FlashInfer (Ye et al., arXiv 2501.01005) was designed for serving from the start. Its main ideas:

**One format for all caches.** Paged caches, radix trees, and ordinary masks are all described as a *block-sparse matrix*: which key blocks each query block may see. Several formats can be composed, so that a prefix shared by many sequences is stored and loaded in a different way from their private parts.

**Compilation on demand.** An attention variant such as a custom position bias or a soft cap is given as a small functor. It is inserted into an optimized template and compiled at first use.

**Separate planning.** Before a step, the CPU distributes sequences of different lengths over thread blocks, so that all finish at the same time. The kernel itself then has fixed shapes and works with CUDA graphs. One plan serves all layers of a step.

The paper reports 29 to 69% lower inter-token latency than compiler-generated backends in serving, and 13 to 17% higher speed in parallel generation from the shared-prefix format.

**TRTLLM-gen.** FlashInfer also distributes NVIDIA's precompiled attention kernels, originally from TensorRT-LLM. On Blackwell they are the first choice of both engines for standard attention. They need no planning step on the CPU, support FP8 and FP4 caches, and require page sizes of 16 to 128.

---

## 12. Kernels for Multi-Head Latent Attention

In MLA (File 02 §2.4), all query heads of a token share one *latent* vector of 512 values, plus 64 for position. After the projections have been absorbed into the query, attention looks like multi-query attention with unusual dimensions: 128 query heads, a key of 576, and a value of 512.

Three consequences for kernels:

- **K and V are the same data.** The value is the first part of the key. One load serves both.
- **The head dimension is large.** Two tiles of 64 × 576 already fill much of the SMEM, and standard kernels compiled for `d ≤ 256` do not fit.
- **Computation dominates** (§9.1).

**FlashMLA** is DeepSeek's kernel. The published results on H800, a variant of the H100: up to **660 TFLOPS** in compute-bound and 3,000 GB/s in memory-bound settings. Alternatives exist in FlashInfer, FlashAttention, CUTLASS, TensorRT-LLM, and Triton.

Prefill can choose. Either it expands the latent into ordinary K and V and uses a fast standard kernel, or it computes on the latent directly. Expanding costs an additional projection but fewer operations in attention, because `d` is 128 instead of 576. It pays when no long prefix is cached, since expanding a cached prefix of 50,000 tokens would have to be repeated in every request.

### 12.1 A case study: decoding from an FP8 latent cache

DeepSeek published a detailed account of one kernel, and it shows how such work proceeds.

*The task.* For DeepSeek-V3.2, the latent cache was compressed. Per token and layer, 512 values are stored in FP8 with 4 scale factors, and the 64 positional values stay in BF16: 656 instead of 1,152 bytes. The kernel must convert them back to BF16 before the matrix product.

*The analysis.* Count cycles per cached token on one SM, for a thread block that processes 64 of the 128 query heads:

```
matrix products:   64 · (576 + 512) · 2 / 4,096 operations per cycle     = 34 cycles
conversion:        512 values, several steps each on ordinary units       = 50 cycles
```

The conversion is *slower than the attention itself*. The hardware of that generation cannot convert FP8 to BF16 directly. It takes a detour through two other formats and a multiplication. The kernel is neither limited by bandwidth nor by matrix units but by a detail that no roofline chart shows.

*The idea.* Both halves of the 128 query heads need the same keys. So two thread blocks on neighbouring SMs form a cluster. Each converts *half* of the tokens and writes the result into its own shared memory and, at the same time, into that of its partner. Hopper's distributed shared memory makes this possible. Each block now spends 25 cycles on conversion, less than the 34 for the products.

*The result.* From 250 to 410 TFLOPS on H800, without changing a single number of the output.

The pattern is worth remembering: *estimate cycles per resource, find the unexpected limit, and look for work that is done twice.* An earlier GPU generation would have had no means to share the result, and later ones have other conversion costs. The best kernel for a task is therefore different on each generation.

---

## 13. Kernels for Sparse Attention

DeepSeek Sparse Attention (File 02 §12) first scores all cached tokens with a cheap *indexer*, selects the best 2,048, and computes full attention only for those.

**The indexer** multiplies small queries with one 128-dimensional key per cached token. This is a matrix product followed by a weighted sum, and DeepGEMM and the engines contain special kernels for it. At a context of 100,000 tokens in FP8, it reads 12.8 MB per layer, compared with 66 MB for the complete latent cache.

**The selection** needs the top 2,048 of 100,000 scores per query. Sorting would be too expensive. Kernels use histograms or partial selection.

**The gather.** The selected tokens lie at arbitrary positions, and each must be loaded individually. The kernel reads 2,048 separate vectors of 656 bytes. TMA is made for regular tiles and is of little use here. A producer warp group therefore copies tokens one by one into SMEM, where the consumers find a dense tile.

FlashMLA reports up to 640 TFLOPS in prefill and 410 TFLOPS in decoding on H800 for this kernel, and up to 1,450 TFLOPS in prefill on B200. The lower rate in decoding shows the price of irregular access. Since only 2,048 instead of 100,000 tokens are processed, it is an excellent bargain nevertheless.

DeepSeek gives a useful equivalence: with 2,048 selected tokens, the sparse kernel takes about as long as the dense one with a context of 3,000. Below 3,000 tokens, sparse attention brings nothing. At 100,000, it is more than 30 times faster, minus the cost of the indexer.

**A rule for reading such numbers:** *TFLOPS measure how busy the hardware is, not how fast the model runs.* A sparse kernel with half the TFLOPS and 2% of the work wins easily.

---

## 14. Kernels for Recurrent Layers

Gated DeltaNet, Kimi Delta Attention, and Mamba layers (File 02 §12) replace the cache by a state matrix per head, for example 128 × 128. For each token, the state is updated by a product of vectors and read by a multiplication with the query.

*In decoding*, this is a small operation on each sequence's state: read, update, write. For a batch of 256 sequences and 32 heads, `256 · 32 · 64 KB = 537 MB` per layer pass through the HBM in both directions. The layer is limited by bandwidth, but at constant cost per token whatever the context length.

*In prefill*, the update is sequential by nature. Chunked formulations process blocks of tokens with matrix products and pass only the state from block to block. Good implementations reach high matrix utilization, but the choice of block size affects rounding, and therefore results may differ slightly between chunk sizes.

These kernels are recent. vLLM uses libraries such as FlashKDA and its own kernels, and SGLang has CuTe DSL and Triton versions. Large improvements between releases are still normal here.

*A comparison for one layer and one request.* A Gated DeltaNet layer with 32 heads reads and writes a 2.1 MB state per token: 4.2 MB of traffic. A full attention layer with 2 KV heads of 256 dimensions reads `2 · 2 · 256 · 2 = 2 KB` per cached token. The two are equal at about 2,000 tokens of context. Below that, the recurrent layer is the *more* expensive one. At 100,000 tokens, it is 50 times cheaper. Hybrid models pay off for long contexts, and the crossover can be computed on the back of an envelope.

---

## 15. Reading a Compressed KV Cache

Quantized caches (File 13) shift work into the attention kernel.

**FP8.** K and V are stored with 8 bits and a scale per tensor or per token. The kernel either converts to BF16 while loading, which halves HBM traffic and leaves arithmetic unchanged, or it computes in FP8 directly, which also doubles the matrix speed but needs FP8 queries and careful scaling. For GQA decoding, both are equally fast, since bandwidth is the limit.

Consider the ratio of costs. For 256 requests with 4,000 tokens in the example of §26, FP8 instead of BF16 saves 157 µs per layer or 12.5 ms per step, more than a third of the step time. No other single change to that system would achieve as much.

**FP4.** On Blackwell, values are stored in NVFP4 blocks: 16 values of 4 bits plus one shared scale of 8 bits, that is 4.5 bits per value. The scale differs from block to block, so accuracy is much better than with plain 4-bit storage.

**Rotation-based formats.** Below 4 bits, outliers become the main problem. TurboQuant and AMD's Octave KV rotate each vector with random signs and a Hadamard transform before quantizing, which makes its values nearly Gaussian. Then a fixed codebook with 8 levels, 3 bits, suffices for most dimensions. The kernel must decode the codes on the fly, and on AMD it does so with native assembly-level kernels for each GPU generation.

The gain is largest exactly where §9 located the bottleneck: decoding with long contexts and few KV heads. The *cost* is quality, which has to be measured on long-context tasks and not on perplexity (File 13).

---

## 16. Matrix Multiplication for Linear Layers

### 16.1 Two regimes again

A linear layer multiplies a batch of `B` token vectors with a weight matrix. Per weight, it computes `2·B` operations and reads one weight:

```
intensity = 2·B / (bytes per weight)
```

In prefill with `B = 8,192`, it is limited by computation in every format. In decoding with `B = 64` in BF16, it is 64 FLOP per byte, far below the ridge, and the time equals that for reading the weights. The crossover on an H100 lies at about 300 tokens for BF16 weights and BF16 computation. In FP8 it is again about 300, because halving the bytes and doubling the speed cancel out.

### 16.2 Kernels by format

| Format | Kernel idea | Implementations |
|---|---|---|
| BF16 | Standard GEMM | cuBLAS through PyTorch |
| FP8 weights and activations | Native FP8 matrix units, accumulation in FP32 | cuBLAS through PyTorch, CUTLASS, DeepGEMM |
| NVFP4, MXFP4 weights and activations | Native FP4 units on Blackwell, one scale per 16 or 32 values | CUTLASS, TRTLLM-gen, DeepGEMM |
| FP4 weights, FP8 activations | Mixed matrix instruction | DeepGEMM, CUTLASS |
| INT4 weights, 16-bit activations | Decompress inside the kernel | Marlin, Humming |

**Marlin's lesson.** Weights with 4 bits are no advantage if a first kernel expands them to 16 bits in HBM and a second one multiplies. Marlin loads compressed tiles, expands them in registers during the matrix product, and overlaps both. HBM traffic falls by a factor of almost four, and with it the time per decode step in the bandwidth-limited regime. In prefill, nothing is gained, since the computation runs in 16 bits. *Weight-only quantization accelerates decoding, and only quantized activations accelerate prefill.*

**The two FP4 formats.** An FP4 number has one sign bit, two exponent bits, and one mantissa bit (E2M1). It can represent only 0, 0.5, 1, 1.5, 2, 3, 4, and 6, with sign. All usefulness comes from the scale factors:

| | Block | Scale per block | Bits per value |
|---|---|---|---|
| MXFP4 | 32 values | 8-bit power of two (E8M0) | 4.25 |
| NVFP4 | 16 values | FP8 (E4M3), plus one FP32 scale per tensor | 4.5 |

*An example.* Sixteen weights with a maximum of 0.93. NVFP4 chooses the scale `0.93 / 6 = 0.155`. The weight 0.41 becomes `0.41 / 0.155 = 2.65`, rounded to 3, and is read back as 0.465. MXFP4 can only use powers of two. The smallest scale that covers 0.93 is `0.25`, and `0.41 / 0.25 = 1.64` becomes 1.5, read back as 0.375. In general, a scale restricted to powers of two wastes up to half of the range. The errors look frightening for a single weight and average out over thousands of terms, provided that the largest activations are treated with care (File 06 §5).

**Block scales.** FP8 checkpoints of the DeepSeek type have one scale per block of 128 × 128 weights and per 128 activation values. The kernel multiplies partial products by the scales before accumulating them. DeepGEMM was written for this format and reaches 1,550 TFLOPS on H800.

### 16.3 Tile sizes and padding

Matrix instructions on Hopper process 64 rows at once, and on Blackwell 128. A batch of 65 tokens needs two tiles on Hopper, and the second is almost empty. This matters little for dense layers with hundreds of tokens, and very much for experts, as the next section shows.

---

## 17. Mixture-of-Experts Kernels

### 17.1 The steps

An MoE layer takes `B` token vectors, sends each to `k` of `E` experts, and adds up the results:

```
router scores → top-k → group tokens by expert → multiply with W1 of each expert
→ activation → multiply with W2 → restore the order → weight and sum
```

With one kernel launch per expert, a layer of 256 experts would need 256 launches of tiny products. **Fused** kernels handle all experts in one launch. Token indices are sorted by expert, and each thread block processes a tile of up to 64 or 128 tokens that belong to *one* expert.

### 17.2 The small-group problem

With 1,000 tokens in the batch, `k = 8`, and 256 experts, each expert receives 31 tokens on average. A Blackwell tile of 128 rows is three quarters empty:

```
1,000 · 8 / 256 = 31 tokens per expert    →    utilization 31/128 = 24%
```

For decoding this is usually acceptable, since reading the expert weights takes longer than the computation anyway. For prefill, a batch of 16,384 tokens gives 512 per expert, and the tiles are full. This is a further reason why MoE models profit so much from large batches (File 05 §10.4).

Some kernels provide smaller tile variants for sparse groups, called *low M* in the code. With tiles of 32 rows, utilization in the example rises from 24% to 97%, at the price of less efficient reuse of the weights in SMEM.

**Imbalance.** Averages hide the distribution. If one expert receives 400 tokens and another none, the first needs four tiles and the second is skipped. On one GPU this is harmless, because thread blocks take work from a common list. Across GPUs, the one with the popular experts finishes last, and all others wait. This is a problem for placement (EPLB, File 05 §14) and not for the kernel.

### 17.3 With expert parallelism

When experts are distributed over GPUs, dispatch and combination are added (File 05 §12). Engines describe a complete MoE operation as a combination of exchangeable parts. In vLLM's modular kernel there are three: *prepare and finalize* (quantize, dispatch, combine), *experts* (the two products and the activation), and *weight and reduce*.

Two activation formats link them. In the *contiguous* format, received tokens lie one after another with their expert numbers. In the *batched* format, there is a fixed buffer for each expert, `[experts, max tokens, hidden]`, partly empty. The first wastes no memory. The second has a fixed shape, as required by CUDA graphs and low-latency communication, and is used for decoding.

### 17.4 Mega MoE

The latest step merges *communication and computation* into one kernel. DeepGEMM's **Mega MoE** reads tokens from other GPUs over NVLink while it is already multiplying those that have arrived, and writes results back while the rest is still being computed. In separate kernels, the matrix units wait during dispatch and the links wait during computation. In the fused kernel, both run at the same time. It is the principle of FlashAttention-3 applied to an entire rack: specialists for transport and for computation, connected by small buffers.

**An estimate.** 4,096 tokens per GPU, 8 experts each, a hidden size of 6,144 in FP8. Each GPU sends and receives `4,096 · 8 · 6,144 = 201 MB`. At 900 GB/s of NVLink on B200, dispatch takes 224 µs, and combination with BF16 results takes twice as long. The expert products need `32,768 tokens · 2 · 44 million weights = 2.9 · 10¹²` operations, or 640 µs at 4.5 PFLOPS. Executed one after another, that is 1.3 ms. If transport is hidden completely behind the computation, it is 0.67 ms. *For large MoE prefill, communication is as expensive as computation, and overlapping can approach a factor of two.*

The limits are clear as well. The GPUs must be connected by NVLink with shared memory access, and the kernel is tied to particular hardware and formats.

---

## 18. Fusing the Small Operations

Between the large products lie normalization, rotary embedding, activation, quantization, and residual addition. Each reads and writes a tensor of `B · hidden` elements. In decoding, each needs only 1 to 3 microseconds on the GPU, but there are about ten per layer and 800 per step for 80 layers. Even with CUDA graphs, small kernels leave gaps while the GPU switches from one to the next.

**Fusion** merges neighbours. vLLM does this in `torch.compile` passes and publishes indicative gains:

| Fusion | End-to-end gain |
|---|---|
| All-reduce + RMSNorm (+ quantization) | 5–20%, small batches |
| Attention output + quantization | 3–7% |
| RoPE + KV cache write (ROCm) | 2–4% |
| Q/K norm + RoPE | 2–3% |
| RMSNorm + quantization | 1–4% |
| Activation + quantization | 1–4% |

SGLang writes such kernels by hand, model by model. Its kernel directory reads like a history of architectures: fused query-key normalization with RoPE and cache write for one family, a different one for the next. FlashMLA goes furthest: normalization, RoPE, attention, inverse RoPE, and conversion to FP8 in a single kernel.

The trade-off is maintenance. Every new architecture breaks some fusions, and performance is lost silently. *If a new model is slower than an older one of the same size, missing fusions are the first suspect.*

**Launch overhead and gaps in numbers.** Suppose a layer has 12 kernels, of which 4 are large.

| | 8 small kernels separate | Fused into the large ones |
|---|---|---|
| Large kernels, 8B model on B200 | 32 µs | 34 µs |
| Small kernels | 8 · 1.5 = 12 µs | 0 |
| Gaps between kernels, about 1 µs each in a graph | 12 µs | 4 µs |
| **Per layer** | **56 µs** | **38 µs** |

One third of the time disappears without any arithmetic becoming faster. For a 70B model with 270 µs per layer, the same fusion would save 7%. This is why publications about small models emphasize fusion and those about large models emphasize communication.

---

## 19. Communication Kernels

Under tensor parallelism, a decode step contains two all-reduces per layer, each with `B · hidden` elements. For 256 tokens and a hidden size of 8,192, this is 4 MB in BF16.

NCCL is built for large messages and general topologies, and each call has some microseconds of overhead. Within an NVLink domain, engines do better by writing kernels that access the memory of other GPUs directly. Every GPU writes its part into its neighbours' buffers and adds what it receives. Synchronization is done by flags in GPU memory, without the CPU. Such kernels can be recorded in CUDA graphs and combined with the operations that follow, as the first line of the table in §18 shows: the sum, the residual addition, and the normalization are executed in one pass over the data.

For larger messages, above roughly 64 MB with two GPUs on current hardware, the advantage disappears, and the standard library is used.

The newest kernels overlap the *matrix product* with the reduction. As soon as the first rows of the product are ready, they are sent. SGLang's directory contains several such variants (`cutlass_gemm_reduce_scatter`, `cutlass_all_gather_gemm`).

---

## 20. Sampling Kernels

Logits have `B · vocabulary` elements: 512 × 200,000 in FP32 are 410 MB, comparable to the KV reads of a layer. Operations on them are not free.

- **Greedy:** a maximum per row. About 0.2 ms.
- **Top-p and top-k:** a full sort of each row is expensive. Specialized kernels find a threshold by histogram or selection.
- **Drawing:** instead of building a cumulative sum and searching in it, one adds Gumbel noise to the logits and takes the maximum. This parallelizes perfectly.
- **Masks:** grammar bitmasks of 25 KB per row are expanded on the fly.

For large models, this is 1% of the step. For a 1B model with a vocabulary of 200,000 entries, sampling and the LM head can take a third.

**Under tensor parallelism,** each GPU holds the logits for a slice of the vocabulary. Collecting all slices on every GPU moves `B · vocabulary` values. For top-k sampling, it is enough that each GPU contributes its own best `k`: with `k = 50` and 4 GPUs, 200 instead of 200,000 values per row. Penalties and grammar masks must then be applied to the slices *before* the selection.

**In prefill,** only the last position of each prompt needs logits. Computing them for all positions of a 100,000-token prompt would produce 80 GB. Engines select the last hidden state before the LM head. Requests for prompt log-probabilities break this optimization, which is why they are slow and may cause out-of-memory errors.

### 20.1 Kernels that only copy

Not all kernels compute. The memory system needs a few that only move data, and they can become bottlenecks of their own:

- **Copy-on-write and forks** duplicate a block within the GPU at the full HBM rate. A 5 MB block takes 3 µs.
- **Gathering for offload.** A block's KV is spread over 80 layers. Before the transfer to the host, a kernel packs the pieces into one contiguous buffer, because 160 small DMA transfers would be far slower than one large one.
- **Layout conversion** is needed when prefill and decode servers differ in TP size or page format (File 03 §18).
- **State snapshots** for recurrent layers move 75 MB per request in the example of File 08 §16: 45 µs within the GPU, and 1.5 ms to the host.

They run on separate CUDA streams and overlap with computation, but they share the HBM bandwidth with it. An offloading system that moves 50 GB/s takes 1.5% of an H100's bandwidth, which is harmless.

---

## 21. How Kernels Are Written

| Tool | Level | Compilation | Used for |
|---|---|---|---|
| CUDA C++ | Threads and instructions | Ahead of time or through runtime compilation | Small custom operations, communication |
| CUTLASS and CuTe | C++ templates for tiles, layouts, copies, matrix instructions | Slow, a minute per kernel | FlashAttention-3, FlashInfer parts, GEMMs |
| CuTe DSL | The same concepts in Python | Seconds, at run time | FlashAttention-4, MLA and Mega MoE variants |
| DeepGEMM's own framework | Compact C++ | At run time | GEMM, MoE, indexer |
| Triton | Tiles in Python; the compiler assigns threads | At run time | Portable kernels, new features, AMD |
| Helion | PyTorch-like loops, compiled to Triton and others | At run time, with automatic tuning | Fusions in vLLM |

**Triton in brief.** One writes the program for a tile and not for a thread:

```python
@triton.jit
def add_scaled(x_ptr, y_ptr, out_ptr, a, n, BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK
    idx   = start + tl.arange(0, BLOCK)
    mask  = idx < n
    x = tl.load(x_ptr + idx, mask=mask)
    y = tl.load(y_ptr + idx, mask=mask)
    tl.store(out_ptr + idx, a * x + y, mask=mask)
```

`tl.dot` multiplies tiles on tensor cores. The compiler decides how warps cooperate, when data goes through SMEM, and how instructions are scheduled. This makes Triton productive and portable, and it also limits what can be achieved on the newest hardware. FlashAttention-4 is 2.1 to 2.7 times faster than Triton on a B200. On older GPUs, the difference is much smaller.

(Triton the kernel language, from OpenAI, has nothing to do with NVIDIA's *Triton Inference Server*, which was renamed NVIDIA Dynamo Triton in 2025.)

**The trend is towards compilation at run time.** The number of combinations of attention type, dtype, page size, head dimension, and GPU has grown so much that shipping all of them precompiled would take gigabytes. The price is paid by the user, in the form of a slow first start.

---

## 22. Tuning and Compile Caches

A Triton kernel for MoE layers has a dozen parameters: tile sizes in three dimensions, warps, pipeline stages. The best values depend on the GPU, the shape, and the number of tokens. `@triton.autotune` tries configurations at first use and remembers the fastest.

*What is being tuned?* Consider the tile height `M` for an MoE kernel. With 31 tokens per expert, `M = 32` fills the tile, and `M = 128` is mostly empty. With 512 tokens per expert, `M = 128` needs a quarter of the thread blocks and reuses each weight tile four times as often. No single value is right for a server that alternates between decode steps of 200 tokens and prefill steps of 16,000. Good configuration files therefore contain a table: token count → parameters.

In a server, tuning at run time is dangerous. The first request of a new shape would take seconds, and different ranks could select different configurations. Engines therefore ship **tuned configuration files** per GPU model and matrix shape. If none exists for your combination, a default is used and a message appears in the log, such as "Using default MoE config. Performance might be sub-optimal!". On a new GPU or an unusual model, running the tuning script once can bring 10 to 30%.

**Caches.** Triton, `torch.compile`, CuTe DSL, FlashInfer, and DeepGEMM each keep compiled kernels in their own directory, typically under the user's cache directory. Containers begin with an empty one. Fill the caches during image construction, or mount a persistent volume (File 19). A start that would take ten minutes then takes one or two.

---

## 23. AMD GPUs

### 23.1 Hardware

| | MI300X | MI355X | H100 for comparison |
|---|---|---|---|
| Architecture | CDNA3 | CDNA4 | Hopper |
| Compute units | 304 | 256 | 132 SMs |
| Local memory per unit | 64 KB | 160 KB | up to 228 KB |
| Large on-chip cache | 256 MB Infinity Cache | 256 MB | 50 MB L2 |
| Device memory | 192 GB, 5.3 TB/s | 288 GB, 8 TB/s | 80 GB, 3.35 TB/s |
| FP16 dense | 1.3 PFLOPS | 2.5 PFLOPS | 1.0 PFLOPS |
| FP8 dense | 2.6 PFLOPS | about 5 PFLOPS | 2.0 PFLOPS |

A compute unit corresponds roughly to an SM but is smaller. MI300X consists of eight compute dies with 38 units each, and access to memory attached to another die takes longer. Kernels that keep data and computation on the same die run faster.

The smaller local memory is the main difference for attention. A tile that fits into 228 KB does not fit into 64 KB, so tiles are smaller and operands are loaded more often. MI355X more than doubles the local memory, which makes it much easier to use efficiently.

**What the numbers mean for decode attention.** By the reasoning of §9.1, GQA decoding follows memory bandwidth. MI300X should be 1.6 times faster than H100, and MI355X as fast as B200. Early software did not reach this. A decode kernel with small tiles and without background copies achieved perhaps half of the available bandwidth. Today's native kernels come close, and the advantage in memory capacity has always been real.

### 23.2 Software

HIP is a dialect of CUDA C++, and most simple kernels compile after renaming. Kernels that depend on the instruction set, such as those with TMA or warp-group instructions, must be rewritten. Three sources provide them:

- **Triton** compiles for AMD and was the first backend to work.
- **AITER** is AMD's library with tuned attention, GEMM, and MoE kernels. Both engines use it.
- **Native backends** written by the community, such as the 3-bit cache of §15.

Two years ago, AMD support meant "it runs". Today both projects test AMD GPUs in continuous integration, and AMD publishes competitive results for selected models. The remaining gap is *breadth*: a new architecture or a new fusion usually appears on NVIDIA first. Before you buy, test *your* model with *your* quantization and current software (File 16).

### 23.3 Accelerators without kernels

Google's TPUs and AWS Trainium are programmed mainly through *compilers*. The model is a graph, and the compiler decides about tiling, fusion, and memory movement. Matrix units are larger (a systolic array instead of many small cores), and shapes must be known in advance. The paged attention of an inference engine is then expressed as gather operations on fixed-size arrays, with padding to a few sizes. Where the compiler does not generate good code, the vendors provide a second level: Pallas on TPU, and the Neuron Kernel Interface on Trainium, which resemble Triton in spirit. The reasoning of §3 and §9 remains valid there: intensity is a property of the *algorithm*, and only the ridge moves.

---

## 24. Numerics and Determinism

**Accumulation.** Matrix units multiply in BF16 or FP8 but add in FP32. Without this, sums over thousands of terms would lose all precision.

**Order matters.** `(a + b) + c` differs from `a + (b + c)` in floating point. The order in which a kernel adds depends on tile sizes, the number of partitions, and thus on *batch size and context length*. Two runs of the same prompt in different company produce slightly different logits. At temperature zero, a difference of `10⁻³` can flip a decision between two nearly equal tokens, and from there the texts diverge.

**Batch-invariant kernels** always reduce in the same order, regardless of the batch. vLLM offers `VLLM_BATCH_INVARIANT=1`, SGLang `--enable-deterministic-inference`. They cost throughput, since faster kernels and several optimizations have to be switched off. How much depends on model and backend, so measure it. RL and debugging justify them. For ordinary serving, they are rarely worth it.

**An experiment that everyone should do once.** Send the same prompt at temperature zero 100 times, first alone, then mixed with random traffic. Alone, all 100 answers are usually identical. In the mixture, several variants appear, each perfectly sensible. Nothing is broken. This is important to know before a user reports "the model is not deterministic", and before you write tests that compare whole strings. Compare instead the first few tokens, log-probabilities with a tolerance, or the score over a data set.

**What is normal?** Different backends agree to about `10⁻²` in logits in BF16. Evaluation scores should not differ beyond statistical noise. If switching the attention backend changes a benchmark by several points, one of the backends has a bug or an unsuitable scale factor, and this should be reported.

---

## 25. How the Engines Choose

### 25.1 vLLM

For each configuration, vLLM walks through a priority list and takes the first backend whose checks pass (head size, dtype, cache format, block size, hardware).

| Hardware | Standard attention | MLA |
|---|---|---|
| Blackwell | FlashInfer (TRTLLM-gen), FlashAttention-4, Triton | FlashInfer, TokenSpeed, CUTLASS, FlashAttention, FlashMLA, Triton |
| Hopper | FlashAttention-3, FlashInfer, Triton | FlashAttention, FlashMLA, FlashInfer, Triton |
| Older NVIDIA | FlashAttention-2, FlashInfer, Triton | Triton |
| AMD | ROCm and AITER backends, Triton | AITER, Triton |

Sparse MLA has its own list, which even depends on the number of query heads and the cache format. `--attention-backend NAME` overrides the choice. If the named backend does not support the configuration, vLLM stops with a list of reasons. The environment variable `VLLM_ATTENTION_BACKEND` of earlier versions no longer exists.

### 25.2 SGLang

SGLang decides separately for prefill and decoding (File 09 §15). MoE and communication kernels have their own switches in both engines: `--moe-backend` in vLLM, `--moe-runner-backend` and `--moe-a2a-backend` in SGLang.

### 25.3 When to override

Rarely. Valid reasons are: a bug in the default, a measured advantage on your workload, a feature that only one backend supports, or a comparison to find the source of an error. Write down *why* you set the option, and test it again with every upgrade, because defaults improve and overrides stay.

---

## 26. One Layer, Kernel by Kernel

The 70B model of File 09 §31: FP8 weights, 4 H100, a decode step with 256 requests and 4,000 tokens each, FP8 cache. Per GPU and layer:

| Kernel | Limiting factor | Ideal time |
|---|---|---|
| RMSNorm + quantization | Launch and bandwidth | 2 µs |
| QKV projection | Weights: 21 MB | 6 µs |
| RoPE, cache write | Bandwidth | 2 µs |
| **Attention** | **KV: 524 MB** | **157 µs** |
| Output projection | Weights: 17 MB | 5 µs |
| All-reduce + norm | Latency, 4 MB | 25 µs |
| Gate and up projection | Weights: 117 MB | 35 µs |
| Activation | Bandwidth | 2 µs |
| Down projection | Weights: 59 MB | 18 µs |
| All-reduce + norm | Latency, 4 MB | 25 µs |
| **Sum** | | **277 µs** |

Times 80 layers: 22 ms, in agreement with the estimate of File 09. What does the table teach?

- Attention takes more than half, and all of it is reading KV. A kernel with better arithmetic would change nothing.
- Shorter contexts change the ranking. At 500 tokens per request, attention falls to 20 µs, and the MLP dominates.
- For 32 requests instead of 256, attention falls to 20 µs as well, and everything else stays. The step takes 11 ms instead of 22, but it serves one eighth of the users, so throughput falls to a quarter.
- The small kernels are invisible here. In an 8B model on one B200, they would account for a quarter of the time.

In matrix operations, 256 tokens on 214 million weights per GPU are `1.1 · 10¹¹` operations or 55 µs at 1,979 TFLOPS, slightly less than the 64 µs for reading the weights. At this batch size, the MLP stands exactly at its ridge.

---

## 27. Profiling

Work from the outside in.

**Step 1: is it a kernel problem at all?** Compare the measured step time with the estimate from §26. If the GPU is idle between steps, go to File 09 §6.

**Step 2: which kernels?** A trace shows the time per kernel and the gaps between them.

| Tool | Shows |
|---|---|
| PyTorch profiler, viewed in Perfetto | Kernels with their Python origin. Available on running servers through `/start_profile` |
| `nsys` | System timeline: CPU, launches, kernels, communication, with little overhead |
| `nsys` with layer annotations | The same, grouped by model layer (`--enable-layerwise-nvtx-marker` in SGLang) |
| AMD `rocprofv3`, ROCm Systems Profiler | The equivalents on AMD |

**Step 3: why is this kernel slow?** `ncu` (Nsight Compute) replays a single kernel and reports where cycles go: memory bandwidth used, tensor core utilization, waiting reasons, load on L2. Its roofline chart places the kernel under the two limits of File 01. Never run it on a whole server. It slows kernels down by orders of magnitude.

**Typical findings**

| Finding | Interpretation |
|---|---|
| HBM bandwidth 80–90%, tensor cores 5% | Normal for GQA decoding. Reduce bytes |
| Tensor cores 60–75% | Normal for prefill. Little to gain |
| Both low, with waiting on barriers | Load imbalance or missing overlap |
| Many launches below 3 µs | Missing fusions or graphs |
| One rank longer than the others | Expert imbalance, or a slow GPU |
| Same kernel, very different durations | Clock throttling, or varying shapes |

**GPU utilization in `nvidia-smi` is not such a finding.** It reports the share of time in which *some* kernel was running. A kernel that uses 3% of the hardware counts as 100%.

### 27.1 An example of a diagnosis

*(The figures are illustrative.)* A new 30B MoE model decodes at 41 ms per step on one H100, although a similar older model needs 24 ms.

1. **Estimate.** Weights per step 6 GB in FP8, counting all experts that are touched, and KV 40 GB at this batch and context: 14 ms. 41 is far away from it.
2. **Trace.** The attention kernel takes 11 ms, as expected. The MoE kernel takes 9 ms. Between them there are 620 launches of small kernels per step with a total of 14 ms, half of it gaps.
3. **Compare with the older model.** There, query-key normalization, RoPE, and the cache write are *one* kernel per layer. In the new model, they are seven. Its normalization uses a different epsilon position, so the fusion pattern does not match.
4. **Second finding.** The log contains the message about the default MoE configuration. Tuning reduces that kernel from 9 to 7 ms.
5. **Fix.** A pattern for the new normalization brings 9 ms. Together: 30 ms. The rest is the head dimension of 192, for which only a generic variant of the attention kernel exists.

The case is typical: no single error, but three missing specializations. It also shows why "supported" and "fast" are different statements about a new model.

---

## 28. Measuring Kernels Correctly

- **Synchronize.** Launches return immediately. Without `torch.cuda.synchronize()` or events, you measure the launch.
- **Warm up.** First calls include compilation and tuning.
- **Use realistic shapes.** A kernel that wins with 32 sequences of equal length may lose with 256 of different lengths. Use a real distribution of lengths, and real page tables with scattered pages.
- **Vary one dimension at a time.** Plot time against context length, batch size, and page size separately. Steps in the curve reveal tile boundaries, and a sudden bend shows where another resource takes over.
- **Fix the clocks** or at least watch them. A hot GPU may run 10 to 15% slower than a cool one.
- **Compare time, not TFLOPS** (§13).
- **Then measure the server.** A kernel that is 30% faster and accounts for 20% of the step brings 5%. Amdahl's law has ended many kernel projects.

---

## 29. Choosing Hardware With Kernels in Mind

- **New GPUs start slowly.** In the first six to twelve months, new hardware runs with old kernels. Vera Rubin systems shipped in the second half of 2026, and as with Blackwell before, a large part of their potential will arrive as software updates.
- **Formats need kernels.** Rubin's 35 PFLOPS per GPU are FP4 dense performance. A model that you may only run in BF16 sees 4.
- **Architectures need kernels.** For a new model with a new attention type, ask which backend exists on your hardware *today*. A Triton fallback can be two to three times slower than the published numbers.
- **Consumer GPUs** have the same instruction set as data-center GPUs of their generation, but smaller caches and memory. Some precompiled kernels exclude them.

### 29.1 Which kernels does a model need?

Before adopting a model, list what its fast path requires, and check that each item exists for your GPU:

| Model type | Attention | Other special kernels |
|---|---|---|
| Llama-like dense | GQA, any backend | Fused norms |
| gpt-oss | GQA with sliding windows | MoE in MXFP4 |
| DeepSeek-V3 / Kimi-K2 | MLA | MoE FP8 with block scales |
| DeepSeek-V3.2 / GLM-5 | MLA, sparse, with indexer | The same, top-2,048 selection |
| DeepSeek-V4 family | Compressed sparse attention, fused with norm and RoPE | Mega MoE, hyper-connections |
| Qwen3-Next and successors | GQA with 1 to 4 KV heads, plus Gated DeltaNet | MoE FP8, gated outputs |
| Kimi-K3 | MLA plus Kimi Delta Attention | MoE with 896 experts |
| Vision-language models | The above plus bidirectional attention in the encoder | Image patches, 3-D RoPE |

Each cell is a potential fallback to a slow generic kernel. The table also shows why model releases are now accompanied by engine releases: without the kernels, the published efficiency of an architecture exists only on paper.

### 29.2 How a kernel reaches you

A typical path takes months: a paper or blog post, a library release, integration in an engine behind an option, testing with quantized caches, graphs, and parallelism, tuning files, and finally the change of the default. In between lie combinations that do not work yet. You can shorten the path by selecting the backend yourself, provided you run your own correctness tests: compare logits and a small evaluation with the default backend, for short and long prompts, with and without a prefix cache hit.

---

## 30. Common Problems

**"No valid attention backend."** The combination of dtype, head size, cache format, and GPU is not supported. The error lists the reasons per backend. Usually one option, often the KV dtype, is responsible.

**Slow after an upgrade.** A different default backend, a fusion that no longer matches, or a cold compile cache. Compare the backend lines in the startup logs of both versions.

**NaN or repeated tokens with quantization.** An attention scale is missing in the checkpoint, or the kernel overflows in FP16. Test with an unquantized KV cache first.

**Out of memory only with one backend.** FlashInfer and split-K kernels need workspace that grows with batch and context.

**Performance varies between identical servers.** Check clocks, temperature, the memory error counters, and whether NVLink runs at full width on all links.

---

## 31. Frequently Asked Questions

**Should I learn CUDA for this field?** To operate engines, no. It helps to be able to read a trace, and for that, no programming is needed. To judge claims, learn the roofline and read one Triton kernel. To write kernels for current hardware, start with CuTe DSL or DeepGEMM, whose code is comparatively compact.

**What is the difference between a kernel's page size and the cache's block size?** The page is the unit that the kernel reads contiguously. The block is the unit that the cache manager allocates and hashes. The block must be a multiple of the page. Larger blocks do not harm the kernel, but they reduce the granularity of prefix caching.

**Do I need the newest CUDA version?** For the newest GPU, usually yes: compilers and libraries contain hardware-specific code. The official container images carry a matching set, which is the easiest way to avoid mixtures that work slowly or not at all.

**Is there still room for improvement?** In dense prefill attention at 70 to 75% of the peak, little. In MoE with communication, sparse attention, recurrent layers, and small operations, a lot. Improvements by a factor of two within a year are still common there.

**Why are there so many attention backends?** Because several teams compete, and hardware, model, and format each favour different designs. The competition is the reason for the progress of the last years.

**Does the compiler make hand-written kernels obsolete?** For normalization, activation, and fusions, partly. For attention and MoE on the newest hardware, the best kernels are still designed by people, increasingly with automated search for parameters.

**Why is my GPU at 700 W in prefill and 450 W in decoding?** In prefill, the matrix units are busy, and they use most of the energy. In decoding, the GPU waits for memory. Low power during decoding is a sign that bandwidth is the limit, and a cheap check without a profiler. Operators use this to cap the power of decode servers, often with little loss of speed.

**Do larger batches make decode attention more efficient?** Not for GQA. Each request brings its own KV, so reading time grows in proportion. It is the *weights* whose cost is shared by the batch. This is the reason why long contexts limit throughput so strongly.

**Can two kernels run at the same time on one GPU?** Yes, from different streams or processes, if resources allow. Engines use it for copies and for overlapping communication. Two heavy kernels only slow each other down.

**What does an SM do while waiting for memory?** It switches to another warp that is ready. Older kernels kept many warps in flight for this reason. Current ones use few warps and explicit background copies, which needs fewer registers.

**How would I predict whether FP8 attention arithmetic helps my model?** Three questions decide it. First, the phase: in prefill, matrix units are the limit, so there is something to gain, and in GQA decoding there is not. Second, the hardware: on Hopper, a faster matrix unit moves the limit from 2,048 to 1,024 cycles per tile and thus up to a factor of 1.5 to 2, and on Blackwell the exponentials stop you much earlier. Third, the share: if attention accounts for 30% of prefill time, a kernel that is 1.5 times faster saves 10% overall. For most models the answer is that FP8 *storage* of KV is worth a lot, and FP8 *arithmetic* in attention is worth little, except for MLA decoding on Hopper.

**Is it worth writing my own kernel?** Ask how many GPU hours it can save. A fused normalization that brings 5% on 10 GPUs saves half a GPU, a few thousand dollars per year. The same 5% on 5,000 GPUs pays for a team. Most users should instead report the missing fusion with a trace attached. Such reports are welcome in both projects, and the fix then reaches everyone, including you, without any maintenance on your side.

**What should I read first in a kernel's source code?** The loop structure and the shapes of the buffers. How large is a tile? How many buffers does the pipeline have? Who fills them, and who signals? These four answers describe the design. The remaining hundreds of lines are layout conversions, boundary cases, and instruction details. FlashMLA and DeepGEMM are good starting points because they contain few template layers, and the tutorials of Triton explain attention from scratch.

**Which numbers from this file should I remember?** The ridge of current GPUs, about 280 to 300 FLOP per byte. The intensity of GQA decode attention, about 8. The share of peak that good prefill kernels reach, 70 to 75%. The cost of launching a kernel without a graph, 5 to 10 µs, and the length of the shortest useful kernel, 1 to 2 µs. The size of a matrix tile, 64 or 128 rows. With these, you can estimate most situations before you open a profiler, and you will recognize a measurement that cannot be right.

**Do kernels differ in quality of results?** They should not. All serious backends compute exact attention, and differences are caused by rounding. Two exceptions are intentional: quantized caches, and lossy features such as sparse selection with a smaller budget than the model was trained for. Both must be switched on explicitly. If a kernel changes results without such an option, treat it as a bug.

---

## 32. Key Takeaways

1. **Ask which resource limits the kernel.** HBM, tensor cores, SMEM, exponentials, launch overhead, or the network. The answer changes with phase, batch, and hardware.
2. **FlashAttention keeps intermediate results on the chip.** Its four versions removed, in turn, HBM traffic, poor division of labour, waiting, and slow non-matrix units.
3. **GQA decoding is limited by reading KV. MLA decoding is balanced.** They need different kernels.
4. **A sparse kernel with lower TFLOPS can be far faster,** because it does less.
5. **Low precision pays only if data stay compressed until they reach the arithmetic units.**
6. **MoE kernels suffer from small groups,** and the best ones now overlap computation with communication.
7. **Fusion and graphs matter most when kernels are short:** small models, small batches, fast GPUs.
8. **Kernel maturity is part of the hardware.** Test your model, format, and GPU together.

---

## 33. Source Pointers

- **Papers:** FlashAttention (arXiv 2205.14135), FlashAttention-2 (arXiv 2307.08691), FlashAttention-3 (PyTorch blog and NeurIPS 2024), FlashAttention-4 (arXiv 2603.05451), FlashInfer (arXiv 2501.01005).
- **Libraries:** `Dao-AILab/flash-attention`, `flashinfer-ai/flashinfer`, `deepseek-ai/FlashMLA`, `deepseek-ai/DeepGEMM`, `NVIDIA/cutlass`, `triton-lang/triton`, `pytorch/helion`, `ROCm/aiter`.
- **vLLM:** `docs/design/attention_backends.md`, `fusions.md`, `fused_moe_modular_kernel.md`, `moe_kernel_features.md`; `vllm/v1/attention/backends/`, `vllm/kernels/`, `vllm/model_executor/layers/fused_moe/`, `csrc/`.
- **SGLang:** `sglang/kernels/` (`ops/`, `jit/`, `aot/`), `srt/layers/attention/`, `srt/layers/moe/`; documentation on attention backends and JIT kernels.
- **Hardware:** NVIDIA "Hopper Architecture In-Depth", AMD ROCm "GPU architecture hardware specifications".
- **In this database:** File 01 for the roofline, File 02 for attention mathematics, File 05 for communication, File 06 for quantization in vLLM, File 09 for CUDA graphs, File 16 for hardware.
