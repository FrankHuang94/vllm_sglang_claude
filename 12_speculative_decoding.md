# Speculative Decoding: Algorithms, Implementations, and Integration

> **Audience & scope:** How speculative decoding produces several tokens per step without changing the result, which drafting methods exist, what the engines do in detail, when it helps, and when it hurts. File 09 §28 covers its place in SGLang's loop, and File 11 §12.1 its behaviour under load.
>
> **Checked against:** vLLM 0.36.0 (`docs/features/speculative_decoding/`, `vllm/v1/worker/gpu/spec_decode/`), SGLang 1.0.1 (`srt/speculative/`), and the cited papers. Last revised 2026-12-29.

---

## 1. The Idea

Decoding one token reads all weights and the entire KV cache of a request, and then uses the arithmetic units for a tiny calculation (File 01 §2). Checking *five* tokens reads the same bytes and calculates five times as much, which is still little. The step takes almost the same time.

The model cannot produce five tokens at once, because each depends on the one before. But it can *check* five tokens at once if somebody proposes them. Prefill does nothing else: it computes, for all positions in parallel, what the model would have said next.

So:

1. A cheap **draft** proposes `k` tokens.
2. The **target** model processes them in one step and computes its own distribution at each position.
3. Tokens are accepted from left to right as long as they are compatible with the target's distribution. The first incompatible one is replaced, and the rest is thrown away.

If three of five proposals are accepted, one step has produced four tokens: three from the draft, and one from the target itself, because its distribution at the point of rejection is already known. In the worst case, one token results, as without speculation.

The method was published twice at nearly the same time, by Leviathan et al. (arXiv 2211.17192) and Chen et al. (arXiv 2302.01318).

---

## 2. Why the Result Does Not Change

### 2.1 Greedy decoding

At temperature zero, accept a draft token if and only if it equals the target's most probable token. The output is then the same as without speculation, by construction.

### 2.2 Sampling

With sampling, exact equality would be too strict. Let `q(x)` be the draft's probability for the token it proposed, and `p(x)` the target's. **Speculative sampling** accepts with probability

```
min(1, p(x) / q(x))
```

If the token is rejected, the replacement is drawn from what the draft has *underrepresented*:

```
p'(x) = max(0, p(x) − q(x)) / Σ max(0, p(y) − q(y))
```

**A check with three tokens.** Draft `q = (0.6, 0.3, 0.1)`, target `p = (0.4, 0.4, 0.2)`.

- Token 1 is proposed with 0.6 and accepted with 0.4/0.6. Contribution: 0.4.
- Token 2 is proposed with 0.3 and always accepted: 0.3.
- Token 3 with 0.1, always accepted: 0.1.
- Rejection happens with probability 0.2. The replacement comes from `(0, 0.1, 0.1)`, normalized `(0, 0.5, 0.5)`: 0.1 each for tokens 2 and 3.

The sums are `0.4, 0.4, 0.2`: exactly the target distribution. This holds for *any* draft, good or bad. A bad draft makes decoding slow and never wrong.

The probability of acceptance at one position is `Σ min(p(x), q(x))`, here 0.8. It measures how much the two distributions overlap.

### 2.3 Block verification

Checking tokens one by one is not optimal. **Block verification** (arXiv 2403.10444) considers the whole proposed block and accepts, on average, somewhat more tokens, still without changing the distribution. SGLang offers it for chain-shaped drafts.

---

## 3. How Many Tokens Per Step?

If each position is accepted with probability `β`, independently, the expected number of tokens per step is

```
E = 1 + β + β² + … + β^k = (1 − β^(k+1)) / (1 − β)
```

| `β` | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 | k=15 |
|---|---|---|---|---|---|---|---|
| 0.4 | 1.40 | 1.56 | 1.62 | 1.65 | 1.66 | 1.67 | 1.67 |
| 0.6 | 1.60 | 1.96 | 2.18 | 2.31 | 2.43 | 2.47 | 2.50 |
| 0.7 | 1.70 | 2.19 | 2.53 | 2.77 | 3.06 | 3.20 | 3.32 |
| 0.8 | 1.80 | 2.44 | 2.95 | 3.36 | 3.95 | 4.33 | 4.86 |
| 0.9 | 1.90 | 2.71 | 3.44 | 4.10 | 5.22 | 6.13 | 8.15 |

*(Texts sometimes state the simpler formula `E = k·β`. It is wrong, because a rejection also discards everything after it.)*

The table shows why draft *quality* is worth more than draft *length*. At `β = 0.6`, going from 4 to 15 draft tokens brings 0.2 tokens. Improving `β` from 0.6 to 0.8 at `k = 4` brings a whole one.

**The speedup** compares the time per token:

```
speedup = E · t_step / (t_verify + t_draft)
```

*Example.* A step takes 20 ms. Verifying 5 instead of 1 token per request takes 21 ms. A one-layer draft model needs 4 · 0.6 ms = 2.4 ms. With `β = 0.75`, `E = 3.05`. The speedup is `3.05 · 20 / 23.4 = 2.6`.

In practice, `β` is not constant. It falls with the position in the draft, differs between requests, and changes within a text: punctuation and the ends of words are easy, and the beginning of a new thought is hard.

---

## 4. Methods of Drafting

### 4.1 Overview

| Family | Examples | Draft cost | Typical acceptance |
|---|---|---|---|
| Lookup | N-gram, suffix decoding | Nearly zero | High for repetitive text, near zero otherwise |
| Separate small model | Draft model, `STANDALONE` | 5–15% of a step per token | Medium |
| Head on the target's hidden states | Medusa, EAGLE 1–3, MTP | 1–5% per token | High |
| Block diffusion | DFlash, DSpark, DSpine | 2–8% *for the whole block* | High, and long |
| The target itself | UNO, single- and double-forward, CLOVER | Varies | Medium to high |

### 4.2 Lookup

Much of what models write has occurred before: file names, code being edited, quotations from the prompt. **N-gram** lookup searches the last few tokens in the prompt and output, and proposes what followed there. **Suffix decoding** (arXiv 2411.04975) looks for the *longest* matching suffix, also in the answers to earlier requests, and uses frequencies.

It needs no training, no memory worth mentioning, and no additional model. For code editing, agents, and RL rollouts, the acceptance is excellent. For creative text, there are rarely any matches, and the slots of the draft are wasted unless the engine skips them.

### 4.3 Small models

A model of the same family with 5 to 10% of the size drafts autoregressively. It works for every target for which a small sibling exists. Its drawbacks are its own KV cache, `k` sequential steps, and the requirement of an equal vocabulary. (vLLM can bridge different vocabularies by restricting drafts to common tokens.)

### 4.4 Heads on hidden states

The target's last hidden state contains far more about the next words than the token alone. **Medusa** (arXiv 2401.10774) added several output heads, each predicting one position further ahead. Since the heads do not see each other's guesses, quality falls quickly with distance.

**EAGLE** (arXiv 2401.15077) uses a small autoregressive network, usually *one transformer layer*, whose input combines the target's hidden state with the last token. **EAGLE-2** (arXiv 2406.16858) drafts a *tree* that grows where confidence is high. **EAGLE-3** (arXiv 2503.01840) uses features from several layers of the target and trains the draft on its own predictions, so that it copes with its own errors. The paper reports speedups of up to 6.5 times for single requests, and SGLang documents 373 instead of 158 tokens per second for Llama-3.1-8B on an H100.

**Multi-token prediction (MTP)** is the same idea built into the model by its makers: extra layers trained together with the target. DeepSeek-V3 and many models since then contain them. It is the simplest choice, since nothing has to be found or trained.

### 4.5 Block diffusion

Autoregressive drafting takes `k` sequential steps, however small. For `k = 15`, this dominates. **DFlash** (arXiv 2602.06036) trains a small *diffusion* model that fills in a whole block of masked positions in a *single* forward pass, conditioned on the target's hidden states. The draft cost no longer depends on `k`, so blocks of 8 to 16 tokens become practical. The authors report over 6× acceleration in their experiments and up to 2.5× higher speedup than EAGLE-3.

Successors address its main weakness, that the positions of a block are guessed without knowing each other: **DSpark** and **DSpine** add a dependence on the predecessor, and DSpark also a trained *confidence* for each position. Checkpoints with such drafters are published along with large models, for example DeepSeek-V4-Flash-DSpark.

### 4.6 The target as its own draft

**UNO** uses a LoRA adapter that turns the target into a drafter. *Single-forward* models carry mask tokens along in each verification step, so that one pass both verifies the old block and drafts the next one. These methods save the second model and are tied to checkpoints trained for them.

---

## 5. Chains and Trees

A **chain** proposes one continuation. A **tree** proposes alternatives:

```
            the ─ cat ─ sat
 "Then" ─<       └ dog
            a ── man
```

The target checks all nodes in one step. An attention mask lets each node see only its ancestors. The longest accepted path wins.

Trees increase the chance that *some* path fits. With two candidates per position, the acceptance of the first position might rise from 0.70 to 0.85. The price is more verified tokens per accepted one. At batch size 1, computation is free, and trees win. With hundreds of requests, the additional tokens compete with other work, and chains win.

The trend of 2025 and 2026 went to chains with better drafts. Trees complicate KV handling (the accepted path must be compacted), sampling, and CUDA graphs. SGLang still supports them for EAGLE through `--speculative-eagle-topk`. A value of 1 means a chain.

---

## 6. What Speculation Costs

**Compute.** Each request occupies `k + 1` positions in the verification step instead of one. With 256 requests and `k = 4`, a step has 1,280 tokens. On the 70B example (File 11 §4), these take `1,280 · 0.025 = 32 ms`, more than the whole step took before. From the ridge point on, every additional draft token costs real time.

**KV memory.** Slots for unverified tokens must be reserved, `k + 1` per request. For separate drafts, their own KV is added: 1 to 3% for one-layer heads, 5 to 10% for draft models.

**Draft time.** Small but sequential for autoregressive drafts. The LM head of the draft can dominate. With a vocabulary of 200,000, it is larger than the draft layer itself. Therefore some drafts use a reduced vocabulary of frequent tokens, or a hierarchical head.

**Complexity.** Sampling parameters, grammars, penalties, LoRA, disaggregation, and pipeline parallelism all interact with it. Read the compatibility notes for your combination.

---

## 7. Behaviour Under Load

The simulation from File 11 §12.1 answers the question that matters in production. A 70B model on four H100, prompts of 2,000 and outputs of 300 tokens:

| | TPOT P50 at 1/s | 5/s | 8/s | 10/s | 11/s |
|---|---|---|---|---|---|
| None | 12.7 ms | 18 ms | 27 ms | 39 ms | 49 ms |
| `k = 2`, `β = 0.7` | 6.2 ms | 8.6 ms | 12 ms | 17 ms | 21 ms |
| `k = 4`, `β = 0.7` | 5.2 ms | 7.3 ms | 11 ms | 16 ms | 20 ms |
| `k = 4`, `β = 0.4` | 8.9 ms | 14 ms | 24 ms | 41 ms | overloaded |

| Goodput (2 s, 50 ms) | 8/s | 10/s | 11/s |
|---|---|---|---|
| None | 8.0 | 8.5 | 5.7 |
| `k = 2`, `β = 0.7` | 8.1 | 9.8 | **10.5** |
| `k = 4`, `β = 0.7` | 8.1 | 9.8 | 9.5 |
| `k = 4`, `β = 0.4` | 8.1 | 6.0 | 0 |

**Three effects are at work.** Requests finish sooner, so fewer are active, and less KV is read per step. That is a gain. Verification consumes compute that prefill needs. That is a loss. And rejected tokens turn part of the compute into waste. Good drafts tip the balance to the positive side even at high load, and poor ones to the negative side.

The often repeated rule "speculation helps only at low QPS" is therefore too simple. It holds for weak drafts, long `k`, and workloads limited by computation, such as short contexts on small models.

**A rule for the break-even.** Compare, per accepted token, the bytes saved with the compute wasted:

```
gain:   (1 − 1/E) · (time for weights and KV per token)
cost:   ((k + 1)/E − 1) · b
```

At 10 requests per second in the example with `E = 2.77` and `k = 4`: each request's share of reading per step is 12 ms / 170 for the weights and 0.035 ms for its own KV, together 0.105 ms. Gain: `0.64 · 0.105 = 0.067 ms` per token. Cost: `0.8 · 0.025 = 0.020 ms`. Speculation wins clearly. With `β = 0.4`, `E = 1.65`: gain 0.041, cost 0.051. It loses.

---

## 8. Adapting to the Situation

No fixed `k` is right for all loads and texts. Engines have three answers.

**A table by batch size** (vLLM):

```json
{"method": "eagle3", "model": "…", "num_speculative_tokens": 4,
 "num_speculative_tokens_per_batch_size": [[1, 64, 4], [65, 128, 2], [129, 512, 0]]}
```

Simple and predictable. You must find the values by measurement.

**Adaptive steps** (SGLang, for EAGLE chains): the server tracks accepted lengths per range of batch sizes and switches between prepared configurations, each with its own CUDA graphs.

**Adaptive verification** (vLLM, `enable_adaptive_verification`): the most refined approach. Every draft position of every request gets an estimated probability of survival, from a confidence head or from a small model that is recalibrated during operation. A cost model, measured at startup, tells how expensive each additional token is at the present load. Then the best positions *across all requests* are verified, and the rest is dropped. A request that writes boilerplate may get 8 verified tokens, and its neighbour at a difficult place only 1.

*A small example.* Two requests with estimated acceptance per position of 0.9 and 0.5, `k = 4`, and room for 4 draft tokens. The survival probabilities are `0.90, 0.81, 0.73, 0.66` and `0.50, 0.25, 0.13, 0.06`. The best four are all from the first request, 3.1 expected tokens. An even split of 2 and 2 would give 2.46.

---

## 9. In the Engines

### 9.1 vLLM

All methods are configured through one JSON option:

```bash
vllm serve $MODEL --speculative-config \
  '{"method": "mtp", "num_speculative_tokens": 3}'

vllm serve $MODEL --speculative-config \
  '{"method": "eagle3", "model": "org/draft", "num_speculative_tokens": 4}'

vllm serve $MODEL --speculative-config \
  '{"method": "suffix", "num_speculative_tokens": 8, "enable_adaptive_verification": true}'
```

Available methods include `ngram`, `suffix`, `draft_model`, `eagle`, `eagle3`, `mtp`, `dflash`, `dspark`, `dfly`, `single_forward`, and `double_forward`, plus custom ones registered by plugins. The flags `--speculative-model` and `--num-speculative-tokens` of older versions are gone.

In the scheduler, speculation is nothing special (File 04 §19). A request simply has a few more tokens to compute, and rejected ones are subtracted afterwards. Drafting runs in the model runner directly after verification.

### 9.2 SGLang

```bash
sglang serve --model-path $MODEL --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path org/draft \
  --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
```

Algorithms are `EAGLE`, `EAGLE3`, `NEXTN` (MTP), `DFLASH`, `UNO`, `CLOVER`, `STANDALONE`, and `NGRAM`. For EAGLE, leave the three numbers unset for automatic values, or set all three. With "Spec V2", all model-based methods run with the overlap scheduler (File 09 §28).

### 9.3 One step in detail

What happens in one step of a server with MTP and `k = 2`, for a request whose last verified tokens are `… the cat`?

1. *Input.* The target receives `cat` and the two drafts of the previous step, `sat` and `on`, at positions 100 to 102. It writes KV for all three.
2. *Forward pass.* It returns three distributions: after `cat`, after `cat sat`, and after `cat sat on`.
3. *Verification.* `sat` is accepted against the first distribution, and `on` is rejected against the second. The replacement drawn is `quietly`.
4. *Accounting.* Two new tokens, `sat quietly`. The verified length grows from 101 to 103 tokens. The KV at position 102 belongs to the rejected `on` and will be overwritten.
5. *Drafting.* From the hidden state after `sat` and the token `quietly`, the MTP layer proposes `in` and `the`.
6. *Next step.* Input: `quietly in the`, at positions 102 to 104.

All of it happens on the GPU in a single launch sequence. The CPU learns the number of accepted tokens one step later, and it reserves slots for the worst case until then.

### 9.4 Details that matter

**The bonus token.** If all `k` drafts are accepted, the target's distribution after the last one yields one more token for free.

**The draft's KV cache** must follow the target's. After a rejection, both are cut back to the same length. For EAGLE and MTP, the draft's cache for the prompt is built during prefill, which costs a little prefill time.

**Prefix caching** still works. For EAGLE-type drafts, SGLang uses pairs of tokens as keys (File 08 §10), and vLLM discards the last matching block to recompute the necessary hidden states.

**Hybrid models** with recurrent states are more difficult. A state cannot be cut back. The engine must keep states for several positions, or recompute from the last verified one.

**Grammars** produce one mask per draft position and roll back afterwards (File 08 §28).

**With disaggregation,** the draft runs on the decode server. The prefill server only prepares what the draft needs, such as its KV or the last hidden state.

---

## 10. Lossy Variants

Everything so far preserves the output distribution. Some options do not:

- **Relaxed thresholds** accept tokens that are *plausible* instead of exact. SGLang has `--speculative-accept-threshold-single`. Values below 1 are lossy.
- **FLy** (arXiv 2511.22972), available in vLLM, tolerates a mismatch where the target itself is undecided, if the following tokens fit again. "Big" instead of "large" need not stop the draft.

They increase accepted lengths, perhaps by 20 to 50%. They also produce outputs that the target would not have produced. Whether this matters is an empirical question. Evaluate them as you would evaluate a different model, and tell your users.

---

## 11. Choosing and Tuning

**Which method?**

1. The checkpoint contains MTP layers or a drafter: use it.
2. A published EAGLE-3 or DFlash-type draft exists for exactly your model: use it, and check on which data it was trained.
3. Your outputs repeat inputs or earlier outputs (code editing, extraction, agents): try suffix decoding first, or in comparison.
4. You have your own fine-tuned model and enough traffic: train a draft on *your* outputs. The projects *Speculators* (vLLM) and *SpecForge* (SGLang) provide tools. A few hundred thousand samples and some GPU-days are a typical order of magnitude.
5. Otherwise: a small model of the same family, or none.

**A draft follows its target.** After fine-tuning the target, acceptance falls, often from 0.75 to 0.6 or less, although everything continues to work. Quantizing the target usually costs little.

**Which `k`?** Begin with 3 for heads and chains, and block size minus one for block drafters. Measure the acceptance per position. Drop positions that are accepted in less than about 25% of cases, or switch on adaptive verification.

**What to monitor:** the average accepted length and the acceptance per position (`vllm:spec_decode_*`, `sglang:spec_accept_length`), TPOT, and above all goodput. A drop in acceptance after a model update means that the draft is outdated.

**How to benchmark.** Real prompts are indispensable. Random tokens give an acceptance near zero, and simple benchmark texts one that is too high. Acceptance also depends on temperature: at 1.0 it is typically lower than at zero.

---

## 12. A Worked Decision

*(Illustrative figures.)* A team serves a reasoning model with 37B active parameters on 8 H200. Median output: 4,000 tokens. TPOT is 18 ms at normal load, and users wait 72 seconds.

- *MTP is included* in the checkpoint. With `k = 1`: `β = 0.82`, `E = 1.82`, and TPOT falls to 10.6 ms.
- *`k = 3`:* accepted at positions 1 to 3 with 0.82, 0.66, and 0.52, `E = 3.0`. TPOT is 7.2 ms at normal load. At peak load it is 11, compared with 27 without speculation.
- *A DFlash-type drafter* with a block of 8 reaches `E = 4.1` and 5.6 ms at normal load. At peak load it falls behind, 12 ms, since 9 positions per request must be verified.
- *With adaptive verification*, it verifies 3.5 positions on average at the peak and reaches 9.5 ms.

The waiting time falls from 72 to 22 seconds. No other single measure in this database has a comparable effect on the experience of a reasoning model's users. Since the users finish sooner, the same hardware serves about a third more of them.

---

## 13. When It Does Not Help

- **Short outputs.** For 5 tokens, prefill dominates.
- **Offline batch jobs with short contexts** on small models: the GPU is limited by computation.
- **Very diverse or creative output** at high temperature, with a generic draft.
- **Languages or domains** that the draft has never seen. Check the acceptance by language. A draft trained on English may bring nothing for Chinese.
- **When TPOT already meets the target** and throughput is not limited by decoding. Then it only adds complexity.

### 13.1 Three failures seen in practice

**Speed fell after switching it on.** The server ran at 90% of its capacity, with a generic draft and an acceptance of 0.45. Look at the table in §7: this is the last row. Remedy: adaptive verification, a smaller `k`, or a better draft.

**Out of memory at startup.** The draft model, its KV cache, its CUDA graphs, and the reserved slots need memory that the previous configuration had given to the KV pool. SGLang users lower `--mem-fraction-static` or the largest graph batch. vLLM with the extensible cache adapts by itself, but the pool becomes smaller. Check the pool size in the log before and after.

**Acceptance is close to zero although the draft is right.** Typical causes are a draft trained for another version of the target, a wrong layer index for the hidden states, a different chat template, or a missing normalization. Compare with the acceptance stated on the model card, on the same data set, before you tune anything else. A value below half of the published one is a configuration error and not bad luck.

---

## 14. Frequently Asked Questions

**Does it change answers at temperature zero?** In theory never. In practice, batch shapes differ, and rounding can flip ties, as with any change of batch composition (File 10 §24).

**Why does text arrive in jumps?** Because several tokens are accepted per step. Smooth it in the client if it bothers readers.

**Does it save energy?** Per token, usually yes, since reading memory costs more energy than computing. With poor acceptance, no.

**Can draft and target run on different GPUs?** It is possible in principle. Latency between them must be far below the step time, and engines focus on the co-located case.

**Is a larger draft better?** Up to the point where its time exceeds the gain. One layer with access to the target's hidden states beats a separate model many times its size.

**Can I combine methods?** Only one method is active per server. Within suffix decoding, matches from several sources are combined.

---

## 15. Key Takeaways

1. **Checking is cheaper than generating** when memory is the bottleneck.
2. **The output distribution is preserved** for any draft. Quality of the draft affects only speed.
3. **`E = (1 − β^(k+1))/(1 − β)`.** Improve `β` before you increase `k`.
4. **Heads on hidden states and block drafters** are today's standard. MTP comes free with many models.
5. **Good drafts help up to high load, poor ones break the server.** Measure acceptance on your traffic.
6. **Let the engine adapt** the number of verified tokens to load and confidence.
7. **Retrain the draft** when the target changes.

---

## 16. Source Pointers

- **Foundations:** arXiv 2211.17192, 2302.01318; trees: SpecInfer (2305.09781); block verification (2403.10444).
- **Methods:** Medusa (2401.10774), EAGLE (2401.15077), EAGLE-2 (2406.16858), EAGLE-3 (2503.01840), MTP (2404.19737), Lookahead (2402.02057), SuffixDecoding (2411.04975), DFlash (2602.06036), AngelSpec/DFly (2607.25852), FLy (2511.22972).
- **vLLM:** `docs/features/speculative_decoding/`, especially adaptive verification and dynamic speculative decoding; project *Speculators*.
- **SGLang:** `srt/speculative/`; documentation on speculative and adaptive speculative decoding; project *SpecForge*.
- **In this database:** File 04 §19 (scheduling), File 09 §28 (runtime), File 10 §9 (kernels), File 11 §12.1 (load).
