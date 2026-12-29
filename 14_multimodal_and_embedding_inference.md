# Multimodal Inference, Vision-Language Models, and Embedding Serving

> **Audience & scope:** How vLLM and SGLang handle inputs that are not text (images, video, audio), what these cost, which caches matter, when to separate the encoder, and how to serve models that produce no text at all: embeddings, rerankers, classifiers, and reward models.
>
> **Checked against:** vLLM 0.36.0 (`docs/features/multimodal_inputs.md`, `docs/design/mm_processing.md`, `docs/features/disagg_encoder.md`, `docs/models/pooling_models/`), SGLang 1.0.1 (documentation on VLM tuning, encoder disaggregation, embeddings). Last revised 2026-12-29.

---

## 1. How a Model Sees

A typical vision-language model (VLM) has three parts:

```
image → preprocessing → vision encoder (ViT) → projector ─┐
                                                          ├→ language model → text
text  → tokenizer → embedding ────────────────────────────┘
```

1. **Preprocessing** decodes the file, resizes it, normalizes colors, and cuts it into patches, for example of 16 × 16 pixels.
2. The **encoder**, a Transformer without causal mask, turns patches into vectors.
3. The **projector** merges neighbouring patches, often 2 × 2 into one, and maps them to the hidden size of the language model.
4. The results replace the embeddings of *placeholder tokens* in the prompt. From here on, the language model treats an image like any other passage of its context.

This "early insertion" design dominates (Qwen-VL, InternVL, Gemma, Kimi, DeepSeek-V4.1, Llama 4). A few models instead read image features through *cross attention* in some layers. **Encoder-free** models feed patches almost directly into the language model, which removes the separate network and makes the language model work harder.

**For the engine, the insight is simple: an image is a long, expensive piece of prompt** whose tokens require computation *before* prefill. It follows the rules of prefill (File 04) and of prefix caching (File 08).

---

## 2. What an Image Costs

### 2.1 Tokens

For a model with 16-pixel patches and a 2 × 2 merge, one token covers 32 × 32 pixels:

| Input | Patches | Tokens |
|---|---|---|
| 448 × 448 | 784 | 196 |
| 1024 × 1024 | 4,096 | 1,024 |
| 1920 × 1080 screenshot | 8,160 | 2,040 |
| Scanned A4 page at 200 dpi (1654 × 2339) | about 15,000 | about 3,800 |
| 1 minute of video, 1 frame per second, 640 × 480, frames merged in pairs | 36,000 | 9,000 |

Tokens grow with the *area*. Halving the edge length saves three quarters. Other models use fixed tiles, for example 256 tokens per tile of 448 × 448 plus an overview image.

**Resolution is the strongest lever.** Limit it on the server, so that a client cannot send a photo of 50 megapixels:

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --mm-processor-kwargs '{"max_pixels": 1310720}' \
  --limit-mm-per-prompt '{"image": 4, "video": 0}'
```

Whether quality suffers depends on the task. Recognizing a scene works with 300 tokens. Reading small print needs thousands.

### 2.2 Time

For one Full-HD screenshot, a vision encoder of 600 million parameters, and an 8B language model on one H100:

| Stage | Where | Time |
|---|---|---|
| Download | Network | 20–200 ms |
| Decode JPEG, resize, cut into patches | CPU (or GPU) | 10–40 ms |
| Transfer to the GPU process | Shared memory | 1–5 ms |
| Encoder: 8,160 patches | GPU | about 30 ms |
| Prefill: 2,040 tokens | GPU | about 30 ms |

With a small language model, the encoder costs as much as the prefill, and preparation on the CPU often more than either. With a 200B model, the encoder disappears next to the prefill. *Measure the stages separately* before you optimize. Many "slow GPU" problems of VLM services are slow downloads or an overloaded CPU.

### 2.3 Memory

One preprocessed Full-HD image has about 24 MB (8,160 patches with 1,536 values in BF16). At 100 images per second, 2.4 GB/s pass from process to process. This is why both engines transfer tensors through shared memory, and why containers need a large `/dev/shm`. Its KV in the language model is that of 2,040 text tokens.

---

## 3. In vLLM

**Requests** use the OpenAI format with `image_url`, `video_url`, or `input_audio` parts, containing a URL or base64 data. Offline, one passes `multi_modal_data` with images or arrays.

```json
{"model": "my-vlm", "messages": [{"role": "user", "content": [
   {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,…"}},
   {"type": "text", "text": "Which error does the screenshot show?"}]}]}
```

**The path of an image:**

1. The API server loads it and runs the model's processor. Its output is cached (`--mm-processor-cache-gb`, 4 GiB by default) under a hash of the content.
2. The tensors go to the engine core. Normalization can run on the GPU, so that only bytes are transferred.
3. The scheduler knows the positions of the placeholder tokens. Before a chunk that contains image tokens is prefilled, the encoder must have run. An **encoder budget** limits how much is encoded per step, and an **encoder cache** keeps outputs until all requests that need them have used them.
4. The model runner executes the encoder for all scheduled images in a batch, inserts the vectors, and runs the language model.

**Encoder parallelism.** The encoder is small, and distributing it by tensor parallelism costs more communication than it saves. With `--mm-encoder-tp-mode data`, each GPU of the TP group processes different images. The documentation reports about 10% better throughput and TTFT at TP=8, and up to 40% more for encoders with 3-D convolutions.

**CUDA graphs** can also be recorded for many encoders. They use a list of sizes, since images vary.

**Chunked prefill** may cut through an image. By default, vLLM allows this. For models with bidirectional attention *within* an image, such as Gemma, an image must be processed in one piece, and the budget must be large enough for it.

**Text only.** A multimodal model can be served without its encoder with `--language-model-only`, which saves memory.

---

## 4. In SGLang

The preparation takes place in the main process, and the encoder runs in the scheduler process on the GPU. Special features:

- `--mm-enable-dp-encoder` distributes images over the TP ranks, as above.
- `--mm-feature-transport` selects the path to the GPU process: `cpu` through shared memory, `cuda_ipc` for direct sharing on the GPU (faster, but needs memory on GPU 0), or `cuda_vmm` on NVLink racks.
- `--mm-attention-backend` selects the encoder's attention kernel. With `auto`, candidates are benchmarked at startup.

The documentation describes **three caches** in sequence, and the scheme is helpful for any engine:

| Cache | Key | A hit saves |
|---|---|---|
| Preprocessing (host memory) | Hash of the raw file | Decoding, resizing |
| Prefix KV (radix tree) | Hash of the image in place of its tokens | Encoder *and* prefill |
| Encoder output (GPU) | Hash of the image | Encoder only |

---

## 5. Caching Images

### 5.1 In the prefix

The placeholder tokens of all images look alike. Therefore both engines mix a *hash of the content* into the cache key (File 03 §8.3, File 08 §10). Two requests with the same image at the same position share its KV. A different image with an equal number of tokens does not collide.

**Order matters** as with documents. `[image][question A]` and `[image][question B]` share the image, and `[question A][image]` shares nothing. Put images *before* the question if the model permits it.

### 5.2 When the prefix changes

Agents that operate a computer send a new screenshot at every step, and to limit the context, they drop the oldest one. From that position on, the entire prefix has changed, and *all* remaining images must be prefilled again. The encoder cache helps here: the images need not be encoded a second time. Its size is the critical parameter.

*Working set:* `sessions · images per session · size per image`. For 32 sessions with 18 screenshots and 2,040 vectors of 4,096 dimensions in BF16 (17 MB) each: 9.6 GB. A cache of 1 GB would not achieve one tenth of the hits but almost *none*, because LRU evicts each image just before it is needed again (File 08 §16.3 calls this the residency cliff).

*A better strategy:* drop old screenshots in groups. After every tenth step, remove ten at once. Nine steps out of ten then profit from the prefix cache.

### 5.3 A worked comparison

A product image of 2,040 tokens, ten questions about it, an 8B model:

| | Encoder | Prefill | Total for ten questions |
|---|---|---|---|
| No cache | 10 · 30 ms | 10 · 30 ms | 600 ms |
| Encoder cache only | 30 ms | 10 · 30 ms | 330 ms |
| Prefix cache | 30 ms | 30 ms + 9 · 2 ms | 78 ms |

### 5.4 A computer-use agent, step by step

An agent sends a Full-HD screenshot per step, with 200 tokens of action text. A window of 20 images is kept. The model has 32B parameters on two H100, with a prefill speed of about 37,000 tokens per second.

| Strategy at step 40 | Encoder | Prefill | Sum |
|---|---|---|---|
| Nothing cached | 20 images, 600 ms | 44,800 tokens, 1.2 s | 1.8 s |
| Oldest image dropped at every step, encoder cache | 1 image, 30 ms | about 42,000 tokens, 1.1 s | 1.2 s |
| Ten images dropped at every tenth step, prefix cache | 1 image, 30 ms | 2,240 tokens, 60 ms | **0.09 s** (nine steps of ten) |
| Images at 1280 × 720 in addition | 13 ms | 1,100 tokens, 30 ms | **0.04 s** |

From 1.8 to under 0.1 seconds, by a change in the *client's* history management. The occasional step in which ten images are dropped costs about 0.6 seconds. The rule behind it applies to every agent: append, and cut rarely.

---

## 6. Scheduling Problems and Encoder Disaggregation

In a shared server, the encoder competes with decoding. A request with 20 images needs 600 ms of encoder time. If this happens in one step, all streams stop for as long. Encoder budgets spread the work over several steps, and yet each step is prolonged.

**Encoder disaggregation** (EPD: encode, prefill, decode) moves the encoder to its own servers:

```
request → encoder servers → embeddings → prefill/decode servers → text
             (cheap GPUs, scaled by images)       (scaled by tokens)
```

Advantages:

- Text streams are no longer disturbed by images.
- Encoders scale independently. A burst of images needs more encoder GPUs and not more copies of a 700 GB model.
- Images of one request can be encoded in parallel by several servers.
- Encoder outputs can be kept in a shared store, which every encoder consults first.

The data to transfer are small: 2,040 vectors of 4,096 dimensions are 17 MB, 1.4 ms at 100 Gb/s.

vLLM supports it with encoder cache connectors (`--ec-transfer-config`), among them one for Mooncake. In SGLang, one starts `--encoder-only` servers and a `--language-only` server with `--encoder-urls`. Both can be combined with prefill-decode disaggregation.

**When does it pay?** For large language models with many images per request, and for strict limits on inter-token latency. For a single 8B server with occasional images, it adds only complexity.

*Sizing.* 50 images per second at 30 ms each need 1.5 GPUs of encoder time. Plan for three at 50% utilization, because images arrive in bursts, and encoding is part of TTFT.

---

## 7. Video and Audio

**Video** is a sequence of images with a time axis. Three numbers determine the cost: frames per second, resolution per frame, and temporal merging. Ten minutes at one frame per second and 150 tokens per frame are 90,000 tokens, a long-context problem (File 13). Decoding the file is demanding work for the CPU, and both engines can use hardware decoders. Sampling frames in the client saves bandwidth and lets you choose the relevant ones.

**Audio** appears in three roles:

- *Speech to text:* Whisper-type models with an encoder and a decoder with cross attention. vLLM offers `/v1/audio/transcriptions`. Long recordings are cut into pieces of 30 seconds, which can be processed in parallel.
- *Understanding:* audio tokens in the prompt, as with images. One second typically yields 7 to 25 tokens.
- *Realtime conversation:* continuous input, with a latency goal of a few hundred milliseconds. vLLM has an interface for streaming input.

**A worked video budget.** A service summarizes meetings of 60 minutes. At one frame per second with 300 tokens each and merging in pairs, one meeting has 540,000 tokens, which is far too many. What can be done? Slides change rarely, so one frame every 10 seconds suffices: 54,000 tokens. At half the edge length, 13,500 remain. The audio, transcribed first, adds about 12,000 text tokens and carries most of the content. The request now has 26,000 tokens instead of 540,000 and costs about 5% as much. *Selecting the input is part of the engineering, and usually its most effective part.*

**Generation of images, video, and speech** requires other engines. *vLLM-Omni* extends vLLM by such models, and SGLang contains a separate diffusion engine (`sglang serve` with a diffusion model). They share the serving infrastructure but not the scheduler: a diffusion model performs a fixed number of steps on a fixed amount of data, so there is no KV cache and no unknown output length.

---

## 8. Security

Media inputs open new doors:

- **URLs.** The server fetches what the client names. Without restrictions, a client can reach internal addresses. Allow only known hosts (`--allowed-media-domains` in vLLM), or accept only uploaded data.
- **Decompression bombs.** A small file can expand to gigapixels. Limit the size *before* decoding.
- **Local paths** should stay disabled (`--allowed-local-media-path`).
- **Precomputed embeddings** as input (`--enable-mm-embeds`) bypass all checks. Accept them only from trusted systems.
- **Text in images** may contain instructions for the model. Treat it like any other untrusted input.

---

## 9. Embedding Models

### 9.1 What is different

An embedding model converts a text into a vector. It consists of *one forward pass* without decoding. The KV cache is needed at most within the pass, and there are no streams. The vector is taken from the last token, the first token, or the mean of all, depending on how the model was trained. Choosing the wrong pooling gives plausible but poor vectors.

The workload is pure prefill and limited by computation. Everything that improves decoding is irrelevant. What counts is to fill each step with tokens:

```
time ≈ 2 · P · tokens / (FLOPS · efficiency)
```

*Example.* Ten million documents of 512 tokens with a model of 0.6B parameters: `2 · 0.6·10⁹ · 5.1·10⁹ = 6.1 · 10¹⁸` operations. An H100 in BF16 at 50% efficiency performs `4.9 · 10¹⁴` per second: 12,400 seconds, or 3.5 hours. This is 800 documents per second. Tokenizing them requires several CPU cores and is easily overlooked.

### 9.2 Serving

```bash
vllm serve Qwen/Qwen3-Embedding-0.6B --runner pooling
sglang serve --model-path Qwen/Qwen3-Embedding-0.6B --is-embedding
```

Both offer OpenAI's `/v1/embeddings` and Cohere's `/v2/embed`. In vLLM, ordinary language models can be converted with `--convert embed`.

**Practical points**

- *Batching:* raise `--max-num-batched-tokens`. Clients should send lists of texts and not one request per text.
- *Chunked prefill* works for causal models with pooling from the last token. For bidirectional models, a text must fit into one step.
- *Prefixes:* many models expect an instruction in front of queries, such as "Represent this sentence…". Omitting it lowers retrieval quality without any error message.
- *Truncated dimensions:* models trained for it allow vectors to be shortened, for example from 1,024 to 256, which saves space in the database.
- *Is an LLM engine the right tool?* vLLM's documentation says openly that pooling models are supported mainly for convenience, with no guarantee of being faster than Sentence Transformers. For small BERT-type models, specialized servers may be equal or better. The advantage of vLLM and SGLang lies in larger, LLM-based embedding models and in operating everything with one technology.

### 9.3 Token-level embeddings

*Late interaction* models such as ColBERT return one vector per token and compare all pairs. They are more accurate and need much more storage. The output is large: 512 tokens · 128 dimensions · 4 bytes are 262 KB per document, so transfer in a binary format instead of JSON.

### 9.4 A retrieval pipeline from end to end

How do the parts work together for one question to a RAG system?

| Stage | Work | Time |
|---|---|---|
| Embed the question | 30 tokens, 0.6B model | 5 ms |
| Vector search | Database, 10 million vectors | 10–30 ms |
| Rerank | 50 pairs of 600 tokens, 0.6B model | 75 ms |
| Generate: prefill | 5 passages, 3,000 tokens, 70B model | 80–100 ms |
| Generate: decode | 200 tokens at 20 ms | 4 s |

The user's TTFT is about 250 ms, of which a third is reranking. Three remarks:

- *Embeddings and generation should not share a GPU* without control. Indexing ten million documents produces hours of pure prefill, and TPOT of the chat model would suffer all the time. Use separate servers, or run indexing at night with low priority.
- *Batch the reranker's pairs* in one request.
- *Quality comes from the first three stages.* An excellent language model cannot answer from the wrong passages. Invest there before you increase the size of the generator.

---

## 10. Reranking, Classification, and Reward Models

**Rerankers** read query and document *together* and return one score. They are more precise than comparing vectors and more expensive, since each pair needs a pass. The usual procedure: embeddings find 100 candidates, and the reranker sorts them.

*Costs:* 100 pairs of 600 tokens with a 0.6B model are `7.2 · 10¹³` operations, about 150 ms on one H100. With query first and document second, all pairs share the prefix with instruction and query, and the prefix cache helps a little. APIs: `/v1/rerank` and `/v1/score`.

**Classifiers** return probabilities for labels, per text or per token. Content filters are a common example. If a guard model checks every request, its latency adds to TTFT. Run it in parallel with the prefill of the main model, and discard the result if the check fails.

**Reward models** score answers during RL. They are often as large as the model being trained, and throughput matters more than latency.

**A note on throughput.** All these models share a property that surprises people who come from text generation: *latency and throughput hardly conflict.* A request needs one or two steps, and a larger batch makes each step longer but clears the queue sooner. Run such servers with large token budgets and at high utilization, 80 to 90%, and watch the queue instead of inter-token latency.

**Classification with a generative model:** ask for one token, restricted to the labels, and read the log-probabilities (File 08 §24). This often replaces a separate classifier, and it can be changed by editing a prompt.

---

## 11. Capacity Planning for a VLM

A service analyses screenshots: 20 requests per second, each with one Full-HD image, 300 text tokens, and 150 output tokens. The model has 32B parameters in FP8.

```
Encoder:   20 · 30 ms                                  = 0.6 GPU-seconds per second
Prefill:   20 · 2,340 tokens · 2 · 32·10⁹ operations   = 3.0 PFLOP/s
           on H100 FP8 at 60% (1.19 PFLOPS)            = 2.5 GPUs
Decoding:  from the load curve (File 11)               ≈ 1 GPU equivalent
```

About 4.1 GPUs of pure work, so roughly six at 70% utilization. Then ask: does the task need Full HD? At 1280 × 720, an image has about 900 tokens. The encoder and prefill costs fall by more than half, and four GPUs suffice. *Changing the input resolution saved more than any engine option could.*

---

## 12. Pitfalls

**Wrong number of image tokens.** The error message mentions placeholder tokens. The prompt was built by hand and contains too few or too many. Use the chat template.

**The model ignores the image.** The template did not insert the placeholder, or the image was sent as a plain text URL.

**One request blocks all others.** Somebody sent 50 images or a long video. Set `--limit-mm-per-prompt` and a pixel limit, and return a clear error for larger inputs.

**Results differ between two runs of the same image.** The client scales the image differently, or a cached version from an older processor configuration is used. Clear all caches after changing preprocessing options, because the key contains the file's content and not necessarily every option of your proxy.

**Poor quality compared with the reference.** Preprocessing differs: a different resize method, a limit on pixels, or a fast instead of the original image processor. Compare with the same `--mm-processor-kwargs` on both sides.

**Memory runs out on GPU 0 only.** Preprocessing or feature transfer uses this GPU. Move it to the CPU, or reserve more.

**`Bus error` in containers.** `/dev/shm` is too small. Start with `--shm-size` of several gigabytes or `--ipc=host`.

**High TTFT, low GPU load.** Downloads or preprocessing on the CPU. Add API processes, let clients upload smaller images, enable the preprocessing cache.

**Hit rate near zero with identical images.** Clients re-encode the image for each request, or URLs contain signatures. Hashes refer to content, and a JPEG saved anew has different bytes.

---

## 13. Frequently Asked Questions

**Can I use LoRA with multimodal models?** Yes for the language part, and with restrictions for the encoder (File 18).

**Does speculative decoding work?** Yes, for the text that is generated. N-gram lookup finds nothing in image tokens.

**Should images be sent as URL or base64?** Base64 increases the size by a third and avoids a download by the server, along with its security problems. Within a data center, uploading once and referring to a stored copy is best.

**How many images per request are sensible?** Technically, the context length is the limit. In practice, quality falls when many similar images compete for attention, and TTFT rises linearly. Test with your data. For long documents, it is often better to process pages separately in parallel and to combine the extracted text in a second request. This also uses the prefix cache for the common instruction, and a single failed page can be repeated alone.

**Does the encoder need its own quantization and parallelism settings?** Usually not. Leave it in BF16, use the data-parallel mode if the language model runs with TP, and let the engine choose the attention kernel. Look at it only if a trace shows that the encoder takes more than a fifth of TTFT.

**Is OCR with a VLM better than classical OCR?** For complicated layouts, tables, and handwriting, usually. For millions of clean pages, classical OCR is cheaper by orders of magnitude. Specialized small OCR models run in both engines and lie in between.

**How do I benchmark a VLM?** With real images of realistic sizes. `vllm bench serve` offers a random multimodal data set and VisionArena, and SGLang's tool has image options. Use *different* images, or you will measure the cache.

**Do quantized models see worse?** The language part tolerates FP8 as usual. Encoders are often left in BF16, because they are small and the gain is little.

---

## 14. Key Takeaways

1. **An image is a long prompt with an extra computation in front.** Resolution determines the cost.
2. **Measure download, preprocessing, encoder, and prefill separately.**
3. **Content hashes make images cacheable.** Put them early in the prompt, and keep the history stable.
4. **Three caches save three different things.** Size them for the working set or do without.
5. **Encoder disaggregation protects text streams** and scales encoders separately, for large models with many images.
6. **Embeddings and rerankers are pure prefill.** Large batches and enough CPU for tokenization are all that matters.
7. **Media inputs need their own security rules.**

---

## 15. Source Pointers

- **vLLM:** `docs/features/multimodal_inputs.md`, `docs/design/mm_processing.md`, `docs/features/disagg_encoder.md`, `docs/features/cross_encoder_cache.md`, `docs/design/cuda_graphs_multimodal.md`, `docs/models/pooling_models/`, `docs/usage/security.md`; projects *vLLM-Omni* and *Semantic Router*.
- **SGLang:** documentation on VLM queries and performance tuning, DP for the encoder, EPD disaggregation, embedding, rerank, classification, and reward models; `srt/multimodal/`, `multimodal_gen/`.
- **In this database:** File 03 §8 (hash keys), File 08 §10 and §16 (namespaces, cache size), File 10 §10.3 (attention variants), File 13 (long contexts), File 15 (disaggregation).
