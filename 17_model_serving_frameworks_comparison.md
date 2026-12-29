# Inference Frameworks Compared: vLLM, SGLang, TensorRT-LLM, and the Rest

> **Audience & scope:** Teams that have to choose an engine, defend a choice made earlier, or migrate from one engine to another. This file describes the character of each important framework, compares vLLM and SGLang in detail, covers local engines and the orchestration layer, and contains a translation table for configuration options.
>
> **Checked against:** vLLM 0.36.0, SGLang 1.0.1, TensorRT-LLM 1.3.0, Dynamo 1.8.0, and the project pages of the others in December 2026. Performance rankings change monthly and are deliberately not given as figures. Last revised 2026-12-29.

---

## 1. The Landscape in One Table

| Framework | Type | Status, December 2026 | Best at |
|---|---|---|---|
| **vLLM** | Server engine | Very active, PyTorch Foundation | Breadth of models and hardware, ecosystem |
| **SGLang** | Server engine | Very active, hosted by LMSYS | Large MoE models, prefix-heavy traffic, RL |
| **TensorRT-LLM** | Server engine | Active, NVIDIA | NVIDIA's newest hardware |
| **LMDeploy** | Server engine | Maintained, fewer releases | Models of the InternLM family |
| **MAX** (Modular) | Server engine | Active, own license | Portability through a compiler |
| **TGI** (Hugging Face) | Server engine | **Maintenance only** | Existing installations |
| **DeepSpeed-MII** | Server engine | No release since March 2025 | History |
| **llama.cpp**, **Ollama** | Local engine | Very active | Laptops, single users, GGUF |
| **MLX** | Local engine | Active, Apple | Apple hardware |
| **MLC-LLM** | Compiler | Active | Phones, browsers |
| **KTransformers** | Hybrid CPU and GPU | Active | Huge MoE models on small machines |
| **Dynamo**, **llm-d** | Orchestration | Very active | Fleets, disaggregation, routing |
| **KServe**, **Ray Serve**, **BentoML**, **Triton** | Platform | Active | Deployment of models of all kinds |

Three layers must not be confused. An *engine* turns tokens into tokens on one group of GPUs. An *orchestrator* distributes requests over many engines. A *platform* handles deployment, versions, and access rights. Questions such as "vLLM or Triton?" or "SGLang or Dynamo?" compare different layers. The usual answer is *both*.

---

## 2. What to Compare

Benchmarks answer one question of about ten:

1. **Is my model supported,** in my quantization, on my hardware?
2. **Are the features there that I need,** in combination? (LoRA with speculation, structured output with reasoning, multimodal with disaggregation.)
3. **Performance** at *my* latency target.
4. **How soon** do new models work? On the day of release, or months later?
5. **Operation:** start time, metrics, stability, error messages.
6. **Extensibility:** can my team read and change the code?
7. **License and governance.**
8. **Community:** will somebody answer?
9. **Commercial support,** if required.
10. **How difficult is leaving?**

Weight these points *before* you begin with measurements. Otherwise, the easily measurable ones win.

---

## 3. vLLM

**Origin and governance.** Begun in 2023 at UC Berkeley with PagedAttention (File 03). Since May 2025, a project of the PyTorch Foundation under the Linux Foundation. Contributions come from thousands of individuals and from practically all chip manufacturers. The founders set up the company *Inferact* in January 2026.

**Character.** vLLM wants to be the *standard interface* between models, hardware, and applications. This explains many decisions: a stable plugin system, layers of abstraction, defaults that work everywhere, extensive documentation.

**Strengths**

- The widest range of models and hardware. Many model providers name vLLM first in their instructions.
- The unified scheduler, which mixes prefill and decoding (File 04).
- `torch.compile` as a common basis for optimization.
- Integrations: llm-d, KServe, Ray, Kubernetes operators, cloud providers.
- Also usable as a library, for batch jobs and RL.

**Weaknesses**

- Abstraction costs. Reading the path of a request requires patience.
- A release every two or three weeks, with occasional regressions. Pin versions.
- Plugins lag behind the core.

---

## 4. SGLang

**Origin and governance.** Published at the end of 2023 as a language for structured programs with RadixAttention (File 08). Today, the language is a side aspect and the runtime the main thing. Hosted by the non-profit LMSYS. The company *RadixArk*, founded by core developers, was financed in May 2026. Version 1.0 appeared on 1 December 2026.

**Character.** SGLang wants to be *fast on what matters now*. New ideas land quickly, often in cooperation with model developers. The code is direct and less abstract.

**Strengths**

- Very good support of the largest MoE models: wide expert parallelism, DP attention, disaggregation, load balancing (File 09).
- Prefix caching as the foundation, with a three-level hierarchy (HiCache).
- Widely used in RL. *Miles*, *slime*, and others build on it.
- Specialized features such as HiSparse, paged experts, and session caches.

**Weaknesses**

- Fewer models and hardware platforms outside the mainstream.
- More options that must be understood, and sometimes interact unexpectedly.
- Documentation is good for the flagship models and thinner elsewhere.

---

## 5. vLLM and SGLang Side by Side

### 5.1 How they behave

File 09 §36 compared the architectures. The effects on users:

| Situation | vLLM | SGLang |
|---|---|---|
| A long prompt arrives | Its chunks are mixed into decode steps. Running streams slow down moderately | Chunks run as separate steps by default. Running streams pause, and the new request starts sooner |
| Memory is nearly full | Admits, preempts later | Estimates in advance, admits more cautiously |
| New model of an unusual kind | Often runs through the Transformers backend | Often runs through the Transformers backend |
| Shared prefixes | Blocks of 64 tokens | Pages, depending on the backend from 1 token |
| Default configuration | Conservative and universal | Tuned for throughput on large GPUs |

### 5.2 Features

| | vLLM 0.36 | SGLang 1.0 |
|---|---|---|
| OpenAI API, Responses, tools, reasoning | Yes | Yes |
| Anthropic-compatible API | Yes | Yes |
| Structured output | XGrammar, guidance, outlines | XGrammar, llguidance, outlines |
| Speculation: MTP, EAGLE-3, block drafters | Yes | Yes |
| FP8 KV | Yes | Yes |
| Host and storage cache | Connectors, offloading, LMCache, Mooncake | HiCache with several backends |
| Disaggregation | Connectors, "experimental" in the documentation | Mode of the server, own router |
| Encoder disaggregation | Yes | Yes |
| DP attention, wide EP, EPLB | Yes | Yes |
| LoRA, several adapters | Yes | Yes |
| Embedding, scoring, reranking | Broad | Broad |
| Deterministic mode | Yes | Yes |
| Image, video, and speech generation | Separate project vLLM-Omni | SGLang Diffusion and others |

Two years ago, this table would have had many gaps on either side. *Today, a missing feature is rarely the reason for a decision.* What remains different is maturity: on which side has a combination been used in production by large users?

### 5.3 Performance

Published comparisons contradict each other. The reasons are known: different versions, one side tuned and the other not, different defaults (File 11 §21). Differences between 0 and 30% in either direction are normal, and they depend on the model, the hardware, and the month.

A few tendencies have a structural basis:

- *Many short requests with high concurrency:* host overhead counts. Both have overlap scheduling, and small differences remain.
- *Newest large MoE models:* whoever has cooperated with the model's authors leads for some weeks.
- *Strict pauses between tokens:* mixing by default helps vLLM. SGLang needs `--enable-mixed-chunk` or disaggregation.
- *Unusual hardware:* whoever has the native backend wins by a wide margin.

### 5.4 How to decide

Choose **vLLM** if you serve many different models, need several hardware platforms, use a platform that integrates it, or have no special reason for anything else.

Choose **SGLang** if you serve one of the large MoE models at scale, have extreme prefix reuse, do RL, or want to change the engine yourself.

**If both are possible,** choose the one with which your team already has experience. The difference between a well-operated and a badly operated engine exceeds the difference between the two engines by far.

---

## 6. TensorRT-LLM

Many descriptions, including earlier versions of this one, are out of date. Here is the state of affairs:

- It is developed **publicly on GitHub** under the Apache 2.0 license. Some lower-level components, such as TensorRT itself, are proprietary.
- It is **based on PyTorch**. The earlier way, in which `trtllm-build` compiled a model into a static engine for 10 to 30 minutes, has been removed: version 1.3 of November 2026 dropped the TensorRT backend. Models start as in other engines, with `trtllm-serve` or the `LLM` class.
- Its fastest kernels, *TRTLLM-gen*, are also used by vLLM and SGLang through FlashInfer (File 10 §10). The lead in kernels has thus become smaller.

**Strengths.** First and best support for new NVIDIA hardware: it supported Rubin before the others. Close integration with Dynamo. Many techniques appear here first, such as Helix context parallelism. Commercial support exists through NVIDIA.

**Weaknesses.** NVIDIA only. Fewer models, and support for Hopper and older hardware receives less attention with new models. A smaller outside community.

**When?** If you run mainstream large models on Blackwell or Rubin, want the last few percent, and accept being bound to one manufacturer. It belongs in the comparison in this case. Otherwise, hardly.

---

## 7. TGI and Migration From It

Text Generation Inference made the model hub's models servable in production in 2023 and was a pioneer in many respects. Since December 2025, it has been in **maintenance mode**. Hugging Face accepts only small corrections and recommends vLLM and SGLang, and for local use llama.cpp or MLX.

**Do not start new projects with it.** Existing installations should migrate, since new models will no longer be supported. The way is short:

1. Applications that use `/v1/chat/completions` only need a new address.
2. Applications with TGI's own `/generate` endpoint need a rewrite of the calls: `inputs` becomes `prompt`, `max_new_tokens` becomes `max_tokens`, and so on.
3. Translate limits: `--max-total-tokens` corresponds to the maximum model length, `--max-batch-prefill-tokens` to the token budget.
4. Compare the outputs, since chat templates and default sampling values can differ.

An important legacy remains: the idea that model code should come from the *Transformers* library and that engines only replace attention and parallel layers. Both large engines use this as a fallback for new architectures (File 06).

---

## 8. Further Server Engines

**LMDeploy** (Shanghai AI Laboratory) has two engines: *TurboMind*, written in C++ and very fast for the models it supports, and a PyTorch engine for the rest. It is a solid choice for InternLM and InternVL models. Its community is considerably smaller.

**DeepSpeed-MII** (Microsoft) was important in 2023 for dynamic batching with split prompts, an idea close to chunked prefill. It has had no release since March 2025.

**MAX** (Modular) builds on its own compiler and the Mojo language and promises equal code for NVIDIA, AMD, and others. The license is not a classic open-source one. Interesting if portability of *your own* kernels matters.

**Inference inside the clouds.** Google, AWS, and the large laboratories run their own engines. Some publish parts, for example DeepSeek its kernels and communication libraries, whose ideas have flowed into both open engines.

---

## 9. Local Engines

**llama.cpp** is a C++ program without large dependencies. It runs on CPUs, Apple GPUs, NVIDIA, AMD, and Vulkan devices. The GGUF format combines weights, tokenizer, and metadata in one file, with quantization from 2 to 8 bits. Its server can process several requests in parallel with a shared cache. It is made for one to a few users.

**Ollama** and **LM Studio** provide convenience: model download, automatic settings, a simple API. Ollama started on llama.cpp and has its own engine for newer models.

**MLX** is Apple's framework, with `mlx-lm` as its LLM library.

**How large is the gap to a server engine?** For *one* user on the same GPU, small. Both are limited by memory bandwidth. For 50 simultaneous users, large. Server engines batch, share memory in pages, and cut prompts into chunks. Expect a factor of 5 to 20. The frequent mistake is therefore not the use of Ollama. It is the use of Ollama for a team of a hundred.

**A typical way:** prototype locally with Ollama, then move to vLLM or SGLang. As all of them offer an OpenAI-compatible API, the application changes only its address. Attention: Ollama often uses 4-bit weights and a short default context. Quality can differ from the server version, in both directions of surprise.

---

## 10. Phones, Browsers, and Hybrid Machines

**MLC-LLM** compiles models with TVM for phones, browsers (WebGPU), and desktop computers. If a model must run *inside* an application on the user's device, it is a leading candidate, along with the platforms' own frameworks.

**KTransformers** computes attention and frequently used experts on a GPU and the remaining experts on the CPU with AMX. It makes models of several hundred billion parameters usable on a workstation with 512 GB of RAM and one GPU, at 10 to 20 tokens per second for one user. SGLang integrates it as a backend.

---

## 11. The Orchestration Layer

As soon as there is more than one replica, somebody has to decide which request goes where.

| Tool | What it does | Fits |
|---|---|---|
| **sgl-router** | Cache-aware routing, PD pairs, tokenization | SGLang fleets, simple installation |
| **vLLM Production Stack** | Helm charts, router, monitoring | vLLM on Kubernetes |
| **llm-d** | Routing in the Kubernetes gateway, disaggregation, wide EP | Large Kubernetes platforms |
| **NVIDIA Dynamo** | Router with global cache index, planner, memory management | Disaggregation at scale |
| **AIBrix** | LoRA management, autoscaling, routing | Kubernetes, many adapters |
| **KServe** | Standard interface for models in Kubernetes, uses llm-d for LLMs | Companies with a platform team |
| **Ray Serve** | Python applications of several models | Pipelines, teams already using Ray |
| **LiteLLM** | Common API for many providers, keys, budgets | Mixture of own and external models |
| **Triton** (NVIDIA Dynamo Triton) | Server for models of all kinds | Existing Triton installations, classic models |

**Advice.** One replica: nothing. Two to ten: an nginx or the engine's own router with prefix awareness. More than ten, or disaggregation: llm-d or Dynamo. File 07 §11 explains why ordinary round-robin routing destroys the prefix cache.

---

## 12. Feature Matrix

| | vLLM | SGLang | TRT-LLM | TGI | llama.cpp |
|---|---|---|---|---|---|
| Continuous batching | ● | ● | ● | ● | ◐ |
| Paged KV, prefix cache | ● | ● | ● | ◐ | ◐ |
| Chunked prefill | ● | ● | ● | – | ◐ |
| Speculative decoding | ● | ● | ● | ◐ | ◐ |
| Structured output | ● | ● | ● | ◐ | ● |
| Multi-LoRA | ● | ● | ● | ◐ | ◐ |
| FP8, FP4 | ● | ● | ● | ◐ | own formats |
| Tensor parallelism | ● | ● | ● | ● | ◐ |
| Wide expert parallelism | ● | ● | ● | – | – |
| PD disaggregation | ● | ● | ● | – | – |
| Multimodal input | ● | ● | ● | ◐ | ◐ |
| AMD GPUs | ● | ● | – | ◐ | ● |
| TPU, Trainium, Ascend | ● plugins | ◐ | – | – | ◐ |
| Apple, CPU | ◐ | ◐ | – | – | ● |
| Models | very many | many | selected | frozen | very many |
| License | Apache 2.0 | Apache 2.0 | Apache 2.0 | Apache 2.0 | MIT |

● complete, ◐ partial or limited, – absent. The matrix is a guide for preselection. Only a test decides.

---

## 13. Moving Between vLLM and SGLang

### 13.1 Options

| Purpose | vLLM | SGLang |
|---|---|---|
| Start | `vllm serve MODEL` | `sglang serve --model-path MODEL` |
| Default port | 8000 | 30000 |
| Maximum length | `--max-model-len` | `--context-length` |
| Tensor parallelism | `--tensor-parallel-size` | `--tp-size` |
| Data parallelism | `--data-parallel-size` | `--dp-size` |
| Pipeline parallelism | `--pipeline-parallel-size` | `--pp-size` |
| Memory share | `--gpu-memory-utilization` (all of the engine's memory) | `--mem-fraction-static` (weights and KV only) |
| Batch limit | `--max-num-seqs` | `--max-running-requests` |
| Token budget | `--max-num-batched-tokens` | `--chunked-prefill-size`, `--max-prefill-tokens` |
| Queue limit | `--max-num-queued-reqs` | `--max-queued-requests` |
| Switch off prefix cache | `--no-enable-prefix-caching` | `--disable-radix-cache` |
| Precision of the KV | `--kv-cache-dtype` | `--kv-cache-dtype` |
| Adapters | `--enable-lora --lora-modules` | `--enable-lora --lora-paths` |
| Speculation | `--speculative-config` (JSON) | `--speculative-algorithm` and others |
| Disaggregation | `--kv-transfer-config` | `--disaggregation-mode` |
| Host cache | `--kv-offloading-size` | `--enable-hierarchical-cache` |
| Tools, reasoning | `--tool-call-parser`, `--reasoning-parser` | the same names, sometimes different values |
| Change model config | `--hf-overrides` | `--json-model-override-args` |
| Metrics | on by default | `--enable-metrics` |

**The most dangerous pair is the memory share.** `0.9` in vLLM includes temporary buffers and graphs. `0.9` in SGLang does not, and the same value can lead to an out-of-memory error. Leave out both at first, and let the engines choose.

### 13.2 API differences

Standard fields are identical. Differences concern extensions:

- *Structured output.* `response_format` with a JSON schema works in both. For regular expressions, vLLM expects `{"structured_outputs": {"regex": …}}`, and SGLang a field `regex`.
- *Extra sampling parameters* such as `top_k`, `min_p`, and `repetition_penalty` are accepted by both as extensions.
- *Default values.* Both read `generation_config.json`. Set temperature and limits explicitly in the application, and you will be independent of it.
- *Usage information.* Both report cached tokens. The place of further details differs.
- *Metric names* differ completely (`vllm:` and `sglang:`). Dashboards must be rewritten, and thresholds re-thought.

### 13.3 Procedure

1. Same image discipline, same weights, same precision.
2. Compare 200 answers at temperature zero, and an evaluation score.
3. Load curve with the real workload.
4. Shadow traffic for a few days, then 5%, 25%, 100% (File 19).
5. Keep the old configuration for two weeks.

Plan one to two weeks for one service. Most of it goes into dashboards, alerts, and habits, and not into the engine.

---

## 14. Running Both

Some larger teams run both on purpose: for example vLLM for the long tail of models and SGLang for the one large MoE model. Advantages are bargaining power, a fallback for errors in one engine, and the best choice per model. The price is double knowledge, double monitoring, double updates.

A reasonable compromise is a **uniform shell**: one gateway, one set of metrics after renaming, one deployment template, one regression test. The engine behind it is a parameter. Then you can switch without political debates, and you *could* run both even if you do not.

---

## 15. Risks

**Speed of change.** Both engines change hundreds of files per week. Options disappear. Of the vLLM flags in older tutorials, `--num-scheduler-steps`, `--swap-space`, and `--speculative-model` no longer exist. Pin versions, read release notes, and update on a fixed schedule, for example every six weeks, after your regression tests.

**Security.** Inference servers have had serious vulnerabilities, among them code execution through unsafely deserialized messages between processes. Never expose internal ports, do not accept model code from unknown sources, and follow the security notices (File 07 §12).

**Commercial interests.** Companies with venture capital stand behind both projects now. So far, both cores have remained under Apache 2.0. Foundations and wide contributor bases reduce the risk of a change of license. Watch which features appear only in commercial editions.

**Correctness.** New models occasionally have subtle errors in the first weeks: a wrong rotary setting, a wrong template. Scores drop by a few points, and nobody notices. Compare with the reference values of the model's authors.

---

## 16. What History Teaches

- **2022–2023:** Orca's iteration-level scheduling and vLLM's paging create the category. TGI and DeepSpeed compete.
- **2024:** SGLang shows the value of prefix trees and low host overhead. TensorRT-LLM leads in raw speed on H100 and requires compiling.
- **2025:** DeepSeek-V3 makes MoE at rack scale the measure of things. FlashInfer and shared kernels level out differences. vLLM is rebuilt from the ground up (V1). TGI retires.
- **2026:** Hybrid architectures, agents, and racks. SGLang reaches 1.0, and TensorRT-LLM gives up its compiler backend. Companies form around the projects.

*Compilation ahead of time lost against flexibility,* since models changed faster than compilers. *Kernels became common property.* And the engines converged: each good idea was in all of them within a year. What remains as a distinction is how quickly the next idea is absorbed, and how reliably the previous ones work.

---

## 17. Three Decisions as Examples

*(Illustrative.)*

**A company with 14 fine-tuned models** of 8B to 32B for internal use, 20 requests per second in total, and a Kubernetes platform. *vLLM with KServe.* Reasons: breadth, LoRA, platform integration. SGLang would also have worked. The platform decided.

**A provider of a coding agent** with one MoE model of 700B parameters on 200 B300 GPUs. Both engines were tuned for a week. Goodput differed by 8%, and one of the two had an error with the tool parser for this model. It was corrected in three days. The team chose *SGLang*, since two of its engineers knew the code, and keeps a tested vLLM configuration as a reserve.

**A hospital** wants to summarize reports on two workstations without an internet connection for eight physicians. The first attempt with *Ollama* was sufficient for a month. When 30 users came, requests queued up. The change to *vLLM* on the same machine took one day and raised throughput by a factor of nine.

---

## 18. Frequently Asked Questions

**Which one is faster?** Measure. Any general answer is out of date by the time you read it.

**Is TensorRT-LLM not always the fastest on NVIDIA?** It was for a long time. Since kernels have been shared, its lead is small for many models, and sometimes the others are ahead.

**Can both use the same model weights?** Yes. Both read Safetensors from Hugging Face and the same quantization formats in most cases (`compressed-tensors`, FP8, MXFP4).

**What about engines for embedding models only?** Text Embeddings Inference (TEI) from Hugging Face is small and quick to start, and it runs on CPUs too. vLLM and SGLang handle the same models with the infrastructure you already have (File 14 §9). For one small embedding model beside an application, TEI is often the simpler choice.

**How large must a performance difference be to justify a change?** Compare it with the effort. A 10% advantage on 8 GPUs saves about $20,000 per year at $3 per GPU and hour, which roughly pays for the change once. On 1,000 GPUs, it is $2.6 million. Small fleets should decide by features and comfort, and large ones should measure continuously.

**Does it make sense to write one's own engine?** For learning, by all means: small educational engines with a few thousand lines exist. For production, only with very special hardware or a very special model.

**How do I follow the development?** Release notes, the blogs of both projects, and InferenceX for performance. An hour per week is enough.

**Will there be only one engine in the end?** Competition has served users well, and both projects have users, money, and different priorities. Much suggests that both will exist for years.

---

## 19. Key Takeaways

1. **Engine, orchestrator, platform:** three layers, three decisions.
2. **vLLM for breadth, SGLang for large MoE models and RL.** Both are good for most purposes.
3. **TensorRT-LLM is open and based on PyTorch** and matters mainly on the newest NVIDIA hardware.
4. **TGI is in maintenance mode.** Migrate.
5. **Local engines are for one user.** The gap appears with concurrency.
6. **Missing features rarely decide any more.** Maturity in your combination does.
7. **Build a uniform shell,** so that the engine remains replaceable.

---

## 20. Source Pointers

- Documentation of vLLM, SGLang, TensorRT-LLM (release notes 1.3), TGI (maintenance notice), LMDeploy, llama.cpp, MLC-LLM, KTransformers, Dynamo, llm-d.
- Orca (OSDI 2022); vLLM and PagedAttention (arXiv 2309.06180); SGLang (arXiv 2312.07104).
- InferenceX for current comparisons.
- **In this database:** File 03 and File 04 (vLLM), File 08 and File 09 (SGLang), File 09 §36 (architecture comparison), File 11 §21 (fair comparison), File 15 §7 (disaggregated systems), File 16 §11 (hardware support), File 19 (rollout), File 20 (companies).
