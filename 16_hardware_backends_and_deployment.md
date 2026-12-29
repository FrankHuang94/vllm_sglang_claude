# Hardware for LLM Inference: Choosing, Comparing, and Deploying

> **Audience & scope:** Everyone who has to buy, rent, or operate accelerators for inference. This file explains how to read data sheets, compares current hardware from NVIDIA, AMD, Google, AWS, and others, describes racks and SRAM-based systems, shows which engine supports what, and gives a procedure for choosing. Kernels are the subject of File 10, and cost models are continued in File 20.
>
> **Checked against:** Vendor specification pages, vLLM 0.36.0 and SGLang 1.0.1 documentation. Prices are market indications from December 2026. Last revised 2026-12-29.

---

## 1. Four Numbers and Their Traps

For inference, four properties of an accelerator count:

| Property | Determines | Because |
|---|---|---|
| Memory **bandwidth** | Decode speed | Each step reads weights and KV |
| Memory **capacity** | Model size, number of concurrent users | Weights and KV must fit |
| **Compute** in the precision you use | Prefill speed, MoE and MLA decoding | Matrix products |
| **Interconnect** | How many devices work together well | Tensor and expert parallelism |

Data sheets present each of them as favourably as possible. Typical traps:

- **Sparse figures.** NVIDIA often states tensor performance "with sparsity", which assumes that half of the values are zero. LLM weights are not. H100's "3,958 TFLOPS FP8" are 1,979 dense. Always look for the footnote, and halve.
- **Precision.** Peak values refer to the lowest precision. An FP4 figure is of no use to an FP8 model.
- **Bidirectional bandwidth.** "NVLink 900 GB/s" means 450 in each direction.
- **Per chip, module, server, or rack?** A rack with 1.4 exaFLOPS contains 72 packages.
- **Announced versus shipped.** Rubin's memory bandwidth was announced at 22 TB/s per GPU, and the shipping product states 19.2.

**The ratio of compute to bandwidth** shows the character of a chip. H100 with FP8 has `1,979 / 3.35 = 591` operations per byte, H200 412, and the older A100 with BF16 156. With every generation since, compute has grown faster than bandwidth. *An algorithm that was balanced on A100 is limited by memory today.*

---

## 2. NVIDIA Data-Center GPUs

All values dense, per GPU:

| GPU | Year | Memory | Bandwidth | BF16 | FP8 | FP4 | NVLink (both directions) |
|---|---|---|---|---|---|---|---|
| A100 SXM | 2020 | 80 GB HBM2e | 2.0 TB/s | 0.31 PF | – | – | 600 GB/s |
| H100 SXM | 2022 | 80 GB HBM3 | 3.35 TB/s | 0.99 PF | 1.98 PF | – | 900 GB/s |
| H200 SXM | 2024 | 141 GB HBM3e | 4.8 TB/s | 0.99 PF | 1.98 PF | – | 900 GB/s |
| B200 | 2025 | 180 GB HBM3e | 7.7 TB/s | about 2.3 PF | 4.5 PF | 9 PF | 1.8 TB/s |
| B300 | 2025 | 288 GB HBM3e | 8 TB/s | about 2.3 PF | 4.5 PF | 13.5 PF | 1.8 TB/s |
| Rubin | 2026 | 288 GB HBM4 | 19.2 TB/s | 4 PF | 17.5 PF | 35 PF | 3 TB/s |

What each step meant for inference:

**A100.** No FP8. Many kernels of today do not support it, or only in slow variants. It still serves small models at low prices.

**H100.** FP8, asynchronous memory copies, and warp-group instructions, without which FlashAttention-3 would not exist (File 10 §7). The most widespread inference GPU, and the reference for examples in this database.

**H200.** The same chip with 76% more memory and 43% more bandwidth. For decoding and long contexts, it is clearly better, and for prefill it is identical.

**B200.** Two dies in one package. FP4 with block scaling (NVFP4) halves weights again. The package needs liquid cooling or generous air cooling.

**B300.** More memory and more FP4 compute, at the expense of double precision. The bandwidth hardly changed. For decoding a model that already fits into B200, it is not faster. It holds more KV.

**Rubin.** HBM4 more than doubles the bandwidth, the largest step in years for decoding. Sold primarily as a complete rack, in volume since autumn 2026.

**GH200 and GB200** combine GPU and Arm CPU with 900 GB/s NVLink-C2C. For engines, this makes host memory much more valuable. Offloading KV is about seven times faster than via PCIe 5.0. Remember that containers need Arm builds.

---

## 3. Racks

Since GB200 NVL72, NVIDIA's largest systems have been *racks* in which 72 GPUs form a single NVLink domain. Every GPU reaches every other one at full NVLink speed.

| Rack | Memory | Aggregate bandwidth | FP8 (dense) | Scale-up network |
|---|---|---|---|---|
| GB300 NVL72 | 20 TB | 576 TB/s | about 360 PF | 130 TB/s |
| Vera Rubin NVL72 | 20.7 TB | about 1,400 TB/s | 1,260 PF | about 220 TB/s |
| AMD Helios (72 × MI455X) | 31 TB | about 1,680 TB/s | 1,440 PF | 260 TB/s |

**Who needs a rack?** Models with more than about one trillion parameters and wide expert parallelism (File 15 §21). A 70B model runs just as well on a server with eight GPUs. For it, a rack is merely a convenient way of buying 72 GPUs.

**What changes in operation.** The unit of failure grows, power (120 kW and more) and liquid cooling become construction projects, and partial use must be planned: several models or replicas share the rack. Schedulers must know the topology. A replica whose GPUs are spread across two racks loses the advantage entirely.

---

## 4. Smaller NVIDIA Products

| Product | Memory | Bandwidth | Compute (dense) | Suitable for |
|---|---|---|---|---|
| L40S | 48 GB GDDR6 | 0.86 TB/s | FP8 0.73 PF | Models of 7B to 14B, embeddings, vision |
| RTX PRO 6000 Blackwell | 96 GB GDDR7 | 1.8 TB/s | FP4 about 2 PF | Models up to 120B MoE for small groups |
| DGX Spark | 128 GB LPDDR5X | 0.27 TB/s | FP4 0.5 PF | Development, large MoE models for one person |
| Jetson | up to 128 GB | below 0.3 TB/s | | Robots, devices |

These cards have no NVLink. Tensor parallelism over PCIe costs more, though both engines support it. Their weakness is bandwidth: four L40S together reach the bandwidth of one H100 with four times the capacity.

*MoE models fit them surprisingly well.* gpt-oss-120b reads only about 3 GB of active weights per token in FP4. On DGX Spark, that gives a theoretical limit of `273 / 3 = 90` tokens per second for a single user, while a dense 70B model in FP8 gets fewer than 4.

---

## 5. AMD

| GPU | Memory | Bandwidth | FP8 dense | Remarks |
|---|---|---|---|---|
| MI300X (2023) | 192 GB HBM3 | 5.3 TB/s | 2.6 PF | Eight compute dies, eight HBM stacks |
| MI355X (2025) | 288 GB HBM3e | 8 TB/s | about 5 PF | On a par with B200 on paper, more memory |
| MI455X (2026) | 432 GB HBM4 | 23.3 TB/s | 20 PF | 72 per Helios rack, shipping since the second half of 2026 |

AMD's constant argument is *memory*. MI300X held a 70B model in BF16 on a single GPU when competitors needed two.

**Software** has become the smaller problem. ROCm wheels exist for vLLM, SGLang provides images, and both projects test on AMD hardware. RCCL replaces NCCL, HIP replaces CUDA, and AITER delivers tuned kernels (File 10 §23). The statement "AMD reaches 85 to 90% of CUDA performance", still found in many places, is meaningless in this generality. For some models AMD leads, and for others an important kernel is missing and the result is half. Public benchmarks such as InferenceX show both for current software versions.

**Checklist for AMD:** Is *your* architecture in the list of tested models? Is there a tuned attention kernel for it? Does your quantization format work (FP8 and MXFP4 do, others often not)? Do LoRA and speculative decoding work in combination? One afternoon of testing answers this.

---

## 6. Google TPU

| Chip | Memory | Bandwidth | FP8 | Remarks |
|---|---|---|---|---|
| Ironwood (TPU7x) | 192 GiB | 7.4 TB/s | 4.6 PF | Up to 9,216 chips in a pod |
| TPU 8i | 288 GB | 8.6 TB/s | | For inference, with 384 MB SRAM on the chip |
| TPU 8t | 216 GB | 6.5 TB/s | | For training |

TPUs are available in Google Cloud and, increasingly, in partners' data centers. Programs are compiled in advance for fixed shapes, so engines pad to a few sizes. The first start takes long, because many variants have to be compiled. A persistent compile cache is mandatory.

vLLM supports TPUs through a plugin (*tpu-inference*, which unites JAX and PyTorch models). SGLang offers two backends, SGL-JAX and SGLang-TorchTPU, the latter with its focus on Ironwood. Both cover popular models and lag behind the main projects in functions. Google's networks form a three-dimensional torus and not a switch. Collective operations between neighbours are cheap, and all-to-all over large distances is less so.

---

## 7. AWS Trainium and Inferentia

| Chip | Memory | Bandwidth | FP8 |
|---|---|---|---|
| Inferentia2 (inf2, up to 12 chips) | 32 GB per chip | 0.8 TB/s per chip | – |
| Trainium2 | 96 GB | 2.9 TB/s | |
| Trainium3 | 144 GB | 4.9 TB/s | 2.52 PF |

AWS now recommends Trainium for LLM inference. The name is misleading, and Inferentia2 is of interest only for small models. The *Neuron SDK* compiles models, and a vLLM plugin connects both. A decode system with SRAM, *Trainium3SR*, has been announced.

The argument is price and availability inside AWS. The effort lies in the compiler: unusual models require work that would not arise on GPUs. Trainium is attractive if you run a *few standard models in large volume* on AWS, and less so if you change models every month.

---

## 8. SRAM-Based Systems

HBM delivers a few terabytes per second. On-chip SRAM delivers a hundred times as much and holds a hundredth.

**Groq and NVIDIA LPX.** Groq's processors (LPU) keep all weights in SRAM and execute a plan fixed at compile time. Following a license agreement at the end of 2025, NVIDIA offers the technology as *Groq 3 LPX*: 256 LPUs per rack, each with 500 MB of SRAM at 150 TB/s. In total, 128 GB at 40 PB/s, plus 12 TB of DDR5. The rack is connected to a Vera Rubin NVL72, and both compute *every layer jointly* during decoding.

**Cerebras** uses an entire wafer as one chip with 44 GB of SRAM. It is offered mainly as a service.

**What are they good for?** The time for one step is limited by reading the weights. If 60 GB of active weights are spread over a rack with 40 PB/s, reading takes 1.5 µs and is no longer the limit. Communication and dependencies are. Such systems deliver *thousands* of tokens per second to a single user, several times the best that GPUs can do.

**What does it cost?** 128 GB per rack do not hold a trillion-parameter model. KV and most of the weights must live elsewhere, hence the coupling with GPUs. Throughput per dollar is lower than on GPUs with large batches. The market is the *fast tier*: coding agents, voice, and trading, where customers pay several times the price for speed.

(Statements such as "Groq has 750 GB/s on-chip memory", still found on the web, confuse terabytes with gigabytes or generations with one another.)

---

## 9. Intel, Huawei, and Others

**Intel.** Gaudi 3 has 128 GB of HBM2e at 3.7 TB/s. The vLLM plugin is maintained, and the product line has no direct successor. Intel's plans concentrate on GPUs: *Crescent Island*, with 160 GB of LPDDR5X, is intended for inexpensive inference. Buy Gaudi today only with a clear view of its remaining life.

**Huawei Ascend.** In China, it is the most important alternative to NVIDIA. The 950 generation separates the phases: 950PR for prefill, with about 1 PF FP8 and 1.4 to 1.6 TB/s, and 950DT for decoding, with 144 GB at about 4 TB/s according to the manufacturer. Both engines support Ascend, vLLM through the *vllm-ascend* plugin and SGLang through its own backend. Many Chinese models are optimized for Ascend from the day of their release.

**Further plugins** exist for Cambricon, Moore Threads, IBM Spyre, Rebellions, and others.

**CPUs.** Servers with AMX and fast memory reach 0.5 TB/s and are enough for small models, embeddings, and batch work at night. Both engines have CPU backends. For large MoE models on CPU plus GPU, *KTransformers* and paged experts in SGLang are the usual ways (File 09 §26).

---

## 10. Local Machines

**Apple.** Mac Studio with M5 Ultra offers up to 512 GB of unified memory at 1.2 TB/s, and M5 Max 614 GB/s. GPU and CPU share it without copies. Large MoE models that would otherwise require a server run on a desk, at the speed for *one* person. Prefill was the weak point, and the neural accelerators in the M5 GPU improve it considerably.

**Software.** *llama.cpp* and tools based on it (Ollama, LM Studio) dominate, together with Apple's own *MLX*. vLLM is available through the *vllm-metal* plugin and SGLang through its MLX backend. They pay if an application needs the same API and several concurrent agents.

**When is local operation sensible?** For privacy, development, work without a network, and curiosity. Rarely for cost. A machine for $10,000 that answers one user at 40 tokens per second produces, at full use, 100 million tokens per month. An API sells that many from a small open model for about a hundred dollars.

---

## 11. Software Support

As of December 2026:

| Hardware | vLLM | SGLang | TensorRT-LLM |
|---|---|---|---|
| NVIDIA from Hopper | Core | Core | Core |
| NVIDIA Ampere | Mostly | Mostly | Yes, without FP8 |
| AMD MI300, MI350 series | Core | Core | – |
| Google TPU | Plugin | Separate backends | – |
| AWS Trainium | Plugin | – | – |
| Intel Gaudi | Plugin | – | – |
| Intel GPU | Core, basic functions | Backend | – |
| Huawei Ascend | Plugin | Backend | – |
| Apple | Plugin | MLX backend | – |
| CPU | Core | Backend | – |

"Core" means: tested in the main repository on every change. "Plugin" means its own repository, its own release schedule, and usually one to three months of delay for new functions.

**The practical question is never "is it supported?"** but "which *functions* are supported for my model?" Prefix caching, FP8 KV, speculative decoding, LoRA, multimodal input, structured output, disaggregation: ask for each one, in *combination*. The matrix for plugins has many gaps.

---

## 12. A Comparison by Calculation

Llama-3.3-70B in FP8 at average context lengths of 2,150 tokens. We assume 60% of peak bandwidth and compute *for every device*. TPOT is limited to 50 ms.

| Unit | Concurrent streams | Limited by | Decode tokens/s | Prefill tokens/s | Step for one user |
|---|---|---|---|---|---|
| 2 × H100 | 211 | Memory | 5,900 | 17,000 | 17 ms |
| 1 × H200 | 161 | Memory | 3,700 | 8,500 | 24 ms |
| 1 × B200 | 263 | Memory | 7,500 | 19,300 | 15 ms |
| 1 × B300 | 483 | Latency | 9,700 | 19,300 | 15 ms |
| 1 × Rubin | 545 | Memory | 23,600 | 75,000 | 6 ms |
| 1 × MI300X | 253 | Latency | 5,100 | 11,100 | 22 ms |
| 1 × MI355X | 483 | Latency | 9,700 | 21,400 | 15 ms |
| 1 × Ironwood | 331 | Memory | 7,900 | 19,700 | 16 ms |
| 1 × Trainium3 | 169 | Memory | 3,800 | 10,800 | 24 ms |
| 4 × L40S | 96 | Latency | 1,900 | 12,400 | 34 ms |

What can be read from it:

- **One B200 beats two H100.** The two H100 hold fewer streams *and* need tensor parallelism, whose cost is not even included here.
- **B300 improves only what memory limits.** Streams rise from 263 to 483 and tokens by 29%.
- **MI355X and B300 are equal on paper.** Software and price decide.
- **Rubin is limited by memory capacity** for this model. Its bandwidth would carry 1,400 streams.
- **Four L40S** are a bad decode machine and a respectable prefill machine.

*The equal efficiency of 60% is an assumption and not a result.* Replace it by measurements, because the actual ranking depends on them. The table shows what is possible, and File 11 shows how to find out what is real.

---

## 13. Price per Resource

Rental prices per GPU and hour in December 2026, mid-range of public indices. They rose during 2026, against the trend of earlier years.

| | $/hour | $ per TB/s | $ per PF FP8 | $ per 100 GB |
|---|---|---|---|---|
| H100 | 3.00 | **0.90** | **1.52** | 3.75 |
| H200 | 5.00 | 1.04 | 2.53 | **3.55** |
| B200 | 8.40 | 1.09 | 1.87 | 4.67 |
| B300 | 10.60 | 1.32 | 2.36 | 3.68 |

Surprisingly, the oldest GPU is cheapest per unit of bandwidth and compute. This is no contradiction to the enthusiasm for new hardware:

- **Latency.** Two H100 are not one faster GPU. If you need 15 ms per token, no number of cheap GPUs helps beyond a certain TP degree.
- **FP4.** With an FP4 model, B200 doubles its effective bandwidth for weights and has twice the compute, and its price per unit is halved.
- **Large models.** Few GPUs with much memory mean less communication.
- **Power and space.** Those who own data centers count tokens per watt, and there each generation wins by a factor of two or more.

With the chat workload and the table in §12, one million output tokens (including their prompts) cost $0.94 on H100, $1.12 on B200, $1.32 on B300, and $1.47 on H200, at full utilization and in FP8. *For a 70B model in FP8 without strict latency targets, H100 is still a rational choice in December 2026.* With FP4 or an MoE model, the order changes.

---

## 14. Buy, Rent, or Use an API?

**An API** if you need fewer than about one replica's worth of tokens, or if demand fluctuates strongly. Utilization is somebody else's problem.

**Rent** if you need control over model, data, or latency, and your demand changes within a year. Mix commitments (cheap, for the base) with on-demand capacity (for the peak).

**Buy** if your demand is stable for three years and you can operate data centers. A calculation for a server with eight H200:

| | Per year |
|---|---|
| Purchase of $300,000 over 4 years | $75,000 |
| Power: 8 kW with cooling at $0.10 per kWh | $7,000 |
| Space, network, spare parts | $20,000 |
| Share of staff | $25,000 |
| **Sum** | **$127,000** |
| Per GPU and hour at 100% availability | **$1.81** |
| Rent for comparison | $5.00, or $350,000 per year |

(Illustrative figures.) Buying appears to cost a third. But rent ends when you want it to. If the hardware is used at only 40%, the effective price is $4.53, and technological progress devalues it: whoever bought A100 in 2022 for four years was unable to use FP8 at all.

---

## 15. Test Before You Commit

A procedure for two weeks:

1. **Define the workload** from logs: lengths, hit rate, arrival pattern (File 11 §15 and §16).
2. **Calculate** a table like §12 for your model. Exclude hardware that cannot meet the target even in theory.
3. **Rent one unit** of each of the two or three remaining candidates. A few hundred dollars protect against a decision worth millions.
4. **Check correctness first:** an evaluation set and a comparison of log-probabilities. Kernels for rare combinations occasionally return wrong results.
5. **Measure decode bandwidth and prefill rate** separately (File 11 §4), and compare them with the calculation. Below 40% efficiency, a kernel is missing.
6. **Load curve** with your workload and your SLO, with all features that you will need.
7. **Operation:** start-up time, driver updates, monitoring, behaviour after an error.
8. **Compute the price** per million tokens at *your* average utilization.

**Negotiate with the results.** Suppliers of alternatives often help with tuning and deliver patches within days if they see a serious customer with a reproducible benchmark.

---

## 16. Deployment Notes

**Topology.** `nvidia-smi topo -m` shows which GPUs, network cards, and CPU sockets belong together. A process bound to the wrong socket loses transfer speed. In virtual machines, check that GPU-direct RDMA is really active.

**Drivers and containers.** The host needs only the driver and the container toolkit, and the CUDA libraries are in the image. A new image can require a newer driver. Update drivers before engines, node by node.

**Shared memory.** Multi-process engines need a large `/dev/shm`. Containers default to 64 MB. Set `--ipc=host` or a sufficient size.

**Partitioning.** MIG divides a GPU into isolated parts, which is good for small models and embeddings. Two engines on one GPU without MIG disturb each other.

**Health.** Watch ECC errors, temperature, clock reductions, and NVLink errors. A single throttled GPU slows down its entire TP group, and the symptom is "replica 7 is 20% slower than the others". Run a two-minute test before a node takes up service.

**Power limits.** File 11 §30 showed that decoding loses little speed with less power.

**Storage.** A 700 GB model at 2 GB/s takes six minutes to load. Local NVMe drives in RAID deliver 20 GB/s and more. Fast weight loading from a neighbour is described in File 19.

---

## 17. Which Hardware for Which Task?

| Task | Reasonable first candidate | Reason |
|---|---|---|
| Models up to 14B, moderate load | L40S, RTX PRO 6000, a MIG slice | Price |
| 30B to 120B, MoE, FP4 | B200, RTX PRO 6000 | FP4 |
| 70B dense, chat | H100 pairs, B200, MI355X | Bandwidth per dollar |
| Long contexts | B300, MI355X, H200 | Capacity |
| 700B MoE | 8 × B300, 8 × MI355X | Fits into one server |
| Over 1.5T MoE | NVL72, Helios | Wide EP |
| Extreme speed per user | LPX, Cerebras (as a service) | SRAM |
| Embeddings, reranking | L40S, older GPUs | Compute, no KV |
| Batch at night | Whatever is idle | |
| Few models, high volume, in a cloud | TPU, Trainium | Price, availability |
| Local, one person | Mac Studio, DGX Spark | Capacity |

---

## 18. Frequently Asked Questions

**Is NVIDIA the only safe choice?** It is the choice with the fewest surprises. AMD is a realistic alternative for mainstream models, and TPU for users of Google Cloud with staff for it. A second supplier also improves your negotiating position.

**Can I mix GPU types in one replica?** Do not. The slowest one sets the pace. Different types in different replicas behind one router are fine if the router considers their capacity.

**How many tokens per second does GPU X deliver?** Without model, precision, lengths, and latency target, there is no answer. With them, §12 gives an upper bound in one minute.

**Should I wait for the next generation?** There will always be one. Calculate whether your present need pays for itself within 12 to 18 months. If not, rent.

**Is water cooling unavoidable?** For racks, yes. Eight-GPU servers with air cooling still exist up to the B300 class, at considerable noise and power.

**Will CPUs or phones take over inference?** For small models on personal data, partly. Large models need bandwidth, and bandwidth costs power.

---

## 19. Key Takeaways

1. **Bandwidth for decoding, compute for prefill, capacity for users and context.** Read data sheets dense and in your precision.
2. **Memory grew more slowly than compute** until HBM4. Rubin and MI455X change the picture.
3. **Racks are for giant MoE models.** Everything else runs on servers.
4. **SRAM systems buy speed per user,** not cheap tokens.
5. **Support is a matrix of model × feature × hardware.** Test your cell.
6. **The oldest GPU can be the cheapest** per token when latency is not critical, and utilization outweighs the choice of GPU.
7. **Rent, measure, then decide.**

---

## 20. Source Pointers

- **NVIDIA:** product pages for A100, H100, H200, L40S, DGX B300, GB300 NVL72, Vera Rubin NVL72, LPX, RTX PRO 6000, DGX Spark.
- **AMD:** Instinct MI300X, MI355X, MI455X. **Google:** Cloud TPU documentation (TPU7x, TPU 8). **AWS:** Trainium and Inf2 pages. **Apple:** Mac Studio announcement, August 2026.
- **Software:** vLLM installation guide and plugin documentation; SGLang hardware platform guides; InferenceX by SemiAnalysis.
- **In this database:** File 01 (roofline), File 05 (parallelism), File 10 §23 (AMD kernels), File 11 (measuring, cost), File 15 §6 and §21 (mixed hardware, racks), File 19 (operation), File 20 (market).
