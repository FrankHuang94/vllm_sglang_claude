# Economics, Market, and Ecosystem of LLM Inference

> **Audience & scope:** Engineers and technical managers who have to connect technical decisions with money. This file covers the cost structure of a token, price trends, the economics of agents and caching, the choice between API and own operation, provider business models, the organizations behind vLLM and SGLang, hardware suppliers, the co-design of models and engines, and the profession of the inference engineer.
>
> **Checked against:** Price lists, project pages, and reports up to December 2026. Company valuations and revenues are reported figures, partly from the companies themselves or from the press, and none of them has been audited here. Nothing in this file is investment advice. Last revised 2026-12-29.

---

## 1. Where the Money Goes

A model is trained once and used for months. For successful models, inference therefore causes the larger part of the lifetime cost. Shares of 80 to 90% are often quoted. Treat them as an order of magnitude, because hardly any operator publishes the real division.

The value chain, from the bottom up:

```
Energy, buildings      →  power is the scarcest resource in many regions
Chips, memory, network →  NVIDIA, AMD, Google, AWS, memory manufacturers
Clouds                 →  hyperscalers, GPU clouds
Engines                →  vLLM, SGLang, TensorRT-LLM: free of charge
Inference providers    →  sell tokens or dedicated capacity
Model developers       →  open weights or their own API
Applications           →  coding, support, search, office
```

The engine is the only layer that costs nothing, and it decides how much the layers above get out of the layers below. If an engine becomes 20% faster, the whole world needs 20% fewer GPUs for the same tokens. This explains why chip manufacturers, clouds, and providers all pay developers to work on two open-source projects.

---

## 2. Anatomy of a Token's Cost

File 11 §7 and §30 derived the cost of a request. In short, for a 70B model on four H100 at $12 per hour:

| Part of a chat request | Server time | Cost |
|---|---|---|
| 2,000 uncached prompt tokens | 50 ms | $0.17 per 1,000 requests |
| 300 output tokens | 25 ms | $0.08 per 1,000 requests |
| 2,000 *cached* prompt tokens | almost 0, plus memory | almost 0 |

Four principles follow, and price lists reflect them:

1. **Output is more expensive than input,** by a factor of 3 to 5, because output tokens cannot be computed side by side.
2. **Cached input is almost free.** Providers charge a tenth to a fiftieth.
3. **Long contexts make output more expensive,** since each step reads more KV. Some providers raise prices above a threshold.
4. **Speed costs.** Small batches give fast tokens and poor utilization. Fast tiers therefore cost two to six times as much.

**Utilization decides everything else.** Hardware costs money at night as well. At 40% average utilization, a token costs 2.5 times as much as at full load.

---

## 3. Prices

### 3.1 List prices

As an example of a low-priced large model, DeepSeek's official prices of December 2026, per million tokens:

| Model | Input, cached | Input, uncached | Output |
|---|---|---|---|
| V4.1-Flash, off-peak | $0.003 | $0.15 | $0.60 |
| V4.1-Flash, peak | $0.006 | $0.30 | $1.20 |
| V4-Pro, off-peak | $0.022 | $0.66 | $1.98 |
| V4-Pro, peak | $0.044 | $1.32 | $3.96 |

Three things are remarkable. Cached tokens cost a fiftieth or a thirtieth. The price depends on the *time of day*, as with electricity. And the largest closed models of other providers cost 10 to 50 times as much per token, so prices reflect quality and market position as much as costs.

### 3.2 What is really paid

List prices say little about bills, because users choose cheaper models and hit caches more often. A study by the gateway provider Requesty (December 2026) measured the traffic of its own customers. The average paid price per million tokens fell from $1.89 in December 2025 to $0.35 in November 2026, by 81%. The authors attribute about 55% of this to caching, 25% to the shift to open-weight models, and 23% to newer and cheaper models. *Cheaper hardware was not among the causes:* the rent for an H100 was constant for a long time and then rose by about a quarter.

One gateway's customers are not the whole market. But the result agrees with what the previous files say: **software, model architecture, and prompt discipline have driven costs down, and not chips.**

### 3.3 Why GPU prices rose

Demand for inference grew faster than supply. Agents consume many more tokens per task, memory for HBM is scarce, and power connections take years. In December 2026, an H100, a chip from 2022, rents for about $3 per hour, more than in the year before. Whoever had calculated with steadily falling hardware prices had to correct the plan. Efficient software gains value in such a market.

### 3.4 Will it go on?

The largest effects were *one-time* steps. A hit rate that has risen from 30 to 85% cannot rise by as much again. The same study expects slower decline. Plan with moderate price reductions, and do not bet a business model on another factor of five.

---

## 4. The Economics of Agents

An agent works on a task in 50 steps. The context begins at 10,000 tokens and grows by 2,000 per step. Each step generates 600 tokens.

```
input tokens processed:   Σ (10,000 + 2,000 · k), k = 0…49   = 2.95 million
of which new:             10,000 + 49 · 2,000                 = 108,000
output:                   50 · 600                            = 30,000
hit rate, if perfect:     96%
```

At the peak price of V4.1-Flash:

| | With cache | Without cache |
|---|---|---|
| New input | $0.032 | $0.885 for all input |
| Cached input | $0.017 | – |
| Output | $0.036 | $0.036 |
| **Task** | **$0.085** | **$0.92** |

A factor of 11, for the *same* work of the *same* model. An application that writes the time of day into the system prompt pays eleven times as much.

**Consequences for product development.** The cost of a task grows with the *square* of the number of steps, even with caching, only with a smaller factor. Compressing the context, dividing tasks among sub-agents, and avoiding unnecessary steps are therefore worth more than a cheaper model. Measure the *cost per completed task*. A model with twice the token price that needs a third of the steps is cheaper.

---

## 5. API or Own Operation?

### 5.1 The calculation

Own operation of the 70B example (one replica, $8,760 per month) against an API at the off-peak and peak prices of §3.1, for chat requests with 2,000 input tokens, half of them cached, and 300 output tokens:

| Average utilization | Requests per month | Own cost per 1,000 requests | API |
|---|---|---|---|
| 10% | 2.5 million | $3.55 | $0.33–0.67 |
| 20% | 4.9 million | $1.77 | $0.33–0.67 |
| 40% | 9.9 million | $0.89 | $0.33–0.67 |
| 60% | 14.8 million | $0.59 | $0.33–0.67 |
| 100% (theoretical) | 24.7 million | $0.36 | $0.33–0.67 |

This is sobering. **Against a well-run API for a comparable open model, own operation rarely wins on price alone.** The provider has mixed traffic from many time zones, newer hardware, and a team of specialists. And the table leaves out your own staff: two engineers cost more than several replicas.

### 5.2 When own operation makes sense nevertheless

- **Data** may not leave the company, or a country.
- **Own models:** fine-tuned or modified, for which there is no cheap shared service.
- **High, steady volume:** from dozens of GPUs with good utilization, the provider's margin becomes a large sum.
- **Latency** requirements that no shared service guarantees.
- **Special workloads:** batch processing at night on existing GPUs, extremely long prefixes, unusual parameters.
- **Independence:** models are not withdrawn, prices do not change.
- **Comparison with expensive closed models.** If a fine-tuned 14B model replaces a frontier model for one task, own operation can cost a twentieth.

### 5.3 Intermediate forms

*Dedicated instances* at an inference provider: you pay for GPUs per hour and get operation included. *Own models on shared GPUs* through LoRA (File 18). *Hybrid:* own base load, API for peaks and for the largest model. For many companies, the hybrid form with a gateway in front is the best starting point, because it leaves every way open.

### 5.4 Common mistakes in the calculation

Comparing the price list with *full* utilization. Forgetting reserve, test environments, and nights. Forgetting that engineers cost money. Comparing with the API's list price without its cache discount. And comparing different models. Decide first which quality you need, then where it is cheapest.

---

## 6. How Inference Providers Earn Money

**Products**

| Product | What is sold | Risk of utilization |
|---|---|---|
| Serverless | Tokens on shared replicas | Provider |
| Dedicated | GPUs per hour with engine and operation | Customer |
| Batch | Tokens within 24 hours at half price | Nobody: fills gaps |
| Fast tier | Tokens at high speed | Provider, at high price |
| Training and fine-tuning | GPU hours, services | Shared |

**The margin of serverless,** calculated with our replica: suppose the provider charges $0.20 per million input tokens, a tenth for cached ones, and $0.60 for output.

| Hit rate | Utilization | Revenue per hour | Cost | Margin |
|---|---|---|---|---|
| 0% | 100% | $19.60 | $12 | 39% |
| 0% | 60% | $11.80 | $12 | −2% |
| 50% | 100% | $20.30 | $12 | 41% |
| 50% | 40% | $8.10 | $12 | −48% |

*Utilization decides between profit and loss.* This is why providers attract many customers with different daily rhythms, sell batch work at a discount, and offer few popular models rather than all. The table also shows that the provider passes the advantage of caching on to the customer and earns about as much as before.

**Differentiation.** If everybody uses the same engines, what distinguishes providers? Kernels and drafts of their own for the most popular models, better routing, contracts for hardware, reliability, support, compliance certificates, and customers' fine-tuned models, which are hard to move.

---

## 7. The Provider Market

Figures as reported in 2026. They come from companies or the press and are often annualized monthly revenues.

| Company | Reported in 2026 | Position |
|---|---|---|
| Fireworks AI | $1.5 billion raised in July at a valuation of $17.5 billion; annualized revenue above $1 billion; more than 40 trillion tokens per day | Own engine, fine-tuning |
| Baseten | $1.5 billion in June, up to $13 billion | Dedicated deployments for companies |
| Together AI | A round of $800 million at $8.3 billion in July | Open models, GPU cloud, research |
| Modal | Several rounds, most recently in the autumn | Serverless Python platform |
| Cerebras | IPO in May, raising about $5.5 billion; large contract with OpenAI | Wafer-scale chips, speed |
| Groq | License agreement with NVIDIA at the end of 2025 | Technology now in NVIDIA's LPX |

In addition, there are the hyperscalers with their platforms (Bedrock, Vertex AI, Foundry), model developers with their own APIs, GPU clouds, and gateways such as OpenRouter that mediate between customers and dozens of providers.

**Two forces shape the market.** Growth is enormous: tokens multiply every year, driven by agents. And prices fall nearly as fast. Whoever does not become more efficient all the time loses the margin. *Inference engineering is not a support function for these companies. It is the product.*

---

## 8. The vLLM Ecosystem

**From laboratory to foundation.** UC Berkeley, 2023. In 2024, a project of the LF AI & Data Foundation, and since May 2025, one of the first projects hosted by the *PyTorch Foundation* under the Linux Foundation. The license is Apache 2.0.

**Governance.** Committers and maintainers come from many companies and universities. Technical decisions are made in public through RFCs and pull requests. No single company owns the name.

**Inferact.** The founders and core maintainers started the company in January 2026 with a seed round of $150 million at a valuation of $800 million, led by Andreessen Horowitz and Lightspeed. Its stated aim is to develop vLLM further and to build a commercial offer upon it.

**Contributors with their own interests.** NVIDIA, AMD, Intel, Google, AWS, Huawei, and others want their chips to be supported well. Red Hat sells supported distributions and drives llm-d. Model developers want their models to run on the day of release. This mixture is the project's insurance: no contributor is indispensable.

**Surroundings:** LLM Compressor for quantization, vLLM-Omni for other modalities, Production Stack and Semantic Router for operation, Speculators for draft models, and plugins for hardware.

---

## 9. The SGLang Ecosystem

**From language to engine.** Begun at UC Berkeley and Stanford around the turn of the year 2023/24. The project is hosted by *LMSYS*, the non-profit organization in whose surroundings Chatbot Arena was also created. (The Arena has since become an independent company.) The license is Apache 2.0.

**RadixArk.** Core developers, among them Ying Sheng, founded the company. In May 2026, it announced a seed round of $100 million at a valuation of $400 million, led by Accel. Besides SGLang, it develops *Miles*, a framework for reinforcement learning.

**Users.** Large deployments at xAI, at cloud providers, and at Chinese technology companies, and a strong position as the generation engine in RL frameworks.

**Surroundings:** sgl-router, SpecForge for draft models, SGLang Diffusion, SGL-JAX and SGLang-TorchTPU for TPUs, HiCache backends such as Mooncake.

---

## 10. Commercialization and Open Source

Two companies with venture capital now stand behind the two leading open-source engines. What does this mean for users?

**In favour:** full-time developers, security processes, support contracts, long-term releases. **Against it:** pressure to keep the best functions for the commercial product.

History shows several outcomes: Linux and PostgreSQL remained open with many companies around them. Elasticsearch, Redis, and Terraform changed their licenses and were forked. Protective factors are a neutral foundation, a distributed copyright, and strong contributors who would continue a fork. vLLM has all three, and SGLang has a wide circle of contributors and a non-profit host.

**What you can do:** contribute improvements upstream instead of maintaining forks, keep the engine replaceable (File 17 §14), and pay attention to which functions are missing in the open version.

---

## 11. Suppliers of Hardware

**NVIDIA** sells systems instead of chips: racks, networks, software such as Dynamo and TensorRT-LLM. Its advantage in inference rests on early support in all engines and on the breadth of its kernels. The agreement with Groq covers the segment of highest speed.

**AMD** competes with memory capacity, open software, and racks of its own (Helios). Large customers use it also to negotiate with NVIDIA.

**Clouds** develop their own chips (TPU, Trainium, Maia) in order to save the margin of the suppliers. They sell them increasingly to large model developers.

**China** builds its own chain with Huawei Ascend and others, forced by export restrictions. Its models are optimized for less powerful chips, one reason for the efficiency of architectures such as MLA and sparse attention.

**Memory manufacturers** have become a bottleneck, since HBM determines both the performance and the availability of accelerators.

*For engineers:* write code and choose engines so that a second supplier remains possible. The option has a value even if it is never exercised.

---

## 12. Co-Design

Models, engines, and chips are increasingly designed together:

| Constraint in serving | Reaction in the model |
|---|---|
| KV memory | GQA, MLA, shared caches |
| Memory bandwidth | Sparse attention, linear layers |
| Compute and memory per token | Mixture of experts |
| Time per token | MTP layers and block drafters |
| Weight size | Training in FP8 and FP4 |
| Expensive GPU memory | Engram: knowledge in host memory |

And in the other direction: the NVL72 rack fits models with wide expert parallelism, and FP4 with block scaling was introduced because models tolerate it.

*DeepSeek* is the clearest example. MLA, MTP, sparse attention, and wide EP were chosen with serving costs in mind, and the price list shows the result. For model developers without inference engineers on the team, this has become a competitive disadvantage.

---

## 13. Is Efficiency a Lasting Advantage?

**Against:** engines are free, ideas are published, and a lead of 30% is often gone after six months.

**In favour:** operating large fleets, optimal ratios, routing, and hardware contracts cannot be downloaded. Whoever adopts improvements a quarter earlier than others permanently has lower costs. Traffic itself is an advantage, because it raises utilization and hit rates.

For an *application company*, the conclusion is different. Its advantage lies in product and data. It should use engines well and not develop its own. The exception is a company for which tokens are the largest cost item, with thousands of GPUs.

---

## 14. Energy

An H100 server draws about 10 kW with cooling, and a rack of the newest generation far above 100 kW. File 11 §30.1 calculated 1.4 joules per output token for a 70B model on H100. A response of 300 tokens thus requires about 0.12 Wh, and with the prompt perhaps 0.35 Wh, as much as an LED lamp uses in two or three minutes. An agent's task with 50 long steps can require a hundred times as much.

The per-token figure falls with every hardware generation and every better engine. The number of tokens rises faster. For operators, the consequence is concrete: *the grid connection is the limit of growth,* and tokens per watt become the most important metric. Customers and regulators also ask for figures on energy use more and more often. Measure them.

---

## 15. Law and Procurement in Brief

This section is no legal advice. It lists questions to be clarified early:

- **License of the model.** "Open weights" is not always open source. Some licenses exclude uses, demand attribution, or limit the number of users. Apache 2.0 and MIT are unproblematic.
- **Location and access.** Where are prompts processed and stored? Who can read logs?
- **Retention.** Prompt caches count as storage, too. How long do they live?
- **Obligations under AI laws,** for example in the EU: documentation, transparency, risk classes.
- **Export rules** for hardware and, in some cases, for services.
- **Exit.** Can you take fine-tuned weights with you?

---

## 16. The Inference Engineer

### 16.1 What the work consists of

The profession lies between systems programming, machine learning, and operations. Tasks: bringing new models into production, finding bottlenecks, quantizing and evaluating, planning capacity, writing or adapting kernels, building routers and caches, advising application teams on prompts.

### 16.2 Skills

| Level | Can |
|---|---|
| Beginner | Start an engine, load-test it, explain TTFT and TPOT, read the dashboards |
| Advanced | Estimate capacity by calculation, choose layout and quantization, operate a fleet, find errors |
| Expert | Change scheduler and kernels, support new architectures, design disaggregated systems, influence model design |

The most useful habit is the *calculation before the experiment*: how fast could it be, what limits it, what would I expect? Whoever does this finds errors in minutes that others do not notice for months.

### 16.3 A learning path

1. Read Files 01 and 02, and recalculate the examples.
2. Write a tiny engine: a loop with KV cache, then batching, then paging. A few hundred lines of Python are enough.
3. Operate vLLM or SGLang with a small model, and reproduce the load curve of File 11.
4. Read the scheduler of one engine from beginning to end (File 04 or File 09).
5. Fix a small error in an open-source engine. Reviews by maintainers are the best teaching.
6. Specialize: kernels, distributed systems, or operations.

---

## 17. Outlook

What seems likely for the next one to two years, with reasons and with caution:

- **Tokens per task keep growing,** because agents take over longer tasks. Session management becomes more important than single requests.
- **Context lengths cease to be a selling point.** With compressed and linear attention, long contexts become normal, and *retrieving the right thing* remains hard.
- **Racks become the standard unit** for the largest models, while small models become good enough for many tasks on a single GPU or device.
- **Two speeds of the market:** cheap mass tokens and expensive fast tokens, on different hardware.
- **Memory remains scarce,** so everything that saves KV remains valuable.
- **Interfaces between agents and engines** emerge: sessions, priorities, announcements of pauses.

What could turn out differently: a new architecture that removes attention and thus half of this database's subject; a slump in demand that makes GPUs cheap and efficiency less urgent; political restrictions on hardware or models.

*A test of such forecasts:* the first version of this file expected disaggregation, specialized hardware, long contexts, and agents. All four arrived. It said nothing about rising GPU prices, and it had the governance of vLLM wrong. Read this version with the same care.

---

## 18. Frequently Asked Questions

**What does one million tokens cost in production?** For a 70B model on H100 at good but realistic use, $1.60 to $4 per million output tokens, including the associated input (File 11 §30). Large, well-run MoE deployments are far below.

**Is it worth switching providers constantly for the lowest price?** A gateway makes it easy. But each switch loses the cache, and quality differs between providers with the same model name, for example because of quantization. Test before switching.

**Why does the same open model cost three times as much at one provider as at another?** Different utilization, hardware, precision, context limits, speed, and service promises. A low price sometimes means FP4 weights, a shortened context, or long waiting times at peak hours. Look at the measured speed and at an evaluation score before you compare prices.

**How do I estimate the cost of a new product?** Take ten realistic tasks, count uncached input, cached input, and output tokens per task, multiply by the price list, and then by the expected number of tasks. Double the result for retries, tests, and growth of the prompts. The estimate is ready in an hour, and it is usually right within a factor of two.

**Will APIs still be so cheap in five years?** Nobody knows. Some prices today are financed by investors. Avoid dependence on a single provider.

**Should a start-up have an inference engineer?** As long as it uses APIs, no. From about 20 own GPUs, yes.

**vLLM or SGLang: on which one should I bet my career?** On the fundamentals. Whoever understands batching, KV, and roofline needs two weeks for the other engine.

---

## 19. Key Takeaways

1. **Utilization and hit rate determine cost** more than the choice of GPU or engine.
2. **Paid prices fell by about 80% in 2026** according to one gateway's data, mainly through caching and open models, while GPU rents rose.
3. **Agents make caching the most important economic lever,** a factor of 11 in the example.
4. **Own operation rarely wins on price alone.** Data, own models, latency, and large volumes justify it.
5. **Both engines are open source with companies behind them.** Keep your engine replaceable.
6. **Models, engines, and chips are designed together.**
7. **Calculate first.** This is the most valuable skill of the profession.

---

## 20. Source Pointers

- DeepSeek API price list (December 2026); T. Jaigu, *The Falling Price of Tokens*, Requesty, December 2026.
- PyTorch Foundation announcement on vLLM (May 2025); reports on Inferact (TechCrunch, 22 January 2026) and RadixArk (SiliconANGLE, 5 May 2026); CNCF project page of llm-d.
- Company announcements and press reports on Fireworks AI (16 July 2026), Baseten (June 2026), Together AI (July 2026), Cerebras (May 2026).
- **In this database:** File 11 §7, §29, and §30 (cost calculation), File 15 (agents, large systems), File 16 §13 and §14 (hardware prices, buy or rent), File 17 (frameworks), File 18 §12 (economics of adapters), File 19 §13 (cost levers).
