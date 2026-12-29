# Production Operations: Starting, Scaling, Releasing, and Repairing LLM Services

> **Audience & scope:** Engineers who are on call for an LLM service. This file covers health checks, quick starts, clean shutdowns, autoscaling, overload, timeouts, service levels, observability, rollouts, hardware failures, tests, security operations, and a runbook. Performance tuning is the subject of File 11.
>
> **Checked against:** vLLM 0.36.0 and SGLang 1.0.1 documentation and source (endpoints, options, metric names). Autoscaling figures come from a small simulation described in §4. Last revised 2026-12-29.

---

## 1. What Is Different About LLM Servers

An LLM server looks like any other HTTP service, and habits from web operations lead astray in five places:

| Web service | LLM server | Consequence |
|---|---|---|
| Starts in seconds | Starts in 2 to 15 minutes | Scaling must look ahead (§4) |
| Requests last milliseconds | Seconds to minutes | Draining takes long (§3) |
| CPU usage shows load | GPU usage is always near 100% | Other signals are needed (§4) |
| All requests cost about the same | Differences of a factor of 1,000 | Count tokens, not requests |
| Degrades gradually | Falls off a cliff (File 11 §7) | Reject early (§5) |

In addition, there is a sixth, often forgotten point: *an LLM server can be perfectly healthy and give wrong answers.* A wrong chat template, a faulty kernel, or a damaged weight file produces HTTP 200. Quality needs monitoring of its own (§8.4).

---

## 2. Health Checks and Quick Starts

### 2.1 Three probes

| Probe | Question | On failure |
|---|---|---|
| **Startup** | Has it finished starting? | Wait, up to a long limit |
| **Readiness** | Should it receive traffic? | Take it out of the load balancer |
| **Liveness** | Is it beyond help? | Restart the container |

The endpoints:

| | vLLM | SGLang |
|---|---|---|
| Processes alive | `/health` | `/health` (generates one token by default when idle) |
| Really generates tokens | `/health_generate` | `/health_generate` |
| Ready for new requests | – | `/ready` |

The first line has a trap. In vLLM, `/health` only says that the processes live. A GPU stuck in a collective operation would go unnoticed. `/health_generate` runs a real step on an idle engine and costs nothing on a busy one. Use it for *readiness*, and `/health` for *liveness*. In SGLang, `/health` also generates a token unless `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` is set, so give its liveness probe generous limits.

```yaml
startupProbe:
  httpGet: {path: /health, port: 8000}
  periodSeconds: 10
  failureThreshold: 120          # up to 20 minutes
readinessProbe:
  httpGet: {path: "/health_generate?timeout_s=20", port: 8000}
  periodSeconds: 10
  timeoutSeconds: 30             # greater than timeout_s
  failureThreshold: 3
livenessProbe:
  httpGet: {path: /health, port: 8000}
  periodSeconds: 20
  timeoutSeconds: 10
  failureThreshold: 6
```

**Common errors.** The probe's default timeout of one second is too short. A liveness probe that is too strict restarts a server that is merely busy, moves its load to the others, and causes them to be restarted as well. This is a classic chain reaction. And without a startup probe, Kubernetes kills the container during loading. The log then shows `KeyboardInterrupt: terminated`.

### 2.2 Where the time goes

A typical start of a 70B model on 4 GPUs (illustrative):

| Phase | Cold | Prepared | How |
|---|---|---|---|
| Schedule pod, provide node | 0–600 s | 0 s | Reserve of warm nodes |
| Pull a 15 GB image | 120 s | 0 s | Image preloaded on the nodes |
| Load 70 GB of weights | 140 s | 5–10 s | Local NVMe, streaming, or a neighbour |
| `torch.compile`, Triton, autotuning | 120 s | 15 s | Persistent cache |
| Memory profiling, CUDA graphs | 45 s | 10–30 s | Fewer graph sizes, saved graphs |
| Warm-up requests | 10 s | 10 s | |
| **Sum** | **7 min and more** | **about 1 min** | |

**Weights.** The options, from simple to fast: network file system; copy on the node's NVMe; parallel streaming from object storage (`--load-format runai_streamer`); fast Safetensors loaders; and *from a neighbour*. A running replica has the weights in its GPUs, and the RDMA network delivers them at 50 GB/s per GPU. SGLang calls this R-Fork (`--load-format remote_instance`), and vLLM offers it as peer weight loading (`--load-format modelexpress`). For models of a terabyte, this is the difference between twenty minutes and twenty seconds.

**Compiled kernels.** Mount a persistent volume for `VLLM_CACHE_ROOT` (default `~/.cache/vllm`), and for the caches of Triton and FlashInfer. The cache is valid only for the same versions, model, and settings. Best of all, fill it in the build pipeline: start the image once on a GPU, and store the result. Protect the directory, because whoever writes to it can execute code in the server.

**CUDA graphs.** SGLang can save captured graphs and load them at the next start (`--cuda-graph-persistence`). In both engines, a shorter list of batch sizes saves time.

**Sleeping instead of stopping.** vLLM's sleep mode releases GPU memory but keeps the process, compiled code, and, at level 1, the weights in host memory. Waking takes seconds. It is suitable for several models that take turns on the same GPUs.

---

## 3. Clean Shutdown

Pods are terminated all the time: updates, scaling, maintenance. If you do nothing, each termination breaks dozens of streams, because vLLM's grace period is *zero* by default.

**The right order:**

```
t = 0       Kubernetes marks the pod as "terminating" and, AT THE SAME TIME,
            informs the load balancer and runs the preStop hook.
0–15 s      The pod continues to serve normally. The balancer needs a few
            seconds until no new requests arrive.
15 s        SIGTERM. The server accepts nothing new and finishes what is running.
15–135 s    Streams end one after another.
135 s       Remaining requests are aborted. The process ends.
150 s       Kubernetes kills whatever is still alive.
```

```yaml
spec:
  terminationGracePeriodSeconds: 150
  containers:
  - name: engine
    args: ["serve", "MODEL", "--shutdown-timeout", "120"]
    lifecycle:
      preStop:
        exec: {command: ["sleep", "15"]}
```

The condition is `preStop + shutdown-timeout < terminationGracePeriodSeconds`.

**How long?** Take the 99th percentile of the request duration. In chat, 60 to 120 seconds suffice. Reasoning models can take ten minutes. Then it is better not to wait: the router repeats interrupted requests on another replica, with the tokens generated so far appended to the prompt. The user sees a pause and no error.

**At rollouts,** the numbers add up: 20 replicas, one by one, two minutes for draining and seven for starting, make three hours. Use several at a time (`maxSurge`, `maxUnavailable`), and shorten the start.

**Host and storage caches** should survive restarts, or each update will be followed by a wave of poor TTFT.

---

## 4. Autoscaling

### 4.1 The signal

| Signal | Suitable? | Reason |
|---|---|---|
| GPU utilization | **No** | Near 100% from the first request |
| CPU, memory | No | Unrelated |
| KV usage | Limited | Cached blocks are not always distinguished from needed ones |
| Waiting requests or tokens | Good, but *late* | Rises only when it is already full |
| Requests in the system per replica, compared to the limit | **Good** | Proportional to load, works before the cliff |
| Token throughput against measured capacity | **Good** | The same, independent of request size |
| Time of day, forecast | Very good as a complement | The only signal that arrives early enough |

### 4.2 Startup time decides

A simulation: demand rises within 30 minutes from 30 to 100 requests per second. One replica handles 10. At the beginning, there are 4. The autoscaler adds replicas so that they are used to 75% or 60%.

| Startup time | Target 75%: late requests | Target 60% | Longest wait |
|---|---|---|---|
| 2 minutes | 0% | 0% | – |
| 8 minutes | 10% | 0% | 36 s |
| 15 minutes | 35% | 17% | 260 s |

The same with a *sudden* rise:

| Startup time | Target 75% | Target 60% | Longest wait |
|---|---|---|---|
| 2 minutes | 4% | 4% | 180 s |
| 8 minutes | 18% | 16% | 720 s |
| 15 minutes | 33% | 31% | 1,350 s |

*(Late means more than 2 seconds of waiting, over a period of two hours.)*

**Three lessons.** With a quick start, a gentle rise is harmless. With a slow one, reserve helps against gentle rises. And *against sudden rises, neither helps*: nothing but a permanent reserve or rejection does. Every minute saved in §2.2 has more effect than a cleverer autoscaling algorithm.

### 4.3 Practice

- Scale **up quickly**, by several replicas at once, and **down slowly**, one every ten minutes, never below a fixed minimum.
- Combine forecast (before 8 a.m. on weekdays: 8 replicas) with reaction.
- Warm nodes are the bottleneck in clouds. A GPU instance type can be sold out. Reserve capacity for the peak, or have a second type or region.
- For disaggregated pools, scale both separately (File 15 §5).
- Fill the valley at night with batch jobs of low priority, which can be interrupted.
- KEDA or the HPA with Prometheus metrics are adequate tools. llm-d and Dynamo contain specialized ones.
- *Scaling to zero* is worthwhile for rare models only if users accept a minute of waiting.

---

## 5. Overload

When demand exceeds capacity, only one question is open: *who fails, and how?* Without rules, everybody fails, slowly. File 11 §10.1 showed that a server that rejects in time keeps almost its full goodput.

**Several lines of defence:**

1. **Limits per customer** in the gateway, in tokens per minute.
2. **Global limit** in the router: if every replica's expected wait exceeds the TTFT target, answer with 429 and `Retry-After`.
3. **Queue limit** in the engine: `--max-num-queued-reqs` in vLLM, `--max-queued-requests` in SGLang.
4. **Priorities:** paying before free users, interactive before batch.

**Degrade on purpose.** Prepared steps, from mild to severe: pause batch jobs, reduce the maximum output length, reduce the thinking budget, answer free users with a smaller model, close to new sessions. Each step is a switch that has been tested *before* it is needed.

**429 or 503?** 429 says "you, or everybody, send too much, come back later". 503 says "I am not available". Clients and balancers react differently. Some balancers take a server that answers with 503 out of rotation, which makes an overload worse.

---

## 6. Timeouts and Retries

### 6.1 Timeouts

Four limits instead of one:

| Limit | Typical | Purpose |
|---|---|---|
| Connection | 2 s | Dead server |
| First token | 2 to 3 times the SLO | Overload |
| Between tokens | 10 to 30 s | Hung server |
| Total | From `max_tokens` · TPOT, generously | Everything else |

A single total timeout of 60 seconds, the default in many proxies, cuts long answers exactly when they are nearly finished. Check *all* intermediate stations: ingress, service mesh, CDN. Turn off response buffering in proxies, or streaming will not be streaming.

**Cancel.** When a client disconnects, the engine must stop computing. Both engines do so if the connection really closes. A gateway that keeps the connection to the engine open wastes tokens on people who left long ago. Test it: start a long request, abort it, and look at the number of running requests.

### 6.2 Retries

A retry of an LLM request is expensive, and in an overload, it is poison: at 30% failures and three attempts, load rises by 39%, just when there is no capacity.

Rules: only for connection errors, 429, and 503. Exponential waiting with random spread. At most two attempts. A *budget*: retries may amount to at most 10% of the traffic. Never after tokens have been delivered, unless the router can continue with the text generated so far.

**A circuit breaker** in the router takes a replica out after, say, five failures in a row, and tries it again after 30 seconds. Limit how many can be out at the same time. If *all* fail, the cause lies elsewhere.

---

## 7. Service Levels

A useful set for a chat service:

| Indicator | Target | Measured |
|---|---|---|
| Availability | 99.9% of valid requests end without a 5xx | In the gateway |
| TTFT | 95% below 1.5 s for prompts up to 8,000 tokens | In the gateway |
| TPOT | 95% of requests below 40 ms on average | In the gateway |
| Quality | Regression score no more than 1 point below reference | Daily |

**Per class.** One TTFT target for all prompt lengths is meaningless. 200,000 tokens cannot be processed in 1.5 seconds. Define classes by *uncached* length, or a formula such as `0.5 s + 0.1 s per 1,000 uncached tokens`.

**Error budget.** 99.9% per month permits 43 minutes of total failure or the corresponding number of single errors. If half of it is used up in the first week, postpone risky changes. That is the purpose of the number: it settles arguments about whether to release.

**What does 99.9% cost?** One replica cannot achieve it. Two in the same rack can only if nothing else fails. In general: `N + 1` for maintenance, `N + 2` if one may fail during maintenance, a second zone for power and network failures.

---

## 8. Observability

### 8.1 Metrics

File 11 §32 lists the dashboard. Metric names for alerts:

| Purpose | vLLM | SGLang |
|---|---|---|
| Queue | `vllm:num_requests_waiting` | `sglang:num_queue_reqs` |
| Running | `vllm:num_requests_running` | `sglang:num_running_reqs` |
| KV usage | `vllm:kv_cache_usage_perc` | `sglang:token_usage` |
| Preemption, retraction | `vllm:num_preemptions` | `sglang:num_retracted_reqs` |
| Rejections | `vllm:admission_rejections` | HTTP status metrics |
| Hit rate | `vllm:prefix_cache_hits` / `…_queries` | `sglang:cache_hit_rate` |
| TTFT | `vllm:time_to_first_token_seconds` | `sglang:time_to_first_token_seconds` |

Histograms need suitable limits. If the highest bucket is 10 seconds, a P99 of three minutes looks like 10 seconds.

**Aggregate correctly.** The mean of the P95 values of ten replicas is not the P95 of the service. Add up histograms, then compute quantiles. And always show the *worst* replica beside the sum.

### 8.2 Logs

One line per request: time, request ID, customer, model and adapter version, prompt, cached, and output tokens, TTFT, TPOT, duration, reason for ending, replica. *Not the text.* If you need contents for analysis, use a separate, protected store with a short retention period and consent.

### 8.3 Traces

OpenTelemetry connects gateway, router, prefill, transfer, and decode. Both engines export spans (vLLM with `--otlp-traces-endpoint`). In disaggregated systems, there is no other way to answer "where did these two seconds go?"

### 8.4 Quality

- **Canary prompts:** 20 fixed prompts per replica and hour with checkable answers. They find a replica with a damaged GPU or a wrong version.
- **Distributions:** mean output length, share of `finish_reason = length`, share of invalid JSON, frequency of refusals. A sudden shift of the output length by 20% is a reliable sign that something has changed.
- **Daily evaluation** of a small benchmark on the live service.
- **User feedback,** per version.

---

## 9. Rollouts

### 9.1 What constitutes a version?

Not only the model. *Everything* that can change the output or performance: weights and their revision, tokenizer, chat template, default sampling values, engine version, engine options, CUDA and driver versions, hardware type. Give the whole bundle one number, and store it in each log line. "We changed nothing" is almost always wrong. Usually, an image with the tag `latest` was pulled.

### 9.2 Steps

1. **Offline:** regression tests of quality and performance (File 11 §33).
2. **Shadow traffic:** copies of real requests go to the new version, and answers are discarded. This shows errors, memory use, and latency under real lengths. It doubles the costs for the sample. Tool calls must not be executed.
3. **Canary:** 5% of the traffic, then 25%, then 100%, with waiting times and automatic abort.
4. **Keep the old version ready** for some days.

### 9.3 How long must a canary run?

Let the error rate rise from 1% to 2%. To detect this with the usual certainty, about `16 · p(1 − p) / δ² = 2,400` requests per version are necessary. With 5% of 40 requests per second, this takes 20 minutes. For a *quality* difference of one percentage point in a yes/no evaluation, it is 40,000. A canary therefore finds crashes and slowness, and subtle losses of quality have to be found offline.

**Keep sessions together.** A conversation that alternates between two versions loses its cache and changes its style. Divide traffic by hash of the user and not by request.

**Two versions with a shared KV store** need different namespaces. KV of the old model is wrong for the new one, even if only the quantization has changed.

---

## 10. Several Models

| Strategy | Suitable if | Watch out for |
|---|---|---|
| Separate replicas per model | Each has steady load | Idle reserve for each |
| Several models on one GPU | Small models, known sizes | Fixed memory shares, mutual disturbance |
| Taking turns with sleep mode | Rarely used models | Waiting time at each change |
| Adapters on one base | Variants of the same model | File 18 |
| External API for the long tail | Very rare models | Data protection |

Memory shares have to be set explicitly if several engines use one GPU: for example `--gpu-memory-utilization 0.45` for each. MIG separates more strictly.

---

## 11. Hardware Failures

With 100 GPUs, expect a hardware problem every few weeks, and with 1,000 almost daily.

| Symptom | Likely cause | Action |
|---|---|---|
| `Xid` messages in the kernel log | GPU error. The number tells the type | Drain the node, reset the GPU, exchange it if it recurs |
| Uncorrectable ECC errors | Memory defect | Drain, reset, replace |
| One replica 10 to 30% slower | Overheating, clock reduction, a degraded NVLink or PCIe connection | Compare clocks, link widths, temperature |
| All ranks of a replica hang | A collective waits for a dead partner | Restart the whole replica |
| Garbage from one replica | Silent data corruption, or a wrong version | Take it out, run canary prompts and diagnostics |
| Network errors between nodes | Cable, switch, wrong interface | Look at the counters of the network cards |

**A replica is one unit.** If one of eight ranks dies, the other seven are useless, and Kubernetes does not know this by itself. *LeaderWorkerSet* restarts multi-node groups together. For wide expert parallelism, engines are developing the ability to continue without a failed rank (File 05 §15).

**Check at admission.** Before a node takes up service: `dcgmi diag -r 2`, an `all_reduce` test, one short model run with known speed and known output. Two minutes prevent many hours of searching.

---

## 12. Test Failures on Purpose

What has never been tried will not work in an emergency. A program for one afternoon per quarter, first in a test environment, then in production at a quiet hour:

| Test | Expected |
|---|---|
| Kill one replica at 70% load | Errors below 0.1%, latency back to normal within a minute |
| Stop a single rank (`kill -STOP`) | Readiness fails, the replica is taken out and restarted |
| Send twice the maximum load | 429 for the surplus, goodput stays the same |
| 50 prompts of maximum length at once | Others remain within the SLO, or priorities take effect |
| Clients that read slowly or disconnect | Memory constant, requests are cancelled |
| Make weight storage unavailable | Running replicas unaffected, alarms for starts |
| Fill the disk | Logs do not stop the server |
| Turn off a zone | The remaining ones carry reduced service |

Write down what really happened. The list of surprises is the most valuable document of the team.

---

## 13. Capacity and Costs

File 11 §29 showed the calculation from traffic to GPUs. In operation, these levers matter, in order of typical effect:

1. **Fill the valleys.** Utilization over the day is 30 to 50% in many services. Batch work in the remaining hours halves the price per token.
2. **Cache hits.** A stable beginning of the prompt and cache-aware routing.
3. **The right model.** Many requests do not need the large one. Routing 60% of the traffic to a model that costs a tenth reduces the bill by 54%.
4. **Precision:** FP8, FP4 (File 06).
5. **Speculative decoding** at low and moderate load (File 12).
6. **Tuning of the engine.** Usually 10 to 30%.
7. **Negotiating with suppliers,** commitments, second source.

**Show the costs.** Assign each customer and team the uncached prompt tokens and output tokens they cause. Usage falls by itself when it is visible. The most frequent discovery is a forgotten batch job.

---

## 14. Security in Daily Operation

File 07 §12 describes the rules for configuration. In addition:

- **Updates.** Subscribe to the security notices of the engine. Practise an urgent update that takes less than a day.
- **Secrets.** Prompts contain passwords and personal data. Treat logs, traces, *and KV stores* accordingly. A KV cache on disk permits conclusions about the text.
- **Isolation of tenants.** `cache_salt` for confidential data, limits per customer, adapter names bound to identity.
- **Supply chain.** Pin weights by revision hash, use Safetensors only, scan images, do not use `--trust-remote-code` without having read the code.
- **Administration endpoints** (loading adapters, updating weights, profiling, sleep mode) never on the public port.
- **Abuse.** Unusual lengths, constant maximum outputs, and many keys from one address indicate stolen accounts.

---

## 15. A Runbook

**"Everything is slow."**

1. *All replicas or one?* One: take it out, then investigate (§11).
2. *Has traffic changed?* Requests per second, prompt length, hit rate, one customer? Limit the customer.
3. *Is the queue growing?* Yes: overload. Activate degradation steps, then add capacity.
4. *Queue empty, but slow?* Preemptions, clocks, a new release, long prompts in the batch.
5. *Was something released in the last hours?* Roll back first, understand later.

**"TTFT is high, TPOT is normal."** Queue, long prompts, lost cache hits, or slow tokenization and media processing. Look at `prefix_cache_hits`.

**"TPOT is high, TTFT is normal."** Batch too large, prefill in the steps, speculative decoding with poor acceptance.

**"Out of memory."** At start-up: memory share too high or other processes on the GPU. In operation: unusual inputs (images, log-probabilities for prompts). Lower the share by 0.03, limit inputs, and look for the triggering request.

**"The server answers nothing, but is healthy."** A hang. Save stack traces first (`py-spy dump` for all processes), then restart. Without traces, the error remains unexplained.

**"Answers are bad."** Which version, which replica, since when? Send the same prompt to all replicas at temperature zero. If one deviates, take it out. If all are bad, compare template and sampling values with the previous version.

---

## 16. Three Incidents

*(Constructed from typical patterns.)*

**The slow death by health checks.** A team set the liveness probe to `/health_generate` with a timeout of 5 seconds. On a busy day, one server responded too late and was restarted. Its load moved to the other five, and the next one failed. After four minutes, all were restarting, and starting took nine. *Lesson:* liveness must be tolerant. Overload is no reason for a restart.

**The date in the prompt.** After a release of the application, TTFT doubled, and GPU costs rose by 40%. The engine had not changed. A developer had added "Current time: 14:32:07" at the top of the system prompt, and the hit rate had fallen from 71% to 3%. It took two days to find it, because nobody monitored the hit rate. *Lesson:* it belongs on the first dashboard and in the application's tests.

**The replica that lied.** For three weeks, there were isolated complaints about nonsensical answers, never reproducible. One of 24 replicas had a GPU with silent errors. Every 24th request was affected. *Lesson:* canary prompts per replica, and the replica's ID in every log line and response header.

---

## 17. Checklist Before Going Live

- [ ] Startup, readiness, and liveness probes with suitable limits
- [ ] Drain tested: a rollout under load without errors
- [ ] Limits for queue, batch, prompt length, output length
- [ ] Limits per customer, 429 with `Retry-After`
- [ ] Timeouts at every station, buffering off, cancellation tested
- [ ] Dashboard with latency, queue, KV, hit rate, errors, per replica
- [ ] Alerts for symptoms that users feel, each with a runbook entry
- [ ] Canary prompts, daily evaluation
- [ ] Versions pinned: weights, image, template, options
- [ ] Rollback practised, in minutes
- [ ] Failure of a replica tested at peak load
- [ ] Internal ports closed, administration endpoints separate
- [ ] Costs per customer visible
- [ ] Somebody is responsible at 3 a.m., and knows it

---

## 18. Frequently Asked Questions

**How many replicas at least?** Two for any service with users, three if you update during the day.

**Do I need Kubernetes?** No. For a few servers, systemd, a proxy, and a deployment script are sufficient. Kubernetes pays with many models, teams, or automatic scaling.

**How often should I update the engine?** Every four to eight weeks, and immediately for security holes. Longer gaps make each step larger.

**Can I update without additional GPUs?** Yes, with less capacity for some time (`maxUnavailable: 1`). Do it outside peak hours.

**Spot instances?** For batch work, yes. For interactive traffic only as a supplement, with quick draining and enough regular capacity.

**Should one team operate engine and application?** At the beginning, yes. Later, a platform team is useful. Then agree on SLOs and *prompt rules* in writing, because the application determines the hit rate.

---

## 19. Key Takeaways

1. **Liveness tolerant, readiness strict,** and with a real token.
2. **Startup time is the most important operational metric.** It determines reserve, scaling, and recovery.
3. **Drain in the right order:** keep serving, stop accepting, finish, end.
4. **Scale by load per replica and forecast,** never by GPU utilization.
5. **Reject early.** A clear 429 is a service, and a timeout is not.
6. **Version the entire bundle,** and keep the way back open.
7. **Watch hit rate and quality** as closely as latency.
8. **Practise failures** before they practise with you.

---

## 20. Source Pointers

- vLLM: `docs/deployment/k8s.md` (probes), `docs/usage/metrics.md`, `docs/usage/security.md`, `docs/features/sleep_mode.md`, model loading extensions; `--shutdown-timeout` in `vllm/config/vllm.py`.
- SGLang: documentation on observability, model loading, R-Fork, and CUDA graph persistence; `entrypoints/http_server.py` for the endpoints.
- Kubernetes documentation on probes, pod termination, and LeaderWorkerSet; NVIDIA DCGM and Xid documentation; Google's *Site Reliability Engineering* for error budgets.
- **In this database:** File 05 §15 (elasticity), File 07 (serving, routing, security), File 11 (load, capacity, monitoring), File 15 §5 and §9 (disaggregated pools), File 16 §16 (deployment), File 18 §15 (adapters).
