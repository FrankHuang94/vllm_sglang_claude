# Benchmarking, Performance Analysis, and Production Tuning

> **Audience & scope:** A PRIMARY reference on measuring and improving inference performance: which metrics matter, how load shapes latency, how to run a benchmark that predicts production, how to tune vLLM and SGLang step by step, and how to get from a benchmark to a number of GPUs and a price per token. Most tables come from a small simulator that is printed in full, so that you can check and extend them.
>
> **Checked against:** vLLM 0.36.0 (`vllm bench`, `docs/benchmarking`, `docs/configuration`), SGLang 1.0.1 (`sglang.benchmark`), MLPerf Inference v6.1, and InferenceX. Last revised 2026-12-29.

---

## Table of Contents

- 1. The Metrics
- 2. Percentiles, Windows, and Averages
- 3. Goodput
- 4. A Model of a Server
- 5. A Simulator You Can Run
- 6. The Load Curve
- 7. Little's Law and Why There Is a Cliff
- 8. Burstiness
- 9. The Token Budget
- 10. The Concurrency Limit
- 11. Prefix Caching
- 12. Bytes Per Token of KV
- 13. Open and Closed Loops
- 14. How Long Must a Test Run?
- 15. Length Distributions
- 16. Benchmark Tools
- 17. Data Sets and Traces
- 18. A Benchmark Protocol
- 19. Common Mistakes
- 20. Reading Published Results
- 21. Comparing Engines Fairly
- 22. Tuning: the Order of Work
- 23. vLLM Options That Matter
- 24. SGLang Options That Matter
- 25. Case 1: A Chat Service
- 26. Case 2: Retrieval and Summaries
- 27. Case 3: Reasoning and Agents
- 28. Scaling Across GPUs
- 29. From Benchmark to Number of GPUs
- 30. Cost Per Token
- 31. Finding a Bottleneck
- 32. Production Monitoring
- 33. Regression Tests
- 34. Tuning Myths
- 35. Exercises With the Simulator
- 36. Frequently Asked Questions
- 37. Key Takeaways
- 38. Source Pointers

---

## 1. The Metrics

| Metric | Definition | Who cares |
|---|---|---|
| **TTFT**, time to first token | Arrival of the request to its first token | People waiting for a reaction |
| **ITL**, inter-token latency | Time between two consecutive tokens | People watching the text appear |
| **TPOT**, time per output token | `(end-to-end − TTFT) / (output tokens − 1)`, one value per request | Overall reading speed |
| **End-to-end latency** | Arrival to last token | Programs and agents that need the whole answer |
| **Output throughput** | Output tokens per second for the server | Cost |
| **Total throughput** | Input plus output tokens per second | Load comparison |
| **Request rate** | Requests per second | Capacity planning |
| **Goodput** | Requests per second that meet *all* latency targets | Everyone (§3) |

**ITL and TPOT are not the same.** TPOT averages over a request. A stream with 99 gaps of 20 ms and one of 2 seconds has a TPOT of 40 ms, which looks fine, although every reader noticed the pause. ITL is measured per token, and its 99th percentile shows the pause. Report TPOT for speed and a high percentile of ITL, or the longest gap per request, for smoothness.

**Some engines send several tokens at once,** through speculative decoding or a streaming interval. Then the time between *messages* is larger than the time between tokens. Check how your tool counts. `vllm bench serve` divides by the number of tokens for TPOT and records ITL per message.

**Reasoning models** need one more metric: the time to the first *visible* token after thinking. TTFT may be 0.3 s while the user stares at a spinner for 40 s.

**Interactivity,** a term used by InferenceX and hardware vendors, is `1 / TPOT`, in tokens per second per user.

---

## 2. Percentiles, Windows, and Averages

**Averages hide the interesting part.** Latency distributions in serving have long tails. A mean TTFT of 0.4 s is compatible with 5% of users waiting for 3 s. Use the median for the typical experience and P95 or P99 for the promise.

**Percentiles cannot be averaged.** If replica A has a P99 of 1 s and replica B of 9 s, the P99 of both together is not 5 s. Combine the *histograms*, as Prometheus does, and compute the percentile from the sum.

**Percentiles need samples.** P99 of 200 requests is determined by two of them. As a rule, use at least `10 / (1 − p)` requests: 200 for P95, 1,000 for P99, and several times that if you want to compare two configurations (§14).

**Windows matter.** At the start of a test the server is empty, and at the end it drains. Both phases are faster than normal operation. Discard them, or make the test so long that they do not count. SGLang's tool can restrict the evaluation to the part with full concurrency (`--steady-state-concurrency-ratio`).

**Requests in agents multiply.** An agent that makes 30 calls in sequence meets the P99 of a single call with a probability of `1 − 0.99³⁰ = 26%`. For such workloads, the tail *is* the typical case.

---

## 3. Goodput

Throughput alone rewards the wrong behaviour. A server can always produce more tokens per second by batching more, until every user waits. Latency alone does as well: an empty server is the fastest.

**Goodput** joins the two: *the rate of requests that meet the service-level objectives* (SLOs). A request with TTFT of 1.9 s and TPOT of 49 ms counts under targets of 2 s and 50 ms. One with TPOT of 51 ms counts as nothing.

Typical objectives:

| Application | TTFT P95 | TPOT P95 |
|---|---|---|
| Code completion | 0.3 s | 15 ms (often end-to-end below 0.5 s) |
| Chat | 1–2 s | 40–50 ms |
| Voice assistant | 0.3–0.5 s | 50 ms |
| Agents | 2–5 s | 15–30 ms |
| Document processing | 10–60 s | not relevant |
| Batch | hours | not relevant |

People read 5 to 8 tokens per second. A TPOT of 50 ms, 20 tokens per second, already exceeds that comfortably. Faster output is useful when nobody reads it: in reasoning, in code, and between agents.

Tools compute goodput directly: `vllm bench serve --goodput ttft:2000 tpot:50`, and `--goodput` in SGLang's benchmark.

---

## 4. A Model of a Server

To understand curves, one needs a model. File 04 §11 derived that a step takes

```
t_step = fixed + (KV tokens in the batch) · a + (prefill tokens in the step) · b
```

For the running example, a 70B model with FP8 weights and FP8 KV on four H100 (File 09 §31), realistic values are:

```
fixed = 12 ms                     reading weights, communication, small kernels
a     = 1.63 · 10⁻⁵ ms per token  1 million KV tokens add 16 ms
b     = 0.025 ms per token        40,000 prefill tokens per second
pool  = 1,270,000 KV tokens
```

### 4.1 Calibrating it

Three short experiments on an empty server determine the parameters:

1. **Fixed part.** One request with 100 prompt and 1,000 output tokens. TPOT is `fixed` plus a negligible amount: for example 12.1 ms.
2. **Prefill.** One request with 32,000 uncached tokens and one output token. TTFT is about `32,000 · b` plus one fixed part per chunk. A result of 1.0 s with 16 chunks gives `(1,000 − 16 · 12) / 32,000 = 0.025 ms`.
3. **KV reading.** 100 simultaneous requests with 8,000 prompt and 500 output tokens. Measure TPOT when all are decoding: 25 ms. Then `a = (25 − 12) / 800,000 = 1.6 · 10⁻⁵ ms`.

Take care that prefix caching does not spoil experiments 2 and 3, by using random prompts. The pool size is in the startup log.

Compare the values with the theoretical ones from File 01. If `fixed` is twice as high as reading the weights would explain, look at communication and launch overhead before anything else.

### 4.2 Values for other systems

The parameters can be *estimated* for hardware you do not have: bandwidth-limited terms at 75% of the peak, compute at 60%, and 1 to 5 ms for communication and small kernels. All values assume FP8 weights and FP8 KV:

| System | Fixed | `a`, ms per token | `b`, ms per token | Pool | Requests/s by §7 |
|---|---|---|---|---|---|
| 8B on 1 H100 | 4.2 ms | 2.6 · 10⁻⁵ | 0.013 | 0.95 M | 21 |
| 8B on 1 B200 | 2.3 ms | 1.1 · 10⁻⁵ | 0.006 | 2.4 M | 46 |
| 70B on 4 H100 | 12 ms | 1.6 · 10⁻⁵ | 0.029 | 1.3 M | 12 |
| 70B on 4 B200 | 7.9 ms | 0.7 · 10⁻⁵ | 0.013 | 3.5 M | 25 |
| 70B on 2 MI355X | 9.8 ms | 1.4 · 10⁻⁵ | 0.023 | 2.8 M | 15 |

Treat them as a starting point for planning, with an uncertainty of perhaps 30%, and replace them by measurements as soon as possible. The table also shows the use of such a model before a purchase: it takes minutes to see that, for this workload, eight H100 with an 8B model serve seven times as many users as with a 70B model, or that two large GPUs can replace four small ones.

The parameters can also be fitted to production data: collect step time, KV tokens, and prefill tokens per step from the logs or metrics, and run a linear regression. With them, you can predict most of what a benchmark will show *before* you run it, and recognize when something is wrong.

---

## 5. A Simulator You Can Run

The following program simulates one replica with continuous batching. Time advances step by step. In each step, all running requests receive a token, and the rest of the token budget is filled with prompts, as in vLLM. It needs only NumPy and simulates 20 minutes of traffic in a few seconds.

```python
import numpy as np

def simulate(rate, minutes=20, budget=2048, max_seqs=256, kv_cap=1_270_000, hit=0.0,
             cv=1.0, prompt=2000, output=300, sigma=1.0, fixed=12.0, per_kv=1.63e-5,
             per_prefill=0.025, seed=0, closed=None):
    """One replica with continuous batching. Times in ms. Returns per-request arrays."""
    rng = np.random.default_rng(seed)
    n = int(rate * 60 * minutes) if closed is None else int(closed * 40)
    ln = lambda mean: np.maximum(1, rng.lognormal(np.log(mean) - sigma**2 / 2, sigma, n)).astype(int)
    P, O = np.minimum(ln(prompt), 60_000), np.minimum(ln(output), 8_000)
    todo = np.maximum(1, (P * (1 - hit)).astype(int))           # uncached prompt tokens
    if closed is None:                                          # open loop, gamma gaps
        arr = np.cumsum(rng.gamma(1 / cv**2, cv**2 * 1000 / rate, n))
    else:
        arr = np.where(np.arange(n) < closed, 0.0, np.inf)      # closed loop
    ttft, tpot, gap, e2e = (np.zeros(n) for _ in range(4))
    first, last = np.zeros(n), np.zeros(n)
    left, out = todo.copy(), np.zeros(n, int)
    run, wait, nxt, t, used, steps, done, issued = [], [], 0, 0.0, 0, 0, 0, closed
    while done < n:
        while nxt < n and arr[nxt] <= t: wait.append(nxt); nxt += 1
        if not run and not wait: t = arr[nxt]; continue
        dec = [i for i in run if left[i] == 0]
        room = budget - len(dec); pre = 0
        for i in [i for i in run if left[i] > 0]:               # continue started prompts
            c = min(left[i], room); left[i] -= c; room -= c; pre += c
        while wait and room > 0 and len(run) < max_seqs and used + P[wait[0]] + O[wait[0]] <= kv_cap:
            i = wait.pop(0); run.append(i); used += P[i] + O[i]
            c = min(left[i], room); left[i] -= c; room -= c; pre += c
        kv = P[run].sum() + out[run].sum()
        t += fixed + per_kv * kv + per_prefill * pre; steps += 1
        for i in [i for i in run if left[i] == 0]:              # one token each
            out[i] += 1
            if out[i] == 1: first[i] = t; ttft[i] = t - arr[i]
            else: gap[i] = max(gap[i], t - last[i])
            last[i] = t
            if out[i] >= O[i]:
                run.remove(i); used -= P[i] + O[i]; done += 1
                e2e[i] = t - arr[i]; tpot[i] = (t - first[i]) / max(1, O[i] - 1)
                if closed is not None and issued < n: arr[issued] = t; issued += 1
    return dict(ttft=ttft, tpot=tpot, gap=gap, e2e=e2e, O=O, P=P, arr=arr, end=t, steps=steps)

def report(r, slo_ttft=2000, slo_tpot=50):
    n = len(r["O"]); w = slice(n // 10, n * 9 // 10)            # skip warm-up and drain
    span = (r["arr"][w].max() - r["arr"][w].min()) / 1000
    ok = (r["ttft"][w] <= slo_ttft) & (r["tpot"][w] <= slo_tpot)
    q = lambda k, p: np.percentile(r[k][w], p)
    return dict(served=r["O"].sum() / r["end"] * 1000, ttft50=q("ttft", 50), ttft95=q("ttft", 95),
                tpot50=q("tpot", 50), tpot95=q("tpot", 95), gap95=q("gap", 95),
                ok=ok.mean(), goodput=ok.sum() / span)

print(report(simulate(rate=10)))
```

**Its simplifications.** The output length is known at admission, so that preemption never happens. CPU time, detokenization, and the network are free. The step-time formula is linear. Real systems are therefore somewhat worse near saturation. The *shapes* of the curves are the same as in measurements, and shapes are what this file is about.

**Default workload:** prompts of 2,000 and outputs of 300 tokens on average, log-normally distributed with a long tail, Poisson arrivals, SLO of 2 s TTFT and 50 ms TPOT.

---

## 6. The Load Curve

The most important experiment in serving is to raise the request rate step by step.

| Requests/s | Output tokens/s | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 | Within SLO | Goodput |
|---|---|---|---|---|---|---|---|
| 2 | 640 | 0.05 s | 0.26 s | 14 ms | 16 ms | 100% | 2.1 |
| 5 | 1,500 | 0.07 s | 0.39 s | 17 ms | 24 ms | 100% | 5.1 |
| 8 | 2,350 | 0.12 s | 0.54 s | 24 ms | 35 ms | 99% | 8.0 |
| 10 | 2,820 | 0.17 s | 0.87 s | 31 ms | 50 ms | 95% | **9.4** |
| 11 | 3,110 | 0.22 s | 1.1 s | 37 ms | 60 ms | 87% | **9.4** |
| 12 | 3,410 | 0.35 s | 1.6 s | 45 ms | 66 ms | 67% | 7.8 |
| 13 | 3,690 | 2.2 s | 5.6 s | 63 ms | 68 ms | 12% | 1.5 |
| 14 | 3,690 | 27 s | 59 s | 63 ms | 67 ms | 0% | 0 |

(Arrivals are random, so the realized rate differs slightly from the nominal one.) Three regions are visible.

**Light load (up to 5 requests per second).** The server has reserves. Latency hardly depends on the load.

**The working range (5 to 11).** TPOT rises steadily, because the batch grows. TTFT remains good. Throughput rises almost in proportion.

**The cliff (from 12).** Between 12 and 13 requests per second, the share of good requests falls from 67% to 12%. At 14, more requests arrive than the server can process, the queue grows without limit, and the measured latency depends only on how long the test runs.

**Three numbers describe the server:** maximum throughput 3,690 tokens per second, maximum goodput 9.4 requests per second, and the rate at the edge of the cliff, about 12. A vendor would advertise the first. You should plan with the second, minus a reserve (§29).

### 6.1 The same curve under different promises

How much does a stricter objective cost? The runs are the same, and only the evaluation differs:

| Requests/s | Strict: 0.5 s, 30 ms | Standard: 2 s, 50 ms | Relaxed: 5 s, 100 ms |
|---|---|---|---|
| 6 | 5.8 | 6.0 | 6.1 |
| 7 | 6.3 | 7.1 | 7.1 |
| 8 | **6.7** | 8.0 | 8.1 |
| 9 | 5.8 | 8.8 | 9.0 |
| 10 | 3.9 | **9.4** | 9.9 |
| 11 | 2.2 | **9.4** | 10.8 |
| 12 | 0.8 | 7.8 | **11.7** |
| 13 | 0.1 | 1.5 | 11.4 |

The strict target reduces capacity by 29%, and the relaxed one raises it by 24%. A premium tier with "twice as fast" responses therefore costs the provider about 40% more hardware than the standard tier. Such a table is the right basis for a discussion with product managers, who otherwise ask for the strictest number without knowing its price.

It also shows that the *position of the maximum* moves. A server operated at 12 requests per second is optimal for relaxed goals and useless for strict ones. There is no "best configuration" without an objective.

---

## 7. Little's Law and Why There Is a Cliff

**Little's law** connects three averages in any stable system:

```
requests in the system = arrival rate · average time in the system
```

At 8 requests per second, a request stays about `0.17 + 300 · 0.025 = 7.7 s`, so 62 requests run at the same time on average. At 11, each stays longer, `11 · 11.5 = 127`.

This contains a feedback loop. More load means a larger batch, a larger batch means slower steps, slower steps mean longer stays, and longer stays mean an even larger batch. As long as throughput grows faster than demand, the system finds an equilibrium. At the cliff, it no longer does.

Where is the limit? Per request, the server must do a certain amount of *exclusive* work: 2,000 prompt tokens at 0.025 ms, which is 50 ms. That alone limits the rate to 20 per second. Decoding shares its steps between all requests, but reading KV is exclusive: 300 steps with 2,150 KV tokens each at `1.63 · 10⁻⁵` ms add 10.5 ms. The fixed 12 ms per step are shared by the batch, and at 256 requests they cost `300 · 12 / 256 = 14 ms` per request. The sum is 75 ms, or **13.4 requests per second**. The simulated server reaches 13.0 (§13).

*This calculation takes two minutes and predicts capacity to within a few percent.* It also shows what to improve. Two thirds of the cost are prefill, which nobody would guess from watching a decode-heavy chat service.

### 7.1 Recovery after a burst

The same reasoning predicts how long an overload lasts. Let the capacity be 13 requests per second and normal traffic 8. For five minutes, 20 per second arrive.

```
Backlog at the end of the burst:   (20 − 13) · 300 s   = 2,100 requests
Free capacity afterwards:          13 − 8              = 5 per second
Time to recover:                   2,100 / 5           = 420 s
```

The simulation agrees: TTFT climbs to 167 seconds, and its P95 falls below 2 seconds 420 seconds after the burst has ended. More than 9,000 requests, nearly all from a period of twelve minutes, miss the target because of a five-minute event. A burst of two minutes at the same rate still spoils 3,200 requests and needs two more minutes to recover.

Two conclusions. **The time to recover depends on the reserve:** at a normal load of 11 instead of 8, it would be `2,100 / 2 = 1,050` seconds, more than 17 minutes. And **new replicas help only if they are ready sooner than the queue disappears on its own.** With a startup time of eight minutes, autoscaling comes too late for this event (File 19).

---

## 8. Burstiness

Real traffic is not a Poisson process. Users react to events, batch jobs start on the hour, and agents fan out. Burstiness is described by the coefficient of variation (CV) of the time between arrivals: 0 for a metronome, 1 for Poisson, 2 and more for bursts.

| CV | TTFT P95 at 8/s | Within SLO | TTFT P95 at 11/s | Within SLO |
|---|---|---|---|---|
| 0.3 | 0.40 s | 100% | 0.85 s | 91% |
| 1 (Poisson) | 0.54 s | 99% | 1.1 s | 87% |
| 2 | 1.1 s | 95% | 2.7 s | 66% |
| 3 | 3.0 s | 84% | 5.0 s | 42% |

The *average* load is the same in every row. At 8 requests per second, a server that handles Poisson traffic perfectly fails for every sixth request at a CV of 3.

**Consequences.** Test with bursts. In `vllm bench serve`, `--burstiness` is the shape parameter of a gamma distribution, `1 / CV²`: a value of 0.25 gives a CV of 2, and `inf`-rate tests say nothing about it. Better still, replay recorded timestamps. And remember that a *large* pool of servers smooths bursts: the relative fluctuation falls with the square root of the traffic. This is a strong argument for sharing capacity between applications.

---

## 9. The Token Budget

`max_num_batched_tokens` limits prompt tokens per step (File 04 §5). The simulation shows both of its effects.

| Budget | Longest gap, P95 | TTFT P95 at 8/s | Within SLO at 8/s | TTFT P95 at 11/s | Within SLO at 11/s |
|---|---|---|---|---|---|
| 512 | 27 ms | 4.2 s | 75% | 267 s, overloaded | 0% |
| 1,024 | 40 ms | 0.90 s | 100% | 4.6 s | 58% |
| 2,048 | 66 ms | 0.54 s | 99% | 1.1 s | 87% |
| 4,096 | 117 ms | 0.47 s | 99% | 0.73 s | 88% |
| 8,192 | 219 ms | 0.44 s | 99% | 0.66 s | 88% |
| 16,384 | 424 ms | 0.43 s | 99% | 0.66 s | 88% |

**A small budget buys smoothness with capacity.** At 512, each step carries at most 512 prompt tokens and costs 12 ms of fixed time. The server needs 22,000 prompt tokens per second at rate 11, but it can process only `512 / (12 + 5 + 13) ms = 17,000`. It collapses at a load that others handle easily.

**A large budget brings little beyond a certain point.** From 4,096 on, TTFT hardly improves, and only the longest pause grows, up to 0.4 s.

**The knee lies where `b · budget` is a few times the fixed cost.** Here 2,048 tokens take 51 ms against 12 ms. This rule transfers to other hardware. On a B200 with three times the prefill speed, the same pause allows 6,000 tokens.

The engines' defaults (2,048 for servers on smaller GPUs, 8,192 on H100 class, 16,384 on the largest) follow this logic, with a preference for throughput.

---

## 10. The Concurrency Limit

`max_num_seqs` (vLLM) and `--max-running-requests` (SGLang) limit the batch.

| Limit | At 8/s: TTFT P95 | TPOT P95 | At 11/s: TTFT P95 | TPOT P95 | Within SLO | Max. tokens/s |
|---|---|---|---|---|---|---|
| 64 | 3.2 s | 31 ms | 293 s, overloaded | 30 ms | 0% | 2,480 |
| 128 | 0.54 s | 35 ms | 3.9 s | 48 ms | 67% | 3,220 |
| 192 | 0.54 s | 35 ms | 1.1 s | 60 ms | 87% | 3,560 |
| 256 | 0.54 s | 35 ms | 1.1 s | 60 ms | 87% | 3,690 |

The limit exchanges one kind of latency for another. With 128, TPOT never exceeds 50 ms, and the waiting moves into the queue. *Overall goodput is not better.* A limit is useful for three purposes: to guarantee TPOT for those who have been admitted, to move excess requests to other replicas early, and to prevent memory exhaustion.

### 10.1 From a cliff to a plateau

A batch limit alone moves the problem into the queue. Combine it with **rejection**: a request that has waited more than 1.2 seconds is refused, and the client or router tries elsewhere.

| Requests/s offered | No protection | Rejection only | Limit of 130 plus rejection |
|---|---|---|---|
| 12 | 7.8 | – | **10.6** |
| 14 | 0 | 1.6 | **10.9** |
| 16 | 0 | 0.5 | **10.9** |

*(Goodput in requests per second.)*

Three lessons follow. Under overload, the protected server delivers *more* good answers than the unprotected one ever does, even at its best point, because the batch stays in the efficient range. Rejection alone does not help, since the admitted requests still push the batch beyond the TPOT target. And the plateau is flat: twice the load does no harm. **Every production service should have both limits.** vLLM provides `--max-num-seqs` and the queue limits of File 04 §16, and SGLang `--max-running-requests` and `--max-queued-requests`.

To find the batch limit, solve the step-time formula for the TPOT target. The steps must stay below 50 ms including the prefill that is mixed in. In a steady state, the prefill of all arrivals takes a share of `λ · 50 ms` of every second, here 55% at 11 requests per second. So pure decoding steps must stay below about `50 · 0.45 = 22 ms`: `(22 − 12) / (1.63 · 10⁻⁵ · 2,150) = 285`. The simulation says 130 to 150, since short requests with bad luck and the P95 are stricter than the average. *Start with half of the calculated value, and adjust by measurement.*

**The row with 64 is the classic misconfiguration.** All metrics on the GPU look relaxed. TPOT is excellent. And users wait for minutes, because a number in a configuration file is too small.

---

## 11. Prefix Caching

Assume that a share of all prompt tokens is found in the cache.

| Hit rate | Goodput at 12/s | At 16/s | At 20/s | At 24/s | TTFT P95 at 16/s |
|---|---|---|---|---|---|
| 0% | 7.8 | 0 | – | – | overloaded |
| 50% | 11.7 | 15.7 | 2.6 | 0 | 0.34 s |
| 80% | 11.7 | 15.8 | 20.1 | 24.1 | 0.08 s |

From zero to 80%, the capacity of the same hardware rises from 9.4 to more than 24 requests per second. No kernel, no quantization, and no scheduler comes close to this effect, and it may cost nothing but the order of text in a prompt (File 07 §4).

It also explains why benchmark results differ so widely. *Whoever runs a test with repeated prompts, deliberately or not, measures the left or the right end of this table.* Always report the hit rate together with the result.

---

## 12. Bytes Per Token of KV

Changing the KV cache from FP8 to BF16 doubles `a` and halves the pool:

| | TPOT P50 at 8/s | TPOT P50 at 11/s | Within SLO at 11/s |
|---|---|---|---|
| FP8 KV | 24 ms | 37 ms | 87% |
| BF16 KV | 30 ms | 61 ms | 18% |

At moderate load, the difference is 25%, and near the limit it decides between working and failing. This is a general pattern: *a change that looks small on an idle server may have a large effect near saturation, where every millisecond feeds back into the batch size* (§7). Always evaluate options under load.

### 12.1 Speculative decoding under load

The simulator can be extended by speculation. Each decoding request now costs `k + 1` verified tokens per step, drafting adds 3% to the fixed time per draft token, and each draft token is accepted with probability `p`, up to the first rejection. (Here, decode tokens also pay the compute cost `b`, which is why the values without speculation are slightly worse than in §6.)

| | TPOT P50 at 1/s | At 8/s | At 11/s | Within SLO at 11/s |
|---|---|---|---|---|
| No speculation | 12.7 ms | 27 ms | 49 ms | 53% |
| `k = 2`, `p = 0.7` | 6.2 ms | 12 ms | 21 ms | **97%** |
| `k = 4`, `p = 0.7` | **5.2 ms** | **11 ms** | 20 ms | 88% |
| `k = 4`, `p = 0.4` | 8.9 ms | 24 ms | 42 ms | 0%, overloaded |

With good drafts, speculation halves TPOT at every load, and since requests leave sooner, the batch shrinks and capacity rises too. This contradicts the common statement that speculation helps only at low load. *For models whose decoding is limited by reading KV and weights, it can help up to the cliff.* But the last row shows the danger. With poor acceptance, the same option breaks a server at a load that it could otherwise bear, because rejected tokens consume the compute time that prefill needs.

Note also that the best `k` depends on the load: 4 at low load, 2 near saturation. File 12 discusses engines that adapt it automatically.

---

## 13. Open and Closed Loops

There are two ways to generate load.

**Closed loop:** a fixed number of clients, each sending its next request when the previous one is finished. The option is `--max-concurrency`.

**Open loop:** requests arrive at given times, no matter how the server is doing. The option is `--request-rate`.

The closed loop for the same server:

| Clients | Requests/s | Output tokens/s | TTFT P95 | TPOT P50 |
|---|---|---|---|---|
| 1 | 0.2 | 83 | 0.13 s | 12 ms |
| 8 | 2.0 | 575 | 0.21 s | 13 ms |
| 32 | 6.0 | 1,720 | 0.25 s | 18 ms |
| 64 | 8.5 | 2,630 | 0.31 s | 24 ms |
| 128 | 11.0 | 3,390 | 0.46 s | 37 ms |
| 192 | 12.5 | 3,760 | 0.92 s | 51 ms |
| 256 | 13.0 | 3,900 | 2.5 s | 64 ms |

Nothing ever collapses here. When the server slows down, the clients send less. This is *coordinated omission*: the test politely stops asking exactly when it would hurt. The table is correct for a system with a fixed number of agents or batch workers. For a public service with thousands of independent users, it is much too optimistic about latency.

**Use the closed loop** to measure throughput at a certain batch size, to compare engines in a stable state, and for batch jobs. **Use the open loop** to find the capacity of a service. Do not mix the two by giving a rate *and* a low concurrency limit without intention: the limit silently turns an open test into a closed one.

---

## 14. How Long Must a Test Run?

The same experiment at 11 requests per second with different random seeds:

| Duration | TTFT P95 for three seeds | Within SLO |
|---|---|---|
| 1 minute (660 requests) | 0.69 s, 0.87 s, 1.34 s | 92%, 95%, 87% |
| 5 minutes | 1.09 s, 1.40 s, 1.58 s | 90%, 85%, 88% |
| 20 minutes (13,200 requests) | 1.26 s, 1.18 s, 1.14 s | 86%, 84%, 85% |

A one-minute test varies by a factor of two and is systematically too optimistic, because the queue has not had time to build up. Someone who compares two configurations with one-minute runs and finds a 20% difference has measured noise.

**Practical rules**

- Near saturation, run at least 10 to 20 minutes. At light load, fewer minutes suffice.
- Repeat with three different seeds. If the results overlap, the configurations are equal for you.
- Use the *same* seeds for both configurations. The comparison then becomes much sharper, because both see identical traffic.
- Report the spread, not only the mean.

### 14.1 Is B better than A?

Suppose configuration A yields TTFT P95 values of 1.26, 1.18, and 1.14 s with three seeds, and B yields 1.10, 1.07, and 1.01 s with *the same* seeds. The ranges nearly touch, and one might hesitate. But compare in pairs: B is better by 0.16, 0.11, and 0.13 s, each time. The mean difference is 0.13 s with a spread of 0.025, which is convincing. Pairing removes the variation that both have in common, the luck of the arrival times.

For percentiles, resampling is simple and robust: draw requests with replacement a thousand times, compute P95 each time, and look at the range. Resample whole time blocks of a minute and not single requests, because neighbouring requests influence each other.

And before you celebrate 4%, ask whether anybody would notice, and what it costs to maintain the option that brings it.

---

## 15. Length Distributions

Many benchmarks use fixed lengths, such as 1,024 tokens in and 128 out. With equal averages but almost constant lengths, the simulated server looks better:

| | TTFT P95 at 11/s | TPOT P95 | Within SLO | Goodput at 12/s |
|---|---|---|---|---|
| Fixed lengths | 0.42 s | 45 ms | 99% | 10.5 |
| Log-normal, long tail | 1.1 s | 60 ms | 87% | 7.8 |

One prompt of 40,000 tokens blocks the budget for 20 steps, and everybody behind it waits. Fixed lengths also let all requests of a batch finish together, produce perfectly full tiles, and avoid fragmentation. *Synthetic fixed-length tests are fine for regression tests and wrong for capacity planning.*

**Who waits?** At 10 requests per second, grouped by prompt length:

| Prompt tokens | Share of requests | TTFT P50 | TTFT P95 |
|---|---|---|---|
| below 1,000 | 42% | 0.10 s | 0.80 s |
| 1,000–3,000 | 39% | 0.15 s | 0.86 s |
| 3,000–10,000 | 17% | 0.28 s | 0.91 s |
| above 10,000 | 2% | 0.59 s | 1.41 s |

The medians reflect a request's own size, as expected. The P95 values are nearly equal in all classes below 10,000. A short prompt that arrives behind a long one waits as long as the long one does. *Under first-come-first-served scheduling, the tail of small requests is made by large requests.* This is what cache-aware and size-aware policies (File 08 §11 and §12) try to repair.

The workload type changes the picture even more. The same server, with the same definition of good service:

| Workload | Prompt / output | Hit rate | Goodput, about | Output tokens/s at that point |
|---|---|---|---|---|
| Chat | 2,000 / 300 | 0% | 9.4/s | 2,800 |
| RAG | 6,000 / 200 | 0% | 2.8/s | 610 |
| RAG with good caching | 6,000 / 200 | 60% | 6.8/s | 1,370 |
| Agents | 20,000 / 400 | 60% | 1.5/s | 830 |
| Agents, good caching | 20,000 / 400 | 95% | more than 3/s | more than 1,200 |
| Reasoning | 1,000 / 3,000 | 0% | more than 2.5/s | more than 6,200 |

The output rate of one server ranges from 610 to over 6,000 tokens per second. *A statement such as "model X runs at 5,000 tokens per second on Y" has no meaning without the workload.*

---

## 16. Benchmark Tools

| Tool | Strengths |
|---|---|
| `vllm bench serve` | Many data sets, rate and concurrency control, burstiness, ramps, goodput, timeline plots |
| `vllm bench sweep serve` / `serve_workload` | Starts servers with different options and compares them; finds the latency-throughput curve |
| `vllm bench throughput`, `latency`, `startup`, `forward` | Offline throughput, a single batch, cold start, the pure model step |
| GuideLLM | Recommended by the vLLM documentation for production servers. Sweeps, reports, any OpenAI-compatible endpoint |
| `python -m sglang.benchmark.server_traffic` | Works with SGLang, vLLM, TensorRT-LLM, and others. Shared-prefix, agentic, and Mooncake traces, steady-state window |
| AIPerf (NVIDIA) | Successor of GenAI-Perf. Trace replay, the basis of InferenceX's agent test |

A complete example with vLLM:

```bash
vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
  --base-url http://server:8000 --model my-model \
  --dataset-name sharegpt --dataset-path traffic.json \
  --num-prompts 10000 --request-rate 10 --burstiness 0.5 \
  --num-warmups 50 --seed 1 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --goodput ttft:2000 tpot:50 \
  --save-result --metadata version=0.36.0 gpu=4xH100
```

And a sweep over workload levels:

```bash
vllm bench sweep serve_workload \
  --serve-cmd 'vllm serve my-model' \
  --bench-cmd 'vllm bench serve --model my-model --dataset-name random --num-prompts 2000' \
  --workload-var max_concurrency --output-dir results --experiment-name first
```

**The client can be the bottleneck.** A single Python process handles some hundred to a few thousand streams. If the measured TTFT at low load is much higher than the server's own metric `vllm:time_to_first_token_seconds`, the client or the network is slow. Run the client on another machine than the server, but in the same network zone. SGLang's tool has a client written in Rust for high rates (`--rust-client`).

### 16.1 Reading the output

A result of `vllm bench serve` looks like this (shortened, with the simulated values of §6 at a rate of 10):

```
Successful requests:                     12000
Failed requests:                         0
Benchmark duration (s):                  1271.07
Request throughput (req/s):              9.44
Output token throughput (tok/s):         2816.42
Peak concurrent requests:                171
Mean TTFT (ms):                          275.31
P95 TTFT (ms):                           871.28
P95 TPOT (ms):                           49.62
```

Read it in this order. *Failed requests:* if there are any, stop here. *Achieved rate against requested rate:* 9.44 for 10 is fine, because the test includes the time in which the last requests drain. 9.44 for 14 would mean that the server is overloaded and all latencies depend on the test's duration. *Peak concurrency:* did it reach a limit, of the server or of the client? Only then the latencies. The mean TTFT is there out of habit.

---

## 17. Data Sets and Traces

**ShareGPT,** the classic, consists of conversations from early 2023. Prompts average a few hundred tokens. It resembles neither today's system prompts of several thousand tokens nor reasoning nor agents. Use it for comparisons with older results and not for planning.

**Random tokens** give full control and defeat the cache. Watch two traps. Random tokens may decode and re-encode to a different number of tokens. And speculative decoding accepts almost nothing on random text, which makes it look useless.

**Generated shared prefixes** (`generated-shared-prefix` in SGLang, `prefix_repetition` in vLLM) allow you to set the hit rate.

**Traces** contain arrival times, lengths, and prefix hashes of real traffic without its content. BurstGPT and the Mooncake traces are public. Since 2026, there are traces of coding agents. InferenceX's agent scenario, for instance, replays sessions with a median input of about 142,000 tokens and outputs of a few hundred, including pauses between turns and parallel sub-agents.

**The best data set is your own log.** Record for each request: timestamp, session, number of input and output tokens, and a chained hash per block of 512 tokens. This contains no text, and it is enough to reproduce load, caching, and routing exactly. One day of traffic from each season of your business is worth more than any public data set.

---

## 18. A Benchmark Protocol

1. **Write down the question.** "Which of two configurations serves our chat traffic at lower cost within the SLO?" A benchmark without a question produces numbers without meaning.
2. **Fix the environment:** versions of engine, driver, and CUDA, GPU model, clocks and power limits, all options, the model's revision, quantization.
3. **Check correctness first.** Run a small evaluation. A misconfigured model that generates garbage may be very fast.
4. **Warm up** until compilation and first allocations are done.
5. **Reset or prepare the cache** deliberately. Between runs, call `/reset_prefix_cache` (vLLM, developer mode) or `/flush_cache` (SGLang). If your production has warm caches, fill them in the same way for each run.
6. **Control the output length.** With `--ignore-eos` and lengths from a distribution, runs become comparable. Without it, a different quantization might simply produce shorter answers and appear faster.
7. **Sweep the load** from light to overloaded. Never test a single point.
8. **Run long enough and repeat** (§14).
9. **Record server metrics too:** batch size, KV usage, hit rate, preemptions, queue length. They explain the client's numbers.
10. **Archive everything,** including raw per-request data. Questions come up later.

### 18.1 Performance and quality together

Several options trade quality for speed: quantized weights, quantized KV, lossy speculation, sparse attention budgets, and shorter reasoning. A performance table without a quality column invites bad decisions. A practical procedure:

1. **Choose three evaluations:** one that resembles your task, one with long contexts, and one with exact answers, such as mathematics or code with tests. Together they should run within an hour.
2. **Measure the noise first.** Run the baseline three times. With 500 questions and an accuracy of 80%, the standard error is `√(0.8 · 0.2 / 500) = 1.8` percentage points. Differences below about 5 points between two *independent* runs mean nothing at this size. Use more questions, or compare question by question.
3. **Evaluate through the real server** with the same options as in production, including caching and speculation. Bugs in templates and parsers are found this way as well.
4. **Report pairs:** goodput and score. An option that raises goodput by 60% and lowers the long-context score by 3 points may be right for chat and wrong for contracts.
5. **Look at 20 outputs yourself.** Repetition, wrong languages, or broken formatting are obvious to a reader and can be invisible in a score.

---

## 19. Common Mistakes

| Mistake | Effect |
|---|---|
| Testing with infinite rate only | You see throughput and learn nothing about latency |
| Reporting averages | The tail is invisible |
| Test of one minute | Noise, and too optimistic (§14) |
| Repeating the same prompts | You measure the cache |
| Comparing engines with different defaults | You compare configurations. Budgets, caching, and KV precision differ |
| Different output lengths | TPOT and throughput are not comparable |
| Counting input tokens as throughput without saying so | Impressive and misleading, especially with cache hits |
| Client on the server machine | Both compete for the CPU |
| Ignoring failures | Rejected or timed-out requests often disappear from latency statistics. An overloaded server that rejects half of the requests looks fast |
| Comparing a system with 8 GPUs with one of 72 | Always divide by GPUs, by power, or by cost |
| Choosing the best of many runs | Selection bias |

---

## 20. Reading Published Results

**MLPerf Inference** is the most formal comparison. Rules, accuracy targets, and review are strict. Version 6.1 appeared in September 2026 with 30 submitters. It includes DeepSeek-R1 and gpt-oss-120b, among others, in *offline*, *server*, and *interactive* scenarios, and new agentic tests. Submissions are tuned by vendors for months, which tells you what is possible and not what you will get on the first day.

**InferenceX** (from SemiAnalysis, formerly InferenceMAX) runs open-source engines on many systems continuously and publishes the configurations. It shows complete curves, throughput per GPU against interactivity, and since 2026 an agentic scenario that replays recorded coding sessions. For practitioners, it is the most useful public source, because one can look up the exact command.

**Blog posts of vendors and projects** are written to show a strength. This is legitimate, and they often contain valuable details. Ask of each:

- Which workload, and does it resemble mine?
- Which point on the curve? "Up to" refers to the best one.
- Which baseline, which version, which options?
- Per GPU, per watt, per dollar, or per system?
- Was quality checked?
- Is the hit rate stated?

**A quick plausibility test.** Compute the bound from File 01: `bandwidth / bytes per step` for decoding and `FLOPS / operations per token` for prefill. Claims above it rely on caching, speculation, or a mistake. For example, a 70B model in FP8 on one H200 can perform at most `4.8 TB/s / 70 GB = 69` steps per second. A claim of 150 tokens per second for a *single user* requires speculative decoding.

---

## 21. Comparing Engines Fairly

If you want to choose between vLLM and SGLang for your service:

1. Use the current release of both, with the container images of the projects.
2. Give each *half a day of tuning by the same person*, with the same goal, and record the options.
3. Match what must be equal: weights, quantization, KV precision, maximum length, number of GPUs.
4. Let differ what is a matter of design: scheduler, backends, budgets.
5. Compare *curves* and not points. The curves may cross.
6. Test with your traffic, at your hit rate, including the router if you use several replicas.
7. Include what does not appear in performance figures: startup time, features, stability during a week of load, quality of error messages, the ability of your team to read the code.

Expect differences of 0 to 30% in either direction, which change with every release. If a factor of two appears, something is misconfigured. *Most teams should therefore choose by features and experience, and repeat the comparison once or twice a year.*

---

## 22. Tuning: the Order of Work

Improvements differ by orders of magnitude. Work from the largest lever to the smallest.

| Step | Typical gain | Effort |
|---|---|---|
| 1. Correct configuration (nothing absurd, graphs active, right quantization) | up to several times | Hours |
| 2. Prompt order and cache hit rate | 1.5–4× with shared content | Hours to days |
| 3. Routing between replicas | 1.2–2× | Days |
| 4. Smaller or sparser model, better quantization | 1.5–4× | Weeks, with evaluation |
| 5. Batch limits matched to the SLO | 1.1–1.5× | Hours |
| 6. Speculative decoding | 1.3–2.5× in latency, at low to medium load | Days |
| 7. Parallel layout (TP, DP, EP) | 1.1–2× | Days |
| 8. Disaggregation | Better tails, 1.0–2× goodput for large deployments | Weeks |
| 9. Kernels and backends | 1.0–1.3× | Hours to try |

**The method for each step:** state a hypothesis with an expected size ("a hit rate of 60% should halve prefill and raise capacity to 15 per second"), change one thing, measure under load, compare with the expectation, keep or revert, and write it down. If the result differs from the expectation, find out why before you continue. The difference is where you learn something.

---

## 23. vLLM Options That Matter

| Option | Default | Raise it when | Lower it when |
|---|---|---|---|
| `--max-num-batched-tokens` | 2,048 to 16,384 by hardware | TTFT is high and gaps are acceptable | Pauses are too long |
| `--max-num-seqs` | 256 or 1,024 for servers | A queue exists although KV is free | TPOT exceeds the target |
| `--gpu-memory-utilization` | 1.0 with the extensible cache on CUDA and ROCm, 0.92 otherwise | – | Other processes need the GPU |
| `--kv-cache-dtype` | from the checkpoint | – | Use `fp8` if quality tests pass |
| `--max-model-len` | from the model | – | Your requests are shorter, to protect against outliers |
| `--max-num-queued-reqs` | off | – | Set it to reject early under overload (File 04 §16) |
| `--long-prefill-token-threshold` | 0 | Short prompts wait behind long ones | |
| `--speculative-config` | off | Latency matters and the load is moderate | At saturation |
| `-O2` | default | | `-O0` or `--enforce-eager` for debugging |

**No longer available:** `--swap-space`, `--num-scheduler-steps`, `--speculative-model`, and other options from the V0 era. If a guide mentions them, it is outdated, and its other advice probably is too.

A typical start for a chat service on 4 H100:

```bash
vllm serve $MODEL --tensor-parallel-size 4 --kv-cache-dtype fp8 \
  --max-num-batched-tokens 4096 --max-num-queued-reqs 200
```

Then measure the load curve and change only what the data suggest.

---

## 24. SGLang Options That Matter

| Option | Role |
|---|---|
| `--mem-fraction-static` | Weights plus KV pool. Raise until 5 to 8 GB remain free |
| `--schedule-conservativeness` | Below 1 if token usage stays low with a queue, above 1 if requests are retracted often |
| `--chunked-prefill-size`, `--enable-mixed-chunk`, `--prefill-decode-interval` | Smoothness of streams (File 09 §9) |
| `--max-running-requests` | Upper bound for TPOT |
| `--cuda-graph-max-bs-decode` | At least the largest batch |
| `--kv-cache-dtype` | FP8 doubles the capacity |
| `--schedule-policy` | `fcfs` for services, `lpm` for batch jobs with shared prefixes |
| `--enable-hicache` | When the working set exceeds GPU memory (File 08 §20) |

File 09 §35 contains two complete recipes. The log lines described in File 09 §32 replace a profiler in most cases.

---

## 25. Case 1: A Chat Service

*Traffic:* 6 requests per second on average at noon, bursts to 9, prompts of 2,000 tokens with a system prompt of 800, conversations of 5 turns, 300 output tokens. *SLO:* TTFT P95 of 2 s, TPOT P95 of 50 ms. *Hardware:* replicas with 4 H100.

**Baseline.** One replica, no attention to caching. The curve of §6 applies: 9.4 good requests per second at the most. With bursts of CV 2, the usable rate is about 8. Two replicas are needed for peaks and for the failure of one.

**Step 1: the prompt.** The system prompt began with the date and the user's name. After moving both behind the fixed text, 800 of 2,000 tokens are shared by everyone, and the history of a conversation is reused as well. The hit rate rises to 55%.

**Step 2: routing.** With two replicas and random routing, a follow-up turn finds its history with a probability of one half. Session affinity restores the full effect.

**Result.** The simulator predicts for a hit rate of 50% more than 15 good requests per second per replica. One replica could now carry the load. Two remain for availability, at a comfortable utilization of 25%, and the *next* doubling of traffic requires no new hardware.

**What was not done:** no change of token budget, attention backend, or scheduler. They would have brought a few percent at best.

---

## 26. Case 2: Retrieval and Summaries

*Traffic:* prompts of 6,000 tokens, answers of 200, hit rate zero at the beginning.

The table in §15 shows 2.8 good requests per second. The cost per request, by the calculation of §7, is `150 ms prefill + 20 ms KV + 9 ms shared`. Prefill makes up 84%.

**What helps:** everything that reduces prefill. Put instructions first and documents in a stable order (File 08 §32), and cache frequent documents on the host (HiCache or a connector). Rank and send *three* good passages instead of ten mediocre ones, which halves the prompt and often improves answers. Choose hardware with high compute, since B200 with FP4 has about four times the prefill speed of H100 with FP8.

**What does not help:** speculative decoding, KV quantization, higher memory bandwidth. They accelerate the 16%.

**A trap.** In this workload, TPOT looks bad at P95, 55 ms even at 3 requests per second. The reason is not decoding but the prefill of others in the same steps. Lowering the token budget improves TPOT and destroys TTFT. For large installations, separate prefill servers are the clean solution (File 15).

---

## 27. Case 3: Reasoning and Agents

**Reasoning:** prompts of 1,000 and outputs of 3,000 tokens. Prefill is 25 ms per request, but a request occupies a slot for 3,000 steps. The server handles 2.5 requests per second with more than 6,000 output tokens per second and a TPOT of 21 ms, without having reached its limit.

- *Users wait for the end of thinking:* `3,000 · 21 ms = 63 s`. TPOT is everything. Speculative decoding with a factor of two saves half a minute.
- *KV grows during the request.* The pool is filled by outputs, not by prompts, and admission must anticipate this (File 09 §10).
- *Bandwidth is the relevant hardware property.*

**Agents:** prompts of 20,000 tokens, outputs of 400, dozens of turns. At a hit rate of 60%, the server manages 1.5 good requests per second. At 95%, more than 3, with a TTFT of 0.1 s. In this workload, *cache residency is the entire problem*: sessions must return to the same replica, and their KV must survive the tool call. Everything else is secondary.

**Mixed traffic.** If all three types share one server, the RAG prompts disturb the TPOT of reasoning, and reasoning fills the memory that agents need for their caches. With enough traffic, give each type its own pool of replicas with its own options. With little traffic, use priorities.

### 27.1 Case 4: offline batch

*Task:* classify 10 million documents of 1,500 tokens with a prompt of 500 and an answer of 5 tokens, on eight H200 with an 8B model.

Latency is irrelevant, and prefill is nearly everything. An H200 in FP8 with 2 PFLOPS at 60% efficiency processes `1.2 · 10¹⁵ / (2 · 8 · 10⁹) = 75,000` prompt tokens per second.

```
Uncached:   10⁷ · 2,000 / (8 · 75,000)  = 33,000 s  =  9.3 h
With the 500-token prompt cached:  1,500 tokens   =  6.9 h
```

- **One engine per GPU,** no tensor parallelism (§28).
- **A large token budget,** 32,000 or more, since pauses do not matter.
- **Prompt first, document last,** so that the instruction is shared.
- **Limit the answer** to a choice from a list (File 08 §24). With one token instead of five, decoding steps disappear almost completely.
- **Keep the queue filled.** The offline `LLM` class does this by itself.
- **Checkpoint progress** every few thousand documents, because in seven hours something may fail.

The most effective step may lie elsewhere: a smaller model, tested on 1,000 labelled examples, could be sufficient and four times faster.

---

## 28. Scaling Across GPUs

**Scaling efficiency** is `throughput(N) / (N · throughput(1))`. Compare at equal latency and not at equal batch size.

For the running example, the terms of §4 change with the TP degree:

| | TP=4 | TP=8 |
|---|---|---|
| Reading weights | 7 ms | 3.5 ms |
| Communication and small kernels | 5 ms | 5.5 ms |
| `a` (KV) | 1.63 · 10⁻⁵ | 0.8 · 10⁻⁵ |
| `b` (prefill) | 0.025 ms | 0.014 ms |
| Pool | 1.27 M tokens | 3.0 M tokens |

By the formula of §7, one TP=8 replica costs `28 + 5 + 9 · 300 / 256 = 44 ms` per request: 23 requests per second. Two TP=4 replicas reach `2 · 13.4 = 27`. *At saturation, two small replicas win by 17%.* At low load, the large replica answers with a TPOT of 9 instead of 12 ms.

The general rule: the lowest TP degree at which the model fits with enough KV memory gives the best throughput, and higher degrees buy latency. Exceptions are MoE models, where expert parallelism improves both (File 05 §10.4), and cases in which the smaller replica has too little memory left for KV.

**When scaling disappoints,** look at: communication over PCIe instead of NVLink, uneven placement of experts, the CPU as a common bottleneck of all ranks, and a client that cannot generate more load.

---

## 29. From Benchmark to Number of GPUs

**The steps, with numbers:**

1. **Peak demand.** 1.5 million requests per day, 40% of them within 4 hours: `600,000 / 14,400 s = 42` requests per second. Within the hour, peaks are 1.3 times higher: 55.
2. **Capacity per replica** at the SLO, from your own load curve with realistic bursts: 9 requests per second.
3. **Raw number.** `55 / 9 = 6.1`, so 7 replicas.
4. **Headroom for imbalance and bursts.** Plan for 75% utilization: `55 / (9 · 0.75) = 8.1`, so 9.
5. **Failure.** One replica may fail, and one may be in an update: 11.
6. **Growth** until the next delivery of hardware: +30%: 14 to 15 replicas of 4 GPUs.

From 7 to 15: *the difference between a benchmark and reality is a factor of two.* Whoever presents only the first figure will be asked unpleasant questions later. Whoever presents only the last one will be asked them immediately. Present the steps.

**The night.** At 3 a.m., the demand is 5 requests per second, and 14 of 15 replicas are idle. Fill them with batch work, scale down, or accept it. This decision affects the cost per token more than most technical optimizations (§30).

---

## 30. Cost Per Token

```
cost per million output tokens = price per hour / (tokens per hour) · 10⁶
```

A replica with 4 H100 at $3.00 per GPU and hour costs $12 per hour. In the chat case:

| Assumption | Output tokens/s | $ per million output tokens |
|---|---|---|
| Maximum throughput (cliff) | 3,690 | $0.90 |
| Maximum goodput | 2,820 | $1.18 |
| At 75% of that, during the peak | 2,100 | $1.59 |
| Average over the day at 40% of peak use | 850 | $3.92 |
| With a hit rate of 50%, same average use of a fleet reduced to 60% | 1,400 | $2.38 |

The figure at the top appears in presentations, and the one near the bottom on the invoice. **Utilization over the day is the largest factor,** followed by cache hits.

*Input and output.* Providers charge separately. By the cost calculation of §7, a request consumes 50 ms for 2,000 input tokens and 25 ms for 300 output tokens. An output token is then `(25/300) / (50/2,000) = 3.3` times as expensive as an input token, which roughly agrees with common price lists. A cached input token costs almost nothing in computation. Providers charge a tenth or less for it.

File 20 continues with the economics of the market.

### 30.1 Tokens per watt

Where power and not hardware is scarce, the denominator changes. Four H100 with their share of the server draw about 4 kW under load. At 2,820 output tokens per second, this is `4,000 / 2,820 = 1.4` joules per output token, or 0.39 kWh per million. At $0.10 per kWh, energy costs $0.04 per million tokens, 3% of the total. Energy is not a cost problem at the level of a single service. It is a *capacity* problem for data centers with a fixed grid connection, and there, the engineer who raises tokens per watt by 30% has built a third of a new data center.

Lowering the power limit is an easy lever. Decoding is limited by memory, and a GPU at 70% of its power often keeps more than 90% of its decode speed. Prefill suffers more. Measure both before you decide.

---

## 31. Finding a Bottleneck

The following questions lead to the cause in most cases. The first "yes" decides.

1. **Is the client limited?** Compare TTFT measured by the client with the server's metric.
2. **Is there a queue?** (`vllm:num_requests_waiting`, `sglang:num_queue_reqs`)
   - *with KV full:* memory limits. Shorter contexts, KV compression, more GPUs.
   - *with KV not full:* a limit is set too low, or admission is too careful (File 09 §32).
3. **Is the GPU idle between steps?** CPU limit: more tokenizer processes, faster cores, longer streaming interval.
4. **Do steps take longer than the estimate from §4?** Kernel, communication, or graph problem (File 10 §27).
5. **Do steps match the estimate?** Then the server works as it should. Improve the workload (hit rate, lengths) or the hardware.

In our experience, answer 5 is more frequent than people expect, and it is good news: the remaining options are few and clear.

### 31.1 An investigation from start to finish

*(Constructed from typical elements.)* On Tuesday, the P95 of TTFT rises from 0.8 to 4 seconds. The number of requests is unchanged.

**10:05.** The dashboard shows a waiting queue and KV usage of 0.97, with preemptions since 09:40. So memory is the limit. (Question 2 of the list.)

**10:10.** Running requests are fewer than usual, 90 instead of 130. If fewer requests fill the memory, each must be longer. The panel with token counts confirms it: the average prompt has risen from 2,000 to 3,400 tokens.

**10:20.** Grouped by API key, one customer sends 6% of the requests and 45% of the prompt tokens. Their prompts have 28,000 tokens. The hit rate for this key is zero.

**10:30.** The customer has released a new version, which adds the complete product catalog to each prompt, *after* a line with the current time. Therefore nothing is cached.

**10:35, immediate measure.** A token limit per minute for this key and lower priority. TTFT returns to normal within two minutes.

**Next day, permanent solution.** The customer moves the time to the end. Their hit rate rises to 96%, and they consume less capacity than before the release, although they send the entire catalog. A new alert reports keys with many tokens and a low hit rate.

Not a single engine option was changed. The investigation took half an hour because the necessary metrics, including tokens *per key*, existed. That is the real lesson.

---

## 32. Production Monitoring

**One dashboard per service with these panels:**

| Panel | Metrics (vLLM names) | Look for |
|---|---|---|
| Latency | `time_to_first_token_seconds`, `inter_token_latency_seconds`, `e2e_request_latency_seconds` | P50 and P95 against the SLO |
| Load | `num_requests_running`, `num_requests_waiting` | Growing queues |
| Memory | `kv_cache_usage_perc`, `num_preemptions` | Preemptions above zero for long |
| Cache | `prefix_cache_hits` / `prefix_cache_queries` | Sudden drops |
| Tokens | `prompt_tokens`, `generation_tokens` | Changes in the mixture |
| Outcome | Finish reasons, HTTP errors, rejections | `length`, 5xx |
| Hardware | Temperature, clocks, memory errors, NVLink errors | One GPU unlike the others |

**Useful alerts:** TTFT P95 above the SLO for 5 minutes, queue longer than one replica can process within the SLO, error rate above 1%, hit rate below half of the usual value, a replica without completed requests although it has running ones.

**Useless alerts:** GPU utilization above 90% (this is the goal), KV usage above 90% *without* preemption (the cache does its job).

**Watch the traffic too.** Most incidents called "the model has become slow" are changes in the traffic: a new client with prompts of 30,000 tokens, a template that breaks caching, an agent in an endless loop.

---

## 33. Regression Tests

Performance decays unnoticed: 3% by an update here, 5% by a new option there. A small automatic test prevents this.

- **Two or three fixed scenarios** that represent your service, such as light load, 80% of capacity, and offline throughput.
- **Fixed hardware.** Results from different machines are not comparable.
- **Thresholds from the measured spread.** If ten runs of the same version vary by ±2%, alert at 5%.
- **Quality in the same pipeline:** a small evaluation that takes a few minutes.
- **Startup time,** which grows unnoticed as well.
- **Before each upgrade** of the engine, compare old and new with the scenarios, then with a share of live traffic (File 19).

Keep the results as a time series. The question "since when?" is then answered in a minute.

---

## 34. Tuning Myths

**"GPU utilization is at 100%, so we need more GPUs."** The value only says that something is running (File 10 §27).

**"More concurrency is always better."** Up to the point where TPOT leaves the SLO (§10).

**"Batch size 1 shows the true speed of the engine."** It shows the speed of the hardware's memory. Engines differ under load.

**"Our P99 is bad, so we must reduce the batch."** Look first at who the slowest 1% are. Often they are requests with very long prompts, for which the value is normal. Evaluate latency *by length class*.

**"FP8 will make it twice as fast."** Prefill: up to a factor of two. Decoding: the share of weight reading is halved. KV reading and communication remain.

**"The benchmark shows 3,700 tokens per second, but our service only delivers 900."** Both can be true for the same configuration. The benchmark keeps the server full. Your users do not (§30).

**"A P99 of 60 ms ITL is caused by slow decoding."** Usually it is caused by prefill of other requests in the same step. Compare with the token budget: `12 + 2,048 · 0.025 = 63 ms`. If the P99 matches this value, the budget is the lever.

**"We need the newest engine version."** You need a *tested* version. Upgrade regularly, for example every six to eight weeks, and not on the day of a release.

**"The average prompt has 2,000 tokens, so we plan for 2,000."** Half of the prompt tokens may come from the longest 10% of requests. With the log-normal distribution of §5, the top 10% contribute 39%.

### 34.1 A reference card

| To find | Do this |
|---|---|
| The lower bound of TPOT | One request, long output |
| Prefill speed | One long random prompt, one output token |
| Maximum throughput | Closed loop with growing concurrency until it stops rising |
| Goodput capacity | Open loop, rate in steps of 10%, 15 minutes each, SLO evaluated |
| Sensitivity to bursts | The same at 80% of capacity, with CV 1, 2, 3 |
| Effect of caching | The same traffic with and without `--no-enable-prefix-caching` or `--disable-radix-cache` |
| Cost of an option | Pairs of runs with equal seeds at 80% of capacity |
| Behaviour under overload | Rate at 150% of capacity for 10 minutes, then normal load: how long until recovery? |
| Cold start | Time from starting the container to the first good answer, with an empty and a full compile cache |
| Stability | 24 hours at 70% with real traffic; compare the first and last hour, and memory use |

The last three are omitted most often and cause most surprises. A server that needs 20 minutes to recover from a two-minute burst has a queue that is too long. A server whose memory grows by 1 GB per hour will fail on a weekend.

---

## 35. Exercises With the Simulator

The simulator is meant to be changed. Some suggestions, with results you can expect:

1. **B200 instead of H100.** Assume FP4 weights as well: set `per_prefill` to a third, `per_kv` and `fixed` to 45%, `kv_cap` to 3 million, and `max_seqs` to 1,024. Goodput rises from 9.4 to about 30 requests per second.
2. **Priority for short prompts.** Sort the waiting list by prompt length. At 11 requests per second, TTFT P95 falls from 1.1 to 0.7 s. Goodput does not change, because TPOT is what limits it. Find a workload in which long prompts starve.
3. **Rejecting.** Reproduce the table of §10.1. First reject without a batch limit, and see that it does not help.
4. **Two replicas** with random, round-robin, and least-loaded routing. The difference is largest with bursty traffic.
5. **Disaggregation.** One process for prefill, one for decoding. Compare with two mixed replicas at equal hardware (File 15 does this).
6. **Your own trace.** Replace the generated arrays with recorded ones. Calibrate the four parameters with three measurements, and compare the prediction with reality. If they agree within 10 to 15%, you have a planning tool.

---

## 36. Frequently Asked Questions

**How large is the error of the simple model in §4?** Expect deviations of 10 to 20% in the working range if the parameters were measured on the same system. Near the cliff, real systems break a little earlier, because of preemptions, CPU time, and imbalance between GPUs. For *comparisons* of configurations, the errors largely cancel out.

**Should I tune for the average hour or the peak hour?** For the peak, since this is when the SLO is in danger and hardware is decided. In quiet hours, nearly every configuration is good enough. An exception is batch work at night, which may run with entirely different options on the same machines.

**Which is more important, TTFT or TPOT?** For chat, both matter until they are good enough, then neither. For agents and reasoning, end-to-end latency, which TPOT dominates.

**What utilization should I aim for?** 60 to 80% of the measured goodput capacity during the peak. Small deployments need more reserve than large ones (§8).

**Why is the first request after a pause slow?** CPU frequency scaling, a cold prefix cache, sometimes an idle GPU clock. Send a small request every few seconds if this matters.

**How do I benchmark a multi-tenant service with LoRA?** Use the real distribution of adapters. A test with one adapter hides the switching costs (File 18).

**Do results from a small model transfer to a large one?** Methods, yes. Bottlenecks, no: small models are limited by the CPU and launches, large ones by bandwidth and communication.

**How do I test conversations with several turns?** Each virtual user must wait for the answer, add it to the history, pause for a realistic time, and send the next turn. vLLM's repository contains such a client (`benchmarks/multi_turn`), and SGLang's benchmark offers it for shared-prefix and agentic data (`--gsp-num-turns`). The *pauses* are essential. Without them, the cache never has to retain anything, and hit rates look far too good.

**Should latency be measured at the client or the server?** Both. The client sees what users see, including the network and the gateway. The server's histograms cover all requests, not only those of the test. A growing gap between the two points to the gateway or to CPU limits in the front.

**How should I treat very long requests in the statistics?** Report latency by classes of prompt length, for example below 2,000, up to 10,000, and above. A single SLO for all is unfair in both directions. Some services use a target that grows with the length, such as `1 s + 0.05 ms per uncached token`.

**What do I do if two metrics move in opposite directions?** Ask which of them the SLO contains and which one is binding. An improvement of a metric that already meets its target has no value. A deterioration that stays within the target has no cost.

**Is a synthetic test enough for a purchase decision?** It is a first filter. Before you buy, rent the system for a week, and replay your traffic on it.

**Who should run the benchmarks?** The people who operate the service, with the application developers at the table. Developers know which requests are typical and which latency is acceptable, and operators know what the hardware does. A benchmark made by only one of the two groups usually answers a question that the other never asked. An hour together at the beginning saves a week later.

**How do I compare against a commercial API?** Measure TTFT, TPOT, and price at your lengths, several times a day for a week, because the load of providers varies. Include cached input prices, since they matter most for agents.

---

## 37. Key Takeaways

1. **Goodput is the goal.** Throughput and latency alone mislead.
2. **Every server has a cliff.** Know where it is, and keep away from it.
3. **Three measurements and one formula predict capacity** to within a few percent.
4. **Load shapes everything.** Bursts, long tails, and hit rates change results by factors, options by percentages.
5. **Test in an open loop, long enough, with your own lengths,** and repeat.
6. **Tune in the order of the levers:** configuration, cache, routing, model, limits, and only then kernels.
7. **Double the benchmark's number of GPUs** for reality, and show why.
8. **Utilization over the day determines the cost.**

---

## 38. Source Pointers

- **vLLM:** `docs/benchmarking/` (CLI, sweeps, dashboard), `docs/configuration/optimization.md`, `benchmarks/auto_tune/`, `vllm/benchmarks/`.
- **SGLang:** `sglang/benchmark/`, documentation on server traffic, benchmarking and profiling, hyperparameter tuning, and the simulator.
- **Other tools:** GuideLLM (`vllm-project/guidellm`), AIPerf (`ai-dynamo/aiperf`).
- **Public results:** MLPerf Inference (mlcommons.org), InferenceX (inferencex.semianalysis.com).
- **Papers:** Orca (OSDI 2022), Sarathi-Serve (arXiv 2403.02310) and DistServe (arXiv 2401.09670) for goodput and interference.
- **In this database:** File 01 for bounds, File 04 for scheduling, File 09 for logs and recipes, File 10 for kernels, File 15 for disaggregation, File 19 for operations, File 20 for the market.
