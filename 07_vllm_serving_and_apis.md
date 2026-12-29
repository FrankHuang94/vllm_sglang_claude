# vLLM Serving Infrastructure — APIs, Front End, Routing, and Production Deployment

> **Scope:** This file covers everything between a client and the engine core: the process that speaks HTTP, the APIs it offers, how requests become tokens and tokens become responses, what to measure, how to route between replicas, and how to deploy and secure a server.
>
> **Checked against:** vLLM 0.36.0 source and documentation. Last revised 2026-12-29.

---

## 1. The Shape of a Server

`vllm serve <model>` starts several processes:

```
clients ──HTTP/gRPC──► API server process(es)            FastAPI + asyncio
                         templates, tokenization, media,
                         detokenization, streaming, metrics
                              │  ZeroMQ
                         engine core process(es)          scheduler, KV cache
                              │  shared memory
                         worker processes                 one per GPU
```

The API server never touches the GPU and the engine core never touches HTTP. This separation is the main architectural difference from the first generation of vLLM, in which an `AsyncLLMEngine` ran everything in one Python process, and a long tokenization could delay every user's next token. The name survives as an alias. The class behind it today is `AsyncLLM` in `vllm/v1/engine/async_llm.py`, a client that talks to engine cores over sockets.

By default there is one API server per data-parallel rank. `--api-server-count` raises the number when CPU work in the front end becomes the limit, which happens at thousands of requests per second or with heavy image traffic. An alternative front end written in **Rust** is being built in the same repository for the hottest paths, such as chat rendering, tokenization, and parsing. Some models already depend on parts of it.

### 1.1 How much front end do you need?

A rough budget, per request, on one modern CPU core:

| Work | Cost |
|---|---|
| Parse, validate, render a template | 0.3–1 ms |
| Tokenize 10,000 tokens | 5–10 ms |
| Preprocess one 1-megapixel image | 10–40 ms |
| Detokenize and send one streamed event | 20–50 µs |

At 50 requests per second with 10,000-token prompts and 300 streamed tokens each, tokenization uses about 0.4 of a core and streaming `50 · 300 · 35 µs ≈ 0.5` of a core. One process can manage this. At 500 requests per second, it needs about ten. Add one image per request, and preprocessing alone needs five to twenty cores at 500 requests per second. Streaming cost can be cut directly with `--stream-interval`, which sends several tokens per event.

A saturated front end is easy to overlook, because the GPUs look healthy and simply underused. Compare the CPU use of the API server processes with 100% of a core each.

---

## 2. APIs

### 2.1 Overview

| API | Endpoints | Notes |
|---|---|---|
| OpenAI Chat, Completions | `/v1/chat/completions`, `/v1/completions` | The usual interface |
| OpenAI Responses | `/v1/responses` | Stateful conversations, built-in tools, reasoning items |
| Anthropic Messages | `/v1/messages`, `/v1/messages/count_tokens` | Lets agents written for Claude use a vLLM server |
| Embeddings, scoring | `/v1/embeddings`, `/v2/embed`, `/score`, `/rerank`, `/classify`, `/pooling` | For pooling models (File 14) |
| Speech | `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/realtime` | For speech models |
| Tokens in, tokens out | `/inference/v1/generate` | Skips templates and tokenization; for routers and RL |
| gRPC | separate server | Lower overhead between services |
| Operations | `/health`, `/health_generate`, `/metrics`, `/version`, `/load`, `/v1/models` | §9, §10 |

Which model-specific endpoints exist depends on the model's task.

### 2.2 Compatible does not mean identical

Clients written for OpenAI work by changing the base URL. Differences to keep in mind:

- Extra parameters go in the request body directly, or in `extra_body` with the OpenAI client: `top_k`, `min_p`, `repetition_penalty`, `cache_salt`, `priority`, `structured_outputs`, and others.
- Default sampling values come from the model's `generation_config.json`, unless the server is started with `--generation-config vllm`. The same request can therefore behave differently on two models.
- The Anthropic endpoint rejects `max_tokens = 0`, which Anthropic's service uses for warming the prompt cache. Use `max_tokens = 1`.
- Reasoning text is returned in the field `reasoning`. It used to be called `reasoning_content`, and clients that read the old name see an empty value with no error.

### 2.3 Authentication

`--api-key` enables a shared bearer token for the `/v1` endpoints. It is a convenience and not a security system: one key, no users, no quotas, and several operational endpoints are not covered. Put a gateway in front of any server that is reachable from outside (§12).

---

## 3. The Life of a Request

1. **HTTP.** FastAPI parses and validates the JSON. If the queue limits are exceeded, the server answers 503 here (File 04 §16).
2. **Render.** The chat template turns messages, tools, and options into one string or directly into tokens.
3. **Media.** Images, audio, and video are downloaded, decoded, and preprocessed in a thread pool. Results are cached by content hash.
4. **Tokenize.** Fast tokenizers release the interpreter lock, so several requests can be processed in parallel.
5. **Submit.** The `AsyncLLM` client picks a data-parallel rank and sends the request over ZeroMQ. For `n > 1` it sends `n` requests.
6. **Generate.** The engine core schedules it, and after each step it sends back batches of new token IDs.
7. **Process output.** The **output processor** detokenizes incrementally, checks stop strings, assembles log-probabilities, updates metrics, and puts the text in the request's own queue.
8. **Stream.** An async generator reads the queue, runs the reasoning and tool parsers, and emits server-sent events.

Two details of step 7 matter at scale. The engine core sends one message per step with the outputs of *all* requests, not one per request. And the output processor works through large batches in slices, giving the event loop a chance to run in between. Otherwise a step with 1,000 requests would block new connections for many milliseconds.

If a client is slow, its queue does not grow without limit: tokens that have not been sent yet are merged into one larger chunk.

---

## 4. Chat Templates

A model is trained on conversations in one exact format. The template, a Jinja program in the tokenizer configuration, reproduces it. A wrong template does not raise an error. The model simply gets worse.

- Use the template that ships with the model. Override it with `--chat-template` only for a reason.
- Reasoning models take switches through `chat_template_kwargs`, for example `{"enable_thinking": false}`. The names differ between models.
- Templates decide whether earlier *reasoning* is kept in later turns. If it is removed, the prompt of turn `k+1` does not continue the tokens generated in turn `k`, and the prefix cache can match only up to that point.
- Some templates insert the current date. This is harmless once a day. A template or client that inserts the time of day into the system prompt destroys all prefix caching.

### 4.1 Writing prompts that cache well

With agents, 90% or more of each prompt repeats the previous one, and prefix caching decides the cost (File 03 §21). The rule is simple: **stable parts first, changing parts last, and never edit the past.**

1. System instructions, identical for all users, at the very beginning.
2. Tool definitions, always serialized in the same order.
3. Long documents that several requests share.
4. The conversation, append-only.
5. Anything volatile, such as the time, the current file, or a status line, in the *last* message.

Common violations: summarizing old turns on every request, which rewrites the middle of the prompt; removing old tool results one at a time, which has the same effect; and generating JSON from a dictionary whose key order varies. If the history must be shortened, do it rarely and in one large step, so that you pay for one cache miss and not for one per turn.

You can verify the result in the response itself. With `--enable-prompt-tokens-details`, the usage block reports how many prompt tokens came from the cache.

Some recent models, including DeepSeek-V4 and gpt-oss, do not come with a Jinja template and use a custom encoder. vLLM includes renderers for them and selects one automatically.

---

## 5. Tool Calling and Reasoning

Models emit tool calls as text in a format of their own. A **parser** converts it to the structured form that APIs promise.

```
vllm serve Qwen/Qwen4-35B-A3B \
    --enable-auto-tool-choice --tool-call-parser <name> --reasoning-parser qwen4
```

- `tool_choice: "auto"` lets the model decide. The parser extracts calls from free text, and malformed calls are possible.
- `"required"` or a named function *constrains* generation with a grammar, so the JSON is valid by construction.
- **Reasoning parsers** separate the thinking part from the answer. This is needed for correct output fields and also for structured output: the grammar must begin only after the reasoning ends.
- A **thinking budget** can limit reasoning length. The sampler forces the end-of-thinking token when it is reached.

Streaming parsers are state machines over partial text, and a common source of subtle bugs. If tool calls are broken only when streaming, compare with a non-streaming request first. Test every new model version with real tool schemas, because formats change between releases of the same family.

---

## 6. Structured Outputs

```json
{"structured_outputs": {"json": { "type": "object", "properties": { … } }}}
```

or the OpenAI form, `response_format` with a JSON schema. Alternatives are `regex`, `choice`, `grammar` (EBNF), and `structural_tag`, which constrains only marked parts of a response.

The backend is chosen when the server starts (`--structured-outputs-config`). The default, `auto`, uses XGrammar and turns to llguidance for features that XGrammar does not support. Choosing it per request is no longer possible. Invalid or unsupported schemas are rejected with status 400 before generation begins.

A grammar guarantees *form*, not sense. Describe the desired fields in the prompt too, since a model that is forced into a format it does not expect gives worse content. And set `max_tokens` high enough: truncated JSON is invalid even with a grammar. File 08 explains how the grammars work.

---

## 7. Sampling Parameters

| Parameter | Notes |
|---|---|
| `temperature`, `top_p`, `top_k`, `min_p` | Defaults come from the model's generation config |
| `max_tokens`, `min_tokens` | `min_tokens` suppresses end-of-sequence until reached |
| `stop`, `stop_token_ids`, `ignore_eos` | Strings are checked in the front end, IDs in the engine |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty` | The last is multiplicative and not part of OpenAI's API |
| `n` | Becomes `n` requests that share the prompt through the prefix cache |
| `seed` | Reproducible draws; numerical noise can still change results between batches |
| `logprobs`, `prompt_logprobs` | By default taken from the *raw* logits, before temperature and penalties (`--logprobs-mode`) |
| `priority` | Only with `--scheduling-policy priority`; lower runs first |
| `cache_salt` | Separates prefix caches between tenants |

Removed since older versions: `best_of`; beam search as a sampling parameter, which is now a separate function; and custom logits processors per request. Custom processors are now registered when the server starts and work on whole batches.

**About reproducibility.** Users often expect the same `seed` and `temperature: 0` to give the same text every time. vLLM keeps the random draws reproducible, but the logits themselves depend slightly on which requests share a batch, because kernels add numbers in a different order for different shapes. When two tokens are almost equally likely, that is enough to change the winner, and everything after it. For debugging, run one request at a time. For applications that need exact repetition, use the batch-invariant mode described in vLLM's documentation, and expect it to be slower.

---

## 8. Offline Inference

The `LLM` class runs the same engine without a server:

```python
from vllm import LLM, SamplingParams
llm = LLM("Qwen/Qwen3-8B")
outputs = llm.generate(prompts, SamplingParams(max_tokens=256))
```

Pass *all* prompts in one call. The engine batches them continuously. A loop with one prompt per call runs at batch size 1 and can be fifty times slower. Defaults are tuned for throughput, with a larger token budget than the server uses.

`vllm run-batch` processes a file in OpenAI's batch format. For datasets too large for one machine, Ray Data and similar tools run many engines and handle retries and checkpoints.

---

## 9. Metrics

`/metrics` exposes Prometheus metrics. The most useful are:

| Group | Metrics |
|---|---|
| Latency | `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, `vllm:e2e_request_latency_seconds` |
| Phases | `vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds` |
| Load | `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:num_requests_waiting_by_reason` |
| Memory | `vllm:kv_cache_usage_perc`, `vllm:num_preemptions` |
| Cache | `vllm:prefix_cache_queries`, `vllm:prefix_cache_hits`, `vllm:external_prefix_cache_*`, `vllm:mm_cache_*` |
| Volume | `vllm:prompt_tokens`, `vllm:generation_tokens`, `vllm:prompt_tokens_by_source` |
| Speculation | `vllm:spec_decode_num_accepted_tokens` and related counters |
| Overload | `vllm:admission_rejections` |

Counters appear with the suffix `_total` in Prometheus. Dashboards made for older versions need changes: `vllm:gpu_cache_usage_perc` is now `vllm:kv_cache_usage_perc`, `vllm:time_per_output_token_seconds` was superseded by `vllm:inter_token_latency_seconds`, and the metrics for swapped requests are gone.

**A minimal dashboard** has five panels: P50 and P99 of TTFT, P50 and P99 of inter-token latency, running and waiting requests, KV usage with preemptions, and token throughput split into prompt and generation. Example Grafana dashboards are in the repository.

For individual requests, `--otlp-traces-endpoint` exports OpenTelemetry spans.

---

## 10. Health, Startup, and Shutdown

| Endpoint | Answers | Use as |
|---|---|---|
| `/health` | Are the processes alive? | Liveness probe |
| `/health_generate` | Can every rank run the model *right now*? | Readiness probe |

The difference matters. A server that is asleep, or whose collective communication hangs, still passes `/health`. `/health_generate` returns 503 with a reason (`engine_dead`, `sleeping`, `probe_timeout`, `probe_failed`). With a liveness probe that is too strict, Kubernetes restarts a server that was merely busy, and loses all requests in flight.

**Startup** of a large model takes minutes: loading, compiling, capturing graphs. Use a *startup probe* with a generous limit so that the liveness probe does not interfere.

**Shutdown.** On SIGTERM the server stops accepting requests and can drain those in flight, up to `--shutdown-timeout` seconds. Allow at least your longest normal response time, and set Kubernetes' `terminationGracePeriodSeconds` higher than that. Take the pod out of the load balancer first. File 19 has a full recipe.

---

## 11. Routing Between Replicas

### 11.1 Why round-robin is not enough

LLM requests differ in cost by a factor of a thousand, and replicas differ in what they have cached. A round-robin balancer ignores both. With multi-turn traffic on eight replicas, it reduces prefix reuse to roughly half of what is possible (File 05 §8.1).

### 11.2 Policies

| Policy | Idea | Weakness |
|---|---|---|
| Least load | Fewest running and waiting requests or tokens | Ignores the cache |
| Session affinity | Hash of a session or user ID | Uneven load; does not share system prompts between users |
| Prefix hashing | Hash of the first part of the prompt | One popular prefix can overload a replica |
| Approximate prefix tree | The router remembers what it sent where | Does not see evictions |
| Precise prefix-aware | Replicas publish KV events; the router knows the real cache contents | More moving parts |

Good routers combine two terms: expected prefill work after cache hits, and current load. The replica with the best cache should lose if its queue is long enough.

### 11.3 A scoring example

A new request has 20,000 prompt tokens. Replicas prefill 25,000 tokens per second beside their decodes.

| Replica | Tokens cached | Tokens waiting in its queue | Estimated time to first token |
|---|---|---|---|
| A | 19,000 | 60,000 | (1,000 + 60,000) / 25,000 = 2.4 s |
| B | 8,000 | 5,000 | (12,000 + 5,000) / 25,000 = 0.7 s |
| C | 0 | 0 | 20,000 / 25,000 = 0.8 s |

A pure prefix policy sends the request to A, the worst choice for this user. A pure load policy picks C and computes everything again. The estimate picks B. But the cheapest choice for the *system* is A, since it computes only 1,000 tokens, against 12,000 on B. If all replicas are busy, avoiding work is worth more than avoiding a wait. A practical score therefore adds a penalty for computed tokens, and its weight grows with overall load. This is why routers expose weights, and why these should be tuned with recorded traffic.

### 11.4 Software

- **vLLM Production Stack**: Helm charts, a router with session and prefix policies, LMCache integration, dashboards. The simplest way to start on Kubernetes.
- **llm-d**: a CNCF sandbox project built on the Kubernetes Gateway API; precise prefix routing, disaggregation, wide EP. Version 1.0 appeared in 2026.
- **NVIDIA Dynamo**: routing with a global radix tree, a planner that resizes prefill and decode pools, support for vLLM, SGLang, and TensorRT-LLM.
- **AIBrix, KServe, Ray Serve LLM**: other platforms with vLLM support.

For one to three replicas with sticky sessions, an ordinary proxy is enough.

---

## 12. The Gateway and Security

A vLLM server assumes that whoever can reach it is trusted. Put these functions in a gateway: user authentication, per-tenant rate limits (in tokens, not only in requests), quotas and billing, request logging and redaction, a maximum for `max_tokens`, and time limits.

Points to check on the vLLM side:

- **Internal traffic is not encrypted or authenticated.** Collectives, KV transfer, and ZeroMQ between nodes must run on an isolated network.
- **Media URLs** let users make your server fetch things. Set `--allowed-media-domains`, turn off redirects (`VLLM_MEDIA_URL_ALLOW_REDIRECTS=0`), and keep the default size limits. Without this, a prompt can probe internal services or fill memory.
- **`--trust-remote-code`** executes Python from the model repository. Pin revisions, and prefer natively supported models.
- **Development endpoints** (`VLLM_SERVER_DEV_MODE=1`), dynamic LoRA loading, and profiling must not be reachable by users.
- **Shared caches** leak information through timing. Use `cache_salt` per tenant if prompts are confidential.
- **Upgrade regularly.** Releases appear about every two weeks and include security fixes. Media decoding and deserialization have been the most frequent sources of vulnerabilities.

---

## 13. Multi-LoRA Serving

One server can host many adapters of one base model:

```
vllm serve <base> --enable-lora --max-loras 8 --max-lora-rank 32 \
    --lora-modules sql=/adapters/sql support=/adapters/support
```

A request selects an adapter through the `model` field. Adapters outside the GPU slots wait in host memory. Loading at run time is possible through an API or a resolver plugin that fetches adapters by name from storage. Exposing the API to users is a security risk. File 18 is about the details and the economics.

---

## 14. Deployment Recipes

### 14.1 Docker

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
    -v /models:/models -v /cache/vllm:/root/.cache/vllm \
    vllm/vllm-openai:v0.36.0 /models/my-model --max-num-queued-tokens 80000
```

`--ipc=host`, or a large `--shm-size`, is needed for the shared-memory channels. The second volume preserves compiled code. Pin the version tag. `latest` changes every two weeks.

### 14.2 Kubernetes

- One pod per replica. For models that span nodes, use a LeaderWorkerSet.
- Request *whole* CPU cores: at least two plus one per GPU, more for multimodal traffic.
- Mount an `emptyDir` with `medium: Memory` at `/dev/shm`.
- Spread replicas over nodes and zones, so that one failure does not remove all of them.
- Keep weights on node-local disks or a fast shared cache. Downloading from the internet at every start is slow and will fail one day.
- Startup, readiness, and liveness probes as in §10.
- Scale on queue length or on tokens waiting, not on GPU utilization, which is close to 100% as soon as there is any traffic (File 19).

### 14.3 The important flags

| Flag | Start with |
|---|---|
| `--max-model-len` | What your application needs, not the model's maximum |
| `--max-num-batched-tokens` | Default for throughput; 1,024–2,048 for low latency |
| `--max-num-queued-tokens` | Target TTFT × measured prefill throughput |
| `--kv-cache-dtype fp8` | If memory is the limit, after a quality test |
| `--tensor-parallel-size` | The smallest that fits and is fast enough |
| `--served-model-name` | A stable name that clients keep when you change the model path |
| `--generation-config vllm` | If you want neutral sampling defaults |

### 14.4 Configuration as a file

`vllm serve --config serve.yaml` reads the same options from YAML. Keep that file in version control together with the image tag and the model revision, because these three together define a deployment. Flags on the command line override the file. When you upgrade, read the release notes for removed options, start the new version with production settings in a test environment, and compare latency at a fixed load before sending real traffic. Two weeks between releases does not mean that you must upgrade every two weeks. Many teams follow every third or fourth release and take security fixes in between.

---

## 15. A Streaming Response, Step by Step

A client sends a chat request with a 1,200-token history. 1,088 tokens are in the cache.

| Time | Event |
|---|---|
| 0 ms | The request arrives; admission check passes |
| 1 ms | The template is rendered; 1,200 tokens |
| 3 ms | The request reaches the engine core; hashes computed |
| 9 ms | The next scheduling round admits it: 1,088 cached, 112 to compute |
| 9–31 ms | It waits for the step in flight, then runs together with 150 decodes |
| 33 ms | The first token arrives in the front end and is decoded; first event sent |
| 51, 69, … ms | One event per step, about 18 ms apart |
| +4.2 s | The model emits end-of-sequence; the final event has `finish_reason: "stop"`, then `[DONE]` |

Compute took less than half of the 33 ms. The rest is waiting for the running step and passing messages. This is typical: once caching works, small fixed delays dominate time to first token, and only a shorter step or a second replica can reduce them.

Some tokens produce no event. A token that ends in the middle of a UTF-8 character is held back, as is text that could be the beginning of a stop string or a tool call. Clients must not assume one token per event.

---

## 16. Troubleshooting

| Symptom | Check |
|---|---|
| Output is nonsense from the first token | Wrong chat template; base model used as a chat model |
| Good at first, repetitive later | Sampling defaults; missing end-of-sequence token in `generation_config.json` |
| Stream arrives in one piece | A proxy buffers responses (`proxy_buffering off` in nginx) |
| Generation continues after the client left | The proxy does not forward disconnects |
| High TTFT, low GPU load | CPU limit; one API server saturated; slow media downloads |
| `reasoning` is empty | Missing `--reasoning-parser`, or the client reads the old field name |
| Tool calls arrive as plain text | Missing `--enable-auto-tool-choice` or the wrong parser |
| 503 under load | Queue limits do their job; scale out or raise them deliberately |
| 400 for a schema | Unsupported JSON-schema feature; simplify it |

**Clients see errors during deployments.** The old replica stopped accepting before the balancer noticed. Keep serving for some seconds after it reports "not ready" (File 19).


---

## 17. Key Takeaways

1. **Three kinds of process, three kinds of work.** Front end for text and media, engine core for decisions, workers for tensors.
2. **The front end is part of performance.** Templates, tokenization, media, and parsers decide TTFT once caching works.
3. **Compatibility is broad, but defaults come from the model.** Read its generation config.
4. **Use the right probe.** `/health` for liveness, `/health_generate` for readiness.
5. **Routing is the biggest lever with several replicas.** Combine cache and load.
6. **vLLM is an engine, not a gateway.** Authentication, quotas, and isolation belong in front of it.

---

## 18. Source Pointers

- `vllm/entrypoints/`: `cli/` (commands), `openai/`, `anthropic/`, `llm.py` (offline API); `rust/` for the Rust front end.
- `vllm/v1/engine/`: `async_llm.py`, `core_client.py`, `core.py`, `output_processor.py`, `detokenizer.py`, `admission_control.py`.
- `vllm/tool_parsers/`, `vllm/reasoning/`, `vllm/v1/structured_output/`, `vllm/v1/metrics/`.
- Documentation: `docs/serving/online_serving/`, `docs/features/tool_calling.md`, `docs/features/structured_outputs.md`, `docs/usage/security.md`, `docs/deployment/`.
- In this database: File 04 for scheduling and admission, File 08 for grammars, File 14 for multimodal, File 18 for LoRA, File 19 for operations.
