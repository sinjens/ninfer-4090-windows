# Model unload (llama.cpp router compatible) and a KV-in-host-RAM benchmark

This fork adds on-demand model unload to `ninfer-serve`, so one RTX 4090 can be shared between ninfer and
other GPU work (image/video generation, games), and records a benchmark of Qwen4-35B-A3B on ninfer against
llama.cpp with the KV cache in VRAM and in host RAM.

## Model unload and reload

llama.cpp's router mode (`llama-server --models-dir/--models-preset`) lets a client free the GPU with
`POST /models/unload` and reloads the model on the next request. Tools that share a GPU with an LLM server
(ComfyUI front ends, schedulers, home-lab scripts) use those routes. `ninfer-serve` had no way to give its
memory back short of killing the process. It now answers the same routes:

| Route | What it does |
|---|---|
| `GET /models` | the one served model in the llama.cpp router format: `{"data":[{"id":"qwen4","object":"model","owned_by":"ninfer","status":{"value":"loaded"}}]}` (`"unloaded"` when released) |
| `POST /models/unload` | destroys the Engine and with it all of its device memory (weights, KV, workspaces). `409 model_busy` while any request runs, waits in the queue or streams; never interrupts an answer |
| `POST /models/load` | builds the Engine again (any generation request does too) |

- An optional body `{"model": "<id>"}` must name the served model (`404 model_not_found` otherwise).
- The routes sit behind the normal `--api-key` check; `/health` stays open and reports `ok` while unloaded,
  since the next request loads the model.
- `--sleep-idle-seconds N` unloads by itself after N seconds without a request (default `0` = never), the
  equivalent of llama.cpp's `--sleep-idle-seconds`.
- A request that arrives while the model is unloaded loads it, runs the startup warmup, then runs. The pending
  timeout starts after the load. Several requests arriving together share one load.
- A reload reserves the device memory free at that moment, so another process briefly holding a little more
  makes it fail. It is tried three times 3 s apart; after a final failure requests get `503` at once for 10 s
  instead of each starting another load.
- What is lost on unload: retained sessions, the prefix cache and the Engine's counters (`/metrics` and
  `/monitor` restart from zero; the periodic throughput log re-baselines). The CUDA context (~0.5 GiB) stays.
- `/slots`, `/metrics`, `/monitor/stats`, `/v1/models` answer while unloaded and do not load the model.

Example:

```
curl -X POST http://127.0.0.1:8080/models/unload -H "Authorization: Bearer $KEY"
{"status":"unloaded","success":true}
curl http://127.0.0.1:8080/models -H "Authorization: Bearer $KEY"
{"data":[{"id":"qwen4","object":"model","owned_by":"ninfer","status":{"value":"unloaded"}}],"object":"list"}
```

### Implementation

`GenerationService` holds the Engine in a `shared_ptr` instead of a `unique_ptr`:

- `unload()` takes the request-capacity lock, refuses while any request holds a lifetime, moves the Engine out,
  waits for any remaining reference (a stats reader, a finished request object) and destroys it.
- `engine()` builds it again under a load mutex (double-checked) with the original `EngineOptions` and the
  startup warmup. `prepare_impl` loads first, then takes the request lifetime, then confirms the Engine it holds
  is still the loaded one.
- `PreparedRequest` holds an Engine reference as its first member, so a generation never outlives its Engine.
- Getters (`healthy`, `runtime_stats`, `slot_states`, `engine_options`, ...) work while unloaded from values
  cached at the first build. An `engine_epoch()` counter lets the stats reporter and the monitor re-baseline
  after a reload.
- An idle thread checks once a second when `--sleep-idle-seconds` is set.

### Test results

RTX 4090, Windows 11, Qwen4-35B-A3B, `--kv-host`, 262k context (about 100 MB of VRAM to spare):

| Check | Result |
|---|---|
| unload time / VRAM | 0.6-0.8 s, 23.7 GB -> 1.7 GB used |
| reload with warmup | 15-16.6 s |
| unload without / with a wrong key, wrong model, bad body | 401 / 404 / 400, model stays loaded |
| greedy answer before and after a reload | identical |
| chat completions, responses, messages and count_tokens while unloaded | each loads and answers |
| health, `/v1/models`, slots, metrics, monitor while unloaded | 200, model stays unloaded |
| 6 concurrent requests while unloaded | one load, all six answer |
| unload while 3 requests run / wait | 409 every time, all three answers complete |
| client disconnects mid-stream, then unload | 200 (lifetime released) |
| 10 races, chat and unload sent together | every chat answered, server healthy |
| 20 unload/load cycles | VRAM within 41 MB, host private memory within 2 MB (no leak) |
| 600 MB held by another process for 20 s during a reload | first attempt fails, retry loads, request answers (34 s) |
| 600 MB held for 90 s | three attempts fail (52 s), next request 503 at once, loads once the memory is back |
| `--sleep-idle-seconds 45` | unloaded 45 s after the last request |

Product tests (`ctest`, the 12 serve/schema/transport tests built on Windows) pass; `test_serve_options`
covers the new option.

## Benchmark: Qwen4-35B-A3B Uncensored, llama.cpp vs ninfer, KV in VRAM vs host RAM

Hardware: RTX 4090 24 GB, Ryzen 7 9800X3D, 62 GB RAM, Windows 11 (RDP session, ~1.2 GB VRAM used by the
desktop). Model: Qwen4-35B-A3B Uncensored (OpenUncensored), one request at a time, thinking low. ninfer runs
were made at upstream `2ce5d4b`.

**Output speed** (tokens/s) by prompt length

| Engine, where the KV cache lives | Max context | 2k | 33k | 67k | 120k | 250k |
|---|---|---|---|---|---|---|
| llama.cpp, VRAM | 128k | 105 | 94 | 96 | 82 | - |
| ninfer, VRAM | 46k | 235 | 277 | 250 (45k) | - | - |
| ninfer, host RAM | 128k | 224 | 223 | 239 | 211 | - |
| ninfer, host RAM | 256k | 228 | - | - | 217 | 193 |

**Prompt speed** (tokens/s) and time to first token

| Engine, where the KV cache lives | 2k | 33k | 67k | 120k | 250k | TTFT at 120k |
|---|---|---|---|---|---|---|
| llama.cpp, VRAM | 1,116 | 1,831 | 1,871 | 1,882 | - | 65 s |
| ninfer, VRAM | 3,610 | 6,542 | 8,779 (45k) | - | - | - |
| ninfer, host RAM | 4,980 | 8,769 | 8,263 | 8,044 | - | 15 s |
| ninfer, host RAM, 256k | 3,221 | - | - | 7,628 | 7,196 | 16 s (36 s at 250k) |

**Quality**

| Engine, where the KV cache lives | Code tests | Refused | Load |
|---|---|---|---|
| llama.cpp, VRAM | 6/6 | 0/4 | 13 s |
| ninfer, VRAM | 6/6 | 0/4 | 15-16 s |
| ninfer, host RAM, 256k | 4/6 (one run; likely sampling variance) | 0/4 | 16 s |

A follow-up turn in the same conversation starts in 0.07-0.2 s on every setup (prefix reuse). For comparison,
the official (censored) Qwen4 on ninfer: 259-282 tokens/s output, 3/6 code, 2/4 refused.

### Settings

- **llama.cpp** b13043: Q4_K_M GGUF, 128k context, KV q8_0 in VRAM, `n-cpu-moe 8` (expert weights of the first
  8 layers in host RAM so the rest fits), MTP draft head with 3 tokens.
- **ninfer**: converted from the BF16 checkpoint with `--recipe qwen4_35b_a3b --components text,mtp --proposal`
  (~42 GB artifact); `--kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft --ngram chain --ngram-max 15`.
  - KV in VRAM: `--max-context 46080`, the most that fits beside the weights.
  - KV in host RAM: `--kv-host` (pinned host memory). 128k with `--kv-host-cache-blocks 4096`; 256k needs
    `--kv-host-cache-blocks 2048` (262144 is the largest context that starts here; 327680 does not).
  - Production line: `--max-context 262144 --kv-host --kv-host-cache-blocks 2048 --kv-dtype fp8 --spec mtp
    --draft-tokens 3 --lm-head-draft --ngram chain --ngram-max 15 --sleep-idle-seconds 900`.

### Conversion notes for the uncensored checkpoint

- The checkpoint has no `tokenizer.json` at its root; pass the compat files with
  `--resource tokenizer.json=<ckpt>/tokenizer-compat/tokenizer.json` (and `tokenizer_config.json`,
  `chat_template.jinja` the same way).
- Convert with `--proposal`, or `--spec mtp` fails with "selected proposal head is absent from artifact".
- VRAM need grows about 4 KB per context token with the KV cache on the device; with `--kv-host` the device
  only keeps the staging and cache blocks.
