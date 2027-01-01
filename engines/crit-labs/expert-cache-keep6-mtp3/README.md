<!-- Rendered by tools/card.py from card.yaml: edit card.yaml, then run python -B tools/card.py on this folder. -->

# expert-cache-keep6-mtp3

### rtx5090 · qwen3.8-flash-next@FP4-Local

> [!NOTE]
> **Contributed by** [crit-labs](https://github.com/crit-labs)

| Quality mode | Decode (sampled) | Prefill | TTFT | Perplexity | Mean KL divergence | Context |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| speed (rows: decode repeatable, prompt repeatable) | **120.6 tok/s** | **2,207 tok/s** | **1.24 s** | **+5.2% vs reference** | **0.19** | **200,000 tok** |

- **Measured with:** crit Eval (crit-eval-v0.10.6, decode sampled at the model's defaults) · [crit-eval.json](evidence/crit-eval.json)
- **Track:** closed: either quality mode at its protocol budget, one configuration for every workload, and the checkpoint's own draft layers as its only drafter
- **Quality mode:** speed: drift from the checkpoint the user selected traded for speed, judged by a wider budget of its own that only keeps out a broken engine, whatever format the checkpoint is stored in; the worst path uses 61.1% of its quality budget; rows: decode repeatable, prompt repeatable ([exactness](https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness))
- **Hardware:** Ubuntu 24.04.4 LTS (WSL); AMD Ryzen 5 9600 6-Core Processor (6/12 cores); 79 GiB RAM; NVIDIA GeForce RTX 5090 32 GiB, PCIe 4.0 x16 (GPU supports 5.0)
- **Further figures:** long-context decode 90.8 tok/s · held-out decode 91.9 tok/s
- **Throughput:** 76.5 tok/s at concurrency 1 · 73.5 tok/s at concurrency 2 · 66.2 tok/s at concurrency 4 (aggregate of the concurrent requests; crit Eval)
- **Requires:** WSL2 · sm_120a · 32 GB GPU memory · CUDA 13.1 · crit Core plugin package, crit 0.37.0, torch 2.14.1+cu130, Triton 3.8.0; the 70 GB expert store in host memory
- **Checkpoint** (`qwen3.8-flash-next@FP4-Local`): [`nvidia/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local/tree/b9ce18a6887e18c089fdea8509a33e63429a3300) at `b9ce18a6`
- **Source:** [crit-labs/crit-engines/expert-cache-keep6-mtp3 @ `d7e2b13f`](https://github.com/crit-labs/crit-engines/tree/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/expert-cache-keep6-mtp3)
- **Built:** 1.241 h · 1 candidates · 5.1M agent tokens · $3.30 API-equivalent · by Claude Code
- **License:** Apache-2.0

- A crit plugin package for Qwen3.8-Flash-Next, a mixture-of-experts model with 512 routed experts, hybrid gated-delta and sparse attention layers, gated residual streams and n-gram embeddings; every plugin is an unchanged copy of crit's library (model plugin `qwen4-exp-model` over the models core `model-template`)
- Runs NVIDIA's FP4-Local checkpoint (117 GB: NVFP4 experts, MXFP8 attention and gated-delta projections, an NVFP4 n-gram table) on one 32 GB GPU, judged in crit Eval's `speed` quality mode with exactness relaxed
- The routed experts (70 GB) live in host memory behind an elastic device cache; misses cross the PCIe link
- Keeps 6 of the router's 10 routes a token, which cuts the misses: the approximation exactness relaxed allows, judged inside the drift budget
- Drafts up to 3 tokens a round with the checkpoint's own MTP layer inside Core's captured rounds, with rejection sampling on the device; the engine weighs drafting against plain rounds by the rounds it serves
- Reads prompts in 2,048-token chunks, so each sweep of a layer's missing experts serves more tokens
- 200,000 tokens of context; closed track
- Newer than `expert-cache-keep7-mtp3` for this model and GPU: prefill 2,207 against 1,336 tok/s and a 200,000-token prompt's first token after 64 s against 113 s, at the same decode speed (side by side on one crit: 114 against 110 tok/s), for 61% against 36% of the drift budget and less throughput with four clients

---

## Design

| Slot | Plugin and settings |
| --- | --- |
| Model | `qwen4-exp-model` over `model-template`: the hybrid layout's 48 layers, the MTP layer as the device draft head (`mtp: true`), 2,048-token prompt chunks (`prefill_chunk: 2048`), draft widths 0 and 3 weighed by the times of served rounds (`width_policy: auto`) |
| Experts | `expert-offload`: the routed experts in host memory behind an elastic device cache of about 9,400 of the 25,088 experts, misses copied over the link (`misses: auto` picks the link, about 105 us a missed expert), 6 of the router's 10 routes a token kept (`keep_routes: 6`), a miss takes the slot of the expert least likely to be routed again (`victims: expected`); `expert-tensors`; `topk-router`: softmax scores before selection, renormalized |
| Projections | `quantized-projections`: the stored NVFP4 and MXFP8 matrices, the trunk's 16-bit matrices in FP8, the head in NVFP4 |
| Embeddings and placement | `lookup-table-rows` with `device-placement`: the n-gram and embedding tables off the device |
| KV cache and attention | `attention-state`: elastic FP8 row pages (14,544 bytes a token); `partitioned-attention` |
| Recurrence | `sequential-recurrence`, elastic |
| Norms | `fused-norms` |
| Sampling and drafting | `token-constraints` in Core's native sampler; `greedy-head-drafter` |

---

## Measured

![Decode by context](charts/decode-by-context.svg)

| Measurement | Value |
| :--- | ---: |
| Decode, sampled (temperature 1.0, top-p 0.95, top-k 20) | 120.6 tok/s |
| Tokens per decode round, sampled | 3.1 |
| Prefill | 2,207 tok/s, 47% of its ceiling |
| Time to first token | 1.2 s |
| Whole requests, end to end | 68.4 tok/s |
| Held-out prompts, decode | 91.9 tok/s |
| Long context, decode | 90.8 tok/s |
| Long context, first token | 22.7 s |
| Follow-up turn, first token | 475 ms |
| Perplexity vs reference, worst path | +5.2% (long-32768/served) |
| KL divergence, worst path | mean 0.185, p99 2.44 (long-32768/prompt) |
| Top-1 agreement, lowest | 86.0% (long-32768/prompt) |
| Quality budget used | 61% (long-32768/prompt) |
| Quality budget | PPL ×1.4, KLD mean 0.4, p99 4.0 |
| Verify pass | 13.8 ms, against 5.1 ms of reads (37%) |
| Draft step | 4.09 ms, against 1.06 ms of reads |
| Held-out prompts against the baseline engine (generality) | not measured: the baseline is a result without its engine's package: the gate measures both engines again (--baseline-package DIR, or a candidate of the run as crit run eval's --baseline) |
| Context | 200,000 tokens |
| VRAM free at the full context | 1.01 GB |
| Engine start | 66.3 s, cold (built its kernels or plugin files) (plugins 36.5 s, warm 9.1 s, qwen4-exp-model 34.4 s, fused-norms 0.1 s) |

| Speed case | Prompt tokens | Decode, sampled | Tokens per round | First token |
| :--- | ---: | ---: | ---: | ---: |
| chat | 87 | 144.5 tok/s | 2.7 | 485 ms |
| code | 97 | 122.8 tok/s | 3.2 | 490 ms |
| math | 213 | 125.2 tok/s | 3.3 | 744 ms |
| tool-call | 2,052 | 112.1 tok/s | 3.3 | 2.9 s |
| long-summary | 3,584 | 104.7 tok/s | 2.6 | 2.5 s |
| agent-long | 14,336 | 118.1 tok/s | 4.0 | 4.6 s |

| Context | Decode, sampled | First token | Prefill | Tokens per round |
| :--- | ---: | ---: | ---: | ---: |
| 32,768 | 108.7 tok/s | 8.0 s | 3,908 tok/s | 2.9 |
| 200,000 | 75.9 tok/s | 64.4 s | 3,101 tok/s | 3.6 |

- crit Eval (crit-eval-v0.10.6) of sealed candidate-0001 of run-20261230T184130Z-847f6c0d, certified, at 200,000 tokens of context, closed track
- Decode is sampled at the model's generation_config (temperature 1.0, top_p 0.95, top_k 20): 120.6 tok/s at 3.14 tokens a round, 30% of the 406 tok/s ceiling Eval prices for this drafter. By case: chat 145, math 125, code 123, agent-long 118, tool-call 112, long-summary 105
- The experts' hit rate in the device cache is 91% with one client; the misses cross a PCIe 4.0 x16 link
- Prefill 2,207 tok/s and a 1.24 s geometric-mean first token (chat 0.51 s); a follow-up turn's first token after 0.32 and 0.71 s from the prompt cache
- Long context: 109 tok/s at 32K and 76 tok/s at 200K, first token after 8.0 s and 64.4 s there; held-out prompts in other languages and code decode at 92 tok/s
- Ablation on Eval's speed cases, sampled: 136.7 tok/s as built, 137.8 drafting in every round, 130.3 at width 4, 125.9 at width 2, 92.5 without the drafter
- Against the same engine without the drafter: held-out decode +25.7% over 12 paired rounds of Eval's generality part, run beside the certified Eval

![Decode by workload](charts/decode-by-workload.svg)

---

## Checks

- **Gates:** the certified Eval passed the 11 gates it measured: coverage (6 of 6 speed cases), repeatable, request history, prompt cache, quality (61% of the drift budget), sampling, capacity at 200,000 tokens, retrieval, lower context, concurrency and host quiet. Generality needs a baseline engine and was measured in runs of its own (above)
- **Closed track:** the quality mode at its protocol budget, one engine load, and a draft step that reads no more than the checkpoint's own draft layer and head (1.48 GB)
- **Functional:** `crit run serve --check` passed the plugin tests, the serving checks, crit smoke at 200,000 and 49,152 tokens, a 200,000-token prompt, step memory and memory returned at close
- **Drafting:** 60% of 9,810 drafts accepted over `serve --check`

---

## Limits

- Quality mode speed: keeping 6 of 10 routes changes the model; the worst path (a 32,768-token text's prompt rows) uses 61% of the drift budget, top-1 agreement 0.86 on it
- Needs crit 0.37.0, whose rounds, memory and start code it was built on: on 0.36.0 it does not load
- Measured on crit's main before the 0.37.0 release; the release has every toolkit commit the engine was built on, and no Eval was run on the release itself
- Bound by the PCIe link: on this machine's PCIe 4.0 x16 every miss costs about 105 us
- Concurrency is weak, since every client's rows add expert misses over the same link: one client 77 tok/s, two 74, four 66 together. Without the drafter four clients got 82 together
- Needs host memory for the 70 GB expert store (measured on a host with 79 GiB)
- Built in one candidate from settings that earlier runs had measured: the build's hours and cost leave those runs out
- Tested only on WSL2 Ubuntu 24.04 with torch 2.14.1+cu130, Triton 3.8.0 and the CUDA 13.1 toolkit, on one RTX 5090 with PCIe 4.0 x16

---

## Build and chat

```sh
git clone https://github.com/crit-labs/crit-engines && git -C crit-engines checkout d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb
crit pull crit-labs/expert-cache-keep6-mtp3
crit serve --engine crit-labs/expert-cache-keep6-mtp3
```

- `engine/` is a plugin package: crit's plugin loader assembles it from `engine/configuration.json`, and crit's kernels compile at load
- Needs a Python environment with crit 0.37.0, torch 2.14.1+cu130 and Triton 3.8.0
- Check the checkpoint from a crit-hub checkout: `python -B tools/verify_model.py engines/crit-labs/expert-cache-keep6-mtp3 /path/to/checkpoint`
- Chat at `http://127.0.0.1:8000/v1` (OpenAI-compatible)

---

## Benchmark your machine

```sh
crit pull crit-labs/expert-cache-keep6-mtp3
crit bench crit-labs/expert-cache-keep6-mtp3 --data <a folder for crit Eval's data> --out result.json
crit hub report crit-labs/expert-cache-keep6-mtp3 result.json --hub <your crit-hub checkout> --by <your GitHub account>
```

- `crit bench` prepares crit Eval's data from the checkpoint `crit pull` installed, runs its speed suite (and quality
  where the data holds the reference's scores) and prints this card's stats beside yours
- `crit hub report` adds your result file under `evidence/` and to this card, as a reproduction of the GPU and model
  it measured or as a new result, for a pull request to crit-hub

---

## Credits

Credits and licenses are in [THIRD_PARTY.md](https://github.com/crit-labs/crit-engines/blob/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/expert-cache-keep6-mtp3/THIRD_PARTY.md) and [LICENSES.txt](https://github.com/crit-labs/crit-engines/blob/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/expert-cache-keep6-mtp3/LICENSES.txt), next to the source. The checkpoint is under the NVIDIA Open Model Agreement, its base model under the Qwen Community License 1.0.
