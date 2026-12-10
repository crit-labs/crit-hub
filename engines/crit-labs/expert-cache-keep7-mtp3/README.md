<!-- Rendered by tools/card.py from card.yaml: edit card.yaml, then run python -B tools/card.py on this folder. -->

# expert-cache-keep7-mtp3

### rtx5090 · qwen3.8-flash-next@FP4-Local

> [!NOTE]
> **Contributed by** [crit-labs](https://github.com/crit-labs)

| Quality mode | Decode (sampled) | Decode (greedy) | Prefill | TTFT | Perplexity | Mean KL divergence | Context |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| speed (rows: decode repeatable, prompt exact) | **127.3 tok/s** | **137.8 tok/s** | **1,336 tok/s** | **1.51 s** | **+4.0% vs reference** | **0.1** | **200,000 tok** |

- **Measured with:** crit Eval (crit-eval-v0.10.0, decode sampled at the model's defaults) · [crit-eval.json](evidence/crit-eval.json)
- **Track:** closed: either quality mode at its protocol budget, one configuration for every workload, and the checkpoint's own draft layers as its only drafter
- **Quality mode:** speed: drift from the checkpoint the user selected traded for speed, judged by a wider budget of its own that only keeps out a broken engine, whatever format the checkpoint is stored in; the worst path uses 36.3% of its quality budget; rows: decode repeatable, prompt exact ([exactness](https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness))
- **Hardware:** Ubuntu 24.04.4 LTS (WSL); AMD Ryzen 5 9600 6-Core Processor (6/12 cores); 79 GiB RAM; NVIDIA GeForce RTX 5090 32 GiB, PCIe 4.0 x16 (GPU supports 5.0)
- **Further figures:** long-context decode 90.9 tok/s · held-out decode 92.1 tok/s
- **Throughput:** 80.6 tok/s at concurrency 1 · 87.5 tok/s at concurrency 2 · 75.8 tok/s at concurrency 4 (aggregate of the concurrent requests; crit Eval)
- **Requires:** WSL2 · sm_120a · 32 GB GPU memory · CUDA 13.1 · crit Core plugin package, crit 0.30.0, torch 2.14.1+cu130, Triton 3.8.0; the 66 GB expert store in host memory
- **Checkpoint** (`qwen3.8-flash-next@FP4-Local`): [`nvidia/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local/tree/b9ce18a6887e18c089fdea8509a33e63429a3300) at `b9ce18a6`
- **Source:** [crit-labs/crit-engines/expert-cache-keep7-mtp3 @ `1b575de1`](https://github.com/crit-labs/crit-engines/tree/1b575de12cbcb34e5f16b41b3e41dbf31825664b/expert-cache-keep7-mtp3)
- **Built:** 6.917 h · 9 candidates · 73.5M agent tokens · $23.83 API-equivalent · by Claude Code
- **License:** Apache-2.0

- A crit plugin package for Qwen3.8-Flash-Next, a mixture-of-experts model with 512 routed experts, hybrid gated-delta and sparse attention layers, gated residual streams and n-gram embeddings; the plugins are copies of crit's library (model plugin `qwen4-exp-model` over the models core `model-template`), one of them with a fix written for this engine
- Runs NVIDIA's FP4-Local checkpoint (117 GB: NVFP4 experts, MXFP8 attention and gated-delta projections, an NVFP4 n-gram table) on one 32 GB GPU, judged in crit Eval's `speed` quality mode with exactness relaxed
- The routed experts (66 GB) live in host memory behind an elastic device cache; misses cross the PCIe link
- Keeps 7 of the router's 10 routes a token, which cuts the misses: the approximation exactness relaxed allows, judged inside the drift budget
- Drafts 3 tokens a round with the checkpoint's own MTP layer inside Core's captured rounds, with rejection sampling on the device
- 200,000 tokens of context; closed track
- Replaces `ranked-expert-cache-mtp3` for this model and GPU: 127.3 against 108.3 tok/s sampled decode, 36% against 62% of the drift budget (measured with crit-eval-v0.10.0 against v0.8.1)

---

## Design

| Slot | Plugin and settings |
| --- | --- |
| Model | `qwen4-exp-model` over `model-template`: the hybrid layout's 48 layers, the MTP layer as the device draft head (`mtp: true`, `width: 3`) |
| Experts | `expert-offload`: the routed experts in host memory behind an elastic device cache of about 8,800 of the 25,088 experts, misses copied over the link (`misses: auto` picks the link, 104 us a missed expert against the CPU tier's 297), 7 of the router's 10 routes a token kept (`keep_routes: 7`, not renormalized); `expert-tensors`; `topk-router`: softmax scores before selection, renormalized |
| Projections | `quantized-projections`: the stored NVFP4 and MXFP8 matrices, the head in FP8 (`head: fp8`) |
| Embeddings and placement | `lookup-table-rows`: the n-gram and embedding tables read as file rows off the device (`place: files`); `device-placement`: tables off the device |
| KV cache and attention | `attention-state`: elastic pages; `partitioned-attention`; the sparse indexer's select in a fixed-size workspace (written for this engine) |
| Recurrence | `recurrent-state-recovery` over `sequential-recurrence`, elastic |
| Norms | `fused-norms` |
| Sampling and drafting | `token-constraints` in Core's native sampler; `greedy-head-drafter` width 3 and `chain-verifier` |

---

## Measured

![Decode by context](charts/decode-by-context.svg)

| Measurement | Value |
| :--- | ---: |
| Decode, sampled (temperature 1.0, top-p 0.95, top-k 20) | 127.3 tok/s |
| Decode, greedy | 137.8 tok/s |
| Tokens per decode round, sampled | 3.2 |
| Prefill | 1,336 tok/s, 32% of its ceiling |
| Time to first token | 1.5 s |
| Whole requests, end to end | 67.0 tok/s |
| Held-out prompts, decode | 92.1 tok/s |
| Long context, decode | 90.9 tok/s |
| Long context, first token | 41.5 s |
| Follow-up turn, first token | 427 ms |
| Perplexity vs reference, worst path | +4.0% (long-32768/served) |
| KL divergence, worst path | mean 0.102, p99 1.45 (long-32768/prompt) |
| Top-1 agreement, lowest | 90.3% (long-32768/prompt) |
| Quality budget used | 36% (long-32768/prompt) |
| Quality budget | PPL ×1.4, KLD mean 0.4, p99 4.0 |
| Verify pass | 20.2 ms, against 4.6 ms of reads (23%) |
| Draft step | 1.64 ms, against 0.97 ms of reads |
| Context | 200,000 tokens |
| VRAM free at the full context | 0.60 GB |
| Load time | 102.3 s |

| Speed case | Prompt tokens | Decode, sampled | Decode, greedy | Tokens per round | First token |
| :--- | ---: | ---: | ---: | ---: | ---: |
| chat | 87 | 171.0 tok/s | 169.6 tok/s | 2.6 | 471 ms |
| code | 97 | 136.2 tok/s | 143.2 tok/s | 3.0 | 410 ms |
| math | 213 | 124.1 tok/s | 124.6 tok/s | 3.5 | 724 ms |
| tool-call | 2,052 | 111.1 tok/s | 126.3 tok/s | 3.8 | 2.8 s |
| long-summary | 3,584 | 132.2 tok/s | 137.0 tok/s | 3.0 | 2.8 s |
| agent-long | 14,336 | 100.3 tok/s | 130.5 tok/s | 3.2 | 7.8 s |

| Context | Decode | First token | Prefill | Tokens per round |
| :--- | ---: | ---: | ---: | ---: |
| 32,768 | 105.2 tok/s | 15.3 s | 2,011 tok/s | 2.9 |
| 200,000 | 78.4 tok/s | 112.6 s | 1,775 tok/s | 2.8 |

- crit Eval (crit-eval-v0.10.0) of sealed candidate-0009 of run-20261210T102906Z-ef4a60ce, certified, at 200,000 tokens of context, closed track
- Decode is sampled at the model's generation_config (temperature 1.0, top_p 0.95, top_k 20): 127.3 tok/s at 3.16 tokens a round, 25% of the 501 tok/s ceiling Eval prices for this drafter. By case: chat 171, code 120, math 116, tool-call 111, long-summary 107, agent-long 131
- A model pass takes 20.2 ms against a 4.6 ms floor priced from the placement's tiers: at a 91% expert cache hit rate the misses cross a PCIe 4.0 x16 link, which the engine drives at 25 GiB/s, 94% of a raw pinned copy
- Prefill 1,336 tok/s and a 1.51 s geometric-mean first token (chat 0.47 s); a follow-up turn's first token after 0.37 to 0.49 s from the prompt cache
- Every lever that paid cut expert traffic over the link (Eval's speed cases): draft width 3 instead of 4 +6.2% decode; 9 of 10 routes +15.5%; 8 routes +9.9% decode and +5.1% prefill; 7 routes +5.2% decode and +11.9% prefill. 6 routes failed quality at 102% of the drift budget
- Measured and left out: the ranked cache policy (95.3 against 97.9 tok/s), draft width 5 (91.4 tok/s), 256 swaps and 64 fill blocks (neutral)
- Long context: 105 tok/s at 32K and 78 tok/s at 200K; held-out prompts in other languages and code decode at 92 tok/s

![Decode by workload](charts/decode-by-workload.svg)

---

## Checks

- **Gates:** every gate of the certified Eval that ran passed: coverage (6 of 6 speed cases), repeatable, request history, prompt cache, quality (36.3% of the drift budget), sampling, capacity at 200,000 tokens, retrieval at 4K, 32K and 200K, lower context, concurrency and host quiet; generality was not measured (no earlier candidate of the run had an Eval to compare against)
- **Closed track:** the quality mode at its protocol budget, one engine load, and a draft step that reads no more than the checkpoint's own draft layer and head (1.48 GB)
- **Functional:** `crit run serve --check` passed the plugin tests, the serving checks, crit smoke at 200,000 and 49,152 tokens, a 200,000-token prompt, step memory and memory returned at close
- **Drafting:** greedy drafted output is token for token what plain greedy decoding produces (2 of 2 cases)
- **Concurrency:** 1, 2 and 4 clients, every reply equal to the serial one

---

## Limits

- Quality mode speed: keeping 7 of 10 routes changes the model; the worst path (a 32,768-token text's prompt rows) uses 36% of the drift budget, top-1 agreement 0.90 on it
- Bound by the PCIe link: on this machine's PCIe 4.0 x16 every miss costs about 104 us; a 512-token prompt takes about 1.9 s to its first token, one sweep of the 50 GB of experts not on the device
- A prompt that fills 200,000 tokens gets its first token after about 113 s
- Concurrency is weak: one client 81 tok/s, two 88, four 76, since every client's rows add expert misses over the same link
- A freshly opened engine is slower at first: first-time decode 112 tok/s against 127 settled
- Needs host memory for the 66 GB expert store (measured on a host with 79 GiB)
- Built on crit's main after 0.29.0 (its token-sampling copy has Core's DRY sampling law), so it needs crit 0.30.0; tested only on WSL2 Ubuntu 24.04 with torch 2.14.1+cu130, Triton 3.8.0 and the CUDA 13.1 toolkit, on one RTX 5090 with PCIe 4.0 x16

---

## Build and chat

```sh
git clone https://github.com/crit-labs/crit-engines && git -C crit-engines checkout 1b575de12cbcb34e5f16b41b3e41dbf31825664b
crit pull crit-labs/expert-cache-keep7-mtp3
crit serve --engine crit-labs/expert-cache-keep7-mtp3
```

- `engine/` is a plugin package: crit's plugin loader assembles it from `engine/configuration.json`, and crit's kernels compile at load
- Needs a Python environment with crit 0.30.0, torch 2.14.1+cu130 and Triton 3.8.0
- Check the checkpoint from a crit-hub checkout: `python -B tools/verify_model.py engines/crit-labs/expert-cache-keep7-mtp3 /path/to/checkpoint`
- Chat at `http://127.0.0.1:8000/v1` (OpenAI-compatible)

---

## Benchmark your machine

```sh
crit pull crit-labs/expert-cache-keep7-mtp3
crit bench crit-labs/expert-cache-keep7-mtp3 --data <a folder for crit Eval's data> --out result.json
crit hub report crit-labs/expert-cache-keep7-mtp3 result.json --hub <your crit-hub checkout> --by <your GitHub account>
```

- `crit bench` prepares crit Eval's data from the checkpoint `crit pull` installed, runs its speed suite (and quality
  where the data holds the reference's scores) and prints this card's stats beside yours
- `crit hub report` adds your result file under `evidence/` and to this card, as a reproduction of the GPU and model
  it measured or as a new result, for a pull request to crit-hub

---

## Credits

Credits and licenses are in [THIRD_PARTY.md](https://github.com/crit-labs/crit-engines/blob/1b575de12cbcb34e5f16b41b3e41dbf31825664b/expert-cache-keep7-mtp3/THIRD_PARTY.md) and [LICENSES.txt](https://github.com/crit-labs/crit-engines/blob/1b575de12cbcb34e5f16b41b3e41dbf31825664b/expert-cache-keep7-mtp3/LICENSES.txt), next to the source. The checkpoint is under the NVIDIA Open Model Agreement, its base model under the Qwen Community License 1.0.
