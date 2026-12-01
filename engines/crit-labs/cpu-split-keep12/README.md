<!-- Rendered by tools/card.py from card.yaml: edit card.yaml, then run python -B tools/card.py on this folder. -->

# cpu-split-keep12

### rtx5090 · nemotron-3.5-super-vl-120b-a12b@NVFP4

> [!NOTE]
> **Contributed by** [crit-labs](https://github.com/crit-labs)

| Quality mode | Decode (sampled) | Decode (greedy) | Prefill | TTFT | Perplexity | Mean KL divergence | Context |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| speed (rows: decode row-exact, prompt row-exact) | **43.0 tok/s** | **43.0 tok/s** | **2,109 tok/s** | **1.99 s** | **+1.5% vs reference** | **0.07** | **200,000 tok** |

- **Measured with:** crit Eval (crit-eval-v0.9.0, decode sampled at the model's defaults) · [crit-eval.json](evidence/crit-eval.json)
- **Track:** closed: either quality mode at its protocol budget, one configuration for every workload, and the checkpoint's own draft layers as its only drafter
- **Quality mode:** speed: drift from the checkpoint the user selected traded for speed, judged by a wider budget of its own that only keeps out a broken engine, whatever format the checkpoint is stored in; the worst path uses 32.0% of its quality budget; rows: decode row-exact, prompt row-exact ([exactness](https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness))
- **Hardware:** Ubuntu 24.04.4 LTS (WSL); AMD Ryzen 5 9600 6-Core Processor (6/12 cores); 79 GiB RAM; NVIDIA GeForce RTX 5090 32 GiB, PCIe 4.0 x16 (GPU supports 5.0)
- **Further figures:** long-context decode 34.4 tok/s · held-out decode 44.4 tok/s
- **Throughput:** 34.6 tok/s at concurrency 1 · 37.0 tok/s at concurrency 2 · 34.5 tok/s at concurrency 4 (aggregate of the concurrent requests; crit Eval)
- **Requires:** WSL2 · sm_120a · 32 GB GPU memory · CUDA 13.1 · crit Core plugin package, crit 0.26.0, torch 2.14.1+cu130, Triton 3.8.0; about 70 GB of host memory
- **Checkpoint** (`nemotron-3.5-super-vl-120b-a12b@NVFP4`): [`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4/tree/59b8721646c38111a242da18218859fb2b454322) at `59b87216`
- **Source:** [crit-labs/crit-engines/cpu-split-keep12 @ `58cbb8ef`](https://github.com/crit-labs/crit-engines/tree/58cbb8ef9ff6b04f36b9fa4653cd1edca9e446ec/cpu-split-keep12)
- **Built:** 12.795 h · 13 candidates · 265.0M agent tokens · $69.00 API-equivalent · by Claude Code
- **License:** Apache-2.0

- A crit plugin package for Nemotron 3.5 Super VL 120B-A12B, a hybrid of 40 Mamba-2 layers, 40 latent mixture-of-experts layers (512 ungated relu² experts, 22 routes a token) and 8 attention layers without positions; every plugin is a copy of crit's library (model plugin `nemotron-h-model` over the models core `model-template`)
- Runs NVIDIA's NVFP4 checkpoint (the text path; the vision tower is not loaded) on one 32 GB GPU, judged in crit Eval's `speed` quality mode
- The routed experts (61 GB of NVFP4 bundles) live in host memory behind an elastic device cache; a decode miss is computed on the CPU or copied over the PCIe link, the two splitting the misses
- Each token keeps its router's first 12 of 22 routes, an approximation the drift budget judges
- Plain decode: the checkpoint's MTP layer is left out, measured slower on this placement
- 200,000 tokens of context, FP8 KV pages for the 8 attention layers; closed track

---

## Design

| Slot | Plugin and settings |
| --- | --- |
| Model | `nemotron-h-model` over `model-template`: 88 single-block layers (Mamba-2 through the pool rows' linear rule, latent MoE with a shared relu² expert, attention without positions), 1,024-token prompt spans run layer by layer, the MTP layer off (`mtp: false`) |
| Experts | `expert-offload`: the routed experts in host memory behind an elastic device cache, misses split between the CPU tier (relu² rows in the declared integer order) and the link (`misses: cpu`), 12 of the router's 22 routes a token kept (`keep_routes: 12`); `topk-router`: sigmoid scores with the correction bias before selection, renormalized, scaled 5.0 |
| Projections | `quantized-projections`: the stored NVFP4 and FP8 matrices; the 16-bit latent projections and router gates held in FP8 per channel |
| Embeddings and placement | `memory-table-rows`; `device-placement`: tables off the device |
| KV cache and attention | `attention-state`: elastic FP8 pages; `partitioned-attention` |
| Recurrence | `sequential-recurrence` and `recurrent-state-recovery`, elastic: the Mamba-2 state-space scan as the pool rows' linear rule |
| Sampling | `token-constraints` in Core's native sampler |

---

## Measured

![Decode by context](charts/decode-by-context.svg)

| Measurement | Value |
| :--- | ---: |
| Decode, sampled (temperature 1.0, top-p 0.95) | 43.0 tok/s |
| Decode, greedy | 43.0 tok/s |
| Prefill | 2,109 tok/s, 51% of its ceiling |
| Time to first token | 2.0 s |
| Whole requests, end to end | 31.7 tok/s |
| Held-out prompts, decode | 44.4 tok/s |
| Long context, decode | 34.4 tok/s |
| Long context, first token | 26.8 s |
| Follow-up turn, first token | 974 ms |
| Perplexity vs reference, worst path | +1.5% (long-32768/served) |
| KL divergence, worst path | mean 0.070, p99 1.28 (long-4096/prompt) |
| Top-1 agreement, lowest | 85.4% (long-4096/prompt) |
| Quality budget used | 32% (long-32768/prompt) |
| Quality budget | PPL ×1.4, KLD mean 0.4, p99 4.0 |
| Decode step | 22.2 ms, against 12.1 ms of reads (54%) |
| Context | 200,000 tokens |
| VRAM free at the full context | 0.67 GB |
| Load time | 88.6 s |

| Speed case | Prompt tokens | Decode, sampled | Decode, greedy | First token |
| :--- | ---: | ---: | ---: | ---: |
| chat | 92 | 44.5 tok/s | 45.2 tok/s | 1.1 s |
| code | 103 | 46.2 tok/s | 46.9 tok/s | 1.1 s |
| math | 214 | 43.3 tok/s | 43.4 tok/s | 1.9 s |
| tool-call | 2,085 | 41.4 tok/s | 39.5 tok/s | 2.3 s |
| long-summary | 3,584 | 41.5 tok/s | 41.4 tok/s | 2.3 s |
| agent-long | 14,336 | 41.3 tok/s | 42.0 tok/s | 4.8 s |

| Context | Decode | First token | Prefill |
| :--- | ---: | ---: | ---: |
| 32,768 | 41.4 tok/s | 8.8 s | 3,144 tok/s |
| 200,000 | 28.6 tok/s | 81.4 s | 2,454 tok/s |

- crit Eval (crit-eval-v0.9.0) of sealed candidate-0013 of run-20261129T212426Z-67024900, certified, at 200,000 tokens of context, closed track
- Decode is sampled at the model's generation_config (temperature 1.0, top_p 0.95)
- A model pass takes 22.2 ms against a 12.1 ms floor priced from the placement's tiers: about 0.54 GB a pass comes from host memory at an 81% expert cache hit rate, computed on the CPU or copied over the link
- Keeping 12 of 22 routes is the largest decode lever (+51% over every route) and uses 32% of the quality budget (worst path: long-32768 prompt rows); fewer routes decode faster (8 routes: 55 tok/s) but fail crit smoke's decode-against-prefill check
- Splitting the misses between the CPU tier and the link pays +11.5% over the link alone; the MTP drafter measured 8.4% slower, since every verify column pays its own expert misses
- 1,024-token prompt spans: prefill 2,109 tok/s against 1,816 at 512; a prompt span still sweeps its layers' experts over the link
- Long context: 41.4 tok/s at 32K, 28.6 tok/s at 200K

![Decode by workload](charts/decode-by-workload.svg)

---

## Checks

- **Gates:** every gate of the certified Eval passed: coverage, repeatable, request history, prompt cache, quality, sampling, capacity at 200,000 tokens, retrieval, lower context, concurrency and generality
- **Closed track:** the quality mode at its protocol budget, one engine load, and no drafter beyond the checkpoint's own
- **Functional:** `crit run serve --check` passed the plugin tests, the serving checks, crit smoke at 200,000 and 49,152 tokens, a 200,000-token prompt, and device memory headroom at every step
- **Switching:** a served candidate switch, this engine to another candidate and back, returned the same greedy reply

---

## Limits

- Needs about 70 GB of host memory: the expert store (61 GB) is read into host memory at every load, about 90 s
- Concurrency is CPU bound: four clients together reach 34.5 tok/s, since every client's rows add expert misses
- A prompt that fills 200,000 tokens gets its first token after about 81 s
- Keeping 12 of 22 routes changes the model: greedy replies leave the checkpoint's own (top-1 agreement 0.85 to 0.97 by text set)
- Serves the text path only; the vision tower is not loaded
- Tested only on WSL2 Ubuntu 24.04 with torch 2.14.1+cu130, Triton 3.8.0 and the CUDA 13.1 toolkit, on one RTX 5090 with PCIe 4.0 x16 and a 6-core Ryzen 5 9600

---

## Build and chat

```sh
git clone https://github.com/crit-labs/crit-engines && git -C crit-engines checkout 58cbb8ef9ff6b04f36b9fa4653cd1edca9e446ec
crit pull crit-labs/cpu-split-keep12
crit serve --engine crit-labs/cpu-split-keep12
```

- `engine/` is a plugin package: crit's plugin loader assembles it from `engine/configuration.json`, and crit's kernels compile at load
- Needs a Python environment with crit 0.26.0 (its grouped-experts and recurrent-scans kernels carry the relu² experts and the Mamba-2 linear rule), torch 2.14.1+cu130 and Triton 3.8.0
- Check the checkpoint from a crit-hub checkout: `python -B tools/verify_model.py engines/crit-labs/cpu-split-keep12 /path/to/checkpoint`
- Chat at `http://127.0.0.1:8000/v1` (OpenAI-compatible)

---

## Benchmark your machine

```sh
crit pull crit-labs/cpu-split-keep12
crit bench crit-labs/cpu-split-keep12 --data <a folder for crit Eval's data> --out result.json
crit hub report crit-labs/cpu-split-keep12 result.json --hub <your crit-hub checkout> --by <your GitHub account>
```

- `crit bench` prepares crit Eval's data from the checkpoint `crit pull` installed, runs its speed suite (and quality
  where the data holds the reference's scores) and prints this card's stats beside yours
- `crit hub report` adds your result file under `evidence/` and to this card, as a reproduction of the GPU and model
  it measured or as a new result, for a pull request to crit-hub

---

## Credits

Credits and licenses are in [THIRD_PARTY.md](https://github.com/crit-labs/crit-engines/blob/58cbb8ef9ff6b04f36b9fa4653cd1edca9e446ec/cpu-split-keep12/THIRD_PARTY.md) and [LICENSES.txt](https://github.com/crit-labs/crit-engines/blob/58cbb8ef9ff6b04f36b9fa4653cd1edca9e446ec/cpu-split-keep12/LICENSES.txt), next to the source. The checkpoint is under the OpenMDW-1.1 license.
