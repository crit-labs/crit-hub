<!-- Rendered by tools/card.py from card.yaml: edit card.yaml, then run python -B tools/card.py on this folder. -->

# dflash2-w15-nvfp4-prompts

### rtx5090 · muse-glimmer-1.5-30b@NVFP4

> [!NOTE]
> **Contributed by** [crit-labs](https://github.com/crit-labs)

| Quality mode | Decode (sampled) | Prefill | TTFT | Perplexity | Mean KL divergence | Context |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| speed (rows: decode repeatable, prompt repeatable) | **325.5 tok/s** | **10,803 tok/s** | **168 ms** | **+0.7% vs reference** | **0.23** | **200,000 tok** |

- **Measured with:** crit Eval (crit-eval-v0.10.7, decode sampled at the model's defaults) · [crit-eval.json](evidence/crit-eval.json)
- **Track:** open: any choice the protocol allows (a budget of its own, drafter, settings per case)
- **Quality mode:** speed: drift from the checkpoint the user selected traded for speed, judged by a wider budget of its own that only keeps out a broken engine, whatever format the checkpoint is stored in; the worst path uses 75.0% of its quality budget; rows: decode repeatable, prompt repeatable ([exactness](https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness))
- **Hardware:** Ubuntu 24.04.4 LTS (WSL); AMD Ryzen 5 9600 6-Core Processor (6/12 cores); 79 GiB RAM; NVIDIA GeForce RTX 5090 32 GiB, PCIe 4.0 x16 (GPU supports 5.0)
- **Further figures:** long-context decode 165.6 tok/s · held-out decode 394.6 tok/s
- **Throughput:** 320.3 tok/s at concurrency 1 · 431.7 tok/s at concurrency 2 · 537.4 tok/s at concurrency 4 (aggregate of the concurrent requests; crit Eval)
- **Requires:** WSL2 · sm_120a · 32 GB GPU memory · CUDA 13.1 · crit Core plugin package, crit 0.37.0, torch 2.14.1+cu130, Triton 3.8.0
- **Checkpoint** (`muse-glimmer-1.5-30b@NVFP4`): [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/tree/10be8b0abc62ea899ac715f7d9ad29517b203604) at `10be8b0a`
- **Download** (drafter): [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43), about 1.9 GB: Meta's DFlash 2 companion drafter for this checkpoint, the engine's draft head
- **Source:** [crit-labs/crit-engines/dflash2-w15-nvfp4-prompts @ `d7e2b13f`](https://github.com/crit-labs/crit-engines/tree/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/dflash2-w15-nvfp4-prompts)
- **License:** Apache-2.0

- A crit plugin package for Muse Glimmer 1.5 30B, a dense decoder with sliding-window and global attention layers and gated attention; every plugin is a copy of crit's library (model plugin `muse-glimmer-model` over the models core `model-template`)
- Runs Meta's NVFP4 checkpoint as stored on one 32 GB GPU, judged in crit Eval's `speed` quality mode with exactness relaxed
- Drafts with Meta's DFlash 2 companion drafter `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, 15 tokens in one pass (5.5 tokens a round sampled)
- 200,000 tokens of context, INT8 KV pages, up to 4 requests at once; open track, because the drafter is a companion and not the checkpoint's own

---

## Design

| Slot | Plugin and settings |
| --- | --- |
| Model | `muse-glimmer-model` over `model-template`: the companion drafter as the draft head (`draft_folder`, the drafter download crit pull fetches), a fixed width of 15 (`width: 15`), INT8 KV rows (`kv: int8`) |
| Projections | `quantized-projections`: the stored NVFP4 matrices, 4-bit prompt rows on every matrix (`prompt: nvfp4`) |
| KV cache and attention | `attention-state`: INT8 pages (6,864 bytes a token); `softmax-attention` with INT8 queries over them (`int8_qk: true`) |
| Norms, embeddings and placement | `fused-norms`; `memory-table-rows`; `device-placement` |
| Drafting and sampling | `hidden-state-drafters` (DFlash 2) and `chain-verifier`; `token-constraints` in Core's native sampler |
| Kernel tuning | `engine/tuning/`: tables swept on the RTX 5090 for mma-rows, int-block-experts, fused-norms and paged-kv-attention (`kernel_tuning: tuning`) |

---

## Measured

![Decode by context](charts/decode-by-context.svg)

| Measurement | Value |
| :--- | ---: |
| Decode, sampled (temperature 1.0, top-p 0.95, top-k 64) | 325.5 tok/s |
| Tokens per decode round, sampled | 5.5 |
| Prefill | 10,803 tok/s, 29% of its ceiling |
| Time to first token | 168 ms |
| Whole requests, end to end | 245.6 tok/s |
| Held-out prompts, decode | 394.6 tok/s |
| Long context, decode | 165.6 tok/s |
| Long context, first token | 12.3 s |
| Follow-up turn, first token | 62 ms |
| Perplexity vs reference, worst path | +0.7% (conversations/served) |
| KL divergence, worst path | mean 0.227, p99 4.65 (long-32768/prompt) |
| Top-1 agreement, lowest | 80.0% (conversations/prompt) |
| Quality budget used | 75% (long-32768/prompt) |
| Quality budget | PPL ×1.4, KLD mean 0.4, p99 4.0 |
| Verify pass | 16.7 ms, against 9.8 ms of reads (59%) |
| Draft step | 0.00 ms, against 1.12 ms of reads |
| Held-out prompts against the baseline engine (generality) | passed: held-out decode -0.9% against candidate-0002 over 12 paired rounds; nothing slower beyond its tolerance and the noise (lowest: zh -9.8%) |
| Context | 200,000 tokens |
| VRAM free at the full context | 6.81 GB |
| Engine start | 15.4 s, cold (built its kernels or plugin files) (plugins 5.2 s, warm 2.3 s, muse-glimmer-model 4.7 s, fused-norms 0.1 s) |

| Speed case | Prompt tokens | Decode, sampled | Tokens per round | First token |
| :--- | ---: | ---: | ---: | ---: |
| chat | 211 | 265.7 tok/s | 4.4 | 53 ms |
| code | 227 | 291.0 tok/s | 4.8 | 52 ms |
| math | 323 | 763.0 tok/s | 11.6 | 71 ms |
| tool-call | 2,360 | 357.3 tok/s | 6.1 | 237 ms |
| long-summary | 3,584 | 205.6 tok/s | 3.6 | 322 ms |
| agent-long | 14,336 | 274.5 tok/s | 4.9 | 1.3 s |

| Context | Decode, sampled | First token | Prefill | Tokens per round |
| :--- | ---: | ---: | ---: | ---: |
| 32,768 | 183.8 tok/s | 3.5 s | 9,166 tok/s | 3.4 |
| 200,000 | 149.1 tok/s | 43.3 s | 4,610 tok/s | 3.6 |

- crit Eval (crit-eval-v0.10.7), certified, of sealed candidate-0003 of run-20261231T152725Z-ee2d9cf4, at 200,000 tokens of context; measured in the crit run, not on an engine installed by `crit pull`
- Decode is sampled at the model's generation_config (temperature 1.0, top_p 0.95, top_k 64): 325.5 tok/s
- By case: math 763, tool-call 357, code 291, agent-long 275, chat 266, long-summary 206 tok/s; the spread follows how much of the text the drafter guesses (11.6 tokens a round in math, 3.6 in long-summary)
- Long context: 183.8 tok/s at 32K and 149.1 tok/s at 200K; a prompt that fills 200,000 tokens reaches its first token in 43.3 s, a 32,768-token one in 3.5 s
- Drafts of 15 against 7 tokens: 490 against 364 tok/s in a bench of the run's first candidate

![Decode by workload](charts/decode-by-workload.svg)

---

## Checks

- **Gates:** the certified Eval passed all 12: coverage (6 of 6 speed cases), repeatable, request history, prompt cache, quality (75% of the drift budget), sampling, capacity at 200,000 tokens, retrieval at 4K, 32K and 200K, lower context, concurrency, host quiet and generality
- **Generality:** held-out decode -0.9% against candidate-0002 of the same run over 12 paired rounds, which ranged from -9.0% to +10.7%
- **Quality allowance:** the KLD p99 of the 32,768-token prompt rows was judged at 6.2 instead of 4.0, the allowance Eval gives for the checkpoint's own declared format
- **Concurrency:** 1, 2 and 4 clients, all 14 batched replies equal to the serial ones

---

## Limits

- Quality mode speed with exactness relaxed: the worst path (the prompt rows of a 32,768-token text) uses 75% of the drift budget, where a 16-bit run of the checkpoint uses 22%
- A prompt that fills 200,000 tokens waits 43.3 s for its first token
- Decode depends on the text: less predictable replies accept fewer drafts
- crit Eval does not parse the model's tool-call format, so tool calling was not judged and the tool-call case is measured as text
- Serves the text path only; it takes no images
- Measured on crit's main before the 0.37.0 release; the release has every toolkit commit the engine was built on, and no Eval was run on the release itself
- Runs on crit 0.37.0; tested only on WSL2 Ubuntu 24.04 with torch 2.14.1+cu130, Triton 3.8.0 and the CUDA 13.1 toolkit, on one RTX 5090

---

## Build and chat

```sh
git clone https://github.com/crit-labs/crit-engines && git -C crit-engines checkout d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb
crit pull crit-labs/dflash2-w15-nvfp4-prompts
crit serve --engine crit-labs/dflash2-w15-nvfp4-prompts
```

- `engine/` is a plugin package: crit's plugin loader assembles it from `engine/configuration.json`, and crit's kernels compile at load
- crit pull fetches the checkpoint and the companion drafter, each at its pinned revision; the engine drafts from the drafter download
- Needs a Python environment with crit 0.37.0, torch 2.14.1+cu130 and Triton 3.8.0
- Check the checkpoint from a crit-hub checkout: `python -B tools/verify_model.py engines/crit-labs/dflash2-w15-nvfp4-prompts /path/to/checkpoint`
- Chat at `http://127.0.0.1:8000/v1` (OpenAI-compatible)

---

## Benchmark your machine

```sh
crit pull crit-labs/dflash2-w15-nvfp4-prompts
crit bench crit-labs/dflash2-w15-nvfp4-prompts --data <a folder for crit Eval's data> --out result.json
crit hub report crit-labs/dflash2-w15-nvfp4-prompts result.json --hub <your crit-hub checkout> --by <your GitHub account>
```

- `crit bench` prepares crit Eval's data from the checkpoint `crit pull` installed, runs its speed suite (and quality
  where the data holds the reference's scores) and prints this card's stats beside yours
- `crit hub report` adds your result file under `evidence/` and to this card, as a reproduction of the GPU and model
  it measured or as a new result, for a pull request to crit-hub

---

## Credits

Credits and licenses are in [THIRD_PARTY.md](https://github.com/crit-labs/crit-engines/blob/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/dflash2-w15-nvfp4-prompts/THIRD_PARTY.md) and [LICENSES.txt](https://github.com/crit-labs/crit-engines/blob/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/dflash2-w15-nvfp4-prompts/LICENSES.txt), next to the source. The checkpoint and its drafter are under the Apache-2.0 license.
