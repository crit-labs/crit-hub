<!-- Rendered by tools/card.py from card.yaml: edit card.yaml, then run python -B tools/card.py on this folder. -->

# dflash2-fp8-prompt-attention

### rtx5090 · qwen3.8-27b@NVFP4

> [!NOTE]
> **Contributed by** [crit-labs](https://github.com/crit-labs)

| Quality mode | Decode (sampled) | Prefill | TTFT | Perplexity | Mean KL divergence | Context |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| speed (rows: decode repeatable, prompt repeatable) | **275.0 tok/s** | **9,648 tok/s** | **133 ms** | **+2.8% vs reference** | **0.2** | **200,000 tok** |

- **Measured with:** crit Eval (crit-eval-v0.10.6, decode sampled at the model's defaults) · [crit-eval.json](evidence/crit-eval.json)
- **Track:** closed: either quality mode at its protocol budget, one configuration for every workload, and the checkpoint's own draft layers as its only drafter
- **Quality mode:** speed: drift from the checkpoint the user selected traded for speed, judged by a wider budget of its own that only keeps out a broken engine, whatever format the checkpoint is stored in; the worst path uses 92.7% of its quality budget; rows: decode repeatable, prompt repeatable ([exactness](https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness))
- **Hardware:** Ubuntu 24.04.4 LTS (WSL); AMD Ryzen 5 9600 6-Core Processor (6/12 cores); 79 GiB RAM; NVIDIA GeForce RTX 5090 32 GiB, PCIe 4.0 x16 (GPU supports 5.0)
- **Further figures:** long-context decode 132.8 tok/s · held-out decode 139.9 tok/s
- **Throughput:** 219.8 tok/s at concurrency 1 · 329.1 tok/s at concurrency 2 · 363.8 tok/s at concurrency 4 (aggregate of the concurrent requests; crit Eval)
- **Requires:** WSL2 · sm_120a · 32 GB GPU memory · CUDA 13.1 · crit Core plugin package, crit 0.37.0, torch 2.14.1+cu130, Triton 3.8.0
- **Checkpoint** (`qwen3.8-27b@NVFP4`): [`unsloth/Qwen3.8-27B-NVFP4`](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/tree/f0b7c9e722f5565102fff8481c99e4d86ae099c7) at `f0b7c9e7`
- **Download** (drafter): [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2/tree/d66211060e653c1629d7570274dc1460eff0a71f), about 3.8 GB: The DFlash 2 companion drafter for Qwen3.8-27B, the engine's draft head
- **Source:** [crit-labs/crit-engines/dflash2-fp8-prompt-attention @ `d7e2b13f`](https://github.com/crit-labs/crit-engines/tree/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/dflash2-fp8-prompt-attention)
- **Derived from:** [crit-labs/mtp5-nvfp4-drafts](../../crit-labs/mtp5-nvfp4-drafts/README.md), source [`dc41ff0d`](https://github.com/crit-labs/crit-engines/tree/dc41ff0d8f6f2dcbcf54fc87ede71232cc42046e/mtp5-nvfp4-drafts)
- **Built:** 6.531 h · 14 candidates · 75.3M agent tokens · $58.32 API-equivalent · by Claude Code
- **License:** Apache-2.0

- A crit plugin package for Qwen3.8-27B, a hybrid of 48 gated delta-rule and 16 gated attention layers; every plugin is a copy of crit's library (model plugin `qwen3-5-model` over the models core `model-template`)
- Runs unsloth's NVFP4 checkpoint on one 32 GB GPU, judged in crit Eval's `speed` quality mode with exactness relaxed
- Drafts blocks of 7 tokens with the DFlash 2 drafter `incoai/Qwen3.8-27B-DFlash2`, a companion trained outside the checkpoint (4.6 tokens a round sampled)
- The matrices the checkpoint stores in FP8 (the last eight MLPs, the linear attention outputs and the output head) are held in NVFP4
- Reads long prompts through FP8 attention: a prompt that fills 200,000 tokens reaches its first token in 51.2 s
- 200,000 tokens of context, FP8 KV pages, up to 4 requests at once; open track

---

## Design

| Slot | Plugin and settings |
| --- | --- |
| Model | `qwen3-5-model` over `model-template`: the companion drafter as the draft head (`draft_folder`, the drafter download crit pull fetches) read through the target's output head (`draft_head: shared`), a fixed width of 7 (`width: 7`), 1,024-token prompt chunks (`prefill_chunk: 1024`), 4 lanes (`concurrency: 4`) |
| Projections | `quantized-projections`: the stored NVFP4 matrices, the FP8 ones re-encoded to NVFP4 (`fp8_nvfp4: gate_up,down,linear_out,head`), NVFP4 prompt rows (`prompt: nvfp4`) |
| KV cache and attention | `attention-state`: FP8 pages, 2,048 spare tokens (`kv_margin: 2048`); `softmax-attention`: prompt rows through the FP8 attention kernel (`prompt_precision: fp8-fp8`) |
| Recurrence | `sequential-recurrence` for the gated delta-rule layers |
| Norms, embeddings and placement | `fused-norms`; `memory-table-rows`: the embedding table in host memory (`host: true`); `device-placement`: tables off the device (`off_device: tables.`) |
| Drafting and sampling | `greedy-head-drafter` and `chain-verifier`; `token-constraints` in Core's native sampler |
| Kernel tuning | `engine/tuning/`: tables for fp8-block-rows and int-block-experts on the RTX 5090 (`kernel_tuning: tuning`) |

---

## Measured

![Decode by context](charts/decode-by-context.svg)

| Measurement | Value |
| :--- | ---: |
| Decode, sampled (temperature 1.0, top-p 0.95, top-k 20) | 275.0 tok/s |
| Tokens per decode round, sampled | 4.7 |
| Prefill | 9,648 tok/s, 36% of its ceiling |
| Time to first token | 133 ms |
| Whole requests, end to end | 207.2 tok/s |
| Held-out prompts, decode | 139.9 tok/s |
| Long context, decode | 132.8 tok/s |
| Long context, first token | 13.3 s |
| Follow-up turn, first token | 89 ms |
| Perplexity vs reference, worst path | +2.8% (long-32768/served) |
| KL divergence, worst path | mean 0.199, p99 3.71 (long-4096/prompt) |
| Top-1 agreement, lowest | 85.9% (long-4096/prompt) |
| Quality budget used | 93% (long-4096/prompt) |
| Quality budget | PPL ×1.4, KLD mean 0.4, p99 4.0 |
| Verify pass | 16.7 ms, against 13.1 ms of reads (78%) |
| Draft step | 0.02 ms, against 0.86 ms of reads |
| Held-out prompts against the baseline engine (generality) | passed: held-out decode +0.5% against candidate-0014 over 12 paired rounds; nothing slower beyond its tolerance and the noise (lowest: rust -5.1%) |
| Context | 200,000 tokens |
| VRAM free at the full context | 1.84 GB |
| Engine start | 20.4 s, cold (built its kernels or plugin files) (plugins 8.8 s, warm 1.7 s, qwen3-5-model 8.2 s, fused-norms 0.1 s) |

| Speed case | Prompt tokens | Decode, sampled | Tokens per round | First token |
| :--- | ---: | ---: | ---: | ---: |
| chat | 87 | 195.9 tok/s | 3.3 | 32 ms |
| code | 97 | 282.4 tok/s | 4.7 | 32 ms |
| math | 213 | 354.1 tok/s | 6.0 | 40 ms |
| tool-call | 2,052 | 350.3 tok/s | 6.0 | 215 ms |
| long-summary | 3,584 | 178.2 tok/s | 3.0 | 349 ms |
| agent-long | 14,336 | 353.6 tok/s | 6.2 | 1.5 s |

| Context | Decode, sampled | First token | Prefill | Tokens per round |
| :--- | ---: | ---: | ---: | ---: |
| 32,768 | 158.3 tok/s | 3.5 s | 8,191 tok/s | 2.9 |
| 200,000 | 111.3 tok/s | 51.2 s | 3,899 tok/s | 3.0 |

- crit Eval (crit-eval-v0.10.6, `--certify`) of sealed candidate-0016 of run-20261228T023431Z-6657bb1f, at 200,000 tokens of context, open track; measured in the crit run, not on an engine installed by `crit pull`
- Decode is sampled at the model's generation_config (temperature 1.0, top_p 0.95, top_k 20): 275.0 tok/s at 4.7 tokens a round, 86% of its 319 tok/s ceiling; a model pass takes 16.7 ms against a 13.1 ms floor
- Prefill 9,648 tok/s and a 133 ms geometric-mean first token
- Long context: 158.3 tok/s at 32K, 111.3 tok/s at 200K; a prompt that fills 200,000 tokens reaches its first token in 51.2 s, a 32,768-token one in 3.5 s
- Several clients: 219.8 tok/s with 1, 329.1 with 2, 363.8 with 4
- Against candidate-0014 of the same run, whose prompt rows read the cache in 16-bit: first token at 200K 91.3 to 51.2 s (-44%), prefill +5.0%, decode within the noise

![Decode by workload](charts/decode-by-workload.svg)

---

## Checks

- **Eval gates passed:** all 12: coverage, repeatable, request history, prompt cache, quality, sampling, capacity at 200,000 tokens, retrieval at 4K, 32K and 200K, lower context, concurrency, host quiet and generality
- **Quality margin:** 92.7% of the drift budget on the worst path (the prompt rows of a 4,096-token text), 61% to 123% over resamples of its positions; mean KL divergence 0.199 (limit 0.4), p99 3.71 (limit 4.0)
- **Gate verdicts:** [crit-eval.json](evidence/crit-eval.json) holds the verdict and figures of every gate, under `status.gates`
- **Generality:** held-out decode +0.5% against candidate-0014 of the same run over 12 paired rounds (lowest: Rust, -5.1%)
- **Functional:** `crit run serve --check` passed the serving checks, crit smoke, a prompt that fills the context, step memory and memory returned at close
- **Speculative match:** drafted greedy replies equal plain greedy decoding token for token on the 2 cases compared
- **Concurrency:** 1, 2 and 4 clients, all 14 batched replies equal to the serial ones

---

## Limits

- Little quality margin: FP8 prompt attention on top of the re-encoded matrices and NVFP4 prompt rows uses 92.7% of the speed mode's drift budget on the worst path
- On crit 0.36.0 it loads and answers, but its attention kernel does not serve this model's 256-wide heads in FP8 and falls back to 16-bit: a 199,000-token prompt took 82 to 83 s there
- Held-out prompts decode slower than the suite: 139.9 tok/s
- A prompt that fills 200,000 tokens waits 51.2 s for its first token, against a 15 s floor
- Four clients reach 363.8 tok/s, 37% of their ceiling
- 1.84 GB of device memory stayed free at 200,000 tokens
- Serves the text path only; it takes no images
- Measured on crit's main before the 0.37.0 release; the release has every toolkit commit the engine was built on, and no Eval was run on the release itself
- Runs on crit 0.37.0; tested only on WSL2 Ubuntu 24.04 with torch 2.14.1+cu130, Triton 3.8.0 and the CUDA 13.1 toolkit, on one RTX 5090

---

## Build and chat

```sh
git clone https://github.com/crit-labs/crit-engines && git -C crit-engines checkout d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb
crit pull crit-labs/dflash2-fp8-prompt-attention
crit serve --engine crit-labs/dflash2-fp8-prompt-attention
```

- `engine/` is a plugin package: crit's plugin loader assembles it from `engine/configuration.json`, and crit's kernels compile at load
- crit pull fetches the checkpoint and the companion drafter, each at its pinned revision; the engine drafts from the drafter download
- Needs a Python environment with crit 0.37.0, torch 2.14.1+cu130 and Triton 3.8.0
- Check the checkpoint from a crit-hub checkout: `python -B tools/verify_model.py engines/crit-labs/dflash2-fp8-prompt-attention /path/to/checkpoint`
- Chat at `http://127.0.0.1:8000/v1` (OpenAI-compatible); thinking is off by default (`enable_thinking: false`)

---

## Benchmark your machine

```sh
crit pull crit-labs/dflash2-fp8-prompt-attention
crit bench crit-labs/dflash2-fp8-prompt-attention --data <a folder for crit Eval's data> --out result.json
crit hub report crit-labs/dflash2-fp8-prompt-attention result.json --hub <your crit-hub checkout> --by <your GitHub account>
```

- `crit bench` prepares crit Eval's data from the checkpoint `crit pull` installed, runs its speed suite (and quality
  where the data holds the reference's scores) and prints this card's stats beside yours
- `crit hub report` adds your result file under `evidence/` and to this card, as a reproduction of the GPU and model
  it measured or as a new result, for a pull request to crit-hub

---

## Credits

Credits and licenses are in [THIRD_PARTY.md](https://github.com/crit-labs/crit-engines/blob/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/dflash2-fp8-prompt-attention/THIRD_PARTY.md) and [LICENSES.txt](https://github.com/crit-labs/crit-engines/blob/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/dflash2-fp8-prompt-attention/LICENSES.txt), next to the source. The checkpoint and the drafter are under the Apache-2.0 license.
