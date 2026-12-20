<!-- Rendered by tools/card.py from card.yaml: edit card.yaml, then run python -B tools/card.py on this folder. -->

# dflash2-relaxed-prompt-rows

### rtx5090 · muse-glimmer-1.5-30b@NVFP4

> [!NOTE]
> **Contributed by** [crit-labs](https://github.com/crit-labs)

| Quality mode | Decode (sampled) | Decode (greedy) | Prefill | TTFT | Perplexity | Mean KL divergence | Context |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| speed (rows: decode row-exact, prompt repeatable) | **364.8 tok/s** | **391.0 tok/s** | **7,923 tok/s** | **217 ms** | **+1.4% vs reference** | **0.21** | **200,000 tok** |

- **Measured with:** crit Eval (crit-eval-v0.10.2, decode sampled at the model's defaults) · [crit-eval.json](evidence/crit-eval.json)
- **Track:** open: any choice the protocol allows (a budget of its own, drafter, settings per case)
- **Quality mode:** speed: drift from the checkpoint the user selected traded for speed, judged by a wider budget of its own that only keeps out a broken engine, whatever format the checkpoint is stored in; the worst path uses 70.5% of its quality budget; rows: decode row-exact, prompt repeatable ([exactness](https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness))
- **Hardware:** Ubuntu 24.04.4 LTS (WSL); AMD Ryzen 5 9600 6-Core Processor (6/12 cores); 79 GiB RAM; NVIDIA GeForce RTX 5090 32 GiB, PCIe 4.0 x16 (GPU supports 5.0)
- **Further figures:** long-context decode 145.9 tok/s · held-out decode 380.6 tok/s
- **Throughput:** 263.5 tok/s at concurrency 1 · 254.1 tok/s at concurrency 2 · 280.4 tok/s at concurrency 4 (aggregate of the concurrent requests; crit Eval)
- **Requires:** WSL2 · sm_120a · 32 GB GPU memory · CUDA 13.1 · crit Core plugin package, crit 0.32.0, torch 2.14.1+cu130, Triton 3.8.0
- **Checkpoint** (`muse-glimmer-1.5-30b@NVFP4`): [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/tree/10be8b0abc62ea899ac715f7d9ad29517b203604) at `10be8b0a`
- **Download** (drafter): [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43), about 1.9 GB: Meta's DFlash 2 companion drafter for this checkpoint, the engine's draft head
- **Source:** [crit-labs/crit-engines/dflash2-relaxed-prompt-rows @ `79bd71f1`](https://github.com/crit-labs/crit-engines/tree/79bd71f1ccd3fd31a4ccb97951fe46ab33c3a47c/dflash2-relaxed-prompt-rows)
- **Built:** 8.199 h · 13 candidates · 94.9M agent tokens · $28.77 API-equivalent · by Claude Code
- **License:** Apache-2.0

- A crit plugin package for Muse Glimmer 1.5 30B, a dense 52-layer decoder with sliding-window and global (NoPE) attention layers and gated attention; every plugin is a copy of crit's library (the finished model plugin `muse-glimmer-model` over the models core `model-template`)
- Runs Meta's NVFP4 checkpoint as stored (MLP W4A4, attention projections, embedding and head W4A16) on one 32 GB GPU, judged in crit Eval's `speed` quality mode with exactness relaxed
- Drafts with Meta's DFlash 2 companion drafter (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, 5 layers, stored in W4A16 NVFP4), a block of 15 drafts a pass, verified in Core's captured rounds (6.2 tokens a round sampled)
- Prompt rows on their fastest repeatable paths: native FP4 GEMMs for the W4A4 MLP, FP8 rows for the weight-only matrices, the prefill attention reader; decode rows on mma-rows tiles swept for the model's shapes
- 200,000 tokens of context, FP8 KV rows; open track (the drafter is a companion, not the checkpoint's own draft layers)

---

## Design

| Slot | Plugin and settings |
| --- | --- |
| Model | `muse-glimmer-model` over `model-template`: the companion drafter as the draft head (`draft_folder`, the drafter download crit pull fetches), a fixed width of 15 (`width: 15`), prompt chunks of 1,024 tokens (`prefill_chunk: 1024`) captured as CUDA graphs (`prompt_buckets: 64,128,256,512,1024`), FP8 KV rows (`kv: fp8:row`) |
| Projections | `quantized-projections`: the stored NVFP4 matrices, the W4A4 MLP's prompt rows on the native FP4 GEMM, the weight-only matrices' prompt rows in FP8 (`prompt: fp8`), decode and verify rows on mma-rows' 16-row tiles |
| KV cache and attention | `attention-state`: FP8 row pages (6,864 bytes a token); `softmax-attention`: the split-KV reader for window rows (`reader: split`) with 512 MiB of partials a launch (`workspace_mib: 512`), the prefill reader for prompt rows |
| Norms and embeddings | `fused-norms`; `lookup-table-rows` |
| Drafting and sampling | `hidden-state-drafters` (DFlash 2) and `chain-verifier`; `token-constraints` in Core's native sampler (`draw: race`) |
| Kernel tuning | `engine/tuning/mma-rows.json`: the mma-rows table from `crit kernels sweep mma-rows` on the RTX 5090 for the model's ten matrix shapes (`kernel_tuning: tuning`) |

---

## Measured

![Decode by context](charts/decode-by-context.svg)

| Measurement | Value |
| :--- | ---: |
| Decode, sampled (temperature 1.0, top-p 0.95, top-k 64) | 364.8 tok/s |
| Decode, greedy | 391.0 tok/s |
| Tokens per decode round, sampled | 6.2 |
| Prefill | 7,923 tok/s, 22% of its ceiling |
| Time to first token | 217 ms |
| Whole requests, end to end | 253.4 tok/s |
| Held-out prompts, decode | 380.6 tok/s |
| Long context, decode | 145.9 tok/s |
| Long context, first token | 16.3 s |
| Follow-up turn, first token | 79 ms |
| Perplexity vs reference, worst path | +1.4% (conversations/served) |
| KL divergence, worst path | mean 0.206, p99 4.37 (long-32768/prompt) |
| Top-1 agreement, lowest | 83.8% (conversations/prompt) |
| Quality budget used | 70% (long-32768/prompt) |
| Quality budget | PPL ×1.4, KLD mean 0.4, p99 4.0 |
| Verify pass | 17.4 ms, against 10.7 ms of reads (62%) |
| Draft step | 0.00 ms, against 1.23 ms of reads |
| Context | 200,000 tokens |
| VRAM free at the full context | 5.22 GB |
| Load time | 801 ms |

| Speed case | Prompt tokens | Decode, sampled | Decode, greedy | Tokens per round | First token |
| :--- | ---: | ---: | ---: | ---: | ---: |
| chat | 211 | 261.7 tok/s | 320.3 tok/s | 4.4 | 72 ms |
| code | 227 | 415.4 tok/s | 379.3 tok/s | 6.9 | 70 ms |
| math | 323 | 835.8 tok/s | 881.7 tok/s | 13.5 | 93 ms |
| tool-call | 2,360 | 474.4 tok/s | 467.2 tok/s | 8.0 | 321 ms |
| long-summary | 3,584 | 260.6 tok/s | 261.7 tok/s | 4.6 | 442 ms |
| agent-long | 14,336 | 209.8 tok/s | 273.0 tok/s | 3.9 | 1.8 s |

| Context | Decode | First token | Prefill | Tokens per round |
| :--- | ---: | ---: | ---: | ---: |
| 32,768 | 166.0 tok/s | 4.3 s | 6,506 tok/s | 3.5 |
| 200,000 | 128.3 tok/s | 62.3 s | 3,208 tok/s | 3.3 |

- crit Eval (crit-eval-v0.10.2, `--certify`) of the engine as installed by `crit pull` from this card and served by `crit serve --engine`, at 200,000 tokens of context: 364.8 tok/s sampled decode, 7,923 tok/s prefill, a 217 ms first token; the drafter loads from the card's drafter download
- The run's own certified Eval of sealed candidate-0013 of run-20261219T183904Z-9f724618 measured the figures below; it is not the card's evidence because its generality gate failed (see Checks)
- Decode is sampled at the model's generation_config (temperature 1.0, top_p 0.95, top_k 64): 376 tok/s at 6.2 tokens a round (greedy 404 tok/s); a model pass takes 16.25 ms against a 10.74 ms bandwidth floor
- Prefill 8,113 tok/s and a 207 ms geometric-mean first token (chat 62 ms, code 62 ms, agent-long 1.9 s); a follow-up turn's first token after 69 ms from the prompt cache
- By case: math and tool calls decode at 860 and 488 tok/s sampled (13.5 and 8.0 tokens a round), chat and long summaries at 270 and 269 (4.4 and 4.6)
- Long context: 202 tok/s at 32K, 140 tok/s at 200K; a prompt that fills 200,000 tokens reaches its first token in 56 s
- Against the run's first Eval-measured candidate (strict exactness, library plugins): decode +57% (240 to 376 tok/s), prefill +126% (3,592 to 8,113 tok/s), first token -53% (441 to 207 ms)
- What carried it: mma-rows tuned for the model's shapes (the verify round from 22.3 to 17.7 ms), captured prompt chunks (short prompts 2x), the split-KV reader (prefill +31%), then relaxed prompt rows (prefill +40%, a 200,000-token first token from 94 to 57 s) and a larger split-reader workspace (the slowest 200K-deep prompt step from 0.67 to 0.45 s)
- Measured and left out: INT8 prompt attention (long-context first tokens 43% slower), 2,048-token prompt chunks (a step at 200K depth took 1.3 s, over crit serve's 1 s cancel bound), 4,096-token eager chunks (-30% prefill), FP16-accumulated prompt GEMMs and 8-row decode calls (both failed crit smoke), width 11 (-9% decode)

![Decode by workload](charts/decode-by-workload.svg)

---

## Checks

- **Gates:** the card's Eval passed coverage, repeatable, request history, prompt cache, quality (70.5% of the drift budget), sampling, capacity at 200,000 tokens, retrieval, concurrency and host quiet; lower context and generality are unmeasured on an installed engine without a baseline
- **Certified Eval:** the run's certified Eval passed coverage, repeatable, request history, prompt cache, quality (70.5% of the drift budget), sampling, capacity at 200,000 tokens, retrieval at 4K, 32K and 200K, lower context, concurrency and host quiet
- **Generality:** that Eval's generality gate failed against candidate-0010 of the same run, whose decode rows are the same: one held-out set (SQL) drew a reply that decoded at 3.8 tokens a round against 12.8, while held-out decode overall moved 2.1%
- **Functional:** `crit run serve --check` passed the plugin tests, the serving checks, crit smoke at 200,000 and 49,152 tokens, a 200,000-token prompt with every step under 0.5 s, step memory and memory returned at close
- **Speculative match:** drafted greedy replies equal plain greedy decoding token for token
- **Concurrency:** 1, 2 and 4 clients, every reply equal to the serial one
- **Switching:** a served candidate switch, this engine to another candidate and back, returned the same greedy reply

---

## Limits

- Quality mode speed with exactness relaxed: prompt rows round apart from decode rows; the worst path (a 32,768-token prompt) uses 70.5% of the drift budget
- Prefill runs at 22% of its compute ceiling: the prompt matmul takes about 103 us a token
- A prompt that fills 200,000 tokens gets its first token after about 56 s
- Four clients reach 330 tok/s, about one client's aggregate: drafted rounds run one request at a time
- The model's tool-call format is one crit Eval does not parse, so tool-call speed is measured as text
- Needs crit 0.32.0: a companion drafter stored in W4A16 NVFP4, and an installed engine's drafter download as its draft folder, are new in it; tested only on WSL2 Ubuntu 24.04 with torch 2.14.1+cu130, Triton 3.8.0 and the CUDA 13.1 toolkit, on one RTX 5090

---

## Build and chat

```sh
git clone https://github.com/crit-labs/crit-engines && git -C crit-engines checkout 79bd71f1ccd3fd31a4ccb97951fe46ab33c3a47c
crit pull crit-labs/dflash2-relaxed-prompt-rows
crit serve --engine crit-labs/dflash2-relaxed-prompt-rows
```

- `engine/` is a plugin package: crit's plugin loader assembles it from `engine/configuration.json`; `engine/compiled/` carries its kernels compiled for the RTX 5090, and other machines compile their own at load
- crit pull fetches the checkpoint and the companion drafter, each at its pinned revision; the engine drafts from the drafter download
- Needs a Python environment with crit 0.32.0, torch 2.14.1+cu130 and Triton 3.8.0
- Check the checkpoint from a crit-hub checkout: `python -B tools/verify_model.py engines/crit-labs/dflash2-relaxed-prompt-rows /path/to/checkpoint`
- Chat at `http://127.0.0.1:8000/v1` (OpenAI-compatible); the model reasons before it answers

---

## Benchmark your machine

```sh
crit pull crit-labs/dflash2-relaxed-prompt-rows
crit bench crit-labs/dflash2-relaxed-prompt-rows --data <a folder for crit Eval's data> --out result.json
crit hub report crit-labs/dflash2-relaxed-prompt-rows result.json --hub <your crit-hub checkout> --by <your GitHub account>
```

- `crit bench` prepares crit Eval's data from the checkpoint `crit pull` installed, runs its speed suite (and quality
  where the data holds the reference's scores) and prints this card's stats beside yours
- `crit hub report` adds your result file under `evidence/` and to this card, as a reproduction of the GPU and model
  it measured or as a new result, for a pull request to crit-hub

---

## Credits

Credits and licenses are in [THIRD_PARTY.md](https://github.com/crit-labs/crit-engines/blob/79bd71f1ccd3fd31a4ccb97951fe46ab33c3a47c/dflash2-relaxed-prompt-rows/THIRD_PARTY.md) and [LICENSES.txt](https://github.com/crit-labs/crit-engines/blob/79bd71f1ccd3fd31a4ccb97951fe46ab33c3a47c/dflash2-relaxed-prompt-rows/LICENSES.txt), next to the source. The checkpoint and its drafter are under the Apache-2.0 license.
