<!-- Rendered by tools/card.py from card.yaml: edit card.yaml, then run python -B tools/card.py on this folder. -->

# one-loop-drafts-nvfp4

### rtx5090 · nemotron-labs-dory2.0-4b@BF16

> [!NOTE]
> **Contributed by** [crit-labs](https://github.com/crit-labs)

| Quality mode | Decode (sampled) | Decode (greedy) | Prefill | TTFT | Perplexity | Mean KL divergence | Context |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| speed (rows: decode repeatable, prompt repeatable) | **211.9 tok/s** | – | **17,435 tok/s** | **107 ms** | **+7.2% vs reference** | **0.092** | **200,000 tok** |

- **Measured with:** crit Eval (crit-eval-v0.10.5, decode sampled at the model's defaults) · [crit-eval.json](evidence/crit-eval.json)
- **Track:** open: any choice the protocol allows (a budget of its own, drafter, settings per case)
- **Quality mode:** speed: drift from the checkpoint the user selected traded for speed, judged by a wider budget of its own that only keeps out a broken engine, whatever format the checkpoint is stored in; the worst path uses 23.0% of its quality budget; rows: decode repeatable, prompt repeatable ([exactness](https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness))
- **Hardware:** Ubuntu 24.04.4 LTS (WSL); AMD Ryzen 5 9600 6-Core Processor (6/12 cores); 79 GiB RAM; NVIDIA GeForce RTX 5090 32 GiB, PCIe 4.0 x16 (GPU supports 5.0)
- **Further figures:** long-context decode 138.3 tok/s · held-out decode 172.7 tok/s
- **Throughput:** 182.2 tok/s at concurrency 1 · 302.5 tok/s at concurrency 2 · 370.6 tok/s at concurrency 4 (aggregate of the concurrent requests; crit Eval)
- **Requires:** WSL2 · sm_120a · 32 GB GPU memory · CUDA 13.1 · crit Core plugin package, crit 0.36.0, torch 2.14.1+cu130, Triton 3.8.0
- **Checkpoint** (`nemotron-labs-dory2.0-4b@BF16`): [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be) at `d6a003a0`
- **Source:** [crit-labs/crit-engines/one-loop-drafts-nvfp4 @ `73857b1c`](https://github.com/crit-labs/crit-engines/tree/73857b1ccda0fe715531117eb2acae351abaefed/one-loop-drafts-nvfp4)
- **Built:** 4.396 h · 6 candidates · 62.4M agent tokens · $52.34 API-equivalent · by Claude Code
- **License:** Apache-2.0

- A crit plugin package for Nemotron-Labs Dory 2.0 4B, a looped hybrid: an input block, a span of sublayers run four times over the same weights, and an output block, together 124 applications a token (56 delta-rule recurrences, 15 attentions without positions, 53 MLPs); every plugin is a copy of crit's library (the finished model plugin `dory2-model` over the models core `model-template`)
- Runs NVIDIA's BF16 checkpoint on one 32 GB GPU with its matrices re-encoded to NVFP4 as it loads, judged in crit Eval's `speed` quality mode with exactness relaxed
- The model drafts for itself: one loop instead of four, over the full model's states, two tokens a round (2.7 tokens a round sampled)
- Runs the 4 loops the checkpoint's config.json states; the model card recommends 2, which this engine does not run
- 200,000 tokens of context, FP8 KV rows; open track (the checkpoint has no draft layers of its own)

---

## Design

| Slot | Plugin and settings |
| --- | --- |
| Model | `dory2-model` over `model-template`: self-drafting at one loop (`mtp: true`, `width: 2`), 2,048-token prompt chunks captured as CUDA graphs; what the loop conditioning adds to a matrix is folded into each pass's own copy of it |
| Projections | `quantized-projections`: every matrix in NVFP4 (`trunk: nvfp4`, `head: nvfp4`), prompt rows W4A4 under a scale a row (`prompt: nvfp4`) |
| Recurrence | `householder-recurrence`: three delta-rule updates a token |
| KV cache and attention | `attention-state`: FP8 row pages (31,680 bytes a token); `partitioned-attention` |
| Norms and embeddings | `fused-norms`: the gate, the bias and the squared relu run in the norm's launch; `lookup-table-rows` |
| Drafting and sampling | `greedy-head-drafter`; `token-constraints` in Core's native sampler |

---

## Measured

![Decode by context](charts/decode-by-context.svg)

| Measurement | Value |
| :--- | ---: |
| Decode, sampled (temperature 1.0, top-p 0.95) | 211.9 tok/s |
| Decode, greedy | 216.5 tok/s |
| Tokens per decode round, sampled | 2.7 |
| Prefill | 17,435 tok/s, 13% of its ceiling |
| Time to first token | 107 ms |
| Whole requests, end to end | 182.5 tok/s |
| Held-out prompts, decode | 172.7 tok/s |
| Long context, decode | 138.3 tok/s |
| Long context, first token | 10.8 s |
| Follow-up turn, first token | 63 ms |
| Perplexity vs reference, worst path | +7.2% (long-1024/served) |
| KL divergence, worst path | mean 0.092, p99 0.90 (conversations/prompt) |
| Top-1 agreement, lowest | 78.9% (long-4096/prompt) |
| Quality budget used | 23% (conversations/prompt) |
| Quality budget | PPL ×1.4, KLD mean 0.4, p99 4.0 |
| Verify pass | 12.6 ms, against 5.1 ms of reads (40%) |
| Draft step | 0.04 ms, against 1.40 ms of reads |
| Context | 200,000 tokens |
| VRAM free at the full context | 13.42 GB |
| Load time | 21.1 s |

| Speed case | Prompt tokens | Decode, sampled | Decode, greedy | Tokens per round | First token |
| :--- | ---: | ---: | ---: | ---: | ---: |
| chat | 92 | 188.8 tok/s | 175.8 tok/s | 2.5 | 47 ms |
| code | 103 | 208.9 tok/s | 229.2 tok/s | 2.7 | 46 ms |
| math | 214 | 221.1 tok/s | 226.5 tok/s | 2.7 | 40 ms |
| tool-call | 2,085 | 243.7 tok/s | 231.1 tok/s | 2.9 | 158 ms |
| long-summary | 3,584 | 184.6 tok/s | 209.3 tok/s | 2.5 | 204 ms |
| agent-long | 14,336 | 230.6 tok/s | 233.1 tok/s | 2.9 | 783 ms |

| Context | Decode | First token | Prefill | Tokens per round |
| :--- | ---: | ---: | ---: | ---: |
| 32,768 | 182.9 tok/s | 2.3 s | 13,695 tok/s | 2.5 |
| 200,000 | 104.6 tok/s | 50.1 s | 3,986 tok/s | 2.5 |

- crit Eval (crit-eval-v0.10.5) of sealed candidate-0006 of run-20261227T174329Z-bda050d2, certified, at 200,000 tokens of context
- Decode is sampled at the model's generation_config (temperature 1.0, top_p 0.95): a drafted round takes 12 to 13 ms and yields 2.7 tokens; a plain pass has a 5.06 ms bandwidth floor
- By case: tool calls 244, long agent prompts 231, math 221, code 209, chat 189 and long summaries 185 tok/s
- Long context: 183 tok/s at 32,768 tokens and 105 tok/s at 200,000; first token after 2.3 s and 50 s there
- A follow-up turn's first token after 63 ms from the prompt cache
- Against the run's first candidate, measured in an ablation (FP8 matrices, no drafting): decode +75% (121 to 212 tok/s), prefill +53% (11,400 to 17,435 tok/s)
- Measured and left out: an FP8 copy of the matrices for prompts (7 GB more memory, 13% less prefill), one or three drafts a round (230 and 229 tok/s against 235 on eight chat prompts), swept kernel knobs (under 1%)

![Decode by workload](charts/decode-by-workload.svg)

---

## Checks

- **Gates:** the certified Eval passed coverage, repeatable, request history, prompt cache, quality (23% of the drift budget), sampling, capacity at 200,000 tokens, retrieval, lower context, concurrency and host quiet; generality is unmeasured (no baseline measured the held-out prompts)
- **Reference:** the model plugin agrees with a PyTorch port of vLLM's implementation over 8,192 tokens and on tiny random checkpoints in two layouts
- **Installed:** the engine as `crit pull` installs it from this card, served by `crit serve --engine` on NVIDIA's unchanged files, passed a certified crit Eval on 2026-12-28 with the same quality: 223.7 tok/s decode, 19,891 tok/s prefill, 97 ms first token (lower context and generality unmeasured there)
- **Checkpoint:** the run's config.json held one entry more than NVIDIA's (`auto_map`, which lets crit Eval load the reference port); the weights and tokenizer are NVIDIA's files
- **Functional:** `crit run serve --check` passed the plugin tests, the serving checks and crit smoke
- **Speculative match:** drafted greedy replies equal plain greedy decoding token for token in the Eval's two cases
- **Concurrency:** 1, 2 and 4 clients, every compared reply equal to the serial one
- **Switching:** a served candidate switch, this engine to another candidate and back, returned the same greedy reply

---

## Limits

- A prompt that fills 200,000 tokens gets its first token after about 50 s
- Quality mode speed: NVFP4 weights and W4A4 prompt rows change the model's arithmetic; perplexity over prompt positions is up to 10% above the reference's (reported, not judged)
- Held-out decode is 173 tok/s, slowest in Korean (121) and Russian (135)
- No other engine was measured beside it
- Text only, as the model is
- Needs crit 0.36.0: the Dory 2.0 model plugin's kernels are new after crit 0.35.0; tested only on WSL2 Ubuntu 24.04 with torch 2.14.1+cu130, Triton 3.8.0 and the CUDA 13.1 toolkit, on one RTX 5090

---

## Build and chat

```sh
git clone https://github.com/crit-labs/crit-engines && git -C crit-engines checkout 73857b1ccda0fe715531117eb2acae351abaefed
crit pull crit-labs/one-loop-drafts-nvfp4
crit serve --engine crit-labs/one-loop-drafts-nvfp4
```

- `engine/` is a plugin package: crit's plugin loader assembles it from `engine/configuration.json`, and crit's kernels compile at load
- Needs a Python environment with crit 0.36.0, torch 2.14.1+cu130 and Triton 3.8.0
- Check the checkpoint from a crit-hub checkout: `python -B tools/verify_model.py engines/crit-labs/one-loop-drafts-nvfp4 /path/to/checkpoint`
- Chat at `http://127.0.0.1:8000/v1` (OpenAI-compatible)

---

## Benchmark your machine

```sh
crit pull crit-labs/one-loop-drafts-nvfp4
crit bench crit-labs/one-loop-drafts-nvfp4 --data <a folder for crit Eval's data> --out result.json
crit hub report crit-labs/one-loop-drafts-nvfp4 result.json --hub <your crit-hub checkout> --by <your GitHub account>
```

- `crit bench` prepares crit Eval's data from the checkpoint `crit pull` installed, runs its speed suite (and quality
  where the data holds the reference's scores) and prints this card's stats beside yours
- `crit hub report` adds your result file under `evidence/` and to this card, as a reproduction of the GPU and model
  it measured or as a new result, for a pull request to crit-hub

---

## Credits

Credits and licenses are in [THIRD_PARTY.md](https://github.com/crit-labs/crit-engines/blob/73857b1ccda0fe715531117eb2acae351abaefed/one-loop-drafts-nvfp4/THIRD_PARTY.md) and [LICENSES.txt](https://github.com/crit-labs/crit-engines/blob/73857b1ccda0fe715531117eb2acae351abaefed/one-loop-drafts-nvfp4/LICENSES.txt), next to the source. The checkpoint is under the OpenMDW-1.1 license.
