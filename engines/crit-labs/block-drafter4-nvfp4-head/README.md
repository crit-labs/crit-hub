<!-- Rendered by tools/card.py from card.yaml: edit card.yaml, then run python -B tools/card.py on this folder. -->

# block-drafter4-nvfp4-head

### rtx5090 · inkling-2-mini@NVFP4

> [!NOTE]
> **Contributed by** [crit-labs](https://github.com/crit-labs)

| Quality mode | Decode (sampled) | Prefill | TTFT | Perplexity | Mean KL divergence | Context |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| speed (rows: decode repeatable, prompt repeatable) | **260.1 tok/s** | **8,207 tok/s** | **135 ms** | **+30.5% vs reference** | **0.11** | **200,000 tok** |

- **Measured with:** crit Eval (crit-eval-v0.10.6, decode sampled at the model's defaults) · [crit-eval.json](evidence/crit-eval.json)
- **Track:** open: any choice the protocol allows (a budget of its own, drafter, settings per case)
- **Quality mode:** speed: drift from the checkpoint the user selected traded for speed, judged by a wider budget of its own that only keeps out a broken engine, whatever format the checkpoint is stored in; the worst path uses 76.3% of its quality budget; rows: decode repeatable, prompt repeatable ([exactness](https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness))
- **Hardware:** Ubuntu 24.04.4 LTS (WSL); AMD Ryzen 5 9600 6-Core Processor (6/12 cores); 79 GiB RAM; NVIDIA GeForce RTX 5090 32 GiB, PCIe 4.0 x16 (GPU supports 5.0)
- **Further figures:** long-context decode 218.4 tok/s · held-out decode 235.6 tok/s
- **Throughput:** 225.9 tok/s at concurrency 1 · 315.6 tok/s at concurrency 2 · 369.4 tok/s at concurrency 4 (aggregate of the concurrent requests; crit Eval)
- **Requires:** WSL2 · sm_120a · 32 GB GPU memory · CUDA 13.1 · crit Core plugin package, crit 0.37.0, torch 2.14.1+cu130, Triton 3.8.0
- **Checkpoint** (`inkling-2-mini@NVFP4`): [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7) at `ed40e7da`
- **Source:** [crit-labs/crit-engines/block-drafter4-nvfp4-head @ `d7e2b13f`](https://github.com/crit-labs/crit-engines/tree/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/block-drafter4-nvfp4-head)
- **License:** Apache-2.0

- A crit plugin package for Inkling-2-Mini, a looped mixture-of-experts model whose middle layers run three times with the same weights; every plugin is a copy of crit's library (model plugin `inkling2-loop-model` over the models core `model-template`)
- Runs the official checkpoint (NVFP4 experts in layers 0 to 19, MXFP8 in 20 to 23) on one 32 GB GPU with every expert on the device, judged in crit Eval's `speed` quality mode with exactness relaxed
- Drafts 4 tokens a round with the checkpoint's own block drafter (`mtp.safetensors`)
- 200,000 tokens of context, up to 4 requests at once
- Open track only because the drafter's matrices, held in another format than stored, read 0.74 GB a draft step against the checkpoint's 0.64 GB; the quality budget is the `speed` mode's own
- Replaces `block-drafter-fp4-experts` for this model and GPU, whose Eval on crit-eval-v0.8.1 gave 196.7 tok/s sampled decode, 8,036 tok/s prefill and a 141 ms first token, under a wider quality budget of its own; that engine needs crit 0.23.0 and does not run on today's crit

---

## Design

| Slot | Plugin and settings |
| --- | --- |
| Model | `inkling2-loop-model` over `model-template`: the block drafter as the draft head (`mtp: true`), a fixed width of 4 (`width: 4`) |
| Experts | `grouped-experts` on the stored NVFP4 and MXFP8 experts; `expert-tensors`; `topk-router`: sigmoid scores before selection, renormalized, scaled by 8 |
| Projections | `quantized-projections`: the 16-bit attention projections and gates in FP8, the router, shared gate, index matrices and attention output kept as stored (`trunk_keep: router,shared_gate,index_qk,o`), the head in NVFP4 (`head: nvfp4`) |
| KV cache and attention | `attention-state`; `softmax-attention` |
| Recurrence and norms | `sequential-recurrence`, elastic; `fused-norms` |
| Embeddings and placement | `lookup-table-rows`; `device-placement` |
| Drafting and sampling | `greedy-head-drafter`; `token-constraints` in Core's native sampler |
| Kernel tuning | `engine/tuning/`: tables swept on the RTX 5090 for grouped-experts, mma-rows, fp8-block-rows and row-ops (`kernel_tuning: tuning`) |

---

## Measured

![Decode by context](charts/decode-by-context.svg)

| Measurement | Value |
| :--- | ---: |
| Decode, sampled (temperature 1.0) | 260.1 tok/s |
| Tokens per decode round, sampled | 2.7 |
| Prefill | 8,207 tok/s, 3% of its ceiling |
| Time to first token | 135 ms |
| Whole requests, end to end | 219.7 tok/s |
| Held-out prompts, decode | 235.6 tok/s |
| Long context, decode | 218.4 tok/s |
| Long context, first token | 13.5 s |
| Follow-up turn, first token | 64 ms |
| Perplexity vs reference, worst path | +30.5% (long-1024/served) |
| KL divergence, worst path | mean 0.112, p99 2.99 (long-1024/served) |
| Top-1 agreement, lowest | 85.4% (long-4096/prompt) |
| Quality budget used | 76% (long-1024/served) |
| Quality budget | PPL ×1.4, KLD mean 0.4, p99 4.0 |
| Verify pass | 10.1 ms, against 2.8 ms of reads (27%) |
| Draft step | 0.03 ms, against 0.48 ms of reads |
| Held-out prompts against the baseline engine (generality) | passed: held-out decode +1.3% against candidate-0003 over 12 paired rounds; nothing slower beyond its tolerance and the noise (lowest: hi -1.4%) |
| Context | 200,000 tokens |
| VRAM free at the full context | 3.26 GB |
| Engine start | 18.4 s, cold (built its kernels or plugin files) (plugins 7.5 s, warm 2.2 s, inkling2-loop-model 6.7 s, grouped-experts 0.2 s) |

| Speed case | Prompt tokens | Decode, sampled | Tokens per round | First token |
| :--- | ---: | ---: | ---: | ---: |
| chat | 95 | 243.8 tok/s | 2.5 | 69 ms |
| code | 111 | 276.0 tok/s | 2.8 | 69 ms |
| math | 209 | 241.8 tok/s | 2.4 | 80 ms |
| tool-call | 2,268 | 270.8 tok/s | 2.8 | 302 ms |
| long-summary | 3,584 | 270.4 tok/s | 2.8 | 433 ms |

| Context | Decode, sampled | First token | Prefill | Tokens per round |
| :--- | ---: | ---: | ---: | ---: |
| 32,768 | 280.9 tok/s | 4.3 s | 7,559 tok/s | 3.2 |
| 200,000 | 169.9 tok/s | 42.6 s | 4,690 tok/s | 2.8 |

- crit Eval (crit-eval-v0.10.6), certified, of sealed candidate-0006 of run-20261231T004740Z-9182493b, at 200,000 tokens of context; measured in the crit run, not on an engine installed by `crit pull`
- Decode is sampled at the model's generation_config (temperature 1.0): 260.1 tok/s, 38% of the limit Eval prices for this drafter
- Partial speed suite: the agent-long case renders to 15,909 tokens under this model's chat template and the case holds 14,336, so decode, prefill and first token cover the other five cases and do not compare with a result over all six
- By case: code 276, tool-call 271, long-summary 270, chat 244, math 242 tok/s
- Long context: 280.9 tok/s at 32K and 169.9 tok/s at 200K; a prompt that fills 200,000 tokens reaches its first token in 42.6 s, a 32,768-token one in 4.3 s
- Ablation over three seeds: 249.1 tok/s with drafts, 169.1 without

![Decode by workload](charts/decode-by-workload.svg)

---

## Checks

- **Gates:** the certified Eval passed all 12: coverage (5 of 5 cases the template allows), repeatable, request history, prompt cache, quality (76% of the drift budget), sampling, capacity at 200,000 tokens, retrieval at 4K, 32K and 200K, lower context, concurrency, host quiet and generality
- **Generality:** held-out decode +1.3% against candidate-0003 of the same run over 12 paired rounds
- **Closed track:** the quality budget and the single engine load passed; the drafter check did not (above)
- **Functional:** `crit run serve --check` passed with a prompt at the full 200,000 tokens
- **Concurrency:** 1, 2 and 4 clients, all 14 batched replies equal to the serial ones

---

## Limits

- The model is sensitive to rounding: the checkpoint run in plain 16-bit uses 134% of the drift budget on one path, this engine 76% on its worst one, 46% to 174% over resamples of a text of 182 to 256 tokens
- Held-out prompts decode at 235.6 tok/s
- Prefill runs at 3% of its compute ceiling: the experts carry no input scales, so prompts multiply 16-bit activations
- crit Eval does not parse the model's tool-call format, so tool calling was not judged and the tool-call case is measured as text
- Serves the text path only; it takes no images
- Measured on crit's main before the 0.37.0 release; the release has every toolkit commit the engine was built on, and no Eval was run on the release itself
- Runs on crit 0.37.0; tested only on WSL2 Ubuntu 24.04 with torch 2.14.1+cu130, Triton 3.8.0 and the CUDA 13.1 toolkit, on one RTX 5090

---

## Build and chat

```sh
git clone https://github.com/crit-labs/crit-engines && git -C crit-engines checkout d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb
crit pull crit-labs/block-drafter4-nvfp4-head
crit serve --engine crit-labs/block-drafter4-nvfp4-head
```

- `engine/` is a plugin package: crit's plugin loader assembles it from `engine/configuration.json`, and crit's kernels compile at load
- Needs a Python environment with crit 0.37.0, torch 2.14.1+cu130 and Triton 3.8.0
- Check the checkpoint from a crit-hub checkout: `python -B tools/verify_model.py engines/crit-labs/block-drafter4-nvfp4-head /path/to/checkpoint`
- Chat at `http://127.0.0.1:8000/v1` (OpenAI-compatible)

---

## Benchmark your machine

```sh
crit pull crit-labs/block-drafter4-nvfp4-head
crit bench crit-labs/block-drafter4-nvfp4-head --data <a folder for crit Eval's data> --out result.json
crit hub report crit-labs/block-drafter4-nvfp4-head result.json --hub <your crit-hub checkout> --by <your GitHub account>
```

- `crit bench` prepares crit Eval's data from the checkpoint `crit pull` installed, runs its speed suite (and quality
  where the data holds the reference's scores) and prints this card's stats beside yours
- `crit hub report` adds your result file under `evidence/` and to this card, as a reproduction of the GPU and model
  it measured or as a new result, for a pull request to crit-hub

---

## Credits

Credits and licenses are in [THIRD_PARTY.md](https://github.com/crit-labs/crit-engines/blob/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/block-drafter4-nvfp4-head/THIRD_PARTY.md) and [LICENSES.txt](https://github.com/crit-labs/crit-engines/blob/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/block-drafter4-nvfp4-head/LICENSES.txt), next to the source. The checkpoint is under the Apache-2.0 license.
