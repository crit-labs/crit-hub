<!-- Rendered by tools/card.py from card.yaml: edit card.yaml, then run python -B tools/card.py on this folder. -->

# mtp3-grouped-experts

### rtx5090 · qwen4-35b-a3b@NVFP4

> [!NOTE]
> **Contributed by** [crit-labs](https://github.com/crit-labs)

| Quality mode | Decode (sampled) | Prefill | TTFT | Perplexity | Mean KL divergence | Context |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| speed (rows: decode repeatable, prompt repeatable) | **568.4 tok/s** | **24,206 tok/s** | **85 ms** | **+3.9% vs reference** | **0.48** | **200,000 tok** |

- **Measured with:** crit Eval (crit-eval-v0.10.7, decode sampled at the model's defaults) · [crit-eval.json](evidence/crit-eval.json)
- **Track:** closed: either quality mode at its protocol budget, one configuration for every workload, and the checkpoint's own draft layers as its only drafter
- **Quality mode:** speed: drift from the checkpoint the user selected traded for speed, judged by a wider budget of its own that only keeps out a broken engine, whatever format the checkpoint is stored in; the worst path uses 61.6% of its quality budget; rows: decode repeatable, prompt repeatable ([exactness](https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness))
- **Hardware:** Ubuntu 24.04.4 LTS (WSL); AMD Ryzen 5 9600 6-Core Processor (6/12 cores); 79 GiB RAM; NVIDIA GeForce RTX 5090 32 GiB, PCIe 4.0 x16 (GPU supports 5.0)
- **Further figures:** long-context decode 533.4 tok/s · held-out decode 433.9 tok/s
- **Throughput:** 472.7 tok/s at concurrency 1 · 675.9 tok/s at concurrency 2 · 805.6 tok/s at concurrency 4 (aggregate of the concurrent requests; crit Eval)
- **Requires:** WSL2 · sm_120a · 32 GB GPU memory · CUDA 13.1 · crit Core plugin package, crit 0.37.0, torch 2.14.1+cu130, Triton 3.8.0
- **Checkpoint** (`qwen4-35b-a3b@NVFP4`): [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53) at `b5e5f103`
- **Source:** [crit-labs/crit-engines/mtp3-grouped-experts @ `d7e2b13f`](https://github.com/crit-labs/crit-engines/tree/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/mtp3-grouped-experts)
- **License:** Apache-2.0

- A crit plugin package for Qwen4-35B-A3B, a hybrid mixture-of-experts model with gated delta-rule and gated sparse attention layers; every plugin is a copy of crit's library (model plugin `qwen4-exp-model` over the models core `model-template`)
- Runs RadixArk's NVFP4 checkpoint on one 32 GB GPU with every expert on the device, judged in crit Eval's `speed` quality mode with exactness relaxed
- Drafts 3 tokens a round with the checkpoint's own MTP layer (3.2 tokens a round sampled)
- 200,000 tokens of context, up to 4 requests at once; closed track
- Replaces `mtp-rate-captured-2k-chunks` for this model and GPU, whose Eval on crit-eval-v0.10.0 gave 439.8 tok/s sampled decode, 9,680 tok/s prefill and a 161 ms first token

---

## Design

| Slot | Plugin and settings |
| --- | --- |
| Model | `qwen4-exp-model` over `model-template`: the MTP layer as the device draft head (`mtp: true`), a fixed draft width of 3 (`width: 3`) |
| Experts | `grouped-experts` on the stored NVFP4 experts, all on the device; `expert-tensors`; `topk-router`: softmax scores before selection, renormalized |
| Projections | `quantized-projections`: the trunk in FP8, the head in NVFP4 |
| KV cache and attention | `attention-state`; `partitioned-attention` with 16 partitions (`sparse_partitions: 16`) |
| Recurrence and norms | `sequential-recurrence`; `fused-norms` |
| Embeddings and placement | `lookup-table-rows`: the n-gram table in host memory (`place: host`); `device-placement`: tables off the device (`off_device: tables.`) |
| Drafting and sampling | `greedy-head-drafter`; `token-constraints` in Core's native sampler |
| Kernel tuning | `engine/tuning/`: tables swept on the RTX 5090 for fp8-block-rows, fused-norms, recurrent-scans, paged-kv-attention and fixed-tile-gemm (`kernel_tuning: tuning`) |

---

## Measured

![Decode by context](charts/decode-by-context.svg)

| Measurement | Value |
| :--- | ---: |
| Decode, sampled (temperature 1.0, top-p 0.95, top-k 20) | 568.4 tok/s |
| Tokens per decode round, sampled | 3.2 |
| Prefill | 24,206 tok/s, 14% of its ceiling |
| Time to first token | 85 ms |
| Whole requests, end to end | 438.3 tok/s |
| Held-out prompts, decode | 433.9 tok/s |
| Long context, decode | 533.4 tok/s |
| Long context, first token | 3.8 s |
| Follow-up turn, first token | 62 ms |
| Perplexity vs reference, worst path | +3.9% (long-1024/served) |
| KL divergence, worst path | mean 0.485, p99 7.23 (long-32768/prompt) |
| Top-1 agreement, lowest | 79.9% (long-4096/prompt) |
| Quality budget used | 62% (conversations/prompt) |
| Quality budget | PPL ×1.4, KLD mean 0.4, p99 4.0 |
| Verify pass | 5.4 ms, against 3.6 ms of reads (66%) |
| Draft step | 0.06 ms, against 0.79 ms of reads |
| Held-out prompts against the baseline engine (generality) | not measured: no baseline package to measure beside the candidate (crit eval run --baseline-package DIR, crit run eval --baseline CANDIDATE) |
| Context | 200,000 tokens |
| VRAM free at the full context | 4.27 GB |
| Engine start | 23.5 s, cold (built its kernels or plugin files) (plugins 10.9 s, warm 3.1 s, qwen4-exp-model 9.5 s, grouped-experts 0.3 s) |

| Speed case | Prompt tokens | Decode, sampled | Tokens per round | First token |
| :--- | ---: | ---: | ---: | ---: |
| chat | 98 | 439.1 tok/s | 2.4 | 36 ms |
| code | 108 | 546.1 tok/s | 3.0 | 37 ms |
| math | 224 | 641.5 tok/s | 3.5 | 37 ms |
| tool-call | 1,948 | 659.7 tok/s | 3.8 | 86 ms |
| long-summary | 3,584 | 495.8 tok/s | 2.8 | 148 ms |
| agent-long | 14,336 | 670.6 tok/s | 4.0 | 559 ms |

| Context | Decode, sampled | First token | Prefill | Tokens per round |
| :--- | ---: | ---: | ---: | ---: |
| 32,768 | 551.9 tok/s | 1.3 s | 23,625 tok/s | 3.2 |
| 200,000 | 515.5 tok/s | 10.7 s | 18,676 tok/s | 3.2 |

- crit Eval (crit-eval-v0.10.7), certified, of sealed candidate-0008 of run-20261231T190123Z-af71a31a, at 200,000 tokens of context; measured in the crit run, not on an engine installed by `crit pull`
- Decode is sampled at the model's generation_config (temperature 1.0, top_p 0.95, top_k 20): 568.4 tok/s, 93% of the limit Eval prices for this drafter
- By case: agent-long 671, tool-call 660, math 641, code 546, long-summary 496, chat 439 tok/s
- Long context: 551.9 tok/s at 32K and 515.5 tok/s at 200K; a prompt that fills 200,000 tokens reaches its first token in 10.7 s, a 32,768-token one in 1.33 s
- Draft widths in a short bench of the run's first candidate: 480.5 tok/s at 3, 464 at 2, 426 at 4, 412 at 5

![Decode by workload](charts/decode-by-workload.svg)

---

## Checks

- **Gates:** the certified Eval passed the 11 gates it measured: coverage (6 of 6 speed cases), repeatable, request history, prompt cache, quality (61.6% of the drift budget), sampling, capacity at 200,000 tokens, retrieval at 4K, 32K and 200K, lower context, concurrency and host quiet
- **Generality:** not measured; the run had no earlier candidate with an Eval to compare with
- **Closed track:** the quality mode at its protocol budget, one engine load, and a draft step that reads no more than the checkpoint's own draft layer and head (1.17 GB)
- **Concurrency:** 1, 2 and 4 clients, all 21 batched replies equal to the serial ones
- **Switching:** a served switch to another candidate and back returned the same reply

---

## Limits

- Quality mode speed with exactness relaxed: the FP8 trunk and the NVFP4 head change the model's arithmetic; the worst path uses 61.6% of the drift budget
- Held-out prompts decode slower than the suite: 433.9 tok/s
- Prefill runs at 14% of its compute ceiling
- Holding the trunk in NVFP4 too decoded 2% faster in a short bench and used 136% of the drift budget, so it was left out
- The checkpoint's root tokenizer files have to be replaced by the repository's own `tokenizer-compat/` files (Build and chat)
- Serves the text path only; it takes no images
- Measured on crit's main before the 0.37.0 release; the release has every toolkit commit the engine was built on, and no Eval was run on the release itself
- Runs on crit 0.37.0; tested only on WSL2 Ubuntu 24.04 with torch 2.14.1+cu130, Triton 3.8.0 and the CUDA 13.1 toolkit, on one RTX 5090

---

## Build and chat

```sh
git clone https://github.com/crit-labs/crit-engines && git -C crit-engines checkout d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision b5e5f103d0413640b83981af5b9cb932fd0e6d53 --local-dir Qwen4-35B-A3B-NVFP4
mv Qwen4-35B-A3B-NVFP4/tokenizer_config.json Qwen4-35B-A3B-NVFP4/tokenizer_config.remote-code.json
cp Qwen4-35B-A3B-NVFP4/tokenizer-compat/* Qwen4-35B-A3B-NVFP4/
crit pull crit-labs/mtp3-grouped-experts --model Qwen4-35B-A3B-NVFP4
crit serve --engine crit-labs/mtp3-grouped-experts
```

- `engine/` is a plugin package: crit's plugin loader assembles it from `engine/configuration.json`, and crit's kernels compile at load
- The engine was measured with the tokenizer files of the repository's `tokenizer-compat/` folder, which need no remote code, so `crit pull` takes the prepared folder (`--model`) and checks every file against card.lock.json
- Needs a Python environment with crit 0.37.0, torch 2.14.1+cu130 and Triton 3.8.0
- Check the checkpoint from a crit-hub checkout: `python -B tools/verify_model.py engines/crit-labs/mtp3-grouped-experts /path/to/checkpoint`
- Chat at `http://127.0.0.1:8000/v1` (OpenAI-compatible)

---

## Benchmark your machine

```sh
crit pull crit-labs/mtp3-grouped-experts
crit bench crit-labs/mtp3-grouped-experts --data <a folder for crit Eval's data> --out result.json
crit hub report crit-labs/mtp3-grouped-experts result.json --hub <your crit-hub checkout> --by <your GitHub account>
```

- `crit bench` prepares crit Eval's data from the checkpoint `crit pull` installed, runs its speed suite (and quality
  where the data holds the reference's scores) and prints this card's stats beside yours
- `crit hub report` adds your result file under `evidence/` and to this card, as a reproduction of the GPU and model
  it measured or as a new result, for a pull request to crit-hub

---

## Credits

Credits and licenses are in [THIRD_PARTY.md](https://github.com/crit-labs/crit-engines/blob/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/mtp3-grouped-experts/THIRD_PARTY.md) and [LICENSES.txt](https://github.com/crit-labs/crit-engines/blob/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/mtp3-grouped-experts/LICENSES.txt), next to the source. The checkpoint is under the Apache-2.0 license.
