<!-- Rendered by tools/card.py from card.yaml: edit card.yaml, then run python -B tools/card.py on this folder. -->

# mtp-rate-captured-2k-chunks

### rtx5090 · qwen4-35b-a3b@NVFP4

> [!NOTE]
> **Contributed by** [crit-labs](https://github.com/crit-labs)

| Quality mode | Decode (sampled) | Decode (greedy) | Prefill | TTFT | Perplexity | Mean KL divergence | Context |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| speed (rows: decode repeatable, prompt repeatable) | **439.8 tok/s** | **410.8 tok/s** | **9,680 tok/s** | **161 ms** | **+6.2% vs reference** | **0.48** | **200,000 tok** |

- **Measured with:** crit Eval (crit-eval-v0.10.0, decode sampled at the model's defaults) · [crit-eval.json](evidence/crit-eval.json)
- **Track:** closed: either quality mode at its protocol budget, one configuration for every workload, and the checkpoint's own draft layers as its only drafter
- **Quality mode:** speed: drift from the checkpoint the user selected traded for speed, judged by a wider budget of its own that only keeps out a broken engine, whatever format the checkpoint is stored in; the worst path uses 79.5% of its quality budget; rows: decode repeatable, prompt repeatable ([exactness](https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness))
- **Hardware:** Ubuntu 24.04.4 LTS (WSL); AMD Ryzen 5 9600 6-Core Processor (6/12 cores); 79 GiB RAM; NVIDIA GeForce RTX 5090 32 GiB, PCIe 4.0 x16 (GPU supports 5.0)
- **Further figures:** long-context decode 393.4 tok/s · held-out decode 208.6 tok/s
- **Throughput:** 319.4 tok/s at concurrency 1 · 455.2 tok/s at concurrency 2 · 576.5 tok/s at concurrency 4 (aggregate of the concurrent requests; crit Eval)
- **Requires:** WSL2 · sm_120a · 32 GB GPU memory · CUDA 13.1 · crit Core plugin package, crit 0.29.0, torch 2.14.1+cu130, Triton 3.8.0
- **Checkpoint** (`qwen4-35b-a3b@NVFP4`): [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53) at `b5e5f103`
- **Source:** [crit-labs/crit-engines/mtp-rate-captured-2k-chunks @ `75a49f76`](https://github.com/crit-labs/crit-engines/tree/75a49f76481f845423d532fe967cc6f7caadcdb2/mtp-rate-captured-2k-chunks)
- **Built:** 8.325 h · 12 candidates · 96.4M agent tokens · $28.98 API-equivalent · by Claude Code
- **License:** Apache-2.0

- A crit plugin package for Qwen4-35B-A3B, a hybrid of 30 gated delta-rule layers and 10 gated block-sparse attention layers over hyper-connection residual streams, with a mixture of experts and a multi-token-prediction layer; the plugins are copies of crit's library (model plugin `qwen4-moe-model` over the models core `model-template`), three of them with changes written for this engine
- Runs RadixArk's NVFP4 checkpoint on one 32 GB GPU, judged in crit Eval's `speed` quality mode with exactness relaxed
- FP8 trunk (the 16-bit matrices held in FP8 per channel, W8A8), NVFP4 experts W4A4 on grouped-experts, the head in NVFP4 weight-only
- The checkpoint's own MTP layer drafts, its width chosen per round by a rate policy over captured widths 1 to 5 (3.72 tokens a round sampled)
- 2,048-token prompt chunks, each captured as a CUDA graph (buckets 32 to 2,048), on the exact recurrence scan
- 200,000 tokens of context, FP8 KV rows; closed track

---

## Design

| Slot | Plugin and settings |
| --- | --- |
| Model | `qwen4-moe-model` over `model-template`: the MTP layer drafting (`mtp: true`, `width_policy: rate`, `widths: 1,2,3,4,5`), 2,048-token prompt chunks (`prefill_chunk: 2048`) captured as CUDA graphs (`prompt_buckets: 32,64,128,256,512,1024,2048`); a captured chunk returns the residual streams beside the head rows, so the MTP layer reads them (`chunk_streams`, written for this engine) |
| Experts | `grouped-experts`: the stored NVFP4 experts W4A4, the one-launch FP4 layer in decode; `expert-tensors`; `topk-router`: softmax scores, renormalized; the MTP layer's BF16 expert stacks re-encoded to the slot's NVFP4 at load (written for this engine) |
| Projections | `quantized-projections`: the 16-bit trunk matrices (attention, delta-rule, shared experts, hyper-connections, indexer) held in FP8 per channel, the head in NVFP4 weight-only, FP8 prompt rows (`prompt: fp8`) |
| Embeddings and placement | `lookup-table-rows` (the n-gram tables in host memory); `device-placement`: tables off the device |
| KV cache and attention | `attention-state`: elastic FP8 rows (14,256 bytes a token); `partitioned-attention` |
| Recurrence | `sequential-recurrence`, elastic, every prompt chunk on the exact scan (`exact_rows: 2048`); `recurrent-state-recovery` |
| Norms | `fused-norms`: an experts block's combine runs in the norm after it |
| Drafting and sampling | `greedy-head-drafter` and `chain-verifier`; `token-constraints` in Core's native sampler (`draw: inverse`) |

---

## Measured

![Decode by context](charts/decode-by-context.svg)

| Measurement | Value |
| :--- | ---: |
| Decode, sampled (temperature 1.0, top-p 0.95, top-k 20) | 439.8 tok/s |
| Decode, greedy | 410.8 tok/s |
| Tokens per decode round, sampled | 3.8 |
| Prefill | 9,680 tok/s, 41% of its ceiling |
| Time to first token | 161 ms |
| Whole requests, end to end | 239.9 tok/s |
| Held-out prompts, decode | 208.6 tok/s |
| Long context, decode | 393.4 tok/s |
| Long context, first token | 7.9 s |
| Follow-up turn, first token | 64 ms |
| Perplexity vs reference, worst path | +6.2% (long-1024/served) |
| KL divergence, worst path | mean 0.477, p99 6.99 (long-32768/prompt) |
| Top-1 agreement, lowest | 78.4% (long-1024/prompt) |
| Quality budget used | 79% (long-1024/served) |
| Quality budget | PPL ×1.4, KLD mean 0.4, p99 4.0 |
| Verify pass | 6.2 ms, against 3.8 ms of reads (61%) |
| Draft step | 0.44 ms, against 0.84 ms of reads |
| Context | 200,000 tokens |
| VRAM free at the full context | 7.31 GB |
| Load time | 779 ms |

| Speed case | Prompt tokens | Decode, sampled | Decode, greedy | Tokens per round | First token |
| :--- | ---: | ---: | ---: | ---: | ---: |
| chat | 98 | 276.9 tok/s | 300.9 tok/s | 2.4 | 273 ms |
| code | 108 | 427.5 tok/s | 418.8 tok/s | 3.6 | 288 ms |
| math | 224 | 425.0 tok/s | 485.0 tok/s | 4.3 | 101 ms |
| tool-call | 1,948 | 715.6 tok/s | 417.6 tok/s | 4.8 | 276 ms |
| long-summary | 3,584 | 342.3 tok/s | 297.1 tok/s | 2.8 | 961 ms |
| agent-long | 14,336 | 587.3 tok/s | 633.7 tok/s | 5.7 | 1.4 s |

| Context | Decode | First token | Prefill | Tokens per round |
| :--- | ---: | ---: | ---: | ---: |
| 32,768 | 407.5 tok/s | 3.0 s | 9,999 tok/s | 3.7 |
| 200,000 | 379.8 tok/s | 20.9 s | 9,560 tok/s | 3.3 |

- crit Eval (crit-eval-v0.10.0) of sealed candidate-0012 of run-20261208T234613Z-56a38278, served by `crit serve` from the sealed run, at 200,000 tokens of context, closed track; the run's own certified Eval measured 442.1 tok/s decode, 9,824 tok/s prefill and a 161 ms first token
- Decode is sampled at the model's generation_config (temperature 1.0, top_p 0.95, top_k 20): 440 tok/s at about 3.7 tokens a round, 79% of its 562 tok/s ceiling in the certified Eval; a model pass takes 6.29 ms against a 3.82 ms bandwidth floor
- Prefill 9,824 tok/s and a 161 ms geometric-mean first token (chat 51 ms, code 50 ms, agent-long 1.43 s); a follow-up turn's first token after 84 ms from the prompt cache
- Against the build's first measured candidate (library plugins, 2026-12-09): decode +10.5% (400 to 442 tok/s), prefill +107% (4,754 to 9,824 tok/s), first token -54% (354 to 161 ms), 4 clients +75% (309 to 540 tok/s)
- 2,048-token prompt chunks doubled prefill over 512; capturing every chunk as a CUDA graph cut the first token from 252 to 167 ms, buckets up to 2,048 another 9.5% on long prompts; the rate width policy +1.5% decode over a fixed width
- Long context (certified Eval): 487 tok/s at 32K, 380 tok/s at 200K
- Measured and left out: the DFlash2 drafter (-14.6% decode), a 32K draft vocabulary (-15.5%), a race draw in sampling (-1.2% decode, -6.5% first token)

![Decode by workload](charts/decode-by-workload.svg)

---

## Checks

- **Gates:** this Eval passed coverage, repeatable, request history, prompt cache, quality (79.5% of the drift budget), sampling, capacity at 200,000 tokens, retrieval, concurrency and host quiet; lower context and generality are unmeasured on a served engine without a baseline
- **Certified Eval:** the run's certified Eval passed every gate but generality, which it failed against the build's plugin-round candidate: held-out decode 7.5% slower (Japanese -24%, Hindi -27%) while the suite got 10.5% faster
- **Closed track:** the quality mode at its protocol budget, one engine load, and the checkpoint's own MTP layer as its only drafter
- **Functional:** `crit run serve --check` passed the plugin tests, the serving checks, crit smoke at 200,000 and 49,152 tokens, a 200,000-token prompt, step memory and memory returned at close
- **Concurrency:** 1, 2 and 4 clients, every reply equal to the serial one
- **Switching:** a served candidate switch, this engine to another candidate and back, returned the same greedy reply

---

## Limits

- Held-out languages decode slower than the suite: 209 to 290 tok/s across two Evals, and 7.5% below the build's plugin-round candidate, the drafting tuned on the suite's prompts
- Quality mode speed: the FP8 trunk and the NVFP4 head change the model's arithmetic; the worst path uses 79.5% of the drift budget (top-1 agreement 0.78 on it)
- A prompt that fills 200,000 tokens gets its first token after about 21 s
- Four clients reach 540 to 577 tok/s, about 64% of their ceiling: each client verifies its own MTP chain
- Serves the text path only; the vision tower is not loaded
- Measured on crit's pre-release tree that became 0.29.0 (its Core and kernels are in 0.29.0); tested only on WSL2 Ubuntu 24.04 with torch 2.14.1+cu130, Triton 3.8.0 and the CUDA 13.1 toolkit, on one RTX 5090

---

## Build and chat

```sh
git clone https://github.com/crit-labs/crit-engines && git -C crit-engines checkout 75a49f76481f845423d532fe967cc6f7caadcdb2
crit pull crit-labs/mtp-rate-captured-2k-chunks
crit serve --engine crit-labs/mtp-rate-captured-2k-chunks
```

- `engine/` is a plugin package: crit's plugin loader assembles it from `engine/configuration.json`, and crit's kernels compile at load
- Needs a Python environment with crit 0.29.0, torch 2.14.1+cu130 and Triton 3.8.0
- Check the checkpoint from a crit-hub checkout: `python -B tools/verify_model.py engines/crit-labs/mtp-rate-captured-2k-chunks /path/to/checkpoint`
- Chat at `http://127.0.0.1:8000/v1` (OpenAI-compatible)

---

## Benchmark your machine

```sh
crit pull crit-labs/mtp-rate-captured-2k-chunks
crit bench crit-labs/mtp-rate-captured-2k-chunks --data <a folder for crit Eval's data> --out result.json
crit hub report crit-labs/mtp-rate-captured-2k-chunks result.json --hub <your crit-hub checkout> --by <your GitHub account>
```

- `crit bench` prepares crit Eval's data from the checkpoint `crit pull` installed, runs its speed suite (and quality
  where the data holds the reference's scores) and prints this card's stats beside yours
- `crit hub report` adds your result file under `evidence/` and to this card, as a reproduction of the GPU and model
  it measured or as a new result, for a pull request to crit-hub

---

## Credits

Credits and licenses are in [THIRD_PARTY.md](https://github.com/crit-labs/crit-engines/blob/75a49f76481f845423d532fe967cc6f7caadcdb2/mtp-rate-captured-2k-chunks/THIRD_PARTY.md) and [LICENSES.txt](https://github.com/crit-labs/crit-engines/blob/75a49f76481f845423d532fe967cc6f7caadcdb2/mtp-rate-captured-2k-chunks/LICENSES.txt), next to the source. The checkpoint is under the Apache-2.0 license.
