<!-- Rendered by tools/card.py from card.yaml: edit card.yaml, then run python -B tools/card.py on this folder. -->

# expert-cache-mtp2

### rtx5090 · nemochonk-nano-95b-a7b-preview@NVFP4

> [!NOTE]
> **Contributed by** [crit-labs](https://github.com/crit-labs)

| Quality mode | Decode (sampled) | Prefill | TTFT | Perplexity | Mean KL divergence | Context |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| speed (rows: decode repeatable, prompt repeatable) | **119.4 tok/s** | **2,190 tok/s** | **867 ms** | **+15.9% vs reference** | **0.24** | **200,000 tok** |

- **Measured with:** crit Eval (crit-eval-v0.10.6, decode sampled at temperature 1.0: the protocol default) · [crit-eval.json](evidence/crit-eval.json)
- **Track:** closed: either quality mode at its protocol budget, one configuration for every workload, and the checkpoint's own draft layers as its only drafter
- **Quality mode:** speed: drift from the checkpoint the user selected traded for speed, judged by a wider budget of its own that only keeps out a broken engine, whatever format the checkpoint is stored in; the worst path uses 85.9% of its quality budget; rows: decode repeatable, prompt repeatable ([exactness](https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness))
- **Hardware:** Ubuntu 24.04.4 LTS (WSL); AMD Ryzen 5 9600 6-Core Processor (6/12 cores); 79 GiB RAM; NVIDIA GeForce RTX 5090 32 GiB, PCIe 4.0 x16 (GPU supports 5.0)
- **Further figures:** long-context decode 110.6 tok/s · held-out decode 113.0 tok/s
- **Throughput:** 84.2 tok/s at concurrency 1 · 88.1 tok/s at concurrency 2 · 82.1 tok/s at concurrency 4 (aggregate of the concurrent requests; crit Eval)
- **Requires:** WSL2 · sm_120a · 32 GB GPU memory · CUDA 13.1 · crit Core plugin package, crit 0.37.0, torch 2.14.1+cu130, Triton 3.8.0; the 51 GB expert store in host memory
- **Checkpoint** (`nemochonk-nano-95b-a7b-preview@NVFP4`): [`sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4`](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4/tree/2a7dd8621a13b8ab1c0158be357b775a7d647ad0) at `2a7dd862`
- **Source:** [crit-labs/crit-engines/expert-cache-mtp2 @ `d7e2b13f`](https://github.com/crit-labs/crit-engines/tree/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/expert-cache-mtp2)
- **License:** Apache-2.0

- A crit plugin package for NemoChonk-Nano-95B-A7B-Preview, the preview of Mistral 5 Nano: a mixture-of-experts model with gated DeltaProduct mixers, sparse attention, wide residual streams and an MTP layer; every plugin is a copy of crit's library (model plugin `nemochonk-model` over the models core `model-template`)
- Runs sojufx's NVFP4 repack of Mistral's checkpoint on one 32 GB GPU, judged in crit Eval's `speed` quality mode with exactness relaxed
- The routed experts (51 GB) live in host memory behind an expert cache on the device; misses are copied over the PCIe link while the layer's mixer runs
- Drafts up to 2 tokens a round with the checkpoint's own MTP layer, 0, 1 or 2 by the round
- 200,000 tokens of context, INT8 KV pages; closed track

---

## Design

| Slot | Plugin and settings |
| --- | --- |
| Model | `nemochonk-model` over `model-template`: the MTP layer as the device draft head (`mtp: true`), draft widths 1 and 2 beside plain rounds (`widths: 1,2`), 2,048-token prompt chunks (`prefill_chunk: 2048`), INT8 KV rows (`kv: int8`) |
| Experts | `expert-offload`: the NVFP4 experts in host memory behind a device cache, each layer's experts routed before its mixer runs so the copies go on meanwhile, prompt rows on 16-bit activations (`prompt_arithmetic: bf16`); `expert-tensors`; `topk-router`: sigmoid scores before selection, renormalized, scaled by 3.16 |
| Projections | `quantized-projections`: FP8 weights with 16-bit activations, the router, gates, mixer outputs and the experts' latent projections kept in BF16 (`trunk_keep`) |
| KV cache and attention | `attention-state`: elastic INT8 pages (6,984 bytes a token); `partitioned-attention` |
| Recurrence and norms | `householder-recurrence`, elastic; `fused-norms` |
| Embeddings and placement | `lookup-table-rows`: the tables in host memory (`place: host`); `device-placement` |
| Drafting and sampling | `greedy-head-drafter`; `token-constraints` in Core's native sampler |

---

## Measured

![Decode by context](charts/decode-by-context.svg)

| Measurement | Value |
| :--- | ---: |
| Decode, sampled (temperature 1.0) | 119.4 tok/s |
| Tokens per decode round, sampled | 1.5 |
| Prefill | 2,190 tok/s, 56% of its ceiling |
| Time to first token | 867 ms |
| Whole requests, end to end | 83.2 tok/s |
| Held-out prompts, decode | 113.0 tok/s |
| Long context, decode | 110.6 tok/s |
| Long context, first token | 17.7 s |
| Follow-up turn, first token | 248 ms |
| Perplexity vs reference, worst path | +15.9% (long-4096/served) |
| KL divergence, worst path | mean 0.244, p99 3.44 (long-32768/prompt) |
| Top-1 agreement, lowest | 71.8% (long-32768/prompt) |
| Quality budget used | 86% (long-32768/prompt) |
| Quality budget | PPL ×1.4, KLD mean 0.4, p99 4.0 |
| Verify pass | 8.9 ms, against 7.3 ms of reads (82%) |
| Draft step | 2.06 ms, against 1.19 ms of reads |
| Held-out prompts against the baseline engine (generality) | not measured: no baseline package to measure beside the candidate (crit eval run --baseline-package DIR, crit run eval --baseline CANDIDATE) |
| Context | 200,000 tokens |
| VRAM free at the full context | 0.86 GB |
| Engine start | 47.1 s, cold (built its kernels or plugin files) (plugins 20.8 s, warm 6.7 s, nemochonk-model 19.7 s, fused-norms 0.1 s) |

| Speed case | Prompt tokens | Decode, sampled | Tokens per round | First token |
| :--- | ---: | ---: | ---: | ---: |
| chat | 87 | 122.0 tok/s | 1.3 | 575 ms |
| code | 102 | 121.2 tok/s | 1.6 | 603 ms |
| math | 199 | 127.2 tok/s | 1.7 | 669 ms |
| tool-call | 1,767 | 117.8 tok/s | 1.4 | 1.4 s |
| long-summary | 3,584 | 109.4 tok/s | 1.5 | 1.7 s |

| Context | Decode, sampled | First token | Prefill | Tokens per round |
| :--- | ---: | ---: | ---: | ---: |
| 32,768 | 116.2 tok/s | 6.4 s | 5,015 tok/s | 1.5 |
| 200,000 | 105.3 tok/s | 48.6 s | 4,111 tok/s | 1.7 |

- crit Eval (crit-eval-v0.10.6), certified, of sealed candidate-0008 of run-20261231T052914Z-2cf679c0, at 200,000 tokens of context; measured in the crit run, not on an engine installed by `crit pull`
- Decode is sampled at temperature 1.0: 119.4 tok/s, 60% of the limit Eval prices for this drafter
- The same source and configuration was certified three times: 108.7, 108.0 and 119.4 tok/s decode. The PC was in use during the first two and idle during the third, which is the one on this card; in the second the lower-context gate failed
- Partial speed suite: the agent-long case's document is too short under this model's tokenizer, so decode, prefill and first token cover the other five cases and do not compare with a result over all six
- By case: math 127, chat 122, code 121, tool-call 118, long-summary 109 tok/s
- Long context: 116.2 tok/s at 32K and 105.3 tok/s at 200K; a prompt that fills 200,000 tokens reaches its first token in 48.6 s, a 32,768-token one in 6.4 s

![Decode by workload](charts/decode-by-workload.svg)

---

## Checks

- **Gates:** the certified Eval passed the 11 gates it measured: coverage (5 of 5 cases the tokenizer allows), repeatable, request history, prompt cache, quality (86% of the drift budget), sampling, capacity at 200,000 tokens, retrieval at 4K, 32K and 200K, lower context, concurrency and host quiet
- **Generality:** not measured; the run had no earlier candidate with an Eval to compare with
- **Closed track:** the quality mode at its protocol budget, one engine load, and a draft step that reads no more than the checkpoint's own draft layer and head (1.81 GB)
- **Reference:** crit Eval scores the model through the transformers port in `engine/checkpoint/`, since transformers has no class for it
- **Concurrency:** 1, 2 and 4 clients, all 21 batched replies equal to the serial ones

---

## Limits

- Little quality margin: the worst path (the prompt rows of a 32,768-token text) uses 86% of the drift budget
- The speed moves with what else the PC does, because the expert misses share its memory and PCIe link: 108 to 119 tok/s over three Evals
- Several clients gain nothing over one: 84 tok/s with one, 88 with two and 82 with four together
- Only 0.86 GB of device memory stayed free at 200,000 tokens
- Needs host memory for the 51 GB expert store (measured on a host with 79 GiB)
- crit Eval does not parse the model's tool-call format, so tool calling was not judged and the tool-call case is measured as text
- The checkpoint ships Mistral's format only: the engine reads it through the transformers files in `engine/checkpoint/` and a tokenizer.json converted from its tekken.json
- Measured on crit's main before the 0.37.0 release; the release has every toolkit commit the engine was built on, and no Eval was run on the release itself
- Runs on crit 0.37.0; tested only on WSL2 Ubuntu 24.04 with torch 2.14.1+cu130, Triton 3.8.0 and the CUDA 13.1 toolkit, on one RTX 5090 with PCIe 4.0 x16

---

## Build and chat

```sh
git clone https://github.com/crit-labs/crit-engines && git -C crit-engines checkout d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb
hf download sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4 --revision 2a7dd8621a13b8ab1c0158be357b775a7d647ad0 --local-dir NemoChonk-Nano-NVFP4
cp crit-engines/expert-cache-mtp2/engine/checkpoint/* NemoChonk-Nano-NVFP4/
cp NemoChonk-Nano-NVFP4/consolidated.safetensors.index.json NemoChonk-Nano-NVFP4/model.safetensors.index.json
python -c "from transformers.integrations.mistral.tokenizer import convert_tekken_tokenizer as c; c('NemoChonk-Nano-NVFP4/tekken.json').save_pretrained('tok')" && cp tok/tokenizer.json NemoChonk-Nano-NVFP4/
crit pull crit-labs/expert-cache-mtp2 --model NemoChonk-Nano-NVFP4
crit serve --engine crit-labs/expert-cache-mtp2
```

- `engine/` is a plugin package: crit's plugin loader assembles it from `engine/configuration.json`, and crit's kernels compile at load
- `crit pull` takes the prepared folder (`--model`) and checks every file against card.lock.json, the converted tokenizer.json included; transformers 5.27.1 writes it byte for byte
- Needs a Python environment with crit 0.37.0, torch 2.14.1+cu130 and Triton 3.8.0
- Check the checkpoint from a crit-hub checkout: `python -B tools/verify_model.py engines/crit-labs/expert-cache-mtp2 /path/to/checkpoint`
- Chat at `http://127.0.0.1:8000/v1` (OpenAI-compatible)

---

## Benchmark your machine

```sh
crit pull crit-labs/expert-cache-mtp2
crit bench crit-labs/expert-cache-mtp2 --data <a folder for crit Eval's data> --out result.json
crit hub report crit-labs/expert-cache-mtp2 result.json --hub <your crit-hub checkout> --by <your GitHub account>
```

- `crit bench` prepares crit Eval's data from the checkpoint `crit pull` installed, runs its speed suite (and quality
  where the data holds the reference's scores) and prints this card's stats beside yours
- `crit hub report` adds your result file under `evidence/` and to this card, as a reproduction of the GPU and model
  it measured or as a new result, for a pull request to crit-hub

---

## Credits

Credits and licenses are in [THIRD_PARTY.md](https://github.com/crit-labs/crit-engines/blob/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/expert-cache-mtp2/THIRD_PARTY.md) and [LICENSES.txt](https://github.com/crit-labs/crit-engines/blob/d7e2b13f041e0fa6eea21ec4d627b8da5114ebfb/expert-cache-mtp2/LICENSES.txt), next to the source. The checkpoint is under the Mistral 5 Ecosystem Open-Weight License.
