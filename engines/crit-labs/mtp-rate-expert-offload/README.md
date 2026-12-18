<!-- Rendered by tools/card.py from card.yaml: edit card.yaml, then run python -B tools/card.py on this folder. -->

# mtp-rate-expert-offload

### rtx5090 · nemochonk-nano-95b-a7b-preview@NVFP4

> [!NOTE]
> **Contributed by** [crit-labs](https://github.com/crit-labs)

| Quality mode | Decode (sampled) | Prefill | TTFT | Perplexity | Mean KL divergence | Context |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| speed (rows: decode row-exact, prompt exact) | **85.5 tok/s** | **1,493 tok/s** | **1.023 s** | **+0.9% vs reference** | – | **200,000 tok** |

- **Measured with:** self-reported (crit serve answering crit Eval's speed cases (crit eval run --url --only speed), crit run serve --check, crit smoke and in-process measurement, not a crit Eval result; decode sampled at temperature 1.0: the protocol default) · [self-reported.json](evidence/self-reported.json)
- **Track:** open: any choice the protocol allows (a budget of its own, drafter, settings per case)
- **Quality mode:** speed: drift from the checkpoint the user selected traded for speed, judged by a wider budget of its own that only keeps out a broken engine, whatever format the checkpoint is stored in; rows: decode row-exact, prompt exact ([exactness](https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness))
- **Hardware:** Ubuntu 24.04.4 LTS (WSL); AMD Ryzen 5 9600 6-Core Processor (6/12 cores); 79 GiB RAM; NVIDIA GeForce RTX 5090 32 GiB, PCIe 4.0 x16 (GPU supports 5.0)
- **Requires:** WSL2 · sm_120a · 32 GB GPU memory · CUDA 13.1 · crit Core plugin package, crit main at 7496b3e3 (after 0.30.0), torch 2.14.1+cu130, Triton 3.8.0; host memory for the 48 GB expert store
- **Checkpoint** (`nemochonk-nano-95b-a7b-preview@NVFP4`): [`sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4`](https://huggingface.co/sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4/tree/2a7dd8621a13b8ab1c0158be357b775a7d647ad0) at `2a7dd862`
- **Source:** [crit-labs/crit-engines/mtp-rate-expert-offload @ `90202666`](https://github.com/crit-labs/crit-engines/tree/90202666bd65a0c1577e43b3ab2a2da1a5f10145/mtp-rate-expert-offload)
- **Built:** 4.383 h · 5 candidates · 195.6M agent tokens · $65.37 API-equivalent · by Claude Code
- **License:** Apache-2.0

- A crit plugin package for NemoChonk-Nano-95B-A7B-Preview, an architecture crit had no plugin for and transformers has no class for: 72 sublayers over three wide residual streams (gated DeltaProduct mixers with three Householder updates a token, 8 sparse MQA sublayers with a DSA indexer, latent shortcut MoE with 512 experts, 10 a token, clamped relu² MLPs) and a 3-deep MTP layer
- Its model plugin `nemochonk-model` and the recurrence `householder-recurrence` were written for this engine in its crit run, over copies of crit's library plugins (model-template, expert-offload, quantized-projections, greedy-head-drafter and the others)
- Runs sojufx's NVFP4 repack of Mistral's checkpoint on one 32 GB GPU, in the `speed` quality mode
- The routed experts (51 GB of NVFP4) live in host memory behind a device cache of about 41% of them; a miss is computed on the CPU or copied over the link
- The checkpoint's MTP layer drafts at widths chosen per round by rate (1, 2 or 3)
- Not measured by crit Eval: Eval scores its fixed texts through a transformers class, and there is none for this model; decode and first-token time are crit serve's answers to Eval's speed cases at temperature 1.0, the rest serve --check's, crit smoke's and in-process measurements

---

## Design

| Slot | Plugin and settings |
| --- | --- |
| Model | `nemochonk-model` over `model-template`: the three residual streams with their read and write factors and readout, the DeltaProduct mixer, sparse MQA over crit's sparse-indexer kernel with a fixed-size score workspace, the shortcut MoE routed from the row read before the mixer, clamped relu² MLPs, the MTP draft entry |
| Recurrence | `householder-recurrence`: the DeltaProduct state's Householder-product recurrence over Core's pooled state, with its own rollback for drafted rounds; about 25 MB of state a sequence |
| Experts | `expert-offload` with `device-expert-cache`: the NVFP4 experts in host memory behind the device cache, misses on the CPU tier or over the link (`misses: auto`); `topk-router`: sigmoid scores before selection, renormalized, scaled 3.16 |
| Projections | `quantized-projections`: the trunk and head in FP8 from the checkpoint's BF16 trunk |
| Drafts | `greedy-head-drafter` over the checkpoint's MTP layer, the width chosen per round by rate over 1, 2 and 3 from measured round costs |
| KV cache and attention | `attention-state`: elastic FP8 pages, one 256-wide head and the indexer key a layer, about 4.6 KB a token; `softmax-attention` |
| Embeddings, placement, sampling | `memory-table-rows`, `device-placement`, `fused-norms`, `token-sampling` |

---

## Measured

| Figure | Value | How |
| --- | ---: | --- |
| Decode, sampled at temperature 1.0 | 85.5 tok/s | crit serve of the sealed candidate at 200,000 tokens answering crit Eval's speed cases (`crit eval run --url --only speed`, crit-eval 0.10.2) at temperature 1.0, the protocol default (the model sets none); 256 tokens a reply, one warm-up and 3 seeds a case; geometric mean over the cases of each case's median |
| Decode by case, sampled | 80.9 · 81.2 · 96.3 · 84.7 tok/s | The same: chat (87-token prompt), code (102), math (199), long-summary (3,584); standard error 2.6% |
| First token | 1,023 ms | The same sampled requests, geometric mean over the cases of each case's median (774 · 603 · 847 · 2,771 ms) |
| Prefill | 1,493 tok/s | In process, an 8,192-token prompt (597 tok/s at 1,024) |
| Prefill, 200K prompt | about 1,440 tok/s | serve --check's 199,973-token prompt |
| Perplexity vs the transformers port | x1.009 | Text NLL 1.858 against the port's 1.849 a token, top-1 98%, mean abs Δ logp 0.11 over 103 positions |
| Warm start / cold start | 23.0 s / 32.2 s | serve --check of the sealed candidate at 200,000 tokens |
| Context | 200,000 tokens | serve --check and crit smoke at 200,000 and 49,152 tokens |

- Sealed candidate-0005 of run-20261217T215724Z-2a533f4c, sealed `built`; its engine is candidate-0004's, checked again under crit's fixed serve --check. Decode and first token were measured on candidate-0005 as sealed (draft widths chosen by rate); the 8,192-token prefill on candidate-0003's package, the same engine before the rate policy
- Eval's speed suite has six cases; two could not run: agent-long's document is too short under this model's tokenizer for its 14,336-token prompt, and the engine takes no tools (tool-call). The figures cover the other four
- Sampled, the drafts make 1.82 tokens a round: 43% of the drafted tokens are accepted (1,355 of 3,169 over 1,705 rounds), the rate policy drafting 2 tokens in most rounds (924), 1 in 511 and 3 in 270. Each verify row routes 10 of 512 experts on 40 MoE sublayers and brings its own cache misses, so narrow rounds pay best
- The reference is the agent's transformers port of Mistral's model (`engine/checkpoint/modeling_nemochonk.py`), checked against the checkpoint with the BF16 trunk (text NLL 1.853 against 1.849); the FP8 trunk adds the rest

---

## Checks

- **Functional:** `crit run serve --check` passed the plugin tests (nemochonk-model's 21 against the port on a tiny random checkpoint with every part the real one ships, the MTP drafting tests included), the serving checks, crit smoke at 200,000 and 49,152 tokens (fluent perplexity 3.40, decode matches prefill, causal, recall, concurrency), a 200,000-token prompt, step memory, no compile after load and the start time
- **Drafts:** the engine's first drafts are accepted exactly where the port's MTP layer predicts the next token in 183 of 191 rounds, the other 8 within 1.5 logits of a tie; serve --check accepted 986 drafts over 1,058 rounds
- **Quality:** the chat reply at temperature 0 is the BF16 trunk's, token for token; on a 25-position chat prompt top-1 is 88% and NLL +0.07
- **Sampling:** Eval's sampling check passed on the served engine at temperature 1.0 (1,024 tokens judged, none outside the processed distribution)
- **Not run:** crit Eval's full protocol (no transformers class for `nemochonk`; only its speed part ran, through crit serve), so no gate of Eval's judged the engine: no certification, no drift budget, no concurrency or held-out figures

---

## Limits

- Not a crit Eval result: decode and first token come from Eval's speed part through crit serve over four of its six speed cases, the rest are the run's own; not comparable with Eval-measured engines
- Wide drafts barely pay on this placement: a verify row's expert misses cost as much as a plain step's
- Keeps its experts in host memory: the expert store (48 GB) is read into host memory at every load; the run's VM had 80 GB
- The checkpoint ships Mistral's format only: the engine reads it through the transformers files in `engine/checkpoint/` and a tokenizer.json converted from its tekken.json
- Runs on crit main at 7496b3e3 (0.30.0 and 12 commits), on no release
- Tested only on WSL2 Ubuntu 24.04 with torch 2.14.1+cu130, Triton 3.8.0 and the CUDA 13.1 toolkit, on one RTX 5090 with PCIe 4.0 x16 and a 6-core Ryzen 5 9600

---

## Build and chat

```sh
git clone https://github.com/crit-labs/crit-engines && git -C crit-engines checkout 90202666bd65a0c1577e43b3ab2a2da1a5f10145
hf download sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4 --revision 2a7dd8621a13b8ab1c0158be357b775a7d647ad0 --local-dir NemoChonk-Nano-NVFP4
cp crit-engines/mtp-rate-expert-offload/engine/checkpoint/* NemoChonk-Nano-NVFP4/
cp NemoChonk-Nano-NVFP4/consolidated.safetensors.index.json NemoChonk-Nano-NVFP4/model.safetensors.index.json
python -c "from transformers.integrations.mistral.tokenizer import convert_tekken_tokenizer as c; c('NemoChonk-Nano-NVFP4/tekken.json').save_pretrained('tok')" && cp tok/tokenizer.json NemoChonk-Nano-NVFP4/
crit pull crit-labs/mtp-rate-expert-offload --engines crit-engines --model NemoChonk-Nano-NVFP4
crit serve --engine crit-labs/mtp-rate-expert-offload
```

- `engine/` is a plugin package: crit's plugin loader assembles it from `engine/configuration.json`, and crit's kernels compile at load
- Needs a Python environment with crit main at 7496b3e3 or later, torch 2.14.1+cu130, Triton 3.8.0 and transformers 5.27.1 (for the tokenizer conversion)
- The checkpoint ships Mistral's format only, so `crit pull` takes the prepared folder (`--model`) and checks every file against card.lock.json, the converted tokenizer.json included (transformers 5.27.1 writes it byte for byte); from a crit-hub checkout: `python -B tools/verify_model.py engines/crit-labs/mtp-rate-expert-offload NemoChonk-Nano-NVFP4`
- Chat at `http://127.0.0.1:8000/v1` (OpenAI-compatible)

---

## Benchmark your machine

- `crit bench` measures an engine with crit Eval, which cannot score this model yet (no transformers class for `nemochonk`); until it can, the figures above are the run's own

---

## Credits

Credits and licenses are in [THIRD_PARTY.md](https://github.com/crit-labs/crit-engines/blob/90202666bd65a0c1577e43b3ab2a2da1a5f10145/mtp-rate-expert-offload/THIRD_PARTY.md) and [LICENSES.txt](https://github.com/crit-labs/crit-engines/blob/90202666bd65a0c1577e43b3ab2a2da1a5f10145/mtp-rate-expert-offload/LICENSES.txt), next to the source. The checkpoint is under the Mistral 5 Ecosystem Open-Weight License.
