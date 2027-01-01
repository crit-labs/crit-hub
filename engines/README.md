# Engines

Every engine on crit-hub is one folder here. This page says what the folder holds, what each figure on its card means
and what every key of the card is. To add an engine, follow [CONTRIBUTING.md](../CONTRIBUTING.md).

## Engine folder layout

Each engine lives once, in `engines/<owner>/<name>/`: `<owner>` is the contributor's GitHub
account or organization and `<name>` describes the engine's design. These folders are the single
source of truth: anything that lists engines by GPU, model or checkpoint, such as the website, is
generated from them. A crit engine runs one model: one checkpoint, one route. Another version of it (fast, exact)
or a port with its own tuning is another engine. An external engine may run several.

```text
engines/<owner>/<name>/
  card.yaml            what the engine is, what it measured and its README's prose: the one file you write
  card.lock.json       what tools write: the exact checkpoint files and how the engine was built
  evidence/
    crit-eval.json     the crit Eval result behind crit Eval figures, unchanged (crit-eval-2.json and on)
    self-reported.json optional: the evidence behind your own figures (method, link, settings)
  README.md            rendered from card.yaml by tools/card.py; never edited by hand

crit-engines: <name>/  origin: crit, at the pinned commit
  engine/              source, configuration and required runtime data
  THIRD_PARTY.md       dependency credits
  LICENSES.txt         applicable license texts and notices
```

Each engine records its origin in card.yaml, whatever toolkit built it:

- **`crit`**: built with [crit](https://github.com/crit-labs/crit) and exported from a sealed
  candidate with `tools/export_engine.py`. Its source, dependency credits and license texts are in
  `<name>/` of [crit-engines](https://github.com/crit-labs/crit-engines), at the commit the card pins.
- **`external`**: built with any other toolkit. The source is at a commit in the contributor's
  repository. crit-hub has not reviewed that code; read it before you build or run it.

Start from [`_template/`](_template/): its card.yaml documents every key, and
[`schemas/card.schema.json`](../schemas/card.schema.json) describes it for editors and agents. Render
the README with `python -B tools/card.py engines/<owner>/<name>`, then run
`python -B tools/check_engines.py`. Check a model download against the checkpoint an engine was
measured on with `python -B tools/verify_model.py <engine folder> <model folder>`.

<a id="stats"></a>

## The six stats

Every result states the same six headline stats, in this order, and every page that shows an engine
shows them the same way: its README opens with them, the website's engine pages and tables use
them, and crit's case studies use them.

| Stat | card.yaml | Shown as |
| --- | --- | --- |
| Decode | `decode_tok_s`: sampled, never greedy (below) | `252.4 tok/s` |
| Prefill | `prefill_tok_s` | `7,425 tok/s` |
| TTFT | `ttft_ms`: time to first token | `150 ms`, or `1.61 s` from one second on |
| Perplexity vs reference | `ppl: {vs_reference: 1.001}`, or `ppl: {absolute: 4.28}` when no reference was measured | `+0.1%`, or `4.28` |
| Mean KL divergence | `kld_mean`: against the reference | `0.0028` |
| Context | `context_tokens`: the maximum context it was measured at | `262,144 tok` |

A stat nobody measured is `null` and shows as `–`; decode is required. Decode, prefill and TTFT
may be `[low, high]` across runs. The README names the GPU and model under the engine's name and shows
the stats as one table (a row per GPU and model when there are several), decode sampled. For a crit Eval result, `tools/card.py` also draws charts from its result file into
`charts/` and shows them in Measured: decode by context at its top, decode by workload at its bottom;
never edit them by hand. Between them, Measured holds tables of every figure the result file holds (the
measurements, the speed cases and the context points), then the card's own `measured` bullets. Under the table, the facts say how each result was measured
and from which evidence, the quality mode it was judged in, the `hardware` it ran on, and its further figures. Further figures go under
`more`: `long_context_decode_tok_s`, `heldout_decode_tok_s`, `host_ram_gib` and `quality_budget_pct`.

A result may also state its **throughput** with several requests at once, under `throughput`: one
entry per `concurrency`, the number of requests running together, with `tok_s`, their completion
tokens per second together, concurrency ascending. For a crit Eval result these are the levels of
its result file's concurrency part that qualified (`concurrency.levels`, which
measures a server that runs several requests at once); for any other result they are the
contributor's own report, at the sampling the result states. The facts under the stats table list them by concurrency and say which:
`812.3 tok/s at concurrency 4 · 1,520.4 tok/s at concurrency 8 (aggregate of the concurrent requests; crit Eval)`,
or `self-reported`.

Real requests sample, so crit-hub reports decode sampled and never greedy: no card, README, chart or
page shows a greedy decode. From crit-eval-v7 decode is the sampled decode, measured on the speed cases
at the model's `generation_config.json` sampling (`sampled_speed.decode_score` in the evidence). A
crit-eval-v6 result measured decode greedily only, so its `decode_tok_s` is `null`. Before
crit-eval-v0.8.0 crit Eval decoded its held-out prompts, long-context curve and concurrency levels
greedily, so a result of such a protocol states no `long_context_decode_tok_s`, `heldout_decode_tok_s`
or `throughput`, and its README shows those points' first token and prefill without their decode. A
self-reported decode, further decode figure or throughput states the sampling it ran at under
`sampling: {source, settings}`; without it the result states none. A v7 decode sampled at other settings than the model's own (a user's
`crit eval prepare --sampling` override, or the protocol default for a model that does not sample)
states them under the result's `sampling: {source, settings}`, as its result file records them, and
the README names them.

<a id="provenance"></a>

## Evidence

A figure is either **crit Eval with its evidence** or **the contributor's own report**, whoever
contributed the engine.

- A result whose `measured_with` is a crit Eval protocol (`crit-eval-v0.2.0`, or an earlier one such
  as `crit-eval-v7`) lists the result file
  `crit eval run` wrote, unchanged, as `evidence/crit-eval.json` with its SHA-256 (`crit-eval-2.json`
  and on for further runs or GPU/model pairs), and gives `measured_on`, the day it ran.
  `tools/check_engines.py` reads it and requires the protocol, the GPU, a complete speed run, no failed
  gate but the two speed gates, and every stat and figure the card states: decode, prefill, first token and held-out
  decode from the speed scores, context from the measured context, perplexity and KL divergence from
  the worst served path of the quality section, the quality budget share, long-context decode and
  each throughput level from its concurrency part.
  Figures under the same series of the protocol are comparable across engines: one major version of
  the ids up to v7 (`crit-eval-v7` and `crit-eval-v7.1`), and from `crit-eval-v0.1.0`, whose ids follow
  crit-eval's version, one minor before 1.0 (`crit-eval-v0.2.0` and `crit-eval-v0.2.1`) and one major
  after.
- crit Eval's two **speed gates** do not decide whether a result is accepted: `lower_context` (is a
  speed case slower on an engine opened at a lower context than at the full one) and `generality` (does
  it decode held-out prompts slower than its baseline engine). They say how even an engine's speed is,
  not whether its output is right, so a listed engine may have failed one. The verdict and its figures
  are in the result file, under `status.gates`. Every other failed gate refuses the result: coverage,
  quality, sampling, repeatable output, capacity, retrieval, concurrency and the rest, and so does a
  `lower_context` that failed because the engine did not open there, left a case unmeasured or kept
  device memory at its close. A gate that was not measured refuses nothing. A `closed` result failed no
  gate at all.
- A crit Eval result was judged in a **quality mode**: how much output drift from the checkpoint
  the user selected the engine may trade for speed, never how that checkpoint is quantized or
  stored. Both modes measure perplexity and KL divergence against the same reference, the
  checkpoint's stored weights with exact activations: `preserve` by a budget that keeps the
  output close to the checkpoint's, `speed` by a wider budget of its own that only keeps out a
  broken engine, whatever format the checkpoint is stored in. crit Eval
  records it in the result file (`requirements.quality_mode`), and every
  result states it as `quality_mode`: a result that states none, or a result file that records
  none, fails the check. The run chooses the mode, not the engine's arithmetic, so the README, the
  website and `/index.json` show every result's mode beside its benchmark, and the website groups
  each table's crit Eval rows by it. A self-reported result states the mode it was judged in too.
  [`schemas/quality-modes.yaml`](../schemas/quality-modes.yaml) is the only place modes are named:
  a mode crit Eval adds is listed there, with its label and summary, and nothing else changes.
- A result may state the **`exactness`** the engine asked of its rows when it was measured,
  `{decode: LEVEL, prompt: LEVEL}`: what a row's bits may depend on, from the least exact `repeatable`
  (the same for the same call, but they may follow the row count or a chunk's length), `row-exact`
  (never the rows beside it, the row count or a chunk's length), `exact` (a prompt row has the bits of
  the same token decoded; for the decode rows it is written `row-exact`) to `declared` (the kernel's
  declared order, the same on the CPU tier, in the decode rows and in a prompt GEMM), on
  [crit's scale](https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness). A crit
  engine asks them in its package's configuration and the exporter writes them from there; a result
  that states none is shown as before. The README shows them beside the quality mode, as
  "rows: decode row-exact, prompt exact".
- Any other `measured_with`, such as a leaderboard or your own benchmark, is shown as your own
  report. Its evidence can go in `evidence/self-reported.json` (optional): for each GPU and model,
  the measurements behind its figures, each with its `method`, a `link` to the run, leaderboard or
  card, the `settings` measured, and the `figures` as measured (`throughput` there is a list of
  `{concurrency, tok_s}`, as on the card). Each stat, figure and throughput level the card states
  must then be one the file records:

```json
{"results": [{"gpu": "rtx5090", "model": "qwen3.8-27b@NVFP4", "measurements": [
  {"method": "LocalMaxxing leaderboard run", "link": "https://www.localmaxxing.com/en/runs/...",
   "settings": "--max-concurrency 1, INT8 KV, 9 draft tokens", "figures": {"decode_tok_s": 510.7}}]}]}
```

<a id="card"></a>

## card.yaml

The website and coding agents read every engine from its card; the rendered README is the page
people read. [`_template/card.yaml`](_template/card.yaml) documents every key; in short:

- **`title`** (the engine's name, as its folder is named), **`summary`** (one line, at most 120 characters), **`origin`**, **`contributor`**
  (`name`, which names the folder, and `repository`), **`license`** (SPDX id) and **`features`**
  (any of `openai-api`, `tool-calls`, `vision`, `speculative`).
- **`source`**: the `repository` and 40-character commit `revision` that hold the engine's source,
  and optionally `path`, its folder there.
- **`requirements`**: the `platforms` it was built and run on, the `gpu_arch` it is compiled for,
  the `gpu_memory_gb` it needs, the `cuda` toolkit and optionally the `runtime` it links.
- **`build`** (optional, crit engines): the `command` that builds the source, as literal arguments
  run in its `engine/` folder (a first argument `python` is the Python crit runs in). `crit pull`
  runs it when it installs the engine; leave it out when the source runs as it is.
- **`downloads`** (optional): what to fetch besides the checkpoint, pinned by `revision` or the
  `sha256` of its `file`. A `drafter` is weights the engine loads beside the checkpoint: `crit pull`
  fetches it into its store, checks it file by file against card.lock.json's `downloads` (which
  `python -B tools/lock_download.py` writes from a local copy; a drafter pinned by the `sha256` of
  one `file` needs no lock rows) and hands its folder to the engine as `context.drafters`, in card
  order. An `artifact` (crit engines) is a prebuilt tar archive of what the build adds to `engine/`,
  one `file` checked by its `sha256`, with the `toolchain` it was built with and for: `platforms`,
  `gpu_arch`, the `cuda` (or, with `backend: hip`, `rocm`) version it was compiled with, and the
  `python` its extension modules are built for. `crit pull` unpacks the first artifact whose
  toolchain this machine matches (a driver that runs that CUDA version or a newer one, nvcc not
  needed) instead of running the build.
- **`checkpoints`**: the Hugging Face `repository` and `revision` of every model the engine measures
  or supports, keyed by model id; card.lock.json lists every file of each measured one with its size
  and SHA-256. A crit engine has exactly one, and its card.lock.json may publish its route under `routes`
  (written by the exporter), keyed by the model: the folder of the source that is its package (`path`, `engine` for an
  export), that folder's crit route digest as exported (`source_digest`, which `crit pull` checks) and
  the sealed run's `provenance`. `crit engine add --from` combines pulled engines into one on the user's machine. The website reads the checkpoint's base model, lab and quantization from Hugging Face,
  so a checkpoint whose model card names its `base_model` lands under the right model by itself.
- **`supports`** (optional): further pairs it runs that nobody has measured yet.
- **`derived_from`** (optional, written by the exporter): the crit-hub engine the run started from
  (`crit run create --from-engine`) or built onto (`--onto`), as `engine` (`<owner>/<name>`) and the `source` it pinned, so an
  improved, ported or adapted engine says where it came from.
- **`built`** (optional, written by the exporter from the run's `cost.json`): what building the engine
  took, as `hours`, `candidates`, `agent_tokens`, `api_usd` and the `agent`.
- **`results`**: for each GPU and model it was measured on, its `track` (`closed` or `open`,
  [CONTRIBUTING.md](../CONTRIBUTING.md#closed-and-open-tracks)), `measured_with`, `measured_on`, the
  `quality_mode` it was judged in, an optional `exactness`, the `hardware` it ran on, the six `stats`, optional `more`, an optional
  `throughput` by concurrency and its `evidence`; `by`, the GitHub account that measured it when that is
  not the contributor; and optional `reproductions`: the same GPU and model measured again with crit Eval
  on someone else's machine in the result's quality mode, each with its `by`, `measured_with`,
  `measured_on`, `quality_mode`, `hardware`, `stats` and its own `evidence` files, which its figures must
  be (`tools/add_result.py` adds both).
- **`readme`**: the README's sections as markdown blocks, rendered in this order: `intro`,
  `design`, `measured`, `checks`, `limits`, `build_and_chat`, the optional `benchmark` (left out, the
  standard Benchmark your machine: `crit pull`, `crit bench` and `crit hub report` for a crit engine,
  `crit eval run --url` and `tools/add_result.py` for an external one) and `credits`. The renderer adds the title, the credit (a note for a crit engine, a warning for an
  external one), the stats table and the facts: how each result was measured, its hardware and further figures,
  then requirements, checkpoints, downloads, source and license. The sections but `credits` hold no prose: tables,
  bullet lists and code blocks only (a bullet may run on over lines indented under it), which
  `tools/check_engines.py` enforces.

A GPU id is the card in lowercase, such as `rtx5090`; a model id is the model in lowercase and its
encoding, such as `qwen3.8-27b@NVFP4`. Reuse the ids other engines here already use so an engine
lands on the same page as the others for that GPU and model.
