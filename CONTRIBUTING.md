# Contributing an engine

Every working engine you add saves the next person from building it again. An engine is one folder,
`engines/<your account>/<name>/`, named after its design, for example `mtp7-device-confidence`.
Several designs can share a GPU and model, whether they were built with crit or not.

A crit engine is one model's: one checkpoint and one route, built for one GPU. A fast and an exact version are two
engines, and so is a port to another GPU with its own kernel tuning. Whoever wants several models behind one address
combines the engines on their own machine
([combining engines](https://github.com/crit-labs/crit/blob/main/docs/ROUTES.md#combining-engines)), so export a route
of a combined engine from its own run, as the engine it is. An external engine may list several checkpoints. The
[folder layout](engines/README.md) describes what goes in it; in short, you write one file,
`card.yaml`, and tools write the rest.

Keep model weights, builds, binaries, development scripts and full experiment records outside the
repository; the [.gitignore](.gitignore) uses a whitelist for published files.

## Who approves and merges

Anyone may open a pull request, from a fork; only the crit-labs maintainers merge. Your engine
folder is yours: `engines/<your account>/` is owned by your account in
[.github/CODEOWNERS](.github/CODEOWNERS), which `tools/codeowners.py` renders from the cards, and a
pull request that changes it, by anyone else, needs your approval of its latest commit before a
maintainer merges it. The `owners` check on every pull request checks that. Everything shared (the
engine index and template, schemas, tools, CI and `.github/`) is the maintainers'. Your account
names your folder, so your first engine is a pull request you open, or one you approve.

## The numbers

Every engine states the same [six stats](engines/README.md#stats): decode, prefill, time to first
token, perplexity against the reference, mean KL divergence and context. Figures measured with crit Eval are
compared with every other engine's on the same protocol, provided the result file `crit eval run`
wrote sits unchanged in the folder as `evidence/crit-eval.json`. Anything else, such as your own
benchmark or a leaderboard run, is shown as your own report, with its method, link and settings in
`evidence/self-reported.json` if you add it. A result may also state its throughput with several
requests at once, by concurrency (`throughput`): from crit Eval's concurrency part, which measures a
server that runs several requests at once, or as your own report.

Decode is reported sampled, never greedy: real requests sample. crit Eval measures it sampled from
crit-eval-v7; your own decode or throughput states the sampling it ran at (`sampling`), and a greedy
decode is not shown anywhere ([decode](engines/README.md#stats)).

crit Eval needs no crit engine:
[`crit eval run --url`](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#engines-behind-a-server)
measures any engine behind an OpenAI-compatible chat API, sending every prompt to
`/chat/completions`. Install it with `python -m pip install "crit-eval[reference]"` (the command is then
`crit-eval`) or with crit, and run it on the commit you pin:

```sh
crit eval probe --out device.json
crit eval run --url http://127.0.0.1:8000/v1 --model <model folder> --data <prepared Eval data> \
  --device device.json --context <the context the server was started with> --certify --out result.json
```

- **`--certify`** measures every stage and serves one request that fills the context your card will state. Without it a
  run stops where its time budget ends and never serves that context. `--profile hub`, for a server started with
  200,000 tokens, does the same with the settings fixed.
- **Quality** needs the reference's scores in the data first: `crit eval fetch` gets a published set, else
  `crit eval prepare` and `crit eval reference` make them
  ([guide](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md)). It also needs a server that scores fixed
  texts, as `crit serve` does; another server's result carries no perplexity or KL divergence, and its card says
  `null`.

Then copy `result.json` to `evidence/crit-eval.json`, unchanged. A failed gate refuses it, except the two that judge only
speed, `lower_context` and `generality`: their verdicts stay in the file, and the result goes on the open track
([speed gates](engines/README.md#provenance)).

## Closed and open tracks

Every result names its `track`, so a reader compares like with like, as MLPerf's closed and open divisions
and SPEC's base and peak do. The website shows the closed track by default.

- **closed**: measured with crit Eval in either quality mode at that mode's own protocol budget (no
  `--quality-budget` of its own), results compared within one mode; one configuration for every workload,
  loaded once for the run, with no settings per case or prompt length; and the checkpoint's own draft
  layers (its MTP head) as the only drafter where it has them, no drafter trained or picked elsewhere. A
  crit Eval result file that records `track.closed` checks what it can of this (`track.closed`: the quality
  mode at its budget, one engine load, a draft step no bigger than the checkpoint's own draft layers), and
  `tools/check_engines.py` refuses a closed result whose files do not qualify or record any failed gate; a file without those
  checks qualifies in `preserve` at preserve's budget only. The rest is your declaration.
- **open**: anything else the protocol allows: a budget of its own, other drafters, settings per case.

## Add a crit engine

1. **Export the source.** `python -B tools/export_engine.py source` verifies the candidate's seal
   and copies the runtime source and data you select, the configuration, dependency credits and the
   license texts into `<name>/` of a [crit-engines](https://github.com/crit-labs/crit-engines)
   checkout. Commit it there.
2. **Write the README text** as markdown with the sections of the
   [template](engines/_template/card.yaml): an intro, then `## Design`, `## Measured`,
   `## Checks`, `## Limits`, `## Build and chat`, optionally `## Benchmark your machine` (left out, the
   README gets the standard one: how to measure the engine with `crit bench` and add the result), and
   `## Credits`, each but Credits as tables, bullet lists and code blocks, no prose paragraphs. Measured opens
   with tables of every figure of the crit Eval result, so its bullets only add what a figure needs
   to be read right. Build and chat starts from
   `git clone https://github.com/crit-labs/crit-engines && git -C crit-engines checkout <crit-engines commit>`;
   the exporter fills in the commit.
3. **Export the entry.** `python -B tools/export_engine.py entry` writes the folder: card.yaml with
   your README's sections, pinned to the crit-engines commit; card.lock.json with the
   checkpoint's files, the sealed run's provenance and the engine's route (`engine/` and its route
   digest, which `crit pull` checks); and, for each `--eval attempt-N`, the
   candidate's sealed crit Eval result in `evidence/`, from which it fills the six stats, further
   figures and throughput by concurrency. A run built from or onto a crit-hub engine names it in
   `derived_from`; where the run's records do not lead to one, the exporter says so and you fill it in.
4. **Fill in the card**: summary, license, features and requirements, the `build` command when the
   source needs one (what `crit pull` runs in `engine/`), and any downloads: list a drafter's files
   with `python -B tools/lock_download.py engines/<owner>/<name> <drafter folder> --repository ...
   --revision ...`, and give a prebuilt artifact the `toolchain` it was built with.
5. **Render and check:** `python -B tools/card.py engines/<owner>/<name>` writes README.md;
   for your first engine, `python -B tools/codeowners.py` adds your account to
   [.github/CODEOWNERS](.github/CODEOWNERS); `python -B tools/check_engines.py` must pass.
6. Open one pull request to crit-engines with the source and, once it is merged, one to crit-hub
   with the entry pinned to the merged commit.

`--model-repo` and `--model-revision` name the checkpoint the run used, `--gpu` and `--model` what it
was measured on, and `--contributor` and `--contributor-repo` your account (which names the folder)
and the repository shown in the credit. See `python -B tools/export_engine.py entry --help`.

## Add an external engine

An engine built with any other toolkit is welcome. Its source stays in your repository, and
crit-hub records where it is, what it targets and what it measured.

1. Copy [`engines/_template/`](engines/_template/) to `engines/<your account>/<name>/` and set
   `origin: external`.
2. Pin your source to the full 40-character commit you built and measured, under `source`.
3. Fill in every key of card.yaml: its comments say what each one means. The README's sections go
   under `readme`, as tables, bullet lists and code blocks only, never prose paragraphs (Credits may be plain text); in
   **measured**, state the hardware, OS, toolchain, workload and protocol behind each number (a
   self-reported result also tables every figure it measured; crit Eval's are tabled for you), and in
   **credits**, the source's license, linked at the pinned commit.
4. In card.lock.json, list every file of each measured checkpoint with its size and SHA-256, and
   your toolchain and runtime prerequisites under `provenance`.
5. Add your evidence: `evidence/crit-eval.json` for crit Eval figures, or
   `evidence/self-reported.json` for your own, and list it with its SHA-256 under the result.
6. **Render and check:** `python -B tools/card.py engines/<owner>/<name>`, for your first engine
   `python -B tools/codeowners.py`, then `python -B tools/check_engines.py`.

The folder holds no source, binaries, test data, scripts or license texts; those stay with your
source. The rendered README opens with the external-engine notice: crit-hub has not reviewed the
code.

## Add your measurement of an engine

A second machine's numbers are worth more than any check: they show the engine's figures hold off its
author's machine. Measure it with crit Eval and add the result to its card, in one pull request:

```sh
crit pull <owner>/<name>
crit bench <owner>/<name> --data <a folder for crit Eval's data> --out result.json
crit hub report <owner>/<name> result.json --hub <your crit-hub checkout> --by <your GitHub account>
```

`crit hub report` runs `python -B tools/add_result.py engines/<owner>/<name> result.json --by <your
account>` in your checkout, which you can also run yourself on any crit Eval result (an external engine
measured with `crit eval run --url`). On a GPU and model the card measured, your result becomes a
**reproduction** of it (`reproductions`, with your account, hardware and figures), measured in the quality
mode the result was judged in (`crit bench` measures in it; with `crit eval run`, pass its `--quality-mode`); on
one it did not, a new **result** (with `by`), which leaves the card's `supports`. Your result file goes into `evidence/` as
the next `crit-eval-N.json`, unchanged, and every figure must be what it holds, as for the contributor's
own. The engine's folder is its contributor's: they approve the pull request
([Who approves and merges](#who-approves-and-merges)).

## Update an engine

Change the pinned `source.revision`, the results and anything else the new commit changes in one
change. A result describes the commit it was measured on, so a new commit brings new measurements
and a new `measured_on`, never the old figures carried over.
