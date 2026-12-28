<div align="center">

<h1 align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/logo.png" width="88" alt="crit logo" /><br />
  crit-hub
</h1>

### Hugging Face for tailored inference engines. Don't rebuild an engine that already exists.

<p align="center">
  <a href="https://github.com/crit-labs/crit-hub#quick-start"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-docs.svg" alt="Docs" height="34" /></a>
  <a href="https://crit-hub.dev"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-website.svg" alt="Website" height="34" /></a>
  <a href="https://huggingface.co/crit-labs"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-huggingface.svg" alt="Hugging Face" height="34" /></a>
  <a href="https://github.com/crit-labs/crit-hub/releases"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-releases.svg" alt="Releases" height="34" /></a>
  <a href="https://github.com/crit-labs/crit-hub/blob/main/LICENSE"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-license.svg" alt="License" height="34" /></a>
</p>

</div>

---

<br>
<br>
<br>

## Summary

**`crit-hub` is a registry of bespoke inference engines, organized by GPU and model,
so you can find one built for your hardware and target LLM.**
> [!IMPORTANT]
> Tailored engines are scattered across personal repositories, forks and forum posts, and
> there is no Hugging Face for inference engines. crit-hub collects them in one place: each
> engine lives once in [`engines/<owner>/<engine>/`](engines/), the single source of truth: a
> `card.yaml` its README is rendered from. Each engine pins its source and the exact checkpoint it
> was built on, opens with the same six stats as every other (decode, prefill, time to first
> token, perplexity and KL divergence against the reference, context), and states its evidence,
> known limits and a link to the repository of whoever contributed it.
>
> Engines come from any toolkit, and every one links its source at a pinned commit. Those built
> with [crit](https://github.com/crit-labs/crit) keep their sealed source in
> [crit-engines](https://github.com/crit-labs/crit-engines); external engines link the contributor's repository and are
> marked as third-party code crit-hub has not reviewed.
> It is a registry, not a scoreboard: several designs can sit side by side for the same GPU
> and model, each documenting its own trade-offs.

---

## Quick start

Browse [crit-hub.dev](https://crit-hub.dev) or [engines/](engines/), or give this prompt to your coding agent and
name your GPU and target LLM:
```bash
Check github.com/crit-labs/crit-hub for an inference engine for my GPU and model, then build and run it.
```

An engine built with crit installs and runs in two commands. `crit pull` checks your machine against what the engine
requires, fetches its pinned source and the exact checkpoint, checks every file and builds it; `crit serve` gives you
an OpenAI-compatible API:
```sh
python -m pip install crit
crit pull OWNER/NAME
crit serve --engine OWNER/NAME
```

An external engine has its own build steps in its README. crit-hub has not reviewed its source, so read it first.

**Several models behind one address.** A crit engine here runs one model. Engines you pulled can answer from one
server, each under its own model name, or become routes of one engine of yours (`crit engine add --from`):
[One engine, many models](https://github.com/crit-labs/crit#one-engine-many-models) shows both.

Each engine's README opens with its six stats for every GPU and model it was measured on, then what it requires, the
exact Hugging Face checkpoint it runs, its pinned source, and how to build it and open chat. Its `card.yaml` holds the
same in a form your agent can read.

Nothing fits yet? Build one with [crit](https://github.com/crit-labs/crit) and [contribute](CONTRIBUTING.md) it.

---

## What `crit-hub` solves

Find what already exists. Stop rebuilding it.

**Discovery in one place 🔎**
> Today you can rarely tell whether an engine for your exact hardware and model exists.
> crit-hub makes that a lookup: every engine states the GPUs, models and exact checkpoints it
> runs in one `card.yaml`.

**A registry, not a scoreboard 📇**
> Engines are listed by what they target, not ranked against each other. Each one states
> the same six stats with their evidence, its own workload, checks and limits, so you can
> choose the design that fits your use rather than the one with the biggest number.

**A jump-off point for developers 🛠️**
> Every engine pins its complete source at a commit, in [crit-engines](https://github.com/crit-labs/crit-engines) or the
> contributor's repository, with its checkpoint pinned by SHA-256 and its toolchain recorded. Start from a working engine to improve it, port it to another GPU or adapt it
> to a related model, and follow the contributor's repository for its upstream work.

---

## Contributing

Every working engine you add saves the next person from building it again. An engine is one folder
with one hand-written file, `card.yaml`; [CONTRIBUTING.md](CONTRIBUTING.md) walks through it:

- **A crit engine:** `tools/export_engine.py` exports a sealed candidate's source into
  [crit-engines](https://github.com/crit-labs/crit-engines), then writes its card, pinned to that
  commit, with its six stats filled from its sealed crit Eval result.
- **An external engine:** copy [`engines/_template/`](engines/_template/), fill in its commented
  card, pin your source at a commit and add your evidence. `crit eval run --url` gives any engine
  behind an OpenAI-compatible API crit Eval figures.

Then `python -B tools/card.py` renders the README from the card, and `python -B tools/check_engines.py`
checks the folder. Anyone may open a pull request and the crit-labs maintainers merge; your engine
folder stays yours, and a change to it needs [your approval](CONTRIBUTING.md#who-approves-and-merges).

---

## License

Original content is licensed under [Apache-2.0](LICENSE). Engine source retains its own terms:
crit engines' dependency credits and license texts sit next to their source in
[crit-engines](https://github.com/crit-labs/crit-engines), and external engines' in their own repositories.
