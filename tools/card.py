"""An engine's card: card.yaml is the engine's single hand-written record, and README.md is rendered from it.

card.yaml holds what the engine is (summary, contributor, license, source pin, requirements,
downloads, checkpoints), what it measured (results, each with the six headline stats, more
figures and its evidence), and the README's prose as markdown block scalars under `readme`.
card.lock.json holds what tools write: the exact checkpoint files and how the engine was built.

    python -B tools/card.py engines/<owner>/<name> [...]          render README.md from card.yaml
    python -B tools/card.py --check engines/<owner>/<name> [...]  fail if README.md is out of date

Without a folder, every engine under engines/ is rendered or checked.
"""
import argparse
import json
import re
from pathlib import Path

import yaml

# The README's prose, in order: the card key and the heading it renders under (None: no heading).
SECTIONS = [
    ("intro", None),
    ("design", "Design"),
    ("measured", "Measured"),
    ("checks", "Checks"),
    ("limits", "Limits"),
    ("build_and_chat", "Build and chat"),
    ("benchmark", "Benchmark your machine"),
    ("credits", "Credits"),
]
REQUIRED_SECTIONS = {"intro", "design", "measured", "checks", "limits", "build_and_chat", "credits"}

# The six headline stats, in the order every page shows them.
STATS = ("decode_tok_s", "prefill_tok_s", "ttft_ms", "ppl", "kld_mean", "context_tokens")
# Further figures a result may give, shown after the stats.
MORE = ("long_context_decode_tok_s", "heldout_decode_tok_s", "host_ram_gib", "quality_budget_pct")
# A result's throughput with several requests at once: per concurrency, the requests' completion tokens per second
# together (results[].throughput, concurrency ascending).
THROUGHPUT = ("concurrency", "tok_s")

HEADER = "<!-- Rendered by tools/card.py from card.yaml: edit card.yaml, then run python -B tools/card.py on this folder. -->"
PLATFORMS = {"linux": "Linux", "wsl2": "WSL2", "windows": "Windows", "macos": "macOS"}


# ---------------------------------------------------------------------------------------------
# Reading and writing

class _Dumper(yaml.SafeDumper):
    pass


def _str(dumper, value):
    # Prose as block scalars: markdown stays readable and needs no escaping.
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_Dumper.add_representer(str, _str)


# Editors that read this modeline (the YAML language server) check the card against the schema as you type.
MODELINE = "# yaml-language-server: $schema=../../../schemas/card.schema.json\n"


def dumps(card):
    return MODELINE + yaml.dump(card, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=4096, default_flow_style=False)


def load(folder):
    return yaml.safe_load((Path(folder) / "card.yaml").read_text(encoding="utf-8"))


def load_lock(folder):
    path = Path(folder) / "card.lock.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def write(folder, card, lock=None):
    folder = Path(folder)
    text = dumps(card)
    if yaml.safe_load(text) != card:
        raise ValueError("card.yaml would not read back as written (trailing spaces or tabs in the prose?)")
    (folder / "card.yaml").write_text(text, encoding="utf-8", newline="\n")
    if lock is not None:
        (folder / "card.lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8", newline="\n")


def split_readme(text):
    """A README's title and its prose sections, keyed as in SECTIONS. The credit block under the
    title (a GitHub alert) is dropped: the card renders it. Unknown headings raise."""
    headings = {heading: key for key, heading in SECTIONS if heading}
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or not lines[0].startswith("# "):
        raise ValueError("The README must open with a '# ' title")
    title = lines[0][2:].strip()
    body = lines[1:]
    while body and (not body[0].strip() or body[0].startswith(">")):
        body = body[1:]
    sections, key, current, fenced = {}, "intro", [], False
    for line in body:
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if not fenced and line.startswith("## "):
            sections[key] = "\n".join(current).strip("\n")
            name = line[3:].strip()
            if name not in headings:
                raise ValueError(f"Unknown README section: {name}")
            key, current = headings[name], []
            continue
        current.append(line)
    sections[key] = "\n".join(current).strip("\n")
    return title, {k: v + "\n" for k, _ in SECTIONS if (v := sections.get(k))}


# ---------------------------------------------------------------------------------------------
# Rendering

# A card's sections hold no prose: only tables, bullet or numbered lists, code blocks, headings, images and rules.
# Credits, a line or two of links, may be plain text.
PROSE_SECTIONS = {"credits"}
LIST_ITEM = re.compile(r"(?:[-*+]|[0-9]+[.)])(?: |$)")
NOT_PROSE = re.compile(r"\||#{1,6}(?: |$)|!\[[^\]]*\]\([^)]*\)$|(?:-{3,}|\*{3,}|_{3,})$")


def prose(text):
    """The lines of a card section's markdown that are prose: any line outside a table, a list, a code block, a
    heading, an image or a rule. A list item may run on over lines indented under it, and hold a code block."""
    found, fence, listed = [], None, False
    for line in text.splitlines():
        bare = line.strip()
        if fence:
            if bare.startswith(fence):
                fence = None
            continue
        if bare.startswith(("```", "~~~")):
            fence = bare[:3]
            continue
        if not bare:
            continue
        if LIST_ITEM.match(bare) and (line == line.lstrip() or listed):
            listed = True
        elif listed and line[:2] == "  ":
            pass
        elif line == line.lstrip() and NOT_PROSE.match(bare):
            listed = False
        else:
            found.append(bare)
            listed = False
    return found


def number(value):
    return f"{value:,}"


def figure(value, unit=""):
    if value is None:
        return "–"
    if isinstance(value, list):
        return f"{number(value[0])}–{number(value[1])}{unit}"
    return f"{number(value)}{unit}"


def ppl_cell(ppl):
    """The perplexity tile: the change against the reference when measured, else the absolute value."""
    if not ppl:
        return "–", "Perplexity vs reference"
    if "vs_reference" in ppl:
        return f"{(ppl['vs_reference'] - 1) * 100:+.1f}%", "Perplexity vs reference"
    return f"{ppl['absolute']:g}", "Perplexity (absolute)"


def ttft(value):
    """A time to first token in ms, or in s from one second on: 150 ms, 1.61 s."""
    if value is None:
        return "–"
    high = value[1] if isinstance(value, list) else value
    if high < 1000:
        return figure(value, " ms")
    return figure([round(v / 1000, 3) for v in value] if isinstance(value, list) else round(value / 1000, 3), " s")


def decode(result):
    """A result's decode, which crit-hub reports only sampled, never greedy: a crit Eval result's from v7 on (its
    sampled suite), and a self-reported one that states the sampling it ran at. A crit Eval result through v6
    measured decode greedily only, and a self-reported decode that states no sampling may be greedy: None."""
    how = result.get("measured_with")
    if sampled_eval(how) or (not crit_eval(how) and result.get("sampling")):
        return (result.get("stats") or {}).get("decode_tok_s")
    return None


COLUMNS = ("GPU · model", "Quality mode", "Decode (sampled)", "Prefill", "TTFT", "Perplexity", "Mean KL divergence", "Context")


def pair(result):
    return f"{result['gpu']} · {result['model']}"


def mode_label(mode):
    """A quality mode as tables show it: its label, or its id alone when the list does not hold it."""
    return (quality_modes().get(mode) or {}).get("label", str(mode))


def stat_cells(result):
    """One result's row of the stats table: its GPU and model, the quality mode it was judged in (figures judged
    in different modes do not compare) with the exactness the engine asked of its rows where the result states it,
    then the headline stats, decode sampled."""
    stats = result.get("stats") or {}
    ppl, ppl_label = ppl_cell(stats.get("ppl"))
    rows = rows_text(result)
    return [
        pair(result),
        mode_label(quality_mode(result)) + (f" ({rows})" if rows else ""),
        figure(decode(result), " tok/s"),
        figure(stats.get("prefill_tok_s"), " tok/s"),
        ttft(stats.get("ttft_ms")),
        ppl if ppl == "–" else f"{ppl} {'vs reference' if ppl_label.endswith('reference') else '(absolute)'}",
        figure(stats.get("kld_mean")),
        figure(stats.get("context_tokens"), " tok"),
    ]


def more_text(more):
    """The further figures, but the quality budget used (the quality mode's line shows it)."""
    parts = []
    if more.get("long_context_decode_tok_s") is not None:
        parts.append(f"long-context decode {figure(more['long_context_decode_tok_s'], ' tok/s')}")
    if more.get("heldout_decode_tok_s") is not None:
        parts.append(f"held-out decode {figure(more['heldout_decode_tok_s'], ' tok/s')}")
    if more.get("host_ram_gib") is not None:
        parts.append(f"{more['host_ram_gib']} GiB host RAM")
    return " · ".join(parts)


# What each track fixes (CONTRIBUTING.md, Closed and open tracks).
TRACK_TEXT = {"closed": "closed: either quality mode at its protocol budget, one configuration for every workload, and the "
                        "checkpoint's own draft layers as its only drafter",
              "open": "open: any choice the protocol allows (a budget of its own, drafter, settings per case)"}


def reproductions(result):
    """A result's reproductions as results of its GPU and model, each labelled by who measured it."""
    return [{**rep, "gpu": result["gpu"], "model": result["model"]} for rep in result.get("reproductions") or []]


def stats_table(results):
    """The stats as one markdown table, the stats in bold beside the quality mode each was judged in. The subheader
    names the GPU and model, so only an engine measured on several, or reproduced, opens each row with its GPU and
    model (and who reproduced it)."""
    rows = []
    for r in results:
        rows.append(stat_cells(r))
        rows += [[f"{pair(rep)}, reproduced by {rep['by']}"] + stat_cells(rep)[1:] for rep in reproductions(r)]
    first = 0 if len(rows) > 1 else 1
    return "\n".join([
        "| " + " | ".join(COLUMNS[first:]) + " |",
        "|" + "|".join(" :--- " if i == 0 else " :---: " for i in range(len(COLUMNS)) if i >= first) + "|",
        *("| " + " | ".join(([row[0]] if first == 0 else []) + [row[1]]
                            + [f"**{v}**" if v != "–" else v for v in row[2:]]) + " |"
          for row in rows),
    ])


def eval_protocol(measured_with):
    """A crit Eval protocol id, read: {series, order, sampled}, or None for anything else. Through crit-eval-v7
    the ids count up on their own (crit-eval-v6, v6.1, v7); from crit-eval-v0.1.0 (v8, renamed) they follow
    crit-eval's version, X.Y.Z. Figures compare within a series (series): one major of the old ids, and of the
    new one minor before 1.0 and one major after. order sorts protocols oldest first. sampled: the headline
    decode is the sampled one, from v7 on; through v6 Eval measures decode greedily."""
    old = re.fullmatch(r"crit-eval-v([1-9][0-9]*)(\.[0-9]+)?", str(measured_with))
    if old:
        major = int(old.group(1))
        return {"series": f"crit-eval-v{major}", "order": (0, major, 0), "sampled": major >= 7}
    new = re.fullmatch(r"crit-eval-v([0-9]+)\.([0-9]+)\.[0-9]+", str(measured_with))
    if new:
        major, minor = int(new.group(1)), int(new.group(2))
        return {"series": f"crit-eval-v0.{minor}" if major == 0 else f"crit-eval-v{major}",
                "order": (1, major, minor if major == 0 else 0), "sampled": True}
    return None


def crit_eval(measured_with):
    return eval_protocol(measured_with) is not None


def sampled_eval(measured_with):
    """A crit Eval protocol whose headline decode is the sampled one (from v7)."""
    protocol = eval_protocol(measured_with)
    return bool(protocol and protocol["sampled"])


def all_sampled(measured_with):
    """A crit Eval protocol whose every decode figure is sampled (from crit-eval-v0.8.0): the held-out prompts, each
    long-context curve point and each concurrency level too. Before it those decoded greedily, and crit-hub reports
    no greedy decode."""
    protocol = eval_protocol(measured_with)
    return bool(protocol and protocol["order"] >= (1, 0, 8))


# The quality modes crit-hub knows, in the order pages show them: schemas/quality-modes.yaml.
MODES_FILE = Path(__file__).resolve().parent.parent / "schemas" / "quality-modes.yaml"
_modes = None


def quality_modes():
    """{mode: {label, summary}} from schemas/quality-modes.yaml, the one place modes are named."""
    global _modes
    if _modes is None:
        _modes = yaml.safe_load(MODES_FILE.read_text(encoding="utf-8")) if MODES_FILE.is_file() else {}
    return _modes


def evidence_mode(data):
    """The quality mode a crit Eval result file was judged in: its requirements.quality_mode (None when it records
    none, which tools/check_engines.py refuses)."""
    return ((data.get("requirements") or {}) if isinstance(data, dict) else {}).get("quality_mode")


def throughput_score(data, clients):
    """A crit Eval result file's aggregate tokens per second at `clients` requests at once: its concurrency part's
    level, None when it measured none or the level did not qualify."""
    levels = ((data.get("concurrency") or {}).get("levels") or {}) if isinstance(data, dict) else {}
    level = levels.get(str(clients)) if isinstance(levels, dict) else None
    return level.get("aggregate_tps") if isinstance(level, dict) and level.get("qualified") else None


def served_context(data):
    """The context a crit Eval result file served in full: its required context where the curve measured that point,
    None where it did not (a run without --certify never serves it)."""
    context = (data.get("context") or {}) if isinstance(data, dict) else {}
    tokens = context.get("tokens")
    point = (context.get("points") or {}).get(str(tokens))
    return tokens if isinstance(point, dict) and point.get("status") == "measured" else None


def worst_quality(data, field):
    """The worst path's figure in a crit Eval result's quality section. Perplexity counts only the served paths
    when the result has them: from crit-eval-v0.2.1 prompt positions report a perplexity ratio that KLD judges."""
    sets = {name: s for name, s in (((data.get("quality") or {}).get("sets") or {}) if isinstance(data, dict) else {}).items()
            if isinstance(s, dict)}
    if field == "ppl_ratio" and any(name.endswith("/served") for name in sets):
        sets = {name: s for name, s in sets.items() if name.endswith("/served")}
    values = [s.get(field) for s in sets.values()]
    values = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return max(values) if values else None


def quality_mode(result):
    """The quality mode a card's result was judged in: its quality_mode, which every result states."""
    return result.get("quality_mode")


# The exactness an engine asks of its rows, from the least exact (crit's kernels/README.md#exactness): what a row's
# bits may depend on. A result may state the levels it was measured at, one for the decode rows and one for the
# prompt rows; for the decode rows exact is written row-exact.
EXACTNESS_LEVELS = ("repeatable", "row-exact", "exact", "declared")
DECODE_LEVELS = ("repeatable", "row-exact", "declared")
EXACTNESS_URL = "https://github.com/crit-labs/crit/blob/main/kernels/README.md#exactness"


def exactness_problem(value):
    """Why `value` is not a result's exactness, {decode: LEVEL, prompt: LEVEL} (None when it is one)."""
    if isinstance(value, dict) and set(value) == {"decode", "prompt"} and value["decode"] in DECODE_LEVELS \
            and value["prompt"] in EXACTNESS_LEVELS:
        return None
    return (f"exactness is {{decode: LEVEL, prompt: LEVEL}}, the levels the engine asked of its rows: decode one of "
            f"{', '.join(DECODE_LEVELS)}, prompt one of {', '.join(EXACTNESS_LEVELS)}; not {value!r}")


def rows_text(result):
    """The exactness a result's engine asked of its rows, as pages show it beside the quality mode: rows: decode
    row-exact, prompt exact. None where the result states none (or none that tools/check_engines.py accepts)."""
    asked = result.get("exactness")
    if "exactness" not in result or exactness_problem(asked):
        return None
    return f"rows: decode {asked['decode']}, prompt {asked['prompt']}"


def mode_text(mode):
    """A mode as pages show it: its label and summary, or its id alone when the list does not hold it."""
    about = quality_modes().get(mode) or {}
    return f"{about.get('label', mode)}: {about['summary']}" if about.get("summary") else str(mode)


def sampled_text(sampling):
    """How a crit-eval-v7 or sampled self-reported decode was sampled: at the model's defaults, or the settings and
    why they differ."""
    if not sampling:
        return "decode sampled at the model's defaults"
    settings = ", ".join(f"{key} {value}" for key, value in sampling["settings"].items())
    why = "a user override, not the model's defaults" if sampling["source"] == "override" else "the protocol default"
    return f"decode sampled at {settings}: {why}"


def throughput_text(result):
    """A result's throughput by concurrency and where it came from: 812.3 tok/s at concurrency 4 · 1,520.4 tok/s
    at concurrency 8 (aggregate of the concurrent requests; crit Eval). A result not measured with crit Eval is the
    contributor's own report, so its throughput is self-reported."""
    levels = " · ".join(f"{figure(t['tok_s'], ' tok/s')} at concurrency {t['concurrency']}" for t in result["throughput"])
    source = "crit Eval" if crit_eval(result["measured_with"]) else "self-reported"
    return f"{levels} (aggregate of the concurrent requests; {source})"


def measured(results):
    """The facts each result adds under the stats table: how it was measured and from which evidence, the
    quality mode it was judged in, the hardware it ran on, its further figures and its throughput by concurrency.
    With several results, each names its GPU and model."""
    lines = []
    for result in results:
        named = f" ({pair(result)})" if len(results) > 1 else ""
        label = lambda name: f"- **{name}**{named}: " if named else f"- **{name}:** "
        how = result["measured_with"]
        how = (f"crit Eval ({how}, " + (sampled_text(result.get("sampling")) if sampled_eval(how) else "no sampled decode") + ")"
               if crit_eval(how) else f"self-reported ({how}" + (f"; {sampled_text(result['sampling'])}"
                                                                   if result.get("sampling") else "") + ")")
        files = [f"[{Path(e['file']).name}]({e['file']})" for e in result.get("evidence") or []]
        by = f"by [{result['by']}](https://github.com/{result['by']}), " if result.get("by") else ""
        lines.append(label("Measured with") + by + " · ".join([how] + files))
        if result.get("track"):
            lines.append(label("Track") + TRACK_TEXT[result["track"]])
        mode = quality_mode(result)
        budget = (result.get("more") or {}).get("quality_budget_pct")
        # Perplexity and KL divergence are judged against the mode's own budget (speed's is wider, and raised
        # per text to the reference's spread), so the share of it the worst path uses says whether they are in it.
        used = f"; the worst path uses {budget}% of its quality budget" if budget is not None else ""
        # The levels the engine asked of its rows when it was measured, where the result states them.
        rows = rows_text(result)
        rows = f"; {rows} ([exactness]({EXACTNESS_URL}))" if rows else ""
        lines.append(label("Quality mode") + mode_text(mode) + used + rows)
        if result.get("hardware"):
            lines.append(label("Hardware") + result["hardware"])
        more = more_text(result.get("more") or {})
        if more:
            lines.append(label("Further figures") + more)
        if result.get("throughput"):
            lines.append(label("Throughput") + throughput_text(result))
        for rep in reproductions(result):
            files = [f"[{Path(e['file']).name}]({e['file']})" for e in rep["evidence"]]
            how = f"crit Eval ({rep['measured_with']}, " + (sampled_text(rep.get("sampling")) if sampled_eval(
                rep["measured_with"]) else "no sampled decode") + ")"
            lines.append(label("Reproduced") + f"by [{rep['by']}](https://github.com/{rep['by']}) on "
                         f"{rep['measured_on']} in quality mode {mode_label(quality_mode(rep))}, " + " · ".join([how] + files)
                         + (f"; {rep['hardware']}" if rep.get("hardware") else ""))
    return lines


def hardware(host):
    """One line naming the machine a crit Eval result ran on, from its `host`, as crit Eval's own report
    says it (crit_eval.run.host.summary); None when the result records no hardware (before crit Eval did)."""
    if not isinstance(host, dict) or not (host.get("os") or host.get("cpu") or host.get("gpus")):
        return None
    gib = lambda n: f"{n / 1024 ** 3:.0f} GiB"
    system = host.get("os") or {}
    parts = [(system.get("distribution") or " ".join(filter(None, (system.get("system"), system.get("release")))))
             + (" (WSL)" if system.get("wsl") else "") or host.get("platform") or "unknown host"]
    processor = host.get("cpu") or {}
    if processor.get("model"):
        cores = "/".join(str(n) for n in (processor.get("physical_cores"), processor.get("logical_cores")) if n)
        parts.append(processor["model"] + (f" ({cores} cores)" if cores else ""))
    if host.get("memory_total_bytes"):
        parts.append(gib(host["memory_total_bytes"]) + " RAM")
    for gpu in host.get("gpus") or []:
        link = gpu.get("pcie") or {}
        text = gpu.get("name") or "GPU"
        if gpu.get("memory_total_bytes"):
            text += " " + gib(gpu["memory_total_bytes"])
        if link.get("gen_max"):
            text += f", PCIe {link['gen_max']}.0 x{link.get('width_max') or '?'}"
            if link.get("gen_gpu_max") and link["gen_gpu_max"] > link["gen_max"]:
                text += f" (GPU supports {link['gen_gpu_max']}.0)"
        parts.append(text)
    return "; ".join(parts)


def short(revision):
    return revision[:8]


# requirements.backend -> (version field, label); cuda when the card names no backend.
TOOLKITS = {"cuda": ("cuda", "CUDA"), "hip": ("rocm", "ROCm"), "metal": ("metal", "Metal"), "vulkan": ("vulkan", "Vulkan")}


def toolkit(requirements):
    field, label = TOOLKITS.get(requirements.get("backend", "cuda"), TOOLKITS["cuda"])
    return f"{label} {requirements.get(field)}"


def facts(card):
    lines = measured(card.get("results") or [])
    r = card.get("requirements") or {}
    if r:
        parts = [", ".join(PLATFORMS.get(p, p) for p in r.get("platforms", [])), ", ".join(r.get("gpu_arch", [])),
                 f"{r.get('gpu_memory_gb')} GB GPU memory", toolkit(r), r.get("runtime")]
        lines.append("- **Requires:** " + " · ".join(p for p in parts if p))
    for model, c in (card.get("checkpoints") or {}).items():
        lines.append(f"- **Checkpoint** (`{model}`): [`{c['repository']}`](https://huggingface.co/{c['repository']}/tree/{c['revision']}) "
                     f"at `{short(c['revision'])}`")
    for d in card.get("downloads") or []:
        where = f"https://huggingface.co/{d['repository']}/tree/{d.get('revision', 'main')}" + (f"/{d['path']}" if d.get("path") else "")
        size = f", about {d['size_gb']} GB" if d.get("size_gb") else ""
        note = f": {d['note']}" if d.get("note") else ""
        built = d.get("toolchain")
        kind = d["kind"] if not built else f"{d['kind']}, built for " + " · ".join(p for p in (
            ", ".join(PLATFORMS.get(p, p) for p in built.get("platforms", [])), ", ".join(built.get("gpu_arch", [])),
            toolkit(built), f"Python {built['python']}" if built.get("python") else None) if p)
        lines.append(f"- **Download** ({kind}): [`{d['repository']}" + (f"/{d['path']}" if d.get("path") else "") + f"`]({where}){size}{note}")
    s = card["source"]
    at = f"/{s['path']}" if s.get("path") else ""
    shown = s["repository"].split("://", 1)[1].split("/", 1)[1].rstrip("/")
    lines.append(f"- **Source:** [{shown}{at} @ `{short(s['revision'])}`]({s['repository'].rstrip('/')}/tree/{s['revision']}{at})")
    derived = card.get("derived_from")
    if derived:
        origin = derived["source"]
        origin_at = f"/{origin['path']}" if origin.get("path") else ""
        lines.append(f"- **Derived from:** [{derived['engine']}](../../{derived['engine']}/README.md), source "
                     f"[`{short(origin['revision'])}`]({origin['repository'].rstrip('/')}/tree/{origin['revision']}{origin_at})")
    built = card.get("built")
    if built:
        parts = []
        if built.get("hours") is not None:
            parts.append(f"{built['hours']:g} h")
        if built.get("candidates") is not None:
            parts.append(f"{built['candidates']} candidates")
        if built.get("agent_tokens") is not None:
            parts.append(f"{tokens(built['agent_tokens'])} agent tokens")
        if built.get("api_usd") is not None:
            parts.append(f"${built['api_usd']:,.2f} API-equivalent")
        if built.get("agent"):
            parts.append(f"by {built['agent']}")
        lines.append("- **Built:** " + " · ".join(parts))
    lines.append(f"- **License:** {card['license']}")
    return "\n".join(lines)


def tokens(count):
    """155,700,000 as 155.7M, 42,900 as 42.9K."""
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


def credit(card):
    """The box under the title, the same for every engine but its kind: a note for a crit engine, a
    warning for an external one, whose source crit-hub has not reviewed. The source pin is in the facts."""
    c = card["contributor"]
    # The name links to whoever owns the contributor's repository on GitHub.
    owner = c["repository"].split("://", 1)[1].split("/")[1]
    line = f"> **Contributed by** [{c['name']}](https://github.com/{owner})"
    if card["origin"] == "crit":
        return "> [!NOTE]\n" + line
    return "> [!WARNING]\n" + line + "\n>\n> External engine: crit-hub has not reviewed its source. Read it before you build or run it."


# ---------------------------------------------------------------------------------------------
# Charts: SVGs drawn from a result's crit Eval file, written next to the README under charts/ and
# shown in its Measured section: decode by context above the prose, decode by workload below it. The website shows the same files in its own colors.

CHART_STYLE = """<style>
svg { font-family: -apple-system, 'Segoe UI', Inter, Helvetica, Arial, sans-serif; }
.title { fill: #1f1b1c; font-size: 14px; font-weight: 600; }
.subtitle, .tick { fill: #6b6466; font-size: 12px; }
.cat { fill: #4a4446; font-size: 12.5px; }
.value { fill: #1f1b1c; font-size: 12.5px; font-weight: 600; }
.grid { stroke: #e6e1dc; stroke-width: 1; }
.axis { stroke: #cfc8c2; stroke-width: 1; }
.line { fill: none; stroke: #c4513e; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.dot, .bar { fill: #c4513e; }
.dot { stroke: #ffffff; stroke-width: 2; }
@media (prefers-color-scheme: dark) {
  .title, .value { fill: #f5f1e8; } .subtitle, .tick { fill: #8a8385; } .cat { fill: #b9b2ae; }
  .grid { stroke: #2a2a2a; } .axis { stroke: #3a3a3a; } .line { stroke: #dc6652; } .dot, .bar { fill: #dc6652; } .dot { stroke: #0d1117; }
}
</style>"""
CHART_W = 640


def _esc(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _svg(title, subtitle, height, body):
    """A chart: its title and subtitle on top, then the plot; theme-aware for GitHub, plain classes for the website."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {CHART_W} {height}" role="img" aria-label="{_esc(title)}">'
            f"<title>{_esc(title)}</title>{CHART_STYLE}"
            f'<text x="0" y="16" class="title">{_esc(title)}</text><text x="0" y="36" class="subtitle">{_esc(subtitle)}</text>'
            f"{body}</svg>\n")


def _step(top, ticks=5):
    return next((s for s in (0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000) if top / s <= ticks), 5000)


def _tick(value):
    return f"{value:,.0f}" if value == int(value) else f"{value:g}"


def bars_chart(title, subtitle, rows, unit_text):
    """Horizontal bars from zero, one per (label, value), each with its value in text ink."""
    left, right, top, row = 120, 140, 52, 30
    plot = len(rows) * row
    peak = max(v for _, v in rows) * 1.1
    step = _step(peak)
    hi = -(-peak // step) * step
    x = lambda v: left + (CHART_W - left - right) * v / hi
    body = []
    v = 0.0
    while v <= hi + 1e-9:
        body.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top - 4}" y2="{top + plot}" class="{"axis" if v == 0 else "grid"}"/>'
                    f'<text x="{x(v):.1f}" y="{top + plot + 18}" class="tick" text-anchor="middle">{_tick(v)}</text>')
        v += step
    for i, (label, value) in enumerate(rows):
        y = top + i * row + 6
        body.append(f'<text x="{left - 10}" y="{y + 13}" class="cat" text-anchor="end">{_esc(label)}</text>'
                    f'<rect x="{left}" y="{y}" width="{max(2.0, x(value) - left):.1f}" height="18" rx="4" class="bar"/>'
                    f'<text x="{x(value) + 8:.1f}" y="{y + 13}" class="value">{unit_text(value)}</text>')
    return _svg(title, subtitle, top + plot + 28, "".join(body))


def line_chart(title, subtitle, points):
    """A line over evenly spaced x labels (each context doubles the last), from zero, each point labelled."""
    left, right, top, bottom, inset = 48, 16, 64, 30, 28
    height = 250
    peak = max(v for _, v in points) * 1.15
    step = _step(peak)
    hi = -(-peak // step) * step
    x = lambda i: left + inset + i * (CHART_W - left - right - 2 * inset) / max(1, len(points) - 1)
    y = lambda v: top + (height - top - bottom) * (1 - v / hi)
    body = []
    v = 0.0
    while v <= hi + 1e-9:
        body.append(f'<line x1="{left}" x2="{CHART_W - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="{"axis" if v == 0 else "grid"}"/>'
                    f'<text x="{left - 10}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">{_tick(v)}</text>')
        v += step
    body.append('<path d="' + " ".join(f"{'L' if i else 'M'}{x(i):.1f} {y(val):.1f}" for i, (_, val) in enumerate(points)) + '" class="line"/>')
    for i, (label, val) in enumerate(points):
        body.append(f'<circle cx="{x(i):.1f}" cy="{y(val):.1f}" r="4.5" class="dot"/>'
                    f'<text x="{x(i):.1f}" y="{y(val) - 12:.1f}" class="value" text-anchor="middle">{val:.1f}</text>'
                    f'<text x="{x(i):.1f}" y="{height - 8}" class="tick" text-anchor="middle">{_esc(label)}</text>')
    return _svg(title, subtitle, height, "".join(body))


def _context(tokens):
    return f"{tokens // 1024}K" if tokens >= 1024 and tokens % 1024 == 0 else f"{tokens:,}"


def result_charts(data):
    """The charts one crit Eval result file gives, by file name: decode by context and decode by workload, both
    sampled decode (a file whose curve or speed cases decoded greedily gives no such chart)."""
    charts = {}
    points = [] if not all_sampled(data.get("protocol")) else sorted((p["context"], p["decode_tps"]) for p in ((((data.get("status") or {}).get("kpis") or {}).get("context") or {})
                    .get("points") or {}).values() if isinstance(p.get("context"), int) and isinstance(p.get("decode_tps"), (int, float)))
    if len(points) >= 2:
        charts["decode-by-context.svg"] = line_chart("Decode by context", "tok/s, one request at each context length (crit Eval)",
                                                     [(_context(c), v) for c, v in points])
    sampled = data.get("sampled_speed") or {}
    suite = sampled if sampled.get("status") == "measured" and sampled.get("decode_score") else {}
    cases = [(name, c) for name, c in (suite.get("cases") or {}).items() if isinstance(c, dict) and isinstance(c.get("decode_tps"), (int, float))]
    if cases:
        charts["decode-by-workload.svg"] = bars_chart("Decode by workload", "tok/s per crit Eval speed case, sampled decode",
                                                      [(n, c["decode_tps"]) for n, c in cases], lambda v: f"{v:,.1f} tok/s")
    return charts


def _num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _ms(value):
    return f"{value / 1000:,.1f} s" if value >= 1000 else f"{value:,.0f} ms"


def _tps(value):
    return f"{value:,.1f} tok/s" if value < 1000 else f"{value:,.0f} tok/s"


def _start(start):
    """crit Eval's start (its result's `start`): the seconds, cold or warm where the engine said, and its longest
    phases and plugins."""
    kind = {True: ", cold (built its kernels or plugin files)", False: ", warm"}.get(start.get("cold"), "")
    parts = sorted(((name, value) for name, value in (start.get("phases") or {}).items() if _num(value)),
                   key=lambda item: -item[1])[:2]
    parts += sorted(((name, value) for name, value in (start.get("plugins") or {}).items() if _num(value)),
                    key=lambda item: -item[1])[:2]
    shown = ", ".join(f"{name} {value:,.1f} s" for name, value in parts if value >= .05)
    return f"{start['seconds']:,.1f} s{kind}" + (f" ({shown})" if shown else "")


def _table(head, align, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "| " + " | ".join(align) + " |",
                      *("| " + " | ".join(row) + " |" for row in rows)])


def measurement_tables(data):
    """Every figure one crit Eval result file holds, as markdown tables: the measurements, then the speed cases
    and the context points. A figure the file lacks (an older protocol, a part not run) leaves its row out, and so
    does every greedy decode: crit-hub reports decode sampled only (all_sampled: a protocol before crit-eval-v0.8.0
    decoded its held-out prompts, curve points and whole requests greedily)."""
    g = lambda *keys: _dig(data, keys)
    every = all_sampled(data.get("protocol"))
    kpis = g("status", "kpis") or {}
    sampled = g("sampled_speed") or {}
    speculative = bool(g("engine", "speculative"))
    rows = []

    def row(name, value, *keys, fmt=None):
        v = _dig(value, keys) if keys else value
        if _num(v):
            rows.append((name, fmt(v) if fmt else str(v)))

    settings = sampled.get("sampling") or {}
    how = ", ".join(f"{k.replace('_', '-')} {v}" for k, v in settings.items())
    row(f"Decode, sampled ({how})" if how else "Decode, sampled", sampled, "decode_score", fmt=_tps)
    if speculative:
        row("Tokens per decode round, sampled", sampled, "tokens_per_round", fmt=lambda v: f"{v:.1f}")
    prefill = kpis.get("prefill") or {}
    if _num(prefill.get("score")):
        share = prefill.get("fraction_of_ceiling")
        rows.append(("Prefill", _tps(prefill["score"]) + (f", {share * 100:.0f}% of its ceiling" if _num(share) else "")))
    row("Time to first token", kpis, "ttft", "score_ms", fmt=_ms)
    if every:
        row("Whole requests, end to end", kpis, "end_to_end", "score", fmt=_tps)
        row("Held-out prompts, decode", kpis, "heldout", "decode_score", fmt=_tps)
        row("Long context, decode", data, "headroom", "context", "decode", "score", fmt=_tps)
    row("Long context, first token", data, "headroom", "context", "ttft", "score_ms", fmt=_ms)
    row("Follow-up turn, first token", kpis, "followup", "ttft_ms", fmt=_ms)
    ppl, kld = kpis.get("perplexity") or {}, kpis.get("kl_divergence") or {}
    on = lambda name: f" ({name})" if name else ""
    if _num(ppl.get("worst_ratio")):
        rows.append(("Perplexity vs reference, worst path", f"{(ppl['worst_ratio'] - 1) * 100:+.1f}%{on(ppl.get('worst_set'))}"))
    if _num(kld.get("worst_mean")):
        p99 = f", p99 {kld['worst_p99']:.2f}" if _num(kld.get("worst_p99")) else ""
        rows.append(("KL divergence, worst path", f"mean {kld['worst_mean']:.3f}{p99}{on(kld.get('worst_mean_set'))}"))
    if _num(kld.get("lowest_top1")):
        rows.append(("Top-1 agreement, lowest", f"{kld['lowest_top1'] * 100:.1f}%{on(kld.get('lowest_top1_set'))}"))
    budget = g("requirements", "quality_budget") or {}
    limits = [f"PPL ×{budget['ppl_ratio_max']}" if _num(budget.get("ppl_ratio_max")) else None,
              f"KLD mean {budget['kld_mean_max']}" if _num(budget.get("kld_mean_max")) else None,
              f"p99 {budget['kld_p99_max']}" if _num(budget.get("kld_p99_max")) else None]
    if _num(kld.get("budget_used")):
        rows.append(("Quality budget used", f"{kld['budget_used'] * 100:.0f}%{on(kld.get('budget_used_set'))}"))
    if any(limits):
        rows.append(("Quality budget", ", ".join(x for x in limits if x)))
    headroom = g("headroom") or {}
    if _num(headroom.get("step_ms")) and _num(headroom.get("pass_floor_ms")):
        share = f" ({headroom['pass_efficiency'] * 100:.0f}%)" if _num(headroom.get("pass_efficiency")) else ""
        rows.append(("Verify pass" if speculative else "Decode step",
                     f"{headroom['step_ms']:.1f} ms, against {headroom['pass_floor_ms']:.1f} ms of reads{share}"))
    draft, floor = _dig(headroom, ("projection", "draft_ms")), _dig(headroom, ("projection", "draft_floor_ms"))
    if speculative and _num(draft) and _num(floor):
        rows.append(("Draft step", f"{draft:.2f} ms, against {floor:.2f} ms of reads"))
    general = generality(data)
    if general:
        rows.append(("Held-out prompts against the baseline engine (generality)", general))
    row("Context", served_context(data), fmt=lambda v: f"{v:,} tokens")
    row("VRAM free at the full context", data, "context", "device_memory", "free_bytes", fmt=lambda v: f"{v / 1e9:.2f} GB")
    start = g("start") or {}
    if _num(start.get("seconds")):
        rows.append(("Engine start", _start(start)))
    else:
        row("Load time", data, "load_ms", fmt=_ms)
    tables = [_table(["Measurement", "Value"], [":---", "---:"], rows)] if rows else []

    cases = [(name, c) for name, c in (sampled.get("cases") or {}).items() if isinstance(c, dict) and _num(c.get("decode_tps"))]
    if cases:
        head = ["Speed case", "Prompt tokens", "Decode, sampled"] + (["Tokens per round"] if speculative else []) + ["First token"]
        cell = lambda v, f: f(v) if _num(v) else "–"
        tables.append(_table(head, [":---"] + ["---:"] * (len(head) - 1), [
            [name, cell(c.get("prompt_tokens"), lambda v: f"{v:,}"), _tps(c["decode_tps"])]
            + ([cell(c.get("tokens_per_round"), lambda v: f"{v:.1f}")] if speculative else [])
            + [cell(c.get("ttft_ms"), _ms)] for name, c in cases]))

    points = g("context", "points") or _dig(kpis, ("context", "points")) or {}
    points = sorted((p for p in points.values() if isinstance(p, dict) and isinstance(p.get("context"), int)), key=lambda p: p["context"])
    if points:
        cell = lambda v, f: f(v) if _num(v) else "–"
        # Before crit-eval-v0.8.0 a curve point's decode was greedy: those points show their first token and prefill.
        head = ["Context"] + (["Decode, sampled"] if every else []) + ["First token", "Prefill"] \
            + (["Tokens per round"] if speculative and every else [])
        tables.append(_table(head, [":---"] + ["---:"] * (len(head) - 1), [
            [f"{p['context']:,}"] + ([cell(p.get("decode_tps"), _tps)] if every else [])
            + [cell(p.get("ttft_ms"), _ms), cell(p.get("prefill_tps"), _tps)]
            + ([cell(p.get("tokens_per_round"), lambda v: f"{v:.1f}")] if speculative and every else []) for p in points]))
    return tables


def failed_gates(data):
    """A crit Eval result's failed gates, as (every one, those that keep a result off crit-hub). A speed gate compares
    an engine's speed with its own at a lower context (lower_context) or with its baseline's (generality) and says
    nothing about its output, so its verdict stays in the result file and refuses nothing. A lower_context that failed
    for another reason than a slower case (the engine did not open there, a case was not measured, its close kept
    device memory) is no speed verdict."""
    failed = [str(g.get("name")) for g in _dig(data, ("status", "gates")) or [] if isinstance(g, dict) and g.get("state") == "fail"]
    lower = _dig(data, ("context", "lower")) or {}
    speed = {"generality"} | ({"lower_context"} if lower.get("slower") and not lower.get("error") and not lower.get("unmeasured")
                              and _dig(lower, ("close", "returned")) is not False else set())
    return failed, [name for name in failed if name not in speed]


GENERALITY = {"pass": "passed", "fail": "failed"}


def generality(data):
    """What a result says of crit Eval's generality gate: its verdict, or that it was not measured and why, never blank
    for an unmeasured one. None for a result from before the gate measured both engines by turns (no `generality`)."""
    if not isinstance(data.get("generality"), dict):
        return None
    gate = next((g for g in _dig(data, ("status", "gates")) or [] if g.get("name") == "generality"), {})
    said = " ".join(str(gate.get("detail") or data["generality"].get("reason") or "no reason given").split())
    return f"{GENERALITY.get(gate.get('state'), 'not measured')}: {said}".replace("|", "/")


def _dig(value, keys):
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def eval_files(folder, card):
    """{result index: its first crit Eval result file, parsed} for each result measured with crit Eval."""
    found = {}
    for i, result in enumerate(card.get("results") or []):
        files = [e.get("file") for e in result.get("evidence") or [] if re.fullmatch(r"evidence/crit-eval[^/]*\.json", str(e.get("file")))]
        path = Path(folder) / files[0] if files else None
        if crit_eval(result.get("measured_with")) and path and path.is_file():
            found[i] = json.loads(path.read_text(encoding="utf-8"))
    return found


def measurements(folder, card):
    """The Measured section's tables: every figure of each result's crit Eval file, headed by its GPU and model
    when the engine has several results."""
    results = card.get("results") or []
    blocks = []
    for i, data in eval_files(folder, card).items():
        if len(results) > 1:
            blocks.append(f"### {pair(results[i])}")
        blocks += measurement_tables(data)
    return blocks


def charts(folder, card):
    """Every chart an engine's README shows, as {path under the folder: SVG}: for each result measured with
    crit Eval, from its first result file; under charts/<gpu>_<model>/ when the engine has several results."""
    found = {}
    results = card.get("results") or []
    for result in results:
        files = [e.get("file") for e in result.get("evidence") or [] if re.fullmatch(r"evidence/crit-eval[^/]*\.json", str(e.get("file")))]
        if not crit_eval(result.get("measured_with")) or not files:
            continue
        path = Path(folder) / files[0]
        if not path.is_file():
            continue
        prefix = "charts/" + (f"{result['gpu']}_{result['model']}/" if len(results) > 1 else "")
        for name, svg in result_charts(json.loads(path.read_text(encoding="utf-8"))).items():
            found[prefix + name] = svg
    return found


CHART_ALT = {"decode-by-context.svg": "Decode by context", "decode-by-workload.svg": "Decode by workload"}
# The charts that close the Measured section, after its tables and notes; the others open it.
CHARTS_AFTER = {"decode-by-workload.svg"}


def render(card, figures=(), tables=()):
    """README.md for a card: the engine's name, the GPUs and models it was measured on as a subheader, the
    credit, the stats table, the facts, then the sections, with its charts (paths) and the tables of every
    measurement (measurements()) opening the Measured section, before the card's own notes."""
    parts = [HEADER, "", f"# {card['title']}", ""]
    if card.get("results"):
        parts += ["### " + ", ".join(pair(r) for r in card["results"]), ""]
    parts += [credit(card), ""]
    if card.get("results"):
        parts += [stats_table(card["results"]), ""]
    parts += [facts(card), ""]
    readme = {**(card.get("readme") or {})}
    readme.setdefault("benchmark", benchmark(card))
    for key, heading in SECTIONS:
        if not readme.get(key) and not (key == "measured" and tables):
            continue
        if heading:
            # A rule between sections, as crit-hub's own README has: GitHub's headings alone leave little room.
            parts += ["---", "", f"## {heading}", ""]
        images = [f"![{CHART_ALT.get(Path(f).name, Path(f).stem)}]({f})" for f in figures] if key == "measured" else []
        before = [i for i, f in zip(images, figures) if Path(f).name not in CHARTS_AFTER]
        after = [i for i, f in zip(images, figures) if Path(f).name in CHARTS_AFTER]
        blocks = [*tables] if key == "measured" else []
        blocks += [readme[key].rstrip("\n")] if readme.get(key) else []
        parts += (before + [""] if before else []) + [b for block in blocks for b in (block, "")] + (after + [""] if after else [])
    return "\n".join(parts).rstrip("\n") + "\n"


def benchmark(card):
    """The README's standard tail when the card writes no Benchmark your machine of its own: how to measure the engine
    on your machine and add the result to this card, a reproduction of a GPU and model it measured or a new result."""
    # engines/<contributor>/<title>/ (tools/check_engines.py checks both)
    engine = f"{(card.get('contributor') or {}).get('name', '<owner>')}/{card.get('title', '<name>')}"
    if card.get("origin") == "crit":
        return f"""```sh
crit pull {engine}
crit bench {engine} --data <a folder for crit Eval's data> --out result.json
crit hub report {engine} result.json --hub <your crit-hub checkout> --by <your GitHub account>
```

- `crit bench` prepares crit Eval's data from the checkpoint `crit pull` installed, runs its speed suite (and quality
  where the data holds the reference's scores) and prints this card's stats beside yours
- `crit hub report` adds your result file under `evidence/` and to this card, as a reproduction of the GPU and model
  it measured or as a new result, for a pull request to crit-hub
"""
    return f"""```sh
crit eval run --url http://127.0.0.1:8000/v1 --model <the checkpoint> --data <prepared crit Eval data> --context <the server's context> --out result.json
python -B tools/add_result.py engines/{engine} result.json --by <your GitHub account>
```

- crit Eval measures any engine behind an OpenAI-compatible server
- `tools/add_result.py` adds your result file under `evidence/` and to this card, as a reproduction of the GPU and
  model it measured or as a new result, for a pull request to crit-hub
"""


def engine_folders(hub):
    return sorted(p for p in (Path(hub) / "engines").glob("*/*") if p.is_dir() and (p / "card.yaml").is_file())


def write_charts(folder, drawn):
    """Writes an engine's charts and removes any other SVG under its charts/."""
    folder = Path(folder)
    for old in (folder / "charts").rglob("*.svg") if (folder / "charts").is_dir() else []:
        if old.relative_to(folder).as_posix() not in drawn:
            old.unlink()
    for name, svg in drawn.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(svg, encoding="utf-8", newline="\n")


def stale_charts(folder, drawn):
    """The chart files that differ from what the card's evidence draws, missing or left over."""
    folder = Path(folder)
    on_disk = {p.relative_to(folder).as_posix() for p in (folder / "charts").rglob("*")} if (folder / "charts").is_dir() else set()
    on_disk = {p for p in on_disk if (folder / p).is_file()}
    wrong = [n for n, svg in drawn.items() if not (folder / n).is_file() or (folder / n).read_text(encoding="utf-8") != svg]
    return sorted(set(wrong) | (on_disk - set(drawn)))


def main(folders, check):
    stale = []
    for folder in folders:
        card = load(folder)
        drawn = charts(folder, card)
        text = render(card, list(drawn), measurements(folder, card))
        path = Path(folder) / "README.md"
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(path.as_posix())
            stale += [(Path(folder) / n).as_posix() for n in stale_charts(folder, drawn)]
        else:
            write_charts(folder, drawn)
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"rendered {path.as_posix()}" + (f" and {len(drawn)} chart(s)" if drawn else ""))
    if stale:
        raise SystemExit("README.md or charts out of date; run python -B tools/card.py on its folder:\n  " + "\n  ".join(stale))
    if check:
        print(f"{len(folders)} READMEs and their charts match their cards")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="*", help="engine folders (default: every engine under engines/)")
    p.add_argument("--check", action="store_true", help="fail if a README.md differs from its rendered card")
    args = p.parse_args()
    main([Path(f) for f in args.folders] or engine_folders("."), args.check)
