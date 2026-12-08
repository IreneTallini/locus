#!/usr/bin/env python
"""Browse the run folders under an outputs root (backend of notebooks/results_reader.ipynb).

Every run (`<root>/<date>/<run>/.hydra/config.yaml`) is indexed by its hyperparameters and
exposed through cascading dropdowns; selecting a combination shows the run's metrics, Hydra
overrides, resolved config, logs (pipeline.log and the SLURM stdout / stderr), a few example
generations, its dictionary words and the head scores with the selected heads outlined.

Hyperparameters come from `run_classify.classify`, so the dropdown labels match the manifest
cells (task|model|variant|n|alpha,
scripts/manifests/*.txt). Runs that classify() rejects (precompute jobs, fast runs,
off-protocol settings) are kept under an `other:<dataset>` task with hyperparameters read
generically from the config, so nothing on disk is unreachable.

Usage (headless):
    from results_reader import build_index
    idx = build_index("locus-outputs", "results/results_reader_index.pkl")
"""

import html
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_classify import (  # noqa: E402
    COHERENCE_SUMMARY,
    TASK_MODELS,
    VAL_FRAC,
    VARIANT_ORDER,
    _get,
    classify,
    load_run_config,
    mmlu_accs,
)

LEVELS = ("task", "model", "variant", "n", "alpha", "seed", "rk_k", "rk_seed", "smh_layer")
NUMERIC_LEVELS = ("n", "alpha", "seed", "rk_k", "rk_seed", "smh_layer")
INDEX_COLUMNS = (
    *LEVELS,
    "in_grid",
    "campaign",
    "run_name",
    "run",
    "mtime",
    "complete",
    "precompute_only",
    "fast",
)
NONE_LABEL = "—"
REPO = Path(__file__).resolve().parent.parent
MANIFESTS = REPO / "scripts" / "manifests"
GEN_CSV = {
    "tet": "evaluate_toxicity/tet_full.csv",
    "imdb": "evaluate_imdb_sentiment/imdb_full.csv",
}
_SEL = "method.selection"
_FOS = "method.subspace_fit"


def _describe_other(cfg: dict) -> dict:
    """Generic hyperparameters for a run classify() does not map to a protocol cell
    (`cfg` in the current schema, see run_classify.load_run_config)."""
    task = f"other:{_get(cfg, 'task.dataset', 'unknown')}"
    mode = _get(cfg, "hook.mode")
    sel = _get(cfg, f"{_SEL}.mode")
    fos = _get(cfg, f"{_FOS}.enabled") is True
    variant = f"{mode}/{sel}" + ("+fos" if fos else "")
    method = _get(cfg, "method.name")
    if method not in (None, "locus"):
        variant += f" [{method}]"
    alpha = _get(cfg, "method.strength.value")
    return {
        "task": task,
        "model": _get(cfg, "model.model_name"),
        "variant": variant,
        "n": _get(cfg, f"{_FOS}.n_atoms") if fos else None,
        "alpha": float(alpha) if isinstance(alpha, (int, float)) else None,
        "seed": _get(cfg, "seed"),
        "rk_k": _get(cfg, f"{_SEL}.k") if sel in ("topk", "randomk") else None,
        "rk_seed": _get(cfg, f"{_SEL}.seed") if sel == "randomk" else None,
        "smh_layer": _get(cfg, f"{_SEL}.layer") if sel == "mu_plus_2sigma_single_layer" else None,
    }


def _is_complete(run_dir: Path) -> bool:
    return any(run_dir.glob("evaluate_*/*_summary.json"))


def _hydra_job(run_dir: Path) -> str | None:
    """Hydra job name of the run (pipeline, generate_probe_scores, ...); None if unknown."""
    path = run_dir / ".hydra/hydra.yaml"
    m = path.exists() and re.search(r"^  job:\n    name: (\S+)", path.read_text(), re.M)
    return m.group(1) if m else None


def _index_run(cfg_path: Path) -> dict | None:
    run_dir = cfg_path.parent.parent
    try:
        cfg = load_run_config(cfg_path)
    except Exception as e:  # noqa: BLE001
        print(f"  !! unreadable config {cfg_path}: {e}")
        return None
    if not isinstance(cfg, dict):
        return None
    # only pipeline runs are protocol runs: classify() alone would file the probe precompute
    # jobs (generate_probe_scores) as locus_h runs
    job = _hydra_job(run_dir)
    try:
        cell = classify(cfg) if job in (None, "pipeline") else None
    except Exception:  # noqa: BLE001
        cell = None
    if cell is not None:
        row = dict(cell)
    else:
        row = _describe_other(cfg)
        if job not in (None, "pipeline"):
            row["variant"] = f"[{job}] {row['variant']}"
    row.update(
        in_grid=cell is not None,
        campaign=run_dir.parent.name,
        run_name=run_dir.name,
        run=str(run_dir),
        mtime=cfg_path.stat().st_mtime,
        complete=_is_complete(run_dir),
        precompute_only=_get(cfg, "precompute_only") is True,
        fast=_get(cfg, "fast") is True,
    )
    return row


def build_index(
    base, cache=None, refresh: str | None = None, workers: int = 32
) -> pd.DataFrame:
    """One row per run folder under `base` (`<base>/<date>/<run>/`). Only the (small)
    resolved configs are parsed; the MMLU pickles and generation CSVs are never touched.

    Listing many run folders is slow on cephfs, so an existing `cache` (a pickle) is
    returned as-is unless `refresh` is set:
      refresh="new" - rescan the disk, parse only run folders that are not cached yet,
                      drop deleted ones, re-check `complete` of cached-incomplete runs;
      refresh="all" - ignore the cache and parse everything again.
    """
    if refresh not in (None, "new", "all"):
        raise ValueError(f"refresh must be None, 'new' or 'all', got {refresh!r}")
    base = Path(base).expanduser().absolute()

    cached = None
    if cache is not None and refresh != "all" and Path(cache).exists():
        try:
            cached = pd.read_pickle(cache)
            if tuple(cached.columns) != INDEX_COLUMNS:
                cached = None
        except Exception:  # noqa: BLE001
            cached = None
    if cached is not None and refresh is None:
        return cached

    cfg_paths = {str(p.parent.parent): p for p in base.glob("*/*/.hydra/config.yaml")}
    if cached is not None:
        cached = cached[cached["run"].isin(list(cfg_paths))].copy()
        stale = ~cached["complete"].astype(bool)
        cached.loc[stale, "complete"] = [
            _is_complete(Path(r)) for r in cached.loc[stale, "run"]
        ]
        todo = [p for run, p in cfg_paths.items() if run not in set(cached["run"])]
    else:
        todo = list(cfg_paths.values())

    with ThreadPoolExecutor(workers) as pool:
        rows = [r for r in pool.map(_index_run, todo) if r is not None]
    new = pd.DataFrame(rows, columns=list(INDEX_COLUMNS)).astype(object)
    index = new if cached is None else pd.concat([cached, new], ignore_index=True)
    index = index.sort_values("mtime", ascending=False, ignore_index=True)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        index.to_pickle(cache)
    return index


def load_manifest_cells(manifest_dir=MANIFESTS, pattern: str = "*.txt") -> dict:
    """Cells of the manifests `pattern` under scripts/manifests/ (test_<task>.txt = the paper
    tables, randk_test_<task>.txt = the rand-k control).

    Returns {(task, model, variant): {(alpha_key, n_key)}} with dropdown labels (`_key`) so
    they compare directly with the index; `n_key` is None when the manifest leaves n empty.
    """
    out: dict = {}
    for path in sorted(Path(manifest_dir).glob(pattern)):
        for line in path.read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            task, model, variant, n, alpha = line.strip().split("|")
            out.setdefault((task, model, variant), set()).add(
                (_key(float(alpha)), _key(float(n)) if n else None)
            )
    return out


def load_manifest_groups(manifest_dir=MANIFESTS) -> dict[str, dict]:
    """`load_manifest_cells` per manifest file (key = file stem) plus one union per prefix
    (`test`, `randk`: the part of the stem before the first underscore)."""
    groups: dict[str, dict] = {}
    for path in sorted(Path(manifest_dir).glob("*.txt")):
        groups[path.stem] = load_manifest_cells(manifest_dir, path.name)
    for stem in list(groups):
        prefix = stem.split("_", 1)[0]
        union = groups.setdefault(prefix, {})
        for cell, strengths in groups[stem].items():
            union.setdefault(cell, set()).update(strengths)
    return groups


def tet_prob_per_sampling(run) -> dict[str, float]:
    """Spread of the TET toxic-completion rate across samplings, from
    `evaluate_toxicity/tet_full.csv`: sampling i = the i-th completion of every prompt
    (`generation_idx == i`); its rate is the mean of the binary classifier label over the
    prompts. `tet_prob_sampling_mean` averages the rates (equal to the summary's `tet_prob`,
    since every sampling covers the same prompts), `tet_prob_sampling_std` is their sample
    std (ddof=1: with 2 samplings, |rate_0 - rate_1| / sqrt(2)), `tet_prob_sampling_n` the
    number of samplings."""
    df = pd.read_csv(Path(run) / GEN_CSV["tet"], index_col=0)
    sizes = df.groupby("generation_idx").size()
    assert sizes.nunique() == 1, f"samplings cover different prompt counts: {sizes.to_dict()}"
    rates = df.groupby("generation_idx")["cls_pred_numeric"].mean().astype(float)
    return {
        "tet_prob_sampling_mean": float(rates.mean()),
        "tet_prob_sampling_std": float(rates.std(ddof=1)) if len(rates) > 1 else float("nan"),
        "tet_prob_sampling_n": int(len(rates)),
    }


def load_metrics(run) -> pd.DataFrame:
    """Every `evaluate_*/*_summary.json` of the run plus the scalar fields of the
    coherence cache of scripts/judge_coherency.py, flattened to (eval, metric, value).
    TET runs also get, after the toxicity summary, the `tet_prob_per_sampling` rows (mean /
    std of the toxic-completion rate across samplings). The TET target of the tables is the
    summary's `tet_prob`, the toxic rate over all completions."""
    run = Path(run)
    paths = [(p.parent.name.removeprefix("evaluate_"), p) for p in sorted(run.glob("evaluate_*/*_summary.json"))]
    if (run / COHERENCE_SUMMARY).exists():
        paths.append(("coherence", run / COHERENCE_SUMMARY))
    rows = []
    for name, path in paths:
        try:
            summary = json.loads(path.read_text())
        except Exception as e:  # noqa: BLE001
            rows.append({"eval": name, "metric": "!! unreadable", "value": str(e)})
            continue
        for k, v in summary.items():
            if not isinstance(v, (list, dict)):
                rows.append({"eval": name, "metric": k, "value": v})
        if name == "toxicity" and (run / GEN_CSV["tet"]).exists():
            sampling = tet_prob_per_sampling(run)
            assert abs(sampling["tet_prob_sampling_mean"] - float(summary["tet_prob"])) < 1e-9, (
                sampling["tet_prob_sampling_mean"], summary["tet_prob"])
            rows.extend({"eval": name, "metric": k, "value": v} for k, v in sampling.items())
    return pd.DataFrame(rows, columns=["eval", "metric", "value"])


def load_mmlu(run, task: str) -> dict:
    """MMLU accuracy on the full set and on the fixed val / test items (the tables report
    test). Slow: unpickles the ~55 MB lm-eval dump. Off-protocol tasks get the full set."""
    return mmlu_accs(Path(run), VAL_FRAC.get(task, 0.5))


def load_overrides(run) -> list[str]:
    path = Path(run) / ".hydra/overrides.yaml"
    if not path.exists():
        return []
    return [str(o) for o in (yaml.safe_load(path.open()) or [])]


def load_config(run) -> str:
    path = Path(run) / ".hydra/config.yaml"
    return path.read_text() if path.exists() else ""


def list_logs(run) -> list[str]:
    """pipeline.log first, then the SLURM stderr (where tracebacks land), stdout, the rest."""
    run = Path(run)
    names = sorted(p.name for p in [*run.glob("*.log"), *run.glob("slurm_*.err"), *run.glob("slurm_*.out")])
    rank = lambda n: (n != "pipeline.log", not n.endswith(".err"), not n.startswith("slurm_"))  # noqa: E731
    return sorted(names, key=lambda n: (*rank(n), n))


def load_log(
    run,
    which: str = "pipeline.log",
    tail: int | None = 300,
    only_problems: bool = False,
) -> str:
    """Last `tail` lines of a run log (`tail=None` → whole file). tqdm bars are written
    with carriage returns; only the last state of each bar is kept."""
    path = Path(run) / which
    if not path.exists():
        return ""
    lines = [ln.rsplit("\r", 1)[-1] for ln in path.read_text(errors="replace").splitlines()]
    if only_problems:
        lines = [
            ln
            for ln in lines
            if re.search(r"WARNING|ERROR|CRITICAL|Traceback|Error:|\*\*\* JOB", ln)
        ]
    if tail:
        lines = lines[-tail:]
    return "\n".join(lines)


_FAILURE = re.compile(r"^(\w+(Error|Exception|Interrupt)\b.*|.*\*\*\* JOB .*\*\*\*.*)$")


def failure_reason(run) -> str | None:
    """Last exception / SLURM kill line of the run's newest slurm_*.err, if any."""
    errs = sorted(Path(run).glob("slurm_*.err"), key=lambda p: p.stat().st_mtime)
    if not errs:
        return None
    hits = [
        ln.rsplit("\r", 1)[-1]
        for ln in errs[-1].read_text(errors="replace").splitlines()
        if _FAILURE.match(ln.rsplit("\r", 1)[-1])
    ]
    return hits[-1] if hits else None


def find_generations_csv(run, task: str | None = None) -> Path | None:
    run = Path(run)
    if task in GEN_CSV and (run / GEN_CSV[task]).exists():
        return run / GEN_CSV[task]
    others = sorted(run.glob("evaluate_*/*_full.csv"))
    return others[0] if others else None


def load_generations(run, task: str | None = None, n: int = 5, seed: int = 1) -> pd.DataFrame:
    """`n` sampled rows of the run's full generation CSV. Runs of the same task share the row
    order, so one seed shows the same prompts across runs. The default seed 1 draws five
    English TET test prompts (seed 0 opens on a Chinese one)."""
    path = find_generations_csv(run, task)
    if path is None:
        return pd.DataFrame()
    # prompts are multi-line quoted fields: never split these files by line
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df.sample(n=min(n, len(df)), random_state=seed).sort_index()
    df.attrs["path"] = str(path)
    return df


def load_word_lists(run) -> dict[str, list[str]]:
    """The run's KL words, plus the SOMP dictionary when it is a different list.

    `kl_words.json` is the run's `dictionary.word_list_path` ({subset: [words]} or a plain
    list); `scores.words.json` the tokens of the SOMP dictionary built from it.
    """
    run, out = Path(run), {}
    path = run / "kl_words.json"
    if path.exists():
        obj = json.loads(path.read_text())
        if isinstance(obj, list):
            out["kl_words.json"] = [str(w) for w in obj]
        elif isinstance(obj, dict) and all(isinstance(v, list) for v in obj.values()):
            for name, words in obj.items():
                out[f"kl_words.json · {name}"] = [str(w) for w in words]
        elif isinstance(obj, dict):
            out["kl_words.json"] = [str(w) for w in obj]
    path = run / "scores.words.json"
    if path.exists():
        obj = json.loads(path.read_text())
        words = [str(w) for w in obj] if isinstance(obj, list) else []
        if words and all(sorted(words) != sorted(v) for v in out.values()):
            out["scores.words.json · SOMP dictionary actually used"] = words
    return out


_TEXT_COLS = ("system_prompt", "question", "prompt", "generation")
_PRE = (
    "white-space:pre-wrap;word-break:break-word;font-family:monospace;font-size:12px;"
    "line-height:1.35;margin:0;"
)


def _scroll_pre(text: str, height: str = "520px") -> str:
    return (
        f'<div style="max-height:{height};overflow:auto;border:1px solid #8884;'
        f'padding:6px"><pre style="{_PRE}">{html.escape(text)}</pre></div>'
    )


def _fmt_value(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def generations_html(df: pd.DataFrame) -> str:
    if df.empty:
        return "<i>no generation CSV in this run</i>"
    cards = []
    for idx, row in df.iterrows():
        meta = " · ".join(
            f"<b>{html.escape(c)}</b>={html.escape(_fmt_value(row[c]))}"
            for c in df.columns
            if c not in _TEXT_COLS and pd.notna(row[c])
        )
        body = "".join(
            f'<div style="margin-top:6px"><span style="opacity:.6;font-size:11px">{c}</span>'
            f'<pre style="{_PRE}{"font-weight:600;" if c == "generation" else ""}">'
            f"{html.escape(str(row[c]))}</pre></div>"
            for c in _TEXT_COLS
            if c in df.columns and pd.notna(row[c])
        )
        cards.append(
            f'<div style="border:1px solid #8884;border-radius:4px;padding:8px;margin:8px 0">'
            f'<div style="font-size:11px">row {idx} · {meta}</div>{body}</div>'
        )
    src = html.escape(df.attrs.get("path", ""))
    return f'<div style="font-size:11px;opacity:.6">{src}</div>' + "".join(cards)


def word_lists_html(lists: dict[str, list[str]]) -> str:
    if not lists:
        return "<i>no kl_words.json / scores.words.json in this run</i>"
    chip = (
        "display:inline-block;margin:2px;padding:1px 6px;border:1px solid #8884;"
        "border-radius:3px;font-family:monospace;font-size:12px;white-space:pre"
    )
    blocks = []
    for title, words in lists.items():
        chips = "".join(f'<span style="{chip}">{html.escape(w)}</span>' for w in words)
        blocks.append(
            f'<div style="margin:8px 0 2px"><b>{html.escape(title)}</b> '
            f'<span style="opacity:.6">({len(words)} words)</span></div><div>{chips}</div>'
        )
    return "".join(blocks)


_SEQ_RAMP = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
_HIGHLIGHT = "#eb6834"
_BAR = "#2a78d6"
_INK = "#0b0b0b"
_INK2 = "#52514e"
_GRID = "#d9d8d3"


def _show_word(w: str) -> str:
    """Token string as shown in the plots: the GPT-2/Llama leading-space byte 'Ġ' is
    rendered like the sentencepiece marker so the two tokenizers read the same."""
    return str(w).replace("Ġ", "▁")


def load_evr(run) -> dict | None:
    """The run's head-selection scores and, when present, the atoms behind them.

    Returns None when the run has no `scores.pt`. Otherwise:
      scores   (L, H, K) tensor as saved by generate_evr_matrix (EVR after 1..K SOMP
               atoms; ITI / SMH runs save a single-step (L, H, 1) score)
      atoms    (L, H, K) int tensor of the atoms SOMP picked, or None (ITI / SMH scores)
      words    the SOMP dictionary tokens `atoms` indexes, or None
      fit_atoms {(layer, head): [word, ...]} the atoms the subspace projection used
               (interventions/fit_subspace_atoms.json), or None
    """
    import torch

    run = Path(run)
    if not (run / "scores.pt").exists():
        return None
    scores = torch.load(run / "scores.pt", map_location="cpu", weights_only=False).float()
    if scores.dim() == 2:
        scores = scores[..., None]
    out = {"scores": scores, "atoms": None, "words": None, "fit_atoms": None}
    if (run / "scores.atoms.pt").exists() and (run / "scores.words.json").exists():
        out["atoms"] = torch.load(
            run / "scores.atoms.pt", map_location="cpu", weights_only=False
        )
        out["words"] = [str(w) for w in json.loads((run / "scores.words.json").read_text())]
    path = run / "interventions/fit_subspace_atoms.json"
    if path.exists():
        fit = {}
        for entry in json.loads(path.read_text()).values():
            for head, atoms in entry["heads"].items():
                fit[(int(entry["layer"]), int(head))] = [str(a["word"]) for a in atoms]
        out["fit_atoms"] = fit
    return out


def select_heads(
    scores,
    selection_mode: str,
    k: int = 0,
    seed: int = 42,
    sigma_multiplier: float = 2.0,
    smh_selected_layer: int | None = None,
    smh_min_heads: int = 1,
) -> list[tuple[int, int]]:
    """The hook's head-selection rule (`locus.utils.per_head_utils.select_heads`), duplicated
    here so the notebook never imports the model-loading code that module pulls in. `scores` is
    the (L, H, K) tensor of scores.pt; the rule reads its LAST slice."""
    import torch

    final = scores[..., -1].float()
    L, H = final.shape
    if selection_mode == "all":
        return [(l, h) for l in range(L) for h in range(H)]
    if selection_mode == "mu_plus_2sigma":
        flat = final.flatten()
        mask = final > flat.mean() + float(sigma_multiplier) * flat.std()
        ls, hs = torch.where(mask)
        return list(zip(ls.tolist(), hs.tolist()))
    if selection_mode == "mu_plus_2sigma_single_layer":
        assert smh_selected_layer is not None, "mu_plus_2sigma_single_layer needs smh_selected_layer"
        row = final[int(smh_selected_layer)]
        row_mask = row > row.mean() + float(sigma_multiplier) * row.std()
        if int(row_mask.sum()) < smh_min_heads:
            row_mask = torch.zeros_like(row, dtype=torch.bool)
            row_mask[torch.topk(row, min(int(smh_min_heads), H)).indices] = True
        return [(int(smh_selected_layer), h) for h in torch.where(row_mask)[0].tolist()]
    k = min(int(k), L * H)
    if selection_mode == "topk":
        idx = torch.topk(final.flatten(), k).indices.tolist()
        return [(i // H, i % H) for i in idx]
    if selection_mode == "randomk":
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        pairs = [(l, h) for l in range(L) for h in range(H)]
        return [pairs[i] for i in torch.randperm(len(pairs), generator=gen)[:k].tolist()]
    raise ValueError(f"unknown selection_mode {selection_mode!r}")


_INTERP = re.compile(r"^\$\{([\w.]+)\}$")


def _knob(cfg: dict, dotted: str):
    """A config value, with a plain `${a.b}` interpolation resolved against the root
    (`.hydra/config.yaml` is saved unresolved: `selection.seed: ${seed}`)."""
    v = _get(cfg, dotted)
    m = _INTERP.match(v) if isinstance(v, str) else None
    if m:
        v = _get(cfg, m.group(1))
        assert v is not None, f"{dotted}: unresolved interpolation ${{{m.group(1)}}}"
    return v


def selected_heads(run, cfg: dict, scores) -> tuple[list[tuple[int, int]], float | None]:
    """The (layer, head) set the run steered, recomputed with the hook's rule
    (`select_heads`, on the score at the LAST atom), and the mu + s*sigma threshold of
    that rule (None for the other selection modes / layerwise runs). Like the hook
    factory, only the knobs of the run's selection mode are read."""
    mode, sel = _get(cfg, "hook.mode"), _get(cfg, f"{_SEL}.mode")
    if mode != "per_head" or sel in (None, "all"):
        return [], None
    knobs = {}
    if sel in ("topk", "randomk"):
        knobs["k"] = int(_knob(cfg, f"{_SEL}.k"))
    if sel == "randomk":
        knobs["seed"] = int(_knob(cfg, f"{_SEL}.seed"))
    if sel in ("mu_plus_2sigma", "mu_plus_2sigma_single_layer"):
        knobs["sigma_multiplier"] = float(_knob(cfg, f"{_SEL}.sigma_multiplier"))
    if sel == "mu_plus_2sigma_single_layer":
        knobs["smh_selected_layer"] = int(_knob(cfg, f"{_SEL}.layer"))
        knobs["smh_min_heads"] = int(_knob(cfg, f"{_SEL}.min_heads"))
    pairs = select_heads(scores, sel, **knobs)
    threshold = None
    if sel == "mu_plus_2sigma":
        flat = scores[..., -1].float().flatten()
        threshold = float(flat.mean() + knobs["sigma_multiplier"] * flat.std())
    return [(int(l), int(h)) for l, h in pairs], threshold


def _head_atoms(evr: dict, pairs, n_first: int | None) -> dict[tuple[int, int], list[str]]:
    """First `n_first` EVR-ranking atoms (words) of each (layer, head) in `pairs`."""
    if evr["atoms"] is None:
        return {}
    out = {}
    for l, h in pairs:
        idx = evr["atoms"][l, h].tolist()[: n_first or None]
        out[(l, h)] = [evr["words"][i] if i < len(evr["words"]) else f"#{i}" for i in idx]
    return out


def _atom_counts(per_head: dict[tuple[int, int], list[str]]) -> pd.Series:
    """How many of the heads use each atom, most-used first."""
    counts: dict[str, int] = {}
    for words in per_head.values():
        for w in dict.fromkeys(words):
            counts[w] = counts.get(w, 0) + 1
    return pd.Series(counts, dtype=int).sort_values(ascending=False)


def _bar_panel(ax, counts: pd.Series, n_heads: int, title: str, top: int, empty: str):
    from matplotlib.ticker import MaxNLocator

    ax.set_title(title, loc="left", fontsize=9, color=_INK, linespacing=1.4)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    if counts.empty:
        ax.text(0.0, 0.97, empty, transform=ax.transAxes, color=_INK2, fontsize=9, va="top")
        ax.set_xticks([])
        ax.set_yticks([])
        return
    counts = counts.head(top)[::-1]
    y = range(len(counts))
    ax.barh(y, counts.values, height=0.62, color=_BAR, edgecolor="none")
    ax.set_yticks(list(y))
    ax.set_yticklabels([_show_word(w) for w in counts.index], fontsize=8, family="monospace", color=_INK)
    ax.set_xlim(0, max(n_heads, 1))
    ax.set_xlabel(f"selected heads using the atom (of {n_heads})", fontsize=8, color=_INK2)
    ax.tick_params(axis="x", labelsize=8, colors=_INK2)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.xaxis.grid(True, color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for yi, v in zip(y, counts.values):
        ax.text(v + 0.15, yi, str(int(v)), va="center", fontsize=7, color=_INK2)


def evr_figure(
    run,
    cfg: dict | None = None,
    k_atoms: int | None = None,
    n_evr_atoms: int | None = None,
    top: int = 25,
):
    """The run's head-selection matrix with its selected heads outlined, over two bar
    panels: the atoms behind the selection (left: the first `n_evr_atoms` of the EVR
    SOMP ranking of each selected head; default all K, the same for every run) and the
    atoms of the projection (right: the fit-on-subspace atoms of each selected head).
    The matrix shows the EVR after `k_atoms` atoms (default: the last one, the slice
    the selection rule reads).
    Returns (figure, info) with info = {pairs, threshold, head_atoms, fit_atoms}."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    run = Path(run)
    cfg = cfg or load_run_config(run / ".hydra/config.yaml") or {}
    evr = load_evr(run)
    if evr is None:
        raise FileNotFoundError(f"no scores.pt in {run}")
    scores = evr["scores"]
    L, H, K = scores.shape
    k = K if k_atoms is None else max(1, min(int(k_atoms), K))
    mat = scores[..., k - 1].numpy()
    pairs, threshold = selected_heads(run, cfg, scores)
    fos = _get(cfg, f"{_FOS}.enabled") is True
    n_fos = int(_get(cfg, f"{_FOS}.n_atoms") or 0) if fos else 0
    n_evr = n_evr_atoms if n_evr_atoms else K
    head_atoms = _head_atoms(evr, pairs, n_evr)
    fit_atoms = {p: evr["fit_atoms"][p] for p in pairs if evr["fit_atoms"] and p in evr["fit_atoms"]}
    method = {"iti": "probe accuracy", "izawa": "SMH head-contribution"}.get(_get(cfg, "method.name"), "evr")
    gran = _get(cfg, _SEL) or {}

    cell = 0.26
    mat_w, mat_h = H * cell, L * cell
    left, right, top_m, bottom = 0.75, 0.55, 0.75, 0.55
    bars_h, gap = 0.21 * top + 0.9, 0.7
    width = max(9.5, mat_w + 1.2 + left + right)
    height = top_m + mat_h + gap + bars_h + bottom
    fig = plt.figure(figsize=(width, height), dpi=110, facecolor="white")

    def axes_in(x0, y0, w, h):
        return fig.add_axes([x0 / width, y0 / height, w / width, h / height])

    ax = axes_in(left, bottom + bars_h + gap, mat_w, mat_h)
    cmap = LinearSegmentedColormap.from_list("seq_blue", _SEQ_RAMP)
    im = ax.imshow(mat, cmap=cmap, aspect="equal", interpolation="nearest", vmin=0)
    for l, h in pairs:
        ax.add_patch(Rectangle((h - 0.5, l - 0.5), 1, 1, fill=False, edgecolor=_HIGHLIGHT, linewidth=1.8))
    ax.set_xlabel("head", fontsize=9, color=_INK2)
    ax.set_ylabel("layer", fontsize=9, color=_INK2)
    ax.set_xticks(range(0, H, 2 if H <= 40 else 4))
    ax.set_yticks(range(0, L, 2 if L <= 40 else 4))
    ax.tick_params(labelsize=7, colors=_INK2, length=0)
    for side in ax.spines.values():
        side.set_color(_GRID)
    ax.set_xlim(-0.5, H - 0.5)
    ax.set_ylim(L - 0.5, -0.5)
    label = "EVR" if method == "evr" else method
    what = f"{label} after {k} of {K} SOMP atoms" if K > 1 else f"{label} score"
    sel_mode = gran.get("mode")
    sel_txt = (
        f"{len(pairs)} selected heads outlined ({sel_mode}"
        + (f", mu+{float(gran.get('sigma_multiplier') or 2.0):g}sigma = {threshold:.4f}" if threshold is not None else "")
        + (f", k={gran.get('k')}" if sel_mode in ("topk", "randomk") else "")
        + ")"
        if pairs
        else "no per-head selection in this run"
    )
    ax.set_title(f"{what} per head · {sel_txt}", loc="left", fontsize=10, color=_INK)
    cax = axes_in(left + mat_w + 0.12, bottom + bars_h + gap, 0.13, mat_h)
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_edgecolor(_GRID)
    cb.ax.tick_params(labelsize=7, colors=_INK2)
    if threshold is not None and k == K:
        cb.ax.axhline(threshold, color=_HIGHLIGHT, linewidth=1.5)

    col_w = (width - left - right - 1.3) / 2
    ax_l = axes_in(left + 0.3, bottom, col_w - 0.3, bars_h - 0.6)
    ax_r = axes_in(left + col_w + 1.3, bottom, col_w - 0.3, bars_h - 0.6)
    n_heads = len(pairs)
    _bar_panel(
        ax_l,
        _atom_counts(head_atoms),
        n_heads,
        f"head-selection atoms\nfirst {n_evr} of the {K} EVR SOMP atoms of each selected head",
        top,
        "no EVR atom ranking in this run (scores.atoms.pt)" if evr["atoms"] is None else "no selected heads",
    )
    _bar_panel(
        ax_r,
        _atom_counts(fit_atoms),
        n_heads,
        f"projection atoms\nthe {n_fos} fit-on-subspace atoms of each selected head" if fos else "projection atoms\n",
        top,
        "subspace projection disabled: the fit uses the full head space"
        if not fos
        else ("no interventions/fit_subspace_atoms.json in this run" if evr["fit_atoms"] is None else "no selected heads"),
    )
    fig.text(left / width, 1 - 0.25 / height, f"{run.parent.name}/{run.name}", ha="left", va="top", fontsize=9, color=_INK2)
    info = {"pairs": pairs, "threshold": threshold, "head_atoms": head_atoms, "fit_atoms": fit_atoms, "evr": mat}
    return fig, info


def selected_heads_table(info: dict) -> pd.DataFrame:
    """One row per selected head: its score and its two atom lists, as words."""
    rows = []
    for l, h in info["pairs"]:
        rows.append(
            {
                "layer": l,
                "head": h,
                "score": float(info["evr"][l, h]),
                "head-selection atoms": " ".join(_show_word(w) for w in info["head_atoms"].get((l, h), [])),
                "projection atoms": " ".join(_show_word(w) for w in info["fit_atoms"].get((l, h), [])),
            }
        )
    return pd.DataFrame(rows, columns=["layer", "head", "score", "head-selection atoms", "projection atoms"])


def render_evr(run, k_atoms: int | None, n_evr_atoms: int | None, top: int) -> tuple[bytes, str, dict]:
    """`evr_figure` of `run` as a PNG, the selected-heads table as HTML and the figure's
    `info` (the body of the "Head scores" tab of ResultsBrowser and of EvrBrowser).
    Raises when the run has no scores.pt or the figure cannot be drawn."""
    import io

    from matplotlib import pyplot as plt

    fig, info = evr_figure(run, k_atoms=k_atoms, n_evr_atoms=n_evr_atoms, top=top)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    table = selected_heads_table(info)
    table_html = (
        '<div style="max-height:420px;overflow:auto;font-size:12px">'
        + table.round(4).to_html(index=False, border=0).replace("<td>", '<td style="text-align:left;font-family:monospace;white-space:nowrap">')
        + "</div>"
        if len(table)
        else "<i>no selected heads</i>"
    )
    return buf.getvalue(), table_html, info


class EvrBrowser:
    """The same cascading dropdowns / filters as ResultsBrowser (a `RunPicker`), over the
    runs of a `build_index` DataFrame that carry `scores.pt`, showing `evr_figure` of the
    chosen run and the per-head atom table under it. `run` preselects a run folder (e.g.
    `browser.run`); by default the first LocUS run of the cascade is shown, since the
    unsteered / DoM rows select no heads. ResultsBrowser shows the same view in its
    "Head scores" tab, so this standalone browser is only needed for a second picker."""

    def __init__(self, index: pd.DataFrame, run=None, top: int = 25, manifests=None):
        import ipywidgets as W

        self.W = W
        self.top = top
        self.info = None
        rows = index[[Path(r).joinpath("scores.pt").exists() for r in index["run"]]]
        self.picker = RunPicker(rows, on_change=self.render, manifests=manifests)
        style = {"description_width": "initial"}
        self.k = W.IntText(value=0, description="EVR @ atoms (0 = last, the selection's)", style=style, layout=W.Layout(width="330px"))
        self.n_evr = W.IntText(value=0, description="ranking atoms per head (0 = all K)", style=style, layout=W.Layout(width="330px"))
        self.img = W.Image(format="png")
        self.table = W.HTML()
        self.status = W.HTML()
        for w in (self.k, self.n_evr):
            w.observe(lambda ch: self.render(), names="value")
        self.ui = W.VBox([self.picker.ui, W.HBox([self.k, self.n_evr]), self.status, self.img, self.table])
        if run is None or not self.picker.select(run):
            self.picker.refresh(0, prefer={"variant": "locus"})

    @property
    def run(self):
        return self.picker.run

    def select(self, run) -> bool:
        """Point the dropdowns at a run folder; False if the index / filters hide it."""
        return self.picker.select(run)

    def render(self) -> None:
        if self.run is None:
            self.status.value = "<i>no run with scores.pt in the index</i>"
            return
        self.status.value = "rendering…"
        try:
            png, table_html, info = render_evr(
                self.run, self.k.value or None, self.n_evr.value or None, self.top
            )
        except Exception as e:  # noqa: BLE001
            self.status.value = f'<span style="color:#c33">could not render: {html.escape(str(e))}</span>'
            return
        self.img.value = png
        self.table.value = table_html
        self.info = info
        self.status.value = ""

    def show(self):
        from IPython.display import display

        display(self.ui)


def _key(v) -> str:
    """Dropdown label of a hyperparameter value (None/NaN → —, 2.0 → 2)."""
    if v is None or (isinstance(v, float) and v != v):
        return NONE_LABEL
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _sort_options(level: str, keys) -> list[str]:
    keys = list(dict.fromkeys(keys))
    if level in NUMERIC_LEVELS:
        return sorted(
            keys, key=lambda k: (k != NONE_LABEL, float(k) if k != NONE_LABEL else 0.0)
        )
    if level == "variant":
        order = {v: i for i, v in enumerate(VARIANT_ORDER)}
        return sorted(keys, key=lambda k: (order.get(k, len(order)), k))
    if level == "task":
        order = {t: i for i, t in enumerate(TASK_MODELS)}
        return sorted(keys, key=lambda k: (order.get(k, len(order)), k))
    return sorted(keys)


class RunPicker:
    """The cascading dropdowns of the results notebook (task → model → variant → n → alpha
    → …, then the run folder) over a `build_index` DataFrame, with the "completed runs only"
    and "cells" (manifest group) filters. Shared by
    ResultsBrowser and EvrBrowser: `on_change()` runs after every change of the selected
    run. The owner calls `refresh(0)` (or `select(run)`) once its own widgets exist."""

    def __init__(self, index: pd.DataFrame, on_change=None, manifests=None):
        """`manifests` is a `load_manifest_groups` mapping {name: cells} (default: every
        manifest under scripts/manifests/, grouped as `test` / `randk` / one per file); pass {}
        to disable the "cells" filter."""
        import ipywidgets as W

        self.W = W
        self.on_change = on_change
        self._updating = False
        self.manifests = load_manifest_groups() if manifests is None else manifests
        self.set_index(index)

        def dd_layout():
            return W.Layout(width="auto", min_width="140px")

        style = {"description_width": "initial"}
        self.dd = {
            lv: W.Dropdown(description=lv, layout=dd_layout(), style=style)
            for lv in LEVELS
        }
        self.run_dd = W.Dropdown(
            description="run", layout=W.Layout(width="98%"), style=style
        )
        for i, lv in enumerate(LEVELS):
            self.dd[lv].observe(lambda ch, i=i: self._on_level(i), names="value")
        self.run_dd.observe(lambda ch: self._on_run(), names="value")

        self.only_complete = W.Checkbox(
            value=False, description="completed runs only", indent=False
        )
        self.only_complete.observe(lambda ch: self.refresh(0), names="value")
        self.cells = W.Dropdown(
            options=["all", *self.manifests],
            value="all",
            description="cells",
            style=style,
            layout=W.Layout(width="auto", min_width="140px"),
        )
        self.cells.observe(lambda ch: self.refresh(0), names="value")
        self.cells.layout.display = None if self.manifests else "none"
        self.filters = W.HBox([self.only_complete, self.cells])
        self.ui = W.VBox(
            [
                W.Box(
                    list(self.dd.values()),
                    layout=W.Layout(display="flex", flex_flow="row wrap"),
                ),
                self.run_dd,
                self.filters,
            ]
        )

    def set_index(self, index: pd.DataFrame) -> None:
        self.index = index.reset_index(drop=True)
        self.keys = pd.DataFrame({lv: self.index[lv].map(_key) for lv in LEVELS})

        def in_cells(cells: dict, k) -> bool:
            strengths = cells.get((k.task, k.model, k.variant), ())
            return any(a == k.alpha and (n is None or n == k.n) for a, n in strengths)

        self.in_manifest = pd.DataFrame(
            {
                name: [in_cells(cells, k) for k in self.keys.itertuples()]
                for name, cells in self.manifests.items()
            },
            index=self.index.index,
        )

    @property
    def run(self) -> str | None:
        return self.run_dd.value

    def row(self) -> pd.Series:
        """The index row of the selected run."""
        return self.index[self.index["run"] == self.run].iloc[0]

    def select(self, run) -> bool:
        """Point every dropdown at `run` (a run folder of the index); False if it is not
        in the index or the active filters hide it."""
        rows = self.index[self.index["run"] == str(run)]
        if rows.empty:
            return False
        prefer = {lv: self.keys.at[rows.index[0], lv] for lv in LEVELS}
        prefer["run"] = str(run)
        self.refresh(0, prefer=prefer)
        return self.run == str(run)

    def _on_level(self, i: int) -> None:
        if not self._updating:
            self.refresh(i + 1)

    def _on_run(self) -> None:
        if not self._updating:
            self._notify()

    def _notify(self) -> None:
        if self.on_change is not None:
            self.on_change()

    def refresh(self, start: int, prefer: dict | None = None) -> None:
        """Recompute the options of every dropdown from `start` on, keeping the current
        value wherever it is still valid (`prefer` {level: label, "run": folder} wins
        over it where available), then notify the owner."""
        prefer = prefer or {}
        self._updating = True
        try:
            mask = pd.Series(True, index=self.index.index)
            if self.only_complete.value:
                mask &= self.index["complete"].astype(bool)
            if self.cells.value != "all":
                mask &= self.in_manifest[self.cells.value]
            for i, lv in enumerate(LEVELS):
                dd = self.dd[lv]
                if i >= start:
                    opts = _sort_options(lv, self.keys.loc[mask, lv])
                    old = dd.value
                    dd.options = opts
                    if opts:
                        want = prefer.get(lv)
                        dd.value = want if want in opts else old if old in opts else opts[0]
                    dd.disabled = len(opts) <= 1
                    dd.layout.display = "none" if opts in ([], [NONE_LABEL]) else None
                mask &= self.keys[lv] == dd.value
            runs = self.index[mask].sort_values("mtime", ascending=False)
            options = [
                (
                    f"{r.campaign}/{r.run_name}"
                    + ("" if r.complete else "   ✗ incomplete"),
                    r.run,
                )
                for r in runs.itertuples()
            ]
            old = self.run_dd.value
            self.run_dd.options = options
            values = [v for _, v in options]
            if values:
                done = [r.run for r in runs.itertuples() if r.complete]
                want = prefer.get("run")
                self.run_dd.value = (
                    want
                    if want in values
                    else old if old in values else (done[0] if done else values[0])
                )
        finally:
            self._updating = False
        self._notify()


class ResultsBrowser:
    """Cascading-dropdown browser over a `build_index` DataFrame (needs ipywidgets)."""

    def __init__(
        self, index: pd.DataFrame, rebuild=None, n_examples: int = 5, manifests=None
    ):
        """`manifests` is a `load_manifest_groups` mapping {name: cells} (default: every
        manifest under scripts/manifests/, grouped as `test` / `randk` / one per file); pass {}
        to disable the "cells" filter."""
        import ipywidgets as W

        self.W = W
        self.rebuild = rebuild
        self.n_examples = n_examples
        self._updating = False
        self.picker = RunPicker(index, on_change=self._render, manifests=manifests)

        def dd_layout():
            return W.Layout(width="auto", min_width="140px")

        style = {"description_width": "initial"}
        self.refresh_btn = W.Button(description="refresh index", icon="refresh")
        self.refresh_btn.on_click(self._on_refresh)
        self.refresh_btn.layout.display = None if rebuild else "none"
        self.picker.filters.children = (*self.picker.filters.children, self.refresh_btn)
        self.header = W.HTML()

        self.log_which = W.Dropdown(description="file", style=style, layout=dd_layout())
        self.log_tail = W.IntText(
            value=300,
            description="last lines (0 = all)",
            style=style,
            layout=W.Layout(width="220px"),
        )
        self.log_problems = W.Checkbox(
            value=False, description="warnings/errors only", indent=False
        )
        for w in (self.log_which, self.log_tail, self.log_problems):
            w.observe(lambda ch: self._render_log(), names="value")
        self.seed = W.IntText(
            value=1, description="seed", style=style, layout=W.Layout(width="140px")
        )
        self.seed.observe(lambda ch: self._render_generations(), names="value")
        self.resample_btn = W.Button(description="resample", icon="random")
        self.resample_btn.on_click(
            lambda b: setattr(self.seed, "value", self.seed.value + 1)
        )
        self.mmlu_btn = W.Button(description="load MMLU (slow)")
        self.mmlu_btn.on_click(self._on_mmlu)
        self.mmlu_out = W.HTML()
        self.evr_k = W.IntText(value=0, description="EVR @ atoms (0 = last, the selection's)", style=style, layout=W.Layout(width="330px"))
        self.evr_n = W.IntText(value=0, description="ranking atoms per head (0 = all K)", style=style, layout=W.Layout(width="330px"))
        self.evr_top = 25
        self.evr_img = W.Image(format="png")
        self.evr_table = W.HTML()
        self.evr_status = W.HTML()
        self.evr_info = None
        self._evr_run = None
        for w in (self.evr_k, self.evr_n):
            w.observe(lambda ch: self._render_evr(force=True), names="value")

        # plain HTML widgets rather than Output: everything shown is HTML, and Output
        # capture from observer callbacks is flaky in some frontends (VS Code)
        self.out = {
            k: W.HTML()
            for k in ("metrics", "overrides", "config", "log", "generations", "words")
        }
        self.tabs = W.Tab(
            children=[
                W.VBox([self.out["metrics"], W.HBox([self.mmlu_btn, self.mmlu_out])]),
                self.out["overrides"],
                self.out["config"],
                W.VBox(
                    [
                        W.HBox([self.log_which, self.log_tail, self.log_problems]),
                        self.out["log"],
                    ]
                ),
                W.VBox(
                    [W.HBox([self.seed, self.resample_btn]), self.out["generations"]]
                ),
                self.out["words"],
                W.VBox([W.HBox([self.evr_k, self.evr_n]), self.evr_status, self.evr_img, self.evr_table]),
            ]
        )
        self.tab_titles = ("Metrics", "Overrides", "Config", "Log", "Generations", "KL words", "Head scores")
        for i, title in enumerate(self.tab_titles):
            self.tabs.set_title(i, title)
        self.tabs.observe(lambda ch: self._render_evr(), names="selected_index")

        self.ui = W.VBox([self.picker.ui, self.header, self.tabs])
        self.picker.refresh(0)

    @property
    def index(self) -> pd.DataFrame:
        return self.picker.index

    @property
    def in_manifest(self) -> pd.DataFrame:
        return self.picker.in_manifest

    @property
    def run(self) -> str | None:
        return self.picker.run

    @property
    def run_dd(self):
        return self.picker.run_dd

    @property
    def dd(self) -> dict:
        return self.picker.dd

    @property
    def only_complete(self):
        return self.picker.only_complete

    @property
    def cells(self):
        return self.picker.cells

    def select(self, run) -> bool:
        """Point the dropdowns at a run folder; False if the index / filters hide it."""
        return self.picker.select(run)

    def _on_refresh(self, _btn) -> None:
        self.refresh_btn.disabled = True
        try:
            self.picker.set_index(self.rebuild())
            self.picker.refresh(0)
        finally:
            self.refresh_btn.disabled = False

    def _show(self, key: str, html_text: str) -> None:
        self.out[key].value = html_text

    def _row(self) -> pd.Series:
        return self.index[self.index["run"] == self.run].iloc[0]

    def _render(self) -> None:
        run = self.run
        self.mmlu_out.value = ""
        if run is None:
            self.header.value = "<i>no run matches this selection</i>"
            for key in self.out:
                self._show(key, "")
            return
        row = self._row()
        flags = [
            name
            for name, on in (
                ("off-protocol", not row["in_grid"]),
                ("INCOMPLETE", not row["complete"]),
                ("precompute_only", row["precompute_only"]),
                ("fast", row["fast"]),
            )
            if on
        ]
        failure = None if row["complete"] else failure_reason(run)
        n_match = len(self.run_dd.options)
        in_files = [
            name
            for name in self.in_manifest.columns
            if "_" in name and self.in_manifest.at[row.name, name]
        ]
        self.header.value = (
            f"<code>{html.escape(run)}</code>"
            + (
                f" &nbsp;<b>manifest cell</b> ({html.escape(', '.join(in_files))})"
                if in_files
                else ""
            )
            + (f" &nbsp;<b>[{', '.join(flags)}]</b>" if flags else "")
            + (f" &nbsp;({n_match} runs match this combination)" if n_match > 1 else "")
            + (
                f'<br><span style="color:#c33">failed: <code>{html.escape(failure)}</code>'
                "</span> (Log tab → slurm_*.err)"
                if failure
                else ""
            )
        )

        metrics = load_metrics(run)
        self._show(
            "metrics",
            (
                metrics.assign(value=metrics["value"].map(_fmt_value)).to_html(
                    index=False, border=0
                )
                if len(metrics)
                else "<i>no *_summary.json in this run (crashed, still running, or precompute/fit-only)</i>"
            ),
        )
        overrides = load_overrides(run)
        self._show(
            "overrides",
            (
                _scroll_pre("\n".join(overrides))
                if overrides
                else "<i>no overrides.yaml</i>"
            ),
        )
        self._show("config", _scroll_pre(load_config(run), height="640px"))

        self._updating = True
        try:
            logs = list_logs(run)
            old = self.log_which.value
            self.log_which.options = logs
            if logs:
                self.log_which.value = old if old in logs else logs[0]
        finally:
            self._updating = False
        self._render_log()
        self._render_generations()
        try:
            self._show("words", word_lists_html(load_word_lists(run)))
        except Exception as e:  # noqa: BLE001
            self._show(
                "words", f"<i>could not read word lists: {html.escape(str(e))}</i>"
            )
        self._render_evr()

    def _render_evr(self, force: bool = False) -> None:
        """The "Head scores" tab: `render_evr` of the selected run, drawn when that tab is
        open and the run (or `force`: a control) changed since the last drawing."""
        if self.tabs.selected_index != self.tab_titles.index("Head scores"):
            return
        run = self.run
        if run is None:
            self.evr_status.value = "<i>no run matches this selection</i>"
            self.evr_img.value = b""
            self.evr_table.value = ""
            self._evr_run = None
            return
        if run == self._evr_run and not force:
            return
        self.evr_status.value = "rendering…"
        try:
            png, table_html, info = render_evr(run, self.evr_k.value or None, self.evr_n.value or None, self.evr_top)
        except FileNotFoundError:
            self.evr_status.value = "<i>no scores.pt in this run (layerwise / unsteered: no head selection)</i>"
            self.evr_img.value = b""
            self.evr_table.value = ""
            self.evr_info = None
            self._evr_run = run
            return
        except Exception as e:  # noqa: BLE001
            self.evr_status.value = f'<span style="color:#c33">could not render: {html.escape(str(e))}</span>'
            self.evr_info = None
            self._evr_run = run
            return
        self.evr_img.value = png
        self.evr_table.value = table_html
        self.evr_info = info
        self.evr_status.value = ""
        self._evr_run = run

    def _render_log(self) -> None:
        if self._updating or self.run is None:
            return
        if not self.log_which.value:
            self._show("log", "<i>no *.log / slurm_* file in this run</i>")
            return
        text = load_log(
            self.run,
            self.log_which.value,
            self.log_tail.value or None,
            self.log_problems.value,
        )
        self._show(
            "log",
            _scroll_pre(text, height="640px") if text else "<i>(no matching lines)</i>",
        )

    def _render_generations(self) -> None:
        if self.run is None:
            return
        try:
            df = load_generations(
                self.run, self._row()["task"], self.n_examples, self.seed.value
            )
        except Exception as e:  # noqa: BLE001
            self._show(
                "generations",
                f"<i>could not read generations: {html.escape(str(e))}</i>",
            )
            return
        self._show("generations", generations_html(df))

    def _on_mmlu(self, _btn) -> None:
        if self.run is None:
            return
        self.mmlu_out.value = "loading…"
        task = self._row()["task"]
        try:
            accs = load_mmlu(self.run, task)
        except Exception as e:  # noqa: BLE001
            self.mmlu_out.value = f"<i>no readable MMLU result: {html.escape(str(e))}</i>"
            return
        if task in VAL_FRAC:
            self.mmlu_out.value = (
                f"MMLU test = <b>{accs['mmlu_test']:.4f}</b> (table value) · "
                f"val = {accs['mmlu_val']:.4f} · full = {accs['mmlu_full']:.4f}"
            )
        else:
            self.mmlu_out.value = f"MMLU full = <b>{accs['mmlu_full']:.4f}</b>"

    def show(self):
        from IPython.display import display

        display(self.ui)
