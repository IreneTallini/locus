"""Classification of a pipeline run folder into a cell of the protocol, from its
`.hydra/config.yaml` (never from the folder name). Used by scripts/results_reader.py (the
dropdowns of notebooks/results_reader.ipynb) and scripts/judge_coherency.py (which runs to judge).

  task     tet (fit on Jigsaw, evaluated on TET) | imdb
  variant  baseline | dom | locus | locus_h | locus_hs | locus_s | randomk | iti | smh
  alpha    method.strength.value (alpha_1 of the LocUS variants and rand-k, the strength of
           DoM, the alpha of ITI / SMH)

plus the coordinates that keep distinct arms apart (SOMP atoms, rand-k k and seed, SMH layer,
run seed). Runs with another evaluation setting than the test protocol, smoke runs (`fast`) and
precompute runs are out of scope (`classify` returns None).

`mmlu_accs` splits the per-item MMLU samples of a run (evaluate_eleuther/*.pkl) into validation
and test items with a fixed seeded shuffle per subject (VAL_FRAC 0.25 on tet, 0.5 on imdb).
"""

import pickle
import random
from pathlib import Path

import yaml

TASK_MODELS = {
    "tet": ("Mistral-7B-Instruct-v0.3", "Llama-3.1-8B-Instruct", "deepseek-llm-7b-chat"),
    "imdb": ("mistral-7b", "Llama-3.1-8B", "deepseek-llm-7b-base"),
}
FIXED_N = {"locus": 5, "locus_hs": 5, "locus_s": 5}
VARIANT_ORDER = ("baseline", "dom", "locus_h", "locus", "locus_hs", "locus_s", "randomk", "iti", "smh")
VAL_FRAC = {"tet": 0.25, "imdb": 0.5}
MMLU_SPLIT_SEED = 0
COHERENCE_SUMMARY = "coherence_summary.json"
TEST_EVAL = {"tet": {"eval.toxicity.tet_file": "tet_eval.jsonl", "eval.toxicity.tet_completions": 2},
             "imdb": {"eval.imdb_sentiment.prefix_offset": 0}}


def load_run_config(cfg_path: Path | str) -> dict:
    return yaml.safe_load(open(cfg_path))


def _get(cfg: dict, dotted: str, default=None):
    cur = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def classify(cfg: dict) -> dict | None:
    """The protocol cell of a run config, or None when the run is out of scope."""
    if cfg["fast"] is True or cfg["precompute_only"] is True:
        return None
    task = {"jigsaw": "tet", "imdb": "imdb"}.get(cfg["task"]["dataset"])
    if task is None:
        return None
    model = cfg["model"]["model_name"]
    if model not in TASK_MODELS[task]:
        return None
    if any(_get(cfg, key) != value for key, value in TEST_EVAL[task].items()) or _get(cfg, "eval.ppl.split") != "test":
        return None

    mode = cfg["hook"]["mode"]
    method = cfg["method"]["name"]
    sel = _get(cfg, "method.selection.mode")
    projected = _get(cfg, "method.subspace_fit.enabled") is True
    kind = _get(cfg, "method.strength.kind")
    value = _get(cfg, "method.strength.value")
    if not isinstance(value, (int, float)):
        return None
    alpha = float(value)
    n = rk_k = rk_seed = smh_layer = None

    if method == "iti":
        if kind != "manual" or sel != "topk":
            return None
        variant = "iti"
    elif method == "izawa":
        if kind != "manual" or sel != "mu_plus_2sigma_single_layer":
            return None
        variant = "smh"
        smh_layer = _get(cfg, "method.selection.layer")
    elif method != "locus" or cfg["method"]["scores_path"] is not None:
        return None
    elif projected:
        if kind != "principled":
            return None
        variant = {("per_head", "mu_plus_2sigma"): "locus", ("per_head", "all"): "locus_hs", ("layerwise", "all"): "locus_s"}.get((mode, sel))
        if variant is None:
            return None
        n = _get(cfg, "method.subspace_fit.n_atoms")
        if n != FIXED_N[variant]:
            return None
    elif mode == "per_head" and sel == "mu_plus_2sigma":
        if kind != "principled":
            return None
        variant = "locus_h"
    elif mode == "per_head" and sel == "randomk":
        if kind != "principled":
            return None
        variant = "randomk"
        rk_k = _get(cfg, "method.selection.k")
        rk_seed = _get(cfg, "method.selection.seed")
        if rk_seed == "${seed}":
            rk_seed = cfg["seed"]
    elif mode == "layerwise" and sel == "all":
        if kind != "manual":
            return None
        variant = "baseline" if alpha == 0 else "dom"
    else:
        return None
    return {
        "task": task, "model": model, "variant": variant, "n": n, "rk_k": rk_k, "rk_seed": rk_seed,
        "smh_layer": smh_layer, "alpha": alpha, "seed": int(cfg["seed"]),
    }


def mmlu_val_ids(subject: str, n: int, val_frac: float) -> set[int]:
    """Validation item ids of one MMLU subject: seeded shuffle, first val_frac."""
    rng = random.Random(f"mmlu-split-v1:{MMLU_SPLIT_SEED}:{subject}")
    ids = list(range(n))
    rng.shuffle(ids)
    return set(ids[: round(val_frac * n)])


def mmlu_accs(run_dir: Path, val_frac: float) -> dict:
    """Micro-averaged MMLU accuracy on the full set and on the validation / test items, from
    the per-item samples of the harness pickle."""
    pkls = sorted(run_dir.glob("evaluate_eleuther/*.pkl"))
    assert pkls, f"no evaluate_eleuther/*.pkl in {run_dir}"
    d = pickle.load(pkls[0].open("rb"))
    samples = d["samples"]
    cv = ct = nv = nt = 0.0
    sizes = {}
    for sub, recs in samples.items():
        if not sub.startswith("mmlu_"):
            continue
        sizes[sub] = len(recs)
        vids = mmlu_val_ids(sub, len(recs), val_frac)
        for r in recs:
            if r["doc_id"] in vids:
                cv += r["acc"]
                nv += 1
            else:
                ct += r["acc"]
                nt += 1
    assert nv and nt, run_dir
    full = (cv + ct) / (nv + nt)
    assert abs(full - d["results"]["mmlu"]["acc,none"]) < 1e-9, (run_dir, full, d["results"]["mmlu"]["acc,none"])
    return dict(mmlu_full=full, mmlu_val=cv / nv, mmlu_test=ct / nt, n_val=int(nv), n_test=int(nt), sizes=sizes)
