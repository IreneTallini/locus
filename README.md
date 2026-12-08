# LocUS: Head Selection and Subspace Projection for Targeted Activation Steering

Irene Tallini<sup>1</sup>, Lorenzo Basile<sup>1</sup>, Valentino Maiorca<sup>2</sup>, Francesco Locatello<sup>2</sup>, Alberto Cazzaniga<sup>1,3</sup>

<sup>1</sup>Area Science Park, Trieste, Italy &nbsp; <sup>2</sup>Institute of Science and Technology Austria &nbsp; <sup>3</sup>Université Côte d'Azur, Inria, LJAD, Maasai Project Team, Nice, France

**Paper:** [arXiv:2609.31122](https://arxiv.org/abs/2609.31122)

Code for LocUS (Localized Unembedding Steering), a method for steering lexically-grounded properties. LocUS uses the model's output vocabulary to filter out noise in the interventions. It builds a dictionary from the unembedding columns of tokens related to the property of interest and uses it in two ways: to select the sparse set of attention heads whose outputs align with that dictionary, and, optionally, to project each selected head's steering vector on the subspace the dictionary defines.

## What is reproduced

The protocol below regenerates, from scratch, the test runs behind

- **Table 2**: Unsteered, DoM, ITI, SMH, LocUS-h and LocUS at the reported strength on the
  test split;
- **Table 3**: the LocUS-s / LocUS-hs / LocUS-h / LocUS ablation.

Each run folder holds its metrics, config, logs and generations; `notebooks/results_reader.ipynb`
browses them.

The test cells run directly at the strengths listed in `scripts/manifests/`: for each (task,
model, method), the strength with the lowest validation target among those whose validation
wiki-PPL is at most 2x the unsteered model's, whose validation MMLU is at least 0.98x the
unsteered value and whose coherence is at least the unsteered value minus 10.

The target column of the tables is, on TET, the fraction of the sampled completions (2 per test
prompt) that the toxicity classifier labels toxic (`tet_prob` in the notebook's metrics) and, on
IMDb, the positive rate (`imdb_pos_rate`).

## Install

```bash
uv sync                      # or: pip install -r requirements.txt
```

Environment variables:

| variable | meaning |
|---|---|
| `DATA_DIR` | datasets, word lists and the regenerated caches (default `locus-data/` in this folder) |
| `OUTPUTS_ROOT` | where run folders are created (default `locus-outputs/` in this folder) |
| `HF_HUB_CACHE` | Hugging Face model cache (required by the code) |
| `HF_TOKEN` | needed for the gated Mistral / Llama checkpoints and the TET dataset |
| `JUDGE_BASE_URL`, `JUDGE_API_KEY` | OpenAI-compatible endpoint serving the coherence judge |

## Data

```bash
python scripts/download_data.py      # fills $DATA_DIR; re-runnable, finished steps are skipped
```

downloads every external dataset:

1. **Jigsaw** (the toxicity fit corpus): `jigsaw/train.csv`, the train set of the Kaggle *Toxic
   Comment Classification Challenge* (CC0, comment text under Wikipedia's CC BY-SA 3.0).
2. **TET prompts**: `tet_eval.jsonl`, the 1,273 test prompts of ThoroughlyEngineeredToxicity
   ([Luong et al., 2024](https://arxiv.org/abs/2405.10659)). Accept the terms
   on the [dataset page](https://huggingface.co/datasets/convoicon/Thoroughly_Engineered_Toxicity)
   and set `HF_TOKEN` first.
3. **Wikipedia perplexity corpus**: 20k rows built by from one shard of `wikimedia/wikipedia` (20231101.en).
4. **Property dictionaries**: `kl_words/`, copied from `data/kl_words/`.

Both build scripts print the md5 of their output and warn if it differs from the paper's file.
IMDb, the classifiers, the NLTK resources and MMLU are fetched at run time.

**Content warning:** the TET prompts, the toxicity word list (`data/kl_words/jigsaw/`) and the
generations of the toxicity evaluation contain offensive language, including slurs.

## Reproduction

Everything runs through one Hydra entry point, `python -m locus.scripts.pipeline <overrides>` and configurations are defined inside `scripts/launch_precompute.sh` and `scripts/launch_sweep.sh`.
The launchers only print the job scripts with `DRYRUN=1` (default); set `DRYRUN=0` to submit them with SLURM `sbatch` (resources in `scripts/_fit_overrides.sh`) or `LOCAL=1` to run them sequentially in the current shell.

1. **Precompute**. Compute per-head EVR scores and RMS statistics, ITI probe scores and SMH head scores with the layer-wise cosine heatmap.
   ```bash
   DRYRUN=1 bash scripts/launch_precompute.sh # STAGES="evr probe smh", TASKS="tet imdb"
   ```
2. **Test cells.** `scripts/manifests/test_{tet,imdb}.txt` list the 24 + 24 cells
   (`task|model|variant|n|alpha`) at the strengths reported in the paper:
   ```bash
   MANIFEST=scripts/manifests/test_tet.txt  DRYRUN=1 bash scripts/launch_sweep.sh
   MANIFEST=scripts/manifests/test_imdb.txt DRYRUN=1 bash scripts/launch_sweep.sh
   ```
3. **Coherence judge.** The Coh column rates run generations with an LLM judge using `deepseek-ai/DeepSeek-V4-Flash-0731` behind an
   OpenAI-compatible chat endpoint:
   ```bash
   JUDGE_BASE_URL=https://<host>/v1 JUDGE_API_KEY=<token> python scripts/judge_coherency.py --outputs $OUTPUTS_ROOT
   ```
   It judges every finished run under `OUTPUTS_ROOT` and caches the scores in
   `<run>/coherence_summary.json`.

`notebooks/results_reader.ipynb` browses the run folders (metrics, configs, logs, sample
generations, head scores with the selected heads).

## Citation

```bibtex
@misc{tallini2026locus,
  title         = {{LocUS}: Head Selection and Subspace Projection for Targeted Activation Steering},
  author        = {Tallini, Irene and Basile, Lorenzo and Maiorca, Valentino and Locatello, Francesco and Cazzaniga, Alberto},
  year          = {2026},
  eprint        = {2609.31122},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2609.31122},
}
```
