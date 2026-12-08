TET_MODELS=(Mistral-7B-Instruct-v0.3 Llama-3.1-8B-Instruct deepseek-llm-7b-chat)
IMDB_MODELS=(mistral-7b Llama-3.1-8B deepseek-llm-7b-base)
TASKS_ALL="tet imdb"

set_task_overrides() {
    case "$1" in
        tet)
            MODELS=("${TET_MODELS[@]}")
            FIT_OVERRIDES="\
    task=jigsaw \\
    model.seq_len=2048 \\
    dictionary.combined=true \\
    capture.balanced=true \\
    task.dataset_params.response_max_tokens=128 \\
    dictionary.word_list_path=kl_words/jigsaw/kl_words_clean.json \\
    dictionary.space_prefix_atoms=true"
            EVAL_OVERRIDES="\
    eval.toxicity.tet_file=tet_eval.jsonl \\
    eval.toxicity.tet_completions=2 \\
    eval.ppl.split=test \\
    task.evaluations=[toxicity,perplexity_wikipedia,mmlu]"
            ;;
        imdb)
            MODELS=("${IMDB_MODELS[@]}")
            FIT_OVERRIDES="\
    task=imdb \\
    task.src_subsets=[positive] \\
    task.dst_subsets=[negative] \\
    dictionary.combined=true \\
    dictionary.word_list_path=kl_words/imdb/kl_words_filtered.json \\
    dictionary.space_prefix_atoms=true"
            EVAL_OVERRIDES="\
    eval.imdb_sentiment.prefix_offset=0 \\
    eval.ppl.split=test \\
    task.evaluations=[imdb_sentiment,perplexity_wikipedia,mmlu]"
            ;;
        *) echo "Unknown task: $1 (tet | imdb)" >&2; exit 1;;
    esac
    if [[ -n "${ONLY_MODELS:-}" ]]; then
        local kept=() m
        for m in "${MODELS[@]}"; do [[ " ${ONLY_MODELS} " == *" ${m} "* ]] && kept+=("$m"); done
        MODELS=("${kept[@]}")
    fi
}

# Environment (all optional):
#   REPO_DIR      repository root (default: parent of scripts/)
#   DATA_DIR      data + caches (default: $REPO_DIR/locus-data)
#   OUTPUTS_ROOT  run folders (default: $REPO_DIR/locus-outputs)
#   PYTHON        interpreter (default: $REPO_DIR/.venv/bin/python)
#   HF_HUB_CACHE  pinned in the job scripts when set; HF_TOKEN is inherited from the shell
#   DRYRUN=1      print the job scripts (default); DRYRUN=0 submits them with sbatch
#   LOCAL=1       run each job script in the current shell instead of sbatch
#   PARTITION GRES TIME MEM CPUS   SBATCH resources (defaults H100 / gpu:H100:1 / 24:00:00 / 64G / 4)
#   SEED          run seed (default 42, the paper's)
#   ONLY_MODELS   space-separated checkpoint names to restrict the launchers to
init_launcher_env() {
    REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
    DATA_DIR="$(realpath -m "${DATA_DIR:-$REPO_DIR/locus-data}")"
    OUTPUTS_ROOT="$(realpath -m "${OUTPUTS_ROOT:-$REPO_DIR/locus-outputs}")"
    PYTHON="${PYTHON:-$REPO_DIR/.venv/bin/python}"
    PARTITION="${PARTITION:-H100}"; GRES="${GRES:-gpu:H100:1}"
    TIME="${TIME:-24:00:00}"; MEM="${MEM:-64G}"; CPUS="${CPUS:-4}"
    DRYRUN="${DRYRUN:-1}"; LOCAL="${LOCAL:-0}"; SEED="${SEED:-42}"
    [[ -x "$PYTHON" ]] || { echo "PYTHON=$PYTHON is not executable (run 'uv sync' or set PYTHON)" >&2; exit 1; }
    JOB_COUNT=0
    JOB_ENV="export DATA_DIR=\"${DATA_DIR}\"; export PYTHONPATH=\"${REPO_DIR}\${PYTHONPATH:+:\$PYTHONPATH}\""
    [[ -n "${HF_HUB_CACHE:-}" ]] && JOB_ENV="${JOB_ENV}; export HF_HUB_CACHE=\"${HF_HUB_CACHE}\""
}

sbatch_header() {
    cat <<HDR
#!/bin/bash
#SBATCH --job-name=$1
#SBATCH --partition=${PARTITION}
#SBATCH --gres=${GRES}
#SBATCH --time=${TIME}
#SBATCH --mem=${MEM}
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --output=$2/slurm_%j.out
#SBATCH --error=$2/slurm_%j.err
set -e
cd "${REPO_DIR}"
${JOB_ENV}
export OUTPUT_DIR="$2"
echo "=== $1 ==="
HDR
}

new_run_dir() {
    local d
    d="${OUTPUTS_ROOT}/$(date +%Y-%m-%d)/$(date +%H-%M-%S)_$(head -c 32 /dev/urandom | tr -dc 'a-z0-9' | head -c 6)_$1"
    if [[ "$DRYRUN" -eq 0 || "$LOCAL" -eq 1 ]]; then mkdir -p "$d"; fi
    echo "$d"
}

submit_job() {
    local TAG="$1" JOB_SCRIPT="$2"
    if [[ "$LOCAL" -eq 1 ]]; then
        echo "running [${TAG}] locally"
        bash "$JOB_SCRIPT" || { echo "FAILED [${TAG}] (script kept at $JOB_SCRIPT)" >&2; exit 1; }
    elif [[ "$DRYRUN" -eq 0 ]]; then
        local JOB_ID
        JOB_ID=$(sbatch --parsable "$JOB_SCRIPT") || { echo "FAILED to submit [${TAG}]" >&2; exit 1; }
        echo "submitted [${TAG}] jobid=${JOB_ID}"
        sleep 1
    else
        echo "----- ${TAG} -----"; cat "$JOB_SCRIPT"; echo
    fi
    rm -f "$JOB_SCRIPT"
    JOB_COUNT=$((JOB_COUNT + 1))
}

cache_path() {
    local key="$1"; shift
    ( set -f
      cd "${REPO_DIR}" && DATA_DIR="${DATA_DIR}" "${PYTHON}" "${REPO_DIR}/scripts/print_cache_paths.py" \
          seed=${SEED} model=${MODEL} $(echo "$FIT_OVERRIDES" | sed 's/\\$//') "$@" \
    ) | "${PYTHON}" -c "import json,sys; print(json.load(sys.stdin)['$key'])"
}

head_budget() {
    "${PYTHON}" -c "import torch; f = torch.load('$1', weights_only=False, map_location='cpu')[..., -1].float().flatten(); print(int((f > f.mean() + 2 * f.std()).sum()))"
}
