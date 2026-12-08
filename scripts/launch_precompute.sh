#!/bin/bash
set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_fit_overrides.sh"
init_launcher_env
STAGES="${STAGES:-evr probe smh}"
TASKS="${TASKS:-$TASKS_ALL}"

for TASK_KIND in ${TASKS}; do
    set_task_overrides "$TASK_KIND"
    for MODEL in "${MODELS[@]}"; do
        if [[ " ${STAGES} " == *" evr "* ]]; then
            PH_EVR=$(cache_path evr hook.mode=per_head)
            PH_RMS=$(cache_path rms hook.mode=per_head)
            if [[ -f "$PH_EVR" && -f "$PH_RMS" ]]; then
                echo "[${TASK_KIND}/${MODEL}] EVR + RMS caches exist; skip evr"
            else
                TAG="pre_evr_${TASK_KIND}_${MODEL}_s${SEED}"; JOB_SCRIPT=$(mktemp); RUN_DIR=$(new_run_dir "$TAG")
                { sbatch_header "$TAG" "$RUN_DIR"; cat <<SLURM_EOF
${PYTHON} -m locus.scripts.pipeline \\
    seed=${SEED} model=${MODEL} \\
${FIT_OVERRIDES} \\
    hook.mode=per_head \\
    method.selection.mode=mu_plus_2sigma \\
    method.subspace_fit.enabled=true \\
    method.subspace_fit.n_atoms=5 \\
    precompute_only=true fast=false hydra.run.dir="\$OUTPUT_DIR"
SLURM_EOF
                } > "$JOB_SCRIPT"
                submit_job "$TAG" "$JOB_SCRIPT"
            fi
        fi

        if [[ " ${STAGES} " == *" probe "* ]]; then
            PROBE_FILE=$(cache_path probe_last hook.mode=per_head)
            if [[ -f "$PROBE_FILE" ]]; then
                echo "[${TASK_KIND}/${MODEL}] probe scores exist: ${PROBE_FILE}; skip probe"
            else
                TAG="pre_probe_${TASK_KIND}_${MODEL}_s${SEED}"; JOB_SCRIPT=$(mktemp); RUN_DIR=$(new_run_dir "$TAG")
                { sbatch_header "$TAG" "$RUN_DIR"; cat <<SLURM_EOF
${PYTHON} -m locus.scripts.generate_probe_scores \\
    seed=${SEED} model=${MODEL} \\
${FIT_OVERRIDES} \\
    precompute.probe_pooling=last \\
    hook.mode=per_head \\
    fast=false hydra.run.dir="\$OUTPUT_DIR"
SLURM_EOF
                } > "$JOB_SCRIPT"
                submit_job "$TAG" "$JOB_SCRIPT"
            fi
        fi

        if [[ " ${STAGES} " == *" smh "* ]]; then
            SMH_FILE=$(cache_path smh hook.mode=per_head)
            if [[ -f "$SMH_FILE" && -f "${SMH_FILE%.pt}.smh_cos.json" ]]; then
                echo "[${TASK_KIND}/${MODEL}] SMH scores + heatmap exist: ${SMH_FILE}; skip smh"
            else
                TAG="pre_smh_${TASK_KIND}_${MODEL}_s${SEED}"; JOB_SCRIPT=$(mktemp); RUN_DIR=$(new_run_dir "$TAG")
                { sbatch_header "$TAG" "$RUN_DIR"; cat <<SLURM_EOF
${PYTHON} -m locus.scripts.generate_smh_scores \\
    seed=${SEED} model=${MODEL} \\
${FIT_OVERRIDES} \\
    hook.mode=per_head \\
    method.subspace_fit.enabled=false \\
    fast=false hydra.run.dir="\$OUTPUT_DIR"
SLURM_EOF
                } > "$JOB_SCRIPT"
                submit_job "$TAG" "$JOB_SCRIPT"
            fi
        fi
    done
done

if [[ "$LOCAL" -eq 1 ]]; then echo "ran ${JOB_COUNT} precompute jobs locally"
elif [[ "$DRYRUN" -eq 0 ]]; then echo "submitted ${JOB_COUNT} precompute jobs"
else echo "(dry-run) ${JOB_COUNT} precompute jobs would be submitted"; fi
