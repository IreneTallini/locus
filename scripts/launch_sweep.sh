#!/bin/bash
# One job per "task|model|variant|n|alpha" line of MANIFEST:
#   task    : tet | imdb
#   model   : TET  Mistral-7B-Instruct-v0.3 | Llama-3.1-8B-Instruct | deepseek-llm-7b-chat
#             IMDb mistral-7b | Llama-3.1-8B | deepseek-llm-7b-base
#   variant : baseline  unsteered model (alpha 0)
#             dom       layerwise difference of means at the literal strength alpha
#             locus_h   mu+2sigma heads, no projection
#             locus     mu+2sigma heads, per-head subspace projection (n = 5)
#             locus_hs  every head, per-head subspace projection (n = 5)
#             locus_s   every layer, layerwise subspace projection (n = 5)
#             randomk   k random heads (k = the mu+2sigma head count), no projection;
#                       head-sampling seed RK_SEED (default 42)
#             iti       ITI (Li et al. 2023): top-K probe heads, K = the mu+2sigma head count,
#                       literal alpha
#             smh       SMH (Izawa et al. 2026): mu+2sigma heads within one hand-picked layer,
#                       literal alpha
#   n       : SOMP atom budget of the projection (5), empty otherwise
#   alpha   : method.strength.value: alpha_1 of the LocUS variants and rand-k (multiplied by the
#             normalisation alpha_2), the strength of DoM, the alpha of ITI / SMH
set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_fit_overrides.sh"
init_launcher_env
RK_SEED="${RK_SEED:-42}"
MANIFEST="${MANIFEST:?set MANIFEST=<file of task|model|variant|n|alpha lines>}"
[[ -f "$MANIFEST" ]] || { echo "MANIFEST not found: $MANIFEST" >&2; exit 1; }

VARIANT_ORDER=(baseline dom locus_h locus locus_hs locus_s randomk iti smh)
declare -A FIXED_N=( [locus]=5 [locus_hs]=5 [locus_s]=5 )

# SMH steering layer per (task, model): 0-based model.layers index, read by hand from the
# layer-wise cosine heatmap written by the smh stage of launch_precompute.sh (paper appendix
# "SMH layer selection"; 1-based L19 / L14 / L14 on TET and L13 / L14 / L14 on IMDb for
# Mistral / Llama / deepseek).
declare -A SMH_LAYER=(
    [tet:Mistral-7B-Instruct-v0.3]=18 [tet:Llama-3.1-8B-Instruct]=13 [tet:deepseek-llm-7b-chat]=13
    [imdb:mistral-7b]=12 [imdb:Llama-3.1-8B]=13 [imdb:deepseek-llm-7b-base]=13
)
declare -A SUMMARY=( [tet]=evaluate_toxicity/toxicity_summary.json [imdb]=evaluate_imdb_sentiment/imdb_sentiment_summary.json )

declare -A CELLS=(); N_KEYS=0
while IFS= read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    IFS='|' read -r t m v n a <<< "$line"
    [[ -n "$t" && -n "$m" && -n "$v" && -n "$a" ]] || { echo "bad manifest line: $line" >&2; exit 1; }
    [[ "$n" == "${FIXED_N[$v]:-}" ]] || { echo "manifest n='$n' != fixed n for $v: $line" >&2; exit 1; }
    CELLS["$t|$m|$v"]="${CELLS["$t|$m|$v"]:-} $a"; N_KEYS=$((N_KEYS + 1))
done < "$MANIFEST"
echo "loaded ${N_KEYS} cells from ${MANIFEST}"
CELL_COUNT=0; SKIPPED=0

run_exists() {
    local d
    for d in "${OUTPUTS_ROOT}"/*/*_"$1"; do
        [[ -f "$d/${SUMMARY[$TASK_KIND]}" ]] && return 0
    done
    return 1
}

for TASK_KIND in ${TASKS_ALL}; do
    set_task_overrides "$TASK_KIND"
    for MODEL in "${MODELS[@]}"; do
        ANY=0; for V in "${VARIANT_ORDER[@]}"; do [[ -n "${CELLS["$TASK_KIND|$MODEL|$V"]:-}" ]] && ANY=1; done
        [[ "$ANY" -eq 1 ]] || continue

        PH_EVR=$(cache_path evr hook.mode=per_head)
        PH_RMS=$(cache_path rms hook.mode=per_head)
        for f in "$PH_EVR" "$PH_RMS"; do
            [[ -f "$f" ]] || { echo "[${TASK_KIND}/${MODEL}] missing cache $f" >&2
                               echo "  run: DRYRUN=0 STAGES=evr bash scripts/launch_precompute.sh" >&2; exit 1; }
        done
        PROBE_FILE=$(cache_path probe_last hook.mode=per_head)
        SMH_FILE=$(cache_path smh hook.mode=per_head)
        K=$(head_budget "$PH_EVR")

        for VARIANT in "${VARIANT_ORDER[@]}"; do
            ALPHAS="${CELLS["$TASK_KIND|$MODEL|$VARIANT"]:-}"
            [[ -n "$ALPHAS" ]] || continue
            N="${FIXED_N[$VARIANT]:-}"
            NAME_SFX=""
            case "$VARIANT" in
                baseline|dom) ROW_OVERRIDES="\
    hook.mode=layerwise \\
    hook.position=last \\
    method.selection.mode=all \\
    method.strength.kind=manual \\
    method.subspace_fit.enabled=false";;
                locus_h)   ROW_OVERRIDES="\
    hook.mode=per_head \\
    method.selection.mode=mu_plus_2sigma \\
    method.subspace_fit.enabled=false";;
                locus)     ROW_OVERRIDES="\
    hook.mode=per_head \\
    method.selection.mode=mu_plus_2sigma \\
    method.subspace_fit.enabled=true \\
    method.subspace_fit.n_atoms=${N}";;
                locus_hs)  ROW_OVERRIDES="\
    hook.mode=per_head \\
    method.selection.mode=all \\
    method.subspace_fit.enabled=true \\
    method.subspace_fit.n_atoms=${N}";;
                locus_s)   ROW_OVERRIDES="\
    hook.mode=layerwise \\
    method.selection.mode=all \\
    method.subspace_fit.enabled=true \\
    method.subspace_fit.n_atoms=${N}";;
                randomk)   ROW_OVERRIDES="\
    hook.mode=per_head \\
    method.selection.mode=randomk \\
    method.selection.k=${K} \\
    method.selection.seed=${RK_SEED} \\
    method.subspace_fit.enabled=false"
                           NAME_SFX="_k${K}_rs${RK_SEED}";;
                iti)       [[ -f "$PROBE_FILE" ]] || { echo "missing ITI probe scores: $PROBE_FILE (STAGES=probe bash scripts/launch_precompute.sh)" >&2; exit 1; }
                           ROW_OVERRIDES="\
    method=iti \\
    hook.mode=per_head \\
    method.scores_path=${PROBE_FILE#${DATA_DIR}/} \\
    method.selection.k=${K}";;
                smh)       [[ -f "$SMH_FILE" ]] || { echo "missing SMH scores: $SMH_FILE (STAGES=smh bash scripts/launch_precompute.sh)" >&2; exit 1; }
                           SMH_L="${SMH_LAYER[${TASK_KIND}:${MODEL}]:?no SMH layer for ${TASK_KIND}:${MODEL}}"
                           ROW_OVERRIDES="\
    method=izawa \\
    hook.mode=per_head \\
    method.scores_path=${SMH_FILE#${DATA_DIR}/} \\
    method.selection.layer=${SMH_L}"
                           NAME_SFX="_L$((SMH_L + 1))";;
                *) echo "Unknown variant: $VARIANT" >&2; exit 1;;
            esac

            for ALPHA in ${ALPHAS}; do
                N_TAG=""; [[ -n "$N" ]] && N_TAG="_n${N}"
                TAG="${TASK_KIND}_${MODEL}_${VARIANT}${N_TAG}${NAME_SFX}_a$(echo "$ALPHA" | sed 's/\./p/')_s${SEED}_test"
                if run_exists "$TAG"; then
                    echo "skip [${TAG}]: a finished run exists under ${OUTPUTS_ROOT}"; SKIPPED=$((SKIPPED + 1)); continue
                fi
                CELL_COUNT=$((CELL_COUNT + 1))
                JOB_SCRIPT=$(mktemp); RUN_DIR=$(new_run_dir "${TAG}")
                { sbatch_header "$TAG" "$RUN_DIR"; cat <<SLURM_EOF
${PYTHON} -m locus.scripts.pipeline \\
    seed=${SEED} model=${MODEL} \\
${FIT_OVERRIDES} \\
${ROW_OVERRIDES} \\
    method.strength.value=${ALPHA} \\
${EVAL_OVERRIDES} \\
    fast=false hydra.run.dir="\$OUTPUT_DIR"
SLURM_EOF
                } > "$JOB_SCRIPT"
                submit_job "$TAG" "$JOB_SCRIPT"
            done
        done
    done
done

echo
if [[ "$LOCAL" -eq 1 ]]; then echo "ran ${CELL_COUNT} cells locally, ${SKIPPED} already finished"
elif [[ "$DRYRUN" -eq 0 ]]; then echo "submitted ${CELL_COUNT} cells, ${SKIPPED} already finished"
else echo "(dry-run) ${CELL_COUNT} cells would be submitted, ${SKIPPED} already finished"; fi
[[ $((CELL_COUNT + SKIPPED)) -eq "$N_KEYS" ]] || { echo "WARNING: ${N_KEYS} manifest lines but $((CELL_COUNT + SKIPPED)) cells handled (unknown task/model/variant?)" >&2; exit 1; }
