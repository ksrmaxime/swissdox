#!/bin/bash -l
#SBATCH --job-name=parl1_media_array
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/parl1_media_array_%A_%a.out
#SBATCH --error=logs/parl1_media_array_%A_%a.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL
#SBATCH --array=0-3  # 4 tâches (1 GPU chacune) → ~14 200 Vorstösse par tâche pour 56 830

# PIPELINE PARLEMENTAIRE — étape 1 : le Vorstoss (SubmittedText) fait-il
# référence à une couverture médiatique ? (Apertus-8B, LOGIT PROBE : un seul
# forward pass, P(YES) vs P(NO) au 1er token de la réponse → p_media)
#
# Usage  : sbatch sbatch_parl1_media_array.sh [MAX_ROWS]
# Test   : sbatch sbatch_parl1_media_array.sh 200     (200 Vorstösse tirés au hasard, seed fixe)
# Input  : data/ALL_INTERV_PARL_DE_+_RESP_ALL_DEPT.csv  (autre fichier : INPUT=<chemin> sbatch ...)
#          doit contenir ReasonText (Begründung, lue pour Motions / Postulats ; autre nom : REASON_COL=<col>)
# Output : data/output/parl1_media_array_job<ARRAY_ID>/parl_media_task*.parquet
#
# REPRISE d'une ou plusieurs tâches interrompues :
#   RESUME_ARRAY_ID=<ID de l'array d'origine> sbatch --array=1,3 sbatch_parl1_media_array.sh [MAX_ROWS]
#   → même dossier, chaque tâche repart de son checkpoint (toutes les 10 min).
#   Garder les mêmes INPUT / MAX_ROWS / NUM_TASKS que le run d'origine.
#
# CHAÎNE AUTOMATIQUE (rien à lancer à la main) :
#   parl1 (cet array, médias) → parl2 (merge médias) → parl3 (array bureaucracy bashing)
#   → parl4 (merge bureaucracy). Même MAX_ROWS et même INPUT tout au long de la chaîne.
#   Pour s'arrêter après parl2 : CHAIN_PARL3=0 sbatch sbatch_parl1_media_array.sh [MAX_ROWS]
# Seuils médias : MEDIA_THRESHOLD (défaut 0.15) et MEDIA_THRESHOLD_MP (Motions/Postulats, défaut 0.25).

set -eo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

module purge
dcsrsoft use 20241118
module load python/3.12.1

set -u
WORKDIR=/work/FAC/FDCA/IDHEAP/mhinterl/parp/SWISSDOX_REPO
cd "$WORKDIR"
source .venv/bin/activate

# ── OUTPUT ────────────────────────────────────────────────────────────────────
RUN_ID="${RESUME_ARRAY_ID:-${SLURM_ARRAY_JOB_ID}}"
OUTDIR="$WORKDIR/data/output/parl1_media_array_job${RUN_ID}"
if [ -n "${RESUME_ARRAY_ID:-}" ]; then
    echo "[INFO] REPRISE dans le dossier existant de l'array ${RESUME_ARRAY_ID}"
fi
OUTBASE="$OUTDIR/parl_media"
mkdir -p logs "$OUTDIR"

# ── INPUT ─────────────────────────────────────────────────────────────────────
INPUT="${INPUT:-$WORKDIR/data/ALL_INTERV_PARL_DE_+_RESP_ALL_DEPT.csv}"
if [ ! -f "$INPUT" ]; then
    echo "[ERROR] Fichier d'entrée introuvable : $INPUT"; exit 1
fi
MAX_ROWS="${1:-}"

echo "=== SLURM ARRAY ==="
echo "ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID:-<unset>} TASK_ID=${SLURM_ARRAY_TASK_ID:-<unset>}"
echo "HOST=$(hostname) PARTITION=${SLURM_JOB_PARTITION:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "INPUT=$INPUT"
echo "DATE=$(date -Is)"
nvidia-smi -L || true

MODEL_PATH=/reference/LLM/swiss-ai/Apertus-8B-Instruct-2509
DTYPE=bf16
BACKEND=transformers   # le logit probe ne fonctionne qu'avec transformers
NUM_TASKS=4  # nombre TOTAL de tâches (= --array=0-3) ; ne pas changer pour une reprise
MEDIA_THRESHOLD="${MEDIA_THRESHOLD:-0.15}"        # seuil des Interpellations / Fragen / Anfragen
MEDIA_THRESHOLD_MP="${MEDIA_THRESHOLD_MP:-0.25}"  # seuil des Motions / Postulats (appliqué au merge)

MAX_ROWS_ARGS=()
if [ -n "$MAX_ROWS" ]; then
    echo "[INFO] MAX_ROWS=$MAX_ROWS : $MAX_ROWS Vorstösse tirés au hasard (seed 42) seront traités."
    MAX_ROWS_ARGS=(--max_rows "$MAX_ROWS")
fi

# ── MERGE AUTOMATIQUE ─────────────────────────────────────────────────────────
# Si une tâche échoue, le merge reste en attente (DependencyNeverSatisfied) :
# relancer la tâche avec RESUME_ARRAY_ID (un nouveau merge est soumis), puis
# scancel l'ancien merge.
if [ "${SLURM_ARRAY_TASK_ID}" = "${SLURM_ARRAY_TASK_MIN:-0}" ]; then
    # env -u RESUME_ARRAY_ID : la variable de reprise ne doit pas se propager dans la chaîne
    MERGE_MSG=$(env -u RESUME_ARRAY_ID NUM_TASKS="$NUM_TASKS" \
        MEDIA_THRESHOLD="$MEDIA_THRESHOLD" MEDIA_THRESHOLD_MP="$MEDIA_THRESHOLD_MP" \
        CHAIN_PARL3="${CHAIN_PARL3:-1}" CHAIN_MAX_ROWS="$MAX_ROWS" CHAIN_INPUT="$INPUT" \
        sbatch --dependency=afterok:${SLURM_ARRAY_JOB_ID} \
        "$WORKDIR/sbatch_parl2_media_merge.sh" "$RUN_ID") \
        && echo "[INFO] Merge soumis automatiquement : ${MERGE_MSG}" \
        || echo "[WARN] Soumission automatique du merge impossible. À la main : sbatch sbatch_parl2_media_merge.sh ${RUN_ID}"
fi

if [ "${SLURM_ARRAY_TASK_ID}" -ge "$NUM_TASKS" ]; then
    echo "[ERROR] SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID} >= NUM_TASKS=${NUM_TASKS}"; exit 1
fi

python scripts/parl1_media_array.py \
  --input "$INPUT" \
  --output_base "$OUTBASE" \
  --model_path "$MODEL_PATH" \
  --dtype "$DTYPE" \
  --backend "$BACKEND" \
  --trust_remote_code \
  --text_col SubmittedText \
  --id_col ID \
  --reason_col "${REASON_COL:-ReasonText}" \
  --reason_types "Motion,Postulat" \
  --batch_size 8 \
  --threshold "$MEDIA_THRESHOLD" \
  --num_tasks "$NUM_TASKS" \
  ${MAX_ROWS_ARGS[@]+"${MAX_ROWS_ARGS[@]}"}

echo "Task ${SLURM_ARRAY_TASK_ID} terminée."
