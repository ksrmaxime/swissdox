#!/bin/bash -l
#SBATCH --job-name=parl3_bureau_array
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/parl3_bureau_array_%A_%a.out
#SBATCH --error=logs/parl3_bureau_array_%A_%a.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL
#SBATCH --array=0-3  # 4 tâches (1 GPU chacune)

# PIPELINE PARLEMENTAIRE — étape 3 : le Vorstoss utilise-t-il du BUREAUCRACY BASHING
# (critique générale de la bureaucratie, de la paperasse, d'un État trop gros ou de la
# surréglementation pour justifier son argumentation) ? Apertus-8B, LOGIT PROBE → p_bureau.
# Prompt : src/bureau_prompts.py. Même texte lu que parl1 (Motions / Postulats : demande + Begründung).
#
# Lancé AUTOMATIQUEMENT à la fin de parl2 (chaîne parl1 → parl2 → parl3 → parl4).
# Seul : sbatch sbatch_parl3_bureau_array.sh [MAX_ROWS]      (test : … 200)
# Output : data/output/parl3_bureau_array_job<ARRAY_ID>/parl_bureau_task*.parquet
#
# REPRISE : RESUME_ARRAY_ID=<ID de l'array d'origine> sbatch --array=1,3 sbatch_parl3_bureau_array.sh [MAX_ROWS]
#
# Le merge (sbatch_parl4_bureau_merge.sh) est soumis AUTOMATIQUEMENT par la 1re tâche.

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
OUTDIR="$WORKDIR/data/output/parl3_bureau_array_job${RUN_ID}"
if [ -n "${RESUME_ARRAY_ID:-}" ]; then
    echo "[INFO] REPRISE dans le dossier existant de l'array ${RESUME_ARRAY_ID}"
fi
OUTBASE="$OUTDIR/parl_bureau"
mkdir -p logs "$OUTDIR"

# ── INPUT ─────────────────────────────────────────────────────────────────────
INPUT="${INPUT:-$WORKDIR/data/ALL_INTERV_PARL_DE_+_RESP_ALL_DEPT.csv}"
if [ ! -f "$INPUT" ]; then
    echo "[ERROR] Fichier d'entrée introuvable : $INPUT"; exit 1
fi
MAX_ROWS="${1:-}"

echo "=== SLURM ARRAY (parl3 bureaucracy bashing) ==="
echo "ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID:-<unset>} TASK_ID=${SLURM_ARRAY_TASK_ID:-<unset>}"
echo "HOST=$(hostname) PARTITION=${SLURM_JOB_PARTITION:-<unset>}"
echo "INPUT=$INPUT"
echo "DATE=$(date -Is)"
nvidia-smi -L || true

MODEL_PATH=/reference/LLM/swiss-ai/Apertus-8B-Instruct-2509
DTYPE=bf16
BACKEND=transformers
NUM_TASKS=4  # nombre TOTAL de tâches (= --array=0-3) ; ne pas changer pour une reprise
BUREAU_THRESHOLD="${BUREAU_THRESHOLD:-0.5}"  # provisoire : à calibrer sur un gold (comme pour les médias)

MAX_ROWS_ARGS=()
if [ -n "$MAX_ROWS" ]; then
    echo "[INFO] MAX_ROWS=$MAX_ROWS : $MAX_ROWS Vorstösse tirés au hasard (seed 42) seront traités."
    MAX_ROWS_ARGS=(--max_rows "$MAX_ROWS")
fi

# ── MERGE AUTOMATIQUE (parl4) ─────────────────────────────────────────────────
if [ "${SLURM_ARRAY_TASK_ID}" = "${SLURM_ARRAY_TASK_MIN:-0}" ]; then
    MERGE_MSG=$(env -u RESUME_ARRAY_ID NUM_TASKS="$NUM_TASKS" BUREAU_THRESHOLD="$BUREAU_THRESHOLD" \
        sbatch --dependency=afterok:${SLURM_ARRAY_JOB_ID} \
        "$WORKDIR/sbatch_parl4_bureau_merge.sh" "$RUN_ID") \
        && echo "[INFO] Merge parl4 soumis automatiquement : ${MERGE_MSG}" \
        || echo "[WARN] Soumission automatique du merge impossible. À la main : sbatch sbatch_parl4_bureau_merge.sh ${RUN_ID}"
fi

if [ "${SLURM_ARRAY_TASK_ID}" -ge "$NUM_TASKS" ]; then
    echo "[ERROR] SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID} >= NUM_TASKS=${NUM_TASKS}"; exit 1
fi

python scripts/parl3_bureau_array.py \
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
  --threshold "$BUREAU_THRESHOLD" \
  --num_tasks "$NUM_TASKS" \
  ${MAX_ROWS_ARGS[@]+"${MAX_ROWS_ARGS[@]}"}

echo "Task ${SLURM_ARRAY_TASK_ID} terminée."
