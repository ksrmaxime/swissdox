#!/bin/bash -l
#SBATCH --job-name=parl4_bureau_merge
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/parl4_bureau_merge_%j.out
#SBATCH --error=logs/parl4_bureau_merge_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL

# PIPELINE PARLEMENTAIRE — étape 4 : fusion des tâches de parl3 (bureaucracy bashing)
# + résumés + échantillon de validation + évaluation vs gold (si présent).
# Soumis automatiquement par sbatch_parl3_bureau_array.sh. À la main :
#   sbatch sbatch_parl4_bureau_merge.sh <ARRAY_ID de parl3>
#
# Output : data/output/parl4_bureau_merge_job<ID>/
#   parl_bureau_merged.{parquet,csv}  toutes les colonnes + p_bureau, BUREAU_REF, bureau_kw_flag
#   summary_by_year.csv / summary_by_type.csv
#   validation_sample.csv             200 lignes stratifiées (colonne à remplir : MANUAL_BUREAU_REF)
#   eval_vs_gold/                     si gold/parl_bureau_gold_MANUAL_*.csv existe (BUREAU_GOLD=…)

set -eo pipefail
export PYTHONUNBUFFERED=1

module purge
dcsrsoft use 20241118
module load python/3.12.1

set -u
WORKDIR=/work/FAC/FDCA/IDHEAP/mhinterl/parp/SWISSDOX_REPO
cd "$WORKDIR"
source .venv/bin/activate

PREV_JOB_ID="${1:-}"
if [ -z "$PREV_JOB_ID" ]; then
    echo "[ERROR] PREV_JOB_ID manquant : sbatch sbatch_parl4_bureau_merge.sh <ARRAY_ID de parl3>"
    exit 1
fi

OUTDIR="$WORKDIR/data/output/parl4_bureau_merge_job${SLURM_JOB_ID:-manual}"
mkdir -p logs "$OUTDIR"

INBASE="$WORKDIR/data/output/parl3_bureau_array_job${PREV_JOB_ID}/parl_bureau"
NUM_TASKS="${NUM_TASKS:-4}"   # = NUM_TASKS de sbatch_parl3_bureau_array.sh

echo "=== MERGE parl3 bureau array job ${PREV_JOB_ID} ==="
echo "DATE=$(date -Is)"

# Gold (à créer après le 1er run) : gold/parl_bureau_gold_MANUAL_v1_500.csv (+ _KEY.csv)
BUREAU_GOLD="${BUREAU_GOLD:-$WORKDIR/gold/parl_bureau_gold_MANUAL_v1_500.csv}"
# Seuil PROVISOIRE (pas encore calibré). Plus tard : BUREAU_THRESHOLD=… BUREAU_THRESHOLD_MP=…
BUREAU_THRESHOLD="${BUREAU_THRESHOLD:-0.5}"
MP_ARGS=()
if [ -n "${BUREAU_THRESHOLD_MP:-}" ]; then MP_ARGS=(--threshold_mp "$BUREAU_THRESHOLD_MP"); fi
echo "Seuil : ${BUREAU_THRESHOLD}${BUREAU_THRESHOLD_MP:+ (Motions/Postulats : $BUREAU_THRESHOLD_MP)}"

python3 scripts/parl4_bureau_merge.py --inbase "$INBASE" --outdir "$OUTDIR" --num_tasks "$NUM_TASKS" \
    --gold "$BUREAU_GOLD" --threshold "$BUREAU_THRESHOLD" ${MP_ARGS[@]+"${MP_ARGS[@]}"}

echo "Merge terminé. Résultats dans: $OUTDIR"
