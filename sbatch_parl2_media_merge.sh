#!/bin/bash -l
#SBATCH --job-name=parl2_media_merge
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/parl2_media_merge_%j.out
#SBATCH --error=logs/parl2_media_merge_%j.err
#SBATCH --mail-user=maxime.kaiser@unil.ch
#SBATCH --mail-type=END,FAIL

# PIPELINE PARLEMENTAIRE — étape 2 : fusion des tâches de parl1 + résumé.
# Soumis automatiquement par sbatch_parl1_media_array.sh. À la main :
#   sbatch sbatch_parl2_media_merge.sh <ARRAY_ID de parl1>
#
# Output : data/output/parl2_media_merge_job<ID>/
#   parl_media_merged.{parquet,csv}  toutes les colonnes + MEDIA_REF, media_evidence, media_kw_flag
#   summary_by_year.csv / summary_by_type.csv   part de YES
#   validation_sample.csv           100 YES + 100 NO tirés au hasard (contrôle manuel)
#   eval_vs_gold/                   précision / rappel vs gold/parl_media_gold_MANUAL_test200.csv (si présent)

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
    echo "[ERROR] PREV_JOB_ID manquant : sbatch sbatch_parl2_media_merge.sh <ARRAY_ID de parl1>"
    exit 1
fi

OUTDIR="$WORKDIR/data/output/parl2_media_merge_job${SLURM_JOB_ID:-manual}"
mkdir -p logs "$OUTDIR"

export INBASE="$WORKDIR/data/output/parl1_media_array_job${PREV_JOB_ID}/parl_media"
export OUTDIR
export NUM_TASKS="${NUM_TASKS:-4}"   # = NUM_TASKS de sbatch_parl1_media_array.sh

echo "=== MERGE parl1 media array job ${PREV_JOB_ID} ==="
echo "DATE=$(date -Is)"

# Annotations manuelles (si le fichier existe) : évaluation automatique → eval_vs_gold/
GOLD="${GOLD:-$WORKDIR/gold/parl_media_gold_MANUAL_test200.csv}"

python3 scripts/parl2_media_merge.py --inbase "$INBASE" --outdir "$OUTDIR" --num_tasks "$NUM_TASKS" --gold "$GOLD"

echo "Merge terminé. Résultats dans: $OUTDIR"
