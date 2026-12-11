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

# PIPELINE PARLEMENTAIRE — étape 2 : fusion des tâches de parl1 + résumé + évaluation.
# Soumis automatiquement par sbatch_parl1_media_array.sh ; à la fin, soumet parl3
# (bureaucracy bashing) si CHAIN_PARL3=1 (posé par parl1). À la main (sans chaîne) :
#   sbatch sbatch_parl2_media_merge.sh <ARRAY_ID de parl1>
#
# Output : data/output/parl2_media_merge_job<ID>/
#   parl_media_merged.{parquet,csv}  toutes les colonnes + p_media, MEDIA_REF, media_kw_flag
#   summary_by_year.csv / summary_by_type.csv   part de YES
#   validation_sample.csv           200 lignes stratifiées sur p_media (contrôle manuel)
#   eval_vs_gold/                   précision / rappel (bruts et pondérés) vs gold/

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
# Gold de référence : 500 lignes stratifiées, annotées sur le texte complet (Begründung comprise).
# (Le gold test200 a été annoté sans Begründung : à n'ajouter qu'explicitement, GOLD=a.csv,b.csv)
GOLD="${GOLD:-$WORKDIR/gold/parl_media_gold_MANUAL_v2_500.csv}"

# Seuils de décision, calibrés sur gold/parl_media_gold_MANUAL_v2_500.csv (run 21978334, prompt actuel) :
#   0.15 pour Interpellations / Fragen / Anfragen ; 0.25 pour Motions / Postulats (Begründung longue).
# À recalibrer si le prompt change. Autres valeurs : MEDIA_THRESHOLD=… MEDIA_THRESHOLD_MP=… sbatch …
MEDIA_THRESHOLD="${MEDIA_THRESHOLD:-0.15}"
MEDIA_THRESHOLD_MP="${MEDIA_THRESHOLD_MP:-0.25}"
echo "Seuils : ${MEDIA_THRESHOLD} (autres types) / ${MEDIA_THRESHOLD_MP} (Motions, Postulats)"

python3 scripts/parl2_media_merge.py --inbase "$INBASE" --outdir "$OUTDIR" --num_tasks "$NUM_TASKS" --gold "$GOLD" \
    --threshold "$MEDIA_THRESHOLD" --threshold_mp "$MEDIA_THRESHOLD_MP"

echo "Merge terminé. Résultats dans: $OUTDIR"

# ── CHAÎNE : lancement de parl3 (bureaucracy bashing) ────────────────────────
if [ "${CHAIN_PARL3:-0}" = "1" ]; then
    P3_ARGS=()
    if [ -n "${CHAIN_MAX_ROWS:-}" ]; then P3_ARGS=("$CHAIN_MAX_ROWS"); fi
    P3_MSG=$(env -u RESUME_ARRAY_ID -u CHAIN_PARL3 -u NUM_TASKS INPUT="${CHAIN_INPUT:-$WORKDIR/data/ALL_INTERV_PARL_DE_+_RESP_ALL_DEPT.csv}" \
        sbatch "$WORKDIR/sbatch_parl3_bureau_array.sh" ${P3_ARGS[@]+"${P3_ARGS[@]}"}) \
        && echo "[INFO] parl3 (bureaucracy bashing) soumis automatiquement : ${P3_MSG}" \
        || echo "[WARN] Soumission de parl3 impossible. À la main : sbatch sbatch_parl3_bureau_array.sh ${CHAIN_MAX_ROWS:-}"
fi
