# parl4_bureau_merge.py
"""
Pipeline parlementaire — étape 4 : fusion des tâches de parl3_bureau_array.py
(bureaucracy bashing), résumés, échantillon de validation, évaluation vs gold.

Même code que parl2_media_merge.py (fonction main), avec les colonnes de la
question bureaucracy bashing. Mêmes options (--threshold, --threshold_mp, --gold ...).
Sorties : parl_bureau_merged.{parquet,csv}, summary_by_*.csv, validation_sample.csv
(colonne à remplir : MANUAL_BUREAU_REF), eval_vs_gold/.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from parl2_media_merge import main

BUREAU_DEFAULTS = dict(score_col="p_bureau", label_col="BUREAU_REF", kw_col="bureau_kw_flag",
                       mass_col="bureau_p_mass", manual_col="MANUAL_BUREAU_REF", out_prefix="parl_bureau",
                       array_sbatch="sbatch_parl3_bureau_array.sh")

if __name__ == "__main__":
    raise SystemExit(main(BUREAU_DEFAULTS))
