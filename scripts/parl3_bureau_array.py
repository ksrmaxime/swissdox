# parl3_bureau_array.py
"""
Pipeline parlementaire — étape 3 : classification BUREAUCRACY BASHING par LOGIT PROBE
(Apertus-8B).

Même code que parl1 (scripts/parl1_media_array.py, fonction main) avec une autre
« spec » : autre prompt (src/bureau_prompts.py), autres colonnes. Mêmes arguments
en ligne de commande, même texte lu (SubmittedText ; Motions / Postulats : demande
+ Begründung), même découpage en array, checkpoints et reprise.

Colonnes ajoutées :
  p_bureau          P(YES) / (P(YES) + P(NO))
  BUREAU_REF        YES si p_bureau >= --threshold
  bureau_logp_yes, bureau_logp_no, bureau_p_mass
  bureau_kw_flag    1/0 : flag mots-clés large (comparaison / validation)
  text_used, probe_text_chars
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))
sys.path.append(str(ROOT / "src"))

import pandas as pd

import bureau_prompts
from parl1_media_array import main

# Flag volontairement large (capte aussi les mentions neutres et les formules
# « unbürokratisch ») : sert seulement à comparer avec le LLM et à stratifier le gold.
_BUREAU_KW = re.compile(
    r"bürokrat|buerokrat|Papierkram|Papierkrieg|Formularflut|Formularkrieg|Amtsschimmel|"
    r"administrativ\w*\s+(?:Aufwand|Aufwände|Belastung|Last|Hürde|Auflage|Leerlauf)|Verwaltungsaufwand|"
    r"Regulierungs(?:dichte|flut|wut)|Überregulierung|Vorschriftenflut|Paragra(?:ph|f)en|"
    r"aufgebläht|Staatsapparat|Verwaltungsapparat|Beamtenapparat|Staatsquote|Staatsausbau|"
    r"bureaucrat|paperasse|lourdeur|tracasserie|charge administrative|surréglementation|"
    r"pléthorique|burocra",
    flags=re.I,
)


def bureau_keyword_flag(text) -> int:
    if pd.isna(text):
        return 0
    return int(bool(_BUREAU_KW.search(str(text))))


BUREAU_SPEC = dict(
    tag="parl3",
    prompts=bureau_prompts,
    score="p_bureau",
    label="BUREAU_REF",
    lp_yes="bureau_logp_yes",
    lp_no="bureau_logp_no",
    mass="bureau_p_mass",
    kw_col="bureau_kw_flag",
    kw_fn=bureau_keyword_flag,
)

if __name__ == "__main__":
    raise SystemExit(main(BUREAU_SPEC))
