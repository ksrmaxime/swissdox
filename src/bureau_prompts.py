# bureau_prompts.py
"""
Prompt de la classification BUREAUCRACY BASHING / BLAMING (pipeline parlementaire, parl3).

Méthode : LOGIT PROBE, comme parl1 (voir media_prompts.py et client_src.choice_logprobs).
Le prompt se termine par la question fermée ; on lit P(YES) vs P(NO) au 1er token.

Texte lu : SubmittedText ; pour Motions et Postulats, demande + Begründung (mêmes règles que parl1).

v2 (14.12.2026) — définition fixée après annotation du gold v1 (500 lignes) :
  A. Plainte, même ponctuelle et sur une procédure précise, contre une charge
     administrative / bureaucratique (paperasse, formulaires, procédures lourdes,
     "administrativer Aufwand", "administrative Hürden")              → YES
  B. Critique de l'administration / de la bureaucratie jugée inefficace, lente,
     dépensière, absurde, déconnectée                                   → YES
  C. Un organisme précis jugé trop gros / à réduire SANS mot générique
     (bureaucratie, administration, appareil d'État, fonctionnaires…)    → NO
     (avec un tel mot générique → YES : "aufgeblähte Verwaltung")
  D. Formule toute faite : YES seulement si elle rejette la faute sur la bureaucratie
     (lenteur, obstacle) ; simple souhait "rasch und unbürokratisch helfen" → NO
v1 (prompt "critique générale", run parl3 job 22085551) : F1 pondéré ≈ 0.35 sur le
gold v1, car il excluait A et une partie de B.

v3 (14.12.2026) — ajusté sur les erreurs du run v1 face au gold final
gold/parl_bureau_gold_MANUAL_v2_500.csv (201 YES / 299 NO, part attendue ≈ 2.6 %) :
  + YES : plainte noyée dans une liste de demandes ("2. Weniger administrativer Aufwand"),
          demande formulée en creux ("ohne bürokratische Hürden möglich"), défaillances
          RÉPÉTÉES / systémiques de l'administration.
  + NO  : paternalisme ou choix politiques de l'État ("der Staat verbietet…"), fermetures de
          services publics, suppressions de postes, dette publique, incident ISOLÉ d'un office
          (un appel d'offres, une mauvaise réponse ponctuelle, le comportement d'une personne).
"""
from __future__ import annotations

import pandas as pd

CHOICES = {
    "YES": ["YES", "Yes", "yes"],
    "NO": ["NO", "No", "no"],
}

SYSTEM_PROMPT = (
    "You are a precise classifier of Swiss parliamentary texts (German, French or Italian). "
    "You answer with a single word: YES or NO."
)

USER_TEMPLATE = """Below is the text of a Swiss parliamentary intervention (Vorstoss: motion, postulat, interpellation, question). For motions and postulates, the text contains the request followed by its justification (Begründung / Développement).

TASK: Does the author use BUREAUCRACY BLAMING anywhere in the text? That is: does the author complain about bureaucracy, administrative burden or the public administration, or blame them for a problem?

Answer YES if at least one passage does any of the following (one short sentence is enough, even in a technical text about a specific topic):
1. Complains about administrative or bureaucratic burden, paperwork, forms, controls or procedures that are too heavy, costly, slow or unnecessary — also about ONE specific procedure or rule. Examples: "Dies ist mit erheblichem administrativem Aufwand verbunden", "die administrativen Hürden sind für die KMU zu gross", "unnötige und kostspielige Bürokratie", "das bedeutet vor allem Bürokratie", "Papierkram", "Formularflut", "Bürokratiemonster", "lourdeur administrative", "paperasse".
2. Asks to reduce, avoid or simplify bureaucracy, administrative burden or regulation, presenting the current or planned burden as a problem — also when this is only one item in a list of demands, or when the demand implies that hurdles exist today. Examples: "Bürokratieabbau", "2. Weniger administrativer Aufwand", "die Unternehmen von administrativen Lasten befreien", "soll vereinfacht und ohne bürokratische Hürden möglich werden", "Diese Hürden verhindern, dass…", "simplification administrative".
3. Criticises the public administration or bureaucracy as inefficient, slow, wasteful, absurd, out of touch or bloated, or points to repeated / systemic failures of the administration. Examples: "schon wieder wird die Bundesverwaltung wegen grosser Mängel gerügt", "absurde verwaltungstechnische Massnahmen", "die Verwaltung verpulvert Ende Jahr ihr Budget", "aufgeblähte Verwaltung", "der Staatsapparat wächst ständig", "überbordende Bürokratie", "Regulierungsflut", "Überregulierung", "Amtsschimmel".
4. Uses a stock phrase that blames bureaucracy for slowness or obstacles. Examples: "statt in bürokratischen Abläufen stecken zu bleiben", "bürokratische Hindernisse verzögern…".

Answer NO in particular when:
- bureaucracy, the administration or a procedure is only mentioned neutrally (a question about costs, staff, functioning, competences) without complaining about it;
- the author only wishes for a simple procedure without criticising existing bureaucracy: "rasch und unbürokratisch helfen", "eine unbürokratische Lösung", "die Umsetzung soll einfach und unbürokratisch sein";
- the author wants ONE specific body, commission, office or programme to be cut or abolished, or calls it too big or too expensive, WITHOUT using a generic word such as bureaucracy (Bürokratie), administration (Verwaltung), state apparatus (Staatsapparat), civil servants (Beamte), red tape or regulation (Regulierung);
- the criticism concerns only the content of a policy, a political decision, a court ruling or the behaviour of a company or of a person, not bureaucracy or administrative burden;
- the author criticises what the state decides, forbids or pays for (e.g. "der Staat schreibt vor, welche Leuchtmittel…", public debt, subsidies, tax policy) without speaking of bureaucracy, red tape or over-regulation;
- the author criticises cuts in public services, closures (e.g. post offices), staff reductions, or defends public employees;
- the author criticises ONE isolated incident of an office (one tender, one late or poor answer, the conduct of one official) without describing the administration as generally dysfunctional;
- "Verwaltungsrat" (board of directors) is mentioned.

TEXT OF THE INTERVENTION:
<<<
{text}
>>>

Does the author complain about bureaucracy, administrative burden or the public administration, or blame them, anywhere in this intervention? Answer YES or NO."""


def build_user_prompt(row: pd.Series, text_col: str) -> str:
    text = "" if pd.isna(row.get(text_col)) else str(row.get(text_col)).strip()
    return USER_TEMPLATE.format(text=text)
