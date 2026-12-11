# bureau_prompts.py
"""
Prompt de la classification BUREAUCRACY BASHING / BLAMING (pipeline parlementaire, parl3).

Méthode : LOGIT PROBE, comme parl1 (voir media_prompts.py et client_src.choice_logprobs).
Le prompt se termine par la question fermée ; on lit P(YES) vs P(NO) au 1er token.

Question : l'auteur d'un Vorstoss utilise-t-il une CRITIQUE GÉNÉRALE DE LA BUREAUCRATIE
pour justifier son argumentation ? (« si le problème X existe, c'est parce que le
département est trop bureaucratique / la bureaucratie trop lourde / il y a trop de
paperasse / l'État est trop gros / il y a trop de réglementations »).

Texte lu : SubmittedText ; pour Motions et Postulats, demande + Begründung
(mêmes règles que parl1).

Choix de définition à valider sur le gold (v1) :
  - YES : critique de la bureaucratie, de la paperasse / charge administrative, de la
    taille de l'État ou de la surréglementation, utilisée comme argument ou comme cause
    d'un problème — y compris une demande de "Bürokratieabbau" / d'allègement administratif
    justifiée par une charge jugée excessive.
  - NO : simple mention neutre de l'administration ; critique d'une décision ou d'une
    erreur précise d'un office SANS cadrage anti-bureaucratique ; formules toutes faites
    ("rasch und unbürokratisch helfen", "ohne zusätzlichen administrativen Aufwand") qui
    ne critiquent pas la bureaucratie existante ; défense de l'administration.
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

TASK: Does the author use BUREAUCRACY BASHING (bureaucracy blaming) in the argumentation? That is: does the author criticise bureaucracy in general — red tape, paperwork, administrative burden, a bloated state or administration, over-regulation — and use this criticism to justify the demand or to explain a problem?

Answer YES when the text blames or criticises, for example:
- bureaucracy or bureaucratic procedures as such: "zu viel Bürokratie", "bürokratischer Leerlauf", "Bürokratiemonster", "Amtsschimmel", "die Verwaltung ist zu bürokratisch", "lourdeur bureaucratique", "tracasseries administratives";
- paperwork and administrative burden judged excessive: "Papierkram", "Formularflut", "unverhältnismässiger administrativer Aufwand", "die KMU ersticken in administrativen Auflagen", "paperasse", "charge administrative excessive";
- the size or growth of the state or administration: "aufgeblähte Verwaltung", "ständig wachsender Staatsapparat", "immer mehr Beamte", "État pléthorique";
- over-regulation: "Regulierungsflut", "Überregulierung", "immer mehr Vorschriften", "Paragrafendschungel", "surréglementation";
- a problem explained by these factors: "X ist gescheitert, weil die Verfahren viel zu bürokratisch sind", "les retards s'expliquent par la lourdeur administrative";
- a demand to cut bureaucracy, paperwork or regulation, justified by the claim that the current burden is excessive ("Bürokratieabbau", "administrative Entlastung", "simplification administrative").
A single clear passage anywhere in the text is enough.

Answer NO in all other cases, in particular:
- a neutral mention of the administration, an office, a procedure or a regulation, or a neutral question about its costs, staff or functioning;
- criticism of a specific decision, error or behaviour of an office or of the Federal Council WITHOUT blaming bureaucracy, paperwork, state size or over-regulation as such;
- stock phrases that do not criticise existing bureaucracy: "rasch und unbürokratisch helfen", "unbürokratische Lösung", "ohne zusätzlichen administrativen Aufwand", "de manière simple et non bureaucratique";
- a defence of the administration or a demand for more staff, more regulation or more state action;
- bureaucracy only mentioned as a topic without negative judgement.

TEXT OF THE INTERVENTION:
<<<
{text}
>>>

Does the author use bureaucracy bashing (blaming bureaucracy, paperwork, a bloated state or over-regulation) in this intervention? Answer YES or NO."""


def build_user_prompt(row: pd.Series, text_col: str) -> str:
    text = "" if pd.isna(row.get(text_col)) else str(row.get(text_col)).strip()
    return USER_TEMPLATE.format(text=text)
