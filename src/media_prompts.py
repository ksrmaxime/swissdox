# media_prompts.py
"""
Prompt de la classification MEDIA REFERENCE (pipeline parlementaire, parl1).

Méthode : LOGIT PROBE. Le modèle ne génère rien : on lit, au 1er token de sa
réponse, la probabilité de "YES" contre "NO" (voir client_src.choice_logprobs).
Le prompt doit donc se terminer par la question fermée, et la réponse attendue
est un seul mot.

Question : le texte déposé d'un Vorstoss (SubmittedText) fait-il référence à une
COUVERTURE MÉDIATIQUE ?
  YES : "Laut einem Bericht der NZZ ...", "In den Medien war zu lesen, dass ..."
  NO  : simple Medienmitteilung du Bundesrat ; Vorstoss SUR le Radio- und
        Fernsehgesetz (les médias comme objet politique, pas comme source).

Historique : v1 (génération JSON + evidence, test job 21852417) → précision 21 %
sur 91 annotations : le modèle mettait YES dès qu'une source quelconque était
citée et inventait des citations. Les faux positifs observés sont listés en NO.
"""
from __future__ import annotations

import pandas as pd

# Graphies acceptées pour le 1er token de la réponse, par classe
CHOICES = {
    "YES": ["YES", "Yes", "yes"],
    "NO": ["NO", "No", "no"],
}

SYSTEM_PROMPT = (
    "You are a precise classifier of Swiss parliamentary texts (German, French or Italian). "
    "You answer with a single word: YES or NO."
)

USER_TEMPLATE = """Below is the text of a Swiss parliamentary intervention (Vorstoss: motion, postulat, interpellation, question). For motions and postulates, the text contains the request followed by its justification (Begründung / Développement): a reference to media coverage in the justification counts.

TASK: Does the author refer to MEDIA COVERAGE, i.e. to something reported by journalistic media — a newspaper, magazine, news website, news agency, or a TV/radio news programme — or by "the media / the press" in general?

Answer YES when the text says that something was reported, written, revealed, broadcast or said IN or TO the media. Typical forms: "Laut einem Bericht der NZZ ...", "Wie der Tages-Anzeiger berichtete ...", "In den Medien war zu lesen, dass ...", "Medienberichten zufolge ...", "Gemäss Presseberichten ...", "Recherchen von SRF zeigen ...", "sagte zu den Medien", "in einem Interview mit der SonntagsZeitung", "selon la presse", "un article paru dans Le Temps", "selon la RTS". A short mention anywhere in the text is enough.

Answer NO in all other cases, in particular:
- the text cites another kind of source: a study, a statistic, a report of the Bundesrat or of an office, an audit report (EFK, GPK), a Botschaft, an earlier answer of the Bundesrat, a court ruling, a report of the UN/OECD/EU or of an NGO, a company's annual report, leaked documents or e-mails;
- the text reports what a minister, an official, an office, a company or an expert said, without saying it was in the media;
- an official communication: a Medienmitteilung / Pressemitteilung / communiqué de presse, a Medienkonferenz, a Mediensprecher / Pressesprecher / porte-parole;
- vague publicity without naming media: "es ist bekannt geworden", "bekanntlich", "in der Öffentlichkeit", "on apprend que";
- social media posts, advertising, websites;
- the media are only the POLICY TOPIC: Radio- und Fernsehgesetz (RTVG), SRG SSR, Serafe/Billag fees, Medienförderung / Presseförderung, media concentration, press freedom.

TEXT OF THE INTERVENTION:
<<<
{text}
>>>

Does this intervention refer to media coverage? Answer YES or NO."""


def build_user_prompt(row: pd.Series, text_col: str) -> str:
    text = "" if pd.isna(row.get(text_col)) else str(row.get(text_col)).strip()
    return USER_TEMPLATE.format(text=text)
