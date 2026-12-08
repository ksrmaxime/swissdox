# media_prompts.py
"""
Prompt de la classification MEDIA REFERENCE (pipeline parlementaire, parl1).

Question : le texte déposé d'un Vorstoss (colonne SubmittedText) fait-il
référence à une COUVERTURE MÉDIATIQUE (article, reportage, émission, enquête
journalistique) ?

  YES : "Laut einem Bericht der NZZ ...", "In den Medien war zu lesen, dass ...",
        "Wie die SonntagsZeitung berichtete ...", "Selon la presse ..."
  NO  : simple Medienmitteilung / communiqué du Bundesrat ou d'un office,
        Vorstoss portant sur le Radio- und Fernsehgesetz, la SRG, la
        Medienförderung, etc. (les médias comme OBJET politique, pas comme SOURCE)
"""
from __future__ import annotations

import pandas as pd

SYSTEM_PROMPT = (
    "You are a STRICT text classification system for Swiss parliamentary texts (German, French or Italian).\n"
    "Your task is to detect whether a parliamentary intervention REFERS TO MEDIA COVERAGE, i.e. cites or "
    "alludes to something reported by journalistic media as a source or trigger of the intervention.\n"
    "Return ONLY valid JSON and nothing else.\n"
)

USER_TEMPLATE = """You are given the submitted text of a Swiss parliamentary intervention (Vorstoss / intervention parlementaire: motion, postulat, interpellation, question).

Decide whether the text REFERS TO MEDIA COVERAGE: does the author cite, quote or allude to something that was REPORTED BY JOURNALISTIC MEDIA (newspapers, magazines, online news sites, TV or radio programmes, news agencies, journalists' investigations)?

━━━ THE CENTRAL TEST ━━━
Ask: "Does the author point to a news report / press coverage as a source of information or as the trigger of the intervention?"
— YES if the text explicitly says that something was reported, written, revealed, broadcast or discussed IN THE MEDIA / BY A MEDIA OUTLET.
— NO if the media only appear as a policy SUBJECT, or if the "Bericht" / "communiqué" comes from a non-journalistic source.

━━━ YES — media coverage is referred to ━━━
  • A named outlet reporting something: "Laut einem Bericht der NZZ ...", "Wie der Tages-Anzeiger berichtete ...", "Gemäss Blick ...", "Selon Le Temps ...", "La Tribune de Genève révèle que ..."
  • Unnamed media: "In den Medien war zu lesen, dass ...", "Medienberichten zufolge ...", "Wie aus der Presse zu entnehmen ist ...", "Gemäss Presseberichten ...", "Die Medien berichteten ...", "selon la presse", "les médias ont relaté ...", "d'après des articles de presse ..."
  • A TV or radio programme / broadcast report: "Die Sendung Kassensturz zeigte ...", "Wie die Rundschau aufdeckte ...", "Ein Beitrag von 10vor10 ...", "SRF berichtete ...", "Temps présent a montré ...", "selon la RTS ..."
  • A journalistic investigation or revelation: "Recherchen des Beobachters zeigen ...", "Une enquête de la presse a révélé ..."
  • An interview or statement GIVEN IN a media outlet and cited as such: "In einem Interview mit der SonntagsZeitung sagte Bundesrat X ...", "Dans une interview au Matin Dimanche, ..."
  • A press article named as the trigger: "Ein Artikel in der Weltwoche vom 3. Mai ...", "Un article paru dans 24 heures ..."
  • Reference to media reports also counts when it is brief, in a subordinate clause, or only one element among others in the text.

━━━ NO — not a reference to media coverage ━━━
  • Official communication by authorities, NOT journalistic coverage: a Medienmitteilung / Pressemitteilung / communiqué de presse of the Bundesrat, a department, an office, a canton, a company or an association; a Medienkonferenz / conférence de presse held by authorities; a press release published on admin.ch.
  • Media as POLICY SUBJECT: the Radio- und Fernsehgesetz (RTVG / LRTV), SRG SSR funding or mandate, Serafe / Billag fees, Medienförderung / Presseförderung / aide aux médias, media concentration, press freedom, Postzustellung von Zeitungen, Medienvielfalt, regulation of online platforms — unless the text ALSO cites a news report as a source.
  • Non-journalistic "Berichte" / "rapports": a report of the Bundesrat, an administrative or audit report (EFK / CDF, GPK / CdG), a scientific study, a report by an NGO, an OECD or UN report, a court ruling, a statistical publication.
  • Vague public debate without any reference to media: "in der Öffentlichkeit wird diskutiert", "es wurde bekannt, dass", "on apprend que", "de nombreuses voix s'élèvent" — NO unless media / press / an outlet / a programme is actually named or mentioned.
  • Posts on social media by individuals or politicians (Twitter / X, Facebook, Instagram, TikTok), advertising campaigns, websites of companies or administrations.
  • A media company only as an economic actor (e.g. a question about job cuts at Tamedia or Ringier, the business of Swisscom / Post) without citing its reporting.
  • Media mentioned only as an addressee or in a hypothetical way ("the Federal Council should inform the media", "the press could be informed").

━━━ DECISION STEPS ━━━
1. Does the text mention media (newspaper, press, Medien, Presse, Zeitung, journal, TV/radio programme, a named outlet, journalist, Bericht/article/reportage)?  No → NO
2. Is the "media" actually an official communication (Medienmitteilung, communiqué, Medienkonferenz) or a non-journalistic report?  Yes → NO (unless another passage cites real coverage)
3. Are the media only the SUBJECT of the policy (RTVG, SRG, Medienförderung, Presseförderung ...)?  Yes → NO (unless another passage cites real coverage)
4. Does the author refer to something reported / revealed / written / broadcast by journalistic media?  Yes → YES
5. Still uncertain → NO

Return ONLY this strict JSON:
{{
  "evidence": "<the shortest exact passage (max 25 words) from the text that refers to media coverage, or \\"\\" if none>",
  "media_reference": "YES|NO"
}}

Text of the intervention:
\"\"\"
{text}
\"\"\"
"""


def build_user_prompt(row: pd.Series, text_col: str) -> str:
    text = "" if pd.isna(row.get(text_col)) else str(row.get(text_col)).strip()
    return USER_TEMPLATE.format(text=text)
