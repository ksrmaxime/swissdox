# parl1_media_array.py
"""
Pipeline parlementaire — étape 1 : classification MEDIA REFERENCE (Apertus-8B).

Pour chaque Vorstoss (une ligne = un ID), le LLM lit SubmittedText et répond
si le texte fait référence à une couverture médiatique (YES / NO), avec le
passage qui le justifie (evidence).

Input  : data/ALL_INTERV_PARL_DE_+_RESP_ALL_DEPT.csv (ou .parquet)
Output : <output_base>_task<N>.{parquet,csv} — toutes les colonnes d'origine +
           MEDIA_REF       YES / NO (NA si texte vide ou réponse illisible)
           media_evidence  passage cité par le LLM
           raw_response    réponse brute du LLM
           media_kw_flag   1/0 : simple flag par mots-clés (comparaison / validation)

Même mécanique que step3a_stance_array.py : découpage en tâches d'array,
checkpoint toutes les N minutes, reprise automatique, écriture atomique.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "src"))

import argparse
import json
import math
import os
import re

import pandas as pd

from src.client_src import TransformersClient, LLMConfig
from src.runner_src import run_llm_dataframe, RunConfig, save_atomic

import media_prompts

VALID_LABELS = {"YES", "NO"}
OUTPUT_COLS = ["MEDIA_REF", "media_evidence", "raw_response"]


# ── Parsing de la réponse JSON du LLM ─────────────────────────────────────────
def parse_media_json(raw: str) -> dict:
    out = {"MEDIA_REF": pd.NA, "media_evidence": pd.NA}
    if raw is None:
        return out
    s = str(raw).strip()
    # le modèle entoure parfois le JSON de ```json ... ```
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.I).strip()

    label, evidence = None, None
    try:
        m = re.search(r"\{.*\}", s, flags=re.S)
        obj = json.loads(m.group(0) if m else s)
        label = str(obj.get("media_reference", "")).strip().upper()
        evidence = str(obj.get("evidence", "")).strip()
    except Exception:
        lm = re.search(r'"?media_reference"?\s*:\s*"?(YES|NO)\b', s, flags=re.I)
        em = re.search(r'"?evidence"?\s*:\s*"([^"\n\r]*)"', s, flags=re.I)
        label = lm.group(1).upper() if lm else None
        evidence = em.group(1).strip() if em else None

    if label in VALID_LABELS:
        out["MEDIA_REF"] = label
    if evidence:
        out["media_evidence"] = evidence
    return out


# ── Flag simple par mots-clés (pour comparer avec le LLM, pas pour classer) ──
# Volontairement large : capte toute mention de médias, y compris les "NO"
# attendus (Medienmitteilung, RTVG ...). Sert à la validation du LLM.
_MEDIA_KW = re.compile(
    r"\bMedien|\bPresse|Zeitung|Zeitschrift|Journalist|Fernseh|Rundfunk|"
    r"\bNZZ\b|Tages-?Anzeiger|\bBlick\b|SonntagsBlick|Weltwoche|\bWOZ\b|Beobachter|K-Tipp|"
    r"20 Minuten|\bwatson\b|Republik|Tagblatt|Basler Zeitung|Berner Zeitung|\bDer Bund\b|"
    r"Rundschau|Kassensturz|10vor10|Tagesschau|Echo der Zeit|Arena\b|\bSRF\b|\bRTS\b|\bRSI\b|"
    r"\bpresse\b|\bmédias?\b|\bjournal\b|journaliste|Le Temps|24 heures|Tribune de Genève|"
    r"Le Matin|L'Illustré|Le Nouvelliste|La Liberté|Temps présent|Mise au point|"
    r"\bstampa\b|\bmedia\b|giornal",
    flags=re.I,
)


def media_keyword_flag(text) -> int:
    if pd.isna(text):
        return 0
    return int(bool(_MEDIA_KW.search(str(text))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output_base", required=True)

    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "auto"])
    ap.add_argument("--backend", default="transformers", choices=["vllm", "transformers", "dummy"],
                    help="dummy = tests sans GPU (réponses factices)")
    ap.add_argument("--trust_remote_code", action="store_true")

    ap.add_argument("--text_col", default="SubmittedText")
    ap.add_argument("--id_col", default="ID", help="Identifiant unique d'un Vorstoss")

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_new_tokens", type=int, default=150)
    ap.add_argument("--max_rows", type=int, default=None,
                    help="Test : N Vorstösse tirés au hasard (seed 42). Si omis, tout le fichier.")
    ap.add_argument("--task_id", type=int, default=None,
                    help="Index de la tâche array (0-indexed). Si omis, SLURM_ARRAY_TASK_ID.")
    ap.add_argument("--num_tasks", type=int, default=None,
                    help="Nombre total de tâches array (identique pour une reprise).")
    ap.add_argument("--checkpoint_minutes", type=float, default=10.0)
    args = ap.parse_args()

    # ── Tâche array et fichiers de cette tâche ────────────────────────────────
    task_id = args.task_id
    if task_id is None and os.environ.get("SLURM_ARRAY_TASK_ID"):
        task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
    num_tasks = args.num_tasks
    if task_id is not None and num_tasks is not None and not (0 <= task_id < num_tasks):
        raise ValueError(f"task_id={task_id} hors de 0..{num_tasks - 1} (NUM_TASKS={num_tasks})")

    base = f"{args.output_base}_task{task_id}" if task_id is not None else args.output_base
    parquet_path = base + ".parquet"
    csv_path = base + ".csv"
    checkpoint_path = base + "_checkpoint.parquet"

    if Path(parquet_path).exists():
        print(f"[parl1] Tâche déjà terminée ({parquet_path} existe) : rien à faire.", flush=True)
        return 0

    # ── Lecture ───────────────────────────────────────────────────────────────
    if args.input.endswith(".parquet"):
        df = pd.read_parquet(args.input)
    else:
        df = pd.read_csv(args.input, low_memory=False)
    for c in (args.text_col, args.id_col):
        if c not in df.columns:
            raise KeyError(f"Colonne manquante dans {args.input} : {c}")
    if df[args.id_col].duplicated().any():
        raise ValueError(f"{int(df[args.id_col].duplicated().sum())} {args.id_col} en double dans l'input")

    # Ordre stable (indépendant de l'ordre du CSV) : indispensable pour la reprise
    df = df.sort_values(args.id_col, kind="stable").reset_index(drop=True)
    if args.max_rows is not None:
        # Test : échantillon aléatoire REPRODUCTIBLE (seed fixe → reprise possible).
        # Pas les N premiers IDs : ce sont des Vorstösse de 1990-91, souvent sans texte.
        df = (df.sample(n=min(args.max_rows, len(df)), random_state=42)
                .sort_values(args.id_col, kind="stable").reset_index(drop=True))

    if task_id is not None and num_tasks is not None:
        chunk = math.ceil(len(df) / num_tasks)
        start, end = task_id * chunk, min((task_id + 1) * chunk, len(df))
        print(f"[parl1] Array task {task_id}/{num_tasks} — lignes {start}:{end} ({end - start} Vorstösse)", flush=True)
        df = df.iloc[start:end].copy()
    df = df.reset_index(drop=True)

    # ── Reprise depuis le checkpoint de CETTE tâche ───────────────────────────
    if Path(checkpoint_path).exists():
        ckpt = pd.read_parquet(checkpoint_path)
        same = (len(ckpt) == len(df) and args.id_col in ckpt.columns
                and ckpt[args.id_col].astype(str).tolist() == df[args.id_col].astype(str).tolist())
        if not same:
            raise RuntimeError(
                f"Le checkpoint {checkpoint_path} ne correspond pas aux lignes de cette tâche "
                f"({len(ckpt)} lignes vs {len(df)}). Mêmes INPUT / NUM_TASKS / MAX_ROWS que le run "
                f"d'origine ? Sinon, supprimer ce checkpoint."
            )
        n_done = int(ckpt["MEDIA_REF"].notna().sum()) if "MEDIA_REF" in ckpt.columns else 0
        print(f"[parl1] Checkpoint trouvé : reprise ({n_done:,} Vorstösse déjà classés sur {len(ckpt):,})", flush=True)
        df = ckpt

    for col in OUTPUT_COLS:
        df[col] = df[col].astype("string") if col in df.columns else pd.Series(pd.NA, index=df.index, dtype="string")
    df["media_kw_flag"] = df[args.text_col].map(media_keyword_flag).astype("int8")

    text = df[args.text_col]
    send_mask = text.notna() & (text.astype(str).str.strip() != "")
    print(f"[parl1] {int(send_mask.sum()):,} Vorstösse avec texte / {len(df):,} "
          f"({int((~send_mask).sum())} sans SubmittedText → MEDIA_REF = NA)", flush=True)

    client = TransformersClient(LLMConfig(
        model_path=args.model_path,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        backend=args.backend,
    ))

    run_cfg = RunConfig(
        id_col=args.id_col,
        text_col=args.text_col,
        batch_size=args.batch_size,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )

    def _parse(raw: str) -> dict:
        res = parse_media_json(raw)
        res["raw_response"] = raw
        return res

    out = run_llm_dataframe(
        df=df,
        cfg=run_cfg,
        client=client,
        system_prompt=media_prompts.SYSTEM_PROMPT,
        select_mask_fn=lambda d: send_mask,
        build_prompt_fn=media_prompts.build_user_prompt,
        parse_fn=_parse,
        output_cols=OUTPUT_COLS,
        skip_if_already_filled="raw_response",   # une réponse illisible n'est pas renvoyée en boucle
        checkpoint_path=checkpoint_path,
        checkpoint_every_s=args.checkpoint_minutes * 60,
    )

    # Écriture atomique : le .parquet final marque la tâche comme terminée
    out.to_csv(csv_path + ".partial", index=False)
    os.replace(csv_path + ".partial", csv_path)
    save_atomic(out, parquet_path)
    if Path(checkpoint_path).exists():
        Path(checkpoint_path).unlink()

    n_yes = int((out["MEDIA_REF"] == "YES").sum())
    n_na = int((out["MEDIA_REF"].isna() & send_mask).sum())
    print(f"[parl1] Saved: {parquet_path} | YES={n_yes:,} / {int(send_mask.sum()):,} "
          f"| réponses illisibles={n_na}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
