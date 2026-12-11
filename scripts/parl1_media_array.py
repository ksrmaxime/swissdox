# parl1_media_array.py
"""
Pipeline parlementaire — étape 1 : classification MEDIA REFERENCE par LOGIT PROBE
(Apertus-8B).

Pour chaque Vorstoss (une ligne = un ID), le modèle lit le texte et la
question fermée « fait-il référence à une couverture médiatique ? ».
Texte lu : SubmittedText ; pour les Motions et Postulats (--reason_types),
SubmittedText + la Begründung (--reason_col, défaut ReasonText), car le
SubmittedText de ces Vorstösse ne contient que la demande, sans justification. Aucune
réponse n'est générée : un seul forward pass donne, au 1er token de la réponse,
la probabilité de YES et de NO (src/client_src.py, choice_logprobs).

Input  : data/ALL_INTERV_PARL_DE_+_RESP_ALL_DEPT.csv (ou .parquet)
Output : <output_base>_task<N>.{parquet,csv} — toutes les colonnes d'origine +
           p_media        P(YES) / (P(YES) + P(NO))  ∈ [0, 1]
           MEDIA_REF      YES si p_media >= --threshold (défaut 0.5), sinon NO ;
                          NA si texte vide. Le seuil peut être changé après coup
                          au merge (parl2, --threshold) sans relancer le GPU.
           logp_yes, logp_no  log-probabilités brutes (sur tout le vocabulaire)
           p_mass         P(YES) + P(NO) : part de la probabilité sur les deux
                          réponses ; si faible, le modèle voulait répondre autre
                          chose (prompt / chat template à vérifier)
           media_kw_flag  1/0 : simple flag par mots-clés (comparaison / validation)
           text_used      "submitted" ou "submitted+reason" (texte réellement lu)
           probe_text_chars  longueur du texte lu (caractères)

Même mécanique que step3a_stance_array.py : découpage en tâches d'array,
checkpoint toutes les N minutes, reprise automatique, écriture atomique.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "src"))

import argparse
import math
import os
import re
import time

import numpy as np
import pandas as pd

from src.client_src import TransformersClient, LLMConfig
from src.runner_src import save_atomic

import media_prompts


# ── Flag simple par mots-clés (pour comparer avec le LLM, pas pour classer) ──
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


def build_probe_text(df: pd.DataFrame, text_col: str, reason_col: str, reason_types: list[str],
                     type_col: str = "BusinessTypeName", max_chars: int = 18000):
    """Texte envoyé au modèle. Motions / Postulats : demande + Begründung."""
    sub = df[text_col].fillna("").astype(str).str.strip()
    rea = df[reason_col].fillna("").astype(str).str.strip()
    use_reason = df[type_col].isin(reason_types) & (rea != "")
    text = sub.where(~use_reason,
                     (sub + "\n\nBegründung / Développement :\n" + rea).str.strip())
    used = pd.Series("submitted", index=df.index).where(~use_reason, "submitted+reason")
    long = text.str.len() > max_chars
    if long.any():
        print(f"[probe] {int(long.sum())} textes > {max_chars} caractères : tronqués (début conservé)", flush=True)
        text = text.where(~long, text.str.slice(0, max_chars))
    return text.where(text != "", pd.NA), used


def probs_from_logps(lp_yes: np.ndarray, lp_no: np.ndarray):
    """p_media = P(YES)/(P(YES)+P(NO)) calculé de façon stable ; p_mass = P(YES)+P(NO)."""
    p_media = 1.0 / (1.0 + np.exp(lp_no - lp_yes))
    p_mass = np.exp(lp_yes) + np.exp(lp_no)
    return p_media, p_mass


def label_from_p(p: pd.Series, threshold: float) -> pd.Series:
    lab = pd.Series(pd.NA, index=p.index, dtype="string")
    ok = p.notna()
    lab[ok] = np.where(p[ok] >= threshold, "YES", "NO")
    return lab


# ── Spécification d'une question (colonnes, prompt, mots-clés) ───────────────
# parl1 (médias) utilise MEDIA_SPEC ; parl3 (bureaucracy bashing) appelle main()
# avec sa propre spec : même code, seules les colonnes et le prompt changent.
MEDIA_SPEC = dict(
    tag="parl1",
    prompts=media_prompts,
    score="p_media",          # P(YES) / (P(YES) + P(NO))
    label="MEDIA_REF",        # YES / NO au seuil
    lp_yes="logp_yes",
    lp_no="logp_no",
    mass="p_mass",
    kw_col="media_kw_flag",
    kw_fn=media_keyword_flag,
)


def main(spec: dict = MEDIA_SPEC) -> int:
    T = spec["tag"]
    P = spec["prompts"]
    SC, LAB, LPY, LPN, MASS, KW = (spec["score"], spec["label"], spec["lp_yes"],
                                   spec["lp_no"], spec["mass"], spec["kw_col"])
    PROBE_COLS = [LPY, LPN, SC, MASS]
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output_base", required=True)

    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "auto"])
    ap.add_argument("--backend", default="transformers", choices=["transformers", "dummy"],
                    help="dummy = tests sans GPU (probabilités factices 0.5)")
    ap.add_argument("--trust_remote_code", action="store_true")

    ap.add_argument("--text_col", default="SubmittedText")
    ap.add_argument("--id_col", default="ID", help="Identifiant unique d'un Vorstoss")
    ap.add_argument("--reason_col", default="ReasonText",
                    help="Colonne de la Begründung (ajoutée au texte pour --reason_types)")
    ap.add_argument("--reason_types", default="Motion,Postulat",
                    help="Types de Vorstoss (BusinessTypeName) pour lesquels la Begründung est ajoutée")
    ap.add_argument("--type_col", default="BusinessTypeName")
    ap.add_argument("--max_text_chars", type=int, default=18000)

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.5, help="label = YES si score >= seuil")
    ap.add_argument("--max_input_tokens", type=int, default=7168)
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
    Path(parquet_path).parent.mkdir(parents=True, exist_ok=True)

    if Path(parquet_path).exists():
        print(f"[{T}] Tâche déjà terminée ({parquet_path} existe) : rien à faire.", flush=True)
        return 0

    # ── Lecture ───────────────────────────────────────────────────────────────
    df = pd.read_parquet(args.input) if args.input.endswith(".parquet") else pd.read_csv(args.input, low_memory=False)
    for c in (args.text_col, args.id_col, args.reason_col, args.type_col):
        if c not in df.columns:
            near = [x for x in df.columns if "reason" in x.lower() or "begr" in x.lower()]
            raise KeyError(f"Colonne manquante dans {args.input} : {c}. "
                           f"Colonnes proches trouvées : {near or 'aucune'} (option --reason_col)")
    if df[args.id_col].duplicated().any():
        raise ValueError(f"{int(df[args.id_col].duplicated().sum())} {args.id_col} en double dans l'input")

    # Ordre stable (indépendant de l'ordre du CSV) : indispensable pour la reprise
    df = df.sort_values(args.id_col, kind="stable").reset_index(drop=True)
    if args.max_rows is not None:
        # Test : échantillon aléatoire REPRODUCTIBLE (seed fixe → reprise possible et
        # mêmes Vorstösse d'une version du prompt à l'autre).
        df = (df.sample(n=min(args.max_rows, len(df)), random_state=42)
                .sort_values(args.id_col, kind="stable").reset_index(drop=True))

    if task_id is not None and num_tasks is not None:
        chunk = math.ceil(len(df) / num_tasks)
        start, end = task_id * chunk, min((task_id + 1) * chunk, len(df))
        print(f"[{T}] Array task {task_id}/{num_tasks} — lignes {start}:{end} ({end - start} Vorstösse)", flush=True)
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
        n_done = int(ckpt[SC].notna().sum()) if SC in ckpt.columns else 0
        print(f"[{T}] Checkpoint trouvé : reprise ({n_done:,} Vorstösse déjà classés sur {len(ckpt):,})", flush=True)
        df = ckpt

    for col in PROBE_COLS:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = df[col].astype("float64")
    reason_types = [t.strip() for t in args.reason_types.split(",") if t.strip()]
    probe_text, df["text_used"] = build_probe_text(df, args.text_col, args.reason_col, reason_types,
                                                   type_col=args.type_col, max_chars=args.max_text_chars)
    df["probe_text_chars"] = probe_text.fillna("").str.len().astype("int32")
    df[KW] = probe_text.map(spec["kw_fn"]).astype("int8")

    send_mask = probe_text.notna()
    print(f"[{T}] {int(send_mask.sum()):,} Vorstösse avec texte / {len(df):,} "
          f"({int((~send_mask).sum())} sans texte → {LAB} = NA)", flush=True)
    print(f"[{T}] Begründung ajoutée pour {reason_types} : "
          f"{int((df['text_used'] == 'submitted+reason').sum()):,} Vorstösse", flush=True)
    PROBE_COL = "__probe_text"
    df[PROBE_COL] = probe_text

    # ── Modèle et tokens de réponse ───────────────────────────────────────────
    client = TransformersClient(LLMConfig(
        model_path=args.model_path, dtype=args.dtype,
        trust_remote_code=args.trust_remote_code, backend=args.backend,
    ))
    if args.backend == "dummy":
        choice_ids = {"YES": [1], "NO": [2]}
    else:
        choice_ids = client.resolve_choice_tokens(P.SYSTEM_PROMPT, P.CHOICES)
        for lab, tids in choice_ids.items():
            print(f"[{T}] Tokens {lab} : {tids} = {[client.tok.decode([t]) for t in tids]}", flush=True)
        demo = client.render_chat(P.SYSTEM_PROMPT, "…")
        print(f"[{T}] Fin du prompt envoyé au modèle (chat template) : {demo[-160:]!r}", flush=True)

    # ── Boucle par batch, avec checkpoint ─────────────────────────────────────
    todo = df.index[send_mask & df[SC].isna()].tolist()
    total = len(todo)
    print(f"[{T}] {total:,} Vorstösse à classer, batch_size={args.batch_size}, "
          f"checkpoint toutes les {args.checkpoint_minutes:g} min", flush=True)
    t0 = last_ckpt = time.time()
    for b, s in enumerate(range(0, total, args.batch_size)):
        idx = todo[s:s + args.batch_size]
        prompts = [P.build_user_prompt(df.loc[i], PROBE_COL) for i in idx]
        res = client.choice_logprobs(P.SYSTEM_PROMPT, prompts, choice_ids,
                                     max_input_tokens=args.max_input_tokens)
        lp_yes = np.array([r["YES"] for r in res])
        lp_no = np.array([r["NO"] for r in res])
        p_yes, p_mass = probs_from_logps(lp_yes, lp_no)
        df.loc[idx, LPY] = lp_yes
        df.loc[idx, LPN] = lp_no
        df.loc[idx, SC] = p_yes
        df.loc[idx, MASS] = p_mass

        done = min(s + args.batch_size, total)
        if (b + 1) % 25 == 0 or done == total:
            el = time.time() - t0
            rate = done / el if el > 0 else 0.0
            eta = (total - done) / rate / 3600 if rate > 0 else float("nan")
            print(f"[{T}] {done:,}/{total:,} | {rate * 3600:,.0f} Vorstösse/h | reste ≈ {eta:.1f} h", flush=True)
        if time.time() - last_ckpt >= args.checkpoint_minutes * 60:
            save_atomic(df, checkpoint_path)
            last_ckpt = time.time()
            print(f"[{T}] checkpoint → {checkpoint_path}", flush=True)

    df[LAB] = label_from_p(df[SC], args.threshold)
    df = df.drop(columns=[PROBE_COL])

    # Écriture atomique : le .parquet final marque la tâche comme terminée
    df.to_csv(csv_path + ".partial", index=False)
    os.replace(csv_path + ".partial", csv_path)
    save_atomic(df, parquet_path)
    if Path(checkpoint_path).exists():
        Path(checkpoint_path).unlink()

    n_cls = int(df[SC].notna().sum())
    n_yes = int((df[LAB] == "YES").sum())
    print(f"[{T}] Saved: {parquet_path} | YES={n_yes:,} / {n_cls:,} (seuil {args.threshold})", flush=True)
    if n_cls:
        print(f"[{T}] {SC} : {df[SC].describe()[['mean', '25%', '50%', '75%']].round(3).to_dict()}", flush=True)
        print(f"[{T}] {MASS}  : médiane {df[MASS].median():.3f} | min {df[MASS].min():.3f} "
              f"(proche de 1 = le modèle répond bien YES/NO)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
