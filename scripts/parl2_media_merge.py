# parl2_media_merge.py
"""
Pipeline parlementaire — étape 2 : fusion des tâches de parl1_media_array.py
(logit probe), résumés, échantillon de validation et évaluation vs annotations.

--threshold permet de changer le seuil de décision (MEDIA_REF = YES si
p_media >= seuil) APRÈS coup, sans relancer le GPU :
  python scripts/parl2_media_merge.py --inbase ... --outdir ... --threshold 0.8

Générique : parl4_bureau_merge.py appelle main() avec les colonnes de la question
bureaucracy bashing (p_bureau, BUREAU_REF, bureau_kw_flag, ...).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))


def share_table(df: pd.DataFrame, by: str, label: str, score: str, kw: str) -> pd.DataFrame:
    g = df.groupby(by, dropna=False)
    t = pd.DataFrame({
        "n_vorstoesse": g.size(),
        "n_classified": g[label].apply(lambda s: s.notna().sum()),
        "n_yes": g[label].apply(lambda s: (s == "YES").sum()),
        f"mean_{score}": g[score].mean().round(4),
        "n_kw_flag": g[kw].sum(),
    })
    t["share_yes"] = (t["n_yes"] / t["n_classified"]).round(4)
    t["share_kw_flag"] = (t["n_kw_flag"] / t["n_vorstoesse"]).round(4)
    return t.reset_index()


MEDIA_DEFAULTS = dict(score_col="p_media", label_col="MEDIA_REF", kw_col="media_kw_flag", mass_col="p_mass",
                      manual_col="MANUAL_MEDIA_REF", out_prefix="parl_media", array_sbatch="sbatch_parl1_media_array.sh")


def main(defaults: dict = MEDIA_DEFAULTS) -> int:
    ap = argparse.ArgumentParser()
    for k, v in defaults.items():
        ap.add_argument(f"--{k}", default=v)
    ap.add_argument("--inbase", required=True, help=".../parl1_media_array_job<ID>/parl_media")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--num_tasks", type=int, default=4)
    ap.add_argument("--id_col", default="ID")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Recalcule le label avec ce seuil sur le score (défaut : seuil du run)")
    ap.add_argument("--threshold_mp", type=float, default=None,
                    help="Seuil propre aux Motions / Postulats (--mp_types) ; exige --threshold pour les autres types")
    ap.add_argument("--mp_types", default="Motion,Postulat")
    ap.add_argument("--gold", default=None,
                    help="CSV annoté à la main (colonnes ID, --manual_col) : évaluation automatique")
    args = ap.parse_args()

    expected = [f"{args.inbase}_task{i}.parquet" for i in range(args.num_tasks)]
    missing = [i for i, f in enumerate(expected) if not os.path.exists(f)]
    if missing:
        print(f"[ERROR] Tâches non terminées (pas de fichier final) : {missing}", file=sys.stderr)
        print(f"        Les relancer : RESUME_ARRAY_ID=<ID array> sbatch --array={','.join(map(str, missing))} "
              f"{args.array_sbatch}", file=sys.stderr)
        return 1

    dfs = []
    for f in expected:
        d = pd.read_parquet(f)
        print(f"  {f}  →  {len(d):,} lignes")
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True).sort_values(args.id_col).reset_index(drop=True)

    dup = int(df[args.id_col].duplicated().sum())
    if dup:
        print(f"[ERROR] {dup} {args.id_col} en double : fichiers de deux runs différents mélangés ?", file=sys.stderr)
        return 1

    SC, LAB, KW, MASS = args.score_col, args.label_col, args.kw_col, args.mass_col
    if args.threshold_mp is not None and args.threshold is None:
        print("[ERROR] --threshold_mp exige aussi --threshold (seuil des autres types)", file=sys.stderr)
        return 1
    if args.threshold is not None:
        mp_types = [t.strip() for t in args.mp_types.split(",") if t.strip()]
        is_mp = df["BusinessTypeName"].isin(mp_types)
        thr = np.where(is_mp, args.threshold_mp if args.threshold_mp is not None else args.threshold, args.threshold)
        df[SC.replace("p_", "", 1) + "_threshold"] = thr
        ok = df[SC].notna()
        lab = pd.Series(pd.NA, index=df.index, dtype="string")
        lab[ok] = np.where(df.loc[ok, SC] >= thr[ok.to_numpy()], "YES", "NO")
        df[LAB] = lab
        print(f"[merge] {LAB} recalculé : seuil {args.threshold}"
              + (f" ; {mp_types} : {args.threshold_mp}" if args.threshold_mp is not None else ""))

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"{args.out_prefix}_merged.parquet", index=False)
    df.to_csv(out / f"{args.out_prefix}_merged.csv", index=False, encoding="utf-8-sig")

    # ── Résumés ───────────────────────────────────────────────────────────────
    df["year"] = pd.to_datetime(df["SubmissionDate"], errors="coerce").dt.year
    by_year = share_table(df, "year", LAB, SC, KW)
    by_type = share_table(df, "BusinessTypeName", LAB, SC, KW)
    by_year.to_csv(out / "summary_by_year.csv", index=False)
    by_type.to_csv(out / "summary_by_type.csv", index=False)

    n_cls = int(df[SC].notna().sum())
    n_yes = int((df[LAB] == "YES").sum())
    print(f"\n[merge] Total : {len(df):,} Vorstösse | classés : {n_cls:,}")
    print(f"[merge] {LAB} = YES : {n_yes:,} ({n_yes / max(n_cls, 1):.2%} des classés)")
    print(f"[merge] Flag mots-clés   : {int(df[KW].sum()):,} ({df[KW].mean():.2%})")
    print(f"[merge] {MASS} médiane {df[MASS].median():.3f} (proche de 1 = réponses bien concentrées sur YES/NO)")
    bins = [0, .05, .2, .5, .8, .95, 1.0001]
    print(f"\n[merge] Distribution de {SC} :")
    print(pd.cut(df[SC], bins, right=False).value_counts().sort_index().to_string())
    print("\n[merge] LLM × flag mots-clés :")
    print(pd.crosstab(df[LAB].fillna("NA"), df[KW], margins=True).to_string())
    print("\n[merge] Par type de Vorstoss :")
    print(by_type.to_string(index=False))

    # ── Échantillon de validation manuelle ────────────────────────────────────
    # Stratifié sur le score : YES nets, cas limites (là où le seuil se joue),
    # NO qui parlent de médias (pièges), NO ordinaires.
    # Begründung affichée seulement quand le modèle l'a lue (Motions / Postulats)
    if "ReasonText" in df.columns and "text_used" in df.columns:
        df["ReasonText_Begruendung"] = df["ReasonText"].where(df["text_used"] == "submitted+reason", "")
    cols = [c for c in [args.id_col, "SubmissionDate", "BusinessTypeName", "Title", "SubmittedText",
                        "ReasonText_Begruendung", LAB, SC, KW] if c in df.columns]
    p = df[SC]
    strata = [
        (p >= 0.8, 60),
        ((p >= 0.2) & (p < 0.8), 60),
        ((p < 0.2) & (df[KW] == 1), 50),
        ((p < 0.2) & (df[KW] == 0), 30),
    ]
    sample = pd.concat([df[m].sample(min(n, int(m.sum())), random_state=42) for m, n in strata])[cols]
    sample = sample.sample(frac=1, random_state=1)   # mélangé : l'annotateur ne voit pas la strate
    sample[args.manual_col] = ""
    sample.to_csv(out / "validation_sample.csv", index=False, encoding="utf-8-sig")

    gold_files = [g.strip() for g in str(args.gold or "").split(",") if g.strip()]
    missing_gold = [g for g in gold_files if not os.path.exists(g)]
    if missing_gold:
        print(f"[merge][WARN] fichier(s) gold introuvable(s), ignoré(s) : {missing_gold}")
    if any(os.path.exists(g) for g in gold_files):
        from parl_eval_gold import evaluate
        evaluate(df, args.gold, out / "eval_vs_gold", id_col=args.id_col,
                 manual_col=args.manual_col, score_col=SC, label_col=LAB, kw_col=KW)

    print(f"\n[merge] Saved → {out}/{args.out_prefix}_merged.{{parquet,csv}}, summary_by_*.csv, validation_sample.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
