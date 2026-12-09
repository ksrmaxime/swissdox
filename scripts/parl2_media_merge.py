# parl2_media_merge.py
"""
Pipeline parlementaire — étape 2 : fusion des tâches de parl1_media_array.py
(logit probe), résumés, échantillon de validation et évaluation vs annotations.

--threshold permet de changer le seuil de décision (MEDIA_REF = YES si
p_media >= seuil) APRÈS coup, sans relancer le GPU :
  python scripts/parl2_media_merge.py --inbase ... --outdir ... --threshold 0.8
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))


def share_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = df.groupby(by, dropna=False)
    t = pd.DataFrame({
        "n_vorstoesse": g.size(),
        "n_classified": g["MEDIA_REF"].apply(lambda s: s.notna().sum()),
        "n_media_yes": g["MEDIA_REF"].apply(lambda s: (s == "YES").sum()),
        "mean_p_media": g["p_media"].mean().round(4),
        "n_kw_flag": g["media_kw_flag"].sum(),
    })
    t["share_media_yes"] = (t["n_media_yes"] / t["n_classified"]).round(4)
    t["share_kw_flag"] = (t["n_kw_flag"] / t["n_vorstoesse"]).round(4)
    return t.reset_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inbase", required=True, help=".../parl1_media_array_job<ID>/parl_media")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--num_tasks", type=int, default=4)
    ap.add_argument("--id_col", default="ID")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Recalcule MEDIA_REF avec ce seuil sur p_media (défaut : seuil du run parl1)")
    ap.add_argument("--gold", default=None,
                    help="CSV annoté à la main (colonnes ID, MANUAL_MEDIA_REF) : évaluation automatique")
    args = ap.parse_args()

    expected = [f"{args.inbase}_task{i}.parquet" for i in range(args.num_tasks)]
    missing = [i for i, f in enumerate(expected) if not os.path.exists(f)]
    if missing:
        print(f"[ERROR] Tâches non terminées (pas de fichier final) : {missing}", file=sys.stderr)
        print(f"        Les relancer : RESUME_ARRAY_ID=<ID array> sbatch --array={','.join(map(str, missing))} "
              f"sbatch_parl1_media_array.sh", file=sys.stderr)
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

    if args.threshold is not None:
        from parl1_media_array import label_from_p
        df["MEDIA_REF"] = label_from_p(df["p_media"], args.threshold)
        print(f"[merge] MEDIA_REF recalculé avec le seuil {args.threshold}")

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "parl_media_merged.parquet", index=False)
    df.to_csv(out / "parl_media_merged.csv", index=False, encoding="utf-8-sig")

    # ── Résumés ───────────────────────────────────────────────────────────────
    df["year"] = pd.to_datetime(df["SubmissionDate"], errors="coerce").dt.year
    by_year = share_table(df, "year")
    by_type = share_table(df, "BusinessTypeName")
    by_year.to_csv(out / "summary_by_year.csv", index=False)
    by_type.to_csv(out / "summary_by_type.csv", index=False)

    n_cls = int(df["p_media"].notna().sum())
    n_yes = int((df["MEDIA_REF"] == "YES").sum())
    print(f"\n[merge] Total : {len(df):,} Vorstösse | classés : {n_cls:,}")
    print(f"[merge] MEDIA_REF = YES : {n_yes:,} ({n_yes / max(n_cls, 1):.2%} des classés)")
    print(f"[merge] Flag mots-clés   : {int(df['media_kw_flag'].sum()):,} ({df['media_kw_flag'].mean():.2%})")
    print(f"[merge] p_mass médiane {df['p_mass'].median():.3f} (proche de 1 = réponses bien concentrées sur YES/NO)")
    bins = [0, .05, .2, .5, .8, .95, 1.0001]
    print("\n[merge] Distribution de p_media :")
    print(pd.cut(df["p_media"], bins, right=False).value_counts().sort_index().to_string())
    print("\n[merge] LLM × flag mots-clés :")
    print(pd.crosstab(df["MEDIA_REF"].fillna("NA"), df["media_kw_flag"], margins=True).to_string())
    print("\n[merge] Par type de Vorstoss :")
    print(by_type.to_string(index=False))

    # ── Échantillon de validation manuelle ────────────────────────────────────
    # Stratifié sur p_media : YES nets, cas limites (là où le seuil se joue),
    # NO qui parlent de médias (pièges), NO ordinaires.
    cols = [c for c in [args.id_col, "SubmissionDate", "BusinessTypeName", "Title", "SubmittedText",
                        "MEDIA_REF", "p_media", "media_kw_flag"] if c in df.columns]
    p = df["p_media"]
    strata = [
        (p >= 0.8, 60),
        ((p >= 0.2) & (p < 0.8), 60),
        ((p < 0.2) & (df["media_kw_flag"] == 1), 50),
        ((p < 0.2) & (df["media_kw_flag"] == 0), 30),
    ]
    sample = pd.concat([df[m].sample(min(n, int(m.sum())), random_state=42) for m, n in strata])[cols]
    sample = sample.sample(frac=1, random_state=1)   # mélangé : l'annotateur ne voit pas la strate
    sample["MANUAL_MEDIA_REF"] = ""
    sample.to_csv(out / "validation_sample.csv", index=False, encoding="utf-8-sig")

    if args.gold and os.path.exists(args.gold):
        from parl_eval_gold import evaluate
        evaluate(df, args.gold, out / "eval_vs_gold", id_col=args.id_col)

    print(f"\n[merge] Saved → {out}/parl_media_merged.{{parquet,csv}}, summary_by_*.csv, validation_sample.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
