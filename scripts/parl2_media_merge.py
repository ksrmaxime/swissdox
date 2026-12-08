# parl2_media_merge.py
"""
Pipeline parlementaire — étape 2 : fusion des tâches de parl1_media_array.py,
résumés et échantillon de validation.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd


def share_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = df.groupby(by, dropna=False)
    t = pd.DataFrame({
        "n_vorstoesse": g.size(),
        "n_classified": g["MEDIA_REF"].apply(lambda s: s.notna().sum()),
        "n_media_yes": g["MEDIA_REF"].apply(lambda s: (s == "YES").sum()),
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

    has_text = df["SubmittedText"].notna() & (df["SubmittedText"].astype(str).str.strip() != "")
    n_text = int(has_text.sum())
    n_cls = int(df["MEDIA_REF"].notna().sum())
    n_yes = int((df["MEDIA_REF"] == "YES").sum())
    print(f"\n[merge] Total : {len(df):,} Vorstösse | avec texte : {n_text:,} | classés : {n_cls:,} "
          f"| réponses illisibles : {n_text - n_cls:,}")
    print(f"[merge] MEDIA_REF = YES : {n_yes:,} ({n_yes / max(n_cls, 1):.2%} des classés)")
    print(f"[merge] Flag mots-clés   : {int(df['media_kw_flag'].sum()):,} ({df['media_kw_flag'].mean():.2%})")
    print("\n[merge] LLM × flag mots-clés :")
    print(pd.crosstab(df["MEDIA_REF"].fillna("NA"), df["media_kw_flag"], margins=True).to_string())
    print("\n[merge] Par type de Vorstoss :")
    print(by_type.to_string(index=False))

    # ── Échantillon de validation manuelle ────────────────────────────────────
    cols = [args.id_col, "SubmissionDate", "BusinessTypeName", "Title", "SubmittedText",
            "MEDIA_REF", "media_evidence", "media_kw_flag"]
    yes = df[df["MEDIA_REF"] == "YES"]
    no_kw = df[(df["MEDIA_REF"] == "NO") & (df["media_kw_flag"] == 1)]   # NO "difficiles" : parlent de médias
    no_other = df[(df["MEDIA_REF"] == "NO") & (df["media_kw_flag"] == 0)]
    sample = pd.concat([
        yes.sample(min(100, len(yes)), random_state=42),
        no_kw.sample(min(70, len(no_kw)), random_state=42),
        no_other.sample(min(30, len(no_other)), random_state=42),
    ])[cols]
    sample["MANUAL_MEDIA_REF"] = ""   # à remplir à la main
    sample.to_csv(out / "validation_sample.csv", index=False, encoding="utf-8-sig")

    print(f"\n[merge] Saved → {out}/parl_media_merged.{{parquet,csv}}, summary_by_*.csv, validation_sample.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
