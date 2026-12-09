# parl_eval_gold.py
"""
Évalue un run MEDIA_REF (logit probe) contre les annotations manuelles (gold).

Gold : CSV avec au moins les colonnes ID et MANUAL_MEDIA_REF (YES / NO),
       typiquement un validation_sample.csv rempli à la main. Seules les lignes
       annotées sont évaluées.

Sorties (outdir) :
  metrics.csv     précision / rappel / F1 du LLM au seuil du run, et du flag mots-clés
  thresholds.csv  les mêmes métriques pour une série de seuils sur p_media (+ AUC)
  errors.csv      désaccords au seuil du run, triés par p_media

Usage autonome :
  python scripts/parl_eval_gold.py --pred .../parl_media_merged.parquet --gold data/parl_media_gold.csv --outdir .../eval
(appelé automatiquement par parl2_media_merge.py si data/parl_media_gold.csv existe)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]


def _metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    tp = int(((y_pred == "YES") & (y_true == "YES")).sum())
    fp = int(((y_pred == "YES") & (y_true == "NO")).sum())
    fn = int(((y_pred != "YES") & (y_true == "YES")).sum())
    tn = int(((y_pred != "YES") & (y_true == "NO")).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    return {"n": len(y_true), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
            "accuracy": round((tp + tn) / max(len(y_true), 1), 3)}


def auc(y_true: pd.Series, score: pd.Series) -> float:
    """AUC ROC (Mann-Whitney), sans sklearn."""
    pos, neg = score[y_true == "YES"].to_numpy(), score[y_true == "NO"].to_numpy()
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def evaluate(pred: pd.DataFrame, gold_path: str, outdir, id_col: str = "ID") -> pd.DataFrame:
    gold = pd.read_csv(gold_path, encoding="utf-8-sig")
    gold["MANUAL_MEDIA_REF"] = gold["MANUAL_MEDIA_REF"].astype(str).str.strip().str.upper()
    gold = gold[gold["MANUAL_MEDIA_REF"].isin(["YES", "NO"])][[id_col, "MANUAL_MEDIA_REF"]]

    m = pred.merge(gold, on=id_col, how="inner")
    m = m[m["p_media"].notna()] if "p_media" in m.columns else m
    if m.empty:
        print("[eval] Aucun ID annoté (avec texte) dans ce run : rien à évaluer.")
        return pd.DataFrame()
    y = m["MANUAL_MEDIA_REF"]

    rows = [{"prediction": "MEDIA_REF (seuil du run)", **_metrics(y, m["MEDIA_REF"].fillna("NA"))}]
    if "media_kw_flag" in m.columns:
        rows.append({"prediction": "media_kw_flag", **_metrics(y, m["media_kw_flag"].map({1: "YES", 0: "NO"}))})
    res = pd.DataFrame(rows)

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n[eval] {len(m)} Vorstösse annotés à la main ({int((y == 'YES').sum())} YES)")
    print(res.to_string(index=False))
    res.to_csv(out / "metrics.csv", index=False)

    if "p_media" in m.columns:
        a = auc(y, m["p_media"])
        thr = pd.DataFrame([{"threshold": t, **_metrics(y, pd.Series(np.where(m["p_media"] >= t, "YES", "NO"),
                                                                       index=m.index))}
                            for t in THRESHOLDS])
        thr["auc"] = round(a, 3)
        thr.to_csv(out / "thresholds.csv", index=False)
        best = thr.loc[thr["f1"].idxmax()]
        print(f"\n[eval] AUC (p_media) = {a:.3f}")
        print(thr[["threshold", "TP", "FP", "FN", "precision", "recall", "f1"]].to_string(index=False))
        print(f"[eval] Meilleur F1 = {best['f1']} au seuil {best['threshold']} "
              f"(à confirmer sur plus d'annotations : peu de YES)")

    cols = [c for c in [id_col, "MANUAL_MEDIA_REF", "MEDIA_REF", "p_media", "media_kw_flag",
                        "SubmittedText"] if c in m.columns]
    err = m[y != m["MEDIA_REF"].fillna("NA")][cols].sort_values("p_media", ascending=False)
    err.to_csv(out / "errors.csv", index=False, encoding="utf-8-sig")
    print(f"[eval] {len(err)} erreurs au seuil du run → {out / 'errors.csv'}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="parl_media_merged.parquet / .csv")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--id_col", default="ID")
    a = ap.parse_args()
    pred = pd.read_parquet(a.pred) if a.pred.endswith(".parquet") else pd.read_csv(a.pred, low_memory=False)
    evaluate(pred, a.gold, a.outdir, id_col=a.id_col)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
