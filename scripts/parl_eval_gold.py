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


def _wmetrics(y_true: pd.Series, y_pred: pd.Series, w: pd.Series) -> dict:
    """Précision / rappel pondérés par les poids d'échantillonnage (valables pour toute la base)."""
    tp = float(w[(y_pred == "YES") & (y_true == "YES")].sum())
    fp = float(w[(y_pred == "YES") & (y_true == "NO")].sum())
    fn = float(w[(y_pred != "YES") & (y_true == "YES")].sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    return {"precision_w": round(prec, 3), "recall_w": round(rec, 3), "f1_w": round(f1, 3),
            "share_pred_yes_w": round((tp + fp) / float(w.sum()), 4)}


def _load_gold(path: str, id_col: str, manual_col: str = "MANUAL_MEDIA_REF") -> pd.DataFrame:
    g = pd.read_csv(path, encoding="utf-8-sig")
    if manual_col not in g.columns:
        print(f"[eval] {Path(path).name} : pas de colonne {manual_col}, ignoré.")
        return pd.DataFrame(columns=[id_col, "MANUAL_MEDIA_REF"])
    g["MANUAL_MEDIA_REF"] = g[manual_col].astype(str).str.strip().str.upper()   # nom interne
    g = g[g["MANUAL_MEDIA_REF"].isin(["YES", "NO"])][[id_col, "MANUAL_MEDIA_REF"]]
    key = path[:-4] + "_KEY.csv"           # poids d'échantillonnage (gold stratifié)
    if Path(key).exists():
        k = pd.read_csv(key, encoding="utf-8-sig")[[id_col, "weight", "stratum"]]
        g = g.merge(k, on=id_col, how="left")
    print(f"[eval] gold {Path(path).name} : {len(g)} lignes annotées"
          + (" (avec poids)" if "weight" in g.columns else ""))
    return g


def evaluate(pred: pd.DataFrame, gold_path: str, outdir, id_col: str = "ID",
             manual_col: str = "MANUAL_MEDIA_REF", score_col: str = "p_media",
             label_col: str = "MEDIA_REF", kw_col: str = "media_kw_flag") -> pd.DataFrame:
    # Colonnes de la question évaluée → noms internes (le code ci-dessous reste générique)
    pred = pred.rename(columns={score_col: "p_media", label_col: "MEDIA_REF", kw_col: "media_kw_flag"})
    # plusieurs fichiers gold possibles, séparés par des virgules
    golds = [_load_gold(p.strip(), id_col, manual_col) for p in str(gold_path).split(",") if p.strip() and Path(p.strip()).exists()]
    if not golds:
        print("[eval] Aucun fichier gold trouvé.")
        return pd.DataFrame()
    gold = pd.concat(golds, ignore_index=True).drop_duplicates(id_col, keep="last")
    print(f"[eval] Question évaluée : {label_col} (score {score_col}, annotations {manual_col})")

    m = pred.merge(gold, on=id_col, how="inner")
    m = m[m["p_media"].notna()] if "p_media" in m.columns else m
    if m.empty:
        print("[eval] Aucun ID annoté (avec texte) dans ce run : rien à évaluer.")
        return pd.DataFrame()
    y = m["MANUAL_MEDIA_REF"]

    rows = [{"prediction": f"{label_col} (seuil du run)", **_metrics(y, m["MEDIA_REF"].fillna("NA"))}]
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
        print(f"\n[eval] AUC ({score_col}) = {a:.3f}")
        print(thr[["threshold", "TP", "FP", "FN", "precision", "recall", "f1"]].to_string(index=False))
        print(f"[eval] Meilleur F1 = {best['f1']} au seuil {best['threshold']} "
              f"(à confirmer sur plus d'annotations : peu de YES)")

        # ── Gold stratifié : métriques pondérées = valables pour toute la base ──
        if "weight" in m.columns and m["weight"].notna().any():
            mw = m[m["weight"].notna()]
            yw, w = mw["MANUAL_MEDIA_REF"], mw["weight"]
            thw = pd.DataFrame([{"threshold": t, **_wmetrics(
                yw, pd.Series(np.where(mw["p_media"] >= t, "YES", "NO"), index=mw.index), w)}
                for t in THRESHOLDS])
            thw.to_csv(out / "thresholds_weighted.csv", index=False)
            run_w = _wmetrics(yw, mw["MEDIA_REF"].fillna("NA"), w)
            print(f"\n[eval] PONDÉRÉ, {label_col} aux seuils du run : {run_w}")
            pd.DataFrame([{"prediction": f"{label_col} (seuils du run)", **run_w}]).to_csv(out / "metrics_weighted.csv", index=False)
            bw = thw.loc[thw["f1_w"].idxmax()]
            print(f"\n[eval] PONDÉRÉ ({len(mw)} lignes du gold stratifié) — valable pour toute la base :")
            print(thw.to_string(index=False))
            print(f"[eval] Meilleur F1 pondéré = {bw['f1_w']} au seuil {bw['threshold']}")
            # part réelle (annotée) de Vorstösse avec référence médiatique, par type
            if "BusinessTypeName" in mw.columns:
                prev = (mw.assign(y=(yw == "YES").astype(float) * w)
                          .groupby("BusinessTypeName").apply(lambda d: d["y"].sum() / d["weight"].sum()))
                prev_all = float(((yw == "YES") * w).sum() / w.sum())
                print(f"\n[eval] Part estimée de Vorstösse avec YES (vérité annotée, pondérée) : "
                      f"{prev_all:.1%}")
                print(prev.round(3).to_string())
                pd.concat([prev, pd.Series({"TOTAL": prev_all})]).rename("share_media_true_w") \
                  .to_csv(out / "prevalence_weighted.csv")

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
