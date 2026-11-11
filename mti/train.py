"""Train the intent model and the escalation model; compare tabular-only vs multimodal; explain with SHAP.

    python -m mti.train data/features data/raw/labels.parquet results/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline

TABULAR = ["amount", "auth_seconds", "hold_seconds", "tenure_months", "contacts_30d", "lifetime_contacts",
           "avg_hold_prior", "high_value", "crm_contacts_30d"]
TEXT_STATS = ["frustration_hits", "customer_turns", "transcript_chars"]


def intent_model():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
                         LogisticRegression(max_iter=2000, C=4))


def main(features_dir, labels_path, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(features_dir).merge(pd.read_parquet(labels_path), on="case_id").sort_values("case_id")
    tr, te = train_test_split(df, test_size=0.25, random_state=0, stratify=df.escalated)

    # ---- 1. intent classification from agent notes + transcripts ----
    im = intent_model()
    oof = cross_val_predict(im, tr.text, tr.intent, cv=5, method="predict_proba")   # leak-free train features
    im.fit(tr.text, tr.intent)
    classes = list(im.classes_)
    te_proba = im.predict_proba(te.text)
    intent_f1 = f1_score(te.intent, np.array(classes)[te_proba.argmax(1)], average="macro")
    for i, c in enumerate(classes):
        tr[f"p_{c}"], te[f"p_{c}"] = oof[:, i], te_proba[:, i]
    intent_cols = [f"p_{c}" for c in classes]

    # ---- 2. escalation: tabular-only vs multimodal ----
    sets = {"Tabular only": TABULAR, "Multimodal (tabular + text)": TABULAR + TEXT_STATS + intent_cols}
    metrics, models = {}, {}
    for name, cols in sets.items():
        m = GradientBoostingClassifier(n_estimators=250, max_depth=3, learning_rate=0.08, subsample=0.8, random_state=0)
        m.fit(tr[cols], tr.escalated)
        p = m.predict_proba(te[cols])[:, 1]
        top = te.assign(p=p).nlargest(int(0.1 * len(te)), "p")
        metrics[name] = {"roc_auc": round(roc_auc_score(te.escalated, p), 4),
                         "pr_auc": round(average_precision_score(te.escalated, p), 4),
                         "precision_at_top10pct": round(top.escalated.mean(), 4),
                         "recall_at_top10pct": round(top.escalated.sum() / te.escalated.sum(), 4)}
        models[name] = (m, cols)
    base, mm = metrics["Tabular only"], metrics["Multimodal (tabular + text)"]
    lift = {k: round(100 * (mm[k] / base[k] - 1), 1) for k in base}

    # ---- 3. explainability (SHAP) on the multimodal model ----
    m, cols = models["Multimodal (tabular + text)"]
    sample = te[cols].sample(min(2000, len(te)), random_state=0)
    sv = shap.TreeExplainer(m).shap_values(sample)
    mean_abs = pd.Series(np.abs(sv).mean(0), index=cols).sort_values(ascending=False)
    plt.figure()
    shap.summary_plot(sv, sample, max_display=12, show=False)
    plt.title("Drivers of escalation risk (SHAP)"); plt.tight_layout()
    plt.savefig(out / "shap_summary.png", dpi=140, bbox_inches="tight"); plt.close()

    # one analyst-facing explanation
    i = int(np.argmax(m.predict_proba(sample)[:, 1]))
    contrib = pd.Series(sv[i], index=cols).sort_values(key=abs, ascending=False).head(5)
    case = te.loc[sample.index[i]]
    explanation = {"case_id": int(case.case_id), "escalation_risk": round(float(m.predict_proba(sample.iloc[[i]])[0, 1]), 3),
                   "top_drivers": {k: round(float(v), 3) for k, v in contrib.items()},
                   "transcript_excerpt": case.text[:300]}

    summary = {"n_cases": len(df), "escalation_rate": round(df.escalated.mean(), 4),
               "intent_macro_f1": round(intent_f1, 4), "escalation": metrics, "multimodal_lift_pct": lift,
               "shap_mean_abs_top10": mean_abs.head(10).round(4).to_dict(), "example_explanation": explanation}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    (out / "intent_report.txt").write_text(classification_report(te.intent, np.array(classes)[te_proba.argmax(1)], digits=3))
    print(json.dumps({k: summary[k] for k in ("intent_macro_f1", "escalation", "multimodal_lift_pct")}, indent=2))
    return summary


if __name__ == "__main__":
    main(*sys.argv[1:4])
