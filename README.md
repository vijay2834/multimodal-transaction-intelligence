# 🧬 Multimodal Transaction & Agent Intelligence

Predicting and **explaining customer-servicing escalations** by fusing three data sources that usually live in separate silos:

| Source | Signals |
|---|---|
| 💳 Transactions | amount, channel, authentication time, hold time, tenure, CRM contact history |
| 📝 Agent notes | wrap-up codes, actions taken, free-text cues ("cust upset, requested supv.") |
| 📞 Call transcripts | stated issue, frustration language, repeat-contact mentions |

This is an open-source re-implementation of a pipeline I built on **GCP Dataproc** at work. It uses a synthetic data generator that preserves the structure of the real problem, because customer data can't be shared.

## 📊 Results (60,000 synthetic cases, 25% hold-out)

| Model | ROC-AUC | PR-AUC | Precision @ top 10% |
|---|---|---|---|
| Tabular only (transactions + CRM) | 0.720 | 0.531 | 0.670 |
| **Multimodal (+ notes & transcripts)** | **0.818** | **0.628** | **0.725** |
| *Lift* | *+13.6%* | *+18.1%* | *+8.2%* |

The intent classifier (TF-IDF + logistic regression over notes and transcripts) reaches a **macro-F1 of 0.918** across 6 intents. About 25% of customers deliberately describe their issue in words typical of a neighbouring intent, so the task isn't trivial. Full output: [`results/metrics.json`](results/metrics.json), [`results/intent_report.txt`](results/intent_report.txt).

### Explainability (SHAP)

![SHAP](results/shap_summary.png)

The analyst view shows *why* a case is high-risk. Frustration language and repeat contacts dominate, followed by long transcripts, long hold times and short tenure. Fee-complaint and refund intents raise risk; card-declined lowers it. `metrics.json → example_explanation` shows the per-case top drivers that would sit next to a case in the queue.

## 🏗️ Pipeline

```mermaid
flowchart LR
    T[(transactions)] --> S
    N[(agent notes)] --> S
    C[(call transcripts)] --> S
    S[PySpark job<br/>joins · 30-day window history<br/>text cues] --> F[(feature store<br/>parquet / GCS)]
    F --> I[Intent model<br/>TF-IDF+LR → RoBERTa]
    F --> L[Theme extraction<br/>local Llama 3]
    I -->|out-of-fold intent probs| E[Escalation model<br/>gradient boosting]
    F --> E
    E --> X[SHAP explanations<br/>per case + global]
```

- **`jobs/build_features.py`**: PySpark. It runs identically on a laptop (`local[*]`) and on Dataproc (`gcloud dataproc jobs submit pyspark …`), and computes rolling 30-day contact windows, prior hold-time averages and frustration-term flags.
- **`mti/train.py`**: intent model with **out-of-fold** predictions (no label leakage into the escalation model), tabular vs multimodal comparison, and TreeSHAP.
- **`llm/finetune_roberta_intent.py`**: RoBERTa fine-tuning as a drop-in upgrade for the intent model.
- **`llm/llama3_theme_extraction.py`**: theme, sentiment and escalation-cue extraction with a **locally hosted** Llama 3, so no customer text leaves the environment.

The LLM scripts need a GPU and model downloads. They aren't run in CI, and their outputs aren't included here.

## 🚀 Run

```bash
pip install -r requirements.txt     # needs Java 11+ for Spark
make all                            # generate data -> Spark features -> train + SHAP (~1.5 min)
make test
```

Dataproc:
```bash
gsutil cp -r data/raw gs://$BUCKET/raw
gcloud dataproc jobs submit pyspark jobs/build_features.py --cluster=$CLUSTER --region=$REGION -- gs://$BUCKET/raw gs://$BUCKET/features
```

## 🛠️ Tech stack

PySpark · GCP Dataproc · scikit-learn · SHAP · HuggingFace Transformers (RoBERTa, Llama 3) · pandas · pytest
