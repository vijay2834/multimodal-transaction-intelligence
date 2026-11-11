"""Fine-tune RoBERTa for intent classification on agent notes + transcripts (GPU recommended).

    pip install torch transformers datasets
    python llm/finetune_roberta_intent.py data/features data/raw/labels.parquet models/roberta-intent
Drop-in replacement for the TF-IDF baseline in mti/train.py.
"""
import sys

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

feats, labels, out = sys.argv[1:4]
df = pd.read_parquet(feats).merge(pd.read_parquet(labels), on="case_id")
classes = sorted(df.intent.unique()); lid = {c: i for i, c in enumerate(classes)}
df["label"] = df.intent.map(lid)
tok = AutoTokenizer.from_pretrained("roberta-base")
ds = Dataset.from_pandas(df[["text", "label"]]).train_test_split(0.2, seed=0)
ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=192), batched=True)
model = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=len(classes),
                                                           id2label=dict(enumerate(classes)), label2id=lid)
trainer = Trainer(model=model, tokenizer=tok,
                  args=TrainingArguments(out, num_train_epochs=2, per_device_train_batch_size=32, learning_rate=3e-5,
                                         eval_strategy="epoch", save_strategy="no", report_to=[]),
                  train_dataset=ds["train"], eval_dataset=ds["test"],
                  compute_metrics=lambda p: {"macro_f1": f1_score(p.label_ids, np.argmax(p.predictions, 1), average="macro")})
trainer.train(); print(trainer.evaluate()); trainer.save_model(out)
