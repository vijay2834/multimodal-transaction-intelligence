"""Extract complaint themes from call transcripts with a *locally hosted* Llama 3 model
(no customer text leaves the environment). Outputs one JSON object per case.

    pip install torch transformers accelerate
    python llm/llama3_theme_extraction.py data/features themes.jsonl --model meta-llama/Meta-Llama-3-8B-Instruct --limit 500
"""
import argparse
import json

import pandas as pd
from transformers import pipeline

PROMPT = """You analyse credit-card servicing calls. Return JSON with keys:
"primary_issue" (one of: fraud_claim, billing_dispute, card_declined, refund_status, account_access, fee_complaint),
"themes" (list of up to 3 short phrases), "customer_sentiment" (negative|neutral|positive),
"escalation_cue" (true if the customer asks for a supervisor, threatens to leave, or reports repeated contacts).
Transcript:
{t}
JSON:"""

ap = argparse.ArgumentParser()
ap.add_argument("features"); ap.add_argument("out")
ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct"); ap.add_argument("--limit", type=int, default=200)
a = ap.parse_args()
gen = pipeline("text-generation", model=a.model, device_map="auto")
df = pd.read_parquet(a.features).head(a.limit)
with open(a.out, "w") as f:
    for cid, t in zip(df.case_id, df.text):
        out = gen(PROMPT.format(t=t), max_new_tokens=160, do_sample=False, return_full_text=False)[0]["generated_text"]
        try:
            rec = json.loads(out[out.index("{"): out.rindex("}") + 1])
        except ValueError:
            rec = {"parse_error": out[:200]}
        f.write(json.dumps({"case_id": int(cid), **rec}) + "\n")
