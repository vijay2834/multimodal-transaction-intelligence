"""Synthetic multimodal servicing data: transactions, agent notes, call transcripts.

Real customer data can't be shared, so this generator reproduces the structure:
three sources keyed by case_id, a latent intent that shows up in the text, and an
escalation outcome that depends on BOTH operational signals (repeat contacts, wait
time, authentication friction) and conversational signals (frustration cues,
supervisor requests, intent). That is what lets a multimodal model beat a
tabular-only one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

INTENTS = ["fraud_claim", "billing_dispute", "card_declined", "refund_status", "account_access", "fee_complaint"]
INTENT_PHRASES = {
    "fraud_claim": ["I did not make this purchase", "there is a charge I don't recognise", "someone used my card",
                    "unauthorised transaction on my statement"],
    "billing_dispute": ["I was charged twice", "the amount is wrong", "merchant overcharged me", "duplicate charge"],
    "card_declined": ["my card keeps getting declined", "payment failed at the store", "card was rejected online",
                      "transaction was blocked"],
    "refund_status": ["where is my refund", "the merchant said they refunded me", "still waiting on my credit",
                      "refund has not posted"],
    "account_access": ["I can't log in", "locked out of my account", "password reset is not working",
                       "verification code never arrives"],
    "fee_complaint": ["why was I charged a late fee", "annual fee is too high", "I want this fee waived",
                      "unexpected foreign transaction fee"],
}
FRUSTRATION = ["this is the third time I'm calling", "I want to speak to a supervisor", "this is unacceptable",
               "I'm going to close my account", "nobody is helping me", "I've been on hold forever"]
CALM = ["thanks for your help", "that makes sense", "okay great", "appreciate it", "no problem"]
AGENT_ACTIONS = ["verified identity", "explained policy", "raised dispute", "issued temporary credit",
                 "reset credentials", "transferred to specialist", "advised to wait 5-7 days", "waived fee"]
CHANNELS = ["online", "in_store", "contactless", "recurring"]


def generate(n_cases: int = 60_000, seed: int = 11) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    case_id = np.arange(n_cases)
    customer_id = rng.integers(0, n_cases // 3, n_cases)
    intent = rng.choice(INTENTS, n_cases, p=[.22, .18, .2, .15, .12, .13])
    day = rng.integers(0, 120, n_cases)
    txn = pd.DataFrame({
        "case_id": case_id, "customer_id": customer_id, "day": day,
        "amount": np.round(rng.lognormal(4.2, 1.0, n_cases), 2),
        "channel": rng.choice(CHANNELS, n_cases, p=[.45, .3, .15, .1]),
        "auth_seconds": np.round(rng.gamma(2.0, 25, n_cases), 1),
        "hold_seconds": np.round(rng.gamma(1.6, 90, n_cases), 1),
        "tenure_months": rng.integers(1, 240, n_cases),
    })
    intent_risk = pd.Series({"fraud_claim": .5, "billing_dispute": .4, "card_declined": .1, "refund_status": .6,
                             "account_access": .2, "fee_complaint": .9})[intent].to_numpy()
    frustrated = rng.random(n_cases) < 1 / (1 + np.exp(-(-1.4 + 1.2 * intent_risk + txn.hold_seconds / 400
                                                          + txn.auth_seconds / 200)))
    # repeat contacts are computed later from history; here a latent count drives behaviour
    repeat = rng.poisson(0.6 + 1.2 * frustrated)
    txn["crm_contacts_30d"] = np.maximum(repeat + rng.integers(-1, 2, n_cases), 0)  # CRM count, recorded with noise
    logit = (-3.2 + 0.55 * repeat + 1.7 * frustrated + 1.1 * intent_risk + txn.hold_seconds / 500
             + 0.4 * (txn.amount > 300) - txn.tenure_months / 400)
    escalated = rng.random(n_cases) < 1 / (1 + np.exp(-logit))

    confusable = {"fraud_claim": "billing_dispute", "billing_dispute": "refund_status", "card_declined": "account_access",
                  "refund_status": "billing_dispute", "account_access": "card_declined", "fee_complaint": "billing_dispute"}

    def phrases(i):
        # 25% of customers describe their issue in words typical of a neighbouring intent
        return INTENT_PHRASES[confusable[intent[i]] if rng.random() < 0.25 else intent[i]]

    def transcript(i):
        p = phrases(i)
        turns = [f"Customer: {rng.choice(p)}.", "Agent: I can help with that, let me pull up your account."]
        if repeat[i] > 1 and rng.random() < 0.7:
            turns.append(f"Customer: {FRUSTRATION[0]}.")
        if frustrated[i]:
            turns += [f"Customer: {rng.choice(FRUSTRATION[1:])}.", f"Agent: I understand your frustration."]
        else:
            turns.append(f"Customer: {rng.choice(CALM)}.")
        if rng.random() < 0.5:   # customer sometimes restates the real issue
            turns.append(f"Customer: {rng.choice(INTENT_PHRASES[intent[i]])}.")
        return " ".join(turns)

    def note(i):
        acts = rng.choice(AGENT_ACTIONS, 2, replace=False)
        cue = " cust upset, requested supv." if frustrated[i] and rng.random() < .6 else ""
        # agents often use generic wrap codes instead of naming the issue
        topic = intent[i].replace("_", " ") if rng.random() < 0.35 else rng.choice(["cust inquiry", "acct review", "gen svc"])
        return f"{topic}: {acts[0]}; {acts[1]}.{cue}"

    notes = pd.DataFrame({"case_id": case_id, "agent_note": [note(i) for i in range(n_cases)]})
    calls = pd.DataFrame({"case_id": case_id, "transcript": [transcript(i) for i in range(n_cases)]})
    labels = pd.DataFrame({"case_id": case_id, "intent": intent, "escalated": escalated.astype(int)})
    return {"transactions": txn, "agent_notes": notes, "call_transcripts": calls, "labels": labels}


def write(out_dir: str | Path, **kw) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for name, df in generate(**kw).items():
        df.to_parquet(out / f"{name}.parquet", index=False)


if __name__ == "__main__":
    import sys
    write(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
