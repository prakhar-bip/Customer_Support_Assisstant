"""
Core ML Escalation Risk Classifier Trainer
-----------------------------------------
Trains a supervised scikit-learn TF-IDF + Logistic Regression binary classifier
to predict human escalation risk probability P(ESCALATE | message) from
historical customer inquiries, strictly quarantined from the Golden Evaluation Set.

Output:
  models/escalation_classifier.joblib
  data/analysis/escalation_model_training_metrics.json
"""

import argparse
import json
import os
import re
import sys
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath("."))

from src.discover_intents import TAXONOMY_PATTERNS
from src.train_classical_baseline import PRECEDENCE_ORDER

CLEAN_DATA_PATH = "data/processed/amazonhelp_conversations_clean.csv"
KB_FALLBACK_PATH = "data/processed/historical_knowledge_base.jsonl"
GOLDEN_SET_PATH = "data/processed/golden_evaluation_set.jsonl"
DEFAULT_MODEL_PATH = "models/escalation_classifier.joblib"
OUTPUT_METRICS_PATH = "data/analysis/escalation_model_training_metrics.json"

MANDATORY_ESCALATION_INTENTS = {
    "CUSTOMER_SERVICE_AND_COURIER_FEEDBACK",
    "ACCOUNT_ACCESS_AND_SECURITY",
}

_ESCALATION_DISPUTE_PATTERNS = {
    "SAFETY_OR_LEGAL": re.compile(
        r"\b(hacked|compromised|unauthorized access|scammed|fraud|phishing|stolen|"
        r"lawyer|attorney|legal action|court|consumer forum|consumer court|police|fir|sue|suing|"
        r"chargeback|bank dispute|disputed with bank|unauthorized charge|card fraud|a-?to-?z|a2z)\b",
        re.I,
    ),
    "FALSE_DELIVERY_OR_THEFT": re.compile(
        r"(\b(marked|says?|showing|status)\s+(as\s+)?delivered\b|"
        r"\b(tampered|counterfeit|fake|wrong item|dead on arrival|empty box|missing item inside)\b)",
        re.I,
    ),
    "COURIER_ABUSE": re.compile(
        r"\b(driver.*(rude|abusive|threatened|assaulted|misbehaved|harass)|courier.*(stole|threw|dumped))\b",
        re.I,
    ),
    "PROLONGED_REFUND_DISPUTE": re.compile(
        r"\b(months?|weeks?|repeatedly|multiple\s+(times|chats|calls)|escalation|escalated)\b",
        re.I,
    ),
}


def derive_escalation_label(message: str, intent: str, turn_count: int = 2, resolution_status: str = "") -> int:
    """Derive clean supervision target (1=ESCALATE, 0=AUTO_HANDLE) from historical metadata & rubric."""
    if intent in MANDATORY_ESCALATION_INTENTS:
        return 1
    if resolution_status == "escalated_private_channel" or turn_count >= 6:
        return 1
    if _ESCALATION_DISPUTE_PATTERNS["SAFETY_OR_LEGAL"].search(message):
        return 1
    if _ESCALATION_DISPUTE_PATTERNS["COURIER_ABUSE"].search(message):
        return 1
    if intent == "ORDER_DELIVERY_AND_TRACKING" and _ESCALATION_DISPUTE_PATTERNS["FALSE_DELIVERY_OR_THEFT"].search(message):
        return 1
    if intent == "DAMAGED_DEFECTIVE_OR_WRONG_ITEM" and re.search(
        r"\b(tampered|counterfeit|fake|wrong item|dead|empty box)\b", message, re.I
    ):
        return 1
    if intent == "REFUND_STATUS_AND_DISPUTES" and _ESCALATION_DISPUTE_PATTERNS["PROLONGED_REFUND_DISPUTE"].search(message):
        return 1
    return 0


def train_escalation_model(
    golden_path: str = GOLDEN_SET_PATH,
    model_output_path: str = DEFAULT_MODEL_PATH,
    metrics_output_path: str = OUTPUT_METRICS_PATH,
) -> dict:
    print("=" * 80)
    print("CORE ML ESCALATION RISK CLASSIFIER TRAINING")
    print("=" * 80)

    if not os.path.exists(golden_path):
        raise FileNotFoundError(f"Golden set missing at {golden_path}")

    with open(golden_path, "r", encoding="utf-8") as f:
        golden_ids = {json.loads(line)["conversation_id"] for line in f if line.strip()}

    rows = []
    if os.path.exists(CLEAN_DATA_PATH):
        import pandas as pd

        df = pd.read_csv(CLEAN_DATA_PATH)
        df = df[~df["conversation_id"].isin(golden_ids)]
        for _, r in df.iterrows():
            rows.append({
                "conversation_id": str(r["conversation_id"]),
                "message": str(r.get("customer_message", "")),
                "turn_count": int(r.get("turn_count", 2)),
                "resolution_status": str(r.get("resolution_status", "")),
            })
        source = CLEAN_DATA_PATH
    elif os.path.exists(KB_FALLBACK_PATH):
        with open(KB_FALLBACK_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r["conversation_id"] not in golden_ids:
                        rows.append({
                            "conversation_id": str(r["conversation_id"]),
                            "message": str(r.get("customer_problem", "")),
                            "turn_count": int(r.get("turn_count", 2)),
                            "resolution_status": str(r.get("resolution_status", "")),
                        })
        source = KB_FALLBACK_PATH
    else:
        raise FileNotFoundError("No quarantined training dataset found.")

    overlap = {r["conversation_id"] for r in rows}.intersection(golden_ids)
    assert len(overlap) == 0, f"FATAL: {len(overlap)} Golden Set IDs leaked into escalation training!"

    compiled_intents = {k: re.compile(v, re.I) for k, v in TAXONOMY_PATTERNS.items()}
    texts = []
    labels = []

    for r in rows:
        msg = r["message"].strip()
        if not msg:
            continue
        hits = [k for k, pat in compiled_intents.items() if pat.search(msg)]
        if not hits:
            continue
        intent = hits[0] if len(hits) == 1 else next((p for p in PRECEDENCE_ORDER if p in hits), hits[0])
        lbl = derive_escalation_label(msg, intent, r["turn_count"], r["resolution_status"])
        texts.append(msg)
        labels.append(lbl)

    print(f"Source: {source}")
    print(f"Total labeled escalation training samples: {len(texts):,}")
    print(f"Class balance -> ESCALATE (1): {sum(labels):,} | AUTO_HANDLE (0): {len(labels) - sum(labels):,}")

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.20, random_state=42, stratify=labels
    )

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=10000,
                sublinear_tf=True,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                C=1.5,
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
                solver="lbfgs",
            ),
        ),
    ])

    pipeline.fit(X_train, y_train)
    val_preds = pipeline.predict(X_val)
    val_probs = pipeline.predict_proba(X_val)[:, 1]

    val_metrics = {
        "accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
        "precision_escalate": round(float(precision_score(y_val, val_preds, zero_division=0)), 4),
        "recall_escalate": round(float(recall_score(y_val, val_preds, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_val, val_preds, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_val, val_probs)), 4),
    }

    print(
        f"[VALIDATION] Acc: {val_metrics['accuracy']:.2%} | MacroF1: {val_metrics['macro_f1']:.2%} | "
        f"ROC-AUC: {val_metrics['roc_auc']:.4f}"
    )

    # Refit on full quarantined training pool before deployment artifact export
    pipeline.fit(texts, labels)
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    joblib.dump(pipeline, model_output_path, compress=3)
    size_mb = os.path.getsize(model_output_path) / (1024 * 1024)
    print(f"[SUCCESS] Saved escalation classifier to {model_output_path} ({size_mb:.2f} MB)")

    payload = {
        "model_architecture": "TfidfVectorizer (1-2 grams, 10k) + Balanced LogisticRegression",
        "source_dataset": source,
        "training_samples": len(texts),
        "golden_overlap_count": 0,
        "validation_metrics": val_metrics,
        "model_artifact_path": model_output_path,
        "model_size_mb": round(size_mb, 3),
    }
    os.makedirs(os.path.dirname(metrics_output_path), exist_ok=True)
    with open(metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Core ML Escalation Risk Classifier")
    parser.add_argument("--golden", default=GOLDEN_SET_PATH)
    parser.add_argument("--output_model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output_metrics", default=OUTPUT_METRICS_PATH)
    args = parser.parse_args()
    train_escalation_model(args.golden, args.output_model, args.output_metrics)
