"""
Core ML Escalation Threshold Calibration Engine (@AmazonHelp).

Calibrates multi-signal routing thresholds using ONLY held-out validation data
from the quarantined training/knowledge-base pool (zero Golden Set leakage).
"""

import json
import os
import re
import sys
from typing import Any, Dict, List
import numpy as np

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath("."))

from src.discover_intents import TAXONOMY_PATTERNS
from src.escalation_policy import extract_decision_signals, make_routing_decision
from src.retrieve_resolutions import ResolutionRetriever
from src.train_classical_baseline import PRECEDENCE_ORDER, TAXONOMY_INTENTS
from src.train_escalation_model import derive_escalation_label

CLEAN_DATA_PATH = "data/processed/amazonhelp_conversations_clean.csv"
KB_FALLBACK_PATH = "data/processed/historical_knowledge_base.jsonl"
GOLDEN_SET_PATH = "data/processed/golden_evaluation_set.jsonl"
CALIBRATION_OUTPUT_PATH = "data/analysis/escalation_threshold_calibration.json"


def load_quarantined_validation_pool(
    sample_size_per_intent: int = 50,
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Sample a stratified validation pool strictly excluding Golden Set IDs."""
    with open(GOLDEN_SET_PATH, "r", encoding="utf-8") as f:
        golden_ids = {json.loads(line)["conversation_id"] for line in f if line.strip()}

    rows = []
    if os.path.exists(CLEAN_DATA_PATH):
        import pandas as pd

        df_clean = pd.read_csv(CLEAN_DATA_PATH)
        df_pool = df_clean[~df_clean["conversation_id"].isin(golden_ids)]
        for _, r in df_pool.iterrows():
            rows.append({
                "conversation_id": str(r["conversation_id"]),
                "customer_message": str(r.get("customer_message", "")),
                "turn_count": int(r.get("turn_count", 2)),
                "resolution_status": str(r.get("resolution_status", "")),
            })
    elif os.path.exists(KB_FALLBACK_PATH):
        with open(KB_FALLBACK_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r["conversation_id"] not in golden_ids:
                        rows.append({
                            "conversation_id": str(r["conversation_id"]),
                            "customer_message": str(r.get("customer_problem", "")),
                            "turn_count": int(r.get("turn_count", 2)),
                            "resolution_status": str(r.get("resolution_status", "")),
                        })
    else:
        raise FileNotFoundError("No quarantined validation source found.")

    overlap = {r["conversation_id"] for r in rows}.intersection(golden_ids)
    assert len(overlap) == 0, f"FATAL: Golden set leakage detected ({len(overlap)} IDs)."

    compiled = {k: re.compile(v, re.I) for k, v in TAXONOMY_PATTERNS.items()}
    by_intent: Dict[str, List[Dict[str, Any]]] = {i: [] for i in TAXONOMY_INTENTS}

    for r in rows:
        msg = r["customer_message"].strip()
        hits = [k for k, p in compiled.items() if p.search(msg)]
        if not hits:
            continue
        intent = hits[0] if len(hits) == 1 else next((p for p in PRECEDENCE_ORDER if p in hits), hits[0])
        lbl = derive_escalation_label(msg, intent, r["turn_count"], r["resolution_status"])
        by_intent[intent].append({
            "conversation_id": r["conversation_id"],
            "customer_message": msg,
            "ground_truth_intent": intent,
            "turn_count": r["turn_count"],
            "ground_truth_decision": "ESCALATE" if lbl == 1 else "AUTO_HANDLE",
        })

    rng = np.random.default_rng(random_state)
    validation_records: List[Dict[str, Any]] = []
    for intent in TAXONOMY_INTENTS:
        pool = by_intent[intent]
        if not pool:
            continue
        take = min(sample_size_per_intent, len(pool))
        indices = rng.choice(len(pool), size=take, replace=False)
        for idx in indices:
            validation_records.append(pool[int(idx)])

    print(f"Sampled {len(validation_records)} quarantined validation records across {len(TAXONOMY_INTENTS)} intents.")
    return validation_records


def extract_validation_signals(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract measurable Core ML signals for validation records."""
    retriever = ResolutionRetriever()
    enriched = []
    for rec in records:
        signals = extract_decision_signals(
            text=rec["customer_message"],
            top_k=5,
            evidence_sim_threshold=0.18,
            retriever=retriever,
        )
        rec_copy = rec.copy()
        rec_copy["signals"] = signals
        enriched.append(rec_copy)
    return enriched


def evaluate_threshold_configuration(
    records: List[Dict[str, Any]],
    thresholds: Dict[str, float],
) -> Dict[str, Any]:
    tp_auto = fp_auto = tp_esc = fp_esc = 0
    ev_sim = thresholds["evidence_similarity_threshold"]

    for rec in records:
        gt = rec["ground_truth_decision"]
        sig = rec["signals"].copy()
        sig["evidence_count"] = sum(
            1
            for c in sig["retrieved_cases"]
            if c.get("similarity_score", 0.0) >= ev_sim and c.get("intent") == sig["predicted_intent"]
        )
        res = make_routing_decision(
            text=rec["customer_message"],
            thresholds=thresholds,
            signals=sig,
        )
        pred = res["decision"]
        if pred == "AUTO_HANDLE" and gt == "AUTO_HANDLE":
            tp_auto += 1
        elif pred == "AUTO_HANDLE" and gt == "ESCALATE":
            fp_auto += 1
        elif pred == "ESCALATE" and gt == "ESCALATE":
            tp_esc += 1
        else:
            fp_esc += 1

    total = len(records)
    total_pred_auto = tp_auto + fp_auto
    total_pred_esc = tp_esc + fp_esc
    total_true_auto = tp_auto + fp_esc
    total_true_esc = tp_esc + fp_auto

    return {
        "thresholds": thresholds,
        "accuracy": round((tp_auto + tp_esc) / total, 4) if total else 0.0,
        "automation_rate": round(total_pred_auto / total, 4) if total else 0.0,
        "auto_handle_precision": round(tp_auto / total_pred_auto, 4) if total_pred_auto else 0.0,
        "auto_handle_recall": round(tp_auto / total_true_auto, 4) if total_true_auto else 0.0,
        "escalation_precision": round(tp_esc / total_pred_esc, 4) if total_pred_esc else 0.0,
        "escalation_recall": round(tp_esc / total_true_esc, 4) if total_true_esc else 0.0,
        "false_auto_handle_count": fp_auto,
        "false_auto_handle_rate": round(fp_auto / total_pred_auto, 4) if total_pred_auto else 0.0,
        "confusion_matrix": {
            "true_auto_handle": tp_auto,
            "false_auto_handle": fp_auto,
            "true_escalate": tp_esc,
            "false_escalate": fp_esc,
        },
    }


def run_grid_calibration(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    conf_grid = [0.40, 0.45, 0.50]
    margin_grid = [0.05, 0.08, 0.12]
    retrieval_grid = [0.15, 0.18, 0.22]
    esc_prob_grid = [0.55, 0.62, 0.70]

    all_results = []
    for conf in conf_grid:
        for margin in margin_grid:
            for sim in retrieval_grid:
                for esc_p in esc_prob_grid:
                    t = {
                        "min_intent_confidence": conf,
                        "min_intent_margin": margin,
                        "min_retrieval_score": sim,
                        "min_evidence_count": 1,
                        "evidence_similarity_threshold": sim,
                        "max_escalation_probability": esc_p,
                    }
                    all_results.append(evaluate_threshold_configuration(records, t))

    valid_candidates = [
        r
        for r in all_results
        if r["auto_handle_precision"] >= 0.85 and r["escalation_recall"] >= 0.80
    ]
    if valid_candidates:
        best_cfg = max(valid_candidates, key=lambda x: (x["accuracy"], x["automation_rate"]))
    else:
        best_cfg = max(all_results, key=lambda x: (x["accuracy"], x["auto_handle_precision"]))

    t = best_cfg["thresholds"]
    print("\nSELECTED CORE ML TRUSTWORTHY OPERATING THRESHOLDS:")
    for k, v in t.items():
        print(f"  {k:<32} : {v}")
    print(
        f"  Val Accuracy: {best_cfg['accuracy']*100:.2f}% | "
        f"Auto Prec: {best_cfg['auto_handle_precision']*100:.2f}% | "
        f"Esc Recall: {best_cfg['escalation_recall']*100:.2f}% | "
        f"Auto Rate: {best_cfg['automation_rate']*100:.2f}%"
    )

    tradeoff_curve = sorted(all_results, key=lambda x: x["automation_rate"])
    output_payload = {
        "milestone": "Core ML Escalation Threshold Calibration",
        "objective": "Trustworthy Automation Threshold Calibration",
        "validation_sample_count": len(records),
        "selected_trustworthy_thresholds": t,
        "validation_performance": {
            "accuracy": best_cfg["accuracy"],
            "automation_rate": best_cfg["automation_rate"],
            "auto_handle_precision": best_cfg["auto_handle_precision"],
            "auto_handle_recall": best_cfg["auto_handle_recall"],
            "escalation_precision": best_cfg["escalation_precision"],
            "escalation_recall": best_cfg["escalation_recall"],
            "false_auto_handle_count": best_cfg["false_auto_handle_count"],
            "false_auto_handle_rate": best_cfg["false_auto_handle_rate"],
            "confusion_matrix": best_cfg["confusion_matrix"],
        },
        "sample_tradeoff_grid": [
            {
                "automation_rate": r["automation_rate"],
                "auto_handle_precision": r["auto_handle_precision"],
                "escalation_recall": r["escalation_recall"],
                "thresholds": r["thresholds"],
            }
            for r in tradeoff_curve[::10]
        ],
    }

    os.makedirs(os.path.dirname(CALIBRATION_OUTPUT_PATH), exist_ok=True)
    with open(CALIBRATION_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)
    print(f"[SUCCESS] Saved calibration to {CALIBRATION_OUTPUT_PATH}")
    return output_payload


def main():
    validation_records = load_quarantined_validation_pool(sample_size_per_intent=50)
    enriched_records = extract_validation_signals(validation_records)
    run_grid_calibration(enriched_records)


if __name__ == "__main__":
    main()
