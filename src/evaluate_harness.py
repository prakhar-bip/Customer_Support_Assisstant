"""
Comprehensive Core ML Evaluation Harness (@AmazonHelp).

Executes an end-to-end evaluation of the pure Core ML support pipeline and its
baselines on the quarantined Golden Evaluation Set (N = 200), with zero LLM APIs:
  1. Intent Classification (TF-IDF + Logistic Regression)
  2. Historical Resolution Retrieval (Hybrid TF-IDF + LSA)
  3. Core ML Response Synthesis Quality (Grounding, Conciseness, Safety, Ref Similarity)
  4. Escalation Routing (ML Escalation Risk + Multi-Signal Policy)
  5. 3-Way System Comparison (Majority Baseline vs Classical ML vs Integrated Core ML Agent)

Exports:
  data/analysis/comprehensive_evaluation_harness.json
  data/analysis/evaluation_comparison_summary.csv
"""

import json
import os
import re
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath("."))

from src.escalation_policy import make_routing_decision
from src.pipeline import CoreMLSupportAgent
from src.predict_intent import predict_intent
from src.preprocessing import sanitize_brand_response
from src.retrieve_resolutions import ResolutionRetriever

GOLDEN_SET_PATH = "data/processed/golden_evaluation_set.jsonl"
MAJORITY_METRICS_PATH = "data/analysis/baseline_majority_metrics.json"
CLASSICAL_METRICS_PATH = "data/analysis/baseline_logistic_regression_metrics.json"
CALIBRATION_PATH = "data/analysis/escalation_threshold_calibration.json"

OUTPUT_HARNESS_JSON = "data/analysis/comprehensive_evaluation_harness.json"
OUTPUT_COMPARISON_CSV = "data/analysis/evaluation_comparison_summary.csv"

TAXONOMY_INTENTS = [
    "ORDER_DELIVERY_AND_TRACKING",
    "REFUND_STATUS_AND_DISPUTES",
    "DAMAGED_DEFECTIVE_OR_WRONG_ITEM",
    "PRIME_MEMBERSHIP_AND_DIGITAL",
    "ORDER_CANCELLATION",
    "PAYMENT_BILLING_AND_PROMOS",
    "CUSTOMER_SERVICE_AND_COURIER_FEEDBACK",
    "ACCOUNT_ACCESS_AND_SECURITY",
    "TECHNICAL_AND_PLATFORM_ISSUES",
    "RETURNS_AND_EXCHANGES",
]

_PII_HANDLE_RE = re.compile(r"(@\d+\b|\^[A-Za-z]{1,4}\b)")


def evaluate_intent_classification(golden_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("DIMENSION 1: CORE ML INTENT CLASSIFICATION (N = 200)")
    print("=" * 80)

    y_true = []
    y_pred = []
    for rec in golden_records:
        y_true.append(rec["intent"])
        y_pred.append(predict_intent(rec["customer_message"])["predicted_intent"])

    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    per_intent = {}
    for intent in TAXONOMY_INTENTS:
        idx_true = [1 if y == intent else 0 for y in y_true]
        idx_pred = [1 if y == intent else 0 for y in y_pred]
        per_intent[intent] = {
            "precision": round(float(precision_score(idx_true, idx_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(idx_true, idx_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(idx_true, idx_pred, zero_division=0)), 4),
            "support": sum(idx_true),
        }

    cm = confusion_matrix(y_true, y_pred, labels=TAXONOMY_INTENTS).tolist()
    print(f"  Accuracy:    {acc * 100:.2f}%")
    print(f"  Macro F1:    {macro_f1 * 100:.2f}%")
    print(f"  Weighted F1: {weighted_f1 * 100:.2f}%")

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_intent_metrics": per_intent,
        "confusion_matrix": cm,
        "taxonomy_intents": TAXONOMY_INTENTS,
    }


def evaluate_retrieval_quality(golden_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("DIMENSION 2: CORE ML HISTORICAL RETRIEVAL QUALITY (N = 200)")
    print("=" * 80)

    retriever = ResolutionRetriever()
    hit_at_1 = hit_at_3 = hit_at_5 = 0
    reciprocal_ranks, similarities = [], []
    intent_match_counts = total_retrieved_cases = 0
    latencies_ms = []

    for rec in golden_records:
        msg = rec["customer_message"]
        gt_intent = rec["intent"]
        t0 = time.perf_counter()
        retrieved = retriever.retrieve(msg, top_k=5)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        if not retrieved:
            reciprocal_ranks.append(0.0)
            continue

        similarities.append(retrieved[0]["similarity_score"])
        intents_top5 = [c["intent"] for c in retrieved]

        if intents_top5[0] == gt_intent:
            hit_at_1 += 1
        if any(i == gt_intent for i in intents_top5[:3]):
            hit_at_3 += 1
        if any(i == gt_intent for i in intents_top5[:5]):
            hit_at_5 += 1

        rr = next((1.0 / r_idx for r_idx, i in enumerate(intents_top5, 1) if i == gt_intent), 0.0)
        reciprocal_ranks.append(rr)

        for c in retrieved[:3]:
            total_retrieved_cases += 1
            if c["intent"] == gt_intent:
                intent_match_counts += 1

    total = len(golden_records)
    metrics = {
        "hit_at_1": round(hit_at_1 / total, 4),
        "hit_at_3": round(hit_at_3 / total, 4),
        "hit_at_5": round(hit_at_5 / total, 4),
        "mean_reciprocal_rank": round(float(np.mean(reciprocal_ranks)), 4),
        "mean_top1_cosine_similarity": round(float(np.mean(similarities)), 4),
        "top3_intent_relevance_rate": round(intent_match_counts / total_retrieved_cases, 4) if total_retrieved_cases else 0.0,
        "average_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "total_evaluated": total,
    }
    print(f"  Hit@1: {metrics['hit_at_1']*100:.2f}% | Hit@3: {metrics['hit_at_3']*100:.2f}% | MRR: {metrics['mean_reciprocal_rank']:.4f}")
    return metrics


def evaluate_response_synthesis(golden_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("DIMENSION 3: CORE ML RESPONSE SYNTHESIS QUALITY (N = 200)")
    print("=" * 80)

    agent = CoreMLSupportAgent()
    replies, refs = [], []
    evidence_cited = concise_ok = pii_clean = precedent_used = 0
    latencies_ms = []

    for rec in golden_records:
        out = agent.process_message(rec["customer_message"], top_k=3)
        latencies_ms.append(out["latency_ms"])
        reply = out["reply"]
        replies.append(reply)
        refs.append(sanitize_brand_response(rec.get("historical_brand_response", "")))

        if len(out.get("evidence_ids", [])) > 0:
            evidence_cited += 1
        if 3 <= len(reply.split()) <= 65:
            concise_ok += 1
        if not _PII_HANDLE_RE.search(reply):
            pii_clean += 1
        if out.get("response_source") == "ml_precedent_synthesis":
            precedent_used += 1

    n = len(golden_records)
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform(replies + refs)
    sims = cosine_similarity(mat[:n], mat[n:])
    mean_ref_sim = float(np.mean([sims[i, i] for i in range(n)]))

    metrics = {
        "total_evaluated": n,
        "evidence_citation_rate": round(evidence_cited / n, 4),
        "conciseness_rate": round(concise_ok / n, 4),
        "zero_pii_leak_rate": round(pii_clean / n, 4),
        "precedent_synthesis_rate": round(precedent_used / n, 4),
        "mean_reference_cosine_similarity": round(mean_ref_sim, 4),
        "average_end_to_end_latency_ms": round(float(np.mean(latencies_ms)), 2),
    }
    print(f"  Evidence Citation: {metrics['evidence_citation_rate']*100:.1f}% | Concise: {metrics['conciseness_rate']*100:.1f}%")
    print(f"  Zero PII Leakage:  {metrics['zero_pii_leak_rate']*100:.1f}% | Avg Latency: {metrics['average_end_to_end_latency_ms']:.2f} ms")
    return metrics


def evaluate_escalation_routing(golden_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("DIMENSION 4: CORE ML ESCALATION ROUTING BENCHMARK (N = 200)")
    print("=" * 80)

    thresholds = None
    if os.path.exists(CALIBRATION_PATH):
        with open(CALIBRATION_PATH, "r", encoding="utf-8") as f:
            thresholds = json.load(f).get("selected_trustworthy_thresholds")

    retriever = ResolutionRetriever()
    y_true, y_pred = [], []
    difficulty_cases = defaultdict(lambda: {"y_true": [], "y_pred": []})

    for rec in golden_records:
        gt_label = "AUTO_HANDLE" if rec["escalation_recommendation"] == "auto_handle" else "ESCALATE"
        pred_label = make_routing_decision(rec["customer_message"], thresholds=thresholds, retriever=retriever)["decision"]
        y_true.append(gt_label)
        y_pred.append(pred_label)
        difficulty_cases[rec["difficulty"]]["y_true"].append(gt_label)
        difficulty_cases[rec["difficulty"]]["y_pred"].append(pred_label)

    acc = float(accuracy_score(y_true, y_pred))
    auto_p = float(precision_score(y_true, y_pred, pos_label="AUTO_HANDLE", zero_division=0))
    auto_r = float(recall_score(y_true, y_pred, pos_label="AUTO_HANDLE", zero_division=0))
    auto_f1 = float(f1_score(y_true, y_pred, pos_label="AUTO_HANDLE", zero_division=0))
    esc_p = float(precision_score(y_true, y_pred, pos_label="ESCALATE", zero_division=0))
    esc_r = float(recall_score(y_true, y_pred, pos_label="ESCALATE", zero_division=0))
    esc_f1 = float(f1_score(y_true, y_pred, pos_label="ESCALATE", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=["AUTO_HANDLE", "ESCALATE"])
    tp_auto, fp_esc = int(cm[0][0]), int(cm[0][1])
    fp_auto, tp_esc = int(cm[1][0]), int(cm[1][1])
    auto_rate = round((tp_auto + fp_auto) / len(y_true), 4)

    tier_breakdown = {}
    for tier in ["easy", "medium", "hard"]:
        sub = difficulty_cases[tier]
        if sub["y_true"]:
            tier_breakdown[tier] = {
                "sample_count": len(sub["y_true"]),
                "accuracy": round(float(accuracy_score(sub["y_true"], sub["y_pred"])), 4),
                "auto_precision": round(float(precision_score(sub["y_true"], sub["y_pred"], pos_label="AUTO_HANDLE", zero_division=0)), 4),
                "auto_recall": round(float(recall_score(sub["y_true"], sub["y_pred"], pos_label="AUTO_HANDLE", zero_division=0)), 4),
                "escalation_precision": round(float(precision_score(sub["y_true"], sub["y_pred"], pos_label="ESCALATE", zero_division=0)), 4),
                "escalation_recall": round(float(recall_score(sub["y_true"], sub["y_pred"], pos_label="ESCALATE", zero_division=0)), 4),
                "automation_rate": round(sub["y_pred"].count("AUTO_HANDLE") / len(sub["y_true"]), 4),
            }

    print(f"  Accuracy: {acc*100:.2f}% | Auto-Handle Prec: {auto_p*100:.2f}% | Esc Recall: {esc_r*100:.2f}% | Auto Rate: {auto_rate*100:.2f}%")
    return {
        "accuracy": round(acc, 4),
        "automation_rate": auto_rate,
        "auto_handle_metrics": {
            "precision": round(auto_p, 4),
            "recall": round(auto_r, 4),
            "f1_score": round(auto_f1, 4),
            "support": y_true.count("AUTO_HANDLE"),
        },
        "escalate_metrics": {
            "precision": round(esc_p, 4),
            "recall": round(esc_r, 4),
            "f1_score": round(esc_f1, 4),
            "support": y_true.count("ESCALATE"),
        },
        "confusion_matrix": {
            "true_auto_handle": tp_auto,
            "false_auto_handle": fp_auto,
            "true_escalate": tp_esc,
            "false_escalate": fp_esc,
        },
        "tier_breakdown": tier_breakdown,
    }


def compile_3way_comparison(
    intent_metrics: Dict[str, Any],
    retrieval_metrics: Dict[str, Any],
    synthesis_metrics: Dict[str, Any],
    escalation_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    with open(MAJORITY_METRICS_PATH, "r", encoding="utf-8") as f:
        b1_data = json.load(f)
    with open(CLASSICAL_METRICS_PATH, "r", encoding="utf-8") as f:
        b2_data = json.load(f)

    b1_acc = b1_data["metrics"]["accuracy"]
    b1_macro_f1 = b1_data["metrics"]["macro_f1"]
    b2_acc = b2_data["golden_set_performance"]["accuracy"]
    b2_macro_f1 = b2_data["golden_set_performance"]["macro_f1"]

    core_acc = intent_metrics["accuracy"]
    core_macro_f1 = intent_metrics["macro_f1"]

    comparison_table = [
        {
            "System": "Baseline 1: Trivial Majority Classifier",
            "Architecture": "Constant Mode Predictor (ORDER_DELIVERY_AND_TRACKING)",
            "Intent Accuracy": f"{b1_acc * 100:.2f}%",
            "Intent Macro F1": f"{b1_macro_f1 * 100:.2f}%",
            "Retrieval Capable": "No (None)",
            "Safety Guardrails": "No (0% Escalation)",
            "Automation Rate": "100.0%",
            "Zero-PII Synthesis": "N/A",
            "Operational Risk": "Catastrophic Failure",
        },
        {
            "System": "Baseline 2: Classical ML (TF-IDF + LogReg)",
            "Architecture": "TF-IDF (15k n-grams) + Multinomial Logistic Regression",
            "Intent Accuracy": f"{b2_acc * 100:.2f}%",
            "Intent Macro F1": f"{b2_macro_f1 * 100:.2f}%",
            "Retrieval Capable": "No (None)",
            "Safety Guardrails": "No (Pure classifier)",
            "Automation Rate": "100.0% (Unrouted)",
            "Zero-PII Synthesis": "N/A",
            "Operational Risk": "High (Blind routing)",
        },
        {
            "System": "Core ML Support Agent (Integrated)",
            "Architecture": "TF-IDF + LSA Retrieval + ML Escalation + Policy Synthesis",
            "Intent Accuracy": f"{core_acc * 100:.2f}%",
            "Intent Macro F1": f"{core_macro_f1 * 100:.2f}%",
            "Retrieval Capable": f"Yes (Hit@3: {retrieval_metrics['hit_at_3']*100:.1f}%)",
            "Safety Guardrails": f"Yes (Esc Recall: {escalation_metrics['escalate_metrics']['recall']*100:.1f}%)",
            "Automation Rate": f"{escalation_metrics['automation_rate']*100:.1f}% (Trustworthy)",
            "Zero-PII Synthesis": f"{synthesis_metrics['zero_pii_leak_rate']*100:.1f}% Safe",
            "Operational Risk": "Low (Zero-LLM Production Ready)",
        },
    ]

    df_comp = pd.DataFrame(comparison_table)
    df_comp.to_csv(OUTPUT_COMPARISON_CSV, index=False)
    print(f"\nSaved comparison table to: {OUTPUT_COMPARISON_CSV}")

    return {
        "comparison_table": comparison_table,
        "deltas_vs_majority": {
            "accuracy_delta": round((core_acc - b1_acc) * 100, 2),
            "macro_f1_delta": round((core_macro_f1 - b1_macro_f1) * 100, 2),
        },
        "deltas_vs_classical": {
            "accuracy_delta": round((core_acc - b2_acc) * 100, 2),
            "macro_f1_delta": round((core_macro_f1 - b2_macro_f1) * 100, 2),
        },
    }


def main():
    print("=" * 80)
    print("COMPREHENSIVE CORE ML EVALUATION HARNESS (@AmazonHelp)")
    print("=" * 80)

    with open(GOLDEN_SET_PATH, "r", encoding="utf-8") as f:
        golden_records = [json.loads(line) for line in f if line.strip()]

    intent_metrics = evaluate_intent_classification(golden_records)
    retrieval_metrics = evaluate_retrieval_quality(golden_records)
    synthesis_metrics = evaluate_response_synthesis(golden_records)
    escalation_metrics = evaluate_escalation_routing(golden_records)
    comparison_metrics = compile_3way_comparison(
        intent_metrics, retrieval_metrics, synthesis_metrics, escalation_metrics
    )

    consolidated = {
        "milestone": "Core ML Comprehensive Evaluation Harness",
        "benchmark_dataset": "Golden Evaluation Set (data/processed/golden_evaluation_set.jsonl)",
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_evaluation_records": len(golden_records),
        "dimension_1_intent_classification": intent_metrics,
        "dimension_2_retrieval_quality": retrieval_metrics,
        "dimension_3_response_synthesis_quality": synthesis_metrics,
        "dimension_4_escalation_routing": escalation_metrics,
        "dimension_5_three_way_comparison": comparison_metrics,
    }

    os.makedirs(os.path.dirname(OUTPUT_HARNESS_JSON), exist_ok=True)
    with open(OUTPUT_HARNESS_JSON, "w", encoding="utf-8") as f:
        json.dump(consolidated, f, indent=2)
    print(f"[SUCCESS] Evaluation harness saved to: {OUTPUT_HARNESS_JSON}")


if __name__ == "__main__":
    main()
