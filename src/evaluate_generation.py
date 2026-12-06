"""
Core ML Response Synthesis Evaluation Suite (Zero LLMs)
-------------------------------------------------------
Evaluates the Core ML Retrieval-Grounded Response Synthesizer across the
quarantined Golden Evaluation Set (N = 200) using deterministic ML metrics:
  - Evidence Citation Rate
  - Conciseness Rate (<= 65 words)
  - Zero-PII / Twitter Handle / Agent Initials Leakage Rate
  - Historical Brand Response Cosine Similarity (TF-IDF)
  - End-to-End Synthesis Latency (ms)
"""

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath("."))

from src.generate_response import CoreMLResponseSynthesizer
from src.preprocessing import sanitize_brand_response

_HANDLE_OR_SIGNOFF_RE = re.compile(r"(@\d+\b|\^[A-Za-z]{1,4}\b)")


def evaluate_generation(
    golden_jsonl_path: str = "data/processed/golden_evaluation_set.jsonl",
    output_results_path: str = "data/analysis/generation_evaluation_results.json",
    sample_count: int = 200,
    top_k: int = 3,
) -> Dict[str, Any]:
    print("=" * 80)
    print("CORE ML RESPONSE SYNTHESIS EVALUATION (ZERO LLMS)")
    print("=" * 80)

    synthesizer = CoreMLResponseSynthesizer()

    with open(golden_jsonl_path, "r", encoding="utf-8") as f:
        test_cases = [json.loads(line) for line in f if line.strip()][:sample_count]

    results: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    synthesized_replies: List[str] = []
    reference_replies: List[str] = []

    for i, case in enumerate(test_cases, start=1):
        conv_id = case["conversation_id"]
        customer_msg = case["customer_message"]
        gt_intent = case["intent"]
        ref_reply = sanitize_brand_response(case.get("historical_brand_response", ""))

        t0 = time.perf_counter()
        gen_out = synthesizer.generate(customer_message=customer_msg, top_k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        reply = gen_out["reply"]
        evidence_ids = gen_out["evidence_ids"]
        retrieved = gen_out["retrieved_cases"]
        top_sim = retrieved[0]["similarity_score"] if retrieved else 0.0

        concise = 3 <= len(reply.split()) <= 65
        pii_clean = not bool(_HANDLE_OR_SIGNOFF_RE.search(reply))

        synthesized_replies.append(reply)
        reference_replies.append(ref_reply)

        results.append({
            "case_index": i,
            "conversation_id": conv_id,
            "customer_message": customer_msg,
            "ground_truth_intent": gt_intent,
            "predicted_intent": gen_out["predicted_intent"],
            "intent_correct": gen_out["predicted_intent"] == gt_intent,
            "top1_similarity": round(top_sim, 4),
            "synthesized_reply": reply,
            "reference_brand_response": ref_reply,
            "response_source": gen_out["response_source"],
            "rank_score": gen_out["rank_score"],
            "cited_evidence_ids": evidence_ids,
            "evidence_cited_count": len(evidence_ids),
            "is_concise": concise,
            "zero_pii_leak": pii_clean,
            "word_count": len(reply.split()),
            "latency_ms": round(elapsed_ms, 2),
        })

    # Compute TF-IDF Cosine Similarity vs Sanitized Ground Truth Brand Responses
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    tfidf_all = vec.fit_transform(synthesized_replies + reference_replies)
    n = len(results)
    sim_matrix = cosine_similarity(tfidf_all[:n], tfidf_all[n:])
    pairwise_sims = [float(sim_matrix[idx, idx]) for idx in range(n)]
    for idx, r in enumerate(results):
        r["reference_cosine_similarity"] = round(pairwise_sims[idx], 4)

    evidence_rate = sum(1 for r in results if r["evidence_cited_count"] > 0) / n
    concise_rate = sum(1 for r in results if r["is_concise"]) / n
    pii_clean_rate = sum(1 for r in results if r["zero_pii_leak"]) / n
    precedent_rate = sum(1 for r in results if r["response_source"] == "ml_precedent_synthesis") / n
    mean_ref_sim = float(np.mean(pairwise_sims))
    avg_latency_ms = float(np.mean(latencies_ms))

    summary = {
        "milestone": "Core ML Grounded Response Synthesis",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_test_samples": n,
        "synthesis_engine": synthesizer.backend,
        "retrieval_engine": "Hybrid Word+Char TF-IDF + TruncatedSVD LSA",
        "metrics": {
            "evidence_citation_rate": round(evidence_rate, 4),
            "conciseness_rate": round(concise_rate, 4),
            "zero_pii_leak_rate": round(pii_clean_rate, 4),
            "precedent_synthesis_rate": round(precedent_rate, 4),
            "mean_reference_cosine_similarity": round(mean_ref_sim, 4),
            "average_latency_ms": round(avg_latency_ms, 2),
        },
        "detailed_results": results,
    }

    os.makedirs(os.path.dirname(output_results_path), exist_ok=True)
    with open(output_results_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Evaluated {n} cases in {sum(latencies_ms)/1000:.2f}s (Avg {avg_latency_ms:.2f} ms/query)")
    print(f"  Evidence Citation Rate:        {evidence_rate:.2%}")
    print(f"  Conciseness Rate (<=65 words): {concise_rate:.2%}")
    print(f"  Zero PII/Handle Leak Rate:     {pii_clean_rate:.2%}")
    print(f"  Precedent Synthesis Rate:      {precedent_rate:.2%}")
    print(f"  Mean Ref Cosine Similarity:    {mean_ref_sim:.4f}")
    print(f"Saved results to: {output_results_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Core ML Grounded Response Synthesis")
    parser.add_argument("--golden_jsonl", default="data/processed/golden_evaluation_set.jsonl")
    parser.add_argument("--output_results", default="data/analysis/generation_evaluation_results.json")
    parser.add_argument("--sample_count", type=int, default=200)
    parser.add_argument("--top_k", type=int, default=3)
    args = parser.parse_args()
    evaluate_generation(
        golden_jsonl_path=args.golden_jsonl,
        output_results_path=args.output_results,
        sample_count=args.sample_count,
        top_k=args.top_k,
    )
