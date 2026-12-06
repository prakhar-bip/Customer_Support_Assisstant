"""
Core ML Retrieval Quality Evaluation on Golden Benchmark
--------------------------------------------------------
Evaluates the Core ML Hybrid TF-IDF + LSA retrieval system blindly against
the 200 quarantined cases in data/processed/golden_evaluation_set.jsonl.
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List
import numpy as np
import pandas as pd

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath("."))

from src.retrieve_resolutions import DEFAULT_INDEX_PATH, DEFAULT_METADATA_PATH, ResolutionRetriever


def evaluate_retrieval(
    golden_jsonl_path: str = "data/processed/golden_evaluation_set.jsonl",
    index_path: str = DEFAULT_INDEX_PATH,
    metadata_path: str = DEFAULT_METADATA_PATH,
    output_metrics_path: str = "data/analysis/retrieval_evaluation_metrics.json",
    top_k: int = 5,
) -> Dict[str, Any]:
    print("=" * 80)
    print("CORE ML HISTORICAL RETRIEVAL EVALUATION ON GOLDEN SET")
    print("=" * 80)

    t0 = time.time()
    retriever = ResolutionRetriever(index_path=index_path, metadata_path=metadata_path)
    print(f"Loaded {retriever.total_vectors:,} historical cases in {time.time() - t0:.2f}s.")

    with open(golden_jsonl_path, "r", encoding="utf-8") as f:
        golden_samples = [json.loads(line) for line in f if line.strip()]
    total_queries = len(golden_samples)
    print(f"Loaded {total_queries} quarantined golden evaluation samples.")

    eval_records: List[Dict[str, Any]] = []
    latencies: List[float] = []
    hit_1_list, hit_3_list, hit_5_list = [], [], []
    reciprocal_ranks, ap_5_list = [], []
    top1_similarities, top5_mean_similarities = [], []

    for sample in golden_samples:
        query = sample["customer_message"]
        gt_intent = sample["intent"]
        gt_action = sample.get("expected_action", "")
        difficulty = sample.get("difficulty", "medium")
        conv_id = sample["conversation_id"]

        q_start = time.perf_counter()
        retrieved = retriever.retrieve(query=query, top_k=top_k)
        latencies.append(time.perf_counter() - q_start)

        intent_matches = [res["intent"] == gt_intent for res in retrieved]
        sims = [res["similarity_score"] for res in retrieved]

        hit_1 = intent_matches[0] if intent_matches else False
        hit_3 = any(intent_matches[:3]) if intent_matches else False
        hit_5 = any(intent_matches[:5]) if intent_matches else False

        rr = next((1.0 / (rank_idx + 1) for rank_idx, match in enumerate(intent_matches) if match), 0.0)

        num_relevant = sum(intent_matches)
        if num_relevant > 0:
            precisions = []
            running_rel = 0
            for rank_idx, match in enumerate(intent_matches, start=1):
                if match:
                    running_rel += 1
                    precisions.append(running_rel / rank_idx)
            ap_5 = sum(precisions) / num_relevant
        else:
            ap_5 = 0.0

        hit_1_list.append(1 if hit_1 else 0)
        hit_3_list.append(1 if hit_3 else 0)
        hit_5_list.append(1 if hit_5 else 0)
        reciprocal_ranks.append(rr)
        ap_5_list.append(ap_5)
        top1_similarities.append(sims[0] if sims else 0.0)
        top5_mean_similarities.append(float(np.mean(sims)) if sims else 0.0)

        eval_records.append({
            "golden_conv_id": conv_id,
            "query": query,
            "ground_truth_intent": gt_intent,
            "expected_action": gt_action,
            "difficulty": difficulty,
            "hit_1": hit_1,
            "hit_3": hit_3,
            "hit_5": hit_5,
            "reciprocal_rank": round(rr, 4),
            "ap_5": round(ap_5, 4),
            "top1_similarity": round(sims[0], 4) if sims else 0.0,
            "top5_mean_similarity": round(float(np.mean(sims)), 4) if sims else 0.0,
            "retrieved_cases": retrieved,
        })

    macro_hit_1 = float(np.mean(hit_1_list))
    macro_hit_3 = float(np.mean(hit_3_list))
    macro_hit_5 = float(np.mean(hit_5_list))
    mrr = float(np.mean(reciprocal_ranks))
    map_5 = float(np.mean(ap_5_list))
    mean_top1_sim = float(np.mean(top1_similarities))
    mean_top5_sim = float(np.mean(top5_mean_similarities))
    avg_latency_ms = float(np.mean(latencies)) * 1000

    print(f"\n--- GLOBAL RETRIEVAL METRICS (N = {total_queries}) ---")
    print(f"  Top-1 Intent Hit Rate (Precision@1): {macro_hit_1:.2%}")
    print(f"  Top-3 Intent Hit Rate (Hit@3):        {macro_hit_3:.2%}")
    print(f"  Top-5 Intent Hit Rate (Hit@5):        {macro_hit_5:.2%}")
    print(f"  Mean Reciprocal Rank (MRR):           {mrr:.4f}")
    print(f"  Mean Average Precision @ 5 (MAP@5):   {map_5:.4f}")
    print(f"  Mean Top-1 Cosine Similarity:         {mean_top1_sim:.4f}")
    print(f"  Average Query Latency:                {avg_latency_ms:.2f} ms")

    df_eval = pd.DataFrame(eval_records)
    difficulty_metrics = {}
    for diff in ["easy", "medium", "hard"]:
        sub = df_eval[df_eval["difficulty"] == diff]
        if len(sub) > 0:
            difficulty_metrics[diff] = {
                "count": int(len(sub)),
                "hit_1": round(float(sub["hit_1"].mean()), 4),
                "hit_3": round(float(sub["hit_3"].mean()), 4),
                "hit_5": round(float(sub["hit_5"].mean()), 4),
                "mrr": round(float(sub["reciprocal_rank"].mean()), 4),
                "mean_top1_similarity": round(float(sub["top1_similarity"].mean()), 4),
            }

    intent_metrics = {}
    for intent_code, sub in df_eval.groupby("ground_truth_intent"):
        intent_metrics[str(intent_code)] = {
            "count": int(len(sub)),
            "hit_1": round(float(sub["hit_1"].mean()), 4),
            "hit_3": round(float(sub["hit_3"].mean()), 4),
            "hit_5": round(float(sub["hit_5"].mean()), 4),
            "mrr": round(float(sub["reciprocal_rank"].mean()), 4),
            "mean_top1_similarity": round(float(sub["top1_similarity"].mean()), 4),
        }

    successful_cases = sorted(
        [r for r in eval_records if r["hit_1"] and len(r["retrieved_cases"][0]["brand_response"]) >= 40],
        key=lambda x: x["top1_similarity"],
        reverse=True,
    )[:3]
    partially_useful_cases = sorted(
        [r for r in eval_records if r["hit_3"] and not r["hit_1"]],
        key=lambda x: x["top1_similarity"],
        reverse=True,
    )[:3]
    bad_cases = sorted(
        [r for r in eval_records if not r["hit_3"]],
        key=lambda x: x["top1_similarity"],
    )[:3]

    report = {
        "milestone": "Core ML Historical Resolution Retrieval",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "retrieval_engine": "Hybrid Word+Char TF-IDF + TruncatedSVD LSA Cosine Index",
        "total_queries": total_queries,
        "knowledge_base_size": retriever.total_vectors,
        "global_metrics": {
            "hit_at_1": round(macro_hit_1, 4),
            "hit_at_3": round(macro_hit_3, 4),
            "hit_at_5": round(macro_hit_5, 4),
            "mean_reciprocal_rank_mrr": round(mrr, 4),
            "mean_average_precision_map5": round(map_5, 4),
            "mean_top1_similarity": round(mean_top1_sim, 4),
            "mean_top5_similarity": round(mean_top5_sim, 4),
            "average_query_latency_ms": round(avg_latency_ms, 2),
        },
        "difficulty_breakdown": difficulty_metrics,
        "intent_breakdown": intent_metrics,
        "case_studies": {
            "successful_retrievals": successful_cases,
            "partially_useful_retrievals": partially_useful_cases,
            "bad_retrievals": bad_cases,
        },
    }

    os.makedirs(os.path.dirname(output_metrics_path), exist_ok=True)
    with open(output_metrics_path, "w", encoding="utf-8") as f_out:
        json.dump(report, f_out, indent=2, ensure_ascii=False)
    print(f"Saved evaluation metrics to: {output_metrics_path}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Core ML Historical Retrieval Engine")
    parser.add_argument("--golden_jsonl", default="data/processed/golden_evaluation_set.jsonl")
    parser.add_argument("--index_path", default=DEFAULT_INDEX_PATH)
    parser.add_argument("--metadata", default=DEFAULT_METADATA_PATH)
    parser.add_argument("--output_metrics", default="data/analysis/retrieval_evaluation_metrics.json")
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()
    evaluate_retrieval(
        golden_jsonl_path=args.golden_jsonl,
        index_path=args.index_path,
        metadata_path=args.metadata,
        output_metrics_path=args.output_metrics,
        top_k=args.top_k,
    )
