"""
Core ML Historical Knowledge Base & Vector Retrieval Index Builder
-----------------------------------------------------------------
Builds a lightweight, pure scikit-learn hybrid TF-IDF (word + char_wb n-grams)
+ TruncatedSVD (LSA) cosine retrieval index over 12,000 verified historical
@AmazonHelp customer support interactions.

Zero LLMs, zero PyTorch, and zero FAISS dependencies — designed for fast CPU
inference and lightweight deployment on Render and Vercel.
"""

import argparse
import json
import os
import sys
import time
import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath("."))

DEFAULT_CLEAN_CSV = "data/processed/amazonhelp_conversations_clean.csv"
DEFAULT_GOLDEN_JSONL = "data/processed/golden_evaluation_set.jsonl"
DEFAULT_INTENT_MODEL = "models/intent_tfidf_logistic_regression.joblib"
DEFAULT_INDEX_PATH = "models/retrieval_core_ml.joblib"
DEFAULT_METADATA_PATH = "data/processed/historical_knowledge_base.jsonl"
DEFAULT_SUMMARY_PATH = "data/analysis/knowledge_base_summary.json"


def format_dialogue_context(history_json_str: str) -> str:
    """Format full multi-turn conversation into readable dialogue context."""
    if not history_json_str or str(history_json_str).lower() == "nan":
        return ""
    try:
        turns = json.loads(history_json_str)
        formatted = []
        for t in turns:
            role = "Customer" if t.get("role") == "customer" else "Agent (@AmazonHelp)"
            turn_num = t.get("turn", len(formatted) + 1)
            text = t.get("text", "").strip()
            formatted.append(f"Turn {turn_num} [{role}]: {text}")
        return "\n".join(formatted)
    except Exception:
        return ""


def _load_or_build_metadata(
    clean_csv_path: str,
    golden_ids: set[str],
    intent_model_path: str,
    output_metadata_path: str,
    samples_per_class: int,
) -> tuple[list[dict], dict[str, int]]:
    """Load existing quarantined KB metadata or curate from clean CSV if available."""
    if os.path.exists(clean_csv_path):
        import pandas as pd

        print(f"\n[2/5] Curating KB records from clean corpus: {clean_csv_path}")
        df = pd.read_csv(clean_csv_path)
        resolved_mask = df["resolution_status"].isin(
            ["resolved_guidance_provided", "resolved_customer_confirmed"]
        )
        quarantine_mask = ~df["conversation_id"].isin(golden_ids)
        length_mask = (
            (df["customer_message"].str.len().fillna(0) >= 15)
            & (df["brand_response"].str.len().fillna(0) >= 20)
        )
        df_eligible = df[resolved_mask & quarantine_mask & length_mask].copy().reset_index(drop=True)
        overlap = set(df_eligible["conversation_id"]).intersection(golden_ids)
        assert len(overlap) == 0, f"FATAL: {len(overlap)} golden set IDs leaked into KB!"

        if not os.path.exists(intent_model_path):
            raise FileNotFoundError(f"Intent model not found: {intent_model_path}")
        intent_clf = joblib.load(intent_model_path)
        df_eligible["predicted_intent"] = intent_clf.predict(df_eligible["customer_message"])
        probs = intent_clf.predict_proba(df_eligible["customer_message"])
        df_eligible["intent_confidence"] = probs.max(axis=1)

        kb_partitions = []
        class_distribution: dict[str, int] = {}
        for intent_code, group in df_eligible.groupby("predicted_intent"):
            selected = group.sort_values("intent_confidence", ascending=False).head(samples_per_class)
            kb_partitions.append(selected)
            class_distribution[str(intent_code)] = len(selected)

        df_kb = pd.concat(kb_partitions, ignore_index=True)
        df_kb["relevant_conversation_context"] = df_kb["conversation_history_json"].apply(format_dialogue_context)

        records: list[dict] = []
        os.makedirs(os.path.dirname(output_metadata_path), exist_ok=True)
        with open(output_metadata_path, "w", encoding="utf-8") as f_out:
            for idx, row in df_kb.iterrows():
                rec = {
                    "kb_id": int(idx),
                    "conversation_id": str(row["conversation_id"]),
                    "customer_problem": str(row["customer_message"]),
                    "relevant_conversation_context": str(row["relevant_conversation_context"]),
                    "brand_response": str(row["brand_response"]),
                    "intent": str(row["predicted_intent"]),
                    "intent_confidence": round(float(row["intent_confidence"]), 4),
                    "resolution_status": str(row["resolution_status"]),
                    "timestamp": str(row.get("timestamp", "")),
                    "turn_count": int(row.get("turn_count", 2)),
                    "has_url": bool(row.get("has_url", False)),
                }
                records.append(rec)
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return records, class_distribution

    if not os.path.exists(output_metadata_path):
        raise FileNotFoundError(
            f"Neither clean CSV ({clean_csv_path}) nor metadata JSONL ({output_metadata_path}) exists."
        )

    print(f"\n[2/5] Loading existing quarantined KB metadata from: {output_metadata_path}")
    records = []
    class_distribution = {}
    with open(output_metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                records.append(rec)
                intent = rec.get("intent", "UNKNOWN")
                class_distribution[intent] = class_distribution.get(intent, 0) + 1

    overlap = {r["conversation_id"] for r in records}.intersection(golden_ids)
    assert len(overlap) == 0, f"FATAL: {len(overlap)} golden set IDs leaked into KB!"
    print(f"  -> Loaded {len(records):,} KB records (0 golden set overlap verified).")
    return records, class_distribution


def build_knowledge_base(
    clean_csv_path: str = DEFAULT_CLEAN_CSV,
    golden_jsonl_path: str = DEFAULT_GOLDEN_JSONL,
    intent_model_path: str = DEFAULT_INTENT_MODEL,
    output_index_path: str = DEFAULT_INDEX_PATH,
    output_metadata_path: str = DEFAULT_METADATA_PATH,
    output_summary_path: str = DEFAULT_SUMMARY_PATH,
    samples_per_class: int = 1200,
    lsa_components: int = 128,
    sparse_weight: float = 0.80,
):
    """Build and persist Core ML hybrid TF-IDF + LSA retrieval index."""
    print("=" * 80)
    print("CORE ML HISTORICAL KNOWLEDGE BASE & VECTOR INDEX BUILDER")
    print("=" * 80)
    start_time = time.time()

    if not os.path.exists(golden_jsonl_path):
        raise FileNotFoundError(f"Golden set not found: {golden_jsonl_path}")

    with open(golden_jsonl_path, "r", encoding="utf-8") as f:
        golden_ids = {json.loads(line)["conversation_id"] for line in f if line.strip()}
    print(f"\n[1/5] Quarantining {len(golden_ids)} Golden Evaluation Set IDs.")

    records, class_distribution = _load_or_build_metadata(
        clean_csv_path=clean_csv_path,
        golden_ids=golden_ids,
        intent_model_path=intent_model_path,
        output_metadata_path=output_metadata_path,
        samples_per_class=samples_per_class,
    )
    customer_texts = [r["customer_problem"] for r in records]
    total_kb_records = len(records)

    # Fit Hybrid Word + Char TF-IDF Vectorizer
    print(f"\n[3/5] Fitting Hybrid Word+Char TF-IDF Vectorizer on {total_kb_records:,} cases...")
    t_vec_start = time.time()
    vectorizer = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=15000,
                sublinear_tf=True,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=15000,
                sublinear_tf=True,
            ),
        ),
    ])
    kb_sparse = normalize(vectorizer.fit_transform(customer_texts)).astype(np.float32)
    print(f"  -> Sparse TF-IDF matrix shape: {kb_sparse.shape} ({time.time() - t_vec_start:.2f}s)")

    # Fit TruncatedSVD (Latent Semantic Analysis) for dense semantic smoothing
    print(f"\n[4/5] Fitting TruncatedSVD (LSA, n_components={lsa_components})...")
    t_svd_start = time.time()
    n_comp = min(lsa_components, max(2, kb_sparse.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    kb_dense = normalize(svd.fit_transform(kb_sparse)).astype(np.float16)
    svd_components = svd.components_.astype(np.float16)
    explained_var = float(np.sum(svd.explained_variance_ratio_))
    print(f"  -> Dense LSA matrix shape: {kb_dense.shape} | Explained variance: {explained_var:.4f} ({time.time() - t_svd_start:.2f}s)")

    # Persist Core ML index artifact
    print(f"\n[5/5] Persisting compressed Core ML retrieval index to {output_index_path}...")
    os.makedirs(os.path.dirname(output_index_path), exist_ok=True)
    artifact = {
        "architecture": "Hybrid Word+Char TF-IDF + TruncatedSVD LSA Cosine Index",
        "vectorizer": vectorizer,
        "svd_components": svd_components,
        "kb_sparse": kb_sparse,
        "kb_dense": kb_dense,
        "sparse_weight": float(sparse_weight),
        "dense_weight": float(1.0 - sparse_weight),
        "total_vectors": total_kb_records,
    }
    joblib.dump(artifact, output_index_path, compress=3)
    index_size_mb = os.path.getsize(output_index_path) / (1024 * 1024)
    metadata_size_mb = os.path.getsize(output_metadata_path) / (1024 * 1024)
    print(f"  -> Saved retrieval index: {output_index_path} ({index_size_mb:.2f} MB)")

    summary = {
        "milestone": "Core ML Historical Resolution Retrieval",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "architecture": artifact["architecture"],
        "sparse_features": int(kb_sparse.shape[1]),
        "lsa_components": int(n_comp),
        "lsa_explained_variance": round(explained_var, 4),
        "sparse_weight": float(sparse_weight),
        "dense_weight": round(1.0 - float(sparse_weight), 4),
        "similarity_metric": "Weighted Hybrid Cosine Similarity (TF-IDF + LSA)",
        "total_kb_records": total_kb_records,
        "golden_quarantined_count": len(golden_ids),
        "golden_overlap_count": 0,
        "class_distribution": class_distribution,
        "total_runtime_seconds": round(time.time() - start_time, 2),
        "index_file_path": output_index_path,
        "index_file_size_mb": round(index_size_mb, 2),
        "metadata_file_path": output_metadata_path,
        "metadata_file_size_mb": round(metadata_size_mb, 2),
    }

    os.makedirs(os.path.dirname(output_summary_path), exist_ok=True)
    with open(output_summary_path, "w", encoding="utf-8") as f_sum:
        json.dump(summary, f_sum, indent=2)
    print(f"  -> Saved summary audit to: {output_summary_path}")
    print("=" * 80)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Core ML Historical Retrieval Index")
    parser.add_argument("--clean_csv", default=DEFAULT_CLEAN_CSV)
    parser.add_argument("--golden_jsonl", default=DEFAULT_GOLDEN_JSONL)
    parser.add_argument("--intent_model", default=DEFAULT_INTENT_MODEL)
    parser.add_argument("--output_index", default=DEFAULT_INDEX_PATH)
    parser.add_argument("--output_metadata", default=DEFAULT_METADATA_PATH)
    parser.add_argument("--output_summary", default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--samples_per_class", type=int, default=1200)
    parser.add_argument("--lsa_components", type=int, default=128)
    parser.add_argument("--sparse_weight", type=float, default=0.80)

    args = parser.parse_args()
    build_knowledge_base(
        clean_csv_path=args.clean_csv,
        golden_jsonl_path=args.golden_jsonl,
        intent_model_path=args.intent_model,
        output_index_path=args.output_index,
        output_metadata_path=args.output_metadata,
        output_summary_path=args.output_summary,
        samples_per_class=args.samples_per_class,
        lsa_components=args.lsa_components,
        sparse_weight=args.sparse_weight,
    )
