"""
Core ML Historical Resolution Retrieval Engine
----------------------------------------------
Provides deterministic, fast cosine-similarity retrieval over historically
resolved customer-support cases using scikit-learn Hybrid TF-IDF (word + char_wb)
and TruncatedSVD (LSA) vectors.

Zero LLM, zero PyTorch, and zero FAISS dependencies.
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
from sklearn.preprocessing import normalize

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath("."))

DEFAULT_INDEX_PATH = "models/retrieval_core_ml.joblib"
DEFAULT_METADATA_PATH = "data/processed/historical_knowledge_base.jsonl"


class ResolutionRetriever:
    """
    Core ML retrieval engine for finding historically resolved customer-support
    cases using hybrid sparse TF-IDF + dense LSA cosine similarity.
    """

    def __init__(
        self,
        index_path: str = DEFAULT_INDEX_PATH,
        metadata_path: str = DEFAULT_METADATA_PATH,
    ):
        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"Core ML retrieval index not found at: {index_path}. "
                "Please run `python src/build_knowledge_base.py` first."
            )
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                f"Metadata file not found at: {metadata_path}. "
                "Please run `python src/build_knowledge_base.py` first."
            )

        artifact = joblib.load(index_path)
        self.vectorizer = artifact["vectorizer"]
        if "svd_components" in artifact:
            self.svd_components = artifact["svd_components"].astype(np.float32)
        else:
            self.svd_components = artifact["svd"].components_.astype(np.float32)
        self.kb_sparse = artifact["kb_sparse"]
        self.kb_dense = artifact["kb_dense"].astype(np.float32)
        self.sparse_weight = float(artifact.get("sparse_weight", 0.80))
        self.dense_weight = float(artifact.get("dense_weight", 1.0 - self.sparse_weight))
        self.total_vectors = int(artifact["total_vectors"])

        self.metadata: List[Dict[str, Any]] = []
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.metadata.append(json.loads(line))

        if len(self.metadata) != self.total_vectors:
            raise ValueError(
                f"Count mismatch: retrieval index has {self.total_vectors} vectors, "
                f"but metadata file has {len(self.metadata)} records."
            )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: float = 0.0,
        intent_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top_k most similar historical cases for a given customer query.
        """
        if not query or not isinstance(query, str) or not query.strip():
            return []

        q_sparse = normalize(self.vectorizer.transform([query])).astype(np.float32)
        q_dense = normalize(q_sparse @ self.svd_components.T).astype(np.float32)

        sim_sparse = (self.kb_sparse @ q_sparse.T).toarray().ravel()
        sim_dense = (self.kb_dense @ q_dense.T).ravel()
        scores = np.clip(
            self.sparse_weight * sim_sparse + self.dense_weight * sim_dense,
            -1.0,
            1.0,
        )

        fetch_k = min(self.total_vectors, top_k * 6 if intent_filter else top_k)
        if fetch_k <= 0:
            return []

        if fetch_k < self.total_vectors:
            candidate_idx = np.argpartition(-scores, fetch_k - 1)[:fetch_k]
            ranked_idx = candidate_idx[np.argsort(-scores[candidate_idx])]
        else:
            ranked_idx = np.argsort(-scores)

        results: List[Dict[str, Any]] = []
        rank = 1

        for idx in ranked_idx:
            sim_score = float(scores[idx])
            if sim_score < min_similarity:
                continue

            case_meta = self.metadata[int(idx)]
            if intent_filter and case_meta.get("intent") != intent_filter:
                continue

            results.append(
                {
                    "rank": rank,
                    "similarity_score": round(sim_score, 4),
                    "conversation_id": case_meta["conversation_id"],
                    "intent": case_meta.get("intent", "UNKNOWN"),
                    "customer_problem": case_meta["customer_problem"],
                    "brand_response": case_meta["brand_response"],
                    "relevant_conversation_context": case_meta.get("relevant_conversation_context", ""),
                    "resolution_status": case_meta.get("resolution_status", ""),
                    "has_url": case_meta.get("has_url", False),
                }
            )
            rank += 1
            if len(results) >= top_k:
                break

        return results


_cached_retriever: Optional[ResolutionRetriever] = None


def clear_retriever_cache() -> None:
    """Clear cached retriever instance (useful after rebuilding index)."""
    global _cached_retriever
    _cached_retriever = None


def retrieve_similar_cases(
    query_text: str,
    top_k: int = 5,
    min_similarity: float = 0.0,
    index_path: str = DEFAULT_INDEX_PATH,
    metadata_path: str = DEFAULT_METADATA_PATH,
) -> List[Dict[str, Any]]:
    """Retrieve similar historical cases using a cached Core ML retriever."""
    global _cached_retriever
    if _cached_retriever is None:
        _cached_retriever = ResolutionRetriever(
            index_path=index_path,
            metadata_path=metadata_path,
        )
    return _cached_retriever.retrieve(
        query=query_text,
        top_k=top_k,
        min_similarity=min_similarity,
    )


def main():
    parser = argparse.ArgumentParser(description="Retrieve historically similar customer-support cases (Core ML).")
    parser.add_argument("--query", type=str, required=True, help="Customer inquiry text")
    parser.add_argument("--top-k", type=int, default=3, help="Number of results to return")
    parser.add_argument("--min-similarity", type=float, default=0.0, help="Minimum similarity threshold")
    parser.add_argument("--intent", type=str, default=None, help="Filter by intent code")
    parser.add_argument("--json", action="store_true", help="Output results in JSON format")
    args = parser.parse_args()

    retriever = ResolutionRetriever()
    results = retriever.retrieve(
        query=args.query,
        top_k=args.top_k,
        min_similarity=args.min_similarity,
        intent_filter=args.intent,
    )

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        print(f"\nQuery: \"{args.query}\"")
        print(f"Retrieved {len(results)} Historical Cases:\n")
        print("=" * 80)
        for res in results:
            print(
                f"Rank {res['rank']} | Similarity: {res['similarity_score']:.4f} | "
                f"ID: {res['conversation_id']} | Intent: {res['intent']}"
            )
            print(f"Customer Problem: {res['customer_problem']}")
            print(f"Historical Brand Response: {res['brand_response']}")
            print("-" * 80)


if __name__ == "__main__":
    main()
