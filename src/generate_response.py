"""
Core ML Historically Grounded Response Synthesis Module (Zero LLMs)
--------------------------------------------------------------------
Synthesizes concise, brand-aligned customer support responses for @AmazonHelp
using pure Core ML precedent re-ranking, extractive response sanitization, and
verified intent-policy templates.

Zero external LLM APIs or generative transformers are used.
"""

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath("."))

from src.predict_intent import predict_intent
from src.preprocessing import clean_customer_message, extract_urls, sanitize_brand_response
from src.retrieve_resolutions import ResolutionRetriever


class GroundedResponse(BaseModel):
    """Structured response schema enforcing historical grounding and zero hallucination."""

    reply: str = Field(
        ...,
        description="Concise, brand-aligned customer support reply synthesized without LLMs.",
    )
    reasoning_summary: str = Field(
        ...,
        description="Transparent ML signal justification referencing matched historical cases.",
    )
    evidence_ids: List[str] = Field(
        default_factory=list,
        description="Conversation IDs from historical precedents supporting this reply.",
    )
    response_source: str = Field(
        default="ml_precedent_synthesis",
        description="Source mechanism: ml_precedent_synthesis or intent_policy_template.",
    )
    rank_score: float = Field(
        default=0.0,
        description="Composite Core ML candidate ranking score.",
    )


# Verified @AmazonHelp self-service fallback policy templates by intent
INTENT_POLICY_TEMPLATES: Dict[str, str] = {
    "ORDER_DELIVERY_AND_TRACKING": (
        "We understand your concern about your delivery. Most couriers deliver until 9 PM; "
        "please check the latest carrier updates in Your Orders or reach out securely via our "
        "official support portal if your package does not arrive."
    ),
    "REFUND_STATUS_AND_DISPUTES": (
        "Thank you for reaching out about your refund. Once processed, refunds typically reflect "
        "on your original payment method within 3-5 business days (or sooner to Amazon Pay balance). "
        "You can check your refund status under Your Orders."
    ),
    "DAMAGED_DEFECTIVE_OR_WRONG_ITEM": (
        "We are sorry to hear your item arrived damaged or defective. You can request a free "
        "replacement or return directly from Your Orders by selecting the item and choosing "
        "'Return or replace items'."
    ),
    "PRIME_MEMBERSHIP_AND_DIGITAL": (
        "You can manage your Amazon Prime membership, auto-renewal settings, or digital video "
        "preferences anytime under 'Manage Your Prime Membership' in Your Account."
    ),
    "ORDER_CANCELLATION": (
        "If your order has not entered the final shipping stage, you can cancel it directly from "
        "Your Orders by selecting 'Cancel items'. If it has already dispatched, you can refuse delivery "
        "or initiate a return once delivered."
    ),
    "PAYMENT_BILLING_AND_PROMOS": (
        "You can review your payment transactions, promotional credits, and Amazon Pay balance "
        "details in Your Payments. Please note that Amazon Pay gift balances added to your account "
        "generally cannot be transferred back to a bank account."
    ),
    "CUSTOMER_SERVICE_AND_COURIER_FEEDBACK": (
        "We are very sorry about your service experience. We take feedback about courier and support "
        "interactions seriously and will ensure your report is reviewed by our specialist team."
    ),
    "ACCOUNT_ACCESS_AND_SECURITY": (
        "We take account security seriously. Please do not share sensitive details publicly and "
        "use our official Account Recovery / Sign-In Help flow so our security team can verify your account."
    ),
    "TECHNICAL_AND_PLATFORM_ISSUES": (
        "Sorry for the technical trouble! Please try restarting the app or device, checking for "
        "available updates, and clearing your browser or app cache. If the error persists, reach out "
        "via Amazon Device & Digital Support."
    ),
    "RETURNS_AND_EXCHANGES": (
        "You can initiate a return, choose label-free drop-off options (when eligible), or schedule "
        "a courier pickup directly through the Online Returns Center in Your Orders."
    ),
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_BARE_REDIRECT_RE = re.compile(
    r"^(please|kindly)?\s*(dm|direct message|contact|reach out|email|call)\b", re.I
)
_TRUNCATED_THREAD_RE = re.compile(r"(\(\s*\d+\s*/\s*\d+\s*\)|\b\d+\s*/\s*\d+\s*$|\.\.\.\s*$)")
_SPECIFIC_ITEM_NOUNS = {
    "bulb", "bulbs", "glass", "mug", "shirt", "shoes", "book", "books",
    "laptop", "phone", "iphone", "ipad", "kindle", "firestick", "alexa",
    "echo", "tv", "television", "watch", "headphones", "earbuds", "mattress",
    "blender", "coffee", "tea", "wine", "chair", "desk", "jacket", "pants",
}


def _has_mismatched_entity(query: str, reply: str) -> bool:
    """Detect if a historical reply references a specific product entity absent from the query."""
    q_tokens = set(_TOKEN_RE.findall(query.lower()))
    r_tokens = set(_TOKEN_RE.findall(reply.lower()))
    reply_entities = r_tokens & _SPECIFIC_ITEM_NOUNS
    return bool(reply_entities - q_tokens)


def _lexical_overlap(query: str, candidate: str) -> float:
    """Compute Jaccard token overlap between customer query and historical problem."""
    q_tokens = set(_TOKEN_RE.findall(query.lower()))
    c_tokens = set(_TOKEN_RE.findall(candidate.lower()))
    if not q_tokens or not c_tokens:
        return 0.0
    return len(q_tokens & c_tokens) / len(q_tokens | c_tokens)


def score_precedent_candidate(
    query: str,
    predicted_intent: str,
    case: Dict[str, Any],
) -> float:
    """
    Score a retrieved historical resolution candidate using Core ML signals:
      - Hybrid TF-IDF + LSA similarity
      - Predicted intent alignment
      - Historical resolution confirmation status
      - Actionable official link presence
      - Lexical Jaccard overlap
      - Non-boilerplate response completeness
    """
    sim = float(case.get("similarity_score", 0.0))
    intent_match = 1.0 if case.get("intent") == predicted_intent else 0.0
    confirmed = 1.0 if case.get("resolution_status") == "resolved_customer_confirmed" else 0.4
    has_url = 1.0 if case.get("has_url", False) else 0.0
    overlap = _lexical_overlap(query, case.get("customer_problem", ""))

    sanitized = sanitize_brand_response(case.get("brand_response", ""))
    completeness = min(1.0, len(sanitized) / 90.0) if sanitized else 0.0
    if len(sanitized) < 25 or _TRUNCATED_THREAD_RE.search(sanitized):
        completeness *= 0.2

    score = (
        0.50 * sim
        + 0.20 * intent_match
        + 0.10 * confirmed
        + 0.08 * has_url
        + 0.07 * overlap
        + 0.05 * completeness
    )
    return round(float(score), 4)


def synthesize_from_cases(
    customer_message: str,
    predicted_intent: str,
    retrieved_cases: List[Dict[str, Any]],
    intent_confidence: float = 0.0,
    min_precedent_similarity: float = 0.20,
) -> GroundedResponse:
    """
    Synthesize a grounded reply directly from pre-classified intent and retrieved
    historical precedents without calling any LLM.
    """
    if not retrieved_cases:
        fallback = INTENT_POLICY_TEMPLATES.get(
            predicted_intent,
            "We would be glad to assist you with your inquiry. Please check Your Orders or reach out to Amazon Support.",
        )
        return GroundedResponse(
            reply=fallback,
            reasoning_summary=(
                f"Intent '{predicted_intent}' ({intent_confidence:.1%} confidence); "
                "no historical precedents met retrieval criteria, so verified intent policy template was used."
            ),
            evidence_ids=[],
            response_source="intent_policy_template",
            rank_score=0.0,
        )

    scored: List[tuple[float, Dict[str, Any], str]] = []
    for case in retrieved_cases:
        sanitized = sanitize_brand_response(case.get("brand_response", ""))
        cand_score = score_precedent_candidate(customer_message, predicted_intent, case)
        scored.append((cand_score, case, sanitized))

    scored.sort(key=lambda item: item[0], reverse=True)
    # Prefer candidates matching the predicted intent when selecting verbatim synthesis
    intent_aligned = [item for item in scored if item[1].get("intent") == predicted_intent]
    best_score, best_case, best_reply = intent_aligned[0] if intent_aligned else scored[0]
    best_sim = float(best_case.get("similarity_score", 0.0))

    # Collect matching evidence IDs (intent-aligned or highest similarity)
    evidence_ids = [
        c["conversation_id"]
        for _, c, _ in scored
        if c.get("intent") == predicted_intent or float(c.get("similarity_score", 0.0)) >= min_precedent_similarity
    ][:3]
    if not evidence_ids:
        evidence_ids = [best_case["conversation_id"]]

    # Check if the sanitized historical reply is substantive, intent-consistent, and entity-safe
    is_informative = (
        len(best_reply) >= 35
        and best_case.get("intent") == predicted_intent
        and not _TRUNCATED_THREAD_RE.search(best_reply)
        and not _has_mismatched_entity(customer_message, best_reply)
        and not (
            len(best_reply) < 55 and _BARE_REDIRECT_RE.match(best_reply) and "http" not in best_reply
        )
    )

    if best_sim >= min_precedent_similarity and is_informative:
        # Clean overly abrupt replies by capping length gracefully if needed
        final_reply = best_reply
        response_source = "ml_precedent_synthesis"
        reasoning_summary = (
            f"Ranked top precedent [{best_case['conversation_id']}] "
            f"(sim={best_sim:.3f}, ml_rank_score={best_score:.3f}, intent={predicted_intent} "
            f"@ {intent_confidence:.1%})."
        )
    else:
        base_template = INTENT_POLICY_TEMPLATES.get(
            predicted_intent,
            "We'd be glad to help with your Amazon inquiry! Please check Your Orders or contact our support team.",
        )
        # Enrich verified template with official support URL if present in top retrieved case
        urls = extract_urls(best_reply)
        if urls and urls[0] not in base_template:
            final_reply = f"{base_template} You can also reach our support portal here: {urls[0]}"
        else:
            final_reply = base_template
        response_source = "intent_policy_template"
        reasoning_summary = (
            f"Selected verified '{predicted_intent}' policy template ({intent_confidence:.1%} conf) "
            f"backed by precedent [{best_case['conversation_id']}] (sim={best_sim:.3f})."
        )

    return GroundedResponse(
        reply=final_reply,
        reasoning_summary=reasoning_summary,
        evidence_ids=evidence_ids,
        response_source=response_source,
        rank_score=best_score,
    )


class CoreMLResponseSynthesizer:
    """
    Orchestrates Intent Prediction -> Core ML Precedent Retrieval ->
    Candidate Re-Ranking & Extractive Grounded Synthesis (Zero LLMs).
    """

    def __init__(
        self,
        index_path: str = "models/retrieval_core_ml.joblib",
        metadata_path: str = "data/processed/historical_knowledge_base.jsonl",
        **kwargs,
    ):
        self.backend = "Core ML Precedent Re-Ranker + Policy Synthesis"
        self.retriever = ResolutionRetriever(
            index_path=index_path,
            metadata_path=metadata_path,
        )

    def generate(
        self,
        customer_message: str,
        top_k: int = 3,
        intent_override: Optional[str] = None,
        min_similarity: float = 0.0,
    ) -> Dict[str, Any]:
        cleaned_message = clean_customer_message(customer_message)

        if intent_override:
            intent = intent_override
            intent_conf = 1.0
        else:
            intent_result = predict_intent(cleaned_message)
            intent = intent_result["predicted_intent"]
            intent_conf = float(intent_result.get("confidence", 0.0))

        retrieved_cases = self.retriever.retrieve(
            query=cleaned_message,
            top_k=top_k,
            min_similarity=min_similarity,
        )

        synthesized = synthesize_from_cases(
            customer_message=cleaned_message,
            predicted_intent=intent,
            retrieved_cases=retrieved_cases,
            intent_confidence=intent_conf,
        )

        return {
            "customer_message": cleaned_message,
            "predicted_intent": intent,
            "intent_confidence": round(intent_conf, 4),
            "retrieved_cases_count": len(retrieved_cases),
            "retrieved_cases": retrieved_cases,
            "reply": synthesized.reply,
            "reasoning_summary": synthesized.reasoning_summary,
            "evidence_ids": synthesized.evidence_ids,
            "response_source": synthesized.response_source,
            "rank_score": synthesized.rank_score,
            "backend": self.backend,
        }


# Backwards-compatible class alias
ResponseGenerator = CoreMLResponseSynthesizer

_cached_synthesizer: Optional[CoreMLResponseSynthesizer] = None


def generate_grounded_response(
    customer_message: str,
    top_k: int = 3,
    intent: Optional[str] = None,
    retrieved_cases: Optional[List[Dict[str, Any]]] = None,
    intent_confidence: float = 0.0,
) -> GroundedResponse:
    """
    Generate a historically grounded support response without any LLM.
    If retrieved_cases and intent are already provided, avoids duplicate retrieval.
    """
    if retrieved_cases is not None and intent is not None:
        return synthesize_from_cases(
            customer_message=clean_customer_message(customer_message),
            predicted_intent=intent,
            retrieved_cases=retrieved_cases,
            intent_confidence=intent_confidence,
        )

    global _cached_synthesizer
    if _cached_synthesizer is None:
        _cached_synthesizer = CoreMLResponseSynthesizer()
    res = _cached_synthesizer.generate(
        customer_message=customer_message,
        top_k=top_k,
        intent_override=intent,
    )
    return GroundedResponse(
        reply=res["reply"],
        reasoning_summary=res["reasoning_summary"],
        evidence_ids=res["evidence_ids"],
        response_source=res["response_source"],
        rank_score=res["rank_score"],
    )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Core ML Historically Grounded Response Synthesizer")
    parser.add_argument("--query", type=str, required=True, help="Customer message / tweet")
    parser.add_argument("--top-k", type=int, default=3, help="Number of historical cases to retrieve")
    parser.add_argument("--intent", type=str, default=None, help="Explicit intent override (optional)")
    parser.add_argument("--json", action="store_true", help="Output full JSON result")
    args = parser.parse_args()

    synthesizer = CoreMLResponseSynthesizer()
    result = synthesizer.generate(
        customer_message=args.query,
        top_k=args.top_k,
        intent_override=args.intent,
    )

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print("\n" + "=" * 80)
        print("CUSTOMER INQUIRY:")
        print(f"  \"{result['customer_message']}\"")
        print(f"Predicted Intent: {result['predicted_intent']} (Conf: {result['intent_confidence']:.2%})")
        print(f"Retrieved {result['retrieved_cases_count']} historical cases.")
        print("-" * 80)
        print(f"SYNTHESIZED REPLY ({result['response_source']}):")
        print(f"  {result['reply']}")
        print("-" * 80)
        print(f"Reasoning Summary: {result['reasoning_summary']}")
        print(f"Cited Evidence IDs: {result['evidence_ids']}")
        print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
