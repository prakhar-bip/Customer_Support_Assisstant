"""
Core ML Escalation Policy and Multi-Signal Routing Engine (@AmazonHelp).

Combines supervised ML signals with deterministic safety guardrails to route
incoming messages to either:
  - 'AUTO_HANDLE': Safe for automated retrieval-grounded response synthesis.
  - 'ESCALATE': Requires human agent intervention due to safety triggers,
                high ML escalation risk, low intent confidence, or weak precedent match.

Zero LLM dependencies.
"""

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional
import joblib

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath("."))

from src.predict_intent import predict_intent
from src.retrieve_resolutions import ResolutionRetriever

DEFAULT_ESCALATION_MODEL_PATH = "models/escalation_classifier.joblib"

# Default operating thresholds calibrated for Core ML TF-IDF + LSA similarity & ML signals
DEFAULT_THRESHOLDS = {
    "min_intent_confidence": 0.45,
    "min_intent_margin": 0.08,
    "min_retrieval_score": 0.18,
    "min_evidence_count": 1,
    "evidence_similarity_threshold": 0.18,
    "max_escalation_probability": 0.62,
}

# Safety Risk Patterns requiring mandatory human escalation
SAFETY_PATTERNS = {
    "ACCOUNT_COMPROMISE": re.compile(
        r"\b(hacked|compromised|unauthorized access|scammed|fraud|someone used my account|phishing|stolen account)\b",
        re.I,
    ),
    "LEGAL_REGULATORY_THREAT": re.compile(
        r"\b(lawyer|attorney|legal action|court|consumer forum|consumer court|police|fir|sue you|suing|police complaint)\b",
        re.I,
    ),
    "COURIER_MISCONDUCT": re.compile(
        r"\b(driver.*(rude|abusive|threatened|assaulted|misbehaved|harass)|courier.*(stole|threw|dumped))\b",
        re.I,
    ),
    "FINANCIAL_DISPUTE_CHARGEBACK": re.compile(
        r"\b(chargeback|bank dispute|disput(e|ed|ing)\s+(it\s+)?with\s+(my\s+)?bank|charged\s+twice|double\s+charged|unauthorized charge|card fraud|a-?to-?z\s+claim|a\s+to\s+z\s+guarantee|guarantee\s+claim)\b",
        re.I,
    ),
    "FALSE_DELIVERY_DISPUTE": re.compile(
        r"(\b(marked|says?|showing|status)\s+(as\s+)?delivered\b.*\b(not|never|hasn\'?t|haven\'?t|didn\'?t|where|arrived|received)\b|"
        r"\b(not|never|hasn\'?t|haven\'?t|didn\'?t)\s+(delivered|received|arrived)\b.*\b(showing|says?|marked|status)\b)",
        re.I,
    ),
    "HIGH_SEVERITY_PRODUCT_ISSUE": re.compile(
        r"\b(tampered|counterfeit|fake|wrong item|dead on arrival|empty box|missing item inside)\b",
        re.I,
    ),
    "PII_LEAK_IN_PUBLIC": re.compile(
        r"(\b\d{3}-\d{7}-\d{7}\b|[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)",
        re.I,
    ),
}

# Mandatory Human Escalation Intents
MANDATORY_ESCALATION_INTENTS = {
    "CUSTOMER_SERVICE_AND_COURIER_FEEDBACK",
    "ACCOUNT_ACCESS_AND_SECURITY",
}

_retriever_instance: Optional[ResolutionRetriever] = None
_escalation_model_cache: Dict[str, Any] = {}


def get_retriever() -> ResolutionRetriever:
    """Lazy load and cache Core ML ResolutionRetriever."""
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = ResolutionRetriever()
    return _retriever_instance


def get_escalation_model(model_path: str = DEFAULT_ESCALATION_MODEL_PATH):
    """Lazy load and cache Core ML escalation classifier if present."""
    if model_path not in _escalation_model_cache:
        if os.path.exists(model_path):
            _escalation_model_cache[model_path] = joblib.load(model_path)
        else:
            _escalation_model_cache[model_path] = None
    return _escalation_model_cache[model_path]


def clear_escalation_caches() -> None:
    """Clear cached retriever and escalation model instances."""
    global _retriever_instance
    _retriever_instance = None
    _escalation_model_cache.clear()


def detect_safety_risks(text: str) -> List[str]:
    """Scan incoming customer message for safety-critical pattern triggers."""
    detected = []
    for risk_name, pattern in SAFETY_PATTERNS.items():
        if pattern.search(text):
            detected.append(risk_name)
    return detected


def predict_escalation_probability(text: str, model_path: str = DEFAULT_ESCALATION_MODEL_PATH) -> float:
    """Predict Core ML escalation risk probability P(ESCALATE | text)."""
    if not text or not text.strip():
        return 0.0
    model = get_escalation_model(model_path)
    if model is None:
        return 0.0
    prob = float(model.predict_proba([text])[0][1])
    return round(prob, 4)


def extract_decision_signals(
    text: str,
    top_k: int = 5,
    evidence_sim_threshold: float = 0.18,
    retriever: Optional[ResolutionRetriever] = None,
    escalation_model_path: str = DEFAULT_ESCALATION_MODEL_PATH,
) -> Dict[str, Any]:
    """Extract all measurable Core ML signals required for the routing decision."""
    # 1. Intent Classifier Signals
    intent_res = predict_intent(text)
    pred_intent = intent_res["predicted_intent"]
    top_conf = intent_res["confidence"]
    all_probs = intent_res.get("all_probabilities", {})

    prob_values = sorted(all_probs.values(), reverse=True)
    p1 = prob_values[0] if len(prob_values) > 0 else 0.0
    p2 = prob_values[1] if len(prob_values) > 1 else 0.0
    intent_margin = round(p1 - p2, 4)

    # 2. Core ML Retrieval Signals from Historical Knowledge Base
    if retriever is None:
        retriever = get_retriever()

    retrieved = retriever.retrieve(text, top_k=top_k)
    top_sim = round(retrieved[0].get("similarity_score", 0.0), 4) if retrieved else 0.0

    matching_evidence = [
        c
        for c in retrieved
        if c.get("similarity_score", 0.0) >= evidence_sim_threshold and c.get("intent") == pred_intent
    ]
    evidence_count = len(matching_evidence)

    # 3. Core ML Escalation Risk Classifier Signal
    esc_prob = predict_escalation_probability(text, model_path=escalation_model_path)

    # 4. Deterministic Safety Risk Signals
    risk_flags = detect_safety_risks(text)
    is_mandatory_intent = pred_intent in MANDATORY_ESCALATION_INTENTS

    return {
        "predicted_intent": pred_intent,
        "intent_confidence": top_conf,
        "intent_margin": intent_margin,
        "top_probabilities": dict(list(all_probs.items())[:3]),
        "retrieval_score": top_sim,
        "evidence_count": evidence_count,
        "escalation_probability": esc_prob,
        "retrieved_cases": retrieved,
        "risk_flags": risk_flags,
        "is_mandatory_intent": is_mandatory_intent,
    }


def make_routing_decision(
    text: str,
    thresholds: Optional[Dict[str, float]] = None,
    signals: Optional[Dict[str, Any]] = None,
    retriever: Optional[ResolutionRetriever] = None,
) -> Dict[str, Any]:
    """Apply the multi-signal Core ML + safety decision policy to route a customer query."""
    t = DEFAULT_THRESHOLDS.copy()
    if thresholds:
        t.update(thresholds)

    if signals is None:
        signals = extract_decision_signals(
            text,
            top_k=5,
            evidence_sim_threshold=t.get("evidence_similarity_threshold", 0.18),
            retriever=retriever,
        )

    pred_intent = signals["predicted_intent"]
    conf = signals["intent_confidence"]
    margin = signals["intent_margin"]
    sim = signals["retrieval_score"]
    ev_count = signals["evidence_count"]
    esc_prob = signals.get("escalation_probability", 0.0)
    risk_flags = signals["risk_flags"]
    is_mandatory = signals["is_mandatory_intent"]

    escalate_reasons = []

    # Check 1: Deterministic Safety Risk Triggers
    if risk_flags:
        flags_str = ", ".join(risk_flags)
        escalate_reasons.append(
            f"Safety risk trigger detected: [{flags_str}] requiring immediate human intervention."
        )

    # Check 2: Mandatory Human Intent Categories
    if is_mandatory:
        escalate_reasons.append(
            f"Intent '{pred_intent}' is a sensitive category requiring verified human handling."
        )

    # Check 3: Core ML Escalation Risk Classifier
    max_esc_prob = t.get("max_escalation_probability", 0.62)
    if esc_prob >= max_esc_prob:
        escalate_reasons.append(
            f"High ML escalation risk score ({esc_prob:.4f} >= {max_esc_prob:.2f})."
        )

    # Check 4: Intent Classification Ambiguity / Low Confidence
    if conf < t["min_intent_confidence"]:
        escalate_reasons.append(
            f"Low intent confidence ({conf:.4f} < {t['min_intent_confidence']:.2f})."
        )
    elif margin < t["min_intent_margin"]:
        escalate_reasons.append(
            f"High intent ambiguity (margin {margin:.4f} < {t['min_intent_margin']:.2f})."
        )

    # Check 5: Retrieval Precedent Coverage
    if sim < t["min_retrieval_score"]:
        escalate_reasons.append(
            f"Novel or unsupported situation: historical similarity ({sim:.4f} < {t['min_retrieval_score']:.2f})."
        )

    # Check 6: Evidence Grounding Density
    if ev_count < t["min_evidence_count"]:
        escalate_reasons.append(
            f"Insufficient verified historical precedents matching intent ({ev_count} < {t['min_evidence_count']})."
        )

    if escalate_reasons:
        decision = "ESCALATE"
        reason = " | ".join(escalate_reasons)
    else:
        decision = "AUTO_HANDLE"
        reason = (
            f"High intent confidence ({conf:.2f}), strong historical grounding "
            f"(sim: {sim:.2f}, precedents: {ev_count}), low ML escalation risk ({esc_prob:.2f}), "
            "and zero safety risk flags detected."
        )

    return {
        "decision": decision,
        "reason": reason,
        "signals": {
            "intent_confidence": conf,
            "retrieval_score": sim,
            "evidence_count": ev_count,
            "intent_margin": margin,
            "escalation_probability": esc_prob,
            "risk_flags": risk_flags,
        },
        "metadata": {
            "predicted_intent": pred_intent,
            "is_mandatory_intent": is_mandatory,
            "top_probabilities": signals["top_probabilities"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Multi-Signal Core ML Escalation Routing Engine (@AmazonHelp)")
    parser.add_argument("--text", type=str, required=True, help="Customer message text.")
    parser.add_argument("--json", action="store_true", help="Output raw JSON format.")
    args = parser.parse_args()

    result = make_routing_decision(args.text)

    if args.json:
        clean_out = {
            "decision": result["decision"],
            "reason": result["reason"],
            "signals": result["signals"],
        }
        print(json.dumps(clean_out, indent=2))
    else:
        print("=" * 70)
        print(f"Customer Message: {args.text}")
        print(f"ROUTING DECISION: {result['decision']}")
        print(f"Stated Reason:    {result['reason']}")
        print("-" * 70)
        print("Measurable Signals:")
        for k, v in result["signals"].items():
            print(f"  {k:<24} : {v}")
        print("=" * 70)


if __name__ == "__main__":
    main()
