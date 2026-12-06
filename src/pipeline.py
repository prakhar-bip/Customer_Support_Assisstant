"""
Core ML Customer Support Assistant Pipeline (@AmazonHelp).

Integrates all pure Core ML components into a modular, reproducible pipeline:
  Customer message
  -> Preprocessing (src/preprocessing.py)
  -> Intent Classification (src/predict_intent.py: TF-IDF + Logistic Regression)
  -> Historical Retrieval (src/retrieve_resolutions.py: Hybrid TF-IDF + LSA)
  -> Escalation Decision (src/escalation_policy.py: ML Risk Classifier + Safety Gates)
  -> Grounded Response Synthesis (src/generate_response.py: Core ML Re-Ranker + Policy)
  -> Structured JSON Output

Zero LLM integrations or external API dependencies.
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, Optional

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath("."))

from src.escalation_policy import (
    DEFAULT_THRESHOLDS,
    extract_decision_signals,
    get_escalation_model,
    make_routing_decision,
)
from src.generate_response import synthesize_from_cases
from src.predict_intent import get_model as get_intent_model
from src.preprocessing import clean_customer_message
from src.retrieve_resolutions import ResolutionRetriever

DEFAULT_CALIBRATION_PATH = "data/analysis/escalation_threshold_calibration.json"


class CoreMLSupportAgent:
    """
    Unified end-to-end Core ML support agent for @AmazonHelp.
    Combines classical ML classification, hybrid TF-IDF/LSA retrieval,
    ML escalation risk scoring + deterministic safety guardrails, and
    extractive grounded response synthesis.
    """

    def __init__(
        self,
        calibration_path: str = DEFAULT_CALIBRATION_PATH,
        custom_thresholds: Optional[Dict[str, float]] = None,
    ):
        """Initialize and cache Core ML pipeline dependencies."""
        self.thresholds = DEFAULT_THRESHOLDS.copy()
        if os.path.exists(calibration_path):
            try:
                with open(calibration_path, "r", encoding="utf-8") as f:
                    calib_data = json.load(f)
                loaded_t = calib_data.get("selected_trustworthy_thresholds", {})
                self.thresholds.update(loaded_t)
            except Exception as e:
                print(f"[WARN] Could not load calibration from {calibration_path}: {e}")

        if custom_thresholds:
            self.thresholds.update(custom_thresholds)

        self.retriever = ResolutionRetriever()
        # Pre-warm intent and escalation models so first API request runs in ~20ms
        get_intent_model()
        get_escalation_model()

    def process_message(
        self,
        customer_message: str,
        top_k: int = 3,
        include_signals: bool = False,
    ) -> Dict[str, Any]:
        """Execute the complete Core ML support pipeline on an incoming message."""
        t_start = time.perf_counter()

        # Step 1: Preprocessing
        cleaned_text = clean_customer_message(customer_message)
        if not cleaned_text:
            latency_ms = round((time.perf_counter() - t_start) * 1000, 2)
            return {
                "intent": "UNKNOWN",
                "intent_confidence": 0.0,
                "top_intents": [],
                "retrieved_cases": [],
                "reply": "Hello! How can we assist you with your Amazon order or account today?",
                "decision": "AUTO_HANDLE",
                "escalation_probability": 0.0,
                "reason": "Empty or blank input received; prompted for customer inquiry.",
                "evidence_ids": [],
                "response_source": "blank_prompt",
                "latency_ms": latency_ms,
            }

        # Step 2: Intent Classification, Core ML Retrieval & Escalation Signal Extraction
        ev_threshold = self.thresholds.get("evidence_similarity_threshold", 0.18)
        signals = extract_decision_signals(
            text=cleaned_text,
            top_k=max(top_k, 5),
            evidence_sim_threshold=ev_threshold,
            retriever=self.retriever,
        )

        pred_intent = signals["predicted_intent"]
        intent_conf = signals["intent_confidence"]
        esc_prob = signals.get("escalation_probability", 0.0)
        raw_retrieved = signals["retrieved_cases"]

        formatted_retrieved = [
            {
                "conversation_id": case["conversation_id"],
                "similarity_score": case.get("similarity_score", 0.0),
                "intent": case.get("intent", "UNKNOWN"),
                "customer_problem": case.get("customer_problem", ""),
                "brand_response": case.get("brand_response", ""),
                "resolution_status": case.get("resolution_status", ""),
                "has_url": case.get("has_url", False),
            }
            for case in raw_retrieved[:top_k]
        ]

        # Step 3: Escalation Routing Decision
        routing_res = make_routing_decision(
            text=cleaned_text,
            thresholds=self.thresholds,
            signals=signals,
            retriever=self.retriever,
        )
        decision = routing_res["decision"]
        reason = routing_res["reason"]

        # Step 4: Core ML Response Synthesis or Safe Human Escalation Handoff
        if decision == "AUTO_HANDLE":
            gen_res = synthesize_from_cases(
                customer_message=cleaned_text,
                predicted_intent=pred_intent,
                retrieved_cases=formatted_retrieved,
                intent_confidence=intent_conf,
            )
            reply = gen_res.reply
            evidence_ids = gen_res.evidence_ids
            response_source = gen_res.response_source
        else:
            risk_flags = signals.get("risk_flags", [])
            evidence_ids = [c["conversation_id"] for c in formatted_retrieved[:2]]
            response_source = "safety_escalation_handoff"
            if "ACCOUNT_COMPROMISE" in risk_flags:
                reply = (
                    "We take account security very seriously. Because this involves confidential account verification, "
                    "I am immediately escalating your inquiry to an Account Specialist. Please do not share sensitive "
                    "passwords or personal details on this public forum."
                )
            elif "LEGAL_REGULATORY_THREAT" in risk_flags:
                reply = (
                    "Thank you for reaching out. We have logged your concern and escalated this matter to a senior specialist "
                    "who will review your dispute details and contact you directly."
                )
            elif "COURIER_MISCONDUCT" in risk_flags:
                reply = (
                    "We are truly sorry for your experience with the delivery service. We have escalated this courier report "
                    "to our logistics escalation team for investigation and immediate corrective action."
                )
            elif "FALSE_DELIVERY_DISPUTE" in risk_flags:
                reply = (
                    "I'm sorry your tracking shows delivered but you haven't received your package. Because this requires "
                    "a carrier trace, I am transferring your case to a human support agent to look into this for you right away."
                )
            elif "PII_LEAK_IN_PUBLIC" in risk_flags:
                reply = (
                    "For your security and privacy, please remove or avoid sharing personal order numbers or email addresses "
                    "publicly. I have escalated your case to our human support team to assist you privately."
                )
            else:
                reply = (
                    "To ensure your request is handled with full accuracy and care, I have escalated your issue to our "
                    "human support team. A representative will review the details and assist you shortly."
                )

        latency_ms = round((time.perf_counter() - t_start) * 1000, 2)
        top_intents = [
            {"intent": k, "probability": v}
            for k, v in signals.get("top_probabilities", {}).items()
        ]

        output_payload: Dict[str, Any] = {
            "intent": pred_intent,
            "intent_confidence": intent_conf,
            "top_intents": top_intents,
            "retrieved_cases": formatted_retrieved,
            "reply": reply,
            "decision": decision,
            "escalation_probability": esc_prob,
            "reason": reason,
            "evidence_ids": evidence_ids,
            "response_source": response_source,
            "latency_ms": latency_ms,
        }

        if include_signals:
            output_payload["signals"] = routing_res["signals"]

        return output_payload


# Backwards-compatible alias
HybridSupportAgent = CoreMLSupportAgent

_agent_singleton: Optional[CoreMLSupportAgent] = None


def clear_agent_cache() -> None:
    """Reset global singleton agent (useful after retraining models)."""
    global _agent_singleton
    _agent_singleton = None


def run_support_agent(message: str, top_k: int = 3, include_signals: bool = False) -> Dict[str, Any]:
    """Convenience functional API to run the Core ML support agent."""
    global _agent_singleton
    if _agent_singleton is None:
        _agent_singleton = CoreMLSupportAgent()
    return _agent_singleton.process_message(
        message, top_k=top_k, include_signals=include_signals
    )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Core ML Customer Support Agent Pipeline (@AmazonHelp)")
    parser.add_argument("--message", type=str, required=True, help="Incoming customer inquiry text.")
    parser.add_argument("--top_k", type=int, default=3, help="Number of retrieved cases (default: 3).")
    parser.add_argument("--json", action="store_true", help="Output raw structured JSON format.")
    args = parser.parse_args()

    agent = CoreMLSupportAgent()
    result = agent.process_message(args.message, top_k=args.top_k, include_signals=True)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("=" * 80)
        print("CUSTOMER INQUIRY:")
        print(f"  {args.message}")
        print("=" * 80)
        print(f"PREDICTED INTENT:    {result['intent']} (Confidence: {result['intent_confidence'] * 100:.2f}%)")
        print(f"ROUTING DECISION:    {result['decision']} (Esc Risk: {result['escalation_probability'] * 100:.1f}%)")
        print(f"DECISION REASON:     {result['reason']}")
        print(f"LATENCY:             {result['latency_ms']:.2f} ms")
        print("-" * 80)
        print(f"HISTORICAL PRECEDENTS RETRIEVED ({len(result['retrieved_cases'])} cases):")
        for idx, case in enumerate(result["retrieved_cases"], 1):
            print(
                f"  [{idx}] Sim: {case['similarity_score']:.4f} | ID: {case['conversation_id']} | "
                f"Intent: {case['intent']}"
            )
        print("-" * 80)
        print(f"SYNTHESIZED REPLY ({result['response_source']}):")
        print(f"  {result['reply']}")
        print("=" * 80)


if __name__ == "__main__":
    main()
