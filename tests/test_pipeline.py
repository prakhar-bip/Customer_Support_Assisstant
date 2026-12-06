"""
Unit Tests for Unified Hybrid Support Pipeline (src/pipeline.py).
"""

import re
import pytest
from src.pipeline import CoreMLSupportAgent, HybridSupportAgent, run_support_agent

def test_pipeline_output_schema_conformance():
    query = "Where is my package? It was supposed to be delivered today."
    result = run_support_agent(query, top_k=3)

    required_keys = [
        "intent",
        "intent_confidence",
        "retrieved_cases",
        "reply",
        "decision",
        "escalation_probability",
        "reason",
        "evidence_ids",
        "response_source",
        "latency_ms",
    ]
    for key in required_keys:
        assert key in result, f"Missing required key: {key}"

    assert isinstance(result["intent"], str)
    assert isinstance(result["intent_confidence"], float)
    assert isinstance(result["retrieved_cases"], list)
    assert len(result["retrieved_cases"]) <= 3
    assert isinstance(result["reply"], str)
    assert len(result["reply"].strip()) > 0
    assert not re.search(r"(@\d+\b|\^[A-Za-z]{1,4}\b)", result["reply"])
    assert result["decision"] in ["AUTO_HANDLE", "ESCALATE"]
    assert 0.0 <= result["escalation_probability"] <= 1.0
    assert isinstance(result["reason"], str)
    assert result["latency_ms"] >= 0.0

def test_pipeline_retrieved_case_structure():
    query = "How do I return a broken coffee mug?"
    result = run_support_agent(query, top_k=2)

    assert len(result["retrieved_cases"]) > 0
    case = result["retrieved_cases"][0]
    assert "conversation_id" in case
    assert "similarity_score" in case
    assert "intent" in case
    assert "customer_problem" in case
    assert "brand_response" in case

def test_pipeline_safety_escalation_flow():
    query = "My seller account was hacked and all money stolen! Will take legal action."
    result = run_support_agent(query, top_k=3)

    assert result["decision"] == "ESCALATE"
    assert "reply" in result
    assert "account" in result["reply"].lower() or "escalat" in result["reply"].lower()

def test_pipeline_blank_message_handling():
    result = run_support_agent("")
    assert result["decision"] == "AUTO_HANDLE"
    assert "intent" in result
    assert len(result["reply"]) > 0


def test_synthesis_rejects_truncated_thread_splits():
    from src.generate_response import synthesize_from_cases

    cases = [
        {
            "conversation_id": "conv_trunc",
            "similarity_score": 0.9,
            "intent": "ORDER_DELIVERY_AND_TRACKING",
            "customer_problem": "Where is my parcel?",
            "brand_response": "@11111 Sorry for the wait, we will be 1/2",
            "resolution_status": "resolved_guidance_provided",
            "has_url": False,
        }
    ]
    res = synthesize_from_cases("Where is my parcel?", "ORDER_DELIVERY_AND_TRACKING", cases, 0.95)
    assert not res.reply.endswith("1/2")
    assert res.response_source == "intent_policy_template"
