"""
FastAPI Web Application & Serverless Entrypoint (Render & Vercel Compatible).

Serves:
  - Interactive Core ML Support Assistant Dashboard UI (`GET /`)
  - Health & Model Status (`GET /health`)
  - Evaluation Benchmark Metrics (`GET /api/metrics`)
  - Single Inquiry Core ML Analysis (`POST /api/analyze`, `POST /api/predict`)
  - Batch Triage (`POST /api/batch`)
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Ensure relative model/data paths resolve when launched from any working directory
if not (Path.cwd() / "models").exists() and (BASE_DIR / "models").exists():
    os.chdir(BASE_DIR)

from src.pipeline import CoreMLSupportAgent

app = FastAPI(
    title="Customer Support Assistant (Core ML)",
    description=(
        "Pure Core ML customer support triage, hybrid TF-IDF + LSA precedent retrieval, "
        "escalation risk routing, and grounded response synthesis (@AmazonHelp). Zero LLMs."
    ),
    version="2.0.0",
)

cors_origins_env = os.environ.get("CORS_ORIGINS", "*").strip()
allowed_origins = ["*"] if cors_origins_env == "*" else [o.strip() for o in cors_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_agent_instance: Optional[CoreMLSupportAgent] = None


def get_agent() -> CoreMLSupportAgent:
    """Lazy-load and cache CoreMLSupportAgent singleton."""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = CoreMLSupportAgent()
    return _agent_instance


class AnalyzeRequest(BaseModel):
    message: str = Field(..., min_length=0, max_length=2000, description="Incoming customer support inquiry.")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of historical precedents to retrieve.")
    include_signals: bool = Field(default=True, description="Include detailed ML routing signals.")


class BatchAnalyzeRequest(BaseModel):
    messages: List[str] = Field(..., min_length=1, max_length=50, description="Batch of customer inquiries (max 50).")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of historical precedents per message.")


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    """Serve the interactive Core ML Support Assistant web dashboard."""
    html_path = BASE_DIR / "static" / "index.html"
    if not html_path.exists():
        return JSONResponse({"message": "Core ML Customer Support API is running. Visit /docs for OpenAPI spec."})
    return FileResponse(html_path, media_type="text/html")


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    """Healthcheck endpoint for Render, Vercel, and uptime monitors."""
    try:
        agent = get_agent()
        kb_size = agent.retriever.total_vectors
        return {
            "status": "healthy",
            "architecture": "core-ml-only",
            "llm_integrations": False,
            "knowledge_base_records": kb_size,
            "models": {
                "intent_classifier": "TF-IDF + Balanced Multinomial Logistic Regression",
                "retrieval_engine": "Hybrid Word+Char TF-IDF + TruncatedSVD LSA",
                "escalation_classifier": "TF-IDF + Balanced Logistic Regression + Safety Gates",
                "response_engine": "Core ML Precedent Re-Ranker + Policy Synthesis",
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model initialization error: {exc}")


@app.get("/api/metrics")
async def get_benchmark_metrics() -> Dict[str, Any]:
    """Return latest Core ML evaluation metrics from data/analysis/."""
    harness_path = BASE_DIR / "data" / "analysis" / "comprehensive_evaluation_harness.json"
    kb_summary_path = BASE_DIR / "data" / "analysis" / "knowledge_base_summary.json"

    payload: Dict[str, Any] = {"available": False}
    if harness_path.exists():
        with open(harness_path, "r", encoding="utf-8") as f:
            harness = json.load(f)
        payload = {
            "available": True,
            "evaluation_timestamp": harness.get("evaluation_timestamp"),
            "total_evaluation_records": harness.get("total_evaluation_records"),
            "intent_classification": {
                k: v for k, v in harness.get("dimension_1_intent_classification", {}).items()
                if k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")
            },
            "retrieval_quality": harness.get("dimension_2_retrieval_quality", {}),
            "response_synthesis": harness.get("dimension_3_response_synthesis_quality", {}),
            "escalation_routing": {
                k: v for k, v in harness.get("dimension_4_escalation_routing", {}).items()
                if k in ("accuracy", "automation_rate", "auto_handle_metrics", "escalate_metrics", "confusion_matrix")
            },
        }
    if kb_summary_path.exists():
        with open(kb_summary_path, "r", encoding="utf-8") as f:
            payload["knowledge_base"] = json.load(f)
    return payload


@app.post("/api/analyze")
@app.post("/api/predict")
async def analyze_inquiry(request: AnalyzeRequest) -> Dict[str, Any]:
    """Analyze a single customer support inquiry using the Core ML pipeline."""
    agent = get_agent()
    return agent.process_message(
        customer_message=request.message,
        top_k=request.top_k,
        include_signals=request.include_signals,
    )


@app.post("/api/batch")
async def analyze_batch(request: BatchAnalyzeRequest) -> Dict[str, Any]:
    """Process a batch of customer support inquiries and summarize routing metrics."""
    agent = get_agent()
    results = [
        agent.process_message(msg, top_k=request.top_k, include_signals=False)
        for msg in request.messages
    ]
    auto_count = sum(1 for r in results if r["decision"] == "AUTO_HANDLE")
    esc_count = len(results) - auto_count
    avg_latency = round(sum(r["latency_ms"] for r in results) / len(results), 2) if results else 0.0
    return {
        "total": len(results),
        "auto_handle_count": auto_count,
        "escalate_count": esc_count,
        "average_latency_ms": avg_latency,
        "results": results,
    }
