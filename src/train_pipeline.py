"""
Unified Core ML Training & Calibration Pipeline (@AmazonHelp).

Executes the entire reproducible Core ML training workflow end-to-end:
  1. Train Intent Classifier (TF-IDF + Balanced Multinomial Logistic Regression)
  2. Build Historical Retrieval Index (Hybrid Word+Char TF-IDF + LSA TruncatedSVD)
  3. Train Escalation Risk Classifier (TF-IDF + Balanced Logistic Regression)
  4. Calibrate Multi-Signal Routing Thresholds on Quarantined Validation Pool

All stages strictly enforce zero overlap with data/processed/golden_evaluation_set.jsonl.
"""

import os
import sys
import time

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath("."))

from src.build_knowledge_base import build_knowledge_base
from src.escalation_policy import clear_escalation_caches
from src.pipeline import clear_agent_cache
from src.predict_intent import clear_model_cache
from src.retrieve_resolutions import clear_retriever_cache
from src.train_classical_baseline import train_and_evaluate as train_intent_classifier
from src.train_escalation_model import train_escalation_model
from src.tune_escalation_thresholds import (
    extract_validation_signals,
    load_quarantined_validation_pool,
    run_grid_calibration,
)


def run_full_training_pipeline() -> None:
    t0 = time.time()
    print("=" * 80)
    print("END-TO-END CORE ML TRAINING & CALIBRATION PIPELINE")
    print("=" * 80)

    # Clear any cached singletons prior to retraining
    clear_model_cache()
    clear_retriever_cache()
    clear_escalation_caches()
    clear_agent_cache()

    print("\n[STAGE 1/4] Training Core ML Intent Classifier...")
    train_intent_classifier()

    print("\n[STAGE 2/4] Building Core ML Hybrid TF-IDF + LSA Retrieval Index...")
    build_knowledge_base()

    print("\n[STAGE 3/4] Training Core ML Escalation Risk Classifier...")
    train_escalation_model()

    print("\n[STAGE 4/4] Calibrating Multi-Signal Escalation Thresholds...")
    val_records = load_quarantined_validation_pool(sample_size_per_intent=50)
    enriched = extract_validation_signals(val_records)
    run_grid_calibration(enriched)

    print("\n" + "=" * 80)
    print(f"[SUCCESS] Full Core ML pipeline trained and calibrated in {time.time() - t0:.2f}s")
    print("=" * 80)


if __name__ == "__main__":
    run_full_training_pipeline()
