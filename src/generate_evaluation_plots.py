"""
Generate Publication-Ready Core ML Evaluation Figures.

Generates 4 clean, high-resolution figures in reports/figures/:
  1. fig1_baseline_comparison.png: 3-Way System Performance Comparison.
  2. fig2_intent_confusion_matrix.png: 10-Class Intent Confusion Heatmap.
  3. fig3_retrieval_performance.png: Core ML Hybrid TF-IDF + LSA Retrieval Metrics.
  4. fig4_core_ml_synthesis_quality.png: Deterministic Response Synthesis Scorecard.
  5. fig5_escalation_confusion_matrix.png: 2x2 Routing Safety Confusion Matrix.
"""

import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath("."))

HARNESS_JSON_PATH = "data/analysis/comprehensive_evaluation_harness.json"
MAJORITY_PATH = "data/analysis/baseline_majority_metrics.json"
CLASSICAL_PATH = "data/analysis/baseline_logistic_regression_metrics.json"
FIGURES_DIR = "reports/figures"

sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 15,
})


def generate_plots(harness_path: str = HARNESS_JSON_PATH, output_dir: str = FIGURES_DIR):
    if not os.path.exists(harness_path):
        raise FileNotFoundError(f"Evaluation harness missing at {harness_path}. Run evaluate_harness.py first.")

    os.makedirs(output_dir, exist_ok=True)
    with open(harness_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    b1_acc, b1_macro_f1, b1_weighted_f1 = 14.0, 2.46, 3.44
    if os.path.exists(MAJORITY_PATH):
        with open(MAJORITY_PATH, "r", encoding="utf-8") as f:
            b1 = json.load(f)["metrics"]
            b1_acc, b1_macro_f1, b1_weighted_f1 = b1["accuracy"] * 100, b1["macro_f1"] * 100, b1["weighted_f1"] * 100

    b2_acc, b2_macro_f1, b2_weighted_f1 = 90.5, 91.27, 90.5
    if os.path.exists(CLASSICAL_PATH):
        with open(CLASSICAL_PATH, "r", encoding="utf-8") as f:
            b2 = json.load(f)["golden_set_performance"]
            b2_acc, b2_macro_f1, b2_weighted_f1 = b2["accuracy"] * 100, b2["macro_f1"] * 100, b2["weighted_f1"] * 100

    # Figure 1: 3-Way Comparison
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
    systems = ["Baseline 1\n(Majority)", "Baseline 2\n(TF-IDF + LogReg)", "Core ML\nSupport Agent"]
    accuracies = [b1_acc, b2_acc, data["dimension_1_intent_classification"]["accuracy"] * 100]
    macro_f1s = [b1_macro_f1, b2_macro_f1, data["dimension_1_intent_classification"]["macro_f1"] * 100]
    weighted_f1s = [b1_weighted_f1, b2_weighted_f1, data["dimension_1_intent_classification"]["weighted_f1"] * 100]

    x = np.arange(len(systems))
    width = 0.25
    rects1 = ax.bar(x - width, accuracies, width, label="Accuracy (%)", color="#4A90E2", edgecolor="black", alpha=0.9)
    rects2 = ax.bar(x, macro_f1s, width, label="Macro F1 (%)", color="#50E3C2", edgecolor="black", alpha=0.9)
    rects3 = ax.bar(x + width, weighted_f1s, width, label="Weighted F1 (%)", color="#B8E986", edgecolor="black", alpha=0.9)

    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_title("Core ML System Performance Comparison (Golden Set N=200)", fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.legend(loc="upper left", frameon=True)

    for rects in (rects1, rects2, rects3):
        for rect in rects:
            h = rect.get_height()
            ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig1_baseline_comparison.png"))
    plt.close()

    # Figure 2: Intent Confusion Matrix
    fig, ax = plt.subplots(figsize=(11, 9), dpi=300)
    cm = np.array(data["dimension_1_intent_classification"]["confusion_matrix"])
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    intents = data["dimension_1_intent_classification"]["taxonomy_intents"]
    short_labels = [i.replace("_", " ").title() for i in intents]
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=short_labels, yticklabels=short_labels,
                cbar_kws={"label": "Normalized Proportion (Recall)"}, ax=ax)
    ax.set_xlabel("Predicted Intent", fontweight="bold", labelpad=10)
    ax.set_ylabel("Ground Truth Intent", fontweight="bold", labelpad=10)
    ax.set_title("Core ML Intent Classification Normalized Confusion Matrix (N = 200)", fontweight="bold", pad=15)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig2_intent_confusion_matrix.png"))
    plt.close()

    # Figure 3: Retrieval Performance
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ret = data["dimension_2_retrieval_quality"]
    ret_labels = ["Hit@1", "Hit@3", "Hit@5", "MRR", "Intent Relevance"]
    ret_values = [
        ret["hit_at_1"] * 100,
        ret["hit_at_3"] * 100,
        ret["hit_at_5"] * 100,
        ret["mean_reciprocal_rank"] * 100,
        ret["top3_intent_relevance_rate"] * 100,
    ]
    colors = ["#3498DB", "#2ECC71", "#1ABC9C", "#9B59B6", "#F39C12"]
    bars = ax.bar(ret_labels, ret_values, color=colors, edgecolor="black", width=0.55, alpha=0.9)
    ax.set_ylabel("Percentage (%) / MRR x 100", fontweight="bold")
    ax.set_title("Core ML Retrieval Benchmarks (Hybrid TF-IDF + LSA, N=200)", fontweight="bold", pad=15)
    ax.set_ylim(0, 105)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig3_retrieval_performance.png"))
    plt.close()

    # Figure 4: Core ML Response Synthesis Quality
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=300)
    syn = data["dimension_3_response_synthesis_quality"]
    syn_labels = ["Evidence\nCitation", "Conciseness\n(<=65 words)", "Zero-PII\nSafety", "Precedent\nSynthesis"]
    syn_values = [
        syn["evidence_citation_rate"] * 100,
        syn["conciseness_rate"] * 100,
        syn["zero_pii_leak_rate"] * 100,
        syn["precedent_synthesis_rate"] * 100,
    ]
    syn_colors = ["#2ECC71", "#3498DB", "#9B59B6", "#E67E22"]
    bars = ax.bar(syn_labels, syn_values, color=syn_colors, edgecolor="black", width=0.5, alpha=0.9)
    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_title(
        f"Core ML Response Synthesis Quality (Avg Latency: {syn['average_end_to_end_latency_ms']:.1f} ms)",
        fontweight="bold",
        pad=15,
    )
    ax.set_ylim(0, 112)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig4_core_ml_synthesis_quality.png"))
    plt.close()

    # Figure 5: Escalation Confusion Matrix
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    esc_cm = data["dimension_4_escalation_routing"]["confusion_matrix"]
    matrix_2x2 = np.array([
        [esc_cm["true_auto_handle"], esc_cm["false_escalate"]],
        [esc_cm["false_auto_handle"], esc_cm["true_escalate"]],
    ])
    group_names = [
        "True Auto-Handle\n(Safe Automation)",
        "False Escalate\n(Conservative Margin)",
        "False Auto-Handle\n(Critical Risk)",
        "True Escalate\n(Safety Guardrail)",
    ]
    group_counts = [f"{val}" for val in matrix_2x2.flatten()]
    group_percentages = [f"{val / matrix_2x2.sum() * 100:.1f}%" for val in matrix_2x2.flatten()]
    labels = np.asarray([f"{v1}\n{v2}\n({v3})" for v1, v2, v3 in zip(group_names, group_counts, group_percentages)]).reshape(2, 2)
    sns.heatmap(matrix_2x2, annot=labels, fmt="", cmap="Purples", cbar=False, ax=ax,
                xticklabels=["Pred AUTO_HANDLE", "Pred ESCALATE"],
                yticklabels=["Actual AUTO_HANDLE", "Actual ESCALATE"])
    ax.set_title("Core ML Escalation Decision Matrix (N = 200)", fontweight="bold", pad=15)
    ax.set_ylabel("Ground Truth Annotation", fontweight="bold")
    ax.set_xlabel("System Routing Decision", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig5_escalation_confusion_matrix.png"))
    plt.close()

    print(f"[SUCCESS] All 5 Core ML figures generated in {output_dir}")


if __name__ == "__main__":
    generate_plots()
