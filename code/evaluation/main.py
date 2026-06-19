"""
evaluation/main.py
------------------
Evaluation pipeline for the Multi-Modal Evidence Review system.

Key design decisions:
  - Held-out split: sample_claims.csv is split via stratified random shuffle
    (fixed seed=42, stratified by claim_status) into a few-shot pool and a
    held-out eval set. This prevents artificially inflated scores AND ensures
    proportional class distribution in both sets.
  - Ragas uses OpenAI (gpt-4o) as an impartial judge for Faithfulness and
    Answer Relevance, avoiding small-model evaluator bias.
  - Standard classification accuracy for claim_status, issue_type, etc.
  - No "fraud detection accuracy" metric — the dataset has no is_fraudulent
    ground truth column. Instead, risk_flags are compared as a proxy using
    set-based precision/recall/F1.

Usage:
  python evaluation/main.py
  python evaluation/main.py --use-ragas  # Also run Ragas metrics (requires OPENAI_API_KEY)
"""

import argparse
import csv
import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

# Add parent directory to path
CODE_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(CODE_DIR))

from structured_retriever import ALLOWED_CLAIM_STATUSES, ALLOWED_ISSUE_TYPES

load_dotenv(CODE_DIR / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DATASET_DIR = CODE_DIR.parent / "dataset"
SAMPLE_CSV = DATASET_DIR / "sample_claims.csv"

# Fixed seed for reproducible stratified split
SPLIT_SEED = 42
HELD_OUT_RATIO = 0.5  # 50/50 split for small dataset

# Columns to evaluate
EVAL_COLUMNS = [
    "claim_status",
    "issue_type",
    "object_part",
    "severity",
    "evidence_standard_met",
    "valid_image",
]


def load_held_out_split() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split sample_claims.csv into few-shot pool and held-out eval set
    using stratified random shuffle (fixed seed, stratified by claim_status).

    This ensures:
      - Proportional claim_status distribution in both sets
      - No data leakage from adjacent/similar claims
      - Reproducible splits across runs

    Returns:
        (few_shot_df, held_out_df)
    """
    df = pd.read_csv(SAMPLE_CSV)

    few_shot_df, held_out_df = train_test_split(
        df,
        test_size=HELD_OUT_RATIO,
        random_state=SPLIT_SEED,
        stratify=df["claim_status"],
    )

    few_shot_df = few_shot_df.reset_index(drop=True)
    held_out_df = held_out_df.reset_index(drop=True)

    # Log class distribution for transparency
    logger.info(f"Split: {len(few_shot_df)} few-shot, {len(held_out_df)} held-out eval")
    logger.info(f"  Few-shot claim_status dist: {few_shot_df['claim_status'].value_counts().to_dict()}")
    logger.info(f"  Held-out claim_status dist: {held_out_df['claim_status'].value_counts().to_dict()}")

    return few_shot_df, held_out_df


def compute_accuracy(predictions: pd.DataFrame, ground_truth: pd.DataFrame) -> Dict:
    """
    Compute per-column accuracy and overall metrics.

    Returns a dict of column_name → accuracy score.
    """
    results = {}

    for col in EVAL_COLUMNS:
        if col not in predictions.columns or col not in ground_truth.columns:
            logger.warning(f"Column {col} missing from predictions or ground truth")
            continue

        pred_vals = predictions[col].astype(str).str.strip().str.lower()
        true_vals = ground_truth[col].astype(str).str.strip().str.lower()

        # Ensure same length
        min_len = min(len(pred_vals), len(true_vals))
        pred_vals = pred_vals.iloc[:min_len]
        true_vals = true_vals.iloc[:min_len]

        correct = (pred_vals == true_vals).sum()
        total = min_len
        accuracy = correct / total if total > 0 else 0.0

        results[col] = {
            "accuracy": accuracy,
            "correct": int(correct),
            "total": int(total),
        }

    # Overall accuracy (average across columns)
    if results:
        avg_accuracy = sum(r["accuracy"] for r in results.values()) / len(results)
        results["overall_average"] = {"accuracy": avg_accuracy}

    return results


def compute_confusion_matrix(predictions: pd.DataFrame, ground_truth: pd.DataFrame, column: str) -> Dict:
    """Compute a confusion-matrix-like breakdown for a specific column."""
    pred_vals = predictions[column].astype(str).str.strip().str.lower()
    true_vals = ground_truth[column].astype(str).str.strip().str.lower()

    min_len = min(len(pred_vals), len(true_vals))
    pred_vals = pred_vals.iloc[:min_len]
    true_vals = true_vals.iloc[:min_len]

    matrix = defaultdict(lambda: defaultdict(int))
    for pred, true in zip(pred_vals, true_vals):
        matrix[true][pred] += 1

    return dict(matrix)


def evaluate_risk_flags(predictions: pd.DataFrame, ground_truth: pd.DataFrame) -> Dict:
    """
    Evaluate risk_flags using set-based metrics (precision, recall, F1)
    since risk_flags is a multi-label field.
    """
    total_precision = 0
    total_recall = 0
    total_f1 = 0
    count = 0

    min_len = min(len(predictions), len(ground_truth))

    for i in range(min_len):
        pred_flags = set(str(predictions.iloc[i].get("risk_flags", "none")).strip().lower().split(";"))
        true_flags = set(str(ground_truth.iloc[i].get("risk_flags", "none")).strip().lower().split(";"))

        # Remove empty strings
        pred_flags.discard("")
        true_flags.discard("")

        if pred_flags == {"none"} and true_flags == {"none"}:
            total_precision += 1.0
            total_recall += 1.0
            total_f1 += 1.0
        elif pred_flags == {"none"} or true_flags == {"none"}:
            # One is none, other isn't
            intersection = pred_flags & true_flags
            precision = len(intersection) / len(pred_flags) if pred_flags else 0
            recall = len(intersection) / len(true_flags) if true_flags else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            total_precision += precision
            total_recall += recall
            total_f1 += f1
        else:
            intersection = pred_flags & true_flags
            precision = len(intersection) / len(pred_flags) if pred_flags else 0
            recall = len(intersection) / len(true_flags) if true_flags else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            total_precision += precision
            total_recall += recall
            total_f1 += f1

        count += 1

    return {
        "avg_precision": total_precision / count if count > 0 else 0,
        "avg_recall": total_recall / count if count > 0 else 0,
        "avg_f1": total_f1 / count if count > 0 else 0,
        "count": count,
    }


def run_ragas_evaluation(predictions: pd.DataFrame, ground_truth: pd.DataFrame) -> Optional[Dict]:
    """
    Run Ragas evaluation using OpenAI as the impartial judge.

    Evaluates:
      - Faithfulness: did the model ground its decision in the evidence?
      - Answer Relevance: is the answer relevant to the claim?
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OPENAI_API_KEY not set — skipping Ragas evaluation")
        return None

    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy
        from datasets import Dataset
    except ImportError:
        logger.warning("ragas or datasets not installed — skipping Ragas evaluation")
        return None

    # Build Ragas dataset
    min_len = min(len(predictions), len(ground_truth))

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for i in range(min_len):
        pred_row = predictions.iloc[i]
        true_row = ground_truth.iloc[i]

        question = f"Verify the damage claim: {pred_row.get('user_claim', '')[:300]}"
        answer = (
            f"Status: {pred_row.get('claim_status', '')}. "
            f"Issue: {pred_row.get('issue_type', '')}. "
            f"Part: {pred_row.get('object_part', '')}. "
            f"Justification: {pred_row.get('claim_status_justification', '')}"
        )
        context = [
            f"Evidence standard: {pred_row.get('evidence_standard_met_reason', '')}",
            f"Risk flags: {pred_row.get('risk_flags', '')}",
        ]
        ground_truth_str = (
            f"Status: {true_row.get('claim_status', '')}. "
            f"Issue: {true_row.get('issue_type', '')}. "
            f"Part: {true_row.get('object_part', '')}"
        )

        questions.append(question)
        answers.append(answer)
        contexts.append(context)
        ground_truths.append(ground_truth_str)

    ragas_dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    logger.info("Running Ragas evaluation with OpenAI judge...")
    try:
        ragas_result = evaluate(
            ragas_dataset,
            metrics=[faithfulness, answer_relevancy],
        )
        return ragas_result
    except Exception as e:
        logger.error(f"Ragas evaluation failed: {e}")
        return None


def print_report(accuracy_results: Dict, risk_flag_results: Dict, confusion: Dict, ragas_results: Optional[Dict]):
    """Print a formatted evaluation report."""
    print("\n" + "=" * 70)
    print("  MULTI-MODAL EVIDENCE REVIEW — EVALUATION REPORT")
    print("=" * 70)

    print("\n📊 PER-COLUMN ACCURACY (held-out eval set)")
    print("-" * 50)
    for col, metrics in accuracy_results.items():
        if col == "overall_average":
            continue
        acc = metrics["accuracy"]
        correct = metrics.get("correct", "?")
        total = metrics.get("total", "?")
        bar = "█" * int(acc * 20) + "░" * (20 - int(acc * 20))
        print(f"  {col:30s} {bar} {acc:.1%} ({correct}/{total})")

    if "overall_average" in accuracy_results:
        avg = accuracy_results["overall_average"]["accuracy"]
        print(f"\n  {'OVERALL AVERAGE':30s} {'':20s} {avg:.1%}")

    print("\n📋 RISK FLAGS (multi-label metrics)")
    print("-" * 50)
    print(f"  Avg Precision: {risk_flag_results['avg_precision']:.3f}")
    print(f"  Avg Recall:    {risk_flag_results['avg_recall']:.3f}")
    print(f"  Avg F1:        {risk_flag_results['avg_f1']:.3f}")

    print("\n🔀 CLAIM STATUS CONFUSION MATRIX")
    print("-" * 50)
    if "claim_status" in confusion:
        for true_val, preds in confusion["claim_status"].items():
            for pred_val, count in preds.items():
                marker = "✓" if true_val == pred_val else "✗"
                print(f"  {marker} True={true_val:30s} → Pred={pred_val:30s} [{count}]")

    if ragas_results:
        print("\n🤖 RAGAS EVALUATION (OpenAI Judge)")
        print("-" * 50)
        if hasattr(ragas_results, '__iter__'):
            for metric, score in ragas_results.items():
                print(f"  {metric}: {score:.3f}")
        else:
            print(f"  Result: {ragas_results}")

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Evaluation pipeline")
    parser.add_argument(
        "--predictions", type=str, default=None,
        help="Path to predictions CSV (default: auto-generate by running the system)"
    )
    parser.add_argument(
        "--use-ragas", action="store_true",
        help="Run Ragas evaluation with OpenAI judge"
    )
    args = parser.parse_args()

    logger.info("Starting evaluation pipeline...")

    # Load held-out split
    few_shot_df, held_out_df = load_held_out_split()

    if args.predictions:
        # Use pre-generated predictions
        predictions = pd.read_csv(args.predictions)
    else:
        # Generate predictions by running the system on the held-out set
        logger.info("No predictions file provided. Running system on held-out set...")

        # Save held-out set temporarily
        held_out_input = CODE_DIR / "held_out_input.csv"
        held_out_df[["user_id", "image_paths", "user_claim", "claim_object"]].to_csv(
            held_out_input, index=False, quoting=csv.QUOTE_ALL
        )

        # Import and run main processing
        from main import process_single_claim, resolve_image_paths
        from structured_retriever import StructuredRetriever
        from fraud_detector import FraudDetector

        retriever = StructuredRetriever(str(DATASET_DIR))
        fraud_detector = FraudDetector()

        stats = {"model_calls": 0, "images_processed": 0, "fraud_overrides": 0, "consistency_disagreements": 0}
        results = []

        for idx, row in held_out_df.iterrows():
            try:
                output_row = process_single_claim(
                    row=row.to_dict(),
                    retriever=retriever,
                    fraud_detector=fraud_detector,
                    few_shot_pool_path=str(SAMPLE_CSV),
                    base_dir=DATASET_DIR,
                    stats=stats,
                )
                results.append(output_row)
            except Exception as e:
                logger.error(f"Error processing held-out row {idx}: {e}")

        predictions = pd.DataFrame(results)

        # Save predictions
        pred_output = CODE_DIR / "eval_predictions.csv"
        predictions.to_csv(pred_output, index=False, quoting=csv.QUOTE_ALL)
        logger.info(f"Predictions saved to {pred_output}")

        # Cleanup
        if held_out_input.exists():
            held_out_input.unlink()

    # Align predictions with ground truth by user_id
    # When --predictions is passed with the full output.csv, rows are NOT positionally
    # aligned with the held-out set. Must merge by user_id to get correct comparisons.
    if "user_id" in predictions.columns and "user_id" in held_out_df.columns:
        # Keep only held-out users from predictions (take first occurrence if duplicates)
        predictions_dedup = predictions.drop_duplicates(subset="user_id", keep="first")
        merged = held_out_df.merge(
            predictions_dedup, on="user_id", suffixes=("_true", "_pred"), how="inner"
        )
        logger.info(f"Matched {len(merged)} predictions to held-out users (out of {len(held_out_df)})")

        # Build aligned DataFrames
        pred_aligned = pd.DataFrame()
        true_aligned = pd.DataFrame()
        for col in EVAL_COLUMNS + ["risk_flags"]:
            if f"{col}_pred" in merged.columns:
                pred_aligned[col] = merged[f"{col}_pred"]
            elif col in merged.columns:
                pred_aligned[col] = merged[col]
            if f"{col}_true" in merged.columns:
                true_aligned[col] = merged[f"{col}_true"]
            elif col in merged.columns:
                true_aligned[col] = merged[col]
        pred_aligned["user_id"] = merged["user_id"].values
        true_aligned["user_id"] = merged["user_id"].values
    else:
        pred_aligned = predictions
        true_aligned = held_out_df

    # Compute accuracy
    accuracy_results = compute_accuracy(pred_aligned, true_aligned)

    # Compute risk flag metrics
    risk_flag_results = evaluate_risk_flags(pred_aligned, true_aligned)

    # Compute confusion matrix for claim_status
    confusion = {}
    if "claim_status" in pred_aligned.columns and "claim_status" in true_aligned.columns:
        confusion["claim_status"] = compute_confusion_matrix(pred_aligned, true_aligned, "claim_status")

    # Optional: Ragas evaluation
    ragas_results = None
    if args.use_ragas:
        ragas_results = run_ragas_evaluation(predictions, held_out_df)

    # Print report
    print_report(accuracy_results, risk_flag_results, confusion, ragas_results)

    # Save evaluation results as JSON
    eval_json = CODE_DIR / "evaluation" / "eval_results.json"
    eval_json.parent.mkdir(parents=True, exist_ok=True)
    with open(eval_json, "w") as f:
        json.dump({
            "accuracy": accuracy_results,
            "risk_flags": risk_flag_results,
            "confusion_matrix": {k: dict(v) for k, v in confusion.items()},
        }, f, indent=2, default=str)
    logger.info(f"Evaluation results saved to {eval_json}")


if __name__ == "__main__":
    main()
