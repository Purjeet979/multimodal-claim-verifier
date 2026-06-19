"""
main.py
-------
Orchestrator for the Multi-Modal Evidence Review system.

Pipeline:
  1. Load claims.csv and supporting data
  2. For each claim:
     a. Run fraud detection on images (EXIF checks)
     b. Retrieve evidence requirements via structured filter
     c. Fetch few-shot examples from the designated pool
     d. Run Qwen2-VL with self-consistency check (2-pass)
     e. Apply deterministic fraud overrides
     f. Normalize and validate output
  3. Write output.csv

Usage:
  python main.py                          # Process dataset/claims.csv → output.csv
  python main.py --input sample           # Process dataset/sample_claims.csv → output_sample.csv
  python main.py --input claims --model Qwen/Qwen2-VL-2B-Instruct
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

# Add code directory to path
CODE_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(CODE_DIR))

from structured_retriever import (
    StructuredRetriever,
    load_few_shot_examples,
    format_few_shot_prompt,
    ALLOWED_CLAIM_STATUSES,
)
from fraud_detector import FraudDetector
from model_client import (
    build_system_prompt,
    run_self_consistency_check,
    apply_fraud_overrides,
)

# Load environment variables
load_dotenv(CODE_DIR / ".env")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(CODE_DIR / "run.log", mode="w"),
    ]
)
logger = logging.getLogger(__name__)

# Constants
DATASET_DIR = CODE_DIR.parent / "dataset"
SAMPLE_CSV = DATASET_DIR / "sample_claims.csv"
CLAIMS_CSV = DATASET_DIR / "claims.csv"

# Stratified split config (must match evaluation/main.py)
SPLIT_SEED = 42
HELD_OUT_RATIO = 0.5

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part", "claim_status",
    "claim_status_justification", "supporting_image_ids",
    "valid_image", "severity"
]


def resolve_image_paths(image_paths_str: str, base_dir: Path) -> List[str]:
    """Resolve semicolon-separated image paths to absolute paths."""
    paths = []
    for p in image_paths_str.split(";"):
        p = p.strip()
        if p:
            full_path = base_dir / p
            paths.append(str(full_path))
    return paths


def process_single_claim(
    row: Dict,
    retriever: StructuredRetriever,
    fraud_detector: FraudDetector,
    few_shot_pool_path: str,
    base_dir: Path,
    stats: Dict,
) -> Dict:
    """
    Process a single claim through the full pipeline.

    Returns a dict matching the OUTPUT_COLUMNS schema.
    """
    user_id = row["user_id"]
    image_paths_str = row["image_paths"]
    user_claim = row["user_claim"]
    claim_object = row["claim_object"]

    logger.info(f"Processing claim for {user_id} | object={claim_object}")

    # 1. Resolve image paths
    image_paths = resolve_image_paths(image_paths_str, base_dir)
    stats["images_processed"] += len(image_paths)

    # 2. Fraud detection (EXIF checks)
    fraud_result = fraud_detector.analyze_all_images(image_paths)
    logger.info(f"  Fraud signals: weak={fraud_result['weak_signals']}, strong={fraud_result['strong_signals']}")

    # 3. Retrieve evidence requirements (structured filter with fallback)
    evidence_context, is_fallback = retriever.format_evidence_context(claim_object)
    if is_fallback:
        logger.warning(f"  Unmatched claim_object '{claim_object}' — using fallback 'all' rules")

    # 4. Retrieve user history
    user_history_context = retriever.format_user_history_context(user_id)

    # 5. Load few-shot examples (from pre-computed stratified pool)
    few_shot_examples = load_few_shot_examples(
        few_shot_pool_path,
        claim_object,
        exclude_indices=None,  # Pool is already pre-filtered via stratified split
        max_examples=3,
    )
    few_shot_context = format_few_shot_prompt(few_shot_examples)

    # 6. Get allowed parts for this object type
    allowed_parts = retriever.get_allowed_parts_for_object(claim_object)

    # 7. Build system prompt
    system_prompt = build_system_prompt(
        claim_object=claim_object,
        evidence_context=evidence_context,
        user_history_context=user_history_context,
        few_shot_context=few_shot_context,
        fraud_summary=fraud_result.get("exif_summary", ""),
        allowed_parts=allowed_parts,
    )

    # 8. Run self-consistency check (2-pass inference)
    stats["model_calls"] += 2
    result = run_self_consistency_check(
        image_paths=image_paths,
        user_claim=user_claim,
        system_prompt=system_prompt,
        claim_object=claim_object,
    )

    # 9. Apply deterministic fraud overrides
    result = apply_fraud_overrides(result, fraud_result)

    # 10. Build output row
    output_row = {
        "user_id": user_id,
        "image_paths": image_paths_str,
        "user_claim": user_claim,
        "claim_object": claim_object,
        "evidence_standard_met": str(result.get("evidence_standard_met", False)).lower(),
        "evidence_standard_met_reason": result.get("evidence_standard_met_reason", ""),
        "risk_flags": result.get("risk_flags", "none"),
        "issue_type": result.get("issue_type", "unknown"),
        "object_part": result.get("object_part", "unknown"),
        "claim_status": result.get("claim_status", "not_enough_information"),
        "claim_status_justification": result.get("claim_status_justification", ""),
        "supporting_image_ids": result.get("supporting_image_ids", "none"),
        "valid_image": str(result.get("valid_image", False)).lower(),
        "severity": result.get("severity", "unknown"),
    }

    return output_row


def main():
    parser = argparse.ArgumentParser(description="Multi-Modal Evidence Review System")
    parser.add_argument(
        "--input", choices=["claims", "sample"], default="claims",
        help="Which input file to process (default: claims)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output CSV path (default: output.csv or output_sample.csv)"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Override model name (e.g., Qwen/Qwen2-VL-2B-Instruct)"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N claims (for testing)"
    )
    args = parser.parse_args()

    # Select input file
    if args.input == "sample":
        input_csv = SAMPLE_CSV
        default_output = CODE_DIR / "output_sample.csv"
    else:
        input_csv = CLAIMS_CSV
        default_output = CODE_DIR.parent / "output.csv"

    output_csv = Path(args.output) if args.output else default_output

    logger.info(f"Input: {input_csv}")
    logger.info(f"Output: {output_csv}")
    logger.info(f"Dataset dir: {DATASET_DIR}")

    # Override model if specified
    if args.model:
        os.environ["QWEN_MODEL_NAME"] = args.model

    # Initialize components
    retriever = StructuredRetriever(str(DATASET_DIR))
    fraud_detector = FraudDetector()

    # Pre-compute stratified few-shot pool (must match evaluation/main.py)
    sample_df = pd.read_csv(SAMPLE_CSV)
    few_shot_df, _ = train_test_split(
        sample_df,
        test_size=HELD_OUT_RATIO,
        random_state=SPLIT_SEED,
        stratify=sample_df["claim_status"],
    )
    few_shot_pool_path = CODE_DIR / "few_shot_pool.csv"
    few_shot_df.to_csv(few_shot_pool_path, index=False, quoting=csv.QUOTE_ALL)
    logger.info(f"Few-shot pool: {len(few_shot_df)} examples saved to {few_shot_pool_path}")

    # Read input CSV
    df = pd.read_csv(input_csv)
    if args.limit:
        df = df.head(args.limit)

    logger.info(f"Processing {len(df)} claims...")

    # Track stats
    stats = {
        "model_calls": 0,
        "images_processed": 0,
        "fraud_overrides": 0,
        "consistency_disagreements": 0,
        "start_time": time.time(),
    }

    # Process each claim
    results = []
    for idx, row in df.iterrows():
        try:
            output_row = process_single_claim(
                row=row.to_dict(),
                retriever=retriever,
                fraud_detector=fraud_detector,
                few_shot_pool_path=str(few_shot_pool_path),
                base_dir=DATASET_DIR,
                stats=stats,
            )
            results.append(output_row)
            logger.info(
                f"  [{idx+1}/{len(df)}] {row.get('user_id', '?')} -> "
                f"status={output_row.get('claim_status', '?')}, "
                f"issue={output_row.get('issue_type', '?')}, "
                f"severity={output_row.get('severity', '?')}"
            )
        except Exception as e:
            logger.error(f"  [{idx+1}/{len(df)}] Error processing {row.get('user_id', '?')}: {e}")
            # Write a safe fallback row
            results.append({
                "user_id": row.get("user_id", ""),
                "image_paths": row.get("image_paths", ""),
                "user_claim": row.get("user_claim", ""),
                "claim_object": row.get("claim_object", ""),
                "evidence_standard_met": "false",
                "evidence_standard_met_reason": f"Processing error: {str(e)}",
                "risk_flags": "manual_review_required",
                "issue_type": "unknown",
                "object_part": "unknown",
                "claim_status": "not_enough_information",
                "claim_status_justification": "Automated review encountered an error. Manual review required.",
                "supporting_image_ids": "none",
                "valid_image": "false",
                "severity": "unknown",
            })

    # Write output CSV
    output_df = pd.DataFrame(results, columns=OUTPUT_COLUMNS)
    output_df.to_csv(output_csv, index=False, quoting=csv.QUOTE_ALL)
    logger.info(f"Output written to {output_csv}")

    # Print stats
    elapsed = time.time() - stats["start_time"]
    logger.info("=== STATS ===")
    logger.info(f"  Claims processed: {len(results)}")
    logger.info(f"  Model calls: {stats['model_calls']}")
    logger.info(f"  Images processed: {stats['images_processed']}")
    logger.info(f"  Total time: {elapsed:.1f}s")
    logger.info(f"  Avg time per claim: {elapsed/max(len(results),1):.1f}s")


if __name__ == "__main__":
    main()
