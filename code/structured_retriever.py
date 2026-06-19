"""
structured_retriever.py
-----------------------
Retrieves relevant evidence requirements and few-shot examples using
exact-match structured filtering on claim_object / issue_type.

Includes a fallback to "all" category rules if claim_object is unrecognized,
with an explicit unmatched_category flag.
"""

import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Canonical allowed values from problem statement
ALLOWED_CLAIM_OBJECTS = {"car", "laptop", "package"}

ALLOWED_ISSUE_TYPES = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part",
    "missing_part", "torn_packaging", "crushed_packaging",
    "water_damage", "stain", "none", "unknown"
}

OBJECT_PARTS = {
    "car": {
        "front_bumper", "rear_bumper", "door", "hood", "windshield",
        "side_mirror", "headlight", "taillight", "fender",
        "quarter_panel", "body", "unknown"
    },
    "laptop": {
        "screen", "keyboard", "trackpad", "hinge", "lid",
        "corner", "port", "base", "body", "unknown"
    },
    "package": {
        "box", "package_corner", "package_side", "seal",
        "label", "contents", "item", "unknown"
    }
}

ALLOWED_RISK_FLAGS = {
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required"
}

ALLOWED_SEVERITIES = {"none", "low", "medium", "high", "unknown"}
ALLOWED_CLAIM_STATUSES = {"supported", "contradicted", "not_enough_information"}


class StructuredRetriever:
    """Fetches evidence requirements and few-shot examples via structured filters."""

    def __init__(self, dataset_dir: str):
        self.dataset_dir = Path(dataset_dir)
        self._load_evidence_requirements()
        self._load_user_history()

    def _load_evidence_requirements(self):
        """Load and index evidence_requirements.csv by claim_object."""
        req_path = self.dataset_dir / "evidence_requirements.csv"
        self.evidence_df = pd.read_csv(req_path)

        # Build lookup: claim_object -> list of requirement dicts
        self.requirements_by_object: Dict[str, List[Dict]] = {}
        for _, row in self.evidence_df.iterrows():
            obj = row["claim_object"].strip().lower()
            entry = {
                "requirement_id": row["requirement_id"],
                "applies_to": row["applies_to"],
                "minimum_image_evidence": row["minimum_image_evidence"],
            }
            self.requirements_by_object.setdefault(obj, []).append(entry)

    def _load_user_history(self):
        """Load and index user_history.csv by user_id."""
        hist_path = self.dataset_dir / "user_history.csv"
        self.history_df = pd.read_csv(hist_path)
        self.history_by_user: Dict[str, Dict] = {}
        for _, row in self.history_df.iterrows():
            self.history_by_user[row["user_id"]] = row.to_dict()

    def get_evidence_requirements(self, claim_object: str) -> Tuple[List[Dict], bool]:
        """
        Retrieve evidence requirements for a given claim_object.

        Returns:
            (list_of_requirements, is_fallback)
            If claim_object is unrecognized, falls back to "all" category
            and sets is_fallback=True.
        """
        obj = claim_object.strip().lower()
        is_fallback = False

        if obj not in ALLOWED_CLAIM_OBJECTS:
            is_fallback = True

        # Always include "all" category rules
        all_rules = self.requirements_by_object.get("all", [])

        # Get object-specific rules
        if not is_fallback:
            specific_rules = self.requirements_by_object.get(obj, [])
        else:
            specific_rules = []

        combined = specific_rules + all_rules
        return combined, is_fallback

    def get_user_history(self, user_id: str) -> Optional[Dict]:
        """Retrieve user history context. Returns None if user_id not found."""
        return self.history_by_user.get(user_id)

    def format_evidence_context(self, claim_object: str) -> Tuple[str, bool]:
        """
        Format evidence requirements as a readable string for the VLM prompt.

        Returns:
            (formatted_string, is_fallback)
        """
        requirements, is_fallback = self.get_evidence_requirements(claim_object)

        if not requirements:
            return "No specific evidence requirements found.", is_fallback

        lines = ["=== EVIDENCE REQUIREMENTS ==="]
        for req in requirements:
            lines.append(
                f"- [{req['requirement_id']}] ({req['applies_to']}): "
                f"{req['minimum_image_evidence']}"
            )
        return "\n".join(lines), is_fallback

    def format_user_history_context(self, user_id: str) -> str:
        """Format user history as a readable string for the VLM prompt."""
        history = self.get_user_history(user_id)

        if history is None:
            return "No prior claim history found for this user."

        lines = ["=== USER HISTORY ==="]
        lines.append(f"- User ID: {history.get('user_id', 'unknown')}")
        lines.append(f"- Past Claims: {history.get('past_claim_count', 0)}")
        lines.append(f"- Accepted: {history.get('accept_claim', 0)}")
        lines.append(f"- Manual Review: {history.get('manual_review_claim', 0)}")
        lines.append(f"- Rejected: {history.get('rejected_claim', 0)}")
        lines.append(f"- Last 90 Days Claims: {history.get('last_90_days_claim_count', 0)}")
        lines.append(f"- History Flags: {history.get('history_flags', 'none')}")
        lines.append(f"- Summary: {history.get('history_summary', 'N/A')}")

        return "\n".join(lines)

    def get_allowed_parts_for_object(self, claim_object: str) -> List[str]:
        """Return the allowed object_part values for a given claim_object."""
        obj = claim_object.strip().lower()
        return sorted(OBJECT_PARTS.get(obj, OBJECT_PARTS.get("car", set())))


def load_few_shot_examples(
    sample_csv_path: str,
    claim_object: str,
    exclude_indices: Optional[List[int]] = None,
    max_examples: int = 3
) -> List[Dict]:
    """
    Load few-shot examples from the sample_claims.csv (few-shot split only).

    Filters by claim_object and returns up to max_examples rows,
    excluding any indices in the held-out eval set.
    """
    df = pd.read_csv(sample_csv_path)

    if exclude_indices:
        df = df.drop(index=[i for i in exclude_indices if i in df.index])

    # Filter by claim_object
    obj = claim_object.strip().lower()
    filtered = df[df["claim_object"].str.strip().str.lower() == obj]

    if filtered.empty:
        # Fallback: return any examples if no match
        filtered = df.head(max_examples)

    examples = []
    for _, row in filtered.head(max_examples).iterrows():
        examples.append({
            "user_claim": row.get("user_claim", ""),
            "claim_object": row.get("claim_object", ""),
            "claim_status": row.get("claim_status", ""),
            "issue_type": row.get("issue_type", ""),
            "object_part": row.get("object_part", ""),
            "severity": row.get("severity", ""),
            "risk_flags": row.get("risk_flags", ""),
            "evidence_standard_met": row.get("evidence_standard_met", ""),
            "evidence_standard_met_reason": row.get("evidence_standard_met_reason", ""),
            "claim_status_justification": row.get("claim_status_justification", ""),
            "supporting_image_ids": row.get("supporting_image_ids", ""),
            "valid_image": row.get("valid_image", ""),
        })

    return examples


def format_few_shot_prompt(examples: List[Dict]) -> str:
    """Format few-shot examples into a prompt section."""
    if not examples:
        return ""

    lines = ["=== FEW-SHOT EXAMPLES (for reference) ==="]
    for i, ex in enumerate(examples, 1):
        lines.append(f"\n--- Example {i} ---")
        lines.append(f"Claim: {ex.get('user_claim', '')[:200]}...")
        lines.append(f"Object: {ex.get('claim_object', '')}")
        lines.append(f"Status: {ex.get('claim_status', '')}")
        lines.append(f"Issue Type: {ex.get('issue_type', '')}")
        lines.append(f"Object Part: {ex.get('object_part', '')}")
        lines.append(f"Severity: {ex.get('severity', '')}")
        lines.append(f"Risk Flags: {ex.get('risk_flags', '')}")
        lines.append(f"Evidence Met: {ex.get('evidence_standard_met', '')}")
        lines.append(f"Reason: {ex.get('evidence_standard_met_reason', '')}")
        lines.append(f"Justification: {ex.get('claim_status_justification', '')}")

    return "\n".join(lines)
