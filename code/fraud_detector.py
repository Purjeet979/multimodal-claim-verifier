"""
fraud_detector.py
-----------------
Image authenticity checks for damage claim verification.

Signal hierarchy and MUTUALLY EXCLUSIVE paths:

  PATH A — EXIF PRESENT:
    Can check software tags, timestamps, GPS.
    - "software tag" alone = weak signal (trivially bypassed via screenshot)
    - "old timestamp" alone = weak signal
    - "software tag + old timestamp" together = STRONG signal → deterministic override

  PATH B — EXIF STRIPPED:
    Software tags and timestamps are ABSENT (they are EXIF fields).
    - Stripped EXIF alone = weak signal (WhatsApp/Instagram strip routinely)
    - Cannot combine with software/timestamp checks (they don't exist)

  SCREENSHOT DETECTION:
    Detected via image dimensions/DPI heuristics, independent of EXIF.

Design rationale:
  - WhatsApp/Instagram/most upload pipelines routinely strip EXIF → treating
    stripped metadata as hard fraud flag would flood legit claims with false positives.
  - Software tags (Photoshop/Snapseed) are trivially defeated by screenshotting →
    cannot be primary fraud signal, only supporting evidence.
  - The old triple combo (stripped + software + timestamp) was logically impossible
    because stripped EXIF means software/timestamp tags don't exist. Fixed to use
    mutually exclusive paths.
"""

import os
from pathlib import Path
from typing import Dict, List, Set, Tuple
from datetime import datetime, timedelta

try:
    import exifread
    EXIFREAD_AVAILABLE = True
except ImportError:
    EXIFREAD_AVAILABLE = False

from PIL import Image
from PIL.ExifTags import TAGS


# Known editing software signatures (weak signal — easily bypassed via screenshot)
EDITING_SOFTWARE_KEYWORDS = {
    "photoshop", "gimp", "snapseed", "lightroom", "canva",
    "picsart", "vsco", "afterlight", "pixlr", "fotor",
    "paint.net", "affinity", "capture one", "darktable"
}

# Known screenshot indicators
SCREENSHOT_INDICATORS = {
    "screenshot", "screen capture", "snipping tool", "greenshot",
    "sharex", "flameshot"
}

# Common phone screenshot resolutions (width x height)
COMMON_SCREENSHOT_ASPECTS = {
    (1080, 1920), (1080, 2340), (1080, 2400), (1170, 2532),
    (1284, 2778), (1440, 2560), (1440, 3200), (750, 1334),
    (828, 1792), (1125, 2436),
}


class FraudDetector:
    """
    Detects image authenticity signals for damage claim verification.

    Uses two mutually exclusive paths based on EXIF presence:
    - Path A (EXIF present): can check software tags + timestamps
    - Path B (EXIF stripped): only notes the absence, cannot check tags/timestamps
    """

    def analyze_image(self, image_path: str) -> Dict:
        """
        Analyze a single image for authenticity signals.

        Returns a dict with:
          - weak_signals: list of weak individual signals found
          - strong_signals: list of strong combined signals
          - risk_flags: set of risk_flag values to add
          - requires_override: bool — True if deterministic override should apply
          - override_reason: str — explanation if override triggered
          - exif_summary: str — human-readable EXIF analysis
        """
        result = {
            "weak_signals": [],
            "strong_signals": [],
            "risk_flags": set(),
            "requires_override": False,
            "override_reason": "",
            "exif_summary": "",
        }

        if not os.path.exists(image_path):
            result["risk_flags"].add("damage_not_visible")
            result["exif_summary"] = "Image file not found."
            return result

        try:
            # Extract EXIF data
            pil_exif = self._extract_pil_exif(image_path)
            detailed_exif = self._extract_exifread(image_path)
            total_tags = len(pil_exif) + len(detailed_exif)

            # Screenshot detection (independent of EXIF — uses image properties)
            is_screenshot = self._check_screenshot_indicators(
                pil_exif, detailed_exif, image_path
            )
            if is_screenshot:
                result["weak_signals"].append("screenshot_detected")
                result["risk_flags"].add("non_original_image")

            # === MUTUALLY EXCLUSIVE PATHS ===

            if total_tags < 5:
                # PATH B: EXIF is stripped/minimal
                # Cannot check software tags or timestamps — they don't exist.
                result["weak_signals"].append("exif_stripped")
                result["exif_summary"] = (
                    "EXIF metadata is stripped or minimal "
                    "(weak signal — common in mobile uploads via WhatsApp, "
                    "Instagram, etc.)"
                )

            else:
                # PATH A: EXIF is present — can inspect software and timestamps
                editing_software = self._check_editing_software(pil_exif, detailed_exif)
                timestamp_info = self._check_timestamp(pil_exif, detailed_exif)

                exif_parts = []

                # Weak signal: editing software alone
                if editing_software:
                    result["weak_signals"].append(
                        f"editing_software:{editing_software}"
                    )
                    exif_parts.append(
                        f"Editing software detected: {editing_software} "
                        f"(weak signal — easily bypassed via screenshot)"
                    )

                # Weak signal: old timestamp alone
                if timestamp_info["is_old"]:
                    result["weak_signals"].append(
                        f"old_timestamp:{timestamp_info.get('age_description', 'unknown')}"
                    )
                    exif_parts.append(
                        f"Image timestamp: {timestamp_info.get('age_description')} "
                        f"(weak signal alone)"
                    )

                # === STRONG SIGNAL: software + old timestamp co-occur ===
                # This is the only valid strong combination when EXIF is present.
                if editing_software and timestamp_info["is_old"]:
                    result["strong_signals"].append(
                        f"edited_and_old: {editing_software} + "
                        f"{timestamp_info.get('age_description')}"
                    )
                    result["risk_flags"].add("possible_manipulation")
                    result["risk_flags"].add("non_original_image")

                    # DETERMINISTIC OVERRIDE: software + old timestamp
                    result["requires_override"] = True
                    result["override_reason"] = (
                        f"Strong fraud signal: editing software ({editing_software}) "
                        f"detected in EXIF AND image timestamp is "
                        f"{timestamp_info.get('age_description', 'old')}. "
                        f"This combination indicates possible image manipulation. "
                        f"Deterministic manual review override triggered."
                    )
                    result["risk_flags"].add("manual_review_required")

                # Check GPS (informational only)
                has_gps = self._check_gps(pil_exif, detailed_exif)
                if has_gps:
                    exif_parts.append("GPS data present in EXIF")

                if not exif_parts:
                    exif_parts.append("EXIF present with no notable anomalies")

                result["exif_summary"] = "; ".join(exif_parts)

            # Add screenshot info to summary if detected
            if is_screenshot:
                result["exif_summary"] += (
                    "; Image appears to be a screenshot (non-original)"
                )

        except Exception as e:
            result["exif_summary"] = f"EXIF extraction failed: {str(e)}"

        return result

    def analyze_all_images(self, image_paths: List[str]) -> Dict:
        """
        Analyze all images for a claim and aggregate signals.

        Returns aggregated result with combined risk flags and override status.
        """
        all_weak = []
        all_strong = []
        all_flags: Set[str] = set()
        requires_override = False
        override_reasons = []
        exif_summaries = []

        for path in image_paths:
            result = self.analyze_image(path)
            all_weak.extend(result["weak_signals"])
            all_strong.extend(result["strong_signals"])
            all_flags.update(result["risk_flags"])

            if result["requires_override"]:
                requires_override = True
                override_reasons.append(result["override_reason"])

            exif_summaries.append(f"[{Path(path).stem}]: {result['exif_summary']}")

        return {
            "weak_signals": all_weak,
            "strong_signals": all_strong,
            "risk_flags": all_flags,
            "requires_override": requires_override,
            "override_reason": " | ".join(override_reasons) if override_reasons else "",
            "exif_summary": "\n".join(exif_summaries),
        }

    # === Private extraction methods ===

    def _extract_pil_exif(self, image_path: str) -> Dict:
        """Extract EXIF data using Pillow."""
        try:
            img = Image.open(image_path)
            exif_data = img._getexif()
            if exif_data is None:
                return {}
            return {TAGS.get(k, k): v for k, v in exif_data.items()}
        except Exception:
            return {}

    def _extract_exifread(self, image_path: str) -> Dict:
        """Extract EXIF data using exifread (more detailed)."""
        if not EXIFREAD_AVAILABLE:
            return {}
        try:
            with open(image_path, "rb") as f:
                tags = exifread.process_file(f, details=False)
            return {str(k): str(v) for k, v in tags.items()}
        except Exception:
            return {}

    def _check_editing_software(self, pil_exif: Dict, detailed_exif: Dict) -> str:
        """
        Check for editing software signatures in EXIF.
        NOTE: Weak signal — trivially defeated by screenshotting the edited image.
        Returns the software name if found, empty string otherwise.
        """
        software = str(pil_exif.get("Software", "")).lower()
        for keyword in EDITING_SOFTWARE_KEYWORDS:
            if keyword in software:
                return software

        for key in ["Image Software", "EXIF Software"]:
            val = detailed_exif.get(key, "").lower()
            for keyword in EDITING_SOFTWARE_KEYWORDS:
                if keyword in val:
                    return val

        return ""

    def _check_timestamp(self, pil_exif: Dict, detailed_exif: Dict) -> Dict:
        """
        Check image timestamp for age anomalies.
        Returns dict with is_old (bool) and age_description (str).
        """
        result = {"is_old": False, "age_description": ""}

        date_str = ""
        for tag in ["DateTimeOriginal", "DateTime", "DateTimeDigitized"]:
            if tag in pil_exif and pil_exif[tag]:
                date_str = str(pil_exif[tag])
                break

        if not date_str:
            for tag in ["EXIF DateTimeOriginal", "Image DateTime", "EXIF DateTimeDigitized"]:
                if tag in detailed_exif and detailed_exif[tag]:
                    date_str = detailed_exif[tag]
                    break

        if not date_str:
            return result

        try:
            dt = datetime.strptime(date_str.strip(), "%Y:%m:%d %H:%M:%S")
            age = datetime.now() - dt
            if age > timedelta(days=365):
                years = age.days // 365
                result["is_old"] = True
                result["age_description"] = f"{years}+ year(s) old"
            elif age > timedelta(days=90):
                months = age.days // 30
                result["is_old"] = True
                result["age_description"] = f"{months}+ month(s) old"
        except ValueError:
            pass

        return result

    def _check_gps(self, pil_exif: Dict, detailed_exif: Dict) -> bool:
        """Check if GPS data is present (informational only)."""
        if "GPSInfo" in pil_exif:
            return True
        gps_tags = [k for k in detailed_exif.keys() if k.startswith("GPS")]
        return len(gps_tags) > 0

    def _check_screenshot_indicators(
        self, pil_exif: Dict, detailed_exif: Dict, image_path: str
    ) -> bool:
        """
        Check if image appears to be a screenshot.
        Uses both EXIF software tags AND image dimension heuristics,
        so this works even when EXIF is stripped.
        """
        # Check EXIF software field
        software = str(pil_exif.get("Software", "")).lower()
        for indicator in SCREENSHOT_INDICATORS:
            if indicator.lower() in software:
                return True

        for key in ["Image Software"]:
            val = detailed_exif.get(key, "").lower()
            for indicator in SCREENSHOT_INDICATORS:
                if indicator.lower() in val:
                    return True

        # Heuristic: check if image dimensions match common phone screenshots
        try:
            img = Image.open(image_path)
            w, h = img.size
            if (w, h) in COMMON_SCREENSHOT_ASPECTS or (h, w) in COMMON_SCREENSHOT_ASPECTS:
                # Only flag if DPI suggests screen capture (72 or 96 DPI)
                dpi = img.info.get("dpi", (0, 0))
                if dpi and max(dpi) > 0 and max(dpi) <= 96:
                    return True
        except Exception:
            pass

        return False
