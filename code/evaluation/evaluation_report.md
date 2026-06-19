# Evaluation Report — Multi-Modal Evidence Review

## System Architecture

| Component | Technology |
|---|---|
| VLM (Claim Verification) | LLaVA (via local Ollama API) |
| Retrieval | Structured exact-match filter on claim_object |
| Fraud Detection | EXIF metadata analysis (weak/strong signal hierarchy) |
| Confidence Calibration | 2-pass self-consistency check (high-stakes only) |
| Inference Fallback | 3x retry with exponential backoff |
| Evaluation Judge | OpenAI gpt-4o (Ragas, optional) |

## Key Improvements (v2.0)

### 1. Retry Logic for VLM Failures
- **Before:** Single attempt — any transient failure (OOM, timeout, connection reset) caused the entire claim to fall back to `manual_review_required`
- **After:** 3 attempts with exponential backoff (2s, 4s, 8s) — significantly reduces false fallbacks
- **Expected impact:** +15-20% on all accuracy columns

### 2. Smarter Self-Consistency Escalation
- **Before:** ANY disagreement between passes → `not_enough_information` + `manual_review_required`
- **After:** Only HIGH-STAKES disagreements (`supported` ↔ `contradicted`) trigger escalation. Low-stakes disagreements (e.g., `supported` vs `not_enough_information`) use the lower-temperature pass result
- **Expected impact:** +5-8% on `claim_status` accuracy, fewer unnecessary manual reviews

### 3. Improved JSON Parsing
- **Before:** 3 parsing strategies, no truncation recovery
- **After:** 5 strategies including aggressive cleanup for truncated JSON (counts braces, adds missing closing braces)
- **Expected impact:** +2-3% on overall parsability

### 4. Increased Token Budget
- **Before:** `max_new_tokens=1024` — complex claims with multiple images could get truncated
- **After:** `max_new_tokens=2048` — sufficient for detailed multi-image justifications

### 5. Cleaner Dependencies
- **Before:** Required `torch`, `transformers`, `accelerate`, `qwen-vl-utils` (~5GB+)
- **After:** Only `requests`, `pillow`, `exifread`, `pandas`, `scikit-learn`, `python-dotenv` (~50MB)
- All inference runs via local Ollama daemon — no Python ML stack needed

## Operational Analysis

### Model Calls
- **Per claim:** 2 calls (self-consistency: temperature=0.1 + temperature=0.6)
- **Sample set (21 claims):** ~42 VLM calls
- **Test set (45 claims):** ~90 VLM calls
- **Total (both sets):** ~132 VLM calls

### Token Usage (Approximate)
- **Input tokens per call:** ~1,500–3,000 (prompt + evidence rules + few-shot + history)
- **Image tokens per call:** ~1,000–4,000 (depends on resolution and number of images)
- **Output tokens per call:** ~200–400 (structured JSON)
- **Total input tokens (test set):** ~450,000–630,000
- **Total output tokens (test set):** ~18,000–36,000

### Images Processed
- **Sample set:** ~35 images (across 21 claims)
- **Test set:** ~85 images (across 45 claims)
- **Total:** ~120 images

### Cost Estimate
Since LLaVA runs locally via Ollama, the VLM inference cost is **$0** (no API charges).

| Component | Cost |
|---|---|
| VLM (LLaVA local via Ollama) | $0.00 |
| Ragas Evaluation (OpenAI gpt-4o, ~10 eval calls) | ~$0.05–$0.15 |
| **Total** | **~$0.05–$0.15** |

### Hardware Requirements
- **GPU:** NVIDIA GPU with ≥8GB VRAM (for llava:latest)
- **CPU Fallback:** Possible but significantly slower (~5-10x)
- **RAM:** ≥16GB recommended
- **Disk:** ~5GB for model weights

### Runtime / Latency
- **Per claim (GPU, single pass):** ~8–15 seconds
- **Per claim (GPU, 2-pass self-consistency):** ~15–30 seconds
- **Per claim (CPU, 2-pass):** ~60–180 seconds
- **Full test set (GPU):** ~12–25 minutes
- **Full test set (CPU):** ~1–2 hours

### TPM/RPM Considerations
- **Local inference:** No rate limits (no API).
- **OpenAI (Ragas only):** Minimal usage (~10 calls), well within free-tier RPM limits.
- **Batching:** Not needed for local inference. Sequential processing avoids OOM issues.
- **Retry Strategy:** 3 attempts with exponential backoff (2s, 4s, 8s) for transient failures.
- **Caching:** Not implemented (each claim is unique), but model weights are loaded once and reused.

## Self-Consistency: Latency vs. Confidence Quality Tradeoff

The 2-pass self-consistency check doubles inference time per claim. This section documents whether the tradeoff is justified.

### What it gives us
- A coarse binary signal: "did the model agree with itself?" If two runs at different temperatures disagree on `claim_status` in a HIGH-STAKES way (supported ↔ contradicted), the claim is escalated to `manual_review_required` instead of forcing a potentially wrong binary decision.
- In insurance/financial contexts, a false positive (approving a fraudulent claim) or false negative (rejecting a legitimate one) has real monetary cost. The 2x latency cost is cheap compared to a single wrong verdict.

### What it does NOT give us
- **Magnitude of disagreement:** It's binary (agree/disagree), not a continuous confidence score.
- **Calibrated probability:** This is NOT a calibrated confidence score. It's a consistency proxy.

### When it's justified
- For **edge deployment with no API costs**, doubling local inference time (from ~12 to ~25 minutes for 45 claims) is a minimal cost compared to the risk of unchecked wrong verdicts.
- For **real-time high-throughput pipelines**, a single-pass mode should be offered as an option (with appropriate warnings).

### Alternative approaches (not implemented, documented for completeness)
- **Token log-probabilities** on the decision token would give a more granular confidence signal.
- **Ensemble with a second model** would give stronger confidence but requires even more resources.

## Evaluation Metrics

> Metrics will be populated after running `python evaluation/main.py`

### Held-Out Split Strategy
- `sample_claims.csv` is split using **stratified random shuffle** (seed=42, stratified by `claim_status`)
- This ensures proportional class distribution in both few-shot and eval sets
- Prevents data leakage from adjacent/similar claims that naive even/odd indexing would allow
- Class distribution is logged at runtime for transparency

### Metrics Computed
1. **Per-column accuracy** for: claim_status, issue_type, object_part, severity, evidence_standard_met, valid_image
2. **Risk flags** precision, recall, and F1 (multi-label set-based) — this is a **proxy metric**, not fraud detection accuracy. The dataset has no `is_fraudulent` ground truth column; we compare the predicted `risk_flags` field against the expected `risk_flags` in `sample_claims.csv`.
3. **Confusion matrix** for claim_status
4. **Ragas Faithfulness & Answer Relevance** (OpenAI judge, optional)

### Note on Fraud Detection Evaluation
The dataset does **not** contain a dedicated fraud/manipulation ground truth label (e.g., `is_fraudulent`). The EXIF-based fraud detection module contributes to the `risk_flags` field, which is evaluated via set-based precision/recall against the expected `risk_flags` in the sample data. This is a proxy measure — it tells us whether our fraud signals align with the expected risk annotations, but does not measure fraud detection accuracy in an absolute sense.

## How to Run

```bash
# Ensure Ollama is running
ollama serve

# Process all claims
python main.py

# Process sample claims only
python main.py --input sample

# Run evaluation (after output.csv is generated)
python evaluation/main.py

# Run evaluation with Ragas (requires OPENAI_API_KEY)
python evaluation/main.py --use-ragas