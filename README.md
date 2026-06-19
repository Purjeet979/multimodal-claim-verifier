# Multi-Modal Evidence Review System

An **offline-first, zero-cost** system for verifying insurance damage claims using visual evidence, user claim conversations, claim history, and evidence requirements — all running locally via **Ollama** with zero API dependency.

## Architecture

```
       claims.csv
           │
           ▼
┌──────────────────────┐
│  fraud_detector.py   │ ← EXIF metadata checks (weak/strong signal hierarchy)
│ (Image Authenticity) │   Deterministic overrides for fraud combinations
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Image Sanitization  │ ← Pillow-based WebP to JPEG conversion
│  (Pre-processing)    │   Fixes silent Ollama WebP crashes
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ structured_retriever │ ← Exact-match filter on claim_object
│ (Evidence Rules +    │   Fallback to "all" if unrecognized
│  Few-Shot Examples)  │   No lossy compression
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  model_client.py     │ ← LLaVA via local Ollama API
│  (VLM + Self-        │   2-pass self-consistency check (appends risk flags on mismatch)
│   Consistency Check) │   Targeted post-processing logic (overrides VLM affirmation bias)
│ (3x Retry on Failure)│   Exponential backoff for transient errors
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│     main.py          │ ← Orchestrator
│  (Pipeline + Output) │   Writes output.csv
└──────────────────────┘

```
## Setup

### Prerequisites

1. Install Ollama from [ollama.com](https://ollama.com)
2. Pull a vision model:
```bash
   ollama pull llava:latest
```
3. Start the Ollama server:
```bash
   ollama serve
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure environment (optional)

```bash
cp .env.example .env
# Edit .env only if using Ragas evaluation (requires OpenAI API key)
```

## Usage

### Process all claims

```bash
python main.py
# Output: ../output.csv
```

### Process sample claims (for development)

```bash
python main.py --input sample
# Output: output_sample.csv
```

### Process only first N claims (for testing)

```bash
python main.py --limit 5
```

## Evaluation

### Run basic evaluation (held-out split accuracy)

```bash
python evaluation/main.py
```

### Run with Ragas metrics (requires OPENAI_API_KEY in .env)

```bash
python evaluation/main.py --use-ragas
```

### Use pre-generated predictions

```bash
python evaluation/main.py --predictions path/to/predictions.csv
```

## Key Design Decisions

1. **Ollama + LLaVA over cloud APIs** — zero cost, zero rate limits, no dependency on provider uptime. Trade-off: weaker visual reasoning than cloud-scale models, accepted for an offline-first constraint.
2. **3x retry with exponential backoff** — transient failures (OOM, timeout, connection reset) no longer kill an entire claim mid-run.
3. **Structured filtering over hybrid RAG** — the source data is tabular with explicit `claim_object` columns; semantic search added complexity without a proportional accuracy gain.
4. **No context compression** — small VLMs are already weak at reasoning; lossy compression risks dropping critical rule thresholds, compounding errors.
5. **Weak/strong fraud signal hierarchy** — EXIF-stripped status and isolated software tags are weak signals (common in normal mobile uploads). Only specific multi-signal combinations trigger a deterministic `manual_review` override.
6. **Smart self-consistency** — replaced hard auto-failure on temperature-pass mismatches with a `consistency_mismatch` flag, preserving accurate low-temperature inferences while still surfacing risk for review.
7. **Heuristic post-processing for known failure patterns** — added deterministic Python checks for specific recurring model errors observed during development (e.g., object-type confusion like trackpad/keyboard, severity confusion like minor/severe scratch). These are pattern-based corrections, not a substitute for model accuracy, and should be re-validated against unseen claims rather than treated as a generalizable accuracy gain.
8. **Dynamic image format conversion** — server-side Pillow conversion from WebP to JPEG to prevent silent LLaVA crashes on unsupported formats.
9. **OpenAI for Ragas evaluation only** — small local models as LLM-judges produce unreliable, biased scores. Ragas is optional and used solely for benchmarking, not part of the production inference path.
