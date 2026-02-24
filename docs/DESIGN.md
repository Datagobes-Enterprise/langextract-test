# LangExtract Design Patterns for Data Engineers

This document outlines practical design patterns for using Google's LangExtract library in data engineering workflows.

---

## Pattern 1: Basic Named Entity Recognition (NER)

**Use case:** Extracting structured entities from unstructured text (e.g., medications, dates, locations).

```python
import langextract as lx

prompt = "Extract medication information including name, dosage, route, and frequency."
examples = [
    lx.data.ExampleData(
        text="Patient was given 250 mg IV Cefazolin TID for one week.",
        extractions=[
            lx.data.Extraction(extraction_class="medication", extraction_text="Cefazolin"),
            lx.data.Extraction(extraction_class="dosage", extraction_text="250 mg"),
            lx.data.Extraction(extraction_class="route", extraction_text="IV"),
        ]
    )
]

result = lx.extract(
    text_or_documents=input_text,
    prompt_description=prompt,
    examples=examples,
    model_id="gemini-2.5-flash"
)
```

**Data engineering considerations:**
- Always provide 3-5 high-quality examples matching your schema
- Use exact text from source documents in examples
- Define extraction classes consistently (snake_case recommended)

---

## Pattern 2: Relationship Extraction with Attributes

**Use case:** Extracting connected entities and their relationships (e.g., linking medications to dosages).

```python
examples = [
    lx.data.ExampleData(
        text="Patient takes Aspirin 100mg daily for heart health.",
        extractions=[
            lx.data.Extraction(
                extraction_class="medication",
                extraction_text="Aspirin",
                attributes={"medication_group": "Aspirin"}
            ),
            lx.data.Extraction(
                extraction_class="dosage",
                extraction_text="100mg",
                attributes={"medication_group": "Aspirin"}
            ),
            lx.data.Extraction(
                extraction_class="condition",
                extraction_text="heart health",
                attributes={"medication_group": "Aspirin"}
            ),
        ]
    )
]
```

**Key insight:** Use a shared attribute (e.g., `medication_group`) to link related entities. Post-process to reconstruct relationships.

---

## Pattern 3: Long Document Processing

**Use case:** Processing large documents (novels, reports, full-text articles).

```python
result = lx.extract(
    text_or_documents="https://www.gutenberg.org/files/1513/1513-0.txt",
    prompt_description=prompt,
    examples=examples,
    model_id="gemini-2.5-flash",
    extraction_passes=3,       # Multiple passes = higher recall
    max_workers=20,            # Parallel chunk processing
    max_char_buffer=1000       # Smaller chunks = better accuracy
)
```

**Performance tuning:**
- `extraction_passes`: 2-3 passes for complex texts; more passes = more API calls
- `max_workers`: Scale based on API rate limits (Tier 2 quota recommended for production)
- `max_char_buffer`: Smaller = more accurate but more chunks; 1000-2000 is typical

---

## Pattern 4: Batch Processing with Vertex AI

**Use case:** Large-scale extraction jobs where cost optimization matters.

```python
result = lx.extract(
    text_or_documents=documents_list,
    prompt_description=prompt,
    examples=examples,
    model_id="gemini-2.5-flash",
    language_model_params={
        "vertexai": True,
        "batch": {"enabled": True}
    }
)
```

**Best practice:** Use batch API for non-time-sensitive large jobs (lower cost, higher throughput).

---

## Pattern 5: Local LLM with Ollama

**Use case:** Privacy-sensitive data or offline processing.

```python
result = lx.extract(
    text_or_documents=input_text,
    prompt_description=prompt,
    examples=examples,
    model_id="gemma2:2b",
    model_url="http://localhost:11434",
    fence_output=False,
    use_schema_constraints=False
)
```

**Requirements:** Install Ollama, pull the model, run serve. Note: Schema constraints only work with Gemini.

---

## Pattern 6: Interactive Visualization for Review

**Use case:** Human-in-the-loop validation and quality assurance.

```python
# Save results
lx.io.save_annotated_documents([result], output_name="extractions.jsonl")

# Generate interactive HTML
html = lx.visualize("extractions.jsonl")
with open("review.html", "w") as f:
    f.write(html.data if hasattr(html, 'data') else html)
```

**Workflow:** Extract → Review visualization → Adjust prompt/examples → Re-extract

---

## Pattern 7: Multi-Format Input Handling

**Use case:** Processing mixed sources (URLs, local files, raw strings).

```python
# Single string
result = lx.extract(text_or_documents="Raw text here...")

# URL
result = lx.extract(text_or_documents="https://example.com/report.txt")

# List of documents
result = lx.extract(text_or_documents=["doc1.txt", "doc2.txt", "doc3.txt"])
```

---

## Pattern 8: Streaming & Real-Time Extraction

**Use case:** Processing live data streams with low-latency extraction (transcripts, chat, IoT).

```python
# Configure buffering strategy for your use case
config = StreamConfig(
    flush_strategy=FlushStrategy.HYBRID,  # Combine newline + time + size
    max_buffer_size=500,                  # Characters before forced flush
    max_buffer_age_ms=2000,               # Max age before extraction
    min_extract_length=50                 # Min chars for extraction attempt
)

# Process streaming source
extractor = StreamingExtractor(prompt, examples, config)
results = await extractor.process_stream(stream_iterator)
```

**Buffering strategies:**

| Strategy | Best For | Trigger |
|----------|----------|---------|
| `NEWLINE` | Chat, logs | Newline character |
| `TIME_INTERVAL` | Dashboards | Time since last flush |
| `BUFFER_SIZE` | Fixed packets | Character limit |
| `SEMANTIC_BOUNDARY` | Transcription | Sentence endings |
| `HYBRID` | General purpose | Multiple conditions |

**Latency tuning:**
- Smaller buffers = lower latency, less context
- Larger buffers = higher latency, better accuracy
- Use `extraction_cooldown_ms` to prevent API throttling

---

## Pattern 9: Error Handling & Retry Strategies

**Use case:** Building resilient extraction pipelines that handle failures gracefully.

```python
from pattern_009_error_handling import (
    ResilientExtractor, RetryConfig, CircuitBreakerConfig,
    DeadLetterQueue, MetricsCollector
)

# Configure retry behavior
retry_config = RetryConfig(
    max_attempts=3,
    base_delay_sec=1.0,
    max_delay_sec=60.0,
    jitter=True
)

# Configure circuit breaker
circuit_config = CircuitBreakerConfig(
    failure_threshold=5,
    recovery_timeout_sec=30.0
)

# Create resilient extractor
extractor = ResilientExtractor(
    prompt_description=prompt,
    examples=examples,
    retry_config=retry_config,
    circuit_config=circuit_config,
    enable_partial=True
)

# Extract with full error handling
result = await extractor.extract(text, metadata={"id": "doc_001"})

if result["success"]:
    print(f"Extracted {len(result['extractions'])} entities")
else:
    print(f"Failed: {result['error']['category']}")
    print(f"Partial results: {len(result.get('partial_extractions', []))}")

# Check health status
health = extractor.get_health_status()
print(f"Success rate: {health['metrics']['success_rate_percent']}%")
print(f"Circuit state: {health['circuit_breaker']['state']}")
```

**Error categories:**

| Category | Description | Retryable |
|----------|-------------|-----------|
| `VALIDATION` | Input/schema errors | No |
| `API` | Rate limits, auth, quota | Yes |
| `NETWORK` | Connectivity issues | Yes |
| `TIMEOUT` | Request timeouts | Yes |
| `SYSTEM` | Resource exhaustion | No |

**Best practices:**
- Use exponential backoff with jitter to prevent thundering herd
- Set circuit breaker threshold based on normal error rates
- Monitor DLQ growth as an indicator of systemic issues
- Enable partial extraction for critical workflows

---

## Architecture Patterns

### Pipeline Integration

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Raw Documents  │───Extract   ▶│  Lang │───▶│  Structured    │
│  (PDF, TXT, URL)│    │  (LLM Extraction)│    │  JSON/JSONL    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                        │
                                                        ▼
                                               ┌─────────────────┐
                                               │  Downstream     │
                                               │  (DB, Analytics)│
                                               └─────────────────┘
```

### Error Handling & Retries

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def extract_with_retry(text, prompt, examples):
    return lx.extract(
        text_or_documents=text,
        prompt_description=prompt,
        examples=examples,
        model_id="gemini-2.5-flash"
    )
```

### Cost Management

1. **Use Flash model for bulk extraction** (gemini-2.5-flash)
2. **Use Pro only for complex schemas** requiring nuanced understanding
3. **Enable batch processing** for large jobs
4. **Set budget alerts** on Google Cloud / OpenAI dashboards

---

## Schema Design Guidelines

1. **Keep extraction classes minimal** (5-10 max per prompt)
2. **Use attributes for context**, not as a replacement for extraction classes
3. **Test with adversarial examples** (edge cases, ambiguous text)
4. **Version your prompts** in a registry for reproducibility

---

## Output Schema Reference

Each extraction returns:

| Field | Type | Description |
|-------|------|-------------|
| `extraction_class` | string | Category (e.g., "medication") |
| `extraction_text` | string | Exact text from source |
| `char_interval` | object | Start/end positions in source |
| `attributes` | dict | Additional context metadata |

---

## Model Selection Guide

| Scenario | Recommended Model |
|----------|-------------------|
| Production bulk extraction | gemini-2.5-flash |
| Complex schema / nuanced reasoning | gemini-2.5-pro |
| Cost-sensitive batch jobs | gemini-2.5-flash + batch API |
| Privacy/offline | Ollama (gemma2:2b, llama3) |
| Enterprise with existing infrastructure | Vertex AI |
| Real-time streaming | gemini-2.5-flash (low latency) |

---

*Generated for data engineering workflows. LangExtract is an Apache 2.0 licensed Google project.*
