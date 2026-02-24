# langextract-test

A collection of practical design patterns for [LangExtract](https://github.com/google/langextract) — Google's open-source library for LLM-powered structured entity extraction.

## Patterns

| # | File | Pattern | Use Case |
|---|------|---------|----------|
| 001 | `pattern_001_ner.py` | Basic NER | Extract named entities (sentiment, product, customer name) from text |
| 002 | `pattern_002_relationship.py` | Relationship Extraction | Link related entities via shared attributes |
| 003 | `pattern_003_long_doc.py` | Long Document Processing | Chunk and parallelize extraction over large documents |
| 004 | `pattern_004_batch.py` | Batch Processing (Vertex AI) | Cost-optimized bulk extraction with the Vertex AI batch API |
| 005 | `pattern_005_ollama.py` | Local LLM (Ollama) | Privacy-safe offline extraction with Ollama |
| 006 | `pattern_006_visualize.py` | Interactive Visualization | Human-in-the-loop review via generated HTML |
| 007 | `pattern_007_multi_format.py` | Multi-Format Input | Unified pipeline for strings, URLs, and local files |
| 008 | `pattern_008_streaming.py` | Streaming Extraction | Real-time extraction from live data streams |
| 009 | `pattern_009_error_handling.py` | Error Handling & Retries | Resilient pipelines with circuit breaker and dead-letter queue |

## Quick Start

```bash
pip install langextract
export GOOGLE_API_KEY="your-api-key"
python3 pattern_001_ner.py
```

For local/offline usage (no API key required):

```bash
ollama pull gemma2:2b && ollama serve &
python3 pattern_005_ollama.py
```

## Core API

```python
import langextract as lx

result = lx.extract(
    text_or_documents=input_text,      # str, URL, file path, or list
    prompt_description=prompt,         # task description for the model
    examples=examples,                 # list of lx.data.ExampleData
    model_id="gemini-2.5-flash",       # model to use
)

for e in result.extractions:
    print(e.extraction_class, e.extraction_text, e.char_interval)
```

## Key Concepts

**Extraction classes** are the entity categories you define (e.g. `"medication"`, `"dosage"`). Keep them to 5–10 per prompt.

**Examples** are the few-shot demonstrations passed to the model. Provide 3–5 high-quality examples with exact text spans from real documents.

**Attributes** attach metadata to extractions and are the primary way to express relationships between entities — use a shared attribute value (e.g. `medication_group`) to link related spans.

**`char_interval`** (`start_pos` / `end_pos`) gives the byte offset of each extracted span in the source text.

## Output Format

Each extraction returns:

| Field | Type | Description |
|-------|------|-------------|
| `extraction_class` | `str` | Entity category |
| `extraction_text` | `str` | Exact text from source |
| `char_interval` | `object` | `start_pos` / `end_pos` offsets |
| `attributes` | `dict` | Additional metadata |

Results can be saved as JSON Lines with `lx.io.save_annotated_documents()` and visualized with `lx.visualize()`.

## Model Selection

| Scenario | Model |
|----------|-------|
| General / bulk extraction | `gemini-2.5-flash` |
| Complex schemas | `gemini-2.5-pro` |
| Cost-sensitive batch jobs | `gemini-2.5-flash` + Vertex AI batch |
| Privacy / offline | Ollama (`gemma2:2b`, `llama3`) |
| Enterprise | Vertex AI |

## Tuning Parameters

| Parameter | Effect |
|-----------|--------|
| `extraction_passes` | Higher = better recall, more API calls (2–3 typical) |
| `max_workers` | Parallel chunk workers; scale to your API quota |
| `max_char_buffer` | Chunk size in characters; smaller = more accurate but more chunks |

## Further Reading

- [`docs/DESIGN.md`](docs/DESIGN.md) — detailed pattern descriptions with code snippets
- [`docs/pattern_006_review_workflow.md`](docs/pattern_006_review_workflow.md) — visualization workflow deep-dive
- [`sample_extractions.jsonl`](sample_extractions.jsonl) — example JSONL output

---

*LangExtract is an Apache 2.0 licensed Google project.*
