# Pattern 006: Interactive Visualization for Review

## Overview

Pattern 006 implements a **human-in-the-loop validation workflow** using LangExtract's visualization capabilities. It enables data engineers and domain experts to review, validate, and approve extraction results through an interactive HTML interface.

## Use Case

- **Quality Assurance**: Manual review of extraction results before production deployment
- **Iterative Improvement**: Identify patterns in extraction errors to refine prompts
- **Domain Expert Validation**: Medical, legal, or technical experts reviewing entity extractions
- **Audit Trail**: Document approved extractions for compliance requirements

## Workflow

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Raw Documents  │───▶│  LangExtract    │───▶│  JSONL Output   │
│  (Text/Files)   │    │  (LLM Extraction)│    │  (Structured)   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                        │
                                                        ▼
                                               ┌─────────────────┐
                                               │  Interactive    │
                                               │  HTML Review    │
                                               │  (Browser)      │
                                               └─────────────────┘
                                                        │
                                                        ▼
                                               ┌─────────────────┐
                                               │  Approved Data  │
                                               │  (Pipeline)     │
                                               └─────────────────┘
```

## Implementation

### Step 1: Perform Extraction

```python
import langextract as lx

# Define extraction configuration
prompt = """
Extract medication information including:
- medication: The name of the medication
- dosage: The dosage amount and unit
- frequency: How often the medication is taken
"""

examples = [
    lx.data.ExampleData(
        text="Patient was given 250 mg IV Cefazolin TID.",
        extractions=[
            lx.data.Extraction(extraction_class="medication", extraction_text="Cefazolin"),
            lx.data.Extraction(extraction_class="dosage", extraction_text="250 mg"),
        ]
    ),
]

# Perform extraction
result = lx.extract(
    text_or_documents=input_text,
    prompt_description=prompt,
    examples=examples,
    model_id="gemini-2.5-flash",
)
```

### Step 2: Save to JSONL

```python
import json

# Save extractions to JSONL format
with open("extractions.jsonl", 'w') as f:
    record = {
        "document_id": result.document_id,
        "text": result.text,
        "extractions": [
            {
                "extraction_class": e.extraction_class,
                "extraction_text": e.extraction_text,
                "char_interval": {
                    "start_pos": e.char_interval.start_pos,
                    "end_pos": e.char_interval.end_pos
                } if e.char_interval else None,
                "attributes": e.attributes or {}
            }
            for e in result.extractions
        ]
    }
    f.write(json.dumps(record) + '\n')
```

### Step 3: Generate Visualization

```python
# Generate interactive HTML
html = lx.visualize("extractions.jsonl")

# Save to file
with open("review.html", "w") as f:
    f.write(html.data if hasattr(html, 'data') else html)
```

## Running the Example

```bash
# Set your Google API key (for live extraction)
export GOOGLE_API_KEY="your-api-key"

# Run the script
python3 pattern_006_visualize.py
```

**Without API key**: The script will use mock data to demonstrate the visualization.

## Output Files

### 1. `sample_extractions.jsonl`

JSON Lines format containing extraction results:

```json
{
  "document_id": "doc_001",
  "text": "Patient John Doe...",
  "extractions": [
    {
      "extraction_class": "medication",
      "extraction_text": "Metformin",
      "char_interval": {"start_pos": 93, "end_pos": 102},
      "attributes": {}
    }
  ]
}
```

### 2. `review.html`

Interactive HTML visualization with:

| Feature | Description |
|---------|-------------|
| **Highlighted Text** | Color-coded entities in document context |
| **Filter Controls** | Show/hide by entity type |
| **Statistics Dashboard** | Document and extraction counts |
| **Entity List** | Sidebar with all extractions |
| **Export Buttons** | Download JSONL or print report |

## Entity Type Colors

| Entity Type | Color | Hex Code |
|-------------|-------|----------|
| patient_name | Light Blue | `#e3f2fd` |
| age | Light Purple | `#f3e5f5` |
| date | Light Green | `#e8f5e9` |
| medication | Light Orange | `#fff3e0` |
| dosage | Light Pink | `#fce4ec` |
| frequency | Teal | `#e0f2f1` |
| condition | Light Red | `#ffebee` |
| physician | Indigo | `#e8eaf6` |

## Best Practices

### 1. Review Workflow Integration

```python
# Production workflow
def review_pipeline(documents):
    # Extract
    results = [extract(doc) for doc in documents]
    
    # Save for review
    save_extractions(results, "pending_review.jsonl")
    generate_visualization("pending_review.jsonl", "review.html")
    
    # Human review happens here (manual step)
    
    # Load approved extractions
    approved = load_approved("approved.jsonl")
    return approved
```

### 2. Iterative Prompt Improvement

1. **Extract** with current prompt
2. **Review** visualization for errors
3. **Identify** patterns in mistakes
4. **Refine** prompt and examples
5. **Re-extract** and compare

### 3. Batch Review Strategy

- Process documents in batches (100-500)
- Generate visualization per batch
- Track approval rates per entity type
- Flag low-confidence extractions for review

### 4. Quality Metrics

Track these metrics during review:

```python
metrics = {
    "precision": approved_extractions / total_extractions,
    "recall": found_entities / expected_entities,
    "by_entity_type": {
        "medication": {"correct": 45, "incorrect": 5},
        "dosage": {"correct": 42, "incorrect": 8},
    }
}
```

## Customization

### Custom Visualization Theme

Modify the CSS in `create_fallback_visualization()`:

```python
# Custom color scheme
.custom-theme .medication { 
    background: #your-color; 
    border: 2px solid #your-border;
}
```

### Adding Validation Controls

Add approval/rejection buttons per extraction:

```html
<div class="extraction-actions">
    <button onclick="approve(this)">✓</button>
    <button onclick="reject(this)">✗</button>
</div>
```

### Export Formats

Extend export functionality:

```python
def export_to_csv(extractions, filename):
    import csv
    with open(filename, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['class', 'text', 'document'])
        writer.writeheader()
        for e in extractions:
            writer.writerow({'class': e['extraction_class'], ...})
```

## Troubleshooting

### Issue: Visualization not rendering

**Solution**: Check JSONL format matches expected schema:
- Use `start_pos`/`end_pos` (not `start`/`end`)
- Ensure `document_id` field exists
- Validate JSON structure

### Issue: Entity highlighting misaligned

**Cause**: Character position mismatch between extraction and text

**Solution**: Verify `char_interval` positions match original text exactly

### Issue: lx.visualize() fails

**Fallback**: The script includes `create_fallback_visualization()` which generates a fully functional HTML review interface without relying on the library's visualization function.

## Related Patterns

- **Pattern 005**: Local LLM with Ollama - Use local models for privacy-sensitive review workflows
- **Pattern 003**: Long Document Processing - Review extractions from large documents
- **Pattern 004**: Batch Processing - Review batch extraction results

## References

- [LangExtract Documentation](https://github.com/google/langextract)
- [JSON Lines Format](https://jsonlines.org/)
- Pattern 006 Implementation: `pattern_006_visualize.py`
