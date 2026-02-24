#!/usr/bin/env python3
"""
Pattern 004: Batch Processing with Vertex AI

This pattern demonstrates large-scale extraction with cost optimization
using Vertex AI batch API for lower cost and higher throughput.

Use case: Processing large volumes of documents where cost optimization matters
and real-time response is not required.
"""

import os
import json
import time
from typing import List, Dict, Any, Optional

# Try to import langextract; if not available, use mock types for validation
try:
    import langextract as lx
    from langextract.data import ExampleData, Extraction
    LANGEXTRACT_AVAILABLE = True
except ImportError:
    LANGEXTRACT_AVAILABLE = False
    # Mock types for validation without langextract installed
    class Extraction:
        def __init__(self, extraction_class: str, extraction_text: str, **kwargs):
            self.extraction_class = extraction_class
            self.extraction_text = extraction_text
    
    class ExampleData:
        def __init__(self, text: str, extractions: List[Any]):
            self.text = text
            self.extractions = extractions


# =============================================================================
# Configuration
# =============================================================================

# Vertex AI Configuration
VERTEX_AI_PROJECT = os.getenv("VERTEX_AI_PROJECT", "your-project-id")
VERTEX_AI_LOCATION = os.getenv("VERTEX_AI_LOCATION", "us-central1")

# Model Configuration
MODEL_ID = "gemini-2.5-flash"

# Extraction Configuration
EXTRACTION_CLASSES = ["medication", "dosage", "route", "frequency", "condition"]


# =============================================================================
# Example Data for Few-Shot Learning
# =============================================================================

def get_extraction_examples() -> List[ExampleData]:
    """
    Returns example extractions for few-shot learning.
    
    These examples teach the model the expected extraction format
    and help improve accuracy on similar medical text.
    """
    return [
        ExampleData(
            text="Patient was given 250 mg IV Cefazolin TID for one week.",
            extractions=[
                Extraction(extraction_class="medication", extraction_text="Cefazolin"),
                Extraction(extraction_class="dosage", extraction_text="250 mg"),
                Extraction(extraction_class="route", extraction_text="IV"),
                Extraction(extraction_class="frequency", extraction_text="TID"),
            ]
        ),
        ExampleData(
            text="Aspirin 81mg PO daily prescribed for cardiovascular protection.",
            extractions=[
                Extraction(extraction_class="medication", extraction_text="Aspirin"),
                Extraction(extraction_class="dosage", extraction_text="81mg"),
                Extraction(extraction_class="route", extraction_text="PO"),
                Extraction(extraction_class="frequency", extraction_text="daily"),
                Extraction(extraction_class="condition", extraction_text="cardiovascular protection"),
            ]
        ),
        ExampleData(
            text="Metformin 500mg oral twice daily for type 2 diabetes management.",
            extractions=[
                Extraction(extraction_class="medication", extraction_text="Metformin"),
                Extraction(extraction_class="dosage", extraction_text="500mg"),
                Extraction(extraction_class="route", extraction_text="oral"),
                Extraction(extraction_class="frequency", extraction_text="twice daily"),
                Extraction(extraction_class="condition", extraction_text="type 2 diabetes"),
            ]
        ),
    ]


def get_prompt_description() -> str:
    """
    Returns the prompt description for the extraction task.
    
    This describes what entities to extract and how to classify them.
    """
    return (
        "Extract medication information from clinical text. "
        "Identify medications, dosages, routes of administration, "
        "frequencies, and medical conditions. "
        "Return exact text spans from the source document."
    )


# =============================================================================
# Batch Processing Functions
# =============================================================================

def extract_batch(
    documents: List[str],
    prompt_description: Optional[str] = None,
    examples: Optional[List[ExampleData]] = None,
    model_id: str = MODEL_ID,
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    batch_config: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Perform batch extraction using Vertex AI batch API.
    
    Args:
        documents: List of text documents or file paths to process
        prompt_description: Description of extraction task
        examples: Few-shot examples for the model
        model_id: Model identifier (default: gemini-2.5-flash)
        project_id: Google Cloud project ID for Vertex AI
        location: Vertex AI location (e.g., 'us-central1')
        batch_config: Additional batch configuration options
        
    Returns:
        Extraction results from the batch job
        
    Example:
        >>> documents = [
        ...     "Patient takes Lisinopril 10mg daily for hypertension.",
        ...     "Prescribed Amoxicillin 500mg PO three times daily for infection.",
        ... ]
        >>> results = extract_batch(documents)
    """
    if not LANGEXTRACT_AVAILABLE:
        raise RuntimeError(
            "The 'langextract' package is required to run extract_batch(). "
            "Please install it before calling this function."
        )
    # Use defaults if not provided
    prompt_description = prompt_description or get_prompt_description()
    examples = examples or get_extraction_examples()
    project_id = project_id or VERTEX_AI_PROJECT
    location = location or VERTEX_AI_LOCATION
    
    # Build language model parameters for Vertex AI batch
    language_model_params = {
        "vertexai": True,
        "project": project_id,
        "location": location,
        "batch": batch_config or {"enabled": True}
    }
    
    print(f"Starting batch extraction with {len(documents)} documents...")
    print(f"Model: {model_id}")
    print(f"Vertex AI Project: {project_id}")
    print(f"Location: {location}")
    print("-" * 60)
    
    start_time = time.time()
    
    # Perform batch extraction
    result = lx.extract(
        text_or_documents=documents,
        prompt_description=prompt_description,
        examples=examples,
        model_id=model_id,
        language_model_params=language_model_params,
    )
    
    elapsed_time = time.time() - start_time
    print(f"\nBatch extraction completed in {elapsed_time:.2f} seconds")
    
    return result


def extract_batch_from_files(
    file_paths: List[str],
    **kwargs
) -> Any:
    """
    Perform batch extraction from a list of file paths.
    
    Args:
        file_paths: List of file paths to text documents
        **kwargs: Additional arguments passed to extract_batch()
        
    Returns:
        Extraction results from the batch job
    """
    documents = []
    for path in file_paths:
        with open(path, 'r', encoding='utf-8') as f:
            documents.append(f.read())
    
    return extract_batch(documents, **kwargs)


def save_results(
    results: Any,
    output_path: str,
    format: str = "jsonl"
) -> None:
    """
    Save extraction results to a file.
    
    Args:
        results: Extraction results from lx.extract()
        output_path: Path to save the results
        format: Output format ('jsonl' or 'json')
    """
    if format == "jsonl":
        if not LANGEXTRACT_AVAILABLE:
            raise RuntimeError(
                "Saving results in 'jsonl' format using langextract requires the "
                "'langextract' package to be installed. Please install it or use "
                "format='json' instead."
            )
        lx.io.save_annotated_documents([results], output_name=output_path)
    else:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, default=str)
    
    print(f"Results saved to: {output_path}")


# =============================================================================
# Demo / Self-Validation
# =============================================================================

def run_demo():
    """
    Run a demonstration of batch processing with sample documents.
    
    This function demonstrates the batch extraction pattern using
    sample clinical documents. For actual Vertex AI batch processing,
    ensure your Google Cloud credentials are configured.
    """
    print("=" * 70)
    print("Pattern 004: Batch Processing with Vertex AI")
    print("=" * 70)
    print()
    
    # Sample clinical documents for batch processing
    sample_documents = [
        "Patient was prescribed Lisinopril 10mg PO once daily for hypertension management.",
        "Amoxicillin 500mg oral three times daily prescribed for bacterial respiratory infection.",
        "Metoprolol 25mg PO BID for atrial fibrillation rate control.",
        "Patient takes Atorvastatin 40mg oral daily for hyperlipidemia.",
        "Insulin glargine 20 units subcutaneous at bedtime for type 1 diabetes.",
    ]
    
    print("Sample Documents:")
    for i, doc in enumerate(sample_documents, 1):
        print(f"  {i}. {doc[:60]}...")
    print()
    
    # Check for Vertex AI credentials
    if VERTEX_AI_PROJECT == "your-project-id":
        print("⚠️  WARNING: VERTEX_AI_PROJECT not configured!")
        print("   Set the VERTEX_AI_PROJECT environment variable or update the script.")
        print()
        print("   To use Vertex AI batch processing:")
        print("   1. Set up Google Cloud authentication:")
        print("      export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json")
        print("   2. Configure Vertex AI project:")
        print("      export VERTEX_AI_PROJECT=your-project-id")
        print("      export VERTEX_AI_LOCATION=us-central1")
        print()
        print("   For this demo, we'll show the configuration that would be used.")
        print()
    
    # Show extraction examples
    print("Extraction Examples (Few-Shot Learning):")
    examples = get_extraction_examples()
    for i, ex in enumerate(examples, 1):
        print(f"\n  Example {i}:")
        print(f"    Text: {ex.text}")
        print(f"    Extractions:")
        for ext in ex.extractions:
            print(f"      - {ext.extraction_class}: '{ext.extraction_text}'")
    print()
    
    # Show configuration
    print("Batch Configuration:")
    print(f"  Model: {MODEL_ID}")
    print(f"  Project: {VERTEX_AI_PROJECT}")
    print(f"  Location: {VERTEX_AI_LOCATION}")
    print(f"  Batch Mode: Enabled")
    print()
    
    # Note about batch processing
    print("Batch Processing Benefits:")
    print("  ✓ Lower cost per request (typically 50% savings)")
    print("  ✓ Higher throughput for large-scale jobs")
    print("  ✓ Automatic retry and error handling")
    print("  ✓ Ideal for non-time-sensitive extraction jobs")
    print()
    
    print("Note: Actual batch extraction requires valid Google Cloud credentials.")
    print("      This demo shows the pattern structure and configuration.")
    
    return sample_documents


def run_self_validation():
    """
    Run self-validation tests for the batch processing pattern.
    
    Validates:
    - Example data structure
    - Configuration parameters
    - Batch configuration format
    """
    print("=" * 70)
    print("Self-Validation: Pattern 004")
    print("=" * 70)
    print()
    
    tests_passed = 0
    tests_failed = 0
    
    # Test 1: Example data structure
    print("Test 1: Example data structure...")
    try:
        examples = get_extraction_examples()
        assert len(examples) > 0, "No examples found"
        for ex in examples:
            assert ex.text, "Example missing text"
            assert ex.extractions, "Example missing extractions"
            for ext in ex.extractions:
                assert ext.extraction_class, "Extraction missing class"
                assert ext.extraction_text, "Extraction missing text"
        print("  ✓ PASSED: Example data structure is valid")
        tests_passed += 1
    except Exception as e:
        print(f"  ✗ FAILED: {e}")
        tests_failed += 1
    
    # Test 2: Prompt description
    print("Test 2: Prompt description...")
    try:
        prompt = get_prompt_description()
        assert prompt, "Prompt description is empty"
        assert len(prompt) > 10, "Prompt description too short"
        print("  ✓ PASSED: Prompt description is valid")
        tests_passed += 1
    except Exception as e:
        print(f"  ✗ FAILED: {e}")
        tests_failed += 1
    
    # Test 3: Batch configuration format
    print("Test 3: Batch configuration format...")
    try:
        batch_config = {
            "vertexai": True,
            "project": VERTEX_AI_PROJECT,
            "location": VERTEX_AI_LOCATION,
            "batch": {"enabled": True}
        }
        assert batch_config["vertexai"] == True, "Vertex AI not enabled"
        assert batch_config["batch"]["enabled"] == True, "Batch not enabled"
        print("  ✓ PASSED: Batch configuration format is valid")
        tests_passed += 1
    except Exception as e:
        print(f"  ✗ FAILED: {e}")
        tests_failed += 1
    
    # Test 4: Extraction classes
    print("Test 4: Extraction classes...")
    try:
        assert len(EXTRACTION_CLASSES) > 0, "No extraction classes defined"
        for cls in EXTRACTION_CLASSES:
            assert cls, "Empty extraction class"
        print(f"  ✓ PASSED: {len(EXTRACTION_CLASSES)} extraction classes defined")
        tests_passed += 1
    except Exception as e:
        print(f"  ✗ FAILED: {e}")
        tests_failed += 1
    
    # Test 5: Model configuration
    print("Test 5: Model configuration...")
    try:
        assert MODEL_ID, "Model ID not set"
        assert "gemini" in MODEL_ID.lower(), "Expected Gemini model"
        print(f"  ✓ PASSED: Model '{MODEL_ID}' is configured")
        tests_passed += 1
    except Exception as e:
        print(f"  ✗ FAILED: {e}")
        tests_failed += 1
    
    # Summary
    print()
    print("-" * 70)
    print(f"Results: {tests_passed} passed, {tests_failed} failed")
    print("-" * 70)
    
    if tests_failed == 0:
        print("✓ All validation tests passed!")
    else:
        print("✗ Some validation tests failed.")
    
    return tests_failed == 0


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        if command == "validate":
            success = run_self_validation()
            sys.exit(0 if success else 1)
        elif command == "demo":
            run_demo()
        else:
            print(f"Unknown command: {command}")
            print("Usage: python pattern_004_batch.py [validate|demo]")
            sys.exit(1)
    else:
        # Run both by default
        run_demo()
        print()
        run_self_validation()
