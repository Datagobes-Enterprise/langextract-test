#!/usr/bin/env python3
"""
Pattern 005: Local LLM with Ollama for Privacy-Sensitive Extraction

This script demonstrates using Ollama with a local model (gemma2:2b or llama3)
for entity extraction. This is ideal for privacy-sensitive data or offline processing.

Requirements:
    - Install Ollama: https://ollama.com/download
    - Pull a model: `ollama pull gemma2:2b` or `ollama pull llama3`
    - Run Ollama server: `ollama serve`

Note:
    Schema constraints only work with Gemini models. When using Ollama,
    we set use_schema_constraints=False and fence_output=False.
"""

import langextract as lx


def main():
    # Sample medical text for extraction
    input_text = """
    Patient John Doe, 45 years old, was admitted on March 15, 2024.
    He was prescribed Metformin 500mg twice daily for diabetes management.
    Additionally, Lisinopril 10mg was prescribed once daily for hypertension.
    The patient has a history of asthma and takes Albuterol as needed.
    """

    # Define extraction prompt
    prompt = """
    Extract medication information from the text including:
    - medication: The name of the medication
    - dosage: The dosage amount and unit
    - frequency: How often the medication is taken
    - condition: The medical condition being treated
    """

    # Define examples for few-shot learning
    examples = [
        lx.data.ExampleData(
            text="Patient was given 250 mg IV Cefazolin TID for infection.",
            extractions=[
                lx.data.Extraction(extraction_class="medication", extraction_text="Cefazolin"),
                lx.data.Extraction(extraction_class="dosage", extraction_text="250 mg"),
                lx.data.Extraction(extraction_class="frequency", extraction_text="TID"),
                lx.data.Extraction(extraction_class="condition", extraction_text="infection"),
            ]
        ),
        lx.data.ExampleData(
            text="She takes Aspirin 100mg daily for heart health.",
            extractions=[
                lx.data.Extraction(extraction_class="medication", extraction_text="Aspirin"),
                lx.data.Extraction(extraction_class="dosage", extraction_text="100mg"),
                lx.data.Extraction(extraction_class="frequency", extraction_text="daily"),
                lx.data.Extraction(extraction_class="condition", extraction_text="heart health"),
            ]
        ),
        lx.data.ExampleData(
            text="Prescribed Insulin 10 units before meals for type 2 diabetes.",
            extractions=[
                lx.data.Extraction(extraction_class="medication", extraction_text="Insulin"),
                lx.data.Extraction(extraction_class="dosage", extraction_text="10 units"),
                lx.data.Extraction(extraction_class="frequency", extraction_text="before meals"),
                lx.data.Extraction(extraction_class="condition", extraction_text="type 2 diabetes"),
            ]
        ),
    ]

    # Ollama configuration
    # Supported models: gemma2:2b, llama3, llama3.1, llama3.2, mistral, etc.
    model_id = "gemma2:2b"  # Can be changed to "llama3" or other Ollama models
    model_url = "http://localhost:11434"

    print("=" * 60)
    print("Pattern 005: Local LLM with Ollama")
    print("=" * 60)
    print(f"Model: {model_id}")
    print(f"URL: {model_url}")
    print("-" * 60)

    try:
        # Perform extraction using local Ollama model
        # Note: use_schema_constraints=False because schema constraints only work with Gemini
        result = lx.extract(
            text_or_documents=input_text,
            prompt_description=prompt,
            examples=examples,
            model_id=model_id,
            model_url=model_url,
            fence_output=False,
            use_schema_constraints=False,
        )

        print("\nExtraction Results:")
        print("-" * 60)

        if result and result.extractions:
            for extraction in result.extractions:
                print(f"  Class: {extraction.extraction_class}")
                print(f"  Text:  '{extraction.extraction_text}'")
                if extraction.attributes:
                    print(f"  Attributes: {extraction.attributes}")
                print()
        else:
            print("  No extractions found.")

        print("-" * 60)
        print(f"Total extractions: {len(result.extractions) if result and result.extractions else 0}")
        print("=" * 60)
        print("\n✓ Extraction completed using local Ollama model")
        print("  (No external API calls made - privacy preserved)")

    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure Ollama is running:")
        print("  1. Install Ollama: https://ollama.com/download")
        print(f"  2. Pull the model: ollama pull {model_id}")
        print("  3. Start Ollama: ollama serve")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
