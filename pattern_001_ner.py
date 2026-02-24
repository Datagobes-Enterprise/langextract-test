#!/usr/bin/env python3
"""
Pattern 001: Basic Named Entity Recognition (NER) for Customer Feedback

This script demonstrates extracting structured entities from unstructured
customer feedback text using Google's LangExtract library.

Entities extracted:
- sentiment: Overall sentiment (positive, negative, neutral)
- topic: Main topic or subject of the feedback
- customer_name: Name of the customer (if mentioned)
- product: Product or service being discussed
- rating: Numeric rating mentioned (if any)
"""

import os
import langextract as lx


def create_examples():
    """Create example data for training the extraction model."""
    return [
        lx.data.ExampleData(
            text="The new dashboard is amazing! Love the clean design.",
            extractions=[
                lx.data.Extraction(extraction_class="sentiment", extraction_text="positive"),
                lx.data.Extraction(extraction_class="topic", extraction_text="dashboard design"),
                lx.data.Extraction(extraction_class="product", extraction_text="dashboard"),
            ]
        ),
        lx.data.ExampleData(
            text="Support team was slow, waited 3 days for a response.",
            extractions=[
                lx.data.Extraction(extraction_class="sentiment", extraction_text="negative"),
                lx.data.Extraction(extraction_class="topic", extraction_text="customer support"),
                lx.data.Extraction(extraction_class="product", extraction_text="support team"),
            ]
        ),
        lx.data.ExampleData(
            text="Sarah Johnson says the mobile app crashes frequently after the update.",
            extractions=[
                lx.data.Extraction(extraction_class="sentiment", extraction_text="negative"),
                lx.data.Extraction(extraction_class="topic", extraction_text="app stability"),
                lx.data.Extraction(extraction_class="customer_name", extraction_text="Sarah Johnson"),
                lx.data.Extraction(extraction_class="product", extraction_text="mobile app"),
            ]
        ),
        lx.data.ExampleData(
            text="I give it 4 stars. The checkout process is smooth but shipping took too long.",
            extractions=[
                lx.data.Extraction(extraction_class="sentiment", extraction_text="mixed"),
                lx.data.Extraction(extraction_class="topic", extraction_text="checkout and shipping"),
                lx.data.Extraction(extraction_class="rating", extraction_text="4 stars"),
                lx.data.Extraction(extraction_class="product", extraction_text="checkout process"),
            ]
        ),
        lx.data.ExampleData(
            text="Mike Chen found the API documentation confusing and incomplete.",
            extractions=[
                lx.data.Extraction(extraction_class="sentiment", extraction_text="negative"),
                lx.data.Extraction(extraction_class="topic", extraction_text="documentation"),
                lx.data.Extraction(extraction_class="customer_name", extraction_text="Mike Chen"),
                lx.data.Extraction(extraction_class="product", extraction_text="API documentation"),
            ]
        ),
    ]


def extract_entities(feedback_text: str, prompt: str, examples: list, model_id: str = "gemini-2.5-flash"):
    """
    Extract entities from customer feedback text.
    
    Args:
        feedback_text: The customer feedback to analyze
        prompt: Description of what to extract
        examples: List of ExampleData for few-shot learning
        model_id: The model to use for extraction
        
    Returns:
        Extraction result containing entities
    """
    # Check for API key
    if not os.environ.get("GOOGLE_API_KEY"):
        raise EnvironmentError(
            "GOOGLE_API_KEY environment variable not set. "
            "Please set it with: export GOOGLE_API_KEY='your-api-key'"
        )
    
    result = lx.extract(
        text_or_documents=feedback_text,
        prompt_description=prompt,
        examples=examples,
        model_id=model_id
    )
    return result


def print_results(result, feedback_text: str):
    """Pretty print the extraction results."""
    print("=" * 60)
    print(f"Input: \"{feedback_text}\"")
    print("=" * 60)
    
    if hasattr(result, 'extractions') and result.extractions:
        print(f"\nExtracted Entities ({len(result.extractions)} found):")
        print("-" * 40)
        
        # Group by extraction class
        grouped = {}
        for ext in result.extractions:
            cls = ext.extraction_class
            if cls not in grouped:
                grouped[cls] = []
            grouped[cls].append(ext.extraction_text)
        
        for cls, texts in grouped.items():
            print(f"  {cls:15}: {', '.join(texts)}")
    else:
        print("\nNo entities extracted.")
    
    print("\n" + "=" * 60)


def main():
    """Main function to run NER on sample customer feedback."""
    
    # Define the extraction prompt
    prompt = (
        "Extract customer feedback information including: "
        "sentiment (positive/negative/neutral/mixed), "
        "topic (main subject), "
        "customer_name (if mentioned), "
        "product (product or service discussed), "
        "and rating (numeric rating if mentioned)."
    )
    
    # Create training examples
    examples = create_examples()
    
    # Sample customer feedback texts for testing
    test_feedbacks = [
        "The new dashboard is amazing! Love the clean design.",
        "Support team was slow, waited 3 days for a response.",
        "Sarah Johnson says the mobile app crashes frequently after the update.",
        "I give it 4 stars. The checkout process is smooth but shipping took too long.",
        "Mike Chen found the API documentation confusing and incomplete.",
        "Just tried the new feature and it's okay, nothing special.",
        "Emily Watson rated our service 5 stars! Best experience ever.",
    ]
    
    print("\n" + "=" * 60)
    print("Pattern 001: Basic NER for Customer Feedback")
    print("=" * 60)
    print(f"Model: gemini-2.5-flash")
    print(f"Test samples: {len(test_feedbacks)}")
    print("=" * 60 + "\n")
    
    # Check for API key
    if not os.environ.get("GOOGLE_API_KEY"):
        print("WARNING: GOOGLE_API_KEY not set!")
        print("To run this script, set your API key:")
        print("  export GOOGLE_API_KEY='your-api-key'")
        print("\nSkipping actual extraction. Here's what would be processed:\n")
        
        for feedback in test_feedbacks:
            print(f"  - {feedback}")
        return
    
    # Process each feedback
    for i, feedback in enumerate(test_feedbacks, 1):
        print(f"\n[Sample {i}/{len(test_feedbacks)}]")
        try:
            result = extract_entities(feedback, prompt, examples)
            print_results(result, feedback)
        except Exception as e:
            print(f"Error processing feedback: {e}")
            continue


if __name__ == "__main__":
    main()
