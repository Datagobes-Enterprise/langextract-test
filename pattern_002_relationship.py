#!/usr/bin/env python3
"""
Pattern 002: Relationship Extraction with Attributes

This module demonstrates extracting connected entities and their relationships
from customer feedback data using shared attributes to link related entities.

Example use case: Linking feedback to product, rating to customer, topic to sentiment group.
"""

import langextract as lx
from typing import List, Dict, Any, Optional
import json


# Sample customer feedback data for testing
SAMPLE_FEEDBACK = [
    "Sarah rated the dashboard 5 stars and mentioned she loves the new UI design.",
    "John gave the mobile app 3 stars, complaining about slow loading times on Android.",
    "Emily from the Enterprise team rated the API documentation 4 stars, praising the examples.",
    "Michael rated customer support 2 stars because his ticket took 3 days to resolve.",
    "The analytics feature received 5 stars from Lisa who said it helped her team save hours.",
]


def create_relationship_examples() -> List[lx.data.ExampleData]:
    """
    Create example data demonstrating relationship extraction with shared attributes.
    
    The key insight is using a shared attribute (feedback_id) to link related entities
    so they can be reconstructed into relationships post-extraction.
    """
    examples = [
        lx.data.ExampleData(
            text="Sarah rated the dashboard 5 stars and mentioned she loves the new UI design.",
            extractions=[
                lx.data.Extraction(
                    extraction_class="customer_name",
                    extraction_text="Sarah",
                    attributes={"feedback_id": "fb_001"}
                ),
                lx.data.Extraction(
                    extraction_class="product",
                    extraction_text="dashboard",
                    attributes={"feedback_id": "fb_001"}
                ),
                lx.data.Extraction(
                    extraction_class="rating",
                    extraction_text="5 stars",
                    attributes={"feedback_id": "fb_001"}
                ),
                lx.data.Extraction(
                    extraction_class="topic",
                    extraction_text="UI design",
                    attributes={"feedback_id": "fb_001", "sentiment": "positive"}
                ),
            ]
        ),
        lx.data.ExampleData(
            text="John gave the mobile app 3 stars, complaining about slow loading times on Android.",
            extractions=[
                lx.data.Extraction(
                    extraction_class="customer_name",
                    extraction_text="John",
                    attributes={"feedback_id": "fb_002"}
                ),
                lx.data.Extraction(
                    extraction_class="product",
                    extraction_text="mobile app",
                    attributes={"feedback_id": "fb_002"}
                ),
                lx.data.Extraction(
                    extraction_class="rating",
                    extraction_text="3 stars",
                    attributes={"feedback_id": "fb_002"}
                ),
                lx.data.Extraction(
                    extraction_class="topic",
                    extraction_text="loading times",
                    attributes={"feedback_id": "fb_002", "sentiment": "negative"}
                ),
                lx.data.Extraction(
                    extraction_class="platform",
                    extraction_text="Android",
                    attributes={"feedback_id": "fb_002"}
                ),
            ]
        ),
        lx.data.ExampleData(
            text="Emily from the Enterprise team rated the API documentation 4 stars, praising the examples.",
            extractions=[
                lx.data.Extraction(
                    extraction_class="customer_name",
                    extraction_text="Emily",
                    attributes={"feedback_id": "fb_003", "customer_segment": "Enterprise"}
                ),
                lx.data.Extraction(
                    extraction_class="product",
                    extraction_text="API documentation",
                    attributes={"feedback_id": "fb_003"}
                ),
                lx.data.Extraction(
                    extraction_class="rating",
                    extraction_text="4 stars",
                    attributes={"feedback_id": "fb_003"}
                ),
                lx.data.Extraction(
                    extraction_class="topic",
                    extraction_text="examples",
                    attributes={"feedback_id": "fb_003", "sentiment": "positive"}
                ),
            ]
        ),
    ]
    return examples


def get_prompt_description() -> str:
    """
    Return the prompt description for relationship extraction from customer feedback.
    """
    return """
    Extract customer feedback information including:
    - customer_name: The name of the customer providing feedback
    - product: The product or feature being reviewed
    - rating: The numerical rating given (e.g., "5 stars", "3 stars")
    - topic: Specific topics or features mentioned in the feedback
    - platform: The platform mentioned (if applicable, e.g., Android, iOS, Web)
    
    Use the feedback_id attribute to link all extractions from the same feedback together.
    Use the sentiment attribute on topics to indicate positive or negative sentiment.
    Use the customer_segment attribute when the customer's team/segment is mentioned.
    """


def extract_relationships(
    text_or_documents: List[str],
    model_id: str = "gemini-2.5-flash"
) -> List[lx.data.ExtractionResult]:
    """
    Extract entities and relationships from customer feedback data.
    
    Args:
        text_or_documents: List of customer feedback texts
        model_id: The model to use for extraction
        
    Returns:
        List of extraction results containing entities with relationship attributes
    """
    prompt = get_prompt_description()
    examples = create_relationship_examples()
    
    results = lx.extract(
        text_or_documents=text_or_documents,
        prompt_description=prompt,
        examples=examples,
        model_id=model_id
    )
    
    return results


def reconstruct_relationships(
    extraction_result: lx.data.ExtractionResult
) -> List[Dict[str, Any]]:
    """
    Post-process extraction results to reconstruct relationships using feedback_id.
    
    This demonstrates the key insight from Pattern 2: shared attributes link
    related entities that can be reconstructed into structured relationships.
    
    Args:
        extraction_result: The extraction result from langextract
        
    Returns:
        List of relationship groups, each containing linked entities
    """
    # Group extractions by feedback_id
    feedback_groups: Dict[str, Dict[str, Any]] = {}
    
    for extraction in extraction_result.extractions:
        attrs = extraction.attributes or {}
        feedback_id = attrs.get("feedback_id", "unknown")
        
        if feedback_id not in feedback_groups:
            feedback_groups[feedback_id] = {
                "feedback_id": feedback_id,
                "entities": [],
                "topics": [],
                "metadata": {}
            }
        
        entity_info = {
            "class": extraction.extraction_class,
            "text": extraction.extraction_text,
        }
        
        # Add additional attributes
        for key, value in attrs.items():
            if key != "feedback_id":
                entity_info[key] = value
                # Track metadata like sentiment and customer_segment
                if key in ["sentiment", "customer_segment"]:
                    feedback_groups[feedback_id]["metadata"][key] = value
        
        feedback_groups[feedback_id]["entities"].append(entity_info)
        
        # Special handling for topics
        if extraction.extraction_class == "topic":
            topic_info = {"text": extraction.extraction_text}
            if "sentiment" in attrs:
                topic_info["sentiment"] = attrs["sentiment"]
            feedback_groups[feedback_id]["topics"].append(topic_info)
    
    return list(feedback_groups.values())


def print_extraction_results(results: List[lx.data.ExtractionResult]) -> None:
    """
    Print extraction results in a readable format.
    """
    print("=" * 80)
    print("EXTRACTION RESULTS")
    print("=" * 80)
    
    for idx, result in enumerate(results, 1):
        print(f"\n--- Feedback {idx} ---")
        print(f"Source: {result.text[:100]}...")
        print("\nRaw Extractions:")
        
        for extraction in result.extractions:
            attrs_str = ""
            if extraction.attributes:
                attrs = [f"{k}={v}" for k, v in extraction.attributes.items()]
                attrs_str = f" [{', '.join(attrs)}]"
            print(f"  - {extraction.extraction_class}: '{extraction.extraction_text}'{attrs_str}")
        
        # Show reconstructed relationships
        print("\nReconstructed Relationships:")
        relationships = reconstruct_relationships(result)
        for rel in relationships:
            print(f"  Feedback ID: {rel['feedback_id']}")
            print(f"    Entities:")
            for entity in rel['entities']:
                entity_str = f"      - {entity['class']}: {entity['text']}"
                # Add non-metadata attributes
                extra_attrs = {k: v for k, v in entity.items() 
                              if k not in ['class', 'text', 'sentiment', 'customer_segment']}
                if extra_attrs:
                    entity_str += f" ({extra_attrs})"
                print(entity_str)
            if rel['topics']:
                print(f"    Topics: {rel['topics']}")
            if rel['metadata']:
                print(f"    Metadata: {rel['metadata']}")


def export_to_json(
    results: List[lx.data.ExtractionResult],
    output_file: str = "feedback_relationships.json"
) -> None:
    """
    Export extraction results with reconstructed relationships to JSON.
    
    Args:
        results: List of extraction results
        output_file: Path to output JSON file
    """
    output_data = []
    
    for result in results:
        relationships = reconstruct_relationships(result)
        output_data.append({
            "source_text": result.text,
            "relationships": relationships,
            "raw_extractions": [
                {
                    "class": e.extraction_class,
                    "text": e.extraction_text,
                    "attributes": e.attributes or {}
                }
                for e in result.extractions
            ]
        })
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\nResults exported to: {output_file}")


def main():
    """
    Main function demonstrating Pattern 002: Relationship Extraction with Attributes.
    """
    print("Pattern 002: Relationship Extraction with Attributes")
    print("=" * 80)
    print("\nThis pattern demonstrates extracting connected entities from customer")
    print("feedback using shared attributes (feedback_id) to link related entities.")
    print("\nSample feedback data:")
    
    for i, feedback in enumerate(SAMPLE_FEEDBACK, 1):
        print(f"  {i}. {feedback}")
    
    print("\n" + "=" * 80)
    print("Running extraction with gemini-2.5-flash...")
    print("=" * 80)
    
    try:
        # Run extraction
        results = extract_relationships(SAMPLE_FEEDBACK)
        
        # Print results
        print_extraction_results(results)
        
        # Export to JSON
        export_to_json(results, "feedback_relationships.json")
        
        print("\n" + "=" * 80)
        print("Pattern 002 demonstration complete!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\nError during extraction: {e}")
        print("\nNote: Ensure you have set up Google API credentials for LangExtract.")
        print("Set the GOOGLE_API_KEY environment variable.")
        raise


if __name__ == "__main__":
    main()
