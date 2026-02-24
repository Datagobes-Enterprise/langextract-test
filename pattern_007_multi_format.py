#!/usr/bin/env python3
"""
Pattern 007: Multi-Format Input Handling

This script demonstrates how to handle multiple input formats (strings, URLs, files)
with a unified processing pipeline. It showcases:

- String input: Direct text processing
- URL input: Fetching and processing web content
- File input: Processing various file formats (txt, md, json, jsonl)
- Unified pipeline: Same extraction logic regardless of input source

Usage:
    python3 pattern_007_multi_format.py

Output:
    Demonstrates processing of all three input types with extraction results
"""

import json
import os
import tempfile
from pathlib import Path
from typing import List, Union
from urllib.parse import urlparse

import langextract as lx


def create_sample_files() -> tuple:
    """
    Create sample files for demonstration.
    
    Returns:
        Tuple of (txt_file_path, json_file_path, jsonl_file_path)
    """
    # Create a temporary directory for sample files
    temp_dir = tempfile.mkdtemp(prefix="langextract_")
    
    # Sample text file
    txt_content = """
    Product Review: Wireless Headphones Pro
    
    Reviewed by: Sarah Johnson on October 15, 2024
    Rating: 4.5 out of 5 stars
    
    I've been using these headphones for 3 months now. The battery life is 
    impressive - lasts about 30 hours on a single charge. Sound quality is 
    excellent with deep bass and clear highs. The noise cancellation works 
    well for commuting. Only downside is the price at $299.99, which is 
    quite steep. Customer support was helpful when I had connectivity issues.
    """
    txt_file = os.path.join(temp_dir, "sample_review.txt")
    with open(txt_file, 'w') as f:
        f.write(txt_content)
    
    # Sample JSON file (single document)
    json_content = {
        "document_id": "doc_json_001",
        "title": "Tech Gadget Review",
        "content": """
        SmartWatch Ultra Review by Mike Chen on November 3, 2024.
        This smartwatch tracks heart rate, sleep patterns, and workouts.
        Battery lasts 5 days with always-on display. Priced at $449.99.
        The GPS accuracy is excellent for outdoor runs. Water resistant 
        up to 50 meters. Highly recommended for fitness enthusiasts.
        """,
        "metadata": {
            "category": "wearables",
            "author": "Mike Chen"
        }
    }
    json_file = os.path.join(temp_dir, "sample_doc.json")
    with open(json_file, 'w') as f:
        json.dump(json_content, f, indent=2)
    
    # Sample JSONL file (multiple documents)
    jsonl_data = [
        {
            "document_id": "doc_001",
            "text": "Laptop Pro X1 review by Emily Davis. 16GB RAM, 512GB SSD. Price: $1299. Excellent performance for video editing. Battery life 8 hours."
        },
        {
            "document_id": "doc_002",
            "text": "Tablet Mini 6 review by Tom Wilson. 64GB storage, 10.9 inch display. Price: $499. Perfect for reading and light work. Great battery life."
        }
    ]
    jsonl_file = os.path.join(temp_dir, "sample_docs.jsonl")
    with open(jsonl_file, 'w') as f:
        for doc in jsonl_data:
            f.write(json.dumps(doc) + '\n')
    
    return txt_file, json_file, jsonl_file


def fetch_url_content(url: str) -> str:
    """
    Fetch content from a URL.
    
    Args:
        url: The URL to fetch content from
        
    Returns:
        The fetched content as string
    """
    try:
        import urllib.request
        from urllib.error import URLError
        
        # Set a user agent to avoid being blocked
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        request = urllib.request.Request(url, headers=headers)
        
        with urllib.request.urlopen(request, timeout=10) as response:
            # Try to decode with UTF-8, fallback to latin-1
            try:
                return response.read().decode('utf-8')
            except UnicodeDecodeError:
                return response.read().decode('latin-1')
                
    except ImportError:
        # Fallback: return simulated content for demo
        return simulate_url_content(url)
    except Exception as e:
        print(f"  Note: Could not fetch URL ({e})")
        return simulate_url_content(url)


def simulate_url_content(url: str) -> str:
    """
    Simulate fetching content from a URL for demonstration.
    
    Args:
        url: The URL that would be fetched
        
    Returns:
        Simulated content
    """
    return f"""
    Simulated content from: {url}
    
    Article: "Latest Smartphone Trends 2024"
    Published: December 1, 2024
    Author: Tech Review Team
    
    The smartphone market has seen significant innovations this year.
    Foldable phones are becoming mainstream with prices dropping to $999.
    5G connectivity is now standard across all flagship models.
    Camera technology has improved with 200MP sensors and AI processing.
    Battery optimization allows for 2-day usage on a single charge.
    Major brands include Samsung, Apple, Google, and OnePlus.
    """


def read_file_content(file_path: str) -> Union[str, List[dict]]:
    """
    Read content from a file based on its extension.
    
    Args:
        file_path: Path to the file
        
    Returns:
        File content as string or list of documents for JSONL
    """
    path = Path(file_path)
    extension = path.suffix.lower()
    
    if extension == '.txt' or extension == '.md':
        # Plain text or markdown
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    elif extension == '.json':
        # JSON file - extract content field or use as is
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # If it has a 'content' or 'text' field, use that
            if isinstance(data, dict):
                return data.get('content', data.get('text', json.dumps(data)))
            return json.dumps(data)
    
    elif extension == '.jsonl':
        # JSONL file - return list of documents
        documents = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    documents.append(json.loads(line))
        return documents
    
    else:
        # Try to read as text
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()


def process_input(
    input_source: Union[str, List[str]],
    input_type: str = "auto",
    prompt_description: str = None,
    examples: list = None
) -> List[lx.data.AnnotatedDocument]:
    """
    Unified processing pipeline for multiple input formats.
    
    Args:
        input_source: The input (string, URL, file path, or list of documents)
        input_type: Type of input ("string", "url", "file", "auto")
        prompt_description: Extraction prompt
        examples: Few-shot examples
        
    Returns:
        List of AnnotatedDocument with extraction results
    """
    results = []
    
    # Auto-detect input type if not specified
    if input_type == "auto":
        if isinstance(input_source, str):
            if input_source.startswith(('http://', 'https://')):
                input_type = "url"
            elif os.path.isfile(input_source):
                input_type = "file"
            else:
                input_type = "string"
        elif isinstance(input_source, list):
            input_type = "list"
        else:
            input_type = "string"
    
    # Process based on input type
    if input_type == "url":
        print(f"  Fetching content from URL...")
        content = fetch_url_content(input_source)
        result = lx.extract(
            text_or_documents=content,
            prompt_description=prompt_description,
            examples=examples,
        )
        results.append(result)
        
    elif input_type == "file":
        print(f"  Reading file: {input_source}")
        content = read_file_content(input_source)
        
        if isinstance(content, list):
            # JSONL format - multiple documents
            print(f"  Processing {len(content)} documents from JSONL...")
            for doc in content:
                text = doc.get('text', doc.get('content', str(doc)))
                result = lx.extract(
                    text_or_documents=text,
                    prompt_description=prompt_description,
                    examples=examples,
                )
                # Preserve original document ID if available
                if 'document_id' in doc and result:
                    result.document_id = doc['document_id']
                results.append(result)
        else:
            # Single document
            result = lx.extract(
                text_or_documents=content,
                prompt_description=prompt_description,
                examples=examples,
            )
            results.append(result)
    
    elif input_type == "list":
        # List of documents
        print(f"  Processing {len(input_source)} documents...")
        for doc in input_source:
            if isinstance(doc, dict):
                text = doc.get('text', doc.get('content', str(doc)))
            else:
                text = str(doc)
            
            result = lx.extract(
                text_or_documents=text,
                prompt_description=prompt_description,
                examples=examples,
            )
            results.append(result)
    
    else:  # string
        result = lx.extract(
            text_or_documents=input_source,
            prompt_description=prompt_description,
            examples=examples,
        )
        results.append(result)
    
    return results


def print_results(results: List[lx.data.AnnotatedDocument], source_name: str):
    """
    Print extraction results in a formatted way.
    
    Args:
        results: List of extraction results
        source_name: Name of the input source for display
    """
    print(f"\n  Extraction Results from {source_name}:")
    print("  " + "-" * 50)
    
    total_extractions = 0
    for i, doc in enumerate(results, 1):
        if len(results) > 1:
            print(f"\n  Document {i} (ID: {doc.document_id}):")
        
        if doc.extractions:
            for ext in doc.extractions:
                print(f"    • {ext.extraction_class}: '{ext.extraction_text}'")
                total_extractions += 1
        else:
            print("    No extractions found.")
    
    print(f"\n  Total extractions: {total_extractions}")
    print("  " + "=" * 50)


def main():
    """Main function demonstrating multi-format input handling."""
    
    print("=" * 70)
    print("Pattern 007: Multi-Format Input Handling")
    print("=" * 70)
    print("\nThis pattern demonstrates unified processing of:")
    print("  1. String input (direct text)")
    print("  2. URL input (web content)")
    print("  3. File input (txt, json, jsonl)")
    print("=" * 70)
    
    # Create sample files
    print("\n📁 Creating sample files...")
    txt_file, json_file, jsonl_file = create_sample_files()
    print(f"  ✓ Created: {os.path.basename(txt_file)}")
    print(f"  ✓ Created: {os.path.basename(json_file)}")
    print(f"  ✓ Created: {os.path.basename(jsonl_file)}")
    
    # Define extraction prompt for product reviews
    prompt = """
    Extract the following information from product reviews:
    - product_name: Name of the product being reviewed
    - reviewer_name: Name of the reviewer
    - date: Review date
    - rating: Rating given (e.g., "4.5 stars", "5 out of 5")
    - price: Product price mentioned
    - feature: Product features mentioned (battery, display, etc.)
    - brand: Brand or manufacturer names
    """
    
    # Define examples for few-shot learning
    examples = [
        lx.data.ExampleData(
            text="Review of iPhone 15 by John Smith on Jan 15, 2024. Rating: 5 stars. Price: $999. Great camera and battery life.",
            extractions=[
                lx.data.Extraction(extraction_class="product_name", extraction_text="iPhone 15"),
                lx.data.Extraction(extraction_class="reviewer_name", extraction_text="John Smith"),
                lx.data.Extraction(extraction_class="date", extraction_text="Jan 15, 2024"),
                lx.data.Extraction(extraction_class="rating", extraction_text="5 stars"),
                lx.data.Extraction(extraction_class="price", extraction_text="$999"),
                lx.data.Extraction(extraction_class="feature", extraction_text="camera"),
                lx.data.Extraction(extraction_class="feature", extraction_text="battery life"),
                lx.data.Extraction(extraction_class="brand", extraction_text="iPhone"),
            ]
        ),
        lx.data.ExampleData(
            text="Samsung Galaxy S24 review by Alice Wong, February 2024. 4.5/5 rating. Costs $899. Excellent display quality.",
            extractions=[
                lx.data.Extraction(extraction_class="product_name", extraction_text="Samsung Galaxy S24"),
                lx.data.Extraction(extraction_class="reviewer_name", extraction_text="Alice Wong"),
                lx.data.Extraction(extraction_class="date", extraction_text="February 2024"),
                lx.data.Extraction(extraction_class="rating", extraction_text="4.5/5"),
                lx.data.Extraction(extraction_class="price", extraction_text="$899"),
                lx.data.Extraction(extraction_class="feature", extraction_text="display quality"),
                lx.data.Extraction(extraction_class="brand", extraction_text="Samsung"),
            ]
        ),
    ]
    
    # Check for API key
    api_key = os.environ.get("GOOGLE_API_KEY")
    use_mock = not api_key
    
    if use_mock:
        print("\n⚠️  Warning: GOOGLE_API_KEY not set. Using mock extraction for demonstration.")
        print("   Set your API key to perform live extraction:")
        print("   export GOOGLE_API_KEY='your-api-key'")
    
    # ============================================================
    # Example 1: String Input
    # ============================================================
    print("\n" + "=" * 70)
    print("Example 1: String Input (Direct Text)")
    print("=" * 70)
    
    string_input = """
    Product Review: Gaming Laptop Z1
    
    Reviewed by: David Kim on December 10, 2024
    Rating: 4.8 out of 5 stars
    
    This gaming laptop from Razer delivers exceptional performance.
    Features RTX 4080 graphics, 32GB RAM, and 1TB SSD storage.
    Price point is $2499.99 which is competitive for the specs.
    The 240Hz display makes gaming incredibly smooth.
    """
    
    print("\n📄 Processing string input...")
    if use_mock:
        # Create mock result for demonstration
        mock_result = lx.data.AnnotatedDocument(
            document_id="doc_string_001",
            text=string_input.strip(),
            extractions=[
                lx.data.Extraction(extraction_class="product_name", extraction_text="Gaming Laptop Z1"),
                lx.data.Extraction(extraction_class="reviewer_name", extraction_text="David Kim"),
                lx.data.Extraction(extraction_class="date", extraction_text="December 10, 2024"),
                lx.data.Extraction(extraction_class="rating", extraction_text="4.8 out of 5 stars"),
                lx.data.Extraction(extraction_class="price", extraction_text="$2499.99"),
                lx.data.Extraction(extraction_class="feature", extraction_text="RTX 4080 graphics"),
                lx.data.Extraction(extraction_class="feature", extraction_text="32GB RAM"),
                lx.data.Extraction(extraction_class="feature", extraction_text="1TB SSD storage"),
                lx.data.Extraction(extraction_class="feature", extraction_text="240Hz display"),
                lx.data.Extraction(extraction_class="brand", extraction_text="Razer"),
            ]
        )
        string_results = [mock_result]
        print("  ✓ Using mock extraction (no API key)")
    else:
        string_results = process_input(
            input_source=string_input,
            input_type="string",
            prompt_description=prompt,
            examples=examples
        )
        print("  ✓ Extraction completed")
    
    print_results(string_results, "String Input")
    
    # ============================================================
    # Example 2: URL Input
    # ============================================================
    print("\n" + "=" * 70)
    print("Example 2: URL Input (Web Content)")
    print("=" * 70)
    
    # Using a placeholder URL for demonstration
    url_input = "https://example-tech-reviews.com/smartphone-trends-2024"
    
    print(f"\n🌐 Processing URL: {url_input}")
    if use_mock:
        # Create mock result for demonstration
        mock_content = simulate_url_content(url_input)
        mock_result = lx.data.AnnotatedDocument(
            document_id="doc_url_001",
            text=mock_content.strip(),
            extractions=[
                lx.data.Extraction(extraction_class="product_name", extraction_text="Foldable phones"),
                lx.data.Extraction(extraction_class="date", extraction_text="December 1, 2024"),
                lx.data.Extraction(extraction_class="price", extraction_text="$999"),
                lx.data.Extraction(extraction_class="feature", extraction_text="5G connectivity"),
                lx.data.Extraction(extraction_class="feature", extraction_text="200MP sensors"),
                lx.data.Extraction(extraction_class="feature", extraction_text="AI processing"),
                lx.data.Extraction(extraction_class="brand", extraction_text="Samsung"),
                lx.data.Extraction(extraction_class="brand", extraction_text="Apple"),
                lx.data.Extraction(extraction_class="brand", extraction_text="Google"),
                lx.data.Extraction(extraction_class="brand", extraction_text="OnePlus"),
            ]
        )
        url_results = [mock_result]
        print("  ✓ Using mock extraction (no API key)")
    else:
        url_results = process_input(
            input_source=url_input,
            input_type="url",
            prompt_description=prompt,
            examples=examples
        )
        print("  ✓ Extraction completed")
    
    print_results(url_results, "URL Input")
    
    # ============================================================
    # Example 3: File Input
    # ============================================================
    print("\n" + "=" * 70)
    print("Example 3: File Input (Multiple Formats)")
    print("=" * 70)
    
    # 3a: Text file
    print(f"\n📄 Processing text file...")
    if use_mock:
        mock_result = lx.data.AnnotatedDocument(
            document_id="doc_txt_001",
            text="Sample review text",
            extractions=[
                lx.data.Extraction(extraction_class="product_name", extraction_text="Wireless Headphones Pro"),
                lx.data.Extraction(extraction_class="reviewer_name", extraction_text="Sarah Johnson"),
                lx.data.Extraction(extraction_class="date", extraction_text="October 15, 2024"),
                lx.data.Extraction(extraction_class="rating", extraction_text="4.5 out of 5 stars"),
                lx.data.Extraction(extraction_class="price", extraction_text="$299.99"),
                lx.data.Extraction(extraction_class="feature", extraction_text="30 hours battery"),
                lx.data.Extraction(extraction_class="feature", extraction_text="noise cancellation"),
            ]
        )
        file_results = [mock_result]
        print("  ✓ Using mock extraction (no API key)")
    else:
        file_results = process_input(
            input_source=txt_file,
            input_type="file",
            prompt_description=prompt,
            examples=examples
        )
        print("  ✓ Extraction completed")
    
    print_results(file_results, "Text File")
    
    # 3b: JSON file
    print(f"\n📄 Processing JSON file...")
    if use_mock:
        mock_result = lx.data.AnnotatedDocument(
            document_id="doc_json_001",
            text="SmartWatch Ultra review",
            extractions=[
                lx.data.Extraction(extraction_class="product_name", extraction_text="SmartWatch Ultra"),
                lx.data.Extraction(extraction_class="reviewer_name", extraction_text="Mike Chen"),
                lx.data.Extraction(extraction_class="date", extraction_text="November 3, 2024"),
                lx.data.Extraction(extraction_class="price", extraction_text="$449.99"),
                lx.data.Extraction(extraction_class="feature", extraction_text="heart rate tracking"),
                lx.data.Extraction(extraction_class="feature", extraction_text="sleep patterns"),
                lx.data.Extraction(extraction_class="feature", extraction_text="GPS"),
                lx.data.Extraction(extraction_class="feature", extraction_text="5 days battery"),
            ]
        )
        json_results = [mock_result]
        print("  ✓ Using mock extraction (no API key)")
    else:
        json_results = process_input(
            input_source=json_file,
            input_type="file",
            prompt_description=prompt,
            examples=examples
        )
        print("  ✓ Extraction completed")
    
    print_results(json_results, "JSON File")
    
    # 3c: JSONL file (multiple documents)
    print(f"\n📄 Processing JSONL file (multiple documents)...")
    if use_mock:
        mock_results = [
            lx.data.AnnotatedDocument(
                document_id="doc_001",
                text="Laptop Pro X1 review",
                extractions=[
                    lx.data.Extraction(extraction_class="product_name", extraction_text="Laptop Pro X1"),
                    lx.data.Extraction(extraction_class="reviewer_name", extraction_text="Emily Davis"),
                    lx.data.Extraction(extraction_class="price", extraction_text="$1299"),
                    lx.data.Extraction(extraction_class="feature", extraction_text="16GB RAM"),
                    lx.data.Extraction(extraction_class="feature", extraction_text="512GB SSD"),
                    lx.data.Extraction(extraction_class="feature", extraction_text="8 hours battery"),
                ]
            ),
            lx.data.AnnotatedDocument(
                document_id="doc_002",
                text="Tablet Mini 6 review",
                extractions=[
                    lx.data.Extraction(extraction_class="product_name", extraction_text="Tablet Mini 6"),
                    lx.data.Extraction(extraction_class="reviewer_name", extraction_text="Tom Wilson"),
                    lx.data.Extraction(extraction_class="price", extraction_text="$499"),
                    lx.data.Extraction(extraction_class="feature", extraction_text="64GB storage"),
                    lx.data.Extraction(extraction_class="feature", extraction_text="10.9 inch display"),
                ]
            ),
        ]
        jsonl_results = mock_results
        print("  ✓ Using mock extraction (no API key)")
    else:
        jsonl_results = process_input(
            input_source=jsonl_file,
            input_type="file",
            prompt_description=prompt,
            examples=examples
        )
        print("  ✓ Extraction completed")
    
    print_results(jsonl_results, "JSONL File")
    
    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 70)
    print("Summary: Multi-Format Input Handling")
    print("=" * 70)
    
    all_results = {
        "String Input": string_results,
        "URL Input": url_results,
        "Text File": file_results,
        "JSON File": json_results,
        "JSONL File": jsonl_results,
    }
    
    total_docs = 0
    total_exts = 0
    
    for source, results in all_results.items():
        doc_count = len(results)
        ext_count = sum(len(r.extractions) for r in results)
        total_docs += doc_count
        total_exts += ext_count
        print(f"  • {source}: {doc_count} document(s), {ext_count} extraction(s)")
    
    print("-" * 70)
    print(f"  Total: {total_docs} documents, {total_exts} extractions")
    print("=" * 70)
    
    print("\n✓ Successfully processed all three input types:")
    print("  1. String input - Direct text processing")
    print("  2. URL input - Web content fetching")
    print("  3. File input - TXT, JSON, JSONL formats")
    
    print("\n📁 Sample files location:")
    print(f"  {os.path.dirname(txt_file)}")
    
    # Cleanup
    print("\n🧹 Cleaning up temporary files...")
    try:
        import shutil
        shutil.rmtree(os.path.dirname(txt_file))
        print("  ✓ Temporary files removed")
    except Exception as e:
        print(f"  Note: Could not remove temp files: {e}")
    
    print("\n" + "=" * 70)
    print("Pattern 007 demonstration complete!")
    print("=" * 70)
    
    return 0


if __name__ == "__main__":
    exit(main())
