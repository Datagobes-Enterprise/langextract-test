#!/usr/bin/env python3
"""
Pattern 006: Interactive Visualization for Review

This script demonstrates the human-in-the-loop validation workflow using
LangExtract's visualization capabilities. It generates an interactive HTML
file for reviewing extraction results.

Workflow:
    1. Extract entities from sample text
    2. Save results as JSONL for persistence
    3. Generate interactive HTML visualization
    4. Review extractions in browser with highlighted entities

Usage:
    python3 pattern_006_visualize.py

Output:
    - sample_extractions.jsonl - Extraction results in JSONL format
    - review.html - Interactive HTML visualization
"""

import json
import os
import langextract as lx


def create_sample_extractions():
    """
    Create sample extraction results for demonstration.
    In production, these would come from lx.extract() calls.
    """
    # Sample medical text
    input_text = """
    Patient John Doe, 45 years old, was admitted on March 15, 2024.
    He was prescribed Metformin 500mg twice daily for diabetes management.
    Additionally, Lisinopril 10mg was prescribed once daily for hypertension.
    The patient has a history of asthma and takes Albuterol as needed.
    Dr. Sarah Smith is the attending physician.
    """

    # Define extraction prompt
    prompt = """
    Extract the following information from medical text:
    - patient_name: Full name of the patient
    - age: Patient's age
    - date: Any dates mentioned (admission, discharge, etc.)
    - medication: Names of medications prescribed
    - dosage: Dosage amounts and units
    - frequency: How often medication is taken
    - condition: Medical conditions or diagnoses
    - physician: Names of doctors mentioned
    """

    # Define examples for few-shot learning
    examples = [
        lx.data.ExampleData(
            text="Patient Jane Smith, 32 years old, admitted on January 10, 2024.",
            extractions=[
                lx.data.Extraction(extraction_class="patient_name", extraction_text="Jane Smith"),
                lx.data.Extraction(extraction_class="age", extraction_text="32 years old"),
                lx.data.Extraction(extraction_class="date", extraction_text="January 10, 2024"),
            ]
        ),
        lx.data.ExampleData(
            text="Prescribed Amoxicillin 250mg three times daily for infection by Dr. Brown.",
            extractions=[
                lx.data.Extraction(extraction_class="medication", extraction_text="Amoxicillin"),
                lx.data.Extraction(extraction_class="dosage", extraction_text="250mg"),
                lx.data.Extraction(extraction_class="frequency", extraction_text="three times daily"),
                lx.data.Extraction(extraction_class="condition", extraction_text="infection"),
                lx.data.Extraction(extraction_class="physician", extraction_text="Dr. Brown"),
            ]
        ),
    ]

    print("=" * 60)
    print("Pattern 006: Interactive Visualization for Review")
    print("=" * 60)
    print("\nStep 1: Performing extraction...")
    print("-" * 60)

    # Check for API key
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Warning: GOOGLE_API_KEY not set. Using mock data for demonstration.")
        print("Set your API key to perform live extraction:")
        print("  export GOOGLE_API_KEY='your-api-key'")
        return create_mock_extractions(input_text)

    try:
        # Perform extraction
        result = lx.extract(
            text_or_documents=input_text,
            prompt_description=prompt,
            examples=examples,
            model_id="gemini-2.5-flash",
        )
        print(f"✓ Extraction completed: {len(result.extractions)} entities found")
        return [result]
    except Exception as e:
        print(f"Extraction failed: {e}")
        print("Falling back to mock data for demonstration...")
        return create_mock_extractions(input_text)


def create_mock_extractions(input_text):
    """Create mock extraction results for demonstration without API."""
    mock_extractions = [
        lx.data.Extraction(
            extraction_class="patient_name",
            extraction_text="John Doe",
            char_interval=lx.data.CharInterval(start_pos=13, end_pos=21)
        ),
        lx.data.Extraction(
            extraction_class="age",
            extraction_text="45 years old",
            char_interval=lx.data.CharInterval(start_pos=23, end_pos=35)
        ),
        lx.data.Extraction(
            extraction_class="date",
            extraction_text="March 15, 2024",
            char_interval=lx.data.CharInterval(start_pos=56, end_pos=70)
        ),
        lx.data.Extraction(
            extraction_class="medication",
            extraction_text="Metformin",
            char_interval=lx.data.CharInterval(start_pos=93, end_pos=102)
        ),
        lx.data.Extraction(
            extraction_class="dosage",
            extraction_text="500mg",
            char_interval=lx.data.CharInterval(start_pos=103, end_pos=108)
        ),
        lx.data.Extraction(
            extraction_class="frequency",
            extraction_text="twice daily",
            char_interval=lx.data.CharInterval(start_pos=109, end_pos=120)
        ),
        lx.data.Extraction(
            extraction_class="condition",
            extraction_text="diabetes",
            char_interval=lx.data.CharInterval(start_pos=126, end_pos=134)
        ),
        lx.data.Extraction(
            extraction_class="medication",
            extraction_text="Lisinopril",
            char_interval=lx.data.CharInterval(start_pos=153, end_pos=163)
        ),
        lx.data.Extraction(
            extraction_class="dosage",
            extraction_text="10mg",
            char_interval=lx.data.CharInterval(start_pos=164, end_pos=168)
        ),
        lx.data.Extraction(
            extraction_class="frequency",
            extraction_text="once daily",
            char_interval=lx.data.CharInterval(start_pos=183, end_pos=193)
        ),
        lx.data.Extraction(
            extraction_class="condition",
            extraction_text="hypertension",
            char_interval=lx.data.CharInterval(start_pos=199, end_pos=211)
        ),
        lx.data.Extraction(
            extraction_class="medication",
            extraction_text="Albuterol",
            char_interval=lx.data.CharInterval(start_pos=255, end_pos=264)
        ),
        lx.data.Extraction(
            extraction_class="condition",
            extraction_text="asthma",
            char_interval=lx.data.CharInterval(start_pos=233, end_pos=239)
        ),
        lx.data.Extraction(
            extraction_class="physician",
            extraction_text="Dr. Sarah Smith",
            char_interval=lx.data.CharInterval(start_pos=288, end_pos=303)
        ),
    ]

    mock_doc = lx.data.AnnotatedDocument(
        document_id="doc_001",
        text=input_text.strip(),
        extractions=mock_extractions,
    )

    print(f"✓ Using mock data: {len(mock_extractions)} entities")
    return [mock_doc]


def save_extractions_to_jsonl(documents, output_file="sample_extractions.jsonl"):
    """
    Save extraction results to JSONL format.
    
    Args:
        documents: List of AnnotatedDocument objects
        output_file: Path to output JSONL file
    """
    print(f"\nStep 2: Saving extractions to {output_file}...")
    
    # Convert to JSONL format manually for demonstration
    with open(output_file, 'w') as f:
        for doc in documents:
            record = {
                "document_id": doc.document_id,
                "text": doc.text,
                "extractions": [
                    {
                        "extraction_class": e.extraction_class,
                        "extraction_text": e.extraction_text,
                        "char_interval": {
                            "start_pos": e.char_interval.start_pos,
                            "end_pos": e.char_interval.end_pos
                        } if e.char_interval else None,
                        "attributes": e.attributes if e.attributes else {}
                    }
                    for e in doc.extractions
                ],
                "metadata": {}
            }
            f.write(json.dumps(record) + '\n')
    
    print(f"✓ Saved to {output_file}")
    return output_file


def generate_visualization(jsonl_file, output_html="review.html"):
    """
    Generate interactive HTML visualization from JSONL file.
    
    Args:
        jsonl_file: Path to JSONL file with extraction results
        output_html: Path to output HTML file
    """
    print(f"\nStep 3: Generating interactive visualization...")
    print("-" * 60)
    
    try:
        # Generate HTML visualization using langextract
        html_result = lx.visualize(jsonl_file)
        
        # Handle different return types
        if hasattr(html_result, 'data'):
            html_content = html_result.data
        else:
            html_content = str(html_result)
        
        # Write to file
        with open(output_html, 'w') as f:
            f.write(html_content)
        
        print(f"✓ Generated {output_html}")
        return output_html
        
    except Exception as e:
        print(f"Visualization generation failed: {e}")
        print("Creating fallback visualization...")
        return create_fallback_visualization(jsonl_file, output_html)


def create_fallback_visualization(jsonl_file, output_html):
    """Create a fallback HTML visualization if lx.visualize fails."""
    
    # Read the JSONL file
    with open(jsonl_file, 'r') as f:
        data = [json.loads(line) for line in f]
    
    # Generate HTML with interactive elements
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LangExtract - Interactive Review</title>
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            color: #333;
            background: #f5f5f5;
            padding: 20px;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
        }
        .header h1 {
            font-size: 28px;
            margin-bottom: 10px;
        }
        .header p {
            opacity: 0.9;
        }
        .stats {
            display: flex;
            gap: 30px;
            margin-top: 20px;
            flex-wrap: wrap;
        }
        .stat-item {
            background: rgba(255,255,255,0.2);
            padding: 10px 20px;
            border-radius: 6px;
        }
        .stat-value {
            font-size: 24px;
            font-weight: bold;
        }
        .stat-label {
            font-size: 12px;
            text-transform: uppercase;
            opacity: 0.8;
        }
        .content {
            display: grid;
            grid-template-columns: 1fr 400px;
            gap: 0;
        }
        @media (max-width: 900px) {
            .content {
                grid-template-columns: 1fr;
            }
        }
        .text-panel {
            padding: 30px;
            border-right: 1px solid #e0e0e0;
        }
        .text-panel h2 {
            margin-bottom: 20px;
            color: #444;
        }
        .document-text {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 6px;
            line-height: 2;
            font-size: 15px;
            white-space: pre-wrap;
        }
        .extraction-highlight {
            display: inline;
            padding: 2px 6px;
            border-radius: 4px;
            cursor: pointer;
            transition: all 0.2s;
            font-weight: 500;
        }
        .extraction-highlight:hover {
            transform: scale(1.05);
            box-shadow: 0 2px 8px rgba(0,0,0,0.2);
        }
        .extraction-highlight.patient_name { background: #e3f2fd; color: #1565c0; border: 1px solid #90caf9; }
        .extraction-highlight.age { background: #f3e5f5; color: #7b1fa2; border: 1px solid #ce93d8; }
        .extraction-highlight.date { background: #e8f5e9; color: #2e7d32; border: 1px solid #a5d6a7; }
        .extraction-highlight.medication { background: #fff3e0; color: #ef6c00; border: 1px solid #ffcc80; }
        .extraction-highlight.dosage { background: #fce4ec; color: #c2185b; border: 1px solid #f48fb1; }
        .extraction-highlight.frequency { background: #e0f2f1; color: #00695c; border: 1px solid #80cbc4; }
        .extraction-highlight.condition { background: #ffebee; color: #c62828; border: 1px solid #ef9a9a; }
        .extraction-highlight.physician { background: #e8eaf6; color: #3949ab; border: 1px solid #9fa8da; }
        .sidebar {
            padding: 30px;
            background: #fafafa;
        }
        .sidebar h2 {
            margin-bottom: 20px;
            color: #444;
        }
        .filter-controls {
            margin-bottom: 20px;
        }
        .filter-btn {
            display: inline-block;
            padding: 6px 12px;
            margin: 4px;
            border: 1px solid #ddd;
            background: white;
            border-radius: 20px;
            cursor: pointer;
            font-size: 12px;
            transition: all 0.2s;
        }
        .filter-btn:hover, .filter-btn.active {
            background: #667eea;
            color: white;
            border-color: #667eea;
        }
        .extraction-list {
            max-height: 500px;
            overflow-y: auto;
        }
        .extraction-item {
            background: white;
            padding: 15px;
            margin-bottom: 10px;
            border-radius: 6px;
            border-left: 4px solid #667eea;
            cursor: pointer;
            transition: all 0.2s;
        }
        .extraction-item:hover {
            transform: translateX(5px);
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        .extraction-item .class-tag {
            display: inline-block;
            padding: 2px 8px;
            background: #667eea;
            color: white;
            border-radius: 4px;
            font-size: 11px;
            text-transform: uppercase;
            margin-bottom: 5px;
        }
        .extraction-item .text {
            font-weight: 500;
            color: #333;
        }
        .extraction-item .position {
            font-size: 12px;
            color: #888;
            margin-top: 5px;
        }
        .actions {
            padding: 20px 30px;
            background: #f0f0f0;
            border-top: 1px solid #e0e0e0;
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }
        .btn {
            padding: 10px 20px;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            font-size: 14px;
            transition: all 0.2s;
        }
        .btn-primary {
            background: #667eea;
            color: white;
        }
        .btn-primary:hover {
            background: #5a6fd6;
        }
        .btn-secondary {
            background: white;
            color: #333;
            border: 1px solid #ddd;
        }
        .btn-secondary:hover {
            background: #f5f5f5;
        }
        .legend {
            padding: 20px 30px;
            background: #f8f9fa;
            border-top: 1px solid #e0e0e0;
        }
        .legend h3 {
            margin-bottom: 15px;
            font-size: 14px;
            color: #666;
        }
        .legend-items {
            display: flex;
            flex-wrap: wrap;
            gap: 15px;
        }
        .legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 13px;
        }
        .legend-color {
            width: 20px;
            height: 20px;
            border-radius: 4px;
            border: 1px solid rgba(0,0,0,0.1);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔍 LangExtract Review</h1>
            <p>Interactive visualization for extraction validation</p>
            <div class="stats">
                <div class="stat-item">
                    <div class="stat-value" id="total-docs">""" + str(len(data)) + """</div>
                    <div class="stat-label">Documents</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value" id="total-ext">""" + str(sum(len(d['extractions']) for d in data)) + """</div>
                    <div class="stat-label">Extractions</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value" id="total-classes">""" + str(len(set(e['extraction_class'] for d in data for e in d['extractions']))) + """</div>
                    <div class="stat-label">Entity Types</div>
                </div>
            </div>
        </div>
        
        <div class="content">
            <div class="text-panel">
                <h2>📄 Document Text</h2>
                <div class="document-text" id="doc-text">"""
    
    # Generate highlighted text
    for doc in data:
        text = doc['text']
        extractions = sorted(doc['extractions'], 
                           key=lambda x: x['char_interval']['start'] if x['char_interval'] else 0,
                           reverse=True)
        
        for ext in extractions:
            if ext['char_interval']:
                start = ext['char_interval']['start']
                end = ext['char_interval']['end']
                cls = ext['extraction_class']
                txt = ext['extraction_text']
                highlighted = f'<span class="extraction-highlight {cls}" title="{cls}: {txt}">{txt}</span>'
                text = text[:start] + highlighted + text[end:]
        
        html_content += text + "</div></div>"
    
    # Sidebar with extraction list
    html_content += """
            <div class="sidebar">
                <h2>📋 Extractions</h2>
                <div class="filter-controls">
                    <span class="filter-btn active" onclick="filterBy('all')">All</span>"""
    
    # Add filter buttons for each class
    all_classes = sorted(set(e['extraction_class'] for d in data for e in d['extractions']))
    for cls in all_classes:
        html_content += f'<span class="filter-btn" onclick="filterBy(\'{cls}\')">{cls}</span>'
    
    html_content += """
                </div>
                <div class="extraction-list" id="extraction-list">"""
    
    # Add extraction items
    for doc in data:
        for ext in doc['extractions']:
            cls = ext['extraction_class']
            txt = ext['extraction_text']
            pos = f"Position: {ext['char_interval']['start']}-{ext['char_interval']['end']}" if ext['char_interval'] else ""
            html_content += f"""
                    <div class="extraction-item" data-class="{cls}">
                        <span class="class-tag">{cls}</span>
                        <div class="text">{txt}</div>
                        <div class="position">{pos}</div>
                    </div>"""
    
    html_content += """
                </div>
            </div>
        </div>
        
        <div class="actions">
            <button class="btn btn-primary" onclick="exportApproved()">✓ Export Approved</button>
            <button class="btn btn-secondary" onclick="exportJSONL()">📥 Download JSONL</button>
            <button class="btn btn-secondary" onclick="window.print()">🖨️ Print Report</button>
        </div>
        
        <div class="legend">
            <h3>Entity Type Legend</h3>
            <div class="legend-items">"""
    
    # Add legend items
    colors = {
        'patient_name': '#e3f2fd',
        'age': '#f3e5f5',
        'date': '#e8f5e9',
        'medication': '#fff3e0',
        'dosage': '#fce4ec',
        'frequency': '#e0f2f1',
        'condition': '#ffebee',
        'physician': '#e8eaf6'
    }
    for cls in all_classes:
        color = colors.get(cls, '#e0e0e0')
        html_content += f"""
                <div class="legend-item">
                    <div class="legend-color" style="background: {color}"></div>
                    <span>{cls}</span>
                </div>"""
    
    html_content += """
            </div>
        </div>
    </div>
    
    <script>
        function filterBy(className) {
            const items = document.querySelectorAll('.extraction-item');
            const buttons = document.querySelectorAll('.filter-btn');
            
            buttons.forEach(btn => btn.classList.remove('active'));
            event.target.classList.add('active');
            
            items.forEach(item => {
                if (className === 'all' || item.dataset.class === className) {
                    item.style.display = 'block';
                } else {
                    item.style.display = 'none';
                }
            });
        }
        
        function exportApproved() {
            alert('In production, this would export approved extractions to your data pipeline.');
        }
        
        function exportJSONL() {
            window.location.href = 'sample_extractions.jsonl';
        }
        
        // Highlight extraction on hover
        document.querySelectorAll('.extraction-item').forEach(item => {
            item.addEventListener('mouseenter', function() {
                this.style.background = '#e3f2fd';
            });
            item.addEventListener('mouseleave', function() {
                this.style.background = 'white';
            });
        });
    </script>
</body>
</html>"""
    
    with open(output_html, 'w') as f:
        f.write(html_content)
    
    print(f"✓ Generated fallback {output_html}")
    return output_html


def main():
    """Main function implementing the review workflow."""
    
    # Step 1: Create/get extraction results
    documents = create_sample_extractions()
    
    # Step 2: Save to JSONL
    jsonl_file = save_extractions_to_jsonl(documents)
    
    # Step 3: Generate visualization
    html_file = generate_visualization(jsonl_file)
    
    # Summary
    print("\n" + "=" * 60)
    print("Review Workflow Complete!")
    print("=" * 60)
    print(f"\n📁 Generated Files:")
    print(f"   • {jsonl_file} - Extraction results (JSONL)")
    print(f"   • {html_file} - Interactive visualization (HTML)")
    print(f"\n📖 Next Steps:")
    print(f"   1. Open {html_file} in your browser")
    print(f"   2. Review highlighted extractions")
    print(f"   3. Use filter buttons to focus on specific entity types")
    print(f"   4. Export approved extractions to your pipeline")
    print(f"\n💡 Tip: The visualization includes:")
    print(f"   - Color-coded entity highlighting")
    print(f"   - Interactive filtering by entity type")
    print(f"   - Document statistics dashboard")
    print(f"   - Export functionality")
    print("=" * 60)
    
    return 0


if __name__ == "__main__":
    exit(main())
