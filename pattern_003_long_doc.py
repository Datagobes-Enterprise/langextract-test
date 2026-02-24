#!/usr/bin/env python3
"""
Pattern 003: Long Document Processing

This pattern demonstrates processing a long document (>10K characters) using
LangExtract with chunking and parallel extraction.

Key parameters:
- extraction_passes: Multiple passes for higher recall
- max_workers: Parallel chunk processing
- max_char_buffer: Smaller chunks for better accuracy

Reference: docs/DESIGN.md (Pattern 3)
"""

import langextract as lx


def get_long_customer_feedback() -> str:
    """
    Generate a long customer feedback document (>10K characters)
    simulating a large corpus of product reviews.
    """
    # Base template for generating varied reviews
    review_templates = [
        "I purchased the {product} from {company} on {date}. The {feature1} was {sentiment1}, but the {feature2} felt {sentiment2}. Overall, I would {recommend} this to others looking for {use_case}.",
        "My experience with {company}'s {product} has been {sentiment_overall}. After {usage_time}, I noticed {issue} which {resolution}. Customer service was {service_rating}.",
        "The {product} exceeded my expectations in terms of {feature1}. However, {feature2} could use some improvement. I bought this for {use_case} and it {performance}.",
        "Review for {product}: {sentiment_overall} quality. Purchased on {date} from {company}. {feature1} works great, {feature2} not so much. {recommend}.",
        "I've been using {company}'s {product} for {usage_time} now. {issue} occurred after {time_to_issue}. {resolution}. Would rate {rating}/5 stars.",
    ]
    
    products = [
        ("UltraPhone X1", "TechCorp Industries", "smartphone", "daily communication and photography"),
        ("PowerLaptop Pro", "CompuTech Solutions", "laptop", "software development work"),
        ("SmartWatch Elite", "WearableTech Co", "smartwatch", "fitness tracking"),
        ("WirelessBuds Max", "AudioPhile Systems", "earbuds", "music listening during commute"),
        ("HomeHub Central", "SmartLiving Inc", "smart home hub", "home automation"),
        ("GamingConsole X", "GameWorld Entertainment", "gaming console", "gaming and entertainment"),
        ("TabletPro 12", "TechCorp Industries", "tablet", "digital art creation"),
        ("FitnessTracker V2", "WearableTech Co", "fitness band", "health monitoring"),
        ("CoffeeMaker Deluxe", "BrewMaster Appliances", "coffee machine", "morning coffee routine"),
        ("RobotVacuum AI", "SmartLiving Inc", "robot vacuum", "home cleaning"),
    ]
    
    features_pool = [
        ("battery life", "excellent", "charging speed", "somewhat slow"),
        ("display quality", "outstanding", "brightness in sunlight", "disappointing"),
        ("build quality", "premium", "weight", "a bit heavy"),
        ("sound quality", "crystal clear", "noise cancellation", "average"),
        ("user interface", "intuitive", "learning curve", "steep"),
        ("processing speed", "blazing fast", "heating issues", "concerning"),
        ("camera quality", "professional-grade", "low light performance", "mediocre"),
        ("durability", "rugged", "design aesthetics", "outdated"),
        ("connectivity", "seamless", "app compatibility", "limited"),
        ("value for money", "reasonable", "subscription costs", "expensive"),
    ]
    
    sentiments = [
        ("very satisfied", "highly recommend", "5"),
        ("somewhat satisfied", "recommend with reservations", "4"),
        ("neutral", "might recommend", "3"),
        ("somewhat dissatisfied", "hesitate to recommend", "2"),
        ("very disappointed", "not recommend", "1"),
    ]
    
    issues_resolutions = [
        ("a minor software glitch", "was resolved with a firmware update"),
        ("connectivity problems", "required contacting support for a replacement"),
        ("battery drain", "improved after disabling certain features"),
        ("overheating during use", "was addressed by the manufacturer in a patch"),
        ("syncing issues with the app", "never got fully resolved"),
    ]
    
    dates = ["January 15, 2024", "February 3, 2024", "March 12, 2024", "April 8, 2024", "May 20, 2024",
             "June 1, 2024", "July 14, 2024", "August 22, 2024", "September 5, 2024", "October 18, 2024"]
    
    usage_times = ["2 weeks", "1 month", "3 months", "6 months", "1 year", "18 months", "2 years"]
    time_to_issues = ["3 days", "1 week", "2 weeks", "1 month", "3 months"]
    service_ratings = ["exceptional", "helpful", "responsive", "slow", "unhelpful", "non-existent"]
    
    import random
    random.seed(42)  # For reproducibility
    
    reviews = []
    
    # Generate enough reviews to exceed 10K characters
    for i in range(50):
        template = random.choice(review_templates)
        product, company, category, use_case = random.choice(products)
        feature1, sentiment1, feature2, sentiment2 = random.choice(features_pool)
        sentiment_overall, recommend, rating = random.choice(sentiments)
        issue, resolution = random.choice(issues_resolutions)
        date = random.choice(dates)
        usage_time = random.choice(usage_times)
        time_to_issue = random.choice(time_to_issues)
        service_rating = random.choice(service_ratings)
        
        # Random performance statement
        performance_options = [
            "performs exceptionally well",
            "meets my basic needs",
            "falls short of expectations",
            "works perfectly for my use case",
            "has some quirks but gets the job done"
        ]
        performance = random.choice(performance_options)
        
        review = template.format(
            product=product,
            company=company,
            category=category,
            use_case=use_case,
            feature1=feature1,
            sentiment1=sentiment1,
            feature2=feature2,
            sentiment2=sentiment2,
            sentiment_overall=sentiment_overall,
            recommend=recommend,
            rating=rating,
            issue=issue,
            resolution=resolution,
            date=date,
            usage_time=usage_time,
            time_to_issue=time_to_issue,
            service_rating=service_rating,
            performance=performance
        )
        
        # Add review metadata
        review_header = f"\n{'='*60}\nReview #{i+1} - {product} - {date}\n{'='*60}\n"
        review_footer = f"\nRating: {rating}/5 stars | Verified Purchase: {'Yes' if random.random() > 0.3 else 'No'}\n"
        
        full_review = review_header + review + review_footer
        reviews.append(full_review)
    
    # Add a summary section
    summary = """
================================================================================
                        CUSTOMER FEEDBACK ANALYSIS SUMMARY
================================================================================

This document contains 50 customer reviews collected from various e-commerce
platforms and direct customer feedback channels during 2024. The reviews cover
10 different product categories from 5 major technology and appliance companies.

PRODUCT CATEGORIES COVERED:
- Smartphones (UltraPhone X1)
- Laptops (PowerLaptop Pro)
- Smartwatches (SmartWatch Elite, FitnessTracker V2)
- Audio Devices (WirelessBuds Max)
- Smart Home (HomeHub Central, RobotVacuum AI)
- Gaming (GamingConsole X)
- Tablets (TabletPro 12)
- Appliances (CoffeeMaker Deluxe)

COMPANIES ANALYZED:
- TechCorp Industries
- CompuTech Solutions
- WearableTech Co
- AudioPhile Systems
- SmartLiving Inc
- GameWorld Entertainment
- BrewMaster Appliances

METHODOLOGY:
Reviews were collected using automated scraping tools and manual submissions.
Each review includes product ratings, usage duration, specific feature feedback,
issue reports, and resolution outcomes where applicable.

================================================================================
                              INDIVIDUAL REVIEWS
================================================================================
"""
    
    document = summary + "".join(reviews)
    
    # Add footer
    footer = """
================================================================================
                              END OF DOCUMENT
================================================================================

Total Reviews: 50
Average Rating: Calculated from individual ratings
Most Common Issues: Battery life, software glitches, connectivity
Most Praised Features: Build quality, display, sound quality

For questions about this dataset, contact: feedback@langextract-test.example.com
================================================================================
"""
    
    document += footer
    
    return document


def get_extraction_examples() -> list:
    """
    Provide examples for the extraction model to learn from.
    These examples demonstrate the expected extraction format.
    """
    return [
        lx.data.ExampleData(
            text="I purchased the UltraPhone X1 from TechCorp Industries on January 15, 2024. The battery life was excellent, but the charging speed felt somewhat slow. Overall, I would highly recommend this to others looking for daily communication and photography.",
            extractions=[
                lx.data.Extraction(
                    extraction_class="product_name",
                    extraction_text="UltraPhone X1",
                    attributes={"company": "TechCorp Industries", "category": "smartphone"}
                ),
                lx.data.Extraction(
                    extraction_class="review_date",
                    extraction_text="January 15, 2024"
                ),
                lx.data.Extraction(
                    extraction_class="positive_feature",
                    extraction_text="battery life",
                    attributes={"sentiment": "excellent"}
                ),
                lx.data.Extraction(
                    extraction_class="negative_feature",
                    extraction_text="charging speed",
                    attributes={"sentiment": "somewhat slow"}
                ),
                lx.data.Extraction(
                    extraction_class="recommendation",
                    extraction_text="highly recommend"
                ),
                lx.data.Extraction(
                    extraction_class="use_case",
                    extraction_text="daily communication and photography"
                ),
            ]
        ),
        lx.data.ExampleData(
            text="My experience with WearableTech Co's SmartWatch Elite has been very satisfied. After 3 months, I noticed a minor software glitch which was resolved with a firmware update. Customer service was helpful.",
            extractions=[
                lx.data.Extraction(
                    extraction_class="product_name",
                    extraction_text="SmartWatch Elite",
                    attributes={"company": "WearableTech Co", "category": "smartwatch"}
                ),
                lx.data.Extraction(
                    extraction_class="usage_duration",
                    extraction_text="3 months"
                ),
                lx.data.Extraction(
                    extraction_class="issue_reported",
                    extraction_text="minor software glitch",
                    attributes={"resolution": "resolved with firmware update"}
                ),
                lx.data.Extraction(
                    extraction_class="customer_service_rating",
                    extraction_text="helpful"
                ),
                lx.data.Extraction(
                    extraction_class="overall_sentiment",
                    extraction_text="very satisfied"
                ),
            ]
        ),
        lx.data.ExampleData(
            text="The PowerLaptop Pro exceeded my expectations in terms of processing speed. However, heating issues could use some improvement. I bought this for software development work and it performs exceptionally well. Rating: 4/5 stars",
            extractions=[
                lx.data.Extraction(
                    extraction_class="product_name",
                    extraction_text="PowerLaptop Pro",
                    attributes={"company": "CompuTech Solutions", "category": "laptop"}
                ),
                lx.data.Extraction(
                    extraction_class="positive_feature",
                    extraction_text="processing speed",
                    attributes={"sentiment": "exceeded expectations"}
                ),
                lx.data.Extraction(
                    extraction_class="negative_feature",
                    extraction_text="heating issues",
                    attributes={"sentiment": "could use improvement"}
                ),
                lx.data.Extraction(
                    extraction_class="use_case",
                    extraction_text="software development work"
                ),
                lx.data.Extraction(
                    extraction_class="performance_assessment",
                    extraction_text="performs exceptionally well"
                ),
                lx.data.Extraction(
                    extraction_class="rating",
                    extraction_text="4/5 stars"
                ),
            ]
        ),
        lx.data.ExampleData(
            text="Review for WirelessBuds Max: reasonable value for money. Purchased on March 12, 2024 from AudioPhile Systems. sound quality works great, noise cancellation not so much. recommend with reservations.",
            extractions=[
                lx.data.Extraction(
                    extraction_class="product_name",
                    extraction_text="WirelessBuds Max",
                    attributes={"company": "AudioPhile Systems", "category": "earbuds"}
                ),
                lx.data.Extraction(
                    extraction_class="review_date",
                    extraction_text="March 12, 2024"
                ),
                lx.data.Extraction(
                    extraction_class="value_assessment",
                    extraction_text="reasonable value for money"
                ),
                lx.data.Extraction(
                    extraction_class="positive_feature",
                    extraction_text="sound quality",
                    attributes={"assessment": "works great"}
                ),
                lx.data.Extraction(
                    extraction_class="negative_feature",
                    extraction_text="noise cancellation",
                    attributes={"assessment": "not so much"}
                ),
                lx.data.Extraction(
                    extraction_class="recommendation",
                    extraction_text="recommend with reservations"
                ),
            ]
        ),
    ]


def extract_from_long_document(
    document: str,
    extraction_passes: int = 3,
    max_workers: int = 20,
    max_char_buffer: int = 1000
) -> lx.data.ExtractionResult:
    """
    Extract structured information from a long document using LangExtract
    with chunking and parallel processing.
    
    Args:
        document: The long text document to process
        extraction_passes: Number of extraction passes (higher = better recall)
        max_workers: Maximum parallel workers for chunk processing
        max_char_buffer: Character buffer size for chunks (smaller = more accurate)
    
    Returns:
        ExtractionResult containing all extracted entities
    """
    prompt = """Extract customer feedback information from product reviews.

Identify and extract the following entities:
- product_name: The name of the product being reviewed (include company and category as attributes)
- review_date: When the review was written
- usage_duration: How long the customer has used the product
- positive_feature: Features that received positive feedback (include sentiment as attribute)
- negative_feature: Features that received negative feedback (include sentiment as attribute)
- issue_reported: Any problems or issues mentioned (include resolution status if available)
- customer_service_rating: Rating of customer service experience
- overall_sentiment: General satisfaction level
- recommendation: Whether the reviewer recommends the product
- use_case: What the product is used for
- rating: Numerical rating given (e.g., "4/5 stars")
- value_assessment: Comments about value for money
- performance_assessment: How well the product performs its function
"""

    examples = get_extraction_examples()
    
    print(f"Starting long document extraction...")
    print(f"Document length: {len(document):,} characters")
    print(f"Configuration:")
    print(f"  - Extraction passes: {extraction_passes}")
    print(f"  - Max workers: {max_workers}")
    print(f"  - Max char buffer: {max_char_buffer}")
    print(f"  - Model: gemini-2.5-flash")
    print()
    
    result = lx.extract(
        text_or_documents=document,
        prompt_description=prompt,
        examples=examples,
        model_id="gemini-2.5-flash",
        extraction_passes=extraction_passes,
        max_workers=max_workers,
        max_char_buffer=max_char_buffer
    )
    
    return result


def analyze_extractions(result: lx.data.ExtractionResult) -> dict:
    """
    Analyze and summarize the extraction results.
    
    Args:
        result: The ExtractionResult from lx.extract()
    
    Returns:
        Dictionary containing analysis summary
    """
    extractions = result.extractions
    
    # Count by extraction class
    class_counts = {}
    for ext in extractions:
        cls = ext.extraction_class
        class_counts[cls] = class_counts.get(cls, 0) + 1
    
    # Group by product
    products = {}
    for ext in extractions:
        if ext.extraction_class == "product_name":
            product = ext.extraction_text
            if product not in products:
                products[product] = {
                    "company": ext.attributes.get("company", "unknown"),
                    "category": ext.attributes.get("category", "unknown"),
                    "mentions": 0
                }
            products[product]["mentions"] += 1
    
    # Sentiment analysis
    positive_features = [ext.extraction_text for ext in extractions 
                        if ext.extraction_class == "positive_feature"]
    negative_features = [ext.extraction_text for ext in extractions 
                        if ext.extraction_class == "negative_feature"]
    
    # Issues
    issues = [(ext.extraction_text, ext.attributes.get("resolution", "unknown")) 
              for ext in extractions if ext.extraction_class == "issue_reported"]
    
    return {
        "total_extractions": len(extractions),
        "class_distribution": class_counts,
        "products_found": products,
        "positive_features": positive_features,
        "negative_features": negative_features,
        "issues_reported": issues
    }


def main():
    """Main execution function demonstrating Pattern 003."""
    print("=" * 80)
    print("Pattern 003: Long Document Processing")
    print("=" * 80)
    print()
    
    # Generate long document
    document = get_long_customer_feedback()
    print(f"Generated document with {len(document):,} characters")
    print(f"Document exceeds 10K characters: {len(document) > 10000}")
    print()
    
    # Extract with different configurations to demonstrate parameter effects
    configurations = [
        {"extraction_passes": 2, "max_workers": 10, "max_char_buffer": 1500, "name": "Conservative"},
        {"extraction_passes": 3, "max_workers": 20, "max_char_buffer": 1000, "name": "Balanced"},
    ]
    
    results = []
    
    for config in configurations:
        print("\n" + "=" * 80)
        print(f"Running extraction with {config['name']} configuration...")
        print("=" * 80)
        
        try:
            result = extract_from_long_document(
                document=document,
                extraction_passes=config["extraction_passes"],
                max_workers=config["max_workers"],
                max_char_buffer=config["max_char_buffer"]
            )
            results.append((config["name"], result))
            
            # Analyze results
            analysis = analyze_extractions(result)
            
            print(f"\nExtraction Summary ({config['name']}):")
            print(f"  Total extractions: {analysis['total_extractions']}")
            print(f"  Extraction classes found: {list(analysis['class_distribution'].keys())}")
            print(f"  Products identified: {len(analysis['products_found'])}")
            
            for product, info in analysis['products_found'].items():
                print(f"    - {product} ({info['company']}, {info['category']}): {info['mentions']} mentions")
            
            print(f"\n  Positive features mentioned: {len(analysis['positive_features'])}")
            print(f"  Negative features mentioned: {len(analysis['negative_features'])}")
            print(f"  Issues reported: {len(analysis['issues_reported'])}")
            
        except Exception as e:
            print(f"Error during extraction: {e}")
            import traceback
            traceback.print_exc()
    
    # Save results for visualization
    print("\n" + "=" * 80)
    print("Saving results...")
    print("=" * 80)
    
    try:
        if results:
            # Save the balanced configuration results
            _, best_result = results[-1]
            lx.io.save_annotated_documents([best_result], output_name="pattern_003_extractions.jsonl")
            print("Results saved to: pattern_003_extractions.jsonl")
            
            # Generate visualization
            html = lx.visualize("pattern_003_extractions.jsonl")
            with open("pattern_003_review.html", "w") as f:
                f.write(html.data if hasattr(html, 'data') else html)
            print("Visualization saved to: pattern_003_review.html")
    except Exception as e:
        print(f"Note: Could not save results: {e}")
    
    print("\n" + "=" * 80)
    print("Pattern 003 execution complete!")
    print("=" * 80)
    print("\nKey takeaways:")
    print("- extraction_passes: Higher values improve recall but increase API calls")
    print("- max_workers: Tune based on your API rate limits")
    print("- max_char_buffer: Smaller chunks (1000-1500) improve accuracy")
    print("- Long documents are automatically chunked and processed in parallel")


if __name__ == "__main__":
    main()
