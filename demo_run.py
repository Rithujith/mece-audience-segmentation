#!/usr/bin/env python3
"""
Quick Demo Script - MECE Audience Segmentation
Shows sample outputs and system capabilities.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import json
from pathlib import Path

def generate_demo_segments():
    """Generate sample segment data for demonstration."""

    segments = [
        {
            'segment_id': 'high_value_frequent',
            'name': 'High-Value Frequent Abandoners',
            'description': 'Users with high cart values who abandon frequently - prime targets',
            'size': 2847,
            'avg_cart_value': 187.50,
            'abandon_frequency': 4.2,
            'conversion_potential': 0.85,
            'profitability_score': 0.92,
            'lift_estimation': 0.78,
            'overall_score': 0.85,
            'priority': 1,
            'recommended_budget': '$125,000',
            'campaign_type': 'Premium Email + SMS',
            'expected_roi': '340%'
        },
        {
            'segment_id': 'price_sensitive_browsers',
            'name': 'Price-Sensitive Browsers',
            'description': 'Users who browse extensively but abandon due to price concerns',
            'size': 5293,
            'avg_cart_value': 78.20,
            'abandon_frequency': 2.8,
            'conversion_potential': 0.68,
            'profitability_score': 0.61,
            'lift_estimation': 0.52,
            'overall_score': 0.60,
            'priority': 2,
            'recommended_budget': '$85,000',
            'campaign_type': 'Discount Email',
            'expected_roi': '180%'
        },
        {
            'segment_id': 'mobile_quick_abandoners',
            'name': 'Mobile Quick Abandoners',
            'description': 'Mobile users who abandon quickly - UX improvement opportunity',
            'size': 3456,
            'avg_cart_value': 45.60,
            'abandon_frequency': 1.9,
            'conversion_potential': 0.45,
            'profitability_score': 0.38,
            'lift_estimation': 0.41,
            'overall_score': 0.41,
            'priority': 3,
            'recommended_budget': '$35,000',
            'campaign_type': 'Push Notifications',
            'expected_roi': '120%'
        },
        {
            'segment_id': 'one_time_explorers',
            'name': 'One-Time Explorers',
            'description': 'First-time visitors with single cart abandonment',
            'size': 8924,
            'avg_cart_value': 52.30,
            'abandon_frequency': 1.0,
            'conversion_potential': 0.32,
            'profitability_score': 0.28,
            'lift_estimation': 0.35,
            'overall_score': 0.32,
            'priority': 4,
            'recommended_budget': '$45,000',
            'campaign_type': 'Welcome Series',
            'expected_roi': '95%'
        }
    ]

    return segments

def create_strategy_csv(segments, output_path="demo_strategy_output.csv"):
    """Create marketing-ready strategy CSV."""

    # Convert to DataFrame
    df = pd.DataFrame(segments)

    # Reorder columns for marketing readability
    column_order = [
        'name', 'description', 'size', 'priority', 'overall_score',
        'conversion_potential', 'profitability_score', 'avg_cart_value',
        'campaign_type', 'recommended_budget', 'expected_roi'
    ]

    df = df[column_order]

    # Rename columns for marketing teams
    df.columns = [
        'Segment Name', 'Description', 'Audience Size', 'Priority',
        'Overall Score', 'Conv Potential', 'Profitability', 'Avg Cart Value',
        'Recommended Campaign', 'Budget Allocation', 'Expected ROI'
    ]

    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Strategy CSV created: {output_path}")

    return df

def create_executive_summary(segments, output_path="executive_summary.json"):
    """Create executive summary JSON."""

    total_audience = sum(s['size'] for s in segments)
    total_budget = sum(int(s['recommended_budget'].replace('$', '').replace(',', '')) for s in segments)
    weighted_roi = sum(s['size'] * float(s['expected_roi'].replace('%', '')) for s in segments) / total_audience

    summary = {
        'executive_summary': {
            'generation_date': datetime.now().isoformat(),
            'total_cart_abandoners': total_audience,
            'segments_identified': len(segments),
            'total_recommended_budget': f"${total_budget:,}",
            'expected_blended_roi': f"{weighted_roi:.0f}%",
            'top_opportunity': segments[0]['name'],
            'key_insights': [
                f"High-value segment ({segments[0]['name']}) represents {segments[0]['size']:,} users with 340% ROI potential",
                f"Price-sensitive segment shows strong volume ({segments[1]['size']:,} users) with moderate ROI",
                f"Mobile experience improvements could unlock {segments[2]['size']:,} additional conversions",
                f"Total addressable market: {total_audience:,} cart abandoners"
            ],
            'immediate_actions': [
                f"Launch premium campaign for {segments[0]['name']} (Priority 1)",
                f"Deploy discount strategy for {segments[1]['name']} (Priority 2)",
                f"Implement mobile UX improvements for {segments[2]['name']}",
                f"Set up welcome series for new visitor retention"
            ]
        },
        'segment_performance': segments
    }

    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Executive summary created: {output_path}")
    return summary

def show_demo_output():
    """Display comprehensive demo output."""

    print("=" * 80)
    print("MECE AUDIENCE SEGMENTATION - DEMO OUTPUT")
    print("=" * 80)

    # Generate segments
    segments = generate_demo_segments()

    # Create outputs
    strategy_df = create_strategy_csv(segments)
    exec_summary = create_executive_summary(segments)

    print("\nSTRATEGY OVERVIEW")
    print("-" * 50)
    print(strategy_df.to_string(index=False))

    print("\n\nEXECUTIVE INSIGHTS")
    print("-" * 50)
    for insight in exec_summary['executive_summary']['key_insights']:
        print(f"• {insight}")

    print("\n\nIMMEDIATE ACTIONS")
    print("-" * 50)
    for i, action in enumerate(exec_summary['executive_summary']['immediate_actions'], 1):
        print(f"{i}. {action}")

    print("\n\nEXPECTED RESULTS")
    print("-" * 50)
    print(f"Total Budget: {exec_summary['executive_summary']['total_recommended_budget']}")
    print(f"Expected ROI: {exec_summary['executive_summary']['expected_blended_roi']}")
    print(f"Total Audience: {exec_summary['executive_summary']['total_cart_abandoners']:,} users")

    print("\n" + "=" * 80)
    print("MARKETING PACKAGE READY FOR DEPLOYMENT!")
    print("Files generated:")
    print("  demo_strategy_output.csv")
    print("  executive_summary.json")
    print("=" * 80)

if __name__ == "__main__":
    show_demo_output()