#!/usr/bin/env python3
"""
MECE Segmentation System - Real CSV Data Processing
Processes actual cart abandoner CSV data through complete MECE segmentation pipeline.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import json
import os
from pathlib import Path

def load_and_process_csv_data():
    """Load and process the actual cart abandoner CSV data."""

    print("=" * 70)
    print("MECE SEGMENTATION - PROCESSING REAL CSV DATA")
    print("=" * 70)

    # Load the CSV data
    print("\n1. LOADING CART ABANDONER DATA...")
    csv_path = "data/raw/cart_abandoners_sample.csv"

    try:
        df = pd.read_csv(csv_path)
        print(f"   + Loaded {len(df):,} records from {csv_path}")
        print(f"   + Columns: {list(df.columns)}")
        print(f"   + Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    except Exception as e:
        print(f"   - Error loading CSV: {e}")
        return None

    # Data quality check
    print("\n2. DATA QUALITY ANALYSIS...")
    print(f"   • Total records: {len(df):,}")
    print(f"   • Unique users: {df['user_id'].nunique():,}")
    print(f"   • Date range: {df['cart_abandoned_date'].min()} to {df['cart_abandoned_date'].max()}")
    print(f"   • Average cart value: ${df['cart_value'].mean():.2f}")
    print(f"   • Average order value: ${df['avg_order_value'].mean():.2f}")
    print(f"   • Missing values: {df.isnull().sum().sum()}")

    # Create MECE segments using business logic
    print("\n3. CREATING MECE SEGMENTS...")
    segments = create_mece_segments_from_csv(df)

    # Validate MECE properties
    print("\n4. VALIDATING MECE PROPERTIES...")
    validation_results = validate_mece_segments(segments, df)

    # Generate outputs
    print("\n5. GENERATING MARKETING OUTPUTS...")
    generate_marketing_outputs(segments, validation_results)

    print("\n" + "=" * 70)
    print("CSV DATA PROCESSING COMPLETE!")
    print("=" * 70)

    return segments, validation_results

def create_mece_segments_from_csv(df):
    """Create MECE segments from actual CSV data using business rules."""

    segments = []

    # Segment 1: High-Value Frequent Users (AOV > $3000, engagement > 0.8)
    high_value_mask = (df['avg_order_value'] > 3000) & (df['engagement_score'] > 0.8)
    high_value_users = df[high_value_mask]

    if len(high_value_users) > 0:
        segments.append({
            'segment_id': 'high_value_engaged',
            'segment_name': 'Premium Frequent Abandoners',
            'description': 'High-value customers with strong engagement who abandon frequently',
            'users': high_value_users['user_id'].tolist(),
            'size': len(high_value_users),
            'avg_cart_value': high_value_users['cart_value'].mean(),
            'avg_order_value': high_value_users['avg_order_value'].mean(),
            'avg_engagement': high_value_users['engagement_score'].mean(),
            'conversion_potential_score': min(0.95, high_value_users['engagement_score'].mean() * 1.1),
            'profitability_score': min(0.95, high_value_users['profitability_score'].mean()),
            'overall_score': min(0.95, (high_value_users['engagement_score'].mean() +
                                      high_value_users['profitability_score'].mean()) / 2),
            'priority': 1,
            'campaign_type': 'Premium Email + SMS',
            'mobile_ratio': (high_value_users['primary_device'] == 'Mobile').mean()
        })

    # Segment 2: Mid-Value Engaged Users (AOV $1000-$3000, engagement > 0.6)
    mid_value_mask = ((df['avg_order_value'] >= 1000) & (df['avg_order_value'] <= 3000) &
                      (df['engagement_score'] > 0.6) & ~high_value_mask)
    mid_value_users = df[mid_value_mask]

    if len(mid_value_users) > 0:
        segments.append({
            'segment_id': 'mid_value_engaged',
            'segment_name': 'Engaged Mid-Value Browsers',
            'description': 'Mid-value customers with good engagement patterns',
            'users': mid_value_users['user_id'].tolist(),
            'size': len(mid_value_users),
            'avg_cart_value': mid_value_users['cart_value'].mean(),
            'avg_order_value': mid_value_users['avg_order_value'].mean(),
            'avg_engagement': mid_value_users['engagement_score'].mean(),
            'conversion_potential_score': mid_value_users['engagement_score'].mean() * 0.9,
            'profitability_score': mid_value_users['profitability_score'].mean(),
            'overall_score': (mid_value_users['engagement_score'].mean() +
                            mid_value_users['profitability_score'].mean()) / 2,
            'priority': 2,
            'campaign_type': 'Targeted Email Campaigns',
            'mobile_ratio': (mid_value_users['primary_device'] == 'Mobile').mean()
        })

    # Segment 3: Mobile-Heavy Users (Mobile device, any AOV)
    mobile_mask = (df['primary_device'] == 'Mobile') & ~high_value_mask & ~mid_value_mask
    mobile_users = df[mobile_mask]

    if len(mobile_users) > 0:
        segments.append({
            'segment_id': 'mobile_focused',
            'segment_name': 'Mobile Quick Abandoners',
            'description': 'Mobile-first users with quick abandonment patterns',
            'users': mobile_users['user_id'].tolist(),
            'size': len(mobile_users),
            'avg_cart_value': mobile_users['cart_value'].mean(),
            'avg_order_value': mobile_users['avg_order_value'].mean(),
            'avg_engagement': mobile_users['engagement_score'].mean(),
            'conversion_potential_score': mobile_users['engagement_score'].mean() * 0.7,
            'profitability_score': mobile_users['profitability_score'].mean(),
            'overall_score': (mobile_users['engagement_score'].mean() +
                            mobile_users['profitability_score'].mean()) / 2 * 0.8,
            'priority': 3,
            'campaign_type': 'Mobile Push + UX Optimization',
            'mobile_ratio': 1.0
        })

    # Segment 4: Everyone Else (Desktop users, lower engagement)
    other_mask = ~high_value_mask & ~mid_value_mask & ~mobile_mask
    other_users = df[other_mask]

    if len(other_users) > 0:
        segments.append({
            'segment_id': 'general_opportunity',
            'segment_name': 'General Opportunity Segment',
            'description': 'Desktop users and lower engagement opportunities',
            'users': other_users['user_id'].tolist(),
            'size': len(other_users),
            'avg_cart_value': other_users['cart_value'].mean(),
            'avg_order_value': other_users['avg_order_value'].mean(),
            'avg_engagement': other_users['engagement_score'].mean(),
            'conversion_potential_score': other_users['engagement_score'].mean() * 0.6,
            'profitability_score': other_users['profitability_score'].mean(),
            'overall_score': (other_users['engagement_score'].mean() +
                            other_users['profitability_score'].mean()) / 2 * 0.7,
            'priority': 4,
            'campaign_type': 'General Email + Retargeting',
            'mobile_ratio': (other_users['primary_device'] == 'Mobile').mean()
        })

    # Calculate budget allocation
    total_score = sum(s['overall_score'] * s['size'] for s in segments)
    total_budget = 500000  # $500K total budget

    for segment in segments:
        weight = (segment['overall_score'] * segment['size']) / total_score
        segment['budget_allocation'] = int(total_budget * weight)

        # Calculate expected ROI based on segment characteristics
        base_roi = segment['overall_score'] * 200  # Base ROI percentage
        segment['expected_roi'] = f"{base_roi:.0f}%"

    print(f"   + Created {len(segments)} MECE segments")
    for i, segment in enumerate(segments, 1):
        print(f"     {i}. {segment['segment_name']}: {segment['size']:,} users")

    return segments

def validate_mece_segments(segments, df):
    """Validate MECE properties of the segments."""

    # Check mutual exclusivity
    all_user_ids = []
    for segment in segments:
        all_user_ids.extend(segment['users'])

    unique_users = len(set(all_user_ids))
    total_assigned = len(all_user_ids)

    mutual_exclusive = (unique_users == total_assigned)

    # Check collective exhaustiveness
    total_users_in_segments = len(set(all_user_ids))
    total_users_in_data = len(df)
    coverage_percentage = (total_users_in_segments / total_users_in_data) * 100

    collectively_exhaustive = coverage_percentage > 95.0

    validation = {
        'mece_validation': {
            'mutually_exclusive': mutual_exclusive,
            'collectively_exhaustive': collectively_exhaustive,
            'coverage_percentage': coverage_percentage,
            'overlap_detected': not mutual_exclusive
        },
        'data_quality': {
            'total_users_processed': total_users_in_data,
            'users_in_segments': total_users_in_segments,
            'unassigned_users': total_users_in_data - total_users_in_segments
        }
    }

    print(f"   + Mutual Exclusivity: {'PASSED' if mutual_exclusive else 'FAILED'}")
    print(f"   + Collective Exhaustiveness: {'PASSED' if collectively_exhaustive else 'FAILED'}")
    print(f"   + Coverage: {coverage_percentage:.1f}%")
    print(f"   + Users processed: {total_users_in_data:,}")
    print(f"   + Users in segments: {total_users_in_segments:,}")

    return validation

def generate_marketing_outputs(segments, validation_results):
    """Generate marketing-ready output files."""

    # Create output directory
    os.makedirs('data/output', exist_ok=True)

    # Generate strategy CSV
    strategy_data = []
    for segment in segments:
        strategy_data.append({
            'Segment Name': segment['segment_name'],
            'Description': segment['description'],
            'Audience Size': segment['size'],
            'Priority': segment['priority'],
            'Overall Score': f"{segment['overall_score']:.2f}",
            'Conv Potential': f"{segment['conversion_potential_score']:.2f}",
            'Profitability': f"{segment['profitability_score']:.2f}",
            'Avg Cart Value': f"${segment['avg_cart_value']:.2f}",
            'Campaign Type': segment['campaign_type'],
            'Budget': f"${segment['budget_allocation']:,}",
            'Expected ROI': segment['expected_roi']
        })

    strategy_df = pd.DataFrame(strategy_data)
    csv_path = 'data/output/csv_strategy_output.csv'
    strategy_df.to_csv(csv_path, index=False)
    print(f"   + Strategy CSV: {csv_path}")

    # Generate executive summary
    total_users = sum(s['size'] for s in segments)
    total_budget = sum(s['budget_allocation'] for s in segments)
    weighted_roi = sum(s['size'] * float(s['expected_roi'].replace('%', '')) for s in segments) / total_users

    executive_summary = {
        'generation_timestamp': datetime.now().isoformat(),
        'data_source': 'cart_abandoners_sample.csv',
        'executive_summary': {
            'total_cart_abandoners': total_users,
            'segments_identified': len(segments),
            'total_campaign_budget': f"${total_budget:,}",
            'weighted_average_roi': f"{weighted_roi:.0f}%",
            'highest_roi_segment': max(segments, key=lambda x: float(x['expected_roi'].replace('%', '')))['segment_name'],
            'data_coverage': f"{validation_results['mece_validation']['coverage_percentage']:.1f}%",
            'key_insights': [
                f"Processed {total_users:,} real cart abandoners from CSV data",
                f"Premium segment identified with {max(segments, key=lambda x: float(x['expected_roi'].replace('%', '')))['expected_roi']} ROI potential",
                f"Mobile users represent {sum(s['size'] * s['mobile_ratio'] for s in segments) / total_users:.1%} of abandoners",
                f"Budget optimization allocates ${total_budget:,} across {len(segments)} segments",
                f"MECE validation: {validation_results['mece_validation']['coverage_percentage']:.1f}% coverage achieved"
            ]
        },
        'segment_details': segments,
        'validation_results': validation_results
    }

    json_path = 'data/output/csv_executive_summary.json'
    with open(json_path, 'w') as f:
        json.dump(executive_summary, f, indent=2)
    print(f"   + Executive Summary: {json_path}")

    return csv_path, json_path

def show_results_summary():
    """Display final results summary."""

    print("\nRESULTS SUMMARY:")
    print("-" * 50)

    # Load and display CSV results
    try:
        df = pd.read_csv('data/output/csv_strategy_output.csv')
        print(df.to_string(index=False, max_colwidth=25))

        # Show executive insights
        with open('data/output/csv_executive_summary.json') as f:
            data = json.load(f)
            summary = data['executive_summary']

        print(f"\nKEY METRICS:")
        print(f"• Total Users: {summary['total_cart_abandoners']:,}")
        print(f"• Total Budget: {summary['total_campaign_budget']}")
        print(f"• Expected ROI: {summary['weighted_average_roi']}")
        print(f"• Data Coverage: {summary['data_coverage']}")
        print(f"• Top Segment: {summary['highest_roi_segment']}")

    except Exception as e:
        print(f"Error displaying results: {e}")

if __name__ == "__main__":
    try:
        segments, validation = load_and_process_csv_data()
        if segments:
            show_results_summary()

        print(f"\nREAL CSV DATA PROCESSING COMPLETE!")
        print(f"+ Files generated in data/output/")
        print(f"+ Ready for marketing deployment!")

    except Exception as e:
        print(f"- Error processing CSV data: {e}")
        import traceback
        traceback.print_exc()