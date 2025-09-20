#!/usr/bin/env python3
"""
Test script for MECE validation edge cases
"""

import pandas as pd
import numpy as np
from src.core.config import Config
from src.segmentation.mece_engine import MECESegmentationEngine
from src.utils.mece_validator import MECEValidator

def create_edge_case_datasets():
    """Create test datasets for edge cases"""

    # Edge Case 1: Very small dataset (< 100 users)
    small_df = pd.DataFrame({
        'user_id': [f'user_{i}' for i in range(50)],
        'avg_order_value': np.random.uniform(100, 5000, 50),
        'engagement_score': np.random.uniform(0.1, 0.9, 50),
        'total_orders': np.random.randint(1, 20, 50),
        'profitability_score': np.random.uniform(0.1, 0.9, 50),
        'cart_value': np.random.uniform(50, 2000, 50)
    })

    # Edge Case 2: Extreme value distribution (all high-value customers)
    extreme_high_df = pd.DataFrame({
        'user_id': [f'user_{i}' for i in range(1000)],
        'avg_order_value': np.random.uniform(4000, 10000, 1000),  # All high AOV
        'engagement_score': np.random.uniform(0.8, 1.0, 1000),   # All high engagement
        'total_orders': np.random.randint(15, 50, 1000),
        'profitability_score': np.random.uniform(0.8, 1.0, 1000),
        'cart_value': np.random.uniform(3000, 8000, 1000)
    })

    # Edge Case 3: Uniform distribution (no clear segments)
    uniform_df = pd.DataFrame({
        'user_id': [f'user_{i}' for i in range(2000)],
        'avg_order_value': np.random.uniform(100, 5000, 2000),
        'engagement_score': np.random.uniform(0.1, 0.9, 2000),
        'total_orders': np.random.randint(1, 30, 2000),
        'profitability_score': np.random.uniform(0.1, 0.9, 2000),
        'cart_value': np.random.uniform(50, 3000, 2000)
    })

    # Edge Case 4: Missing values
    missing_df = pd.DataFrame({
        'user_id': [f'user_{i}' for i in range(500)],
        'avg_order_value': [np.nan if i % 10 == 0 else np.random.uniform(100, 5000) for i in range(500)],
        'engagement_score': [np.nan if i % 15 == 0 else np.random.uniform(0.1, 0.9) for i in range(500)],
        'total_orders': np.random.randint(1, 20, 500),
        'profitability_score': np.random.uniform(0.1, 0.9, 500),
        'cart_value': np.random.uniform(50, 2000, 500)
    })

    return {
        'small_dataset': small_df,
        'extreme_high_values': extreme_high_df,
        'uniform_distribution': uniform_df,
        'missing_values': missing_df
    }

def test_mece_properties(segments, universe_df, test_name):
    """Test MECE properties for a set of segments"""

    print(f"\n=== Testing {test_name} ===")

    validator = MECEValidator()

    # Test 1 & 2: MECE Validation using the existing validate_segments method
    validation_results = validator.validate_segments(segments, universe_df)

    mutual_exclusive = validation_results['mutual_exclusivity']['valid']
    collective_exhaustive = validation_results['collective_exhaustiveness']['valid']

    print(f"Mutual Exclusivity: {'PASS' if mutual_exclusive else 'FAIL'}")
    if not mutual_exclusive:
        print(f"  Errors: {len(validation_results['mutual_exclusivity']['errors'])}")
        for error in validation_results['mutual_exclusivity']['errors'][:3]:
            print(f"    {error}")

    print(f"Collective Exhaustiveness: {'PASS' if collective_exhaustive else 'FAIL'}")
    if not collective_exhaustive:
        print(f"  Errors: {len(validation_results['collective_exhaustiveness']['errors'])}")
        for error in validation_results['collective_exhaustiveness']['errors'][:3]:
            print(f"    {error}")

    # Test 3: Segment sizes
    total_users_in_segments = sum(len(s.get('user_ids', [])) for s in segments)
    print(f"Total users in segments: {total_users_in_segments}")
    print(f"Universe size: {len(universe_df)}")

    # Test 4: Segment distribution
    segment_sizes = [len(s.get('user_ids', [])) for s in segments]
    print(f"Segment count: {len(segments)}")
    print(f"Segment sizes: {segment_sizes}")
    if segment_sizes:
        print(f"  Min: {min(segment_sizes)}, Max: {max(segment_sizes)}, Avg: {np.mean(segment_sizes):.0f}")

    return mutual_exclusive and collective_exhaustive

def main():
    """Run comprehensive MECE validation tests"""

    print("Starting MECE Validation Edge Case Testing")
    print("=" * 60)

    # Initialize components
    config = Config()
    segmentation_engine = MECESegmentationEngine(config)

    # Create edge case datasets
    test_datasets = create_edge_case_datasets()

    test_results = {}

    for test_name, universe_df in test_datasets.items():
        try:
            print(f"\nProcessing {test_name}...")
            print(f"Universe size: {len(universe_df)} users")

            # Run segmentation
            segments = segmentation_engine.create_mece_segments(universe_df)

            # Test MECE properties
            is_mece = test_mece_properties(segments, universe_df, test_name)
            test_results[test_name] = {
                'success': True,
                'is_mece': is_mece,
                'segment_count': len(segments),
                'universe_size': len(universe_df)
            }

        except Exception as e:
            print(f"Error in {test_name}: {str(e)}")
            test_results[test_name] = {
                'success': False,
                'error': str(e),
                'universe_size': len(universe_df)
            }

    # Summary report
    print("\n" + "=" * 60)
    print("EDGE CASE TEST SUMMARY")
    print("=" * 60)

    for test_name, result in test_results.items():
        status = "PASS" if result.get('success') and result.get('is_mece') else "FAIL"
        print(f"{test_name:20} | {status:8} | {result.get('segment_count', 'N/A'):3} segments | {result['universe_size']:5} users")

        if not result.get('success'):
            print(f"                     | Error: {result.get('error', 'Unknown')}")

    # Overall assessment
    passed_tests = sum(1 for r in test_results.values() if r.get('success') and r.get('is_mece'))
    total_tests = len(test_results)

    print(f"\nOverall Results: {passed_tests}/{total_tests} edge cases passed")

    if passed_tests == total_tests:
        print("All edge cases handled successfully! MECE engine is robust.")
    else:
        print("Some edge cases need attention.")

    print("\nMECE validation testing completed!")

if __name__ == "__main__":
    main()