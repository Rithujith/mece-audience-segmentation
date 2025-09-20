"""
MECE Validator Module
Validates that segments are Mutually Exclusive and Collectively Exhaustive.
"""

import pandas as pd
from typing import Dict, List, Any, Set, Tuple
import logging

from ..core.logging_config import get_logger


class MECEValidator:
    """Validates MECE properties of audience segments."""

    def __init__(self):
        """Initialize MECE validator."""
        self.logger = get_logger(__name__)

    def validate_segments(self, segments: List[Dict[str, Any]], universe: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate that segments satisfy MECE properties.

        Args:
            segments: List of segment dictionaries
            universe: DataFrame containing the complete universe

        Returns:
            Dictionary containing validation results
        """
        self.logger.logger.info("Starting MECE validation")

        validation_results = {
            'is_valid': True,
            'mutual_exclusivity': {'valid': True, 'errors': []},
            'collective_exhaustiveness': {'valid': True, 'errors': []},
            'segment_summary': [],
            'errors': [],
            'warnings': []
        }

        try:
            # Validate mutual exclusivity
            me_results = self._validate_mutual_exclusivity(segments)
            validation_results['mutual_exclusivity'] = me_results

            # Validate collective exhaustiveness
            ce_results = self._validate_collective_exhaustiveness(segments, universe)
            validation_results['collective_exhaustiveness'] = ce_results

            # Generate segment summary
            validation_results['segment_summary'] = self._generate_segment_summary(segments)

            # Determine overall validity
            validation_results['is_valid'] = me_results['valid'] and ce_results['valid']

            # Collect all errors
            all_errors = me_results['errors'] + ce_results['errors']
            validation_results['errors'] = all_errors

            if validation_results['is_valid']:
                self.logger.logger.info(" MECE validation passed")
            else:
                self.logger.logger.error(f"L MECE validation failed: {len(all_errors)} errors")
                for error in all_errors:
                    self.logger.logger.error(f"  - {error}")

        except Exception as e:
            self.logger.logger.error(f"MECE validation failed with exception: {str(e)}")
            validation_results['is_valid'] = False
            validation_results['errors'] = [f"Validation exception: {str(e)}"]

        return validation_results

    def _validate_mutual_exclusivity(self, segments: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validate that segments are mutually exclusive (no user appears in multiple segments).

        Args:
            segments: List of segment dictionaries

        Returns:
            Validation results for mutual exclusivity
        """
        self.logger.logger.debug("Validating mutual exclusivity")

        results = {
            'valid': True,
            'errors': [],
            'overlaps': []
        }

        # Collect all user IDs from all segments
        segment_users = {}
        all_users = set()

        for i, segment in enumerate(segments):
            segment_name = segment.get('name', f'Segment_{i+1}')
            user_ids = set(segment.get('user_ids', []))
            segment_users[segment_name] = user_ids

            # Check for overlap with previously processed segments
            overlap_with_previous = all_users.intersection(user_ids)
            if overlap_with_previous:
                overlap_count = len(overlap_with_previous)
                results['valid'] = False
                error_msg = f"Segment '{segment_name}' overlaps with previous segments: {overlap_count} users"
                results['errors'].append(error_msg)
                results['overlaps'].append({
                    'segment': segment_name,
                    'overlapping_users': overlap_count,
                    'sample_users': list(overlap_with_previous)[:5]  # Sample for debugging
                })

            all_users.update(user_ids)

        # Additional pairwise overlap check for thoroughness
        segment_names = list(segment_users.keys())
        for i in range(len(segment_names)):
            for j in range(i + 1, len(segment_names)):
                name1, name2 = segment_names[i], segment_names[j]
                overlap = segment_users[name1].intersection(segment_users[name2])
                if overlap:
                    overlap_count = len(overlap)
                    results['valid'] = False
                    error_msg = f"Segments '{name1}' and '{name2}' overlap: {overlap_count} users"
                    results['errors'].append(error_msg)

        if results['valid']:
            self.logger.logger.debug(" Mutual exclusivity validated")
        else:
            self.logger.logger.error(f"L Mutual exclusivity failed: {len(results['errors'])} overlaps")

        return results

    def _validate_collective_exhaustiveness(self, segments: List[Dict[str, Any]],
                                          universe: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate that segments are collectively exhaustive (all universe users are covered).

        Args:
            segments: List of segment dictionaries
            universe: Complete universe DataFrame

        Returns:
            Validation results for collective exhaustiveness
        """
        self.logger.logger.debug("Validating collective exhaustiveness")

        results = {
            'valid': True,
            'errors': [],
            'coverage_stats': {}
        }

        # Get universe user IDs
        universe_users = set(universe['user_id'].astype(str))
        universe_size = len(universe_users)

        # Collect all segmented users
        segmented_users = set()
        for segment in segments:
            segment_user_ids = set(str(uid) for uid in segment.get('user_ids', []))
            segmented_users.update(segment_user_ids)

        # Check coverage
        missing_users = universe_users - segmented_users
        extra_users = segmented_users - universe_users

        # Calculate coverage statistics
        coverage_rate = len(segmented_users.intersection(universe_users)) / universe_size if universe_size > 0 else 0
        results['coverage_stats'] = {
            'universe_size': universe_size,
            'segmented_users': len(segmented_users),
            'coverage_rate': coverage_rate,
            'missing_users': len(missing_users),
            'extra_users': len(extra_users)
        }

        # Validate coverage
        if missing_users:
            results['valid'] = False
            missing_count = len(missing_users)
            missing_pct = (missing_count / universe_size) * 100 if universe_size > 0 else 0
            error_msg = f"Incomplete coverage: {missing_count} users ({missing_pct:.1f}%) not assigned to any segment"
            results['errors'].append(error_msg)

        if extra_users:
            # Extra users are less critical but should be logged
            extra_count = len(extra_users)
            warning_msg = f"Extra users in segments: {extra_count} users not in universe"
            results['errors'].append(warning_msg)

        # Check coverage threshold (allow small gaps for practical reasons)
        coverage_threshold = 0.99  # 99% coverage required
        if coverage_rate < coverage_threshold:
            results['valid'] = False
            error_msg = f"Coverage rate {coverage_rate:.3f} below threshold {coverage_threshold}"
            results['errors'].append(error_msg)

        if results['valid']:
            self.logger.logger.debug(f" Collective exhaustiveness validated: {coverage_rate:.3f} coverage")
        else:
            self.logger.logger.error(f"L Collective exhaustiveness failed: {coverage_rate:.3f} coverage")

        return results

    def _generate_segment_summary(self, segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Generate summary statistics for each segment.

        Args:
            segments: List of segment dictionaries

        Returns:
            List of segment summaries
        """
        summaries = []

        for i, segment in enumerate(segments):
            segment_name = segment.get('name', f'Segment_{i+1}')
            user_ids = segment.get('user_ids', [])
            rules = segment.get('rules', [])

            summary = {
                'name': segment_name,
                'size': len(user_ids),
                'rules_count': len(rules) if isinstance(rules, list) else 1,
                'rules': rules,
                'valid': True  # Will be updated if issues found
            }

            # Add any segment-specific validation
            if len(user_ids) == 0:
                summary['valid'] = False
                summary['issues'] = ['Empty segment']

            summaries.append(summary)

        return summaries

    def validate_segment_rules(self, segment_rules: Dict[str, Any], universe: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate that segment rules can create valid MECE segments.

        Args:
            segment_rules: Dictionary of segment definitions
            universe: Universe DataFrame

        Returns:
            Rule validation results
        """
        self.logger.logger.info("Validating segment rules")

        results = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'rule_coverage': {}
        }

        # Simulate rule application to check coverage
        try:
            simulated_segments = self._simulate_rule_application(segment_rules, universe)
            mece_results = self.validate_segments(simulated_segments, universe)

            results['valid'] = mece_results['is_valid']
            results['errors'] = mece_results['errors']
            results['rule_coverage'] = mece_results['collective_exhaustiveness']['coverage_stats']

        except Exception as e:
            results['valid'] = False
            results['errors'].append(f"Rule simulation failed: {str(e)}")

        return results

    def _simulate_rule_application(self, segment_rules: Dict[str, Any],
                                 universe: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Simulate applying segment rules to universe data.

        Args:
            segment_rules: Segment rule definitions
            universe: Universe DataFrame

        Returns:
            Simulated segments
        """
        # This is a simplified simulation for validation purposes
        # In practice, this would use the actual segmentation engine

        simulated_segments = []
        remaining_users = set(universe['user_id'])

        for segment_name, segment_config in segment_rules.items():
            # Simple rule simulation based on AOV and engagement
            segment_users = set()

            if 'high_value' in segment_name.lower():
                # Simulate high-value segment
                high_aov_users = universe[universe['avg_order_value'] >= 3000]['user_id']
                segment_users = set(high_aov_users).intersection(remaining_users)
            elif 'mid_value' in segment_name.lower():
                # Simulate mid-value segment
                mid_aov_users = universe[
                    (universe['avg_order_value'] >= 1000) &
                    (universe['avg_order_value'] < 3000)
                ]['user_id']
                segment_users = set(mid_aov_users).intersection(remaining_users)
            elif 'budget' in segment_name.lower():
                # Simulate budget segment
                low_aov_users = universe[universe['avg_order_value'] < 1000]['user_id']
                segment_users = set(low_aov_users).intersection(remaining_users)

            remaining_users -= segment_users

            simulated_segments.append({
                'name': segment_name,
                'user_ids': list(segment_users),
                'rules': segment_config.get('rules', []),
                'simulated': True
            })

        # Add remaining users to "Other" segment if any
        if remaining_users:
            simulated_segments.append({
                'name': 'Other',
                'user_ids': list(remaining_users),
                'rules': ['ELSE'],
                'simulated': True
            })

        return simulated_segments

    def check_segment_balance(self, segments: List[Dict[str, Any]],
                            min_size: int = 500, max_size: int = 20000) -> Dict[str, Any]:
        """
        Check if segments are balanced in terms of size.

        Args:
            segments: List of segments
            min_size: Minimum acceptable segment size
            max_size: Maximum acceptable segment size

        Returns:
            Balance validation results
        """
        results = {
            'balanced': True,
            'undersized_segments': [],
            'oversized_segments': [],
            'size_distribution': {}
        }

        for segment in segments:
            name = segment.get('name', 'Unknown')
            size = len(segment.get('user_ids', []))

            if size < min_size:
                results['balanced'] = False
                results['undersized_segments'].append({
                    'name': name,
                    'size': size,
                    'deficit': min_size - size
                })

            if size > max_size:
                results['balanced'] = False
                results['oversized_segments'].append({
                    'name': name,
                    'size': size,
                    'excess': size - max_size
                })

            results['size_distribution'][name] = size

        return results