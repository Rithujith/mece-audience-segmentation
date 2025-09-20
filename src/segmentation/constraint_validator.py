"""
Constraint Validator Module
Validates business constraints for audience segments.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime, timedelta

from ..core.config import Config
from ..core.logging_config import get_logger


class ConstraintValidator:
    """Validates business constraints and rules for audience segments."""

    def __init__(self, config: Config):
        """
        Initialize constraint validator.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

        # Load constraint configurations
        self.constraints_config = config.constraints_config
        self.segment_constraints = config.constraints_config.get('segment_size', {})
        self.business_constraints = config.constraints_config.get('business_logic', {})
        self.performance_constraints = config.constraints_config.get('performance', {})

    def validate_segment_constraints(self, segments: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validate all segment constraints.

        Args:
            segments: List of segments to validate

        Returns:
            Comprehensive constraint validation results
        """
        self.logger.logger.info("Validating segment constraints")

        validation_results = {
            'all_constraints_satisfied': True,
            'size_constraints': {},
            'business_constraints': {},
            'performance_constraints': {},
            'undersized_segments': [],
            'oversized_segments': [],
            'violations': [],
            'warnings': []
        }

        # Validate size constraints
        size_results = self._validate_size_constraints(segments)
        validation_results.update(size_results)

        # Validate business logic constraints
        business_results = self._validate_business_constraints(segments)
        validation_results['business_constraints'] = business_results

        # Validate performance constraints
        performance_results = self._validate_performance_constraints(segments)
        validation_results['performance_constraints'] = performance_results

        # Determine overall compliance
        validation_results['all_constraints_satisfied'] = (
            size_results['size_constraints_satisfied'] and
            business_results['business_constraints_satisfied'] and
            performance_results['performance_constraints_satisfied']
        )

        # Collect all violations
        all_violations = []
        all_violations.extend(size_results.get('violations', []))
        all_violations.extend(business_results.get('violations', []))
        all_violations.extend(performance_results.get('violations', []))
        validation_results['violations'] = all_violations

        if validation_results['all_constraints_satisfied']:
            self.logger.logger.info("All segment constraints satisfied")
        else:
            self.logger.logger.warning(f"{len(all_violations)} constraint violations found")

        return validation_results

    def _validate_size_constraints(self, segments: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validate segment size constraints.

        Args:
            segments: List of segments

        Returns:
            Size constraint validation results
        """
        min_size = self.segment_constraints.get('min_size', 500)
        max_size = self.segment_constraints.get('max_size', 20000)
        optimal_min = self.segment_constraints.get('optimal_range', {}).get('min', 2000)
        optimal_max = self.segment_constraints.get('optimal_range', {}).get('max', 15000)

        results = {
            'size_constraints_satisfied': True,
            'undersized_segments': [],
            'oversized_segments': [],
            'optimal_size_segments': [],
            'size_distribution': {},
            'violations': []
        }

        segment_sizes = []
        for segment in segments:
            segment_name = segment.get('name', 'Unknown')
            segment_size = len(segment.get('user_ids', []))
            segment_sizes.append(segment_size)

            results['size_distribution'][segment_name] = segment_size

            # Check minimum size constraint
            if segment_size < min_size:
                results['size_constraints_satisfied'] = False
                results['undersized_segments'].append({
                    'name': segment_name,
                    'size': segment_size,
                    'deficit': min_size - segment_size,
                    'severity': 'critical' if segment_size < min_size * 0.5 else 'warning'
                })
                results['violations'].append(f"Segment '{segment_name}' is undersized: {segment_size} < {min_size}")

            # Check maximum size constraint
            elif segment_size > max_size:
                results['size_constraints_satisfied'] = False
                results['oversized_segments'].append({
                    'name': segment_name,
                    'size': segment_size,
                    'excess': segment_size - max_size,
                    'severity': 'critical' if segment_size > max_size * 1.5 else 'warning'
                })
                results['violations'].append(f"Segment '{segment_name}' is oversized: {segment_size} > {max_size}")

            # Check optimal size range
            elif optimal_min <= segment_size <= optimal_max:
                results['optimal_size_segments'].append({
                    'name': segment_name,
                    'size': segment_size
                })

        # Calculate size distribution statistics
        if segment_sizes:
            results['size_statistics'] = {
                'total_segments': len(segments),
                'total_users': sum(segment_sizes),
                'average_size': np.mean(segment_sizes),
                'median_size': np.median(segment_sizes),
                'std_size': np.std(segment_sizes),
                'min_size': min(segment_sizes),
                'max_size': max(segment_sizes),
                'optimal_segments_count': len(results['optimal_size_segments']),
                'optimal_segments_percentage': len(results['optimal_size_segments']) / len(segments) * 100
            }

        return results

    def _validate_business_constraints(self, segments: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validate business logic constraints.

        Args:
            segments: List of segments

        Returns:
            Business constraint validation results
        """
        results = {
            'business_constraints_satisfied': True,
            'violations': [],
            'warnings': [],
            'checks_performed': []
        }

        # Check minimum number of actionable segments
        min_actionable_segments = self.business_constraints.get('min_actionable_segments', 3)
        actionable_segments = [s for s in segments if len(s.get('user_ids', [])) >= 500]

        if len(actionable_segments) < min_actionable_segments:
            results['business_constraints_satisfied'] = False
            results['violations'].append(
                f"Insufficient actionable segments: {len(actionable_segments)} < {min_actionable_segments}"
            )

        results['checks_performed'].append('minimum_actionable_segments')

        # Check for balanced representation across value tiers
        if self._has_required_fields_for_balance_check(segments):
            balance_results = self._check_value_tier_balance(segments)
            if not balance_results['balanced']:
                results['warnings'].extend(balance_results['warnings'])

        results['checks_performed'].append('value_tier_balance')

        # Check segment interpretability (rules complexity)
        interpretability_results = self._check_segment_interpretability(segments)
        if interpretability_results['complex_segments']:
            results['warnings'].extend(interpretability_results['warnings'])

        results['checks_performed'].append('segment_interpretability')

        # Check for potential overlap in rules (logical consistency)
        overlap_results = self._check_rule_logical_consistency(segments)
        if overlap_results['potential_overlaps']:
            results['warnings'].extend(overlap_results['warnings'])

        results['checks_performed'].append('rule_logical_consistency')

        return results

    def _validate_performance_constraints(self, segments: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validate performance-related constraints.

        Args:
            segments: List of segments

        Returns:
            Performance constraint validation results
        """
        results = {
            'performance_constraints_satisfied': True,
            'violations': [],
            'warnings': [],
            'performance_metrics': {}
        }

        max_segments = self.performance_constraints.get('scalability', {}).get('max_segments', 50)
        max_users = self.performance_constraints.get('scalability', {}).get('max_users', 1000000)

        # Check maximum number of segments
        if len(segments) > max_segments:
            results['performance_constraints_satisfied'] = False
            results['violations'].append(f"Too many segments: {len(segments)} > {max_segments}")

        # Check total users across all segments
        total_users = sum(len(s.get('user_ids', [])) for s in segments)
        if total_users > max_users:
            results['performance_constraints_satisfied'] = False
            results['violations'].append(f"Too many total users: {total_users} > {max_users}")

        # Calculate memory estimation
        estimated_memory_mb = self._estimate_memory_usage(segments)
        max_memory_mb = self.performance_constraints.get('memory_limits', {}).get('max_dataset_size_mb', 2048)

        if estimated_memory_mb > max_memory_mb:
            results['warnings'].append(f"High memory usage estimated: {estimated_memory_mb}MB > {max_memory_mb}MB")

        results['performance_metrics'] = {
            'total_segments': len(segments),
            'total_users': total_users,
            'estimated_memory_mb': estimated_memory_mb,
            'avg_segment_size': total_users / len(segments) if segments else 0
        }

        return results

    def _has_required_fields_for_balance_check(self, segments: List[Dict[str, Any]]) -> bool:
        """Check if segments have required fields for balance checking."""
        if not segments:
            return False

        # Check if segments have parent_segment information
        return any(segment.get('parent_segment') for segment in segments)

    def _check_value_tier_balance(self, segments: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Check if segments are balanced across value tiers.

        Args:
            segments: List of segments

        Returns:
            Balance check results
        """
        results = {
            'balanced': True,
            'warnings': [],
            'tier_distribution': {}
        }

        # Group segments by parent tier
        tier_groups = {}
        for segment in segments:
            parent = segment.get('parent_segment', 'Unknown')
            if parent not in tier_groups:
                tier_groups[parent] = []
            tier_groups[parent].append(segment)

        # Calculate distribution
        total_users = sum(len(s.get('user_ids', [])) for s in segments)
        for tier, tier_segments in tier_groups.items():
            tier_users = sum(len(s.get('user_ids', [])) for s in tier_segments)
            tier_percentage = (tier_users / total_users) * 100 if total_users > 0 else 0
            results['tier_distribution'][tier] = {
                'segments': len(tier_segments),
                'users': tier_users,
                'percentage': tier_percentage
            }

        # Check for extreme imbalances
        percentages = [dist['percentage'] for dist in results['tier_distribution'].values()]
        if percentages:
            max_percentage = max(percentages)
            min_percentage = min(percentages)

            # Flag if one tier dominates (>70%) or is too small (<5%)
            if max_percentage > 70:
                results['balanced'] = False
                results['warnings'].append(f"Value tier imbalance: one tier has {max_percentage:.1f}% of users")

            if min_percentage < 5 and len(percentages) > 1:
                results['balanced'] = False
                results['warnings'].append(f"Value tier underrepresented: {min_percentage:.1f}% of users")

        return results

    def _check_segment_interpretability(self, segments: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Check if segment rules are interpretable.

        Args:
            segments: List of segments

        Returns:
            Interpretability check results
        """
        results = {
            'complex_segments': [],
            'warnings': []
        }

        max_rules_per_segment = 5  # Reasonable limit for marketing interpretability

        for segment in segments:
            segment_name = segment.get('name', 'Unknown')
            rules = segment.get('rules', [])

            if len(rules) > max_rules_per_segment:
                results['complex_segments'].append({
                    'name': segment_name,
                    'rule_count': len(rules),
                    'rules': rules
                })
                results['warnings'].append(
                    f"Segment '{segment_name}' has {len(rules)} rules (>{max_rules_per_segment}), "
                    "may be too complex for marketing interpretation"
                )

        return results

    def _check_rule_logical_consistency(self, segments: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Check for logical consistency in segment rules.

        Args:
            segments: List of segments

        Returns:
            Logical consistency check results
        """
        results = {
            'potential_overlaps': [],
            'warnings': []
        }

        # Simple heuristic: check for segments with very similar rules
        for i, segment1 in enumerate(segments):
            rules1 = set(segment1.get('rules', []))
            name1 = segment1.get('name', f'Segment_{i+1}')

            for j, segment2 in enumerate(segments[i+1:], i+1):
                rules2 = set(segment2.get('rules', []))
                name2 = segment2.get('name', f'Segment_{j+1}')

                # Check for rule similarity (potential logical overlap)
                common_rules = rules1.intersection(rules2)
                if len(common_rules) > 0 and len(common_rules) >= min(len(rules1), len(rules2)) * 0.7:
                    results['potential_overlaps'].append({
                        'segment1': name1,
                        'segment2': name2,
                        'common_rules': list(common_rules),
                        'similarity_ratio': len(common_rules) / max(len(rules1), len(rules2))
                    })
                    results['warnings'].append(
                        f"Potential rule overlap between '{name1}' and '{name2}': "
                        f"{len(common_rules)} common rules"
                    )

        return results

    def _estimate_memory_usage(self, segments: List[Dict[str, Any]]) -> float:
        """
        Estimate memory usage for segments.

        Args:
            segments: List of segments

        Returns:
            Estimated memory usage in MB
        """
        # Rough estimation based on segment data structure
        total_users = sum(len(s.get('user_ids', [])) for s in segments)

        # Estimate bytes per user (user_id + metadata)
        bytes_per_user = 100  # Conservative estimate

        # Estimate bytes per segment (rules, metadata, statistics)
        bytes_per_segment = 5000  # Conservative estimate

        total_bytes = (total_users * bytes_per_user) + (len(segments) * bytes_per_segment)
        memory_mb = total_bytes / (1024 * 1024)

        return memory_mb

    def enforce_constraints(self, segments: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Enforce constraints by automatically fixing violations where possible.

        Args:
            segments: List of segments

        Returns:
            Tuple of (adjusted_segments, enforcement_report)
        """
        self.logger.logger.info("Enforcing segment constraints")

        enforcement_report = {
            'actions_taken': [],
            'segments_modified': [],
            'violations_fixed': [],
            'violations_remaining': []
        }

        adjusted_segments = segments.copy()

        # Get current violations
        validation_results = self.validate_segment_constraints(adjusted_segments)

        # Fix undersized segments by marking for merger
        if validation_results['undersized_segments']:
            for undersized in validation_results['undersized_segments']:
                segment_name = undersized['name']
                # Mark for merger (actual merging handled by optimization engine)
                enforcement_report['actions_taken'].append(f"Marked '{segment_name}' for merger")

        # Fix oversized segments by marking for splitting
        if validation_results['oversized_segments']:
            for oversized in validation_results['oversized_segments']:
                segment_name = oversized['name']
                # Mark for splitting (actual splitting handled by optimization engine)
                enforcement_report['actions_taken'].append(f"Marked '{segment_name}' for splitting")

        # Re-validate after marking
        final_validation = self.validate_segment_constraints(adjusted_segments)
        enforcement_report['violations_remaining'] = final_validation['violations']

        return adjusted_segments, enforcement_report

    def suggest_constraint_adjustments(self, segments: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Suggest constraint adjustments based on actual segment distribution.

        Args:
            segments: List of segments

        Returns:
            Suggested constraint adjustments
        """
        suggestions = {
            'current_constraints': {
                'min_size': self.segment_constraints.get('min_size', 500),
                'max_size': self.segment_constraints.get('max_size', 20000)
            },
            'suggested_constraints': {},
            'rationale': []
        }

        if not segments:
            return suggestions

        segment_sizes = [len(s.get('user_ids', [])) for s in segments]

        # Analyze current distribution
        percentile_10 = np.percentile(segment_sizes, 10)
        percentile_90 = np.percentile(segment_sizes, 90)
        median_size = np.median(segment_sizes)

        # Suggest adjustments based on actual distribution
        suggested_min = max(100, int(percentile_10 * 0.8))  # 80% of 10th percentile, minimum 100
        suggested_max = int(percentile_90 * 1.2)  # 120% of 90th percentile

        suggestions['suggested_constraints'] = {
            'min_size': suggested_min,
            'max_size': suggested_max,
            'optimal_range': {
                'min': int(median_size * 0.7),
                'max': int(median_size * 1.5)
            }
        }

        # Provide rationale
        if suggested_min != suggestions['current_constraints']['min_size']:
            suggestions['rationale'].append(
                f"Suggested min_size adjustment from {suggestions['current_constraints']['min_size']} "
                f"to {suggested_min} based on actual segment distribution"
            )

        if suggested_max != suggestions['current_constraints']['max_size']:
            suggestions['rationale'].append(
                f"Suggested max_size adjustment from {suggestions['current_constraints']['max_size']} "
                f"to {suggested_max} based on actual segment distribution"
            )

        return suggestions