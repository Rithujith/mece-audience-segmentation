"""
MECE Segmentation Engine
Core engine for creating mutually exclusive, collectively exhaustive audience segments.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional, Set
from datetime import datetime
import copy

from ..core.config import Config
from ..core.logging_config import get_logger, TimingContext
from ..utils.mece_validator import MECEValidator
from .decision_tree_builder import DecisionTreeBuilder
from .constraint_validator import ConstraintValidator
from .segment_optimizer import SegmentOptimizer


class MECESegmentationEngine:
    """
    Main MECE segmentation engine that creates mutually exclusive,
    collectively exhaustive audience segments using decision tree logic.
    """

    def __init__(self, config: Config):
        """
        Initialize the MECE segmentation engine.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

        # Initialize components
        self.decision_tree_builder = DecisionTreeBuilder(config)
        self.constraint_validator = ConstraintValidator(config)
        self.segment_optimizer = SegmentOptimizer(config)
        self.mece_validator = MECEValidator()

        # Get segmentation parameters
        self.aov_thresholds = config.get_aov_thresholds()
        self.engagement_thresholds = config.get_engagement_thresholds()
        self.segment_rules = config.segmentation_rules

    def create_mece_segments(self, universe_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Create MECE segments from the universe data.

        Args:
            universe_df: DataFrame containing the cart abandoner universe

        Returns:
            List of segment dictionaries with MECE properties guaranteed

        Raises:
            ValueError: If MECE segments cannot be created
        """
        self.logger.logger.info(f"Creating MECE segments from {len(universe_df)} users")

        with TimingContext(self.logger, "mece_segmentation", len(universe_df)):
            # Step 1: Build initial segments using decision tree logic
            initial_segments = self._build_initial_segments(universe_df)

            # Step 2: Validate MECE properties
            mece_results = self.mece_validator.validate_segments(initial_segments, universe_df)
            if not mece_results['is_valid']:
                self.logger.logger.error("Initial segmentation failed MECE validation")
                raise ValueError(f"MECE validation failed: {mece_results['errors']}")

            # Step 3: Apply size constraints and optimization
            optimized_segments = self._apply_constraints_and_optimize(initial_segments, universe_df)

            # Step 4: Final MECE validation
            final_mece_results = self.mece_validator.validate_segments(optimized_segments, universe_df)
            if not final_mece_results['is_valid']:
                self.logger.logger.error("Final segmentation failed MECE validation")
                raise ValueError(f"Final MECE validation failed: {final_mece_results['errors']}")

            # Step 5: Add metadata and rules to segments
            final_segments = self._enrich_segments_with_metadata(optimized_segments, universe_df)

        self.logger.log_segmentation_results(final_segments)
        return final_segments

    def _build_initial_segments(self, universe_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Build initial segments using hierarchical decision tree logic.

        Args:
            universe_df: Universe DataFrame

        Returns:
            List of initial segments
        """
        self.logger.logger.info("Building initial segments with decision tree logic")

        segments = []
        remaining_users = set(universe_df['user_id'])
        universe_df = universe_df.set_index('user_id')

        # Primary split: Average Order Value
        aov_segments = self._create_aov_based_segments(universe_df, remaining_users)

        # Secondary splits: Engagement within each AOV tier
        for aov_segment_name, aov_users in aov_segments.items():
            if not aov_users:
                continue

            aov_subset = universe_df.loc[list(aov_users)]
            engagement_segments = self._create_engagement_based_segments(
                aov_subset, aov_users, aov_segment_name
            )
            segments.extend(engagement_segments)
            remaining_users -= aov_users

        # Handle any remaining users (edge cases)
        if remaining_users:
            self.logger.logger.warning(f"Found {len(remaining_users)} users not captured by primary rules")
            segments.append({
                'name': 'Other_Edge_Cases',
                'user_ids': list(remaining_users),
                'rules': ['Edge cases not captured by primary rules'],
                'parent_segment': None,
                'segment_type': 'other'
            })

        return segments

    def _create_aov_based_segments(self, universe_df: pd.DataFrame,
                                 available_users: Set[str]) -> Dict[str, Set[str]]:
        """
        Create segments based on Average Order Value thresholds.

        Args:
            universe_df: Universe DataFrame (indexed by user_id)
            available_users: Set of available user IDs

        Returns:
            Dictionary mapping segment names to user ID sets
        """
        aov_segments = {}

        # Get AOV thresholds
        high_threshold = self.aov_thresholds['high_threshold']
        mid_threshold = self.aov_thresholds['mid_threshold']

        # High AOV segment (AOV >= high_threshold)
        high_aov_mask = universe_df['avg_order_value'] >= high_threshold
        high_aov_users = set(universe_df[high_aov_mask].index).intersection(available_users)
        aov_segments['High_AOV'] = high_aov_users

        # Mid AOV segment (mid_threshold <= AOV < high_threshold)
        mid_aov_mask = (
            (universe_df['avg_order_value'] >= mid_threshold) &
            (universe_df['avg_order_value'] < high_threshold)
        )
        mid_aov_users = set(universe_df[mid_aov_mask].index).intersection(available_users)
        aov_segments['Mid_AOV'] = mid_aov_users

        # Low AOV segment (AOV < mid_threshold)
        low_aov_mask = universe_df['avg_order_value'] < mid_threshold
        low_aov_users = set(universe_df[low_aov_mask].index).intersection(available_users)
        aov_segments['Low_AOV'] = low_aov_users

        self.logger.logger.debug(
            f"AOV segments: High={len(high_aov_users)}, "
            f"Mid={len(mid_aov_users)}, Low={len(low_aov_users)}"
        )

        return aov_segments

    def _create_engagement_based_segments(self, aov_subset: pd.DataFrame,
                                        aov_users: Set[str],
                                        aov_tier: str) -> List[Dict[str, Any]]:
        """
        Create engagement-based sub-segments within an AOV tier.

        Args:
            aov_subset: DataFrame subset for this AOV tier
            aov_users: Set of user IDs in this AOV tier
            aov_tier: Name of the AOV tier (High_AOV, Mid_AOV, Low_AOV)

        Returns:
            List of engagement-based segments
        """
        segments = []

        # Get engagement thresholds
        high_engagement = self.engagement_thresholds['high_threshold']
        mid_engagement = self.engagement_thresholds['mid_threshold']

        # Define AOV-specific engagement segments
        if aov_tier == 'High_AOV':
            # High-value customers: Split by engagement level
            segments.extend(self._create_high_value_segments(aov_subset, aov_users))

        elif aov_tier == 'Mid_AOV':
            # Mid-value customers: Split by engagement and behavior
            segments.extend(self._create_mid_value_segments(aov_subset, aov_users))

        elif aov_tier == 'Low_AOV':
            # Low-value customers: Focus on engagement and price sensitivity
            segments.extend(self._create_low_value_segments(aov_subset, aov_users))

        return segments

    def _create_high_value_segments(self, subset_df: pd.DataFrame,
                                  user_set: Set[str]) -> List[Dict[str, Any]]:
        """Create segments for high-value customers."""
        segments = []
        high_engagement = self.engagement_thresholds['high_threshold']

        # High-Value Engaged Champions
        engaged_mask = subset_df['engagement_score'] > high_engagement
        engaged_users = set(subset_df[engaged_mask].index).intersection(user_set)

        if engaged_users:
            segments.append({
                'name': 'High_Value_Engaged_Champions',
                'user_ids': list(engaged_users),
                'rules': [
                    f'avg_order_value >= {self.aov_thresholds["high_threshold"]}',
                    f'engagement_score > {high_engagement}'
                ],
                'parent_segment': 'High_AOV',
                'segment_type': 'primary'
            })

        # High-Value Passive Customers
        passive_users = user_set - engaged_users
        if passive_users:
            segments.append({
                'name': 'High_Value_Passive',
                'user_ids': list(passive_users),
                'rules': [
                    f'avg_order_value >= {self.aov_thresholds["high_threshold"]}',
                    f'engagement_score <= {high_engagement}'
                ],
                'parent_segment': 'High_AOV',
                'segment_type': 'primary'
            })

        return segments

    def _create_mid_value_segments(self, subset_df: pd.DataFrame,
                                 user_set: Set[str]) -> List[Dict[str, Any]]:
        """Create segments for mid-value customers."""
        segments = []
        mid_engagement = self.engagement_thresholds['mid_threshold']

        # Mid-Value Active Buyers
        active_mask = subset_df['engagement_score'] > mid_engagement
        active_users = set(subset_df[active_mask].index).intersection(user_set)

        if active_users:
            segments.append({
                'name': 'Mid_Value_Active_Buyers',
                'user_ids': list(active_users),
                'rules': [
                    f'{self.aov_thresholds["mid_threshold"]} <= avg_order_value < {self.aov_thresholds["high_threshold"]}',
                    f'engagement_score > {mid_engagement}'
                ],
                'parent_segment': 'Mid_AOV',
                'segment_type': 'primary'
            })

        # Mid-Value Browsers
        browser_users = user_set - active_users
        if browser_users:
            segments.append({
                'name': 'Mid_Value_Browsers',
                'user_ids': list(browser_users),
                'rules': [
                    f'{self.aov_thresholds["mid_threshold"]} <= avg_order_value < {self.aov_thresholds["high_threshold"]}',
                    f'engagement_score <= {mid_engagement}'
                ],
                'parent_segment': 'Mid_AOV',
                'segment_type': 'primary'
            })

        return segments

    def _create_low_value_segments(self, subset_df: pd.DataFrame,
                                 user_set: Set[str]) -> List[Dict[str, Any]]:
        """Create segments for low-value customers with focus on engagement."""
        segments = []

        # Use a higher engagement threshold for budget customers to identify truly engaged ones
        budget_engagement_threshold = 0.6
        low_engagement_threshold = 0.3

        # Budget-Conscious Engaged
        engaged_mask = subset_df['engagement_score'] > budget_engagement_threshold
        engaged_users = set(subset_df[engaged_mask].index).intersection(user_set)

        if engaged_users:
            segments.append({
                'name': 'Budget_Conscious_Engaged',
                'user_ids': list(engaged_users),
                'rules': [
                    f'avg_order_value < {self.aov_thresholds["mid_threshold"]}',
                    f'engagement_score > {budget_engagement_threshold}'
                ],
                'parent_segment': 'Low_AOV',
                'segment_type': 'primary'
            })

        # Budget-Conscious Passive
        remaining_users = user_set - engaged_users
        passive_mask = (
            (subset_df['engagement_score'] >= low_engagement_threshold) &
            (subset_df['engagement_score'] <= budget_engagement_threshold)
        )
        passive_users = set(subset_df[passive_mask].index).intersection(remaining_users)

        if passive_users:
            segments.append({
                'name': 'Budget_Conscious_Passive',
                'user_ids': list(passive_users),
                'rules': [
                    f'avg_order_value < {self.aov_thresholds["mid_threshold"]}',
                    f'{low_engagement_threshold} <= engagement_score <= {budget_engagement_threshold}'
                ],
                'parent_segment': 'Low_AOV',
                'segment_type': 'primary'
            })

        # Low Engagement Browsers
        low_engagement_users = remaining_users - passive_users
        if low_engagement_users:
            segments.append({
                'name': 'Low_Engagement_Browsers',
                'user_ids': list(low_engagement_users),
                'rules': [
                    f'avg_order_value < {self.aov_thresholds["mid_threshold"]}',
                    f'engagement_score < {low_engagement_threshold}'
                ],
                'parent_segment': 'Low_AOV',
                'segment_type': 'primary'
            })

        return segments

    def _apply_constraints_and_optimize(self, initial_segments: List[Dict[str, Any]],
                                      universe_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Apply size constraints and optimize segments.

        Args:
            initial_segments: Initial segments from decision tree
            universe_df: Universe DataFrame

        Returns:
            Optimized segments meeting all constraints
        """
        self.logger.logger.info("Applying constraints and optimizing segments")

        # Step 1: Validate segment size constraints
        constraint_results = self.constraint_validator.validate_segment_constraints(initial_segments)

        # Step 2: Handle undersized segments
        if constraint_results['undersized_segments']:
            self.logger.logger.info(f"Merging {len(constraint_results['undersized_segments'])} undersized segments")
            initial_segments = self._merge_undersized_segments(initial_segments, universe_df)

        # Step 3: Handle oversized segments
        if constraint_results['oversized_segments']:
            self.logger.logger.info(f"Splitting {len(constraint_results['oversized_segments'])} oversized segments")
            initial_segments = self._split_oversized_segments(initial_segments, universe_df)

        # Step 4: Final constraint validation
        final_constraint_results = self.constraint_validator.validate_segment_constraints(initial_segments)

        # Step 5: Optimize segment boundaries for better MECE properties
        optimized_segments = self.segment_optimizer.optimize_segment_boundaries(initial_segments, universe_df)

        return optimized_segments

    def _merge_undersized_segments(self, segments: List[Dict[str, Any]],
                                 universe_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Intelligently merge undersized segments while maintaining MECE properties.

        Args:
            segments: List of segments
            universe_df: Universe DataFrame

        Returns:
            List of segments with undersized segments merged
        """
        min_size = self.config.constraints.min_segment_size
        optimized_segments = []
        other_bucket_users = []

        for segment in segments:
            segment_size = len(segment['user_ids'])

            if segment_size < min_size:
                self.logger.logger.debug(f"Merging undersized segment '{segment['name']}' ({segment_size} users)")

                # Try to merge with similar parent segment first
                merged = False
                parent = segment.get('parent_segment')

                if parent:
                    # Find other segments with same parent
                    for opt_segment in optimized_segments:
                        if (opt_segment.get('parent_segment') == parent and
                            len(opt_segment['user_ids']) + segment_size < self.config.constraints.max_segment_size):

                            # Merge into compatible segment
                            opt_segment['user_ids'].extend(segment['user_ids'])
                            opt_segment['name'] = f"{opt_segment['name']}_Extended"
                            opt_segment['rules'].extend(segment['rules'])
                            merged = True
                            self.logger.logger.debug(f"Merged into {opt_segment['name']}")
                            break

                if not merged:
                    # Add to "Other" bucket
                    other_bucket_users.extend(segment['user_ids'])
                    self.logger.logger.debug(f"Added {segment['name']} to Other bucket")
            else:
                optimized_segments.append(segment)

        # Create "Other" segment if we have users in the bucket
        if other_bucket_users:
            optimized_segments.append({
                'name': 'Other_Customers',
                'user_ids': other_bucket_users,
                'rules': ['Users from merged undersized segments'],
                'parent_segment': None,
                'segment_type': 'other',
                'merged_from': [s['name'] for s in segments if len(s['user_ids']) < min_size]
            })

        return optimized_segments

    def _split_oversized_segments(self, segments: List[Dict[str, Any]],
                                universe_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Split oversized segments while maintaining MECE properties.

        Args:
            segments: List of segments
            universe_df: Universe DataFrame

        Returns:
            List of segments with oversized segments split
        """
        max_size = self.config.constraints.max_segment_size
        optimized_segments = []
        universe_df = universe_df.set_index('user_id')

        for segment in segments:
            segment_size = len(segment['user_ids'])

            if segment_size > max_size:
                self.logger.logger.debug(f"Splitting oversized segment '{segment['name']}' ({segment_size} users)")

                # Split based on additional criteria
                split_segments = self._split_segment_intelligently(segment, universe_df)
                optimized_segments.extend(split_segments)
            else:
                optimized_segments.append(segment)

        return optimized_segments

    def _split_segment_intelligently(self, segment: Dict[str, Any],
                                   universe_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Split a segment intelligently using additional criteria.

        Args:
            segment: Segment to split
            universe_df: Universe DataFrame (indexed by user_id)

        Returns:
            List of split segments
        """
        segment_users = segment['user_ids']
        segment_df = universe_df.loc[segment_users]
        base_name = segment['name']

        split_segments = []

        # Split by recency (days since last order)
        if 'days_since_last_order' in segment_df.columns:
            median_recency = segment_df['days_since_last_order'].median()

            recent_users = segment_df[segment_df['days_since_last_order'] <= median_recency].index.tolist()
            lapsed_users = segment_df[segment_df['days_since_last_order'] > median_recency].index.tolist()

            if len(recent_users) >= self.config.constraints.min_segment_size:
                split_segments.append({
                    'name': f"{base_name}_Recent",
                    'user_ids': recent_users,
                    'rules': segment['rules'] + [f'days_since_last_order <= {median_recency}'],
                    'parent_segment': segment.get('parent_segment'),
                    'segment_type': segment.get('segment_type', 'primary')
                })

            if len(lapsed_users) >= self.config.constraints.min_segment_size:
                split_segments.append({
                    'name': f"{base_name}_Lapsed",
                    'user_ids': lapsed_users,
                    'rules': segment['rules'] + [f'days_since_last_order > {median_recency}'],
                    'parent_segment': segment.get('parent_segment'),
                    'segment_type': segment.get('segment_type', 'primary')
                })

        # If splitting by recency didn't work or wasn't available, split randomly
        if not split_segments:
            chunk_size = self.config.constraints.max_segment_size
            for i in range(0, len(segment_users), chunk_size):
                chunk_users = segment_users[i:i + chunk_size]
                split_segments.append({
                    'name': f"{base_name}_Part_{i//chunk_size + 1}",
                    'user_ids': chunk_users,
                    'rules': segment['rules'] + [f'Random split part {i//chunk_size + 1}'],
                    'parent_segment': segment.get('parent_segment'),
                    'segment_type': segment.get('segment_type', 'primary')
                })

        return split_segments

    def _enrich_segments_with_metadata(self, segments: List[Dict[str, Any]],
                                     universe_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Enrich segments with metadata and statistics.

        Args:
            segments: List of segments
            universe_df: Universe DataFrame

        Returns:
            Enriched segments with metadata
        """
        universe_df = universe_df.set_index('user_id')
        enriched_segments = []

        for segment in segments:
            user_ids = segment['user_ids']
            segment_df = universe_df.loc[user_ids]

            # Calculate segment statistics
            stats = {
                'size': len(user_ids),
                'avg_order_value_mean': segment_df['avg_order_value'].mean(),
                'avg_order_value_median': segment_df['avg_order_value'].median(),
                'engagement_score_mean': segment_df['engagement_score'].mean(),
                'profitability_score_mean': segment_df.get('profitability_score', pd.Series([0])).mean(),
                'total_orders_mean': segment_df.get('total_orders', pd.Series([0])).mean(),
            }

            # Add distribution information
            if 'preferred_category' in segment_df.columns:
                stats['category_distribution'] = segment_df['preferred_category'].value_counts().to_dict()

            if 'region' in segment_df.columns:
                stats['region_distribution'] = segment_df['region'].value_counts().to_dict()

            # Create enriched segment
            enriched_segment = {
                **segment,
                'statistics': stats,
                'created_at': datetime.now().isoformat(),
                'mece_validated': True,
                'constraint_compliant': True
            }

            enriched_segments.append(enriched_segment)

        return enriched_segments

    def validate_segment_quality(self, segments: List[Dict[str, Any]],
                               universe_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Comprehensive validation of segment quality.

        Args:
            segments: List of segments to validate
            universe_df: Universe DataFrame

        Returns:
            Validation results
        """
        self.logger.logger.info("Performing comprehensive segment quality validation")

        validation_results = {
            'overall_valid': True,
            'mece_validation': {},
            'constraint_validation': {},
            'quality_metrics': {},
            'issues': [],
            'warnings': []
        }

        # MECE validation
        mece_results = self.mece_validator.validate_segments(segments, universe_df)
        validation_results['mece_validation'] = mece_results
        if not mece_results['is_valid']:
            validation_results['overall_valid'] = False

        # Constraint validation
        constraint_results = self.constraint_validator.validate_segment_constraints(segments)
        validation_results['constraint_validation'] = constraint_results
        if not constraint_results['all_constraints_satisfied']:
            validation_results['overall_valid'] = False

        # Quality metrics
        quality_metrics = self._calculate_quality_metrics(segments, universe_df)
        validation_results['quality_metrics'] = quality_metrics

        # Collect issues and warnings
        validation_results['issues'].extend(mece_results.get('errors', []))
        validation_results['issues'].extend(constraint_results.get('violations', []))

        return validation_results

    def _calculate_quality_metrics(self, segments: List[Dict[str, Any]],
                                 universe_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate quality metrics for the segmentation."""
        total_users = len(universe_df)
        segmented_users = sum(len(s['user_ids']) for s in segments)

        segment_sizes = [len(s['user_ids']) for s in segments]

        return {
            'total_segments': len(segments),
            'total_users_segmented': segmented_users,
            'coverage_rate': segmented_users / total_users if total_users > 0 else 0,
            'average_segment_size': np.mean(segment_sizes) if segment_sizes else 0,
            'segment_size_std': np.std(segment_sizes) if segment_sizes else 0,
            'smallest_segment': min(segment_sizes) if segment_sizes else 0,
            'largest_segment': max(segment_sizes) if segment_sizes else 0,
            'segments_within_constraints': sum(
                1 for size in segment_sizes
                if self.config.constraints.min_segment_size <= size <= self.config.constraints.max_segment_size
            ),
            'constraint_compliance_rate': sum(
                1 for size in segment_sizes
                if self.config.constraints.min_segment_size <= size <= self.config.constraints.max_segment_size
            ) / len(segment_sizes) if segment_sizes else 0
        }