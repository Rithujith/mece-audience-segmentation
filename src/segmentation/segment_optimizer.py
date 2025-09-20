"""
Segment Optimizer Module
Optimizes segment boundaries and handles intelligent merging/splitting.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional, Set
from collections import defaultdict
import copy

from ..core.config import Config
from ..core.logging_config import get_logger
from ..utils.mece_validator import MECEValidator


class SegmentOptimizer:
    """
    Optimizes segment boundaries while maintaining MECE properties.
    Handles intelligent merging of undersized segments and splitting of oversized ones.
    """

    def __init__(self, config: Config):
        """
        Initialize segment optimizer.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)
        self.mece_validator = MECEValidator()

        # Optimization parameters
        self.min_size = config.constraints.min_segment_size
        self.max_size = config.constraints.max_segment_size
        self.optimal_min = 2000  # From config
        self.optimal_max = 15000  # From config

    def optimize_segment_boundaries(self, segments: List[Dict[str, Any]],
                                   universe_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Optimize segment boundaries to improve MECE compliance and business value.

        Args:
            segments: List of segments to optimize
            universe_df: Universe DataFrame

        Returns:
            Optimized segments
        """
        self.logger.logger.info("Optimizing segment boundaries")

        optimized_segments = copy.deepcopy(segments)

        # Step 1: Intelligent merging of undersized segments
        optimized_segments = self._intelligent_merge_undersized(optimized_segments, universe_df)

        # Step 2: Intelligent splitting of oversized segments
        optimized_segments = self._intelligent_split_oversized(optimized_segments, universe_df)

        # Step 3: Boundary refinement for better separation
        optimized_segments = self._refine_segment_boundaries(optimized_segments, universe_df)

        # Step 4: Final MECE validation
        validation_results = self.mece_validator.validate_segments(optimized_segments, universe_df)
        if not validation_results['is_valid']:
            self.logger.logger.warning("Optimization resulted in MECE violations, reverting to original")
            return segments

        self.logger.logger.info(f"Segment optimization completed: {len(segments)} -> {len(optimized_segments)} segments")

        return optimized_segments

    def _intelligent_merge_undersized(self, segments: List[Dict[str, Any]],
                                    universe_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Intelligently merge undersized segments based on similarity.

        Args:
            segments: List of segments
            universe_df: Universe DataFrame

        Returns:
            Segments with undersized ones merged
        """
        universe_df = universe_df.set_index('user_id')

        # Identify undersized segments
        undersized_segments = []
        optimized_segments = []

        for segment in segments:
            if len(segment['user_ids']) < self.min_size:
                undersized_segments.append(segment)
                self.logger.logger.debug(f"Identified undersized segment: {segment['name']} ({len(segment['user_ids'])} users)")
            else:
                optimized_segments.append(segment)

        if not undersized_segments:
            return segments

        # Group undersized segments by similarity for intelligent merging
        merge_groups = self._group_segments_by_similarity(undersized_segments, universe_df)

        # Merge each group
        for group in merge_groups:
            merged_segment = self._merge_segment_group(group, universe_df)

            # Check if merged segment meets minimum size
            if len(merged_segment['user_ids']) >= self.min_size:
                optimized_segments.append(merged_segment)
                self.logger.logger.info(f"Successfully merged {len(group)} segments into '{merged_segment['name']}'")
            else:
                # If still too small, add to "Other" bucket
                self._add_to_other_bucket(merged_segment, optimized_segments)

        return optimized_segments

    def _group_segments_by_similarity(self, segments: List[Dict[str, Any]],
                                    universe_df: pd.DataFrame) -> List[List[Dict[str, Any]]]:
        """
        Group segments by similarity for intelligent merging.

        Args:
            segments: List of segments to group
            universe_df: Universe DataFrame (indexed by user_id)

        Returns:
            List of segment groups
        """
        if len(segments) <= 1:
            return [segments] if segments else []

        # Calculate similarity matrix
        similarity_matrix = self._calculate_segment_similarity_matrix(segments, universe_df)

        # Use hierarchical clustering approach
        groups = []
        remaining_segments = segments.copy()

        while remaining_segments:
            # Start a new group with the first remaining segment
            current_group = [remaining_segments.pop(0)]

            # Find similar segments to merge with
            group_changed = True
            while group_changed and remaining_segments:
                group_changed = False

                for i, candidate in enumerate(remaining_segments):
                    # Check if candidate is similar to any segment in current group
                    is_similar = False
                    for group_segment in current_group:
                        similarity_score = self._calculate_pairwise_similarity(
                            group_segment, candidate, universe_df
                        )
                        if similarity_score > 0.6:  # Similarity threshold
                            is_similar = True
                            break

                    if is_similar:
                        current_group.append(remaining_segments.pop(i))
                        group_changed = True
                        break

            groups.append(current_group)

        return groups

    def _calculate_segment_similarity_matrix(self, segments: List[Dict[str, Any]],
                                           universe_df: pd.DataFrame) -> np.ndarray:
        """Calculate similarity matrix between segments."""
        n = len(segments)
        similarity_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(i + 1, n):
                similarity = self._calculate_pairwise_similarity(segments[i], segments[j], universe_df)
                similarity_matrix[i, j] = similarity
                similarity_matrix[j, i] = similarity

        return similarity_matrix

    def _calculate_pairwise_similarity(self, segment1: Dict[str, Any], segment2: Dict[str, Any],
                                     universe_df: pd.DataFrame) -> float:
        """
        Calculate similarity between two segments.

        Args:
            segment1: First segment
            segment2: Second segment
            universe_df: Universe DataFrame (indexed by user_id)

        Returns:
            Similarity score between 0 and 1
        """
        # Get user data for both segments
        users1 = segment1['user_ids']
        users2 = segment2['user_ids']

        if not users1 or not users2:
            return 0.0

        # Calculate feature similarity
        data1 = universe_df.loc[users1]
        data2 = universe_df.loc[users2]

        similarities = []

        # AOV similarity
        aov_sim = self._calculate_feature_similarity(data1['avg_order_value'], data2['avg_order_value'])
        similarities.append(aov_sim * 0.4)  # Higher weight for AOV

        # Engagement similarity
        eng_sim = self._calculate_feature_similarity(data1['engagement_score'], data2['engagement_score'])
        similarities.append(eng_sim * 0.3)

        # Profitability similarity
        if 'profitability_score' in data1.columns:
            prof_sim = self._calculate_feature_similarity(data1['profitability_score'], data2['profitability_score'])
            similarities.append(prof_sim * 0.2)

        # Parent segment similarity (if they share the same parent)
        parent_sim = 1.0 if segment1.get('parent_segment') == segment2.get('parent_segment') else 0.0
        similarities.append(parent_sim * 0.1)

        return sum(similarities)

    def _calculate_feature_similarity(self, series1: pd.Series, series2: pd.Series) -> float:
        """Calculate similarity between two feature distributions."""
        if series1.empty or series2.empty:
            return 0.0

        # Use statistical distance measures
        mean1, mean2 = series1.mean(), series2.mean()
        std1, std2 = series1.std(), series2.std()

        # Avoid division by zero
        if std1 == 0 or std2 == 0:
            return 1.0 if abs(mean1 - mean2) < 0.01 else 0.0

        # Normalized difference in means
        mean_diff = abs(mean1 - mean2) / max(abs(mean1), abs(mean2), 1.0)

        # Difference in standard deviations
        std_diff = abs(std1 - std2) / max(std1, std2)

        # Combine into similarity score
        similarity = 1.0 - (mean_diff + std_diff) / 2.0
        return max(0.0, similarity)

    def _merge_segment_group(self, segment_group: List[Dict[str, Any]],
                           universe_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Merge a group of similar segments.

        Args:
            segment_group: List of segments to merge
            universe_df: Universe DataFrame

        Returns:
            Merged segment
        """
        if len(segment_group) == 1:
            return segment_group[0]

        # Combine user IDs
        all_user_ids = []
        all_rules = []
        segment_names = []

        for segment in segment_group:
            all_user_ids.extend(segment['user_ids'])
            all_rules.extend(segment.get('rules', []))
            segment_names.append(segment['name'])

        # Create merged segment
        merged_name = f"Merged_{'+'.join(segment_names[:2])}"  # Limit name length
        if len(segment_names) > 2:
            merged_name += f"_and_{len(segment_names)-2}_others"

        merged_segment = {
            'name': merged_name,
            'user_ids': all_user_ids,
            'rules': list(set(all_rules)),  # Remove duplicates
            'parent_segment': segment_group[0].get('parent_segment'),
            'segment_type': 'merged',
            'merged_from': segment_names,
            'merge_reason': 'undersized_segments'
        }

        return merged_segment

    def _add_to_other_bucket(self, segment: Dict[str, Any], optimized_segments: List[Dict[str, Any]]):
        """Add users to existing 'Other' bucket or create one."""
        # Find existing "Other" segment
        other_segment = None
        for seg in optimized_segments:
            if 'Other' in seg['name'] or seg.get('segment_type') == 'other':
                other_segment = seg
                break

        if other_segment:
            # Add to existing Other segment
            other_segment['user_ids'].extend(segment['user_ids'])
            other_segment['rules'].append(f"Merged from {segment['name']}")
        else:
            # Create new Other segment
            other_segment = {
                'name': 'Other_Customers',
                'user_ids': segment['user_ids'],
                'rules': [f"Users from undersized segment: {segment['name']}"],
                'parent_segment': None,
                'segment_type': 'other',
                'merged_from': [segment['name']]
            }
            optimized_segments.append(other_segment)

    def _intelligent_split_oversized(self, segments: List[Dict[str, Any]],
                                   universe_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Intelligently split oversized segments.

        Args:
            segments: List of segments
            universe_df: Universe DataFrame

        Returns:
            Segments with oversized ones split
        """
        universe_df = universe_df.set_index('user_id')
        optimized_segments = []

        for segment in segments:
            if len(segment['user_ids']) > self.max_size:
                self.logger.logger.debug(f"Splitting oversized segment: {segment['name']} ({len(segment['user_ids'])} users)")
                split_segments = self._split_segment_intelligently(segment, universe_df)
                optimized_segments.extend(split_segments)
            else:
                optimized_segments.append(segment)

        return optimized_segments

    def _split_segment_intelligently(self, segment: Dict[str, Any],
                                   universe_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Split a segment intelligently using the most discriminative feature.

        Args:
            segment: Segment to split
            universe_df: Universe DataFrame (indexed by user_id)

        Returns:
            List of split segments
        """
        user_ids = segment['user_ids']
        segment_data = universe_df.loc[user_ids]

        # Find the best feature to split on
        best_feature, best_threshold = self._find_best_split_feature(segment_data)

        if best_feature is None:
            # Fall back to random split if no good feature found
            return self._split_randomly(segment)

        # Split based on the best feature
        split_segments = self._split_by_feature(segment, segment_data, best_feature, best_threshold)

        # Ensure both splits meet minimum size requirement
        valid_splits = [s for s in split_segments if len(s['user_ids']) >= self.min_size]

        if len(valid_splits) < 2:
            # If splitting didn't work, fall back to random split
            return self._split_randomly(segment)

        return valid_splits

    def _find_best_split_feature(self, data: pd.DataFrame) -> Tuple[Optional[str], Optional[float]]:
        """
        Find the best feature and threshold to split on.

        Args:
            data: Segment data

        Returns:
            Tuple of (best_feature, best_threshold)
        """
        numeric_features = ['avg_order_value', 'engagement_score', 'profitability_score',
                          'days_since_last_order', 'total_orders', 'email_open_rate']

        best_feature = None
        best_threshold = None
        best_score = 0

        for feature in numeric_features:
            if feature not in data.columns:
                continue

            # Try different percentile thresholds
            for percentile in [25, 33, 50, 67, 75]:
                threshold = data[feature].quantile(percentile / 100)

                # Calculate split quality
                split_score = self._evaluate_split_quality(data, feature, threshold)

                if split_score > best_score:
                    best_score = split_score
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    def _evaluate_split_quality(self, data: pd.DataFrame, feature: str, threshold: float) -> float:
        """
        Evaluate the quality of a split.

        Args:
            data: Data to split
            feature: Feature to split on
            threshold: Split threshold

        Returns:
            Split quality score
        """
        if feature not in data.columns:
            return 0.0

        # Split data
        left_mask = data[feature] <= threshold
        right_mask = data[feature] > threshold

        left_size = left_mask.sum()
        right_size = right_mask.sum()

        # Check if both splits have minimum size
        if left_size < self.min_size or right_size < self.min_size:
            return 0.0

        # Balance score (prefer more balanced splits)
        balance_score = min(left_size, right_size) / max(left_size, right_size)

        # Separation score (prefer splits with better feature separation)
        if left_size > 0 and right_size > 0:
            left_mean = data[left_mask][feature].mean()
            right_mean = data[right_mask][feature].mean()
            separation_score = abs(left_mean - right_mean) / data[feature].std()
        else:
            separation_score = 0.0

        # Combined score
        quality_score = balance_score * 0.6 + min(separation_score / 3.0, 1.0) * 0.4

        return quality_score

    def _split_by_feature(self, segment: Dict[str, Any], data: pd.DataFrame,
                         feature: str, threshold: float) -> List[Dict[str, Any]]:
        """Split segment by feature threshold."""
        left_mask = data[feature] <= threshold
        right_mask = data[feature] > threshold

        left_users = data[left_mask].index.tolist()
        right_users = data[right_mask].index.tolist()

        base_name = segment['name']

        split_segments = []

        if len(left_users) >= self.min_size:
            left_segment = {
                'name': f"{base_name}_Low_{feature}",
                'user_ids': left_users,
                'rules': segment.get('rules', []) + [f"{feature} <= {threshold:.3f}"],
                'parent_segment': segment.get('parent_segment'),
                'segment_type': 'split',
                'split_from': base_name,
                'split_feature': feature,
                'split_threshold': threshold
            }
            split_segments.append(left_segment)

        if len(right_users) >= self.min_size:
            right_segment = {
                'name': f"{base_name}_High_{feature}",
                'user_ids': right_users,
                'rules': segment.get('rules', []) + [f"{feature} > {threshold:.3f}"],
                'parent_segment': segment.get('parent_segment'),
                'segment_type': 'split',
                'split_from': base_name,
                'split_feature': feature,
                'split_threshold': threshold
            }
            split_segments.append(right_segment)

        return split_segments

    def _split_randomly(self, segment: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Split segment randomly as fallback."""
        user_ids = segment['user_ids']
        total_users = len(user_ids)

        # Calculate split sizes
        target_size = min(self.max_size, total_users // 2)

        split_segments = []
        base_name = segment['name']

        for i in range(0, total_users, target_size):
            chunk_users = user_ids[i:i + target_size]

            if len(chunk_users) >= self.min_size:
                chunk_segment = {
                    'name': f"{base_name}_Part_{i//target_size + 1}",
                    'user_ids': chunk_users,
                    'rules': segment.get('rules', []) + [f"Random split part {i//target_size + 1}"],
                    'parent_segment': segment.get('parent_segment'),
                    'segment_type': 'random_split',
                    'split_from': base_name
                }
                split_segments.append(chunk_segment)

        return split_segments if split_segments else [segment]

    def _refine_segment_boundaries(self, segments: List[Dict[str, Any]],
                                 universe_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Refine segment boundaries for better separation.

        Args:
            segments: List of segments
            universe_df: Universe DataFrame

        Returns:
            Segments with refined boundaries
        """
        # For now, return segments as-is
        # Future enhancement: implement boundary optimization using techniques like
        # - Moving users between adjacent segments to improve separation
        # - Adjusting thresholds to minimize within-segment variance
        # - Optimizing for business metrics

        return segments

    def suggest_optimization_strategies(self, segments: List[Dict[str, Any]],
                                      universe_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Suggest optimization strategies for the current segmentation.

        Args:
            segments: List of segments
            universe_df: Universe DataFrame

        Returns:
            Dictionary of optimization suggestions
        """
        suggestions = {
            'merge_candidates': [],
            'split_candidates': [],
            'boundary_adjustments': [],
            'overall_recommendations': []
        }

        # Identify merge candidates
        undersized = [s for s in segments if len(s['user_ids']) < self.min_size]
        if undersized:
            suggestions['merge_candidates'] = [
                {
                    'segments': [s['name'] for s in undersized],
                    'reason': 'Below minimum size threshold',
                    'recommendation': 'Merge with similar segments or move to Other bucket'
                }
            ]

        # Identify split candidates
        oversized = [s for s in segments if len(s['user_ids']) > self.max_size]
        if oversized:
            for segment in oversized:
                suggestions['split_candidates'].append({
                    'segment': segment['name'],
                    'size': len(segment['user_ids']),
                    'excess': len(segment['user_ids']) - self.max_size,
                    'recommendation': f'Split using additional criteria'
                })

        # Overall recommendations
        if len(segments) < 3:
            suggestions['overall_recommendations'].append(
                "Consider creating more segments for better targeting precision"
            )

        if len(segments) > 20:
            suggestions['overall_recommendations'].append(
                "Consider consolidating segments to reduce complexity"
            )

        total_users = sum(len(s['user_ids']) for s in segments)
        avg_size = total_users / len(segments) if segments else 0

        if avg_size < self.optimal_min:
            suggestions['overall_recommendations'].append(
                f"Average segment size ({avg_size:.0f}) is below optimal range ({self.optimal_min}-{self.optimal_max})"
            )

        return suggestions