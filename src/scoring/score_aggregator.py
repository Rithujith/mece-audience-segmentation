"""
Score Aggregator Module
Implements weighted harmonic mean and multi-dimensional score aggregation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import warnings

from ..core.config import Config
from ..core.logging_config import get_logger
from .dimension_scorer import DimensionScorer


class ScoreAggregator:
    """Aggregates multi-dimensional scores using sophisticated weighting methods."""

    def __init__(self, config: Config):
        """
        Initialize score aggregator.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

        # Load aggregation configurations
        self.aggregation_config = config.scoring_config.get('aggregation', {})
        self.default_weights = self.aggregation_config.get('default_weights', {
            'conversion_potential': 0.40,
            'profitability': 0.35,
            'lift_estimation': 0.25
        })

        # Initialize dimension scorer
        self.dimension_scorer = DimensionScorer(config)

    def calculate_overall_score(self,
                              segment_data: pd.DataFrame,
                              scoring_method: str = 'weighted_harmonic_mean',
                              custom_weights: Optional[Dict[str, float]] = None,
                              baseline_metrics: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Calculate overall segment score using specified aggregation method.

        Args:
            segment_data: DataFrame containing segment user data
            scoring_method: Method for aggregation ('weighted_harmonic_mean', 'weighted_geometric_mean', 'weighted_arithmetic_mean')
            custom_weights: Optional custom weights for dimensions
            baseline_metrics: Baseline metrics for lift estimation

        Returns:
            Comprehensive scoring results
        """
        self.logger.logger.info(f"Calculating overall score for {len(segment_data)} users using {scoring_method}")

        if segment_data.empty:
            return self._empty_aggregation_result()

        # Use custom weights or defaults
        weights = custom_weights or self.default_weights

        # Validate weights
        self._validate_weights(weights)

        # Calculate individual dimension scores
        dimension_scores = self._calculate_dimension_scores(segment_data, baseline_metrics)

        # Aggregate scores using specified method
        overall_score = self._aggregate_scores(dimension_scores, weights, scoring_method)

        # Calculate score confidence and quality metrics
        score_quality = self._assess_score_quality(dimension_scores, segment_data)

        # Generate score insights
        insights = self._generate_score_insights(dimension_scores, overall_score, weights)

        return {
            'overall_score': overall_score,
            'dimension_scores': dimension_scores,
            'weights_applied': weights,
            'scoring_method': scoring_method,
            'score_quality': score_quality,
            'insights': insights,
            'segment_metadata': {
                'size': len(segment_data),
                'data_quality': self._assess_data_quality(segment_data)
            }
        }

    def compare_segments(self, segments_data: List[Tuple[str, pd.DataFrame]],
                        scoring_method: str = 'weighted_harmonic_mean',
                        baseline_metrics: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Compare multiple segments and rank them by overall score.

        Args:
            segments_data: List of (segment_name, segment_data) tuples
            scoring_method: Scoring method to use
            baseline_metrics: Baseline metrics for lift estimation

        Returns:
            Comparative analysis results
        """
        self.logger.logger.info(f"Comparing {len(segments_data)} segments using {scoring_method}")

        segment_scores = []

        for segment_name, segment_data in segments_data:
            score_result = self.calculate_overall_score(
                segment_data,
                scoring_method,
                baseline_metrics=baseline_metrics
            )
            score_result['segment_name'] = segment_name
            segment_scores.append(score_result)

        # Rank segments by overall score
        segment_scores.sort(key=lambda x: x['overall_score'], reverse=True)

        # Calculate relative performance metrics
        rankings = self._calculate_rankings(segment_scores)

        return {
            'segment_rankings': rankings,
            'top_performer': segment_scores[0] if segment_scores else None,
            'performance_distribution': self._analyze_performance_distribution(segment_scores),
            'comparative_insights': self._generate_comparative_insights(segment_scores)
        }

    def optimize_weights(self, segments_data: List[Tuple[str, pd.DataFrame]],
                        business_objectives: Dict[str, float],
                        baseline_metrics: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Optimize weights based on business objectives and segment performance.

        Args:
            segments_data: List of (segment_name, segment_data) tuples
            business_objectives: Business objective priorities (e.g., {'revenue_focus': 0.7, 'conversion_focus': 0.3})
            baseline_metrics: Baseline metrics for lift estimation

        Returns:
            Optimized weights and performance analysis
        """
        self.logger.logger.info(f"Optimizing weights for {len(segments_data)} segments based on business objectives")

        # Generate candidate weight combinations
        weight_candidates = self._generate_weight_candidates(business_objectives)

        best_weights = None
        best_performance = -1
        performance_results = []

        for weights in weight_candidates:
            # Calculate overall performance for this weight combination
            total_performance = 0
            segment_count = 0

            for segment_name, segment_data in segments_data:
                score_result = self.calculate_overall_score(
                    segment_data,
                    custom_weights=weights,
                    baseline_metrics=baseline_metrics
                )

                # Weight performance by segment size
                segment_weight = len(segment_data) / sum(len(data) for _, data in segments_data)
                total_performance += score_result['overall_score'] * segment_weight
                segment_count += 1

            avg_performance = total_performance

            performance_results.append({
                'weights': weights,
                'performance': avg_performance
            })

            if avg_performance > best_performance:
                best_performance = avg_performance
                best_weights = weights

        return {
            'optimized_weights': best_weights,
            'performance_improvement': best_performance / self._baseline_performance(segments_data, baseline_metrics),
            'weight_analysis': performance_results,
            'recommendations': self._generate_weight_recommendations(best_weights, business_objectives)
        }

    def _calculate_dimension_scores(self, segment_data: pd.DataFrame,
                                  baseline_metrics: Optional[Dict[str, float]]) -> Dict[str, Dict[str, Any]]:
        """Calculate scores for all dimensions."""
        dimension_scores = {}

        # Conversion potential
        dimension_scores['conversion_potential'] = self.dimension_scorer.score_conversion_potential(segment_data)

        # Profitability
        dimension_scores['profitability'] = self.dimension_scorer.score_profitability(segment_data)

        # Lift estimation
        if baseline_metrics:
            dimension_scores['lift_estimation'] = self.dimension_scorer.estimate_lift_potential(segment_data, baseline_metrics)
        else:
            # Use default baseline if not provided
            default_baseline = {'conversion_rate': 0.02, 'revenue_per_user': 100.0}
            dimension_scores['lift_estimation'] = self.dimension_scorer.estimate_lift_potential(segment_data, default_baseline)

        return dimension_scores

    def _aggregate_scores(self, dimension_scores: Dict[str, Dict[str, Any]],
                         weights: Dict[str, float], scoring_method: str) -> float:
        """Aggregate individual dimension scores using specified method."""

        # Extract overall scores from each dimension
        scores = []
        score_weights = []

        for dimension, weight in weights.items():
            if dimension in dimension_scores:
                score = dimension_scores[dimension].get('overall_score', 0.0)

                # Handle special case for lift estimation
                if dimension == 'lift_estimation' and 'lift_multiplier' in dimension_scores[dimension]:
                    # Convert lift multiplier to 0-1 score
                    lift_multiplier = dimension_scores[dimension]['lift_multiplier']
                    score = min(1.0, (lift_multiplier - 1.0) / 2.0)  # Normalize 1-3 range to 0-1

                scores.append(score)
                score_weights.append(weight)

        if not scores:
            return 0.0

        scores = np.array(scores)
        score_weights = np.array(score_weights)

        # Normalize weights
        score_weights = score_weights / score_weights.sum()

        if scoring_method == 'weighted_harmonic_mean':
            return self._weighted_harmonic_mean(scores, score_weights)
        elif scoring_method == 'weighted_geometric_mean':
            return self._weighted_geometric_mean(scores, score_weights)
        elif scoring_method == 'weighted_arithmetic_mean':
            return self._weighted_arithmetic_mean(scores, score_weights)
        else:
            self.logger.logger.warning(f"Unknown scoring method: {scoring_method}, using weighted_harmonic_mean")
            return self._weighted_harmonic_mean(scores, score_weights)

    def _weighted_harmonic_mean(self, scores: np.ndarray, weights: np.ndarray) -> float:
        """Calculate weighted harmonic mean (penalizes low scores)."""
        # Add small epsilon to avoid division by zero
        epsilon = 1e-8
        scores_safe = np.maximum(scores, epsilon)

        return 1.0 / np.sum(weights / scores_safe)

    def _weighted_geometric_mean(self, scores: np.ndarray, weights: np.ndarray) -> float:
        """Calculate weighted geometric mean (balanced approach)."""
        # Add small epsilon to avoid log(0)
        epsilon = 1e-8
        scores_safe = np.maximum(scores, epsilon)

        return np.exp(np.sum(weights * np.log(scores_safe)))

    def _weighted_arithmetic_mean(self, scores: np.ndarray, weights: np.ndarray) -> float:
        """Calculate weighted arithmetic mean (standard average)."""
        return np.sum(weights * scores)

    def _assess_score_quality(self, dimension_scores: Dict[str, Dict[str, Any]],
                            segment_data: pd.DataFrame) -> Dict[str, Any]:
        """Assess the quality and reliability of the scores."""

        # Calculate average confidence across dimensions
        confidences = []
        for dimension_result in dimension_scores.values():
            if 'confidence_level' in dimension_result:
                confidences.append(dimension_result['confidence_level'])

        avg_confidence = np.mean(confidences) if confidences else 0.0

        # Assess score consistency (low variance is good)
        scores = [result.get('overall_score', 0.0) for result in dimension_scores.values()]
        score_variance = np.var(scores) if len(scores) > 1 else 0.0

        # Assess data completeness
        data_completeness = self._assess_data_quality(segment_data)['completeness_score']

        return {
            'confidence_level': avg_confidence,
            'score_consistency': 1.0 - min(1.0, score_variance),  # Higher is better
            'data_completeness': data_completeness,
            'overall_quality': (avg_confidence + (1.0 - min(1.0, score_variance)) + data_completeness) / 3
        }

    def _assess_data_quality(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Assess data quality for scoring reliability."""
        if data.empty:
            return {'completeness_score': 0.0, 'quality_tier': 'No Data'}

        required_fields = ['avg_order_value', 'engagement_score', 'total_orders', 'cart_value']
        present_fields = sum(1 for field in required_fields if field in data.columns)
        completeness_score = present_fields / len(required_fields)

        # Check for missing values in present fields
        if present_fields > 0:
            present_columns = [field for field in required_fields if field in data.columns]
            missing_rate = data[present_columns].isnull().sum().sum() / (len(data) * len(present_columns))
            completeness_score *= (1 - missing_rate)

        quality_tier = 'Excellent' if completeness_score >= 0.9 else \
                      'Good' if completeness_score >= 0.7 else \
                      'Fair' if completeness_score >= 0.5 else 'Poor'

        return {
            'completeness_score': completeness_score,
            'quality_tier': quality_tier,
            'sample_size': len(data)
        }

    def _generate_score_insights(self, dimension_scores: Dict[str, Dict[str, Any]],
                               overall_score: float, weights: Dict[str, float]) -> List[str]:
        """Generate insights about the scoring results."""
        insights = []

        # Overall performance insight
        if overall_score >= 0.8:
            insights.append("Excellent overall performance - this segment shows strong potential across all dimensions")
        elif overall_score >= 0.6:
            insights.append("Good performance with optimization opportunities in specific dimensions")
        elif overall_score >= 0.4:
            insights.append("Average performance - requires targeted improvements")
        else:
            insights.append("Below average performance - consider lower priority or different targeting strategy")

        # Dimension-specific insights
        for dimension, result in dimension_scores.items():
            score = result.get('overall_score', 0.0)

            if dimension == 'conversion_potential':
                if score >= 0.7:
                    insights.append("High conversion potential - prioritize engagement-focused campaigns")
                elif score <= 0.3:
                    insights.append("Low conversion potential - focus on awareness and consideration building")

            elif dimension == 'profitability':
                if score >= 0.7:
                    insights.append("High profitability segment - suitable for premium offerings")
                elif score <= 0.3:
                    insights.append("Cost-sensitive segment - focus on value propositions and efficiency")

        # Weight-based insights
        dominant_dimension = max(weights.items(), key=lambda x: x[1])
        insights.append(f"Strategy weighted toward {dominant_dimension[0].replace('_', ' ')} ({dominant_dimension[1]:.1%})")

        return insights

    def _calculate_rankings(self, segment_scores: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Calculate detailed rankings and performance metrics."""
        rankings = []

        for i, segment in enumerate(segment_scores):
            rank_data = {
                'rank': i + 1,
                'segment_name': segment['segment_name'],
                'overall_score': segment['overall_score'],
                'score_tier': self._get_score_tier(segment['overall_score']),
                'relative_performance': segment['overall_score'] / segment_scores[0]['overall_score'] if segment_scores[0]['overall_score'] > 0 else 0,
                'dimension_breakdown': {
                    dim: result.get('overall_score', 0.0)
                    for dim, result in segment['dimension_scores'].items()
                }
            }
            rankings.append(rank_data)

        return rankings

    def _analyze_performance_distribution(self, segment_scores: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze the distribution of performance across segments."""
        if not segment_scores:
            return {}

        scores = [s['overall_score'] for s in segment_scores]

        return {
            'mean_score': np.mean(scores),
            'median_score': np.median(scores),
            'std_score': np.std(scores),
            'min_score': min(scores),
            'max_score': max(scores),
            'score_range': max(scores) - min(scores),
            'performance_tiers': {
                'excellent': sum(1 for s in scores if s >= 0.8),
                'good': sum(1 for s in scores if 0.6 <= s < 0.8),
                'average': sum(1 for s in scores if 0.4 <= s < 0.6),
                'below_average': sum(1 for s in scores if s < 0.4)
            }
        }

    def _generate_comparative_insights(self, segment_scores: List[Dict[str, Any]]) -> List[str]:
        """Generate insights from comparative analysis."""
        insights = []

        if not segment_scores:
            return insights

        scores = [s['overall_score'] for s in segment_scores]
        top_score = scores[0] if scores else 0
        bottom_score = scores[-1] if scores else 0

        # Performance gap analysis
        performance_gap = top_score - bottom_score
        if performance_gap > 0.5:
            insights.append("Significant performance gap between top and bottom segments - consider resource reallocation")
        elif performance_gap < 0.2:
            insights.append("Segments show similar performance - opportunity for standardized strategies")

        # Top performer analysis
        if segment_scores:
            top_segment = segment_scores[0]
            insights.append(f"'{top_segment['segment_name']}' leads with {top_score:.2f} score")

        return insights

    def _generate_weight_candidates(self, business_objectives: Dict[str, float]) -> List[Dict[str, float]]:
        """Generate candidate weight combinations based on business objectives."""
        candidates = []

        # Base combination (equal weights)
        candidates.append({
            'conversion_potential': 0.33,
            'profitability': 0.33,
            'lift_estimation': 0.34
        })

        # Revenue-focused combination
        if business_objectives.get('revenue_focus', 0) > 0.5:
            candidates.append({
                'conversion_potential': 0.25,
                'profitability': 0.50,
                'lift_estimation': 0.25
            })

        # Conversion-focused combination
        if business_objectives.get('conversion_focus', 0) > 0.5:
            candidates.append({
                'conversion_potential': 0.50,
                'profitability': 0.25,
                'lift_estimation': 0.25
            })

        # Growth-focused combination
        if business_objectives.get('growth_focus', 0) > 0.5:
            candidates.append({
                'conversion_potential': 0.35,
                'profitability': 0.30,
                'lift_estimation': 0.35
            })

        return candidates

    def _baseline_performance(self, segments_data: List[Tuple[str, pd.DataFrame]],
                            baseline_metrics: Optional[Dict[str, float]]) -> float:
        """Calculate baseline performance using default weights."""
        total_performance = 0
        total_weight = 0

        for segment_name, segment_data in segments_data:
            score_result = self.calculate_overall_score(segment_data, baseline_metrics=baseline_metrics)
            segment_weight = len(segment_data)
            total_performance += score_result['overall_score'] * segment_weight
            total_weight += segment_weight

        return total_performance / total_weight if total_weight > 0 else 0.0

    def _generate_weight_recommendations(self, optimized_weights: Dict[str, float],
                                       business_objectives: Dict[str, float]) -> List[str]:
        """Generate recommendations based on optimized weights."""
        recommendations = []

        # Analyze weight distribution
        max_weight_dim = max(optimized_weights.items(), key=lambda x: x[1])
        recommendations.append(f"Focus strategy on {max_weight_dim[0].replace('_', ' ')} (weight: {max_weight_dim[1]:.1%})")

        # Business objective alignment
        if business_objectives.get('revenue_focus', 0) > 0.5 and optimized_weights.get('profitability', 0) < 0.4:
            recommendations.append("Consider increasing profitability weight to align with revenue objectives")

        return recommendations

    def _validate_weights(self, weights: Dict[str, float]) -> None:
        """Validate weight configuration."""
        if not weights:
            raise ValueError("Weights cannot be empty")

        weight_sum = sum(weights.values())
        if abs(weight_sum - 1.0) > 0.01:
            warnings.warn(f"Weights sum to {weight_sum:.3f}, not 1.0. Normalizing...")

        for dimension, weight in weights.items():
            if weight < 0:
                raise ValueError(f"Weight for {dimension} cannot be negative: {weight}")

    def _get_score_tier(self, score: float) -> str:
        """Get performance tier for a score."""
        if score >= 0.8:
            return 'Excellent'
        elif score >= 0.6:
            return 'Good'
        elif score >= 0.4:
            return 'Average'
        else:
            return 'Below Average'

    def _empty_aggregation_result(self) -> Dict[str, Any]:
        """Return empty aggregation result."""
        return {
            'overall_score': 0.0,
            'dimension_scores': {},
            'weights_applied': {},
            'scoring_method': 'N/A',
            'score_quality': {'confidence_level': 0.0, 'overall_quality': 0.0},
            'insights': ['No data available for scoring'],
            'segment_metadata': {'size': 0, 'data_quality': {'completeness_score': 0.0, 'quality_tier': 'No Data'}}
        }