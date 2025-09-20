"""
Dimension Scorer Module
Implements multi-dimensional scoring for conversion potential, profitability, and lift estimation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
import math

from ..core.config import Config
from ..core.logging_config import get_logger


class DimensionScorer:
    """Multi-dimensional scorer for audience segments."""

    def __init__(self, config: Config):
        """
        Initialize dimension scorer.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

        # Load scoring configurations
        self.scoring_config = config.scoring_config
        self.conversion_weights = self.scoring_config.get('conversion_potential', {})
        self.profitability_weights = self.scoring_config.get('profitability', {})
        self.lift_config = self.scoring_config.get('lift_estimation', {})

    def score_conversion_potential(self, segment_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Score conversion potential based on engagement, recency, and behavioral factors.

        Args:
            segment_data: DataFrame containing segment user data

        Returns:
            Conversion potential scoring results
        """
        self.logger.logger.info(f"Scoring conversion potential for {len(segment_data)} users")

        if segment_data.empty:
            return self._empty_score_result('conversion_potential')

        # Component 1: Engagement Score (0-1)
        engagement_score = self._score_engagement(segment_data)

        # Component 2: Recency Score (0-1)
        recency_score = self._score_recency(segment_data)

        # Component 3: Purchase Propensity (0-1)
        propensity_score = self._score_purchase_propensity(segment_data)

        # Component 4: Channel Responsiveness (0-1)
        channel_score = self._score_channel_responsiveness(segment_data)

        # Weighted combination
        weights = self.conversion_weights.get('component_weights', {
            'engagement': 0.35,
            'recency': 0.25,
            'propensity': 0.25,
            'channel': 0.15
        })

        conversion_potential = (
            engagement_score * weights['engagement'] +
            recency_score * weights['recency'] +
            propensity_score * weights['propensity'] +
            channel_score * weights['channel']
        )

        # Apply diminishing returns curve
        conversion_potential = self._apply_conversion_curve(conversion_potential)

        return {
            'overall_score': conversion_potential,
            'components': {
                'engagement_score': engagement_score,
                'recency_score': recency_score,
                'propensity_score': propensity_score,
                'channel_score': channel_score
            },
            'weights_applied': weights,
            'score_distribution': self._get_score_distribution(segment_data, conversion_potential),
            'confidence_level': self._calculate_confidence(segment_data)
        }

    def score_profitability(self, segment_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Score profitability based on AOV, CLV, margin factors, and cost considerations.

        Args:
            segment_data: DataFrame containing segment user data

        Returns:
            Profitability scoring results
        """
        self.logger.logger.info(f"Scoring profitability for {len(segment_data)} users")

        if segment_data.empty:
            return self._empty_score_result('profitability')

        # Component 1: Revenue Potential (0-1)
        revenue_score = self._score_revenue_potential(segment_data)

        # Component 2: Margin Quality (0-1)
        margin_score = self._score_margin_quality(segment_data)

        # Component 3: Customer Lifetime Value (0-1)
        clv_score = self._score_clv_potential(segment_data)

        # Component 4: Cost Efficiency (0-1)
        cost_score = self._score_cost_efficiency(segment_data)

        # Weighted combination
        weights = self.profitability_weights.get('component_weights', {
            'revenue': 0.30,
            'margin': 0.25,
            'clv': 0.30,
            'cost': 0.15
        })

        profitability_score = (
            revenue_score * weights['revenue'] +
            margin_score * weights['margin'] +
            clv_score * weights['clv'] +
            cost_score * weights['cost']
        )

        # Apply profitability curve
        profitability_score = self._apply_profitability_curve(profitability_score)

        return {
            'overall_score': profitability_score,
            'components': {
                'revenue_score': revenue_score,
                'margin_score': margin_score,
                'clv_score': clv_score,
                'cost_score': cost_score
            },
            'weights_applied': weights,
            'score_distribution': self._get_score_distribution(segment_data, profitability_score),
            'confidence_level': self._calculate_confidence(segment_data)
        }

    def estimate_lift_potential(self, segment_data: pd.DataFrame, baseline_metrics: Dict[str, float]) -> Dict[str, Any]:
        """
        Estimate potential lift from targeted campaigns.

        Args:
            segment_data: DataFrame containing segment user data
            baseline_metrics: Baseline conversion and revenue metrics

        Returns:
            Lift estimation results
        """
        self.logger.logger.info(f"Estimating lift potential for {len(segment_data)} users")

        if segment_data.empty:
            return self._empty_score_result('lift_estimation')

        # Base conversion and revenue rates
        baseline_conversion = baseline_metrics.get('conversion_rate', 0.02)
        baseline_revenue_per_user = baseline_metrics.get('revenue_per_user', 100.0)

        # Segment characteristics that influence lift
        engagement_lift = self._calculate_engagement_lift(segment_data)
        value_lift = self._calculate_value_lift(segment_data)
        responsiveness_lift = self._calculate_responsiveness_lift(segment_data)

        # Combined lift multiplier
        lift_multiplier = (engagement_lift + value_lift + responsiveness_lift) / 3

        # Apply lift bounds and curves
        max_lift = self.lift_config.get('max_lift_multiplier', 3.0)
        min_lift = self.lift_config.get('min_lift_multiplier', 1.0)

        bounded_lift = np.clip(lift_multiplier, min_lift, max_lift)

        # Estimated metrics with lift
        estimated_conversion = baseline_conversion * bounded_lift
        estimated_revenue_per_user = baseline_revenue_per_user * bounded_lift

        return {
            'lift_multiplier': bounded_lift,
            'estimated_conversion_rate': estimated_conversion,
            'estimated_revenue_per_user': estimated_revenue_per_user,
            'baseline_comparison': {
                'conversion_lift_percent': (bounded_lift - 1) * 100,
                'revenue_lift_percent': (bounded_lift - 1) * 100
            },
            'lift_components': {
                'engagement_lift': engagement_lift,
                'value_lift': value_lift,
                'responsiveness_lift': responsiveness_lift
            },
            'confidence_level': self._calculate_confidence(segment_data),
            'sample_size': len(segment_data)
        }

    def _score_engagement(self, data: pd.DataFrame) -> float:
        """Score engagement based on multiple engagement signals."""
        if 'engagement_score' not in data.columns:
            return 0.5  # Default neutral score

        # Normalize engagement score
        engagement = data['engagement_score'].fillna(0.3)
        mean_engagement = engagement.mean()

        # Apply engagement curve (rewards high engagement more)
        return min(1.0, mean_engagement ** 0.8)

    def _score_recency(self, data: pd.DataFrame) -> float:
        """Score recency based on cart abandonment date and site visits."""
        if 'cart_abandoned_date' not in data.columns:
            return 0.5

        # Calculate days since abandonment
        today = datetime.now()
        data_copy = data.copy()
        data_copy['cart_abandoned_date'] = pd.to_datetime(data_copy['cart_abandoned_date'])
        data_copy['days_since_abandonment'] = (today - data_copy['cart_abandoned_date']).dt.days

        mean_days = data_copy['days_since_abandonment'].mean()

        # Recency decay curve (fresher abandonment = higher score)
        recency_score = math.exp(-mean_days / 30)  # 30-day half-life

        # Boost for recent site visits
        if 'site_visits_30d' in data.columns:
            visit_boost = min(0.3, data['site_visits_30d'].mean() / 10)
            recency_score = min(1.0, recency_score + visit_boost)

        return recency_score

    def _score_purchase_propensity(self, data: pd.DataFrame) -> float:
        """Score purchase propensity based on historical behavior."""
        propensity = 0.5  # Base score

        # Factor 1: Historical order frequency
        if 'total_orders' in data.columns:
            order_factor = min(0.4, data['total_orders'].mean() / 10)
            propensity += order_factor

        # Factor 2: Abandonment rate (lower = better)
        if 'cart_abandonment_rate' in data.columns:
            abandonment_penalty = data['cart_abandonment_rate'].mean() * 0.3
            propensity -= abandonment_penalty

        # Factor 3: Cart value relative to AOV
        if 'cart_value' in data.columns and 'avg_order_value' in data.columns:
            value_ratio = data['cart_value'].mean() / (data['avg_order_value'].mean() + 1)
            value_factor = min(0.2, value_ratio * 0.2)
            propensity += value_factor

        return np.clip(propensity, 0.0, 1.0)

    def _score_channel_responsiveness(self, data: pd.DataFrame) -> float:
        """Score channel responsiveness based on email and communication preferences."""
        if 'email_open_rate' not in data.columns:
            return 0.5

        email_score = data['email_open_rate'].fillna(0.2).mean()

        # Apply responsiveness curve
        return min(1.0, email_score ** 0.7)

    def _score_revenue_potential(self, data: pd.DataFrame) -> float:
        """Score revenue potential based on AOV and cart value."""
        if 'avg_order_value' not in data.columns:
            return 0.5

        aov = data['avg_order_value'].mean()

        # Normalize against typical AOV ranges
        max_aov = self.profitability_weights.get('max_aov_threshold', 5000)
        normalized_aov = min(1.0, aov / max_aov)

        # Apply revenue curve (diminishing returns)
        return normalized_aov ** 0.8

    def _score_margin_quality(self, data: pd.DataFrame) -> float:
        """Score margin quality based on product categories and profitability."""
        if 'profitability_score' not in data.columns:
            return 0.5

        margin_score = data['profitability_score'].fillna(0.4).mean()

        # Category-based margin adjustments
        if 'preferred_category' in data.columns:
            high_margin_categories = ['Electronics', 'Home & Garden', 'Beauty']
            category_counts = data['preferred_category'].value_counts()
            high_margin_ratio = sum(category_counts.get(cat, 0) for cat in high_margin_categories) / len(data)
            margin_score += high_margin_ratio * 0.1

        return min(1.0, margin_score)

    def _score_clv_potential(self, data: pd.DataFrame) -> float:
        """Score Customer Lifetime Value potential."""
        if 'customer_lifetime_value' not in data.columns:
            return 0.5

        clv = data['customer_lifetime_value'].mean()

        # Normalize against CLV benchmarks
        max_clv = self.profitability_weights.get('max_clv_threshold', 10000)
        normalized_clv = min(1.0, clv / max_clv)

        return normalized_clv ** 0.75

    def _score_cost_efficiency(self, data: pd.DataFrame) -> float:
        """Score cost efficiency based on acquisition channel and engagement."""
        base_efficiency = 0.6

        # Factor in acquisition channel efficiency
        if 'acquisition_channel' in data.columns:
            efficient_channels = ['Organic Search', 'Direct', 'Referral']
            channel_counts = data['acquisition_channel'].value_counts()
            efficient_ratio = sum(channel_counts.get(ch, 0) for ch in efficient_channels) / len(data)
            base_efficiency += efficient_ratio * 0.3

        # Factor in engagement (high engagement = lower cost to convert)
        if 'engagement_score' in data.columns:
            engagement_boost = data['engagement_score'].mean() * 0.2
            base_efficiency += engagement_boost

        return min(1.0, base_efficiency)

    def _calculate_engagement_lift(self, data: pd.DataFrame) -> float:
        """Calculate lift multiplier based on engagement levels."""
        if 'engagement_score' not in data.columns:
            return 1.0

        engagement = data['engagement_score'].mean()

        # High engagement = higher lift potential
        return 1.0 + (engagement - 0.5) * 2  # Range: 0.0 to 2.0 lift

    def _calculate_value_lift(self, data: pd.DataFrame) -> float:
        """Calculate lift multiplier based on value characteristics."""
        if 'avg_order_value' not in data.columns:
            return 1.0

        aov = data['avg_order_value'].mean()

        # Normalize and apply lift curve
        normalized_aov = min(1.0, aov / 3000)  # $3000 as high-value threshold
        return 1.0 + normalized_aov  # Range: 1.0 to 2.0 lift

    def _calculate_responsiveness_lift(self, data: pd.DataFrame) -> float:
        """Calculate lift multiplier based on channel responsiveness."""
        if 'email_open_rate' not in data.columns:
            return 1.0

        open_rate = data['email_open_rate'].mean()

        # High open rate = higher responsiveness to campaigns
        return 1.0 + open_rate  # Range: 1.0 to 2.0 lift

    def _apply_conversion_curve(self, score: float) -> float:
        """Apply diminishing returns curve to conversion potential."""
        # S-curve that rewards mid-to-high scores
        return 1 / (1 + math.exp(-6 * (score - 0.5)))

    def _apply_profitability_curve(self, score: float) -> float:
        """Apply profitability curve with stronger emphasis on high scores."""
        # Power curve that emphasizes high profitability
        return score ** 0.8

    def _get_score_distribution(self, data: pd.DataFrame, score: float) -> Dict[str, float]:
        """Get statistical distribution of scores."""
        return {
            'mean': score,
            'segment_size': len(data),
            'score_tier': self._get_score_tier(score)
        }

    def _get_score_tier(self, score: float) -> str:
        """Classify score into performance tiers."""
        if score >= 0.8:
            return 'Excellent'
        elif score >= 0.6:
            return 'Good'
        elif score >= 0.4:
            return 'Average'
        else:
            return 'Below Average'

    def _calculate_confidence(self, data: pd.DataFrame) -> float:
        """Calculate confidence level based on sample size and data quality."""
        sample_size = len(data)

        # Base confidence on sample size
        if sample_size >= 1000:
            base_confidence = 0.95
        elif sample_size >= 500:
            base_confidence = 0.85
        elif sample_size >= 100:
            base_confidence = 0.75
        else:
            base_confidence = 0.60

        # Adjust for data completeness
        required_fields = ['avg_order_value', 'engagement_score', 'total_orders']
        present_fields = sum(1 for field in required_fields if field in data.columns)
        completeness_factor = present_fields / len(required_fields)

        return base_confidence * completeness_factor

    def _empty_score_result(self, score_type: str) -> Dict[str, Any]:
        """Return empty/default scoring result."""
        return {
            'overall_score': 0.0,
            'components': {},
            'weights_applied': {},
            'score_distribution': {'mean': 0.0, 'segment_size': 0, 'score_tier': 'No Data'},
            'confidence_level': 0.0,
            'error': f'No data available for {score_type} scoring'
        }