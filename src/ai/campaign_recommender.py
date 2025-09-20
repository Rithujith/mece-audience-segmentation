"""
Campaign Recommender Module
Generates targeted campaign recommendations based on segment characteristics and scores.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
import json

from ..core.config import Config
from ..core.logging_config import get_logger


class CampaignRecommender:
    """Generates intelligent campaign recommendations for audience segments."""

    def __init__(self, config: Config):
        """
        Initialize campaign recommender.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

        # Load campaign templates and strategies
        self.campaign_config = config.campaign_config if hasattr(config, 'campaign_config') else {}
        self.default_strategies = self._load_default_strategies()
        self.channel_effectiveness = self._load_channel_effectiveness()

    def generate_recommendations(self, segments_with_scores: List[Dict[str, Any]],
                               budget_allocation: Optional[Dict[str, float]] = None,
                               campaign_objectives: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Generate comprehensive campaign recommendations for segments.

        Args:
            segments_with_scores: List of segments with scoring data
            budget_allocation: Optional budget distribution preferences
            campaign_objectives: Optional campaign objective weights

        Returns:
            Comprehensive campaign recommendations
        """
        self.logger.logger.info(f"Generating campaign recommendations for {len(segments_with_scores)} segments")

        recommendations = {
            'segment_recommendations': [],
            'budget_allocation': {},
            'channel_mix': {},
            'timing_recommendations': {},
            'overall_strategy': {},
            'expected_outcomes': {}
        }

        # Generate recommendations for each segment
        for segment in segments_with_scores:
            segment_rec = self._generate_segment_recommendation(segment, campaign_objectives)
            recommendations['segment_recommendations'].append(segment_rec)

        # Optimize budget allocation across segments
        if budget_allocation:
            recommendations['budget_allocation'] = self._optimize_budget_allocation(
                recommendations['segment_recommendations'], budget_allocation
            )

        # Generate channel mix recommendations
        recommendations['channel_mix'] = self._recommend_channel_mix(
            recommendations['segment_recommendations']
        )

        # Generate timing recommendations
        recommendations['timing_recommendations'] = self._recommend_timing_strategy(
            recommendations['segment_recommendations']
        )

        # Generate overall strategy
        recommendations['overall_strategy'] = self._generate_overall_strategy(
            recommendations['segment_recommendations'], campaign_objectives
        )

        # Calculate expected outcomes
        recommendations['expected_outcomes'] = self._calculate_expected_outcomes(
            recommendations['segment_recommendations']
        )

        return recommendations

    def _generate_segment_recommendation(self, segment: Dict[str, Any],
                                       campaign_objectives: Optional[Dict[str, float]]) -> Dict[str, Any]:
        """Generate detailed recommendation for a single segment."""

        segment_name = segment.get('name', 'Unknown Segment')
        segment_size = len(segment.get('user_ids', []))
        scores = segment.get('scores', {})

        # Extract key scores
        overall_score = scores.get('overall_score', 0.0)
        conversion_potential = scores.get('dimension_scores', {}).get('conversion_potential', {}).get('overall_score', 0.0)
        profitability = scores.get('dimension_scores', {}).get('profitability', {}).get('overall_score', 0.0)
        lift_estimation = scores.get('dimension_scores', {}).get('lift_estimation', {}).get('lift_multiplier', 1.0)

        # Determine segment tier
        segment_tier = self._classify_segment_tier(overall_score, segment_size)

        # Generate strategy recommendations
        strategy = self._recommend_strategy(segment_tier, scores, campaign_objectives)

        # Generate channel recommendations
        channels = self._recommend_channels(scores, segment_tier)

        # Generate messaging recommendations
        messaging = self._recommend_messaging(segment, scores)

        # Generate offer recommendations
        offers = self._recommend_offers(scores, segment_tier)

        # Generate timeline recommendations
        timeline = self._recommend_timeline(scores, segment_tier)

        # Calculate expected performance
        expected_performance = self._calculate_expected_performance(scores, segment_size)

        return {
            'segment_name': segment_name,
            'segment_size': segment_size,
            'segment_tier': segment_tier,
            'overall_score': overall_score,
            'priority_level': self._calculate_priority(overall_score, segment_size),
            'strategy': strategy,
            'channels': channels,
            'messaging': messaging,
            'offers': offers,
            'timeline': timeline,
            'expected_performance': expected_performance,
            'investment_recommendation': self._recommend_investment_level(segment_tier, scores)
        }

    def _classify_segment_tier(self, overall_score: float, segment_size: int) -> str:
        """Classify segment into performance and size tier."""

        # Performance classification
        if overall_score >= 0.8:
            performance = 'high'
        elif overall_score >= 0.6:
            performance = 'medium'
        else:
            performance = 'low'

        # Size classification
        if segment_size >= 5000:
            size = 'large'
        elif segment_size >= 1000:
            size = 'medium'
        else:
            size = 'small'

        return f"{performance}_{size}"

    def _recommend_strategy(self, segment_tier: str, scores: Dict[str, Any],
                          campaign_objectives: Optional[Dict[str, float]]) -> Dict[str, Any]:
        """Recommend campaign strategy based on segment characteristics."""

        tier_strategies = {
            'high_large': {
                'primary_strategy': 'Premium Personalization',
                'approach': 'High-touch, personalized campaigns with premium offerings',
                'focus': 'Revenue maximization and loyalty building',
                'tactics': ['VIP treatment', 'Exclusive offers', 'Personal account management']
            },
            'high_medium': {
                'primary_strategy': 'Targeted Engagement',
                'approach': 'Focused campaigns with personalized content',
                'focus': 'Conversion optimization and value expansion',
                'tactics': ['Behavior-triggered emails', 'Dynamic content', 'Retargeting ads']
            },
            'high_small': {
                'primary_strategy': 'Intensive Cultivation',
                'approach': 'High-investment, niche targeting',
                'focus': 'Deep engagement and conversion',
                'tactics': ['Manual outreach', 'Custom offers', 'Phone campaigns']
            },
            'medium_large': {
                'primary_strategy': 'Scalable Automation',
                'approach': 'Automated campaigns with segment-specific content',
                'focus': 'Efficiency at scale',
                'tactics': ['Email sequences', 'Programmatic ads', 'A/B testing']
            },
            'medium_medium': {
                'primary_strategy': 'Balanced Approach',
                'approach': 'Mix of automated and manual touchpoints',
                'focus': 'Cost-effective conversion',
                'tactics': ['Drip campaigns', 'Social media ads', 'Content marketing']
            },
            'medium_small': {
                'primary_strategy': 'Focused Testing',
                'approach': 'Test strategies before broader rollout',
                'focus': 'Learning and optimization',
                'tactics': ['A/B testing', 'Small-scale pilots', 'Feedback collection']
            },
            'low_large': {
                'primary_strategy': 'Mass Re-engagement',
                'approach': 'Broad-based, cost-effective campaigns',
                'focus': 'Awareness and consideration',
                'tactics': ['Newsletter inclusion', 'General promotions', 'Brand content']
            },
            'low_medium': {
                'primary_strategy': 'Selective Engagement',
                'approach': 'Careful resource allocation',
                'focus': 'Cost management with opportunity identification',
                'tactics': ['Quarterly touchpoints', 'Value-driven content', 'Referral programs']
            },
            'low_small': {
                'primary_strategy': 'Minimal Investment',
                'approach': 'Low-cost, automated touchpoints only',
                'focus': 'Cost minimization',
                'tactics': ['Automated newsletters', 'Social media presence', 'Organic content']
            }
        }

        base_strategy = tier_strategies.get(segment_tier, tier_strategies['medium_medium'])

        # Adjust strategy based on campaign objectives
        if campaign_objectives:
            if campaign_objectives.get('revenue_focus', 0) > 0.7:
                base_strategy['focus'] = 'Revenue maximization and upselling'
                base_strategy['tactics'].append('Premium product promotion')
            elif campaign_objectives.get('conversion_focus', 0) > 0.7:
                base_strategy['focus'] = 'Conversion rate optimization'
                base_strategy['tactics'].append('Urgency-driven messaging')

        return base_strategy

    def _recommend_channels(self, scores: Dict[str, Any], segment_tier: str) -> Dict[str, Any]:
        """Recommend optimal marketing channels."""

        # Base channel recommendations by tier
        tier_channels = {
            'high_large': ['email', 'direct_mail', 'phone', 'social_media', 'display_ads'],
            'high_medium': ['email', 'phone', 'social_media', 'retargeting'],
            'high_small': ['email', 'phone', 'direct_mail'],
            'medium_large': ['email', 'social_media', 'display_ads', 'search_ads'],
            'medium_medium': ['email', 'social_media', 'content_marketing'],
            'medium_small': ['email', 'social_media'],
            'low_large': ['email', 'social_media', 'content_marketing'],
            'low_medium': ['email', 'social_media'],
            'low_small': ['email']
        }

        recommended_channels = tier_channels.get(segment_tier, ['email'])

        # Adjust based on engagement scores
        dimension_scores = scores.get('dimension_scores', {})
        conversion_potential = dimension_scores.get('conversion_potential', {})

        email_responsiveness = 0.5  # Default
        if 'components' in conversion_potential:
            email_responsiveness = conversion_potential['components'].get('channel_score', 0.5)

        # Channel-specific recommendations
        channel_details = {}
        for channel in recommended_channels:
            if channel == 'email':
                channel_details['email'] = {
                    'priority': 'high' if email_responsiveness > 0.6 else 'medium',
                    'frequency': self._recommend_email_frequency(email_responsiveness),
                    'personalization_level': 'high' if 'high' in segment_tier else 'medium'
                }
            elif channel == 'social_media':
                channel_details['social_media'] = {
                    'priority': 'medium',
                    'platforms': ['Facebook', 'Instagram'] if 'high' in segment_tier else ['Facebook'],
                    'content_type': 'premium' if 'high' in segment_tier else 'standard'
                }
            elif channel == 'phone':
                channel_details['phone'] = {
                    'priority': 'high',
                    'approach': 'personal',
                    'timing': 'strategic'
                }

        return {
            'recommended_channels': recommended_channels,
            'channel_details': channel_details,
            'channel_mix_strategy': self._recommend_channel_mix_strategy(segment_tier)
        }

    def _recommend_messaging(self, segment: Dict[str, Any], scores: Dict[str, Any]) -> Dict[str, Any]:
        """Recommend messaging strategy and content themes."""

        # Analyze segment characteristics for messaging
        rules = segment.get('rules', [])
        value_tier = self._extract_value_tier(rules)
        engagement_level = self._extract_engagement_level(rules)

        # Base messaging themes
        messaging_themes = []
        tone = 'professional'
        urgency_level = 'medium'

        # Value-based messaging
        if value_tier == 'high':
            messaging_themes.extend(['premium_experience', 'exclusive_access', 'quality_focus'])
            tone = 'premium'
        elif value_tier == 'low':
            messaging_themes.extend(['value_savings', 'smart_shopping', 'budget_friendly'])
            tone = 'friendly'
        else:
            messaging_themes.extend(['quality_value', 'smart_choice', 'best_deal'])

        # Engagement-based messaging
        if engagement_level == 'high':
            messaging_themes.append('loyalty_appreciation')
            urgency_level = 'low'  # Don't pressure engaged users
        elif engagement_level == 'low':
            messaging_themes.extend(['re_engagement', 'comeback_offer'])
            urgency_level = 'high'

        # Performance-based adjustments
        overall_score = scores.get('overall_score', 0.0)
        if overall_score > 0.7:
            messaging_themes.append('conversion_focused')
            urgency_level = 'medium'

        return {
            'messaging_themes': messaging_themes,
            'tone': tone,
            'urgency_level': urgency_level,
            'personalization_variables': self._recommend_personalization_variables(segment),
            'content_recommendations': self._recommend_content_types(value_tier, engagement_level)
        }

    def _recommend_offers(self, scores: Dict[str, Any], segment_tier: str) -> Dict[str, Any]:
        """Recommend offers and incentives."""

        # Base offer strategy by tier
        tier_offers = {
            'high_large': {
                'offer_type': 'exclusive',
                'discount_range': '10-20%',
                'additional_perks': ['free_shipping', 'extended_returns', 'priority_support']
            },
            'high_medium': {
                'offer_type': 'targeted',
                'discount_range': '15-25%',
                'additional_perks': ['free_shipping', 'extended_returns']
            },
            'high_small': {
                'offer_type': 'custom',
                'discount_range': '20-30%',
                'additional_perks': ['personal_consultation', 'custom_bundle']
            },
            'medium_large': {
                'offer_type': 'standard',
                'discount_range': '15-25%',
                'additional_perks': ['free_shipping']
            },
            'medium_medium': {
                'offer_type': 'promotional',
                'discount_range': '20-30%',
                'additional_perks': ['bundle_deals']
            },
            'medium_small': {
                'offer_type': 'test',
                'discount_range': '15-25%',
                'additional_perks': ['limited_time']
            },
            'low_large': {
                'offer_type': 'broad',
                'discount_range': '10-20%',
                'additional_perks': ['seasonal_promotion']
            },
            'low_medium': {
                'offer_type': 'selective',
                'discount_range': '15-25%',
                'additional_perks': ['newsletter_exclusive']
            },
            'low_small': {
                'offer_type': 'minimal',
                'discount_range': '10-15%',
                'additional_perks': ['content_access']
            }
        }

        base_offers = tier_offers.get(segment_tier, tier_offers['medium_medium'])

        # Adjust based on profitability scores
        dimension_scores = scores.get('dimension_scores', {})
        profitability = dimension_scores.get('profitability', {}).get('overall_score', 0.5)

        if profitability < 0.4:
            # Lower discount for low profitability
            base_offers['discount_range'] = '5-15%'
            base_offers['additional_perks'] = ['content_access']

        return {
            **base_offers,
            'offer_timing': self._recommend_offer_timing(segment_tier),
            'offer_duration': self._recommend_offer_duration(segment_tier)
        }

    def _recommend_timeline(self, scores: Dict[str, Any], segment_tier: str) -> Dict[str, Any]:
        """Recommend campaign timeline and cadence."""

        # Base timeline by tier
        tier_timelines = {
            'high_large': {
                'campaign_duration': '8_weeks',
                'touchpoint_frequency': 'weekly',
                'phases': ['awareness', 'consideration', 'conversion', 'retention']
            },
            'high_medium': {
                'campaign_duration': '6_weeks',
                'touchpoint_frequency': 'bi_weekly',
                'phases': ['awareness', 'conversion', 'retention']
            },
            'high_small': {
                'campaign_duration': '4_weeks',
                'touchpoint_frequency': 'weekly',
                'phases': ['personalized_outreach', 'conversion']
            },
            'medium_large': {
                'campaign_duration': '6_weeks',
                'touchpoint_frequency': 'bi_weekly',
                'phases': ['awareness', 'conversion']
            },
            'medium_medium': {
                'campaign_duration': '4_weeks',
                'touchpoint_frequency': 'weekly',
                'phases': ['awareness', 'conversion']
            },
            'medium_small': {
                'campaign_duration': '3_weeks',
                'touchpoint_frequency': 'weekly',
                'phases': ['test', 'optimize']
            },
            'low_large': {
                'campaign_duration': '4_weeks',
                'touchpoint_frequency': 'monthly',
                'phases': ['awareness']
            },
            'low_medium': {
                'campaign_duration': '3_weeks',
                'touchpoint_frequency': 'bi_weekly',
                'phases': ['awareness']
            },
            'low_small': {
                'campaign_duration': '2_weeks',
                'touchpoint_frequency': 'single',
                'phases': ['minimal_touch']
            }
        }

        return tier_timelines.get(segment_tier, tier_timelines['medium_medium'])

    def _calculate_expected_performance(self, scores: Dict[str, Any], segment_size: int) -> Dict[str, Any]:
        """Calculate expected campaign performance metrics."""

        # Extract relevant scores
        overall_score = scores.get('overall_score', 0.0)
        dimension_scores = scores.get('dimension_scores', {})

        conversion_potential = dimension_scores.get('conversion_potential', {}).get('overall_score', 0.0)
        lift_multiplier = dimension_scores.get('lift_estimation', {}).get('lift_multiplier', 1.0)

        # Base performance assumptions
        base_open_rate = 0.20
        base_click_rate = 0.03
        base_conversion_rate = 0.02

        # Adjust based on scores
        expected_open_rate = base_open_rate * (1 + conversion_potential)
        expected_click_rate = base_click_rate * (1 + conversion_potential * 1.5)
        expected_conversion_rate = base_conversion_rate * lift_multiplier

        # Calculate volume metrics
        expected_opens = int(segment_size * expected_open_rate)
        expected_clicks = int(segment_size * expected_click_rate)
        expected_conversions = int(segment_size * expected_conversion_rate)

        return {
            'expected_open_rate': expected_open_rate,
            'expected_click_rate': expected_click_rate,
            'expected_conversion_rate': expected_conversion_rate,
            'expected_opens': expected_opens,
            'expected_clicks': expected_clicks,
            'expected_conversions': expected_conversions,
            'confidence_level': scores.get('score_quality', {}).get('confidence_level', 0.7)
        }

    def _recommend_investment_level(self, segment_tier: str, scores: Dict[str, Any]) -> Dict[str, Any]:
        """Recommend investment level and budget allocation."""

        # Investment levels by tier
        tier_investments = {
            'high_large': {'level': 'high', 'budget_multiplier': 1.5, 'resources': 'dedicated_team'},
            'high_medium': {'level': 'high', 'budget_multiplier': 1.3, 'resources': 'specialist_support'},
            'high_small': {'level': 'medium_high', 'budget_multiplier': 1.2, 'resources': 'focused_attention'},
            'medium_large': {'level': 'medium', 'budget_multiplier': 1.0, 'resources': 'standard_support'},
            'medium_medium': {'level': 'medium', 'budget_multiplier': 0.9, 'resources': 'standard_support'},
            'medium_small': {'level': 'medium_low', 'budget_multiplier': 0.8, 'resources': 'automated_tools'},
            'low_large': {'level': 'low', 'budget_multiplier': 0.6, 'resources': 'automated_tools'},
            'low_medium': {'level': 'low', 'budget_multiplier': 0.5, 'resources': 'minimal_support'},
            'low_small': {'level': 'minimal', 'budget_multiplier': 0.3, 'resources': 'automated_only'}
        }

        return tier_investments.get(segment_tier, tier_investments['medium_medium'])

    def _optimize_budget_allocation(self, segment_recommendations: List[Dict[str, Any]],
                                  budget_preferences: Dict[str, float]) -> Dict[str, Any]:
        """Optimize budget allocation across segments."""

        total_expected_conversions = sum(
            rec['expected_performance']['expected_conversions']
            for rec in segment_recommendations
        )

        allocation = {}
        for rec in segment_recommendations:
            segment_name = rec['segment_name']
            expected_conversions = rec['expected_performance']['expected_conversions']
            investment_multiplier = rec['investment_recommendation']['budget_multiplier']

            # Base allocation on expected conversions and investment level
            base_allocation = (expected_conversions / total_expected_conversions) if total_expected_conversions > 0 else 0
            adjusted_allocation = base_allocation * investment_multiplier

            allocation[segment_name] = {
                'percentage': adjusted_allocation,
                'rationale': f"Based on {expected_conversions} expected conversions with {investment_multiplier}x investment multiplier"
            }

        return allocation

    def _recommend_channel_mix(self, segment_recommendations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Recommend overall channel mix strategy."""

        # Aggregate channel usage across segments
        channel_usage = {}
        for rec in segment_recommendations:
            channels = rec['channels']['recommended_channels']
            segment_size = rec['segment_size']

            for channel in channels:
                if channel not in channel_usage:
                    channel_usage[channel] = 0
                channel_usage[channel] += segment_size

        # Calculate channel priorities
        total_audience = sum(channel_usage.values())
        channel_mix = {}

        for channel, audience in channel_usage.items():
            percentage = (audience / total_audience) * 100 if total_audience > 0 else 0
            channel_mix[channel] = {
                'audience_percentage': percentage,
                'priority': 'high' if percentage > 60 else 'medium' if percentage > 30 else 'low'
            }

        return channel_mix

    def _recommend_timing_strategy(self, segment_recommendations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Recommend overall timing and sequencing strategy."""

        # Analyze timing patterns across segments
        high_priority_segments = [
            rec for rec in segment_recommendations
            if rec['priority_level'] == 'high'
        ]

        medium_priority_segments = [
            rec for rec in segment_recommendations
            if rec['priority_level'] == 'medium'
        ]

        return {
            'phase_1_immediate': [rec['segment_name'] for rec in high_priority_segments],
            'phase_2_short_term': [rec['segment_name'] for rec in medium_priority_segments],
            'phase_3_long_term': [
                rec['segment_name'] for rec in segment_recommendations
                if rec['priority_level'] == 'low'
            ],
            'optimal_start_timing': 'immediate',
            'campaign_overlap_strategy': 'staggered_launch'
        }

    def _generate_overall_strategy(self, segment_recommendations: List[Dict[str, Any]],
                                 campaign_objectives: Optional[Dict[str, float]]) -> Dict[str, Any]:
        """Generate overall campaign strategy."""

        # Analyze segment distribution
        high_value_segments = sum(
            1 for rec in segment_recommendations
            if 'high' in rec['segment_tier']
        )

        total_segments = len(segment_recommendations)
        total_audience = sum(rec['segment_size'] for rec in segment_recommendations)

        # Determine overall approach
        if high_value_segments / total_segments > 0.5:
            overall_approach = 'premium_focus'
            strategic_theme = 'Quality over quantity with premium experiences'
        elif total_audience > 20000:
            overall_approach = 'scale_efficiency'
            strategic_theme = 'Efficient automation with targeted personalization'
        else:
            overall_approach = 'targeted_precision'
            strategic_theme = 'Focused, high-impact campaigns'

        return {
            'overall_approach': overall_approach,
            'strategic_theme': strategic_theme,
            'success_metrics': self._define_success_metrics(campaign_objectives),
            'risk_mitigation': self._identify_risks_and_mitigation(segment_recommendations)
        }

    def _calculate_expected_outcomes(self, segment_recommendations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate expected outcomes across all segments."""

        total_audience = sum(rec['segment_size'] for rec in segment_recommendations)
        total_expected_conversions = sum(
            rec['expected_performance']['expected_conversions']
            for rec in segment_recommendations
        )

        overall_conversion_rate = (total_expected_conversions / total_audience) if total_audience > 0 else 0

        return {
            'total_audience': total_audience,
            'total_expected_conversions': total_expected_conversions,
            'overall_conversion_rate': overall_conversion_rate,
            'high_priority_segments': len([
                rec for rec in segment_recommendations
                if rec['priority_level'] == 'high'
            ]),
            'campaign_complexity': self._assess_campaign_complexity(segment_recommendations)
        }

    # Helper methods for extracting characteristics and recommendations

    def _extract_value_tier(self, rules: List[str]) -> str:
        """Extract value tier from segment rules."""
        for rule in rules:
            if 'avg_order_value' in rule.lower():
                if any(term in rule.lower() for term in ['>', '>=', 'high']):
                    return 'high'
                elif any(term in rule.lower() for term in ['<', '<=', 'low']):
                    return 'low'
        return 'medium'

    def _extract_engagement_level(self, rules: List[str]) -> str:
        """Extract engagement level from segment rules."""
        for rule in rules:
            if 'engagement' in rule.lower():
                if any(term in rule.lower() for term in ['>', '>=', 'high']):
                    return 'high'
                elif any(term in rule.lower() for term in ['<', '<=', 'low']):
                    return 'low'
        return 'medium'

    def _calculate_priority(self, overall_score: float, segment_size: int) -> str:
        """Calculate segment priority level."""
        score_weight = overall_score * 0.7
        size_weight = min(1.0, segment_size / 5000) * 0.3
        priority_score = score_weight + size_weight

        if priority_score >= 0.7:
            return 'high'
        elif priority_score >= 0.5:
            return 'medium'
        else:
            return 'low'

    def _recommend_email_frequency(self, responsiveness: float) -> str:
        """Recommend email frequency based on responsiveness."""
        if responsiveness > 0.7:
            return 'weekly'
        elif responsiveness > 0.5:
            return 'bi_weekly'
        else:
            return 'monthly'

    def _recommend_channel_mix_strategy(self, segment_tier: str) -> str:
        """Recommend channel mix strategy."""
        if 'high' in segment_tier:
            return 'multi_channel_orchestrated'
        elif 'medium' in segment_tier:
            return 'dual_channel_coordinated'
        else:
            return 'single_channel_focused'

    def _recommend_personalization_variables(self, segment: Dict[str, Any]) -> List[str]:
        """Recommend personalization variables."""
        variables = ['first_name', 'cart_value']

        rules = segment.get('rules', [])
        if any('category' in rule.lower() for rule in rules):
            variables.append('preferred_category')
        if any('region' in rule.lower() for rule in rules):
            variables.append('location')

        return variables

    def _recommend_content_types(self, value_tier: str, engagement_level: str) -> List[str]:
        """Recommend content types."""
        content_types = ['product_showcase']

        if value_tier == 'high':
            content_types.extend(['expert_reviews', 'premium_features'])
        elif value_tier == 'low':
            content_types.extend(['value_comparisons', 'savings_calculator'])

        if engagement_level == 'high':
            content_types.append('user_generated_content')
        elif engagement_level == 'low':
            content_types.append('educational_content')

        return content_types

    def _recommend_offer_timing(self, segment_tier: str) -> str:
        """Recommend offer timing."""
        if 'high' in segment_tier:
            return 'immediate'
        elif 'medium' in segment_tier:
            return 'within_24_hours'
        else:
            return 'within_48_hours'

    def _recommend_offer_duration(self, segment_tier: str) -> str:
        """Recommend offer duration."""
        if 'high' in segment_tier:
            return '7_days'
        elif 'medium' in segment_tier:
            return '5_days'
        else:
            return '3_days'

    def _define_success_metrics(self, campaign_objectives: Optional[Dict[str, float]]) -> List[str]:
        """Define success metrics based on objectives."""
        metrics = ['conversion_rate', 'email_open_rate', 'click_through_rate']

        if campaign_objectives:
            if campaign_objectives.get('revenue_focus', 0) > 0.6:
                metrics.extend(['revenue_per_email', 'average_order_value'])
            if campaign_objectives.get('engagement_focus', 0) > 0.6:
                metrics.extend(['engagement_rate', 'time_on_site'])

        return metrics

    def _identify_risks_and_mitigation(self, segment_recommendations: List[Dict[str, Any]]) -> Dict[str, str]:
        """Identify risks and mitigation strategies."""
        risks = {}

        low_performing_segments = sum(
            1 for rec in segment_recommendations
            if rec['overall_score'] < 0.4
        )

        if low_performing_segments > len(segment_recommendations) * 0.5:
            risks['low_performance'] = 'Monitor closely and adjust messaging/offers quickly'

        high_investment_segments = sum(
            1 for rec in segment_recommendations
            if rec['investment_recommendation']['level'] in ['high', 'medium_high']
        )

        if high_investment_segments > 3:
            risks['budget_strain'] = 'Stagger campaign launches to manage resource allocation'

        return risks

    def _assess_campaign_complexity(self, segment_recommendations: List[Dict[str, Any]]) -> str:
        """Assess overall campaign complexity."""
        unique_channels = set()
        unique_strategies = set()

        for rec in segment_recommendations:
            unique_channels.update(rec['channels']['recommended_channels'])
            unique_strategies.add(rec['strategy']['primary_strategy'])

        if len(unique_channels) > 4 and len(unique_strategies) > 5:
            return 'high'
        elif len(unique_channels) > 2 or len(unique_strategies) > 3:
            return 'medium'
        else:
            return 'low'

    def _load_default_strategies(self) -> Dict[str, Any]:
        """Load default campaign strategies."""
        return {
            'retention_focused': {
                'objective': 'Retain existing customers',
                'channels': ['email', 'phone'],
                'messaging': 'loyalty_appreciation'
            },
            'acquisition_focused': {
                'objective': 'Acquire new customers',
                'channels': ['social_media', 'display_ads'],
                'messaging': 'value_proposition'
            }
        }

    def _load_channel_effectiveness(self) -> Dict[str, float]:
        """Load channel effectiveness data."""
        return {
            'email': 0.85,
            'social_media': 0.65,
            'display_ads': 0.45,
            'phone': 0.90,
            'direct_mail': 0.75
        }