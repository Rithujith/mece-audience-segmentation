"""
Strategy Exporter Module
Generates marketing-ready CSV/JSON files and comprehensive reports.
"""

import pandas as pd
import numpy as np
import json
import csv
from typing import Dict, List, Any, Optional
from datetime import datetime
import os
from pathlib import Path

from ..core.config import Config
from ..core.logging_config import get_logger


class StrategyExporter:
    """Exports segment strategies and recommendations in marketing-friendly formats."""

    def __init__(self, config: Config):
        """
        Initialize strategy exporter.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

        # Output configuration
        self.output_config = config.output_config if hasattr(config, 'output_config') else {}
        self.default_output_dir = self.output_config.get('default_directory', 'data/output')

    def export_strategy_csv(self, segments_with_scores: List[Dict[str, Any]],
                           campaign_recommendations: Dict[str, Any],
                           naming_results: Dict[str, Any],
                           output_path: str) -> str:
        """
        Export comprehensive strategy CSV matching README specification.

        Args:
            segments_with_scores: List of segments with scoring data
            campaign_recommendations: Campaign recommendations from CampaignRecommender
            naming_results: AI naming results
            output_path: Path for output CSV file

        Returns:
            Path to generated CSV file
        """
        self.logger.logger.info(f"Exporting strategy CSV to {output_path}")

        # Prepare strategy data
        strategy_data = []

        segment_recommendations = campaign_recommendations.get('segment_recommendations', [])
        segment_names = naming_results.get('segment_names', {})

        for segment_score, segment_rec in zip(segments_with_scores, segment_recommendations):
            segment_id = segment_score.get('name', 'Unknown')

            # Get AI-generated name or fallback
            marketing_name = segment_names.get(segment_id, segment_id)

            # Extract scores
            overall_score = segment_score.get('scores', {}).get('overall_score', 0.0)
            dimension_scores = segment_score.get('scores', {}).get('dimension_scores', {})

            conversion_potential = dimension_scores.get('conversion_potential', {}).get('overall_score', 0.0)
            profitability = dimension_scores.get('profitability', {}).get('overall_score', 0.0)
            lift_multiplier = dimension_scores.get('lift_estimation', {}).get('lift_multiplier', 1.0)

            # Extract segment characteristics
            segment_size = len(segment_score.get('user_ids', []))
            rules_applied = '; '.join(segment_score.get('rules', []))

            # Extract campaign recommendations
            strategy = segment_rec.get('strategy', {})
            channels = segment_rec.get('channels', {}).get('recommended_channels', [])
            messaging = segment_rec.get('messaging', {})
            offers = segment_rec.get('offers', {})
            expected_performance = segment_rec.get('expected_performance', {})

            # Build recommendations text
            recommendations = self._build_recommendations_text(segment_rec)

            # Create row data
            row_data = {
                'Segment Name': marketing_name,
                'Rules Applied': rules_applied,
                'Size': segment_size,
                'Conv Potential': round(conversion_potential, 3),
                'Profitability': round(profitability, 3),
                'Lift Estimate': round(lift_multiplier, 2),
                'Overall Score': round(overall_score, 3),
                'Priority Level': segment_rec.get('priority_level', 'medium').title(),
                'Primary Strategy': strategy.get('primary_strategy', 'Standard Approach'),
                'Recommended Channels': ', '.join(channels),
                'Messaging Theme': messaging.get('tone', 'professional').title(),
                'Offer Type': offers.get('offer_type', 'standard').title(),
                'Discount Range': offers.get('discount_range', '10-20%'),
                'Expected Conversion Rate': f"{expected_performance.get('expected_conversion_rate', 0.02):.1%}",
                'Expected Conversions': expected_performance.get('expected_conversions', 0),
                'Campaign Duration': segment_rec.get('timeline', {}).get('campaign_duration', '4_weeks').replace('_', ' ').title(),
                'Investment Level': segment_rec.get('investment_recommendation', {}).get('level', 'medium').replace('_', ' ').title(),
                'Recommendations': recommendations,
                'Confidence Level': f"{segment_score.get('scores', {}).get('score_quality', {}).get('confidence_level', 0.7):.1%}"
            }

            strategy_data.append(row_data)

        # Sort by overall score (descending)
        strategy_data.sort(key=lambda x: x['Overall Score'], reverse=True)

        # Create DataFrame and export
        df = pd.DataFrame(strategy_data)

        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Export to CSV
        df.to_csv(output_path, index=False, encoding='utf-8')

        # Add metadata as comments (if supported by reader)
        self._add_csv_metadata(output_path, campaign_recommendations)

        self.logger.logger.info(f"Strategy CSV exported successfully: {len(strategy_data)} segments")
        return output_path

    def export_detailed_json(self, segments_with_scores: List[Dict[str, Any]],
                           campaign_recommendations: Dict[str, Any],
                           naming_results: Dict[str, Any],
                           validation_results: Dict[str, Any],
                           output_path: str) -> str:
        """
        Export detailed JSON with complete analysis data.

        Args:
            segments_with_scores: List of segments with scoring data
            campaign_recommendations: Campaign recommendations
            naming_results: AI naming results
            validation_results: Validation results
            output_path: Path for output JSON file

        Returns:
            Path to generated JSON file
        """
        self.logger.logger.info(f"Exporting detailed JSON to {output_path}")

        # Build comprehensive JSON structure
        export_data = {
            'metadata': {
                'export_timestamp': datetime.now().isoformat(),
                'total_segments': len(segments_with_scores),
                'total_users': sum(len(seg.get('user_ids', [])) for seg in segments_with_scores),
                'analysis_version': '1.0',
                'mece_validated': validation_results.get('overall_valid', False)
            },
            'segments': [],
            'campaign_strategy': campaign_recommendations,
            'naming_analysis': naming_results,
            'validation_report': validation_results,
            'summary_statistics': self._calculate_summary_statistics(segments_with_scores)
        }

        # Process each segment
        segment_recommendations = campaign_recommendations.get('segment_recommendations', [])
        segment_names = naming_results.get('segment_names', {})

        for i, (segment_score, segment_rec) in enumerate(zip(segments_with_scores, segment_recommendations)):
            segment_id = segment_score.get('name', f'Segment_{i+1}')
            marketing_name = segment_names.get(segment_id, segment_id)

            segment_data = {
                'segment_id': segment_id,
                'marketing_name': marketing_name,
                'characteristics': {
                    'size': len(segment_score.get('user_ids', [])),
                    'rules': segment_score.get('rules', []),
                    'user_ids': segment_score.get('user_ids', [])  # For implementation teams
                },
                'scores': segment_score.get('scores', {}),
                'campaign_recommendations': segment_rec,
                'naming_analysis': {
                    'rationale': naming_results.get('naming_rationale', {}).get(segment_id, ''),
                    'alternatives': naming_results.get('alternative_names', {}).get(segment_id, []),
                    'confidence': naming_results.get('naming_confidence', {}).get(segment_id, 0.0)
                },
                'validation_status': {
                    'score_validity': validation_results.get('score_validity', {}).get(segment_id, {}),
                    'business_compliance': validation_results.get('business_logic_compliance', {}).get(segment_id, {}),
                    'data_quality': validation_results.get('data_quality_assessment', {}).get(segment_id, {})
                }
            }

            export_data['segments'].append(segment_data)

        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Export JSON with proper formatting
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False, default=self._json_serializer)

        self.logger.logger.info(f"Detailed JSON exported successfully")
        return output_path

    def export_executive_summary(self, segments_with_scores: List[Dict[str, Any]],
                               campaign_recommendations: Dict[str, Any],
                               validation_results: Dict[str, Any],
                               output_path: str) -> str:
        """
        Export executive summary for leadership review.

        Args:
            segments_with_scores: List of segments with scoring data
            campaign_recommendations: Campaign recommendations
            validation_results: Validation results
            output_path: Path for output file

        Returns:
            Path to generated summary file
        """
        self.logger.logger.info(f"Exporting executive summary to {output_path}")

        # Calculate key metrics
        total_users = sum(len(seg.get('user_ids', [])) for seg in segments_with_scores)
        high_value_segments = sum(
            1 for seg in segments_with_scores
            if seg.get('scores', {}).get('overall_score', 0) >= 0.7
        )

        expected_outcomes = campaign_recommendations.get('expected_outcomes', {})
        overall_conversion_rate = expected_outcomes.get('overall_conversion_rate', 0.0)
        total_expected_conversions = expected_outcomes.get('total_expected_conversions', 0)

        # Build executive summary
        summary = {
            'Executive Summary': {
                'analysis_date': datetime.now().strftime('%Y-%m-%d'),
                'total_cart_abandoners_analyzed': total_users,
                'segments_identified': len(segments_with_scores),
                'high_opportunity_segments': high_value_segments,
                'projected_conversion_rate': f"{overall_conversion_rate:.1%}",
                'expected_monthly_conversions': total_expected_conversions,
                'mece_validation_passed': validation_results.get('overall_valid', False)
            },
            'Strategic Recommendations': self._build_executive_recommendations(
                segments_with_scores, campaign_recommendations
            ),
            'Investment Priorities': self._build_investment_priorities(
                campaign_recommendations.get('segment_recommendations', [])
            ),
            'Risk Assessment': validation_results.get('recommendations', []),
            'Implementation Timeline': campaign_recommendations.get('timing_recommendations', {}),
            'Success Metrics': campaign_recommendations.get('overall_strategy', {}).get('success_metrics', [])
        }

        # Export as JSON
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        self.logger.logger.info("Executive summary exported successfully")
        return output_path

    def export_implementation_guide(self, campaign_recommendations: Dict[str, Any],
                                  naming_results: Dict[str, Any],
                                  output_path: str) -> str:
        """
        Export implementation guide for marketing teams.

        Args:
            campaign_recommendations: Campaign recommendations
            naming_results: AI naming results
            output_path: Path for output file

        Returns:
            Path to generated guide
        """
        self.logger.logger.info(f"Exporting implementation guide to {output_path}")

        segment_recommendations = campaign_recommendations.get('segment_recommendations', [])

        implementation_guide = {
            'Implementation Guide': {
                'overview': 'Step-by-step guide for implementing cart abandoner retention campaigns',
                'total_segments': len(segment_recommendations),
                'estimated_setup_time': '2-3 weeks',
                'required_resources': ['Email marketing platform', 'CRM integration', 'Analytics tracking']
            },
            'Phase 1 - Immediate Actions (Week 1)': self._build_phase_actions(
                segment_recommendations, 'high'
            ),
            'Phase 2 - Short Term (Weeks 2-4)': self._build_phase_actions(
                segment_recommendations, 'medium'
            ),
            'Phase 3 - Long Term (Weeks 5+)': self._build_phase_actions(
                segment_recommendations, 'low'
            ),
            'Channel Setup Requirements': self._build_channel_requirements(
                campaign_recommendations.get('channel_mix', {})
            ),
            'Content Templates': self._build_content_templates(segment_recommendations),
            'Tracking and Measurement': self._build_tracking_guide(),
            'Troubleshooting': self._build_troubleshooting_guide()
        }

        # Export as JSON
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(implementation_guide, f, indent=2, ensure_ascii=False)

        self.logger.logger.info("Implementation guide exported successfully")
        return output_path

    def _build_recommendations_text(self, segment_rec: Dict[str, Any]) -> str:
        """Build comprehensive recommendations text for CSV."""

        recommendations = []

        # Strategy recommendation
        strategy = segment_rec.get('strategy', {})
        if strategy.get('primary_strategy'):
            recommendations.append(f"Strategy: {strategy['primary_strategy']}")

        # Channel recommendations
        channels = segment_rec.get('channels', {}).get('recommended_channels', [])
        if channels:
            recommendations.append(f"Channels: {', '.join(channels[:3])}")  # Top 3 channels

        # Messaging recommendations
        messaging = segment_rec.get('messaging', {})
        if messaging.get('messaging_themes'):
            themes = messaging['messaging_themes'][:2]  # Top 2 themes
            recommendations.append(f"Messaging: {', '.join(themes)}")

        # Offer recommendations
        offers = segment_rec.get('offers', {})
        if offers.get('offer_type'):
            recommendations.append(f"Offers: {offers['offer_type']} ({offers.get('discount_range', '')})")

        # Timeline
        timeline = segment_rec.get('timeline', {})
        if timeline.get('campaign_duration'):
            duration = timeline['campaign_duration'].replace('_', ' ')
            recommendations.append(f"Duration: {duration}")

        return '; '.join(recommendations)

    def _add_csv_metadata(self, csv_path: str, campaign_recommendations: Dict[str, Any]):
        """Add metadata header to CSV file."""

        # Read existing content
        with open(csv_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Prepare metadata header
        metadata_lines = [
            f"# MECE Cart Abandoner Segmentation Strategy Report",
            f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"# Total Segments: {len(campaign_recommendations.get('segment_recommendations', []))}",
            f"# Overall Strategy: {campaign_recommendations.get('overall_strategy', {}).get('overall_approach', 'Balanced')}",
            f"# Validation Status: {'Passed' if campaign_recommendations.get('mece_validated', False) else 'Review Required'}",
            "",
            "# Column Definitions:",
            "# Conv Potential: Conversion potential score (0-1)",
            "# Profitability: Profitability score (0-1)",
            "# Lift Estimate: Expected lift multiplier vs baseline",
            "# Overall Score: Weighted aggregate score",
            "",
        ]

        # Write metadata + content
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(metadata_lines) + content)

    def _calculate_summary_statistics(self, segments_with_scores: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate summary statistics for the analysis."""

        if not segments_with_scores:
            return {}

        # Extract overall scores
        overall_scores = [
            seg.get('scores', {}).get('overall_score', 0.0)
            for seg in segments_with_scores
        ]

        # Extract segment sizes
        segment_sizes = [len(seg.get('user_ids', [])) for seg in segments_with_scores]

        # Calculate statistics
        return {
            'score_statistics': {
                'mean_score': np.mean(overall_scores),
                'median_score': np.median(overall_scores),
                'std_score': np.std(overall_scores),
                'min_score': min(overall_scores),
                'max_score': max(overall_scores)
            },
            'size_statistics': {
                'total_users': sum(segment_sizes),
                'average_segment_size': np.mean(segment_sizes),
                'median_segment_size': np.median(segment_sizes),
                'largest_segment': max(segment_sizes),
                'smallest_segment': min(segment_sizes)
            },
            'performance_tiers': {
                'excellent_segments': sum(1 for score in overall_scores if score >= 0.8),
                'good_segments': sum(1 for score in overall_scores if 0.6 <= score < 0.8),
                'average_segments': sum(1 for score in overall_scores if 0.4 <= score < 0.6),
                'below_average_segments': sum(1 for score in overall_scores if score < 0.4)
            }
        }

    def _build_executive_recommendations(self, segments_with_scores: List[Dict[str, Any]],
                                       campaign_recommendations: Dict[str, Any]) -> List[str]:
        """Build executive-level strategic recommendations."""

        recommendations = []

        # Analyze segment performance distribution
        high_performers = sum(
            1 for seg in segments_with_scores
            if seg.get('scores', {}).get('overall_score', 0) >= 0.7
        )

        total_segments = len(segments_with_scores)

        if high_performers / total_segments > 0.5:
            recommendations.append("High segment quality detected - invest in premium personalization strategies")
        elif high_performers == 0:
            recommendations.append("Focus on foundational improvements - consider data enrichment and basic automation")
        else:
            recommendations.append("Balanced approach recommended - tier investments based on segment performance")

        # Channel strategy recommendation
        channel_mix = campaign_recommendations.get('channel_mix', {})
        primary_channels = [
            channel for channel, data in channel_mix.items()
            if data.get('priority') == 'high'
        ]

        if len(primary_channels) > 3:
            recommendations.append("Multi-channel orchestration required - ensure consistent messaging across touchpoints")
        elif len(primary_channels) <= 1:
            recommendations.append("Channel expansion opportunity - consider diversifying marketing touchpoints")

        # Budget allocation insight
        expected_outcomes = campaign_recommendations.get('expected_outcomes', {})
        if expected_outcomes.get('total_expected_conversions', 0) > 1000:
            recommendations.append("High-impact opportunity - prioritize resource allocation and executive support")

        return recommendations

    def _build_investment_priorities(self, segment_recommendations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Build investment priority framework."""

        priorities = {
            'tier_1_immediate': [],
            'tier_2_short_term': [],
            'tier_3_long_term': [],
            'budget_allocation': {}
        }

        for rec in segment_recommendations:
            segment_name = rec.get('segment_name', 'Unknown')
            priority = rec.get('priority_level', 'medium')
            investment_level = rec.get('investment_recommendation', {}).get('level', 'medium')

            if priority == 'high' and 'high' in investment_level:
                priorities['tier_1_immediate'].append({
                    'segment': segment_name,
                    'investment_level': investment_level,
                    'expected_conversions': rec.get('expected_performance', {}).get('expected_conversions', 0)
                })
            elif priority in ['high', 'medium']:
                priorities['tier_2_short_term'].append({
                    'segment': segment_name,
                    'investment_level': investment_level,
                    'expected_conversions': rec.get('expected_performance', {}).get('expected_conversions', 0)
                })
            else:
                priorities['tier_3_long_term'].append({
                    'segment': segment_name,
                    'investment_level': investment_level,
                    'expected_conversions': rec.get('expected_performance', {}).get('expected_conversions', 0)
                })

        return priorities

    def _build_phase_actions(self, segment_recommendations: List[Dict[str, Any]], priority: str) -> List[Dict[str, Any]]:
        """Build phase-specific implementation actions."""

        phase_actions = []
        relevant_segments = [
            rec for rec in segment_recommendations
            if rec.get('priority_level') == priority
        ]

        for rec in relevant_segments:
            action = {
                'segment': rec.get('segment_name', 'Unknown'),
                'primary_action': rec.get('strategy', {}).get('primary_strategy', 'Standard Approach'),
                'channels_to_setup': rec.get('channels', {}).get('recommended_channels', [])[:2],
                'key_metrics': ['conversion_rate', 'email_open_rate'],
                'estimated_effort': self._estimate_effort(rec)
            }
            phase_actions.append(action)

        return phase_actions

    def _build_channel_requirements(self, channel_mix: Dict[str, Any]) -> Dict[str, Any]:
        """Build channel setup requirements."""

        requirements = {}

        for channel, data in channel_mix.items():
            if data.get('priority') in ['high', 'medium']:
                requirements[channel] = {
                    'priority': data.get('priority'),
                    'audience_percentage': f"{data.get('audience_percentage', 0):.1f}%",
                    'setup_requirements': self._get_channel_setup_requirements(channel)
                }

        return requirements

    def _build_content_templates(self, segment_recommendations: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        """Build content template suggestions."""

        templates = {
            'email_subject_lines': [],
            'messaging_themes': [],
            'offer_formats': []
        }

        # Collect unique messaging themes
        all_themes = set()
        all_offers = set()

        for rec in segment_recommendations:
            messaging = rec.get('messaging', {})
            offers = rec.get('offers', {})

            themes = messaging.get('messaging_themes', [])
            all_themes.update(themes)

            offer_type = offers.get('offer_type', 'standard')
            all_offers.add(offer_type)

        # Convert to template suggestions
        templates['messaging_themes'] = list(all_themes)[:5]  # Top 5
        templates['offer_formats'] = list(all_offers)

        # Generate sample subject lines
        templates['email_subject_lines'] = [
            "Complete Your Purchase - Exclusive Offer Inside",
            "Don't Miss Out - Your Cart is Waiting",
            "Last Chance: Save on Your Selected Items",
            "We Saved Your Cart - Special Discount Applied",
            "Your Items Are Still Available - Act Now"
        ]

        return templates

    def _build_tracking_guide(self) -> Dict[str, Any]:
        """Build tracking and measurement guide."""

        return {
            'key_metrics': [
                'Email open rate',
                'Click-through rate',
                'Conversion rate',
                'Revenue per email',
                'Cart recovery rate'
            ],
            'tracking_setup': {
                'utm_parameters': 'Required for all campaign links',
                'conversion_tracking': 'Set up goals in analytics platform',
                'email_tracking': 'Enable open and click tracking',
                'attribution_window': '7-day post-click, 1-day post-view'
            },
            'reporting_frequency': {
                'daily_monitoring': ['Open rates', 'Click rates'],
                'weekly_analysis': ['Conversion rates', 'Revenue impact'],
                'monthly_review': ['Segment performance', 'Strategy optimization']
            }
        }

    def _build_troubleshooting_guide(self) -> Dict[str, List[str]]:
        """Build troubleshooting guide for common issues."""

        return {
            'low_open_rates': [
                'Check sender reputation and deliverability',
                'Test different subject lines',
                'Verify email list quality',
                'Review send times and frequency'
            ],
            'low_conversion_rates': [
                'Analyze landing page experience',
                'Review offer relevance and urgency',
                'Check cart/checkout process for friction',
                'Verify tracking implementation'
            ],
            'poor_segment_performance': [
                'Validate segment definitions and rules',
                'Review data quality for segment',
                'Test different messaging approaches',
                'Consider segment splitting or merging'
            ]
        }

    def _estimate_effort(self, segment_rec: Dict[str, Any]) -> str:
        """Estimate implementation effort for segment."""

        channels = len(segment_rec.get('channels', {}).get('recommended_channels', []))
        investment_level = segment_rec.get('investment_recommendation', {}).get('level', 'medium')

        if investment_level in ['high', 'medium_high'] and channels > 3:
            return 'High (2-3 weeks)'
        elif investment_level == 'medium' or channels > 1:
            return 'Medium (1-2 weeks)'
        else:
            return 'Low (2-3 days)'

    def _get_channel_setup_requirements(self, channel: str) -> List[str]:
        """Get setup requirements for specific channel."""

        requirements_map = {
            'email': ['Email platform integration', 'Template creation', 'List segmentation'],
            'social_media': ['Social media accounts', 'Content calendar', 'Ad account setup'],
            'phone': ['CRM integration', 'Call scripts', 'Staff training'],
            'display_ads': ['Ad platform setup', 'Creative assets', 'Audience targeting'],
            'direct_mail': ['Address verification', 'Print materials', 'Fulfillment partner']
        }

        return requirements_map.get(channel, ['Platform setup', 'Content creation', 'Testing'])

    def _json_serializer(self, obj):
        """Custom JSON serializer for numpy types."""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (pd.Timestamp, datetime)):
            return obj.isoformat()
        else:
            return str(obj)