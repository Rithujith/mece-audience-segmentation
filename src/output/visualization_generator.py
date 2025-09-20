"""
Visualization Generator Module
Creates rich visualizations for segment analysis and marketing presentations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional, Tuple
import os
from datetime import datetime
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

from ..core.config import Config
from ..core.logging_config import get_logger


class VisualizationGenerator:
    """Generates comprehensive visualizations for segment analysis."""

    def __init__(self, config: Config):
        """
        Initialize visualization generator.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

        # Set visualization style
        plt.style.use('default')
        sns.set_palette("husl")

        # Configure matplotlib for better output
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['xtick.labelsize'] = 10
        plt.rcParams['ytick.labelsize'] = 10

        # Color schemes for different chart types
        self.color_schemes = {
            'performance': ['#2E8B57', '#FFD700', '#FF6347', '#4682B4'],  # Green, Gold, Red, Blue
            'segments': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b'],
            'priority': {'high': '#2E8B57', 'medium': '#FFD700', 'low': '#FF6347'}
        }

    def generate_all_visualizations(self, segments_with_scores: List[Dict[str, Any]],
                                  campaign_recommendations: Dict[str, Any],
                                  naming_results: Dict[str, Any],
                                  output_dir: str) -> Dict[str, str]:
        """
        Generate all visualization charts for the analysis.

        Args:
            segments_with_scores: List of segments with scoring data
            campaign_recommendations: Campaign recommendations
            naming_results: AI naming results
            output_dir: Directory for output files

        Returns:
            Dictionary mapping chart names to file paths
        """
        self.logger.logger.info(f"Generating all visualizations in {output_dir}")

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)

        generated_files = {}

        # 1. Segment Performance Overview
        generated_files['performance_overview'] = self.create_performance_overview(
            segments_with_scores, naming_results, os.path.join(output_dir, 'segment_performance_overview.png')
        )

        # 2. Score Distribution Analysis
        generated_files['score_distribution'] = self.create_score_distribution_chart(
            segments_with_scores, naming_results, os.path.join(output_dir, 'score_distribution.png')
        )

        # 3. Segment Size vs Performance
        generated_files['size_vs_performance'] = self.create_size_performance_chart(
            segments_with_scores, naming_results, os.path.join(output_dir, 'size_vs_performance.png')
        )

        # 4. Dimension Scores Heatmap
        generated_files['dimension_heatmap'] = self.create_dimension_heatmap(
            segments_with_scores, naming_results, os.path.join(output_dir, 'dimension_scores_heatmap.png')
        )

        # 5. Campaign Strategy Distribution
        generated_files['strategy_distribution'] = self.create_strategy_distribution_chart(
            campaign_recommendations, os.path.join(output_dir, 'campaign_strategy_distribution.png')
        )

        # 6. Expected ROI Analysis
        generated_files['roi_analysis'] = self.create_roi_analysis_chart(
            campaign_recommendations, naming_results, os.path.join(output_dir, 'expected_roi_analysis.png')
        )

        # 7. Channel Mix Visualization
        generated_files['channel_mix'] = self.create_channel_mix_chart(
            campaign_recommendations, os.path.join(output_dir, 'channel_mix_strategy.png')
        )

        # 8. Investment Priority Matrix
        generated_files['investment_matrix'] = self.create_investment_priority_matrix(
            campaign_recommendations, naming_results, os.path.join(output_dir, 'investment_priority_matrix.png')
        )

        # 9. Executive Dashboard
        generated_files['executive_dashboard'] = self.create_executive_dashboard(
            segments_with_scores, campaign_recommendations, naming_results,
            os.path.join(output_dir, 'executive_dashboard.png')
        )

        self.logger.logger.info(f"Generated {len(generated_files)} visualization files")
        return generated_files

    def create_performance_overview(self, segments_with_scores: List[Dict[str, Any]],
                                  naming_results: Dict[str, Any], output_path: str) -> str:
        """Create segment performance overview chart."""

        # Prepare data
        segment_names = []
        overall_scores = []
        segment_sizes = []

        segment_name_mapping = naming_results.get('segment_names', {})

        for segment in segments_with_scores:
            segment_id = segment.get('name', 'Unknown')
            marketing_name = segment_name_mapping.get(segment_id, segment_id)

            segment_names.append(marketing_name)
            overall_scores.append(segment.get('scores', {}).get('overall_score', 0.0))
            segment_sizes.append(len(segment.get('user_ids', [])))

        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        # Chart 1: Segment Scores (Bar Chart)
        colors = [self.color_schemes['performance'][0] if score >= 0.7 else
                 self.color_schemes['performance'][1] if score >= 0.5 else
                 self.color_schemes['performance'][2] for score in overall_scores]

        bars = ax1.bar(range(len(segment_names)), overall_scores, color=colors, alpha=0.8)
        ax1.set_xlabel('Segments')
        ax1.set_ylabel('Overall Score')
        ax1.set_title('Segment Performance Scores', fontweight='bold', fontsize=16)
        ax1.set_xticks(range(len(segment_names)))
        ax1.set_xticklabels(segment_names, rotation=45, ha='right')
        ax1.set_ylim(0, 1.0)
        ax1.grid(axis='y', alpha=0.3)

        # Add value labels on bars
        for bar, score in zip(bars, overall_scores):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{score:.2f}', ha='center', va='bottom', fontweight='bold')

        # Chart 2: Segment Sizes (Pie Chart)
        colors_pie = self.color_schemes['segments'][:len(segment_names)]
        wedges, texts, autotexts = ax2.pie(segment_sizes, labels=segment_names, autopct='%1.1f%%',
                                          colors=colors_pie, startangle=90)
        ax2.set_title('Segment Size Distribution', fontweight='bold', fontsize=16)

        # Enhance pie chart text
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        return output_path

    def create_score_distribution_chart(self, segments_with_scores: List[Dict[str, Any]],
                                      naming_results: Dict[str, Any], output_path: str) -> str:
        """Create detailed score distribution analysis."""

        # Extract dimension scores
        conversion_scores = []
        profitability_scores = []
        lift_scores = []
        overall_scores = []
        segment_names = []

        segment_name_mapping = naming_results.get('segment_names', {})

        for segment in segments_with_scores:
            segment_id = segment.get('name', 'Unknown')
            marketing_name = segment_name_mapping.get(segment_id, segment_id)
            segment_names.append(marketing_name)

            dimension_scores = segment.get('scores', {}).get('dimension_scores', {})

            conversion_scores.append(dimension_scores.get('conversion_potential', {}).get('overall_score', 0.0))
            profitability_scores.append(dimension_scores.get('profitability', {}).get('overall_score', 0.0))

            # Normalize lift score to 0-1 range
            lift_multiplier = dimension_scores.get('lift_estimation', {}).get('lift_multiplier', 1.0)
            lift_normalized = min(1.0, (lift_multiplier - 1.0) / 2.0)  # Convert 1-3 range to 0-1
            lift_scores.append(max(0.0, lift_normalized))

            overall_scores.append(segment.get('scores', {}).get('overall_score', 0.0))

        # Create subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Conversion Potential Distribution
        ax1.hist(conversion_scores, bins=10, color=self.color_schemes['performance'][0], alpha=0.7, edgecolor='black')
        ax1.set_xlabel('Conversion Potential Score')
        ax1.set_ylabel('Number of Segments')
        ax1.set_title('Distribution of Conversion Potential Scores', fontweight='bold')
        ax1.axvline(np.mean(conversion_scores), color='red', linestyle='--', label=f'Mean: {np.mean(conversion_scores):.2f}')
        ax1.legend()
        ax1.grid(alpha=0.3)

        # 2. Profitability Distribution
        ax2.hist(profitability_scores, bins=10, color=self.color_schemes['performance'][1], alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Profitability Score')
        ax2.set_ylabel('Number of Segments')
        ax2.set_title('Distribution of Profitability Scores', fontweight='bold')
        ax2.axvline(np.mean(profitability_scores), color='red', linestyle='--', label=f'Mean: {np.mean(profitability_scores):.2f}')
        ax2.legend()
        ax2.grid(alpha=0.3)

        # 3. Overall Score vs Conversion Potential Scatter
        scatter = ax3.scatter(conversion_scores, overall_scores,
                            c=profitability_scores, cmap='viridis', s=100, alpha=0.7)
        ax3.set_xlabel('Conversion Potential Score')
        ax3.set_ylabel('Overall Score')
        ax3.set_title('Conversion Potential vs Overall Score\n(Color = Profitability)', fontweight='bold')
        plt.colorbar(scatter, ax=ax3, label='Profitability Score')
        ax3.grid(alpha=0.3)

        # 4. Multi-dimensional Comparison (Radar-like)
        x_pos = np.arange(len(segment_names))
        width = 0.25

        ax4.bar(x_pos - width, conversion_scores, width, label='Conversion',
               color=self.color_schemes['performance'][0], alpha=0.7)
        ax4.bar(x_pos, profitability_scores, width, label='Profitability',
               color=self.color_schemes['performance'][1], alpha=0.7)
        ax4.bar(x_pos + width, overall_scores, width, label='Overall',
               color=self.color_schemes['performance'][3], alpha=0.7)

        ax4.set_xlabel('Segments')
        ax4.set_ylabel('Scores')
        ax4.set_title('Multi-Dimensional Score Comparison', fontweight='bold')
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(segment_names, rotation=45, ha='right')
        ax4.legend()
        ax4.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        return output_path

    def create_size_performance_chart(self, segments_with_scores: List[Dict[str, Any]],
                                    naming_results: Dict[str, Any], output_path: str) -> str:
        """Create segment size vs performance analysis."""

        # Prepare data
        segment_sizes = []
        overall_scores = []
        segment_names = []
        priorities = []

        segment_name_mapping = naming_results.get('segment_names', {})

        for segment in segments_with_scores:
            segment_id = segment.get('name', 'Unknown')
            marketing_name = segment_name_mapping.get(segment_id, segment_id)

            size = len(segment.get('user_ids', []))
            score = segment.get('scores', {}).get('overall_score', 0.0)

            # Determine priority based on score and size
            if score >= 0.7 and size >= 1000:
                priority = 'high'
            elif score >= 0.5 or size >= 500:
                priority = 'medium'
            else:
                priority = 'low'

            segment_names.append(marketing_name)
            segment_sizes.append(size)
            overall_scores.append(score)
            priorities.append(priority)

        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        # Chart 1: Bubble Chart (Size vs Performance)
        colors = [self.color_schemes['priority'][p] for p in priorities]

        scatter = ax1.scatter(segment_sizes, overall_scores,
                            c=colors, s=[size/20 for size in segment_sizes],
                            alpha=0.7, edgecolors='black', linewidth=1)

        # Add labels for each point
        for i, name in enumerate(segment_names):
            ax1.annotate(name, (segment_sizes[i], overall_scores[i]),
                        xytext=(5, 5), textcoords='offset points', fontsize=9)

        ax1.set_xlabel('Segment Size (Number of Users)')
        ax1.set_ylabel('Overall Performance Score')
        ax1.set_title('Segment Size vs Performance\n(Bubble size = Segment size, Color = Priority)', fontweight='bold')
        ax1.grid(alpha=0.3)

        # Add quadrant lines
        median_size = np.median(segment_sizes)
        median_score = np.median(overall_scores)
        ax1.axvline(median_size, color='gray', linestyle='--', alpha=0.5)
        ax1.axhline(median_score, color='gray', linestyle='--', alpha=0.5)

        # Add quadrant labels
        ax1.text(max(segment_sizes)*0.7, max(overall_scores)*0.9, 'High Impact\n(Large + High Score)',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
        ax1.text(min(segment_sizes)*1.1, max(overall_scores)*0.9, 'Quality Focus\n(Small + High Score)',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))

        # Create priority legend
        for priority, color in self.color_schemes['priority'].items():
            ax1.scatter([], [], c=color, alpha=0.7, s=100, label=f'{priority.title()} Priority')
        ax1.legend(loc='lower right')

        # Chart 2: Priority Distribution
        priority_counts = {p: priorities.count(p) for p in ['high', 'medium', 'low']}
        colors_pie = [self.color_schemes['priority'][p] for p in priority_counts.keys()]

        wedges, texts, autotexts = ax2.pie(priority_counts.values(),
                                          labels=[f'{k.title()} Priority' for k in priority_counts.keys()],
                                          autopct='%1.1f%%', colors=colors_pie, startangle=90)
        ax2.set_title('Segment Priority Distribution', fontweight='bold', fontsize=16)

        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        return output_path

    def create_dimension_heatmap(self, segments_with_scores: List[Dict[str, Any]],
                               naming_results: Dict[str, Any], output_path: str) -> str:
        """Create heatmap of dimension scores across segments."""

        # Prepare data for heatmap
        segment_names = []
        conversion_scores = []
        profitability_scores = []
        lift_scores = []
        overall_scores = []

        segment_name_mapping = naming_results.get('segment_names', {})

        for segment in segments_with_scores:
            segment_id = segment.get('name', 'Unknown')
            marketing_name = segment_name_mapping.get(segment_id, segment_id)
            segment_names.append(marketing_name)

            dimension_scores = segment.get('scores', {}).get('dimension_scores', {})

            conversion_scores.append(dimension_scores.get('conversion_potential', {}).get('overall_score', 0.0))
            profitability_scores.append(dimension_scores.get('profitability', {}).get('overall_score', 0.0))

            # Normalize lift score
            lift_multiplier = dimension_scores.get('lift_estimation', {}).get('lift_multiplier', 1.0)
            lift_normalized = min(1.0, (lift_multiplier - 1.0) / 2.0)
            lift_scores.append(max(0.0, lift_normalized))

            overall_scores.append(segment.get('scores', {}).get('overall_score', 0.0))

        # Create DataFrame for heatmap
        heatmap_data = pd.DataFrame({
            'Conversion Potential': conversion_scores,
            'Profitability': profitability_scores,
            'Lift Estimation': lift_scores,
            'Overall Score': overall_scores
        }, index=segment_names)

        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        # Heatmap 1: Raw scores
        sns.heatmap(heatmap_data.T, annot=True, cmap='RdYlGn', fmt='.2f',
                   cbar_kws={'label': 'Score'}, ax=ax1)
        ax1.set_title('Segment Dimension Scores Heatmap', fontweight='bold', fontsize=14)
        ax1.set_xlabel('Segments')
        ax1.set_ylabel('Dimensions')

        # Heatmap 2: Relative performance (z-scores)
        heatmap_normalized = heatmap_data.apply(lambda x: (x - x.mean()) / x.std(), axis=0)
        sns.heatmap(heatmap_normalized.T, annot=True, cmap='RdBu_r', fmt='.1f',
                   center=0, cbar_kws={'label': 'Z-Score'}, ax=ax2)
        ax2.set_title('Relative Performance (Z-Scores)', fontweight='bold', fontsize=14)
        ax2.set_xlabel('Segments')
        ax2.set_ylabel('Dimensions')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        return output_path

    def create_strategy_distribution_chart(self, campaign_recommendations: Dict[str, Any], output_path: str) -> str:
        """Create campaign strategy distribution visualization."""

        segment_recommendations = campaign_recommendations.get('segment_recommendations', [])

        # Extract strategy data
        strategies = []
        investment_levels = []
        priorities = []

        for rec in segment_recommendations:
            strategy = rec.get('strategy', {}).get('primary_strategy', 'Standard')
            investment = rec.get('investment_recommendation', {}).get('level', 'medium')
            priority = rec.get('priority_level', 'medium')

            strategies.append(strategy)
            investment_levels.append(investment)
            priorities.append(priority)

        # Create figure
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Strategy Distribution
        strategy_counts = pd.Series(strategies).value_counts()
        ax1.pie(strategy_counts.values, labels=strategy_counts.index, autopct='%1.1f%%',
               colors=self.color_schemes['segments'][:len(strategy_counts)])
        ax1.set_title('Primary Strategy Distribution', fontweight='bold')

        # 2. Investment Level Distribution
        investment_counts = pd.Series(investment_levels).value_counts()
        bars = ax2.bar(investment_counts.index, investment_counts.values,
                      color=self.color_schemes['performance'][:len(investment_counts)])
        ax2.set_title('Investment Level Distribution', fontweight='bold')
        ax2.set_xlabel('Investment Level')
        ax2.set_ylabel('Number of Segments')
        ax2.tick_params(axis='x', rotation=45)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    f'{int(height)}', ha='center', va='bottom')

        # 3. Priority vs Investment Level Heatmap
        priority_investment_crosstab = pd.crosstab(priorities, investment_levels, margins=True)
        if len(priority_investment_crosstab) > 1 and len(priority_investment_crosstab.columns) > 1:
            sns.heatmap(priority_investment_crosstab.iloc[:-1, :-1], annot=True, fmt='d',
                       cmap='Blues', ax=ax3)
            ax3.set_title('Priority vs Investment Level', fontweight='bold')
            ax3.set_xlabel('Investment Level')
            ax3.set_ylabel('Priority Level')

        # 4. Expected Outcomes
        expected_conversions = [rec.get('expected_performance', {}).get('expected_conversions', 0)
                              for rec in segment_recommendations]
        segment_names = [rec.get('segment_name', f'Segment {i+1}')
                        for i, rec in enumerate(segment_recommendations)]

        bars = ax4.bar(range(len(segment_names)), expected_conversions,
                      color=self.color_schemes['performance'][0])
        ax4.set_title('Expected Conversions by Segment', fontweight='bold')
        ax4.set_xlabel('Segments')
        ax4.set_ylabel('Expected Conversions')
        ax4.set_xticks(range(len(segment_names)))
        ax4.set_xticklabels(segment_names, rotation=45, ha='right')

        # Add value labels
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + max(expected_conversions)*0.01,
                    f'{int(height)}', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        return output_path

    def create_roi_analysis_chart(self, campaign_recommendations: Dict[str, Any],
                                naming_results: Dict[str, Any], output_path: str) -> str:
        """Create ROI analysis and expected outcomes chart."""

        segment_recommendations = campaign_recommendations.get('segment_recommendations', [])
        segment_name_mapping = naming_results.get('segment_names', {})

        # Extract ROI data
        segment_names = []
        expected_conversions = []
        conversion_rates = []
        investment_levels = []
        priorities = []

        for rec in segment_recommendations:
            segment_id = rec.get('segment_name', 'Unknown')
            marketing_name = segment_name_mapping.get(segment_id, segment_id)
            segment_names.append(marketing_name)

            expected_conv = rec.get('expected_performance', {}).get('expected_conversions', 0)
            conv_rate = rec.get('expected_performance', {}).get('expected_conversion_rate', 0.02)
            investment = rec.get('investment_recommendation', {}).get('level', 'medium')
            priority = rec.get('priority_level', 'medium')

            expected_conversions.append(expected_conv)
            conversion_rates.append(conv_rate * 100)  # Convert to percentage
            investment_levels.append(investment)
            priorities.append(priority)

        # Create figure
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Expected Conversions vs Investment Level
        investment_colors = {'high': '#2E8B57', 'medium_high': '#9ACD32', 'medium': '#FFD700',
                           'medium_low': '#FFA500', 'low': '#FF6347', 'minimal': '#DC143C'}
        colors = [investment_colors.get(inv, '#808080') for inv in investment_levels]

        scatter = ax1.scatter(expected_conversions, [investment_levels.index(inv) if inv in investment_levels else 0
                                                   for inv in investment_levels],
                            c=colors, s=100, alpha=0.7)

        ax1.set_xlabel('Expected Conversions')
        ax1.set_ylabel('Investment Level')
        ax1.set_title('Expected Conversions vs Investment Level', fontweight='bold')
        ax1.set_yticks(range(len(set(investment_levels))))
        ax1.set_yticklabels(list(set(investment_levels)))
        ax1.grid(alpha=0.3)

        # 2. Conversion Rate Distribution
        priority_colors = [self.color_schemes['priority'].get(p, '#808080') for p in priorities]
        bars = ax2.bar(range(len(segment_names)), conversion_rates, color=priority_colors, alpha=0.7)
        ax2.set_xlabel('Segments')
        ax2.set_ylabel('Expected Conversion Rate (%)')
        ax2.set_title('Expected Conversion Rates by Segment', fontweight='bold')
        ax2.set_xticks(range(len(segment_names)))
        ax2.set_xticklabels(segment_names, rotation=45, ha='right')

        # Add value labels
        for bar, rate in zip(bars, conversion_rates):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{rate:.1f}%', ha='center', va='bottom', fontsize=9)

        # 3. ROI Efficiency Matrix
        # Calculate efficiency score (conversions per investment unit)
        investment_scores = {'minimal': 1, 'low': 2, 'medium_low': 3, 'medium': 4, 'medium_high': 5, 'high': 6}
        efficiency_scores = [expected_conversions[i] / investment_scores.get(investment_levels[i], 4)
                           for i in range(len(expected_conversions))]

        colors_eff = [self.color_schemes['priority'].get(p, '#808080') for p in priorities]
        ax3.scatter(expected_conversions, efficiency_scores, c=colors_eff, s=100, alpha=0.7)

        for i, name in enumerate(segment_names):
            ax3.annotate(name, (expected_conversions[i], efficiency_scores[i]),
                        xytext=(5, 5), textcoords='offset points', fontsize=8)

        ax3.set_xlabel('Expected Conversions')
        ax3.set_ylabel('ROI Efficiency Score')
        ax3.set_title('ROI Efficiency Analysis', fontweight='bold')
        ax3.grid(alpha=0.3)

        # 4. Total Expected Impact
        total_conversions = sum(expected_conversions)
        avg_conversion_rate = np.mean(conversion_rates)

        # Create summary metrics
        metrics = ['Total Expected\nConversions', 'Average\nConversion Rate (%)', 'High Priority\nSegments']
        values = [total_conversions, avg_conversion_rate, priorities.count('high')]

        bars = ax4.bar(metrics, values, color=self.color_schemes['performance'][:3])
        ax4.set_title('Campaign Impact Summary', fontweight='bold')
        ax4.set_ylabel('Value')

        # Add value labels
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + max(values)*0.02,
                    f'{int(value)}' if value > 10 else f'{value:.1f}',
                    ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        return output_path

    def create_channel_mix_chart(self, campaign_recommendations: Dict[str, Any], output_path: str) -> str:
        """Create channel mix strategy visualization."""

        channel_mix = campaign_recommendations.get('channel_mix', {})
        segment_recommendations = campaign_recommendations.get('segment_recommendations', [])

        # Extract channel data
        all_channels = set()
        for rec in segment_recommendations:
            channels = rec.get('channels', {}).get('recommended_channels', [])
            all_channels.update(channels)

        all_channels = list(all_channels)

        # Create channel usage matrix
        channel_usage = []
        segment_names = []

        for rec in segment_recommendations:
            segment_name = rec.get('segment_name', 'Unknown')
            segment_names.append(segment_name)

            segment_channels = rec.get('channels', {}).get('recommended_channels', [])
            usage_row = [1 if channel in segment_channels else 0 for channel in all_channels]
            channel_usage.append(usage_row)

        channel_df = pd.DataFrame(channel_usage, columns=all_channels, index=segment_names)

        # Create figure
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Channel Usage Heatmap
        sns.heatmap(channel_df.T, cmap='RdYlBu_r', cbar_kws={'label': 'Used'}, ax=ax1)
        ax1.set_title('Channel Usage by Segment', fontweight='bold')
        ax1.set_xlabel('Segments')
        ax1.set_ylabel('Channels')

        # 2. Channel Popularity
        channel_counts = channel_df.sum().sort_values(ascending=False)
        bars = ax2.bar(range(len(channel_counts)), channel_counts.values,
                      color=self.color_schemes['segments'][:len(channel_counts)])
        ax2.set_title('Channel Popularity Across Segments', fontweight='bold')
        ax2.set_xlabel('Channels')
        ax2.set_ylabel('Number of Segments Using Channel')
        ax2.set_xticks(range(len(channel_counts)))
        ax2.set_xticklabels(channel_counts.index, rotation=45, ha='right')

        # Add value labels
        for bar, count in zip(bars, channel_counts.values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    f'{int(count)}', ha='center', va='bottom')

        # 3. Channel Mix Priority (if available in channel_mix)
        if channel_mix:
            channels = list(channel_mix.keys())
            priorities = [data.get('priority', 'medium') for data in channel_mix.values()]
            audience_percentages = [data.get('audience_percentage', 0) for data in channel_mix.values()]

            # Priority distribution
            priority_counts = pd.Series(priorities).value_counts()
            colors_priority = [self.color_schemes['priority'].get(p, '#808080') for p in priority_counts.index]
            ax3.pie(priority_counts.values, labels=priority_counts.index, autopct='%1.1f%%',
                   colors=colors_priority)
            ax3.set_title('Channel Priority Distribution', fontweight='bold')

            # Audience reach by channel
            bars = ax4.bar(channels, audience_percentages,
                          color=self.color_schemes['performance'][:len(channels)])
            ax4.set_title('Audience Reach by Channel', fontweight='bold')
            ax4.set_xlabel('Channels')
            ax4.set_ylabel('Audience Percentage (%)')
            ax4.tick_params(axis='x', rotation=45)

            # Add value labels
            for bar, percentage in zip(bars, audience_percentages):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{percentage:.1f}%', ha='center', va='bottom')
        else:
            ax3.text(0.5, 0.5, 'Channel Mix Data\nNot Available', ha='center', va='center',
                    transform=ax3.transAxes, fontsize=14)
            ax4.text(0.5, 0.5, 'Audience Reach Data\nNot Available', ha='center', va='center',
                    transform=ax4.transAxes, fontsize=14)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        return output_path

    def create_investment_priority_matrix(self, campaign_recommendations: Dict[str, Any],
                                        naming_results: Dict[str, Any], output_path: str) -> str:
        """Create investment priority matrix visualization."""

        segment_recommendations = campaign_recommendations.get('segment_recommendations', [])
        segment_name_mapping = naming_results.get('segment_names', {})

        # Extract data for matrix
        segment_names = []
        expected_conversions = []
        investment_scores = []
        priorities = []

        # Investment level to numeric score mapping
        investment_mapping = {'minimal': 1, 'low': 2, 'medium_low': 3, 'medium': 4, 'medium_high': 5, 'high': 6}

        for rec in segment_recommendations:
            segment_id = rec.get('segment_name', 'Unknown')
            marketing_name = segment_name_mapping.get(segment_id, segment_id)
            segment_names.append(marketing_name)

            expected_conv = rec.get('expected_performance', {}).get('expected_conversions', 0)
            investment_level = rec.get('investment_recommendation', {}).get('level', 'medium')
            priority = rec.get('priority_level', 'medium')

            expected_conversions.append(expected_conv)
            investment_scores.append(investment_mapping.get(investment_level, 4))
            priorities.append(priority)

        # Create figure
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        # 1. Priority Matrix (Expected Conversions vs Investment)
        colors = [self.color_schemes['priority'].get(p, '#808080') for p in priorities]
        scatter = ax1.scatter(expected_conversions, investment_scores, c=colors, s=150, alpha=0.7)

        # Add segment labels
        for i, name in enumerate(segment_names):
            ax1.annotate(name, (expected_conversions[i], investment_scores[i]),
                        xytext=(5, 5), textcoords='offset points', fontsize=9)

        ax1.set_xlabel('Expected Conversions')
        ax1.set_ylabel('Investment Level (1=Minimal, 6=High)')
        ax1.set_title('Investment Priority Matrix', fontweight='bold')
        ax1.grid(alpha=0.3)

        # Add quadrant lines
        median_conversions = np.median(expected_conversions)
        median_investment = np.median(investment_scores)
        ax1.axvline(median_conversions, color='gray', linestyle='--', alpha=0.5)
        ax1.axhline(median_investment, color='gray', linestyle='--', alpha=0.5)

        # Add quadrant labels
        ax1.text(max(expected_conversions)*0.8, max(investment_scores)*0.9, 'High Investment\nHigh Return',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
        ax1.text(min(expected_conversions)*1.1, max(investment_scores)*0.9, 'High Investment\nLow Return',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.7))
        ax1.text(max(expected_conversions)*0.8, min(investment_scores)*1.1, 'Low Investment\nHigh Return',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))

        # Create legend for priorities
        for priority, color in self.color_schemes['priority'].items():
            ax1.scatter([], [], c=color, alpha=0.7, s=100, label=f'{priority.title()} Priority')
        ax1.legend()

        # 2. ROI Efficiency
        roi_efficiency = [conv / inv if inv > 0 else 0 for conv, inv in zip(expected_conversions, investment_scores)]
        bars = ax2.bar(range(len(segment_names)), roi_efficiency, color=colors, alpha=0.7)
        ax2.set_xlabel('Segments')
        ax2.set_ylabel('ROI Efficiency (Conversions/Investment)')
        ax2.set_title('ROI Efficiency by Segment', fontweight='bold')
        ax2.set_xticks(range(len(segment_names)))
        ax2.set_xticklabels(segment_names, rotation=45, ha='right')

        # Add value labels
        for bar, efficiency in zip(bars, roi_efficiency):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + max(roi_efficiency)*0.01,
                    f'{efficiency:.1f}', ha='center', va='bottom', fontsize=9)

        # 3. Investment Distribution by Priority
        priority_investment = {}
        for priority, investment in zip(priorities, investment_scores):
            if priority not in priority_investment:
                priority_investment[priority] = []
            priority_investment[priority].append(investment)

        priority_avg_investment = {p: np.mean(inv_list) for p, inv_list in priority_investment.items()}

        bars = ax3.bar(priority_avg_investment.keys(), priority_avg_investment.values(),
                      color=[self.color_schemes['priority'].get(p, '#808080') for p in priority_avg_investment.keys()])
        ax3.set_xlabel('Priority Level')
        ax3.set_ylabel('Average Investment Score')
        ax3.set_title('Average Investment by Priority Level', fontweight='bold')

        # Add value labels
        for bar, value in zip(bars, priority_avg_investment.values()):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{value:.1f}', ha='center', va='bottom', fontweight='bold')

        # 4. Implementation Timeline Recommendations
        # Create timeline based on priority
        timeline_data = {'Immediate (Week 1)': [], 'Short Term (2-4 weeks)': [], 'Long Term (5+ weeks)': []}

        for i, priority in enumerate(priorities):
            if priority == 'high':
                timeline_data['Immediate (Week 1)'].append(segment_names[i])
            elif priority == 'medium':
                timeline_data['Short Term (2-4 weeks)'].append(segment_names[i])
            else:
                timeline_data['Long Term (5+ weeks)'].append(segment_names[i])

        timeline_counts = [len(segments) for segments in timeline_data.values()]
        bars = ax4.bar(timeline_data.keys(), timeline_counts,
                      color=self.color_schemes['performance'][:3])
        ax4.set_xlabel('Implementation Phase')
        ax4.set_ylabel('Number of Segments')
        ax4.set_title('Recommended Implementation Timeline', fontweight='bold')
        ax4.tick_params(axis='x', rotation=45)

        # Add value labels
        for bar, count in zip(bars, timeline_counts):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    f'{int(count)}', ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        return output_path

    def create_executive_dashboard(self, segments_with_scores: List[Dict[str, Any]],
                                 campaign_recommendations: Dict[str, Any],
                                 naming_results: Dict[str, Any], output_path: str) -> str:
        """Create executive-level dashboard visualization."""

        # Calculate key metrics
        total_users = sum(len(seg.get('user_ids', [])) for seg in segments_with_scores)
        total_segments = len(segments_with_scores)

        # Performance metrics
        overall_scores = [seg.get('scores', {}).get('overall_score', 0.0) for seg in segments_with_scores]
        avg_score = np.mean(overall_scores)
        high_performers = sum(1 for score in overall_scores if score >= 0.7)

        # Expected outcomes
        expected_outcomes = campaign_recommendations.get('expected_outcomes', {})
        total_expected_conversions = expected_outcomes.get('total_expected_conversions', 0)
        overall_conversion_rate = expected_outcomes.get('overall_conversion_rate', 0.0)

        # Create figure with custom layout
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

        # Title
        fig.suptitle('MECE Cart Abandoner Segmentation - Executive Dashboard',
                    fontsize=20, fontweight='bold', y=0.95)

        # Key Metrics (Top Row)
        ax_metrics = fig.add_subplot(gs[0, :])
        ax_metrics.axis('off')

        metrics_text = f"""
        📊 ANALYSIS OVERVIEW
        • Total Cart Abandoners Analyzed: {total_users:,}
        • Segments Identified: {total_segments}
        • Average Performance Score: {avg_score:.2f}
        • High-Opportunity Segments: {high_performers}
        • Expected Monthly Conversions: {total_expected_conversions:,}
        • Projected Conversion Rate: {overall_conversion_rate:.1%}
        """

        ax_metrics.text(0.05, 0.5, metrics_text, fontsize=14, va='center',
                       bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.3))

        # Performance Distribution (Middle Left)
        ax1 = fig.add_subplot(gs[1, 0])
        performance_tiers = {'Excellent (≥0.8)': sum(1 for s in overall_scores if s >= 0.8),
                           'Good (0.6-0.8)': sum(1 for s in overall_scores if 0.6 <= s < 0.8),
                           'Average (0.4-0.6)': sum(1 for s in overall_scores if 0.4 <= s < 0.6),
                           'Below Avg (<0.4)': sum(1 for s in overall_scores if s < 0.4)}

        colors_perf = ['#2E8B57', '#FFD700', '#FFA500', '#FF6347']
        ax1.pie(performance_tiers.values(), labels=performance_tiers.keys(), autopct='%1.0f%%',
               colors=colors_perf, startangle=90)
        ax1.set_title('Performance Distribution', fontweight='bold')

        # Investment Priority (Middle Center-Left)
        ax2 = fig.add_subplot(gs[1, 1])
        segment_recommendations = campaign_recommendations.get('segment_recommendations', [])
        priorities = [rec.get('priority_level', 'medium') for rec in segment_recommendations]
        priority_counts = {p: priorities.count(p) for p in ['high', 'medium', 'low']}

        colors_priority = [self.color_schemes['priority'][p] for p in priority_counts.keys()]
        bars = ax2.bar(priority_counts.keys(), priority_counts.values(), color=colors_priority)
        ax2.set_title('Investment Priorities', fontweight='bold')
        ax2.set_ylabel('Number of Segments')

        # Add value labels
        for bar, value in zip(bars, priority_counts.values()):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    f'{int(value)}', ha='center', va='bottom', fontweight='bold')

        # Expected ROI (Middle Center-Right)
        ax3 = fig.add_subplot(gs[1, 2])
        expected_conversions = [rec.get('expected_performance', {}).get('expected_conversions', 0)
                              for rec in segment_recommendations]
        segment_names = [rec.get('segment_name', f'Seg {i+1}') for i, rec in enumerate(segment_recommendations)]

        # Show top 5 segments by expected conversions
        top_5_indices = sorted(range(len(expected_conversions)), key=lambda i: expected_conversions[i], reverse=True)[:5]
        top_5_names = [segment_names[i][:15] + '...' if len(segment_names[i]) > 15 else segment_names[i] for i in top_5_indices]
        top_5_conversions = [expected_conversions[i] for i in top_5_indices]

        bars = ax3.barh(range(len(top_5_names)), top_5_conversions, color=self.color_schemes['performance'][0])
        ax3.set_title('Top 5 Segments by Expected Conversions', fontweight='bold')
        ax3.set_xlabel('Expected Conversions')
        ax3.set_yticks(range(len(top_5_names)))
        ax3.set_yticklabels(top_5_names)

        # Channel Strategy (Middle Right)
        ax4 = fig.add_subplot(gs[1, 3])
        channel_mix = campaign_recommendations.get('channel_mix', {})
        if channel_mix:
            channels = list(channel_mix.keys())[:5]  # Top 5 channels
            audience_percentages = [channel_mix[ch].get('audience_percentage', 0) for ch in channels]

            bars = ax4.bar(range(len(channels)), audience_percentages,
                          color=self.color_schemes['segments'][:len(channels)])
            ax4.set_title('Channel Reach Distribution', fontweight='bold')
            ax4.set_ylabel('Audience Percentage (%)')
            ax4.set_xticks(range(len(channels)))
            ax4.set_xticklabels(channels, rotation=45, ha='right')
        else:
            ax4.text(0.5, 0.5, 'Channel Data\nNot Available', ha='center', va='center',
                    transform=ax4.transAxes, fontsize=12)

        # Segment Performance Heatmap (Bottom)
        ax5 = fig.add_subplot(gs[2, :])

        # Prepare heatmap data for top performing segments
        segment_name_mapping = naming_results.get('segment_names', {})
        heatmap_data = []
        heatmap_labels = []

        for i, segment in enumerate(segments_with_scores[:8]):  # Top 8 segments
            segment_id = segment.get('name', f'Segment_{i+1}')
            marketing_name = segment_name_mapping.get(segment_id, segment_id)
            if len(marketing_name) > 20:
                marketing_name = marketing_name[:17] + '...'
            heatmap_labels.append(marketing_name)

            dimension_scores = segment.get('scores', {}).get('dimension_scores', {})
            conv_score = dimension_scores.get('conversion_potential', {}).get('overall_score', 0.0)
            prof_score = dimension_scores.get('profitability', {}).get('overall_score', 0.0)
            overall_score = segment.get('scores', {}).get('overall_score', 0.0)

            heatmap_data.append([conv_score, prof_score, overall_score])

        if heatmap_data:
            heatmap_df = pd.DataFrame(heatmap_data,
                                    columns=['Conversion\nPotential', 'Profitability', 'Overall\nScore'],
                                    index=heatmap_labels)

            sns.heatmap(heatmap_df.T, annot=True, cmap='RdYlGn', fmt='.2f',
                       cbar_kws={'label': 'Score'}, ax=ax5)
            ax5.set_title('Top Segment Performance Scorecard', fontweight='bold')
            ax5.set_xlabel('Segments')

        # Add timestamp
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M')
        fig.text(0.99, 0.01, f'Generated: {timestamp}', ha='right', va='bottom', fontsize=10, alpha=0.7)

        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

        return output_path