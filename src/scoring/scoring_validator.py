"""
Scoring Validator Module
Comprehensive validation and business logic for multi-dimensional scoring system.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import warnings
from datetime import datetime

from ..core.config import Config
from ..core.logging_config import get_logger


class ScoringValidator:
    """Validates scoring results and ensures business logic compliance."""

    def __init__(self, config: Config):
        """
        Initialize scoring validator.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

        # Load validation configurations
        self.validation_config = config.scoring_config.get('validation', {})
        self.business_rules = self.validation_config.get('business_rules', {})
        self.data_quality_thresholds = self.validation_config.get('data_quality', {})

    def validate_scoring_results(self, scoring_results: List[Dict[str, Any]],
                                segments_data: List[pd.DataFrame]) -> Dict[str, Any]:
        """
        Comprehensive validation of scoring results.

        Args:
            scoring_results: List of scoring results for each segment
            segments_data: List of segment DataFrames

        Returns:
            Comprehensive validation results
        """
        self.logger.logger.info(f"Validating scoring results for {len(scoring_results)} segments")

        validation_results = {
            'overall_valid': True,
            'score_validity': {},
            'business_logic_compliance': {},
            'data_quality_assessment': {},
            'statistical_validity': {},
            'recommendations': [],
            'warnings': [],
            'errors': []
        }

        # Validate individual scores
        for i, (score_result, segment_data) in enumerate(zip(scoring_results, segments_data)):
            segment_name = score_result.get('segment_metadata', {}).get('name', f'Segment_{i+1}')

            # Score validity checks
            score_validity = self._validate_score_ranges(score_result)
            validation_results['score_validity'][segment_name] = score_validity

            # Business logic compliance
            business_compliance = self._validate_business_logic(score_result, segment_data)
            validation_results['business_logic_compliance'][segment_name] = business_compliance

            # Data quality assessment
            data_quality = self._assess_data_quality_for_scoring(segment_data)
            validation_results['data_quality_assessment'][segment_name] = data_quality

            # Check for critical issues
            if not score_validity['valid'] or not business_compliance['compliant']:
                validation_results['overall_valid'] = False

        # Cross-segment statistical validation
        validation_results['statistical_validity'] = self._validate_statistical_properties(scoring_results)

        # Generate recommendations and warnings
        validation_results['recommendations'] = self._generate_validation_recommendations(validation_results)
        validation_results['warnings'] = self._collect_validation_warnings(validation_results)

        return validation_results

    def validate_dimension_consistency(self, dimension_scores: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validate consistency across scoring dimensions.

        Args:
            dimension_scores: Dictionary of dimension scoring results

        Returns:
            Dimension consistency validation results
        """
        self.logger.logger.info("Validating dimension score consistency")

        consistency_results = {
            'consistent': True,
            'dimension_correlations': {},
            'outlier_dimensions': [],
            'confidence_alignment': {},
            'score_spread_analysis': {}
        }

        if not dimension_scores:
            consistency_results['consistent'] = False
            consistency_results['error'] = 'No dimension scores provided'
            return consistency_results

        # Extract scores for correlation analysis
        score_data = {}
        confidence_data = {}

        for dimension, result in dimension_scores.items():
            if 'overall_score' in result:
                score_data[dimension] = result['overall_score']
            if 'confidence_level' in result:
                confidence_data[dimension] = result['confidence_level']

        # Calculate dimension correlations
        if len(score_data) > 1:
            consistency_results['dimension_correlations'] = self._calculate_dimension_correlations(score_data)

        # Identify outlier dimensions
        consistency_results['outlier_dimensions'] = self._identify_outlier_dimensions(score_data)

        # Validate confidence alignment
        consistency_results['confidence_alignment'] = self._validate_confidence_alignment(
            score_data, confidence_data
        )

        # Analyze score spread
        consistency_results['score_spread_analysis'] = self._analyze_score_spread(score_data)

        # Determine overall consistency
        if (len(consistency_results['outlier_dimensions']) > len(score_data) * 0.3 or
            not consistency_results['confidence_alignment'].get('aligned', True)):
            consistency_results['consistent'] = False

        return consistency_results

    def validate_aggregation_method(self, individual_scores: Dict[str, float],
                                  aggregated_score: float, weights: Dict[str, float],
                                  method: str) -> Dict[str, Any]:
        """
        Validate aggregation method accuracy.

        Args:
            individual_scores: Individual dimension scores
            aggregated_score: Calculated aggregated score
            weights: Weights used for aggregation
            method: Aggregation method used

        Returns:
            Aggregation validation results
        """
        self.logger.logger.info(f"Validating {method} aggregation method")

        validation_result = {
            'valid': True,
            'expected_score': 0.0,
            'actual_score': aggregated_score,
            'difference': 0.0,
            'tolerance_met': True,
            'method_appropriate': True
        }

        # Calculate expected score based on method
        try:
            if method == 'weighted_harmonic_mean':
                expected_score = self._calculate_weighted_harmonic_mean(individual_scores, weights)
            elif method == 'weighted_geometric_mean':
                expected_score = self._calculate_weighted_geometric_mean(individual_scores, weights)
            elif method == 'weighted_arithmetic_mean':
                expected_score = self._calculate_weighted_arithmetic_mean(individual_scores, weights)
            else:
                validation_result['valid'] = False
                validation_result['error'] = f'Unknown aggregation method: {method}'
                return validation_result

            validation_result['expected_score'] = expected_score
            validation_result['difference'] = abs(aggregated_score - expected_score)

            # Check tolerance (within 1% is acceptable)
            tolerance = 0.01
            validation_result['tolerance_met'] = validation_result['difference'] <= tolerance

            if not validation_result['tolerance_met']:
                validation_result['valid'] = False

        except Exception as e:
            validation_result['valid'] = False
            validation_result['error'] = f'Aggregation calculation error: {str(e)}'

        # Validate method appropriateness
        validation_result['method_appropriate'] = self._validate_method_appropriateness(
            individual_scores, method
        )

        return validation_result

    def _validate_score_ranges(self, score_result: Dict[str, Any]) -> Dict[str, Any]:
        """Validate that all scores are within expected ranges."""

        validity_result = {
            'valid': True,
            'issues': []
        }

        # Check overall score range
        overall_score = score_result.get('overall_score', 0.0)
        if not (0.0 <= overall_score <= 1.0):
            validity_result['valid'] = False
            validity_result['issues'].append(f'Overall score {overall_score} outside range [0,1]')

        # Check dimension scores
        dimension_scores = score_result.get('dimension_scores', {})
        for dimension, dim_result in dimension_scores.items():
            dim_score = dim_result.get('overall_score', 0.0)

            if not (0.0 <= dim_score <= 1.0):
                validity_result['valid'] = False
                validity_result['issues'].append(f'{dimension} score {dim_score} outside range [0,1]')

            # Check component scores
            components = dim_result.get('components', {})
            for component, comp_score in components.items():
                if isinstance(comp_score, (int, float)) and not (0.0 <= comp_score <= 1.0):
                    validity_result['valid'] = False
                    validity_result['issues'].append(f'{dimension}.{component} score {comp_score} outside range [0,1]')

        # Check confidence levels
        score_quality = score_result.get('score_quality', {})
        confidence = score_quality.get('confidence_level', 0.0)
        if not (0.0 <= confidence <= 1.0):
            validity_result['valid'] = False
            validity_result['issues'].append(f'Confidence level {confidence} outside range [0,1]')

        return validity_result

    def _validate_business_logic(self, score_result: Dict[str, Any], segment_data: pd.DataFrame) -> Dict[str, Any]:
        """Validate business logic compliance."""

        compliance_result = {
            'compliant': True,
            'violations': []
        }

        # Rule 1: High-value segments should have high profitability scores
        if self._is_high_value_segment(segment_data):
            profitability_score = (score_result.get('dimension_scores', {})
                                 .get('profitability', {}).get('overall_score', 0.0))

            min_profitability = self.business_rules.get('high_value_min_profitability', 0.6)
            if profitability_score < min_profitability:
                compliance_result['compliant'] = False
                compliance_result['violations'].append(
                    f'High-value segment has low profitability score: {profitability_score:.3f} < {min_profitability}'
                )

        # Rule 2: Highly engaged segments should have good conversion potential
        if self._is_highly_engaged_segment(segment_data):
            conversion_score = (score_result.get('dimension_scores', {})
                              .get('conversion_potential', {}).get('overall_score', 0.0))

            min_conversion = self.business_rules.get('engaged_min_conversion', 0.5)
            if conversion_score < min_conversion:
                compliance_result['compliant'] = False
                compliance_result['violations'].append(
                    f'Highly engaged segment has low conversion potential: {conversion_score:.3f} < {min_conversion}'
                )

        # Rule 3: Segment size vs score relationship
        segment_size = len(segment_data)
        overall_score = score_result.get('overall_score', 0.0)

        if segment_size < 100 and overall_score > 0.8:
            # Very small segments shouldn't have extremely high scores without validation
            compliance_result['violations'].append(
                f'Very small segment ({segment_size} users) has suspiciously high score: {overall_score:.3f}'
            )

        # Rule 4: Confidence level validation
        confidence = score_result.get('score_quality', {}).get('confidence_level', 0.0)
        min_confidence = self.business_rules.get('min_confidence_threshold', 0.5)

        if confidence < min_confidence and overall_score > 0.7:
            compliance_result['violations'].append(
                f'High score ({overall_score:.3f}) with low confidence ({confidence:.3f})'
            )

        return compliance_result

    def _assess_data_quality_for_scoring(self, segment_data: pd.DataFrame) -> Dict[str, Any]:
        """Assess data quality impact on scoring reliability."""

        quality_assessment = {
            'quality_score': 1.0,
            'issues': [],
            'recommendations': []
        }

        if segment_data.empty:
            quality_assessment['quality_score'] = 0.0
            quality_assessment['issues'].append('Empty segment data')
            return quality_assessment

        # Check required fields presence
        required_fields = ['avg_order_value', 'engagement_score', 'total_orders', 'cart_value']
        missing_fields = [field for field in required_fields if field not in segment_data.columns]

        if missing_fields:
            penalty = len(missing_fields) / len(required_fields) * 0.3
            quality_assessment['quality_score'] -= penalty
            quality_assessment['issues'].append(f'Missing required fields: {missing_fields}')

        # Check missing value rates
        present_fields = [field for field in required_fields if field in segment_data.columns]
        if present_fields:
            missing_rates = segment_data[present_fields].isnull().mean()
            avg_missing_rate = missing_rates.mean()

            if avg_missing_rate > 0.1:  # More than 10% missing
                penalty = avg_missing_rate * 0.4
                quality_assessment['quality_score'] -= penalty
                quality_assessment['issues'].append(f'High missing data rate: {avg_missing_rate:.1%}')

        # Check data distribution issues
        numeric_fields = segment_data.select_dtypes(include=[np.number]).columns
        for field in numeric_fields:
            if field in segment_data.columns:
                field_data = segment_data[field].dropna()
                if len(field_data) > 0:
                    # Check for extreme outliers
                    q1, q3 = field_data.quantile([0.25, 0.75])
                    iqr = q3 - q1
                    outliers = field_data[(field_data < q1 - 3*iqr) | (field_data > q3 + 3*iqr)]

                    outlier_rate = len(outliers) / len(field_data)
                    if outlier_rate > 0.05:  # More than 5% outliers
                        quality_assessment['issues'].append(f'High outlier rate in {field}: {outlier_rate:.1%}')

        # Sample size assessment
        sample_size = len(segment_data)
        min_sample = self.data_quality_thresholds.get('min_sample_size', 100)

        if sample_size < min_sample:
            penalty = (min_sample - sample_size) / min_sample * 0.2
            quality_assessment['quality_score'] -= penalty
            quality_assessment['issues'].append(f'Small sample size: {sample_size} < {min_sample}')

        # Ensure quality score doesn't go below 0
        quality_assessment['quality_score'] = max(0.0, quality_assessment['quality_score'])

        # Generate recommendations
        if quality_assessment['quality_score'] < 0.7:
            quality_assessment['recommendations'].append('Consider data enrichment or collection improvements')
        if missing_fields:
            quality_assessment['recommendations'].append('Prioritize collection of missing required fields')

        return quality_assessment

    def _validate_statistical_properties(self, scoring_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Validate statistical properties across all segments."""

        statistical_validation = {
            'valid': True,
            'distribution_analysis': {},
            'correlation_analysis': {},
            'outlier_analysis': {}
        }

        if not scoring_results:
            statistical_validation['valid'] = False
            return statistical_validation

        # Extract scores for analysis
        overall_scores = [result.get('overall_score', 0.0) for result in scoring_results]
        segment_sizes = [result.get('segment_metadata', {}).get('size', 0) for result in scoring_results]

        # Distribution analysis
        statistical_validation['distribution_analysis'] = self._analyze_score_distribution(overall_scores)

        # Size vs score correlation
        if len(overall_scores) > 2:
            correlation = np.corrcoef(overall_scores, segment_sizes)[0, 1]
            statistical_validation['correlation_analysis'] = {
                'score_size_correlation': correlation,
                'correlation_interpretation': self._interpret_correlation(correlation)
            }

        # Outlier analysis
        statistical_validation['outlier_analysis'] = self._identify_score_outliers(overall_scores, scoring_results)

        return statistical_validation

    def _calculate_dimension_correlations(self, score_data: Dict[str, float]) -> Dict[str, float]:
        """Calculate correlations between dimension scores."""

        correlations = {}
        dimensions = list(score_data.keys())

        for i, dim1 in enumerate(dimensions):
            for j, dim2 in enumerate(dimensions[i+1:], i+1):
                # For single values, we can't calculate correlation
                # This would be used when comparing across multiple segments
                correlations[f'{dim1}_vs_{dim2}'] = 0.0  # Placeholder

        return correlations

    def _identify_outlier_dimensions(self, score_data: Dict[str, float]) -> List[str]:
        """Identify dimensions with outlier scores."""

        if not score_data:
            return []

        scores = list(score_data.values())
        mean_score = np.mean(scores)
        std_score = np.std(scores)

        outliers = []
        for dimension, score in score_data.items():
            z_score = abs(score - mean_score) / (std_score + 1e-8)  # Add small value to avoid division by zero
            if z_score > 2:  # More than 2 standard deviations
                outliers.append(dimension)

        return outliers

    def _validate_confidence_alignment(self, score_data: Dict[str, float],
                                     confidence_data: Dict[str, float]) -> Dict[str, Any]:
        """Validate that confidence levels align with score patterns."""

        alignment_result = {
            'aligned': True,
            'misalignments': []
        }

        for dimension in score_data.keys():
            if dimension in confidence_data:
                score = score_data[dimension]
                confidence = confidence_data[dimension]

                # High scores should generally have high confidence
                if score > 0.8 and confidence < 0.6:
                    alignment_result['aligned'] = False
                    alignment_result['misalignments'].append(
                        f'{dimension}: High score ({score:.3f}) with low confidence ({confidence:.3f})'
                    )

                # Very low confidence should be flagged regardless
                if confidence < 0.3:
                    alignment_result['misalignments'].append(
                        f'{dimension}: Very low confidence ({confidence:.3f})'
                    )

        return alignment_result

    def _analyze_score_spread(self, score_data: Dict[str, float]) -> Dict[str, Any]:
        """Analyze the spread of scores across dimensions."""

        if not score_data:
            return {'error': 'No score data provided'}

        scores = list(score_data.values())
        spread_analysis = {
            'mean': np.mean(scores),
            'std': np.std(scores),
            'min': min(scores),
            'max': max(scores),
            'range': max(scores) - min(scores),
            'coefficient_of_variation': np.std(scores) / (np.mean(scores) + 1e-8)
        }

        # Interpret spread
        if spread_analysis['coefficient_of_variation'] > 0.5:
            spread_analysis['interpretation'] = 'High variability across dimensions'
        elif spread_analysis['coefficient_of_variation'] < 0.1:
            spread_analysis['interpretation'] = 'Low variability across dimensions'
        else:
            spread_analysis['interpretation'] = 'Moderate variability across dimensions'

        return spread_analysis

    def _calculate_weighted_harmonic_mean(self, scores: Dict[str, float], weights: Dict[str, float]) -> float:
        """Calculate weighted harmonic mean for validation."""
        epsilon = 1e-8
        weighted_sum = sum(weights.get(dim, 0) / max(score, epsilon) for dim, score in scores.items())
        total_weight = sum(weights.get(dim, 0) for dim in scores.keys())
        return total_weight / weighted_sum if weighted_sum > 0 else 0.0

    def _calculate_weighted_geometric_mean(self, scores: Dict[str, float], weights: Dict[str, float]) -> float:
        """Calculate weighted geometric mean for validation."""
        epsilon = 1e-8
        log_sum = sum(weights.get(dim, 0) * np.log(max(score, epsilon)) for dim, score in scores.items())
        total_weight = sum(weights.get(dim, 0) for dim in scores.keys())
        return np.exp(log_sum / total_weight) if total_weight > 0 else 0.0

    def _calculate_weighted_arithmetic_mean(self, scores: Dict[str, float], weights: Dict[str, float]) -> float:
        """Calculate weighted arithmetic mean for validation."""
        weighted_sum = sum(weights.get(dim, 0) * score for dim, score in scores.items())
        total_weight = sum(weights.get(dim, 0) for dim in scores.keys())
        return weighted_sum / total_weight if total_weight > 0 else 0.0

    def _validate_method_appropriateness(self, scores: Dict[str, float], method: str) -> bool:
        """Validate if the aggregation method is appropriate for the score distribution."""

        if not scores:
            return False

        score_values = list(scores.values())
        min_score = min(score_values)
        score_variance = np.var(score_values)

        # Harmonic mean is sensitive to low values
        if method == 'weighted_harmonic_mean':
            return min_score > 0.1  # Avoid very low scores that would dominate harmonic mean

        # Geometric mean requires positive values
        if method == 'weighted_geometric_mean':
            return min_score > 0.0

        # Arithmetic mean is generally always appropriate
        return True

    def _is_high_value_segment(self, segment_data: pd.DataFrame) -> bool:
        """Determine if segment is high-value based on AOV."""
        if 'avg_order_value' in segment_data.columns:
            avg_aov = segment_data['avg_order_value'].mean()
            high_value_threshold = self.business_rules.get('high_value_aov_threshold', 2000)
            return avg_aov >= high_value_threshold
        return False

    def _is_highly_engaged_segment(self, segment_data: pd.DataFrame) -> bool:
        """Determine if segment is highly engaged."""
        if 'engagement_score' in segment_data.columns:
            avg_engagement = segment_data['engagement_score'].mean()
            high_engagement_threshold = self.business_rules.get('high_engagement_threshold', 0.7)
            return avg_engagement >= high_engagement_threshold
        return False

    def _analyze_score_distribution(self, scores: List[float]) -> Dict[str, Any]:
        """Analyze the distribution of overall scores."""

        if not scores:
            return {'error': 'No scores provided'}

        distribution = {
            'mean': np.mean(scores),
            'median': np.median(scores),
            'std': np.std(scores),
            'min': min(scores),
            'max': max(scores),
            'skewness': self._calculate_skewness(scores),
            'distribution_shape': self._classify_distribution_shape(scores)
        }

        return distribution

    def _calculate_skewness(self, scores: List[float]) -> float:
        """Calculate skewness of score distribution."""
        if len(scores) < 3:
            return 0.0

        mean = np.mean(scores)
        std = np.std(scores)
        if std == 0:
            return 0.0

        skewness = np.mean([(score - mean) ** 3 for score in scores]) / (std ** 3)
        return skewness

    def _classify_distribution_shape(self, scores: List[float]) -> str:
        """Classify the shape of score distribution."""
        skewness = self._calculate_skewness(scores)

        if abs(skewness) < 0.5:
            return 'approximately_normal'
        elif skewness > 0.5:
            return 'right_skewed'
        else:
            return 'left_skewed'

    def _interpret_correlation(self, correlation: float) -> str:
        """Interpret correlation coefficient."""
        abs_corr = abs(correlation)

        if abs_corr > 0.8:
            return 'very_strong'
        elif abs_corr > 0.6:
            return 'strong'
        elif abs_corr > 0.4:
            return 'moderate'
        elif abs_corr > 0.2:
            return 'weak'
        else:
            return 'very_weak'

    def _identify_score_outliers(self, scores: List[float], scoring_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Identify segments with outlier scores."""

        if len(scores) < 3:
            return {'outliers': [], 'method': 'insufficient_data'}

        # Use IQR method for outlier detection
        q1, q3 = np.percentile(scores, [25, 75])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = []
        for i, (score, result) in enumerate(zip(scores, scoring_results)):
            if score < lower_bound or score > upper_bound:
                segment_name = result.get('segment_metadata', {}).get('name', f'Segment_{i+1}')
                outliers.append({
                    'segment_name': segment_name,
                    'score': score,
                    'type': 'low' if score < lower_bound else 'high'
                })

        return {
            'outliers': outliers,
            'method': 'IQR',
            'bounds': {'lower': lower_bound, 'upper': upper_bound}
        }

    def _generate_validation_recommendations(self, validation_results: Dict[str, Any]) -> List[str]:
        """Generate actionable recommendations based on validation results."""

        recommendations = []

        # Data quality recommendations
        avg_data_quality = np.mean([
            assessment.get('quality_score', 0.0)
            for assessment in validation_results['data_quality_assessment'].values()
        ])

        if avg_data_quality < 0.7:
            recommendations.append('Improve data collection and quality processes')

        # Statistical recommendations
        statistical_validity = validation_results.get('statistical_validity', {})
        distribution = statistical_validity.get('distribution_analysis', {})

        if distribution.get('distribution_shape') == 'right_skewed':
            recommendations.append('Consider log transformation or different aggregation method for skewed scores')

        # Business logic recommendations
        business_violations = sum(
            len(compliance.get('violations', []))
            for compliance in validation_results['business_logic_compliance'].values()
        )

        if business_violations > 0:
            recommendations.append('Review and adjust scoring weights to align with business logic')

        return recommendations

    def _collect_validation_warnings(self, validation_results: Dict[str, Any]) -> List[str]:
        """Collect all validation warnings."""

        warnings = []

        # Collect score validity warnings
        for segment_name, validity in validation_results['score_validity'].items():
            if validity.get('issues'):
                warnings.extend([f"{segment_name}: {issue}" for issue in validity['issues']])

        # Collect business logic warnings
        for segment_name, compliance in validation_results['business_logic_compliance'].items():
            if compliance.get('violations'):
                warnings.extend([f"{segment_name}: {violation}" for violation in compliance['violations']])

        # Collect data quality warnings
        for segment_name, quality in validation_results['data_quality_assessment'].items():
            if quality.get('issues'):
                warnings.extend([f"{segment_name}: {issue}" for issue in quality['issues']])

        return warnings