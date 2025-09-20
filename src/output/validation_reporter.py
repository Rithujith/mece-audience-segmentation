"""
Validation Reporter Module
Generates comprehensive validation reports for MECE segmentation analysis.
"""

import pandas as pd
import numpy as np
import json
from typing import Dict, List, Any, Optional
from datetime import datetime
import os

from ..core.config import Config
from ..core.logging_config import get_logger


class ValidationReporter:
    """Generates comprehensive validation reports for stakeholders."""

    def __init__(self, config: Config):
        """
        Initialize validation reporter.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

    def generate_comprehensive_report(self, validation_results: Dict[str, Any],
                                    segments_with_scores: List[Dict[str, Any]],
                                    campaign_recommendations: Dict[str, Any],
                                    output_path: str) -> str:
        """
        Generate comprehensive validation report.

        Args:
            validation_results: Results from ScoringValidator
            segments_with_scores: List of segments with scoring data
            campaign_recommendations: Campaign recommendations
            output_path: Path for output HTML report

        Returns:
            Path to generated report
        """
        self.logger.logger.info(f"Generating comprehensive validation report to {output_path}")

        # Build report content
        report_content = self._build_html_report(
            validation_results, segments_with_scores, campaign_recommendations
        )

        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Write HTML report
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_content)

        self.logger.logger.info("Comprehensive validation report generated successfully")
        return output_path

    def generate_executive_validation_summary(self, validation_results: Dict[str, Any],
                                            segments_with_scores: List[Dict[str, Any]],
                                            output_path: str) -> str:
        """
        Generate executive summary of validation results.

        Args:
            validation_results: Results from ScoringValidator
            segments_with_scores: List of segments with scoring data
            output_path: Path for output JSON file

        Returns:
            Path to generated summary
        """
        self.logger.logger.info(f"Generating executive validation summary to {output_path}")

        # Calculate key validation metrics
        overall_valid = validation_results.get('overall_valid', False)
        total_segments = len(segments_with_scores)

        # Count validation issues
        score_issues = sum(
            len(validity.get('issues', []))
            for validity in validation_results.get('score_validity', {}).values()
        )

        business_violations = sum(
            len(compliance.get('violations', []))
            for compliance in validation_results.get('business_logic_compliance', {}).values()
        )

        data_quality_issues = sum(
            len(quality.get('issues', []))
            for quality in validation_results.get('data_quality_assessment', {}).values()
        )

        # Calculate confidence levels
        confidence_levels = []
        for segment in segments_with_scores:
            confidence = segment.get('scores', {}).get('score_quality', {}).get('confidence_level', 0.0)
            confidence_levels.append(confidence)

        avg_confidence = np.mean(confidence_levels) if confidence_levels else 0.0

        # Build executive summary
        executive_summary = {
            'validation_overview': {
                'overall_validation_status': 'PASSED' if overall_valid else 'REVIEW REQUIRED',
                'total_segments_analyzed': total_segments,
                'average_confidence_level': f"{avg_confidence:.1%}",
                'validation_timestamp': datetime.now().isoformat()
            },
            'validation_metrics': {
                'score_validity_issues': score_issues,
                'business_logic_violations': business_violations,
                'data_quality_issues': data_quality_issues,
                'segments_requiring_attention': self._count_segments_needing_attention(validation_results)
            },
            'quality_assessment': {
                'data_completeness': self._assess_overall_data_completeness(validation_results),
                'score_consistency': self._assess_score_consistency(validation_results),
                'business_alignment': self._assess_business_alignment(validation_results)
            },
            'recommendations': validation_results.get('recommendations', []),
            'critical_issues': self._identify_critical_issues(validation_results),
            'approval_status': {
                'ready_for_production': overall_valid and avg_confidence > 0.7,
                'requires_review': not overall_valid or avg_confidence <= 0.7,
                'recommendation': self._get_approval_recommendation(overall_valid, avg_confidence, score_issues)
            }
        }

        # Export as JSON
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(executive_summary, f, indent=2, ensure_ascii=False)

        self.logger.logger.info("Executive validation summary generated successfully")
        return output_path

    def generate_technical_validation_report(self, validation_results: Dict[str, Any],
                                           output_path: str) -> str:
        """
        Generate detailed technical validation report for data science teams.

        Args:
            validation_results: Results from ScoringValidator
            output_path: Path for output JSON file

        Returns:
            Path to generated report
        """
        self.logger.logger.info(f"Generating technical validation report to {output_path}")

        # Build comprehensive technical report
        technical_report = {
            'metadata': {
                'report_type': 'Technical Validation Report',
                'generated_timestamp': datetime.now().isoformat(),
                'validation_framework_version': '1.0'
            },
            'validation_results': validation_results,
            'detailed_analysis': {
                'score_validity_analysis': self._analyze_score_validity(validation_results),
                'business_logic_analysis': self._analyze_business_logic(validation_results),
                'statistical_analysis': self._analyze_statistical_properties(validation_results),
                'data_quality_analysis': self._analyze_data_quality(validation_results)
            },
            'diagnostic_information': {
                'validation_methods_used': self._list_validation_methods(),
                'threshold_parameters': self._get_validation_thresholds(),
                'known_limitations': self._list_known_limitations()
            },
            'recommendations_by_category': {
                'immediate_actions': self._categorize_recommendations(validation_results, 'immediate'),
                'short_term_improvements': self._categorize_recommendations(validation_results, 'short_term'),
                'long_term_enhancements': self._categorize_recommendations(validation_results, 'long_term')
            }
        }

        # Export as JSON
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(technical_report, f, indent=2, ensure_ascii=False)

        self.logger.logger.info("Technical validation report generated successfully")
        return output_path

    def _build_html_report(self, validation_results: Dict[str, Any],
                          segments_with_scores: List[Dict[str, Any]],
                          campaign_recommendations: Dict[str, Any]) -> str:
        """Build comprehensive HTML validation report."""

        # Calculate summary statistics
        overall_valid = validation_results.get('overall_valid', False)
        total_segments = len(segments_with_scores)

        # Status styling
        status_color = '#28a745' if overall_valid else '#dc3545'
        status_text = 'VALIDATION PASSED' if overall_valid else 'REVIEW REQUIRED'

        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MECE Segmentation Validation Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f8f9fa;
            line-height: 1.6;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        .header {{
            text-align: center;
            margin-bottom: 40px;
            border-bottom: 3px solid #007bff;
            padding-bottom: 20px;
        }}
        .status-badge {{
            display: inline-block;
            padding: 10px 20px;
            border-radius: 25px;
            color: white;
            font-weight: bold;
            font-size: 16px;
            background-color: {status_color};
            margin-top: 10px;
        }}
        .section {{
            margin-bottom: 30px;
            padding: 20px;
            border: 1px solid #dee2e6;
            border-radius: 8px;
            background-color: #f8f9fa;
        }}
        .section h2 {{
            color: #495057;
            border-bottom: 2px solid #007bff;
            padding-bottom: 10px;
            margin-top: 0;
        }}
        .metric-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .metric-card {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            border-left: 4px solid #007bff;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        }}
        .metric-value {{
            font-size: 28px;
            font-weight: bold;
            color: #007bff;
        }}
        .metric-label {{
            color: #6c757d;
            font-size: 14px;
            margin-top: 5px;
        }}
        .issue-list {{
            background: white;
            padding: 15px;
            border-radius: 5px;
            margin: 10px 0;
        }}
        .issue-item {{
            padding: 8px 0;
            border-bottom: 1px solid #eee;
        }}
        .issue-item:last-child {{
            border-bottom: none;
        }}
        .severity-high {{
            color: #dc3545;
            font-weight: bold;
        }}
        .severity-medium {{
            color: #ffc107;
            font-weight: bold;
        }}
        .severity-low {{
            color: #28a745;
        }}
        .recommendation {{
            background: #e8f4fd;
            border-left: 4px solid #007bff;
            padding: 15px;
            margin: 10px 0;
            border-radius: 5px;
        }}
        .table-container {{
            overflow-x: auto;
            margin: 20px 0;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: white;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #dee2e6;
        }}
        th {{
            background-color: #007bff;
            color: white;
            font-weight: bold;
        }}
        tr:hover {{
            background-color: #f8f9fa;
        }}
        .footer {{
            margin-top: 40px;
            padding-top: 20px;
            border-top: 2px solid #dee2e6;
            text-align: center;
            color: #6c757d;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>MECE Segmentation Validation Report</h1>
            <p>Generated on {datetime.now().strftime('%B %d, %Y at %H:%M:%S')}</p>
            <div class="status-badge">{status_text}</div>
        </div>

        {self._build_executive_summary_section(validation_results, segments_with_scores)}

        {self._build_validation_metrics_section(validation_results)}

        {self._build_segment_analysis_section(validation_results)}

        {self._build_data_quality_section(validation_results)}

        {self._build_recommendations_section(validation_results)}

        <div class="footer">
            <p>This report was automatically generated by the MECE Segmentation Validation System</p>
            <p>For technical questions, please contact the Data Science team</p>
        </div>
    </div>
</body>
</html>
        """

        return html_content

    def _build_executive_summary_section(self, validation_results: Dict[str, Any],
                                       segments_with_scores: List[Dict[str, Any]]) -> str:
        """Build executive summary section of HTML report."""

        total_segments = len(segments_with_scores)

        # Calculate key metrics
        score_issues = sum(
            len(validity.get('issues', []))
            for validity in validation_results.get('score_validity', {}).values()
        )

        business_violations = sum(
            len(compliance.get('violations', []))
            for compliance in validation_results.get('business_logic_compliance', {}).values()
        )

        # Calculate average confidence
        confidence_levels = []
        for segment in segments_with_scores:
            confidence = segment.get('scores', {}).get('score_quality', {}).get('confidence_level', 0.0)
            confidence_levels.append(confidence)

        avg_confidence = np.mean(confidence_levels) if confidence_levels else 0.0

        return f"""
        <div class="section">
            <h2>📊 Executive Summary</h2>
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value">{total_segments}</div>
                    <div class="metric-label">Total Segments Analyzed</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{avg_confidence:.1%}</div>
                    <div class="metric-label">Average Confidence Level</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{score_issues}</div>
                    <div class="metric-label">Score Validity Issues</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{business_violations}</div>
                    <div class="metric-label">Business Logic Violations</div>
                </div>
            </div>
            <p><strong>Overall Assessment:</strong>
            {'The segmentation analysis has passed all validation checks and is ready for production use.' if validation_results.get('overall_valid', False) else 'The segmentation analysis requires review before production deployment. Please address the identified issues below.'}
            </p>
        </div>
        """

    def _build_validation_metrics_section(self, validation_results: Dict[str, Any]) -> str:
        """Build validation metrics section of HTML report."""

        # Process score validity results
        score_validity_html = ""
        for segment_name, validity in validation_results.get('score_validity', {}).items():
            issues = validity.get('issues', [])
            status = "✅ Valid" if validity.get('valid', True) else "❌ Issues Found"

            score_validity_html += f"""
            <div class="issue-item">
                <strong>{segment_name}:</strong> {status}
                {f'<ul>{"".join(f"<li class='severity-medium'>{issue}</li>" for issue in issues)}</ul>' if issues else ''}
            </div>
            """

        # Process business logic compliance
        business_compliance_html = ""
        for segment_name, compliance in validation_results.get('business_logic_compliance', {}).items():
            violations = compliance.get('violations', [])
            status = "✅ Compliant" if compliance.get('compliant', True) else "❌ Violations"

            business_compliance_html += f"""
            <div class="issue-item">
                <strong>{segment_name}:</strong> {status}
                {f'<ul>{"".join(f"<li class='severity-high'>{violation}</li>" for violation in violations)}</ul>' if violations else ''}
            </div>
            """

        return f"""
        <div class="section">
            <h2>🔍 Validation Metrics</h2>

            <h3>Score Validity Assessment</h3>
            <div class="issue-list">
                {score_validity_html or '<div class="issue-item">✅ All segments have valid scores</div>'}
            </div>

            <h3>Business Logic Compliance</h3>
            <div class="issue-list">
                {business_compliance_html or '<div class="issue-item">✅ All segments comply with business logic</div>'}
            </div>
        </div>
        """

    def _build_segment_analysis_section(self, validation_results: Dict[str, Any]) -> str:
        """Build segment analysis section of HTML report."""

        # Build segment quality table
        segment_rows = ""
        for segment_name in validation_results.get('score_validity', {}).keys():
            # Score validity
            score_valid = validation_results.get('score_validity', {}).get(segment_name, {}).get('valid', True)

            # Business compliance
            business_compliant = validation_results.get('business_logic_compliance', {}).get(segment_name, {}).get('compliant', True)

            # Data quality
            data_quality = validation_results.get('data_quality_assessment', {}).get(segment_name, {})
            quality_score = data_quality.get('quality_score', 0.0)

            # Overall status
            overall_status = "✅ Good" if score_valid and business_compliant and quality_score > 0.7 else "⚠️ Review"

            segment_rows += f"""
            <tr>
                <td>{segment_name}</td>
                <td>{'✅' if score_valid else '❌'}</td>
                <td>{'✅' if business_compliant else '❌'}</td>
                <td>{quality_score:.2f}</td>
                <td>{overall_status}</td>
            </tr>
            """

        return f"""
        <div class="section">
            <h2>📈 Segment Analysis</h2>
            <div class="table-container">
                <table>
                    <thead>
                        <tr>
                            <th>Segment Name</th>
                            <th>Score Validity</th>
                            <th>Business Compliance</th>
                            <th>Data Quality Score</th>
                            <th>Overall Status</th>
                        </tr>
                    </thead>
                    <tbody>
                        {segment_rows}
                    </tbody>
                </table>
            </div>
        </div>
        """

    def _build_data_quality_section(self, validation_results: Dict[str, Any]) -> str:
        """Build data quality section of HTML report."""

        # Aggregate data quality metrics
        quality_assessments = validation_results.get('data_quality_assessment', {})

        if not quality_assessments:
            return """
            <div class="section">
                <h2>📊 Data Quality Assessment</h2>
                <p>No data quality issues identified.</p>
            </div>
            """

        total_issues = sum(len(assessment.get('issues', [])) for assessment in quality_assessments.values())
        avg_quality_score = np.mean([assessment.get('quality_score', 0.0) for assessment in quality_assessments.values()])

        # Build issues list
        issues_html = ""
        for segment_name, assessment in quality_assessments.items():
            issues = assessment.get('issues', [])
            if issues:
                issues_html += f"""
                <div class="issue-item">
                    <strong>{segment_name}:</strong>
                    <ul>
                        {''.join(f'<li class="severity-medium">{issue}</li>' for issue in issues)}
                    </ul>
                </div>
                """

        return f"""
        <div class="section">
            <h2>📊 Data Quality Assessment</h2>
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value">{avg_quality_score:.2f}</div>
                    <div class="metric-label">Average Quality Score</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{total_issues}</div>
                    <div class="metric-label">Total Data Quality Issues</div>
                </div>
            </div>

            {f'<h3>Data Quality Issues</h3><div class="issue-list">{issues_html}</div>' if issues_html else '<p>✅ No significant data quality issues identified.</p>'}
        </div>
        """

    def _build_recommendations_section(self, validation_results: Dict[str, Any]) -> str:
        """Build recommendations section of HTML report."""

        recommendations = validation_results.get('recommendations', [])
        warnings = validation_results.get('warnings', [])

        recommendations_html = ""
        for i, rec in enumerate(recommendations, 1):
            recommendations_html += f"""
            <div class="recommendation">
                <strong>Recommendation {i}:</strong> {rec}
            </div>
            """

        warnings_html = ""
        for warning in warnings[:10]:  # Show top 10 warnings
            warnings_html += f'<div class="issue-item severity-medium">{warning}</div>'

        return f"""
        <div class="section">
            <h2>💡 Recommendations & Actions</h2>

            <h3>Key Recommendations</h3>
            {recommendations_html or '<p>✅ No specific recommendations at this time. The analysis meets all validation criteria.</p>'}

            {f'<h3>Warnings ({len(warnings)} total)</h3><div class="issue-list">{warnings_html}</div>' if warnings else ''}
        </div>
        """

    def _count_segments_needing_attention(self, validation_results: Dict[str, Any]) -> int:
        """Count segments that need attention based on validation results."""

        segments_needing_attention = set()

        # Add segments with score validity issues
        for segment_name, validity in validation_results.get('score_validity', {}).items():
            if not validity.get('valid', True):
                segments_needing_attention.add(segment_name)

        # Add segments with business logic violations
        for segment_name, compliance in validation_results.get('business_logic_compliance', {}).items():
            if not compliance.get('compliant', True):
                segments_needing_attention.add(segment_name)

        # Add segments with low data quality
        for segment_name, quality in validation_results.get('data_quality_assessment', {}).items():
            if quality.get('quality_score', 1.0) < 0.7:
                segments_needing_attention.add(segment_name)

        return len(segments_needing_attention)

    def _assess_overall_data_completeness(self, validation_results: Dict[str, Any]) -> str:
        """Assess overall data completeness across segments."""

        quality_assessments = validation_results.get('data_quality_assessment', {})
        if not quality_assessments:
            return "Unknown"

        quality_scores = [assessment.get('quality_score', 0.0) for assessment in quality_assessments.values()]
        avg_quality = np.mean(quality_scores)

        if avg_quality >= 0.9:
            return "Excellent"
        elif avg_quality >= 0.7:
            return "Good"
        elif avg_quality >= 0.5:
            return "Fair"
        else:
            return "Poor"

    def _assess_score_consistency(self, validation_results: Dict[str, Any]) -> str:
        """Assess score consistency across segments."""

        statistical_validity = validation_results.get('statistical_validity', {})
        distribution = statistical_validity.get('distribution_analysis', {})

        std_score = distribution.get('std', 0.0)

        if std_score <= 0.1:
            return "Very Consistent"
        elif std_score <= 0.2:
            return "Consistent"
        elif std_score <= 0.3:
            return "Moderately Consistent"
        else:
            return "Variable"

    def _assess_business_alignment(self, validation_results: Dict[str, Any]) -> str:
        """Assess business logic alignment."""

        total_violations = sum(
            len(compliance.get('violations', []))
            for compliance in validation_results.get('business_logic_compliance', {}).values()
        )

        if total_violations == 0:
            return "Fully Aligned"
        elif total_violations <= 2:
            return "Mostly Aligned"
        elif total_violations <= 5:
            return "Partially Aligned"
        else:
            return "Needs Review"

    def _identify_critical_issues(self, validation_results: Dict[str, Any]) -> List[str]:
        """Identify critical issues requiring immediate attention."""

        critical_issues = []

        # Check for invalid overall validation
        if not validation_results.get('overall_valid', True):
            critical_issues.append("Overall validation failed - manual review required")

        # Check for high number of business violations
        total_violations = sum(
            len(compliance.get('violations', []))
            for compliance in validation_results.get('business_logic_compliance', {}).values()
        )

        if total_violations > 5:
            critical_issues.append(f"High number of business logic violations ({total_violations})")

        # Check for poor data quality
        quality_assessments = validation_results.get('data_quality_assessment', {})
        if quality_assessments:
            poor_quality_segments = sum(
                1 for assessment in quality_assessments.values()
                if assessment.get('quality_score', 1.0) < 0.5
            )

            if poor_quality_segments > len(quality_assessments) * 0.3:
                critical_issues.append("More than 30% of segments have poor data quality")

        return critical_issues

    def _get_approval_recommendation(self, overall_valid: bool, avg_confidence: float, score_issues: int) -> str:
        """Get approval recommendation based on validation results."""

        if overall_valid and avg_confidence > 0.8 and score_issues == 0:
            return "Approve for production deployment"
        elif overall_valid and avg_confidence > 0.7:
            return "Approve with monitoring - watch for performance indicators"
        elif overall_valid:
            return "Conditional approval - address confidence issues before full deployment"
        else:
            return "Do not approve - address validation issues before deployment"

    def _analyze_score_validity(self, validation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze score validity in detail."""

        score_validity = validation_results.get('score_validity', {})

        total_segments = len(score_validity)
        valid_segments = sum(1 for validity in score_validity.values() if validity.get('valid', True))
        total_issues = sum(len(validity.get('issues', [])) for validity in score_validity.values())

        return {
            'total_segments': total_segments,
            'valid_segments': valid_segments,
            'invalid_segments': total_segments - valid_segments,
            'validity_rate': valid_segments / total_segments if total_segments > 0 else 0.0,
            'total_issues': total_issues,
            'average_issues_per_segment': total_issues / total_segments if total_segments > 0 else 0.0
        }

    def _analyze_business_logic(self, validation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze business logic compliance in detail."""

        business_compliance = validation_results.get('business_logic_compliance', {})

        total_segments = len(business_compliance)
        compliant_segments = sum(1 for compliance in business_compliance.values() if compliance.get('compliant', True))
        total_violations = sum(len(compliance.get('violations', [])) for compliance in business_compliance.values())

        return {
            'total_segments': total_segments,
            'compliant_segments': compliant_segments,
            'non_compliant_segments': total_segments - compliant_segments,
            'compliance_rate': compliant_segments / total_segments if total_segments > 0 else 0.0,
            'total_violations': total_violations,
            'average_violations_per_segment': total_violations / total_segments if total_segments > 0 else 0.0
        }

    def _analyze_statistical_properties(self, validation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze statistical properties in detail."""

        return validation_results.get('statistical_validity', {})

    def _analyze_data_quality(self, validation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze data quality in detail."""

        data_quality = validation_results.get('data_quality_assessment', {})

        if not data_quality:
            return {'no_data': True}

        quality_scores = [assessment.get('quality_score', 0.0) for assessment in data_quality.values()]
        total_issues = sum(len(assessment.get('issues', [])) for assessment in data_quality.values())

        return {
            'total_segments': len(data_quality),
            'average_quality_score': np.mean(quality_scores),
            'min_quality_score': min(quality_scores),
            'max_quality_score': max(quality_scores),
            'quality_std': np.std(quality_scores),
            'total_issues': total_issues,
            'segments_with_issues': sum(1 for assessment in data_quality.values() if assessment.get('issues'))
        }

    def _list_validation_methods(self) -> List[str]:
        """List validation methods used."""

        return [
            "Score range validation (0-1 bounds)",
            "Business logic rule compliance",
            "Statistical distribution analysis",
            "Data quality assessment",
            "Cross-dimensional consistency checks",
            "Confidence level validation",
            "Aggregation method verification"
        ]

    def _get_validation_thresholds(self) -> Dict[str, Any]:
        """Get validation threshold parameters."""

        return {
            'score_bounds': {'min': 0.0, 'max': 1.0},
            'confidence_thresholds': {'minimum': 0.5, 'good': 0.7, 'excellent': 0.9},
            'data_quality_thresholds': {'poor': 0.5, 'fair': 0.7, 'good': 0.9},
            'business_logic_thresholds': {'high_value_min_profitability': 0.6, 'engaged_min_conversion': 0.5}
        }

    def _list_known_limitations(self) -> List[str]:
        """List known limitations of the validation framework."""

        return [
            "Validation assumes normal distribution for statistical tests",
            "Business logic rules are based on heuristics and may need domain expert review",
            "Small sample sizes (< 100) may have reduced validation accuracy",
            "Cross-segment dependencies are not fully captured in current validation",
            "Real-world performance may vary from modeled predictions"
        ]

    def _categorize_recommendations(self, validation_results: Dict[str, Any], category: str) -> List[str]:
        """Categorize recommendations by urgency/timeline."""

        all_recommendations = validation_results.get('recommendations', [])

        # Simple keyword-based categorization
        if category == 'immediate':
            return [rec for rec in all_recommendations if any(word in rec.lower() for word in ['critical', 'immediate', 'urgent', 'fix'])]
        elif category == 'short_term':
            return [rec for rec in all_recommendations if any(word in rec.lower() for word in ['improve', 'enhance', 'adjust', 'review'])]
        elif category == 'long_term':
            return [rec for rec in all_recommendations if any(word in rec.lower() for word in ['consider', 'explore', 'future', 'long-term'])]
        else:
            return all_recommendations