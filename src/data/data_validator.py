"""
Data Validator Module
Validates and cleans cart abandoner data for segmentation.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime, timedelta
import re

from ..core.config import Config
from ..core.logging_config import get_logger, TimingContext


class DataQualityChecker:
    """Checks data quality and identifies issues."""

    def __init__(self, config: Config):
        """
        Initialize data quality checker.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

    def check_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Comprehensive data quality assessment.

        Args:
            df: DataFrame to assess

        Returns:
            Dictionary containing quality assessment results
        """
        self.logger.logger.info("Starting comprehensive data quality assessment")

        quality_report = {
            'total_records': len(df),
            'total_columns': len(df.columns),
            'issues': [],
            'warnings': [],
            'recommendations': []
        }

        # Check missing values
        quality_report.update(self._check_missing_values(df))

        # Check data types
        quality_report.update(self._check_data_types(df))

        # Check value ranges
        quality_report.update(self._check_value_ranges(df))

        # Check business logic consistency
        quality_report.update(self._check_business_logic(df))

        # Check for outliers
        quality_report.update(self._check_outliers(df))

        # Generate overall quality score
        quality_report['quality_score'] = self._calculate_quality_score(quality_report)

        self.logger.logger.info(f"Data quality assessment completed. Score: {quality_report['quality_score']:.2f}/10")

        return quality_report

    def _check_missing_values(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Check for missing values and assess impact."""
        missing_data = df.isnull().sum()
        missing_pct = (missing_data / len(df)) * 100

        issues = []
        warnings = []

        required_fields = self.config.required_fields
        for field in required_fields:
            if field in df.columns:
                missing_count = missing_data[field]
                missing_percent = missing_pct[field]

                if missing_count > 0:
                    if missing_percent > 10:  # More than 10% missing
                        issues.append(f"High missing rate in required field '{field}': {missing_percent:.1f}%")
                    elif missing_percent > 5:  # 5-10% missing
                        warnings.append(f"Moderate missing rate in '{field}': {missing_percent:.1f}%")

        # Check critical fields
        critical_missing = []
        for field in ['user_id', 'avg_order_value', 'engagement_score']:
            if field in df.columns and missing_data[field] > 0:
                critical_missing.append(field)

        if critical_missing:
            issues.append(f"Missing values in critical fields: {critical_missing}")

        return {
            'missing_values': missing_data.to_dict(),
            'missing_percentages': missing_pct.to_dict(),
            'critical_missing_fields': critical_missing
        }

    def _check_data_types(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Check data types and identify inconsistencies."""
        issues = []
        warnings = []

        # Expected data types
        expected_types = {
            'user_id': 'object',
            'avg_order_value': ['float64', 'int64'],
            'engagement_score': 'float64',
            'total_orders': 'int64',
            'cart_abandoned_date': 'datetime64[ns]'
        }

        type_issues = {}
        for field, expected in expected_types.items():
            if field in df.columns:
                actual_type = str(df[field].dtype)
                if isinstance(expected, list):
                    if actual_type not in expected:
                        type_issues[field] = {'expected': expected, 'actual': actual_type}
                else:
                    if actual_type != expected:
                        type_issues[field] = {'expected': expected, 'actual': actual_type}

        if type_issues:
            issues.append(f"Data type mismatches: {type_issues}")

        return {
            'data_types': df.dtypes.astype(str).to_dict(),
            'type_issues': type_issues
        }

    def _check_value_ranges(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Check for values outside expected ranges."""
        issues = []
        warnings = []
        range_violations = {}

        # Define expected ranges
        value_ranges = self.config.data_quality_rules.get('validation_rules', {})

        for field, range_config in value_ranges.items():
            if field in df.columns:
                field_data = df[field].dropna()
                if len(field_data) == 0:
                    continue

                min_val = range_config.get('min')
                max_val = range_config.get('max')

                violations = []
                if min_val is not None:
                    below_min = (field_data < min_val).sum()
                    if below_min > 0:
                        violations.append(f"{below_min} values below minimum {min_val}")

                if max_val is not None:
                    above_max = (field_data > max_val).sum()
                    if above_max > 0:
                        violations.append(f"{above_max} values above maximum {max_val}")

                if violations:
                    range_violations[field] = violations

        if range_violations:
            issues.append(f"Range violations detected: {range_violations}")

        return {
            'range_violations': range_violations
        }

    def _check_business_logic(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Check business logic consistency."""
        issues = []
        warnings = []
        logic_violations = []

        # Check if engagement score aligns with behavioral metrics
        if all(col in df.columns for col in ['engagement_score', 'email_open_rate', 'site_visits_30d']):
            # High engagement should correlate with email opens and site visits
            high_engagement = df['engagement_score'] > 0.7
            low_email_opens = df['email_open_rate'] < 0.3
            low_site_visits = df['site_visits_30d'] < 5

            inconsistent = high_engagement & (low_email_opens | low_site_visits)
            if inconsistent.sum() > 0:
                logic_violations.append(f"{inconsistent.sum()} users with high engagement but low activity metrics")

        # Check AOV vs cart value consistency
        if all(col in df.columns for col in ['avg_order_value', 'cart_value']):
            # Cart value shouldn't be consistently much higher than AOV
            high_cart_vs_aov = df['cart_value'] > (df['avg_order_value'] * 2)
            if high_cart_vs_aov.sum() > len(df) * 0.1:  # More than 10%
                warnings.append(f"{high_cart_vs_aov.sum()} users with cart value >2x their AOV")

        # Check profitability vs AOV alignment
        if all(col in df.columns for col in ['profitability_score', 'avg_order_value']):
            high_aov_low_profit = (df['avg_order_value'] > 2000) & (df['profitability_score'] < 0.3)
            if high_aov_low_profit.sum() > 0:
                warnings.append(f"{high_aov_low_profit.sum()} high-AOV users with low profitability")

        return {
            'business_logic_violations': logic_violations
        }

    def _check_outliers(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Identify statistical outliers."""
        numeric_columns = ['avg_order_value', 'customer_lifetime_value', 'cart_value', 'total_orders']
        outliers = {}

        for col in numeric_columns:
            if col in df.columns:
                data = df[col].dropna()
                if len(data) < 10:  # Need minimum data points
                    continue

                # Use IQR method
                Q1 = data.quantile(0.25)
                Q3 = data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR

                outlier_mask = (data < lower_bound) | (data > upper_bound)
                outlier_count = outlier_mask.sum()

                if outlier_count > 0:
                    outlier_pct = (outlier_count / len(data)) * 100
                    outliers[col] = {
                        'count': outlier_count,
                        'percentage': outlier_pct,
                        'bounds': {'lower': lower_bound, 'upper': upper_bound}
                    }

        return {
            'outliers': outliers
        }

    def _calculate_quality_score(self, quality_report: Dict[str, Any]) -> float:
        """Calculate overall data quality score (0-10)."""
        score = 10.0

        # Deduct for missing values in critical fields
        if quality_report.get('critical_missing_fields'):
            score -= 3.0

        # Deduct for issues
        issue_count = len(quality_report.get('issues', []))
        score -= min(issue_count * 1.5, 4.0)

        # Deduct for warnings
        warning_count = len(quality_report.get('warnings', []))
        score -= min(warning_count * 0.5, 2.0)

        # Deduct for high missing rates
        missing_pct = quality_report.get('missing_percentages', {})
        high_missing_fields = [field for field, pct in missing_pct.items() if pct > 20]
        score -= len(high_missing_fields) * 0.5

        return max(score, 0.0)


class DataCleaner:
    """Cleans and fixes data quality issues."""

    def __init__(self, config: Config):
        """
        Initialize data cleaner.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

    def clean_data(self, df: pd.DataFrame, quality_report: Dict[str, Any]) -> pd.DataFrame:
        """
        Clean data based on quality assessment.

        Args:
            df: DataFrame to clean
            quality_report: Quality assessment results

        Returns:
            Cleaned DataFrame
        """
        self.logger.logger.info("Starting data cleaning process")

        cleaned_df = df.copy()

        with TimingContext(self.logger, "data_cleaning", len(df)):
            # Fix data types
            cleaned_df = self._fix_data_types(cleaned_df)

            # Handle missing values
            cleaned_df = self._handle_missing_values(cleaned_df)

            # Fix value ranges
            cleaned_df = self._fix_value_ranges(cleaned_df)

            # Remove invalid records
            cleaned_df = self._remove_invalid_records(cleaned_df)

            # Standardize formats
            cleaned_df = self._standardize_formats(cleaned_df)

        self.logger.logger.info(f"Data cleaning completed. Records: {len(df)} -> {len(cleaned_df)}")

        return cleaned_df

    def _fix_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fix data type issues."""
        # Convert date columns
        date_columns = ['cart_abandoned_date']
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')

        # Convert numeric columns
        numeric_columns = ['avg_order_value', 'engagement_score', 'profitability_score',
                          'customer_lifetime_value', 'cart_value', 'email_open_rate']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # Convert integer columns
        integer_columns = ['total_orders', 'site_visits_30d']
        for col in integer_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').astype('Int64')

        return df

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values with appropriate strategies."""
        # Strategy 1: Remove records missing critical fields
        critical_fields = ['user_id', 'avg_order_value', 'engagement_score']
        before_count = len(df)
        df = df.dropna(subset=[col for col in critical_fields if col in df.columns])
        removed = before_count - len(df)
        if removed > 0:
            self.logger.logger.info(f"Removed {removed} records with missing critical data")

        # Strategy 2: Impute missing values for non-critical fields
        if 'profitability_score' in df.columns:
            median_profitability = df['profitability_score'].median()
            df['profitability_score'].fillna(median_profitability, inplace=True)

        if 'email_open_rate' in df.columns:
            # Use industry average for missing email open rates
            df['email_open_rate'].fillna(0.25, inplace=True)

        if 'site_visits_30d' in df.columns:
            # Use median for missing site visits
            median_visits = df['site_visits_30d'].median()
            df['site_visits_30d'].fillna(median_visits, inplace=True)

        # Strategy 3: Forward fill for categorical data
        categorical_columns = ['region', 'primary_device', 'age_group']
        for col in categorical_columns:
            if col in df.columns:
                # Fill with mode (most common value)
                mode_value = df[col].mode().iloc[0] if not df[col].mode().empty else 'Unknown'
                df[col].fillna(mode_value, inplace=True)

        return df

    def _fix_value_ranges(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fix values outside expected ranges."""
        # Cap extreme values
        if 'avg_order_value' in df.columns:
            # Cap at reasonable upper bound
            df['avg_order_value'] = df['avg_order_value'].clip(upper=50000)

        if 'engagement_score' in df.columns:
            # Ensure engagement score is between 0 and 1
            df['engagement_score'] = df['engagement_score'].clip(lower=0, upper=1)

        if 'profitability_score' in df.columns:
            # Ensure profitability score is between 0 and 1
            df['profitability_score'] = df['profitability_score'].clip(lower=0, upper=1)

        if 'email_open_rate' in df.columns:
            # Ensure email open rate is between 0 and 1
            df['email_open_rate'] = df['email_open_rate'].clip(lower=0, upper=1)

        if 'cart_abandonment_rate' in df.columns:
            # Ensure cart abandonment rate is between 0 and 1
            df['cart_abandonment_rate'] = df['cart_abandonment_rate'].clip(lower=0, upper=1)

        return df

    def _remove_invalid_records(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove records that are clearly invalid."""
        initial_count = len(df)

        # Remove records with zero or negative AOV
        if 'avg_order_value' in df.columns:
            df = df[df['avg_order_value'] > 0]

        # Remove records with impossible dates
        if 'cart_abandoned_date' in df.columns:
            cutoff_date = datetime.now() + timedelta(days=1)  # Allow for timezone differences
            df = df[df['cart_abandoned_date'] <= cutoff_date]

            # Remove very old abandonments (beyond reasonable window)
            old_cutoff = datetime.now() - timedelta(days=365)
            df = df[df['cart_abandoned_date'] >= old_cutoff]

        # Remove records with invalid user IDs
        if 'user_id' in df.columns:
            # Remove empty user IDs
            df = df[df['user_id'].notna() & (df['user_id'] != '')]

        removed = initial_count - len(df)
        if removed > 0:
            self.logger.logger.info(f"Removed {removed} invalid records")

        return df

    def _standardize_formats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize data formats."""
        # Standardize user IDs (ensure string format)
        if 'user_id' in df.columns:
            df['user_id'] = df['user_id'].astype(str)

        # Standardize categorical values
        if 'region' in df.columns:
            df['region'] = df['region'].str.title()

        if 'primary_device' in df.columns:
            df['primary_device'] = df['primary_device'].str.title()

        if 'preferred_category' in df.columns:
            df['preferred_category'] = df['preferred_category'].str.title()

        return df


class DataValidator:
    """Main data validator that orchestrates quality checking and cleaning."""

    def __init__(self, config: Config):
        """
        Initialize data validator.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)
        self.quality_checker = DataQualityChecker(config)
        self.data_cleaner = DataCleaner(config)

    def validate_and_clean(self, df: pd.DataFrame, strict_mode: bool = False) -> pd.DataFrame:
        """
        Validate data quality and clean issues.

        Args:
            df: DataFrame to validate and clean
            strict_mode: If True, raise errors for quality issues

        Returns:
            Cleaned and validated DataFrame

        Raises:
            ValueError: If data quality is too poor and strict_mode is True
        """
        self.logger.logger.info("Starting data validation and cleaning")

        # Step 1: Quality assessment
        quality_report = self.quality_checker.check_data_quality(df)

        # Step 2: Check if quality is acceptable
        if strict_mode and quality_report['quality_score'] < 6.0:
            issues = quality_report.get('issues', [])
            raise ValueError(f"Data quality too poor (score: {quality_report['quality_score']:.1f}). Issues: {issues}")

        # Step 3: Clean the data
        cleaned_df = self.data_cleaner.clean_data(df, quality_report)

        # Step 4: Final validation
        final_quality = self.quality_checker.check_data_quality(cleaned_df)

        self.logger.logger.info(
            f"Validation completed. Quality improved: {quality_report['quality_score']:.1f} � {final_quality['quality_score']:.1f}"
        )

        # Log any remaining issues
        if final_quality.get('issues'):
            for issue in final_quality['issues']:
                self.logger.logger.warning(f"Remaining issue: {issue}")

        return cleaned_df

    def get_validation_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get a summary of data validation results.

        Args:
            df: DataFrame to summarize

        Returns:
            Validation summary dictionary
        """
        quality_report = self.quality_checker.check_data_quality(df)

        return {
            'total_records': len(df),
            'quality_score': quality_report['quality_score'],
            'issues_count': len(quality_report.get('issues', [])),
            'warnings_count': len(quality_report.get('warnings', [])),
            'missing_data_summary': quality_report.get('missing_percentages', {}),
            'outliers_summary': quality_report.get('outliers', {}),
            'recommendations': quality_report.get('recommendations', [])
        }