"""
Data Loader Module
Handles loading and initial processing of cart abandoner data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
import logging

from ..core.config import Config
from ..core.logging_config import get_logger, TimingContext


class UniverseDefiner:
    """Defines the cart abandoner universe based on business rules."""

    def __init__(self, config: Config):
        """
        Initialize universe definer.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

    def define_cart_abandoner_universe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter and define the cart abandoner universe.

        Args:
            df: Raw data DataFrame

        Returns:
            Filtered DataFrame containing the cart abandoner universe
        """
        original_size = len(df)
        self.logger.logger.info(f"Defining cart abandoner universe from {original_size} records")

        with TimingContext(self.logger, "universe_definition", original_size):
            # Apply time-based filter
            universe_df = self._apply_time_filter(df)

            # Apply business rules
            universe_df = self._apply_business_filters(universe_df)

            # Final validation
            universe_df = self._validate_universe(universe_df)

        self.logger.log_universe_defined(len(universe_df), original_size)
        return universe_df

    def _apply_time_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply time-based filtering for cart abandonment window."""
        if 'cart_abandoned_date' not in df.columns:
            raise ValueError("Missing required column: cart_abandoned_date")

        # Convert to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(df['cart_abandoned_date']):
            df['cart_abandoned_date'] = pd.to_datetime(df['cart_abandoned_date'])

        # Calculate the cutoff date
        lookback_days = self.config.universe.lookback_days
        cutoff_date = datetime.now() - timedelta(days=lookback_days)

        # Filter for cart abandoners within the lookback window
        time_filtered = df[df['cart_abandoned_date'] >= cutoff_date].copy()

        self.logger.logger.debug(
            f"Time filter applied: {len(time_filtered)} records within {lookback_days} days"
        )

        return time_filtered

    def _apply_business_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply business rule filters."""
        filter_config = self.config.universe.cart_abandonment_filter

        if not filter_config.get('enabled', True):
            return df

        filtered_df = df.copy()

        # Minimum cart value filter
        min_cart_value = filter_config.get('min_cart_value', 0)
        if min_cart_value > 0 and 'cart_value' in filtered_df.columns:
            initial_count = len(filtered_df)
            filtered_df = filtered_df[filtered_df['cart_value'] >= min_cart_value]
            removed = initial_count - len(filtered_df)
            if removed > 0:
                self.logger.logger.debug(f"Removed {removed} records below min cart value ${min_cart_value}")

        # Exclude test accounts
        if filter_config.get('exclude_test_accounts', True):
            if 'user_id' in filtered_df.columns:
                initial_count = len(filtered_df)
                # Assume test accounts have 'TEST' in user_id
                filtered_df = filtered_df[~filtered_df['user_id'].str.contains('TEST', case=False, na=False)]
                removed = initial_count - len(filtered_df)
                if removed > 0:
                    self.logger.logger.debug(f"Removed {removed} test accounts")

        # Exclude employees (if employee field exists)
        if filter_config.get('exclude_employees', True):
            if 'is_employee' in filtered_df.columns:
                initial_count = len(filtered_df)
                filtered_df = filtered_df[filtered_df['is_employee'] != True]
                removed = initial_count - len(filtered_df)
                if removed > 0:
                    self.logger.logger.debug(f"Removed {removed} employee accounts")

        return filtered_df

    def _validate_universe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate the final universe."""
        # Check for required fields
        required_fields = self.config.required_fields
        missing_fields = [field for field in required_fields if field not in df.columns]

        if missing_fields:
            raise ValueError(f"Missing required fields in universe: {missing_fields}")

        # Remove records with missing critical data
        initial_count = len(df)
        df_cleaned = df.dropna(subset=required_fields[:3])  # user_id, avg_order_value, engagement_score
        removed = initial_count - len(df_cleaned)

        if removed > 0:
            self.logger.logger.warning(f"Removed {removed} records with missing critical data")

        return df_cleaned


class DataLoader:
    """Main data loader class for cart abandoner data."""

    def __init__(self, config: Config):
        """
        Initialize data loader.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)
        self.universe_definer = UniverseDefiner(config)

    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load cart abandoner data from file.

        Args:
            file_path: Path to the data file (CSV, JSON, or Parquet)

        Returns:
            Loaded DataFrame

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is not supported or data is invalid
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")

        self.logger.logger.info(f"Loading data from {file_path}")

        with TimingContext(self.logger, "data_loading"):
            # Load based on file extension
            if file_path.suffix.lower() == '.csv':
                df = self._load_csv(file_path)
            elif file_path.suffix.lower() == '.json':
                df = self._load_json(file_path)
            elif file_path.suffix.lower() in ['.parquet', '.pqt']:
                df = self._load_parquet(file_path)
            else:
                raise ValueError(f"Unsupported file format: {file_path.suffix}")

            # Basic data validation
            df = self._validate_loaded_data(df)

        self.logger.log_data_loaded(len(df), str(file_path))
        return df

    def _load_csv(self, file_path: Path) -> pd.DataFrame:
        """Load data from CSV file."""
        try:
            # Try to infer data types
            df = pd.read_csv(
                file_path,
                parse_dates=['cart_abandoned_date'] if 'cart_abandoned_date' in pd.read_csv(file_path, nrows=1).columns else None,
                dtype_backend='numpy_nullable'
            )
            return df
        except Exception as e:
            raise ValueError(f"Error loading CSV file {file_path}: {str(e)}")

    def _load_json(self, file_path: Path) -> pd.DataFrame:
        """Load data from JSON file."""
        try:
            df = pd.read_json(file_path, dtype_backend='numpy_nullable')
            if 'cart_abandoned_date' in df.columns:
                df['cart_abandoned_date'] = pd.to_datetime(df['cart_abandoned_date'])
            return df
        except Exception as e:
            raise ValueError(f"Error loading JSON file {file_path}: {str(e)}")

    def _load_parquet(self, file_path: Path) -> pd.DataFrame:
        """Load data from Parquet file."""
        try:
            df = pd.read_parquet(file_path)
            return df
        except Exception as e:
            raise ValueError(f"Error loading Parquet file {file_path}: {str(e)}")

    def _validate_loaded_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate loaded data basic structure."""
        if df.empty:
            raise ValueError("Loaded data is empty")

        # Check for user identifier column
        if 'user_id' not in df.columns:
            raise ValueError("Missing required column: user_id")

        # Check for duplicates
        if df['user_id'].duplicated().any():
            duplicate_count = df['user_id'].duplicated().sum()
            self.logger.logger.warning(f"Found {duplicate_count} duplicate user_ids, keeping first occurrence")
            df = df.drop_duplicates(subset=['user_id'], keep='first')

        # Log data overview
        self.logger.logger.info(f"Data overview: {len(df)} records, {len(df.columns)} columns")
        self.logger.logger.debug(f"Columns: {list(df.columns)}")

        return df

    def define_cart_abandoner_universe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Define the cart abandoner universe from loaded data.

        Args:
            df: Loaded DataFrame

        Returns:
            Filtered DataFrame representing the cart abandoner universe
        """
        return self.universe_definer.define_cart_abandoner_universe(df)

    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate summary statistics for the loaded data.

        Args:
            df: DataFrame to summarize

        Returns:
            Dictionary containing summary statistics
        """
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        categorical_columns = df.select_dtypes(include=['object', 'category']).columns

        summary = {
            'total_records': len(df),
            'total_columns': len(df.columns),
            'numeric_columns': len(numeric_columns),
            'categorical_columns': len(categorical_columns),
            'missing_data': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.astype(str).to_dict()
        }

        # Add numeric summaries
        if len(numeric_columns) > 0:
            summary['numeric_summary'] = df[numeric_columns].describe().to_dict()

        # Add categorical value counts for key fields
        key_categorical = ['preferred_category', 'region', 'age_group', 'primary_device']
        for col in key_categorical:
            if col in df.columns:
                summary[f'{col}_distribution'] = df[col].value_counts().head(10).to_dict()

        # Date range information
        if 'cart_abandoned_date' in df.columns:
            summary['date_range'] = {
                'earliest': df['cart_abandoned_date'].min(),
                'latest': df['cart_abandoned_date'].max(),
                'span_days': (df['cart_abandoned_date'].max() - df['cart_abandoned_date'].min()).days
            }

        return summary

    def save_processed_data(self, df: pd.DataFrame, output_path: str, format_type: str = 'csv') -> None:
        """
        Save processed data to file.

        Args:
            df: DataFrame to save
            output_path: Output file path
            format_type: Output format ('csv', 'json', 'parquet')
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        self.logger.logger.info(f"Saving processed data to {output_path} ({format_type})")

        try:
            if format_type.lower() == 'csv':
                df.to_csv(output_path, index=False)
            elif format_type.lower() == 'json':
                df.to_json(output_path, orient='records', date_format='iso')
            elif format_type.lower() == 'parquet':
                df.to_parquet(output_path, index=False)
            else:
                raise ValueError(f"Unsupported output format: {format_type}")

            self.logger.logger.info(f"Data saved successfully: {len(df)} records to {output_path}")

        except Exception as e:
            self.logger.log_error_with_context(
                e, "save_processed_data",
                {'output_path': str(output_path), 'format': format_type, 'records': len(df)}
            )
            raise