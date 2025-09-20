"""
Configuration Management
Loads and manages configuration from YAML files.
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class UniverseConfig:
    """Configuration for universe definition."""
    lookback_days: int = 7
    cart_abandonment_filter: Dict[str, Any] = None

    def __post_init__(self):
        if self.cart_abandonment_filter is None:
            self.cart_abandonment_filter = {
                'enabled': True,
                'exclude_test_accounts': True,
                'exclude_employees': True,
                'min_cart_value': 10.0
            }


@dataclass
class ConstraintsConfig:
    """Configuration for business constraints."""
    min_segment_size: int = 500
    max_segment_size: int = 20000
    merge_undersized_segments: bool = True
    split_oversized_segments: bool = True


@dataclass
class ScoringConfig:
    """Configuration for scoring weights and parameters."""
    overall_weights: Dict[str, float] = None
    conversion_potential: Dict[str, Any] = None
    profitability: Dict[str, Any] = None
    lift_estimation: Dict[str, Any] = None

    def __post_init__(self):
        if self.overall_weights is None:
            self.overall_weights = {
                'conversion_potential': 0.35,
                'profitability': 0.30,
                'lift_vs_control': 0.20,
                'size_factor': 0.10,
                'strategic_fit': 0.05
            }


class Config:
    """Main configuration class that loads and manages all configuration settings."""

    def __init__(self, config_path: str = "config/segmentation_rules.yaml"):
        """
        Initialize configuration from YAML files.

        Args:
            config_path: Path to main segmentation rules configuration file
        """
        self.config_path = Path(config_path)
        self.config_dir = self.config_path.parent

        # Load main configuration
        self.segmentation_config = self._load_yaml(self.config_path)

        # Load related configurations
        self.scoring_config = self._load_yaml(self.config_dir / "scoring_weights.yaml")
        self.constraints_config = self._load_yaml(self.config_dir / "constraints.yaml")

        # Parse into structured objects
        self.universe = self._parse_universe_config()
        self.constraints = self._parse_constraints_config()
        self.scoring = self._parse_scoring_config()

    def _load_yaml(self, file_path: Path) -> Dict[str, Any]:
        """Load YAML configuration file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {file_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in {file_path}: {e}")

    def _parse_universe_config(self) -> UniverseConfig:
        """Parse universe configuration."""
        universe_data = self.segmentation_config.get('universe', {})
        return UniverseConfig(
            lookback_days=universe_data.get('lookback_days', 7),
            cart_abandonment_filter=universe_data.get('cart_abandonment_filter', {})
        )

    def _parse_constraints_config(self) -> ConstraintsConfig:
        """Parse constraints configuration."""
        constraints_data = self.constraints_config.get('segment_size', {})
        business_rules = self.segmentation_config.get('business_rules', {})

        return ConstraintsConfig(
            min_segment_size=constraints_data.get('min_size', business_rules.get('min_segment_size', 500)),
            max_segment_size=constraints_data.get('max_size', business_rules.get('max_segment_size', 20000)),
            merge_undersized_segments=business_rules.get('merge_undersized_segments', True),
            split_oversized_segments=business_rules.get('split_oversized_segments', True)
        )

    def _parse_scoring_config(self) -> ScoringConfig:
        """Parse scoring configuration."""
        return ScoringConfig(
            overall_weights=self.scoring_config.get('overall_weights', {}),
            conversion_potential=self.scoring_config.get('conversion_potential', {}),
            profitability=self.scoring_config.get('profitability', {}),
            lift_estimation=self.scoring_config.get('lift_estimation', {})
        )

    @property
    def segmentation_rules(self) -> Dict[str, Any]:
        """Get segmentation rules."""
        return self.segmentation_config.get('segments', {})

    @property
    def primary_splits(self) -> Dict[str, Any]:
        """Get primary split thresholds."""
        return self.segmentation_config.get('primary_splits', {})

    @property
    def secondary_splits(self) -> Dict[str, Any]:
        """Get secondary split thresholds."""
        return self.segmentation_config.get('secondary_splits', {})

    @property
    def data_quality_rules(self) -> Dict[str, Any]:
        """Get data quality validation rules."""
        return self.segmentation_config.get('data_quality', {})

    @property
    def required_fields(self) -> list:
        """Get list of required fields."""
        return self.data_quality_rules.get('required_fields', [
            'user_id', 'avg_order_value', 'engagement_score',
            'cart_abandoned_date', 'total_orders'
        ])

    @property
    def output_config(self) -> Dict[str, Any]:
        """Get output configuration."""
        return self.segmentation_config.get('output', {})

    def get_segment_definition(self, segment_name: str) -> Optional[Dict[str, Any]]:
        """
        Get definition for a specific segment.

        Args:
            segment_name: Name of the segment

        Returns:
            Segment definition dictionary or None if not found
        """
        return self.segmentation_rules.get(segment_name)

    def get_aov_thresholds(self) -> Dict[str, float]:
        """Get AOV thresholds for segmentation."""
        aov_config = self.primary_splits.get('avg_order_value', {})
        return {
            'high_threshold': aov_config.get('high_threshold', 3000.0),
            'mid_threshold': aov_config.get('mid_threshold', 1000.0)
        }

    def get_engagement_thresholds(self) -> Dict[str, float]:
        """Get engagement thresholds for segmentation."""
        engagement_config = self.secondary_splits.get('engagement_score', {})
        return {
            'high_threshold': engagement_config.get('high_threshold', 0.7),
            'mid_threshold': engagement_config.get('mid_threshold', 0.5)
        }

    def validate_config(self) -> bool:
        """
        Validate configuration consistency and completeness.

        Returns:
            True if configuration is valid, raises ValueError otherwise
        """
        # Check required sections
        required_sections = ['universe', 'segments', 'business_rules']
        for section in required_sections:
            if section not in self.segmentation_config:
                raise ValueError(f"Missing required configuration section: {section}")

        # Validate weights sum to 1.0
        weights = self.scoring.overall_weights
        total_weight = sum(weights.values())
        if abs(total_weight - 1.0) > 0.01:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total_weight}")

        # Validate thresholds are reasonable
        aov_thresholds = self.get_aov_thresholds()
        if aov_thresholds['high_threshold'] <= aov_thresholds['mid_threshold']:
            raise ValueError("AOV high_threshold must be greater than mid_threshold")

        engagement_thresholds = self.get_engagement_thresholds()
        if engagement_thresholds['high_threshold'] <= engagement_thresholds['mid_threshold']:
            raise ValueError("Engagement high_threshold must be greater than mid_threshold")

        # Validate size constraints
        if self.constraints.min_segment_size >= self.constraints.max_segment_size:
            raise ValueError("min_segment_size must be less than max_segment_size")

        return True

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary for serialization."""
        return {
            'segmentation_config': self.segmentation_config,
            'scoring_config': self.scoring_config,
            'constraints_config': self.constraints_config,
            'config_path': str(self.config_path)
        }