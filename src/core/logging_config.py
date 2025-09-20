"""
Logging Configuration
Sets up structured logging for the MECE segmentation system.
"""

import logging
import logging.config
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    format_type: str = "detailed"
) -> None:
    """
    Set up logging configuration for the application.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file path to write logs to
        format_type: Type of formatting (simple, detailed, json)
    """
    # Create logs directory if logging to file
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

    # Define log formats
    formats = {
        'simple': '%(levelname)s - %(message)s',
        'detailed': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        'json': '{"timestamp": "%(asctime)s", "logger": "%(name)s", "level": "%(levelname)s", "message": "%(message)s"}'
    }

    # Configure logging
    config = {
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            'default': {
                'format': formats.get(format_type, formats['detailed']),
                'datefmt': '%Y-%m-%d %H:%M:%S'
            }
        },
        'handlers': {
            'console': {
                'class': 'logging.StreamHandler',
                'level': level,
                'formatter': 'default',
                'stream': sys.stdout
            }
        },
        'loggers': {
            'src': {
                'level': level,
                'handlers': ['console'],
                'propagate': False
            },
            'root': {
                'level': level,
                'handlers': ['console']
            }
        }
    }

    # Add file handler if specified
    if log_file:
        config['handlers']['file'] = {
            'class': 'logging.handlers.RotatingFileHandler',
            'level': level,
            'formatter': 'default',
            'filename': log_file,
            'maxBytes': 10485760,  # 10MB
            'backupCount': 5
        }
        # Add file handler to all loggers
        config['loggers']['src']['handlers'].append('file')
        config['loggers']['root']['handlers'].append('file')

    logging.config.dictConfig(config)


class SegmentationLogger:
    """Custom logger for segmentation pipeline with structured logging."""

    def __init__(self, name: str):
        """
        Initialize segmentation logger.

        Args:
            name: Logger name (usually __name__)
        """
        self.logger = logging.getLogger(name)

    def log_pipeline_start(self, data_path: str, config_path: str) -> None:
        """Log pipeline start with context."""
        self.logger.info(
            f"Starting MECE segmentation pipeline - Data: {data_path}, Config: {config_path}"
        )

    def log_data_loaded(self, records: int, file_path: str) -> None:
        """Log data loading completion."""
        self.logger.info(f"Data loaded successfully - {records} records from {file_path}")

    def log_universe_defined(self, universe_size: int, original_size: int) -> None:
        """Log universe definition results."""
        filtered_out = original_size - universe_size
        filter_rate = (filtered_out / original_size) * 100 if original_size > 0 else 0
        self.logger.info(
            f"Universe defined - {universe_size} users ({filtered_out} filtered out, {filter_rate:.1f}%)"
        )

    def log_segmentation_results(self, segments: list) -> None:
        """Log segmentation results."""
        total_users = sum(len(segment.get('user_ids', [])) for segment in segments)
        segment_sizes = [len(segment.get('user_ids', [])) for segment in segments]
        avg_size = sum(segment_sizes) / len(segment_sizes) if segment_sizes else 0

        self.logger.info(
            f"Segmentation completed - {len(segments)} segments created, "
            f"{total_users} total users, avg segment size: {avg_size:.0f}"
        )

        # Log individual segment sizes
        for i, segment in enumerate(segments):
            name = segment.get('name', f'Segment_{i+1}')
            size = len(segment.get('user_ids', []))
            self.logger.debug(f"Segment '{name}': {size} users")

    def log_mece_validation(self, is_valid: bool, details: Dict[str, Any]) -> None:
        """Log MECE validation results."""
        if is_valid:
            self.logger.info("MECE validation passed - segments are mutually exclusive and collectively exhaustive")
        else:
            errors = details.get('errors', [])
            self.logger.error(f"MECE validation failed - {len(errors)} errors: {errors}")

    def log_scoring_completion(self, segments: list) -> None:
        """Log scoring completion with summary stats."""
        if not segments:
            self.logger.warning("No segments to score")
            return

        scores = [segment.get('overall_score', 0) for segment in segments]
        avg_score = sum(scores) / len(scores)
        max_score = max(scores)
        min_score = min(scores)

        self.logger.info(
            f"Scoring completed - avg score: {avg_score:.3f}, "
            f"range: {min_score:.3f} to {max_score:.3f}"
        )

    def log_constraint_violation(self, segment_name: str, violation_type: str, details: str) -> None:
        """Log constraint violations."""
        self.logger.warning(f"Constraint violation in '{segment_name}' - {violation_type}: {details}")

    def log_performance_metric(self, operation: str, duration_seconds: float, records_processed: int = None) -> None:
        """Log performance metrics."""
        if records_processed:
            rate = records_processed / duration_seconds if duration_seconds > 0 else 0
            self.logger.info(
                f"Performance - {operation}: {duration_seconds:.2f}s "
                f"({records_processed} records, {rate:.0f} records/sec)"
            )
        else:
            self.logger.info(f"Performance - {operation}: {duration_seconds:.2f}s")

    def log_export_completion(self, file_path: str, format_type: str, segments: int) -> None:
        """Log export completion."""
        self.logger.info(f"Export completed - {segments} segments exported to {file_path} ({format_type})")

    def log_error_with_context(self, error: Exception, operation: str, context: Dict[str, Any] = None) -> None:
        """Log errors with context information."""
        context_str = f" Context: {context}" if context else ""
        self.logger.error(f"Error in {operation}: {str(error)}{context_str}", exc_info=True)

    def log_data_quality_issue(self, issue_type: str, field: str, affected_records: int, total_records: int) -> None:
        """Log data quality issues."""
        percentage = (affected_records / total_records) * 100 if total_records > 0 else 0
        self.logger.warning(
            f"Data quality issue - {issue_type} in '{field}': "
            f"{affected_records}/{total_records} records ({percentage:.1f}%)"
        )

    def log_configuration_loaded(self, config_path: str, sections: list) -> None:
        """Log configuration loading."""
        self.logger.info(f"Configuration loaded from {config_path} - sections: {', '.join(sections)}")


def get_logger(name: str) -> SegmentationLogger:
    """
    Get a segmentation logger instance.

    Args:
        name: Logger name (usually __name__)

    Returns:
        SegmentationLogger instance
    """
    return SegmentationLogger(name)


class TimingContext:
    """Context manager for timing operations."""

    def __init__(self, logger: SegmentationLogger, operation: str, records: int = None):
        """
        Initialize timing context.

        Args:
            logger: Logger instance
            operation: Name of the operation being timed
            records: Number of records being processed (optional)
        """
        self.logger = logger
        self.operation = operation
        self.records = records
        self.start_time = None

    def __enter__(self):
        """Start timing."""
        self.start_time = datetime.now()
        self.logger.logger.debug(f"Starting {self.operation}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """End timing and log results."""
        if self.start_time:
            duration = (datetime.now() - self.start_time).total_seconds()
            if exc_type is None:
                self.logger.log_performance_metric(self.operation, duration, self.records)
            else:
                self.logger.logger.error(f"{self.operation} failed after {duration:.2f}s")


# Default logging setup
def configure_default_logging():
    """Configure default logging for the application."""
    setup_logging(
        level="INFO",
        log_file="logs/mece_segmentation.log",
        format_type="detailed"
    )