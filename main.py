"""
MECE Audience Segmentation - Main Entry Point

This is the main entry point for the MECE audience segmentation system.
Coordinates the entire segmentation pipeline from data loading to strategy output.
"""

import sys
import argparse
import logging
from pathlib import Path
from typing import Optional, Dict, Any

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.core.config import Config
from src.core.logging_config import setup_logging
from src.data.data_loader import DataLoader
from src.data.data_validator import DataValidator
from src.segmentation.mece_engine import MECESegmentationEngine
from src.scoring.score_calculator import ScoreCalculator
from src.output.report_generator import StrategyReportGenerator
from src.utils.mece_validator import MECEValidator


class MECESegmentationPipeline:
    """Main pipeline for MECE audience segmentation."""

    def __init__(self, config_path: str = "config/segmentation_rules.yaml"):
        """
        Initialize the segmentation pipeline.

        Args:
            config_path: Path to configuration file
        """
        self.config = Config(config_path)
        self.logger = logging.getLogger(__name__)

    def run_segmentation(self,
                        data_path: str,
                        output_path: str = "data/output/strategy_output.csv",
                        validate_only: bool = False) -> Dict[str, Any]:
        """
        Run the complete MECE segmentation pipeline.

        Args:
            data_path: Path to input cart abandoner data
            output_path: Path for strategy output file
            validate_only: If True, only validate MECE properties without scoring

        Returns:
            Dictionary containing segmentation results and validation status
        """
        self.logger.info("Starting MECE segmentation pipeline")

        try:
            # Step 1: Load and validate data
            self.logger.info("Loading cart abandoner data")
            data_loader = DataLoader(self.config)
            raw_data = data_loader.load_data(data_path)

            self.logger.info("Validating data quality")
            data_validator = DataValidator(self.config)
            validated_data = data_validator.validate_and_clean(raw_data)

            # Step 2: Define universe (7-day cart abandoners)
            universe = data_loader.define_cart_abandoner_universe(validated_data)
            self.logger.info(f"Cart abandoner universe defined: {len(universe)} users")

            # Step 3: Create MECE segments
            self.logger.info("Creating MECE segments")
            segmentation_engine = MECESegmentationEngine(self.config)
            segments = segmentation_engine.create_mece_segments(universe)

            # Step 4: Validate MECE properties
            self.logger.info("Validating MECE properties")
            mece_validator = MECEValidator()
            validation_results = mece_validator.validate_segments(segments, universe)

            if not validation_results['is_valid']:
                raise ValueError(f"MECE validation failed: {validation_results['errors']}")

            self.logger.info("MECE validation passed")

            # Step 5: Calculate scores (unless validate_only mode)
            if not validate_only:
                self.logger.info("Calculating segment scores")
                score_calculator = ScoreCalculator(self.config)
                scored_segments = score_calculator.calculate_all_scores(segments)

                # Step 6: Generate strategy report
                self.logger.info("Generating strategy report")
                report_generator = StrategyReportGenerator(self.config)
                strategy_report = report_generator.generate_comprehensive_output(scored_segments)

                # Step 7: Export results
                report_generator.export_to_csv(strategy_report, output_path)
                self.logger.info(f"Strategy report exported to {output_path}")

                return {
                    'status': 'success',
                    'segments_created': len(scored_segments),
                    'total_users': len(universe),
                    'validation_results': validation_results,
                    'strategy_report': strategy_report,
                    'output_path': output_path
                }
            else:
                return {
                    'status': 'validation_success',
                    'segments_created': len(segments),
                    'total_users': len(universe),
                    'validation_results': validation_results
                }

        except Exception as e:
            self.logger.error(f"Pipeline failed: {str(e)}")
            return {
                'status': 'error',
                'error': str(e),
                'validation_results': None
            }

    def generate_sample_data(self,
                           output_path: str = "data/raw/cart_abandoners_sample.csv",
                           n_users: int = 50000) -> str:
        """
        Generate sample cart abandoner data for testing.

        Args:
            output_path: Path to save generated data
            n_users: Number of users to generate

        Returns:
            Path to generated data file
        """
        self.logger.info(f"Generating sample data: {n_users} users")

        from src.data.data_generator import generate_sample_data
        generate_sample_data(output_path, n_users)

        self.logger.info(f"Sample data generated: {output_path}")
        return output_path


def main():
    """Main CLI interface."""
    parser = argparse.ArgumentParser(
        description="MECE Audience Segmentation for Cart Abandoner Retention"
    )

    # Main command groups
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Generate sample data command
    generate_parser = subparsers.add_parser('generate', help='Generate sample cart abandoner data')
    generate_parser.add_argument('--output', '-o', default='data/raw/cart_abandoners_sample.csv',
                               help='Output path for generated data')
    generate_parser.add_argument('--users', '-n', type=int, default=50000,
                               help='Number of users to generate')

    # Run segmentation command
    segment_parser = subparsers.add_parser('segment', help='Run complete MECE segmentation with marketing package')
    segment_parser.add_argument('data_path', help='Path to cart abandoner data CSV')
    segment_parser.add_argument('--output', '-o', default='data/output/strategy_output.csv',
                              help='Output path for main strategy CSV file (full package generated in same directory)')
    segment_parser.add_argument('--config', '-c', default='config/segmentation_rules.yaml',
                              help='Configuration file path')
    segment_parser.add_argument('--validate-only', action='store_true',
                              help='Only validate MECE properties without scoring and output generation')

    # Validate command
    validate_parser = subparsers.add_parser('validate', help='Validate existing segmentation')
    validate_parser.add_argument('data_path', help='Path to cart abandoner data CSV')
    validate_parser.add_argument('--config', '-c', default='config/segmentation_rules.yaml',
                               help='Configuration file path')

    # Parse arguments
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    # Setup logging
    setup_logging()

    # Initialize pipeline
    config_path = getattr(args, 'config', 'config/segmentation_rules.yaml')
    pipeline = MECESegmentationPipeline(config_path)

    try:
        if args.command == 'generate':
            # Generate sample data
            output_path = pipeline.generate_sample_data(args.output, args.users)
            print(f"✅ Sample data generated successfully: {output_path}")

        elif args.command == 'segment':
            # Run segmentation
            results = pipeline.run_segmentation(
                args.data_path,
                args.output,
                args.validate_only
            )

            if results['status'] == 'success':
                print(f"✅ Segmentation completed successfully!")
                print(f"   📊 Segments created: {results['segments_created']}")
                print(f"   👥 Total users: {results['total_users']}")
                print(f"   📄 Strategy report: {results['output_path']}")
            elif results['status'] == 'validation_success':
                print(f"✅ MECE validation completed successfully!")
                print(f"   📊 Segments created: {results['segments_created']}")
                print(f"   👥 Total users: {results['total_users']}")
            else:
                print(f"❌ Segmentation failed: {results['error']}")

        elif args.command == 'validate':
            # Validate segmentation
            results = pipeline.run_segmentation(args.data_path, validate_only=True)

            if results['status'] == 'validation_success':
                print(f"✅ MECE validation passed!")
                print(f"   📊 Segments: {results['segments_created']}")
                print(f"   👥 Users: {results['total_users']}")
            else:
                print(f"❌ Validation failed: {results['error']}")

    except KeyboardInterrupt:
        print("\n⏹️  Operation cancelled by user")
    except Exception as e:
        print(f"❌ Unexpected error: {str(e)}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())