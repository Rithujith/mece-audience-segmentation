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
from src.scoring.multi_dimensional_scorer import MultiDimensionalScorer
from src.naming.ai_naming_engine import AINamingEngine
from src.recommendations.campaign_recommender import CampaignRecommender
from src.output.strategy_exporter import StrategyExporter
from src.output.visualization_generator import VisualizationGenerator
from src.output.validation_reporter import ValidationReporter
from src.utils.mece_validator import MECEValidator
from src.utils.constraint_validator import ConstraintValidator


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

            # Step 5: Calculate multi-dimensional scores (unless validate_only mode)
            if not validate_only:
                self.logger.info("Calculating multi-dimensional segment scores")
                scorer = MultiDimensionalScorer()
                segments_with_scores = scorer.score_all_segments(segments)

                # Step 6: Generate AI-enhanced segment names
                self.logger.info("Generating AI-enhanced segment names")
                naming_engine = AINamingEngine()
                naming_results = naming_engine.generate_all_names(segments_with_scores)

                # Step 7: Generate campaign recommendations
                self.logger.info("Generating campaign recommendations")
                campaign_recommender = CampaignRecommender()
                campaign_recommendations = campaign_recommender.recommend_campaigns(segments_with_scores)

                # Step 8: Run comprehensive validation
                self.logger.info("Running comprehensive validation")
                constraint_validator = ConstraintValidator()
                detailed_validation = constraint_validator.validate_comprehensive(
                    segments_with_scores, campaign_recommendations, naming_results
                )

                # Step 9: Generate comprehensive outputs
                output_dir = str(Path(output_path).parent)
                Path(output_dir).mkdir(parents=True, exist_ok=True)

                # Export strategy files
                strategy_exporter = StrategyExporter()
                csv_path = strategy_exporter.export_strategy_csv(
                    segments_with_scores, campaign_recommendations, naming_results, output_path
                )
                json_path = strategy_exporter.export_strategy_json(
                    segments_with_scores, campaign_recommendations, naming_results,
                    output_path.replace('.csv', '.json')
                )

                # Generate visualizations
                self.logger.info("Generating comprehensive visualizations")
                viz_generator = VisualizationGenerator()
                viz_paths = viz_generator.generate_all_visualizations(
                    segments_with_scores, campaign_recommendations, naming_results, output_dir
                )

                # Generate validation reports
                self.logger.info("Generating validation reports")
                validation_reporter = ValidationReporter()
                html_report_path = validation_reporter.generate_comprehensive_report(
                    detailed_validation, segments_with_scores, campaign_recommendations,
                    str(Path(output_dir) / "validation_report.html")
                )
                executive_summary_path = validation_reporter.generate_executive_summary(
                    detailed_validation, segments_with_scores, campaign_recommendations,
                    str(Path(output_dir) / "executive_summary.json")
                )

                self.logger.info(f"Complete marketing package exported to {output_dir}")

                return {
                    'status': 'success',
                    'segments_created': len(segments_with_scores),
                    'total_users': len(universe),
                    'validation_results': detailed_validation,
                    'outputs': {
                        'strategy_csv': csv_path,
                        'strategy_json': json_path,
                        'visualizations': viz_paths,
                        'validation_report': html_report_path,
                        'executive_summary': executive_summary_path
                    },
                    'output_dir': output_dir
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
                print(f"✅ Complete MECE segmentation with marketing package generated!")
                print(f"   📊 Segments created: {results['segments_created']}")
                print(f"   👥 Total users: {results['total_users']}")
                print(f"   📁 Output directory: {results['output_dir']}")
                print(f"\n📋 Generated Files:")
                outputs = results['outputs']
                print(f"   📄 Strategy CSV: {outputs['strategy_csv']}")
                print(f"   📄 Strategy JSON: {outputs['strategy_json']}")
                print(f"   📊 Validation Report: {outputs['validation_report']}")
                print(f"   📋 Executive Summary: {outputs['executive_summary']}")
                print(f"\n📈 Visualizations Generated:")
                for viz_name, viz_path in outputs['visualizations'].items():
                    print(f"   🎨 {viz_name}: {viz_path}")
                print(f"\n🎯 Marketing package is ready for immediate use!")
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