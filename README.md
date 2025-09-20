# 🎯 MECE Audience Segmentation for Cart Abandoner Retention

A production-ready AI-driven MECE (Mutually Exclusive, Collectively Exhaustive) audience segmentation system for cart abandoner retention strategies.

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- pip package manager

### Installation

1. **Clone and setup the project:**
```bash
git clone <repository-url>
cd mece-audience-segmentation
pip install -r requirements.txt
```

2. **Configure environment variables:**
```bash
cp .env.example .env
# Edit .env with your configuration
```

### Basic Usage

#### Generate Sample Data
```bash
python main.py generate --users 50000 --output data/raw/cart_abandoners_sample.csv
```

#### Run Segmentation
```bash
python main.py segment data/raw/cart_abandoners_sample.csv --output data/output/strategy_output.csv
```

#### Validate MECE Properties
```bash
python main.py validate data/raw/cart_abandoners_sample.csv
```

## 📊 Generated Dataset

The sample dataset includes 50,000 cart abandoners with realistic, correlated features:

| Feature | Description | Type |
|---------|-------------|------|
| `user_id` | Unique user identifier | String |
| `avg_order_value` | Average order value | Float |
| `engagement_score` | User engagement score (0-1) | Float |
| `total_orders` | Total historical orders | Integer |
| `cart_abandoned_date` | Date of cart abandonment | Datetime |
| `profitability_score` | Customer profitability (0-1) | Float |
| `customer_lifetime_value` | Predicted CLV | Float |
| `email_open_rate` | Email engagement rate (0-1) | Float |
| `site_visits_30d` | Site visits in last 30 days | Integer |
| `cart_abandonment_rate` | Historical abandonment rate (0-1) | Float |
| `preferred_category` | Preferred product category | String |
| `region` | Geographic region | String |
| `primary_device` | Primary shopping device | String |
| `age_group` | Age demographic | String |
| `cart_value` | Value of abandoned cart | Float |
| `acquisition_channel` | Marketing acquisition channel | String |

## 🏗️ Architecture

```
├── src/
│   ├── core/           # Configuration and logging
│   ├── data/           # Data loading, generation, validation
│   ├── segmentation/   # MECE segmentation engine
│   ├── scoring/        # Multi-dimensional scoring
│   ├── ai/             # AI-enhanced insights
│   ├── output/         # Report generation and export
│   └── utils/          # Utilities and helpers
├── data/
│   ├── raw/            # Raw input data
│   ├── processed/      # Processed datasets
│   └── output/         # Final strategy outputs
├── config/             # YAML configuration files
├── scripts/            # Utility scripts
└── main.py            # Main CLI entry point
```

## ⚙️ Configuration

The system uses YAML configuration files:

- `config/segmentation_rules.yaml` - Segment definitions and business rules
- `config/scoring_weights.yaml` - Multi-dimensional scoring weights
- `config/constraints.yaml` - Business constraints and validation rules

### Key Configuration Options

```yaml
# Segmentation Rules
primary_splits:
  avg_order_value:
    high_threshold: 3000.0    # AOV >= 3000 (High Value)
    mid_threshold: 1000.0     # 1000 <= AOV < 3000 (Mid Value)

secondary_splits:
  engagement_score:
    high_threshold: 0.7       # High engagement
    mid_threshold: 0.5        # Medium engagement

# Business Constraints
business_rules:
  min_segment_size: 500       # Minimum actionable segment size
  max_segment_size: 20000     # Maximum segment size for precision
```

## 📈 Expected Output

The system generates a strategy CSV file with segments like:

| Segment Name | Rules Applied | Size | Conv Potential | Profitability | Overall Score | Recommendations |
|-------------|---------------|------|---------------|---------------|---------------|-----------------|
| High-Value Engaged | AOV>3000 & Engagement>0.7 | 3,200 | 0.82 | 0.91 | 0.79 | Premium personalization; 48hr urgency |
| Mid-Value Active | 1000≤AOV<3000 & Engagement>0.5 | 5,000 | 0.75 | 0.68 | 0.69 | Bundle deals; time-limited offers |
| Budget-Conscious Engaged | AOV<1000 & Engagement>0.6 | 3,800 | 0.71 | 0.45 | 0.62 | Free shipping; small discounts |

## 🔍 MECE Validation

The system automatically validates that segments are:

- **Mutually Exclusive**: No user appears in multiple segments
- **Collectively Exhaustive**: All users are assigned to exactly one segment

Validation includes:
- Overlap detection between segments
- Coverage analysis of the complete universe
- Business constraint compliance
- Data quality assessment

## 📊 Key Features

### 1. **Multi-Dimensional Scoring**
- Conversion potential based on engagement × recency
- Profitability scoring with AOV and margin factors
- Simulated lift estimation
- Strategic fit assessment

### 2. **Production-Ready Architecture**
- Configurable segmentation rules via YAML
- Comprehensive data validation
- Performance monitoring and logging
- Error handling and recovery

### 3. **Business-Focused Design**
- Interpretable rules for marketing teams
- Actionable segment definitions
- ROI-focused scoring methodology
- Campaign-ready outputs

## 🛠️ Development

### Project Structure
```bash
# View project structure
tree -I '__pycache__|*.pyc|.git'

# Check data quality
python -c "
from src.data.data_loader import DataLoader
from src.core.config import Config
config = Config()
loader = DataLoader(config)
df = loader.load_data('data/raw/cart_abandoners_sample.csv')
print(loader.get_data_summary(df))
"
```

### Running Tests
```bash
# Install test dependencies
pip install pytest pytest-cov

# Run tests (when implemented)
pytest tests/ -v --cov=src
```

## 📋 Roadmap

- [ ] Advanced segmentation algorithms (clustering, decision trees)
- [ ] Real-time scoring API
- [ ] Integration with marketing automation platforms
- [ ] A/B testing framework for segment validation
- [ ] Machine learning model integration
- [ ] Interactive dashboard for segment exploration

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🆘 Support

For questions and support:
- Open an issue on GitHub
- Check the [documentation](docs/)
- Review the configuration examples in `config/`

---

**Built with ❤️ for data-driven marketing teams**