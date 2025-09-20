"""
Cart Abandoner Data Generator
Generates realistic mock dataset for cart abandoner segmentation analysis.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import random


class CartAbandonerDataGenerator:
    """Generates realistic cart abandoner data with correlated features."""

    def __init__(self, n_users: int = 50000, random_seed: int = 42):
        """
        Initialize the data generator.

        Args:
            n_users: Number of cart abandoners to generate
            random_seed: Random seed for reproducibility
        """
        self.n_users = n_users
        np.random.seed(random_seed)
        random.seed(random_seed)

    def generate_realistic_dataset(self) -> pd.DataFrame:
        """
        Generate a realistic cart abandoner dataset with correlated features.

        Returns:
            DataFrame with cart abandoner data
        """
        # Generate base user IDs
        user_ids = [f"USER_{str(i).zfill(6)}" for i in range(1, self.n_users + 1)]

        # Generate correlated customer segments
        data = []

        # Segment 1: High-value engaged customers (15%)
        high_value_engaged = int(0.15 * self.n_users)
        data.extend(self._generate_high_value_engaged(high_value_engaged))

        # Segment 2: High-value passive customers (10%)
        high_value_passive = int(0.10 * self.n_users)
        data.extend(self._generate_high_value_passive(high_value_passive))

        # Segment 3: Mid-value active customers (25%)
        mid_value_active = int(0.25 * self.n_users)
        data.extend(self._generate_mid_value_active(mid_value_active))

        # Segment 4: Mid-value browsers (20%)
        mid_value_browser = int(0.20 * self.n_users)
        data.extend(self._generate_mid_value_browser(mid_value_browser))

        # Segment 5: Budget conscious engaged (15%)
        budget_engaged = int(0.15 * self.n_users)
        data.extend(self._generate_budget_conscious_engaged(budget_engaged))

        # Segment 6: Remaining users (15%)
        remaining = self.n_users - sum([high_value_engaged, high_value_passive,
                                      mid_value_active, mid_value_browser, budget_engaged])
        data.extend(self._generate_other_users(remaining))

        # Create DataFrame
        df = pd.DataFrame(data)
        df['user_id'] = user_ids[:len(data)]

        # Add cart abandonment dates (last 7 days)
        df['cart_abandoned_date'] = self._generate_abandonment_dates()

        # Add additional business features
        df = self._add_business_features(df)

        return df.reset_index(drop=True)

    def _generate_high_value_engaged(self, n: int) -> List[Dict]:
        """High AOV, high engagement customers."""
        return [{
            'avg_order_value': np.random.normal(4500, 1500),
            'engagement_score': np.random.beta(8, 2),  # High engagement
            'total_orders': np.random.poisson(8) + 3,
            'days_since_last_order': np.random.exponential(15) + 1,
            'profitability_score': np.random.beta(7, 3),
            'customer_lifetime_value': np.random.normal(15000, 5000),
            'email_open_rate': np.random.beta(6, 2),
            'site_visits_30d': np.random.poisson(25) + 10,
            'cart_abandonment_rate': np.random.beta(2, 8),  # Low abandonment
            'preferred_category': np.random.choice(['Electronics', 'Luxury', 'Fashion'], p=[0.4, 0.4, 0.2])
        } for _ in range(n)]

    def _generate_high_value_passive(self, n: int) -> List[Dict]:
        """High AOV, low engagement customers."""
        return [{
            'avg_order_value': np.random.normal(4000, 1200),
            'engagement_score': np.random.beta(2, 6),  # Low engagement
            'total_orders': np.random.poisson(4) + 1,
            'days_since_last_order': np.random.exponential(45) + 10,
            'profitability_score': np.random.beta(6, 3),
            'customer_lifetime_value': np.random.normal(8000, 3000),
            'email_open_rate': np.random.beta(2, 6),
            'site_visits_30d': np.random.poisson(8) + 1,
            'cart_abandonment_rate': np.random.beta(4, 4),
            'preferred_category': np.random.choice(['Electronics', 'Luxury', 'Home'], p=[0.5, 0.3, 0.2])
        } for _ in range(n)]

    def _generate_mid_value_active(self, n: int) -> List[Dict]:
        """Mid AOV, high engagement customers."""
        return [{
            'avg_order_value': np.random.normal(1800, 600),
            'engagement_score': np.random.beta(6, 3),  # Good engagement
            'total_orders': np.random.poisson(6) + 2,
            'days_since_last_order': np.random.exponential(20) + 2,
            'profitability_score': np.random.beta(5, 4),
            'customer_lifetime_value': np.random.normal(5500, 2000),
            'email_open_rate': np.random.beta(5, 3),
            'site_visits_30d': np.random.poisson(18) + 5,
            'cart_abandonment_rate': np.random.beta(3, 6),
            'preferred_category': np.random.choice(['Fashion', 'Sports', 'Electronics'], p=[0.4, 0.3, 0.3])
        } for _ in range(n)]

    def _generate_mid_value_browser(self, n: int) -> List[Dict]:
        """Mid AOV, low engagement browsers."""
        return [{
            'avg_order_value': np.random.normal(1500, 500),
            'engagement_score': np.random.beta(3, 5),  # Medium-low engagement
            'total_orders': np.random.poisson(3) + 1,
            'days_since_last_order': np.random.exponential(35) + 5,
            'profitability_score': np.random.beta(4, 5),
            'customer_lifetime_value': np.random.normal(3500, 1500),
            'email_open_rate': np.random.beta(3, 5),
            'site_visits_30d': np.random.poisson(12) + 2,
            'cart_abandonment_rate': np.random.beta(5, 4),
            'preferred_category': np.random.choice(['Fashion', 'Home', 'Books'], p=[0.4, 0.3, 0.3])
        } for _ in range(n)]

    def _generate_budget_conscious_engaged(self, n: int) -> List[Dict]:
        """Low AOV, high engagement price-sensitive customers."""
        return [{
            'avg_order_value': np.random.normal(600, 200),
            'engagement_score': np.random.beta(7, 3),  # High engagement
            'total_orders': np.random.poisson(5) + 2,
            'days_since_last_order': np.random.exponential(12) + 1,
            'profitability_score': np.random.beta(3, 6),  # Lower profitability
            'customer_lifetime_value': np.random.normal(2000, 800),
            'email_open_rate': np.random.beta(6, 3),
            'site_visits_30d': np.random.poisson(20) + 8,
            'cart_abandonment_rate': np.random.beta(6, 3),  # Higher abandonment (price sensitive)
            'preferred_category': np.random.choice(['Books', 'Health', 'Fashion'], p=[0.4, 0.3, 0.3])
        } for _ in range(n)]

    def _generate_other_users(self, n: int) -> List[Dict]:
        """Mixed characteristics for remaining users."""
        return [{
            'avg_order_value': np.random.lognormal(6.5, 1.2),
            'engagement_score': np.random.beta(4, 4),
            'total_orders': np.random.poisson(3) + 1,
            'days_since_last_order': np.random.exponential(30) + 5,
            'profitability_score': np.random.beta(4, 4),
            'customer_lifetime_value': np.random.lognormal(7.5, 1.0),
            'email_open_rate': np.random.beta(4, 4),
            'site_visits_30d': np.random.poisson(10) + 1,
            'cart_abandonment_rate': np.random.beta(4, 4),
            'preferred_category': np.random.choice(['Fashion', 'Electronics', 'Home', 'Books', 'Sports'],
                                                 p=[0.25, 0.25, 0.2, 0.15, 0.15])
        } for _ in range(n)]

    def _generate_abandonment_dates(self) -> List[datetime]:
        """Generate cart abandonment dates within last 7 days."""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=7)

        dates = []
        for _ in range(self.n_users):
            random_days = np.random.uniform(0, 7)
            abandon_date = end_date - timedelta(days=random_days)
            dates.append(abandon_date)

        return dates

    def _add_business_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add additional business-relevant features."""
        # Geographic distribution
        regions = ['North', 'South', 'East', 'West', 'Central']
        df['region'] = np.random.choice(regions, size=len(df), p=[0.25, 0.2, 0.2, 0.2, 0.15])

        # Device preference
        devices = ['Mobile', 'Desktop', 'Tablet']
        df['primary_device'] = np.random.choice(devices, size=len(df), p=[0.6, 0.35, 0.05])

        # Age group (correlated with AOV)
        age_groups = ['18-25', '26-35', '36-45', '46-55', '55+']
        age_probs = []
        for aov in df['avg_order_value']:
            if aov < 800:
                age_probs.append([0.4, 0.3, 0.15, 0.1, 0.05])  # Younger for low AOV
            elif aov < 2000:
                age_probs.append([0.2, 0.35, 0.25, 0.15, 0.05])
            else:
                age_probs.append([0.1, 0.2, 0.3, 0.25, 0.15])  # Older for high AOV

        df['age_group'] = [np.random.choice(age_groups, p=prob) for prob in age_probs]

        # Cart value at abandonment (correlated with AOV)
        df['cart_value'] = df['avg_order_value'] * np.random.beta(2, 3) * np.random.uniform(0.5, 1.5, len(df))

        # Days since registration
        df['days_since_registration'] = np.random.exponential(200) + 30

        # Marketing channel
        channels = ['Organic', 'Paid_Search', 'Social', 'Email', 'Direct']
        df['acquisition_channel'] = np.random.choice(channels, size=len(df),
                                                   p=[0.3, 0.25, 0.2, 0.15, 0.1])

        # Ensure non-negative values
        numeric_cols = ['avg_order_value', 'customer_lifetime_value', 'cart_value',
                       'days_since_last_order', 'days_since_registration']
        for col in numeric_cols:
            df[col] = np.maximum(df[col], 0)

        # Ensure scores are between 0 and 1
        score_cols = ['engagement_score', 'profitability_score', 'email_open_rate', 'cart_abandonment_rate']
        for col in score_cols:
            df[col] = np.clip(df[col], 0, 1)

        return df


def generate_sample_data(output_path: str = "data/raw/cart_abandoners_sample.csv",
                        n_users: int = 50000) -> None:
    """
    Generate and save sample cart abandoner data.

    Args:
        output_path: Path to save the generated data
        n_users: Number of users to generate
    """
    generator = CartAbandonerDataGenerator(n_users=n_users)
    df = generator.generate_realistic_dataset()

    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} cart abandoner records saved to {output_path}")

    # Print summary statistics
    print("\nDataset Summary:")
    print(f"Total users: {len(df)}")
    print(f"Date range: {df['cart_abandoned_date'].min()} to {df['cart_abandoned_date'].max()}")
    print(f"AOV range: ${df['avg_order_value'].min():.2f} to ${df['avg_order_value'].max():.2f}")
    print(f"Average engagement: {df['engagement_score'].mean():.3f}")
    print(f"Categories: {df['preferred_category'].value_counts().to_dict()}")


if __name__ == "__main__":
    generate_sample_data()