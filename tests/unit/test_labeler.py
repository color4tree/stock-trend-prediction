"""Unit tests for the labeler module."""

import pytest
import pandas as pd
import numpy as np

from src.feature_engineering.labeler import TrendLabel, TrendLabeler


@pytest.fixture
def sample_price_df():
    """Create sample price data for testing."""
    np.random.seed(42)
    n = 300
    dates = pd.date_range(start='2022-01-01', periods=n, freq='D')

    base_price = 100
    prices = [base_price]
    for i in range(1, n):
        if i < 100:
            trend = 0.001
        elif i < 200:
            trend = -0.001
        else:
            trend = 0
        change = np.random.randn() * 0.02 + trend
        prices.append(prices[-1] * (1 + change))

    df = pd.DataFrame({
        'open': prices,
        'high': [p * 1.01 for p in prices],
        'low': [p * 0.99 for p in prices],
        'close': prices,
        'volume': np.random.randint(1000000, 10000000, n)
    }, index=dates)

    return df


class TestTrendLabel:
    """Tests for TrendLabel enum."""

    def test_label_values(self):
        assert TrendLabel.BEARISH.value == 0
        assert TrendLabel.SIDEWAYS.value == 1
        assert TrendLabel.BULLISH.value == 2

    def test_label_names(self):
        assert TrendLabel.BEARISH.name == "BEARISH"
        assert TrendLabel.SIDEWAYS.name == "SIDEWAYS"
        assert TrendLabel.BULLISH.name == "BULLISH"


class TestTrendLabeler:
    """Tests for TrendLabeler class."""

    def test_init_default(self):
        labeler = TrendLabeler()
        assert labeler.params["prediction_horizon"] == 60
        assert labeler.params["bullish_threshold"] == 0.10
        assert labeler.params["bearish_threshold"] == -0.10

    def test_init_custom(self):
        labeler = TrendLabeler(params={
            "prediction_horizon": 80,
            "bullish_threshold": 0.08,
            "bearish_threshold": -0.08,
        })
        assert labeler.params["prediction_horizon"] == 80
        assert labeler.params["bullish_threshold"] == 0.08

    def test_update_params(self):
        labeler = TrendLabeler()
        labeler.update_params({"prediction_horizon": 100})
        assert labeler.params["prediction_horizon"] == 100

    def test_generate_labels_output_type(self, sample_price_df):
        labeler = TrendLabeler()
        result = labeler.generate_labels(sample_price_df)
        assert isinstance(result, pd.DataFrame)

    def test_generate_labels_has_trend_label_column(self, sample_price_df):
        labeler = TrendLabeler()
        result = labeler.generate_labels(sample_price_df)
        assert 'trend_label' in result.columns

    def test_generate_labels_valid_values(self, sample_price_df):
        labeler = TrendLabeler()
        result = labeler.generate_labels(sample_price_df)

        valid_labels = {0, 1, 2}
        unique_labels = set(result['trend_label'].dropna().unique())
        assert unique_labels.issubset(valid_labels)

    def test_generate_labels_nan_at_end(self, sample_price_df):
        """Future return cannot be calculated for the last 'horizon' rows."""
        horizon = 60
        labeler = TrendLabeler(params={"prediction_horizon": horizon})
        result = labeler.generate_labels(sample_price_df)

        # Last 'horizon' rows should have NaN future_return
        last_returns = result['future_return'].tail(horizon)
        assert last_returns.isna().all()

    def test_bullish_label_on_strong_rise(self):
        """Test that strong price rise gets BULLISH label."""
        n = 200
        dates = pd.date_range(start='2022-01-01', periods=n, freq='D')
        prices = np.linspace(100, 140, n)  # +40% over 200 days

        df = pd.DataFrame({
            'open': prices,
            'high': prices * 1.01,
            'low': prices * 0.99,
            'close': prices,
            'volume': [1000000] * n
        }, index=dates)

        labeler = TrendLabeler(params={
            "prediction_horizon": 60,
            "bullish_threshold": 0.10,
            "bearish_threshold": -0.10,
        })
        result = labeler.generate_labels(df)

        early_labels = result['trend_label'].iloc[:50]
        assert (early_labels == TrendLabel.BULLISH).any()

    def test_bearish_label_on_strong_fall(self):
        """Test that strong price fall gets BEARISH label."""
        n = 200
        dates = pd.date_range(start='2022-01-01', periods=n, freq='D')
        prices = np.linspace(100, 60, n)  # -40% over 200 days

        df = pd.DataFrame({
            'open': prices,
            'high': prices * 1.01,
            'low': prices * 0.99,
            'close': prices,
            'volume': [1000000] * n
        }, index=dates)

        labeler = TrendLabeler(params={
            "prediction_horizon": 60,
            "bullish_threshold": 0.10,
            "bearish_threshold": -0.10,
        })
        result = labeler.generate_labels(df)

        early_labels = result['trend_label'].iloc[:50]
        assert (early_labels == TrendLabel.BEARISH).any()

    def test_sideways_label_on_flat(self):
        """Test that flat price gets SIDEWAYS label."""
        n = 200
        dates = pd.date_range(start='2022-01-01', periods=n, freq='D')
        np.random.seed(42)
        prices = 100 + np.random.randn(n) * 2

        df = pd.DataFrame({
            'open': prices,
            'high': prices * 1.01,
            'low': prices * 0.99,
            'close': prices,
            'volume': [1000000] * n
        }, index=dates)

        labeler = TrendLabeler(params={
            "prediction_horizon": 60,
            "bullish_threshold": 0.10,
            "bearish_threshold": -0.10,
        })
        result = labeler.generate_labels(df)

        valid_labels = result['trend_label'].dropna()
        sideways_count = (valid_labels == TrendLabel.SIDEWAYS).sum()
        assert sideways_count >= len(valid_labels) * 0.5


class TestLabelHelpers:
    """Tests for static helper methods."""

    def test_label_to_string(self):
        assert TrendLabeler.label_to_string(TrendLabel.BEARISH) == "Bearish"
        assert TrendLabeler.label_to_string(TrendLabel.SIDEWAYS) == "Sideways"
        assert TrendLabeler.label_to_string(TrendLabel.BULLISH) == "Bullish"

    def test_label_to_string_unknown(self):
        assert TrendLabeler.label_to_string(99) == "Unknown"

    def test_get_label_colors_returns_dict(self):
        colors = TrendLabeler.get_label_colors()
        assert isinstance(colors, dict)

    def test_get_label_colors_has_all_labels(self):
        colors = TrendLabeler.get_label_colors()
        for label in TrendLabel:
            assert label in colors


class TestGetLabelDistribution:
    """Tests for get_label_distribution method."""

    def test_distribution_structure(self, sample_price_df):
        labeler = TrendLabeler()
        labels_df = labeler.generate_labels(sample_price_df)
        dist = labeler.get_label_distribution(labels_df)

        assert "total" in dist
        assert "bearish" in dist
        assert "sideways" in dist
        assert "bullish" in dist

    def test_distribution_percentages_sum_to_one(self, sample_price_df):
        labeler = TrendLabeler()
        labels_df = labeler.generate_labels(sample_price_df)
        dist = labeler.get_label_distribution(labels_df)

        total_pct = (
            dist["bearish"]["pct"]
            + dist["sideways"]["pct"]
            + dist["bullish"]["pct"]
        )
        assert abs(total_pct - 1.0) < 0.001

    def test_distribution_counts_sum_to_total(self, sample_price_df):
        labeler = TrendLabeler()
        labels_df = labeler.generate_labels(sample_price_df)
        dist = labeler.get_label_distribution(labels_df)

        count_sum = (
            dist["bearish"]["count"]
            + dist["sideways"]["count"]
            + dist["bullish"]["count"]
        )
        assert count_sum == dist["total"]

    def test_distribution_no_label_column(self):
        labeler = TrendLabeler()
        df = pd.DataFrame({"close": [1, 2, 3]})
        dist = labeler.get_label_distribution(df)
        assert "error" in dist


class TestPrepareTrainTestSplit:
    """Tests for prepare_train_test_split method."""

    def test_split_returns_two_dataframes(self, sample_price_df):
        labeler = TrendLabeler()
        labels_df = labeler.generate_labels(sample_price_df)

        train_df, test_df = labeler.prepare_train_test_split(labels_df, test_split=0.2)

        assert isinstance(train_df, pd.DataFrame)
        assert isinstance(test_df, pd.DataFrame)
        assert len(train_df) > 0
        assert len(test_df) > 0

    def test_split_is_temporal(self, sample_price_df):
        """Test that split respects temporal order (no future leakage)."""
        labeler = TrendLabeler()
        labels_df = labeler.generate_labels(sample_price_df)

        train_df, test_df = labeler.prepare_train_test_split(labels_df, test_split=0.2)

        assert train_df.index.max() < test_df.index.min()

    def test_split_removes_nan_labels(self, sample_price_df):
        """Rows with NaN trend_label should be excluded."""
        labeler = TrendLabeler()
        labels_df = labeler.generate_labels(sample_price_df)

        train_df, test_df = labeler.prepare_train_test_split(labels_df, test_split=0.2)

        assert train_df["trend_label"].notna().all()
        assert test_df["trend_label"].notna().all()
