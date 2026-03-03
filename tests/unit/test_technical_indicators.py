"""Unit tests for the technical indicators module."""

import pytest
import pandas as pd
import numpy as np

from src.feature_engineering.technical_indicators import TechnicalIndicators


@pytest.fixture
def sample_ohlcv_df():
    """Create sample OHLCV data for testing."""
    np.random.seed(42)
    n = 200
    dates = pd.date_range(start='2023-01-01', periods=n, freq='D')
    
    # Generate realistic price data
    base_price = 100
    returns = np.random.randn(n) * 0.02  # 2% daily volatility
    prices = base_price * np.cumprod(1 + returns)
    
    df = pd.DataFrame({
        'open': prices * (1 + np.random.randn(n) * 0.005),
        'high': prices * (1 + np.abs(np.random.randn(n) * 0.01)),
        'low': prices * (1 - np.abs(np.random.randn(n) * 0.01)),
        'close': prices,
        'volume': np.random.randint(1000000, 10000000, n)
    }, index=dates)
    
    # Ensure high is highest and low is lowest
    df['high'] = df[['open', 'high', 'close']].max(axis=1) * 1.005
    df['low'] = df[['open', 'low', 'close']].min(axis=1) * 0.995
    
    return df


@pytest.fixture
def ti():
    """Create TechnicalIndicators instance."""
    return TechnicalIndicators()


class TestSMA:
    """Tests for Simple Moving Average."""
    
    def test_sma_output_length(self, sample_ohlcv_df, ti):
        sma = ti.calculate_sma(sample_ohlcv_df['close'], period=20)
        assert len(sma) == len(sample_ohlcv_df)
    
    def test_sma_nan_at_start(self, sample_ohlcv_df, ti):
        sma = ti.calculate_sma(sample_ohlcv_df['close'], period=20)
        assert pd.isna(sma.iloc[0])
    
    def test_sma_valid_after_period(self, sample_ohlcv_df, ti):
        period = 20
        sma = ti.calculate_sma(sample_ohlcv_df['close'], period=period)
        assert not pd.isna(sma.iloc[period])
    
    def test_sma_calculation_correct(self, ti):
        """Test SMA calculation with known values."""
        series = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        sma = ti.calculate_sma(series, period=5)
        assert sma.iloc[4] == 3.0  # Average of 1-5
        assert sma.iloc[5] == 4.0  # Average of 2-6


class TestEMA:
    """Tests for Exponential Moving Average."""
    
    def test_ema_output_length(self, sample_ohlcv_df, ti):
        ema = ti.calculate_ema(sample_ohlcv_df['close'], period=20)
        assert len(ema) == len(sample_ohlcv_df)


class TestRSI:
    """Tests for Relative Strength Index."""
    
    def test_rsi_adds_column(self, sample_ohlcv_df, ti):
        result = ti.calculate_rsi(sample_ohlcv_df)
        assert 'rsi' in result.columns
    
    def test_rsi_range(self, sample_ohlcv_df, ti):
        """RSI should be between 0 and 100."""
        result = ti.calculate_rsi(sample_ohlcv_df)
        valid_rsi = result['rsi'].dropna()
        assert (valid_rsi >= 0).all()
        assert (valid_rsi <= 100).all()
    
    def test_rsi_zone_columns(self, sample_ohlcv_df, ti):
        result = ti.calculate_rsi(sample_ohlcv_df)
        assert 'rsi_oversold' in result.columns
        assert 'rsi_overbought' in result.columns


class TestMACD:
    """Tests for MACD."""
    
    def test_macd_adds_columns(self, sample_ohlcv_df, ti):
        result = ti.calculate_macd(sample_ohlcv_df)
        assert 'macd' in result.columns
        assert 'macd_signal' in result.columns
        assert 'macd_histogram' in result.columns
    
    def test_histogram_is_difference(self, sample_ohlcv_df, ti):
        """Histogram should be MACD line minus signal line."""
        result = ti.calculate_macd(sample_ohlcv_df)
        
        valid = ~(pd.isna(result['macd']) | pd.isna(result['macd_signal']))
        expected = result['macd'][valid] - result['macd_signal'][valid]
        actual = result['macd_histogram'][valid]
        
        np.testing.assert_array_almost_equal(actual.values, expected.values)


class TestBollingerBands:
    """Tests for Bollinger Bands."""
    
    def test_bb_adds_columns(self, sample_ohlcv_df, ti):
        result = ti.calculate_bollinger_bands(sample_ohlcv_df)
        assert 'bb_upper' in result.columns
        assert 'bb_middle' in result.columns
        assert 'bb_lower' in result.columns
    
    def test_bb_ordering(self, sample_ohlcv_df, ti):
        """Upper band should always be >= middle >= lower."""
        result = ti.calculate_bollinger_bands(sample_ohlcv_df)
        
        valid = ~(pd.isna(result['bb_upper']) | pd.isna(result['bb_middle']) | pd.isna(result['bb_lower']))
        assert (result['bb_upper'][valid] >= result['bb_middle'][valid]).all()
        assert (result['bb_middle'][valid] >= result['bb_lower'][valid]).all()


class TestATR:
    """Tests for Average True Range."""
    
    def test_atr_adds_column(self, sample_ohlcv_df, ti):
        result = ti.calculate_atr(sample_ohlcv_df)
        assert 'atr' in result.columns
    
    def test_atr_non_negative(self, sample_ohlcv_df, ti):
        """ATR should always be non-negative."""
        result = ti.calculate_atr(sample_ohlcv_df)
        valid_atr = result['atr'].dropna()
        assert (valid_atr >= 0).all()


class TestCalculateAll:
    """Tests for calculate_all method."""
    
    def test_calculate_all_returns_dataframe(self, sample_ohlcv_df, ti):
        result = ti.calculate_all(sample_ohlcv_df)
        assert isinstance(result, pd.DataFrame)
    
    def test_calculate_all_includes_key_indicators(self, sample_ohlcv_df, ti):
        result = ti.calculate_all(sample_ohlcv_df)
        
        expected_patterns = ['sma', 'ema', 'rsi', 'macd', 'bb', 'atr']
        for pattern in expected_patterns:
            matching_cols = [c for c in result.columns if pattern in c.lower()]
            assert len(matching_cols) > 0, f"Expected column with '{pattern}'"
