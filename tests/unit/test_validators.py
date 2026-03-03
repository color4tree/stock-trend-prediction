"""Unit tests for the validators module."""

import pytest

from src.utils.validators import (
    validate_ticker,
    validate_parameters,
    validate_date_range
)


class TestValidateTicker:
    """Tests for validate_ticker function."""
    
    def test_valid_simple_ticker(self):
        is_valid, msg = validate_ticker("AAPL")
        assert is_valid is True
        assert msg is None
    
    def test_valid_lowercase_converted(self):
        is_valid, msg = validate_ticker("msft")
        assert is_valid is True
    
    def test_valid_short_ticker(self):
        is_valid, msg = validate_ticker("A")
        assert is_valid is True
    
    def test_invalid_empty(self):
        is_valid, msg = validate_ticker("")
        assert is_valid is False
        assert msg is not None
    
    def test_invalid_too_long(self):
        is_valid, msg = validate_ticker("VERYLONGTICKER")
        assert is_valid is False
    
    def test_invalid_special_chars(self):
        is_valid, msg = validate_ticker("AA@PL")
        assert is_valid is False


class TestValidateParameters:
    """Tests for validate_parameters function."""
    
    def test_valid_prediction_horizon(self):
        is_valid, errors = validate_parameters({"prediction_horizon": 80})
        assert is_valid is True
        assert len(errors) == 0
    
    def test_invalid_prediction_horizon_too_low(self):
        is_valid, errors = validate_parameters({"prediction_horizon": 5})
        assert is_valid is False
        assert len(errors) > 0
    
    def test_invalid_prediction_horizon_too_high(self):
        is_valid, errors = validate_parameters({"prediction_horizon": 500})
        assert is_valid is False
    
    def test_valid_bullish_threshold(self):
        is_valid, errors = validate_parameters({"bullish_threshold": 0.10})
        assert is_valid is True
    
    def test_invalid_bullish_threshold(self):
        is_valid, errors = validate_parameters({"bullish_threshold": 0.6})
        assert is_valid is False
    
    def test_valid_macd_params(self):
        is_valid, errors = validate_parameters({
            "macd_fast": 12,
            "macd_slow": 25,
            "macd_signal": 9
        })
        assert is_valid is True
    
    def test_invalid_macd_fast_greater_than_slow(self):
        is_valid, errors = validate_parameters({
            "macd_fast": 50,
            "macd_slow": 25
        })
        assert is_valid is False
    
    def test_valid_rsi_period(self):
        is_valid, errors = validate_parameters({"rsi_period": 14})
        assert is_valid is True
    
    def test_invalid_rsi_period(self):
        is_valid, errors = validate_parameters({"rsi_period": 0})
        assert is_valid is False
    
    def test_valid_ma_periods(self):
        is_valid, errors = validate_parameters({"ma_periods": [20, 50, 200]})
        assert is_valid is True
    
    def test_invalid_empty_ma_periods(self):
        is_valid, errors = validate_parameters({"ma_periods": []})
        assert is_valid is False


class TestValidateDateRange:
    """Tests for validate_date_range function."""
    
    def test_valid_date_range(self):
        is_valid, msg = validate_date_range("2020-01-01", "2024-01-01")
        assert is_valid is True
    
    def test_invalid_end_before_start(self):
        is_valid, msg = validate_date_range("2024-01-01", "2020-01-01")
        assert is_valid is False
    
    def test_invalid_date_format(self):
        is_valid, msg = validate_date_range("01/01/2020", "01/01/2024")
        assert is_valid is False
    
    def test_invalid_range_too_short(self):
        is_valid, msg = validate_date_range("2024-01-01", "2024-06-01")
        assert is_valid is False
