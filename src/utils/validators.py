"""Validation utilities for Stock Trend Prediction."""

import re
from typing import Any, Dict, List, Optional, Tuple


class ValidationError(Exception):
    """Custom exception for validation errors."""
    pass


def validate_ticker(ticker: str) -> Tuple[bool, Optional[str]]:
    """
    Validate a stock ticker symbol.
    
    Args:
        ticker: Stock ticker symbol to validate
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not ticker:
        return False, "Ticker symbol cannot be empty"
    
    # Clean up the ticker
    ticker = ticker.strip().upper()
    
    # Basic pattern: 1-5 alphanumeric characters, may include dots or hyphens
    pattern = r'^[A-Z]{1,5}$|^[A-Z]{1,4}\.[A-Z]{1,2}$|^[A-Z]{1,4}-[A-Z]{1,2}$'
    
    if not re.match(pattern, ticker):
        return False, f"Invalid ticker format: {ticker}. Expected 1-5 letters (e.g., AAPL, MSFT)"
    
    return True, None


def validate_parameters(params: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate technical indicator parameters.
    
    Args:
        params: Dictionary of parameters to validate
        
    Returns:
        Tuple of (all_valid, list_of_error_messages)
    """
    errors = []
    
    # Prediction horizon validation
    if "prediction_horizon" in params:
        ph = params["prediction_horizon"]
        if not isinstance(ph, int) or ph < 20 or ph > 252:
            errors.append(f"prediction_horizon must be integer between 20-252, got {ph}")
    
    # Threshold validations
    if "bullish_threshold" in params:
        bt = params["bullish_threshold"]
        if not isinstance(bt, (int, float)) or bt <= 0 or bt > 0.5:
            errors.append(f"bullish_threshold must be between 0-0.5, got {bt}")
    
    if "bearish_threshold" in params:
        bt = params["bearish_threshold"]
        if not isinstance(bt, (int, float)) or bt >= 0 or bt < -0.5:
            errors.append(f"bearish_threshold must be between -0.5-0, got {bt}")
    
    # Training years validation
    if "training_years" in params:
        ty = params["training_years"]
        if not isinstance(ty, int) or ty < 1 or ty > 20:
            errors.append(f"training_years must be integer between 1-20, got {ty}")
    
    # Test split validation
    if "test_split" in params:
        ts = params["test_split"]
        if not isinstance(ts, (int, float)) or ts <= 0 or ts >= 1:
            errors.append(f"test_split must be between 0-1, got {ts}")
    
    # MA periods validation
    if "ma_periods" in params:
        ma = params["ma_periods"]
        if not isinstance(ma, list) or len(ma) == 0:
            errors.append("ma_periods must be a non-empty list")
        elif not all(isinstance(p, int) and p > 0 for p in ma):
            errors.append("All ma_periods must be positive integers")
    
    # RSI period validation
    if "rsi_period" in params:
        rsi = params["rsi_period"]
        if not isinstance(rsi, int) or rsi < 2 or rsi > 50:
            errors.append(f"rsi_period must be integer between 2-50, got {rsi}")
    
    # MACD validation
    macd_fast = params.get("macd_fast")
    macd_slow = params.get("macd_slow")
    macd_signal = params.get("macd_signal")
    
    if macd_fast is not None:
        if not isinstance(macd_fast, int) or macd_fast < 2 or macd_fast > 50:
            errors.append(f"macd_fast must be integer between 2-50, got {macd_fast}")
    
    if macd_slow is not None:
        if not isinstance(macd_slow, int) or macd_slow < 5 or macd_slow > 200:
            errors.append(f"macd_slow must be integer between 5-200, got {macd_slow}")
    
    if macd_signal is not None:
        if not isinstance(macd_signal, int) or macd_signal < 2 or macd_signal > 50:
            errors.append(f"macd_signal must be integer between 2-50, got {macd_signal}")
    
    # MACD fast < slow constraint
    if macd_fast is not None and macd_slow is not None:
        if macd_fast >= macd_slow:
            errors.append(f"macd_fast ({macd_fast}) must be less than macd_slow ({macd_slow})")
    
    # Bollinger Bands validation
    if "bb_period" in params:
        bb = params["bb_period"]
        if not isinstance(bb, int) or bb < 5 or bb > 50:
            errors.append(f"bb_period must be integer between 5-50, got {bb}")
    
    if "bb_std" in params:
        std = params["bb_std"]
        if not isinstance(std, (int, float)) or std < 0.5 or std > 5:
            errors.append(f"bb_std must be between 0.5-5, got {std}")
    
    # ATR period validation
    if "atr_period" in params:
        atr = params["atr_period"]
        if not isinstance(atr, int) or atr < 2 or atr > 50:
            errors.append(f"atr_period must be integer between 2-50, got {atr}")
    
    # ROC period validation
    if "roc_period" in params:
        roc = params["roc_period"]
        if not isinstance(roc, int) or roc < 1 or roc > 50:
            errors.append(f"roc_period must be integer between 1-50, got {roc}")
    
    return len(errors) == 0, errors


def validate_date_range(start_date: str, end_date: str) -> Tuple[bool, Optional[str]]:
    """
    Validate date range for data fetching.
    
    Args:
        start_date: Start date string (YYYY-MM-DD)
        end_date: End date string (YYYY-MM-DD)
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    from datetime import datetime
    
    date_pattern = r'^\d{4}-\d{2}-\d{2}$'
    
    if not re.match(date_pattern, start_date):
        return False, f"Invalid start_date format: {start_date}. Expected YYYY-MM-DD"
    
    if not re.match(date_pattern, end_date):
        return False, f"Invalid end_date format: {end_date}. Expected YYYY-MM-DD"
    
    try:
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
        
        if start >= end:
            return False, "start_date must be before end_date"
        
        if (end - start).days < 252:  # Minimum ~1 year of trading days
            return False, "Date range must span at least 1 year (252 trading days)"
            
    except ValueError as e:
        return False, f"Invalid date: {str(e)}"
    
    return True, None
