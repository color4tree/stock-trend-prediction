"""Technical indicators calculation module."""

from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd

from ..utils.logger import get_logger


logger = get_logger(__name__)


class TechnicalIndicators:
    """Calculate various technical indicators for stock data."""
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Initialize with indicator parameters.
        
        Args:
            params: Dictionary of indicator parameters
        """
        self.params = params or self._default_params()
    
    @staticmethod
    def _default_params() -> Dict[str, Any]:
        """Get default indicator parameters."""
        return {
            "ma_periods": [20, 50, 100, 200],
            "rsi_period": 14,
            "macd_fast": 12,
            "macd_slow": 25,
            "macd_signal": 9,
            "bb_period": 20,
            "bb_std": 2.0,
            "atr_period": 14,
            "roc_period": 10
        }
    
    def update_params(self, params: Dict[str, Any]) -> None:
        """Update indicator parameters."""
        self.params.update(params)
        logger.info(f"Updated parameters: {params}")
    
    def calculate_sma(self, series: pd.Series, period: int) -> pd.Series:
        """Calculate Simple Moving Average."""
        return series.rolling(window=period, min_periods=period).mean()
    
    def calculate_ema(self, series: pd.Series, period: int) -> pd.Series:
        """Calculate Exponential Moving Average."""
        return series.ewm(span=period, adjust=False, min_periods=period).mean()
    
    def calculate_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate multiple moving averages.
        
        Args:
            df: DataFrame with 'close' column
            
        Returns:
            DataFrame with MA columns added
        """
        df = df.copy()
        ma_periods = self.params.get("ma_periods", [20, 50, 100, 200])
        
        for period in ma_periods:
            df[f"sma_{period}"] = self.calculate_sma(df["close"], period)
            df[f"ema_{period}"] = self.calculate_ema(df["close"], period)
        
        return df
    
    def calculate_ma_crossovers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate MA crossover signals.
        
        Args:
            df: DataFrame with SMA columns
            
        Returns:
            DataFrame with crossover signals added
        """
        df = df.copy()
        ma_periods = self.params.get("ma_periods", [20, 50, 100, 200])
        
        if len(ma_periods) >= 2:
            short_ma = f"sma_{ma_periods[0]}"
            long_ma = f"sma_{ma_periods[1]}"
            
            if short_ma in df.columns and long_ma in df.columns:
                # Golden cross: short MA crosses above long MA
                df["ma_cross"] = (df[short_ma] > df[long_ma]).astype(int)
                df["golden_cross"] = ((df[short_ma] > df[long_ma]) & 
                                       (df[short_ma].shift(1) <= df[long_ma].shift(1))).astype(int)
                df["death_cross"] = ((df[short_ma] < df[long_ma]) & 
                                      (df[short_ma].shift(1) >= df[long_ma].shift(1))).astype(int)
        
        return df
    
    def calculate_rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Relative Strength Index.
        
        Args:
            df: DataFrame with 'close' column
            
        Returns:
            DataFrame with RSI column added
        """
        df = df.copy()
        period = self.params.get("rsi_period", 14)
        
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)
        
        avg_gain = gain.ewm(span=period, adjust=False, min_periods=period).mean()
        avg_loss = loss.ewm(span=period, adjust=False, min_periods=period).mean()
        
        rs = avg_gain / avg_loss
        df["rsi"] = 100 - (100 / (1 + rs))
        
        # RSI zones
        df["rsi_oversold"] = (df["rsi"] < 30).astype(int)
        df["rsi_overbought"] = (df["rsi"] > 70).astype(int)
        
        return df
    
    def calculate_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate MACD indicator.
        
        Args:
            df: DataFrame with 'close' column
            
        Returns:
            DataFrame with MACD columns added
        """
        df = df.copy()
        fast = self.params.get("macd_fast", 12)
        slow = self.params.get("macd_slow", 25)
        signal = self.params.get("macd_signal", 9)
        
        ema_fast = df["close"].ewm(span=fast, adjust=False, min_periods=fast).mean()
        ema_slow = df["close"].ewm(span=slow, adjust=False, min_periods=slow).mean()
        
        df["macd"] = ema_fast - ema_slow
        df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False, min_periods=signal).mean()
        df["macd_histogram"] = df["macd"] - df["macd_signal"]
        
        # MACD crossover signals
        df["macd_cross_up"] = ((df["macd"] > df["macd_signal"]) & 
                               (df["macd"].shift(1) <= df["macd_signal"].shift(1))).astype(int)
        df["macd_cross_down"] = ((df["macd"] < df["macd_signal"]) & 
                                  (df["macd"].shift(1) >= df["macd_signal"].shift(1))).astype(int)
        
        return df
    
    def calculate_bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Bollinger Bands.
        
        Args:
            df: DataFrame with 'close' column
            
        Returns:
            DataFrame with Bollinger Band columns added
        """
        df = df.copy()
        period = self.params.get("bb_period", 20)
        std_dev = self.params.get("bb_std", 2.0)
        
        df["bb_middle"] = self.calculate_sma(df["close"], period)
        rolling_std = df["close"].rolling(window=period, min_periods=period).std()
        
        df["bb_upper"] = df["bb_middle"] + (rolling_std * std_dev)
        df["bb_lower"] = df["bb_middle"] - (rolling_std * std_dev)
        
        # Bollinger Band width and position
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_middle"]
        df["bb_position"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
        
        return df
    
    def calculate_atr(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Average True Range.
        
        Args:
            df: DataFrame with OHLC columns
            
        Returns:
            DataFrame with ATR column added
        """
        df = df.copy()
        period = self.params.get("atr_period", 14)
        
        high_low = df["high"] - df["low"]
        high_close_prev = abs(df["high"] - df["close"].shift(1))
        low_close_prev = abs(df["low"] - df["close"].shift(1))
        
        true_range = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
        df["atr"] = true_range.ewm(span=period, adjust=False, min_periods=period).mean()
        
        # Normalized ATR (as percentage of price)
        df["atr_pct"] = df["atr"] / df["close"] * 100
        
        return df
    
    def calculate_volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate volume-based indicators.
        
        Args:
            df: DataFrame with 'close' and 'volume' columns
            
        Returns:
            DataFrame with volume indicator columns added
        """
        df = df.copy()
        
        # On-Balance Volume (OBV)
        df["obv"] = (np.sign(df["close"].diff()) * df["volume"]).fillna(0).cumsum()
        
        # Volume Moving Average
        df["volume_sma_20"] = self.calculate_sma(df["volume"], 20)
        df["volume_ratio"] = df["volume"] / df["volume_sma_20"]
        
        # Volume trend
        df["volume_trend"] = df["volume"].diff(5) / df["volume"].shift(5)
        
        return df
    
    def calculate_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate momentum indicators.
        
        Args:
            df: DataFrame with 'close' column
            
        Returns:
            DataFrame with momentum columns added
        """
        df = df.copy()
        roc_period = self.params.get("roc_period", 10)
        
        # Rate of Change
        df["roc"] = (df["close"] - df["close"].shift(roc_period)) / df["close"].shift(roc_period) * 100
        
        # Price position in range (52-week high/low)
        df["price_52w_high"] = df["high"].rolling(window=252, min_periods=50).max()
        df["price_52w_low"] = df["low"].rolling(window=252, min_periods=50).min()
        df["price_52w_position"] = (df["close"] - df["price_52w_low"]) / (df["price_52w_high"] - df["price_52w_low"])
        
        return df
    
    def calculate_rolling_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate rolling statistics.
        
        Args:
            df: DataFrame with 'close' column
            
        Returns:
            DataFrame with rolling stats columns added
        """
        df = df.copy()
        
        # Daily returns
        df["returns"] = df["close"].pct_change()
        
        # Rolling volatility (standard deviation of returns)
        for window in [20, 60]:
            df[f"volatility_{window}d"] = df["returns"].rolling(window=window, min_periods=window).std() * np.sqrt(252)
        
        # Rolling skewness
        df["skewness_60d"] = df["returns"].rolling(window=60, min_periods=30).skew()
        
        # Cumulative returns
        for window in [30, 60, 90]:
            df[f"cum_return_{window}d"] = df["close"].pct_change(window)
        
        return df
    
    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all technical indicators.
        
        Args:
            df: DataFrame with OHLCV columns
            
        Returns:
            DataFrame with all indicator columns added
        """
        logger.info("Calculating all technical indicators...")
        
        df = self.calculate_moving_averages(df)
        df = self.calculate_ma_crossovers(df)
        df = self.calculate_rsi(df)
        df = self.calculate_macd(df)
        df = self.calculate_bollinger_bands(df)
        df = self.calculate_atr(df)
        df = self.calculate_volume_indicators(df)
        df = self.calculate_momentum(df)
        df = self.calculate_rolling_stats(df)
        
        logger.info(f"Calculated {len(df.columns)} total columns")
        return df
