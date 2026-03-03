"""Feature builder for constructing ML feature matrix."""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd

from .technical_indicators import TechnicalIndicators
from ..utils.logger import get_logger


logger = get_logger(__name__)


class FeatureBuilder:
    """Build feature matrix for machine learning models."""
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Initialize feature builder.
        
        Args:
            params: Dictionary of indicator parameters
        """
        self.params = params or {}
        self.indicators = TechnicalIndicators(params)
        self.feature_columns: List[str] = []
    
    def update_params(self, params: Dict[str, Any]) -> None:
        """Update parameters and reinitialize indicators."""
        self.params.update(params)
        self.indicators.update_params(params)
    
    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build feature matrix from OHLCV data.
        
        Args:
            df: DataFrame with OHLCV columns
            
        Returns:
            DataFrame with feature columns
        """
        logger.info(f"Building features for {len(df)} rows...")
        
        # Calculate all technical indicators
        df = self.indicators.calculate_all(df)
        
        # Add derived features
        df = self._add_derived_features(df)
        
        # Store feature column names (excluding OHLCV and target)
        ohlcv_cols = ['open', 'high', 'low', 'close', 'volume']
        target_cols = ['trend_label', 'future_return']
        self.feature_columns = [col for col in df.columns 
                                if col not in ohlcv_cols and col not in target_cols]
        
        logger.info(f"Built {len(self.feature_columns)} features")
        return df
    
    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived features based on existing indicators."""
        df = df.copy()
        
        # Price relative to moving averages
        ma_periods = self.params.get("ma_periods", [20, 50, 100, 200])
        for period in ma_periods:
            sma_col = f"sma_{period}"
            if sma_col in df.columns:
                df[f"close_vs_sma_{period}"] = (df["close"] - df[sma_col]) / df[sma_col]
        
        # RSI momentum
        if "rsi" in df.columns:
            df["rsi_change"] = df["rsi"].diff()
            df["rsi_momentum"] = df["rsi"].diff(5)
        
        # MACD momentum
        if "macd_histogram" in df.columns:
            df["macd_hist_change"] = df["macd_histogram"].diff()
            df["macd_hist_momentum"] = df["macd_histogram"].diff(5)
        
        # Volatility regime
        if "volatility_20d" in df.columns and "volatility_60d" in df.columns:
            df["volatility_ratio"] = df["volatility_20d"] / df["volatility_60d"]
        
        # Trend strength indicators
        if "sma_20" in df.columns and "sma_50" in df.columns:
            df["trend_strength"] = (df["sma_20"] - df["sma_50"]) / df["sma_50"]
        
        # Multi-timeframe momentum
        for window in [5, 10, 20]:
            df[f"momentum_{window}d"] = df["close"].pct_change(window)
        
        # Candle patterns (simplified)
        df["body_size"] = abs(df["close"] - df["open"]) / df["open"]
        df["upper_shadow"] = (df["high"] - df[["open", "close"]].max(axis=1)) / df["open"]
        df["lower_shadow"] = (df[["open", "close"]].min(axis=1) - df["low"]) / df["open"]
        df["is_bullish_candle"] = (df["close"] > df["open"]).astype(int)
        
        # Gap features
        df["gap"] = (df["open"] - df["close"].shift(1)) / df["close"].shift(1)
        df["gap_up"] = (df["gap"] > 0.01).astype(int)
        df["gap_down"] = (df["gap"] < -0.01).astype(int)
        
        return df
    
    def get_feature_matrix(
        self,
        df: pd.DataFrame,
        dropna: bool = True
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Get the feature matrix ready for ML training.
        
        Args:
            df: DataFrame with features
            dropna: Whether to drop rows with NaN values
            
        Returns:
            Tuple of (feature DataFrame, list of feature names)
        """
        if not self.feature_columns:
            logger.warning("Feature columns not set. Building features first.")
            df = self.build_features(df)
        
        # Select only feature columns
        feature_cols = [col for col in self.feature_columns if col in df.columns]
        features_df = df[feature_cols].copy()
        
        if dropna:
            original_len = len(features_df)
            features_df = features_df.dropna()
            dropped = original_len - len(features_df)
            if dropped > 0:
                logger.info(f"Dropped {dropped} rows with NaN values")
        
        return features_df, feature_cols
    
    def get_feature_importance_names(self) -> List[str]:
        """Get list of feature names for importance analysis."""
        return self.feature_columns.copy()
    
    def select_features(
        self,
        df: pd.DataFrame,
        importance_scores: Dict[str, float],
        top_n: Optional[int] = None,
        threshold: float = 0.01
    ) -> pd.DataFrame:
        """
        Select top features based on importance scores.
        
        Args:
            df: DataFrame with features
            importance_scores: Dictionary of feature name -> importance score
            top_n: Number of top features to keep (optional)
            threshold: Minimum importance threshold
            
        Returns:
            DataFrame with selected features only
        """
        # Filter by threshold
        selected = {k: v for k, v in importance_scores.items() if v >= threshold}
        
        # Sort by importance
        sorted_features = sorted(selected.items(), key=lambda x: x[1], reverse=True)
        
        # Take top N if specified
        if top_n is not None:
            sorted_features = sorted_features[:top_n]
        
        selected_cols = [f[0] for f in sorted_features]
        logger.info(f"Selected {len(selected_cols)} features with importance >= {threshold}")
        
        # Keep only selected columns plus any non-feature columns
        ohlcv_cols = ['open', 'high', 'low', 'close', 'volume']
        target_cols = ['trend_label', 'future_return']
        keep_cols = [col for col in df.columns if col in selected_cols + ohlcv_cols + target_cols]
        
        return df[keep_cols].copy()
