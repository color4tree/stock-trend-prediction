"""Trend labeler for generating ML targets."""

from typing import Dict, Any, Optional, Tuple
from enum import IntEnum
import numpy as np
import pandas as pd

from ..utils.logger import get_logger


logger = get_logger(__name__)


class TrendLabel(IntEnum):
    """Enum for trend labels."""
    BEARISH = 0
    SIDEWAYS = 1
    BULLISH = 2


class TrendLabeler:
    """Generate trend labels based on future price changes."""
    
    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Initialize trend labeler.
        
        Args:
            params: Dictionary with labeling parameters
        """
        default_params = {
            "prediction_horizon": 60,
            "bullish_threshold": 0.10,
            "bearish_threshold": -0.10
        }
        self.params = {**default_params, **(params or {})}
    
    def update_params(self, params: Dict[str, Any]) -> None:
        """Update labeling parameters."""
        self.params.update(params)
        logger.info(f"Updated labeler params: {params}")
    
    def generate_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate trend labels based on future price changes.
        
        Args:
            df: DataFrame with 'close' column
            
        Returns:
            DataFrame with trend labels added
        """
        df = df.copy()
        horizon = self.params["prediction_horizon"]
        bullish_threshold = self.params["bullish_threshold"]
        bearish_threshold = self.params["bearish_threshold"]
        
        logger.info(f"Generating labels with horizon={horizon}, "
                   f"bullish>{bullish_threshold:.0%}, bearish<{bearish_threshold:.0%}")
        
        # Calculate future return
        df["future_price"] = df["close"].shift(-horizon)
        df["future_return"] = (df["future_price"] - df["close"]) / df["close"]
        
        # Assign labels
        conditions = [
            df["future_return"] < bearish_threshold,
            df["future_return"] > bullish_threshold
        ]
        choices = [TrendLabel.BEARISH, TrendLabel.BULLISH]
        df["trend_label"] = np.select(conditions, choices, default=TrendLabel.SIDEWAYS)
        
        # Drop rows where we can't calculate future return
        valid_rows = df["future_return"].notna().sum()
        total_rows = len(df)
        logger.info(f"Generated labels for {valid_rows}/{total_rows} rows "
                   f"({total_rows - valid_rows} rows at end have no future data)")
        
        return df
    
    def get_label_distribution(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get distribution of labels in the dataset.
        
        Args:
            df: DataFrame with 'trend_label' column
            
        Returns:
            Dictionary with label statistics
        """
        if "trend_label" not in df.columns:
            return {"error": "No trend_label column found"}
        
        # Filter valid labels
        valid = df[df["trend_label"].notna()]
        total = len(valid)
        
        if total == 0:
            return {"error": "No valid labels found"}
        
        counts = valid["trend_label"].value_counts().to_dict()
        
        distribution = {
            "total": total,
            "bearish": {
                "count": counts.get(TrendLabel.BEARISH, 0),
                "pct": counts.get(TrendLabel.BEARISH, 0) / total
            },
            "sideways": {
                "count": counts.get(TrendLabel.SIDEWAYS, 0),
                "pct": counts.get(TrendLabel.SIDEWAYS, 0) / total
            },
            "bullish": {
                "count": counts.get(TrendLabel.BULLISH, 0),
                "pct": counts.get(TrendLabel.BULLISH, 0) / total
            }
        }
        
        logger.info(f"Label distribution: Bearish={distribution['bearish']['pct']:.1%}, "
                   f"Sideways={distribution['sideways']['pct']:.1%}, "
                   f"Bullish={distribution['bullish']['pct']:.1%}")
        
        return distribution
    
    def prepare_train_test_split(
        self,
        df: pd.DataFrame,
        test_split: float = 0.2
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into train and test sets with time-series awareness.
        
        Uses a simple temporal split to prevent future data leakage.
        
        Args:
            df: DataFrame with features and labels
            test_split: Fraction of data for testing
            
        Returns:
            Tuple of (train_df, test_df)
        """
        # Ensure data is sorted by date
        df = df.sort_index()
        
        # Remove rows without valid labels
        df = df[df["trend_label"].notna()].copy()
        
        # Calculate split point
        split_idx = int(len(df) * (1 - test_split))
        
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        
        logger.info(f"Train/test split: {len(train_df)} train, {len(test_df)} test "
                   f"({test_split:.0%} test)")
        
        # Log date ranges
        logger.info(f"Train period: {train_df.index.min().date()} to {train_df.index.max().date()}")
        logger.info(f"Test period: {test_df.index.min().date()} to {test_df.index.max().date()}")
        
        return train_df, test_df
    
    @staticmethod
    def label_to_string(label: int) -> str:
        """Convert numeric label to string."""
        label_map = {
            TrendLabel.BEARISH: "Bearish",
            TrendLabel.SIDEWAYS: "Sideways",
            TrendLabel.BULLISH: "Bullish"
        }
        return label_map.get(label, "Unknown")
    
    @staticmethod
    def get_label_colors() -> Dict[int, str]:
        """Get color mapping for labels."""
        return {
            TrendLabel.BEARISH: "#FF4444",  # Red
            TrendLabel.SIDEWAYS: "#888888",  # Gray
            TrendLabel.BULLISH: "#44FF44"   # Green
        }
