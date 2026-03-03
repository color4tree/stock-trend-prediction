"""Predictor for generating trend predictions."""

from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
import numpy as np
import pandas as pd

from ..feature_engineering.labeler import TrendLabel, TrendLabeler
from ..utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class PredictionResult:
    """Container for prediction results."""
    label: int
    label_name: str
    probabilities: Dict[str, float]
    confidence: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "label": self.label,
            "label_name": self.label_name,
            "probabilities": self.probabilities,
            "confidence": self.confidence
        }


class TrendPredictor:
    """Generate trend predictions using trained model."""
    
    def __init__(
        self,
        model=None,
        feature_columns: Optional[List[str]] = None
    ):
        """
        Initialize predictor.
        
        Args:
            model: Trained model (XGBoost or sklearn)
            feature_columns: List of feature column names
        """
        self.model = model
        self.feature_columns = feature_columns or []
    
    def set_model(
        self,
        model,
        feature_columns: List[str]
    ) -> None:
        """
        Set the model and feature columns.
        
        Args:
            model: Trained model
            feature_columns: List of feature column names
        """
        self.model = model
        self.feature_columns = feature_columns
        logger.info(f"Predictor initialized with {len(feature_columns)} features")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions for input features.
        
        Args:
            X: Features DataFrame
            
        Returns:
            Array of predicted labels
        """
        if self.model is None:
            raise ValueError("Model not set. Call set_model() first.")
        
        # Ensure correct feature columns
        X_aligned = self._align_features(X)
        
        predictions = self.model.predict(X_aligned)
        return predictions
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate probability predictions.
        
        Args:
            X: Features DataFrame
            
        Returns:
            Array of class probabilities (n_samples, n_classes)
        """
        if self.model is None:
            raise ValueError("Model not set. Call set_model() first.")
        
        X_aligned = self._align_features(X)
        
        probabilities = self.model.predict_proba(X_aligned)
        return probabilities
    
    def predict_single(self, X: pd.DataFrame) -> PredictionResult:
        """
        Generate prediction for a single sample with detailed results.
        
        Args:
            X: Features DataFrame (single row or last row will be used)
            
        Returns:
            PredictionResult with label, probabilities, and confidence
        """
        if self.model is None:
            raise ValueError("Model not set. Call set_model() first.")
        
        # Use last row if multiple
        if len(X) > 1:
            X = X.iloc[[-1]]
        
        X_aligned = self._align_features(X)
        
        # Get prediction and probabilities
        label = int(self.model.predict(X_aligned)[0])
        proba = self.model.predict_proba(X_aligned)[0]
        
        # Get confidence (probability of predicted class)
        confidence = float(proba[label])
        
        # Create probability dict
        probabilities = {
            "bearish": float(proba[TrendLabel.BEARISH]),
            "sideways": float(proba[TrendLabel.SIDEWAYS]),
            "bullish": float(proba[TrendLabel.BULLISH])
        }
        
        result = PredictionResult(
            label=label,
            label_name=TrendLabeler.label_to_string(label),
            probabilities=probabilities,
            confidence=confidence
        )
        
        logger.info(f"Prediction: {result.label_name} (confidence: {result.confidence:.2%})")
        return result
    
    def predict_batch(
        self,
        X: pd.DataFrame,
        include_probabilities: bool = True
    ) -> pd.DataFrame:
        """
        Generate predictions for multiple samples.
        
        Args:
            X: Features DataFrame
            include_probabilities: Whether to include class probabilities
            
        Returns:
            DataFrame with predictions and optionally probabilities
        """
        if self.model is None:
            raise ValueError("Model not set. Call set_model() first.")
        
        logger.info(f"Generating predictions for {len(X)} samples")
        
        X_aligned = self._align_features(X)
        
        # Get predictions
        predictions = self.model.predict(X_aligned)
        
        # Create result DataFrame
        result = pd.DataFrame(index=X.index)
        result["predicted_label"] = predictions
        result["predicted_trend"] = [TrendLabeler.label_to_string(p) for p in predictions]
        
        if include_probabilities:
            probas = self.model.predict_proba(X_aligned)
            result["prob_bearish"] = probas[:, TrendLabel.BEARISH]
            result["prob_sideways"] = probas[:, TrendLabel.SIDEWAYS]
            result["prob_bullish"] = probas[:, TrendLabel.BULLISH]
            result["confidence"] = probas.max(axis=1)
        
        return result
    
    def _align_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Align input features with trained model's expected features.
        
        Args:
            X: Input features DataFrame
            
        Returns:
            DataFrame with aligned features
        """
        if not self.feature_columns:
            return X
        
        # Check for missing features
        missing = set(self.feature_columns) - set(X.columns)
        if missing:
            logger.warning(f"Missing features: {missing}")
            # Fill missing features with 0 (not ideal but prevents errors)
            for col in missing:
                X = X.copy()
                X[col] = 0
        
        # Align column order
        return X[self.feature_columns].copy()
    
    def get_current_prediction(
        self,
        df: pd.DataFrame,
        feature_builder
    ) -> PredictionResult:
        """
        Get prediction for the most recent data point.
        
        Args:
            df: Raw OHLCV DataFrame
            feature_builder: FeatureBuilder instance to calculate features
            
        Returns:
            PredictionResult for most recent data
        """
        # Build features
        df_with_features = feature_builder.build_features(df)
        
        # Get last valid row
        X, _ = feature_builder.get_feature_matrix(df_with_features, dropna=True)
        
        if X.empty:
            raise ValueError("No valid data for prediction after feature calculation")
        
        return self.predict_single(X)
