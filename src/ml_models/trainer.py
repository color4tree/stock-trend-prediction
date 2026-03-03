"""Model trainer for XGBoost trend prediction."""

from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Try to import XGBoost, fall back to sklearn alternatives
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except (ImportError, Exception) as e:
    XGBOOST_AVAILABLE = False
    XGBClassifier = None  # type: ignore

from ..utils.logger import get_logger


logger = get_logger(__name__)


class ModelTrainer:
    """Train ML models for trend prediction (XGBoost preferred, with fallbacks)."""
    
    def __init__(self, params: Optional[Dict[str, Any]] = None, use_xgboost: bool = True):
        """
        Initialize model trainer.
        
        Args:
            params: Model hyperparameters
            use_xgboost: Whether to use XGBoost (falls back to sklearn if unavailable)
        """
        self.use_xgboost = use_xgboost and XGBOOST_AVAILABLE
        
        if self.use_xgboost:
            self.default_params = {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "objective": "multi:softprob",
                "num_class": 3,
                "eval_metric": "mlogloss",
                "random_state": 42,
                "n_jobs": -1,
                "verbosity": 0
            }
            logger.info("Using XGBoost classifier")
        else:
            # Fallback to GradientBoosting or RandomForest
            self.default_params = {
                "n_estimators": 100,
                "max_depth": 6,
                "random_state": 42,
                "n_jobs": -1
            }
            logger.warning("XGBoost not available, using sklearn GradientBoostingClassifier")
        
        self.params = {**self.default_params}
        # Only apply compatible params
        if params:
            for key, value in params.items():
                if key in self.default_params or self.use_xgboost:
                    self.params[key] = value
        
        self.model = None
        self.feature_columns: List[str] = []
        self.feature_importances_: Optional[Dict[str, float]] = None
    
    def _create_model(self):
        """Create the appropriate model based on availability."""
        if self.use_xgboost:
            return XGBClassifier(**self.params)
        else:
            # Use GradientBoosting as it's similar to XGBoost
            sklearn_params = {
                "n_estimators": self.params.get("n_estimators", 100),
                "max_depth": self.params.get("max_depth", 6),
                "random_state": self.params.get("random_state", 42),
            }
            return GradientBoostingClassifier(**sklearn_params)
    
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        early_stopping_rounds: int = 10
    ):
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            early_stopping_rounds: Early stopping patience (XGBoost only)
            
        Returns:
            Trained model
        """
        logger.info(f"Training model with {len(X_train)} samples, {len(X_train.columns)} features")
        
        # Store feature columns for later use
        self.feature_columns = list(X_train.columns)
        
        # Initialize model
        self.model = self._create_model()
        
        # Prepare eval set if validation data provided (XGBoost only)
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]
            logger.info(f"Using {len(X_val)} validation samples")
        
        # Train model
        if self.use_xgboost and eval_set is not None:
            self.model.fit(
                X_train, y_train,
                eval_set=eval_set,
                verbose=False
            )
        else:
            # sklearn models don't support eval_set
            self.model.fit(X_train, y_train)
        
        # Store feature importances
        self._calculate_feature_importances()
        
        logger.info("Model training completed")
        return self.model
    
    def _calculate_feature_importances(self) -> None:
        """Calculate and store feature importances."""
        if self.model is None:
            return
        
        importances = self.model.feature_importances_
        self.feature_importances_ = dict(zip(self.feature_columns, importances))
        
        # Log top 10 features
        sorted_features = sorted(
            self.feature_importances_.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        logger.info("Top 10 feature importances:")
        for name, importance in sorted_features:
            logger.info(f"  {name}: {importance:.4f}")
    
    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_splits: int = 5
    ) -> Dict[str, Any]:
        """
        Perform time-series cross-validation.
        
        Args:
            X: Features DataFrame
            y: Labels Series
            n_splits: Number of CV splits
            
        Returns:
            Dictionary with CV results
        """
        logger.info(f"Running {n_splits}-fold time-series cross-validation")
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        model = self._create_model()
        
        scores = cross_val_score(
            model, X, y,
            cv=tscv,
            scoring='accuracy',
            n_jobs=-1
        )
        
        results = {
            "mean_accuracy": float(np.mean(scores)),
            "std_accuracy": float(np.std(scores)),
            "scores": scores.tolist(),
            "n_splits": n_splits
        }
        
        logger.info(f"CV Accuracy: {results['mean_accuracy']:.4f} (+/- {results['std_accuracy']:.4f})")
        return results
    
    def get_feature_importances(
        self,
        top_n: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Get feature importances.
        
        Args:
            top_n: Return only top N features
            
        Returns:
            Dictionary of feature name -> importance
        """
        if self.feature_importances_ is None:
            return {}
        
        sorted_features = sorted(
            self.feature_importances_.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        if top_n is not None:
            sorted_features = sorted_features[:top_n]
        
        return dict(sorted_features)
    
    def get_model(self):
        """Get the trained model."""
        return self.model
    
    def get_feature_columns(self) -> List[str]:
        """Get list of feature columns used for training."""
        return self.feature_columns.copy()
