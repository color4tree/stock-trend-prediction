"""Model evaluator for calculating metrics and backtesting."""

from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)

from ..feature_engineering.labeler import TrendLabel, TrendLabeler
from ..utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class EvaluationResult:
    """Container for evaluation results."""
    accuracy: float
    precision: Dict[str, float]
    recall: Dict[str, float]
    f1: Dict[str, float]
    confusion_matrix: np.ndarray
    class_distribution: Dict[str, int]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "confusion_matrix": self.confusion_matrix.tolist(),
            "class_distribution": self.class_distribution
        }


class ModelEvaluator:
    """Evaluate model performance with various metrics."""
    
    def __init__(self):
        """Initialize evaluator."""
        self.label_names = ["Bearish", "Sideways", "Bullish"]
    
    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> EvaluationResult:
        """
        Evaluate model predictions.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            
        Returns:
            EvaluationResult with all metrics
        """
        logger.info(f"Evaluating {len(y_true)} predictions")
        
        # Calculate accuracy
        accuracy = accuracy_score(y_true, y_pred)
        
        # Calculate per-class metrics (always include all 3 classes)
        all_labels = [TrendLabel.BEARISH, TrendLabel.SIDEWAYS, TrendLabel.BULLISH]
        precision = precision_score(y_true, y_pred, labels=all_labels, average=None, zero_division=0)
        recall = recall_score(y_true, y_pred, labels=all_labels, average=None, zero_division=0)
        f1 = f1_score(y_true, y_pred, labels=all_labels, average=None, zero_division=0)
        
        # Create dictionaries for per-class metrics
        precision_dict = {
            "bearish": float(precision[TrendLabel.BEARISH]),
            "sideways": float(precision[TrendLabel.SIDEWAYS]),
            "bullish": float(precision[TrendLabel.BULLISH]),
            "macro": float(np.mean(precision))
        }
        
        recall_dict = {
            "bearish": float(recall[TrendLabel.BEARISH]),
            "sideways": float(recall[TrendLabel.SIDEWAYS]),
            "bullish": float(recall[TrendLabel.BULLISH]),
            "macro": float(np.mean(recall))
        }
        
        f1_dict = {
            "bearish": float(f1[TrendLabel.BEARISH]),
            "sideways": float(f1[TrendLabel.SIDEWAYS]),
            "bullish": float(f1[TrendLabel.BULLISH]),
            "macro": float(np.mean(f1))
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        
        # Class distribution
        unique, counts = np.unique(y_true, return_counts=True)
        class_dist = {
            "bearish": int(counts[unique == TrendLabel.BEARISH][0]) if TrendLabel.BEARISH in unique else 0,
            "sideways": int(counts[unique == TrendLabel.SIDEWAYS][0]) if TrendLabel.SIDEWAYS in unique else 0,
            "bullish": int(counts[unique == TrendLabel.BULLISH][0]) if TrendLabel.BULLISH in unique else 0
        }
        
        result = EvaluationResult(
            accuracy=float(accuracy),
            precision=precision_dict,
            recall=recall_dict,
            f1=f1_dict,
            confusion_matrix=cm,
            class_distribution=class_dist
        )
        
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"F1 (macro): {f1_dict['macro']:.4f}")
        
        return result
    
    def calculate_roc_auc(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate ROC-AUC scores.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            
        Returns:
            Dictionary with per-class and average ROC-AUC
        """
        try:
            # One-vs-rest ROC-AUC
            auc_scores = {}
            for i, label_name in enumerate(["bearish", "sideways", "bullish"]):
                y_binary = (y_true == i).astype(int)
                if len(np.unique(y_binary)) > 1:
                    auc_scores[label_name] = float(roc_auc_score(y_binary, y_proba[:, i]))
                else:
                    auc_scores[label_name] = 0.0
            
            # Macro average
            auc_scores["macro"] = float(np.mean(list(auc_scores.values())))
            
            return auc_scores
            
        except Exception as e:
            logger.warning(f"Error calculating ROC-AUC: {str(e)}")
            return {"error": str(e)}
    
    def backtest(
        self,
        df: pd.DataFrame,
        predictions: pd.DataFrame,
        initial_capital: float = 10000.0
    ) -> Dict[str, Any]:
        """
        Backtest predictions on historical data.
        
        Simulates trading based on predictions:
        - Bullish: Go long
        - Bearish: Go short (or stay out)
        - Sideways: Stay out
        
        Args:
            df: DataFrame with actual prices
            predictions: DataFrame with predicted labels
            initial_capital: Starting capital
            
        Returns:
            Dictionary with backtest results
        """
        logger.info("Running backtest simulation")
        
        # Merge predictions with price data
        merged = df[["close"]].join(predictions[["predicted_label"]], how="inner")
        
        if merged.empty:
            return {"error": "No matching data for backtest"}
        
        # Calculate daily returns
        merged["daily_return"] = merged["close"].pct_change()
        
        # Calculate strategy returns based on predictions
        # Bullish (2): full exposure, Bearish (0): negative exposure, Sideways (1): no exposure
        position_map = {
            TrendLabel.BEARISH: -1.0,  # Short
            TrendLabel.SIDEWAYS: 0.0,   # Out
            TrendLabel.BULLISH: 1.0     # Long
        }
        
        merged["position"] = merged["predicted_label"].map(position_map)
        merged["strategy_return"] = merged["position"].shift(1) * merged["daily_return"]
        
        # Calculate cumulative returns
        merged["cum_market_return"] = (1 + merged["daily_return"]).cumprod()
        merged["cum_strategy_return"] = (1 + merged["strategy_return"].fillna(0)).cumprod()
        
        # Calculate final values
        final_market = initial_capital * merged["cum_market_return"].iloc[-1]
        final_strategy = initial_capital * merged["cum_strategy_return"].iloc[-1]
        
        # Calculate metrics
        total_trades = (merged["position"].diff() != 0).sum()
        win_rate = (merged["strategy_return"] > 0).mean()
        
        # Sharpe ratio (annualized)
        strategy_returns = merged["strategy_return"].dropna()
        sharpe = 0.0
        if len(strategy_returns) > 0 and strategy_returns.std() > 0:
            sharpe = (strategy_returns.mean() / strategy_returns.std()) * np.sqrt(252)
        
        results = {
            "initial_capital": initial_capital,
            "final_market_value": float(final_market),
            "final_strategy_value": float(final_strategy),
            "market_return": float((final_market / initial_capital - 1) * 100),
            "strategy_return": float((final_strategy / initial_capital - 1) * 100),
            "outperformance": float((final_strategy - final_market) / initial_capital * 100),
            "total_trades": int(total_trades),
            "win_rate": float(win_rate),
            "sharpe_ratio": float(sharpe),
            "start_date": str(merged.index.min().date()),
            "end_date": str(merged.index.max().date())
        }
        
        logger.info(f"Backtest results: Strategy return={results['strategy_return']:.2f}%, "
                   f"Market return={results['market_return']:.2f}%")
        
        return results
    
    def evaluate_per_stock(
        self,
        ticker: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        df: Optional[pd.DataFrame] = None,
        predictions: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Generate comprehensive per-stock evaluation report.
        
        Args:
            ticker: Stock ticker symbol
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities
            df: Price DataFrame for backtesting
            predictions: Predictions DataFrame for backtesting
            
        Returns:
            Comprehensive evaluation dictionary
        """
        logger.info(f"Generating evaluation report for {ticker}")
        
        # Basic evaluation
        eval_result = self.evaluate(y_true, y_pred, y_proba)
        
        report = {
            "ticker": ticker,
            "accuracy": eval_result.accuracy,
            "precision": eval_result.precision,
            "recall": eval_result.recall,
            "f1": eval_result.f1,
            "confusion_matrix": eval_result.confusion_matrix.tolist(),
            "class_distribution": eval_result.class_distribution,
            "total_samples": len(y_true)
        }
        
        # Add ROC-AUC if probabilities available
        if y_proba is not None:
            report["roc_auc"] = self.calculate_roc_auc(y_true, y_proba)
        
        # Add backtest if data available
        if df is not None and predictions is not None:
            report["backtest"] = self.backtest(df, predictions)
        
        # Predictability classification
        report["predictability"] = self._classify_predictability(eval_result.accuracy)
        
        return report
    
    def _classify_predictability(self, accuracy: float) -> Dict[str, Any]:
        """Classify stock predictability based on accuracy."""
        if accuracy >= 0.75:
            classification = "High"
            description = "Stock shows predictable patterns"
        elif accuracy >= 0.60:
            classification = "Moderate"
            description = "Stock has some predictable patterns"
        else:
            classification = "Low"
            description = "Stock is difficult to predict reliably"
        
        return {
            "classification": classification,
            "accuracy": accuracy,
            "description": description
        }
    
    def print_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> str:
        """
        Generate formatted classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Formatted classification report string
        """
        report = classification_report(
            y_true, y_pred,
            target_names=self.label_names,
            zero_division=0
        )
        logger.info(f"\n{report}")
        return report
