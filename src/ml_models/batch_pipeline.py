"""Batch pipeline for processing multiple stocks end-to-end.

Orchestrates: fetch → optimize → train → evaluate → predict for each ticker.
Results are sorted by prediction accuracy (predictability).
"""

from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from datetime import datetime
import time

import pandas as pd
import numpy as np

from ..data_layer.data_fetcher import DataFetcher
from ..data_layer.cache_manager import CacheManager
from ..feature_engineering.feature_builder import FeatureBuilder
from ..feature_engineering.labeler import TrendLabeler, TrendLabel
from .trainer import ModelTrainer
from .predictor import TrendPredictor, PredictionResult
from .evaluator import ModelEvaluator
from .optimizer import ParameterOptimizer
from .model_store import ModelStore
from ..utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class StockResult:
    """Result container for a single stock's pipeline run."""
    ticker: str
    status: str = "pending"  # pending, processing, completed, failed
    error: Optional[str] = None

    # Optimization
    accuracy: float = 0.0
    f1_macro: float = 0.0
    best_params: Dict[str, Any] = field(default_factory=dict)
    optimization_time: float = 0.0

    # Prediction
    predicted_trend: str = "--"
    predicted_label: int = -1
    confidence: float = 0.0
    probabilities: Dict[str, float] = field(default_factory=dict)

    # Classification
    predictability: str = "Unknown"  # High, Moderate, Low

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "ticker": self.ticker,
            "status": self.status,
            "accuracy": self.accuracy,
            "f1_macro": self.f1_macro,
            "predictability": self.predictability,
            "predicted_trend": self.predicted_trend,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "best_params": self.best_params,
            "optimization_time": self.optimization_time,
            "error": self.error,
        }


# Callback type: (phase, ticker_index, total_tickers, detail_message)
ProgressCallback = Callable[[str, int, int, str], None]


class BatchPipeline:
    """Process multiple stocks through the full ML pipeline.

    For each stock:
      1. Fetch 5 years of historical data
      2. Optimize indicator parameters (random search)
      3. Train model with best parameters
      4. Evaluate accuracy on held-out test set
      5. Predict current trend

    Results are collected and sorted by accuracy (descending).
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        n_optimization_iter: int = 100,
    ):
        self.config = config or {}
        self.n_optimization_iter = n_optimization_iter
        self._cancelled = False
        self._progress_callback: Optional[ProgressCallback] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_progress_callback(self, callback: ProgressCallback) -> None:
        """Set callback for progress updates."""
        self._progress_callback = callback

    def cancel(self) -> None:
        """Request cancellation of the batch run."""
        self._cancelled = True

    def run(self, tickers: List[str]) -> List[StockResult]:
        """Run the full pipeline for all tickers.

        Args:
            tickers: List of stock ticker strings.

        Returns:
            List of StockResult sorted by accuracy descending.
        """
        self._cancelled = False
        results: List[StockResult] = []
        total = len(tickers)

        for idx, ticker in enumerate(tickers):
            if self._cancelled:
                logger.info("Batch pipeline cancelled by user")
                break

            ticker = ticker.strip().upper()
            logger.info(f"Processing {ticker} ({idx + 1}/{total})")
            self._emit_progress("start", idx, total, f"Starting {ticker}...")

            result = self._process_single_stock(ticker, idx, total)
            results.append(result)

        # Sort by accuracy descending (completed stocks first)
        results.sort(
            key=lambda r: (r.status == "completed", r.accuracy),
            reverse=True,
        )
        return results

    # ------------------------------------------------------------------
    # Per-stock pipeline
    # ------------------------------------------------------------------

    def _process_single_stock(
        self, ticker: str, idx: int, total: int
    ) -> StockResult:
        """Run the full pipeline for a single stock."""
        result = StockResult(ticker=ticker, status="processing")
        start_time = time.time()

        try:
            # Step 1 — Fetch data
            self._emit_progress(
                "fetch", idx, total, f"[{ticker}] Fetching data..."
            )
            df = self._fetch_data(ticker)

            # Step 2 — Optimize parameters
            self._emit_progress(
                "optimize", idx, total,
                f"[{ticker}] Optimizing parameters (0/{self.n_optimization_iter})..."
            )
            opt_result = self._optimize(ticker, df, idx, total)

            result.best_params = opt_result.best_params
            result.optimization_time = time.time() - start_time

            # Step 3 — Train final model with best params
            self._emit_progress(
                "train", idx, total, f"[{ticker}] Training final model..."
            )
            model, feature_names, eval_result = self._train_and_evaluate(
                ticker, df, opt_result.best_params
            )

            result.accuracy = eval_result.accuracy
            result.f1_macro = eval_result.f1.get("macro", 0.0)

            # Classify predictability
            if result.accuracy >= 0.75:
                result.predictability = "High"
            elif result.accuracy >= 0.60:
                result.predictability = "Moderate"
            else:
                result.predictability = "Low"

            # Step 4 — Save model
            self._emit_progress(
                "save", idx, total, f"[{ticker}] Saving model..."
            )
            model_store = ModelStore()
            model_store.save_model(
                ticker=ticker,
                model=model,
                feature_columns=feature_names,
                params=opt_result.best_params,
                metrics={
                    "accuracy": result.accuracy,
                    "f1": result.f1_macro,
                },
            )

            # Save optimized params to cache
            cache = CacheManager()
            cache.save_parameters(ticker, opt_result.best_params, result.accuracy)

            # Step 5 — Predict current trend
            self._emit_progress(
                "predict", idx, total, f"[{ticker}] Predicting trend..."
            )
            prediction = self._predict_current(
                ticker, df, model, feature_names, opt_result.best_params
            )

            result.predicted_trend = prediction.label_name
            result.predicted_label = prediction.label
            result.confidence = prediction.confidence
            result.probabilities = prediction.probabilities

            result.status = "completed"
            logger.info(
                f"{ticker} completed: accuracy={result.accuracy:.1%}, "
                f"trend={result.predicted_trend}, "
                f"confidence={result.confidence:.1%}"
            )

        except Exception as e:
            result.status = "failed"
            result.error = str(e)
            logger.exception(f"Failed to process {ticker}")

        self._emit_progress(
            "done", idx, total,
            f"[{ticker}] {'Done' if result.status == 'completed' else 'Failed'}"
        )
        return result

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    def _fetch_data(self, ticker: str) -> pd.DataFrame:
        """Fetch 5 years of data for the ticker."""
        fetcher = DataFetcher()
        df = fetcher.fetch(ticker, years=5)
        if df is None or len(df) < 500:
            raise ValueError(
                f"Insufficient data for {ticker} "
                f"(got {len(df) if df is not None else 0} rows, need 500+)"
            )
        return df

    def _optimize(
        self, ticker: str, df: pd.DataFrame, idx: int, total: int
    ):
        """Run parameter optimization for a single stock."""
        optimizer = ParameterOptimizer()

        # Wire optimizer progress → our callback
        def opt_progress(current: int, opt_total: int, best_score: float):
            if self._cancelled:
                raise InterruptedError("Cancelled by user")
            self._emit_progress(
                "optimize", idx, total,
                f"[{ticker}] Optimizing ({current}/{opt_total}) "
                f"best={best_score:.1%}"
            )

        optimizer.set_progress_callback(opt_progress)

        result = optimizer.optimize(
            df,
            strategy="random",
            n_iter=self.n_optimization_iter,
            n_jobs=1,  # sequential for progress tracking
        )
        return result

    def _train_and_evaluate(
        self,
        ticker: str,
        df: pd.DataFrame,
        params: Dict[str, Any],
    ):
        """Train a model with given params and evaluate on held-out test set."""
        builder = FeatureBuilder(params)
        features_df = builder.build_features(df)
        X, feature_names = builder.get_feature_matrix(features_df)

        horizon = params.get("prediction_horizon", 60)
        threshold = params.get("bullish_threshold", 0.10)
        labeler = TrendLabeler(params={
            "prediction_horizon": horizon,
            "bullish_threshold": threshold,
            "bearish_threshold": -threshold,
        })
        labels_df = labeler.generate_labels(df)

        # Align
        common_idx = X.index.intersection(labels_df.index)
        merged = X.loc[common_idx].copy()
        merged["trend_label"] = labels_df.loc[common_idx, "trend_label"]
        merged = merged.dropna(subset=["trend_label"])

        # Time-series split
        train_df, test_df = labeler.prepare_train_test_split(merged, test_split=0.2)

        X_train = train_df[feature_names]
        y_train = train_df["trend_label"]
        X_test = test_df[feature_names]
        y_test = test_df["trend_label"]

        # Train
        trainer = ModelTrainer()
        model = trainer.train(X_train, y_train, X_test, y_test)

        # Evaluate
        y_pred = model.predict(X_test)
        evaluator = ModelEvaluator()
        eval_result = evaluator.evaluate(y_test.values, y_pred)

        return model, feature_names, eval_result

    def _predict_current(
        self,
        ticker: str,
        df: pd.DataFrame,
        model,
        feature_columns: List[str],
        params: Dict[str, Any],
    ) -> PredictionResult:
        """Predict the current trend for the latest data point."""
        builder = FeatureBuilder(params)
        features_df = builder.build_features(df)
        X, _ = builder.get_feature_matrix(features_df)

        predictor = TrendPredictor(model, feature_columns)
        return predictor.predict_single(X)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _emit_progress(
        self, phase: str, idx: int, total: int, message: str
    ) -> None:
        """Emit a progress callback if one is registered."""
        if self._progress_callback:
            self._progress_callback(phase, idx, total, message)
