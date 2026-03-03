"""Parameter optimizer for finding optimal indicator configurations."""

from typing import Dict, Any, Optional, List, Tuple, Callable
from dataclasses import dataclass
from datetime import datetime
import itertools
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

from ..feature_engineering.technical_indicators import TechnicalIndicators
from ..feature_engineering.feature_builder import FeatureBuilder
from ..feature_engineering.labeler import TrendLabeler
from .trainer import ModelTrainer
from .evaluator import ModelEvaluator
from ..utils.logger import get_logger


logger = get_logger(__name__)


@dataclass
class OptimizationResult:
    """Container for optimization results."""
    best_params: Dict[str, Any]
    best_accuracy: float
    best_f1: float
    all_results: List[Dict[str, Any]]
    top_5: List[Dict[str, Any]]
    default_accuracy: float
    improvement: float
    predictability: str
    optimization_time: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "best_params": self.best_params,
            "best_accuracy": self.best_accuracy,
            "best_f1": self.best_f1,
            "top_5": self.top_5,
            "default_accuracy": self.default_accuracy,
            "improvement": self.improvement,
            "predictability": self.predictability,
            "optimization_time": self.optimization_time,
            "total_combinations_tested": len(self.all_results)
        }


class ParameterOptimizer:
    """Optimize indicator parameters for specific stocks."""
    
    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize optimizer with search ranges from config.
        
        Args:
            config_path: Path to config.json
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent / "config.json"
        
        self.config = self._load_config(config_path)
        self.search_ranges = self.config.get("search_ranges", {})
        self.optimization_config = self.config.get("optimization", {})
        
        self.evaluator = ModelEvaluator()
        self.progress_callback: Optional[Callable[[int, int, float], None]] = None
        self._stop_requested = False
    
    def _load_config(self, config_path: Path) -> Dict[str, Any]:
        """Load configuration from file."""
        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Error loading config: {e}. Using defaults.")
            return {}
    
    def set_progress_callback(
        self,
        callback: Callable[[int, int, float], None]
    ) -> None:
        """
        Set callback for progress updates.
        
        Args:
            callback: Function(current, total, best_score) to call on progress
        """
        self.progress_callback = callback
    
    def request_stop(self) -> None:
        """Request optimization to stop."""
        self._stop_requested = True
        logger.info("Stop requested")
    
    def _generate_param_combinations(
        self,
        strategy: str = "random",
        n_iter: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Generate parameter combinations for optimization.
        
        Args:
            strategy: 'grid', 'random', or 'bayesian'
            n_iter: Number of combinations for random search
            
        Returns:
            List of parameter dictionaries
        """
        ranges = self.search_ranges
        
        if strategy == "grid":
            # Full grid search
            keys = [
                "prediction_horizon", "bullish_threshold", "bearish_threshold",
                "rsi_period", "macd_fast", "macd_slow", "macd_signal",
                "bb_period", "bb_std", "atr_period", "roc_period"
            ]
            
            # Filter to keys that exist in ranges
            keys = [k for k in keys if k in ranges]
            values = [ranges[k] for k in keys]
            
            combinations = []
            for combo in itertools.product(*values):
                params = dict(zip(keys, combo))
                # Skip invalid MACD combinations (fast >= slow)
                if params.get("macd_fast", 0) >= params.get("macd_slow", 100):
                    continue
                combinations.append(params)
            
            logger.info(f"Generated {len(combinations)} grid search combinations")
            return combinations
            
        elif strategy == "random":
            # Random search
            combinations = []
            max_attempts = n_iter * 3  # Allow some invalid combos
            attempts = 0
            
            while len(combinations) < n_iter and attempts < max_attempts:
                attempts += 1
                params = {}
                
                for key, values in ranges.items():
                    if key == "ma_periods_options":
                        params["ma_periods"] = values[np.random.randint(len(values))]
                    elif isinstance(values, list):
                        params[key] = values[np.random.randint(len(values))]
                
                # Validate MACD constraint
                if params.get("macd_fast", 0) >= params.get("macd_slow", 100):
                    continue
                
                # Validate threshold consistency
                if params.get("bullish_threshold", 0) <= abs(params.get("bearish_threshold", 0)):
                    pass  # OK, they can be different magnitudes
                
                combinations.append(params)
            
            logger.info(f"Generated {len(combinations)} random search combinations")
            return combinations
        
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def _evaluate_params(
        self,
        df: pd.DataFrame,
        params: Dict[str, Any],
        test_split: float = 0.2
    ) -> Dict[str, Any]:
        """
        Evaluate a single parameter combination.
        
        Args:
            df: Raw OHLCV DataFrame
            params: Parameter dictionary to evaluate
            test_split: Fraction for test set
            
        Returns:
            Dictionary with evaluation results
        """
        try:
            # Build features with these params
            feature_builder = FeatureBuilder(params)
            df_features = feature_builder.build_features(df.copy())
            
            # Generate labels with these params
            labeler = TrendLabeler(params)
            df_labeled = labeler.generate_labels(df_features)
            
            # Prepare train/test split
            train_df, test_df = labeler.prepare_train_test_split(
                df_labeled, test_split=test_split
            )
            
            # Get feature matrices
            X_train, feature_cols = feature_builder.get_feature_matrix(train_df)
            y_train = train_df.loc[X_train.index, "trend_label"]
            
            X_test, _ = feature_builder.get_feature_matrix(test_df)
            y_test = test_df.loc[X_test.index, "trend_label"]
            
            if len(X_train) < 100 or len(X_test) < 20:
                return {"error": "Insufficient data", "accuracy": 0, "f1": 0}
            
            # Train model
            trainer = ModelTrainer()
            trainer.train(X_train, y_train)
            
            # Evaluate
            model = trainer.get_model()
            y_pred = model.predict(X_test)
            
            eval_result = self.evaluator.evaluate(y_test.values, y_pred)
            
            return {
                "params": params,
                "accuracy": eval_result.accuracy,
                "f1_macro": eval_result.f1["macro"],
                "precision_macro": eval_result.precision["macro"],
                "recall_macro": eval_result.recall["macro"],
                "train_samples": len(X_train),
                "test_samples": len(X_test)
            }
            
        except Exception as e:
            logger.debug(f"Error evaluating params: {e}")
            return {"error": str(e), "accuracy": 0, "f1": 0, "params": params}
    
    def optimize(
        self,
        df: pd.DataFrame,
        strategy: str = "random",
        n_iter: int = 100,
        objective: str = "accuracy",
        n_jobs: int = -1
    ) -> OptimizationResult:
        """
        Run parameter optimization.
        
        Args:
            df: Raw OHLCV DataFrame
            strategy: 'grid' or 'random'
            n_iter: Number of iterations for random search
            objective: 'accuracy' or 'f1'
            n_jobs: Number of parallel jobs (-1 for all cores)
            
        Returns:
            OptimizationResult with best parameters
        """
        import time
        start_time = time.time()
        
        self._stop_requested = False
        logger.info(f"Starting {strategy} optimization with objective={objective}")
        
        # First, evaluate default parameters
        default_params = self.config.get("defaults", {})
        default_result = self._evaluate_params(df, default_params)
        default_accuracy = default_result.get("accuracy", 0)
        logger.info(f"Default parameters accuracy: {default_accuracy:.4f}")
        
        # Generate parameter combinations
        combinations = self._generate_param_combinations(strategy, n_iter)
        total = len(combinations)
        
        # Evaluate all combinations
        all_results = []
        best_score = default_accuracy
        
        if n_jobs == 1:
            # Sequential execution
            for i, params in enumerate(combinations):
                if self._stop_requested:
                    logger.info("Optimization stopped by user")
                    break
                
                result = self._evaluate_params(df, params)
                all_results.append(result)
                
                score = result.get(objective if objective == "accuracy" else "f1_macro", 0)
                if score > best_score:
                    best_score = score
                
                if self.progress_callback:
                    self.progress_callback(i + 1, total, best_score)
        else:
            # Parallel execution
            actual_jobs = n_jobs if n_jobs > 0 else None
            with ThreadPoolExecutor(max_workers=actual_jobs) as executor:
                futures = {
                    executor.submit(self._evaluate_params, df, params): params
                    for params in combinations
                }
                
                for i, future in enumerate(as_completed(futures)):
                    if self._stop_requested:
                        logger.info("Optimization stopped by user")
                        executor.shutdown(wait=False)
                        break
                    
                    result = future.result()
                    all_results.append(result)
                    
                    score = result.get(objective if objective == "accuracy" else "f1_macro", 0)
                    if score > best_score:
                        best_score = score
                    
                    if self.progress_callback:
                        self.progress_callback(i + 1, total, best_score)
        
        # Sort results by objective
        score_key = "accuracy" if objective == "accuracy" else "f1_macro"
        valid_results = [r for r in all_results if "error" not in r]
        sorted_results = sorted(valid_results, key=lambda x: x.get(score_key, 0), reverse=True)
        
        # Get best result
        if sorted_results:
            best_result = sorted_results[0]
            best_params = best_result["params"]
            best_accuracy = best_result["accuracy"]
            best_f1 = best_result.get("f1_macro", 0)
        else:
            best_params = default_params
            best_accuracy = default_accuracy
            best_f1 = default_result.get("f1_macro", 0)
        
        # Top 5 results
        top_5 = sorted_results[:5] if sorted_results else [default_result]
        
        # Calculate improvement
        improvement = best_accuracy - default_accuracy
        
        # Classify predictability
        if best_accuracy >= 0.75:
            predictability = "High"
        elif best_accuracy >= 0.60:
            predictability = "Moderate"
        else:
            predictability = "Low"
        
        elapsed_time = time.time() - start_time
        
        result = OptimizationResult(
            best_params=best_params,
            best_accuracy=best_accuracy,
            best_f1=best_f1,
            all_results=all_results,
            top_5=top_5,
            default_accuracy=default_accuracy,
            improvement=improvement,
            predictability=predictability,
            optimization_time=elapsed_time
        )
        
        logger.info(f"Optimization completed in {elapsed_time:.1f}s")
        logger.info(f"Best accuracy: {best_accuracy:.4f} (improvement: {improvement:+.4f})")
        logger.info(f"Predictability: {predictability}")
        
        return result
    
    def get_parameter_sensitivity(
        self,
        results: List[Dict[str, Any]],
        param_name: str
    ) -> Dict[str, Any]:
        """
        Analyze sensitivity of results to a specific parameter.
        
        Args:
            results: List of evaluation results
            param_name: Parameter to analyze
            
        Returns:
            Dictionary with sensitivity analysis
        """
        valid_results = [r for r in results if "error" not in r and "params" in r]
        
        if not valid_results:
            return {"error": "No valid results"}
        
        # Group by parameter value
        grouped = {}
        for r in valid_results:
            value = r["params"].get(param_name)
            if value is not None:
                value_str = str(value)
                if value_str not in grouped:
                    grouped[value_str] = []
                grouped[value_str].append(r["accuracy"])
        
        # Calculate statistics
        analysis = {}
        for value, accuracies in grouped.items():
            analysis[value] = {
                "mean_accuracy": float(np.mean(accuracies)),
                "std_accuracy": float(np.std(accuracies)),
                "count": len(accuracies)
            }
        
        # Sort by mean accuracy
        sorted_analysis = dict(sorted(
            analysis.items(),
            key=lambda x: x[1]["mean_accuracy"],
            reverse=True
        ))
        
        return {
            "parameter": param_name,
            "values": sorted_analysis,
            "best_value": list(sorted_analysis.keys())[0] if sorted_analysis else None
        }
