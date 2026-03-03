"""Main window for Stock Trend Prediction application."""

import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget,
    QSplitter, QGroupBox, QMessageBox, QStatusBar, QMenuBar,
    QMenu, QAction, QDialog, QDialogButtonBox, QLabel
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
import pandas as pd

from .widgets import (
    TickerInputWidget, HorizonSelectorWidget, ThresholdSelectorWidget,
    ActionButtonsWidget, PredictionResultWidget, EvaluationResultWidget,
    OptimizationProgressWidget, ModelInfoWidget, StatusBarWidget
)
from .charts import (
    PriceChart, FeatureImportanceChart, ConfusionMatrixChart,
    ProbabilityChart, OptimizationProgressChart
)
from ..data_layer.data_fetcher import DataFetcher
from ..data_layer.cache_manager import CacheManager
from ..feature_engineering.feature_builder import FeatureBuilder
from ..feature_engineering.labeler import TrendLabeler
from ..ml_models.trainer import ModelTrainer
from ..ml_models.predictor import TrendPredictor
from ..ml_models.evaluator import ModelEvaluator
from ..ml_models.optimizer import ParameterOptimizer
from ..ml_models.model_store import ModelStore
from ..utils.logger import get_logger


logger = get_logger(__name__)


class WorkerThread(QThread):
    """Background worker thread for long-running operations."""
    
    progress = pyqtSignal(dict)  # Progress update
    finished = pyqtSignal(dict)  # Operation complete with result
    error = pyqtSignal(str)  # Error occurred
    
    def __init__(self, operation: str, params: Dict[str, Any]):
        super().__init__()
        self.operation = operation
        self.params = params
        self._cancelled = False
    
    def cancel(self):
        """Request cancellation."""
        self._cancelled = True
    
    def run(self):
        """Execute the operation."""
        try:
            if self.operation == "train":
                self._run_training()
            elif self.operation == "predict":
                self._run_prediction()
            elif self.operation == "evaluate":
                self._run_evaluation()
            elif self.operation == "optimize":
                self._run_optimization()
        except Exception as e:
            logger.exception(f"Worker error in {self.operation}")
            self.error.emit(str(e))
    
    def _run_training(self):
        """Run model training."""
        ticker = self.params['ticker']
        horizon = self.params['horizon']
        threshold = self.params['threshold']
        config = self.params['config']
        
        self.progress.emit({'status': 'Fetching data...'})
        
        # Fetch data
        fetcher = DataFetcher()
        df = fetcher.fetch(ticker, years=5)
        
        if df is None or len(df) < 500:
            self.error.emit("Insufficient data for training (need 5+ years)")
            return
        
        self.progress.emit({'status': 'Building features...'})
        
        # Build features
        builder = FeatureBuilder(config)
        features_df = builder.build_features(df)
        X, feature_names = builder.get_feature_matrix(features_df)
        
        # Generate labels
        labeler = TrendLabeler(params={
            "prediction_horizon": horizon,
            "bullish_threshold": threshold,
            "bearish_threshold": -threshold
        })
        labels_df = labeler.generate_labels(df)
        
        # Align data
        common_idx = X.index.intersection(labels_df.index)
        X = X.loc[common_idx]
        y = labels_df.loc[common_idx, 'trend_label']
        y = y.dropna()
        X = X.loc[y.index]
        
        # Train/validation split
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
        
        self.progress.emit({'status': 'Training model...'})
        
        # Train
        trainer = ModelTrainer()
        model = trainer.train(X_train, y_train, X_val, y_val)
        
        # Evaluate on validation set
        y_pred = model.predict(X_val)
        evaluator = ModelEvaluator()
        eval_result = evaluator.evaluate(y_val.values, y_pred)
        
        metrics = {
            'accuracy': eval_result.accuracy,
            'f1': eval_result.f1,
            'feature_importances': trainer.feature_importances_
        }
        
        self.progress.emit({'status': 'Saving model...'})
        
        # Save model
        model_store = ModelStore()
        model_store.save_model(
            ticker=ticker,
            model=model,
            feature_columns=feature_names,
            params={'prediction_horizon': horizon, 'bullish_threshold': threshold},
            metrics=metrics
        )
        
        self.finished.emit({
            'model': model,
            'metrics': metrics,
            'feature_names': feature_names
        })
    
    def _run_prediction(self):
        """Run trend prediction."""
        ticker = self.params['ticker']
        config = self.params['config']
        
        self.progress.emit({'status': 'Loading model...'})
        
        # Load model
        model_store = ModelStore()
        model_data = model_store.load_model(ticker)
        
        if model_data is None:
            self.error.emit(f"No trained model found for {ticker}")
            return
        
        model = model_data['model']
        feature_columns = model_data['feature_columns']
        
        self.progress.emit({'status': 'Fetching current data...'})
        
        # Fetch latest data
        fetcher = DataFetcher()
        df = fetcher.fetch(ticker, years=2)
        
        if df is None or df.empty:
            self.error.emit(f"Failed to fetch data for {ticker}")
            return
        
        self.progress.emit({'status': 'Making prediction...'})
        
        # Build features
        builder = FeatureBuilder(config)
        features_df = builder.build_features(df)
        X, _ = builder.get_feature_matrix(features_df)
        
        # Predict
        predictor = TrendPredictor(model, feature_columns)
        result = predictor.predict_single(X)
        
        self.finished.emit({
            'prediction': result,
            'df': df
        })
    
    def _run_evaluation(self):
        """Run model evaluation."""
        ticker = self.params['ticker']
        horizon = self.params['horizon']
        threshold = self.params['threshold']
        config = self.params['config']
        
        self.progress.emit({'status': 'Fetching data...'})
        
        # Fetch data
        fetcher = DataFetcher()
        df = fetcher.fetch(ticker, years=5)
        
        if df is None or len(df) < 500:
            self.error.emit("Insufficient data for evaluation")
            return
        
        self.progress.emit({'status': 'Building features...'})
        
        # Build features
        builder = FeatureBuilder(config)
        features_df = builder.build_features(df)
        X, feature_names = builder.get_feature_matrix(features_df)
        
        # Generate labels
        labeler = TrendLabeler(params={
            "prediction_horizon": horizon,
            "bullish_threshold": threshold,
            "bearish_threshold": -threshold
        })
        labels_df = labeler.generate_labels(df)
        
        # Merge features and labels for split
        common_idx = X.index.intersection(labels_df.index)
        merged = X.loc[common_idx].copy()
        merged['trend_label'] = labels_df.loc[common_idx, 'trend_label']
        merged = merged.dropna(subset=['trend_label'])
        
        # Time-series split
        train_df, test_df = labeler.prepare_train_test_split(merged, test_split=0.2)
        
        X_train = train_df[feature_names]
        y_train = train_df['trend_label']
        X_test = test_df[feature_names]
        y_test = test_df['trend_label']
        
        self.progress.emit({'status': 'Training and evaluating...'})
        
        # Train
        trainer = ModelTrainer()
        model = trainer.train(X_train, y_train, X_test, y_test)
        
        # Evaluate
        evaluator = ModelEvaluator()
        y_pred = model.predict(X_test)
        eval_result = evaluator.evaluate(y_test.values, y_pred)
        
        # Calculate predictability
        predictability_info = evaluator._classify_predictability(eval_result.accuracy)
        
        self.finished.emit({
            'evaluation': eval_result,
            'predictability': predictability_info['classification'],
            'df': df,
            'model': model,
            'feature_importances': trainer.feature_importances_
        })
    
    def _run_optimization(self):
        """Run parameter optimization."""
        ticker = self.params['ticker']
        
        self.progress.emit({'status': 'Fetching data...'})
        
        # Fetch data
        fetcher = DataFetcher()
        df = fetcher.fetch(ticker, years=5)
        
        if df is None or len(df) < 500:
            self.error.emit("Insufficient data for optimization (need 5+ years)")
            return
        
        self.progress.emit({'status': 'Starting optimization...'})
        
        def progress_callback(current, total, best_score):
            if self._cancelled:
                raise InterruptedError("Optimization cancelled")
            self.progress.emit({
                'status': f'Evaluating {current}/{total}',
                'current': current,
                'total': total,
                'best_score': best_score
            })
        
        # Run optimizer
        optimizer = ParameterOptimizer()
        optimizer.set_progress_callback(progress_callback)
        result = optimizer.optimize(
            df,
            strategy='random',
            n_iter=100,
            n_jobs=1  # Sequential for progress tracking
        )
        
        self.progress.emit({'status': 'Saving optimized parameters...'})
        
        # Save optimal parameters
        cache_manager = CacheManager()
        cache_manager.save_parameters(ticker, result.best_params, result.best_accuracy)
        
        # Train and save model with optimal params
        builder = FeatureBuilder(result.best_params)
        features_df = builder.build_features(df)
        X, feature_names = builder.get_feature_matrix(features_df)
        
        horizon = result.best_params.get('prediction_horizon', 60)
        threshold = result.best_params.get('bullish_threshold', 0.10)
        labeler = TrendLabeler(params=result.best_params)
        labels_df = labeler.generate_labels(df)
        
        common_idx = X.index.intersection(labels_df.index)
        merged = X.loc[common_idx].copy()
        merged['trend_label'] = labels_df.loc[common_idx, 'trend_label']
        merged = merged.dropna(subset=['trend_label'])
        
        X_final = merged[feature_names]
        y_final = merged['trend_label']
        
        trainer = ModelTrainer()
        model = trainer.train(X_final, y_final)
        
        metrics = {
            'accuracy': result.best_accuracy,
            'f1': result.best_f1,
            'feature_importances': trainer.feature_importances_
        }
        
        model_store = ModelStore()
        model_store.save_model(
            ticker=ticker,
            model=model,
            feature_columns=feature_names,
            params=result.best_params,
            metrics=metrics
        )
        
        self.finished.emit({
            'result': result,
            'model': model,
            'metrics': metrics
        })


class MainWindow(QMainWindow):
    """Main application window."""
    
    def __init__(self):
        super().__init__()
        
        self.config = self._load_config()
        self.current_model = None
        self.current_df = None
        self.worker = None
        
        self._setup_ui()
        self._setup_menu()
        self._connect_signals()
        
        self.setWindowTitle("Stock Trend Prediction")
        self.setMinimumSize(1200, 800)
        
        logger.info("MainWindow initialized")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from file."""
        config_path = Path(__file__).parent.parent / "config.json"
        try:
            with open(config_path) as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return {}
    
    def _setup_ui(self):
        """Set up the user interface."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        
        # Top section - Input controls
        controls_group = QGroupBox("Controls")
        controls_layout = QVBoxLayout(controls_group)
        
        # First row - Ticker and parameters
        input_row = QHBoxLayout()
        self.ticker_input = TickerInputWidget()
        self.horizon_selector = HorizonSelectorWidget()
        self.threshold_selector = ThresholdSelectorWidget()
        
        input_row.addWidget(self.ticker_input)
        input_row.addWidget(self.horizon_selector)
        input_row.addWidget(self.threshold_selector)
        input_row.addStretch()
        
        # Second row - Action buttons
        self.action_buttons = ActionButtonsWidget()
        
        controls_layout.addLayout(input_row)
        controls_layout.addWidget(self.action_buttons)
        
        main_layout.addWidget(controls_group)
        
        # Middle section - Main content with splitter
        splitter = QSplitter(Qt.Horizontal)
        
        # Left panel - Results and info
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        self.model_info = ModelInfoWidget()
        self.prediction_result = PredictionResultWidget()
        self.evaluation_result = EvaluationResultWidget()
        
        left_layout.addWidget(self.model_info)
        left_layout.addWidget(self.prediction_result)
        left_layout.addWidget(self.evaluation_result)
        left_layout.addStretch()
        
        # Right panel - Charts in tabs
        self.charts_tabs = QTabWidget()
        
        # Price chart tab
        self.price_chart = PriceChart()
        self.charts_tabs.addTab(self.price_chart, "Price Chart")
        
        # Feature importance tab
        self.feature_chart = FeatureImportanceChart()
        self.charts_tabs.addTab(self.feature_chart, "Feature Importance")
        
        # Confusion matrix tab
        self.confusion_chart = ConfusionMatrixChart()
        self.charts_tabs.addTab(self.confusion_chart, "Confusion Matrix")
        
        # Probability chart tab
        self.prob_chart = ProbabilityChart()
        self.charts_tabs.addTab(self.prob_chart, "Probabilities")
        
        splitter.addWidget(left_panel)
        splitter.addWidget(self.charts_tabs)
        splitter.setSizes([350, 850])
        
        main_layout.addWidget(splitter)
        
        # Bottom - Status bar
        self.status_bar = StatusBarWidget()
        main_layout.addWidget(self.status_bar)
    
    def _setup_menu(self):
        """Set up menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("File")
        
        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Model menu
        model_menu = menubar.addMenu("Model")
        
        load_action = QAction("Load Model", self)
        load_action.triggered.connect(self._on_load_model)
        model_menu.addAction(load_action)
        
        # Help menu
        help_menu = menubar.addMenu("Help")
        
        about_action = QAction("About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)
    
    def _connect_signals(self):
        """Connect widget signals to slots."""
        self.action_buttons.train_clicked.connect(self._on_train)
        self.action_buttons.predict_clicked.connect(self._on_predict)
        self.action_buttons.evaluate_clicked.connect(self._on_evaluate)
        self.action_buttons.optimize_clicked.connect(self._on_optimize)
        self.ticker_input.ticker_changed.connect(self._on_ticker_changed)
    
    def _get_current_ticker(self) -> Optional[str]:
        """Get and validate current ticker."""
        ticker = self.ticker_input.get_ticker()
        if not ticker:
            QMessageBox.warning(self, "Input Error", "Please enter a ticker symbol")
            return None
        return ticker
    
    def _on_ticker_changed(self, ticker: str):
        """Handle ticker change."""
        # Check if we have a saved model for this ticker
        model_store = ModelStore()
        model_data = model_store.load_model(ticker)
        
        if model_data:
            self.model_info.update_info(
                ticker=ticker,
                trained_date=model_data.get('created_at', 'Unknown'),
                accuracy=model_data.get('metrics', {}).get('accuracy'),
                horizon=model_data.get('params', {}).get('prediction_horizon'),
                threshold=model_data.get('params', {}).get('bullish_threshold')
            )
            self.status_bar.set_status(f"Loaded existing model for {ticker}")
        else:
            self.model_info.update_info(ticker=ticker)
            self.status_bar.set_status(f"No existing model for {ticker}")
    
    def _on_train(self):
        """Handle train button click."""
        ticker = self._get_current_ticker()
        if not ticker:
            return
        
        self._start_worker("train", {
            'ticker': ticker,
            'horizon': self.horizon_selector.get_horizon(),
            'threshold': self.threshold_selector.get_threshold(),
            'config': self.config.get('defaults', {})
        })
    
    def _on_predict(self):
        """Handle predict button click."""
        ticker = self._get_current_ticker()
        if not ticker:
            return
        
        self._start_worker("predict", {
            'ticker': ticker,
            'horizon': self.horizon_selector.get_horizon(),
            'threshold': self.threshold_selector.get_threshold(),
            'config': self.config.get('defaults', {})
        })
    
    def _on_evaluate(self):
        """Handle evaluate button click."""
        ticker = self._get_current_ticker()
        if not ticker:
            return
        
        self._start_worker("evaluate", {
            'ticker': ticker,
            'horizon': self.horizon_selector.get_horizon(),
            'threshold': self.threshold_selector.get_threshold(),
            'config': self.config.get('defaults', {})
        })
    
    def _on_optimize(self):
        """Handle optimize button click."""
        ticker = self._get_current_ticker()
        if not ticker:
            return
        
        # Show optimization dialog
        self.opt_dialog = OptimizationDialog(self)
        self.opt_dialog.cancelled.connect(self._cancel_worker)
        self.opt_dialog.show()
        
        self._start_worker("optimize", {
            'ticker': ticker,
            'config': self.config
        })
    
    def _start_worker(self, operation: str, params: Dict[str, Any]):
        """Start background worker thread."""
        if self.worker and self.worker.isRunning():
            QMessageBox.warning(self, "Busy", "Another operation is in progress")
            return
        
        self.action_buttons.set_enabled(False)
        self.status_bar.set_status(f"Starting {operation}...")
        
        self.worker = WorkerThread(operation, params)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.error.connect(self._on_worker_error)
        self.worker.start()
    
    def _cancel_worker(self):
        """Cancel running worker."""
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
    
    def _on_worker_progress(self, data: dict):
        """Handle worker progress update."""
        status = data.get('status', '')
        self.status_bar.set_status(status)
        
        if hasattr(self, 'opt_dialog') and self.opt_dialog.isVisible():
            current = data.get('current', 0)
            total = data.get('total', 100)
            best_score = data.get('best_score', 0)
            best_params = data.get('best_params', {})
            self.opt_dialog.update_progress(current, total, best_score, best_params)
    
    def _on_worker_finished(self, result: dict):
        """Handle worker completion."""
        self.action_buttons.set_enabled(True)
        
        operation = self.worker.operation
        
        if operation == "train":
            metrics = result.get('metrics', {})
            self.status_bar.set_status(
                f"Training complete! Accuracy: {metrics.get('accuracy', 0):.1%}"
            )
            
            # Update model info
            ticker = self.ticker_input.get_ticker()
            self.model_info.update_info(
                ticker=ticker,
                trained_date=datetime.now().strftime("%Y-%m-%d %H:%M"),
                accuracy=metrics.get('accuracy'),
                horizon=self.horizon_selector.get_horizon(),
                threshold=self.threshold_selector.get_threshold()
            )
            
            # Show feature importance
            feature_importances = result.get('metrics', {}).get('feature_importances', {})
            if feature_importances:
                self.feature_chart.plot_importances(feature_importances)
                self.charts_tabs.setCurrentWidget(self.feature_chart)
        
        elif operation == "predict":
            prediction = result.get('prediction')
            df = result.get('df')
            
            if prediction:
                from ..feature_engineering.labeler import TrendLabel
                trend_label = TrendLabel(prediction.label)
                self.prediction_result.update_result(
                    trend=trend_label,
                    confidence=prediction.confidence,
                    probabilities=prediction.probabilities
                )
                
                # Update probability chart
                self.prob_chart.plot_probabilities(
                    prediction.probabilities,
                    title=f"{self.ticker_input.get_ticker()} Prediction"
                )
                self.charts_tabs.setCurrentWidget(self.prob_chart)
                
                # Update price chart
                if df is not None:
                    self.price_chart.plot_price_with_predictions(
                        df.tail(250),
                        title=f"{self.ticker_input.get_ticker()} Price"
                    )
                
                self.status_bar.set_status(
                    f"Prediction: {prediction.label_name} "
                    f"(confidence: {prediction.confidence:.1%})"
                )
        
        elif operation == "evaluate":
            evaluation = result.get('evaluation')
            predictability = result.get('predictability', 'Unknown')
            
            if evaluation:
                self.evaluation_result.update_result(
                    accuracy=evaluation.accuracy,
                    predictability=predictability,
                    per_class_accuracy=evaluation.recall,
                    additional_metrics={
                        'F1 (macro)': evaluation.f1.get('macro', 0),
                        'Precision (macro)': evaluation.precision.get('macro', 0),
                        'Recall (macro)': evaluation.recall.get('macro', 0)
                    }
                )
                
                # Show confusion matrix
                self.confusion_chart.plot_matrix(
                    evaluation.confusion_matrix,
                    title=f"{self.ticker_input.get_ticker()} Confusion Matrix"
                )
                self.charts_tabs.setCurrentWidget(self.confusion_chart)
                
                # Show feature importance if available
                feature_importances = result.get('feature_importances', {})
                if feature_importances:
                    self.feature_chart.plot_importances(feature_importances)
                
                self.status_bar.set_status(
                    f"Evaluation complete! Accuracy: {evaluation.accuracy:.1%}, "
                    f"Predictability: {predictability}"
                )
        
        elif operation == "optimize":
            opt_result = result.get('result')
            metrics = result.get('metrics', {})
            
            if opt_result:
                if hasattr(self, 'opt_dialog') and self.opt_dialog.isVisible():
                    self.opt_dialog.set_completed(
                        opt_result.best_accuracy,
                        opt_result.best_params
                    )
                
                # Update model info
                ticker = self.ticker_input.get_ticker()
                self.model_info.update_info(
                    ticker=ticker,
                    trained_date=datetime.now().strftime("%Y-%m-%d %H:%M"),
                    accuracy=opt_result.best_accuracy,
                    horizon=opt_result.best_params.get('prediction_horizon'),
                    threshold=opt_result.best_params.get('bullish_threshold')
                )
                
                self.status_bar.set_status(
                    f"Optimization complete! Best accuracy: {opt_result.best_accuracy:.1%}"
                )
    
    def _on_worker_error(self, error: str):
        """Handle worker error."""
        self.action_buttons.set_enabled(True)
        self.status_bar.set_status(f"Error: {error}")
        
        if hasattr(self, 'opt_dialog') and self.opt_dialog.isVisible():
            self.opt_dialog.close()
        
        QMessageBox.critical(self, "Error", error)
    
    def _on_load_model(self):
        """Handle load model action."""
        ticker = self._get_current_ticker()
        if ticker:
            self._on_ticker_changed(ticker)
    
    def _show_about(self):
        """Show about dialog."""
        QMessageBox.about(
            self,
            "About Stock Trend Prediction",
            "Stock Trend Prediction v1.0\n\n"
            "ML-based stock trend prediction using XGBoost.\n"
            "Predicts Bullish/Bearish/Sideways trends for 2-6 months.\n\n"
            "Features:\n"
            "• Technical indicator analysis\n"
            "• Automated parameter optimization\n"
            "• Per-stock predictability assessment"
        )
    
    def closeEvent(self, event):
        """Handle window close."""
        if self.worker and self.worker.isRunning():
            reply = QMessageBox.question(
                self, "Confirm Exit",
                "An operation is in progress. Are you sure you want to exit?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            
            if reply == QMessageBox.No:
                event.ignore()
                return
            
            self.worker.cancel()
            self.worker.wait(5000)  # Wait up to 5 seconds
        
        event.accept()


class OptimizationDialog(QDialog):
    """Dialog for showing optimization progress."""
    
    cancelled = pyqtSignal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.setWindowTitle("Optimizing Parameters")
        self.setModal(True)
        self.setMinimumSize(500, 400)
        
        layout = QVBoxLayout(self)
        
        # Add progress widget
        self.progress_widget = OptimizationProgressWidget()
        self.progress_widget.cancel_clicked.connect(self._on_cancel)
        layout.addWidget(self.progress_widget)
        
        # Add optimization chart
        self.opt_chart = OptimizationProgressChart()
        layout.addWidget(self.opt_chart)
    
    def update_progress(
        self,
        current: int,
        total: int,
        best_score: float,
        best_params: Dict[str, Any]
    ):
        """Update progress display."""
        self.progress_widget.update_progress(current, total, best_score, best_params)
        self.opt_chart.update_progress(current, best_score)
    
    def set_completed(self, best_score: float, best_params: Dict[str, Any]):
        """Show completion state."""
        self.progress_widget.set_completed(best_score, best_params)
    
    def _on_cancel(self):
        """Handle cancel button."""
        if self.progress_widget.cancel_btn.text() == "Close":
            self.accept()
        else:
            self.cancelled.emit()
            self.reject()
