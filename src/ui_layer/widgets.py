"""Custom UI widgets for the application."""

from typing import Callable, Optional, List, Dict, Any
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QComboBox, QProgressBar, QGroupBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QSpinBox,
    QDoubleSpinBox, QFrame, QSizePolicy, QMessageBox
)
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont, QColor

from ..feature_engineering.labeler import TrendLabel
from ..utils.validators import validate_ticker


class TickerInputWidget(QWidget):
    """Widget for ticker symbol input with validation."""
    
    ticker_changed = pyqtSignal(str)  # Emitted when valid ticker is entered
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.label = QLabel("Ticker Symbol:")
        self.input = QLineEdit()
        self.input.setPlaceholderText("e.g., AAPL, MSFT")
        self.input.setMaxLength(10)
        self.input.setFixedWidth(100)
        self.input.textChanged.connect(self._on_text_changed)
        
        self.status_label = QLabel()
        
        layout.addWidget(self.label)
        layout.addWidget(self.input)
        layout.addWidget(self.status_label)
        layout.addStretch()
    
    def _on_text_changed(self, text: str):
        """Handle text change and validation."""
        text = text.strip().upper()
        if text:
            is_valid, message = validate_ticker(text)
            if is_valid:
                self.status_label.setText("✓")
                self.status_label.setStyleSheet("color: green;")
                self.ticker_changed.emit(text)
            else:
                self.status_label.setText("✗")
                self.status_label.setStyleSheet("color: red;")
        else:
            self.status_label.setText("")
    
    def get_ticker(self) -> str:
        """Get current ticker value."""
        return self.input.text().strip().upper()
    
    def set_ticker(self, ticker: str):
        """Set ticker value."""
        self.input.setText(ticker.upper())


class HorizonSelectorWidget(QWidget):
    """Widget for selecting prediction horizon."""
    
    horizon_changed = pyqtSignal(int)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.label = QLabel("Prediction Horizon:")
        self.combo = QComboBox()
        
        # Add horizon options
        horizons = [40, 60, 80, 100, 120]
        for h in horizons:
            months = h / 20  # Approximate trading days per month
            self.combo.addItem(f"{h} days (~{months:.0f} months)", h)
        
        self.combo.setCurrentIndex(2)  # Default to 80 days
        self.combo.currentIndexChanged.connect(self._on_selection_changed)
        
        layout.addWidget(self.label)
        layout.addWidget(self.combo)
        layout.addStretch()
    
    def _on_selection_changed(self, index: int):
        """Handle selection change."""
        horizon = self.combo.currentData()
        self.horizon_changed.emit(horizon)
    
    def get_horizon(self) -> int:
        """Get selected horizon."""
        return self.combo.currentData()
    
    def set_horizon(self, horizon: int):
        """Set horizon value."""
        index = self.combo.findData(horizon)
        if index >= 0:
            self.combo.setCurrentIndex(index)


class ThresholdSelectorWidget(QWidget):
    """Widget for selecting trend threshold."""
    
    threshold_changed = pyqtSignal(float)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.label = QLabel("Trend Threshold:")
        self.combo = QComboBox()
        
        # Add threshold options
        thresholds = [5, 8, 10, 12, 15]
        for t in thresholds:
            self.combo.addItem(f"±{t}%", t / 100)
        
        self.combo.setCurrentIndex(2)  # Default to 10%
        self.combo.currentIndexChanged.connect(self._on_selection_changed)
        
        layout.addWidget(self.label)
        layout.addWidget(self.combo)
        layout.addStretch()
    
    def _on_selection_changed(self, index: int):
        """Handle selection change."""
        threshold = self.combo.currentData()
        self.threshold_changed.emit(threshold)
    
    def get_threshold(self) -> float:
        """Get selected threshold."""
        return self.combo.currentData()
    
    def set_threshold(self, threshold: float):
        """Set threshold value."""
        # Convert to percentage for lookup
        index = self.combo.findData(threshold)
        if index >= 0:
            self.combo.setCurrentIndex(index)


class ActionButtonsWidget(QWidget):
    """Widget containing main action buttons."""
    
    train_clicked = pyqtSignal()
    predict_clicked = pyqtSignal()
    evaluate_clicked = pyqtSignal()
    optimize_clicked = pyqtSignal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Train Model button
        self.train_btn = QPushButton("Train Model")
        self.train_btn.setMinimumWidth(120)
        self.train_btn.clicked.connect(self.train_clicked.emit)
        
        # Predict button
        self.predict_btn = QPushButton("Predict Trend")
        self.predict_btn.setMinimumWidth(120)
        self.predict_btn.clicked.connect(self.predict_clicked.emit)
        
        # Evaluate button
        self.evaluate_btn = QPushButton("Evaluate Stock")
        self.evaluate_btn.setMinimumWidth(120)
        self.evaluate_btn.clicked.connect(self.evaluate_clicked.emit)
        
        # Optimize button
        self.optimize_btn = QPushButton("Optimize for Stock")
        self.optimize_btn.setMinimumWidth(140)
        self.optimize_btn.setStyleSheet("font-weight: bold;")
        self.optimize_btn.clicked.connect(self.optimize_clicked.emit)
        
        layout.addWidget(self.train_btn)
        layout.addWidget(self.predict_btn)
        layout.addWidget(self.evaluate_btn)
        layout.addWidget(self.optimize_btn)
        layout.addStretch()
    
    def set_enabled(self, enabled: bool):
        """Enable or disable all buttons."""
        self.train_btn.setEnabled(enabled)
        self.predict_btn.setEnabled(enabled)
        self.evaluate_btn.setEnabled(enabled)
        self.optimize_btn.setEnabled(enabled)


class PredictionResultWidget(QWidget):
    """Widget displaying prediction results."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Title
        title = QLabel("Prediction Results")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addWidget(title)
        
        # Results frame
        self.frame = QFrame()
        self.frame.setFrameStyle(QFrame.StyledPanel)
        frame_layout = QVBoxLayout(self.frame)
        
        # Trend label
        self.trend_label = QLabel("Trend: --")
        self.trend_label.setFont(QFont("Arial", 16, QFont.Bold))
        frame_layout.addWidget(self.trend_label)
        
        # Confidence
        self.confidence_label = QLabel("Confidence: --%")
        frame_layout.addWidget(self.confidence_label)
        
        # Probabilities
        self.prob_labels = {
            'bullish': QLabel("Bullish: --%"),
            'sideways': QLabel("Sideways: --%"),
            'bearish': QLabel("Bearish: --%")
        }
        for label in self.prob_labels.values():
            frame_layout.addWidget(label)
        
        layout.addWidget(self.frame)
    
    def update_result(
        self,
        trend: TrendLabel,
        confidence: float,
        probabilities: Dict[str, float]
    ):
        """Update displayed results."""
        # Set trend with color
        trend_name = trend.name.capitalize()
        colors = {
            TrendLabel.BULLISH: '#44FF44',
            TrendLabel.SIDEWAYS: '#888888',
            TrendLabel.BEARISH: '#FF4444'
        }
        color = colors.get(trend, '#000000')
        
        self.trend_label.setText(f"Trend: {trend_name}")
        self.trend_label.setStyleSheet(f"color: {color};")
        
        self.confidence_label.setText(f"Confidence: {confidence:.1%}")
        
        self.prob_labels['bullish'].setText(
            f"Bullish: {probabilities.get('bullish', 0):.1%}"
        )
        self.prob_labels['sideways'].setText(
            f"Sideways: {probabilities.get('sideways', 0):.1%}"
        )
        self.prob_labels['bearish'].setText(
            f"Bearish: {probabilities.get('bearish', 0):.1%}"
        )
    
    def clear(self):
        """Clear results."""
        self.trend_label.setText("Trend: --")
        self.trend_label.setStyleSheet("")
        self.confidence_label.setText("Confidence: --%")
        for label in self.prob_labels.values():
            label.setText(label.text().split(":")[0] + ": --%")


class EvaluationResultWidget(QWidget):
    """Widget displaying evaluation/predictability results."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Title
        title = QLabel("Evaluation Results")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addWidget(title)
        
        # Predictability indicator
        self.predictability_label = QLabel("Predictability: --")
        self.predictability_label.setFont(QFont("Arial", 12, QFont.Bold))
        layout.addWidget(self.predictability_label)
        
        # Metrics table
        self.metrics_table = QTableWidget()
        self.metrics_table.setColumnCount(2)
        self.metrics_table.setHorizontalHeaderLabels(["Metric", "Value"])
        self.metrics_table.horizontalHeader().setStretchLastSection(True)
        self.metrics_table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.metrics_table)
    
    def update_result(
        self,
        accuracy: float,
        predictability: str,
        per_class_accuracy: Dict[str, float],
        additional_metrics: Optional[Dict[str, float]] = None
    ):
        """Update displayed evaluation results."""
        # Set predictability with color
        colors = {
            'high': '#44FF44',
            'moderate': '#FFAA00',
            'low': '#FF4444'
        }
        color = colors.get(predictability.lower(), '#888888')
        self.predictability_label.setText(f"Predictability: {predictability.upper()}")
        self.predictability_label.setStyleSheet(f"color: {color};")
        
        # Build metrics list
        metrics = [
            ("Overall Accuracy", f"{accuracy:.1%}"),
            ("Bullish Accuracy", f"{per_class_accuracy.get('bullish', 0):.1%}"),
            ("Sideways Accuracy", f"{per_class_accuracy.get('sideways', 0):.1%}"),
            ("Bearish Accuracy", f"{per_class_accuracy.get('bearish', 0):.1%}"),
        ]
        
        if additional_metrics:
            for name, value in additional_metrics.items():
                if isinstance(value, float):
                    metrics.append((name, f"{value:.3f}"))
                else:
                    metrics.append((name, str(value)))
        
        # Update table
        self.metrics_table.setRowCount(len(metrics))
        for i, (name, value) in enumerate(metrics):
            self.metrics_table.setItem(i, 0, QTableWidgetItem(name))
            self.metrics_table.setItem(i, 1, QTableWidgetItem(value))
    
    def clear(self):
        """Clear results."""
        self.predictability_label.setText("Predictability: --")
        self.predictability_label.setStyleSheet("")
        self.metrics_table.setRowCount(0)


class OptimizationProgressWidget(QWidget):
    """Widget displaying optimization progress."""
    
    cancel_clicked = pyqtSignal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Title
        title = QLabel("Optimization Progress")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addWidget(title)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)
        layout.addWidget(self.progress_bar)
        
        # Status label
        self.status_label = QLabel("Waiting to start...")
        layout.addWidget(self.status_label)
        
        # Current best
        self.best_label = QLabel("Best Accuracy: --%")
        self.best_label.setFont(QFont("Arial", 12, QFont.Bold))
        layout.addWidget(self.best_label)
        
        # Current params
        self.params_label = QLabel("Best Parameters: --")
        layout.addWidget(self.params_label)
        
        # Cancel button
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel_clicked.emit)
        layout.addWidget(self.cancel_btn)
    
    def update_progress(
        self,
        current: int,
        total: int,
        best_score: float,
        best_params: Optional[Dict[str, Any]] = None
    ):
        """Update progress display."""
        progress = int((current / total) * 100) if total > 0 else 0
        self.progress_bar.setValue(progress)
        
        self.status_label.setText(f"Evaluating combination {current}/{total}")
        self.best_label.setText(f"Best Accuracy: {best_score:.1%}")
        
        if best_params:
            params_str = ", ".join(f"{k}={v}" for k, v in best_params.items())
            self.params_label.setText(f"Best Parameters: {params_str}")
    
    def set_completed(self, best_score: float, best_params: Dict[str, Any]):
        """Show completion state."""
        self.progress_bar.setValue(100)
        self.status_label.setText("Optimization Complete!")
        self.best_label.setText(f"Final Best Accuracy: {best_score:.1%}")
        
        params_str = ", ".join(f"{k}={v}" for k, v in best_params.items())
        self.params_label.setText(f"Optimal Parameters: {params_str}")
        
        self.cancel_btn.setText("Close")
    
    def reset(self):
        """Reset to initial state."""
        self.progress_bar.setValue(0)
        self.status_label.setText("Waiting to start...")
        self.best_label.setText("Best Accuracy: --%")
        self.params_label.setText("Best Parameters: --")
        self.cancel_btn.setText("Cancel")


class ModelInfoWidget(QWidget):
    """Widget displaying model information."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Title
        title = QLabel("Model Information")
        title.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addWidget(title)
        
        # Info labels
        self.ticker_label = QLabel("Ticker: --")
        self.trained_label = QLabel("Last Trained: --")
        self.accuracy_label = QLabel("Training Accuracy: --%")
        self.horizon_label = QLabel("Horizon: -- days")
        self.threshold_label = QLabel("Threshold: ±--%")
        
        layout.addWidget(self.ticker_label)
        layout.addWidget(self.trained_label)
        layout.addWidget(self.accuracy_label)
        layout.addWidget(self.horizon_label)
        layout.addWidget(self.threshold_label)
    
    def update_info(
        self,
        ticker: str,
        trained_date: Optional[str] = None,
        accuracy: Optional[float] = None,
        horizon: Optional[int] = None,
        threshold: Optional[float] = None
    ):
        """Update model information display."""
        self.ticker_label.setText(f"Ticker: {ticker}")
        
        if trained_date:
            self.trained_label.setText(f"Last Trained: {trained_date}")
        else:
            self.trained_label.setText("Last Trained: Not trained")
        
        if accuracy is not None:
            self.accuracy_label.setText(f"Training Accuracy: {accuracy:.1%}")
        else:
            self.accuracy_label.setText("Training Accuracy: --%")
        
        if horizon is not None:
            months = horizon / 20
            self.horizon_label.setText(f"Horizon: {horizon} days (~{months:.0f} mo)")
        else:
            self.horizon_label.setText("Horizon: -- days")
        
        if threshold is not None:
            self.threshold_label.setText(f"Threshold: ±{threshold*100:.0f}%")
        else:
            self.threshold_label.setText("Threshold: ±--%")
    
    def clear(self):
        """Clear model information."""
        self.ticker_label.setText("Ticker: --")
        self.trained_label.setText("Last Trained: --")
        self.accuracy_label.setText("Training Accuracy: --%")
        self.horizon_label.setText("Horizon: -- days")
        self.threshold_label.setText("Threshold: ±--%")


class StatusBarWidget(QWidget):
    """Custom status bar widget."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 2, 5, 2)
        
        self.status_label = QLabel("Ready")
        self.progress_label = QLabel("")
        
        layout.addWidget(self.status_label)
        layout.addStretch()
        layout.addWidget(self.progress_label)
    
    def set_status(self, message: str):
        """Set status message."""
        self.status_label.setText(message)
    
    def set_progress(self, message: str):
        """Set progress message."""
        self.progress_label.setText(message)
    
    def clear_progress(self):
        """Clear progress message."""
        self.progress_label.setText("")
