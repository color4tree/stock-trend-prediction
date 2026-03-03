"""Charts module for visualization components."""

from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from ..feature_engineering.labeler import TrendLabel, TrendLabeler
from ..utils.logger import get_logger


logger = get_logger(__name__)


class PriceChart(FigureCanvas):
    """Interactive price chart with predictions overlay."""
    
    def __init__(self, parent=None, width=10, height=6, dpi=100):
        """Initialize price chart."""
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        
        self.fig.tight_layout(pad=3.0)
    
    def plot_price_with_predictions(
        self,
        df: pd.DataFrame,
        predictions: Optional[pd.DataFrame] = None,
        title: str = "Stock Price"
    ) -> None:
        """
        Plot price chart with predictions overlay.
        
        Args:
            df: DataFrame with 'close' column
            predictions: DataFrame with 'predicted_label' column
            title: Chart title
        """
        self.ax.clear()
        
        # Plot price
        self.ax.plot(df.index, df['close'], color='black', linewidth=1, label='Price')
        
        # Overlay predictions as background colors
        if predictions is not None and 'predicted_label' in predictions.columns:
            colors = TrendLabeler.get_label_colors()
            
            for label_value, color in colors.items():
                mask = predictions['predicted_label'] == label_value
                if mask.any():
                    # Get indices where this prediction occurs
                    label_dates = predictions[mask].index
                    for date in label_dates:
                        if date in df.index:
                            idx = df.index.get_loc(date)
                            if idx < len(df) - 1:
                                self.ax.axvspan(
                                    df.index[idx], df.index[min(idx+1, len(df)-1)],
                                    alpha=0.2, color=color
                                )
        
        self.ax.set_title(title)
        self.ax.set_xlabel('Date')
        self.ax.set_ylabel('Price')
        self.ax.legend(loc='upper left')
        self.ax.grid(True, alpha=0.3)
        
        # Rotate x-axis labels
        plt.setp(self.ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        self.fig.tight_layout()
        self.draw()
    
    def plot_actual_vs_predicted(
        self,
        df: pd.DataFrame,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "Actual vs Predicted Trends"
    ) -> None:
        """
        Plot actual vs predicted trends comparison.
        
        Args:
            df: DataFrame with price data
            y_true: Actual labels
            y_pred: Predicted labels
            title: Chart title
        """
        self.ax.clear()
        
        # Create comparison DataFrame
        comparison = pd.DataFrame({
            'actual': y_true,
            'predicted': y_pred,
            'correct': y_true == y_pred
        }, index=df.index[:len(y_true)])
        
        # Plot price
        price_data = df['close'].loc[comparison.index]
        self.ax.plot(price_data.index, price_data.values, color='black', linewidth=1)
        
        # Color by correctness
        for i, (idx, row) in enumerate(comparison.iterrows()):
            color = '#44FF44' if row['correct'] else '#FF4444'
            if i < len(comparison) - 1:
                next_idx = comparison.index[i + 1]
                self.ax.axvspan(idx, next_idx, alpha=0.3, color=color)
        
        self.ax.set_title(title)
        self.ax.set_xlabel('Date')
        self.ax.set_ylabel('Price')
        
        # Add accuracy text
        accuracy = comparison['correct'].mean()
        self.ax.text(
            0.02, 0.98, f'Accuracy: {accuracy:.1%}',
            transform=self.ax.transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        )
        
        self.fig.tight_layout()
        self.draw()


class FeatureImportanceChart(FigureCanvas):
    """Bar chart for feature importances."""
    
    def __init__(self, parent=None, width=8, height=6, dpi=100):
        """Initialize feature importance chart."""
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
    
    def plot_importances(
        self,
        importances: Dict[str, float],
        top_n: int = 15,
        title: str = "Feature Importance"
    ) -> None:
        """
        Plot feature importance bar chart.
        
        Args:
            importances: Dictionary of feature name -> importance
            top_n: Number of top features to show
            title: Chart title
        """
        self.ax.clear()
        
        # Sort and take top N
        sorted_features = sorted(
            importances.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_n]
        
        names = [f[0] for f in sorted_features]
        values = [f[1] for f in sorted_features]
        
        # Create horizontal bar chart
        y_pos = np.arange(len(names))
        bars = self.ax.barh(y_pos, values, color='steelblue')
        
        self.ax.set_yticks(y_pos)
        self.ax.set_yticklabels(names)
        self.ax.invert_yaxis()  # Top feature at top
        self.ax.set_xlabel('Importance')
        self.ax.set_title(title)
        
        # Add value labels
        for bar, value in zip(bars, values):
            self.ax.text(
                value + 0.001, bar.get_y() + bar.get_height()/2,
                f'{value:.3f}',
                va='center', fontsize=8
            )
        
        self.fig.tight_layout()
        self.draw()


class ConfusionMatrixChart(FigureCanvas):
    """Confusion matrix visualization."""
    
    def __init__(self, parent=None, width=6, height=5, dpi=100):
        """Initialize confusion matrix chart."""
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
    
    def plot_matrix(
        self,
        confusion_matrix: np.ndarray,
        labels: List[str] = None,
        title: str = "Confusion Matrix"
    ) -> None:
        """
        Plot confusion matrix heatmap.
        
        Args:
            confusion_matrix: 2D numpy array
            labels: Class labels
            title: Chart title
        """
        self.ax.clear()
        
        if labels is None:
            labels = ["Bearish", "Sideways", "Bullish"]
        
        # Create heatmap
        im = self.ax.imshow(confusion_matrix, cmap='Blues')
        
        # Add colorbar
        self.fig.colorbar(im, ax=self.ax)
        
        # Set ticks and labels
        self.ax.set_xticks(np.arange(len(labels)))
        self.ax.set_yticks(np.arange(len(labels)))
        self.ax.set_xticklabels(labels)
        self.ax.set_yticklabels(labels)
        
        # Rotate x labels
        plt.setp(self.ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Add text annotations
        for i in range(len(labels)):
            for j in range(len(labels)):
                value = confusion_matrix[i, j]
                color = 'white' if value > confusion_matrix.max() / 2 else 'black'
                self.ax.text(
                    j, i, str(int(value)),
                    ha='center', va='center', color=color, fontsize=12
                )
        
        self.ax.set_xlabel('Predicted')
        self.ax.set_ylabel('Actual')
        self.ax.set_title(title)
        
        self.fig.tight_layout()
        self.draw()


class ProbabilityChart(FigureCanvas):
    """Pie/bar chart for prediction probabilities."""
    
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        """Initialize probability chart."""
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
    
    def plot_probabilities(
        self,
        probabilities: Dict[str, float],
        title: str = "Prediction Probabilities"
    ) -> None:
        """
        Plot prediction probabilities as pie chart.
        
        Args:
            probabilities: Dictionary with bearish, sideways, bullish probabilities
            title: Chart title
        """
        self.ax.clear()
        
        labels = ['Bearish', 'Sideways', 'Bullish']
        values = [
            probabilities.get('bearish', 0),
            probabilities.get('sideways', 0),
            probabilities.get('bullish', 0)
        ]
        colors = ['#FF4444', '#888888', '#44FF44']
        
        # Create pie chart
        wedges, texts, autotexts = self.ax.pie(
            values, labels=labels, colors=colors,
            autopct='%1.1f%%', startangle=90,
            explode=[0.05 if v == max(values) else 0 for v in values]
        )
        
        # Style
        for autotext in autotexts:
            autotext.set_fontsize(10)
            autotext.set_fontweight('bold')
        
        self.ax.set_title(title)
        
        self.fig.tight_layout()
        self.draw()


class OptimizationProgressChart(FigureCanvas):
    """Chart for showing optimization progress."""
    
    def __init__(self, parent=None, width=8, height=4, dpi=100):
        """Initialize optimization progress chart."""
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        
        self.iterations = []
        self.best_scores = []
    
    def reset(self) -> None:
        """Reset the chart data."""
        self.iterations = []
        self.best_scores = []
        self.ax.clear()
        self.draw()
    
    def update_progress(
        self,
        iteration: int,
        best_score: float,
        title: str = "Optimization Progress"
    ) -> None:
        """
        Update optimization progress.
        
        Args:
            iteration: Current iteration number
            best_score: Current best score
            title: Chart title
        """
        self.iterations.append(iteration)
        self.best_scores.append(best_score)
        
        self.ax.clear()
        self.ax.plot(self.iterations, self.best_scores, 'b-', linewidth=2)
        self.ax.scatter(self.iterations[-1], self.best_scores[-1], color='red', s=50, zorder=5)
        
        self.ax.set_xlabel('Iteration')
        self.ax.set_ylabel('Best Accuracy')
        self.ax.set_title(f'{title} - Best: {best_score:.2%}')
        self.ax.grid(True, alpha=0.3)
        
        # Set y-axis limits
        if self.best_scores:
            min_score = min(self.best_scores)
            max_score = max(self.best_scores)
            margin = (max_score - min_score) * 0.1 or 0.05
            self.ax.set_ylim(min_score - margin, min(max_score + margin, 1.0))
        
        self.fig.tight_layout()
        self.draw()
