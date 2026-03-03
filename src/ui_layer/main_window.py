"""Simplified main window for Stock Trend Prediction v2.

The UI is minimal: enter tickers, click Analyze, view ranked results.
All heavy processing happens in the backend BatchPipeline.
"""

import json
from pathlib import Path
from typing import Optional, Dict, Any, List

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QMessageBox, QLabel, QTextEdit, QPushButton, QProgressBar,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QSplitter, QAction,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor

from ..ml_models.batch_pipeline import BatchPipeline, StockResult
from ..utils.logger import get_logger


logger = get_logger(__name__)


# ─── Worker thread ────────────────────────────────────────────────────

class BatchWorkerThread(QThread):
    """Background thread for running BatchPipeline."""

    progress = pyqtSignal(str, int, int, str)  # phase, idx, total, message
    finished = pyqtSignal(list)  # List[StockResult]
    error = pyqtSignal(str)

    def __init__(self, tickers: List[str], config: Dict[str, Any]):
        super().__init__()
        self.tickers = tickers
        self.config = config
        self._pipeline: Optional[BatchPipeline] = None

    def cancel(self):
        if self._pipeline:
            self._pipeline.cancel()

    def run(self):
        try:
            self._pipeline = BatchPipeline(
                config=self.config,
                n_optimization_iter=self.config.get(
                    "optimization", {}
                ).get("random_n_iter", 100),
            )

            def on_progress(phase, idx, total, msg):
                self.progress.emit(phase, idx, total, msg)

            self._pipeline.set_progress_callback(on_progress)

            results = self._pipeline.run(self.tickers)
            self.finished.emit(results)
        except Exception as e:
            logger.exception("BatchWorkerThread error")
            self.error.emit(str(e))


# ─── Main window ─────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    """Simplified main window: enter tickers → Analyze → view results."""

    def __init__(self):
        super().__init__()

        self.config = self._load_config()
        self.worker: Optional[BatchWorkerThread] = None

        self._setup_ui()
        self._setup_menu()

        self.setWindowTitle("Stock Trend Prediction")
        self.setMinimumSize(900, 600)
        logger.info("MainWindow initialized")

    # ── config ────────────────────────────────────────────────────────

    def _load_config(self) -> Dict[str, Any]:
        config_path = Path(__file__).parent.parent / "config.json"
        try:
            with open(config_path) as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return {}

    # ── UI setup ──────────────────────────────────────────────────────

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # ── Input section ──
        input_group = QGroupBox("Stock Tickers")
        input_layout = QVBoxLayout(input_group)

        hint = QLabel(
            "Enter up to 20 tickers separated by commas or spaces "
            "(e.g. AAPL, MSFT, TSLA, NVDA, QQQ):"
        )
        hint.setWordWrap(True)
        input_layout.addWidget(hint)

        self.ticker_input = QTextEdit()
        self.ticker_input.setPlaceholderText(
            "AAPL, MSFT, TSLA, NVDA, QQQ, SPY, GOOG, AMZN"
        )
        self.ticker_input.setMaximumHeight(60)
        input_layout.addWidget(self.ticker_input)

        # Buttons row
        btn_row = QHBoxLayout()
        self.analyze_btn = QPushButton("Analyze All")
        self.analyze_btn.setMinimumWidth(140)
        self.analyze_btn.setFont(QFont("Arial", 13, QFont.Bold))
        self.analyze_btn.clicked.connect(self._on_analyze)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setMinimumWidth(100)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._on_cancel)

        btn_row.addWidget(self.analyze_btn)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addStretch()
        input_layout.addLayout(btn_row)

        layout.addWidget(input_group)

        # ── Progress section ──
        progress_group = QGroupBox("Progress")
        progress_layout = QVBoxLayout(progress_group)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(0)
        progress_layout.addWidget(self.progress_bar)

        self.progress_label = QLabel("Ready")
        progress_layout.addWidget(self.progress_label)

        layout.addWidget(progress_group)

        # ── Results table ──
        results_group = QGroupBox("Results — Sorted by Predictability")
        results_layout = QVBoxLayout(results_group)

        self.results_table = QTableWidget()
        self.results_table.setColumnCount(6)
        self.results_table.setHorizontalHeaderLabels([
            "Ticker", "Accuracy", "Predictability",
            "Predicted Trend", "Confidence", "Status",
        ])
        header = self.results_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        self.results_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.results_table.setAlternatingRowColors(True)
        results_layout.addWidget(self.results_table)

        layout.addWidget(results_group, stretch=1)

    def _setup_menu(self):
        menubar = self.menuBar()
        file_menu = menubar.addMenu("File")

        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        help_menu = menubar.addMenu("Help")
        about_action = QAction("About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    # ── actions ───────────────────────────────────────────────────────

    def _parse_tickers(self) -> List[str]:
        """Parse tickers from the text input."""
        raw = self.ticker_input.toPlainText().strip()
        if not raw:
            return []
        # Split on commas, spaces, newlines, tabs
        import re
        parts = re.split(r"[,\s\n\t]+", raw)
        tickers = [t.strip().upper() for t in parts if t.strip()]
        # Deduplicate while preserving order
        seen = set()
        unique = []
        for t in tickers:
            if t not in seen:
                seen.add(t)
                unique.append(t)
        return unique[:20]  # cap at 20

    def _on_analyze(self):
        tickers = self._parse_tickers()
        if not tickers:
            QMessageBox.warning(
                self, "No Tickers",
                "Please enter at least one stock ticker."
            )
            return

        # Confirm
        msg = (
            f"This will optimize, train, and predict for "
            f"{len(tickers)} stock(s):\n\n"
            f"{', '.join(tickers)}\n\n"
            f"This may take several minutes per stock. Continue?"
        )
        reply = QMessageBox.question(
            self, "Confirm Analysis", msg,
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
        )
        if reply != QMessageBox.Yes:
            return

        self._start_batch(tickers)

    def _on_cancel(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.cancel_btn.setEnabled(False)
            self.progress_label.setText("Cancelling...")

    def _start_batch(self, tickers: List[str]):
        """Launch the batch worker thread."""
        self.analyze_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.results_table.setRowCount(0)
        self.progress_bar.setValue(0)
        self.progress_label.setText("Starting...")

        self.worker = BatchWorkerThread(tickers, self.config)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    # ── callbacks ─────────────────────────────────────────────────────

    def _on_progress(self, phase: str, idx: int, total: int, message: str):
        pct = int(((idx) / total) * 100) if total > 0 else 0
        # Bump progress a bit for sub-phases
        sub = {"fetch": 2, "optimize": 50, "train": 70, "save": 85, "predict": 90, "done": 100}
        sub_pct = sub.get(phase, 0)
        overall = int((idx * 100 + sub_pct) / total) if total > 0 else 0
        self.progress_bar.setValue(min(overall, 100))
        self.progress_label.setText(f"({idx + 1}/{total}) {message}")

    def _on_finished(self, results: List[StockResult]):
        self.analyze_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_bar.setValue(100)

        completed = sum(1 for r in results if r.status == "completed")
        self.progress_label.setText(
            f"Done — {completed}/{len(results)} stocks processed successfully"
        )

        self._populate_results_table(results)

    def _on_error(self, error_msg: str):
        self.analyze_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress_label.setText(f"Error: {error_msg}")
        QMessageBox.critical(self, "Error", error_msg)

    # ── results table ─────────────────────────────────────────────────

    def _populate_results_table(self, results: List[StockResult]):
        """Fill the results table with sorted stock results."""
        self.results_table.setRowCount(len(results))

        for row, r in enumerate(results):
            # Ticker
            self._set_cell(row, 0, r.ticker, bold=True)

            # Accuracy
            if r.status == "completed":
                self._set_cell(row, 1, f"{r.accuracy:.1%}")
            else:
                self._set_cell(row, 1, "--")

            # Predictability
            pred_colors = {
                "High": QColor(34, 139, 34),      # green
                "Moderate": QColor(200, 150, 0),   # dark yellow
                "Low": QColor(200, 50, 50),        # red
            }
            self._set_cell(
                row, 2, r.predictability,
                fg=pred_colors.get(r.predictability),
                bold=True,
            )

            # Predicted Trend
            trend_colors = {
                "Bullish": QColor(34, 139, 34),
                "Bearish": QColor(200, 50, 50),
                "Sideways": QColor(120, 120, 120),
            }
            self._set_cell(
                row, 3, r.predicted_trend,
                fg=trend_colors.get(r.predicted_trend),
                bold=True,
            )

            # Confidence
            if r.status == "completed":
                self._set_cell(row, 4, f"{r.confidence:.1%}")
            else:
                self._set_cell(row, 4, "--")

            # Status
            if r.status == "completed":
                self._set_cell(row, 5, "✓ Completed", fg=QColor(34, 139, 34))
            elif r.status == "failed":
                err = r.error or "Unknown error"
                self._set_cell(row, 5, f"✗ {err[:40]}", fg=QColor(200, 50, 50))
            else:
                self._set_cell(row, 5, r.status)

    def _set_cell(
        self,
        row: int,
        col: int,
        text: str,
        fg: Optional[QColor] = None,
        bold: bool = False,
    ):
        item = QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignCenter)
        if fg:
            item.setForeground(fg)
        if bold:
            font = item.font()
            font.setBold(True)
            item.setFont(font)
        self.results_table.setItem(row, col, item)

    # ── misc ──────────────────────────────────────────────────────────

    def _show_about(self):
        QMessageBox.about(
            self,
            "About Stock Trend Prediction",
            "Stock Trend Prediction v2.0\n\n"
            "Batch-process multiple stocks:\n"
            "• Optimize parameters per stock\n"
            "• Train customized ML models\n"
            "• Predict trends (Bullish/Bearish/Sideways)\n"
            "• Rank stocks by predictability\n\n"
            "For educational purposes only."
        )

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            reply = QMessageBox.question(
                self, "Confirm Exit",
                "Analysis is in progress. Exit anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
            self.worker.cancel()
            self.worker.wait(5000)
        event.accept()
