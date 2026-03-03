"""Minimal widgets for Stock Trend Prediction v2.

The simplified UI only needs basic widgets — most complexity
moved to the backend BatchPipeline.
"""

from typing import Optional
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont


class StatusBarWidget(QWidget):
    """Simple status bar widget."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 2, 5, 2)

        self.status_label = QLabel("Ready")
        layout.addWidget(self.status_label)
        layout.addStretch()

    def set_status(self, message: str):
        self.status_label.setText(message)
