#!/usr/bin/env python3
"""Main entry point for Stock Trend Prediction application."""

import sys
import os
from pathlib import Path


def main():
    """Launch the application."""
    # Import PyQt5 and create application
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtCore import Qt
    
    # Enable high DPI scaling
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    
    app = QApplication(sys.argv)
    app.setApplicationName("Stock Trend Prediction")
    app.setOrganizationName("StockAnalysis")
    
    # Import using relative imports (when run as python -m src.main)
    from .ui_layer.main_window import MainWindow
    from .utils.logger import setup_logging, get_logger
    
    # Set up logging
    setup_logging()
    logger = get_logger(__name__)
    logger.info("Starting Stock Trend Prediction application")
    
    # Create and show main window
    window = MainWindow()
    window.show()
    
    logger.info("Application window displayed")
    
    # Run event loop
    exit_code = app.exec_()
    
    logger.info(f"Application exiting with code {exit_code}")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
