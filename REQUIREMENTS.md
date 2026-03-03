# Stock Trend Prediction - Requirements Document

## 1. Project Overview

**Application Name:** Stock Trend Prediction  
**Version:** 2.0.0  
**Purpose:** Batch-process multiple stocks — optimize, train, predict, and rank by predictability  
**Target Platform:** macOS Desktop Application

## 2. Business Requirements

### BR1: Multi-Stock Batch Processing
The system shall accept multiple stock tickers (up to 20) and automatically process them all in one operation: optimize parameters, train a per-stock model, predict trends, and rank results by predictability.

### BR2: Automated Backend Pipeline
All heavy processing (data fetching, feature engineering, optimization, training, prediction, evaluation) runs in the backend. The UI is simplified to input tickers and view results.

### BR3: Per-Stock Model Customization
Each stock gets its own optimized parameters and trained model. The system recognizes that different stocks require different indicator configurations.

### BR4: Predictability Ranking
After processing all stocks, the system sorts and displays them ranked by prediction accuracy (predictability), so users can focus on the most predictable stocks.

### BR5: Trend Prediction Display
For each processed stock, the system displays the predicted trend (Bullish/Bearish/Sideways) with confidence score.

### BR6: Desktop Application
The system shall be a standalone macOS desktop application with a minimal graphical user interface.

## 3. Functional Requirements

### FR1: Data Acquisition
- **FR1.1**: Download historical daily OHLCV data from Yahoo Finance (via yfinance)
- **FR1.2**: Fetch 5 years of data per stock for training
- **FR1.3**: Cache downloaded data locally with configurable expiration
- **FR1.4**: Support batch fetching for multiple tickers

### FR2: Feature Engineering
- **FR2.1**: Calculate moving averages (configurable periods)
- **FR2.2**: Calculate MA crossover signals
- **FR2.3**: Calculate RSI with parameterized period
- **FR2.4**: Calculate MACD with parameterized fast/slow/signal periods
- **FR2.5**: Calculate Bollinger Bands
- **FR2.6**: Calculate ATR for volatility
- **FR2.7**: Calculate volume-based indicators (OBV, volume MA ratio)
- **FR2.8**: Calculate momentum features (ROC, price position)
- **FR2.9**: Calculate rolling statistics (returns, volatility, skewness)

### FR3: Trend Labeling
- **FR3.1**: 3-class labels: Bullish (>threshold), Bearish (<-threshold), Sideways
- **FR3.2**: Configurable prediction horizons (40-120 trading days)
- **FR3.3**: Configurable trend thresholds

### FR4: Automated Per-Stock Pipeline (Backend)
- **FR4.1**: For each ticker, run the complete pipeline automatically:
  1. Fetch data
  2. Optimize parameters (random search, 100 iterations)
  3. Train model with optimized parameters
  4. Evaluate model accuracy
  5. Generate current trend prediction
- **FR4.2**: Process stocks sequentially (one at a time) with progress updates
- **FR4.3**: Skip stocks that fail (insufficient data, API errors) and continue with remaining
- **FR4.4**: Save optimized parameters and trained models per stock

### FR5: Results Ranking & Display
- **FR5.1**: Sort all processed stocks by prediction accuracy (descending)
- **FR5.2**: Display for each stock: ticker, accuracy, predictability level, predicted trend, confidence
- **FR5.3**: Color-code trends: green=Bullish, red=Bearish, gray=Sideways
- **FR5.4**: Color-code predictability: green=High, yellow=Moderate, red=Low

### FR6: Simplified User Interface
- **FR6.1**: Text area for entering multiple tickers (comma or space separated)
- **FR6.2**: Single "Analyze All" button to start the batch pipeline
- **FR6.3**: Progress display showing current stock being processed, overall progress
- **FR6.4**: Results table sorted by predictability
- **FR6.5**: Status bar with current operation
- **FR6.6**: Cancel button to stop processing

### FR7: Model Persistence
- **FR7.1**: Save trained models to disk per stock
- **FR7.2**: Save optimized parameters per stock
- **FR7.3**: Load previously saved models for display on startup

## 4. Non-Functional Requirements

### NFR1: Performance
- Per-stock optimization: ~2-5 minutes (100 random search iterations)
- Total batch of 10 stocks: ~20-50 minutes
- UI remains responsive during processing (background thread)

### NFR2: Accuracy Targets
- Per-stock optimized model should achieve >60% accuracy for moderately predictable stocks
- System identifies which stocks are predictable (High >75%, Moderate 60-75%, Low <60%)

### NFR3: Reliability
- Handle API failures gracefully, skip failed stocks
- Continue processing remaining stocks after individual failures

### NFR4: Maintainability
- PEP 8 style, type hints, modular architecture
- Unit tests for core modules

## 5. Technical Architecture

### 5.1 Technology Stack
- **Language**: Python 3.8+
- **ML Framework**: XGBoost (with sklearn fallback), scikit-learn
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib
- **GUI Framework**: PyQt5
- **Data Source**: yfinance

### 5.2 Module Structure
    src/
    ├── main.py                     # Application entry point
    ├── config.json                 # Configuration settings
    ├── data_layer/
    │   ├── data_fetcher.py         # Yahoo Finance data download
    │   └── cache_manager.py        # Local data caching
    ├── feature_engineering/
    │   ├── technical_indicators.py  # TA calculations
    │   ├── feature_builder.py       # Feature matrix construction
    │   └── labeler.py               # Trend label generation
    ├── ml_models/
    │   ├── trainer.py              # Model training
    │   ├── predictor.py            # Prediction interface
    │   ├── evaluator.py            # Model evaluation metrics
    │   ├── optimizer.py            # Parameter optimization
    │   ├── model_store.py          # Model persistence
    │   └── batch_pipeline.py       # NEW: orchestrates per-stock pipeline
    ├── ui_layer/
    │   ├── main_window.py          # Simplified main window
    │   ├── charts.py               # Result visualization (minimal)
    │   └── widgets.py              # Custom UI widgets (minimal)
    └── utils/
        ├── logger.py               # Logging utilities
        └── validators.py           # Data validation

### 5.3 Data Flow
    User enters tickers (up to 20)
           ↓
    BatchPipeline processes each ticker:
        Yahoo Finance → DataFetcher → FeatureBuilder → Optimizer
           → Trainer → Evaluator → Predictor
           ↓
    Results collected, sorted by accuracy
           ↓
    UI displays ranked results table

## 6. Configuration

| Parameter | Default | Optimizable | Description |
|-----------|---------|------------|-------------|
| prediction_horizon | 60 | Yes | Trading days to predict ahead |
| bullish_threshold | 0.10 | Yes | Min % increase for bullish |
| bearish_threshold | -0.10 | Yes | Min % decrease for bearish |
| optimization_iterations | 100 | No | Random search iterations |
| ma_periods | [20,50,100,200] | Yes | Moving average periods |
| rsi_period | 14 | Yes | RSI period |
| macd_fast/slow/signal | 12/25/9 | Yes | MACD parameters |
| bb_period/std | 20/2.0 | Yes | Bollinger Bands parameters |
| atr_period | 14 | Yes | ATR period |
| roc_period | 10 | Yes | Rate of Change period |

## 7. Risk Disclaimer

**IMPORTANT**: This application is for educational and research purposes only. Stock market predictions are inherently uncertain. Do not make investment decisions based solely on this application.

---

*Document Version: 2.0*  
*Updated: March 2, 2026*
