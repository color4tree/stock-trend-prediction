# Stock Trend Prediction - Requirements Document

## 1. Project Overview

**Application Name:** Stock Trend Prediction  
**Version:** 1.0.0  
**Purpose:** Predict long-term stock price trends (2-6 months) using machine learning  
**Target Platform:** macOS Desktop Application

## 2. Business Requirements

### BR1: Long-Term Trend Prediction
The system shall predict stock price trend direction (bullish/bearish/sideways) for 2-6 month time horizons using machine learning models trained on historical daily data.

### BR2: Feature-Rich Analysis
The system shall use multiple technical indicators, price patterns, and market features to make predictions, providing interpretable results.

### BR3: Model Training & Evaluation
The system shall support training models on historical data, evaluating accuracy, and displaying confidence metrics for predictions.

### BR3.1: Per-Stock Optimization
The system shall find optimal indicator parameter combinations for each individual stock, recognizing that different stocks may require different configurations to achieve high accuracy. The goal is not a universal model, but stock-specific optimized configurations.

### BR4: Desktop Application
The system shall be a standalone macOS desktop application with graphical user interface.

### BR5: Integration with Stock Inside Viewer
The system may optionally share data sources and caching mechanisms with the Stock Inside Viewer application.

## 3. Functional Requirements

### FR1: Data Acquisition

- **FR1.1**: Download historical daily OHLCV data from Yahoo Finance (via yfinance)
- **FR1.2**: Support configurable data period (minimum 3 years for training)
- **FR1.3**: Cache downloaded data locally with configurable expiration
- **FR1.4**: Support multiple stock tickers for analysis

### FR2: Feature Engineering

- **FR2.1**: Calculate moving averages (20, 50, 100, 200 day)
- **FR2.2**: Calculate MA crossover signals (golden cross, death cross)
- **FR2.3**: Calculate RSI (Relative Strength Index) with parameterized period (default: 14)
- **FR2.4**: Calculate MACD indicator with parameterized fast, slow, signal periods (default: 12, 25, 9)
- **FR2.5**: Calculate Bollinger Bands with parameterized period and std dev (default: 20-day, 2 std)
- **FR2.6**: Calculate ATR (Average True Range) for volatility
- **FR2.7**: Calculate volume-based indicators (OBV, volume MA ratio)
- **FR2.8**: Calculate price momentum features (ROC, price position in range)
- **FR2.9**: Calculate rolling statistics (returns, volatility, skewness)
- **FR2.10**: Support custom feature windows (30, 60, 90, 120 days)

### FR3: Trend Labeling

- **FR3.1**: Define trend labels based on future price change:
  - **Bullish**: Price increases > threshold (e.g., +10%) over prediction horizon
  - **Bearish**: Price decreases > threshold (e.g., -10%) over prediction horizon
  - **Sideways**: Price change within threshold range
- **FR3.2**: Support configurable prediction horizons (40, 60, 90, 120 trading days)
- **FR3.3**: Support configurable trend thresholds

### FR4: Machine Learning Model

- **FR4.1**: Implement XGBoost classifier for trend prediction
- **FR4.2**: Implement train/validation/test split with time-series awareness (no future leakage)
- **FR4.3**: Support hyperparameter tuning via cross-validation
- **FR4.4**: Calculate and display feature importance scores
- **FR4.5**: Save/load trained models for reuse
- **FR4.6**: Support model versioning and comparison

### FR5: Model Evaluation

- **FR5.1**: Calculate accuracy, precision, recall, F1-score per class
- **FR5.2**: Display confusion matrix
- **FR5.3**: Calculate and display ROC-AUC scores
- **FR5.4**: Backtest predictions on historical data
- **FR5.5**: Display prediction confidence (probability scores)

### FR6: User Interface

- **FR6.1**: Display current trend prediction with confidence score
- **FR6.2**: Show historical chart with predicted vs actual trends
- **FR6.3**: Display feature importance visualization
- **FR6.4**: Allow user to select stock ticker
- **FR6.5**: Allow user to configure prediction horizon
- **FR6.6**: Display model performance metrics
- **FR6.7**: Show prediction probability distribution (bullish/bearish/sideways)
- **FR6.8**: Provide "Train Model" button for retraining
- **FR6.9**: Display training progress and status
- **FR6.10**: Provide "Evaluate Stock" button to run per-stock evaluation
- **FR6.11**: Display per-stock evaluation dashboard with accuracy metrics
- **FR6.12**: Show historical prediction accuracy chart for selected stock
- **FR6.13**: Display simulated P/L based on following predictions
- **FR6.14**: Provide "Optimize for Stock" button to start automated parameter search (see FR9)
- **FR6.15**: Display optimization progress dialog with cancel option
- **FR6.16**: Show optimization results with best parameters found
- **FR6.17**: Display parameter sensitivity chart from optimization analysis
- **FR6.18**: Display stock predictability classification (High/Moderate/Low) based on optimization results

### FR7: Model Persistence

- **FR7.1**: Save trained models to disk
- **FR7.2**: Load pre-trained models on startup
- **FR7.3**: Support model export/import

### FR8: Per-Stock/ETF Model Evaluation

- **FR8.1**: Evaluate model efficiency for a specific stock or ETF using historical data
- **FR8.2**: Display per-stock accuracy metrics (accuracy, precision, recall, F1 for each class)
- **FR8.3**: Show historical prediction timeline with actual vs predicted trends
- **FR8.4**: Calculate profit/loss simulation based on following model predictions
- **FR8.5**: Display win rate (% of correct directional predictions) per stock
- **FR8.6**: Show average prediction confidence for correct vs incorrect predictions
- **FR8.7**: Identify periods where model performed well vs poorly for the stock
- **FR8.8**: Compare model performance across different market conditions (bull/bear/sideways markets)
- **FR8.9**: Generate per-stock evaluation report with summary statistics
- **FR8.10**: Support batch evaluation across multiple stocks/ETFs with comparison view

### FR9: Automated Parameter Optimization

- **FR9.1**: Automatically search for optimal indicator parameter combinations for a specific stock
- **FR9.2**: Define parameter search space for each indicator:
  - MACD: fast [8, 10, 12, 14, 16, 19], slow [25, 50, 80, 90], signal [3, 5, 7, 9, 13]
  - RSI: period [7, 14, 21, 28]
  - Moving Averages: combinations of [10, 20, 50, 100, 200]
  - Bollinger Bands: period [15, 20, 25, 30], std dev [1.5, 2.0, 2.5, 3.0]
  - ATR: period [7, 14, 21, 28]
  - ROC: period [5, 10, 15, 20]
- **FR9.3**: Support optimization strategies:
  - Grid Search: exhaustive search of all parameter combinations
  - Random Search: sample N random combinations
  - Bayesian Optimization: intelligent search based on previous results
- **FR9.4**: Define optimization objective (maximize accuracy, F1-score, or simulated profit)
- **FR9.5**: Use cross-validation during optimization to prevent overfitting
- **FR9.6**: Display optimization progress (current best score, combinations tested)
- **FR9.7**: Generate optimization report with:
  - Best parameter combination found
  - Performance comparison vs default parameters
  - Top 5 performing combinations
  - Parameter sensitivity analysis
- **FR9.8**: Save best parameters per stock to configuration
- **FR9.9**: Support parallel optimization for faster search (multi-threading)
- **FR9.10**: Provide "Optimize for Stock" button in UI to start optimization
- **FR9.11**: Show feature importance for best-performing parameter set
- **FR9.12**: Classify stocks by predictability based on best achievable accuracy:
  - **Highly Predictable**: >75% accuracy achievable
  - **Moderately Predictable**: 60-75% accuracy achievable
  - **Low Predictability**: <60% accuracy (close to random)
- **FR9.13**: Display predictability classification in stock evaluation results
- **FR9.14**: Store optimized parameters separately for each stock (not a universal model)

## 4. Non-Functional Requirements

### NFR1: Performance
- Model training shall complete within 5 minutes for 5 years of daily data
- Predictions shall return within 2 seconds
- UI shall remain responsive during model training (background processing)
- Parameter optimization (grid search) shall complete within 60 minutes for full search space (~2000+ combinations)
- Random search optimization shall complete within 15 minutes for 100 samples
- Optimization progress shall update at least every 5 seconds

### NFR2: Accuracy Targets
- Per-stock optimized model shall achieve minimum 75% directional accuracy on test data for that stock
- Not all stocks are expected to achieve this target; the system identifies which stocks have predictable patterns
- Model shall outperform random baseline (33% for 3-class) for all stocks

### NFR3: Reliability
- Application shall handle API failures gracefully with error messages
- Application shall validate data quality before training

### NFR4: Maintainability
- Code shall follow PEP 8 style guidelines
- Modular architecture for easy extension (new features, models)
- Unit tests for all core modules

### NFR5: Usability
- Clear visualization of predictions and confidence
- Intuitive controls for model configuration
- Progress indicators for long-running operations

## 5. Technical Architecture

### 5.1 Technology Stack
- **Language**: Python 3.8+
- **ML Framework**: XGBoost, scikit-learn
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, mplfinance
- **GUI Framework**: PyQt5
- **Data Source**: yfinance

### 5.2 Module Structure
```
src/
├── main.py                 # Application entry point
├── config.json             # Configuration settings
├── data_layer/
│   ├── data_fetcher.py     # Yahoo Finance data download
│   └── cache_manager.py    # Local data caching
├── feature_engineering/
│   ├── technical_indicators.py  # TA calculations
│   ├── feature_builder.py       # Feature matrix construction
│   └── labeler.py               # Trend label generation
├── ml_models/
│   ├── trainer.py          # Model training logic
│   ├── predictor.py        # Prediction interface
│   ├── evaluator.py        # Model evaluation metrics
│   ├── optimizer.py        # Parameter optimization (grid/random/Bayesian search)
│   └── model_store.py      # Model persistence
├── ui_layer/
│   ├── main_window.py      # Main application window
│   ├── charts.py           # Visualization components
│   └── widgets.py          # Custom UI widgets
└── utils/
    ├── logger.py           # Logging utilities
    └── validators.py       # Data validation
```

### 5.3 Data Flow
```
Yahoo Finance API
       ↓
Data Fetcher (download OHLCV)
       ↓
Cache Manager (local storage)
       ↓
Feature Builder (calculate indicators)
       ↓
Labeler (generate trend labels)
       ↓
Trainer (train XGBoost model)
       ↓
Predictor (generate predictions)
       ↓
UI (display results)
```

## 6. Configuration Options

Configuration parameters are managed by the automated optimization engine (FR9). In Phase 1, the system searches for optimal values per stock. User editing of parameters is planned for Phase 2.

| Parameter | Default | System Optimizable | Search Range | Description |
|-----------|---------|-------------------|--------------|-------------|
| prediction_horizon | 60 | Yes | [40, 60, 80, 100, 120] | Trading days to predict ahead |
| bullish_threshold | 0.10 | Yes | [0.05, 0.08, 0.10, 0.12, 0.15] | Min % increase for bullish label |
| bearish_threshold | -0.10 | Yes | [-0.05, -0.08, -0.10, -0.12, -0.15] | Min % decrease for bearish label |
| training_years | 5 | Yes | [3, 5, 7, 10] | Years of historical data for training |
| test_split | 0.2 | No | - | Fraction of data for testing (fixed for fair comparison) |
| ma_periods | [20, 50, 100, 200] | Yes | Combinations of [10,20,50,100,200] | Moving average periods (list) |
| rsi_period | 14 | Yes | [7, 14, 21, 28] | RSI calculation period |
| macd_fast | 12 | Yes | [8, 10, 12, 14, 16, 19] | MACD fast EMA period |
| macd_slow | 25 | Yes | [25, 50, 80, 90] | MACD slow EMA period |
| macd_signal | 9 | Yes | [3, 5, 7, 9, 13] | MACD signal line period |
| bb_period | 20 | Yes | [15, 20, 25, 30] | Bollinger Bands period |
| bb_std | 2.0 | Yes | [1.5, 2.0, 2.5, 3.0] | Bollinger Bands std deviation multiplier |
| atr_period | 14 | Yes | [7, 14, 21, 28] | Average True Range period |
| roc_period | 10 | Yes | [5, 10, 15, 20] | Rate of Change period |

**Note**: The optimizer (FR9) explores the Search Range to find the best value for each stock. Found optimal parameters are saved per-stock and can be loaded for future predictions.

## 7. Risk Disclaimer

**IMPORTANT**: This application is for educational and research purposes only. Stock market predictions are inherently uncertain. Past performance does not guarantee future results. Users should not make investment decisions based solely on this application's predictions. Always consult with a qualified financial advisor before making investment decisions.

## 8. Future Enhancements (Phase 2+)

- User-configurable technical indicator parameters (manual input for MACD, RSI, MA, BB, ATR)
- Parameter input UI with validation and "Apply Parameters" button
- "Reset to Defaults" button for user parameters
- Support additional ML models (Random Forest, LightGBM, Neural Networks)
- Add fundamental data features (P/E, earnings growth)
- Sector/market correlation analysis
- Multi-stock portfolio prediction
- Real-time prediction updates
- Export predictions to CSV/Excel
- Confidence interval visualization
- Ensemble model voting

## 9. Acceptance Criteria

1. Application launches successfully on macOS
2. Can download and cache historical data for any valid ticker
3. Feature engineering produces valid indicator values
4. Model trains without errors on historical data
5. Predictions display with confidence scores
6. UI shows clear trend direction (bullish/bearish/sideways)
7. Per-stock optimized model achieves >75% accuracy on held-out test data (for stocks with predictable patterns)
8. All unit tests pass
9. Per-stock evaluation shows accuracy metrics and historical performance
10. Simulated P/L calculation works correctly based on prediction history
11. Automated parameter optimization runs and finds improved parameters
12. Optimization results show performance improvement vs defaults
13. Best parameters are saved per-stock and can be applied to predictions
14. System correctly classifies stocks by predictability (High >75%, Moderate 60-75%, Low <60%)

---

*Document Version: 1.0*  
*Created: March 1, 2026*
