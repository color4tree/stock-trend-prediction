# How the Stock Trend Prediction System Works

## Table of Contents
1. [Overview](#1-overview)
2. [End-to-End Pipeline](#2-end-to-end-pipeline)
3. [Step 1: Data Acquisition](#3-step-1-data-acquisition)
4. [Step 2: Feature Engineering](#4-step-2-feature-engineering)
5. [Step 3: Trend Labeling](#5-step-3-trend-labeling)
6. [Step 4: Parameter Optimization](#6-step-4-parameter-optimization)
7. [Step 5: Model Training](#7-step-5-model-training)
8. [Step 6: Model Evaluation](#8-step-6-model-evaluation)
9. [Step 7: Trend Prediction](#9-step-7-trend-prediction)
10. [Step 8: Predictability Ranking](#10-step-8-predictability-ranking)
11. [Model Persistence](#11-model-persistence)
12. [Configuration & Parameter Search Space](#12-configuration--parameter-search-space)
13. [Architecture Diagram](#13-architecture-diagram)

---

## 1. Overview

Stock Trend Prediction is a **batch-processing machine learning system** that predicts whether stocks will go **Bullish**, **Bearish**, or **Sideways** over the next 2–6 months. The system accepts up to 20 stock tickers and processes each one through a complete ML pipeline:

1. **Fetch** 5 years of historical daily price data
2. **Optimize** technical indicator parameters specifically for that stock
3. **Train** a custom ML model using the optimized parameters
4. **Evaluate** model accuracy on held-out test data
5. **Predict** the current trend direction

After all stocks are processed, results are **ranked by prediction accuracy** (predictability) so the user can focus on the most predictable stocks.

### Key Design Philosophy
- **Per-stock customization** — each stock gets its own optimized parameters and trained model, because different stocks behave differently
- **3-class classification** — not just up/down, but Bullish/Bearish/Sideways
- **Time-series aware** — train/test splits respect chronological order (no future data leakage)
- **Automated** — the entire pipeline runs without manual parameter tuning

---

## 2. End-to-End Pipeline

When the user clicks **"Analyze All"**, the `BatchPipeline` class processes each ticker sequentially:

```
User enters: AAPL, MSFT, TSLA, NVDA, QQQ
                    │
                    ▼
    ┌───────────────────────────────┐
    │   For each ticker:            │
    │                               │
    │   1. Fetch 5yr OHLCV data     │──→ Yahoo Finance API (yfinance)
    │   2. Optimize parameters      │──→ 100 random search iterations
    │   3. Train ML model           │──→ GradientBoosting / XGBoost
    │   4. Evaluate on test set     │──→ accuracy, F1, confusion matrix
    │   5. Predict current trend    │──→ Bullish / Bearish / Sideways
    │   6. Save model + params      │──→ disk (joblib + JSON)
    │                               │
    └───────────────────────────────┘
                    │
                    ▼
    Results sorted by accuracy (descending)
    ┌─────────┬──────────┬───────────────┬────────────┬────────────┐
    │ Ticker  │ Accuracy │ Predictability│   Trend    │ Confidence │
    ├─────────┼──────────┼───────────────┼────────────┼────────────┤
    │ NVDA    │ 78.2%    │ High          │ Bullish    │ 72.3%      │
    │ AAPL    │ 66.5%    │ Moderate      │ Sideways   │ 58.1%      │
    │ QQQ     │ 63.1%    │ Moderate      │ Bullish    │ 55.7%      │
    │ MSFT    │ 55.4%    │ Low           │ Bearish    │ 48.2%      │
    │ TSLA    │ 49.8%    │ Low           │ Bullish    │ 41.0%      │
    └─────────┴──────────┴───────────────┴────────────┴────────────┘
```

---

## 3. Step 1: Data Acquisition

**Module:** `src/data_layer/data_fetcher.py` → `DataFetcher`

### What It Does
Downloads **5 years** of daily historical OHLCV (Open, High, Low, Close, Volume) data from Yahoo Finance using the `yfinance` library.

### Process
1. Validate the ticker symbol (1–5 uppercase letters, e.g., `AAPL`, `QQQ`)
2. Calculate date range: `today - 5 years` to `today`
3. Call `yfinance.Ticker(symbol).history(start, end, auto_adjust=True)`
4. Standardize column names to lowercase: `open`, `high`, `low`, `close`, `volume`
5. Drop any rows with NaN values
6. Sort by date ascending

### Data Requirements
- Minimum **500 rows** (approximately 2 years of trading days) required for training
- If a stock has insufficient data, it is **skipped** and marked as failed

### Example Output
| date       | open   | high   | low    | close  | volume     |
|------------|--------|--------|--------|--------|------------|
| 2021-03-02 | 127.49 | 128.72 | 125.01 | 125.12 | 102,260,300|
| 2021-03-03 | 124.81 | 125.71 | 121.84 | 122.06 | 116,307,900|
| ...        | ...    | ...    | ...    | ...    | ...        |
| 2026-03-02 | 198.23 | 201.45 | 197.80 | 200.15 | 45,123,400 |

~1,260 rows for 5 years of trading days.

---

## 4. Step 2: Feature Engineering

**Modules:** 
- `src/feature_engineering/technical_indicators.py` → `TechnicalIndicators`
- `src/feature_engineering/feature_builder.py` → `FeatureBuilder`

### What It Does
Transforms raw OHLCV data into **50+ numerical features** that the ML model uses to detect patterns. These are all based on well-known technical analysis indicators.

### Features Calculated

#### A. Moving Averages (8 features)
For each period in `[20, 50, 100, 200]`:
- **SMA** (Simple Moving Average): average close price over last N days
- **EMA** (Exponential Moving Average): weighted average giving more weight to recent prices

Formula:
$$SMA_n = \frac{1}{n}\sum_{i=0}^{n-1} Close_{t-i}$$
$$EMA_n = Close_t \times \frac{2}{n+1} + EMA_{t-1} \times \frac{n-1}{n+1}$$

#### B. MA Crossover Signals (3 features)
- `ma_cross`: 1 if SMA_20 > SMA_50, else 0
- `golden_cross`: 1 on the day SMA_20 crosses above SMA_50 (bullish signal)
- `death_cross`: 1 on the day SMA_20 crosses below SMA_50 (bearish signal)

#### C. RSI — Relative Strength Index (3 features)
Momentum oscillator measuring speed/magnitude of price changes.

$$RSI = 100 - \frac{100}{1 + \frac{AvgGain}{AvgLoss}}$$

- `rsi`: RSI value (0–100), default period = 14 days
- `rsi_oversold`: 1 if RSI < 30 (potential buy signal)
- `rsi_overbought`: 1 if RSI > 70 (potential sell signal)

#### D. MACD — Moving Average Convergence Divergence (5 features)
Trend-following momentum indicator.

$$MACD = EMA_{fast} - EMA_{slow}$$
$$Signal = EMA_{signal}(MACD)$$
$$Histogram = MACD - Signal$$

Default parameters: fast=12, slow=25, signal=9

- `macd`: MACD line value
- `macd_signal`: Signal line value
- `macd_histogram`: Histogram (MACD − Signal)
- `macd_cross_up`: 1 when MACD crosses above signal (bullish)
- `macd_cross_down`: 1 when MACD crosses below signal (bearish)

#### E. Bollinger Bands (4 features)
Volatility bands placed above and below a moving average.

$$Middle = SMA_{20}$$
$$Upper = Middle + 2\sigma$$
$$Lower = Middle - 2\sigma$$

- `bb_middle`, `bb_upper`, `bb_lower`: Band values
- `bb_width`: $(Upper - Lower) / Middle$ — measures volatility
- `bb_position`: $(Close - Lower) / (Upper - Lower)$ — where price sits in the band (0 to 1)

#### F. ATR — Average True Range (2 features)
Volatility measure based on the range of price movement.

$$TR = \max(High - Low, |High - PrevClose|, |Low - PrevClose|)$$
$$ATR = EMA_{14}(TR)$$

- `atr`: ATR value
- `atr_pct`: ATR as percentage of close price = $(ATR / Close) \times 100$

#### G. Volume Indicators (4 features)
- `obv`: On-Balance Volume — cumulative volume where up-days add and down-days subtract
- `volume_sma_20`: 20-day average volume
- `volume_ratio`: today's volume / 20-day average (>1 = above-average volume)
- `volume_trend`: volume change over 5 days

#### H. Momentum (3 features)
- `roc`: Rate of Change = $(Close_t - Close_{t-10}) / Close_{t-10} \times 100$
- `price_52w_position`: where current price sits between 52-week low and high (0 to 1)
- `price_52w_high`, `price_52w_low`: rolling 252-day high/low

#### I. Rolling Statistics (7 features)
- `returns`: daily percentage return
- `volatility_20d`: annualized 20-day volatility = $\sigma_{20} \times \sqrt{252}$
- `volatility_60d`: annualized 60-day volatility
- `skewness_60d`: 60-day return skewness (measures asymmetry)
- `cum_return_30d`, `cum_return_60d`, `cum_return_90d`: cumulative returns over 30/60/90 days

#### J. Derived Features (15+ features)
Built on top of the base indicators:
- `close_vs_sma_20/50/100/200`: price distance from each MA as percentage
- `rsi_change`: daily RSI change
- `rsi_momentum`: 5-day RSI change
- `macd_hist_change`, `macd_hist_momentum`: MACD histogram dynamics
- `volatility_ratio`: 20-day vol / 60-day vol (volatility regime)
- `trend_strength`: $(SMA_{20} - SMA_{50}) / SMA_{50}$
- `momentum_5d`, `momentum_10d`, `momentum_20d`: multi-timeframe returns
- `body_size`, `upper_shadow`, `lower_shadow`: candlestick pattern features
- `is_bullish_candle`: 1 if close > open
- `gap`, `gap_up`, `gap_down`: overnight gap features

### NaN Handling
Indicators with long lookback periods (e.g., SMA_200 requires 200 days) produce NaN values at the start of the dataset. The system **drops all rows with any NaN** before training, typically losing ~200 rows from the beginning — this is why 5 years of data is fetched.

---

## 5. Step 3: Trend Labeling

**Module:** `src/feature_engineering/labeler.py` → `TrendLabeler`

### What It Does
Creates the **target variable** (what the model learns to predict) by looking at **future** price changes and assigning a label.

### How Labels Are Assigned

For each trading day $t$, calculate the return over the next $H$ trading days (the *prediction horizon*):

$$FutureReturn_t = \frac{Close_{t+H} - Close_t}{Close_t}$$

Then assign a label:

| Future Return | Label | Numeric Code |
|---|---|---|
| $> +threshold$ (e.g., >+10%) | **Bullish** | 2 |
| $< -threshold$ (e.g., <−10%) | **Bearish** | 0 |
| Between $-threshold$ and $+threshold$ | **Sideways** | 1 |

### Default Parameters
- **Prediction horizon**: 60 trading days (~3 months)
- **Bullish threshold**: +10%
- **Bearish threshold**: −10%

### Example
If `prediction_horizon=60` and `bullish_threshold=0.10`:
- Day $t$: AAPL closes at $150
- Day $t+60$: AAPL closes at $170
- Future return: $(170 - 150) / 150 = +13.3\%$
- Since $+13.3\% > +10\%$ → Label = **Bullish (2)**

### Important Note
The **last H rows** of the dataset cannot be labeled because there's no future data. These rows are excluded from training/evaluation but can still be used for prediction using the most recent valid data point.

---

## 6. Step 4: Parameter Optimization

**Module:** `src/ml_models/optimizer.py` → `ParameterOptimizer`

### What It Does
Finds the **optimal combination of technical indicator parameters** for each specific stock. This is critical because different stocks respond to different indicator settings — what works for AAPL may not work for TSLA.

### Search Strategy: Random Search (100 iterations)

The optimizer **randomly samples 100 parameter combinations** from the search space and evaluates each one by:
1. Building features with those parameters
2. Generating labels with those parameters
3. Training a model on 80% of data
4. Evaluating accuracy on the remaining 20%
5. Keeping track of the best-performing combination

### Parameter Search Space

| Parameter | Search Values | What It Controls |
|---|---|---|
| `prediction_horizon` | [40, 60, 80, 100, 120] days | How far ahead to predict |
| `bullish_threshold` | [5%, 8%, 10%, 12%, 15%] | Minimum gain for "bullish" |
| `bearish_threshold` | [−5%, −8%, −10%, −12%, −15%] | Maximum loss for "bearish" |
| `ma_periods` | [[10,20,50], [20,50,100], [20,50,100,200], [10,20,50,100,200]] | Which moving averages to compute |
| `rsi_period` | [7, 14, 21, 28] | RSI lookback window |
| `macd_fast` | [8, 10, 12, 14, 16, 19] | MACD fast EMA period |
| `macd_slow` | [25, 50, 80, 90] | MACD slow EMA period |
| `macd_signal` | [3, 5, 7, 9, 13] | MACD signal smoothing period |
| `bb_period` | [15, 20, 25, 30] | Bollinger Bands lookback |
| `bb_std` | [1.5, 2.0, 2.5, 3.0] | Bollinger Bands width (std devs) |
| `atr_period` | [7, 14, 21, 28] | ATR lookback window |
| `roc_period` | [5, 10, 15, 20] | Rate of Change lookback |

### Constraint
MACD fast period must be **less than** slow period (e.g., fast=12, slow=25 is valid; fast=19, slow=25 is valid; fast=50, slow=25 is **invalid** and skipped).

### Total Possible Combinations
$5 \times 5 \times 5 \times 4 \times 4 \times 6 \times 4 \times 5 \times 4 \times 4 \times 4 \times 4 = 30{,}720{,}000$

minus invalid MACD combos. The random search samples only 100, making it ~2–5 minutes per stock versus days for full grid search.

### Output
The optimizer returns the best-performing parameter set along with its accuracy, which is then used to train the final model.

---

## 7. Step 5: Model Training

**Module:** `src/ml_models/trainer.py` → `ModelTrainer`

### Model Choice
1. **XGBoost** (`XGBClassifier`) — preferred, gradient-boosted decision trees
2. **GradientBoostingClassifier** (scikit-learn) — automatic fallback if XGBoost's `libomp` dependency is unavailable

Both are **ensemble methods** that build many decision trees sequentially, where each tree corrects the errors of the previous ones.

### Training Process

1. **Feature-label alignment**: merge the feature matrix (X) and labels (y) on their date indices, drop any NaN rows
2. **Time-series split**: chronological 80/20 split
   - **Train set**: first 80% of data (older dates)
   - **Test set**: last 20% of data (newer dates)
   - This prevents **future data leakage** — the model never sees future data during training
3. **Model fitting**: train the classifier on `X_train`, `y_train`
   - If XGBoost: uses `eval_set=[(X_val, y_val)]` for monitoring
   - If sklearn: standard `.fit(X_train, y_train)`
4. **Feature importance**: extract feature importance scores from the trained model

### Default Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| `n_estimators` | 100 | Number of boosting rounds (trees) |
| `max_depth` | 6 | Maximum depth of each tree |
| `learning_rate` | 0.1 | Step size shrinkage (XGBoost only) |
| `subsample` | 0.8 | Fraction of samples per tree (XGBoost) |
| `colsample_bytree` | 0.8 | Fraction of features per tree (XGBoost) |
| `objective` | multi:softprob | Multi-class probability output |
| `num_class` | 3 | Number of classes (Bearish/Sideways/Bullish) |

### How Gradient Boosting Works (Simplified)

1. Start with a simple prediction (e.g., most common class)
2. Calculate errors (residuals)
3. Build a small decision tree to predict these errors
4. Add the tree's predictions (scaled by learning rate) to reduce errors
5. Repeat 100 times
6. Final prediction = sum of all trees' predictions → convert to class probabilities via softmax

---

## 8. Step 6: Model Evaluation

**Module:** `src/ml_models/evaluator.py` → `ModelEvaluator`

### What It Does
Measures how well the trained model performs on the **held-out test set** (the 20% of data the model has never seen).

### Metrics Calculated

#### Accuracy
$$Accuracy = \frac{\text{Correct Predictions}}{\text{Total Predictions}}$$

For a 3-class problem, random chance would be ~33%. An accuracy above 60% means the model is learning meaningful patterns.

#### Per-Class Precision
$$Precision_{class} = \frac{TP_{class}}{TP_{class} + FP_{class}}$$

"Of all predictions labeled as Bullish, what fraction were actually Bullish?"

#### Per-Class Recall
$$Recall_{class} = \frac{TP_{class}}{TP_{class} + FN_{class}}$$

"Of all actual Bullish periods, what fraction did the model correctly identify?"

#### F1 Score
$$F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}$$

Harmonic mean of precision and recall. Macro-averaged across all 3 classes.

#### Confusion Matrix
A 3×3 matrix showing how predictions map to actual labels:

```
                  Predicted
                Bear  Side  Bull
Actual Bear  [  45    12     3  ]
       Side  [   8    67    15  ]
       Bull  [   2    18    52  ]
```

---

## 9. Step 7: Trend Prediction

**Module:** `src/ml_models/predictor.py` → `TrendPredictor`

### What It Does
Uses the trained model to predict the **current trend** — i.e., where the stock is likely heading over the next 2–6 months from today.

### Process

1. **Build features** from the latest data using the optimized parameters
2. **Select the last valid row** (most recent trading day with all features computed)
3. **Run model prediction**:
   - `model.predict(X)` → predicted class (0, 1, or 2)
   - `model.predict_proba(X)` → probability for each class
4. **Extract results**:
   - **Predicted label**: Bearish (0), Sideways (1), or Bullish (2)
   - **Confidence**: probability of the predicted class (highest probability)
   - **Probabilities**: full probability distribution across all 3 classes

### Example Output
```
Ticker: NVDA
Predicted Trend: Bullish
Confidence: 72.3%
Probabilities:
  - Bearish:  8.4%
  - Sideways: 19.3%
  - Bullish:  72.3%  ← highest → this is the prediction
```

### Feature Alignment
The predictor ensures the input features match exactly what the model was trained on (same columns, same order). Missing features are filled with 0 and extra features are dropped.

---

## 10. Step 8: Predictability Ranking

### What It Does
After all stocks are processed, the system **ranks them by how predictable they are**, measured by the model's test-set accuracy.

### Predictability Tiers

| Tier | Accuracy | Meaning |
|---|---|---|
| **High** | ≥ 75% | Stock shows strong, learnable patterns. Model predictions are reliable. |
| **Moderate** | 60% – 74% | Stock has some predictable patterns. Predictions are somewhat useful. |
| **Low** | < 60% | Stock is difficult to predict. Behavior is close to random or too volatile. |

### Why Some Stocks Are More Predictable

- **Highly predictable stocks** tend to have strong trend-following behavior, clear technical patterns, and consistent volume profiles (e.g., large-cap index ETFs like SPY)
- **Low predictability stocks** tend to be highly volatile, news-driven, or exhibit regime-switching behavior that confuses pattern-based models (e.g., meme stocks, small-caps)

### Sorting
Results are sorted by accuracy **descending**, so the most predictable stocks appear at the top. Failed stocks (API errors, insufficient data) appear at the bottom.

---

## 11. Model Persistence

**Module:** `src/ml_models/model_store.py` → `ModelStore`

### What Gets Saved Per Stock

For each successfully processed stock, two files are saved:

1. **Model file** (`model_{version}.joblib`): the serialized trained ML model
2. **Metadata file** (`metadata_{version}.json`): 
   - Feature column names (what the model expects as input)
   - Optimized parameters used
   - Evaluation metrics (accuracy, F1)
   - Timestamp

### Storage Location
```
src/data/models/
├── AAPL/
│   ├── model_20260302_234500.joblib
│   ├── metadata_20260302_234500.json
│   └── latest.json  → points to current version
├── MSFT/
│   ├── model_20260302_234800.joblib
│   ├── metadata_20260302_234800.json
│   └── latest.json
└── ...
```

### Optimized Parameters Cache
Separately, the best parameters are also cached:
```
src/data/cache/
├── AAPL_optimized_params.json
├── MSFT_optimized_params.json
└── ...
```

---

## 12. Configuration & Parameter Search Space

**File:** `src/config.json`

### Default Parameters (used before optimization)
```json
{
    "prediction_horizon": 60,     // ~3 months
    "bullish_threshold": 0.10,    // +10%
    "bearish_threshold": -0.10,   // -10%
    "training_years": 5,
    "test_split": 0.2,            // 80/20 train/test
    "ma_periods": [20, 50, 100, 200],
    "rsi_period": 14,
    "macd_fast": 12,
    "macd_slow": 25,
    "macd_signal": 9,
    "bb_period": 20,
    "bb_std": 2.0,
    "atr_period": 14,
    "roc_period": 10
}
```

### Optimization Settings
- **Strategy**: Random search
- **Iterations**: 100 per stock
- **Execution**: Sequential (for progress tracking)
- **Objective**: Maximize test-set accuracy

---

## 13. Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                           │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  Ticker Input: AAPL, MSFT, TSLA, NVDA, QQQ             │    │
│  │  [Analyze All]  [Cancel]                                 │    │
│  │  Progress: ████████░░░░ (3/5) [NVDA] Optimizing 42/100 │    │
│  └─────────────────────────────────────────────────────────┘    │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  Results Table (sorted by accuracy)                      │    │
│  │  NVDA  78.2%  High      Bullish   72.3%  ✓ Completed   │    │
│  │  AAPL  66.5%  Moderate  Sideways  58.1%  ✓ Completed   │    │
│  │  ...                                                     │    │
│  └─────────────────────────────────────────────────────────┘    │
└────────────────────────────┬────────────────────────────────────┘
                             │  QThread (background)
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                     BATCH PIPELINE                              │
│         (BatchPipeline.run → per-stock sequential)              │
│                                                                 │
│  For each ticker:                                               │
│  ┌──────────────┐                                               │
│  │ 1. FETCH     │ DataFetcher.fetch(ticker, years=5)            │
│  │              │ → Yahoo Finance API (yfinance)                │
│  │              │ → pd.DataFrame [OHLCV, ~1260 rows]           │
│  └──────┬───────┘                                               │
│         ▼                                                       │
│  ┌──────────────┐                                               │
│  │ 2. OPTIMIZE  │ ParameterOptimizer.optimize(df)               │
│  │              │ → Random search: 100 iterations               │
│  │              │ → Each iteration:                              │
│  │              │     Sample random params from search space     │
│  │              │     Build features → Label → Train → Evaluate │
│  │              │     Track best accuracy                        │
│  │              │ → Output: best_params, best_accuracy           │
│  └──────┬───────┘                                               │
│         ▼                                                       │
│  ┌──────────────┐                                               │
│  │ 3. TRAIN     │ Using best_params from optimization:          │
│  │              │ FeatureBuilder.build_features(df)              │
│  │              │ TrendLabeler.generate_labels(df)               │
│  │              │ Time-series split: 80% train / 20% test       │
│  │              │ ModelTrainer.train(X_train, y_train)           │
│  │              │ → GradientBoosting / XGBoost classifier       │
│  └──────┬───────┘                                               │
│         ▼                                                       │
│  ┌──────────────┐                                               │
│  │ 4. EVALUATE  │ model.predict(X_test)                         │
│  │              │ ModelEvaluator.evaluate(y_true, y_pred)        │
│  │              │ → accuracy, precision, recall, F1, conf matrix │
│  │              │ → predictability: High/Moderate/Low            │
│  └──────┬───────┘                                               │
│         ▼                                                       │
│  ┌──────────────┐                                               │
│  │ 5. PREDICT   │ Build features for latest data                │
│  │              │ TrendPredictor.predict_single(X_latest)        │
│  │              │ → label: Bullish/Bearish/Sideways              │
│  │              │ → confidence: probability of predicted class   │
│  │              │ → probabilities: {bearish, sideways, bullish}  │
│  └──────┬───────┘                                               │
│         ▼                                                       │
│  ┌──────────────┐                                               │
│  │ 6. SAVE      │ ModelStore.save_model(ticker, model, ...)     │
│  │              │ CacheManager.save_parameters(ticker, params)  │
│  └──────────────┘                                               │
│                                                                 │
│  Repeat for next ticker...                                      │
│  Sort all results by accuracy descending                        │
└─────────────────────────────────────────────────────────────────┘
```

### Module Dependency Map
```
main.py
  └── ui_layer/main_window.py (MainWindow + BatchWorkerThread)
        └── ml_models/batch_pipeline.py (BatchPipeline)
              ├── data_layer/data_fetcher.py     (DataFetcher)
              ├── data_layer/cache_manager.py     (CacheManager)
              ├── feature_engineering/
              │     ├── technical_indicators.py   (TechnicalIndicators)
              │     ├── feature_builder.py        (FeatureBuilder)
              │     └── labeler.py                (TrendLabeler)
              └── ml_models/
                    ├── optimizer.py              (ParameterOptimizer)
                    ├── trainer.py                (ModelTrainer)
                    ├── evaluator.py              (ModelEvaluator)
                    ├── predictor.py              (TrendPredictor)
                    └── model_store.py            (ModelStore)
```

---

## Risk Disclaimer

**This application is for educational and research purposes only.** Stock market predictions are inherently uncertain. Past accuracy on historical data does not guarantee future results. Do not make investment decisions based solely on this application's predictions. Always consult a qualified financial advisor.

---

*Document Version: 2.0 — March 2, 2026*
