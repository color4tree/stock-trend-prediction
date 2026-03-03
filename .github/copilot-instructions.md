# Stock Trend Prediction - Copilot Instructions

## Project Overview
Stock Trend Prediction is a Python application using XGBoost machine learning to predict long-term stock price trends (2-6 months) based on technical indicators and daily historical data.

## Development Guidelines
- Use Python 3.8+ for development
- Follow PEP 8 style guidelines
- Include unit tests for all modules
- Document all public APIs
- Use type hints throughout the codebase

## Key Decisions
- ML Model: XGBoost classifier for trend prediction
- Prediction: 3-class classification (bullish/bearish/sideways)
- Time Horizon: 40-120 trading days (2-6 months)
- Features: Technical indicators (MA, RSI, MACD, Bollinger Bands, ATR, volume)
- UI Framework: PyQt5 for desktop application
- Data Source: Yahoo Finance via yfinance

## Architecture
- Modular design with clear separation: data_layer, feature_engineering, ml_models, ui_layer
- Time-series aware train/test split (no future data leakage)
- Model persistence for reuse without retraining
