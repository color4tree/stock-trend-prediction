"""Unit tests for the ML models module."""

import pytest
import pandas as pd
import numpy as np

from src.ml_models.trainer import ModelTrainer
from src.ml_models.predictor import TrendPredictor, PredictionResult
from src.ml_models.evaluator import ModelEvaluator, EvaluationResult


@pytest.fixture
def sample_training_data():
    """Create sample training data as DataFrames."""
    np.random.seed(42)
    n_samples = 500
    n_features = 10
    
    feature_names = [f'feature_{i}' for i in range(n_features)]
    
    # Generate features as DataFrame
    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=feature_names
    )
    
    # Generate labels (3 classes: 0, 1, 2)
    score = X['feature_0'] + X['feature_1'] * 0.5
    y = pd.Series(np.where(score > 0.5, 2, np.where(score < -0.5, 0, 1)))
    
    return X, y, feature_names


@pytest.fixture
def trained_model(sample_training_data):
    """Create a trained model for testing."""
    X, y, feature_names = sample_training_data
    trainer = ModelTrainer()
    model = trainer.train(X, y)
    return model, trainer


class TestModelTrainer:
    """Tests for ModelTrainer class."""
    
    def test_train_returns_model(self, sample_training_data):
        X, y, feature_names = sample_training_data
        trainer = ModelTrainer()
        model = trainer.train(X, y)
        
        assert model is not None
    
    def test_train_model_predicts(self, sample_training_data):
        X, y, feature_names = sample_training_data
        trainer = ModelTrainer()
        model = trainer.train(X, y)
        
        predictions = model.predict(X.iloc[:5])
        assert len(predictions) == 5
    
    def test_cross_validate_returns_dict(self, sample_training_data):
        X, y, feature_names = sample_training_data
        trainer = ModelTrainer()
        
        results = trainer.cross_validate(X, y, n_splits=3)
        
        assert isinstance(results, dict)
        assert 'mean_accuracy' in results
        assert 'scores' in results
    
    def test_cross_validate_reasonable_scores(self, sample_training_data):
        X, y, feature_names = sample_training_data
        trainer = ModelTrainer()
        
        results = trainer.cross_validate(X, y, n_splits=3)
        
        assert 0 <= results['mean_accuracy'] <= 1
        assert all(0 <= s <= 1 for s in results['scores'])
    
    def test_feature_importances_after_training(self, trained_model, sample_training_data):
        _, trainer = trained_model
        _, _, feature_names = sample_training_data
        
        importances = trainer.get_feature_importances()
        
        assert isinstance(importances, dict)
        assert len(importances) > 0


class TestTrendPredictor:
    """Tests for TrendPredictor class."""
    
    def test_predict_single_returns_result(self, trained_model, sample_training_data):
        model, trainer = trained_model
        X, _, feature_names = sample_training_data
        
        predictor = TrendPredictor(model, feature_names)
        result = predictor.predict_single(X.iloc[:1])
        
        assert isinstance(result, PredictionResult)
    
    def test_prediction_result_has_label(self, trained_model, sample_training_data):
        model, trainer = trained_model
        X, _, feature_names = sample_training_data
        
        predictor = TrendPredictor(model, feature_names)
        result = predictor.predict_single(X.iloc[:1])
        
        assert hasattr(result, 'label')
        assert result.label in [0, 1, 2]
    
    def test_prediction_result_has_confidence(self, trained_model, sample_training_data):
        model, trainer = trained_model
        X, _, feature_names = sample_training_data
        
        predictor = TrendPredictor(model, feature_names)
        result = predictor.predict_single(X.iloc[:1])
        
        assert hasattr(result, 'confidence')
        assert 0 <= result.confidence <= 1
    
    def test_prediction_result_has_probabilities(self, trained_model, sample_training_data):
        model, trainer = trained_model
        X, _, feature_names = sample_training_data
        
        predictor = TrendPredictor(model, feature_names)
        result = predictor.predict_single(X.iloc[:1])
        
        assert hasattr(result, 'probabilities')
        assert 'bullish' in result.probabilities
        assert 'sideways' in result.probabilities
        assert 'bearish' in result.probabilities
    
    def test_predict_batch_returns_dataframe(self, trained_model, sample_training_data):
        model, trainer = trained_model
        X, _, feature_names = sample_training_data
        
        predictor = TrendPredictor(model, feature_names)
        result_df = predictor.predict_batch(X.iloc[:10])
        
        assert isinstance(result_df, pd.DataFrame)
        assert len(result_df) == 10
        assert 'predicted_label' in result_df.columns


class TestModelEvaluator:
    """Tests for ModelEvaluator class."""
    
    def test_evaluate_returns_result(self, trained_model, sample_training_data):
        model, _ = trained_model
        X, y, _ = sample_training_data
        
        y_pred = model.predict(X)
        
        evaluator = ModelEvaluator()
        result = evaluator.evaluate(y.values, y_pred)
        
        assert isinstance(result, EvaluationResult)
    
    def test_evaluation_result_has_accuracy(self, trained_model, sample_training_data):
        model, _ = trained_model
        X, y, _ = sample_training_data
        
        y_pred = model.predict(X)
        
        evaluator = ModelEvaluator()
        result = evaluator.evaluate(y.values, y_pred)
        
        assert hasattr(result, 'accuracy')
        assert 0 <= result.accuracy <= 1
    
    def test_evaluation_result_has_confusion_matrix(self, trained_model, sample_training_data):
        model, _ = trained_model
        X, y, _ = sample_training_data
        
        y_pred = model.predict(X)
        
        evaluator = ModelEvaluator()
        result = evaluator.evaluate(y.values, y_pred)
        
        assert hasattr(result, 'confusion_matrix')
        assert result.confusion_matrix.shape == (3, 3)
    
    def test_classify_predictability_high(self):
        """Test that 75%+ accuracy is classified as High predictability."""
        evaluator = ModelEvaluator()
        result = evaluator._classify_predictability(0.80)
        assert result['classification'] == 'High'
    
    def test_classify_predictability_moderate(self):
        """Test that 60-74% accuracy is classified as Moderate."""
        evaluator = ModelEvaluator()
        result = evaluator._classify_predictability(0.65)
        assert result['classification'] == 'Moderate'
    
    def test_classify_predictability_low(self):
        """Test that <60% accuracy is classified as Low."""
        evaluator = ModelEvaluator()
        result = evaluator._classify_predictability(0.40)
        assert result['classification'] == 'Low'
