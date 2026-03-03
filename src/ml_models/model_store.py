"""Model store for saving and loading trained models."""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
import joblib

from ..utils.logger import get_logger


logger = get_logger(__name__)


class ModelStore:
    """Manage persistence of trained models and metadata."""
    
    def __init__(self, models_dir: Optional[Path] = None):
        """
        Initialize model store.
        
        Args:
            models_dir: Directory for model storage
        """
        if models_dir is None:
            models_dir = Path(__file__).parent.parent / "data" / "models"
        
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Model store initialized at: {self.models_dir}")
    
    def save_model(
        self,
        ticker: str,
        model,
        feature_columns: List[str],
        params: Dict[str, Any],
        metrics: Dict[str, Any],
        version: Optional[str] = None
    ) -> Path:
        """
        Save a trained model with metadata.
        
        Args:
            ticker: Stock ticker symbol
            model: Trained model object
            feature_columns: List of feature column names
            params: Parameters used for training
            metrics: Evaluation metrics
            version: Optional version string
            
        Returns:
            Path to saved model
        """
        ticker = ticker.strip().upper()
        
        if version is None:
            version = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create ticker directory
        ticker_dir = self.models_dir / ticker
        ticker_dir.mkdir(exist_ok=True)
        
        # Save model
        model_path = ticker_dir / f"model_{version}.joblib"
        joblib.dump(model, model_path)
        
        # Save metadata
        metadata = {
            "ticker": ticker,
            "version": version,
            "created_at": datetime.now().isoformat(),
            "feature_columns": feature_columns,
            "params": params,
            "metrics": metrics,
            "model_file": model_path.name
        }
        
        meta_path = ticker_dir / f"metadata_{version}.json"
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Update latest pointer
        latest_path = ticker_dir / "latest.json"
        with open(latest_path, 'w') as f:
            json.dump({"version": version}, f)
        
        logger.info(f"Saved model for {ticker} version {version}")
        return model_path
    
    def load_model(
        self,
        ticker: str,
        version: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Load a trained model with metadata.
        
        Args:
            ticker: Stock ticker symbol
            version: Specific version to load, or None for latest
            
        Returns:
            Dictionary with model, feature_columns, params, metrics
        """
        ticker = ticker.strip().upper()
        ticker_dir = self.models_dir / ticker
        
        if not ticker_dir.exists():
            logger.warning(f"No models found for {ticker}")
            return None
        
        # Get version
        if version is None:
            latest_path = ticker_dir / "latest.json"
            if not latest_path.exists():
                logger.warning(f"No latest version found for {ticker}")
                return None
            with open(latest_path, 'r') as f:
                version = json.load(f)["version"]
        
        # Load metadata
        meta_path = ticker_dir / f"metadata_{version}.json"
        if not meta_path.exists():
            logger.warning(f"Metadata not found for {ticker} version {version}")
            return None
        
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
        
        # Load model
        model_path = ticker_dir / metadata["model_file"]
        if not model_path.exists():
            logger.warning(f"Model file not found: {model_path}")
            return None
        
        model = joblib.load(model_path)
        
        logger.info(f"Loaded model for {ticker} version {version}")
        
        return {
            "model": model,
            "feature_columns": metadata["feature_columns"],
            "params": metadata["params"],
            "metrics": metadata["metrics"],
            "version": version,
            "created_at": metadata["created_at"]
        }
    
    def list_models(self, ticker: Optional[str] = None) -> Dict[str, List[str]]:
        """
        List available models.
        
        Args:
            ticker: Optional ticker to filter by
            
        Returns:
            Dictionary of ticker -> list of versions
        """
        models = {}
        
        if ticker:
            tickers = [ticker.strip().upper()]
        else:
            tickers = [d.name for d in self.models_dir.iterdir() if d.is_dir()]
        
        for t in tickers:
            ticker_dir = self.models_dir / t
            if ticker_dir.exists():
                versions = []
                for meta_file in ticker_dir.glob("metadata_*.json"):
                    version = meta_file.stem.replace("metadata_", "")
                    versions.append(version)
                if versions:
                    models[t] = sorted(versions, reverse=True)
        
        return models
    
    def delete_model(self, ticker: str, version: str) -> bool:
        """
        Delete a specific model version.
        
        Args:
            ticker: Stock ticker symbol
            version: Version to delete
            
        Returns:
            True if deleted, False otherwise
        """
        ticker = ticker.strip().upper()
        ticker_dir = self.models_dir / ticker
        
        if not ticker_dir.exists():
            return False
        
        deleted = False
        
        # Delete model file
        model_path = ticker_dir / f"model_{version}.joblib"
        if model_path.exists():
            model_path.unlink()
            deleted = True
        
        # Delete metadata
        meta_path = ticker_dir / f"metadata_{version}.json"
        if meta_path.exists():
            meta_path.unlink()
            deleted = True
        
        # Update latest if needed
        latest_path = ticker_dir / "latest.json"
        if latest_path.exists():
            with open(latest_path, 'r') as f:
                if json.load(f).get("version") == version:
                    # Find new latest
                    versions = self.list_models(ticker).get(ticker, [])
                    if versions:
                        with open(latest_path, 'w') as f:
                            json.dump({"version": versions[0]}, f)
                    else:
                        latest_path.unlink()
        
        if deleted:
            logger.info(f"Deleted model for {ticker} version {version}")
        
        return deleted
    
    def get_latest_metrics(self, ticker: str) -> Optional[Dict[str, Any]]:
        """
        Get metrics for the latest model.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Metrics dictionary or None
        """
        result = self.load_model(ticker)
        if result:
            return result.get("metrics")
        return None
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get summary information about stored models.
        
        Returns:
            Dictionary with model storage statistics
        """
        all_models = self.list_models()
        
        total_files = sum(len(v) for v in all_models.values())
        total_size = sum(
            f.stat().st_size
            for f in self.models_dir.rglob("*")
            if f.is_file()
        )
        
        return {
            "models_dir": str(self.models_dir),
            "tickers": list(all_models.keys()),
            "total_tickers": len(all_models),
            "total_versions": total_files,
            "total_size_mb": total_size / (1024 * 1024)
        }
