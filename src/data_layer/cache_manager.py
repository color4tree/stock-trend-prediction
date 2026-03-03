"""Cache manager for storing and retrieving stock data locally."""

import json
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any
import pandas as pd

from ..utils.logger import get_logger


logger = get_logger(__name__)


class CacheManager:
    """Manages local caching of stock data and model parameters."""
    
    def __init__(self, cache_dir: Optional[Path] = None, expiration_days: int = 1):
        """
        Initialize the cache manager.
        
        Args:
            cache_dir: Directory for cache files (default: src/data/cache)
            expiration_days: Number of days before cache expires
        """
        if cache_dir is None:
            cache_dir = Path(__file__).parent.parent / "data" / "cache"
        
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.expiration_days = expiration_days
        
        logger.info(f"Cache initialized at: {self.cache_dir}")
    
    def _get_cache_path(self, ticker: str, data_type: str = "ohlcv") -> Path:
        """Get the cache file path for a ticker."""
        ticker = ticker.strip().upper()
        return self.cache_dir / f"{ticker}_{data_type}.parquet"
    
    def _get_metadata_path(self, ticker: str, data_type: str = "ohlcv") -> Path:
        """Get the metadata file path for a ticker."""
        ticker = ticker.strip().upper()
        return self.cache_dir / f"{ticker}_{data_type}_meta.json"
    
    def is_cached(self, ticker: str, data_type: str = "ohlcv") -> bool:
        """
        Check if data for a ticker is cached and not expired.
        
        Args:
            ticker: Stock ticker symbol
            data_type: Type of data (e.g., 'ohlcv', 'params')
            
        Returns:
            True if valid cache exists, False otherwise
        """
        cache_path = self._get_cache_path(ticker, data_type)
        meta_path = self._get_metadata_path(ticker, data_type)
        
        if not cache_path.exists() or not meta_path.exists():
            return False
        
        try:
            with open(meta_path, 'r') as f:
                metadata = json.load(f)
            
            cached_time = datetime.fromisoformat(metadata['cached_at'])
            expiration = cached_time + timedelta(days=self.expiration_days)
            
            if datetime.now() > expiration:
                logger.info(f"Cache expired for {ticker}")
                return False
            
            return True
            
        except Exception as e:
            logger.warning(f"Error checking cache for {ticker}: {str(e)}")
            return False
    
    def save_data(
        self,
        ticker: str,
        data: pd.DataFrame,
        data_type: str = "ohlcv",
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Save data to cache.
        
        Args:
            ticker: Stock ticker symbol
            data: DataFrame to cache
            data_type: Type of data
            metadata: Additional metadata to store
            
        Returns:
            True if save successful, False otherwise
        """
        ticker = ticker.strip().upper()
        cache_path = self._get_cache_path(ticker, data_type)
        meta_path = self._get_metadata_path(ticker, data_type)
        
        try:
            # Save data as parquet (efficient and preserves types)
            data.to_parquet(cache_path)
            
            # Save metadata
            meta = {
                "ticker": ticker,
                "data_type": data_type,
                "cached_at": datetime.now().isoformat(),
                "rows": len(data),
                "columns": list(data.columns),
                "start_date": str(data.index.min()),
                "end_date": str(data.index.max())
            }
            if metadata:
                meta.update(metadata)
            
            with open(meta_path, 'w') as f:
                json.dump(meta, f, indent=2)
            
            logger.info(f"Cached {len(data)} rows for {ticker} ({data_type})")
            return True
            
        except Exception as e:
            logger.error(f"Error caching data for {ticker}: {str(e)}")
            return False
    
    def load_data(self, ticker: str, data_type: str = "ohlcv") -> Optional[pd.DataFrame]:
        """
        Load data from cache.
        
        Args:
            ticker: Stock ticker symbol
            data_type: Type of data
            
        Returns:
            DataFrame if cache exists, None otherwise
        """
        ticker = ticker.strip().upper()
        cache_path = self._get_cache_path(ticker, data_type)
        
        if not self.is_cached(ticker, data_type):
            logger.info(f"No valid cache for {ticker} ({data_type})")
            return None
        
        try:
            df = pd.read_parquet(cache_path)
            logger.info(f"Loaded {len(df)} rows from cache for {ticker}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading cache for {ticker}: {str(e)}")
            return None
    
    def save_parameters(
        self,
        ticker: str,
        parameters: Dict[str, Any],
        accuracy: float,
        optimization_date: Optional[datetime] = None
    ) -> bool:
        """
        Save optimized parameters for a stock.
        
        Args:
            ticker: Stock ticker symbol
            parameters: Optimized parameter dictionary
            accuracy: Achieved accuracy
            optimization_date: Date of optimization (default: now)
            
        Returns:
            True if save successful, False otherwise
        """
        ticker = ticker.strip().upper()
        params_path = self.cache_dir / f"{ticker}_optimized_params.json"
        
        if optimization_date is None:
            optimization_date = datetime.now()
        
        try:
            data = {
                "ticker": ticker,
                "parameters": parameters,
                "accuracy": accuracy,
                "optimized_at": optimization_date.isoformat(),
                "version": "1.0"
            }
            
            with open(params_path, 'w') as f:
                json.dump(data, f, indent=2)
            
            logger.info(f"Saved optimized parameters for {ticker} (accuracy: {accuracy:.2%})")
            return True
            
        except Exception as e:
            logger.error(f"Error saving parameters for {ticker}: {str(e)}")
            return False
    
    def load_parameters(self, ticker: str) -> Optional[Dict[str, Any]]:
        """
        Load optimized parameters for a stock.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dictionary with parameters and metadata, or None
        """
        ticker = ticker.strip().upper()
        params_path = self.cache_dir / f"{ticker}_optimized_params.json"
        
        if not params_path.exists():
            logger.info(f"No saved parameters for {ticker}")
            return None
        
        try:
            with open(params_path, 'r') as f:
                data = json.load(f)
            
            logger.info(f"Loaded parameters for {ticker} (accuracy: {data['accuracy']:.2%})")
            return data
            
        except Exception as e:
            logger.error(f"Error loading parameters for {ticker}: {str(e)}")
            return None
    
    def clear_cache(self, ticker: Optional[str] = None) -> int:
        """
        Clear cached data.
        
        Args:
            ticker: Specific ticker to clear, or None to clear all
            
        Returns:
            Number of files deleted
        """
        deleted = 0
        
        if ticker:
            ticker = ticker.strip().upper()
            patterns = [f"{ticker}_*"]
        else:
            patterns = ["*"]
        
        for pattern in patterns:
            for file_path in self.cache_dir.glob(pattern):
                try:
                    file_path.unlink()
                    deleted += 1
                except Exception as e:
                    logger.warning(f"Error deleting {file_path}: {str(e)}")
        
        logger.info(f"Cleared {deleted} cache files")
        return deleted
    
    def get_cache_info(self) -> Dict[str, Any]:
        """
        Get information about cached data.
        
        Returns:
            Dictionary with cache statistics
        """
        files = list(self.cache_dir.glob("*.parquet"))
        meta_files = list(self.cache_dir.glob("*_meta.json"))
        param_files = list(self.cache_dir.glob("*_optimized_params.json"))
        
        tickers = set()
        for f in files:
            parts = f.stem.split('_')
            if parts:
                tickers.add(parts[0])
        
        total_size = sum(f.stat().st_size for f in self.cache_dir.glob("*"))
        
        return {
            "cache_dir": str(self.cache_dir),
            "data_files": len(files),
            "param_files": len(param_files),
            "tickers": sorted(list(tickers)),
            "total_size_mb": total_size / (1024 * 1024)
        }
