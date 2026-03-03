"""Data fetcher for downloading stock data from Yahoo Finance."""

from datetime import datetime, timedelta
from typing import Optional, Dict, Any
import pandas as pd
import yfinance as yf

from ..utils.logger import get_logger
from ..utils.validators import validate_ticker


logger = get_logger(__name__)


class DataFetcher:
    """Fetches historical stock data from Yahoo Finance."""
    
    def __init__(self):
        """Initialize the data fetcher."""
        self._cache: Dict[str, pd.DataFrame] = {}
    
    def fetch(
        self,
        ticker: str,
        years: int = 5,
        end_date: Optional[datetime] = None
    ) -> Optional[pd.DataFrame]:
        """
        Fetch historical OHLCV data for a stock.
        
        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL', 'MSFT')
            years: Number of years of historical data to fetch
            end_date: End date for data (default: today)
            
        Returns:
            DataFrame with OHLCV data or None if fetch fails
        """
        # Validate ticker
        is_valid, error = validate_ticker(ticker)
        if not is_valid:
            logger.error(f"Invalid ticker: {error}")
            return None
        
        ticker = ticker.strip().upper()
        
        # Calculate date range
        if end_date is None:
            end_date = datetime.now()
        start_date = end_date - timedelta(days=years * 365)
        
        logger.info(f"Fetching data for {ticker} from {start_date.date()} to {end_date.date()}")
        
        try:
            # Download data using yfinance
            stock = yf.Ticker(ticker)
            df = stock.history(
                start=start_date.strftime("%Y-%m-%d"),
                end=end_date.strftime("%Y-%m-%d"),
                auto_adjust=True  # Adjust for splits/dividends
            )
            
            if df.empty:
                logger.warning(f"No data returned for {ticker}")
                return None
            
            # Standardize column names
            df.columns = [col.lower() for col in df.columns]
            
            # Ensure required columns exist
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            missing = [col for col in required_cols if col not in df.columns]
            if missing:
                logger.error(f"Missing required columns: {missing}")
                return None
            
            # Keep only required columns
            df = df[required_cols].copy()
            
            # Remove any rows with NaN values
            original_len = len(df)
            df = df.dropna()
            if len(df) < original_len:
                logger.info(f"Removed {original_len - len(df)} rows with NaN values")
            
            # Ensure index is datetime
            df.index = pd.to_datetime(df.index)
            df.index.name = 'date'
            
            # Sort by date
            df = df.sort_index()
            
            logger.info(f"Successfully fetched {len(df)} rows for {ticker}")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching data for {ticker}: {str(e)}")
            return None
    
    def get_stock_info(self, ticker: str) -> Optional[Dict[str, Any]]:
        """
        Get basic information about a stock.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dictionary with stock info or None if fetch fails
        """
        is_valid, error = validate_ticker(ticker)
        if not is_valid:
            logger.error(f"Invalid ticker: {error}")
            return None
        
        ticker = ticker.strip().upper()
        
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            return {
                "symbol": ticker,
                "name": info.get("longName", info.get("shortName", ticker)),
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "market_cap": info.get("marketCap"),
                "currency": info.get("currency", "USD")
            }
        except Exception as e:
            logger.error(f"Error fetching info for {ticker}: {str(e)}")
            return None
    
    def validate_data(self, df: pd.DataFrame, min_rows: int = 252) -> bool:
        """
        Validate that the fetched data is suitable for training.
        
        Args:
            df: DataFrame to validate
            min_rows: Minimum required rows (default: 1 year of trading days)
            
        Returns:
            True if data is valid, False otherwise
        """
        if df is None or df.empty:
            logger.error("Data is empty or None")
            return False
        
        if len(df) < min_rows:
            logger.error(f"Insufficient data: {len(df)} rows, need at least {min_rows}")
            return False
        
        # Check for required columns
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            logger.error(f"Missing required columns: {missing}")
            return False
        
        # Check for excessive NaN values
        nan_pct = df.isna().sum().sum() / (len(df) * len(df.columns))
        if nan_pct > 0.05:  # More than 5% NaN
            logger.warning(f"High percentage of NaN values: {nan_pct:.2%}")
            return False
        
        # Check for zero or negative prices
        if (df[['open', 'high', 'low', 'close']] <= 0).any().any():
            logger.error("Found zero or negative prices")
            return False
        
        logger.info("Data validation passed")
        return True
