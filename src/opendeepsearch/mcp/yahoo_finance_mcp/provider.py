import yfinance as yf
from typing import Dict, Any

class YahooFinanceMCP:
    def __init__(self):
        pass

    def get_stock_info(self, ticker: str) -> Dict[str, Any]:
        stock = yf.Ticker(ticker)
        info = stock.info

        return {
            "symbol": ticker,
            "longName": info.get("longName"),
            "currentPrice": info.get("currentPrice"),
            "marketCap": info.get("marketCap"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
        }

    def get_historical_data(self, ticker: str, period: str = "1mo", interval: str = "1d"):
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period, interval=interval)
        return hist.reset_index().to_dict(orient="records")
