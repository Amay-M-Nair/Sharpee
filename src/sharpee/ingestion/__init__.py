"""Prices and corporate actions from each source."""

from .provider import Download, MissingKey, NoData, Provider, ProviderError

__all__ = ["SOURCES", "Download", "MissingKey", "NoData", "Provider", "ProviderError", "open_provider"]

SOURCES = ("yfinance", "alpaca")


def open_provider(name: str) -> Provider:
    """Imports only what is needed, because yfinance is slow to load."""
    if name == "yfinance":
        from .yahoo import Yahoo
        return Yahoo()
    if name == "alpaca":
        from .alpaca import Alpaca
        return Alpaca()
    raise ValueError(f"unknown source '{name}', use one of {', '.join(SOURCES)}")
