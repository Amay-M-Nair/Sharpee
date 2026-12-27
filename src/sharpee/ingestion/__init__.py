"""Download raw prices and corporate actions from each provider into snapshots that never change (Phases 1 and 2)."""

from .provider import Download, MissingKey, NoData, Provider, ProviderError

__all__ = ["SOURCES", "Download", "MissingKey", "NoData", "Provider", "ProviderError", "open_provider"]

SOURCES = ("yfinance", "alpaca")


def open_provider(name: str) -> Provider:
    """The source with this name. Its module is loaded only now, because yfinance takes a moment to load."""
    if name == "yfinance":
        from .yahoo import Yahoo
        return Yahoo()
    if name == "alpaca":
        from .alpaca import Alpaca
        return Alpaca()
    raise ValueError(f"unknown source '{name}', use one of {', '.join(SOURCES)}")
