import pandas as pd


def given(actions: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """New shares and dollars for each old share, by day. A day without a price passes them on to the next one."""
    table = pd.DataFrame({"split": 1.0, "cash": 0.0}, days)
    for day, kind, value in actions[actions["kind"] != "final"][["kind", "value"]].itertuples():
        if (place := days.searchsorted(day)) == len(days):
            continue
        if kind == "split":
            table.iloc[place, 0] *= value
        else:
            table.iloc[place, 1] += value
    return table


def moves(prices: pd.Series, got: pd.DataFrame) -> pd.Series:
    return (prices * got["split"] + got["cash"]) / prices.shift() - 1


def total_returns(prices: pd.Series, actions: pd.DataFrame) -> pd.Series:
    """One company's returns from each price to the next, and at the end to what its shares brought when it left."""
    prices, final = prices.dropna(), actions[actions["kind"] == "final"]["value"]
    return pd.concat([moves(prices, given(actions, prices.index)), final / prices.iloc[-1] - 1])
