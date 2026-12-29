"""The data that every later step uses. The same downloads always give the same files.

    data/processed/<ID>/         prices, corporate actions, and what the checks still doubt
    data/manifests/<ID>.json     what it was built from, and a checksum per file

The ID comes from the checksums. So equal data has an equal name, and a rebuild proves itself.
"""

import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA, load_settings
from ..ingestion.alpaca import Alpaca
from ..ingestion.provider import DAY
from ..ingestion.snapshots import SnapshotError, open_snapshot, read, read_manifest, write, write_manifest
from ..ingestion.tables import ACTIONS, stored
from ..registry import checksum, commit, uncommitted
from ..validation.validate import validate

PRICES = {"security": "str", "date": DAY, **dict.fromkeys(["open", "high", "low", "close", "volume"], "float64"),
          "source": "str"}


@dataclass(frozen=True)
class Dataset:
    manifest: dict
    prices: pd.DataFrame
    actions: pd.DataFrame
    doubts: pd.DataFrame


def build(alpaca: str, yfinance: str, folder: Path = DATA) -> tuple[Dataset, bool]:
    """Apply the rules to two downloads and save the result. Says also whether it had been built before."""
    if changes := uncommitted():
        raise SnapshotError(f"commit the code first, or this data could never be built again:\n{changes}")
    one, other = open_snapshot(alpaca, folder), open_snapshot(yfinance, folder)
    companies, doubts = validate(one, other, load_settings().validation)
    parts = [stored(security, "", data) for security, data in companies.items()]
    prices, actions = (pd.concat(tables, ignore_index=True) for tables in zip(*parts, strict=True))
    for table in (prices, actions):                     # Yahoo's years come first
        table["source"] = np.where(table["date"] < pd.Timestamp(Alpaca.first_day), "yfinance", "alpaca")
    aside = folder / "processed" / f".new-{uuid.uuid4().hex}"
    aside.mkdir(parents=True)
    files = write({"prices": prices[list(PRICES)].astype(PRICES), "actions": actions.astype(ACTIONS), "doubts": doubts},
                  aside)
    name = f"clean-{checksum(files)[:8]}"
    shutil.rmtree(folder / "processed" / name, ignore_errors=True)            # the same data, or a damaged copy of it
    aside.rename(folder / "processed" / name)
    if not (known := (folder / "manifests" / f"{name}.json").exists()):
        write_manifest(folder, {
            "id": name, "built": datetime.now(UTC).isoformat("T", "seconds"), "code": commit(),
            "from": {snapshot.manifest["id"]: checksum(snapshot.manifest) for snapshot in (one, other)},
            "first": one.manifest["first"], "last": one.manifest["last"], "adjustment": "none, as traded",
            "companies": len(companies), "left_out": one.manifest["quarantined"],
            "doubts_in_index": int(doubts["in_index"].sum()), "files": files})
    return open_dataset(name, folder), known


def open_dataset(name: str, folder: Path = DATA) -> Dataset:
    manifest = read_manifest(name, folder)
    return Dataset(manifest, **read(manifest, folder / "processed" / name))
