"""Downloads on disk. Each one has a folder of its own that is never changed, and is checked whenever it is opened.

    data/raw/<source>/<ID>/      the tables, with the values that the source gave
    data/quarantine/<ID>/        companies whose data breaks the form, with the reasons in report.txt
    data/manifests/<ID>.json     what the download holds, and a checksum per file. Written last
"""

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from ..config import DATA, require_open
from ..registry import checksum, file_checksum, write_once
from .provider import ACTIONS, PRICES, Download


class SnapshotError(RuntimeError):
    """The download was never finished, or it is damaged."""


@dataclass(frozen=True)
class Snapshot:
    """A download as it was saved. tickers: what each company was asked for by, and on which days."""

    manifest: dict
    prices: pd.DataFrame
    actions: pd.DataFrame
    tickers: pd.DataFrame

    def companies(self) -> dict[str, Download]:
        """What the source answered for each company."""
        prices, actions = (dict(list(table.drop(columns="source").set_index("date").groupby("security")))
                           for table in (self.prices, self.actions))
        none = self.actions.iloc[:0].set_index("date")
        return {security: Download(table[PRICES], actions.get(security, none)[ACTIONS])
                for security, table in prices.items()}


def save(source: str, tables: dict[str, pd.DataFrame], broken: dict[str, tuple[Download, list[str]]], about: dict,
         folder: Path = DATA) -> Snapshot:
    now = datetime.now(UTC)
    while True:
        name = f"{source}-{now:%Y%m%d-%H%M%S}"
        raw = folder / "raw" / source / name
        try:
            raw.mkdir(parents=True)
            break
        except FileExistsError:                      # another one was saved in this second
            now += timedelta(seconds=1)
    for title, table in tables.items():
        table.to_parquet(raw / f"{title}.parquet", index=False)
    if broken:
        aside = folder / "quarantine" / name
        aside.mkdir(parents=True)
        for security, (download, _) in broken.items():          # as text, because broken data fits no other form
            download.prices.to_csv(aside / f"{security}-prices.csv")
            download.actions.to_csv(aside / f"{security}-actions.csv")
        report = [f"{security}: {problem}\n" for security, (_, wrong) in broken.items() for problem in wrong]
        (aside / "report.txt").write_text("".join(report), encoding="utf-8")
    manifests = folder / "manifests"
    manifests.mkdir(exist_ok=True)
    write_once(manifests / f"{name}.json", {
        "id": name, "source": source, "saved": now.isoformat("T", "seconds"), **about, "quarantined": sorted(broken),
        "files": {file.name: file_checksum(file) for file in sorted(raw.iterdir())}})
    return open_snapshot(name, folder)


def open_snapshot(name: str, folder: Path = DATA) -> Snapshot:
    path = folder / "manifests" / f"{name}.json"
    if not path.exists():
        raise SnapshotError(f"{name} has no manifest, so it does not exist or was never finished")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        claimed = manifest.pop("checksum")
    except (ValueError, KeyError):
        raise SnapshotError(f"{path.name} cannot be read") from None
    if claimed != checksum(manifest):
        raise SnapshotError(f"{path.name} was edited")
    require_open(date.fromisoformat(manifest["last"]))
    tables = {}
    for file, right in manifest["files"].items():
        path = folder / "raw" / manifest["source"] / name / file
        if not path.exists():
            raise SnapshotError(f"{name}: {file} is not on this computer")
        if file_checksum(path) != right:
            raise SnapshotError(f"{name}: {file} has changed since the download")
        tables[path.stem] = pd.read_parquet(path)
    return Snapshot(manifest, **tables)
