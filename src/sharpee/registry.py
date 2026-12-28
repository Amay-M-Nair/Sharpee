"""The experiment log: every run gets a number and a record that is never changed, including runs that fail.

    with new_run("tuning", model="ou", dataset="...", universe="point_in_time", first=..., last=..., seed=0) as run:
        run.metrics(sharpe=0.41)
        run.save_table("daily", returns)

    open_run(7).metrics

Small records go to reports/runs/<number>/ and are committed, so the log survives this computer. Large tables go to
runs/<number>/, which stays local; the record keeps their checksums.

start.json is written before the work begins, so a run that crashes or is stopped still counts. result.json is written
when it ends. Each start.json also holds the checksum of the one before it. Editing or removing a record therefore
breaks the chain, and `sharpee runs` reports it.
"""

import hashlib
import json
import platform
import shutil
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, Settings, load_settings, require_open

PURPOSES = {
    "check": "tests the code, the data or a method; chooses no setting and supports no performance claim",
    "tuning": "an attempt to choose settings; each one counts for the Deflated Sharpe Ratio",
    "result": "a frozen strategy on the years it is judged on",
}
SIMULATED = "simulated"            # the dataset name for runs that read no market data

# Which stocks a run reads. Fixed here and not in configs/, so no settings file can turn survivors into evidence.
POINT_IN_TIME = "point_in_time"
DEVELOPMENT = "development"
UNIVERSES = {
    POINT_IN_TIME: "the most traded S&P 500 members, chosen again each month from what was known then",
    DEVELOPMENT: "100 companies chosen in 2026, when it was known who had done well; to build and debug only",
    "index_members": "every S&P 500 member of the day that has prices, for Gate 4",
    "sample": "a few companies picked by hand, to test a data source",
}
DEVELOPMENT_LABEL = "Development set, survivors only"

CODE = ["src", "configs", "scripts", "pyproject.toml", "requirements.txt"]


class RegistryError(RuntimeError):
    """The log would be damaged, or already is."""


@dataclass(frozen=True)
class Places:
    """Where the log lives. Tests use a temporary folder."""

    root: Path = ROOT

    @property
    def records(self) -> Path:
        return self.root / "reports" / "runs"

    @property
    def tables(self) -> Path:
        return self.root / "runs"

    @property
    def reports(self) -> Path:
        return self.root / "reports"


# ---------------------------------------------------------------- small helpers


def _plain(value):
    """Settings, dates and NumPy numbers as plain JSON values. NaN and infinity mean a broken result and are refused."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        raise RegistryError(f"{value} cannot be logged; a run with a broken number has failed")
    if value is None or isinstance(value, bool | int | float | str):
        return value
    raise RegistryError(f"cannot log a {type(value).__name__}")


def checksum(content: dict) -> str:
    """Of the values, not of the file, so line endings do not matter."""
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _file_checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_once(path: Path, content: dict):
    content = _plain(content)
    try:
        with open(path, "x", encoding="utf-8", newline="\n") as f:       # "x" fails if the file exists
            f.write(json.dumps({**content, "checksum": checksum(content)}, indent=2, ensure_ascii=False) + "\n")
    except FileExistsError:
        raise RegistryError(f"{path} already exists; a record is never overwritten") from None


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _without_folders(text: str, root: Path) -> str:
    """Records are public, so an error message must not show where the project or the user's files are."""
    for folder, short in ((root, "<project>"), (Path.home(), "<home>")):
        for form in {str(folder), str(folder).replace("\\", "\\\\"), folder.as_posix()}:
            text = text.replace(form, short)
    return text


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", check=False)
    if done.returncode:
        raise RegistryError(f"git {args[0]} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def _numbers(places: Places) -> list[int]:
    if not places.records.exists():
        return []
    return sorted(int(p.name) for p in places.records.iterdir() if p.is_dir() and p.name.isdigit())


# ---------------------------------------------------------------- writing


@dataclass
class Run:
    """A run in progress. Use it through new_run."""

    number: int
    places: Places
    start_checksum: str
    universe: str | None = None
    _metrics: dict = field(default_factory=dict)
    _tables: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.number:04d}"

    def metrics(self, **values):
        """Results to keep. The same name twice is an error, because the first value would be lost."""
        if again := set(values) & set(self._metrics):
            raise RegistryError(f"run {self.name} already has {', '.join(sorted(again))}")
        self._metrics.update(_plain(values))

    def save_table(self, name: str, table: pd.DataFrame):
        """A large result, stored locally as Parquet."""
        path = self.places.tables / self.name / f"{name}.parquet"
        if path.exists():
            raise RegistryError(f"run {self.name} already has a table '{name}'")
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path)
        self._tables[name] = _file_checksum(path)

    def write_report(self, name: str, text: str) -> Path:
        """reports/<name>, ending with the number of the run that produced it. Results on survivors say so."""
        path = self.places.reports / name
        label = f" {DEVELOPMENT_LABEL}." if self.universe == DEVELOPMENT else ""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{text.rstrip()}\n\n*Run {self.name}, {datetime.now(UTC):%Y-%m-%d}.{label}*\n",
                        encoding="utf-8", newline="\n")
        return path

    def _finish(self, status: str, error: str | None):
        _write_once(self.places.records / self.name / "result.json", {
            "run": self.number, "status": status, "error": error,
            "finished": datetime.now(UTC).isoformat("T", "seconds"),
            "metrics": self._metrics, "tables": self._tables, "start_checksum": self.start_checksum})

    def __enter__(self):
        return self

    def __exit__(self, kind, error, _):
        message = _without_folders(f"{kind.__name__}: {error}", self.places.root) if kind else None
        self._finish("failed" if kind else "finished", message)
        return False                      # the error still stops the program


def new_run(purpose: str, *, model: str, dataset: str, universe: str | None = None, first: date | None = None,
            last: date | None = None, seed: int | None = None, settings: Settings | None = None,
            choices: dict | None = None, note: str = "", allow_uncommitted: bool = False,
            places: Places | None = None) -> Run:
    """Give the run a number and write its start record.

    universe: one of UNIVERSES. Tuning runs and results need "point_in_time". Simulated data has none.
    first, last: the days the run looks at. Only a run on simulated data may leave them out.
    choices: what this attempt tries, for example {"entry": 1.5}. Runs of one model with equal settings and choices are
    one attempt, whatever their seeds.
    """
    places = places or Places()
    if purpose not in PURPOSES:
        raise RegistryError(f"purpose must be one of {', '.join(PURPOSES)}, not '{purpose}'")
    if dataset != SIMULATED or first or last:
        if not (first and last):
            raise RegistryError("a run on market data needs its first and last day")
        if first > last:
            raise RegistryError(f"the run starts on {first}, after it ends on {last}")
        require_open(last)
    if dataset == SIMULATED and universe:
        raise RegistryError("a run on simulated data has no universe")
    if dataset != SIMULATED and universe not in UNIVERSES:
        raise RegistryError(f"a run on market data needs its universe, one of {', '.join(UNIVERSES)}, not {universe!r}")
    if universe and universe != POINT_IN_TIME and purpose != "check":
        raise RegistryError(f"a {purpose} run needs the universe {POINT_IN_TIME}; {universe} is for checks only")
    changed = _git(places.root, "status", "--porcelain", "--", *[c for c in CODE if (places.root / c).exists()])
    if changed and not allow_uncommitted:
        raise RegistryError(f"commit the code first, or this run could never be repeated:\n{changed}")
    if damage := problems(places):
        raise RegistryError("the log is damaged, so nothing is added to it:\n" + "\n".join(f"  - {d}" for d in damage))

    pins = places.root / "requirements.txt"
    content = {
        "purpose": purpose, "model": model, "dataset": dataset, "universe": universe,
        "first": first, "last": last, "seed": seed, "note": note,
        "settings": asdict(settings or load_settings()), "choices": choices or {},
        "code": _git(places.root, "rev-parse", "HEAD"), "uncommitted_changes": bool(changed),
        "python": platform.python_version(), "requirements": _file_checksum(pins) if pins.exists() else None,
        "started": datetime.now(UTC).isoformat("T", "seconds")}
    content = _plain(content)

    # The record is written aside and then moved into place in one step. A number therefore never exists without its
    # record, and if another process takes the number first, the move fails and the next number is tried.
    places.records.mkdir(parents=True, exist_ok=True)
    while True:
        number = max(_numbers(places), default=0) + 1
        previous = _read(places.records / f"{number - 1:04d}" / "start.json")["checksum"] if number > 1 else None
        numbered = {"run": number, **content, "previous": previous}
        aside, target = places.records / f".new-{uuid.uuid4().hex}", places.records / f"{number:04d}"
        aside.mkdir()
        _write_once(aside / "start.json", numbered)
        try:
            aside.rename(target)
        except OSError:
            shutil.rmtree(aside)
            if not target.exists():
                raise
            continue
        return Run(number, places, checksum(numbered), universe)


# ---------------------------------------------------------------- reading


@dataclass(frozen=True)
class Record:
    """A run as it was saved."""

    number: int
    start: dict
    result: dict | None
    places: Places

    @property
    def status(self) -> str:
        return self.result["status"] if self.result else "unfinished"

    @property
    def metrics(self) -> dict:
        return self.result["metrics"] if self.result else {}

    @property
    def attempt(self) -> str:
        """Equal for runs that try the same thing with different seeds."""
        return checksum({k: self.start[k] for k in ("model", "settings", "choices")})

    def table(self, name: str) -> pd.DataFrame:
        path = self.places.tables / f"{self.number:04d}" / f"{name}.parquet"
        if not self.result or name not in self.result["tables"]:
            raise RegistryError(f"run {self.number:04d} has no table '{name}'")
        if not path.exists():
            raise RegistryError(f"{path} is not on this computer; tables are not committed")
        if _file_checksum(path) != self.result["tables"][name]:
            raise RegistryError(f"{path} has changed since the run")
        return pd.read_parquet(path)


def open_run(number: int, places: Places | None = None) -> Record:
    places = places or Places()
    folder = places.records / f"{number:04d}"
    if not (folder / "start.json").exists():
        raise RegistryError(f"there is no run {number:04d}")
    result = folder / "result.json"
    return Record(number, _read(folder / "start.json"), _read(result) if result.exists() else None, places)


def all_runs(places: Places | None = None) -> list[Record]:
    places = places or Places()
    return [open_run(n, places) for n in _numbers(places)]


def attempts(model: str | None = None, places: Places | None = None) -> int:
    """Different settings tried while tuning, for one model or for all. Failed and unfinished runs count too."""
    tuning = [r for r in all_runs(places) if r.start["purpose"] == "tuning"]
    return len({r.attempt for r in tuning if model in (None, r.start["model"])})


# ---------------------------------------------------------------- checking


def problems(places: Places | None = None) -> list[str]:
    """Everything that shows a record was edited, removed or added by hand."""
    places = places or Places()
    found, previous, numbers = [], None, _numbers(places)
    for number in range(1, max(numbers, default=0) + 1):
        name, folder = f"{number:04d}", places.records / f"{number:04d}"
        if not (folder / "start.json").exists():
            found.append(f"run {name} is missing")
            previous = None
            continue
        records = {}
        for part in ("start", "result"):
            if (folder / f"{part}.json").exists():
                try:
                    records[part] = _read(folder / f"{part}.json")
                    claimed = records[part].pop("checksum")
                except (ValueError, KeyError):
                    found.append(f"run {name}: {part}.json cannot be read")
                    records.pop(part, None)
                    continue
                if claimed != checksum(records[part]):
                    found.append(f"run {name}: {part}.json was edited")
        start = checksum(records["start"]) if "start" in records else None
        if start and previous and records["start"]["previous"] != previous:
            found.append(f"run {name} does not follow run {number - 1:04d}")
        if start and "result" in records and records["result"]["start_checksum"] != start:
            found.append(f"run {name}: result.json belongs to another run")
        previous = start
    if places.records.exists():           # the chain cannot show that the newest runs were removed, but git can
        inside = places.records.relative_to(places.root).as_posix()
        changed = _git(places.root, "log", "--diff-filter=DMT", "--no-renames", "--format=%h", "--", inside)
        for commit in changed.split():
            found.append(f"commit {commit} changed or removed a record")
        for line in _git(places.root, "status", "--porcelain", "--no-renames", "--", inside).splitlines():
            if set(line[:2]) & {"D", "M", "T"}:
                found.append(f"{line[3:]} differs from the committed record")
    return found
