"""The experiment log. Every record holds the checksum of the one before, so a changed or removed one is noticed."""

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

# Attempts at tuning count for the Deflated Sharpe Ratio. A result is a frozen strategy on the years it is judged on
PURPOSES = ("check", "tuning", "result")
POINT_IN_TIME, DEVELOPMENT, INDEX_MEMBERS = "point_in_time", "development", "index_members"
DEVELOPMENT_LABEL = "Development set, survivors only"
CODE = ["src", "configs", "scripts", "pyproject.toml", "requirements.txt"]


class RegistryError(RuntimeError):
    """The log would be damaged, or already is."""


def _plain(value):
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


def file_checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_once(path: Path, content: dict):
    content = _plain(content)
    try:
        with open(path, "x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({**content, "checksum": checksum(content)}, indent=2, ensure_ascii=False) + "\n")
    except FileExistsError:
        raise RegistryError(f"{path} already exists; a record is never overwritten") from None


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _without_folders(text: str, root: Path) -> str:
    """Records are public, so they must not show local folders."""
    for folder, short in ((root, "<project>"), (Path.home(), "<home>")):
        for form in {str(folder), str(folder).replace("\\", "\\\\"), folder.as_posix()}:
            text = text.replace(form, short)
    return text


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", check=False)
    if done.returncode:
        raise RegistryError(f"git {args[0]} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def uncommitted(root: Path = ROOT) -> str:
    return _git(root, "status", "--porcelain", "--", *[c for c in CODE if (root / c).exists()])


def commit(root: Path = ROOT) -> str:
    return _git(root, "rev-parse", "HEAD")


def _records(root: Path) -> Path:
    return root / "reports" / "runs"


def _numbers(root: Path) -> list[int]:
    if not _records(root).exists():
        return []
    return sorted(int(p.name) for p in _records(root).iterdir() if p.is_dir() and p.name.isdigit())


@dataclass
class Run:
    number: int
    root: Path
    start_checksum: str
    universe: str | None = None
    _metrics: dict = field(default_factory=dict)
    _tables: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.number:04d}"

    def metrics(self, **values):
        if again := set(values) & set(self._metrics):
            raise RegistryError(f"run {self.name} already has {', '.join(sorted(again))}")
        self._metrics.update(_plain(values))

    def save_table(self, name: str, table: pd.DataFrame):
        path = self.root / "runs" / self.name / f"{name}.parquet"
        if path.exists():
            raise RegistryError(f"run {self.name} already has a table '{name}'")
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path)
        self._tables[name] = file_checksum(path)

    def write_report(self, name: str, text: str) -> Path:
        path = self.root / "reports" / name
        label = f" {DEVELOPMENT_LABEL}." if self.universe == DEVELOPMENT else ""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{text.rstrip()}\n\n*Run {self.name}, {datetime.now(UTC):%Y-%m-%d}.{label}*\n",
                        encoding="utf-8", newline="\n")
        return path

    def _finish(self, status: str, error: str | None):
        write_once(_records(self.root) / self.name / "result.json", {
            "run": self.number, "status": status, "error": error,
            "finished": datetime.now(UTC).isoformat("T", "seconds"),
            "metrics": self._metrics, "tables": self._tables, "start_checksum": self.start_checksum})

    def __enter__(self):
        return self

    def __exit__(self, kind, error, _):
        message = _without_folders(f"{kind.__name__}: {error}", self.root) if kind else None
        self._finish("failed" if kind else "finished", message)
        return False


def markdown_table(head: list[str], rows: list[list]) -> str:
    return "\n".join(f"| {' | '.join(map(str, line))} |" for line in [head, ["---"] * len(head), *rows])


def new_run(purpose: str, *, model: str, data=None, first: date | None = None, last: date | None = None,
            seed: int | None = None, settings: Settings | None = None, choices: dict | None = None, note: str = "",
            root: Path = ROOT) -> Run:
    """data: a Market from preprocessing.universe.load, or None if the run simulates its data.

    choices: what this attempt tries, such as {"entry": 1.5}. Runs that differ only in their seed are one attempt.
    """
    if purpose not in PURPOSES:
        raise RegistryError(f"purpose must be one of {', '.join(PURPOSES)}, not '{purpose}'")
    if data and data.universe != POINT_IN_TIME and purpose != "check":
        raise RegistryError(f"a {purpose} run needs the universe {POINT_IN_TIME}; {data.universe} is for checks only")
    if data or first or last:
        if not (first and last):
            raise RegistryError("a run on market data needs its first and last day")
        if first > last:
            raise RegistryError(f"the run starts on {first}, after it ends on {last}")
        require_open(last)
    if changed := uncommitted(root):
        raise RegistryError(f"commit the code first, or this run could never be repeated:\n{changed}")
    if damage := problems(root):
        raise RegistryError("the log is damaged, so nothing is added to it:\n" + "\n".join(f"  - {d}" for d in damage))

    pins = root / "requirements.txt"
    content = _plain({
        "purpose": purpose, "model": model, "dataset": data.dataset if data else "simulated",
        "universe": data.universe if data else None, "first": first, "last": last, "seed": seed, "note": note,
        "settings": asdict(settings or load_settings()), "choices": choices or {}, "code": commit(root),
        "python": platform.python_version(), "requirements": file_checksum(pins) if pins.exists() else None,
        "started": datetime.now(UTC).isoformat("T", "seconds")})

    # Written aside and then moved in one step. If another process takes the number first, the next one is tried.
    records = _records(root)
    records.mkdir(parents=True, exist_ok=True)
    while True:
        number = max(_numbers(root), default=0) + 1
        previous = _read(records / f"{number - 1:04d}" / "start.json")["checksum"] if number > 1 else None
        numbered = {"run": number, **content, "previous": previous}
        aside, target = records / f".new-{uuid.uuid4().hex}", records / f"{number:04d}"
        aside.mkdir()
        write_once(aside / "start.json", numbered)
        try:
            aside.rename(target)
        except OSError:
            shutil.rmtree(aside)
            if not target.exists():
                raise
            continue
        return Run(number, root, checksum(numbered), content["universe"])


@dataclass(frozen=True)
class Record:
    number: int
    start: dict
    result: dict | None
    root: Path = ROOT

    @property
    def status(self) -> str:
        return self.result["status"] if self.result else "unfinished"

    @property
    def metrics(self) -> dict:
        return self.result["metrics"] if self.result else {}

    @property
    def attempt(self) -> str:
        return checksum({k: self.start[k] for k in ("model", "settings", "choices")})

    def table(self, name: str) -> pd.DataFrame:
        path = self.root / "runs" / f"{self.number:04d}" / f"{name}.parquet"
        if not self.result or name not in self.result["tables"]:
            raise RegistryError(f"run {self.number:04d} has no table '{name}'")
        if not path.exists():
            raise RegistryError(f"{path} is not on this computer; tables are not committed")
        if file_checksum(path) != self.result["tables"][name]:
            raise RegistryError(f"{path} has changed since the run")
        return pd.read_parquet(path)


def open_run(number: int, root: Path = ROOT) -> Record:
    folder = _records(root) / f"{number:04d}"
    if not (folder / "start.json").exists():
        raise RegistryError(f"there is no run {number:04d}")
    result = folder / "result.json"
    return Record(number, _read(folder / "start.json"), _read(result) if result.exists() else None, root)


def all_runs(root: Path = ROOT) -> list[Record]:
    return [open_run(n, root) for n in _numbers(root)]


def attempts(model: str | None = None, root: Path = ROOT) -> int:
    """Different settings tried while tuning. Failed and unfinished runs count too."""
    tuning = [r for r in all_runs(root) if r.start["purpose"] == "tuning"]
    return len({r.attempt for r in tuning if model in (None, r.start["model"])})


def problems(root: Path = ROOT) -> list[str]:
    """Signs that a record was edited, removed or added by hand."""
    found, previous, numbers, records = [], None, _numbers(root), _records(root)
    for number in range(1, max(numbers, default=0) + 1):
        name, folder = f"{number:04d}", records / f"{number:04d}"
        if not (folder / "start.json").exists():
            found.append(f"run {name} is missing")
            previous = None
            continue
        parts = {}
        for part in ("start", "result"):
            if (folder / f"{part}.json").exists():
                try:
                    parts[part] = _read(folder / f"{part}.json")
                    claimed = parts[part].pop("checksum")
                except (ValueError, KeyError):
                    found.append(f"run {name}: {part}.json cannot be read")
                    parts.pop(part, None)
                    continue
                if claimed != checksum(parts[part]):
                    found.append(f"run {name}: {part}.json was edited")
        start = checksum(parts["start"]) if "start" in parts else None
        if start and previous and parts["start"]["previous"] != previous:
            found.append(f"run {name} does not follow run {number - 1:04d}")
        if start and "result" in parts and parts["result"]["start_checksum"] != start:
            found.append(f"run {name}: result.json belongs to another run")
        previous = start
    if records.exists():           # the chain cannot show that the newest runs were removed, but git can
        inside = records.relative_to(root).as_posix()
        for changed in _git(root, "log", "--diff-filter=DMT", "--no-renames", "--format=%h", "--", inside).split():
            found.append(f"commit {changed} changed or removed a record")
        for line in _git(root, "status", "--porcelain", "--no-renames", "--", inside).splitlines():
            if set(line[:2]) & {"D", "M", "T"}:
                found.append(f"{line[3:]} differs from the committed record")
    return found
