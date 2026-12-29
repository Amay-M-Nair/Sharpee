import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sharpee.config import ConfigError
from sharpee.registry import RegistryError, all_runs, attempts, checksum, new_run, open_run, problems


def git(root, *args):
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", *identity, *args], cwd=root, check=True, capture_output=True)


@pytest.fixture(scope="session")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    (root / "src").mkdir()
    (root / "src" / "code.py").write_text("x = 1\n")
    (root / "requirements.txt").write_text("numpy==1\n")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "start")
    return root


@pytest.fixture
def root(project, tmp_path):
    return Path(shutil.copytree(project, tmp_path / "project"))


def start(root, purpose="tuning", model="ou", **more):
    options = {"first": date(2020, 1, 1), "last": date(2021, 12, 31), "seed": 0, **more}
    return new_run(purpose, model=model, root=root, **options)


def three_runs(root):
    for sharpe in (0.1, 0.2, 0.3):
        with start(root, choices={"entry": sharpe}) as run:
            run.metrics(sharpe=sharpe)


def edit(path, repair=False, **values):
    content = {**json.loads(path.read_text(encoding="utf-8")), **values}
    if repair:
        content.pop("checksum")
        content["checksum"] = checksum(content)
    path.write_text(json.dumps(content), encoding="utf-8")


def test_a_saved_run_opens_again_with_the_same_numbers(root):
    values = {"sharpe": 0.1 + 0.2, "days": np.int64(504), "tiny": np.float64(1e-17), "by_year": [1 / 3, -2.5]}
    days = pd.bdate_range("2020-01-01", periods=500)
    table = pd.DataFrame({"net": np.random.default_rng(0).normal(size=500)}, index=days)
    with start(root, choices={"entry": 1.5}) as run:
        run.metrics(**values)
        run.save_table("daily", table)
    saved = open_run(1, root)
    assert saved.status == "finished"
    assert saved.metrics == {"sharpe": 0.1 + 0.2, "days": 504, "tiny": 1e-17, "by_year": [1 / 3, -2.5]}
    pd.testing.assert_frame_equal(saved.table("daily"), table, check_freq=False)
    assert saved.start["settings"]["pca"]["window"] == 252 and saved.start["choices"] == {"entry": 1.5}
    assert saved.start["seed"] == 0 and saved.start["dataset"] == "simulated" and len(saved.start["code"]) == 40
    assert (saved.start["first"], saved.start["last"]) == ("2020-01-01", "2021-12-31")


def test_a_run_that_fails_is_recorded_and_still_stops_the_program(root):
    with pytest.raises(ZeroDivisionError), start(root) as run:
        run.metrics(sharpe=0.5)
        1 / 0  # noqa: B018
    assert open_run(1, root).status == "failed"
    assert open_run(1, root).result["error"] == "ZeroDivisionError: division by zero"


def test_a_failure_does_not_publish_local_folders(root):
    secret, inside = Path.home() / "Downloads" / "prices.csv", root / "data" / "x.parquet"
    with pytest.raises(FileNotFoundError), start(root):
        raise FileNotFoundError(2, f"missing {inside} and {secret.as_posix()}", str(secret))
    error = open_run(1, root).result["error"]
    assert "prices.csv" in error and "x.parquet" in error
    assert Path.home().name not in error and str(root) not in error


def test_a_broken_number_makes_the_run_fail(root):
    with pytest.raises(RegistryError, match="nan cannot be logged"), start(root) as run:
        run.metrics(sharpe=float("nan"))
    assert open_run(1, root).status == "failed"


def test_attempts_count_settings_not_seeds_and_include_failures(root):
    for seed in (0, 1, 2):
        with start(root, seed=seed, choices={"entry": 1.0}):
            pass
    with pytest.raises(ValueError), start(root, choices={"entry": 1.25}):
        raise ValueError("diverged")
    start(root, choices={"entry": 1.5})
    with start(root, model="mlp"), start(root, purpose="check"):
        pass
    assert open_run(5, root).status == "unfinished"
    assert (attempts("ou", root), attempts("mlp", root), attempts(root=root)) == (3, 1, 4)


def test_runs_started_together_get_different_numbers(root):
    with ThreadPoolExecutor(6) as pool:
        numbers = list(pool.map(lambda i: start(root, seed=i).number, range(12)))
    assert sorted(numbers) == list(range(1, 13)) and problems(root) == []


def test_a_report_names_its_run(root):
    with start(root) as run:
        path = run.write_report("pca.md", "# PCA\n")
    assert path == root / "reports" / "pca.md"
    assert path.read_text(encoding="utf-8").startswith("# PCA\n\n*Run 0001, ")


def test_nothing_is_overwritten(root):
    with start(root) as run:
        run.metrics(sharpe=1.0)
        run.save_table("daily", pd.DataFrame({"a": [1]}))
        with pytest.raises(RegistryError, match="already has sharpe"):
            run.metrics(sharpe=2.0)
        with pytest.raises(RegistryError, match="already has a table"):
            run.save_table("daily", pd.DataFrame({"a": [2]}))
    with pytest.raises(RegistryError, match="never overwritten"):
        run._finish("finished", None)
    assert open_run(1, root).metrics == {"sharpe": 1.0}


def test_2026_cannot_be_logged(root):
    with pytest.raises(ConfigError, match="2026-01-05 is closed"):
        start(root, last=date(2026, 1, 5))
    assert all_runs(root) == []


def test_wrong_purposes_and_dates_are_refused(root):
    with pytest.raises(RegistryError, match="purpose must be one of check, tuning, result"):
        start(root, purpose="tunning")
    with pytest.raises(RegistryError, match="after it ends"):
        start(root, first=date(2022, 1, 1))
    with pytest.raises(RegistryError, match="needs its first and last day"):
        start(root, data=market("point_in_time"), first=None, last=None)
    assert start(root, first=None, last=None).number == 1


def market(universe):
    return SimpleNamespace(dataset="clean-12345678", universe=universe)


@pytest.mark.parametrize("purpose", ["tuning", "result"])
@pytest.mark.parametrize("universe", ["development", "index_members"])
def test_only_the_point_in_time_universe_can_choose_or_judge(root, purpose, universe):
    with pytest.raises(RegistryError, match=f"{purpose} run needs the universe point_in_time; {universe} is"):
        start(root, purpose=purpose, data=market(universe))
    assert all_runs(root) == []
    start(root, purpose="check", data=market(universe))
    start(root, purpose=purpose, data=market("point_in_time"))
    assert [r.start["universe"] for r in all_runs(root)] == [universe, "point_in_time"]
    assert {r.start["dataset"] for r in all_runs(root)} == {"clean-12345678"}


def test_a_report_on_the_development_set_says_so(root):
    with start(root, purpose="check", data=market("development")) as run:
        assert "Development set, survivors only.*" in run.write_report("a.md", "# A").read_text(encoding="utf-8")
    with start(root, data=market("point_in_time")) as run:
        assert "survivors" not in run.write_report("b.md", "# B").read_text(encoding="utf-8")


def test_code_must_be_committed_first(root):
    (root / "src" / "code.py").write_text("x = 2\n")
    with pytest.raises(RegistryError, match="commit the code first"):
        start(root)


def record(root, n, part="result.json"):
    return root / "reports" / "runs" / f"{n:04d}" / part


DAMAGE = {
    "a better result": (lambda p: edit(record(p, 2), metrics={"sharpe": 2.0}), "run 0002: result.json was edited"),
    "a changed setting": (lambda p: edit(record(p, 2, "start.json"), choices={}), "run 0002: start.json was edited"),
    "a changed setting, checksum repaired": (lambda p: edit(record(p, 2, "start.json"), True, choices={}),
                                             "run 0003 does not follow run 0002"),
    "a removed run": (lambda p: shutil.rmtree(record(p, 2).parent), "run 0002 is missing"),
    "a swapped result": (lambda p: shutil.copy(record(p, 3), record(p, 2)),
                         "run 0002: result.json belongs to another run"),
    "an unreadable record": (lambda p: record(p, 1).write_text("{"), "run 0001: result.json cannot be read"),
}


@pytest.mark.parametrize("damage, message", DAMAGE.values(), ids=DAMAGE.keys())
def test_damage_is_noticed_and_stops_new_runs(root, damage, message):
    three_runs(root)
    assert problems(root) == []
    damage(root)
    assert message in problems(root)
    with pytest.raises(RegistryError, match="the log is damaged"):
        start(root)


@pytest.mark.parametrize("damage", [lambda p: shutil.rmtree(record(p, 3).parent),
                                    lambda p: edit(record(p, 3), True, metrics={"sharpe": 2.0})],
                         ids=["newest run removed", "newest result replaced, checksum repaired"])
def test_git_shows_what_the_chain_cannot(root, damage):
    three_runs(root)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "log")
    assert problems(root) == []
    damage(root)
    assert any("differs from the committed record" in p for p in problems(root))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "hide it")
    assert any("changed or removed a record" in p for p in problems(root))


def test_a_changed_table_is_refused(root):
    with start(root) as run:
        run.save_table("daily", pd.DataFrame({"net": [0.1]}))
    path = root / "runs" / "0001" / "daily.parquet"
    pd.DataFrame({"net": [0.9]}).to_parquet(path)
    with pytest.raises(RegistryError, match="has changed since the run"):
        open_run(1, root).table("daily")
    path.unlink()
    with pytest.raises(RegistryError, match="not on this computer"):
        open_run(1, root).table("daily")


def test_the_log_of_this_project_is_intact():
    assert problems() == []
