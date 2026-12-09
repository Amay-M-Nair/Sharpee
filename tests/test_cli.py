"""The sharpee command line: parsing, the script wrappers and the reproduce plan."""

import ast
import importlib
from pathlib import Path

import pytest

from sharpee import cli
from sharpee.config import ROOT

SCRIPTS = {"download_data": "download", "sanity_synthetic": "sanity", "run_baseline": "baseline",
           "train_model": "train", "train_tabular": "tabular", "walk_forward": "walk-forward",
           "run_backtest": "backtest", "power_analysis": "power", "export_dashboard": "export-dashboard"}


@pytest.mark.parametrize("command", sorted(cli.COMMANDS))
def test_every_command_has_a_runnable_module(command):
    module = importlib.import_module(f"sharpee.commands.{cli.COMMANDS[command][0]}")
    assert callable(module.run)


def test_arguments_parse_as_the_old_scripts_did():
    p = cli.build_parser()
    a = p.parse_args(["walk-forward", "--model", "transformer", "--no-cost", "--seeds", "0", "2"])
    assert (a.model, a.no_cost, a.seeds, a.holdout, a.module) == ("transformer", True, [0, 2], False, "walk_forward")
    a = p.parse_args(["--variant", "n400", "backtest", "--holdout", "--costs", "realistic"])
    assert (a.variant, a.holdout, a.costs) == ("n400", True, "realistic")
    with pytest.raises(SystemExit):
        p.parse_args(["train", "--model", "gbm"])      # gbm is a tabular model
    with pytest.raises(SystemExit):
        p.parse_args(["--variant", "n4000", "power"])  # unknown variant


@pytest.mark.parametrize("script, command", sorted(SCRIPTS.items()))
def test_each_script_forwards_to_its_command(script, command):
    tree = ast.parse((ROOT / "scripts" / f"{script}.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "main"]
    assert calls[0].args[0].elts[0].value == command
    assert command in cli.COMMANDS


def test_scripts_folder_has_no_unlisted_script():
    assert {p.stem for p in Path(ROOT / "scripts").glob("*.py")} == set(SCRIPTS)


def test_reproduce_never_retunes_frozen_settings(monkeypatch, tmp_path):
    monkeypatch.delenv("SHARPEE_VARIANT", raising=False)
    steps = cli.reproduce_steps()
    parser = cli.build_parser()
    for argv, skip in steps:
        parser.parse_args(argv)                         # every step is a valid command line
        if "--tune" in argv:
            model = "ou" if argv[0] == "baseline" else argv[argv.index("--model") + 1]
            frozen = (ROOT / "runs" / f"best_{model}.json").exists()
            assert (skip is not None) == frozen
        else:
            assert skip is None
    commands = [" ".join(a) for a, _ in steps]
    assert commands.index("backtest") < commands.index("baseline --holdout")   # holdout comes last
    assert commands[-2:] == ["power", "export-dashboard"]


def test_the_cost_ablation_runs_on_the_main_universe_only(monkeypatch):
    monkeypatch.delenv("SHARPEE_VARIANT", raising=False)
    assert any("--no-cost" in a for a, _ in cli.reproduce_steps())
    monkeypatch.setenv("SHARPEE_VARIANT", "n400")
    assert not any("--no-cost" in a for a, _ in cli.reproduce_steps())
