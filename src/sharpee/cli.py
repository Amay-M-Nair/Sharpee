"""The `sharpee` command: every step of the study behind one entry point.

    sharpee download                          # membership + Yahoo prices -> data/
    sharpee sanity                            # pipeline check on synthetic markets
    sharpee baseline --tune                   # OU threshold on Fold 1
    sharpee train --model transformer --tune  # also mlp, temporal_cnn
    sharpee tabular --model gbm --tune --walk-forward   # also ridge
    sharpee walk-forward --model transformer  # yearly retraining, 2020-2023
    sharpee backtest [--costs realistic]      # results, significance tests and the verdict
    sharpee power                             # minimum detectable effects
    sharpee export-dashboard                  # small files for the dashboard
    sharpee reproduce                         # all of the above, in order
    sharpee --variant y2026 replication       # the 2026 holdout read against 2020-2025

`--variant n400` (before the command) runs against configs/variants/n400.yaml,
the same as setting SHARPEE_VARIANT=n400. A replication variant (y2026) reuses
the frozen settings in configs/frozen, so its `reproduce` runs only the
holdout steps and never tunes. Argument parsing lives here, and each
command's code in sharpee/commands/, imported only when that command runs, so
`sharpee --help` answers without loading PyTorch.
"""

import argparse
import importlib
import os
import sys

from .config import ROOT, load_config, repo_path, variants
from .config_schema import NETWORKS, TABULAR
from .pipeline import frozen_dir

COMMANDS = {
    # name: (module in sharpee.commands, help, [(flags, add_argument kwargs)])
    "download": ("download", "download membership and prices, then preprocess", [
        (["--skip-download"], dict(action="store_true", help="only re-run preprocessing on the latest snapshot")),
    ]),
    "sanity": ("sanity", "check the pipeline on synthetic markets with a known answer", [
        (["--ou-only"], dict(action="store_true", help="OU only: seconds instead of minutes")),
    ]),
    "baseline": ("baseline", "OU baseline: tune on Fold 1, or report on the test or holdout years", [
        (["--tune"], dict(action="store_true", help="pick the entry threshold on Fold 1 validation")),
        (["--holdout"], dict(action="store_true", help="the holdout years, run once after every setting is frozen")),
        (["--rebuild-panel"], dict(action="store_true", help="rebuild the cached residual panel")),
    ]),
    "train": ("train", "tune a neural model on Fold 1, logging every configuration as a trial", [
        (["--model"], dict(required=True, choices=NETWORKS)),
        (["--tune"], dict(action="store_true", help="run the model's whole tune grid")),
        (["--seed"], dict(type=int, default=None)),
        (["--verbose"], dict(action="store_true", help="print every epoch")),
        (["--resume"], dict(action="store_true",
                            help="skip configurations already in the trial log (e.g. after an interrupted run), "
                                 "so none is logged twice")),
    ]),
    "tabular": ("tabular", "ridge and gradient-boosting baselines: tune and walk forward", [
        (["--model"], dict(required=True, choices=TABULAR)),
        (["--tune"], dict(action="store_true")),
        (["--walk-forward"], dict(action="store_true")),
        (["--holdout"], dict(action="store_true")),
    ]),
    "walk-forward": ("walk_forward", "retrain a neural model every test year with the frozen settings", [
        (["--model"], dict(required=True, choices=NETWORKS)),
        (["--seeds"], dict(type=int, nargs="+", default=[0, 1, 2])),
        (["--no-cost"], dict(action="store_true", help="ablation: train with train_cost_bps = 0")),
        (["--holdout"], dict(action="store_true", help="the one-shot holdout run (2024-2025, or 2026 in y2026)")),
    ]),
    "backtest": ("backtest", "evaluate every strategy and apply the pre-registered rules", [
        (["--holdout"], dict(action="store_true")),
        (["--costs"], dict(choices=["flat", "realistic"], default="flat")),
    ]),
    "power": ("power", "minimum detectable effects for the saved results", []),
    "replication": ("replication", "read a fresh holdout year against the sealed results (docs/holdout_2026.md)",
                    []),
    "export-dashboard": ("export_dashboard", "export the small files the dashboard reads", [
        (["--only"], dict(choices=["periods", "trials", "attention"])),
    ]),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sharpee", description="Cost-aware deep learning for statistical arbitrage.")
    parser.add_argument("--variant", choices=variants(),
                        help="robustness variant from configs/variants (default: $SHARPEE_VARIANT, else none)")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, (module, help_text, arguments) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text, description=help_text)
        for flags, kwargs in arguments:
            p.add_argument(*flags, **kwargs)
        p.set_defaults(module=module)
    p = sub.add_parser("reproduce", help="run every step of the study in order",
                       description="Run every step in order. Tuning is skipped once its settings are frozen "
                                   "(runs/best_<model>.json exists), so the trial log never gains duplicates; "
                                   "walk-forward runs that exist are skipped by the steps themselves.")
    p.add_argument("--from", dest="start", metavar="N", type=int, default=1, help="start at step N")
    p.add_argument("--dry-run", action="store_true", help="list the steps and stop")
    p.add_argument("--fresh-data", action="store_true",
                   help="download prices again instead of reusing the latest raw snapshot")
    p.set_defaults(module=None)
    return parser


def reproduce_steps(fresh_data: bool = False) -> list[tuple[list[str], str | None]]:
    """(command line, reason to skip or None) for every step, in order, for the active variant."""
    cfg = load_config("data", "experiment")
    settings = frozen_dir(cfg)
    raw = repo_path(cfg["raw_dir"])

    def frozen(model):
        return f"settings frozen in {settings.relative_to(ROOT).as_posix()}/best_{model}.json" \
            if (settings / f"best_{model}.json").exists() else None

    have_snapshot = raw.exists() and any(p.is_dir() for p in raw.iterdir())
    steps = [(["download"] if fresh_data or not have_snapshot else ["download", "--skip-download"], None),
             (["sanity"], None)]
    if cfg.get("frozen_dir"):  # a replication variant: its settings come frozen and only the holdout is new
        steps += [(["baseline", "--holdout"], None)]
        steps += [(["tabular", "--model", m, "--walk-forward", "--holdout"], None) for m in TABULAR]
        steps += [(["walk-forward", "--model", m, "--holdout"], None) for m in NETWORKS]
        steps += [(["backtest", "--holdout"], None), (["backtest", "--holdout", "--costs", "realistic"], None),
                  (["replication"], None)]
        return steps
    steps += [(["baseline", "--tune"], frozen("ou")),
              (["baseline"], None)]
    steps += [(["train", "--model", m, "--tune", "--resume"], frozen(m)) for m in NETWORKS]
    steps += [(["tabular", "--model", m, "--tune"], frozen(m)) for m in TABULAR]
    steps += [(["tabular", "--model", m, "--walk-forward"], None) for m in TABULAR]
    steps += [(["walk-forward", "--model", m], None) for m in NETWORKS]
    if not os.environ.get("SHARPEE_VARIANT"):  # the costs-in-the-loss ablation was run on the main universe only
        steps.append((["walk-forward", "--model", "transformer", "--no-cost"], None))
    steps += [(["backtest"], None), (["backtest", "--costs", "realistic"], None),
              (["baseline", "--holdout"], None)]
    steps += [(["tabular", "--model", m, "--walk-forward", "--holdout"], None) for m in TABULAR]
    steps += [(["walk-forward", "--model", m, "--holdout"], None) for m in NETWORKS]
    steps += [(["backtest", "--holdout"], None), (["backtest", "--holdout", "--costs", "realistic"], None),
              (["power"], None), (["export-dashboard"], None)]
    return steps


def dispatch(args):
    importlib.import_module(f"sharpee.commands.{args.module}").run(args)


def reproduce(parser, args):
    steps = reproduce_steps(args.fresh_data)
    if not 1 <= args.start <= len(steps):
        parser.error(f"--from must be between 1 and {len(steps)}")
    variant = os.environ.get("SHARPEE_VARIANT")
    print(f"{len(steps)} steps" + (f", variant {variant}" if variant else ""))
    for k, (argv, skip) in enumerate(steps, 1):
        line = f"[{k:2d}] sharpee {' '.join(argv)}"
        if k < args.start:
            print(f"{line}  (before --from)")
        elif skip:
            print(f"{line}  (skipped: {skip})")
        elif args.dry_run:
            print(line)
        else:
            print(f"\n{line}", flush=True)
            dispatch(parser.parse_args(argv))


def main(argv: list[str] | None = None):
    # Reports print characters such as ≤ and −. The Windows console is UTF-8 already, but redirected
    # output falls back to the locale codepage (cp1252) and crashes on them; write UTF-8 everywhere.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower() not in ("utf-8", "utf8"):
            stream.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.variant:
        os.environ["SHARPEE_VARIANT"] = args.variant
    if args.command == "reproduce":
        reproduce(parser, args)
    else:
        dispatch(args)


if __name__ == "__main__":
    main()
