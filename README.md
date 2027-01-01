# Sharpee

**Is there mean reversion in US stocks once common market moves are removed, and does it survive trading costs?**

[![CI](https://github.com/Amay-M-Nair/Sharpee/actions/workflows/ci.yml/badge.svg?branch=overhaul)](https://github.com/Amay-M-Nair/Sharpee/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Sharpee is a statistical-arbitrage research project. It compares a classic mean-reversion rule with neural networks, under
the same portfolio limits, execution and costs.

> **Sharpee is being rebuilt, and only the classical rule has been tested so far.** The new build may reuse sound parts of the first
> version's code, but none of its results. The first version itself is no longer developed. It stays on `main` until
> the rebuild is finished, and unchanged under the tag [`v1.0`](https://github.com/Amay-M-Nair/Sharpee/tree/v1.0).

**First finding:** without the common market moves, prices do return to their mean a little more often than chance. But that is over by the
next morning, before a signal from closing prices can be traded ([report](reports/mean_reversion.md)). None of
[56 settings](reports/pca_search.md) changes that.

**Second finding:** so the classical rule earns nothing. In 2020 and 2021, it was about as good as a random portfolio before costs, and lost
3.1% a year after them. All years since April 2017 say the same: it lost 0.2% a year before costs and 4.2% after them
([report](reports/ou_baseline.md)).

## Plan

[docs/specification.md](docs/specification.md) says what is tested, on which data and under which rules.
[docs/data_fields.md](docs/data_fields.md) says how the data is stored, and [docs/data_checks.md](docs/data_checks.md) how wrong
prices are kept out.
[docs/overhaul_plan.md](docs/overhaul_plan.md) lists every phase, what is done, and the gate that each phase has to pass.
Three rules hold throughout:

1. No deep learning before the statistical baseline.
2. No performance claims from biased data.
3. No model gets special treatment in the backtester.

## Setup

Python 3.11, in a fresh virtual environment:

```
pip install -r requirements.txt -e .
```

Then check it:

```
ruff check .
pytest
sharpee settings
sharpee runs
```

`sharpee settings` checks every file in `configs/` and prints the values that would run. `sharpee runs` lists every logged
experiment and checks that no record was changed or removed.

Prices come from free sources only. Most need no account, and [docs/data_sources.md](docs/data_sources.md) says how to get the
one free key. `sharpee sources` tests the connections, `sharpee download` [saves prices](docs/data_fields.md#downloads) on your machine,
`sharpee check` looks for wrong ones, and `sharpee build` makes the [data](reports/dataset.md) for the later steps.

## Folders

| Folder | Contents |
|---|---|
| `src/sharpee/` | The code |
| `configs/` | Settings, and what we looked up ourselves: tickers in the S&P 500, corrections, explained doubts, and sectors |
| `tests/` | Tests, run on GitHub on Windows and Linux |
| `reports/` | Results, with the experiment log in `reports/runs/` |
| `scripts/` | Programs that are run by hand: they build the table of index members, check the dataset (Gate 2), compare the PCA settings (Gate 3), look for mean reversion (Gate 4) and test OU (Gate 5) |
| `data/`, `runs/` | Prices and model runs. They stay on your machine, except for `data/manifests/`, which holds no prices |

## License

[MIT](LICENSE). The table of index members in `configs/` is based on [fja05680/sp500](https://github.com/fja05680/sp500), which
has its [own MIT licence](configs/index_members.LICENSE.txt). This is a research and educational project, not investment advice.
