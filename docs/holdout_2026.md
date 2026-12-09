# 2026 replication holdout (pre-registered)

Committed on **10 December 2026, before 2026 had ended and before any 2026 price had been downloaded**.
The commit timestamp on GitHub is the proof. This file fixes, in advance, what will be run on 2026, what
counts as the result, and how it will be worded. It changes nothing in the sealed results: the 2020–2023
test years, the 2024–2025 holdout, the 400-stock run and the realistic-cost check stay exactly as
reported. Any deviation from this plan will be listed with the results, with its reason.

## 1. Why a fresh year

Every setting in this study was chosen on data up to 2019 and then evaluated on 2020–2025. After the
pre-registered protocol, one result has held up everywhere it was tested, and one result has not.

- **Amendment rule 4 passed every time.** The Transformer beat gradient boosting after costs, with the
  paired 95% interval above zero, on 2020–2023 and on 2024–2025, for both 150 and 400 stocks. Year by
  year, the Transformer was ahead in all 12 single years (6 years × 2 universes), although in 2020 with
  150 stocks only by +0.02.
- **Rules 1–3 never passed.** The Transformer showed no reliable edge after costs and could not be told
  apart from the OU rule.

2026 is the first year that did not exist when any setting was chosen. It asks one question: **does
rule 4 hold on new data?** Rule 4 was picked as the primary question *because* it held on 2020–2025. That
is what a replication is: a result found earlier, tested on data that played no part in finding it.

## 2. What is frozen

| Item | Frozen as |
|---|---|
| Model settings and trial log | [`configs/frozen/`](../configs/frozen/), byte copies of `runs/best_*.json` and `runs/trials.csv` from the sealed run, committed with this file |
| Checksums | [`configs/frozen/SHA256SUMS`](../configs/frozen/SHA256SUMS); every command that reads these files stops if any of them has changed |
| Tuning | None. In a 2026 variant, every tuning command refuses to run |
| Everything else | As in [`phase3_protocol.md`](phase3_protocol.md) §1 and [`phase3_amendment_baselines.md`](phase3_amendment_baselines.md): portfolio layer, 5 bps costs, training settings, seeds 0, 1, 2 for the networks, ridge and gradient boosting fitted once per fold |
| DSR trial counts | N = 15 for the original models and 22 for the baselines, with the variances from the frozen trial log, as before |

SHA-256 of the frozen files (the 400-stock run used byte-identical copies):

| File | SHA-256 |
|---|---|
| `best_ou.json` | `ef2269b8196639cfc29d62934fb100dccd780156501246d23b42f1a6fac69784` |
| `best_mlp.json` | `196bbf1f85bcf296ec207188dabc1590451bc4fc9a122eb93a34fd7c061b6875` |
| `best_temporal_cnn.json` | `ed32b126ac3a2a06b095a23a27760225633983db1b413a6f06fdc6640166c124` |
| `best_transformer.json` | `f1b36d99f383318f71ef0bdce721fa354e82b51f4ffeda021714b5aab9737e60` |
| `best_ridge.json` | `ad7ffadd2afd6c9498f330d6da02912233471927157e9852b0c42caad9f03bd0` |
| `best_gbm.json` | `7658cbfd8b4d83d426056b66870d7db5d9418aafc7353343e4d0ff2cece6b20f` |
| `trials.csv` | `d8ccf412e31d76d47d5982a294b3a923246544071ea813b34296c7ed95deb956` |

**Code.** The code is frozen as of this commit. A later change before the run, such as a fix for a data
download that breaks, is allowed only if the sealed verdicts still regenerate exactly (the test suite
checks this), and it is listed as a deviation.

## 3. Data

- **A new snapshot, in its own folder.** The variant [`configs/variants/y2026.yaml`](../configs/variants/y2026.yaml)
  downloads 2008-01-01 to 2026-12-31 into `data/y2026/`, from the same sources (Yahoo Finance prices and
  the same S&P 500 membership file). The sealed snapshot in `data/raw/` is never touched.
- **Downloaded once, after the year ends.** `sharpee download` refuses to run before 1 January 2027 for
  this variant, because its end date has not passed yet. The download will happen in the first week of
  January 2027. If it fails or comes back incomplete, it may be repeated. The snapshot used is the first
  one whose sanity check passes, and every attempt is listed.
- **The earlier years are downloaded again too.** Yahoo revises data, and the membership file is updated
  over time, so 2008–2025 in the new snapshot may differ slightly from the sealed one. A data check
  measures this (section 6).

## 4. The fold

| Train | Validate (early stopping only) | Test |
|---|---|---|
| 2010–2023 | 2024–2025 | 2026 |

The last 30 trading days of the training and validation periods are dropped (embargo). Every model is
trained from scratch with the frozen settings. This is the same rule that produced every earlier fold:
the two years before the test year are used for validation. The validation years were the sealed holdout.
Here they are used only to decide when to stop training, and no setting is chosen on them.

## 5. Primary question and how it is read

**Rule 4 on 2026:** the paired 95% interval of Sharpe(Transformer) − Sharpe(gradient boosting) for
150 stocks, net of a flat 5 bps. The Transformer is seed-combined, with one third of capital in each
seed's book. The interval comes from the same stationary bootstrap as every earlier rule: mean block
10 days, 2,000 resamples, random seed 0.

| Outcome | Reading, worded in advance |
|---|---|
| Interval above 0 | "replicates on 2026" |
| Point estimate above 0, interval includes 0 | "same direction as 2020-2025, but not distinguishable from zero on 2026 alone" |
| Point estimate at or below 0 | "does not replicate on 2026" |

The wording is implemented in `evaluation/rules.py` (`replication`) and tested, so the reading is
mechanical.

### Power, stated before the result

One year is short. The standard error of the one-year difference was estimated with the same bootstrap,
on each of the sealed years 2020–2025:

| | 150 stocks | 400 stocks |
|---|---|---|
| Median one-year standard error | 0.86 | 0.72 |
| Minimum detectable difference (80% power, two-sided 5%) | 2.41 | 2.03 |
| Power if the true difference equals the earlier estimates | about 47–62% (for +1.62 to +1.94) | about 57–77% (for +1.53 to +1.95) |
| Chance of a point estimate at or below 0 if the true difference is the smaller earlier estimate | about 3% | about 2% |

How to read each outcome:

- **"same direction, not distinguishable from zero"** is a likely outcome even if the effect is real. It
  is not evidence against rule 4.
- **"does not replicate"** would be real evidence against it. If the effect were as large as estimated, a
  reversal would happen only about 3% of the time.
- **"replicates"** on one year would be strong support.

## 6. Secondary results (reported, no decision attached)

- **Rules 1–3 on 2026**, with the original verdict wording (`backtest --holdout`).
- **Rule 4 under realistic costs**: the spread tiers and borrow fees of [`realistic_costs.md`](realistic_costs.md),
  with the stress scenario alongside.
- **The 400-stock universe** (variant `y2026_n400`): the same steps and the same three-way reading, compared
  with the sealed 400-stock results.
- **The Transformer's year-by-year record** against gradient boosting and OU, 2020–2026.
- **2024–2026 pooled.** This is descriptive only, because 2024–2025 has already been seen, and no rule is
  attached.
- **The rest of the backtest output**: the cost sweep, the one-day delay, per-seed results and ridge.
- **Data check.** OU has no trained parameters, so it is recomputed on the new snapshot over 2020–2025 and
  compared day by day with the sealed OU returns. A daily correlation below 0.9 is flagged as a material
  data change. The flag is disclosed and changes no reading.

`sharpee --variant y2026 replication` writes all of this to `reports/y2026/replication.md`.

## 7. What will not happen

- No setting is retuned, no seed is dropped, no cost assumption changes, and no strategy is added to or
  removed from this test.
- No re-download after the results have been seen.
- No other model is part of this test. Any new model tested on 2026 needs its own pre-registration,
  committed before the 2026 data is downloaded.
- **The result is reported whatever it is.** The README and the research report add it next to the sealed
  results, which do not change. If the dashboard shows 2026, it does so whatever the outcome.

## 8. Disclosures

- **Rule 4 was chosen as the primary question after seeing 2020–2025.** That is the purpose of this test,
  not a flaw in it, and it is why the 2026 result is read as a replication rather than a discovery.
- **The author lived through 2026 and knows roughly how the markets went.** No strategy in this repository
  has been run on any 2026 data. The sealed snapshot ends on 2025-12-31 (the `end` in `configs/data.yaml`),
  and so do the processed data.
- **Retraining on a GPU is not bit-for-bit reproducible**, even with fixed seeds. The 2026 models are
  trained once and reported as they come out.
- **The new snapshot can differ from the sealed one on 2008–2025** (section 3). The data check reports by
  how much.

## 9. How it is run

From 1 January 2027, about 10 minutes of training for 150 stocks and about 40 for 400 stocks:

```
sharpee --variant y2026 reproduce        # download, sanity, holdout runs, backtests, replication report
sharpee --variant y2026_n400 reproduce   # reuses the y2026 snapshot
```

`reproduce --dry-run` lists the steps. In these variants, `reproduce` runs only the holdout steps, because
nothing is tuned.
