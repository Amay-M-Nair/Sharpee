# Sharpee

**Cost-aware deep learning for statistical arbitrage on US equities.**

[![CI](https://github.com/Amay-M-Nair/Sharpee/actions/workflows/ci.yml/badge.svg)](https://github.com/Amay-M-Nair/Sharpee/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

> **Version 1 is no longer developed** (note of 1 January 2027). Its test on 2026, which this page announces for January 2027, was never run and will not be. That year is kept for the [rebuilt version](https://github.com/Amay-M-Nair/Sharpee/tree/overhaul). Version 1 also trades at the closing price that its own signal needs, which nobody can do in practice. The rest of this page is unchanged, and the original is under the tag [`v1.0`](https://github.com/Amay-M-Nair/Sharpee/tree/v1.0).

## In 30 seconds

- **The question:** can a neural network trained to maximize profit *after trading costs* beat the classic statistical-arbitrage rule on S&P 500 stocks?
- **The honest answer:** no strategy shows a reliable edge after costs. That holds in both universes (150 and 400 stocks) and both out-of-sample periods (2020–23 and 2024–25). The rules for judging this were committed on GitHub before any result existed.
- **What held up:** training on after-cost profit beats "forecast, then trade". The Transformer beat gradient boosting in all four tests, by +1.53 to +1.95 Sharpe. Gradient boosting found more raw signal, but traded about six times as much and lost it to costs.
- **What's next:** that result is [pre-registered](docs/holdout_2026.md) for a fresh test on 2026, a year that played no part in choosing any setting. It runs in January 2027.
- **How it's built:**
  - one `sharpee` command reproduces the whole study;
  - 174 tests, including a look-ahead check;
  - CI on every push;
  - a [five-page dashboard](#interactive-dashboard) covering both universes.

## Overview

Sharpee asks whether a neural network trained end-to-end on a portfolio's **Sharpe ratio after trading costs** can beat the classic Avellaneda–Lee mean-reversion rule. It removes market and sector moves from S&P 500 stocks with rolling PCA, then trades the leftover residuals with three strategy families:

- the textbook **Ornstein–Uhlenbeck (OU)** rule;
- **neural networks** (MLP, temporal CNN, Transformer) trained on after-cost Sharpe;
- **non-neural ML** (ridge, gradient boosting) that forecast first and trade second.

Every result is out-of-sample, walk-forward and free of look-ahead. The pass/fail rules were committed before the test years were opened.

**Read more:** [research report](reports/research_report.md) · [findings, figure by figure](reports/README.md) · [interactive dashboard](#interactive-dashboard) · [pre-registered protocol](docs/phase3_protocol.md)

## Contents

- [Key results](#key-results)
- [How it works](#how-it-works)
- [Evaluation protocol](#evaluation-protocol)
- [Robustness: a 400-stock universe](#robustness-a-400-stock-universe)
- [Realistic costs: spread tiers and borrow fees](#realistic-costs-spread-tiers-and-borrow-fees)
- [Next: a pre-registered 2026 replication](#next-a-pre-registered-2026-replication)
- [How correctness is verified](#how-correctness-is-verified)
- [Interactive dashboard](#interactive-dashboard)
- [Getting started](#getting-started)
- [Repository layout](#repository-layout)
- [Roadmap](#roadmap)
- [Limitations](#limitations)
- [References](#references) · [License](#license)

## Key results

Two universes, both chosen point-in-time from the S&P 500 by liquidity each day:

- **150 stocks:** the pre-registered primary result.
- **400 stocks:** a [robustness check](#robustness-a-400-stock-universe) with the same frozen settings.

Each cell reads **150 / 400**. Net Sharpe ratios; neural models have 3 seeds combined.

| Strategy | How it trades | Gross Sharpe, 2020–23 | Net, 5 bps | Net, 10 bps | Turnover per day | Holdout 2024–25, net 5 bps |
|---|---|---|---|---|---|---|
| OU | Fixed s-score rules | 0.94 / 0.82 | +0.15 / −0.04 | −0.65 / −0.90 | 23.8% / 31.3% | −1.65 / −0.79 |
| Ridge | Forecast, then trade | 0.69 / 0.98 | −0.32 / −0.64 | −1.34 / −2.25 | 52.6% / 86.3% | −0.81 / −1.81 |
| Gradient boosting | Forecast, then trade | 0.84 / 1.05 | −1.77 / −1.14 | −4.37 / −3.33 | 100.5% / 106.5% | −2.17 / −2.78 |
| MLP | Sharpe after costs | 0.55 / 0.74 | +0.16 / +0.40 | −0.23 / +0.07 | 19.0% / 17.8% | −0.48 / −0.95 |
| Temporal CNN | Sharpe after costs | 0.34 / 0.57 | −0.12 / +0.20 | −0.58 / −0.17 | 20.8% / 19.9% | −0.78 / −1.44 |
| **Transformer** | Sharpe after costs | **0.51 / 0.70** | **+0.17 / +0.39** | **−0.16 / +0.09** | **15.6% / 16.5%** | **−0.55 / −0.83** |

**The pre-registered rules for the primary candidate, in both universes and both periods:**

| Transformer, net of 5 bps | 2020–23, 150 stocks | 2020–23, 400 stocks | 2024–25, 150 stocks | 2024–25, 400 stocks |
|---|---|---|---|---|
| Net Sharpe (95% CI) | +0.17 (−0.72 to +1.08) | +0.39 (−0.66 to +1.39) | −0.55 (−1.79 to +0.59) | −0.83 (−2.15 to +0.44) |
| Rule 1: PSR ≥ 0.95 | 0.64, fail | 0.79, fail | 0.22, fail | 0.12, fail |
| Rule 2: DSR ≥ 0.95 | 0.24, fail | 0.40, fail | 0.07, fail | 0.03, fail |
| Rule 3: minus OU, interval excludes 0 | +0.03 (−0.84 to +0.98), fail | +0.43 (−0.31 to +1.31), fail | +1.10 (−0.16 to +2.46), fail | −0.04 (−1.25 to +1.18), fail |
| Rule 4: minus gradient boosting, interval above 0 | **+1.94 (+0.82 to +3.78), pass** | **+1.53 (+0.77 to +3.08), pass** | **+1.62 (+0.26 to +2.84), pass** | **+1.95 (+0.85 to +3.30), pass** |
| Verdict | no reliable edge after costs | no reliable edge after costs | no reliable edge after costs | no reliable edge after costs |

![Net Sharpe against trading cost and execution delay](reports/figures/04_cost_and_delay.png)

**What the evidence supports**

1. **No reliable edge after costs, in either universe.** The Transformer, named the primary candidate in advance, fails rules 1–3 everywhere. At 150 stocks its PSR is 0.64 and its DSR 0.24, both against a 0.95 bar, and its edge over OU is +0.03 (95% CI −0.84 to +0.98). At 400 stocks it does a little better (PSR 0.79, edge over OU +0.43), but still well short. With four test years the design could only reliably detect a gap of about 1.3 Sharpe ([power analysis](#power-analysis-what-could-this-test-detect)), so this means "too small to see," not "proven zero."
2. **Costs in the loss work.** The same Transformer trained without costs did worse in every seed (+0.17 vs −0.08 net) and traded about 50% more. This ablation was run at 150 stocks only.
3. **The learned models are more robust.** OU has the strongest raw signal but needs cheap, immediate execution. The Transformer trades a third less at 150 stocks and half as much at 400, so it degrades about half as fast as costs rise and barely notices a one-day delay.
4. **Optimizing the objective beats forecast-then-trade.** Gradient boosting finds more raw signal than the networks (gross Sharpe 0.84 vs 0.51 at 150 stocks, 1.05 vs 0.70 at 400), then loses it by rebuilding the whole book every day. The Transformer beats it by +1.94 at 150 stocks and +1.53 at 400 on 2020–23, and by +1.62 and +1.95 on the 2024–25 holdout. That is rule 4, the one pre-registered comparison that passed, and it passed in all four cells.
5. **The networks learned a rule OU can't express:** revert moderate residual moves, follow extreme ones, which are often news-driven. Ridge and gradient boosting learned it too, so the pattern is in the data.
6. **The signal broke down in 2024–25.** Every strategy lost after costs in both universes. At 150 stocks OU and the networks lost even before costs, and the learned models lost far less than OU. At 400 stocks they lost about as much as OU, so that advantage did not replicate.
7. **Realistic costs change the numbers, not the verdict.** With per-stock spreads by liquidity and borrow fees on every short, the 150 most liquid names turn out cheaper than a flat 5 bps and the 400-stock names dearer. No strategy shows a reliable edge in either universe, and with costs doubled nothing stays positive ([details](#realistic-costs-spread-tiers-and-borrow-fees)).

All portfolios are factor-hedged, with market beta of about 0.1 or less.

## How it works

```mermaid
flowchart TD
    A["S&P 500 membership + Yahoo prices"] --> B["Daily point-in-time eligibility: N most liquid"]
    B --> C["Rolling PCA: residual returns"]
    C --> D1["OU: fixed s-score rules"]
    C --> D2["MLP / temporal CNN / Transformer: trained on Sharpe after costs"]
    C --> D3["Ridge / gradient boosting: forecast next-day payoff"]
    D1 --> E["Portfolio layer: cap each bet, then hedge (x = Φᵀw)"]
    D2 --> E
    D3 --> E
    E --> F["Backtest: next-day returns minus costs"]
```

1. **Remove what the market and sectors did.** Five PCA factors are refit monthly on the trailing year. Each stock's return splits into a factor part and a residual `ε = ΦR`, where `Φ = I − BQᵀ` uses only data before the decision date.
2. **Bet that residuals snap back.** Each strategy reads a stock's last 30 days of cumulative residual:
   - **OU** fits an AR(1) and trades the s-score with the published Avellaneda–Lee thresholds.
   - **The networks** output a score per stock. That score flows through the portfolio layer and cost model into a loss equal to minus the portfolio's after-cost Sharpe, so heavy trading is penalized directly.
   - **Ridge and gradient boosting** predict each stock's next-day residual payoff and trade the forecasts.
3. **Hold hedged positions.** A shared layer turns residual bets into stock weights `x = Φᵀw`, so each bet is long the stock and short its factor exposure. Each bet is capped at 2% *before* hedging, so the cap can't break the hedge. Gross exposure is at most 1.
4. **Charge costs.** Weights set at the close of day *t* earn the *t → t+1* return. Costs are charged per unit of traded notional: 5 bps by default, with 0–20 bps and a one-day execution delay as sensitivity checks.

| Component | Details |
|---|---|
| **Universe** | Historical S&P 500 membership (884 tickers, 2008–2025), not today's constituents. A stock is eligible on a day if it's an index member, has 312 days of history and a price above $5, and ranks in the top N by 20-day median dollar volume. Delisted names are kept. |
| **Models** | An MLP, a temporal CNN with dilated 1-D convolutions, and a compact Transformer whose encoder blocks come from my own transformer-from-scratch project. Each training example is a block of 64 consecutive days × all stocks. |
| **Tuning** | A small grid on the first fold only (2010–2017 train, 2018–2019 validation): 15 configurations, plus 7 for the later baselines. Every configuration is logged, and the Deflated Sharpe Ratio uses that count. |

On the 2018–19 validation years, the Transformer matched OU's gross Sharpe (0.82 vs 0.81) with a third less turnover, which turned OU's −0.35 net into +0.21. The sealed test years showed how much of that was selection: see [Phase 2 in the findings](reports/README.md#phase-2-neural-models-on-walk-forward-fold-1).

## Evaluation protocol

- **Walk-forward:** an expanding training window, 2-year validation, and a yearly test from 2020 to 2023, with 30-day embargoes at every boundary. Each neural model is retrained every year with 3 seeds and frozen settings.
- **Pre-registration:** the primary candidate, metric and rules were committed in [`docs/phase3_protocol.md`](docs/phase3_protocol.md) before any test-year result existed. Later additions each have their own document, committed before they ran: the [non-neural baselines](docs/phase3_amendment_baselines.md) and the [400-stock check](docs/robustness_universe_400.md).
- **Significance:**
  - the Probabilistic Sharpe Ratio (PSR);
  - the Deflated Sharpe Ratio (DSR), adjusted for every configuration tried;
  - stationary-bootstrap confidence intervals, including paired intervals on Sharpe differences.
- **One-shot holdout:** 2024–2025 was run once, after everything else was frozen and committed.

| Pre-registered rule for the Transformer, 2020–2023 | Result | Needed | Outcome |
|---|---|---|---|
| 1. Edge after costs (PSR) | 0.64 | ≥ 0.95 | fail |
| 2. Survives 15 configurations tried (DSR) | 0.24 | ≥ 0.95 | fail |
| 3. Beats OU (paired bootstrap) | +0.03, 95% CI −0.84 to +0.98 | interval excludes 0 | fail |
| 4. Beats gradient boosting (amendment) | +1.94, 95% CI +0.82 to +3.78 | interval excludes 0 | **pass** |

### Power analysis: what could this test detect?

"Not significant" only means something once you know how big an effect the test could have found. The minimum detectable effect (MDE) is the smallest true effect the test catches 80% of the time. It's computed from stationary-bootstrap standard errors, so it accounts for fat tails, serial correlation and the correlation between strategies ([`sharpee power`](src/sharpee/commands/power.py)).

| 2020–2023, net 5 bps | Observed, 150 stocks | Observed, 400 stocks | MDE at 80% power | Years to detect the observed effect |
|---|---|---|---|---|
| Transformer Sharpe vs 0 | +0.17 | +0.39 | 1.16–1.25 | ~180 (150 stocks), ~40 (400) |
| Transformer minus OU | +0.03 | +0.43 | 1.16–1.31 | ~10,000 (150), ~29 (400) |
| Transformer minus gradient boosting | +1.94 | +1.53 | 1.74–2.19 | ~5 |
| Transformer minus MLP | +0.02 | −0.01 | 0.28–0.49 | thousands |

- **With four test years, this design can only reliably detect a Sharpe of about 1.2 against zero, or a gap of about 1.2–1.3 against OU.** The realistic edges of stat-arb strategies after costs are well below that, so the failed rules say "too small to see," not "no edge." That's why the verdict is worded "no *reliable* edge."
- **More years can't fix this.** Even the larger 400-stock gap over OU would need about 29 years to detect. The Sharpe ratio's standard error shrinks only with the square root of the sample length.
- **The networks can be compared with each other far more precisely.** Their daily returns are 95–98% correlated, so the paired MDE falls to about 0.3–0.5. Yet the Transformer and MLP still come out indistinguishable.
- **The gradient-boosting comparison was the only one big enough.** That's why rule 4 is the one rule that passed. A gap can reach significance at about 2 standard errors, slightly below the MDE of 2.8.

The years needed assume the observed effect is the true one, which is itself uncertain. Full tables, including the 2024–25 holdout (MDE about 1.6–1.9 over two years): [150 stocks](reports/phase3/power.md) · [400 stocks](reports/n400/phase3/power.md).

## Robustness: a 400-stock universe

The same study was rerun on the 400 most liquid stocks each day. They were chosen point-in-time with the same filters, with delisted names kept. Every hyperparameter stayed frozen from the 150-stock tuning; only the networks were retrained.

| Net Sharpe | 150 stocks, 5 bps | **400 stocks, 5 bps** | 150 stocks, 10 bps | **400 stocks, 10 bps** | 400 stocks, 2024–25, 5 bps |
|---|---|---|---|---|---|
| OU | +0.15 | **−0.04** | −0.65 | **−0.90** | −0.79 |
| Ridge | −0.32 | **−0.64** | −1.34 | **−2.25** | −1.81 |
| Gradient boosting | −1.77 | **−1.14** | −4.37 | **−3.33** | −2.78 |
| MLP | +0.16 | **+0.40** | −0.23 | **+0.07** | −0.95 |
| Temporal CNN | −0.12 | **+0.20** | −0.58 | **−0.17** | −1.44 |
| **Transformer** | +0.17 | **+0.39** | −0.16 | **+0.09** | −0.83 |

2020–2023 unless marked.

- **The verdict holds.** The Transformer has PSR 0.79 and DSR 0.40, and its edge over OU is +0.43 (95% CI −0.31 to +1.31). Rules 1–3 fail; rule 4 passes again, at +1.53 (95% CI +0.77 to +3.08).
- **The wider universe helps only the low-turnover models.** Gross Sharpe rises for every learned model (Transformer 0.51 → 0.70), while OU's falls (0.94 → 0.82). Only the networks, trading 17–20% of the book a day, keep the gain after costs.
- **The holdout advantage did not replicate.** In 2024–25 the networks lost about as much as OU.
- **Flat costs flatter this universe.** A flat 5 bps understates the cost of stocks ranked 150–400 by liquidity. Under [realistic per-stock costs](#realistic-costs-spread-tiers-and-borrow-fees), the 400-stock book pays 6.3 bps per unit traded on average, and the Transformer's net Sharpe falls from +0.39 to +0.28.

Results are in [`reports/n400/phase3/`](reports/n400/phase3/).

## Realistic costs: spread tiers and borrow fees

A flat 5 bps charges the same to trade Apple as a stock a hundred times less liquid, and it ignores that every short position, including the short legs of the factor hedges, has to be borrowed. This check makes both costs per stock. It was [pre-registered](docs/realistic_costs.md) before any result existed and is evaluation only: every strategy is rescored from its saved scores, and nothing is retrained or retuned.

**How the costs are set**

- **Spread by liquidity tier.** Each day, every S&P 500 member is ranked by its trailing 20-day median dollar volume, the same point-in-time quantity the universe filter uses, so there is no look-ahead. The rank sets the cost per unit traded:

  | Liquidity rank among index members | 1–100 | 101–200 | 201–300 | 301 and below |
  |---|---|---|---|---|
  | Cost per unit traded | 3 bps | 5 bps | 7 bps | 10 bps |

  A trade costs `Σ cᵢ |Δxᵢ|`, so costs stay linear in what is traded. The tiers are assumptions in line with published effective spreads plus fees for US large and mid caps, not estimates from quote data, which is why a stress case is reported too.
- **Borrow fees.** Each day, every short position pays `rate / 252 × Σ max(−xᵢ, 0)`: 0.5% a year in the realistic case, typical for easy-to-borrow S&P 500 names.
- **Stress case:** every spread tier doubled and borrow at 2% a year.

**Results.** Net Sharpe on the 2020–2023 test years, seeds combined:

| Strategy | 150 stocks: flat 5 bps | 150: **realistic** | 150: stress | 400 stocks: flat 5 bps | 400: **realistic** | 400: stress |
|---|---|---|---|---|---|---|
| OU | +0.15 | **+0.31** | −0.43 | −0.04 | **−0.32** | −1.57 |
| Ridge | −0.32 | **−0.10** | −0.96 | −0.64 | **−1.09** | −3.24 |
| Gradient boosting | −1.77 | **−1.13** | −3.19 | −1.14 | **−1.73** | −4.60 |
| MLP | +0.16 | **+0.22** | −0.19 | +0.40 | **+0.28** | −0.25 |
| Temporal CNN | −0.12 | **−0.05** | −0.52 | +0.20 | **+0.06** | −0.52 |
| **Transformer** | +0.17 | **+0.22** | −0.14 | +0.39 | **+0.28** | −0.21 |
| *Average spread paid per unit traded* | *5.0 bps* | *3.7 bps* | *7.4 bps* | *5.0 bps* | *6.3 bps* | *12.6 bps* |

- **The verdict holds everywhere: no reliable edge after costs,** in both universes and both periods. The Transformer's PSR is 0.67 at 150 stocks and 0.72 at 400.
- **Liquidity is what matters.** The 150 most liquid names are cheaper than a flat 5 bps, so every strategy improves there, and OU, which trades more, overtakes the Transformer (+0.31 vs +0.22, a gap well inside the noise). The extra 250 names are dearer, so in the 400-stock run every strategy falls, the high-turnover ones most. That run's apparent advantage for the networks shrinks, though they stay the only strategies above zero.
- **Borrow fees are small and even-handed.** Every book is about half short, so 0.5% a year costs each strategy about 0.2–0.25% of return a year, far less than spreads. Even the 2% stress rate costs about 1% a year.
- **With costs doubled, nothing survives.** In the stress case every strategy is negative in both universes.
- **The learned models still handle execution better.** Under realistic costs and a one-day delay, the Transformer stays near zero (+0.02 at 150, +0.12 at 400) while OU falls to −0.28 and −0.69.
- **Rule 4 (Transformer beats gradient boosting) holds in three of four cases.** It fails on the 150-stock holdout (+0.79, 95% CI −0.56 to +2.00): cheaper costs on liquid names help the high-turnover baseline most.

The dashboard's **Costs** switch shows the realistic model with an adjustable spread multiplier and borrow rate; every number stays exact because both costs are linear. Results are in [`reports/phase3/realistic/`](reports/phase3/realistic/) and [`reports/n400/phase3/realistic/`](reports/n400/phase3/realistic/).

## Next: a pre-registered 2026 replication

One finding held up everywhere: the Transformer beat gradient boosting after costs (rule 4) on 2020–2023 and on 2024–25, for both universes, and it was ahead in all 12 single years. 2026 is the first year that did not exist when any setting was chosen, so it is a clean test of whether that result replicates.

The [pre-registration](docs/holdout_2026.md) was committed in December 2026, before the year closed and before any 2026 price was downloaded. It fixes the following in advance:

- **The question:** rule 4 on 2026, 150 stocks, net of 5 bps.
- **The wording of each outcome:** "replicates", "same direction, but not distinguishable from zero on 2026 alone", or "does not replicate".
- **The power:** one year gives roughly a 50–60% chance of a significant result even if the effect is as large as before. A reversal would be real evidence against it, since that would happen only about 3% of the time.

How it is kept honest:

- The settings are committed in [`configs/frozen/`](configs/frozen/) with checksums, and every command stops if they change.
- The variant downloads its own snapshot into `data/y2026/`, so the sealed results cannot move.
- `sharpee download` refuses to fetch a year that has not ended.
- Tuning commands refuse to run in this variant.

It runs in January 2027 with `sharpee --variant y2026 reproduce` (and `y2026_n400`), and the result is reported whatever it is.

## How correctness is verified

- **Look-ahead test:** scramble every price after a cutoff date, rebuild the whole pipeline, and assert that every residual, signal, weight and model score on or before the cutoff is unchanged.
- **Synthetic sanity check:** with planted mean reversion, OU and all three networks must win (net Sharpe +19 to +22). With random-walk residuals, none may earn anything.
- **174 tests:**
  - hand-worked P&L, cost, spread-tier, borrow-fee and timing examples;
  - the residual identity `wᵀ(ΦR) = (Φᵀw)ᵀR`;
  - eligibility rules and factor-neutral capping;
  - the loss and its gradients;
  - PSR, DSR, bootstrap intervals and power calculations against hand-computed values;
  - the pre-registered rules at their boundaries, and every committed verdict regenerated exactly from its inputs;
  - every config checked against its schema, so a mistyped setting fails at load time;
  - the dashboard's numbers against the official results.

**What the checks caught.** Each fix has a regression test, and affected runs were excluded from the trial log.

1. **NaN training blocks.** A rare 1-day block had an undefined Sharpe ratio, which silently poisoned the weights.
2. **A cap that broke the hedge.** Capping stock weights after hedging let the MLP become 80–90% correlated with the S&P 500, so its apparent edge was really the bull market.
3. **A collapsed model.** Without score centering, a constant output acted as an equal-weight bet, and every network collapsed onto it.

## Interactive dashboard

A dark-themed Streamlit app shows **both universes**. It opens on the 150-stock primary run, and a **Universe** switch moves to the 400-stock run. A control strip also switches between the 2020–2023 test years and the 2024–2025 holdout, and sets the cost model for every page: a **flat** cost per unit traded, or **realistic** costs with a spread-tier multiplier and a borrow rate. Every cost is linear, so all numbers are recomputed exactly.

- **Overview:** the pre-registered verdict (and the realistic-cost verdict), headline numbers and confidence intervals.
- **Strategies:** equity, drawdown, Sharpe against cost (or spread multiplier) and by year, and a one-day delay toggle.
- **Risk:** rolling beta, net exposure and turnover.
- **Signal:** any stock's s-score with OU's trades and each network's scores, plus the learned rule and the Transformer's attention.
- **Integrity:** the protocol, every configuration tried, the power analysis, and the bugs the checks caught.

It reads only small result files, with no models or price data:

```bash
pip install -r app/requirements.txt
streamlit run app/dashboard.py
```

To host it for free, deploy the repository on [Streamlit Community Cloud](https://share.streamlit.io) with `app/dashboard.py` as the entry point.

## Getting started

Python 3.11+, in a fresh virtual environment. A CUDA GPU is optional; a 4 GB card is enough.

```bash
python -m venv .venv                                    # isolated: no --system-site-packages
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # or .../whl/cpu
pip install -r requirements.txt                         # the exact versions the results were produced with
pip install -e . --no-deps
pytest                                                  # 174 tests
ruff check .                                            # lint
```

`requirements.txt` pins every package, so a rerun uses the same library versions as the published results. To install the newest compatible versions instead, use `pip install -e ".[app,notebooks,dev]"`; the extras are optional (`app` for the dashboard, `notebooks` for Jupyter, `dev` for tests and lint). CI runs the lint and the tests on every push.

Reproduce the study with the `sharpee` command:

```bash
sharpee reproduce --dry-run                             # list every step, and which are skipped
sharpee reproduce                                       # run them in order; --from N resumes at step N
```

`reproduce` reuses the latest raw data snapshot (`--fresh-data` downloads again) and never re-runs tuning whose settings are frozen (`runs/best_<model>.json`), so the trial log behind the Deflated Sharpe Ratio never gains duplicates. Each step can also be run on its own:

```bash
sharpee download                                        # membership + Yahoo prices -> data/ (about 10 min)
sharpee sanity                                          # pipeline check on synthetic markets
sharpee baseline --tune                                 # OU threshold on Fold 1
sharpee train --model transformer --tune                # also mlp, temporal_cnn; --resume skips logged configs
sharpee tabular --model gbm --tune --walk-forward       # also ridge
sharpee walk-forward --model transformer                # yearly retraining, 2020-2023 (--no-cost for the ablation)
sharpee backtest                                        # results, significance tests and the verdict
sharpee backtest --costs realistic                      # the same under spread tiers and borrow fees
sharpee power                                           # minimum detectable effects
sharpee export-dashboard                                # small files for the dashboard
```

Add `--holdout` to `walk-forward`, `tabular --walk-forward`, `baseline` and `backtest` (with or without `--costs realistic`) for the 2024–25 run. `sharpee <command> --help` lists every option.

For the 400-stock run, put `--variant n400` before the command (or set `SHARPEE_VARIANT=n400`). Every step then reads and writes `runs/n400/` and `reports/n400/`, using the frozen settings copied there.

The 2026 replication runs from January 2027 with `sharpee --variant y2026 reproduce` (150 stocks) and `sharpee --variant y2026_n400 reproduce` (400 stocks). These variants read the committed settings in `configs/frozen/`, run only the holdout steps, and finish with `sharpee replication`, which writes `reports/y2026/replication.md`. See [docs/holdout_2026.md](docs/holdout_2026.md).

The old `python scripts/<name>.py` commands, which the pre-registered documents and notebooks cite, still work and call the same code.

The notebooks run top to bottom, e.g. `python -m nbconvert --to notebook --execute --inplace notebooks/04_results.ipynb`.

## Repository layout

```
.github/          CI: lint and tests on every push
app/              Streamlit dashboard: entry point, shared ui, one module per page in views/, data layer
configs/          data, experiment and model settings (YAML, checked against config_schema.py); variants/;
                  frozen/ holds the sealed run's settings and trial log, with checksums
docs/             project plan, pre-registered protocol, baseline amendment, 400-stock and realistic-cost checks,
                  2026 replication
src/sharpee/
  cli.py          the `sharpee` command; commands/ holds each step's code
  data/           universe, download, cleaning and eligibility, synthetic markets
  features/       returns, rolling PCA residuals, diagnostics
  strategies/     OU s-score baseline
  portfolio/      shared weight construction and exposure diagnostics
  backtest/       accounting, flat and per-stock costs, borrow fees, backtest engine
  models/         MLP, temporal CNN, Transformer
  training/       day-block dataset, Sharpe-after-costs loss, training loop, trial log, ridge and gradient boosting
  evaluation/     metrics, walk-forward folds, significance tests, strategy books, the pre-registered rules
notebooks/        01 data, 02 residuals, 03 training, 04 results (outputs saved)
scripts/          the original per-step scripts, now thin wrappers around `sharpee`
tests/            174 tests, including the look-ahead test
reports/          research report, findings write-up, figures, results and dashboard/ data; n400/ the same for 400 stocks
```

## Roadmap

**Done**

- [x] Data pipeline, point-in-time universe, PCA residuals, OU baseline, cost-aware backtester
- [x] MLP, temporal CNN and Transformer trained on Sharpe after costs; first-fold tuning with every configuration logged
- [x] Pre-registered walk-forward test, significance tests, cost and delay sensitivity, costs-in-loss ablation, one-shot holdout
- [x] Ridge and gradient-boosting baselines (pre-registered amendment)
- [x] 400-stock robustness check
- [x] [Power analysis](#power-analysis-what-could-this-test-detect): the smallest Sharpe and Sharpe difference the design can detect
- [x] [Realistic costs](#realistic-costs-spread-tiers-and-borrow-fees): per-stock spread tiers and borrow fees, at evaluation
- [x] Interactive dashboard and research report

**Next**

- [ ] **2026 replication** ([pre-registered](docs/holdout_2026.md)): rule 4 on a year that did not exist when the settings were chosen; runs in January 2027.
- [ ] **Live paper trading.** A daily GitHub Actions job runs the frozen models after the close and records an out-of-sample track record, with MLflow experiment tracking.

**Future work**

- **More realistic costs:**
  - spreads estimated per stock from daily highs and lows (Corwin–Schultz) instead of liquidity tiers, and hard-to-borrow rates for individual names;
  - square-root market impact, cost ≈ k · σ · √(trade / ADV), for $10M and $100M books;
  - execution at the next open;
  - training on the per-stock spread cost, which stays differentiable. Impact would then apply at evaluation only, since it is not linear and the dashboard's exact cost controls cover linear costs only.
- **More statistical power:**
  - 10–20 seeds per model, which cuts training noise but not test-period noise;
  - a broader universe once costs are realistic;
  - more history, backward where the data allows and forward (2026 is pre-registered; later years can follow the same way).

  Shrinking the difference intervals from about ±0.9 to ±0.3 would need roughly ten times more data, so more years alone cannot settle the question.
- **Richer inputs:** volume, volatility, earnings dates and news, plus attention across stocks rather than only across days.
- **Survivorship-free data** such as CRSP.

## Limitations

- **Survivorship bias remains.** Yahoo has no prices for 250 of the 884 historical members, mostly delisted or acquired companies. Coverage rises from 67% of members in 2008 to 98% in 2025, so results are likely biased upward.
- **Simplified execution.**
  - Trades happen at the close.
  - Costs are linear: a flat rate in the primary results, and liquidity-tier spreads plus a uniform borrow fee in the realistic check. There is no market impact, and the tiers are assumptions rather than quote-based estimates.
  - Weights don't drift between daily rebalances.

  The models were trained on the flat 5 bps, so the realistic check shows how they fare under costs they were not optimized for.
- **Simplified relative to Avellaneda–Lee.** PCA is refit monthly rather than daily, and the s-score has no drift adjustment.
- **Short samples.** With four test years, Sharpe ratios within about one point of each other can't be told apart.
- **Few seeds.** With 3 seeds per model, one failed seed in one year moves the combined result noticeably.
- **Reused tickers.** A few delisted symbols now belong to unrelated securities on Yahoo. The price and liquidity filters keep them out ([notebook 01](notebooks/01_data_exploration.ipynb) shows the check).

## References

- Avellaneda & Lee (2010), *Statistical Arbitrage in the U.S. Equities Market*
- Guijarro-Ordonez, Pelger & Zanotti (2021), *Deep Learning Statistical Arbitrage* ([arXiv:2106.04028](https://arxiv.org/abs/2106.04028))
- Bailey & López de Prado (2012, 2014), *The Sharpe Ratio Efficient Frontier* and *The Deflated Sharpe Ratio*
- Politis & Romano (1994), *The Stationary Bootstrap*

## License

Released under the [MIT License](LICENSE). This is a research and educational project, not investment advice.
