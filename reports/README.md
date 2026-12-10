# Findings: the evidence behind Sharpee's design

Each figure below comes from the notebooks ([01 data exploration](../notebooks/01_data_exploration.ipynb), [02 residual analysis](../notebooks/02_residual_analysis.ipynb), [03 model training](../notebooks/03_train_models.ipynb), [04 results](../notebooks/04_results.ipynb)) or from `sharpee baseline`, and rerunning them regenerates it. Every section covers what the data shows and which design decision it justifies. Sections 1-10 are Phase 1 (data and baseline), sections 11-14 are Phase 2 (neural models), sections 15-20 are Phase 3 (the sealed test years and the holdout), section 21 is the amendment that adds non-neural baselines, sections 22-24 are the robustness checks (a 400-stock universe, a power analysis and realistic costs), and section 25 is the pre-registered 2026 replication.

---

## 1. The data is incomplete in the past, so the universe must be point-in-time

![Membership coverage](figures/01_membership_coverage.png)

**What it shows.** The S&P 500 always has about 500 members. Yahoo has prices for only 67% of 2008's members, rising to 98% by 2025. The missing companies are the ones that later left the index: delisted, acquired or merged.

**Design decision.** Membership comes from a historical list, and eligibility is decided day by day. A full-period history filter would quietly remove every company that later disappeared. The remaining gap can't be fixed with free data, so it's disclosed as survivorship bias that likely flatters results.

---

## 2. A fixed-size, liquid universe after a warm-up period

![Eligible universe](figures/01_eligible_universe.png)

**What it shows.** Once the 312-day history requirement is met (March 2009), 300–500 stocks pass the membership, history and price rules each day. The 150 most liquid of them form the universe.

**Design decision.** 2008–2009 is used only as warm-up for the PCA and OU windows, so no trading or training happens before 2010. The universe has a constant size, which keeps every model's input the same shape. Ranking by liquidity keeps strategies in stocks they could actually trade, and it also screens out reused tickers whose Yahoo prices belong to unrelated securities (checked in notebook 01).

---

## 3. Returns are heavily fat-tailed

![Return tails](figures/01_return_tails.png)

**What it shows.** Excess kurtosis is about 20. Days beyond 4 standard deviations are about 100 times more common than a normal distribution predicts.

**Design decision.** Sharpe ratios computed on fat-tailed returns are less reliable than they look. That's why Phase 3 uses the **Probabilistic and Deflated Sharpe Ratios**, which adjust for skewness and kurtosis. It's also why a 2% single-name cap stops any one stock's jump from dominating the portfolio.

---

## 4. Markets change regime

![Market regimes](figures/01_market_regimes.png)

**What it shows.** Volatility spikes in 2008, 2011, 2020, 2022 and 2025, with long calm stretches in between.

**Design decision.** One backtest number can hide regime dependence, so the models are evaluated with **walk-forward retraining, one test year at a time**, and results are reported per year. 2024–2025 stays an untouched holdout.

---

## 5. Common factors explain about half of all movement

![Factor variance](figures/02_factor_variance.png)

**What it shows.** The first PCA factor (roughly "the market") explains about 37% of the variance on average, and the top 5 factors about 52%. Both rise in crises, when stocks move together, and fall in calm markets.

**Design decision.** Strategies trade **residuals**: what is left after removing these factors. Because the factor structure drifts, PCA is **refit every month** using only past data. Each position is held as stock weights `x = Φᵀw`, meaning long the stock and short its factor hedge, so the portfolio stays close to factor-neutral (beta 0.04 in the baseline).

---

## 6. The core evidence: residuals mean-revert, weakly but consistently

![Residual autocorrelation](figures/02_residual_autocorrelation.png)

**What it shows.** Raw-return autocorrelations swing between positive and negative from lag to lag. That pattern is market-wide noise, and it disappears once the factors are removed. Residual autocorrelation is small (about −0.01) but **negative at every lag from 1 to 10 days**.

**Why this is the basis of the strategy.** A stock that drifted away from its factor-implied path tends to drift back. The effect on any single day is tiny, but it accumulates over one to two weeks. That's the signal both the OU baseline and the neural models trade. Removing factors also cut the average correlation with the market from about 0.6 to 0.02–0.06.

---

## 7. How fast reversion happens sets the windows

![OU half-life](figures/02_ou_half_life.png)

**What it shows.** OU fits on 60-day cumulative residuals revert in most cases, with a median half-life of 8.6 trading days. 83% of reverting fits are faster than 21 days.

**Design decision.** A 60-day window is long enough to estimate a reversion that takes 1–2 weeks. The baseline only trades half-lives under about 21 days (κ > 252/30). The neural models read the last 30 days, a few half-lives of history.

---

## 8. What the OU rules actually do

![s-score example](figures/02_sscore_example.png)

**What it shows.** Starbucks' s-score in 2021 and the baseline's positions. It goes long the residual when the s-score falls below −1.25 and exits above −0.5. It goes short above +1.25 and exits below +0.75. That's 24 position changes in one year for one stock.

**Design decision.** This is a transparent, rule-based benchmark that the neural models must beat. It also shows how often the strategy trades, which leads to the next point.

---

## 9. Trading costs come from two sources

![Universe churn](figures/02_universe_churn.png)

**What it shows.** About 9% of the universe is replaced at each monthly refit, and positions in names that leave are closed. On top of that, the signal itself needs frequent rebalancing.

**Design decision.** Turnover is computed in ticker space, so a stock that changes universe slot isn't counted as a trade. Costs are charged on every unit traded, and the neural models are trained on returns **after** costs.

---

## 10. The result that defines Phase 2

![OU baseline equity](figures/ou_equity_test.png)

| OU baseline, 2020–2023 | Sharpe | Annual return | Turnover per day |
|---|---|---|---|
| Before costs | 0.94 | 3.6% | 24% |
| After 5 bps | 0.15 | 0.6% | 24% |
| After 10 bps | −0.65 | −2.4% | 24% |
| Before costs, 1-day delay | 0.36 | 1.3% | 24% |

**What it shows.** The mean-reversion signal makes money before costs. Trading 24% of the book every day, 5 bps costs take most of the gross return and 10 bps take all of it. The edge also fades quickly: most of it is gone if trades are delayed by one day.

**What comes next.** Phase 2 trains MLP, temporal CNN and Transformer models whose loss is the portfolio's **Sharpe ratio after costs**, using the same portfolio construction and backtester. The question is whether a model optimized this way can keep the signal while trading less.

---

# Phase 2: neural models on walk-forward Fold 1

All Phase 2 numbers use Fold 1 only: training on 2010-2017 and validation on 2018-2019, with a 30-day embargo before each. The 2020-2023 test years stay sealed until Phase 3. Validation days were used to pick configurations and stopping epochs, so these numbers are optimistic for every strategy, and one Sharpe estimate over 473 days has a standard error of about 0.7.

---

## 11. Every configuration tried is on the record

![Tuning trials](figures/03_tuning_trials.png)

**What it shows.** A small grid per strategy: 3 OU entry thresholds, and 4 configurations each for the MLP, temporal CNN and Transformer (model size and learning rate). That's 15 in total, each logged to the trial log with its daily validation returns.

**Design decision.** The more configurations you try, the better the best one looks by luck alone. Phase 3's **Deflated Sharpe Ratio** raises the bar using exactly this count and the spread of these Sharpes. Runs from the two bugs found during Phase 2 are archived and excluded, because they came from a different, broken pipeline.

---

## 12. Training is stable once the pipeline is right

![Training curves](figures/03_training_curves.png)

**What it shows.** Each model's selected configuration is retrained with seeds 0, 1 and 2. Validation Sharpe climbs from negative values at initialization and levels off. The Transformer is the most consistent: all three seeds settle at +0.20 to +0.23. The MLP lands near zero, and the CNN depends most on the seed (-0.23 to +0.06).

**Design decision.** Results are always reported as a mean and spread over seeds, never a single run, so that a lucky initialization can't pass for a better model.

---

## 13. Same signal, less trading

![Validation comparison](figures/03_validation_comparison.png)

![Cost sensitivity](figures/03_cost_sensitivity.png)

| Validation 2018-2019, 5 bps | Gross Sharpe | Net Sharpe (seed mean ± sd) | Turnover per day | Break-even cost | Beta |
|---|---|---|---|---|---|
| OU | 0.81 | -0.35 | 23.7% | ~3.5 bps | 0.00 |
| MLP | 0.76 | +0.05 ± 0.05 | 18.1% | ~5 bps | 0.00 |
| Temporal CNN | 0.62 | -0.06 ± 0.15 | 17.4% | ~4.5 bps | -0.01 |
| **Transformer** | **0.82** | **+0.21 ± 0.02** | **15.5%** | **~7 bps** | 0.00 |

**What it shows.** All four strategies earn a similar gross Sharpe, so the networks didn't find a stronger signal than OU. What changed is **how much they trade**. The Transformer keeps OU's gross edge with about a third less turnover, and at 5 bps that is the difference between losing money (-0.35) and making it (+0.21). Every network breaks even at a higher cost than OU, and every book is market-neutral.

**Design decision.** This is the case for putting **costs inside the training loss**: the models learned to trade less where trading doesn't pay. Phase 3 tests it directly with an ablation that trains the same models without costs in the loss.

---

## 14. What the networks learned: revert small moves, follow big ones

![Score vs s-score](figures/03_score_vs_sscore.png)

**What it shows.** Each validation stock-day is bucketed by its OU s-score (how stretched the cumulative residual is), and the networks' standardized scores are averaged per bucket. All three networks, trained independently, learned the same shape:

- **Moderate stretches (|s| below about 2): reversion**, like OU. They buy residuals that fell and sell ones that rose (rank correlation with the s-score about -0.45).
- **Extreme stretches: continuation**, strongest after large up-moves.

**Why it matters.** Large residual moves are often news, such as earnings or guidance, rather than liquidity noise, and news-driven moves tend to keep drifting instead of reverting. OU shorts every s > 1.25 regardless, so it trades against exactly those moves. The networks found a nonlinear rule that the classic model can't express, without being told to look for one.

---

# Phase 3: the sealed test years, 2020-2023

The rules were fixed in [`docs/phase3_protocol.md`](../docs/phase3_protocol.md) and pushed before any of these results existed. Each neural model was retrained every year with the frozen Fold 1 settings, using seeds 0, 1 and 2, and each model's seeds are combined with one third of capital in each seed's book. All numbers are net of 5 bps unless stated otherwise.

---

## 15. The verdict: no reliable edge after costs

![Sharpe intervals](figures/04_sharpe_intervals.png)

| Pre-registered rule for the Transformer | Result | Needed | Outcome |
|---|---|---|---|
| 1. Edge after costs: PSR | 0.64 | ≥ 0.95 | fail |
| 2. Survives 15 configurations: DSR | 0.24 | ≥ 0.95 | fail |
| 3. Beats OU: paired Sharpe difference | +0.03 (95% CI −0.84 to +0.98) | interval excludes 0 | fail |

| Strategy | Net Sharpe (95% CI) | Gross Sharpe | Turnover per day | Beta |
|---|---|---|---|---|
| OU | +0.15 (−0.98 to +1.22) | 0.94 | 23.8% | 0.05 |
| MLP | +0.16 (−0.79 to +1.01) | 0.55 | 19.0% | 0.08 |
| Temporal CNN | −0.12 (−1.10 to +0.71) | 0.34 | 20.8% | 0.06 |
| **Transformer** | **+0.17 (−0.72 to +1.08)** | 0.51 | **15.6%** | 0.07 |

**What it shows.** The Transformer earned slightly more than OU after costs, but the intervals are about 1.8 Sharpe points wide: with four years of daily data, Sharpe ratios this close can't be told apart. Under the wording fixed in advance, the verdict is "no reliable edge after costs".

**Why this is still a useful result.** It is the honest answer to the project's question on this data, it was decided by rules committed before the test, and the sections below show where the models genuinely differ.

---

## 16. How the four years unfolded

![Test equity](figures/04_test_equity.png)

![Sharpe by year](figures/04_sharpe_by_year.png)

**What it shows.** Every strategy fell in the March 2020 crash. OU recovered fastest and had its best year in 2020 (Sharpe 1.23) but its worst in 2022 (−1.26). The Transformer led from mid-2021 to late 2022 (Sharpe 0.96 in 2021) and lost in 2023 (−1.52).

**Why 2023 went wrong.** Seed 0's 2023 model never improved on its starting point during training (best validation Sharpe −1.43 at epoch 0) and lost heavily (2023 Sharpe −3.44); the other two seeds earned +0.33 and +0.37 that year. The protocol keeps every seed, so this stays in the result. A rule like "don't trade a model whose validation Sharpe is negative" would be a sensible safeguard for future work, but adding it now would mean fitting to the test years.

---

## 17. The learned models are much more robust to costs and delays

![Cost and delay](figures/04_cost_and_delay.png)

| Net Sharpe | 0 bps | 5 bps | 10 bps | 20 bps | 5 bps, one day late |
|---|---|---|---|---|---|
| OU | **0.94** | 0.15 | −0.65 | −2.24 | −0.44 |
| MLP | 0.55 | 0.16 | −0.23 | −1.01 | −0.02 |
| Temporal CNN | 0.34 | −0.12 | −0.58 | −1.50 | −0.25 |
| Transformer | 0.51 | **0.17** | **−0.16** | **−0.83** | **−0.03** |

**What it shows.** OU has the strongest raw signal, but it depends on trading cheaply and immediately: every extra 5 bps costs it about 0.8 Sharpe points, and a one-day delay turns it negative. The Transformer gives up part of the gross signal in exchange for trading a third less, so it degrades about half as fast with costs and barely notices the delay.

**Design decision.** This is the practical case for training on returns after costs: the model learned a cheaper-to-run version of the strategy.

---

## 18. Costs in the loss: the ablation

![Ablation](figures/04_ablation_costs.png)

| Transformer, net of 5 bps | Seed 0 | Seed 1 | Seed 2 | Combined | Turnover per day |
|---|---|---|---|---|---|
| Costs in the training loss | −0.16 | +0.34 | +0.31 | **+0.17** | 15.6% |
| No costs in the training loss | −0.23 | −0.02 | +0.02 | −0.08 | 23.7% |

**What it shows.** The same Transformer (architecture, settings, seeds and folds) was retrained with the cost set to zero inside its loss. The cost-trained version was better in **every seed** and traded less in every seed. Its gross Sharpe was higher too (0.51 vs 0.42), so it didn't only trade less: what it traded was better.

**Why it matters.** This tests the project's central design choice directly, and it holds consistently, although it is not a formal significance test.

---

## 19. The learned rule holds out of sample

![Score vs s-score, test years](figures/04_score_vs_sscore_test.png)

![Attention](figures/04_attention.png)

**What it shows.** On the test years, the MLP and Transformer still revert moderate residual stretches and follow extreme ones, as they did on validation; for seed 0 the temporal CNN keeps the reversion but loses the continuation tail, although averaged over its three seeds it shows the tail too. The Transformer's attention concentrates on the last three days of its 30-day window, with a second peak about 12 days back, which reads like comparing where a residual is now with where it was about one reversion half-life ago (median 8.6 days). Attention shows where the model looks, not why it decides, so this is descriptive only.

---

## 20. The one-shot holdout, 2024-2025: the signal stops working

![Holdout equity](figures/04_holdout_equity.png)

| 2024-2025, net of 5 bps | Gross Sharpe | Net Sharpe (95% CI) | Turnover per day |
|---|---|---|---|
| OU | −0.77 | **−1.65** (−3.01 to −0.33) | 22.8% |
| MLP | −0.03 | −0.48 (−1.74 to +0.72) | 16.3% |
| Temporal CNN | −0.32 | −0.78 (−2.06 to +0.47) | 17.3% |
| **Transformer** | −0.16 | **−0.55** (−1.79 to +0.59) | 13.1% |

**What it shows.** Run once, after every earlier result was committed, with the same frozen settings (trained on 2010-2021, validated on 2022-2023). Every strategy lost money, and even before costs: residual mean reversion broke down, and 2024 was the worst year for all of them. This matches section 5, where the first factor's share of variance fell to multi-year lows in 2024: stocks moved on their own stories, in a period widely described as a concentrated, AI-led rally, and kept trending instead of reverting. The verdict is again "no reliable edge after costs".

**What held up anyway.** The learned models lost far less than OU (Transformer −0.55 vs −1.65; paired difference +1.10, 95% CI −0.16 to +2.46, just short of excluding zero), helped by trading less and by following extreme moves instead of fading them. In 2025 the MLP and Transformer were slightly positive again (+0.38 and +0.18), while OU stayed negative (−0.83).

**Bottom line of Phase 3.** The learned models reproduce the classic signal, add a nonlinear twist that holds out of sample, and are far cheaper to run, which made them much more resilient when the signal broke down. But neither the four test years nor the holdout show that any of them reliably earns money after costs.

---

## 21. Amendment: non-neural baselines. The objective beats forecast-then-trade

![Baselines comparison](figures/04_baselines_comparison.png)

![Transformer vs baselines](figures/04_neural_vs_baselines.png)

**Why it was added.** Matching OU after costs doesn't show whether the *neural* part matters, or whether any learned model on the same inputs would do the same. Two baselines were added after the Phase 3 results, with their own rules committed in [`docs/phase3_amendment_baselines.md`](../docs/phase3_amendment_baselines.md) before they saw the test years. They use the same inputs, portfolio layer, costs, folds and Fold 1-only tuning, and their 7 configurations are in the trial log, so their Deflated Sharpe counts all 22. A linear control from the original amendment was later removed at the author's request (see the amendment's deviation note).

| Net of 5 bps | Training | Gross Sharpe 2020–23 | Net Sharpe 2020–23 | Net Sharpe 2024–25 | Turnover per day |
|---|---|---|---|---|---|
| Ridge | Forecast next-day payoff, then trade | 0.69 | −0.32 | −0.81 | 52.6% |
| Gradient boosting | Forecast next-day payoff, then trade | 0.84 | −1.77 | −2.17 | 100.5% |
| MLP | Sharpe after costs | 0.55 | +0.16 | −0.48 | 19.0% |
| Transformer | Sharpe after costs | 0.51 | +0.17 | −0.55 | 15.6% |

| Amendment rule (Transformer minus baseline, paired 95% CI) | 2020–2023 | 2024–2025 | Answer |
|---|---|---|---|
| 4. Beats gradient boosting | +1.94 (+0.82 to +3.78) | +1.62 (+0.26 to +2.84) | yes |
| Reported: vs ridge | +0.50 (−0.32 to +1.56) | +0.26 (−0.89 to +1.43) | — |

**What it shows.**
- **The win over gradient boosting is a win for the objective.** Gradient boosting finds *more* raw signal than the Transformer (gross Sharpe 0.84 vs 0.51), but because it forecasts first and trades second, it rebuilds the whole book every day and costs wipe it out. Ridge, at about half that turnover, loses less.
- **The learned rule is in the data, not the architecture.** Ridge and gradient boosting, trained only to forecast, also revert moderate stretches and follow extreme ones:

![Baselines learned rule](figures/04_baselines_learned_rule.png)

- **A holdout caveat.** In 2024–2025 the forecasting models kept a positive gross signal (gradient boosting +1.43, ridge +0.88) while every reversion-style model went negative even before costs. Forecasting the next-day payoff lets a model pick up whatever predicts it, including the continuation 2024 rewarded; at 65–100% daily turnover it was untradeable.

**Design decision this supports.** The project's central choice, training on the portfolio's Sharpe ratio *after costs*, is what turns a real but costly signal into a tradeable one. Without a control trained on the same loss, this comparison can't say how much the neural architecture itself adds.

---

# Robustness checks

Each check below was pre-registered before its results existed, and none of them replaces the primary 150-stock, flat-5-bps findings above.

---

## 22. A 400-stock universe: the same verdict, a bigger gap for the networks

**Why it was run.** Breadth gives more independent bets, so a wider universe should make any real edge easier to see. The check ([`docs/robustness_universe_400.md`](../docs/robustness_universe_400.md)) uses the 400 most liquid point-in-time stocks each day. It keeps every hyperparameter frozen from the 150-stock tuning and retrains only the networks.

| Net Sharpe, 5 bps | OU | Ridge | Gradient boosting | MLP | Temporal CNN | Transformer |
|---|---|---|---|---|---|---|
| 2020–2023, 150 stocks | +0.15 | −0.32 | −1.77 | +0.16 | −0.12 | +0.17 |
| 2020–2023, 400 stocks | −0.04 | −0.64 | −1.14 | +0.40 | +0.20 | +0.39 |
| 2024–2025, 400 stocks | −0.79 | −1.81 | −2.78 | −0.95 | −1.44 | −0.83 |

**What it shows.**
- **The verdict is unchanged.** The Transformer's PSR is 0.79, its DSR 0.40, and its edge over OU is +0.43 (95% CI −0.31 to +1.31).
- **Breadth helps the low-turnover models only.** Gross Sharpe rises for every learned model (Transformer 0.51 → 0.70) and falls for OU (0.94 → 0.82). The networks, trading 17–20% of the book a day, keep the gain after costs; the others do not.
- **The 150-stock holdout advantage does not replicate.** In 2024–2025 the networks lost about as much as OU.

**Design decision this supports.** The 150-stock results stay primary, and the dashboard's universe switch shows both runs. It opens on 150 stocks; showing only the 400-stock run was the original plan, and the change is recorded as a deviation in the check's document. This run's weakness, flat costs on less liquid names, is what section 24 addresses.

---

## 23. Power analysis: what the test could have detected

**Why it was run.** "Not significant" only means something once you know how large an effect the test could have found. The minimum detectable effect (MDE) is the smallest true effect detected 80% of the time. It's computed from the same stationary-bootstrap standard errors as the intervals, so it accounts for fat tails, serial correlation and the correlation between strategies ([`sharpee power`](../src/sharpee/commands/power.py)).

| 2020–2023, net 5 bps | Observed (150 / 400 stocks) | MDE at 80% power | Years needed for the observed effect |
|---|---|---|---|
| Transformer Sharpe vs 0 | +0.17 / +0.39 | 1.16–1.25 | ~180 / ~40 |
| Transformer minus OU | +0.03 / +0.43 | 1.16–1.31 | ~10,000 / ~29 |
| Transformer minus gradient boosting | +1.94 / +1.53 | 1.74–2.19 | ~5 |
| Transformer minus MLP | +0.02 / −0.01 | 0.28–0.49 | thousands |

**What it shows.**
- **Four years can only reliably detect a Sharpe of about 1.2,** far above realistic after-cost stat-arb edges. The failed rules mean "too small to see," not "zero."
- **More years barely help.** The standard error shrinks with the square root of the sample, so even the 400-stock gap over OU would need about 29 years.
- **The networks can be compared with each other precisely.** They are 95–98% correlated day to day, so their MDE is 0.3–0.5, yet the Transformer and MLP are still indistinguishable.
- **It explains rule 4.** The gradient-boosting gap is the only effect near the MDE, and the only rule that passed.

**Design decision this supports.** The verdict is worded "no *reliable* edge," and the next gains in power would come from breadth and realistic costs rather than more history.

---

## 24. Realistic costs: liquidity decides, the verdict stands

**Why it was run.** A flat 5 bps charges the same for every stock and ignores borrowing, although every short, including the hedge legs, has to be borrowed. The check ([`docs/realistic_costs.md`](../docs/realistic_costs.md)) rescores the saved scores, with nothing retrained, under two costs:

- a spread set by each stock's daily liquidity rank among index members, using trailing 20-day median dollar volume: 3, 5, 7 or 10 bps per unit traded;
- a 0.5% a year borrow fee on short notional.

A stress case doubles the tiers and charges 2% to borrow.

| Net Sharpe, 2020–2023 | 150: flat | 150: realistic | 150: stress | 400: flat | 400: realistic | 400: stress |
|---|---|---|---|---|---|---|
| OU | +0.15 | +0.31 | −0.43 | −0.04 | −0.32 | −1.57 |
| Gradient boosting | −1.77 | −1.13 | −3.19 | −1.14 | −1.73 | −4.60 |
| MLP | +0.16 | +0.22 | −0.19 | +0.40 | +0.28 | −0.25 |
| Transformer | +0.17 | +0.22 | −0.14 | +0.39 | +0.28 | −0.21 |
| Average spread paid | 5.0 bps | 3.7 bps | 7.4 bps | 5.0 bps | 6.3 bps | 12.6 bps |

**What it shows.**
- **The verdict holds** in both universes and both periods.
- **Liquidity drives the change.** The 150 most liquid names are cheaper than 5 bps, so every strategy improves and OU edges past the Transformer, within the noise. The 400-stock names are dearer, so every strategy falls, the high-turnover ones most. The networks stay the only positive strategies there.
- **Borrow fees are minor and even-handed.** Every book is about half short, so 0.5% a year costs about 0.2–0.25% of return a year.
- **Stress costs remove every positive result.**
- **One rule changes.** Rule 4 fails on the 150-stock holdout (+0.79, 95% CI −0.56 to +2.00), because cheaper costs on liquid names help the high-turnover baseline most.

**Design decision this supports.** Costs, not model capacity, are the binding constraint: the conclusions survive realistic costs, but any edge sits close enough to zero that the cost model matters as much as the model. Training on per-stock costs and adding market impact are the natural next steps.

---

# What comes next

## 25. A pre-registered replication on 2026

**Why it is run.** Rule 4, the Transformer beating gradient boosting after costs, is the one result that held up in both periods and both universes. The Transformer was also ahead in all 12 single years. 2026 is the first year that did not exist when any setting was chosen, so it is a clean test of whether that result replicates.

**What was fixed in advance.** [`docs/holdout_2026.md`](../docs/holdout_2026.md) was committed in December 2026, before the year closed and before any 2026 price was downloaded. It fixes:

- **The fold:** train 2010–2023, validate 2024–2025, test 2026.
- **The settings:** the frozen settings, committed with checksums in [`configs/frozen/`](../configs/frozen/); every command stops if any of them changes.
- **Three readings, worded in advance:** "replicates", "same direction, but not distinguishable from zero on 2026 alone", or "does not replicate".

**What to expect.** One year has roughly a 50–60% chance of a significant result even if the effect is as large as before. So "same direction" is a likely outcome and is not evidence against the result. A reversal would be real evidence against it: if the effect were real, that would happen only about 3% of the time.

**Design decision this supports.** A finding chosen because it held on past data is only worth something once it holds on data that played no part in choosing it. The run uses its own data folder, so none of the sealed results above can change. It is reported in January 2027, whatever the outcome.
