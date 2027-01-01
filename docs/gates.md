# Gate answers

Every gate gets its answer here before the next phase starts. The questions and pass marks are in the
[specification](specification.md#gates).

## Gate 0: is it clear what counts as success and as failure?

**Passed on 27 December 2026.** Decided by the author, on condition of two fixes. Both were made the same day.

The test was whether these questions can be answered from the specification alone, without guessing:

| Question | Clear? |
|---|---|
| What are we testing? | Yes |
| What do we measure? | Yes |
| When is 2022–2025 a good result? | Yes |
| When is it a bad result? | Yes |
| What if it is in between? | Yes |
| Can the rules change later? | Yes, only with a dated reason in the change log |
| What if 2022–2025 and 2026 disagree? | **No.** A strategy could fail on 2022–2025 and still be called confirmed because of 2026. Fixed: one verdict now combines both periods |
| Which strategy decides: OU, MLP or Transformer? | **No.** Fixed: each one gets its own verdict, and 7.0 names the main one before any test year is opened |

## Gate 1: can free sources provide the required coverage?

**Passed on 28 December 2026.** Decided by software, from run 0008.

| Pass mark | Result | Passed? |
|---|---|---|
| At least 95% of index member-days have prices in each year from 2016 to 2025 | 99.99% in 2018, the lowest year | Yes |
| No company that failed while in the index is missing | SVB Financial Group: complete; Signature Bank: complete; First Republic Bank: complete | Yes |

**Main source:** Alpaca from 2016 on, for every company. yfinance gives the years before 2016, and checks Alpaca's prices. Decided
by the author on 29 December 2026 ([D9](overhaul_plan.md#decisions)).

## Gate 2: can the dataset be trusted and rebuilt?

**Passed on 29 December 2026.** Decided by software, from run 0009.

| Pass mark | Result | Passed? |
|---|---|---|
| Every validation check passes or has a written explanation | 130 doubts, none of them without an explanation | Yes |
| A rebuild gives the same checksums | the same | Yes |

## Gate 3: are the factors stable?

**Passed on 30 December 2026.** Decided by software, from run 0011.

| Pass mark | Result | Passed? |
|---|---|---|
| Average month-to-month factor overlap of at least 0.95 | 0.958, and 0.628 in the lowest month (3 factors) | Yes |
| Average correlation between residuals and SPY below 0.10 | 0.070 | Yes |

**Setting:** 3 factors instead of the 5 at the start, by the [rule](specification.md#choosing-the-pca-setting) that was fixed before
([report](../reports/pca.md)). With 5, the overlap would have been 0.904. The factors do change: 0.958 is what
[simulated factors](specification.md#gates) give that lose half their memory in about six months. The lowest month is April 2020, the
first one that knew the crash of March.

## Gate 4: do residuals mean-revert?

**Not passed on 30 December 2026.** Decided by software, from run 0015.

| Pass mark | Result | Passed? |
|---|---|---|
| More fits pass the speed filter than in 95% of noise runs | 79.7% pass, more than in 100 of 100 | Yes |
| The signal's ranking of returns after the next open is positive, with its 95% interval above zero | +0.0025, with an interval from -0.0031 to +0.0084 | **No** |

**What it means.** Residual prices do return to their mean a little more than noise does, but only in the first night
([report](../reports/mean_reversion.md)). A signal that needs the closing price cannot be traded at that price. From the next open on, what is left
cannot be told from chance. A weak effect may still be hidden there, because the gate finds a modest one in only
[41% of the cases](specification.md#gates).

- **The 100 stocks that we would trade** do not even pass the first mark: 78.0% of their fits, where 90% of the noise runs lie between 76.1% and
  78.5%.
- **Version 1 traded at the closing price of its own signal,** so it earned that night. This fits its large loss from
  [one day of delay](overhaul_plan.md#what-we-already-know).
- **The numbers that decide** were calculated a second time with separate code, and are the same.

**The first return to 3.3** did not change the answer ([report](../reports/pca_search.md), run 0016). 56 settings were tried, by a
[rule](specification.md#the-return-after-gate-4) that was fixed before. In the first night, the ranking is between +0.0088 and +0.0264. After the
next open, the best setting reaches +0.0054, with an interval from -0.0031 to +0.0145, and it would not have passed as the only attempt either.
So the reason is not the setting, but the time at which we can trade.

**What follows:** the author decided to go on to Phase 5 on 31 December 2026, without a second return
([D11](overhaul_plan.md#decisions)). On 2 January 2027, the author decided to go on to Phase 6 as well, with an early stop (D15). Gate 4 stays
not passed, and OU has failed by it (D16).

## Gate 5: can the engine be trusted?

**Passed on 31 December 2026.** Decided by software, from run 0020.

| Pass mark | Result | Passed? |
|---|---|---|
| Every engine test passes | 42 of 42 pass | Yes |
| 200 random-signal books make zero before costs on average, within 2 standard errors | +0.26% a year, 1.0 standard errors from zero | Yes |

**What it means.** The engine does not invent profit. On the same days, OU earns 0.9% a year before costs in the small book, which is what a
middle random portfolio earns as well. The costs take 4.0%, so it loses 3.1% a year ([report](../reports/ou_baseline.md)). That is what Gate 4 had
announced: the signal is over before we can trade.

- **Two years are short.** The 95% interval of the Sharpe ratio after costs goes from -2.30 to +1.15, so this alone does not prove a loss.
- **All results** were calculated a second time with separate code, with own weights and an account in shares and dollars, and are the same.

**What follows:** Phase 6, by the author's decision of 2 January 2027 ([D15](overhaul_plan.md#decisions)).
