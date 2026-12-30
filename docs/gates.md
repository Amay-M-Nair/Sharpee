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
