# Is the mean reversion real?

**Not in a way that we could trade.** Residual prices return to their mean more than noise does: 2.1 more of 100 fits pass. But that is over by the next morning. The signal ranks the returns of the first night, and nobody can trade at a closing price that is known only after the close. From the next open on, it cannot be told from chance.

Gate 4 asks for two things:

|  | Result | Passed? |
| --- | --- | --- |
| More fits pass the speed filter than in 95% of noise runs | 79.7% pass, more than in 100 of 100 | Yes |
| The signal's ranking of returns after the next open is positive, with its 95% interval above zero | +0.0025, with an interval from -0.0031 to +0.0084 | **No** |

Measured on `clean-d1919beb`, from April 2017 to December 2021, by [definitions](../docs/specification.md#gates) that were
fixed before. No profit was calculated. Share of index member-days with a price: 99.99% in 2017, 99.99% in 2018, 99.99% in 2019, 99.99% in 2020, 99.99% in 2021.

## The real market beside noise

A noise run is the real market with a coin tossed for each day. On tails, the returns of all stocks change their sign.
Each day keeps its size and its common moves, but nothing links it to the next one, so nothing can revert. The table has
the middle of 100 noise runs, and in brackets the values between which 90% of them lie.

|  | Index members | Noise | The 100 | Noise |
| --- | --- | --- | --- | --- |
| Fits that pass the speed filter | 79.7% | 77.6% (76.8% to 78.5%) | 78.0% | 77.4% (76.1% to 78.5%) |
| Fits without a half-life | 47.5% | 49.9% (48.6% to 51.1%) | 49.2% | 50.2% (48.6% to 51.8%) |
| Half-life in the middle | 119 days | over a year (214 days to endless) | over a year | endless (207 days to endless) |
| Residuals, from one day to the next | -0.017 | -0.003 (-0.019 to +0.019) | -0.021 | -0.003 (-0.018 to +0.018) |
| The speed of a stock, from one window to the next | +0.011 | +0.008 (-0.004 to +0.017) | +0.034 | +0.004 (-0.017 to +0.029) |
| Stock-days with a position | 23.9% | 23.1% (22.6% to 23.7%) | 22.8% | 22.8% (22.1% to 23.6%) |
| New positions of a stock in a year | 7.2 | 7.1 (6.9 to 7.2) | 7.1 | 7.1 (6.9 to 7.3) |

The rising line shows the noise runs, from the lowest share of fits that pass to the highest. The flat line is the real
market:

```mermaid
xychart-beta
    title "Fits of index members that pass the speed filter (%)"
    x-axis "Noise runs" 1 --> 100
    y-axis 76 --> 80
    line [76.13, 76.30, 76.47, 76.50, 76.71, 76.75, 76.77, 76.79, 76.81, 76.82, 76.98, 76.99, 76.99, 77.00, 77.02, 77.03, 77.07, 77.12, 77.12, 77.12, 77.14, 77.15, 77.16, 77.17, 77.18, 77.18, 77.19, 77.24, 77.26, 77.27, 77.31, 77.31, 77.31, 77.32, 77.34, 77.37, 77.39, 77.45, 77.46, 77.47, 77.53, 77.54, 77.54, 77.55, 77.56, 77.57, 77.57, 77.58, 77.59, 77.59, 77.64, 77.64, 77.67, 77.69, 77.69, 77.70, 77.72, 77.73, 77.76, 77.78, 77.79, 77.79, 77.80, 77.80, 77.81, 77.84, 77.85, 77.91, 77.96, 77.97, 77.97, 78.00, 78.07, 78.07, 78.14, 78.14, 78.15, 78.15, 78.16, 78.17, 78.18, 78.21, 78.23, 78.26, 78.28, 78.28, 78.30, 78.36, 78.39, 78.39, 78.40, 78.40, 78.42, 78.47, 78.53, 78.67, 78.73, 78.74, 78.74, 78.89]
    line [79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71, 79.71]
```

## Does the signal predict later returns?

The rank correlation between the signals of a day and the residual returns after it. 0 is chance, and 1 would be
perfect. In brackets is the 95% interval, and for noise the range of 90% of the runs. We can only trade from the
next open on, so Gate 4 counts the bold line.

| Return | Index members | Noise | The 100 |
| --- | --- | --- | --- |
| The first night, until the next open | +0.0144 (+0.0090 to +0.0201) | -0.0002 (-0.0045 to +0.0042) | +0.0194 (+0.0112 to +0.0286) |
| The day after it, until its close | +0.0003 (-0.0051 to +0.0057) | +0.0005 (-0.0026 to +0.0040) | -0.0023 (-0.0100 to +0.0055) |
| 1 day from the close | +0.0046 (-0.0011 to +0.0105) | +0.0001 (-0.0032 to +0.0036) | +0.0049 (-0.0025 to +0.0130) |
| 2 days from the close | +0.0062 (-0.0015 to +0.0142) | +0.0003 (-0.0041 to +0.0049) | +0.0063 (-0.0037 to +0.0165) |
| 5 days from the close | +0.0086 (-0.0026 to +0.0199) | +0.0005 (-0.0069 to +0.0073) | +0.0092 (-0.0043 to +0.0222) |
| 10 days from the close | +0.0104 (-0.0031 to +0.0240) | +0.0004 (-0.0089 to +0.0109) | +0.0136 (-0.0020 to +0.0296) |
| **1 day from the next open** | +0.0025 (-0.0031 to +0.0084) | +0.0001 (-0.0040 to +0.0039) | +0.0022 (-0.0055 to +0.0102) |
| 2 days from the next open | +0.0042 (-0.0030 to +0.0122) | +0.0001 (-0.0055 to +0.0051) | +0.0031 (-0.0069 to +0.0129) |
| 5 days from the next open | +0.0061 (-0.0051 to +0.0172) | -0.0002 (-0.0085 to +0.0062) | +0.0073 (-0.0060 to +0.0204) |
| 10 days from the next open | +0.0077 (-0.0057 to +0.0210) | -0.0000 (-0.0114 to +0.0094) | +0.0116 (-0.0038 to +0.0278) |

The bold line, year by year:

| 2017 | 2018 | 2019 | 2020 | 2021 |
| --- | --- | --- | --- | --- |
| -0.0007 (-0.0099 to +0.0089) | +0.0019 (-0.0100 to +0.0123) | +0.0032 (-0.0114 to +0.0145) | +0.0094 (-0.0079 to +0.0268) | -0.0021 (-0.0141 to +0.0124) |

## Version 1's 8.6 days were no evidence

Version 1 reported that 95% of its fits revert, with a half-life of 8.6 days in the middle. Calculated like that, the
real market gives 95.7% and 8.38 days here. But the noise runs give 95.1% and 8.79 days, although nothing
reverts in them. In a window of 60 days, everything looks like this. After the
[correction](../docs/specification.md#the-ou-fit), 50% of the noise has no half-life.

*Run 0015, 2026-12-30.*
