# Which PCA setting?

**3 factors.** Its gain is +0.2, and the next one, 5 factors, has +0.0. The
[rule](../docs/specification.md#choosing-the-pca-setting) was fixed before anything was measured.

Measured on `clean-d1919beb`, from April 2017 to December 2021, always on days after the fit. No profit was calculated.
Share of index member-days with a price: 99.99% in 2017, 99.99% in 2018, 99.99% in 2019, 99.99% in 2020, 99.99% in 2021.

## The comparison

| Setting | Explained variance | Gain | The same for the 100 | Overlap | With SPY | Between two stocks | From day to day | Stocks behind a factor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 factors | 32.0% | +0.0 | 43.6% | 0.904 | 0.068 | 0.063 | -0.017 | 46 |
| 3 factors | 30.2% | +0.2 | 39.1% | 0.958 | 0.070 | 0.070 | -0.021 | 55 |
| 8 factors | 32.9% | -2.1 | 48.0% | 0.890 | 0.074 | 0.058 | -0.016 | 40 |
| 10 factors | 33.1% | -3.9 | 50.2% | 0.872 | 0.071 | 0.056 | -0.015 | 37 |
| 60 stocks | 29.5% | -3.5 | 41.9% | 0.912 | 0.068 | 0.063 | -0.014 | 28 |
| covariance | 29.3% | -3.7 | 41.4% | 0.873 | 0.075 | 0.067 | -0.014 | 23 |
| shrinkage | 31.9% | -1.1 | 43.6% | 0.909 | 0.069 | 0.063 | -0.018 | 47 |

With 504 days, fewer stocks have enough history. So both windows are compared on the same stocks, from April 2018 on:

| Setting | Explained variance | Gain | The same for the 100 | Overlap | With SPY | Between two stocks | From day to day | Stocks behind a factor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 252 days | 32.8% | +0.0 | 45.2% | 0.892 | 0.074 | 0.069 | -0.021 | 47 |
| 504 days | 33.4% | -0.4 | 45.0% | 0.930 | 0.091 | 0.071 | -0.022 | 47 |

- **Explained variance** decides. It counts on index members that were not in the PCA. For the 100 that were in it,
  every factor seems to explain something, even a useless one.
- **Gain** is what a setting explains more than the start, minus what its change has to bring, in percentage points.
- **Overlap** says how much of the factors is the same one month later. 1 is everything.
- **With SPY, between two stocks, from day to day** are average correlations of the residuals. Good factors leave little
  of the first two. The last one decides nothing.

## How dominant the factors are

```mermaid
xychart-beta
    title "Share of the variance of the 100 stocks, by factor (%)"
    x-axis [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    y-axis 0 --> 40
    bar [36.1, 8.5, 4.4, 3.0, 2.5, 2.1, 1.9, 1.7, 1.6, 1.5]
```

## Whether they change abruptly

With 3 factors, the overlap is 0.958 on average, and 0.628 in the lowest month.
The flat line is the pass mark of Gate 3, which is for the average.

```mermaid
xychart-beta
    title "Factor overlap with the month before"
    x-axis 2017.33 --> 2021.92
    y-axis 0.60 --> 1
    line [0.988, 0.962, 0.93, 0.881, 0.983, 0.937, 0.968, 0.656, 0.949, 0.97, 0.968, 0.983, 0.9, 0.955, 0.991, 0.936, 0.989, 0.974, 0.969, 0.957, 0.942, 0.979, 0.987, 0.979, 0.891, 0.99, 0.974, 0.989, 0.988, 0.978, 0.971, 0.931, 0.955, 0.935, 0.968, 0.628, 0.965, 0.976, 0.996, 0.992, 0.997, 0.994, 0.997, 0.992, 0.998, 0.998, 0.998, 0.923, 0.978, 0.989, 0.994, 0.991, 0.997, 0.993, 0.995, 0.973]
    line [0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95]
```

## Which stocks dominate them

| Factor | Share of the variance | Stocks behind it | Largest weights in December 2021 |
| --- | --- | --- | --- |
| 1 | 36.1% | 83 | TXN, AVGO, ACN, NXPI, ADI, BRK.B |
| 2 | 8.5% | 43 | BAC, C, JPM, WFC against ADBE, NOW |
| 3 | 4.4% | 39 | PG, PEP, JNJ, VZ, KO against CCL |

100 stocks with the same weight would count as 100.

*Run 0011, 2026-12-30.*
