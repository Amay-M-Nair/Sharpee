# Does another setting help?

**No.** Gate 4 was not passed, because the signal does not rank
the returns after the next open. So 56 settings were tried, by a
[rule](../docs/specification.md#the-return-after-gate-4) that was fixed before: 28 PCA settings, each with two
ways to make the residual price. 34 of the 56 pass Gate 3. The best of these is 4 factors, all stocks, 252 days, price of the paper:
+0.0054, with an interval from -0.0031 to +0.0145.

Measured on `clean-d1919beb`, for all index members, from April 2017 to December 2021, and with 504 days from
April 2018 on. No profit was calculated. Share of index member-days with a price: 99.99% in 2017, 99.99% in 2018, 99.99% in 2019, 99.99% in 2020, 99.99% in 2021.

## After the next open

This is what we could trade, and what Gate 4 counts: the rank correlation between the signals of a day and the residual
returns from the next open to the one after it. 0 is chance. The settings in bold pass Gate 3. With our residual price:

| Factors | 100 stocks, 252 days | 100 stocks, 504 days | All stocks, 252 days | All stocks, 504 days |
| --- | --- | --- | --- | --- |
| 1 | **+0.0024** | +0.0025 | **+0.0017** | **+0.0027** |
| 2 | **+0.0024** | +0.0011 | **+0.0040** | **+0.0053** |
| 3 | **+0.0025** | **+0.0023** | **+0.0026** | **+0.0026** |
| 4 | +0.0017 | +0.0015 | **+0.0022** | **+0.0005** |
| 5 | +0.0010 | +0.0016 | **+0.0021** | **+0.0026** |
| 8 | +0.0002 | +0.0013 | +0.0012 | **+0.0021** |
| 10 | -0.0003 | +0.0010 | +0.0002 | **+0.0013** |

With that of the original paper, which takes out each stock's own trend over the 60 days:

| Factors | 100 stocks, 252 days | 100 stocks, 504 days | All stocks, 252 days | All stocks, 504 days |
| --- | --- | --- | --- | --- |
| 1 | **+0.0050** | **+0.0046** | **+0.0071** | **+0.0058** |
| 2 | **+0.0030** | **+0.0007** | **+0.0047** | **+0.0029** |
| 3 | **+0.0030** | **+0.0028** | **+0.0054** | **+0.0046** |
| 4 | +0.0015 | +0.0009 | **+0.0054** | **+0.0025** |
| 5 | +0.0016 | +0.0000 | **+0.0045** | **+0.0029** |
| 8 | +0.0000 | +0.0002 | +0.0025 | **+0.0009** |
| 10 | -0.0012 | -0.0006 | +0.0030 | **+0.0009** |

The best of 56 looks good by luck alone. So the intervals have to hold for all of them at once, which makes
them 1.47 times as wide as that of a single setting.

## In the first night

That is over before we can trade. Here the ranking is between +0.0088 and +0.0264, depending on
the setting.

## Are the factors stable?

Gate 3 asks for an overlap of at least 0.95 from one month to the next:

| Factors | 100 stocks, 252 days | 100 stocks, 504 days | All stocks, 252 days | All stocks, 504 days |
| --- | --- | --- | --- | --- |
| 1 | **0.995** | 0.999 | **0.994** | **0.999** |
| 2 | **0.977** | 0.984 | **0.984** | **0.993** |
| 3 | **0.958** | **0.982** | **0.975** | **0.987** |
| 4 | 0.929 | 0.946 | **0.960** | **0.988** |
| 5 | 0.904 | 0.930 | **0.957** | **0.981** |
| 8 | 0.890 | 0.918 | 0.932 | **0.972** |
| 10 | 0.872 | 0.913 | 0.931 | **0.976** |

It also asks for an average correlation with SPY below 0.10. Here that is between 0.038 and 0.107.

*Run 0016, 2026-12-30.*
