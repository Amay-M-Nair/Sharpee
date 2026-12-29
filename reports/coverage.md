# How much of the index do free sources cover?

Counted for step 1.4 in the [plan](../docs/overhaul_plan.md): every company that was in the S&P 500 on each of the 2,514 trading days from 2016 to 2025. That is 706 companies and 1,267,696 member-days. A member-day is covered if the source has the opening and the closing price, and shares were really traded.

## Share of member-days with prices

| Year | Member-days | yfinance | alpaca | Either of them |
| --- | --- | --- | --- | --- |
| 2016 | 127,194 | **80.7%** | 100.0% | 100.0% |
| 2017 | 126,756 | **84.5%** | 100.0% | 100.0% |
| 2018 | 126,751 | **86.7%** | 100.0% | 100.0% |
| 2019 | 127,262 | **89.2%** | 100.0% | 100.0% |
| 2020 | 127,768 | **91.1%** | 100.0% | 100.0% |
| 2021 | 127,261 | **92.1%** | 100.0% | 100.0% |
| 2022 | 126,440 | **93.4%** | 100.0% | 100.0% |
| 2023 | 125,752 | **94.9%** | 100.0% | 100.0% |
| 2024 | 126,760 | 95.8% | 100.0% | 100.0% |
| 2025 | 125,752 | 97.2% | 100.0% | 100.0% |

Gate 1 asks for 95% in every year. Shares below that are bold.

## Companies that failed while in the index

Gate 1 does not pass without their prices.

| Company | Last day of trading | Days missing at yfinance | Days missing at alpaca |
| --- | --- | --- | --- |
| SVB Financial Group | 2023-03-09 | 1253 | 0 |
| Signature Bank | 2023-03-10 | 307 | 0 |
| First Republic Bank | 2023-04-28 | 0 | 0 |

## What is missing

**alpaca:** 102 member-days in 46 companies. There was no regular trading on these days. Nearly all lie between a company's last trading day and the day it left the index, and the others are halts.

**yfinance:** 128 companies are missing entirely. They have left the market since, and Yahoo drops such companies: Abiomed (ABMD-2022), The ADT Corporation (ADT-2016), AES Corporation (AES), Aetna (AET-2018), Allergan plc (AGN-2020), Alexion Pharmaceuticals (ALXN-2021), Andeavor (ANDV-2018), ANSYS (ANSS-2025), Anadarko Petroleum (APC-2019), Airgas (ARG-2016), Activision Blizzard (ATVI-2023), AvalonBay Communities (AVB), Bed Bath & Beyond (BBBY-2017), CR Bard (BCR-2018), Baker Hughes (BHI-2017), Bemis (BMS-2019), Broadcom (BRCM-2016), Baxalta (BXLT-2016), CA Technologies (CA-2018), Cameron International (CAM-2016), Chubb Corporation (CB-2016), Coca-Cola Enterprises (CCE-2016), Celgene (CELG-2019), Cerner (CERN-2022), Chesapeake Energy (CHK-2018), Comerica (CMA-2024), Rockwell Collins (COL-2018), Columbia Pipeline Group (CPGX-2016), CSRA (CSRA-2018), Catalent (CTLT-2024), Coterra Energy (CTRA), Citrix Systems (CTXS-2022), Cablevision Systems (CVC-2016), Concho Resources (CXO-2021), Dayforce (DAY), DuPont (DD-2017), Discover Financial Services (DFS-2025), Discovery Communications (Class C) (DISCK-2022), DISH Network (DISH-2023), Dun & Bradstreet (DNB-2017), Diamond Offshore Drilling (DO-2016), Duke Realty (DRE-2022), Electronic Arts (EA), EMC Corporation (EMC-2016), Endo International (ENDP-2017), Express Scripts (ESRX-2018), Ensco (ESV-2016), E*TRADE Financial (ETFC-2020), Envision Healthcare (EVHC-2018), Foot Locker (FL-2019), FLIR Systems (FLIR-2021), FMC Technologies (FTI-2017), Frontier Communications (FTR-2017), AGL Resources (GAS-2016), General Growth Properties (GGP-2018), Keurig Green Mountain (GMCR-2016), Harman International Industries (HAR-2017), Hanesbrands (HBI-2021), Hess Corporation (HES-2025), Hologic (HOLX), Starwood Hotels & Resorts (HOT-2016), IHS Markit (INFO-2022), Interpublic Group (IPG-2025), Juniper Networks (JNPR-2025), Nordstrom (JWN-2020), Kellanova (K-2025), Kansas City Southern (KSU-2021), Kenvue (KVUE), Leggett & Platt (LEG-2021), L-3 Communications (LLL-2019), Linear Technology (LLTC-2017), Legg Mason (LM-2016), Level 3 Communications (LVLT-2017), Mead Johnson Nutrition (MJN-2017), MarketAxess (MKTX-2025), Mallinckrodt (MNK-2017), Monsanto (MON-2018), Marathon Oil (MRO-2024), Maxim Integrated (MXIM-2021), Noble Energy (NBL-2020), Newfield Exploration (NFX-2019), Nielsen Holdings (NLSN-2022), Organon & Co. (OGN-2023), People's United Financial (PBCT-2022), Plum Creek Timber (PCL-2016), Precision Castparts (PCP-2016), Patterson Companies (PDCO-2018), Pepco Holdings (POM-2016), Praxair (PX-2018), Pioneer Natural Resources (PXD-2024), Qorvo (QRVO-2024), Reynolds American (RAI-2017), Red Hat (RHT-2019), Raytheon Company (RTN-2020), Signature Bank (SBNY-2023), SCANA (SCG-2019), Spectra Energy (SE-2017), Sealed Air (SEE-2023), SVB Financial Group (SIVB-2023), SanDisk (SNDK-2016), Scripps Networks Interactive (SNI-2018), Staples (SPLS-2017), Stericycle (SRCL-2018), SunTrust Banks (STI-2019), St. Jude Medical (STJ-2017), Southwestern Energy (SWN-2017), TECO Energy (TE-2016), Bio-Techne (TECH), Twenty-First Century Fox (Class B) (TFCF-2019), Twenty-First Century Fox (Class A) (TFCFA-2019), TEGNA (TGNA-2017), Tiffany & Co. (TIF-2021), Total System Services (TSS-2019), Time Warner Cable (TWC-2016), Twitter (TWTR-2022), Time Warner (TWX-2018), Tyco International (TYC-2016), Varian Medical Systems (VAR-2021), Viacom (VIAB-2019), Walgreens Boots Alliance (WBA-2025), Warner Bros. Discovery (WBD), WellCare (WCG-2020), Whole Foods Market (WFM-2017), WestRock (WRK-2024), Cimarex Energy (XEC-2020), XL Capital (XL-2018), Xilinx (XLNX-2022), Yahoo! (YHOO-2017).

Another 2 are missing in part, and 12 on single days:

| Company | Member-days missing | Why |
| --- | --- | --- |
| Howmet Aerospace (HWM) | 245 of 2,514 | Yahoo's prices begin later |
| Johnson Controls (JCI) | 159 of 2,514 | Yahoo has another company's prices |

## Do the two sources agree?

Compared on 1,147,631 member-days, as traded. The numbers are shares of days.

| Year | Close more than 0.1% apart | Close more than 1% apart | Open more than 0.1% apart | Open more than 1% apart |
| --- | --- | --- | --- | --- |
| 2016 | 0.02% | 0.00% | 5.21% | 0.22% |
| 2017 | 0.01% | 0.00% | 4.85% | 0.27% |
| 2018 | 0.04% | 0.00% | 3.18% | 0.08% |
| 2019 | 0.25% | 0.00% | 2.79% | 0.04% |
| 2020 | 0.35% | 0.15% | 4.00% | 0.18% |
| 2021 | 0.04% | 0.00% | 1.08% | 0.01% |
| 2022 | 0.01% | 0.00% | 0.06% | 0.00% |
| 2023 | 0.00% | 0.00% | 0.06% | 0.03% |
| 2024 | 0.00% | 0.00% | 0.00% | 0.00% |
| 2025 | 0.00% | 0.00% | 0.01% | 0.00% |

Large differences come in clusters. Most companies more than 1% apart: closing prices on 2020-03-12 (68), 2020-03-09 (41), 2020-03-18 (35), 2020-03-16 (19); opening prices on 2017-05-17 (101), 2016-02-22 (36), 2020-03-16 (30), 2023-01-24 (29).

Yahoo has adjusted Howmet Aerospace for a spin-off that it does not list.

## Who is right when they disagree?

Alpaca also has prices minute by minute. The busiest minute around the opening and the closing auction shows the official price, so it can act as a referee. It looked at a random sample of the prices that are more than 1% apart.

| Price | Disputed | Looked at | yfinance is nearer | alpaca is nearer | Referee's distance on ordinary days |
| --- | --- | --- | --- | --- | --- |
| Closing prices | 180 | 40 | 100% | 0% | 0.00% |
| Opening prices | 911 | 39 | 46% | 54% | 0.01% |

Its script has done its job and is no longer in the branch: `git show 0d5844a:scripts/coverage.py`.

*Run 0008, 2026-12-28.*
