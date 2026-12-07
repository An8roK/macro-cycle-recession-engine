# Global Business Cycle & Sine-Curve Phase Engine (`macro-cycle-recession-engine` v2.1)

> **Live Cloud Run Dashboard:** [https://macro-cycle-recession-engine-371024701820.us-west1.run.app](https://macro-cycle-recession-engine-371024701820.us-west1.run.app)

A standalone, strictly causal **Global Business Cycle, Multi-Horizon Recession Risk & 18-Month Sine-Curve Forecast Engine** tracking **10 major economies** (`USA`, `CHN`, `IND`, `DEU`, `JPN`, `GBR`, `FRA`, `BRA`, `CAN`, `KOR`), official OECD aggregates (`G20`, `G4E`), and a GDP-weighted **Global Vector Composite (`GLOBAL_SYNC`)** from `1970–Present`. Built as both an institutional macro dashboard on Google Cloud Run (`us-west1`) and a Hub-and-Spoke **BigQuery Gold Signal Contract** (`an8rok-labs.signals_macro.v1_cycle_phase_monthly` + companion `v1_cycle_forecast_monthly`, location `US`) for downstream cross-dataset joins with `portfolio-optimizer`.

---

## Dashboard Preview (Live Dark Mode)

### 1. 360° Global Business Cycle Clock, Sine-Wave 18M Forecast & Term Structure
Tab 1 includes an interactive view switcher between the flagship **360° Polar Clock** (6-month trailing comet tails, `r = 0.30` near-trend ring, single-date scrubber) and the **Sine-Wave Cycle View** (two-point business-cycle range slider, bidirectional `Start Month` / `End Month` dropdowns, 1-click regime presets, contiguous 4-quadrant phase fills, optional `±r_t` amplitude envelope, and a toggleable **18M Analytical Kalman Forecast** with widening `±1σ` uncertainty cone, `"Forecast Origin"` divider, and low-conviction callout guard when `r < 0.30`), paired with a **Recession Risk Term Structure (`Now → 18M`)** strip and chart synced to the active date and region.

![Global Business Cycle Clock](docs/screenshots/tab1_global_cycle_clock.png)

### 2. Regional Sine-Curve Deep Dive & Multi-Horizon Risk Overlays
Tab 2 pairs the 3-panel filtered Kalman cycle, phase/inflation momentum, and recession probability deep dive with a `Now | 3M | 6M | 12M | 18M` recession term-structure strip and toggleable forward-horizon probability overlays (`Now`, `3M`, `6M`, `12M`, `18M`) against shaded NBER / OECD contraction bands.
![Regional Sine-Curve Deep Dive](docs/screenshots/tab2_regional_sine_deep_dive.png)

### 3. Multi-Region Divergence & Global Synchronization Index (`R_t`)
![Multi-Region Comparison and Global Sync Index](docs/screenshots/tab3_multi_region_divergence.png)

---

## Architecture & Hub-and-Spoke GCP Stack

A single lean `python:3.14-slim` container image ([Dockerfile](Dockerfile)) powers both batch signal publication (`python scripts/publish_signals.py`) and the stateless Cloud Run Streamlit dashboard (`streamlit run main.py`). Batching OECD CLI and CPI requests keeps API volume to 2 calls per run (well under OECD's 60 req/hr limit), while `an8rok-labs.signals_macro` is co-located in BigQuery multi-region `US` alongside `equity_raw`, `equity_core`, and `equity_marts` so downstream cross-dataset joins work seamlessly.

```mermaid
flowchart LR
    subgraph Sources["Zero-Key Official Macro APIs"]
        OECD["OECD SDMX REST (Batched CLI & CPI)"]
        BIS["BIS SDMX v1 (CPI Tail Supplement)"]
        FRED["FRED CSV / API (USREC + US Supplements)"]
    end

    subgraph Engine["Pure-Python Causal Engine (core/)"]
        REG["config/regions.yaml (Declarative Registry)"]
        KF["One-Sided Kalman Filter (filtered_state ONLY)"]
        GS["GLOBAL_SYNC Circular Composite & R_t"]
        RB["Multi-Horizon OOS Recession Bridge (Now–18M)"]
        FC["18M Analytical Kalman Forecast Cone"]
    end

    subgraph GCP["Google Cloud Platform (an8rok-labs)"]
        BQ["BigQuery Gold Contracts (US): v1_cycle_phase_monthly & v1_cycle_forecast_monthly"]
        CRS["Cloud Run Service (us-west1): Streamlit + Plotly UI"]
        PO["Downstream Consumer: portfolio-optimizer"]
    end

    REG --> OECD
    OECD --> KF
    BIS --> KF
    FRED --> KF
    KF --> GS --> RB --> FC
    FC -->|"Atomic WRITE_TRUNCATE (Clustered Tables)"| BQ
    BQ -->|"Cached Reads (TTL 1h)"| CRS
    BQ -->|"Read-Only Gold Contract (roles/bigquery.dataViewer)"| PO
```

- **Automated Weekly Refresh (`us-west1`):** Cloud Scheduler job `macro-recession-weekly` (`0 6 * * 1`, `America/Los_Angeles` — every Monday at 6:00 AM PT) triggers Cloud Run Job `macro-recession-etl` (`python scripts/publish_signals.py` using the shared `macro-cycle-recession-engine` container image) to atomically refresh both `an8rok-labs.signals_macro.v1_cycle_phase_monthly` and `v1_cycle_forecast_monthly` via `WRITE_TRUNCATE`.

---

## Methodology & Zero-Leakage Safeguards

- **One-Sided Kalman State-Space Filter (`core/cycle/kalman_phase.py`):** Runs `statsmodels` `UnobservedComponents(..., level="local linear trend").filter(FIXED_PARAMS)` using fixed structural variance ratios and extracting **ONLY one-sided filtered states** (`filtered_state`, `filtered_state_cov`) — never two-sided `smoothed` states and never full-sample MLE refitting. All activity and inflation z-scores use strictly causal expanding/rolling windows up to time `t`.
- **Clockwise 360° Polar Coordinates & 8 Granular Stages:** Standardized filtered level `x_t` and velocity `x_dot_t` map to `phase_angle_deg = degrees(atan2(x_dot_t, x_t)) % 360` and `amplitude = hypot(x_t, x_dot_t)`, rotating clockwise through 8 stages (`Initial Recovery [135–180°]` → `Early Upswing [90–135°]` → `Mid Expansion [45–90°]` → `Late Upswing / Peak [0–45°]` → `Early Slowdown [315–360°]` → `Late Slowdown [270–315°]` → `Accelerating Contraction [225–270°]` → `Deep Contraction / Trough [180–225°]`).
- **Global Vector Composite & Synchronization Index (`core/cycle/global_composite.py`):** Computes the GDP-weighted circular mean phase angle across active non-aggregate countries plus `R_t = || sum(w_i * unit_vector(theta_{i,t})) ||` in `[0, 1]` (`1.0` = synchronized global boom/bust; low `R_t` = regional divergence).
- **Calibrated Multi-Horizon Recession Bridge (`core/cycle/recession_bridge.py`):**
  - Uses amplitude-weighted Cartesian state features (`cycle_level`, `cycle_velocity`, `cycle_level * cycle_velocity`, `amplitude`, plus optional US `T10Y2Y` & `BAMLH0A0HYM2`) with L2 regularization (`C=0.5`) — preventing polar-origin probability blow-ups when `amplitude < 0.30`.
  - Produces contemporaneous `recession_prob` (`Now`) plus cumulative forward contraction probabilities `rec_prob_3m`, `rec_prob_6m`, `rec_prob_12m`, and `rec_prob_18m` under strict `s <= t - h` causal embargo (plus `+6M` Bry-Boschan buffer for international CLI contractions) with exact PAVA isotonic monotonicity (`3M <= 6M <= 12M <= 18M`).
  - Harmonizes cross-country targets: `USA` validates against official NBER `USREC` (`11.4%` contemporaneous base rate), while international economies and `G20` target below-trend OECD CLI peak-to-trough contractions (`CLI < 99.5` or `cycle_level < -0.35`, base rates `12.4%–20.3%`).
  - Cross-region OOS mean ROC-AUC / Brier: **Now** `0.914 / 0.083`, **3M** `0.876 / 0.104`, **6M** `0.832 / 0.135`, **12M** `0.737 / 0.197`, **18M** `0.668 / 0.236`.
- **18-Month Analytical Damped-Harmonic Forecast (`core/cycle/kalman_forecast.py`):** Fits per-region clockwise damped rotation dynamics `(rho, freq_rad, q_var)` and propagates `s_{t+h|t} = T^h s_{t|t}` and `P_{t+h|t} = T P_{t+h-1|t} T' + Q` for `h = 1..18`, guaranteeing exact `h=0` continuity, clockwise phase progression, smooth amplitude damping, and monotonically expanding `±1σ` uncertainty cones.

---

## BigQuery Gold Signal Contracts (`an8rok-labs.signals_macro`)

### 1. Historical Signals (`v1_cycle_phase_monthly` — 20 Columns)
- **Location:** `US` | **Write Mode:** Atomic `WRITE_TRUNCATE` | **Clustering:** `region_code, as_of_date` | **Published Coverage:** `7,839` rows across `13` regions (`1970-01-01` → `2026-10-01`)

| # | Column | BigQuery Type | Description |
| :-: | :--- | :--- | :--- |
| 1 | `as_of_date` | `DATE` | Month-start observation date (`YYYY-MM-01`) |
| 2 | `region_code` | `STRING` | ISO-3 country code, `G4E`, `G20`, or `GLOBAL_SYNC` |
| 3 | `region_name` | `STRING` | Human-readable economy or aggregate name |
| 4 | `is_aggregate` | `BOOL` | `TRUE` for `G4E`, `G20`, `GLOBAL_SYNC`; `FALSE` for individual countries |
| 5 | `benchmark_etf` | `STRING` | Liquid equity ETF proxy (`VTI`, `EWG`, `FXI`, `INDA`, `EWJ`, `ACWI`, etc.) |
| 6 | `cycle_level` | `FLOAT64` | Causal standardized one-sided Kalman filtered cycle level (`x_t`) |
| 7 | `cycle_velocity` | `FLOAT64` | Causal standardized one-sided Kalman filtered cycle velocity (`x_dot_t`) |
| 8 | `phase_angle_deg` | `FLOAT64` | Continuous clockwise phase angle in `[0, 360)` |
| 9 | `amplitude` | `FLOAT64` | Cyclical conviction radius `sqrt(x_t^2 + x_dot_t^2)` (`< 0.30` = Near-Trend) |
| 10 | `phase_label` | `STRING` | One of 8 granular clockwise business-cycle stages |
| 11 | `inflation_z` | `FLOAT64` | Causal 60-month rolling z-score of regional CPI YoY inflation |
| 12 | `kalman_var` | `FLOAT64` | One-sided filtered Kalman state variance (`>= 0`) |
| 13 | `recession_prob` | `FLOAT64` | Calibrated OOS contemporaneous recession probability (`Now`) in `[0, 1]` |
| 14–17 | `rec_prob_{3,6,12,18}m` | `FLOAT64` | Monotone OOS cumulative forward contraction probabilities (`3M/6M/12M/18M`) |
| 18 | `global_sync_index` | `FLOAT64` | Monthly Global Synchronization Index `R_t` in `[0, 1]` |
| 19 | `model_version` | `STRING` | Semantic contract version (`v2.1.0`) |
| 20 | `published_at` | `TIMESTAMP` | UTC publication timestamp |

### 2. Companion 18-Month Forecast Contract (`v1_cycle_forecast_monthly` — 16 Columns)
- **Location:** `US` | **Write Mode:** Atomic `WRITE_TRUNCATE` | **Clustering:** `region_code, forecast_origin_date` | **Coverage:** `234` rows (`13` regions × `18` monthly horizons)
- **Schema:** `forecast_origin_date (DATE)`, `target_date (DATE)`, `horizon_months (INT64)`, `region_code (STRING)`, `region_name (STRING)`, `is_aggregate (BOOL)`, `cycle_level_pred (FLOAT64)`, `cycle_velocity_pred (FLOAT64)`, `phase_angle_pred (FLOAT64)`, `amplitude_pred (FLOAT64)`, `phase_label_pred (STRING)`, `forecast_std (FLOAT64)`, `level_ci_low (FLOAT64)`, `level_ci_high (FLOAT64)`, `model_version (STRING)`, `published_at (TIMESTAMP)`.

---

## Declarative Zero-Code Country Onboarding (`config/regions.yaml`)

Adding any OECD country (e.g., `AUS` or `MEX`) requires **zero Python changes** — append a 6-line block to [config/regions.yaml](config/regions.yaml) and run `python scripts/publish_signals.py`:

```yaml
  - region_code: "AUS"
    region_name: "Australia"
    oecd_cli_code: "AUS"
    oecd_cpi_code: "AUS"
    is_aggregate: false
    gdp_weight: 0.02
    benchmark_etf: "EWA"
```

The new country automatically joins the single batched OECD SDMX fetch (with causal `ffill(limit=3)` for quarterly CPI reporters), the one-sided Kalman filter, the GDP-weighted `GLOBAL_SYNC` vector composite, the BigQuery Gold contract, and all 4 dashboard tabs.

---

## Calibrated Snapshot & OOS Validation (`as_of_date = 2026-10-01`)

| Region | Phase Angle | Amp (`r`) | Stage | Inflation `z` | Rec. Prob | Base Rate | OOS ROC-AUC (1M-Lag) | OOS Brier (1M-Lag) |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | :---: | :---: |
| **`GLOBAL_SYNC`** | `12.0°` | 0.45 | Late Upswing / Peak | `-0.13` | **14.2%** | — | *(R_t = 0.547)* | — |
| **`G20`** | `264.0°` | 0.25 | Accelerating Contraction *(Low Conviction)* | `-0.88` | **12.9%** | 12.4% | 0.941 (0.930) | 0.062 (0.066) |
| **`USA`** | `17.6°` | 0.71 | Late Upswing / Peak | `-0.30` | **1.1%** | 11.4% | 0.878 (0.866) | 0.072 (0.080) |
| **`DEU`** | `34.6°` | 0.88 | Late Upswing / Peak | `-0.53` | **0.2%** | 17.8% | 0.898 (0.878) | 0.103 (0.109) |
| **`FRA`** | `32.0°` | 0.53 | Late Upswing / Peak | `+0.19` | **0.7%** | 17.8% | 0.900 (0.887) | 0.094 (0.102) |
| **`G4E`** | `30.6°` | 0.73 | Late Upswing / Peak | `-0.11` | **0.2%** | 14.7% | 0.927 (0.936) | 0.079 (0.078) |
| **`GBR`** | `27.3°` | 0.65 | Late Upswing / Peak | `-0.63` | **0.1%** | 14.3% | 0.870 (0.875) | 0.084 (0.085) |
| **`CAN`** | `17.5°` | 1.31 | Late Upswing / Peak | `-0.31` | **0.0%** | 19.3% | 0.955 (0.945) | 0.074 (0.083) |
| **`IND`** | `13.5°` | 0.47 | Late Upswing / Peak | `+1.15` | **3.8%** | 19.0% | 0.944 (0.936) | 0.079 (0.087) |
| **`JPN`** | `6.5°` | 0.21 | Late Upswing / Peak | `-0.61` | **4.7%** | 16.8% | 0.934 (0.935) | 0.079 (0.083) |
| **`BRA`** | `352.8°` | 0.96 | Early Slowdown | `-0.47` | **0.4%** | 20.3% | 0.930 (0.901) | 0.089 (0.107) |
| **`KOR`** | `343.0°` | 1.26 | Early Slowdown | `-0.31` | **0.4%** | 14.2% | 0.908 (0.906) | 0.088 (0.089) |
| **`CHN`** | `206.5°` | 1.18 | Deep Contraction / Trough | `-0.01` | **59.7%** | 14.6% | 0.882 (0.859) | 0.098 (0.107) |

---

## Local Setup & Verification

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt      # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # macOS / Linux

# 2. Authenticate GCP ADC (and optionally set FRED_API_KEY in .env as REST fallback)
gcloud auth application-default login

# 3. Run full offline pytest verification suite (27 tests: zero-lookahead, multi-horizon embargo & monotonicity, 18M Kalman forecast, Tab 1/2 UI, YAML extensibility, BQ contracts)
pytest -v

# 4. Run causal v2.1 pipeline (use --dry-run to preview locally under cache/ without writing to BigQuery)
python scripts/publish_signals.py

# 5. Launch the 4-tab Streamlit dashboard locally (set USE_LOCAL_SIGNALS=1 to inspect --dry-run preview files)
streamlit run main.py
```

---

## Repository Structure

```text
macro-cycle-recession-engine/
├── main.py                         # Stateless 4-tab Streamlit + Plotly v2 dashboard
├── app.py                          # Entrypoint alias delegating to main.py
├── Dockerfile                      # Shared python:3.14-slim image for Cloud Run Service & Job
├── pytest.ini                      # Pytest rootpath & test discovery config
├── requirements.txt                # Python 3.14-compatible dependencies
├── config/
│   └── regions.yaml                # Declarative multi-region registry (6-line onboarding)
├── core/
│   ├── registry.py                 # Pydantic-validated regions.yaml loader
│   ├── pipeline.py                 # End-to-end v2 causal orchestrator
│   ├── charts_v2.py                # Dark/light-adaptive Plotly clock, deep-dive & divergence charts
│   ├── data/
│   │   ├── oecd_loader.py          # Batched zero-key OECD SDMX CLI/CPI + BIS CPI tail supplement
│   │   ├── fred_loader.py          # Zero-key FRED CSV loader with timeout circuit-breaker
│   │   └── alignment.py            # Unified multi-region monthly panel preserving staggered starts
│   ├── cycle/
│   │   ├── kalman_phase.py         # Strictly causal one-sided Kalman phase, dynamics fitter & 8-stage classifier
│   │   ├── kalman_forecast.py      # Analytical 18M damped-harmonic state & ±1σ covariance projection engine
│   │   ├── global_composite.py     # GLOBAL_SYNC circular vector composite & sync index R_t
│   │   └── recession_bridge.py     # Multi-horizon (Now–18M) OOS logistic bridge + PAVA monotonicity
│   └── publish/
│       └── bq_publisher.py         # Pydantic 20-col signals & 16-col forecast Gold contracts (WRITE_TRUNCATE)
├── scripts/
│   └── publish_signals.py          # CLI publisher & --dry-run local preview generator
├── src/                            # Preserved v1 multi-horizon ETL & BigQuery backtest modules
├── docs/
│   ├── ARCHITECTURE.md             # Technical architecture specification
│   └── screenshots/                # Live Cloud Run dark-mode captures (Tabs 1–3)
└── tests/
    ├── test_kalman_causality.py    # Zero-lookahead shock invariance & clockwise sine-wave tests
    ├── test_global_sync.py         # Circular mean & R_t bounds tests
    ├── test_recession_bridge.py    # Polar-origin safety, base-rate harmony & wrap-around tests
    ├── test_charts_v2.py           # Sine-Wave phase segments, dual Tab 1 AppTest & slider sync tests
    ├── test_forecast_v21.py        # Multi-horizon embargo, monotonicity, 18M forecast & v2.1 UI tests
    ├── test_region_registry.py     # Declarative YAML zero-code extensibility tests
    ├── test_bq_contract.py         # 20-col signals + 16-col forecast Pydantic & WRITE_TRUNCATE guards
    └── verify_pipeline.py          # Preserved v1 verification suite
```

---

## GCP Investment Lakehouse Ecosystem (Hub & Spokes)

This repository operates as **Spoke 1 (Macro Cycle & Recession Risk)** in a decoupled 4-repo GCP Investment Lakehouse centered on the **[Institutional Portfolio Optimizer Hub (Live App)](https://portfolio-optimizer-371024701820.us-west1.run.app)** ([GitHub Repo](https://github.com/An8roK/portfolio-optimizer)).

- **Weekly Gold Publication (`an8rok-labs`, location `US`):** Publishes `signals_macro.v1_cycle_phase_monthly` and `signals_macro.v1_cycle_forecast_monthly` on an automated weekly schedule.
- **Downstream Hub Consumption:** Drives regional Black-Litterman macro cycle tilts, defensive safe-haven duration/gold hedges under elevated recession probabilities, and the 30-day publication-lagged **Causal Walk-Forward Replay** inside the Portfolio Optimizer Hub.

| Role | Repository | Live Cloud Run App | Gold BigQuery Contract (`an8rok-labs`, `US`) |
| :--- | :--- | :--- | :--- |
| **Central Hub** | [portfolio-optimizer](https://github.com/An8roK/portfolio-optimizer) | [Live App](https://portfolio-optimizer-371024701820.us-west1.run.app) | Read-only consumer of all 4 Gold datasets (`IPS → Signal Bus → 6-Solver BL → Shadow NAV & Causal Replay`) |
| **Spoke 1: Macro** | [macro-cycle-recession-engine](https://github.com/An8roK/macro-cycle-recession-engine) | [Live App](https://macro-cycle-recession-engine-371024701820.us-west1.run.app) | `signals_macro.v1_cycle_phase_monthly`, `signals_macro.v1_cycle_forecast_monthly` |
| **Spoke 2: Equity & ETFs** | [equity-fundamentals-warehouse](https://github.com/An8roK/equity-fundamentals-warehouse) | [Live App](https://equity-fundamentals-warehouse-371024701820.us-west1.run.app) | `signals_equity.v1_fundamental_factors`, `signals_market.v1_etf_universe`, `signals_market.v1_etf_prices_daily` |
| **Spoke 3: Credit** | [credit-rating-workbench](https://github.com/An8roK/credit-rating-workbench) | [Live App](https://credit-rating-workbench-371024701820.us-west1.run.app) | `signals_credit.v1_default_risk`, `signals_credit.v1_market_spreads` |
